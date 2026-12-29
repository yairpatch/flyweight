// Batched rows forward over the shared layer stack. Two callers:
//   - MTP verification (qwen_verify_target_rows): small row counts, needs the
//     per-row LM-head argmax and the final hidden states.
//   - Chunked prefill (qwen_prefill_rows): large row counts, skips the LM
//     head entirely (only the last prompt token needs logits, and it runs
//     through the regular single-token decode).
// Neither advances runtime.position/processed_tokens; callers own that.

// Rows per launch of the batched quantized matvec. Must match FLYWEIGHT_Q8_ROWS
// in native/include/flyweight_v2_qwen_kernels.hpp -- the kernel's accumulators
// and shared reduction slots are sized by it, and a larger batch would be read
// past silently.
static constexpr int kQ8RowBatch=8;
// Rows past the last full MMQ token tile that the per-row kernel serves
// instead of an almost empty tile (three launches at most).
static constexpr int kQ8TailRows=32;

// FLYWEIGHT_VERIFY_DECODE_ATTENTION=0 sends small row batches back to the
// batched prefill attention; see verify_decode_attention in qwen_forward_rows.
inline bool qwen_verify_decode_attention_enabled(){
    static const bool on=[]{
        const char*setting=std::getenv("FLYWEIGHT_VERIFY_DECODE_ATTENTION");
        return !setting||setting[0]!='0';
    }();
    return on;
}

// FLYWEIGHT_MOE_PROFILE=1 also splits the routed-expert stage of MTP
// verification passes, which the decode-side [moe-profile] never sees: host time
// in each step of cpu_phase, GPU time of the admission uploads and of the
// grouped expert kernels (timed events, so the queue serializes -- read the
// split, not the token rate), and what happened to every route.
struct QwenVerifyMoeProfile{
    std::uint64_t passes=0,layers=0,rows=0,routes=0,hits=0,misses=0,
        admitted=0,refused=0,cpu_routes=0,distinct=0;
    double route_sync=0,route_loop=0,table_launch=0,cpu_sweep=0,combine=0;
    double gpu_admit_upload=0,gpu_experts=0;
    std::vector<std::uint64_t> events;   // three per layer
    std::vector<char> recorded;          // per layer, this pass
};
inline QwenVerifyMoeProfile& qwen_verify_moe_profile(){static QwenVerifyMoeProfile p;return p;}
struct QwenVerifyMoeProfileAtExit{
    ~QwenVerifyMoeProfileAtExit(){
        const auto&p=qwen_verify_moe_profile();
        if(!p.passes)return;
        const double n=static_cast<double>(p.passes);
        std::fprintf(stderr,
            "\n[verify-moe-profile] %llu verify passes, %.1f rows and %.1f MoE layers per pass\n"
            "  host  route sync %7.3f  routing loop %7.3f  tables+launch %7.3f  cpu sweep %7.3f  combine %7.3f  ms/pass\n"
            "  gpu   admission uploads %7.3f  expert kernels (tables+grouped) %7.3f  ms/pass\n"
            "  routes/pass %.1f (distinct experts %.1f): hit %.1f  miss %.1f (admitted %.1f, refused %.1f)  cpu-fallback %.1f\n",
            static_cast<unsigned long long>(p.passes),p.rows/n,p.layers/n,
            p.route_sync/n,p.route_loop/n,p.table_launch/n,p.cpu_sweep/n,p.combine/n,
            p.gpu_admit_upload/n,p.gpu_experts/n,
            p.routes/n,p.distinct/n,p.hits/n,p.misses/n,p.admitted/n,p.refused/n,p.cpu_routes/n);
    }
};
static QwenVerifyMoeProfileAtExit qwen_verify_moe_profile_at_exit;

// The FLYWEIGHT_Q8_MATVEC_ROWS twin sized for `rows`, or the full-cap kernel
// where none is smaller or the module lacks it. Names are interned because the
// timeline keeps the pointer past the launch.
inline const char* qwen_q8_rows_kernel(const char* kernel,int rows){
    static const char* const suffixes[]={nullptr,nullptr,"_r2","_r3","_r4","_r5","_r6","_r7"};
    if(rows<2||rows>7)return kernel;
    static std::map<std::string,std::string> interned[8];
    auto it=interned[rows].find(kernel);
    if(it==interned[rows].end())
        it=interned[rows].emplace(kernel,std::string(kernel)+suffixes[rows]).first;
    return flyweight_gpu_kernel_available(it->second.c_str())?it->second.c_str():kernel;
}

// Tokens per launch of the tiled prefill matmul. Must match
// FLYWEIGHT_Q8_TILE_TOKENS in native/include/flyweight_v2_qwen_kernels.hpp -- the
// kernel's per-warp accumulator slots are sized by it, and a larger batch would
// drop the excess rows silently.
static constexpr int kQ8TileTokens=32;

// Output rows per block of the tiled matmul. Must match FLYWEIGHT_Q8_TILE_ROWS.
static constexpr int kQ8TileRows=16;

// The tensor-core matmul's block tile. Must match FLYWEIGHT_MMQ_ROWS and
// FLYWEIGHT_MMQ_TOKENS in native/include/flyweight_v2_qwen_kernels.hpp.
static constexpr int kQ8MmqRows=128;
static constexpr int kQ8MmqTokens=128;
// The asymmetric K-quants (Q2_K/Q4_K/Q5_K) run the _MIN variant, which stages
// four more arrays and so cannot afford 64 rows in shared memory. Must match
// FLYWEIGHT_MMQ_MIN_ROWS.
static constexpr int kQ8MmqMinRows=32;
// Must match FLYWEIGHT_MMQ_MIN_TOKENS.
static constexpr int kQ8MmqMinTokens=64;
// Fragments per warp. A warp covers kQ8MmqRowFrags*16 rows by
// kQ8MmqTokenFrags*8 tokens, so the block tile no longer dictates the thread
// count. Must match FLYWEIGHT_MMQ_ROW_FRAGS / FLYWEIGHT_MMQ_TOKEN_FRAGS.
static constexpr int kQ8MmqRowFrags=4;
static constexpr int kQ8MmqTokenFrags=4;
// Threads per block: one warp per fragment *grid*.
static constexpr int kQ8MmqThreads=
    (kQ8MmqRows/16/kQ8MmqRowFrags)*(kQ8MmqTokens/8/kQ8MmqTokenFrags)*32;
// The wide shape (FLYWEIGHT_MMQ_WIDE, GPU only): same 128x128 tile over 16
// warps at 2x4 fragments each. The tile and grid math above stay valid --
// only the block size changes. Must agree with the defines the GPU compile
// injects (see qwen_mmq_wide in v2_runtime.cpp); a wide launch against a
// default-shape kernel sends warps 8..15 past the tile.
static constexpr int kQ8MmqWideThreads=
    (kQ8MmqRows/16/2)*(kQ8MmqTokens/8/4)*32;
// The _MIN variant still runs one fragment per warp.
static constexpr int kQ8MmqMinThreads=(kQ8MmqMinRows/16)*(kQ8MmqMinTokens/8)*32;
// The RDNA3 WMMA twins (<mmq>_wmma): 128 rows by 64 tokens on 8 waves, for
// every family alike. Must match FLYWEIGHT_WMMA_ROWS / _TOKENS / _THREADS.
static constexpr int kQ8WmmaRows=128;
static constexpr int kQ8WmmaTokens=64;
static constexpr int kQ8WmmaThreads=256;

// FLYWEIGHT_PREFILL_TIMELINE=1: every launch gets a start and stop event
// (=2 additionally lists every kernel in the per-chunk report, not the top 8)
// recorded on the stream with no synchronization, and the chunk's end reads
// them all back: per-kernel busy time, the idle gaps between consecutive
// kernels (host-side pacing the serializing launch timer cannot see), and the
// chunk's GPU wall time. cuBLAS calls are not launched through here, so they
// show up as gaps; the attention profile gives their size separately.
struct QwenTimelineEntry{const char*name;std::uint64_t start,stop;};
inline bool qwen_timeline_enabled(){
    static const bool on=[]{const char*v=std::getenv("FLYWEIGHT_PREFILL_TIMELINE");return v&&(v[0]=='1'||v[0]=='2');}();
    return on;
}
inline std::vector<QwenTimelineEntry>& qwen_timeline(){static std::vector<QwenTimelineEntry> t;return t;}
inline std::vector<std::uint64_t>& qwen_timeline_pool(){static std::vector<std::uint64_t> p;return p;}
inline std::uint64_t qwen_timeline_event(std::size_t index){
    auto&pool=qwen_timeline_pool();
    while(pool.size()<=index){std::uint64_t e=0;flyweight_gpu_timed_event_create(&e);pool.push_back(e);}
    return pool[index];
}
inline void qwen_timeline_report(std::uint64_t stream){
    auto&t=qwen_timeline();
    if(t.empty())return;
    flyweight_gpu_stream_sync(stream);
    double busy=0,gaps=0,big_gaps=0;std::size_t big=0;
    std::map<std::string,double> by_name;
    // Idle time by the pair of kernels around it: what the stream was not
    // running is only nameable by its neighbours (copies, event waits and
    // host pacing all land here).
    std::map<std::string,std::pair<double,std::size_t>> gap_pairs;
    for(std::size_t i=0;i<t.size();++i){
        float ms=0.0f;
        if(flyweight_gpu_event_elapsed(t[i].start,t[i].stop,&ms)==0){busy+=ms;by_name[t[i].name]+=ms;}
        if(i){float gap=0.0f;
            if(flyweight_gpu_event_elapsed(t[i-1].stop,t[i].start,&gap)==0&&gap>0){
                gaps+=gap;if(gap>0.02f){big_gaps+=gap;++big;
                    auto&pair=gap_pairs[std::string(t[i-1].name)+" -> "+t[i].name];
                    pair.first+=gap;++pair.second;}}}
    }
    float wall=0.0f;flyweight_gpu_event_elapsed(t.front().start,t.back().stop,&wall);
    // Host time between chunks: this report runs right after the chunk's
    // last kernel retired, so (now - previous report) - this chunk's GPU
    // wall is what the host spent before this chunk's first launch.
    static auto previous=std::chrono::steady_clock::now();
    static bool have_previous=false;
    const auto now=std::chrono::steady_clock::now();
    const double since=have_previous
        ?std::chrono::duration<double,std::milli>(now-previous).count():0.0;
    previous=now;have_previous=true;
    std::fprintf(stderr,"[timeline] %zu launches: wall %.1f ms, kernels %.1f ms, gaps %.1f ms (%zu gaps >20us: %.1f ms); host before chunk %.1f ms\n",
        t.size(),wall,busy,gaps,big,big_gaps,since>0?since-wall:0.0);
    std::vector<std::pair<std::string,double>> ordered(by_name.begin(),by_name.end());
    std::sort(ordered.begin(),ordered.end(),[](const auto&a,const auto&b){return a.second>b.second;});
    // FLYWEIGHT_PREFILL_TIMELINE=2 lists every kernel, not just the heaviest.
    static const std::size_t shown=[]{
        const char*setting=std::getenv("FLYWEIGHT_PREFILL_TIMELINE");
        return setting&&setting[0]=='2'?static_cast<std::size_t>(512):static_cast<std::size_t>(8);
    }();
    for(std::size_t i=0;i<ordered.size()&&i<shown;++i)
        std::fprintf(stderr,"[timeline]   %-34s %7.2f ms\n",ordered[i].first.c_str(),ordered[i].second);
    std::vector<std::pair<std::string,std::pair<double,std::size_t>>> idle(
        gap_pairs.begin(),gap_pairs.end());
    std::sort(idle.begin(),idle.end(),[](const auto&a,const auto&b){return a.second.first>b.second.first;});
    for(std::size_t i=0;i<idle.size()&&i<std::min<std::size_t>(shown,16);++i)
        std::fprintf(stderr,"[timeline]   gap %-62s %7.2f ms in %zu\n",
            idle[i].first.c_str(),idle[i].second.first,idle[i].second.second);
    t.clear();
}
// Launch tally for FLYWEIGHT_PREFILL_LAUNCHES; see the `launch` lambda below.
struct QwenLaunchStat { std::uint64_t calls=0, blocks=0; double milliseconds=0.0; };
inline std::map<std::string,QwenLaunchStat>& qwen_launch_stats(){
    static std::map<std::string,QwenLaunchStat> stats; return stats;
}
inline void qwen_note_launch(const char* name,std::uint32_t gx,std::uint32_t gy){
    auto& e=qwen_launch_stats()[name];
    ++e.calls; e.blocks+=static_cast<std::uint64_t>(gx)*gy;
}
// FLYWEIGHT_PREFILL_LAUNCH_TIME=1 adds each kernel's own GPU duration to the tally.
// It brackets every launch with events and syncs, so the WALL time of the run is
// meaningless -- but a kernel's measured duration is not affected by being
// serialized, which is the point: it answers "is this kernel slow here?" against
// the same kernel benchmarked alone.
inline bool qwen_launch_time_enabled(){
    static const bool on=[]{
        const char* v=std::getenv("FLYWEIGHT_PREFILL_LAUNCH_TIME");
        return v&&v[0]=='1';
    }();
    return on;
}
inline void qwen_note_launch_time(const char* name,double milliseconds){
    qwen_launch_stats()[name].milliseconds+=milliseconds;
}
inline void qwen_prefill_launch_report(){
    auto& stats=qwen_launch_stats();
    if(stats.empty())return;
    std::uint64_t total=0;
    for(const auto& kv:stats)total+=kv.second.calls;
    std::vector<std::pair<std::string,QwenLaunchStat>> ordered(stats.begin(),stats.end());
    std::sort(ordered.begin(),ordered.end(),[](const auto&a,const auto&b){
        return a.second.calls>b.second.calls;});
    double total_ms=0.0;
    for(const auto& kv:stats)total_ms+=kv.second.milliseconds;
    std::fprintf(stderr,"[launches] %llu total, %.1f s of measured kernel time\n",
                 static_cast<unsigned long long>(total),total_ms/1000.0);
    for(const auto& kv:ordered)
        std::fprintf(stderr,"[launches] %-34s %8llu calls %5.1f%%  %8.2f s %5.1f%%  %10llu blocks  %6.1f blocks/call\n",
            kv.first.c_str(),static_cast<unsigned long long>(kv.second.calls),
            100.0*kv.second.calls/total,
            kv.second.milliseconds/1000.0,
            total_ms>0?100.0*kv.second.milliseconds/total_ms:0.0,
            static_cast<unsigned long long>(kv.second.blocks),
            static_cast<double>(kv.second.blocks)/kv.second.calls);
    stats.clear();
}

// Row count at or above which a spilled block streams its weights to the device
// instead of computing on the host. The upload is a fixed cost per block per
// chunk (~6.6 ms for an 86 MiB triple over PCIe) where the host compute scales
// with rows, so the crossover is low; 16 keeps MTP's small verification batches
// on the host path where they belong. FLYWEIGHT_HOST_FFN_GPU_ROWS overrides it,
// and 0 disables the batch path entirely.
inline int qwen_host_ffn_batch_threshold(){
    static const int threshold=[]{
        if(const char* env=std::getenv("FLYWEIGHT_HOST_FFN_GPU_ROWS"))
            return static_cast<int>(std::strtol(env,nullptr,10));
        return 16;
    }();
    return threshold;
}

// Staged MTP verify admission (no direct paging). The verify pass used to admit
// only through DMA from registered memory, so with staged paging -- the default
// -- the expert cache froze for as long as drafting ran: 9.5% of verify routes
// hit it against ~33% in ordinary decode. Here a miss the cache policy admits
// is copied into a pinned ring and uploaded on the prefetch stream; the slot is
// live from the next pass on (qwen_verify_target_rows orders that pass behind
// the uploads). The ring holds a pass's worth; once full, misses go unadmitted
// until the next pass.
// Copies whole layers of expert triples (experts in id order, three roles
// each) into the pinned stream mirror. A plain function, not a lambda: MSVC
// rejects an OpenMP clause that names a lambda's enclosing local.
static void qwen_stream_pack_roles(
    unsigned char*mirror,std::uint64_t stride,const unsigned char*const source[3],
    const std::uint64_t offset[3],const std::uint64_t bytes[3],std::int64_t tasks,
    int threads,bool non_temporal){
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic,4) num_threads(threads)
#endif
    for(std::int64_t task=0;task<tasks;++task){
        const auto expert=static_cast<std::uint64_t>(task/3);
        const int role=static_cast<int>(task%3);
        auto*destination=mirror+expert*stride+offset[role];
        const auto*from=source[role]+expert*bytes[role];
        if(non_temporal&&
           (reinterpret_cast<std::uintptr_t>(destination)&63u)==0&&
           (bytes[role]&63u)==0)
            qwen_stream_copy_avx512(destination,from,bytes[role]);
        else std::memcpy(destination,from,bytes[role]);
    }
    (void)threads;
}

static bool qwen_verify_stage_admission(
    FlyweightV2QwenRuntime& runtime, QwenLayerPlan& layer,
    std::uint32_t layer_number, int expert, int layer_experts
) {
    static const std::uint64_t ring_bytes=[]{
        const char*setting=std::getenv("FLYWEIGHT_VERIFY_ADMIT_MIB");
        const long value=setting?std::strtol(setting,nullptr,10):64;
        return static_cast<std::uint64_t>(std::max(0L,value))<<20;
    }();
    if(!ring_bytes)return false;
    std::uint64_t bundle=0;
    for(int role=0;role<3;++role)
        bundle+=runtime.model->tensors[layer.expert_tensors[role]].size/layer_experts;
    if(!runtime.verify_admit_staging){
        if(flyweight_gpu_host_alloc(ring_bytes,&runtime.verify_admit_staging)!=0){
            runtime.verify_admit_staging=nullptr;return false;}
        if(!runtime.verify_admit_event&&
           flyweight_gpu_event_create(&runtime.verify_admit_event)!=0)return false;
    }
    // A new pass starts the ring over once the previous pass's uploads drained.
    if(!runtime.verify_admit_pending){
        if(runtime.verify_admit_bytes&&
           flyweight_gpu_event_sync(runtime.verify_admit_event)!=0)return false;
        runtime.verify_admit_bytes=0;
    }
    if(runtime.verify_admit_bytes+bundle>ring_bytes)return false;
    const auto slot_index=select_expert_cache_slot(runtime,layer_number,expert,true);
    if(slot_index==kNoExpertSlot)return false;
    auto&slot=runtime.expert_slots[slot_index];
    const auto cache_key=(static_cast<std::uint64_t>(layer_number)<<32)|
        static_cast<std::uint32_t>(expert);
    slot.key=cache_key;
    slot.valid=true;
    slot.native_valid=false;
    slot.last_used=++runtime.expert_clock;
    runtime.expert_residency[cache_key]=slot_index;
    auto*ring=static_cast<std::uint8_t*>(runtime.verify_admit_staging)+runtime.verify_admit_bytes;
    std::uint64_t offset=0;
    for(int role=0;role<3;++role){
        const auto&source=runtime.model->tensors[layer.expert_tensors[role]];
        const auto bytes=source.size/layer_experts;
        std::memcpy(ring+offset,tensor_data(*runtime.model,source)+
            static_cast<std::uint64_t>(expert)*bytes,bytes);
        offset+=bytes;
    }
    if(flyweight_gpu_upload(runtime.expert_cache+slot_index*runtime.expert_slot_bytes,
           ring,bundle,runtime.prefetch_stream)!=0)
        throw std::runtime_error("native MTP verify admission upload failed");
    runtime.verify_admit_bytes+=bundle;
    runtime.verify_admit_pending=true;
    if(runtime.verify_admit_inflight.size()<runtime.expert_slots.size())
        runtime.verify_admit_inflight.resize(runtime.expert_slots.size(),0);
    runtime.verify_admit_inflight[slot_index]=1;
    return true;
}

void qwen_forward_rows(
    FlyweightV2QwenRuntime& runtime, const std::uint32_t* input_tokens,
    int total_rows, std::uint32_t* output_tokens, std::uint64_t* final_hidden
) {
    // Chunk boundary: pick up any layers the background registration finished.
    qwen_absorb_registration(runtime);
    // The row range every launch below operates over. The phase driver near
    // the bottom installs a span's (begin, count) before invoking each phase
    // function, so `rows` is the current span's row count and `span_begin` its
    // row offset into the batch; outside the layer loop both cover the whole
    // batch. Today a single span covers all rows -- the split exists so a
    // two-half schedule can overlap CPU experts with queued GPU work.
    int rows=total_rows;
    int span_begin=0;
    // Whether the installed span is a core sub-span (see RowsSpan::local),
    // and the shared expert's output buffer for the installed span.
    bool span_local=false;
    std::uint64_t shexp_out=0;
    const bool lend_wide=runtime.prefill_lend_active&&runtime.prefill_lend_wide;
    if(rows<=0||rows>static_cast<int>(runtime.forward_rows_capacity)||
       (!runtime.prefill_lend_active&&rows>static_cast<int>(runtime.base_rows_capacity))||
       (runtime.prefill_lend_active&&!lend_wide&&
        rows>static_cast<int>(runtime.prefill_stream_scratch_rows)))
        throw std::runtime_error("native Qwen rows forward batch exceeds the prepared capacity");
    if(runtime.cancelled)throw std::runtime_error("native Qwen runtime is cancelled");
    const int hidden_size=static_cast<int>(runtime.model->config.hidden_size);
    const int experts=static_cast<int>(runtime.model->config.expert_count);
    const int top_k=static_cast<int>(runtime.model->config.expert_used_count);
    const int intermediate=static_cast<int>(runtime.moe_intermediate);
    const auto expert_phase=output_tokens
        ?flyweight::v2::ExpertExecutionPhase::verification
        :flyweight::v2::ExpertExecutionPhase::prefill;
    auto expert_policy=qwen_expert_policy(runtime,expert_phase);
    // The flag must imply routed_gpu_execution_allowed()==false, which the
    // policy only derives in hybrid mode. Setting it in streamed-GPU mode let
    // the admission loop below zero resident experts out of weights_host into
    // GPU tables that the !hybrid_prefill_cpu launch gate never consumed, so
    // those experts' contributions vanished from every chunked-prefill token.
    expert_policy.hybrid_prefill_cpu=
        expert_policy.is_hybrid()&&
        expert_phase==flyweight::v2::ExpertExecutionPhase::prefill&&
        runtime.options.hybrid_prefill_cpu!=0;
    // The two-half software pipeline (plans/prefill-pipeline.md): while the
    // engine thread runs one half's routed experts on the CPU, the GPU works
    // through the other half's queued core. Engaged wherever prefill has a
    // CPU expert share to hide -- the CPU expert modes, hybrid_prefill_cpu,
    // and the hybrid split path, whose seeded residents run on the GPU while
    // every other route falls to the host (prefill admission never uploads:
    // misses_may_be_admitted requires decode). Dense checkpoints and the
    // fully resident streamed-GPU mode keep the one-span driver and pay
    // nothing. The half is kept a multiple of the DeltaNet WY chunk; below
    // two chunks there is nothing to overlap. FLYWEIGHT_PREFILL_PIPELINE=0
    // restores the serial driver for rollback and A/B.
    static const bool pipeline_enabled=[]{
        const char*setting=std::getenv("FLYWEIGHT_PREFILL_PIPELINE");
        return !setting||setting[0]!='0';
    }();
    const int pipeline_half=
        total_rows/2/static_cast<int>(flyweight::v2::workspace::kDeltaChunk)
        *static_cast<int>(flyweight::v2::workspace::kDeltaChunk);
    // Core sub-spans (prefill_core_rows, qwen4exp prefill only): each layer's
    // core runs over sub-spans of core_rows with sub-span-sized scratch, then
    // the expert phase and the combine run once over the whole chunk, so a
    // chunk larger than the core scratch still routes and streams its experts
    // once. Replaces the two-half schedule for those chunks. A chunk with a
    // checkpoint inside it is cut there the same way, however short it is.
    const int core_rows=static_cast<int>(
        runtime.prefill_lend_active&&runtime.prefill_lend_wide
            ?runtime.wide_chunk_core_rows:runtime.prefill_core_rows);
    const bool sub_spans=runtime.qwen4exp&&core_rows>0&&
        (total_rows>core_rows||!runtime.chunk_checkpoints.empty())&&
        expert_phase==flyweight::v2::ExpertExecutionPhase::prefill;
    // The caller marks these checkpoints valid once the chunk is done, and
    // only the sub-spans write them.
    if(!runtime.chunk_checkpoints.empty()&&!sub_spans)
        throw std::logic_error("native Qwen prompt checkpoint has no sub-span to end");
    const bool pipelined=pipeline_enabled&&pipeline_half>0&&experts>0&&
        expert_phase==flyweight::v2::ExpertExecutionPhase::prefill&&
        !expert_policy.is_streamed_gpu();
    const bool verify_moe_profile=moe_profile_enabled()&&!pipelined&&
        expert_phase==flyweight::v2::ExpertExecutionPhase::verification;
    if(verify_moe_profile){
        auto&vp=qwen_verify_moe_profile();
        const auto need=runtime.layers.size()*3;
        while(vp.events.size()<need){
            std::uint64_t event=0;
            if(flyweight_gpu_timed_event_create(&event)!=0)
                throw std::runtime_error("native Qwen verify profile event failed");
            vp.events.push_back(event);
        }
        vp.recorded.assign(runtime.layers.size(),0);
        ++vp.passes;vp.rows+=static_cast<std::uint64_t>(rows);
    }
    auto verify_profile_mark=[&](std::uint32_t layer_number,int which){
        if(!verify_moe_profile)return;
        auto&vp=qwen_verify_moe_profile();
        if(flyweight_gpu_event_record(vp.events[layer_number*3+which],runtime.stream)!=0)
            throw std::runtime_error("native Qwen verify profile event failed");
        if(which==0){vp.recorded[layer_number]=1;++vp.layers;}
    };
    auto verify_ms_since=[](std::chrono::steady_clock::time_point started){
        return std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-started).count();
    };
    const float epsilon=runtime.model->config.rms_norm_epsilon?runtime.model->config.rms_norm_epsilon:1.0e-6f;
    for(int row=0;row<rows;++row)
        if(input_tokens[row]>=runtime.model->config.vocabulary_size)
            throw std::runtime_error("native Qwen input token is out of range");
    // A lent chunk (QwenPrefillLend) runs in the expert cache's tail with the
    // chunk-sized layout; everything else in the base workspace.
    const auto&workspace_layout=runtime.prefill_lend_active
        ?(lend_wide?runtime.wide_chunk_layout:runtime.prefill_workspace_layout)
        :runtime.rows_workspace_layout;
    const std::uint64_t rows_workspace=runtime.prefill_lend_active
        ?runtime.prefill_lend_base:runtime.workspace;
    const auto&host_layout=runtime.rows_host_layout;
    const std::uint64_t rows_workspace_bytes=runtime.prefill_lend_active
        ?static_cast<std::uint64_t>(lend_wide?runtime.wide_chunk_slots
                                             :runtime.prefill_lend_slots)*runtime.expert_slot_bytes
        :runtime.workspace_bytes;
    // The expert stream of this chunk: the base arena, or under the wide
    // lend the two-layer arena, its one-slot mirror and the wide scratch,
    // all in the lent cache tail behind the workspace. A lent stream
    // (prefill_stream_lent) sits behind a lent workspace or, for a short
    // chunk, alone in the tail with scratch for base_rows_capacity rows;
    // outside a lend it does not exist and nothing streams.
    std::uint64_t stream_arena=runtime.prefill_stream_arena;
    std::uint64_t stream_arena_bytes=runtime.prefill_stream_bytes;
    void*stream_mirror=runtime.prefill_stream_mirror;
    int stream_mirror_slots=FlyweightV2QwenRuntime::kStreamMirrorSlots;
    std::uint64_t stream_scratch_base=runtime.prefill_stream_scratch;
    std::uint64_t stream_scratch_span=runtime.prefill_stream_scratch_span;
    std::uint64_t stream_scratch_rows=runtime.prefill_stream_scratch_rows;
    if(lend_wide){
        stream_arena=runtime.prefill_lend_base+runtime.wide_chunk_arena_offset;
        stream_arena_bytes=runtime.wide_chunk_arena_bytes;
        stream_mirror=runtime.wide_chunk_mirror;
        stream_mirror_slots=1;
        stream_scratch_base=runtime.prefill_lend_base+runtime.wide_chunk_scratch_offset;
        stream_scratch_span=runtime.wide_chunk_scratch_span;
        stream_scratch_rows=runtime.wide_chunk_rows;
    }else if(runtime.prefill_stream_lent&&runtime.prefill_lend_active){
        stream_arena=runtime.prefill_lend_base+runtime.stream_lend_arena_offset;
        stream_scratch_base=runtime.prefill_lend_base+runtime.stream_lend_scratch_offset;
    }else if(runtime.prefill_stream_lent&&runtime.stream_lend_small_base){
        stream_arena=runtime.stream_lend_small_base;
        stream_scratch_base=stream_arena+
            device_align(runtime.prefill_stream_bytes);
        stream_scratch_span=runtime.stream_lend_small_span;
        stream_scratch_rows=std::max<std::uint32_t>(runtime.base_rows_capacity,9);
    }else if(runtime.prefill_stream_lent){
        stream_arena=0;
        stream_arena_bytes=0;
        stream_mirror=nullptr;
        stream_scratch_base=0;
        stream_scratch_span=0;
        stream_scratch_rows=0;
    }
    if(runtime.prefill_stream_lent&&!lend_wide&&stream_scratch_rows&&
       rows>static_cast<int>(stream_scratch_rows))
        throw std::runtime_error("native Qwen rows forward exceeds the lent stream scratch");
    if(workspace_layout.bytes>rows_workspace_bytes)
        throw std::runtime_error("native Qwen rows forward workspace is too small");
    if(host_layout.bytes>runtime.host_staging_bytes)
        throw std::runtime_error("native Qwen rows forward host workspace overflow");
    // Mutable rather than const: the phase driver re-derives every row-indexed
    // region address for the span it is about to run (base plus span_begin
    // rows of that region's stride), so two spans read and write disjoint
    // slices of the same regions.
    std::uint64_t hidden=workspace_layout.hidden.address(rows_workspace);
    std::uint64_t residual=workspace_layout.residual.address(rows_workspace);
    std::uint64_t normalized=workspace_layout.normalized.address(rows_workspace);
    std::uint64_t first=workspace_layout.first.address(rows_workspace);
    std::uint64_t second=workspace_layout.second.address(rows_workspace);
    std::uint64_t third=workspace_layout.third.address(rows_workspace);
    std::uint64_t fourth=workspace_layout.fourth.address(rows_workspace);
    std::uint64_t router_logits=workspace_layout.router_logits.address(rows_workspace);
    std::uint64_t selected_device=workspace_layout.selected_device.address(rows_workspace);
    std::uint64_t route_weights=workspace_layout.route_weights.address(rows_workspace);
    std::uint64_t gpu_activated=workspace_layout.gpu_activated.address(rows_workspace);
    // Small MTP batches are decode-shaped rather than prefill-shaped.  Their
    // k-quant matrix kernels are dominated by reconstructing weights against
    // f32 activations, while decode's DP4A path quantizes each activation once
    // and reuses it across q/k/v and the FFN projections.  Borrow the routed
    // activation region as transient Q8 scratch; expert execution consumes it
    // only after all dense projections for the layer have finished.
    // Dedicated regions rather than borrowing `gpu_activated`, which is sized
    // off top_k and so is empty on a dense model.
    std::uint64_t small_q8=workspace_layout.rows_q8.address(rows_workspace);
    std::uint64_t small_q8_scales=
        workspace_layout.rows_q8_scales.address(rows_workspace);
    std::uint64_t q8_cached_input=0;
    int q8_cached_width=0;
    const auto gpu_table_entries=static_cast<std::uint64_t>(total_rows)*top_k;
    std::uint64_t gpu_gate_table=workspace_layout.gpu_gate_table.address(rows_workspace);
    std::uint64_t gpu_up_table=workspace_layout.gpu_up_table.address(rows_workspace);
    std::uint64_t gpu_down_table=workspace_layout.gpu_down_table.address(rows_workspace);
    std::uint64_t gpu_weight_table=workspace_layout.gpu_weight_table.address(rows_workspace);
    // NVFP4 weight_scale_2 per route, mirroring the decode path: gate/up before
    // SiLU, the linear down scale folded into `up`.
    std::uint64_t gpu_gate_scale_table=workspace_layout.gpu_gate_scale_table.address(rows_workspace);
    std::uint64_t gpu_up_scale_table=workspace_layout.gpu_up_scale_table.address(rows_workspace);
    std::uint64_t gpu_count_table=workspace_layout.gpu_count_table.address(rows_workspace);
    const auto token_device=workspace_layout.token_device.address(rows_workspace);
    const auto winners=workspace_layout.winners.address(rows_workspace);
    const auto attention_scores=workspace_layout.attention_scores.address(rows_workspace);
    const auto mtp_prompt_hidden=
        workspace_layout.mtp_prompt_hidden.address(rows_workspace);
    // FLYWEIGHT_PREFILL_LAUNCHES=1 tallies launches and total blocks per kernel
    // name over the whole rows forward, dumped by qwen_prefill_launch_report.
    // Launch *count* is the thing the phase trace cannot show: a phase that
    // looks cheap in milliseconds can still be thousands of 4-block grids, and
    // on this path that is the difference between a kernel problem and a
    // batching problem.
    static const bool trace_launches=std::getenv("FLYWEIGHT_PREFILL_LAUNCHES")!=nullptr;
    auto launch=[&](const char*name,std::uint32_t gx,std::uint32_t gy,std::uint32_t bx,void**args,std::uint32_t shared=0){
        if(trace_launches)qwen_note_launch(name,gx,gy);
        if(qwen_launch_time_enabled()){
            static std::uint64_t start=0,stop=0;
            if(!start){flyweight_gpu_timed_event_create(&start);
                       flyweight_gpu_timed_event_create(&stop);}
            flyweight_gpu_event_record(start,runtime.stream);
            if(flyweight_gpu_launch_named(name,gx,gy,bx,shared,runtime.stream,args)!=0)
                throw std::runtime_error(std::string("native Qwen rows forward CUDA kernel failed: ")+name);
            flyweight_gpu_event_record(stop,runtime.stream);
            flyweight_gpu_event_sync(stop);
            float ms=0.0f;
            if(flyweight_gpu_event_elapsed(start,stop,&ms)==0)
                qwen_note_launch_time(name,ms);
            if(!trace_launches)qwen_note_launch(name,gx,gy);
            return;
        }
        if(qwen_timeline_enabled()){
            auto&t=qwen_timeline();
            const std::uint64_t start=qwen_timeline_event(t.size()*2),stop=qwen_timeline_event(t.size()*2+1);
            flyweight_gpu_event_record(start,runtime.stream);
            if(flyweight_gpu_launch_named(name,gx,gy,bx,shared,runtime.stream,args)!=0)
                throw std::runtime_error(std::string("native Qwen rows forward CUDA kernel failed: ")+name);
            flyweight_gpu_event_record(stop,runtime.stream);
            // Interned: many callers pass a temporary string's c_str().
            static std::set<std::string> names;
            t.push_back(QwenTimelineEntry{names.emplace(name).first->c_str(),start,stop});
            return;
        }
        if(flyweight_gpu_launch_named(name,gx,gy,bx,shared,runtime.stream,args)!=0)
            throw std::runtime_error(std::string("native Qwen rows forward CUDA kernel failed: ")+name+
                " (grid "+std::to_string(gx)+"x"+std::to_string(gy)+", block "+std::to_string(bx)+
                ", shared "+std::to_string(shared)+")");
    };
    auto rms_rows=[&](std::uint64_t input,std::uint64_t weights,std::uint64_t output){
        // Invalidate the Q8 activation cache, which is keyed on the source
        // address. `normalized` is rewritten twice per layer -- once before
        // attention and again before the feed-forward -- at the same address,
        // so a per-layer invalidation alone leaves the second set of
        // projections reading the first one's quantized activations. The
        // single-token path invalidates on every norm for the same reason.
        q8_cached_input=0;q8_cached_width=0;
        if(runtime.k2horizon){
            const int groups=static_cast<int>(runtime.model->config.norm_groups?runtime.model->config.norm_groups:4);
            const int group_size=hidden_size/groups;
            void*args[]={&input,&weights,&output,const_cast<int*>(&groups),const_cast<int*>(&group_size),const_cast<float*>(&epsilon)};
            launch("qwen4_group_rms_rows",groups,rows,256,args);
            return;
        }
        int one_centered=0;void*args[]={&input,&weights,&output,&rows,const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon),&one_centered};
        launch("rms_norm_rows",rows,1,256,args);
    };
    const bool preserve_mtp_prompt_hidden=
        !output_tokens&&runtime.options.mtp_drafts;
    const bool had_mtp_target_hidden=runtime.mtp_has_target_hidden;
    if(preserve_mtp_prompt_hidden&&!runtime.qwen4exp&&had_mtp_target_hidden){
        auto source=runtime.state+runtime.mtp_target_hidden_offset;
        int width=hidden_size;
        void*args[]={&source,const_cast<std::uint64_t*>(&mtp_prompt_hidden),&width};
        launch("qwen_copy_vector",(width+255)/256,1,256,args);
    }
    auto q8_rows=[&](std::uint64_t matrix,std::uint64_t input,std::uint64_t output,int input_size,int output_size){
        void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
        launch("q8_matmul_tiled",(output_size+31)/32,(static_cast<std::uint32_t>(rows)+31)/32,256,args);
    };
    auto f32_rows=[&](std::uint64_t matrix,std::uint64_t input,std::uint64_t output,int input_size,int output_size){
        void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
        launch("qwen_f32_matmul_rows",output_size,rows,256,args);
    };
    // Dense projections carry the checkpoint's own type -- bf16 for the NVFP4
    // Qwen3.6 builds, Q8_0 for the older ones. See the matching dispatch in
    // qwen_decode_step; reading one type as the other silently corrupts every
    // activation instead of failing.
    // `staged` overrides the resident device pointer, for weights that live on
    // the host and were uploaded to a staging buffer for this batch. The type
    // still comes from the index: a spilled tensor is never requantized, so its
    // device type and the raw model bytes agree.
    auto dense_rows=[&](std::size_t index,std::uint64_t input,std::uint64_t output,int input_size,int output_size,std::uint64_t staged=0){
        // Importance-matrix capture: every dense projection funnels through
        // here, so one accumulation covers them all. Stream-ordered like the
        // matmul it precedes, so it reads exactly the activations the
        // projection reads.
        if(runtime.imatrix_sums){
            const auto slot=runtime.imatrix_offsets[index];
            if(slot!=~0ull){
                std::uint64_t sums=runtime.imatrix_sums+slot*sizeof(float);
                void*args[]={&input,&sums,&input_size,const_cast<int*>(&rows)};
                launch("qwen_imatrix_accumulate",
                       (static_cast<std::uint32_t>(input_size)+255)/256,1,256,args);
                runtime.imatrix_rows[index]+=static_cast<std::uint64_t>(rows);
            }
        }
        std::uint64_t matrix=staged?staged:runtime.device_tensors[index];
        const auto type=qwen_device_type(runtime,index);
        const auto*format=flyweight::v2::qwen_format(type);
        // Tensor cores where the format has an MMQ kernel; the dp4a tile
        // kernel is the fallback for the rest. Both are resolved before the
        // gate below, because whether either exists is what decides if a wide
        // MoE batch may enter the block at all. (IQ1_S/IQ1_M land on the
        // symmetric MMQ rather than with the asymmetric _MIN three: their
        // per-group deltas fold into the int8 weights exactly.)
        // FLYWEIGHT_DENSE_TRACE=1: which kernel each dense projection actually
        // takes. Reasoning about these gates has been wrong twice (IQ4_NL's
        // missing format row, --hybrid-prefill's silent override), so the
        // dispatch reports itself.
        auto dense_trace=[&](const char* picked){
            static const bool on=std::getenv("FLYWEIGHT_DENSE_TRACE")!=nullptr;
            if(!on)return;
            static std::set<std::string> seen;
            char key[256];
            std::snprintf(key,sizeof(key),"type=%u %dx%d rows=%d -> %s",
                          type,input_size,output_size,rows,picked?picked:"float-fallback");
            if(seen.insert(key).second)std::fprintf(stderr,"[dense] %s\n",key);
        };
        const char* mmq_kernel=format?format->matmul_q8_mmq:nullptr;
        bool mmq_min=format&&format->mmq_min;
        const char* tiled_kernel=format?format->matmul_q8_tiled:nullptr;
        const char* q8_kernel=nullptr;
        // The RDNA3 twin of the MMQ kernel, when this device runs it and the
        // family has one (the table-driven IQ formats do not yet).
        const char* wmma_kernel=nullptr;
        if(mmq_kernel&&runtime.int8_wmma){
            static std::map<std::string,std::string> interned_wmma;
            auto it=interned_wmma.find(mmq_kernel);
            if(it==interned_wmma.end())
                it=interned_wmma.emplace(mmq_kernel,std::string(mmq_kernel)+"_wmma").first;
            if(flyweight_gpu_kernel_available(it->second.c_str())!=0)
                wmma_kernel=it->second.c_str();
        }
        // K-quants with one scale and minimum per group: the k32 tile with
        // the minimum folded in, where tensor cores run it and RDNA3's WMMA
        // twin does not take the projection instead.
        static const bool kquant_one_mmq=[]{
            const char*setting=std::getenv("FLYWEIGHT_KQUANT_ONE_MMQ");
            return !(setting&&setting[0]=='0');
        }();
        bool mmq_offsets=false;
        if(kquant_one_mmq&&format&&format->matmul_q8_mmq_one&&!wmma_kernel&&
           runtime.int8_tensor_cores&&!flyweight_backend_is_cpu()){
            mmq_kernel=format->matmul_q8_mmq_one;
            mmq_min=false;
            mmq_offsets=true;
        }
        // On MoE the *per-row* path below re-reads the whole weight matrix per
        // row, which only pays off against the reconstruct-in-float matmul when
        // there are few rows. A dense model has no *_matmul_rows kernel that
        // uses DP4A at all, so the same per-row loop is the faster path at any
        // batch size -- prefill was running slower than decode without it.
        //
        // The MMQ and tiled kernels do not re-read per row: they cover
        // kQ8MmqTokens / kQ8TileTokens per weight pass. So a wide MoE batch is
        // admitted too when one of those is what will actually run. Without
        // this a K-quant dense projection on an MoE checkpoint fell past this
        // block to the bottom switch and took *_matmul_rows at 4 rows/block --
        // Q6_K dense measured 39% slower at pp2048 than an otherwise identical
        // Q8_0-dense checkpoint, whose type-8 path is already a 32x32 tile.
        const bool batched_kernel=rows>kQ8RowBatch&&
            ((mmq_kernel&&runtime.int8_tensor_cores)||wmma_kernel||tiled_kernel);
        // rows_q8_gate, not matvec_q8_warp alone: the table records which
        // formats this block has been measured on (see its drift note).
        // FLYWEIGHT_IQ2_Q8_DECODE=0 keeps this block off as well, so the kill
        // switch means the same thing here as in the single-token decode:
        // every dense projection (and every streamed expert, which funnels
        // through here) reconstructs in float. That is what lets the
        // path-parity harness compare chunked against single-token prefill
        // bit for bit; with the Q8 kernels on, the tensor-core MMQ and the
        // warp kernel accumulate in different orders.
        // Flat 32-wide formats (IQ4_NL) take this block for any multiple of 32.
        // Super-block formats still need a multiple of 256: their Q8 kernels
        // address a tail as if it were eight independent groups.
        // Q8_0 rows a multiple of 32 but not 256 (qwen4exp's 320- and
        // 640-wide hyper-connection projections) only take the Q8 path for a
        // batch the flat-block MMQ runs; its other Q8 kernels tile by 256.
        static const bool flat_q80_enabled=[]{
            const char*setting=std::getenv("FLYWEIGHT_Q80_FLAT_MMQ");
            return !setting||setting[0]!='0';
        }();
        const bool flat_q80=flat_q80_enabled&&type==8&&(input_size&255)!=0&&(input_size&31)==0&&
            rows>kQ8RowBatch&&runtime.int8_tensor_cores&&
            flyweight_gpu_kernel_available("q80_q8_mmq_k32")!=0;
        // FLYWEIGHT_FEW_ROWS=0 keeps two to eight tokens on the kernels they
        // had before q80_q8_gemm_few and f32_matmul_few.
        static const bool few_rows=[]{
            const char*setting=std::getenv("FLYWEIGHT_FEW_ROWS");
            return !(setting&&setting[0]=='0');
        }();
        const bool q8_width_ok=format&&(qwen_q8_row_fits(type,input_size)||flat_q80);
        if((experts>0?(rows<=8||batched_kernel):true)&&q8_width_ok&&
           format&&format->rows_q8_gate&&qwen_q8_head_enabled())
            q8_kernel=format->matvec_q8_warp;
        if(q8_kernel){
            // The scale rows sit on a float-sized stride (see rows_q8_scales in
            // flyweight_v2_workspace.hpp) though the kernels write halves.
            int scale_stride=(input_size/32)*2;
            if(q8_cached_input!=input||q8_cached_width!=input_size){
                std::uint64_t all_q8=small_q8,all_scales=small_q8_scales;
                if(rows>1){
                    void*quant_args[]={&input,&all_q8,&all_scales,
                        &input_size,&scale_stride};
                    launch("quantize_q8_blocks_rows",(input_size+255)/256,
                           static_cast<std::uint32_t>(rows),256,quant_args);
                }else{
                    void*quant_args[]={&input,&all_q8,&all_scales,&input_size};
                    launch("quantize_q8_blocks",(input_size+31)/32,1,32,quant_args);
                }
                q8_cached_input=input;q8_cached_width=input_size;
            }
            // Formats with a batched matvec: one weight read serves 8 rows
            // here, 32 through the tiled kernel or 64 through MMQ. A format
            // without one still pays a full pass per row, which makes its
            // prefill a memory-bound repeat of decode -- the codebook formats
            // every K-quant now has one. The asymmetric three (Q2_K, Q4_K,
            // Q5_K) carry a per-sub-block minimum and go through the _MIN
            // kernels, which correct for it with the activation sums; there is
            // no tiled variant for those, so a pre-sm_75 device falls back to
            // the 8-row kernel rather than the 32-token tile.
            const char* rows_kernel=format->matvec_q8_rows;
            // Wide batches take the tiled kernel instead: it stages decoded
            // weights through shared memory and splits tokens across warps, so
            // it covers kQ8TileTokens per weight pass where the rows kernel
            // covers kQ8RowBatch. Only worth it once the batch is wider than
            // the rows kernel handles in one launch -- below that the tiled
            // kernel leaves most of its warps idle. MTP verification runs a
            // handful of rows and stays on the rows kernel; chunked prefill
            // runs prefill_rows (64 on a dense checkpoint) and takes this.
            // mmq_kernel and tiled_kernel are resolved above the gate.
            // The 32-token MMQ variant also takes small batches whole
            // (2..kQ8TailRows rows) where the family has one and the device
            // is a real GPU, but only for a family with no rows kernel: the
            // per-row kernel below costs a launch per row per projection,
            // whereas the rows kernel reads the weights once for up to
            // kQ8RowBatch rows. Against that rows kernel a 2-4 row batch on the
            // narrow tile -- MTP verification -- fills a tenth of a 32-token
            // tile and measured 69 ms against 52 per verify pass on the 27B
            // hybrid's IQ2 projections, which alone kept MTP slower than plain
            // decode there. FLYWEIGHT_SMALL_BATCH_MMQ=1 restores the tile for
            // A/B. A family without the narrow twin, or the CPU backend (whose
            // MMQ is a shuffle-emulated MMA, minutes per draft step on the q6k
            // head test), keeps the per-row paths below kQ8RowBatch rows.
            static const bool small_batch_mmq=[]{
                const char*setting=std::getenv("FLYWEIGHT_SMALL_BATCH_MMQ");
                return setting&&setting[0]=='1';
            }();
            const char* small_narrow=nullptr;
            if(rows>1&&rows<=kQ8RowBatch&&mmq_kernel&&!mmq_min&&
               (!rows_kernel||small_batch_mmq)&&
               runtime.int8_tensor_cores&&!flyweight_backend_is_cpu()){
                static std::map<std::string,std::string> interned_small;
                auto it=interned_small.find(mmq_kernel);
                if(it==interned_small.end())
                    it=interned_small.emplace(mmq_kernel,std::string(mmq_kernel)+"_n").first;
                if(flyweight_gpu_kernel_available(it->second.c_str())!=0)
                    small_narrow=it->second.c_str();
            }
            // RDNA3: the WMMA twin, one launch per projection with the token
            // tiles on grid.y like MMQ. Same super-block K tiling, so the
            // same width test.
            if((input_size&255)==0&&rows>kQ8RowBatch&&wmma_kernel){
                const std::uint32_t token_tiles=
                    static_cast<std::uint32_t>((rows+kQ8WmmaTokens-1)/kQ8WmmaTokens);
                int batch=rows;
                void*wmma_args[]={&matrix,&small_q8,&small_q8_scales,&output,
                    &input_size,&output_size,&batch,&scale_stride};
                launch(wmma_kernel,(output_size+kQ8WmmaRows-1)/kQ8WmmaRows,token_tiles,
                       kQ8WmmaThreads,wmma_args);
                dense_trace(wmma_kernel);
                return;
            }
            // MMQ tiles K in super-blocks, so a row that is only a multiple of
            // 32 stays on the tiled or rows kernel below -- except Q8_0, whose
            // flat-block twin covers any multiple of 32 (flat_q80 above).
            if(flat_q80){mmq_kernel="q80_q8_mmq_k32";small_narrow=nullptr;}
            if(((input_size&255)==0||flat_q80)&&(rows>kQ8RowBatch||small_narrow)&&mmq_kernel&&
               runtime.int8_tensor_cores){
                const auto mmq_shape=qwen_mmq_shape();
                const int mmq_rows=mmq_min?kQ8MmqMinRows:mmq_shape.rows();
                const int mmq_threads=mmq_min?kQ8MmqMinThreads:mmq_shape.threads();
                const int mmq_tokens=mmq_min?kQ8MmqMinTokens:mmq_shape.tokens();
                // Set when q80_q8_gemm takes the projection (its own 128x128 tile).
                int mmq_threads_override=0;
                std::uint32_t mmq_shared_override=0;
                // One launch per projection, token tiles on grid.y (the
                // kernel indexes them by blockIdx.y; the diffusion tower
                // already launches it this way). Launching one 128-token
                // tile at a time put output_size/128 blocks on the card per
                // launch -- 80 for a 5120x10240 projection on 46 SMs, two
                // waves with the second mostly empty -- and serialized the
                // tiles behind each other. Same tiles, same arithmetic, so
                // the outputs are bit-identical; only the schedule changes.
                // A chunk whose row count is not a multiple of the token tile
                // pays a whole tile for its remainder: the 137-row tail of a
                // 1929-token prompt ran a second 128-token tile for 9 rows,
                // 87% of a full chunk's time for 54% of its tokens. A small
                // remainder takes the per-row kernel instead, eight rows per
                // launch over the matrix -- two launches against an empty
                // tile. The tile is exact either way; only the schedule moves.
                int full_rows=(rows/mmq_tokens)*mmq_tokens;
                int remainder=rows-full_rows;
                // The narrow (32-token) variant exists for the single-scale
                // families; the others keep the full tile for their remainder.
                // The narrow name outlives the launch (the timeline keeps the
                // pointer), so it is interned once per kernel.
                const char* narrow_name=nullptr;
                if(remainder>0&&remainder<=kQ8TailRows&&!mmq_min){
                    static std::map<std::string,std::string> interned;
                    auto it=interned.find(mmq_kernel);
                    if(it==interned.end())
                        it=interned.emplace(mmq_kernel,std::string(mmq_kernel)+"_n").first;
                    if(flyweight_gpu_kernel_available(it->second.c_str())!=0)
                        narrow_name=it->second.c_str();
                }
                // No narrow twin (the K-quant MIN families, or a remainder past
                // kQ8TailRows): the batch runs as one full tile, as it always
                // has; the per-row kernels are never a substitute for a tile
                // the family can run, since they accumulate in another order.
                if(!narrow_name){full_rows=rows;remainder=0;}
                const bool split_tail=narrow_name!=nullptr;
                int batch=split_tail?full_rows:rows;
                // Q8_0 rows on the dense stride take q80_q8_gemm (about twice
                // q80_q8_mmq's throughput) and outputs of a few rows take
                // q80_q8_skinny (the 4-row hyper-connection inject: 123 ->
                // 27 us at 2048 tokens); see the kernels for why.
                // FLYWEIGHT_Q80_GEMM=0 keeps q80_q8_mmq for both.
                static const bool q80_gemm_enabled=[]{
                    const char*setting=std::getenv("FLYWEIGHT_Q80_GEMM");
                    return !(setting&&setting[0]=='0');
                }();
                const bool q80_dense=q80_gemm_enabled&&type==8&&!flat_q80&&
                    rows>kQ8RowBatch&&(input_size&255)==0&&!flyweight_backend_is_cpu()&&
                    matrix%16==0&&small_q8%16==0&&small_q8_scales%8==0;
                if(q80_dense&&output_size<=8&&flyweight_gpu_kernel_available("q80_q8_skinny")){
                    int all_rows=rows;
                    void*skinny_args[]={&matrix,&small_q8,&small_q8_scales,&output,
                        &input_size,&output_size,&all_rows,&scale_stride};
                    launch("q80_q8_skinny",(static_cast<std::uint32_t>(output_size)+3)/4,
                           (static_cast<std::uint32_t>(rows)+7)/8,256,skinny_args);
                    dense_trace("q80_q8_skinny");
                    return;
                }
                if(q80_dense&&flyweight_gpu_kernel_available("q80_q8_gemm")){
                    mmq_kernel="q80_q8_gemm";
                    mmq_threads_override=256;
                    mmq_shared_override=2u*(128u*144u+128u*144u+128u*8u);
                }
                const std::uint32_t token_tiles=
                    static_cast<std::uint32_t>((batch+mmq_tokens-1)/mmq_tokens);
                void*mmq_args[]={&matrix,&small_q8,&small_q8_scales,&output,
                    &input_size,&output_size,&batch,&scale_stride};
                // FLYWEIGHT_MMQ_TRACE=1: every launch, for pinning a fault
                // under CUDA_LAUNCH_BLOCKING to its arguments.
                static const bool mmq_trace=std::getenv("FLYWEIGHT_MMQ_TRACE")!=nullptr;
                if(mmq_trace)std::fprintf(stderr,"[mmq] %s tensor=%zu %dx%d rows=%d tiles=%u pos=%llu\n",
                    mmq_kernel,index,input_size,output_size,rows,token_tiles,
                    (unsigned long long)(runtime.position+span_begin));
                const std::uint32_t mmq_shared=
                    ((format&&format->mmq_dynamic_shared&&!mmq_min)||mmq_offsets)
                        ?qwen_mmq_dynamic_shared(mmq_shape,mmq_offsets):0u;
                if(full_rows>0&&mmq_threads_override)
                    launch(mmq_kernel,(static_cast<std::uint32_t>(output_size)+127)/128,
                           (static_cast<std::uint32_t>(batch)+127)/128,
                           mmq_threads_override,mmq_args,mmq_shared_override);
                else if(full_rows>0)
                    launch(mmq_kernel,(output_size+mmq_rows-1)/mmq_rows,token_tiles,mmq_threads,mmq_args,mmq_shared);
                if(split_tail){
                    int tail=remainder;
                    auto tail_q8=small_q8+static_cast<std::uint64_t>(full_rows)*input_size;
                    auto tail_scales=small_q8_scales+
                        static_cast<std::uint64_t>(full_rows)*(input_size/32)*sizeof(float);
                    auto tail_output=output+
                        static_cast<std::uint64_t>(full_rows)*output_size*sizeof(float);
                    void*tail_args[]={&matrix,&tail_q8,&tail_scales,&tail_output,
                        &input_size,&output_size,&tail,&scale_stride};
                    const std::uint32_t narrow_shared=(format&&format->mmq_dynamic_shared)
                        ?static_cast<std::uint32_t>(
                            2u*(mmq_shape.rows()+32u)*9u*16u+2u*(mmq_shape.rows()+32u)*4u*sizeof(float))
                        :0u;
                    launch(narrow_name,(output_size+mmq_rows-1)/mmq_rows,1,mmq_threads,tail_args,narrow_shared);
                }
                dense_trace(mmq_kernel);
                return;
            }
            // Reached when the device predates sm_75, where the MMQ kernels
            // would run their emulation instead of real tensor cores.
            if(rows>kQ8RowBatch&&tiled_kernel){
                for(int first=0;first<rows;first+=kQ8TileTokens){
                    int batch=std::min(kQ8TileTokens,rows-first);
                    auto batch_q8=small_q8+static_cast<std::uint64_t>(first)*input_size;
                    auto batch_scales=small_q8_scales+
                        static_cast<std::uint64_t>(first)*(input_size/32)*sizeof(float);
                    auto batch_output=output+
                        static_cast<std::uint64_t>(first)*output_size*sizeof(float);
                    void*tiled_args[]={&matrix,&batch_q8,&batch_scales,&batch_output,
                        &input_size,&output_size,&batch,&scale_stride};
                    launch(tiled_kernel,(output_size+kQ8TileRows-1)/kQ8TileRows,1,256,tiled_args);
                }
                dense_trace(tiled_kernel);
                return;
            }
            // A verify pass's few tokens on the tensor cores, from three up:
            // at two the per-row kernel is as fast. The narrow projections
            // (512 outputs) are eight blocks here and slower than there.
            if(few_rows&&type==8&&rows>2&&rows<=kQ8RowBatch&&output_size>=2048&&
               (input_size&255)==0&&runtime.int8_tensor_cores&&matrix%16==0&&
               small_q8%16==0&&small_q8_scales%8==0&&
               flyweight_gpu_kernel_available("q80_q8_gemm_few")){
                void*few_args[]={&matrix,&small_q8,&small_q8_scales,&output,
                    &input_size,&output_size,&rows,&scale_stride};
                launch("q80_q8_gemm_few",(output_size+63)/64,1,128,few_args);
                dense_trace("q80_q8_gemm_few");
                return;
            }
            if(rows>1&&rows_kernel){
                // The _r2.._r7 twins carry partial[] sized to the batch
                // rather than to kQ8RowBatch; see FLYWEIGHT_Q8_MATVEC_ROWS.
                // The width is the single-row kernel's: the rows kernel walks
                // a row's groups in the same blockDim strides.
                const std::uint32_t rows_block=qwen_q8_matvec_block(input_size);
                for(int first=0;first<rows;first+=kQ8RowBatch){
                    int batch=std::min(kQ8RowBatch,rows-first);
                    const char* batch_kernel=qwen_q8_rows_kernel(rows_kernel,batch);
                    auto batch_q8=small_q8+static_cast<std::uint64_t>(first)*input_size;
                    auto batch_scales=small_q8_scales+
                        static_cast<std::uint64_t>(first)*(input_size/32)*sizeof(float);
                    auto batch_output=output+
                        static_cast<std::uint64_t>(first)*output_size*sizeof(float);
                    void*rows_args[]={&matrix,&batch_q8,&batch_scales,&batch_output,
                        &input_size,&output_size,&batch,&scale_stride};
                    launch(batch_kernel,output_size,1,rows_block,rows_args);
                }
                return;
            }
            for(int row=0;row<rows;++row){
                auto row_q8=small_q8+static_cast<std::uint64_t>(row)*input_size;
                auto row_scales=small_q8_scales+
                    static_cast<std::uint64_t>(row)*(input_size/32)*sizeof(float);
                auto row_output=output+static_cast<std::uint64_t>(row)*output_size*sizeof(float);
                void*matvec_args[]={&matrix,&row_q8,&row_scales,&row_output,
                    &input_size,&output_size};
                launch(q8_kernel,output_size,1,
                       qwen_q8_matvec_block(input_size),matvec_args);
            }
            return;
        }
        if(rows<=8&&type==8){
            if(rows==2){
                void*pair_args[]={&matrix,&input,&output,&input_size,&output_size};
                launch("q8_matvec_transposed_pair",(output_size+7)/8,1,256,
                       pair_args);
                return;
            }
            if(rows==3){
                void*triple_args[]={&matrix,&input,&output,&input_size,&output_size};
                launch("q8_matvec_transposed_triple",(output_size+7)/8,1,256,
                       triple_args);
                return;
            }
            for(int row=0;row<rows;++row){
                const auto row_input=input+
                    static_cast<std::uint64_t>(row)*input_size*sizeof(float);
                const auto row_output=output+
                    static_cast<std::uint64_t>(row)*output_size*sizeof(float);
                if(flyweight_gpu_q8_matvec_transposed(
                       matrix,row_input,row_output,input_size,output_size,
                       runtime.stream)!=0)
                    throw std::runtime_error(
                        "native Qwen rows Q8 projection failed");
            }
            return;
        }
        // Dense NVFP4. weight_scale_2 is 1 when the quantizer folded it into
        // the E4M3 blocks, and the sibling `.scale` value otherwise. The
        // cached cuBLAS path is the Blackwell GEMM; it declines on pre-FP4
        // hardware, on a short chunk, and on staged weights (a staging
        // buffer's address does not identify its contents). The tile kernel
        // takes the same scale and covers every other case, including a
        // spilled block uploaded for this batch.
        if(type==40){
            const float scale=qwen_nvfp4_weight_scale(runtime,index);
            const int tc_min_rows=qwen_nvfp4_prefill_tc_rows(runtime);
            if(!staged&&tc_min_rows>0&&rows>=tc_min_rows&&
               flyweight_gpu_nvfp4_matmul_cublas_cached(
                   matrix,input,output,runtime.stream,
                   input_size,output_size,rows,scale)==0){
                dense_trace("nvfp4_matmul_cublas");
                return;
            }
            void*nvfp4_args[]={&matrix,&input,&output,&input_size,&output_size,
                               &rows,const_cast<float*>(&scale)};
            launch("nvfp4_matmul_tiled",(output_size+31)/32,
                   (static_cast<std::uint32_t>(rows)+31)/32,256,nvfp4_args);
            dense_trace("nvfp4_matmul_tiled");
            return;
        }
        // The reconstruct-in-float batch matmul, one launch for the whole
        // chunk. A format without one (a *future* format: every current type
        // has an entry) pays the per-token fallback below -- 64 launches of a
        // 48-block grid per projection per layer, pure launch latency, which
        // is what IQ1_M's ssm_alpha/ssm_beta measured as the bulk of the
        // prefill "proj" phase before it got its rows kernel.
        // bf16 takes the tiled GEMM once there are tokens to share each weight
        // tile across; bf16_matmul_rows re-reads the matrix per token.
        static const bool bf16_tiled=[]{const char*e=std::getenv("FLYWEIGHT_BF16_TILED");return !e||e[0]!='0';}();
        // A handful of rows -- MTP verify -- reads each weight once for up to
        // eight of them instead of once per token.
        if(bf16_tiled&&type==30&&rows>=2&&rows<16){
            // Under ~1K output rows the warp form leaves the card idle (one
            // block for the 4-row inject); split the columns instead, aiming
            // for ~512 blocks, each at least 1024 columns.
            const bool split=output_size<1024&&input_size>=1024&&input_size%8==0&&
                matrix%16==0&&input%16==0;
            // Many rows of a few hundred columns (the 10240 x 320 up mix) put
            // eight lanes on a row instead of a warp.
            const bool short_rows=!split&&output_size>=2048&&input_size<=512&&
                input_size%8==0&&matrix%16==0&&input%16==0;
            int splits=1,chunk=input_size;
            if(split){
                splits=std::clamp((512+output_size-1)/output_size,1,input_size/1024);
                chunk=((input_size+splits-1)/splits+7)/8*8;
                splits=(input_size+chunk-1)/chunk;
            }
            for(int first=0;first<rows;first+=8){
                int batch=std::min(8,rows-first);
                auto batch_input=input+static_cast<std::uint64_t>(first)*input_size*sizeof(float);
                auto batch_output=output+static_cast<std::uint64_t>(first)*output_size*sizeof(float);
                if(split){
                    if(splits>1&&flyweight_gpu_memset(batch_output,0,
                           static_cast<std::uint64_t>(batch)*output_size*sizeof(float),runtime.stream)!=0)
                        throw std::runtime_error("native Qwen rows bf16 split clear failed");
                    void*args[]={&matrix,&batch_input,&batch_output,&output_size,&input_size,&batch,&chunk};
                    launch("bf16_matvec_rows_split",output_size,static_cast<std::uint32_t>(splits),128,args);
                    continue;
                }
                void*args[]={&matrix,&batch_input,&batch_output,&output_size,&input_size,&batch};
                if(short_rows)launch("bf16_matvec_rows_short",(output_size+31)/32,1,256,args);
                else launch("bf16_matvec_rows_warp",(output_size+7)/8,1,256,args);
            }
            dense_trace(split?"bf16_matvec_rows_split":
                        short_rows?"bf16_matvec_rows_short":"bf16_matvec_rows_warp");
            return;
        }
        if(bf16_tiled&&type==30&&rows>=16){
            void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
            launch("bf16_matmul_tiled64",(output_size+63)/64,
                   (static_cast<std::uint32_t>(rows)+63)/64,256,args);
            dense_trace("bf16_matmul_tiled64");
            return;
        }
        static const bool f32_tiled=[]{const char*e=std::getenv("FLYWEIGHT_F32_TILED");return !e||e[0]!='0';}();
        if(f32_tiled&&type==0&&rows>=16){
            void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
            launch("f32_matmul_tiled64",(output_size+63)/64,
                   (static_cast<std::uint32_t>(rows)+63)/64,256,args);
            dense_trace("f32_matmul_tiled64");
            return;
        }
        if(few_rows&&type==0&&rows>1&&rows<=kQ8RowBatch&&(input_size&3)==0&&
           matrix%16==0&&input%16==0&&!flyweight_backend_is_cpu()&&
           flyweight_gpu_kernel_available("f32_matmul_few")){
            void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
            launch("f32_matmul_few",output_size,1,128,args);
            dense_trace("f32_matmul_few");
            return;
        }
        if(format&&format->matmul_rows){
            void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows};
            using Grid=flyweight::v2::RowsMatmulGrid;
            dense_trace(format->matmul_rows);
            switch(format->matmul_rows_grid){
                case Grid::per_token:
                    launch(format->matmul_rows,output_size,rows,256,args);return;
                case Grid::tiled32:
                    launch(format->matmul_rows,(output_size+31)/32,
                           (static_cast<std::uint32_t>(rows)+31)/32,256,args);return;
                case Grid::quad_pack:
                    launch(format->matmul_rows,output_size,(rows+3)/4,256,args);return;
                case Grid::none:break;
            }
        }
        // Keep an explicit compatibility fallback for future tensor formats.
        for(int token=0;token<rows;++token){
            const auto row_input=input+static_cast<std::uint64_t>(token)*input_size*sizeof(float);
            const auto row_output=output+static_cast<std::uint64_t>(token)*output_size*sizeof(float);
            if(qwen_gpu_matvec_by_type(type,matrix,row_input,row_output,input_size,output_size,runtime.stream)!=0)
                throw std::runtime_error(
                    "native Qwen rows dense projection failed for type "+std::to_string(type)
                    +" ("+std::to_string(input_size)+"x"+std::to_string(output_size)
                    +", "+std::to_string(rows)+" rows"
                    +(matrix?"":", weights are not device-resident")+")");
        }
        return;
    };
    auto add_dim_rows=[&](std::uint64_t target,std::uint64_t source,int dim){float scale=1.0f;int count=rows*dim;void*args[]={&target,&source,&scale,&count};launch("scaled_add",(count+255)/256,1,256,args);};
    auto add_rows=[&](std::uint64_t target,std::uint64_t source){add_dim_rows(target,source,hidden_size);};
    // Muse Glimmer's post-attention and post-FFN norms, which run at a tighter
    // epsilon than the model's own and are applied in place before the residual
    // join. rms_norm_rows reduces per row before writing, so in place is safe.
    const float post_norm_epsilon=1.0e-8f;
    auto post_rms_rows=[&](std::uint64_t values,std::uint64_t weights){
        q8_cached_input=0;q8_cached_width=0;
        int one_centered=0;
        void*args[]={&values,&weights,&values,&rows,const_cast<int*>(&hidden_size),
                     const_cast<float*>(&post_norm_epsilon),&one_centered};
        launch("rms_norm_rows",rows,1,256,args);
    };
    // qwen4exp gated-residual bookends, rows form. Same seam as the decode
    // path: hc_pre_rows replaces the pre-block rms (streams -> `normalized`,
    // raw inject logits parked per row), hc_post_rows replaces the residual
    // add. The buffers slice by span_begin exactly like hidden/residual do,
    // so the two-half pipeline addresses its own rows.
    const int hc_count=static_cast<int>(runtime.model->config.hyper_connection_count);
    const int hc_low_rank=static_cast<int>(runtime.model->config.hyper_connection_low_rank);
    const std::uint64_t hc_wide_size=static_cast<std::uint64_t>(hc_count)*hidden_size;
    const auto hc_streams_base=workspace_layout.streams.address(rows_workspace);
    const auto hc_normed_base=workspace_layout.hc_normed.address(rows_workspace);
    const auto hc_wide_base=workspace_layout.hc_wide.address(rows_workspace);
    const auto hc_low_base=workspace_layout.hc_low.address(rows_workspace);
    const auto hc_gates_base=workspace_layout.hc_gates.address(rows_workspace);
    const auto ple_embed_base=workspace_layout.ple_embed.address(rows_workspace);
    // QSA scratch (qwen4exp): NOT span-sliced -- each span's usage is
    // enqueue-local (projected, consumed, and free before the other span's
    // layer body queues), and the score/slot buffers are single-row anyway.
    const auto qsa_query_base=workspace_layout.qsa_query.address(rows_workspace);
    const auto qsa_keys_base=workspace_layout.qsa_keys.address(rows_workspace);
    const auto qsa_scores_base=workspace_layout.qsa_block_scores.address(rows_workspace);
    const auto qsa_slots_base=workspace_layout.qsa_slots.address(rows_workspace);
    auto hc_slice=[&](std::uint64_t base,std::uint64_t per_row){
        return base+static_cast<std::uint64_t>(span_begin)*per_row*sizeof(float);
    };
    // hc_normed / hc_wide / hc_low are consumed inside hc_pre, so a core
    // sub-span keeps them at the region base (sized for one sub-span).
    auto hc_private_slice=[&](std::uint64_t base,std::uint64_t per_row){
        return span_local?base:hc_slice(base,per_row);
    };
    // A verify pass runs the boundary on the rows twins of decode's
    // fused kernels: hc_post_rows takes the next boundary's norm along and
    // leaves its name in hc_prenormed, the rest of hc_pre is two launches.
    bool hc_fused=false;
    std::uint64_t hc_prenormed=0;
    auto hc_pre_rows=[&](std::uint64_t norm_weights,std::uint64_t down_index,
                         std::uint64_t up_index,std::uint64_t inject_index){
        const bool prenormed=hc_prenormed&&hc_prenormed==norm_weights;
        hc_prenormed=0;
        const auto streams=hc_slice(hc_streams_base,hc_wide_size);
        const auto normed=hc_private_slice(hc_normed_base,hc_wide_size);
        const auto wide=hc_private_slice(hc_wide_base,hc_wide_size);
        const auto low=hc_private_slice(hc_low_base,hc_low_rank);
        const auto gates_raw=hc_slice(hc_gates_base,hc_count);
        // On the GPU the norm also writes the Q8 copy dense_rows would make
        // of `normed` (same bytes; see qwen4_group_rms_q8_rows) and marks it
        // cached, so neither the down projection nor the inject quantizes.
        // FLYWEIGHT_HC_NORM_Q8=0 keeps the separate quantize pass.
        static const bool fused_norm_q8=[]{
            const char*setting=std::getenv("FLYWEIGHT_HC_NORM_Q8");
            return !(setting&&setting[0]=='0');
        }();
        if(prenormed){
            q8_cached_input=normed;q8_cached_width=static_cast<int>(hc_wide_size);
        }else if(fused_norm_q8&&(rows>1||hc_fused)&&!flyweight_backend_is_cpu()&&hidden_size%32==0&&
           flyweight_gpu_kernel_available("qwen4_group_rms_q8_rows")){
            int scale_stride=static_cast<int>(hc_wide_size/32)*2;
            void*norm_args[]={const_cast<std::uint64_t*>(&streams),&norm_weights,
                const_cast<std::uint64_t*>(&normed),&small_q8,&small_q8_scales,
                const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size),
                const_cast<float*>(&epsilon),&scale_stride};
            launch("qwen4_group_rms_q8_rows",hc_count,rows,256,norm_args);
            q8_cached_input=normed;q8_cached_width=static_cast<int>(hc_wide_size);
        }else{
            void*norm_args[]={const_cast<std::uint64_t*>(&streams),&norm_weights,
                const_cast<std::uint64_t*>(&normed),const_cast<int*>(&hc_count),
                const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon)};
            launch("qwen4_group_rms_rows",hc_count,rows,256,norm_args);
        }
        const bool has_inject=inject_index!=std::numeric_limits<std::uint64_t>::max();
        if(hc_fused&&q8_cached_input==normed&&
           qwen_device_type(runtime,down_index)==8&&qwen_device_type(runtime,up_index)==8&&
           (!has_inject||qwen_device_type(runtime,inject_index)==8)){
            std::uint64_t down=runtime.device_tensors[down_index];
            std::uint64_t up=runtime.device_tensors[up_index];
            std::uint64_t inject=has_inject?runtime.device_tensors[inject_index]:0;
            int wide_size=static_cast<int>(hc_wide_size),scale_stride=wide_size/32*2;
            float divisor=static_cast<float>(hc_count);
            void*down_args[]={&small_q8,&small_q8_scales,&down,&inject,
                const_cast<std::uint64_t*>(&low),const_cast<std::uint64_t*>(&gates_raw),
                const_cast<int*>(&hc_low_rank),const_cast<int*>(&hc_count),&wide_size,
                &rows,&scale_stride};
            launch("qwen4_hc_down_inject_q8_rows",
                static_cast<std::uint32_t>((hc_low_rank+(has_inject?hc_count:0)+1)/2),
                1,256,down_args);
            void*up_args[]={const_cast<std::uint64_t*>(&low),&up,
                const_cast<std::uint64_t*>(&normed),const_cast<std::uint64_t*>(&normalized),
                const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size),
                const_cast<int*>(&hc_low_rank),&divisor,&rows};
            launch("qwen4_hc_up_mix_q8_rows",
                static_cast<std::uint32_t>((hidden_size+7)/8),1,256,up_args,
                static_cast<std::uint32_t>(rows*hc_low_rank*sizeof(float)));
            q8_cached_input=0;q8_cached_width=0;
            return;
        }
        dense_rows(down_index,normed,low,
                   static_cast<int>(hc_wide_size),hc_low_rank);
        // The inject reads `normed` as well, so it goes while dense_rows
        // still holds that input's Q8 copy: after the up projection it was
        // quantized a second time, the 4x-hidden-wide one, twice a layer.
        if(has_inject)
            dense_rows(inject_index,normed,gates_raw,
                       static_cast<int>(hc_wide_size),hc_count);
        float divisor=static_cast<float>(hc_count);
        int silu_count=rows*hc_low_rank;
        void*silu_args[]={const_cast<std::uint64_t*>(&low),&silu_count,&divisor};
        launch("qwen4_silu_scale",
               (static_cast<std::uint32_t>(silu_count)+255)/256,1,256,silu_args);
        dense_rows(up_index,low,wide,hc_low_rank,
                   static_cast<int>(hc_wide_size));
        void*mix_args[]={const_cast<std::uint64_t*>(&normed),
            const_cast<std::uint64_t*>(&wide),
            const_cast<std::uint64_t*>(&normalized),
            const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
        launch("qwen4_hc_mix_rows",
               (static_cast<std::uint32_t>(hidden_size)+255)/256,rows,256,mix_args);
        q8_cached_input=0;q8_cached_width=0;
    };
    auto hc_post_rows=[&](std::uint64_t block_output,std::uint64_t next_norm=0){
        const auto streams=hc_slice(hc_streams_base,hc_wide_size);
        const auto gates_raw=hc_slice(hc_gates_base,hc_count);
        hc_prenormed=0;
        if(hc_fused&&next_norm){
            const auto normed=hc_private_slice(hc_normed_base,hc_wide_size);
            int scale_stride=static_cast<int>(hc_wide_size/32)*2;
            void*fused_args[]={const_cast<std::uint64_t*>(&streams),&block_output,
                const_cast<std::uint64_t*>(&gates_raw),&next_norm,
                const_cast<std::uint64_t*>(&normed),&small_q8,&small_q8_scales,
                const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size),
                const_cast<float*>(&epsilon),&scale_stride};
            launch("qwen4_hc_inject_rms_q8_rows",hc_count,rows,256,fused_args);
            hc_prenormed=next_norm;
            return;
        }
        void*inject_args[]={const_cast<std::uint64_t*>(&streams),
            const_cast<std::uint64_t*>(&block_output),
            const_cast<std::uint64_t*>(&gates_raw),
            const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
        launch("qwen4_hc_inject_rows",
               (static_cast<std::uint32_t>(hc_wide_size)+255)/256,rows,256,
               inject_args);
    };
    auto ple_rows=[&](const QwenLayerPlan&layer){
        qwen4_ple_finish(runtime);
        const auto streams=hc_slice(hc_streams_base,hc_wide_size);
        const auto normed=hc_private_slice(hc_normed_base,hc_wide_size);
        const auto wide=hc_private_slice(hc_wide_base,hc_wide_size);
        const auto embed=hc_slice(ple_embed_base,hidden_size);
        const auto gates_raw=hc_slice(hc_gates_base,hc_count);
        dense_rows(layer.ple_key,embed,wide,hidden_size,
                   static_cast<int>(hc_wide_size));
        auto norm_key=runtime.device_tensors[layer.ple_norm_key];
        void*key_args[]={const_cast<std::uint64_t*>(&wide),&norm_key,
            const_cast<std::uint64_t*>(&wide),const_cast<int*>(&hc_count),
            const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon)};
        launch("qwen4_group_rms_rows",hc_count,rows,256,key_args);
        auto norm_query=runtime.device_tensors[layer.ple_norm_query];
        void*query_args[]={const_cast<std::uint64_t*>(&streams),&norm_query,
            const_cast<std::uint64_t*>(&normed),const_cast<int*>(&hc_count),
            const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon)};
        launch("qwen4_group_rms_rows",hc_count,rows,256,query_args);
        void*gate_args[]={const_cast<std::uint64_t*>(&wide),
            const_cast<std::uint64_t*>(&normed),
            const_cast<std::uint64_t*>(&gates_raw),
            const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
        launch("qwen4_ple_gate_rows",hc_count,rows,256,gate_args);
        // value borrows `normalized`; hc_pre_rows rewrites it right after.
        dense_rows(layer.ple_value,embed,normalized,hidden_size,hidden_size);
        void*gv_args[]={const_cast<std::uint64_t*>(&normalized),
            const_cast<std::uint64_t*>(&gates_raw),
            const_cast<std::uint64_t*>(&wide),
            const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
        launch("qwen4_ple_gv_rows",
               (static_cast<std::uint32_t>(hc_wide_size)+255)/256,rows,256,gv_args);
        auto norm_conv=runtime.device_tensors[layer.ple_norm_conv];
        void*gvn_args[]={const_cast<std::uint64_t*>(&wide),&norm_conv,
            const_cast<std::uint64_t*>(&normed),const_cast<int*>(&hc_count),
            const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon)};
        launch("qwen4_group_rms_rows",hc_count,rows,256,gvn_args);
        const auto&conv=runtime.model->tensors[layer.ple_conv];
        int kernel_size=static_cast<int>(conv.shape[0]);
        int dilation=static_cast<int>(std::max<std::uint32_t>(
            runtime.model->config.ple_ngram_size,1));
        int channels=static_cast<int>(hc_wide_size);
        auto conv_weights=runtime.device_tensors[layer.ple_conv];
        std::uint64_t conv_state=runtime.state+layer.state_third;
        // MTP fold capture: the conv's per-row inputs, so a rejected round can
        // replay this ring over the accepted prefix (qwen_mtp_fold_delta_state).
        if(runtime.mtp_fold_capture&&span_begin==0&&rows<=8&&layer.mtp_retain_ple&&
           flyweight_gpu_copy_device(runtime.state+layer.mtp_retain_ple,normed,
               static_cast<std::uint64_t>(rows)*channels*sizeof(float),runtime.stream)!=0)
            throw std::runtime_error("native MTP PLE retention copy failed");
        void*conv_args[]={const_cast<std::uint64_t*>(&normed),&conv_weights,
            &conv_state,const_cast<std::uint64_t*>(&normed),&rows,&channels,
            &kernel_size,&dilation};
        launch("qwen4_ple_conv_sequence",
               (static_cast<std::uint32_t>(channels)+255)/256,1,256,conv_args);
        int add_count=rows*static_cast<int>(hc_wide_size);
        void*add_args[]={const_cast<std::uint64_t*>(&streams),
            const_cast<std::uint64_t*>(&wide),
            const_cast<std::uint64_t*>(&normed),&add_count};
        launch("qwen4_ple_add",
               (static_cast<std::uint32_t>(add_count)+255)/256,1,256,add_args);
        q8_cached_input=0;q8_cached_width=0;
    };
    if(flyweight_gpu_upload(token_device,input_tokens,rows*sizeof(std::uint32_t),runtime.stream)!=0)throw std::runtime_error("native Qwen rows token upload failed");
    const auto embedding=qwen_stage_embedding_rows(runtime,input_tokens,rows);
    // Staged rows arrive in chunk order, so they are gathered by the identity
    // permutation rather than by the real token ids in token_device.
    const auto embedding_index=runtime.embeddings_host_resident
        ?runtime.embedding_row_index:token_device;
    void*embedding_args[]={const_cast<std::uint64_t*>(&embedding),const_cast<std::uint64_t*>(&embedding_index),&hidden,&rows,const_cast<int*>(&hidden_size)};
    launch(qwen_embedding_kernel(qwen_device_type(runtime,runtime.token_embeddings),true),(hidden_size+255)/256,rows,256,embedding_args);
    // Image tokens take the vision tower's rows in place of their pad
    // embedding.
    qwen_image_rows_apply(runtime,runtime.position,rows,hidden,hidden_size,0,false);
    if(runtime.qwen4exp){
        // Streams init for the whole batch, and the chunk's n-gram gathers
        // staged up front so the PLE layer finds them uploaded.
        void*init_args[]={const_cast<std::uint64_t*>(&hidden),
            const_cast<std::uint64_t*>(&hc_streams_base),
            const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
        launch("qwen4_hc_init_rows",
               (static_cast<std::uint32_t>(hc_wide_size)+255)/256,rows,256,
               init_args);
        if(runtime.ple_table!=std::numeric_limits<std::uint64_t>::max()&&
           !runtime.model->config.ple_layers.empty()){
            // Timed because it is the one large cost the prefill split could
            // not see: the gpu_* event pairs are unavailable under the
            // pipelined driver, so everything that was not the CPU expert
            // phase landed in one unattributed bucket. This is host work, so a
            // steady_clock reads it in either driver.
            const auto ple_started=std::chrono::steady_clock::now();
            // A verify pass collects its reads at the first PLE layer, with
            // the layers before it already on the GPU.
            if(!output_tokens||rows>static_cast<int>(QwenDoorbellState::kMaxRows)||
               !qwen4_ple_begin_rows(runtime,input_tokens,rows,ple_embed_base))
                qwen4_stage_ple_embed_rows(runtime,input_tokens,rows,ple_embed_base);
            runtime.prefill_ple_nanoseconds+=
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-ple_started).count();
        }
    }
    // Muse Glimmer RMS-normalizes the raw embedding, with no learned weight,
    // before the first block. The decode path does the same; a row batch that
    // skipped it would disagree with token-by-token prefill immediately.
    if(runtime.muse){
        int norm_rows=rows,width=hidden_size;
        void*norm_args[]={const_cast<std::uint64_t*>(&hidden),
                          const_cast<std::uint64_t*>(&hidden),&norm_rows,&width,
                          const_cast<float*>(&epsilon)};
        launch("gemma_head_rms",rows,1,256,norm_args);
    }
    auto*staging=static_cast<std::uint8_t*>(runtime.host_staging);
    const bool prune_experts=expert_policy.route_pruning_allowed()&&
        (runtime.options.expert_top_k>0||(runtime.options.expert_top_p>0.0f&&runtime.options.expert_top_p<1.0f));
    std::vector<float>gpu_weights_store(gpu_table_entries);
    std::vector<float>gpu_gate_scales_store(gpu_table_entries),gpu_up_scales_store(gpu_table_entries);
    std::vector<std::uint64_t>gate_pointers_store(gpu_table_entries),up_pointers_store(gpu_table_entries),down_pointers_store(gpu_table_entries);
    std::vector<std::int32_t>gpu_counts_store(total_rows);
    // Span views over the stores and the host staging regions, re-sliced by
    // install_span below just like the device regions.
    float*gpu_weights=gpu_weights_store.data();
    float*gpu_gate_scales=gpu_gate_scales_store.data();
    float*gpu_up_scales=gpu_up_scales_store.data();
    std::uint64_t*gate_pointers=gate_pointers_store.data();
    std::uint64_t*up_pointers=up_pointers_store.data();
    std::uint64_t*down_pointers=down_pointers_store.data();
    std::int32_t*gpu_counts=gpu_counts_store.data();
    auto*selected_host=reinterpret_cast<std::int32_t*>(
        staging+host_layout.selected.offset);
    auto*weights_host=reinterpret_cast<float*>(
        staging+host_layout.weights.offset);
    auto*input_host=reinterpret_cast<float*>(
        staging+host_layout.input.offset);
    auto*activated_host=reinterpret_cast<float*>(
        staging+host_layout.activated.offset);
    auto*down_host=reinterpret_cast<float*>(
        staging+host_layout.down_input.offset);
    auto*output_host=reinterpret_cast<float*>(
        staging+host_layout.output.offset);
    // One contiguous slice of the row batch, carried through the three phase
    // functions below. The driver runs a single full-range span today; a
    // two-half schedule swaps two of these through the same functions, so a
    // span owns everything that is per-half state: its row range, which of the
    // two ping-pong buffers holds its current layer input, and the pager clock
    // that spans cpu_phase into queue_combine.
    struct RowsSpan{
        int begin;int count;
        std::uint64_t hidden;std::uint64_t residual;
        // Which route event this span records and waits on. The two-half
        // schedule gives each half its own event; sharing one would re-record
        // it from the other half's core and stretch this half's route wait
        // over work it does not depend on.
        std::uint64_t route_event;
        // This span's expert-GEMM scratch slice (halves get disjoint
        // slices). The streamed weights themselves live in per-layer arena
        // slices shared by both halves; see StagedLayer below.
        std::uint64_t stream_scratch;
        // Whether cpu_phase queued GPU expert work whose accumulator
        // queue_combine must fold into the residual.
        bool gpu_experts;
        std::chrono::steady_clock::time_point pager_started;
        // Set by cpu_phase when the routed sum it left in output_host is
        // latent-width rows (Nemotron H) that queue_combine must project
        // back up through this layer's ffn_latent_up.
        const QwenLayerPlan* latent_layer=nullptr;
        bool cpu_ran=false;
        // How the span addresses the scratch regions that the sub-span layout
        // (prefill_core_rows) shrinks. Hand-off and state regions are always
        // addressed by absolute row.
        //   absolute: row * scratch stride, every region chunk-sized;
        //   core:     a core sub-span -- private scratch starts at the region
        //             base, the regions being sized for one sub-span;
        //   experts:  the expert phase and the combine -- `first`, `fourth`
        //             and the Q8 rows at the hidden-width stride they use there.
        enum class Addressing{absolute,core,experts};
        Addressing addressing=Addressing::absolute;
        // A core sub-span leaves its routes and its expert input on the
        // device: core_sub_spans brings the whole span's back after the last
        // sub-span, and the one-chunk tier, whose experts all run on the GPU,
        // leaves the input there (input_on_host) unless a CPU sweep turns out
        // to need it. The input is 8 KB a row; sent per sub-span it idled the
        // stream for 190 ms of a 14.7K-token prompt and moved 4.8 GB.
        bool routes_deferred=false;
        bool input_on_host=true;
    };
    // Prefill expert streaming stages one expert set per layer, chosen by
    // whichever half reaches the layer first, into the arena slice of the
    // layer's parity; the other half reuses it with its own token lists.
    // Both halves route to nearly the same experts, so sharing halves the
    // host pack and the PCIe bytes for the same GPU share. Two slices give
    // layer L+1's upload a slice whose last reader (layer L-1's GEMMs) is
    // long done. The serial driver (one span: a chunk too short to halve)
    // uses the same two slices, because a chunk's slice events and mirror
    // slots must line up with the previous chunk's -- a whole-arena upload
    // waiting on slice 0's fences alone raced the previous chunk's last odd
    // layer, which was still reading slice 1 and draining its mirror slot.
    // Uploads ride the prefetch stream: upload_ready fences
    // the compute stream before the GEMMs read staged weights, consumed
    // fences the prefetch stream before a later layer overwrites the slice.
    struct StreamGroup{int expert;std::uint64_t matrix;int offset;int count;};
    struct StagedLayer{
        std::int64_t layer=-1;
        std::vector<StreamGroup> groups;
        std::vector<std::int32_t> group_of;
    };
    // One record per arena slice (layer parity): staging layer L+1 ahead of
    // its routing must not displace layer L's record while the other half
    // has yet to reach layer L.
    StagedLayer staged_layers[2];
    // The leader half's pack+upload runs on a worker while the engine thread
    // sweeps its CPU experts; the GEMM enqueue joins it first. Disabled by
    // FLYWEIGHT_STREAM_WORKER=0 (inline pack, for A/B).
    static const bool stream_worker_enabled=[]{
        const char*setting=std::getenv("FLYWEIGHT_STREAM_WORKER");
        return !setting||setting[0]!='0';
    }();
    static const int stream_worker_threads=[]{
        const char*setting=std::getenv("FLYWEIGHT_STREAM_WORKER_THREADS");
        const int value=setting?std::atoi(setting):4;
        return std::max(1,std::min(value,16));
    }();
    std::thread stream_worker;
    std::exception_ptr stream_worker_error;
    // An exception between the worker's start and its join (the CPU sweep
    // refusing a shape, a cancelled prompt) must unwind as an error, not
    // terminate the process from the thread's destructor.
    struct StreamWorkerJoin{
        std::thread&thread;
        ~StreamWorkerJoin(){if(thread.joinable())thread.join();}
    } stream_worker_join{stream_worker};
    const int stream_slice_count=2;
    const std::uint64_t stream_slice_bytes=
        stream_arena_bytes/static_cast<std::uint64_t>(stream_slice_count)
        /flyweight::v2::workspace::kDeviceAlignment
        *flyweight::v2::workspace::kDeviceAlignment;
    // Stream-ahead: when one arena slice holds every routed expert of a
    // layer, the staged set no longer depends on the routes, so the upload
    // does not have to wait for them. Layer L+1's experts go out in id order
    // as soon as layer L's expert phase has run on the host, and ride the
    // prefetch stream under layer L's GEMMs and layer L+1's core; the
    // reactive path staged after routing and left the compute stream idle
    // for the whole pack and copy (about 1.5 s of a 4096-row chunk on
    // Qwen4-35B-A3B Q6_K). Below kAheadMinRows a chunk routes to too few
    // experts for a whole layer's upload to pay. FLYWEIGHT_STREAM_AHEAD=0
    // keeps the reactive staging for A/B.
    static const bool stream_ahead_enabled=[]{
        const char*setting=std::getenv("FLYWEIGHT_STREAM_AHEAD");
        return !setting||setting[0]!='0';
    }();
    static const int stream_ahead_min_rows=[]{
        const char*setting=std::getenv("FLYWEIGHT_STREAM_AHEAD_MIN_ROWS");
        const int value=setting?std::atoi(setting):1024;
        return std::max(1,value);
    }();
    static const int stream_ahead_threads=[]{
        const char*setting=std::getenv("FLYWEIGHT_STREAM_AHEAD_THREADS");
        const int value=setting?std::atoi(setting):8;
        return std::max(1,std::min(value,32));
    }();
    struct AheadWorker{
        std::thread thread;
        std::exception_ptr error;
        // The layer whose upload_ready fence the compute stream still owes.
        std::int64_t layer=-1;
        ~AheadWorker(){if(thread.joinable())thread.join();}
    } ahead;
    auto stream_role_supported=[&](const QwenLayerPlan&plan,int role,int in_size){
        const auto type=runtime.model->tensors[plan.expert_tensors[role]].type;
        if(type==40)
            return flyweight_gpu_kernel_available("nvfp4_matmul_rows")!=0;
        const auto*format=flyweight::v2::qwen_format(type);
        if(!format)return false;
        if(format->matmul_q8_mmq&&runtime.int8_tensor_cores&&(in_size&255)==0)
            return true;
        return format->matmul_rows!=nullptr&&
            format->matmul_rows_grid!=flyweight::v2::RowsMatmulGrid::per_token;
    };
    auto stage_ahead=[&](std::uint32_t layer_number){
        if(!stream_ahead_enabled||runtime.nemotron||!stream_slice_bytes||
           !stream_mirror||experts<=0||
           total_rows<stream_ahead_min_rows||
           expert_phase!=flyweight::v2::ExpertExecutionPhase::prefill||
           !(expert_policy.hybrid_prefill_cpu||
             !expert_policy.routed_gpu_execution_allowed())||
           layer_number>=runtime.layers.size()||ahead.thread.joinable())
            return;
        const int slice=static_cast<int>(layer_number&1u);
        auto&record=staged_layers[slice];
        if(record.layer==static_cast<std::int64_t>(layer_number))return;
        const auto&plan=runtime.layers[layer_number];
        if(plan.dense_ffn)return;
        if(plan.expert_count&&static_cast<int>(plan.expert_count)!=experts)return;
        for(int role=0;role<3;++role)
            if(plan.expert_tensors[role]>=runtime.model->tensors.size())return;
        if(!stream_role_supported(plan,0,hidden_size)||
           !stream_role_supported(plan,1,hidden_size)||
           !stream_role_supported(plan,2,intermediate))return;
        std::uint64_t role_bytes[3],role_offset[3],triple_bytes=0;
        const unsigned char*role_source[3];
        bool all_nvfp4=true;
        for(int role=0;role<3;++role){
            const auto&tensor=runtime.model->tensors[plan.expert_tensors[role]];
            role_bytes[role]=tensor.size/experts;
            role_offset[role]=triple_bytes;
            triple_bytes+=role_bytes[role];
            role_source[role]=tensor_data(*runtime.model,tensor);
            all_nvfp4=all_nvfp4&&tensor.type==40;
        }
        const auto stride=device_align(triple_bytes);
        const auto total=static_cast<std::uint64_t>(experts)*stride;
        if(!triple_bytes||total>stream_slice_bytes)return;
        // The GEMM kernels of every other format have no seam for a
        // per-expert scale; a layer that carries one stays reactive, where
        // its scaled experts fall to the CPU.
        if(!all_nvfp4)
            for(int expert=0;expert<experts;++expert)
                if(qwen_expert_role_scale(runtime,plan.expert_gate_scale,expert)!=1.0f||
                   qwen_expert_role_scale(runtime,plan.expert_up_scale,expert)!=1.0f||
                   qwen_expert_role_scale(runtime,plan.expert_down_scale,expert)!=1.0f)
                    return;
        const std::uint64_t slice_base=stream_arena+
            static_cast<std::uint64_t>(slice)*stream_slice_bytes;
        const auto upload_ready=slice
            ?runtime.stream_upload_event_pipeline:runtime.stream_upload_event;
        const auto consumed=slice
            ?runtime.stream_consumed_event_pipeline:runtime.stream_consumed_event;
        // The slice's last readers are the GEMMs of the layer two back.
        if(flyweight_gpu_stream_wait_event(runtime.prefetch_stream,consumed)!=0)
            throw std::runtime_error(
                "native Qwen prefill expert stream fence failed");
        record.groups.clear();
        record.groups.reserve(static_cast<std::size_t>(experts));
        record.group_of.resize(static_cast<std::size_t>(experts));
        for(int expert=0;expert<experts;++expert){
            record.group_of[expert]=expert;
            record.groups.push_back(
                {expert,slice_base+static_cast<std::uint64_t>(expert)*stride,0,0});
        }
        record.layer=static_cast<std::int64_t>(layer_number);
        runtime.prefill_streamed_bytes+=static_cast<std::uint64_t>(experts)*triple_bytes;
        ahead.layer=static_cast<std::int64_t>(layer_number);
        ahead.error=nullptr;
        static const bool direct_dma=[]{
            const char*setting=std::getenv("FLYWEIGHT_STREAM_DIRECT_DMA");
            return !setting||setting[0]!='0';
        }();
        if(direct_dma&&plan.expert_dma){
            // Registered pages: each role is already one contiguous run of
            // experts in id order, so three copies move the layer.
            for(int role=0;role<3;++role)
                for(int expert=0;expert<experts;++expert)
                    if(flyweight_gpu_upload(
                           slice_base+static_cast<std::uint64_t>(expert)*stride+
                               role_offset[role],
                           role_source[role]+
                               static_cast<std::uint64_t>(expert)*role_bytes[role],
                           role_bytes[role],runtime.prefetch_stream)!=0)
                        throw std::runtime_error(
                            "native Qwen prefill expert stream DMA failed");
            if(flyweight_gpu_event_record(upload_ready,runtime.prefetch_stream)!=0)
                throw std::runtime_error(
                    "native Qwen prefill expert stream fence failed");
            return;
        }
        auto&mirror_uploads=runtime.stream_mirror_uploads[slice];
        const int slot=static_cast<int>(
            mirror_uploads%static_cast<std::uint64_t>(stream_mirror_slots));
        const auto mirror_event=runtime.stream_mirror_events[slice][slot];
        auto*mirror=static_cast<unsigned char*>(stream_mirror)+
            static_cast<std::uint64_t>(slot)*stream_arena_bytes+
            (slice_base-stream_arena);
        if(mirror_uploads>=static_cast<std::uint64_t>(stream_mirror_slots)&&
           flyweight_gpu_event_sync(mirror_event)!=0)
            throw std::runtime_error(
                "native Qwen prefill expert stream mirror sync failed");
        ++mirror_uploads;
        static const bool copy_nt=(flyweight_cpu_features()&2u)!=0&&
            !(std::getenv("FLYWEIGHT_STREAM_COPY_NT")&&
              std::getenv("FLYWEIGHT_STREAM_COPY_NT")[0]=='0');
        const std::int64_t tasks=static_cast<std::int64_t>(experts)*3;
        auto pack=[&runtime,mirror,stride,total,slice_base,mirror_event,upload_ready,
                   tasks,
                   source_0=role_source[0],source_1=role_source[1],source_2=role_source[2],
                   offset_0=role_offset[0],offset_1=role_offset[1],offset_2=role_offset[2],
                   bytes_0=role_bytes[0],bytes_1=role_bytes[1],bytes_2=role_bytes[2]](){
            const unsigned char*source[3]={source_0,source_1,source_2};
            const std::uint64_t offset[3]={offset_0,offset_1,offset_2};
            const std::uint64_t bytes[3]={bytes_0,bytes_1,bytes_2};
            qwen_stream_pack_roles(mirror,stride,source,offset,bytes,tasks,
                                   stream_ahead_threads,copy_nt);
            if(flyweight_gpu_upload(slice_base,mirror,total,runtime.prefetch_stream)!=0||
               flyweight_gpu_event_record(mirror_event,runtime.prefetch_stream)!=0||
               flyweight_gpu_event_record(upload_ready,runtime.prefetch_stream)!=0)
                throw std::runtime_error(
                    "native Qwen prefill expert stream upload failed");
        };
        ahead.thread=std::thread([&error=ahead.error,pack=std::move(pack)](){
            try{pack();}
            catch(...){error=std::current_exception();}
        });
    };
    // The first reader of an ahead-staged layer owes the compute stream the
    // wait on its upload; called before that layer's GEMMs are queued.
    auto join_ahead=[&](std::uint32_t layer_number){
        if(ahead.layer!=static_cast<std::int64_t>(layer_number))return;
        if(ahead.thread.joinable())ahead.thread.join();
        ahead.layer=-1;
        if(ahead.error)std::rethrow_exception(ahead.error);
        const auto upload_ready=(layer_number&1u)
            ?runtime.stream_upload_event_pipeline:runtime.stream_upload_event;
        if(flyweight_gpu_stream_wait_event(runtime.stream,upload_ready)!=0)
            throw std::runtime_error(
                "native Qwen prefill expert stream fence failed");
    };
    const auto scratch_stride=static_cast<std::uint64_t>(runtime.scratch_elements);
    auto install_span=[&](const RowsSpan&span){
        rows=span.count;
        span_begin=span.begin;
        span_local=span.addressing==RowsSpan::Addressing::core;
        const auto row=static_cast<std::uint64_t>(span.begin);
        const auto core_row=span.addressing==RowsSpan::Addressing::absolute?row:0;
        hidden=span.hidden+row*hidden_size*sizeof(float);
        residual=span.residual+row*hidden_size*sizeof(float);
        normalized=workspace_layout.normalized.address(rows_workspace)+row*hidden_size*sizeof(float);
        first=workspace_layout.first.address(rows_workspace)+core_row*scratch_stride*sizeof(float);
        second=workspace_layout.second.address(rows_workspace)+core_row*scratch_stride*sizeof(float);
        third=workspace_layout.third.address(rows_workspace)+core_row*scratch_stride*sizeof(float);
        fourth=workspace_layout.fourth.address(rows_workspace)+core_row*scratch_stride*sizeof(float);
        shexp_out=sub_spans
            ?workspace_layout.shexp_out.address(rows_workspace)+row*hidden_size*sizeof(float)
            :third;
        router_logits=workspace_layout.router_logits.address(rows_workspace)+row*experts*sizeof(float);
        selected_device=workspace_layout.selected_device.address(rows_workspace)+row*top_k*sizeof(std::int32_t);
        route_weights=workspace_layout.route_weights.address(rows_workspace)+row*top_k*sizeof(float);
        gpu_activated=workspace_layout.gpu_activated.address(rows_workspace)+row*top_k*intermediate*sizeof(float);
        small_q8=workspace_layout.rows_q8.address(rows_workspace)+core_row*scratch_stride;
        small_q8_scales=workspace_layout.rows_q8_scales.address(rows_workspace)+core_row*(scratch_stride/32+1)*sizeof(float);
        if(span.addressing==RowsSpan::Addressing::experts){
            // The upload staging and the routed accumulator are hidden-wide
            // rows, and the Q8 rows carry hidden bytes plus (hidden/32)*2
            // half scales each.
            first=workspace_layout.first.address(rows_workspace)+row*hidden_size*sizeof(float);
            fourth=workspace_layout.fourth.address(rows_workspace)+row*hidden_size*sizeof(float);
            small_q8=workspace_layout.rows_q8.address(rows_workspace)+row*hidden_size;
            small_q8_scales=workspace_layout.rows_q8_scales.address(rows_workspace)+
                row*(static_cast<std::uint64_t>(hidden_size)/32)*2*sizeof(std::uint16_t);
        }
        gpu_gate_table=workspace_layout.gpu_gate_table.address(rows_workspace)+row*top_k*sizeof(std::uint64_t);
        gpu_up_table=workspace_layout.gpu_up_table.address(rows_workspace)+row*top_k*sizeof(std::uint64_t);
        gpu_down_table=workspace_layout.gpu_down_table.address(rows_workspace)+row*top_k*sizeof(std::uint64_t);
        gpu_weight_table=workspace_layout.gpu_weight_table.address(rows_workspace)+row*top_k*sizeof(float);
        gpu_gate_scale_table=workspace_layout.gpu_gate_scale_table.address(rows_workspace)+row*top_k*sizeof(float);
        gpu_up_scale_table=workspace_layout.gpu_up_scale_table.address(rows_workspace)+row*top_k*sizeof(float);
        gpu_count_table=workspace_layout.gpu_count_table.address(rows_workspace)+row*sizeof(std::int32_t);
        gpu_weights=gpu_weights_store.data()+row*top_k;
        gpu_gate_scales=gpu_gate_scales_store.data()+row*top_k;
        gpu_up_scales=gpu_up_scales_store.data()+row*top_k;
        gate_pointers=gate_pointers_store.data()+row*top_k;
        up_pointers=up_pointers_store.data()+row*top_k;
        down_pointers=down_pointers_store.data()+row*top_k;
        gpu_counts=gpu_counts_store.data()+row;
        selected_host=reinterpret_cast<std::int32_t*>(
            staging+host_layout.selected.offset)+row*top_k;
        weights_host=reinterpret_cast<float*>(
            staging+host_layout.weights.offset)+row*top_k;
        input_host=reinterpret_cast<float*>(
            staging+host_layout.input.offset)+row*hidden_size;
        activated_host=reinterpret_cast<float*>(
            staging+host_layout.activated.offset)+row*top_k*intermediate;
        down_host=reinterpret_cast<float*>(
            staging+host_layout.down_input.offset)+row*top_k*hidden_size;
        output_host=reinterpret_cast<float*>(
            staging+host_layout.output.offset)+row*hidden_size;
    };
    // The same GPU-event split (core / router / transfer) answers "is
    // route_wait real GPU work or a bubble?" for MTP verification, which is
    // the phase that currently stalls more than decode. Opt in with
    // FLYWEIGHT_MTP_PROFILE=1; it accumulates into the prefill_gpu_* counters,
    // so a probe must snapshot them between the prefill and decode phases.
    static const bool verify_profile=
        std::getenv("FLYWEIGHT_MTP_PROFILE")!=nullptr;
    // The event split cannot describe two interleaved halves (each half would
    // re-record the other's start/end markers), so the pipelined driver keeps
    // only the host-side counters and leaves the prefill_gpu_* split at zero.
    const bool profile_prefill=!pipelined&&!sub_spans&&
        ((runtime.prefill_profile&&expert_policy.records_prefill_frequency())||
         (verify_profile&&
          expert_phase==flyweight::v2::ExpertExecutionPhase::verification));
    static const bool trace_phases=std::getenv("FLYWEIGHT_PREFILL_TRACE")
        &&std::getenv("FLYWEIGHT_PREFILL_TRACE")[0]=='2';
    auto phase_clock=std::chrono::steady_clock::now();
    auto phase=[&](std::uint32_t layer_number,const char*name){
        if(!trace_phases)return;
        flyweight_gpu_stream_sync(runtime.stream);
        const auto now=std::chrono::steady_clock::now();
        std::fprintf(stderr,"[phase] rows %d layer %2u %-10s %.1fms\n",rows,layer_number,name,
            std::chrono::duration_cast<std::chrono::nanoseconds>(now-phase_clock).count()/1e6);
        phase_clock=now;
    };
    // Phase one of a layer: everything queued to the GPU with no host
    // synchronization -- norms, DeltaNet/attention, the router and its result
    // downloads, the route event, and the shared expert. Dense feed-forward
    // layers complete entirely here (including their residual join) and return
    // false; a MoE layer returns true with its routed-expert work pending for
    // cpu_phase and queue_combine.
    // A verify pass on the decode doorbell (see bell_layer): the split, the
    // CPU's misses and the sum need no host turn between layers, so a layer's
    // position-independent parts replay from graphs. `core_part` picks what
    // queue_core enqueues: all of it, or an attention layer's projections
    // (head), what depends on the position (mixer), or the rest (tail).
    const bool bell_rows=output_tokens&&runtime.qwen4exp&&!runtime.route_prior_mask&&
        qwen_doorbell_rows(runtime,expert_policy,top_k,total_rows);
    static const bool hc_fused_enabled=[]{
        const char*setting=std::getenv("FLYWEIGHT_HC_FUSED");
        return !setting||setting[0]!='0';
    }();
    hc_fused=hc_fused_enabled&&runtime.qwen4exp&&output_tokens&&total_rows<=8&&
        !flyweight_backend_is_cpu()&&hc_count<=4&&hidden_size%32==0&&
        hc_low_rank%32==0&&hc_low_rank<=256&&
        flyweight_gpu_kernel_available("qwen4_group_rms_q8_rows")&&
        flyweight_gpu_kernel_available("qwen4_hc_inject_rms_q8_rows")&&
        flyweight_gpu_kernel_available("qwen4_hc_down_inject_q8_rows")&&
        flyweight_gpu_kernel_available("qwen4_hc_up_mix_q8_rows");
    enum class CorePart{all,head,mixer,tail};
    CorePart core_part=CorePart::all;
    bool core_ple=true;
    // FLYWEIGHT_VERIFY_FUSED: 1 the sparse-attention layers' single graph, 2
    // the fused routing and shared-expert steps; 3, both, by default.
    static const int verify_fused=[]{
        const char*setting=std::getenv("FLYWEIGHT_VERIFY_FUSED");
        return setting?std::atoi(setting):3;
    }();
    // Whether a doorbell pass can run this sparse-attention layer's mixer
    // through qsa_verify_prepare: every row past the indexer budget on the
    // row-tile path (see qsa_row_tile below), text only, in the shapes the
    // kernels are written for. Returns the attention tile, 0 when it cannot.
    auto qsa_whole_tile=[&](const QwenLayerPlan&layer)->int{
        const auto&config=runtime.model->config;
        if(!(verify_fused&1)||!bell_rows||flyweight_backend_is_cpu()||rows>kQ8RowBatch||
           !qwen_qsa_layer(runtime,layer)||!runtime.image_spans.empty()||
           runtime.options.cache_type_k!=3||runtime.options.cache_type_v!=3||
           config.indexer_head_count!=4||config.indexer_key_length!=128||
           runtime.position+static_cast<std::uint64_t>(rows)>layer.cache_capacity||
           !qwen_qsa_selecting(runtime,layer,runtime.position)||
           !flyweight_gpu_kernel_available("qsa_verify_prepare")||
           !flyweight_gpu_kernel_available("qsa_attention_row_tiles_gqa_q8_256"))
            return 0;
        for(const char*name:{"FLYWEIGHT_VERIFY_ATTENTION_ROWS","FLYWEIGHT_QSA_BATCHED","FLYWEIGHT_ROPE_ROWS"}){
            const char*setting=std::getenv(name);
            if(setting&&setting[0]=='0')return 0;
        }
        const int heads=static_cast<int>(config.attention_heads);
        const int kv_heads=static_cast<int>(config.attention_kv_heads);
        const int head_dim=static_cast<int>(
            runtime.model->tensors[layer.static_tensors[2]].shape[1]/kv_heads);
        const int ratio=static_cast<int>(layer.qsa_ratio);
        if(head_dim!=256||heads!=kv_heads*8)return 0;
        return kv_q8x_rows_tile_tokens(runtime,
            static_cast<int>(config.indexer_top_k)/ratio*ratio+ratio-1,
            rows,head_dim,heads,kv_heads);
    };
    // That mixer: from the projections in `first`, `second`, `third` and the
    // indexer's to the gated attention output in `third`, five launches whose
    // arguments are the same every pass. The position is read from the
    // doorbell's device memory.
    auto qsa_whole_mixer=[&](const QwenLayerPlan&layer,int tile){
        // FLYWEIGHT_QSA_TRACE=1: proof this path ran.
        if(std::getenv("FLYWEIGHT_QSA_TRACE")){
            static bool shown=false;
            if(!shown){shown=true;
                std::fprintf(stderr,"[qsa] whole layer: rows=%d\n",rows);}
        }
        const auto&config=runtime.model->config;
        int heads=static_cast<int>(config.attention_heads);
        int kv_heads=static_cast<int>(config.attention_kv_heads);
        int head_dim=256,index_heads=4,key_len=128;
        int rotary=static_cast<int>(config.rotary_dimension?config.rotary_dimension:head_dim);
        int index_rotary=std::min(rotary,key_len);
        int capacity=static_cast<int>(layer.cache_capacity),ratio=static_cast<int>(layer.qsa_ratio);
        float theta=config.rope_freq_base?config.rope_freq_base:1000000.0f;
        float scale=1.0f/std::sqrt(static_cast<float>(head_dim));
        dense_rows(layer.indexer_q,normalized,qsa_query_base,hidden_size,index_heads*key_len);
        std::uint64_t position=QwenDoorbellHits(runtime.doorbell.hits).position;
        std::uint64_t projected_q=first,projected_k=second,projected_v=third;
        std::uint64_t index_queries=qsa_query_base,raw=qsa_keys_base;
        std::uint64_t qnorm=runtime.device_tensors[layer.static_tensors[5]];
        std::uint64_t knorm=runtime.device_tensors[layer.static_tensors[6]];
        std::uint64_t index_qnorm=runtime.device_tensors[layer.indexer_q_norm];
        std::uint64_t index_knorm=runtime.device_tensors[layer.indexer_k_norm];
        std::uint64_t queries=fourth;
        std::uint64_t gates=fourth+static_cast<std::uint64_t>(rows)*heads*head_dim*sizeof(float);
        std::uint64_t cache_keys=runtime.state+layer.state_first;
        std::uint64_t cache_values=runtime.state+layer.state_second;
        std::uint64_t ring=runtime.state+layer.qsa_ring,blocks=runtime.state+layer.qsa_blocks;
        void*prepare_args[]={&position,&projected_q,&projected_k,&projected_v,&index_queries,&raw,
            &qnorm,&knorm,&index_qnorm,&index_knorm,&queries,&gates,&cache_keys,&cache_values,
            &ring,&blocks,&rows,&heads,&kv_heads,&index_heads,&key_len,&rotary,&index_rotary,
            &capacity,&ratio,const_cast<float*>(&theta),const_cast<float*>(&epsilon)};
        launch("qsa_verify_prepare",static_cast<std::uint32_t>(
            rows*(heads+2*kv_heads+index_heads)+1),1,256,prepare_args);
        std::uint64_t scores=qsa_scores_base,slots=qsa_slots_base;
        int score_stride=static_cast<int>(layer.cache_capacity/ratio+1);
        int budget_blocks=static_cast<int>(config.indexer_top_k)/ratio;
        int slot_stride=budget_blocks*ratio+ratio-1;
        std::uint64_t counts=slots+static_cast<std::uint64_t>(rows)*slot_stride*sizeof(std::int32_t);
        // Two blocks a multiprocessor read the key store at DRAM speed.
        static const auto scorers=static_cast<std::uint32_t>(
            2*std::max(1,flyweight_gpu_multiprocessor_count()));
        void*score_args[]={&index_queries,&blocks,&scores,&score_stride,&position,&rows,&ratio};
        launch(rows<=2?"qsa_block_scores_few_2":rows<=4?"qsa_block_scores_few_4"
                                                       :"qsa_block_scores_few_8",
               scorers,1,256,score_args);
        void*select_args[]={&scores,&score_stride,&slots,&slot_stride,&counts,&position,&ratio,
            &budget_blocks};
        launch("qsa_select_rows_at",static_cast<std::uint32_t>(rows),1,512,select_args);
        int tile_count=(slot_stride+tile-1)/tile;
        std::uint64_t records=attention_scores,output=third;
        void*tile_args[]={&queries,&cache_keys,&cache_values,&slots,&slot_stride,&counts,&heads,
            &kv_heads,&capacity,&scale,&records,&tile,&tile_count};
        launch("qsa_attention_row_tiles_gqa_q8_256",static_cast<std::uint32_t>(kv_heads),
               static_cast<std::uint32_t>(tile_count*rows),128,tile_args);
        void*merge_args[]={&records,&gates,&output,&heads,&head_dim,&tile_count};
        launch("kv_attention_fused_merge_gate_rows256",static_cast<std::uint32_t>(heads),
               static_cast<std::uint32_t>(rows),256,merge_args);
    };
    auto queue_core=[&](RowsSpan&span,std::uint32_t layer_number)->bool{
        install_span(span);
        if(runtime.cancelled)throw std::runtime_error("native Qwen runtime is cancelled");
        auto&layer=runtime.layers[layer_number];
        q8_cached_input=0;q8_cached_width=0;
        if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_layer_start_event,runtime.stream)!=0)
            throw std::runtime_error("native Qwen prefill layer-start profiling event failed");
        auto tensor=[&](std::size_t role){return runtime.device_tensors[layer.static_tensors.at(role)];};
        auto dense=[&](std::size_t role,std::uint64_t input,std::uint64_t output,int input_size,int output_size,std::uint64_t staged=0){dense_rows(layer.static_tensors.at(role),input,output,input_size,output_size,staged);};
        phase(layer_number,"pre");
        if(core_part==CorePart::mixer||core_part==CorePart::tail){
            // The head ran already.
        }else if(runtime.qwen4exp){
            if(core_ple&&layer.ple_conv!=std::numeric_limits<std::uint64_t>::max())
                ple_rows(layer);
            hc_pre_rows(tensor(0),layer.hc_attn_down,layer.hc_attn_up,
                        layer.hc_attn_inject);
        }else rms_rows(hidden,tensor(0),normalized);
        std::size_t moe_base=0;
        if(runtime.nemotron&&layer.mamba){
            // Mamba-2 chunk, the row twins of the decode branch: ssm_in per
            // row to z|x|B|C|dt, the depthwise causal conv walking the rows in
            // sequence order so the taps ring ends where decode's step would
            // leave it (the conv covers x|B|C alone, dt is the raw projection
            // tail and the ssm_dt bias joins before softplus inside the scan),
            // the selective scan over the same rows, the grouped RMS with the
            // weight indexed by global channel, and the ssm_out projection
            // back into the residual stream.
            const auto&config=runtime.model->config;
            const int inner=static_cast<int>(config.ssm_inner_size);
            const int d_state=static_cast<int>(config.ssm_state_size);
            const int groups=static_cast<int>(config.ssm_group_count);
            const int heads=static_cast<int>(config.ssm_time_step_rank);
            const int conv_channels=inner+2*groups*d_state;
            const int d_in_proj=2*inner+2*groups*d_state+heads;
            const int head_dim=inner/heads;
            int conv_kernel=static_cast<int>(config.conv_kernel);
            dense(layer.ssm_in_role,normalized,first,hidden_size,d_in_proj);
            auto conv_weights=tensor(layer.ssm_conv_role);
            std::uint64_t conv_state=runtime.state+layer.state_first;
            std::uint64_t conv_bias=
                layer.ssm_conv_bias_role!=std::numeric_limits<std::uint64_t>::max()
                    ?runtime.device_tensors[layer.static_tensors.at(layer.ssm_conv_bias_role)]:0;
            // The conv input is the xBC segment: `first` skips the z half per
            // row, and the rows stride the full d_in_proj projection.
            std::uint64_t conv_source=first+static_cast<std::uint64_t>(inner)*sizeof(float);
            // dt is read raw off the projection tail, z off its head.
            std::uint64_t dt_row=first+
                static_cast<std::uint64_t>(inner+conv_channels)*sizeof(float);
            auto dt_bias=tensor(layer.ssm_dt_role),a=tensor(layer.ssm_a_role);
            auto d=tensor(layer.ssm_d_role);
            std::uint64_t scan_state=runtime.state+layer.state_second;
            auto norm_weights=tensor(layer.ssm_norm_role);
            long long conv_stride=conv_channels,proj_stride=d_in_proj,
                inner_stride=inner;
            phase(layer_number,"proj");
            // Input rows are whole projections (d_in_proj apart); the conv
            // writes its x|B|C rows compactly.
            void*conv_args[]={const_cast<std::uint64_t*>(&conv_source),&conv_weights,
                              &conv_bias,&conv_state,const_cast<std::uint64_t*>(&second),
                              &rows,const_cast<int*>(&conv_channels),
                              &conv_kernel,&proj_stride};
            launch("nemotron_ssm_conv_rows",
                (static_cast<std::uint32_t>(conv_channels)+255)/256,1,256,conv_args);
            phase(layer_number,"ssm");
            void*scan_args[]={const_cast<std::uint64_t*>(&second),&conv_stride,
                              const_cast<std::uint64_t*>(&dt_row),&proj_stride,
                              const_cast<std::uint64_t*>(&first),&proj_stride,
                              &dt_bias,&a,&d,&scan_state,
                              const_cast<std::uint64_t*>(&third),&inner_stride,
                              &rows,const_cast<int*>(&heads),const_cast<int*>(&head_dim),
                              const_cast<int*>(&d_state),const_cast<int*>(&groups)};
            // A warp per channel with the state in registers where d_state
            // fits it (every released checkpoint: 128); the thread-per-channel
            // form otherwise. FLYWEIGHT_NEMOTRON_SCAN_WARP=0 forces the latter.
            static const bool scan_warp_allowed=[]{
                const char*value=std::getenv("FLYWEIGHT_NEMOTRON_SCAN_WARP");
                return !(value&&value[0]=='0');
            }();
            if(scan_warp_allowed&&d_state%32==0&&d_state<=256)
                launch("nemotron_ssm_scan_rows_warp",
                    (static_cast<std::uint32_t>(inner)+7)/8,1,256,scan_args);
            else
                launch("nemotron_ssm_scan_rows",
                    (static_cast<std::uint32_t>(inner)+255)/256,1,256,scan_args);
            void*norm_args[]={const_cast<std::uint64_t*>(&third),&inner_stride,
                              &norm_weights,const_cast<std::uint64_t*>(&second),
                              &inner_stride,&rows,const_cast<int*>(&inner),
                              const_cast<int*>(&groups),const_cast<float*>(&epsilon)};
            launch("nemotron_ssm_norm_rows",static_cast<std::uint32_t>(groups),
                static_cast<std::uint32_t>(rows),256,norm_args);
            phase(layer_number,"ssmnorm");
            dense(layer.ssm_out_role,second,residual,inner,hidden_size);
            add_rows(residual,hidden);
            std::swap(span.hidden,span.residual);
            if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_core_end_event,runtime.stream)!=0)
                throw std::runtime_error("native Qwen prefill core profiling event failed");
            return false;
        }
        if(runtime.nemotron&&layer.attention){
            // Plain GQA chunk: Q/K/V straight into the cache with no RoPE and
            // no per-head norm, 1/sqrt(head_dim) scaling. A long chunk takes
            // the one-launch warp prefill kernel the other families use; a
            // handful of rows, or a cache it cannot read, attends row by row
            // through the decode dispatch. Queries sit in `fourth` so `first`
            // is free for the decode dispatch's f16 staging.
            const int heads=static_cast<int>(layer.attention_heads);
            const int kv_heads=static_cast<int>(layer.kv_heads);
            const int head_dim=static_cast<int>(layer.head_dim);
            const int q_size=heads*head_dim,kv_size=kv_heads*head_dim;
            dense(1,normalized,fourth,hidden_size,q_size);
            dense(2,normalized,second,hidden_size,kv_size);
            dense(3,normalized,third,hidden_size,kv_size);
            std::uint64_t cache_keys=runtime.state+layer.state_first,
                cache_values=runtime.state+layer.state_second;
            int capacity=static_cast<int>(layer.cache_capacity);
            int position=static_cast<int>(runtime.position)+span_begin;
            long long kv_stride=kv_size;
            phase(layer_number,"qkvproj");
            void*k_store_args[]={const_cast<std::uint64_t*>(&second),
                const_cast<std::uint64_t*>(&cache_keys),const_cast<int*>(&kv_heads),
                const_cast<int*>(&head_dim),&position,&capacity,&kv_stride};
            launch((std::string(kv_store_kernel(runtime.options.cache_type_k,true))+"_rows").c_str(),
                kv_heads,static_cast<std::uint32_t>(rows),256,k_store_args);
            void*v_store_args[]={const_cast<std::uint64_t*>(&third),
                const_cast<std::uint64_t*>(&cache_values),const_cast<int*>(&kv_heads),
                const_cast<int*>(&head_dim),&position,&capacity,&kv_stride};
            launch((std::string(kv_store_kernel(runtime.options.cache_type_v,false))+"_rows").c_str(),
                kv_heads,static_cast<std::uint32_t>(rows),256,v_store_args);
            phase(layer_number,"attend");
            float scale=1.0f/std::sqrt(static_cast<float>(head_dim));
            std::uint64_t attended=second;
            if(rows>kQ8RowBatch&&head_dim%32==0&&head_dim<=256&&kv_fused_prefill_ok(runtime)){
                int no_window=0;
                void*attention_args[]={const_cast<std::uint64_t*>(&fourth),&cache_keys,
                    &cache_values,&attended,const_cast<int*>(&heads),
                    const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&position,
                    &rows,&capacity,&scale,&no_window};
                launch(kv_prefill_kernel(runtime),heads,
                    (static_cast<std::uint32_t>(rows)+31)/32,256,attention_args);
            }else for(int token=0;token<rows;++token){
                const auto view=attention_cache_view(
                    layer,static_cast<std::uint64_t>(position+token));
                qwen_decode_attention_full(runtime,launch,
                    fourth+static_cast<std::uint64_t>(token)*q_size*sizeof(float),first,
                    cache_keys,cache_values,attention_scores,
                    attended+static_cast<std::uint64_t>(token)*q_size*sizeof(float),
                    heads,kv_heads,head_dim,view.tokens,view.capacity,view.first,scale);
            }
            dense(4,attended,residual,q_size,hidden_size);
            add_rows(residual,hidden);
            std::swap(span.hidden,span.residual);
            if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_core_end_event,runtime.stream)!=0)
                throw std::runtime_error("native Qwen prefill core profiling event failed");
            return false;
        }
        if(core_part==CorePart::tail){
            // The gated attention output is in `third`.
            const int attended=static_cast<int>(
                runtime.model->tensors[layer.static_tensors[4]].shape[0]);
            dense(4,third,residual,attended,hidden_size);
            moe_base=qwen_ffn_base(runtime,layer);
            hc_post_rows(residual,tensor(moe_base));
        }else if(runtime.nemotron&&!layer.attention&&!layer.mamba){
            // MoE-only block: the pre-block rms above is the block norm (there
            // is no mixer). The router reads the unprojected normed rows and
            // writes this layer's routes compactly, layer.expert_used per row;
            // the routed experts read the latent reduction when the block
            // carries one, else the normed rows. Routes and inputs go down
            // asynchronously behind the route event for cpu_phase, the relu2
            // shared expert stays on device in `third`, and queue_combine
            // projects the latent sum back up and folds it in.
            const int layer_experts=static_cast<int>(layer.expert_count);
            const int layer_top_k=static_cast<int>(layer.expert_used);
            const int expert_in=static_cast<int>(
                layer.moe_latent?layer.moe_latent:hidden_size);
            dense(1,normalized,router_logits,hidden_size,layer_experts);
            std::uint64_t router_bias=
                layer.router_bias!=std::numeric_limits<std::uint64_t>::max()
                    ?runtime.device_tensors[layer.router_bias]:0;
            int normalize=runtime.model->config.expert_weights_norm?1:0;
            float weight_scale=runtime.model->config.expert_weights_scale;
            void*route_args[]={const_cast<std::uint64_t*>(&router_logits),&router_bias,
                               const_cast<std::uint64_t*>(&selected_device),
                               const_cast<std::uint64_t*>(&route_weights),&rows,
                               const_cast<int*>(&layer_experts),
                               const_cast<int*>(&layer_top_k),
                               &normalize,&weight_scale};
            phase(layer_number,"router");
            launch("route_topk_sigmoid_bias_rows",rows,1,256,route_args,
                   static_cast<std::uint32_t>(2*layer_experts*sizeof(float)));
            std::uint64_t expert_input=normalized;
            if(layer.moe_latent){
                dense(layer.latent_down,normalized,fourth,hidden_size,expert_in);
                expert_input=fourth;
            }
            const auto routes=static_cast<std::uint64_t>(rows)*layer_top_k;
            if(flyweight_gpu_download(selected_host,selected_device,
                   routes*sizeof(std::int32_t),runtime.stream)!=0||
               flyweight_gpu_download(weights_host,route_weights,
                   routes*sizeof(float),runtime.stream)!=0||
               flyweight_gpu_download(input_host,expert_input,
                   static_cast<std::uint64_t>(rows)*expert_in*sizeof(float),
                   runtime.stream)!=0)
                throw std::runtime_error("native Nemotron H rows route transfer failed");
            if(flyweight_gpu_event_record(span.route_event,runtime.stream)!=0)
                throw std::runtime_error("native Nemotron H rows route event failed");
            phase(layer_number,"routesel");
            // Shared expert: two projections around the relu2 rows kernel.
            // Stream order lets the relu2 output reuse `second` once the
            // latent download above has read it.
            const int shared_ff=static_cast<int>(
                runtime.model->tensors[layer.static_tensors.at(layer.shexp_up)].shape[1]);
            dense(layer.shexp_up,normalized,first,hidden_size,shared_ff);
            long long ff_stride=shared_ff;
            void*relu_args[]={const_cast<std::uint64_t*>(&first),&ff_stride,
                              const_cast<std::uint64_t*>(&second),&ff_stride,&rows,
                              const_cast<int*>(&shared_ff)};
            launch("nemotron_relu2_rows",
                (static_cast<std::uint32_t>(rows)*static_cast<std::uint32_t>(shared_ff)+255)/256,
                1,256,relu_args);
            dense(layer.shexp_down,second,third,shared_ff,hidden_size);
            phase(layer_number,"shexp");
            if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_core_end_event,runtime.stream)!=0)
                throw std::runtime_error("native Qwen prefill core profiling event failed");
            // A front-less block never wrote a sublayer output into
            // `residual`, so swap now: span.residual becomes the live stream
            // queue_combine adds onto, and its own swap restores the order.
            std::swap(span.hidden,span.residual);
            return true;
        }else if(runtime.lfm2&&!layer.attention){
            // LFM2 gated short conv over the chunk; see lfm2_conv_rows.
            const int channels=hidden_size;
            int kernel_size=static_cast<int>(runtime.model->config.conv_kernel);
            dense(1,normalized,first,hidden_size,3*channels);
            auto conv_state=runtime.state+layer.state_first;auto conv_weights=tensor(3);
            void*conv_args[]={const_cast<std::uint64_t*>(&first),&conv_weights,&conv_state,
                              const_cast<std::uint64_t*>(&second),&rows,
                              const_cast<int*>(&channels),&kernel_size};
            phase(layer_number,"proj");
            launch("lfm2_conv_rows",(static_cast<std::uint32_t>(channels)+255)/256,1,256,conv_args);
            phase(layer_number,"conv");
            dense(2,second,residual,hidden_size,hidden_size);
            add_rows(residual,hidden);
            moe_base=qwen_ffn_base(runtime,layer);
            phase(layer_number,"outproj");
        }else if(!layer.attention){
            int channels=static_cast<int>(runtime.model->tensors[layer.static_tensors[1]].shape[1]);
            int gate_elements=static_cast<int>(runtime.model->tensors[layer.static_tensors[2]].shape[1]);
            int value_heads=static_cast<int>(runtime.model->tensors[layer.static_tensors[8]].shape[0]);
            int head_dim=static_cast<int>(runtime.model->tensors[layer.static_tensors[9]].shape[0]);
            int value_dim=value_heads*head_dim;
            int key_heads=(channels-value_dim)/(2*head_dim);
            // MTP fold capture: the qkv projection and the decay/beta logits
            // are the recurrence's only sequence-dependent inputs, so during
            // the batched verify they are written to the layer's retention
            // arena instead of the shared scratch. A rejected round then
            // rebuilds the DeltaNet state by replaying just the conv and
            // recurrence kernels over the accepted prefix from the restored
            // snapshot (qwen_mtp_fold_delta_state) -- bitwise identical to the
            // full re-forward it replaces, because it launches the same
            // kernels on the same inputs. The redirect costs no extra copies.
            const bool fold_capture=
                runtime.mtp_fold_capture&&span_begin==0&&rows<=8;
            if(runtime.mtp_fold_capture&&!fold_capture)
                runtime.mtp_fold_valid=false;
            const auto qkv=fold_capture
                ?runtime.state+layer.mtp_retain_qkv:first;
            const auto decay_logits=fold_capture
                ?runtime.state+layer.mtp_retain_logits:third;
            dense(1,normalized,qkv,hidden_size,channels);
            dense(2,normalized,second,hidden_size,gate_elements);
            dense(4,normalized,decay_logits,hidden_size,value_heads);
            auto beta_logits=decay_logits+static_cast<std::uint64_t>(rows)*value_heads*sizeof(float);
            dense(5,normalized,beta_logits,hidden_size,value_heads);
            int kernel_size=static_cast<int>(runtime.model->tensors[layer.static_tensors[6]].shape[0]);
            auto conv_state=runtime.state+layer.state_first;auto conv_weights=tensor(6);
            void*conv_args[]={const_cast<std::uint64_t*>(&qkv),&conv_weights,&conv_state,const_cast<std::uint64_t*>(&fourth),&rows,&channels,&kernel_size};
            phase(layer_number,"proj");
            // Token segments of at least 64 (so no segment but the first
            // reaches back into the state), at most 64 of them.
            const std::uint32_t conv_segments=static_cast<std::uint32_t>(
                std::clamp(rows/64,1,64));
            if(kernel_size<=8)launch("delta_conv_chunk",(static_cast<std::uint32_t>(channels)+255)/256,conv_segments,256,conv_args);
            else launch("delta_conv_sequence",channels,1,1,conv_args);
            phase(layer_number,"conv");
            auto recurrent_state=runtime.state+layer.state_second;auto decay=tensor(8),dt=tensor(7),norm=tensor(9);
            // FLYWEIGHT_DELTA_DUMP=<dir> writes one DeltaNet layer's recurrence
            // inputs so alternative kernels can be replayed on real activations
            // instead of synthetic ones. Diagnostic only: it dumps the first
            // such layer once and never alters what runs.
            if(const char*dump_dir=std::getenv("FLYWEIGHT_DELTA_DUMP")){
                // FLYWEIGHT_DELTA_DUMP_SKIP skips the first N opportunities. The
                // default first one is layer 0 of the first chunk, whose incoming
                // recurrent state is still all zeros; skipping past it is what
                // captures a live state carried in from earlier tokens.
                static long skip=[]{
                    const char*value=std::getenv("FLYWEIGHT_DELTA_DUMP_SKIP");
                    return value?std::strtol(value,nullptr,10):0L;
                }();
                static bool dumped=false;
                if(!dumped&&skip-->0){
                    // fall through without dumping
                }else if(!dumped){
                    dumped=true;
                    flyweight_gpu_stream_sync(runtime.stream);
                    auto save=[&](const char*what,std::uint64_t address,std::size_t count){
                        std::vector<float> host(count);
                        if(flyweight_gpu_download(host.data(),address,count*sizeof(float),runtime.stream)!=0
                           ||flyweight_gpu_stream_sync(runtime.stream)!=0)
                            throw std::runtime_error("native Qwen DeltaNet dump readback failed");
                        char path[1024];
                        std::snprintf(path,sizeof(path),"%s/delta_%s.f32",dump_dir,what);
                        std::FILE*file=std::fopen(path,"wb");
                        if(!file)throw std::runtime_error("native Qwen DeltaNet dump cannot open "+std::string(path));
                        std::fwrite(host.data(),sizeof(float),count,file);
                        std::fclose(file);
                    };
                    const std::size_t token_count=static_cast<std::size_t>(rows);
                    save("convolved",fourth,token_count*static_cast<std::size_t>(channels));
                    save("gates",second,token_count*static_cast<std::size_t>(gate_elements));
                    save("decay_logits",decay_logits,token_count*static_cast<std::size_t>(value_heads));
                    save("beta_logits",beta_logits,token_count*static_cast<std::size_t>(value_heads));
                    save("state",recurrent_state,
                         static_cast<std::size_t>(value_heads)*head_dim*head_dim);
                    save("a_log",decay,static_cast<std::size_t>(value_heads));
                    save("dt_bias",dt,static_cast<std::size_t>(value_heads));
                    save("norm",norm,static_cast<std::size_t>(head_dim));
                    char meta[1024];
                    std::snprintf(meta,sizeof(meta),"%s/delta_meta.txt",dump_dir);
                    if(std::FILE*file=std::fopen(meta,"w")){
                        std::fprintf(file,
                            "layer %u\nrows %d\nchannels %d\ngate_elements %d\n"
                            "key_heads %d\nvalue_heads %d\nhead_dim %d\nepsilon %.9g\n",
                            layer_number,rows,channels,gate_elements,
                            key_heads,value_heads,head_dim,epsilon);
                        std::fclose(file);
                    }
                    std::fprintf(stderr,"[delta-dump] layer %u rows %d -> %s\n",
                        layer_number,rows,dump_dir);
                }
            }
            int gate_sigmoid=runtime.qwen4exp?1:0;
            void*recurrent_args[]={const_cast<std::uint64_t*>(&fourth),const_cast<std::uint64_t*>(&second),&beta_logits,const_cast<std::uint64_t*>(&decay_logits),&decay,&dt,&norm,&recurrent_state,const_cast<std::uint64_t*>(&first),&rows,&key_heads,&value_heads,&head_dim,const_cast<float*>(&epsilon),&gate_sigmoid};
            // Chunked WY form: the same recurrence with the serial depth cut from
            // `rows` steps to rows/64 and the grid widened past `value_heads`.
            // Requires the workspace regions sized at prepare time, so the guard
            // is the same head_dim test that sized them.
            // The row floor is a throughput threshold, not a sizing one (the
            // regions are sized for the whole chunk); FLYWEIGHT_DELTA_CHUNKED_MIN_ROWS
            // overrides it so the pipeline's halves can take the WY path.
            static const std::uint64_t chunked_min_rows=[]{
                const char*setting=std::getenv("FLYWEIGHT_DELTA_CHUNKED_MIN_ROWS");
                const long value=setting?std::strtol(setting,nullptr,10):0;
                return value>0?static_cast<std::uint64_t>(value)
                    :flyweight::v2::workspace::kDeltaChunkedMinimumRows;
            }();
            const bool chunked_delta=
                flyweight::v2::workspace::use_chunked_delta(
                    std::max<std::uint64_t>(static_cast<std::uint64_t>(rows),
                        rows>=static_cast<int>(chunked_min_rows)
                            ?flyweight::v2::workspace::kDeltaChunkedMinimumRows:0),
                    static_cast<std::uint64_t>(head_dim),
                    static_cast<std::uint64_t>(value_heads),
                    runtime.delta_value_heads)&&
                !std::getenv("FLYWEIGHT_DELTA_SEQUENTIAL");
            if(chunked_delta){
                const auto attn=workspace_layout.delta_attn.address(rows_workspace);
                const auto pmat=workspace_layout.delta_pmat.address(rows_workspace);
                const auto gcum=workspace_layout.delta_gcum.address(rows_workspace);
                const auto beta_out=workspace_layout.delta_beta.address(rows_workspace);
                const auto qinv=workspace_layout.delta_qinv.address(rows_workspace);
                const auto kinv=workspace_layout.delta_kinv.address(rows_workspace);
                const auto w_rows=workspace_layout.delta_w.address(rows_workspace);
                const auto u_rows=workspace_layout.delta_u.address(rows_workspace);
                // `first` held the qkv projection, which the causal conv has
                // already consumed into `fourth`; the epilogue then normalizes it
                // in place, which is where the sequential kernel leaves its output.
                const auto core=first;
                const std::uint32_t chunk_count=
                    (static_cast<std::uint32_t>(rows)
                     +static_cast<std::uint32_t>(flyweight::v2::workspace::kDeltaChunk)-1)
                    /static_cast<std::uint32_t>(flyweight::v2::workspace::kDeltaChunk);
                void*score_args[]={const_cast<std::uint64_t*>(&fourth),&beta_logits,
                    const_cast<std::uint64_t*>(&decay_logits),&decay,&dt,
                    const_cast<std::uint64_t*>(&attn),const_cast<std::uint64_t*>(&pmat),
                    const_cast<std::uint64_t*>(&gcum),const_cast<std::uint64_t*>(&beta_out),
                    const_cast<std::uint64_t*>(&qinv),const_cast<std::uint64_t*>(&kinv),
                    &rows,&key_heads,&value_heads};
                launch("qwen_delta_wy_scores",chunk_count,
                    static_cast<std::uint32_t>(value_heads),256,score_args);
                void*solve_args[]={const_cast<std::uint64_t*>(&fourth),
                    const_cast<std::uint64_t*>(&attn),const_cast<std::uint64_t*>(&gcum),
                    const_cast<std::uint64_t*>(&beta_out),const_cast<std::uint64_t*>(&kinv),
                    const_cast<std::uint64_t*>(&w_rows),const_cast<std::uint64_t*>(&u_rows),
                    &rows,&key_heads,&value_heads};
                launch("qwen_delta_wy_solve",chunk_count,
                    static_cast<std::uint32_t>(value_heads),256,solve_args);
                void*pass_args[]={const_cast<std::uint64_t*>(&fourth),
                    const_cast<std::uint64_t*>(&pmat),const_cast<std::uint64_t*>(&gcum),
                    const_cast<std::uint64_t*>(&qinv),const_cast<std::uint64_t*>(&kinv),
                    const_cast<std::uint64_t*>(&w_rows),const_cast<std::uint64_t*>(&u_rows),
                    &recurrent_state,const_cast<std::uint64_t*>(&core),
                    &rows,&key_heads,&value_heads};
                launch("qwen_delta_state_pass",static_cast<std::uint32_t>(value_heads),
                    static_cast<std::uint32_t>(flyweight::v2::workspace::kDeltaDim)/32,
                    256,pass_args);
                void*gate_args[]={const_cast<std::uint64_t*>(&core),
                    const_cast<std::uint64_t*>(&second),&norm,
                    const_cast<std::uint64_t*>(&first),&value_heads,
                    const_cast<float*>(&epsilon),&gate_sigmoid};
                launch("qwen_delta_norm_gate",static_cast<std::uint32_t>(rows),
                    static_cast<std::uint32_t>(value_heads),
                    static_cast<std::uint32_t>(flyweight::v2::workspace::kDeltaDim),
                    gate_args);
            }else if(head_dim==128){
                // Hoist the scan's per-token scalar work into a parallel
                // prologue. The scan derived the query/key normalizers and the
                // two gate scalars on lane 0 of every block while the other 127
                // waited, once per token, and every value head recomputed the
                // normalizers of the key head it shares. 436.8 -> 315.4 us per
                // layer chunk on the 27B, and bit-identical: same expressions,
                // same reduction order, and a float survives a store and a load.
                //
                // The two vector buffers borrow delta_w and delta_u and the two
                // scalar buffers borrow delta_qinv and delta_kinv. Those belong
                // to the chunked path, which is the alternative to this branch
                // and never live at the same time, and they are sized
                // rows*delta_value_heads*(128) and rows*delta_value_heads --
                // both at least what this needs, since key_heads <= value_heads.
                // The guard is the condition that sizes them, so a checkpoint
                // whose head count differs from the prepared one falls back.
                static const bool prologue_enabled=[]{
                    const char*setting=std::getenv("FLYWEIGHT_DELTA_PROLOGUE");
                    return !setting||setting[0]!='0';
                }();
                const bool prologue_ok=prologue_enabled&&
                    !flyweight_backend_is_cpu()&&
                    static_cast<std::uint64_t>(value_heads)==runtime.delta_value_heads&&
                    key_heads>0&&key_heads<=value_heads&&
                    workspace_layout.delta_w.size&&workspace_layout.delta_u.size&&
                    workspace_layout.delta_qinv.size&&workspace_layout.delta_kinv.size;
                if(prologue_ok){
                    const auto norm_q=workspace_layout.delta_w.address(rows_workspace);
                    const auto norm_k=workspace_layout.delta_u.address(rows_workspace);
                    const auto beta_pre=workspace_layout.delta_qinv.address(rows_workspace);
                    const auto decay_pre=workspace_layout.delta_kinv.address(rows_workspace);
                    void*prologue_args[]={const_cast<std::uint64_t*>(&fourth),
                        &beta_logits,const_cast<std::uint64_t*>(&decay_logits),
                        &decay,&dt,
                        const_cast<std::uint64_t*>(&norm_q),const_cast<std::uint64_t*>(&norm_k),
                        const_cast<std::uint64_t*>(&beta_pre),const_cast<std::uint64_t*>(&decay_pre),
                        &rows,&key_heads,&value_heads};
                    launch("qwen_delta_scan_prologue",static_cast<std::uint32_t>(rows),
                           static_cast<std::uint32_t>(key_heads),128,prologue_args);
                    void*pre_args[]={const_cast<std::uint64_t*>(&fourth),
                        const_cast<std::uint64_t*>(&second),
                        const_cast<std::uint64_t*>(&beta_pre),const_cast<std::uint64_t*>(&decay_pre),
                        const_cast<std::uint64_t*>(&norm_q),const_cast<std::uint64_t*>(&norm_k),
                        &norm,&recurrent_state,const_cast<std::uint64_t*>(&first),
                        &rows,&key_heads,&value_heads,&head_dim,
                        const_cast<float*>(&epsilon),&gate_sigmoid};
                    launch("qwen_delta_recurrent_chunk_pre",value_heads,1,128,pre_args);
                }else{
                    launch("qwen_delta_recurrent_chunk",value_heads,1,128,recurrent_args);
                }
            }
            else launch("qwen_delta_recurrent_rows",value_heads,1,256,recurrent_args);
            phase(layer_number,"recurrent");
            dense(3,first,residual,value_dim,hidden_size);
            if(runtime.qwen4exp)hc_post_rows(residual,tensor(10));
            else add_rows(residual,hidden);
            moe_base=10;
            phase(layer_number,"outproj");
        }else{
            // Laguna projects the query plainly and carries the attention gate
            // in its own n_head-wide tensor, where Qwen interleaves a per-channel
            // gate into the query projection. Head count and RoPE are per layer.
            const bool laguna=runtime.laguna;
            // Muse Glimmer projects the query plainly like Laguna, but its gate
            // is per-channel like Qwen's, so it takes Laguna's projection shape
            // and Qwen's gate kernels.
            const bool muse=runtime.muse;
            const bool k2horizon=runtime.k2horizon;
            // LFM2 projects plainly, norms and ropes per head with Laguna's
            // kernel, and has no gate at all: its attention output takes the
            // same ungated route K2-Horizon's does when that has no gate.
            const bool lfm2=runtime.lfm2;
            const bool ungated=k2horizon||lfm2;
            const int heads=(laguna||k2horizon||lfm2)
                ?static_cast<int>(layer.attention_heads)
                :static_cast<int>(runtime.model->config.attention_heads);
            const int kv_heads=static_cast<int>(runtime.model->config.attention_kv_heads);
            const int head_dim=static_cast<int>(runtime.model->tensors[layer.static_tensors[2]].shape[1]/kv_heads);
            const int query_elements=heads*head_dim;
            const int q_size=(laguna||muse||k2horizon||lfm2)?query_elements:query_elements*2;
            const int kv_size=kv_heads*head_dim;
            // K2-Horizon's MoVA blocks have no attn_v to project: the value
            // rows come from a 64-expert mixture that lives in the GGUF
            // mapping, so the whole chunk goes to the host and back once.
            const bool mova=layer.mova_v_exps!=std::numeric_limits<std::uint64_t>::max();
            if(core_part!=CorePart::mixer){
                dense(1,normalized,first,hidden_size,q_size);
                dense(2,normalized,second,hidden_size,kv_size);
            }
            if(mova){
                // Router logits on the device, then the routed projection:
                // cache hits through the grouped kernel, misses on the host,
                // both accumulated into `third`. The span's route event
                // orders the download; prefill rows admit into the cache on
                // the same terms the feed-forward experts do.
                dense_rows(layer.mova_v_gate,normalized,
                           runtime.mova_layout.logits.address(runtime.mova_workspace),
                           hidden_size,static_cast<int>(runtime.model->config.value_expert_count));
                k2_mova_routed_value(runtime,layer,layer_number,normalized,third,rows,
                                     span.route_event,
                                     expert_policy.misses_may_be_admitted()&&
                                         !runtime.expert_residency_frozen,
                                     expert_policy.records_prefill_frequency()||
                                         expert_phase!=flyweight::v2::ExpertExecutionPhase::prefill,
                                     nullptr);
            }else if(core_part!=CorePart::mixer)
                dense(3,normalized,third,hidden_size,kv_size);
            if(core_part==CorePart::head){
                if(qwen_qsa_layer(runtime,layer))
                    dense_rows(layer.indexer_k,normalized,qsa_keys_base,hidden_size,
                               static_cast<int>(runtime.model->config.indexer_key_length));
                return true;
            }
            // Both per-layer architectures carry their own rotary span and
            // theta. For Muse Glimmer the span is zero on full-attention
            // layers, which is how those run NoPE.
            const int rotary=(laguna||muse||k2horizon||lfm2)
                ?static_cast<int>(layer.rotary_dim)
                :static_cast<int>(runtime.model->config.rotary_dimension?runtime.model->config.rotary_dimension:head_dim);
            const float theta=(laguna||muse||k2horizon||lfm2)
                ?layer.rope_theta
                :(runtime.model->config.rope_freq_base?runtime.model->config.rope_freq_base:1000000.0f);
            // Laguna's full-attention layers extend with YaRN; its sliding-window
            // layers and every Qwen layer leave ext_factor at zero and so run the
            // identical plain rotation.
            const float freq_scale=laguna?layer.rope_freq_scale:1.0f;
            const float ext_factor=laguna?layer.rope_ext_factor:0.0f;
            const float mscale=laguna?layer.rope_attn_factor:1.0f;
            float corr_low=0.0f,corr_high=0.0f;
            if(ext_factor!=0.0f)
                qwen_yarn_correction_dims(
                    rotary,layer.rope_orig_context,theta,
                    layer.rope_beta_fast,layer.rope_beta_slow,corr_low,corr_high);
            auto qnorm=k2horizon?0:tensor(5),knorm=k2horizon?0:tensor(6);
            const auto queries=fourth;
            // One scalar per head for Laguna, one per query channel for Qwen.
            const auto gates=fourth+static_cast<std::uint64_t>(rows)*query_elements*sizeof(float);
            // Laguna's gate is one scalar per head, Muse Glimmer's one per
            // query channel; both come from a tensor of their own rather than
            // riding in the query projection the way Qwen's does.
            // K2-Horizon's gate is per query channel like Muse Glimmer's, but
            // softplus rather than sigmoid, and it is optional: the dense
            // members of the family ship without it.
            const bool k2_gate=k2horizon&&
                layer.attn_gate!=std::numeric_limits<std::uint64_t>::max();
            // Where K2-Horizon's attention output lands before its gate: the
            // warp kernels leave it in `second`, the tensor-core paths write
            // `third` directly. The gate, where there is one, always ends in
            // `third`.
            std::uint64_t k2_attended=second;
            if(laguna)dense(7,normalized,gates,hidden_size,heads);
            else if(muse)dense(7,normalized,gates,hidden_size,query_elements);
            else if(k2_gate)dense_rows(layer.attn_gate,normalized,gates,hidden_size,query_elements);
            auto cache_keys=runtime.state+layer.state_first,cache_values=runtime.state+layer.state_second;
            int capacity=static_cast<int>(layer.cache_capacity);
            phase(layer_number,"qkvproj");
            // Qwen text prompts take the batched rope and store: four launches
            // per layer per chunk instead of four per token. The row kernels
            // derive each token's position as base + row, which is what
            // qwen_rope_args returns when no image span is in play; prompts
            // with images keep the per-token loop and its per-token M-RoPE
            // positions. The query launch completes before the key launch
            // (same stream), so the keys' reuse of `first` never races the
            // query reads. FLYWEIGHT_ROPE_ROWS=0 forces the loop for A/B.
            static const bool rope_rows_enabled=[]{
                const char*s=std::getenv("FLYWEIGHT_ROPE_ROWS");
                return !s||s[0]!='0';}();
            const bool rope_rows=rope_rows_enabled&&!laguna&&!muse&&!k2horizon&&!lfm2&&
                (runtime.image_spans.empty()||!runtime.model->config.has_rope_sections());
            if(rope_rows){
                auto rope=qwen_rope_args(runtime,runtime.image_spans,
                    runtime.position+static_cast<std::uint64_t>(span_begin));
                int position=static_cast<int>(runtime.position)+span_begin;
                int q_stride=q_size,query_stride=query_elements,kv_stride=kv_size;
                void*q_args[]={const_cast<std::uint64_t*>(&first),const_cast<std::uint64_t*>(&qnorm),const_cast<std::uint64_t*>(&queries),const_cast<std::uint64_t*>(&gates),const_cast<int*>(&heads),const_cast<int*>(&head_dim),const_cast<int*>(&rotary),&rope.t,const_cast<float*>(&theta),const_cast<float*>(&epsilon),QWEN_MROPE_TAIL(rope),&q_stride,&query_stride,&query_stride};
                launch("qwen_attention_query_mrope_rows",heads,static_cast<std::uint32_t>(rows),256,q_args);
                void*k_args[]={const_cast<std::uint64_t*>(&second),const_cast<std::uint64_t*>(&knorm),const_cast<std::uint64_t*>(&first),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),const_cast<int*>(&rotary),&rope.t,const_cast<float*>(&theta),const_cast<float*>(&epsilon),QWEN_MROPE_TAIL(rope),&kv_stride,&kv_stride};
                launch("qwen_attention_key_mrope_rows",kv_heads,static_cast<std::uint32_t>(rows),256,k_args);
                void*k_store_args[]={const_cast<std::uint64_t*>(&first),const_cast<std::uint64_t*>(&cache_keys),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&position,&capacity,&kv_stride};
                launch((std::string(kv_store_kernel(runtime.options.cache_type_k,true))+"_rows").c_str(),kv_heads,static_cast<std::uint32_t>(rows),256,k_store_args);
                void*v_store_args[]={const_cast<std::uint64_t*>(&third),const_cast<std::uint64_t*>(&cache_values),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&position,&capacity,&kv_stride};
                launch((std::string(kv_store_kernel(runtime.options.cache_type_v,false))+"_rows").c_str(),kv_heads,static_cast<std::uint32_t>(rows),256,v_store_args);
            }
            for(int token=0;token<(rope_rows?0:rows);++token){
                auto projected=first+static_cast<std::uint64_t>(token)*q_size*sizeof(float);
                auto query=queries+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                auto gate=gates+static_cast<std::uint64_t>(token)*
                    (laguna?heads:query_elements)*sizeof(float);
                int position=static_cast<int>(runtime.position)+span_begin+token;
                auto projected_key=second+static_cast<std::uint64_t>(token)*kv_size*sizeof(float);
                auto key=first+static_cast<std::uint64_t>(token)*kv_size*sizeof(float);
                if(laguna||lfm2){
                    void*q_args[]={&projected,&qnorm,&query,const_cast<int*>(&heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta),const_cast<float*>(&epsilon),
                                   const_cast<float*>(&freq_scale),const_cast<float*>(&ext_factor),
                                   const_cast<float*>(&mscale),&corr_low,&corr_high};
                    launch("laguna_head_norm_rope",heads,1,256,q_args);
                    void*k_args[]={&projected_key,&knorm,&key,const_cast<int*>(&kv_heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta),const_cast<float*>(&epsilon),
                                   const_cast<float*>(&freq_scale),const_cast<float*>(&ext_factor),
                                   const_cast<float*>(&mscale),&corr_low,&corr_high};
                    launch("laguna_head_norm_rope",kv_heads,1,256,k_args);
                }else if(muse){
                    // The interleaved-rope kernel is per token already, so the
                    // row batch reuses it unchanged.
                    void*q_args[]={&projected,&qnorm,&query,const_cast<int*>(&heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta),
                                   const_cast<float*>(&epsilon)};
                    launch("muse_head_norm_rope",heads,1,256,q_args);
                    void*k_args[]={&projected_key,&knorm,&key,const_cast<int*>(&kv_heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta),
                                   const_cast<float*>(&epsilon)};
                    launch("muse_head_norm_rope",kv_heads,1,256,k_args);
                }else if(k2horizon){
                    void*q_args[]={&projected,&query,const_cast<int*>(&heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta)};
                    launch("k2_half_split_rope",heads,1,256,q_args);
                    void*k_args[]={&projected_key,&key,const_cast<int*>(&kv_heads),
                                   const_cast<int*>(&head_dim),const_cast<int*>(&rotary),
                                   &position,const_cast<float*>(&theta)};
                    launch("k2_half_split_rope",kv_heads,1,256,k_args);
                }else{
                    auto rope=qwen_rope_args(runtime,runtime.image_spans,
                        runtime.position+static_cast<std::uint64_t>(span_begin+token));
                    void*q_args[]={&projected,&qnorm,&query,&gate,const_cast<int*>(&heads),const_cast<int*>(&head_dim),const_cast<int*>(&rotary),&rope.t,const_cast<float*>(&theta),const_cast<float*>(&epsilon),QWEN_MROPE_TAIL(rope)};
                    launch("qwen_attention_query_mrope",heads,1,256,q_args);
                    void*k_args[]={&projected_key,&knorm,&key,const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),const_cast<int*>(&rotary),&rope.t,const_cast<float*>(&theta),const_cast<float*>(&epsilon),QWEN_MROPE_TAIL(rope)};
                    launch("qwen_attention_key_mrope",kv_heads,1,256,k_args);
                }
                auto value=third+static_cast<std::uint64_t>(token)*kv_size*sizeof(float);
                int slot=static_cast<int>(static_cast<std::uint64_t>(position)%layer.cache_capacity);
                void*k_store_args[]={&key,&cache_keys,const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&slot,&capacity};
                launch(kv_store_kernel(runtime.options.cache_type_k,true),kv_heads,1,256,k_store_args);
                void*v_store_args[]={&value,&cache_values,const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&slot,&capacity};
                launch(kv_store_kernel(runtime.options.cache_type_v,false),kv_heads,1,256,v_store_args);
            }
            phase(layer_number,"ropestore");
            // QSA indexer upkeep for the whole span: batched raw-key
            // projection, then per-row ring writes + block closes (blocks
            // straddling the chunk boundary read the older raw keys from the
            // ring the previous chunk left behind). Runs from position 0 so
            // the block-key store is complete when selection first fires.
            const bool qsa_layer_on=qwen_qsa_layer(runtime,layer);
            const int qsa_heads=qsa_layer_on
                ?static_cast<int>(runtime.model->config.indexer_head_count):0;
            const int qsa_key_len=qsa_layer_on
                ?static_cast<int>(runtime.model->config.indexer_key_length):0;
            const int qsa_ratio=qsa_layer_on?static_cast<int>(layer.qsa_ratio):0;
            if(qsa_layer_on){
                const int qsa_rotary=std::min(rotary,qsa_key_len);
                std::uint64_t ring=runtime.state+layer.qsa_ring;
                std::uint64_t blocks=runtime.state+layer.qsa_blocks;
                auto knorm_w=runtime.device_tensors[layer.indexer_k_norm];
                if(core_part!=CorePart::mixer)
                    dense_rows(layer.indexer_k,normalized,qsa_keys_base,
                               hidden_size,qsa_key_len);
                // Every block the span completes in one launch, then the ring
                // (qsa_key_store_rows: same arithmetic as the per-token
                // qsa_key_store). Positions past the block store's
                // reservation are left out, as the per-token loop stopped.
                int store_base=static_cast<int>(runtime.position)+span_begin;
                int store_rows=0;
                if(qwen_qsa_in_range(layer,static_cast<std::uint64_t>(store_base)))
                    store_rows=static_cast<int>(std::min<std::uint64_t>(
                        static_cast<std::uint64_t>(rows),
                        layer.cache_capacity-static_cast<std::uint64_t>(store_base)));
                if(store_rows>0){
                    auto raw=qsa_keys_base;
                    const int completing=(store_base+store_rows)/qsa_ratio-store_base/qsa_ratio;
                    if(completing>0){
                        void*store_args[]={&raw,&ring,&blocks,&knorm_w,&store_base,&store_rows,
                            const_cast<int*>(&qsa_ratio),const_cast<int*>(&qsa_key_len),
                            const_cast<int*>(&qsa_rotary),const_cast<float*>(&theta),
                            const_cast<float*>(&epsilon)};
                        launch("qsa_key_store_rows",static_cast<std::uint32_t>(completing),1,256,store_args);
                    }
                    void*ring_args[]={&raw,&ring,&store_base,&store_rows,
                        const_cast<int*>(&qsa_ratio),const_cast<int*>(&qsa_key_len)};
                    launch("qsa_ring_rows",1,1,256,ring_args);
                }
            }
            // Selection is per row; the chunk leaves the batched attention
            // tiers as soon as ANY of its rows prunes, because those tiers
            // compute dense attention for every row.
            const bool qsa_chunk_selecting=qsa_layer_on&&rows>0&&
                qwen_qsa_selecting(runtime,layer,
                    runtime.position+static_cast<std::uint64_t>(span_begin)+rows-1);
            float scale=1.0f/std::sqrt(static_cast<float>(head_dim));
            const char*cublas_prefill_env=
                std::getenv("FLYWEIGHT_CUBLAS_PREFILL_ATTENTION");
            const std::uint64_t max_tokens=
                runtime.position+static_cast<std::uint64_t>(span_begin)+
                static_cast<std::uint64_t>(rows);
            // The warp-online kernel needs one launch and no materialized
            // score tile, so it was kept for short prefixes. Measured on
            // Qwen3.8-27B (RTX 5070 Ti, 2026-09-18) the tensor-core QK/PV
            // path is level with it at 512 visible tokens and ahead from
            // there, so 512 is the crossover and not the 1024 this asked for.
            // Forcing each side, six repeats a point over two interleaved
            // passes, client time to first token:
            //
            //   prompt   warp     tensor-core
            //      256    432 ms    438 ms   +1.2%
            //      512    812       808      -0.6%
            //     1024   1230      1163      -5.4%
            //     2048   2543      2221     -12.7%
            //     4096   5143      3834     -25.5%
            //
            // and the threshold itself, 1024 against 512 on the same builds:
            // a 1024-token prompt 1289 -> 1203 ms (-6.7%), a 2048-token one
            // 1797 -> 1768 (-1.7%). Below 512 the warp kernel is still ahead,
            // which is why this is a crossover and not an always-on.
            // Output is untouched: the two paths agree token for token at
            // 1000 and 1900 tokens, and the greedy 64-token generation is
            // md5-identical across the change.
            // 1/0 force either side for benchmarking and machine-specific
            // tuning.
            const bool cublas_prefill_forced=
                cublas_prefill_env&&cublas_prefill_env[0]=='1';
            const bool cublas_prefill_disabled=
                cublas_prefill_env&&cublas_prefill_env[0]=='0';
            const bool cublas_prefill_requested=
                !cublas_prefill_disabled&&flyweight_gpu_cublas_available()&&
                (cublas_prefill_forced||max_tokens>=512);
            // Flash-blocked: the score tile is bounded by a KV position block
            // rather than the whole visible prefix, so the 16-row query tile
            // no longer shrinks as the context grows (it collapsed to 3 rows
            // at 70k, streaming the entire cache once per 3 queries -- the
            // long-context prefill decline). The block is whatever fits the
            // same score workspace at 16 rows.
            const int cublas_group=kv_heads?heads/kv_heads:0;
            const std::uint64_t score_workspace_bytes=
                static_cast<std::uint64_t>(rows)*runtime.scratch_elements*sizeof(float);
            // The score tile is [block][tile_rows * group] f32 PER KV HEAD, and
            // the routine batches it over every KV head, so the block that
            // fits `first` divides by heads, not by the group. Dividing by the
            // group alone let the tile grow kv_heads times past the scratch:
            // at 20k tokens on K2-Horizon (8 KV heads) it had overwritten the
            // routine's own flash state a few regions downstream, the
            // attention came back NaN, the router picked expert 0 at every
            // rank and the streamed expert GEMM wrote 1024 rows into a
            // 128-row tile -- an illegal address that poisoned the context.
            // Query rows per cuBLAS tile. 16 made every 256-row chunk sixteen
            // tiles of pack, QK GEMM, softmax, PV GEMM and unpack -- about a
            // hundred launches of small GEMMs per layer, 1.6 ms per layer-chunk
            // on the 27B at 2K, ~5 TFLOPS on a tensor-core path. The packed
            // query/output and flash-state buffers below are sized from it;
            // FLYWEIGHT_CUBLAS_TILE_ROWS overrides for measurement.
            // The largest of 64/32/16 whose packed buffers fit the workspace
            // (heads * context_limit floats), so a short --context keeps the
            // tensor-core path at 16 rows instead of falling back to the
            // warp kernel. Measured on the 27B at 2K: 64 rows is 6% faster
            // than 16 on the routine itself, which is ~2% of the prefill.
            static const int cublas_tile_rows_env=[]{
                const char*s=std::getenv("FLYWEIGHT_CUBLAS_TILE_ROWS");
                const int v=s?std::atoi(s):0;
                return v>=16&&v<=256?v:0;}();
            // The region's own size: the layout floors it for a 64-row tile
            // (flyweight_v2_workspace.hpp), so a short context still fits one.
            const std::uint64_t attention_workspace=
                workspace_layout.attention_scores.size;
            auto tile_buffers=[&](int tile_rows){
                return device_align(static_cast<std::uint64_t>(tile_rows)*heads*head_dim*sizeof(std::uint16_t))
                    +device_align(static_cast<std::uint64_t>(tile_rows)*heads*head_dim*sizeof(float))
                    +device_align(static_cast<std::uint64_t>(tile_rows)*heads*3*sizeof(float));
            };
            int cublas_tile_rows_setting=cublas_tile_rows_env;
            if(!cublas_tile_rows_setting){
                cublas_tile_rows_setting=16;
                for(int candidate:{64,32})
                    if(tile_buffers(candidate)<=attention_workspace){cublas_tile_rows_setting=candidate;break;}
            }
            const std::uint64_t block_capacity=cublas_group
                ?score_workspace_bytes/
                    (static_cast<std::uint64_t>(cublas_tile_rows_setting)*
                     static_cast<std::uint64_t>(heads)*sizeof(float)):0;
            const int cublas_block_tokens=static_cast<int>(
                std::min<std::uint64_t>(block_capacity,max_tokens));
            const int cublas_tile_rows=cublas_block_tokens>=256?cublas_tile_rows_setting:0;
            const std::uint64_t packed_query_bytes=device_align(
                static_cast<std::uint64_t>(cublas_tile_rows_setting)*heads*head_dim*
                sizeof(std::uint16_t));
            const std::uint64_t packed_output_bytes=device_align(
                static_cast<std::uint64_t>(cublas_tile_rows_setting)*heads*head_dim*sizeof(float));
            const std::uint64_t flash_state_bytes=device_align(
                static_cast<std::uint64_t>(cublas_tile_rows_setting)*heads*3*sizeof(float));
            const auto flash_state=
                attention_scores+packed_query_bytes+packed_output_bytes;
            const bool cublas_workspace_ok=
                packed_query_bytes+packed_output_bytes+flash_state_bytes<=
                attention_workspace;
            // The tensor-core prefill routines fold Qwen's per-channel sigmoid
            // gate in themselves, so Laguna, whose gate is a per-head softplus,
            // cannot use them and takes the warp path with its own gate kernel.
            // K2-Horizon runs them ungated (the unpack the rotated turbo path
            // already uses) and applies its softplus gate afterwards.
            // A handful of rows -- MTP verification, a prompt's last short
            // chunk -- attends row by row through the decode dispatch instead
            // of the batched kernels below. Those parallelize over query rows
            // (one block per head and 32 rows, or a cuBLAS tile of 16-64 rows),
            // so three rows leave the card idle while each block walks the whole
            // prefix alone, and a quantized cache is first expanded to f16 over
            // the full prefix every pass. On the 27B hybrid a 3-row verify pass
            // grew 43 -> 270 ms between a 300- and a 10k-token context, making
            // MTP 4x slower than plain decode, whose split-context tiles stay
            // flat. FLYWEIGHT_VERIFY_DECODE_ATTENTION=0 restores the batched path.
            const bool verify_decode_attention=
                rows<=kQ8RowBatch&&!qsa_chunk_selecting&&!laguna&&!ungated&&
                qwen_verify_decode_attention_enabled();
            // One fused tensor-core launch where a kernel exists for the
            // shape (256-dim heads in 8-way groups: Qwen4-35B). It keeps the
            // scores in registers, where the GEMM routine below writes them
            // out, runs a softmax pass over them and reads them back.
            // FLYWEIGHT_ATTN_PREFILL_MMA=0 restores the GEMM routine.
            const char*mma_prefill_env=std::getenv("FLYWEIGHT_ATTN_PREFILL_MMA");
            const bool mma_prefill_enabled=!(mma_prefill_env&&mma_prefill_env[0]=='0');
            const char*mma_prefill_kernel=nullptr;
            // Not on the CPU backend: a process that ran CUDA earlier still
            // holds the module's handles, so the name lookup below succeeds
            // there for a kernel the host corpus does not have.
            if(mma_prefill_enabled&&!flyweight_backend_is_cpu()&&
               !verify_decode_attention&&
               !qsa_chunk_selecting&&!laguna&&!layer.attention_window&&
               (cublas_prefill_forced||max_tokens>=512)&&!cublas_prefill_disabled&&
               (runtime.options.cache_type_k==1||runtime.options.cache_type_k==2||
                runtime.options.cache_type_k==3)&&
               runtime.options.cache_type_v==runtime.options.cache_type_k&&
               head_dim==256&&heads==kv_heads*8&&
               static_cast<int>(runtime.position)+span_begin+rows<=capacity){
                // q8_0 widens to f16 operands while it stages a tile, so it
                // takes the f16 arithmetic; before it had no fused kernel and
                // went through the f16 window staging (14.7K prompt -5%).
                const bool bf16=runtime.options.cache_type_k==2;
                const bool q8=runtime.options.cache_type_k==3;
                const char*name=ungated
                    ?(q8?"qwen_attention_prefill_mma_q8_256_s8"
                     :bf16?"qwen_attention_prefill_mma_bf16_256_s8"
                          :"qwen_attention_prefill_mma_f16_256_s8")
                    :(q8?"qwen_attention_prefill_mma_gate_q8_256_s8"
                     :bf16?"qwen_attention_prefill_mma_gate_bf16_256_s8"
                          :"qwen_attention_prefill_mma_gate_f16_256_s8");
                if(flyweight_gpu_kernel_available(name))mma_prefill_kernel=name;
            }
            if(mma_prefill_kernel){
                int base=static_cast<int>(runtime.position)+span_begin;
                void*attention_args[]={const_cast<std::uint64_t*>(&queries),const_cast<std::uint64_t*>(&gates),&cache_keys,&cache_values,const_cast<std::uint64_t*>(&third),const_cast<int*>(&heads),const_cast<int*>(&kv_heads),&rows,&capacity,&base,&scale};
                launch(mma_prefill_kernel,(static_cast<std::uint32_t>(rows)+15)/16,static_cast<std::uint32_t>(kv_heads),256,attention_args);
            }
            const bool cublas_prefill_done=
                mma_prefill_kernel||(
                !verify_decode_attention&&
                !qsa_chunk_selecting&&
                cublas_prefill_requested&&!laguna&&!layer.attention_window&&
                // f16 and bf16 both: the cache is handed to cuBLAS in
                // place, so what matters is that it is a 16-bit float the GEMM
                // has a type code for, and that K and V agree -- one code feeds
                // both. bf16 was excluded for no reason inherent to the path,
                // and paid ~2.5x prefill for it at 48k.
                (runtime.options.cache_type_k==1||
                 runtime.options.cache_type_k==2)&&
                runtime.options.cache_type_v==runtime.options.cache_type_k&&
                cublas_tile_rows>0&&
                cublas_workspace_ok&&
                flyweight_gpu_attention_prefill_cublas(
                    runtime.options.cache_type_k,
                    queries,gates,cache_keys,cache_values,
                    attention_scores,first,second,
                    attention_scores+packed_query_bytes,flash_state,third,
                    runtime.stream,heads,kv_heads,head_dim,rows,capacity,
                    static_cast<int>(runtime.position)+span_begin,
                    0,
                    cublas_tile_rows,cublas_block_tokens,scale,ungated?0:1)==0);
            // FLYWEIGHT_ATTN_PREFILL_TRACE=1: which attention path actually ran,
            // printed for the first few layers. The cuBLAS attempt fails
            // silently by design (missing library, kernel, workspace), so a
            // fallback is invisible without this -- and a dormant tensor-core
            // path looks exactly like a slow one.
            if(std::getenv("FLYWEIGHT_ATTN_PREFILL_TRACE")){
                // The first few layers, and again whenever the kernel changes
                // (another cache type later in the same process).
                static int shown=0;
                static const char*last_kernel=nullptr;
                if(mma_prefill_kernel!=last_kernel){last_kernel=mma_prefill_kernel;shown=0;}
                if(shown<4){++shown;
                    std::fprintf(stderr,
                        "[attn-prefill] layer=%u mma=%d cublas=%d requested=%d tile=%d block=%d rows=%d\n",
                        layer_number,(int)(mma_prefill_kernel!=nullptr),(int)cublas_prefill_done,
                        (int)cublas_prefill_requested,cublas_tile_rows,
                        cublas_block_tokens,rows);}
            }
            // The batched form of the per-row loop below: indexer queries for
            // the whole span, then per kQsaRowsBatch rows one scoring launch,
            // one device-side selection and one sparse attention launch -- no
            // host round-trip. Selection is bit-identical to qwen_qsa_select;
            // rows still inside the budget get their whole prefix as the slot
            // list. q8_0 cache and 256-dim heads in groups of at most 8 (the
            // shapes the attention kernel covers); FLYWEIGHT_QSA_BATCHED=0
            // keeps the per-row loop.
            // Read per chunk, not memoized: a second runtime in the process
            // must see its own setting.
            const char*qsa_batched_env=std::getenv("FLYWEIGHT_QSA_BATCHED");
            const bool qsa_batched_enabled=!(qsa_batched_env&&qsa_batched_env[0]=='0');
            // The union attention (qsa_union_build + qsa_union_attention_*):
            // every row of the span is scored and selected per batch as
            // below, then one launch attends the whole span, 16 rows per
            // block over the union of their selections. It also covers an
            // f16 cache, which the per-row kernels do not. GPU only (mma),
            // groups of exactly 8; FLYWEIGHT_QSA_UNION=0 keeps the per-batch
            // attention.
            const bool qsa_cache_q8=runtime.options.cache_type_k==3&&runtime.options.cache_type_v==3;
            const bool qsa_cache_f16=runtime.options.cache_type_k==1&&runtime.options.cache_type_v==1;
            const char*qsa_union_kernel=qsa_cache_q8?"qsa_union_attention_gate_q8_256"
                :qsa_cache_f16?"qsa_union_attention_gate_f16_256":nullptr;
            const char*qsa_union_env=std::getenv("FLYWEIGHT_QSA_UNION");
            const int qsa_slot_stride=qsa_ratio>0
                ?static_cast<int>(runtime.model->config.indexer_top_k)/qsa_ratio*qsa_ratio+qsa_ratio-1:0;
            // A verify pass has too few rows for the 16-row tiles of either
            // batched kernel: two blocks would walk the lists alone, 0.48 ms
            // a layer. Its rows are split along the keys instead, as decode
            // splits its one.
            static const bool qsa_row_tiles_enabled=[]{
                const char*setting=std::getenv("FLYWEIGHT_VERIFY_ATTENTION_ROWS");
                return !setting||setting[0]!='0';
            }();
            const int qsa_row_tile=qsa_chunk_selecting&&qsa_row_tiles_enabled&&
                    qsa_batched_enabled&&rows<=kQ8RowBatch&&
                    flyweight_gpu_kernel_available("qsa_attention_row_tiles_gqa_q8_256")
                ?kv_q8x_rows_tile_tokens(runtime,qsa_slot_stride,rows,head_dim,
                                         heads,kv_heads):0;
            const bool qsa_union=!qsa_row_tile&&qsa_chunk_selecting&&qsa_union_kernel&&
                !(qsa_union_env&&qsa_union_env[0]=='0')&&
                !flyweight_backend_is_cpu()&&heads==kv_heads*8&&head_dim==256&&
                qsa_ratio>0&&32%qsa_ratio==0&&
                static_cast<std::uint64_t>(runtime.position)+span_begin+rows<=runtime.options.context_limit&&
                workspace_layout.qsa_slots.size>=static_cast<std::uint64_t>(rows)*(qsa_slot_stride+1)*sizeof(std::int32_t)&&
                workspace_layout.qsa_union.size>0&&
                flyweight_gpu_kernel_available("qsa_union_build")&&
                flyweight_gpu_kernel_available(qsa_union_kernel);
            const bool qsa_batched=qsa_chunk_selecting&&qsa_batched_enabled&&
                (qsa_cache_q8||qsa_union)&&
                head_dim==256&&kv_heads>0&&heads%kv_heads==0&&heads/kv_heads<=8&&
                qsa_key_len<=128&&qsa_key_len%4==0&&
                static_cast<std::uint64_t>(runtime.position)+span_begin+rows<=layer.cache_capacity&&
                static_cast<int>(runtime.position)+span_begin+rows<=capacity;
            if(qsa_batched){
                // FLYWEIGHT_QSA_TRACE=1: proof the batched path ran.
                if(std::getenv("FLYWEIGHT_QSA_TRACE")){
                    static bool shown=false;
                    if(!shown){shown=true;
                        std::fprintf(stderr,"[qsa] batched prefill: layer=%u rows=%d base=%d\n",
                            layer_number,rows,static_cast<int>(runtime.position)+span_begin);}
                }
                dense_rows(layer.indexer_q,normalized,qsa_query_base,
                           hidden_size,qsa_heads*qsa_key_len);
                const int qsa_rotary=std::min(rotary,qsa_key_len);
                auto qnorm_w=runtime.device_tensors[layer.indexer_q_norm];
                std::uint64_t blocks=runtime.state+layer.qsa_blocks;
                // `first` is free (the rows' roped keys went to the cache in
                // the store loop) and takes the normed+roped indexer queries.
                std::uint64_t prepped=first;
                auto projected=qsa_query_base;
                int base=static_cast<int>(runtime.position)+span_begin;
                void*prep_args[]={&projected,&qnorm_w,&prepped,
                    const_cast<int*>(&qsa_heads),const_cast<int*>(&qsa_key_len),
                    const_cast<int*>(&qsa_rotary),&base,
                    const_cast<float*>(&theta),const_cast<float*>(&epsilon)};
                launch("qsa_query_rows",static_cast<std::uint32_t>(qsa_heads),
                       static_cast<std::uint32_t>(rows),256,prep_args);
                const int batch_rows=static_cast<int>(std::min<std::uint64_t>(
                    flyweight::v2::workspace::kQsaRowsBatch,static_cast<std::uint64_t>(rows)));
                int score_stride=static_cast<int>(layer.cache_capacity/qsa_ratio+1);
                const int budget_blocks=static_cast<int>(runtime.model->config.indexer_top_k)/qsa_ratio;
                int slot_stride=budget_blocks*qsa_ratio+qsa_ratio-1;
                std::uint64_t counts=qsa_slots_base+
                    static_cast<std::uint64_t>(batch_rows)*slot_stride*sizeof(std::int32_t);
                std::uint64_t slots=qsa_slots_base,scores=qsa_scores_base;
                // On the GPU each row attends its slot list on the tensor
                // cores, the head group as the mma's N (groups of exactly 8);
                // the CPU backend, which has no mma, and other groups keep
                // the f32 kernel.
                const bool qsa_mma=!flyweight_backend_is_cpu()&&heads==kv_heads*8&&
                    flyweight_gpu_kernel_available("qsa_attention_rows_gqa_q8_256");
                // Union: lists for the whole span, lengths after them.
                const std::uint64_t union_counts=qsa_slots_base+
                    static_cast<std::uint64_t>(rows)*slot_stride*sizeof(std::int32_t);
                for(int row0=0;row0<rows;row0+=batch_rows){
                    int n=std::min(batch_rows,rows-row0);
                    if(qsa_union){
                        slots=qsa_slots_base+static_cast<std::uint64_t>(row0)*slot_stride*sizeof(std::int32_t);
                        counts=union_counts+static_cast<std::uint64_t>(row0)*sizeof(std::int32_t);
                    }
                    int batch_base=base+row0;
                    auto batch_queries=prepped+static_cast<std::uint64_t>(row0)*qsa_heads*qsa_key_len*sizeof(float);
                    const int max_blocks=(batch_base+n)/qsa_ratio;
                    if(max_blocks>0){
                        void*score_args[]={&batch_queries,&blocks,&scores,&score_stride,
                            &batch_base,&n,const_cast<int*>(&qsa_ratio),
                            const_cast<int*>(&qsa_heads),const_cast<int*>(&qsa_key_len)};
                        launch("qsa_block_scores_rows",static_cast<std::uint32_t>((max_blocks+31)/32),
                               static_cast<std::uint32_t>((n+31)/32),256,score_args);
                    }
                    int ratio_arg=qsa_ratio,budget_arg=budget_blocks;
                    void*select_args[]={&scores,&score_stride,&slots,&slot_stride,&counts,
                        &batch_base,&ratio_arg,&budget_arg};
                    launch("qsa_select_rows",static_cast<std::uint32_t>(n),1,256,select_args);
                    if(qsa_union)continue;
                    if(qsa_row_tile){
                        // Every list fits slot_stride; a shorter one leaves
                        // its last tiles empty, which the merge skips.
                        int tile=qsa_row_tile,tile_count=(slot_stride+tile-1)/tile;
                        auto all_queries=queries,all_gates=gates,all_out=third;
                        std::uint64_t records=attention_scores;
                        if(std::getenv("FLYWEIGHT_QSA_TRACE")){
                            static bool shown=false;
                            if(!shown){shown=true;
                                std::fprintf(stderr,"[qsa] row tiles: layer=%u rows=%d tiles=%d\n",
                                    layer_number,rows,tile_count);}
                        }
                        void*tile_args[]={&all_queries,&cache_keys,&cache_values,&slots,
                            &slot_stride,&counts,const_cast<int*>(&heads),
                            const_cast<int*>(&kv_heads),&capacity,&scale,&records,
                            &tile,&tile_count};
                        launch("qsa_attention_row_tiles_gqa_q8_256",
                               static_cast<std::uint32_t>(kv_heads),
                               static_cast<std::uint32_t>(tile_count*rows),128,tile_args);
                        void*merge_args[]={&records,&all_gates,&all_out,
                            const_cast<int*>(&heads),const_cast<int*>(&head_dim),&tile_count};
                        launch("kv_attention_fused_merge_gate_rows256",
                               static_cast<std::uint32_t>(heads),
                               static_cast<std::uint32_t>(rows),256,merge_args);
                        continue;
                    }
                    auto batch_q=queries+static_cast<std::uint64_t>(row0)*query_elements*sizeof(float);
                    auto batch_g=gates+static_cast<std::uint64_t>(row0)*query_elements*sizeof(float);
                    auto batch_out=third+static_cast<std::uint64_t>(row0)*query_elements*sizeof(float);
                    void*attention_args[]={&batch_q,&batch_g,&cache_keys,&cache_values,
                        &slots,&slot_stride,&counts,&batch_out,
                        const_cast<int*>(&heads),const_cast<int*>(&kv_heads),
                        &capacity,&scale};
                    if(qsa_mma){
                        std::uint64_t no_partial=0;int whole_rows=0;
                        void*mma_args[]={&batch_q,&batch_g,&cache_keys,&cache_values,
                            &slots,&slot_stride,&counts,&batch_out,
                            const_cast<int*>(&heads),const_cast<int*>(&kv_heads),
                            &capacity,&scale,&no_partial,&whole_rows};
                        launch("qsa_attention_rows_gqa_q8_256",static_cast<std::uint32_t>(kv_heads),
                               static_cast<std::uint32_t>(n),128,mma_args);
                        continue;
                    }
                    launch("qsa_attention_rows_q8_256",static_cast<std::uint32_t>(n),
                           static_cast<std::uint32_t>(kv_heads),256,attention_args);
                }
                if(qsa_union){
                    if(std::getenv("FLYWEIGHT_QSA_TRACE")){
                        static bool shown=false;
                        if(!shown){shown=true;
                            std::fprintf(stderr,"[qsa] union attention: layer=%u rows=%d\n",layer_number,rows);}
                    }
                    const int tiles=(rows+15)/16;
                    int union_stride=static_cast<int>(flyweight::v2::workspace::qsa_union_entries(
                        runtime.options.context_limit,runtime.model->config.indexer_top_k,
                        static_cast<std::uint64_t>(qsa_ratio)));
                    int mask_stride=static_cast<int>(runtime.options.context_limit/qsa_ratio+1);
                    std::uint64_t union_blocks=workspace_layout.qsa_union.address(rows_workspace);
                    std::uint64_t union_lengths=union_blocks+
                        static_cast<std::uint64_t>(tiles)*union_stride*2*sizeof(std::int32_t);
                    std::uint64_t union_masks=union_lengths+static_cast<std::uint64_t>(tiles)*sizeof(std::int32_t);
                    std::uint64_t all_slots=qsa_slots_base,all_counts=union_counts;
                    int all_rows=rows,ratio_arg=qsa_ratio;
                    void*build_args[]={&all_slots,&slot_stride,&all_counts,&all_rows,&base,
                        &ratio_arg,&union_masks,&mask_stride,&union_blocks,&union_stride,&union_lengths};
                    launch("qsa_union_build",static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        flyweight::v2::workspace::kQsaUnionBuilders,static_cast<std::uint64_t>(tiles))),
                        1,256,build_args);
                    auto all_q=queries,all_g=gates,all_out=third;
                    void*union_args[]={&all_q,&all_g,&cache_keys,&cache_values,&all_out,
                        const_cast<int*>(&heads),const_cast<int*>(&kv_heads),&all_rows,
                        &capacity,&base,&scale,&ratio_arg,&union_blocks,&union_lengths,&union_stride};
                    launch(qsa_union_kernel,static_cast<std::uint32_t>(tiles),
                           static_cast<std::uint32_t>(kv_heads),256,union_args);
                    // FLYWEIGHT_QSA_UNION_STATS=1 (debug, synchronises): each
                    // launch's union size against the rows' own lists.
                    if(std::getenv("FLYWEIGHT_QSA_UNION_STATS")){
                        std::vector<std::int32_t> lengths(tiles),row_counts(rows);
                        if(flyweight_gpu_download(lengths.data(),union_lengths,tiles*sizeof(std::int32_t),runtime.stream)==0&&
                           flyweight_gpu_download(row_counts.data(),union_counts,rows*sizeof(std::int32_t),runtime.stream)==0&&
                           flyweight_gpu_stream_sync(runtime.stream)==0){
                            double unioned=0,own=0;
                            for(int t=0;t<tiles;++t)unioned+=lengths[t];
                            for(int r=0;r<rows;++r)own+=(row_counts[r]+qsa_ratio-1)/qsa_ratio;
                            std::fprintf(stderr,"[qsa-union] layer=%u base=%d rows=%d union/own=%.2f\n",
                                layer_number,base,rows,(unioned/tiles)/(own/rows));
                        }
                    }
                }
            }else if(qsa_chunk_selecting){
                // Per-row sparse attention: rows past the indexer budget score
                // the block keys, keep the top budget/ratio blocks + tail, and
                // attend over that slot list; rows still below it take the
                // dense ring pair -- identical math to the batched tiers.
                dense_rows(layer.indexer_q,normalized,qsa_query_base,
                           hidden_size,qsa_heads*qsa_key_len);
                const int qsa_rotary=std::min(rotary,qsa_key_len);
                auto qnorm_w=runtime.device_tensors[layer.indexer_q_norm];
                std::uint64_t blocks=runtime.state+layer.qsa_blocks;
                for(int token=0;token<rows;++token){
                    auto query=queries+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    auto gate=gates+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    int position=static_cast<int>(runtime.position)+span_begin+token;
                    auto attended=second+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    int n_sel=0;
                    if(qwen_qsa_selecting(runtime,layer,static_cast<std::uint64_t>(position))){
                        const int complete=(position+1)/qsa_ratio;
                        auto projected_q=qsa_query_base+static_cast<std::uint64_t>(token)*qsa_heads*qsa_key_len*sizeof(float);
                        // `first` is free per row (its roped key went to the
                        // cache in the store loop); it takes the normed+roped
                        // indexer queries.
                        auto prepped=first+static_cast<std::uint64_t>(token)*q_size*sizeof(float);
                        void*prep_args[]={&projected_q,&qnorm_w,&prepped,
                            const_cast<int*>(&qsa_heads),const_cast<int*>(&qsa_key_len),
                            const_cast<int*>(&qsa_rotary),&position,
                            const_cast<float*>(&theta),const_cast<float*>(&epsilon)};
                        launch("qwen_attention_key",qsa_heads,1,256,prep_args);
                        void*bscore_args[]={&prepped,&blocks,
                            const_cast<std::uint64_t*>(&qsa_scores_base),
                            const_cast<int*>(&complete),const_cast<int*>(&qsa_heads),
                            const_cast<int*>(&qsa_key_len)};
                        launch("qsa_block_scores",
                            (static_cast<std::uint32_t>(complete)+255)/256,1,256,bscore_args);
                        n_sel=qwen_qsa_select(runtime,layer,qsa_scores_base,
                            qsa_slots_base,static_cast<std::uint64_t>(position));
                    }
                    if(n_sel){
                        void*score_args[]={&query,&cache_keys,
                            const_cast<std::uint64_t*>(&qsa_slots_base),
                            const_cast<std::uint64_t*>(&attention_scores),
                            const_cast<int*>(&heads),const_cast<int*>(&kv_heads),
                            const_cast<int*>(&head_dim),&n_sel,&capacity,&scale};
                        launch(kv_scores_indexed_kernel(runtime),heads,
                            (static_cast<std::uint32_t>(n_sel)+255)/256,256,score_args);
                        void*value_args[]={const_cast<std::uint64_t*>(&attention_scores),
                            &cache_values,const_cast<std::uint64_t*>(&qsa_slots_base),
                            &attended,const_cast<int*>(&heads),const_cast<int*>(&kv_heads),
                            const_cast<int*>(&head_dim),&n_sel,&capacity};
                        launch(kv_values_indexed_kernel(runtime),heads,1,256,value_args);
                    }else{
                        const auto view=attention_cache_view(layer,static_cast<std::uint64_t>(position));
                        int tokens=view.tokens,first_slot=view.first;
                        void*score_args[]={&query,&cache_keys,const_cast<std::uint64_t*>(&attention_scores),const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&tokens,&capacity,&first_slot,&scale};
                        launch(kv_scores_ring_kernel(runtime),heads,(tokens+255)/256,256,score_args);
                        void*value_args[]={const_cast<std::uint64_t*>(&attention_scores),&cache_values,&attended,const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&tokens,&capacity,&first_slot};
                        launch(kv_values_ring_kernel(runtime),heads,1,256,value_args);
                    }
                    auto gated=third+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    int elements=query_elements;
                    void*token_gate_args[]={&attended,&gate,&gated,&elements};
                    launch("qwen_attention_gate",(elements+255)/256,1,256,token_gate_args);
                }
            }else if(verify_decode_attention){
                // Each row sees its own causal prefix: the rows' keys and values
                // are already in the cache (the store loop above), and row t
                // attends over positions up to its own.
                const auto last_view=attention_cache_view(layer,
                    runtime.position+static_cast<std::uint64_t>(span_begin+rows-1));
                // All rows in one launch and their gates in the merge: row by
                // row it was three launches a row, and the GPU idled longer
                // between them than they ran.
                static const bool attention_rows_enabled=[]{
                    const char*setting=std::getenv("FLYWEIGHT_VERIFY_ATTENTION_ROWS");
                    return !setting||setting[0]!='0';
                }();
                int rows_tile=attention_rows_enabled&&!layer.attention_window&&
                        !last_view.first&&last_view.tokens>=rows
                    ?kv_q8x_rows_tile_tokens(runtime,last_view.tokens,rows,head_dim,
                                             heads,kv_heads):0;
                if(rows_tile){
                    int tile_count=(last_view.tokens+rows_tile-1)/rows_tile;
                    int first_tokens=last_view.tokens-rows+1;
                    int slots=last_view.capacity;
                    void*rows_args[]={const_cast<std::uint64_t*>(&queries),&cache_keys,&cache_values,
                        const_cast<std::uint64_t*>(&attention_scores),const_cast<int*>(&heads),
                        const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&first_tokens,
                        &slots,&scale,&rows_tile,&tile_count};
                    launch("kv_attention_gqa_q8x_rows_256_s8",kv_heads,
                           static_cast<std::uint32_t>(tile_count*rows),128,rows_args);
                    void*merge_args[]={const_cast<std::uint64_t*>(&attention_scores),
                        const_cast<std::uint64_t*>(&gates),&third,const_cast<int*>(&heads),
                        const_cast<int*>(&head_dim),&tile_count};
                    launch("kv_attention_fused_merge_gate_rows256",heads,
                           static_cast<std::uint32_t>(rows),256,merge_args);
                }
                for(int token=rows_tile?rows:0;token<rows;++token){
                    auto query=queries+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    auto gate=gates+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    auto attended=second+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    auto gated=third+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                    const int position=static_cast<int>(runtime.position)+span_begin+token;
                    const auto view=attention_cache_view(layer,static_cast<std::uint64_t>(position));
                    // `first` is free (its roped keys went to the cache) and
                    // takes the f16 query the cuBLAS route stages.
                    qwen_decode_attention_full(runtime,launch,query,first,
                        cache_keys,cache_values,attention_scores,attended,
                        heads,kv_heads,head_dim,view.tokens,view.capacity,
                        view.first,scale);
                    int elements=query_elements;
                    void*token_gate_args[]={&attended,&gate,&gated,&elements};
                    launch("qwen_attention_gate",(elements+255)/256,1,256,token_gate_args);
                }
            }else if(cublas_prefill_done){
                // Tensor-core attention wrote the rows to third: gated for
                // Qwen, plain for K2-Horizon, whose gate runs here in place.
                k2_attended=third;
                if(k2_gate){
                    int elements=rows*query_elements;
                    void*gate_args[]={const_cast<std::uint64_t*>(&third),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&elements};
                    launch("k2_attention_gate",(elements+255)/256,1,256,gate_args);
                }
            }else if(!layer.attention_window&&head_dim%32==0&&head_dim<=256&&
                     kv_fused_prefill_ok(runtime)&&
                     // ...unless the cache is one that stages onto the
                     // tensor-core path and the prefix is long enough to take
                     // it. q8_0 measured 266 tok/s here at 48k against f16's
                     // 712 on that path, and the gap grows with context.
                     !(runtime.options.cache_type_k==3&&
                       runtime.options.cache_type_v==3&&
                       cublas_prefill_requested&&cublas_tile_rows>0&&
                       cublas_workspace_ok)){
                // One warp streams the KV cache once for 4 query rows: cache
                // traffic per chunk stops scaling with per-token passes, which
                // dominated long-context prefill.
                int base=static_cast<int>(runtime.position)+span_begin;
                // KV_PREFILL's last parameter is the attention window, 0 on
                // this branch. Omitting it left the driver reading the twelfth
                // argument pointer from whatever followed this array on the
                // stack: harmless until an unrelated change moved the frame,
                // then cuLaunchKernel returned "invalid argument".
                int no_window=0;
                void*attention_args[]={const_cast<std::uint64_t*>(&queries),&cache_keys,&cache_values,const_cast<std::uint64_t*>(&second),const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&base,&rows,&capacity,&scale,&no_window};
                launch(kv_prefill_kernel(runtime),heads,(static_cast<std::uint32_t>(rows)+31)/32,256,attention_args);
                int elements=rows*query_elements;
                if(ungated){
                    if(k2_gate){
                        void*gate_args[]={const_cast<std::uint64_t*>(&second),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&elements};
                        launch("k2_attention_gate",(elements+255)/256,1,256,gate_args);
                    }
                }else if(laguna){
                    void*gate_args[]={const_cast<std::uint64_t*>(&second),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&rows,const_cast<int*>(&heads),const_cast<int*>(&head_dim)};
                    launch("laguna_attention_gate_rows",(elements+255)/256,1,256,gate_args);
                }else{
                    void*gate_args[]={const_cast<std::uint64_t*>(&second),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&elements};
                    launch("qwen_attention_gate",(elements+255)/256,1,256,gate_args);
                }
            }else if(std::uint64_t stage_keys=0,stage_values=0,staged=0;
                     !laguna&&
                     (staged=qwen_kv_prefill_stage(
                         runtime,layer,queries,cache_keys,cache_values,
                         heads,kv_heads,head_dim,rows,
                         static_cast<int>(runtime.position)+span_begin,
                         cublas_prefill_requested&&cublas_tile_rows>0&&
                             cublas_workspace_ok,
                         stage_keys,stage_values))!=0){
                const bool rotated=staged==2;
                // Staged keys are contiguous. The retained full-prefix buffer
                // keeps the cache's layer stride; compact ring staging uses
                // capacity == window. cuBLAS runs ungated here because the
                // values are still rotated: the gate is a sigmoid and has to
                // wait until after the inverse rotation below.
                const int absolute_base=static_cast<int>(runtime.position)+span_begin;
                const int first_absolute=layer.attention_window
                    ?std::max(0,absolute_base-static_cast<int>(layer.attention_window)+1):0;
                const int base=absolute_base-first_absolute;
                const int window=base+rows;
                int staged_capacity=(runtime.options.cache_type_k==5&&
                    runtime.options.cache_type_v==5&&runtime.turbo_prefill_expanded&&
                    !layer.attention_window&&layer.prefill_expanded_bytes)
                    ?static_cast<int>(layer.cache_capacity):window;
                const int staged_kv_type=(runtime.options.cache_type_k==2&&
                    runtime.options.cache_type_v==2)?2:1;
                int staged_attention_window=static_cast<int>(layer.attention_window);
                int vectors=rows*heads,value_stream=1,elements=rows*query_elements;
                const bool staged_cublas=
                    cublas_prefill_requested&&cublas_tile_rows>0&&
                    cublas_workspace_ok&&
                    flyweight_gpu_attention_prefill_cublas(
                        // Quantized caches are expanded to f16; a 16-bit cache
                        // is unwrapped without changing its representation.
                        staged_kv_type,
                        queries,gates,stage_keys,stage_values,
                        attention_scores,first,second,
                        attention_scores+packed_query_bytes,flash_state,third,
                        runtime.stream,heads,kv_heads,head_dim,rows,staged_capacity,
                        base,staged_attention_window,
                        cublas_tile_rows,cublas_block_tokens,scale,
                        (rotated||ungated)?0:1)==0;
                if(!staged_cublas){
                    void*attention_args[]={const_cast<std::uint64_t*>(&queries),&stage_keys,&stage_values,const_cast<std::uint64_t*>(&third),const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),const_cast<int*>(&base),const_cast<int*>(&rows),&staged_capacity,&scale,&staged_attention_window};
                    launch(staged_kv_type==2?"kv_attention_prefill_bf16":"kv_attention_prefill_f16",heads,(static_cast<std::uint32_t>(rows)+31)/32,256,attention_args);
                }
                // Undo exactly what the staging did. A rotated cache owes an
                // inverse transform and then the gate; an unrotated one was
                // gated by the attention kernel itself, unless the fallback
                // above ran, which never gates.
                if(rotated){
                    void*unrotate_args[]={const_cast<std::uint64_t*>(&third),&vectors,const_cast<int*>(&head_dim),&value_stream};
                    launch("turbo_unrotate_rows",static_cast<std::uint32_t>(vectors),1,256,unrotate_args);
                }
                if(ungated){
                    k2_attended=third;
                    if(k2_gate){
                        void*gate_args[]={const_cast<std::uint64_t*>(&third),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&elements};
                        launch("k2_attention_gate",(elements+255)/256,1,256,gate_args);
                    }
                }else if(rotated||!staged_cublas){
                    void*gate_args[]={const_cast<std::uint64_t*>(&third),const_cast<std::uint64_t*>(&gates),const_cast<std::uint64_t*>(&third),&elements};
                    launch("qwen_attention_gate",(elements+255)/256,1,256,gate_args);
                }
            }else for(int token=0;token<rows;++token){
                auto query=queries+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                auto gate=gates+static_cast<std::uint64_t>(token)*
                    (laguna?heads:query_elements)*sizeof(float);
                int position=static_cast<int>(runtime.position)+span_begin+token;
                const auto view=attention_cache_view(layer,static_cast<std::uint64_t>(position));
                int tokens=view.tokens,first_slot=view.first;
                void*score_args[]={&query,&cache_keys,const_cast<std::uint64_t*>(&attention_scores),const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&tokens,&capacity,&first_slot,&scale};
                launch(kv_scores_ring_kernel(runtime),heads,(tokens+255)/256,256,score_args);
                auto attended=second+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                void*value_args[]={const_cast<std::uint64_t*>(&attention_scores),&cache_values,&attended,const_cast<int*>(&heads),const_cast<int*>(&kv_heads),const_cast<int*>(&head_dim),&tokens,&capacity,&first_slot};
                launch(kv_values_ring_kernel(runtime),heads,1,256,value_args);
                if(ungated){
                    if(k2_gate){
                        auto gate=gates+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                        auto gated=third+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);
                        int elements=query_elements;
                        void*token_gate_args[]={&attended,&gate,&gated,&elements};
                        launch("k2_attention_gate",(elements+255)/256,1,256,token_gate_args);
                    }
                }else{
                    auto gated=third+static_cast<std::uint64_t>(token)*query_elements*sizeof(float);int elements=query_elements;
                    if(laguna){
                        void*token_gate_args[]={&attended,&gate,&gated,
                                                const_cast<int*>(&heads),const_cast<int*>(&head_dim)};
                        launch("laguna_attention_gate",(elements+255)/256,1,256,token_gate_args);
                    }else{
                        void*token_gate_args[]={&attended,&gate,&gated,&elements};launch("qwen_attention_gate",(elements+255)/256,1,256,token_gate_args);
                    }
                }
            }
            if(core_part==CorePart::mixer)return true;
            dense(4,ungated?(k2_gate?third:k2_attended):third,residual,query_elements,hidden_size);
            // Muse Glimmer normalizes the attention output before the residual
            // join rather than adding it raw.
            if(muse)post_rms_rows(residual,tensor(8));
            if(runtime.qwen4exp)hc_post_rows(residual);
            else add_rows(residual,hidden);
            moe_base=qwen_ffn_base(runtime,layer);
        }
        if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_core_end_event,runtime.stream)!=0)
            throw std::runtime_error("native Qwen prefill core profiling event failed");
        if(runtime.qwen4exp)
            hc_pre_rows(tensor(moe_base),layer.hc_ffn_down,layer.hc_ffn_up,
                        layer.hc_ffn_inject);
        else rms_rows(residual,tensor(moe_base),normalized);
        phase(layer_number,"moerms");
        if(layer.dense_ffn){
            // Dense block over the whole row batch: one SwiGLU per token, no
            // router or experts. `first` holds gate and up back to back.
            const int dense_intermediate=qwen_dense_intermediate(runtime,layer,moe_base);
            // A spilled block still has to produce this batch's feed-forward.
            // Doing it on the host is right for one token and badly wrong for a
            // batch: the host pays rows x 3 x hidden x intermediate MACs, and on
            // the IQ formats it pays them through a scalar decoder, while the
            // device sits idle. Past a threshold it is cheaper to send the
            // weights the other way -- one upload of the block's triple, then
            // the ordinary device path -- because the upload is a fixed cost
            // per block per chunk while the host compute scales with rows.
            // Measured on this checkpoint at 16 of 64 blocks spilled: the host
            // path gives 17.6 tok/s of prefill against 536 resident.
            const bool stage_ffn=layer.ffn_on_host&&runtime.host_ffn_stage&&
                rows>=qwen_host_ffn_batch_threshold();
            if(stage_ffn){
                const std::size_t ffn_base=qwen_ffn_base(runtime,layer);
                std::uint64_t offset=0;
                std::uint64_t staged[4]={0,0,0,0};
                for(std::size_t role=1;role<=3;++role){
                    const auto index=layer.static_tensors[ffn_base+role];
                    const auto&tensor=runtime.model->tensors[index];
                    staged[role]=runtime.host_ffn_stage+offset;
                    if(flyweight_gpu_upload(staged[role],
                                          tensor_data(*runtime.model,tensor),
                                          tensor.size,runtime.stream)!=0)
                        throw std::runtime_error(
                            "native Qwen staged feed-forward upload failed");
                    offset+=device_align(tensor.size);
                }
                const auto up_half=first+
                    static_cast<std::uint64_t>(rows)*dense_intermediate*sizeof(float);
                dense(moe_base+1,normalized,first,hidden_size,dense_intermediate,staged[1]);
                dense(moe_base+2,normalized,up_half,hidden_size,dense_intermediate,staged[2]);
                int staged_count=rows*dense_intermediate;
                void*staged_silu[]={const_cast<std::uint64_t*>(&first),
                                    const_cast<std::uint64_t*>(&second),&staged_count};
                launch("silu_mul",(static_cast<std::uint32_t>(staged_count)+255)/256,1,256,staged_silu);
                dense(moe_base+3,second,third,dense_intermediate,hidden_size,staged[3]);
                if(runtime.muse)post_rms_rows(third,tensor(13));
                add_rows(residual,third);std::swap(span.hidden,span.residual);
                return false;
            }
            if(layer.ffn_on_host){
                // Spilled block: its weights are not on the device at all, so
                // the SwiGLU runs on the host.
                //
                // The whole batch goes over at once. Row at a time -- with a
                // stream sync per row -- meant this block re-read all of its
                // weights per token while the device path around it read them
                // once per 64-token tile, so the spilled fraction did not
                // shrink as prefill batched and became the entire cost of a
                // token. It also serialized: the device idled through every
                // host row and the host idled through every copy.
                const std::uint64_t batch_bytes=
                    static_cast<std::uint64_t>(rows)*hidden_size*sizeof(float);
                auto*scratch=static_cast<float*>(runtime.dense_host);
                float*host_input=scratch;
                float*host_output=host_input+
                    static_cast<std::size_t>(rows)*hidden_size;
                const auto host_started=std::chrono::steady_clock::now();
                if(flyweight_gpu_download(host_input,normalized,batch_bytes,runtime.stream)!=0||
                   flyweight_gpu_stream_sync(runtime.stream)!=0)
                    throw std::runtime_error("native dense host FFN rows input transfer failed");
                qwen_cpu_dense_ffn_rows(runtime,layer,host_input,host_output,rows);
                if(flyweight_gpu_upload(third,host_output,batch_bytes,runtime.stream)!=0)
                    throw std::runtime_error("native dense host FFN rows output transfer failed");
                runtime.dense_host_nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-host_started).count();
                if(runtime.muse)post_rms_rows(third,tensor(13));
                add_rows(residual,third);std::swap(span.hidden,span.residual);
                return false;
            }
            const auto up_half=first+static_cast<std::uint64_t>(rows)*dense_intermediate*sizeof(float);
            dense(moe_base+1,normalized,first,hidden_size,dense_intermediate);
            dense(moe_base+2,normalized,up_half,hidden_size,dense_intermediate);
            int dense_count=rows*dense_intermediate;
            void*dense_silu_args[]={const_cast<std::uint64_t*>(&first),const_cast<std::uint64_t*>(&second),&dense_count};
            launch("silu_mul",(static_cast<std::uint32_t>(dense_count)+255)/256,1,256,dense_silu_args);
            dense(moe_base+3,second,third,dense_intermediate,hidden_size);
            // Post-FFN norm, mirroring the post-attention norm above.
            if(runtime.muse)post_rms_rows(third,tensor(13));
            add_rows(residual,third);std::swap(span.hidden,span.residual);
            return false;
        }
        dense(moe_base+1,normalized,router_logits,hidden_size,experts);
        phase(layer_number,"router");
        bool route_with_publish=false;
        if(qwen_sigmoid_bias_router(runtime)){
            auto bias=layer.router_bias!=std::numeric_limits<std::uint64_t>::max()
                ?runtime.device_tensors[layer.router_bias]:0;
            int normalize=runtime.model->config.expert_weights_norm?1:0;
            float weight_scale=runtime.model->config.expert_weights_scale;
            void*route_args[]={const_cast<std::uint64_t*>(&router_logits),&bias,
                               const_cast<std::uint64_t*>(&selected_device),
                               const_cast<std::uint64_t*>(&route_weights),&rows,
                               const_cast<int*>(&experts),const_cast<int*>(&top_k),
                               &normalize,&weight_scale};
            launch("route_topk_sigmoid_bias_rows",rows,1,256,route_args,
                   static_cast<std::uint32_t>(2*experts*sizeof(float)));
        }else if(output_tokens&&qwen_route_prior()!=0.0f&&runtime.route_prior_mask){
            // MTP verify under the opt-in residency prior (qwen_route_prior).
            std::uint64_t mask=runtime.route_prior_mask+
                static_cast<std::uint64_t>(layer_number)*experts;
            float prior=qwen_route_prior();
            void*route_args[]={const_cast<std::uint64_t*>(&router_logits),&mask,&prior,
                               const_cast<std::uint64_t*>(&selected_device),
                               const_cast<std::uint64_t*>(&route_weights),&rows,
                               const_cast<int*>(&experts),const_cast<int*>(&top_k)};
            launch("route_topk_prior_rows",rows,1,256,route_args,
                   static_cast<std::uint32_t>(2*experts*sizeof(float)));
        }else{
            void*route_args[]={const_cast<std::uint64_t*>(&router_logits),const_cast<std::uint64_t*>(&selected_device),const_cast<std::uint64_t*>(&route_weights),&rows,const_cast<int*>(&experts),const_cast<int*>(&top_k)};
            // A doorbell pass picks and publishes in one launch, below.
            route_with_publish=bell_rows&&(verify_fused&2)&&rows>1&&experts<=256&&
                hidden_size%4==0&&!flyweight_backend_is_cpu()&&
                flyweight_gpu_kernel_available("qwen_route_publish_rows");
            if(!route_with_publish)
                launch("route_topk_rows",rows,1,256,route_args,experts*sizeof(float));
        }
        if(profile_prefill&&flyweight_gpu_event_record(runtime.prefill_router_end_event,runtime.stream)!=0)
            throw std::runtime_error("native Qwen prefill router profiling event failed");
        const auto selected_bytes=
            static_cast<std::uint64_t>(rows)*top_k*sizeof(std::int32_t);
        const auto weights_bytes=
            static_cast<std::uint64_t>(rows)*top_k*sizeof(float);
        const auto input_bytes=
            static_cast<std::uint64_t>(rows)*hidden_size*sizeof(float);
        if(bell_rows){
            qwen_doorbell_publish_layer(runtime,layer,layer_number,top_k,hidden_size,
                intermediate,experts,selected_device,route_weights,normalized,launch,rows,
                route_with_publish?router_logits:0);
        }else if(!span.routes_deferred){
            if(flyweight_gpu_download(selected_host,selected_device,selected_bytes,runtime.stream)!=0||flyweight_gpu_download(weights_host,route_weights,weights_bytes,runtime.stream)!=0||flyweight_gpu_download(input_host,normalized,input_bytes,runtime.stream)!=0)
                throw std::runtime_error("native Qwen rows forward route transfer failed");
        }
        if(!bell_rows&&flyweight_gpu_event_record(span.route_event,runtime.stream)!=0)throw std::runtime_error("native Qwen rows forward route event failed");
        // Shared expert gate/up as two tiled GEMMs into the halves of the
        // `first` scratch (silu_mul expects gate at [0, n) and up at [n, 2n)
        // of one buffer), then the elementwise swiglu combine.
        const auto swiglu_elements=static_cast<std::uint64_t>(rows)*intermediate;
        if(!qwen_has_shared_expert(runtime)){
            // No shared branch: the routed experts accumulate from zero.
            if(flyweight_gpu_memset(shexp_out,0,input_bytes,runtime.stream)!=0)
                throw std::runtime_error("native Qwen rows MoE accumulator clear failed");
            return true;
        }
        // The device type, not the stored one: requant may have flipped an
        // all-NVFP4 draft block's shexp to Q8_0, and the packed-NVFP4 branch
        // must not run on converted bytes.
        const auto shexp_type=qwen_device_type(runtime,layer.static_tensors.at(moe_base+2));
        if(shexp_type==40){
            // NVFP4 shared expert. weight_scale_2 rides in f32 (it is far below
            // E4M3's smallest subnormal) and gate/up must be scaled before the
            // silu_mul below, because SiLU is non-linear.
            auto up_half=first+swiglu_elements*sizeof(float);
            auto nvfp4_rows=[&](std::size_t role,std::uint64_t input,std::uint64_t output,int input_size,int output_size,float scale){
                std::uint64_t matrix=runtime.device_tensors[layer.static_tensors.at(role)];
                const char* tensor_core_setting =
                    std::getenv("FLYWEIGHT_NVFP4_TENSOR_CORES");
                const bool tensor_cores =
                    (!tensor_core_setting || tensor_core_setting[0] != '0')
                    && rows >= 16;
                if (tensor_cores &&
                    flyweight_gpu_nvfp4_matmul_cublas(
                        matrix, input, output, runtime.stream, input_size,
                        output_size, rows, scale) == 0)
                    return;
                void*args[]={&matrix,&input,&output,&input_size,&output_size,&rows,&scale};
                launch("nvfp4_matmul_rows",output_size,rows,256,args);
            };
            nvfp4_rows(moe_base+2,normalized,first,hidden_size,intermediate,layer.shared_gate_scale);
            nvfp4_rows(moe_base+3,normalized,up_half,hidden_size,intermediate,layer.shared_up_scale);
            int count=static_cast<int>(swiglu_elements);
            void*silu_args[]={const_cast<std::uint64_t*>(&first),const_cast<std::uint64_t*>(&second),&count};
            launch("silu_mul",(static_cast<std::uint32_t>(count)+255)/256,1,256,silu_args);
            nvfp4_rows(moe_base+4,second,shexp_out,intermediate,hidden_size,layer.shared_down_scale);
        }else if(bell_rows&&(verify_fused&2)&&rows>1&&rows<=kQ8RowBatch&&shexp_type==8&&
                 hidden_size==2048&&intermediate%32==0&&qwen_q8_head_enabled()&&
                 qwen_device_type(runtime,layer.static_tensors.at(moe_base+3))==8&&
                 !flyweight_backend_is_cpu()&&
                 flyweight_gpu_kernel_available("q80_q8_swiglu_few_2")){
            // Gate, up and their product in one launch. The down projection's
            // Q8 input goes to the routed experts' buffer, free until their
            // own down projection, so that `normalized` stays quantized for
            // the routed experts behind this.
            int scale_stride=(hidden_size/32)*2;
            if(q8_cached_input!=normalized||q8_cached_width!=hidden_size){
                std::uint64_t input=normalized;int width=hidden_size;
                void*quant_args[]={&input,&small_q8,&small_q8_scales,&width,&scale_stride};
                launch("quantize_q8_blocks_rows",(hidden_size+255)/256,
                       static_cast<std::uint32_t>(rows),256,quant_args);
            }
            std::uint64_t gate=runtime.device_tensors[layer.static_tensors.at(moe_base+2)];
            std::uint64_t up=runtime.device_tensors[layer.static_tensors.at(moe_base+3)];
            std::uint64_t activated=second;int outputs=intermediate;
            void*swiglu_args[]={&gate,&up,&small_q8,&small_q8_scales,&activated,&outputs,&rows,
                &scale_stride};
            launch(rows<=2?"q80_q8_swiglu_few_2":rows<=4?"q80_q8_swiglu_few_4"
                                                        :"q80_q8_swiglu_few_8",
                   (static_cast<std::uint32_t>(intermediate)+1)/2,1,256,swiglu_args);
            const auto input_q8=std::exchange(small_q8,
                workspace_layout.expert_q8.address(rows_workspace));
            const auto input_scales=std::exchange(small_q8_scales,
                workspace_layout.expert_q8_scales.address(rows_workspace));
            q8_cached_input=0;q8_cached_width=0;
            dense(moe_base+4,second,shexp_out,intermediate,hidden_size);
            small_q8=input_q8;small_q8_scales=input_scales;
            q8_cached_input=normalized;q8_cached_width=hidden_size;
        }else{
            dense(moe_base+2,normalized,first,hidden_size,intermediate);
            dense(moe_base+3,normalized,first+swiglu_elements*sizeof(float),hidden_size,intermediate);
            int count=static_cast<int>(swiglu_elements);
            void*silu_args[]={const_cast<std::uint64_t*>(&first),const_cast<std::uint64_t*>(&second),&count};
            launch("silu_mul",(static_cast<std::uint32_t>(count)+255)/256,1,256,silu_args);
            dense(moe_base+4,second,shexp_out,intermediate,hidden_size);
        }
        // Qwen gates the shared expert on a learned projection; the
        // DeepSeek-shaped families leave theirs always on, so their block ends
        // at the down projection.
        if(qwen_shared_expert_gated(runtime)){
            auto shared_scale=tensor(moe_base+5);
            const auto sg_type=runtime.model->tensors[layer.static_tensors.at(moe_base+5)].type;
            void*scale_args[]={const_cast<std::uint64_t*>(&normalized),&shared_scale,const_cast<std::uint64_t*>(&shexp_out),&rows,const_cast<int*>(&hidden_size)};
            launch(sg_type==30?"qwen_shared_scale_rows_bf16":"qwen_shared_scale_rows",rows,1,256,scale_args);
        }
        return true;
    };
    // Phase two of a layer: the host's turn. Wait on the route event, prune
    // and record routes, build the GPU-resident expert tables (queueing their
    // uploads and kernels), then run the span's routed experts on the CPU.
    // The GPU meanwhile executes whatever work is already queued behind the
    // route downloads.
    // Nemotron H's half of the prefill expert stream (see the call in
    // cpu_phase). Returns true when GPU work was queued into `second` (the
    // GPU share of the routed sum, which the combine adds); false means no
    // route was claimed and the CPU sweep runs them all.
    //
    // Gates: a stream arena (prepare sizes one for Nemotron), int8 tensor
    // cores, a routed MMQ kernel for both roles at
    // their widths, a layer no wider than the scratch the prepare-time walk
    // sized, and room for at least one 32-slot block.
    // FLYWEIGHT_NEMOTRON_STREAM=0 keeps every route on the CPU.
    auto nemotron_stream_span=[&](RowsSpan&span,const QwenLayerPlan&layer,
                                  std::uint32_t layer_number)->bool{
        // Unset, FLYWEIGHT_Q8_ACTIVATIONS=0 (every int8-activation path off)
        // turns it off too, since the routed MMQ quantizes the expert inputs;
        // an explicit FLYWEIGHT_NEMOTRON_STREAM=1 wins over that.
        static const bool enabled=[]{
            const char*value=std::getenv("FLYWEIGHT_NEMOTRON_STREAM");
            if(value)return value[0]!='0';
            const char*q8=std::getenv("FLYWEIGHT_Q8_ACTIVATIONS");
            return !(q8&&q8[0]=='0');
        }();
        if(!enabled||stream_arena_bytes==0||stream_arena==0||!runtime.int8_tensor_cores||
           expert_phase!=flyweight::v2::ExpertExecutionPhase::prefill)return false;
        const int layer_experts=static_cast<int>(layer.expert_count);
        const int layer_top_k=static_cast<int>(layer.expert_used);
        const int layer_ff=static_cast<int>(layer.expert_ff);
        const int expert_in=static_cast<int>(layer.moe_latent?layer.moe_latent:hidden_size);
        if(layer_experts<=0||layer_experts>experts||layer_top_k>top_k||
           layer_ff>intermediate||expert_in>hidden_size||
           rows>static_cast<int>(stream_scratch_rows)||
           // A tile is at least one 32-slot block; the scratch rows are
           // the slot capacity of the up/down outputs.
           stream_scratch_rows<static_cast<std::uint64_t>(flyweight::v2::moe::kMmqBlockSize))
            return false;
        const auto up_type=runtime.model->tensors[layer.expert_tensors[0]].type;
        const auto down_type=runtime.model->tensors[layer.expert_tensors[1]].type;
        const std::string up_kernel=qwen_routed_mmq_kernel(up_type,expert_in);
        const std::string down_kernel=qwen_routed_mmq_kernel(down_type,layer_ff);
        if(up_kernel.empty()||down_kernel.empty()||
           up_kernel.find("mmq_routed")==std::string::npos)return false;
        auto routed_is_min=[](std::uint32_t type){
            return type==10||type==12||type==13;
        };
        const bool wide_ok=flyweight_gpu_kernel_available((up_kernel+"_w").c_str())&&
            flyweight_gpu_kernel_available((down_kernel+"_w").c_str())&&
            stream_scratch_rows>=128;
        const int stream_slice=static_cast<int>(layer_number&1u);
        const std::uint64_t slice_bytes=stream_slice_bytes;
        const std::uint64_t slice_base=stream_arena+
            static_cast<std::uint64_t>(stream_slice)*slice_bytes;
        const auto upload_ready=stream_slice
            ?runtime.stream_upload_event_pipeline:runtime.stream_upload_event;
        const auto consumed=stream_slice
            ?runtime.stream_consumed_event_pipeline:runtime.stream_consumed_event;
        auto&staged=staged_layers[stream_slice];
        const auto&up_tensor=runtime.model->tensors[layer.expert_tensors[0]];
        const auto&down_tensor=runtime.model->tensors[layer.expert_tensors[1]];
        const std::uint64_t up_bytes=up_tensor.size/static_cast<std::uint64_t>(layer_experts);
        const std::uint64_t down_bytes=down_tensor.size/static_cast<std::uint64_t>(layer_experts);
        const std::uint64_t stride=device_align(up_bytes+down_bytes);
        if(!slice_bytes||stride>slice_bytes)return false;
        // Scratch, from this span's stream_scratch slice. Every buffer is no
        // larger than its Qwen counterpart at the same cap, so the span the
        // prepare-time walk sized holds it; checked below all the same.
        const std::uint64_t cap=stream_scratch_rows;
        std::uint64_t cursor=span.stream_scratch;
        auto take=[&](std::uint64_t bytes){const auto at=cursor;cursor+=device_align(bytes);return at;};
        const auto in_q8=take(cap*hidden_size);
        const auto in_scales=take(cap*(hidden_size/32+1)*sizeof(float));
        const auto up_out=take(cap*intermediate*sizeof(float));
        const auto act_q8=take(cap*intermediate);
        const auto act_scales=take(cap*(intermediate/32+1)*sizeof(float));
        const auto down_out=take(cap*hidden_size*sizeof(float));
        const std::uint64_t routes_cap=cap*top_k;
        const std::uint64_t padded_cap=routes_cap+static_cast<std::uint64_t>(experts)*
            (flyweight::v2::moe::kMmqWideBlockSize-1);
        const std::uint64_t blocks_cap=padded_cap/flyweight::v2::moe::kMmqBlockSize+1;
        const auto up_ptrs=take(static_cast<std::uint64_t>(experts)*sizeof(std::uint64_t));
        const auto down_ptrs=take(static_cast<std::uint64_t>(experts)*sizeof(std::uint64_t));
        const auto block_experts_dev=take(blocks_cap*sizeof(std::int32_t));
        const auto sorted_dev=take(padded_cap*sizeof(std::int32_t));
        const auto slot_of_route_dev=take(routes_cap*sizeof(std::int32_t));
        const auto weights_dev=take(routes_cap*sizeof(float));
        if(cursor-span.stream_scratch>stream_scratch_span)return false;
        // Per-expert token counts over the live routes.
        const int routes=rows*layer_top_k;
        std::vector<int> tokens_of(static_cast<std::size_t>(layer_experts),0);
        for(int route=0;route<routes;++route){
            if(weights_host[route]==0.0f)continue;
            const int expert=selected_host[route];
            if(expert<0||expert>=layer_experts)return false;
            ++tokens_of[expert];
        }
        std::vector<StreamGroup> groups;
        std::vector<std::int32_t> group_of;
        if(staged.layer==static_cast<std::int64_t>(layer_number)){
            // The other half of this layer staged already: reuse its experts.
            groups=staged.groups;
            group_of=staged.group_of;
        }else{
            std::vector<int> order;
            for(int expert=0;expert<layer_experts;++expert)
                if(tokens_of[expert])order.push_back(expert);
            std::sort(order.begin(),order.end(),[&](int a,int b){
                return tokens_of[a]!=tokens_of[b]?tokens_of[a]>tokens_of[b]:a<b;});
            group_of.assign(static_cast<std::size_t>(layer_experts),-1);
            const int floor=std::max(1,static_cast<int>(runtime.prefill_stream_token_floor));
            std::uint64_t used=0;
            std::vector<int> picks;
            for(const int expert:order){
                if(tokens_of[expert]<floor||used+stride>slice_bytes)break;
                group_of[expert]=static_cast<std::int32_t>(groups.size());
                groups.push_back({expert,slice_base+used,0,0});
                picks.push_back(expert);
                used+=stride;
            }
            if(picks.empty())return false;
            if(flyweight_gpu_stream_wait_event(runtime.prefetch_stream,consumed)!=0)
                throw std::runtime_error("native Nemotron H expert stream fence failed");
            const auto*up_source=tensor_data(*runtime.model,up_tensor);
            const auto*down_source=tensor_data(*runtime.model,down_tensor);
            if(layer.expert_dma){
                for(std::size_t slot=0;slot<picks.size();++slot){
                    const auto at=slice_base+slot*stride;
                    if(flyweight_gpu_upload(at,up_source+static_cast<std::uint64_t>(picks[slot])*up_bytes,
                           up_bytes,runtime.prefetch_stream)!=0||
                       flyweight_gpu_upload(at+up_bytes,down_source+static_cast<std::uint64_t>(picks[slot])*down_bytes,
                           down_bytes,runtime.prefetch_stream)!=0)
                        throw std::runtime_error("native Nemotron H expert stream DMA failed");
                }
            }else{
                if(!stream_mirror)return false;
                auto&uploads=runtime.stream_mirror_uploads[stream_slice];
                const int mirror_slot=static_cast<int>(uploads%static_cast<std::uint64_t>(stream_mirror_slots));
                const auto mirror_event=runtime.stream_mirror_events[stream_slice][mirror_slot];
                auto*mirror=static_cast<unsigned char*>(stream_mirror)+
                    static_cast<std::uint64_t>(mirror_slot)*stream_arena_bytes+(slice_base-stream_arena);
                if(uploads>=static_cast<std::uint64_t>(stream_mirror_slots)&&
                   flyweight_gpu_event_sync(mirror_event)!=0)
                    throw std::runtime_error("native Nemotron H expert stream mirror sync failed");
                const auto count=static_cast<std::int64_t>(picks.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic,1) num_threads(qwen_cpu_thread_count(runtime))
#endif
                for(std::int64_t task=0;task<count*2;++task){
                    const auto slot=static_cast<std::uint64_t>(task/2);
                    const bool down=(task&1)!=0;
                    std::memcpy(mirror+slot*stride+(down?up_bytes:0),
                        (down?down_source:up_source)+
                            static_cast<std::uint64_t>(picks[slot])*(down?down_bytes:up_bytes),
                        down?down_bytes:up_bytes);
                }
                if(flyweight_gpu_upload(slice_base,mirror,used,runtime.prefetch_stream)!=0||
                   flyweight_gpu_event_record(mirror_event,runtime.prefetch_stream)!=0)
                    throw std::runtime_error("native Nemotron H expert stream upload failed");
                ++uploads;
            }
            if(flyweight_gpu_event_record(upload_ready,runtime.prefetch_stream)!=0)
                throw std::runtime_error("native Nemotron H expert stream fence failed");
            runtime.prefill_streamed_bytes+=static_cast<std::uint64_t>(picks.size())*(up_bytes+down_bytes);
            staged.layer=static_cast<std::int64_t>(layer_number);
            staged.groups=groups;
            staged.group_of=group_of;
        }
        if(flyweight_gpu_stream_wait_event(runtime.stream,upload_ready)!=0)
            throw std::runtime_error("native Nemotron H expert stream fence failed");
        // Claim the staged experts' routes: the GPU keeps their weights, the
        // host copy is zeroed so the CPU sweep skips them.
        std::vector<std::int32_t> route_group(static_cast<std::size_t>(routes),-1);
        std::vector<float> route_weights(static_cast<std::size_t>(routes),0.0f);
        bool any=false;
        for(int route=0;route<routes;++route){
            if(weights_host[route]==0.0f)continue;
            const int group=group_of[selected_host[route]];
            if(group<0)continue;
            route_group[route]=group;
            route_weights[route]=weights_host[route];
            weights_host[route]=0.0f;
            any=true;
        }
        if(!any){
            if(flyweight_gpu_event_record(consumed,runtime.stream)!=0)
                throw std::runtime_error("native Nemotron H expert stream fence failed");
            return false;
        }
        flyweight::v2::moe::AlignedRoutes aligned;
        flyweight::v2::moe::align_blocks_mixed(
            route_group.data(),route_weights.data(),routes,static_cast<int>(groups.size()),
            flyweight::v2::moe::kMmqBlockSize,flyweight::v2::moe::kMmqWideBlockSize,
            wide_ok?flyweight::v2::moe::kMmqWideMinRoutes:0,aligned);
        const int blocks=static_cast<int>(aligned.block_experts.size());
        std::vector<std::int32_t> slot_of_route(static_cast<std::size_t>(routes),-1);
        for(std::size_t slot=0;slot<aligned.sorted_routes.size();++slot)
            if(aligned.sorted_routes[slot]>=0)
                slot_of_route[static_cast<std::size_t>(aligned.sorted_routes[slot])]=
                    static_cast<std::int32_t>(slot);
        std::vector<std::uint64_t> up_table,down_table;
        for(const auto&group:groups){
            up_table.push_back(group.matrix);
            down_table.push_back(group.matrix+up_bytes);
        }
        if(flyweight_gpu_upload(up_ptrs,up_table.data(),up_table.size()*sizeof(std::uint64_t),runtime.stream)!=0||
           flyweight_gpu_upload(down_ptrs,down_table.data(),down_table.size()*sizeof(std::uint64_t),runtime.stream)!=0||
           flyweight_gpu_upload(block_experts_dev,aligned.block_experts.data(),
               aligned.block_experts.size()*sizeof(std::int32_t),runtime.stream)!=0||
           flyweight_gpu_upload(sorted_dev,aligned.sorted_routes.data(),
               aligned.sorted_routes.size()*sizeof(std::int32_t),runtime.stream)!=0||
           flyweight_gpu_upload(slot_of_route_dev,slot_of_route.data(),
               slot_of_route.size()*sizeof(std::int32_t),runtime.stream)!=0||
           flyweight_gpu_upload(weights_dev,route_weights.data(),
               route_weights.size()*sizeof(float),runtime.stream)!=0)
            throw std::runtime_error("native Nemotron H routed table upload failed");
        auto quantize=[&](std::uint64_t input,std::uint64_t q8,std::uint64_t scales,int width,int count){
            int scale_stride=(width/32)*2;
            void*args[]={&input,&q8,&scales,&width,&scale_stride};
            launch("quantize_q8_blocks_rows",(width+255)/256,static_cast<std::uint32_t>(count),256,args);
        };
        const std::uint64_t expert_input=layer.moe_latent?fourth:normalized;
        quantize(expert_input,in_q8,in_scales,expert_in,rows);
        if(flyweight_gpu_memset(second,0,static_cast<std::uint64_t>(rows)*expert_in*sizeof(float),
               runtime.stream)!=0)
            throw std::runtime_error("native Nemotron H routed output reset failed");
        int in_stride=(expert_in/32)*2,ff_stride=(layer_ff/32)*2;
        int token_major=layer_top_k,slot_major=0;
        for(int pass=0;pass<2;++pass){
            const bool wide=pass==0;
            const int pass_begin=wide?0:aligned.wide_blocks;
            const int pass_end=wide?aligned.wide_blocks:blocks;
            const int pass_slots=wide?0:aligned.wide_slots;
            const int block_size=wide?flyweight::v2::moe::kMmqWideBlockSize
                                     :flyweight::v2::moe::kMmqBlockSize;
            const std::string suffix=wide?"_w":"";
            const int tile_blocks=std::max(1,static_cast<int>(cap)/block_size);
            for(int begin=pass_begin;begin<pass_end;begin+=tile_blocks){
                const int count=std::min(tile_blocks,pass_end-begin);
                int slots=count*block_size;
                int slot_begin=pass_slots+(begin-pass_begin)*block_size;
                std::uint64_t tile_experts=block_experts_dev+
                    static_cast<std::uint64_t>(begin)*sizeof(std::int32_t);
                std::uint64_t tile_sorted=sorted_dev+
                    static_cast<std::uint64_t>(slot_begin)*sizeof(std::int32_t);
                int tile_count=count;
                auto routed=[&](const std::string&name,bool is_min,std::uint64_t table,
                                std::uint64_t input,std::uint64_t scales,std::uint64_t output,
                                int in_size,int out_size,int*token_map,int*scale_stride){
                    std::uint64_t no_scales=0;
                    void*args[]={&table,&tile_experts,&tile_sorted,&input,&scales,&output,
                                 &in_size,&out_size,token_map,scale_stride,&tile_count,&no_scales};
                    const bool min_shape=is_min&&!wide;
                    const std::uint32_t row_tile=min_shape?64u:128u;
                    launch((name+suffix).c_str(),
                           (static_cast<std::uint32_t>(out_size)+row_tile-1)/row_tile,
                           static_cast<std::uint32_t>(count),min_shape?512u:256u,args);
                };
                routed(up_kernel,routed_is_min(up_type),up_ptrs,in_q8,in_scales,up_out,
                       expert_in,layer_ff,&token_major,&in_stride);
                int elements=slots*layer_ff;
                std::uint64_t relu_in=up_out,relu_out=up_out;
                void*relu_args[]={&relu_in,&relu_out,&elements};
                launch("nemotron_relu2_mul",(static_cast<std::uint32_t>(elements)+255)/256,1,256,relu_args);
                quantize(up_out,act_q8,act_scales,layer_ff,slots);
                routed(down_kernel,routed_is_min(down_type),down_ptrs,act_q8,act_scales,down_out,
                       layer_ff,expert_in,&slot_major,&ff_stride);
                int width=expert_in,tile_rows=rows,k=layer_top_k;
                std::uint64_t fold_source=down_out,fold_map=slot_of_route_dev,
                    fold_weights=weights_dev,fold_target=second;
                void*fold_args[]={&fold_source,&fold_map,&fold_weights,&fold_target,
                                  &width,&tile_rows,&k,&slot_begin,&slots};
                launch("qwen_slot_accumulate_rows",(static_cast<std::uint32_t>(width)+255)/256,
                       static_cast<std::uint32_t>(rows),256,fold_args);
            }
        }
        if(flyweight_gpu_event_record(consumed,runtime.stream)!=0)
            throw std::runtime_error("native Nemotron H expert stream fence failed");
        // The table uploads above are asynchronous from pageable vectors; the
        // driver copies pageable memory before returning, so the vectors may
        // go out of scope here.
        return true;
    };
    auto cpu_phase=[&](RowsSpan&span,std::uint32_t layer_number){
        install_span(span);
        const QwenRouteEpoch route_epoch(runtime);
        auto&layer=runtime.layers[layer_number];
        const int layer_top_k=static_cast<int>(layer.expert_used?layer.expert_used:top_k);
        const int layer_experts=static_cast<int>(layer.expert_count?layer.expert_count:experts);
        // Nemotron H routed experts on the CPU: relu2 over the compact routes
        // and inputs queue_core sent down, once the routes below are pruned
        // and recorded for the cache seed like every other model's.
        const bool nemotron_cpu_layer=
            (expert_policy.is_cpu()||expert_policy.hybrid_prefill_cpu)&&
            runtime.nemotron&&!layer.attention&&!layer.mamba;
        const auto route_wait_started=std::chrono::steady_clock::now();
        if(flyweight_gpu_event_sync(span.route_event)!=0)throw std::runtime_error("native Qwen rows forward route synchronization failed");
        // Nemotron's MoE core records no router-end event to split against.
        if(profile_prefill&&!nemotron_cpu_layer){
            float core_ms=0.0f,router_ms=0.0f,transfer_ms=0.0f;
            if(flyweight_gpu_event_elapsed(runtime.prefill_layer_start_event,runtime.prefill_core_end_event,&core_ms)!=0||
               flyweight_gpu_event_elapsed(runtime.prefill_core_end_event,runtime.prefill_router_end_event,&router_ms)!=0||
               flyweight_gpu_event_elapsed(runtime.prefill_router_end_event,runtime.route_event,&transfer_ms)!=0)
                throw std::runtime_error("native Qwen prefill profiling measurement failed");
            ++runtime.prefill_gpu_split_layers;
            runtime.prefill_gpu_core_nanoseconds+=static_cast<std::uint64_t>(core_ms*1.0e6f);
            runtime.prefill_gpu_router_nanoseconds+=static_cast<std::uint64_t>(router_ms*1.0e6f);
            runtime.prefill_gpu_transfer_nanoseconds+=static_cast<std::uint64_t>(transfer_ms*1.0e6f);
        }
        const auto route_wait_elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-route_wait_started).count();
        if(verify_moe_profile)qwen_verify_moe_profile().route_sync+=route_wait_elapsed/1e6;
        runtime.route_wait_nanoseconds+=route_wait_elapsed;
        if(expert_policy.records_prefill_frequency())
            runtime.prefill_route_wait_nanoseconds+=route_wait_elapsed;
        static const bool trace_layers=std::getenv("FLYWEIGHT_PREFILL_TRACE")!=nullptr;
        if(trace_layers)std::fprintf(stderr,"[trace] layer %2u %s rows=%d sync=%.1fms\n",layer_number,layer.attention?"attn ":"delta",rows,route_wait_elapsed/1e6);
        span.pager_started=std::chrono::steady_clock::now();
        if(prune_experts){
            for(int token=0;token<rows;++token){
                const int keep=apply_expert_router_policy(
                    selected_host+static_cast<std::size_t>(token)*layer_top_k,
                    weights_host+static_cast<std::size_t>(token)*layer_top_k,
                    layer_top_k,static_cast<int>(runtime.options.expert_top_k),
                    runtime.options.expert_top_p);
                for(int rank=keep;rank<layer_top_k;++rank)weights_host[static_cast<std::size_t>(token)*layer_top_k+rank]=0.0f;
                runtime.route_expert_sum+=static_cast<std::uint64_t>(keep);
            }
        }else runtime.route_expert_sum+=static_cast<std::uint64_t>(rows)*layer_top_k;
        if(!expert_policy.routed_gpu_execution_allowed()&&
           expert_policy.records_prefill_frequency())
            for(int token=0;token<rows;++token)for(int rank=0;rank<layer_top_k;++rank){
                const int route=token*layer_top_k+rank;
                if(weights_host[route]!=0.0f)
                    record_expert_access(runtime,layer_number,
                        static_cast<std::uint32_t>(selected_host[route]));
            }
        if(nemotron_cpu_layer){
            // Prefill expert streaming for Nemotron H: the densest routed
            // experts of this span go to the card (up + down, two roles) and
            // run through the routed block-table MMQ -- up, relu², requantize,
            // down, weighted slot sum into `second` -- while the CPU sweeps
            // the routes left over. The claimed routes are zeroed on the host
            // so nemotron_cpu_moe_rows skips them; the combine adds the two.
            const bool streamed=nemotron_stream_span(span,layer,layer_number);
            const auto cpu_expert_started=std::chrono::steady_clock::now();
            nemotron_cpu_moe_rows(runtime,layer,rows,selected_host,weights_host,
                input_host,activated_host,down_host,output_host);
            runtime.prefill_expert_nanoseconds+=
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-cpu_expert_started).count();
            span.gpu_experts=streamed;
            span.cpu_ran=true;
            span.latent_layer=layer.moe_latent?&layer:nullptr;
            return;
        }
        const bool gpu_rows_allowed=
            expert_policy.routed_gpu_execution_allowed()&&
            !runtime.expert_slots.empty();
        // select_expert_cache_slot evaluates the policy at phase `decode`
        // internally, so the real phase has to be checked here: prefill rows
        // must keep training the history without touching residency.
        const bool rows_may_admit=expert_policy.misses_may_be_admitted();
        // Prefill expert streaming engages exactly where the two-half
        // pipeline does: configurations whose routed prefill experts run
        // wholly on the host. A budget of zero (the default, and every
        // config without the arena) leaves this path untouched.
        // The pinned mirror makes the uploads independent of whether the
        // model mapping is registered, so the gate no longer asks for DMA
        // paging (auto registration needs the whole file plus headroom in
        // RAM, which the large qwen4exp checkpoints never satisfy).
        const int stream_slice=static_cast<int>(layer_number&1u);
        const std::uint64_t stream_slice_base=stream_arena+
            static_cast<std::uint64_t>(stream_slice)*stream_slice_bytes;
        const auto stream_upload_ready_event=stream_slice
            ?runtime.stream_upload_event_pipeline:runtime.stream_upload_event;
        const auto stream_consumed_event=stream_slice
            ?runtime.stream_consumed_event_pipeline:runtime.stream_consumed_event;
        auto&staged_layer=staged_layers[stream_slice];
        const bool stream_experts=!runtime.nemotron&&stream_slice_bytes>0&&
            stream_mirror!=nullptr&&
            expert_phase==flyweight::v2::ExpertExecutionPhase::prefill&&
            (expert_policy.hybrid_prefill_cpu||
             !expert_policy.routed_gpu_execution_allowed());
        if(std::getenv("FLYWEIGHT_STREAM_TRACE")){
            static int shown=0;
            if(shown<3){++shown;
                std::fprintf(stderr,
                    "[stream-gate] stream_bytes=%llu mirror=%d phase_prefill=%d "
                    "hybrid_prefill_cpu=%d routed_gpu_allowed=%d => %d\n",
                    (unsigned long long)stream_slice_bytes,(int)(stream_mirror!=nullptr),
                    (int)(expert_phase==flyweight::v2::ExpertExecutionPhase::prefill),
                    (int)expert_policy.hybrid_prefill_cpu,
                    (int)expert_policy.routed_gpu_execution_allowed(),
                    (int)stream_experts);}
        }
        const bool gpu_table_path=!expert_policy.hybrid_prefill_cpu;
        span.gpu_experts=gpu_table_path;
        const auto span_entries=static_cast<std::size_t>(rows)*layer_top_k;
        if(gpu_table_path){
            std::fill(gpu_weights,gpu_weights+span_entries,0.0f);
            std::fill(gpu_gate_scales,gpu_gate_scales+span_entries,1.0f);
            std::fill(gpu_up_scales,gpu_up_scales+span_entries,1.0f);
            std::fill(gpu_counts,gpu_counts+rows,0);
        }
        verify_profile_mark(layer_number,0);
        const auto verify_loop_started=std::chrono::steady_clock::now();
        if(verify_moe_profile){
            std::vector<std::int32_t> seen;
            for(int route=0;route<rows*layer_top_k;++route)
                if(weights_host[route]!=0.0f)seen.push_back(selected_host[route]);
            std::sort(seen.begin(),seen.end());
            qwen_verify_moe_profile().distinct+=static_cast<std::uint64_t>(
                std::unique(seen.begin(),seen.end())-seen.begin());
        }
        // Opt-in route tail skip (qwen_route_tail_skip): the best rank any
        // row of this pass gives each expert; a miss whose best rank is still
        // at or past the threshold is dropped for every row.
        const int tail_skip=output_tokens?qwen_route_tail_skip():0;
        thread_local std::vector<std::uint8_t> best_rank;
        if(tail_skip>0){
            best_rank.assign(static_cast<std::size_t>(layer_experts),255);
            for(int token=0;token<rows;++token)for(int rank=0;rank<layer_top_k;++rank){
                const int route=token*layer_top_k+rank;
                const int expert=selected_host[route];
                if(weights_host[route]!=0.0f&&expert>=0&&expert<layer_experts)
                    best_rank[expert]=static_cast<std::uint8_t>(std::min<int>(best_rank[expert],rank));
            }
        }
        if(gpu_rows_allowed){
            for(int token=0;token<rows;++token)for(int rank=0;rank<layer_top_k;++rank){
                const int route=token*layer_top_k+rank;
                if(weights_host[route]==0.0f)continue;
                const int expert=selected_host[route];
                if(verify_moe_profile)++qwen_verify_moe_profile().routes;
                if(expert<0||expert>=layer_experts)
                    throw std::runtime_error("native Qwen rows forward selected an invalid expert");
                if(expert_policy.records_prefill_frequency())
                    record_expert_access(runtime,layer_number,expert);
                const auto cache_key=(static_cast<std::uint64_t>(layer_number)<<32)|static_cast<std::uint32_t>(expert);
                const auto resident=runtime.expert_residency.find(cache_key);
                std::size_t slot_index=kNoExpertSlot;
                if(resident!=runtime.expert_residency.end()&&
                   resident->second<runtime.verify_admit_inflight.size()&&
                   runtime.verify_admit_inflight[resident->second]){
                    // Admitted earlier in this pass; its upload has not landed.
                    continue;
                }
                if(resident!=runtime.expert_residency.end()){
                    slot_index=resident->second;
                    record_expert_cache_hit(runtime,runtime.expert_slots[slot_index]);
                    runtime.expert_slots[slot_index].route_epoch=runtime.expert_route_epoch;
                    if(verify_moe_profile)++qwen_verify_moe_profile().hits;
                }else{
                    ++runtime.expert_cache_misses;
                    if(verify_moe_profile)++qwen_verify_moe_profile().misses;
                    if(tail_skip>0&&expert<layer_experts&&best_rank[expert]>=tail_skip){
                        weights_host[route]=0.0f;   // dropped, not computed
                        continue;
                    }
                    // Under MTP this path *is* the decode path, so declining to
                    // admit here leaves the cache empty forever and runs every
                    // route on the CPU. Page in exactly as decode does. Only the
                    // DMA route is taken: the staged route would need
                    // rows*top_k expert bundles of host staging, and
                    // expert_staging_bytes is sized for top_k*2.
                    if(rows_may_admit&&(layer.expert_dma||runtime.nemotron))
                        slot_index=select_expert_cache_slot(
                            runtime,layer_number,expert,true);
                    else if(rows_may_admit&&output_tokens&&!runtime.nemotron&&
                            qwen_verify_stage_admission(runtime,layer,layer_number,
                                expert,layer_experts)){
                        // Admitted for the next pass; this one computes the
                        // route on the CPU like any other miss.
                        if(verify_moe_profile)++qwen_verify_moe_profile().admitted;
                        continue;
                    }
                    if(slot_index==kNoExpertSlot){
                        if(verify_moe_profile)++qwen_verify_moe_profile().refused;
                        continue;
                    }
                    if(verify_moe_profile)++qwen_verify_moe_profile().admitted;
                    auto&admitted=runtime.expert_slots[slot_index];
                    admitted.key=cache_key;
                    admitted.valid=true;
                    admitted.native_valid=false;
                    admitted.route_epoch=runtime.expert_route_epoch;
                    runtime.expert_residency[cache_key]=slot_index;
                    const auto admitted_base=
                        runtime.expert_cache+slot_index*runtime.expert_slot_bytes;
                    std::uint64_t admitted_offset=0;
                    const int roles=runtime.nemotron?2:3;
                    for(int role=0;role<roles;++role){
                        const auto&source=runtime.model->tensors[layer.expert_tensors[role]];
                        const auto bytes=source.size/layer_experts;
                        if(flyweight_gpu_upload(
                               admitted_base+admitted_offset,
                               tensor_data(*runtime.model,source)+
                                   static_cast<std::uint64_t>(expert)*bytes,
                               bytes,runtime.stream)!=0)
                            throw std::runtime_error(
                                "native rows forward expert upload failed");
                        admitted_offset+=bytes;
                    }
                }
                auto& slot=runtime.expert_slots[slot_index];
                slot.last_used=++runtime.expert_clock;
                const int compact=token*layer_top_k+gpu_counts[token]++;
                const auto device_base=runtime.expert_cache+slot_index*runtime.expert_slot_bytes;
                std::uint64_t role_offset=0;
                const int roles=runtime.nemotron?2:3;
                for(int role=0;role<roles;++role){
                    const auto bytes=runtime.model->tensors[layer.expert_tensors[role]].size/layer_experts;
                    const auto pointer=device_base+role_offset;
                    if(runtime.nemotron){
                        if(role==0)up_pointers[compact]=pointer;else down_pointers[compact]=pointer;
                    }else{
                        if(role==0)gate_pointers[compact]=pointer;else if(role==1)up_pointers[compact]=pointer;else down_pointers[compact]=pointer;
                    }
                    role_offset+=bytes;
                }
                gpu_weights[compact]=weights_host[route];
                if(!runtime.nemotron){
                    gpu_gate_scales[compact]=qwen_expert_role_scale(runtime,layer.expert_gate_scale,expert);
                    gpu_up_scales[compact]=qwen_expert_role_scale(runtime,layer.expert_up_scale,expert)
                        *qwen_expert_role_scale(runtime,layer.expert_down_scale,expert);
                }
                weights_host[route]=0.0f;
            }
        }
        // Prefill expert GEMM (plans/prefill-expert-gemm.md): stage the
        // densest routed experts of this half-layer into the span's arena
        // slice, pack each staged expert's tokens into a contiguous tile and
        // run the dense batch kernels over the staged weights -- decoded once
        // per token tile instead of once per routed token, which is what
        // killed the per-token grouped kernels for prefill-sized route
        // counts. Densest first because the upload is a fixed cost per
        // expert while the saving scales with its routed tokens; every pick
        // and every token list is a pure function of the routes, so a fixed
        // budget is deterministic. The scratch walk mirrors the prepare-time
        // sizing exactly.
        std::vector<StreamGroup> stream_groups;
        bool stream_follower_for_trace=false;
        // Hoisted out of the staging block for the routed MMQ below: which
        // group holds an expert, and what the route weights were before
        // staging zeroed the ones it claimed.
        std::vector<std::int32_t> group_of;
        std::vector<float> routed_route_weights;
        std::uint64_t stream_role_bytes[3]={0,0,0};
        const std::uint64_t stream_cap=stream_scratch_rows;
        std::uint64_t stream_cursor=span.stream_scratch;
        auto stream_take=[&](std::uint64_t bytes){
            const auto at=stream_cursor;
            stream_cursor+=device_align(bytes);
            return at;
        };
        const auto stream_idx_dev=stream_take(stream_cap*top_k*sizeof(std::int32_t));
        const auto stream_wts_dev=stream_take(stream_cap*top_k*sizeof(float));
        const auto stream_packed=stream_take(stream_cap*hidden_size*sizeof(float));
        const auto stream_packed_q8=stream_take(stream_cap*hidden_size);
        const auto stream_packed_scales=
            stream_take(stream_cap*(hidden_size/32+1)*sizeof(float));
        const auto stream_act=stream_take(stream_cap*2*intermediate*sizeof(float));
        const auto stream_silu=stream_take(stream_cap*intermediate*sizeof(float));
        const auto stream_act_q8=stream_take(stream_cap*intermediate);
        const auto stream_act_scales=
            stream_take(stream_cap*(intermediate/32+1)*sizeof(float));
        const auto stream_down=stream_take(stream_cap*hidden_size*sizeof(float));
        // Routed MMQ tables. Same order and same worst cases as the sizing in
        // prepare; the two walks must not drift.
        const std::uint64_t routed_routes=stream_cap*top_k;
        const std::uint64_t routed_padded=
            routed_routes+static_cast<std::uint64_t>(experts)*
                (flyweight::v2::moe::kMmqWideBlockSize-1);
        const std::uint64_t routed_blocks=
            routed_padded/flyweight::v2::moe::kMmqBlockSize+1;
        std::uint64_t routed_role_ptrs[3];
        for(int role=0;role<3;++role)
            routed_role_ptrs[role]=
                stream_take(static_cast<std::uint64_t>(experts)*sizeof(std::uint64_t));
        const auto routed_block_experts=
            stream_take(routed_blocks*sizeof(std::int32_t));
        const auto routed_sorted=stream_take(routed_padded*sizeof(std::int32_t));
        const auto routed_slot_of_route=
            stream_take(routed_routes*sizeof(std::int32_t));
        const auto routed_weights=stream_take(routed_routes*sizeof(float));
        // Per-group scales for the gate and the up launches, as the
        // per-expert path passes them: gate's alone (it lands before SiLU),
        // up's times down's (down is linear, so its factor folds onto up).
        std::uint64_t routed_role_scales[2];
        for(int role=0;role<2;++role)
            routed_role_scales[role]=
                stream_take(static_cast<std::uint64_t>(experts)*sizeof(float));
        if(stream_experts){
            // Every role needs a batched kernel: MMQ over Q8 activations
            // where the format has one, else the reconstruct-in-float tile
            // kernel. A format with neither keeps its experts on the CPU.
            auto stream_role_ok=[&](int role,int in_size){
                const auto type=
                    runtime.model->tensors[layer.expert_tensors[role]].type;
                // NVFP4's rows matmul is not in the format table because its
                // signature carries the expert's weight_scale_2; the branch in
                // expert_matmul below launches it directly.
                if(type==40)
                    return flyweight_gpu_kernel_available("nvfp4_matmul_rows")!=0;
                const auto*format=flyweight::v2::qwen_format(type);
                if(!format)return false;
                if(format->matmul_q8_mmq&&runtime.int8_tensor_cores&&
                   (in_size&255)==0)return true;
                return format->matmul_rows!=nullptr&&
                    format->matmul_rows_grid!=
                        flyweight::v2::RowsMatmulGrid::per_token;
            };
            if(stream_role_ok(0,hidden_size)&&stream_role_ok(1,hidden_size)&&
               stream_role_ok(2,intermediate)){
            std::uint64_t triple_bytes=0;
            for(int role=0;role<3;++role){
                stream_role_bytes[role]=
                    runtime.model->tensors[layer.expert_tensors[role]].size/experts;
                triple_bytes+=stream_role_bytes[role];
            }
            const auto stride=device_align(triple_bytes);
            std::vector<int> expert_tokens(experts,0);
            for(int token=0;token<rows;++token)for(int rank=0;rank<top_k;++rank){
                const int route=token*top_k+rank;
                if(weights_host[route]==0.0f)continue;
                const int expert=selected_host[route];
                if(expert<0||expert>=experts)
                    throw std::runtime_error("native Qwen rows forward selected an invalid expert");
                ++expert_tokens[expert];
            }
            // A token routes to an expert at most once, so no expert can hold
            // more tokens than the chunk has rows -- unless the router's
            // logits were NaN, in which case every comparison fails and it
            // picks expert 0 at every rank. The staged tiles below are sized
            // for `rows` tokens per expert; streaming such a group wrote past
            // them and took the CUDA context down with an illegal address,
            // which is a far worse failure than a request that errors out.
            for(int expert=0;expert<experts;++expert)
                if(expert_tokens[expert]>rows)
                    throw std::runtime_error(
                        "native Qwen rows forward routed one token to the same expert "
                        "more than once (non-finite router logits at position "+
                        std::to_string(runtime.position+static_cast<std::uint64_t>(span_begin))+")");
            const bool stream_follower=
                staged_layer.layer==static_cast<std::int64_t>(layer_number);
            stream_follower_for_trace=stream_follower;
            if(stream_follower){
                // The other half staged this layer: same experts, same
                // arena addresses; only the token lists are this span's.
                stream_groups=staged_layer.groups;
                for(auto&group:stream_groups)group.offset=group.count=0;
                group_of=staged_layer.group_of;
            }else{
            std::vector<int> order;order.reserve(experts);
            for(int expert=0;expert<experts;++expert)
                if(expert_tokens[expert])order.push_back(expert);
            std::sort(order.begin(),order.end(),[&](int left,int right){
                return expert_tokens[left]!=expert_tokens[right]
                    ?expert_tokens[left]>expert_tokens[right]:left<right;});
            group_of.assign(static_cast<std::size_t>(experts),-1);
            std::uint64_t cursor=0;
            // The uploads ride the prefetch stream: interleaving thousands of
            // small copies with kernels on the compute stream serializes both.
            // The slice was last read by this span's previous layer's GEMMs,
            // so overwriting waits for that consumption first.
            if(flyweight_gpu_stream_wait_event(
                   runtime.prefetch_stream,stream_consumed_event)!=0)
                throw std::runtime_error(
                    "native Qwen prefill expert stream fence failed");
            const double t_upload=moe_now();
            // All three roles NVFP4: the expert_matmul branch below carries
            // weight_scale_2 (gate on the gate GEMM, up*down folded onto the
            // up GEMM exactly like the table path), so scaled experts stream.
            const bool stream_scales_ok=
                runtime.model->tensors[layer.expert_tensors[0]].type==40&&
                runtime.model->tensors[layer.expert_tensors[1]].type==40&&
                runtime.model->tensors[layer.expert_tensors[2]].type==40;
            const int token_floor=static_cast<int>(runtime.prefill_stream_token_floor);
            std::vector<int> staged;staged.reserve(order.size());
            for(const int expert:order){
                // Densest-first: once token counts fall below the PCIe break-even
                // floor, remaining experts cost more to stage than they save.
                if(expert_tokens[expert]<token_floor)break;
                if(cursor+stride>stream_slice_bytes)break;
                // Other formats' GEMM kernels have no seam for a per-expert
                // scale, so their scaled experts stay on the CPU.
                if(!stream_scales_ok&&
                   (qwen_expert_role_scale(runtime,layer.expert_gate_scale,expert)!=1.0f||
                    qwen_expert_role_scale(runtime,layer.expert_up_scale,expert)!=1.0f||
                    qwen_expert_role_scale(runtime,layer.expert_down_scale,expert)!=1.0f))
                    continue;
                group_of[expert]=static_cast<std::int32_t>(stream_groups.size());
                stream_groups.push_back({expert,stream_slice_base+cursor,0,0});
                staged.push_back(expert);
                cursor+=stride;
                runtime.prefill_streamed_bytes+=triple_bytes;
            }
            // Registered experts (direct paging) need no pack: each staged
            // role DMAs straight from the pinned pages into the arena. The
            // pack read and wrote every staged byte on the CPU (four worker
            // threads beside the expert sweep) before the upload read it
            // again. Flash-Next IQ3_XXS, 6K-token prompts, Gen5 link: 662-678
            // tok/s packed, 707-712 direct. FLYWEIGHT_STREAM_DIRECT_DMA=0
            // keeps the pack for A/B.
            static const bool stream_direct_dma=[]{
                const char*setting=std::getenv("FLYWEIGHT_STREAM_DIRECT_DMA");
                return !setting||setting[0]!='0';
            }();
            if(cursor&&stream_direct_dma&&layer.expert_dma){
                const double t_dma=moe_now();
                std::uint64_t offset=0;
                for(int slot=0;slot<static_cast<int>(staged.size());++slot){
                    offset=0;
                    for(int role=0;role<3;++role){
                        const auto&tensor=runtime.model->tensors[layer.expert_tensors[role]];
                        const auto bytes=stream_role_bytes[role];
                        if(flyweight_gpu_upload(
                               stream_slice_base+static_cast<std::uint64_t>(slot)*stride+offset,
                               tensor_data(*runtime.model,tensor)+
                                   static_cast<std::uint64_t>(staged[slot])*bytes,
                               bytes,runtime.prefetch_stream)!=0)
                            throw std::runtime_error(
                                "native Qwen prefill expert stream DMA failed");
                        offset+=bytes;
                    }
                }
                if(flyweight_gpu_event_record(
                       stream_upload_ready_event,runtime.prefetch_stream)!=0||
                   flyweight_gpu_stream_wait_event(
                       runtime.stream,stream_upload_ready_event)!=0)
                    throw std::runtime_error(
                        "native Qwen prefill expert stream fence failed");
                if(moe_profile_enabled())
                    qwen_moe_profile().stream_upload+=moe_now()-t_dma;
            }else if(cursor){
                // Pack the staged triples into this span's slice of the
                // pinned mirror, then move the slice in one copy. The slice
                // was the source of this span's previous layer upload; the
                // host waits for that copy to drain before overwriting it
                // (the sweep in between makes the wait a formality).
                auto&mirror_uploads=runtime.stream_mirror_uploads[stream_slice];
                const int slot=static_cast<int>(
                    mirror_uploads%static_cast<std::uint64_t>(stream_mirror_slots));
                const auto mirror_event=
                    runtime.stream_mirror_events[stream_slice][slot];
                auto*mirror=static_cast<unsigned char*>(stream_mirror)+
                    static_cast<std::uint64_t>(slot)*stream_arena_bytes+
                    (stream_slice_base-stream_arena);
                if(mirror_uploads>=static_cast<std::uint64_t>(stream_mirror_slots)&&
                   flyweight_gpu_event_sync(mirror_event)!=0)
                    throw std::runtime_error(
                        "native Qwen prefill expert stream mirror sync failed");
                const unsigned char*role_source[3];
                std::uint64_t role_offset[3];
                std::uint64_t offset=0;
                for(int role=0;role<3;++role){
                    role_source[role]=tensor_data(*runtime.model,
                        runtime.model->tensors[layer.expert_tensors[role]]);
                    role_offset[role]=offset;
                    offset+=stream_role_bytes[role];
                }
                const auto staged_count=static_cast<std::int64_t>(staged.size());
                static const bool stream_copy_nt=(flyweight_cpu_features()&2u)!=0&&
                    !(std::getenv("FLYWEIGHT_STREAM_COPY_NT")&&
                      std::getenv("FLYWEIGHT_STREAM_COPY_NT")[0]=='0');
                const bool on_worker=stream_worker_enabled&&staged_count>0;
                const int pack_threads=on_worker?stream_worker_threads
                    :qwen_cpu_thread_count(runtime);
                // Everything the pack needs, by value: the worker outlives
                // this scope's locals only through these copies.
                auto stage_upload=[&runtime,staged=std::move(staged),staged_count,
                                   mirror,stride,cursor,stream_slice_base,
                                   mirror_event,stream_upload_ready_event,
                                   pack_threads,stream_slice,
                                   role_source_0=role_source[0],
                                   role_source_1=role_source[1],
                                   role_source_2=role_source[2],
                                   role_offset_0=role_offset[0],
                                   role_offset_1=role_offset[1],
                                   role_offset_2=role_offset[2],
                                   role_bytes_0=stream_role_bytes[0],
                                   role_bytes_1=stream_role_bytes[1],
                                   role_bytes_2=stream_role_bytes[2]](){
                const unsigned char*role_source[3]={role_source_0,role_source_1,role_source_2};
                const std::uint64_t role_offset[3]={role_offset_0,role_offset_1,role_offset_2};
                const std::uint64_t stream_role_bytes[3]={role_bytes_0,role_bytes_1,role_bytes_2};
                const double t_pack=moe_now();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic,1) num_threads(pack_threads)
#endif
                for(std::int64_t task=0;task<staged_count*3;++task){
                    const int slot=static_cast<int>(task/3);
                    const int role=static_cast<int>(task%3);
                    auto*destination=mirror+
                        static_cast<std::uint64_t>(slot)*stride+role_offset[role];
                    const auto*source=role_source[role]+
                        static_cast<std::uint64_t>(staged[slot])*stream_role_bytes[role];
                    const auto bytes=stream_role_bytes[role];
                    if(stream_copy_nt&&
                       (reinterpret_cast<std::uintptr_t>(destination)&63u)==0&&
                       (bytes&63u)==0)
                        qwen_stream_copy_avx512(destination,source,bytes);
                    else std::memcpy(destination,source,bytes);
                }
                if(flyweight_gpu_upload(stream_slice_base,mirror,cursor,
                       runtime.prefetch_stream)!=0||
                   flyweight_gpu_event_record(mirror_event,runtime.prefetch_stream)!=0||
                   flyweight_gpu_event_record(
                       stream_upload_ready_event,runtime.prefetch_stream)!=0)
                    throw std::runtime_error(
                        "native Qwen prefill expert stream upload failed");
                ++runtime.stream_mirror_uploads[stream_slice];
                if(moe_profile_enabled())
                    qwen_moe_profile().stream_upload+=moe_now()-t_pack;
                };
                if(on_worker){
                    stream_worker_error=nullptr;
                    stream_worker=std::thread([&stream_worker_error,
                                               stage=std::move(stage_upload)](){
                        try{stage();}
                        catch(...){stream_worker_error=std::current_exception();}
                    });
                }else{
                    stage_upload();
                    if(flyweight_gpu_stream_wait_event(
                           runtime.stream,stream_upload_ready_event)!=0)
                        throw std::runtime_error(
                            "native Qwen prefill expert stream fence failed");
                }
            }
            if(moe_profile_enabled())
                qwen_moe_profile().stream_upload+=moe_now()-t_upload;
            staged_layer.layer=static_cast<std::int64_t>(layer_number);
            staged_layer.groups=stream_groups;
            staged_layer.group_of=group_of;
            }
            // Token lists per group, tokens ascending. The streamed routes
            // leave weights_host so the CPU sweep skips them; their route
            // weights ride the scatter instead.
            for(int token=0;token<rows;++token)for(int rank=0;rank<top_k;++rank){
                const int route=token*top_k+rank;
                if(weights_host[route]==0.0f)continue;
                const int group=group_of[selected_host[route]];
                if(group>=0)++stream_groups[group].count;
            }
            int stream_total=0;
            for(auto&group:stream_groups){
                group.offset=stream_total;
                stream_total+=group.count;
                group.count=0;
            }
            std::vector<std::int32_t> stream_tokens(stream_total);
            std::vector<float> stream_route_weights(stream_total);
            // The loop below zeroes a claimed route's weight so the CPU sweep
            // skips it; the routed MMQ still needs the value, and the aligned
            // layout is built from a non-zero weight.
            routed_route_weights.assign(
                weights_host,weights_host+static_cast<std::size_t>(rows)*top_k);
            for(int token=0;token<rows;++token)for(int rank=0;rank<top_k;++rank){
                const int route=token*top_k+rank;
                if(weights_host[route]==0.0f)continue;
                const int index=group_of[selected_host[route]];
                if(index<0)continue;
                auto&group=stream_groups[index];
                stream_tokens[group.offset+group.count]=token;
                stream_route_weights[group.offset+group.count]=weights_host[route];
                ++group.count;
                weights_host[route]=0.0f;
            }
            if(stream_total&&
               (flyweight_gpu_upload(stream_idx_dev,stream_tokens.data(),
                    stream_total*sizeof(std::int32_t),runtime.stream)!=0||
                flyweight_gpu_upload(stream_wts_dev,stream_route_weights.data(),
                    stream_total*sizeof(float),runtime.stream)!=0))
                throw std::runtime_error(
                    "native Qwen prefill expert stream index upload failed");
            }
        }
        if(verify_moe_profile)qwen_verify_moe_profile().route_loop+=verify_ms_since(verify_loop_started);
        verify_profile_mark(layer_number,1);
        const auto verify_table_started=std::chrono::steady_clock::now();
        bool any_gpu=false;
        if(gpu_rows_allowed)
            for(int token=0;token<rows;++token)
                any_gpu=any_gpu||gpu_counts[token]>0;
        if(gpu_table_path){
            const int expert_in=static_cast<int>(
                layer.moe_latent?layer.moe_latent:hidden_size);
            const auto output_bytes=
                static_cast<std::uint64_t>(rows)*
                (runtime.nemotron?expert_in:hidden_size)*sizeof(float);
            const auto gpu_output=runtime.nemotron?second:fourth;
            if(flyweight_gpu_memset(gpu_output,0,output_bytes,runtime.stream)!=0)
                throw std::runtime_error("native rows forward GPU expert reset failed");
            const auto pointer_bytes=span_entries*sizeof(std::uint64_t);
            const auto scale_bytes=span_entries*sizeof(float);
            const auto table_row=static_cast<std::uint64_t>(span_begin)*layer_top_k;
            auto*gate_host=staging+host_layout.gate_table.offset+table_row*sizeof(std::uint64_t);
            auto*up_host=staging+host_layout.up_table.offset+table_row*sizeof(std::uint64_t);
            auto*down_pointer_host=staging+host_layout.down_table.offset+table_row*sizeof(std::uint64_t);
            auto*gpu_weight_host=staging+host_layout.weight_table.offset+table_row*sizeof(float);
            auto*gpu_gate_scale_host=staging+host_layout.gate_scale_table.offset+table_row*sizeof(float);
            auto*gpu_up_scale_host=staging+host_layout.up_scale_table.offset+table_row*sizeof(float);
            auto*gpu_count_host=staging+host_layout.counts.offset+static_cast<std::uint64_t>(span_begin)*sizeof(std::int32_t);
            std::memcpy(gate_host,gate_pointers,pointer_bytes);
            std::memcpy(up_host,up_pointers,pointer_bytes);
            std::memcpy(down_pointer_host,down_pointers,pointer_bytes);
            std::memcpy(gpu_weight_host,gpu_weights,scale_bytes);
            std::memcpy(gpu_gate_scale_host,gpu_gate_scales,scale_bytes);
            std::memcpy(gpu_up_scale_host,gpu_up_scales,scale_bytes);
            std::memcpy(gpu_count_host,gpu_counts,rows*sizeof(std::int32_t));
            if(flyweight_gpu_upload(gpu_gate_table,gate_host,pointer_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_up_table,up_host,pointer_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_down_table,down_pointer_host,pointer_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_weight_table,gpu_weight_host,scale_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_gate_scale_table,gpu_gate_scale_host,scale_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_up_scale_table,gpu_up_scale_host,scale_bytes,runtime.stream)!=0||
               flyweight_gpu_upload(gpu_count_table,gpu_count_host,rows*sizeof(std::int32_t),runtime.stream)!=0)
                throw std::runtime_error("native Qwen rows forward pointer upload failed");
            if(any_gpu){
                if(runtime.nemotron){
                    const auto up_type=runtime.model->tensors[layer.expert_tensors[0]].type;
                    const auto down_type=runtime.model->tensors[layer.expert_tensors[1]].type;
                    const std::uint64_t expert_input=layer.moe_latent?fourth:normalized;
                    const int layer_ff=static_cast<int>(layer.expert_ff?layer.expert_ff:intermediate);
                    void*relu_up_args[]={
                        const_cast<std::uint64_t*>(&gpu_up_table),
                        const_cast<std::uint64_t*>(&gpu_count_table),
                        const_cast<std::uint64_t*>(&expert_input),
                        const_cast<std::uint64_t*>(&gpu_activated),
                        const_cast<int*>(&expert_in),
                        const_cast<int*>(&layer_ff),
                        const_cast<int*>(&layer_top_k),
                        &rows};
                    launch(nemotron_grouped_relu2_name(up_type,true).c_str(),
                           layer_ff,rows*layer_top_k,256,relu_up_args);
                    void*down_args[]={
                        const_cast<std::uint64_t*>(&gpu_down_table),
                        const_cast<std::uint64_t*>(&gpu_activated),
                        const_cast<std::uint64_t*>(&second),
                        const_cast<std::uint64_t*>(&gpu_weight_table),
                        const_cast<std::uint64_t*>(&gpu_count_table),
                        const_cast<int*>(&layer_ff),
                        const_cast<int*>(&expert_in),
                        const_cast<int*>(&layer_top_k),
                        &rows};
                    launch(qwen_grouped_accumulate_rows_name(down_type).c_str(),
                           expert_in,rows,256,down_args);
                }else{
                    void*gate_up_args[]={const_cast<std::uint64_t*>(&gpu_gate_table),const_cast<std::uint64_t*>(&gpu_up_table),const_cast<std::uint64_t*>(&gpu_count_table),const_cast<std::uint64_t*>(&normalized),const_cast<std::uint64_t*>(&gpu_activated),const_cast<int*>(&hidden_size),const_cast<int*>(&intermediate),const_cast<int*>(&top_k),&rows,const_cast<std::uint64_t*>(&gpu_gate_scale_table),const_cast<std::uint64_t*>(&gpu_up_scale_table)};
                    const auto gate_type=runtime.model->tensors[layer.expert_tensors[0]].type;
                    const auto up_type=runtime.model->tensors[layer.expert_tensors[1]].type;
                    const auto down_type=runtime.model->tensors[layer.expert_tensors[2]].type;
                    // NVFP4 has a Q8 pair of its own, the one the decode step
                    // runs: it takes the role-scale tables (two more arguments
                    // here, which the K-quant kernels do not read).
                    const bool nvfp4_q8=qwen_nvfp4_q8_experts(
                        gate_type,up_type,down_type,hidden_size,intermediate);
                    if(const char*q8_swiglu=nvfp4_q8?"nvfp4_q8_grouped_swiglu"
                           :qwen_q8_grouped_swiglu_kernel(gate_type,up_type,hidden_size)){
                        // Every row's `normalized` in the rows Q8 scratch, kept as
                        // the memo so a later projection of it reuses the blocks.
                        int width=hidden_size,scale_stride=(hidden_size/32)*2;
                        if(q8_cached_input!=normalized||q8_cached_width!=hidden_size){
                            std::uint64_t input=normalized;
                            void*quant_args[]={&input,&small_q8,&small_q8_scales,&width,&scale_stride};
                            launch("quantize_q8_blocks_rows",(hidden_size+255)/256,
                                   static_cast<std::uint32_t>(rows),256,quant_args);
                            q8_cached_input=normalized;q8_cached_width=hidden_size;
                        }
                        int no_experts=0;
                        void*q8_args[]={const_cast<std::uint64_t*>(&gpu_gate_table),const_cast<std::uint64_t*>(&gpu_up_table),
                            &small_q8,&small_q8_scales,const_cast<std::uint64_t*>(&gpu_activated),
                            const_cast<int*>(&hidden_size),const_cast<int*>(&intermediate),
                            &no_experts,const_cast<std::uint64_t*>(&gpu_count_table),
                            const_cast<int*>(&top_k),&rows,&scale_stride,
                            const_cast<std::uint64_t*>(&gpu_gate_scale_table),
                            const_cast<std::uint64_t*>(&gpu_up_scale_table)};
                        launch(q8_swiglu,intermediate,rows*top_k,qwen_q8_grouped_block(hidden_size),q8_args);
                    }else
                    launch(qwen_grouped_swiglu_name(gate_type,false,true).c_str(),intermediate,rows*top_k,256,gate_up_args);
                    void*down_args[]={const_cast<std::uint64_t*>(&gpu_down_table),const_cast<std::uint64_t*>(&gpu_activated),const_cast<std::uint64_t*>(&fourth),const_cast<std::uint64_t*>(&gpu_weight_table),const_cast<std::uint64_t*>(&gpu_count_table),const_cast<int*>(&intermediate),const_cast<int*>(&hidden_size),const_cast<int*>(&top_k),&rows};
                    if(const char*q8_down=nvfp4_q8?"nvfp4_q8_grouped_down_tile"
                           :qwen_q8_grouped_down_kernel(down_type,intermediate)){
                        std::uint64_t q8=workspace_layout.expert_q8.address(rows_workspace);
                        std::uint64_t q8_scales=workspace_layout.expert_q8_scales.address(rows_workspace);
                        std::uint64_t input=gpu_activated;
                        int width=intermediate,scale_stride=(intermediate/32)*2,entries=rows*top_k,no_experts=0;
                        void*quant_args[]={&input,&q8,&q8_scales,&width,&scale_stride};
                        launch("quantize_q8_blocks_rows",(intermediate+255)/256,
                               static_cast<std::uint32_t>(entries),256,quant_args);
                        void*q8_down_args[]={const_cast<std::uint64_t*>(&gpu_down_table),&q8,&q8_scales,
                            const_cast<std::uint64_t*>(&fourth),const_cast<std::uint64_t*>(&gpu_weight_table),
                            const_cast<std::uint64_t*>(&gpu_count_table),const_cast<int*>(&intermediate),
                            const_cast<int*>(&hidden_size),const_cast<int*>(&top_k),&no_experts,&scale_stride};
                        launch(q8_down,nvfp4_q8?hidden_size/kNvfp4DownTileRows:hidden_size,rows,
                               nvfp4_q8?qwen_nvfp4_down_block(intermediate,top_k)
                                       :qwen_q8_grouped_block(intermediate),q8_down_args);
                    }else
                    launch(qwen_grouped_accumulate_rows_name(down_type).c_str(),hidden_size,rows,256,down_args);
                }
            }
        }
        // The CPU sweep runs before the GEMM enqueue so the leader's pack
        // worker overlaps it; the GPU meanwhile has the other half's core
        // work queued, so the later enqueue costs it nothing.
        verify_profile_mark(layer_number,2);
        bool any_cpu=false;
        for(int route=0;route<rows*layer_top_k;++route)
            if(weights_host[route]!=0.0f){any_cpu=true;break;}
        if(verify_moe_profile){
            auto&vp=qwen_verify_moe_profile();
            vp.table_launch+=verify_ms_since(verify_table_started);
            for(int route=0;route<rows*layer_top_k;++route)
                if(weights_host[route]!=0.0f)++vp.cpu_routes;
        }
        if(any_cpu&&!span.input_on_host){
            // The one-chunk tier found routes its stream did not take.
            if(flyweight_gpu_download(input_host,normalized,
                   static_cast<std::uint64_t>(rows)*hidden_size*sizeof(float),
                   runtime.stream)!=0||
               flyweight_gpu_stream_sync(runtime.stream)!=0)
                throw std::runtime_error("native Qwen rows forward input transfer failed");
            span.input_on_host=true;
        }
        if(any_cpu){
            const auto cpu_expert_started=std::chrono::steady_clock::now();
            if(runtime.nemotron){
                nemotron_cpu_moe_rows(runtime,layer,rows,selected_host,weights_host,input_host,activated_host,down_host,output_host);
            }else{
                // The batched sweep takes 4096 rows; a wide half that still
                // has CPU routes goes through it in pieces (rows are
                // independent, the scratch is reused).
                constexpr int kSweepRows=4096;
                for(int begin=0;begin<rows;begin+=kSweepRows)
                    qwen_cpu_moe_rows(runtime,layer,
                        selected_host+static_cast<std::size_t>(begin)*top_k,
                        weights_host+static_cast<std::size_t>(begin)*top_k,
                        std::min(kSweepRows,rows-begin),top_k,
                        input_host+static_cast<std::size_t>(begin)*hidden_size,
                        activated_host,down_host,
                        output_host+static_cast<std::size_t>(begin)*hidden_size);
            }
            if(verify_moe_profile)qwen_verify_moe_profile().cpu_sweep+=verify_ms_since(cpu_expert_started);
            if(expert_policy.records_prefill_frequency())
                runtime.prefill_expert_nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-cpu_expert_started).count();
        }else if(!runtime.nemotron&&!gpu_table_path&&stream_groups.empty()){
            // With no GPU expert work either, queue_combine still uploads
            // output_host as the whole routed sum; skipped, it holds the
            // previous span's, which would land in the residual a second
            // time. When the GPU ran every routed expert the upload is
            // dropped instead (queue_combine), and so is this clear: for a
            // 7K-row half that is 60 MB zeroed and 60 MB sent per layer.
            std::memset(output_host,0,static_cast<std::size_t>(rows)*hidden_size*sizeof(float));
        }
        span.cpu_ran=any_cpu;
        if(runtime.nemotron){
            span.gpu_experts=any_gpu;
            span.latent_layer=&layer;
        }
        if(stream_worker.joinable()){
            stream_worker.join();
            if(stream_worker_error)std::rethrow_exception(stream_worker_error);
            // The worker recorded upload_ready on the prefetch stream; the
            // compute stream's wait has to be queued after that record.
            if(flyweight_gpu_stream_wait_event(
                   runtime.stream,stream_upload_ready_event)!=0)
                throw std::runtime_error(
                    "native Qwen prefill expert stream fence failed");
        }
        join_ahead(layer_number);
        stage_ahead(layer_number+1);
        // FLYWEIGHT_STREAM_TRACE=3: verify the staged slice against the mmap
        // after the upload lands (leader spans only; slow, diagnostic).
        static const bool verify_trace=std::getenv("FLYWEIGHT_STREAM_TRACE")&&
            std::getenv("FLYWEIGHT_STREAM_TRACE")[0]=='3';
        if(verify_trace&&!stream_groups.empty()&&
           staged_layer.layer==static_cast<std::int64_t>(layer_number)&&
           !stream_follower_for_trace){
            flyweight_gpu_stream_sync(runtime.prefetch_stream);
            std::uint64_t triple=0;
            for(int role=0;role<3;++role)triple+=stream_role_bytes[role];
            std::vector<unsigned char> host(triple);
            std::size_t bad_experts=0,bad_bytes=0;
            for(const auto&group:stream_groups){
                flyweight_gpu_download(host.data(),group.matrix,triple,runtime.stream);
                flyweight_gpu_stream_sync(runtime.stream);
                std::uint64_t offset=0;bool bad=false;
                for(int role=0;role<3;++role){
                    const auto*source=tensor_data(*runtime.model,
                        runtime.model->tensors[layer.expert_tensors[role]])+
                        static_cast<std::uint64_t>(group.expert)*stream_role_bytes[role];
                    for(std::uint64_t i=0;i<stream_role_bytes[role];++i)
                        if(host[offset+i]!=source[i]){++bad_bytes;bad=true;}
                    offset+=stream_role_bytes[role];
                }
                if(bad)++bad_experts;
            }
            std::fprintf(stderr,"[verify] layer %u span %d staged %zu bad_experts %zu bad_bytes %zu\n",
                layer_number,span_begin,stream_groups.size(),bad_experts,bad_bytes);
        }
        // Expert-GEMM execution: pack, project, activate, project, fold back.
        if(!stream_groups.empty()){
            if(!gpu_table_path){
                const auto output_bytes=
                    static_cast<std::uint64_t>(rows)*hidden_size*sizeof(float);
                if(flyweight_gpu_memset(fourth,0,output_bytes,runtime.stream)!=0)
                    throw std::runtime_error("native Qwen rows forward GPU expert reset failed");
            }
            const auto gate_type=runtime.model->tensors[layer.expert_tensors[0]].type;
            const auto up_type=runtime.model->tensors[layer.expert_tensors[1]].type;
            const auto down_type=runtime.model->tensors[layer.expert_tensors[2]].type;
            auto stream_needs_q8=[&](std::uint32_t type,int in_size){
                const auto*format=flyweight::v2::qwen_format(type);
                return format->matmul_q8_mmq&&runtime.int8_tensor_cores&&
                    (in_size&255)==0;
            };
            auto expert_matmul=[&](std::uint32_t type,std::uint64_t matrix,
                                   std::uint64_t f32_input,std::uint64_t q8_input,
                                   std::uint64_t q8_scales,std::uint64_t output,
                                   int in_size,int out_size,int count,
                                   float scale){
                if(type==40){
                    // Blackwell FP4 tensor cores for the per-expert GEMMs: the
                    // driver repacks the streamed GGUF matrix and quantizes
                    // the gathered f32 rows into cuBLASLt's NVFP4 layout.
                    // The threshold and default (on where the hardware has
                    // block-scaled MMA) live in qwen_nvfp4_prefill_tc_rows;
                    // FLYWEIGHT_NVFP4_PREFILL_TC overrides, 0 disables. The
                    // expert's weight_scale_2 rides alpha. Declines fall
                    // through to the rows kernel.
                    const int tc_min_rows=qwen_nvfp4_prefill_tc_rows(runtime);
                    if(tc_min_rows>0&&count>=tc_min_rows){
                        static const bool tc_trace=
                            std::getenv("FLYWEIGHT_NVFP4_TENSOR_CORE_TRACE")!=nullptr;
                        const int tc_status=flyweight_gpu_nvfp4_matmul_cublas(
                            matrix,f32_input,output,runtime.stream,
                            in_size,out_size,count,scale);
                        if(tc_trace)
                            std::fprintf(stderr,"[nvfp4-prefill-tc] %dx%d rows=%d status=%d\n",
                                         in_size,out_size,count,tc_status);
                        if(tc_status==0)return;
                    }
                    // Not in the format table: the trailing weight_scale_2
                    // argument and the one-token-per-block-row grid do not
                    // fit the generic launch below.
                    void*args[]={&matrix,&f32_input,&output,&in_size,&out_size,
                        &count,&scale};
                    launch("nvfp4_matmul_rows",out_size,
                           static_cast<std::uint32_t>(count),256,args);
                    return;
                }
                const auto*format=flyweight::v2::qwen_format(type);
                if(stream_needs_q8(type,in_size)){
                    const auto mmq_shape=qwen_mmq_shape();
                    const int mmq_rows=format->mmq_min?kQ8MmqMinRows:mmq_shape.rows();
                    const int mmq_threads=format->mmq_min?kQ8MmqMinThreads:mmq_shape.threads();
                    const int mmq_tokens=format->mmq_min?kQ8MmqMinTokens:mmq_shape.tokens();
                    int scale_stride=(in_size/32)*2;
                    for(int start=0;start<count;start+=mmq_tokens){
                        int batch=std::min(mmq_tokens,count-start);
                        auto batch_q8=q8_input+static_cast<std::uint64_t>(start)*in_size;
                        auto batch_scales=q8_scales+
                            static_cast<std::uint64_t>(start)*(in_size/32)*sizeof(float);
                        auto batch_output=output+
                            static_cast<std::uint64_t>(start)*out_size*sizeof(float);
                        void*args[]={&matrix,&batch_q8,&batch_scales,&batch_output,
                            &in_size,&out_size,&batch,&scale_stride};
                        static const bool mmq_trace=std::getenv("FLYWEIGHT_MMQ_TRACE")!=nullptr;
                        if(mmq_trace)std::fprintf(stderr,"[mmq] expert %s %dx%d count=%d start=%d batch=%d pos=%llu\n",
                            format->matmul_q8_mmq,in_size,out_size,count,start,batch,
                            (unsigned long long)(runtime.position+span_begin));
                        launch(format->matmul_q8_mmq,
                               (out_size+mmq_rows-1)/mmq_rows,1,mmq_threads,args,
                               (format->mmq_dynamic_shared&&!format->mmq_min)
                                   ?qwen_mmq_dynamic_shared(mmq_shape):0u);
                    }
                    return;
                }
                void*args[]={&matrix,&f32_input,&output,&in_size,&out_size,&count};
                if(format->matmul_rows_grid==flyweight::v2::RowsMatmulGrid::tiled32){
                    launch(format->matmul_rows,(out_size+31)/32,
                           (static_cast<std::uint32_t>(count)+31)/32,256,args);
                    return;
                }
                launch(format->matmul_rows,out_size,(count+3)/4,256,args);
            };
            auto stream_quantize=[&](std::uint64_t input,std::uint64_t q8,
                                     std::uint64_t scales,int width,int count){
                int scale_stride=(width/32)*2;
                void*args[]={&input,&q8,&scales,&width,&scale_stride};
                launch("quantize_q8_blocks_rows",(width+255)/256,
                       static_cast<std::uint32_t>(count),256,args);
            };
            const bool gate_up_q8=stream_needs_q8(gate_type,hidden_size)||
                stream_needs_q8(up_type,hidden_size);
            const bool down_q8=stream_needs_q8(down_type,intermediate);
            // The routed MMQ: one aligned layout per layer, then a handful of
            // launches per tile, instead of ~8 launches per staged expert. The
            // kernels measure 12.6x (gate/up) and 25x (down) over the octet
            // block-major pair, and 14.6x over the CPU expert phase -- see
            // plans/decode-device-dispatch.md. Opt-in for now: this is the
            // first path to run them end to end, and the project does not turn
            // on a numerics-affecting route silently.
            // The option is the supported switch; the env var stays as an
            // override so the path can be A/B'd against itself without
            // rebuilding a runtime.
            // 1 = on, 2 = auto: both mean "where the kernels exist", which
            // the per-role check below decides; 0 keeps the per-expert GEMM.
            static const char*routed_env=std::getenv("FLYWEIGHT_ROUTED_MOE");
            const bool routed_setting=routed_env
                ? routed_env[0]=='1'
                : runtime.options.routed_moe!=0;
            // A format reaches the routed kernel when it has one and the width
            // divides its blocking: 256 for the super-block formats, 32 for
            // IQ4_NL's flat blocks, 64 for Q2_0 -- both of those let the
            // 640-wide down projection in at all.
            auto routed_kernel=[&](std::uint32_t type,int in_size){
                return qwen_routed_mmq_kernel(type,in_size);
            };
            // Q2_K, Q4_K and Q5_K carry a per-group minimum, so they come from
            // the _MIN routed macro: 64 rows over 16 warps rather than 128 over
            // 8. Launching one with the other's geometry reads past the staged
            // tile, so the shape travels with the type.
            auto routed_is_min=[](std::uint32_t type){
                return type==10||type==12||type==13;
            };
            const auto routed_gate=routed_kernel(gate_type,hidden_size);
            const auto routed_up=routed_kernel(up_type,hidden_size);
            const auto routed_down=routed_kernel(down_type,intermediate);
            const bool routed_moe=!runtime.nemotron&&routed_setting&&runtime.int8_tensor_cores&&
                !routed_gate.empty()&&!routed_up.empty()&&!routed_down.empty()&&
                !routed_route_weights.empty();
            // Experts with enough routes take the 128-token tile, which decodes
            // their weights a quarter as often. Every role needs its "_w"
            // kernel, and a wide block must fit the per-tile scratch.
            // FLYWEIGHT_ROUTED_WIDE=0 keeps every expert on the 32-token tile.
            static const char*wide_env=std::getenv("FLYWEIGHT_ROUTED_WIDE");
            auto routed_has_wide=[&](const std::string&kernel){
                return flyweight_gpu_kernel_available((kernel+"_w").c_str())!=0;
            };
            const bool routed_wide=routed_moe&&!(wide_env&&wide_env[0]=='0')&&
                routed_has_wide(routed_gate)&&routed_has_wide(routed_up)&&
                routed_has_wide(routed_down)&&
                stream_cap>=static_cast<std::uint64_t>(
                    flyweight::v2::moe::kMmqWideBlockSize);
            if(routed_moe){
                flyweight::v2::moe::AlignedRoutes aligned;
                {
                    // Routes the staging claimed, keyed by group rather than by
                    // expert, so the kernel's block table indexes the compact
                    // pointer tables directly.
                    std::vector<std::int32_t> route_group(
                        static_cast<std::size_t>(rows)*top_k,-1);
                    for(int route=0;route<rows*top_k;++route)
                        if(routed_route_weights[route]!=0.0f)
                            route_group[route]=group_of[selected_host[route]];
                    flyweight::v2::moe::align_blocks_mixed(
                        route_group.data(),routed_route_weights.data(),
                        rows*top_k,static_cast<int>(stream_groups.size()),
                        flyweight::v2::moe::kMmqBlockSize,
                        flyweight::v2::moe::kMmqWideBlockSize,
                        routed_wide?flyweight::v2::moe::kMmqWideMinRoutes:0,
                        aligned);
                }
                const int blocks=static_cast<int>(aligned.block_experts.size());
                if(blocks){
                    std::vector<std::int32_t> slot_of_route(
                        static_cast<std::size_t>(rows)*top_k,-1);
                    for(std::size_t slot=0;slot<aligned.sorted_routes.size();++slot){
                        const auto route=aligned.sorted_routes[slot];
                        if(route>=0)
                            slot_of_route[static_cast<std::size_t>(route)]=
                                static_cast<std::int32_t>(slot);
                    }
                    const std::uint64_t role_offset[3]={
                        0,stream_role_bytes[0],
                        stream_role_bytes[0]+stream_role_bytes[1]};
                    std::vector<std::uint64_t> role_table[3];
                    for(const auto&group:stream_groups)
                        for(int role=0;role<3;++role)
                            role_table[role].push_back(
                                group.matrix+role_offset[role]);
                    for(int role=0;role<3;++role)
                        if(flyweight_gpu_upload(routed_role_ptrs[role],
                               role_table[role].data(),
                               role_table[role].size()*sizeof(std::uint64_t),
                               runtime.stream)!=0)
                            throw std::runtime_error(
                                "native Qwen routed MoE pointer upload failed");
                    // Staging only admits a scaled expert where the kernels
                    // honour the scale (NVFP4), so for every other format
                    // these are all 1.
                    std::vector<float> scale_table[2];
                    for(const auto&group:stream_groups){
                        scale_table[0].push_back(qwen_expert_role_scale(
                            runtime,layer.expert_gate_scale,group.expert));
                        scale_table[1].push_back(
                            qwen_expert_role_scale(runtime,layer.expert_up_scale,group.expert)*
                            qwen_expert_role_scale(runtime,layer.expert_down_scale,group.expert));
                    }
                    for(int role=0;role<2;++role)
                        if(flyweight_gpu_upload(routed_role_scales[role],
                               scale_table[role].data(),
                               scale_table[role].size()*sizeof(float),
                               runtime.stream)!=0)
                            throw std::runtime_error(
                                "native Qwen routed MoE scale upload failed");
                    if(flyweight_gpu_upload(routed_block_experts,
                           aligned.block_experts.data(),
                           aligned.block_experts.size()*sizeof(std::int32_t),
                           runtime.stream)!=0||
                       flyweight_gpu_upload(routed_sorted,
                           aligned.sorted_routes.data(),
                           aligned.sorted_routes.size()*sizeof(std::int32_t),
                           runtime.stream)!=0||
                       flyweight_gpu_upload(routed_slot_of_route,
                           slot_of_route.data(),
                           slot_of_route.size()*sizeof(std::int32_t),
                           runtime.stream)!=0||
                       flyweight_gpu_upload(routed_weights,
                           routed_route_weights.data(),
                           routed_route_weights.size()*sizeof(float),
                           runtime.stream)!=0)
                        throw std::runtime_error(
                            "native Qwen routed MoE table upload failed");
                    // Once per layer, not once per expert: every routed token
                    // reads the same activation row, and the per-expert gather
                    // the streaming path needs disappears with it.
                    // W4A4 (qwen_nvfp4_fp4_routed): the token rows and each
                    // tile's SwiGLU rows as NVFP4 planes in the q8 buffers --
                    // codes, then their block scales from cap * width / 2 on --
                    // with the per-row scale in the scale buffers.
                    const bool routed_fp4=qwen_nvfp4_fp4_routed(
                        gate_type,up_type,down_type,hidden_size,intermediate,rows);
                    auto fp4_quantize=[&](std::uint64_t input,std::uint64_t codes,
                                          std::uint64_t globals,int width,int count){
                        std::uint64_t scales=codes+stream_cap*static_cast<std::uint64_t>(width)/2;
                        void*args[]={&input,&codes,&scales,&globals,&count,&width};
                        launch("nvfp4_quantize_rows",
                               (static_cast<std::uint32_t>(count)+7)/8,1,256,args);
                    };
                    if(routed_fp4)
                        fp4_quantize(normalized,stream_packed_q8,stream_packed_scales,
                                     hidden_size,rows);
                    else
                        stream_quantize(normalized,stream_packed_q8,
                                        stream_packed_scales,hidden_size,rows);
                    int gate_scale_stride=(hidden_size/32)*2;
                    int down_scale_stride=(intermediate/32)*2;
                    // Mutable copies: the launch shim takes void* to each
                    // argument, so a const int cannot be handed over.
                    int slot_major=0,routed_top_k=top_k;
                    const double t_routed=moe_now();
                    // Wide blocks first, then the 32-token ones; both walk the
                    // same tables, the second pass offset by the first's slots.
                    for(int pass=0;pass<2;++pass){
                    const bool wide=pass==0;
                    const int pass_begin=wide?0:aligned.wide_blocks;
                    const int pass_end=wide?aligned.wide_blocks:blocks;
                    const int pass_slots=wide?0:aligned.wide_slots;
                    const int block_size=wide
                        ?flyweight::v2::moe::kMmqWideBlockSize
                        :flyweight::v2::moe::kMmqBlockSize;
                    const std::string suffix=wide?"_w":"";
                    // Tiles are sized so every per-slot buffer below is the
                    // scratch the streaming path already owns.
                    const int tile_blocks=
                        std::max(1,static_cast<int>(stream_cap)/block_size);
                    for(int begin=pass_begin;begin<pass_end;begin+=tile_blocks){
                        const int count=std::min(tile_blocks,pass_end-begin);
                        int slots=count*block_size;
                        const int slot_begin=
                            pass_slots+(begin-pass_begin)*block_size;
                        const auto tile_experts=routed_block_experts+
                            static_cast<std::uint64_t>(begin)*sizeof(std::int32_t);
                        const auto tile_sorted=routed_sorted+
                            static_cast<std::uint64_t>(slot_begin)*sizeof(std::int32_t);
                        const auto up_half=stream_act+
                            static_cast<std::uint64_t>(slots)*intermediate*sizeof(float);
                        int tile_count=count;
                        auto routed_launch=[&](const std::string&name,bool is_min,
                                               std::uint64_t table,
                                               std::uint64_t input,
                                               std::uint64_t scales,
                                               std::uint64_t output,
                                               int in_size,int out_size,
                                               int*token_map,int*scale_stride,
                                               std::uint64_t expert_scales){
                            void*args[]={&table,
                                const_cast<std::uint64_t*>(&tile_experts),
                                const_cast<std::uint64_t*>(&tile_sorted),
                                const_cast<std::uint64_t*>(&input),
                                const_cast<std::uint64_t*>(&scales),
                                const_cast<std::uint64_t*>(&output),
                                &in_size,&out_size,token_map,scale_stride,
                                &tile_count,&expert_scales};
                            // Only the 32-token asymmetric kernel has its own
                            // shape (64 rows, 16 warps); its "_w" kernel is the
                            // plain 128-row, 8-warp tile.
                            const bool min_shape=is_min&&!wide;
                            const std::uint32_t row_tile=min_shape?64u:128u;
                            launch((name+suffix).c_str(),
                                   (static_cast<std::uint32_t>(out_size)+row_tile-1)
                                       /row_tile,
                                   static_cast<std::uint32_t>(count),
                                   min_shape?512u:256u,args);
                        };
                        auto fp4_launch=[&](const char*name,std::uint64_t first,
                                            std::uint64_t second,std::uint64_t codes,
                                            std::uint64_t globals,std::uint64_t output,
                                            int in_size,int out_size,int*token_map,
                                            std::uint64_t first_scales,
                                            std::uint64_t second_scales){
                            std::uint64_t scales=codes+stream_cap*static_cast<std::uint64_t>(in_size)/2;
                            void*args[]={&first,&second,
                                const_cast<std::uint64_t*>(&tile_experts),
                                const_cast<std::uint64_t*>(&tile_sorted),
                                &codes,&scales,&globals,&output,&in_size,&out_size,
                                token_map,&tile_count,&first_scales,&second_scales};
                            const bool swiglu=second!=0;
                            launch((std::string(name)+suffix).c_str(),
                                   static_cast<std::uint32_t>(out_size/(swiglu?64:128)),
                                   static_cast<std::uint32_t>(count),256,args,
                                   qwen_nvfp4_fp4_shared_bytes(block_size));
                        };
                        if(routed_fp4){
                            // Gate and up in one product, leaving the SwiGLU;
                            // down's weight_scale_2 rides on up as below.
                            fp4_launch("nvfp4_fp4_routed_swiglu",routed_role_ptrs[0],
                                routed_role_ptrs[1],stream_packed_q8,stream_packed_scales,
                                stream_silu,hidden_size,intermediate,&routed_top_k,
                                routed_role_scales[0],routed_role_scales[1]);
                            fp4_quantize(stream_silu,stream_act_q8,stream_act_scales,
                                         intermediate,slots);
                            fp4_launch("nvfp4_fp4_routed",routed_role_ptrs[2],0,
                                stream_act_q8,stream_act_scales,stream_down,
                                intermediate,hidden_size,&slot_major,0,0);
                        }else{
                        routed_launch(routed_gate,routed_is_min(gate_type),
                            routed_role_ptrs[0],
                            stream_packed_q8,stream_packed_scales,stream_act,
                            hidden_size,intermediate,&routed_top_k,&gate_scale_stride,
                            routed_role_scales[0]);
                        routed_launch(routed_up,routed_is_min(up_type),
                            routed_role_ptrs[1],
                            stream_packed_q8,stream_packed_scales,up_half,
                            hidden_size,intermediate,&routed_top_k,&gate_scale_stride,
                            routed_role_scales[1]);
                        int silu_count=slots*intermediate;
                        void*silu_args[]={const_cast<std::uint64_t*>(&stream_act),
                            const_cast<std::uint64_t*>(&stream_silu),&silu_count};
                        launch("silu_mul",
                               (static_cast<std::uint32_t>(silu_count)+255)/256,
                               1,256,silu_args);
                        stream_quantize(stream_silu,stream_act_q8,
                                        stream_act_scales,intermediate,slots);
                        // top_k 0: the down projection's input is the per-slot
                        // SwiGLU output, not a token row.
                        routed_launch(routed_down,routed_is_min(down_type),
                            routed_role_ptrs[2],
                            stream_act_q8,stream_act_scales,stream_down,
                            intermediate,hidden_size,&slot_major,
                            &down_scale_stride,0);
                        }
                        // Token-major fold: several experts in one tile means
                        // several of a token's routes land here, and the corpus
                        // has no atomicAdd. Each block owns one token's row.
                        int tile_slot_begin=slot_begin,tile_slots=slots;
                        void*fold_args[]={const_cast<std::uint64_t*>(&stream_down),
                            const_cast<std::uint64_t*>(&routed_slot_of_route),
                            const_cast<std::uint64_t*>(&routed_weights),
                            const_cast<std::uint64_t*>(&fourth),
                            const_cast<int*>(&hidden_size),&rows,
                            const_cast<int*>(&top_k),&tile_slot_begin,
                            &tile_slots};
                        launch("qwen_slot_accumulate_rows",
                               (static_cast<std::uint32_t>(hidden_size)+255)/256,
                               static_cast<std::uint32_t>(rows),256,fold_args);
                    }
                    }
                    if(moe_profile_enabled()){
                        auto&prof=qwen_moe_profile();
                        prof.stream_compute+=moe_now()-t_routed;
                        prof.stream_groups+=static_cast<std::uint64_t>(blocks);
                    }
                }
            }
            const double t_groups=moe_now();
            std::uint64_t group_launches=0,group_tokens=0;
            for(const auto&group:stream_groups){
                if(routed_moe)break;
                if(!group.count)continue;
                int count=group.count;
                if(moe_profile_enabled()){++group_launches;group_tokens+=count;}
                const auto indices=stream_idx_dev+
                    static_cast<std::uint64_t>(group.offset)*sizeof(std::int32_t);
                const auto route_weights=stream_wts_dev+
                    static_cast<std::uint64_t>(group.offset)*sizeof(float);
                void*gather_args[]={const_cast<std::uint64_t*>(&normalized),
                    const_cast<std::uint64_t*>(&indices),
                    const_cast<std::uint64_t*>(&stream_packed),
                    const_cast<int*>(&hidden_size),&count};
                launch("qwen_gather_rows",
                       (static_cast<std::uint32_t>(hidden_size)+255)/256,
                       static_cast<std::uint32_t>(count),256,gather_args);
                if(gate_up_q8)
                    stream_quantize(stream_packed,stream_packed_q8,
                                    stream_packed_scales,hidden_size,count);
                const auto up_half=stream_act+
                    static_cast<std::uint64_t>(count)*intermediate*sizeof(float);
                // weight_scale_2 handling mirrors the table path: gate's scale
                // must land before SiLU, down's is linear so it folds onto up.
                expert_matmul(gate_type,group.matrix,
                    stream_packed,stream_packed_q8,stream_packed_scales,
                    stream_act,hidden_size,intermediate,count,
                    qwen_expert_role_scale(runtime,layer.expert_gate_scale,group.expert));
                expert_matmul(up_type,group.matrix+stream_role_bytes[0],
                    stream_packed,stream_packed_q8,stream_packed_scales,
                    up_half,hidden_size,intermediate,count,
                    qwen_expert_role_scale(runtime,layer.expert_up_scale,group.expert)*
                        qwen_expert_role_scale(runtime,layer.expert_down_scale,group.expert));
                int silu_count=count*intermediate;
                void*silu_args[]={const_cast<std::uint64_t*>(&stream_act),
                    const_cast<std::uint64_t*>(&stream_silu),&silu_count};
                launch("silu_mul",
                       (static_cast<std::uint32_t>(silu_count)+255)/256,1,256,
                       silu_args);
                if(down_q8)
                    stream_quantize(stream_silu,stream_act_q8,stream_act_scales,
                                    intermediate,count);
                expert_matmul(down_type,
                    group.matrix+stream_role_bytes[0]+stream_role_bytes[1],
                    stream_silu,stream_act_q8,stream_act_scales,
                    stream_down,intermediate,hidden_size,count,1.0f);
                void*scatter_args[]={const_cast<std::uint64_t*>(&stream_down),
                    const_cast<std::uint64_t*>(&indices),
                    const_cast<std::uint64_t*>(&route_weights),
                    const_cast<std::uint64_t*>(&fourth),
                    const_cast<int*>(&hidden_size),&count};
                launch("qwen_scatter_add_rows",
                       (static_cast<std::uint32_t>(hidden_size)+255)/256,
                       static_cast<std::uint32_t>(count),256,scatter_args);
            }
            if(moe_profile_enabled()){
                auto&prof=qwen_moe_profile();
                prof.stream_compute+=moe_now()-t_groups;
                prof.stream_groups+=group_launches;
                prof.stream_group_tokens+=group_tokens;
            }
            // The GEMMs above are the last readers of this span's streamed
            // slice; the next layer's uploads wait on this marker.
            if(flyweight_gpu_event_record(stream_consumed_event,runtime.stream)!=0)
                throw std::runtime_error(
                    "native Qwen prefill expert stream fence failed");
            span.gpu_experts=true;
            // FLYWEIGHT_STREAM_TRACE=2: per-layer checksums of the GPU expert
            // accumulator and the CPU sweep output, for run-to-run diffing.
            static const bool checksum_trace=std::getenv("FLYWEIGHT_STREAM_TRACE")&&
                std::getenv("FLYWEIGHT_STREAM_TRACE")[0]=='2';
            if(checksum_trace){
                std::vector<float> host(static_cast<std::size_t>(rows)*hidden_size);
                flyweight_gpu_stream_sync(runtime.stream);
                flyweight_gpu_download(host.data(),fourth,host.size()*sizeof(float),runtime.stream);
                flyweight_gpu_stream_sync(runtime.stream);
                double gpu_sum=0,cpu_sum=0,in_sum=0;
                for(const float v:host)gpu_sum+=std::fabs(v);
                for(std::size_t i=0;i<host.size();++i)cpu_sum+=std::fabs(output_host[i]);
                flyweight_gpu_download(host.data(),normalized,host.size()*sizeof(float),runtime.stream);
                flyweight_gpu_stream_sync(runtime.stream);
                for(const float v:host)in_sum+=std::fabs(v);
                std::uint64_t route_hash=1469598103934665603ull;
                for(int route=0;route<rows*top_k;++route)
                    route_hash=(route_hash^static_cast<std::uint64_t>(selected_host[route]+7))*1099511628211ull;
                std::fprintf(stderr,"[cksum] layer %u span %d rows %d routed %d groups %zu in %.9e routes %016llx gpu %.9e cpu %.9e\n",
                    layer_number,span_begin,rows,(int)routed_moe,stream_groups.size(),in_sum,
                    (unsigned long long)route_hash,gpu_sum,cpu_sum);
            }
        }
    };
    // Phase three of a layer: fold the experts back in -- upload the CPU
    // result, sum the GPU-expert and shared-expert contributions into the
    // residual, and swap the span's ping-pong buffers for the next layer.
    auto queue_combine=[&](RowsSpan&span){
        install_span(span);
        const auto verify_combine_started=std::chrono::steady_clock::now();
        struct CombineClock{bool on;std::chrono::steady_clock::time_point t;
            ~CombineClock(){if(on)qwen_verify_moe_profile().combine+=
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();}}
            combine_clock{verify_moe_profile,verify_combine_started};
        // Set by cpu_phase: whether the span queued GPU expert work (table
        // path or streamed) whose accumulator in `fourth` must fold in here.
        const bool gpu_table_path=span.gpu_experts;
        if(runtime.nemotron){
            const auto*latent_layer=span.latent_layer;
            const int latent=latent_layer?static_cast<int>(latent_layer->moe_latent):0;
            const int expert_in=latent?latent:hidden_size;
            if(span.cpu_ran){
                if(gpu_table_path){
                    if(flyweight_gpu_upload(first,output_host,
                           static_cast<std::uint64_t>(rows)*expert_in*sizeof(float),
                           runtime.stream)!=0)
                        throw std::runtime_error("native Nemotron H rows expert upload failed");
                    add_dim_rows(second,first,expert_in);
                }else{
                    if(flyweight_gpu_upload(second,output_host,
                           static_cast<std::uint64_t>(rows)*expert_in*sizeof(float),
                           runtime.stream)!=0)
                        throw std::runtime_error("native Nemotron H rows expert upload failed");
                }
                runtime.expert_page_nanoseconds+=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now()-span.pager_started).count();
            }else if(!gpu_table_path){
                if(flyweight_gpu_memset(second,0,
                       static_cast<std::uint64_t>(rows)*expert_in*sizeof(float),
                       runtime.stream)!=0)
                    throw std::runtime_error("native Nemotron H rows expert reset failed");
            }
            if(latent){
                q8_cached_input=0;q8_cached_width=0;
                dense_rows(latent_layer->static_tensors.at(latent_layer->latent_up),
                           second,first,latent,hidden_size);
                add_rows(third,first);
            }else{
                add_rows(third,second);
            }
            add_rows(residual,third);
            std::swap(span.hidden,span.residual);
            span.latent_layer=nullptr;
            return;
        }
        const auto output_bytes=
            static_cast<std::uint64_t>(rows)*hidden_size*sizeof(float);
        // The host sum is all zeros when the CPU sweep had no route to run
        // and the GPU accumulator carries the layer: nothing to send or add.
        const bool host_sum=span.cpu_ran||!gpu_table_path;
        if(host_sum&&flyweight_gpu_upload(first,output_host,output_bytes,runtime.stream)!=0)throw std::runtime_error("native Qwen rows forward expert upload failed");
        runtime.expert_page_nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-span.pager_started).count();
        if(gpu_table_path){if(host_sum)add_rows(fourth,first);add_rows(shexp_out,fourth);}
        else add_rows(shexp_out,first);
        if(runtime.qwen4exp)hc_post_rows(shexp_out);
        else add_rows(residual,shexp_out);
        std::swap(span.hidden,span.residual);
    };
    // The routed experts of a doorbell verify layer, behind queue_core: the
    // hits on the GPU and the wait for the CPU's misses, both summed onto the
    // shared expert's output as the decode step does, then the layer's join.
    // The norm of the boundary after a layer, when nothing but that boundary
    // reads the streams in between: the next layer's, or the head's.
    auto following_norm=[&](std::uint32_t layer_number)->std::uint64_t{
        if(layer_number+1>=runtime.layers.size())
            return runtime.device_tensors[runtime.output_hc_norm];
        const auto&next=runtime.layers[layer_number+1];
        return next.ple_conv==std::numeric_limits<std::uint64_t>::max()
            ?runtime.device_tensors[next.static_tensors.at(0)]:0;
    };
    auto bell_experts=[&](RowsSpan&span,const QwenLayerPlan&layer,std::uint64_t next_norm){
        install_span(span);
        QwenDoorbellHits hits(runtime.doorbell.hits);
        const auto kernels=qwen_doorbell_kernels(runtime,layer,hidden_size,intermediate);
        const bool scaled=kernels.scaled&&runtime.doorbell.role_scales;
        int input_size=hidden_size,output_size=intermediate,routes=top_k,no_experts=0;
        int input_stride=(hidden_size/32)*2,expert_stride=(intermediate/32)*2;
        std::uint64_t input=normalized,activated=gpu_activated,output=shexp_out;
        if(q8_cached_input!=normalized||q8_cached_width!=hidden_size){
            void*quant_args[]={&input,&small_q8,&small_q8_scales,&input_size,&input_stride};
            launch("quantize_q8_blocks_rows",(hidden_size+255)/256,
                   static_cast<std::uint32_t>(rows),256,quant_args);
        }
        q8_cached_input=0;q8_cached_width=0;
        std::uint64_t gate_scales=scaled?hits.gate_scales:0,up_scales=scaled?hits.up_scales:0;
        void*swiglu_args[]={&hits.gate_ptrs,&hits.up_ptrs,&small_q8,&small_q8_scales,&activated,
            &input_size,&output_size,&no_experts,&hits.count,&routes,&rows,&input_stride,
            &gate_scales,&up_scales};
        if(qwen_doorbell_shares_experts(kernels,hidden_size,intermediate)){
            void*shared_args[]={&hits.gate_ptrs,&hits.up_ptrs,&hits.group_start,&hits.group_entry,
                &hits.group_count,&small_q8,&small_q8_scales,&activated,&input_size,&output_size,
                &routes,&input_stride,&gate_scales,&up_scales};
            // Eight blocks a multiprocessor; twice or eight times as many
            // are no faster.
            static const auto blocks=static_cast<std::uint32_t>(
                8*std::max(1,flyweight_gpu_multiprocessor_count()));
            launch("nvfp4_q8_shared_swiglu",blocks,1,qwen_q8_grouped_block(hidden_size),shared_args);
        }else{
            launch(kernels.swiglu,intermediate,rows*top_k,qwen_q8_grouped_block(hidden_size),swiglu_args);
        }
        std::uint64_t q8=workspace_layout.expert_q8.address(rows_workspace);
        std::uint64_t q8_scales=workspace_layout.expert_q8_scales.address(rows_workspace);
        void*rows_args[]={&activated,&q8,&q8_scales,&output_size,&expert_stride};
        launch("quantize_q8_blocks_rows",(intermediate+255)/256,
               static_cast<std::uint32_t>(rows*top_k),256,rows_args);
        void*down_args[]={&hits.down_ptrs,&q8,&q8_scales,&output,&hits.weights,&hits.count,
            &output_size,&input_size,&routes,&no_experts,&expert_stride};
        launch(kernels.down,kernels.scaled?hidden_size/kNvfp4DownTileRows:hidden_size,rows,
               kernels.scaled?qwen_nvfp4_down_block(intermediate,top_k)
                             :qwen_q8_grouped_block(intermediate),down_args);
        std::uint64_t flag=runtime.doorbell.device+64;
        std::uint64_t values=runtime.doorbell.device+runtime.doorbell.output_offset;
        int count=rows*hidden_size;
        void*wait_args[]={&flag,&hits.seq,&values,&output,&count};
        launch("qwen_doorbell_wait_add",1,1,1024,wait_args);
        hc_post_rows(shexp_out,next_norm);
    };
    // One layer of a doorbell verify pass. Everything from the last position-
    // dependent launch on is one graph per slot, row count and fold capture,
    // and an attention layer's projections are another; its mixer and the
    // n-gram block are enqueued each time. A launch outside a graph costs the
    // GPU 2 us of idle, and some 25 more every tenth one (WDDM).
    auto bell_layer=[&](RowsSpan&span,std::uint32_t layer_number){
        auto&layer=runtime.layers[layer_number];
        const bool attention=layer.attention;
        static const bool graphs_enabled=[]{
            const char*setting=std::getenv("FLYWEIGHT_DOORBELL_GRAPH");
            return !setting||setting[0]!='0';
        }();
        if(layer.ple_conv!=std::numeric_limits<std::uint64_t>::max()){
            install_span(span);
            ple_rows(layer);
        }
        core_ple=false;
        const std::size_t index=
            (static_cast<std::size_t>(runtime.active_sequence)*QwenDoorbellState::kMaxRows+
             static_cast<std::size_t>(span.count-1))*2+(runtime.mtp_fold_capture?1:0);
        auto replay=[&](std::vector<std::uint64_t>&graphs,
                        std::vector<std::uint8_t>&attempted,auto&&enqueue){
            if(!graphs_enabled||!runtime.cuda_graphs){enqueue();return;}
            if(graphs.size()<=index){
                graphs.resize(index+1,0);
                attempted.resize(index+1,0);
            }
            auto&graph=graphs[index];
            if(!graph&&!attempted[index]){
                attempted[index]=1;
                if(flyweight_gpu_graph_begin(runtime.graph_stream)==0){
                    // Every enqueue of the rows path names runtime.stream.
                    const auto live=std::exchange(runtime.stream,runtime.graph_stream);
                    bool enqueued=true;
                    try{enqueue();}catch(...){enqueued=false;}
                    runtime.stream=live;
                    std::uint64_t captured=0;
                    const int status=flyweight_gpu_graph_end(runtime.graph_stream,&captured);
                    if(enqueued&&status==0){graph=captured;++runtime.cuda_graph_builds;}
                    else{
                        if(status==0&&captured)flyweight_gpu_graph_destroy(captured);
                        ++runtime.cuda_graph_fallbacks;
                    }
                }else ++runtime.cuda_graph_fallbacks;
            }
            if(graph){
                if(flyweight_gpu_graph_launch(graph,runtime.stream)==0){
                    ++runtime.cuda_graph_replays;
                    return;
                }
                flyweight_gpu_graph_destroy(graph);
                graph=0;
                ++runtime.cuda_graph_fallbacks;
            }
            enqueue();
        };
        auto finish=[&](std::uint64_t next_norm){
            hc_prenormed=hc_fused?next_norm:0;
            qwen_doorbell_post(runtime,layer,layer_number,rows);
            // WDDM holds launches until something submits them; see the decode
            // step.
            if(flyweight_gpu_wddm())(void)flyweight_gpu_stream_query(runtime.stream);
            core_part=CorePart::all;
            core_ple=true;
            std::swap(span.hidden,span.residual);
        };
        if(const int tile=attention?qsa_whole_tile(layer):0){
            const auto next_norm=following_norm(layer_number);
            const auto prenormed=hc_prenormed;
            replay(layer.verify_whole_graphs,layer.verify_whole_attempted,[&]{
                hc_prenormed=prenormed;
                core_part=CorePart::head;
                queue_core(span,layer_number);
                hc_prenormed=0;
                qsa_whole_mixer(layer,tile);
                core_part=CorePart::tail;
                queue_core(span,layer_number);
                bell_experts(span,layer,next_norm);
            });
            finish(next_norm);
            return;
        }
        if(attention){
            core_part=CorePart::head;
            const auto prenormed=hc_prenormed;
            replay(layer.verify_head_graphs,layer.verify_head_attempted,[&]{
                hc_prenormed=prenormed;
                queue_core(span,layer_number);
            });
            hc_prenormed=0;
            core_part=CorePart::mixer;
            queue_core(span,layer_number);
        }
        core_part=attention?CorePart::tail:CorePart::all;
        const auto next_norm=following_norm(layer_number);
        // A replay runs none of the code that tracks the prepared norm.
        const auto prenormed=hc_prenormed;
        replay(layer.verify_graphs,layer.verify_attempted,[&]{
            hc_prenormed=prenormed;
            queue_core(span,layer_number);
            bell_experts(span,layer,next_norm);
        });
        finish(next_norm);
    };
    // The phase driver. Serial: one full-range span through core -> cpu ->
    // combine per layer, exactly the order the loop always ran. Pipelined:
    // two halves interleave so the GPU always holds one half-layer of queued
    // core work while the CPU runs the other half's experts -- half B reads
    // half A's KV/DeltaNet state through normal stream ordering because A's
    // core for a layer is always queued before B's.
    RowsSpan whole{0,total_rows,hidden,residual,runtime.route_event,
                   stream_scratch_base,false,{}};
    // One layer's core over a span, in sub-spans of core_rows. In row order
    // on one stream: each sub-span reads the KV, DeltaNet and PLE state the
    // previous one left in runtime.state.
    //
    // A checkpoint inside the chunk (runtime.chunk_checkpoints) ends a
    // sub-span at its row, and this layer's share of the snapshot is copied
    // out right there: the state is exactly "after that row" until the next
    // sub-span is queued, for this layer and no other, which is why the
    // snapshot is assembled a layer at a time. The sub-span after it starts
    // at the checkpoint, so only the piece before it is short.
    auto core_sub_spans=[&](RowsSpan&span,std::uint32_t layer)->bool{
        bool moe=false;
        const int end=span.begin+span.count;
        for(int begin=span.begin;begin<end;){
            int stop=std::min(begin+core_rows,end);
            for(const auto&checkpoint:runtime.chunk_checkpoints)
                if(checkpoint.row>begin&&checkpoint.row<stop)stop=checkpoint.row;
            RowsSpan sub=span;
            sub.begin=begin;
            sub.count=stop-begin;
            sub.addressing=RowsSpan::Addressing::core;
            sub.routes_deferred=true;
            moe=queue_core(sub,layer);
            span.hidden=sub.hidden;
            span.residual=sub.residual;
            for(const auto&checkpoint:runtime.chunk_checkpoints)
                if(checkpoint.row==stop)
                    qwen_prefill_snapshot_copy(runtime,checkpoint.device,false,
                                               static_cast<int>(layer));
            begin=stop;
        }
        if(moe&&span.count>0){
            const auto row=static_cast<std::uint64_t>(span.begin);
            const auto routes=static_cast<std::uint64_t>(span.count)*top_k;
            if(flyweight_gpu_download(
                   reinterpret_cast<std::int32_t*>(staging+host_layout.selected.offset)+row*top_k,
                   workspace_layout.selected_device.address(rows_workspace)+
                       row*top_k*sizeof(std::int32_t),
                   routes*sizeof(std::int32_t),runtime.stream)!=0||
               flyweight_gpu_download(
                   reinterpret_cast<float*>(staging+host_layout.weights.offset)+row*top_k,
                   workspace_layout.route_weights.address(rows_workspace)+
                       row*top_k*sizeof(float),
                   routes*sizeof(float),runtime.stream)!=0||
               (!lend_wide&&flyweight_gpu_download(
                   reinterpret_cast<float*>(staging+host_layout.input.offset)+row*hidden_size,
                   workspace_layout.normalized.address(rows_workspace)+
                       row*hidden_size*sizeof(float),
                   static_cast<std::uint64_t>(span.count)*hidden_size*sizeof(float),
                   runtime.stream)!=0))
                throw std::runtime_error("native Qwen rows forward route transfer failed");
            if(flyweight_gpu_event_record(span.route_event,runtime.stream)!=0)
                throw std::runtime_error("native Qwen rows forward route event failed");
            span.input_on_host=!lend_wide;
        }
        return moe;
    };
    // The chunk's first layer has no expert phase before it to send its
    // experts from; they go out under the layer's own core instead.
    stage_ahead(0);
    if(pipelined){
        RowsSpan front{0,pipeline_half,hidden,residual,
                       runtime.route_event,
                       stream_scratch_base,false,{}};
        RowsSpan back{pipeline_half,total_rows-pipeline_half,hidden,residual,
                      runtime.route_event_pipeline,
                      stream_scratch_base+stream_scratch_span,
                      false,{}};
        if(sub_spans){
            front.addressing=RowsSpan::Addressing::experts;
            back.addressing=RowsSpan::Addressing::experts;
        }
        // Queue core phases until one is a MoE layer whose expert work is
        // pending; dense feed-forward layers complete inside queue_core.
        // With core sub-spans, a half's core runs as consecutive sub-spans
        // and its expert phase sees the whole half.
        auto core_of=[&](RowsSpan&span,std::uint32_t layer)->bool{
            if(!sub_spans)return queue_core(span,layer);
            const bool moe=core_sub_spans(span,layer);
            if(moe){q8_cached_input=0;q8_cached_width=0;}
            return moe;
        };
        auto advance=[&](RowsSpan&span,std::uint32_t&next)->bool{
            while(next<runtime.layers.size()){
                if(core_of(span,next))return true;
                ++next;
            }
            return false;
        };
        std::uint32_t layer_front=0,layer_back=0;
        bool pending_front=advance(front,layer_front);
        bool pending_back=advance(back,layer_back);
        while(pending_front||pending_back){
            if(pending_front){
                cpu_phase(front,layer_front);
                queue_combine(front);
                ++layer_front;
                pending_front=advance(front,layer_front);
            }
            if(pending_back){
                cpu_phase(back,layer_back);
                queue_combine(back);
                ++layer_back;
                pending_back=advance(back,layer_back);
            }
        }
        // Both halves swapped once per layer, so they must end in the same
        // ping-pong buffer; anything else means the halves diverged and the
        // full-range head below would read half-stale rows.
        if(front.hidden!=back.hidden)
            throw std::runtime_error(
                "native Qwen prefill pipeline halves diverged");
        whole.hidden=front.hidden;
        whole.residual=front.residual;
    }else if(sub_spans){
        for(std::uint32_t layer_number=0;layer_number<runtime.layers.size();++layer_number){
            // In row order on one stream: each sub-span reads the KV, DeltaNet
            // and PLE state the previous one left in runtime.state, exactly as
            // the two halves of the pipelined schedule do.
            const bool moe=core_sub_spans(whole,layer_number);
            if(!moe)continue;
            // The activation cache is keyed by address, and the last
            // sub-span's `normalized` is not the whole chunk's.
            q8_cached_input=0;q8_cached_width=0;
            whole.addressing=RowsSpan::Addressing::experts;
            cpu_phase(whole,layer_number);
            queue_combine(whole);
            whole.addressing=RowsSpan::Addressing::absolute;
        }
    }else if(bell_rows){
        qwen_doorbell_begin_token(runtime,top_k,hidden_size);
        // Where the pass starts, for the launches that read it on the device.
        // The driver takes its copy of the word before this returns.
        const auto pass_position=static_cast<std::int32_t>(runtime.position);
        if((verify_fused&1)&&
           flyweight_gpu_upload(QwenDoorbellHits(runtime.doorbell.hits).position,
                                &pass_position,sizeof(pass_position),runtime.stream)!=0)
            throw std::runtime_error("native Qwen verify position upload failed");
        for(std::uint32_t layer_number=0;layer_number<runtime.layers.size();++layer_number)
            bell_layer(whole,layer_number);
    }else for(std::uint32_t layer_number=0;layer_number<runtime.layers.size();++layer_number){
        if(!queue_core(whole,layer_number))continue;
        cpu_phase(whole,layer_number);
        queue_combine(whole);
    }
    // Reinstall the full range: the head below reads `hidden` from whichever
    // ping-pong buffer the last layer left the span in.
    install_span(whole);
    if(output_tokens){
        if(runtime.qwen4exp)
            hc_pre_rows(runtime.device_tensors[runtime.output_hc_norm],
                        runtime.output_hc_down,runtime.output_hc_up,
                        std::numeric_limits<std::uint64_t>::max());
        else rms_rows(hidden,runtime.device_tensors[runtime.final_norm],normalized);
        if(flyweight_gpu_memset(winners,0,rows*sizeof(std::uint64_t),runtime.stream)!=0)throw std::runtime_error("native Qwen rows forward argmax reset failed");
        int vocabulary=static_cast<int>(runtime.model->config.vocabulary_size);auto lm_head=runtime.device_tensors[runtime.lm_head];
        // The Q8-activation head decode uses, but one pass over the table for
        // every row (rows <= 9; see FLYWEIGHT_Q8_LM_HEAD_ROWS): the per-row
        // launches re-read and re-decoded the whole vocab table per row, ~1.65
        // ms each on the 27B's Q3_K head. Q8_0 joins it too -- it took the
        // float rows head here while decode quantized the activation, so verify
        // and decode disagreed on the head's input. The per-row launches
        // remain for a module without the rows kernels, the float heads for
        // types without a Q8 head at all.
        const char*lm_q8_kernel=qwen_q8_lm_head_kernel(runtime.lm_head_type);
        const bool lm_q8=lm_q8_kernel&&qwen_q8_head_enabled()&&
            qwen_q8_row_fits(runtime.lm_head_type, hidden_size);
        const char*lm_q8_rows=nullptr;
        if(lm_q8){
            static std::map<std::string,std::string> interned[3];
            const int variant=rows<=2?0:(rows<=4?1:2);
            static const char* const suffixes[]={"_rows_r2","_rows_r4","_rows"};
            auto it=interned[variant].find(lm_q8_kernel);
            if(it==interned[variant].end())
                it=interned[variant].emplace(lm_q8_kernel,
                    std::string(lm_q8_kernel)+suffixes[variant]).first;
            if(flyweight_gpu_kernel_available(it->second.c_str()))
                lm_q8_rows=it->second.c_str();
        }
        if(lm_q8){
            int scale_stride=(hidden_size/32)*2;
            void*quant_args[]={const_cast<std::uint64_t*>(&normalized),&small_q8,
                &small_q8_scales,const_cast<int*>(&hidden_size),&scale_stride};
            launch("quantize_q8_blocks_rows",(hidden_size+255)/256,
                   static_cast<std::uint32_t>(rows),256,quant_args);
            q8_cached_input=0;q8_cached_width=0;
            if(lm_q8_rows){
                void*rows_args[]={&lm_head,&small_q8,&small_q8_scales,
                    const_cast<std::uint64_t*>(&winners),const_cast<int*>(&hidden_size),
                    &vocabulary,&rows,&scale_stride};
                launch(lm_q8_rows,(vocabulary+7)/8,1,256,rows_args);
            }else for(int row=0;row<rows;++row){
                auto row_q8=small_q8+static_cast<std::uint64_t>(row)*hidden_size;
                auto row_scales=small_q8_scales+
                    static_cast<std::uint64_t>(row)*(hidden_size/32)*sizeof(float);
                auto winner=winners+static_cast<std::uint64_t>(row)*sizeof(std::uint64_t);
                void*row_args[]={&lm_head,&row_q8,&row_scales,&winner,const_cast<int*>(&hidden_size),&vocabulary};
                launch(lm_q8_kernel,(vocabulary+7)/8,1,256,row_args);
            }
        }else if(runtime.lm_head_type==8||runtime.lm_head_type==30){
            void*argmax_args[]={&lm_head,const_cast<std::uint64_t*>(&normalized),const_cast<std::uint64_t*>(&winners),const_cast<int*>(&hidden_size),&vocabulary,&rows};
            launch(runtime.lm_head_type==30?"qwen_bf16_lm_head_argmax_rows":"qwen_q8_lm_head_argmax_rows",(vocabulary+7)/8,rows,256,argmax_args);
        }else{
            const char*kernel=qwen_lm_head_argmax_kernel(runtime.lm_head_type);
            for(int row=0;row<rows;++row){
                auto vector=normalized+static_cast<std::uint64_t>(row)*hidden_size*sizeof(float);
                auto winner=winners+static_cast<std::uint64_t>(row)*sizeof(std::uint64_t);
                void*row_args[]={&lm_head,&vector,&winner,const_cast<int*>(&hidden_size),&vocabulary};
                launch(kernel,(vocabulary+7)/8,1,256,row_args);
            }
        }
        auto*packed=reinterpret_cast<std::uint64_t*>(staging);
        if(flyweight_gpu_download(packed,winners,rows*sizeof(std::uint64_t),runtime.stream)!=0)throw std::runtime_error("native Qwen rows forward output transfer failed");
        if(bell_rows){
            // As the decode step: the previous token's routes settle, and
            // their admissions go out, while the GPU works through this pass.
            if(flyweight_gpu_wddm())(void)flyweight_gpu_stream_query(runtime.stream);
            qwen_doorbell_settle(runtime,expert_policy);
        }
        if(flyweight_gpu_stream_sync(runtime.stream)!=0)throw std::runtime_error("native Qwen rows forward output transfer failed");
        if(bell_rows)qwen_doorbell_end_token(runtime);
        if(verify_moe_profile){
            auto&vp=qwen_verify_moe_profile();
            for(std::size_t l=0;l<vp.recorded.size();++l){
                if(!vp.recorded[l])continue;
                float upload_ms=0.0f,expert_ms=0.0f;
                if(flyweight_gpu_event_elapsed(vp.events[l*3],vp.events[l*3+1],&upload_ms)==0)
                    vp.gpu_admit_upload+=upload_ms;
                if(flyweight_gpu_event_elapsed(vp.events[l*3+1],vp.events[l*3+2],&expert_ms)==0)
                    vp.gpu_experts+=expert_ms;
            }
        }
        for(int row=0;row<rows;++row)output_tokens[row]=0xffffffffu-static_cast<std::uint32_t>(packed[row]);
    }
    // Every MTP hand-over out of the rows path -- the per-row states the
    // commit replays over, the last row that seeds the next round's draft, and
    // the pointer the round driver reads -- is in STREAM space on qwen4exp:
    // its draft block consumes hc_count*hidden, not the collapsed hidden.
    // See the MTP section of plans/qwen4exp-semantics.md.
    const std::uint64_t handover_base=runtime.qwen4exp?hc_streams_base:hidden;
    const int handover_width=
        runtime.qwen4exp?static_cast<int>(hc_wide_size):hidden_size;
    // qwen4exp's draft K/V for the prompt, batched: row r pairs token r with
    // the streams row r-1 left behind, which are still in `streams`. Every
    // other region is free by now and serves as scratch. Same arithmetic as
    // qwen4exp_mtp_append_pair, which took some thirty launches per token.
    auto append_draft_rows=[&]{
        const auto&layer=runtime.mtp_layer_plan;
        const auto wide=hc_wide_size;
        // The concatenated pairs are two stream rows wide, and each batch
        // keeps two stream buffers in one region.
        const int batch=static_cast<int>(
            workspace_layout.hc_wide.size/(2*wide*sizeof(float)));
        if(batch<1)throw std::runtime_error("native qwen4exp MTP prompt scratch is too small");
        const int kv_heads=static_cast<int>(runtime.model->config.attention_kv_heads);
        const int head_dim=static_cast<int>(
            runtime.model->tensors[layer.static_tensors[2]].shape[1]/kv_heads);
        int kv_size=kv_heads*head_dim;
        const int rotary=std::min(static_cast<int>(
            runtime.model->config.rotary_dimension
                ?runtime.model->config.rotary_dimension:head_dim),head_dim);
        const float theta=runtime.model->config.rope_freq_base
            ?runtime.model->config.rope_freq_base:1000000.0f;
        const bool rope_rows=runtime.image_spans.empty()||
            !runtime.model->config.has_rope_sections();
        const auto target_hidden=runtime.state+runtime.mtp_target_hidden_offset;
        const auto embedded=workspace_layout.hidden.address(rows_workspace);
        const auto normed_embedding=workspace_layout.residual.address(rows_workspace);
        const auto normed_streams=hc_normed_base;
        const auto concatenated=hc_wide_base;
        const auto fused=hc_normed_base+static_cast<std::uint64_t>(batch)*wide*sizeof(float);
        const auto group_normed=hc_wide_base;
        const auto mixed=hc_wide_base+static_cast<std::uint64_t>(batch)*wide*sizeof(float);
        auto block_input=workspace_layout.normalized.address(rows_workspace);
        auto keys=workspace_layout.second.address(rows_workspace);
        auto values=workspace_layout.third.address(rows_workspace);
        auto rotated=workspace_layout.first.address(rows_workspace);
        small_q8=workspace_layout.rows_q8.address(rows_workspace);
        small_q8_scales=workspace_layout.rows_q8_scales.address(rows_workspace);
        const auto norm=[&](std::uint64_t input,std::uint64_t weights,
                            std::uint64_t output,int count,int width){
            int one_centered=0;
            void*args[]={&input,&weights,&output,&count,&width,
                         const_cast<float*>(&epsilon),&one_centered};
            launch("rms_norm_rows",count,1,256,args);
        };
        const auto project=[&](std::size_t index,std::uint64_t input,
                               std::uint64_t output,int count,int input_size,int output_size){
            rows=count;q8_cached_input=0;q8_cached_width=0;
            dense_rows(index,input,output,input_size,output_size);
        };
        // The first token of a conversation has no hidden before it.
        for(int begin=had_mtp_target_hidden?0:1;begin<total_rows;){
            int count=std::min(batch,total_rows-begin);
            auto index=embedding_index+static_cast<std::uint64_t>(begin)*sizeof(std::uint32_t);
            void*gather_args[]={const_cast<std::uint64_t*>(&embedding),&index,
                const_cast<std::uint64_t*>(&embedded),&count,const_cast<int*>(&hidden_size)};
            launch(qwen_embedding_kernel(qwen_device_type(runtime,runtime.token_embeddings),true),
                   (hidden_size+255)/256,count,256,gather_args);
            norm(embedded,runtime.device_tensors[runtime.mtp_special_tensors[1]],
                 normed_embedding,count,hidden_size);
            // The hand-over of the chunk before this one leads row 0.
            const auto hidden_norm=runtime.device_tensors[runtime.mtp_special_tensors[2]];
            const int lead=begin?0:1;
            if(lead)norm(target_hidden,hidden_norm,normed_streams,1,static_cast<int>(wide));
            if(count>lead)
                norm(hc_streams_base+static_cast<std::uint64_t>(begin+lead-1)*wide*sizeof(float),
                     hidden_norm,normed_streams+static_cast<std::uint64_t>(lead)*wide*sizeof(float),
                     count-lead,static_cast<int>(wide));
            void*concat_args[]={const_cast<std::uint64_t*>(&normed_embedding),
                const_cast<std::uint64_t*>(&normed_streams),
                const_cast<std::uint64_t*>(&concatenated),
                const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
            launch("qwen4_mtp_concat_rows",
                   (static_cast<std::uint32_t>(2*wide)+255)/256,count,256,concat_args);
            // One projection row per stream, so the output is a stream row.
            project(runtime.mtp_special_tensors[0],concatenated,fused,
                    count*hc_count,2*hidden_size,hidden_size);
            // hc_pre_rows without its inject, on the batch's own buffers.
            auto group_weights=runtime.device_tensors[layer.static_tensors[0]];
            void*group_args[]={const_cast<std::uint64_t*>(&fused),&group_weights,
                const_cast<std::uint64_t*>(&group_normed),const_cast<int*>(&hc_count),
                const_cast<int*>(&hidden_size),const_cast<float*>(&epsilon)};
            launch("qwen4_group_rms_rows",hc_count,count,256,group_args);
            project(layer.hc_attn_down,group_normed,hc_low_base,count,
                    static_cast<int>(wide),hc_low_rank);
            float divisor=static_cast<float>(hc_count);
            int silu_count=count*hc_low_rank;
            void*silu_args[]={const_cast<std::uint64_t*>(&hc_low_base),&silu_count,&divisor};
            launch("qwen4_silu_scale",
                   (static_cast<std::uint32_t>(silu_count)+255)/256,1,256,silu_args);
            project(layer.hc_attn_up,hc_low_base,mixed,count,hc_low_rank,
                    static_cast<int>(wide));
            void*mix_args[]={const_cast<std::uint64_t*>(&group_normed),
                const_cast<std::uint64_t*>(&mixed),&block_input,
                const_cast<int*>(&hc_count),const_cast<int*>(&hidden_size)};
            launch("qwen4_hc_mix_rows",
                   (static_cast<std::uint32_t>(hidden_size)+255)/256,count,256,mix_args);
            project(layer.static_tensors[2],block_input,keys,count,hidden_size,kv_size);
            project(layer.static_tensors[3],block_input,values,count,hidden_size,kv_size);
            auto key_norm=runtime.device_tensors[layer.static_tensors[6]];
            for(int row=0;row<count;row+=rope_rows?count:1){
                const int span=rope_rows?count:1;
                const auto offset=static_cast<std::uint64_t>(row)*kv_size*sizeof(float);
                auto key=keys+offset,turned=rotated+offset;
                auto rope=qwen_rope_args(runtime,runtime.image_spans,
                    runtime.mtp_cache_tokens+static_cast<std::uint64_t>(row));
                void*key_args[]={&key,&key_norm,&turned,const_cast<int*>(&kv_heads),
                    const_cast<int*>(&head_dim),const_cast<int*>(&rotary),&rope.t,
                    const_cast<float*>(&theta),const_cast<float*>(&epsilon),
                    QWEN_MROPE_TAIL(rope),&kv_size,&kv_size};
                launch("qwen_attention_key_mrope_rows",kv_heads,span,256,key_args);
            }
            auto cache_keys=runtime.state+layer.state_first;
            auto cache_values=runtime.state+layer.state_second;
            int position=static_cast<int>(runtime.mtp_cache_tokens);
            int capacity=static_cast<int>(runtime.options.context_limit);
            void*key_store_args[]={&rotated,&cache_keys,const_cast<int*>(&kv_heads),
                const_cast<int*>(&head_dim),&position,&capacity,&kv_size};
            launch((std::string(kv_store_kernel(runtime.options.cache_type_k,true))+"_rows").c_str(),
                   kv_heads,count,256,key_store_args);
            void*value_store_args[]={&values,&cache_values,const_cast<int*>(&kv_heads),
                const_cast<int*>(&head_dim),&position,&capacity,&kv_size};
            launch((std::string(kv_store_kernel(runtime.options.cache_type_v,false))+"_rows").c_str(),
                   kv_heads,count,256,value_store_args);
            runtime.mtp_cache_tokens+=static_cast<std::uint64_t>(count);
            begin+=count;
        }
        rows=total_rows;q8_cached_input=0;q8_cached_width=0;
    };
    if(preserve_mtp_prompt_hidden){
        if(runtime.qwen4exp)append_draft_rows();
        else{
            auto destination=mtp_prompt_hidden+
                static_cast<std::uint64_t>(handover_width)*sizeof(float);
            int elements=rows*handover_width;
            void*copy_rows_args[]={const_cast<std::uint64_t*>(&handover_base),
                                   &destination,&elements};
            launch("qwen_copy_vector",(elements+255)/256,1,256,copy_rows_args);
        }
        auto last_hidden=handover_base+
            static_cast<std::uint64_t>(rows-1)*handover_width*sizeof(float);
        auto target_hidden=runtime.state+runtime.mtp_target_hidden_offset;
        void*copy_last_args[]={&last_hidden,&target_hidden,
                              const_cast<int*>(&handover_width)};
        launch("qwen_copy_vector",(handover_width+255)/256,1,256,copy_last_args);
        runtime.mtp_has_target_hidden=true;
    }
    if(final_hidden)*final_hidden=handover_base;
}

void qwen_verify_target_rows(
    FlyweightV2QwenRuntime& runtime, const std::uint32_t* input_tokens,
    int rows, std::uint32_t* output_tokens, std::uint64_t* final_hidden
) {
    if(rows>9)throw std::runtime_error("native MTP verifier batch is unsupported");
    // Slots the previous pass admitted through the staging ring are read by
    // this pass's kernels: order them behind those uploads.
    if(runtime.verify_admit_pending){
        if(flyweight_gpu_stream_wait_event(runtime.stream,runtime.verify_admit_event)!=0)
            throw std::runtime_error("native MTP verify admission fence failed");
        runtime.verify_admit_pending=false;
        std::fill(runtime.verify_admit_inflight.begin(),runtime.verify_admit_inflight.end(),0);
    }
    qwen_route_prior_refresh(runtime);
    qwen_forward_rows(runtime,input_tokens,rows,output_tokens,final_hidden);
    if(runtime.verify_admit_pending&&
       flyweight_gpu_event_record(runtime.verify_admit_event,runtime.prefetch_stream)!=0)
        throw std::runtime_error("native MTP verify admission event failed");
}

// Chunked prompt prefill: advance the recurrent/KV state over a whole chunk
// of prompt tokens without computing logits for any of them.
void qwen_prefill_rows(
    FlyweightV2QwenRuntime& runtime, const std::uint32_t* tokens, int rows
) {
    // Gemma 4 has its own layer-synchronous chunk driver (and no MTP), with
    // the same bookkeeping contract as the tail below.
    if(runtime.gemma4){gemma4_prefill_rows(runtime,tokens,rows);return;}
    const auto started=std::chrono::steady_clock::now();
    const bool had_mtp_target_hidden=runtime.mtp_has_target_hidden;
    qwen_elastic_reserve(runtime,
        std::max(runtime.position,runtime.mtp_cache_tokens)+static_cast<std::uint64_t>(rows));
    const bool lend_rows=runtime.prefill_lend&&runtime.prefill_lend_slots&&
        rows>static_cast<int>(runtime.base_rows_capacity);
    const QwenPrefillLend lend(runtime,
        lend_rows||(runtime.prefill_stream_lent&&runtime.stream_lend_small_slots),
        !lend_rows?QwenLendKind::stream
        // A chunk the ordinary stream scratch cannot hold is wide whatever the
        // minimum: a checkpoint target may have cut it below that.
        :qwen_wide_chunk_fits(runtime,runtime.position)&&
            (rows>=static_cast<int>(runtime.wide_chunk_min_rows)||
             rows>static_cast<int>(runtime.prefill_stream_scratch_rows))
            ?QwenLendKind::wide:QwenLendKind::rows);
    qwen_forward_rows(runtime,tokens,rows,nullptr,nullptr);
    // qwen4exp built its pairs inside the forward (append_draft_rows).
    if(runtime.options.mtp_drafts&&!runtime.qwen4exp){
        // Only qwen4exp lends, so these rows sit in the base workspace.
        const auto preserved=
            runtime.rows_workspace_layout.mtp_prompt_hidden.address(runtime.workspace);
        const int hidden=static_cast<int>(runtime.model->config.hidden_size);
        for(int row=had_mtp_target_hidden?0:1;row<rows;++row)
            qwen_mtp_append_pair(
                runtime,tokens[row],preserved+
                    static_cast<std::uint64_t>(row)*hidden*sizeof(float));
    }
    runtime.processed_tokens.insert(runtime.processed_tokens.end(),tokens,tokens+rows);
    runtime.position+=static_cast<std::uint64_t>(rows);
    runtime.decode_calls+=static_cast<std::uint64_t>(rows);
    runtime.decode_nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
    ++runtime.prefill_calls;
    runtime.prefill_tokens+=static_cast<std::uint64_t>(rows);
    runtime.prefill_nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-started).count();
}
