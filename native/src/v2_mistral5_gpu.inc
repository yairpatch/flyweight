// Mistral 5 ("NemoChonk") on the device. Included by v2_mistral5.inc.
//
// Everything but the routed experts lives in device memory: the dense weights
// (BF16 checkpoints are stored as Q8_0, except the routers), the sequences'
// recurrent state and attention caches, and the activations of one chunk. What
// is left over is a cache of routed experts.
//
// An expert a chunk needs is then in one of three places:
//   resident   its slot runs on the device straight away;
//   streamed   enough of the chunk's tokens chose it that copying it over costs
//              less than computing it here: it goes through a ring of staging
//              buffers and spare slots, and may stay;
//   host       HostExperts computes it, and only the sum crosses the bus.
// Which one is a function of the routes alone, never of timing, so the same
// requests give the same tokens.
//
// The router reads the residual lanes from before the block's mixer, so its
// answer is on its way to the host while the device is still busy with the
// mixer and the shared expert.

#include "v2_mistral5_vision.inc"

namespace flyweight::v2::mistral5 {

class DeviceForward {
public:
    static std::unique_ptr<DeviceForward> create(
        const Weights& weights, const FlyweightV2Mistral5Options& options,
        std::uint32_t capacity, std::uint32_t slots, std::string& reason) {
        // Emulating the kernels is a test of them, not a way to run a model.
        if (flyweight_backend_is_cpu() && options.device_mode != FLYWEIGHT_V2_MISTRAL5_DEVICE)
            return nullptr;
        reason = unsupported(weights);
        if (!reason.empty()) return nullptr;
        for (const auto type : {options.cache_type_k, options.cache_type_v}) {
            if (type < kCacheF32 || type > kCacheTurbo4)
                throw std::runtime_error("mistral5 keeps its attention cache in f32, f16, bf16, "
                                         "q8_0, turbo3 or turbo4");
            // A turbo row rotates whole heads (TURBO_MAX_DIM in the Qwen corpus).
            const auto dim = weights.geometry.head_dim;
            if (type >= kCacheTurbo3 && (dim < 32 || dim > 512 || (dim & (dim - 1)) != 0))
                throw std::runtime_error("a turbo3/turbo4 attention cache needs a head size that "
                                         "is a power of two from 32 to 512, not " +
                                         std::to_string(dim));
        }
        if (!flyweight_gpu_available() || flyweight_gpu_init(options.device) != 0) {
            reason = "no usable GPU";
            return nullptr;
        }
        std::unique_ptr<DeviceForward> device(new DeviceForward(weights, options, capacity));
        try {
            device->prepare(options, slots);
        } catch (const std::exception& error) {
            reason = error.what();
            return nullptr;
        }
        return device;
    }

    ~DeviceForward() {
        stop_rescue();
        if (route_trace_) std::fclose(route_trace_);
        if (stream_) flyweight_gpu_stream_sync(stream_);
        if (copy_stream_) flyweight_gpu_stream_sync(copy_stream_);
        if (expert_stream_) flyweight_gpu_stream_sync(expert_stream_);
        for (const auto graph : graphs_)
            if (graph && graph != kNoGraph) flyweight_gpu_graph_destroy(graph);
        for (const auto graph : bell_.graphs)
            if (graph && graph != kNoGraph) flyweight_gpu_graph_destroy(graph);
        for (const auto event : events_) flyweight_gpu_event_destroy(event);
        for (const auto pointer : device_memory_) flyweight_gpu_free(pointer);
        for (const auto pointer : segments_) flyweight_gpu_free(pointer);
        for (auto* pointer : host_memory_) flyweight_gpu_host_free(pointer);
        if (stream_) flyweight_gpu_stream_destroy(stream_);
        if (copy_stream_) flyweight_gpu_stream_destroy(copy_stream_);
        if (expert_stream_) flyweight_gpu_stream_destroy(expert_stream_);
    }
    DeviceForward(const DeviceForward&) = delete;
    DeviceForward& operator=(const DeviceForward&) = delete;

    std::uint32_t position(std::uint32_t slot) const { return sequences_[slot].position; }

    // Two tokens of which the second is a guess: `logits` takes both rows, and
    // take_back() undoes the second until anything else touches the runtime.
    bool pairs() const { return bell_.on && kept_; }
    void run_pair(std::uint32_t slot, const std::uint32_t* tokens, float* logits) {
        if (!pairs()) throw std::runtime_error("mistral5 cannot check a guess on this device");
        const auto vocab = static_cast<std::size_t>(w_.geometry.vocab);
        mind_budget(true);
        if (lent_slots_) throw std::runtime_error("mistral5 cannot check a guess while it reads a prompt");
        pair_slot_ = -1;
        first_logits_ = logits;
        try {
            forward(sequences_[slot], tokens, 2, logits + vocab, {}, 0);
        } catch (...) {
            first_logits_ = nullptr;
            throw;
        }
        first_logits_ = nullptr;
        pair_slot_ = static_cast<int>(slot);
    }
    bool drafts() const { return draft_.on && pairs(); }
    // The likeliest token after `token`, which is to follow this sequence's
    // last one, and its probability.
    void guess(std::uint32_t slot, std::uint32_t token, std::uint32_t& next, float& probability) {
        if (!drafts()) throw std::runtime_error("mistral5 has no draft block to guess with");
        auto& sequence = sequences_[slot];
        if (!sequence.held) throw std::runtime_error("mistral5 can guess once after each evaluation");
        try {
            queue_guess(sequence, token);
        } catch (...) {
            release_bell();
            throw;
        }
        next = *reinterpret_cast<const std::uint32_t*>(draft_.picked);
        probability = *reinterpret_cast<const float*>(draft_.picked + 4);
    }
    void take_back(std::uint32_t slot) {
        if (pair_slot_ != static_cast<int>(slot))
            throw std::runtime_error("mistral5 has no guess to take back");
        pair_slot_ = -1;
        auto& sequence = sequences_[slot];
        // The attention caches need nothing: the next token overwrites its row.
        if (recurrent_bytes_)
            check(flyweight_gpu_copy_device(sequence.recurrent, kept_, recurrent_bytes_, stream_), "take back a guess");
        sequence.position -= 1;
        if (sequence.held) --sequence.held;
    }

    void reset(std::uint32_t slot) {
        pair_slot_ = -1;
        auto& sequence = sequences_[slot];
        sequence.position = 0;
        sequence.held = 0;
        if (recurrent_bytes_)  // the driver refuses to clear nothing
            check(flyweight_gpu_memset(sequence.recurrent, 0, recurrent_bytes_, stream_), "clear state");
    }

    void run(std::uint32_t slot, const std::uint32_t* tokens, int count, float* logits,
             const Embedded& embedded = {}) {
        mind_budget(true);
        pair_slot_ = -1;
        if (lend_max_ && count > base_chunk_) {
            const int rows = std::min(lend_max_, (count + kMicro - 1) / kMicro * kMicro);
            lend(rows);
            struct GiveBack {
                DeviceForward& self;
                ~GiveBack() {
                    try { self.give_back(); } catch (...) {}
                }
            } give_back_after{*this};
            for (int at = 0; at < count; at += rows) {
                if (at) mind_budget(false);
                const int take = std::min(rows, count - at);
                forward(sequences_[slot], tokens + at, take, at + take == count ? logits : nullptr,
                        embedded, static_cast<std::uint32_t>(at));
            }
            // Before the lent slots are filled again, which goes by score.
            if (logits) rank_for_reply();
            give_back();
            if (logits) load_for_reply();
            return;
        }
        for (int at = 0; at < count; at += chunk_) {
            if (at) mind_budget(false);
            const int take = std::min(chunk_, count - at);
            forward(sequences_[slot], tokens + at, take, at + take == count ? logits : nullptr,
                    embedded, static_cast<std::uint32_t>(at));
        }
        if (logits && count > 1) {
            rank_for_reply();
            load_for_reply();
        }
    }

    // position | recurrent state | each attention block's filled rows.
    std::uint64_t state_size(std::uint32_t slot) const {
        return state_bytes(sequences_[slot].position);
    }
    void save_state(std::uint32_t slot, std::uint8_t* out) {
        const auto& sequence = sequences_[slot];
        const std::uint64_t position = sequence.position;
        std::memcpy(out, &position, 8);
        out += 8;
        if (draft_.on) {
            std::memcpy(out, &sequence.held, 4);
            std::memcpy(out + 4, &sequence.held_token, 4);
            out += 8;
        }
        each_region(sequence, sequence.position, [&](std::uint64_t pointer, std::uint64_t bytes) {
            if (bytes) check(flyweight_gpu_download(out, pointer, bytes, stream_), "save state");
            out += bytes;
        });
        check(flyweight_gpu_stream_sync(stream_), "save state");
    }
    void load_state(std::uint32_t slot, const std::uint8_t* in, std::uint64_t bytes) {
        pair_slot_ = -1;
        auto& sequence = sequences_[slot];
        std::uint64_t position = 0;
        std::memcpy(&position, in, 8);
        if (bytes != state_bytes(position))
            throw std::runtime_error("mistral5 state is truncated or does not match this model");
        in += 8;
        if (draft_.on) {
            std::memcpy(&sequence.held, in, 4);
            std::memcpy(&sequence.held_token, in + 4, 4);
            in += 8;
        }
        each_region(sequence, position, [&](std::uint64_t pointer, std::uint64_t size) {
            if (size) check(flyweight_gpu_upload(pointer, in, size, stream_), "restore state");
            in += size;
        });
        check(flyweight_gpu_stream_sync(stream_), "restore state");
        sequence.position = static_cast<std::uint32_t>(position);
    }

    void encode_image(const float* pixels, int height, int width, float* rows) {
        if (!vision_) throw std::runtime_error("this mistral5 runtime was created without the vision tower");
        vision_->encode(pixels, height, width, rows);
    }

    void stats(FlyweightV2Mistral5Stats& out) const {
        out.uses_gpu = 1;
        if (vision_) {
            out.image_max_tokens = vision_->max_tokens();
            out.vision_bytes = vision_->bytes();
        }
        out.chunk_tokens = static_cast<std::uint32_t>(lend_max_ ? lend_max_ : chunk_);
        out.expert_slots = live_slots();
        out.expert_total = static_cast<std::uint32_t>(expert_total_);
        out.dense_bytes = dense_bytes_;
        out.sequence_bytes = sequence_bytes_;
        out.expert_cache_bytes = static_cast<std::uint64_t>(live_slots()) * slot_bytes_;
        out.expert_hits = hits_;
        out.expert_misses = misses_;
        out.expert_uploads = uploads_;
    }

private:
    // Rows of one type and width, back to back: every projection of a block
    // that reads the same vector is one matrix, so it costs one launch.
    struct Stack {
        std::uint32_t type = 0;
        std::uint64_t data = 0;
        int inputs = 0, outputs = 0;
        // Q8_0 rows stored split (see q8_split_).
        bool split = false;
    };
    struct Piece { Matrix matrix; std::size_t rows; };
    struct Lanes { std::uint64_t read = 0, keep = 0, add = 0; };

    struct DeviceBlock {
        Lanes mixer_lanes, feed_lanes;
        std::uint64_t mixer_norm = 0, feed_norm = 0;
        Stack mixer_in, mixer_out;
        std::uint64_t taps = 0, rates = 0, gain = 0;                  // delta
        Stack index_query;                                           // attention
        std::uint64_t index_q_norm = 0, index_q_bias = 0, index_k_norm = 0, index_k_bias = 0;
        Stack up, down;
        std::uint64_t shortcut_read = 0, shortcut_norm = 0, router_bias = 0, latent_norm = 0;
        Stack router, latent_down, latent_up;
        int expert_layer = -1;
    };
    struct BlockCache {
        std::uint64_t delta = 0, history = 0, keys = 0, values = 0, index_keys = 0;
        std::uint64_t kept = 0;     // the delta state's offset in its arena
    };
    struct Sequence {
        std::uint32_t position = 0;
        std::uint64_t recurrent = 0;
        std::vector<BlockCache> blocks;
        // The draft block's cache, and the final hidden states (at most two)
        // of the last tokens, which it reads once the token after is known.
        BlockCache draft;
        std::uint64_t held_rows = 0;
        std::uint32_t held = 0, held_token = 0;     // the token between two rows
    };
    // The recurrent state behind the first of two tokens (run_pair), laid out
    // like a sequence's; the sequence it belongs to; where its logits go.
    std::uint64_t kept_ = 0;
    int pair_slot_ = -1;
    // The draft block (Weights::draft), when a file with one is attached.
    struct Draft {
        bool on = false;
        DeviceBlock block;
        Stack proj;
        std::uint64_t embed_norm = 0, hidden_norm = 0, out_norm = 0, unit = 0;
        std::uint64_t embedding = 0, input = 0, x = 0, table = 0;   // a micro-batch's rows
        std::uint64_t parts = 0;
        int words = 0;      // it guesses among the first ones: common words come first
        float* stage = nullptr;                                     // two embeddings
        std::uint8_t* picked = nullptr;                             // mapped: token, probability
        std::uint64_t picked_at = 0;
    } draft_;
    float* first_logits_ = nullptr;
    std::uint32_t last_token_ = 0;
    // A staging buffer and the spare expert slot it uploads into.
    struct RingEntry {
        std::uint8_t* stage = nullptr;
        std::uint64_t uploaded = 0, drained = 0;
        int slot = -1;
        bool upload_recorded = false, drain_recorded = false;
    };
    // The routes of one expert: `begin`, `count` index route_order_.
    struct Work { int expert, begin, count; };

    const Weights& w_;
    const std::uint32_t capacity_;
    // The attention cache's types, as cache type codes; the index keys are
    // stored as the keys are, or as Q8_0 beside turbo keys.
    const std::int32_t key_type_, value_type_, index_type_;
    int chunk_ = 0, micro_ = 0, query_rows_ = 0;
    // Lending: the chunk buffers live in base_region_ for base_chunk_ rows;
    // a longer read carves them for up to lend_max_ rows out of the expert
    // arena's last lent_slots_ slots instead, and gives them back after.
    int base_chunk_ = 0, lend_max_ = 0, lent_slots_ = 0;
    std::uint64_t base_region_ = 0;
    int max_inputs_ = 0, raw_width_ = 0;
    bool tensor_cores_ = false, vision_tensor_cores_ = false;
    std::uint64_t stream_ = 0, copy_stream_ = 0, routed_event_ = 0;
    // The routed experts run on a stream of their own: they read the latents
    // routing left, not the mixer's output, so a layer's uploads and expert
    // kernels proceed while its mixer and shared expert still occupy stream_,
    // which only waits for them before combining.
    std::uint64_t expert_stream_ = 0, experts_ready_ = 0, experts_done_ = 0;
    // Where launch() queues work: stream_, or expert_stream_ inside
    // OnExpertStream.
    mutable std::uint64_t launch_stream_ = 0;
    std::vector<std::uint64_t> device_memory_, events_;
    std::vector<void*> host_memory_;
    std::vector<DeviceBlock> blocks_;
    // The layers whose experts the device can run and cache; the others' run
    // on the host. `expert_total_` counts the experts of both.
    std::vector<const ExpertLayer*> expert_layers_;
    std::size_t expert_total_ = 0, host_layers_ = 0;
    std::vector<Sequence> sequences_;
    Stack output_;
    std::uint64_t readout_ = 0, output_norm_ = 0;
    std::uint64_t dense_bytes_ = 0, sequence_bytes_ = 0, recurrent_bytes_ = 0;

    // Device scratch, sized for a chunk of T tokens or a micro-batch of M.
    std::uint64_t lanes_ = 0;                                    // T
    std::uint64_t input_ = 0, update_ = 0, second_ = 0;          // M x hidden
    std::uint64_t raw_ = 0, convolved_ = 0, mixed_ = 0, hidden_ = 0;   // M
    // The chunked delta product (see mistral5_delta_expand): M x updates
    // steps in the WY kernels' layout, their intermediates, and a padded
    // state. wy_constants_ holds Qwen's per-head decay factor and bias, -1
    // and 0. Off (wy_ false) the sequential kernel walks the tokens.
    bool wy_ = false, attention_mma_ = false;
    int wy_min_rows_ = 32;
    std::uint64_t wy_rows_ = 0, wy_beta_logits_ = 0, wy_decay_logits_ = 0, wy_attn_ = 0, wy_pmat_ = 0;
    std::uint64_t wy_gcum_ = 0, wy_beta_ = 0, wy_qinv_ = 0, wy_kinv_ = 0, wy_w_ = 0, wy_u_ = 0;
    std::uint64_t wy_core_ = 0, wy_state_ = 0, wy_constants_ = 0;
    std::uint64_t q8_ = 0, q8_scales_ = 0;                       // M
    std::uint64_t index_queries_ = 0, scores_ = 0, selected_ = 0, attention_logits_ = 0;
    std::uint64_t attention_parts_ = 0;                          // kValueSplits x one row's heads
    int multiprocessors_ = 0;
    std::uint64_t router_logits_ = 0, sums_ = 0;                 // M
    std::uint64_t ids_ = 0, weights_ = 0, latents_ = 0, partial_ = 0;   // T
    std::uint64_t expert_hidden_ = 0, host_sums_ = 0, mask_ = 0, tables_ = 0;
    // The tensor-core expert path's Q8 activations: the chunk's latents, and
    // the hidden rows of one batch of route slots.
    std::uint64_t latent_q8_ = 0, latent_q8_scales_ = 0, hidden_q8_ = 0, hidden_q8_scales_ = 0;
    std::uint64_t logits_ = 0;
    // Their pinned counterparts on the host.
    float* stage_embedding_ = nullptr;
    std::int32_t* stage_ids_ = nullptr;
    float* stage_weights_ = nullptr;
    float* stage_latents_ = nullptr;
    float* stage_sums_ = nullptr;
    float* stage_logits_ = nullptr;
    std::uint8_t* stage_mask_ = nullptr;
    std::uint8_t* stage_tables_ = nullptr;
    std::uint64_t table_bytes_ = 0, table_used_ = 0;

    // Routed experts.
    bool device_experts_ = false, expert_mmq_ = false;
    // The batched experts on the block-scaled tensor cores (MXFP8 activations;
    // sm_120a): FLYWEIGHT_MISTRAL5_EXPERT_MX=0 keeps the int8 MMQ. Only a
    // layer whose two matrices are both MXFP4 takes it (mx_layer).
    bool expert_mx_ = false;
    // q80_q8_gemm for the Q8_0 products of chunks; FLYWEIGHT_MISTRAL5_Q80_GEMM=0
    // keeps q80_q8_mmq. Its dynamic shared memory: two stages of a 128-row
    // weight window, 128 activation rows and their scales.
    bool q80_gemm_ = false;
    static constexpr std::uint32_t kQ80GemmShared = 2u * (128u * 144u + 128u * 144u + 128u * 8u);
    // Q8_0 stacks stored split -- each row's quants, then its scales, at the
    // same stride -- for q80_q8_gemm_split, which loads a weight fragment with
    // one ldmatrix (about 12% less GEMM time, bit-identical). Only where that
    // GEMM runs; the decode matvecs have split forms. Its stages also carry
    // the weight scales. FLYWEIGHT_MISTRAL5_Q8_SPLIT=0 keeps Q8_0 blocks.
    bool q8_split_ = false;
    static constexpr std::uint32_t kQ80GemmSplitShared = kQ80GemmShared + 2u * 128u * 8u;
    int batch_routes_ = 0, host_routes_ = 16;
    // The same for layers with an IQ matrix, which cost the host more to
    // unpack and are smaller to send.
    int iq_host_routes_ = 4;
    std::uint64_t arena_ = 0, slot_bytes_ = 0, down_offset_ = 0;
    std::uint32_t cache_slots_ = 0;
    // Yielding, where the system budgets video memory (Windows): the first
    // yield_slots_ slots are not in the arena but in segments of
    // segment_slots_, allocated one by one, so that some can go back when the
    // budget falls below what this process holds. The last yielded_ segments
    // are gone (0 in segments_) and their slots are in no list.
    std::vector<std::uint64_t> segments_;
    int segment_slots_ = 0, yield_slots_ = 0, yielded_ = 0;
    double budget_checked_ = 0.0, calm_since_ = 0.0, check_seconds_ = 0.25, calm_seconds_ = 10.0;
    bool over_budget_reported_ = false;
    std::uint64_t segment_bytes_ = 128ull << 20;
    // Stay this far under the budget when giving memory back, and take it
    // again only with this much to spare: the budget wanders by ~100 MiB.
    static constexpr std::uint64_t kYieldMargin = 64ull << 20, kGrowMargin = 512ull << 20;
    std::vector<int> slot_of_;             // expert key -> slot, or -1
    std::vector<int> resident_;            // the keys that have one
    std::vector<int> resident_at_;         // key -> its place in resident_
    std::vector<int> free_slots_;
    std::vector<std::uint64_t> pending_;   // slot -> upload to wait for, or 0
    std::vector<double> score_;
    double tick_ = 1.0;
    // What rank_for_reply goes by, by expert key: the uses of decoded tokens,
    // counted like score_ in units that grow (reply_tick_), and those of the
    // prompt being read and of its last kTailRows tokens.
    std::vector<double> reply_uses_;
    double reply_tick_ = 1.0, reply_words_ = 0.0;
    std::vector<float> prompt_uses_, tail_uses_;
    std::uint64_t prompt_rows_ = 0, tail_rows_ = 0;
    bool reply_rank_ = true, ranked_ = false;
    std::vector<RingEntry> ring_;
    std::size_t ring_next_ = 0;
    HostExperts host_experts_;
    std::vector<int> route_count_, route_order_;
    std::vector<Work> resident_work_, stream_work_, host_work_;
    std::uint64_t hits_ = 0, misses_ = 0, uploads_ = 0;
    // FLYWEIGHT_MISTRAL5_TIMING=1: where the host spends a forward of 32 rows or
    // more, on stderr. Seconds waiting for routes, staging experts, waiting for
    // ring entries, computing experts, and the whole forward.
    struct Timing {
        bool on = false;
        double routes = 0, stage = 0, ring = 0, host = 0;
        std::uint64_t uploads = 0;
    } timing_;
    // The same for one-row forwards, summed over 128 of them: the whole
    // token, waiting for routes, computing experts, and waiting for the
    // logits; the rest is the host queueing kernels.
    struct StepTiming {
        int tokens = 0;
        double total = 0, routes = 0, host = 0, tail = 0, stage = 0;
        std::uint64_t hits = 0, misses = 0, uploads = 0;
    } steps_;
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    std::unique_ptr<VisionTower> vision_;
    std::FILE* route_trace_ = [] {
        const char* path = std::getenv("FLYWEIGHT_MISTRAL5_ROUTE_TRACE");
        return path && *path ? std::fopen(path, "wb") : nullptr;
    }();

    // A one-row forward queues the same kernels with the same arguments
    // every token, but for attention, which depends on the position, and the
    // routed experts, which depend on the routes. Each block's runs of them
    // are captured as CUDA graphs on first use and replayed: one call to the
    // driver in place of four to eleven, which is where a token's host time
    // goes on Windows (WDDM), at 8-12 us a launch. Per sequence, as a graph
    // holds the addresses of its state. FLYWEIGHT_MISTRAL5_GRAPHS=0 queues
    // every kernel itself.
    enum Segment { kRouting, kMixerFeed, kCombine, kCombineHost, kSegments };
    static constexpr std::uint64_t kNoGraph = ~0ull;
    bool graphs_on_ = true;
    std::vector<std::uint64_t> graphs_;   // 0 not captured yet, kNoGraph cannot be

    // As in flyweight_v2.h.
    static constexpr std::int32_t kCacheF32 = 0, kCacheF16 = 1, kCacheBF16 = 2, kCacheQ8 = 3,
                                  kCacheTurbo3 = 4, kCacheTurbo4 = 5;
    static constexpr int kMicro = 512;
    static constexpr std::uint32_t kMaxChunk = 16384;
    // The most pieces a few query rows' attention values are split into.
    static constexpr int kValueSplits = 32;
    static constexpr int kRing = 32, kRingBatch = 8;
    // Route slots per tile of the tensor-core expert kernel (MISTRAL5_MMQ_SLOTS).
    static constexpr int kMmqSlots = 32;
    // MUST match MISTRAL5_MX_STAGES, _A_PITCH and _B_PITCH in the kernels.
    static constexpr std::uint32_t kMxStages = 3, kMxAPitch = 144, kMxBPitch = 80;
    // A launch's tiles may be wider (mistral5_expert_mmq64, _mmq128): more
    // routes per read of an expert's weights. 0 picks by the routes per
    // expert; FLYWEIGHT_MISTRAL5_MMQ_SLOTS=32, 64 or 128 fixes it.
    int mmq_width_ = 0;
    // Up to this many rows, dense products read their weights once through
    // the one-row kernels' arithmetic (FLYWEIGHT_MISTRAL5_FEW_ROWS).
    int few_rows_ = 8;
    // fp32 products (the router) of chunks take mistral5_f32_gemm
    // (FLYWEIGHT_MISTRAL5_F32_GEMM=0 keeps f32_matmul_tiled64).
    bool f32_gemm_ = true;
    // Tokens after which an expert's past use counts half.
    static constexpr double kHalfLife = 1024.0;
    // Copying an expert over costs about as much host memory traffic as
    // computing it for a few tokens: a newcomer has to be ahead by that many.
    static constexpr double kAdmitMargin = 4.0;
    static constexpr int kAdmitPerChunk = 8;
    // Ranking for a reply: prompts of fewer tokens leave the cache alone.
    static constexpr int kRankRows = 64, kTailRows = 16;
    static constexpr double kReplyHalfLife = 1000.0, kTailWeight = 0.3, kPromptWeight = 0.2;
    // The uses a token an expert has to be ahead by to be swapped in, and how
    // many tokens of use the ranking stands for beside the reply's own: as many
    // as make that lead kAdmitMargin uses, or decoding would admit at once
    // what the swap has just left out.
    static constexpr double kSwapMargin = 0.05, kRankedWords = kAdmitMargin / kSwapMargin;

    DeviceForward(const Weights& weights, const FlyweightV2Mistral5Options& options,
                  std::uint32_t capacity)
        : w_(weights), capacity_(capacity), key_type_(options.cache_type_k),
          value_type_(options.cache_type_v),
          index_type_(options.cache_type_k >= kCacheTurbo3 ? kCacheQ8 : options.cache_type_k) {}

    static const char* type_name(std::int32_t type) {
        static const char* const names[] = {"f32", "f16", "bf16", "q8_0", "turbo3", "turbo4"};
        return names[type];
    }
    static bool turbo(std::int32_t type) { return type >= kCacheTurbo3; }

    static void check(int status, const char* what) {
        if (status != 0)
            throw std::runtime_error(std::string("mistral5 GPU error: ") + what + " (" +
                                     std::to_string(status) + ")");
    }

    static std::string unsupported(const Weights& weights) {
        const auto& g = weights.geometry;
        if (g.delta.key_dim > 128 || g.delta.key_dim % 4 || g.delta.value_dim > 64 ||
            g.delta.updates > 4)
            return "its recurrent heads are wider than the GPU kernels allow";
        if (g.heads && (!g.index_heads || g.index_heads > 4 || !g.index_top_k ||
                        g.heads % g.kv_heads))
            return "its attention layout has no GPU kernel";
        for (const auto& block : weights.blocks)
            if (block.layout.feed == Feed::experts &&
                (block.experts.count > 1024 || block.experts.used > 64))
                return "it has more experts than the GPU router handles";
        return "";
    }

    // --- Memory ---------------------------------------------------------------

    std::uint64_t alloc(std::uint64_t bytes) {
        std::uint64_t pointer = 0;
        if (flyweight_gpu_alloc(std::max<std::uint64_t>(bytes, 16), &pointer) != 0 || !pointer)
            throw std::runtime_error("the GPU is out of memory (" +
                                     std::to_string(bytes >> 20) + " MiB more needed)");
        device_memory_.push_back(pointer);
        return pointer;
    }
    template <typename T> T* alloc_host(std::uint64_t count) {
        void* pointer = nullptr;
        if (flyweight_gpu_host_alloc(std::max<std::uint64_t>(count * sizeof(T), 16), &pointer) != 0 ||
            !pointer)
            throw std::runtime_error("cannot allocate pinned host memory");
        host_memory_.push_back(pointer);
        return static_cast<T*>(pointer);
    }
    std::uint64_t create_event() {
        std::uint64_t event = 0;
        check(flyweight_gpu_event_create(&event), "create event");
        events_.push_back(event);
        return event;
    }
    static std::uint64_t align(std::uint64_t bytes) { return (bytes + 255) & ~std::uint64_t{255}; }

    // What a stack is stored as. Q8_0 halves a BF16 matrix for an error well
    // under the one its own rounding already carries; `exact` opts out.
    static std::uint32_t stored_type(const std::vector<Piece>& pieces, int inputs, bool exact) {
        const auto type = pieces.front().matrix.type;
        for (const auto& piece : pieces)
            if (piece.matrix.type != type) return inputs % 32 == 0 ? 8u : 0u;
        if (type == 30 && !exact && inputs % 32 == 0 && !keep_float()) return 8;
        if (type == 0 || type == 1 || type == 30 || flyweight::v2::qwen_format(type)) return type;
        return inputs % 32 == 0 ? 8u : 0u;
    }
    static bool keep_float() {
        const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_DENSE_FLOAT");
        return setting && setting[0] == '1';
    }
    static std::uint64_t stack_bytes(const std::vector<Piece>& pieces, int inputs, bool exact) {
        std::uint64_t rows = 0;
        for (const auto& piece : pieces) rows += piece.rows;
        return rows * row_bytes(stored_type(pieces, inputs, exact), inputs);
    }

    // Every weight matrix of the model in one place, so that measuring what it
    // needs and uploading it cannot disagree.
    template <typename F> void each_stack(F&& visit) {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const int n = static_cast<int>(g.hidden);
        for (std::size_t b = 0; b < w_.blocks.size(); ++b) {
            const auto& in = w_.blocks[b];
            auto& out = blocks_[b];
            const auto& m = in.mixer;
            if (in.layout.mixer == Mixer::delta) {
                visit(out.mixer_in, {{m.q, d.query_size()}, {m.k, d.key_size()},
                                     {m.v, d.value_size()}, {m.gate, d.output_size()},
                                     {m.beta, static_cast<std::size_t>(d.heads) * d.updates},
                                     {m.decay, d.heads}}, n, false);
                visit(out.mixer_out, {{m.out, g.hidden}}, static_cast<int>(d.output_size()), false);
            } else if (in.layout.mixer == Mixer::attention) {
                visit(out.mixer_in, {{m.q, g.query_size()}, {m.k, g.kv_size()}, {m.v, g.kv_size()},
                                     {m.index_k, g.index_dim}, {m.index_weights, g.index_heads}},
                      n, false);
                visit(out.index_query,
                      {{m.index_q, static_cast<std::size_t>(g.index_heads) * g.index_dim}}, n, false);
                visit(out.mixer_out, {{m.out, g.hidden}}, static_cast<int>(g.query_size()), false);
            }
            if (in.layout.feed == Feed::none) continue;
            visit(out.up, {{in.up, in.feed_hidden}}, n, false);
            visit(out.down, {{in.down, g.hidden}}, static_cast<int>(in.feed_hidden), false);
            if (in.layout.feed != Feed::experts) continue;
            // A routing decision is a comparison, so its logits keep the
            // precision the checkpoint gives them.
            visit(out.router, {{in.router, in.experts.count}}, n, true);
            visit(out.latent_down, {{in.latent_down, in.experts.latent}}, n, false);
            visit(out.latent_up, {{in.latent_up, g.hidden}}, static_cast<int>(in.experts.latent), false);
        }
        visit(output_, {{w_.output, g.vocab}}, n, false);
        if (!draft_.on) return;
        const auto& in = w_.draft.block;
        auto& out = draft_.block;
        const auto& m = in.mixer;
        visit(draft_.proj, {{w_.draft.proj, g.hidden}}, 2 * n, false);
        visit(out.mixer_in, {{m.q, g.query_size()}, {m.k, g.kv_size()}, {m.v, g.kv_size()},
                             {m.index_k, g.index_dim}, {m.index_weights, g.index_heads}}, n, false);
        visit(out.index_query, {{m.index_q, static_cast<std::size_t>(g.index_heads) * g.index_dim}}, n, false);
        visit(out.mixer_out, {{m.out, g.hidden}}, static_cast<int>(g.query_size()), false);
        visit(out.up, {{in.up, in.feed_hidden}}, n, false);
        visit(out.down, {{in.down, g.hidden}}, static_cast<int>(in.feed_hidden), false);
        visit(out.router, {{in.router, in.experts.count}}, n, true);
        visit(out.latent_down, {{in.latent_down, in.experts.latent}}, n, false);
        visit(out.latent_up, {{in.latent_up, g.hidden}}, static_cast<int>(in.experts.latent), false);
    }

    void upload_stack(Stack& stack, const std::vector<Piece>& pieces, int inputs, bool exact,
                      std::uint8_t* stage, std::uint64_t stage_bytes) {
        stack.type = stored_type(pieces, inputs, exact);
        stack.inputs = inputs;
        stack.split = stack.type == 8 && q8_split_ && inputs % 256 == 0;
        const auto bytes = stack_bytes(pieces, inputs, exact);
        stack.data = alloc(bytes);
        dense_bytes_ += bytes;
        const auto stride = row_bytes(stack.type, inputs);
        const auto batch = static_cast<std::int64_t>(stage_bytes / stride);
        if (!batch) throw std::runtime_error("mistral5 weight rows are too long to stage");
        std::uint64_t at = stack.data;
        for (const auto& piece : pieces) {
            stack.outputs += static_cast<int>(piece.rows);
            const auto* source = static_cast<const std::uint8_t*>(piece.matrix.data);
            const auto from = row_bytes(piece.matrix.type, inputs);
            const auto total = static_cast<std::int64_t>(piece.rows);
            for (std::int64_t first = 0; first < total; first += batch) {
                const auto rows = std::min(batch, total - first);
#ifdef _OPENMP
#pragma omp parallel num_threads(matvec_threads())
#endif
                {
                    std::vector<float> values(inputs);
                    std::vector<std::uint8_t> blocks(stack.split ? stride : 0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (std::int64_t r = 0; r < rows; ++r) {
                        const auto* row = source + (first + r) * from;
                        auto* out = stage + r * stride;
                        if (piece.matrix.type == stack.type) {
                            std::memcpy(out, row, stride);
                        } else {
                            row_decode(row, piece.matrix.type, inputs, values.data());
                            hf::pack_to(stack.type == 8 ? hf::Target::Q8_0 : hf::Target::F32,
                                        values.data(), inputs, out);
                        }
                        if (stack.split) {
                            std::memcpy(blocks.data(), out, stride);
                            for (int b = 0; b < inputs / 32; ++b) {
                                std::memcpy(out + b * 32, blocks.data() + b * 34 + 2, 32);
                                std::memcpy(out + inputs + b * 2, blocks.data() + b * 34, 2);
                            }
                        }
                    }
                }
                check(flyweight_gpu_upload_sync(at, stage, rows * stride), "upload weights");
                at += rows * stride;
            }
        }
    }

    // --- Setup ------------------------------------------------------------------

    void compile(std::int32_t device) {
        std::vector<std::string> storage;
#if !defined(_WIN32)
        for (const char* path : {"/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"}) {
            if (access((std::string(path) + "/cuda_fp16.h").c_str(), R_OK) != 0) continue;
            storage.push_back(std::string("-I") + path);
            if (access((std::string(path) + "/cccl/cub/config.cuh").c_str(), R_OK) == 0)
                storage.push_back(std::string("-I") + path + "/cccl");
        }
#endif
        std::vector<const char*> options;
        for (const auto& option : storage) options.push_back(option.c_str());
        std::array<char, 16384> log{};
        const std::string source = qwen_cuda_corpus() + mistral5_cuda_source;
        if (flyweight_gpu_compile(source.c_str(), options.data(),
                                  static_cast<std::int32_t>(options.size()), device, log.data(),
                                  static_cast<std::int32_t>(log.size())) != 0)
            throw std::runtime_error(std::string("kernel compilation failed: ") + log.data());
        // Resolve every kernel while this module is the current one: opening
        // another model later makes its own module current.
        for (const char* name : {
                 "mistral5_lane_init", "mistral5_lane_read", "mistral5_lane_write",
                 "mistral5_activate", "mistral5_layer_norm", "mistral5_delta_convolve",
                 "mistral5_delta_chunk", "mistral5_delta_expand", "mistral5_delta_state_copy",
                 "mistral5_delta_finish", "mistral5_delta_history", "qwen_delta_wy_scores",
                 "qwen_delta_wy_solve", "qwen_delta_state_pass",
                 "mistral5_attention_append", "mistral5_rotate_heads", "mistral5_index_scores", "mistral5_index_select",
                 "mistral5_attention_scores", "mistral5_attention_values", "mistral5_route",
                 "mistral5_expert_rows", "mistral5_expert_tile", "mistral5_expert_combine",
                 "mistral5_draft_input", "mistral5_draft_add", "qwen_logits_top_blocks", "qwen_logits_top_merge",
                 "mistral5_q8_matvec", "mistral5_q8_matvec_rows", "mistral5_q8_matvec_split",
                 "mistral5_q8_matvec_rows_split", "mistral5_f32_gemm", "mistral5_attention_reduce", "mistral5_expert_mmq",
                 "mistral5_expert_mmq64", "mistral5_expert_mmq128", "mistral5_attention_mma",
                 "mistral5_attention_merge",
                 "mistral5_activate_q8",
                 "f32_matmul_tiled64", "bf16_matmul_tiled64", "qwen_f16_matmul_rows",
                 "q8_matmul_tiled", "quantize_q8_blocks_rows"})
            if (!flyweight_gpu_kernel_available(name))
                throw std::runtime_error(std::string("kernel ") + name + " is missing");
    }

    // One position of an attention cache.
    static std::uint64_t cache_row(std::uint64_t size, std::int32_t type) {
        switch (type) {
        case kCacheF32: return size * 4;
        case kCacheQ8: return (size + 31) / 32 * 34;
        case kCacheTurbo3: return size / 32 * 14;    // whole heads of a multiple of 32
        case kCacheTurbo4: return size / 32 * 18;
        default: return size * 2;
        }
    }
    std::uint64_t key_row() const { return cache_row(w_.geometry.kv_size(), key_type_); }
    std::uint64_t value_row() const { return cache_row(w_.geometry.kv_size(), value_type_); }
    std::uint64_t index_row() const { return cache_row(w_.geometry.index_dim, index_type_); }

    std::uint64_t state_bytes(std::uint64_t position) const {
        std::uint64_t total = 8 + recurrent_bytes_;
        for (const auto& block : w_.blocks)
            if (block.layout.mixer == Mixer::attention)
                total += position * (key_row() + value_row() + index_row());
        if (draft_.on) total += 8 + position * (key_row() + value_row() + index_row()) + held_bytes();
        return total;
    }
    template <typename F>
    void each_region(const Sequence& sequence, std::uint64_t position, F&& visit) const {
        visit(sequence.recurrent, recurrent_bytes_);
        for (std::size_t b = 0; b < w_.blocks.size(); ++b) {
            if (w_.blocks[b].layout.mixer != Mixer::attention) continue;
            const auto& cache = sequence.blocks[b];
            visit(cache.keys, position * key_row());
            visit(cache.values, position * value_row());
            visit(cache.index_keys, position * index_row());
        }
        if (!draft_.on) return;
        visit(sequence.draft.keys, position * key_row());
        visit(sequence.draft.values, position * value_row());
        visit(sequence.draft.index_keys, position * index_row());
        visit(sequence.held_rows, held_bytes());
    }
    std::uint64_t held_bytes() const { return 2ull * w_.geometry.hidden * sizeof(float); }

    std::uint64_t delta_bytes() const { return w_.geometry.delta.state_size() * sizeof(float); }
    std::uint64_t history_bytes() const {
        const auto& g = w_.geometry;
        return (g.delta.query_size() + g.delta.key_size() + g.delta.value_size()) *
               g.conv_history() * sizeof(float);
    }

    // The scratch a chunk of `chunk` tokens needs. Assigns the pointers when
    // `commit` is set; only adds the sizes up otherwise.
    // The device buffers of a chunk of `chunk` rows: their size, and with
    // `commit` their addresses, each allocated, or carved in order from
    // `carve` (which re-carving with the same chunk reproduces exactly).
    std::uint64_t workspace(int chunk, bool commit, std::uint64_t carve = 0) {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const std::uint64_t T = chunk, M = std::min(chunk, kMicro), n = g.hidden, F = sizeof(float);
        std::uint64_t total = 0;
        const auto take = [&](std::uint64_t& pointer, std::uint64_t bytes) {
            bytes = align(std::max<std::uint64_t>(bytes, 256));
            if (commit) pointer = carve ? carve + total : alloc(bytes);
            total += bytes;
        };
        std::uint64_t raw = 0, convolved = 0, mixed = 0, wide = 0, inputs = n, experts = 0, used = 0, latent = 0, hidden = 0;
        bool attends = false;
        for (const auto& block : w_.blocks) {
            if (block.layout.mixer == Mixer::delta) {
                raw = std::max<std::uint64_t>(raw, d.query_size() + d.key_size() + d.value_size() +
                                              d.output_size() + d.heads * (d.updates + 1ull));
                convolved = d.query_size() + d.key_size() + d.value_size();
                mixed = std::max<std::uint64_t>(mixed, d.output_size());
            } else if (block.layout.mixer == Mixer::attention) {
                attends = true;
                raw = std::max<std::uint64_t>(raw, g.query_size() + 2 * g.kv_size() +
                                              g.index_dim + g.index_heads);
                mixed = std::max<std::uint64_t>(mixed, g.query_size());
            }
            wide = std::max<std::uint64_t>(wide, block.feed_hidden);
            if (block.layout.feed != Feed::experts) continue;
            experts = std::max<std::uint64_t>(experts, block.experts.count);
            used = std::max<std::uint64_t>(used, block.experts.used);
            latent = std::max<std::uint64_t>(latent, block.experts.latent);
            hidden = std::max<std::uint64_t>(hidden, block.experts.hidden);
        }
        if (draft_.on) {
            wide = std::max<std::uint64_t>(wide, w_.draft.block.feed_hidden);
            inputs = 2 * n;
        }
        inputs = std::max({inputs, mixed, wide, latent});
        take(lanes_, T * n * g.lanes * F);
        take(input_, M * n * F);
        take(update_, M * n * F);
        take(second_, M * n * F);
        take(raw_, M * raw * F);
        take(convolved_, M * convolved * F);
        take(mixed_, M * mixed * F);
        if (wy_) {
            const std::uint64_t R = M * d.updates, H = d.heads, chunks = (R + 63) / 64;
            take(wy_rows_, R * 3 * H * 128 * F);
            for (auto* pointer : {&wy_beta_logits_, &wy_decay_logits_, &wy_gcum_, &wy_beta_, &wy_qinv_, &wy_kinv_})
                take(*pointer, R * H * F);
            take(wy_attn_, chunks * H * 64 * 64 * F);
            take(wy_pmat_, chunks * H * 64 * 64 * F);
            for (auto* pointer : {&wy_w_, &wy_u_, &wy_core_}) take(*pointer, R * H * 128 * F);
            take(wy_state_, H * 128 * 128 * F);
        }
        take(hidden_, M * wide * F);
        take(q8_, M * inputs);
        take(q8_scales_, M * (inputs / 32 + 2) * F);
        if (attends) {
            const std::uint64_t per_row =
                (static_cast<std::uint64_t>(capacity_) + g.index_top_k * (g.heads + 1ull)) * F;
            const int rows = static_cast<int>(std::clamp<std::uint64_t>(
                (64ull << 20) / per_row / 16 * 16, 16, 64));
            if (commit) query_rows_ = rows;
            take(index_queries_, static_cast<std::uint64_t>(rows) * g.index_heads * g.index_dim * F);
            take(scores_, static_cast<std::uint64_t>(rows) * capacity_ * F);
            take(selected_, static_cast<std::uint64_t>(rows) * g.index_top_k * 4);
            take(attention_logits_, static_cast<std::uint64_t>(rows) * g.heads * g.index_top_k * F);
            take(attention_parts_, static_cast<std::uint64_t>(kValueSplits) * g.query_size() * F);
        }
        // A batch of routes, counted in whole tiles of the tensor-core kernel.
        const int batch = (std::max(chunk, 256) + kMmqSlots - 1) / kMmqSlots * kMmqSlots;
        if (experts) {
            take(router_logits_, M * experts * F);
            take(sums_, M * latent * F);
            take(ids_, T * used * 4);
            take(weights_, T * used * F);
            take(latents_, T * latent * F);
            take(expert_hidden_, batch * hidden * F);
            take(host_sums_, T * latent * F);
            take(mask_, T * used);
            if (expert_mmq_) {
                take(latent_q8_, T * latent);
                take(latent_q8_scales_, T * (latent / 32) * 2);
                take(hidden_q8_, batch * hidden);
                take(hidden_q8_scales_, batch * (hidden / 32) * 2);
            }
        }
        // Also where the chunk's embeddings land before the first block.
        take(partial_, std::max(T * used * latent, T * n) * F);
        // Two addresses, two rows and a begin and count for every route is more
        // than any batch split needs; 256 more per batch covers its alignment.
        const std::uint64_t tables = experts ? T * used * 32 + (experts + 64) * 1024 : 0;
        take(tables_, tables);
        take(logits_, static_cast<std::uint64_t>(g.vocab) * F);
        if (commit) {
            chunk_ = chunk;
            micro_ = static_cast<int>(M);
            raw_width_ = static_cast<int>(raw);
            max_inputs_ = static_cast<int>(inputs);
            batch_routes_ = batch;
            table_bytes_ = tables;
        }
        return total;
    }

    // The pinned host side of the widest chunk this runtime reads.
    void stage_host(int chunk) {
        const auto& g = w_.geometry;
        const std::uint64_t T = chunk, n = g.hidden;
        std::uint64_t experts = 0, used = 0, latent = 0;
        for (const auto& block : w_.blocks) {
            if (block.layout.feed != Feed::experts) continue;
            experts = std::max<std::uint64_t>(experts, block.experts.count);
            used = std::max<std::uint64_t>(used, block.experts.used);
            latent = std::max<std::uint64_t>(latent, block.experts.latent);
        }
        stage_embedding_ = alloc_host<float>(T * n);
        stage_logits_ = alloc_host<float>(g.vocab);
        if (experts) {
            stage_ids_ = alloc_host<std::int32_t>(T * used);
            stage_weights_ = alloc_host<float>(T * used);
            stage_latents_ = alloc_host<float>(T * latent);
            stage_sums_ = alloc_host<float>(T * latent);
            stage_mask_ = alloc_host<std::uint8_t>(T * used);
            stage_tables_ = alloc_host<std::uint8_t>(T * used * 32 + (experts + 64) * 1024);
        }
    }

    // --- Lending ------------------------------------------------------------------

    // Empty the slots `leaving` names. Whatever occupies them moves out: a
    // ring entry to another slot, a cached expert over the weakest one
    // elsewhere when it scores higher (else it goes), so the cache loses its
    // least used experts. The free list keeps only slots that stay.
    template <typename Leaving>
    void vacate(const Leaving& leaving) {
        settle_admissions();
        bell_.table_stale = true;
        // Nothing queued may still read or write a slot that moves.
        for (const auto stream : {stream_, copy_stream_, expert_stream_})
            check(flyweight_gpu_stream_sync(stream), "finish before moving experts");
        std::fill(pending_.begin(), pending_.end(), 0);
        std::vector<int> spare;
        for (const int slot : free_slots_)
            if (!leaving(slot)) spare.push_back(slot);
        std::vector<int> outside;   // residents that stay, weakest last
        for (const int key : resident_)
            if (!leaving(slot_of_[key])) outside.push_back(key);
        std::sort(outside.begin(), outside.end(),
                  [&](int a, int b) { return score_[a] > score_[b]; });
        const auto evict = [&](int key) { forget(key); };
        // A slot outside for something that has to leave: a spare one, or the
        // weakest resident's when `score` beats it (a ring entry always does).
        const auto room = [&](double score) {
            if (!spare.empty()) {
                const int slot = spare.back();
                spare.pop_back();
                return slot;
            }
            if (outside.empty() || score_[outside.back()] >= score) return -1;
            const int key = outside.back();
            outside.pop_back();
            const int slot = slot_of_[key];
            evict(key);
            return slot;
        };
        for (auto& entry : ring_) {
            if (!leaving(entry.slot)) continue;
            entry.slot = room(std::numeric_limits<double>::infinity());
            if (entry.slot < 0) throw std::runtime_error("mistral5 cannot move the expert ring's slots");
        }
        std::vector<int> inside;    // residents that leave, strongest first
        for (const int key : resident_)
            if (leaving(slot_of_[key])) inside.push_back(key);
        std::sort(inside.begin(), inside.end(), [&](int a, int b) { return score_[a] > score_[b]; });
        for (const int key : inside) {
            const int slot = room(score_[key]);
            if (slot < 0) {
                evict(key);
                continue;
            }
            check(flyweight_gpu_copy_device(slot_address(slot), slot_address(slot_of_[key]),
                                            slot_bytes_, stream_), "move an expert");
            slot_of_[key] = slot;
        }
        free_slots_ = std::move(spare);
    }

    // Carve a chunk of `rows` rows out of the arena's last slots.
    void lend(int rows) {
        const std::uint64_t bytes = workspace(rows, false);
        const int total = static_cast<int>(cache_slots_) + kRing;
        const int count = static_cast<int>((bytes + slot_bytes_ - 1) / slot_bytes_);
        const int first = total - count;
        if (first < yield_slots_) throw std::runtime_error("mistral5 cannot lend that much of the expert cache");
        vacate([&](int slot) { return slot >= first; });
        lent_slots_ = count;
        workspace(rows, true, slot_address(first));
    }

    // --- Yielding -----------------------------------------------------------------

    std::uint64_t slot_address(std::uint64_t slot) const {
        const std::uint64_t yield = static_cast<std::uint64_t>(yield_slots_);
        if (slot >= yield) return arena_ + (slot - yield) * slot_bytes_;
        return segments_[slot / segment_slots_] + slot % segment_slots_ * slot_bytes_;
    }
    std::uint32_t live_slots() const {
        return cache_slots_ - static_cast<std::uint32_t>(yielded_ * segment_slots_);
    }

    // Keep what this process holds within the system's budget for it. Over
    // the budget, Windows moves some of it to system memory, any of it, and
    // every kernel that touches that crawls until the process is restarted
    // or frees enough: so whole segments of the expert cache go back, least
    // used experts first. They return once the budget has had room for them
    // for calm_seconds_, between reads only (`may_grow`).
    void mind_budget(bool may_grow) {
        if (!yield_slots_) return;
        const double t = now();
        if (t - budget_checked_ < check_seconds_) return;
        budget_checked_ = t;
        std::uint64_t budget = 0, usage = 0;
        if (flyweight_gpu_memory_budget(&budget, &usage) != 0) return;
        const std::uint64_t segment = static_cast<std::uint64_t>(segment_slots_) * slot_bytes_;
        const int live = static_cast<int>(segments_.size()) - yielded_;
        if (usage > budget) {
            calm_since_ = 0.0;
            const auto want = (usage - budget + kYieldMargin + segment - 1) / segment;
            const int give = static_cast<int>(std::min<std::uint64_t>(want, live));
            if (give) {
                yield(give);
                std::fprintf(stderr,
                             "[flyweight] mistral5: Windows cut this process's video memory budget to "
                             "%llu MiB (it held %llu); gave back %llu MiB of the expert cache, %u "
                             "experts stay cached\n",
                             static_cast<unsigned long long>(budget >> 20),
                             static_cast<unsigned long long>(usage >> 20),
                             static_cast<unsigned long long>(give * segment >> 20), live_slots());
            } else if (!over_budget_reported_) {
                over_budget_reported_ = true;
                std::fprintf(stderr,
                             "[flyweight] mistral5: still %llu MiB over the video memory budget with "
                             "all that can go given back; expect slow replies until other programs "
                             "free video memory (a smaller --context or --gpu-cache-mib leaves more)\n",
                             static_cast<unsigned long long>((usage - budget) >> 20));
            }
            return;
        }
        if (!yielded_ || budget - usage < segment + kGrowMargin) {
            calm_since_ = 0.0;
            return;
        }
        if (!may_grow) return;
        if (calm_since_ == 0.0) {
            calm_since_ = t;
            return;
        }
        if (t - calm_since_ < calm_seconds_) return;
        calm_since_ = 0.0;
        over_budget_reported_ = false;
        const int take = grow(static_cast<int>(
            std::min<std::uint64_t>(yielded_, (budget - usage - kGrowMargin) / segment)));
        if (take)
            std::fprintf(stderr,
                         "[flyweight] mistral5: the video memory budget is back at %llu MiB; took "
                         "%llu MiB for the expert cache again, %u experts cached\n",
                         static_cast<unsigned long long>(budget >> 20),
                         static_cast<unsigned long long>(take * segment >> 20), live_slots());
    }

    // Free the last `count` segments still held.
    void yield(int count) {
        const int live = static_cast<int>(segments_.size()) - yielded_;
        const int first = (live - count) * segment_slots_, end = live * segment_slots_;
        vacate([&](int slot) { return slot >= first && slot < end; });
        // The moves read the segments.
        check(flyweight_gpu_stream_sync(stream_), "finish before freeing experts");
        for (int segment = live - count; segment < live; ++segment) {
            flyweight_gpu_free(segments_[segment]);
            segments_[segment] = 0;
        }
        yielded_ += count;
    }

    // Allocate up to `count` of the yielded segments again and fill them.
    // Returns how many came back.
    int grow(int count) {
        settle_admissions();
        int taken = 0;
        for (; taken < count; ++taken) {
            const int segment = static_cast<int>(segments_.size()) - yielded_;
            std::uint64_t pointer = 0;
            if (flyweight_gpu_alloc(static_cast<std::uint64_t>(segment_slots_) * slot_bytes_, &pointer) != 0 ||
                !pointer)
                break;
            segments_[segment] = pointer;
            --yielded_;
            for (int slot = (segment + 1) * segment_slots_ - 1; slot >= segment * segment_slots_; --slot)
                free_slots_.push_back(slot);
        }
        if (taken) refill();
        return taken;
    }

    // The lent slots back to the cache and the chunk buffers back to
    // base_region_, then the slots filled.
    void give_back() {
        if (!lent_slots_) return;
        for (const auto stream : {stream_, copy_stream_, expert_stream_})
            check(flyweight_gpu_stream_sync(stream), "finish before giving back");
        const int total = static_cast<int>(cache_slots_) + kRing;
        for (int slot = total - lent_slots_; slot < total; ++slot) free_slots_.push_back(slot);
        lent_slots_ = 0;
        workspace(base_chunk_, true, base_region_);
        refill();
    }
    // A prompt is mostly file contents, which route to other experts than the
    // reply does. So once it is read, the experts are ranked for the reply:
    // by what earlier replies used, the prompt's last tokens and the whole
    // prompt, each as uses a token. Replayed over an agent session's routes
    // the cache then held 47-59% of a reply's experts instead of 25-41%.
    // FLYWEIGHT_MISTRAL5_REPLY_RANK=0 keeps the prompt's own ranking.
    void rank_for_reply() {
        ranked_ = false;
        const auto rows = static_cast<double>(prompt_rows_), tail = static_cast<double>(tail_rows_);
        prompt_rows_ = tail_rows_ = 0;
        if (!device_experts_ || !reply_rank_ || rows < kRankRows) {
            std::fill(prompt_uses_.begin(), prompt_uses_.end(), 0.0f);
            std::fill(tail_uses_.begin(), tail_uses_.end(), 0.0f);
            return;
        }
        const double words = reply_words_ / reply_tick_;
        // A reply of a few words says little yet.
        const double reply_weight = words / (words + 8.0);
        const double sum = reply_weight + kTailWeight + kPromptWeight;
        for (std::size_t key = 0; key < score_.size(); ++key) {
            const double reply = words > 0 ? reply_uses_[key] / reply_words_ : 0.0;
            const double rate = (reply_weight * reply + kTailWeight * tail_uses_[key] / tail +
                                 kPromptWeight * prompt_uses_[key] / rows) / sum;
            score_[key] = rate * kRankedWords * tick_;
            prompt_uses_[key] = tail_uses_[key] = 0.0f;
        }
        ranked_ = true;
    }
    // Swap the cached experts the ranking puts last for the ones it puts
    // first, as long as a reply of some thirty words earns the copy back.
    void load_for_reply() {
        if (!ranked_) return;
        settle_admissions();
        std::vector<int> in, out;
        for (int key = 0; key < static_cast<int>(slot_of_.size()); ++key)
            if (slot_of_[key] < 0 && score_[key] > 0) in.push_back(key);
        out = resident_;
        // Ties by key, so that the same requests keep the same experts.
        std::sort(in.begin(), in.end(), [&](int a, int b) {
            return score_[a] != score_[b] ? score_[a] > score_[b] : a < b; });
        std::sort(out.begin(), out.end(), [&](int a, int b) {
            return score_[a] != score_[b] ? score_[a] < score_[b] : a < b; });
        const double margin = kSwapMargin * kRankedWords * tick_;
        std::size_t count = 0;
        while (count < in.size() && count < out.size() &&
               score_[in[count]] > score_[out[count]] + margin) ++count;
        if (!count) return;
        // Nothing queued may still read a slot that is written over.
        for (const auto stream : {stream_, copy_stream_, expert_stream_})
            check(flyweight_gpu_stream_sync(stream), "finish before swapping experts");
        std::fill(pending_.begin(), pending_.end(), 0);
        for (std::size_t i = 0; i < count; ++i) {
            free_slots_.push_back(slot_of_[out[i]]);
            forget(out[i]);
        }
        in.resize(count);
        load(in);
    }
    void forget(int key) {
        slot_of_[key] = -1;
        const int at = resident_at_[key];
        resident_[at] = resident_.back();
        resident_at_[resident_[at]] = at;
        resident_.pop_back();
        resident_at_[key] = -1;
    }

    // Fill the free slots with the best scored experts not cached. Left
    // empty, they would be filled by decoding instead, an upload in the way
    // of each token that misses.
    void refill() {
        std::vector<int> keys;
        for (int key = 0; key < static_cast<int>(slot_of_.size()); ++key)
            if (slot_of_[key] < 0 && score_[key] > 0) keys.push_back(key);
        const auto stronger = [&](int a, int b) { return score_[a] > score_[b]; };
        if (keys.size() > free_slots_.size()) {
            std::nth_element(keys.begin(), keys.begin() + free_slots_.size(), keys.end(), stronger);
            keys.resize(free_slots_.size());
        }
        std::sort(keys.begin(), keys.end(), stronger);
        load(keys);
    }
    // Copy `keys` into free slots, of which there are enough.
    void load(const std::vector<int>& keys) {
        bell_.table_stale = true;
        const double mark = timing_.on ? now() : 0.0;
        const int experts = static_cast<int>(expert_layers_[0]->count);
        constexpr int kParts = 8;
        RingEntry* entries[kRing];
        for (std::size_t next = 0; next < keys.size(); next += kRing) {
            const int count = static_cast<int>(std::min<std::size_t>(kRing, keys.size() - next));
            const int* batch = keys.data() + next;
            for (int i = 0; i < count; ++i) {
                entries[i] = &ring_[ring_next_];
                ring_next_ = (ring_next_ + 1) % ring_.size();
                if (entries[i]->upload_recorded)
                    check(flyweight_gpu_event_sync(entries[i]->uploaded), "wait for staging");
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads())
#endif
            for (int task = 0; task < count * kParts; ++task)
                stage_expert(*expert_layers_[batch[task / kParts] / experts], batch[task / kParts] % experts,
                             entries[task / kParts]->stage, task % kParts, kParts);
            for (int i = 0; i < count; ++i) {
                auto& entry = *entries[i];
                const int key = batch[i], slot = free_slots_.back();
                free_slots_.pop_back();
                check(flyweight_gpu_upload(slot_address(slot),
                                           entry.stage, slot_bytes_, copy_stream_), "upload an expert");
                check(flyweight_gpu_event_record(entry.uploaded, copy_stream_), "record event");
                entry.upload_recorded = true;
                pending_[slot] = entry.uploaded;
                slot_of_[key] = slot;
                resident_at_[key] = static_cast<int>(resident_.size());
                resident_.push_back(key);
            }
        }
        uploads_ += keys.size();
        if (timing_.on)
            std::fprintf(stderr, "[flyweight] mistral5: refilled %zu experts in %.3f s (staging)\n",
                         keys.size(), now() - mark);
    }

    // Whether the device kernels read an expert matrix of `type` whose rows are
    // `width` long (mistral5_expert_group): MXFP4 in 32-blocks, the IQ2
    // and IQ3 types in super-blocks of 256.
    static bool device_plane(std::uint32_t type, std::uint32_t width) {
        if (type == kMxfp4Type) return width % 32 == 0;
        return (type == kIq3sType || type == kIq3xxsType || type == kIq2sType ||
                type == kIq2xsType || type == kIq2xxsType) && width % 256 == 0;
    }
    // Its size on the device: MXFP4 as two planes, the others as stored.
    static std::uint64_t plane_bytes(std::uint32_t type, std::uint64_t width, std::uint64_t height) {
        if (type == kMxfp4Type) return height * width / 2 + height * width / 32;
        return height * row_bytes(type, width);
    }
    static bool device_layer(const ExpertLayer& layer) {
        return device_plane(layer.up_type, layer.latent) && device_plane(layer.down_type, layer.hidden) &&
            !(layer.planar && (layer.up_type != kMxfp4Type || layer.down_type != kMxfp4Type));
    }
    // Whether a layer's batched experts take the block-scaled kernel.
    bool mx_layer(const ExpertLayer& layer) const {
        return expert_mx_ && layer.up_type == kMxfp4Type && layer.down_type == kMxfp4Type;
    }

    void prepare(const FlyweightV2Mistral5Options& options, std::uint32_t slots) {
        const auto& g = w_.geometry;
        compile(options.device);
        check(flyweight_gpu_stream_create(&stream_), "create stream");
        check(flyweight_gpu_stream_create(&copy_stream_), "create stream");
        check(flyweight_gpu_stream_create(&expert_stream_), "create stream");
        launch_stream_ = stream_;
        routed_event_ = create_event();
        experts_ready_ = create_event();
        experts_done_ = create_event();
        FlyweightV2GpuInfo info{};
        gpu_probe(info, options.device);
        std::uint64_t free = info.free_memory;
        if (flyweight_backend_is_cpu()) free = 8ull << 30;
        multiprocessors_ = std::max(1, flyweight_gpu_multiprocessor_count());
        tensor_cores_ = !flyweight_backend_is_cpu() &&
            info.compute_major * 10 + info.compute_minor >= 80 &&
            flyweight_gpu_kernel_available("q80_q8_mmq");
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_TIMING"))
            timing_.on = setting[0] == '1';
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES"))
            host_routes_ = iq_host_routes_ = std::max(0, std::atoi(setting));
        // FLYWEIGHT_MISTRAL5_EXPERT_MMQ=0 keeps batched experts on the float kernel.
        const char* mmq_setting = std::getenv("FLYWEIGHT_MISTRAL5_EXPERT_MMQ");
        expert_mmq_ = tensor_cores_ && !(mmq_setting && mmq_setting[0] == '0');
        const char* attention_setting = std::getenv("FLYWEIGHT_MISTRAL5_ATTENTION_MMA");
        attention_mma_ = tensor_cores_ && !(attention_setting && attention_setting[0] == '0');
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_FEW_ROWS"))
            few_rows_ = std::max(1, std::atoi(setting));
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_F32_GEMM"))
            f32_gemm_ = setting[0] != '0';
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_MMQ_SLOTS")) {
            const int slots = std::atoi(setting);
            if (slots == 32 || slots == 64 || slots == 128) mmq_width_ = slots;
        }
        const char* gemm_setting = std::getenv("FLYWEIGHT_MISTRAL5_Q80_GEMM");
        q80_gemm_ = tensor_cores_ && !(gemm_setting && gemm_setting[0] == '0') &&
            flyweight_gpu_kernel_available("q80_q8_gemm");
        const char* split_setting = std::getenv("FLYWEIGHT_MISTRAL5_Q8_SPLIT");
        q8_split_ = q80_gemm_ && !(split_setting && split_setting[0] == '0') &&
            flyweight_gpu_kernel_available("q80_q8_gemm_split");

        draft_.on = options.draft && draft_fits();
        blocks_.resize(w_.blocks.size());
        for (const auto& block : w_.blocks)
            if (block.layout.feed == Feed::experts) {
                const auto& layer = block.experts;
                expert_total_ += layer.count;
                // One slot size serves every cached layer, so they agree on
                // their shape; a slot holds the largest up and down matrix.
                if (!device_layer(layer) || (!expert_layers_.empty() &&
                        (layer.latent != expert_layers_[0]->latent ||
                         layer.hidden != expert_layers_[0]->hidden ||
                         layer.count != expert_layers_[0]->count))) {
                    ++host_layers_;
                    continue;
                }
                blocks_[&block - w_.blocks.data()].expert_layer = static_cast<int>(expert_layers_.size());
                expert_layers_.push_back(&layer);
            }
        device_experts_ = !expert_layers_.empty();
        expert_mmq_ = expert_mmq_ && device_experts_;
        {
            const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_EXPERT_MX");
            expert_mx_ = expert_mmq_ && !(setting && setting[0] == '0') &&
                flyweight_gpu_kernel_available("mistral5_expert_mx128") &&
                expert_layers_[0]->latent % 128 == 0 && expert_layers_[0]->hidden % 128 == 0;
        }
        if (device_experts_) {
            std::uint64_t up = 0, down = 0;
            for (const auto* layer : expert_layers_) {
                up = std::max(up, plane_bytes(layer->up_type, layer->latent, layer->hidden));
                down = std::max(down, plane_bytes(layer->down_type, layer->hidden, layer->latent));
            }
            down_offset_ = align(up);
            slot_bytes_ = down_offset_ + align(down);
        }

        // Fit: weights, sequences and a minimal expert ring are fixed; the
        // chunk gives way before anything else does.
        std::uint64_t dense = 0;
        each_stack([&](Stack&, const std::vector<Piece>& pieces, int inputs, bool exact) {
            dense += align(stack_bytes(pieces, inputs, exact));
        });
        std::uint64_t per_sequence = 0;
        for (const auto& block : w_.blocks) {
            if (block.layout.mixer == Mixer::delta)
                recurrent_bytes_ += align(delta_bytes()) + align(history_bytes());
            else if (block.layout.mixer == Mixer::attention)
                per_sequence += align(capacity_ * key_row()) + align(capacity_ * value_row()) +
                                align(capacity_ * index_row());
        }
        per_sequence += recurrent_bytes_;
        if (draft_.on)
            per_sequence += align(capacity_ * key_row()) + align(capacity_ * value_row()) +
                            align(capacity_ * index_row()) + align(held_bytes());
        sequence_bytes_ = per_sequence * slots;
        if (draft_.on) dense += draft_bytes();
        const std::uint64_t margin = info.total_memory >= (2ull << 30) ? (384ull << 20) : 0;
        const std::uint64_t ring = device_experts_ ? kRing * slot_bytes_ : 0;
        // The vision tower's workspace and weight slots, when pictures are
        // wanted: reserved now, or the expert cache would take the room.
        const FlyweightV2Model* vision_source = options.vision_model ? options.vision_model : w_.model;
        // FLYWEIGHT_MISTRAL5_VISION_TC=0 keeps the tower off the tensor cores.
        const char* vision_tc = std::getenv("FLYWEIGHT_MISTRAL5_VISION_TC");
        vision_tensor_cores_ = tensor_cores_ && !(vision_tc && vision_tc[0] == '0');
        std::uint64_t vision = 0;
        if (options.image_max_tokens)
            vision = VisionTower::device_bytes(*vision_source, vision_source->config.mistral5.vision,
                                               options.image_max_tokens, vision_tensor_cores_);
        const std::uint64_t fixed = dense + sequence_bytes_ + ring + margin + vision;
        // A chunk of any size needs most of the experts, so a prompt is faster
        // the fewer chunks it takes. Unless a chunk size is given (or
        // FLYWEIGHT_MISTRAL5_LEND=0), only a micro-batch's buffers stay: a
        // longer read borrows its chunk from the expert cache (lend()).
        // FLYWEIGHT_MISTRAL5_DELTA_WY=0 keeps the sequential delta kernel;
        // a number sets the fewest rows the chunked form takes (32).
        const auto& d = w_.geometry.delta;
        const char* wy_setting = std::getenv("FLYWEIGHT_MISTRAL5_DELTA_WY");
        wy_ = d.key_dim == 128 && d.value_dim <= 128 && d.updates > 0 &&
              std::any_of(w_.blocks.begin(), w_.blocks.end(),
                          [](const auto& block) { return block.layout.mixer == Mixer::delta; }) &&
              !(wy_setting && wy_setting[0] == '0');
        if (wy_setting && std::atoi(wy_setting) > 0)   // two rows must keep the first one's state
            wy_min_rows_ = std::max(std::atoi(wy_setting), kBellRows + 1);
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_GRAPHS"))
            graphs_on_ = setting[0] != '0';
        const char* lend_setting = std::getenv("FLYWEIGHT_MISTRAL5_LEND");
        const bool lending = device_experts_ && !options.chunk_tokens &&
            !(lend_setting && lend_setting[0] == '0');
        int chunk = options.chunk_tokens ? static_cast<int>(std::min(options.chunk_tokens, kMaxChunk))
                                         : lending ? kMicro : 8192;
        chunk = std::max(1, std::min(chunk, static_cast<int>(capacity_)));
        const int floor = std::min(chunk, 256);
        // An automatic chunk may take at most a fifth of what could hold experts.
        while (chunk > floor &&
               (fixed + workspace(chunk, false) > free ||
                (!options.chunk_tokens && workspace(chunk, false) > (free - std::min(free, fixed)) / 5)))
            chunk = std::max(floor, chunk / 2);
        const auto scratch = workspace(chunk, false);
        if (fixed + scratch > free)
            throw std::runtime_error(
                "it needs " + std::to_string((fixed + scratch) >> 20) + " MiB of free GPU memory for " +
                std::to_string(slots) + " x " + std::to_string(capacity_) + " tokens, and " +
                std::to_string(free >> 20) + " MiB is free");

        base_chunk_ = chunk;
        if (lending) {
            base_region_ = alloc(scratch);
            workspace(chunk, true, base_region_);
        } else {
            workspace(chunk, true);
        }
        load_weights();
        if (wy_) {
            std::vector<float> constants(d.heads, -1.0f);
            constants.resize(2 * d.heads, 0.0f);
            wy_constants_ = alloc(constants.size() * sizeof(float));
            check(flyweight_gpu_upload_sync(wy_constants_, constants.data(), constants.size() * sizeof(float)),
                  "upload delta constants");
        }
        load_sequences(slots);
        if (options.image_max_tokens)
            vision_ = std::make_unique<VisionTower>(*vision_source, vision_source->config.mistral5.vision,
                                                    w_.geometry.norm_epsilon, options.image_max_tokens,
                                                    vision_tensor_cores_);
        // The widest lent chunk: up to kMaxChunk rows in steps of a
        // micro-batch, its buffers at most a third of the cache
        // (FLYWEIGHT_MISTRAL5_LEND_PERCENT, up to 90).
        int percent = lending ? 33 : 0;
        if (const char* setting = lending ? std::getenv("FLYWEIGHT_MISTRAL5_LEND_PERCENT") : nullptr)
            percent = std::clamp(std::atoi(setting), 0, 90);
        if (device_experts_) load_cache(options, free - fixed - scratch, percent);
        if (lending) {
            const std::uint64_t budget = static_cast<std::uint64_t>(cache_slots_) * slot_bytes_ * percent / 100;
            int rows = std::min(static_cast<int>(kMaxChunk), static_cast<int>(capacity_)) / kMicro * kMicro;
            while (rows > chunk && workspace(rows, false) > budget) rows -= kMicro;
            lend_max_ = rows > chunk ? rows : 0;
        }
        stage_host(std::max(chunk, lend_max_));
        prepare_bell();
        std::fprintf(stderr,
                     "[flyweight] mistral5: GPU ready (dense %.1f GiB, %u sequence(s) %.2f GiB with "
                     "%s keys and %s values, room for %u of %zu experts, %.1f GiB, chunk %d in %.2f GiB, "
                     "up to %d lent%s)\n",
                     static_cast<double>(dense_bytes_) / (1ull << 30), slots,
                     static_cast<double>(sequence_bytes_) / (1ull << 30), type_name(key_type_),
                     type_name(value_type_), cache_slots_,
                     expert_total_, static_cast<double>(cache_slots_ * slot_bytes_) / (1ull << 30),
                     chunk_, static_cast<double>(scratch) / (1ull << 30), lend_max_,
                     drafts() ? ", doorbell decode, draft block" : bell_.on ? ", doorbell decode" : "");
        if (host_layers_)
            std::fprintf(stderr, "[flyweight] mistral5: the GPU caches MXFP4, IQ2 and IQ3 experts only; "
                                 "%zu of %zu expert layers run on the CPU\n",
                         host_layers_, host_layers_ + expert_layers_.size());
    }

    void load_weights() {
        {
            constexpr std::uint64_t kStage = 64ull << 20;
            void* stage = nullptr;
            check(flyweight_gpu_host_alloc(kStage, &stage), "pinned staging");
            struct Release { void* p; ~Release() { flyweight_gpu_host_free(p); } } release{stage};
            each_stack([&](Stack& stack, const std::vector<Piece>& pieces, int inputs, bool exact) {
                upload_stack(stack, pieces, inputs, exact, static_cast<std::uint8_t*>(stage), kStage);
            });
        }
        // The small float tensors share one allocation; the first pass below
        // records where each goes, the second turns offsets into addresses.
        std::vector<float> pool;
        std::vector<std::uint64_t*> places;
        const auto add = [&](std::uint64_t& place, const std::vector<float>& values) {
            place = pool.size() * sizeof(float);
            places.push_back(&place);
            pool.insert(pool.end(), values.begin(), values.end());
            pool.resize((pool.size() + 63) & ~std::size_t{63});
        };
        const auto add_lanes = [&](Lanes& lanes, const LaneGains& gains) {
            add(lanes.read, gains.read);
            add(lanes.keep, gains.keep);
            add(lanes.add, gains.add);
        };
        add(readout_, w_.readout);
        add(output_norm_, w_.output_norm);
        for (std::size_t b = 0; b < w_.blocks.size(); ++b) {
            const auto& in = w_.blocks[b];
            auto& out = blocks_[b];
            const auto& m = in.mixer;
            if (in.layout.mixer != Mixer::none) {
                add_lanes(out.mixer_lanes, in.mixer_lanes);
                add(out.mixer_norm, in.mixer_norm);
            }
            if (in.layout.mixer == Mixer::delta) {
                std::vector<float> taps(m.q_conv);
                taps.insert(taps.end(), m.k_conv.begin(), m.k_conv.end());
                taps.insert(taps.end(), m.v_conv.begin(), m.v_conv.end());
                add(out.taps, taps);
                std::vector<float> rates;
                for (std::size_t h = 0; h < m.a_log.size(); ++h) {
                    rates.push_back(std::exp(m.a_log[h]));
                    rates.push_back(m.dt_bias[h]);
                }
                add(out.rates, rates);
                add(out.gain, m.out_norm);
            } else if (in.layout.mixer == Mixer::attention) {
                add(out.index_q_norm, m.index_q_norm);
                add(out.index_q_bias, m.index_q_bias);
                add(out.index_k_norm, m.index_k_norm);
                add(out.index_k_bias, m.index_k_bias);
            }
            if (in.layout.feed == Feed::none) continue;
            add_lanes(out.feed_lanes, in.feed_lanes);
            add(out.feed_norm, in.feed_norm);
            if (in.layout.feed != Feed::experts) continue;
            add(out.shortcut_read, in.shortcut_read);
            add(out.shortcut_norm, in.shortcut_norm);
            add(out.router_bias, in.router_bias);
            add(out.latent_norm, in.latent_norm);
        }
        if (draft_.on) {
            const auto& in = w_.draft.block;
            auto& out = draft_.block;
            add(draft_.embed_norm, w_.draft.embed_norm);
            add(draft_.hidden_norm, w_.draft.hidden_norm);
            add(draft_.out_norm, w_.draft.out_norm);
            add(draft_.unit, {1.0f});
            add(out.mixer_norm, in.mixer_norm);
            add(out.index_q_norm, in.mixer.index_q_norm);
            add(out.index_q_bias, in.mixer.index_q_bias);
            add(out.index_k_norm, in.mixer.index_k_norm);
            add(out.index_k_bias, in.mixer.index_k_bias);
            add(out.feed_norm, in.feed_norm);
            add(out.shortcut_norm, in.shortcut_norm);
            add(out.router_bias, in.router_bias);
            add(out.latent_norm, in.latent_norm);
        }
        const auto base = alloc(pool.size() * sizeof(float));
        check(flyweight_gpu_upload_sync(base, pool.data(), pool.size() * sizeof(float)), "upload norms");
        for (auto* place : places) *place += base;
    }

    void load_sequences(std::uint32_t slots) {
        sequences_.resize(slots);
        for (std::uint32_t s = 0; s < slots; ++s) {
            auto& sequence = sequences_[s];
            sequence.recurrent = alloc(recurrent_bytes_);
            sequence.blocks.resize(w_.blocks.size());
            std::uint64_t at = sequence.recurrent;
            for (std::size_t b = 0; b < w_.blocks.size(); ++b) {
                auto& cache = sequence.blocks[b];
                if (w_.blocks[b].layout.mixer == Mixer::delta) {
                    cache.delta = at;
                    cache.kept = at - sequence.recurrent;
                    cache.history = at + align(delta_bytes());
                    at = cache.history + align(history_bytes());
                } else if (w_.blocks[b].layout.mixer == Mixer::attention) {
                    cache.keys = alloc(align(capacity_ * key_row()));
                    cache.values = alloc(align(capacity_ * value_row()));
                    cache.index_keys = alloc(align(capacity_ * index_row()));
                }
            }
            if (draft_.on) {
                sequence.draft.keys = alloc(align(capacity_ * key_row()));
                sequence.draft.values = alloc(align(capacity_ * value_row()));
                sequence.draft.index_keys = alloc(align(capacity_ * index_row()));
                sequence.held_rows = alloc(align(held_bytes()));
            }
            reset(s);
        }
        if (draft_.on) load_draft();
        if (bell_.on || recurrent_bytes_) {
            const auto bytes = std::max<std::uint64_t>(recurrent_bytes_, 256);
            kept_ = alloc(bytes);   // cleared: the gaps between its parts reach saved states
            check(flyweight_gpu_memset(kept_, 0, bytes, stream_), "clear the kept state");
        }
    }

    // The arena for cache_slots_ experts and the ring, the first
    // `yield_percent` of the slots in segments of their own.
    bool allocate_cache(int yield_percent) {
        segment_slots_ = static_cast<int>(std::max<std::uint64_t>(1, segment_bytes_ / slot_bytes_));
        const int count = static_cast<int>(cache_slots_ * static_cast<std::uint64_t>(yield_percent) / 100) /
                          segment_slots_;
        yield_slots_ = count * segment_slots_;
        std::uint64_t pointer = 0;
        if (flyweight_gpu_alloc((cache_slots_ - yield_slots_ + kRing) * slot_bytes_, &pointer) != 0 || !pointer)
            return false;
        arena_ = pointer;
        for (int segment = 0; segment < count; ++segment) {
            pointer = 0;
            if (flyweight_gpu_alloc(static_cast<std::uint64_t>(segment_slots_) * slot_bytes_, &pointer) == 0 &&
                pointer) {
                segments_.push_back(pointer);
                continue;
            }
            for (const auto held : segments_) flyweight_gpu_free(held);
            segments_.clear();
            flyweight_gpu_free(arena_);
            arena_ = 0;
            return false;
        }
        device_memory_.push_back(arena_);
        return true;
    }

    // `lend_percent` of the cache has to stay in one piece for long chunks.
    void load_cache(const FlyweightV2Mistral5Options& options, std::uint64_t spare, int lend_percent) {
        const std::size_t total = expert_layers_.size() * expert_layers_[0]->count;
        std::uint64_t room = spare;
        if (options.expert_cache_bytes) room = std::min(room, options.expert_cache_bytes);
        cache_slots_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(total, room / slot_bytes_));
        // Up to half of the cache can go back to a system that budgets video
        // memory. FLYWEIGHT_GPU_YIELD=0 holds on to all of it.
        std::uint64_t budget = 0, usage = 0;
        const char* setting = std::getenv("FLYWEIGHT_GPU_YIELD");
        const bool yielding = !(setting && setting[0] == '0') &&
                              flyweight_gpu_memory_budget(&budget, &usage) == 0;
        const int yield_percent = yielding ? std::min(50, 100 - lend_percent) : 0;
        // For tests, which have neither seconds nor megabytes to spend.
        if (const char* seconds = std::getenv("FLYWEIGHT_GPU_YIELD_CALM_SECONDS"))
            calm_seconds_ = std::max(0.0, std::atof(seconds));
        if (const char* seconds = std::getenv("FLYWEIGHT_GPU_YIELD_CHECK_SECONDS"))
            check_seconds_ = std::max(0.0, std::atof(seconds));
        if (const char* size = std::getenv("FLYWEIGHT_GPU_YIELD_SEGMENT_KIB"))
            segment_bytes_ = std::max<std::uint64_t>(1, std::strtoull(size, nullptr, 10)) << 10;
        // What the probe calls free is not always one piece.
        for (;; cache_slots_ = cache_slots_ / 8 * 7) {
            if (allocate_cache(yield_percent)) break;
            if (!cache_slots_) throw std::runtime_error("the GPU is out of memory for routed experts");
        }
        slot_of_.assign(total, -1);
        resident_at_.assign(total, -1);
        score_.assign(total, 0.0);
        reply_uses_.assign(total, 0.0);
        prompt_uses_.assign(total, 0.0f);
        tail_uses_.assign(total, 0.0f);
        const char* rank_setting = std::getenv("FLYWEIGHT_MISTRAL5_REPLY_RANK");
        reply_rank_ = !(rank_setting && rank_setting[0] == '0');
        pending_.assign(cache_slots_ + kRing, 0);
        for (int s = static_cast<int>(cache_slots_) - 1; s >= 0; --s) free_slots_.push_back(s);
        auto* stage = alloc_host<std::uint8_t>(kRing * slot_bytes_);
        ring_.resize(kRing);
        for (int r = 0; r < kRing; ++r) {
            ring_[r].stage = stage + r * slot_bytes_;
            ring_[r].slot = static_cast<int>(cache_slots_) + r;
            ring_[r].uploaded = create_event();
            ring_[r].drained = create_event();
        }
    }

    // --- Launching ----------------------------------------------------------------

    template <typename... Args>
    void launch(const char* name, std::int64_t grid_x, std::int64_t grid_y, int block,
                std::uint32_t shared, Args... args) const {
        void* pointers[] = {static_cast<void*>(&args)...};
        const int status = flyweight_gpu_launch_named(
            name, static_cast<std::uint32_t>(grid_x), static_cast<std::uint32_t>(grid_y),
            static_cast<std::uint32_t>(block), shared, launch_stream_, pointers);
        if (status != 0) check(status, name);
    }
    static std::int64_t tiles(std::int64_t count, std::int64_t size) { return (count + size - 1) / size; }
    struct OnExpertStream {
        const DeviceForward& self;
        explicit OnExpertStream(const DeviceForward& device) : self(device) {
            self.launch_stream_ = self.expert_stream_;
        }
        ~OnExpertStream() { self.launch_stream_ = self.stream_; }
    };

    // output[rows][stack.outputs] = input[rows][stack.inputs] * stack^T
    void project(const Stack& stack, std::uint64_t input, std::uint64_t output, int rows) const {
        const int inputs = stack.inputs, outputs = stack.outputs;
        const std::uint64_t matrix = stack.data;
        if (rows == 1) {
            if (stack.type == 8) {
                launch(stack.split ? "mistral5_q8_matvec_split" : "mistral5_q8_matvec",
                       tiles(outputs, 8), 1, 256, 0, matrix, input, output, inputs, outputs);
                return;
            }
            check(qwen_gpu_matvec_by_type(stack.type, matrix, input, output, inputs, outputs, stream_),
                  "matrix-vector product");
            return;
        }
        // A few rows (a draft's verification) read the weights once, through
        // the one-row kernels' arithmetic: the tiled products took 70 ms for
        // two rows where one row takes 9.
        if (rows <= few_rows_) {
            if (stack.type == 8) {
                for (int r = 0; r < rows; r += 8)
                    launch(stack.split ? "mistral5_q8_matvec_rows_split" : "mistral5_q8_matvec_rows",
                           tiles(outputs, 8), 1, 256, 0, matrix,
                           input + static_cast<std::uint64_t>(r) * inputs * sizeof(float),
                           output + static_cast<std::uint64_t>(r) * outputs * sizeof(float),
                           inputs, outputs, std::min(8, rows - r));
                return;
            }
            if (stack.type == 0 || stack.type == 30) {
                for (int r = 0; r < rows; ++r)
                    check(qwen_gpu_matvec_by_type(
                              stack.type, matrix,
                              input + static_cast<std::uint64_t>(r) * inputs * sizeof(float),
                              output + static_cast<std::uint64_t>(r) * outputs * sizeof(float),
                              inputs, outputs, stream_), "matrix-vector product");
                return;
            }
        }
        if (stack.type == 0 && f32_gemm_ && inputs % 32 == 0 && matrix % 16 == 0 && input % 16 == 0) {
            launch("mistral5_f32_gemm", tiles(outputs, 64), tiles(rows, 64), 256, 0, matrix, input,
                   output, inputs, outputs, rows);
            return;
        }
        if (stack.type == 0 || stack.type == 30) {
            launch(stack.type == 0 ? "f32_matmul_tiled64" : "bf16_matmul_tiled64",
                   tiles(outputs, 64), tiles(rows, 64), 256, 0, matrix, input, output, inputs,
                   outputs, rows);
            return;
        }
        if (stack.split) {
            const int scale_stride = inputs / 32 * 2;
            launch("quantize_q8_blocks_rows", tiles(inputs, 256), rows, 256, 0, input, q8_,
                   q8_scales_, inputs, scale_stride);
            launch("q80_q8_gemm_split", tiles(outputs, 128), tiles(rows, 128), 256, kQ80GemmSplitShared,
                   matrix, q8_, q8_scales_, output, inputs, outputs, rows, scale_stride);
            return;
        }
        const auto* format = flyweight::v2::qwen_format(stack.type);
        if (format && format->matmul_q8_mmq && tensor_cores_ && inputs % 256 == 0 && rows >= 8) {
            const int scale_stride = inputs / 32 * 2;
            launch("quantize_q8_blocks_rows", tiles(inputs, 256), rows, 256, 0, input, q8_,
                   q8_scales_, inputs, scale_stride);
            // Q8_0 on the dense stride takes q80_q8_gemm, about twice the
            // MMQ's rate; only the rounding of the activation scale differs.
            if (stack.type == 8 && q80_gemm_ && matrix % 16 == 0) {
                launch("q80_q8_gemm", tiles(outputs, 128), tiles(rows, 128), 256, kQ80GemmShared, matrix,
                       q8_, q8_scales_, output, inputs, outputs, rows, scale_stride);
                return;
            }
            const auto shape = qwen_mmq_shape();
            const int tile_rows = format->mmq_min ? kQ8MmqMinRows : shape.rows();
            const int tile_tokens = format->mmq_min ? kQ8MmqMinTokens : shape.tokens();
            const int threads = format->mmq_min ? kQ8MmqMinThreads : shape.threads();
            const std::uint32_t shared = format->mmq_dynamic_shared && !format->mmq_min
                ? qwen_mmq_dynamic_shared(shape) : 0u;
            // One launch, its token tiles on grid.y: the same tiles as one
            // launch per tile, without queueing them one behind another.
            launch(format->matmul_q8_mmq, tiles(outputs, tile_rows), tiles(rows, tile_tokens), threads,
                   shared, matrix, q8_, q8_scales_, output, inputs, outputs, rows, scale_stride);
            return;
        }
        if (format && format->matmul_rows) {
            const auto grid = format->matmul_rows_grid;
            const bool tiled = grid == flyweight::v2::RowsMatmulGrid::tiled32;
            const bool quad = grid == flyweight::v2::RowsMatmulGrid::quad_pack;
            launch(format->matmul_rows, tiled ? tiles(outputs, 32) : outputs,
                   tiled ? tiles(rows, 32) : quad ? tiles(rows, 4) : rows, 256, 0, matrix, input,
                   output, inputs, outputs, rows);
            return;
        }
        for (int r = 0; r < rows; ++r)
            check(qwen_gpu_matvec_by_type(
                      stack.type, matrix,
                      input + static_cast<std::uint64_t>(r) * inputs * sizeof(float),
                      output + static_cast<std::uint64_t>(r) * outputs * sizeof(float), inputs,
                      outputs, stream_), "matrix-vector product");
    }

    std::uint64_t lanes_at(int row) const {
        const auto& g = w_.geometry;
        return lanes_ + static_cast<std::uint64_t>(row) * g.hidden * g.lanes * sizeof(float);
    }
    void read(int row, int rows, std::uint64_t gains, std::uint64_t norm, std::uint64_t out) const {
        const auto& g = w_.geometry;
        launch("mistral5_lane_read", rows, 1, 256, 0, lanes_at(row), gains, norm, out,
               static_cast<int>(g.hidden), static_cast<int>(g.lanes), g.norm_epsilon);
    }
    void write(int row, int rows, const Lanes& lanes, std::uint64_t second) const {
        const auto& g = w_.geometry;
        launch("mistral5_lane_write", tiles(g.hidden, 256), rows, 256, 0, lanes_at(row), lanes.keep,
               lanes.add, update_, second, static_cast<int>(g.hidden), static_cast<int>(g.lanes));
    }
    template <typename F> void each_micro(int count, F&& body) const {
        for (int at = 0; at < count; at += micro_) body(at, std::min(micro_, count - at));
    }

    // Queue `body` on stream_: through its graph, captured here the first
    // time, or directly when there is none to use (`graph` null).
    template <typename Body> void replay(std::uint64_t* graph, Body&& body) {
        if (!graph || *graph == kNoGraph) {
            body();
            return;
        }
        if (!*graph) {
            if (flyweight_gpu_graph_begin(stream_) != 0) {
                *graph = kNoGraph;
                body();
                return;
            }
            try {
                body();
            } catch (...) {
                std::uint64_t dropped = 0;
                if (flyweight_gpu_graph_end(stream_, &dropped) == 0) flyweight_gpu_graph_destroy(dropped);
                *graph = kNoGraph;
                throw;
            }
            // A capture queues nothing: without a graph the body runs again.
            if (flyweight_gpu_graph_end(stream_, graph) != 0 || !*graph) {
                *graph = kNoGraph;
                body();
                return;
            }
        }
        check(flyweight_gpu_graph_launch(*graph, stream_), "replay a block's kernels");
    }

    // --- The forward ---------------------------------------------------------------

    void forward(Sequence& sequence, const std::uint32_t* tokens, int count, float* logits,
                 const Embedded& embedded, std::uint32_t first) {
        const auto& g = w_.geometry;
        const int n = static_cast<int>(g.hidden);
        // The staging buffers below may still be feeding the previous chunk.
        check(flyweight_gpu_stream_sync(stream_), "finish the previous chunk");
        const bool timed = timing_.on && count >= 32;
        const bool step = timing_.on && count == 1;
        const double started = timing_.on ? now() : 0.0;
        if (timed || step) timing_ = Timing{true};
        const bool bell = bell_.on && count <= kBellRows && logits && !lent_slots_;
        if (!bell) settle_admissions();
        const auto stride = row_bytes(w_.embedding.type, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads()) if (count >= 32)
#endif
        for (int t = 0; t < count; ++t) {
            float* out = stage_embedding_ + static_cast<std::size_t>(t) * n;
            if (const float* row = embedded.row(first, static_cast<std::uint32_t>(t), n))
                std::copy(row, row + n, out);
            else row_decode(static_cast<const std::uint8_t*>(w_.embedding.data) + tokens[t] * stride,
                            w_.embedding.type, n, out);
        }
        if (draft_.on && sequence.held) feed_held(sequence, stage_embedding_);
        check(flyweight_gpu_upload(partial_, stage_embedding_,
                                   static_cast<std::uint64_t>(count) * n * sizeof(float), stream_),
              "upload embeddings");
        launch("mistral5_lane_init", tiles(n, 256), count, 256, 0, partial_, lanes_, n,
               static_cast<int>(g.lanes));
        // Uses are counted in ever larger units rather than by decaying every
        // score; start the units over before they run out of range.
        tick_ *= std::exp2(count / kHalfLife);
        if (tick_ > 1e100) {
            for (auto& score : score_) score /= tick_;
            tick_ = 1.0;
        }
        if (count == 1 || bell) {
            reply_tick_ *= std::exp2(count / kReplyHalfLife);
            if (reply_tick_ > 1e100) {
                for (auto& uses : reply_uses_) uses /= reply_tick_;
                reply_words_ /= reply_tick_;
                reply_tick_ = 1.0;
            }
            reply_words_ += count * reply_tick_;
        } else {
            // The tail is the last chunk's: a later one starts it over.
            prompt_rows_ += count;
            tail_rows_ = std::min(count, kTailRows);
            std::fill(tail_uses_.begin(), tail_uses_.end(), 0.0f);
        }
        last_token_ = tokens[count - 1];
        if (bell) {
            try {
                forward_bell(sequence, count, logits, started);
            } catch (...) {
                release_bell();
                throw;
            }
            return;
        }
        int admissions = kAdmitPerChunk;

        // The chunk buffers a graph names are the base ones: not while lent.
        std::uint64_t* graphs = nullptr;
        if (graphs_on_ && count == 1 && !lent_slots_) {
            if (graphs_.empty()) graphs_.assign(sequences_.size() * blocks_.size() * kSegments, 0);
            graphs = graphs_.data() + (&sequence - sequences_.data()) * blocks_.size() * kSegments;
        }
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const auto& layout = w_.blocks[b].layout;
            const auto& block = blocks_[b];
            const auto graph = [&](Segment segment) { return graphs ? graphs + b * kSegments + segment : nullptr; };
            const bool experts = layout.feed == Feed::experts;
            // With a single micro-batch the shared expert can run while the
            // host is still looking at the routes.
            const bool early = experts && count <= micro_;
            if (experts) {
                replay(graph(kRouting), [&] { queue_routing(b, count); });
                routed(b, count);
            }
            if (layout.mixer == Mixer::attention) {
                each_micro(count, [&](int at, int rows) {
                    read(at, rows, block.mixer_lanes.read, block.mixer_norm, input_);
                    attention(block, sequence.blocks[b], static_cast<int>(sequence.position) + at, rows);
                    write(at, rows, block.mixer_lanes, 0);
                });
            }
            if (layout.mixer == Mixer::delta || layout.feed == Feed::dense || early) {
                replay(graph(kMixerFeed), [&] {
                    if (layout.mixer == Mixer::delta) {
                        each_micro(count, [&](int at, int rows) {
                            read(at, rows, block.mixer_lanes.read, block.mixer_norm, input_);
                            delta(block, sequence.blocks[b], rows);
                            write(at, rows, block.mixer_lanes, 0);
                        });
                    }
                    if (layout.feed == Feed::dense) {
                        each_micro(count, [&](int at, int rows) {
                            feed_forward(b, at, rows);
                            write(at, rows, block.feed_lanes, 0);
                        });
                    } else if (early) {
                        feed_forward(b, 0, count);
                    }
                });
            }
            if (experts) {
                const std::uint64_t host = run_experts(b, count, admissions);
                replay(graph(host ? kCombineHost : kCombine), [&] {
                    each_micro(count, [&](int at, int rows) {
                        if (!early) feed_forward(b, at, rows);
                        combine(b, at, rows, host);
                        write(at, rows, block.feed_lanes, second_);
                    });
                });
            }
        }
        if (draft_.on) feed_draft(sequence, count);
        sequence.position += static_cast<std::uint32_t>(count);
        if (timed) {
            check(flyweight_gpu_stream_sync(stream_), "finish the forward");
            std::fprintf(stderr, "[flyweight] mistral5 timing: %d rows %.3f s; host waits for routes %.3f, "
                         "stages %llu experts %.3f, waits for the ring %.3f, computes experts %.3f\n",
                         count, now() - started, timing_.routes, static_cast<unsigned long long>(timing_.uploads),
                         timing_.stage, timing_.ring, timing_.host);
        }
        if (!logits) {
            // Push the tail of the chunk to the device (WDDM batches commands).
            flyweight_gpu_stream_query(stream_);
            return;
        }
        read(count - 1, 1, readout_, output_norm_, input_);
        project(output_, input_, logits_, 1);
        const std::uint64_t bytes = static_cast<std::uint64_t>(g.vocab) * sizeof(float);
        check(flyweight_gpu_download(stage_logits_, logits_, bytes, stream_), "download logits");
        const double queued = step ? now() : 0.0;
        check(flyweight_gpu_stream_sync(stream_), "finish the forward");
        std::memcpy(logits, stage_logits_, bytes);
        if (step) count_step(started, queued);
    }

    void count_step(double started, double queued) {
        const double done = now();
        steps_.total += done - started;
        steps_.tail += done - queued;
        steps_.routes += timing_.routes;
        steps_.host += timing_.host;
        steps_.stage += timing_.stage + timing_.ring;
        steps_.uploads += timing_.uploads;
        if (++steps_.tokens < 128) return;
        const double ms = 1000.0 / steps_.tokens;
        const auto hits = hits_ - steps_.hits, misses = misses_ - steps_.misses;
        std::fprintf(stderr, "[flyweight] mistral5 timing: 128 steps of %.2f ms; waits for routes "
                     "%.2f, computes experts %.2f, waits for the logits %.2f, stages %.1f experts %.2f, "
                     "queues %.2f; %.1f%% of the experts cached\n",
                     steps_.total * ms, steps_.routes * ms, steps_.host * ms, steps_.tail * ms,
                     steps_.uploads * ms / 1000.0, steps_.stage * ms,
                     (steps_.total - steps_.routes - steps_.host - steps_.tail - steps_.stage) * ms,
                     hits + misses ? 100.0 * hits / (hits + misses) : 0.0);
        steps_ = StepTiming{};
        steps_.hits = hits_;
        steps_.misses = misses_;
    }

    // --- The decode doorbell --------------------------------------------------
    //
    // The forward above asks the host where each layer's experts are, so a
    // token stops 28 times until the routes have come over, been looked up and
    // the kernels been queued; under WDDM that was a third of a token. Here the
    // device looks them up itself (mistral5_bell_publish), rings a word in
    // mapped memory, and waits for the host's sums only where it adds them
    // (mistral5_bell_wait). Nothing the host queues depends on the routes: the
    // whole token goes out as a few graphs, cut at the attention mixers, whose
    // arguments move with the position. FLYWEIGHT_DOORBELL=0 turns it off.
    //
    // The experts a token moves into the cache are chosen once its last layer
    // is served, and copied while the device finishes the token. The device
    // table names them at the start of the second token after, whatever the
    // copies took, so that a run repeats. Nothing overwrites an expert on its
    // way out before that: it only then gives its slot to the ring.

    // Mapped block: the device's ring, the host's answer, then the layer's
    // routes, mask, latents and sums, table changes and the logits.
    static constexpr std::uint64_t kBellFlag = 64, kBellIds = 128, kBellWeights = 384,
                                   kBellMask = 640, kBellKeys = 704, kBellMatrices = 1024,
                                   kBellVectors = 2048;
    static constexpr int kBellRoutes = 64, kBellRows = 2;
    struct Admission { int key, victim, slot; RingEntry* entry; };
    struct Bell {
        bool on = false, table_stale = true, seq_stale = true;
        std::uint8_t* host = nullptr;
        std::uint64_t device = 0, latents = 0, sums = 0, logits = 0;    // offsets but the first
        std::uint64_t* table_stage = nullptr;
        std::uint32_t* seq_stage = nullptr;
        std::uint64_t table = 0, seq = 0, ups = 0, downs = 0, rows = 0, loaded = 0;
        std::uint32_t rung = 0;             // the ring of the last token's last layer
        std::vector<std::size_t> layers;    // blocks with routed experts, in order
        std::vector<std::uint64_t> graphs;  // per sequence and span
        std::vector<Admission> waiting, latest;
        std::vector<std::uint8_t> moving;   // by key: on its way in or out
        std::vector<int> misses;
    } bell_;

    // While Windows moves video memory (it cuts this process's budget when
    // another program wants some), a launch can block until the device is idle.
    // The device never is while a kernel waits for this host's answer, and the
    // blocked thread is the one that answers: a reply stopped for good. So the
    // rings of a token are a job any thread can serve, and one that wakes
    // every few milliseconds serves those the main thread leaves.
    struct Rescue {
        std::thread thread;
        std::mutex lock;                    // guards what follows but `beat`
        std::condition_variable wake;
        bool stop = false, idle = false, active = false, guess = false, told = false;
        std::uint32_t base = 0;             // the ring before the job's first
        std::size_t queued = 0, served = 0;
        int rows = 1;
        std::exception_ptr failed;
        std::atomic<std::uint32_t> beat{0}; // moves whenever the main thread gets on
        bool block = false;                 // tests: the main thread blocks as above
    } rescue_;

    void start_rescue() {
        const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_BELL_BLOCK");
        rescue_.block = setting && setting[0] == '1';
        rescue_.thread = std::thread([this] { watch_rings(); });
    }
    void stop_rescue() {
        if (!rescue_.thread.joinable()) return;
        {
            std::lock_guard<std::mutex> hold(rescue_.lock);
            rescue_.stop = true;
        }
        rescue_.wake.notify_one();
        rescue_.thread.join();
    }
    void begin_rings(int rows, bool guess) {
        bool sleeping;
        {
            std::lock_guard<std::mutex> hold(rescue_.lock);
            rescue_.active = true;
            rescue_.guess = guess;
            rescue_.base = bell_.rung;
            rescue_.queued = rescue_.served = 0;
            rescue_.rows = rows;
            rescue_.failed = nullptr;
            sleeping = rescue_.idle;
        }
        if (sleeping) rescue_.wake.notify_one();
    }
    void end_rings() {
        std::lock_guard<std::mutex> hold(rescue_.lock);
        rescue_.active = false;
    }
    // Before the launches that ring `count` times more.
    void expect_rings(std::size_t count) {
        rescue_.beat.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> hold(rescue_.lock);
        rescue_.queued += count;
    }
    bool ring_ready() const {   // lock held
        return rescue_.served < rescue_.queued &&
               rang(rescue_.base + static_cast<std::uint32_t>(rescue_.served) + 1);
    }
    void serve_ring() {         // lock held
        const auto ring = rescue_.base + static_cast<std::uint32_t>(rescue_.served) + 1;
        if (rescue_.guess) serve_guess(ring);
        else serve(rescue_.served, ring, rescue_.rows);
        ++rescue_.served;
    }
    // What has rung so far; with `all`, every ring expected.
    void serve_rings(bool all) {
        rescue_.beat.fetch_add(1, std::memory_order_relaxed);
        for (;;) {
            std::uint32_t next;
            {
                std::lock_guard<std::mutex> hold(rescue_.lock);
                if (rescue_.failed) std::rethrow_exception(rescue_.failed);
                while (ring_ready()) serve_ring();
                if (!all || rescue_.served == rescue_.queued) return;
                next = rescue_.base + static_cast<std::uint32_t>(rescue_.served) + 1;
            }
            await_ring(next);   // without the lock: its query can block too
            rescue_.beat.fetch_add(1, std::memory_order_relaxed);
        }
    }
    void block_for_test() const {
        if (rescue_.block) check(flyweight_gpu_stream_sync(stream_), "block as a launch can");
    }
    void watch_rings() {
        constexpr int kIdlePolls = 256;
        std::unique_lock<std::mutex> hold(rescue_.lock);
        int quiet = 0;
        bool late = false;      // the next ring had rung at the last look already
        std::uint32_t base = 0, beat = 0;
        std::size_t served = 0;
        while (!rescue_.stop) {
            if (!rescue_.active && ++quiet > kIdlePolls) {
                rescue_.idle = true;
                rescue_.wake.wait(hold, [&] { return rescue_.stop || rescue_.active; });
                rescue_.idle = false;
                late = false;
                quiet = 0;
                continue;
            }
            if (rescue_.active) quiet = 0;
            const bool ready = rescue_.active && !rescue_.failed && ring_ready();
            const auto now_beat = rescue_.beat.load(std::memory_order_relaxed);
            if (ready && late && base == rescue_.base && served == rescue_.served && beat == now_beat) {
                rescue();
                late = false;
                continue;
            }
            late = ready;
            base = rescue_.base;
            served = rescue_.served;
            beat = now_beat;
            hold.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            hold.lock();
        }
    }
    // Lock held: serve in the main thread's place until it gets on.
    void rescue() {
        const auto beat = rescue_.beat.load(std::memory_order_relaxed);
        if (!rescue_.told) {
            rescue_.told = true;
            std::fprintf(stderr, "[flyweight] mistral5: a GPU launch is blocked while video memory "
                                 "moves; another thread computes the experts it waits for\n");
        }
        try {
            while (rescue_.served < rescue_.queued && !rescue_.stop &&
                   beat == rescue_.beat.load(std::memory_order_relaxed)) {
                if (ring_ready()) serve_ring();
                else std::this_thread::yield();
            }
        } catch (...) {
            rescue_.failed = std::current_exception();
            // Let the device through, or the main thread never hears of it.
            bell_word(kBellFlag) = rescue_.base + static_cast<std::uint32_t>(rescue_.queued);
        }
    }

    std::uint64_t two_logits_ = 0;
    void prepare_bell() {
        const char* setting = std::getenv("FLYWEIGHT_DOORBELL");
        if ((setting && setting[0] == '0') || flyweight_backend_is_cpu() || flyweight_gpu_is_hip() ||
            !device_experts_ || host_layers_ || !cache_slots_ ||
            !flyweight_gpu_kernel_available("mistral5_bell_publish") ||
            !flyweight_gpu_kernel_available("mistral5_bell_wait") ||
            !flyweight_gpu_kernel_available("mistral5_bell_apply") ||
            !flyweight_gpu_kernel_available("qwen_copy_vector"))
            return;
        const std::uint64_t latent = expert_layers_[0]->latent, total = slot_of_.size();
        for (const auto* layer : expert_layers_)
            if (layer->used * kBellRows > kBellRoutes || latent % 4) return;
        bell_.latents = kBellVectors;
        bell_.sums = bell_.latents + align(kBellRows * latent * sizeof(float));
        bell_.logits = bell_.sums + align(kBellRows * latent * sizeof(float));
        void* host = nullptr;
        if (flyweight_gpu_host_alloc_mapped(bell_.logits + kBellRows * w_.geometry.vocab * sizeof(float), &host,
                                            &bell_.device) != 0 || !host)
            return;
        host_memory_.push_back(host);
        bell_.host = static_cast<std::uint8_t*>(host);
        bell_.table_stage = alloc_host<std::uint64_t>(total);
        bell_.seq_stage = alloc_host<std::uint32_t>(1);
        bell_.table = alloc(total * 8);
        bell_.seq = alloc(256);
        bell_.ups = alloc(kBellRoutes * 8);
        bell_.downs = alloc(kBellRoutes * 8);
        bell_.rows = alloc(kBellRoutes * 4);
        std::int32_t row_of[kBellRoutes];
        for (int r = 0; r < kBellRoutes; ++r)
            row_of[r] = std::min(r / static_cast<int>(expert_layers_[0]->used), kBellRows - 1);
        check(flyweight_gpu_upload_sync(bell_.rows, row_of, sizeof(row_of)), "upload rows");
        two_logits_ = alloc(kBellRows * w_.geometry.vocab * sizeof(float));
        bell_.loaded = create_event();
        bell_.moving.assign(total, 0);
        for (std::size_t b = 0; b < blocks_.size(); ++b)
            if (blocks_[b].expert_layer >= 0) bell_.layers.push_back(b);
        start_rescue();
        bell_.on = true;
    }
    template <typename T> T* bell_at(std::uint64_t offset) const {
        return reinterpret_cast<T*>(bell_.host + offset);
    }
    volatile std::uint32_t& bell_word(std::uint64_t offset) const {
        return *reinterpret_cast<volatile std::uint32_t*>(bell_.host + offset);
    }

    // Put admissions on the host's books, as the device table shows them or is
    // about to.
    void book(std::vector<Admission>& admissions) {
        for (const auto& move : admissions) {
            int slot = move.slot;
            if (move.victim >= 0) {
                slot = slot_of_[move.victim];
                forget(move.victim);
                bell_.moving[move.victim] = 0;
            }
            bell_.moving[move.key] = 0;
            slot_of_[move.key] = move.entry->slot;
            resident_at_[move.key] = static_cast<int>(resident_.size());
            resident_.push_back(move.key);
            move.entry->slot = slot;
        }
        admissions.clear();
    }
    // Before anything but a doorbell token uses or changes the cache.
    void settle_admissions() {
        if (!bell_.on) return;
        bell_.table_stale = true;
        book(bell_.waiting);
        book(bell_.latest);
    }

    void reset_ring() {
        if (!bell_.seq_stale) return;
        *bell_.seq_stage = bell_.rung;
        bell_word(0) = bell_.rung;
        bell_word(kBellFlag) = bell_.rung;
        check(flyweight_gpu_upload(bell_.seq, bell_.seq_stage, 4, stream_), "reset the doorbell");
        bell_.seq_stale = false;
    }
    // The device's residency table for this token.
    void update_table() {
        reset_ring();
        if (bell_.table_stale) {
            book(bell_.waiting);
            book(bell_.latest);
            for (std::size_t key = 0; key < slot_of_.size(); ++key)
                bell_.table_stage[key] = slot_of_[key] < 0 ? 0 : slot_address(slot_of_[key]);
            // Whatever is still being copied has to be there first.
            check(flyweight_gpu_event_record(bell_.loaded, copy_stream_), "record event");
            check(flyweight_gpu_stream_wait_event(stream_, bell_.loaded), "wait for experts");
            std::fill(pending_.begin(), pending_.end(), 0);
            check(flyweight_gpu_upload(bell_.table, bell_.table_stage, slot_of_.size() * 8, stream_),
                  "upload the expert table");
            bell_.table_stale = false;
            return;
        }
        if (!bell_.waiting.empty()) {
            auto* keys = bell_at<std::int32_t>(kBellKeys);
            auto* matrices = bell_at<std::uint64_t>(kBellMatrices);
            int count = 0;
            for (const auto& move : bell_.waiting) {
                keys[count] = move.key;
                matrices[count++] = slot_address(move.entry->slot);
                pending_[move.entry->slot] = 0;
                if (move.victim < 0) continue;
                keys[count] = move.victim;
                matrices[count++] = 0;
            }
            check(flyweight_gpu_stream_wait_event(stream_, bell_.waiting.back().entry->uploaded),
                  "wait for an expert");
            launch("mistral5_bell_apply", 1, 1, 64, 0, bell_.table, bell_.device + kBellKeys,
                   bell_.device + kBellMatrices, count);
            book(bell_.waiting);
        }
        std::swap(bell_.waiting, bell_.latest);
    }

    // A block up to its mixer: the routes, and the ring that hands the host
    // the experts the device has not got.
    void bell_route(std::size_t b, int rows) const {
        const auto& block = blocks_[b];
        const auto& layer = w_.blocks[b].experts;
        read(0, rows, block.shortcut_read, block.shortcut_norm, input_);
        project(block.router, input_, router_logits_, rows);
        launch("mistral5_route", rows, 1, 256, 0, router_logits_, block.router_bias, ids_, weights_,
               static_cast<int>(layer.count), static_cast<int>(layer.used), layer.scale);
        project(block.latent_down, input_, latents_, rows);
        launch("mistral5_bell_publish", 1, 1, 256, 0, ids_, weights_, latents_,
               bell_.table + static_cast<std::uint64_t>(block.expert_layer) * layer.count * 8,
               bell_.ups, bell_.downs, mask_, bell_.device + kBellIds, bell_.device + kBellWeights,
               bell_.device + kBellMask, bell_.device + bell_.latents, bell_.device, bell_.seq,
               down_offset_, rows * static_cast<int>(layer.used), rows * static_cast<int>(layer.latent),
               static_cast<int>(layer.count));
    }
    // The block from a DeltaNet mixer on, or from behind an attention mixer.
    void bell_block(std::size_t b, const BlockCache& cache, int rows) const {
        const auto& block = blocks_[b];
        const auto& layout = w_.blocks[b].layout;
        if (layout.mixer == Mixer::delta) {
            read(0, rows, block.mixer_lanes.read, block.mixer_norm, input_);
            delta(block, cache, rows);
            write(0, rows, block.mixer_lanes, 0);
        }
        if (layout.feed == Feed::none) return;
        feed_forward(b, 0, rows);
        if (layout.feed == Feed::dense) {
            write(0, rows, block.feed_lanes, 0);
            return;
        }
        const auto& layer = w_.blocks[b].experts;
        const int L = static_cast<int>(layer.latent), F = static_cast<int>(layer.hidden);
        const int used = rows * static_cast<int>(layer.used);
        const std::uint64_t none = 0;
        launch("mistral5_expert_rows", tiles(F, 8), used, 256, 0, bell_.ups, bell_.rows, none, latents_,
               expert_hidden_, L, F, 1, layer.clamp, static_cast<int>(layer.up_type));
        launch("mistral5_expert_rows", tiles(L, 8), used, 256, 0, bell_.downs, none, none,
               expert_hidden_, partial_, F, L, 0, 0.0f, static_cast<int>(layer.down_type));
        launch("mistral5_bell_wait", 1, 1, 256, 0, bell_.device + kBellFlag, bell_.seq,
               bell_.device + bell_.sums, host_sums_, rows * L);
        combine(b, 0, rows, host_sums_);
        write(0, rows, block.feed_lanes, second_);
    }

    bool rang(std::uint32_t ring) const {
        return static_cast<std::int32_t>(bell_word(0) - ring) >= 0;
    }
    void await_ring(std::uint32_t ring) const {
        // A ring that is slow to come is work Windows has not submitted, which
        // a query pushes out, or a stream that failed.
        double asked = 0.0;
        for (std::uint32_t spins = 1; !rang(ring); ++spins) {
            qwen_cpu_relax();
            if (spins & 1023u) continue;
            const double t = now();
            if (t - asked < 0.002) continue;
            asked = t;
            const int state = flyweight_gpu_stream_query(stream_);
            if (state != 1 && !rang(ring))
                throw std::runtime_error("mistral5 GPU error: an expert layer never asked for its experts");
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    // Compute what layer `index` of the token misses, once it has rung.
    void serve(std::size_t index, std::uint32_t ring, int rows) {
        const std::size_t b = bell_.layers[index];
        const auto& layer = w_.blocks[b].experts;
        double mark = timing_.on ? now() : 0.0;
        await_ring(ring);
        if (timing_.on) { const double t = now(); timing_.routes += t - mark; mark = t; }
        const auto* ids = bell_at<const std::int32_t>(kBellIds);
        const auto* mask = bell_at<const std::uint8_t>(kBellMask);
        const int used = rows * static_cast<int>(layer.used);
        for (int k = 0; k < used; ++k)
            if (ids[k] < 0 || ids[k] >= static_cast<int>(layer.count))
                throw std::runtime_error("mistral5 router returned an invalid expert");
        int routed[kBellRoutes];
        std::uint8_t cached[kBellRoutes];
        std::copy(ids, ids + used, routed);
        std::copy(mask, mask + used, cached);
        host_experts_.run(layer, rows, routed, bell_at<const float>(kBellWeights), cached,
                          bell_at<const float>(bell_.latents), bell_at<float>(bell_.sums));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bell_word(kBellFlag) = ring;
        if (timing_.on) timing_.host += now() - mark;
        // The books, while the device goes on.
        if (route_trace_) {
            const std::int32_t head[3] = {static_cast<std::int32_t>(b), rows, used / rows};
            std::fwrite(head, 4, 3, route_trace_);
            std::fwrite(routed, 4, used, route_trace_);
        }
        const int base = blocks_[b].expert_layer * static_cast<int>(layer.count);
        for (int k = 0; k < used; ++k) {
            const int key = base + routed[k];
            score_[key] += tick_;
            reply_uses_[key] += reply_tick_;
            ++(cached[k] ? hits_ : misses_);
            if (!cached[k]) bell_.misses.push_back(key);
        }
    }

    // Move what the host computed for this token and the ranking now puts
    // ahead of the weakest cached expert over to the device.
    void admit_misses() {
        const int experts = static_cast<int>(expert_layers_[0]->count);
        int chosen[kAdmitPerChunk], count = 0;
        const std::size_t first = bell_.latest.size();
        for (const int key : bell_.misses) {
            if (count == kAdmitPerChunk) break;
            if (bell_.moving[key]) continue;
            Admission move{key, -1, -1, nullptr};
            if (!free_slots_.empty()) {
                move.slot = free_slots_.back();
                free_slots_.pop_back();
            } else {
                for (const int other : resident_)
                    if (!bell_.moving[other] && (move.victim < 0 || score_[other] < score_[move.victim]))
                        move.victim = other;
                if (move.victim < 0) break;
                if (score_[key] <= score_[move.victim] + kAdmitMargin * tick_) continue;
                bell_.moving[move.victim] = 1;
            }
            bell_.moving[key] = 1;
            bell_.latest.push_back(move);
            chosen[count++] = key;
        }
        bell_.misses.clear();
        for (int at = 0; at < count;) {
            const int layer = chosen[at] / experts;
            int ids[kAdmitPerChunk], taken = 0;
            while (at + taken < count && chosen[at + taken] / experts == layer) {
                ids[taken] = chosen[at + taken] % experts;
                ++taken;
            }
            RingEntry* entries[kAdmitPerChunk];
            upload_experts(*expert_layers_[layer], ids, taken, entries);
            for (int i = 0; i < taken; ++i) bell_.latest[first + at + i].entry = entries[i];
            at += taken;
        }
    }

    void forward_bell(Sequence& sequence, int rows, float* logits, double started) {
        const auto& g = w_.geometry;
        update_table();
        std::size_t queued = 0, span = 0;
        bell_.misses.clear();
        begin_rings(rows, false);
        const std::size_t blocks = blocks_.size(), spans = blocks + 1;
        if (bell_.graphs.empty()) {
            bell_.graphs.assign(sequences_.size() * spans * kBellRows, 0);
        }
        auto* graphs = bell_.graphs.data() + ((&sequence - sequences_.data()) * kBellRows + rows - 1) * spans;
        // Each span: the rest of an attention block, whole blocks, and the
        // next attention block's routes.
        for (std::size_t from = 0, at = 0;; ++span) {
            bool resumes = span > 0;
            for (at = from; at < blocks; ++at)
                if (w_.blocks[at].layout.mixer == Mixer::attention && !(resumes && at == from)) break;
            const std::size_t until = at;
            std::size_t rings = 0;
            for (std::size_t b = from; b < std::min(until + 1, blocks); ++b)
                if (blocks_[b].expert_layer >= 0 && !(resumes && b == from)) ++rings;
            queued += rings;
            expect_rings(rings);
            replay(graphs_on_ ? graphs + span : nullptr, [&] {
                for (std::size_t b = from; b < until; ++b) {
                    if (blocks_[b].expert_layer >= 0 && !(resumes && b == from)) bell_route(b, rows);
                    bell_block(b, sequence.blocks[b], rows);
                }
                if (until < blocks) {
                    if (blocks_[until].expert_layer >= 0) bell_route(until, rows);
                    return;
                }
                read(0, rows, readout_, output_norm_, input_);
                project(output_, input_, two_logits_, rows);
                launch("qwen_copy_vector", tiles(rows * g.vocab, 256), 1, 256, 0, two_logits_,
                       bell_.device + bell_.logits, static_cast<int>(rows * g.vocab));
            });
            if (until < blocks) {
                const auto& block = blocks_[until];
                read(0, rows, block.mixer_lanes.read, block.mixer_norm, input_);
                attention(block, sequence.blocks[until], static_cast<int>(sequence.position), rows);
                write(0, rows, block.mixer_lanes, 0);
            }
            flyweight_gpu_stream_query(stream_);    // push what is queued to the device
            block_for_test();
            serve_rings(false);
            if (until == blocks) break;
            from = until;
        }
        serve_rings(true);
        end_rings();
        bell_.rung += static_cast<std::uint32_t>(queued);
        if (draft_.on) {    // input_ still holds what the output table read
            check(flyweight_gpu_copy_device(sequence.held_rows, input_, rows * g.hidden * sizeof(float), stream_),
                  "hold the hidden states");
            sequence.held = static_cast<std::uint32_t>(rows);
            sequence.held_token = last_token_;
        }
        admit_misses();
        const double tail = timing_.on ? now() : 0.0;
        check(flyweight_gpu_stream_sync(stream_), "finish the forward");
        std::memcpy(logits, bell_.host + bell_.logits + (rows - 1) * static_cast<std::uint64_t>(g.vocab) * sizeof(float),
                    static_cast<std::uint64_t>(g.vocab) * sizeof(float));
        if (first_logits_ && rows == kBellRows)
            std::memcpy(first_logits_, bell_.host + bell_.logits, static_cast<std::uint64_t>(g.vocab) * sizeof(float));
        sequence.position += rows;
        if (timing_.on) count_step(started, tail);
    }
    // After an error: let whatever waits for the host go on, with what it
    // finds, and start counting afresh.
    void release_bell() {
        end_rings();
        bell_.rung += static_cast<std::uint32_t>(bell_.layers.size());
        bell_word(kBellFlag) = bell_.rung;
        flyweight_gpu_stream_sync(stream_);
        bell_.seq_stale = bell_.table_stale = true;
        // Admissions whose copy was never queued.
        auto& latest = bell_.latest;
        for (const auto& move : latest) {
            if (move.entry) continue;
            bell_.moving[move.key] = 0;
            if (move.victim >= 0) bell_.moving[move.victim] = 0;
            else free_slots_.push_back(move.slot);
        }
        latest.erase(std::remove_if(latest.begin(), latest.end(),
                                    [](const Admission& move) { return !move.entry; }), latest.end());
    }

    // --- The draft block --------------------------------------------------------
    //
    // It reads position t's final hidden state beside the embedding of token
    // t + 1 and guesses token t + 2. Its attention covers its own inputs at
    // every earlier position, so each token passes through its first half; the
    // rest runs only for a guess. Its experts stay with the host.

    static constexpr int kPickBlocks = 32;     // what qwen_logits_top_merge folds
    bool draft_fits() const {
        const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_DRAFT");
        const auto& own = w_.draft.block.experts;
        return w_.draft.present && !(setting && setting[0] == '0') &&
               w_.geometry.index_heads && own.used * 2 <= static_cast<std::uint32_t>(kBellRoutes);
    }
    std::uint64_t draft_bytes() const {
        return align(kMicro * 4ull * w_.geometry.hidden * sizeof(float)) + 4096 +
               w_.draft.block.experts.count * 8ull;
    }
    void load_draft() {
        const std::uint64_t n = w_.geometry.hidden, row = n * sizeof(float);
        draft_.embedding = alloc(kMicro * row);
        draft_.input = alloc(kMicro * 2 * row);
        draft_.x = alloc(kMicro * row);
        const std::uint64_t table = w_.draft.block.experts.count * 8ull;
        draft_.table = alloc(table);
        check(flyweight_gpu_memset(draft_.table, 0, table, stream_), "clear the draft's table");
        draft_.parts = alloc(kPickBlocks * 12);
        const int vocab = static_cast<int>(w_.geometry.vocab);
        draft_.words = std::min(vocab, 65536);
        if (const char* setting = std::getenv("FLYWEIGHT_MISTRAL5_DRAFT_WORDS"))
            draft_.words = std::clamp(std::atoi(setting), 256, vocab);
        draft_.stage = alloc_host<float>(2 * n);
        void* host = nullptr;
        if (flyweight_gpu_host_alloc_mapped(256, &host, &draft_.picked_at) != 0 || !host)
            throw std::runtime_error("cannot allocate mapped host memory");
        host_memory_.push_back(host);
        draft_.picked = static_cast<std::uint8_t*>(host);
    }
    void norm_rows(std::uint64_t rows_at, std::uint64_t gain, std::uint64_t out, int rows) const {
        const auto& g = w_.geometry;
        launch("mistral5_lane_read", rows, 1, 256, 0, rows_at, draft_.unit, gain, out,
               static_cast<int>(g.hidden), 1, g.norm_epsilon);
    }
    // draft_.x for `rows` positions; the embeddings are in draft_.embedding.
    void draft_inputs(std::uint64_t hidden, int rows) const {
        const auto& g = w_.geometry;
        launch("mistral5_draft_input", rows, 1, 256, 0, draft_.embedding, hidden, draft_.embed_norm,
               draft_.hidden_norm, draft_.input, static_cast<int>(g.hidden), g.norm_epsilon);
        project(draft_.proj, draft_.input, draft_.x, rows);
    }
    // Keys and values of draft_.x for the positions from `position` on.
    void draft_append(const BlockCache& cache, int position, int rows) const {
        norm_rows(draft_.x, draft_.block.mixer_norm, input_, rows);
        project(draft_.block.mixer_in, input_, raw_, rows);
        append(draft_.block, cache, position, rows);
    }
    void embed(std::uint32_t token, float* out) const {
        const int n = static_cast<int>(w_.geometry.hidden);
        row_decode(static_cast<const std::uint8_t*>(w_.embedding.data) + token * row_bytes(w_.embedding.type, n),
                   w_.embedding.type, n, out);
    }
    // The held rows' next embeddings: the token between two, then `next`.
    void upload_next(const Sequence& sequence, const float* next) {
        const std::size_t n = w_.geometry.hidden;
        if (sequence.held == 2) embed(sequence.held_token, draft_.stage);
        std::copy(next, next + n, draft_.stage + (sequence.held - 1) * n);
        check(flyweight_gpu_upload(draft_.embedding, draft_.stage, sequence.held * n * sizeof(float), stream_),
              "upload the draft's embeddings");
    }
    void feed_held(Sequence& sequence, const float* next) {
        const int rows = static_cast<int>(sequence.held);
        upload_next(sequence, next);
        draft_inputs(sequence.held_rows, rows);
        draft_append(sequence.draft, static_cast<int>(sequence.position) - rows, rows);
        sequence.held = 0;
    }
    // Behind a chunk's last block: every token but the last has its next one.
    void feed_draft(Sequence& sequence, int count) {
        const std::uint64_t n = w_.geometry.hidden, row = n * sizeof(float);
        each_micro(count, [&](int at, int rows) {
            read(at, rows, readout_, output_norm_, input_);
            if (at + rows == count) {
                check(flyweight_gpu_copy_device(sequence.held_rows, input_ + (rows - 1) * row, row, stream_),
                      "hold the hidden state");
                if (!--rows) return;
            }
            check(flyweight_gpu_upload(draft_.embedding, stage_embedding_ + (at + 1) * n, rows * row, stream_),
                  "upload the draft's embeddings");
            draft_inputs(input_, rows);
            draft_append(sequence.draft, static_cast<int>(sequence.position) + at, rows);
        });
        sequence.held = 1;
    }
    void queue_guess(Sequence& sequence, std::uint32_t token) {
        const auto& g = w_.geometry;
        const auto& block = draft_.block;
        const auto& layer = w_.draft.block.experts;
        const int n = static_cast<int>(g.hidden), L = static_cast<int>(layer.latent);
        const int rows = static_cast<int>(sequence.held), used = static_cast<int>(layer.used);
        check(flyweight_gpu_stream_sync(stream_), "finish the previous token");
        reset_ring();
        std::vector<float> next(n);
        embed(token, next.data());
        upload_next(sequence, next.data());
        draft_inputs(sequence.held_rows, rows);
        const std::uint64_t last = static_cast<std::uint64_t>(rows - 1) * n * sizeof(float);
        const std::uint64_t x = draft_.x + last;
        // The routed experts read the block's input, so the host can start
        // on them while the device is at the attention.
        norm_rows(x, block.shortcut_norm, input_, 1);
        project(block.router, input_, router_logits_, 1);
        launch("mistral5_route", 1, 1, 256, 0, router_logits_, block.router_bias, ids_, weights_,
               static_cast<int>(layer.count), used, layer.scale);
        project(block.latent_down, input_, latents_, 1);
        begin_rings(1, true);
        expect_rings(1);
        launch("mistral5_bell_publish", 1, 1, 256, 0, ids_, weights_, latents_, draft_.table,
               bell_.ups, bell_.downs, mask_, bell_.device + kBellIds, bell_.device + kBellWeights,
               bell_.device + kBellMask, bell_.device + bell_.latents, bell_.device, bell_.seq,
               std::uint64_t{0}, used, L, static_cast<int>(layer.count));
        norm_rows(draft_.x, block.mixer_norm, input_, rows);
        attention(block, sequence.draft, static_cast<int>(sequence.position) - rows, rows);
        const std::uint64_t none = 0;
        launch("mistral5_draft_add", tiles(n, 256), 1, 256, 0, x, update_ + last, none, n);
        norm_rows(x, block.feed_norm, input_, 1);
        project(block.up, input_, hidden_, 1);
        launch("mistral5_activate", tiles(block.up.outputs, 256), 1, 256, 0, hidden_, block.up.outputs, g.clamp);
        project(block.down, hidden_, update_, 1);
        launch("mistral5_bell_wait", 1, 1, 256, 0, bell_.device + kBellFlag, bell_.seq,
               bell_.device + bell_.sums, host_sums_, L);
        launch("mistral5_expert_combine", 1, 1, 256, 0, partial_, host_sums_, mask_, weights_,
               block.latent_norm, sums_, used, L, g.norm_epsilon);
        project(block.latent_up, sums_, second_, 1);
        launch("mistral5_draft_add", tiles(n, 256), 1, 256, 0, x, update_, second_, n);
        norm_rows(x, draft_.out_norm, input_, 1);
        Stack words = output_;
        words.outputs = draft_.words;
        project(words, input_, logits_, 1);
        launch("qwen_logits_top_blocks", kPickBlocks, 1, 256, 0, logits_, draft_.words, draft_.parts);
        launch("qwen_logits_top_merge", 1, 1, 32, 0, draft_.parts, int{kPickBlocks}, draft_.picked_at);
        flyweight_gpu_stream_query(stream_);
        block_for_test();
        serve_rings(true);
        end_rings();
        ++bell_.rung;
        check(flyweight_gpu_stream_sync(stream_), "finish the guess");
        sequence.held = 0;
    }
    void serve_guess(std::uint32_t ring) {
        const auto& layer = w_.draft.block.experts;
        const int used = static_cast<int>(layer.used);
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto* ids = bell_at<const std::int32_t>(kBellIds);
        for (int k = 0; k < used; ++k)
            if (ids[k] < 0 || ids[k] >= static_cast<int>(layer.count))
                throw std::runtime_error("mistral5 router returned an invalid expert");
        host_experts_.run(layer, 1, ids, bell_at<const float>(kBellWeights), nullptr,
                          bell_at<const float>(bell_.latents), bell_at<float>(bell_.sums));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bell_word(kBellFlag) = ring;
    }

    void delta(const DeviceBlock& block, const BlockCache& cache, int rows) const {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        project(block.mixer_in, input_, raw_, rows);
        const int channels = static_cast<int>(d.query_size() + d.key_size() + d.value_size());
        const int heads = static_cast<int>(d.heads), key_dim = static_cast<int>(d.key_dim);
        const int value_dim = static_cast<int>(d.value_dim), updates = static_cast<int>(d.updates);
        const int stride = block.mixer_in.outputs;
        if (wy_ && rows >= wy_min_rows_) {
            const int steps = rows * updates;
            const std::uint64_t factors = wy_constants_, zeros = wy_constants_ + d.heads * sizeof(float);
            // The expansion convolves as it reads (convolved_ is the
            // sequential kernel's alone).
            launch("mistral5_delta_expand", steps, heads, 128, 0, raw_, cache.history, block.taps,
                   block.rates, wy_rows_, wy_beta_logits_, wy_decay_logits_, stride, heads, key_dim,
                   value_dim, updates, static_cast<int>(d.update_major), static_cast<int>(g.conv),
                   g.decay_lower_bound);
            launch("mistral5_delta_state_copy", heads * key_dim, 1, 128, 0, cache.delta, wy_state_,
                   key_dim, value_dim, 1);
            const int chunks = static_cast<int>(tiles(steps, 64));
            launch("qwen_delta_wy_scores", chunks, heads, 256, 0, wy_rows_, wy_beta_logits_,
                   wy_decay_logits_, factors, zeros, wy_attn_, wy_pmat_, wy_gcum_, wy_beta_, wy_qinv_,
                   wy_kinv_, steps, heads, heads);
            launch("qwen_delta_wy_solve", chunks, heads, 256, 0, wy_rows_, wy_attn_, wy_gcum_, wy_beta_,
                   wy_kinv_, wy_w_, wy_u_, steps, heads, heads);
            // Value tiles of 32 past value_dim would only carry the padding.
            launch("qwen_delta_state_pass", heads, tiles(value_dim, 32), 256, 0, wy_rows_, wy_pmat_, wy_gcum_,
                   wy_qinv_, wy_kinv_, wy_w_, wy_u_, wy_state_, wy_core_, steps, heads, heads);
            launch("mistral5_delta_state_copy", heads * key_dim, 1, 128, 0, cache.delta, wy_state_,
                   key_dim, value_dim, 0);
            launch("mistral5_delta_finish", rows, heads, 128, 0, wy_core_, raw_, block.gain, mixed_,
                   stride, heads, key_dim, value_dim, updates, g.norm_epsilon);
            launch("mistral5_delta_history", tiles(channels, 256), 1, 256, 0, raw_, cache.history, rows,
                   stride, channels, static_cast<int>(g.conv));
        } else {
            launch("mistral5_delta_convolve", tiles(channels, 256), rows, 256, 0, raw_, cache.history,
                   block.taps, convolved_, block.mixer_in.outputs, channels, static_cast<int>(g.conv));
            const bool keep = rows == kBellRows && kept_;
            const std::uint64_t kept_state = keep ? kept_ + cache.kept : 0;
            const std::uint64_t kept_history = keep ? kept_state + align(delta_bytes()) : 0;
            launch("mistral5_delta_chunk", d.heads, 1, 256, 0, raw_, convolved_, cache.history, cache.delta,
                   block.rates, block.gain, mixed_, rows, stride, heads, key_dim, value_dim, updates,
                   static_cast<int>(d.update_major), static_cast<int>(g.conv), g.decay_lower_bound,
                   g.norm_epsilon, kept_state, kept_history);
        }
        project(block.mixer_out, mixed_, update_, rows);
    }

    // Whether a batch of `queries` rows takes mistral5_attention_mma: f16 or
    // bf16 keys and values of one type, up to 16 heads to a key head, and
    // enough rows to fill the device (decoding keeps the split SIMT kernels).
    // FLYWEIGHT_MISTRAL5_ATTENTION_MMA=0 turns it off.
    bool attention_mma(int queries) const {
        const auto& g = w_.geometry;
        const int head_dim = static_cast<int>(g.head_dim);
        return attention_mma_ && queries >= 16 && key_type_ == value_type_ &&
               (key_type_ == 1 || key_type_ == 2) && g.heads / g.kv_heads <= 16 &&
               (head_dim == 64 || head_dim == 128 || head_dim == 256);
    }

    // raw_'s keys, values and index keys to the cache's rows from `position` on.
    void append(const DeviceBlock& block, const BlockCache& cache, int position, int rows) const {
        const auto& g = w_.geometry;
        const int key_type = key_type_, value_type = value_type_, index_type = index_type_;
        launch("mistral5_attention_append", rows, 1, 128, 0, raw_, block.index_k_norm,
               block.index_k_bias, cache.keys, cache.values, cache.index_keys, static_cast<int>(key_row()),
               static_cast<int>(value_row()), static_cast<int>(index_row()), key_type, value_type, index_type,
               block.mixer_in.outputs, static_cast<int>(g.query_size()), static_cast<int>(g.kv_size()),
               static_cast<int>(g.head_dim), static_cast<int>(g.index_dim), position, g.index_epsilon);
    }

    void attention(const DeviceBlock& block, const BlockCache& cache, int position, int rows) const {
        const auto& g = w_.geometry;
        const int stride = block.mixer_in.outputs, n = static_cast<int>(g.hidden);
        const int heads = static_cast<int>(g.heads), kv_heads = static_cast<int>(g.kv_heads);
        const int head_dim = static_cast<int>(g.head_dim), top_k = static_cast<int>(g.index_top_k);
        const int query_size = static_cast<int>(g.query_size()), kv_size = static_cast<int>(g.kv_size());
        const int index_heads = static_cast<int>(g.index_heads), index_dim = static_cast<int>(g.index_dim);
        const int score_stride = static_cast<int>(capacity_);
        const int key_stride = static_cast<int>(key_row()), value_stride = static_cast<int>(value_row());
        const int index_stride = static_cast<int>(index_row());
        const int key_type = key_type_, value_type = value_type_, index_type = index_type_;
        project(block.mixer_in, input_, raw_, rows);
        append(block, cache, position, rows);
        // Turbo keys are stored rotated: rotate the queries to match.
        if (turbo(key_type_))
            launch("mistral5_rotate_heads", heads, rows, 128, 0, raw_, stride, head_dim, 0u, 0);
        const int per_kv = heads / kv_heads;
        for (int at = 0; at < rows; at += query_rows_) {
            const int queries = std::min(query_rows_, rows - at);
            const int first = position + at + 1;
            const std::uint64_t raw = raw_ + static_cast<std::uint64_t>(at) * stride * sizeof(float);
            // While every query of the batch still sees at most `top_k`
            // positions there is nothing to rank.
            std::uint64_t selected = 0;
            if (first + queries - 1 > top_k) {
                launch("mistral5_layer_norm", queries, 1, 256, 0,
                       input_ + static_cast<std::uint64_t>(at) * n * sizeof(float), block.index_q_norm,
                       block.index_q_bias, second_, n, n, g.index_epsilon);
                project(block.index_query, second_, index_queries_, queries);
                const std::uint64_t mixes =
                    raw + static_cast<std::uint64_t>(query_size + 2 * kv_size + index_dim) * sizeof(float);
                launch("mistral5_index_scores", tiles(first + queries - 1, 64), tiles(queries, 16), 256,
                       0, index_queries_, mixes, cache.index_keys, scores_, index_stride, index_type,
                       queries, stride, index_heads, index_dim, first, score_stride);
                launch("mistral5_index_select", queries, 1, 256, 0, scores_, selected_, first,
                       score_stride, top_k);
                selected = selected_;
            }
            const std::uint64_t mixed = mixed_ + static_cast<std::uint64_t>(at) * query_size * sizeof(float);
            if (attention_mma(queries)) {
                // Enough blocks for about three a multiprocessor, as far as
                // the parts fit where the SIMT path keeps its scores.
                const int visible = std::min(first + queries - 1, top_k);
                const int splits = std::clamp(
                    static_cast<int>(tiles(3 * multiprocessors_, queries * kv_heads)), 1,
                    std::max(1, std::min(top_k / (head_dim + 2), static_cast<int>(tiles(visible, 32)))));
                launch("mistral5_attention_mma", queries, splits * kv_heads, 128, 0, raw, cache.keys,
                       cache.values, selected, mixed, attention_logits_, key_stride, value_stride, key_type,
                       stride, heads, kv_heads, head_dim, first, top_k, splits);
                if (splits > 1)
                    launch("mistral5_attention_merge", queries, heads, head_dim, 0, attention_logits_, mixed,
                           splits, heads, head_dim);
                continue;
            }
            const int position_tiles = static_cast<int>(tiles(std::min(first + queries - 1, top_k), 64));
            launch("mistral5_attention_scores", position_tiles * kv_heads * tiles(per_kv, 16), queries,
                   256, 0, raw, cache.keys, selected, attention_logits_, key_stride, key_type, stride,
                   heads, kv_heads, head_dim, first, top_k, position_tiles);
            // A few rows leave most of the device idle: split their positions
            // until there are about two blocks per multiprocessor.
            const int groups = kv_heads * static_cast<int>(tiles(per_kv, 4));
            const int visible = std::min(first + queries - 1, top_k);
            const int splits = std::max(1, std::min({kValueSplits / queries,
                2 * multiprocessors_ / (groups * queries), static_cast<int>(tiles(visible, 64))}));
            launch("mistral5_attention_values", groups * splits, queries, 256,
                   static_cast<std::uint32_t>(4 * tiles(top_k, splits) * sizeof(float)), attention_logits_,
                   cache.values, selected, mixed, value_stride, value_type, heads, kv_heads, head_dim, first,
                   top_k, splits, attention_parts_);
            if (splits > 1)
                launch("mistral5_attention_reduce", tiles(query_size, 256), queries, 256, 0,
                       attention_parts_, mixed, splits, query_size);
            // Turbo values were summed rotated: rotate the heads' outputs back.
            if (turbo(value_type_))
                launch("mistral5_rotate_heads", heads, queries, 128, 0, mixed, query_size, head_dim,
                       1u, 1);
        }
        project(block.mixer_out, mixed_, update_, rows);
    }

    // The dense feed-forward or the shared expert, into update_.
    void feed_forward(std::size_t b, int at, int rows) const {
        const auto& block = blocks_[b];
        read(at, rows, block.feed_lanes.read, block.feed_norm, input_);
        project(block.up, input_, hidden_, rows);
        const int count = rows * block.up.outputs;
        launch("mistral5_activate", tiles(count, 256), 1, 256, 0, hidden_, count, w_.geometry.clamp);
        project(block.down, hidden_, update_, rows);
    }

    // --- Routed experts --------------------------------------------------------------

    // The router and the latents of a chunk, and their way to the host.
    void queue_routing(std::size_t b, int count) const {
        const auto& block = blocks_[b];
        const auto& layer = w_.blocks[b].experts;
        const std::uint64_t used = layer.used, latent = layer.latent;
        each_micro(count, [&](int at, int rows) {
            read(at, rows, block.shortcut_read, block.shortcut_norm, input_);
            project(block.router, input_, router_logits_, rows);
            launch("mistral5_route", rows, 1, 256, 0, router_logits_, block.router_bias,
                   ids_ + at * used * 4, weights_ + at * used * sizeof(float),
                   static_cast<int>(layer.count), static_cast<int>(layer.used), layer.scale);
            project(block.latent_down, input_, latents_ + at * latent * sizeof(float), rows);
        });
        const std::uint64_t routes = count * used;
        check(flyweight_gpu_download(stage_ids_, ids_, routes * 4, stream_), "download routes");
        check(flyweight_gpu_download(stage_weights_, weights_, routes * sizeof(float), stream_),
              "download routes");
        check(flyweight_gpu_download(stage_latents_, latents_, count * latent * sizeof(float), stream_),
              "download routes");
    }
    void routed(std::size_t b, int count) const {
        const auto& layer = w_.blocks[b].experts;
        const std::uint64_t latent = layer.latent;
        check(flyweight_gpu_event_record(routed_event_, stream_), "record event");
        // The routed experts read nothing the mixer writes, so they may start
        // as soon as their inputs are here, and their uploads with them.
        if (blocks_[b].expert_layer >= 0) {
            if (mx_layer(layer) && count > 1)
                launch("mistral5_quantize_mx8_rows", tiles(latent, 256), count, 256, 0, latents_, latent_q8_,
                       latent_q8_scales_, static_cast<int>(latent));
            else if (expert_mmq_ && count > 1)
                launch("quantize_q8_blocks_rows", tiles(latent, 256), count, 256, 0, latents_, latent_q8_,
                       latent_q8_scales_, static_cast<int>(latent), static_cast<int>(latent / 32));
            check(flyweight_gpu_event_record(experts_ready_, stream_), "record event");
        }
    }

    void combine(std::size_t b, int at, int rows, std::uint64_t host) const {
        const auto& layer = w_.blocks[b].experts;
        const std::uint64_t used = layer.used, latent = layer.latent, F = sizeof(float);
        const std::uint64_t first = static_cast<std::uint64_t>(at);
        launch("mistral5_expert_combine", rows, 1, 256, 0, partial_ + first * used * latent * F,
               host ? host + first * latent * F : 0, mask_ + first * used,
               weights_ + first * used * F, blocks_[b].latent_norm, sums_,
               static_cast<int>(layer.used), static_cast<int>(layer.latent), w_.geometry.norm_epsilon);
        project(blocks_[b].latent_up, sums_, second_, rows);
    }

    // Room in the layer's table buffers: the host copy and where it will be.
    std::uint8_t* table(std::uint64_t bytes, std::uint64_t& device) {
        const auto at = table_used_;
        table_used_ = align(at + bytes);
        if (table_used_ > table_bytes_) throw std::runtime_error("mistral5 expert tables overflowed");
        device = tables_ + at;
        return stage_tables_ + at;
    }

    // Run a batch of at most batch_routes_ routes whose experts are in
    // `slots`, into their places in partial_.
    void launch_experts(const ExpertLayer& layer, const Work* work, const int* slots, int experts) {
        int routes = 0, tile_count = 0;
        for (int i = 0; i < experts; ++i) {
            routes += work[i].count;
            tile_count += (work[i].count + 63) / 64;
            auto& event = pending_[slots[i]];
            if (event) check(flyweight_gpu_stream_wait_event(expert_stream_, event), "wait for an expert");
            event = 0;
        }
        const int used = static_cast<int>(layer.used);
        const int L = static_cast<int>(layer.latent), F = static_cast<int>(layer.hidden);
        // A 64-route tile that is nearly empty wastes the block it runs on.
        const bool tiled = routes >= 4 * tile_count;
        if (tiled && expert_mmq_) {
            launch_experts_mmq(layer, work, slots, experts);
            return;
        }
        const std::uint64_t units = tiled ? tile_count : routes;
        std::uint64_t base = 0;
        const std::uint64_t bytes = units * 24 + static_cast<std::uint64_t>(routes) * 8;
        auto* host = table(bytes, base);
        auto* ups = reinterpret_cast<std::uint64_t*>(host);
        auto* downs = ups + units;
        auto* begins = reinterpret_cast<std::int32_t*>(downs + units);
        auto* counts = begins + units;
        auto* tokens = counts + units;
        auto* places = tokens + routes;
        int route = 0;
        std::uint64_t unit = 0;
        for (int i = 0; i < experts; ++i) {
            const std::uint64_t address = slot_address(slots[i]);
            const int step = tiled ? 64 : 1;
            for (int at = 0; at < work[i].count; at += step, ++unit) {
                ups[unit] = address;
                downs[unit] = address + down_offset_;
                begins[unit] = route + at;
                counts[unit] = std::min(step, work[i].count - at);
            }
            for (int at = 0; at < work[i].count; ++at, ++route) {
                const int place = route_order_[work[i].begin + at];
                tokens[route] = place / used;
                places[route] = place;
            }
        }
        check(flyweight_gpu_upload(base, host, bytes, expert_stream_), "upload expert tables");
        const OnExpertStream on_experts(*this);
        const std::uint64_t d_downs = base + units * 8, d_begins = d_downs + units * 8;
        const std::uint64_t d_counts = d_begins + units * 4, d_tokens = d_counts + units * 4;
        const std::uint64_t d_places = d_tokens + static_cast<std::uint64_t>(routes) * 4, none = 0;
        const int up_type = static_cast<int>(layer.up_type), down_type = static_cast<int>(layer.down_type);
        if (tiled) {
            launch("mistral5_expert_tile", tiles(F, 64), tile_count, 256, 0, base, d_begins, d_counts,
                   d_tokens, none, latents_, expert_hidden_, L, F, 1, layer.clamp, up_type);
            launch("mistral5_expert_tile", tiles(L, 64), tile_count, 256, 0, d_downs, d_begins, d_counts,
                   none, d_places, expert_hidden_, partial_, F, L, 0, 0.0f, down_type);
        } else {
            launch("mistral5_expert_rows", tiles(F, 8), routes, 256, 0, base, d_tokens, none, latents_,
                   expert_hidden_, L, F, 1, layer.clamp, up_type);
            launch("mistral5_expert_rows", tiles(L, 8), routes, 256, 0, d_downs, none, d_places,
                   expert_hidden_, partial_, F, L, 0, 0.0f, down_type);
        }
    }

    // The same on the tensor cores: up into expert_hidden_ by slot, the
    // activation quantized to hidden_q8_, down into partial_ by route.
    void launch_experts_mmq(const ExpertLayer& layer, const Work* work, const int* slots, int experts) {
        const int L = static_cast<int>(layer.latent), F = static_cast<int>(layer.hidden);
        int routes_total = 0;
        for (int i = 0; i < experts; ++i) routes_total += work[i].count;
        // The batch was packed in tiles of kMmqSlots; a wider one has to fit too.
        int width = mmq_width_ ? mmq_width_
                  : routes_total >= 64 * experts ? 128 : routes_total >= 32 * experts ? 64 : 32;
        int tile_count = 0;
        for (;; width /= 2) {
            tile_count = 0;
            for (int i = 0; i < experts; ++i) tile_count += (work[i].count + width - 1) / width;
            if (width == kMmqSlots || tile_count * width <= batch_routes_) break;
        }
        const int slot_count = tile_count * width;
        std::uint64_t base = 0;
        const std::uint64_t bytes = static_cast<std::uint64_t>(tile_count) * 16 + slot_count * 4ull;
        auto* host = table(bytes, base);
        auto* ups = reinterpret_cast<std::uint64_t*>(host);
        auto* downs = ups + tile_count;
        auto* routes = reinterpret_cast<std::int32_t*>(downs + tile_count);
        int unit = 0;
        for (int i = 0; i < experts; ++i) {
            const std::uint64_t address = slot_address(slots[i]);
            for (int at = 0; at < work[i].count; at += width, ++unit) {
                ups[unit] = address;
                downs[unit] = address + down_offset_;
                for (int s = 0; s < width; ++s)
                    routes[unit * width + s] =
                        at + s < work[i].count ? route_order_[work[i].begin + at + s] : -1;
            }
        }
        check(flyweight_gpu_upload(base, host, bytes, expert_stream_), "upload expert tables");
        const OnExpertStream on_experts(*this);
        const std::uint64_t d_downs = base + tile_count * 8ull, d_routes = d_downs + tile_count * 8ull;
        const int used = static_cast<int>(layer.used), none = 0, scatter = 1;
        if (mx_layer(layer)) {
            // MXFP8 activations: latent_q8_ and hidden_q8_ hold E4M3 bytes and
            // a UE8M0 byte a block.
            const char* kernel = width == 128 ? "mistral5_expert_mx128"
                               : width == 64 ? "mistral5_expert_mx64" : "mistral5_expert_mx";
            const std::uint32_t shared = kMxStages * (width * (kMxAPitch + 4) + 128 * (kMxBPitch + 4));
            launch(kernel, tiles(F, 128), tile_count, 256, shared, base, d_routes, latent_q8_,
                   latent_q8_scales_, expert_hidden_, L, F, used, none, hidden_q8_, hidden_q8_scales_,
                   layer.clamp);
            const std::uint64_t no_mx = 0;
            launch(kernel, tiles(L, 128), tile_count, 256, shared, d_downs, d_routes, hidden_q8_,
                   hidden_q8_scales_, partial_, F, L, none, scatter, no_mx, no_mx, 0.0f);
            return;
        }
        const char* kernel = width == 128 ? "mistral5_expert_mmq128"
                           : width == 64 ? "mistral5_expert_mmq64" : "mistral5_expert_mmq";
        // The up projection activates and quantizes its own output (an MX
        // matrix's height is a multiple of 32, a Q8 block).
        const std::uint64_t no_q8 = 0;
        launch(kernel, tiles(F, 128), tile_count, 256, 0, base, d_routes, latent_q8_,
               latent_q8_scales_, expert_hidden_, L, F, used, none, hidden_q8_, hidden_q8_scales_,
               layer.clamp, static_cast<int>(layer.up_type));
        launch(kernel, tiles(L, 128), tile_count, 256, 0, d_downs, d_routes, hidden_q8_,
               hidden_q8_scales_, partial_, F, L, none, scatter, no_q8, no_q8, 0.0f,
               static_cast<int>(layer.down_type));
    }

    // What a batch of experts occupies of batch_routes_: whole tiles when the
    // tensor-core kernel may take it.
    int footprint(int routes) const {
        return expert_mmq_ ? (routes + kMmqSlots - 1) / kMmqSlots * kMmqSlots : routes;
    }

    // One part in `parts` of an expert, in the device's layout: an MXFP4
    // matrix as two planes, neighbouring lanes sharing a byte; any other as
    // the GGUF stores it.
    void stage_expert(const ExpertLayer& layer, int expert, std::uint8_t* out, int part, int parts) const {
        const std::size_t blocks = static_cast<std::size_t>(layer.latent) * layer.hidden / 32;
        const std::size_t begin = blocks * part / parts, end = blocks * (part + 1) / parts;
        const auto& weights = layer.experts[expert];
        const auto plane = [&](std::uint32_t type, std::uint32_t width, std::uint32_t height,
                               const std::uint8_t* codes, const std::uint8_t* scales, std::uint8_t* to) {
            if (type != kMxfp4Type) {
                const std::uint64_t bytes = plane_bytes(type, width, height);
                const std::uint64_t from = bytes * part / parts, until = bytes * (part + 1) / parts;
                std::memcpy(to + from, codes + from, until - from);
                return;
            }
            auto* to_scales = to + blocks * 16;
            if (layer.planar) {
                std::memcpy(to + begin * 16, codes + begin * 16, (end - begin) * 16);
                std::memcpy(to_scales + begin, scales + begin, end - begin);
                return;
            }
            // Byte j holds lanes j and j + 16; pair up j and j + 1 instead.
            mxfp4_pair_blocks(codes + begin * 17, scales + begin * 17, 17, end - begin,
                              to + begin * 16, to_scales + begin);
        };
        plane(layer.up_type, layer.latent, layer.hidden, weights.up, weights.up_scales, out);
        plane(layer.down_type, layer.hidden, layer.latent, weights.down, weights.down_scales,
              out + down_offset_);
    }

    // Copy `count` experts into the ring's next entries and start the uploads.
    void upload_experts(const ExpertLayer& layer, const int* experts, int count, RingEntry** entries) {
        double mark = timing_.on ? now() : 0.0;
        for (int i = 0; i < count; ++i) {
            entries[i] = &ring_[ring_next_];
            ring_next_ = (ring_next_ + 1) % ring_.size();
            if (entries[i]->upload_recorded)
                check(flyweight_gpu_event_sync(entries[i]->uploaded), "wait for staging");
        }
        if (timing_.on) {
            const double t = now();
            timing_.ring += t - mark;
            mark = t;
        }
        constexpr int kParts = 8;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads())
#endif
        for (int task = 0; task < count * kParts; ++task)
            stage_expert(layer, experts[task / kParts], entries[task / kParts]->stage, task % kParts, kParts);
        if (timing_.on) {
            timing_.stage += now() - mark;
            timing_.uploads += count;
        }
        for (int i = 0; i < count; ++i) {
            auto& entry = *entries[i];
            // The slot may have been a resident one that queued work still reads.
            if (entry.drain_recorded)
                check(flyweight_gpu_stream_wait_event(copy_stream_, entry.drained), "wait for a slot");
            check(flyweight_gpu_upload(slot_address(entry.slot),
                                       entry.stage, slot_bytes_, copy_stream_), "upload an expert");
            check(flyweight_gpu_event_record(entry.uploaded, copy_stream_), "record event");
            entry.upload_recorded = true;
            pending_[entry.slot] = entry.uploaded;
        }
        flyweight_gpu_stream_query(copy_stream_);
        uploads_ += count;
    }

    // Keep the expert an entry just uploaded, if it has earned a place: the
    // entry takes over the slot that frees up. Returns whether it stayed.
    bool admit(int key, RingEntry& entry, double margin) {
        int slot = -1;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            const int victim = weakest();
            if (victim < 0 || score_[key] <= score_[victim] + margin * tick_) return false;
            slot = slot_of_[victim];
            forget(victim);
        }
        slot_of_[key] = entry.slot;
        resident_at_[key] = static_cast<int>(resident_.size());
        resident_.push_back(key);
        entry.slot = slot;
        return true;
    }
    int weakest() const {
        int victim = -1;
        double least = std::numeric_limits<double>::infinity();
        for (const int key : resident_)
            if (score_[key] < least) { least = score_[key]; victim = key; }
        return victim;
    }
    void drained(RingEntry* const* entries, int count) {
        for (int i = 0; i < count; ++i) {
            check(flyweight_gpu_event_record(entries[i]->drained, expert_stream_), "record event");
            entries[i]->drain_recorded = true;
        }
    }

    // Everything the chunk's routes need, left in partial_ and, for what the
    // host computed, in the returned buffer (0 when that is nothing).
    std::uint64_t run_experts(std::size_t b, int count, int& admissions) {
        const auto& layer = w_.blocks[b].experts;
        const int used = static_cast<int>(layer.used), experts = static_cast<int>(layer.count);
        const int routes = count * used;
        const bool on_device = blocks_[b].expert_layer >= 0;
        const int base = on_device ? blocks_[b].expert_layer * experts : 0;
        double mark = timing_.on ? now() : 0.0;
        check(flyweight_gpu_event_sync(routed_event_), "wait for routes");
        if (timing_.on) timing_.routes += now() - mark;
        // FLYWEIGHT_MISTRAL5_ROUTE_TRACE=path: every chunk's routes, as int32
        // block, rows, routes a row, then the expert ids.
        if (route_trace_) {
            const std::int32_t head[3] = {static_cast<std::int32_t>(b), count, used};
            std::fwrite(head, 4, 3, route_trace_);
            std::fwrite(stage_ids_, 4, routes, route_trace_);
            if (b + 1 == blocks_.size()) std::fflush(route_trace_);
        }
        // Whatever the last layer uploaded from here went out before the event.
        table_used_ = 0;

        route_count_.assign(experts + 1, 0);
        for (int r = 0; r < routes; ++r) {
            if (stage_ids_[r] < 0 || stage_ids_[r] >= experts)
                throw std::runtime_error("mistral5 router returned an invalid expert");
            ++route_count_[stage_ids_[r]];
        }
        const int host_routes = layer.up_type == kMxfp4Type && layer.down_type == kMxfp4Type
            ? host_routes_ : iq_host_routes_;
        resident_work_.clear();
        stream_work_.clear();
        host_work_.clear();
        int begin = 0;
        for (int e = 0; e < experts; ++e) {
            const int uses = route_count_[e];
            route_count_[e] = begin;
            if (!uses) continue;
            const Work work{e, begin, uses};
            begin += uses;
            if (!on_device) { host_work_.push_back(work); continue; }
            score_[base + e] += uses * tick_;
            if (count == 1) reply_uses_[base + e] += reply_tick_;
            else prompt_uses_[base + e] += static_cast<float>(uses);
            if (slot_of_[base + e] >= 0) resident_work_.push_back(work);
            else if (uses > host_routes) stream_work_.push_back(work);
            else host_work_.push_back(work);
        }
        if (on_device && count > 1)
            for (int r = routes - std::min(count, kTailRows) * used; r < routes; ++r)
                tail_uses_[base + stage_ids_[r]] += 1.0f;
        hits_ += resident_work_.size();
        misses_ += stream_work_.size() + host_work_.size();
        route_order_.resize(routes);
        for (int r = 0; r < routes; ++r) route_order_[route_count_[stage_ids_[r]]++] = r;
        std::fill(stage_mask_, stage_mask_ + routes, std::uint8_t{1});
        for (const auto& work : host_work_)
            for (int i = 0; i < work.count; ++i) stage_mask_[route_order_[work.begin + i]] = 0;
        check(flyweight_gpu_upload(mask_, stage_mask_, routes, stream_), "upload routes");
        const bool device_work = !resident_work_.empty() || !stream_work_.empty();
        // Recorded by routed(), ahead of the mixer: the experts run beside it.
        if (device_work)
            check(flyweight_gpu_stream_wait_event(expert_stream_, experts_ready_), "wait for routes");

        int slots[1024];
        for (std::size_t at = 0; at < resident_work_.size();) {
            int taken = 0, sum = 0;
            while (at + taken < resident_work_.size() &&
                   sum + footprint(resident_work_[at + taken].count) <= batch_routes_) {
                slots[taken] = slot_of_[base + resident_work_[at + taken].expert];
                sum += footprint(resident_work_[at + taken++].count);
            }
            launch_experts(layer, &resident_work_[at], slots, taken);
            at += taken;
        }
        if (!resident_work_.empty()) flyweight_gpu_stream_query(expert_stream_);

        for (std::size_t at = 0; at < stream_work_.size();) {
            int taken = 0, sum = 0, ids[kRingBatch];
            RingEntry* entries[kRingBatch];
            while (taken < kRingBatch && at + taken < stream_work_.size() &&
                   sum + footprint(stream_work_[at + taken].count) <= batch_routes_) {
                ids[taken] = stream_work_[at + taken].expert;
                sum += footprint(stream_work_[at + taken++].count);
            }
            upload_experts(layer, ids, taken, entries);
            for (int i = 0; i < taken; ++i) slots[i] = entries[i]->slot;
            launch_experts(layer, &stream_work_[at], slots, taken);
            // It is already here, so keeping it costs nothing.
            for (int i = 0; i < taken; ++i) admit(base + ids[i], *entries[i], 0.0);
            drained(entries, taken);
            flyweight_gpu_stream_query(expert_stream_);
            at += taken;
        }
        if (device_work) {
            check(flyweight_gpu_event_record(experts_done_, expert_stream_), "record event");
            check(flyweight_gpu_stream_wait_event(stream_, experts_done_), "wait for experts");
        }

        if (host_work_.empty()) return 0;
        mark = timing_.on ? now() : 0.0;
        host_experts_.run(layer, count, stage_ids_, stage_weights_, stage_mask_, stage_latents_,
                          stage_sums_);
        if (timing_.on) timing_.host += now() - mark;
        check(flyweight_gpu_upload(host_sums_, stage_sums_,
                                   static_cast<std::uint64_t>(count) * layer.latent * sizeof(float),
                                   stream_), "upload expert sums");
        if (on_device && cache_slots_) admit_from_host(layer, base, admissions);
        return host_sums_;
    }

    // Move experts the host keeps computing over to the device, a few a chunk:
    // they are used from the next one on.
    void admit_from_host(const ExpertLayer& layer, int base, int& admissions) {
        int chosen[kRingBatch], count = 0;
        const double floor = free_slots_.empty() ? score_[weakest()] + kAdmitMargin * tick_ : 0.0;
        for (const auto& work : host_work_) {
            if (count == std::min(admissions, kRingBatch)) break;
            if (score_[base + work.expert] > floor) chosen[count++] = work.expert;
        }
        if (!count) return;
        RingEntry* entries[kRingBatch];
        upload_experts(layer, chosen, count, entries);
        for (int i = 0; i < count; ++i) admit(base + chosen[i], *entries[i], kAdmitMargin);
        drained(entries, count);
        admissions -= count;
    }
};

}  // namespace flyweight::v2::mistral5
