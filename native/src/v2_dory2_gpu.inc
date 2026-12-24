// Nemotron-Labs Dory 2.0 on the device. Included by v2_dory2.inc.
//
// The whole model lives in device memory: weights in the types the checkpoint
// has them in, one copy however many loops run, and for every sequence the
// recurrent state and attention cache of every virtual layer.
//
// A forward is a fixed list of steps (`Step`). Only the attention itself
// depends on the position, so for a one-token forward the steps between two
// attentions are captured as one CUDA graph and replayed: some sixty launches
// become one, which is what a decoded token's time goes to on Windows.

namespace flyweight::v2::dory2 {

class DeviceForward {
public:
    static std::unique_ptr<DeviceForward> create(
        const Weights& weights, const FlyweightV2Dory2Options& options, std::uint32_t capacity,
        std::uint32_t slots, std::string& reason) {
        // Emulating the kernels is a test of them, not a way to run a model.
        if (flyweight_backend_is_cpu() && options.device_mode != FLYWEIGHT_V2_DORY2_DEVICE)
            return nullptr;
        for (const auto type : {options.cache_type_k, options.cache_type_v})
            if (type < kCacheF32 || type > kCacheTurbo4)
                throw std::runtime_error("dory2 keeps its attention cache in f32, f16, bf16, q8_0, "
                                         "turbo3 or turbo4");
        reason = unsupported(weights, options);
        if (!reason.empty()) return nullptr;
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
        if (stream_) flyweight_gpu_stream_sync(stream_);
        for (const auto graph : graphs_)
            if (graph && graph != kNoGraph) flyweight_gpu_graph_destroy(graph);
        for (const auto pointer : device_memory_) flyweight_gpu_free(pointer);
        for (auto* pointer : host_memory_) flyweight_gpu_host_free(pointer);
        if (stream_) flyweight_gpu_stream_destroy(stream_);
    }
    DeviceForward(const DeviceForward&) = delete;
    DeviceForward& operator=(const DeviceForward&) = delete;

    std::uint32_t position(std::uint32_t slot) const { return sequences_[slot].position; }

    void reset(std::uint32_t slot) {
        auto& sequence = sequences_[slot];
        sequence.position = 0;
        if (recurrent_bytes_)  // the driver refuses to clear nothing
            check(flyweight_gpu_memset(sequence.recurrent, 0, recurrent_bytes_, stream_), "clear state");
    }

    void run(std::uint32_t slot, const std::uint32_t* tokens, int count, float* logits) {
        for (int at = 0; at < count; at += chunk_) {
            const int take = std::min(chunk_, count - at);
            forward(slot, tokens + at, take, at + take == count ? logits : nullptr);
        }
    }

    // position | recurrent state | each attention layer's filled rows.
    std::uint64_t state_size(std::uint32_t slot) const { return state_bytes(sequences_[slot].position); }
    void save_state(std::uint32_t slot, std::uint8_t* out) {
        const auto& sequence = sequences_[slot];
        const std::uint64_t position = sequence.position;
        std::memcpy(out, &position, 8);
        out += 8;
        each_region(sequence, position, [&](std::uint64_t pointer, std::uint64_t bytes) {
            if (bytes) check(flyweight_gpu_download(out, pointer, bytes, stream_), "save state");
            out += bytes;
        });
        check(flyweight_gpu_stream_sync(stream_), "save state");
    }
    void load_state(std::uint32_t slot, const std::uint8_t* in, std::uint64_t bytes) {
        auto& sequence = sequences_[slot];
        std::uint64_t position = 0;
        std::memcpy(&position, in, 8);
        if (bytes != state_bytes(position))
            throw std::runtime_error("dory2 state is truncated or does not match this model");
        in += 8;
        each_region(sequence, position, [&](std::uint64_t pointer, std::uint64_t size) {
            if (size) check(flyweight_gpu_upload(pointer, in, size, stream_), "restore state");
            in += size;
        });
        check(flyweight_gpu_stream_sync(stream_), "restore state");
        sequence.position = static_cast<std::uint32_t>(position);
    }

    void stats(FlyweightV2Dory2Stats& out) const {
        out.uses_gpu = 1;
        out.chunk_tokens = static_cast<std::uint32_t>(chunk_);
        out.dense_bytes = dense_bytes_;
        out.sequence_bytes = sequence_bytes_;
    }

private:
    // As in flyweight_v2.h.
    static constexpr std::int32_t kCacheF32 = 0, kCacheF16 = 1, kCacheBF16 = 2, kCacheQ8 = 3,
                                  kCacheTurbo3 = 4, kCacheTurbo4 = 5;
    static constexpr std::uint64_t kNoGraph = ~0ull;
    static constexpr std::uint32_t kDefaultChunk = 512, kMaxChunk = 2048;
    // q80_q8_gemm's dynamic shared memory (kQ80GemmShared in v2_mistral5_gpu.inc).
    static constexpr std::uint32_t kQ80GemmShared = 2u * (128u * 144u + 128u * 144u + 128u * 8u);

    // Rows of one type and width, back to back: projections of one vector are
    // one matrix, so they cost one launch.
    struct Stack {
        std::uint32_t type = 0;
        std::uint64_t data = 0;
        int inputs = 0, outputs = 0;
    };
    struct Piece { Matrix matrix; std::size_t rows; };
    // `in` holds q | k | gate | beta | alpha of a delta product, or q | k of an
    // attention; `values` its v, which quantizers like to keep finer.
    struct StoredLayer {
        Stack in, values, out;                     // M and *
        std::uint64_t qk_taps = 0, v_taps = 0, rates = 0, gain = 0;
        Stack up, down;                            // -
        Stack adapter_down, adapter_up;
    };
    struct LayerVectors { std::uint64_t scale = 0, shift = 0, gate = 0, adapter_gate = 0; };
    struct LoopVectors { std::uint64_t scale = 0, shift = 0, mix = 0, rate = 0; };
    struct LayerCache { std::uint64_t delta = 0, qk_history = 0, v_history = 0, keys = 0, values = 0; };
    struct Sequence {
        std::uint32_t position = 0;
        std::uint64_t recurrent = 0;
        std::vector<LayerCache> layers;
    };
    enum class Op : std::uint8_t { enter, layer, attend, attended, exit, head };
    // `index` is a loop (enter, exit) or a virtual layer. `current` is the
    // buffer the layer adds to.
    struct Step { Op op; std::uint32_t index; std::uint64_t DeviceForward::* current; };

    const Weights& w_;
    const std::uint32_t capacity_;
    const std::int32_t key_type_, value_type_;
    int chunk_ = 0, multiprocessors_ = 1, few_rows_ = 8;
    bool tensor_cores_ = false, q80_gemm_ = false, attention_mma_ = false, graphs_on_ = true;
    std::uint64_t stream_ = 0;
    std::vector<std::uint64_t> device_memory_;
    std::vector<void*> host_memory_;
    std::vector<StoredLayer> stored_;
    std::vector<LayerVectors> layers_;
    std::vector<LoopVectors> loops_;
    Stack state_update_, output_;
    std::uint64_t state_update_bias_ = 0, output_norm_ = 0;
    std::vector<Sequence> sequences_;
    std::vector<Step> steps_;
    std::vector<std::uint64_t> graphs_;   // per sequence and segment; 0 = not captured yet
    std::size_t segments_ = 0;
    std::uint64_t dense_bytes_ = 0, sequence_bytes_ = 0, recurrent_bytes_ = 0;
    // The activations of a chunk, [rows][...].
    std::uint64_t input_ = 0, state_ = 0, loop_input_ = 0, current_ = 0, x_ = 0, update_ = 0;
    std::uint64_t raw_ = 0, raw_v_ = 0, convolved_ = 0, convolved_v_ = 0, mixed_ = 0, hidden_ = 0;
    std::uint64_t low_ = 0, parts_ = 0, q8_ = 0, q8_scales_ = 0, logits_ = 0;
    float* stage_embedding_ = nullptr;
    float* stage_logits_ = nullptr;

    DeviceForward(const Weights& weights, const FlyweightV2Dory2Options& options, std::uint32_t capacity)
        : w_(weights), capacity_(capacity), key_type_(options.cache_type_k), value_type_(options.cache_type_v) {}

    static bool turbo(std::int32_t type) { return type >= kCacheTurbo3; }
    static void check(int status, const char* what) {
        if (status != 0)
            throw std::runtime_error(std::string("dory2 GPU error: ") + what + " (" +
                                     std::to_string(status) + ")");
    }
    static bool switched_off(const char* name) {
        const char* setting = std::getenv(name);
        return setting && setting[0] == '0';
    }

    static std::string unsupported(const Weights& weights, const FlyweightV2Dory2Options& options) {
        const auto& g = weights.geometry;
        // The limits of dory2_delta_chunk and dory2_attention.
        if (g.delta.key_dim > 64 || g.delta.key_dim % 4 || g.delta.value_dim > 32 || g.delta.updates > 4)
            return "its recurrent heads are wider than the GPU kernels allow";
        if (g.heads / g.kv_heads > 4 || g.head_dim > 128)
            return "its attention layout has no GPU kernel";
        // A turbo row rotates whole heads.
        if ((turbo(options.cache_type_k) || turbo(options.cache_type_v)) &&
            (g.head_dim < 32 || (g.head_dim & (g.head_dim - 1)) != 0))
            return "a turbo3/turbo4 attention cache needs a head size that is a power of two from 32";
        return "";
    }

    // --- Memory ---------------------------------------------------------------

    std::uint64_t alloc(std::uint64_t bytes) {
        std::uint64_t pointer = 0;
        if (flyweight_gpu_alloc(std::max<std::uint64_t>(bytes, 16), &pointer) != 0 || !pointer)
            throw std::runtime_error("the GPU is out of memory (" + std::to_string(bytes >> 20) +
                                     " MiB more needed); a smaller context or fewer loops need less");
        device_memory_.push_back(pointer);
        return pointer;
    }
    std::uint64_t alloc_floats(std::uint64_t count) { return alloc(count * sizeof(float)); }
    float* alloc_host(std::uint64_t count) {
        void* pointer = nullptr;
        if (flyweight_gpu_host_alloc(count * sizeof(float), &pointer) != 0 || !pointer)
            throw std::runtime_error("cannot allocate pinned host memory");
        host_memory_.push_back(pointer);
        return static_cast<float*>(pointer);
    }
    static std::uint64_t align(std::uint64_t bytes) { return (bytes + 255) & ~std::uint64_t{255}; }

    // What a stack is stored as: its own type where a kernel reads it, or
    // Q8_0, which also halves a BF16 matrix.
    static std::uint32_t stored_type(const std::vector<Piece>& pieces, int inputs) {
        const auto type = pieces.front().matrix.type;
        const std::uint32_t fallback = inputs % 32 == 0 ? 8u : 0u;
        for (const auto& piece : pieces)
            if (piece.matrix.type != type) return fallback;
        if (type == 30) return fallback == 8 ? 8 : 30;
        return type == 0 || type == 1 || flyweight::v2::qwen_format(type) ? type : fallback;
    }

    template <typename F> void each_stack(F&& visit) {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const int n = static_cast<int>(g.hidden);
        for (std::size_t p = 0; p < w_.stored.size(); ++p) {
            const auto& in = w_.stored[p];
            auto& out = stored_[p];
            if (in.kind == 'M') {
                visit(out.in, {{in.q, d.query_size()}, {in.k, d.key_size()}, {in.gate, d.output_size()},
                               {in.beta, d.beta_size()}, {in.alpha, d.value_heads}}, n);
                visit(out.values, {{in.v, d.value_size()}}, n);
                visit(out.out, {{in.out, g.hidden}}, static_cast<int>(d.output_size()));
            } else if (in.kind == '*') {
                visit(out.in, {{in.q, g.query_size()}, {in.k, g.kv_size()}}, n);
                visit(out.values, {{in.v, g.kv_size()}}, n);
                visit(out.out, {{in.out, g.hidden}}, static_cast<int>(g.query_size()));
            } else {
                visit(out.up, {{in.up, g.feed_hidden}}, n);
                visit(out.down, {{in.down, g.hidden}}, static_cast<int>(g.feed_hidden));
            }
            if (!in.adapter_down.data) continue;
            visit(out.adapter_down, {{in.adapter_down, g.adapter_rank}}, n);
            visit(out.adapter_up, {{in.adapter_up, g.hidden}}, static_cast<int>(g.adapter_rank));
        }
        visit(state_update_, {{w_.state_update, g.hidden}}, n);
        visit(output_, {{w_.output, g.vocab}}, n);
    }

    void upload_stack(Stack& stack, const std::vector<Piece>& pieces, int inputs, std::uint8_t* stage,
                      std::uint64_t stage_bytes) {
        stack.type = stored_type(pieces, inputs);
        stack.inputs = inputs;
        const auto stride = row_bytes(stack.type, inputs);
        for (const auto& piece : pieces) stack.outputs += static_cast<int>(piece.rows);
        const std::uint64_t bytes = stack.outputs * stride;
        stack.data = alloc(bytes);
        dense_bytes_ += bytes;
        const auto batch = static_cast<std::int64_t>(stage_bytes / stride);
        if (!batch) throw std::runtime_error("dory2 weight rows are too long to stage");
        std::uint64_t at = stack.data;
        for (const auto& piece : pieces) {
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
                    }
                }
                check(flyweight_gpu_upload_sync(at, stage, rows * stride), "upload weights");
                at += rows * stride;
            }
        }
    }

    std::uint64_t cache_row(std::int32_t type) const {
        const std::uint64_t size = w_.geometry.kv_size();
        switch (type) {
        case kCacheF32: return size * 4;
        case kCacheQ8: return (size + 31) / 32 * 34;
        case kCacheTurbo3: return size / 32 * 14;
        case kCacheTurbo4: return size / 32 * 18;
        default: return size * 2;
        }
    }
    std::uint64_t state_bytes(std::uint64_t position) const {
        std::uint64_t total = 8 + recurrent_bytes_;
        for (std::size_t n = 0; n < w_.layers.size(); ++n)
            if (w_.of(n).kind == '*') total += position * (cache_row(key_type_) + cache_row(value_type_));
        return total;
    }
    template <typename F> void each_region(const Sequence& sequence, std::uint64_t position, F&& visit) const {
        visit(sequence.recurrent, recurrent_bytes_);
        for (std::size_t n = 0; n < w_.layers.size(); ++n) {
            if (w_.of(n).kind != '*') continue;
            visit(sequence.layers[n].keys, position * cache_row(key_type_));
            visit(sequence.layers[n].values, position * cache_row(value_type_));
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
        const std::string source = qwen_cuda_corpus() + mistral5_cuda_source + dory2_cuda_source;
        if (flyweight_gpu_compile(source.c_str(), options.data(),
                                  static_cast<std::int32_t>(options.size()), device, log.data(),
                                  static_cast<std::int32_t>(log.size())) != 0)
            throw std::runtime_error(std::string("kernel compilation failed: ") + log.data());
        // Resolve every kernel while this module is the current one: opening
        // another model later makes its own module current.
        for (const char* name : {
                 "dory2_norm", "dory2_scale", "dory2_add", "dory2_loop_enter", "dory2_loop_exit",
                 "dory2_delta_chunk", "dory2_delta_finish", "dory2_attention_append", "dory2_attention",
                 "dory2_attention_mma", "mistral5_attention_merge", "mistral5_activate",
                 "mistral5_delta_convolve", "mistral5_delta_history", "mistral5_rotate_heads",
                 "mistral5_q8_matvec", "mistral5_q8_matvec_rows", "mistral5_f32_gemm",
                 "f32_matmul_tiled64", "bf16_matmul_tiled64", "quantize_q8_blocks",
                 "quantize_q8_blocks_rows"})
            if (!flyweight_gpu_kernel_available(name))
                throw std::runtime_error(std::string("kernel ") + name + " is missing");
    }

    void prepare(const FlyweightV2Dory2Options& options, std::uint32_t slots) {
        compile(options.device);
        check(flyweight_gpu_stream_create(&stream_), "create stream");
        FlyweightV2GpuInfo info{};
        gpu_probe(info, options.device);
        multiprocessors_ = std::max(1, flyweight_gpu_multiprocessor_count());
        tensor_cores_ = !flyweight_backend_is_cpu() &&
            info.compute_major * 10 + info.compute_minor >= 80 &&
            flyweight_gpu_kernel_available("q80_q8_mmq");
        q80_gemm_ = tensor_cores_ && flyweight_gpu_kernel_available("q80_q8_gemm");
        const auto& g = w_.geometry;
        // FLYWEIGHT_DORY2_ATTENTION_MMA=0 keeps the SIMT kernel,
        // FLYWEIGHT_DORY2_GRAPHS=0 queues every kernel itself.
        attention_mma_ = tensor_cores_ && key_type_ == value_type_ &&
            (key_type_ == kCacheF16 || key_type_ == kCacheBF16) &&
            (g.head_dim == 64 || g.head_dim == 128) && !switched_off("FLYWEIGHT_DORY2_ATTENTION_MMA");
        graphs_on_ = !switched_off("FLYWEIGHT_DORY2_GRAPHS");
        chunk_ = static_cast<int>(std::clamp(options.chunk_tokens ? options.chunk_tokens : kDefaultChunk,
                                             1u, std::max(1u, std::min(kMaxChunk, capacity_))));
        stored_.resize(w_.stored.size());
        load_weights();
        load_sequences(slots);
        load_workspace();
        plan();
        // What the projections launch, for the same reason as in compile().
        each_stack([&](Stack& stack, const std::vector<Piece>&, int) {
            const auto* format = flyweight::v2::qwen_format(stack.type);
            for (const char* name : {format ? format->matvec_q8_warp : nullptr,
                                     format ? format->matmul_q8_mmq : nullptr,
                                     format ? format->matmul_rows : nullptr})
                if (name) flyweight_gpu_kernel_available(name);
        });
        check(flyweight_gpu_stream_sync(stream_), "set up");
    }

    void load_weights() {
        {
            constexpr std::uint64_t kStage = 64ull << 20;
            void* stage = nullptr;
            check(flyweight_gpu_host_alloc(kStage, &stage), "pinned staging");
            struct Release { void* p; ~Release() { flyweight_gpu_host_free(p); } } release{stage};
            each_stack([&](Stack& stack, const std::vector<Piece>& pieces, int inputs) {
                upload_stack(stack, pieces, inputs, static_cast<std::uint8_t*>(stage), kStage);
            });
        }
        // The vectors share one allocation; empty ones stay null.
        std::vector<float> pool;
        std::vector<std::uint64_t*> places;
        const auto add = [&](std::uint64_t& place, const std::vector<float>& values) {
            if (values.empty()) return;
            place = pool.size() * sizeof(float);
            places.push_back(&place);
            pool.insert(pool.end(), values.begin(), values.end());
            pool.resize((pool.size() + 63) & ~std::size_t{63});
        };
        layers_.resize(w_.layers.size());
        loops_.resize(w_.loop.size());
        add(output_norm_, w_.output_norm);
        add(state_update_bias_, w_.state_update_bias);
        for (std::size_t p = 0; p < w_.stored.size(); ++p) {
            const auto& in = w_.stored[p];
            if (in.kind != 'M') continue;
            std::vector<float> rates;
            for (std::size_t h = 0; h < in.rate.size(); ++h) {
                rates.push_back(in.rate[h]);
                rates.push_back(in.bias[h]);
            }
            add(stored_[p].rates, rates);
            add(stored_[p].qk_taps, in.qk_taps);
            add(stored_[p].v_taps, in.v_taps);
            add(stored_[p].gain, in.out_norm);
        }
        for (std::size_t n = 0; n < layers_.size(); ++n) {
            add(layers_[n].scale, w_.layers[n].scale);
            add(layers_[n].shift, w_.layers[n].shift);
            add(layers_[n].gate, w_.layers[n].gate);
            add(layers_[n].adapter_gate, w_.layers[n].adapter_gate);
        }
        for (std::size_t k = 0; k < loops_.size(); ++k) {
            add(loops_[k].scale, w_.loop[k].scale);
            add(loops_[k].shift, w_.loop[k].shift);
            add(loops_[k].mix, w_.loop[k].mix);
            add(loops_[k].rate, w_.loop[k].rate);
        }
        const std::uint64_t bytes = pool.size() * sizeof(float), base = alloc(bytes);
        dense_bytes_ += bytes;
        check(flyweight_gpu_upload_sync(base, pool.data(), bytes), "upload weights");
        for (auto* place : places) *place += base;
    }

    void load_sequences(std::uint32_t slots) {
        const auto& g = w_.geometry;
        const std::uint64_t delta = align(g.delta.state_size() * sizeof(float));
        const std::uint64_t qk = align(g.qk_channels() * g.conv_history() * sizeof(float));
        const std::uint64_t v = align(g.v_channels() * g.conv_history() * sizeof(float));
        std::uint64_t attentions = 0;
        for (std::size_t n = 0; n < w_.layers.size(); ++n) {
            if (w_.of(n).kind == 'M') recurrent_bytes_ += delta + qk + v;
            attentions += w_.of(n).kind == '*';
        }
        const std::uint64_t keys = align(capacity_ * cache_row(key_type_));
        const std::uint64_t values = align(capacity_ * cache_row(value_type_));
        sequences_.resize(slots);
        for (auto& sequence : sequences_) {
            sequence.recurrent = alloc(recurrent_bytes_);
            std::uint64_t cache = alloc(attentions * (keys + values)), at = sequence.recurrent;
            sequence_bytes_ += recurrent_bytes_ + attentions * (keys + values);
            sequence.layers.resize(w_.layers.size());
            for (std::size_t n = 0; n < w_.layers.size(); ++n) {
                auto& layer = sequence.layers[n];
                if (w_.of(n).kind == 'M') {
                    layer.delta = at;
                    layer.qk_history = at + delta;
                    layer.v_history = at + delta + qk;
                    at += delta + qk + v;
                } else if (w_.of(n).kind == '*') {
                    layer.keys = cache;
                    layer.values = cache + keys;
                    cache += keys + values;
                }
            }
        }
        for (std::uint32_t s = 0; s < slots; ++s) reset(s);
    }

    void load_workspace() {
        const auto& g = w_.geometry;
        const std::uint64_t rows = chunk_, n = g.hidden;
        for (auto* buffer : {&input_, &state_, &loop_input_, &current_, &x_, &update_})
            *buffer = alloc_floats(rows * n);
        std::uint64_t raw = 0, raw_v = 0, inputs = 0;
        each_stack([&](Stack& stack, const std::vector<Piece>&, int) {
            inputs = std::max<std::uint64_t>(inputs, stack.inputs);
        });
        for (const auto& layer : stored_) {
            raw = std::max<std::uint64_t>(raw, layer.in.outputs);
            raw_v = std::max<std::uint64_t>(raw_v, layer.values.outputs);
        }
        raw_ = alloc_floats(rows * raw);
        raw_v_ = alloc_floats(rows * raw_v);
        convolved_ = alloc_floats(rows * g.qk_channels());
        convolved_v_ = alloc_floats(rows * g.v_channels());
        mixed_ = alloc_floats(rows * std::max(g.query_size(), g.delta.output_size()));
        hidden_ = alloc_floats(rows * g.feed_hidden);
        low_ = alloc_floats(rows * std::max(1u, g.adapter_rank));
        std::uint64_t parts = 1;
        for (int r = 1; r <= chunk_; ++r)
            for (const int s : {splits(r, true, INT_MAX), splits(r, false, INT_MAX)})
                if (s > 1) parts = std::max(parts, static_cast<std::uint64_t>(r) * s);
        parts_ = alloc_floats(parts * g.heads * (g.head_dim + 2));
        q8_ = alloc(rows * inputs);
        q8_scales_ = alloc_floats(rows * tiles(inputs, 32));   // half floats, two apart: project()'s scale_stride
        logits_ = alloc_floats(g.vocab);
        stage_embedding_ = alloc_host(rows * n);
        stage_logits_ = alloc_host(g.vocab);
    }

    // The steps of a forward. Input layers work on input_ in place, output
    // layers on state_.
    void plan() {
        const auto add_layers = [&](std::uint32_t first, std::uint32_t count, auto current) {
            for (std::uint32_t n = first; n < first + count; ++n) {
                steps_.push_back({Op::layer, n, current});
                if (w_.of(n).kind != '*') continue;
                steps_.push_back({Op::attend, n, current});
                steps_.push_back({Op::attended, n, current});
                ++segments_;
            }
        };
        std::uint32_t at = 0;
        add_layers(at, w_.input_layers, &DeviceForward::input_);
        at += w_.input_layers;
        for (std::uint32_t k = 0; k < w_.loops; ++k) {
            steps_.push_back({Op::enter, k, &DeviceForward::current_});
            add_layers(at, w_.recurrent_layers, &DeviceForward::current_);
            at += w_.recurrent_layers;
            steps_.push_back({Op::exit, k, &DeviceForward::current_});
        }
        add_layers(at, w_.output_layers, &DeviceForward::state_);
        steps_.push_back({Op::head, 0, &DeviceForward::state_});
        ++segments_;
        graphs_.assign(segments_ * sequences_.size(), 0);
    }

    // --- Launching ----------------------------------------------------------------

    template <typename... Args>
    void launch(const char* name, std::int64_t grid_x, std::int64_t grid_y, int block,
                std::uint32_t shared, Args... args) const {
        void* pointers[] = {static_cast<void*>(&args)...};
        const int status = flyweight_gpu_launch_named(
            name, static_cast<std::uint32_t>(grid_x), static_cast<std::uint32_t>(grid_y),
            static_cast<std::uint32_t>(block), shared, stream_, pointers);
        if (status != 0) check(status, name);
    }
    static std::int64_t tiles(std::int64_t count, std::int64_t size) { return (count + size - 1) / size; }

    // output[rows][stack.outputs] = input[rows][stack.inputs] * stack^T
    void project(const Stack& stack, std::uint64_t input, std::uint64_t output, int rows) const {
        const int inputs = stack.inputs, outputs = stack.outputs;
        const std::uint64_t matrix = stack.data;
        const auto each_row = [&] {
            for (int r = 0; r < rows; ++r)
                check(qwen_gpu_matvec_by_type(
                          stack.type, matrix,
                          input + static_cast<std::uint64_t>(r) * inputs * sizeof(float),
                          output + static_cast<std::uint64_t>(r) * outputs * sizeof(float), inputs,
                          outputs, stream_), "matrix-vector product");
        };
        if (stack.type == 8 && rows <= few_rows_) {
            if (rows == 1)
                launch("mistral5_q8_matvec", tiles(outputs, 8), 1, 256, 0, matrix, input, output, inputs, outputs);
            else
                launch("mistral5_q8_matvec_rows", tiles(outputs, 8), 1, 256, 0, matrix, input, output,
                       inputs, outputs, rows);
            return;
        }
        const auto* format = flyweight::v2::qwen_format(stack.type);
        if (rows == 1) {
            // One token takes Q8 activations too: the K-quants' float kernels
            // decode element by element, at a third of the speed.
            if (!format || !format->matvec_q8_warp || inputs % 256 != 0) return each_row();
            launch("quantize_q8_blocks", tiles(inputs, 32), 1, 32, 0, input, q8_, q8_scales_, inputs);
            launch(format->matvec_q8_warp, outputs, 1, qwen_q8_matvec_block(inputs), 0, matrix, q8_,
                   q8_scales_, output, inputs, outputs);
            return;
        }
        if (stack.type == 0 && inputs % 32 == 0 && matrix % 16 == 0 && input % 16 == 0) {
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
        if (format && format->matmul_q8_mmq && tensor_cores_ && inputs % 256 == 0 && rows >= 8) {
            const int scale_stride = inputs / 32 * 2;
            launch("quantize_q8_blocks_rows", tiles(inputs, 256), rows, 256, 0, input, q8_,
                   q8_scales_, inputs, scale_stride);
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
        each_row();
    }

    // Queue `body` through its graph, captured here the first time, or
    // directly when there is none to use (`graph` null).
    template <typename Body> void replay(std::uint64_t* graph, Body&& body) {
        if (!graph || *graph == kNoGraph) return body();
        if (!*graph) {
            if (flyweight_gpu_graph_begin(stream_) != 0) {
                *graph = kNoGraph;
                return body();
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
                return body();
            }
        }
        check(flyweight_gpu_graph_launch(*graph, stream_), "replay kernels");
    }

    // --- The forward ---------------------------------------------------------------

    void forward(std::uint32_t slot, const std::uint32_t* tokens, int count, float* logits) {
        const auto& g = w_.geometry;
        const int n = static_cast<int>(g.hidden);
        auto& sequence = sequences_[slot];
        // The staging buffer may still be feeding the previous chunk.
        check(flyweight_gpu_stream_sync(stream_), "finish the previous chunk");
        const auto stride = row_bytes(w_.embedding.type, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads()) if (count >= 32)
#endif
        for (int t = 0; t < count; ++t)
            row_decode(static_cast<const std::uint8_t*>(w_.embedding.data) + tokens[t] * stride,
                       w_.embedding.type, n, stage_embedding_ + static_cast<std::size_t>(t) * n);
        check(flyweight_gpu_upload(input_, stage_embedding_,
                                   static_cast<std::uint64_t>(count) * n * sizeof(float), stream_),
              "upload embeddings");
        // A one-token forward always runs the head, so its graph is one graph.
        const bool graphs = graphs_on_ && count == 1;
        std::size_t segment = slot * segments_;
        for (std::size_t at = 0; at < steps_.size(); ++at) {
            const std::size_t first = at;
            while (at < steps_.size() && steps_[at].op != Op::attend) ++at;
            replay(graphs ? &graphs_[segment] : nullptr, [&] {
                for (std::size_t s = first; s < at; ++s)
                    step(steps_[s], sequence, count, logits || graphs);
            });
            ++segment;
            if (at < steps_.size()) attend(sequence.layers[steps_[at].index], sequence.position, count,
                                           stored_[w_.layers[steps_[at].index].stored].in.outputs);
        }
        sequence.position += static_cast<std::uint32_t>(count);
        if (!logits) {
            // Push the tail of the chunk to the device (WDDM batches commands).
            flyweight_gpu_stream_query(stream_);
            return;
        }
        const std::uint64_t bytes = static_cast<std::uint64_t>(g.vocab) * sizeof(float);
        check(flyweight_gpu_download(stage_logits_, logits_, bytes, stream_), "download logits");
        check(flyweight_gpu_stream_sync(stream_), "finish the forward");
        std::memcpy(logits, stage_logits_, bytes);
    }

    void step(const Step& step, const Sequence& sequence, int rows, bool head) const {
        const int n = static_cast<int>(w_.geometry.hidden);
        const float epsilon = w_.geometry.epsilon;
        const std::uint64_t current = this->*step.current;
        switch (step.op) {
        case Op::enter: {
            const auto& loop = loops_[step.index];
            launch("dory2_loop_enter", rows, 1, 256, 0, input_, state_, loop.scale, loop.shift, loop.mix,
                   loop_input_, current, static_cast<int>(step.index == 0), n, epsilon);
            return;
        }
        case Op::exit:
            project(state_update_, loop_input_, update_, rows);
            launch("dory2_loop_exit", tiles(n, 256), rows, 256, 0, state_, current, update_,
                   state_update_bias_, loops_[step.index].rate, n);
            return;
        case Op::head: {
            if (!head) return;
            const std::uint64_t last = current + static_cast<std::uint64_t>(rows - 1) * n * sizeof(float);
            launch("dory2_norm", 1, 1, 256, 0, last, output_norm_, std::uint64_t{0}, x_, n, epsilon);
            project(output_, x_, logits_, 1);
            return;
        }
        case Op::attended:
            finish(step.index, mixed_, stored_[w_.layers[step.index].stored].out, current, rows);
            return;
        case Op::attend: return;   // forward() runs it
        case Op::layer: break;
        }
        const auto& vectors = layers_[step.index];
        const auto& l = stored_[w_.layers[step.index].stored];
        launch("dory2_norm", rows, 1, 256, 0, current, vectors.scale, vectors.shift, x_, n, epsilon);
        if (vectors.adapter_gate) {
            project(l.adapter_down, x_, low_, rows);
            launch("dory2_scale", tiles(l.adapter_down.outputs, 256), rows, 256, 0, low_,
                   vectors.adapter_gate, l.adapter_down.outputs);
            project(l.adapter_up, low_, update_, rows);
            launch("dory2_add", tiles(n, 256), rows, 256, 0, x_, update_, std::uint64_t{0}, n);
        }
        const char kind = w_.of(step.index).kind;
        if (kind == '-') {
            project(l.up, x_, hidden_, rows);
            const int values = rows * l.up.outputs;
            launch("mistral5_activate", tiles(values, 256), 1, 256, 0, hidden_, values, 0.0f);
            finish(step.index, hidden_, l.down, current, rows);
            return;
        }
        project(l.in, x_, raw_, rows);
        project(l.values, x_, raw_v_, rows);
        if (kind == '*') return;
        delta(l, sequence.layers[step.index], rows);
        finish(step.index, mixed_, l.out, current, rows);
    }

    // The layer's output projection, added to what it read.
    void finish(std::uint32_t layer, std::uint64_t from, const Stack& out, std::uint64_t current,
                int rows) const {
        const int n = static_cast<int>(w_.geometry.hidden);
        project(out, from, update_, rows);
        launch("dory2_add", tiles(n, 256), rows, 256, 0, current, update_, layers_[layer].gate, n);
    }

    void delta(const StoredLayer& l, const LayerCache& cache, int rows) const {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const int stride = l.in.outputs, conv = static_cast<int>(g.conv);
        const int qk = static_cast<int>(g.qk_channels()), v = static_cast<int>(g.v_channels());
        launch("mistral5_delta_convolve", tiles(qk, 256), rows, 256, 0, raw_, cache.qk_history, l.qk_taps,
               convolved_, stride, qk, conv);
        launch("mistral5_delta_convolve", tiles(v, 256), rows, 256, 0, raw_v_, cache.v_history, l.v_taps,
               convolved_v_, v, v, conv);
        launch("dory2_delta_chunk", d.value_heads, 1, 128, 0, raw_, convolved_, convolved_v_, cache.delta,
               l.rates, mixed_, rows, stride, static_cast<int>(d.key_heads), static_cast<int>(d.value_heads),
               static_cast<int>(d.key_dim), static_cast<int>(d.value_dim), static_cast<int>(d.updates));
        launch("dory2_delta_finish", rows, d.key_heads, 128, 0, mixed_, l.gain, static_cast<int>(d.key_heads),
               static_cast<int>(d.values_per_key() * d.value_dim), g.epsilon);
        launch("mistral5_delta_history", tiles(qk, 256), 1, 256, 0, raw_, cache.qk_history, rows, stride, qk, conv);
        launch("mistral5_delta_history", tiles(v, 256), 1, 256, 0, raw_v_, cache.v_history, rows, v, v, conv);
    }

    // The tokens one block of an attention kernel takes.
    int block_rows(bool mma) const { return mma ? 16 / static_cast<int>(w_.geometry.heads / w_.geometry.kv_heads) : 1; }
    // How many parts the positions are split into: about three blocks to a
    // multiprocessor, of at least 32 positions each.
    int splits(int rows, bool mma, int visible) const {
        const auto blocks = tiles(rows, block_rows(mma)) * w_.geometry.kv_heads;
        return static_cast<int>(std::max<std::int64_t>(
            1, std::min(tiles(3 * multiprocessors_, blocks), tiles(visible, 32))));
    }

    void attend(const LayerCache& cache, std::uint32_t position, int rows, int stride) const {
        const auto& g = w_.geometry;
        const int heads = static_cast<int>(g.heads), kv_heads = static_cast<int>(g.kv_heads);
        const int head_dim = static_cast<int>(g.head_dim), first = static_cast<int>(position) + 1;
        const int query_size = static_cast<int>(g.query_size());
        const int key_stride = static_cast<int>(cache_row(key_type_));
        const int value_stride = static_cast<int>(cache_row(value_type_));
        launch("dory2_attention_append", rows, 1, 128, 0, raw_, raw_v_, cache.keys, cache.values, key_stride,
               value_stride, static_cast<int>(key_type_), static_cast<int>(value_type_), stride, query_size,
               static_cast<int>(g.kv_size()), head_dim, static_cast<int>(position));
        // Turbo keys are stored rotated: rotate the queries to match.
        if (turbo(key_type_))
            launch("mistral5_rotate_heads", heads, rows, 128, 0, raw_, stride, head_dim, 0u, 0);
        const int parts = splits(rows, attention_mma_, first + rows - 1);
        if (attention_mma_)
            launch("dory2_attention_mma", tiles(rows, block_rows(true)), parts * kv_heads, 128, 0, raw_,
                   cache.keys, cache.values, mixed_, parts_, rows, key_stride, value_stride,
                   static_cast<int>(key_type_), stride, heads, kv_heads, head_dim, first, parts);
        else
            launch("dory2_attention", rows, parts * kv_heads, 128, 0, raw_, cache.keys, cache.values, mixed_,
                   parts_, key_stride, value_stride, static_cast<int>(key_type_), static_cast<int>(value_type_),
                   stride, heads, kv_heads, head_dim, first, parts);
        if (parts > 1)
            launch("mistral5_attention_merge", rows, heads, head_dim, 0, parts_, mixed_, parts, heads, head_dim);
        // Turbo values were summed rotated: rotate the heads' outputs back.
        if (turbo(value_type_))
            launch("mistral5_rotate_heads", heads, rows, 128, 0, mixed_, query_size, head_dim, 1u, 1);
    }
};

}  // namespace flyweight::v2::dory2
