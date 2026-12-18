// Mistral 5's vision tower on the device: Pixtral's design, read from the
// checkpoint's tensors under their clip names (flyweight_v2_mistral5_checkpoint.hpp).
//
//   patches (14 px) -> patch_conv -> RMS -> 30 x [RMS, attention with 2D rope,
//   RMS, SiLU-gated FFN] -> RMS -> 2x2 merge -> 8192 -> 2048 -> GELU MLP -> 3072
//
// The weights stay on the host and are streamed a step at a time (the patch
// embedding, each block, the projector) through two device slots: 3.1 GiB of
// BF16 would otherwise come out of the expert cache, and copying a block
// (109 MB) takes less time than running it on a large picture. The host packs
// each step into pinned memory -- in the tensor-core GEMM's fragment order,
// blocks of gate and up rows side by side -- while the device runs the one
// before.
//
// Where there are no tensor cores (and on the CPU backend) the same steps run
// through the f32 tiled GEMM and the plain attention kernel instead.

namespace flyweight::v2::mistral5 {

class VisionTower {
public:
    // What the tower occupies on the device for pictures of up to `max_tokens`
    // merged tokens (4 patches each).
    static std::uint64_t device_bytes(const FlyweightV2Model& source, const Mistral5Vision& v,
                                      std::uint32_t max_tokens, bool tensor_cores) {
        return Plan(source, v, max_tokens, tensor_cores).total;
    }

    VisionTower(const FlyweightV2Model& source, const Mistral5Vision& vision, float projector_epsilon,
                std::uint32_t max_tokens, bool tensor_cores)
        : v_(vision), epsilon_(projector_epsilon), plan_(source, vision, max_tokens, tensor_cores),
          source_(&source) {
        check(flyweight_gpu_stream_create(&stream_), "create stream");
        check(flyweight_gpu_stream_create(&copy_stream_), "create stream");
        const auto& p = plan_;
        const auto alloc = [&](std::uint64_t bytes) {
            std::uint64_t pointer = 0;
            if (flyweight_gpu_alloc(std::max<std::uint64_t>(bytes, 16), &pointer) != 0 || !pointer)
                throw std::runtime_error("the GPU is out of memory for the vision tower (" +
                                         std::to_string(bytes >> 20) + " MiB more needed)");
            device_.push_back(pointer);
            return pointer;
        };
        const auto pinned = [&](std::uint64_t bytes) {
            void* pointer = nullptr;
            if (flyweight_gpu_host_alloc(std::max<std::uint64_t>(bytes, 16), &pointer) != 0 || !pointer)
                throw std::runtime_error("cannot allocate pinned host memory for the vision tower");
            host_.push_back(pointer);
            return static_cast<std::uint8_t*>(pointer);
        };
        for (auto& slot : slots_) {
            slot.device = alloc(p.slot_bytes);
            slot.pinned = pinned(p.slot_bytes);
            slot.uploaded = event();
            slot.consumed = event();
        }
        pixels_ = alloc(p.pixel_bytes);
        stage_pixels_ = reinterpret_cast<float*>(pinned(p.pixel_bytes));
        stage_rows_ = reinterpret_cast<float*>(pinned(p.output_bytes));
        for (std::size_t i = 0; i < p.buffers.size(); ++i) buffers_[i] = alloc(p.buffers[i]);
    }
    ~VisionTower() {
        if (stream_) flyweight_gpu_stream_sync(stream_);
        if (copy_stream_) flyweight_gpu_stream_sync(copy_stream_);
        for (const auto e : events_) flyweight_gpu_event_destroy(e);
        for (const auto pointer : device_) flyweight_gpu_free(pointer);
        for (auto* pointer : host_) flyweight_gpu_host_free(pointer);
        if (stream_) flyweight_gpu_stream_destroy(stream_);
        if (copy_stream_) flyweight_gpu_stream_destroy(copy_stream_);
    }
    VisionTower(const VisionTower&) = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    std::uint64_t bytes() const { return plan_.total; }
    std::uint32_t max_tokens() const { return plan_.max_tokens; }
    std::uint32_t output_width() const { return plan_.out_width; }

    // pixels [height][width][3], normalized, both sides multiples of 28 ->
    // rows [(height / 28) * (width / 28)][output_width()], row-major.
    void encode(const float* pixels, int height, int width, float* rows) {
        const int patch = static_cast<int>(v_.patch), side = patch * 2;
        if (height <= 0 || width <= 0 || height % side || width % side)
            throw std::runtime_error("vision: the picture's sides must be positive multiples of " +
                                     std::to_string(side) + " pixels");
        rows_ = height / patch;
        cols_ = width / patch;
        patches_ = rows_ * cols_;
        if (patches_ > static_cast<int>(4 * plan_.max_tokens))
            throw std::runtime_error("vision: the picture has " + std::to_string(patches_ / 4) +
                                     " tokens and the tower was sized for " +
                                     std::to_string(plan_.max_tokens));
        const std::uint64_t pixel_bytes = 3ull * height * width * sizeof(float);
        std::memcpy(stage_pixels_, pixels, pixel_bytes);
        check(flyweight_gpu_upload(pixels_, stage_pixels_, pixel_bytes, stream_), "upload pixels");
        height_ = height;
        width_ = width;

        // Two slots: a step is staged while the one before it runs.
        const int steps = static_cast<int>(plan_.steps.size());
        for (int s = 0; s < std::min(steps, 2); ++s) stage(s, slots_[s]);
        for (int s = 0; s < steps; ++s) {
            auto& slot = slots_[s % 2];
            check(flyweight_gpu_stream_wait_event(stream_, slot.uploaded), "wait for weights");
            run(s, slot.device);
            check(flyweight_gpu_event_record(slot.consumed, stream_), "record event");
            slot.consumed_recorded = true;
            flyweight_gpu_stream_query(stream_);
            if (s + 2 < steps) stage(s + 2, slot);
        }
        const std::uint64_t out_bytes =
            static_cast<std::uint64_t>(patches_ / 4) * plan_.out_width * sizeof(float);
        check(flyweight_gpu_download(stage_rows_, buffer(Buffer::out), out_bytes, stream_), "download rows");
        check(flyweight_gpu_stream_sync(stream_), "finish the picture");
        std::memcpy(rows, stage_rows_, out_bytes);
    }

private:
    // One matrix or norm of a step, as staged: matrices bf16 [rows][padded],
    // norms f32. A matrix may be several tensors one under the other.
    struct Part {
        std::vector<const Tensor*> tensors;
        bool matrix = true;
        std::uint32_t inputs = 0, padded = 0, rows = 0;
        std::uint64_t offset = 0, bytes = 0;
    };
    struct Step { std::vector<Part> parts; std::uint64_t bytes = 0; };
    enum class Buffer { x, act, qkv, q16, k16, v16, attention, sum, gate_up, hidden, hidden16,
                        merged, merged16, adapter, out, count };

    struct Plan {
        std::vector<Step> steps;
        std::array<std::uint64_t, static_cast<int>(Buffer::count)> buffers{};
        std::uint64_t slot_bytes = 0, pixel_bytes = 0, output_bytes = 0, total = 0;
        std::uint32_t max_tokens = 0, out_width = 0, ffn_rows = 0, patch_inputs = 0;
        bool tensor_cores = false;

        Plan(const FlyweightV2Model& source, const Mistral5Vision& v, std::uint32_t tokens, bool cores)
            : max_tokens(tokens), tensor_cores(cores) {
            if (!v.present) throw std::runtime_error("the model has no vision tower");
            if (!tokens) throw std::runtime_error("vision: the image token cap must be positive");
            std::unordered_map<std::string, const Tensor*> by_name;
            for (const auto& tensor : source.tensors) by_name.emplace(tensor.name, &tensor);
            const auto find = [&](const std::string& name) {
                const auto it = by_name.find(name);
                if (it == by_name.end())
                    throw std::runtime_error("vision tower tensor " + name + " is missing");
                if (it->second->type != 0 && it->second->type != 1 && it->second->type != 30)
                    throw std::runtime_error("vision tower tensor " + name + " is not f32, f16 or bf16");
                return it->second;
            };
            const std::uint32_t W = v.width, F = v.intermediate;
            const auto elements = [](const Tensor& t) {
                std::uint64_t n = 1;
                for (const auto d : t.shape) n *= d;
                return n;
            };
            const auto matrix = [&](std::vector<std::string> names, std::uint32_t inputs, std::uint32_t outputs) {
                Part part;
                part.inputs = inputs;
                part.padded = cores ? (inputs + 63) / 64 * 64 : inputs;
                for (const auto& name : names) {
                    const auto* t = find(name);
                    if (elements(*t) % inputs) throw std::runtime_error("vision tower tensor " + name + " has the wrong shape");
                    part.rows += static_cast<std::uint32_t>(elements(*t) / inputs);
                    part.tensors.push_back(t);
                }
                if (part.rows != outputs) throw std::runtime_error("vision tower tensor " + names[0] + " has the wrong shape");
                part.bytes = static_cast<std::uint64_t>(part.rows) * part.padded * 2;
                return part;
            };
            const auto vector = [&](const std::string& name, std::uint32_t width) {
                Part part;
                part.matrix = false;
                part.tensors.push_back(find(name));
                if (elements(*part.tensors[0]) != width) throw std::runtime_error("vision tower tensor " + name + " has the wrong shape");
                part.inputs = part.padded = width;
                part.rows = 1;
                part.bytes = width * 4ull;
                return part;
            };
            patch_inputs = v.channels * v.patch * v.patch;
            const auto* adapter_out = find("mm.2.weight");
            out_width = static_cast<std::uint32_t>(adapter_out->shape.size() == 2 ? adapter_out->shape[1] : 0);
            if (!out_width || elements(*adapter_out) != static_cast<std::uint64_t>(out_width) * out_width)
                throw std::runtime_error("vision tower tensor mm.2.weight has the wrong shape");

            steps.push_back({{matrix({"v.patch_embd.weight"}, patch_inputs, W), vector("v.pre_ln.weight", W)}});
            for (std::uint32_t l = 0; l < v.layers; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                steps.push_back({{
                    matrix({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, W, 3 * W),
                    matrix({p + "attn_out.weight"}, W, W),
                    matrix({p + "ffn_gate.weight", p + "ffn_up.weight"}, W, 2 * F),
                    matrix({p + "ffn_down.weight"}, F, W),
                    vector(p + "ln1.weight", W), vector(p + "ln2.weight", W)}});
            }
            steps.push_back({{vector("mm.input_norm.weight", W), matrix({"mm.patch_merger.weight"}, 4 * W, W),
                              matrix({"mm.1.weight"}, W, out_width), matrix({"mm.2.weight"}, out_width, out_width)}});
            for (auto& step : steps) {
                for (auto& part : step.parts) {
                    part.offset = step.bytes;
                    step.bytes += (part.bytes + 255) & ~std::uint64_t{255};
                }
                slot_bytes = std::max(slot_bytes, step.bytes);
            }

            const std::uint64_t P = 4ull * tokens, M = tokens, f = 4, h = 2;
            ffn_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(P, 1024));
            const std::uint64_t R = ffn_rows;
            auto& b = buffers;
            const auto at = [&](Buffer which) -> std::uint64_t& { return b[static_cast<int>(which)]; };
            at(Buffer::x) = P * W * f;
            at(Buffer::qkv) = P * 3 * W * f;
            at(Buffer::attention) = P * W * f;
            at(Buffer::gate_up) = R * 2 * F * f;
            at(Buffer::hidden) = R * F * f;
            at(Buffer::merged) = M * W * f;
            at(Buffer::adapter) = M * out_width * f;
            at(Buffer::out) = M * out_width * f;
            const std::uint64_t patch_width = cores ? (patch_inputs + 63) / 64 * 64 : patch_inputs;
            if (cores) {
                // Every bf16 GEMM input: patches, normed rows, attention out,
                // merged windows (4 W per token, P W in all), adapter rows.
                at(Buffer::act) = P * std::max<std::uint64_t>(W, patch_width) * h;
                at(Buffer::q16) = at(Buffer::k16) = at(Buffer::v16) = P * W * h;
                at(Buffer::hidden16) = R * F * h;
                at(Buffer::merged16) = M * std::max<std::uint64_t>(W, out_width) * h;
            } else {
                at(Buffer::act) = P * std::max<std::uint64_t>(W, patch_width) * f;
                at(Buffer::sum) = P * W * f;
            }
            pixel_bytes = P * patch_inputs * f;
            output_bytes = M * out_width * f;
            total = 2 * slot_bytes + pixel_bytes;
            for (const auto bytes : b) total += bytes ? std::max<std::uint64_t>(bytes, 16) : 0;
        }
    };

    struct Slot {
        std::uint64_t device = 0, uploaded = 0, consumed = 0;
        std::uint8_t* pinned = nullptr;
        bool uploaded_recorded = false, consumed_recorded = false;
    };

    static void check(int status, const char* what) {
        if (status != 0)
            throw std::runtime_error(std::string("mistral5 vision GPU error: ") + what + " (" +
                                     std::to_string(status) + ")");
    }
    std::uint64_t event() {
        std::uint64_t e = 0;
        check(flyweight_gpu_event_create(&e), "create event");
        events_.push_back(e);
        return e;
    }
    std::uint64_t buffer(Buffer which) const { return buffers_[static_cast<int>(which)]; }
    static std::int64_t tiles(std::int64_t count, std::int64_t size) { return (count + size - 1) / size; }
    static std::uint32_t grid(std::uint64_t elements) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>((elements + 255) / 256, 1u << 20));
    }
    template <typename... Args>
    void launch(const char* name, std::int64_t grid_x, std::int64_t grid_y, int block, Args... args) const {
        void* pointers[] = {static_cast<void*>(&args)...};
        const int status = flyweight_gpu_launch_named(
            name, static_cast<std::uint32_t>(grid_x), static_cast<std::uint32_t>(grid_y),
            static_cast<std::uint32_t>(block), 0, stream_, pointers);
        if (status != 0) check(status, name);
    }

    static std::uint16_t bf16_bits(float value) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        if ((bits & 0x7f800000u) == 0x7f800000u) return static_cast<std::uint16_t>(bits >> 16);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return static_cast<std::uint16_t>(bits >> 16);
    }
    static float element(const Tensor& t, const std::uint8_t* data, std::uint64_t i) {
        if (t.type == 0) { float x; std::memcpy(&x, data + 4 * i, 4); return x; }
        std::uint16_t bits;
        std::memcpy(&bits, data + 2 * i, 2);
        if (t.type == 30) { const std::uint32_t wide = std::uint32_t{bits} << 16; float x; std::memcpy(&x, &wide, 4); return x; }
        return half_to_float(bits);
    }
    // Slot of column j (0..15) within its block: diff_channel_slot.
    static int channel_slot(int j) { return ((j & 7) >> 1) * 4 + (j >> 3) * 2 + (j & 1); }

    // Pack one step's weights into the slot's pinned memory and upload them.
    void stage(int s, Slot& slot) {
        // The pinned copy is free once its last upload has finished; the
        // device copy once the step that read it has run.
        if (slot.uploaded_recorded) check(flyweight_gpu_event_sync(slot.uploaded), "wait for staging");
        const auto& step = plan_.steps[static_cast<std::size_t>(s)];
        for (const auto& part : step.parts) {
            auto* out = slot.pinned + part.offset;
            if (!part.matrix) {
                const auto& t = *part.tensors[0];
                const auto* data = tensor_data(*source_, t);
                auto* f = reinterpret_cast<float*>(out);
                for (std::uint32_t i = 0; i < part.inputs; ++i) f[i] = element(t, data, i);
                continue;
            }
            // Rows of every tensor of the part, one under the other.
            std::vector<std::pair<const Tensor*, std::uint32_t>> rows;
            rows.reserve(part.rows);
            for (const auto* t : part.tensors) {
                const auto count = static_cast<std::uint32_t>(
                    t->size / ((t->type == 0 ? 4 : 2) * std::uint64_t{part.inputs}));
                for (std::uint32_t r = 0; r < count; ++r) rows.emplace_back(t, r);
            }
            auto* bits = reinterpret_cast<std::uint16_t*>(out);
            const bool slots = plan_.tensor_cores;
            const std::uint32_t inputs = part.inputs, padded = part.padded;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads())
#endif
            for (std::int64_t r = 0; r < static_cast<std::int64_t>(rows.size()); ++r) {
                const auto& t = *rows[static_cast<std::size_t>(r)].first;
                const auto* data = tensor_data(*source_, t);
                const std::uint64_t base = std::uint64_t{rows[static_cast<std::size_t>(r)].second} * inputs;
                auto* to = bits + static_cast<std::uint64_t>(r) * padded;
                for (std::uint32_t c = 0; c < padded; ++c) {
                    const std::uint16_t value = c < inputs
                        ? (t.type == 30 ? reinterpret_cast<const std::uint16_t*>(data)[base + c]
                                        : bf16_bits(element(t, data, base + c)))
                        : std::uint16_t{0};
                    to[slots ? (c & ~15u) + static_cast<std::uint32_t>(channel_slot(static_cast<int>(c & 15))) : c] = value;
                }
            }
        }
        if (slot.consumed_recorded)
            check(flyweight_gpu_stream_wait_event(copy_stream_, slot.consumed), "wait for a weight slot");
        check(flyweight_gpu_upload(slot.device, slot.pinned, step.bytes, copy_stream_), "upload weights");
        check(flyweight_gpu_event_record(slot.uploaded, copy_stream_), "record event");
        slot.uploaded_recorded = true;
        flyweight_gpu_stream_query(copy_stream_);
    }
    // output[rows][outputs] (+)= input x W^T. Tensor cores: input is packed
    // bf16; else f32, and accumulating goes through the sum buffer.
    void gemm(std::uint64_t matrix, std::uint64_t input, std::uint64_t output, int inputs, int outputs,
              int rows, bool accumulate) const {
        if (plan_.tensor_cores) {
            launch("mistral5_vision_gemm", tiles(outputs, 128), tiles(rows, 128), 256, matrix, input, output,
                   inputs, outputs, rows, accumulate ? 1 : 0);
            return;
        }
        const std::uint64_t target = accumulate ? buffer(Buffer::sum) : output, none = 0;
        launch("vision_bf16_gemm_rows", tiles(outputs, 64), tiles(rows, 64), 256, matrix, none, input, target,
               inputs, outputs, rows);
        if (accumulate) {
            const long long elements = static_cast<long long>(rows) * outputs;
            launch("vision_add_rows", grid(elements), 1, 256, output, target, static_cast<int>(elements));
        }
    }
    // f32 rows -> what gemm() takes as its input.
    std::uint64_t as_input(std::uint64_t f32, std::uint64_t packed, int width, long long rows) const {
        if (!plan_.tensor_cores) return f32;
        const long long elements = rows * width;
        launch("diff_pack_rows_bf16", grid(elements), 1, 256, f32, packed, width, elements);
        return packed;
    }

    void run(int s, std::uint64_t weights) {
        const auto& step = plan_.steps[static_cast<std::size_t>(s)];
        const auto at = [&](int i) { return weights + step.parts[static_cast<std::size_t>(i)].offset; };
        const bool cores = plan_.tensor_cores;
        const int W = static_cast<int>(v_.width), F = static_cast<int>(v_.intermediate);
        const int heads = static_cast<int>(v_.heads), P = patches_;
        const std::uint64_t none = 0, x = buffer(Buffer::x), act = buffer(Buffer::act);
        const std::uint64_t packed_act = cores ? act : none, plain_act = cores ? none : act;
        constexpr float kEpsilon = 1e-5f;   // Pixtral's, fixed

        if (s == 0) {
            const int stride = static_cast<int>(step.parts[0].padded), patch = static_cast<int>(v_.patch);
            launch("mistral5_vision_patches", grid(static_cast<std::uint64_t>(P) * stride), 1, 256, pixels_,
                   packed_act, plain_act, height_, width_, patch, stride);
            gemm(at(0), act, x, stride, W, P, false);
            launch("mistral5_vision_norm", P, 1, 256, x, at(1), none, x, W, kEpsilon);
            return;
        }
        if (s <= static_cast<int>(v_.layers)) {
            const std::uint64_t qkv = buffer(Buffer::qkv), attention = buffer(Buffer::attention);
            launch("mistral5_vision_norm", P, 1, 256, x, at(4), packed_act, plain_act, W, kEpsilon);
            gemm(at(0), act, qkv, W, 3 * W, P, false);
            const float scale = 1.0f / std::sqrt(128.0f);
            if (cores) {
                const std::uint64_t q = buffer(Buffer::q16), k = buffer(Buffer::k16), vv = buffer(Buffer::v16);
                launch("mistral5_vision_pack_qkv", grid(3ull * heads * P * 64), 1, 256, qkv, q, k, vv, P, cols_,
                       heads, scale * 1.4426950408889634f, v_.rope_theta);
                launch("diff_flash_attention_bf16", tiles(P, 64), heads, 128, q, k, vv, attention, heads, heads,
                       P, 0, P, P, 0);
            } else {
                launch("mistral5_vision_rope", grid(2ull * heads * P * 64), 1, 256, qkv, P, cols_, heads,
                       v_.rope_theta);
                const int head_dim = 128, zero = 0, stride = 3 * W;
                launch("diff_attention_rows", tiles(P, 32), heads, 256, qkv, qkv + W * 4ull, qkv + 2ull * W * 4,
                       attention, heads, heads, head_dim, zero, P, P, stride, stride, scale, zero);
            }
            gemm(at(1), as_input(attention, act, W, P), x, W, W, P, true);

            launch("mistral5_vision_norm", P, 1, 256, x, at(5), packed_act, plain_act, W, kEpsilon);
            const std::uint64_t gate_up = buffer(Buffer::gate_up), hidden = buffer(Buffer::hidden);
            for (int first = 0; first < P; first += static_cast<int>(plan_.ffn_rows)) {
                const int rows = std::min(static_cast<int>(plan_.ffn_rows), P - first);
                const std::uint64_t in = act + static_cast<std::uint64_t>(first) * W * (cores ? 2 : 4);
                gemm(at(2), in, gate_up, W, 2 * F, rows, false);
                launch("diff_swiglu_gate_up", grid(static_cast<std::uint64_t>(rows) * F), 1, 256, gate_up, hidden,
                       F, rows);
                gemm(at(3), as_input(hidden, buffer(Buffer::hidden16), F, rows),
                     x + static_cast<std::uint64_t>(first) * W * 4, F, W, rows, true);
            }
            return;
        }
        // The projector.
        const int M = P / 4, out = static_cast<int>(plan_.out_width);
        const std::uint64_t normed = buffer(Buffer::attention), merged = buffer(Buffer::merged);
        const std::uint64_t adapter = buffer(Buffer::adapter), rows = buffer(Buffer::out);
        launch("mistral5_vision_norm", P, 1, 256, x, at(0), none, normed, W, epsilon_);
        launch("mistral5_vision_merge", grid(static_cast<std::uint64_t>(P) * W), 1, 256, normed, packed_act,
               plain_act, rows_, cols_, W);
        gemm(at(1), act, merged, 4 * W, W, M, false);
        gemm(at(2), as_input(merged, buffer(Buffer::merged16), W, M), adapter, W, out, M, false);
        if (v_.gelu_tanh)
            launch("vision_gelu_rows", grid(static_cast<std::uint64_t>(M) * out), 1, 256, adapter, M * out);
        else
            throw std::runtime_error("vision: only the tanh GELU projector is supported");
        gemm(at(3), as_input(adapter, buffer(Buffer::merged16), out, M), rows, out, out, M, false);
    }

    Mistral5Vision v_;
    float epsilon_;
    Plan plan_;
    const FlyweightV2Model* source_ = nullptr;
    std::uint64_t stream_ = 0, copy_stream_ = 0, pixels_ = 0;
    float* stage_pixels_ = nullptr;
    float* stage_rows_ = nullptr;
    std::array<Slot, 2> slots_{};
    std::array<std::uint64_t, static_cast<int>(Buffer::count)> buffers_{};
    std::vector<std::uint64_t> device_, events_;
    std::vector<void*> host_;
    int rows_ = 0, cols_ = 0, patches_ = 0, height_ = 0, width_ = 0;
};

}  // namespace flyweight::v2::mistral5
