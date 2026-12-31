// Mistral 5 ("NemoChonk") runtime: weights, the host forward and the C API.
// Included by v2_runtime.cpp, whose tensor table and kernel dispatchers it
// uses. The math is in flyweight_v2_mistral5.hpp, the host expert kernels in
// mistral5_cpu.*, and the device path in v2_mistral5_gpu.inc.
//
// Both paths walk a chunk of tokens block by block and share one host pass for
// the routed experts (`run_host_experts`): on a GPU that is where the experts
// that are not resident go, and without one it is where all of them go.

namespace flyweight::v2::mistral5 {

using flyweight::v2::bailing::Matrix;
using flyweight::v2::bailing::matvec;
using flyweight::v2::bailing::matvec_threads;
using flyweight::v2::bailing::rms_norm;
using flyweight::v2::bailing::row_bytes;
using flyweight::v2::bailing::row_decode;
using flyweight::v2::bailing::row_kernel;
using flyweight::v2::bailing::RowKernel;
using flyweight::v2::bailing::short_conv_step;

constexpr std::uint32_t kMxfp4Type = 39;
constexpr std::uint32_t kIq3xxsType = 18, kIq3sType = 21;
constexpr std::uint32_t kIq2xxsType = 16, kIq2xsType = 17, kIq2sType = 22;

// One routed expert's two projections. For MXFP4 the scales have their own
// pointers (see Mxfp4View); every other storage only uses the codes.
struct ExpertWeights {
    const std::uint8_t* up = nullptr;
    const std::uint8_t* up_scales = nullptr;
    const std::uint8_t* down = nullptr;
    const std::uint8_t* down_scales = nullptr;
};

struct ExpertLayer {
    std::uint32_t up_type = kMxfp4Type, down_type = kMxfp4Type;
    std::uint32_t latent = 0, hidden = 0, count = 0, used = 0;
    float scale = 1.0f, clamp = 0.0f;
    // The safetensors layout: separate planes, neighbours sharing a byte.
    bool planar = false;
    std::vector<ExpertWeights> experts;

    Mxfp4View up_view(std::uint32_t expert) const {
        return {experts[expert].up, experts[expert].up_scales,
                planar ? 16u : 17u, planar ? 1u : 17u, latent};
    }
    Mxfp4View down_view(std::uint32_t expert) const {
        return {experts[expert].down, experts[expert].down_scales,
                planar ? 16u : 17u, planar ? 1u : 17u, hidden};
    }
};

struct MixerWeights {
    // Gated delta product.
    Matrix q, k, v, decay, beta, gate, out;
    std::vector<float> q_conv, k_conv, v_conv, a_log, dt_bias, out_norm;
    // Attention shares q/k/v/out and adds the position indexer.
    Matrix index_q, index_k, index_weights;
    std::vector<float> index_q_norm, index_q_bias, index_k_norm, index_k_bias;
};

struct BlockWeights {
    Block layout;
    std::string prefix;
    LaneGains mixer_lanes, feed_lanes;
    std::vector<float> shortcut_read;
    std::vector<float> mixer_norm, feed_norm, shortcut_norm, latent_norm, router_bias;
    MixerWeights mixer;
    // Dense feed-forward, or the shared expert of an expert block.
    Matrix up, down;
    std::uint32_t feed_hidden = 0;
    Matrix router, latent_down, latent_up;
    ExpertLayer experts;
};

// The block that guesses the token after next, from the last hidden state and
// the next token's embedding. A plain residual instead of lanes.
struct DraftWeights {
    bool present = false;
    Matrix proj;
    std::vector<float> embed_norm, hidden_norm, out_norm;
    BlockWeights block;
};

struct Geometry {
    std::uint32_t hidden = 0, vocab = 0, lanes = 0;
    std::uint32_t heads = 0, kv_heads = 0, head_dim = 0;
    std::uint32_t index_heads = 0, index_dim = 0, index_top_k = 0;
    std::uint32_t conv = 0;
    DeltaShape delta;
    float decay_lower_bound = 0.0f, norm_epsilon = 1e-5f, clamp = 0.0f;
    float index_epsilon = 1e-6f;

    std::size_t kv_size() const { return static_cast<std::size_t>(kv_heads) * head_dim; }
    std::size_t query_size() const { return static_cast<std::size_t>(heads) * head_dim; }
    std::size_t conv_history() const { return conv - 1; }
};

struct Weights {
    const FlyweightV2Model* model = nullptr;
    Geometry geometry;
    Matrix embedding, output;
    std::vector<float> readout, output_norm;
    std::vector<BlockWeights> blocks;
    DraftWeights draft;
    std::unordered_map<std::string, const Tensor*> by_name;

    const Tensor* find(const std::string& name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second;
    }
    const Tensor& require(const std::string& name) const {
        const auto* tensor = find(name);
        if (!tensor) throw std::runtime_error("mistral5 checkpoint is missing tensor " + name);
        return *tensor;
    }
    static std::size_t elements(const Tensor& tensor) {
        std::size_t total = 1;
        for (const auto dimension : tensor.shape) total *= dimension;
        return total;
    }
    Matrix matrix(const std::string& name, std::size_t inputs, std::size_t outputs) const {
        const auto& tensor = require(name);
        if (tensor.shape.size() < 2 || tensor.shape[0] != inputs || tensor.shape[1] != outputs)
            throw std::runtime_error("mistral5 tensor " + name + " has an unexpected shape");
        return Matrix{tensor_data(*model, tensor), tensor.type};
    }
    std::vector<float> vector(const std::string& name, std::size_t count) const {
        const auto& tensor = require(name);
        if (elements(tensor) != count)
            throw std::runtime_error("mistral5 tensor " + name + " has an unexpected size");
        std::vector<float> out(count);
        row_decode(tensor_data(*model, tensor), tensor.type, count, out.data());
        return out;
    }

    // The factors a connection's small tensors stand for.
    std::vector<float> read_gains(const std::string& name) const {
        auto values = vector(name, geometry.lanes);
        return model->config.mistral5.gains_applied
            ? values : LaneGains::read_gains(values.data(), geometry.lanes);
    }
    void write_gains(const std::string& stem, LaneGains& out) const {
        const std::size_t lanes = geometry.lanes;
        const auto write = vector(stem + "_write.weight", lanes);
        const auto& own = model->config.mistral5;
        if (!own.gains_applied) {
            out.set_write(write.data(), vector(stem + "_retain.weight", lanes).data(), lanes,
                          own.max_forget);
            return;
        }
        // What each lane keeps, as the diagonal of a matrix that could mix them.
        const auto mix = vector(stem + "_retain.weight", lanes * lanes);
        out.add = write;
        out.keep.resize(lanes);
        for (std::size_t i = 0; i < lanes; ++i)
            for (std::size_t j = 0; j < lanes; ++j) {
                if (i == j) out.keep[i] = mix[i * lanes + j];
                else if (mix[i * lanes + j] != 0.0f)
                    throw std::runtime_error("mistral5 tensor " + stem + "_retain.weight mixes the "
                                             "residual lanes, which no published checkpoint does");
            }
    }

    void load_experts(const std::string& prefix, ExpertLayer& layer) const {
        layer.experts.resize(layer.count);
        if (const auto* up = find(prefix + "ffn_up_exps.weight")) {
            const auto& down = require(prefix + "ffn_down_exps.weight");
            const std::vector<std::uint64_t> up_shape{layer.latent, layer.hidden, layer.count};
            const std::vector<std::uint64_t> down_shape{layer.hidden, layer.latent, layer.count};
            if (up->shape != up_shape || down.shape != down_shape)
                throw std::runtime_error("mistral5 expert stacks under " + prefix +
                                         " have an unexpected shape");
            layer.up_type = up->type;
            layer.down_type = down.type;
            const std::size_t up_bytes = row_bytes(up->type, layer.latent) * layer.hidden;
            const std::size_t down_bytes = row_bytes(down.type, layer.hidden) * layer.latent;
            for (std::uint32_t e = 0; e < layer.count; ++e) {
                auto& expert = layer.experts[e];
                expert.up = tensor_data(*model, *up) + e * up_bytes;
                expert.down = tensor_data(*model, down) + e * down_bytes;
                // Interleaved blocks lead with the scale byte.
                if (layer.up_type == kMxfp4Type) expert.up_scales = expert.up++;
                if (layer.down_type == kMxfp4Type) expert.down_scales = expert.down++;
            }
            return;
        }
        layer.planar = true;
        for (std::uint32_t e = 0; e < layer.count; ++e) {
            const auto plane = [&](const char* side, const char* part, std::size_t bytes) {
                const auto& tensor = require(prefix + side + "." + std::to_string(e) + part);
                if (tensor.size < bytes)
                    throw std::runtime_error("mistral5 tensor " + tensor.name + " is truncated");
                return tensor_data(*model, tensor);
            };
            const std::size_t weights = static_cast<std::size_t>(layer.latent) * layer.hidden;
            layer.experts[e] = {plane("ffn_up_exps", ".codes", weights / 2),
                                plane("ffn_up_exps", ".scales", weights / 32),
                                plane("ffn_down_exps", ".codes", weights / 2),
                                plane("ffn_down_exps", ".scales", weights / 32)};
        }
    }

    void load_attention(const std::string& prefix, MixerWeights& mixer) const {
        const auto& g = geometry;
        mixer.q = matrix(prefix + "attn_q.weight", g.hidden, g.query_size());
        mixer.k = matrix(prefix + "attn_k.weight", g.hidden, g.kv_size());
        mixer.v = matrix(prefix + "attn_v.weight", g.hidden, g.kv_size());
        mixer.out = matrix(prefix + "attn_output.weight", g.query_size(), g.hidden);
        if (!g.index_heads) return;
        mixer.index_q = matrix(prefix + "idx_wq_b.weight", g.hidden,
                               static_cast<std::size_t>(g.index_heads) * g.index_dim);
        mixer.index_k = matrix(prefix + "idx_wk.weight", g.hidden, g.index_dim);
        mixer.index_weights = matrix(prefix + "idx_weights.weight", g.hidden, g.index_heads);
        mixer.index_q_norm = vector(prefix + "idx_q_norm.weight", g.hidden);
        mixer.index_q_bias = vector(prefix + "idx_q_norm.bias", g.hidden);
        mixer.index_k_norm = vector(prefix + "idx_k_norm.weight", g.index_dim);
        mixer.index_k_bias = vector(prefix + "idx_k_norm.bias", g.index_dim);
    }

    void load_delta(const std::string& prefix, MixerWeights& mixer) const {
        const auto& g = geometry;
        const auto& d = g.delta;
        mixer.q = matrix(prefix + "gdp_q.weight", g.hidden, d.query_size());
        mixer.k = matrix(prefix + "gdp_k.weight", g.hidden, d.key_size());
        mixer.v = matrix(prefix + "gdp_v.weight", g.hidden, d.value_size());
        mixer.decay = matrix(prefix + "gdp_decay.weight", g.hidden, d.heads);
        mixer.beta = matrix(prefix + "gdp_beta.weight", g.hidden,
                            static_cast<std::size_t>(d.heads) * d.updates);
        mixer.gate = matrix(prefix + "gdp_gate.weight", g.hidden, d.output_size());
        mixer.out = matrix(prefix + "gdp_out.weight", d.output_size(), g.hidden);
        mixer.q_conv = vector(prefix + "gdp_q_conv.weight", d.query_size() * g.conv);
        mixer.k_conv = vector(prefix + "gdp_k_conv.weight", d.key_size() * g.conv);
        mixer.v_conv = vector(prefix + "gdp_v_conv.weight", d.value_size() * g.conv);
        mixer.a_log = vector(prefix + "gdp_a_log.weight", d.heads);
        if (model->config.mistral5.rates_applied)
            for (auto& rate : mixer.a_log) {
                if (!(rate < 0.0f))
                    throw std::runtime_error("mistral5 tensor " + prefix + "gdp_a_log.weight has a decay "
                                             "rate that is not negative");
                rate = std::log(-rate);
            }
        mixer.dt_bias = vector(prefix + "gdp_dt_bias.weight", d.heads);
        mixer.out_norm = vector(prefix + "gdp_o_norm.weight", d.output_size());
    }

    void load(const FlyweightV2Model& source) {
        model = &source;
        by_name.reserve(source.tensors.size());
        for (const auto& tensor : source.tensors) by_name.emplace(tensor.name, &tensor);
        const auto& config = source.config;
        const auto& own = config.mistral5;
        auto& g = geometry;
        g.hidden = config.hidden_size;
        g.lanes = own.residual_lanes;
        g.heads = config.attention_heads;
        g.kv_heads = std::max(1u, config.attention_kv_heads);
        g.head_dim = config.key_length;
        g.index_heads = own.indexer_heads;
        g.index_dim = own.indexer_dim;
        g.index_top_k = own.indexer_top_k;
        g.index_epsilon = own.indexer_epsilon;
        g.conv = own.gdp_conv_kernel;
        g.delta = {own.gdp_heads, own.gdp_key_dim, own.gdp_value_dim, own.gdp_householder,
                   own.update_major};
        g.decay_lower_bound = own.gdp_decay_lower_bound;
        g.norm_epsilon = config.rms_norm_epsilon;
        g.clamp = own.relu_clamp;

        if (!find("token_embd.weight") && find("mtp.proj.weight"))
            throw std::runtime_error("this file holds only a mistral5 draft block: open the model "
                                     "itself, with this file as --mtp-model");
        const auto& table = require("token_embd.weight");
        if (table.shape.size() != 2 || table.shape[0] != g.hidden)
            throw std::runtime_error("mistral5 token_embd.weight has an unexpected shape");
        g.vocab = static_cast<std::uint32_t>(table.shape[1]);
        embedding = Matrix{tensor_data(source, table), table.type};
        output = matrix("output.weight", g.hidden, g.vocab);
        output_norm = vector("output_norm.weight", g.hidden);
        readout = read_gains("output_wide_read.weight");

        const auto layout = parse_pattern(own.layer_pattern);
        blocks.resize(layout.size());
        for (std::size_t n = 0; n < layout.size(); ++n) {
            auto& block = blocks[n];
            block.layout = layout[n];
            block.prefix = "blk." + std::to_string(n) + ".";
            const auto connection = [&](const char* side, LaneGains& lanes) {
                const std::string stem = block.prefix + side;
                lanes.read = read_gains(stem + "_read.weight");
                write_gains(stem, lanes);
            };
            if (block.layout.mixer != Mixer::none) {
                connection("attn", block.mixer_lanes);
                block.mixer_norm = vector(block.prefix + "attn_norm.weight", g.hidden);
                if (block.layout.mixer == Mixer::delta) load_delta(block.prefix, block.mixer);
                else load_attention(block.prefix, block.mixer);
            }
            if (block.layout.feed == Feed::none) continue;
            connection("ffn", block.feed_lanes);
            block.feed_norm = vector(block.prefix + "ffn_norm.weight", g.hidden);
            if (block.layout.feed == Feed::dense) {
                block.feed_hidden = config.dense_intermediate_size;
                block.up = matrix(block.prefix + "ffn_up.weight", g.hidden, block.feed_hidden);
                block.down = matrix(block.prefix + "ffn_down.weight", block.feed_hidden, g.hidden);
                continue;
            }
            auto& experts = block.experts;
            experts.latent = own.latent_size;
            experts.hidden = config.expert_intermediate_size;
            experts.count = config.expert_count;
            experts.used = config.expert_used_count;
            experts.scale = own.expert_scale;
            experts.clamp = own.relu_clamp;
            block.shortcut_read = read_gains(block.prefix + "moe_sc_read.weight");
            block.shortcut_norm = vector(block.prefix + "moe_sc_norm.weight", g.hidden);
            block.router = matrix(block.prefix + "ffn_gate_inp.weight", g.hidden, experts.count);
            block.router_bias = vector(block.prefix + "ffn_exp_probs_b", experts.count);
            block.latent_down = matrix(block.prefix + "moe_down_proj.weight", g.hidden, experts.latent);
            block.latent_norm = vector(block.prefix + "moe_up_norm.weight", experts.latent);
            block.latent_up = matrix(block.prefix + "moe_up_proj.weight", experts.latent, g.hidden);
            // `expert_shared_count` experts of the routed width, fused by the
            // converter into one matrix.
            const auto& shared = require(block.prefix + "ffn_up_shexp.weight");
            block.feed_hidden = shared.shape.size() == 2
                ? static_cast<std::uint32_t>(shared.shape[1]) : 0;
            block.up = matrix(block.prefix + "ffn_up_shexp.weight", g.hidden, block.feed_hidden);
            block.down = matrix(block.prefix + "ffn_down_shexp.weight", block.feed_hidden, g.hidden);
            load_experts(block.prefix, experts);
        }
        if (find("mtp.proj.weight")) load_draft(config);
    }

    // The draft block of an attached GGUF (adapt_draft_gguf).
    void load_draft(const ModelConfig& config) {
        const auto& own = config.mistral5;
        const auto& g = geometry;
        auto& block = draft.block;
        block.prefix = "mtp.";
        block.layout = {Mixer::attention, Feed::experts};
        draft.proj = matrix("mtp.proj.weight", 2 * static_cast<std::size_t>(g.hidden), g.hidden);
        draft.embed_norm = vector("mtp.embed_norm.weight", g.hidden);
        draft.hidden_norm = vector("mtp.hidden_norm.weight", g.hidden);
        draft.out_norm = vector("mtp.out_norm.weight", g.hidden);
        block.mixer_norm = vector("mtp.attn_norm.weight", g.hidden);
        load_attention(block.prefix, block.mixer);
        block.feed_norm = vector("mtp.ffn_norm.weight", g.hidden);
        auto& experts = block.experts;
        experts.latent = own.latent_size;
        experts.hidden = config.expert_intermediate_size;
        experts.count = config.expert_count;
        experts.used = config.expert_used_count;
        experts.scale = own.expert_scale;
        experts.clamp = own.relu_clamp;
        block.shortcut_norm = vector("mtp.moe_sc_norm.weight", g.hidden);
        block.router = matrix("mtp.ffn_gate_inp.weight", g.hidden, experts.count);
        block.router_bias = vector("mtp.ffn_exp_probs_b", experts.count);
        block.latent_down = matrix("mtp.moe_down_proj.weight", g.hidden, experts.latent);
        block.latent_norm = vector("mtp.moe_up_norm.weight", experts.latent);
        block.latent_up = matrix("mtp.moe_up_proj.weight", experts.latent, g.hidden);
        const auto& shared = require("mtp.ffn_up_shexp.weight");
        block.feed_hidden = shared.shape.size() == 2 ? static_cast<std::uint32_t>(shared.shape[1]) : 0;
        block.up = matrix("mtp.ffn_up_shexp.weight", g.hidden, block.feed_hidden);
        block.down = matrix("mtp.ffn_down_shexp.weight", block.feed_hidden, g.hidden);
        load_experts(block.prefix, experts);
        draft.present = true;
    }
};

// The routed experts of one layer for a chunk of tokens, on the host.
//
// `ids`/`weights` hold `used` routes per token. A route whose `skip` byte is
// set belongs to someone else (the device) and contributes nothing here.
// `latents` is [tokens][latent]; `output` receives the weighted sums in the
// same shape.
//
// Two schedules. When there are many more experts than threads -- prefill --
// each thread takes whole experts, so an expert's activations never leave its
// L2. Otherwise every expert is cut into row blocks across the team, which is
// what a single token needs to load all of the memory channels. A token's
// routes are summed in rank order afterwards either way, so the schedule
// cannot change a result.
class HostExperts {
public:
    void run(const ExpertLayer& layer, int tokens, const std::int32_t* ids,
             const float* weights, const std::uint8_t* skip,
             const float* latents, float* output) {
        const int used = static_cast<int>(layer.used);
        const auto L = static_cast<std::size_t>(layer.latent);
        std::fill(output, output + static_cast<std::size_t>(tokens) * L, 0.0f);
        group(layer, tokens, ids, skip);
        if (groups_.empty()) return;
        const float* inputs = latents;
        if (layer.planar) {
            paired_.resize(static_cast<std::size_t>(tokens) * L);
            for (int t = 0; t < tokens; ++t)
                pair_lanes(latents + t * L, static_cast<int>(L), paired_.data() + t * L);
            inputs = paired_.data();
        }
        partial_.resize(routes_.size() * L);
        const int threads = matvec_threads();
        if (static_cast<int>(groups_.size()) >= 2 * threads) whole_experts(layer, inputs, threads);
        else row_blocks(layer, inputs, threads);

        const auto sum = [&](int t) {
            float* total = output + t * L;
            for (int k = 0; k < used; ++k) {
                const int at = place_[static_cast<std::size_t>(t) * used + k];
                if (at < 0) continue;
                const float weight = weights[static_cast<std::size_t>(t) * used + k];
                const float* part = partial_.data() + at * L;
                for (std::size_t i = 0; i < L; ++i) total[i] += weight * part[i];
            }
        };
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (tokens >= 64)
#endif
        for (int t = 0; t < tokens; ++t) sum(t);
    }

private:
    struct Group { int expert, begin, count; };
    std::vector<Group> groups_;
    std::vector<int> routes_;   // grouped by expert: the token of each route
    std::vector<int> place_;    // route -> its position in routes_, or -1
    std::vector<int> counts_;
    std::vector<float> paired_, activated_, partial_;

    void group(const ExpertLayer& layer, int tokens, const std::int32_t* ids,
               const std::uint8_t* skip) {
        const int total = tokens * static_cast<int>(layer.used);
        counts_.assign(layer.count + 1, 0);
        place_.assign(total, -1);
        int kept = 0;
        for (int r = 0; r < total; ++r)
            if (!skip || !skip[r]) { ++counts_[ids[r]]; ++kept; }
        groups_.clear();
        int begin = 0;
        for (std::uint32_t e = 0; e < layer.count; ++e) {
            const int count = counts_[e];
            if (count) groups_.push_back({static_cast<int>(e), begin, count});
            counts_[e] = begin;
            begin += count;
        }
        routes_.resize(kept);
        for (int r = 0; r < total; ++r) {
            if (skip && skip[r]) continue;
            place_[r] = counts_[ids[r]]++;
            routes_[place_[r]] = r / static_cast<int>(layer.used);
        }
        // Longest first, so the last experts handed out are the cheap ones.
        std::stable_sort(groups_.begin(), groups_.end(),
                         [](const Group& a, const Group& b) { return a.count > b.count; });
    }

    // `rows` weight rows against `count` vectors; store(row, vector, value).
    template <typename Store>
    static void project(std::uint32_t type, const Mxfp4View& view, int first, int rows,
                        const float* const* vectors, int count, Store store) {
        thread_local std::vector<float> decoded, values;
        const int width = static_cast<int>(view.elements);
        if (type == kMxfp4Type && count <= 2) {
            values.resize(rows);
            for (int v = 0; v < count; ++v) {
                mxfp4_dot_rows(view, first, rows, vectors[v], values.data());
                for (int r = 0; r < rows; ++r) store(r, v, values[r]);
            }
            return;
        }
        // The IQ types' SIMD dots beat unpacking rows for the GEMM below at any
        // count: their unpacking is scalar, and took nearly all of a prompt.
        const bool iq = type == kIq2xxsType || type == kIq2xsType || type == kIq2sType ||
            type == kIq3xxsType || type == kIq3sType;
        const auto kernel = type != kMxfp4Type ? row_kernel(type, width) : RowKernel{};
        if (type != kMxfp4Type && (count <= 2 || (iq && kernel.path != RowKernel::Path::Scalar))) {
            for (int r = 0; r < rows; ++r)
                for (int v = 0; v < count; ++v)
                    store(r, v, kernel(view.codes, vectors[v], width,
                                       static_cast<std::size_t>(first) + r));
            return;
        }
        constexpr int kTile = 4;
        decoded.resize(static_cast<std::size_t>(kTile) * width);
        values.resize(static_cast<std::size_t>(kTile) * count);
        for (int start = 0; start < rows; start += kTile) {
            const int tile = std::min(kTile, rows - start);
            if (type == kMxfp4Type) {
                mxfp4_decode_rows(view, first + start, tile, decoded.data());
            } else {
                const auto stride = row_bytes(type, width);
                for (int r = 0; r < tile; ++r)
                    row_decode(view.codes + (first + start + r) * stride, type, width,
                               decoded.data() + static_cast<std::size_t>(r) * width);
            }
            qwen_f32_gemm_rows(decoded.data(), tile, vectors, count, width, values.data());
            for (int r = 0; r < tile; ++r)
                for (int v = 0; v < count; ++v)
                    store(start + r, v, values[static_cast<std::size_t>(r) * count + v]);
        }
    }

    // Activate a span of one route's hidden vector, leaving it in the lane
    // order the down projection reads. `count` covers whole 32-lane blocks
    // whenever the layout needs pairing.
    static void activate(const ExpertLayer& layer, float* values, int count) {
        relu2_clamped_inplace(values, count, layer.clamp);
        if (!layer.planar) return;
        float block[32];
        for (int at = 0; at + 32 <= count; at += 32) {
            pair_lanes(values + at, 32, block);
            std::memcpy(values + at, block, sizeof(block));
        }
    }

    void row_blocks(const ExpertLayer& layer, const float* inputs, int threads) {
        const int L = static_cast<int>(layer.latent), F = static_cast<int>(layer.hidden);
        // About 50 KB of weights a task at the published shape: small enough
        // to balance, large enough that handing one out is free.
        constexpr int kUpRows = 128, kDownRows = 24;
        const int up_blocks = (F + kUpRows - 1) / kUpRows;
        const int down_blocks = (L + kDownRows - 1) / kDownRows;
        const int groups = static_cast<int>(groups_.size());
        activated_.resize(routes_.size() * F);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
        {
            std::vector<const float*> vectors;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int task = 0; task < groups * up_blocks; ++task) {
                const auto& group = groups_[task / up_blocks];
                const int first = (task % up_blocks) * kUpRows;
                const int rows = std::min(kUpRows, F - first);
                vectors.resize(group.count);
                for (int i = 0; i < group.count; ++i)
                    vectors[i] = inputs + static_cast<std::size_t>(routes_[group.begin + i]) * L;
                float* hidden = activated_.data() + static_cast<std::size_t>(group.begin) * F + first;
                project(layer.up_type, layer.up_view(group.expert), first, rows,
                        vectors.data(), group.count, [&](int r, int v, float value) {
                            hidden[static_cast<std::size_t>(v) * F + r] = value;
                        });
                for (int i = 0; i < group.count; ++i)
                    activate(layer, hidden + static_cast<std::size_t>(i) * F, rows);
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int task = 0; task < groups * down_blocks; ++task) {
                const auto& group = groups_[task / down_blocks];
                const int first = (task % down_blocks) * kDownRows;
                const int rows = std::min(kDownRows, L - first);
                vectors.resize(group.count);
                for (int i = 0; i < group.count; ++i)
                    vectors[i] = activated_.data() + static_cast<std::size_t>(group.begin + i) * F;
                float* part = partial_.data() + static_cast<std::size_t>(group.begin) * L + first;
                project(layer.down_type, layer.down_view(group.expert), first, rows,
                        vectors.data(), group.count, [&](int r, int v, float value) {
                            part[static_cast<std::size_t>(v) * L + r] = value;
                        });
            }
        }
        (void)threads;
    }

    void whole_experts(const ExpertLayer& layer, const float* inputs, int threads) {
        const int L = static_cast<int>(layer.latent), F = static_cast<int>(layer.hidden);
        // Tokens taken through both projections at a time: 24 hidden vectors
        // are 384 KB at the published width, which an L2 holds with room for
        // the decoded rows.
        constexpr int kTokens = 24;
        const int groups = static_cast<int>(groups_.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
        {
            std::vector<float> hidden(static_cast<std::size_t>(kTokens) * F);
            const float* vectors[kTokens];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int g = 0; g < groups; ++g) {
                const auto& group = groups_[g];
                for (int begin = 0; begin < group.count; begin += kTokens) {
                    const int count = std::min(kTokens, group.count - begin);
                    for (int i = 0; i < count; ++i)
                        vectors[i] = inputs +
                            static_cast<std::size_t>(routes_[group.begin + begin + i]) * L;
                    project(layer.up_type, layer.up_view(group.expert), 0, F, vectors, count,
                            [&](int r, int v, float value) {
                                hidden[static_cast<std::size_t>(v) * F + r] = value;
                            });
                    for (int i = 0; i < count; ++i) {
                        activate(layer, hidden.data() + static_cast<std::size_t>(i) * F, F);
                        vectors[i] = hidden.data() + static_cast<std::size_t>(i) * F;
                    }
                    float* part = partial_.data() +
                        static_cast<std::size_t>(group.begin + begin) * L;
                    project(layer.down_type, layer.down_view(group.expert), 0, L, vectors, count,
                            [&](int r, int v, float value) {
                                part[static_cast<std::size_t>(v) * L + r] = value;
                            });
                }
            }
        }
        (void)threads;
    }
};

// What one sequence carries from token to token on the host.
// Rows that stand in for some tokens' embeddings (an image's, from the vision
// tower): rows[i] replaces token at[i] of the call, counted from its first.
// `at` is ascending. `first` is where the current chunk starts in the call.
struct Embedded {
    const std::uint32_t* at = nullptr;
    const float* rows = nullptr;
    std::uint32_t count = 0;

    // The row for token `t` of a chunk that starts at `first`, or null.
    const float* row(std::uint32_t first, std::uint32_t t, std::size_t width) const {
        const auto* end = at + count;
        const auto* hit = std::lower_bound(at, end, first + t);
        return hit != end && *hit == first + t ? rows + (hit - at) * width : nullptr;
    }
};

struct HostBlockState {
    std::vector<float> delta, q_window, k_window, v_window;
    std::vector<float> keys, values, index_keys;
};
struct HostSequence {
    std::uint32_t position = 0;
    std::vector<HostBlockState> blocks;
};

class HostForward {
public:
    static constexpr int kChunk = 64;

    HostForward(const Weights& weights, std::uint32_t capacity, std::uint32_t slots)
        : w_(weights), capacity_(capacity), sequences_(slots) {
        for (std::uint32_t s = 0; s < slots; ++s) reset(s);
    }

    std::uint32_t position(std::uint32_t slot) const { return sequences_[slot].position; }

    void reset(std::uint32_t slot) {
        auto& sequence = sequences_[slot];
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        sequence.position = 0;
        sequence.blocks.resize(w_.blocks.size());
        for (std::size_t n = 0; n < w_.blocks.size(); ++n) {
            auto& state = sequence.blocks[n];
            if (w_.blocks[n].layout.mixer == Mixer::delta) {
                state.delta.assign(d.state_size(), 0.0f);
                state.q_window.assign(d.query_size() * g.conv_history(), 0.0f);
                state.k_window.assign(d.key_size() * g.conv_history(), 0.0f);
                state.v_window.assign(d.value_size() * g.conv_history(), 0.0f);
            } else if (w_.blocks[n].layout.mixer == Mixer::attention) {
                state.keys.clear();
                state.values.clear();
                state.index_keys.clear();
            }
        }
    }

    // Visit every array a sequence carries, for saving and restoring one.
    template <typename F> void each_array(std::uint32_t slot, F&& visit) {
        for (auto& state : sequences_[slot].blocks)
            for (auto* array : {&state.delta, &state.q_window, &state.k_window, &state.v_window,
                                &state.keys, &state.values, &state.index_keys})
                visit(*array);
    }
    void set_position(std::uint32_t slot, std::uint32_t position) {
        sequences_[slot].position = position;
    }

    // Up to kChunk tokens. `logits`, when given, receives the last one's.
    void run(std::uint32_t slot, const std::uint32_t* tokens, int count, float* logits,
             const Embedded& embedded = {}, std::uint32_t first = 0) {
        const auto& g = w_.geometry;
        const std::size_t n = g.hidden, lane_floats = n * g.lanes;
        lanes_.resize(static_cast<std::size_t>(count) * lane_floats);
        input_.resize(static_cast<std::size_t>(count) * n);
        routed_in_.resize(static_cast<std::size_t>(count) * n);
        update_.resize(static_cast<std::size_t>(count) * n);
        const auto stride = row_bytes(w_.embedding.type, n);
        for (int t = 0; t < count; ++t) {
            float* lanes = lanes_.data() + t * lane_floats;
            if (const float* row = embedded.row(first, t, n)) std::copy(row, row + n, lanes);
            else row_decode(static_cast<const std::uint8_t*>(w_.embedding.data) + tokens[t] * stride,
                            w_.embedding.type, n, lanes);
            for (std::uint32_t k = 1; k < g.lanes; ++k) std::copy(lanes, lanes + n, lanes + k * n);
        }
        auto& sequence = sequences_[slot];
        for (std::size_t b = 0; b < w_.blocks.size(); ++b) {
            const auto& block = w_.blocks[b];
            if (block.layout.feed == Feed::experts)
                read_normed(count, block.shortcut_read, block.shortcut_norm, routed_in_);
            if (block.layout.mixer != Mixer::none) {
                read_normed(count, block.mixer_lanes.read, block.mixer_norm, input_);
                for (int t = 0; t < count; ++t) {
                    const float* x = input_.data() + t * n;
                    float* u = update_.data() + t * n;
                    if (block.layout.mixer == Mixer::delta)
                        delta(block.mixer, sequence.blocks[b], x, u);
                    else
                        attention(block.mixer, sequence.blocks[b], x, u);
                }
                write(count, block.mixer_lanes);
            }
            if (block.layout.feed == Feed::none) continue;
            read_normed(count, block.feed_lanes.read, block.feed_norm, input_);
            hidden_.resize(block.feed_hidden);
            for (int t = 0; t < count; ++t) {
                matvec(block.up, input_.data() + t * n, n, block.feed_hidden, hidden_.data());
                relu2_clamped_inplace(hidden_.data(), static_cast<int>(block.feed_hidden), g.clamp);
                matvec(block.down, hidden_.data(), block.feed_hidden, n, update_.data() + t * n);
            }
            if (block.layout.feed == Feed::experts) add_routed(block, count);
            write(count, block.feed_lanes);
        }
        sequence.position += static_cast<std::uint32_t>(count);
        if (!logits) return;
        scratch_.resize(n);
        lane_read(lanes_.data() + static_cast<std::size_t>(count - 1) * lane_floats,
                  w_.readout.data(), g.lanes, n, scratch_.data());
        rms_norm(scratch_.data(), w_.output_norm.data(), n, g.norm_epsilon, scratch_.data());
        matvec(w_.output, scratch_.data(), n, g.vocab, logits);
    }

private:
    const Weights& w_;
    std::uint32_t capacity_;
    std::vector<HostSequence> sequences_;
    HostExperts experts_;
    std::vector<float> lanes_, input_, routed_in_, update_, hidden_, scratch_;
    std::vector<float> q_, k_, v_, beta_, decay_, gate_, mixed_, convolved_;
    std::vector<float> route_logits_, route_weights_, latents_, sums_;
    std::vector<std::int32_t> route_ids_;

    void read_normed(int count, const std::vector<float>& gains, const std::vector<float>& norm,
                     std::vector<float>& out) {
        const auto& g = w_.geometry;
        const std::size_t n = g.hidden;
        for (int t = 0; t < count; ++t) {
            float* row = out.data() + t * n;
            lane_read(lanes_.data() + t * n * g.lanes, gains.data(), g.lanes, n, row);
            rms_norm(row, norm.data(), n, g.norm_epsilon, row);
        }
    }
    void write(int count, const LaneGains& gains) {
        const auto& g = w_.geometry;
        for (int t = 0; t < count; ++t)
            lane_write(lanes_.data() + static_cast<std::size_t>(t) * g.hidden * g.lanes,
                       gains.keep.data(), gains.add.data(), g.lanes, g.hidden,
                       update_.data() + static_cast<std::size_t>(t) * g.hidden);
    }

    void delta(const MixerWeights& m, HostBlockState& state, const float* x, float* out) {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const std::size_t n = g.hidden;
        q_.resize(d.query_size());
        k_.resize(d.key_size());
        v_.resize(d.value_size());
        decay_.resize(d.heads);
        beta_.resize(static_cast<std::size_t>(d.heads) * d.updates);
        gate_.resize(d.output_size());
        mixed_.resize(d.output_size());
        matvec(m.q, x, n, d.query_size(), q_.data());
        matvec(m.k, x, n, d.key_size(), k_.data());
        matvec(m.v, x, n, d.value_size(), v_.data());
        matvec(m.decay, x, n, d.heads, decay_.data());
        matvec(m.beta, x, n, beta_.size(), beta_.data());
        matvec(m.gate, x, n, gate_.size(), gate_.data());
        // Into a buffer of its own: the convolution pushes the raw projection
        // into its window after writing the output, so running it in place
        // would feed the activated values back as history.
        const auto convolve = [&](std::vector<float>& values, const std::vector<float>& taps,
                                  std::vector<float>& window) {
            convolved_.resize(values.size());
            short_conv_step(values.data(), taps.data(), values.size(), g.conv, window.data(),
                            convolved_.data());
            values.swap(convolved_);
        };
        convolve(q_, m.q_conv, state.q_window);
        convolve(k_, m.k_conv, state.k_window);
        convolve(v_, m.v_conv, state.v_window);
        const int heads = static_cast<int>(d.heads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads()) if (d.state_size() >= 65536)
#endif
        for (int h = 0; h < heads; ++h) {
            const float decay = delta_decay(decay_[h], m.a_log[h], m.dt_bias[h], g.decay_lower_bound);
            const std::size_t entry = d.first_entry(h);
            delta_head_step(d, q_.data() + static_cast<std::size_t>(h) * d.key_dim,
                            k_.data() + entry * d.key_dim, v_.data() + entry * d.value_dim,
                            beta_.data() + entry, decay,
                            state.delta.data() + static_cast<std::size_t>(h) * d.key_dim * d.value_dim,
                            mixed_.data() + static_cast<std::size_t>(h) * d.value_dim);
        }
        delta_finish(d, gate_.data(), m.out_norm.data(), g.norm_epsilon, mixed_.data());
        matvec(m.out, mixed_.data(), d.output_size(), n, out);
    }

    void attention(const MixerWeights& m, HostBlockState& state, const float* x, float* out) {
        const auto& g = w_.geometry;
        const std::size_t n = g.hidden, kv = g.kv_size(), D = g.head_dim;
        q_.resize(g.query_size());
        k_.resize(kv);
        v_.resize(kv);
        matvec(m.q, x, n, g.query_size(), q_.data());
        matvec(m.k, x, n, kv, k_.data());
        matvec(m.v, x, n, kv, v_.data());
        state.keys.insert(state.keys.end(), k_.begin(), k_.end());
        state.values.insert(state.values.end(), v_.begin(), v_.end());
        const std::size_t length = state.keys.size() / kv;

        std::vector<std::uint32_t> selected;
        std::vector<float> scores(length, 0.0f);
        if (g.index_heads) {
            const std::size_t I = g.index_dim, H = g.index_heads;
            scratch_.resize(n);
            std::vector<float> query(H * I), key(I), mix(H);
            matvec(m.index_k, x, n, I, key.data());
            layer_norm(key.data(), m.index_k_norm.data(), m.index_k_bias.data(), I,
                       g.index_epsilon, key.data());
            state.index_keys.insert(state.index_keys.end(), key.begin(), key.end());
            if (length > g.index_top_k) {
                layer_norm(x, m.index_q_norm.data(), m.index_q_bias.data(), n,
                           g.index_epsilon, scratch_.data());
                matvec(m.index_q, scratch_.data(), n, H * I, query.data());
                matvec(m.index_weights, x, n, H, mix.data());
                const float scale = 1.0f / std::sqrt(static_cast<float>(H * I));
                for (std::size_t j = 0; j < length; ++j) {
                    const float* past = state.index_keys.data() + j * I;
                    for (std::size_t h = 0; h < H; ++h) {
                        float dot = 0.0f;
                        for (std::size_t i = 0; i < I; ++i) dot += query[h * I + i] * past[i];
                        if (dot > 0.0f) scores[j] += mix[h] * scale * dot;
                    }
                }
            }
        }
        select_positions(scores, g.index_heads ? g.index_top_k : 0, selected);

        mixed_.assign(g.query_size(), 0.0f);
        std::vector<float> share(selected.size());
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const std::uint32_t heads_per_kv = g.heads / g.kv_heads;
        for (std::uint32_t h = 0; h < g.heads; ++h) {
            const std::size_t offset = static_cast<std::size_t>(h / heads_per_kv) * D;
            const float* query = q_.data() + h * D;
            float largest = -std::numeric_limits<float>::infinity();
            for (std::size_t s = 0; s < selected.size(); ++s) {
                const float* past = state.keys.data() + selected[s] * kv + offset;
                float dot = 0.0f;
                for (std::size_t i = 0; i < D; ++i) dot += query[i] * past[i];
                share[s] = dot * scale;
                largest = std::max(largest, share[s]);
            }
            float total = 0.0f;
            for (auto& value : share) total += value = std::exp(value - largest);
            float* head = mixed_.data() + h * D;
            for (std::size_t s = 0; s < selected.size(); ++s) {
                const float* past = state.values.data() + selected[s] * kv + offset;
                const float weight = share[s] / total;
                for (std::size_t i = 0; i < D; ++i) head[i] += weight * past[i];
            }
        }
        matvec(m.out, mixed_.data(), g.query_size(), n, out);
    }

    void add_routed(const BlockWeights& block, int count) {
        const auto& g = w_.geometry;
        const auto& layer = block.experts;
        const std::size_t n = g.hidden, L = layer.latent;
        const std::size_t routes = static_cast<std::size_t>(count) * layer.used;
        route_logits_.resize(layer.count);
        route_ids_.resize(routes);
        route_weights_.resize(routes);
        latents_.resize(static_cast<std::size_t>(count) * L);
        sums_.resize(static_cast<std::size_t>(count) * L);
        for (int t = 0; t < count; ++t) {
            const float* x = routed_in_.data() + t * n;
            matvec(block.router, x, n, layer.count, route_logits_.data());
            route(route_logits_.data(), block.router_bias.data(), layer.count, layer.used,
                  layer.scale, route_ids_.data() + static_cast<std::size_t>(t) * layer.used,
                  route_weights_.data() + static_cast<std::size_t>(t) * layer.used);
            matvec(block.latent_down, x, n, L, latents_.data() + t * L);
        }
        experts_.run(layer, count, route_ids_.data(), route_weights_.data(), nullptr,
                     latents_.data(), sums_.data());
        scratch_.resize(n);
        for (int t = 0; t < count; ++t) {
            float* sum = sums_.data() + t * L;
            rms_norm(sum, block.latent_norm.data(), L, g.norm_epsilon, sum);
            matvec(block.latent_up, sum, L, n, scratch_.data());
            float* u = update_.data() + t * n;
            for (std::size_t i = 0; i < n; ++i) u[i] += scratch_[i];
        }
    }
};

}  // namespace flyweight::v2::mistral5

#include "v2_mistral5_gpu.inc"

struct FlyweightV2Mistral5Runtime {
    flyweight::v2::mistral5::Weights weights;
    std::unique_ptr<flyweight::v2::mistral5::HostForward> host;
    std::unique_ptr<flyweight::v2::mistral5::DeviceForward> device;
    std::uint32_t capacity = 0, slots = 1;
    // Set when an evaluation threw partway: the sequence's recurrent state is
    // then neither the old one nor the new, and only a reset or a restore
    // makes it usable again.
    std::vector<std::uint8_t> broken;

    void check_slot(std::uint32_t slot) const {
        if (slot >= slots) throw std::runtime_error("mistral5 sequence slot is out of range");
    }
    std::uint32_t position(std::uint32_t slot) const {
        return device ? device->position(slot) : host->position(slot);
    }
    void reset(std::uint32_t slot) {
        if (device) device->reset(slot);
        else host->reset(slot);
        broken[slot] = 0;
    }
};

extern "C" {

int flyweight_v2_mistral5_create(const FlyweightV2Model* model,
                                 const FlyweightV2Mistral5Options* options,
                                 FlyweightV2Mistral5Runtime** out) {
    return guarded([&] {
        if (!model || !options || !out) throw std::runtime_error("invalid mistral5 runtime arguments");
        *out = nullptr;
        if (model->architecture != "mistral5")
            throw std::runtime_error("the mistral5 runtime cannot run a " + model->architecture + " model");
        auto runtime = std::make_unique<FlyweightV2Mistral5Runtime>();
        runtime->capacity = options->context_limit ? options->context_limit : 4096;
        runtime->slots = std::max(1u, options->slots);
        runtime->broken.assign(runtime->slots, 0);
        runtime->weights.load(*model);
        if (options->device_mode != FLYWEIGHT_V2_MISTRAL5_HOST) {
            std::string reason;
            runtime->device = flyweight::v2::mistral5::DeviceForward::create(
                runtime->weights, *options, runtime->capacity, runtime->slots, reason);
            if (!runtime->device && options->device_mode == FLYWEIGHT_V2_MISTRAL5_DEVICE)
                throw std::runtime_error("mistral5 cannot run on the GPU: " + reason);
            if (!runtime->device && !reason.empty())
                std::fprintf(stderr, "[flyweight] mistral5: running on the CPU (%s)\n", reason.c_str());
        }
        if (!runtime->device)
            runtime->host = std::make_unique<flyweight::v2::mistral5::HostForward>(
                runtime->weights, runtime->capacity, runtime->slots);
        *out = runtime.release();
        return 0;
    });
}

void flyweight_v2_mistral5_destroy(FlyweightV2Mistral5Runtime* runtime) { delete runtime; }

int flyweight_v2_mistral5_reset(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot) {
    return guarded([&] {
        if (!runtime) throw std::runtime_error("invalid mistral5 runtime");
        runtime->check_slot(slot);
        runtime->reset(slot);
        return 0;
    });
}

int flyweight_v2_mistral5_position(const FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                   std::uint32_t* out) {
    return guarded([&] {
        if (!runtime || !out) throw std::runtime_error("invalid mistral5 runtime");
        runtime->check_slot(slot);
        *out = runtime->position(slot);
        return 0;
    });
}

int flyweight_v2_mistral5_eval(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                               const std::uint32_t* tokens, std::uint32_t count, float* logits) {
    return flyweight_v2_mistral5_eval_embedded(runtime, slot, tokens, count, nullptr, nullptr, 0,
                                               logits);
}

int flyweight_v2_mistral5_encode_image(FlyweightV2Mistral5Runtime* runtime, const float* pixels,
                                       std::uint32_t height, std::uint32_t width, float* rows) {
    return guarded([&] {
        if (!runtime || !pixels || !rows) throw std::runtime_error("invalid mistral5 image arguments");
        if (!runtime->device)
            throw std::runtime_error("the mistral5 vision tower needs the GPU runtime");
        runtime->device->encode_image(pixels, static_cast<int>(height), static_cast<int>(width), rows);
        return 0;
    });
}

int flyweight_v2_mistral5_eval_embedded(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                        const std::uint32_t* tokens, std::uint32_t count,
                                        const std::uint32_t* at, const float* rows,
                                        std::uint32_t embedded_count, float* logits) {
    return guarded([&] {
        if (!runtime || !tokens || !count) throw std::runtime_error("invalid mistral5 eval arguments");
        if (embedded_count && (!at || !rows))
            throw std::runtime_error("invalid mistral5 embedded rows");
        for (std::uint32_t i = 0; i < embedded_count; ++i)
            if (at[i] >= count || (i && at[i] <= at[i - 1]))
                throw std::runtime_error("mistral5 embedded positions must ascend within the tokens");
        const flyweight::v2::mistral5::Embedded embedded{at, rows, embedded_count};
        runtime->check_slot(slot);
        if (runtime->broken[slot])
            throw std::runtime_error("this mistral5 sequence failed mid-evaluation; reset it first");
        const auto vocabulary = runtime->weights.geometry.vocab;
        for (std::uint32_t t = 0; t < count; ++t)
            if (tokens[t] >= vocabulary) throw std::runtime_error("mistral5 token id is out of range");
        const auto position = runtime->position(slot);
        if (count > runtime->capacity - std::min(position, runtime->capacity))
            throw std::runtime_error("mistral5 context is full: " + std::to_string(position) + " + " +
                                     std::to_string(count) + " tokens exceed " +
                                     std::to_string(runtime->capacity));
        runtime->broken[slot] = 1;
        if (runtime->device) {
            runtime->device->run(slot, tokens, static_cast<int>(count), logits, embedded);
        } else {
            constexpr auto chunk = static_cast<std::uint32_t>(
                flyweight::v2::mistral5::HostForward::kChunk);
            for (std::uint32_t at = 0; at < count; at += chunk) {
                const auto take = std::min(chunk, count - at);
                runtime->host->run(slot, tokens + at, static_cast<int>(take),
                                   at + take == count ? logits : nullptr, embedded, at);
            }
        }
        runtime->broken[slot] = 0;
        return 0;
    });
}

int flyweight_v2_mistral5_eval_pair(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                    const std::uint32_t* tokens, float* logits) {
    return guarded([&] {
        if (!runtime || !tokens || !logits) throw std::runtime_error("invalid mistral5 eval arguments");
        runtime->check_slot(slot);
        if (!runtime->device || !runtime->device->pairs())
            throw std::runtime_error("mistral5 cannot check a guess on this device");
        if (runtime->broken[slot])
            throw std::runtime_error("this mistral5 sequence failed mid-evaluation; reset it first");
        for (int t = 0; t < 2; ++t)
            if (tokens[t] >= runtime->weights.geometry.vocab)
                throw std::runtime_error("mistral5 token id is out of range");
        const auto position = runtime->position(slot);
        if (position > runtime->capacity || runtime->capacity - position < 2)
            throw std::runtime_error("mistral5 context is full");
        runtime->broken[slot] = 1;
        runtime->device->run_pair(slot, tokens, logits);
        runtime->broken[slot] = 0;
        return 0;
    });
}

int flyweight_v2_mistral5_drafts(const FlyweightV2Mistral5Runtime* runtime) {
    return runtime && runtime->device && runtime->device->drafts() ? 1 : 0;
}

int flyweight_v2_mistral5_guess(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                std::uint32_t token, std::uint32_t* next, float* probability) {
    return guarded([&] {
        if (!runtime || !next || !probability) throw std::runtime_error("invalid mistral5 guess arguments");
        runtime->check_slot(slot);
        if (!runtime->device) throw std::runtime_error("mistral5 has no draft block to guess with");
        if (runtime->broken[slot])
            throw std::runtime_error("this mistral5 sequence failed mid-evaluation; reset it first");
        if (token >= runtime->weights.geometry.vocab)
            throw std::runtime_error("mistral5 token id is out of range");
        runtime->device->guess(slot, token, *next, *probability);
        return 0;
    });
}

int flyweight_v2_mistral5_take_back(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot) {
    return guarded([&] {
        if (!runtime) throw std::runtime_error("invalid mistral5 runtime");
        runtime->check_slot(slot);
        if (!runtime->device) throw std::runtime_error("mistral5 has no guess to take back");
        runtime->device->take_back(slot);
        return 0;
    });
}

// A saved sequence: the position, then every array in block order, each behind
// its byte count. Only a runtime of the same model, backend and build reads
// one back, which is all a prompt cache living in this process needs.
int flyweight_v2_mistral5_state_size(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                     std::uint64_t* bytes) {
    return guarded([&] {
        if (!runtime || !bytes) throw std::runtime_error("invalid mistral5 state arguments");
        runtime->check_slot(slot);
        if (runtime->device) { *bytes = runtime->device->state_size(slot); return 0; }
        std::uint64_t total = 8;
        runtime->host->each_array(slot, [&](std::vector<float>& array) {
            total += 8 + array.size() * sizeof(float);
        });
        *bytes = total;
        return 0;
    });
}

int flyweight_v2_mistral5_state_save(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                     void* buffer, std::uint64_t bytes) {
    return guarded([&] {
        std::uint64_t needed = 0;
        if (!buffer || flyweight_v2_mistral5_state_size(runtime, slot, &needed) != 0 || bytes < needed)
            throw std::runtime_error("mistral5 state buffer is too small");
        if (runtime->broken[slot]) throw std::runtime_error("mistral5 sequence has no valid state to save");
        if (runtime->device) { runtime->device->save_state(slot, static_cast<std::uint8_t*>(buffer)); return 0; }
        auto* at = static_cast<std::uint8_t*>(buffer);
        const std::uint64_t position = runtime->host->position(slot);
        std::memcpy(at, &position, 8);
        at += 8;
        runtime->host->each_array(slot, [&](std::vector<float>& array) {
            const std::uint64_t size = array.size() * sizeof(float);
            std::memcpy(at, &size, 8);
            if (size) std::memcpy(at + 8, array.data(), size);
            at += 8 + size;
        });
        return 0;
    });
}

int flyweight_v2_mistral5_state_load(FlyweightV2Mistral5Runtime* runtime, std::uint32_t slot,
                                     const void* buffer, std::uint64_t bytes) {
    return guarded([&] {
        if (!runtime || !buffer || bytes < 8) throw std::runtime_error("invalid mistral5 state arguments");
        runtime->check_slot(slot);
        std::uint64_t position = 0;
        std::memcpy(&position, buffer, 8);
        if (position > runtime->capacity)
            throw std::runtime_error("mistral5 state is longer than this runtime's context");
        runtime->reset(slot);
        runtime->broken[slot] = 1;
        if (runtime->device) {
            runtime->device->load_state(slot, static_cast<const std::uint8_t*>(buffer), bytes);
        } else {
            const auto* at = static_cast<const std::uint8_t*>(buffer) + 8;
            const auto* end = static_cast<const std::uint8_t*>(buffer) + bytes;
            runtime->host->each_array(slot, [&](std::vector<float>& array) {
                std::uint64_t size = 0;
                if (end - at < 8) throw std::runtime_error("mistral5 state is truncated");
                std::memcpy(&size, at, 8);
                at += 8;
                if (size > static_cast<std::uint64_t>(end - at) || size % sizeof(float) ||
                    (!array.empty() && size != array.size() * sizeof(float)))
                    throw std::runtime_error("mistral5 state does not match this model");
                array.resize(size / sizeof(float));
                if (size) std::memcpy(array.data(), at, size);
                at += size;
            });
            runtime->host->set_position(slot, static_cast<std::uint32_t>(position));
        }
        runtime->broken[slot] = 0;
        return 0;
    });
}

int flyweight_v2_mistral5_stats(const FlyweightV2Mistral5Runtime* runtime,
                                FlyweightV2Mistral5Stats* out) {
    return guarded([&] {
        if (!runtime || !out) throw std::runtime_error("invalid mistral5 runtime");
        *out = {};
        out->vocabulary = runtime->weights.geometry.vocab;
        out->hidden = runtime->weights.geometry.hidden;
        out->chunk_tokens = flyweight::v2::mistral5::HostForward::kChunk;
        if (runtime->device) runtime->device->stats(*out);
        return 0;
    });
}

}  // extern "C"
