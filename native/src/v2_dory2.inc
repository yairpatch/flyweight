// Nemotron-Labs Dory 2.0 runtime: weights, the host forward and the C API.
// Included by v2_runtime.cpp after v2_mistral5.inc, whose kernels its device
// path (v2_dory2_gpu.inc) also uses. The math and what the model is are in
// flyweight_v2_dory2.hpp.

namespace flyweight::v2::dory2 {

using flyweight::v2::bailing::Matrix;
using flyweight::v2::bailing::matvec;
using flyweight::v2::bailing::matvec_threads;
using flyweight::v2::bailing::rms_norm;
using flyweight::v2::bailing::row_bytes;
using flyweight::v2::bailing::row_decode;
using flyweight::v2::bailing::short_conv_step;

struct Geometry {
    std::uint32_t hidden = 0, vocab = 0, feed_hidden = 0;
    std::uint32_t heads = 0, kv_heads = 0, head_dim = 0;
    std::uint32_t conv = 0, adapter_rank = 0;
    DeltaShape delta;
    float epsilon = 1e-5f;

    std::size_t kv_size() const { return static_cast<std::size_t>(kv_heads) * head_dim; }
    std::size_t query_size() const { return static_cast<std::size_t>(heads) * head_dim; }
    std::size_t conv_history() const { return conv - 1; }
    // The two groups of convolved channels: queries then keys, and the values.
    std::size_t qk_channels() const { return delta.query_size() + delta.key_size(); }
    std::size_t v_channels() const { return delta.value_size(); }
};

// A stored layer, `kind` being its character of the layer pattern.
struct LayerWeights {
    char kind = '-';
    std::vector<float> norm;
    Matrix q, k, v, out;                      // M and *
    Matrix gate, alpha, beta;                 // M
    std::vector<float> qk_taps, v_taps;       // [channel][tap], oldest first
    std::vector<float> rate, bias, out_norm;  // `rate` is negative
    Matrix up, down;                          // -
    Matrix adapter_down, adapter_up;
};

// A layer as one loop runs it: the stored layer, and what the loop's condition
// makes of its vectors. Input layers have no condition: their `scale` is the
// norm's weight and the rest is empty.
struct VirtualLayer {
    std::uint32_t stored = 0;
    std::vector<float> scale;         // norm weight * (1 + gamma)
    std::vector<float> shift, gate;   // beta, 1 + gate
    std::vector<float> adapter_gate;
};

// How a loop starts and ends. The first loop only uses `rate`.
struct Loop {
    std::vector<float> scale, shift, mix;   // entry norm * (1 + gamma), beta, input mix
    std::vector<float> rate;                // softplus(state_alpha) * exit gate
};

struct Weights {
    const FlyweightV2Model* model = nullptr;
    Geometry geometry;
    std::uint32_t loops = 0, max_loops = 0;
    std::uint32_t input_layers = 0, recurrent_layers = 0, output_layers = 0;
    Matrix embedding, output, state_update;
    std::vector<float> output_norm, state_update_bias;
    std::vector<LayerWeights> stored;
    std::vector<VirtualLayer> layers;
    std::vector<Loop> loop;
    std::unordered_map<std::string, const Tensor*> by_name;

    const LayerWeights& of(std::size_t layer) const { return stored[layers[layer].stored]; }

    const Tensor& require(const std::string& name) const {
        const auto it = by_name.find(name);
        if (it == by_name.end()) throw std::runtime_error("dory2 checkpoint is missing tensor " + name);
        return *it->second;
    }
    Matrix matrix(const std::string& name, std::size_t inputs, std::size_t outputs) const {
        const auto& tensor = require(name);
        if (tensor.shape.size() < 2 || tensor.shape[0] != inputs || tensor.shape[1] != outputs)
            throw std::runtime_error("dory2 tensor " + name + " has an unexpected shape");
        return Matrix{tensor_data(*model, tensor), tensor.type};
    }
    std::vector<float> vector(const std::string& name, std::size_t count) const {
        const auto& tensor = require(name);
        std::size_t total = 1;
        for (const auto dimension : tensor.shape) total *= dimension;
        if (total != count) throw std::runtime_error("dory2 tensor " + name + " has an unexpected size");
        std::vector<float> out(count);
        row_decode(tensor_data(*model, tensor), tensor.type, count, out.data());
        return out;
    }
    // `name`.weight * x + `name`.bias
    std::vector<float> affine(const std::string& name, const std::vector<float>& x,
                              std::size_t outputs) const {
        const auto weight = matrix(name + ".weight", x.size(), outputs);
        const auto bias = vector(name + ".bias", outputs);
        std::vector<float> out(outputs);
        matvec(weight, x.data(), x.size(), outputs, out.data());
        for (std::size_t i = 0; i < outputs; ++i) out[i] += bias[i];
        return out;
    }

    void load_layer(const std::string& prefix, LayerWeights& layer) const {
        const auto& g = geometry;
        const auto& d = g.delta;
        const std::size_t n = g.hidden;
        layer.norm = vector(prefix + "attn_norm.weight", n);
        if (layer.kind == '-') {
            layer.up = matrix(prefix + "ffn_up.weight", n, g.feed_hidden);
            layer.down = matrix(prefix + "ffn_down.weight", g.feed_hidden, n);
            return;
        }
        if (layer.kind == '*') {
            layer.q = matrix(prefix + "attn_q.weight", n, g.query_size());
            layer.k = matrix(prefix + "attn_k.weight", n, g.kv_size());
            layer.v = matrix(prefix + "attn_v.weight", n, g.kv_size());
            layer.out = matrix(prefix + "attn_output.weight", g.query_size(), n);
            return;
        }
        layer.q = matrix(prefix + "attn_q.weight", n, d.query_size());
        layer.k = matrix(prefix + "attn_k.weight", n, d.key_size());
        layer.v = matrix(prefix + "attn_v.weight", n, d.value_size());
        layer.gate = matrix(prefix + "attn_gate.weight", n, d.output_size());
        layer.alpha = matrix(prefix + "ssm_alpha.weight", n, d.value_heads);
        layer.beta = matrix(prefix + "ssm_beta.weight", n, d.beta_size());
        layer.out = matrix(prefix + "ssm_out.weight", d.output_size(), n);
        layer.rate = vector(prefix + "ssm_a", d.value_heads);
        layer.bias = vector(prefix + "ssm_dt.bias", d.value_heads);
        layer.out_norm = vector(prefix + "ssm_norm.weight", d.output_size());
        for (const auto rate : layer.rate)
            if (!(rate < 0.0f))
                throw std::runtime_error("dory2 tensor " + prefix + "ssm_a has a decay rate that is not negative");
        // The file has the channels as v | k | q.
        const auto taps = vector(prefix + "ssm_conv1d.weight", (g.v_channels() + g.qk_channels()) * g.conv);
        const auto keys = taps.begin() + static_cast<std::ptrdiff_t>(g.v_channels() * g.conv);
        const auto queries = keys + static_cast<std::ptrdiff_t>(d.key_size() * g.conv);
        layer.v_taps.assign(taps.begin(), keys);
        layer.qk_taps.assign(queries, taps.end());
        layer.qk_taps.insert(layer.qk_taps.end(), keys, queries);
    }

    void load(const FlyweightV2Model& source, std::uint32_t wanted_loops) {
        model = &source;
        by_name.reserve(source.tensors.size());
        for (const auto& tensor : source.tensors) by_name.emplace(tensor.name, &tensor);
        const auto& config = source.config;
        const auto& own = config.dory2;
        max_loops = own.max_loops;
        loops = wanted_loops ? wanted_loops : config.num_loops;
        if (loops > max_loops)
            throw std::runtime_error("this dory2 checkpoint runs 1 to " + std::to_string(max_loops) +
                                     " loops, not " + std::to_string(loops));
        input_layers = own.input_layers;
        recurrent_layers = own.recurrent_layers;
        output_layers = own.output_layers;
        auto& g = geometry;
        g.hidden = config.hidden_size;
        g.feed_hidden = config.dense_intermediate_size;
        g.heads = config.attention_heads;
        g.kv_heads = config.attention_kv_heads;
        g.head_dim = config.key_length;
        g.conv = config.conv_kernel;
        g.adapter_rank = own.adapter_rank;
        g.epsilon = config.rms_norm_epsilon;
        g.delta = {config.ssm_group_count, config.ssm_time_step_rank, config.ssm_state_size,
                   config.ssm_inner_size / config.ssm_time_step_rank, own.householder_count};
        const std::size_t n = g.hidden;

        const auto& table = require("token_embd.weight");
        if (table.shape.size() != 2 || table.shape[0] != n)
            throw std::runtime_error("dory2 token_embd.weight has an unexpected shape");
        g.vocab = static_cast<std::uint32_t>(table.shape[1]);
        embedding = Matrix{tensor_data(source, table), table.type};
        output = by_name.count("output.weight") ? matrix("output.weight", n, g.vocab) : embedding;
        output_norm = vector("output_norm.weight", n);
        state_update = matrix("state_update.weight", n, n);
        state_update_bias = vector("state_update.bias", n);

        stored.resize(own.layer_pattern.size());
        for (std::size_t p = 0; p < stored.size(); ++p) {
            const std::string prefix = "blk." + std::to_string(p) + ".";
            stored[p].kind = own.layer_pattern[p];
            load_layer(prefix, stored[p]);
            if (p < input_layers || !g.adapter_rank) continue;
            stored[p].adapter_down = matrix(prefix + "loop_adapter_down.weight", n, g.adapter_rank);
            stored[p].adapter_up = matrix(prefix + "loop_adapter_up.weight", g.adapter_rank, n);
        }

        // Everything the conditions decide.
        const auto state_alpha = vector("state_alpha.weight", n);
        const auto entry_norm = vector("loop_entry_norm.weight", n);
        std::vector<std::vector<float>> conditions(loops);
        loop.resize(loops);
        for (std::uint32_t k = 0; k < loops; ++k) {
            auto& c = conditions[k];
            c = affine("loop_cond_up", condition_features(k, loops, max_loops, own.condition_size),
                       own.condition_size);
            for (auto& x : c) x *= sigmoid(x);
            c = affine("loop_cond_down", c, own.condition_size);
            auto& out = loop[k];
            out.rate = affine("loop_exit_gate", c, n);
            for (std::size_t i = 0; i < n; ++i)
                out.rate[i] = (out.rate[i] + (k == 0 ? 1.0f : 0.0f)) * softplus(state_alpha[i]);
            if (k == 0) continue;
            out.scale = affine("loop_entry_gamma", c, n);
            for (std::size_t i = 0; i < n; ++i) out.scale[i] = (1.0f + out.scale[i]) * entry_norm[i];
            out.shift = affine("loop_entry_beta", c, n);
            if (own.input_mixing) out.mix = affine("loop_input_mix", c, n);
        }
        const auto place = [&](std::uint32_t p, const std::vector<float>* c) {
            VirtualLayer layer;
            layer.stored = p;
            layer.scale = stored[p].norm;
            if (c) {
                const std::string prefix = "blk." + std::to_string(p) + ".";
                const auto gamma = affine(prefix + "loop_gamma", *c, n);
                for (std::size_t i = 0; i < n; ++i) layer.scale[i] *= 1.0f + gamma[i];
                layer.shift = affine(prefix + "loop_beta", *c, n);
                layer.gate = affine(prefix + "loop_gate", *c, n);
                for (auto& x : layer.gate) x += 1.0f;
                if (g.adapter_rank)
                    layer.adapter_gate = affine(prefix + "loop_adapter_gate", *c, g.adapter_rank);
            }
            layers.push_back(std::move(layer));
        };
        for (std::uint32_t i = 0; i < input_layers; ++i) place(i, nullptr);
        for (std::uint32_t k = 0; k < loops; ++k)
            for (std::uint32_t i = 0; i < recurrent_layers; ++i) place(input_layers + i, &conditions[k]);
        for (std::uint32_t i = 0; i < output_layers; ++i)
            place(input_layers + recurrent_layers + i, &conditions.back());
    }
};

// --- The host forward --------------------------------------------------------

struct HostLayerState { std::vector<float> delta, qk_window, v_window, keys, values; };
struct HostSequence {
    std::uint32_t position = 0;
    std::vector<HostLayerState> layers;
};

class HostForward {
public:
    HostForward(const Weights& weights, std::uint32_t slots) : w_(weights), sequences_(slots) {
        for (std::uint32_t s = 0; s < slots; ++s) reset(s);
    }

    std::uint32_t position(std::uint32_t slot) const { return sequences_[slot].position; }
    void set_position(std::uint32_t slot, std::uint32_t position) { sequences_[slot].position = position; }

    void reset(std::uint32_t slot) {
        auto& sequence = sequences_[slot];
        const auto& g = w_.geometry;
        sequence.position = 0;
        sequence.layers.assign(w_.layers.size(), {});
        for (std::size_t n = 0; n < w_.layers.size(); ++n) {
            if (w_.of(n).kind != 'M') continue;
            auto& state = sequence.layers[n];
            state.delta.assign(g.delta.state_size(), 0.0f);
            state.qk_window.assign(g.qk_channels() * g.conv_history(), 0.0f);
            state.v_window.assign(g.v_channels() * g.conv_history(), 0.0f);
        }
    }

    // Every array a sequence carries, for saving and restoring one.
    template <typename F> void each_array(std::uint32_t slot, F&& visit) {
        for (auto& state : sequences_[slot].layers)
            for (auto* array : {&state.delta, &state.qk_window, &state.v_window, &state.keys, &state.values})
                visit(*array);
    }

    // One token. `logits` may be null.
    void run(std::uint32_t slot, std::uint32_t token, float* logits) {
        const auto& g = w_.geometry;
        const std::size_t n = g.hidden;
        auto& sequence = sequences_[slot];
        input_.resize(n);
        row_decode(static_cast<const std::uint8_t*>(w_.embedding.data) +
                       token * row_bytes(w_.embedding.type, n), w_.embedding.type, n, input_.data());
        std::size_t at = 0;
        const auto walk = [&](std::uint32_t count, std::vector<float>& current) {
            for (std::uint32_t i = 0; i < count; ++i, ++at) layer(at, sequence.layers[at], current.data());
        };
        walk(w_.input_layers, input_);
        state_ = input_;
        loop_input_.resize(n);
        update_.resize(n);
        for (std::uint32_t k = 0; k < w_.loops; ++k) {
            const auto& loop = w_.loop[k];
            for (std::size_t i = 0; i < n; ++i) loop_input_[i] = state_[i] + input_[i];
            current_ = loop_input_;
            if (k) {
                rms_norm(current_.data(), loop.scale.data(), n, g.epsilon, current_.data());
                for (std::size_t i = 0; i < n; ++i) current_[i] += loop.shift[i];
                if (!loop.mix.empty())
                    for (std::size_t i = 0; i < n; ++i) current_[i] += input_[i] * loop.mix[i];
            }
            walk(w_.recurrent_layers, current_);
            matvec(w_.state_update, loop_input_.data(), n, n, update_.data());
            for (std::size_t i = 0; i < n; ++i)
                state_[i] += sigmoid(update_[i] + w_.state_update_bias[i]) * loop.rate[i] *
                             (current_[i] - state_[i]);
        }
        walk(w_.output_layers, state_);
        ++sequence.position;
        if (!logits) return;
        rms_norm(state_.data(), w_.output_norm.data(), n, g.epsilon, state_.data());
        matvec(w_.output, state_.data(), n, g.vocab, logits);
    }

private:
    const Weights& w_;
    std::vector<HostSequence> sequences_;
    std::vector<float> input_, state_, loop_input_, current_, update_;
    std::vector<float> x_, low_, high_, out_, hidden_;
    std::vector<float> q_, k_, v_, gate_, alpha_, beta_, mixed_, qk_, qk_mixed_, v_mixed_;

    void layer(std::size_t at, HostLayerState& state, float* current) {
        const auto& g = w_.geometry;
        const auto& virt = w_.layers[at];
        const auto& l = w_.stored[virt.stored];
        const std::size_t n = g.hidden;
        x_.resize(n);
        out_.resize(n);
        rms_norm(current, virt.scale.data(), n, g.epsilon, x_.data());
        if (!virt.shift.empty())
            for (std::size_t i = 0; i < n; ++i) x_[i] += virt.shift[i];
        if (!virt.adapter_gate.empty()) {
            low_.resize(g.adapter_rank);
            high_.resize(n);
            matvec(l.adapter_down, x_.data(), n, g.adapter_rank, low_.data());
            for (std::size_t i = 0; i < low_.size(); ++i) low_[i] *= virt.adapter_gate[i];
            matvec(l.adapter_up, low_.data(), g.adapter_rank, n, high_.data());
            for (std::size_t i = 0; i < n; ++i) x_[i] += high_[i];
        }
        if (l.kind == 'M') delta(l, state);
        else if (l.kind == '*') attention(l, state);
        else feed_forward(l);
        if (virt.gate.empty()) for (std::size_t i = 0; i < n; ++i) current[i] += out_[i];
        else for (std::size_t i = 0; i < n; ++i) current[i] += out_[i] * virt.gate[i];
    }

    void feed_forward(const LayerWeights& l) {
        const auto& g = w_.geometry;
        hidden_.resize(g.feed_hidden);
        matvec(l.up, x_.data(), g.hidden, g.feed_hidden, hidden_.data());
        for (auto& value : hidden_) value = value > 0.0f ? value * value : 0.0f;
        matvec(l.down, hidden_.data(), g.feed_hidden, g.hidden, out_.data());
    }

    void delta(const LayerWeights& l, HostLayerState& state) {
        const auto& g = w_.geometry;
        const auto& d = g.delta;
        const std::size_t n = g.hidden;
        qk_.resize(g.qk_channels());
        v_.resize(g.v_channels());
        gate_.resize(d.output_size());
        alpha_.resize(d.value_heads);
        beta_.resize(d.beta_size());
        mixed_.resize(d.output_size());
        qk_mixed_.resize(qk_.size());
        v_mixed_.resize(v_.size());
        matvec(l.q, x_.data(), n, d.query_size(), qk_.data());
        matvec(l.k, x_.data(), n, d.key_size(), qk_.data() + d.query_size());
        matvec(l.v, x_.data(), n, d.value_size(), v_.data());
        matvec(l.gate, x_.data(), n, gate_.size(), gate_.data());
        matvec(l.alpha, x_.data(), n, alpha_.size(), alpha_.data());
        matvec(l.beta, x_.data(), n, beta_.size(), beta_.data());
        short_conv_step(qk_.data(), l.qk_taps.data(), qk_.size(), g.conv, state.qk_window.data(),
                        qk_mixed_.data());
        short_conv_step(v_.data(), l.v_taps.data(), v_.size(), g.conv, state.v_window.data(),
                        v_mixed_.data());
        const int heads = static_cast<int>(d.value_heads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads()) if (d.state_size() >= 65536)
#endif
        for (int h = 0; h < heads; ++h) {
            const std::size_t key_at = h / d.values_per_key() * static_cast<std::size_t>(d.key_dim);
            const float decay = std::exp(l.rate[h] * softplus(alpha_[h] + l.bias[h]));
            delta_head_step(d, qk_mixed_.data() + key_at, qk_mixed_.data() + d.query_size() + key_at,
                            v_mixed_.data() + static_cast<std::size_t>(h) * d.value_dim, beta_.data() + h, decay,
                            state.delta.data() + static_cast<std::size_t>(h) * d.key_dim * d.value_dim,
                            mixed_.data() + static_cast<std::size_t>(h) * d.value_dim);
        }
        delta_finish(d, gate_.data(), l.out_norm.data(), g.epsilon, mixed_.data());
        matvec(l.out, mixed_.data(), d.output_size(), n, out_.data());
    }

    void attention(const LayerWeights& l, HostLayerState& state) {
        const auto& g = w_.geometry;
        const std::size_t n = g.hidden, kv = g.kv_size(), D = g.head_dim;
        q_.resize(g.query_size());
        k_.resize(kv);
        v_.resize(kv);
        matvec(l.q, x_.data(), n, q_.size(), q_.data());
        matvec(l.k, x_.data(), n, kv, k_.data());
        matvec(l.v, x_.data(), n, kv, v_.data());
        state.keys.insert(state.keys.end(), k_.begin(), k_.end());
        state.values.insert(state.values.end(), v_.begin(), v_.end());
        const std::size_t length = state.keys.size() / kv;
        mixed_.assign(g.query_size(), 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int heads = static_cast<int>(g.heads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(matvec_threads()) if (length * kv >= 65536)
#endif
        for (int h = 0; h < heads; ++h) {
            const std::size_t offset = h / (g.heads / g.kv_heads) * D;
            const float* query = q_.data() + h * D;
            std::vector<float> share(length);
            float largest = -std::numeric_limits<float>::infinity();
            for (std::size_t s = 0; s < length; ++s) {
                const float* past = state.keys.data() + s * kv + offset;
                float dot = 0.0f;
                for (std::size_t i = 0; i < D; ++i) dot += query[i] * past[i];
                share[s] = dot * scale;
                largest = std::max(largest, share[s]);
            }
            float total = 0.0f;
            for (auto& value : share) total += value = std::exp(value - largest);
            float* head = mixed_.data() + h * D;
            for (std::size_t s = 0; s < length; ++s) {
                const float* past = state.values.data() + s * kv + offset;
                const float weight = share[s] / total;
                for (std::size_t i = 0; i < D; ++i) head[i] += weight * past[i];
            }
        }
        matvec(l.out, mixed_.data(), g.query_size(), n, out_.data());
    }
};

}  // namespace flyweight::v2::dory2

#include "v2_dory2_gpu.inc"

struct FlyweightV2Dory2Runtime {
    flyweight::v2::dory2::Weights weights;
    std::unique_ptr<flyweight::v2::dory2::HostForward> host;
    std::unique_ptr<flyweight::v2::dory2::DeviceForward> device;
    std::uint32_t capacity = 0, slots = 1;
    // Set when an evaluation threw partway: the sequence's recurrent state is
    // then neither the old one nor the new, and only a reset or a restore
    // makes it usable again.
    std::vector<std::uint8_t> broken;

    void check_slot(std::uint32_t slot) const {
        if (slot >= slots) throw std::runtime_error("dory2 sequence slot is out of range");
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

int flyweight_v2_dory2_create(const FlyweightV2Model* model, const FlyweightV2Dory2Options* options,
                              FlyweightV2Dory2Runtime** out) {
    return guarded([&] {
        if (!model || !options || !out) throw std::runtime_error("invalid dory2 runtime arguments");
        *out = nullptr;
        if (model->architecture != "dory2")
            throw std::runtime_error("the dory2 runtime cannot run a " + model->architecture + " model");
        auto runtime = std::make_unique<FlyweightV2Dory2Runtime>();
        runtime->capacity = options->context_limit ? options->context_limit : 4096;
        runtime->slots = std::max(1u, options->slots);
        runtime->broken.assign(runtime->slots, 0);
        runtime->weights.load(*model, options->loops);
        if (options->device_mode != FLYWEIGHT_V2_DORY2_HOST) {
            std::string reason;
            runtime->device = flyweight::v2::dory2::DeviceForward::create(
                runtime->weights, *options, runtime->capacity, runtime->slots, reason);
            if (!runtime->device && options->device_mode == FLYWEIGHT_V2_DORY2_DEVICE)
                throw std::runtime_error("dory2 cannot run on the GPU: " + reason);
            if (!runtime->device && !reason.empty())
                std::fprintf(stderr, "[flyweight] dory2: running on the CPU (%s)\n", reason.c_str());
        }
        if (!runtime->device)
            runtime->host = std::make_unique<flyweight::v2::dory2::HostForward>(runtime->weights, runtime->slots);
        *out = runtime.release();
        return 0;
    });
}

void flyweight_v2_dory2_destroy(FlyweightV2Dory2Runtime* runtime) { delete runtime; }

int flyweight_v2_dory2_reset(FlyweightV2Dory2Runtime* runtime, std::uint32_t slot) {
    return guarded([&] {
        if (!runtime) throw std::runtime_error("invalid dory2 runtime");
        runtime->check_slot(slot);
        runtime->reset(slot);
        return 0;
    });
}

int flyweight_v2_dory2_position(const FlyweightV2Dory2Runtime* runtime, std::uint32_t slot,
                                std::uint32_t* out) {
    return guarded([&] {
        if (!runtime || !out) throw std::runtime_error("invalid dory2 runtime");
        runtime->check_slot(slot);
        *out = runtime->position(slot);
        return 0;
    });
}

int flyweight_v2_dory2_eval(FlyweightV2Dory2Runtime* runtime, std::uint32_t slot,
                            const std::uint32_t* tokens, std::uint32_t count, float* logits) {
    return guarded([&] {
        if (!runtime || !tokens || !count) throw std::runtime_error("invalid dory2 eval arguments");
        runtime->check_slot(slot);
        if (runtime->broken[slot])
            throw std::runtime_error("this dory2 sequence failed mid-evaluation; reset it first");
        const auto vocabulary = runtime->weights.geometry.vocab;
        for (std::uint32_t t = 0; t < count; ++t)
            if (tokens[t] >= vocabulary) throw std::runtime_error("dory2 token id is out of range");
        const auto position = runtime->position(slot);
        if (count > runtime->capacity - std::min(position, runtime->capacity))
            throw std::runtime_error("dory2 context is full: " + std::to_string(position) + " + " +
                                     std::to_string(count) + " tokens exceed " +
                                     std::to_string(runtime->capacity));
        runtime->broken[slot] = 1;
        if (runtime->device) runtime->device->run(slot, tokens, static_cast<int>(count), logits);
        else for (std::uint32_t t = 0; t < count; ++t)
            runtime->host->run(slot, tokens[t], t + 1 == count ? logits : nullptr);
        runtime->broken[slot] = 0;
        return 0;
    });
}

// A saved sequence: the position, then every array in layer order; the host's
// each behind its byte count.
int flyweight_v2_dory2_state_size(FlyweightV2Dory2Runtime* runtime, std::uint32_t slot,
                                  std::uint64_t* bytes) {
    return guarded([&] {
        if (!runtime || !bytes) throw std::runtime_error("invalid dory2 state arguments");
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

int flyweight_v2_dory2_state_save(FlyweightV2Dory2Runtime* runtime, std::uint32_t slot,
                                  void* buffer, std::uint64_t bytes) {
    return guarded([&] {
        std::uint64_t needed = 0;
        if (!buffer || flyweight_v2_dory2_state_size(runtime, slot, &needed) != 0 || bytes < needed)
            throw std::runtime_error("dory2 state buffer is too small");
        if (runtime->broken[slot]) throw std::runtime_error("dory2 sequence has no valid state to save");
        auto* at = static_cast<std::uint8_t*>(buffer);
        if (runtime->device) { runtime->device->save_state(slot, at); return 0; }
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

int flyweight_v2_dory2_state_load(FlyweightV2Dory2Runtime* runtime, std::uint32_t slot,
                                  const void* buffer, std::uint64_t bytes) {
    return guarded([&] {
        if (!runtime || !buffer || bytes < 8) throw std::runtime_error("invalid dory2 state arguments");
        runtime->check_slot(slot);
        std::uint64_t position = 0;
        std::memcpy(&position, buffer, 8);
        if (position > runtime->capacity)
            throw std::runtime_error("dory2 state is longer than this runtime's context");
        runtime->reset(slot);
        runtime->broken[slot] = 1;
        if (runtime->device) {
            runtime->device->load_state(slot, static_cast<const std::uint8_t*>(buffer), bytes);
        } else {
            const auto* at = static_cast<const std::uint8_t*>(buffer) + 8;
            const auto* end = static_cast<const std::uint8_t*>(buffer) + bytes;
            const auto cached = position * runtime->weights.geometry.kv_size();
            std::size_t index = 0;
            runtime->host->each_array(slot, [&](std::vector<float>& array) {
                const auto& layer = runtime->weights.of(index / 5);
                const bool cache = index++ % 5 >= 3;
                const std::uint64_t expected =
                    (cache ? (layer.kind == '*' ? cached : 0) : array.size()) * sizeof(float);
                std::uint64_t size = 0;
                if (end - at < 8) throw std::runtime_error("dory2 state is truncated");
                std::memcpy(&size, at, 8);
                at += 8;
                if (size != expected || size > static_cast<std::uint64_t>(end - at))
                    throw std::runtime_error("dory2 state does not match this model");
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

int flyweight_v2_dory2_stats(const FlyweightV2Dory2Runtime* runtime, FlyweightV2Dory2Stats* out) {
    return guarded([&] {
        if (!runtime || !out) throw std::runtime_error("invalid dory2 runtime");
        *out = {};
        const auto& weights = runtime->weights;
        out->vocabulary = weights.geometry.vocab;
        out->hidden = weights.geometry.hidden;
        out->loops = weights.loops;
        out->max_loops = weights.max_loops;
        out->chunk_tokens = 64;
        if (runtime->device) runtime->device->stats(*out);
        return 0;
    });
}

}  // extern "C"
