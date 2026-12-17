#pragma once

// Mistral 5 ("NemoChonk"): the host math and the layer layout.
//
// What sets the family apart from every other runtime here:
//
//   * The residual stream is several lanes wide. A sublayer reads a learned
//     mix of the lanes and writes its output back into each of them, after
//     each lane forgets a little (`lane_read`, `lane_write`).
//   * The routed experts read the residual as it was BEFORE the block's mixer;
//     the shared expert reads it after. The two are added and written once.
//   * Most mixers are gated delta products: a linear-attention state per head
//     that each token decays once and then corrects with several successive
//     delta-rule updates (`delta_step`).
//   * The remaining mixers are multi-query attention with no position encoding
//     at all, restricted to the positions a small learned indexer scores best.
//
// Transcribed from the modelling code Mistral published with the checkpoint
// (its vLLM fork, models/mistral/mistral_large5/nvidia) and checked against an
// independent float64 forward in tests/test_v2_mistral5.py.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace flyweight::v2::mistral5 {

enum class Mixer : std::uint8_t { none, delta, attention };
enum class Feed : std::uint8_t { none, dense, experts };

// One `blk.N` of the GGUF: a mixer and the experts that follow it share a
// block, because the experts' shortcut reads what the mixer was given. A dense
// feed-forward stands alone. `*_sublayer` is the index the official
// checkpoint's `layers.N` uses, which counts every character of the pattern.
struct Block {
    Mixer mixer = Mixer::none;
    Feed feed = Feed::none;
    std::uint32_t mixer_sublayer = 0;
    std::uint32_t feed_sublayer = 0;
};

inline std::vector<Block> parse_pattern(const std::string& pattern) {
    std::vector<Block> blocks;
    for (std::size_t at = 0; at < pattern.size(); ++at) {
        const auto sublayer = static_cast<std::uint32_t>(at);
        switch (pattern[at]) {
            case 'M':
            case '*':
                blocks.push_back({pattern[at] == 'M' ? Mixer::delta : Mixer::attention,
                                  Feed::none, sublayer, 0});
                break;
            case 'E':
                if (blocks.empty() || blocks.back().mixer == Mixer::none ||
                    blocks.back().feed != Feed::none)
                    throw std::runtime_error(
                        "mistral5 layer pattern has experts without a mixer ahead of them");
                blocks.back().feed = Feed::experts;
                blocks.back().feed_sublayer = sublayer;
                break;
            case '-':
                blocks.push_back({Mixer::none, Feed::dense, 0, sublayer});
                break;
            default:
                throw std::runtime_error(
                    std::string("mistral5 layer pattern has an unknown sublayer '") +
                    pattern[at] + "'");
        }
    }
    return blocks;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Squared ReLU behind a soft ceiling: the input passes through
// `clamp * tanh(x / clamp)` first, so no activation exceeds clamp^2.
inline float relu2_clamped(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    const float y = clamp > 0.0f ? clamp * std::tanh(x / clamp) : x;
    return y * y;
}

// out = sum_k sigmoid(read[k]) * lane_k, with the sigmoids already taken.
// `lanes` holds `count` lanes of `width` floats, one after the other.
inline void lane_read(const float* lanes, const float* gains, std::size_t count,
                      std::size_t width, float* out) {
    for (std::size_t i = 0; i < width; ++i) out[i] = gains[0] * lanes[i];
    for (std::size_t k = 1; k < count; ++k) {
        const float* lane = lanes + k * width;
        for (std::size_t i = 0; i < width; ++i) out[i] += gains[k] * lane[i];
    }
}

inline void lane_write(float* lanes, const float* keep, const float* add,
                       std::size_t count, std::size_t width, const float* update) {
    for (std::size_t k = 0; k < count; ++k) {
        float* lane = lanes + k * width;
        for (std::size_t i = 0; i < width; ++i)
            lane[i] = keep[k] * lane[i] + add[k] * update[i];
    }
}

// The learned logits of one connection, folded into the factors the two
// functions above take.
struct LaneGains {
    std::vector<float> read, keep, add;

    static std::vector<float> read_gains(const float* logits, std::size_t count) {
        std::vector<float> out(count);
        for (std::size_t k = 0; k < count; ++k) out[k] = sigmoid(logits[k]);
        return out;
    }
    void set_write(const float* write, const float* retain, std::size_t count,
                   float max_forget) {
        keep.resize(count);
        add.resize(count);
        for (std::size_t k = 0; k < count; ++k) {
            keep[k] = 1.0f - max_forget * sigmoid(-retain[k]);
            add[k] = 2.0f * sigmoid(write[k]);
        }
    }
};

inline void layer_norm(const float* x, const float* weight, const float* bias,
                       std::size_t size, float epsilon, float* out) {
    double mean = 0.0;
    for (std::size_t i = 0; i < size; ++i) mean += x[i];
    mean /= static_cast<double>(size);
    double square = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        const double centered = x[i] - mean;
        square += centered * centered;
    }
    const auto inverse = static_cast<float>(
        1.0 / std::sqrt(square / static_cast<double>(size) + epsilon));
    for (std::size_t i = 0; i < size; ++i)
        out[i] = (x[i] - static_cast<float>(mean)) * inverse * weight[i] + bias[i];
}

struct DeltaShape {
    std::uint32_t heads = 0, key_dim = 0, value_dim = 0, updates = 0;
    // The keys, values and betas hold one entry per head and update. Mistral
    // stores all of a head's updates together, llama.cpp's converter all of an
    // update's heads.
    bool update_major = false;
    std::size_t first_entry(std::size_t head) const { return update_major ? head : head * updates; }
    std::size_t entry_step() const { return update_major ? heads : 1; }
    std::size_t query_size() const { return static_cast<std::size_t>(heads) * key_dim; }
    std::size_t key_size() const { return query_size() * updates; }
    std::size_t output_size() const { return static_cast<std::size_t>(heads) * value_dim; }
    std::size_t value_size() const { return output_size() * updates; }
    std::size_t state_size() const { return query_size() * value_dim; }
};

// What one token multiplies head `h`'s state by before it corrects it.
inline float delta_decay(float raw, float a_log, float dt_bias, float lower_bound) {
    const float x = raw + dt_bias;
    const float softplus = x > 20.0f ? x : std::log1p(std::exp(x));
    float exponent = -std::exp(a_log) * softplus;
    if (lower_bound < 0.0f) exponent = std::max(exponent, lower_bound);
    return std::exp(exponent);
}

// One head of one token. `state` is [key_dim][value_dim] and `query` [key_dim].
// `keys`, `values` and `beta_logits` point at the head's first entry, the next
// update's being `entry_step` entries on. The query and the keys arrive raw and
// are normalized here.
//
// The updates are applied one after another, each against the state the last
// one left: that is what makes them a product of reflections rather than one
// rank-`updates` correction.
inline void delta_head_step(const DeltaShape& shape, const float* query,
                            const float* keys, const float* values,
                            const float* beta_logits, float decay,
                            float* state, float* output) {
    constexpr float kEpsilon = 1e-6f;
    const std::size_t K = shape.key_dim, V = shape.value_dim, step = shape.entry_step();
    std::vector<float> unit(K), gap(V);
    for (std::size_t i = 0; i < K * V; ++i) state[i] *= decay;
    for (std::uint32_t u = 0; u < shape.updates; ++u) {
        const float* key = keys + u * step * K;
        const float* value = values + u * step * V;
        float square = 0.0f;
        for (std::size_t i = 0; i < K; ++i) square += key[i] * key[i];
        const float inverse = 1.0f / std::sqrt(square + kEpsilon);
        for (std::size_t i = 0; i < K; ++i) unit[i] = key[i] * inverse;
        std::fill(gap.begin(), gap.end(), 0.0f);
        for (std::size_t i = 0; i < K; ++i)
            for (std::size_t c = 0; c < V; ++c) gap[c] += unit[i] * state[i * V + c];
        const float beta = sigmoid(beta_logits[u * step]);
        for (std::size_t c = 0; c < V; ++c) gap[c] = beta * (value[c] - gap[c]);
        for (std::size_t i = 0; i < K; ++i)
            for (std::size_t c = 0; c < V; ++c) state[i * V + c] += unit[i] * gap[c];
    }
    float square = 0.0f;
    for (std::size_t i = 0; i < K; ++i) square += query[i] * query[i];
    const float inverse = 1.0f / (std::sqrt(square + kEpsilon) *
                                  std::sqrt(static_cast<float>(K)));
    std::fill(output, output + V, 0.0f);
    for (std::size_t i = 0; i < K; ++i) {
        const float q = query[i] * inverse;
        for (std::size_t c = 0; c < V; ++c) output[c] += q * state[i * V + c];
    }
}

// The gate and the per-head RMS norm between the recurrence and its output
// projection. `output` is [heads][value_dim], rewritten in place.
inline void delta_finish(const DeltaShape& shape, const float* gate,
                         const float* gain, float epsilon, float* output) {
    const std::size_t V = shape.value_dim;
    for (std::uint32_t h = 0; h < shape.heads; ++h) {
        float* head = output + h * V;
        double square = 0.0;
        for (std::size_t c = 0; c < V; ++c) {
            const float g = gate[h * V + c];
            head[c] *= g / (1.0f + std::exp(-g));
            square += static_cast<double>(head[c]) * head[c];
        }
        const float inverse = 1.0f / std::sqrt(
            static_cast<float>(square / static_cast<double>(V)) + epsilon);
        for (std::size_t c = 0; c < V; ++c) head[c] *= inverse * gain[h * V + c];
    }
}

// The experts one token goes to. Selection adds the load-balancing bias to the
// sigmoid score; the weights never see it. Ties go to the lower id.
inline void route(const float* logits, const float* bias, std::uint32_t experts,
                  std::uint32_t used, float scale, std::int32_t* ids, float* weights) {
    std::vector<float> rank(experts);
    std::vector<std::int32_t> order(experts);
    for (std::uint32_t e = 0; e < experts; ++e) {
        rank[e] = sigmoid(logits[e]) + (bias ? bias[e] : 0.0f);
        order[e] = static_cast<std::int32_t>(e);
    }
    std::partial_sort(order.begin(), order.begin() + used, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          return rank[a] != rank[b] ? rank[a] > rank[b] : a < b;
                      });
    float total = 0.0f;
    for (std::uint32_t k = 0; k < used; ++k) {
        ids[k] = order[k];
        weights[k] = sigmoid(logits[ids[k]]);
        total += weights[k];
    }
    for (std::uint32_t k = 0; k < used; ++k) weights[k] *= scale / total;
}

// The positions one query may attend to: every one while they fit `top_k`,
// otherwise the `top_k` best-scored, ties to the older position. Ascending.
inline void select_positions(const std::vector<float>& scores, std::uint32_t top_k,
                             std::vector<std::uint32_t>& selected) {
    const auto count = static_cast<std::uint32_t>(scores.size());
    selected.resize(count);
    for (std::uint32_t i = 0; i < count; ++i) selected[i] = i;
    if (!top_k || count <= top_k) return;
    std::nth_element(selected.begin(), selected.begin() + (top_k - 1), selected.end(),
                     [&](std::uint32_t a, std::uint32_t b) {
                         return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                     });
    selected.resize(top_k);
    std::sort(selected.begin(), selected.end());
}

}  // namespace flyweight::v2::mistral5
