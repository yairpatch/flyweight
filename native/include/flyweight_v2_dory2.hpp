#pragma once

// Nemotron-Labs Dory 2.0: the host math and the layer layout.
//
// The model stores three groups of layers: input, recurrent and output. One
// token goes through the input layers once, through the recurrent ones `loops`
// times and through the output ones once. Every pass over the recurrent layers
// uses the same weights but has recurrent states and attention caches of its
// own, so a run is a list of "virtual" layers, each a stored layer and a loop.
//
// What a loop knows about itself is a small condition vector computed from its
// number and the loop count (`Conditioner`). It scales and shifts each layer's
// normed input, scales its output, and gates a low-rank adapter. None of that
// depends on the tokens, so a runtime computes it once, at load.
//
// The layers are gated delta products (as Mistral 5's, except that several
// value heads share each key head), attention without a position encoding, and
// squared-ReLU feed-forwards.
//
// Checked against an independent float64 forward in tests/test_v2_dory2.py.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "flyweight_v2_config.hpp"

namespace flyweight::v2::dory2 {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

constexpr std::uint32_t kMaxValueDim = 256;   // of a value head

struct DeltaShape {
    std::uint32_t key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0, updates = 0;
    std::uint32_t values_per_key() const { return value_heads / key_heads; }
    std::size_t query_size() const { return static_cast<std::size_t>(key_heads) * key_dim; }
    std::size_t key_size() const { return query_size() * updates; }
    std::size_t output_size() const { return static_cast<std::size_t>(value_heads) * value_dim; }
    std::size_t value_size() const { return output_size() * updates; }
    std::size_t beta_size() const { return static_cast<std::size_t>(value_heads) * updates; }
    std::size_t state_size() const { return output_size() * key_dim; }
};

// Refuse what the metadata cannot mean before anything is sized by it.
inline void validate(const ModelConfig& config) {
    const auto& own = config.dory2;
    const auto require = [](bool present, const char* what) {
        if (!present) throw std::runtime_error(std::string("dory2 checkpoint has invalid ") + what);
    };
    const std::uint64_t stored = std::uint64_t{own.input_layers} + own.recurrent_layers + own.output_layers;
    require(config.hidden_size > 0, "embedding_length");
    require(own.recurrent_layers > 0 && stored == config.layer_count &&
            own.layer_pattern.size() == stored &&
            own.layer_pattern.find_first_not_of("M*-") == std::string::npos, "layer counts or layer_pattern");
    require(own.max_loops > 0 && own.max_loops <= 64 && config.num_loops > 0 &&
            config.num_loops <= own.max_loops, "num_loops");
    require(own.condition_size > 0 && own.condition_size % 2 == 0, "loop_conditioning.hidden_size");
    require(own.kv_cache_mode == "per_loop" || own.kv_cache_mode == "last_loop", "recurrent_kv_cache_mode");
    if (own.kv_cache_mode == "last_loop")
        throw std::runtime_error("this dory2 checkpoint shares its attention cache between loops "
                                 "(recurrent_kv_cache_mode last_loop); only per_loop is supported");
    require(config.attention_heads && config.attention_kv_heads && config.key_length &&
            config.key_length == config.value_length &&
            config.attention_heads % config.attention_kv_heads == 0, "attention geometry");
    require(config.dense_intermediate_size > 0, "feed_forward_length");
    require(config.ssm_group_count && config.ssm_time_step_rank && config.ssm_state_size &&
            config.ssm_inner_size && own.householder_count && own.householder_count <= 16 &&
            config.ssm_time_step_rank % config.ssm_group_count == 0 &&
            config.ssm_inner_size % config.ssm_time_step_rank == 0 &&
            config.ssm_inner_size / config.ssm_time_step_rank <= kMaxValueDim && config.conv_kernel > 1 &&
            config.conv_kernel <= 64, "ssm.* geometry");
}

// What the condition vector is made of: the loop's progress (loop + 1) / loops
// and the budget loops / max_loops, each as `size` cosines and sines.
inline std::vector<float> condition_features(std::uint32_t loop, std::uint32_t loops,
                                             std::uint32_t max_loops, std::uint32_t size) {
    const std::uint32_t half = size / 2;
    std::vector<float> out(2 * static_cast<std::size_t>(size));
    const float values[2] = {static_cast<float>(loop + 1) / static_cast<float>(loops),
                             static_cast<float>(loops) / static_cast<float>(max_loops)};
    for (int v = 0; v < 2; ++v)
        for (std::uint32_t i = 0; i < half; ++i) {
            const float angle = 100.0f * values[v] *
                std::exp(-std::log(100.0f) * static_cast<float>(i) / static_cast<float>(half));
            out[v * size + i] = std::cos(angle);
            out[v * size + half + i] = std::sin(angle);
        }
    return out;
}

// One value head of one token. `state` is [key_dim][value_dim]; `query` and
// `keys` belong to the key head this value head reads, the next update's keys
// being `key_step` floats on and its values `value_step`. The query and the
// keys arrive raw and are normalized here. The updates apply one after another,
// each against the state the last one left.
inline void delta_head_step(const DeltaShape& shape, const float* query, const float* keys,
                            const float* values, const float* beta_logits, float decay,
                            float* state, float* output) {
    constexpr float kEpsilon = 1e-6f;
    const std::size_t K = shape.key_dim, V = shape.value_dim;
    float gap[kMaxValueDim];
    for (std::size_t i = 0; i < K * V; ++i) state[i] *= decay;
    for (std::uint32_t u = 0; u < shape.updates; ++u) {
        const float* key = keys + u * shape.query_size();
        const float* value = values + u * shape.output_size();
        float square = 0.0f;
        for (std::size_t i = 0; i < K; ++i) square += key[i] * key[i];
        const float inverse = 1.0f / std::sqrt(square + kEpsilon);
        for (std::size_t c = 0; c < V; ++c) gap[c] = 0.0f;
        for (std::size_t i = 0; i < K; ++i) {
            const float k = key[i] * inverse;
            for (std::size_t c = 0; c < V; ++c) gap[c] += k * state[i * V + c];
        }
        const float beta = sigmoid(beta_logits[u * shape.value_heads]);
        for (std::size_t c = 0; c < V; ++c) gap[c] = beta * (value[c] - gap[c]);
        for (std::size_t i = 0; i < K; ++i) {
            const float k = key[i] * inverse;
            for (std::size_t c = 0; c < V; ++c) state[i * V + c] += k * gap[c];
        }
    }
    float square = 0.0f;
    for (std::size_t i = 0; i < K; ++i) square += query[i] * query[i];
    const float inverse = 1.0f / (std::sqrt(square + kEpsilon) * std::sqrt(static_cast<float>(K)));
    for (std::size_t c = 0; c < V; ++c) output[c] = 0.0f;
    for (std::size_t i = 0; i < K; ++i) {
        const float q = query[i] * inverse;
        for (std::size_t c = 0; c < V; ++c) output[c] += q * state[i * V + c];
    }
}

// The SiLU gate, and an RMS norm over all the value heads of each key head.
inline void delta_finish(const DeltaShape& shape, const float* gate, const float* gain,
                         float epsilon, float* output) {
    const std::size_t group = static_cast<std::size_t>(shape.values_per_key()) * shape.value_dim;
    for (std::uint32_t g = 0; g < shape.key_heads; ++g) {
        float* values = output + g * group;
        double square = 0.0;
        for (std::size_t i = 0; i < group; ++i) {
            const float z = gate[g * group + i];
            values[i] *= z * sigmoid(z);
            square += static_cast<double>(values[i]) * values[i];
        }
        const float inverse = 1.0f / std::sqrt(
            static_cast<float>(square / static_cast<double>(group)) + epsilon);
        for (std::size_t i = 0; i < group; ++i) values[i] *= inverse * gain[g * group + i];
    }
}

}  // namespace flyweight::v2::dory2
