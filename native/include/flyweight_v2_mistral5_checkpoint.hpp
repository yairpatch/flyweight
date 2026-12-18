#pragma once

// The directory Mistral publishes a Mistral 5 ("NemoChonk") checkpoint as:
// params.json, tekken.json and consolidated-*.safetensors, with no config.json
// and Megatron's tensor names. This turns the first two into the runtime's
// config and tokenizer, and the names into the ones the GGUF conversions use.
//
// Nothing is converted on disk or copied: dense weights are BF16 and routed
// experts already MXFP4, and the runtime reads both in place.

#include "flyweight_v2_byte_alphabet.hpp"
#include "flyweight_v2_config.hpp"
#include "flyweight_v2_json.hpp"
#include "flyweight_v2_mistral5.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyweight::v2::mistral5 {

// params.json -> config. A field whose value the runtime does not implement is
// refused by name: the alternative is a model that loads and talks nonsense.
inline ModelConfig config_from_params(const json::Value& params) {
    const auto fail = [](const std::string& what) {
        throw std::runtime_error("params.json: " + what);
    };
    const auto number = [&](const json::Value& object, const char* name) {
        const auto value = object[name].as_uint();
        if (!value || value > 0xffffffffu) fail(std::string("missing or invalid \"") + name + "\"");
        return static_cast<std::uint32_t>(value);
    };
    const auto expect = [&](bool holds, const char* what) {
        if (!holds) fail(std::string(what) + " is not supported");
    };
    const auto& attention = params["dsa"];
    const auto& experts = params["moe"];
    const auto& delta = params["gdp"];
    const auto& wide = params["residual"]["wide_residual"];

    ModelConfig config;
    auto& own = config.mistral5;
    config.architecture = "mistral5";
    own.layer_pattern = params["hybrid_layer_pattern"].as_string();
    if (own.layer_pattern.empty()) fail("missing \"hybrid_layer_pattern\"");
    if (number(params, "n_layers") != own.layer_pattern.size())
        fail("\"n_layers\" does not match the length of \"hybrid_layer_pattern\"");
    config.hidden_size = number(params, "dim");
    config.dense_intermediate_size = number(params, "hidden_dim");
    config.vocabulary_size = number(params, "vocab_size");
    config.context_length = number(params, "max_position_embeddings");
    config.attention_heads = number(params, "n_heads");
    config.attention_kv_heads = number(params, "n_kv_heads");
    config.key_length = config.value_length = number(params, "head_dim");
    config.rms_norm_epsilon = static_cast<float>(params["norm_eps"].as_double(1e-5));
    expect(params["nope"].as_string() == "nope", "a position embedding");
    expect(!params["tied_embeddings"].as_bool(), "a tied output head");
    expect(params["ffn_type"].as_string() == "squared_relu", "this \"ffn_type\"");
    own.relu_clamp = static_cast<float>(params["squared_relu_tanh_clamp_scale"].as_double());

    expect(attention.kind == json::Kind::Object, "attention without an indexer");
    own.indexer_heads = number(attention, "n_heads");
    own.indexer_dim = number(attention, "head_dim");
    own.indexer_top_k = number(attention, "topk");
    own.indexer_epsilon = static_cast<float>(attention["norm_eps"].as_double(1e-6));
    expect(!attention["rope_head_dim"].as_uint(), "an indexer with a position embedding");
    if (const auto sharing = attention["sharing"].as_string(); !sharing.empty()) {
        // One word per sublayer. "full" computes the layer's own index; any
        // other word on an attention layer borrows another layer's.
        std::size_t at = 0;
        for (std::size_t begin = 0; begin <= sharing.size(); ++at) {
            const auto end = std::min(sharing.find(',', begin), sharing.size());
            if (at < own.layer_pattern.size() && own.layer_pattern[at] == '*')
                expect(sharing.compare(begin, end - begin, "full") == 0, "an indexer shared between layers");
            begin = end + 1;
        }
    }

    config.expert_count = number(experts, "num_experts");
    config.expert_used_count = number(experts, "num_experts_per_tok");
    config.expert_intermediate_size = config.intermediate_size = number(experts, "expert_hidden_dim");
    config.expert_shared_count = number(experts, "num_shared_experts");
    own.latent_size = number(experts, "expert_latent_dim");
    own.expert_scale = static_cast<float>(experts["routed_scale"].as_double(1.0));
    expect(experts["num_expert_groups"].as_uint(1) == 1, "grouped expert routing");
    expect(experts["expert_latent_rms_norm"].as_bool(), "an unnormalized expert latent");
    expect(experts["shortcut_moe_pos1"].as_bool(), "a router that reads after the mixer");
    expect(experts["renorm_strategy"].as_string() == "NORMALIZED_SIGMOID", "this \"renorm_strategy\"");
    expect(experts["router_bias_space"].as_string("score") == "score", "this \"router_bias_space\"");
    expect(params["converted"]["PackMxfp4RoutedExperts"].as_bool(), "a checkpoint with unpacked experts");

    own.gdp_heads = number(delta, "n_qk_heads");
    expect(number(delta, "n_v_heads") == own.gdp_heads, "different key and value head counts");
    own.gdp_key_dim = number(delta, "qk_head_dim");
    own.gdp_value_dim = number(delta, "v_head_dim");
    own.gdp_conv_kernel = number(delta, "conv_kernel_size");
    own.gdp_householder = number(delta, "num_householder");
    own.gdp_decay_lower_bound = static_cast<float>(delta["decay"]["lower_bound"].as_double());
    expect(delta["output_gate"].as_string() == "mamba2", "this \"output_gate\"");
    expect(delta["decay"]["activation"].as_string() == "softplus", "this decay activation");

    own.residual_lanes = number(wide, "num_residuals");
    own.max_forget = static_cast<float>(wide["retention"]["max_forget"].as_double());
    expect(!wide["wide_embedding"].as_bool(), "a wide embedding");
    expect(params["residual"]["residual_discount"].is_null(), "a residual discount");
    own.mtp_layers = static_cast<std::uint32_t>(params["mtp"]["n_layers"].as_uint());

    if (const auto& vision = params["vision_encoder"]; vision.kind == json::Kind::Object) {
        auto& v = own.vision;
        v.present = true;
        v.width = number(vision, "hidden_size");
        v.intermediate = number(vision, "intermediate_size");
        v.layers = number(vision, "num_hidden_layers");
        v.heads = number(vision, "num_attention_heads");
        v.channels = number(vision, "num_channels");
        v.patch = number(vision, "patch_size");
        v.max_image = number(vision, "max_image_size");
        v.merge = number(vision, "spatial_merge_size");
        v.rope_theta = static_cast<float>(vision["rope_theta"].as_double(10000.0));
        v.image_token = number(vision, "image_token_id");
        v.break_token = number(vision, "image_break_token_id");
        v.end_token = number(vision, "image_end_token_id");
        v.gelu_tanh = vision["projector_gelu_tanh_approximate"].as_bool();
        expect(vision["mm_projector_id"].as_string() == "patch_merge", "this vision projector");
        expect(vision["add_pre_mm_projector_layer_norm"].as_bool(), "a projector without its norm");
        expect(!vision["adapter_bias"].as_bool(), "a projector with biases");
        expect(v.width % v.heads == 0 && v.width / v.heads == 128, "a vision head width other than 128");
        expect(v.merge == 2, "a vision merge other than 2x2");
    }
    return config;
}

// Checkpoint tensor names -> runtime names. `layers.N` counts the pattern's
// sublayers, except that a block's experts are stored under its mixer's number
// and their own goes unused. A dense feed-forward keeps its own.
class TensorNames {
public:
    explicit TensorNames(const std::string& pattern) {
        const auto blocks = parse_pattern(pattern);
        layers_.resize(pattern.size());
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            const auto& block = blocks[b];
            const auto add = [&](std::size_t layer, Kind kind) {
                layers_[layer].block = static_cast<int>(b);
                layers_[layer].kinds.push_back(kind);
            };
            if (block.mixer != Mixer::none)
                add(block.mixer_sublayer, block.mixer == Mixer::delta ? Kind::delta : Kind::attention);
            if (block.feed == Feed::dense) add(block.feed_sublayer, Kind::dense);
            else if (block.feed != Feed::none)
                add(block.mixer != Mixer::none ? block.mixer_sublayer : block.feed_sublayer, Kind::experts);
        }
    }

    // The runtime's name, or "" for a tensor it has no use for. A name that
    // fits neither list is an error: it is part of the model, and dropping it
    // silently would change the answers.
    std::string translate(const std::string& name) const {
        static const std::unordered_map<std::string, std::string> globals{
            {"tok_embeddings.weight", "token_embd.weight"},
            {"output.weight", "output.weight"},
            {"norm.weight", "output_norm.weight"},
            {"wide_residual_readout.read_logit", "output_wide_read.weight"}};
        if (const auto it = globals.find(name); it != globals.end()) return it->second;
        // Activation ranges for FP8 serving, and the draft head.
        if (ends_with(name, ".qscale_weight")) return {};
        if (name.rfind("mtp_", 0) == 0) return {};
        // The vision tower and its projector, under llama.cpp's clip names.
        if (auto vision = vision_name(name); !vision.empty()) return vision;

        constexpr const char* kLayers = "layers.";
        const auto dot = name.find('.', std::strlen(kLayers));
        if (name.rfind(kLayers, 0) != 0 || dot == std::string::npos) unknown(name);
        std::size_t layer = 0;
        for (std::size_t i = std::strlen(kLayers); i < dot; ++i) {
            if (name[i] < '0' || name[i] > '9' || layer > 99999) unknown(name);
            layer = layer * 10 + static_cast<std::size_t>(name[i] - '0');
        }
        if (layer >= layers_.size()) unknown(name);
        const std::string tail = name.substr(dot + 1);
        const std::string prefix = "blk." + std::to_string(layers_[layer].block) + ".";
        for (const auto kind : layers_[layer].kinds) {
            if (kind == Kind::experts && tail.rfind("experts.", 0) == 0) return prefix + expert(name, tail);
            const auto& table = tails(kind);
            if (const auto it = table.find(tail); it != table.end()) return prefix + it->second;
        }
        unknown(name);
    }

    // A vision tensor's clip name, "" for one outside the tower. An unknown
    // name under the tower's prefixes is an error, like any other.
    static std::string vision_name(const std::string& name) {
        static const std::unordered_map<std::string, std::string> globals{
            {"vision_encoder.patch_conv.weight", "v.patch_embd.weight"},
            {"vision_encoder.ln_pre.weight", "v.pre_ln.weight"},
            {"pre_mm_projector_norm.weight", "mm.input_norm.weight"},
            {"patch_merger.merging_layer.weight", "mm.patch_merger.weight"},
            {"vision_language_adapter.w_in.weight", "mm.1.weight"},
            {"vision_language_adapter.w_out.weight", "mm.2.weight"}};
        static const std::unordered_map<std::string, std::string> tails{
            {"attention.wq.weight", "attn_q.weight"}, {"attention.wk.weight", "attn_k.weight"},
            {"attention.wv.weight", "attn_v.weight"}, {"attention.wo.weight", "attn_out.weight"},
            {"attention_norm.weight", "ln1.weight"}, {"ffn_norm.weight", "ln2.weight"},
            {"feed_forward.w1.weight", "ffn_gate.weight"}, {"feed_forward.w3.weight", "ffn_up.weight"},
            {"feed_forward.w2.weight", "ffn_down.weight"}};
        if (const auto it = globals.find(name); it != globals.end()) return it->second;
        bool tower = false;
        for (const char* prefix : {"vision_encoder.", "patch_merger.", "pre_mm_projector_norm",
                                   "vision_language_adapter."})
            tower |= name.rfind(prefix, 0) == 0;
        if (!tower) return {};
        constexpr const char* kLayers = "vision_encoder.transformer.layers.";
        const std::size_t start = std::strlen(kLayers), dot = name.find('.', start);
        if (name.rfind(kLayers, 0) == 0 && dot != std::string::npos && dot > start &&
            dot - start <= 4 &&
            std::all_of(name.begin() + start, name.begin() + dot, [](char c) { return c >= '0' && c <= '9'; }))
            if (const auto it = tails.find(name.substr(dot + 1)); it != tails.end())
                return "v.blk." + name.substr(start, dot - start) + "." + it->second;
        throw std::runtime_error("mistral5 checkpoint has an unknown vision tensor " + name);
    }

private:
    enum class Kind { delta, attention, dense, experts };
    using Table = std::unordered_map<std::string, std::string>;
    struct Layer {
        int block = 0;
        std::vector<Kind> kinds;
    };
    std::vector<Layer> layers_;

    [[noreturn]] static void unknown(const std::string& name) {
        throw std::runtime_error("mistral5 checkpoint has a tensor this runtime does not know: " + name);
    }
    static bool ends_with(const std::string& text, const std::string& tail) {
        return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
    }
    // experts.E.w1.weight[_scale] -> ffn_up_exps.E.codes / .scales
    static std::string expert(const std::string& name, const std::string& tail) {
        const auto begin = std::strlen("experts.");
        const auto dot = tail.find('.', begin);
        if (dot == std::string::npos) unknown(name);
        const auto part = tail.substr(dot + 1);
        const bool up = part.rfind("w1.", 0) == 0;
        if (!up && part.rfind("w2.", 0) != 0) unknown(name);
        const auto plane = part.substr(3);
        if (plane != "weight" && plane != "weight_scale") unknown(name);
        return (up ? "ffn_up_exps." : "ffn_down_exps.") + tail.substr(begin, dot - begin) +
               (plane == "weight" ? ".codes" : ".scales");
    }
    static Table with_connection(Table table, const char* connection, const char* side, const char* norm) {
        const std::string stem = connection;
        table[stem + ".reader.read_logit"] = std::string(side) + "_read.weight";
        table[stem + ".writer.write_logit"] = std::string(side) + "_write.weight";
        table[stem + ".writer.discount.retention_logit"] = std::string(side) + "_retain.weight";
        table[norm] = std::string(side) + "_norm.weight";
        return table;
    }
    static const Table& tails(Kind kind) {
        static const Table delta = with_connection({
            {"attention.wq.weight", "gdp_q.weight"}, {"attention.wk.weight", "gdp_k.weight"},
            {"attention.wv.weight", "gdp_v.weight"}, {"attention.wo.weight", "gdp_out.weight"},
            {"attention.wo_gate.weight", "gdp_gate.weight"}, {"attention.w_beta.weight", "gdp_beta.weight"},
            {"attention.w_decay.weight", "gdp_decay.weight"},
            {"attention.q_conv1d.weight", "gdp_q_conv.weight"},
            {"attention.k_conv1d.weight", "gdp_k_conv.weight"},
            {"attention.v_conv1d.weight", "gdp_v_conv.weight"},
            {"attention.o_norm.weight", "gdp_o_norm.weight"},
            {"attention.decay.A_log", "gdp_a_log.weight"},
            {"attention.decay.dt_bias", "gdp_dt_bias.weight"}},
            "attention_connection", "attn", "attention_norm.weight");
        static const Table attention = with_connection({
            {"attention.wq.weight", "attn_q.weight"}, {"attention.wk.weight", "attn_k.weight"},
            {"attention.wv.weight", "attn_v.weight"}, {"attention.wo.weight", "attn_output.weight"},
            {"attention.indexer.q_input_norm.weight", "idx_q_norm.weight"},
            {"attention.indexer.q_input_norm.bias", "idx_q_norm.bias"},
            {"attention.indexer.wq_b.weight", "idx_wq_b.weight"},
            {"attention.indexer.wk.weight", "idx_wk.weight"},
            {"attention.indexer.k_norm.weight", "idx_k_norm.weight"},
            {"attention.indexer.k_norm.bias", "idx_k_norm.bias"},
            {"attention.indexer.weights_proj.weight", "idx_weights.weight"}},
            "attention_connection", "attn", "attention_norm.weight");
        static const Table dense = with_connection({
            {"ffn.ffn.w1.weight", "ffn_up.weight"}, {"ffn.ffn.w2.weight", "ffn_down.weight"}},
            "ffn_connection", "ffn", "ffn_norm.weight");
        static const Table experts = with_connection({
            {"gate.weight", "ffn_gate_inp.weight"}, {"router_biases", "ffn_exp_probs_b"},
            {"routed_expert_down_proj.weight", "moe_down_proj.weight"},
            {"routed_expert_norm.weight", "moe_up_norm.weight"},
            {"routed_expert_up_proj.weight", "moe_up_proj.weight"},
            {"shared_experts.w1.weight", "ffn_up_shexp.weight"},
            {"shared_experts.w2.weight", "ffn_down_shexp.weight"},
            {"shortcut_moe_pre_norm.weight", "moe_sc_norm.weight"},
            {"shortcut_moe_reader.read_logit", "moe_sc_read.weight"}},
            "ffn_connection", "ffn", "ffn_norm.weight");
        switch (kind) {
            case Kind::delta: return delta;
            case Kind::attention: return attention;
            case Kind::dense: return dense;
            default: return experts;
        }
    }
};

struct Tokenizer {
    std::vector<std::string> vocabulary;      // in GPT-2's printable byte alphabet
    std::vector<std::uint32_t> token_types;   // 3 = control, 1 = ordinary
    std::uint32_t special_tokens = 0;
};

inline std::string base64_decode(const std::string& text) {
    std::string out;
    std::uint32_t bits = 0;
    int held = 0;
    for (const char c : text) {
        std::uint32_t value = 0;
        if (c >= 'A' && c <= 'Z') value = static_cast<std::uint32_t>(c - 'A');
        else if (c >= 'a' && c <= 'z') value = static_cast<std::uint32_t>(c - 'a' + 26);
        else if (c >= '0' && c <= '9') value = static_cast<std::uint32_t>(c - '0' + 52);
        else if (c == '+') value = 62;
        else if (c == '/') value = 63;
        else if (c == '=') break;
        else throw std::runtime_error("tekken.json: invalid base64 in a token");
        bits = (bits << 6) | value;
        held += 6;
        if (held >= 8) {
            held -= 8;
            out.push_back(static_cast<char>((bits >> held) & 0xff));
        }
    }
    return out;
}

// The split tekken_v15_pretokenize implements.
inline constexpr const char* kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2})"
    R"(| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// tekken.json: control tokens take the first ids, and the vocabulary follows in
// rank order. It is cut to the size the config declares, as Mistral's own
// tokenizer cuts it.
inline Tokenizer tokenizer_from_tekken(const json::Value& document, std::uint32_t vocabulary_size) {
    const auto& config = document["config"];
    if (config["pattern"].as_string() != kTekkenPattern)
        throw std::runtime_error(
            "tekken.json uses a split pattern this runtime has not transcribed; refusing to "
            "tokenize with the wrong one");
    Tokenizer out;
    const auto specials = config["default_num_special_tokens"].as_uint();
    const auto total = config["default_vocab_size"].as_uint();
    if (total != vocabulary_size || specials >= total || total > (1u << 24))
        throw std::runtime_error("tekken.json does not match the vocabulary size in params.json");
    const auto& vocabulary = document["vocab"];
    if (vocabulary.size() < total - specials)
        throw std::runtime_error("tekken.json has fewer tokens than it declares");
    out.special_tokens = static_cast<std::uint32_t>(specials);
    out.vocabulary.resize(total);
    out.token_types.assign(total, 1);
    for (std::size_t id = 0; id < specials; ++id) {
        out.vocabulary[id] = "<SPECIAL_" + std::to_string(id) + ">";
        out.token_types[id] = 3;
    }
    const auto& named = document["special_tokens"];
    for (std::size_t i = 0; i < named.size(); ++i) {
        const auto rank = named[i]["rank"].as_uint();
        if (rank >= specials) throw std::runtime_error("tekken.json has a control token out of range");
        out.vocabulary[rank] = named[i]["token_str"].as_string();
    }
    for (std::size_t i = 0; i < total - specials; ++i) {
        const auto& entry = vocabulary[i];
        if (entry["rank"].as_uint() != i)
            throw std::runtime_error("tekken.json vocabulary is not in rank order");
        out.vocabulary[specials + i] = alphabet::encode(base64_decode(entry["token_bytes"].as_string()));
    }
    return out;
}

}  // namespace flyweight::v2::mistral5
