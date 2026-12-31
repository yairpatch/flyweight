#pragma once

// The GGUF layouts of Mistral 5 ("NemoChonk") other than the one the runtime is
// written against (ds4's: architecture `mistral5` with a layer pattern):
//
//   llama.cpp   architecture `nemochonk`, `hc_*` lane tensors. Its converter
//               stores the lane gains and decay rates already computed, and
//               orders the recurrent heads' keys, values and betas by update
//               rather than by head.
//   wide_res    architecture `mistral5`, `*wide_res_*` lane tensors. Mistral's
//               own values, under other names.
//
// Both fuse the three short convolutions into one tensor, and count a mixer and
// whatever feed-forward follows it as one block, where the runtime gives a dense
// feed-forward a block of its own. Neither stores the layer pattern.
//
// `adapt_gguf` renames the tensors and fills in the config. No weight is
// copied: what differs in value is recorded in the config and undone where the
// small tensors are read. Each mapping was checked against the values in
// Mistral's checkpoint, not inferred from the names.

#include "flyweight_v2_config.hpp"
#include "flyweight_v2_mistral5.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyweight::v2::mistral5 {

namespace gguf_layout {

struct Tail {
    const char* name;   // the runtime's
    bool feed;          // belongs to the feed-forward half of the block
};
using Tails = std::unordered_map<std::string, Tail>;

inline const std::unordered_map<std::string, std::string>& globals() {
    static const std::unordered_map<std::string, std::string> table{
        {"token_embd.weight", "token_embd.weight"},
        {"output.weight", "output.weight"},
        {"output_norm.weight", "output_norm.weight"},
        {"hc_head_read.weight", "output_wide_read.weight"},
        {"wide_res_readout.weight", "output_wide_read.weight"}};
    return table;
}

// What both kinds of mixer and both kinds of feed-forward share.
inline const Tails& common() {
    static const Tails table{
        {"attn_norm.weight", {"attn_norm.weight", false}},
        {"hc_attn_read.weight", {"attn_read.weight", false}},
        {"hc_attn_write.weight", {"attn_write.weight", false}},
        {"hc_attn_mix.weight", {"attn_retain.weight", false}},
        {"attn_wide_res_read.weight", {"attn_read.weight", false}},
        {"attn_wide_res_write.weight", {"attn_write.weight", false}},
        {"attn_wide_res_retention.weight", {"attn_retain.weight", false}},
        {"ffn_norm.weight", {"ffn_norm.weight", true}},
        {"hc_ffn_read.weight", {"ffn_read.weight", true}},
        {"hc_ffn_write.weight", {"ffn_write.weight", true}},
        {"hc_ffn_mix.weight", {"ffn_retain.weight", true}},
        {"ffn_wide_res_read.weight", {"ffn_read.weight", true}},
        {"ffn_wide_res_write.weight", {"ffn_write.weight", true}},
        {"ffn_wide_res_retention.weight", {"ffn_retain.weight", true}},
        {"ffn_up.weight", {"ffn_up.weight", true}},
        {"ffn_down.weight", {"ffn_down.weight", true}},
        {"ffn_up_exps.weight", {"ffn_up_exps.weight", true}},
        {"ffn_down_exps.weight", {"ffn_down_exps.weight", true}},
        {"ffn_up_shexp.weight", {"ffn_up_shexp.weight", true}},
        {"ffn_down_shexp.weight", {"ffn_down_shexp.weight", true}},
        {"ffn_gate_inp.weight", {"ffn_gate_inp.weight", true}},
        {"exp_probs_b.bias", {"ffn_exp_probs_b", true}},
        {"hc_moe_read.weight", {"moe_sc_read.weight", true}},
        {"ffn_shortcut_wide_res_read.weight", {"moe_sc_read.weight", true}},
        {"ffn_pre_exp_norm.weight", {"moe_sc_norm.weight", true}},
        {"ffn_shortcut_norm.weight", {"moe_sc_norm.weight", true}},
        {"ffn_latent_down.weight", {"moe_down_proj.weight", true}},
        {"ffn_routed_down.weight", {"moe_down_proj.weight", true}},
        {"ffn_routed_norm.weight", {"moe_up_norm.weight", true}},
        {"ffn_latent_up.weight", {"moe_up_proj.weight", true}},
        {"ffn_routed_up.weight", {"moe_up_proj.weight", true}}};
    return table;
}

inline const Tails& delta() {
    static const Tails table{
        {"attn_q.weight", {"gdp_q.weight", false}},
        {"attn_k.weight", {"gdp_k.weight", false}},
        {"attn_v.weight", {"gdp_v.weight", false}},
        {"attn_gate.weight", {"gdp_gate.weight", false}},
        {"attn_output.weight", {"gdp_out.weight", false}},
        {"ssm_out.weight", {"gdp_out.weight", false}},
        {"ssm_alpha.weight", {"gdp_decay.weight", false}},
        {"ssm_beta.weight", {"gdp_beta.weight", false}},
        {"ssm_a.weight", {"gdp_a_log.weight", false}},
        {"ssm_a", {"gdp_a_log.weight", false}},
        {"ssm_dt.bias", {"gdp_dt_bias.weight", false}},
        {"ssm_norm.weight", {"gdp_o_norm.weight", false}}};
    return table;
}

inline const Tails& attention() {
    static const Tails table{
        {"attn_q.weight", {"attn_q.weight", false}},
        {"attn_k.weight", {"attn_k.weight", false}},
        {"attn_v.weight", {"attn_v.weight", false}},
        {"attn_output.weight", {"attn_output.weight", false}},
        {"indexer.attn_q_b.weight", {"idx_wq_b.weight", false}},
        {"indexer.attn_k.weight", {"idx_wk.weight", false}},
        {"indexer.proj.weight", {"idx_weights.weight", false}},
        {"indexer.q_norm.weight", {"idx_q_norm.weight", false}},
        {"indexer.q_norm.bias", {"idx_q_norm.bias", false}},
        {"indexer.k_norm.weight", {"idx_k_norm.weight", false}},
        {"indexer.k_norm.bias", {"idx_k_norm.bias", false}}};
    return table;
}

// blk.N.tail -> N and tail; false for any other name.
inline bool split_name(const std::string& name, std::size_t& block, std::string& tail) {
    constexpr std::size_t kPrefix = 4;   // "blk."
    if (name.compare(0, kPrefix, "blk.") != 0) return false;
    const auto dot = name.find('.', kPrefix);
    if (dot == std::string::npos || dot == kPrefix || dot > kPrefix + 5) return false;
    block = 0;
    for (std::size_t i = kPrefix; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        block = block * 10 + static_cast<std::size_t>(name[i] - '0');
    }
    tail = name.substr(dot + 1);
    return true;
}

// The draft block's own tensors; the rest of it is an attention mixer and an
// expert feed-forward on a plain residual, under the names those have.
inline const std::unordered_map<std::string, std::string>& draft() {
    static const std::unordered_map<std::string, std::string> table{
        {"nextn.eh_proj.weight", "proj.weight"},
        {"nextn.enorm.weight", "embed_norm.weight"},
        {"nextn.hnorm.weight", "hidden_norm.weight"},
        {"nextn.shared_head_norm.weight", "out_norm.weight"}};
    return table;
}

}  // namespace gguf_layout

// A file with the draft block and nothing else of the model but its embedding
// and output tables: leaves the block's tensors, as "mtp.*", and returns its
// number. -1, and nothing touched, for any other file.
template <typename Tensor>
int adapt_draft_gguf(std::vector<Tensor>& tensors) {
    namespace layout = gguf_layout;
    std::size_t block = 0, last = 0;
    std::string tail;
    bool draft = false;
    for (const auto& tensor : tensors) {
        if (tensor.name == "output_norm.weight") return -1;
        if (!layout::split_name(tensor.name, block, tail)) continue;
        if (tail == "nextn.eh_proj.weight") { draft = true; last = block; }
    }
    if (!draft) return -1;
    std::vector<Tensor> adapted;
    for (auto& tensor : tensors) {
        if (!layout::split_name(tensor.name, block, tail)) continue;
        const std::string known = [&]() -> std::string {
            if (block != last) return "";
            if (const auto it = layout::draft().find(tail); it != layout::draft().end()) return it->second;
            if (const auto it = layout::attention().find(tail); it != layout::attention().end())
                return it->second.name;
            if (const auto it = layout::common().find(tail); it != layout::common().end())
                return it->second.name;
            return "";
        }();
        if (known.empty())
            throw std::runtime_error("mistral5 draft GGUF has a tensor this runtime does not know: " +
                                     tensor.name);
        const std::size_t rank = tensor.name.find("_exps.") != std::string::npos ? 3 : 2;
        while (tensor.shape.size() > rank && tensor.shape.back() == 1) tensor.shape.pop_back();
        tensor.name = "mtp." + known;
        adapted.push_back(std::move(tensor));
    }
    tensors = std::move(adapted);
    return static_cast<int>(last);
}

// Call once every shard's tensors are in `tensors`: the blocks are described by
// which tensors they have. Leaves a file in the runtime's own layout alone.
template <typename Tensor>
void adapt_gguf(ModelConfig& config, std::vector<Tensor>& tensors) {
    namespace layout = gguf_layout;
    bool llama = false, wide = false;
    for (const auto& tensor : tensors) {
        llama |= tensor.name == "hc_head_read.weight";
        wide |= tensor.name == "wide_res_readout.weight";
    }
    if (!llama && !wide) return;
    const auto fail = [](const std::string& what) {
        throw std::runtime_error("mistral5 GGUF " + what);
    };

    struct Found { bool present = false, delta = false, attention = false, dense = false,
                        experts = false, draft = false; };
    std::vector<Found> found;
    std::size_t block = 0;
    std::string tail;
    for (const auto& tensor : tensors) {
        if (!layout::split_name(tensor.name, block, tail)) continue;
        if (block >= found.size()) found.resize(block + 1);
        auto& own = found[block];
        own.present = true;
        own.delta |= tail == "ssm_alpha.weight";
        own.attention |= tail == "indexer.proj.weight";
        own.dense |= tail == "ffn_up.weight";
        own.experts |= tail == "ffn_up_exps.weight";
        own.draft |= tail.compare(0, 6, "nextn.") == 0;
    }
    // Where each half of a block goes. The draft block is the last one, and the
    // runtime does not draft.
    std::string pattern;
    std::vector<std::pair<std::size_t, std::size_t>> places(found.size());
    std::size_t next = 0, drafts = 0;
    for (std::size_t b = 0; b < found.size(); ++b) {
        const auto& own = found[b];
        if (own.draft) { ++drafts; continue; }
        if (drafts || !own.present || own.delta == own.attention || (own.dense && own.experts))
            fail("has a block this runtime cannot place: blk." + std::to_string(b));
        pattern += own.delta ? 'M' : '*';
        places[b] = {next, next};
        ++next;
        if (own.experts) pattern += 'E';
        if (own.dense) { pattern += '-'; places[b].second = next++; }
    }
    if (config.layer_count != found.size() - drafts)
        fail("declares " + std::to_string(config.layer_count) + " blocks and has tensors for " +
             std::to_string(found.size() - drafts));

    auto& own = config.mistral5;
    own.layer_pattern = pattern;
    own.mtp_layers = static_cast<std::uint32_t>(drafts);
    own.gains_applied = own.update_major = llama;
    own.rates_applied = true;
    if (!own.residual_lanes) own.residual_lanes = config.hyper_connection_count;
    own.gdp_heads = config.ssm_group_count;
    own.gdp_key_dim = config.ssm_state_size;
    own.gdp_conv_kernel = config.conv_kernel;
    if (own.gdp_heads) {
        if (config.ssm_inner_size % own.gdp_heads) fail("has an ssm.inner_size its heads do not divide");
        own.gdp_value_dim = config.ssm_inner_size / own.gdp_heads;
        if (config.ssm_time_step_rank && config.ssm_time_step_rank != own.gdp_heads)
            fail("has different key and value head counts, which no published checkpoint does "
                 "and this runtime does not implement");
    }
    if (!own.latent_size) own.latent_size = config.moe_latent_size;
    own.indexer_heads = config.indexer_head_count;
    own.indexer_dim = config.indexer_key_length;
    own.indexer_top_k = config.indexer_top_k;
    if (config.layer_norm_epsilon > 0.0f) own.indexer_epsilon = config.layer_norm_epsilon;
    if (config.expert_weights_scale > 0.0f) own.expert_scale = config.expert_weights_scale;
    // llama.cpp's converter refuses a model with any other ceiling.
    if (llama && own.relu_clamp == 0.0f) own.relu_clamp = 16.0f;
    if (wide && own.relu_clamp == 0.0f) fail("is missing activation.relu_sqr_clamp");
    if (wide && own.max_forget == 0.0f) fail("is missing wide_residual.max_forget");
    // Per-block arrays, whose only other value is the zero of a block without.
    for (const auto heads : config.attention_kv_heads_by_layer)
        config.attention_kv_heads = std::max(config.attention_kv_heads, heads);
    for (const auto width : config.expert_ff_by_layer)
        config.expert_intermediate_size = std::max(config.expert_intermediate_size, width);
    config.attention_kv_heads_by_layer.clear();
    config.expert_ff_by_layer.clear();
    if (pattern.find('E') != std::string::npos) {
        if (config.expert_gating_func != 2) fail("does not route by a sigmoid score");
        if (!config.expert_weights_norm) fail("does not normalize its expert weights");
    }

    std::vector<Tensor> adapted;
    adapted.reserve(tensors.size() + 2 * found.size());
    for (auto& tensor : tensors) {
        // Some quantizers write every shape with four dimensions.
        const std::size_t rank = tensor.name.find("_exps.") != std::string::npos ? 3 : 2;
        while (tensor.shape.size() > rank && tensor.shape.back() == 1) tensor.shape.pop_back();
        if (const auto it = layout::globals().find(tensor.name); it != layout::globals().end()) {
            tensor.name = it->second;
            adapted.push_back(std::move(tensor));
            continue;
        }
        if (!layout::split_name(tensor.name, block, tail))
            fail("has a tensor this runtime does not know: " + tensor.name);
        if (found[block].draft) continue;
        const bool is_delta = found[block].delta;
        const auto mixer = "blk." + std::to_string(places[block].first) + ".";
        const auto shape = tensor.shape;
        if (is_delta && tail == "ssm_conv1d.weight") {
            const std::uint64_t query = static_cast<std::uint64_t>(own.gdp_heads) * own.gdp_key_dim;
            const std::uint64_t value = static_cast<std::uint64_t>(own.gdp_heads) * own.gdp_value_dim;
            const std::uint64_t rows = shape.size() >= 2 ? shape[1] : 0;
            const std::uint64_t updates = query + value ? (rows - std::min(rows, query)) / (query + value) : 0;
            if (!updates || query + updates * (query + value) != rows || tensor.size % rows)
                fail("has an unexpected shape for " + tensor.name);
            if (own.gdp_householder && own.gdp_householder != updates)
                fail("has a different number of recurrent updates in " + tensor.name);
            own.gdp_householder = static_cast<std::uint32_t>(updates);
            const std::uint64_t row_bytes = tensor.size / rows;
            std::uint64_t offset = tensor.offset;
            const std::pair<const char*, std::uint64_t> parts[] = {
                {"gdp_q_conv.weight", query}, {"gdp_k_conv.weight", updates * query},
                {"gdp_v_conv.weight", updates * value}};
            for (const auto& [name, count] : parts) {
                Tensor part = tensor;
                part.name = mixer + name;
                part.shape = {shape[0], count};
                part.offset = offset;
                part.size = count * row_bytes;
                offset += part.size;
                adapted.push_back(std::move(part));
            }
            continue;
        }
        const auto& by_mixer = is_delta ? layout::delta() : layout::attention();
        auto it = by_mixer.find(tail);
        if (it == by_mixer.end()) {
            it = layout::common().find(tail);
            // It is part of the model: dropping it would change the answers.
            if (it == layout::common().end())
                fail("has a tensor this runtime does not know: " + tensor.name);
        }
        if (tail == "ffn_up.weight" && shape.size() >= 2)
            config.dense_intermediate_size = static_cast<std::uint32_t>(shape[1]);
        tensor.name = (it->second.feed ? "blk." + std::to_string(places[block].second) + "." : mixer) +
                      it->second.name;
        adapted.push_back(std::move(tensor));
    }
    std::unordered_set<std::string> names;
    for (const auto& tensor : adapted)
        if (!names.insert(tensor.name).second) fail("holds " + tensor.name + " twice, under two names");
    tensors = std::move(adapted);
    config.layer_count = static_cast<std::uint32_t>(next);
}

}  // namespace flyweight::v2::mistral5
