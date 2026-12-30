#pragma once

#include <cstdint>

namespace flyweight::v2::workspace {

constexpr std::uint64_t kDeviceAlignment = 256;
// Largest top_k the GPU reduction serves. Above this the sampler falls back
// to downloading the full vocabulary and sorting on the host -- a ~600KB
// transfer plus a partial_sort of ~150K floats, every token. 32 left the
// common client default of top_k=40 on that fallback. The block-sort/merge
// is exact for any k (each stage keeps the top k of its 1024 inputs, and a
// global top-k element always ranks inside its own block's k), but the merge
// loop only shrinks while k < 1024, so the cap must stay well below that;
// 256 converges 4x per round and costs ~1MB of workspace.
constexpr std::uint64_t kSamplingTopKCapacity = 256;
// How far a constrained or penalized step widens its candidate set so the
// grammar and the penalties have alternatives to promote. Deliberately NOT
// the GPU capacity above: widening tracks what the step needs, and raising
// it with the capacity would change sampled output for every constrained
// request that predates the wider reduction.
constexpr std::uint64_t kSamplingConstrainedMinimum = 32;
constexpr std::uint64_t kSamplingSortItemsPerBlock = 1024;
constexpr std::uint64_t kSamplingSortBlockCapacity = 256;
constexpr std::uint64_t kSamplingSortCapacity =
    kSamplingTopKCapacity * kSamplingSortBlockCapacity;

constexpr std::uint64_t align(std::uint64_t bytes) {
    return (bytes + kDeviceAlignment - 1) / kDeviceAlignment * kDeviceAlignment;
}

// Rows of a prompt's next chunk when chunks hold up to `cap`. Equal chunks
// rather than full ones and a remainder: a remainder's few rows wait for nearly
// every expert the chunk before them evicted. 318 of them took 0.58 s behind
// 16,384 on Qwen4-35B-A3B.
constexpr std::uint64_t equal_chunk_rows(std::uint64_t remaining, std::uint64_t cap) {
    if (remaining <= cap) return remaining;
    const auto chunks = (remaining + cap - 1) / cap;
    return (remaining + chunks - 1) / chunks;
}

struct Region {
    std::uint64_t offset = 0;
    std::uint64_t size = 0;

    constexpr std::uint64_t address(std::uint64_t base) const {
        return base + offset;
    }
};

class Builder {
public:
    constexpr Region add(std::uint64_t bytes) {
        const Region region{cursor_, bytes};
        cursor_ += align(bytes);
        return region;
    }

    constexpr std::uint64_t bytes() const { return cursor_; }

private:
    std::uint64_t cursor_ = 0;
};

struct QwenDecodeWorkspaceLayout {
    Region hidden;
    Region residual;
    Region normalized;
    Region first;
    Region second;
    Region third;
    Region fourth;
    Region dense_q8;
    Region dense_q8_scales;
    Region activated;
    // Q8 copies of the routed experts' activated rows, for the DP4A down
    // projection; scales on a float stride per row (see quantize_q8_blocks_rows).
    Region expert_q8;
    Region expert_q8_scales;
    Region router_logits;
    Region selected_device;
    Region route_weights;
    Region logits;
    Region sampling_selected;
    Region sampling_logits;
    Region sampling_sort_indices_a;
    Region sampling_sort_values_a;
    Region sampling_sort_indices_b;
    Region sampling_sort_values_b;
    Region argmax_device;
    Region attention_scores;
    // qwen4exp gated residual. Zero-sized on every other architecture.
    // `streams` is the residual state itself (hc_count x hidden, alive across
    // the whole token); the rest is boundary scratch. `hc_gates` holds the raw
    // inject logits between hc_pre and the post-block inject. `ple_embed` is
    // the uploaded n-gram gather for the current token.
    Region streams;
    Region hc_normed;
    Region hc_wide;
    Region hc_low;
    Region hc_gates;
    Region ple_embed;
    // qwen4exp QSA indexer scratch; zero-sized unless the model carries an
    // indexer. `qsa_query` holds the projected q heads plus the raw key of the
    // current token; `qsa_block_scores` one f32 per complete block;
    // `qsa_slots` the uploaded selected-slot list (budget + ratio-1 entries).
    Region qsa_query;
    Region qsa_block_scores;
    Region qsa_slots;
    std::uint64_t bytes = 0;
};

constexpr QwenDecodeWorkspaceLayout qwen_decode(
    std::uint64_t hidden, std::uint64_t scratch, std::uint64_t top_k,
    std::uint64_t intermediate, std::uint64_t experts, std::uint64_t vocabulary,
    std::uint64_t attention_heads, std::uint64_t context,
    std::uint64_t hc_count = 0, std::uint64_t hc_low_rank = 0,
    bool ple = false,
    std::uint64_t qsa_heads = 0, std::uint64_t qsa_key_len = 0,
    std::uint64_t qsa_budget = 0, std::uint64_t qsa_ratio = 0
) {
    Builder builder;
    QwenDecodeWorkspaceLayout layout;
    layout.hidden = builder.add(hidden * sizeof(float));
    layout.residual = builder.add(hidden * sizeof(float));
    layout.normalized = builder.add(hidden * sizeof(float));
    layout.first = builder.add(scratch * sizeof(float));
    layout.second = builder.add(scratch * sizeof(float));
    layout.third = builder.add(scratch * sizeof(float));
    layout.fourth = builder.add(scratch * sizeof(float));
    layout.dense_q8 = builder.add(scratch);
    layout.dense_q8_scales =
        builder.add(((scratch + 31) / 32) * sizeof(std::uint16_t));
    layout.activated = builder.add(top_k * intermediate * sizeof(float));
    layout.expert_q8 = builder.add(top_k * intermediate);
    layout.expert_q8_scales =
        builder.add(top_k * (intermediate / 32 + 1) * sizeof(float));
    layout.router_logits = builder.add(experts * sizeof(float));
    layout.selected_device = builder.add(top_k * sizeof(std::int32_t));
    layout.route_weights = builder.add(top_k * sizeof(float));
    layout.logits = builder.add(vocabulary * sizeof(float));
    layout.sampling_selected =
        builder.add(kSamplingTopKCapacity * sizeof(std::int32_t));
    layout.sampling_logits =
        builder.add(kSamplingTopKCapacity * sizeof(float));
    layout.sampling_sort_indices_a =
        builder.add(kSamplingSortCapacity * sizeof(std::int32_t));
    layout.sampling_sort_values_a =
        builder.add(kSamplingSortCapacity * sizeof(float));
    layout.sampling_sort_indices_b =
        builder.add(kSamplingSortCapacity * sizeof(std::int32_t));
    layout.sampling_sort_values_b =
        builder.add(kSamplingSortCapacity * sizeof(float));
    layout.argmax_device = builder.add(sizeof(std::uint64_t));
    layout.attention_scores =
        builder.add(attention_heads * context * sizeof(float));
    layout.streams = builder.add(hc_count * hidden * sizeof(float));
    layout.hc_normed = builder.add(hc_count * hidden * sizeof(float));
    layout.hc_wide = builder.add(hc_count * hidden * sizeof(float));
    layout.hc_low = builder.add(hc_low_rank * sizeof(float));
    layout.hc_gates = builder.add(hc_count * sizeof(float));
    layout.ple_embed = builder.add((ple ? hidden : 0) * sizeof(float));
    layout.qsa_query = builder.add((qsa_heads + 1) * qsa_key_len * sizeof(float));
    layout.qsa_block_scores =
        builder.add((qsa_ratio ? context / qsa_ratio + 1 : 0) * sizeof(float));
    // One more word after the list: qsa_select_rows writes its length there.
    layout.qsa_slots = builder.add(
        (qsa_ratio ? qsa_budget + qsa_ratio : 0) * sizeof(std::int32_t));
    layout.bytes = builder.bytes();
    return layout;
}

struct QwenRowsWorkspaceLayout {
    Region hidden;
    Region residual;
    Region normalized;
    Region first;
    Region second;
    Region third;
    Region fourth;
    Region router_logits;
    Region selected_device;
    Region route_weights;
    Region gpu_activated;
    Region rows_q8;
    Region rows_q8_scales;
    // The rows twin of the decode layout's expert_q8: one Q8 row per route.
    Region expert_q8;
    Region expert_q8_scales;
    Region gpu_gate_table;
    Region gpu_up_table;
    Region gpu_down_table;
    Region gpu_weight_table;
    Region gpu_gate_scale_table;
    Region gpu_up_scale_table;
    Region gpu_count_table;
    Region token_device;
    Region winners;
    Region attention_scores;
    // Chunked DeltaNet intermediates. Zero-sized unless the model has DeltaNet
    // layers with the head_dim the chunked kernels require.
    Region delta_attn;
    Region delta_pmat;
    Region delta_gcum;
    Region delta_beta;
    Region delta_qinv;
    Region delta_kinv;
    Region delta_w;
    Region delta_u;
    // Preserves the target hidden row preceding a chunk plus every output row
    // while the MTP cache builder reuses the rest of the workspace.
    Region mtp_prompt_hidden;
    // qwen4exp gated residual, rows form; zero-sized on every other arch.
    // `streams` carries the whole chunk's residual state; the rest is
    // boundary scratch, also rows-wide because every row's boundary runs in
    // one batched launch.
    Region streams;
    Region hc_normed;
    Region hc_wide;
    Region hc_low;
    Region hc_gates;
    Region ple_embed;
    // qwen4exp QSA scratch. `qsa_query` and `qsa_keys` are rows-wide (queries
    // and raw keys for the whole chunk are projected in one batched launch);
    // the score/slot buffers hold kQsaRowsBatch rows for the batched path,
    // whose passes reuse them in stream order. The per-row loop uses the
    // first row of each: its score download drains the previous row's
    // attention launches before the buffers are rewritten.
    Region qsa_query;
    Region qsa_keys;
    Region qsa_block_scores;
    Region qsa_slots;
    // The union QSA attention's per-tile (block, row mask) lists, their
    // lengths, and the build's kQsaUnionBuilders block masks.
    Region qsa_union;
    // Chunk-wide hand-off of the shared expert's output from the core phase
    // to the combine, when the core runs in sub-spans (core_rows < rows) and
    // `third` is sub-span scratch. Zero-sized otherwise.
    Region shexp_out;
    std::uint64_t bytes = 0;
};

constexpr std::uint64_t kDeltaChunk = 64;
constexpr std::uint64_t kDeltaDim = 128;
// Rows below which the sequential recurrence is used instead of the WY
// chunked form. 512 so the two-half prefill pipeline's halves of a 1024-row
// chunk take the chunked path (token-identical; measured +3% on qwen4exp).
constexpr std::uint64_t kDeltaChunkedMinimumRows = 512;

constexpr bool use_chunked_delta(
    std::uint64_t rows, std::uint64_t head_dim,
    std::uint64_t value_heads, std::uint64_t prepared_value_heads
) {
    return rows >= kDeltaChunkedMinimumRows && head_dim == kDeltaDim &&
        value_heads != 0 && value_heads == prepared_value_heads;
}

// Rows the batched QSA prefill scores and selects per pass (see qwen_rows).
inline constexpr std::uint64_t kQsaRowsBatch = 128;
// Thread blocks of qsa_union_build, each with its own full-context mask.
inline constexpr std::uint64_t kQsaUnionBuilders = 32;

// Words of one tile's union list (pairs of ints): a row selects at most
// budget/ratio blocks plus its tail, and no tile sees more blocks than the
// context holds.
constexpr std::uint64_t qsa_union_entries(
    std::uint64_t context, std::uint64_t budget, std::uint64_t ratio
) {
    return ratio ? (16 * (budget / ratio + 1) < context / ratio + 1
                        ? 16 * (budget / ratio + 1) : context / ratio + 1)
                 : 0;
}

constexpr QwenRowsWorkspaceLayout qwen_rows(
    std::uint64_t rows, std::uint64_t hidden, std::uint64_t scratch,
    std::uint64_t top_k, std::uint64_t intermediate, std::uint64_t experts,
    std::uint64_t attention_heads, std::uint64_t context,
    std::uint64_t delta_value_heads, bool mtp = false,
    std::uint64_t hc_count = 0, std::uint64_t hc_low_rank = 0,
    bool ple = false,
    std::uint64_t qsa_heads = 0, std::uint64_t qsa_key_len = 0,
    std::uint64_t qsa_budget = 0, std::uint64_t qsa_ratio = 0,
    std::uint64_t attention_head_dim = 0, std::uint64_t core_rows = 0
) {
    Builder builder;
    QwenRowsWorkspaceLayout layout;
    // `core_rows` below `rows`: the core phase (mixer, hyper-connections,
    // router, shared expert) runs in sub-spans of that many rows, so its
    // private scratch is sized for one sub-span. The expert phase and the
    // combine still see the whole chunk, and use `first`, `fourth` and the Q8
    // rows at hidden width for every row -- hence the max.
    const std::uint64_t core = core_rows && core_rows < rows ? core_rows : rows;
    const bool split = core < rows;
    const auto core_or_chunk = [&](std::uint64_t per_core_row, std::uint64_t per_chunk_row) {
        return split ? (core * per_core_row > rows * per_chunk_row
                            ? core * per_core_row : rows * per_chunk_row)
                     : rows * per_core_row;
    };
    layout.hidden = builder.add(rows * hidden * sizeof(float));
    layout.residual = builder.add(rows * hidden * sizeof(float));
    layout.normalized = builder.add(rows * hidden * sizeof(float));
    layout.first = builder.add(core_or_chunk(scratch, hidden) * sizeof(float));
    layout.second = builder.add(core * scratch * sizeof(float));
    layout.third = builder.add(core * scratch * sizeof(float));
    layout.fourth = builder.add(core_or_chunk(scratch, hidden) * sizeof(float));
    layout.router_logits = builder.add(rows * experts * sizeof(float));
    layout.selected_device = builder.add(rows * top_k * sizeof(std::int32_t));
    layout.route_weights = builder.add(rows * top_k * sizeof(float));
    layout.gpu_activated =
        builder.add(rows * top_k * intermediate * sizeof(float));
    // Q8-quantized activations for the DP4A projections. The MoE path borrows
    // `gpu_activated` for this, which is sized off top_k and therefore empty on
    // a dense model -- so the DP4A kernels had no scratch to work in and dense
    // rows fell back to reconstructing every weight in float. One byte per
    // element plus an fp16 scale per 32-element block; the scales keep a float
    // stride so the region stays aligned for either width.
    layout.rows_q8 = builder.add(core_or_chunk(scratch, hidden));
    layout.rows_q8_scales = builder.add(
        core_or_chunk(scratch / 32 + 1, hidden / 32 + 1) * sizeof(float));
    layout.expert_q8 = builder.add(rows * top_k * intermediate);
    layout.expert_q8_scales =
        builder.add(rows * top_k * (intermediate / 32 + 1) * sizeof(float));
    layout.gpu_gate_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.gpu_up_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.gpu_down_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.gpu_weight_table = builder.add(rows * top_k * sizeof(float));
    layout.gpu_gate_scale_table = builder.add(rows * top_k * sizeof(float));
    layout.gpu_up_scale_table = builder.add(rows * top_k * sizeof(float));
    layout.gpu_count_table = builder.add(rows * sizeof(std::int32_t));
    layout.token_device = builder.add(rows * sizeof(std::uint32_t));
    layout.winners = builder.add(rows * sizeof(std::uint64_t));
    // The cuBLAS attention prefill packs its query tile, output tile and
    // flash state here (v2_mtp_verifier.inc, cublas_tile_rows_setting): a
    // 64-row tile needs 64 * heads * head_dim * (2 + 4) bytes plus the
    // state. Sized from the context alone, a --context of 4096 could not
    // hold even the 16-row tile and every prefill fell back to the warp
    // kernel, 12% slower on the 27B. The floor only applies when the caller
    // passes the head dimension, so the contract's legacy formula still
    // describes the layout it was written for.
    const std::uint64_t attention_tile_floor = attention_head_dim
        ? align(64 * attention_heads * attention_head_dim * sizeof(std::uint16_t))
            + align(64 * attention_heads * attention_head_dim * sizeof(float))
            + align(64 * attention_heads * 3 * sizeof(float))
        : 0;
    layout.attention_scores = builder.add(
        attention_heads * context * sizeof(float) > attention_tile_floor
            ? attention_heads * context * sizeof(float) : attention_tile_floor);
    {
        // Sized so a partial trailing chunk still gets a full 64x64 pair of score
        // matrices. The `core` output is not here: it aliases `first`, which is
        // free once the causal conv has consumed it, and the epilogue rewrites it
        // in place.
        const std::uint64_t chunks =
            (core + kDeltaChunk - 1) / kDeltaChunk * (delta_value_heads ? 1 : 0);
        const std::uint64_t pairs = chunks * delta_value_heads * kDeltaChunk * kDeltaChunk;
        const std::uint64_t scalars = core * delta_value_heads * (delta_value_heads ? 1 : 0);
        const std::uint64_t vectors = scalars * kDeltaDim;
        layout.delta_attn = builder.add(pairs * sizeof(float));
        layout.delta_pmat = builder.add(pairs * sizeof(float));
        layout.delta_gcum = builder.add(scalars * sizeof(float));
        layout.delta_beta = builder.add(scalars * sizeof(float));
        layout.delta_qinv = builder.add(scalars * sizeof(float));
        layout.delta_kinv = builder.add(scalars * sizeof(float));
        layout.delta_w = builder.add(vectors * sizeof(float));
        layout.delta_u = builder.add(vectors * sizeof(float));
    }
    // Each preserved row is one MTP hand-over. With hyper-connections the
    // hand-over is the stream row, and the prompt's draft K/V is built from
    // `streams` in place (append_draft_rows): a copy would be 512 MiB of a
    // 16384-row chunk and keep it out of the lent cache tail.
    layout.mtp_prompt_hidden =
        builder.add((mtp && !hc_count ? rows + 1 : 0) * hidden * sizeof(float));
    layout.streams = builder.add(rows * hc_count * hidden * sizeof(float));
    layout.hc_normed = builder.add(core * hc_count * hidden * sizeof(float));
    layout.hc_wide = builder.add(core * hc_count * hidden * sizeof(float));
    layout.hc_low = builder.add(core * hc_low_rank * sizeof(float));
    layout.hc_gates = builder.add(rows * hc_count * sizeof(float));
    layout.ple_embed = builder.add((ple ? rows * hidden : 0) * sizeof(float));
    layout.qsa_query =
        builder.add(core * qsa_heads * qsa_key_len * sizeof(float));
    // Gated on the SAME predicate the runtime activates on (a nonzero ratio
    // and key length), not on the head count: a file with a ratio but no
    // indexer.head_count would otherwise size this to zero while the raw-key
    // projection still wrote a whole chunk into it.
    layout.qsa_keys =
        builder.add(core * (qsa_ratio ? 1 : 0) * qsa_key_len * sizeof(float));
    // The batched QSA path scores and selects kQsaRowsBatch rows at a time
    // (one block-score row each). Slot lists are kept for the whole sub-span,
    // which the union attention reads in one launch: one list per row, then
    // the lengths after the lists. The per-row loop uses the first row of each.
    const std::uint64_t qsa_batch =
        qsa_ratio ? (core < kQsaRowsBatch ? core : kQsaRowsBatch) : 0;
    layout.qsa_block_scores = builder.add(
        qsa_batch * (qsa_ratio ? context / qsa_ratio + 1 : 0) * sizeof(float));
    layout.qsa_slots = builder.add(
        (qsa_ratio ? core : 0) * ((qsa_ratio ? qsa_budget + qsa_ratio - 1 : 0) + 1)
        * sizeof(std::int32_t));
    {
        const std::uint64_t tiles = qsa_ratio ? (core + 15) / 16 : 0;
        const std::uint64_t entries = qsa_union_entries(context, qsa_budget, qsa_ratio);
        layout.qsa_union = builder.add(
            (tiles * (2 * entries + 1)
             + (qsa_ratio ? kQsaUnionBuilders * (context / qsa_ratio + 1) : 0))
            * sizeof(std::int32_t));
    }
    layout.shexp_out = builder.add((split ? rows * hidden : 0) * sizeof(float));
    layout.bytes = builder.bytes();
    return layout;
}

struct QwenDecodeHostLayout {
    Region selected;
    Region weights;
    Region input;
    Region activated;
    Region output;
    Region winner;
    std::uint64_t bytes = 0;
};

constexpr QwenDecodeHostLayout qwen_decode_host(
    std::uint64_t hidden, std::uint64_t top_k, std::uint64_t intermediate
) {
    Builder builder;
    QwenDecodeHostLayout layout;
    layout.selected = builder.add(top_k * sizeof(std::int32_t));
    layout.weights = builder.add(top_k * sizeof(float));
    layout.input = builder.add(hidden * sizeof(float));
    layout.activated = builder.add(top_k * intermediate * sizeof(float));
    layout.output = builder.add(hidden * sizeof(float));
    layout.winner = builder.add(sizeof(std::uint64_t));
    layout.bytes = builder.bytes();
    return layout;
}

struct QwenRowsHostLayout {
    Region selected;
    Region weights;
    Region input;
    Region activated;
    Region down_input;
    Region output;
    Region gate_table;
    Region up_table;
    Region down_table;
    Region weight_table;
    Region gate_scale_table;
    Region up_scale_table;
    Region counts;
    std::uint64_t bytes = 0;
};

constexpr QwenRowsHostLayout qwen_rows_host(
    std::uint64_t rows, std::uint64_t hidden, std::uint64_t top_k,
    std::uint64_t intermediate
) {
    Builder builder;
    QwenRowsHostLayout layout;
    layout.selected = builder.add(rows * top_k * sizeof(std::int32_t));
    layout.weights = builder.add(rows * top_k * sizeof(float));
    layout.input = builder.add(rows * hidden * sizeof(float));
    layout.activated =
        builder.add(rows * top_k * intermediate * sizeof(float));
    layout.down_input = builder.add(rows * top_k * hidden * sizeof(float));
    layout.output = builder.add(rows * hidden * sizeof(float));
    layout.gate_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.up_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.down_table =
        builder.add(rows * top_k * sizeof(std::uint64_t));
    layout.weight_table = builder.add(rows * top_k * sizeof(float));
    layout.gate_scale_table = builder.add(rows * top_k * sizeof(float));
    layout.up_scale_table = builder.add(rows * top_k * sizeof(float));
    layout.counts = builder.add(rows * sizeof(std::int32_t));
    layout.bytes = builder.bytes();
    return layout;
}

// K2-Horizon MoVA scratch. The routed value projection has its own routing
// buffers and pointer tables rather than borrowing the feed-forward's: the
// two sit in different halves of the layer and the chunked prefill overlaps
// halves, so sharing the pinned tables would let one half's upload read the
// other half's writes. Sized for `rows` tokens; decode uses row 0.
//
//   logits    rows x value_experts f32   router output
//   selected  rows x value_used   i32    routed expert ids
//   weights   rows x value_used   f32    routed mixture weights
//   ptr_table rows x value_used   u64    device slot pointers (cache hits)
//   wgt_table rows x value_used   f32    weights of the hits, compacted
//   counts    rows                i32    hits per row
//   partial   rows x kv_size      f32    host-computed misses, uploaded
struct QwenMovaLayout {
    Region logits;
    Region selected;
    Region weights;
    Region ptr_table;
    Region wgt_table;
    Region counts;
    Region partial;
    std::uint64_t bytes = 0;
};

constexpr QwenMovaLayout qwen_mova(
    std::uint64_t rows, std::uint64_t value_experts, std::uint64_t value_used,
    std::uint64_t kv_size
) {
    Builder builder;
    QwenMovaLayout layout;
    if (value_experts == 0) return layout;
    layout.logits = builder.add(rows * value_experts * sizeof(float));
    layout.selected = builder.add(rows * value_used * sizeof(std::int32_t));
    layout.weights = builder.add(rows * value_used * sizeof(float));
    layout.ptr_table = builder.add(rows * value_used * sizeof(std::uint64_t));
    layout.wgt_table = builder.add(rows * value_used * sizeof(float));
    layout.counts = builder.add(rows * sizeof(std::int32_t));
    layout.partial = builder.add(rows * kv_size * sizeof(float));
    layout.bytes = builder.bytes();
    return layout;
}

// Pinned host side of the same round trip: the routes come down, the
// compacted tables and the host partial go up, and `input` carries the
// normalized rows the host needs for the experts that missed.
struct QwenMovaHostLayout {
    Region selected;
    Region weights;
    Region ptr_table;
    Region wgt_table;
    Region counts;
    Region input;
    Region partial;
    std::uint64_t bytes = 0;
};

constexpr QwenMovaHostLayout qwen_mova_host(
    std::uint64_t rows, std::uint64_t hidden, std::uint64_t value_experts,
    std::uint64_t value_used, std::uint64_t kv_size
) {
    Builder builder;
    QwenMovaHostLayout layout;
    if (value_experts == 0) return layout;
    layout.selected = builder.add(rows * value_used * sizeof(std::int32_t));
    layout.weights = builder.add(rows * value_used * sizeof(float));
    layout.ptr_table = builder.add(rows * value_used * sizeof(std::uint64_t));
    layout.wgt_table = builder.add(rows * value_used * sizeof(float));
    layout.counts = builder.add(rows * sizeof(std::int32_t));
    layout.input = builder.add(rows * hidden * sizeof(float));
    layout.partial = builder.add(rows * kv_size * sizeof(float));
    layout.bytes = builder.bytes();
    return layout;
}

}  // namespace flyweight::v2::workspace
