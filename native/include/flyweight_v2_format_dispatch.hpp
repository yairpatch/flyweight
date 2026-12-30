#pragma once

#include <cstdint>

// One table answering "which kernel serves this GGUF tensor type in this
// role", replacing the per-site switch statements that used to answer it
// independently in single-token decode, multi-sequence decode, the rows
// forward, MTP verification, and the LM-head/sampler/embedding helpers.
//
// The point is not the lookup -- it is that a new format becomes one row here
// plus its kernels, and that a *missing* kernel is a visible null instead of a
// silent fall-through to a slower or wrong path. Two such drifts were found
// while building this table; both are now admitted:
//
//   - IQ4_XS (23) has a Q8-activation warp matvec, a tiled kernel and an MMQ
//     kernel, but the rows forward's admission gate never listed it, so its
//     chunked prefill ran the reconstruct-in-float rows matmul at 4 rows per
//     block -- a full weight read per 4-row group where MMQ covers 128 tokens.
//     Admitted 2026-08-26 after measuring on the 27B dense checkpoint, whose
//     16 attn_v projections (and the whole MTP draft layer) carry this type.
//   - IQ1_M (29) was absent from the CPU expert set even though
//     `qwen_iq1m_dot_row` already decoded it. `unsupported_quant_types()`
//     therefore listed every IQ1_M tensor as unusable. Admitted 2026-09-25.
//     AVX2 covers the row dot and the row dequant; there is no AVX-512 twin.
//
// Names must match the kernels registered with flyweight_gpu_launch_named; a
// Python source-scan test cross-checks every literal below against the kernel
// header and the driver.

namespace flyweight::v2 {

// Grid layout of the reconstruct-in-float batch matmul (`matmul_rows`):
//   per_token: one block column per row       (output_size, rows)
//   tiled32:   32x32 tiles                    ((out+31)/32, (rows+31)/32)
//   quad_pack: four rows per block            (output_size, (rows+3)/4)
enum class RowsMatmulGrid : std::uint8_t { none, per_token, tiled32, quad_pack };

struct QwenFormatKernels {
    std::uint32_t type = 0;
    // Kernel-name stem; every non-null name below must contain it, which is
    // what the contract test uses to catch cross-wired copy-paste.
    const char* family = nullptr;

    // Q8-quantized-activation group-decode matvec (decode fast path and the
    // sampler's full-logits projection).
    const char* matvec_q8_warp = nullptr;
    // Whether the rows forward may take its Q8-activation block for this type.
    bool rows_q8_gate = false;
    // Rows-forward batch kernels over Q8 activations: 8-row batch, 32-token
    // tile, tensor-core MMQ (mmq_min: the asymmetric K-quant tile geometry).
    const char* matvec_q8_rows = nullptr;
    const char* matmul_q8_tiled = nullptr;
    const char* matmul_q8_mmq = nullptr;
    bool mmq_min = false;
    // The same family on the double-buffered 128x128 k32 tile with the
    // minimum folded in (FLYWEIGHT_Q8_MMQ_ONE_MIN); preferred over
    // matmul_q8_mmq where tensor cores run it. FLYWEIGHT_KQUANT_ONE_MMQ=0
    // keeps the _MIN tile.
    const char* matmul_q8_mmq_one = nullptr;
    // The MMQ kernel double-buffers its tile in dynamic shared memory (the
    // single-scale families); the host sizes the launch from the tile shape.
    bool mmq_dynamic_shared = false;

    // Reconstruct-in-float batch fallback and its grid shape.
    const char* matmul_rows = nullptr;
    RowsMatmulGrid matmul_rows_grid = RowsMatmulGrid::none;

    // LM head: fused f32-activation argmax, and the Q8-activation variant.
    const char* lm_head_argmax = nullptr;
    const char* lm_head_argmax_q8 = nullptr;

    // Embedding gather (single token / row batch).
    const char* embedding = nullptr;
    const char* embedding_rows = nullptr;

    // Grouped routed-expert kernel family stem (qwen_grouped_expert_kernel),
    // null where the format has no grouped expert kernels. Set for every
    // format whose device octet decoder is wired into FLYWEIGHT_GROUPED_EXPERTS
    // -- the IQ codebook formats plus Q2_K and Q4_0, which is why this is not
    // named for IQ any more.
    //
    // No row-width field goes with it: GGUF cannot store a quantized tensor
    // whose row is not a whole number of blocks, so a row always starts on a
    // block boundary and every octet decoder can address it. (The MMQ path's
    // `% unit` check is a separate tile-geometry rule, not this one.)
    const char* grouped_expert_prefix = nullptr;

    // Whether qwen_quant_dot can execute this type on the CPU expert path.
    bool cpu_expert = false;

    // The Q8-activation kernels accept a row that is only a multiple of 32.
    // Super-block formats stay on the 256-wide gate: their stride is not eight
    // independent groups, so a tail would address off the end of a block.
    bool q8_flat32 = false;
};

// Not a GGML type: a Q8_0 word table split by bits on the card (q80p_split).
// Only the head's readers know it.
inline constexpr std::uint32_t kQ80SplitType = 1008;

inline constexpr QwenFormatKernels kQwenFormats[] = {
    {.type = 0, .family = "f32",
     .matmul_rows = "qwen_f32_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::per_token,
     .lm_head_argmax = "f32_lm_head_argmax_warp",
     .embedding = "qwen_f32_embedding", .embedding_rows = "qwen_f32_embedding_rows",
     .grouped_expert_prefix = "f32",
     .cpu_expert = true},
    // f16: warp matvec plus embedding/rows; the LM head projects through the
    // matvec dispatch, so no fused argmax kernel exists yet.
    {.type = 1, .family = "f16",
     .matmul_rows = "qwen_f16_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::per_token,
     .embedding = "qwen_f16_embedding", .embedding_rows = "qwen_f16_embedding_rows",
     .cpu_expert = true},
    // GGML type 2 is Q4_0 (this row was historically mislabeled "f16"; the
    // family string is only a name stem for the contract test). Written "q40"
    // because the table-scan test reads underscored strings as kernel names.
    //
    // The rows matmul is what admits a Q4_0 dense tensor to chunked prefill.
    // Without it a checkpoint carrying one threw out of the rows projection's
    // per-token fallback, because qwen_gpu_matvec_by_type had no case 2
    // either: qwen4exp packed as Q2_K puts its hyper-connection up
    // projections (320x10240) in Q4_0, since 320 is not a multiple of 256 and
    // no K-quant can tile it.
    // The grouped prefix covers the routed down projection: qwen4exp packed as
    // Q2_K stores ffn_down_exps in Q4_0 for the same 640-wide reason.
    {.type = 2, .family = "q40",
     .matmul_rows = "q40_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .grouped_expert_prefix = "q40",
     .cpu_expert = true},
    // GGML type 6 is Q5_0, Q4_0 with a fifth bit per value. Nemotron H packed
    // as Q4_K_M ships its embedding, attention q/k/v, ssm_in, shared up and
    // routed up stacks in it. Prepare repacks the dense ones to Q8_0, which is
    // exact (d*(q-16) with |q-16| <= 16 is an int8 under the same scale), so
    // they reach the Q8 MMQ; the float kernels here are the fallback, the
    // embedding gather reads the host-staged rows as they are, and the routed
    // stacks take the grouped kernels and the CPU dot.
    {.type = 6, .family = "q50",
     .matmul_rows = "q50_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .embedding = "qwen_q50_embedding", .embedding_rows = "qwen_q50_embedding_rows",
     .grouped_expert_prefix = "q50",
     .cpu_expert = true},
    // Q8_0 dense tensors take the Q8-activation group kernels like the
    // K-quants do; the per-element f32 kernels below them stay as the
    // fallback for row widths that are not a multiple of 256.
    {.type = 8, .family = "q8",
     .matvec_q8_warp = "q80_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q80_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "q80_q8_matmul_tiled", .matmul_q8_mmq = "q80_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "q8_matmul_tiled",
     .matmul_rows_grid = RowsMatmulGrid::tiled32,
     .lm_head_argmax = "q8_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q80_q8_lm_head_argmax_warp",
     .embedding = "qwen_q8_embedding", .embedding_rows = "qwen_q8_embedding_rows",
     .cpu_expert = true},
    {.type = kQ80SplitType, .family = "q80p",
     .matvec_q8_warp = "q80p_q8_matvec_transposed_warp",
     .lm_head_argmax_q8 = "q80p_q8_lm_head_argmax_warp"},
    {.type = 10, .family = "q2k",
     .matvec_q8_warp = "q2k_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q2k_q8_matvec_transposed_rows",
     .matmul_q8_mmq = "q2k_q8_mmq", .mmq_min = true,
     .matmul_rows = "q2k_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "q2k_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q2k_q8_lm_head_argmax_warp",
     .embedding = "qwen_q2k_embedding", .embedding_rows = "qwen_q2k_embedding_rows",
     // Routed gate/up of a Q2_K MoE checkpoint. Q3_K has no grouped kernel
     // because no packer puts routed experts there -- it has no octet decoder
     // in the corpus, so leaving this null keeps such a model on the CPU
     // instead of decoding Q3_K bytes as something else.
     .grouped_expert_prefix = "q2k",
     .cpu_expert = true},
    {.type = 11, .family = "q3k",
     .matvec_q8_warp = "q3k_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q3k_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "q3k_q8_matmul_tiled", .matmul_q8_mmq = "q3k_q8_mmq",
     .matmul_rows = "q3k_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "q3k_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q3k_q8_lm_head_argmax_warp",
     .embedding = "qwen_q3k_embedding", .embedding_rows = "qwen_q3k_embedding_rows",
     .cpu_expert = true},
    {.type = 12, .family = "q4k",
     .matvec_q8_warp = "q4k_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q4k_q8_matvec_transposed_rows",
     .matmul_q8_mmq = "q4k_q8_mmq", .mmq_min = true,
     .matmul_q8_mmq_one = "q4k_q8_mmq_one",
     .matmul_rows = "q4k_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "q4k_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q4k_q8_lm_head_argmax_warp",
     .embedding = "qwen_q4k_embedding", .embedding_rows = "qwen_q4k_embedding_rows",
     .cpu_expert = true},
    {.type = 13, .family = "q5k",
     .matvec_q8_warp = "q5k_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q5k_q8_matvec_transposed_rows",
     .matmul_q8_mmq = "q5k_q8_mmq", .mmq_min = true,
     .matmul_q8_mmq_one = "q5k_q8_mmq_one",
     .matmul_rows = "q5k_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "q5k_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q5k_q8_lm_head_argmax_warp",
     .embedding = "qwen_q5k_embedding", .embedding_rows = "qwen_q5k_embedding_rows",
     .cpu_expert = true},
    {.type = 14, .family = "q6k",
     .matvec_q8_warp = "q6k_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "q6k_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "q6k_q8_matmul_tiled", .matmul_q8_mmq = "q6k_q8_mmq",
     .matmul_rows = "q6k_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "q6k_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "q6k_q8_lm_head_argmax_warp",
     .embedding = "qwen_q6k_embedding", .embedding_rows = "qwen_q6k_embedding_rows",
     .cpu_expert = true},
    {.type = 16, .family = "iq2xxs",
     .matvec_q8_warp = "iq2xxs_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq2xxs_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq2xxs_q8_matmul_tiled", .matmul_q8_mmq = "iq2xxs_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq2xxs_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq2xxs_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "iq2xxs_q8_lm_head_argmax_warp",
     .embedding = "qwen_iq2xxs_embedding",
     .embedding_rows = "qwen_iq2xxs_embedding_rows",
     .grouped_expert_prefix = "iq2xxs", .cpu_expert = true},
    {.type = 17, .family = "iq2xs",
     .matvec_q8_warp = "iq2xs_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq2xs_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq2xs_q8_matmul_tiled", .matmul_q8_mmq = "iq2xs_q8_mmq",
     .matmul_rows = "iq2xs_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq2xs_lm_head_argmax_warp",
     .embedding = "qwen_iq2xs_embedding",
     .embedding_rows = "qwen_iq2xs_embedding_rows",
     .grouped_expert_prefix = "iq2xs", .cpu_expert = true},
    {.type = 18, .family = "iq3xxs",
     .matvec_q8_warp = "iq3xxs_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq3xxs_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq3xxs_q8_matmul_tiled", .matmul_q8_mmq = "iq3xxs_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq3xxs_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq3xxs_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "iq3xxs_q8_lm_head_argmax_warp",
     .embedding = "qwen_iq3xxs_embedding",
     .embedding_rows = "qwen_iq3xxs_embedding_rows",
     .grouped_expert_prefix = "iq3xxs", .cpu_expert = true},
    {.type = 19, .family = "iq1s",
     .matvec_q8_warp = "iq1s_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq1s_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq1s_q8_matmul_tiled", .matmul_q8_mmq = "iq1s_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq1s_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq1s_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "iq1s_q8_lm_head_argmax_warp",
     .embedding = "qwen_iq1s_embedding",
     .embedding_rows = "qwen_iq1s_embedding_rows",
     .grouped_expert_prefix = "iq1s", .cpu_expert = true},
    // IQ3_S carried a routed-expert decode but no dense Q8 group kernels, so
    // every IQ3_S dense projection ran the per-element float matvec: 93 GB/s
    // against 502 for IQ4_XS on the same shape, measured on the 27B hybrid
    // checkpoint whose 47 ssm_out projections are this type. The kernels below
    // are the same iq3s_q8_decode the routed MMQ path already used.
    {.type = 21, .family = "iq3s",
     .matvec_q8_warp = "iq3s_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq3s_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq3s_q8_matmul_tiled", .matmul_q8_mmq = "iq3s_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq3s_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq3s_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "iq3s_q8_lm_head_argmax_warp",
     .embedding = "qwen_iq3s_embedding",
     .embedding_rows = "qwen_iq3s_embedding_rows",
     .grouped_expert_prefix = "iq3s", .cpu_expert = true},
    {.type = 22, .family = "iq2s",
     .matvec_q8_warp = "iq2s_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq2s_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq2s_q8_matmul_tiled", .matmul_q8_mmq = "iq2s_q8_mmq",
     .matmul_rows = "iq2s_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq2s_lm_head_argmax_warp",
     .embedding = "qwen_iq2s_embedding",
     .embedding_rows = "qwen_iq2s_embedding_rows",
     // Grouped family since 2026-09-16: the GSQ-RCO qwen4exp mix puts IQ2_S
     // on 20 gate/up expert stacks, and one unsupported stack keeps the
     // whole model's routed experts on the CPU.
     .grouped_expert_prefix = "iq2s", .cpu_expert = true},
    {.type = 23, .family = "iq4xs",
     .matvec_q8_warp = "iq4xs_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq4xs_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq4xs_q8_matmul_tiled", .matmul_q8_mmq = "iq4xs_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq4xs_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq4xs_lm_head_argmax_warp",
     .embedding = "qwen_iq4xs_embedding",
     .embedding_rows = "qwen_iq4xs_embedding_rows",
     .grouped_expert_prefix = "iq4xs", .cpu_expert = true},
    // IQ4_NL: IQ4_XS's non-superblock sibling (18B per 32 values, same
    // codebook, no sub-block scales). qwen4exp carries its ffn_down_exps and
    // the PLE n-gram table in it; dense checkpoints (Muse Glimmer quant mixes)
    // put it on the projections whose row is not a multiple of 256. The table
    // is host row-gathered. The Q8 dense kernels take stride 144 and keep a
    // 32-wide tail (q8_flat32); MMQ itself still requires a multiple of 256,
    // and an unaligned row falls through to the tiled kernel.
    {.type = 20, .family = "iq4nl",
     .matvec_q8_warp = "iq4nl_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq4nl_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq4nl_q8_matmul_tiled",
     .matmul_q8_mmq = "iq4nl_q8_mmq", .mmq_dynamic_shared = true,
     .matmul_rows = "iq4nl_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .lm_head_argmax = "iq4nl_lm_head_argmax_warp",
     .lm_head_argmax_q8 = "iq4nl_q8_lm_head_argmax_warp",
     .embedding = "qwen_iq4nl_embedding",
     .embedding_rows = "qwen_iq4nl_embedding_rows",
     .grouped_expert_prefix = "iq4nl", .cpu_expert = true,
     .q8_flat32 = true},
    {.type = 29, .family = "iq1m",
     .matvec_q8_warp = "iq1m_q8_matvec_transposed_warp", .rows_q8_gate = true,
     .matvec_q8_rows = "iq1m_q8_matvec_transposed_rows",
     .matmul_q8_tiled = "iq1m_q8_matmul_tiled", .matmul_q8_mmq = "iq1m_q8_mmq",
     .matmul_rows = "iq1m_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .embedding = "qwen_iq1m_embedding",
     .embedding_rows = "qwen_iq1m_embedding_rows",
     // The grouped octet decoder is iq1m_octet. Prefill can also take
     // `iq1m_q8_mmq_routed`.
     .grouped_expert_prefix = "iq1m", .cpu_expert = true},
    {.type = 30, .family = "bf16",
     .matmul_rows = "bf16_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::per_token,
     .lm_head_argmax = "bf16_lm_head_argmax_warp",
     .embedding = "qwen_bf16_embedding",
     .embedding_rows = "qwen_bf16_embedding_rows",
     .cpu_expert = true},
    // MXFP4 experts run through dedicated paths (grouped/cuBLASLt); only the
    // CPU expert support is recorded here.
    {.type = 39, .family = "mxfp4", .cpu_expert = true},
    // Q2_0 (ggml type 42, 2026-09): f16 scale + 64 two-bit codes per 18-byte
    // block. ISTA DASLab's GSQ-RCO qwen4exp builds put ffn_down_exps in it on
    // 30 layers and ffn_down_shexp on 8. Routed experts: the grouped family,
    // the rows matmul, and q20_q8_mmq_routed (64-wide unit, so 640-wide downs
    // divide). Dense decode and prefill use q20_matvec_transposed_warp and
    // q20_matmul_rows directly, so the checkpoint format stays intact.
    {.type = 42, .family = "q20",
     .matmul_rows = "q20_matmul_rows",
     .matmul_rows_grid = RowsMatmulGrid::quad_pack,
     .grouped_expert_prefix = "q20", .cpu_expert = true},
    // NVFP4 experts likewise run the dedicated grouped/cuBLASLt paths (the
    // expert stream short-circuits on type 40 before consulting this table,
    // because the expert kernels carry weight_scale_2). The entries below are
    // for the DENSE tensors of an all-NVFP4 checkpoint -- embedding table,
    // attention projections. weight_scale_2 is either folded into the E4M3
    // blocks or stored as a sibling `.scale` f32; the dense launches pass
    // that factor (1 when it was folded). The decode matvec lives in
    // qwen_matvec_driver (its trailing scale argument does not fit the
    // generic table launch); no LM-head argmax, so an NVFP4 head still
    // converts to Q8_0 at prepare. The tiled prefill kernel takes the same
    // scale, so dense_rows launches it directly rather than through the
    // six-argument format-table call.
    {.type = 40, .family = "nvfp4",
     .matmul_rows = "nvfp4_matmul_tiled",
     .matmul_rows_grid = RowsMatmulGrid::tiled32,
     .embedding = "qwen_nvfp4_embedding",
     .embedding_rows = "qwen_nvfp4_embedding_rows",
     .cpu_expert = true},
};

inline constexpr const QwenFormatKernels* qwen_format(std::uint32_t type) {
    for (const auto& format : kQwenFormats)
        if (format.type == type) return &format;
    return nullptr;
}

}  // namespace flyweight::v2
