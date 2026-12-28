#pragma once

#include <cstdint>

struct QwenQ8KBlock {
    float scale;
    std::int8_t values[256];
    std::int16_t sums[16];
};

static_assert(sizeof(QwenQ8KBlock) == 292);

// 32-wide activation blocks matching Q4_0's own granularity. Gemma 4's widths
// (2880 hidden, 704 expert intermediate) divide 32 but not 256, which is what
// keeps its experts off the Q8-K path above.
struct QwenQ80Block {
    float scale;
    std::int8_t values[32];
};

static_assert(sizeof(QwenQ80Block) == 36);

void qwen_quantize_q8_0(
    const float* input,
    int elements,
    QwenQ80Block* output
);

float qwen_quant_dot_q4_0_q8_0_vnni(
    const std::uint8_t* packed,
    const QwenQ80Block* input,
    int elements,
    std::uint64_t row
);

// One Q4_0 weight row against up to 8 activation streams: the nibble decode
// happens once per block and the independent accumulators hide the FMA
// latency a single stream serializes on.
void qwen_quant_dot_q4_0_q8_0_multi_vnni(
    const std::uint8_t* packed,
    const QwenQ80Block* const* inputs,
    int count,
    int elements,
    std::uint64_t row,
    float* outputs
);

// 8-row interleaved repack of Q4_0 rows for the expert GEMM below. Per 8-row
// group and 32-element block: 8 f16 scales (2 bytes each), then the rows' two
// 8-byte nibble units interleaved by row -- 144 bytes, the same total as the
// 8 source blocks, so a full repack costs no extra memory rate over reading.
// rows must divide 8 and elements 32.
void qwen_q4_0_repack_x8(
    const std::uint8_t* packed,
    int rows,
    int elements,
    std::uint8_t* out
);

// Q8_0 quantization into flat GEMM layout: contiguous int8 values, per-block
// scales, and 8*sum(values) per block for the integer zero-point correction.
// Value-identical to qwen_quantize_q8_0.
void qwen_quantize_q8_gemm(
    const float* input,
    int elements,
    std::int8_t* values,
    float* scales,
    std::int32_t* bsums8
);

// repacked-Q4_0 x q8 GEMM: 8 output rows per dpbusd via broadcast activations.
// outputs[t][row] receives the plain dot; routing weights and expert scales
// fold in by the caller. Requires AVX512-VNNI (feature bit 3).
void qwen_q4_0x8_q8_gemm_vnni512(
    const std::uint8_t* repacked,
    int rows,
    int elements,
    const std::int8_t* const* values,
    const float* const* scales,
    const std::int32_t* const* bsums8,
    int tokens,
    float* const* outputs
);

// One row of IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S or IQ2_S (types 16, 17, 18, 21
// and 22) against f32 activations; `elements` is a multiple of 256.
float qwen_iq_dot_avx512(
    const std::uint8_t* packed, std::uint32_t type, const float* input,
    int elements, std::uint64_t row);
float qwen_quant_dot_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* input,
    int elements,
    std::uint64_t row
);

float qwen_quant_dot_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* input,
    int elements,
    std::uint64_t row
);

// One IQ weight row against 4 or 8 activation vectors, amortizing the codebook
// decode across them. False when the type or token count has no such kernel.
bool qwen_quant_dot_iq_multi_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* const inputs[],
    int token_count,
    int elements,
    std::uint64_t row,
    float* outputs
);

void qwen_quant_dot_rows_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* input,
    int elements,
    std::uint64_t first_row,
    int row_count,
    float* outputs
);

void qwen_quant_dot_rows_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* input,
    int elements,
    std::uint64_t first_row,
    int row_count,
    float* outputs
);

void qwen_quant_dot_pair_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* first,
    const float* second,
    int elements,
    std::uint64_t row,
    float* first_output,
    float* second_output
);

void qwen_quant_dot_two_rows_avx512(
    const std::uint8_t* first_row,
    const std::uint8_t* second_row,
    std::uint32_t type,
    const float* input,
    int elements,
    float* first_output,
    float* second_output
);

void qwen_quant_dot_quad_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* const inputs[4],
    int elements,
    std::uint64_t row,
    float outputs[4]
);

// One NVFP4 row against up to four inputs, each with the bits of
// qwen_quant_dot_avx512. `elements` is a multiple of 64.
void qwen_nvfp4_dot_words_avx512(
    const std::uint8_t* packed, const float* const* inputs, int words,
    int elements, std::uint64_t row, float* outputs
);
void qwen_quant_dot_oct_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* const inputs[8],
    int elements,
    std::uint64_t row,
    float outputs[8]
);

void qwen_quant_dot_quad_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* const inputs[4],
    int elements,
    std::uint64_t row,
    float outputs[4]
);

// IQ1_S row against Q8_K activations, whole super-block per step: vectorized
// grid indices, gathered octets, dpbusd. Requires AVX512-VNNI (feature bit 3).
float qwen_iq1s_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

// Up to four consecutive IQ1_S rows against one Q8_K activation. The
// activation is loaded once per super-block and applied to every row, so a
// decode that walks an expert's rows does not reload it. `row_count` is 1..4.
// Each row matches `qwen_iq1s_dot_q8_k_vnni512`.
void qwen_iq1s_dot_q8_k_vnni512_rows(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t first_row,
    int row_count,
    float* outputs
);

// The same IQ1_S x Q8_K dot on AVX-VNNI (VEX, 256-bit), for parts without
// AVX-512: one dpbusd per 32-value group. Requires AVX-VNNI (feature bit 2).
float qwen_iq1s_dot_q8_k_avx_vnni(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

// IQ3_S row against Q8_K activations: masked high bits, masked signs, gathered
// unsigned magnitudes into dpbusd. Requires AVX512-VNNI (feature bit 3).
float qwen_iq3s_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

// IQ2_XXS row against Q8_K activations: codebook magnitudes, masked signs,
// group scales into dpbusd. Requires AVX512-VNNI (feature bit 3).
float qwen_iq2xxs_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

// IQ2_XXS (type 16) or IQ2_S (22) row against 1-4 tokens' Q8_K activations,
// each 64-value chunk decoded once for all of them; out[t] for inputs[t].
// Exact int32 accumulation: a token's value is the same at any token count.
void qwen_iq2_dot_q8_k_vnni512_tokens(
    std::uint32_t type, const std::uint8_t* packed, const QwenQ8KBlock* const* inputs,
    int tokens, int elements, std::uint64_t row, float* out);
float qwen_iq2xxs_dot_q8_k_tokens1_vnni512(
    const std::uint8_t* packed, const QwenQ8KBlock* input, int elements, std::uint64_t row);
float qwen_iq2s_dot_q8_k_vnni512(
    const std::uint8_t* packed, const QwenQ8KBlock* input, int elements, std::uint64_t row);

// IQ3_S row to float; bit-identical to the AVX2 decoder.
void qwen_iq3s_dequant_row_vnni512(
    const std::uint8_t* packed,
    int elements,
    std::uint64_t row,
    float* output
);

// IQ1_S row to float, same index build and gathers; bit-identical to the AVX2
// decoder. Requires AVX512-VNNI only because it lives in that translation unit.
void qwen_iq1s_dequant_row_vnni512(
    const std::uint8_t* packed,
    int elements,
    std::uint64_t row,
    float* output
);

// Batched rows x tokens int8 path for the prefill expert sweep (AVX512-VNNI).
// Rows are folded once to int8 (IQ1_S: group scale and delta folded, per-256
// float scale and a 128*sum correction; IQ4_NL: per-32 float scales and the
// correction as a 16-lane accumulator seed per 64 values), activations are
// unsigned-8 (q+128) with per-256 or per-32 scales, and each (row, token)
// dot is dpbusd over the folded bytes. out is rows x count, row-major.
//
// IQ3_S takes the same shape with 16-bit folded weights: the group scale
// times the grid magnitude reaches (1+2*7)*15 = 225, past int8, but the
// folded product is still exact in int16 and feeds the shared int16 GEMM
// against the same 14-bit activations the via-float fold uses.
void qwen_iq1s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int8_t* weights, float* scales, std::int32_t* corrections, float* deltas);
void qwen_iq4nl_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int8_t* weights, float* pair_scales, std::int32_t* pair_init);
void qwen_quantize_u8_k256_vnni512(
    const float* input, int elements, std::uint8_t* output, float* scales, float* group_sums);
void qwen_quantize_u8_k32_vnni512(
    const float* input, int elements, std::uint8_t* output, float* pair_scales);
void qwen_u8_gemm_k256_vnni512(
    const std::int8_t* weights, const float* scales, const std::int32_t* corrections,
    const float* deltas, int rows, const std::uint8_t* const* activations,
    const float* const* activation_scales, const float* const* activation_sums, int count,
    int elements, float* out);
void qwen_u8_gemm_k32_vnni512(
    const std::int8_t* weights, const float* pair_scales, const std::int32_t* pair_init, int rows,
    const std::uint8_t* const* activations, const float* const* activation_pair_scales, int count,
    int elements, float* out);
// IQ3_S direct-from-packed fold for the shared int16 rows path: recovers the
// exact (1+2s) * grid * sign integer (at most 225) per value with the block's
// float d as its scale, feeding qwen_i16_gemm_k256_vnni512 against the same
// 14-bit activations the via-float fold uses. Skips the float dequant the
// i16 path folds from.
void qwen_iq3s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);
// IQ2_XS/IQ2_S/IQ2_XXS/IQ3_XXS twins: same contract, per-format code
// extraction, block scale d over the format's power-of-two multiplier
// (8, 8, 8, 4). See the section comment in the .cpp.
void qwen_iq2xs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);
void qwen_iq2s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);
void qwen_iq2xxs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);
void qwen_iq3xxs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);
// IQ4_XS twin: d * (s-32) * grid, multiplier 1. Covers the one promoted
// gate/up stack in the UD-IQ4_XS mix.
void qwen_iq4xs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales);

// int16 rows path (AVX512-VNNI, dpwssd): weights are the codebook's integer
// codes recovered exactly from the float decode (one float scale per 256),
// activations are 14-bit per 256. See the comment block in the .cpp.
void qwen_quantize_i16_k256_vnni512(
    const float* input, int elements, std::int16_t* output, float* scales);
void qwen_fold_rows_i16_vnni512(
    const float* rows_f32, const float* block_inverse, int rows, int elements,
    std::int16_t* out);
void qwen_i16_gemm_k256_vnni512(
    const std::int16_t* weights, const float* scales, int rows,
    const std::int16_t* const* activations, const float* const* activation_scales, int count,
    int elements, float* out);

void qwen_quantize_q8_k_avx2(
    const float* input,
    int elements,
    QwenQ8KBlock* output
);

// Router logits for a guess at the next layer's experts: rows [first, last) of
// an int8 router with one scale a row, on `tokens` quantized inputs of
// elements / 256 blocks each. scores[token * experts + row].
void qwen_router_scores_avx2(
    const signed char* codes, const float* scales, int experts, int first, int last,
    const QwenQ8KBlock* inputs, int tokens, int elements, float* scores
);

float qwen_quant_dot_q8_k_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

float qwen_quant_dot_q8_k_avx_vnni(
    const std::uint8_t* packed,
    std::uint32_t type,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

float qwen_quant_dot_q8_k_avx_vnni(
    const std::uint8_t* packed,
    std::uint32_t type,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
);

void qwen_dequant_row_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    int elements,
    std::uint64_t row,
    float* output
);

// Copy with non-temporal stores: the destination is a pinned staging mirror
// the CPU never reads back, so skipping the read-for-ownership and the cache
// fill turns a 3x-traffic memcpy into 2x. Both pointers must be 64-byte
// aligned and bytes a multiple of 64; the caller falls back to memcpy
// otherwise. Ends with a store fence so the DMA issued after it sees the data.
void qwen_stream_copy_avx512(void* destination, const void* source, std::uint64_t bytes);

void qwen_dequant_row_avx2(
    const std::uint8_t* packed,
    std::uint32_t type,
    int elements,
    std::uint64_t row,
    float* output
);

void qwen_f32_dot_multi_avx512(
    const float* row,
    const float* const* inputs,
    int count,
    int elements,
    float* outputs
);

void qwen_f32_dot_multi_avx2(
    const float* row,
    const float* const* inputs,
    int count,
    int elements,
    float* outputs
);

void qwen_f32_gemm_rows_avx512(
    const float* weights,
    int mr,
    const float* const* inputs,
    int count,
    int elements,
    float* out
);

void qwen_f32_gemm_rows_avx2(
    const float* weights,
    int mr,
    const float* const* inputs,
    int count,
    int elements,
    float* out
);
