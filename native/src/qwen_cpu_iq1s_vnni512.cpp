// IQ1_S and IQ3_S row dots against Q8_K activations, AVX512-VNNI.
//
// The float IQ1_S kernel in qwen_cpu_avx2.cpp walks the 2048-entry grid one
// octet at a time: four scalar index computations, four table loads and three
// register inserts per group of 32 weights, then two horizontal reductions.
// Measured on the 9955HX that is ~24 cycles per group and 0.9 GB/s per core,
// so 16 cores stream IQ1_S experts at 12 GB/s against a 58 GB/s DRAM roof --
// the gate/up experts of the UD-IQ1_S checkpoints were two thirds of the
// expert phase for a third of its bytes.
//
// This kernel decodes a whole 256-value super-block at once. The 32 grid
// indices are assembled in one register (the qs byte in the low eight bits,
// the group's three qh bits above it), four gathers fetch the 32 octets, and
// four dpbusd instructions take the dot against the int8 activation. The grid
// holds {-1, 0, +1}; dpbusd wants an unsigned left operand, so the octets are
// lifted by one and the group's activation sum is subtracted back out through
// the Q8_K block sums -- the same sums carry the +-1/8 group delta. Measured
// 4.1 GB/s per core, 43 GB/s on 16 cores streaming.
//
// Numerically this is the Q8_K activation path the IQ2_XS/IQ3_XXS experts
// already take: the only approximation is the int8 activation rounding.
//
// IQ3_S (the gate/up experts of the UD-IQ4_XS checkpoints) takes the same
// shape with different bookkeeping. Its 64 grid indices per super-block are a
// byte each plus one high bit, and those high bits are stored one per index
// in qh -- which is exactly a 16-lane mask per gather, so the high bit is a
// masked broadcast. Its signs are one bit per value, exactly a 64-lane byte
// mask, applied to the activation as a masked negate. The grid magnitudes are
// unsigned, so they feed dpbusd directly. The AVX2 float dot ran at 36.7 GB/s
// on 16 cores, 2.3 GB/s per core; this one runs at the DRAM roof.
//
// The row dequantizer below shares the index build and the gathers, and
// writes the same floats the AVX2 decoder does, bit for bit. The batched
// expert path (prefill, multi-sequence decode) decodes each routed row to
// float once per chunk before its GEMM, and on the UD-IQ1_S checkpoints that
// decode was the largest single cost of a chunk: 41 Gweights/s on 16 cores
// through the octet-at-a-time decoder, 73 through this one.

#include <qwen_cpu_kernel.h>

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "qwen_kquant.h"

namespace {

float half_value(const std::uint8_t* pointer) {
    std::uint16_t bits;
    std::memcpy(&bits, pointer, sizeof(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

// Lane tables live as plain integer arrays in memory (lane 0 first) and are
// loaded inside the kernels. A namespace-scope __m512i built with
// _mm512_set_* is not a constant expression to either compiler: both emit a
// dynamic initializer that copies it with zmm moves, and that initializer runs
// when the library loads -- before any CPU check -- so a machine without
// AVX-512 (every Intel consumer part since Alder Lake) faulted at dlopen /
// DllMain with an illegal instruction.
//
// Lane i of the 32 index lanes is group i/4, octet i%4: its qh halfword and
// the shift that brings that octet's three high bits down.
alignas(64) constexpr std::int16_t kGroupOfLane[32] = {
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
alignas(64) constexpr std::int16_t kOctetShift[32] = {
    0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9,
    0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9};
// dpbusd over 64 activations yields 16 dwords: the first eight belong to the
// even group of the pair, the rest to the odd one.
alignas(64) constexpr std::int32_t kScaleLanes[4][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
};

inline __m512i scale_lane_select(int pair) {
    return _mm512_load_si512(static_cast<const void*>(kScaleLanes[pair]));
}

// The 32 grid indices of one super-block, as four vectors of eight dwords in
// octet order, ready for the gathers.
inline void iq1s_block_indices(const std::uint8_t* base, __m256i octets[4], __m128i& qh) {
    const __m512i qs = _mm512_cvtepu8_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2)));
    qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + 34));
    const __m512i group_of_lane = _mm512_load_si512(static_cast<const void*>(kGroupOfLane));
    const __m512i octet_shift = _mm512_load_si512(static_cast<const void*>(kOctetShift));
    const __m512i qh_by_lane =
        _mm512_permutexvar_epi16(group_of_lane, _mm512_castsi128_si512(qh));
    const __m512i high = _mm512_slli_epi16(
        _mm512_and_si512(_mm512_srlv_epi16(qh_by_lane, octet_shift), _mm512_set1_epi16(7)), 8);
    const __m512i index = _mm512_or_si512(qs, high);
    const __m512i index_low = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(index));
    const __m512i index_high =
        _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(index, 1));
    octets[0] = _mm512_castsi512_si256(index_low);
    octets[1] = _mm512_extracti64x4_epi64(index_low, 1);
    octets[2] = _mm512_castsi512_si256(index_high);
    octets[3] = _mm512_extracti64x4_epi64(index_high, 1);
}

}  // namespace

void qwen_iq1s_dequant_row_vnni512(
    const std::uint8_t* packed,
    int elements,
    std::uint64_t row,
    float* output
) {
    const int blocks = elements / 256;
    const auto* row_data =
        packed + row * static_cast<std::uint64_t>(blocks) * kIq1sBlockBytes;
    const __m256 plus_delta = _mm256_set1_ps(kIq1sDelta);
    const __m256 minus_delta = _mm256_set1_ps(-kIq1sDelta);
    for (int block = 0; block < blocks; ++block) {
        const auto* base = row_data + block * kIq1sBlockBytes;
        __m256i index_octets[4];
        __m128i qh;
        iq1s_block_indices(base, index_octets, qh);
        // Per-group scale d * (2s + 1) and signed delta, spilled to eight
        // floats each: the same values the AVX2 decoder broadcasts, in the same
        // order of operations, so the output is bit-identical to it.
        const __m256i qh32 = _mm256_cvtepu16_epi32(qh);
        const __m256 scale = _mm256_mul_ps(
            _mm256_set1_ps(half_value(base)),
            _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_slli_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(qh32, 12), _mm256_set1_epi32(7)), 1),
                _mm256_set1_epi32(1))));
        const __m256i negative = _mm256_srai_epi32(_mm256_slli_epi32(qh32, 16), 31);
        const __m256 delta =
            _mm256_blendv_ps(plus_delta, minus_delta, _mm256_castsi256_ps(negative));
        alignas(32) float scales[8];
        alignas(32) float deltas[8];
        _mm256_store_ps(scales, scale);
        _mm256_store_ps(deltas, delta);
        float* out = output + block * 256;
        for (int pair = 0; pair < 4; ++pair) {
            const __m512i octets = _mm512_i32gather_epi64(
                index_octets[pair], static_cast<const void*>(kIq1sGrid), 8);
            const __m128i quarters[4] = {
                _mm512_castsi512_si128(octets), _mm512_extracti32x4_epi32(octets, 1),
                _mm512_extracti32x4_epi32(octets, 2), _mm512_extracti32x4_epi32(octets, 3),
            };
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int group = pair * 2 + quarter / 2;
                const __m512 weights = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(quarters[quarter]));
                _mm512_storeu_ps(
                    out + pair * 64 + quarter * 16,
                    _mm512_mul_ps(_mm512_set1_ps(scales[group]),
                                  _mm512_add_ps(weights, _mm512_set1_ps(deltas[group]))));
            }
        }
    }
}

float qwen_iq1s_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
) {
    float output = 0.0f;
    qwen_iq1s_dot_q8_k_vnni512_rows(packed, input, elements, row, 1, &output);
    return output;
}

void qwen_iq1s_dot_q8_k_vnni512_rows(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t first_row,
    int row_count,
    float* outputs
) {
    const int blocks = elements / 256;
    const auto row_bytes =
        static_cast<std::uint64_t>(blocks) * kIq1sBlockBytes;
    const auto* first =
        packed + first_row * row_bytes;
    const __m512i one = _mm512_set1_epi8(1);
    const __m256i plus_delta = _mm256_castps_si256(_mm256_set1_ps(kIq1sDelta - 1.0f));
    const __m256i minus_delta = _mm256_castps_si256(_mm256_set1_ps(-kIq1sDelta - 1.0f));
    const __m256i sum_ones = _mm256_set1_epi16(1);
    float result[4] = {};
    for (int block = 0; block < blocks; ++block) {
        const auto& q8 = input[block];
        __m512i activation[4];
        for (int pair = 0; pair < 4; ++pair)
            activation[pair] = _mm512_loadu_si512(
                static_cast<const void*>(q8.values + pair * 64));
        const __m256i sums16 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.sums));
        const __m256i group_sums = _mm256_madd_epi16(sums16, sum_ones);
        for (int row = 0; row < row_count; ++row) {
            const auto* base = first + row * row_bytes + block * kIq1sBlockBytes;
            __m256i index_octets[4];
            __m128i qh;
            iq1s_block_indices(base, index_octets, qh);
            // Per-group scale 2*s+1 from qh bits 12-14, as eight dwords.
            const __m256i qh32 = _mm256_cvtepu16_epi32(qh);
            const __m256i scales = _mm256_add_epi32(
                _mm256_slli_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(qh32, 12), _mm256_set1_epi32(7)), 1),
                _mm256_set1_epi32(1));
            const __m512i scales512 = _mm512_castsi256_si512(scales);
            __m512i accumulator = _mm512_setzero_si512();
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i octets = _mm512_i32gather_epi64(
                    index_octets[pair], static_cast<const void*>(kIq1sGrid), 8);
                const __m512i lifted = _mm512_add_epi8(octets, one);
                const __m512i dots = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), lifted, activation[pair]);
                accumulator = _mm512_add_epi32(
                    accumulator,
                    _mm512_mullo_epi32(
                        dots, _mm512_permutexvar_epi32(scale_lane_select(pair), scales512)));
            }
            // The lift and the delta both ride the group's activation sum:
            // sum((w + 1) x) - sum(x) + delta * sum(x) = sum(w x) + delta * sum(x).
            const __m256 scaled_sums =
                _mm256_cvtepi32_ps(_mm256_mullo_epi32(scales, group_sums));
            const __m256i negative = _mm256_srai_epi32(_mm256_slli_epi32(qh32, 16), 31);
            const __m256 delta_less_one = _mm256_castsi256_ps(
                _mm256_blendv_epi8(plus_delta, minus_delta, negative));
            const __m256 side = _mm256_mul_ps(scaled_sums, delta_less_one);
            __m128 side4 = _mm_add_ps(
                _mm256_castps256_ps128(side), _mm256_extractf128_ps(side, 1));
            side4 = _mm_hadd_ps(side4, side4);
            side4 = _mm_hadd_ps(side4, side4);
            result[row] += half_value(base) * q8.scale *
                (static_cast<float>(_mm512_reduce_add_epi32(accumulator)) +
                 _mm_cvtss_f32(side4));
        }
    }
    for (int row = 0; row < row_count; ++row) outputs[row] = result[row];
}

// dpbusd over 64 values yields 16 dwords, one per grid entry: lanes 0-7 are
// the even group of the pair, 8-15 the odd one. Scale lanes for gather k are
// groups 2k and 2k+1, the same selection kScaleLanes already encodes.
float qwen_iq3s_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
) {
    const int blocks = elements / 256;
    const auto* row_data =
        packed + row * static_cast<std::uint64_t>(blocks) * kIq3sBlockBytes;
    const __m512i high_bit = _mm512_set1_epi32(256);
    const __m512i zero = _mm512_setzero_si512();
    float result = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        const auto* base = row_data + block * kIq3sBlockBytes;
        const auto& q8 = input[block];
        const auto* quants = base + 2;
        const auto* high = base + 66;
        const auto* signs = base + 74;
        // Group scales 1 + 2 * nibble, eight dwords.
        std::uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, base + 106, sizeof(scale_bits));
        const __m256i nibbles = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(scale_bits)),
                              _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
            _mm256_set1_epi32(15));
        const __m512i scales512 = _mm512_castsi256_si512(_mm256_add_epi32(
            _mm256_slli_epi32(nibbles, 1), _mm256_set1_epi32(1)));
        __m512i accumulator = zero;
        for (int gather = 0; gather < 4; ++gather) {
            // Sixteen indices: the qs byte, plus bit 8 from the matching qh
            // bit -- two qh bytes are the 16-lane mask in index order.
            std::uint16_t high_mask = 0;
            std::memcpy(&high_mask, high + gather * 2, sizeof(high_mask));
            const __m512i index = _mm512_or_si512(
                _mm512_cvtepu8_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + gather * 16))),
                _mm512_maskz_mov_epi32(static_cast<__mmask16>(high_mask), high_bit));
            const __m512i magnitudes = _mm512_i32gather_epi32(
                index, static_cast<const void*>(kIq3sGrid), 4);
            // Eight sign bytes are the 64-lane mask over this gather's values.
            std::uint64_t sign_mask = 0;
            std::memcpy(&sign_mask, signs + gather * 8, sizeof(sign_mask));
            const __m512i activation = _mm512_loadu_si512(
                static_cast<const void*>(q8.values + gather * 64));
            const __m512i signed_activation = _mm512_mask_sub_epi8(
                activation, static_cast<__mmask64>(sign_mask), zero, activation);
            const __m512i dots = _mm512_dpbusd_epi32(zero, magnitudes, signed_activation);
            accumulator = _mm512_add_epi32(
                accumulator,
                _mm512_mullo_epi32(dots, _mm512_permutexvar_epi32(scale_lane_select(gather), scales512)));
        }
        result += half_value(base) * q8.scale *
            static_cast<float>(_mm512_reduce_add_epi32(accumulator));
    }
    return result;
}

float qwen_iq2xxs_dot_q8_k_vnni512(
    const std::uint8_t* packed,
    const QwenQ8KBlock* input,
    int elements,
    std::uint64_t row
) {
    const int blocks = elements / 256;
    const auto* row_data =
        packed + row * static_cast<std::uint64_t>(blocks) * kIq2xxsBlockBytes;
    const __m512i zero = _mm512_setzero_si512();
    float result = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        const auto* base = row_data + block * kIq2xxsBlockBytes;
        const auto& q8 = input[block];
        alignas(32) std::int32_t group_scales[8];
        for (int g = 0; g < 8; ++g) {
            std::uint32_t high = 0;
            std::memcpy(&high, base + 2 + g * 8 + 4, sizeof(high));
            group_scales[g] = static_cast<std::int32_t>(1 + 2 * ((high >> 28) & 15));
        }
        const __m512i scales512 = _mm512_castsi256_si512(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(group_scales)));
        __m512i accumulator = zero;
        for (int pair = 0; pair < 4; ++pair) {
            std::uint32_t low0 = 0, high0 = 0, low1 = 0, high1 = 0;
            std::memcpy(&low0, base + 2 + (2 * pair) * 8, sizeof(low0));
            std::memcpy(&high0, base + 2 + (2 * pair) * 8 + 4, sizeof(high0));
            std::memcpy(&low1, base + 2 + (2 * pair + 1) * 8, sizeof(low1));
            std::memcpy(&high1, base + 2 + (2 * pair + 1) * 8 + 4, sizeof(high1));

            alignas(64) std::uint8_t mags[64];
            std::memcpy(mags + 0,  kIq2xxsGrid[(low0 >> 0) & 255], 8);
            std::memcpy(mags + 8,  kIq2xxsGrid[(low0 >> 8) & 255], 8);
            std::memcpy(mags + 16, kIq2xxsGrid[(low0 >> 16) & 255], 8);
            std::memcpy(mags + 24, kIq2xxsGrid[(low0 >> 24) & 255], 8);
            std::memcpy(mags + 32, kIq2xxsGrid[(low1 >> 0) & 255], 8);
            std::memcpy(mags + 40, kIq2xxsGrid[(low1 >> 8) & 255], 8);
            std::memcpy(mags + 48, kIq2xxsGrid[(low1 >> 16) & 255], 8);
            std::memcpy(mags + 56, kIq2xxsGrid[(low1 >> 24) & 255], 8);

            const std::uint64_t sign_mask =
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 0) & 127]) << 0) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 7) & 127]) << 8) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 14) & 127]) << 16) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 21) & 127]) << 24) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 0) & 127]) << 32) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 7) & 127]) << 40) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 14) & 127]) << 48) |
                (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 21) & 127]) << 56);

            const __m512i magnitudes = _mm512_load_si512(static_cast<const void*>(mags));
            const __m512i activation = _mm512_loadu_si512(
                static_cast<const void*>(q8.values + pair * 64));
            const __m512i signed_activation = _mm512_mask_sub_epi8(
                activation, static_cast<__mmask64>(sign_mask), zero, activation);
            const __m512i dots = _mm512_dpbusd_epi32(zero, magnitudes, signed_activation);
            accumulator = _mm512_add_epi32(
                accumulator,
                _mm512_mullo_epi32(
                    dots, _mm512_permutexvar_epi32(scale_lane_select(pair), scales512)));
        }
        result += half_value(base) * 0.125f * q8.scale *
            static_cast<float>(_mm512_reduce_add_epi32(accumulator));
    }
    return result;
}

// IQ3_S row to float: gathered unsigned magnitudes, the sign bits as a mask
// over the float sign bit, one multiply by d * (1 + 2 * scale). Same values
// and operation order as the AVX2 decoder, so bit-identical to it.
void qwen_iq3s_dequant_row_vnni512(
    const std::uint8_t* packed,
    int elements,
    std::uint64_t row,
    float* output
) {
    const int blocks = elements / 256;
    const auto* row_data =
        packed + row * static_cast<std::uint64_t>(blocks) * kIq3sBlockBytes;
    const __m512i high_bit = _mm512_set1_epi32(256);
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    for (int block = 0; block < blocks; ++block) {
        const auto* base = row_data + block * kIq3sBlockBytes;
        const auto* quants = base + 2;
        const auto* high = base + 66;
        const auto* signs = base + 74;
        const auto* scales = base + 106;
        const float d = half_value(base);
        float* out = output + block * 256;
        for (int gather = 0; gather < 4; ++gather) {
            std::uint16_t high_mask = 0;
            std::memcpy(&high_mask, high + gather * 2, sizeof(high_mask));
            const __m512i index = _mm512_or_si512(
                _mm512_cvtepu8_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + gather * 16))),
                _mm512_maskz_mov_epi32(static_cast<__mmask16>(high_mask), high_bit));
            const __m512i magnitudes = _mm512_i32gather_epi32(
                index, static_cast<const void*>(kIq3sGrid), 4);
            std::uint64_t sign_mask = 0;
            std::memcpy(&sign_mask, signs + gather * 8, sizeof(sign_mask));
            const __m128i quarters[4] = {
                _mm512_castsi512_si128(magnitudes), _mm512_extracti32x4_epi32(magnitudes, 1),
                _mm512_extracti32x4_epi32(magnitudes, 2), _mm512_extracti32x4_epi32(magnitudes, 3),
            };
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int group = gather * 2 + quarter / 2;
                const int scale = (scales[group >> 1] >> (4 * (group & 1))) & 15;
                const __m512 weight = _mm512_set1_ps(d * static_cast<float>(1 + 2 * scale));
                const __m512i bits = _mm512_castps_si512(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(quarters[quarter])));
                const auto lanes = static_cast<__mmask16>(sign_mask >> (quarter * 16));
                const __m512 signed_magnitudes = _mm512_castsi512_ps(
                    _mm512_mask_xor_epi32(bits, lanes, bits, sign_bit));
                _mm512_storeu_ps(out + gather * 64 + quarter * 16,
                                 _mm512_mul_ps(signed_magnitudes, weight));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Batched rows x tokens int8 path for the prefill expert sweep.
//
// The rows sweep decoded every routed weight row to float and ran an f32 GEMM
// against its ~16 tokens per chunk: 60% of the sweep in the GEMM, 28% in the
// decode. Here a row is decoded once into folded int8 weights and dotted
// against unsigned-8 activations with dpbusd, one instruction per 64 values.
//
// IQ1_S: the float weight is d*(2s+1)*(w + sign/8) with w in {-1,0,1}. The
// group scale folds into the int8 weight ((2s+1)*w is within +-15); the
// delta term (2s+1)*sign/8 * sum(x over the group) rides the activation's
// per-group sums, eight lanes per block, exactly as the single-token kernel
// does. dpbusd takes an unsigned left operand, so the activation is stored
// as q+128 and 128*sum(folded) is subtracted through the accumulator's
// initial value.
//
// IQ4_NL (the 640-wide down projection): 32-value blocks with their own fp16
// scale, so the scale stays float per block; a dpbusd over 64 values yields
// eight dwords per block, and the two blocks' scales ride a 16-lane vector.
// Activations are quantized per 32 to match.
//
// Activation rounding is Q8_K's (max/127, round to nearest, clamp) for the
// 256-blocks, so the numerics are the same class as the decode Q8 paths.
// ---------------------------------------------------------------------------

void qwen_iq1s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int8_t* weights, float* scales, std::int32_t* corrections, float* deltas
) {
    const int blocks = elements / 256;
    const __m512i ones = _mm512_set1_epi8(1);
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq1sBlockBytes;
        std::int8_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq1sBlockBytes;
            __m256i index_octets[4];
            __m128i qh;
            iq1s_block_indices(base, index_octets, qh);
            const __m256i qh32 = _mm256_cvtepu16_epi32(qh);
            const __m256i group_scale = _mm256_add_epi32(
                _mm256_slli_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(qh32, 12), _mm256_set1_epi32(7)), 1),
                _mm256_set1_epi32(1));
            // Bit 15 set means delta -1/8: sign = 1 - 2*bit.
            const __m256i group_sign = _mm256_sub_epi32(
                _mm256_set1_epi32(1),
                _mm256_slli_epi32(_mm256_srli_epi32(qh32, 15), 1));
            alignas(32) std::int32_t scale_lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(scale_lanes), group_scale);
            // (2s+1) * sign / 8 per group: the delta term's coefficient on
            // the group's activation sum.
            _mm256_storeu_ps(
                deltas + (static_cast<std::size_t>(r) * blocks + block) * 8,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(group_scale, group_sign)),
                              _mm256_set1_ps(kIq1sDelta)));
            __m512i correction = _mm512_setzero_si512();
            for (int pair = 0; pair < 4; ++pair) {
                const __m512i octets = _mm512_i32gather_epi64(
                    index_octets[pair], static_cast<const void*>(kIq1sGrid), 8);
                const int g0 = pair * 2, g1 = g0 + 1;
                __m512i low = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(octets));
                __m512i high = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(octets, 1));
                low = _mm512_mullo_epi16(low, _mm512_set1_epi16(static_cast<short>(scale_lanes[g0])));
                high = _mm512_mullo_epi16(high, _mm512_set1_epi16(static_cast<short>(scale_lanes[g1])));
                const __m512i folded = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm512_cvtepi16_epi8(low)),
                    _mm512_cvtepi16_epi8(high), 1);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + pair * 64), folded);
                correction = _mm512_dpbusd_epi32(correction, ones, folded);
            }
            scales[static_cast<std::size_t>(r) * blocks + block] = half_value(base);
            corrections[static_cast<std::size_t>(r) * blocks + block] =
                128 * _mm512_reduce_add_epi32(correction);
        }
    }
}

void qwen_iq4nl_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int8_t* weights, float* pair_scales, std::int32_t* pair_init
) {
    const int blocks = elements / 32;
    const int pairs = elements / 64;
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i levels =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    const __m512i ones = _mm512_set1_epi8(1);
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq4nlBlockBytes;
        std::int8_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int pair = 0; pair < pairs; ++pair) {
            alignas(64) float scale_lanes[16];
            __m256i block_values[2];
            for (int half = 0; half < 2; ++half) {
                const auto* base = row_data + (pair * 2 + half) * kIq4nlBlockBytes;
                const float d = half_value(base);
                const __m128i bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(base + 2));
                const __m128i low =
                    _mm_shuffle_epi8(levels, _mm_and_si128(bytes, nibble_mask));
                const __m128i high = _mm_shuffle_epi8(
                    levels, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask));
                block_values[half] = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(low), high, 1);
                for (int lane = 0; lane < 8; ++lane) scale_lanes[half * 8 + lane] = d;
            }
            const __m512i folded = _mm512_inserti64x4(
                _mm512_castsi256_si512(block_values[0]), block_values[1], 1);
            _mm512_storeu_si512(static_cast<void*>(row_out + pair * 64), folded);
            // 128 * sum of each block's folded weights, negated, in that
            // block's eight dword lanes: the accumulator's starting value.
            const __m512i sums = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, folded);
            alignas(64) std::int32_t sum_lanes[16];
            _mm512_store_si512(static_cast<void*>(sum_lanes), sums);
            std::int32_t block_sum[2] = {0, 0};
            for (int lane = 0; lane < 16; ++lane) block_sum[lane / 8] += sum_lanes[lane];
            const std::size_t at = (static_cast<std::size_t>(r) * pairs + pair) * 16;
            // One lane per block carries the whole correction; the other
            // seven start at zero (the reduce sums all sixteen).
            for (int lane = 0; lane < 16; ++lane) {
                pair_init[at + lane] = (lane & 7) == 0 ? -128 * block_sum[lane / 8] : 0;
                pair_scales[at + lane] = scale_lanes[lane];
            }
        }
    }
}

void qwen_quantize_u8_k256_vnni512(
    const float* input, int elements, std::uint8_t* output, float* scales, float* group_sums
) {
    const __m512i magnitude_mask = _mm512_set1_epi32(0x7fffffff);
    for (int block = 0; block < elements / 256; ++block) {
        const float* values = input + block * 256;
        __m512 maximum = _mm512_setzero_ps();
        for (int index = 0; index < 256; index += 16)
            maximum = _mm512_max_ps(
                maximum, _mm512_castsi512_ps(_mm512_and_si512(
                    magnitude_mask, _mm512_castps_si512(_mm512_loadu_ps(values + index)))));
        const float max_value = _mm512_reduce_max_ps(maximum);
        std::uint8_t* out = output + block * 256;
        float* sums = group_sums + block * 8;
        if (max_value == 0.0f) {
            scales[block] = 0.0f;
            std::memset(out, 128, 256);
            for (int group = 0; group < 8; ++group) sums[group] = 0.0f;
            continue;
        }
        const float scale = max_value / 127.0f;
        scales[block] = scale;
        const __m512 inverse = _mm512_set1_ps(1.0f / scale);
        const __m512i minimum = _mm512_set1_epi32(-127);
        const __m512i limit = _mm512_set1_epi32(127);
        const __m512i offset = _mm512_set1_epi32(128);
        for (int group = 0; group < 8; ++group) {
            __m512i group_sum = _mm512_setzero_si512();
            for (int index = group * 32; index < group * 32 + 32; index += 16) {
                __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(values + index), inverse));
                q = _mm512_min_epi32(limit, _mm512_max_epi32(minimum, q));
                group_sum = _mm512_add_epi32(group_sum, q);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + index),
                                 _mm512_cvtepi32_epi8(_mm512_add_epi32(q, offset)));
            }
            sums[group] = static_cast<float>(_mm512_reduce_add_epi32(group_sum));
        }
    }
}

void qwen_quantize_u8_k32_vnni512(
    const float* input, int elements, std::uint8_t* output, float* pair_scales
) {
    const __m512i magnitude_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i minimum = _mm512_set1_epi32(-127);
    const __m512i limit = _mm512_set1_epi32(127);
    const __m512i offset = _mm512_set1_epi32(128);
    for (int block = 0; block < elements / 32; ++block) {
        const float* values = input + block * 32;
        const __m512 a = _mm512_castsi512_ps(_mm512_and_si512(
            magnitude_mask, _mm512_castps_si512(_mm512_loadu_ps(values))));
        const __m512 b = _mm512_castsi512_ps(_mm512_and_si512(
            magnitude_mask, _mm512_castps_si512(_mm512_loadu_ps(values + 16))));
        const float max_value = _mm512_reduce_max_ps(_mm512_max_ps(a, b));
        float* lanes = pair_scales + (block / 2) * 16 + (block & 1) * 8;
        std::uint8_t* out = output + block * 32;
        if (max_value == 0.0f) {
            for (int lane = 0; lane < 8; ++lane) lanes[lane] = 0.0f;
            std::memset(out, 128, 32);
            continue;
        }
        const float scale = max_value / 127.0f;
        for (int lane = 0; lane < 8; ++lane) lanes[lane] = scale;
        const __m512 inverse = _mm512_set1_ps(1.0f / scale);
        for (int index = 0; index < 32; index += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(values + index), inverse));
            q = _mm512_min_epi32(limit, _mm512_max_epi32(minimum, q));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + index),
                             _mm512_cvtepi32_epi8(_mm512_add_epi32(q, offset)));
        }
    }
}

namespace {

template <int kTile>
void u8_gemm_k256_tile(
    const std::int8_t* row, const float* row_scales, const std::int32_t* row_corrections,
    const float* row_deltas, int blocks, const std::uint8_t* const* activations,
    const float* const* activation_scales, const float* const* activation_sums, float* out
) {
    // One 16-lane accumulator per token. The delta term (eight lanes:
    // group coefficient times the group's activation sum) is zero-extended
    // and added to the dot before the block scale, so no second accumulator
    // is live -- with two per token GCC spilled the tile to the stack.
    __m512 acc[kTile];
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
    for (int t = 0; t < kTile; ++t) acc[t] = _mm512_setzero_ps();
    for (int block = 0; block < blocks; ++block) {
        const std::int8_t* w = row + block * 256;
        const __m512i w0 = _mm512_loadu_si512(static_cast<const void*>(w));
        const __m512i w1 = _mm512_loadu_si512(static_cast<const void*>(w + 64));
        const __m512i w2 = _mm512_loadu_si512(static_cast<const void*>(w + 128));
        const __m512i w3 = _mm512_loadu_si512(static_cast<const void*>(w + 192));
        const __m512i init = _mm512_maskz_set1_epi32(1, -row_corrections[block]);
        const __m256 delta = _mm256_loadu_ps(row_deltas + block * 8);
        const float row_scale = row_scales[block];
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int t = 0; t < kTile; ++t) {
            const std::uint8_t* x = activations[t] + block * 256;
            __m512i a = _mm512_dpbusd_epi32(
                init, _mm512_loadu_si512(static_cast<const void*>(x)), w0);
            a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(static_cast<const void*>(x + 64)), w1);
            a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(static_cast<const void*>(x + 128)), w2);
            a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(static_cast<const void*>(x + 192)), w3);
            const __m512 side = _mm512_zextps256_ps512(
                _mm256_mul_ps(delta, _mm256_loadu_ps(activation_sums[t] + block * 8)));
            acc[t] = _mm512_fmadd_ps(
                _mm512_add_ps(_mm512_cvtepi32_ps(a), side),
                _mm512_set1_ps(row_scale * activation_scales[t][block]), acc[t]);
        }
    }
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
    for (int t = 0; t < kTile; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template <int kTile>
void u8_gemm_k32_tile(
    const std::int8_t* row, const float* row_pair_scales, const std::int32_t* row_pair_init,
    int pairs, const std::uint8_t* const* activations, const float* const* activation_pair_scales,
    float* out
) {
    __m512 acc[kTile];
    for (int t = 0; t < kTile; ++t) acc[t] = _mm512_setzero_ps();
    for (int pair = 0; pair < pairs; ++pair) {
        const __m512i w = _mm512_loadu_si512(static_cast<const void*>(row + pair * 64));
        const __m512i init = _mm512_loadu_si512(
            static_cast<const void*>(row_pair_init + pair * 16));
        const __m512 ws = _mm512_loadu_ps(row_pair_scales + pair * 16);
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int t = 0; t < kTile; ++t) {
            const __m512i a = _mm512_dpbusd_epi32(
                init, _mm512_loadu_si512(static_cast<const void*>(activations[t] + pair * 64)), w);
            acc[t] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(a),
                _mm512_mul_ps(ws, _mm512_loadu_ps(activation_pair_scales[t] + pair * 16)),
                acc[t]);
        }
    }
    for (int t = 0; t < kTile; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

}  // namespace

void qwen_u8_gemm_k256_vnni512(
    const std::int8_t* weights, const float* scales, const std::int32_t* corrections,
    const float* deltas, int rows, const std::uint8_t* const* activations,
    const float* const* activation_scales, const float* const* activation_sums, int count,
    int elements, float* out
) {
    const int blocks = elements / 256;
    for (int r = 0; r < rows; ++r) {
        const std::int8_t* row = weights + static_cast<std::size_t>(r) * elements;
        const float* row_scales = scales + static_cast<std::size_t>(r) * blocks;
        const std::int32_t* row_corrections = corrections + static_cast<std::size_t>(r) * blocks;
        const float* row_deltas = deltas + static_cast<std::size_t>(r) * blocks * 8;
        float* row_out = out + static_cast<std::size_t>(r) * count;
        int t = 0;
        for (; t + 8 <= count; t += 8)
            u8_gemm_k256_tile<8>(row, row_scales, row_corrections, row_deltas, blocks,
                                 activations + t, activation_scales + t, activation_sums + t,
                                 row_out + t);
        for (; t + 4 <= count; t += 4)
            u8_gemm_k256_tile<4>(row, row_scales, row_corrections, row_deltas, blocks,
                                 activations + t, activation_scales + t, activation_sums + t,
                                 row_out + t);
        for (; t < count; ++t)
            u8_gemm_k256_tile<1>(row, row_scales, row_corrections, row_deltas, blocks,
                                 activations + t, activation_scales + t, activation_sums + t,
                                 row_out + t);
    }
}

void qwen_u8_gemm_k32_vnni512(
    const std::int8_t* weights, const float* pair_scales, const std::int32_t* pair_init, int rows,
    const std::uint8_t* const* activations, const float* const* activation_pair_scales, int count,
    int elements, float* out
) {
    const int pairs = elements / 64;
    for (int r = 0; r < rows; ++r) {
        const std::int8_t* row = weights + static_cast<std::size_t>(r) * elements;
        const float* row_scales = pair_scales + static_cast<std::size_t>(r) * pairs * 16;
        const std::int32_t* row_init = pair_init + static_cast<std::size_t>(r) * pairs * 16;
        float* row_out = out + static_cast<std::size_t>(r) * count;
        int t = 0;
        for (; t + 8 <= count; t += 8)
            u8_gemm_k32_tile<8>(row, row_scales, row_init, pairs,
                                activations + t, activation_pair_scales + t, row_out + t);
        for (; t + 4 <= count; t += 4)
            u8_gemm_k32_tile<4>(row, row_scales, row_init, pairs,
                                activations + t, activation_pair_scales + t, row_out + t);
        for (; t < count; ++t)
            u8_gemm_k32_tile<1>(row, row_scales, row_init, pairs,
                                activations + t, activation_pair_scales + t, row_out + t);
    }
}

// ---------------------------------------------------------------------------
// IQ3_S direct-from-packed fold for the shared int16 rows path.
//
// The float weight is d * (1 + 2s) * grid * sign with a 4-bit group scale s
// and odd grid magnitudes to 15: the (1+2s) * magnitude product reaches
// 15 * 15 = 225, past int8, so the int8 fold cannot take it -- but int16
// holds it exactly, and the product feeds qwen_i16_gemm_k256_vnni512
// against the same 14-bit activations the via-float fold uses. Everything
// below is exact integer arithmetic over the packed codes; it skips the
// float dequant the i16 path folds from, which was the largest single cost
// of a chunk on IQ3_S gate/up stacks.
// ---------------------------------------------------------------------------

void qwen_iq3s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m512i high_bit = _mm512_set1_epi32(256);
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq3sBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq3sBlockBytes;
            const auto* quants = base + 2;
            const auto* high = base + 66;
            const auto* signs = base + 74;
            scales[static_cast<std::size_t>(r) * blocks + block] = half_value(base);
            for (int gather = 0; gather < 4; ++gather) {
                // Sixteen grid indices: the qs byte plus bit 8 from the
                // matching qh bit, in the same order the scalar dot reads.
                std::uint16_t high_mask = 0;
                std::memcpy(&high_mask, high + gather * 2, sizeof(high_mask));
                const __m512i index = _mm512_or_si512(
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(quants + gather * 16))),
                    _mm512_maskz_mov_epi32(static_cast<__mmask16>(high_mask), high_bit));
                const __m512i gathered = _mm512_i32gather_epi32(
                    index, static_cast<const void*>(kIq3sGrid), 4);
                // 64 magnitudes as two vectors of 32 words; the two 32-value
                // groups of this gather take the low and high nibble of the
                // gather's scale byte as (1 + 2 * nibble).
                const __m512i mag_lo = _mm512_cvtepu8_epi16(
                    _mm512_castsi512_si256(gathered));
                const __m512i mag_hi = _mm512_cvtepu8_epi16(
                    _mm512_extracti64x4_epi64(gathered, 1));
                std::uint8_t packed_scales = 0;
                std::memcpy(&packed_scales, base + 106 + gather, sizeof(packed_scales));
                const __m512i folded_lo = _mm512_mullo_epi16(
                    mag_lo, _mm512_set1_epi16(static_cast<short>(
                        1 + 2 * (packed_scales & 15))));
                const __m512i folded_hi = _mm512_mullo_epi16(
                    mag_hi, _mm512_set1_epi16(static_cast<short>(
                        1 + 2 * ((packed_scales >> 4) & 15))));
                // One sign bit per value: negate the folded weight where set.
                std::uint64_t sign_mask = 0;
                std::memcpy(&sign_mask, signs + gather * 8, sizeof(sign_mask));
                const __m512i signed_lo = _mm512_mask_sub_epi16(
                    folded_lo, static_cast<__mmask32>(sign_mask), zero, folded_lo);
                const __m512i signed_hi = _mm512_mask_sub_epi16(
                    folded_hi, static_cast<__mmask32>(sign_mask >> 32), zero, folded_hi);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64), signed_lo);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64 + 32), signed_hi);
            }
        }
    }
}

// --- IQ2_XS/IQ2_S/IQ2_XXS/IQ3_XXS direct folds -------------------------------
//
// Same contract as the IQ3_S fold above: exact integers in int16 with the
// block's float d over the format's power-of-two multiplier, feeding the
// shared int16 GEMM. Only the code extraction differs per format; the
// multipliers live in qwen_i16_fold_multiplier (8, 8, 8, 4).
//
// IQ2_XS (GGML type 17): 74 bytes per 256 values -> d(2), 16xuint16 grid
// index (9 bits) + sign selector (7 bits), 16 nibble scales (one per 16
// values). Grid magnitudes to 43: (2s+1) * grid <= 645.
void qwen_iq2xs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq2xsBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq2xsBlockBytes;
            scales[static_cast<std::size_t>(r) * blocks + block] =
                half_value(base) * 0.125f;
            // 64 values per gather: 8 entries covering 16-value groups
            // 4g..4g+3, each entry 8 magnitudes from one grid pattern.
            for (int gather = 0; gather < 4; ++gather) {
                __m128i entries = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(base + 2 + gather * 16));
                const __m512i indices = _mm512_cvtepu16_epi64(_mm_and_si128(
                    entries, _mm_set1_epi16(511)));
                const __m512i patterns = _mm512_i64gather_epi64(
                    indices, static_cast<const void*>(kIq2xsGrid), 8);
                const __m512i mag_lo = _mm512_cvtepu8_epi16(
                    _mm512_castsi512_si256(patterns));
                const __m512i mag_hi = _mm512_cvtepu8_epi16(
                    _mm512_extracti64x4_epi64(patterns, 1));
                // Sign selectors and scales stay scalar: 8 table lookups and
                // 4 nibbles per gather, against 64 vectorized magnitudes.
                alignas(16) std::uint16_t raw[8];
                _mm_storeu_si128(reinterpret_cast<__m128i*>(raw), entries);
                std::uint64_t sign_mask = 0;
                int group_scale[4];
                for (int k = 0; k < 8; ++k) {
                    const std::uint8_t signs =
                        kIq2xxsSigns[(raw[k] >> 9) & 127];
                    sign_mask |= static_cast<std::uint64_t>(signs) << (8 * k);
                    if ((k & 1) == 0) {
                        const int group = gather * 4 + k / 2;
                        const std::uint8_t byte = base[66 + (group >> 1)];
                        group_scale[k / 2] =
                            1 + 2 * ((byte >> (4 * (group & 1))) & 15);
                    }
                }
                // Halves take two 16-value groups each; blend the second
                // group's scale over the top 16 lanes of each half.
                __m512i folded_lo = _mm512_mullo_epi16(
                    mag_lo, _mm512_set1_epi16(
                                static_cast<short>(group_scale[0])));
                folded_lo = _mm512_mask_mullo_epi16(
                    folded_lo, 0xFFFF0000u, mag_lo, _mm512_set1_epi16(
                                                   static_cast<short>(
                                                       group_scale[1])));
                __m512i folded_hi = _mm512_mullo_epi16(
                    mag_hi, _mm512_set1_epi16(
                                static_cast<short>(group_scale[2])));
                folded_hi = _mm512_mask_mullo_epi16(
                    folded_hi, 0xFFFF0000u, mag_hi, _mm512_set1_epi16(
                                                   static_cast<short>(
                                                       group_scale[3])));
                folded_lo = _mm512_mask_sub_epi16(
                    folded_lo, static_cast<__mmask32>(sign_mask), zero,
                    folded_lo);
                folded_hi = _mm512_mask_sub_epi16(
                    folded_hi, static_cast<__mmask32>(sign_mask >> 32), zero,
                    folded_hi);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64),
                    folded_lo);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64 + 32),
                    folded_hi);
            }
        }
    }
}

// IQ2_S (GGML type 22): 82 bytes per 256 values -> d(2), 32 grid indices
// (one byte each, two high bits from qh), 32 literal sign bytes, 16 nibble
// scales (one per 16 values). Grid magnitudes to 43: (2s+1) * grid <= 645.
void qwen_iq2s_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq2sBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq2sBlockBytes;
            const auto* quants = base + 2;
            const auto* signs = base + 34;
            const auto* high = base + 66;
            const auto* scales_b = base + 74;
            scales[static_cast<std::size_t>(r) * blocks + block] =
                half_value(base) * 0.125f;
            // 64 values per gather: 8 indices covering 16-value groups
            // 4g..4g+3, each index 8 magnitudes from one grid pattern.
            for (int gather = 0; gather < 4; ++gather) {
                // Two high bits per index from the matching qh bits. Byte
                // 2g covers indices 0-3, byte 2g+1 covers 4-7, so one u16
                // broadcast with lane counts 0,2,..,14 selects both. Only
                // the low 8 lanes carry indices; the gather takes 256 bits.
                const __m128i qs8 = _mm_loadu_si64(quants + gather * 8);
                std::uint16_t qh_pair = 0;
                std::memcpy(&qh_pair, high + gather * 2, sizeof(qh_pair));
                const __m256i index = _mm256_or_si256(
                    _mm256_cvtepu8_epi32(qs8),
                    _mm256_slli_epi32(
                        _mm256_and_si256(
                            _mm256_srlv_epi32(
                                _mm256_set1_epi32(
                                    static_cast<int>(qh_pair)),
                                _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12,
                                                  14)),
                            _mm256_set1_epi32(3)),
                        8));
                const __m512i patterns = _mm512_i32gather_epi64(
                    index,
                    static_cast<const void*>(kIq2sGrid), 8);
                const __m512i mag_lo = _mm512_cvtepu8_epi16(
                    _mm512_castsi512_si256(patterns));
                const __m512i mag_hi = _mm512_cvtepu8_epi16(
                    _mm512_extracti64x4_epi64(patterns, 1));
                std::uint64_t sign_mask = 0;
                std::memcpy(&sign_mask, signs + gather * 8, sizeof(sign_mask));
                int group_scale[4];
                for (int k = 0; k < 4; ++k) {
                    const int group = gather * 4 + k;
                    group_scale[k] =
                        1 + 2 * ((scales_b[group >> 1] >> (4 * (group & 1))) & 15);
                }
                __m512i folded_lo = _mm512_mullo_epi16(
                    mag_lo, _mm512_set1_epi16(
                                static_cast<short>(group_scale[0])));
                folded_lo = _mm512_mask_mullo_epi16(
                    folded_lo, 0xFFFF0000u, mag_lo, _mm512_set1_epi16(
                                                   static_cast<short>(
                                                       group_scale[1])));
                __m512i folded_hi = _mm512_mullo_epi16(
                    mag_hi, _mm512_set1_epi16(
                                static_cast<short>(group_scale[2])));
                folded_hi = _mm512_mask_mullo_epi16(
                    folded_hi, 0xFFFF0000u, mag_hi, _mm512_set1_epi16(
                                                   static_cast<short>(
                                                       group_scale[3])));
                folded_lo = _mm512_mask_sub_epi16(
                    folded_lo, static_cast<__mmask32>(sign_mask), zero,
                    folded_lo);
                folded_hi = _mm512_mask_sub_epi16(
                    folded_hi, static_cast<__mmask32>(sign_mask >> 32), zero,
                    folded_hi);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64),
                    folded_lo);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + gather * 64 + 32),
                    folded_hi);
            }
        }
    }
}

// IQ2_XXS (GGML type 16): 66 bytes per 256 values -> d(2), 8x(uint32 grid
// indices + uint32 signs-and-scale). Each 32-value group holds four 8-bit
// indices into the 256-entry grid of 8-value patterns, four 7-bit sign
// selectors and one 4-bit scale. Grid magnitudes to 43.
void qwen_iq2xxs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq2xxsBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq2xxsBlockBytes;
            scales[static_cast<std::size_t>(r) * blocks + block] =
                half_value(base) * 0.125f;
            // One 32-value group at a time: 4 scalar pattern lookups (the
            // entries are 8 bytes apart, past what one gather covers
            // cheaply), then a full-width scale and negate over the 32.
            for (int group = 0; group < 8; ++group) {
                std::uint32_t low = 0, high = 0;
                std::memcpy(&low, base + 2 + group * 8, sizeof(low));
                std::memcpy(&high, base + 2 + group * 8 + 4, sizeof(high));
                alignas(32) std::uint8_t mags[32];
                std::uint32_t sign_bits = 0;
                for (int quad = 0; quad < 4; ++quad) {
                    std::memcpy(mags + quad * 8,
                                kIq2xxsGrid[(low >> (8 * quad)) & 255],
                                sizeof(std::uint64_t));
                    sign_bits |= static_cast<std::uint32_t>(
                                     kIq2xxsSigns[(high >> (7 * quad)) & 127])
                                 << (8 * quad);
                }
                __m512i folded = _mm512_cvtepu8_epi16(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(mags)));
                folded = _mm512_mullo_epi16(
                    folded, _mm512_set1_epi16(static_cast<short>(
                                1 + 2 * ((high >> 28) & 15))));
                folded = _mm512_mask_sub_epi16(
                    folded, static_cast<__mmask32>(sign_bits), zero, folded);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + group * 32),
                    folded);
            }
        }
    }
}

// IQ3_XXS (GGML type 18): 98 bytes per 256 values -> d(2), 64 index bytes
// (two per 8-output quad), 8xuint32 scale-and-signs. Grid entries are four
// values wide (magnitudes to 62): (2s+1) * grid <= 930.
void qwen_iq3xxs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq3xxsBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq3xxsBlockBytes;
            const auto* quants = base + 2;
            scales[static_cast<std::size_t>(r) * blocks + block] =
                half_value(base) * 0.25f;
            // 64 values per pair: 16 indices covering two 32-value groups.
            // The low 32 magnitudes are group 2p (scale aux0), the high 32
            // group 2p+1 (scale aux1): one scale per half, no blending.
            for (int pair = 0; pair < 4; ++pair) {
                const __m128i index_bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + pair * 16));
                const __m512i patterns = _mm512_i32gather_epi32(
                    _mm512_cvtepu8_epi32(index_bytes),
                    static_cast<const void*>(kIq3xxsGrid), 4);
                const __m512i mag_lo = _mm512_cvtepu8_epi16(
                    _mm512_castsi512_si256(patterns));
                const __m512i mag_hi = _mm512_cvtepu8_epi16(
                    _mm512_extracti64x4_epi64(patterns, 1));
                const int group0 = pair * 2;
                std::uint32_t aux0 = 0, aux1 = 0;
                std::memcpy(&aux0, base + 2 + 64 + group0 * 4, sizeof(aux0));
                std::memcpy(&aux1, base + 2 + 64 + (group0 + 1) * 4,
                            sizeof(aux1));
                __m512i folded_lo = _mm512_mullo_epi16(
                    mag_lo, _mm512_set1_epi16(static_cast<short>(
                                1 + 2 * ((aux0 >> 28) & 15))));
                __m512i folded_hi = _mm512_mullo_epi16(
                    mag_hi, _mm512_set1_epi16(static_cast<short>(
                                1 + 2 * ((aux1 >> 28) & 15))));
                // Signs stay scalar: 8 selectors per pair against 64
                // vectorized magnitudes; quads 0-3 address group 2p,
                // quads 4-7 group 2p+1.
                std::uint64_t sign_mask = 0;
                for (int q = 0; q < 8; ++q) {
                    const std::uint32_t aux = (q < 4) ? aux0 : aux1;
                    const std::uint8_t signs = kIq2xxsSigns[
                        (aux >> (7 * (q & 3))) & 127];
                    sign_mask |= static_cast<std::uint64_t>(signs) << (8 * q);
                }
                folded_lo = _mm512_mask_sub_epi16(
                    folded_lo, static_cast<__mmask32>(sign_mask), zero,
                    folded_lo);
                folded_hi = _mm512_mask_sub_epi16(
                    folded_hi, static_cast<__mmask32>(sign_mask >> 32), zero,
                    folded_hi);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + pair * 64),
                    folded_lo);
                _mm512_storeu_si512(
                    static_cast<void*>(row_out + block * 256 + pair * 64 + 32),
                    folded_hi);
            }
        }
    }
}

// IQ4_XS (GGML type 23): d * (s-32) * kIq4nlValues[code]. The integer
// (s-32)*grid fits int16 (|s|<=32, |grid|<=113); block scale is d
// (multiplier 1). The UD-IQ4_XS mix promotes one gate/up stack to it -- without
// this fold that layer stayed on dequant-then-i16 while its IQ3_S siblings
// took the direct path.
void qwen_iq4xs_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m128i levels =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    const __m128i low_nibble = _mm_set1_epi8(15);
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kIq4xsBlockBytes;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kIq4xsBlockBytes;
            std::uint16_t scales_high = 0;
            std::memcpy(&scales_high, base + 2, 2);
            scales[static_cast<std::size_t>(r) * blocks + block] = half_value(base);
            for (int sub = 0; sub < 8; ++sub) {
                const int low = (base[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15;
                const int scale =
                    (low | (((scales_high >> (2 * sub)) & 3) << 4)) - 32;
                const __m128i quants = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(base + 8 + sub * 16));
                const __m128i first =
                    _mm_shuffle_epi8(levels, _mm_and_si128(quants, low_nibble));
                const __m128i second = _mm_shuffle_epi8(
                    levels, _mm_and_si128(_mm_srli_epi16(quants, 4), low_nibble));
                const __m256i scale_v = _mm256_set1_epi16(static_cast<short>(scale));
                const __m256i codes_lo = _mm256_mullo_epi16(
                    _mm256_cvtepi8_epi16(first), scale_v);
                const __m256i codes_hi = _mm256_mullo_epi16(
                    _mm256_cvtepi8_epi16(second), scale_v);
                std::int16_t* out = row_out + block * 256 + sub * 32;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), codes_lo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), codes_hi);
            }
        }
    }
}

// Q6_K (GGML type 14): 210 bytes per 256 values -> ql[128] low nibbles,
// qh[64] two high bits each, scales[16] int8 (one per 16 values), d (f16,
// last). value = d * scale * (q - 32) with q 6-bit, as ggml's
// dequantize_row_q6_K. The integer scale * (q - 32) is at most 128 * 32 = 4096
// in magnitude, so sixteen products of 4096 * 16383 = 1.07e9 per dpwssd lane
// stay under 2^31 (the overflow note below); block scale d, multiplier 1.
// Without it Q6_K expert stacks -- every down projection and most gate/up in
// the unsloth UD-Q6_K qwen4exp -- took dequant-to-f32 then the f32 GEMM.
void qwen_q6k_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales
) {
    const int blocks = elements / 256;
    const __m256i low_nibble = _mm256_set1_epi8(15);
    const __m256i two_bits = _mm256_set1_epi8(3);
    const __m512i bias = _mm512_set1_epi16(32);
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kQ6KBlockSize;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kQ6KBlockSize;
            const auto* sc = reinterpret_cast<const std::int8_t*>(base + 192);
            scales[static_cast<std::size_t>(r) * blocks + block] = half_value(base + 208);
            for (int half = 0; half < 2; ++half) {
                const __m256i low0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(base + half * 64));
                const __m256i low1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(base + half * 64 + 32));
                const __m256i high = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(base + 128 + half * 32));
                // Byte lanes; the 16-bit shifts are masked back to each byte.
                auto high_bits = [&](int shift) {
                    return _mm256_slli_epi16(_mm256_and_si256(
                        _mm256_srli_epi16(high, shift), two_bits), 4);
                };
                const __m256i quants[4] = {
                    _mm256_or_si256(_mm256_and_si256(low0, low_nibble), high_bits(0)),
                    _mm256_or_si256(_mm256_and_si256(low1, low_nibble), high_bits(2)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low0, 4), low_nibble),
                                    high_bits(4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low1, 4), low_nibble),
                                    high_bits(6)),
                };
                for (int lane = 0; lane < 4; ++lane) {
                    // Values l (0..31) of this lane take scale is + 2*lane,
                    // is = l / 16: the first 16 one scale, the next 16 the next.
                    const int index = half * 8 + lane * 2;
                    const __m512i scale_v = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_set1_epi16(sc[index])),
                        _mm256_set1_epi16(sc[index + 1]), 1);
                    const __m512i codes = _mm512_mullo_epi16(
                        _mm512_sub_epi16(_mm512_cvtepu8_epi16(quants[lane]), bias), scale_v);
                    _mm512_storeu_si512(static_cast<void*>(
                        row_out + block * 256 + half * 128 + lane * 32), codes);
                }
            }
        }
    }
}

// Q5_K (GGML type 13): 176 bytes per 256 values -> d, dmin (f16), scales[12]
// (6-bit scale and min per 32 values, packed as Q4_K's), qh[32] (one high bit
// per value per 64-value group), qs[128] low nibbles. value = d * sc * q -
// dmin * m, q 5-bit. The integer sc * q (at most 63 * 31 = 1953) folds into
// int16 with block scale d; the dmin * m offsets cannot ride the same scale,
// so they are returned per 32 values (`mins`, elements / 32 per row) and
// subtracted after the GEMM against the activations' per-32 sums
// (qwen_i16_sums32_vnni512, qwen_q5k_min_correction_vnni512).
void qwen_q5k_fold_rows_vnni512(
    const std::uint8_t* packed, int elements, std::uint64_t row0, int rows,
    std::int16_t* weights, float* scales, float* mins
) {
    const int blocks = elements / 256;
    const __m256i low_nibble = _mm256_set1_epi8(15);
    const __m256i one_bit = _mm256_set1_epi8(1);
    for (int r = 0; r < rows; ++r) {
        const auto* row_data =
            packed + (row0 + static_cast<std::uint64_t>(r)) *
                         static_cast<std::uint64_t>(blocks) * kQ5KBlockSize;
        std::int16_t* row_out = weights + static_cast<std::size_t>(r) * elements;
        float* row_mins = mins + static_cast<std::size_t>(r) * (elements / 32);
        for (int block = 0; block < blocks; ++block) {
            const auto* base = row_data + block * kQ5KBlockSize;
            const float d = half_value(base);
            const float dmin = half_value(base + 2);
            scales[static_cast<std::size_t>(r) * blocks + block] = d;
            const __m256i high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(base + 16));
            for (int group = 0; group < 4; ++group) {
                const __m256i low = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(base + 48 + group * 32));
                // Byte lanes; each 16-bit shift is masked back to one bit of
                // its own byte (shift counts stay under 8).
                auto bit = [&](int shift) {
                    return _mm256_slli_epi16(_mm256_and_si256(
                        _mm256_srli_epi16(high, shift), one_bit), 4);
                };
                const __m256i quants[2] = {
                    _mm256_or_si256(_mm256_and_si256(low, low_nibble), bit(2 * group)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low, 4), low_nibble),
                                    bit(2 * group + 1)),
                };
                for (int sub = 0; sub < 2; ++sub) {
                    int scale = 0, minimum = 0;
                    qwen_k4_scale_min(base + 4, group * 2 + sub, &scale, &minimum);
                    row_mins[block * 8 + group * 2 + sub] = dmin * static_cast<float>(minimum);
                    const __m512i codes = _mm512_mullo_epi16(
                        _mm512_cvtepu8_epi16(quants[sub]),
                        _mm512_set1_epi16(static_cast<short>(scale)));
                    _mm512_storeu_si512(static_cast<void*>(
                        row_out + block * 256 + group * 64 + sub * 32), codes);
                }
            }
        }
    }
}

// Per-32 sums of a 14-bit activation row (qwen_quantize_i16_k256_vnni512's
// output) in float: sum(int16) * the 256-block's scale, elements / 32 values.
void qwen_i16_sums32_vnni512(
    const std::int16_t* activations, const float* block_scales, int elements, float* sums
) {
    for (int group = 0; group < elements / 32; ++group) {
        const __m512i values = _mm512_cvtepi16_epi32(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(activations + group * 32)));
        const __m512i upper = _mm512_cvtepi16_epi32(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(activations + group * 32 + 16)));
        const int total = _mm512_reduce_add_epi32(_mm512_add_epi32(values, upper));
        sums[group] = static_cast<float>(total) * block_scales[group / 8];
    }
}

// out[r * count + t] -= dot(mins row r, sums of token t), elements / 32 long.
void qwen_q5k_min_correction_vnni512(
    const float* mins, int rows, const float* const* sums, int count, int elements,
    float* out
) {
    const int groups = elements / 32;
    for (int r = 0; r < rows; ++r) {
        const float* row = mins + static_cast<std::size_t>(r) * groups;
        for (int t = 0; t < count; ++t) {
            __m512 acc = _mm512_setzero_ps();
            int g = 0;
            for (; g + 16 <= groups; g += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row + g),
                                      _mm512_loadu_ps(sums[t] + g), acc);
            float total = _mm512_reduce_add_ps(acc);
            for (; g < groups; ++g) total += row[g] * sums[t][g];
            out[static_cast<std::size_t>(r) * count + t] -= total;
        }
    }
}

// ---------------------------------------------------------------------------
// int16 rows path for the prefill expert sweep: exact weights, 14-bit
// activations, dpwssd.
//
// Every IQ codebook value is one float per 256-block times a small integer:
// IQ2_XXS/XS/S are d/8 * (2s+1) * grid (grid <= 43, s a 4-bit group scale),
// IQ3_XXS is d/4 * (2s+1) * grid (grid <= 62), IQ3_S is d * (1+2s) * grid,
// IQ1_S is d/8 * (2s+1) * (8w +- 1), IQ4_XS is d * (s-32) * grid. None of
// those integers exceeds 3937, so an int16 holds the weight exactly and the
// only rounding in the whole product is the activation's, which at 14 bits
// per 256-block is ~1/128 of a Q8 step. The folds below recover the integer
// from the float decoder's output (relative error ~3e-7 on integers under
// 4000, so round-to-nearest is exact); the block scale is d over the format's
// power-of-two.
//
// Overflow: a dpwssd lane sums two products, eight instructions per 256
// block, sixteen products of at most 3937 * 16383 = 1.03e9 < 2^31. The int32
// is converted once per block, where the activation scale changes anyway.
// ---------------------------------------------------------------------------

void qwen_quantize_i16_k256_vnni512(
    const float* input, int elements, std::int16_t* output, float* scales
) {
    const __m512i magnitude_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i minimum = _mm512_set1_epi32(-16383);
    const __m512i limit = _mm512_set1_epi32(16383);
    for (int block = 0; block < elements / 256; ++block) {
        const float* values = input + block * 256;
        __m512 maximum = _mm512_setzero_ps();
        for (int index = 0; index < 256; index += 16)
            maximum = _mm512_max_ps(
                maximum, _mm512_castsi512_ps(_mm512_and_si512(
                    magnitude_mask, _mm512_castps_si512(_mm512_loadu_ps(values + index)))));
        const float max_value = _mm512_reduce_max_ps(maximum);
        std::int16_t* out = output + block * 256;
        if (max_value == 0.0f) {
            scales[block] = 0.0f;
            std::memset(out, 0, 256 * sizeof(std::int16_t));
            continue;
        }
        const float scale = max_value / 16383.0f;
        scales[block] = scale;
        const __m512 inverse = _mm512_set1_ps(1.0f / scale);
        for (int index = 0; index < 256; index += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(values + index), inverse));
            q = _mm512_min_epi32(limit, _mm512_max_epi32(minimum, q));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + index), _mm512_cvtepi32_epi16(q));
        }
    }
}

void qwen_fold_rows_i16_vnni512(
    const float* rows_f32, const float* block_inverse, int rows, int elements,
    std::int16_t* out
) {
    const int blocks = elements / 256;
    for (int r = 0; r < rows; ++r) {
        const float* row = rows_f32 + static_cast<std::size_t>(r) * elements;
        std::int16_t* row_out = out + static_cast<std::size_t>(r) * elements;
        for (int block = 0; block < blocks; ++block) {
            const __m512 inverse = _mm512_set1_ps(block_inverse[r * blocks + block]);
            const float* values = row + block * 256;
            std::int16_t* dst = row_out + block * 256;
            for (int index = 0; index < 256; index += 16) {
                const __m512i q = _mm512_cvtps_epi32(
                    _mm512_mul_ps(_mm512_loadu_ps(values + index), inverse));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index), _mm512_cvtepi32_epi16(q));
            }
        }
    }
}

namespace {

template <int kTile>
void i16_gemm_k256_tile(
    const std::int16_t* row, const float* row_scales, int blocks,
    const std::int16_t* const* activations, const float* const* activation_scales, float* out
) {
    __m512 acc[kTile];
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
    for (int t = 0; t < kTile; ++t) acc[t] = _mm512_setzero_ps();
    for (int block = 0; block < blocks; ++block) {
        const std::int16_t* w = row + block * 256;
        __m512i wv[8];
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int k = 0; k < 8; ++k)
            wv[k] = _mm512_loadu_si512(static_cast<const void*>(w + k * 32));
        const float row_scale = row_scales[block];
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int t = 0; t < kTile; ++t) {
            const std::int16_t* x = activations[t] + block * 256;
            __m512i a = _mm512_setzero_si512();
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int k = 0; k < 8; ++k)
                a = _mm512_dpwssd_epi32(
                    a, _mm512_loadu_si512(static_cast<const void*>(x + k * 32)), wv[k]);
            acc[t] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(a),
                _mm512_set1_ps(row_scale * activation_scales[t][block]), acc[t]);
        }
    }
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
    for (int t = 0; t < kTile; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

// Four rows by two tokens. The per-row tile above streams every activation
// from L2 once per row -- the same traffic pattern as the f32 GEMM, which is
// why both sit at ~85 GMAC/s at the sweep's token counts while an
// L1-resident run of the int16 kernel does 184. Blocking over the task's four
// rows reads each activation once per task; the rows' weights (20 KB) stay
// in L1 and are re-read per token pair, which L1 bandwidth covers. Eight
// int32 and eight float accumulators plus six operands fit the 32 zmm.
void i16_gemm_k256_rows4(
    const std::int16_t* const rows[4], const float* const row_scales[4], int blocks,
    const std::int16_t* const activations[2], const float* const activation_scales[2],
    float* const out[4]
) {
    __m512 acc[4][2];
    for (int r = 0; r < 4; ++r) for (int t = 0; t < 2; ++t) acc[r][t] = _mm512_setzero_ps();
    for (int block = 0; block < blocks; ++block) {
        __m512i sum[4][2];
        for (int r = 0; r < 4; ++r) for (int t = 0; t < 2; ++t) sum[r][t] = _mm512_setzero_si512();
        const std::int16_t* x0 = activations[0] + block * 256;
        const std::int16_t* x1 = activations[1] + block * 256;
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int k = 0; k < 8; ++k) {
            const __m512i a0 = _mm512_loadu_si512(static_cast<const void*>(x0 + k * 32));
            const __m512i a1 = _mm512_loadu_si512(static_cast<const void*>(x1 + k * 32));
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (int r = 0; r < 4; ++r) {
                const __m512i w = _mm512_loadu_si512(
                    static_cast<const void*>(rows[r] + block * 256 + k * 32));
                sum[r][0] = _mm512_dpwssd_epi32(sum[r][0], a0, w);
                sum[r][1] = _mm512_dpwssd_epi32(sum[r][1], a1, w);
            }
        }
        for (int r = 0; r < 4; ++r) {
            const float row_scale = row_scales[r][block];
            acc[r][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[r][0]),
                                        _mm512_set1_ps(row_scale * activation_scales[0][block]), acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[r][1]),
                                        _mm512_set1_ps(row_scale * activation_scales[1][block]), acc[r][1]);
        }
    }
    for (int r = 0; r < 4; ++r) {
        out[r][0] = _mm512_reduce_add_ps(acc[r][0]);
        out[r][1] = _mm512_reduce_add_ps(acc[r][1]);
    }
}

}  // namespace

void qwen_i16_gemm_k256_vnni512(
    const std::int16_t* weights, const float* scales, int rows,
    const std::int16_t* const* activations, const float* const* activation_scales, int count,
    int elements, float* out
) {
    const int blocks = elements / 256;
    if (rows % 4 == 0) {
        for (int r0 = 0; r0 < rows; r0 += 4) {
            const std::int16_t* const row_ptrs[4] = {
                weights + static_cast<std::size_t>(r0) * elements,
                weights + static_cast<std::size_t>(r0 + 1) * elements,
                weights + static_cast<std::size_t>(r0 + 2) * elements,
                weights + static_cast<std::size_t>(r0 + 3) * elements};
            const float* const scale_ptrs[4] = {
                scales + static_cast<std::size_t>(r0) * blocks, scales + static_cast<std::size_t>(r0 + 1) * blocks,
                scales + static_cast<std::size_t>(r0 + 2) * blocks, scales + static_cast<std::size_t>(r0 + 3) * blocks};
            float* const base = out + static_cast<std::size_t>(r0) * count;
            int t = 0;
            for (; t + 2 <= count; t += 2) {
                float* const outs[4] = {
                    base + t, base + count + t, base + 2 * count + t, base + 3 * count + t};
                i16_gemm_k256_rows4(row_ptrs, scale_ptrs, blocks, activations + t,
                                    activation_scales + t, outs);
            }
            for (; t < count; ++t)
                for (int r = 0; r < 4; ++r)
                    i16_gemm_k256_tile<1>(row_ptrs[r], scale_ptrs[r], blocks, activations + t,
                                          activation_scales + t, base + static_cast<std::size_t>(r) * count + t);
        }
        return;
    }
    for (int r = 0; r < rows; ++r) {
        const std::int16_t* row = weights + static_cast<std::size_t>(r) * elements;
        const float* row_scales = scales + static_cast<std::size_t>(r) * blocks;
        float* row_out = out + static_cast<std::size_t>(r) * count;
        int t = 0;
        for (; t + 8 <= count; t += 8)
            i16_gemm_k256_tile<8>(row, row_scales, blocks, activations + t,
                                  activation_scales + t, row_out + t);
        for (; t + 4 <= count; t += 4)
            i16_gemm_k256_tile<4>(row, row_scales, blocks, activations + t,
                                  activation_scales + t, row_out + t);
        for (; t < count; ++t)
            i16_gemm_k256_tile<1>(row, row_scales, blocks, activations + t,
                                  activation_scales + t, row_out + t);
    }
}

// IQ2_XXS / IQ2_S rows against 1-4 tokens' Q8_K activations. Each 64-value
// chunk is decoded once -- unsigned grid magnitudes, the sign mask, and the
// integer group scale of every dword lane -- and dotted with every token: the
// float dot decoded the row again per token, which left these gate/up stacks
// compute-bound (IQ2_S at ~36 GB/s for one token, half that for two).
// Accumulation is exact int32, so a token's result does not depend on how
// many tokens share the call.
namespace {

// dword lane i of a 64-value chunk holds values 4i..4i+3: IQ2_S scales every
// 16 values (four lanes), IQ2_XXS every 32 (eight, kScaleLanes above).
alignas(64) constexpr std::int32_t kQuarterLanes[16] = {
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};

struct Iq2Chunk {
    __m512i magnitudes;
    __mmask64 signs;
    __m512i scales;
};

inline Iq2Chunk iq2xxs_chunk(const std::uint8_t* base, const __m512i& block_scales, int pair) {
    std::uint32_t low0 = 0, high0 = 0, low1 = 0, high1 = 0;
    std::memcpy(&low0, base + 2 + (2 * pair) * 8, sizeof(low0));
    std::memcpy(&high0, base + 2 + (2 * pair) * 8 + 4, sizeof(high0));
    std::memcpy(&low1, base + 2 + (2 * pair + 1) * 8, sizeof(low1));
    std::memcpy(&high1, base + 2 + (2 * pair + 1) * 8 + 4, sizeof(high1));
    const std::uint64_t indices =
        static_cast<std::uint64_t>(low0) | (static_cast<std::uint64_t>(low1) << 32);
    const __m256i index = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(indices)));
    const std::uint64_t sign_mask =
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 0) & 127]) << 0) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 7) & 127]) << 8) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 14) & 127]) << 16) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high0 >> 21) & 127]) << 24) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 0) & 127]) << 32) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 7) & 127]) << 40) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 14) & 127]) << 48) |
        (static_cast<std::uint64_t>(kIq2xxsSigns[(high1 >> 21) & 127]) << 56);
    return {_mm512_i32gather_epi64(index, static_cast<const void*>(kIq2xxsGrid), 8),
            static_cast<__mmask64>(sign_mask),
            _mm512_permutexvar_epi32(scale_lane_select(pair), block_scales)};
}

inline __m512i iq2xxs_block_scales(const std::uint8_t* base) {
    alignas(32) std::int32_t group_scales[8];
    for (int g = 0; g < 8; ++g) {
        std::uint32_t high = 0;
        std::memcpy(&high, base + 2 + g * 8 + 4, sizeof(high));
        group_scales[g] = static_cast<std::int32_t>(1 + 2 * ((high >> 28) & 15));
    }
    return _mm512_castsi256_si512(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(group_scales)));
}

inline Iq2Chunk iq2s_chunk(const std::uint8_t* base, int gather) {
    const auto* quants = base + 2;
    const auto* signs = base + 34;
    const auto* high = base + 66;
    const auto* scales = base + 74;
    std::uint16_t qh_pair = 0;
    std::memcpy(&qh_pair, high + gather * 2, sizeof(qh_pair));
    const __m256i index = _mm256_or_si256(
        _mm256_cvtepu8_epi32(_mm_loadu_si64(quants + gather * 8)),
        _mm256_slli_epi32(
            _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(qh_pair)),
                                  _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                _mm256_set1_epi32(3)),
            8));
    std::uint64_t sign_mask = 0;
    std::memcpy(&sign_mask, signs + gather * 8, sizeof(sign_mask));
    // Groups 4*gather .. 4*gather+3 sit in scales[2*gather] and [2*gather+1].
    const int s0 = scales[2 * gather], s1 = scales[2 * gather + 1];
    const __m128i quarter_scales = _mm_setr_epi32(
        1 + 2 * (s0 & 15), 1 + 2 * (s0 >> 4), 1 + 2 * (s1 & 15), 1 + 2 * (s1 >> 4));
    return {_mm512_i32gather_epi64(index, static_cast<const void*>(kIq2sGrid), 8),
            static_cast<__mmask64>(sign_mask),
            _mm512_permutexvar_epi32(
                _mm512_load_si512(static_cast<const void*>(kQuarterLanes)),
                _mm512_castsi128_si512(quarter_scales))};
}

template <int Tokens, bool Xxs>
void iq2_dot_q8_k_tokens(
    const std::uint8_t* packed, const QwenQ8KBlock* const* inputs, int elements,
    std::uint64_t row, float* out
) {
    const int blocks = elements / 256;
    const std::uint32_t block_bytes = Xxs ? kIq2xxsBlockBytes : kIq2sBlockBytes;
    const auto* row_data = packed + row * static_cast<std::uint64_t>(blocks) * block_bytes;
    const __m512i zero = _mm512_setzero_si512();
    float result[Tokens] = {};
    for (int block = 0; block < blocks; ++block) {
        const auto* base = row_data + block * block_bytes;
        const __m512i block_scales = Xxs ? iq2xxs_block_scales(base) : zero;
        __m512i accumulator[Tokens];
        for (int t = 0; t < Tokens; ++t) accumulator[t] = zero;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const Iq2Chunk c = Xxs ? iq2xxs_chunk(base, block_scales, chunk) : iq2s_chunk(base, chunk);
            for (int t = 0; t < Tokens; ++t) {
                const __m512i activation = _mm512_loadu_si512(
                    static_cast<const void*>(inputs[t][block].values + chunk * 64));
                const __m512i signed_activation =
                    _mm512_mask_sub_epi8(activation, c.signs, zero, activation);
                accumulator[t] = _mm512_add_epi32(
                    accumulator[t],
                    _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, c.magnitudes, signed_activation),
                                       c.scales));
            }
        }
        // Both formats carry d * (1 + 2 * scale) / 8 per group.
        for (int t = 0; t < Tokens; ++t)
            result[t] += half_value(base) * 0.125f * inputs[t][block].scale *
                static_cast<float>(_mm512_reduce_add_epi32(accumulator[t]));
    }
    for (int t = 0; t < Tokens; ++t) out[t] = result[t];
}

template <bool Xxs>
void iq2_dot_q8_k_dispatch(
    const std::uint8_t* packed, const QwenQ8KBlock* const* inputs, int tokens, int elements,
    std::uint64_t row, float* out
) {
    switch (tokens) {
        case 1: iq2_dot_q8_k_tokens<1, Xxs>(packed, inputs, elements, row, out); break;
        case 2: iq2_dot_q8_k_tokens<2, Xxs>(packed, inputs, elements, row, out); break;
        case 3: iq2_dot_q8_k_tokens<3, Xxs>(packed, inputs, elements, row, out); break;
        default: iq2_dot_q8_k_tokens<4, Xxs>(packed, inputs, elements, row, out); break;
    }
}

}  // namespace

void qwen_iq2_dot_q8_k_vnni512_tokens(
    std::uint32_t type, const std::uint8_t* packed, const QwenQ8KBlock* const* inputs,
    int tokens, int elements, std::uint64_t row, float* out
) {
    if (type == 16) iq2_dot_q8_k_dispatch<true>(packed, inputs, tokens, elements, row, out);
    else iq2_dot_q8_k_dispatch<false>(packed, inputs, tokens, elements, row, out);
}

float qwen_iq2xxs_dot_q8_k_tokens1_vnni512(
    const std::uint8_t* packed, const QwenQ8KBlock* input, int elements, std::uint64_t row
) {
    float out = 0.0f;
    iq2_dot_q8_k_tokens<1, true>(packed, &input, elements, row, &out);
    return out;
}

float qwen_iq2s_dot_q8_k_vnni512(
    const std::uint8_t* packed, const QwenQ8KBlock* input, int elements, std::uint64_t row
) {
    float out = 0.0f;
    iq2_dot_q8_k_tokens<1, false>(packed, &input, elements, row, &out);
    return out;
}
