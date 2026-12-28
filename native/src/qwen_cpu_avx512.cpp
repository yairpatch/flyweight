#include "qwen_cpu_kernel.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <immintrin.h>
#include <limits>

#include "qwen_kquant.h"

namespace {

float half_value(const std::uint8_t* pointer) {
    std::uint16_t bits;
    std::memcpy(&bits, pointer, sizeof(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

__m512 bytes_to_float(__m128i values) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(values));
}

float ue4m3_value(std::uint8_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
    const std::uint32_t exponent = (bits >> 3) & 0x0fu;
    const std::uint32_t mantissa = bits & 7u;
    if (exponent == 0) {
        const float value = static_cast<float>(mantissa) * (1.0f / 512.0f);
        return (bits & 0x80u) ? -value : value;
    }
    std::uint32_t widened = sign | ((exponent + 120u) << 23)
        | (mantissa << 20);
    if (exponent == 15 && mantissa == 7) widened = sign | 0x7fc00000u;
    float value;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

__m128i nvfp4_codes(const std::uint8_t* packed) {
    const __m128i lut = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    );
    const __m128i bytes = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(packed));
    const __m128i low = _mm_shuffle_epi8(
        lut, _mm_and_si128(bytes, _mm_set1_epi8(15)));
    const __m128i high = _mm_shuffle_epi8(
        lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(15)));
    return _mm_unpacklo_epi64(low, high);
}

__m512 nvfp4_weights(const std::uint8_t* base, int sub) {
    const __m128i codes = nvfp4_codes(base + 4 + sub * 8);
    const __m512 factor = _mm512_set1_ps(ue4m3_value(base[sub]) * 0.5f);
    return _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(codes)), factor);
}

template<int Tokens>
void nvfp4_dot_multi(
    const std::uint8_t* row_data, const float* const* inputs,
    int elements, float* outputs
) {
    __m512 sums[Tokens];
    for (auto& sum : sums) sum = _mm512_setzero_ps();
    for (int block = 0; block < elements / 64; ++block) {
        const auto* base = row_data + block * 36;
        for (int sub = 0; sub < 4; ++sub) {
            const __m512 weights = nvfp4_weights(base, sub);
            const int offset = block * 64 + sub * 16;
            for (int token = 0; token < Tokens; ++token)
                sums[token] = _mm512_fmadd_ps(
                    weights, _mm512_loadu_ps(inputs[token] + offset),
                    sums[token]);
        }
    }
    for (int token = 0; token < Tokens; ++token)
        outputs[token] = _mm512_reduce_add_ps(sums[token]);
}

// Half of every E4M3 scale (ue4m3_value): the codes below are the weights
// times two. Built by the compiler: an initializer running at load time would
// be AVX-512 code on machines that only load this file.
constexpr std::array<float, 256> kNvfp4HalfScale = [] {
    std::array<float, 256> table{};
    for (int bits = 0; bits < 256; ++bits) {
        const int exponent = (bits >> 3) & 15, mantissa = bits & 7;
        float value = exponent ? 1.0f + mantissa / 8.0f : mantissa / 8.0f;
        for (int power = exponent ? exponent : 1; power < 7; ++power) value *= 0.5f;
        for (int power = 7; power < exponent; ++power) value *= 2.0f;
        if (exponent == 15 && mantissa == 7)
            value = std::numeric_limits<float>::quiet_NaN();
        table[static_cast<std::size_t>(bits)] = (bits & 0x80 ? -value : value) * 0.5f;
    }
    return table;
}();

// The decode experts' row dot, a block (64 weights) at a time: the nibbles
// index a float table directly, the scales come from a table rather than
// scalar bit surgery, and each sub-block has its own accumulator. Streaming
// experts from DRAM on a 9955HX (15 threads) it runs within 4% of a plain
// read of the same bytes; the AVX2 kernel took 14-18% longer than that read.
//
// `Words` inputs share the decode, each with accumulators of its own, so every
// one gets the bits it would alone. That is what nvfp4_dot_multi above gives
// up: one accumulator an input, for the prefill's wide batches.
template<int Words>
void nvfp4_dot_words(
    const std::uint8_t* row_data, const float* const* inputs, int elements, float* outputs
) {
    const __m512 lut = _mm512_setr_ps(
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f);
    // A sub-block's 8 bytes hold elements 0-7 in the low nibbles and 8-15 in
    // the high ones: each goes to both halves of a lane, the second shifted.
    const __m512i spread = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i nibble = _mm512_set1_epi8(15);
    __m512 sums[Words][4];
    for (auto& word : sums)
        for (auto& sum : word) sum = _mm512_setzero_ps();
    for (int block = 0; block < elements / 64; ++block) {
        const auto* base = row_data + block * 36;
        // An expert is three arrays split over the cores, so a member reads runs
        // of some 40 KiB, too short for the hardware prefetcher alone: reading
        // 1 KiB ahead takes 4-7% off three or more experts from DRAM.
        _mm_prefetch(reinterpret_cast<const char*>(base) + 1024, _MM_HINT_T0);
        __m512i codes = _mm512_permutexvar_epi64(spread, _mm512_castsi256_si512(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 4))));
        codes = _mm512_mask_srli_epi16(codes, 0xF0F0F0F0u, codes, 4);
        codes = _mm512_and_si512(codes, nibble);
        const auto accumulate = [&](int sub, __m128i lane) {
            const __m512 weights = _mm512_mul_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(lane), lut),
                _mm512_set1_ps(kNvfp4HalfScale[base[sub]]));
            for (int word = 0; word < Words; ++word)
                sums[word][sub] = _mm512_fmadd_ps(
                    weights, _mm512_loadu_ps(inputs[word] + block * 64 + sub * 16),
                    sums[word][sub]);
        };
        accumulate(0, _mm512_castsi512_si128(codes));
        accumulate(1, _mm512_extracti32x4_epi32(codes, 1));
        accumulate(2, _mm512_extracti32x4_epi32(codes, 2));
        accumulate(3, _mm512_extracti32x4_epi32(codes, 3));
    }
    for (int word = 0; word < Words; ++word)
        outputs[word] = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_add_ps(sums[word][0], sums[word][1]),
            _mm512_add_ps(sums[word][2], sums[word][3])));
}

float nvfp4_dot(const std::uint8_t* row_data, const float* input, int elements) {
    float output = 0.0f;
    nvfp4_dot_words<1>(row_data, &input, elements, &output);
    return output;
}

// IQ2_XS row dots. Eight grid patterns (64 weights) are gathered at once, the
// same extraction the int16 fold uses, then signed and scaled in integer
// before the float multiply by the block scale. One activation load serves
// every row, which is the gate/up pair and the four-row down tile. Four
// accumulators keep the FMAs off one dependency chain: a single chain was
// the whole inner loop of the scalar-insert kernel this replaced.
template <int kRows>
void iq2xs_dot_rows(
    const std::uint8_t* const rows[kRows], const float* input,
    int elements, float outputs[kRows]
) {
    __m512 acc[kRows][4];
    for (int row = 0; row < kRows; ++row)
        for (auto& partial : acc[row]) partial = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    const __m128i index_mask = _mm_set1_epi16(511);
    for (int block = 0; block < elements / 256; ++block) {
        const std::uint8_t* bases[kRows];
        float factors[kRows];
        for (int row = 0; row < kRows; ++row) {
            bases[row] = rows[row] + static_cast<std::uint64_t>(block) * kIq2xsBlockBytes;
            factors[row] = half_value(bases[row]) * 0.125f;
        }
        const float* values = input + block * 256;
        for (int gather = 0; gather < 4; ++gather) {
            const __m512 act0 = _mm512_loadu_ps(values + gather * 64);
            const __m512 act1 = _mm512_loadu_ps(values + gather * 64 + 16);
            const __m512 act2 = _mm512_loadu_ps(values + gather * 64 + 32);
            const __m512 act3 = _mm512_loadu_ps(values + gather * 64 + 48);
            for (int row = 0; row < kRows; ++row) {
                const auto* base = bases[row];
                const __m128i entries = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(base + 2 + gather * 16));
                const __m512i indices = _mm512_cvtepu16_epi64(
                    _mm_and_si128(entries, index_mask));
                const __m512i patterns = _mm512_i64gather_epi64(
                    indices, static_cast<const void*>(kIq2xsGrid), 8);
                const __m512i mag_lo = _mm512_cvtepu8_epi16(
                    _mm512_castsi512_si256(patterns));
                const __m512i mag_hi = _mm512_cvtepu8_epi16(
                    _mm512_extracti64x4_epi64(patterns, 1));
                alignas(16) std::uint16_t raw[8];
                _mm_store_si128(reinterpret_cast<__m128i*>(raw), entries);
                std::uint64_t sign_mask = 0;
                int group_scale[4];
                for (int code = 0; code < 8; ++code) {
                    sign_mask |= static_cast<std::uint64_t>(
                        kIq2xxsSigns[(raw[code] >> 9) & 127]) << (8 * code);
                    if ((code & 1) == 0) {
                        const int group = gather * 4 + code / 2;
                        const std::uint8_t byte = base[66 + (group >> 1)];
                        group_scale[code / 2] =
                            1 + 2 * ((byte >> (4 * (group & 1))) & 15);
                    }
                }
                const auto signed_groups = [&](
                    __m512i magnitudes, int scale_low, int scale_high, __mmask32 signs
                ) {
                    __m512i folded = _mm512_mullo_epi16(
                        magnitudes, _mm512_set1_epi16(static_cast<short>(scale_low)));
                    folded = _mm512_mask_mullo_epi16(
                        folded, 0xFFFF0000u, magnitudes,
                        _mm512_set1_epi16(static_cast<short>(scale_high)));
                    return _mm512_mask_sub_epi16(folded, signs, zero, folded);
                };
                const __m512i signed_lo = signed_groups(
                    mag_lo, group_scale[0], group_scale[1],
                    static_cast<__mmask32>(sign_mask));
                const __m512i signed_hi = signed_groups(
                    mag_hi, group_scale[2], group_scale[3],
                    static_cast<__mmask32>(sign_mask >> 32));
                const __m512 factor = _mm512_set1_ps(factors[row]);
                const auto accumulate = [&](int slot, __m256i half, const __m512& activation) {
                    const __m512 weights = _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(half)), factor);
                    acc[row][slot] = _mm512_fmadd_ps(weights, activation, acc[row][slot]);
                };
                accumulate(0, _mm512_castsi512_si256(signed_lo), act0);
                accumulate(1, _mm512_extracti64x4_epi64(signed_lo, 1), act1);
                accumulate(2, _mm512_castsi512_si256(signed_hi), act2);
                accumulate(3, _mm512_extracti64x4_epi64(signed_hi, 1), act3);
            }
        }
    }
    for (int row = 0; row < kRows; ++row) {
        const __m512 sum = _mm512_add_ps(
            _mm512_add_ps(acc[row][0], acc[row][1]),
            _mm512_add_ps(acc[row][2], acc[row][3]));
        outputs[row] = _mm512_reduce_add_ps(sum);
    }
}

// --- One-row dots for the IQ codebook types -----------------------------------
//
// 64 weights at a time: eight 8-byte grid patterns joined into one register,
// one 64-bit mask for their signs, a scale per 16. The patterns are plain
// loads, which beat a gather here and do not depend on its microcode. Four
// sums keep the FMAs off one dependency chain, which is what bounds the AVX2
// kernels. f32 throughout, as those are.

inline __m512i iq_join_patterns(const std::uint64_t (&grid)[8]) {
    const auto pair = [&](int at) {
        return _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(grid[at])),
                                static_cast<long long>(grid[at + 1]), 1);
    };
    const __m256i low = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(0)), pair(2), 1);
    const __m256i high = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(4)), pair(6), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
}

// kIq2xxsSigns for eight selectors, one to a byte: the eighth sign is the
// parity of the other seven.
inline std::uint64_t iq_parity_signs(std::uint64_t selectors) {
    std::uint64_t parity = selectors ^ (selectors >> 4);
    parity ^= parity >> 2;
    parity ^= parity >> 1;
    return selectors | ((parity & 0x0101010101010101ull) << 7);
}

// The four 7-bit selectors at the bottom of a word, one to a byte.
inline std::uint64_t iq_spread_selectors(std::uint32_t word) {
    return (word & 0x7fu) | ((word & 0x3f80u) << 1) | ((word & 0x1fc000u) << 2) |
           ((word & 0xfe00000u) << 3);
}

template <std::uint32_t kType>
float iq_dot(const std::uint8_t* row, const float* input, int elements) {
    constexpr std::uint32_t kBytes = kType == 16 ? kIq2xxsBlockBytes
        : kType == 17 ? kIq2xsBlockBytes : kType == 18 ? kIq3xxsBlockBytes
        : kType == 21 ? kIq3sBlockBytes : kIq2sBlockBytes;
    __m512 sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                      _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int block = 0; block < elements / 256; ++block, row += kBytes, input += 256) {
        const float d = half_value(row);
        for (int part = 0; part < 4; ++part) {
            std::uint64_t grid[8], signs = 0;
            float scales[4];
            if constexpr (kType == 16) {
                const auto* at = row + 2 + part * 16;
                std::uint32_t first = 0, second = 0;
                std::memcpy(&first, at + 4, 4);
                std::memcpy(&second, at + 12, 4);
                for (int k = 0; k < 4; ++k) {
                    std::memcpy(&grid[k], kIq2xxsGrid[at[k]], 8);
                    std::memcpy(&grid[k + 4], kIq2xxsGrid[at[k + 8]], 8);
                }
                signs = iq_parity_signs(iq_spread_selectors(first) |
                                        (iq_spread_selectors(second) << 32));
                scales[0] = scales[1] = (0.5f + static_cast<float>(first >> 28)) * 0.25f;
                scales[2] = scales[3] = (0.5f + static_cast<float>(second >> 28)) * 0.25f;
            } else if constexpr (kType == 18) {
                const auto* at = row + 2 + part * 16;
                std::uint32_t first = 0, second = 0;
                std::memcpy(&first, row + 66 + part * 8, 4);
                std::memcpy(&second, row + 70 + part * 8, 4);
                for (int k = 0; k < 8; ++k)
                    grid[k] = kIq3xxsGrid[at[2 * k]] |
                              (static_cast<std::uint64_t>(kIq3xxsGrid[at[2 * k + 1]]) << 32);
                signs = iq_parity_signs(iq_spread_selectors(first) |
                                        (iq_spread_selectors(second) << 32));
                scales[0] = scales[1] = (0.5f + static_cast<float>(first >> 28)) * 0.5f;
                scales[2] = scales[3] = (0.5f + static_cast<float>(second >> 28)) * 0.5f;
            } else if constexpr (kType == 21) {
                const auto* at = row + 2 + part * 16;
                std::uint16_t high = 0;
                std::memcpy(&high, row + 66 + part * 2, 2);
                std::memcpy(&signs, row + 74 + part * 8, 8);
                const auto entry = [&](int k) {
                    return static_cast<std::uint64_t>(kIq3sGrid[at[k] | (((high >> k) & 1u) << 8)]);
                };
                for (int k = 0; k < 8; ++k) grid[k] = entry(2 * k) | (entry(2 * k + 1) << 32);
                const unsigned scale = row[106 + part];
                scales[0] = scales[1] = static_cast<float>(1 + 2 * (scale & 15u));
                scales[2] = scales[3] = static_cast<float>(1 + 2 * (scale >> 4));
            } else {
                const std::uint8_t* scale = nullptr;
                if constexpr (kType == 17) {
                    const auto* at = row + 2 + part * 16;
                    std::uint64_t entries[2];
                    std::memcpy(entries, at, 16);
                    for (int k = 0; k < 8; ++k)
                        grid[k] = kIq2xsGrid[(entries[k >> 2] >> (16 * (k & 3))) & 511u];
                    const __m128i selectors = _mm_srli_epi16(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(at)), 9);
                    signs = iq_parity_signs(static_cast<std::uint64_t>(
                        _mm_cvtsi128_si64(_mm_packus_epi16(selectors, selectors))));
                    scale = row + 66 + part * 2;
                } else {
                    const auto* at = row + 2 + part * 8;
                    std::uint16_t high = 0;
                    std::memcpy(&high, row + 66 + part * 2, 2);
                    std::memcpy(&signs, row + 34 + part * 8, 8);
                    for (int k = 0; k < 8; ++k)
                        grid[k] = kIq2sGrid[at[k] | (((high >> (2 * k)) & 3u) << 8)];
                    scale = row + 74 + part * 2;
                }
                for (int k = 0; k < 4; ++k)
                    scales[k] = (0.5f + static_cast<float>(
                        (scale[k >> 1] >> (4 * (k & 1))) & 15)) * 0.25f;
            }
            const __m512i magnitudes = iq_join_patterns(grid);
            const __m512i weights = _mm512_mask_sub_epi8(
                magnitudes, signs, _mm512_setzero_si512(), magnitudes);
            const auto accumulate = [&](int k, __m128i lane) {
                const __m512 scaled = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lane)), _mm512_set1_ps(d * scales[k]));
                sums[k] = _mm512_fmadd_ps(
                    scaled, _mm512_loadu_ps(input + part * 64 + k * 16), sums[k]);
            };
            accumulate(0, _mm512_castsi512_si128(weights));
            accumulate(1, _mm512_extracti32x4_epi32(weights, 1));
            accumulate(2, _mm512_extracti32x4_epi32(weights, 2));
            accumulate(3, _mm512_extracti32x4_epi32(weights, 3));
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(sums[0], sums[1]), _mm512_add_ps(sums[2], sums[3])));
}

float iq2xs_dot(const std::uint8_t* row_data, const float* input, int elements) {
    const std::uint8_t* rows[1] = {row_data};
    float output = 0.0f;
    iq2xs_dot_rows<1>(rows, input, elements, &output);
    return output;
}

void iq2xs_dot_pair(
    const std::uint8_t* row_data, const float* first_input,
    const float* second_input, int elements, float& first, float& second
) {
    __m512 first_sum = _mm512_setzero_ps();
    __m512 second_sum = _mm512_setzero_ps();
    const __m512 zero = _mm512_setzero_ps();
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * kIq2xsBlockBytes;
        const float d = half_value(base);
        for (int group = 0; group < 16; ++group) {
            std::uint16_t first_code = 0, second_code = 0;
            std::memcpy(&first_code, base + 2 + group * 4, 2);
            std::memcpy(&second_code, base + 4 + group * 4, 2);
            const __m128i packed = _mm_set_epi64x(
                static_cast<long long>(kIq2xsGrid[second_code & 511]),
                static_cast<long long>(kIq2xsGrid[first_code & 511]));
            const __mmask16 signs = static_cast<__mmask16>(
                kIq2xxsSigns[first_code >> 9]
                | (static_cast<unsigned>(kIq2xxsSigns[second_code >> 9]) << 8));
            const __m512 magnitudes = bytes_to_float(packed);
            const __m512 signed_magnitudes = _mm512_mask_sub_ps(
                magnitudes, signs, zero, magnitudes);
            const int scale =
                (base[66 + (group >> 1)] >> (4 * (group & 1))) & 15;
            const __m512 weights = _mm512_mul_ps(
                signed_magnitudes,
                _mm512_set1_ps(d * (0.5f + scale) * 0.25f));
            const int index = block * 256 + group * 16;
            first_sum = _mm512_fmadd_ps(
                weights, _mm512_loadu_ps(first_input + index), first_sum);
            second_sum = _mm512_fmadd_ps(
                weights, _mm512_loadu_ps(second_input + index), second_sum);
        }
    }
    first = _mm512_reduce_add_ps(first_sum);
    second = _mm512_reduce_add_ps(second_sum);
}

void iq2xs_dot_two_rows(
    const std::uint8_t* first_row, const std::uint8_t* second_row,
    const float* input, int elements, float& first, float& second
) {
    const std::uint8_t* rows[2] = {first_row, second_row};
    float outputs[2];
    iq2xs_dot_rows<2>(rows, input, elements, outputs);
    first = outputs[0];
    second = outputs[1];
}

void nvfp4_dot_two_rows(
    const std::uint8_t* first_row, const std::uint8_t* second_row,
    const float* input, int elements, float& first, float& second
) {
    __m512 first_sum = _mm512_setzero_ps();
    __m512 second_sum = _mm512_setzero_ps();
    for (int block = 0; block < elements / 64; ++block) {
        const auto* first_base = first_row + block * 36;
        const auto* second_base = second_row + block * 36;
        for (int sub = 0; sub < 4; ++sub) {
            const int offset = block * 64 + sub * 16;
            const __m512 values = _mm512_loadu_ps(input + offset);
            first_sum = _mm512_fmadd_ps(
                nvfp4_weights(first_base, sub), values, first_sum);
            second_sum = _mm512_fmadd_ps(
                nvfp4_weights(second_base, sub), values, second_sum);
        }
    }
    first = _mm512_reduce_add_ps(first_sum);
    second = _mm512_reduce_add_ps(second_sum);
}

void nvfp4_dequant(const std::uint8_t* row_data, float* output, int elements) {
    for (int block = 0; block < elements / 64; ++block) {
        const auto* base = row_data + block * 36;
        for (int sub = 0; sub < 4; ++sub)
            _mm512_storeu_ps(
                output + block * 64 + sub * 16,
                nvfp4_weights(base, sub));
    }
}

// Q2_K and Q3_K decode 16-element groups, which is exactly one __m512 of
// floats, so each group is a single load-shift-mask-fma.
float q2_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i two_bit_mask = _mm_set1_epi8(3);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * kQ2KBlockBytes;
        const float d = half_value(base + 80);
        const float dmin = half_value(base + 82);
        const auto* scales = base;
        const auto* quants = base + 16;
        const auto* vector = input + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int sub = 0; sub < 2; ++sub) {
                // One load feeds all four groups: they differ only in bit offset.
                const __m128i packed = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + half * 32 + sub * 16)
                );
                for (int group = 0; group < 4; ++group) {
                    const auto scale_byte = scales[half * 8 + group * 2 + sub];
                    const __m512 ds = _mm512_set1_ps(d * (scale_byte & 15));
                    const __m512 dm = _mm512_set1_ps(dmin * (scale_byte >> 4));
                    const __m128i q = _mm_and_si128(
                        _mm_srli_epi16(packed, 2 * group), two_bit_mask
                    );
                    const __m512 weights = _mm512_sub_ps(
                        _mm512_mul_ps(bytes_to_float(q), ds), dm
                    );
                    const __m512 values = _mm512_loadu_ps(
                        vector + half * 128 + group * 32 + sub * 16
                    );
                    if (sub == 0) sum0 = _mm512_fmadd_ps(weights, values, sum0);
                    else sum1 = _mm512_fmadd_ps(weights, values, sum1);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

float q3_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i two_bit_mask = _mm_set1_epi8(3);
    const __m128i zero = _mm_setzero_si128();
    const __m128i four = _mm_set1_epi8(4);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * kQ3KBlockBytes;
        const float d = half_value(base + 108);
        const auto* hmask = base;
        const auto* quants = base + 32;
        const auto* scales = base + 96;
        const auto* vector = input + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int sub = 0; sub < 2; ++sub) {
                const __m128i packed = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + half * 32 + sub * 16)
                );
                const __m128i mask_bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(hmask + sub * 16)
                );
                for (int group = 0; group < 4; ++group) {
                    const __m512 ds = _mm512_set1_ps(
                        d * (qwen_q3k_scale(scales, half * 8 + group * 2 + sub) - 32)
                    );
                    const __m128i low = _mm_and_si128(
                        _mm_srli_epi16(packed, 2 * group), two_bit_mask
                    );
                    // A set mask bit means "do not subtract 4", so the compare
                    // against zero selects the lanes that still owe the offset.
                    const __m128i bit = _mm_set1_epi8(
                        static_cast<char>(1 << (half * 4 + group))
                    );
                    const __m128i owes = _mm_cmpeq_epi8(
                        _mm_and_si128(mask_bytes, bit), zero
                    );
                    const __m512 quant = _mm512_sub_ps(
                        bytes_to_float(low),
                        bytes_to_float(_mm_and_si128(owes, four))
                    );
                    const __m512 values = _mm512_loadu_ps(
                        vector + half * 128 + group * 32 + sub * 16
                    );
                    const __m512 weights = _mm512_mul_ps(quant, ds);
                    if (sub == 0) sum0 = _mm512_fmadd_ps(weights, values, sum0);
                    else sum1 = _mm512_fmadd_ps(weights, values, sum1);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

void q2_dequant(const std::uint8_t* row_data, float* output, int elements) {
    const __m128i two_bit_mask = _mm_set1_epi8(3);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * kQ2KBlockBytes;
        const float d = half_value(base + 80);
        const float dmin = half_value(base + 82);
        const auto* quants = base + 16;
        float* out = output + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int sub = 0; sub < 2; ++sub) {
                const __m128i packed = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + half * 32 + sub * 16)
                );
                for (int group = 0; group < 4; ++group) {
                    const auto scale_byte = base[half * 8 + group * 2 + sub];
                    const __m512 ds = _mm512_set1_ps(d * (scale_byte & 15));
                    const __m512 dm = _mm512_set1_ps(dmin * (scale_byte >> 4));
                    const __m128i q = _mm_and_si128(
                        _mm_srli_epi16(packed, 2 * group), two_bit_mask
                    );
                    _mm512_storeu_ps(
                        out + half * 128 + group * 32 + sub * 16,
                        _mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q), ds), dm)
                    );
                }
            }
        }
    }
}

void q3_dequant(const std::uint8_t* row_data, float* output, int elements) {
    const __m128i two_bit_mask = _mm_set1_epi8(3);
    const __m128i zero = _mm_setzero_si128();
    const __m128i four = _mm_set1_epi8(4);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * kQ3KBlockBytes;
        const float d = half_value(base + 108);
        const auto* quants = base + 32;
        const auto* scales = base + 96;
        float* out = output + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int sub = 0; sub < 2; ++sub) {
                const __m128i packed = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(quants + half * 32 + sub * 16)
                );
                const __m128i mask_bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(base + sub * 16)
                );
                for (int group = 0; group < 4; ++group) {
                    const __m512 ds = _mm512_set1_ps(
                        d * (qwen_q3k_scale(scales, half * 8 + group * 2 + sub) - 32)
                    );
                    const __m128i low = _mm_and_si128(
                        _mm_srli_epi16(packed, 2 * group), two_bit_mask
                    );
                    const __m128i bit = _mm_set1_epi8(
                        static_cast<char>(1 << (half * 4 + group))
                    );
                    const __m128i owes = _mm_cmpeq_epi8(
                        _mm_and_si128(mask_bytes, bit), zero
                    );
                    const __m512 quant = _mm512_sub_ps(
                        bytes_to_float(low),
                        bytes_to_float(_mm_and_si128(owes, four))
                    );
                    _mm512_storeu_ps(
                        out + half * 128 + group * 32 + sub * 16,
                        _mm512_mul_ps(quant, ds)
                    );
                }
            }
        }
    }
}

template<int Count>
void q4_dot_multi(
    const std::uint8_t* row_data,const float*const inputs[Count],
    int elements,float outputs[Count]
) {
    __m512 sums[Count][2];
    for(auto& pair:sums)for(auto& sum:pair)sum=_mm512_setzero_ps();
    const __m128i nibble_mask=_mm_set1_epi8(15);
    for(int block=0;block<elements/256;++block){
        const auto*base=row_data+block*144;const float d=half_value(base),dmin=half_value(base+2);const auto*scales=base+4;const auto*quants=base+16;
        for(int group=0;group<4;++group)for(int sub=0;sub<2;++sub){
            const int index=group*2+sub;int scale,minimum;
            if(index<4){scale=scales[index]&63;minimum=scales[index+4]&63;}
            else{scale=(scales[index+4]&15)|((scales[index-4]>>6)<<4);minimum=(scales[index+4]>>4)|((scales[index]>>6)<<4);}
            const __m512 ds=_mm512_set1_ps(d*scale),dm=_mm512_set1_ps(dmin*minimum);const int offset=block*256+group*64+sub*32;
            for(int lanes=0;lanes<32;lanes+=16){
                __m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(quants+group*32+lanes));
                q=sub==0?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);
                const __m512 weights=_mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q),ds),dm);
                for(int token=0;token<Count;++token)
                    sums[token][lanes/16]=_mm512_fmadd_ps(weights,_mm512_loadu_ps(inputs[token]+offset+lanes),sums[token][lanes/16]);
            }
        }
    }
    for(int token=0;token<Count;++token)
        outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

template<int Count>
void q4_dot_rows(
    const std::uint8_t* row_data, std::uint64_t row_bytes,
    const float* input, int elements, float* outputs
) {
    __m512 sums[Count][2];
    for (auto& pair : sums) for (auto& sum : pair) sum = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    for (int block = 0; block < elements / 256; ++block) {
        const std::uint8_t* scales[Count];
        const std::uint8_t* quants[Count];
        float d[Count], dmin[Count];
        for (int row = 0; row < Count; ++row) {
            const auto* base = row_data + static_cast<std::uint64_t>(row) * row_bytes
                + static_cast<std::uint64_t>(block) * 144;
            d[row] = half_value(base);
            dmin[row] = half_value(base + 2);
            scales[row] = base + 4;
            quants[row] = base + 16;
        }
        for (int group = 0; group < 4; ++group) for (int sub = 0; sub < 2; ++sub) {
            const int index = group * 2 + sub;
            __m512 ds[Count], dm[Count];
            for (int row = 0; row < Count; ++row) {
                int scale, minimum;
                if (index < 4) {
                    scale = scales[row][index] & 63;
                    minimum = scales[row][index + 4] & 63;
                } else {
                    scale = (scales[row][index + 4] & 15)
                        | ((scales[row][index - 4] >> 6) << 4);
                    minimum = (scales[row][index + 4] >> 4)
                        | ((scales[row][index] >> 6) << 4);
                }
                ds[row] = _mm512_set1_ps(d[row] * scale);
                dm[row] = _mm512_set1_ps(dmin[row] * minimum);
            }
            const int offset = block * 256 + group * 64 + sub * 32;
            for (int lanes = 0; lanes < 32; lanes += 16) {
                const __m512 values = _mm512_loadu_ps(input + offset + lanes);
                for (int row = 0; row < Count; ++row) {
                    __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        quants[row] + group * 32 + lanes));
                    q = sub == 0 ? _mm_and_si128(q, nibble_mask)
                                 : _mm_and_si128(_mm_srli_epi16(q, 4), nibble_mask);
                    const __m512 weights = _mm512_sub_ps(
                        _mm512_mul_ps(bytes_to_float(q), ds[row]), dm[row]);
                    sums[row][lanes / 16] = _mm512_fmadd_ps(
                        weights, values, sums[row][lanes / 16]);
                }
            }
        }
    }
    for (int row = 0; row < Count; ++row)
        outputs[row] = _mm512_reduce_add_ps(
            _mm512_add_ps(sums[row][0], sums[row][1]));
}

float q4_dot(const std::uint8_t* row_data,const float* input,int elements){
    const float*inputs[1]={input};float output[1]{};q4_dot_multi<1>(row_data,inputs,elements,output);return output[0];
}

void q4_dot_pair(const std::uint8_t*row_data,const float*first,const float*second,int elements,float&out_first,float&out_second){
    const float*inputs[2]={first,second};float outputs[2]{};q4_dot_multi<2>(row_data,inputs,elements,outputs);out_first=outputs[0];out_second=outputs[1];
}

void q4_dot_two_rows(const std::uint8_t*first_row,const std::uint8_t*second_row,const float*input,int elements,float&out_first,float&out_second){
    out_first=q4_dot(first_row,input,elements);out_second=q4_dot(second_row,input,elements);
}

float q5_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i bit_mask = _mm_set1_epi8(1);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * 176;
        const float d = half_value(base);
        const float dmin = half_value(base + 2);
        const auto* scales = base + 4;
        const auto* high = base + 16;
        const auto* low = base + 48;
        const auto* vector = input + block * 256;
        for (int group = 0; group < 4; ++group) {
            for (int sub = 0; sub < 2; ++sub) {
                const int scale_index = group * 2 + sub;
                int scale;
                int minimum;
                if (scale_index < 4) {
                    scale = scales[scale_index] & 63;
                    minimum = scales[scale_index + 4] & 63;
                } else {
                    scale = (scales[scale_index + 4] & 15)
                        | ((scales[scale_index - 4] >> 6) << 4);
                    minimum = (scales[scale_index + 4] >> 4)
                        | ((scales[scale_index] >> 6) << 4);
                }
                const __m512 ds = _mm512_set1_ps(d * scale);
                const __m512 dm = _mm512_set1_ps(dmin * minimum);
                const int shift = 2 * group + sub;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(low + group * 32 + lanes)
                    );
                    q = sub == 0 ? _mm_and_si128(q, nibble_mask)
                                 : _mm_and_si128(_mm_srli_epi16(q, 4), nibble_mask);
                    __m128i bits = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(high + lanes)
                    );
                    bits = _mm_and_si128(_mm_srli_epi16(bits, shift), bit_mask);
                    q = _mm_add_epi8(q, _mm_slli_epi16(bits, 4));
                    const __m512 weights = _mm512_sub_ps(
                        _mm512_mul_ps(bytes_to_float(q), ds), dm
                    );
                    const __m512 values = _mm512_loadu_ps(
                        vector + group * 64 + sub * 32 + lanes
                    );
                    if (lanes == 0) sum0 = _mm512_fmadd_ps(weights, values, sum0);
                    else sum1 = _mm512_fmadd_ps(weights, values, sum1);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

float q6_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i high_mask = _mm_set1_epi8(3);
    const __m512 offset = _mm512_set1_ps(32.0f);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * 210;
        const auto* ql = base;
        const auto* qh = base + 128;
        const auto* scales = reinterpret_cast<const std::int8_t*>(base + 192);
        const float d = half_value(base + 208);
        const auto* vector = input + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int segment = 0; segment < 4; ++segment) {
                const int q_offset = (segment == 0 || segment == 2) ? 0 : 32;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        ql + half * 64 + q_offset + lanes
                    ));
                    q = segment < 2 ? _mm_and_si128(q, nibble_mask)
                                    : _mm_and_si128(_mm_srli_epi16(q, 4), nibble_mask);
                    __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        qh + half * 32 + lanes
                    ));
                    high = _mm_and_si128(
                        _mm_srli_epi16(high, segment * 2), high_mask
                    );
                    q = _mm_add_epi8(q, _mm_slli_epi16(high, 4));
                    const int scale_index = half * 8 + lanes / 16 + segment * 2;
                    const __m512 factor = _mm512_set1_ps(d * scales[scale_index]);
                    const __m512 weights = _mm512_mul_ps(
                        _mm512_sub_ps(bytes_to_float(q), offset), factor
                    );
                    const __m512 values = _mm512_loadu_ps(
                        vector + half * 128 + segment * 32 + lanes
                    );
                    if (lanes == 0) sum0 = _mm512_fmadd_ps(weights, values, sum0);
                    else sum1 = _mm512_fmadd_ps(weights, values, sum1);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

float q8_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base = row_data + block * 34;
        const __m512 scale = _mm512_set1_ps(half_value(base));
        const __m256i quantized = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base + 2)
        );
        const __m512 q0 = _mm512_cvtepi32_ps(
            _mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized))
        );
        const __m512 q1 = _mm512_cvtepi32_ps(
            _mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized, 1))
        );
        sum0 = _mm512_fmadd_ps(
            _mm512_mul_ps(q0, scale), _mm512_loadu_ps(input + block * 32), sum0
        );
        sum1 = _mm512_fmadd_ps(
            _mm512_mul_ps(q1, scale), _mm512_loadu_ps(input + block * 32 + 16), sum1
        );
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

// Q4_0: 18-byte blocks of one f16 scale and 16 packed nibbles, split-half like
// Q4_K -- byte j holds element j in the low nibble and element j+16 in the
// high. Gemma 4's experts ship in this type, and its 704-wide intermediate is
// not a multiple of the K-quant super-block, so this gates on 32 elements.
float q40_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i center = _mm_set1_epi8(8);
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base = row_data + block * 18;
        const __m512 scale = _mm512_set1_ps(half_value(base));
        const __m128i bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(base + 2));
        const __m128i low = _mm_sub_epi8(
            _mm_and_si128(bytes, nibble_mask), center);
        const __m128i high = _mm_sub_epi8(
            _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask), center);
        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(low));
        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(high));
        sum0 = _mm512_fmadd_ps(
            _mm512_mul_ps(q0, scale), _mm512_loadu_ps(input + block * 32), sum0
        );
        sum1 = _mm512_fmadd_ps(
            _mm512_mul_ps(q1, scale), _mm512_loadu_ps(input + block * 32 + 16), sum1
        );
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

// Q2_0: see the AVX2 kernel for the layout and the replicate/mask/scale trick;
// here one shuffle yields 16 codes, which is a full zmm of f32.
float q20_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps(), sum1 = _mm512_setzero_ps();
    const __m128i mask = _mm_setr_epi8(3, 12, 48, -64, 3, 12, 48, -64,
                                       3, 12, 48, -64, 3, 12, 48, -64);
    __m128i rep[4];
    for (int quad = 0; quad < 4; ++quad) {
        const char b = static_cast<char>(quad * 4);
        rep[quad] = _mm_setr_epi8(b, b, b, b, b + 1, b + 1, b + 1, b + 1,
                                  b + 2, b + 2, b + 2, b + 2, b + 3, b + 3, b + 3, b + 3);
    }
    const __m512 lane_scale = _mm512_set_ps(
        0.015625f, 0.0625f, 0.25f, 1.0f, 0.015625f, 0.0625f, 0.25f, 1.0f,
        0.015625f, 0.0625f, 0.25f, 1.0f, 0.015625f, 0.0625f, 0.25f, 1.0f);
    for (int block = 0; block < elements / 64; ++block) {
        const auto* base = row_data + block * 18;
        const float d = half_value(base);
        const __m512 scale = _mm512_mul_ps(_mm512_set1_ps(d), lane_scale);
        const __m512 offset = _mm512_set1_ps(d);
        const __m128i bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(base + 2));
        for (int quad = 0; quad < 4; ++quad) {
            const __m128i codes = _mm_and_si128(_mm_shuffle_epi8(bytes, rep[quad]), mask);
            const __m512 w = _mm512_fmsub_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)), scale, offset);
            const __m512 in = _mm512_loadu_ps(input + block * 64 + quad * 16);
            if (quad & 1) sum1 = _mm512_fmadd_ps(w, in, sum1);
            else sum0 = _mm512_fmadd_ps(w, in, sum0);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

// IQ4_NL store form of the dot below. Prefill's batched MoE dequantizes every
// routed expert's down rows through here once per chunk; the AVX2 twin was the
// only admission, so an AVX-512 box still wrote four 8-wide stores per 32-block
// even though the dot already used 16-wide converts. Two `_mm512_storeu_ps`
// cover a block; arithmetic matches `qwen_iq4nl_value` / the AVX2 dequant.
void iq4nl_dequant(const std::uint8_t* row_data, float* output, int elements) {
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i levels =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base = row_data + block * kIq4nlBlockBytes;
        const __m512 scale = _mm512_set1_ps(half_value(base));
        const __m128i bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(base + 2));
        const __m128i low =
            _mm_shuffle_epi8(levels, _mm_and_si128(bytes, nibble_mask));
        const __m128i high = _mm_shuffle_epi8(
            levels, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask));
        float* out = output + block * 32;
        _mm512_storeu_ps(
            out, _mm512_mul_ps(
                     scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(low))));
        _mm512_storeu_ps(
            out + 16, _mm512_mul_ps(
                          scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(high))));
    }
}

// IQ4_NL: the same 18-byte/32-element shape as Q4_0, differing only in how a
// nibble becomes a weight -- Q4_0 subtracts 8, IQ4_NL indexes a 16-entry
// non-uniform codebook. `_mm_shuffle_epi8` does that lookup for 16 nibbles in
// one instruction, so the rest is Q4_0's structure unchanged.
//
// Nibble order is Q4_0's: byte j holds element j low and element j+16 high.
float iq4nl_dot(const std::uint8_t* row_data, const float* input, int elements) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i levels =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base = row_data + block * kIq4nlBlockBytes;
        const __m512 scale = _mm512_set1_ps(half_value(base));
        const __m128i bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(base + 2));
        const __m128i low =
            _mm_shuffle_epi8(levels, _mm_and_si128(bytes, nibble_mask));
        const __m128i high = _mm_shuffle_epi8(
            levels, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask));
        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(low));
        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(high));
        sum0 = _mm512_fmadd_ps(
            _mm512_mul_ps(q0, scale), _mm512_loadu_ps(input + block * 32), sum0);
        sum1 = _mm512_fmadd_ps(
            _mm512_mul_ps(q1, scale),
            _mm512_loadu_ps(input + block * 32 + 16), sum1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
}

// Four consecutive IQ4_NL rows share one pass over the activation. Each row
// keeps the same two accumulators as iq4nl_dot, so a row matches that kernel.
template <int kRows>
void iq4nl_dot_rows(const std::uint8_t* first, std::uint64_t row_bytes,
                    const float* input, int elements, float* outputs) {
    __m512 sum0[kRows], sum1[kRows];
    for (int row = 0; row < kRows; ++row) {
        sum0[row] = _mm512_setzero_ps();
        sum1[row] = _mm512_setzero_ps();
    }
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i levels =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    for (int block = 0; block < elements / 32; ++block) {
        const __m512 in0 = _mm512_loadu_ps(input + block * 32);
        const __m512 in1 = _mm512_loadu_ps(input + block * 32 + 16);
        for (int row = 0; row < kRows; ++row) {
            const auto* base = first + row * row_bytes + block * kIq4nlBlockBytes;
            const __m512 scale = _mm512_set1_ps(half_value(base));
            const __m128i bytes = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(base + 2));
            const __m128i low =
                _mm_shuffle_epi8(levels, _mm_and_si128(bytes, nibble_mask));
            const __m128i high = _mm_shuffle_epi8(
                levels, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask));
            sum0[row] = _mm512_fmadd_ps(
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(low)), scale),
                in0, sum0[row]);
            sum1[row] = _mm512_fmadd_ps(
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(high)), scale),
                in1, sum1[row]);
        }
    }
    for (int row = 0; row < kRows; ++row)
        outputs[row] = _mm512_reduce_add_ps(_mm512_add_ps(sum0[row], sum1[row]));
}

void q5_dot_pair(const std::uint8_t* row_data,const float*first,const float*second,int elements,float&out_first,float&out_second){
    __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps(),b0=_mm512_setzero_ps(),b1=_mm512_setzero_ps();
    const __m128i nibble_mask=_mm_set1_epi8(15),bit_mask=_mm_set1_epi8(1);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*176;const float d=half_value(base),dmin=half_value(base+2);const auto*scales=base+4;const auto*high=base+16;const auto*low=base+48;
        for(int group=0;group<4;++group)for(int sub=0;sub<2;++sub){const int index=group*2+sub;int scale,minimum;if(index<4){scale=scales[index]&63;minimum=scales[index+4]&63;}else{scale=(scales[index+4]&15)|((scales[index-4]>>6)<<4);minimum=(scales[index+4]>>4)|((scales[index]>>6)<<4);}const __m512 ds=_mm512_set1_ps(d*scale),dm=_mm512_set1_ps(dmin*minimum);const int shift=2*group+sub,offset=block*256+group*64+sub*32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+group*32+lanes));q=sub==0?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i bits=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+lanes));bits=_mm_and_si128(_mm_srli_epi16(bits,shift),bit_mask);q=_mm_add_epi8(q,_mm_slli_epi16(bits,4));const __m512 weights=_mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q),ds),dm);if(lanes==0){a0=_mm512_fmadd_ps(weights,_mm512_loadu_ps(first+offset+lanes),a0);b0=_mm512_fmadd_ps(weights,_mm512_loadu_ps(second+offset+lanes),b0);}else{a1=_mm512_fmadd_ps(weights,_mm512_loadu_ps(first+offset+lanes),a1);b1=_mm512_fmadd_ps(weights,_mm512_loadu_ps(second+offset+lanes),b1);}}
        }
    }
    out_first=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));out_second=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
}

void q6_dot_pair(const std::uint8_t*row_data,const float*first,const float*second,int elements,float&out_first,float&out_second){
    __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps(),b0=_mm512_setzero_ps(),b1=_mm512_setzero_ps();const __m128i nibble_mask=_mm_set1_epi8(15),high_mask=_mm_set1_epi8(3);const __m512 offset32=_mm512_set1_ps(32.0f);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*210;const auto*ql=base;const auto*qh=base+128;const auto*scales=reinterpret_cast<const std::int8_t*>(base+192);const float d=half_value(base+208);
        for(int half=0;half<2;++half)for(int segment=0;segment<4;++segment){const int q_offset=(segment==0||segment==2)?0:32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql+half*64+q_offset+lanes));q=segment<2?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i high=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh+half*32+lanes));high=_mm_and_si128(_mm_srli_epi16(high,segment*2),high_mask);q=_mm_add_epi8(q,_mm_slli_epi16(high,4));const int scale_index=half*8+lanes/16+segment*2,index=block*256+half*128+segment*32+lanes;const __m512 weights=_mm512_mul_ps(_mm512_sub_ps(bytes_to_float(q),offset32),_mm512_set1_ps(d*scales[scale_index]));if(lanes==0){a0=_mm512_fmadd_ps(weights,_mm512_loadu_ps(first+index),a0);b0=_mm512_fmadd_ps(weights,_mm512_loadu_ps(second+index),b0);}else{a1=_mm512_fmadd_ps(weights,_mm512_loadu_ps(first+index),a1);b1=_mm512_fmadd_ps(weights,_mm512_loadu_ps(second+index),b1);}}
        }
    }
    out_first=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));out_second=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
}

void q8_dot_pair(const std::uint8_t*row_data,const float*first,const float*second,int elements,float&out_first,float&out_second){
    __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps(),b0=_mm512_setzero_ps(),b1=_mm512_setzero_ps();
    for(int block=0;block<elements/32;++block){const auto*base=row_data+block*34;const __m512 scale=_mm512_set1_ps(half_value(base));const __m256i quantized=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base+2));const __m512 q0=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized))),scale),q1=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized,1))),scale);a0=_mm512_fmadd_ps(q0,_mm512_loadu_ps(first+block*32),a0);a1=_mm512_fmadd_ps(q1,_mm512_loadu_ps(first+block*32+16),a1);b0=_mm512_fmadd_ps(q0,_mm512_loadu_ps(second+block*32),b0);b1=_mm512_fmadd_ps(q1,_mm512_loadu_ps(second+block*32+16),b1);}
    out_first=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));out_second=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
}

void q5_dot_two_rows(
    const std::uint8_t* first_row,
    const std::uint8_t* second_row,
    const float* input,
    int elements,
    float& out_first,
    float& out_second
) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i bit_mask = _mm_set1_epi8(1);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base0 = first_row + block * 176;
        const auto* base1 = second_row + block * 176;
        const float d0 = half_value(base0);
        const float dmin0 = half_value(base0 + 2);
        const float d1 = half_value(base1);
        const float dmin1 = half_value(base1 + 2);
        const auto* scales0 = base0 + 4;
        const auto* scales1 = base1 + 4;
        const auto* high0 = base0 + 16;
        const auto* high1 = base1 + 16;
        const auto* low0 = base0 + 48;
        const auto* low1 = base1 + 48;
        const auto* vector = input + block * 256;
        for (int group = 0; group < 4; ++group) {
            for (int sub = 0; sub < 2; ++sub) {
                const int scale_index = group * 2 + sub;
                int scale0, minimum0, scale1, minimum1;
                if (scale_index < 4) {
                    scale0 = scales0[scale_index] & 63;
                    minimum0 = scales0[scale_index + 4] & 63;
                    scale1 = scales1[scale_index] & 63;
                    minimum1 = scales1[scale_index + 4] & 63;
                } else {
                    scale0 = (scales0[scale_index + 4] & 15)
                        | ((scales0[scale_index - 4] >> 6) << 4);
                    minimum0 = (scales0[scale_index + 4] >> 4)
                        | ((scales0[scale_index] >> 6) << 4);
                    scale1 = (scales1[scale_index + 4] & 15)
                        | ((scales1[scale_index - 4] >> 6) << 4);
                    minimum1 = (scales1[scale_index + 4] >> 4)
                        | ((scales1[scale_index] >> 6) << 4);
                }
                const __m512 ds0 = _mm512_set1_ps(d0 * scale0);
                const __m512 dm0 = _mm512_set1_ps(dmin0 * minimum0);
                const __m512 ds1 = _mm512_set1_ps(d1 * scale1);
                const __m512 dm1 = _mm512_set1_ps(dmin1 * minimum1);
                const int shift = 2 * group + sub;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(low0 + group * 32 + lanes)
                    );
                    __m128i q1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(low1 + group * 32 + lanes)
                    );
                    q0 = sub == 0 ? _mm_and_si128(q0, nibble_mask)
                                  : _mm_and_si128(_mm_srli_epi16(q0, 4), nibble_mask);
                    q1 = sub == 0 ? _mm_and_si128(q1, nibble_mask)
                                  : _mm_and_si128(_mm_srli_epi16(q1, 4), nibble_mask);
                    __m128i bits0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(high0 + lanes)
                    );
                    __m128i bits1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(high1 + lanes)
                    );
                    bits0 = _mm_and_si128(_mm_srli_epi16(bits0, shift), bit_mask);
                    bits1 = _mm_and_si128(_mm_srli_epi16(bits1, shift), bit_mask);
                    q0 = _mm_add_epi8(q0, _mm_slli_epi16(bits0, 4));
                    q1 = _mm_add_epi8(q1, _mm_slli_epi16(bits1, 4));
                    const __m512 values = _mm512_loadu_ps(
                        vector + group * 64 + sub * 32 + lanes
                    );
                    const __m512 weights0 = _mm512_sub_ps(
                        _mm512_mul_ps(bytes_to_float(q0), ds0), dm0
                    );
                    const __m512 weights1 = _mm512_sub_ps(
                        _mm512_mul_ps(bytes_to_float(q1), ds1), dm1
                    );
                    if (lanes == 0) {
                        a0 = _mm512_fmadd_ps(weights0, values, a0);
                        b0 = _mm512_fmadd_ps(weights1, values, b0);
                    } else {
                        a1 = _mm512_fmadd_ps(weights0, values, a1);
                        b1 = _mm512_fmadd_ps(weights1, values, b1);
                    }
                }
            }
        }
    }
    out_first = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    out_second = _mm512_reduce_add_ps(_mm512_add_ps(b0, b1));
}

void q6_dot_two_rows(
    const std::uint8_t* first_row,
    const std::uint8_t* second_row,
    const float* input,
    int elements,
    float& out_first,
    float& out_second
) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i high_mask = _mm_set1_epi8(3);
    const __m512 offset = _mm512_set1_ps(32.0f);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base0 = first_row + block * 210;
        const auto* base1 = second_row + block * 210;
        const auto* ql0 = base0;
        const auto* ql1 = base1;
        const auto* qh0 = base0 + 128;
        const auto* qh1 = base1 + 128;
        const auto* scales0 = reinterpret_cast<const std::int8_t*>(base0 + 192);
        const auto* scales1 = reinterpret_cast<const std::int8_t*>(base1 + 192);
        const float d0 = half_value(base0 + 208);
        const float d1 = half_value(base1 + 208);
        for (int half = 0; half < 2; ++half) {
            for (int segment = 0; segment < 4; ++segment) {
                const int q_offset = (segment == 0 || segment == 2) ? 0 : 32;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        ql0 + half * 64 + q_offset + lanes
                    ));
                    __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        ql1 + half * 64 + q_offset + lanes
                    ));
                    q0 = segment < 2 ? _mm_and_si128(q0, nibble_mask)
                                     : _mm_and_si128(_mm_srli_epi16(q0, 4), nibble_mask);
                    q1 = segment < 2 ? _mm_and_si128(q1, nibble_mask)
                                     : _mm_and_si128(_mm_srli_epi16(q1, 4), nibble_mask);
                    __m128i high0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        qh0 + half * 32 + lanes
                    ));
                    __m128i high1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        qh1 + half * 32 + lanes
                    ));
                    high0 = _mm_and_si128(
                        _mm_srli_epi16(high0, segment * 2), high_mask
                    );
                    high1 = _mm_and_si128(
                        _mm_srli_epi16(high1, segment * 2), high_mask
                    );
                    q0 = _mm_add_epi8(q0, _mm_slli_epi16(high0, 4));
                    q1 = _mm_add_epi8(q1, _mm_slli_epi16(high1, 4));
                    const int scale_index = half * 8 + lanes / 16 + segment * 2;
                    const __m512 weights0 = _mm512_mul_ps(
                        _mm512_sub_ps(bytes_to_float(q0), offset),
                        _mm512_set1_ps(d0 * scales0[scale_index])
                    );
                    const __m512 weights1 = _mm512_mul_ps(
                        _mm512_sub_ps(bytes_to_float(q1), offset),
                        _mm512_set1_ps(d1 * scales1[scale_index])
                    );
                    const int index = block * 256 + half * 128 + segment * 32 + lanes;
                    const __m512 values = _mm512_loadu_ps(input + index);
                    if (lanes == 0) {
                        a0 = _mm512_fmadd_ps(weights0, values, a0);
                        b0 = _mm512_fmadd_ps(weights1, values, b0);
                    } else {
                        a1 = _mm512_fmadd_ps(weights0, values, a1);
                        b1 = _mm512_fmadd_ps(weights1, values, b1);
                    }
                }
            }
        }
    }
    out_first = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    out_second = _mm512_reduce_add_ps(_mm512_add_ps(b0, b1));
}

void q8_dot_two_rows(
    const std::uint8_t* first_row,
    const std::uint8_t* second_row,
    const float* input,
    int elements,
    float& out_first,
    float& out_second
) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base0 = first_row + block * 34;
        const auto* base1 = second_row + block * 34;
        const __m512 scale0 = _mm512_set1_ps(half_value(base0));
        const __m512 scale1 = _mm512_set1_ps(half_value(base1));
        const __m256i quantized0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base0 + 2)
        );
        const __m256i quantized1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base1 + 2)
        );
        const __m512 q00 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized0))
            ),
            scale0
        );
        const __m512 q01 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized0, 1))
            ),
            scale0
        );
        const __m512 q10 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized1))
            ),
            scale1
        );
        const __m512 q11 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized1, 1))
            ),
            scale1
        );
        const __m512 values0 = _mm512_loadu_ps(input + block * 32);
        const __m512 values1 = _mm512_loadu_ps(input + block * 32 + 16);
        a0 = _mm512_fmadd_ps(q00, values0, a0);
        a1 = _mm512_fmadd_ps(q01, values1, a1);
        b0 = _mm512_fmadd_ps(q10, values0, b0);
        b1 = _mm512_fmadd_ps(q11, values1, b1);
    }
    out_first = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    out_second = _mm512_reduce_add_ps(_mm512_add_ps(b0, b1));
}

void q5_dot_quad(const std::uint8_t*row_data,const float*const inputs[4],int elements,float outputs[4]){
    __m512 sums[4][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();
    const __m128i nibble_mask=_mm_set1_epi8(15),bit_mask=_mm_set1_epi8(1);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*176;const float d=half_value(base),dmin=half_value(base+2);const auto*scales=base+4;const auto*high=base+16;const auto*low=base+48;
        for(int group=0;group<4;++group)for(int sub=0;sub<2;++sub){const int index=group*2+sub;int scale,minimum;if(index<4){scale=scales[index]&63;minimum=scales[index+4]&63;}else{scale=(scales[index+4]&15)|((scales[index-4]>>6)<<4);minimum=(scales[index+4]>>4)|((scales[index]>>6)<<4);}const __m512 ds=_mm512_set1_ps(d*scale),dm=_mm512_set1_ps(dmin*minimum);const int shift=2*group+sub,offset=block*256+group*64+sub*32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+group*32+lanes));q=sub==0?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i bits=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+lanes));bits=_mm_and_si128(_mm_srli_epi16(bits,shift),bit_mask);q=_mm_add_epi8(q,_mm_slli_epi16(bits,4));const __m512 weights=_mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q),ds),dm);for(int token=0;token<4;++token)sums[token][lanes/16]=_mm512_fmadd_ps(weights,_mm512_loadu_ps(inputs[token]+offset+lanes),sums[token][lanes/16]);}
        }
    }
    for(int token=0;token<4;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q6_dot_quad(const std::uint8_t*row_data,const float*const inputs[4],int elements,float outputs[4]){
    __m512 sums[4][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();const __m128i nibble_mask=_mm_set1_epi8(15),high_mask=_mm_set1_epi8(3);const __m512 offset32=_mm512_set1_ps(32.0f);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*210;const auto*ql=base;const auto*qh=base+128;const auto*scales=reinterpret_cast<const std::int8_t*>(base+192);const float d=half_value(base+208);
        for(int half=0;half<2;++half)for(int segment=0;segment<4;++segment){const int q_offset=(segment==0||segment==2)?0:32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql+half*64+q_offset+lanes));q=segment<2?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i high=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh+half*32+lanes));high=_mm_and_si128(_mm_srli_epi16(high,segment*2),high_mask);q=_mm_add_epi8(q,_mm_slli_epi16(high,4));const int scale_index=half*8+lanes/16+segment*2,index=block*256+half*128+segment*32+lanes;const __m512 weights=_mm512_mul_ps(_mm512_sub_ps(bytes_to_float(q),offset32),_mm512_set1_ps(d*scales[scale_index]));for(int token=0;token<4;++token)sums[token][lanes/16]=_mm512_fmadd_ps(weights,_mm512_loadu_ps(inputs[token]+index),sums[token][lanes/16]);}
        }
    }
    for(int token=0;token<4;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q8_dot_quad(const std::uint8_t*row_data,const float*const inputs[4],int elements,float outputs[4]){
    __m512 sums[4][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();
    for(int block=0;block<elements/32;++block){const auto*base=row_data+block*34;const __m512 scale=_mm512_set1_ps(half_value(base));const __m256i quantized=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base+2));const __m512 weights[2]={_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized))),scale),_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized,1))),scale)};for(int token=0;token<4;++token)for(int half=0;half<2;++half)sums[token][half]=_mm512_fmadd_ps(weights[half],_mm512_loadu_ps(inputs[token]+block*32+half*16),sums[token][half]);}
    for(int token=0;token<4;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q5_dot_oct(const std::uint8_t*row_data,const float*const inputs[8],int elements,float outputs[8]){
    __m512 sums[8][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();
    const __m128i nibble_mask=_mm_set1_epi8(15),bit_mask=_mm_set1_epi8(1);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*176;const float d=half_value(base),dmin=half_value(base+2);const auto*scales=base+4;const auto*high=base+16;const auto*low=base+48;
        for(int group=0;group<4;++group)for(int sub=0;sub<2;++sub){const int index=group*2+sub;int scale,minimum;if(index<4){scale=scales[index]&63;minimum=scales[index+4]&63;}else{scale=(scales[index+4]&15)|((scales[index-4]>>6)<<4);minimum=(scales[index+4]>>4)|((scales[index]>>6)<<4);}const __m512 ds=_mm512_set1_ps(d*scale),dm=_mm512_set1_ps(dmin*minimum);const int shift=2*group+sub,offset=block*256+group*64+sub*32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+group*32+lanes));q=sub==0?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i bits=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+lanes));bits=_mm_and_si128(_mm_srli_epi16(bits,shift),bit_mask);q=_mm_add_epi8(q,_mm_slli_epi16(bits,4));const __m512 weights=_mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q),ds),dm);for(int token=0;token<8;++token)sums[token][lanes/16]=_mm512_fmadd_ps(weights,_mm512_loadu_ps(inputs[token]+offset+lanes),sums[token][lanes/16]);}
        }
    }
    for(int token=0;token<8;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q6_dot_oct(const std::uint8_t*row_data,const float*const inputs[8],int elements,float outputs[8]){
    __m512 sums[8][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();const __m128i nibble_mask=_mm_set1_epi8(15),high_mask=_mm_set1_epi8(3);const __m512 offset32=_mm512_set1_ps(32.0f);
    for(int block=0;block<elements/256;++block){const auto*base=row_data+block*210;const auto*ql=base;const auto*qh=base+128;const auto*scales=reinterpret_cast<const std::int8_t*>(base+192);const float d=half_value(base+208);
        for(int half=0;half<2;++half)for(int segment=0;segment<4;++segment){const int q_offset=(segment==0||segment==2)?0:32;
            for(int lanes=0;lanes<32;lanes+=16){__m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(ql+half*64+q_offset+lanes));q=segment<2?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);__m128i high=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh+half*32+lanes));high=_mm_and_si128(_mm_srli_epi16(high,segment*2),high_mask);q=_mm_add_epi8(q,_mm_slli_epi16(high,4));const int scale_index=half*8+lanes/16+segment*2,index=block*256+half*128+segment*32+lanes;const __m512 weights=_mm512_mul_ps(_mm512_sub_ps(bytes_to_float(q),offset32),_mm512_set1_ps(d*scales[scale_index]));for(int token=0;token<8;++token)sums[token][lanes/16]=_mm512_fmadd_ps(weights,_mm512_loadu_ps(inputs[token]+index),sums[token][lanes/16]);}
        }
    }
    for(int token=0;token<8;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q8_dot_oct(const std::uint8_t*row_data,const float*const inputs[8],int elements,float outputs[8]){
    __m512 sums[8][2];for(auto&pair:sums)for(auto&sum:pair)sum=_mm512_setzero_ps();
    for(int block=0;block<elements/32;++block){const auto*base=row_data+block*34;const __m512 scale=_mm512_set1_ps(half_value(base));const __m256i quantized=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base+2));const __m512 weights[2]={_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized))),scale),_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized,1))),scale)};for(int token=0;token<8;++token)for(int half=0;half<2;++half)sums[token][half]=_mm512_fmadd_ps(weights[half],_mm512_loadu_ps(inputs[token]+block*32+half*16),sums[token][half]);}
    for(int token=0;token<8;++token)outputs[token]=_mm512_reduce_add_ps(_mm512_add_ps(sums[token][0],sums[token][1]));
}

void q4_dequant(const std::uint8_t*row_data,float*output,int elements){
    const __m128i nibble_mask=_mm_set1_epi8(15);
    for(int block=0;block<elements/256;++block){
        const auto*base=row_data+block*144;const float d=half_value(base),dmin=half_value(base+2);const auto*scales=base+4;const auto*quants=base+16;
        for(int group=0;group<4;++group)for(int sub=0;sub<2;++sub){
            const int index=group*2+sub;int scale,minimum;
            if(index<4){scale=scales[index]&63;minimum=scales[index+4]&63;}
            else{scale=(scales[index+4]&15)|((scales[index-4]>>6)<<4);minimum=(scales[index+4]>>4)|((scales[index]>>6)<<4);}
            const __m512 ds=_mm512_set1_ps(d*scale),dm=_mm512_set1_ps(dmin*minimum);
            for(int lanes=0;lanes<32;lanes+=16){
                __m128i q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(quants+group*32+lanes));
                q=sub==0?_mm_and_si128(q,nibble_mask):_mm_and_si128(_mm_srli_epi16(q,4),nibble_mask);
                _mm512_storeu_ps(output+block*256+group*64+sub*32+lanes,_mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q),ds),dm));
            }
        }
    }
}

void q5_dequant(const std::uint8_t* row_data, float* output, int elements) {
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i bit_mask = _mm_set1_epi8(1);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * 176;
        const float d = half_value(base);
        const float dmin = half_value(base + 2);
        const auto* scales = base + 4;
        const auto* high = base + 16;
        const auto* low = base + 48;
        float* destination = output + block * 256;
        for (int group = 0; group < 4; ++group) {
            for (int sub = 0; sub < 2; ++sub) {
                const int scale_index = group * 2 + sub;
                int scale;
                int minimum;
                if (scale_index < 4) {
                    scale = scales[scale_index] & 63;
                    minimum = scales[scale_index + 4] & 63;
                } else {
                    scale = (scales[scale_index + 4] & 15)
                        | ((scales[scale_index - 4] >> 6) << 4);
                    minimum = (scales[scale_index + 4] >> 4)
                        | ((scales[scale_index] >> 6) << 4);
                }
                const __m512 ds = _mm512_set1_ps(d * scale);
                const __m512 dm = _mm512_set1_ps(dmin * minimum);
                const int shift = 2 * group + sub;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(low + group * 32 + lanes)
                    );
                    q = sub == 0 ? _mm_and_si128(q, nibble_mask)
                                 : _mm_and_si128(_mm_srli_epi16(q, 4), nibble_mask);
                    __m128i bits = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(high + lanes)
                    );
                    bits = _mm_and_si128(_mm_srli_epi16(bits, shift), bit_mask);
                    q = _mm_add_epi8(q, _mm_slli_epi16(bits, 4));
                    _mm512_storeu_ps(
                        destination + group * 64 + sub * 32 + lanes,
                        _mm512_sub_ps(_mm512_mul_ps(bytes_to_float(q), ds), dm)
                    );
                }
            }
        }
    }
}

void q6_dequant(const std::uint8_t* row_data, float* output, int elements) {
    const __m128i nibble_mask = _mm_set1_epi8(15);
    const __m128i high_mask = _mm_set1_epi8(3);
    const __m512 offset = _mm512_set1_ps(32.0f);
    for (int block = 0; block < elements / 256; ++block) {
        const auto* base = row_data + block * 210;
        const auto* ql = base;
        const auto* qh = base + 128;
        const auto* scales = reinterpret_cast<const std::int8_t*>(base + 192);
        const float d = half_value(base + 208);
        float* destination = output + block * 256;
        for (int half = 0; half < 2; ++half) {
            for (int segment = 0; segment < 4; ++segment) {
                const int q_offset = (segment == 0 || segment == 2) ? 0 : 32;
                for (int lanes = 0; lanes < 32; lanes += 16) {
                    __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        ql + half * 64 + q_offset + lanes
                    ));
                    q = segment < 2 ? _mm_and_si128(q, nibble_mask)
                                    : _mm_and_si128(_mm_srli_epi16(q, 4), nibble_mask);
                    __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        qh + half * 32 + lanes
                    ));
                    high = _mm_and_si128(
                        _mm_srli_epi16(high, segment * 2), high_mask
                    );
                    q = _mm_add_epi8(q, _mm_slli_epi16(high, 4));
                    const int scale_index = half * 8 + lanes / 16 + segment * 2;
                    const __m512 factor = _mm512_set1_ps(d * scales[scale_index]);
                    _mm512_storeu_ps(
                        destination + half * 128 + segment * 32 + lanes,
                        _mm512_mul_ps(
                            _mm512_sub_ps(bytes_to_float(q), offset), factor
                        )
                    );
                }
            }
        }
    }
}

void q8_dequant(const std::uint8_t* row_data, float* output, int elements) {
    for (int block = 0; block < elements / 32; ++block) {
        const auto* base = row_data + block * 34;
        const __m512 scale = _mm512_set1_ps(half_value(base));
        const __m256i quantized = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base + 2)
        );
        _mm512_storeu_ps(
            output + block * 32,
            _mm512_mul_ps(_mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_castsi256_si128(quantized))
            ), scale)
        );
        _mm512_storeu_ps(
            output + block * 32 + 16,
            _mm512_mul_ps(_mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm256_extracti128_si256(quantized, 1))
            ), scale)
        );
    }
}

// f16 and bf16 rows: sixteen weights per convert, scalar tails so any row
// length is admissible (simd_dot_granule in flyweight_v2_bailing.hpp relies on
// that). The multi-input variants decode each weight vector once and apply it
// to all N activations, same as the quantized quad/oct kernels.
inline __m512 f16_sixteen(const std::uint8_t* pointer) {
    return _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer)));
}

inline __m512 bf16_sixteen(const std::uint8_t* pointer) {
    const __m256i bits =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pointer));
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

float bf16_scalar_value(const std::uint8_t* pointer) {
    std::uint16_t bits;
    std::memcpy(&bits, pointer, sizeof(bits));
    const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

template <bool kBf16>
float half_dot(const std::uint8_t* row, const float* input, int elements) {
    __m512 sum = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= elements; i += 16) {
        const __m512 weights =
            kBf16 ? bf16_sixteen(row + i * 2) : f16_sixteen(row + i * 2);
        sum = _mm512_fmadd_ps(weights, _mm512_loadu_ps(input + i), sum);
    }
    float total = _mm512_reduce_add_ps(sum);
    for (; i < elements; ++i) {
        const float weight = kBf16 ? bf16_scalar_value(row + i * 2)
                                   : half_value(row + i * 2);
        total += weight * input[i];
    }
    return total;
}

template <bool kBf16, int kTokens>
void half_dot_multi(const std::uint8_t* row, const float* const inputs[],
                    int elements, float outputs[]) {
    __m512 sums[kTokens];
    for (int token = 0; token < kTokens; ++token)
        sums[token] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= elements; i += 16) {
        const __m512 weights =
            kBf16 ? bf16_sixteen(row + i * 2) : f16_sixteen(row + i * 2);
        for (int token = 0; token < kTokens; ++token)
            sums[token] = _mm512_fmadd_ps(
                weights, _mm512_loadu_ps(inputs[token] + i), sums[token]);
    }
    for (int token = 0; token < kTokens; ++token)
        outputs[token] = _mm512_reduce_add_ps(sums[token]);
    for (; i < elements; ++i) {
        const float weight = kBf16 ? bf16_scalar_value(row + i * 2)
                                   : half_value(row + i * 2);
        for (int token = 0; token < kTokens; ++token)
            outputs[token] += weight * inputs[token][i];
    }
}

} // namespace

void qwen_quant_dot_two_rows_avx512(
    const std::uint8_t* first_row,
    const std::uint8_t* second_row,
    std::uint32_t type,
    const float* input,
    int elements,
    float* first_output,
    float* second_output
) {
    if (type == 17) {
        iq2xs_dot_two_rows(
            first_row, second_row, input, elements, *first_output, *second_output);
    } else if (type == 12) {
        q4_dot_two_rows(first_row, second_row, input, elements, *first_output, *second_output);
    } else if (type == 13) {
        q5_dot_two_rows(first_row, second_row, input, elements, *first_output, *second_output);
    } else if (type == 14) {
        q6_dot_two_rows(first_row, second_row, input, elements, *first_output, *second_output);
    } else if (type == 40) {
        nvfp4_dot_two_rows(
            first_row, second_row, input, elements, *first_output, *second_output);
    } else if (type == 8) {
        q8_dot_two_rows(first_row, second_row, input, elements, *first_output, *second_output);
    } else {
        // Same rule as qwen_quant_dot_avx512: an unknown type must not be
        // walked with Q8_0's stride.
        *first_output = 0.0f;
        *second_output = 0.0f;
    }
}

float qwen_iq_dot_avx512(
    const std::uint8_t* packed, std::uint32_t type, const float* input,
    int elements, std::uint64_t row
) {
    const auto at = [&](std::uint32_t block_bytes) {
        return packed + row * static_cast<std::uint64_t>(elements / 256) * block_bytes;
    };
    switch (type) {
        case 16: return iq_dot<16>(at(kIq2xxsBlockBytes), input, elements);
        case 17: return iq_dot<17>(at(kIq2xsBlockBytes), input, elements);
        case 18: return iq_dot<18>(at(kIq3xxsBlockBytes), input, elements);
        case 21: return iq_dot<21>(at(kIq3sBlockBytes), input, elements);
        case 22: return iq_dot<22>(at(kIq2sBlockBytes), input, elements);
        default: return 0.0f;   // see qwen_quant_dot_avx512
    }
}

float qwen_quant_dot_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    const float* input,
    int elements,
    std::uint64_t row
) {
    if (type == 1) {
        return half_dot<false>(
            packed + row * static_cast<std::uint64_t>(elements) * 2,
            input, elements);
    }
    if (type == 30) {
        return half_dot<true>(
            packed + row * static_cast<std::uint64_t>(elements) * 2,
            input, elements);
    }
    if (type == 2) {
        return q40_dot(
            packed + row * static_cast<std::uint64_t>(elements / 32) * 18,
            input, elements);
    }
    if (type == 42) {
        return q20_dot(
            packed + row * static_cast<std::uint64_t>(elements / 64) * 18,
            input, elements);
    }
    if (type == 20) {
        return iq4nl_dot(
            packed + row * static_cast<std::uint64_t>(elements / 32)
                * kIq4nlBlockBytes,
            input, elements);
    }
    if (type == 17) {
        return iq2xs_dot(
            packed + row * static_cast<std::uint64_t>(elements / 256)
                * kIq2xsBlockBytes,
            input, elements);
    }
    if (type == 10) {
        return q2_dot(packed + row * static_cast<std::uint64_t>(elements / 256) * kQ2KBlockBytes,
                      input, elements);
    }
    if (type == 11) {
        return q3_dot(packed + row * static_cast<std::uint64_t>(elements / 256) * kQ3KBlockBytes,
                      input, elements);
    }
    if (type == 12) {
        return q4_dot(packed + row * static_cast<std::uint64_t>(elements / 256) * 144,
                      input, elements);
    }
    if (type == 13) {
        return q5_dot(packed + row * static_cast<std::uint64_t>(elements / 256) * 176,
                      input, elements);
    }
    if (type == 14) {
        return q6_dot(packed + row * static_cast<std::uint64_t>(elements / 256) * 210,
                      input, elements);
    }
    if (type == 40) {
        return nvfp4_dot(
            packed + row * static_cast<std::uint64_t>(elements / 64) * 36,
            input, elements);
    }
    if (type == 8) {
        return q8_dot(packed + row * static_cast<std::uint64_t>(elements / 32) * 34,
                      input, elements);
    }
    // A type this dispatch does not know must not be read as Q8_0: the row
    // stride would be wrong and the walk runs past the tensor (an mmap'd
    // model file). The admission allowlists keep this unreachable; if one
    // ever slips, a zero output is diagnosable where an over-read is not.
    return 0.0f;
}

void qwen_quant_dot_rows_avx512(
    const std::uint8_t* packed, std::uint32_t type, const float* input,
    int elements, std::uint64_t first_row, int row_count, float* outputs
) {
    if (row_count < 1 || row_count > 4) {
        for (int row = 0; row < row_count; ++row)
            outputs[row] = qwen_quant_dot_avx512(
                packed, type, input, elements, first_row + row);
        return;
    }
    if (type == 17 && elements % 256 == 0) {
        const auto row_bytes =
            static_cast<std::uint64_t>(elements / 256) * kIq2xsBlockBytes;
        const auto* origin = packed + first_row * row_bytes;
        switch (row_count) {
            case 1: {
                const std::uint8_t* rows[1] = {origin};
                iq2xs_dot_rows<1>(rows, input, elements, outputs);
                break;
            }
            case 2: {
                const std::uint8_t* rows[2] = {origin, origin + row_bytes};
                iq2xs_dot_rows<2>(rows, input, elements, outputs);
                break;
            }
            case 3: {
                const std::uint8_t* rows[3] = {
                    origin, origin + row_bytes, origin + 2 * row_bytes};
                iq2xs_dot_rows<3>(rows, input, elements, outputs);
                break;
            }
            case 4: {
                const std::uint8_t* rows[4] = {
                    origin, origin + row_bytes, origin + 2 * row_bytes,
                    origin + 3 * row_bytes};
                iq2xs_dot_rows<4>(rows, input, elements, outputs);
                break;
            }
        }
        return;
    }
    if (type == 20 && elements % 32 == 0) {
        const auto row_bytes = static_cast<std::uint64_t>(elements / 32) * kIq4nlBlockBytes;
        const auto* first = packed + first_row * row_bytes;
        switch (row_count) {
            case 1: iq4nl_dot_rows<1>(first, row_bytes, input, elements, outputs); break;
            case 2: iq4nl_dot_rows<2>(first, row_bytes, input, elements, outputs); break;
            case 3: iq4nl_dot_rows<3>(first, row_bytes, input, elements, outputs); break;
            case 4: iq4nl_dot_rows<4>(first, row_bytes, input, elements, outputs); break;
        }
        return;
    }
    if (type != 12) {
        for (int row = 0; row < row_count; ++row)
            outputs[row] = qwen_quant_dot_avx512(
                packed, type, input, elements, first_row + row);
        return;
    }
    const auto row_bytes = static_cast<std::uint64_t>(elements / 256) * 144;
    const auto* first = packed + first_row * row_bytes;
    switch (row_count) {
        case 1: q4_dot_rows<1>(first, row_bytes, input, elements, outputs); break;
        case 2: q4_dot_rows<2>(first, row_bytes, input, elements, outputs); break;
        case 3: q4_dot_rows<3>(first, row_bytes, input, elements, outputs); break;
        case 4: q4_dot_rows<4>(first, row_bytes, input, elements, outputs); break;
    }
}

void qwen_quant_dot_pair_avx512(
    const std::uint8_t*packed,std::uint32_t type,const float*first,
    const float*second,int elements,std::uint64_t row,
    float*first_output,float*second_output
){
    if(type==1||type==30){const float*inputs[2]={first,second};float outputs[2]{};if(type==1)half_dot_multi<false,2>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);else half_dot_multi<true,2>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);*first_output=outputs[0];*second_output=outputs[1];}
    else if(type==17)iq2xs_dot_pair(packed+row*static_cast<std::uint64_t>(elements/256)*kIq2xsBlockBytes,first,second,elements,*first_output,*second_output);
    else if(type==12)q4_dot_pair(packed+row*static_cast<std::uint64_t>(elements/256)*144,first,second,elements,*first_output,*second_output);
    else if(type==13)q5_dot_pair(packed+row*static_cast<std::uint64_t>(elements/256)*176,first,second,elements,*first_output,*second_output);
    else if(type==14)q6_dot_pair(packed+row*static_cast<std::uint64_t>(elements/256)*210,first,second,elements,*first_output,*second_output);
    else if(type==40){const float*inputs[2]={first,second};float outputs[2]{};nvfp4_dot_multi<2>(packed+row*static_cast<std::uint64_t>(elements/64)*36,inputs,elements,outputs);*first_output=outputs[0];*second_output=outputs[1];}
    else if(type==8)q8_dot_pair(packed+row*static_cast<std::uint64_t>(elements/32)*34,first,second,elements,*first_output,*second_output);
    else{*first_output=0.0f;*second_output=0.0f;} // unknown type: never walk it as Q8_0
}

void qwen_quant_dot_quad_avx512(
    const std::uint8_t*packed,std::uint32_t type,const float*const inputs[4],
    int elements,std::uint64_t row,float outputs[4]
){
    if(type==1)half_dot_multi<false,4>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);
    else if(type==30)half_dot_multi<true,4>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);
    else if(type==12)q4_dot_multi<4>(packed+row*static_cast<std::uint64_t>(elements/256)*144,inputs,elements,outputs);
    else if(type==13)q5_dot_quad(packed+row*static_cast<std::uint64_t>(elements/256)*176,inputs,elements,outputs);
    else if(type==14)q6_dot_quad(packed+row*static_cast<std::uint64_t>(elements/256)*210,inputs,elements,outputs);
    else if(type==40)nvfp4_dot_multi<4>(packed+row*static_cast<std::uint64_t>(elements/64)*36,inputs,elements,outputs);
    else if(type==8)q8_dot_quad(packed+row*static_cast<std::uint64_t>(elements/32)*34,inputs,elements,outputs);
    else for(int i=0;i<4;++i)outputs[i]=0.0f; // unknown type: never walk it as Q8_0
}

void qwen_nvfp4_dot_words_avx512(
    const std::uint8_t* packed, const float* const* inputs, int words,
    int elements, std::uint64_t row, float* outputs
) {
    const auto* row_data = packed + row * static_cast<std::uint64_t>(elements / 64) * 36;
    if (words == 4) nvfp4_dot_words<4>(row_data, inputs, elements, outputs);
    else if (words == 3) nvfp4_dot_words<3>(row_data, inputs, elements, outputs);
    else if (words == 2) nvfp4_dot_words<2>(row_data, inputs, elements, outputs);
    else for (int word = 0; word < words; ++word)
        nvfp4_dot_words<1>(row_data, inputs + word, elements, outputs + word);
}

void qwen_quant_dot_oct_avx512(
    const std::uint8_t*packed,std::uint32_t type,const float*const inputs[8],
    int elements,std::uint64_t row,float outputs[8]
){
    if(type==1)half_dot_multi<false,8>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);
    else if(type==30)half_dot_multi<true,8>(packed+row*static_cast<std::uint64_t>(elements)*2,inputs,elements,outputs);
    else if(type==12)q4_dot_multi<8>(packed+row*static_cast<std::uint64_t>(elements/256)*144,inputs,elements,outputs);
    else if(type==13)q5_dot_oct(packed+row*static_cast<std::uint64_t>(elements/256)*176,inputs,elements,outputs);
    else if(type==14)q6_dot_oct(packed+row*static_cast<std::uint64_t>(elements/256)*210,inputs,elements,outputs);
    else if(type==40)nvfp4_dot_multi<8>(packed+row*static_cast<std::uint64_t>(elements/64)*36,inputs,elements,outputs);
    else if(type==8)q8_dot_oct(packed+row*static_cast<std::uint64_t>(elements/32)*34,inputs,elements,outputs);
    else for(int i=0;i<8;++i)outputs[i]=0.0f; // unknown type: never walk it as Q8_0
}

void qwen_dequant_row_avx512(
    const std::uint8_t* packed,
    std::uint32_t type,
    int elements,
    std::uint64_t row,
    float* output
) {
    if (type == 10) {
        q2_dequant(packed + row * static_cast<std::uint64_t>(elements / 256) * kQ2KBlockBytes,
                   output, elements);
    } else if (type == 11) {
        q3_dequant(packed + row * static_cast<std::uint64_t>(elements / 256) * kQ3KBlockBytes,
                   output, elements);
    } else if (type == 12) {
        q4_dequant(packed + row * static_cast<std::uint64_t>(elements / 256) * 144,
                   output, elements);
    } else if (type == 13) {
        q5_dequant(packed + row * static_cast<std::uint64_t>(elements / 256) * 176,
                   output, elements);
    } else if (type == 14) {
        q6_dequant(packed + row * static_cast<std::uint64_t>(elements / 256) * 210,
                   output, elements);
    } else if (type == 40) {
        nvfp4_dequant(
            packed + row * static_cast<std::uint64_t>(elements / 64) * 36,
            output, elements);
    } else if (type == 8) {
        q8_dequant(packed + row * static_cast<std::uint64_t>(elements / 32) * 34,
                   output, elements);
    } else if (type == 20) {
        iq4nl_dequant(
            packed + row * static_cast<std::uint64_t>(elements / 32)
                * kIq4nlBlockBytes,
            output, elements);
    } else {
        // Unknown type: never walk it as Q8_0.
        std::fill(output, output + elements, 0.0f);
    }
}

// CONTRACT: `elements` must be a multiple of 32 -- the tail loop below steps
// two 16-lane vectors per iteration with no remainder handling, so a width
// that violates this reads past every input. Callers gate on it today; a new
// caller must too.
void qwen_f32_dot_multi_avx512(
    const float* row,
    const float* const* inputs,
    int count,
    int elements,
    float* outputs
) {
    int token = 0;
    for (; token + 4 <= count; token += 4) {
        const float* a = inputs[token];
        const float* b = inputs[token + 1];
        const float* c = inputs[token + 2];
        const float* d = inputs[token + 3];
        __m512 sum_a = _mm512_setzero_ps(), sum_b = _mm512_setzero_ps();
        __m512 sum_c = _mm512_setzero_ps(), sum_d = _mm512_setzero_ps();
        for (int index = 0; index < elements; index += 16) {
            const __m512 weights = _mm512_loadu_ps(row + index);
            sum_a = _mm512_fmadd_ps(weights, _mm512_loadu_ps(a + index), sum_a);
            sum_b = _mm512_fmadd_ps(weights, _mm512_loadu_ps(b + index), sum_b);
            sum_c = _mm512_fmadd_ps(weights, _mm512_loadu_ps(c + index), sum_c);
            sum_d = _mm512_fmadd_ps(weights, _mm512_loadu_ps(d + index), sum_d);
        }
        outputs[token] = _mm512_reduce_add_ps(sum_a);
        outputs[token + 1] = _mm512_reduce_add_ps(sum_b);
        outputs[token + 2] = _mm512_reduce_add_ps(sum_c);
        outputs[token + 3] = _mm512_reduce_add_ps(sum_d);
    }
    for (; token < count; ++token) {
        const float* vector = inputs[token];
        __m512 sum0 = _mm512_setzero_ps(), sum1 = _mm512_setzero_ps();
        for (int index = 0; index < elements; index += 32) {
            sum0 = _mm512_fmadd_ps(
                _mm512_loadu_ps(row + index), _mm512_loadu_ps(vector + index), sum0
            );
            sum1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(row + index + 16),
                _mm512_loadu_ps(vector + index + 16), sum1
            );
        }
        outputs[token] = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
    }
}

// Register-blocked expert GEMM: out[i*count + j] = dot(weights[i], inputs[j]).
// A 4-weight-row x 5-token tile keeps 20 accumulators live (constant loop bounds
// so they stay in zmm registers) and reuses each activation load across 4 rows
// and each weight load across 5 tokens, so the ~256 KB activation block is read
// from L2 count/5 times instead of once per output row. ~2-2.8x over the
// GEMV-per-row path (768x2048, 32 tokens: 82 -> 175/227 GFLOP/s single-thread).
void qwen_f32_gemm_rows_avx512(
    const float* weights, int mr, const float* const* inputs,
    int count, int elements, float* out
) {
    if (mr == 4) {
        int j = 0;
        for (; j + 5 <= count; j += 5) {
            const float* x[5] = {
                inputs[j], inputs[j + 1], inputs[j + 2], inputs[j + 3],
                inputs[j + 4]
            };
            __m512 acc[4][5];
            for (int i = 0; i < 4; ++i)
                for (int t = 0; t < 5; ++t) acc[i][t] = _mm512_setzero_ps();
            for (int k = 0; k < elements; k += 16) {
                const __m512 xv[5] = {
                    _mm512_loadu_ps(x[0] + k), _mm512_loadu_ps(x[1] + k),
                    _mm512_loadu_ps(x[2] + k), _mm512_loadu_ps(x[3] + k),
                    _mm512_loadu_ps(x[4] + k)
                };
                for (int i = 0; i < 4; ++i) {
                    const __m512 w = _mm512_loadu_ps(weights + i * elements + k);
                    for (int t = 0; t < 5; ++t)
                        acc[i][t] = _mm512_fmadd_ps(w, xv[t], acc[i][t]);
                }
            }
            for (int i = 0; i < 4; ++i)
                for (int t = 0; t < 5; ++t)
                    out[i * count + j + t] = _mm512_reduce_add_ps(acc[i][t]);
        }
        for (; j < count; ++j) {
            const float* v = inputs[j];
            __m512 acc[4];
            for (int i = 0; i < 4; ++i) acc[i] = _mm512_setzero_ps();
            for (int k = 0; k < elements; k += 16) {
                const __m512 xv = _mm512_loadu_ps(v + k);
                for (int i = 0; i < 4; ++i)
                    acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(weights + i * elements + k), xv, acc[i]);
            }
            for (int i = 0; i < 4; ++i) out[i * count + j] = _mm512_reduce_add_ps(acc[i]);
        }
        return;
    }
    // Row-block tail (mr < 4): fall back to the single-row multi-token dot.
    for (int i = 0; i < mr; ++i)
        qwen_f32_dot_multi_avx512(
            weights + static_cast<std::size_t>(i) * elements, inputs, count,
            elements, out + static_cast<std::size_t>(i) * count
        );
}

void qwen_stream_copy_avx512(void* destination, const void* source, std::uint64_t bytes) {
    auto* out = static_cast<char*>(destination);
    const auto* in = static_cast<const char*>(source);
    std::uint64_t at = 0;
    for (; at + 256 <= bytes; at += 256) {
        const __m512i a = _mm512_loadu_si512(in + at);
        const __m512i b = _mm512_loadu_si512(in + at + 64);
        const __m512i c = _mm512_loadu_si512(in + at + 128);
        const __m512i d = _mm512_loadu_si512(in + at + 192);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + at), a);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + at + 64), b);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + at + 128), c);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + at + 192), d);
    }
    for (; at + 64 <= bytes; at += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + at), _mm512_loadu_si512(in + at));
    _mm_sfence();
}
