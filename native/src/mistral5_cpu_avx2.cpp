#include "mistral5_cpu.h"

#include <immintrin.h>
#include <cstdint>

namespace flyweight::v2::mistral5 {
namespace {

// Twice the E2M1 value, which is what makes the codebook fit in bytes. The
// halving goes into the scale.
alignas(16) constexpr std::int8_t kDoubledCodes[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline void block_codes(const std::uint8_t* packed, __m256 out[4]) {
    const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(kDoubledCodes));
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i low = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
    const __m128i high =
        _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
    out[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low));
    out[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(low, 8)));
    out[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high));
    out[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(high, 8)));
}

inline float horizontal_sum(__m256 v) {
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
}

inline __m256 exp_ps(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i power = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(power));
}

}  // namespace

void mxfp4_dot_rows_avx2(const Mxfp4View& view, std::int64_t first_row, int rows,
                         const float* input, float* output) {
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        __m256 sums[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int b = 0; b < blocks; ++b) {
            __m256 code[4];
            block_codes(codes + static_cast<std::size_t>(b) * view.code_stride, code);
            const float* x = input + b * 32;
            __m256 block = _mm256_mul_ps(code[0], _mm256_loadu_ps(x));
            block = _mm256_fmadd_ps(code[1], _mm256_loadu_ps(x + 8), block);
            block = _mm256_fmadd_ps(code[2], _mm256_loadu_ps(x + 16), block);
            block = _mm256_fmadd_ps(code[3], _mm256_loadu_ps(x + 24), block);
            const __m256 scale = _mm256_set1_ps(
                0.5f * e8m0_value(scales[static_cast<std::size_t>(b) * view.scale_stride]));
            sums[b & 1] = _mm256_fmadd_ps(block, scale, sums[b & 1]);
        }
        output[r] = horizontal_sum(_mm256_add_ps(sums[0], sums[1]));
    }
}

void mxfp4_decode_rows_avx2(const Mxfp4View& view, std::int64_t first_row, int rows,
                            float* output) {
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        for (int b = 0; b < blocks; ++b, output += 32) {
            __m256 code[4];
            block_codes(codes + static_cast<std::size_t>(b) * view.code_stride, code);
            const __m256 scale = _mm256_set1_ps(
                0.5f * e8m0_value(scales[static_cast<std::size_t>(b) * view.scale_stride]));
            for (int part = 0; part < 4; ++part)
                _mm256_storeu_ps(output + part * 8, _mm256_mul_ps(code[part], scale));
        }
    }
}

void relu2_clamped_avx2(float* values, int count, float clamp) {
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const __m256 ceiling = _mm256_set1_ps(clamp);
    const __m256 inverse = _mm256_set1_ps(clamp > 0.0f ? 1.0f / clamp : 0.0f);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 x = _mm256_max_ps(_mm256_loadu_ps(values + i), zero);
        if (clamp > 0.0f) {
            const __m256 y = _mm256_mul_ps(x, inverse);
            const __m256 z = _mm256_mul_ps(y, y);
            __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
            __m256 t = _mm256_fmadd_ps(_mm256_mul_ps(p, z), y, y);
            const __m256 large = _mm256_cmp_ps(y, _mm256_set1_ps(0.625f), _CMP_GE_OQ);
            if (_mm256_movemask_ps(large)) {
                const __m256 e = exp_ps(_mm256_add_ps(y, y));
                t = _mm256_blendv_ps(
                    t,
                    _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f),
                                                     _mm256_add_ps(e, one))),
                    large);
            }
            x = _mm256_mul_ps(t, ceiling);
        }
        _mm256_storeu_ps(values + i, _mm256_mul_ps(x, x));
    }
    if (i < count) relu2_clamped_scalar(values + i, count - i, clamp);
}

// Low nibbles hold lanes 0-15 and high nibbles 16-31; multiplying neighbours
// by 1 and 16 and adding (maddubs) packs lanes 2k and 2k + 1 into one byte.
void mxfp4_pair_blocks_avx2(const std::uint8_t* codes, const std::uint8_t* scales,
                            std::size_t stride, std::size_t count, std::uint8_t* out_codes,
                            std::uint8_t* out_scales) {
    const __m128i mask = _mm_set1_epi8(0x0f), weights = _mm_set1_epi16(0x1001);
    // The output goes to a staging buffer the device reads, not this core: streaming
    // stores skip reading each line in first, a quarter of the traffic.
    const bool stream = (reinterpret_cast<std::uintptr_t>(out_codes) & 15) == 0;
    for (std::size_t i = 0; i < count; ++i) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i * stride));
        const __m128i low = _mm_maddubs_epi16(_mm_and_si128(bytes, mask), weights);
        const __m128i high =
            _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask), weights);
        auto* to = reinterpret_cast<__m128i*>(out_codes + i * 16);
        if (stream) _mm_stream_si128(to, _mm_packus_epi16(low, high));
        else _mm_storeu_si128(to, _mm_packus_epi16(low, high));
        out_scales[i] = scales[i * stride];
    }
    if (stream) _mm_sfence();
}

}  // namespace flyweight::v2::mistral5
