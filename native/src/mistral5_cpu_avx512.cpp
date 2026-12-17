#include "mistral5_cpu.h"

#include <immintrin.h>

namespace flyweight::v2::mistral5 {
namespace {

// One 32-value block without its scale. vpermps reads only the low four bits
// of each index, so the widened bytes index the table as they are for the low
// nibbles and after a shift for the high ones: no masking.
inline void block_codes(const std::uint8_t* packed, __m512 table, __m512& low, __m512& high) {
    const __m512i bytes = _mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed)));
    low = _mm512_permutexvar_ps(bytes, table);
    high = _mm512_permutexvar_ps(_mm512_srli_epi32(bytes, 4), table);
}

inline __m512 block_scale(const std::uint8_t* scale) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_set1_epi32(*scale), 23));
}

inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(x, _mm512_set1_ps(88.0f));
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

}  // namespace

void mxfp4_dot_rows_avx512(const Mxfp4View& view, std::int64_t first_row, int rows,
                           const float* input, float* output) {
    const __m512 table = _mm512_loadu_ps(kE2M1);
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        // The next row but one: the hardware streamer follows a row, not the
        // jump between an expert's planes.
        _mm_prefetch(reinterpret_cast<const char*>(codes) +
                         2 * static_cast<std::size_t>(blocks) * view.code_stride,
                     _MM_HINT_T0);
        __m512 sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                          _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int b = 0; b < blocks; ++b) {
            __m512 low, high;
            block_codes(codes + static_cast<std::size_t>(b) * view.code_stride, table, low, high);
            const __m512 block = _mm512_fmadd_ps(
                high, _mm512_loadu_ps(input + b * 32 + 16),
                _mm512_mul_ps(low, _mm512_loadu_ps(input + b * 32)));
            sums[b & 3] = _mm512_fmadd_ps(
                block, block_scale(scales + static_cast<std::size_t>(b) * view.scale_stride),
                sums[b & 3]);
        }
        output[r] = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_add_ps(sums[0], sums[1]), _mm512_add_ps(sums[2], sums[3])));
    }
}

void mxfp4_decode_rows_avx512(const Mxfp4View& view, std::int64_t first_row, int rows,
                              float* output) {
    const __m512 table = _mm512_loadu_ps(kE2M1);
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        for (int b = 0; b < blocks; ++b, output += 32) {
            __m512 low, high;
            block_codes(codes + static_cast<std::size_t>(b) * view.code_stride, table, low, high);
            const __m512 scale =
                block_scale(scales + static_cast<std::size_t>(b) * view.scale_stride);
            _mm512_storeu_ps(output, _mm512_mul_ps(low, scale));
            _mm512_storeu_ps(output + 16, _mm512_mul_ps(high, scale));
        }
    }
}

// tanh as Cephes splits it: a polynomial below 0.625, where 1 - 2/(e^2x + 1)
// would cancel, and that form above.
void relu2_clamped_avx512(float* values, int count, float clamp) {
    const __m512 zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1.0f);
    const __m512 ceiling = _mm512_set1_ps(clamp);
    const __m512 inverse = _mm512_set1_ps(clamp > 0.0f ? 1.0f / clamp : 0.0f);
    for (int i = 0; i < count; i += 16) {
        const int left = count - i;
        const __mmask16 lanes = left >= 16 ? 0xFFFF : static_cast<__mmask16>((1u << left) - 1u);
        __m512 x = _mm512_max_ps(_mm512_maskz_loadu_ps(lanes, values + i), zero);
        if (clamp > 0.0f) {
            const __m512 y = _mm512_mul_ps(x, inverse);
            const __m512 z = _mm512_mul_ps(y, y);
            __m512 p = _mm512_set1_ps(-5.70498872745e-3f);
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(2.06390887954e-2f));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-5.37397155531e-2f));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.33314422036e-1f));
            p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-3.33332819422e-1f));
            __m512 t = _mm512_fmadd_ps(_mm512_mul_ps(p, z), y, y);
            const __mmask16 large = _mm512_cmp_ps_mask(y, _mm512_set1_ps(0.625f), _CMP_GE_OQ);
            if (large) {
                const __m512 e = exp_ps(_mm512_add_ps(y, y));
                t = _mm512_mask_sub_ps(
                    t, large, one,
                    _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, one)));
            }
            x = _mm512_mul_ps(t, ceiling);
        }
        _mm512_mask_storeu_ps(values + i, lanes, _mm512_mul_ps(x, x));
    }
}

}  // namespace flyweight::v2::mistral5
