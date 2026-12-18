#pragma once

// The host kernels behind Mistral 5's routed experts: MXFP4 weights, f32
// activations, and the clamped squared ReLU between the two projections.
//
// Activations stay f32 on purpose. An MXFP4 block is 32 values behind one
// scale, so an integer dot has to leave the integer domain every 32 lanes, and
// counted in uops that costs what the float FMAs do. Quantizing the activation
// would buy nothing and lose its tails, which squaring makes long.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace flyweight::v2::mistral5 {

// A matrix of MXFP4 rows. Every 32-value block is 16 code bytes and one E8M0
// scale byte; the strides say how far apart successive blocks' are, which is
// the whole difference between the two layouts in circulation:
//
//   ggml type 39         scale and codes interleaved, 17 bytes a block
//   Mistral safetensors  a code plane (stride 16) and a scale plane (stride 1)
//
// The low nibble of code byte i multiplies input[i] and the high nibble
// input[i + 16] -- ggml's lane order. The safetensors pack neighbours into one
// byte instead, so its callers hand over activations passed through
// `pair_lanes`, which costs one shuffle per vector rather than one per row.
struct Mxfp4View {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    std::uint32_t code_stride = 17;
    std::uint32_t scale_stride = 17;
    std::uint32_t elements = 0;  // per row, a multiple of 32

    const std::uint8_t* row_codes(std::int64_t row) const {
        return codes + row * static_cast<std::int64_t>(elements / 32) * code_stride;
    }
    const std::uint8_t* row_scales(std::int64_t row) const {
        return scales + row * static_cast<std::int64_t>(elements / 32) * scale_stride;
    }
};

// Reorder each 32-value block as [even lanes][odd lanes].
void pair_lanes(const float* input, int elements, float* output);

// output[r] = dot(row first_row + r, input).
void mxfp4_dot_rows(const Mxfp4View& view, std::int64_t first_row, int rows,
                    const float* input, float* output);
// output[r][elements], in the view's own lane order.
void mxfp4_decode_rows(const Mxfp4View& view, std::int64_t first_row, int rows,
                       float* output);
// values[i] = relu2_clamped(values[i], clamp).
void relu2_clamped_inplace(float* values, int count, float clamp);
// `count` MXFP4 blocks in ggml's lane order (byte j holding lanes j and
// j + 16), whose codes and scale bytes are `stride` apart, rewritten as the
// device stores them: 16 code bytes a block with neighbouring lanes sharing a
// byte, and the scales in a plane of their own.
void mxfp4_pair_blocks(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t stride,
                       std::size_t count, std::uint8_t* out_codes, std::uint8_t* out_scales);

// The per-ISA forms, for the dispatchers above and the contract test. Feature
// bits are flyweight_cpu_features()'s: 1 = AVX2, 2 = AVX-512.
void mxfp4_dot_rows_scalar(const Mxfp4View&, std::int64_t, int, const float*, float*);
void mxfp4_dot_rows_avx2(const Mxfp4View&, std::int64_t, int, const float*, float*);
void mxfp4_dot_rows_avx512(const Mxfp4View&, std::int64_t, int, const float*, float*);
void mxfp4_decode_rows_scalar(const Mxfp4View&, std::int64_t, int, float*);
void mxfp4_decode_rows_avx2(const Mxfp4View&, std::int64_t, int, float*);
void mxfp4_decode_rows_avx512(const Mxfp4View&, std::int64_t, int, float*);
void relu2_clamped_scalar(float*, int, float);
void mxfp4_pair_blocks_scalar(const std::uint8_t*, const std::uint8_t*, std::size_t, std::size_t,
                              std::uint8_t*, std::uint8_t*);
void mxfp4_pair_blocks_avx2(const std::uint8_t*, const std::uint8_t*, std::size_t, std::size_t,
                            std::uint8_t*, std::uint8_t*);
void relu2_clamped_avx2(float*, int, float);
void relu2_clamped_avx512(float*, int, float);

// E8M0 is a bare exponent, so widening it is a shift. 0 stands for 2^-127,
// which this rounds to zero; nothing a trained weight holds is that small.
inline float e8m0_value(std::uint8_t exponent) {
    const std::uint32_t bits = static_cast<std::uint32_t>(exponent) << 23;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// E2M1, by code.
inline constexpr float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

}  // namespace flyweight::v2::mistral5
