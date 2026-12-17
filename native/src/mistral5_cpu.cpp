#include "mistral5_cpu.h"

#include "flyweight_gpu_driver.h"
#include "flyweight_v2_mistral5.hpp"

namespace flyweight::v2::mistral5 {

void pair_lanes(const float* input, int elements, float* output) {
    for (int block = 0; block < elements; block += 32)
        for (int lane = 0; lane < 16; ++lane) {
            output[block + lane] = input[block + 2 * lane];
            output[block + 16 + lane] = input[block + 2 * lane + 1];
        }
}

void mxfp4_decode_rows_scalar(const Mxfp4View& view, std::int64_t first_row, int rows,
                              float* output) {
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        for (int b = 0; b < blocks; ++b) {
            const float scale = e8m0_value(scales[static_cast<std::size_t>(b) * view.scale_stride]);
            const auto* packed = codes + static_cast<std::size_t>(b) * view.code_stride;
            for (int lane = 0; lane < 16; ++lane) {
                output[lane] = kE2M1[packed[lane] & 15] * scale;
                output[lane + 16] = kE2M1[packed[lane] >> 4] * scale;
            }
            output += 32;
        }
    }
}

void mxfp4_dot_rows_scalar(const Mxfp4View& view, std::int64_t first_row, int rows,
                           const float* input, float* output) {
    const int blocks = static_cast<int>(view.elements / 32);
    for (int r = 0; r < rows; ++r) {
        const auto* codes = view.row_codes(first_row + r);
        const auto* scales = view.row_scales(first_row + r);
        float total = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const auto* packed = codes + static_cast<std::size_t>(b) * view.code_stride;
            const float* x = input + b * 32;
            float block = 0.0f;
            for (int lane = 0; lane < 16; ++lane)
                block += kE2M1[packed[lane] & 15] * x[lane] +
                         kE2M1[packed[lane] >> 4] * x[lane + 16];
            total += block * e8m0_value(scales[static_cast<std::size_t>(b) * view.scale_stride]);
        }
        output[r] = total;
    }
}

void relu2_clamped_scalar(float* values, int count, float clamp) {
    for (int i = 0; i < count; ++i) values[i] = relu2_clamped(values[i], clamp);
}

void mxfp4_dot_rows(const Mxfp4View& view, std::int64_t first_row, int rows,
                    const float* input, float* output) {
    const auto features = flyweight_cpu_features();
    if (features & 2u) return mxfp4_dot_rows_avx512(view, first_row, rows, input, output);
    if (features & 1u) return mxfp4_dot_rows_avx2(view, first_row, rows, input, output);
    mxfp4_dot_rows_scalar(view, first_row, rows, input, output);
}

void mxfp4_decode_rows(const Mxfp4View& view, std::int64_t first_row, int rows,
                       float* output) {
    const auto features = flyweight_cpu_features();
    if (features & 2u) return mxfp4_decode_rows_avx512(view, first_row, rows, output);
    if (features & 1u) return mxfp4_decode_rows_avx2(view, first_row, rows, output);
    mxfp4_decode_rows_scalar(view, first_row, rows, output);
}

void relu2_clamped_inplace(float* values, int count, float clamp) {
    const auto features = flyweight_cpu_features();
    if (features & 2u) return relu2_clamped_avx512(values, count, clamp);
    if (features & 1u) return relu2_clamped_avx2(values, count, clamp);
    relu2_clamped_scalar(values, count, clamp);
}

}  // namespace flyweight::v2::mistral5
