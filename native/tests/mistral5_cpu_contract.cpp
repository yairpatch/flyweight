// Mistral 5's MXFP4 expert kernels, every ISA path against a double reference,
// in both block layouts.

#include "mistral5_cpu.h"
#include "flyweight_v2_mistral5.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

// The dispatchers in mistral5_cpu.cpp ask for this; the contract calls the
// per-ISA forms itself, so the answer only has to link.
extern "C" std::uint32_t flyweight_cpu_features() {
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 1);
    if (!(registers[2] & (1 << 27))) return 0;
    const auto state = _xgetbv(0);
    __cpuidex(registers, 7, 0);
    std::uint32_t features = 0;
    if ((state & 0x6) == 0x6 && (registers[1] & (1 << 5))) features |= 1u;
    if ((state & 0xe6) == 0xe6 && (registers[1] & (1 << 16))) features |= 2u;
    return features;
#elif defined(__x86_64__)
    std::uint32_t features = 0;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) features |= 1u;
    if (__builtin_cpu_supports("avx512f")) features |= 2u;
    return features;
#else
    return 0;
#endif
}

namespace m5 = flyweight::v2::mistral5;

namespace {

int failures = 0;

void check(const char* what, double got, double want, double tolerance) {
    if (std::fabs(got - want) <= tolerance) return;
    if (++failures <= 20) std::printf("%s: got %.9g, want %.9g\n", what, got, want);
}

using Dot = void (*)(const m5::Mxfp4View&, std::int64_t, int, const float*, float*);
using Decode = void (*)(const m5::Mxfp4View&, std::int64_t, int, float*);
using Activate = void (*)(float*, int, float);

}  // namespace

int main() {
    const auto features = flyweight_cpu_features();
    struct Path { const char* name; std::uint32_t needs; Dot dot; Decode decode; Activate activate; };
    const Path paths[] = {
        {"scalar", 0, m5::mxfp4_dot_rows_scalar, m5::mxfp4_decode_rows_scalar, m5::relu2_clamped_scalar},
        {"avx2", 1, m5::mxfp4_dot_rows_avx2, m5::mxfp4_decode_rows_avx2, m5::relu2_clamped_avx2},
        {"avx512", 2, m5::mxfp4_dot_rows_avx512, m5::mxfp4_decode_rows_avx512, m5::relu2_clamped_avx512},
    };
    std::mt19937 random(5);
    constexpr int kRows = 7;
    for (const int elements : {32, 96, 768}) {
        const int blocks = elements / 32;
        std::vector<std::uint8_t> code(static_cast<std::size_t>(kRows) * elements);
        std::vector<std::uint8_t> exponent(static_cast<std::size_t>(kRows) * blocks);
        for (auto& value : code) value = static_cast<std::uint8_t>(random() & 15);
        for (auto& value : exponent) value = static_cast<std::uint8_t>(112 + random() % 20);
        std::vector<float> input(elements), paired(elements);
        for (auto& value : input)
            value = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 250.0f;
        m5::pair_lanes(input.data(), elements, paired.data());

        // The same weights in ggml's interleaved blocks and in Mistral's planes.
        std::vector<std::uint8_t> ggml(static_cast<std::size_t>(kRows) * blocks * 17);
        std::vector<std::uint8_t> plane(static_cast<std::size_t>(kRows) * blocks * 16);
        std::vector<double> want(kRows, 0.0);
        const auto weight = [&](int row, int column) {
            return static_cast<double>(m5::kE2M1[code[static_cast<std::size_t>(row) * elements + column]]) *
                   std::ldexp(1.0, exponent[static_cast<std::size_t>(row) * blocks + column / 32] - 127);
        };
        double magnitude = 0.0;
        for (int row = 0; row < kRows; ++row) {
            for (int b = 0; b < blocks; ++b) {
                const auto* v = code.data() + static_cast<std::size_t>(row) * elements + b * 32;
                auto* block = ggml.data() + (static_cast<std::size_t>(row) * blocks + b) * 17;
                auto* bytes = plane.data() + (static_cast<std::size_t>(row) * blocks + b) * 16;
                block[0] = exponent[static_cast<std::size_t>(row) * blocks + b];
                for (int lane = 0; lane < 16; ++lane) {
                    block[1 + lane] = static_cast<std::uint8_t>(v[lane] | v[lane + 16] << 4);
                    bytes[lane] = static_cast<std::uint8_t>(v[2 * lane] | v[2 * lane + 1] << 4);
                }
            }
            for (int column = 0; column < elements; ++column) {
                want[row] += weight(row, column) * input[column];
                magnitude = std::max(magnitude, std::fabs(weight(row, column) * input[column]));
            }
        }
        // Staging an expert for the device turns the first layout into the second.
        using Pair = void (*)(const std::uint8_t*, const std::uint8_t*, std::size_t, std::size_t,
                              std::uint8_t*, std::uint8_t*);
        const struct { const char* name; std::uint32_t needs; Pair pair; } pairs[] = {
            {"pair scalar", 0, m5::mxfp4_pair_blocks_scalar},
            {"pair avx2", 1, m5::mxfp4_pair_blocks_avx2},
        };
        for (const auto& pair : pairs) {
            if (pair.needs && !(features & pair.needs)) continue;
            std::vector<std::uint8_t> codes(plane.size(), 0xAA), scales(exponent.size(), 0xAA);
            pair.pair(ggml.data() + 1, ggml.data(), 17, exponent.size(), codes.data(), scales.data());
            for (std::size_t i = 0; i < codes.size(); ++i) check(pair.name, codes[i], plane[i], 0.0);
            for (std::size_t i = 0; i < scales.size(); ++i) check(pair.name, scales[i], exponent[i], 0.0);
        }
        const m5::Mxfp4View interleaved{ggml.data() + 1, ggml.data(), 17, 17,
                                        static_cast<std::uint32_t>(elements)};
        const m5::Mxfp4View planar{plane.data(), exponent.data(), 16, 1,
                                   static_cast<std::uint32_t>(elements)};
        for (const auto& path : paths) {
            if (path.needs && !(features & path.needs)) continue;
            std::vector<float> got(kRows - 1), decoded(static_cast<std::size_t>(kRows - 1) * elements);
            for (const bool ggml_layout : {true, false}) {
                const auto& view = ggml_layout ? interleaved : planar;
                // From row 1, so a kernel that ignores first_row fails.
                path.dot(view, 1, kRows - 1, ggml_layout ? input.data() : paired.data(), got.data());
                for (int r = 0; r + 1 < kRows; ++r)
                    check(path.name, got[r], want[r + 1], 1e-6 * elements * magnitude);
                path.decode(view, 1, kRows - 1, decoded.data());
                for (int r = 0; r + 1 < kRows; ++r)
                    for (int lane = 0; lane < elements; ++lane) {
                        const int in_block = lane % 32, base = lane - in_block;
                        const int column = ggml_layout ? lane
                            : base + (in_block < 16 ? 2 * in_block : 2 * (in_block - 16) + 1);
                        check(path.name, decoded[static_cast<std::size_t>(r) * elements + lane],
                              weight(r + 1, column), 0.0);
                    }
            }
        }
    }
    for (const auto& path : paths) {
        if (path.needs && !(features & path.needs)) continue;
        for (const float clamp : {16.0f, 0.0f}) {
            std::vector<float> values;
            for (int i = -300; i <= 3000; ++i) values.push_back(static_cast<float>(i) * 0.0371f);
            const auto input = values;
            path.activate(values.data(), static_cast<int>(values.size()), clamp);
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double x = std::max(0.0, static_cast<double>(input[i]));
                const double y = clamp > 0.0f ? clamp * std::tanh(x / clamp) : x;
                check(path.name, values[i], y * y, 1e-6 * std::max(1e-6, y * y));
            }
        }
    }
    if (failures) {
        std::printf("%d mistral5 cpu contract failures\n", failures);
        return 1;
    }
    std::printf("mistral5 cpu contract passed (features %u)\n", features);
    return 0;
}
