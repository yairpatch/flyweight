// Vectorized IQ dot products against the scalar reference.
//
// The IQ codebook formats decode a branch per weight in scalar form, which made
// low-bit MoE decode compute-bound. The AVX2 kernels replace that with a sign
// mask and a widening load, and they reassociate the group scale out of the
// inner accumulation, so they are not bit-identical to the scalar path -- but
// they must agree to float rounding, and any layout mistake shows up far above
// that. Random blocks cover every grid entry and sign pattern in aggregate.

#include "qwen_cpu_kernel.h"
#include "qwen_kquant.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

// Detected locally rather than by linking the dispatch translation unit, which
// would drag in the whole q4 kernel chain for one predicate. MSVC has no
// __builtin_cpu_supports, so it reads the leaves directly -- including the
// OSXSAVE and XCR0 checks that the builtin folds in, since an OS that does not
// save the wide state will fault on the first kernel instruction.
bool avx2_available() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuid(registers, 1);
    if ((registers[2] & (1 << 27)) == 0) return false;  // OSXSAVE
    if ((registers[2] & (1 << 28)) == 0) return false;  // AVX
    if ((_xgetbv(0) & 0x6) != 0x6) return false;        // XMM and YMM saved
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;              // AVX2
#else
    return __builtin_cpu_supports("avx2");
#endif
#else
    return false;
#endif
}

bool avx512_available() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuid(registers, 1);
    if ((registers[2] & (1 << 27)) == 0) return false;  // OSXSAVE
    if ((_xgetbv(0) & 0xe6) != 0xe6) return false;      // ZMM state saved
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 16)) != 0             // AVX-512F
        && (registers[1] & (1 << 30)) != 0;            // AVX-512BW
#else
    return __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512bw");
#endif
#else
    return false;
#endif
}

namespace {

int failures = 0;

void expect_close(const char* label, float actual, float expected, float scale) {
    // The vectorized kernels hoist the group scale out of the inner
    // accumulation, so they sum in a different order than the scalar path and
    // are not bit-identical. Tolerance rides on the accumulated magnitude
    // rather than the result: a dot of thousands of terms can cancel to near
    // zero while its terms are large, and a relative test would be meaningless
    // there. A layout error lands orders of magnitude outside this.
    const float tolerance = 1e-5f * (scale > 1.0f ? scale : 1.0f);
    if (std::fabs(actual - expected) <= tolerance) return;
    std::fprintf(
        stderr, "%s: vectorized %.9g vs scalar %.9g (tolerance %.3g)\n",
        label, actual, expected, tolerance);
    ++failures;
}

void check(const char* label, std::uint32_t type, std::uint32_t block_bytes,
           float (*scalar)(const std::uint8_t*, const float*, int, std::uint64_t),
           int block_elements = 256) {
    constexpr int kElements = 3072;   // one real expert row width
    constexpr int kRows = 6;
    std::mt19937 generator(1234u + type);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> activation(0.0f, 1.0f);

    const std::size_t blocks = kElements / block_elements;
    std::vector<std::uint8_t> packed(blocks * block_bytes * kRows);
    for (auto& value : packed) value = static_cast<std::uint8_t>(byte(generator));
    // Random bytes in the block scale would be an arbitrary fp16, including the
    // all-ones exponents that mean Inf and NaN. Everything else stays random so
    // grid indices and sign patterns are covered exhaustively in aggregate.
    const std::uint16_t block_scale = 0x2E66;  // ~0.1 in fp16
    for (int row = 0; row < kRows; ++row)
        for (std::size_t block = 0; block < blocks; ++block)
            std::memcpy(
                packed.data() + (row * blocks + block) * block_bytes,
                &block_scale, sizeof(block_scale));
    std::vector<float> input(kElements);
    for (auto& value : input) value = activation(generator);
    std::vector<float> second_input(input.rbegin(), input.rend());
    // Bound on the accumulated magnitude: every IQ magnitude is under 256 and
    // the group scale under 8, which is what the tolerance is measured against.
    float scale = 0.0f;
    for (const float value : input) scale += std::fabs(value);
    scale *= 0.1f * 256.0f * 8.0f;

    for (int row = 0; row < kRows; ++row) {
        const float expected = scalar(packed.data(), input.data(), kElements, row);
        const float actual = qwen_quant_dot_avx2(
            packed.data(), type, input.data(), kElements, row);
        char name[64];
        std::snprintf(name, sizeof(name), "%s row %d", label, row);
        expect_close(name, actual, expected, scale);
        if ((type == 16 || type == 17 || type == 18 || type == 21 || type == 22) &&
            avx512_available()) {
            const float wide = qwen_iq_dot_avx512(
                packed.data(), type, input.data(), kElements, row);
            std::snprintf(name, sizeof(name), "%s AVX-512 one-row %d", label, row);
            expect_close(name, wide, expected, scale);
        }
        if (type == 17 && avx512_available()) {
            const float wide = qwen_quant_dot_avx512(
                packed.data(), type, input.data(), kElements, row);
            std::snprintf(name, sizeof(name), "%s AVX-512 row %d", label, row);
            expect_close(name, wide, expected, scale);
            const int other_row = (row + 1) % kRows;
            const float other_expected = scalar(
                packed.data(), input.data(), kElements, other_row);
            const std::size_t row_bytes = blocks * block_bytes;
            float pair_first = 0.0f, pair_second = 0.0f;
            qwen_quant_dot_two_rows_avx512(
                packed.data() + row * row_bytes,
                packed.data() + other_row * row_bytes,
                type, input.data(), kElements, &pair_first, &pair_second);
            std::snprintf(name, sizeof(name), "%s AVX-512 fused first %d", label, row);
            expect_close(name, pair_first, expected, scale);
            std::snprintf(name, sizeof(name), "%s AVX-512 fused second %d", label, row);
            expect_close(name, pair_second, other_expected, scale);
            const float second_expected = scalar(
                packed.data(), second_input.data(), kElements, row);
            qwen_quant_dot_pair_avx512(
                packed.data(), type, input.data(), second_input.data(),
                kElements, row, &pair_first, &pair_second);
            std::snprintf(name, sizeof(name), "%s AVX-512 input pair first %d", label, row);
            expect_close(name, pair_first, expected, scale);
            std::snprintf(name, sizeof(name), "%s AVX-512 input pair second %d", label, row);
            expect_close(name, pair_second, second_expected, scale);
        }
    }
}

} // namespace

int main() {
    if (!avx2_available()) {
        std::fprintf(stderr, "AVX2 unavailable; skipping IQ SIMD contract\n");
        return 0;
    }
    check("iq2xs", 17, kIq2xsBlockBytes, qwen_iq2xs_dot_row);
    check("iq3xxs", 18, kIq3xxsBlockBytes, qwen_iq3xxs_dot_row);
    check("iq2s", 22, kIq2sBlockBytes, qwen_iq2s_dot_row);
    check("iq3s", 21, kIq3sBlockBytes, qwen_iq3s_dot_row);
    check("iq4xs", 23, kIq4xsBlockBytes, qwen_iq4xs_dot_row);
    check("iq1s", 19, kIq1sBlockBytes, qwen_iq1s_dot_row);
    // IQ1_M's f16 scale is four nibbles in the scale halfwords, not the
    // leading two bytes check() pins, so a random block is an arbitrary
    // exponent. Pin those nibbles to 1.0 and leave the grid random.
    {
        constexpr int kElements = 3072;
        constexpr int kRows = 6;
        std::mt19937 generator(1234u + 29);
        std::uniform_int_distribution<int> byte(0, 255);
        std::normal_distribution<float> activation(0.0f, 1.0f);
        const std::size_t blocks = kElements / 256;
        std::vector<std::uint8_t> packed(blocks * kIq1mBlockBytes * kRows);
        for (auto& value : packed) value = static_cast<std::uint8_t>(byte(generator));
        constexpr std::uint16_t kOne = 0x3c00;
        for (std::size_t base = 0; base + kIq1mBlockBytes <= packed.size();
             base += kIq1mBlockBytes) {
            for (int half = 0; half < 4; ++half) {
                std::uint16_t word;
                std::memcpy(&word, packed.data() + base + 48 + half * 2, 2);
                const std::uint16_t nibble =
                    static_cast<std::uint16_t>((kOne >> (4 * half)) & 0xf);
                word = static_cast<std::uint16_t>((word & 0x0fff) | (nibble << 12));
                std::memcpy(packed.data() + base + 48 + half * 2, &word, 2);
            }
        }
        std::vector<float> input(kElements);
        for (auto& value : input) value = activation(generator);
        float scale = 0.0f;
        for (const float value : input) scale += std::fabs(value);
        scale *= 256.0f * 8.0f;
        for (int row = 0; row < kRows; ++row) {
            const float expected =
                qwen_iq1m_dot_row(packed.data(), input.data(), kElements, row);
            const float actual = qwen_quant_dot_avx2(
                packed.data(), 29, input.data(), kElements, row);
            char name[64];
            std::snprintf(name, sizeof(name), "iq1m row %d", row);
            expect_close(name, actual, expected, scale);
        }
        std::vector<float> decoded(kElements, 0.0f);
        qwen_dequant_row_avx2(packed.data(), 29, kElements, 0, decoded.data());
        for (int i = 0; i < kElements; ++i) {
            const float got = decoded[static_cast<std::size_t>(i)];
            const float want = qwen_iq1m_value(packed.data(), static_cast<std::uint64_t>(i));
            if (std::fabs(got - want) > 1e-5f * std::max(1.0f, std::fabs(want))) {
                std::fprintf(stderr, "iq1m dequant[%d]: %.9g vs %.9g\n", i, got, want);
                ++failures;
                break;
            }
        }
    }
    // The vectorized row decoders feed the chunked-prefill GEMM; pin them
    // element-for-element against the scalar value decoders.
    {
        std::mt19937 generator(4321u);
        std::uniform_int_distribution<int> byte(0, 255);
        auto dequant_check = [&](const char* label, std::uint32_t type,
                                 std::uint32_t block_bytes, int block_elements,
                                 float (*scalar)(const std::uint8_t*, std::uint64_t)) {
            const int elements = type == 20 ? 640 : 2560;
            std::vector<std::uint8_t> packed(
                static_cast<std::size_t>(elements / block_elements) * block_bytes);
            for (auto& value : packed)
                value = static_cast<std::uint8_t>(byte(generator));
            const std::uint16_t block_scale = 0x2E66;
            for (std::size_t block = 0; block * block_bytes < packed.size(); ++block)
                std::memcpy(packed.data() + block * block_bytes, &block_scale, 2);
            std::vector<float> decoded(elements, 0.0f);
            qwen_dequant_row_avx2(packed.data(), type, elements, 0, decoded.data());
            for (int i = 0; i < elements; ++i) {
                const float expected = scalar(packed.data(), i);
                if (std::fabs(decoded[i] - expected) >
                    1e-5f * std::max(1.0f, std::fabs(expected))) {
                    std::fprintf(stderr, "%s dequant[%d]: %.9g vs %.9g\n",
                                 label, i, decoded[i], expected);
                    ++failures;
                    break;
                }
            }
            // IQ4_NL and Q8_0 are the flat-block types the AVX-512 dequant
            // table admits (super-block IQ formats stay on AVX2 / VNNI).
            if (avx512_available() && (type == 20 || type == 8)) {
                std::vector<float> decoded512(elements, 0.0f);
                qwen_dequant_row_avx512(
                    packed.data(), type, elements, 0, decoded512.data());
                for (int i = 0; i < elements; ++i) {
                    if (std::fabs(decoded512[i] - decoded[i]) >
                        1e-5f * std::max(1.0f, std::fabs(decoded[i]))) {
                        std::fprintf(stderr,
                                     "%s avx512 dequant[%d]: %.9g vs avx2 %.9g\n",
                                     label, i, decoded512[i], decoded[i]);
                        ++failures;
                        break;
                    }
                }
            }
        };
        dequant_check("iq1s", 19, kIq1sBlockBytes, 256, qwen_iq1s_value);
        dequant_check("iq4nl", 20, kIq4nlBlockBytes, 32, qwen_iq4nl_value);
        dequant_check("iq2xxs", 16, kIq2xxsBlockBytes, 256, qwen_iq2xxs_value);
        dequant_check("iq2xs", 17, kIq2xsBlockBytes, 256, qwen_iq2xs_value);
        dequant_check("iq3xxs", 18, kIq3xxsBlockBytes, 256, qwen_iq3xxs_value);
        dequant_check("iq3s", 21, kIq3sBlockBytes, 256, qwen_iq3s_value);
        dequant_check("iq4xs", 23, kIq4xsBlockBytes, 256, qwen_iq4xs_value);
        // Q8_0's admission is %32, for the 640-wide expert down rows.
        dequant_check("q8", 8, 34, 32, qwen_q8_value);
    }
    // 32-element native blocks, and 640-wide rows in the wild: the
    // admission gates on %32, so the contract runs the same width.
    check("iq4nl", 20, kIq4nlBlockBytes, qwen_iq4nl_dot_row, 32);
    // The multi-token entry the quad/oct expert dots take. IQ3_S is pinned
    // here because nothing else covers qwen_quant_dot_iq_multi_avx2 directly;
    // the second packed row and row=1 exercise the row-offset addressing.
    {
        std::mt19937 generator(9876u);
        std::uniform_int_distribution<int> byte(0, 255);
        std::normal_distribution<float> activation(0.0f, 1.0f);
        const int elements = 2560;
        const std::size_t blocks = elements / 256;
        std::vector<std::uint8_t> packed(blocks * kIq3sBlockBytes * 2);
        for (auto& value : packed)
            value = static_cast<std::uint8_t>(byte(generator));
        const std::uint16_t block_scale = 0x2E66;
        for (std::size_t block = 0; block * kIq3sBlockBytes < packed.size();
             ++block)
            std::memcpy(packed.data() + block * kIq3sBlockBytes, &block_scale, 2);
        std::vector<float> vectors(8 * elements);
        for (auto& value : vectors) value = activation(generator);
        const float* inputs[8];
        for (int token = 0; token < 8; ++token)
            inputs[token] = vectors.data() + token * elements;
        for (const int tokens : {4, 8}) {
            float outputs[8]{};
            if (!qwen_quant_dot_iq_multi_avx2(packed.data(), 21, inputs, tokens,
                                              elements, 1, outputs)) {
                std::fprintf(stderr,
                             "iq3s multi %d-token kernel not admitted\n", tokens);
                ++failures;
                continue;
            }
            for (int token = 0; token < tokens; ++token) {
                const float expected = qwen_iq3s_dot_row(
                    packed.data(), inputs[token], elements, 1);
                float scale = 0.0f;
                for (int i = 0; i < elements; ++i)
                    scale += std::fabs(inputs[token][i]);
                scale *= 0.1f * 256.0f * 8.0f;
                char name[64];
                std::snprintf(name, sizeof(name), "iq3s multi %d token %d",
                              tokens, token);
                expect_close(name, outputs[token], expected, scale);
            }
        }
    }
    if (failures) {
        std::fprintf(stderr, "%d IQ SIMD mismatches\n", failures);
        return 1;
    }
    std::printf("IQ SIMD contract OK\n");
    return 0;
}
