// NVFP4 expert kernels on the decode step's Q8 path: nvfp4_q8_grouped_swiglu
// and nvfp4_q8_grouped_down_tile against a reference decoded here in double.
//
// The Q8 kernels decode a 32-value group to int8 (twice an E2M1 code, with
// half the block's UE4M3 scale) and take dp4a against an int8-quantized
// activation, so they agree with the float kernels only to the activation's
// quantization. The bound below is relative to the products' magnitude, as
// qwen_iq_kernel_contract's is, at a tolerance that covers int8 rounding of
// the activations (about 1/254 per value, before cancellation) and fails on
// any layout slip, which is off by O(1).
//
// What this pins that nothing else did:
//  * nvfp4_q8_decode's nibble order and per-16 scales on the decode-shaped
//    grouped kernels (the routed MMQ uses it on another tile walk);
//  * the role-scale tables (weight_scale_2) reach gate and up before the
//    SiLU, indexed by the route, and are not applied by the down kernel;
//  * rows whose width is not a multiple of 256 (q8_weight_row's tail is half
//    a 36-byte block);
//  * a verify pass's shared form: the lists qwen_doorbell_publish_rows makes of
//    the cached experts, and nvfp4_q8_shared_swiglu reading each one once, on
//    any grid, against nvfp4_q8_grouped_swiglu reading it for every word.
// The float kernel runs on the same inputs at the float tolerance, which keeps
// the reference decoder here honest about the format.
//
// The corpus kernels compiled here are the same CUDA text the GPU compiles.

#include <flyweight_backend.hpp>
#include <flyweight_cpu_kernels_api.hpp>
#include <flyweight_cpu_shim_geometry.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
int flyweight_cpu_launch_named(const char*, std::uint32_t, std::uint32_t,
                               std::uint32_t, std::uint32_t, std::uint64_t,
                               void**);
}

namespace {

constexpr int kBlockValues = 64;
constexpr int kBlockBytes = 36;
constexpr double kE2m1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

// Unsigned E4M3, bias 7: the per-16 block scale.
double ue4m3(std::uint8_t bits) {
    const int exponent = (bits >> 3) & 15, mantissa = bits & 7;
    if (exponent == 0) return mantissa / 512.0;
    return std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

// Value `index` of an NVFP4 row: four scale bytes, then four 8-byte
// sub-blocks of 16 values; element j sits in the low nibble of byte j for
// j < 8 and in the high nibble of byte j - 8 otherwise.
double nvfp4_at(const std::uint8_t* row, int index) {
    const std::uint8_t* block = row + (index / kBlockValues) * kBlockBytes;
    const int offset = index % kBlockValues, sub = offset / 16, within = offset % 16;
    const std::uint8_t byte = block[4 + sub * 8 + (within & 7)];
    const int code = within < 8 ? (byte & 15) : (byte >> 4);
    const double magnitude = kE2m1[code & 7];
    return ue4m3(block[sub]) * ((code & 8) ? -magnitude : magnitude);
}

void fill_nvfp4(std::mt19937& rng, std::vector<std::uint8_t>& bytes) {
    std::uniform_int_distribution<int> byte(0, 255);
    // Scales between 2^-3 and 2^2, the range real checkpoints sit in.
    std::uniform_int_distribution<int> scale(0x20, 0x48);
    for (std::size_t at = 0; at < bytes.size(); at += kBlockBytes) {
        for (int s = 0; s < 4; ++s) bytes[at + s] = static_cast<std::uint8_t>(scale(rng));
        for (int b = 4; b < kBlockBytes; ++b) bytes[at + b] = static_cast<std::uint8_t>(byte(rng));
    }
}

int report(const char* what, double worst, double tolerance) {
    const bool ok = worst <= tolerance;
    std::printf("  %-44s %s (worst %.3e, tol %.0e)\n", what, ok ? "OK  " : "FAIL",
                worst, tolerance);
    return ok ? 0 : 1;
}

// Gate/up then down, decode form (one token, `experts` table entries, every
// table entry its own expert matrix and role scales).
int check(int hidden, int intermediate, int experts, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> real(-1.0f, 1.0f);
    std::uniform_real_distribution<float> positive(0.25f, 4.0f);
    const std::size_t gu_bytes =
        static_cast<std::size_t>(hidden) / kBlockValues * kBlockBytes * intermediate;
    const std::size_t down_bytes =
        static_cast<std::size_t>(intermediate) / kBlockValues * kBlockBytes * hidden;
    std::vector<std::uint8_t> gate(gu_bytes * experts), up(gu_bytes * experts),
        down(down_bytes * experts);
    fill_nvfp4(rng, gate);
    fill_nvfp4(rng, up);
    fill_nvfp4(rng, down);
    std::vector<float> input(hidden), gate_scales(experts), up_scales(experts),
        weights(experts);
    for (auto& v : input) v = real(rng);
    for (auto& v : gate_scales) v = positive(rng);
    for (auto& v : up_scales) v = positive(rng);
    for (auto& v : weights) v = positive(rng) * 0.25f;
    std::vector<unsigned long long> gate_ptrs(experts), up_ptrs(experts), down_ptrs(experts);
    for (int e = 0; e < experts; ++e) {
        gate_ptrs[e] = reinterpret_cast<unsigned long long>(gate.data() + e * gu_bytes);
        up_ptrs[e] = reinterpret_cast<unsigned long long>(up.data() + e * gu_bytes);
        down_ptrs[e] = reinterpret_cast<unsigned long long>(down.data() + e * down_bytes);
    }

    // Reference, in double: activated[e][r] and output[r].
    const std::size_t gu_row = static_cast<std::size_t>(hidden) / kBlockValues * kBlockBytes;
    const std::size_t down_row = static_cast<std::size_t>(intermediate) / kBlockValues * kBlockBytes;
    std::vector<double> ref_act(static_cast<std::size_t>(experts) * intermediate),
        act_bound(ref_act.size()), ref_out(hidden, 0.0), out_bound(hidden, 0.0);
    for (int e = 0; e < experts; ++e)
        for (int r = 0; r < intermediate; ++r) {
            double g = 0, u = 0, gm = 0, um = 0;
            for (int i = 0; i < hidden; ++i) {
                const double gv = nvfp4_at(gate.data() + e * gu_bytes + r * gu_row, i) * input[i];
                const double uv = nvfp4_at(up.data() + e * gu_bytes + r * gu_row, i) * input[i];
                g += gv; u += uv; gm += std::fabs(gv); um += std::fabs(uv);
            }
            g *= gate_scales[e]; gm *= gate_scales[e];
            u *= up_scales[e]; um *= up_scales[e];
            const double silu = g / (1.0 + std::exp(-g));
            ref_act[e * intermediate + r] = silu * u;
            act_bound[e * intermediate + r] = std::fmax(1.0, gm * std::fabs(u) + std::fabs(silu) * um);
        }

    int failures = 0;
    char label[96];
    // The float kernel against the reference: the decoder above is the format.
    {
        std::vector<float> activated(ref_act.size(), 0.0f);
        const unsigned long long *g = gate_ptrs.data(), *u = up_ptrs.data();
        const float* v = input.data();
        float* out = activated.data();
        const float *gs = gate_scales.data(), *us = up_scales.data();
        int in = hidden, on = intermediate, ex = experts;
        void* args[] = {&g, &u, &v, &out, &in, &on, &ex, &gs, &us};
        flyweight_cpu_launch_named("nvfp4_grouped_swiglu", intermediate, experts, 256, 0, 0, args);
        double worst = 0;
        for (std::size_t k = 0; k < ref_act.size(); ++k)
            worst = std::fmax(worst, std::fabs(activated[k] - ref_act[k]) / act_bound[k]);
        std::snprintf(label, sizeof label, "nvfp4_grouped_swiglu %dx%d", hidden, intermediate);
        failures += report(label, worst, 1e-5);
    }

    // The Q8 path, as qwen_launch_nvfp4_q8_experts drives it.
    std::vector<std::int8_t> q8(hidden);
    std::vector<std::uint16_t> q8_scales(hidden / 32);
    {
        const float* in_ptr = input.data();
        std::int8_t* q = q8.data();
        std::uint16_t* qs = q8_scales.data();
        int width = hidden;
        void* args[] = {&in_ptr, &q, &qs, &width};
        flyweight_cpu_launch_named("quantize_q8_blocks", hidden / 32, 1, 32, 0, 0, args);
    }
    const std::uint32_t block = static_cast<std::uint32_t>(
        std::min(128, std::max(32, (hidden / 32 + 31) / 32 * 32)));
    std::vector<float> activated(ref_act.size(), 0.0f);
    {
        const unsigned long long *g = gate_ptrs.data(), *u = up_ptrs.data();
        const std::int8_t* v = q8.data();
        const std::uint16_t* vs = q8_scales.data();
        float* out = activated.data();
        const int* counts = nullptr;
        const float *gs = gate_scales.data(), *us = up_scales.data();
        int in = hidden, on = intermediate, ex = experts, tk = 0, rw = 1, stride = hidden / 32;
        void* args[] = {&g, &u, &v, &vs, &out, &in, &on, &ex, &counts, &tk, &rw, &stride, &gs, &us};
        flyweight_cpu_launch_named("nvfp4_q8_grouped_swiglu", intermediate, experts, block, 0, 0, args);
        double worst = 0;
        for (std::size_t k = 0; k < ref_act.size(); ++k)
            worst = std::fmax(worst, std::fabs(activated[k] - ref_act[k]) / act_bound[k]);
        std::snprintf(label, sizeof label, "nvfp4_q8_grouped_swiglu %dx%d", hidden, intermediate);
        failures += report(label, worst, 1e-2);
    }

    // Down, over the kernel's own activations (so this pins the down kernel,
    // not the swiglu's rounding): output[r] = sum_e w_e * down_e[r] . act_e.
    for (int e = 0; e < experts; ++e)
        for (int r = 0; r < hidden; ++r) {
            double dot = 0, mag = 0;
            for (int i = 0; i < intermediate; ++i) {
                const double p = nvfp4_at(down.data() + e * down_bytes + r * down_row, i) *
                                 activated[e * intermediate + i];
                dot += p; mag += std::fabs(p);
            }
            ref_out[r] += weights[e] * dot;
            out_bound[r] += weights[e] * mag;
        }
    const int stride = (intermediate / 32) * 2;
    std::vector<std::int8_t> eq8(static_cast<std::size_t>(experts) * intermediate);
    std::vector<std::uint16_t> eq8_scales(static_cast<std::size_t>(experts) * stride);
    {
        const float* a = activated.data();
        std::int8_t* q = eq8.data();
        std::uint16_t* qs = eq8_scales.data();
        int width = intermediate, scale_stride = stride;
        void* args[] = {&a, &q, &qs, &width, &scale_stride};
        flyweight_cpu_launch_named("quantize_q8_blocks_rows", (intermediate + 255) / 256,
                                   experts, 256, 0, 0, args);
    }
    {
        std::vector<float> output(hidden, 0.0f);
        const unsigned long long* d = down_ptrs.data();
        const std::int8_t* v = eq8.data();
        const std::uint16_t* vs = eq8_scales.data();
        float* out = output.data();
        const float* w = weights.data();
        const int* counts = nullptr;
        int in = intermediate, on = hidden, tk = 0, ex = experts, scale_stride = stride;
        void* args[] = {&d, &v, &vs, &out, &w, &counts, &in, &on, &tk, &ex, &scale_stride};
        // Blocks that cover every (expert, group) item, and one that walks
        // them; then the doorbell's form, with the count read from memory.
        const int device_count = experts;
        for (const std::uint32_t down_block : {128u, 64u, 32u}) {
            for (const bool counted : {false, true}) {
                std::fill(output.begin(), output.end(), 0.0f);
                counts = counted ? &device_count : nullptr;
                tk = counted ? experts + 1 : 0;
                ex = counted ? 0 : experts;
                flyweight_cpu_launch_named("nvfp4_q8_grouped_down_tile", hidden / 4, 1,
                                           down_block, 0, 0, args);
                double worst = 0;
                for (int r = 0; r < hidden; ++r)
                    worst = std::fmax(worst, std::fabs(output[r] - ref_out[r]) / std::fmax(1.0, out_bound[r]));
                std::snprintf(label, sizeof label, "nvfp4_q8_grouped_down_tile %dx%d b%u%s",
                              intermediate, hidden, down_block, counted ? " counted" : "");
                failures += report(label, worst, 1e-2);
            }
        }
    }
    return failures;
}

// `rows` words routed among `experts` experts, of which a share is cached:
// publish splits them, then the grouped kernel (once per word) and the shared
// one (once per expert) must fill the same entries with the same values.
int check_shared(int hidden, int intermediate, int rows, int top_k, int experts,
                 double cached, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> real(-1.0f, 1.0f);
    std::uniform_real_distribution<float> positive(0.25f, 4.0f);
    const int routes = rows * top_k;
    const std::size_t row_bytes = static_cast<std::size_t>(hidden) / kBlockValues * kBlockBytes;
    const std::size_t role_bytes = row_bytes * intermediate;
    const std::size_t down_bytes =
        static_cast<std::size_t>(intermediate) / kBlockValues * kBlockBytes * hidden;
    const std::size_t slot_size = 2 * role_bytes + down_bytes;
    // The cached experts, in slots of their own order.
    std::vector<std::int32_t> table(experts, -1), order(experts);
    for (int e = 0; e < experts; ++e) order[e] = e;
    std::shuffle(order.begin(), order.end(), rng);
    const int slots = static_cast<int>(cached * experts);
    for (int slot = 0; slot < slots; ++slot) table[order[slot]] = slot;
    std::vector<std::uint8_t> cache(slot_size * std::max(1, slots));
    fill_nvfp4(rng, cache);
    std::vector<std::int32_t> ids(routes);
    for (int row = 0; row < rows; ++row) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int rank = 0; rank < top_k; ++rank) ids[row * top_k + rank] = order[rank];
    }
    std::vector<float> weights(routes), input(static_cast<std::size_t>(rows) * hidden),
        role_scales(2 * experts);
    for (auto& v : weights) v = positive(rng);
    for (auto& v : input) v = real(rng);
    for (auto& v : role_scales) v = positive(rng);

    // qwen_doorbell_publish_rows, as qwen_doorbell_publish_layer launches it.
    std::vector<unsigned long long> gate_ptrs(64), up_ptrs(64), down_ptrs(64);
    std::vector<float> hit_weights(64), gate_scales(64), up_scales(64), host_weights(64),
        host_input(input.size());
    std::vector<std::int32_t> counts(8), host_ids(64), host_slots(64), start(65, -1), entries(64, -1);
    std::uint32_t host_seq = 0, seq = 0;
    std::int32_t distinct = -1;
    {
        const std::int32_t *id = ids.data(), *tb = table.data();
        const float *w = weights.data(), *in = input.data(), *rs = role_scales.data();
        unsigned long long base = reinterpret_cast<unsigned long long>(cache.data()),
            stride = slot_size, up_at = role_bytes, down_at = 2 * role_bytes;
        unsigned long long *g = gate_ptrs.data(), *u = up_ptrs.data(), *d = down_ptrs.data();
        float *hw = hit_weights.data(), *out_w = host_weights.data(), *out_in = host_input.data(),
              *gs = gate_scales.data(), *us = up_scales.data();
        std::int32_t *c = counts.data(), *out_id = host_ids.data(), *out_slot = host_slots.data(),
                     *st = start.data(), *en = entries.data(), *n = &distinct;
        std::uint32_t *hs = &host_seq, *sq = &seq;
        int tk = top_k, hd = hidden, ex = experts, rw = rows;
        void* args[] = {&id, &w, &in, &tb, &base, &stride, &up_at, &down_at, &g, &u, &d, &hw, &c,
                        &out_id, &out_w, &out_slot, &out_in, &hs, &sq, &tk, &hd, &ex, &rs, &gs, &us,
                        &rw, &st, &en, &n};
        flyweight_cpu_launch_named("qwen_doorbell_publish_rows", 1, 1, 256, 0, 0, args);
    }
    int failures = 0;
    char label[96];
    // The lists: every cached route once, beside the others of its expert.
    {
        int wrong = distinct < 0 || distinct > routes ? 1 : 0, hits = 0;
        for (const int count : counts) hits += count;
        std::vector<int> seen(64, 0);
        std::vector<unsigned long long> experts_seen;
        if (!wrong) wrong += start[0] != 0 || start[distinct] != hits;
        for (int e = 0; !wrong && e < distinct; ++e) {
            if (start[e + 1] <= start[e]) { ++wrong; break; }
            const auto expert = gate_ptrs[entries[start[e]]];
            for (const auto other : experts_seen) wrong += other == expert;
            experts_seen.push_back(expert);
            for (int at = start[e]; at < start[e + 1]; ++at) {
                const int entry = entries[at];
                if (entry < 0 || entry >= routes || entry % top_k >= counts[entry / top_k]) { ++wrong; break; }
                wrong += seen[entry]++ != 0 || gate_ptrs[entry] != expert;
            }
        }
        std::snprintf(label, sizeof label, "experts of %d words, %d of %d cached", rows, slots, experts);
        failures += report(label, wrong, 0);
    }

    std::vector<std::int8_t> q8(input.size());
    const int scale_stride = (hidden / 32) * 2;
    std::vector<std::uint16_t> q8_scales(static_cast<std::size_t>(rows) * scale_stride);
    {
        const float* in = input.data();
        std::int8_t* q = q8.data();
        std::uint16_t* qs = q8_scales.data();
        int width = hidden, stride = scale_stride;
        void* args[] = {&in, &q, &qs, &width, &stride};
        flyweight_cpu_launch_named("quantize_q8_blocks_rows", (hidden + 255) / 256, rows, 256, 0, 0, args);
    }
    const std::uint32_t block = static_cast<std::uint32_t>(
        std::min(128, std::max(32, (hidden / 32 + 31) / 32 * 32)));
    const float untouched = -7.0f;
    std::vector<float> grouped(static_cast<std::size_t>(routes) * intermediate, untouched);
    const unsigned long long *g = gate_ptrs.data(), *u = up_ptrs.data();
    const std::int8_t* v = q8.data();
    const std::uint16_t* vs = q8_scales.data();
    const float *gs = gate_scales.data(), *us = up_scales.data();
    int in = hidden, on = intermediate, tk = top_k, rw = rows, stride = scale_stride, no_experts = 0;
    {
        float* out = grouped.data();
        const std::int32_t* c = counts.data();
        void* args[] = {&g, &u, &v, &vs, &out, &in, &on, &no_experts, &c, &tk, &rw, &stride, &gs, &us};
        flyweight_cpu_launch_named("nvfp4_q8_grouped_swiglu", intermediate, routes, block, 0, 0, args);
    }
    for (const std::uint32_t blocks : {1u, 37u, 4096u}) {
        std::vector<float> shared(grouped.size(), untouched);
        float* out = shared.data();
        const std::int32_t *st = start.data(), *en = entries.data(), *n = &distinct;
        void* args[] = {&g, &u, &st, &en, &n, &v, &vs, &out, &in, &on, &tk, &stride, &gs, &us};
        flyweight_cpu_launch_named("nvfp4_q8_shared_swiglu", blocks, 1, block, 0, 0, args);
        double worst = 0;
        for (std::size_t k = 0; k < grouped.size(); ++k) {
            const bool empty = grouped[k] == untouched;
            worst = std::fmax(worst, empty != (shared[k] == untouched) ? 1.0
                : std::fabs(shared[k] - grouped[k]) / std::fmax(1.0, std::fabs(grouped[k])));
        }
        std::snprintf(label, sizeof label, "nvfp4_q8_shared_swiglu %dx%d, %d words, grid %u",
                      hidden, intermediate, rows, blocks);
        // The device gives the same bits; a host compiler may fuse a
        // multiply-add in one kernel and not in the other.
        failures += report(label, worst, 1e-4);
    }
    return failures;
}

}  // namespace

int main() {
    std::printf("NVFP4 Q8 expert kernel contract (corpus CUDA vs double reference)\n");
    int failures = 0;
    // The Qwen4-35B-A3B shape, scaled down: whole 256-value rows both ways.
    failures += check(512, 256, 3, 20261214);
    // Rows with a tail: 320 = 256 + 64 and 192 = three blocks, no full 256.
    failures += check(320, 192, 4, 20261215);
    // A verify pass. Eight words over ten experts put more than four words on
    // one, which the kernel takes in turns; then nothing cached at all.
    failures += check_shared(512, 64, 2, 8, 24, 0.7, 20261228);
    failures += check_shared(320, 192, 5, 4, 12, 0.6, 20261229);
    failures += check_shared(2048, 32, 8, 8, 10, 0.8, 20261230);
    failures += check_shared(512, 64, 3, 8, 24, 0.0, 20261231);
    if (failures) std::printf("%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}
