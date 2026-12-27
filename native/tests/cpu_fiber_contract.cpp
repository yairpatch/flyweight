// The CPU backend's fiber scheduler on its own: what a lane keeps across a
// barrier, and which lanes a barrier waits for. The kernel contracts cover the
// same ground, but a switch that loses a register shows there as a wrong
// number somewhere in a kernel.

#include <flyweight_cpu_shim_geometry.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace flyweight::cpu;

namespace {

int failures = 0;

void expect(bool ok, const char* what, unsigned int threads) {
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s (%u threads)\n", what, threads);
}

struct Lanes {
    explicit Lanes(unsigned int threads) : slot(threads), good(threads, 0) {}
    std::vector<std::uint64_t> slot;
    std::vector<unsigned char> good;
    bool all_good() const {
        for (const auto one : good)
            if (!one) return false;
        return true;
    }
};

// Enough live values to need every callee-saved register and the stack too.
void keeps_its_values(void* payload) {
    auto& lanes = *static_cast<Lanes*>(payload);
    const unsigned int self = t_thread_index.x;
    const auto count = static_cast<unsigned int>(lanes.slot.size());
    std::uint64_t a = self + 1, b = self * 3 + 1, c = self * 5 + 1, d = self * 7 + 1,
                  e = self * 11 + 1, f = self * 13 + 1, g = self * 17 + 1;
    double x = self + 0.5, y = self * 0.25, z = 1.0 / (self + 1.0);
    alignas(64) float wide[16];
    for (int i = 0; i < 16; ++i) wide[i] = static_cast<float>(self * 16 + i);
    bool ok = reinterpret_cast<std::uintptr_t>(wide) % 64 == 0;
    for (unsigned int round = 0; round < 50; ++round) {
        lanes.slot[self] = a + round;
        t_scheduler->block_barrier();
        // Every lane has written this round's value, and none the next one's.
        const unsigned int other = (self + round) % count;
        ok = ok && lanes.slot[other] == other + 1 + std::uint64_t{round} * (round + 1) / 2;
        ok = ok && t_thread_index.x == self;
        t_scheduler->block_barrier();
        a += round; b += a; c ^= b; d += c; e ^= d; f += e; g ^= f;
        x += y; z = std::sqrt(z + x);
        for (auto& value : wide) value += 1.0f;
    }
    std::uint64_t a2 = self + 1, b2 = self * 3 + 1, c2 = self * 5 + 1, d2 = self * 7 + 1,
                  e2 = self * 11 + 1, f2 = self * 13 + 1, g2 = self * 17 + 1;
    double x2 = self + 0.5, z2 = 1.0 / (self + 1.0);
    for (unsigned int round = 0; round < 50; ++round) {
        a2 += round; b2 += a2; c2 ^= b2; d2 += c2; e2 ^= d2; f2 += e2; g2 ^= f2;
        x2 += y; z2 = std::sqrt(z2 + x2);
    }
    ok = ok && a == a2 && b == b2 && c == c2 && d == d2 && e == e2 && f == f2 && g == g2;
    ok = ok && x == x2 && z == z2;
    for (int i = 0; i < 16; ++i)
        ok = ok && wide[i] == static_cast<float>(self * 16 + i + 50);
    lanes.good[self] = ok;
}

// Lanes leave one after another; the rest must neither hang nor overtake.
void leaves_early(void* payload) {
    auto& lanes = *static_cast<Lanes*>(payload);
    const unsigned int self = t_thread_index.x;
    const unsigned int rounds = self % 7;
    for (unsigned int round = 0; round < rounds; ++round) {
        ++lanes.slot[self];
        t_scheduler->block_barrier();
        for (unsigned int other = 0; other < lanes.slot.size(); ++other)
            if (other % 7 > round && lanes.slot[other] < round + 1) return;
    }
    lanes.good[self] = 1;
}

// Only even warps use the warp barrier, so it must not wait for the others.
void warps_are_separate(void* payload) {
    auto& lanes = *static_cast<Lanes*>(payload);
    const unsigned int self = t_thread_index.x, warp = self / kWarpSize;
    const auto count = static_cast<unsigned int>(lanes.slot.size());
    bool ok = true;
    if (warp % 2 == 0) {
        lanes.slot[self] = self + 1;
        t_scheduler->warp_barrier();
        for (unsigned int lane = warp * kWarpSize;
             lane < std::min((warp + 1) * kWarpSize, count); ++lane)
            ok = ok && lanes.slot[lane] == lane + 1;
    }
    t_scheduler->block_barrier();
    lanes.good[self] = ok;
}

void check_all() {
    BlockScheduler scheduler;  // One, reused for every launch, as a worker does.
    for (int repeat = 0; repeat < 3; ++repeat)
        for (const unsigned int threads : {256u, 1u, 40u, 512u, 32u, 33u}) {
            Lanes kept(threads), left(threads), warps(threads);
            scheduler.run(threads, 0, keeps_its_values, &kept);
            expect(kept.all_good(), "a lane keeps its values across barriers", threads);
            scheduler.run(threads, 0, leaves_early, &left);
            expect(left.all_good(), "lanes that return stop counting", threads);
            scheduler.run(threads, 0, warps_are_separate, &warps);
            expect(warps.all_good(), "a warp barrier waits for its warp only", threads);
        }
}

}  // namespace

int main() {
    check_all();
    std::thread(check_all).join();  // Off the main thread, as the workers are.
    std::printf(failures ? "FAILED (%d failures)\n" : "PASSED (%d failures)\n", failures);
    return failures ? 1 : 0;
}
