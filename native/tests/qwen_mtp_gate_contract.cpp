#include "flyweight_v2_mtp_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

using flyweight::v2::mtp_gate::Gate;
using flyweight::v2::mtp_gate::Verdict;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

struct Machine {
    double token_ms, round_ms, yield;  // steady state
    double noise = 0.0;                // a unit's relative deviation
    double ramp = 0.0;                 // extra share at the server's start
    double drift = 0.0;                // slow clock swing, as a share
};

struct Result {
    double ms = 0.0;
    std::uint64_t tokens = 0, drafted = 0;
    int changes = 0;
    double ms_per_token() const { return ms / static_cast<double>(tokens); }
    double drafted_share() const {
        return static_cast<double>(drafted) / static_cast<double>(tokens);
    }
};

Result serve(Gate& gate, const Machine& machine, int requests, int length,
             std::uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Result result;
    for (int request = 0; request < requests; ++request) {
        gate.request_boundary();
        for (int emitted = 0; emitted < length;) {
            const bool draft = gate.drafting() && length - emitted >= 3;
            double ms = draft ? machine.round_ms : machine.token_ms;
            ms *= std::max(0.3, 1.0 + machine.noise * normal(random));
            ms *= 1.0 + machine.ramp * std::exp(-result.ms / 1000.0);
            ms *= 1.0 + machine.drift * std::sin(result.ms / 4000.0);
            int tokens = 1;
            if (draft) {
                // Up to two drafts, the second only after the first.
                const double p = (std::sqrt(4.0 * machine.yield - 3.0) - 1.0) / 2.0;
                if (uniform(random) < p) {
                    ++tokens;
                    if (uniform(random) < p) ++tokens;
                }
            }
            Verdict verdict;
            if (gate.record(draft, static_cast<std::uint64_t>(ms * 1e6),
                            static_cast<std::uint64_t>(tokens), &verdict))
                result.changes += verdict.changed;
            result.ms += ms;
            result.tokens += static_cast<std::uint64_t>(tokens);
            if (draft) result.drafted += static_cast<std::uint64_t>(tokens);
            emitted += tokens;
        }
    }
    return result;
}

}  // namespace

int main() {
    {
        Gate gate;
        check(gate.drafting(), "a new server drafts");
    }
    for (std::uint32_t seed = 1; seed <= 50; ++seed) {
        // Served Qwen4-35B-A3B: a round of 18 ms yields 1.9 tokens against
        // 10.7 ms a token. Drafting wins by 13% and stays on.
        Gate wins;
        const Machine good{10.7, 18.0, 1.9, 0.2, 0.6, 0.1};
        const auto kept = serve(wins, good, 24, 400, seed);
        check(kept.drafted_share() > 0.93, "a winning drafter keeps drafting");

        // Drafting 13% slower: found out within the first few requests, and
        // the trials that follow cost next to nothing.
        Gate loses;
        const Machine bad{12.5, 26.8, 1.9, 0.2, 0.6, 0.1};
        serve(loses, bad, 4, 400, seed);
        const auto steady = serve(loses, bad, 40, 400, seed + 1000);
        check(steady.drafted_share() < 0.15, "a losing drafter is dropped");
        check(steady.ms_per_token() < 12.5 * 1.12, "and its trials are cheap");

        // At break-even either mode will do, but not a new one each request.
        Gate even;
        const Machine same{10.0, 19.0, 1.9, 0.2, 0.0, 0.1};
        check(serve(even, same, 40, 400, seed).changes <= 8,
              "a tie does not flap");

        // Drafting that starts to pay is taken up again (the server has
        // warmed up by then).
        const Machine recovered{10.7, 18.0, 1.9, 0.2, 0.0, 0.1};
        serve(loses, recovered, 60, 400, seed + 2000);
        check(serve(loses, recovered, 20, 400, seed + 3000).drafted_share() > 0.8,
              "a drafter that recovers is taken up");
    }
    {
        // Requests too short to time a trial in leave the default alone.
        Gate gate;
        const Machine good{10.7, 18.0, 1.9, 0.2, 0.0, 0.0};
        const auto result = serve(gate, good, 200, 24, 7);
        check(result.changes == 0 && gate.drafting(), "short requests draft");
    }
    {
        // A boundary in the middle of a trial returns to the preferred mode.
        Gate gate;
        Verdict verdict;
        int rounds = 0;
        while (gate.drafting() && rounds++ < 1000)
            gate.record(true, 18000000, 2, &verdict);
        check(!gate.drafting(), "a trial runs");
        gate.request_boundary();
        check(gate.drafting(), "a boundary ends it");
    }
    return failures ? 1 : 0;
}
