#pragma once

#include <algorithm>
#include <cstdint>

// Whether to draft. Drafting is the default -- it was asked for, and where it
// pays it pays on every kind of text: on Qwen4-35B-A3B, served, picking the
// faster mode for each prompt after the fact came to 97.2 tok/s against 97.0
// for always drafting (89.6 without). What the gate is for is the machine or
// model where it does not pay at all.
//
// Two numbers decide: what a round costs, in ordinary tokens, and how many
// tokens it yields. The yield is counted over every round, so it is not left
// to the few that happen to be timed. The cost comes from trials: the
// preferred mode is timed right before and right after a short window of the
// other, so clocks, content and cache drift weigh on both alike. No single
// trial decides against drafting: a 16-token window is off by 5-10% either
// way, and the gate this replaced, which took each trial's word, changed its
// mind three times in eight requests and kept under half of the gain.
namespace flyweight::v2::mtp_gate {

// Units are rounds while drafting and tokens in ordinary decode.
constexpr std::uint32_t kBlock = 32;          // timed on either side of a trial
constexpr std::uint32_t kTrial = 16;          // the other mode's timed window
// Each mode inherits the other's expert-cache state, so the first units after
// a switch are not timed. Nor are the tokens right after a prefill, which run
// far slower than steady state.
constexpr std::uint32_t kUntimedRounds = 1;
constexpr std::uint32_t kUntimedDecode = 4;
constexpr std::uint32_t kBoundarySkip = 8;
// Units between trials: doubled by every trial that clearly confirms the mode.
constexpr std::uint32_t kFirstInterval = 32;
constexpr std::uint32_t kLongestDrafting = 1024;
constexpr std::uint32_t kLongestDecode = 2048;
// Drafting is dropped once it loses by this much over this many trials, and
// taken up again when it wins by this much, so a verdict at the edge does not
// flap. Two trials cannot tell a small loss from a small win; the default
// gets the benefit of the doubt.
constexpr std::uint32_t kTrialsToDrop = 2;
constexpr double kDropGain = 0.97;
constexpr double kAdoptGain = 1.05;
// A server just started gets faster for its first hundred tokens or so; a
// trial timed against that ramp measures the ramp. None runs until a block is
// at least this share of the one before it, or this many have passed.
constexpr double kSettledShare = 0.9;
constexpr std::uint32_t kSettlingBlocks = 8;
// How far back the two numbers look.
constexpr double kTrialDecay = 0.75;
constexpr double kYieldRounds = 256.0;

struct Verdict {
    bool changed = false;
    bool drafting = false;
    double drafting_ns = 0.0, ordinary_ns = 0.0;  // per token
};

class Gate {
public:
    // The mode to run now.
    bool drafting() const {
        return phase_ == Phase::trial ? !prefer_ : prefer_;
    }

    // A prompt was processed: timing starts over, what is known stays.
    void request_boundary() {
        skip_ = kBoundarySkip;
        phase_ = Phase::run;
        clear();
    }

    // One round or one ordinary token. True when a trial finished.
    bool record(bool drafted, std::uint64_t nanoseconds, std::uint64_t tokens,
                Verdict* verdict) {
        // An ordinary token at the tail of a request with no room for a round
        // belongs to neither mode's window.
        if (drafted != drafting() || !tokens) return false;
        if (drafted) count_yield(static_cast<double>(tokens));
        if (phase_ == Phase::run && since_trial_ < interval_) ++since_trial_;
        if (skip_) {
            skip_ -= static_cast<std::uint32_t>(
                std::min<std::uint64_t>(skip_, tokens));
            return false;
        }
        if (units_++ < untimed_) return false;
        window_ += static_cast<double>(nanoseconds);
        const std::uint32_t length = phase_ == Phase::trial ? kTrial : kBlock;
        if (units_ < untimed_ + length) return false;
        const double unit = window_ / length;
        switch (phase_) {
        case Phase::run:
            clear();
            if (!settle(unit) || since_trial_ < interval_) return false;
            before_ = unit;
            enter(Phase::trial);
            return false;
        case Phase::trial:
            trial_ = unit;
            enter(Phase::closing);
            return false;
        case Phase::closing:
            break;
        }
        decide((before_ + unit) / 2.0, verdict);
        return true;
    }

private:
    enum class Phase { run, trial, closing };

    void clear() {
        units_ = 0;
        untimed_ = 0;
        window_ = 0.0;
    }

    void enter(Phase phase) {
        phase_ = phase;
        clear();
        untimed_ = drafting() ? kUntimedRounds : kUntimedDecode;
    }

    void count_yield(double tokens) {
        if (rounds_ >= kYieldRounds) {
            rounds_ *= 0.5;
            yielded_ *= 0.5;
        }
        rounds_ += 1.0;
        yielded_ += tokens;
    }

    bool settle(double unit) {
        if (settled_) return true;
        settled_ = (last_block_ > 0.0 && unit >= last_block_ * kSettledShare) ||
            ++settling_ >= kSettlingBlocks;
        last_block_ = unit;
        return settled_;
    }

    void decide(double preferred, Verdict* verdict) {
        const double round = prefer_ ? preferred : trial_;
        const double token = std::max(prefer_ ? trial_ : preferred, 1.0);
        cost_sum_ = cost_sum_ * kTrialDecay + round / token;
        cost_weight_ = cost_weight_ * kTrialDecay + 1.0;
        ++trials_;
        const double yield = yielded_ / rounds_;
        const double gain = yield / (cost_sum_ / cost_weight_);
        const bool want = prefer_
            ? gain >= kDropGain || trials_ < kTrialsToDrop
            : gain > kAdoptGain;
        const bool changed = want != prefer_;
        const std::uint32_t longest = want ? kLongestDrafting : kLongestDecode;
        // A mode kept although the other looks faster is tried again soon:
        // the two are close, so the trial costs next to nothing, and waiting
        // would leave an unlucky estimate standing for thousands of tokens.
        const bool confirmed = !changed && (want ? gain >= 1.0 : gain <= 1.0);
        interval_ = confirmed ? std::min(interval_ * 2, longest) : kFirstInterval;
        if (changed) trials_ = 0;
        prefer_ = want;
        since_trial_ = 0;
        phase_ = Phase::run;
        clear();
        if (changed) untimed_ = want ? kUntimedRounds : kUntimedDecode;
        verdict->changed = changed;
        verdict->drafting = want;
        verdict->ordinary_ns = token;
        verdict->drafting_ns = token / gain;
    }

    Phase phase_ = Phase::run;
    bool prefer_ = true;
    std::uint32_t skip_ = 0;         // untimed tokens left after a boundary
    std::uint32_t units_ = 0;        // run in this window, untimed_ included
    std::uint32_t untimed_ = 0;
    double window_ = 0.0;            // nanoseconds timed in it
    std::uint32_t since_trial_ = 0;  // survives a boundary: requests are short
    std::uint32_t interval_ = kFirstInterval;
    double before_ = 0.0, trial_ = 0.0;             // nanoseconds a unit
    double cost_sum_ = 0.0, cost_weight_ = 0.0;     // a round, in tokens
    double rounds_ = 0.0, yielded_ = 0.0;
    std::uint32_t trials_ = 0;       // since the preference last changed
    bool settled_ = false;
    std::uint32_t settling_ = 0;
    double last_block_ = 0.0;
};

}  // namespace flyweight::v2::mtp_gate
