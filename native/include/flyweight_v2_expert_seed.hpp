#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace flyweight::v2::expert_seed {

constexpr std::size_t kAutoShortExpertsPerLayer = 4;
constexpr std::size_t kAutoLongExpertsPerLayer = 48;
constexpr std::uint64_t kAutoLongRequestTokenThreshold = 256;
// Upload budget for the automatic seed, in bytes rather than time. A
// wall-clock bound here made the pinned set depend on that run's upload speed
// (cold NVMe pages, PCIe contention, clock drift), which fed straight into
// expert placement and made greedy output vary across identical runs. Bytes make the
// stop point a pure function of the selection list. 4 GiB holds the whole
// long-request seed of Qwen4-35B-A3B NVFP4 (48 experts on each of 40 layers,
// 3.2 GiB) after a wide prompt chunk has emptied most of the cache; at 2 GiB
// it stopped near 1,200 of the 1,920. On slower disks a cold seed may take
// longer than a second; that trade is deliberate, reproducibility over a hard
// latency cap.
constexpr std::uint64_t kAutoMaxUploadBytes = 4ull * 1024 * 1024 * 1024;
// What the seed expects the reply to use, as shares: how much of a layer's
// routing in each group went to the expert. Earlier replies are the best guide
// to the next one, and a prompt is mostly file contents that route elsewhere;
// its last tokens hold the question. On recorded sessions of Qwen4-35B-A3B, 48
// experts a layer chosen by the prompt served 34-46% of the reply's routes
// and by these weights 51-72%.
constexpr double kTailWeight = 0.3;
constexpr double kPromptWeight = 0.2;
constexpr std::uint32_t kTailTokens = 16;
constexpr std::uint64_t kReplyHalfLifeTokens = 1000;
// How many tokens of this run's replies a profile from earlier runs counts as.
constexpr std::uint64_t kProfileTokens = 250;
constexpr std::uint32_t kMinimumPromptTokens = 32;
constexpr std::uint32_t kUsefulHistoryFrequency = 8;

// `cache_emptied`: the prompt ran a wide chunk, which takes most of the cache
// for its workspace. A short request then needs the long seed too -- with 4
// experts a layer its decode ran ~2 ms a token slower, more than the wide
// chunk had saved on a 1-2K-token prompt.
constexpr std::size_t auto_experts_per_layer(
        std::size_t cache_slots, std::size_t cache_layers,
        std::uint64_t requested_generation_tokens, bool cache_emptied = false) {
    if (!cache_layers) return 0;
    const auto capacity = cache_slots / cache_layers;
    const auto requested = cache_emptied || requested_generation_tokens >=
            kAutoLongRequestTokenThreshold
        ? kAutoLongExpertsPerLayer
        : kAutoShortExpertsPerLayer;
    return std::min(requested, capacity);
}

constexpr double share(double uses, double layer_uses) {
    return layer_uses > 0.0 ? uses / layer_uses : 0.0;
}

constexpr double score(
        double reply_share, double tail_share, double prompt_share) {
    return reply_share + kTailWeight * tail_share + kPromptWeight * prompt_share;
}

constexpr bool has_useful_prompt(
        std::uint64_t prompt_observations, std::uint32_t layer_count,
        std::uint32_t experts_per_token) {
    const auto observations_per_token =
        static_cast<std::uint64_t>(layer_count) * experts_per_token;
    return observations_per_token &&
        prompt_observations >= observations_per_token * kMinimumPromptTokens;
}

constexpr bool should_seed(
        std::uint64_t prompt_observations, std::uint32_t layer_count,
        std::uint32_t experts_per_token, std::uint32_t max_history_frequency) {
    return has_useful_prompt(
        prompt_observations, layer_count, experts_per_token) ||
        max_history_frequency >= kUsefulHistoryFrequency;
}

}  // namespace flyweight::v2::expert_seed
