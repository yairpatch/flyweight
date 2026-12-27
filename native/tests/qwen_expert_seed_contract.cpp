#include "flyweight_v2_expert_seed.hpp"

#include <cassert>
#include <cstdint>

int main() {
    using namespace flyweight::v2::expert_seed;

    assert(auto_experts_per_layer(383, 80, 1) == 4);
    assert(auto_experts_per_layer(383, 80, 32) == 4);
    assert(auto_experts_per_layer(2560, 80, 33) == 4);
    assert(auto_experts_per_layer(4096, 80, 255) == 4);
    assert(auto_experts_per_layer(4096, 80, 256) == 48);
    assert(auto_experts_per_layer(4096, 80, 4096) == 48);
    assert(auto_experts_per_layer(800, 80, 4096) == 10);
    assert(auto_experts_per_layer(3, 80, 4096) == 0);
    assert(auto_experts_per_layer(8, 2, 4096) == 4);
    assert(auto_experts_per_layer(8, 0, 4096) == 0);
    // After a wide prompt chunk every request gets the long seed.
    assert(auto_experts_per_layer(4096, 80, 1, true) == 48);
    assert(auto_experts_per_layer(800, 80, 1, true) == 10);
    assert(auto_experts_per_layer(8, 0, 1, true) == 0);

    assert(share(3.0, 4.0) == 0.75);
    // No replies yet, or a prompt with no routes: nothing to rank by.
    assert(share(0.0, 0.0) == 0.0);
    assert(score(0.0, 0.0, 0.0) == 0.0);
    // An expert half the reply tokens used outranks one that half the prompt
    // did, its last tokens included.
    assert(score(0.5, 0.0, 0.0) > score(0.0, 0.5, 0.5));
    // Without replies to go by, the prompt's end outranks its body.
    assert(score(0.0, 0.5, 0.0) > score(0.0, 0.0, 0.5));
    assert(score(0.0, 0.0, 0.5) > 0.0);

    assert(!should_seed(31ull * 80 * 8, 80, 8, 7));
    assert(should_seed(32ull * 80 * 8, 80, 8, 0));
    assert(should_seed(0, 80, 8, 8));
    assert(!should_seed(0, 80, 8, 7));
    assert(!has_useful_prompt(31ull * 80 * 8, 80, 8));
    assert(has_useful_prompt(32ull * 80 * 8, 80, 8));
    return 0;
}
