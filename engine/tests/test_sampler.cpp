#include "mvlm/sampler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<float> logits = {0.1f, 2.5f, -1.0f, 4.2f, 3.8f};

    // Greedy (temp = 0)
    {
        mvlm::Sampler s({0.0f, 0, 1.0f, 42});
        assert(s.sample(logits.data(), logits.size()) == 3);
    }

    // top_k = 1 equals greedy even with high temp
    {
        mvlm::Sampler s({2.0f, 1, 1.0f, 42});
        assert(s.sample(logits.data(), logits.size()) == 3);
    }

    // Deterministic with fixed seed
    {
        mvlm::Sampler s1({1.0f, 0, 1.0f, 12345});
        mvlm::Sampler s2({1.0f, 0, 1.0f, 12345});
        for (int i = 0; i < 20; ++i) {
            assert(s1.sample(logits.data(), logits.size()) ==
                   s2.sample(logits.data(), logits.size()));
        }
    }

    // top_k = 2 restricts strictly to indices {3, 4}
    {
        mvlm::Sampler s({1.0f, 2, 1.0f, 7});
        for (int i = 0; i < 50; ++i) {
            int32_t id = s.sample(logits.data(), logits.size());
            assert(id == 3 || id == 4);
        }
    }

    // top_p nucleus cutoff: dominant logit index 3 has prob > 0.99 when sharp
    {
        std::vector<float> sharp = {-10.0f, -10.0f, -10.0f, 10.0f, -10.0f};
        mvlm::Sampler s({1.0f, 0, 0.5f, 99});
        for (int i = 0; i < 20; ++i) {
            assert(s.sample(sharp.data(), sharp.size()) == 3);
        }
    }

    std::cout << "test_sampler: ALL PASSED\n";
    return 0;
}
