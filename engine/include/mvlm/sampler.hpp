#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

namespace mvlm {

struct SamplerConfig {
    float temperature = 0.0f;  // <= 0.0 means greedy argmax
    int32_t top_k = 0;         // <= 0 means disabled
    float top_p = 1.0f;        // >= 1.0 means disabled
    uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = {});

    int32_t sample(const float* logits, std::size_t vocab_size);

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

}  // namespace mvlm
