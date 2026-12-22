#include "mvlm/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mvlm {

Sampler::Sampler(SamplerConfig cfg) : cfg_(cfg), rng_(cfg.seed) {}

int32_t Sampler::sample(const float* logits, std::size_t vocab_size) {
    if (logits == nullptr || vocab_size == 0) {
        throw std::invalid_argument("Sampler::sample: empty logits");
    }

    // Greedy fast path
    if (cfg_.temperature <= 0.0f || cfg_.top_k == 1) {
        std::size_t best_idx = 0;
        float best_val = logits[0];
        for (std::size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        return static_cast<int32_t>(best_idx);
    }

    const float inv_temp = 1.0f / cfg_.temperature;
    std::vector<std::pair<float, int32_t>> candidates;
    candidates.reserve(vocab_size);
    for (std::size_t i = 0; i < vocab_size; ++i) {
        candidates.emplace_back(logits[i] * inv_temp, static_cast<int32_t>(i));
    }

    auto desc_cmp = [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    // Optional top-k truncation
    std::size_t limit = candidates.size();
    if (cfg_.top_k > 0 && static_cast<std::size_t>(cfg_.top_k) < limit) {
        limit = static_cast<std::size_t>(cfg_.top_k);
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(limit),
                          candidates.end(),
                          desc_cmp);
        candidates.resize(limit);
    } else if (cfg_.top_p < 1.0f) {
        std::sort(candidates.begin(), candidates.end(), desc_cmp);
    }

    // Stable softmax over remaining candidates
    float max_logit = candidates[0].first;
    for (const auto& c : candidates) {
        if (c.first > max_logit) max_logit = c.first;
    }

    double sum_prob = 0.0;
    for (auto& c : candidates) {
        float p = std::exp(c.first - max_logit);
        c.first = p;
        sum_prob += static_cast<double>(p);
    }
    const double inv_sum = 1.0 / sum_prob;
    for (auto& c : candidates) {
        c.first = static_cast<float>(static_cast<double>(c.first) * inv_sum);
    }

    // Optional top-p (nucleus) cutoff (candidates are already sorted descending if top_p < 1)
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        double cum = 0.0;
        std::size_t cutoff = candidates.size();
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            cum += static_cast<double>(candidates[i].first);
            if (cum >= static_cast<double>(cfg_.top_p)) {
                cutoff = i + 1;
                break;
            }
        }
        candidates.resize(cutoff);
        double renorm = 0.0;
        for (const auto& c : candidates) renorm += static_cast<double>(c.first);
        for (auto& c : candidates) {
            c.first = static_cast<float>(static_cast<double>(c.first) / renorm);
        }
    }

    // Multinomial draw
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng_);
    double cdf = 0.0;
    for (const auto& c : candidates) {
        cdf += static_cast<double>(c.first);
        if (r <= cdf) {
            return c.second;
        }
    }
    return candidates.back().second;
}

}  // namespace mvlm
