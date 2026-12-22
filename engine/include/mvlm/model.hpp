#pragma once

#include "mvlm/backend.hpp"
#include "mvlm/block_manager.hpp"
#include "mvlm/format.hpp"
#include "mvlm/sampler.hpp"
#include "mvlm/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mvlm {

// Contiguous KV cache for Phase 2 (replaced by PagedAttention BlockManager in Phase 3).
// Layout per layer: [num_kv_heads, max_seq_len, head_dim]
class ContiguousKVCache {
public:
    ContiguousKVCache(uint32_t num_layers, uint32_t num_kv_heads,
                      uint32_t max_seq_len, uint32_t head_dim);

    void clear() noexcept;

    // Copies k, v of shape [num_kv_heads, head_dim] into slot `pos` of `layer`.
    void append(uint32_t layer, uint32_t pos, const float* k, const float* v);

    const float* k_layer(uint32_t layer) const noexcept;
    const float* v_layer(uint32_t layer) const noexcept;

    uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    std::size_t memory_bytes() const noexcept {
        return (k_data_.size() + v_data_.size()) * sizeof(float);
    }

private:
    uint32_t num_layers_;
    uint32_t num_kv_heads_;
    uint32_t max_seq_len_;
    uint32_t head_dim_;
    std::size_t layer_stride_;
    std::vector<float> k_data_;
    std::vector<float> v_data_;
};

struct GenerateStats {
    std::size_t prompt_tokens = 0;
    std::size_t cached_prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

struct GenerateResult {
    std::vector<int32_t> generated_ids;
    std::string text;
    std::vector<float> first_step_logits;  // optionally populated for debugging/tests
    GenerateStats stats;
};

class LlamaModel {
public:
    LlamaModel(MvlmFile file, std::unique_ptr<ComputeBackend> backend,
               uint32_t runtime_max_seq_len = 2048);

    const MvlmHeader& config() const noexcept { return file_.header(); }
    const MvlmFile& file() const noexcept { return file_; }
    uint32_t head_dim() const noexcept { return head_dim_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }

    ContiguousKVCache create_kv_cache(uint32_t max_seq_len = 0) const;

    BlockManager create_block_manager(double kv_cache_mb,
                                      uint32_t block_size = 16,
                                      bool enable_prefix_caching = true) const;

    // Runs a single token forward pass at position `pos`, updating `kv`, and returns logits[vocab_size].
    const std::vector<float>& forward_token(int32_t token_id, uint32_t pos,
                                            ContiguousKVCache& kv);

    // Runs a single token forward pass using PagedAttention against BlockManager + BlockTable.
    const std::vector<float>& forward_token_paged(int32_t token_id, uint32_t pos,
                                                  BlockManager& bm, BlockTable& table);

    GenerateResult generate(
        const Tokenizer& tokenizer,
        const std::vector<int32_t>& prompt_ids,
        uint32_t max_new_tokens,
        Sampler& sampler,
        ContiguousKVCache& kv,
        const std::function<void(int32_t, const std::string&)>& on_token = nullptr,
        std::size_t capture_first_logits = 0);

    GenerateResult generate_paged(
        const Tokenizer& tokenizer,
        const std::vector<int32_t>& prompt_ids,
        uint32_t max_new_tokens,
        Sampler& sampler,
        BlockManager& bm,
        BlockTable& table,
        const std::function<void(int32_t, const std::string&)>& on_token = nullptr,
        std::size_t capture_first_logits = 0);

private:
    struct LayerWeights {
        const TensorView* input_norm = nullptr;
        const TensorView* post_attn_norm = nullptr;
        const TensorView* q_proj = nullptr;
        const TensorView* k_proj = nullptr;
        const TensorView* v_proj = nullptr;
        const TensorView* o_proj = nullptr;
        const TensorView* q_bias = nullptr;  // optional (Qwen2.5)
        const TensorView* k_bias = nullptr;
        const TensorView* v_bias = nullptr;
        const TensorView* gate_proj = nullptr;
        const TensorView* up_proj = nullptr;
        const TensorView* down_proj = nullptr;
    };

    const TensorView* require_tensor(const std::string& name) const;
    void precompute_rope();

    MvlmFile file_;
    std::unique_ptr<ComputeBackend> backend_;
    uint32_t head_dim_ = 0;
    uint32_t max_seq_len_ = 0;

    const TensorView* embed_tokens_ = nullptr;
    const TensorView* lm_head_ = nullptr;
    const TensorView* final_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    // Precomputed RoPE tables: [max_seq_len_, head_dim_ / 2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Reusable activation buffers (zero per-step allocations)
    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> att_scores_;
    std::vector<float> logits_;
};

}  // namespace mvlm
