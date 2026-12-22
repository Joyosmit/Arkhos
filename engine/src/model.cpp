#include "mvlm/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace mvlm {

ContiguousKVCache::ContiguousKVCache(uint32_t num_layers, uint32_t num_kv_heads,
                                     uint32_t max_seq_len, uint32_t head_dim)
    : num_layers_(num_layers),
      num_kv_heads_(num_kv_heads),
      max_seq_len_(max_seq_len),
      head_dim_(head_dim),
      layer_stride_(static_cast<std::size_t>(num_kv_heads) * max_seq_len * head_dim),
      k_data_(static_cast<std::size_t>(num_layers) * layer_stride_, 0.0f),
      v_data_(static_cast<std::size_t>(num_layers) * layer_stride_, 0.0f) {}

void ContiguousKVCache::clear() noexcept {
    std::fill(k_data_.begin(), k_data_.end(), 0.0f);
    std::fill(v_data_.begin(), v_data_.end(), 0.0f);
}

void ContiguousKVCache::append(uint32_t layer, uint32_t pos, const float* k, const float* v) {
    if (layer >= num_layers_ || pos >= max_seq_len_) {
        throw std::out_of_range("ContiguousKVCache::append: layer or pos out of bounds");
    }
    const std::size_t base = static_cast<std::size_t>(layer) * layer_stride_;
    const std::size_t head_stride = static_cast<std::size_t>(max_seq_len_) * head_dim_;
    for (uint32_t h = 0; h < num_kv_heads_; ++h) {
        const std::size_t dst_off =
            base + static_cast<std::size_t>(h) * head_stride + static_cast<std::size_t>(pos) * head_dim_;
        const std::size_t src_off = static_cast<std::size_t>(h) * head_dim_;
        std::memcpy(&k_data_[dst_off], k + src_off, head_dim_ * sizeof(float));
        std::memcpy(&v_data_[dst_off], v + src_off, head_dim_ * sizeof(float));
    }
}

const float* ContiguousKVCache::k_layer(uint32_t layer) const noexcept {
    return k_data_.data() + static_cast<std::size_t>(layer) * layer_stride_;
}

const float* ContiguousKVCache::v_layer(uint32_t layer) const noexcept {
    return v_data_.data() + static_cast<std::size_t>(layer) * layer_stride_;
}

LlamaModel::LlamaModel(MvlmFile file, std::unique_ptr<ComputeBackend> backend,
                       uint32_t runtime_max_seq_len)
    : file_(std::move(file)), backend_(std::move(backend)) {
    if (!backend_) {
        throw std::invalid_argument("LlamaModel: backend must not be null");
    }
    const auto& h = file_.header();
    if (h.num_heads == 0 || h.hidden_size % h.num_heads != 0) {
        throw std::runtime_error("LlamaModel: hidden_size not divisible by num_heads");
    }
    if (h.num_kv_heads == 0 || h.num_heads % h.num_kv_heads != 0) {
        throw std::runtime_error("LlamaModel: num_heads not divisible by num_kv_heads");
    }

    head_dim_ = h.hidden_size / h.num_heads;
    max_seq_len_ = std::min(h.max_seq_len, runtime_max_seq_len > 0 ? runtime_max_seq_len : h.max_seq_len);

    embed_tokens_ = require_tensor("model.embed_tokens.weight");
    final_norm_ = require_tensor("model.norm.weight");

    const TensorView* lm = file_.find_tensor("lm_head.weight");
    if (lm != nullptr) {
        lm_head_ = lm;
    } else if ((h.flags & kFlagTieWordEmbeddings) != 0) {
        lm_head_ = embed_tokens_;
    } else {
        throw std::runtime_error("LlamaModel: missing lm_head.weight and tie_word_embeddings is not set");
    }

    layers_.resize(h.num_layers);
    for (uint32_t l = 0; l < h.num_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        LayerWeights& lw = layers_[l];
        lw.input_norm = require_tensor(p + ".input_layernorm.weight");
        lw.post_attn_norm = require_tensor(p + ".post_attention_layernorm.weight");
        lw.q_proj = require_tensor(p + ".self_attn.q_proj.weight");
        lw.k_proj = require_tensor(p + ".self_attn.k_proj.weight");
        lw.v_proj = require_tensor(p + ".self_attn.v_proj.weight");
        lw.o_proj = require_tensor(p + ".self_attn.o_proj.weight");
        lw.q_bias = file_.find_tensor(p + ".self_attn.q_proj.bias");
        lw.k_bias = file_.find_tensor(p + ".self_attn.k_proj.bias");
        lw.v_bias = file_.find_tensor(p + ".self_attn.v_proj.bias");
        lw.gate_proj = require_tensor(p + ".mlp.gate_proj.weight");
        lw.up_proj = require_tensor(p + ".mlp.up_proj.weight");
        lw.down_proj = require_tensor(p + ".mlp.down_proj.weight");
    }

    precompute_rope();

    // Allocate reusable activation scratchpad
    const std::size_t q_dim = static_cast<std::size_t>(h.num_heads) * head_dim_;
    const std::size_t kv_dim = static_cast<std::size_t>(h.num_kv_heads) * head_dim_;
    x_.resize(h.hidden_size);
    xb_.resize(h.hidden_size);
    xb2_.resize(h.hidden_size);
    q_.resize(q_dim);
    k_.resize(kv_dim);
    v_.resize(kv_dim);
    attn_out_.resize(q_dim);
    gate_.resize(h.intermediate_size);
    up_.resize(h.intermediate_size);
    att_scores_.resize(max_seq_len_);
    logits_.resize(h.vocab_size);
}

const TensorView* LlamaModel::require_tensor(const std::string& name) const {
    const TensorView* tv = file_.find_tensor(name);
    if (tv == nullptr) {
        throw std::runtime_error("LlamaModel: missing required tensor: " + name);
    }
    return tv;
}

void LlamaModel::precompute_rope() {
    const auto& h = file_.header();
    const uint32_t half = head_dim_ / 2;
    rope_cos_.resize(static_cast<std::size_t>(max_seq_len_) * half);
    rope_sin_.resize(static_cast<std::size_t>(max_seq_len_) * half);

    std::vector<double> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(h.rope_theta),
                                     static_cast<double>(2 * i) / static_cast<double>(head_dim_));
    }

    for (uint32_t pos = 0; pos < max_seq_len_; ++pos) {
        const std::size_t row = static_cast<std::size_t>(pos) * half;
        for (uint32_t i = 0; i < half; ++i) {
            const double angle = static_cast<double>(pos) * inv_freq[i];
            rope_cos_[row + i] = static_cast<float>(std::cos(angle));
            rope_sin_[row + i] = static_cast<float>(std::sin(angle));
        }
    }
}

ContiguousKVCache LlamaModel::create_kv_cache(uint32_t max_seq_len) const {
    const auto& h = file_.header();
    uint32_t len = (max_seq_len > 0 && max_seq_len <= max_seq_len_) ? max_seq_len : max_seq_len_;
    return ContiguousKVCache(h.num_layers, h.num_kv_heads, len, head_dim_);
}

BlockManager LlamaModel::create_block_manager(double kv_cache_mb,
                                              uint32_t block_size,
                                              bool enable_prefix_caching) const {
    const auto& h = file_.header();
    return BlockManager::from_memory_budget_mb(
        kv_cache_mb, h.num_layers, h.num_kv_heads, head_dim_, block_size, enable_prefix_caching);
}

const std::vector<float>& LlamaModel::forward_token(int32_t token_id, uint32_t pos,
                                                    ContiguousKVCache& kv) {
    if (pos >= max_seq_len_ || pos >= kv.max_seq_len()) {
        throw std::out_of_range("LlamaModel::forward_token: pos exceeds max_seq_len");
    }

    const auto& h = file_.header();
    const uint32_t half = head_dim_ / 2;
    const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(pos) * half;
    const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(pos) * half;

    backend_->embedding_lookup(x_.data(), *embed_tokens_, token_id);

    for (uint32_t l = 0; l < h.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];

        // 1. Pre-attention RMSNorm
        backend_->rmsnorm(xb_.data(), x_.data(),
                          reinterpret_cast<const float*>(lw.input_norm->data),
                          h.hidden_size, h.rms_norm_eps);

        // 2. QKV projections (+ optional bias)
        backend_->matvec(q_.data(), *lw.q_proj, xb_.data());
        backend_->matvec(k_.data(), *lw.k_proj, xb_.data());
        backend_->matvec(v_.data(), *lw.v_proj, xb_.data());

        if (lw.q_bias != nullptr) {
            backend_->vec_add(q_.data(), q_.data(),
                              reinterpret_cast<const float*>(lw.q_bias->data), q_.size());
        }
        if (lw.k_bias != nullptr) {
            backend_->vec_add(k_.data(), k_.data(),
                              reinterpret_cast<const float*>(lw.k_bias->data), k_.size());
        }
        if (lw.v_bias != nullptr) {
            backend_->vec_add(v_.data(), v_.data(),
                              reinterpret_cast<const float*>(lw.v_bias->data), v_.size());
        }

        // 3. RoPE
        backend_->rope(q_.data(), k_.data(), h.num_heads, h.num_kv_heads, head_dim_, cos_row, sin_row);

        // 4. Append KV cache & GQA causal attention
        kv.append(l, pos, k_.data(), v_.data());
        backend_->attention_decode(attn_out_.data(), q_.data(),
                                   kv.k_layer(l), kv.v_layer(l),
                                   h.num_heads, h.num_kv_heads, head_dim_,
                                   pos + 1, kv.max_seq_len(), att_scores_.data());

        // 5. Output projection + residual
        backend_->matvec(xb2_.data(), *lw.o_proj, attn_out_.data());
        backend_->vec_add(x_.data(), x_.data(), xb2_.data(), h.hidden_size);

        // 6. Pre-MLP RMSNorm + SwiGLU MLP + residual
        backend_->rmsnorm(xb_.data(), x_.data(),
                          reinterpret_cast<const float*>(lw.post_attn_norm->data),
                          h.hidden_size, h.rms_norm_eps);
        backend_->matvec(gate_.data(), *lw.gate_proj, xb_.data());
        backend_->matvec(up_.data(), *lw.up_proj, xb_.data());
        backend_->swiglu(gate_.data(), up_.data(), h.intermediate_size);
        backend_->matvec(xb2_.data(), *lw.down_proj, gate_.data());
        backend_->vec_add(x_.data(), x_.data(), xb2_.data(), h.hidden_size);
    }

    // Final RMSNorm + LM Head
    backend_->rmsnorm(xb_.data(), x_.data(),
                      reinterpret_cast<const float*>(final_norm_->data),
                      h.hidden_size, h.rms_norm_eps);
    backend_->matvec(logits_.data(), *lm_head_, xb_.data());
    return logits_;
}

const std::vector<float>& LlamaModel::forward_token_paged(int32_t token_id, uint32_t pos,
                                                          BlockManager& bm, BlockTable& table) {
    if (pos >= max_seq_len_) {
        throw std::out_of_range("LlamaModel::forward_token_paged: pos exceeds max_seq_len");
    }
    if (!bm.ensure_slot(table, pos)) {
        throw std::runtime_error("LlamaModel::forward_token_paged: KV cache OOM (no free blocks)");
    }

    const auto& h = file_.header();
    const uint32_t half = head_dim_ / 2;
    const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(pos) * half;
    const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(pos) * half;

    const uint32_t bs = bm.block_size();
    const uint32_t logical_blk = pos / bs;
    const uint32_t slot = pos % bs;
    const uint32_t phys_blk = table.block_ids[logical_blk];

    backend_->embedding_lookup(x_.data(), *embed_tokens_, token_id);

    for (uint32_t l = 0; l < h.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];

        backend_->rmsnorm(xb_.data(), x_.data(),
                          reinterpret_cast<const float*>(lw.input_norm->data),
                          h.hidden_size, h.rms_norm_eps);

        backend_->matvec(q_.data(), *lw.q_proj, xb_.data());
        backend_->matvec(k_.data(), *lw.k_proj, xb_.data());
        backend_->matvec(v_.data(), *lw.v_proj, xb_.data());

        if (lw.q_bias != nullptr) {
            backend_->vec_add(q_.data(), q_.data(),
                              reinterpret_cast<const float*>(lw.q_bias->data), q_.size());
        }
        if (lw.k_bias != nullptr) {
            backend_->vec_add(k_.data(), k_.data(),
                              reinterpret_cast<const float*>(lw.k_bias->data), k_.size());
        }
        if (lw.v_bias != nullptr) {
            backend_->vec_add(v_.data(), v_.data(),
                              reinterpret_cast<const float*>(lw.v_bias->data), v_.size());
        }

        backend_->rope(q_.data(), k_.data(), h.num_heads, h.num_kv_heads, head_dim_, cos_row, sin_row);

        bm.write_kv(phys_blk, l, slot, k_.data(), v_.data());
        backend_->attention_decode_paged(
            attn_out_.data(), q_.data(),
            bm.k_pool(), bm.v_pool(),
            table.block_ids.data(), static_cast<uint32_t>(table.block_ids.size()),
            bs, bm.block_stride(), bm.layer_stride(), bm.head_stride(),
            l, h.num_heads, h.num_kv_heads, head_dim_,
            pos + 1, att_scores_.data());

        backend_->matvec(xb2_.data(), *lw.o_proj, attn_out_.data());
        backend_->vec_add(x_.data(), x_.data(), xb2_.data(), h.hidden_size);

        backend_->rmsnorm(xb_.data(), x_.data(),
                          reinterpret_cast<const float*>(lw.post_attn_norm->data),
                          h.hidden_size, h.rms_norm_eps);
        backend_->matvec(gate_.data(), *lw.gate_proj, xb_.data());
        backend_->matvec(up_.data(), *lw.up_proj, xb_.data());
        backend_->swiglu(gate_.data(), up_.data(), h.intermediate_size);
        backend_->matvec(xb2_.data(), *lw.down_proj, gate_.data());
        backend_->vec_add(x_.data(), x_.data(), xb2_.data(), h.hidden_size);
    }

    backend_->rmsnorm(xb_.data(), x_.data(),
                      reinterpret_cast<const float*>(final_norm_->data),
                      h.hidden_size, h.rms_norm_eps);
    backend_->matvec(logits_.data(), *lm_head_, xb_.data());
    return logits_;
}

GenerateResult LlamaModel::generate(
    const Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt_ids,
    uint32_t max_new_tokens,
    Sampler& sampler,
    ContiguousKVCache& kv,
    const std::function<void(int32_t, const std::string&)>& on_token,
    std::size_t capture_first_logits) {
    if (prompt_ids.empty()) {
        throw std::invalid_argument("LlamaModel::generate: prompt_ids must not be empty");
    }

    GenerateResult res;
    res.stats.prompt_tokens = prompt_ids.size();

    using Clock = std::chrono::steady_clock;

    // 1. Prefill
    auto t0 = Clock::now();
    const std::vector<float>* last_logits = nullptr;
    uint32_t pos = 0;
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
        if (pos >= kv.max_seq_len()) break;
        last_logits = &forward_token(prompt_ids[i], pos++, kv);
    }
    auto t1 = Clock::now();
    res.stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (res.stats.prefill_ms > 0.0) {
        res.stats.prefill_tok_s =
            static_cast<double>(prompt_ids.size()) / (res.stats.prefill_ms / 1000.0);
    }

    if (last_logits == nullptr || max_new_tokens == 0) {
        return res;
    }

    if (capture_first_logits > 0) {
        const std::size_t n = std::min(capture_first_logits, last_logits->size());
        res.first_step_logits.assign(last_logits->begin(),
                                     last_logits->begin() + static_cast<std::ptrdiff_t>(n));
    }

    // 2. Decode loop
    auto t2 = Clock::now();
    int32_t next_id = sampler.sample(last_logits->data(), last_logits->size());

    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        if (tokenizer.is_stop_token(next_id)) {
            break;
        }
        res.generated_ids.push_back(next_id);
        std::string piece = tokenizer.decode_token(next_id);
        res.text += piece;
        if (on_token) {
            on_token(next_id, piece);
        }

        if (step + 1 >= max_new_tokens || pos >= kv.max_seq_len()) {
            break;
        }
        const auto& step_logits = forward_token(next_id, pos++, kv);
        next_id = sampler.sample(step_logits.data(), step_logits.size());
    }
    auto t3 = Clock::now();

    res.stats.generated_tokens = res.generated_ids.size();
    res.stats.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    if (res.stats.decode_ms > 0.0 && res.stats.generated_tokens > 0) {
        res.stats.decode_tok_s =
            static_cast<double>(res.stats.generated_tokens) / (res.stats.decode_ms / 1000.0);
    }
    return res;
}

GenerateResult LlamaModel::generate_paged(
    const Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt_ids,
    uint32_t max_new_tokens,
    Sampler& sampler,
    BlockManager& bm,
    BlockTable& table,
    const std::function<void(int32_t, const std::string&)>& on_token,
    std::size_t capture_first_logits) {
    if (prompt_ids.empty()) {
        throw std::invalid_argument("LlamaModel::generate_paged: prompt_ids must not be empty");
    }

    GenerateResult res;
    res.stats.prompt_tokens = prompt_ids.size();

    using Clock = std::chrono::steady_clock;

    // 1. Prefix cache lookup
    const uint32_t cached_tokens = bm.match_prefix(prompt_ids, table);
    res.stats.cached_prompt_tokens = cached_tokens;

    const uint32_t bs = bm.block_size();
    std::vector<int32_t> all_tokens(prompt_ids.begin(),
                                    prompt_ids.begin() + static_cast<std::ptrdiff_t>(cached_tokens));

    // 2. Prefill uncached prompt tokens
    auto t0 = Clock::now();
    const std::vector<float>* last_logits = nullptr;
    uint32_t pos = cached_tokens;
    for (std::size_t i = cached_tokens; i < prompt_ids.size(); ++i) {
        if (pos >= max_seq_len_) break;
        last_logits = &forward_token_paged(prompt_ids[i], pos, bm, table);
        all_tokens.push_back(prompt_ids[i]);
        ++pos;

        if (bm.prefix_caching_enabled() && (pos % bs == 0)) {
            const uint32_t lb = (pos / bs) - 1;
            const uint64_t parent_h = (lb == 0) ? 0ULL : table.block_hashes[lb - 1];
            const uint64_t h = BlockManager::compute_block_hash(
                parent_h, all_tokens.data() + static_cast<std::size_t>(lb) * bs, bs);
            bm.seal_block(table, lb, h);
        }
    }
    auto t1 = Clock::now();
    res.stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const std::size_t computed_prompt = prompt_ids.size() - cached_tokens;
    if (res.stats.prefill_ms > 0.0 && computed_prompt > 0) {
        res.stats.prefill_tok_s =
            static_cast<double>(computed_prompt) / (res.stats.prefill_ms / 1000.0);
    }

    if (last_logits == nullptr || max_new_tokens == 0) {
        return res;
    }

    if (capture_first_logits > 0) {
        const std::size_t n = std::min(capture_first_logits, last_logits->size());
        res.first_step_logits.assign(last_logits->begin(),
                                     last_logits->begin() + static_cast<std::ptrdiff_t>(n));
    }

    // 3. Decode loop
    auto t2 = Clock::now();
    int32_t next_id = sampler.sample(last_logits->data(), last_logits->size());

    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        if (tokenizer.is_stop_token(next_id)) {
            break;
        }
        res.generated_ids.push_back(next_id);
        std::string piece = tokenizer.decode_token(next_id);
        res.text += piece;
        if (on_token) {
            on_token(next_id, piece);
        }

        if (step + 1 >= max_new_tokens || pos >= max_seq_len_) {
            break;
        }
        const auto& step_logits = forward_token_paged(next_id, pos, bm, table);
        all_tokens.push_back(next_id);
        ++pos;

        if (bm.prefix_caching_enabled() && (pos % bs == 0)) {
            const uint32_t lb = (pos / bs) - 1;
            const uint64_t parent_h = (lb == 0) ? 0ULL : table.block_hashes[lb - 1];
            const uint64_t h = BlockManager::compute_block_hash(
                parent_h, all_tokens.data() + static_cast<std::size_t>(lb) * bs, bs);
            bm.seal_block(table, lb, h);
        }

        next_id = sampler.sample(step_logits.data(), step_logits.size());
    }
    auto t3 = Clock::now();

    res.stats.generated_tokens = res.generated_ids.size();
    res.stats.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    if (res.stats.decode_ms > 0.0 && res.stats.generated_tokens > 0) {
        res.stats.decode_tok_s =
            static_cast<double>(res.stats.generated_tokens) / (res.stats.decode_ms / 1000.0);
    }
    return res;
}

}  // namespace mvlm
