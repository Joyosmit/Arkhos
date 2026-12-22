#pragma once

#include "mvlm/format.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace mvlm {

// Abstract compute backend interface (CpuScalar, CpuSimd in Phase 4, Cuda in Phase 6).
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual const char* name() const noexcept = 0;

    // out[i] = (x[i] / rms(x)) * weight[i]
    virtual void rmsnorm(float* out, const float* x, const float* weight,
                         std::size_t n, float eps) const = 0;

    // out = W @ x, where W has shape [rows, cols] and x has length cols
    virtual void matvec(float* out, const TensorView& w, const float* x) const = 0;

    // out[0..hidden-1] = table[token_id]
    virtual void embedding_lookup(float* out, const TensorView& table, int32_t token_id) const = 0;

    // In-place HuggingFace Llama half-split RoPE for a single token position.
    // q: [num_heads, head_dim], k: [num_kv_heads, head_dim]
    // cos_row, sin_row: [head_dim / 2]
    virtual void rope(float* q, float* k, uint32_t num_heads, uint32_t num_kv_heads,
                      uint32_t head_dim, const float* cos_row, const float* sin_row) const = 0;

    // In-place numerically stable softmax over x[0..n-1]
    virtual void softmax(float* x, std::size_t n) const = 0;

    // In-place SwiGLU: gate[i] = silu(gate[i]) * up[i]
    virtual void swiglu(float* gate, const float* up, std::size_t n) const = 0;

    // out[i] = a[i] + b[i]
    virtual void vec_add(float* out, const float* a, const float* b, std::size_t n) const = 0;

    // Single-token causal GQA attention against contiguous KV cache:
    // q: [num_heads, head_dim]
    // k_cache, v_cache: [num_kv_heads, max_seq_len, head_dim]
    // seq_len: number of valid tokens in cache including current position (pos + 1)
    // scratch: float buffer of size >= seq_len
    virtual void attention_decode(float* out, const float* q,
                                  const float* k_cache, const float* v_cache,
                                  uint32_t num_heads, uint32_t num_kv_heads,
                                  uint32_t head_dim, uint32_t seq_len,
                                  uint32_t max_seq_len, float* scratch) const = 0;
};

std::unique_ptr<ComputeBackend> create_cpu_scalar_backend();

}  // namespace mvlm
