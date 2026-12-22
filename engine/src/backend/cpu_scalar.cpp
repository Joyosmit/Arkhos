#include "mvlm/backend.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mvlm {

namespace {

class CpuScalarBackend final : public ComputeBackend {
public:
    const char* name() const noexcept override { return "cpu_scalar"; }

    void rmsnorm(float* out, const float* x, const float* weight,
                 std::size_t n, float eps) const override {
        double ss = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(x[i]);
            ss += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = x[i] * inv_rms * weight[i];
        }
    }

    void matvec(float* out, const TensorView& w, const float* x) const override {
        if (w.ndim != 2) {
            throw std::runtime_error("CpuScalarBackend::matvec: weight must be 2D: " + w.name);
        }
        const std::size_t rows = static_cast<std::size_t>(w.shape[0]);
        const std::size_t cols = static_cast<std::size_t>(w.shape[1]);

        if (w.dtype == DType::FP32) {
            const float* wf = reinterpret_cast<const float*>(w.data);
            for (std::size_t r = 0; r < rows; ++r) {
                const float* row = wf + r * cols;
                float sum = 0.0f;
                for (std::size_t c = 0; c < cols; ++c) {
                    sum += row[c] * x[c];
                }
                out[r] = sum;
            }
            return;
        }

        if (w.dtype == DType::Q8_0) {
            const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(w.data);
            if (cols % kDefaultBlockSize == 0) {
                const std::size_t blocks_per_row = cols / kDefaultBlockSize;
                for (std::size_t r = 0; r < rows; ++r) {
                    const BlockQ8_0* row_blocks = blocks + r * blocks_per_row;
                    float sum = 0.0f;
                    for (std::size_t b = 0; b < blocks_per_row; ++b) {
                        const BlockQ8_0& blk = row_blocks[b];
                        const float* xb = x + b * kDefaultBlockSize;
                        float block_dot = 0.0f;
                        for (std::size_t j = 0; j < kDefaultBlockSize; ++j) {
                            block_dot += static_cast<float>(blk.quants[j]) * xb[j];
                        }
                        sum += block_dot * blk.scale;
                    }
                    out[r] = sum;
                }
            } else {
                // General fallback when cols is not a multiple of 32
                for (std::size_t r = 0; r < rows; ++r) {
                    float sum = 0.0f;
                    const std::size_t row_base = r * cols;
                    for (std::size_t c = 0; c < cols; ++c) {
                        const std::size_t flat = row_base + c;
                        const BlockQ8_0& blk = blocks[flat / kDefaultBlockSize];
                        const float wv = static_cast<float>(blk.quants[flat % kDefaultBlockSize]) * blk.scale;
                        sum += wv * x[c];
                    }
                    out[r] = sum;
                }
            }
            return;
        }

        if (w.dtype == DType::Q4_0) {
            constexpr std::size_t kHalf = kDefaultBlockSize / 2;
            const BlockQ4_0* blocks = reinterpret_cast<const BlockQ4_0*>(w.data);
            if (cols % kDefaultBlockSize == 0) {
                const std::size_t blocks_per_row = cols / kDefaultBlockSize;
                for (std::size_t r = 0; r < rows; ++r) {
                    const BlockQ4_0* row_blocks = blocks + r * blocks_per_row;
                    float sum = 0.0f;
                    for (std::size_t b = 0; b < blocks_per_row; ++b) {
                        const BlockQ4_0& blk = row_blocks[b];
                        const float* xb = x + b * kDefaultBlockSize;
                        float block_dot = 0.0f;
                        for (std::size_t j = 0; j < kHalf; ++j) {
                            const uint8_t packed = blk.quants[j];
                            const int q_lo = static_cast<int>(packed & 0x0Fu) - 8;
                            const int q_hi = static_cast<int>((packed >> 4) & 0x0Fu) - 8;
                            block_dot += static_cast<float>(q_lo) * xb[j] +
                                         static_cast<float>(q_hi) * xb[j + kHalf];
                        }
                        sum += block_dot * blk.scale;
                    }
                    out[r] = sum;
                }
            } else {
                for (std::size_t r = 0; r < rows; ++r) {
                    float sum = 0.0f;
                    const std::size_t row_base = r * cols;
                    for (std::size_t c = 0; c < cols; ++c) {
                        const std::size_t flat = row_base + c;
                        const BlockQ4_0& blk = blocks[flat / kDefaultBlockSize];
                        const std::size_t j = flat % kDefaultBlockSize;
                        const int q = (j < kHalf)
                                          ? (static_cast<int>(blk.quants[j] & 0x0Fu) - 8)
                                          : (static_cast<int>((blk.quants[j - kHalf] >> 4) & 0x0Fu) - 8);
                        sum += static_cast<float>(q) * blk.scale * x[c];
                    }
                    out[r] = sum;
                }
            }
            return;
        }

        throw std::runtime_error("CpuScalarBackend::matvec: unsupported dtype for " + w.name);
    }

    void embedding_lookup(float* out, const TensorView& table, int32_t token_id) const override {
        if (table.ndim != 2) {
            throw std::runtime_error("CpuScalarBackend::embedding_lookup: table must be 2D");
        }
        const std::size_t vocab = static_cast<std::size_t>(table.shape[0]);
        const std::size_t hidden = static_cast<std::size_t>(table.shape[1]);
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab) {
            throw std::out_of_range("CpuScalarBackend::embedding_lookup: token_id out of range");
        }
        const std::size_t row = static_cast<std::size_t>(token_id);

        if (table.dtype == DType::FP32) {
            const float* src = reinterpret_cast<const float*>(table.data) + row * hidden;
            std::memcpy(out, src, hidden * sizeof(float));
            return;
        }

        if (table.dtype == DType::Q8_0) {
            const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(table.data);
            if (hidden % kDefaultBlockSize == 0) {
                const std::size_t blocks_per_row = hidden / kDefaultBlockSize;
                dequantize_q8_0(blocks + row * blocks_per_row, out, hidden);
            } else {
                const std::size_t base = row * hidden;
                for (std::size_t c = 0; c < hidden; ++c) {
                    const std::size_t flat = base + c;
                    const BlockQ8_0& blk = blocks[flat / kDefaultBlockSize];
                    out[c] = static_cast<float>(blk.quants[flat % kDefaultBlockSize]) * blk.scale;
                }
            }
            return;
        }

        if (table.dtype == DType::Q4_0) {
            constexpr std::size_t kHalf = kDefaultBlockSize / 2;
            const BlockQ4_0* blocks = reinterpret_cast<const BlockQ4_0*>(table.data);
            if (hidden % kDefaultBlockSize == 0) {
                const std::size_t blocks_per_row = hidden / kDefaultBlockSize;
                dequantize_q4_0(blocks + row * blocks_per_row, out, hidden);
            } else {
                const std::size_t base = row * hidden;
                for (std::size_t c = 0; c < hidden; ++c) {
                    const std::size_t flat = base + c;
                    const BlockQ4_0& blk = blocks[flat / kDefaultBlockSize];
                    const std::size_t j = flat % kDefaultBlockSize;
                    const int q = (j < kHalf)
                                      ? (static_cast<int>(blk.quants[j] & 0x0Fu) - 8)
                                      : (static_cast<int>((blk.quants[j - kHalf] >> 4) & 0x0Fu) - 8);
                    out[c] = static_cast<float>(q) * blk.scale;
                }
            }
            return;
        }

        throw std::runtime_error("CpuScalarBackend::embedding_lookup: unsupported dtype");
    }

    void rope(float* q, float* k, uint32_t num_heads, uint32_t num_kv_heads,
              uint32_t head_dim, const float* cos_row, const float* sin_row) const override {
        const uint32_t half = head_dim / 2;
        for (uint32_t h = 0; h < num_heads; ++h) {
            float* qh = q + static_cast<std::size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float x1 = qh[i];
                const float x2 = qh[i + half];
                const float c = cos_row[i];
                const float s = sin_row[i];
                qh[i] = x1 * c - x2 * s;
                qh[i + half] = x2 * c + x1 * s;
            }
        }
        for (uint32_t h = 0; h < num_kv_heads; ++h) {
            float* kh = k + static_cast<std::size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float x1 = kh[i];
                const float x2 = kh[i + half];
                const float c = cos_row[i];
                const float s = sin_row[i];
                kh[i] = x1 * c - x2 * s;
                kh[i + half] = x2 * c + x1 * s;
            }
        }
    }

    void softmax(float* x, std::size_t n) const override {
        if (n == 0) return;
        float max_val = x[0];
        for (std::size_t i = 1; i < n; ++i) {
            if (x[i] > max_val) max_val = x[i];
        }
        float sum = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i] - max_val);
            sum += x[i];
        }
        const float inv_sum = 1.0f / sum;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] *= inv_sum;
        }
    }

    void swiglu(float* gate, const float* up, std::size_t n) const override {
        for (std::size_t i = 0; i < n; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            gate[i] = silu * up[i];
        }
    }

    void vec_add(float* out, const float* a, const float* b, std::size_t n) const override {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = a[i] + b[i];
        }
    }

    void attention_decode(float* out, const float* q,
                          const float* k_cache, const float* v_cache,
                          uint32_t num_heads, uint32_t num_kv_heads,
                          uint32_t head_dim, uint32_t seq_len,
                          uint32_t max_seq_len, float* scratch) const override {
        const uint32_t kv_group_size = num_heads / num_kv_heads;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t kv_head_stride = static_cast<std::size_t>(max_seq_len) * head_dim;

        for (uint32_t h = 0; h < num_heads; ++h) {
            const uint32_t kv_h = h / kv_group_size;
            const float* qh = q + static_cast<std::size_t>(h) * head_dim;
            const float* kh_base = k_cache + static_cast<std::size_t>(kv_h) * kv_head_stride;
            const float* vh_base = v_cache + static_cast<std::size_t>(kv_h) * kv_head_stride;

            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* kt = kh_base + static_cast<std::size_t>(t) * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += qh[d] * kt[d];
                }
                scratch[t] = dot * inv_sqrt_d;
            }

            softmax(scratch, seq_len);

            float* oh = out + static_cast<std::size_t>(h) * head_dim;
            std::memset(oh, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float w = scratch[t];
                const float* vt = vh_base + static_cast<std::size_t>(t) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    oh[d] += w * vt[d];
                }
            }
        }
    }

    void attention_decode_paged(float* out, const float* q,
                                const float* k_pool, const float* v_pool,
                                const uint32_t* block_ids, uint32_t num_logical_blocks,
                                uint32_t block_size, std::size_t block_stride,
                                std::size_t layer_stride, std::size_t head_stride,
                                uint32_t layer, uint32_t num_heads,
                                uint32_t num_kv_heads, uint32_t head_dim,
                                uint32_t seq_len, float* scratch) const override {
        const uint32_t kv_group_size = num_heads / num_kv_heads;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t layer_off = static_cast<std::size_t>(layer) * layer_stride;

        for (uint32_t h = 0; h < num_heads; ++h) {
            const uint32_t kv_h = h / kv_group_size;
            const std::size_t lh_off = layer_off + static_cast<std::size_t>(kv_h) * head_stride;
            const float* qh = q + static_cast<std::size_t>(h) * head_dim;

            // 1. QK^T across physical blocks
            uint32_t t = 0;
            for (uint32_t lb = 0; lb < num_logical_blocks && t < seq_len; ++lb) {
                const uint32_t pb = block_ids[lb];
                const float* k_blk = k_pool + static_cast<std::size_t>(pb) * block_stride + lh_off;
                const uint32_t slots = (seq_len - t) < block_size ? (seq_len - t) : block_size;
                for (uint32_t s = 0; s < slots; ++s, ++t) {
                    const float* kt = k_blk + static_cast<std::size_t>(s) * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        dot += qh[d] * kt[d];
                    }
                    scratch[t] = dot * inv_sqrt_d;
                }
            }

            softmax(scratch, seq_len);

            // 2. Weighted sum of V across physical blocks
            float* oh = out + static_cast<std::size_t>(h) * head_dim;
            std::memset(oh, 0, head_dim * sizeof(float));
            t = 0;
            for (uint32_t lb = 0; lb < num_logical_blocks && t < seq_len; ++lb) {
                const uint32_t pb = block_ids[lb];
                const float* v_blk = v_pool + static_cast<std::size_t>(pb) * block_stride + lh_off;
                const uint32_t slots = (seq_len - t) < block_size ? (seq_len - t) : block_size;
                for (uint32_t s = 0; s < slots; ++s, ++t) {
                    const float w = scratch[t];
                    const float* vt = v_blk + static_cast<std::size_t>(s) * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        oh[d] += w * vt[d];
                    }
                }
            }
        }
    }
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_scalar_backend() {
    return std::make_unique<CpuScalarBackend>();
}

}  // namespace mvlm
