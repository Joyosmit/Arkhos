#include "mvlm/backend.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ARKHOS_HAS_OPENMP
#include <omp.h>
#endif

namespace mvlm {

namespace {

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline float dot_f32_avx2(const float* a, const float* b, std::size_t n) noexcept {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_f32_avx2(float* out, const float* v, float w, std::size_t n) noexcept {
    __m256 vw = _mm256_set1_ps(w);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vo = _mm256_loadu_ps(out + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        vo = _mm256_fmadd_ps(vw, vv, vo);
        _mm256_storeu_ps(out + i, vo);
    }
    for (; i < n; ++i) {
        out[i] += w * v[i];
    }
}

inline float dot_q8_0_row_avx2(const BlockQ8_0* row_blocks, const float* x,
                               std::size_t blocks_per_row) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const BlockQ8_0& blk = row_blocks[b];
        const float* xb = x + b * kDefaultBlockSize;
        const __m256 vscale = _mm256_set1_ps(blk.scale);

        // Load 32 int8 weights as two 128-bit halves
        const __m128i q_lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.quants));
        const __m128i q_hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.quants + 16));

        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo16));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo16, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi16));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi16, 8)));

        __m256 bsum0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
        bsum0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), bsum0);
        __m256 bsum1 = _mm256_mul_ps(f2, _mm256_loadu_ps(xb + 16));
        bsum1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), bsum1);

        acc0 = _mm256_fmadd_ps(bsum0, vscale, acc0);
        acc1 = _mm256_fmadd_ps(bsum1, vscale, acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

inline float dot_q4_0_row_avx2(const BlockQ4_0* row_blocks, const float* x,
                               std::size_t blocks_per_row) noexcept {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const BlockQ4_0& blk = row_blocks[b];
        const float* xb = x + b * kDefaultBlockSize;
        const __m256 vscale = _mm256_set1_ps(blk.scale);

        // Single 16-byte load unpacks all 32 nibbles:
        // lo16 -> elements 0..15, hi16 -> elements 16..31
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.quants));
        const __m128i lo_u8 = _mm_and_si128(packed, mask_lo);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

        const __m128i q_lo16 = _mm_sub_epi8(lo_u8, bias8);
        const __m128i q_hi16 = _mm_sub_epi8(hi_u8, bias8);

        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo16));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo16, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi16));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi16, 8)));

        __m256 bsum0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
        bsum0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), bsum0);
        __m256 bsum1 = _mm256_mul_ps(f2, _mm256_loadu_ps(xb + 16));
        bsum1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), bsum1);

        acc0 = _mm256_fmadd_ps(bsum0, vscale, acc0);
        acc1 = _mm256_fmadd_ps(bsum1, vscale, acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}
#endif

class CpuSimdBackend final : public ComputeBackend {
public:
    explicit CpuSimdBackend(int num_threads) : num_threads_(num_threads) {
#ifdef ARKHOS_HAS_OPENMP
        if (num_threads_ <= 0) {
            num_threads_ = omp_get_max_threads();
        }
#else
        num_threads_ = 1;
#endif
    }

    const char* name() const noexcept override {
#if defined(__AVX2__)
        return "cpu_simd_avx2";
#else
        return "cpu_simd_fallback";
#endif
    }

    void rmsnorm(float* out, const float* x, const float* weight,
                 std::size_t n, float eps) const override {
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            acc = _mm256_fmadd_ps(vx, vx, acc);
        }
        float ss = hsum256_ps(acc);
        for (; i < n; ++i) {
            ss += x[i] * x[i];
        }
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < n; ++i) {
            out[i] = x[i] * inv_rms * weight[i];
        }
#else
        double ss = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(x[i]);
            ss += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = x[i] * inv_rms * weight[i];
        }
#endif
    }

    void matvec(float* out, const TensorView& w, const float* x) const override {
        if (w.ndim != 2) {
            throw std::runtime_error("CpuSimdBackend::matvec: weight must be 2D: " + w.name);
        }
        const std::size_t rows = static_cast<std::size_t>(w.shape[0]);
        const std::size_t cols = static_cast<std::size_t>(w.shape[1]);
        const int threads = (rows >= 64) ? num_threads_ : 1;

        if (w.dtype == DType::FP32) {
            const float* wf = reinterpret_cast<const float*>(w.data);
#ifdef ARKHOS_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
            for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(rows); ++r) {
                const float* row = wf + static_cast<std::size_t>(r) * cols;
#if defined(__AVX2__)
                out[r] = dot_f32_avx2(row, x, cols);
#else
                float sum = 0.0f;
                for (std::size_t c = 0; c < cols; ++c) sum += row[c] * x[c];
                out[r] = sum;
#endif
            }
            return;
        }

        if (w.dtype == DType::Q8_0) {
            const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(w.data);
            if (cols % kDefaultBlockSize == 0) {
                const std::size_t bpr = cols / kDefaultBlockSize;
#ifdef ARKHOS_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
                for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(rows); ++r) {
                    const BlockQ8_0* row_blocks = blocks + static_cast<std::size_t>(r) * bpr;
#if defined(__AVX2__)
                    out[r] = dot_q8_0_row_avx2(row_blocks, x, bpr);
#else
                    float sum = 0.0f;
                    for (std::size_t b = 0; b < bpr; ++b) {
                        const BlockQ8_0& blk = row_blocks[b];
                        const float* xb = x + b * kDefaultBlockSize;
                        float bd = 0.0f;
                        for (std::size_t j = 0; j < kDefaultBlockSize; ++j) {
                            bd += static_cast<float>(blk.quants[j]) * xb[j];
                        }
                        sum += bd * blk.scale;
                    }
                    out[r] = sum;
#endif
                }
            } else {
                for (std::size_t r = 0; r < rows; ++r) {
                    float sum = 0.0f;
                    const std::size_t row_base = r * cols;
                    for (std::size_t c = 0; c < cols; ++c) {
                        const std::size_t flat = row_base + c;
                        const BlockQ8_0& blk = blocks[flat / kDefaultBlockSize];
                        sum += static_cast<float>(blk.quants[flat % kDefaultBlockSize]) * blk.scale * x[c];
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
                const std::size_t bpr = cols / kDefaultBlockSize;
#ifdef ARKHOS_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
                for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(rows); ++r) {
                    const BlockQ4_0* row_blocks = blocks + static_cast<std::size_t>(r) * bpr;
#if defined(__AVX2__)
                    out[r] = dot_q4_0_row_avx2(row_blocks, x, bpr);
#else
                    float sum = 0.0f;
                    for (std::size_t b = 0; b < bpr; ++b) {
                        const BlockQ4_0& blk = row_blocks[b];
                        const float* xb = x + b * kDefaultBlockSize;
                        float bd = 0.0f;
                        for (std::size_t j = 0; j < kHalf; ++j) {
                            const uint8_t p = blk.quants[j];
                            bd += static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * xb[j] +
                                  static_cast<float>(static_cast<int>((p >> 4) & 0x0Fu) - 8) * xb[j + kHalf];
                        }
                        sum += bd * blk.scale;
                    }
                    out[r] = sum;
#endif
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

        throw std::runtime_error("CpuSimdBackend::matvec: unsupported dtype for " + w.name);
    }

    void embedding_lookup(float* out, const TensorView& table, int32_t token_id) const override {
        if (table.ndim != 2) {
            throw std::runtime_error("CpuSimdBackend::embedding_lookup: table must be 2D");
        }
        const std::size_t vocab = static_cast<std::size_t>(table.shape[0]);
        const std::size_t hidden = static_cast<std::size_t>(table.shape[1]);
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab) {
            throw std::out_of_range("CpuSimdBackend::embedding_lookup: token_id out of range");
        }
        const std::size_t row = static_cast<std::size_t>(token_id);

        if (table.dtype == DType::FP32) {
            std::memcpy(out, reinterpret_cast<const float*>(table.data) + row * hidden,
                        hidden * sizeof(float));
            return;
        }
        if (table.dtype == DType::Q8_0) {
            const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(table.data);
            if (hidden % kDefaultBlockSize == 0) {
                dequantize_q8_0(blocks + row * (hidden / kDefaultBlockSize), out, hidden);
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
                dequantize_q4_0(blocks + row * (hidden / kDefaultBlockSize), out, hidden);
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
        throw std::runtime_error("CpuSimdBackend::embedding_lookup: unsupported dtype");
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
            gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
    }

    void vec_add(float* out, const float* a, const float* b, std::size_t n) const override {
#if defined(__AVX2__)
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        }
        for (; i < n; ++i) out[i] = a[i] + b[i];
#else
        for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
#endif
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
#if defined(__AVX2__)
                scratch[t] = dot_f32_avx2(qh, kt, head_dim) * inv_sqrt_d;
#else
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                scratch[t] = dot * inv_sqrt_d;
#endif
            }

            softmax(scratch, seq_len);

            float* oh = out + static_cast<std::size_t>(h) * head_dim;
            std::memset(oh, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* vt = vh_base + static_cast<std::size_t>(t) * head_dim;
#if defined(__AVX2__)
                axpy_f32_avx2(oh, vt, scratch[t], head_dim);
#else
                const float w = scratch[t];
                for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * vt[d];
#endif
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

            uint32_t t = 0;
            for (uint32_t lb = 0; lb < num_logical_blocks && t < seq_len; ++lb) {
                const uint32_t pb = block_ids[lb];
                const float* k_blk = k_pool + static_cast<std::size_t>(pb) * block_stride + lh_off;
                const uint32_t slots = (seq_len - t) < block_size ? (seq_len - t) : block_size;
                for (uint32_t s = 0; s < slots; ++s, ++t) {
                    const float* kt = k_blk + static_cast<std::size_t>(s) * head_dim;
#if defined(__AVX2__)
                    scratch[t] = dot_f32_avx2(qh, kt, head_dim) * inv_sqrt_d;
#else
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                    scratch[t] = dot * inv_sqrt_d;
#endif
                }
            }

            softmax(scratch, seq_len);

            float* oh = out + static_cast<std::size_t>(h) * head_dim;
            std::memset(oh, 0, head_dim * sizeof(float));
            t = 0;
            for (uint32_t lb = 0; lb < num_logical_blocks && t < seq_len; ++lb) {
                const uint32_t pb = block_ids[lb];
                const float* v_blk = v_pool + static_cast<std::size_t>(pb) * block_stride + lh_off;
                const uint32_t slots = (seq_len - t) < block_size ? (seq_len - t) : block_size;
                for (uint32_t s = 0; s < slots; ++s, ++t) {
                    const float* vt = v_blk + static_cast<std::size_t>(s) * head_dim;
#if defined(__AVX2__)
                    axpy_f32_avx2(oh, vt, scratch[t], head_dim);
#else
                    const float w = scratch[t];
                    for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * vt[d];
#endif
                }
            }
        }
    }

private:
    int num_threads_ = 0;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_simd_backend(int num_threads) {
    return std::make_unique<CpuSimdBackend>(num_threads);
}

}  // namespace mvlm
