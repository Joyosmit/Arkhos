#include "mvlm/backend.hpp"
#include "mvlm/format.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool approx(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

void test_rmsnorm(const mvlm::ComputeBackend& be) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> w = {1.0f, 0.5f, 2.0f, 1.5f};
    std::vector<float> out(4, 0.0f);
    be.rmsnorm(out.data(), x.data(), w.data(), 4, 1e-5f);

    float rms = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        assert(approx(out[i], (x[i] / rms) * w[i], 1e-5f));
    }
}

void test_softmax(const mvlm::ComputeBackend& be) {
    // Large offset to verify numerical stability
    std::vector<float> x = {1000.0f, 1001.0f, 1002.0f};
    be.softmax(x.data(), x.size());
    float sum = x[0] + x[1] + x[2];
    assert(approx(sum, 1.0f, 1e-5f));
    assert(x[2] > x[1] && x[1] > x[0]);
    float e0 = std::exp(-2.0f), e1 = std::exp(-1.0f), e2 = 1.0f;
    float s = e0 + e1 + e2;
    assert(approx(x[0], e0 / s, 1e-5f));
    assert(approx(x[1], e1 / s, 1e-5f));
    assert(approx(x[2], e2 / s, 1e-5f));
}

void test_swiglu(const mvlm::ComputeBackend& be) {
    std::vector<float> gate = {-1.0f, 0.0f, 2.0f};
    std::vector<float> up = {3.0f, 5.0f, -4.0f};
    std::vector<float> orig = gate;
    be.swiglu(gate.data(), up.data(), gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        float silu = orig[i] / (1.0f + std::exp(-orig[i]));
        assert(approx(gate[i], silu * up[i], 1e-5f));
    }
}

void test_rope(const mvlm::ComputeBackend& be) {
    // 2 Q heads, 1 KV head, head_dim = 4 (half = 2)
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> k = {1.0f, 0.0f, 0.0f, 1.0f};
    // 90 degrees for dim 0 (cos=0, sin=1), 0 degrees for dim 1 (cos=1, sin=0)
    std::vector<float> cos_r = {0.0f, 1.0f};
    std::vector<float> sin_r = {1.0f, 0.0f};
    be.rope(q.data(), k.data(), 2, 1, 4, cos_r.data(), sin_r.data());

    // Head 0: (1, 3) rotated by 90 deg -> (-3, 1); (2, 4) rotated by 0 deg -> (2, 4)
    assert(approx(q[0], -3.0f));
    assert(approx(q[1], 2.0f));
    assert(approx(q[2], 1.0f));
    assert(approx(q[3], 4.0f));
    // KV Head 0: (1, 0) rotated by 90 deg -> (0, 1); (0, 1) rotated by 0 deg -> (0, 1)
    assert(approx(k[0], 0.0f));
    assert(approx(k[1], 0.0f));
    assert(approx(k[2], 1.0f));
    assert(approx(k[3], 1.0f));
}

void test_matvec_and_embedding_q8_0(const mvlm::ComputeBackend& be) {
    // 2 rows x 32 cols Q8_0 matrix
    mvlm::BlockQ8_0 blocks[2]{};
    blocks[0].scale = 0.5f;
    blocks[1].scale = 0.25f;
    for (int i = 0; i < 32; ++i) {
        blocks[0].quants[i] = 2;   // dequantized = 1.0
        blocks[1].quants[i] = -4;  // dequantized = -1.0
    }

    mvlm::TensorView w;
    w.name = "w";
    w.dtype = mvlm::DType::Q8_0;
    w.ndim = 2;
    w.shape[0] = 2;
    w.shape[1] = 32;
    w.num_elements = 64;
    w.nbytes = sizeof(blocks);
    w.data = reinterpret_cast<const uint8_t*>(blocks);

    std::vector<float> x(32, 1.5f);
    std::vector<float> out(2, 0.0f);
    be.matvec(out.data(), w, x.data());
    assert(approx(out[0], 32.0f * 1.5f, 1e-4f));
    assert(approx(out[1], -32.0f * 1.5f, 1e-4f));

    std::vector<float> emb(32, 0.0f);
    be.embedding_lookup(emb.data(), w, 1);
    for (int i = 0; i < 32; ++i) {
        assert(approx(emb[i], -1.0f, 1e-5f));
    }
}

void test_attention_decode_gqa(const mvlm::ComputeBackend& be) {
    // num_heads=4, num_kv_heads=2, head_dim=2, max_seq_len=4, seq_len=2
    const uint32_t num_heads = 4, num_kv_heads = 2, head_dim = 2, max_seq = 4, seq_len = 2;
    std::vector<float> q = {
        1.0f, 0.0f,  // h0 -> kv0
        0.0f, 1.0f,  // h1 -> kv0
        1.0f, 1.0f,  // h2 -> kv1
        -1.0f, 0.0f  // h3 -> kv1
    };
    // k_cache, v_cache: [2, 4, 2]
    std::vector<float> k_cache(num_kv_heads * max_seq * head_dim, 0.0f);
    std::vector<float> v_cache(num_kv_heads * max_seq * head_dim, 0.0f);
    // kv0, t=0: k=(1,0), v=(10, 20); t=1: k=(0,1), v=(30, 40)
    k_cache[0] = 1.0f; k_cache[1] = 0.0f;
    k_cache[2] = 0.0f; k_cache[3] = 1.0f;
    v_cache[0] = 10.0f; v_cache[1] = 20.0f;
    v_cache[2] = 30.0f; v_cache[3] = 40.0f;
    // kv1, t=0: k=(1,1), v=(1, 2); t=1: k=(1,1), v=(3, 4) -> equal scores => exact average (2, 3)
    const std::size_t kv1 = max_seq * head_dim;
    k_cache[kv1 + 0] = 1.0f; k_cache[kv1 + 1] = 1.0f;
    k_cache[kv1 + 2] = 1.0f; k_cache[kv1 + 3] = 1.0f;
    v_cache[kv1 + 0] = 1.0f; v_cache[kv1 + 1] = 2.0f;
    v_cache[kv1 + 2] = 3.0f; v_cache[kv1 + 3] = 4.0f;

    std::vector<float> out(num_heads * head_dim, 0.0f);
    std::vector<float> scratch(max_seq, 0.0f);
    be.attention_decode(out.data(), q.data(), k_cache.data(), v_cache.data(),
                        num_heads, num_kv_heads, head_dim, seq_len, max_seq, scratch.data());

    // For h2 & h3 (both map to kv1 where k0==k1), attention weights are [0.5, 0.5] -> out = (2, 3)
    assert(approx(out[4], 2.0f, 1e-4f));
    assert(approx(out[5], 3.0f, 1e-4f));
    assert(approx(out[6], 2.0f, 1e-4f));
    assert(approx(out[7], 3.0f, 1e-4f));

    // For h0: scores = [1/sqrt(2), 0]
    float w0 = std::exp(1.0f / std::sqrt(2.0f));
    float w1 = 1.0f;
    float p0 = w0 / (w0 + w1), p1 = w1 / (w0 + w1);
    assert(approx(out[0], p0 * 10.0f + p1 * 30.0f, 1e-4f));
    assert(approx(out[1], p0 * 20.0f + p1 * 40.0f, 1e-4f));
}

}  // namespace

int main() {
    auto be = mvlm::create_cpu_scalar_backend();
    test_rmsnorm(*be);
    test_softmax(*be);
    test_swiglu(*be);
    test_rope(*be);
    test_matvec_and_embedding_q8_0(*be);
    test_attention_decode_gqa(*be);
    std::cout << "test_ops_scalar: ALL PASSED\n";
    return 0;
}
