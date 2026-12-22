#include "mvlm/backend.hpp"
#include "mvlm/block_manager.hpp"
#include "mvlm/format.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {

void check_close(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-4f) {
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > tol) {
            std::cerr << "Mismatch at idx " << i << ": a=" << a[i] << " b=" << b[i]
                      << " diff=" << diff << "\n";
            CHECK(diff <= tol);
        }
    }
}

void test_q4_0_dequantize_unit() {
    mvlm::BlockQ4_0 blk{};
    blk.scale = 0.5f;
    // low nibble = 1 (-7), high nibble = 15 (+7)
    for (int j = 0; j < 16; ++j) {
        blk.quants[j] = static_cast<uint8_t>((15u << 4) | 1u);
    }
    std::vector<float> out(32, 0.0f);
    mvlm::dequantize_q4_0(&blk, out.data(), 32);
    for (int j = 0; j < 16; ++j) {
        CHECK(std::fabs(out[static_cast<std::size_t>(j)] - (-3.5f)) < 1e-6f);
        CHECK(std::fabs(out[static_cast<std::size_t>(j + 16)] - 3.5f) < 1e-6f);
    }
}

void test_simd_vs_scalar_parity(int threads) {
    auto scalar = mvlm::create_cpu_scalar_backend();
    auto simd = mvlm::create_cpu_simd_backend(threads);

    std::mt19937 rng(42 + static_cast<unsigned>(threads));
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8dist(-127, 127);
    std::uniform_int_distribution<int> u8dist(0, 255);

    // 1. RMSNorm & vec_add (odd and multiple-of-8 sizes)
    for (std::size_t n : {7u, 32u, 131u, 576u}) {
        std::vector<float> x(n), w(n), b(n), o1(n), o2(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = fdist(rng);
            w[i] = fdist(rng);
            b[i] = fdist(rng);
        }
        scalar->rmsnorm(o1.data(), x.data(), w.data(), n, 1e-5f);
        simd->rmsnorm(o2.data(), x.data(), w.data(), n, 1e-5f);
        check_close(o1, o2, 1e-4f);

        scalar->vec_add(o1.data(), x.data(), b.data(), n);
        simd->vec_add(o2.data(), x.data(), b.data(), n);
        check_close(o1, o2, 1e-6f);
    }

    // 2. FP32 matvec (large rows >= 64 to exercise OpenMP + non-multiple-of-8 cols)
    {
        const std::size_t rows = 128, cols = 75;
        std::vector<float> wf(rows * cols), x(cols), o1(rows), o2(rows);
        for (auto& v : wf) v = fdist(rng);
        for (auto& v : x) v = fdist(rng);
        mvlm::TensorView tv;
        tv.name = "f32_w";
        tv.dtype = mvlm::DType::FP32;
        tv.ndim = 2;
        tv.shape[0] = rows;
        tv.shape[1] = cols;
        tv.num_elements = rows * cols;
        tv.nbytes = wf.size() * sizeof(float);
        tv.data = reinterpret_cast<const uint8_t*>(wf.data());

        scalar->matvec(o1.data(), tv, x.data());
        simd->matvec(o2.data(), tv, x.data());
        check_close(o1, o2, 1e-4f);
    }

    // 3. Q8_0 matvec & embedding (rows=160, cols=192 -> exercises AVX2 + OpenMP)
    {
        const std::size_t rows = 160, cols = 192;
        const std::size_t bpr = cols / 32;
        std::vector<mvlm::BlockQ8_0> blocks(rows * bpr);
        for (auto& blk : blocks) {
            blk.scale = std::fabs(fdist(rng)) * 0.05f;
            for (int j = 0; j < 32; ++j) blk.quants[j] = static_cast<int8_t>(i8dist(rng));
        }
        std::vector<float> x(cols), o1(rows), o2(rows);
        for (auto& v : x) v = fdist(rng);

        mvlm::TensorView tv;
        tv.name = "q8_w";
        tv.dtype = mvlm::DType::Q8_0;
        tv.ndim = 2;
        tv.shape[0] = rows;
        tv.shape[1] = cols;
        tv.num_elements = rows * cols;
        tv.nbytes = blocks.size() * sizeof(mvlm::BlockQ8_0);
        tv.data = reinterpret_cast<const uint8_t*>(blocks.data());

        scalar->matvec(o1.data(), tv, x.data());
        simd->matvec(o2.data(), tv, x.data());
        check_close(o1, o2, 1e-4f);

        std::vector<float> e1(cols), e2(cols);
        scalar->embedding_lookup(e1.data(), tv, 73);
        simd->embedding_lookup(e2.data(), tv, 73);
        check_close(e1, e2, 1e-6f);
    }

    // 4. Q4_0 matvec & embedding (rows=160, cols=192 -> exercises AVX2 nibble unpack + OpenMP)
    {
        const std::size_t rows = 160, cols = 192;
        const std::size_t bpr = cols / 32;
        std::vector<mvlm::BlockQ4_0> blocks(rows * bpr);
        for (auto& blk : blocks) {
            blk.scale = std::fabs(fdist(rng)) * 0.1f;
            for (int j = 0; j < 16; ++j) blk.quants[j] = static_cast<uint8_t>(u8dist(rng));
        }
        std::vector<float> x(cols), o1(rows), o2(rows);
        for (auto& v : x) v = fdist(rng);

        mvlm::TensorView tv;
        tv.name = "q4_w";
        tv.dtype = mvlm::DType::Q4_0;
        tv.ndim = 2;
        tv.shape[0] = rows;
        tv.shape[1] = cols;
        tv.num_elements = rows * cols;
        tv.nbytes = blocks.size() * sizeof(mvlm::BlockQ4_0);
        tv.data = reinterpret_cast<const uint8_t*>(blocks.data());

        scalar->matvec(o1.data(), tv, x.data());
        simd->matvec(o2.data(), tv, x.data());
        check_close(o1, o2, 1e-4f);

        std::vector<float> e1(cols), e2(cols);
        scalar->embedding_lookup(e1.data(), tv, 111);
        simd->embedding_lookup(e2.data(), tv, 111);
        check_close(e1, e2, 1e-6f);
    }

    // 5. Paged attention parity (head_dim=64 -> exercises AVX2 dot & axpy)
    {
        const uint32_t num_layers = 1, num_heads = 6, num_kv_heads = 2, head_dim = 64, bs = 8;
        mvlm::BlockManager bm(8, num_layers, num_kv_heads, head_dim, bs, false);
        mvlm::BlockTable table;
        for (uint32_t pos = 0; pos < 19; ++pos) {
            CHECK(bm.ensure_slot(table, pos));
            std::vector<float> k(num_kv_heads * head_dim), v(num_kv_heads * head_dim);
            for (auto& val : k) val = fdist(rng);
            for (auto& val : v) val = fdist(rng);
            bm.write_kv(table.block_ids[pos / bs], 0, pos % bs, k.data(), v.data());
        }
        std::vector<float> q(num_heads * head_dim);
        for (auto& val : q) val = fdist(rng);
        std::vector<float> o1(num_heads * head_dim), o2(num_heads * head_dim), scratch(32);

        scalar->attention_decode_paged(o1.data(), q.data(), bm.k_pool(), bm.v_pool(),
                                       table.block_ids.data(), static_cast<uint32_t>(table.block_ids.size()),
                                       bs, bm.block_stride(), bm.layer_stride(), bm.head_stride(),
                                       0, num_heads, num_kv_heads, head_dim, 19, scratch.data());
        simd->attention_decode_paged(o2.data(), q.data(), bm.k_pool(), bm.v_pool(),
                                     table.block_ids.data(), static_cast<uint32_t>(table.block_ids.size()),
                                     bs, bm.block_stride(), bm.layer_stride(), bm.head_stride(),
                                     0, num_heads, num_kv_heads, head_dim, 19, scratch.data());
        check_close(o1, o2, 1e-4f);
        bm.free_sequence(table);
    }
}

}  // namespace

int main() {
    test_q4_0_dequantize_unit();
    for (int threads : {1, 2, 4}) {
        test_simd_vs_scalar_parity(threads);
    }
    std::cout << "test_ops_simd: ALL PASSED\n";
    return 0;
}
