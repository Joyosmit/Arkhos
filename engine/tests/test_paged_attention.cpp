#include "mvlm/backend.hpp"
#include "mvlm/block_manager.hpp"
#include "mvlm/model.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    auto be = mvlm::create_cpu_scalar_backend();
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const uint32_t num_layers = 2;
    const uint32_t num_heads = 6;
    const uint32_t num_kv_heads = 2;
    const uint32_t head_dim = 8;
    const uint32_t max_seq_len = 32;

    std::vector<uint32_t> block_sizes = {4, 8, 16};
    std::vector<uint32_t> seq_lengths = {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25};

    for (uint32_t bs : block_sizes) {
        mvlm::ContiguousKVCache contig(num_layers, num_kv_heads, max_seq_len, head_dim);
        mvlm::BlockManager bm(/*num_blocks=*/32, num_layers, num_kv_heads, head_dim, bs, false);

        // Allocate dummy blocks first and free odd ones so physical block IDs are non-contiguous
        std::vector<uint32_t> decoys;
        for (int i = 0; i < 10; ++i) decoys.push_back(bm.allocate_block());
        for (int i = 0; i < 10; i += 2) bm.release_block(decoys[i]);

        mvlm::BlockTable table;
        for (uint32_t pos = 0; pos < 25; ++pos) {
            CHECK(bm.ensure_slot(table, pos));
            for (uint32_t l = 0; l < num_layers; ++l) {
                std::vector<float> k(num_kv_heads * head_dim);
                std::vector<float> v(num_kv_heads * head_dim);
                for (auto& x : k) x = dist(rng);
                for (auto& x : v) x = dist(rng);

                contig.append(l, pos, k.data(), v.data());
                bm.write_kv(table.block_ids[pos / bs], l, pos % bs, k.data(), v.data());
            }
        }

        std::vector<float> q(num_heads * head_dim);
        for (auto& x : q) x = dist(rng);

        std::vector<float> out_contig(num_heads * head_dim, 0.0f);
        std::vector<float> out_paged(num_heads * head_dim, 0.0f);
        std::vector<float> scratch(max_seq_len, 0.0f);

        for (uint32_t seq_len : seq_lengths) {
            for (uint32_t l = 0; l < num_layers; ++l) {
                be->attention_decode(out_contig.data(), q.data(),
                                     contig.k_layer(l), contig.v_layer(l),
                                     num_heads, num_kv_heads, head_dim,
                                     seq_len, max_seq_len, scratch.data());

                be->attention_decode_paged(out_paged.data(), q.data(),
                                           bm.k_pool(), bm.v_pool(),
                                           table.block_ids.data(),
                                           static_cast<uint32_t>(table.block_ids.size()),
                                           bs, bm.block_stride(), bm.layer_stride(), bm.head_stride(),
                                           l, num_heads, num_kv_heads, head_dim,
                                           seq_len, scratch.data());

                for (std::size_t i = 0; i < out_contig.size(); ++i) {
                    float diff = std::fabs(out_contig[i] - out_paged[i]);
                    CHECK(diff < 1e-5f);
                }
            }
        }

        bm.free_sequence(table);
        for (int i = 1; i < 10; i += 2) bm.release_block(decoys[i]);
        CHECK(bm.stats().active_blocks == 0);
    }

    std::cout << "test_paged_attention: ALL PASSED\n";
    return 0;
}
