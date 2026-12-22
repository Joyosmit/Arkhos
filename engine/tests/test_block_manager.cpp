#include "mvlm/block_manager.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

void test_alloc_free_and_oom() {
    mvlm::BlockManager bm(/*num_blocks=*/4, /*num_layers=*/2, /*num_kv_heads=*/2,
                          /*head_dim=*/4, /*block_size=*/4, /*enable_prefix_caching=*/false);
    CHECK(bm.num_blocks() == 4);
    CHECK(bm.stats().free_blocks == 4);
    CHECK(bm.stats().active_blocks == 0);

    std::vector<uint32_t> ids;
    for (int i = 0; i < 4; ++i) {
        uint32_t id = bm.allocate_block();
        CHECK(id != mvlm::kInvalidBlockId);
        CHECK(bm.ref_count(id) == 1);
        ids.push_back(id);
    }
    CHECK(!bm.can_allocate(1));
    CHECK(bm.allocate_block() == mvlm::kInvalidBlockId);  // Graceful OOM

    for (uint32_t id : ids) {
        bm.release_block(id);
    }
    auto st = bm.stats();
    CHECK(st.active_blocks == 0);
    CHECK(st.free_blocks == 4);
}

void test_memory_budget_calculation() {
    const std::size_t bpb = mvlm::BlockManager::bytes_per_block(2, 2, 16, 8);
    // 2 * 2 * 2 * 8 * 16 * 4 = 4096 bytes per block
    CHECK(bpb == 4096);
    // 1 MB = 256 blocks of 4096 bytes
    auto bm = mvlm::BlockManager::from_memory_budget_mb(1.0, 2, 2, 16, 8);
    CHECK(bm.num_blocks() == 256);

    auto bm_tiny = mvlm::BlockManager::from_memory_budget_mb(0.0001, 2, 2, 16, 8);
    CHECK(bm_tiny.num_blocks() == 0);
    CHECK(bm_tiny.allocate_block() == mvlm::kInvalidBlockId);
}

void test_interleaved_sequences_and_cow() {
    mvlm::BlockManager bm(6, 1, 1, 4, 4, false);
    mvlm::BlockTable s1, s2;

    // Interleave allocations across s1 and s2
    CHECK(bm.ensure_slot(s1, 0));
    CHECK(bm.ensure_slot(s2, 0));
    CHECK(bm.ensure_slot(s1, 4));  // second block for s1
    CHECK(bm.ensure_slot(s2, 4));  // second block for s2
    CHECK(s1.block_ids.size() == 2);
    CHECK(s2.block_ids.size() == 2);
    CHECK(s1.block_ids[0] != s2.block_ids[0]);

    // Write KV data to s1's block 0, retain it as shared, then COW it
    std::vector<float> k = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> v = {5.0f, 6.0f, 7.0f, 8.0f};
    uint32_t orig_blk = s1.block_ids[0];
    bm.write_kv(orig_blk, 0, 0, k.data(), v.data());

    bm.retain_block(orig_blk);
    CHECK(bm.ref_count(orig_blk) == 2);

    uint32_t cow_blk = bm.cow_block(orig_blk);
    CHECK(cow_blk != mvlm::kInvalidBlockId);
    CHECK(cow_blk != orig_blk);
    CHECK(bm.ref_count(orig_blk) == 1);
    CHECK(bm.ref_count(cow_blk) == 1);

    // Verify KV data was faithfully copied to cow_blk
    const float* k_cow = bm.k_pool() + static_cast<std::size_t>(cow_blk) * bm.block_stride();
    for (int d = 0; d < 4; ++d) {
        CHECK(std::fabs(k_cow[d] - k[d]) < 1e-6f);
    }

    s1.block_ids[0] = cow_blk;
    bm.release_block(orig_blk);
    bm.free_sequence(s1);
    bm.free_sequence(s2);
    CHECK(bm.stats().active_blocks == 0);
    CHECK(bm.stats().free_blocks == 6);
}

void test_prefix_caching_and_lru_eviction() {
    mvlm::BlockManager bm(/*num_blocks=*/3, /*num_layers=*/1, /*num_kv_heads=*/1,
                          /*head_dim=*/4, /*block_size=*/4, /*enable_prefix_caching=*/true);

    // Sequence 1 with 9 tokens -> 2 full blocks (tokens 0..3 and 4..7) + 1 partial block
    std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    mvlm::BlockTable t1;
    CHECK(bm.match_prefix(p1, t1) == 0);

    for (uint32_t pos = 0; pos < p1.size(); ++pos) {
        CHECK(bm.ensure_slot(t1, pos));
        if ((pos + 1) % 4 == 0) {
            uint32_t lb = (pos + 1) / 4 - 1;
            uint64_t parent = lb == 0 ? 0ULL : t1.block_hashes[lb - 1];
            uint64_t h = mvlm::BlockManager::compute_block_hash(parent, p1.data() + lb * 4, 4);
            bm.seal_block(t1, lb, h);
        }
    }
    CHECK(bm.stats().cached_blocks == 2);
    bm.free_sequence(t1);
    // All 3 blocks are now unreferenced (2 in LRU prefix cache, 1 in free_blocks)
    CHECK(bm.stats().active_blocks == 0);
    CHECK(bm.stats().free_blocks == 3);
    CHECK(bm.stats().cached_blocks == 2);

    // Sequence 2 shares all 8 prefix tokens, differs at token 8 -> should hit both blocks!
    std::vector<int32_t> p2 = {10, 20, 30, 40, 50, 60, 70, 80, 99};
    mvlm::BlockTable t2;
    uint32_t skipped = bm.match_prefix(p2, t2);
    CHECK(skipped == 8);
    CHECK(bm.stats().prefix_cache_hits == 2);
    CHECK(bm.stats().active_blocks == 2);
    bm.free_sequence(t2);
    CHECK(bm.stats().active_blocks == 0);

    // Exact 8-token prompt must leave at least 1 token uncached (skips only 4 tokens, not 8)
    std::vector<int32_t> p_exact = {10, 20, 30, 40, 50, 60, 70, 80};
    mvlm::BlockTable t_exact;
    CHECK(bm.match_prefix(p_exact, t_exact) == 4);
    bm.free_sequence(t_exact);

    // Allocate all 3 blocks fresh -> must evict both LRU cached blocks cleanly
    uint32_t a = bm.allocate_block();
    uint32_t b = bm.allocate_block();
    uint32_t c = bm.allocate_block();
    CHECK(a != mvlm::kInvalidBlockId && b != mvlm::kInvalidBlockId && c != mvlm::kInvalidBlockId);
    CHECK(bm.stats().cached_blocks == 0);
    CHECK(bm.allocate_block() == mvlm::kInvalidBlockId);
    bm.release_block(a);
    bm.release_block(b);
    bm.release_block(c);
    CHECK(bm.stats().active_blocks == 0);
    CHECK(bm.stats().free_blocks == 3);
}

}  // namespace

int main() {
    test_alloc_free_and_oom();
    test_memory_budget_calculation();
    test_interleaved_sequences_and_cow();
    test_prefix_caching_and_lru_eviction();
    std::cout << "test_block_manager: ALL PASSED\n";
    return 0;
}
