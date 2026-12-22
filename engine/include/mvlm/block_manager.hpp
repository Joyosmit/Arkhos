#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <unordered_map>
#include <vector>

namespace mvlm {

constexpr uint32_t kInvalidBlockId = std::numeric_limits<uint32_t>::max();

struct BlockTable {
    std::vector<uint32_t> block_ids;
    std::vector<uint64_t> block_hashes;  // chained prefix hash for each full logical block
    uint32_t num_tokens = 0;

    void clear() noexcept {
        block_ids.clear();
        block_hashes.clear();
        num_tokens = 0;
    }
};

struct BlockManagerStats {
    uint32_t total_blocks = 0;
    uint32_t active_blocks = 0;      // ref_count > 0
    uint32_t free_blocks = 0;        // ref_count == 0 (unhashed + evictable cached)
    uint32_t cached_blocks = 0;      // total blocks currently in prefix cache map
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;
};

// Fixed-size physical KV cache block pool with O(1) free-list allocation,
// reference counting, copy-on-write, and automatic prefix caching (LRU eviction).
//
// Physical memory layout:
//   k_pool / v_pool: [num_blocks, num_layers, num_kv_heads, block_size, head_dim]
class BlockManager {
public:
    BlockManager(uint32_t num_blocks,
                 uint32_t num_layers,
                 uint32_t num_kv_heads,
                 uint32_t head_dim,
                 uint32_t block_size = 16,
                 bool enable_prefix_caching = true);

    static BlockManager from_memory_budget_mb(double kv_cache_mb,
                                              uint32_t num_layers,
                                              uint32_t num_kv_heads,
                                              uint32_t head_dim,
                                              uint32_t block_size = 16,
                                              bool enable_prefix_caching = true);

    static std::size_t bytes_per_block(uint32_t num_layers,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t block_size) noexcept;

    static uint64_t compute_block_hash(uint64_t parent_hash,
                                       const int32_t* tokens,
                                       uint32_t block_size) noexcept;

    // Low-level block operations
    uint32_t allocate_block();
    void retain_block(uint32_t block_id);
    void release_block(uint32_t block_id);
    uint32_t ref_count(uint32_t block_id) const noexcept;
    bool can_allocate(uint32_t count) const noexcept;

    // Copy-on-write: if block_id has ref_count > 1, copies its KV data into a fresh block,
    // decrements ref_count on block_id, and returns the new block_id (or kInvalidBlockId on OOM).
    uint32_t cow_block(uint32_t block_id);

    // Sequence-level helpers
    // Looks up cached prefix blocks for prompt_ids (always leaving at least 1 token uncached
    // so the final prompt token is evaluated for logits). Returns number of cached tokens skipped.
    uint32_t match_prefix(const std::vector<int32_t>& prompt_ids, BlockTable& table);

    // Ensures a writable physical slot exists for logical position `pos` in `table`.
    // Allocates a new block on block boundaries or COWs if the tail block is shared.
    // Returns false on OOM.
    bool ensure_slot(BlockTable& table, uint32_t pos);

    // Registers a completed full block into the prefix cache (no-op if disabled or already cached).
    void seal_block(BlockTable& table, uint32_t logical_block_idx, uint64_t block_hash);

    // Releases all blocks owned by `table` and clears it.
    void free_sequence(BlockTable& table);

    // Writes k, v of shape [num_kv_heads, head_dim] into physical block `block_id`, slot `slot`.
    void write_kv(uint32_t block_id, uint32_t layer, uint32_t slot,
                  const float* k, const float* v);

    // Raw pool accessors for paged attention kernels
    const float* k_pool() const noexcept { return k_pool_.data(); }
    const float* v_pool() const noexcept { return v_pool_.data(); }
    std::size_t block_stride() const noexcept { return block_stride_; }
    std::size_t layer_stride() const noexcept { return layer_stride_; }
    std::size_t head_stride() const noexcept { return head_stride_; }

    uint32_t num_blocks() const noexcept { return num_blocks_; }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t num_kv_heads() const noexcept { return num_kv_heads_; }
    uint32_t head_dim() const noexcept { return head_dim_; }
    uint32_t block_size() const noexcept { return block_size_; }
    bool prefix_caching_enabled() const noexcept { return enable_prefix_caching_; }

    BlockManagerStats stats() const noexcept;

private:
    struct BlockMeta {
        uint32_t ref_count = 0;
        bool has_hash = false;
        uint64_t hash = 0;
        bool in_evictable_lru = false;
        std::list<uint32_t>::iterator lru_it;
    };

    void remove_from_lru(uint32_t block_id);
    void push_to_lru(uint32_t block_id);

    uint32_t num_blocks_;
    uint32_t num_layers_;
    uint32_t num_kv_heads_;
    uint32_t head_dim_;
    uint32_t block_size_;
    bool enable_prefix_caching_;

    std::size_t head_stride_;   // block_size * head_dim
    std::size_t layer_stride_;  // num_kv_heads * block_size * head_dim
    std::size_t block_stride_;  // num_layers * num_kv_heads * block_size * head_dim

    std::vector<float> k_pool_;
    std::vector<float> v_pool_;
    std::vector<BlockMeta> meta_;

    std::vector<uint32_t> free_blocks_;                  // unhashed free blocks (O(1) stack)
    std::list<uint32_t> evictable_lru_;                  // ref_count == 0 & has_hash (front = oldest)
    std::unordered_map<uint64_t, uint32_t> prefix_map_;  // hash -> physical block_id

    uint32_t active_blocks_ = 0;
    uint64_t prefix_hits_ = 0;
    uint64_t prefix_misses_ = 0;
};

}  // namespace mvlm
