#include "mvlm/block_manager.hpp"

#include <cstring>
#include <stdexcept>

namespace mvlm {

std::size_t BlockManager::bytes_per_block(uint32_t num_layers,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t block_size) noexcept {
    // 2 tensors (K and V) * float32
    return static_cast<std::size_t>(2) * num_layers * num_kv_heads * block_size * head_dim * sizeof(float);
}

uint64_t BlockManager::compute_block_hash(uint64_t parent_hash,
                                          const int32_t* tokens,
                                          uint32_t block_size) noexcept {
    // Chained 64-bit FNV-1a + splitmix finalizer
    uint64_t h = parent_hash ^ 0xcbf29ce484222325ULL;
    constexpr uint64_t kPrime = 0x100000001b3ULL;
    for (uint32_t i = 0; i < block_size; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= v;
        h *= kPrime;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

BlockManager::BlockManager(uint32_t num_blocks,
                           uint32_t num_layers,
                           uint32_t num_kv_heads,
                           uint32_t head_dim,
                           uint32_t block_size,
                           bool enable_prefix_caching)
    : num_blocks_(num_blocks),
      num_layers_(num_layers),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      block_size_(block_size),
      enable_prefix_caching_(enable_prefix_caching),
      head_stride_(static_cast<std::size_t>(block_size) * head_dim),
      layer_stride_(static_cast<std::size_t>(num_kv_heads) * head_stride_),
      block_stride_(static_cast<std::size_t>(num_layers) * layer_stride_),
      k_pool_(static_cast<std::size_t>(num_blocks) * block_stride_, 0.0f),
      v_pool_(static_cast<std::size_t>(num_blocks) * block_stride_, 0.0f),
      meta_(num_blocks) {
    if (block_size == 0 || num_layers == 0 || num_kv_heads == 0 || head_dim == 0) {
        throw std::invalid_argument("BlockManager: dimensions and block_size must be > 0");
    }
    free_blocks_.reserve(num_blocks);
    // Push in reverse so block 0 is allocated first
    for (uint32_t i = num_blocks; i > 0; --i) {
        free_blocks_.push_back(i - 1);
    }
}

BlockManager BlockManager::from_memory_budget_mb(double kv_cache_mb,
                                                 uint32_t num_layers,
                                                 uint32_t num_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t block_size,
                                                 bool enable_prefix_caching) {
    if (kv_cache_mb <= 0.0) {
        return BlockManager(0, num_layers, num_kv_heads, head_dim, block_size, enable_prefix_caching);
    }
    const std::size_t bpb = bytes_per_block(num_layers, num_kv_heads, head_dim, block_size);
    const double total_bytes = kv_cache_mb * 1024.0 * 1024.0;
    const uint32_t nblocks = static_cast<uint32_t>(total_bytes / static_cast<double>(bpb));
    return BlockManager(nblocks, num_layers, num_kv_heads, head_dim, block_size, enable_prefix_caching);
}

void BlockManager::remove_from_lru(uint32_t block_id) {
    auto& m = meta_[block_id];
    if (m.in_evictable_lru) {
        evictable_lru_.erase(m.lru_it);
        m.in_evictable_lru = false;
    }
}

void BlockManager::push_to_lru(uint32_t block_id) {
    auto& m = meta_[block_id];
    if (!m.in_evictable_lru) {
        evictable_lru_.push_back(block_id);
        m.lru_it = std::prev(evictable_lru_.end());
        m.in_evictable_lru = true;
    }
}

bool BlockManager::can_allocate(uint32_t count) const noexcept {
    return (free_blocks_.size() + evictable_lru_.size()) >= count;
}

uint32_t BlockManager::allocate_block() {
    uint32_t id = kInvalidBlockId;
    if (!free_blocks_.empty()) {
        id = free_blocks_.back();
        free_blocks_.pop_back();
    } else if (!evictable_lru_.empty()) {
        // Evict oldest unreferenced cached prefix block
        id = evictable_lru_.front();
        evictable_lru_.pop_front();
        auto& m = meta_[id];
        m.in_evictable_lru = false;
        if (m.has_hash) {
            auto it = prefix_map_.find(m.hash);
            if (it != prefix_map_.end() && it->second == id) {
                prefix_map_.erase(it);
            }
            m.has_hash = false;
            m.hash = 0;
        }
    } else {
        return kInvalidBlockId;
    }

    meta_[id].ref_count = 1;
    ++active_blocks_;
    return id;
}

void BlockManager::retain_block(uint32_t block_id) {
    if (block_id >= num_blocks_) {
        throw std::out_of_range("BlockManager::retain_block: invalid block_id");
    }
    auto& m = meta_[block_id];
    if (m.ref_count == 0) {
        remove_from_lru(block_id);
        ++active_blocks_;
    }
    ++m.ref_count;
}

void BlockManager::release_block(uint32_t block_id) {
    if (block_id >= num_blocks_) {
        throw std::out_of_range("BlockManager::release_block: invalid block_id");
    }
    auto& m = meta_[block_id];
    if (m.ref_count == 0) {
        throw std::logic_error("BlockManager::release_block: double release on block_id");
    }
    --m.ref_count;
    if (m.ref_count == 0) {
        --active_blocks_;
        if (enable_prefix_caching_ && m.has_hash) {
            push_to_lru(block_id);
        } else {
            free_blocks_.push_back(block_id);
        }
    }
}

uint32_t BlockManager::ref_count(uint32_t block_id) const noexcept {
    if (block_id >= num_blocks_) return 0;
    return meta_[block_id].ref_count;
}

uint32_t BlockManager::cow_block(uint32_t block_id) {
    if (block_id >= num_blocks_) {
        throw std::out_of_range("BlockManager::cow_block: invalid block_id");
    }
    if (meta_[block_id].ref_count <= 1 && !meta_[block_id].has_hash) {
        return block_id;
    }
    uint32_t new_id = allocate_block();
    if (new_id == kInvalidBlockId) {
        return kInvalidBlockId;
    }
    const std::size_t src_off = static_cast<std::size_t>(block_id) * block_stride_;
    const std::size_t dst_off = static_cast<std::size_t>(new_id) * block_stride_;
    std::memcpy(&k_pool_[dst_off], &k_pool_[src_off], block_stride_ * sizeof(float));
    std::memcpy(&v_pool_[dst_off], &v_pool_[src_off], block_stride_ * sizeof(float));
    release_block(block_id);
    return new_id;
}

uint32_t BlockManager::match_prefix(const std::vector<int32_t>& prompt_ids, BlockTable& table) {
    if (!enable_prefix_caching_ || prompt_ids.size() <= block_size_) {
        return 0;
    }
    // Always leave at least 1 token uncached so the final prompt token runs forward_token() for logits
    const uint32_t max_full_blocks = static_cast<uint32_t>((prompt_ids.size() - 1) / block_size_);
    uint64_t parent_hash = 0;
    uint32_t cached_tokens = 0;

    for (uint32_t b = 0; b < max_full_blocks; ++b) {
        const uint64_t h = compute_block_hash(parent_hash,
                                              prompt_ids.data() + static_cast<std::size_t>(b) * block_size_,
                                              block_size_);
        auto it = prefix_map_.find(h);
        if (it == prefix_map_.end()) {
            ++prefix_misses_;
            break;
        }
        const uint32_t phys_id = it->second;
        retain_block(phys_id);
        table.block_ids.push_back(phys_id);
        table.block_hashes.push_back(h);
        cached_tokens += block_size_;
        table.num_tokens = cached_tokens;
        parent_hash = h;
        ++prefix_hits_;
    }
    return cached_tokens;
}

bool BlockManager::ensure_slot(BlockTable& table, uint32_t pos) {
    const uint32_t logical_block = pos / block_size_;
    const uint32_t slot = pos % block_size_;

    if (logical_block < table.block_ids.size()) {
        // Writing into an existing block: COW if shared or already sealed in prefix cache
        const uint32_t phys_id = table.block_ids[logical_block];
        if (meta_[phys_id].ref_count > 1 || meta_[phys_id].has_hash) {
            uint32_t new_id = cow_block(phys_id);
            if (new_id == kInvalidBlockId) return false;
            table.block_ids[logical_block] = new_id;
        }
        if (pos + 1 > table.num_tokens) {
            table.num_tokens = pos + 1;
        }
        return true;
    }

    // Need to allocate new block(s) up to logical_block
    while (table.block_ids.size() <= logical_block) {
        uint32_t phys_id = allocate_block();
        if (phys_id == kInvalidBlockId) {
            return false;
        }
        table.block_ids.push_back(phys_id);
    }
    (void)slot;
    if (pos + 1 > table.num_tokens) {
        table.num_tokens = pos + 1;
    }
    return true;
}

void BlockManager::seal_block(BlockTable& table, uint32_t logical_block_idx, uint64_t block_hash) {
    if (!enable_prefix_caching_ || logical_block_idx >= table.block_ids.size()) {
        return;
    }
    const uint32_t phys_id = table.block_ids[logical_block_idx];
    auto& m = meta_[phys_id];
    if (m.has_hash) {
        return;
    }
    auto it = prefix_map_.find(block_hash);
    if (it != prefix_map_.end()) {
        // Another identical block is already cached; deduplicate by switching to it
        const uint32_t existing_id = it->second;
        if (existing_id != phys_id) {
            retain_block(existing_id);
            table.block_ids[logical_block_idx] = existing_id;
            release_block(phys_id);
        }
        if (table.block_hashes.size() <= logical_block_idx) {
            table.block_hashes.resize(logical_block_idx + 1, 0);
        }
        table.block_hashes[logical_block_idx] = block_hash;
        return;
    }

    m.has_hash = true;
    m.hash = block_hash;
    prefix_map_.emplace(block_hash, phys_id);
    if (table.block_hashes.size() <= logical_block_idx) {
        table.block_hashes.resize(logical_block_idx + 1, 0);
    }
    table.block_hashes[logical_block_idx] = block_hash;
}

void BlockManager::free_sequence(BlockTable& table) {
    for (uint32_t id : table.block_ids) {
        if (id != kInvalidBlockId) {
            release_block(id);
        }
    }
    table.clear();
}

void BlockManager::write_kv(uint32_t block_id, uint32_t layer, uint32_t slot,
                            const float* k, const float* v) {
    if (block_id >= num_blocks_ || layer >= num_layers_ || slot >= block_size_) {
        throw std::out_of_range("BlockManager::write_kv: index out of bounds");
    }
    const std::size_t base = static_cast<std::size_t>(block_id) * block_stride_ +
                             static_cast<std::size_t>(layer) * layer_stride_;
    for (uint32_t h = 0; h < num_kv_heads_; ++h) {
        const std::size_t dst_off =
            base + static_cast<std::size_t>(h) * head_stride_ + static_cast<std::size_t>(slot) * head_dim_;
        const std::size_t src_off = static_cast<std::size_t>(h) * head_dim_;
        std::memcpy(&k_pool_[dst_off], k + src_off, head_dim_ * sizeof(float));
        std::memcpy(&v_pool_[dst_off], v + src_off, head_dim_ * sizeof(float));
    }
}

BlockManagerStats BlockManager::stats() const noexcept {
    BlockManagerStats s;
    s.total_blocks = num_blocks_;
    s.active_blocks = active_blocks_;
    s.free_blocks = static_cast<uint32_t>(free_blocks_.size() + evictable_lru_.size());
    s.cached_blocks = static_cast<uint32_t>(prefix_map_.size());
    s.prefix_cache_hits = prefix_hits_;
    s.prefix_cache_misses = prefix_misses_;
    return s;
}

}  // namespace mvlm
