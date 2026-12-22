#include "mvlm/scheduler.hpp"

#include <algorithm>

namespace mvlm {

Scheduler::Scheduler(BlockManager& bm, SchedulerConfig cfg) : bm_(bm), cfg_(cfg) {}

void Scheduler::add_request(std::shared_ptr<Sequence> seq) {
    if (!seq) return;
    seq->state = SeqState::WAITING;
    ++metrics_.total_requests;
    metrics_.total_prompt_tokens += seq->prompt_ids.size();
    waiting_.push_back(std::move(seq));
}

bool Scheduler::needs_new_block(const Sequence& seq) const noexcept {
    const uint32_t bs = bm_.block_size();
    const uint32_t logical_blk = seq.num_computed_tokens / bs;
    return logical_blk >= seq.block_table.block_ids.size();
}

void Scheduler::preempt_sequence(std::shared_ptr<Sequence> seq) {
    bm_.free_sequence(seq->block_table);
    // Recompute policy: preserve prompt + already-generated tokens; they will be
    // re-prefilled (with prefix caching!) when rescheduled.
    seq->num_computed_tokens = 0;
    seq->cached_prompt_tokens = 0;
    seq->state = SeqState::PREEMPTED;
    ++metrics_.preemptions;
    waiting_.push_front(std::move(seq));
}

std::vector<ScheduledItem> Scheduler::schedule() {
    std::vector<ScheduledItem> batch;
    uint32_t token_budget = cfg_.max_num_batched_tokens;
    bool preempted_this_step = false;
    uint32_t reserved_blocks = 0;

    // 1. Schedule currently running sequences first; preempt newest if KV blocks are exhausted.
    std::size_t idx = 0;
    while (idx < running_.size() && token_budget > 0) {
        auto seq = running_[idx];
        const uint32_t remaining = seq->total_tokens() - seq->num_computed_tokens;
        if (remaining == 0) {
            ++idx;
            continue;
        }

        // Ensure at least 1 block can be allocated if this sequence is at a block boundary
        while (needs_new_block(*seq) && !bm_.can_allocate(reserved_blocks + 1)) {
            if (running_.size() > 1) {
                auto victim = running_.back();
                running_.pop_back();
                const bool victim_is_self = (victim == seq);
                preempt_sequence(std::move(victim));
                preempted_this_step = true;
                if (victim_is_self) {
                    seq.reset();
                    break;
                }
            } else {
                // Even as the sole running sequence, KV pool cannot hold 1 more block -> abort
                running_.erase(running_.begin() + static_cast<std::ptrdiff_t>(idx));
                bm_.free_sequence(seq->block_table);
                seq->state = SeqState::ABORTED;
                seq->finish_reason = FinishReason::OOM_ABORT;
                seq->finished_at = std::chrono::steady_clock::now();
                ++metrics_.aborted_requests;
                if (seq->on_token) {
                    seq->on_token(-1, "", true, FinishReason::OOM_ABORT);
                }
                seq.reset();
                break;
            }
        }
        if (!seq) {
            continue;
        }

        // Compute how many tokens we can safely run within token_budget AND available blocks
        uint32_t alloc_tokens = std::min(remaining, token_budget);
        const uint32_t bs = bm_.block_size();
        const uint32_t end_pos = seq->num_computed_tokens + alloc_tokens - 1;
        const uint32_t needed_blocks = (end_pos / bs) + 1;
        const uint32_t have_blocks = static_cast<uint32_t>(seq->block_table.block_ids.size());
        if (needed_blocks > have_blocks) {
            const uint32_t extra = needed_blocks - have_blocks;
            const uint32_t avail_total = bm_.stats().free_blocks;
            const uint32_t avail = avail_total > reserved_blocks ? (avail_total - reserved_blocks) : 0;
            if (extra > avail) {
                const uint32_t max_blocks = have_blocks + avail;
                const uint32_t max_end_tokens = max_blocks * bs;
                if (max_end_tokens > seq->num_computed_tokens) {
                    alloc_tokens = std::min(alloc_tokens, max_end_tokens - seq->num_computed_tokens);
                } else {
                    alloc_tokens = 1;
                }
                reserved_blocks += avail;
            } else {
                reserved_blocks += extra;
            }
        }

        batch.push_back(ScheduledItem{seq, alloc_tokens});
        token_budget -= alloc_tokens;
        ++idx;
    }

    // 2. Admit waiting / preempted sequences (FCFS) while capacity & KV blocks permit
    //    (skip admission if we had to preempt a running sequence this step).
    while (!preempted_this_step && !waiting_.empty() &&
           running_.size() < cfg_.max_num_seqs && token_budget > 0) {
        auto seq = waiting_.front();

        // Pool completely empty -> cannot even start a single sequence
        if (bm_.num_blocks() == 0) {
            waiting_.pop_front();
            seq->state = SeqState::ABORTED;
            seq->finish_reason = FinishReason::OOM_ABORT;
            seq->finished_at = std::chrono::steady_clock::now();
            ++metrics_.aborted_requests;
            if (seq->on_token) {
                seq->on_token(-1, "", true, FinishReason::OOM_ABORT);
            }
            continue;
        }

        // Need at least 1 unreserved free block to begin
        if (!bm_.can_allocate(reserved_blocks + 1)) {
            break;
        }

        waiting_.pop_front();

        // Build full token list (prompt + any previously generated tokens if preempted)
        std::vector<int32_t> full_tokens = seq->prompt_ids;
        full_tokens.insert(full_tokens.end(), seq->generated_ids.begin(), seq->generated_ids.end());

        const uint32_t cached = bm_.match_prefix(full_tokens, seq->block_table);
        seq->num_computed_tokens = cached;
        seq->cached_prompt_tokens = std::min<uint32_t>(cached, static_cast<uint32_t>(seq->prompt_ids.size()));

        // Double-check we still have a block if the uncached tail starts on a block boundary
        if (needs_new_block(*seq) && !bm_.can_allocate(1)) {
            bm_.free_sequence(seq->block_table);
            seq->num_computed_tokens = 0;
            seq->cached_prompt_tokens = 0;
            waiting_.push_front(std::move(seq));
            break;
        }

        seq->state = SeqState::RUNNING;
        running_.push_back(seq);

        const uint32_t remaining = seq->total_tokens() - seq->num_computed_tokens;
        uint32_t alloc_tokens = std::min(remaining, token_budget);

        const uint32_t bs = bm_.block_size();
        const uint32_t end_pos = seq->num_computed_tokens + alloc_tokens - 1;
        const uint32_t needed_blocks = (end_pos / bs) + 1;
        const uint32_t have_blocks = static_cast<uint32_t>(seq->block_table.block_ids.size());
        if (needed_blocks > have_blocks) {
            const uint32_t extra = needed_blocks - have_blocks;
            const uint32_t avail_total = bm_.stats().free_blocks;
            const uint32_t avail = avail_total > reserved_blocks ? (avail_total - reserved_blocks) : 0;
            if (extra > avail) {
                const uint32_t max_end_tokens = (have_blocks + avail) * bs;
                if (max_end_tokens > seq->num_computed_tokens) {
                    alloc_tokens = std::min(alloc_tokens, max_end_tokens - seq->num_computed_tokens);
                } else {
                    alloc_tokens = 1;
                }
                reserved_blocks += avail;
            } else {
                reserved_blocks += extra;
            }
        }

        batch.push_back(ScheduledItem{seq, alloc_tokens});
        token_budget -= alloc_tokens;
    }

    return batch;
}

void Scheduler::record_first_token(const std::shared_ptr<Sequence>& seq) {
    if (!seq || seq->has_first_token) return;
    seq->has_first_token = true;
    seq->first_token_at = std::chrono::steady_clock::now();
    const double ttft_ms =
        std::chrono::duration<double, std::milli>(seq->first_token_at - seq->created_at).count();
    metrics_.total_ttft_ms += ttft_ms;
    ++metrics_.ttft_samples;
}

void Scheduler::finish_sequence(const std::shared_ptr<Sequence>& seq, FinishReason reason) {
    if (!seq) return;
    bm_.free_sequence(seq->block_table);
    seq->finish_reason = reason;
    seq->state = (reason == FinishReason::OOM_ABORT) ? SeqState::ABORTED : SeqState::FINISHED;
    seq->finished_at = std::chrono::steady_clock::now();

    auto it = std::find(running_.begin(), running_.end(), seq);
    if (it != running_.end()) {
        running_.erase(it);
    }

    if (reason == FinishReason::OOM_ABORT) {
        ++metrics_.aborted_requests;
    } else {
        ++metrics_.completed_requests;
        metrics_.total_generated_tokens += seq->generated_ids.size();
        if (seq->has_first_token && seq->generated_ids.size() > 1) {
            const double decode_ms =
                std::chrono::duration<double, std::milli>(seq->finished_at - seq->first_token_at).count();
            metrics_.total_tpot_ms += decode_ms;
            metrics_.tpot_samples += (seq->generated_ids.size() - 1);
        }
    }

    if (seq->on_token) {
        seq->on_token(-1, "", true, reason);
    }
}

}  // namespace mvlm
