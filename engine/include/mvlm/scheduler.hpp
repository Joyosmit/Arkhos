#pragma once

#include "mvlm/block_manager.hpp"
#include "mvlm/sampler.hpp"

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mvlm {

enum class SeqState {
    WAITING,
    RUNNING,
    PREEMPTED,
    FINISHED,
    ABORTED,
};

enum class FinishReason {
    NONE,
    STOP,
    LENGTH,
    OOM_ABORT,
};

inline const char* finish_reason_str(FinishReason r) noexcept {
    switch (r) {
        case FinishReason::STOP:
            return "stop";
        case FinishReason::LENGTH:
            return "length";
        case FinishReason::OOM_ABORT:
            return "error";
        default:
            return "";
    }
}

using TokenCallback = std::function<void(int32_t token_id, const std::string& piece,
                                         bool finished, FinishReason reason)>;

struct Sequence {
    uint64_t id = 0;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> generated_ids;
    uint32_t max_new_tokens = 64;
    uint32_t max_seq_len = 512;

    SeqState state = SeqState::WAITING;
    FinishReason finish_reason = FinishReason::NONE;

    uint32_t num_computed_tokens = 0;   // total tokens (prompt + generated) currently in KV cache
    uint32_t cached_prompt_tokens = 0;  // prompt tokens skipped via prefix cache
    BlockTable block_table;
    Sampler sampler;
    TokenCallback on_token;

    std::chrono::steady_clock::time_point created_at = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point first_token_at{};
    std::chrono::steady_clock::time_point finished_at{};
    bool has_first_token = false;

    explicit Sequence(uint64_t seq_id,
                      std::vector<int32_t> prompt,
                      uint32_t max_new,
                      uint32_t max_seq,
                      SamplerConfig scfg,
                      TokenCallback cb = nullptr)
        : id(seq_id),
          prompt_ids(std::move(prompt)),
          max_new_tokens(max_new),
          max_seq_len(max_seq),
          sampler(scfg),
          on_token(std::move(cb)) {}

    uint32_t total_tokens() const noexcept {
        return static_cast<uint32_t>(prompt_ids.size() + generated_ids.size());
    }

    int32_t token_at(uint32_t pos) const noexcept {
        if (pos < prompt_ids.size()) {
            return prompt_ids[pos];
        }
        return generated_ids[pos - prompt_ids.size()];
    }

    bool is_prefill_done() const noexcept {
        return num_computed_tokens >= prompt_ids.size();
    }
};

struct SchedulerConfig {
    uint32_t max_num_seqs = 8;
    uint32_t max_num_batched_tokens = 64;
};

struct ScheduledItem {
    std::shared_ptr<Sequence> seq;
    uint32_t num_tokens = 0;  // number of tokens to run forward_token_paged for this step
};

struct SchedulerMetrics {
    uint64_t total_requests = 0;
    uint64_t completed_requests = 0;
    uint64_t aborted_requests = 0;
    uint64_t preemptions = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_generated_tokens = 0;
    double total_ttft_ms = 0.0;
    uint64_t ttft_samples = 0;
    double total_tpot_ms = 0.0;
    uint64_t tpot_samples = 0;
};

// Iteration-level continuous batching scheduler with FCFS admission,
// chunked prefill token budget, prefix caching, and preemption via recompute.
class Scheduler {
public:
    Scheduler(BlockManager& bm, SchedulerConfig cfg = {});

    void add_request(std::shared_ptr<Sequence> seq);

    bool has_work() const noexcept { return !waiting_.empty() || !running_.empty(); }
    std::size_t num_waiting() const noexcept { return waiting_.size(); }
    std::size_t num_running() const noexcept { return running_.size(); }

    // Selects sequences and token budgets for the next iteration.
    // Handles KV-pressure preemption (recompute policy) and FCFS admission.
    std::vector<ScheduledItem> schedule();

    // Retires a finished or aborted sequence, freeing all of its KV blocks.
    void finish_sequence(const std::shared_ptr<Sequence>& seq, FinishReason reason);

    // Records first-token latency when a sequence emits its first generated token.
    void record_first_token(const std::shared_ptr<Sequence>& seq);

    SchedulerMetrics metrics() const noexcept { return metrics_; }

private:
    bool needs_new_block(const Sequence& seq) const noexcept;
    void preempt_sequence(std::shared_ptr<Sequence> seq);

    BlockManager& bm_;
    SchedulerConfig cfg_;
    std::deque<std::shared_ptr<Sequence>> waiting_;
    std::vector<std::shared_ptr<Sequence>> running_;
    SchedulerMetrics metrics_;
};

}  // namespace mvlm
