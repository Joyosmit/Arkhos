#pragma once

#include "mvlm/block_manager.hpp"
#include "mvlm/model.hpp"
#include "mvlm/sampler.hpp"
#include "mvlm/scheduler.hpp"
#include "mvlm/tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace mvlm {

struct TokenEvent {
    int32_t token_id = -1;
    std::string text;
    bool finished = false;
    FinishReason finish_reason = FinishReason::NONE;
};

// Thread-safe streaming channel between the engine worker thread and an HTTP/CLI consumer.
class RequestStream {
public:
    void push(TokenEvent ev);
    bool pop(TokenEvent& out);  // blocks until event arrives; returns false after stream ends

    uint64_t request_id() const noexcept { return request_id_; }
    std::size_t prompt_tokens() const noexcept { return prompt_tokens_; }

    void set_metadata(uint64_t req_id, std::size_t prompt_toks) noexcept {
        request_id_ = req_id;
        prompt_tokens_ = prompt_toks;
    }

private:
    uint64_t request_id_ = 0;
    std::size_t prompt_tokens_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TokenEvent> queue_;
    bool closed_ = false;
};

struct EngineConfig {
    double kv_cache_mb = 64.0;
    uint32_t kv_block_size = 16;
    bool enable_prefix_caching = true;
    SchedulerConfig scheduler;
};

struct EngineMetrics {
    std::size_t active_requests = 0;
    std::size_t waiting_requests = 0;
    uint64_t total_requests = 0;
    uint64_t completed_requests = 0;
    uint64_t aborted_requests = 0;
    uint64_t preemptions = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_generated_tokens = 0;
    double avg_ttft_ms = 0.0;
    double avg_tpot_ms = 0.0;
    double kv_utilization_pct = 0.0;
    BlockManagerStats kv;
};

// Background continuous-batching inference engine coordinating LlamaModel,
// BlockManager, Tokenizer, and Scheduler.
class InferenceEngine {
public:
    InferenceEngine(LlamaModel model, Tokenizer tokenizer, EngineConfig cfg = {});
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    void start();
    void stop();

    // Thread-safe request submission returning a streaming channel.
    std::shared_ptr<RequestStream> submit(const std::string& prompt,
                                          uint32_t max_new_tokens,
                                          SamplerConfig sampler_cfg,
                                          bool add_bos = false);

    EngineMetrics metrics() const;
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    const LlamaModel& model() const noexcept { return model_; }

private:
    void worker_loop();
    void step_once();

    LlamaModel model_;
    Tokenizer tokenizer_;
    BlockManager bm_;
    Scheduler scheduler_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
    bool running_ = false;
    uint64_t next_request_id_ = 1;
};

}  // namespace mvlm
