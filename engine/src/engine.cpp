#include "mvlm/engine.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace mvlm {

void RequestStream::push(TokenEvent ev) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (closed_) return;
        queue_.push_back(ev);
        if (ev.finished) {
            closed_ = true;
        }
    }
    cv_.notify_one();
}

bool RequestStream::pop(TokenEvent& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return !queue_.empty() || closed_; });
    if (queue_.empty()) {
        return false;
    }
    out = std::move(queue_.front());
    queue_.pop_front();
    return true;
}

InferenceEngine::InferenceEngine(LlamaModel model, Tokenizer tokenizer, EngineConfig cfg)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      bm_(model_.create_block_manager(cfg.kv_cache_mb, cfg.kv_block_size, cfg.enable_prefix_caching)),
      scheduler_(bm_, cfg.scheduler) {}

InferenceEngine::~InferenceEngine() {
    stop();
}

void InferenceEngine::start() {
    std::lock_guard<std::mutex> lk(mu_);
    if (running_) return;
    running_ = true;
    worker_ = std::thread(&InferenceEngine::worker_loop, this);
}

void InferenceEngine::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) return;
        running_ = false;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::shared_ptr<RequestStream> InferenceEngine::submit(const std::string& prompt,
                                                       uint32_t max_new_tokens,
                                                       SamplerConfig sampler_cfg,
                                                       bool add_bos) {
    auto prompt_ids = tokenizer_.encode(prompt, add_bos);
    if (prompt_ids.empty()) {
        if (tokenizer_.bos_id() >= 0) {
            prompt_ids.push_back(tokenizer_.bos_id());
        } else {
            throw std::invalid_argument("Prompt encoded to 0 tokens");
        }
    }
    if (prompt_ids.size() >= model_.max_seq_len()) {
        prompt_ids.resize(model_.max_seq_len() - 1);
    }

    auto stream = std::make_shared<RequestStream>();
    {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t req_id = next_request_id_++;
        stream->set_metadata(req_id, prompt_ids.size());

        auto cb = [stream](int32_t tid, const std::string& piece,
                           bool finished, FinishReason reason) {
            stream->push(TokenEvent{tid, piece, finished, reason});
        };

        auto seq = std::make_shared<Sequence>(
            req_id, std::move(prompt_ids), max_new_tokens, model_.max_seq_len(), sampler_cfg, std::move(cb));
        scheduler_.add_request(std::move(seq));
    }
    cv_.notify_one();
    return stream;
}

EngineMetrics InferenceEngine::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    EngineMetrics m;
    auto sm = scheduler_.metrics();
    m.active_requests = scheduler_.num_running();
    m.waiting_requests = scheduler_.num_waiting();
    m.total_requests = sm.total_requests;
    m.completed_requests = sm.completed_requests;
    m.aborted_requests = sm.aborted_requests;
    m.preemptions = sm.preemptions;
    m.total_prompt_tokens = sm.total_prompt_tokens;
    m.total_generated_tokens = sm.total_generated_tokens;
    if (sm.ttft_samples > 0) {
        m.avg_ttft_ms = sm.total_ttft_ms / static_cast<double>(sm.ttft_samples);
    }
    if (sm.tpot_samples > 0) {
        m.avg_tpot_ms = sm.total_tpot_ms / static_cast<double>(sm.tpot_samples);
    }
    m.kv = bm_.stats();
    if (m.kv.total_blocks > 0) {
        m.kv_utilization_pct =
            100.0 * static_cast<double>(m.kv.active_blocks) / static_cast<double>(m.kv.total_blocks);
    }
    return m;
}

void InferenceEngine::worker_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return !running_ || scheduler_.has_work(); });
            if (!running_ && !scheduler_.has_work()) {
                return;
            }
            if (!running_) {
                return;
            }
        }
        step_once();
    }
}

void InferenceEngine::step_once() {
    std::vector<ScheduledItem> batch;
    {
        std::lock_guard<std::mutex> lk(mu_);
        batch = scheduler_.schedule();
    }

    const uint32_t bs = bm_.block_size();

    for (auto& item : batch) {
        auto& seq = item.seq;
        const std::vector<float>* last_logits = nullptr;
        bool oom = false;

        for (uint32_t k = 0; k < item.num_tokens; ++k) {
            const uint32_t pos = seq->num_computed_tokens;
            const int32_t tok_id = seq->token_at(pos);
            try {
                std::lock_guard<std::mutex> lk(mu_);
                last_logits = &model_.forward_token_paged(tok_id, pos, bm_, seq->block_table);
                seq->num_computed_tokens = pos + 1;

                // Seal full block into prefix cache
                if (bm_.prefix_caching_enabled() && (seq->num_computed_tokens % bs == 0)) {
                    const uint32_t lb = (seq->num_computed_tokens / bs) - 1;
                    const uint64_t parent_h = (lb == 0) ? 0ULL : seq->block_table.block_hashes[lb - 1];
                    std::vector<int32_t> blk_tokens(bs);
                    const uint32_t base_pos = lb * bs;
                    for (uint32_t i = 0; i < bs; ++i) {
                        blk_tokens[i] = seq->token_at(base_pos + i);
                    }
                    const uint64_t h = BlockManager::compute_block_hash(parent_h, blk_tokens.data(), bs);
                    bm_.seal_block(seq->block_table, lb, h);
                }
            } catch (const std::exception&) {
                oom = true;
                break;
            }
        }

        if (oom) {
            std::lock_guard<std::mutex> lk(mu_);
            scheduler_.finish_sequence(seq, FinishReason::OOM_ABORT);
            continue;
        }

        // Only sample if we have caught up with all currently queued tokens (prefill done or decode step)
        if (last_logits != nullptr && seq->num_computed_tokens == seq->total_tokens()) {
            if (seq->max_new_tokens == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                scheduler_.finish_sequence(seq, FinishReason::LENGTH);
                continue;
            }

            const int32_t next_id = seq->sampler.sample(last_logits->data(), last_logits->size());

            if (tokenizer_.is_stop_token(next_id)) {
                std::lock_guard<std::mutex> lk(mu_);
                scheduler_.finish_sequence(seq, FinishReason::STOP);
                continue;
            }

            seq->generated_ids.push_back(next_id);
            const std::string piece = tokenizer_.decode_token(next_id);

            {
                std::lock_guard<std::mutex> lk(mu_);
                scheduler_.record_first_token(seq);
            }

            const bool hit_len = (seq->generated_ids.size() >= seq->max_new_tokens) ||
                                 (seq->total_tokens() >= seq->max_seq_len);
            if (hit_len) {
                if (seq->on_token) {
                    seq->on_token(next_id, piece, false, FinishReason::NONE);
                }
                std::lock_guard<std::mutex> lk(mu_);
                scheduler_.finish_sequence(seq, FinishReason::LENGTH);
            } else {
                if (seq->on_token) {
                    seq->on_token(next_id, piece, false, FinishReason::NONE);
                }
            }
        }
    }
}

}  // namespace mvlm
