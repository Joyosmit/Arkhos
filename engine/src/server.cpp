#include "mvlm/server.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <ctime>
#include <stdexcept>
#include <string>

namespace mvlm {

using json = nlohmann::json;

namespace {

int64_t unix_timestamp_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void parse_common_sampling(const json& j, ParsedCompletionRequest& req) {
    if (j.contains("model") && j["model"].is_string()) {
        req.model = j["model"].get<std::string>();
    }
    if (j.contains("max_tokens")) {
        if (!j["max_tokens"].is_number_integer()) {
            throw std::invalid_argument("'max_tokens' must be an integer");
        }
        int64_t mt = j["max_tokens"].get<int64_t>();
        if (mt < 0 || mt > 8192) {
            throw std::invalid_argument("'max_tokens' must be in [0, 8192]");
        }
        req.max_tokens = static_cast<uint32_t>(mt);
    }
    if (j.contains("temperature")) {
        if (!j["temperature"].is_number()) {
            throw std::invalid_argument("'temperature' must be a number");
        }
        float t = j["temperature"].get<float>();
        if (t < 0.0f) {
            throw std::invalid_argument("'temperature' must be >= 0");
        }
        req.sampler.temperature = t;
    }
    if (j.contains("top_k")) {
        if (!j["top_k"].is_number_integer()) {
            throw std::invalid_argument("'top_k' must be an integer");
        }
        req.sampler.top_k = j["top_k"].get<int32_t>();
    }
    if (j.contains("top_p")) {
        if (!j["top_p"].is_number()) {
            throw std::invalid_argument("'top_p' must be a number");
        }
        float p = j["top_p"].get<float>();
        if (p <= 0.0f || p > 1.0f) {
            throw std::invalid_argument("'top_p' must be in (0, 1]");
        }
        req.sampler.top_p = p;
    }
    if (j.contains("seed")) {
        if (!j["seed"].is_number_integer()) {
            throw std::invalid_argument("'seed' must be an integer");
        }
        req.sampler.seed = static_cast<uint64_t>(j["seed"].get<int64_t>());
    }
    if (j.contains("stream")) {
        if (!j["stream"].is_boolean()) {
            throw std::invalid_argument("'stream' must be a boolean");
        }
        req.stream = j["stream"].get<bool>();
    }
}

}  // namespace

ParsedCompletionRequest parse_completion_request(const std::string& json_body) {
    json j;
    try {
        j = json::parse(json_body);
    } catch (const std::exception& ex) {
        throw std::invalid_argument(std::string("Invalid JSON: ") + ex.what());
    }
    if (!j.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }
    if (!j.contains("prompt") || !j["prompt"].is_string()) {
        throw std::invalid_argument("Missing or non-string 'prompt' field");
    }

    ParsedCompletionRequest req;
    req.prompt = j["prompt"].get<std::string>();
    if (req.prompt.empty()) {
        throw std::invalid_argument("'prompt' must not be empty");
    }
    parse_common_sampling(j, req);
    return req;
}

ParsedCompletionRequest parse_chat_completion_request(const std::string& json_body) {
    json j;
    try {
        j = json::parse(json_body);
    } catch (const std::exception& ex) {
        throw std::invalid_argument(std::string("Invalid JSON: ") + ex.what());
    }
    if (!j.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }
    if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty()) {
        throw std::invalid_argument("Missing or empty 'messages' array");
    }

    // Format using ChatML (<|im_start|>role\ncontent<|im_end|>\n)
    std::string prompt;
    for (const auto& msg : j["messages"]) {
        if (!msg.is_object() || !msg.contains("role") || !msg.contains("content") ||
            !msg["role"].is_string() || !msg["content"].is_string()) {
            throw std::invalid_argument("Each message must have string 'role' and 'content'");
        }
        prompt += "<|im_start|>" + msg["role"].get<std::string>() + "\n" +
                  msg["content"].get<std::string>() + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";

    ParsedCompletionRequest req;
    req.prompt = std::move(prompt);
    parse_common_sampling(j, req);
    return req;
}

std::string format_completion_response(uint64_t req_id,
                                       const std::string& model_name,
                                       const std::string& text,
                                       FinishReason reason,
                                       std::size_t prompt_tokens,
                                       std::size_t completion_tokens) {
    json j = {
        {"id", "cmpl-" + std::to_string(req_id)},
        {"object", "text_completion"},
        {"created", unix_timestamp_now()},
        {"model", model_name},
        {"choices",
         json::array({{
             {"index", 0},
             {"text", text},
             {"finish_reason", finish_reason_str(reason)},
         }})},
        {"usage",
         {
             {"prompt_tokens", prompt_tokens},
             {"completion_tokens", completion_tokens},
             {"total_tokens", prompt_tokens + completion_tokens},
         }},
    };
    return j.dump();
}

std::string format_chat_completion_response(uint64_t req_id,
                                            const std::string& model_name,
                                            const std::string& text,
                                            FinishReason reason,
                                            std::size_t prompt_tokens,
                                            std::size_t completion_tokens) {
    json j = {
        {"id", "chatcmpl-" + std::to_string(req_id)},
        {"object", "chat.completion"},
        {"created", unix_timestamp_now()},
        {"model", model_name},
        {"choices",
         json::array({{
             {"index", 0},
             {"message", {{"role", "assistant"}, {"content", text}}},
             {"finish_reason", finish_reason_str(reason)},
         }})},
        {"usage",
         {
             {"prompt_tokens", prompt_tokens},
             {"completion_tokens", completion_tokens},
             {"total_tokens", prompt_tokens + completion_tokens},
         }},
    };
    return j.dump();
}

std::string format_sse_completion_chunk(uint64_t req_id,
                                        const std::string& model_name,
                                        const std::string& delta_text,
                                        bool finished,
                                        FinishReason reason) {
    json choice = {
        {"index", 0},
        {"text", delta_text},
        {"finish_reason", finished ? json(finish_reason_str(reason)) : json(nullptr)},
    };
    json j = {
        {"id", "cmpl-" + std::to_string(req_id)},
        {"object", "text_completion"},
        {"created", unix_timestamp_now()},
        {"model", model_name},
        {"choices", json::array({choice})},
    };
    return "data: " + j.dump() + "\n\n";
}

std::string format_sse_chat_chunk(uint64_t req_id,
                                  const std::string& model_name,
                                  const std::string& delta_text,
                                  bool finished,
                                  FinishReason reason) {
    json delta = finished ? json::object() : json({{"content", delta_text}});
    json choice = {
        {"index", 0},
        {"delta", delta},
        {"finish_reason", finished ? json(finish_reason_str(reason)) : json(nullptr)},
    };
    json j = {
        {"id", "chatcmpl-" + std::to_string(req_id)},
        {"object", "chat.completion.chunk"},
        {"created", unix_timestamp_now()},
        {"model", model_name},
        {"choices", json::array({choice})},
    };
    return "data: " + j.dump() + "\n\n";
}

std::string format_metrics_json(const EngineMetrics& m, const std::string& model_name) {
    double hit_rate = 0.0;
    const uint64_t total_lookups = m.kv.prefix_cache_hits + m.kv.prefix_cache_misses;
    if (total_lookups > 0) {
        hit_rate = static_cast<double>(m.kv.prefix_cache_hits) / static_cast<double>(total_lookups);
    }
    json j = {
        {"model", model_name},
        {"active_requests", m.active_requests},
        {"waiting_requests", m.waiting_requests},
        {"total_requests", m.total_requests},
        {"completed_requests", m.completed_requests},
        {"aborted_requests", m.aborted_requests},
        {"preemptions", m.preemptions},
        {"total_prompt_tokens", m.total_prompt_tokens},
        {"total_generated_tokens", m.total_generated_tokens},
        {"avg_ttft_ms", m.avg_ttft_ms},
        {"avg_tpot_ms", m.avg_tpot_ms},
        {"kv_blocks_total", m.kv.total_blocks},
        {"kv_blocks_active", m.kv.active_blocks},
        {"kv_blocks_free", m.kv.free_blocks},
        {"kv_blocks_cached", m.kv.cached_blocks},
        {"kv_utilization_pct", m.kv_utilization_pct},
        {"prefix_cache_hits", m.kv.prefix_cache_hits},
        {"prefix_cache_misses", m.kv.prefix_cache_misses},
        {"prefix_cache_hit_rate", hit_rate},
    };
    return j.dump();
}

struct HttpServer::Impl {
    InferenceEngine& engine;
    std::string model_name;
    httplib::Server svr;

    Impl(InferenceEngine& eng, std::string mname) : engine(eng), model_name(std::move(mname)) {
        svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            json j = {{"status", "ok"}, {"model", model_name}};
            res.set_content(j.dump(), "application/json");
        });

        svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            auto m = engine.metrics();
            res.set_content(format_metrics_json(m, model_name), "application/json");
        });

        svr.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
            handle_generation(req, res, /*is_chat=*/false);
        });

        svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
            handle_generation(req, res, /*is_chat=*/true);
        });
    }

    void handle_generation(const httplib::Request& req, httplib::Response& res, bool is_chat) {
        ParsedCompletionRequest parsed;
        try {
            parsed = is_chat ? parse_chat_completion_request(req.body)
                             : parse_completion_request(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            json err = {{"error", {{"message", ex.what()}, {"type", "invalid_request_error"}}}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        std::shared_ptr<RequestStream> stream;
        try {
            stream = engine.submit(parsed.prompt, parsed.max_tokens, parsed.sampler, false);
        } catch (const std::exception& ex) {
            res.status = 400;
            json err = {{"error", {{"message", ex.what()}, {"type", "invalid_request_error"}}}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        const uint64_t req_id = stream->request_id();
        const std::size_t prompt_toks = stream->prompt_tokens();
        const std::string mname = model_name;

        if (!parsed.stream) {
            std::string full_text;
            std::size_t gen_toks = 0;
            FinishReason reason = FinishReason::STOP;
            TokenEvent ev;
            while (stream->pop(ev)) {
                if (ev.finished) {
                    reason = ev.finish_reason;
                    break;
                }
                full_text += ev.text;
                ++gen_toks;
            }
            std::string body = is_chat
                                   ? format_chat_completion_response(req_id, mname, full_text, reason, prompt_toks, gen_toks)
                                   : format_completion_response(req_id, mname, full_text, reason, prompt_toks, gen_toks);
            res.set_content(body, "application/json");
            return;
        }

        // SSE streaming response
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [stream, req_id, mname, is_chat](std::size_t, httplib::DataSink& sink) {
                TokenEvent ev;
                while (stream->pop(ev)) {
                    std::string chunk = is_chat
                                            ? format_sse_chat_chunk(req_id, mname, ev.text, ev.finished, ev.finish_reason)
                                            : format_sse_completion_chunk(req_id, mname, ev.text, ev.finished, ev.finish_reason);
                    if (!sink.write(chunk.data(), chunk.size())) {
                        return false;
                    }
                    if (ev.finished) {
                        const std::string done = "data: [DONE]\n\n";
                        sink.write(done.data(), done.size());
                        sink.done();
                        return false;
                    }
                }
                sink.done();
                return false;
            });
    }
};

HttpServer::HttpServer(InferenceEngine& engine, std::string model_name)
    : impl_(std::make_unique<Impl>(engine, std::move(model_name))) {}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::listen(const std::string& host, int port) {
    return impl_->svr.listen(host, port);
}

void HttpServer::stop() {
    if (impl_) {
        impl_->svr.stop();
    }
}

}  // namespace mvlm
