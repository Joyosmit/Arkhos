#pragma once

#include "mvlm/engine.hpp"
#include "mvlm/sampler.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace mvlm {

struct ParsedCompletionRequest {
    std::string model = "arkhos";
    std::string prompt;
    uint32_t max_tokens = 64;
    SamplerConfig sampler;
    bool stream = false;
};

// Pure parsing & OpenAI-compatible formatting helpers (directly unit-tested).
ParsedCompletionRequest parse_completion_request(const std::string& json_body);
ParsedCompletionRequest parse_chat_completion_request(const std::string& json_body);

std::string format_completion_response(uint64_t req_id,
                                       const std::string& model_name,
                                       const std::string& text,
                                       FinishReason reason,
                                       std::size_t prompt_tokens,
                                       std::size_t completion_tokens);

std::string format_chat_completion_response(uint64_t req_id,
                                            const std::string& model_name,
                                            const std::string& text,
                                            FinishReason reason,
                                            std::size_t prompt_tokens,
                                            std::size_t completion_tokens);

std::string format_sse_completion_chunk(uint64_t req_id,
                                        const std::string& model_name,
                                        const std::string& delta_text,
                                        bool finished,
                                        FinishReason reason);

std::string format_sse_chat_chunk(uint64_t req_id,
                                  const std::string& model_name,
                                  const std::string& delta_text,
                                  bool finished,
                                  FinishReason reason);

std::string format_metrics_json(const EngineMetrics& m, const std::string& model_name);

class HttpServer {
public:
    HttpServer(InferenceEngine& engine, std::string model_name);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Blocks until stop() is called or server fails to bind. Returns false on bind failure.
    bool listen(const std::string& host, int port);
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mvlm
