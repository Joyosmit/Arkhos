#include "mvlm/server.hpp"
#include "test_macros.hpp"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

using json = nlohmann::json;

namespace {

void test_parse_valid_completion() {
    auto req = mvlm::parse_completion_request(
        R"({"model":"smol","prompt":"Hello","max_tokens":32,"temperature":0.7,"top_k":40,"top_p":0.9,"seed":7,"stream":true})");
    CHECK(req.model == "smol");
    CHECK(req.prompt == "Hello");
    CHECK(req.max_tokens == 32);
    CHECK(req.sampler.temperature > 0.69f && req.sampler.temperature < 0.71f);
    CHECK(req.sampler.top_k == 40);
    CHECK(req.sampler.top_p > 0.89f && req.sampler.top_p < 0.91f);
    CHECK(req.sampler.seed == 7);
    CHECK(req.stream == true);
}

void test_parse_valid_chat() {
    auto req = mvlm::parse_chat_completion_request(
        R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"max_tokens":16})");
    CHECK(req.prompt == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    CHECK(req.max_tokens == 16);
    CHECK(req.stream == false);
}

void test_parse_invalid_requests() {
    auto expect_throw = [](const std::string& body, bool is_chat) {
        bool threw = false;
        try {
            if (is_chat) {
                (void)mvlm::parse_chat_completion_request(body);
            } else {
                (void)mvlm::parse_completion_request(body);
            }
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };

    expect_throw("{not json", false);
    expect_throw("[]", false);
    expect_throw(R"({})", false);
    expect_throw(R"({"prompt":""})", false);
    expect_throw(R"({"prompt":"hi","temperature":-1.0})", false);
    expect_throw(R"({"prompt":"hi","top_p":1.5})", false);
    expect_throw(R"({"messages":[]})", true);
    expect_throw(R"({"messages":[{"role":"user"}]})", true);
}

void test_response_and_sse_formatting() {
    auto cmpl = json::parse(mvlm::format_completion_response(1, "smol", "Paris", mvlm::FinishReason::STOP, 10, 1));
    CHECK(cmpl["id"] == "cmpl-1");
    CHECK(cmpl["object"] == "text_completion");
    CHECK(cmpl["choices"][0]["text"] == "Paris");
    CHECK(cmpl["choices"][0]["finish_reason"] == "stop");
    CHECK(cmpl["usage"]["total_tokens"] == 11);

    auto chat = json::parse(mvlm::format_chat_completion_response(2, "smol", "Hello!", mvlm::FinishReason::LENGTH, 5, 2));
    CHECK(chat["id"] == "chatcmpl-2");
    CHECK(chat["object"] == "chat.completion");
    CHECK(chat["choices"][0]["message"]["role"] == "assistant");
    CHECK(chat["choices"][0]["message"]["content"] == "Hello!");
    CHECK(chat["choices"][0]["finish_reason"] == "length");

    std::string sse = mvlm::format_sse_chat_chunk(2, "smol", "Hi", false, mvlm::FinishReason::NONE);
    CHECK(sse.rfind("data: ", 0) == 0);
    CHECK(sse.substr(sse.size() - 2) == "\n\n");
    auto chunk_json = json::parse(sse.substr(6, sse.size() - 8));
    CHECK(chunk_json["object"] == "chat.completion.chunk");
    CHECK(chunk_json["choices"][0]["delta"]["content"] == "Hi");
    CHECK(chunk_json["choices"][0]["finish_reason"].is_null());
}

}  // namespace

int main() {
    test_parse_valid_completion();
    test_parse_valid_chat();
    test_parse_invalid_requests();
    test_response_and_sse_formatting();
    std::cout << "test_server_parsing: ALL PASSED\n";
    return 0;
}
