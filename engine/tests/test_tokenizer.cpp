#include "mvlm/format.hpp"
#include "mvlm/tokenizer.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

std::vector<uint8_t> build_test_mtok_blob() {
    // ByteLevel vocab: special tokens + printable ASCII + GPT-2 space glyph Ġ (0xC4 0xA0) + newline Ċ (0xC4 0x8A) + merges
    const std::string g_space = "\xC4\xA0";
    const std::string g_nl = "\xC4\x8A";

    std::vector<std::string> vocab = {
        "<|im_start|>",  // 0
        "<|im_end|>",    // 1
        "h",             // 2
        "e",             // 3
        "l",             // 4
        "o",             // 5
        "!",             // 6
        g_space,         // 7 (' ')
        g_nl,            // 8 ('\n')
        "he",            // 9  (2 + 3)
        "ll",            // 10 (4 + 4)
        "hel",           // 11 (9 + 4)
        "hello",         // 12 (9 + 10 -> wait: let's merge he+ll=hell (13), hell+o=hello (12))
        "hell",          // 13
        g_space + "h",   // 14
        "1",             // 15
        "2",             // 16
    };

    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> merges = {
        {2, 3, 9},     // h + e -> he (rank 0)
        {4, 4, 10},    // l + l -> ll (rank 1)
        {9, 10, 13},   // he + ll -> hell (rank 2)
        {13, 5, 12},   // hell + o -> hello (rank 3)
        {7, 2, 14},    // Ġ + h -> Ġh (rank 4)
    };

    mvlm::TokenizerHeader th{};
    std::memcpy(th.magic, mvlm::kMtokMagic, 4);
    th.version = mvlm::kMtokVersion;
    th.tokenizer_type = static_cast<uint32_t>(mvlm::TokenizerType::BYTE_LEVEL_BPE);
    th.vocab_size = static_cast<uint32_t>(vocab.size());
    th.num_merges = static_cast<uint32_t>(merges.size());
    th.bos_id = 0;
    th.eos_id = 1;
    th.pad_id = 1;
    th.eot_id = 1;
    th.flags = mvlm::kTokFlagSplitDigits | mvlm::kTokFlagByteLevelRegex;

    std::vector<uint8_t> blob(sizeof(th));
    std::memcpy(blob.data(), &th, sizeof(th));

    auto append = [&](const void* ptr, std::size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        blob.insert(blob.end(), p, p + n);
    };

    for (const auto& s : vocab) {
        uint16_t len = static_cast<uint16_t>(s.size());
        append(&len, 2);
        append(s.data(), len);
    }
    for (const auto& m : merges) {
        uint32_t a = std::get<0>(m), b = std::get<1>(m), c = std::get<2>(m);
        append(&a, 4);
        append(&b, 4);
        append(&c, 4);
    }
    return blob;
}

}  // namespace

int main() {
    auto blob = build_test_mtok_blob();
    auto tok = mvlm::Tokenizer::from_blob(blob.data(), blob.size());

    assert(tok.vocab_size() == 17);
    assert(tok.bos_id() == 0);
    assert(tok.eos_id() == 1);
    assert(tok.is_stop_token(1));
    assert(!tok.is_stop_token(2));

    // Basic BPE merge: "hello!" -> [12 ("hello"), 6 ("!")]
    {
        auto ids = tok.encode("hello!");
        assert(ids.size() == 2);
        assert(ids[0] == 12 && ids[1] == 6);
        assert(tok.decode(ids) == "hello!");
    }

    // Special tokens + newline + digits + spaces round-trip
    {
        std::string text = "<|im_start|>hello 12\n!<|im_end|>";
        auto ids = tok.encode(text);
        assert(ids.front() == 0);
        assert(ids.back() == 1);
        assert(tok.decode(ids) == text);
    }

    // add_bos flag
    {
        auto ids = tok.encode("hello", true);
        assert(ids.size() == 2);
        assert(ids[0] == 0 && ids[1] == 12);
    }

    std::cout << "test_tokenizer: ALL PASSED\n";
    return 0;
}
