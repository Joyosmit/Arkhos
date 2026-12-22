#pragma once

#include "mvlm/format.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mvlm {

// Self-contained C++17 BPE tokenizer loaded from an MTOK binary blob.
class Tokenizer {
public:
    static Tokenizer from_blob(const uint8_t* data, std::size_t size);
    static Tokenizer from_mvlm(const MvlmFile& file);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode(const std::vector<int32_t>& token_ids) const;
    std::string decode_token(int32_t token_id) const;

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_token_.size()); }
    int32_t bos_id() const noexcept { return header_.bos_id; }
    int32_t eos_id() const noexcept { return header_.eos_id; }
    int32_t pad_id() const noexcept { return header_.pad_id; }
    int32_t eot_id() const noexcept { return header_.eot_id; }
    bool is_stop_token(int32_t id) const noexcept {
        return (header_.eos_id >= 0 && id == header_.eos_id) ||
               (header_.eot_id >= 0 && id == header_.eot_id);
    }

private:
    struct MergeRule {
        uint32_t rank;
        uint32_t merged_id;
    };

    static uint64_t pair_key(uint32_t left, uint32_t right) noexcept {
        return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
    }

    void encode_piece(const std::string& piece, std::vector<int32_t>& out) const;
    void encode_segment(const std::string& segment, std::vector<int32_t>& out) const;
    std::string bytes_to_bpe_utf8(const std::string& raw) const;
    std::string bpe_utf8_to_bytes(const std::string& bpe_str) const;

    TokenizerHeader header_{};
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, MergeRule> merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;  // sorted longest-first

    // GPT-2 ByteLevel bijection tables
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> codepoint_to_byte_;
};

}  // namespace mvlm
