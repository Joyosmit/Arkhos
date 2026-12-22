#include "mvlm/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mvlm {

namespace {

std::string encode_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

bool decode_utf8_next(const std::string& s, std::size_t& pos, uint32_t& cp) {
    if (pos >= s.size()) return false;
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) {
        cp = c0;
        pos += 1;
        return true;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return true;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((c0 & 0x0Fu) << 12) |
             ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return true;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((c0 & 0x07u) << 18) |
             ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return true;
    }
    cp = c0;
    pos += 1;
    return true;
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// Classify a UTF-8 codepoint at s[pos] into Letter, Number, Space, or Other (for GPT-2 pre-tokenizer)
enum class CharClass { Letter, Number, Space, Other };

CharClass classify_char(const std::string& s, std::size_t pos, std::size_t& char_len) {
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) {
        char_len = 1;
        if (is_ascii_letter(c0)) return CharClass::Letter;
        if (is_ascii_digit(c0)) return CharClass::Number;
        if (is_ascii_space(c0)) return CharClass::Space;
        return CharClass::Other;
    }
    std::size_t next = pos;
    uint32_t cp = 0;
    decode_utf8_next(s, next, cp);
    char_len = next - pos;
    // Treat non-ASCII Latin/Cyrillic/Greek/CJK ranges as letters for pre-tokenization
    if ((cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x0370 && cp <= 0x1FFF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF)) {
        return CharClass::Letter;
    }
    if (cp == 0x00A0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003) {
        return CharClass::Space;
    }
    return CharClass::Other;
}

// GPT-2 regex pre-tokenizer:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    std::vector<std::string> pieces;
    const std::size_t n = text.size();
    std::size_t i = 0;

    while (i < n) {
        // 1. English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = text[i + 1];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pieces.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = text[i + 2];
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    pieces.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        // Check optional leading single ASCII space ' ' followed by Letter/Number/Other
        std::size_t start = i;
        std::size_t scan = i;
        bool has_leading_space = false;
        if (text[scan] == ' ' && scan + 1 < n) {
            std::size_t next_len = 0;
            CharClass next_cls = classify_char(text, scan + 1, next_len);
            if (next_cls != CharClass::Space) {
                has_leading_space = true;
                scan += 1;
            }
        }

        std::size_t clen = 0;
        CharClass cls = classify_char(text, scan, clen);

        if (cls == CharClass::Letter || cls == CharClass::Number || cls == CharClass::Other) {
            scan += clen;
            while (scan < n) {
                std::size_t l2 = 0;
                CharClass c2 = classify_char(text, scan, l2);
                if (c2 != cls) break;
                scan += l2;
            }
            pieces.push_back(text.substr(start, scan - start));
            i = scan;
            continue;
        }

        // 5. Whitespace runs: \s+(?!\S)|\s+
        // Consume all consecutive whitespace; if followed by non-space and run length > 1,
        // leave the last single space to attach to the next word (if it's ' ').
        (void)has_leading_space;
        std::size_t ws_end = scan + clen;
        std::size_t last_ws_start = scan;
        while (ws_end < n) {
            std::size_t l2 = 0;
            CharClass c2 = classify_char(text, ws_end, l2);
            if (c2 != CharClass::Space) break;
            last_ws_start = ws_end;
            ws_end += l2;
        }
        if (ws_end < n && last_ws_start > start) {
            pieces.push_back(text.substr(start, last_ws_start - start));
            i = last_ws_start;
        } else {
            pieces.push_back(text.substr(start, ws_end - start));
            i = ws_end;
        }
    }
    return pieces;
}

bool looks_like_special_token(const std::string& tok) {
    if (tok.size() >= 5 && tok.front() == '<' && tok[1] == '|' &&
        tok[tok.size() - 2] == '|' && tok.back() == '>') {
        return true;
    }
    return tok == "<bos>" || tok == "<eos>" || tok == "<s>" || tok == "</s>" || tok == "<pad>";
}

}  // namespace

Tokenizer Tokenizer::from_mvlm(const MvlmFile& file) {
    if (!file.has_tokenizer()) {
        throw std::runtime_error("Tokenizer::from_mvlm: .mvlm file has no embedded tokenizer");
    }
    return from_blob(file.tokenizer_data(), file.tokenizer_size());
}

Tokenizer Tokenizer::from_blob(const uint8_t* data, std::size_t size) {
    if (data == nullptr || size < sizeof(TokenizerHeader)) {
        throw std::runtime_error("Tokenizer::from_blob: blob smaller than TokenizerHeader");
    }

    Tokenizer tok;
    std::memcpy(&tok.header_, data, sizeof(TokenizerHeader));
    if (std::memcmp(tok.header_.magic, kMtokMagic, 4) != 0) {
        throw std::runtime_error("Tokenizer::from_blob: invalid MTOK magic");
    }
    if (tok.header_.version != kMtokVersion) {
        throw std::runtime_error("Tokenizer::from_blob: unsupported MTOK version");
    }

    // Build GPT-2 byte <-> Unicode bijection table
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        tok.byte_to_utf8_[b] = encode_utf8(cp);
        tok.codepoint_to_byte_[cp] = static_cast<uint8_t>(b);
    }

    std::size_t pos = sizeof(TokenizerHeader);
    tok.id_to_token_.resize(tok.header_.vocab_size);
    tok.token_to_id_.reserve(tok.header_.vocab_size);

    for (uint32_t id = 0; id < tok.header_.vocab_size; ++id) {
        if (pos + 2 > size) {
            throw std::runtime_error("Tokenizer::from_blob: truncated vocab length");
        }
        uint16_t len = 0;
        std::memcpy(&len, data + pos, 2);
        pos += 2;
        if (pos + len > size) {
            throw std::runtime_error("Tokenizer::from_blob: truncated vocab string");
        }
        std::string s(reinterpret_cast<const char*>(data + pos), len);
        pos += len;

        if (!s.empty()) {
            tok.token_to_id_[s] = static_cast<int32_t>(id);
            if (looks_like_special_token(s) ||
                static_cast<int32_t>(id) == tok.header_.bos_id ||
                static_cast<int32_t>(id) == tok.header_.eos_id ||
                static_cast<int32_t>(id) == tok.header_.eot_id) {
                tok.special_tokens_.emplace_back(s, static_cast<int32_t>(id));
            }
        }
        tok.id_to_token_[id] = std::move(s);
    }

    // Sort special tokens longest-first for greedy prefix matching
    std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    tok.merges_.reserve(tok.header_.num_merges);
    for (uint32_t rank = 0; rank < tok.header_.num_merges; ++rank) {
        if (pos + 12 > size) {
            throw std::runtime_error("Tokenizer::from_blob: truncated merge table");
        }
        uint32_t left = 0, right = 0, merged = 0;
        std::memcpy(&left, data + pos, 4);
        std::memcpy(&right, data + pos + 4, 4);
        std::memcpy(&merged, data + pos + 8, 4);
        pos += 12;
        tok.merges_.emplace(pair_key(left, right), MergeRule{rank, merged});
    }

    return tok;
}

std::string Tokenizer::bytes_to_bpe_utf8(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out += byte_to_utf8_[c];
    }
    return out;
}

std::string Tokenizer::bpe_utf8_to_bytes(const std::string& bpe_str) const {
    std::string out;
    out.reserve(bpe_str.size());
    std::size_t pos = 0;
    uint32_t cp = 0;
    while (decode_utf8_next(bpe_str, pos, cp)) {
        auto it = codepoint_to_byte_.find(cp);
        if (it != codepoint_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += encode_utf8(cp);
        }
    }
    return out;
}

void Tokenizer::encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    std::vector<int32_t> ids;
    if (header_.tokenizer_type == static_cast<uint32_t>(TokenizerType::BYTE_LEVEL_BPE)) {
        ids.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = token_to_id_.find(byte_to_utf8_[b]);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            }
        }
    } else {
        // SentencePiece / UTF-8 character-level fallback
        std::size_t pos = 0;
        while (pos < piece.size()) {
            std::size_t start = pos;
            uint32_t cp = 0;
            decode_utf8_next(piece, pos, cp);
            std::string ch = piece.substr(start, pos - start);
            auto it = token_to_id_.find(ch);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            }
        }
    }

    if (ids.size() <= 1) {
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }

    // Standard BPE merge loop: repeatedly merge the lowest-rank adjacent pair
    while (ids.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        uint32_t best_merged = 0;
        std::size_t best_pos = std::numeric_limits<std::size_t>::max();

        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = merges_.find(
                pair_key(static_cast<uint32_t>(ids[i]), static_cast<uint32_t>(ids[i + 1])));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_merged = it->second.merged_id;
                best_pos = i;
            }
        }

        if (best_pos == std::numeric_limits<std::size_t>::max()) {
            break;
        }

        // Merge all non-overlapping occurrences of the winning pair left-to-right
        int32_t left_id = ids[best_pos];
        int32_t right_id = ids[best_pos + 1];
        std::vector<int32_t> next_ids;
        next_ids.reserve(ids.size());
        std::size_t i = 0;
        while (i < ids.size()) {
            if (i + 1 < ids.size() && ids[i] == left_id && ids[i + 1] == right_id) {
                next_ids.push_back(static_cast<int32_t>(best_merged));
                i += 2;
            } else {
                next_ids.push_back(ids[i]);
                i += 1;
            }
        }
        ids = std::move(next_ids);
    }

    out.insert(out.end(), ids.begin(), ids.end());
}

void Tokenizer::encode_segment(const std::string& segment, std::vector<int32_t>& out) const {
    if (segment.empty()) return;

    const bool split_digits = (header_.flags & kTokFlagSplitDigits) != 0;
    const bool use_regex = (header_.flags & kTokFlagByteLevelRegex) != 0;

    // Step 1: Optional Digits(individual_digits=true) pre-tokenizer (runs BEFORE ByteLevel in SmolLM2)
    std::vector<std::string> chunks;
    if (split_digits) {
        std::string cur;
        for (char ch : segment) {
            if (is_ascii_digit(static_cast<unsigned char>(ch))) {
                if (!cur.empty()) {
                    chunks.push_back(std::move(cur));
                    cur.clear();
                }
                chunks.emplace_back(1, ch);
            } else {
                cur.push_back(ch);
            }
        }
        if (!cur.empty()) {
            chunks.push_back(std::move(cur));
        }
    } else {
        chunks.push_back(segment);
    }

    // Step 2: Optional GPT-2 ByteLevel regex pre-tokenizer
    for (const auto& chunk : chunks) {
        if (use_regex) {
            auto pieces = gpt2_pretokenize(chunk);
            for (const auto& p : pieces) {
                encode_piece(p, out);
            }
        } else {
            encode_piece(chunk, out);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos && header_.bos_id >= 0) {
        out.push_back(header_.bos_id);
    }
    if (text.empty()) return out;

    // Split around special tokens verbatim
    std::size_t pos = 0;
    std::size_t seg_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<') {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    if (pos > seg_start) {
                        encode_segment(text.substr(seg_start, pos - seg_start), out);
                    }
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    seg_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= id_to_token_.size()) {
        return "";
    }
    const std::string& raw = id_to_token_[static_cast<std::size_t>(token_id)];
    if (looks_like_special_token(raw)) {
        return raw;
    }
    if (header_.tokenizer_type == static_cast<uint32_t>(TokenizerType::BYTE_LEVEL_BPE)) {
        return bpe_utf8_to_bytes(raw);
    }
    return raw;
}

std::string Tokenizer::decode(const std::vector<int32_t>& token_ids) const {
    std::string out;
    for (int32_t id : token_ids) {
        out += decode_token(id);
    }
    return out;
}

}  // namespace mvlm
