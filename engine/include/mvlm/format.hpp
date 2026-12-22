#pragma once

#include "mvlm/mmap_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mvlm {

constexpr char kMvlmMagic[4] = {'M', 'V', 'L', 'M'};
constexpr uint32_t kMvlmVersion = 1;
constexpr std::size_t kMvlmAlignment = 64;

constexpr char kMtokMagic[4] = {'M', 'T', 'O', 'K'};
constexpr uint32_t kMtokVersion = 1;

constexpr uint32_t kDefaultBlockSize = 32;

enum class DType : uint32_t {
    FP32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
};

constexpr uint32_t kFlagTieWordEmbeddings = 1u << 0;
constexpr uint32_t kFlagHasQkvBias = 1u << 1;

enum class TokenizerType : uint32_t {
    BYTE_LEVEL_BPE = 0,
    SENTENCEPIECE_BPE = 1,
};

constexpr uint32_t kTokFlagSplitDigits = 1u << 0;
constexpr uint32_t kTokFlagByteLevelRegex = 1u << 1;

struct MvlmHeader {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t intermediate_size;
    uint32_t max_seq_len;
    float rope_theta;
    float rms_norm_eps;
    uint32_t quant_type;
    uint32_t block_size;
    uint32_t flags;
    uint32_t num_tensors;
    uint32_t reserved0;
    uint64_t tensor_table_offset;
    uint64_t tokenizer_offset;
    uint64_t tokenizer_size;
    uint64_t total_file_size;
    uint8_t reserved[160];
};
static_assert(sizeof(MvlmHeader) == 256, "MvlmHeader must be exactly 256 bytes");

struct TensorEntry {
    char name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
    uint64_t num_elements;
};
static_assert(sizeof(TensorEntry) == 128, "TensorEntry must be exactly 128 bytes");

struct TokenizerHeader {
    char magic[4];
    uint32_t version;
    uint32_t tokenizer_type;
    uint32_t vocab_size;
    uint32_t num_merges;
    int32_t bos_id;
    int32_t eos_id;
    int32_t pad_id;
    int32_t eot_id;
    uint32_t flags;
};
static_assert(sizeof(TokenizerHeader) == 40, "TokenizerHeader must be exactly 40 bytes");

struct BlockQ8_0 {
    float scale;
    int8_t quants[kDefaultBlockSize];
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be exactly 36 bytes");

struct BlockQ4_0 {
    float scale;
    uint8_t quants[kDefaultBlockSize / 2];  // low nibble = [0..15], high nibble = [16..31], bias +8
};
static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 must be exactly 20 bytes");

const char* dtype_name(uint32_t dtype) noexcept;

// Dequantizes a contiguous array of Q8_0 or Q4_0 blocks into float32 (exact logical num_elements).
void dequantize_q8_0(const BlockQ8_0* blocks, float* out, std::size_t num_elements) noexcept;
void dequantize_q4_0(const BlockQ4_0* blocks, float* out, std::size_t num_elements) noexcept;

struct TensorView {
    std::string name;
    DType dtype = DType::FP32;
    uint32_t ndim = 0;
    uint64_t shape[4] = {0, 0, 0, 0};
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t num_elements = 0;
    const uint8_t* data = nullptr;
};

// Validated, zero-copy view over an mmap'd .mvlm model file.
class MvlmFile {
public:
    static MvlmFile open(const std::string& path);

    const MvlmHeader& header() const noexcept { return header_; }
    const std::vector<TensorView>& tensors() const noexcept { return tensors_; }
    const TensorView* find_tensor(const std::string& name) const noexcept;

    bool has_tokenizer() const noexcept { return header_.tokenizer_size > 0; }
    const uint8_t* tokenizer_data() const noexcept;
    std::size_t tokenizer_size() const noexcept { return static_cast<std::size_t>(header_.tokenizer_size); }
    const TokenizerHeader* tokenizer_header() const noexcept;

private:
    MmapFile mmap_;
    MvlmHeader header_{};
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

}  // namespace mvlm
