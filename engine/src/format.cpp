#include "mvlm/format.hpp"

#include <cstring>
#include <stdexcept>

namespace mvlm {

const char* dtype_name(uint32_t dtype) noexcept {
    switch (static_cast<DType>(dtype)) {
        case DType::FP32:
            return "FP32";
        case DType::Q8_0:
            return "Q8_0";
        case DType::Q4_0:
            return "Q4_0";
        default:
            return "UNKNOWN";
    }
}

void dequantize_q8_0(const BlockQ8_0* blocks, float* out, std::size_t num_elements) noexcept {
    std::size_t idx = 0;
    std::size_t block_idx = 0;
    while (idx < num_elements) {
        const BlockQ8_0& blk = blocks[block_idx++];
        const float scale = blk.scale;
        const std::size_t remaining = num_elements - idx;
        const std::size_t count = remaining < kDefaultBlockSize ? remaining : kDefaultBlockSize;
        for (std::size_t j = 0; j < count; ++j) {
            out[idx + j] = static_cast<float>(blk.quants[j]) * scale;
        }
        idx += count;
    }
}

void dequantize_q4_0(const BlockQ4_0* blocks, float* out, std::size_t num_elements) noexcept {
    constexpr std::size_t kHalf = kDefaultBlockSize / 2;
    std::size_t idx = 0;
    std::size_t block_idx = 0;
    while (idx < num_elements) {
        const BlockQ4_0& blk = blocks[block_idx++];
        const float scale = blk.scale;
        const std::size_t remaining = num_elements - idx;
        const std::size_t count = remaining < kDefaultBlockSize ? remaining : kDefaultBlockSize;
        for (std::size_t j = 0; j < count; ++j) {
            int q = 0;
            if (j < kHalf) {
                q = static_cast<int>(blk.quants[j] & 0x0Fu) - 8;
            } else {
                q = static_cast<int>((blk.quants[j - kHalf] >> 4) & 0x0Fu) - 8;
            }
            out[idx + j] = static_cast<float>(q) * scale;
        }
        idx += count;
    }
}

MvlmFile MvlmFile::open(const std::string& path) {
    MvlmFile file;
    file.mmap_ = MmapFile::open(path);

    if (file.mmap_.size() < sizeof(MvlmHeader)) {
        throw std::runtime_error("MvlmFile::open: file smaller than 256-byte header");
    }

    std::memcpy(&file.header_, file.mmap_.data(), sizeof(MvlmHeader));

    if (std::memcmp(file.header_.magic, kMvlmMagic, 4) != 0) {
        throw std::runtime_error("MvlmFile::open: invalid MVLM magic");
    }
    if (file.header_.version != kMvlmVersion) {
        throw std::runtime_error("MvlmFile::open: unsupported MVLM version: " +
                                 std::to_string(file.header_.version));
    }
    if (file.header_.total_file_size != file.mmap_.size()) {
        throw std::runtime_error("MvlmFile::open: file size mismatch (header=" +
                                 std::to_string(file.header_.total_file_size) +
                                 ", actual=" + std::to_string(file.mmap_.size()) + ")");
    }
    if (file.header_.block_size != kDefaultBlockSize) {
        throw std::runtime_error("MvlmFile::open: unsupported block_size: " +
                                 std::to_string(file.header_.block_size));
    }

    const uint64_t table_bytes = static_cast<uint64_t>(file.header_.num_tensors) * sizeof(TensorEntry);
    if (file.header_.tensor_table_offset > file.mmap_.size() ||
        table_bytes > file.mmap_.size() - file.header_.tensor_table_offset) {
        throw std::runtime_error("MvlmFile::open: tensor directory out of bounds");
    }

    file.tensors_.reserve(file.header_.num_tensors);
    const uint8_t* table_ptr = file.mmap_.data() + file.header_.tensor_table_offset;

    for (uint32_t i = 0; i < file.header_.num_tensors; ++i) {
        TensorEntry raw{};
        std::memcpy(&raw, table_ptr + static_cast<std::size_t>(i) * sizeof(TensorEntry), sizeof(TensorEntry));

        if (raw.offset % kMvlmAlignment != 0) {
            throw std::runtime_error("MvlmFile::open: tensor offset is not 64-byte aligned");
        }
        if (raw.offset > file.mmap_.size() || raw.nbytes > file.mmap_.size() - raw.offset) {
            throw std::runtime_error("MvlmFile::open: tensor data out of bounds");
        }
        if (raw.ndim < 1 || raw.ndim > 4) {
            throw std::runtime_error("MvlmFile::open: invalid tensor ndim");
        }

        // Safely extract null-terminated ASCII name
        std::size_t name_len = 0;
        while (name_len < sizeof(raw.name) && raw.name[name_len] != '\0') {
            ++name_len;
        }
        std::string name(raw.name, name_len);

        TensorView view;
        view.name = name;
        view.dtype = static_cast<DType>(raw.dtype);
        view.ndim = raw.ndim;
        for (uint32_t d = 0; d < 4; ++d) {
            view.shape[d] = raw.shape[d];
        }
        view.offset = raw.offset;
        view.nbytes = raw.nbytes;
        view.num_elements = raw.num_elements;
        view.data = file.mmap_.data() + raw.offset;

        file.tensor_index_.emplace(view.name, file.tensors_.size());
        file.tensors_.push_back(std::move(view));
    }

    if (file.header_.tokenizer_size > 0) {
        if (file.header_.tokenizer_offset % kMvlmAlignment != 0) {
            throw std::runtime_error("MvlmFile::open: tokenizer offset is not 64-byte aligned");
        }
        if (file.header_.tokenizer_offset > file.mmap_.size() ||
            file.header_.tokenizer_size > file.mmap_.size() - file.header_.tokenizer_offset ||
            file.header_.tokenizer_size < sizeof(TokenizerHeader)) {
            throw std::runtime_error("MvlmFile::open: tokenizer blob out of bounds");
        }
        const auto* th = file.tokenizer_header();
        if (std::memcmp(th->magic, kMtokMagic, 4) != 0) {
            throw std::runtime_error("MvlmFile::open: invalid MTOK tokenizer magic");
        }
        if (th->version != kMtokVersion) {
            throw std::runtime_error("MvlmFile::open: unsupported MTOK tokenizer version");
        }
    }

    return file;
}

const TensorView* MvlmFile::find_tensor(const std::string& name) const noexcept {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

const uint8_t* MvlmFile::tokenizer_data() const noexcept {
    if (!has_tokenizer()) {
        return nullptr;
    }
    return mmap_.data() + header_.tokenizer_offset;
}

const TokenizerHeader* MvlmFile::tokenizer_header() const noexcept {
    if (!has_tokenizer()) {
        return nullptr;
    }
    return reinterpret_cast<const TokenizerHeader*>(tokenizer_data());
}

}  // namespace mvlm
