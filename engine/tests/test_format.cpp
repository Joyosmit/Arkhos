#include "mvlm/format.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace {

void test_q8_0_dequantize() {
    mvlm::BlockQ8_0 blocks[2]{};
    blocks[0].scale = 0.5f;
    for (int i = 0; i < 32; ++i) {
        blocks[0].quants[i] = static_cast<int8_t>(i - 16);
    }
    blocks[1].scale = 0.25f;
    blocks[1].quants[0] = 100;
    blocks[1].quants[1] = -80;
    blocks[1].quants[2] = 0;

    // Test non-multiple-of-32 logical length (35 elements)
    std::vector<float> out(35, -999.0f);
    mvlm::dequantize_q8_0(blocks, out.data(), out.size());

    for (int i = 0; i < 32; ++i) {
        float expected = static_cast<float>(i - 16) * 0.5f;
        assert(std::fabs(out[static_cast<std::size_t>(i)] - expected) < 1e-6f);
    }
    assert(std::fabs(out[32] - 25.0f) < 1e-6f);
    assert(std::fabs(out[33] - (-20.0f)) < 1e-6f);
    assert(std::fabs(out[34] - 0.0f) < 1e-6f);
}

void test_invalid_magic_and_version(const fs::path& dir) {
    // Bad magic
    fs::path p_bad_magic = dir / "bad_magic.mvlm";
    {
        mvlm::MvlmHeader h{};
        std::memcpy(h.magic, "NOPE", 4);
        h.version = mvlm::kMvlmVersion;
        h.block_size = mvlm::kDefaultBlockSize;
        h.total_file_size = sizeof(mvlm::MvlmHeader);
        std::ofstream out(p_bad_magic, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    bool threw = false;
    try {
        (void)mvlm::MvlmFile::open(p_bad_magic.string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Bad version
    fs::path p_bad_ver = dir / "bad_ver.mvlm";
    {
        mvlm::MvlmHeader h{};
        std::memcpy(h.magic, mvlm::kMvlmMagic, 4);
        h.version = 99;
        h.block_size = mvlm::kDefaultBlockSize;
        h.total_file_size = sizeof(mvlm::MvlmHeader);
        std::ofstream out(p_bad_ver, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    threw = false;
    try {
        (void)mvlm::MvlmFile::open(p_bad_ver.string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    fs::remove(p_bad_magic);
    fs::remove(p_bad_ver);
}

void test_valid_minimal_mvlm(const fs::path& dir) {
    fs::path p = dir / "minimal.mvlm";

    // Layout: header (256) + 1 TensorEntry (128) = 384 (already multiple of 64)
    // Tensor data: 1 BlockQ8_0 (36 bytes) at offset 384
    mvlm::MvlmHeader h{};
    std::memcpy(h.magic, mvlm::kMvlmMagic, 4);
    h.version = mvlm::kMvlmVersion;
    h.vocab_size = 64;
    h.hidden_size = 32;
    h.num_layers = 1;
    h.num_heads = 2;
    h.num_kv_heads = 2;
    h.intermediate_size = 64;
    h.max_seq_len = 128;
    h.rope_theta = 10000.0f;
    h.rms_norm_eps = 1e-5f;
    h.quant_type = static_cast<uint32_t>(mvlm::DType::Q8_0);
    h.block_size = mvlm::kDefaultBlockSize;
    h.num_tensors = 1;
    h.tensor_table_offset = sizeof(mvlm::MvlmHeader);
    h.total_file_size = sizeof(mvlm::MvlmHeader) + sizeof(mvlm::TensorEntry) + sizeof(mvlm::BlockQ8_0);

    mvlm::TensorEntry e{};
    std::strncpy(e.name, "test.weight", sizeof(e.name) - 1);
    e.dtype = static_cast<uint32_t>(mvlm::DType::Q8_0);
    e.ndim = 2;
    e.shape[0] = 1;
    e.shape[1] = 32;
    e.offset = sizeof(mvlm::MvlmHeader) + sizeof(mvlm::TensorEntry);
    e.nbytes = sizeof(mvlm::BlockQ8_0);
    e.num_elements = 32;

    mvlm::BlockQ8_0 blk{};
    blk.scale = 1.0f;
    blk.quants[0] = 42;

    {
        std::ofstream out(p, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h), sizeof(h));
        out.write(reinterpret_cast<const char*>(&e), sizeof(e));
        out.write(reinterpret_cast<const char*>(&blk), sizeof(blk));
    }

    {
        auto f = mvlm::MvlmFile::open(p.string());
        assert(f.header().vocab_size == 64);
        assert(f.tensors().size() == 1);
        const auto* tv = f.find_tensor("test.weight");
        assert(tv != nullptr);
        assert(tv->dtype == mvlm::DType::Q8_0);
        assert(tv->offset % mvlm::kMvlmAlignment == 0);
        const auto* mapped_blk = reinterpret_cast<const mvlm::BlockQ8_0*>(tv->data);
        assert(mapped_blk->quants[0] == 42);
        assert(f.find_tensor("missing") == nullptr);
    }

    fs::remove(p);
}

}  // namespace

int main() {
    fs::path tmp_dir = fs::temp_directory_path() / "arkhos_test_format";
    fs::create_directories(tmp_dir);

    test_q8_0_dequantize();
    test_invalid_magic_and_version(tmp_dir);
    test_valid_minimal_mvlm(tmp_dir);

    fs::remove_all(tmp_dir);
    std::cout << "test_format: ALL PASSED\n";
    return 0;
}
