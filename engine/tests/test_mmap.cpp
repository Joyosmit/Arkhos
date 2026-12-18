#include "mvlm/mmap_file.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void test_valid_binary_file(const fs::path& dir) {
    fs::path p = dir / "valid_binary.bin";
    std::vector<uint8_t> payload(128, 0);
    payload[0] = 'M';
    payload[1] = 'V';
    payload[2] = 'L';
    payload[3] = 'M';
    payload[64] = 0xAB;
    payload[127] = 0xFF;

    {
        std::ofstream out(p, std::ios::binary);
        assert(out.good());
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    auto mapped = mvlm::MmapFile::open(p.string());
    assert(mapped.is_open());
    assert(mapped.size() == payload.size());
    assert(mapped.data() != nullptr);
    assert(std::memcmp(mapped.data(), payload.data(), payload.size()) == 0);

    // Move constructor
    mvlm::MmapFile moved(std::move(mapped));
    assert(!mapped.is_open());
    assert(mapped.data() == nullptr);
    assert(moved.is_open());
    assert(moved.size() == payload.size());
    assert(moved.data()[64] == 0xAB);

    // Move assignment
    mvlm::MmapFile assigned;
    assigned = std::move(moved);
    assert(!moved.is_open());
    assert(assigned.is_open());
    assert(assigned.data()[127] == 0xFF);

    // Explicit close
    assigned.close();
    assert(!assigned.is_open());
    assert(assigned.data() == nullptr);
    assert(assigned.size() == 0);

    fs::remove(p);
}

void test_empty_file(const fs::path& dir) {
    fs::path p = dir / "empty.bin";
    {
        std::ofstream out(p, std::ios::binary);
        assert(out.good());
    }

    auto mapped = mvlm::MmapFile::open(p.string());
    assert(mapped.is_open());
    assert(mapped.size() == 0);
    assert(mapped.data() == nullptr);
    mapped.close();

    fs::remove(p);
}

void test_missing_file(const fs::path& dir) {
    fs::path p = dir / "does_not_exist_12345.bin";
    bool threw = false;
    try {
        auto mapped = mvlm::MmapFile::open(p.string());
        (void)mapped;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    fs::path tmp_dir = fs::temp_directory_path() / "arkhos_test_mmap";
    fs::create_directories(tmp_dir);

    test_valid_binary_file(tmp_dir);
    test_empty_file(tmp_dir);
    test_missing_file(tmp_dir);

    fs::remove_all(tmp_dir);
    std::cout << "test_mmap: ALL PASSED\n";
    return 0;
}
