#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mvlm {

// Cross-platform read-only memory-mapped file with RAII ownership.
class MmapFile {
public:
    MmapFile() noexcept = default;
    ~MmapFile() noexcept;

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    // Opens and memory-maps a file for read-only access.
    // Throws std::runtime_error if the file cannot be opened or mapped.
    // Empty (0-byte) files succeed with data() == nullptr, size() == 0, is_open() == true.
    static MmapFile open(const std::string& path);

    const uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return is_open_; }

    void close() noexcept;

private:
    const uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    bool is_open_ = false;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace mvlm
