#include "mvlm/mmap_file.hpp"

#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mvlm {

MmapFile::~MmapFile() noexcept {
    close();
}

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      is_open_(std::exchange(other.is_open_, false)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#else
      fd_(std::exchange(other.fd_, -1))
#endif
{
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        is_open_ = std::exchange(other.is_open_, false);
#ifdef _WIN32
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
    }
    return *this;
}

void MmapFile::close() noexcept {
#ifdef _WIN32
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<uint8_t*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
    is_open_ = false;
}

MmapFile MmapFile::open(const std::string& path) {
    MmapFile result;

#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("MmapFile::open: failed to open file: " + path);
    }

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(fh, &file_size)) {
        CloseHandle(fh);
        throw std::runtime_error("MmapFile::open: failed to get file size: " + path);
    }

    if (file_size.QuadPart == 0) {
        result.file_handle_ = fh;
        result.data_ = nullptr;
        result.size_ = 0;
        result.is_open_ = true;
        return result;
    }

    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mh == nullptr) {
        CloseHandle(fh);
        throw std::runtime_error("MmapFile::open: CreateFileMappingA failed: " + path);
    }

    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MmapFile::open: MapViewOfFile failed: " + path);
    }

    result.file_handle_ = fh;
    result.mapping_handle_ = mh;
    result.data_ = static_cast<const uint8_t*>(view);
    result.size_ = static_cast<std::size_t>(file_size.QuadPart);
    result.is_open_ = true;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("MmapFile::open: failed to open file: " + path);
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("MmapFile::open: fstat failed: " + path);
    }

    if (st.st_size == 0) {
        result.fd_ = fd;
        result.data_ = nullptr;
        result.size_ = 0;
        result.is_open_ = true;
        return result;
    }

    void* view = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("MmapFile::open: mmap failed: " + path);
    }

    result.fd_ = fd;
    result.data_ = static_cast<const uint8_t*>(view);
    result.size_ = static_cast<std::size_t>(st.st_size);
    result.is_open_ = true;
#endif

    return result;
}

}  // namespace mvlm
