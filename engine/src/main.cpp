#include "mvlm/mmap_file.hpp"

#include <cctype>
#include <iostream>
#include <string>

#ifndef ARKHOS_VERSION
#define ARKHOS_VERSION "0.1.0"
#endif

namespace {

void print_usage() {
    std::cout << "Usage: arkhos [options]\n"
              << "  --version            Print Arkhos version and C++ standard\n"
              << "  --smoke-mmap <path>  Memory-map <path> and print size & magic header\n"
              << "  --help               Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    std::string arg = argv[1];
    if (arg == "--version") {
        std::cout << "arkhos " << ARKHOS_VERSION << " (C++17)\n";
        return 0;
    }
    if (arg == "--help" || arg == "-h") {
        print_usage();
        return 0;
    }
    if (arg == "--smoke-mmap") {
        if (argc < 3) {
            std::cerr << "Error: --smoke-mmap requires a file path\n";
            return 2;
        }
        try {
            auto mapped = mvlm::MmapFile::open(argv[2]);
            std::string magic;
            std::size_t n = mapped.size() < 4 ? mapped.size() : 4;
            for (std::size_t i = 0; i < n; ++i) {
                unsigned char c = mapped.data()[i];
                magic.push_back(std::isprint(c) ? static_cast<char>(c) : '.');
            }
            std::cout << "size=" << mapped.size() << " magic=" << magic << "\n";
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 1;
        }
    }

    std::cerr << "Unknown argument: " << arg << "\n";
    print_usage();
    return 2;
}
