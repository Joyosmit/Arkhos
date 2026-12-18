#include "mvlm/format.hpp"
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
              << "  --inspect <model>    Validate and print metadata of an .mvlm model file\n"
              << "  --help               Show this help message\n";
}

int run_inspect(const std::string& path) {
    try {
        auto model = mvlm::MvlmFile::open(path);
        const auto& h = model.header();
        std::cout << "MVLM v" << h.version << " | quant=" << mvlm::dtype_name(h.quant_type)
                  << " | block_size=" << h.block_size
                  << " | file_bytes=" << h.total_file_size << "\n";
        std::cout << "config: vocab_size=" << h.vocab_size
                  << " hidden_size=" << h.hidden_size
                  << " num_layers=" << h.num_layers
                  << " num_heads=" << h.num_heads
                  << " num_kv_heads=" << h.num_kv_heads
                  << " intermediate_size=" << h.intermediate_size
                  << " max_seq_len=" << h.max_seq_len
                  << " rope_theta=" << h.rope_theta
                  << " rms_norm_eps=" << h.rms_norm_eps
                  << " flags=" << h.flags << "\n";

        if (model.has_tokenizer()) {
            const auto* th = model.tokenizer_header();
            std::cout << "tokenizer: type=" << th->tokenizer_type
                      << " vocab_size=" << th->vocab_size
                      << " num_merges=" << th->num_merges
                      << " bos=" << th->bos_id
                      << " eos=" << th->eos_id
                      << " pad=" << th->pad_id
                      << " eot=" << th->eot_id
                      << " bytes=" << model.tokenizer_size() << "\n";
        } else {
            std::cout << "tokenizer: none\n";
        }

        std::cout << "tensors: count=" << model.tensors().size() << "\n";
        for (const auto& t : model.tensors()) {
            std::cout << "  " << t.name << " dtype=" << mvlm::dtype_name(static_cast<uint32_t>(t.dtype))
                      << " shape=[";
            for (uint32_t d = 0; d < t.ndim; ++d) {
                if (d > 0) std::cout << ",";
                std::cout << t.shape[d];
            }
            std::cout << "] offset=" << t.offset
                      << " nbytes=" << t.nbytes
                      << " aligned64=" << ((t.offset % mvlm::kMvlmAlignment == 0) ? "yes" : "no")
                      << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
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
    if (arg == "--inspect") {
        if (argc < 3) {
            std::cerr << "Error: --inspect requires an .mvlm file path\n";
            return 2;
        }
        return run_inspect(argv[2]);
    }

    std::cerr << "Unknown argument: " << arg << "\n";
    print_usage();
    return 2;
}
