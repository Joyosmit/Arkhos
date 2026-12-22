#include "mvlm/backend.hpp"
#include "mvlm/engine.hpp"
#include "mvlm/format.hpp"
#include "mvlm/mmap_file.hpp"
#include "mvlm/model.hpp"
#include "mvlm/sampler.hpp"
#include "mvlm/server.hpp"
#include "mvlm/tokenizer.hpp"

#include <atomic>
#include <cctype>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef ARKHOS_VERSION
#define ARKHOS_VERSION "0.1.0"
#endif

namespace {

mvlm::HttpServer* g_active_server = nullptr;

void handle_shutdown_signal(int) {
    if (g_active_server != nullptr) {
        g_active_server->stop();
    }
}

void print_usage() {
    std::cout << "Usage: arkhos [options]\n"
              << "  --version            Print Arkhos version and C++ standard\n"
              << "  --smoke-mmap <path>  Memory-map <path> and print size & magic header\n"
              << "  --inspect <model>    Validate and print metadata of an .mvlm model file\n"
              << "  --tokenize --model <path> --text <str> [--add-bos]\n"
              << "                       Encode & decode text using embedded MTOK tokenizer\n"
              << "  --cli --model <path> --prompt <str> [flags]\n"
              << "                       Run single-request text generation:\n"
              << "                         --max-tokens N       (default: 64)\n"
              << "                         --temp F             (default: 0.0 greedy)\n"
              << "                         --top-k N            (default: 0)\n"
              << "                         --top-p F            (default: 1.0)\n"
              << "                         --seed N             (default: 42)\n"
              << "                         --max-seq-len N      (default: 512)\n"
              << "                         --kv-block-size N    (default: 16)\n"
              << "                         --kv-cache-mb F      (default: 64.0)\n"
              << "                         --no-prefix-cache    Disable automatic prefix caching\n"
              << "                         --contiguous-kv      Use legacy contiguous KV cache\n"
              << "                         --backend simd|scalar (default: simd)\n"
              << "                         --threads N          OpenMP thread count (default: 0 auto)\n"
              << "                         --prompt2 <str>      Run a 2nd prompt reusing the KV pool\n"
              << "                         --add-bos            Prepend BOS token\n"
              << "                         --dump-tokens        Print generated token IDs to stderr\n"
              << "                         --dump-first-logits N Print first N prefill logits to stderr\n"
              << "  --serve --model <path> [flags]\n"
              << "                       Start OpenAI-compatible HTTP/SSE inference server:\n"
              << "                         --host ADDR          (default: 127.0.0.1)\n"
              << "                         --port N             (default: 8080)\n"
              << "                         --max-num-seqs N     (default: 8)\n"
              << "                         --max-batched-tokens N (default: 64)\n"
              << "                         --kv-cache-mb F      (default: 64.0)\n"
              << "                         --kv-block-size N    (default: 16)\n"
              << "                         --max-seq-len N      (default: 512)\n"
              << "                         --backend simd|scalar (default: simd)\n"
              << "                         --threads N          (default: 0 auto)\n"
              << "                         --no-prefix-cache    Disable automatic prefix caching\n"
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

int run_tokenize(int argc, char** argv) {
    std::string model_path;
    std::string text;
    bool add_bos = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--text" && i + 1 < argc) {
            text = argv[++i];
        } else if (a == "--add-bos") {
            add_bos = true;
        }
    }
    if (model_path.empty()) {
        std::cerr << "Error: --tokenize requires --model <path>\n";
        return 2;
    }
    try {
        auto file = mvlm::MvlmFile::open(model_path);
        auto tok = mvlm::Tokenizer::from_mvlm(file);
        auto ids = tok.encode(text, add_bos);
        std::cout << "ids=";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "\ndecoded=" << tok.decode(ids) << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

int run_cli(int argc, char** argv) {
    std::string model_path;
    std::string prompt;
    std::string prompt2;
    uint32_t max_tokens = 64;
    uint32_t max_seq_len = 512;
    uint32_t kv_block_size = 16;
    double kv_cache_mb = 64.0;
    bool enable_prefix_cache = true;
    bool use_contiguous_kv = false;
    std::string backend_name = "simd";
    int num_threads = 0;
    mvlm::SamplerConfig scfg;
    bool add_bos = false;
    bool dump_tokens = false;
    std::size_t dump_first_logits = 0;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--prompt2" && i + 1 < argc) {
            prompt2 = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--max-seq-len" && i + 1 < argc) {
            max_seq_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--kv-block-size" && i + 1 < argc) {
            kv_block_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--kv-cache-mb" && i + 1 < argc) {
            kv_cache_mb = std::stod(argv[++i]);
        } else if (a == "--no-prefix-cache") {
            enable_prefix_cache = false;
        } else if (a == "--contiguous-kv") {
            use_contiguous_kv = true;
        } else if (a == "--backend" && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            num_threads = std::stoi(argv[++i]);
        } else if (a == "--temp" && i + 1 < argc) {
            scfg.temperature = std::stof(argv[++i]);
        } else if (a == "--top-k" && i + 1 < argc) {
            scfg.top_k = std::stoi(argv[++i]);
        } else if (a == "--top-p" && i + 1 < argc) {
            scfg.top_p = std::stof(argv[++i]);
        } else if (a == "--seed" && i + 1 < argc) {
            scfg.seed = std::stoull(argv[++i]);
        } else if (a == "--add-bos") {
            add_bos = true;
        } else if (a == "--dump-tokens") {
            dump_tokens = true;
        } else if (a == "--dump-first-logits" && i + 1 < argc) {
            dump_first_logits = static_cast<std::size_t>(std::stoull(argv[++i]));
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: --cli requires --model <path>\n";
        return 2;
    }

    try {
        auto file = mvlm::MvlmFile::open(model_path);
        auto tok = mvlm::Tokenizer::from_mvlm(file);
        std::unique_ptr<mvlm::ComputeBackend> backend;
        if (backend_name == "scalar") {
            backend = mvlm::create_cpu_scalar_backend();
        } else if (backend_name == "simd") {
            backend = mvlm::create_cpu_simd_backend(num_threads);
        } else {
            std::cerr << "Error: unknown --backend '" << backend_name << "' (expected simd or scalar)\n";
            return 2;
        }
        const std::string resolved_backend = backend->name();
        mvlm::LlamaModel model(std::move(file), std::move(backend), max_seq_len);

        auto encode_prompt = [&](const std::string& p) {
            auto ids = tok.encode(p, add_bos);
            if (ids.empty() && tok.bos_id() >= 0) {
                ids.push_back(tok.bos_id());
            }
            return ids;
        };

        auto prompt_ids = encode_prompt(prompt);
        if (prompt_ids.empty()) {
            std::cerr << "Error: prompt encoded to 0 tokens\n";
            return 2;
        }

        auto emit_diagnostics = [&](const mvlm::GenerateResult& result, const std::string& tag) {
            if (dump_tokens) {
                std::cerr << tag << "generated_ids=";
                for (std::size_t i = 0; i < result.generated_ids.size(); ++i) {
                    if (i > 0) std::cerr << ",";
                    std::cerr << result.generated_ids[i];
                }
                std::cerr << "\n";
            }
            if (!result.first_step_logits.empty()) {
                std::cerr << tag << "first_logits=" << std::setprecision(7);
                for (std::size_t i = 0; i < result.first_step_logits.size(); ++i) {
                    if (i > 0) std::cerr << ",";
                    std::cerr << result.first_step_logits[i];
                }
                std::cerr << "\n";
            }
            std::cerr << std::fixed << std::setprecision(2)
                      << "[stats" << (tag.empty() ? "" : " " + tag) << "] backend="
                      << resolved_backend
                      << " prompt_tokens=" << result.stats.prompt_tokens
                      << " cached_tokens=" << result.stats.cached_prompt_tokens
                      << " gen_tokens=" << result.stats.generated_tokens
                      << " prefill_ms=" << result.stats.prefill_ms
                      << " prefill_tok_s=" << result.stats.prefill_tok_s
                      << " decode_ms=" << result.stats.decode_ms
                      << " decode_tok_s=" << result.stats.decode_tok_s << "\n";
        };

        if (use_contiguous_kv) {
            auto kv = model.create_kv_cache(max_seq_len);
            mvlm::Sampler sampler(scfg);
            auto result = model.generate(
                tok, prompt_ids, max_tokens, sampler, kv,
                [](int32_t, const std::string& piece) { std::cout << piece << std::flush; },
                dump_first_logits);
            std::cout << "\n";
            emit_diagnostics(result, "");
            return 0;
        }

        auto bm = model.create_block_manager(kv_cache_mb, kv_block_size, enable_prefix_cache);
        {
            mvlm::BlockTable table;
            mvlm::Sampler sampler(scfg);
            auto result = model.generate_paged(
                tok, prompt_ids, max_tokens, sampler, bm, table,
                [](int32_t, const std::string& piece) { std::cout << piece << std::flush; },
                dump_first_logits);
            std::cout << "\n";
            emit_diagnostics(result, "");
            bm.free_sequence(table);
        }

        if (!prompt2.empty()) {
            auto prompt2_ids = encode_prompt(prompt2);
            mvlm::BlockTable table2;
            mvlm::Sampler sampler2(scfg);
            auto result2 = model.generate_paged(
                tok, prompt2_ids, max_tokens, sampler2, bm, table2,
                [](int32_t, const std::string& piece) { std::cout << piece << std::flush; },
                dump_first_logits);
            std::cout << "\n";
            emit_diagnostics(result2, "p2_");
            bm.free_sequence(table2);
        }

        auto kv_stats = bm.stats();
        std::cerr << "[kv] total_blocks=" << kv_stats.total_blocks
                  << " active_blocks=" << kv_stats.active_blocks
                  << " free_blocks=" << kv_stats.free_blocks
                  << " cached_blocks=" << kv_stats.cached_blocks
                  << " prefix_hits=" << kv_stats.prefix_cache_hits
                  << " prefix_misses=" << kv_stats.prefix_cache_misses << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

int run_serve(int argc, char** argv) {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    uint32_t max_seq_len = 512;
    std::string backend_name = "simd";
    int num_threads = 0;
    mvlm::EngineConfig ecfg;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = std::stoi(argv[++i]);
        } else if (a == "--max-seq-len" && i + 1 < argc) {
            max_seq_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--kv-cache-mb" && i + 1 < argc) {
            ecfg.kv_cache_mb = std::stod(argv[++i]);
        } else if (a == "--kv-block-size" && i + 1 < argc) {
            ecfg.kv_block_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--max-num-seqs" && i + 1 < argc) {
            ecfg.scheduler.max_num_seqs = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--max-batched-tokens" && i + 1 < argc) {
            ecfg.scheduler.max_num_batched_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--no-prefix-cache") {
            ecfg.enable_prefix_caching = false;
        } else if (a == "--backend" && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            num_threads = std::stoi(argv[++i]);
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: --serve requires --model <path>\n";
        return 2;
    }

    try {
        auto file = mvlm::MvlmFile::open(model_path);
        auto tok = mvlm::Tokenizer::from_mvlm(file);
        std::unique_ptr<mvlm::ComputeBackend> backend;
        if (backend_name == "scalar") {
            backend = mvlm::create_cpu_scalar_backend();
        } else if (backend_name == "simd") {
            backend = mvlm::create_cpu_simd_backend(num_threads);
        } else {
            std::cerr << "Error: unknown --backend '" << backend_name << "'\n";
            return 2;
        }
        const std::string be_name = backend->name();
        const std::string model_name = std::filesystem::path(model_path).stem().string();

        mvlm::LlamaModel model(std::move(file), std::move(backend), max_seq_len);
        mvlm::InferenceEngine engine(std::move(model), std::move(tok), ecfg);
        engine.start();

        mvlm::HttpServer server(engine, model_name);
        g_active_server = &server;
        std::signal(SIGINT, handle_shutdown_signal);
        std::signal(SIGTERM, handle_shutdown_signal);

        std::cerr << "[serve] model=" << model_name
                  << " backend=" << be_name
                  << " listen=http://" << host << ":" << port
                  << " kv_blocks=" << engine.metrics().kv.total_blocks
                  << " max_num_seqs=" << ecfg.scheduler.max_num_seqs << "\n"
                  << std::flush;

        bool ok = server.listen(host, port);
        g_active_server = nullptr;
        engine.stop();
        return ok ? 0 : 1;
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
    if (arg == "--tokenize") {
        return run_tokenize(argc, argv);
    }
    if (arg == "--cli") {
        return run_cli(argc, argv);
    }
    if (arg == "--serve") {
        return run_serve(argc, argv);
    }

    std::cerr << "Unknown argument: " << arg << "\n";
    print_usage();
    return 2;
}
