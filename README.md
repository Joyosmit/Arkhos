<p align="center">
  <img src="assets/arkhos-banner.svg" alt="Arkhos — Mini-vLLM Quantized LLM Inference Engine" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus" alt="C++17"/>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA%20%2B%20OpenMP-7c3aed?style=flat-square" alt="AVX2 + OpenMP"/>
  <img src="https://img.shields.io/badge/Quantization-Q4__0%20%7C%20Q8__0-0ea5e9?style=flat-square" alt="Q4_0 | Q8_0"/>
  <img src="https://img.shields.io/badge/API-OpenAI%20HTTP%20%2B%20SSE-10b981?style=flat-square" alt="OpenAI Compatible"/>
</p>

**Arkhos** is a lightweight, mini-vLLM-inspired quantized LLM inference engine built from scratch in **Python 3.13** (offline quantizer) and **C++17** (inference runtime). It is designed to quantize HuggingFace Llama-family models once into a compact binary format and serve them interactively on everyday CPUs—even on memory-constrained laptops (8 GB RAM, no discrete GPU).

---

## What It Does

1. **Streaming Offline Quantization (`quantizer/`, Python 3.13):**
   - Streams HuggingFace `.safetensors` checkpoints **one tensor at a time** (pure NumPy + `ml_dtypes`, no PyTorch required) and packs them into a single **64-byte-aligned `.mvlm`** binary file.
   - Supports symmetric block quantization **`Q8_0`** (36 bytes / 32 weights) and SIMD-friendly split-half nibble **`Q4_0`** (20 bytes / 32 weights, ~55% the size of `Q8_0`), while keeping RMSNorm weights and biases in `FP32`.
   - Embeds a compact binary **`MTOK`** BPE tokenizer directly inside the `.mvlm` file so the C++ runtime has zero Python dependency at inference time.
2. **PagedAttention & Automatic Prefix Caching (`engine/`, C++17):**
   - Pre-allocates a bounded physical KV cache pool (`--kv-cache-mb`), eliminating memory fragmentation and bounding RAM usage.
   - Manages fixed-size KV token blocks with an **O(1) free-list allocator**, **reference counting**, **copy-on-write (COW)**, and **chained-hash automatic prefix caching** with LRU eviction so concurrent or repeated requests sharing a system prompt skip redundant prefill computation.
3. **High-Performance Quantized CPU Backend:**
   - Loads `.mvlm` weights directly via cross-platform **`mmap`** (Win32 `MapViewOfFile` & POSIX `mmap`).
   - Implements a clean `ComputeBackend` abstraction with both a reference `CpuScalarBackend` and an optimized **`CpuSimdBackend`** using **AVX2 + FMA** intrinsics and **OpenMP** row parallelism.
4. **Continuous Batching & OpenAI-Compatible Serving:**
   - Iteration-level **`Scheduler`** with FCFS admission, `max_num_seqs` and `max_num_batched_tokens` budgets, dynamic mid-batch joining, early sequence retirement, and **KV-pressure preemption (recompute policy)**.
   - Built-in HTTP/SSE server exposing `GET /health`, `GET /metrics`, `POST /v1/completions`, and `POST /v1/chat/completions` (both blocking JSON and real-time Server-Sent Events streaming).

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Quantizer (Python 3.13 / .venv)"]
        HF["HF Checkpoint\n(config.json, *.safetensors,\ntokenizer.json)"]
        Q["Streaming Quantizer\n(Q8_0 / Q4_0)"]
        TOK_E["MTOK Tokenizer Exporter"]
        HF --> Q
        HF --> TOK_E
    end

    BIN[("model.mvlm\n256B Header + 64B-Aligned Weights\n+ Embedded MTOK Vocab/Merges")]
    Q --> BIN
    TOK_E --> BIN

    subgraph Runtime["C++17 Inference Runtime (Windows & Linux)"]
        API["HTTP/SSE Server\n/v1/completions, /v1/chat/completions\n/health, /metrics"]
        CLI["CLI Runner (--cli)"]
        SCHED["Continuous Batching\nScheduler & Worker Loop"]
        BM["BlockManager\n(Paged KV Pool + COW\n+ LRU Prefix Cache)"]
        MODEL["LlamaModel\n(RMSNorm, RoPE, GQA,\nSwiGLU, Sampler)"]
        BE["ComputeBackend\n(CpuScalar / CpuSimd AVX2+OpenMP)"]

        API --> SCHED
        CLI --> SCHED
        SCHED <--> BM
        SCHED --> MODEL
        MODEL <--> BM
        MODEL --> BE
    end

    BIN -- "zero-copy mmap" --> MODEL
```

---

## Observed Benchmarks

### Test System
| Component | Specification |
| :--- | :--- |
| **CPU** | 11th Gen Intel Core i3-1115G4 @ 3.00 GHz (2 physical cores / 4 logical threads) |
| **SIMD Extensions** | AVX2, FMA, F16C, AVX-512 (F/BW/DQ/VL/VNNI) |
| **RAM** | 7.65 GB usable DDR4/LPDDR4x (no discrete GPU — CPU-only execution) |
| **OS & Compiler** | Windows 11, MSYS2 MinGW-w64 `g++ 15.2.0` (`-O3 -mavx2 -mfma -fopenmp`, C++17), CMake 4.2.0 |
| **Python** | Python 3.13.2 in isolated `.venv` managed by `uv 0.6.5` |

### 1. Kernel Throughput (`SmolLM2-135M-Instruct`, PagedAttention, `benchmarks/bench_kernels.py`)
| Model & Quant | `.mvlm` Size | Backend | Prefill (tok/s) | Decode (tok/s) | Speedup vs Scalar Q8 |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `SmolLM2-135M-Instruct` (`Q8_0`) | 145.5 MB | `cpu_scalar` | 10.34 | 11.89 | 1.00× |
| `SmolLM2-135M-Instruct` (`Q8_0`) | 145.5 MB | `cpu_simd_avx2` | **53.13** | **58.29** | **4.90×** |
| `SmolLM2-135M-Instruct` (`Q4_0`) | **81.3 MB** | `cpu_scalar` | 15.80 | 18.42 | 1.55× |
| `SmolLM2-135M-Instruct` (`Q4_0`) | **81.3 MB** | `cpu_simd_avx2` | **49.62** | **61.30** | **5.16×** |

### 2. Side-by-Side Comparison: Arkhos vs. `llama.cpp` (`llama-server b13604`)
Because **Ollama** wraps `llama.cpp` under the hood (and **vLLM** is Linux-only), we benchmarked **Arkhos** directly against the official portable **`llama.cpp b13604`** Windows x64 CPU server using the exact same `Q4_0` models, 4 threads, greedy decoding (`temperature=0.0`), and OpenAI `/v1/chat/completions` SSE streaming (`benchmarks/bench_compare.py`, run sequentially to avoid CPU/RAM contention).

#### `SmolLM2-135M-Instruct` (`Q4_0`, 48 output tokens, 4 threads)
| Metric | **Arkhos (C++17 AVX2)** | **llama.cpp b13604** | Delta |
| :--- | ---: | ---: | :--- |
| **Model File Size** | **81.3 MB** (`.mvlm`) | 87.6 MB (`.gguf`) | **7% smaller** |
| **Cold Startup (`/health`)** | **309 ms** | 1,111 ms | **3.60× faster** |
| **Peak RSS Memory** | **157.9 MB** | 233.3 MB | **32% less RAM** |
| **Single-Stream Decode (C1)** | **58.46 tok/s** | 125.68 tok/s | 47% of `llama.cpp` |
| **Single-Stream TTFT (C1)** | 386.8 ms | **29.2 ms** | `llama.cpp` faster (batched prefill GEMM) |
| **2× Concurrent Agg. (C2)** | 44.64 tok/s | **181.93 tok/s** | `llama.cpp` faster (batched GEMM + VNNI) |

#### `Qwen2.5-0.5B-Instruct` (`Q4_0`, 32 output tokens, 4 threads)
| Metric | **Arkhos (C++17 AVX2)** | **llama.cpp b13604** | Delta |
| :--- | ---: | ---: | :--- |
| **Model File Size** | **298.1 MB** (`.mvlm`) | 408.9 MB (`.gguf`) | **27% smaller** |
| **Cold Startup (`/health`)** | **276 ms** | 1,284 ms | **4.65× faster** |
| **Peak RSS Memory** | **390.1 MB** | 638.9 MB | **39% less RAM** |
| **Single-Stream Decode (C1)** | **26.41 tok/s** | 41.99 tok/s | **63% of `llama.cpp`** |
| **Single-Stream TTFT (C1)** | 715.0 ms | **70.7 ms** | `llama.cpp` faster (batched prefill GEMM) |
| **2× Concurrent Agg. (C2)** | 14.69 tok/s | **46.00 tok/s** | `llama.cpp` faster (batched GEMM + VNNI) |

#### Comparative Analysis
- **Where Arkhos shines:** Zero-copy `mmap` with a flat 64-byte-aligned `.mvlm` directory delivers **3.6×–4.7× faster cold startup** (`~280–310 ms`) and **32%–39% lower Peak RSS**, while reaching **47%–63% of production `llama.cpp` single-stream decode speed** in a clean, readable ~2.5k-LOC C++17 codebase.
- **Why `llama.cpp` leads on TTFT & concurrent throughput (and next optimization opportunities):**
  1. **Batched GEMM vs. Token-by-Token GEMV:** Arkhos currently runs `forward_token_paged` one token at a time (reading weights from RAM once per token), whereas `llama.cpp` executes true batched **GEMM** across prompt tokens and concurrent decode slots.
  2. **Integer VNNI Dot Products (`Q8_0 × Q4_0`):** `llama.cpp` dynamically quantizes activations to `Q8_0` and uses hardware `vpdpbusd` (AVX-512 VNNI), whereas Arkhos currently dequantizes `Q4_0` to `FP32` in AVX2 registers before FMA.
  3. **Persistent Thread Pool vs. OpenMP:** `llama.cpp` uses a custom spin-wait thread pool instead of OpenMP fork/join barriers on small layers.

*(Note: Qwen2.5's `.gguf` keeps its 151,936-token embedding/LM-head table at higher precision while Arkhos quantizes all 2D matrices to `Q4_0`, explaining the 298 MB vs 409 MB size difference.)*

---

## Setup & Installation

### Prerequisites
- **Python 3.13** and **[uv](https://docs.astral.sh/uv/)**
- **C++17 compiler** (`g++` with OpenMP via MSYS2 MinGW-w64 on Windows, or GCC/Clang on Linux) and **CMake >= 3.18**
- Internet access on the first CMake build (fetches header-only `cpp-httplib` and `nlohmann/json` via `FetchContent`)

### 1. Create the Isolated Python 3.13 Environment
```powershell
uv venv --python 3.13 .venv
uv sync --no-install-project --extra dev
```

### 2. Build the C++17 Runtime
**Windows (MSYS2 MinGW-w64):**
```powershell
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="C:/msys64/mingw64/bin/g++.exe"
cmake --build build -j
```

**Linux / Google Colab:**
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 3. Run All Unit & End-to-End Tests
```powershell
# C++17 unit tests (10 suites: mmap, format, scalar ops, SIMD parity, sampler, tokenizer, block manager, paged attention, scheduler, server parsing)
ctest --test-dir build --output-on-failure

# Python unit + cross-language E2E tests (27 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit tests/e2e -v
```

---

## Using Arkhos with Any Supported Model

Arkhos supports any HuggingFace **Llama-family** model (RMSNorm + RoPE + SwiGLU + GQA + optional QKV bias + ByteLevel BPE `tokenizer.json`), such as `SmolLM2`, `Qwen2.5`, or `Llama-3.2`.

### 1. Download a HuggingFace Checkpoint
```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct', allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','*.safetensors','*.index.json'])"
```

### 2. Quantize Once (`q4_0` or `q8_0`)
```powershell
.\.venv\Scripts\python.exe -m quantizer.quantize `
  --model-dir models\Qwen2.5-0.5B-Instruct `
  --output models\Qwen2.5-0.5B-Instruct-q4_0.mvlm `
  --quant q4_0
```
Verify quantization fidelity & inspect binary layout:
```powershell
.\.venv\Scripts\python.exe -m quantizer.verify_quant `
  --model-dir models\Qwen2.5-0.5B-Instruct `
  --mvlm models\Qwen2.5-0.5B-Instruct-q4_0.mvlm `
  --min-cosine 0.985

.\build\arkhos.exe --inspect models\Qwen2.5-0.5B-Instruct-q4_0.mvlm
```

### 3. Run Single-Request CLI Generation
```powershell
.\build\arkhos.exe --cli `
  --model models\Qwen2.5-0.5B-Instruct-q4_0.mvlm `
  --prompt "<|im_start|>user`nWhat is PagedAttention?<|im_end|>`n<|im_start|>assistant`n" `
  --max-tokens 64 --temp 0.0 --kv-cache-mb 64 --backend simd
```

### 4. Serve Over HTTP (OpenAI-Compatible + SSE Streaming)
```powershell
.\build\arkhos.exe --serve `
  --model models\Qwen2.5-0.5B-Instruct-q4_0.mvlm `
  --host 127.0.0.1 --port 8080 `
  --kv-cache-mb 64 --kv-block-size 16 --max-num-seqs 4
```

Query with PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions `
  -ContentType "application/json" `
  -Body '{"messages":[{"role":"user","content":"Explain continuous batching in 2 sentences."}],"max_tokens":64,"temperature":0.0}' | ConvertTo-Json -Depth 5
```

Check live KV cache, prefix-hit, TTFT/TPOT, and preemption metrics:
```powershell
Invoke-RestMethod http://127.0.0.1:8080/metrics
```

---

## Repository Structure

```text
├── assets/                     # README banner graphic
├── quantizer/                  # Offline Python 3.13 streaming quantizer (Q8_0, Q4_0, MTOK)
├── engine/
│   ├── include/mvlm/           # C++17 headers (mmap, format, tokenizer, backend, block_manager, model, scheduler, engine, server)
│   ├── src/                    # Runtime implementation + CpuScalar & AVX2/OpenMP CpuSimd backends
│   └── tests/                  # 10 C++17 CTest unit test binaries
├── tests/
│   ├── unit/                   # Python 3.13 unit tests
│   └── e2e/                    # Cross-language E2E tests (Phases 0–5)
└── benchmarks/                 # Kernel (bench_kernels.py), load (bench_serve.py), and llama.cpp comparison (bench_compare.py)
```
