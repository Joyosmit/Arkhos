# Arkhos

**Arkhos** is a lightweight, mini-vLLM-inspired quantized LLM inference engine designed to serve ~1B-parameter Llama-family models efficiently on CPU (with an optional CUDA backend for Google Colab GPUs).

## Architecture
- **Offline Quantizer (`quantizer/`, Python 3.13):** Streaming tensor-by-tensor quantization (`Q8_0` / `Q4_0`) from HuggingFace `.safetensors` into a 64-byte-aligned `.mvlm` binary format (`< 500 MB` peak RAM).
- **Inference Runtime (`engine/`, C++17):** Zero-Python-dependency runtime with cross-platform `mmap`, PagedAttention / block-based KV cache with prefix caching, AVX2/AVX-512 + OpenMP SIMD kernels, continuous (iteration-level) batching, and an OpenAI-compatible HTTP/SSE server.

## Quick Setup

### 1. Python 3.13 Environment (`uv`)
```powershell
uv venv --python 3.13 .venv
uv sync --no-install-project --extra dev
```

### 2. C++17 Build (CMake + MinGW / GCC)
```powershell
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 3. Tests
```powershell
uv run pytest tests/unit
uv run pytest tests/e2e
```
