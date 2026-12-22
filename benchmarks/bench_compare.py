"""Side-by-side HTTP/SSE benchmark: Arkhos vs llama.cpp (llama-server, the engine behind Ollama)."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import socket
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb(pid: int) -> float:
    """Return PeakWorkingSetSize in MB on Windows (0.0 on non-Windows)."""
    if os.name != "nt":
        return 0.0
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return 0.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        return 0.0
    finally:
        k32.CloseHandle(handle)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_health(base_url: str, proc: subprocess.Popen, timeout: float = 30.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Server exited early ({proc.returncode}): {err}")
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return (time.perf_counter() - t0) * 1000.0
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError(f"Server at {base_url} did not become healthy in {timeout}s")


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


async def stream_chat(
    client: httpx.AsyncClient, base_url: str, system: str, user: str, max_tokens: int
) -> dict:
    t0 = time.perf_counter()
    ttft_s = None
    tokens = 0
    async with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                tokens += 1
    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    decode_s = max(total_s - ttft_s, 1e-6)
    decode_tps = (tokens - 1) / decode_s if tokens > 1 else (tokens / total_s)
    return {
        "tokens": tokens,
        "ttft_ms": ttft_s * 1000.0,
        "total_s": total_s,
        "decode_tps": decode_tps,
        "e2e_tps": tokens / total_s if total_s > 0 else 0.0,
    }


async def run_suite_against(base_url: str, max_tokens: int = 40) -> dict:
    sys_prompt = "You are a concise computer science assistant. Answer clearly in two sentences."
    async with httpx.AsyncClient(timeout=120.0) as client:
        # Warmup (populates mmap pages)
        await stream_chat(client, base_url, sys_prompt, "Say hello.", 8)

        # 1. Single-request streaming (average of 2 runs)
        c1_runs = []
        for q in (
            "Explain how a hash table handles collisions.",
            "Explain the difference between stack and heap memory.",
        ):
            c1_runs.append(await stream_chat(client, base_url, sys_prompt, q, max_tokens))

        c1_ttft = sum(r["ttft_ms"] for r in c1_runs) / len(c1_runs)
        c1_decode_tps = sum(r["decode_tps"] for r in c1_runs) / len(c1_runs)
        c1_e2e_tps = sum(r["e2e_tps"] for r in c1_runs) / len(c1_runs)

        # 2. Concurrent streaming (2 simultaneous requests sharing system prompt)
        t0 = time.perf_counter()
        c2_runs = await asyncio.gather(
            stream_chat(client, base_url, sys_prompt, "Explain binary search trees.", max_tokens),
            stream_chat(client, base_url, sys_prompt, "Explain virtual memory paging.", max_tokens),
        )
        c2_wall = time.perf_counter() - t0
        c2_toks = sum(r["tokens"] for r in c2_runs)
        c2_ttft = sum(r["ttft_ms"] for r in c2_runs) / len(c2_runs)
        c2_agg_tps = c2_toks / c2_wall if c2_wall > 0 else 0.0

    return {
        "c1_ttft_ms": c1_ttft,
        "c1_decode_tps": c1_decode_tps,
        "c1_e2e_tps": c1_e2e_tps,
        "c2_ttft_ms": c2_ttft,
        "c2_agg_tps": c2_agg_tps,
        "c2_wall_s": c2_wall,
    }


def benchmark_engine(engine_name: str, cmd: list[str], model_path: Path, port: int, max_tokens: int) -> dict:
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        startup_ms = wait_health(base_url, proc)
        stats = asyncio.run(run_suite_against(base_url, max_tokens=max_tokens))
        peak_rss_mb = get_peak_rss_mb(proc.pid)
        return {
            "engine": engine_name,
            "model_file": model_path.name,
            "size_mb": model_path.stat().st_size / (1024.0 * 1024.0),
            "startup_ms": startup_ms,
            "peak_rss_mb": peak_rss_mb,
            **stats,
        }
    finally:
        stop_proc(proc)


def main() -> None:
    arkhos = ROOT / "build" / "arkhos.exe"
    llama_server = ROOT / "tools" / "llama.cpp" / "llama-server.exe"
    assert arkhos.exists(), f"Missing {arkhos}"
    assert llama_server.exists(), f"Missing {llama_server}"

    pairs = [
        (
            "SmolLM2-135M-Instruct (Q4_0)",
            ROOT / "models" / "SmolLM2-135M-Instruct-q4_0.mvlm",
            ROOT / "models" / "SmolLM2-135M-Instruct-Q4_0.gguf",
            48,
        ),
        (
            "Qwen2.5-0.5B-Instruct (Q4_0)",
            ROOT / "models" / "Qwen2.5-0.5B-Instruct-q4_0.mvlm",
            ROOT / "models" / "qwen2.5-0.5b-instruct-q4_0.gguf",
            32,
        ),
    ]

    all_results: list[dict] = []
    for label, mvlm_path, gguf_path, max_toks in pairs:
        if not mvlm_path.exists() or not gguf_path.exists():
            print(f"Skipping {label}: missing model files")
            continue

        print(f"\n=== {label} (max_tokens={max_toks}, threads=4) ===")
        p1 = free_port()
        r_ark = benchmark_engine(
            "Arkhos (C++17 AVX2)",
            [
                str(arkhos),
                "--serve",
                "--model",
                str(mvlm_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(p1),
                "--kv-cache-mb",
                "64",
                "--kv-block-size",
                "16",
                "--max-seq-len",
                "512",
                "--max-num-seqs",
                "4",
                "--threads",
                "4",
            ],
            mvlm_path,
            p1,
            max_toks,
        )
        all_results.append({"suite": label, **r_ark})

        p2 = free_port()
        r_llama = benchmark_engine(
            "llama.cpp b13604",
            [
                str(llama_server),
                "-m",
                str(gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(p2),
                "-c",
                "2048",
                "-np",
                "4",
                "-t",
                "4",
            ],
            gguf_path,
            p2,
            max_toks,
        )
        all_results.append({"suite": label, **r_llama})

        print(
            f"{'Engine':<22} {'SizeMB':>7} {'Start(ms)':>10} {'PeakRSS':>9} "
            f"{'C1 TTFT':>9} {'C1 Dec t/s':>11} {'C2 TTFT':>9} {'C2 Agg t/s':>11}"
        )
        print("-" * 96)
        for r in (r_ark, r_llama):
            print(
                f"{r['engine']:<22} {r['size_mb']:>7.1f} {r['startup_ms']:>10.0f} "
                f"{r['peak_rss_mb']:>8.1f}M {r['c1_ttft_ms']:>8.1f}ms {r['c1_decode_tps']:>11.2f} "
                f"{r['c2_ttft_ms']:>8.1f}ms {r['c2_agg_tps']:>11.2f}"
            )

    print("\nJSON_SUMMARY=" + json.dumps(all_results))


if __name__ == "__main__":
    main()
