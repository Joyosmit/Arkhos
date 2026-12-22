import asyncio
import json
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, proc: subprocess.Popen, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Server exited prematurely ({proc.returncode}): {stderr}")
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"Server at {base_url} did not become healthy in {timeout}s")


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_openai_server_endpoints_streaming_and_continuous_batching() -> None:
    model_path = ROOT / "models" / "SmolLM2-135M-Instruct-q4_0.mvlm"
    if not model_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q4_0.mvlm not present")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    exe = find_arkhos_binary()
    proc = subprocess.Popen(
        [
            str(exe),
            "--serve",
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--kv-cache-mb",
            "32",
            "--kv-block-size",
            "8",
            "--max-num-seqs",
            "4",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        _wait_for_health(base_url, proc)

        # 1. Malformed request returns HTTP 400
        r_bad = httpx.post(f"{base_url}/v1/completions", content="{bad json", timeout=5.0)
        assert r_bad.status_code == 400
        assert "error" in r_bad.json()

        # 2. Blocking /v1/chat/completions
        r_chat = httpx.post(
            f"{base_url}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "max_tokens": 20,
                "temperature": 0.0,
            },
            timeout=30.0,
        )
        assert r_chat.status_code == 200
        data = r_chat.json()
        assert data["object"] == "chat.completion"
        assert "Paris" in data["choices"][0]["message"]["content"]
        assert data["choices"][0]["finish_reason"] in ("stop", "length")
        assert data["usage"]["completion_tokens"] > 0

        # 3. SSE streaming /v1/completions
        streamed_chunks: list[str] = []
        saw_done = False
        with httpx.stream(
            "POST",
            f"{base_url}/v1/completions",
            json={
                "prompt": "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": True,
            },
            timeout=30.0,
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(payload)
                assert obj["object"] == "text_completion"
                streamed_chunks.append(obj["choices"][0]["text"])
        assert saw_done
        assert len("".join(streamed_chunks)) > 0

        # 4. Concurrent batching: 4 simultaneous requests of different lengths + shared system prompt
        shared_sys = (
            "You are a concise geography assistant who always answers accurately in one short sentence."
        )

        async def run_concurrent() -> list[tuple[str, float, str]]:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async def send(label: str, user_q: str, max_toks: int) -> tuple[str, float, str]:
                    t0 = time.perf_counter()
                    r = await client.post(
                        f"{base_url}/v1/chat/completions",
                        json={
                            "messages": [
                                {"role": "system", "content": shared_sys},
                                {"role": "user", "content": user_q},
                            ],
                            "max_tokens": max_toks,
                            "temperature": 0.0,
                        },
                    )
                    assert r.status_code == 200
                    elapsed = time.perf_counter() - t0
                    return label, elapsed, r.json()["choices"][0]["message"]["content"]

                return list(
                    await asyncio.gather(
                        send("long_1", "Explain the geography of Europe.", 24),
                        send("short_1", "What is the capital of Japan?", 4),
                        send("long_2", "Explain the geography of Asia.", 24),
                        send("short_2", "What is the capital of Italy?", 6),
                    )
                )

        results = asyncio.run(run_concurrent())
        by_label = {label: (elapsed, text) for label, elapsed, text in results}
        assert all(len(text) > 0 for _, (_, text) in by_label.items())
        # Short request finishes before the slowest long request (iteration-level retirement)
        assert by_label["short_1"][0] < max(by_label["long_1"][0], by_label["long_2"][0])

        # 5. Verify /metrics shows clean drain, zero leaked blocks, and prefix cache hits
        m = httpx.get(f"{base_url}/metrics", timeout=5.0).json()
        assert m["active_requests"] == 0
        assert m["waiting_requests"] == 0
        assert m["kv_blocks_active"] == 0
        assert m["completed_requests"] >= 6
        assert m["prefix_cache_hits"] > 0
    finally:
        _stop_server(proc)


def test_server_preemption_under_tight_kv_budget() -> None:
    model_path = ROOT / "models" / "SmolLM2-135M-Instruct-q4_0.mvlm"
    if not model_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q4_0.mvlm not present")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    exe = find_arkhos_binary()
    # SmolLM2-135M with block_size=8: 2 * 30 * 3 * 8 * 64 * 4 = 368,640 B (~0.35 MB/block)
    # 2.5 MB -> ~7 blocks total -> 3 concurrent requests of ~20+ tokens trigger preemption & resume
    proc = subprocess.Popen(
        [
            str(exe),
            "--serve",
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--kv-cache-mb",
            "2.5",
            "--kv-block-size",
            "8",
            "--max-num-seqs",
            "4",
            "--no-prefix-cache",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        _wait_for_health(base_url, proc)

        async def fire_three() -> list[int]:
            async with httpx.AsyncClient(timeout=60.0) as client:
                tasks = [
                    client.post(
                        f"{base_url}/v1/completions",
                        json={
                            "prompt": f"Count carefully from {i} upwards: ",
                            "max_tokens": 16,
                            "temperature": 0.0,
                        },
                    )
                    for i in range(3)
                ]
                resps = await asyncio.gather(*tasks)
                return [r.status_code for r in resps]

        statuses = asyncio.run(fire_three())
        assert statuses == [200, 200, 200]

        m = httpx.get(f"{base_url}/metrics", timeout=5.0).json()
        assert m["active_requests"] == 0
        assert m["waiting_requests"] == 0
        assert m["kv_blocks_active"] == 0
        assert m["completed_requests"] == 3
        assert m["preemptions"] >= 1
    finally:
        _stop_server(proc)
