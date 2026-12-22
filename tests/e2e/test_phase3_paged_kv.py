import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def _extract_ids(stderr: str, prefix: str = "") -> list[int]:
    key = f"{prefix}generated_ids="
    lines = [ln for ln in stderr.splitlines() if ln.startswith(key)]
    assert lines, f"Missing {key!r} in stderr:\n{stderr}"
    raw = lines[0].split("=", 1)[1]
    return [int(x) for x in raw.split(",") if x]


def _extract_kv_stat(stderr: str, field: str) -> int:
    m = re.search(rf"\[kv\].*\b{field}=(\d+)", stderr)
    assert m, f"Missing [kv] {field} in stderr:\n{stderr}"
    return int(m.group(1))


def test_paged_vs_contiguous_exact_parity_across_block_sizes() -> None:
    mvlm_path = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    if not mvlm_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q8_0.mvlm not present")

    exe = find_arkhos_binary()
    prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"

    base_args = [
        str(exe),
        "--cli",
        "--model",
        str(mvlm_path),
        "--prompt",
        prompt,
        "--max-tokens",
        "12",
        "--temp",
        "0.0",
        "--dump-tokens",
    ]

    p_contig = subprocess.run(base_args + ["--contiguous-kv"], capture_output=True, text=True, check=True)
    ids_contig = _extract_ids(p_contig.stderr)
    assert len(ids_contig) > 0

    for bs in (8, 16):
        p_paged = subprocess.run(
            base_args + ["--kv-block-size", str(bs), "--kv-cache-mb", "32"],
            capture_output=True,
            text=True,
            check=True,
        )
        ids_paged = _extract_ids(p_paged.stderr)
        assert ids_paged == ids_contig, f"Block size {bs} diverged: {ids_paged} != {ids_contig}"
        assert _extract_kv_stat(p_paged.stderr, "active_blocks") == 0


def test_prefix_caching_hit_and_exact_output() -> None:
    mvlm_path = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    if not mvlm_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q8_0.mvlm not present")

    exe = find_arkhos_binary()
    shared_sys = (
        "<|im_start|>system\n"
        "You are a concise geography assistant who answers in one short sentence."
        "<|im_end|>\n<|im_start|>user\n"
    )
    p1 = shared_sys + "What is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
    p2 = shared_sys + "What is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n"

    common = [
        str(exe),
        "--cli",
        "--model",
        str(mvlm_path),
        "--prompt",
        p1,
        "--prompt2",
        p2,
        "--max-tokens",
        "10",
        "--temp",
        "0.0",
        "--kv-block-size",
        "8",
        "--kv-cache-mb",
        "32",
        "--dump-tokens",
    ]

    r_cached = subprocess.run(common, capture_output=True, text=True, check=True)
    r_uncached = subprocess.run(common + ["--no-prefix-cache"], capture_output=True, text=True, check=True)

    assert _extract_ids(r_cached.stderr, "p2_") == _extract_ids(r_uncached.stderr, "p2_")
    assert _extract_kv_stat(r_cached.stderr, "prefix_hits") >= 2
    assert _extract_kv_stat(r_cached.stderr, "active_blocks") == 0
    assert _extract_kv_stat(r_uncached.stderr, "prefix_hits") == 0
    assert _extract_kv_stat(r_uncached.stderr, "active_blocks") == 0


def test_tiny_kv_cache_budget_oom_gracefully() -> None:
    mvlm_path = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    if not mvlm_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q8_0.mvlm not present")

    exe = find_arkhos_binary()
    proc = subprocess.run(
        [
            str(exe),
            "--cli",
            "--model",
            str(mvlm_path),
            "--prompt",
            "Hello world",
            "--max-tokens",
            "4",
            "--kv-cache-mb",
            "0.001",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "KV cache OOM" in proc.stderr
