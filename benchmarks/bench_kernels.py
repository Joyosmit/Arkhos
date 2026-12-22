"""Benchmark scalar vs AVX2/OpenMP SIMD across Q8_0 and Q4_0 .mvlm models."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def run_case(exe: Path, model: Path, backend: str, threads: int, prompt: str, max_tokens: int) -> dict:
    cmd = [
        str(exe),
        "--cli",
        "--model",
        str(model),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0.0",
        "--backend",
        backend,
    ]
    if threads > 0:
        cmd += ["--threads", str(threads)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m_pre = re.search(r"prefill_tok_s=([0-9.]+)", proc.stderr)
    m_dec = re.search(r"decode_tok_s=([0-9.]+)", proc.stderr)
    m_be = re.search(r"backend=([^\s]+)", proc.stderr)
    return {
        "model": model.name,
        "size_mb": model.stat().st_size / (1024 * 1024),
        "backend": m_be.group(1) if m_be else backend,
        "prefill_tok_s": float(m_pre.group(1)) if m_pre else 0.0,
        "decode_tok_s": float(m_dec.group(1)) if m_dec else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Arkhos CPU kernels.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--model", type=Path, default=None, help="Optional extra .mvlm model")
    args = parser.parse_args()

    exe = find_arkhos_binary()
    prompt = "<|im_start|>user\nExplain what a hash table is in two sentences.<|im_end|>\n<|im_start|>assistant\n"

    cases: list[tuple[Path, str]] = []
    q8 = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    q4 = ROOT / "models" / "SmolLM2-135M-Instruct-q4_0.mvlm"
    if q8.exists():
        cases += [(q8, "scalar"), (q8, "simd")]
    if q4.exists():
        cases += [(q4, "scalar"), (q4, "simd")]
    if args.model and args.model.exists():
        cases.append((args.model, "simd"))

    print(f"{'Model':<38} {'Size MB':>8} {'Backend':<15} {'Prefill tok/s':>14} {'Decode tok/s':>13}")
    print("-" * 94)
    for model_path, be in cases:
        r = run_case(exe, model_path, be, args.threads, prompt, args.max_tokens)
        print(
            f"{r['model']:<38} {r['size_mb']:>8.1f} {r['backend']:<15} "
            f"{r['prefill_tok_s']:>14.2f} {r['decode_tok_s']:>13.2f}"
        )


if __name__ == "__main__":
    main()
