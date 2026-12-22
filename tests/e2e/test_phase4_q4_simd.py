import re
import subprocess
import sys
from pathlib import Path

import pytest

from quantizer.quantize import quantize_model
from tests.e2e.test_phase2_inference import _create_synthetic_llama

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def _extract_ids(stderr: str) -> list[int]:
    lines = [ln for ln in stderr.splitlines() if ln.startswith("generated_ids=")]
    assert lines, f"Missing generated_ids in stderr:\n{stderr}"
    raw = lines[0].split("=", 1)[1]
    return [int(x) for x in raw.split(",") if x]


def _extract_decode_tok_s(stderr: str) -> float:
    m = re.search(r"decode_tok_s=([0-9.]+)", stderr)
    assert m, f"Missing decode_tok_s in stderr:\n{stderr}"
    return float(m.group(1))


def test_synthetic_q4_0_quantize_inspect_and_simd_parity(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_llama"
    q4_mvlm = tmp_path / "tiny_llama_q4_0.mvlm"
    _create_synthetic_llama(model_dir)
    quantize_model(model_dir, q4_mvlm, quant="q4_0")

    v_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.verify_quant",
            "--model-dir",
            str(model_dir),
            "--mvlm",
            str(q4_mvlm),
            "--min-cosine",
            "0.985",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "status=PASS" in v_proc.stdout

    exe = find_arkhos_binary()
    i_proc = subprocess.run([str(exe), "--inspect", str(q4_mvlm)], capture_output=True, text=True, check=True)
    assert "MVLM v1 | quant=Q4_0 | block_size=32" in i_proc.stdout

    base = [
        str(exe),
        "--cli",
        "--model",
        str(q4_mvlm),
        "--prompt",
        "abc",
        "--max-tokens",
        "8",
        "--temp",
        "0.0",
        "--dump-tokens",
    ]
    r_scalar = subprocess.run(base + ["--backend", "scalar"], capture_output=True, text=True, check=True)
    r_simd = subprocess.run(base + ["--backend", "simd"], capture_output=True, text=True, check=True)
    assert _extract_ids(r_simd.stderr) == _extract_ids(r_scalar.stderr)


def test_smollm2_q4_0_and_simd_speedup() -> None:
    model_dir = ROOT / "models" / "SmolLM2-135M-Instruct"
    q8_mvlm = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    q4_mvlm = ROOT / "models" / "SmolLM2-135M-Instruct-q4_0.mvlm"
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("SmolLM2-135M-Instruct not downloaded")

    if not q4_mvlm.exists():
        quantize_model(model_dir, q4_mvlm, quant="q4_0")

    # Verify Q4_0 file size is ~55% of Q8_0
    if q8_mvlm.exists():
        ratio = q4_mvlm.stat().st_size / q8_mvlm.stat().st_size
        assert 0.50 < ratio < 0.62, f"Unexpected Q4/Q8 size ratio: {ratio:.3f}"

    # Verify Q4_0 cosine similarity
    v_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.verify_quant",
            "--model-dir",
            str(model_dir),
            "--mvlm",
            str(q4_mvlm),
            "--min-cosine",
            "0.985",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "status=PASS" in v_proc.stdout

    exe = find_arkhos_binary()
    prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"

    # Scalar vs SIMD parity + speedup on Q4_0
    base = [
        str(exe),
        "--cli",
        "--model",
        str(q4_mvlm),
        "--prompt",
        prompt,
        "--max-tokens",
        "16",
        "--temp",
        "0.0",
        "--dump-tokens",
    ]
    r_scalar = subprocess.run(base + ["--backend", "scalar"], capture_output=True, text=True, check=True)
    r_simd = subprocess.run(base + ["--backend", "simd"], capture_output=True, text=True, check=True)

    assert _extract_ids(r_simd.stderr) == _extract_ids(r_scalar.stderr)
    assert "Paris" in r_simd.stdout, f"Unexpected Q4_0 output: {r_simd.stdout!r}"

    tps_scalar = _extract_decode_tok_s(r_scalar.stderr)
    tps_simd = _extract_decode_tok_s(r_simd.stderr)
    assert tps_simd > tps_scalar, f"Expected SIMD ({tps_simd:.2f}) > Scalar ({tps_scalar:.2f}) tok/s"
