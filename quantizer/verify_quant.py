"""Verify quantization quality of an Arkhos .mvlm file against its source safetensors."""

from __future__ import annotations

import argparse
import gc
import sys
import tracemalloc
from pathlib import Path

import numpy as np

from quantizer.format_spec import (
    DTYPE_FP32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    HEADER_SIZE,
    TENSOR_ENTRY_SIZE,
    MvlmHeader,
    TensorEntry,
)
from quantizer.quantize import dequantize_q4_0, dequantize_q8_0, iter_safetensors_tensors


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    norm_a = float(np.linalg.norm(a64))
    norm_b = float(np.linalg.norm(b64))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / (norm_a * norm_b))


def verify_quantized_model(
    model_dir: Path,
    mvlm_path: Path,
    min_cosine_threshold: float = 0.999,
) -> dict:
    """Stream-verify every tensor in mvlm_path against source safetensors."""
    tracemalloc.start()

    with mvlm_path.open("rb") as f:
        hdr_bytes = f.read(HEADER_SIZE)
        header = MvlmHeader.unpack(hdr_bytes)
        f.seek(header.tensor_table_offset)
        table_bytes = f.read(header.num_tensors * TENSOR_ENTRY_SIZE)

        entries: dict[str, TensorEntry] = {}
        for i in range(header.num_tensors):
            entry = TensorEntry.unpack(table_bytes, i * TENSOR_ENTRY_SIZE)
            entries[entry.name] = entry

        per_tensor: list[dict] = []
        min_cos = 1.0
        worst_tensor = ""
        max_abs_err_overall = 0.0

        for name, shape, ref_f32 in iter_safetensors_tensors(model_dir):
            if name not in entries:
                raise KeyError(f"Tensor {name!r} missing from {mvlm_path}")
            entry = entries[name]
            if entry.shape != shape:
                raise ValueError(f"Shape mismatch for {name}: {entry.shape} != {shape}")

            f.seek(entry.offset)
            raw = f.read(entry.nbytes)

            if entry.dtype == DTYPE_Q8_0:
                deq = dequantize_q8_0(raw, entry.num_elements, block_size=header.block_size)
            elif entry.dtype == DTYPE_Q4_0:
                deq = dequantize_q4_0(raw, entry.num_elements, block_size=header.block_size)
            elif entry.dtype == DTYPE_FP32:
                deq = np.frombuffer(raw, dtype="<f4")
            else:
                raise ValueError(f"Unsupported dtype {entry.dtype} for {name}")

            ref_flat = ref_f32.ravel()
            diff = np.abs(ref_flat - deq)
            mse = float(np.mean(diff * diff))
            max_err = float(np.max(diff)) if diff.size > 0 else 0.0
            cos = cosine_similarity(ref_flat, deq)

            if cos < min_cos:
                min_cos = cos
                worst_tensor = name
            if max_err > max_abs_err_overall:
                max_abs_err_overall = max_err

            per_tensor.append(
                {
                    "name": name,
                    "dtype": entry.dtype,
                    "cosine_sim": cos,
                    "mse": mse,
                    "max_abs_err": max_err,
                }
            )
            del ref_f32, raw, deq, diff
            gc.collect()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    passed = min_cos >= min_cosine_threshold
    return {
        "passed": passed,
        "num_tensors": len(per_tensor),
        "min_cosine_sim": min_cos,
        "worst_tensor": worst_tensor,
        "max_abs_err": max_abs_err_overall,
        "file_size_mb": mvlm_path.stat().st_size / (1024 * 1024),
        "peak_py_mb": peak_bytes / (1024 * 1024),
        "per_tensor": per_tensor,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify .mvlm quantization error vs safetensors.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--mvlm", type=Path, required=True)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    args = parser.parse_args()

    res = verify_quantized_model(args.model_dir, args.mvlm, min_cosine_threshold=args.min_cosine)
    print(
        f"Verified {res['num_tensors']} tensors ({res['file_size_mb']:.2f} MB) | "
        f"min_cosine={res['min_cosine_sim']:.6f} (worst={res['worst_tensor']}) | "
        f"max_abs_err={res['max_abs_err']:.6f} | peak_py_ram={res['peak_py_mb']:.1f} MB | "
        f"status={'PASS' if res['passed'] else 'FAIL'}"
    )
    if not res["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
