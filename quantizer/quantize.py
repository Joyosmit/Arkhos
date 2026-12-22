"""Streaming offline quantizer: HuggingFace safetensors -> Arkhos .mvlm binary."""

from __future__ import annotations

import argparse
import gc
import json
import struct
import time
import tracemalloc
from pathlib import Path
from typing import Iterator

import ml_dtypes  # noqa: F401 - registers bfloat16 with NumPy
import numpy as np

from quantizer.export_tokenizer import export_tokenizer_blob
from quantizer.format_spec import (
    DEFAULT_BLOCK_SIZE,
    DTYPE_FP32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    FLAG_HAS_QKV_BIAS,
    FLAG_TIE_WORD_EMBEDDINGS,
    HEADER_SIZE,
    MVLM_ALIGNMENT,
    TENSOR_ENTRY_SIZE,
    MvlmHeader,
    TensorEntry,
    align_up,
)

# Safetensors dtype string -> (numpy dtype, itemsize)
_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),  # decoded via bit-shift to float32 (zero torch dep)
    "F64": (np.dtype("<f8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
}


def bfloat16_uint16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian uint16 BF16 bits to float32."""
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def quantize_q8_0(tensor: np.ndarray, block_size: int = DEFAULT_BLOCK_SIZE) -> bytes:
    """Symmetric per-block INT8 quantization (float32 scale + 32 int8 values per block)."""
    flat = np.ascontiguousarray(tensor, dtype=np.float32).ravel()
    num_elements = flat.size
    rem = num_elements % block_size
    if rem != 0:
        flat = np.pad(flat, (0, block_size - rem), mode="constant", constant_values=0.0)

    blocks = flat.reshape(-1, block_size)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = (max_abs / 127.0).astype(np.float32)
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    inv_scales = np.where(scales > 0.0, 1.0 / safe_scales, 0.0).astype(np.float32)
    quants = np.clip(np.rint(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    packed_dtype = np.dtype([("scale", "<f4"), ("quants", "i1", (block_size,))])
    packed = np.empty(blocks.shape[0], dtype=packed_dtype)
    packed["scale"] = scales
    packed["quants"] = quants
    return packed.tobytes()


def dequantize_q8_0(
    raw: bytes, num_elements: int, block_size: int = DEFAULT_BLOCK_SIZE
) -> np.ndarray:
    """Dequantize Q8_0 bytes back to a 1D float32 array of length num_elements."""
    packed_dtype = np.dtype([("scale", "<f4"), ("quants", "i1", (block_size,))])
    packed = np.frombuffer(raw, dtype=packed_dtype)
    values = packed["quants"].astype(np.float32) * packed["scale"][:, None]
    return values.ravel()[:num_elements].copy()


def quantize_q4_0(tensor: np.ndarray, block_size: int = DEFAULT_BLOCK_SIZE) -> bytes:
    """Symmetric per-block INT4 quantization (float32 scale + 16 packed bytes per 32 weights).

    Uses split-half nibble packing for fast AVX2 unpacking:
      low nibble  (byte[j] & 0x0F) -> element j      (j in 0..15)
      high nibble (byte[j] >> 4)   -> element j + 16 (j in 0..15)
    Each stored nibble is unsigned in [0, 15] representing signed value (nibble - 8) in [-8, 7].
    """
    half = block_size // 2
    flat = np.ascontiguousarray(tensor, dtype=np.float32).ravel()
    num_elements = flat.size
    rem = num_elements % block_size
    if rem != 0:
        flat = np.pad(flat, (0, block_size - rem), mode="constant", constant_values=0.0)

    blocks = flat.reshape(-1, block_size)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = (max_abs / 7.0).astype(np.float32)
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    inv_scales = np.where(scales > 0.0, 1.0 / safe_scales, 0.0).astype(np.float32)

    q_signed = np.clip(np.rint(blocks * inv_scales[:, None]), -8, 7).astype(np.int16)
    q_unsigned = (q_signed + 8).astype(np.uint8)  # [0, 15]
    packed_bytes = (q_unsigned[:, :half] | (q_unsigned[:, half:] << np.uint8(4))).astype(np.uint8)

    packed_dtype = np.dtype([("scale", "<f4"), ("quants", "u1", (half,))])
    packed = np.empty(blocks.shape[0], dtype=packed_dtype)
    packed["scale"] = scales
    packed["quants"] = packed_bytes
    return packed.tobytes()


def dequantize_q4_0(
    raw: bytes, num_elements: int, block_size: int = DEFAULT_BLOCK_SIZE
) -> np.ndarray:
    """Dequantize Q4_0 bytes back to a 1D float32 array of length num_elements."""
    half = block_size // 2
    packed_dtype = np.dtype([("scale", "<f4"), ("quants", "u1", (half,))])
    packed = np.frombuffer(raw, dtype=packed_dtype)
    q_bytes = packed["quants"]
    lo = (q_bytes & np.uint8(0x0F)).astype(np.int16) - 8
    hi = ((q_bytes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16) - 8
    q_signed = np.concatenate([lo, hi], axis=1).astype(np.float32)
    values = q_signed * packed["scale"][:, None]
    return values.ravel()[:num_elements].copy()


def _read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Read only the JSON header of a .safetensors file (returns header_dict, data_start_offset)."""
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header_bytes = f.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + header_len


def list_safetensors_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx.get("weight_map", {})
        unique_files = sorted(set(weight_map.values()))
        return [model_dir / name for name in unique_files]

    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]

    found = sorted(model_dir.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return found


def iter_safetensors_tensors(
    model_dir: Path,
) -> Iterator[tuple[str, tuple[int, ...], np.ndarray]]:
    """Stream one tensor at a time from safetensors file(s) as float32 NumPy arrays."""
    files = list_safetensors_files(model_dir)
    # Build sorted index of (tensor_name, file_path, meta, data_start)
    entries: list[tuple[str, Path, dict, int]] = []
    for sf_path in files:
        header, data_start = _read_safetensors_header(sf_path)
        for name, meta in header.items():
            entries.append((name, sf_path, meta, data_start))
    entries.sort(key=lambda item: item[0])

    # Keep open file handle per shard only while reading it
    for name, sf_path, meta, data_start in entries:
        dtype_str = meta["dtype"]
        if dtype_str not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name}")
        np_dtype, _ = _SAFETENSORS_DTYPES[dtype_str]
        shape = tuple(int(d) for d in meta["shape"])
        start_off, end_off = meta["data_offsets"]
        nbytes = end_off - start_off

        with sf_path.open("rb") as f:
            f.seek(data_start + start_off)
            raw = f.read(nbytes)

        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        if dtype_str == "BF16":
            f32 = bfloat16_uint16_to_float32(arr)
        elif dtype_str == "F32":
            f32 = arr
        else:
            f32 = arr.astype(np.float32)

        yield name, shape, f32
        del raw, arr, f32


def _should_quantize_tensor(name: str, shape: tuple[int, ...], quant_mode: str) -> bool:
    if quant_mode == "fp32":
        return False
    # Keep 1D tensors (RMSNorm weights, biases) in FP32 for numerical stability
    if len(shape) < 2:
        return False
    if "norm" in name or name.endswith(".bias"):
        return False
    return True


def quantize_model(
    model_dir: Path,
    output_path: Path,
    quant: str = "q8_0",
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict:
    """Stream-quantize a HuggingFace Llama-family checkpoint into a single .mvlm file."""
    quant = quant.lower()
    if quant not in ("q8_0", "q4_0", "fp32"):
        raise ValueError(f"Unsupported quant mode: {quant!r} (expected 'q8_0', 'q4_0', or 'fp32')")

    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Count tensors first (header-only scan, negligible RAM)
    all_names: list[str] = []
    for sf_path in list_safetensors_files(model_dir):
        hdr, _ = _read_safetensors_header(sf_path)
        all_names.extend(hdr.keys())
    num_tensors = len(all_names)
    if num_tensors == 0:
        raise ValueError("No tensors found in safetensors files")

    has_qkv_bias = any(
        n.endswith(("q_proj.bias", "k_proj.bias", "v_proj.bias")) for n in all_names
    )
    tie_embeddings = bool(cfg.get("tie_word_embeddings", False)) or (
        "lm_head.weight" not in all_names
    )

    flags = 0
    if tie_embeddings:
        flags |= FLAG_TIE_WORD_EMBEDDINGS
    if has_qkv_bias:
        flags |= FLAG_HAS_QKV_BIAS

    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
    max_seq_len = int(cfg.get("max_position_embeddings", 2048))

    quant_type_id = {"fp32": DTYPE_FP32, "q8_0": DTYPE_Q8_0, "q4_0": DTYPE_Q4_0}[quant]

    header = MvlmHeader(
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_hidden_layers"]),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=int(cfg["intermediate_size"]),
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        quant_type=quant_type_id,
        block_size=block_size,
        flags=flags,
        num_tensors=num_tensors,
        tensor_table_offset=HEADER_SIZE,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tracemalloc.start()
    t0 = time.perf_counter()

    entries: list[TensorEntry] = []
    with output_path.open("wb") as out:
        # Reserve space for header + tensor directory
        out.write(b"\x00" * HEADER_SIZE)
        out.write(b"\x00" * (num_tensors * TENSOR_ENTRY_SIZE))

        for name, shape, f32 in iter_safetensors_tensors(model_dir):
            cur = out.tell()
            aligned = align_up(cur, MVLM_ALIGNMENT)
            if aligned > cur:
                out.write(b"\x00" * (aligned - cur))

            if _should_quantize_tensor(name, shape, quant):
                if quant == "q4_0":
                    blob = quantize_q4_0(f32, block_size=block_size)
                    dtype_id = DTYPE_Q4_0
                else:
                    blob = quantize_q8_0(f32, block_size=block_size)
                    dtype_id = DTYPE_Q8_0
            else:
                blob = np.ascontiguousarray(f32, dtype=np.float32).tobytes()
                dtype_id = DTYPE_FP32

            num_elements = int(f32.size)
            out.write(blob)
            entries.append(
                TensorEntry(
                    name=name,
                    dtype=dtype_id,
                    shape=shape,
                    offset=aligned,
                    nbytes=len(blob),
                    num_elements=num_elements,
                )
            )
            del f32, blob
            gc.collect()

        # Optional compact tokenizer blob
        tok_path = model_dir / "tokenizer.json"
        if tok_path.exists():
            tok_blob = export_tokenizer_blob(model_dir)
            cur = out.tell()
            tok_offset = align_up(cur, MVLM_ALIGNMENT)
            if tok_offset > cur:
                out.write(b"\x00" * (tok_offset - cur))
            out.write(tok_blob)
            header.tokenizer_offset = tok_offset
            header.tokenizer_size = len(tok_blob)

        total_size = out.tell()
        header.total_file_size = total_size

        # Seek back and write finalized header + tensor directory
        out.seek(0)
        out.write(header.pack())
        for entry in entries:
            out.write(entry.pack())

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "output_path": str(output_path),
        "num_tensors": len(entries),
        "total_bytes": header.total_file_size,
        "tokenizer_bytes": header.tokenizer_size,
        "elapsed_sec": elapsed,
        "peak_py_mb": peak_bytes / (1024 * 1024),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-quantize a HuggingFace safetensors model into Arkhos .mvlm format."
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="HF checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="Output .mvlm file path")
    parser.add_argument("--quant", choices=["q8_0", "q4_0", "fp32"], default="q8_0")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    args = parser.parse_args()

    stats = quantize_model(
        model_dir=args.model_dir,
        output_path=args.output,
        quant=args.quant,
        block_size=args.block_size,
    )
    size_mb = stats["total_bytes"] / (1024 * 1024)
    print(
        f"Quantized {stats['num_tensors']} tensors -> {stats['output_path']} "
        f"({size_mb:.2f} MB, tokenizer={stats['tokenizer_bytes']} B, "
        f"time={stats['elapsed_sec']:.2f}s, peak_py_ram={stats['peak_py_mb']:.1f} MB)"
    )


if __name__ == "__main__":
    main()
