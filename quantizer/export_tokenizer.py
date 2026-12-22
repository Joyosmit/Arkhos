"""Export HuggingFace tokenizer.json into Arkhos compact binary MTOK blob."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quantizer.format_spec import (
    MTOK_MAGIC,
    MTOK_VERSION,
    TOK_FLAG_BYTE_LEVEL_REGEX,
    TOK_FLAG_SPLIT_DIGITS,
    TOK_HEADER_SIZE,
    TOK_HEADER_STRUCT,
    TOK_MERGE_STRUCT,
    TOK_TYPE_BYTE_LEVEL_BPE,
    TOK_TYPE_SENTENCEPIECE_BPE,
)


@dataclass
class CompactTokenizer:
    tokenizer_type: int
    vocab: list[bytes]
    merges: list[tuple[int, int, int]]
    bos_id: int = -1
    eos_id: int = -1
    pad_id: int = -1
    eot_id: int = -1
    flags: int = 0


def _detect_tokenizer_type(tok_json: dict[str, Any]) -> int:
    pre = tok_json.get("pre_tokenizer") or {}
    dec = tok_json.get("decoder") or {}
    text = json.dumps({"pre": pre, "dec": dec})
    if "ByteLevel" in text:
        return TOK_TYPE_BYTE_LEVEL_BPE
    if "Metaspace" in text:
        return TOK_TYPE_SENTENCEPIECE_BPE
    return TOK_TYPE_BYTE_LEVEL_BPE


def _detect_tokenizer_flags(tok_json: dict[str, Any]) -> int:
    flags = 0
    pre = tok_json.get("pre_tokenizer") or {}
    pre_str = json.dumps(pre)
    if '"individual_digits": true' in pre_str:
        flags |= TOK_FLAG_SPLIT_DIGITS
    if '"use_regex": true' in pre_str:
        flags |= TOK_FLAG_BYTE_LEVEL_REGEX
    return flags


def _resolve_special_id(val: Any) -> tuple[int, int]:
    """Return (primary_id, secondary_id) from scalar or list config fields."""
    if val is None:
        return -1, -1
    if isinstance(val, list):
        first = int(val[0]) if len(val) >= 1 else -1
        second = int(val[1]) if len(val) >= 2 else -1
        return first, second
    return int(val), -1


def load_hf_tokenizer(model_dir: Path) -> CompactTokenizer:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")

    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    model_section = tok_json.get("model", {})
    raw_vocab: dict[str, int] = dict(model_section.get("vocab", {}))

    # Include added_tokens (special tokens like <|im_start|>, <|im_end|>, <|eot_id|>)
    for entry in tok_json.get("added_tokens", []):
        content = entry.get("content")
        tid = entry.get("id")
        if content is not None and tid is not None:
            raw_vocab[content] = int(tid)

    if not raw_vocab:
        raise ValueError("Tokenizer vocabulary is empty")

    max_id = max(raw_vocab.values())
    vocab_bytes: list[bytes] = [b""] * (max_id + 1)
    for token_str, tid in raw_vocab.items():
        if 0 <= tid <= max_id:
            vocab_bytes[tid] = token_str.encode("utf-8")

    # Parse merges (supports both "a b" string and ["a", "b"] list formats)
    merges: list[tuple[int, int, int]] = []
    for merge in model_section.get("merges", []):
        if isinstance(merge, str):
            parts = merge.split(" ", 1)
            if len(parts) != 2:
                continue
            left_s, right_s = parts[0], parts[1]
        elif isinstance(merge, (list, tuple)) and len(merge) == 2:
            left_s, right_s = str(merge[0]), str(merge[1])
        else:
            continue

        left_id = raw_vocab.get(left_s)
        right_id = raw_vocab.get(right_s)
        merged_id = raw_vocab.get(left_s + right_s)
        if left_id is not None and right_id is not None and merged_id is not None:
            merges.append((left_id, right_id, merged_id))

    bos_id = -1
    eos_id = -1
    pad_id = -1
    eot_id = -1

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        bos_id, _ = _resolve_special_id(cfg.get("bos_token_id"))
        eos_id, eot_id = _resolve_special_id(cfg.get("eos_token_id"))
        pad_id, _ = _resolve_special_id(cfg.get("pad_token_id"))

    # Common chat end-of-turn token fallback
    if eot_id < 0:
        for candidate in ("<|im_end|>", "<|eot_id|>", "</s>"):
            if candidate in raw_vocab:
                eot_id = raw_vocab[candidate]
                break

    return CompactTokenizer(
        tokenizer_type=_detect_tokenizer_type(tok_json),
        vocab=vocab_bytes,
        merges=merges,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        eot_id=eot_id,
        flags=_detect_tokenizer_flags(tok_json),
    )


def pack_tokenizer_blob(tok: CompactTokenizer) -> bytes:
    header = TOK_HEADER_STRUCT.pack(
        MTOK_MAGIC,
        MTOK_VERSION,
        tok.tokenizer_type,
        len(tok.vocab),
        len(tok.merges),
        tok.bos_id,
        tok.eos_id,
        tok.pad_id,
        tok.eot_id,
        tok.flags,
    )
    chunks: list[bytes] = [header]
    len_struct = struct.Struct("<H")
    for token_bytes in tok.vocab:
        if len(token_bytes) > 65535:
            raise ValueError(f"Token byte length exceeds uint16 max: {len(token_bytes)}")
        chunks.append(len_struct.pack(len(token_bytes)))
        chunks.append(token_bytes)

    for left_id, right_id, merged_id in tok.merges:
        chunks.append(TOK_MERGE_STRUCT.pack(left_id, right_id, merged_id))

    return b"".join(chunks)


def unpack_tokenizer_blob(blob: bytes) -> CompactTokenizer:
    if len(blob) < TOK_HEADER_SIZE:
        raise ValueError(f"Tokenizer blob too short: {len(blob)}")
    fields = TOK_HEADER_STRUCT.unpack_from(blob, 0)
    magic, version, tok_type, vocab_size, num_merges, bos_id, eos_id, pad_id, eot_id, flags = fields
    if magic != MTOK_MAGIC:
        raise ValueError(f"Invalid MTOK magic: {magic!r}")
    if version != MTOK_VERSION:
        raise ValueError(f"Unsupported MTOK version: {version}")

    pos = TOK_HEADER_SIZE
    len_struct = struct.Struct("<H")
    vocab: list[bytes] = []
    for _ in range(vocab_size):
        (nbytes,) = len_struct.unpack_from(blob, pos)
        pos += 2
        vocab.append(blob[pos : pos + nbytes])
        pos += nbytes

    merges: list[tuple[int, int, int]] = []
    for _ in range(num_merges):
        merges.append(TOK_MERGE_STRUCT.unpack_from(blob, pos))
        pos += TOK_MERGE_STRUCT.size

    return CompactTokenizer(
        tokenizer_type=tok_type,
        vocab=vocab,
        merges=merges,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        eot_id=eot_id,
        flags=flags,
    )


def export_tokenizer_blob(model_dir: Path) -> bytes:
    """Load HF tokenizer.json from model_dir and return serialized MTOK bytes."""
    return pack_tokenizer_blob(load_hf_tokenizer(model_dir))
