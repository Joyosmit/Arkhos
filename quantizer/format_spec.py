"""Shared binary format specification for Arkhos .mvlm files and compact tokenizer blobs."""

from __future__ import annotations

import struct
from dataclasses import dataclass

MVLM_MAGIC = b"MVLM"
MVLM_VERSION = 1
MVLM_ALIGNMENT = 64

MTOK_MAGIC = b"MTOK"
MTOK_VERSION = 1

# Quantization / tensor dtypes
DTYPE_FP32 = 0
DTYPE_Q8_0 = 1
DTYPE_Q4_0 = 2

DTYPE_NAMES = {
    DTYPE_FP32: "FP32",
    DTYPE_Q8_0: "Q8_0",
    DTYPE_Q4_0: "Q4_0",
}

# Header flags
FLAG_TIE_WORD_EMBEDDINGS = 1 << 0
FLAG_HAS_QKV_BIAS = 1 << 1

# Tokenizer types
TOK_TYPE_BYTE_LEVEL_BPE = 0
TOK_TYPE_SENTENCEPIECE_BPE = 1

# Tokenizer flags
TOK_FLAG_SPLIT_DIGITS = 1 << 0
TOK_FLAG_BYTE_LEVEL_REGEX = 1 << 1

DEFAULT_BLOCK_SIZE = 32
Q8_0_BLOCK_BYTES = 4 + DEFAULT_BLOCK_SIZE  # float32 scale + 32 x int8
Q4_0_BLOCK_BYTES = 4 + DEFAULT_BLOCK_SIZE // 2  # float32 scale + 16 x uint8 (32 x 4-bit nibbles)

# Header: 256 bytes little-endian
# magic(4s), version, vocab_size, hidden_size, num_layers, num_heads, num_kv_heads,
# intermediate_size, max_seq_len (8I), rope_theta, rms_norm_eps (2f),
# quant_type, block_size, flags, num_tensors, reserved0 (5I),
# tensor_table_offset, tokenizer_offset, tokenizer_size, total_file_size (4Q),
# reserved(160s)
HEADER_STRUCT = struct.Struct("<4s8I2f5I4Q160s")
HEADER_SIZE = HEADER_STRUCT.size
assert HEADER_SIZE == 256

# TensorEntry: 128 bytes little-endian
# name(64s), dtype, ndim (2I), shape[4], offset, nbytes, num_elements (7Q)
TENSOR_ENTRY_STRUCT = struct.Struct("<64s2I7Q")
TENSOR_ENTRY_SIZE = TENSOR_ENTRY_STRUCT.size
assert TENSOR_ENTRY_SIZE == 128

# TokenizerHeader: 40 bytes little-endian
# magic(4s), version, tokenizer_type, vocab_size, num_merges (4I),
# bos_id, eos_id, pad_id, eot_id (4i), flags (I)
TOK_HEADER_STRUCT = struct.Struct("<4s4I4iI")
TOK_HEADER_SIZE = TOK_HEADER_STRUCT.size
assert TOK_HEADER_SIZE == 40

TOK_MERGE_STRUCT = struct.Struct("<3I")


def align_up(value: int, alignment: int = MVLM_ALIGNMENT) -> int:
    """Round value up to the nearest multiple of alignment."""
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


@dataclass
class MvlmHeader:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    max_seq_len: int
    rope_theta: float
    rms_norm_eps: float
    quant_type: int = DTYPE_Q8_0
    block_size: int = DEFAULT_BLOCK_SIZE
    flags: int = 0
    num_tensors: int = 0
    tensor_table_offset: int = HEADER_SIZE
    tokenizer_offset: int = 0
    tokenizer_size: int = 0
    total_file_size: int = 0
    version: int = MVLM_VERSION

    def pack(self) -> bytes:
        return HEADER_STRUCT.pack(
            MVLM_MAGIC,
            self.version,
            self.vocab_size,
            self.hidden_size,
            self.num_layers,
            self.num_heads,
            self.num_kv_heads,
            self.intermediate_size,
            self.max_seq_len,
            float(self.rope_theta),
            float(self.rms_norm_eps),
            self.quant_type,
            self.block_size,
            self.flags,
            self.num_tensors,
            0,  # reserved0
            self.tensor_table_offset,
            self.tokenizer_offset,
            self.tokenizer_size,
            self.total_file_size,
            b"\x00" * 160,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "MvlmHeader":
        if len(data) < HEADER_SIZE:
            raise ValueError(f"Header too short: {len(data)} < {HEADER_SIZE}")
        fields = HEADER_STRUCT.unpack_from(data, 0)
        magic = fields[0]
        if magic != MVLM_MAGIC:
            raise ValueError(f"Invalid MVLM magic: {magic!r}")
        version = fields[1]
        if version != MVLM_VERSION:
            raise ValueError(f"Unsupported MVLM version: {version}")
        return cls(
            version=version,
            vocab_size=fields[2],
            hidden_size=fields[3],
            num_layers=fields[4],
            num_heads=fields[5],
            num_kv_heads=fields[6],
            intermediate_size=fields[7],
            max_seq_len=fields[8],
            rope_theta=fields[9],
            rms_norm_eps=fields[10],
            quant_type=fields[11],
            block_size=fields[12],
            flags=fields[13],
            num_tensors=fields[14],
            tensor_table_offset=fields[16],
            tokenizer_offset=fields[17],
            tokenizer_size=fields[18],
            total_file_size=fields[19],
        )


@dataclass
class TensorEntry:
    name: str
    dtype: int
    shape: tuple[int, ...]
    offset: int
    nbytes: int
    num_elements: int

    def pack(self) -> bytes:
        raw_name = self.name.encode("ascii")
        if len(raw_name) >= 64:
            raise ValueError(f"Tensor name exceeds 63 ASCII bytes: {self.name}")
        padded_name = raw_name + b"\x00" * (64 - len(raw_name))
        ndim = len(self.shape)
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Tensor ndim must be in [1, 4], got {ndim} for {self.name}")
        shape4 = list(self.shape) + [0] * (4 - ndim)
        return TENSOR_ENTRY_STRUCT.pack(
            padded_name,
            self.dtype,
            ndim,
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            self.offset,
            self.nbytes,
            self.num_elements,
        )

    @classmethod
    def unpack(cls, data: bytes, offset: int = 0) -> "TensorEntry":
        fields = TENSOR_ENTRY_STRUCT.unpack_from(data, offset)
        raw_name: bytes = fields[0]
        name = raw_name.split(b"\x00", 1)[0].decode("ascii")
        dtype = fields[1]
        ndim = fields[2]
        shape = tuple(fields[3 : 3 + ndim])
        return cls(
            name=name,
            dtype=dtype,
            shape=shape,
            offset=fields[7],
            nbytes=fields[8],
            num_elements=fields[9],
        )
