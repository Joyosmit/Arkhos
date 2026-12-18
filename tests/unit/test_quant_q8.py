import numpy as np
import pytest

from quantizer.export_tokenizer import (
    CompactTokenizer,
    pack_tokenizer_blob,
    unpack_tokenizer_blob,
)
from quantizer.format_spec import (
    DTYPE_Q8_0,
    FLAG_TIE_WORD_EMBEDDINGS,
    HEADER_SIZE,
    MVLM_ALIGNMENT,
    TENSOR_ENTRY_SIZE,
    TOK_TYPE_BYTE_LEVEL_BPE,
    MvlmHeader,
    TensorEntry,
    align_up,
)
from quantizer.quantize import bfloat16_uint16_to_float32, dequantize_q8_0, quantize_q8_0
from quantizer.verify_quant import cosine_similarity


def test_q8_0_roundtrip_random_normal() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((64, 128)).astype(np.float32) * 0.05
    raw = quantize_q8_0(x, block_size=32)
    assert len(raw) == (x.size // 32) * 36
    deq = dequantize_q8_0(raw, x.size, block_size=32).reshape(x.shape)
    assert cosine_similarity(x, deq) > 0.9999


def test_q8_0_edge_cases() -> None:
    # All zeros
    zeros = np.zeros(64, dtype=np.float32)
    deq_z = dequantize_q8_0(quantize_q8_0(zeros), zeros.size)
    assert np.all(deq_z == 0.0)

    # Non-multiple of 32 (37 elements) + large outlier
    arr = np.linspace(-1.0, 1.0, 37, dtype=np.float32)
    arr[5] = 12.7
    raw = quantize_q8_0(arr)
    assert len(raw) == 2 * 36  # 2 padded blocks
    deq = dequantize_q8_0(raw, arr.size)
    assert deq.shape == (37,)
    assert np.isclose(deq[5], 12.7, atol=1e-4)
    assert cosine_similarity(arr, deq) > 0.999


def test_bf16_conversion() -> None:
    vals = np.array([0.0, 1.0, -2.5, 3.140625, -128.0], dtype=np.float32)
    u32 = vals.view(np.uint32)
    bf16_u16 = (u32 >> np.uint32(16)).astype(np.uint16)
    recovered = bfloat16_uint16_to_float32(bf16_u16)
    np.testing.assert_allclose(recovered, vals, rtol=1e-2, atol=1e-5)


def test_header_and_tensor_entry_pack_unpack() -> None:
    hdr = MvlmHeader(
        vocab_size=32000,
        hidden_size=576,
        num_layers=30,
        num_heads=9,
        num_kv_heads=3,
        intermediate_size=1536,
        max_seq_len=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        quant_type=DTYPE_Q8_0,
        block_size=32,
        flags=FLAG_TIE_WORD_EMBEDDINGS,
        num_tensors=272,
        tensor_table_offset=HEADER_SIZE,
        tokenizer_offset=1024,
        tokenizer_size=512,
        total_file_size=1536,
    )
    packed = hdr.pack()
    assert len(packed) == HEADER_SIZE == 256
    unpacked = MvlmHeader.unpack(packed)
    assert unpacked.rms_norm_eps == pytest.approx(hdr.rms_norm_eps, rel=1e-6)
    assert unpacked.rope_theta == pytest.approx(hdr.rope_theta, rel=1e-6)
    unpacked.rms_norm_eps = hdr.rms_norm_eps
    unpacked.rope_theta = hdr.rope_theta
    assert unpacked == hdr

    entry = TensorEntry(
        name="model.layers.0.self_attn.q_proj.weight",
        dtype=DTYPE_Q8_0,
        shape=(576, 576),
        offset=align_up(500, MVLM_ALIGNMENT),
        nbytes=373248,
        num_elements=576 * 576,
    )
    assert entry.offset % 64 == 0
    epacked = entry.pack()
    assert len(epacked) == TENSOR_ENTRY_SIZE == 128
    assert TensorEntry.unpack(epacked) == entry


def test_tokenizer_blob_roundtrip() -> None:
    tok = CompactTokenizer(
        tokenizer_type=TOK_TYPE_BYTE_LEVEL_BPE,
        vocab=[b"<bos>", b"<eos>", b"h", b"e", b"l", b"o", b"he", b"hel", b"hello"],
        merges=[(2, 3, 6), (6, 4, 7)],
        bos_id=0,
        eos_id=1,
        pad_id=-1,
        eot_id=1,
    )
    blob = pack_tokenizer_blob(tok)
    unpacked = unpack_tokenizer_blob(blob)
    assert unpacked == tok


def test_invalid_header_magic_raises() -> None:
    with pytest.raises(ValueError, match="Invalid MVLM magic"):
        MvlmHeader.unpack(b"BAD!" + b"\x00" * 252)
