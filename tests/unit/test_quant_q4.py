import numpy as np

from quantizer.format_spec import Q4_0_BLOCK_BYTES
from quantizer.quantize import dequantize_q4_0, quantize_q4_0, quantize_q8_0
from quantizer.verify_quant import cosine_similarity


def test_q4_0_roundtrip_random_normal() -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((64, 128)).astype(np.float32) * 0.05
    raw_q4 = quantize_q4_0(x, block_size=32)
    raw_q8 = quantize_q8_0(x, block_size=32)
    assert len(raw_q4) == (x.size // 32) * Q4_0_BLOCK_BYTES
    assert len(raw_q4) < len(raw_q8) * 0.6  # 20/36 = 55.6%

    deq = dequantize_q4_0(raw_q4, x.size, block_size=32).reshape(x.shape)
    assert cosine_similarity(x, deq) > 0.99


def test_q4_0_exact_nibble_boundaries_and_layout() -> None:
    # Exact representable integer values with scale = 1.0:
    # elements 0..15 in low nibbles, elements 16..31 in high nibbles
    arr = np.zeros(32, dtype=np.float32)
    arr[0] = -8.0
    arr[1] = 7.0
    arr[2] = 0.0
    arr[15] = -3.0
    arr[16] = 7.0
    arr[17] = -8.0
    arr[31] = 4.0

    # Note: max_abs = 8.0 -> scale = 8/7; test exact [-7..7] with scale = 1.0
    arr2 = np.zeros(32, dtype=np.float32)
    arr2[0] = -7.0
    arr2[1] = 7.0
    arr2[15] = -3.0
    arr2[16] = 5.0
    arr2[31] = -6.0
    raw = quantize_q4_0(arr2, block_size=32)
    assert len(raw) == 20
    deq = dequantize_q4_0(raw, 32, block_size=32)
    np.testing.assert_allclose(deq, arr2, atol=1e-5)

    # Verify split-half nibble packing directly:
    # byte[0] low nibble = arr2[0] + 8 = 1, high nibble = arr2[16] + 8 = 13
    byte0 = raw[4]  # after 4-byte float32 scale
    assert (byte0 & 0x0F) == 1
    assert ((byte0 >> 4) & 0x0F) == 13


def test_q4_0_edge_cases() -> None:
    # All zeros
    zeros = np.zeros(64, dtype=np.float32)
    deq_z = dequantize_q4_0(quantize_q4_0(zeros), zeros.size)
    assert np.all(deq_z == 0.0)

    # Non-multiple of 32 (37 elements)
    arr = np.linspace(-1.0, 1.0, 37, dtype=np.float32)
    raw = quantize_q4_0(arr)
    assert len(raw) == 2 * 20
    deq = dequantize_q4_0(raw, arr.size)
    assert deq.shape == (37,)
    assert cosine_similarity(arr, deq) > 0.99
