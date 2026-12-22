import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer as HFTokenizer

from quantizer.format_spec import DTYPE_FP32, DTYPE_Q8_0, HEADER_SIZE, TENSOR_ENTRY_SIZE, MvlmHeader, TensorEntry
from quantizer.quantize import dequantize_q8_0, quantize_model

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def _create_synthetic_llama(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)

    vocab_size = 64
    hidden = 64
    inter = 128
    num_layers = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = hidden // num_heads

    config = {
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # ByteLevel vocab covering ASCII a..z + specials
    vocab = {"<bos>": 0, "<eos>": 1}
    idx = 2
    for ch in "abcdefghijklmnopqrstuvwxyz ":
        glyph = "\u0120" if ch == " " else ch
        vocab[glyph] = idx
        idx += 1
    while idx < vocab_size:
        vocab[f"tok_{idx}"] = idx
        idx += 1

    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<bos>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden)) * 0.2).astype(np.float32),
        "model.norm.weight": (0.9 + 0.2 * rng.random((hidden,))).astype(np.float32),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = (0.9 + 0.2 * rng.random((hidden,))).astype(np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = (0.9 + 0.2 * rng.random((hidden,))).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((num_heads * head_dim, hidden)) * 0.1).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.1).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.1).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden, num_heads * head_dim)) * 0.1).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.1).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.1).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.1).astype(np.float32)

    save_file(tensors, str(model_dir / "model.safetensors"))


def _load_dequantized_mvlm(mvlm_path: Path) -> tuple[MvlmHeader, dict[str, np.ndarray]]:
    data = mvlm_path.read_bytes()
    hdr = MvlmHeader.unpack(data[:HEADER_SIZE])
    weights: dict[str, np.ndarray] = {}
    for i in range(hdr.num_tensors):
        e = TensorEntry.unpack(data, hdr.tensor_table_offset + i * TENSOR_ENTRY_SIZE)
        raw = data[e.offset : e.offset + e.nbytes]
        if e.dtype == DTYPE_Q8_0:
            arr = dequantize_q8_0(raw, e.num_elements, hdr.block_size).reshape(e.shape)
        elif e.dtype == DTYPE_FP32:
            arr = np.frombuffer(raw, dtype="<f4").reshape(e.shape).copy()
        else:
            raise ValueError(f"Unexpected dtype {e.dtype}")
        weights[e.name] = arr
    return hdr, weights


def _numpy_llama_greedy(
    hdr: MvlmHeader, weights: dict[str, np.ndarray], prompt_ids: list[int], max_new_tokens: int
) -> tuple[np.ndarray, list[int]]:
    head_dim = hdr.hidden_size // hdr.num_heads
    half = head_dim // 2
    inv_freq = 1.0 / (hdr.rope_theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))

    def rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + hdr.rms_norm_eps).astype(np.float32) * w

    def apply_rope(arr: np.ndarray, pos: int) -> np.ndarray:
        angles = pos * inv_freq
        c = np.cos(angles).astype(np.float32)
        s = np.sin(angles).astype(np.float32)
        x1 = arr[:, :half]
        x2 = arr[:, half:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    k_cache = [np.zeros((hdr.num_kv_heads, hdr.max_seq_len, head_dim), dtype=np.float32) for _ in range(hdr.num_layers)]
    v_cache = [np.zeros((hdr.num_kv_heads, hdr.max_seq_len, head_dim), dtype=np.float32) for _ in range(hdr.num_layers)]

    def forward_token(tid: int, pos: int) -> np.ndarray:
        x = weights["model.embed_tokens.weight"][tid].copy()
        kv_group = hdr.num_heads // hdr.num_kv_heads
        for l in range(hdr.num_layers):
            p = f"model.layers.{l}"
            xb = rmsnorm(x, weights[f"{p}.input_layernorm.weight"])
            q = (weights[f"{p}.self_attn.q_proj.weight"] @ xb).reshape(hdr.num_heads, head_dim)
            k = (weights[f"{p}.self_attn.k_proj.weight"] @ xb).reshape(hdr.num_kv_heads, head_dim)
            v = (weights[f"{p}.self_attn.v_proj.weight"] @ xb).reshape(hdr.num_kv_heads, head_dim)
            q = apply_rope(q, pos)
            k = apply_rope(k, pos)
            k_cache[l][:, pos, :] = k
            v_cache[l][:, pos, :] = v

            attn_out = np.zeros((hdr.num_heads, head_dim), dtype=np.float32)
            for h in range(hdr.num_heads):
                kvh = h // kv_group
                scores = (k_cache[l][kvh, : pos + 1, :] @ q[h]) / np.sqrt(float(head_dim))
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                attn_out[h] = probs @ v_cache[l][kvh, : pos + 1, :]

            x = x + weights[f"{p}.self_attn.o_proj.weight"] @ attn_out.reshape(-1)
            xb = rmsnorm(x, weights[f"{p}.post_attention_layernorm.weight"])
            gate = weights[f"{p}.mlp.gate_proj.weight"] @ xb
            up = weights[f"{p}.mlp.up_proj.weight"] @ xb
            silu = gate / (1.0 + np.exp(-gate))
            x = x + weights[f"{p}.mlp.down_proj.weight"] @ (silu * up)

        xb = rmsnorm(x, weights["model.norm.weight"])
        lm_w = weights.get("lm_head.weight", weights["model.embed_tokens.weight"])
        return lm_w @ xb

    pos = 0
    logits = None
    for tid in prompt_ids:
        logits = forward_token(tid, pos)
        pos += 1
    first_logits = logits.copy()

    gen: list[int] = []
    next_id = int(np.argmax(logits))
    for step in range(max_new_tokens):
        if next_id == 1:  # eos
            break
        gen.append(next_id)
        if step + 1 >= max_new_tokens:
            break
        logits = forward_token(next_id, pos)
        pos += 1
        next_id = int(np.argmax(logits))
    return first_logits, gen


def test_synthetic_llama_numpy_vs_cpp_parity(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_llama"
    mvlm_path = tmp_path / "tiny_llama_q8_0.mvlm"
    _create_synthetic_llama(model_dir)
    quantize_model(model_dir, mvlm_path, quant="q8_0")

    prompt = "abc"
    # a=2, b=3, c=4
    hdr, weights = _load_dequantized_mvlm(mvlm_path)
    ref_logits, ref_gen = _numpy_llama_greedy(hdr, weights, [2, 3, 4], max_new_tokens=8)

    exe = find_arkhos_binary()
    proc = subprocess.run(
        [
            str(exe),
            "--cli",
            "--model",
            str(mvlm_path),
            "--prompt",
            prompt,
            "--max-tokens",
            "8",
            "--temp",
            "0.0",
            "--dump-tokens",
            "--dump-first-logits",
            str(hdr.vocab_size),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    gen_line = [ln for ln in proc.stderr.splitlines() if ln.startswith("generated_ids=")][0]
    cpp_gen = [int(x) for x in gen_line.split("=", 1)[1].split(",") if x]

    logits_line = [ln for ln in proc.stderr.splitlines() if ln.startswith("first_logits=")][0]
    cpp_logits = np.array([float(x) for x in logits_line.split("=", 1)[1].split(",")], dtype=np.float32)

    max_diff = float(np.max(np.abs(cpp_logits - ref_logits)))
    assert max_diff < 1e-3, f"Logit mismatch vs NumPy golden ref: max_diff={max_diff}"
    assert cpp_gen == ref_gen, f"Generated tokens mismatch: cpp={cpp_gen} vs ref={ref_gen}"


def test_smollm2_tokenizer_parity_with_huggingface() -> None:
    model_dir = ROOT / "models" / "SmolLM2-135M-Instruct"
    mvlm_path = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    if not (model_dir / "tokenizer.json").exists():
        pytest.skip("SmolLM2-135M-Instruct not downloaded")

    # Ensure mvlm has up-to-date tokenizer flags
    quantize_model(model_dir, mvlm_path, quant="q8_0")

    hf_tok_raw = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))
    hf_tok = hf_tok_raw.compile() if hasattr(hf_tok_raw, "compile") else hf_tok_raw
    exe = find_arkhos_binary()

    prompts = [
        "Hello, world!",
        "I'm testing contractions: don't, we're, it's, they've.",
        "2026 + 42 = 2068",
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
    ]
    for text in prompts:
        hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
        proc = subprocess.run(
            [str(exe), "--tokenize", "--model", str(mvlm_path), "--text", text],
            capture_output=True,
            text=True,
            check=True,
        )
        ids_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("ids=")][0]
        cpp_ids = [int(x) for x in ids_line.split("=", 1)[1].split(",") if x]
        assert cpp_ids == hf_ids, f"Tokenizer mismatch for {text!r}: cpp={cpp_ids} vs hf={hf_ids}"


def test_real_smollm2_135m_cli_generation() -> None:
    mvlm_path = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"
    if not mvlm_path.exists():
        pytest.skip("SmolLM2-135M-Instruct-q8_0.mvlm not present")

    exe = find_arkhos_binary()
    prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
    proc = subprocess.run(
        [
            str(exe),
            "--cli",
            "--model",
            str(mvlm_path),
            "--prompt",
            prompt,
            "--max-tokens",
            "24",
            "--temp",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    output = proc.stdout.strip()
    assert len(output) > 0, "Empty generation output"
    assert "Paris" in output, f"Expected coherent answer mentioning Paris, got: {output!r}"
    assert "[stats]" in proc.stderr and "decode_tok_s=" in proc.stderr
