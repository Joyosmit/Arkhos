import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    for p in (ROOT / "build" / "arkhos.exe", ROOT / "build" / "arkhos"):
        if p.exists():
            return p
    raise FileNotFoundError("arkhos binary not found in build/")


def _create_synthetic_hf_checkpoint(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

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
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # Minimal valid HF byte-level BPE tokenizer.json
    vocab = {"<bos>": 0, "<eos>": 1, "a": 2, "b": 3, "ab": 4}
    for i in range(5, vocab_size):
        vocab[f"tok_{i}"] = i
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<bos>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["a b"],
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden)) * 0.02).astype(
            np.float16
        ),
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
    }
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = (
            rng.standard_normal((num_heads * head_dim, hidden)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = (
            rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = (
            rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = (
            rng.standard_normal((hidden, num_heads * head_dim)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = (
            rng.standard_normal((inter, hidden)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.mlp.up_proj.weight"] = (
            rng.standard_normal((inter, hidden)) * 0.02
        ).astype(np.float16)
        tensors[f"{prefix}.mlp.down_proj.weight"] = (
            rng.standard_normal((hidden, inter)) * 0.02
        ).astype(np.float16)

    save_file(tensors, str(model_dir / "model.safetensors"))


def test_synthetic_checkpoint_quantize_verify_and_cpp_inspect(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_llama"
    out_mvlm = tmp_path / "tiny_llama_q8_0.mvlm"
    _create_synthetic_hf_checkpoint(model_dir)

    # 1. Quantize via CLI
    q_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.quantize",
            "--model-dir",
            str(model_dir),
            "--output",
            str(out_mvlm),
            "--quant",
            "q8_0",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_mvlm.exists()
    assert "Quantized 20 tensors" in q_proc.stdout

    # 2. Verify quantization quality via CLI
    v_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.verify_quant",
            "--model-dir",
            str(model_dir),
            "--mvlm",
            str(out_mvlm),
            "--min-cosine",
            "0.999",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "status=PASS" in v_proc.stdout

    # 3. Inspect in C++ runtime
    exe = find_arkhos_binary()
    i_proc = subprocess.run(
        [str(exe), "--inspect", str(out_mvlm)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MVLM v1 | quant=Q8_0 | block_size=32" in i_proc.stdout
    assert "vocab_size=64 hidden_size=64 num_layers=2 num_heads=4 num_kv_heads=2" in i_proc.stdout
    assert "tokenizer: type=0 vocab_size=64 num_merges=1 bos=0 eos=1" in i_proc.stdout
    assert "tensors: count=20" in i_proc.stdout
    assert "aligned64=no" not in i_proc.stdout
    assert "model.norm.weight dtype=FP32" in i_proc.stdout
    assert "model.layers.0.self_attn.q_proj.weight dtype=Q8_0" in i_proc.stdout


def test_real_smollm2_135m_quantize_verify_and_inspect() -> None:
    model_dir = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("SmolLM2-135M-Instruct not downloaded in models/SmolLM2-135M-Instruct")

    out_mvlm = ROOT / "models" / "SmolLM2-135M-Instruct-q8_0.mvlm"

    q_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.quantize",
            "--model-dir",
            str(model_dir),
            "--output",
            str(out_mvlm),
            "--quant",
            "q8_0",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_mvlm.exists()
    size_mb = out_mvlm.stat().st_size / (1024 * 1024)
    assert 100.0 < size_mb < 220.0, f"Unexpected Q8_0 size for SmolLM2-135M: {size_mb:.2f} MB"
    assert "peak_py_ram=" in q_proc.stdout

    v_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantizer.verify_quant",
            "--model-dir",
            str(model_dir),
            "--mvlm",
            str(out_mvlm),
            "--min-cosine",
            "0.999",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "status=PASS" in v_proc.stdout

    exe = find_arkhos_binary()
    i_proc = subprocess.run(
        [str(exe), "--inspect", str(out_mvlm)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MVLM v1 | quant=Q8_0 | block_size=32" in i_proc.stdout
    assert "aligned64=no" not in i_proc.stdout
    assert "tokenizer: type=0" in i_proc.stdout
