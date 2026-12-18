import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_arkhos_binary() -> Path:
    candidates = [
        ROOT / "build" / "arkhos.exe",
        ROOT / "build" / "arkhos",
        ROOT / "build" / "Release" / "arkhos.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"arkhos binary not found in {candidates}")


def test_arkhos_version_cli() -> None:
    exe = find_arkhos_binary()
    proc = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=True)
    assert "arkhos 0.1.0" in proc.stdout
    assert "C++17" in proc.stdout


def test_python_to_cpp_mmap_smoke(tmp_path: Path) -> None:
    exe = find_arkhos_binary()
    sample = tmp_path / "sample.mvlm"
    # 64-byte header with MVLM magic + 64-byte aligned payload
    data = b"MVLM" + bytes(60) + bytes(range(64))
    sample.write_bytes(data)

    proc = subprocess.run(
        [str(exe), "--smoke-mmap", str(sample)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"size={len(data)}" in proc.stdout
    assert "magic=MVLM" in proc.stdout


def test_arkhos_mmap_missing_file_returns_nonzero(tmp_path: Path) -> None:
    exe = find_arkhos_binary()
    missing = tmp_path / "nonexistent.mvlm"
    proc = subprocess.run(
        [str(exe), "--smoke-mmap", str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Error:" in proc.stderr
