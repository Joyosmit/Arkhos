import importlib
import sys
from pathlib import Path


def test_python_version_is_3_13() -> None:
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 13


def test_running_inside_venv() -> None:
    assert sys.prefix != sys.base_prefix, "Tests must run inside the isolated .venv"
    assert ".venv" in Path(sys.prefix).parts


def test_required_packages_importable() -> None:
    for pkg in ("numpy", "safetensors", "ml_dtypes", "huggingface_hub", "tokenizers", "httpx"):
        mod = importlib.import_module(pkg)
        assert mod is not None
