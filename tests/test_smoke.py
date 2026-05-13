"""Smoke tests — layout + AST validity + (optional) Keras forward pass when TF is installed."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TF_AVAILABLE = importlib.util.find_spec("tensorflow") is not None


def test_layout():
    for p in ("src/model.py", "src/data.py", "src/train.py", "src/predict.py", "requirements.txt", "README.md"):
        assert (ROOT / p).is_file(), f"missing {p}"


def test_source_files_parse():
    for fname in ("src/model.py", "src/data.py", "src/train.py", "src/predict.py"):
        ast.parse((ROOT / fname).read_text(encoding="utf-8"))


def test_notebook_present():
    nbs = list((ROOT / "notebooks").glob("*.ipynb"))
    assert nbs, "expected at least one notebook in notebooks/"


@pytest.mark.skipif(not _TF_AVAILABLE, reason="tensorflow not installed")
def test_build_cnn_with_tf():
    import numpy as np

    from src.model import build_cnn

    model = build_cnn(img_size=100)
    assert model.input_shape == (None, 100, 100, 3)
    assert model.output_shape == (None, 1)

    x = np.random.rand(2, 100, 100, 3).astype("float32")
    y = model.predict(x, verbose=0)
    assert y.shape == (2, 1)
    assert ((y >= 0) & (y <= 1)).all()
