import importlib.util
import os
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"unstable_softmax_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_extreme_positive_logits_remain_finite():
    mod = _load_target()
    logits = torch.tensor([[1000.0, 1001.0, 1002.0], [500.0, 500.0, 500.0]], dtype=torch.float32)
    probs = mod.softmax(logits, dim=-1)
    assert torch.isfinite(probs).all(), "Softmax produced NaN or Inf on large positive logits."
    expected = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs, expected, atol=1e-6)


def test_extreme_negative_logits_remain_finite():
    mod = _load_target()
    logits = torch.tensor([[-1000.0, -999.0, -998.0]], dtype=torch.float32)
    probs = mod.softmax(logits, dim=-1)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(1), atol=1e-6)
