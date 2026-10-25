import importlib.util
import os
import time
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"incorrect_backprop_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_linear_backward_performance():
    mod = _load_target()
    x = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    b = torch.randn(64, dtype=torch.float32, requires_grad=True)

    t0 = time.perf_counter()
    for _ in range(20):
        out = mod.custom_linear(x, w, b)
        out.sum().backward()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert w.grad is not None and torch.isfinite(w.grad).all()
