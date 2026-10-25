import importlib.util
import os
import time
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"unstable_softmax_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_softmax_throughput_and_stability():
    mod = _load_target()
    x = torch.randn(1024, 512, dtype=torch.float32) * 100.0
    t0 = time.perf_counter()
    for _ in range(10):
        out = mod.softmax(x, dim=-1)
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(out).all()
    assert elapsed < 2.0, f"Softmax too slow: {elapsed:.3f}s"
