import importlib.util
import os
import time
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"unstable_ce_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_cross_entropy_throughput():
    mod = _load_target()
    logits = (torch.randn(512, 256) * 100.0).requires_grad_(True)
    targets = torch.randint(0, 256, (512,))
    t0 = time.perf_counter()
    for _ in range(20):
        loss = mod.cross_entropy(logits, targets)
        loss.backward()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(loss)
    assert elapsed < 2.0
