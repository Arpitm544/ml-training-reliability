import importlib.util
import os
import time
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"broken_optimizer_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_adam_convergence_speed():
    mod = _load_target()
    torch.manual_seed(0)
    w = nn.Parameter(torch.ones(16, dtype=torch.float32) * 2.0)
    opt = mod.AdamOptimizer([w], lr=0.2)
    t0 = time.perf_counter()
    for _ in range(50):
        opt.zero_grad()
        loss = (w**2).sum()
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - t0
    assert float((w**2).sum().item()) < 0.05
    assert elapsed < 1.0
