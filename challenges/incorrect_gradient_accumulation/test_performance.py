import importlib.util
import os
import time
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"grad_accum_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_gradient_accumulation_performance():
    mod = _load_target()
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 32)
    y = torch.randint(0, 8, (64,))
    t0 = time.perf_counter()
    for _ in range(10):
        loss = mod.accumulated_step(model, opt, x, y, accum_steps=4)
    elapsed = time.perf_counter() - t0
    assert loss > 0.0
    assert elapsed < 2.0
