import copy
import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"grad_accum_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_gradient_accumulation_matches_full_batch():
    mod = _load_target()
    torch.manual_seed(42)
    model_full = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 4))
    model_acc = copy.deepcopy(model_full)

    opt_full = torch.optim.SGD(model_full.parameters(), lr=0.1)
    opt_acc = torch.optim.SGD(model_acc.parameters(), lr=0.1)

    x = torch.randn(16, 10)
    y = torch.randint(0, 4, (16,))

    # Full batch reference
    opt_full.zero_grad()
    full_loss = nn.CrossEntropyLoss()(model_full(x), y)
    full_loss.backward()
    opt_full.step()

    # Accumulated step
    acc_loss = mod.accumulated_step(model_acc, opt_acc, x, y, accum_steps=4)

    assert abs(acc_loss - float(full_loss.item())) < 1e-6
    for p_f, p_a in zip(model_full.parameters(), model_acc.parameters()):
        assert torch.allclose(p_f, p_a, atol=1e-6), "Accumulated update diverged from full-batch!"
