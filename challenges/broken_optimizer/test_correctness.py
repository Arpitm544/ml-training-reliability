import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"broken_optimizer_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_matches_pytorch_adam_trajectory():
    mod = _load_target()
    torch.manual_seed(42)
    p_custom = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
    p_ref = nn.Parameter(p_custom.detach().clone())

    opt_custom = mod.AdamOptimizer([p_custom], lr=1e-2)
    opt_ref = torch.optim.Adam([p_ref], lr=1e-2)

    for _ in range(10):
        g = torch.randn_like(p_custom)
        p_custom.grad = g.clone()
        p_ref.grad = g.clone()
        opt_custom.step()
        opt_ref.step()
        assert torch.allclose(p_custom, p_ref, atol=1e-12)
