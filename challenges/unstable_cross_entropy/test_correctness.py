import importlib.util
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"unstable_ce_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_extreme_logits_loss_and_grad_finite():
    mod = _load_target()
    logits = torch.tensor([[1000.0, 999.0, 0.0], [-1000.0, 10.0, 500.0]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([1, 0], dtype=torch.long)
    loss = mod.cross_entropy(logits, targets)
    assert torch.isfinite(loss), f"Loss is non-finite: {loss}"
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    ref = F.cross_entropy(logits.detach(), targets)
    assert torch.allclose(loss.detach(), ref, atol=1e-5)
