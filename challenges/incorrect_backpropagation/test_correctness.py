import importlib.util
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from src.diagnostics.numerical_checker import check_tensor_gradient


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"incorrect_backprop_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_finite_difference_gradients_match():
    mod = _load_target()
    torch.manual_seed(42)
    x = torch.randn(3, 4, dtype=torch.float64)
    w = torch.randn(5, 4, dtype=torch.float64)
    b = torch.randn(5, dtype=torch.float64)
    proj = torch.randn(3, 5, dtype=torch.float64)

    res_x = check_tensor_gradient("x", lambda inp: (mod.custom_linear(inp, w, b) * proj).sum(), x)
    res_w = check_tensor_gradient("w", lambda wt: (mod.custom_linear(x, wt, b) * proj).sum(), w)
    res_b = check_tensor_gradient("b", lambda bs: (mod.custom_linear(x, w, bs) * proj).sum(), b)

    assert res_x.passed, f"Input grad check failed: max_err={res_x.max_abs_error}"
    assert res_w.passed, f"Weight grad check failed: max_err={res_w.max_abs_error}"
    assert res_b.passed, f"Bias grad check failed: max_err={res_b.max_abs_error}"


def test_matches_pytorch_linear_gradients():
    mod = _load_target()
    torch.manual_seed(7)
    x1 = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    b1 = torch.randn(3, dtype=torch.float64, requires_grad=True)

    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    mod.custom_linear(x1, w1, b1).pow(2).sum().backward()
    F.linear(x2, w2, b2).pow(2).sum().backward()

    assert torch.allclose(x1.grad, x2.grad, atol=1e-12)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-12)
    assert torch.allclose(b1.grad, b2.grad, atol=1e-12)
