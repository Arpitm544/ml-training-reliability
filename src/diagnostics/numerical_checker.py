"""Numerical gradient verification via central finite differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn

from src.models.custom_components import (
    CustomLayerNorm,
    CustomLinear,
    CustomMultiheadAttention,
    stable_softmax,
)
from src.training.losses import CustomCrossEntropyLoss
from src.training.optimizer import CustomAdam, CustomSGDMomentum


@dataclass
class GradientCheckResult:
    """Outcome of comparing analytical autograd gradients to finite-difference gradients."""

    component: str
    passed: bool
    max_abs_error: float
    max_rel_error: float
    tolerance: float
    details: str = ""


def finite_difference_gradient(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute central finite-difference gradient of scalar-valued fn(x) w.r.t. x."""
    x_f64 = x.detach().to(torch.float64).clone()
    grad_num = torch.zeros_like(x_f64)
    flat_x = x_f64.view(-1)
    flat_g = grad_num.view(-1)

    for i in range(flat_x.numel()):
        orig = float(flat_x[i].item())
        flat_x[i] = orig + eps
        f_plus = float(fn(x_f64).item())
        flat_x[i] = orig - eps
        f_minus = float(fn(x_f64).item())
        flat_x[i] = orig
        flat_g[i] = (f_plus - f_minus) / (2.0 * eps)

    return grad_num


def check_tensor_gradient(
    component: str,
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    eps: float = 1e-6,
    atol: float = 1e-6,
) -> GradientCheckResult:
    """Compare autograd gradient with central finite-difference gradient in float64."""
    x_var = x.detach().to(torch.float64).clone().requires_grad_(True)
    y = fn(x_var)
    if y.ndim != 0:
        raise ValueError("Function passed to check_tensor_gradient must return a scalar.")
    y.backward()
    assert x_var.grad is not None
    grad_auto = x_var.grad.detach()
    grad_num = finite_difference_gradient(fn, x_var, eps=eps)

    abs_err = (grad_auto - grad_num).abs()
    max_abs = float(abs_err.max().item())
    denom = torch.maximum(grad_auto.abs(), grad_num.abs()).clamp(min=1e-8)
    max_rel = float((abs_err / denom).max().item())
    passed = bool(max_abs <= atol and torch.isfinite(abs_err).all())

    return GradientCheckResult(
        component=component,
        passed=passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        tolerance=atol,
        details="Central finite difference check in float64",
    )


def validate_linear_component() -> GradientCheckResult:
    torch.manual_seed(42)
    layer = CustomLinear(4, 3, bias=True).to(torch.float64)
    x = torch.randn(2, 4, dtype=torch.float64)
    weight_proj = torch.randn(2, 3, dtype=torch.float64)

    res_x = check_tensor_gradient(
        "Custom Linear Layer (input)",
        lambda inp: (layer(inp) * weight_proj).sum(),
        x,
    )
    res_w = check_tensor_gradient(
        "Custom Linear Layer (weight)",
        lambda w: (
            torch.nn.functional.linear(x, w, layer.bias) * weight_proj
        ).sum(),
        layer.weight,
    )
    max_abs = max(res_x.max_abs_error, res_w.max_abs_error)
    max_rel = max(res_x.max_rel_error, res_w.max_rel_error)
    return GradientCheckResult(
        component="Custom Linear Layer",
        passed=res_x.passed and res_w.passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        tolerance=res_x.tolerance,
    )


def validate_softmax_component() -> GradientCheckResult:
    torch.manual_seed(42)
    logits = torch.randn(3, 5, dtype=torch.float64)
    weights = torch.randn(3, 5, dtype=torch.float64)
    return check_tensor_gradient(
        "Custom Softmax",
        lambda z: (stable_softmax(z, dim=-1) * weights).sum(),
        logits,
    )


def validate_cross_entropy_component() -> GradientCheckResult:
    torch.manual_seed(42)
    logits = torch.randn(4, 5, dtype=torch.float64)
    targets = torch.tensor([0, 2, 4, 1], dtype=torch.long)
    loss_fn = CustomCrossEntropyLoss()
    return check_tensor_gradient(
        "Custom Cross-Entropy Loss",
        lambda z: loss_fn(z, targets),
        logits,
    )


def validate_layernorm_component() -> GradientCheckResult:
    torch.manual_seed(42)
    norm = CustomLayerNorm(6).to(torch.float64)
    x = torch.randn(2, 6, dtype=torch.float64)
    proj = torch.randn(2, 6, dtype=torch.float64)
    return check_tensor_gradient(
        "Custom LayerNorm",
        lambda inp: (norm(inp) * proj).sum(),
        x,
        atol=1e-5,
    )


def validate_attention_component() -> GradientCheckResult:
    torch.manual_seed(42)
    attn = CustomMultiheadAttention(embed_dim=4, num_heads=2, dropout=0.0).to(torch.float64)
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    proj = torch.randn(2, 3, 4, dtype=torch.float64)
    return check_tensor_gradient(
        "Custom Attention Mechanism",
        lambda inp: (attn(inp) * proj).sum(),
        x,
        atol=1e-5,
    )


def validate_optimizers_component() -> GradientCheckResult:
    """Verify CustomAdam and CustomSGDMomentum match torch.optim reference steps in float64."""
    torch.manual_seed(42)
    p_custom = nn.Parameter(torch.randn(4, 3, dtype=torch.float64))
    p_ref = nn.Parameter(p_custom.detach().clone())

    opt_custom = CustomAdam([p_custom], lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    opt_ref = torch.optim.Adam([p_ref], lr=1e-2, betas=(0.9, 0.999), eps=1e-8)

    max_err = 0.0
    for _ in range(5):
        g = torch.randn_like(p_custom)
        p_custom.grad = g.clone()
        p_ref.grad = g.clone()
        opt_custom.step()
        opt_ref.step()
        max_err = max(max_err, float((p_custom - p_ref).abs().max().item()))

    s_custom = nn.Parameter(torch.randn(4, 3, dtype=torch.float64))
    s_ref = nn.Parameter(s_custom.detach().clone())
    sgd_custom = CustomSGDMomentum([s_custom], lr=1e-2, momentum=0.9)
    sgd_ref = torch.optim.SGD([s_ref], lr=1e-2, momentum=0.9)
    for _ in range(5):
        g = torch.randn_like(s_custom)
        s_custom.grad = g.clone()
        s_ref.grad = g.clone()
        sgd_custom.step()
        sgd_ref.step()
        max_err = max(max_err, float((s_custom - s_ref).abs().max().item()))

    tol = 1e-12
    return GradientCheckResult(
        component="Custom Optimizers (Adam & SGD+Momentum)",
        passed=bool(max_err <= tol and np.isfinite(max_err)),
        max_abs_error=max_err,
        max_rel_error=max_err,
        tolerance=tol,
        details="Float64 trajectory equivalence against torch.optim.Adam and torch.optim.SGD",
    )


COMPONENT_VALIDATORS: Dict[str, Callable[[], GradientCheckResult]] = {
    "linear": validate_linear_component,
    "softmax": validate_softmax_component,
    "cross_entropy": validate_cross_entropy_component,
    "layernorm": validate_layernorm_component,
    "attention": validate_attention_component,
    "optimizer": validate_optimizers_component,
}


def run_component_validation(component: str) -> GradientCheckResult:
    """Validate a single named component."""
    key = component.lower().strip().replace("-", "_")
    if key == "optimizers":
        key = "optimizer"
    if key not in COMPONENT_VALIDATORS:
        raise ValueError(
            f"Unknown component '{component}'. Available: {sorted(COMPONENT_VALIDATORS.keys())}"
        )
    return COMPONENT_VALIDATORS[key]()


def validate_all_components() -> List[GradientCheckResult]:
    """Run finite-difference and reference validation across all custom components."""
    return [fn() for fn in COMPONENT_VALIDATORS.values()]


def format_validation_report(results: List[GradientCheckResult]) -> str:
    """Format validation results matching Step 5 specification."""
    lines: List[str] = []
    for res in results:
        status = "PASSED" if res.passed else "FAILED"
        lines.append(f"Component: {res.component}")
        lines.append(f"Gradient check: {status}")
        lines.append(f"Maximum absolute error: {res.max_abs_error:.2e}")
    return "\n".join(lines)
