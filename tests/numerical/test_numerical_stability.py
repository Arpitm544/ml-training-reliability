"""Numerical stability tests across extreme inputs, dtypes, and devices."""

import pytest
import torch

from src.models.custom_components import (
    CustomLayerNorm,
    CustomMultiheadAttention,
    stable_log_softmax,
    stable_softmax,
)
from src.training.losses import CustomCrossEntropyLoss
from src.training.optimizer import CustomAdam, CustomSGDMomentum


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3, 1e4])
def test_stable_softmax_across_scales(scale):
    x = torch.tensor([[1.0, 2.0, 3.0], [-3.0, 0.0, 3.0]], dtype=torch.float64) * scale
    probs = stable_softmax(x, dim=-1)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(probs, torch.softmax(x, dim=-1), atol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e3, 1e4])
def test_custom_cross_entropy_extreme_logits_finite_grads(scale):
    logits = (torch.tensor([[2.0, 1.0, -1.0], [-2.0, 0.5, 3.0]], dtype=torch.float64) * scale).requires_grad_(True)
    targets = torch.tensor([0, 2], dtype=torch.long)
    loss = CustomCrossEntropyLoss()(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_custom_layernorm_constant_input_zero_variance():
    ln = CustomLayerNorm(8, eps=1e-5)
    x = torch.full((4, 8), 7.5)
    out = ln(x)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_custom_attention_large_sequence_scores_finite():
    attn = CustomMultiheadAttention(embed_dim=8, num_heads=2)
    x = torch.randn(2, 16, 8) * 20.0
    out = attn(x)
    assert torch.isfinite(out).all()


def test_custom_optimizers_handle_zero_grads_and_weight_decay():
    p = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
    adam = CustomAdam([p], lr=1e-2, weight_decay=0.1)
    adam.step()  # no grad set -> should be a no-op
    assert torch.equal(p.data, torch.ones(4, dtype=torch.float64))

    p.grad = torch.ones(4, dtype=torch.float64)
    adam.step()
    assert torch.isfinite(p.data).all() and (p.data < 1.0).all()

    q = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
    sgd = CustomSGDMomentum([q], lr=1e-2, momentum=0.9, weight_decay=0.1)
    q.grad = torch.ones(4, dtype=torch.float64)
    sgd.step()
    assert torch.isfinite(q.data).all() and (q.data < 1.0).all()


def test_mps_or_cpu_forward_consistency():
    x = torch.randn(4, 1, 28, 28)
    probs_cpu = stable_softmax(x.view(4, -1), dim=-1)
    assert torch.isfinite(probs_cpu).all()
    if torch.backends.mps.is_available():
        probs_mps = stable_softmax(x.view(4, -1).to("mps"), dim=-1).cpu()
        assert torch.allclose(probs_cpu, probs_mps, atol=1e-5)
