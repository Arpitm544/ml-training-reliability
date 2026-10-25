"""Unit tests for custom layers, architectures, model registry, losses, and optimizers."""

import pytest
import torch
import torch.nn as nn

from src.models.cnn import CNN
from src.models.custom_components import (
    CustomLayerNorm,
    CustomLinear,
    CustomMultiheadAttention,
    PositionalEncoding,
    stable_log_softmax,
    stable_softmax,
)
from src.models.mlp import MLP
from src.models.registry import build_model, list_models, register_model
from src.models.transformer import TransformerLM
from src.training.losses import CustomCrossEntropyLoss, build_loss_fn
from src.training.optimizer import CustomAdam, CustomSGDMomentum, build_optimizer, build_scheduler


def test_custom_linear_matches_torch_linear():
    torch.manual_seed(0)
    custom = CustomLinear(8, 5, bias=True).to(torch.float64)
    ref = nn.Linear(8, 5, bias=True).to(torch.float64)
    with torch.no_grad():
        ref.weight.copy_(custom.weight)
        ref.bias.copy_(custom.bias)

    x1 = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = custom(x1)
    y2 = ref(x2)
    assert torch.allclose(y1, y2, atol=1e-12)

    y1.pow(2).sum().backward()
    y2.pow(2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-12)
    assert torch.allclose(custom.weight.grad, ref.weight.grad, atol=1e-12)
    assert torch.allclose(custom.bias.grad, ref.bias.grad, atol=1e-12)


def test_custom_layernorm_matches_torch():
    torch.manual_seed(1)
    ln_c = CustomLayerNorm(12).to(torch.float64)
    ln_r = nn.LayerNorm(12).to(torch.float64)
    x = torch.randn(3, 12, dtype=torch.float64)
    assert torch.allclose(ln_c(x), ln_r(x), atol=1e-12)


def test_stable_softmax_and_log_softmax():
    logits = torch.tensor([[1000.0, 1001.0, 1002.0]], dtype=torch.float64)
    probs = stable_softmax(logits, dim=-1)
    log_p = stable_log_softmax(logits, dim=-1)
    assert torch.isfinite(probs).all()
    assert torch.isfinite(log_p).all()
    assert torch.allclose(probs, torch.softmax(logits, dim=-1), atol=1e-12)
    assert torch.allclose(log_p, torch.log_softmax(logits, dim=-1), atol=1e-12)


def test_custom_cross_entropy_matches_torch_2d_and_3d():
    torch.manual_seed(2)
    ce_c = CustomCrossEntropyLoss()
    ce_r = nn.CrossEntropyLoss()

    logits_2d = torch.randn(6, 5, dtype=torch.float64)
    targets_1d = torch.randint(0, 5, (6,))
    assert torch.allclose(ce_c(logits_2d, targets_1d), ce_r(logits_2d, targets_1d), atol=1e-12)

    logits_3d = torch.randn(2, 4, 7, dtype=torch.float64)
    targets_2d = torch.randint(0, 7, (2, 4))
    assert torch.allclose(
        ce_c(logits_3d, targets_2d),
        ce_r(logits_3d.view(-1, 7), targets_2d.view(-1)),
        atol=1e-12,
    )


def test_custom_attention_causal_masking():
    torch.manual_seed(3)
    attn = CustomMultiheadAttention(embed_dim=8, num_heads=2, dropout=0.0)
    x1 = torch.randn(1, 5, 8)
    x2 = x1.clone()
    x2[:, 3:, :] += 25.0
    mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    o1 = attn(x1, attn_mask=mask)
    o2 = attn(x2, attn_mask=mask)
    assert torch.allclose(o1[:, :3, :], o2[:, :3, :], atol=1e-6)


def test_positional_encoding_shape():
    pe = PositionalEncoding(embed_dim=16, max_len=64)
    x = torch.zeros(2, 10, 16)
    out = pe(x)
    assert out.shape == (2, 10, 16)
    assert not torch.allclose(out, x)


def test_architectures_forward_and_activation_checkpointing():
    mlp = MLP(input_dim=54, hidden_dims=(32, 16), num_classes=7, activation_checkpointing=True)
    x_mlp = torch.randn(4, 54, requires_grad=True)
    out_mlp = mlp(x_mlp)
    assert out_mlp.shape == (4, 7)
    out_mlp.sum().backward()

    cnn = CNN(in_channels=1, num_classes=10, base_channels=8, activation_checkpointing=True)
    x_cnn = torch.randn(4, 1, 28, 28, requires_grad=True)
    out_cnn = cnn(x_cnn)
    assert out_cnn.shape == (4, 10)
    out_cnn.sum().backward()

    tf = TransformerLM(vocab_size=32, embed_dim=16, num_heads=2, num_layers=2, ffn_dim=32, activation_checkpointing=True)
    x_tf = torch.randint(0, 32, (2, 12))
    out_tf = tf(x_tf)
    assert out_tf.shape == (2, 12, 32)
    out_tf.sum().backward()


def test_model_registry_and_custom_registration():
    assert set(["cnn", "mlp", "transformer"]).issubset(set(list_models()))
    m = build_model({"name": "mlp", "input_dim": 10, "num_classes": 3})
    assert isinstance(m, MLP)

    register_model("dummy_lin", lambda: nn.Linear(4, 2))
    assert "dummy_lin" in list_models()
    with pytest.raises(ValueError):
        build_model({"name": "unknown_arch"})


def test_optimizers_and_schedulers_factories():
    m = nn.Linear(4, 2)
    opt_adam = build_optimizer(m, {"optimizer": "custom_adam", "learning_rate": 1e-3})
    opt_sgd = build_optimizer(m, {"optimizer": "custom_sgd", "learning_rate": 1e-2, "momentum": 0.9})
    assert isinstance(opt_adam, CustomAdam)
    assert isinstance(opt_sgd, CustomSGDMomentum)
    assert build_scheduler(opt_adam, {"scheduler": "none"}) is None
    assert build_scheduler(opt_adam, {"scheduler": "cosine", "epochs": 5}) is not None
    assert build_scheduler(opt_adam, {"scheduler": "step", "epochs": 5}) is not None
    assert isinstance(build_loss_fn("custom_cross_entropy"), CustomCrossEntropyLoss)
