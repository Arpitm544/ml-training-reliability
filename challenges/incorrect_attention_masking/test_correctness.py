import importlib.util
import os
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"attn_mask_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_causal_weights_sum_to_one_and_zero_future():
    mod = _load_target()
    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 4, 6, 8)
    v = torch.randn(2, 4, 6, 8)
    _, weights = mod.causal_self_attention(q, k, v)

    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[:, :, upper] == 0.0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-6)


def test_no_future_token_leakage():
    mod = _load_target()
    torch.manual_seed(1)
    q = torch.randn(2, 2, 5, 4)
    k1 = torch.randn(2, 2, 5, 4)
    v1 = torch.randn(2, 2, 5, 4)

    k2 = k1.clone()
    v2 = v1.clone()
    k2[:, :, 3:, :] += 50.0
    v2[:, :, 3:, :] -= 50.0

    out1, _ = mod.causal_self_attention(q, k1, v1)
    out2, _ = mod.causal_self_attention(q, k2, v2)
    assert torch.allclose(out1[:, :, :3, :], out2[:, :, :3, :], atol=1e-6)
