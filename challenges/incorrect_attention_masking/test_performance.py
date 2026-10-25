import importlib.util
import os
import time
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"attn_mask_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_attention_latency():
    mod = _load_target()
    q = torch.randn(4, 4, 64, 32)
    k = torch.randn(4, 4, 64, 32)
    v = torch.randn(4, 4, 64, 32)
    t0 = time.perf_counter()
    for _ in range(10):
        out, w = mod.causal_self_attention(q, k, v)
    elapsed = time.perf_counter() - t0
    assert torch.allclose(w.sum(dim=-1), torch.ones(4, 4, 64), atol=1e-5)
    assert torch.isfinite(out).all()
    assert elapsed < 2.0
