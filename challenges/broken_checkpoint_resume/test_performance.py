import importlib.util
import os
import time
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"broken_ckpt_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_checkpoint_roundtrip_latency(tmp_path):
    mod = _load_target()
    m = nn.Linear(64, 32)
    o = torch.optim.Adam(m.parameters(), lr=1e-3)
    s = torch.optim.lr_scheduler.StepLR(o, step_size=1)
    (m(torch.randn(4, 64)).sum()).backward()
    o.step()
    s.step()

    ckpt_file = tmp_path / "perf.pt"
    t0 = time.perf_counter()
    mod.save_state(ckpt_file, 1, m, o, s)
    ep = mod.load_state(ckpt_file, m, o, s)
    elapsed = time.perf_counter() - t0
    assert ep == 1
    assert elapsed < 1.0
