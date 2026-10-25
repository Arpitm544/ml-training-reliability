import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"broken_ckpt_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _run_step(model, opt, sched, x, y):
    opt.zero_grad()
    noise = torch.randn_like(x) * 0.1
    loss = nn.functional.mse_loss(model(x + noise), y)
    loss.backward()
    opt.step()
    sched.step()
    return float(loss.item())


def test_resumed_training_matches_uninterrupted(tmp_path):
    mod = _load_target()
    x = torch.randn(8, 6)
    y = torch.randn(8, 3)

    # Uninterrupted baseline for 6 steps
    torch.manual_seed(123)
    m_ref = nn.Linear(6, 3)
    o_ref = torch.optim.Adam(m_ref.parameters(), lr=0.05)
    s_ref = torch.optim.lr_scheduler.StepLR(o_ref, step_size=2, gamma=0.5)
    for _ in range(6):
        _run_step(m_ref, o_ref, s_ref, x, y)

    # Interrupted at step 3, saved, and resumed for steps 4..6
    torch.manual_seed(123)
    m_res = nn.Linear(6, 3)
    o_res = torch.optim.Adam(m_res.parameters(), lr=0.05)
    s_res = torch.optim.lr_scheduler.StepLR(o_res, step_size=2, gamma=0.5)
    for _ in range(3):
        _run_step(m_res, o_res, s_res, x, y)

    ckpt_file = tmp_path / "ckpt.pt"
    mod.save_state(ckpt_file, 3, m_res, o_res, s_res)

    m_new = nn.Linear(6, 3)
    o_new = torch.optim.Adam(m_new.parameters(), lr=0.05)
    s_new = torch.optim.lr_scheduler.StepLR(o_new, step_size=2, gamma=0.5)
    restored_epoch = mod.load_state(ckpt_file, m_new, o_new, s_new)
    assert restored_epoch == 3

    for _ in range(3):
        _run_step(m_new, o_new, s_new, x, y)

    assert torch.allclose(m_new.weight, m_ref.weight, atol=1e-6)
    assert torch.allclose(m_new.bias, m_ref.bias, atol=1e-6)
