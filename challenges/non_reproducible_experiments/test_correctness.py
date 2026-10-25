import importlib.util
import os
from pathlib import Path

import torch


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"non_repro_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_identical_runs_under_same_seed():
    mod = _load_target()
    r1 = mod.run_experiment(seed=42)
    r2 = mod.run_experiment(seed=42)
    assert len(r1["losses"]) == len(r2["losses"])
    for a, b in zip(r1["losses"], r2["losses"]):
        assert abs(a - b) <= 1e-7, f"Loss diverged across seeded runs: {a} vs {b}"
    assert torch.allclose(r1["weights"], r2["weights"], atol=1e-7)
