import importlib.util
import os
import time
from pathlib import Path


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"exploding_gradients_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_training_step_latency_and_convergence():
    mod = _load_target()
    t0 = time.perf_counter()
    result = mod.train_steps(steps=30, seed=42)
    elapsed = time.perf_counter() - t0
    assert result["weights_finite"]
    assert result["losses"][-1] < 0.5
    assert elapsed < 3.0
