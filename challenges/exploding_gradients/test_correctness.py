import importlib.util
import math
import os
from pathlib import Path


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"exploding_gradients_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_training_remains_finite_and_converges():
    mod = _load_target()
    result = mod.train_steps(steps=30, seed=42)
    losses = result["losses"]
    assert result["weights_finite"], "Model weights became NaN or Inf."
    assert all(math.isfinite(val) for val in losses), f"Non-finite losses: {losses}"
    assert losses[-1] < losses[0], f"Loss failed to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
