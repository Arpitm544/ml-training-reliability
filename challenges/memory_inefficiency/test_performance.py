import importlib.util
import os
import time
from pathlib import Path


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"memory_ineff_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_memory_efficient_loop_speed():
    mod = _load_target()
    t0 = time.perf_counter()
    res = mod.run_training_and_eval(steps=20, batch_size=32, seed=42)
    elapsed = time.perf_counter() - t0
    assert res["retained_graph_tensors"] == 0
    assert not res["eval_has_grad_fn"]
    assert elapsed < 3.0
