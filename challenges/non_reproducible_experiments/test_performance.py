import importlib.util
import os
import time
from pathlib import Path


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"non_repro_perf_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_reproducibility_overhead():
    mod = _load_target()
    t0 = time.perf_counter()
    r1 = mod.run_experiment(seed=99)
    r2 = mod.run_experiment(seed=99)
    elapsed = time.perf_counter() - t0
    assert r1["losses"] == r2["losses"]
    assert elapsed < 2.0
