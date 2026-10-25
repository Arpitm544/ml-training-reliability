import importlib.util
import os
from pathlib import Path


def _load_target():
    target = os.environ.get("CHALLENGE_TARGET", "solution")
    path = Path(__file__).parent / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"memory_ineff_{target}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_no_retained_autograd_graphs_and_clean_eval():
    mod = _load_target()
    res = mod.run_training_and_eval(steps=12, batch_size=32, seed=42)
    assert res["retained_graph_tensors"] == 0, "Loss history retained autograd graph tensors!"
    assert not res["eval_has_grad_fn"], "Evaluation built an autograd graph without torch.no_grad()!"
    assert res["grads_cleared_to_none"], "Gradients were not freed with set_to_none=True!"
