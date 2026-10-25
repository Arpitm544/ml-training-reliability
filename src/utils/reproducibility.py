"""Reproducibility utilities: seeding, RNG snapshots, device selection, and metadata."""

from __future__ import annotations

import os
import platform
import random
import sys
from importlib import metadata
from typing import Any, Dict, Optional

import numpy as np
import torch


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve the compute device following hardware compatibility (MPS -> CPU)."""
    pref = (device_pref or "auto").lower()
    if pref == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(pref)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            if torch.backends.mps.is_available():
                torch.mps.manual_seed(seed)
        except Exception:
            pass

    if deterministic:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_random_state() -> Dict[str, Any]:
    """Capture complete RNG state across Python, NumPy, and PyTorch."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        try:
            if torch.backends.mps.is_available():
                state["mps"] = torch.mps.get_rng_state()
        except Exception:
            pass
    return state


def set_random_state(state: Dict[str, Any]) -> None:
    """Restore RNG state across Python, NumPy, and PyTorch."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_state = state["torch"]
        if not isinstance(torch_state, torch.Tensor):
            torch_state = torch.tensor(torch_state, dtype=torch.uint8)
        torch.set_rng_state(torch_state.cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and hasattr(torch, "mps") and hasattr(torch.mps, "set_rng_state"):
        try:
            if torch.backends.mps.is_available():
                torch.mps.set_rng_state(state["mps"])
        except Exception:
            pass


def _pkg_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def capture_environment_metadata() -> Dict[str, Any]:
    """Collect Python, dependency versions, and hardware details."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "packages": {
            pkg: _pkg_version(pkg)
            for pkg in [
                "torch",
                "torchvision",
                "numpy",
                "scipy",
                "scikit-learn",
                "pyyaml",
                "typer",
                "psutil",
            ]
        },
    }


def compare_experiment_results(
    original: Dict[str, Any],
    reproduced: Dict[str, Any],
    loss_atol: float = 1e-4,
    metric_atol: float = 1e-3,
) -> Dict[str, Any]:
    """Compare two experiment summaries within explicit numerical tolerances."""
    orig_loss = float(original.get("final_val_loss", original.get("final_train_loss", 0.0)))
    repro_loss = float(reproduced.get("final_val_loss", reproduced.get("final_train_loss", 0.0)))
    loss_diff = abs(orig_loss - repro_loss)

    orig_acc = float(original.get("final_val_accuracy", original.get("test_accuracy", 0.0)))
    repro_acc = float(reproduced.get("final_val_accuracy", reproduced.get("test_accuracy", 0.0)))
    acc_diff = abs(orig_acc - repro_acc)

    loss_match = loss_diff <= loss_atol
    acc_match = acc_diff <= metric_atol

    orig_history = original.get("history", {}).get("train_loss", [])
    repro_history = reproduced.get("history", {}).get("train_loss", [])
    max_curve_diff = 0.0
    if orig_history and repro_history and len(orig_history) == len(repro_history):
        max_curve_diff = float(max(abs(a - b) for a, b in zip(orig_history, repro_history)))
        curve_match = max_curve_diff <= loss_atol
    else:
        curve_match = loss_match

    passed = bool(loss_match and acc_match and curve_match)
    return {
        "passed": passed,
        "loss_diff": loss_diff,
        "accuracy_diff": acc_diff,
        "max_curve_diff": max_curve_diff,
        "loss_atol": loss_atol,
        "metric_atol": metric_atol,
    }
