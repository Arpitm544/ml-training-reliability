"""Complete checkpoint serialization and restoration matching uninterrupted training."""

from pathlib import Path
import random
import numpy as np
import torch


def save_state(path: str | Path, epoch: int, model, optimizer, scheduler) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
        },
        path,
    )


def load_state(path: str | Path, model, optimizer, scheduler) -> int:
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if "python_rng" in ckpt:
        random.setstate(ckpt["python_rng"])
    if "numpy_rng" in ckpt:
        np.random.set_state(ckpt["numpy_rng"])
    if "torch_rng" in ckpt:
        torch.set_rng_state(ckpt["torch_rng"])
    return int(ckpt.get("epoch", 0))
