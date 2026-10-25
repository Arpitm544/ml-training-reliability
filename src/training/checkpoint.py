"""Complete checkpoint serialization and restoration for training state & recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.utils.reproducibility import get_random_state, set_random_state


def save_checkpoint(
    path: str | Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    loss: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save complete training state including model, optimizer, scheduler, loss, and RNG."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "loss": float(loss),
        "random_state": get_random_state(),
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    restore_random_state: bool = True,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Restore complete training state from a checkpoint file."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if restore_random_state and ckpt.get("random_state") is not None:
        set_random_state(ckpt["random_state"])
    return ckpt
