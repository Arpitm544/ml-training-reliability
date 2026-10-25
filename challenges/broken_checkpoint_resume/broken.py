"""Broken checkpoint helper that drops optimizer, scheduler, epoch, and RNG states."""

from pathlib import Path
import torch


def save_state(path: str | Path, epoch: int, model, optimizer, scheduler) -> None:
    torch.save({"model_state": model.state_dict()}, path)


def load_state(path: str | Path, model, optimizer, scheduler) -> int:
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    # Bug: optimizer, scheduler, RNG, and epoch are never restored
    return 0
