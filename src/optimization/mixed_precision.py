"""Hardware-aware mixed precision (CPU/MPS/CUDA), inference no_grad, and dataloader tuning."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Dict

import torch


class MixedPrecisionContext:
    """Provides hardware-aware autocast and optional CUDA GradScaler."""

    def __init__(self, enabled: bool, device: torch.device) -> None:
        self.device = device
        self.device_type = device.type
        self.enabled = bool(enabled and self.device_type in {"cuda", "mps", "cpu"})
        if self.device_type == "cuda":
            self.dtype = torch.float16
            self.scaler: Any = torch.amp.GradScaler("cuda", enabled=self.enabled)
        elif self.device_type == "mps":
            # float16 autocast on Apple MPS; GradScaler is CUDA-only
            self.dtype = torch.float16
            self.scaler = None
        else:
            # bfloat16 autocast on modern CPUs when enabled
            self.dtype = torch.bfloat16
            self.scaler = None

    def autocast(self) -> AbstractContextManager[Any]:
        if not self.enabled:
            return nullcontext()
        return torch.amp.autocast(device_type=self.device_type, dtype=self.dtype, enabled=True)

    def backward(self, loss: torch.Tensor) -> None:
        if self.scaler is not None and self.enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        if self.scaler is not None and self.enabled:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.scaler is not None and self.enabled:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()


def inference_no_grad() -> AbstractContextManager[None]:
    """Context manager disabling autograd during evaluation and inference."""
    return torch.no_grad()


def efficient_dataloader_kwargs(
    device: torch.device, num_workers: int = 0
) -> Dict[str, Any]:
    """Return hardware-appropriate DataLoader performance flags."""
    return {
        "num_workers": max(0, int(num_workers)),
        "pin_memory": bool(device.type == "cuda"),
        "persistent_workers": bool(num_workers > 0),
    }
