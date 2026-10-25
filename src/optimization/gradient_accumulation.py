"""Gradient accumulation and zero_grad(set_to_none=True) management."""

from __future__ import annotations

import torch


class GradientAccumulator:
    """Manages micro-batch loss scaling and optimizer step scheduling."""

    def __init__(self, steps: int = 1, set_to_none: bool = True) -> None:
        if steps < 1:
            raise ValueError(f"accumulation steps must be >= 1, got {steps}.")
        self.steps = steps
        self.set_to_none = set_to_none

    def scale_loss(self, loss: torch.Tensor, window_size: int | None = None) -> torch.Tensor:
        """Divide loss by the effective accumulation window size."""
        denom = window_size if window_size is not None else self.steps
        return loss / float(max(1, denom))

    def should_step(self, batch_idx: int, total_batches: int) -> bool:
        """Return True on accumulation boundary or final batch of the epoch."""
        return ((batch_idx + 1) % self.steps == 0) or (batch_idx + 1 == total_batches)

    def zero_grad(self, optimizer: torch.optim.Optimizer) -> None:
        """Clear gradients using set_to_none=True when configured to reduce memory overhead."""
        optimizer.zero_grad(set_to_none=self.set_to_none)
