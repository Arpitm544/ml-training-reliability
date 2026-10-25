"""Custom numerically stable cross-entropy loss implementation."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.custom_components import stable_log_softmax


class CustomCrossEntropyLoss(nn.Module):
    """Cross-entropy loss computed via log-sum-exp stabilization."""

    def __init__(self, reduction: str = "mean", ignore_index: int = -100) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction '{reduction}'.")
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim > 2:
            num_classes = logits.shape[-1]
            logits = logits.reshape(-1, num_classes)
            targets = targets.reshape(-1)

        log_probs = stable_log_softmax(logits, dim=-1)
        valid_mask = targets != self.ignore_index
        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))

        gathered = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        losses = -gathered * valid_mask.to(log_probs.dtype)

        if self.reduction == "none":
            return losses
        if self.reduction == "sum":
            return losses.sum()
        denom = valid_mask.sum().clamp(min=1).to(log_probs.dtype)
        return losses.sum() / denom


def build_loss_fn(name: str = "custom_cross_entropy") -> nn.Module:
    """Factory for loss functions."""
    key = name.lower().strip()
    if key in {"custom_cross_entropy", "cross_entropy"}:
        return CustomCrossEntropyLoss()
    if key == "torch_cross_entropy":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown loss '{name}'.")
