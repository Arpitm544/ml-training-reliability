"""Broken softmax implementation prone to exponential overflow."""

import torch


def softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    exp_vals = torch.exp(logits)
    return exp_vals / exp_vals.sum(dim=dim, keepdim=True)
