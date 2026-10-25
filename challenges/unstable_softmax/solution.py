"""Reference numerically stable softmax via max subtraction."""

import torch


def softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    max_vals = logits.max(dim=dim, keepdim=True).values
    shifted = logits - max_vals
    exp_vals = torch.exp(shifted)
    return exp_vals / exp_vals.sum(dim=dim, keepdim=True)
