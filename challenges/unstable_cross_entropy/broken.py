"""Broken cross-entropy loss computing -log(exp(x)/sum(exp(x))) naively."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    exp_vals = torch.exp(logits)
    probs = exp_vals / exp_vals.sum(dim=-1, keepdim=True)
    target_probs = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (-torch.log(target_probs)).mean()
