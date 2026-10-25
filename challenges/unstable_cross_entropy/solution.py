"""Reference numerically stable cross-entropy loss via log-sum-exp."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    max_val = logits.max(dim=-1, keepdim=True).values
    shifted = logits - max_val
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_probs = shifted - log_sum_exp
    target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (-target_log_probs).mean()
