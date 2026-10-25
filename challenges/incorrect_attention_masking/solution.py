"""Reference causal self-attention masking upper triangle with -inf prior to softmax."""

import math
import torch


def causal_self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.size(-2)
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool), diagonal=1
    )
    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    exp_scores = torch.exp(shifted)
    weights = exp_scores / exp_scores.sum(dim=-1, keepdim=True)
    out = torch.matmul(weights, v)
    return out, weights
