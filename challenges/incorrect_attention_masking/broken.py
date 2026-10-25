"""Broken causal self-attention that masks post-softmax and leaks future tokens."""

import math
import torch


def causal_self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k, v: (B, H, T, D)
    seq_len = q.size(-2)
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    # Bug: applies lower-triangular mask AFTER softmax and fails to renormalize or prevent leakage properly
    weights = torch.softmax(scores, dim=-1)
    tril = torch.tril(torch.ones(seq_len, seq_len, device=q.device))
    weights = weights * tril
    out = torch.matmul(weights, v)
    return out, weights
