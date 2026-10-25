"""Broken gradient accumulation missing loss normalization and stepping/zeroing incorrectly."""

import torch
import torch.nn as nn


def accumulated_step(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor, accum_steps: int = 4) -> float:
    criterion = nn.CrossEntropyLoss()
    micro_bs = x.size(0) // accum_steps
    total_loss = 0.0

    for i in range(accum_steps):
        # Bug 1: zero_grad inside loop discards earlier micro-batches
        optimizer.zero_grad()
        bx = x[i * micro_bs : (i + 1) * micro_bs]
        by = y[i * micro_bs : (i + 1) * micro_bs]
        loss = criterion(model(bx), by)
        # Bug 2: missing division by accum_steps
        loss.backward()
        total_loss += float(loss.item())

    optimizer.step()
    return total_loss / accum_steps
