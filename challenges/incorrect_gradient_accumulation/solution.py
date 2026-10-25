"""Reference gradient accumulation matching exact full-batch gradient and step semantics."""

import torch
import torch.nn as nn


def accumulated_step(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor, accum_steps: int = 4) -> float:
    criterion = nn.CrossEntropyLoss()
    micro_bs = x.size(0) // accum_steps
    total_loss = 0.0

    optimizer.zero_grad(set_to_none=True)
    for i in range(accum_steps):
        bx = x[i * micro_bs : (i + 1) * micro_bs]
        by = y[i * micro_bs : (i + 1) * micro_bs]
        loss = criterion(model(bx), by) / float(accum_steps)
        loss.backward()
        total_loss += float(loss.item())

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total_loss
