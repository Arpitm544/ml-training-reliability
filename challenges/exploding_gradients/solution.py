"""Stabilized training step with calibrated learning rate and gradient norm clipping."""

import torch
import torch.nn as nn


def train_steps(steps: int = 30, seed: int = 42, max_grad_norm: float = 1.0) -> dict:
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(16, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(32, 16) * 5.0
    y = torch.randint(0, 4, (32,))

    losses = []
    max_post_clip_norm = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        post_norm = float(
            torch.sqrt(
                sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)
            ).item()
        )
        max_post_clip_norm = max(max_post_clip_norm, post_norm)
        optimizer.step()
        losses.append(float(loss.item()))

    return {
        "losses": losses,
        "weights_finite": all(torch.isfinite(p).all().item() for p in model.parameters()),
        "max_post_clip_norm": max_post_clip_norm,
    }
