"""Broken training step with overly high LR and missing gradient clipping."""

import torch
import torch.nn as nn


def train_steps(steps: int = 30, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(16, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=5.0, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(32, 16) * 5.0
    y = torch.randint(0, 4, (32,))

    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return {
        "losses": losses,
        "weights_finite": all(torch.isfinite(p).all().item() for p in model.parameters()),
    }
