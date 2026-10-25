"""Deterministic experiment runner seeding Python, NumPy, Torch, and DataLoader."""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def run_experiment(seed: int = 42) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x = torch.from_numpy(np.random.randn(64, 8).astype(np.float32))
    y = torch.from_numpy(np.random.randint(0, 3, size=(64,)).astype(np.int64))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True, generator=generator)

    model = nn.Sequential(nn.Linear(8, 16), nn.Dropout(0.2), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    for bx, by in loader:
        opt.zero_grad()
        loss = loss_fn(model(bx), by)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return {
        "losses": losses,
        "weights": model[0].weight.detach().clone(),
    }
