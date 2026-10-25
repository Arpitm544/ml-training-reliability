"""Broken training/eval loop that leaks autograd graphs and skips zero_grad(set_to_none=True)."""

import torch
import torch.nn as nn


def run_training_and_eval(steps: int = 20, batch_size: int = 32, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(batch_size, 64)
    y = torch.randint(0, 10, (batch_size,))

    # Bug 1: retaining autograd-attached tensors in loss_history
    loss_history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=False)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        loss_history.append(loss)

    # Bug 2: evaluation without torch.no_grad() creates unnecessary graph
    model.eval()
    eval_logits = model(x)
    eval_loss = criterion(eval_logits, y)

    retained_graph_tensors = sum(
        1 for item in loss_history if isinstance(item, torch.Tensor) and item.requires_grad
    )
    return {
        "loss_history": loss_history,
        "retained_graph_tensors": retained_graph_tensors,
        "eval_has_grad_fn": eval_loss.grad_fn is not None,
        "grads_cleared_to_none": False,
    }
