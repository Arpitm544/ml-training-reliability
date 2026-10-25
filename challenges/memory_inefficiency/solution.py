"""Memory-efficient training/eval loop with graph cleanup, no_grad eval, and accumulation."""

import torch
import torch.nn as nn


def run_training_and_eval(
    steps: int = 20, batch_size: int = 32, accum_steps: int = 4, seed: int = 42
) -> dict:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(batch_size, 64)
    y = torch.randint(0, 10, (batch_size,))
    micro_bs = max(1, batch_size // accum_steps)

    loss_history = []
    optimizer.zero_grad(set_to_none=True)
    for _ in range(steps):
        step_loss = 0.0
        for i in range(accum_steps):
            start = i * micro_bs
            end = min(batch_size, start + micro_bs)
            if start >= end:
                break
            loss = criterion(model(x[start:end]), y[start:end]) / float(accum_steps)
            loss.backward()
            step_loss += float(loss.detach().item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_history.append(step_loss)

    model.eval()
    with torch.no_grad():
        eval_logits = model(x)
        eval_loss = criterion(eval_logits, y)

    retained_graph_tensors = sum(
        1 for item in loss_history if isinstance(item, torch.Tensor) and item.requires_grad
    )
    grads_cleared_to_none = all(p.grad is None for p in model.parameters())
    return {
        "loss_history": loss_history,
        "retained_graph_tensors": retained_graph_tensors,
        "eval_has_grad_fn": eval_loss.grad_fn is not None,
        "grads_cleared_to_none": grads_cleared_to_none,
    }
