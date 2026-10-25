# Challenge 04: Excessive Memory Consumption

## Problem Statement
The training and evaluation loop retains full PyTorch autograd computation graphs by appending live loss tensors (`history.append(loss)` instead of `loss.item()`), omits `torch.no_grad()` during evaluation, and avoids `optimizer.zero_grad(set_to_none=True)` and micro-batch gradient accumulation. This causes linear memory growth with every training step.

## Objective Acceptance Criteria
- Recorded loss history must store scalar floats (`float`), not autograd-attached `torch.Tensor` nodes (`retained_graph_tensors == 0`).
- Evaluation passes must run with `torch.is_grad_enabled() == False` (`eval_graph_created == False`).
- Training with micro-batch gradient accumulation (`accum_steps=4`) must produce identical effective updates while releasing gradient buffers with `set_to_none=True`.
