# Challenge 03: Incorrect Backpropagation

## Problem Statement
A custom `autograd.Function` for an affine linear layer (`y = x @ W^T + b`) produces incorrect gradients during `backward()`, causing finite-difference gradient checks to fail and optimization to diverge. Specifically, `grad_weight` uses the wrong transpose order and `grad_bias` fails to sum over the batch dimension properly.

## Objective Acceptance Criteria
- Analytical autograd gradients w.r.t. `x`, `weight`, and `bias` must match central finite-difference gradients in `float64` within `1e-6`.
- Forward outputs must match `torch.nn.functional.linear` within `1e-12` in `float64`.
