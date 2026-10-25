# Challenge 10: Incorrect Gradient Accumulation

## Problem Statement
The gradient accumulation loop fails to divide the micro-batch loss by `accum_steps` (scaling the effective gradient by `accum_steps`x) and zeroes gradients at the wrong cadence, producing parameter updates that do not match full-batch training.

## Objective Acceptance Criteria
- Accumulated gradients over `k` micro-batches must match a single full-batch backward pass within `1e-6` (`float32`) / `1e-12` (`float64`).
- Parameter updates after `optimizer.step()` must match full-batch updates within `1e-6`.
