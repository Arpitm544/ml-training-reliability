# Challenge 02: Exploding Gradients

## Problem Statement
A deep MLP trained with an aggressive learning rate (`lr=5.0`) and no gradient clipping suffers from exploding gradients, resulting in `NaN`/`Inf` weights and diverging loss within a few steps.

## Objective Acceptance Criteria
- Training for 30 steps on high-magnitude inputs must produce finite losses and weights.
- Final loss must decrease relative to step 0 loss.
- Maximum gradient norm after clipping must be bounded by `max_grad_norm` (e.g., `1.0`).
