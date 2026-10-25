# Challenge 09: Unstable Cross-Entropy Loss

## Problem Statement
Computing cross-entropy via naive `-log(softmax(logits))` overflows during `exp(logits)` for large positive logits and underflows to `log(0) = -inf` for large negative probabilities, yielding `NaN` or `inf` losses and broken gradients.

## Objective Acceptance Criteria
- Must return finite losses and finite gradients for logits with magnitude up to `1e4`.
- Must match `torch.nn.functional.cross_entropy` within `1e-5` (and `1e-12` in `float64`).
