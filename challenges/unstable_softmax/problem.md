# Challenge 01: Softmax Numerical Overflow

## Problem Statement
The current softmax implementation computes `exp(x) / sum(exp(x))` directly on unshifted logits. When logits have large magnitudes (e.g., `x = [1000.0, 1001.0, 1002.0]`), `torch.exp(x)` overflows to `inf`, producing `inf / inf = NaN`.

## Objective Acceptance Criteria
- Output probabilities must be finite (`torch.isfinite`) for extreme positive and negative logits (`[-1e4, +1e4]`).
- Probabilities along `dim` must sum to `1.0` within `1e-6`.
- Results must match `torch.softmax` within `1e-6` absolute error.
- Throughput on 1024x1000 logits must remain within 2x of naive/PyTorch baseline.
