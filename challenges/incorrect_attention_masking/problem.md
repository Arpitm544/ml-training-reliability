# Challenge 08: Incorrect Attention Masking

## Problem Statement
The causal self-attention implementation masks future positions after `softmax` (multiplying weights by zero without renormalizing) or broadcasts the mask along the wrong dimension, leaking future token information into earlier positions and breaking probability normalization.

## Objective Acceptance Criteria
- Future positions (`j > i`) must receive exact `0.0` attention weight.
- Attention weights along the key dimension must remain valid probability distributions summing to `1.0` (`atol=1e-6`).
- Modifying future tokens (`t > i`) must not change the attention output at position `i` (`max_abs_diff <= 1e-6`).
