# Challenge 07: Non-Reproducible Experiments

## Problem Statement
Repeated runs with the same `seed` produce different losses and final model parameters because NumPy RNG, DataLoader shuffling `Generator`, and Dropout randomness are not seeded consistently.

## Objective Acceptance Criteria
- Two independent invocations of `run_experiment(seed=42)` must yield identical loss curves and final weights (`max_abs_diff == 0.0` or `< 1e-7`).
- Shuffled batch ordering must be identical across runs with the same seed.
