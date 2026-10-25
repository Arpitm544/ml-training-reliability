# Challenge 06: Training Cannot Resume Correctly

## Problem Statement
Checkpoint serialization only saves `model.state_dict()` and omits `optimizer.state_dict()`, `scheduler.state_dict()`, `epoch`, and `random_state`. Resuming training resets Adam moments, learning-rate schedule, and RNG streams, causing resumed training trajectories to diverge from uninterrupted runs.

## Objective Acceptance Criteria
- Saving at epoch `k` and resuming must produce identical weights and loss trajectory to an uninterrupted run within `1e-6`.
- Restored checkpoint must recover `epoch`, `optimizer_state`, `scheduler_state`, and `random_state`.
