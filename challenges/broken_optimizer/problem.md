# Challenge 05: Incorrect Adam Implementation

## Problem Statement
The custom Adam optimizer omits the first- and second-moment bias correction factors (`1 - beta1^t` and `1 - beta2^t`). As a result, early parameter updates are severely attenuated (by ~10x on step 1 for `beta1=0.9`, `beta2=0.999`) and diverge from PyTorch's reference `torch.optim.Adam`.

## Objective Acceptance Criteria
- Multi-step parameter updates in `float64` must match `torch.optim.Adam` within `1e-12` absolute error.
- Quadratic optimization must reach target convergence in <= 50 steps.
