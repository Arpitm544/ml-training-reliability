# Coding Agent Workflow & Verification Log

This document records how AI coding agents were used during the design, implementation, debugging, and verification of `ml-training-reliability`, along with the independent verification steps performed to validate correctness rather than accepting generated code blindly.

## Verification Principles
1. **Mathematical ground truth over plausibility**: Every custom PyTorch layer (`CustomLinear`, `stable_softmax`, `CustomCrossEntropyLoss`, `CustomLayerNorm`, `CustomMultiheadAttention`) and optimizer (`CustomAdam`, `CustomSGDMomentum`) was verified in `float64` against central finite-difference gradients and PyTorch reference operators.
2. **Fail-before-fix enforcement**: Every ML engineering challenge in `challenges/` was verified by running its `test_correctness.py` and `test_performance.py` against `broken.py` (confirming failure) and `solution.py` (confirming pass).
3. **End-to-end execution**: All CLI commands, dataset pipelines, failure diagnostics, checkpoint recovery, and benchmarks were executed directly on Apple M2 (CPU and MPS) and measured with real timings and memory stats.

---

## Agent-Assisted Engineering Log

### 1. Custom `autograd.Function` Linear Layer (`src/models/custom_components.py`)
- **Original Problem**: Implementing an explicit `torch.autograd.Function` for `y = x @ W^T + b` that supports arbitrary leading batch/sequence dimensions (2D tabular inputs as well as 3D Transformer sequence tensors `(B, T, D)`).
- **Proposed Solution**: Flattened leading dimensions (`x.reshape(-1, x.shape[-1])` and `grad_output.reshape(-1, grad_output.shape[-1])`) inside `LinearFunction.backward()` before computing `grad_weight = g_2d.t().matmul(x_2d)` and `grad_bias = g_2d.sum(dim=0)`.
- **Validation Method**: Central finite-difference gradient check in `float64` (`src/diagnostics/numerical_checker.py`) plus direct comparison against `torch.nn.functional.linear`.
- **Actual Result**: Passed with max absolute error `6.91e-11` in `float64` finite-difference checking and `< 1e-12` against `nn.Linear`.

### 2. Multi-Head Attention Causal Masking & Broadcasting (`src/models/custom_components.py`, Challenge 08)
- **Original Problem**: Supporting 2D `(T, T)`, 3D `(B, T, T)`, and 4D `(B, H, T, T)` boolean or additive attention masks without broadcasting bugs or future-token leakage.
- **Proposed Solution**: Normalized mask dimensionality via `unsqueeze` prior to `scores.masked_fill(mask, float("-inf"))` before `stable_softmax`.
- **Validation Method**: Perturbation invariance tests modifying tokens at `t >= 3` and verifying outputs at `t < 3` remain unchanged (`atol=1e-6`), plus `float64` finite-difference checks on `CustomMultiheadAttention`.
- **Actual Result**: Zero future-token leakage confirmed; finite-difference gradient check passed with max error `5.88e-10`.

### 3. Challenge Pytest Collection Conflict (`pyproject.toml`)
- **Original Problem**: Running `pytest` across both `tests/` and `challenges/` raised 18 `import file mismatch` errors because each challenge directory had identically named `test_correctness.py` and `test_performance.py` modules without package `__init__.py` files.
- **Proposed Solution**: Configured `addopts = "-v --import-mode=importlib"` in `pyproject.toml` so pytest imports test modules by unique file path rather than top-level module name.
- **Validation Method**: Executed `pytest --cov=src --cov-report=term-missing` across the entire repository.
- **Actual Result**: All collection errors resolved; full suite ran cleanly across `tests/` and all 10 `challenges/`.

### 4. Hardware-Aware Mixed Precision & Recovery Engine (`src/optimization/mixed_precision.py`, `src/recovery/recovery_manager.py`)
- **Original Problem**: CUDA-centric AMP (`torch.cuda.amp.GradScaler`) fails or behaves inconsistently on Apple Silicon (M2 MPS) and CPU-only CI runners; furthermore, unstable runs that explode on batch 1 need a valid initial state to roll back to.
- **Proposed Solution**: Built `MixedPrecisionContext` using `torch.amp.autocast(device_type=...)` with `bfloat16` on CPU, `float16` on MPS/CUDA, and `GradScaler` gated strictly to CUDA. In `Trainer.train()`, persisted an initial `latest.pt` checkpoint at `epoch=0` prior to batch 1 so `RecoveryManager` can always roll back, decay learning rate, and enable gradient clipping on retry.
- **Validation Method**: Regression tests (`tests/regression/test_recovery_and_reproducibility.py`) testing both automatic recovery on an exploding LR=50.0 SGD run and explicit failure reporting when recovery is disabled.
- **Actual Result**: Unstable run recovered automatically on retry 1 and completed training; disabled-recovery run surfaced the exact confirmed failure without silently hiding it.
