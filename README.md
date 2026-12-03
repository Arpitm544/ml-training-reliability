# ML Training Reliability & Numerical Debugging Framework (`mltrain`)

A Python and PyTorch machine learning engineering framework focused on **numerical correctness, failure detection, checkpoint recovery, reproducibility, memory efficiency, and objective benchmarking** across Apple Silicon (MPS) and CPU.

## System Architecture

```text
CLI / YAML Configuration (Typer + PyYAML)
          │
          ▼
   Experiment Manager & Reproducibility Manifest
          │
          ▼
     Data Pipeline (MNIST · UCI Covertype · Tiny Shakespeare)
          │
          ▼
    Model Registry (MLP · CNN · TransformerLM + Custom Math Ops)
          │
          ▼
    Training Engine (Accumulation · Clipping · Mixed Precision)
          │
    ┌─────┼──────────────┐
    ▼     ▼              ▼
 Numerical  Gradient    Performance
 Debugger   Monitor     Profiler
    │     │              │
    └─────┼──────────────┘
          ▼
   Failure Analyzer (Confirmed Failures vs. Suspected Causes)
          │
          ▼
   Recovery Manager (Safe Checkpoint Rollback · LR Decay · Clipping)
          │
          ▼
   Evaluation Engine & Benchmark Reports (Markdown · Matplotlib · TensorBoard)
```

## Key Features

### 1. Multi-Domain Data Pipeline (`src/data/`)
- **MNIST** (54,000 train / 6,000 val / 10,000 test) for image classification (`CNN`)
- **UCI Covertype** (444,474 train / 49,386 val / 87,152 test) for tabular classification (`MLP`)
- **Tiny Shakespeare** (28,232 train / 3,136 val / 3,484 test sequences) for next-token prediction (`TransformerLM`)
- Leak-free train-only standardization, deterministic splits/shuffling, and automated data validation (`PASSED/FAILED`).

### 2. Custom Mathematical Components & Architectures (`src/models/`, `src/training/`)
Implemented from first principles and verified in `float64` against PyTorch references and central finite differences:
- `CustomLinear` (`LinearFunction` with explicit `autograd.Function` forward/backward)
- `stable_softmax` & `stable_log_softmax` (max-subtraction stabilization)
- `CustomCrossEntropyLoss` (log-sum-exp formulation, 2D & 3D sequence targets)
- `CustomLayerNorm`
- `CustomMultiheadAttention` (scaled dot-product with 2D/3D/4D causal & additive masking)
- `CustomSGDMomentum` & `CustomAdam` (exact moment bias correction)
- Three complete architectures: `MLP`, `CNN`, and `TransformerLM` (with optional `torch.utils.checkpoint` activation checkpointing).

### 3. Numerical Failure Detection & Finite-Difference Validation (`src/diagnostics/`)
- PyTorch forward & full backward hooks (`NaNDetector`, `GradientMonitor`) detecting NaN/Inf tensors, non-finite losses, exploding/vanishing gradients, overflow risk, dead ReLU neurons, and tensor shape mismatches.
- `FailureAnalyzer` strictly separates **confirmed failures** from **suspected root causes** and emits actionable remediation steps.
- `numerical_checker.py` validates gradients using central finite differences in `float64`:
  $$f'(x) \approx \frac{f(x + \epsilon) - f(x - \epsilon)}{2\epsilon}$$

### 4. 10 ML Engineering Challenges (`challenges/`)
Each challenge includes `problem.md`, `broken.py`, `solution.py`, `evaluation.yaml`, `test_correctness.py`, and `test_performance.py`, verified so `broken.py` fails tests and `solution.py` passes:
1. `unstable_softmax` — Softmax numerical overflow
2. `exploding_gradients` — Exploding gradients & LR stabilization
3. `incorrect_backpropagation` — Custom `autograd.Function` gradient fix
4. `memory_inefficiency` — Graph retention cleanup, `torch.no_grad()`, `set_to_none=True`, and accumulation
5. `broken_optimizer` — Adam moment bias correction
6. `broken_checkpoint_resume` — Complete state restoration (model, optimizer, scheduler, RNG)
7. `non_reproducible_experiments` — Seed & DataLoader determinism
8. `incorrect_attention_masking` — Causal masking prior to softmax without future-token leakage
9. `unstable_cross_entropy` — Log-sum-exp cross-entropy stabilization
10. `incorrect_gradient_accumulation` — Micro-batch loss scaling & zero-grad cadence

### 5. Training Optimizations, Benchmarking & Recovery (`src/optimization/`, `src/benchmarking/`, `src/recovery/`)
- **7 Optimization Techniques**: Gradient accumulation, gradient norm clipping, hardware-aware mixed precision (`MPS`/`CUDA`/`CPU`), activation checkpointing, DataLoader tuning, `torch.no_grad()` inference, and `optimizer.zero_grad(set_to_none=True)`.
- **Automatic Recovery**: Maintains a healthy rollback checkpoint (`safe.pt`), restores model/optimizer/scheduler/RNG state on confirmed failure, applies progressive LR decay and gradient clipping, and enforces retry limits without silently hiding failures.
- **Benchmarking**: Tracks epoch time, throughput (`samples/s`), inference latency (`ms/batch`), peak RSS/device memory, model size, and generates Markdown tables + Matplotlib charts in `reports/`.

## Setup

Use Python 3.11 and run from the repository root. The first training runs
download their datasets. Gradient validation uses small local tensors.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

## Reproduce the results

### Validate the gradients

From the repository root with the virtual environment active:

```sh
mltrain validate --component all
mltrain challenge --all
```

Compare the six maximum absolute errors with the table below.

### Compare baseline and optimized MNIST training

```sh
mltrain benchmark --config configs/optimized_training.yaml --baseline configs/baseline.yaml --report-dir reports/local
```

Open `reports/local/benchmark_comparison.md` and
`reports/local/benchmark_comparison.png`. The configurations select the device
automatically. A fresh checkout on Apple Silicon (MPS, PyTorch 2.15.0)
completed all three epochs with 54,000 training samples per configuration:

| Configuration | Validation accuracy | Test accuracy | Samples/sec |
| --- | ---: | ---: | ---: |
| Baseline | 83.68% | 85.63% | 1,241.4 |
| Optimized | 80.53% | 82.23% | 969.5 |

These measurements describe this run. Throughput depends on the device,
runtime, and system load. PyTorch also reports that some MPS operations are
nondeterministic. A separate two-epoch CPU check on 1,024 real MNIST training
samples replayed with zero difference in validation loss, accuracy, and the
training-loss curve.

### Trigger a numerical failure and replay the recovery

```sh
mltrain diagnose --config configs/unstable_training.yaml
mltrain train --config configs/unstable_training.yaml
mltrain reproduce --experiment unstable_training_demo
```

The diagnostic run disables recovery so you can see the failure. Training with
the same YAML enables checkpoint rollback. The replay compares validation loss,
accuracy, and the training-loss curve against the preceding run.

A fresh checkout on Apple Silicon (CPU, Python 3.11.18, PyTorch 2.15.0,
scikit-learn 1.9.1) completed all five epochs after one rollback. The run
reached **63.28% validation accuracy**, **58.40% test accuracy**, and **0.9778
validation loss**. The replay reported zero difference in validation loss,
accuracy, and the training-loss curve. The
[published Covertype report](reports/unstable_training_demo_report.md) records
an earlier run. Its scores depend on the original data pipeline and runtime.

## Published results (Apple M2 Air, MPS and CPU)

### Numerical gradient checks
| Component | Status | Max Absolute Error (`float64`) |
| --- | --- | ---: |
| Custom Linear Layer | PASSED | `6.91e-11` |
| Custom Softmax | PASSED | `1.70e-10` |
| Custom Cross-Entropy Loss | PASSED | `1.57e-10` |
| Custom LayerNorm | PASSED | `1.25e-09` |
| Custom Attention Mechanism | PASSED | `5.88e-10` |
| Custom Optimizers (Adam & SGD+Momentum) | PASSED | `0.00e+00` |

### Generated Reports (`reports/`)
- [benchmark_comparison.md](reports/benchmark_comparison.md) & [benchmark_comparison.png](reports/benchmark_comparison.png) — MNIST CNN baseline vs. optimized (3 epochs on Apple `mps`, 54,000 training samples: baseline `84.45%` val / `85.32%` test accuracy at `1207.0 samples/s`; optimized `80.78%` val / `81.88%` test accuracy at `1215.0 samples/s`).
- [mnist_baseline_report.md](reports/mnist_baseline_report.md) — MNIST CNN baseline run on `mps`.
- [mnist_optimized_report.md](reports/mnist_optimized_report.md) — MNIST CNN optimized run on `mps`.
- [unstable_training_demo_report.md](reports/unstable_training_demo_report.md) — UCI Covertype MLP (`lr=5.0`, no clipping) failure detection at Epoch 1 Batch 9 followed by automatic checkpoint rollback (`lr=0.5`, `clip=1.0`) and successful recovery (`47.85%` val / `46.09%` test accuracy; `0.0` loss diff upon `mltrain reproduce`).
- [shakespeare_transformer_report.md](reports/shakespeare_transformer_report.md) — Tiny Shakespeare `TransformerLM` run on `mps` (`val_loss=2.6654`).

## Testing & CI

```bash
pytest --cov=src --cov-report=term-missing --cov-fail-under=85
```

GitHub Actions (`.github/workflows/tests.yml`) runs `mltrain validate --component all`, `mltrain challenge --all`, and the full `pytest` suite across Python `3.10` and `3.11` with an 85% coverage gate. See [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md) for the coding-agent engineering and verification log.
