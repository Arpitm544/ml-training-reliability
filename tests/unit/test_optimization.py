"""Unit tests for training optimizations, diagnostics, checkpointing, and recovery."""

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.diagnostics.failure_analyzer import FailureAnalyzer
from src.diagnostics.gradient_monitor import GradientMonitor
from src.diagnostics.nan_detector import NaNDetector, validate_tensor_shape
from src.optimization.gradient_accumulation import GradientAccumulator
from src.optimization.gradient_clipping import clip_gradients
from src.optimization.mixed_precision import MixedPrecisionContext, efficient_dataloader_kwargs, inference_no_grad
from src.recovery.recovery_manager import RecoveryManager
from src.training.checkpoint import load_checkpoint, save_checkpoint


def test_gradient_accumulator_matches_full_batch():
    torch.manual_seed(0)
    m_full = nn.Linear(8, 3)
    m_acc = copy.deepcopy(m_full)
    opt_f = torch.optim.SGD(m_full.parameters(), lr=0.1)
    opt_a = torch.optim.SGD(m_acc.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(16, 8)
    y = torch.randint(0, 3, (16,))

    opt_f.zero_grad()
    loss_fn(m_full(x), y).backward()
    opt_f.step()

    acc = GradientAccumulator(steps=4, set_to_none=True)
    acc.zero_grad(opt_a)
    for i in range(4):
        bx = x[i * 4 : (i + 1) * 4]
        by = y[i * 4 : (i + 1) * 4]
        loss = acc.scale_loss(loss_fn(m_acc(bx), by))
        loss.backward()
        if acc.should_step(i, 4):
            opt_a.step()
            acc.zero_grad(opt_a)

    assert torch.allclose(m_full.weight, m_acc.weight, atol=1e-6)
    assert all(p.grad is None for p in m_acc.parameters())


def test_clip_gradients_bounds_norm():
    m = nn.Linear(4, 2)
    x = torch.ones(2, 4) * 100.0
    m(x).sum().backward()
    pre_norm = clip_gradients(m, max_norm=0.5)
    assert pre_norm is not None and pre_norm > 0.5
    post_norm = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in m.parameters())).item())
    assert post_norm <= 0.5 + 1e-5


def test_mixed_precision_and_inference_no_grad():
    ctx = MixedPrecisionContext(enabled=True, device=torch.device("cpu"))
    m = nn.Linear(4, 2)
    with ctx.autocast():
        out = m(torch.randn(2, 4))
    assert out.shape == (2, 2)

    with inference_no_grad():
        eval_out = m(torch.randn(2, 4))
    assert eval_out.grad_fn is None

    dl_kwargs = efficient_dataloader_kwargs(torch.device("cpu"), num_workers=0)
    assert dl_kwargs["pin_memory"] is False


def test_nan_detector_hooks_and_shape_check():
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    detector = NaNDetector(overflow_threshold=10.0, dead_neuron_threshold=0.9)
    detector.attach(m)

    # Dead neurons via negative bias
    with torch.no_grad():
        m[0].weight.zero_()
        m[0].bias.fill_(-5.0)
    out = m(torch.randn(4, 4))
    assert any(a.failure_type == "Dead neurons suspected" for a in detector.anomalies)

    # NaN forward detection
    detector.clear_step()
    m(torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]))
    assert detector.has_confirmed_failure()

    # Shape check
    shape_err = validate_tensor_shape(torch.zeros(2, 3), (2, 4), name="input")
    assert shape_err is not None and shape_err.severity == "CONFIRMED"
    detector.detach()


def test_gradient_monitor_exploding_vanishing_and_nan():
    m = nn.Linear(4, 2)
    mon = GradientMonitor(exploding_threshold=5.0, vanishing_threshold=1e-4, vanishing_patience=2)

    m.weight.grad = torch.ones_like(m.weight) * 10.0
    mon.inspect_gradients(m)
    assert any(a.alert_type == "Exploding gradient" for a in mon.alerts)

    m.weight.grad = torch.ones_like(m.weight) * 1e-6
    mon.inspect_gradients(m)
    mon.inspect_gradients(m)
    assert any(a.alert_type == "Vanishing gradient" for a in mon.alerts)

    m.weight.grad = torch.tensor([[float("nan"), 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    mon.inspect_gradients(m)
    assert mon.has_confirmed_failure()


def test_failure_analyzer_distinguishes_confirmed_and_suspected():
    nd = NaNDetector()
    nd.check_loss(float("nan"))
    gm = GradientMonitor()
    analyzer = FailureAnalyzer()
    event = analyzer.analyze(
        epoch=2,
        batch=10,
        learning_rate=0.5,
        nan_detector=nd,
        grad_monitor=gm,
        gradient_clipping=None,
    )
    assert event is not None
    assert event.is_fatal
    assert len(event.confirmed_failures) >= 1
    assert len(event.suspected_causes) >= 1
    report = event.format_report()
    assert "Confirmed failures:" in report
    assert "Suspected causes:" in report


def test_checkpoint_and_recovery_manager(tmp_path: Path):
    m = nn.Linear(4, 2)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    ckpt_path = save_checkpoint(tmp_path / "ckpt.pt", epoch=2, model=m, optimizer=opt, scheduler=sched, loss=0.5)

    with torch.no_grad():
        m.weight.fill_(999.0)

    nd = NaNDetector()
    nd.check_loss(float("inf"))
    event = FailureAnalyzer().analyze(3, 1, 0.1, nd, GradientMonitor(), None)
    assert event is not None

    rec = RecoveryManager(enabled=True, max_retries=2, lr_decay_factor=0.5, clip_value=1.0)
    info = rec.recover(ckpt_path, m, opt, sched, None, event)
    assert info["restored_epoch"] == 2
    assert info["new_lr"] == pytest.approx(0.05)
    assert info["gradient_clipping"] == 1.0
    assert not torch.allclose(m.weight, torch.full_like(m.weight, 999.0))

    # Reload directly verifies state
    loaded = load_checkpoint(ckpt_path, m, opt, sched)
    assert loaded["epoch"] == 2
