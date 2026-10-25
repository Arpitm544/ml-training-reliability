"""Regression tests for failure recovery, exact reproducibility, and all 10 challenges."""

from pathlib import Path

from src.training.trainer import Trainer
from src.utils.challenge_runner import evaluate_all_challenges
from src.utils.reproducibility import compare_experiment_results


def _unstable_config(tmp_path: Path, recovery_enabled: bool, max_retries: int = 3) -> dict:
    return {
        "experiment": {
            "name": f"recovery_{recovery_enabled}_{max_retries}",
            "seed": 42,
            "output_dir": str(tmp_path / "experiments"),
        },
        "model": {
            "name": "mlp",
            "input_dim": 54,
            "hidden_dims": [64, 64, 64],
            "num_classes": 7,
            "dropout": 0.0,
            "use_norm": False,
        },
        "dataset": {
            "name": "covertype",
            "batch_size": 32,
            "val_split": 0.2,
            "data_dir": str(tmp_path / "data"),
            "allow_download": False,
            "synthetic": True,
            "max_train_samples": 128,
            "max_val_samples": 32,
            "max_test_samples": 32,
        },
        "training": {
            "epochs": 2,
            "learning_rate": 50.0,
            "optimizer": "sgd",
            "momentum": 0.9,
            "scheduler": "none",
            "early_stopping_patience": 5,
            "device": "cpu",
        },
        "diagnostics": {
            "detect_nan": True,
            "monitor_gradients": True,
            "exploding_grad_threshold": 50.0,
        },
        "optimization": {
            "gradient_clipping": None,
            "gradient_accumulation_steps": 1,
            "set_to_none": True,
        },
        "recovery": {
            "enabled": recovery_enabled,
            "max_retries": max_retries,
            "lr_decay_factor": 0.01,
            "enable_clipping_on_retry": True,
            "clip_value": 1.0,
        },
    }


def test_automatic_failure_recovery_recovers_training(tmp_path: Path):
    cfg = _unstable_config(tmp_path, recovery_enabled=True, max_retries=3)
    summary = Trainer(cfg, enable_tensorboard=False).train()
    assert len(summary["diagnostics"]) >= 1
    assert len(summary["recoveries"]) >= 1
    assert summary["status"] == "completed"
    assert summary["recovery_success"] is True


def test_failure_is_not_silently_hidden_when_recovery_disabled(tmp_path: Path):
    cfg = _unstable_config(tmp_path, recovery_enabled=False, max_retries=0)
    summary = Trainer(cfg, enable_tensorboard=False).train()
    assert summary["status"] == "failed"
    assert summary["error"] is not None
    assert len(summary["diagnostics"]) >= 1


def test_reproducibility_matches_within_tolerance(tmp_path: Path):
    cfg1 = {
        "experiment": {"name": "repro_a", "seed": 77, "output_dir": str(tmp_path / "experiments")},
        "model": {"name": "mlp", "input_dim": 54, "hidden_dims": [16], "num_classes": 7},
        "dataset": {
            "name": "covertype",
            "batch_size": 16,
            "val_split": 0.2,
            "data_dir": str(tmp_path / "data"),
            "allow_download": False,
            "synthetic": True,
            "max_train_samples": 64,
            "max_val_samples": 16,
            "max_test_samples": 16,
        },
        "training": {"epochs": 2, "learning_rate": 0.01, "optimizer": "adam", "device": "cpu"},
        "diagnostics": {"detect_nan": True, "monitor_gradients": True},
        "optimization": {"gradient_clipping": 1.0, "gradient_accumulation_steps": 1},
        "recovery": {"enabled": True},
    }
    cfg2 = {**cfg1, "experiment": {"name": "repro_b", "seed": 77, "output_dir": str(tmp_path / "experiments")}}

    s1 = Trainer(cfg1, enable_tensorboard=False).train()
    s2 = Trainer(cfg2, enable_tensorboard=False).train()
    comp = compare_experiment_results(s1, s2, loss_atol=1e-6, metric_atol=1e-5)
    assert comp["passed"] is True
    assert comp["loss_diff"] <= 1e-6


def test_all_ten_engineering_challenges_fail_broken_and_pass_solution():
    results = evaluate_all_challenges("challenges")
    assert len(results) == 10
    for res in results:
        assert res.broken_failed, f"Challenge {res.name} broken.py unexpectedly passed!"
        assert res.solution_passed, f"Challenge {res.name} solution.py failed!"
