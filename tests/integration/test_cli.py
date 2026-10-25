"""Integration tests for all 9 mltrain CLI commands."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from src.cli import app

runner = CliRunner()


def _write_test_config(path: Path, name: str, lr: float = 0.01, epochs: int = 1, opt: str = "adam") -> Path:
    cfg = {
        "experiment": {"name": name, "seed": 42, "output_dir": str(path.parent / "experiments")},
        "model": {"name": "mlp", "input_dim": 54, "hidden_dims": [16], "num_classes": 7},
        "dataset": {
            "name": "covertype",
            "batch_size": 16,
            "val_split": 0.2,
            "data_dir": str(path.parent / "data"),
            "allow_download": False,
            "synthetic": True,
            "max_train_samples": 48,
            "max_val_samples": 16,
            "max_test_samples": 16,
        },
        "training": {
            "epochs": epochs,
            "learning_rate": lr,
            "optimizer": opt,
            "scheduler": "none",
            "early_stopping_patience": 5,
            "device": "cpu",
        },
        "diagnostics": {"detect_nan": True, "monitor_gradients": True},
        "optimization": {"gradient_clipping": 1.0, "gradient_accumulation_steps": 1, "set_to_none": True},
        "recovery": {"enabled": True, "max_retries": 2},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_cli_validate_softmax():
    res = runner.invoke(app, ["validate", "--component", "softmax"])
    assert res.exit_code == 0
    assert "Gradient check: PASSED" in res.stdout


def test_cli_train_resume_reproduce_report(tmp_path: Path):
    cfg_path = _write_test_config(tmp_path / "cfg.yaml", name="cli_run", epochs=1)
    r_train = runner.invoke(app, ["train", "--config", str(cfg_path)])
    assert r_train.exit_code == 0, r_train.stdout
    assert "Training completed" in r_train.stdout

    exp_dir = tmp_path / "experiments" / "cli_run"
    ckpt = exp_dir / "checkpoints" / "latest.pt"
    assert ckpt.exists()

    r_repro = runner.invoke(app, ["reproduce", "--experiment", str(exp_dir)])
    assert r_repro.exit_code == 0, r_repro.stdout
    assert '"passed": true' in r_repro.stdout

    r_report = runner.invoke(
        app, ["report", "--experiment", str(exp_dir), "--output-dir", str(tmp_path / "reports")]
    )
    assert r_report.exit_code == 0
    assert (tmp_path / "reports" / "cli_run_report.md").exists()

    # Bump epochs and resume
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["epochs"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r_resume = runner.invoke(app, ["resume", "--checkpoint", str(ckpt), "--config", str(cfg_path)])
    assert r_resume.exit_code == 0
    assert "Resumed and completed" in r_resume.stdout


def test_cli_benchmark_comparison(tmp_path: Path):
    base_cfg = _write_test_config(tmp_path / "base.yaml", name="cli_base", epochs=1)
    opt_cfg = _write_test_config(tmp_path / "opt.yaml", name="cli_opt", epochs=1)
    res = runner.invoke(
        app,
        [
            "benchmark",
            "--config",
            str(opt_cfg),
            "--baseline",
            str(base_cfg),
            "--report-dir",
            str(tmp_path / "reports"),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (tmp_path / "reports" / "benchmark_comparison.md").exists()
    assert (tmp_path / "reports" / "benchmark_comparison.png").exists()


def test_cli_diagnose_catches_unstable_training(tmp_path: Path):
    cfg_path = _write_test_config(tmp_path / "unstable.yaml", name="cli_unstable", lr=50.0, epochs=2, opt="sgd")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["optimization"]["gradient_clipping"] = None
    cfg["model"]["hidden_dims"] = [64, 64, 64]
    cfg["model"]["use_norm"] = False
    cfg["dataset"]["max_train_samples"] = 128
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res = runner.invoke(app, ["diagnose", "--config", str(cfg_path)])
    assert res.exit_code == 0
    assert "Numerical instability detected" in res.stdout


def test_cli_single_challenge():
    res = runner.invoke(app, ["challenge", "--name", "unstable_softmax"])
    assert res.exit_code == 0
    assert "PASS" in res.stdout
