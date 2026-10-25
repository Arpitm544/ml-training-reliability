"""Integration tests for full training pipelines, benchmarking, and reporting."""

from pathlib import Path

import pytest

from src.benchmarking.evaluator import (
    compare_benchmarks,
    generate_experiment_report,
    save_benchmark_plots,
)
from src.benchmarking.profiler import TrainingProfiler
from src.training.trainer import Trainer


def _base_config(name: str, model_cfg: dict, ds_cfg: dict, tmp_path: Path) -> dict:
    return {
        "experiment": {"name": name, "seed": 42, "output_dir": str(tmp_path / "experiments")},
        "model": model_cfg,
        "dataset": {
            **ds_cfg,
            "batch_size": 16,
            "val_split": 0.2,
            "data_dir": str(tmp_path / "data"),
            "allow_download": False,
            "synthetic": True,
            "max_train_samples": 64,
            "max_val_samples": 16,
            "max_test_samples": 16,
        },
        "training": {
            "epochs": 2,
            "learning_rate": 0.01,
            "optimizer": "adam",
            "scheduler": "cosine",
            "early_stopping_patience": 5,
            "device": "cpu",
        },
        "diagnostics": {"detect_nan": True, "monitor_gradients": True},
        "optimization": {
            "gradient_clipping": 1.0,
            "gradient_accumulation_steps": 1,
            "mixed_precision": False,
            "activation_checkpointing": False,
            "set_to_none": True,
        },
        "recovery": {"enabled": True, "max_retries": 2},
    }


def test_cnn_mnist_pipeline_and_report(tmp_path: Path):
    cfg = _base_config(
        "cnn_test",
        {"name": "cnn", "in_channels": 1, "num_classes": 10, "base_channels": 8},
        {"name": "mnist"},
        tmp_path,
    )
    summary = Trainer(cfg, enable_tensorboard=False).train()
    assert summary["status"] == "completed"
    assert summary["epochs_completed"] == 2
    assert Path(summary["best_checkpoint"]).exists()
    assert Path(summary["latest_checkpoint"]).exists()

    report_md = generate_experiment_report(
        tmp_path / "experiments" / "cnn_test", reports_dir=tmp_path / "reports"
    )
    assert report_md.exists()
    assert (tmp_path / "reports" / "cnn_test_curves.png").exists()


def test_mlp_covertype_pipeline_with_optimizations(tmp_path: Path):
    cfg = _base_config(
        "mlp_opt",
        {"name": "mlp", "input_dim": 54, "hidden_dims": [32, 16], "num_classes": 7},
        {"name": "covertype"},
        tmp_path,
    )
    cfg["optimization"]["gradient_accumulation_steps"] = 2
    cfg["optimization"]["mixed_precision"] = True
    cfg["optimization"]["activation_checkpointing"] = True

    summary = Trainer(cfg, enable_tensorboard=False).train()
    assert summary["status"] == "completed"
    assert summary["avg_throughput"] > 0


def test_transformer_shakespeare_pipeline(tmp_path: Path):
    cfg = _base_config(
        "tf_shakespeare",
        {"name": "transformer", "embed_dim": 16, "num_heads": 2, "num_layers": 1, "ffn_dim": 32},
        {"name": "tiny_shakespeare", "seq_len": 16},
        tmp_path,
    )
    summary = Trainer(cfg, enable_tensorboard=False).train()
    assert summary["status"] == "completed"
    assert summary["final_train_loss"] > 0.0


def test_resume_training_and_benchmark_comparison(tmp_path: Path):
    cfg1 = _base_config(
        "resume_run",
        {"name": "mlp", "input_dim": 54, "hidden_dims": [16], "num_classes": 7},
        {"name": "covertype"},
        tmp_path,
    )
    cfg1["training"]["epochs"] = 1
    s1 = Trainer(cfg1, enable_tensorboard=False).train()
    assert s1["epochs_completed"] == 1

    cfg1["training"]["epochs"] = 2
    s2 = Trainer(cfg1, enable_tensorboard=False).train(resume_from=s1["latest_checkpoint"])
    assert s2["epochs_completed"] == 1

    table = compare_benchmarks(s1, s2)
    assert "| Peak RSS Memory (MB) |" in table
    plot = save_benchmark_plots([s1, s2], tmp_path / "bench.png")
    assert plot.exists()


def test_profiler_profile_batch(tmp_path: Path):
    cfg = _base_config(
        "prof_run",
        {"name": "mlp", "input_dim": 54, "hidden_dims": [16], "num_classes": 7},
        {"name": "covertype"},
        tmp_path,
    )
    trainer = Trainer(cfg, enable_tensorboard=False)
    bx, _ = next(iter(trainer.data.train_loader))
    prof = TrainingProfiler(trainer.device)
    res = prof.profile_batch(trainer.model, bx)
    assert len(res["top_ops"]) > 0
