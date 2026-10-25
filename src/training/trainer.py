"""Configurable, reliability-aware ML training engine."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

from src.benchmarking.evaluator import evaluate_model
from src.benchmarking.memory_tracker import MemoryTracker, compute_model_size_mb
from src.benchmarking.profiler import TrainingProfiler, measure_inference_latency
from src.data.datasets import DatasetBundle, format_dataset_summary, load_dataset
from src.diagnostics.failure_analyzer import DiagnosticEvent, FailureAnalyzer
from src.diagnostics.gradient_monitor import GradientMonitor
from src.diagnostics.nan_detector import NaNDetector
from src.models.registry import build_model
from src.optimization.gradient_accumulation import GradientAccumulator
from src.optimization.gradient_clipping import clip_gradients
from src.optimization.mixed_precision import MixedPrecisionContext
from src.recovery.recovery_manager import RecoveryManager
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import build_loss_fn
from src.training.optimizer import build_optimizer, build_scheduler
from src.utils.logger import ExperimentLogger, get_logger
from src.utils.reproducibility import (
    capture_environment_metadata,
    resolve_device,
    set_seed,
)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML experiment configuration file."""
    with open(Path(config_path), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {config_path} must be a YAML mapping.")
    return data


class Trainer:
    """Reusable training engine with diagnostics, optimization, profiling, and recovery."""

    def __init__(
        self,
        config: Dict[str, Any],
        dataset_bundle: Optional[DatasetBundle] = None,
        enable_tensorboard: bool = True,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.logger = get_logger("mltrain.trainer")

        exp_cfg = self.config.get("experiment", {})
        self.exp_name = str(exp_cfg.get("name", "experiment"))
        self.seed = int(exp_cfg.get("seed", 42))
        output_root = Path(exp_cfg.get("output_dir", "experiments"))
        self.exp_dir = output_root / self.exp_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        set_seed(self.seed)

        train_cfg = self.config.get("training", {})
        self.device = resolve_device(str(train_cfg.get("device", "auto")))
        self.epochs = int(train_cfg.get("epochs", 5))
        self.early_stopping_patience = int(train_cfg.get("early_stopping_patience", 5))
        self.checkpoint_dir = Path(
            train_cfg.get("checkpoint_dir", str(self.exp_dir / "checkpoints"))
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Dataset
        ds_cfg = self.config.get("dataset", {})
        if dataset_bundle is not None:
            self.data = dataset_bundle
        else:
            self.data = load_dataset(
                name=str(ds_cfg.get("name", "mnist")),
                batch_size=int(ds_cfg.get("batch_size", 64)),
                val_split=float(ds_cfg.get("val_split", 0.1)),
                seed=self.seed,
                data_dir=ds_cfg.get("data_dir", "data"),
                num_workers=int(ds_cfg.get("num_workers", 0)),
                allow_download=bool(ds_cfg.get("allow_download", True)),
                synthetic=bool(ds_cfg.get("synthetic", False)),
                seq_len=int(ds_cfg.get("seq_len", 64)),
                max_train_samples=ds_cfg.get("max_train_samples"),
                max_val_samples=ds_cfg.get("max_val_samples"),
                max_test_samples=ds_cfg.get("max_test_samples"),
            )

        # Model
        model_cfg = dict(self.config.get("model", {"name": "cnn"}))
        if self.data.tokenizer is not None and str(model_cfg.get("name", "")).lower() == "transformer":
            model_cfg["vocab_size"] = self.data.tokenizer.vocab_size
        elif "num_classes" not in model_cfg and str(model_cfg.get("name", "")).lower() != "transformer":
            model_cfg["num_classes"] = self.data.num_classes

        opt_cfg = self.config.get("optimization", {})
        self.gradient_clipping: Optional[float] = opt_cfg.get("gradient_clipping")
        if self.gradient_clipping is not None:
            self.gradient_clipping = float(self.gradient_clipping)
        self.accum = GradientAccumulator(
            steps=int(opt_cfg.get("gradient_accumulation_steps", 1)),
            set_to_none=bool(opt_cfg.get("set_to_none", True)),
        )
        self.amp = MixedPrecisionContext(
            enabled=bool(opt_cfg.get("mixed_precision", False)),
            device=self.device,
        )

        self.model = build_model(
            model_cfg,
            activation_checkpointing=bool(opt_cfg.get("activation_checkpointing", False)),
        ).to(self.device)

        self.criterion = build_loss_fn(str(train_cfg.get("loss", "custom_cross_entropy")))
        self.optimizer = build_optimizer(self.model, train_cfg)
        self.scheduler = build_scheduler(self.optimizer, train_cfg)

        # Diagnostics & recovery
        diag_cfg = self.config.get("diagnostics", {})
        self.nan_detector = NaNDetector(
            overflow_threshold=float(diag_cfg.get("overflow_threshold", 1e4)),
            dead_neuron_threshold=float(diag_cfg.get("dead_neuron_threshold", 0.95)),
            enabled=bool(diag_cfg.get("detect_nan", True)),
        )
        self.grad_monitor = GradientMonitor(
            exploding_threshold=float(diag_cfg.get("exploding_grad_threshold", 100.0)),
            vanishing_threshold=float(diag_cfg.get("vanishing_grad_threshold", 1e-7)),
            enabled=bool(diag_cfg.get("monitor_gradients", True)),
        )
        self.analyzer = FailureAnalyzer()

        rec_cfg = self.config.get("recovery", {})
        self.recovery_manager = RecoveryManager(
            enabled=bool(rec_cfg.get("enabled", True)),
            max_retries=int(rec_cfg.get("max_retries", 3)),
            lr_decay_factor=float(rec_cfg.get("lr_decay_factor", 0.5)),
            enable_clipping_on_retry=bool(rec_cfg.get("enable_clipping_on_retry", True)),
            clip_value=float(rec_cfg.get("clip_value", 1.0)),
        )

        self.memory_tracker = MemoryTracker(self.device)
        self.profiler = TrainingProfiler(self.device)
        self.exp_logger = ExperimentLogger(self.exp_dir, enable_tensorboard=enable_tensorboard)
        self.diagnostic_events: List[DiagnosticEvent] = []

    def _save_manifest(self) -> None:
        manifest = {
            "experiment_name": self.exp_name,
            "seed": self.seed,
            "config": self.config,
            "environment": capture_environment_metadata(),
            "dataset": {
                "name": self.data.name,
                "task_type": self.data.task_type,
                "train_samples": self.data.train_samples,
                "val_samples": self.data.val_samples,
                "test_samples": self.data.test_samples,
                "batch_size": self.data.batch_size,
                "is_synthetic": self.data.is_synthetic,
            },
            "device": str(self.device),
        }
        self.exp_logger.save_json("manifest.json", manifest)
        with open(self.exp_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(self.config, f, sort_keys=False)

    def train(self, resume_from: Optional[str | Path] = None) -> Dict[str, Any]:
        """Execute full training loop with diagnostics, checkpointing, and recovery."""
        self._save_manifest()
        self.nan_detector.attach(self.model)
        self.memory_tracker.reset_peak()

        start_epoch = 1
        best_val_loss = float("inf")
        patience_counter = 0
        latest_ckpt = self.checkpoint_dir / "latest.pt"
        safe_ckpt = self.checkpoint_dir / "safe.pt"
        best_ckpt = self.checkpoint_dir / "best.pt"

        if resume_from is not None:
            ckpt = load_checkpoint(
                resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                restore_random_state=True,
                map_location=self.device,
            )
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("loss", float("inf")))
            save_checkpoint(
                safe_ckpt,
                epoch=int(ckpt.get("epoch", 0)),
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                loss=best_val_loss,
            )
        else:
            # Persist valid initial checkpoint before step 1 for rollback capability
            save_checkpoint(
                latest_ckpt,
                epoch=0,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                loss=float("inf"),
            )
            save_checkpoint(
                safe_ckpt,
                epoch=0,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                loss=float("inf"),
            )

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "grad_norm": [],
            "epoch_time_s": [],
            "throughput": [],
        }
        status = "completed"
        error_message: Optional[str] = None

        try:
            epoch = start_epoch
            while epoch <= self.epochs:
                self.model.train()
                self.profiler.start_epoch()
                self.accum.zero_grad(self.optimizer)

                running_loss = 0.0
                seen_samples = 0
                total_batches = len(self.data.train_loader)
                epoch_grad_norms: List[float] = []
                epoch_failed = False
                epoch_had_warnings = False

                for batch_idx, (x, y) in enumerate(self.data.train_loader):
                    self.nan_detector.clear_step()
                    x = x.to(self.device)
                    y = y.to(self.device)

                    with self.amp.autocast():
                        logits = self.model(x)
                        loss = self.criterion(logits, y)

                    self.nan_detector.check_loss(loss)

                    rem = total_batches - (batch_idx - (batch_idx % self.accum.steps))
                    window = min(self.accum.steps, rem)
                    scaled_loss = self.accum.scale_loss(loss, window_size=window)
                    self.amp.backward(scaled_loss)

                    self.grad_monitor.inspect_gradients(self.model)
                    current_lr = float(self.optimizer.param_groups[0]["lr"])
                    event = self.analyzer.analyze(
                        epoch=epoch,
                        batch=batch_idx + 1,
                        learning_rate=current_lr,
                        nan_detector=self.nan_detector,
                        grad_monitor=self.grad_monitor,
                        gradient_clipping=self.gradient_clipping,
                    )

                    if event is not None and not event.is_fatal:
                        if not epoch_had_warnings:
                            self.diagnostic_events.append(event)
                            epoch_had_warnings = True

                    if event is not None and event.is_fatal:
                        self.diagnostic_events.append(event)
                        self.logger.error("\n%s", event.format_report())
                        if self.recovery_manager.can_recover(safe_ckpt):
                            rec_info = self.recovery_manager.recover(
                                checkpoint_path=safe_ckpt,
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                current_clipping=self.gradient_clipping,
                                diagnostic=event,
                                map_location=self.device,
                            )
                            self.gradient_clipping = rec_info["gradient_clipping"]
                            self.accum.zero_grad(self.optimizer)
                            self.logger.warning(
                                "Recovered from failure (attempt %d): restored epoch %d, lr=%.6g, clip=%s",
                                rec_info["attempt"],
                                rec_info["restored_epoch"],
                                rec_info["new_lr"],
                                rec_info["gradient_clipping"],
                            )
                            epoch_failed = True
                            break
                        status = "failed"
                        error_message = event.format_report()
                        epoch_failed = True
                        break

                    if self.accum.should_step(batch_idx, total_batches):
                        self.amp.unscale(self.optimizer)
                        if self.gradient_clipping is not None:
                            clip_gradients(self.model, self.gradient_clipping)
                        self.amp.step(self.optimizer)
                        self.accum.zero_grad(self.optimizer)

                    epoch_grad_norms.append(self.grad_monitor.total_grad_norm())
                    batch_n = x.size(0)
                    running_loss += float(loss.detach().item()) * batch_n
                    seen_samples += batch_n
                    self.memory_tracker.sample()

                if status == "failed":
                    break
                if epoch_failed:
                    # Retry current epoch from restored checkpoint
                    continue

                if self.scheduler is not None:
                    self.scheduler.step()

                timing = self.profiler.end_epoch(max(1, seen_samples))
                train_loss = running_loss / max(1, seen_samples)
                val_metrics = evaluate_model(
                    self.model, self.data.val_loader, self.criterion, self.device
                )
                avg_gn = (
                    sum(epoch_grad_norms) / len(epoch_grad_norms)
                    if epoch_grad_norms
                    else 0.0
                )

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_metrics["loss"])
                history["val_accuracy"].append(val_metrics["accuracy"])
                history["grad_norm"].append(avg_gn)
                history["epoch_time_s"].append(timing["epoch_time_s"])
                history["throughput"].append(timing["throughput_samples_per_s"])

                self.exp_logger.log_scalars(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_metrics["loss"],
                        "val_accuracy": val_metrics["accuracy"],
                        "grad_norm": avg_gn,
                        "epoch_time_s": timing["epoch_time_s"],
                        "throughput": timing["throughput_samples_per_s"],
                    },
                    step=epoch,
                    prefix="metrics",
                )

                # Save latest and best valid checkpoints
                save_checkpoint(
                    latest_ckpt,
                    epoch=epoch,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    loss=val_metrics["loss"],
                )
                if not epoch_had_warnings:
                    save_checkpoint(
                        safe_ckpt,
                        epoch=epoch,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        loss=val_metrics["loss"],
                    )
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    patience_counter = 0
                    save_checkpoint(
                        best_ckpt,
                        epoch=epoch,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        loss=val_metrics["loss"],
                    )
                else:
                    patience_counter += 1

                if patience_counter >= self.early_stopping_patience:
                    self.logger.info("Early stopping triggered at epoch %d.", epoch)
                    break

                epoch += 1
        finally:
            self.nan_detector.detach()

        test_metrics = evaluate_model(
            self.model, self.data.test_loader, self.criterion, self.device
        )
        latency = measure_inference_latency(
            self.model, self.data.test_loader, self.device, max_batches=10
        )
        mem_summary = self.memory_tracker.summary()

        summary: Dict[str, Any] = {
            "experiment_name": self.exp_name,
            "status": status,
            "error": error_message,
            "model_name": str(self.config.get("model", {}).get("name", "unknown")),
            "model_size_mb": round(compute_model_size_mb(self.model), 4),
            "dataset_name": self.data.name,
            "dataset_summary": format_dataset_summary(self.data),
            "device": str(self.device),
            "seed": self.seed,
            "epochs_completed": len(history["train_loss"]),
            "final_train_loss": history["train_loss"][-1] if history["train_loss"] else float("nan"),
            "final_val_loss": history["val_loss"][-1] if history["val_loss"] else float("nan"),
            "final_val_accuracy": history["val_accuracy"][-1] if history["val_accuracy"] else 0.0,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "avg_epoch_time_s": (
                sum(history["epoch_time_s"]) / len(history["epoch_time_s"])
                if history["epoch_time_s"]
                else 0.0
            ),
            "avg_throughput": (
                sum(history["throughput"]) / len(history["throughput"])
                if history["throughput"]
                else 0.0
            ),
            "avg_batch_latency_ms": latency["avg_batch_latency_ms"],
            "avg_sample_latency_ms": latency["avg_sample_latency_ms"],
            **mem_summary,
            "history": history,
            "diagnostics": [asdict(e) for e in self.diagnostic_events],
            "recoveries": [asdict(r) for r in self.recovery_manager.history],
            "recovery_success": status == "completed" and (
                len(self.recovery_manager.history) > 0
                if any(e.is_fatal for e in self.diagnostic_events)
                else True
            ),
            "latest_checkpoint": str(latest_ckpt),
            "best_checkpoint": str(best_ckpt),
        }

        self.exp_logger.save_json("summary.json", summary)
        self.exp_logger.close()
        return summary
