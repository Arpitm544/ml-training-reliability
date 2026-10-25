"""Structured logging and TensorBoard experiment logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional fallback
    SummaryWriter = None  # type: ignore


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always resolves current sys.stderr (safe under CliRunner/pytest)."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):  # type: ignore[override]
        import sys

        return sys.stderr

    @stream.setter
    def stream(self, _value) -> None:  # type: ignore[override]
        pass


def get_logger(name: str = "mltrain", level: int = logging.INFO) -> logging.Logger:
    """Create or return a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = _DynamicStderrHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class ExperimentLogger:
    """Logs scalar metrics, diagnostics, and artifacts to JSON and TensorBoard."""

    def __init__(
        self,
        experiment_dir: str | Path,
        enable_tensorboard: bool = True,
    ) -> None:
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.experiment_dir / "metrics.jsonl"
        self.tb_writer: Optional[Any] = None
        if enable_tensorboard and SummaryWriter is not None:
            tb_dir = self.experiment_dir / "tensorboard"
            try:
                self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
            except Exception:
                self.tb_writer = None

    def log_scalars(self, scalars: Dict[str, float], step: int, prefix: str = "") -> None:
        """Record scalar metrics for a training step or epoch."""
        record = {"step": step, "prefix": prefix, "metrics": scalars}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self.tb_writer is not None:
            for key, value in scalars.items():
                tag = f"{prefix}/{key}" if prefix else key
                self.tb_writer.add_scalar(tag, float(value), global_step=step)

    def save_json(self, filename: str, payload: Dict[str, Any]) -> Path:
        """Persist a JSON artifact inside the experiment directory."""
        out_path = self.experiment_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return out_path

    def close(self) -> None:
        """Flush and close TensorBoard writer if active."""
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
            self.tb_writer = None
