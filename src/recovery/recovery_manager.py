"""Automatic failure recovery via checkpoint rollback and adaptive stabilization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.diagnostics.failure_analyzer import DiagnosticEvent
from src.training.checkpoint import load_checkpoint


@dataclass
class RecoveryAction:
    """Audit record of a single recovery attempt."""

    attempt: int
    checkpoint_path: str
    restored_epoch: int
    previous_lr: float
    new_lr: float
    new_gradient_clipping: Optional[float]
    failure_summary: str
    success: bool


class RecoveryManager:
    """Handles checkpoint rollback and strategy adaptation upon numerical failure."""

    def __init__(
        self,
        enabled: bool = True,
        max_retries: int = 3,
        lr_decay_factor: float = 0.5,
        enable_clipping_on_retry: bool = True,
        clip_value: float = 1.0,
    ) -> None:
        self.enabled = enabled
        self.max_retries = max_retries
        self.lr_decay_factor = lr_decay_factor
        self.enable_clipping_on_retry = enable_clipping_on_retry
        self.clip_value = clip_value
        self.retries_used = 0
        self.history: List[RecoveryAction] = []

    def can_recover(self, checkpoint_path: Optional[Path]) -> bool:
        return (
            self.enabled
            and self.retries_used < self.max_retries
            and checkpoint_path is not None
            and checkpoint_path.exists()
        )

    def recover(
        self,
        checkpoint_path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        current_clipping: Optional[float],
        diagnostic: DiagnosticEvent,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Restore last valid checkpoint, decay LR, enable clipping, and log the recovery."""
        if not self.can_recover(checkpoint_path):
            raise RuntimeError(
                f"Cannot recover: retries_used={self.retries_used}/{self.max_retries}, "
                f"checkpoint={checkpoint_path}"
            )

        self.retries_used += 1
        ckpt = load_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            restore_random_state=True,
            map_location=map_location,
        )

        prev_lr = float(optimizer.param_groups[0]["lr"])
        cumulative_decay = self.lr_decay_factor**self.retries_used
        for group in optimizer.param_groups:
            group["lr"] = float(group["lr"]) * cumulative_decay
        new_lr = float(optimizer.param_groups[0]["lr"])

        new_clip = current_clipping
        if self.enable_clipping_on_retry:
            if new_clip is None or new_clip > self.clip_value:
                new_clip = self.clip_value

        action = RecoveryAction(
            attempt=self.retries_used,
            checkpoint_path=str(checkpoint_path),
            restored_epoch=int(ckpt.get("epoch", 0)),
            previous_lr=prev_lr,
            new_lr=new_lr,
            new_gradient_clipping=new_clip,
            failure_summary=diagnostic.failure,
            success=True,
        )
        self.history.append(action)

        return {
            "restored_epoch": action.restored_epoch,
            "previous_lr": prev_lr,
            "new_lr": new_lr,
            "gradient_clipping": new_clip,
            "attempt": self.retries_used,
        }
