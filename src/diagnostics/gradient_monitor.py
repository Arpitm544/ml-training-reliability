"""Per-layer gradient norm monitoring for exploding, vanishing, and non-finite gradients."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn


@dataclass
class GradientAlert:
    """Alert generated when a layer exhibits abnormal gradient behavior."""

    layer: str
    alert_type: str
    severity: str  # "CONFIRMED" or "SUSPECTED"
    grad_norm: float
    detail: str


class GradientMonitor:
    """Tracks gradient L2 norms across parameters and detects instabilities."""

    def __init__(
        self,
        exploding_threshold: float = 100.0,
        vanishing_threshold: float = 1e-7,
        vanishing_patience: int = 5,
        enabled: bool = True,
    ) -> None:
        self.exploding_threshold = exploding_threshold
        self.vanishing_threshold = vanishing_threshold
        self.vanishing_patience = vanishing_patience
        self.enabled = enabled
        self._vanishing_streaks: Dict[str, int] = {}
        self.last_norms: Dict[str, float] = {}
        self.history: List[Dict[str, float]] = []
        self.alerts: List[GradientAlert] = []

    def inspect_gradients(self, model: nn.Module) -> Dict[str, float]:
        """Compute gradient norms for all parameters with .grad and flag anomalies."""
        self.alerts.clear()
        norms: Dict[str, float] = {}
        if not self.enabled:
            return norms

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            if torch.isnan(grad).any():
                norms[name] = float("nan")
                self.alerts.append(
                    GradientAlert(
                        layer=name,
                        alert_type="Non-finite gradient",
                        severity="CONFIRMED",
                        grad_norm=float("nan"),
                        detail="NaN detected in parameter gradient.",
                    )
                )
                continue
            if torch.isinf(grad).any():
                norms[name] = float("inf")
                self.alerts.append(
                    GradientAlert(
                        layer=name,
                        alert_type="Non-finite gradient",
                        severity="CONFIRMED",
                        grad_norm=float("inf"),
                        detail="Inf detected in parameter gradient.",
                    )
                )
                continue

            norm_val = float(torch.linalg.vector_norm(grad.float(), ord=2).item())
            norms[name] = norm_val

            if not math.isfinite(norm_val):
                self.alerts.append(
                    GradientAlert(
                        layer=name,
                        alert_type="Non-finite gradient",
                        severity="CONFIRMED",
                        grad_norm=norm_val,
                        detail="Gradient L2 norm overflowed to non-finite.",
                    )
                )
            elif norm_val > self.exploding_threshold:
                self.alerts.append(
                    GradientAlert(
                        layer=name,
                        alert_type="Exploding gradient",
                        severity="SUSPECTED",
                        grad_norm=norm_val,
                        detail=(
                            f"Gradient norm {norm_val:.2f} exceeds threshold "
                            f"{self.exploding_threshold:.2f}."
                        ),
                    )
                )
            elif norm_val < self.vanishing_threshold:
                streak = self._vanishing_streaks.get(name, 0) + 1
                self._vanishing_streaks[name] = streak
                if streak >= self.vanishing_patience:
                    self.alerts.append(
                        GradientAlert(
                            layer=name,
                            alert_type="Vanishing gradient",
                            severity="SUSPECTED",
                            grad_norm=norm_val,
                            detail=(
                                f"Gradient norm {norm_val:.2e} < {self.vanishing_threshold:.1e} "
                                f"for {streak} consecutive steps."
                            ),
                        )
                    )
            else:
                self._vanishing_streaks[name] = 0

        self.last_norms = norms
        if norms:
            self.history.append(norms)
        return norms

    def total_grad_norm(self) -> float:
        """Return total L2 norm across all monitored parameter gradients."""
        vals = [v for v in self.last_norms.values() if math.isfinite(v)]
        if any(not math.isfinite(v) for v in self.last_norms.values()):
            return float("inf")
        if not vals:
            return 0.0
        return float(math.sqrt(sum(v * v for v in vals)))

    def has_confirmed_failure(self) -> bool:
        return any(a.severity == "CONFIRMED" for a in self.alerts)
