"""Failure analyzer combining tensor hook anomalies and gradient monitor alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.diagnostics.gradient_monitor import GradientMonitor
from src.diagnostics.nan_detector import NaNDetector


@dataclass
class DiagnosticEvent:
    """Structured report distinguishing confirmed failures from suspected causes."""

    epoch: int
    batch: int
    layer: str
    failure: str
    gradient_norm: float
    learning_rate: float
    confirmed_failures: List[str] = field(default_factory=list)
    suspected_causes: List[str] = field(default_factory=list)
    suggested_actions: List[str] = field(default_factory=list)
    is_fatal: bool = False

    def format_report(self) -> str:
        lines = [
            "[ERROR] Numerical instability detected" if self.is_fatal else "[WARNING] Numerical risk detected",
            f"Epoch: {self.epoch}",
            f"Batch: {self.batch}",
            f"Layer: {self.layer}",
            f"Failure: {self.failure}",
            f"Gradient norm: {self.gradient_norm}",
            f"Learning rate: {self.learning_rate}",
        ]
        if self.confirmed_failures:
            lines.append("Confirmed failures:")
            lines.extend(f"  - {item}" for item in self.confirmed_failures)
        if self.suspected_causes:
            lines.append("Suspected causes:")
            lines.extend(f"  - {item}" for item in self.suspected_causes)
        if self.suggested_actions:
            lines.append("Suggested actions:")
            lines.extend(f"  - {item}" for item in self.suggested_actions)
        return "\n".join(lines)


class FailureAnalyzer:
    """Correlates NaN/Inf/activation anomalies with gradient norms to diagnose root causes."""

    def analyze(
        self,
        epoch: int,
        batch: int,
        learning_rate: float,
        nan_detector: NaNDetector,
        grad_monitor: GradientMonitor,
        gradient_clipping: Optional[float] = None,
    ) -> Optional[DiagnosticEvent]:
        confirmed: List[str] = []
        suspected: List[str] = []
        actions: List[str] = []

        primary_layer = "unknown"
        primary_failure = "Numerical anomaly"
        primary_grad_norm = grad_monitor.total_grad_norm()

        for anomaly in nan_detector.anomalies:
            msg = f"[{anomaly.layer}] {anomaly.failure_type}: {anomaly.detail}"
            if anomaly.severity == "CONFIRMED":
                confirmed.append(msg)
                if primary_layer == "unknown":
                    primary_layer = anomaly.layer
                    primary_failure = anomaly.failure_type
            else:
                suspected.append(msg)
                if primary_layer == "unknown":
                    primary_layer = anomaly.layer
                    primary_failure = anomaly.failure_type

        for alert in grad_monitor.alerts:
            msg = f"[{alert.layer}] {alert.alert_type}: {alert.detail}"
            if alert.severity == "CONFIRMED":
                confirmed.append(msg)
                if primary_layer == "unknown" or primary_failure == "Invalid loss (NaN/Inf)":
                    primary_layer = alert.layer
                    primary_failure = alert.alert_type
                    primary_grad_norm = alert.grad_norm
            else:
                suspected.append(msg)
                if primary_layer == "unknown":
                    primary_layer = alert.layer
                    primary_failure = alert.alert_type
                    primary_grad_norm = alert.grad_norm

        if not confirmed and not suspected:
            return None

        # Root-cause heuristics (strictly labeled as suspected, never confirmed!)
        if learning_rate >= 0.05:
            suspected.append(f"High learning rate ({learning_rate}) may cause step divergence.")
            actions.append("Reduce learning rate")
        if gradient_clipping is None:
            suspected.append("Gradient clipping is disabled.")
            actions.append("Enable gradient clipping")
        if any("attention" in a.layer.lower() for a in nan_detector.anomalies) or any(
            "attention" in al.layer.lower() for al in grad_monitor.alerts
        ):
            actions.append("Inspect attention computation")
        if any("softmax" in c.lower() or "overflow" in c.lower() for c in confirmed + suspected):
            actions.append("Verify log-sum-exp / stable softmax stabilization")
        if any("vanishing" in s.lower() for s in suspected) and not confirmed:
            actions.append("Inspect initialization, residual connections, or redundant bias before BatchNorm")
        if not actions:
            actions.append("Reduce learning rate")
            actions.append("Enable gradient clipping")

        # Deduplicate while preserving order
        actions = list(dict.fromkeys(actions))

        return DiagnosticEvent(
            epoch=epoch,
            batch=batch,
            layer=primary_layer,
            failure=primary_failure,
            gradient_norm=primary_grad_norm,
            learning_rate=learning_rate,
            confirmed_failures=confirmed,
            suspected_causes=suspected,
            suggested_actions=actions,
            is_fatal=len(confirmed) > 0,
        )
