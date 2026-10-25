"""Tensor health monitoring via PyTorch forward and backward hooks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class TensorAnomaly:
    """Represents a detected numerical anomaly or warning on a specific layer."""

    layer: str
    phase: str  # "forward", "backward", "loss", "shape"
    failure_type: str
    severity: str  # "CONFIRMED" or "SUSPECTED"
    detail: str
    max_abs: float = 0.0


def validate_tensor_shape(
    tensor: torch.Tensor, expected_shape: Tuple[Optional[int], ...], name: str = "tensor"
) -> Optional[TensorAnomaly]:
    """Check tensor dimensionality and non-None dimension sizes."""
    if tensor.ndim != len(expected_shape):
        return TensorAnomaly(
            layer=name,
            phase="shape",
            failure_type="Shape mismatch",
            severity="CONFIRMED",
            detail=f"Expected {len(expected_shape)}D tensor, got {tensor.ndim}D ({tuple(tensor.shape)}).",
        )
    for axis, (actual, expected) in enumerate(zip(tensor.shape, expected_shape)):
        if expected is not None and actual != expected:
            return TensorAnomaly(
                layer=name,
                phase="shape",
                failure_type="Shape mismatch",
                severity="CONFIRMED",
                detail=f"Axis {axis} size {actual} != expected {expected} (shape={tuple(tensor.shape)}).",
            )
    return None


class NaNDetector:
    """Monitors module forward activations and backward gradients via PyTorch hooks."""

    def __init__(
        self,
        overflow_threshold: float = 1e4,
        dead_neuron_threshold: float = 0.95,
        enabled: bool = True,
    ) -> None:
        self.overflow_threshold = overflow_threshold
        self.dead_neuron_threshold = dead_neuron_threshold
        self.enabled = enabled
        self.anomalies: List[TensorAnomaly] = []
        self._handles: List[Any] = []

    def attach(self, model: nn.Module) -> None:
        """Attach forward and backward hooks to all leaf/named modules."""
        self.detach()
        if not self.enabled:
            return
        for name, module in model.named_modules():
            if name == "":
                continue
            self._handles.append(module.register_forward_hook(self._make_forward_hook(name, module)))
            self._handles.append(module.register_full_backward_hook(self._make_backward_hook(name)))

    def detach(self) -> None:
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear_step(self) -> None:
        """Reset per-batch anomalies."""
        self.anomalies.clear()

    def check_loss(self, loss: torch.Tensor | float) -> Optional[TensorAnomaly]:
        """Validate that the scalar loss is finite."""
        val = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
        if not math.isfinite(val):
            anomaly = TensorAnomaly(
                layer="loss",
                phase="loss",
                failure_type="Invalid loss (NaN/Inf)",
                severity="CONFIRMED",
                detail=f"Loss value is non-finite ({val}).",
                max_abs=abs(val) if not math.isnan(val) else float("nan"),
            )
            self.anomalies.append(anomaly)
            return anomaly
        return None

    def _inspect_tensors(
        self, layer_name: str, phase: str, tensors: Tuple[Any, ...]
    ) -> None:
        for t in tensors:
            if not isinstance(t, torch.Tensor) or not t.is_floating_point():
                continue
            if t.numel() == 0:
                continue
            if torch.isnan(t).any():
                self.anomalies.append(
                    TensorAnomaly(
                        layer=layer_name,
                        phase=phase,
                        failure_type=f"NaN in {phase}",
                        severity="CONFIRMED",
                        detail=f"Detected NaN values in {phase} tensor of shape {tuple(t.shape)}.",
                        max_abs=float("nan"),
                    )
                )
                return
            if torch.isinf(t).any():
                self.anomalies.append(
                    TensorAnomaly(
                        layer=layer_name,
                        phase=phase,
                        failure_type=f"Inf in {phase}",
                        severity="CONFIRMED",
                        detail=f"Detected Inf values in {phase} tensor of shape {tuple(t.shape)}.",
                        max_abs=float("inf"),
                    )
                )
                return
            max_abs = float(t.detach().abs().max().item())
            if max_abs > self.overflow_threshold:
                self.anomalies.append(
                    TensorAnomaly(
                        layer=layer_name,
                        phase=phase,
                        failure_type="Numerical overflow risk",
                        severity="SUSPECTED",
                        detail=(
                            f"Large tensor magnitude ({max_abs:.3e} > {self.overflow_threshold:.1e}) "
                            f"in {phase}."
                        ),
                        max_abs=max_abs,
                    )
                )

    def _make_forward_hook(self, layer_name: str, module: nn.Module) -> Any:
        def hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
            if not self.enabled:
                return
            outputs = output if isinstance(output, tuple) else (output,)
            self._inspect_tensors(layer_name, "forward", outputs)

            # Dead neuron check on ReLU layers
            if isinstance(module, nn.ReLU) and outputs and isinstance(outputs[0], torch.Tensor):
                act = outputs[0].detach()
                if act.numel() > 0:
                    zero_frac = float((act == 0).float().mean().item())
                    if zero_frac >= self.dead_neuron_threshold:
                        self.anomalies.append(
                            TensorAnomaly(
                                layer=layer_name,
                                phase="forward",
                                failure_type="Dead neurons suspected",
                                severity="SUSPECTED",
                                detail=f"{zero_frac * 100:.1f}% zero activations in ReLU layer.",
                                max_abs=float(act.abs().max().item()),
                            )
                        )

        return hook

    def _make_backward_hook(self, layer_name: str) -> Any:
        def hook(_mod: nn.Module, _grad_input: Tuple[Any, ...], grad_output: Tuple[Any, ...]) -> None:
            if not self.enabled:
                return
            self._inspect_tensors(layer_name, "backward", grad_output)

        return hook

    def has_confirmed_failure(self) -> bool:
        return any(a.severity == "CONFIRMED" for a in self.anomalies)
