"""Gradient norm clipping utility."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def clip_gradients(model: nn.Module, max_norm: Optional[float]) -> Optional[float]:
    """Clip global gradient L2 norm if max_norm is positive, returning pre-clip norm."""
    if max_norm is None or max_norm <= 0.0:
        return None
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=float(max_norm))
    return float(total_norm.item()) if isinstance(total_norm, torch.Tensor) else float(total_norm)
