"""Hardware-aware memory tracking across CPU, Apple MPS, and CUDA."""

from __future__ import annotations

import os
from typing import Dict

import psutil
import torch
import torch.nn as nn


def compute_model_size_mb(model: nn.Module) -> float:
    """Compute total parameter and buffer memory footprint in megabytes."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024.0 * 1024.0)


class MemoryTracker:
    """Tracks process RSS and device-specific memory allocation peaks."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._process = psutil.Process(os.getpid())
        self.baseline_rss_mb = self._current_rss_mb()
        self.peak_rss_mb = self.baseline_rss_mb
        self.peak_device_mb = 0.0
        self.reset_peak()

    def _current_rss_mb(self) -> float:
        return self._process.memory_info().rss / (1024.0 * 1024.0)

    def _current_device_mb(self) -> float:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        if self.device.type == "mps" and torch.backends.mps.is_available():
            try:
                if hasattr(torch.mps, "current_allocated_memory"):
                    return torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
            except Exception:
                return 0.0
        return 0.0

    def reset_peak(self) -> None:
        self.baseline_rss_mb = self._current_rss_mb()
        self.peak_rss_mb = self.baseline_rss_mb
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_device_mb = self._current_device_mb()

    def sample(self) -> Dict[str, float]:
        rss = self._current_rss_mb()
        dev = self._current_device_mb()
        self.peak_rss_mb = max(self.peak_rss_mb, rss)
        self.peak_device_mb = max(self.peak_device_mb, dev)
        return {
            "rss_mb": rss,
            "peak_rss_mb": self.peak_rss_mb,
            "device_mb": dev,
            "peak_device_mb": self.peak_device_mb,
        }

    def summary(self) -> Dict[str, float]:
        self.sample()
        return {
            "baseline_rss_mb": round(self.baseline_rss_mb, 3),
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "rss_delta_mb": round(max(0.0, self.peak_rss_mb - self.baseline_rss_mb), 3),
            "peak_device_mb": round(self.peak_device_mb, 3),
        }
