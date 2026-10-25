"""Timing, throughput, inference latency, and torch.profiler integration."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.optimization.mixed_precision import inference_no_grad


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
        except Exception:
            pass


class TrainingProfiler:
    """Measures epoch durations, sample throughput, and optional PyTorch op profiles."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.epoch_times: List[float] = []
        self.epoch_throughputs: List[float] = []
        self._start_time: float = 0.0

    def start_epoch(self) -> None:
        _sync_device(self.device)
        self._start_time = time.perf_counter()

    def end_epoch(self, num_samples: int) -> Dict[str, float]:
        _sync_device(self.device)
        elapsed = max(1e-6, time.perf_counter() - self._start_time)
        throughput = float(num_samples) / elapsed
        self.epoch_times.append(elapsed)
        self.epoch_throughputs.append(throughput)
        return {"epoch_time_s": elapsed, "throughput_samples_per_s": throughput}

    def profile_batch(
        self, model: nn.Module, batch_x: torch.Tensor
    ) -> Dict[str, Any]:
        """Run torch.profiler on a single forward pass for operator hotspot visibility."""
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda" and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        model.eval()
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            with inference_no_grad():
                _ = model(batch_x.to(self.device))
            _sync_device(self.device)

        key_avgs = prof.key_averages()
        top_ops = [
            {
                "name": item.key,
                "cpu_time_us": round(item.cpu_time_total, 2),
                "count": item.count,
            }
            for item in sorted(key_avgs, key=lambda k: k.cpu_time_total, reverse=True)[:5]
        ]
        return {"top_ops": top_ops}


def measure_inference_latency(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    max_batches: int = 20,
) -> Dict[str, float]:
    """Measure average inference latency in milliseconds per batch and per sample."""
    model.eval()
    latencies_ms: List[float] = []
    total_samples = 0

    with inference_no_grad():
        for idx, (x, _) in enumerate(loader):
            if idx >= max_batches:
                break
            x = x.to(device)
            _sync_device(device)
            t0 = time.perf_counter()
            _ = model(x)
            _sync_device(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            total_samples += x.size(0)

    if not latencies_ms:
        return {"avg_batch_latency_ms": 0.0, "avg_sample_latency_ms": 0.0}
    total_ms = sum(latencies_ms)
    return {
        "avg_batch_latency_ms": round(total_ms / len(latencies_ms), 4),
        "avg_sample_latency_ms": round(total_ms / max(1, total_samples), 4),
    }
