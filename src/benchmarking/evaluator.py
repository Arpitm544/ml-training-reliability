"""Model evaluation, benchmark comparison, and Markdown/Matplotlib report generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.optimization.mixed_precision import inference_no_grad


@dataclass
class BenchmarkReport:
    """Consolidated training and inference benchmark summary."""

    name: str
    peak_memory_mb: float
    epoch_time_s: float
    throughput_samples_per_s: float
    inference_latency_ms: float
    val_loss: float
    accuracy_pct: float
    model_size_mb: float
    recovery_success: bool


def evaluate_model(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate average loss and top-1 accuracy using torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    with inference_no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if logits.ndim > 2:
                preds = logits.argmax(dim=-1).reshape(-1)
                targets = y.reshape(-1)
            else:
                preds = logits.argmax(dim=-1)
                targets = y
            n = targets.numel()
            total_loss += float(loss.item()) * n
            total_correct += int((preds == targets).sum().item())
            total_items += n

    if total_items == 0:
        return {"loss": 0.0, "accuracy": 0.0}
    return {
        "loss": total_loss / total_items,
        "accuracy": 100.0 * total_correct / total_items,
    }


def compare_benchmarks(
    baseline: Dict[str, Any], optimized: Dict[str, Any]
) -> str:
    """Format a side-by-side Markdown comparison table between baseline and optimized runs."""
    rows = [
        ("Peak RSS Memory (MB)", f"{baseline.get('peak_rss_mb', 0):.2f}", f"{optimized.get('peak_rss_mb', 0):.2f}"),
        ("Avg Epoch Time (s)", f"{baseline.get('avg_epoch_time_s', 0):.3f}", f"{optimized.get('avg_epoch_time_s', 0):.3f}"),
        ("Throughput (samples/s)", f"{baseline.get('avg_throughput', 0):.1f}", f"{optimized.get('avg_throughput', 0):.1f}"),
        ("Inference Latency (ms/batch)", f"{baseline.get('avg_batch_latency_ms', 0):.3f}", f"{optimized.get('avg_batch_latency_ms', 0):.3f}"),
        ("Validation Loss", f"{baseline.get('final_val_loss', 0):.4f}", f"{optimized.get('final_val_loss', 0):.4f}"),
        ("Accuracy (%)", f"{baseline.get('final_val_accuracy', 0):.2f}%", f"{optimized.get('final_val_accuracy', 0):.2f}%"),
        ("Model Size (MB)", f"{baseline.get('model_size_mb', 0):.3f}", f"{optimized.get('model_size_mb', 0):.3f}"),
    ]
    lines = [
        "| Metric | Baseline | Optimized |",
        "| --- | ---: | ---: |",
    ]
    for metric, b_val, o_val in rows:
        lines.append(f"| {metric} | {b_val} | {o_val} |")
    return "\n".join(lines)


def save_benchmark_plots(
    results: List[Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Generate a multi-panel Matplotlib comparison chart for benchmark runs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = [str(r.get("experiment_name", f"run_{i}")) for i, r in enumerate(results)]
    epoch_times = [float(r.get("avg_epoch_time_s", 0.0)) for r in results]
    throughputs = [float(r.get("avg_throughput", 0.0)) for r in results]
    peak_mem = [float(r.get("peak_rss_mb", 0.0)) for r in results]
    accuracies = [float(r.get("final_val_accuracy", 0.0)) for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        (axes[0, 0], epoch_times, "Avg Epoch Time (s)", "#3b82f6"),
        (axes[0, 1], throughputs, "Throughput (samples/s)", "#10b981"),
        (axes[1, 0], peak_mem, "Peak RSS Memory (MB)", "#f59e0b"),
        (axes[1, 1], accuracies, "Validation Accuracy (%)", "#8b5cf6"),
    ]
    for ax, values, title, color in panels:
        ax.bar(names, values, color=color, alpha=0.85)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_experiment_report(
    experiment_dir: str | Path,
    reports_dir: str | Path = "reports",
) -> Path:
    """Generate a Markdown summary report from a saved experiment directory."""
    exp_path = Path(experiment_dir)
    summary_file = exp_path / "summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"No summary.json found in {exp_path}")

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    exp_name = summary.get("experiment_name", exp_path.name)
    out_md = Path(reports_dir) / f"{exp_name}_report.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)

    history = summary.get("history", {})
    train_losses = history.get("train_loss", [])
    val_losses = history.get("val_loss", [])
    val_accs = history.get("val_accuracy", [])

    # Save training curve plot
    plot_path = Path(reports_dir) / f"{exp_name}_curves.png"
    if train_losses:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        epochs = list(range(1, len(train_losses) + 1))
        ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
        if val_losses:
            ax1.plot(epochs, val_losses, marker="s", label="Val Loss")
        ax1.set_title("Loss Curve")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(alpha=0.3)

        if val_accs:
            ax2.plot(epochs, val_accs, marker="^", color="#10b981", label="Val Accuracy (%)")
        ax2.set_title("Validation Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    lines = [
        f"# Experiment Report: `{exp_name}`",
        "",
        "## Summary Metrics",
        "",
        f"- **Status**: `{summary.get('status', 'unknown')}`",
        f"- **Model**: `{summary.get('model_name', 'unknown')}` ({summary.get('model_size_mb', 0):.3f} MB)",
        f"- **Dataset**: `{summary.get('dataset_name', 'unknown')}`",
        f"- **Device**: `{summary.get('device', 'cpu')}`",
        f"- **Final Validation Loss**: `{summary.get('final_val_loss', 0):.4f}`",
        f"- **Final Validation Accuracy**: `{summary.get('final_val_accuracy', 0):.2f}%`",
        f"- **Test Accuracy**: `{summary.get('test_accuracy', 0):.2f}%`",
        f"- **Avg Epoch Time**: `{summary.get('avg_epoch_time_s', 0):.3f}s`",
        f"- **Avg Throughput**: `{summary.get('avg_throughput', 0):.1f} samples/s`",
        f"- **Peak RSS Memory**: `{summary.get('peak_rss_mb', 0):.2f} MB`",
        f"- **Inference Latency**: `{summary.get('avg_batch_latency_ms', 0):.3f} ms/batch`",
        f"- **Recoveries Triggered**: `{len(summary.get('recoveries', []))}`",
        "",
    ]

    if summary.get("diagnostics"):
        lines.append("## Diagnostic Events")
        lines.append("")
        for evt in summary["diagnostics"]:
            lines.append(f"- Epoch {evt.get('epoch')} Batch {evt.get('batch')}: `{evt.get('failure')}` on `{evt.get('layer')}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md
