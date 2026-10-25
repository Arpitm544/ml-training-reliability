"""Command-line interface (mltrain) built with Typer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import yaml

from src.benchmarking.evaluator import (
    compare_benchmarks,
    generate_experiment_report,
    save_benchmark_plots,
)
from src.diagnostics.numerical_checker import (
    format_validation_report,
    run_component_validation,
    validate_all_components,
)
from src.training.trainer import Trainer, load_config
from src.utils.challenge_runner import evaluate_all_challenges, evaluate_challenge
from src.utils.reproducibility import compare_experiment_results

app = typer.Typer(
    name="mltrain",
    help="ML Training Reliability & Numerical Debugging Framework CLI.",
    add_completion=False,
)


def _resolve_experiment_dir(experiment: str) -> Path:
    exp_path = Path(experiment)
    if exp_path.exists():
        return exp_path
    alt = Path("experiments") / experiment
    if alt.exists():
        return alt
    raise typer.BadParameter(f"Experiment directory not found: {experiment}")


@app.command()
def train(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML training config."),
) -> None:
    """Train a model using a YAML configuration file."""
    cfg = load_config(config)
    trainer = Trainer(cfg)
    typer.echo(trainer.data.name)
    from src.data.datasets import format_dataset_summary

    typer.echo(format_dataset_summary(trainer.data))
    summary = trainer.train()
    typer.echo(
        f"Training {summary['status']}: val_loss={summary['final_val_loss']:.4f}, "
        f"val_acc={summary['final_val_accuracy']:.2f}%, "
        f"test_acc={summary['test_accuracy']:.2f}%"
    )
    if summary["status"] != "completed":
        raise typer.Exit(code=1)


@app.command()
def diagnose(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config to diagnose."),
) -> None:
    """Run training with diagnostics enabled and recovery disabled to surface numerical failures."""
    cfg = load_config(config)
    cfg.setdefault("diagnostics", {})["detect_nan"] = True
    cfg["diagnostics"]["monitor_gradients"] = True
    cfg.setdefault("recovery", {})["enabled"] = False
    trainer = Trainer(cfg, enable_tensorboard=False)
    summary = trainer.train()

    if summary.get("diagnostics"):
        for evt in trainer.diagnostic_events:
            typer.echo(evt.format_report())
            typer.echo("-" * 50)
    else:
        typer.echo("No numerical failures detected during diagnostic run.")


@app.command()
def validate(
    component: str = typer.Option(
        "all",
        "--component",
        help="Component to check: linear, softmax, cross_entropy, layernorm, attention, optimizer, or all.",
    ),
) -> None:
    """Run central finite-difference and reference numerical gradient checks."""
    if component.lower() == "all":
        results = validate_all_components()
    else:
        results = [run_component_validation(component)]

    typer.echo(format_validation_report(results))
    if not all(r.passed for r in results):
        raise typer.Exit(code=1)


@app.command()
def benchmark(
    config: Path = typer.Option(..., "--config", "-c", help="Path to optimized YAML config."),
    baseline: Optional[Path] = typer.Option(
        None, "--baseline", "-b", help="Optional baseline YAML config for side-by-side comparison."
    ),
    report_dir: Path = typer.Option(Path("reports"), "--report-dir", help="Output directory for reports."),
) -> None:
    """Benchmark training performance, memory footprint, throughput, and inference latency."""
    opt_cfg = load_config(config)
    opt_summary = Trainer(opt_cfg, enable_tensorboard=False).train()
    report_dir.mkdir(parents=True, exist_ok=True)

    if baseline is not None:
        base_cfg = load_config(baseline)
        base_summary = Trainer(base_cfg, enable_tensorboard=False).train()
        table = compare_benchmarks(base_summary, opt_summary)
        typer.echo(table)
        plot_path = save_benchmark_plots(
            [base_summary, opt_summary], report_dir / "benchmark_comparison.png"
        )
        md_path = report_dir / "benchmark_comparison.md"
        md_path.write_text(f"# Benchmark Comparison\n\n{table}\n", encoding="utf-8")
        typer.echo(f"Saved benchmark report to {md_path} and plot to {plot_path}")
    else:
        typer.echo(
            json.dumps(
                {
                    "experiment": opt_summary["experiment_name"],
                    "avg_epoch_time_s": round(opt_summary["avg_epoch_time_s"], 4),
                    "avg_throughput": round(opt_summary["avg_throughput"], 2),
                    "peak_rss_mb": opt_summary["peak_rss_mb"],
                    "avg_batch_latency_ms": opt_summary["avg_batch_latency_ms"],
                    "val_accuracy": round(opt_summary["final_val_accuracy"], 2),
                },
                indent=2,
            )
        )


@app.command()
def challenge(
    name: Optional[str] = typer.Option(None, "--name", help="Name of a single challenge."),
    all_challenges: bool = typer.Option(False, "--all", help="Run all 10 engineering challenges."),
) -> None:
    """Evaluate ML engineering challenges (verifying broken fails and solution passes)."""
    if not all_challenges and not name:
        raise typer.BadParameter("Provide either --name <challenge> or --all.")

    if all_challenges:
        results = evaluate_all_challenges()
    else:
        assert name is not None
        results = [evaluate_challenge(name)]

    all_ok = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        typer.echo(
            f"[{res.challenge_id}] {res.name} ({res.title}): {status} "
            f"(broken_failed={res.broken_failed}, solution_passed={res.solution_passed})"
        )
        if not res.passed:
            all_ok = False
    if not all_ok:
        raise typer.Exit(code=1)


@app.command()
def resume(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to checkpoint .pt file."),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="YAML config path (inferred from experiment dir if omitted)."
    ),
) -> None:
    """Resume training from a saved checkpoint."""
    if not checkpoint.exists():
        raise typer.BadParameter(f"Checkpoint not found: {checkpoint}")
    if config is None:
        inferred = checkpoint.parent.parent / "config.yaml"
        if not inferred.exists():
            raise typer.BadParameter("Could not infer config.yaml; please pass --config.")
        config = inferred
    cfg = load_config(config)
    summary = Trainer(cfg).train(resume_from=checkpoint)
    typer.echo(
        f"Resumed and {summary['status']}: val_loss={summary['final_val_loss']:.4f}, "
        f"val_acc={summary['final_val_accuracy']:.2f}%"
    )


@app.command()
def reproduce(
    experiment: str = typer.Option(..., "--experiment", help="Experiment name or directory path."),
    loss_atol: float = typer.Option(1e-4, "--loss-atol", help="Allowed loss tolerance."),
    metric_atol: float = typer.Option(1e-3, "--metric-atol", help="Allowed accuracy tolerance."),
) -> None:
    """Re-run a saved experiment and verify reproducibility within numerical tolerances."""
    exp_dir = _resolve_experiment_dir(experiment)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    orig_summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))

    repro_cfg = dict(cfg)
    repro_cfg["experiment"] = dict(cfg["experiment"])
    repro_cfg["experiment"]["name"] = f"{cfg['experiment']['name']}_reproduced"
    repro_cfg["training"] = dict(cfg["training"])
    repro_cfg["training"].pop("checkpoint_dir", None)

    repro_summary = Trainer(repro_cfg, enable_tensorboard=False).train()
    comp = compare_experiment_results(
        orig_summary, repro_summary, loss_atol=loss_atol, metric_atol=metric_atol
    )
    typer.echo(json.dumps(comp, indent=2))
    if not comp["passed"]:
        raise typer.Exit(code=1)


@app.command()
def report(
    experiment: str = typer.Option(..., "--experiment", help="Experiment name or directory path."),
    output_dir: Path = typer.Option(Path("reports"), "--output-dir", help="Reports directory."),
) -> None:
    """Generate Markdown and Matplotlib report artifacts for an experiment."""
    exp_dir = _resolve_experiment_dir(experiment)
    out_md = generate_experiment_report(exp_dir, reports_dir=output_dir)
    typer.echo(f"Generated report: {out_md}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
