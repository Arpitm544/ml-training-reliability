"""Automated evaluation runner for ML engineering challenges."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import yaml


@dataclass
class ChallengeEvaluation:
    """Result of running a challenge's test suite against broken and solution code."""

    challenge_id: str
    name: str
    title: str
    broken_failed: bool
    solution_passed: bool
    passed: bool
    broken_output: str
    solution_output: str


def discover_challenges(challenges_dir: str | Path = "challenges") -> List[Path]:
    """Return sorted list of challenge directories containing evaluation.yaml."""
    root = Path(challenges_dir)
    if not root.exists():
        return []
    found = [p for p in root.iterdir() if p.is_dir() and (p / "evaluation.yaml").exists()]
    return sorted(found, key=lambda p: p.name)


def _run_pytest_for_target(challenge_dir: Path, target: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env["CHALLENGE_TARGET"] = target
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(challenge_dir / "test_correctness.py"),
            str(challenge_dir / "test_performance.py"),
            "-q",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def evaluate_challenge(
    name_or_dir: str | Path, challenges_dir: str | Path = "challenges"
) -> ChallengeEvaluation:
    """Verify that broken.py fails tests and solution.py passes tests."""
    candidate = Path(name_or_dir)
    if not candidate.exists():
        candidate = Path(challenges_dir) / str(name_or_dir)
    if not candidate.exists():
        raise FileNotFoundError(f"Challenge '{name_or_dir}' not found under {challenges_dir}.")

    meta = yaml.safe_load((candidate / "evaluation.yaml").read_text(encoding="utf-8"))
    broken_ok, broken_out = _run_pytest_for_target(candidate, "broken")
    sol_ok, sol_out = _run_pytest_for_target(candidate, "solution")

    broken_failed = not broken_ok
    overall = broken_failed and sol_ok
    return ChallengeEvaluation(
        challenge_id=str(meta.get("id", "?")),
        name=str(meta.get("name", candidate.name)),
        title=str(meta.get("title", candidate.name)),
        broken_failed=broken_failed,
        solution_passed=sol_ok,
        passed=overall,
        broken_output=broken_out,
        solution_output=sol_out,
    )


def evaluate_all_challenges(challenges_dir: str | Path = "challenges") -> List[ChallengeEvaluation]:
    """Evaluate every discovered challenge in ID order."""
    dirs = discover_challenges(challenges_dir)
    results = [evaluate_challenge(d, challenges_dir=challenges_dir) for d in dirs]
    return sorted(results, key=lambda r: r.challenge_id)
