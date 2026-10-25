"""Numerical validation tests using central finite differences in float64."""

import pytest
import torch

from src.diagnostics.numerical_checker import (
    format_validation_report,
    run_component_validation,
    validate_all_components,
)


@pytest.mark.parametrize(
    "component",
    ["linear", "softmax", "cross_entropy", "layernorm", "attention", "optimizer"],
)
def test_finite_difference_component_passes(component):
    res = run_component_validation(component)
    assert res.passed, f"{component} failed gradient check: max_abs={res.max_abs_error}"
    assert res.max_abs_error <= res.tolerance


def test_validate_all_components_report():
    results = validate_all_components()
    assert len(results) == 6
    assert all(r.passed for r in results)
    report = format_validation_report(results)
    assert "Gradient check: PASSED" in report
    assert "Custom Linear Layer" in report
    assert "Custom Softmax" in report


def test_unknown_component_raises():
    with pytest.raises(ValueError):
        run_component_validation("unknown_op")
