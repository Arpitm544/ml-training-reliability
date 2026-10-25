"""Numerical failure detection, gradient monitoring, finite-difference validation, and failure analysis."""

from src.diagnostics.failure_analyzer import DiagnosticEvent, FailureAnalyzer
from src.diagnostics.gradient_monitor import GradientMonitor
from src.diagnostics.nan_detector import NaNDetector, validate_tensor_shape
from src.diagnostics.numerical_checker import (
    GradientCheckResult,
    finite_difference_gradient,
    format_validation_report,
    run_component_validation,
    validate_all_components,
)

__all__ = [
    "DiagnosticEvent",
    "FailureAnalyzer",
    "GradientMonitor",
    "NaNDetector",
    "validate_tensor_shape",
    "GradientCheckResult",
    "finite_difference_gradient",
    "format_validation_report",
    "run_component_validation",
    "validate_all_components",
]
