"""Evalnix: truthful, human-validated evaluation for AI."""

from .evaluate import MetricSummary, Report, evaluate
from .types import MetricResult, TestCase, Verdict

__version__ = "0.0.3"
__all__ = ["MetricResult", "MetricSummary", "Report", "TestCase", "Verdict", "evaluate", "__version__"]
