"""Base class for metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..llm.base import Judge, JudgeError
from ..types import MetricResult, TestCase, Verdict

REQUOTE_RULE = """

You already judged this "supported", but your evidence was not found word for word in the passages.
Look again. "evidence" must be ONE continuous passage copied exactly, character for character: not a
passage number, not a summary, not sentences joined from different places. If no passage text supports
it, answer "unsupported"."""


class Metric(ABC):
    name: str = "metric"
    requires: tuple[str, ...] = ("question", "answer")

    def score(self, case: TestCase, judge: Judge) -> MetricResult:
        """Run the metric; missing inputs give not_applicable and judge failures give error, never a silent NaN."""
        missing = [f for f in self.requires if not getattr(case, f)]
        if missing:
            return MetricResult(self.name, Verdict.NOT_APPLICABLE, reason=f"needs {', '.join(missing)}")
        try:
            return self._score(case, judge)
        except JudgeError as e:
            return MetricResult(self.name, Verdict.ERROR, reason="judge returned no usable answer", error=str(e)[:500])

    @abstractmethod
    def _score(self, case: TestCase, judge: Judge) -> MetricResult: ...
