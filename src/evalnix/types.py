"""Core data types: what is evaluated (TestCase) and what a metric returns (MetricResult)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"  # e.g. the answer is a refusal: there is nothing to verify
    ERROR = "error"  # the judge did not return a usable answer


@dataclass
class TestCase:
    """One thing to evaluate. Fill in only what you have.

    question:  what the user asked
    answer:    what the system replied (may contain [1]-style citations)
    contexts:  retrieved chunks, in order; citation [1] refers to contexts[0]
    reference: an expected answer, if known
    """

    __test__ = False  # stop pytest collecting this class

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    reference: str | None = None
    id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricResult:
    """Outcome of one metric on one test case.

    score:   0-1, higher is better (None when not applicable or on error)
    verdict: pass / fail / not_applicable / error
    reason:  one-line, human-readable explanation
    details: per-claim or per-sentence evidence, so every verdict can be audited
    """

    metric: str
    verdict: Verdict
    score: float | None = None
    reason: str = ""
    details: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d
