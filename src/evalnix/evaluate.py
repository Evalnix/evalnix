"""Run metrics over test cases and summarise the results."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .llm.base import Judge
from .metrics.base import Metric
from .metrics.citation import CitationCorrectness
from .metrics.faithfulness import Faithfulness
from .types import MetricResult, TestCase, Verdict


@dataclass
class MetricSummary:
    metric: str
    n: int
    passed: int
    failed: int
    not_applicable: int
    errors: int
    mean_score: float | None

    @property
    def pass_rate(self) -> float | None:
        decided = self.passed + self.failed
        return self.passed / decided if decided else None


@dataclass
class Report:
    cases: list[TestCase]
    results: list[dict[str, MetricResult]]  # one dict per case: metric name -> result
    judge: str
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, MetricSummary]:
        names = list(dict.fromkeys(n for r in self.results for n in r))
        out = {}
        for name in names:
            rs = [r[name] for r in self.results if name in r]
            scores = [x.score for x in rs if x.score is not None]
            count = lambda v: sum(1 for x in rs if x.verdict == v)  # noqa: E731
            out[name] = MetricSummary(name, len(rs), count(Verdict.PASS), count(Verdict.FAIL),
                                      count(Verdict.NOT_APPLICABLE), count(Verdict.ERROR),
                                      sum(scores) / len(scores) if scores else None)
        return out

    def __getitem__(self, metric: str) -> MetricSummary:
        return self.summary()[metric]

    def show(self) -> None:
        """Print a summary table. N/A and errors are reported, never silently dropped."""
        print(f"judge: {self.judge} · cases: {len(self.cases)}")
        print(f"{'metric':24s} {'pass rate':>9s} {'mean score':>10s} {'pass':>5s} {'fail':>5s} {'n/a':>5s} {'error':>5s}")
        for s in self.summary().values():
            pr = "—" if s.pass_rate is None else f"{s.pass_rate:.1%}"
            ms = "—" if s.mean_score is None else f"{s.mean_score:.3f}"
            print(f"{s.metric:24s} {pr:>9s} {ms:>10s} {s.passed:5d} {s.failed:5d} {s.not_applicable:5d} {s.errors:5d}")
        gated: dict[tuple[str, str], int] = {}
        for res in self.results:
            for name, r in res.items():
                for by in (d["gated_by"] for d in r.details if "gated_by" in d):
                    gated[name, by] = gated.get((name, by), 0) + 1
        for (name, by), n in gated.items():
            print(f"note: {name} was not judged for {n} case{'s' if n != 1 else ''}: {by} failed, so the score was set to 0")

    def to_records(self) -> list[dict[str, Any]]:
        rows = []
        for case, res in zip(self.cases, self.results):
            for name, r in res.items():
                rows.append({"case_id": case.id, "question": case.question, **r.to_dict()})
        return rows

    def save(self, path: str | Path) -> None:
        """Write one JSON line per (case, metric), with all evidence details."""
        with Path(path).open("w") as f:
            for row in self.to_records():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate(cases: Iterable[TestCase], metrics: list[Metric], judge: Judge, max_workers: int = 4,
             citation_gate: bool = False) -> Report:
    """Score every case with every metric. Cases run in parallel threads; metrics per case run in order.

    Metrics are independent by default.

    citation_gate: set to True to make Faithfulness depend on CitationCorrectness when both are given.
    Citations are then checked first, and a case that fails them gets faithfulness 0 (fail) without calling
    the judge. If the citation check passes, is not applicable or errors, faithfulness is judged as usual.
    """
    cases = list(cases)
    gates = [m for m in metrics if isinstance(m, CitationCorrectness)] if citation_gate else []
    ordered = gates + [m for m in metrics if m not in gates]

    def run(case: TestCase) -> dict[str, MetricResult]:
        out: dict[str, MetricResult] = {}
        for m in ordered:
            failed = next((out[g.name] for g in gates if g.name in out and out[g.name].verdict == Verdict.FAIL), None)
            if failed and isinstance(m, Faithfulness):
                out[m.name] = MetricResult(m.name, Verdict.FAIL, score=0.0, details=[{"gated_by": failed.metric}],
                                           reason=f"not judged: citation check failed ({failed.reason})")
            else:
                out[m.name] = m.score(case, judge)
        return {m.name: out[m.name] for m in metrics}  # report in the order the caller gave

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(run, cases))
    return Report(cases=cases, results=results, judge=getattr(judge, "name", str(judge)))
