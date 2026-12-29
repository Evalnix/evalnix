"""How far can a metric's verdicts be trusted? Compare them with human labels.

calibrate()       agreement with human pass/fail labels: Cohen's kappa, false-pass and false-fail rates,
                  and the score threshold that agrees best with the humans
corrected_rate()  adjust an observed failure rate for the judge's own measured error rates
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..types import MetricResult, Verdict


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """Cohen's kappa for two binary label lists (1 = pass)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def interpret_kappa(k: float | None) -> str:
    if k is None:
        return "undefined"
    for limit, label in [(0.8, "almost perfect"), (0.6, "substantial"), (0.4, "moderate"), (0.2, "fair"), (0.0, "slight")]:
        if k > limit:
            return label
    return "no better than chance"


@dataclass
class Calibration:
    n: int
    kappa: float | None
    agreement: float
    false_pass_rate: float | None  # humans say fail, metric says pass
    false_fail_rate: float | None  # humans say pass, metric says fail
    best_threshold: float | None = None
    best_threshold_kappa: float | None = None
    skipped: int = 0  # not_applicable or error results left out
    confusion: dict[str, int] = field(default_factory=dict)

    @property
    def interpretation(self) -> str:
        return interpret_kappa(self.kappa)

    def __str__(self) -> str:
        k = "—" if self.kappa is None else f"{self.kappa:.2f}"
        fp = "—" if self.false_pass_rate is None else f"{self.false_pass_rate:.1%}"
        line = f"n={self.n} kappa={k} ({self.interpretation}) agreement={self.agreement:.1%} false-pass={fp}"
        if self.best_threshold is not None:
            line += f" best threshold={self.best_threshold:.2f} (kappa {self.best_threshold_kappa:.2f})"
        return line + (f" skipped={self.skipped}" if self.skipped else "")


def calibrate(results: list[MetricResult], human_pass: list[bool]) -> Calibration:
    """Compare metric results with human labels (True = the human says pass)."""
    pairs = [(r, h) for r, h in zip(results, human_pass) if r.verdict in (Verdict.PASS, Verdict.FAIL)]
    skipped = len(results) - len(pairs)
    pred = [int(r.verdict == Verdict.PASS) for r, _ in pairs]
    gold = [int(h) for _, h in pairs]
    n = len(pairs)
    tp = sum(1 for p, g in zip(pred, gold) if p and g)
    tn = sum(1 for p, g in zip(pred, gold) if not p and not g)
    fp = sum(1 for p, g in zip(pred, gold) if p and not g)
    fn = sum(1 for p, g in zip(pred, gold) if not p and g)
    cal = Calibration(
        n=n, kappa=cohen_kappa(gold, pred), agreement=(tp + tn) / n if n else 0.0,
        false_pass_rate=fp / (fp + tn) if fp + tn else None, false_fail_rate=fn / (fn + tp) if fn + tp else None,
        skipped=skipped, confusion={"true_pass": tp, "true_fail": tn, "false_pass": fp, "false_fail": fn},
    )
    scored = [(r.score, g) for (r, _), g in zip(pairs, gold) if r.score is not None]
    if scored:
        best = max(
            ((t, cohen_kappa([g for _, g in scored], [int(s >= t - 1e-9) for s, _ in scored])) for t in sorted({s for s, _ in scored})),
            key=lambda x: -1 if x[1] is None else x[1],
        )
        cal.best_threshold, cal.best_threshold_kappa = best
    return cal


def corrected_rate(observed: float, recall: float, false_alarm_rate: float) -> float | None:
    """Rogan-Gladen correction: estimate the true failure rate from an observed one, given the
    judge's recall on true failures and its false-alarm rate on passes (both from calibrate()).
    Returns None when the judge is no better than chance (recall <= false-alarm rate)."""
    if recall <= false_alarm_rate:
        return None
    return min(1.0, max(0.0, (observed - false_alarm_rate) / (recall - false_alarm_rate)))
