"""GroUSE benchmark: does Evalnix give the verdict human experts expect?

GroUSE (Muller et al., 2024, arXiv:2409.06595, MIT license) has 144 expert unit tests for grounded QA.
Each expects faithfulness = 1 (faithful, citations correct), 0 (unfaithful: a wrong or missing
citation, or a distorted fact), or no score (the answer says no document answers the question).

Evalnix's prediction combines Faithfulness and CitationCorrectness, since GroUSE's notion of
faithful includes correct citations:
  * Faithfulness not applicable           -> no score
  * both pass (citations n/a also counts) -> 1
  * otherwise                             -> 0
A test passes when the prediction matches the expectation; an error counts as a failure.

Run:  python benchmarks/grouse.py --model qwen2.5:7b [--limit 16] [--workers 4] [--repeats 3]

Judges are not fully repeatable, even at temperature 0. Use --repeats to report a mean and range.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from evalnix import TestCase, Verdict, evaluate
from evalnix.llm import Ollama, OpenAICompatibleJudge
from evalnix.metrics import CitationCorrectness, Faithfulness

URL = "https://huggingface.co/datasets/illuin/grouse/resolve/main/test.jsonl"
CACHE = Path.home() / ".cache" / "evalnix" / "grouse"
OUT = Path(__file__).parent / "results"

# Ragas 0.4.3 Faithfulness on the same 144 tests with the same judges (score 1.0 = faithful),
# measured in our earlier study. GPT-4 and humans are as published by the GroUSE authors.
RAGAS_BASELINE = {"qwen2.5:7b": 45.1, "gemma3:4b": 59.0, "gemma4:31b": 43.1, "gemma4:latest": 34.0, "llama3.2:3b": 29.2, "llama3.2:1B": 29.2}
PUBLISHED = {"GPT-4 (GroUSE paper)": 92.4, "Human annotators (GroUSE paper)": 95.5}
EXPECTED = {1: "faithful", 0: "unfaithful", None: "no score"}
CITATION_TESTS = {"Low faithfulness 1", "Low faithfulness 2"}


def load() -> list[TestCase]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "test.jsonl"
    if not path.exists():
        print(f"downloading GroUSE test split -> {path}")
        urllib.request.urlretrieve(URL, path)
    cases = []
    for i, line in enumerate(path.read_text().splitlines()):
        row = json.loads(line)
        cond = row["conditions"]["faithfulness_condition"].replace("==", "").strip()
        cases.append(TestCase(
            question=row["input"], answer=row["actual_output"], contexts=row["references"], id=str(i),
            metadata={"test_type": row["metadata"]["test_type"], "expected": None if cond == "None" else int(cond)},
        ))
    return cases


def predict(res: dict) -> int | None | str:
    f, c = res["faithfulness"], res["citation_correctness"]
    if Verdict.ERROR in (f.verdict, c.verdict):
        return "error"
    if f.verdict == Verdict.NOT_APPLICABLE:
        return None
    return int(f.verdict == Verdict.PASS and c.verdict in (Verdict.PASS, Verdict.NOT_APPLICABLE))


def run_once(cases: list[TestCase], judge: OpenAICompatibleJudge, a: argparse.Namespace, name: str) -> tuple[dict, list[bool]]:
    """Score all cases once, save `name`.jsonl and `name`_summary.json, and return the summary and per-test outcomes."""
    calls, fallbacks, t0 = judge.calls, judge.fallbacks, time.perf_counter()
    report = evaluate(cases, [Faithfulness(), CitationCorrectness()], judge, max_workers=a.workers, citation_gate=True)
    minutes = (time.perf_counter() - t0) / 60

    outcomes, by_type, by_expected = [], defaultdict(list), defaultdict(list)
    for case, res in zip(cases, report.results):
        ok = predict(res) == case.metadata["expected"]
        outcomes.append(ok)
        by_type[case.metadata["test_type"]].append(ok)
        by_expected[EXPECTED[case.metadata["expected"]]].append(ok)
    agreement = 100 * sum(outcomes) / len(cases)
    cite = [ok for t, oks in by_type.items() if t in CITATION_TESTS for ok in oks]

    OUT.mkdir(exist_ok=True)
    report.save(OUT / f"{name}.jsonl")
    summary = {
        "model": a.model, "n": len(cases), "agreement": agreement, "minutes": round(minutes, 1),
        "citation_tests_caught": 100 * sum(cite) / len(cite) if cite else None,
        "per_expected": {e: 100 * sum(v) / len(v) for e, v in by_expected.items()},
        "per_test_type": {t: 100 * sum(v) / len(v) for t, v in by_type.items()},
        "judge_calls": judge.calls - calls, "judge_fallbacks": judge.fallbacks - fallbacks,
        "ragas_baseline_same_judge": RAGAS_BASELINE.get(a.model),
    }
    (OUT / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))

    report.show()
    print(f"\nGroUSE agreement ({len(cases)} tests): Evalnix {agreement:.1f}%", end="")
    if a.model in RAGAS_BASELINE and a.limit is None:
        print(f"  vs Ragas {RAGAS_BASELINE[a.model]:.1f}% with the same judge", end="")
    print(f"\nCitation-error tests caught: {summary['citation_tests_caught']}" if cite else "")
    print(f"\n{'test type':28s} pass rate")
    for t, oks in by_type.items():
        print(f"  {t:26s} {100 * sum(oks) / len(oks):5.0f}%  ({sum(oks)}/{len(oks)})")
    print(f"\n{summary['judge_calls']} judge calls, {summary['judge_fallbacks']} JSON fallbacks, {minutes:.1f} min -> {OUT}")
    return summary, outcomes


def combine(summaries: list[dict], outcomes: list[list[bool]]) -> dict:
    """Mean, lowest and highest over repeated runs, plus how many tests changed outcome between runs."""
    def spread(values: list[float]) -> dict:
        return {"mean": sum(values) / len(values), "min": min(values), "max": max(values)}

    per_test = list(zip(*outcomes))
    first = summaries[0]
    return {
        "model": first["model"], "n": first["n"], "repeats": len(summaries),
        "agreement": spread([s["agreement"] for s in summaries]),
        "per_expected": {k: spread([s["per_expected"][k] for s in summaries]) for k in first["per_expected"]},
        "per_test_type": {k: spread([s["per_test_type"][k] for s in summaries]) for k in first["per_test_type"]},
        "always_right": sum(all(t) for t in per_test), "always_wrong": sum(not any(t) for t in per_test),
        "unstable": [i for i, t in enumerate(per_test) if any(t) and not all(t)],
        "ragas_baseline_same_judge": first["ragas_baseline_same_judge"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: local Ollama)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N tests (16 = one full question set)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=1, help="score everything N times and report mean and range")
    a = ap.parse_args()
    if a.repeats < 1:
        ap.error("--repeats must be at least 1")

    cases = load()[: a.limit]
    judge = OpenAICompatibleJudge(a.model, base_url=a.base_url) if a.base_url else Ollama(a.model)
    name = f"grouse_{a.model.replace(':', '_').replace('/', '_')}"
    if a.limit is not None:
        name += f"_limit{a.limit}"  # never overwrite full results with a partial run

    summaries, outcomes = [], []
    for i in range(1, a.repeats + 1):
        if a.repeats > 1:
            print(f"\n===== run {i}/{a.repeats} =====")
        s, o = run_once(cases, judge, a, name if a.repeats == 1 else f"{name}_run{i}")
        summaries.append(s)
        outcomes.append(o)
        if a.repeats > 1:  # rewritten after every run, so an interruption keeps the finished ones
            c = combine(summaries, outcomes)
            (OUT / f"{name}_repeats_summary.json").write_text(json.dumps(c, indent=1))
    if a.repeats > 1:
        g = c["agreement"]
        print(f"\n===== {a.repeats} runs =====\nagreement: mean {g['mean']:.1f}%, range {g['min']:.1f}-{g['max']:.1f}%")
        for e, v in c["per_expected"].items():
            print(f"  expected {e:12s} mean {v['mean']:5.1f}%, range {v['min']:.1f}-{v['max']:.1f}%")
        print(f"always right {c['always_right']}, always wrong {c['always_wrong']}, changed between runs {len(c['unstable'])}")
    print()
    for ref, v in PUBLISHED.items():
        print(f"  reference: {ref} {v:.1f}%")


if __name__ == "__main__":
    main()
