# Evalnix

**Truthful, human-validated evaluation for AI.**

Evalnix scores LLM and RAG outputs with metrics that show their evidence, say "not applicable" when there is nothing to grade, and tell you how far to trust the score.

> Status: **pre-alpha (v0.0.1)**. APIs may change. Feedback and contributions are very welcome.

## Why another evaluation library?

We measured popular LLM-as-a-judge metrics against human labels, using small local judge models. The same problems kept appearing:

| Problem found | What Evalnix does instead |
|---|---|
| **Lenient judges** mark unsupported claims as supported | Every "supported" verdict must **quote its evidence**, and the quote is **checked in code** against the context |
| **Citations are never checked**: an answer citing the wrong source still scores 1.0 | A dedicated **CitationCorrectness** metric: the cited passage itself must support the sentence |
| **Refusals** ("No document answers this") get scored as if they were facts | Disclaimers are separated before grading; a pure refusal is **not applicable**, not a fail |
| **Failed judge calls silently disappear** from averages | Every result is pass / fail / not applicable / **error**, and reports always show the counts |
| **Scores with no idea how much to trust them** | `calibrate()` compares a metric with human labels: Cohen's κ, false-pass rate, best threshold |

## Install

```bash
pip install evalnix            # once published; for now: pip install -e .
```

Evalnix talks to any OpenAI-compatible server. To run fully locally, install [Ollama](https://ollama.com) and pull a judge model, e.g. `ollama pull qwen2.5:7b`.

## Quickstart

```python
from evalnix import TestCase, evaluate
from evalnix.llm import Ollama
from evalnix.metrics import CitationCorrectness, Faithfulness

judge = Ollama("qwen2.5:7b")

case = TestCase(
    question="How can we explain the solidity of the Pantheon's dome?",
    contexts=[
        "Roman builders solved these problems through the most suitable materials and the orientation of thrusts.",
        "The dome fits within a perfect sphere of 150 Roman feet, or 43.30 meters in diameter.",
        "Large brick relieving arches direct the thrusts onto the pillars of the rotunda.",
    ],
    answer="Builders chose suitable materials [1]. Relieving arches direct the thrusts onto the pillars [2].",
)

report = evaluate([case], metrics=[Faithfulness(), CitationCorrectness()], judge=judge)
report.show()
print(report.results[0]["citation_correctness"].details)   # sentence [2] cites the wrong passage
```

Any OpenAI-compatible endpoint works the same way:

```python
from evalnix.llm import OpenAICompatibleJudge

judge = OpenAICompatibleJudge("Qwen/Qwen2.5-7B-Instruct", base_url="http://localhost:8000/v1")  # vLLM
judge = OpenAICompatibleJudge("gpt-4o-mini", base_url="https://api.openai.com/v1")             # OpenAI (uses OPENAI_API_KEY)
```

## Metrics

| Metric | Inputs | Question it answers |
|---|---|---|
| `Faithfulness` | question, answer, contexts | Is every factual claim supported by the contexts? Claims are extracted, then verified with quoted, code-checked evidence. |
| `CitationCorrectness` | answer with `[n]` citations, contexts | Does each cited passage support the sentence that cites it? Flags missing, invalid and wrong citations. An uncited sentence passes only if the next sentence's citation is verified to support it. |

### With or without the citation gate

You can evaluate citations and faithfulness independently, or make faithfulness depend on the citations:

```python
metrics = [Faithfulness(), CitationCorrectness()]

# Without the gate (default): each metric gets its own score
report = evaluate(cases, metrics=metrics, judge=judge)

# With the gate: citations are checked first
report = evaluate(cases, metrics=metrics, judge=judge, citation_gate=True)
```

| Mode | When the citation check fails | Use it when |
|---|---|---|
| `citation_gate=False` (default) | Faithfulness is still judged | You want to know whether the facts are right even if the citations are wrong or missing |
| `citation_gate=True` | Faithfulness is set to 0 without calling the judge, and `report.show()` prints a note | A wrong citation should fail the whole answer, or you want fewer judge calls |

Coming next: context usefulness (retrieval precision), a context-aware bias metric, toxicity, and pairwise comparison judged in both orders.

## How far can you trust a score?

```python
from evalnix.reliability import calibrate

results = [r["faithfulness"] for r in report.results]
human = [True, False, ...]            # your human pass/fail labels for the same cases
print(calibrate(results, human))      # kappa, agreement, false-pass rate, best threshold
```

`corrected_rate()` adjusts an observed failure rate for the judge's own measured error rates.

## Benchmarks

Reproducible comparisons against human-labelled benchmarks live in [`benchmarks/`](https://github.com/Evalnix/evalnix/tree/main/benchmarks). Datasets are **downloaded from their original source on demand** and never bundled; check each dataset's license before use.

```bash
python benchmarks/grouse.py --model qwen2.5:7b
python benchmarks/grouse.py --model qwen2.5:7b --repeats 3   # judges vary between runs: report mean and range
```

### Current results and known limits

On [GroUSE](https://arxiv.org/abs/2409.06595) (144 expert-labelled tests) with `qwen2.5:7b` as the judge, over 3 runs:

| | Mean | Range |
|---|---|---|
| Agreement with experts | 69.9% | 68.1-72.2% |
| Faithful answers accepted (90) | 56.3% | 53.3-60.0% |
| Unfaithful answers caught (27) | 85.2% | 85.2-85.2% |
| Refusals recognised (27) | 100% | 100-100% |

For context, always answering "faithful" would score 62.5%, and the GroUSE authors report 92.4% for GPT-4.

- **These numbers are optimistic.** The checks were tuned on these same 144 tests and have not been confirmed on other data.
- **Good answers are often rejected** with a small judge, mostly because the judge misses support that is there.
- **An extra wrong citation can go unnoticed.** A sentence passes if any of its cited passages supports it.
- **A reversed fact can slip through**, for example "away from the pillars" where the source says "onto the pillars".
- **Scores vary between runs**, even at temperature 0. Use `--repeats` when you compare versions.

## Contributing

See [CONTRIBUTING.md](https://github.com/Evalnix/evalnix/blob/main/CONTRIBUTING.md). Good first contributions: new judge backends, dataset loaders, and test cases from real failures.

## License

Apache-2.0. See [LICENSE](https://github.com/Evalnix/evalnix/blob/main/LICENSE).
