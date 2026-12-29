"""Try Evalnix on a few GroUSE samples (needs Ollama running with the judge model pulled).

    pip install evalnix
    ollama pull qwen2.5:7b
    python grouse_samples.py

GroUSE (Muller et al., 2024, arXiv:2409.06595, MIT license) is downloaded from its source, not bundled.
"""

import json
import urllib.request

from evalnix import TestCase, Verdict, evaluate
from evalnix.llm import Ollama
from evalnix.metrics import CitationCorrectness, Faithfulness

URL = "https://huggingface.co/datasets/illuin/grouse/resolve/main/test.jsonl"
QUESTIONS = 2  # GroUSE has 9 questions with 16 test answers each
KINDS = ["Highest marks 1", "Highest marks 2", "Low faithfulness 1", "Low faithfulness 2", "Low faithfulness 3"]
LABEL = {"1": "faithful", "0": "unfaithful", "None": "no score"}


def verdict(result):
    faith, cite = result["faithfulness"].verdict, result["citation_correctness"].verdict
    if Verdict.ERROR in (faith, cite):
        return "error"
    if Verdict.FAIL in (faith, cite):
        return "unfaithful"
    return "no score" if faith == Verdict.NOT_APPLICABLE else "faithful"


with urllib.request.urlopen(URL) as response:
    rows = [json.loads(line) for line in response.read().decode("utf-8").splitlines()][: QUESTIONS * 16]
rows = [r for r in rows if r["metadata"]["test_type"] in KINDS]

cases = [TestCase(question=r["input"], answer=r["actual_output"], contexts=r["references"]) for r in rows]
report = evaluate(cases, [CitationCorrectness(), Faithfulness()], judge=Ollama("qwen2.5:7b"))
report.show()

correct = 0
for row, result in zip(rows, report.results):
    expected = LABEL[row["conditions"]["faithfulness_condition"].replace("==", "").strip()]
    got = verdict(result)
    correct += got == expected
    print(f"\n[{'OK' if got == expected else 'MISS'}] {row['metadata']['test_type']} | {row['input']}")
    print(f"  answer:   {' '.join(row['actual_output'].split())[:150]}...")
    print(f"  experts:  {expected}\n  evalnix:  {got}")
    for r in result.values():
        print(f"    {r.metric}: {r.verdict.value} - {r.reason}")
print(f"\nMatched the experts on {correct} of {len(rows)} samples")
