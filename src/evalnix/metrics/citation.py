"""Citation correctness: does each cited passage actually support the sentence that cites it?

Per content sentence of the answer:
  * missing   - a factual sentence with no citation (when require_citations=True), unless the passage
                cited by the very next sentence is verified to support it too (use_next_citation=True)
  * invalid   - a citation number that does not match any passage
  * wrong     - the cited passage(s) do not support the sentence, even if another passage does
  * correct   - the cited passage(s) support it, with a quote verified in those passages only
Disclaimers about the documents are skipped; an answer with nothing to cite is NOT_APPLICABLE.
"""

from __future__ import annotations

from ..llm.base import Judge, JudgeError
from ..types import MetricResult, TestCase, Verdict
from ..utils.evidence import find_quote
from ..utils.text import citations, is_refusal_sentence, split_sentences, strip_citations, tokens
from .base import REQUOTE_RULE, Metric

MIN_SENTENCE_TOKENS = 4

VERIFY_SYSTEM = """You check whether a sentence is supported by the passage(s) it cites.

Use ONLY the cited passages shown, never other passages or your own knowledge.
- "supported": the cited passages state the sentence's facts, or directly imply them. You MUST copy,
  word for word, the supporting text from the cited passages into "evidence".
- "unsupported": the cited passages do not state them. Being on the same topic is not enough.
  Use "evidence": "".

Return: {"verdict": "supported" | "unsupported", "evidence": "..."}"""


class CitationCorrectness(Metric):
    """Share of factual sentences whose citations point to passages that support them.

    require_citations: count factual sentences without any citation as failures.
    use_next_citation: writers often cite once after two sentences. Check an uncited sentence against the
        next sentence's citation; it counts as correct only if the judge finds support there.
    threshold: minimum share of correctly cited sentences for a pass (1.0 = all).
    """

    name = "citation_correctness"
    requires = ("answer", "contexts")

    def __init__(self, require_citations: bool = True, threshold: float = 1.0, verify_evidence: bool = True,
                 use_next_citation: bool = True):
        self.require_citations = require_citations
        self.threshold = threshold
        self.verify_evidence = verify_evidence
        self.use_next_citation = use_next_citation

    def _score(self, case: TestCase, judge: Judge) -> MetricResult:
        details = []
        sentences = split_sentences(case.answer)
        for i, sentence in enumerate(sentences):
            text = strip_citations(sentence)
            if is_refusal_sentence(sentence):
                details.append({"sentence": text, "status": "skipped", "why": "statement about the documents"})
                continue
            if len(tokens(text)) < MIN_SENTENCE_TOKENS:
                details.append({"sentence": text, "status": "skipped", "why": "too short to be a factual claim"})
                continue
            cited = citations(sentence)
            if not cited:
                if self.require_citations:
                    following = citations(sentences[i + 1]) if self.use_next_citation and i + 1 < len(sentences) else []
                    if following and all(1 <= n <= len(case.contexts) for n in following):
                        row = self._check(text, following, case, judge)
                        if row["ok"]:
                            details.append({**row, "why": "covered by the next sentence's citation"})
                            continue
                    details.append({"sentence": text, "status": "missing", "ok": False, "why": "no citation"})
                else:
                    details.append({"sentence": text, "status": "skipped", "why": "no citation"})
                continue
            bad = [n for n in cited if n < 1 or n > len(case.contexts)]
            if bad:
                details.append({"sentence": text, "cited": cited, "status": "invalid", "ok": False,
                                "why": f"citation {bad} does not match any of the {len(case.contexts)} passages"})
                continue
            details.append(self._check(text, cited, case, judge))

        checked = [d for d in details if d["status"] != "skipped"]
        if not checked:
            return MetricResult(self.name, Verdict.NOT_APPLICABLE, reason="no factual sentences to check", details=details)
        n_ok = sum(1 for d in checked if d["ok"])
        score = n_ok / len(checked)
        verdict = Verdict.PASS if score >= self.threshold - 1e-9 else Verdict.FAIL
        problems = {s: sum(1 for d in checked if d["status"] == s) for s in ("missing", "invalid", "wrong")}
        reason = f"{n_ok}/{len(checked)} sentences correctly cited" + "".join(
            f"; {n} {s}" for s, n in problems.items() if n)
        return MetricResult(self.name, verdict, score=score, reason=reason, details=details)

    def _check(self, text: str, cited: list[int], case: TestCase, judge: Judge) -> dict:
        row = self._verify(text, cited, case, judge, VERIFY_SYSTEM)
        if row["judge_verdict"] == "supported" and not row["ok"]:  # one more try at an exact quote
            try:
                row = {**self._verify(text, cited, case, judge, VERIFY_SYSTEM + REQUOTE_RULE), "first_evidence": row["evidence"]}
            except JudgeError:
                pass  # the first verdict stands: an unverified citation stays wrong
        return row

    def _verify(self, text: str, cited: list[int], case: TestCase, judge: Judge, system: str) -> dict:
        passages = "\n\n".join(f"[{n}] {case.contexts[n - 1].strip()}" for n in cited)
        user = f"<context>\n{passages}\n</context>\n\n<sentence>\n{text}\n</sentence>"
        v = judge.complete_json(system, user, ["verdict"])
        supported = str(v.get("verdict", "")).strip().lower() == "supported"
        evidence = str(v.get("evidence") or "")
        row = {"sentence": text, "cited": cited, "judge_verdict": "supported" if supported else "unsupported", "evidence": evidence}
        if supported and self.verify_evidence:
            m = find_quote(evidence, case.contexts, allowed=[n - 1 for n in cited])
            row["evidence_check"] = m.reason
            supported = m.found
        row["status"] = "correct" if supported else "wrong"
        row["ok"] = supported
        return row
