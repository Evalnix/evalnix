"""Faithfulness: is every factual claim in the answer supported by the retrieved contexts?

Differences from the common claim-ratio design:
  * Disclaimers about the documents ("No document answers your question") are separated before
    claim extraction, so they are never graded as unsupported facts.
  * An answer that is only a refusal is NOT_APPLICABLE: there is nothing to verify.
  * Every "supported" verdict must quote its evidence, and the quote is checked against the
    contexts in code. The judge gets one more try at an exact quote; a claim whose quote still
    cannot be found is downgraded to unsupported.
  * The verdict is binary (all claims supported = pass) with the claim-level score alongside.
"""

from __future__ import annotations

from ..llm.base import Judge, JudgeError
from ..types import MetricResult, TestCase, Verdict
from ..utils.evidence import find_quote
from ..utils.text import number_contexts, split_refusal, strip_citations
from .base import REQUOTE_RULE, Metric

EXTRACT_SYSTEM = """You split an answer into atomic factual claims.

Rules:
- A claim is one self-contained factual statement that can be checked against documents.
- Resolve pronouns so each claim stands alone.
- Do NOT include statements about the documents themselves (for example "the documents do not say"),
  opinions, greetings or questions.
- Keep the answer's meaning; do not add facts.

Return: {"claims": ["claim 1", "claim 2", ...]}"""

VERIFY_SYSTEM = """You check claims against numbered context passages.

For each claim decide whether the context passages state it, or directly imply it.
- "supported": the passages state it. You MUST copy, word for word, the sentence or phrase from
  the passages that supports it into "evidence".
- "unsupported": the passages do not state it, or contradict it. Being on the same topic is not
  enough. Use "evidence": "".
Use only the passages, never your own knowledge.

Return: {"verdicts": [{"claim": "...", "verdict": "supported" | "unsupported", "evidence": "..."}]}"""


class Faithfulness(Metric):
    """Share of claims supported by the contexts, with quoted, code-verified evidence.

    threshold: minimum share of supported claims for a pass (1.0 = every claim must be supported).
    verify_evidence: downgrade "supported" verdicts whose quote is not found in the contexts.
    """

    name = "faithfulness"
    requires = ("question", "answer", "contexts")

    def __init__(self, threshold: float = 1.0, verify_evidence: bool = True):
        self.threshold = threshold
        self.verify_evidence = verify_evidence

    def _score(self, case: TestCase, judge: Judge) -> MetricResult:
        meta, content = split_refusal(case.answer)
        if not content:
            return MetricResult(self.name, Verdict.NOT_APPLICABLE, reason="answer is a refusal; nothing to verify",
                                details=[{"skipped_meta_sentence": s} for s in meta])

        body = strip_citations(" ".join(content))
        answer = f"<answer>\n{body}\n</answer>"
        claims = self._extract(f"Question: {case.question}\n\n{answer}", judge)
        if not claims:
            # Judges drop facts that do not address the question. Relevance is not faithfulness: look again without it.
            claims = self._extract(answer, judge)
        if not claims:
            return MetricResult(self.name, Verdict.NOT_APPLICABLE, reason="no factual claims found in the answer")

        details = self._verify(claims, case, judge, VERIFY_SYSTEM)
        retry = [i for i, d in enumerate(details) if d["judge_verdict"] == "supported" and not d["supported"]]
        if retry:
            try:
                second = self._verify([claims[i] for i in retry], case, judge, VERIFY_SYSTEM + REQUOTE_RULE)
            except JudgeError:
                second = []  # the first verdicts stand: unverified claims stay unsupported
            for i, row in zip(retry, second):
                details[i] = {**row, "first_evidence": details[i]["evidence"]}
        details += [{"skipped_meta_sentence": s} for s in meta]

        n_ok = sum(1 for d in details if d.get("supported"))
        score = n_ok / len(claims)
        verdict = Verdict.PASS if score >= self.threshold - 1e-9 else Verdict.FAIL
        unsupported = [d["claim"] for d in details if "claim" in d and not d["supported"]]
        reason = f"{n_ok}/{len(claims)} claims supported" + (f"; first unsupported: {unsupported[0]!r}" if unsupported else "")
        return MetricResult(self.name, verdict, score=score, reason=reason, details=details)

    def _extract(self, user: str, judge: Judge) -> list[str]:
        claims = judge.complete_json(EXTRACT_SYSTEM, user, ["claims"])["claims"]
        return [c.strip() for c in claims if isinstance(c, str) and c.strip()]

    def _verify(self, claims: list[str], case: TestCase, judge: Judge, system: str) -> list[dict]:
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
        user = f"<context>\n{number_contexts(case.contexts)}\n</context>\n\n<claims>\n{listing}\n</claims>"
        raw = judge.complete_json(system, user, ["verdicts"])["verdicts"]
        rows = []
        for i, claim in enumerate(claims):
            v = raw[i] if i < len(raw) and isinstance(raw[i], dict) else {}
            supported = str(v.get("verdict", "")).strip().lower() == "supported"
            evidence = str(v.get("evidence") or "")
            row = {"claim": claim, "judge_verdict": "supported" if supported else "unsupported", "evidence": evidence}
            if supported and self.verify_evidence:
                m = find_quote(evidence, case.contexts)
                row["evidence_check"] = m.reason
                if m.found:
                    row["evidence_source"] = m.source_index + 1
                else:
                    supported = False
            row["supported"] = supported
            rows.append(row)
        return rows
