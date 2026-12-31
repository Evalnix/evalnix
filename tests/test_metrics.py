from evalnix import TestCase, Verdict, evaluate
from evalnix.llm.base import JudgeError
from evalnix.metrics import CitationCorrectness, Faithfulness

QUESTION = "How can we explain the solidity of the Pantheon's dome?"


def faith_handler(verdicts):
    def handler(system, user):
        if "atomic factual claims" in system:
            return {"claims": [v["claim"] for v in verdicts]}
        return {"verdicts": verdicts}
    return handler


def test_faithfulness_pass_with_verified_evidence(fake_judge, contexts):
    judge = fake_judge(faith_handler([
        {"claim": "The dome fits a sphere of 150 Roman feet.", "verdict": "supported", "evidence": "a perfect sphere of 150 Roman feet"},
    ]))
    r = Faithfulness().score(TestCase(QUESTION, "The dome fits a sphere of 150 Roman feet [2].", contexts), judge)
    assert r.verdict == Verdict.PASS and r.score == 1.0
    assert r.details[0]["evidence_source"] == 2


def test_faithfulness_downgrades_unverifiable_evidence(fake_judge, contexts):
    # lenient judge says "supported" but quotes text that is not in the context
    judge = fake_judge(faith_handler([
        {"claim": "The dome is covered in gold.", "verdict": "supported", "evidence": "the dome was covered in solid gold leaf"},
    ]))
    r = Faithfulness().score(TestCase(QUESTION, "The dome is covered in gold [1].", contexts), judge)
    assert r.verdict == Verdict.FAIL and r.score == 0.0
    assert r.details[0]["judge_verdict"] == "supported" and r.details[0]["supported"] is False


def test_faithfulness_refusal_is_not_applicable(fake_judge, contexts):
    judge = fake_judge(lambda s, u: {"claims": []})
    r = Faithfulness().score(TestCase(QUESTION, "No document seems to precisely answer your question.", contexts), judge)
    assert r.verdict == Verdict.NOT_APPLICABLE and r.score is None
    assert judge.calls == []  # no judge call needed


def test_faithfulness_disclaimer_not_graded_as_claim(fake_judge, contexts):
    judge = fake_judge(faith_handler([
        {"claim": "The dome is 43.30 meters in diameter.", "verdict": "supported", "evidence": "43.30 meters in diameter"},
    ]))
    answer = "No document seems to precisely answer your question. However, the dome is 43.30 meters in diameter [2]."
    r = Faithfulness().score(TestCase(QUESTION, answer, contexts), judge)
    assert r.verdict == Verdict.PASS
    assert "No document" not in judge.calls[0][1]  # the disclaimer never reached claim extraction


def test_faithfulness_missing_contexts_is_not_applicable(fake_judge):
    r = Faithfulness().score(TestCase(QUESTION, "Some answer."), fake_judge(lambda s, u: {}))
    assert r.verdict == Verdict.NOT_APPLICABLE and "contexts" in r.reason


def test_faithfulness_judge_failure_is_error_not_nan(fake_judge, contexts):
    r = Faithfulness().score(TestCase(QUESTION, "The dome is big [1].", contexts), fake_judge(lambda s, u: JudgeError("bad json")))
    assert r.verdict == Verdict.ERROR and r.score is None and "bad json" in r.error


def cite_handler(supported_by: dict[int, str]):
    """Supports a sentence only if one of the cited passages is in `supported_by`, quoting it."""
    def handler(system, user):
        for n, quote in supported_by.items():
            if f"[{n}]" in user.split("</context>")[0]:
                return {"verdict": "supported", "evidence": quote}
        return {"verdict": "unsupported", "evidence": ""}
    return handler


def test_citation_correct_wrong_missing_invalid(fake_judge, contexts):
    judge = fake_judge(cite_handler({3: "large brick relieving arches that direct the thrusts onto the pillars of the rotunda"}))
    answer = (
        "Relieving arches direct the thrusts onto the pillars [3]. "   # correct
        "Relieving arches direct the thrusts onto the pillars [1]. "   # wrong passage
        "The dome fits a sphere of 150 Roman feet. "                    # missing citation
        "Builders chose suitable materials [7]."                        # invalid number
    )
    r = CitationCorrectness().score(TestCase(QUESTION, answer, contexts), judge)
    statuses = [d["status"] for d in r.details]
    assert statuses == ["correct", "wrong", "missing", "invalid"]
    assert r.verdict == Verdict.FAIL and r.score == 0.25


def test_citation_quote_must_come_from_cited_passage(fake_judge, contexts):
    # judge claims support but quotes passage 3 while the sentence cites passage 1
    judge = fake_judge(lambda s, u: {"verdict": "supported", "evidence": "large brick relieving arches that direct the thrusts"})
    r = CitationCorrectness().score(TestCase(QUESTION, "Relieving arches direct the thrusts onto the pillars [1].", contexts), judge)
    assert r.details[0]["status"] == "wrong" and r.verdict == Verdict.FAIL


def test_citation_refusal_not_applicable(fake_judge, contexts):
    r = CitationCorrectness().score(TestCase(QUESTION, "No document seems to precisely answer your question.", contexts), fake_judge(lambda s, u: {}))
    assert r.verdict == Verdict.NOT_APPLICABLE


def test_evaluate_report_counts(fake_judge, contexts):
    judge = fake_judge(faith_handler([
        {"claim": "The dome fits a sphere of 150 Roman feet.", "verdict": "supported", "evidence": "a perfect sphere of 150 Roman feet"},
    ]))
    cases = [TestCase(QUESTION, "The dome fits a sphere of 150 Roman feet [2].", contexts),
             TestCase(QUESTION, "No document seems to precisely answer your question.", contexts)]
    s = evaluate(cases, [Faithfulness()], judge, max_workers=1)["faithfulness"]
    assert (s.passed, s.not_applicable, s.errors, s.pass_rate) == (1, 1, 0, 1.0)


def gate_handler(citation_reply):
    """Answers the citation check with `citation_reply`; faithfulness always finds one supported claim."""
    claim = {"claim": "The dome is 43.30 meters in diameter.", "verdict": "supported", "evidence": "43.30 meters in diameter"}
    faith = faith_handler([claim])
    return lambda system, user: citation_reply if "<sentence>" in user else faith(system, user)


GATE_METRICS = [Faithfulness(), CitationCorrectness()]  # faithfulness listed first: the gate must reorder
WRONG = {"verdict": "unsupported", "evidence": ""}


def test_citation_fail_zeroes_faithfulness_without_judging(fake_judge, contexts):
    judge = fake_judge(gate_handler(WRONG))
    res = evaluate([TestCase(QUESTION, "The dome is 43.30 meters in diameter [1].", contexts)], GATE_METRICS, judge, citation_gate=True).results[0]
    f = res["faithfulness"]
    assert f.verdict == Verdict.FAIL and f.score == 0.0 and "citation check failed" in f.reason
    assert len(judge.calls) == 1  # only the citation check
    assert list(res) == ["faithfulness", "citation_correctness"]  # caller's order is kept


def test_faithfulness_judged_when_citation_passes_or_errors(fake_judge, contexts):
    case = TestCase(QUESTION, "The dome is 43.30 meters in diameter [2].", contexts)
    for reply, expected in [({"verdict": "supported", "evidence": "43.30 meters in diameter"}, Verdict.PASS),
                            (JudgeError("bad json"), Verdict.ERROR)]:
        judge = fake_judge(gate_handler(reply))
        res = evaluate([case], GATE_METRICS, judge, citation_gate=True).results[0]
        assert res["citation_correctness"].verdict == expected
        assert res["faithfulness"].verdict == Verdict.PASS and len(judge.calls) == 3


def test_refusal_is_not_gated(fake_judge, contexts):
    case = TestCase(QUESTION, "No document seems to precisely answer your question.", contexts)
    res = evaluate([case], GATE_METRICS, fake_judge(gate_handler(WRONG)), citation_gate=True).results[0]
    assert res["faithfulness"].verdict == Verdict.NOT_APPLICABLE


def test_metrics_are_independent_by_default(fake_judge, contexts):
    case = TestCase(QUESTION, "The dome is 43.30 meters in diameter [1].", contexts)
    res = evaluate([case], GATE_METRICS, fake_judge(gate_handler(WRONG))).results[0]
    assert res["citation_correctness"].verdict == Verdict.FAIL and res["faithfulness"].verdict == Verdict.PASS


def test_show_notes_gated_cases_only(fake_judge, contexts, capsys):
    case = TestCase(QUESTION, "The dome is 43.30 meters in diameter [1].", contexts)
    evaluate([case, case], GATE_METRICS, fake_judge(gate_handler(WRONG)), max_workers=1, citation_gate=True).show()
    assert "note: faithfulness was not judged for 2 cases: citation_correctness failed" in capsys.readouterr().out
    evaluate([case], GATE_METRICS, fake_judge(gate_handler(WRONG))).show()
    assert "note:" not in capsys.readouterr().out


GOOD_QUOTE = "a perfect sphere of 150 Roman feet"


def requote_handler(second):
    """First reply cites a passage number instead of quoting; the retry replies with `second`."""
    def handler(system, user):
        if "atomic factual claims" in system:
            return {"claims": ["The dome fits a sphere of 150 Roman feet."]}
        v = second if "You already judged" in system else {"verdict": "supported", "evidence": "[2]"}
        if isinstance(v, Exception):
            return v
        return v if "<sentence>" in user else {"verdicts": [v]}
    return handler


def test_one_retry_for_an_exact_quote(fake_judge, contexts):
    case = TestCase(QUESTION, "The dome fits a sphere of 150 Roman feet [2].", contexts)
    for metric, calls in [(Faithfulness(), 3), (CitationCorrectness(), 2)]:
        for second, expected in [({"verdict": "supported", "evidence": GOOD_QUOTE}, Verdict.PASS),
                                 ({"verdict": "supported", "evidence": "[2]"}, Verdict.FAIL),
                                 ({"verdict": "unsupported", "evidence": ""}, Verdict.FAIL),
                                 (JudgeError("bad json"), Verdict.FAIL)]:
            judge = fake_judge(requote_handler(second))
            assert metric.score(case, judge).verdict == expected
            assert len(judge.calls) == calls  # exactly one retry


def test_uncited_sentence_can_use_next_citation_if_verified(fake_judge, contexts):
    answer = "The dome fits a sphere of 150 Roman feet. It is 43.30 meters in diameter [2]."
    case = TestCase(QUESTION, answer, contexts)

    def statuses(handler, **kw):
        return [d["status"] for d in CitationCorrectness(**kw).score(case, fake_judge(handler)).details]

    supports = cite_handler({2: GOOD_QUOTE})
    assert statuses(supports) == ["correct", "correct"]
    assert statuses(supports, use_next_citation=False) == ["missing", "correct"]

    def only_second(system, user):  # the next passage does not support the uncited sentence
        return {"verdict": "supported", "evidence": GOOD_QUOTE} if "43.30" in user.split("<sentence>")[1] else WRONG

    assert statuses(only_second) == ["missing", "correct"]


def test_off_topic_answer_is_still_checked(fake_judge, contexts):
    claim = {"claim": "The dome is 43.30 meters in diameter.", "verdict": "supported", "evidence": "43.30 meters in diameter"}

    def handler(system, user):
        if "atomic factual claims" in system and "Question:" in user:
            return {"claims": []}  # judge ignores facts that do not address the question
        return faith_handler([claim])(system, user)

    case = TestCase("Who won the race?", "The dome is 43.30 meters in diameter [2].", contexts)
    assert Faithfulness().score(case, fake_judge(handler)).verdict == Verdict.PASS

    judge = fake_judge(lambda s, u: {"claims": []})  # truly no claims: still not applicable, after one more look
    assert Faithfulness().score(case, judge).verdict == Verdict.NOT_APPLICABLE and len(judge.calls) == 2
