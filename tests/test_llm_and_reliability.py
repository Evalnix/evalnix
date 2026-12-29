import pytest

from evalnix import MetricResult, Verdict
from evalnix.llm.base import JudgeError, parse_json_object
from evalnix.reliability import calibrate, cohen_kappa, corrected_rate


def test_parse_json_lenient():
    assert parse_json_object('```json\n{"verdict": "supported"}\n```', ["verdict"]) == {"verdict": "supported"}
    assert parse_json_object('Sure! Here it is: {"claims": ["a"]} Hope that helps.', ["claims"]) == {"claims": ["a"]}
    with pytest.raises(JudgeError):
        parse_json_object('{"claims": []}', ["verdicts"])  # required key missing
    with pytest.raises(JudgeError):
        parse_json_object("no json here", ["x"])


def test_cohen_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert round(cohen_kappa([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]), 3) == 0.333


def test_calibrate_false_pass_and_threshold():
    res = [MetricResult("m", Verdict.PASS, 1.0), MetricResult("m", Verdict.PASS, 0.9), MetricResult("m", Verdict.FAIL, 0.2),
           MetricResult("m", Verdict.PASS, 1.0), MetricResult("m", Verdict.NOT_APPLICABLE)]
    human = [True, False, False, True, True]
    c = calibrate(res, human)
    assert c.n == 4 and c.skipped == 1
    assert c.false_pass_rate == 0.5  # 1 of 2 human-fail items passed
    assert c.best_threshold == 1.0 and c.best_threshold_kappa == 1.0  # a stricter threshold agrees perfectly


def test_corrected_rate():
    assert corrected_rate(0.30, recall=0.8, false_alarm_rate=0.1) == pytest.approx(0.2857, abs=1e-3)
    assert corrected_rate(0.05, recall=0.8, false_alarm_rate=0.1) == 0.0  # below the judge's own noise
    assert corrected_rate(0.5, recall=0.2, false_alarm_rate=0.3) is None  # judge no better than chance
