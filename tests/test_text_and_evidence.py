from evalnix.utils.evidence import find_quote
from evalnix.utils.text import citations, is_refusal_sentence, split_refusal, split_sentences, strip_citations


def test_citations_parsing():
    assert citations("Thrusts go to the pillars [3].") == [3]
    assert citations("Both apply [1, 2] and also [2][4].") == [1, 2, 4]
    assert citations("No citation here.") == []
    assert strip_citations("Thrusts go to the pillars [3].") == "Thrusts go to the pillars."


def test_sentence_split_keeps_abbreviations():
    s = split_sentences("Romans used concrete, e.g. pozzolana [1]. The dome is 43.30 m wide [2]. It works.")
    assert s == ["Romans used concrete, e.g. pozzolana [1].", "The dome is 43.30 m wide [2].", "It works."]


def test_refusal_detection():
    assert is_refusal_sentence("No document seems to precisely answer your question.")
    assert is_refusal_sentence("The provided documents do not mention the cause.")
    assert is_refusal_sentence("I could not find this in the sources.")
    assert not is_refusal_sentence("The dome is 43.30 meters wide.")
    meta, content = split_refusal("No document seems to precisely answer your question. However, the dome is 43 m wide [2].")
    assert len(meta) == 1 and content == ["However, the dome is 43 m wide [2]."]


def test_quote_found_exact_and_near_verbatim(contexts):
    m = find_quote("a perfect sphere of 150 Roman feet", contexts)
    assert m.found and m.source_index == 1 and m.ratio == 1.0
    # judge dropped a word and changed punctuation
    m = find_quote("large relieving arches that direct the thrusts onto the pillars of the rotunda", contexts)
    assert m.found and m.source_index == 2


def test_quote_rejected_when_invented_or_trivial(contexts):
    assert not find_quote("the dome was painted gold by Hadrian himself", contexts).found
    assert not find_quote("the dome", contexts).found  # too short to verify
    assert not find_quote("", contexts).found


def test_quote_restricted_to_cited_passages(contexts):
    q = "large brick relieving arches that direct the thrusts onto the pillars"
    assert find_quote(q, contexts, allowed=[2]).found
    assert not find_quote(q, contexts, allowed=[0]).found


def test_quote_joined_from_real_sentences(contexts):
    joined = "The dome fits within a perfect sphere of 150 Roman feet. In the thickness of the dome are included large brick relieving arches."
    m = find_quote(joined, contexts)
    assert m.found and m.source_index == 1
    assert not find_quote(joined, contexts, allowed=[1]).found  # second sentence is not in the cited passage


def test_quote_with_one_invented_sentence_rejected(contexts):
    q = "The dome fits within a perfect sphere of 150 Roman feet. It was painted gold by Hadrian himself."
    m = find_quote(q, contexts)
    assert not m.found and "1/2 sentences" in m.reason


def test_quote_joined_across_lines_from_truncated_passages():
    sources = ["The cat is endemic to Borneo. It lives in forests and hunts small an", "The other cat lives on the island of Sumatra."]
    assert find_quote("It lives in forests and hunts small an\n[2] The other cat lives on the island of Sumatra.", sources).found
