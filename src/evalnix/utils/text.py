"""Text helpers: normalisation, sentence splitting, citation markers, refusal detection."""

from __future__ import annotations

import re
import unicodedata

_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "}
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|mr|mrs|ms|dr|prof|no|fig|al)\.$", re.IGNORECASE)

# Sentences that talk about the documents rather than make a claim about the world.
_REFUSAL_PATTERNS = [
    r"\bno (?:document|source|passage|context|information)s?\b.{0,40}\b(?:answer|mention|contain|provide|address|cover)",
    r"\bnone of the (?:provided |given |retrieved )?(?:documents|sources|passages|contexts?)\b",
    r"\bthe (?:provided |given |retrieved )?(?:documents?|sources?|passages?|context)\s+(?:do(?:es)?\s+not|don't|doesn't)\s+"
    r"(?:contain|mention|provide|answer|include|cover|specify)",
    r"\b(?:is|are)\s+not\s+(?:mentioned|found|provided|covered|specified)\s+in\s+the\s+(?:provided |given )?"
    r"(?:documents?|sources?|passages?|context)",
    r"\bi (?:could not|couldn't|cannot|can't|was unable to) find\b",
    r"\b(?:i do not|i don't) (?:know|have (?:enough )?information)\b",
    r"\bthere is no (?:information|mention|evidence)\b.{0,30}\b(?:documents?|sources?|context)\b",
]
_REFUSAL = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)

# Where a disclaimer can end and a claim begin: "I could not find X, but Y", "X is not mentioned; Y".
_CONTRAST = re.compile(r"\s*[,;]?\s+(?:but|however|yet|although|though|nevertheless)\b,?\s+|\s*;\s+", re.IGNORECASE)
_CONCESSION = re.compile(r"^(?:although|though|even though|while|whilst)\b", re.IGNORECASE)
_MIN_CLAUSE_TOKENS = 3


def normalize(text: str) -> str:
    """Lower-case, unify quotes/dashes, drop citation markers, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    for a, b in _QUOTES.items():
        text = text.replace(a, b)
    text = _CITATION.sub(" ", text)
    text = re.sub(r"[^\w\s'%.,-]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip(" .,;:")


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w'%-]+", normalize(text))


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation, keeping common abbreviations intact."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text.strip())
    out: list[str] = []
    for p in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        elif p.strip():
            out.append(p.strip())
    return out


def citations(sentence: str) -> list[int]:
    """[1], [2, 3] and [1][4] -> [1, 2, 3, 4] (1-based, order kept, no duplicates)."""
    found: list[int] = []
    for group in _CITATION.findall(sentence):
        for n in re.split(r"\s*[,;]\s*", group):
            if n and int(n) not in found:
                found.append(int(n))
    return found


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", _CITATION.sub("", text)).strip()


def is_refusal_sentence(sentence: str) -> bool:
    return bool(_REFUSAL.search(sentence))


def split_units(answer: str) -> list[tuple[str, bool]]:
    """Sentences in order, each with True if it is only a statement about the documents.

    A sentence that mixes a disclaimer with a claim ("I could not find the policy, but returns take
    90 days [1]") is split, so the claim is still graded. A claim without its own citation keeps the
    citations of the sentence it came from.
    """
    units: list[tuple[str, bool]] = []
    for s in split_sentences(answer):
        units.extend(_split_mixed(s) if is_refusal_sentence(s) else [(s, False)])
    return units


def _split_mixed(sentence: str) -> list[tuple[str, bool]]:
    clauses = []
    for part in _CONTRAST.split(sentence):
        m = _REFUSAL.search(part)
        comma = part.find(",", m.end()) if m and _CONCESSION.match(part) else -1
        clauses += [part] if comma == -1 else [part[:comma], part[comma + 1 :]]
    clauses = [c.strip() for c in clauses if len(tokens(c)) >= _MIN_CLAUSE_TOKENS]
    if not any(is_refusal_sentence(c) for c in clauses) or all(is_refusal_sentence(c) for c in clauses):
        return [(sentence, True)]
    cited = citations(sentence)
    out = []
    for c in clauses:
        meta = is_refusal_sentence(c)
        if not meta and cited and not citations(c):
            c = f"{c} [{', '.join(map(str, cited))}]"
        out.append((c, meta))
    return out


def split_refusal(answer: str) -> tuple[list[str], list[str]]:
    """Separate meta-statements about the documents ("No document answers this") from content."""
    units = split_units(answer)
    return [s for s, meta in units if meta], [s for s, meta in units if not meta]


def number_contexts(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {c.strip()}" for i, c in enumerate(contexts, 1))
