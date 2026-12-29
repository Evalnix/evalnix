"""Deterministic evidence check: does a quote the judge offered really appear in the source?

A judge that says "supported" must quote the supporting text. If the quote cannot be found in the
context, the verdict is downgraded. This guards against lenient judges without trusting the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .text import normalize, split_sentences, tokens

MIN_QUOTE_TOKENS = 3
FUZZY_MATCH_RATIO = 0.85  # share of quote tokens that must appear as one contiguous run


@dataclass
class EvidenceMatch:
    found: bool
    source_index: int | None  # 0-based index of the context the quote (or its first sentence) was found in
    ratio: float
    reason: str


def find_quote(quote: str, sources: list[str], allowed: list[int] | None = None) -> EvidenceMatch:
    """Look for `quote` in `sources` (optionally only those indices in `allowed`).

    Accepts an exact normalised substring, or a near-verbatim match where at least
    FUZZY_MATCH_RATIO of the quote's tokens appear as one contiguous run (judges often
    drop a word or change punctuation). A "..." in the quote splits it into fragments
    that must each be found in the same source.

    Judges also join real sentences from different places into one quote. If the quote is not found
    as a whole, each of its sentences is looked up on its own, and every one must be found.
    """
    q_tokens = tokens(quote)
    if len(q_tokens) < MIN_QUOTE_TOKENS:
        return EvidenceMatch(False, None, 0.0, "quote missing or too short to verify")
    whole = _find_whole(quote, sources, allowed)
    if whole.found:
        return whole
    sentences = [s for part in _fragments(quote) for chunk in re.split(r"[;\n]", part) for s in split_sentences(chunk) if tokens(s)]
    if len(sentences) < 2:
        return whole
    matches = [_find_whole(s, sources, allowed) for s in sentences]
    n_found = sum(m.found for m in matches)
    ratio = min(m.ratio for m in matches)
    if n_found < len(matches):
        return EvidenceMatch(False, None, ratio, f"quote not found in the source ({n_found}/{len(matches)} sentences found)")
    return EvidenceMatch(True, matches[0].source_index, ratio, f"quote found as {len(matches)} separate sentences")


def _fragments(quote: str) -> list[str]:
    return [f for f in quote.replace("\u2026", "...").split("...") if len(tokens(f)) >= 2] or [quote]


def _find_whole(quote: str, sources: list[str], allowed: list[int] | None) -> EvidenceMatch:
    fragments = _fragments(quote)
    best = EvidenceMatch(False, None, 0.0, "quote not found in the source")
    for i, src in enumerate(sources):
        if allowed is not None and i not in allowed:
            continue
        ratios = [_fragment_ratio(f, src) for f in fragments]
        r = min(ratios)
        if r > best.ratio:
            best = EvidenceMatch(r >= FUZZY_MATCH_RATIO, i, r, "" if r >= FUZZY_MATCH_RATIO else "quote not found in the source")
    if best.found:
        best.reason = "quote found" if best.ratio == 1.0 else f"near-verbatim quote ({best.ratio:.0%} match)"
    return best


def _fragment_ratio(fragment: str, source: str) -> float:
    nf, ns = normalize(fragment), normalize(source)
    if nf and nf in ns:
        return 1.0
    ft, st = tokens(fragment), tokens(source)
    if not ft or not st:
        return 0.0
    m = SequenceMatcher(None, ft, st, autojunk=False).find_longest_match(0, len(ft), 0, len(st))
    return m.size / len(ft)
