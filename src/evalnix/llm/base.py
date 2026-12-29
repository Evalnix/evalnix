"""The judge interface every metric calls. Any backend that returns a JSON object works."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol


class JudgeError(RuntimeError):
    """The judge did not return a usable JSON answer after retries."""


class Judge(Protocol):
    name: str

    def complete_json(self, system: str, user: str, required: list[str]) -> dict[str, Any]:
        """Return a JSON object containing at least the `required` top-level keys, or raise JudgeError."""
        ...


def parse_json_object(text: str, required: list[str]) -> dict[str, Any]:
    """Lenient JSON parsing for small judges: strips code fences, finds the outermost object,
    and checks that the required keys are present."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start == -1 or end <= start:
            raise JudgeError(f"no JSON object in judge reply: {text[:200]!r}") from None
        try:
            obj = json.loads(t[start : end + 1])
        except json.JSONDecodeError as e:
            raise JudgeError(f"invalid JSON in judge reply: {e}; reply: {text[:200]!r}") from None
    if not isinstance(obj, dict):
        raise JudgeError(f"judge reply is not a JSON object: {text[:200]!r}")
    missing = [k for k in required if k not in obj]
    if missing:
        raise JudgeError(f"judge reply is missing required key(s) {missing}: {text[:200]!r}")
    return obj
