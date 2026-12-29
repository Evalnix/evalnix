"""A scripted judge so tests run offline, with no model."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from evalnix.llm.base import JudgeError


class FakeJudge:
    name = "fake-judge"

    def __init__(self, handler: Callable[[str, str], dict[str, Any] | Exception]):
        self.handler = handler
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, required: list[str]) -> dict[str, Any]:
        self.calls.append((system, user))
        out = self.handler(system, user)
        if isinstance(out, Exception):
            raise out
        missing = [k for k in required if k not in out]
        if missing:
            raise JudgeError(f"missing {missing}")
        return out


@pytest.fixture
def fake_judge():
    return FakeJudge


CONTEXTS = [
    "Roman builders solved these problems through the search for the most suitable materials and the mastery of the orientation of thrusts.",
    "The dome fits within a perfect sphere of 150 Roman feet, or 43.30 meters in diameter.",
    "In the thickness of the dome are included large brick relieving arches that direct the thrusts onto the pillars of the rotunda.",
]


@pytest.fixture
def contexts():
    return list(CONTEXTS)
