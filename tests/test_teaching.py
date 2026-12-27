"""Lesson writing uses few model calls, and only redoes what is missing."""
import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from server.lesson import teaching

PART = {"heading": "h", "say": ("word " * 89 + "end.").strip(), "picture": "p"}


def write(minutes, language="English", drop=()):
    calls, sizes = [], []

    async def chat(messages, **kwargs):
        prompt = messages[0]["content"]
        calls.append(prompt)
        if prompt.startswith("Plan a continuous"):
            return "\n".join(f"{i + 1}. Topic number {i + 1} medium" for i in range(minutes))
        if "Minutes to write:" in prompt:
            wanted = [int(n) for n in re.findall(r'"minute": (\d+), "topic": "[^"]*", "sketch_level"', prompt)]
            sizes.append(len(wanted))
            return json.dumps({"minutes": [{"index": n, "parts": [PART, PART]} for n in wanted if n not in drop]})
        return json.dumps({"parts": [PART, PART]})

    req = SimpleNamespace(topic="t", level="Beginner", language=language, goal="g", minutes=minutes,
                          instruction="", notes="", research_plan=None)
    lesson = asyncio.run(teaching.build_continuous_lesson(req, chat, json.loads, lambda q: None))
    return lesson, len(calls), sizes


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.delenv("LESSON_MINUTES_PER_CALL", raising=False)
    monkeypatch.delenv("LESSON_PARALLEL", raising=False)


@pytest.mark.parametrize("minutes, calls", [(1, 2), (5, 4), (10, 6)])
def test_english_writes_two_minutes_per_call(minutes, calls):
    lesson, made, _ = write(minutes)
    assert made == calls
    assert [s["minute_index"] for s in lesson["steps"]] == [i for i in range(minutes) for _ in range(2)]


def test_other_languages_stay_at_one_minute_per_call():
    _, made, sizes = write(4, "Hindi")
    assert made == 5 and sizes == [1, 1, 1, 1]


def test_only_a_missing_minute_is_asked_for_again():
    lesson, made, _ = write(4, drop={2})
    assert made == 4 and len(lesson["paragraphs"]) == 4
