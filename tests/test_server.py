"""Run with: python -m pytest tests   (no API keys or network needed)."""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from server import db, main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", db.Database(tmp_path / "test.db"))
    for name in ("SARVAM_API_KEY", "TAVILY_API_KEY", "SARVAM_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    return TestClient(main.app)


def test_reasoning_settings(monkeypatch):
    monkeypatch.delenv("SARVAM_REASONING_EFFORT", raising=False)
    assert main.reasoning_fields("sarvam-105b") == {"reasoning_effort": "none"}
    assert main.reasoning_fields("glm5.3") == {"reasoning_effort": "low"}
    assert main.token_budget("glm5.3", 4096) == 8192
    assert main.token_budget("sarvam-105b", 4096) == 4096
    monkeypatch.setenv("SARVAM_REASONING_EFFORT", "none")
    assert main.reasoning_fields("glm5.3") == {"reasoning_effort": "low"}


@pytest.mark.parametrize("explicit, expected", [(True, []), (False, ["Selected learning notes"])])
def test_unchecking_every_source(client, explicit, expected):
    request = main.SyllabusRequest(topic="Cells", notes="Mitochondria make ATP.", sources_explicit=explicit)
    lesson = {"title": "Cells", "description": "d", "minutes": 1, "steps": [{"heading": "h", "say": "s"}]}
    session_id, _ = main.store_syllabus(request, [lesson])
    assert [s["title"] for s in main.DB.list_sources(session_id, selected_only=True)] == expected


def test_research_uses_notes(client, monkeypatch):
    seen = []

    async def fake_chat(messages, **kwargs):
        seen.append(json.dumps(messages))
        return "{}"

    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(main, "chat", fake_chat)
    assert client.post("/api/research", json={"topic": "Cells", "notes": "ZEBRA-NOTE"}).status_code == 200
    assert "ZEBRA-NOTE" in seen[0]


@pytest.mark.parametrize("fail_second", [False, True])
def test_boards_for_a_long_lesson(client, monkeypatch, fail_second):
    async def fake_chat(messages, **kwargs):
        prompt = messages[0]["content"]
        if fail_second and '"heading": "H4"' in prompt:
            raise main.HTTPException(502, "busy")
        board = [{"do": "add", "id": "a", "type": "box", "slot": "center", "text": "A"}]
        return json.dumps({"title": "T", "steps": [{"board": board}] * 4})

    monkeypatch.setattr(main, "chat", fake_chat)
    steps = [{"heading": f"H{i}", "say": f"Sentence {i}."} for i in range(15)]
    response = client.post("/api/beats", json={"title": "T", "steps": steps})
    assert response.status_code == 200
    result = response.json()["steps"]
    assert [s["say"] for s in result] == [s["say"] for s in steps]
    skipped = [i for i, s in enumerate(result) if s["drawing_skipped"]]
    assert skipped == ([4, 5, 6, 7] if fail_second else [])


def test_old_database_gets_missing_tables(tmp_path):
    connection = sqlite3.connect(tmp_path / "old.db")
    connection.execute(db._SCHEMA_STATEMENTS[0])  # only the sessions table
    db._ensure_schema(connection)
    names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert db._SCHEMA_NAMES <= names


def test_sketch_stays_inside_the_board(client):
    shapes = [{"line": [[0, 0], [500, -20]]}, {"circle": [95, 50, 40]},
              {"oval": [50, 50, 30, 10]}, {"label": [50, 90, "base"]}, {"line": [["x", 1]]}]
    action = {"do": "add", "type": "sketch", "slot": "bottom-right", "shapes": shapes}
    result = client.post("/api/board/layout", json={"actions": [action]}).json()
    assert not result["errors"]
    assert [op["t"] for op in result["ops"]] == ["path", "circle", "path", "text"]
    assert [w["code"] for w in result["warnings"]] == ["sketch_shapes_dropped"]
    for op in result["ops"]:
        for x, y in op.get("pts", [[op.get("x"), op.get("y")]]):
            assert 0 <= x <= 1000 and 0 <= y <= 620


@pytest.mark.parametrize("minutes, lengths", [(2, [2]), (3, [3]), (5, [3, 2]), (10, [3, 3, 2, 2]), (60, [3] * 20)])
def test_no_lesson_is_longer_than_three_minutes(client, monkeypatch, minutes, lengths):
    async def fake_lesson(req, *args, **kwargs):
        steps = [{"heading": f"Point {i}", "say": "s", "picture": "p", "minute_index": i} for i in range(req.minutes)]
        return {"title": "T", "description": "d", "minutes": req.minutes, "steps": steps, "quiz": None,
                "paragraphs": ["p"] * req.minutes, "topics": [f"Topic {i}" for i in range(req.minutes)]}

    monkeypatch.setattr(main, "build_continuous_lesson", fake_lesson)
    lessons = client.post("/api/syllabus", json={"topic": "Cells", "minutes": minutes}).json()["lessons"]
    assert [item["minutes"] for item in lessons] == lengths
    assert [p for item in lessons for p in item["points"]] == [f"Point {i}" for i in range(minutes)]


def test_edited_lessons_are_capped_too():
    capped = main._cap_lessons([{"title": "A", "description": "", "minutes": 5}])
    assert [(c["title"], c["minutes"]) for c in capped] == [("A (part 1)", 3), ("A (part 2)", 2)]
