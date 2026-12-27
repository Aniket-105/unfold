"""Layout checks for crowded and multi-diagram boards (no FastAPI or API keys needed).

Ported from the v17 reference pack and exercised against the current
``server.lesson.layout`` API: :func:`layout_actions` returns a result with
``.ops`` / ``.errors`` / ``.warnings`` / ``.components`` (each component a
dict carrying a ``rect``), and :func:`compile_board` returns the same as a
plain dict.

Run from the repository root with:  python -m pytest tests/test_layout.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.lesson.layout import compile_board, layout_actions  # noqa: E402

SHAPES = [{"line": [[0, 0], [100, 100]]}, {"circle": [50, 50, 30]}, {"label": [80, 10, "part"]}]
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
GRID = ("top-left", "top-center", "top-right", "middle-left", "center",
        "middle-right", "bottom-left", "bottom-center", "bottom-right")
ELLIPSIS = "\u2026"


def title(text="Title"):
    return {"do": "add", "id": "t", "type": "text", "slot": "title", "text": text}


def overlaps(result):
    rects = [c["rect"] for c in result.components.values()]
    return [(a, b) for i, a in enumerate(rects) for b in rects[i + 1:]
            if a["x"] < b["x"] + b["w"] - 1 and b["x"] < a["x"] + a["w"] - 1
            and a["y"] < b["y"] + b["h"] - 1 and b["y"] < a["y"] + a["h"] - 1]


def texts(result):
    return [op["text"] for op in result.ops if op["t"] == "text"]


def box(component_id, slot, text):
    return {"do": "add", "id": component_id, "type": "box", "slot": slot, "text": text}


# ---------------------------------------------------------------------------
# Crowded boards: many boxes must shrink/wrap instead of overlapping
# ---------------------------------------------------------------------------

def test_nine_long_boxes_do_not_overlap():
    result = layout_actions([box(f"b{i}", slot, f"Step {i} of the water cycle")
                             for i, slot in enumerate(GRID)])
    assert not result.errors and not overlaps(result)


def test_nine_long_box_labels_wrap_without_being_cut():
    result = layout_actions([box(f"b{i}", slot, f"Step {i} of the water cycle")
                             for i, slot in enumerate(GRID)])
    assert not result.errors and not overlaps(result)
    assert not any(t.endswith(ELLIPSIS) for t in texts(result))
    # Every box's words survive wrapping, in order.
    assert " ".join(texts(result)).split() == (
        " ".join(f"Step {i} of the water cycle" for i in range(9)).split())


def test_crowded_board_boxes_stay_within_one_grid_column():
    # Four or more items (title/footer excluded) are "crowded" in v17:
    # boxes are capped at one 280px grid column so neighbours keep clear.
    result = layout_actions([box(s, s, "Evaporation moves water into the air")
                             for s in CORNERS])
    assert not result.errors and not overlaps(result)
    for component in result.components.values():
        assert component["rect"]["w"] <= 281


def test_long_box_labels_wrap_on_a_crowded_board():
    text = "Evaporation moves water into the air"
    result = layout_actions([box(s, s, text) for s in CORNERS])
    assert not result.errors and not overlaps(result)
    assert not any(t.endswith(ELLIPSIS) for t in texts(result))
    assert " ".join(texts(result)).split() == (f"{text} " * 4).split()


def test_solo_long_box_shows_its_full_text():
    text = "Evaporation moves water into the air and clouds carry it away"
    result = layout_actions([box("b", "center", text)])
    assert not result.errors
    assert not any(t.endswith(ELLIPSIS) for t in texts(result))
    assert " ".join(texts(result)) == text


def test_long_title_stays_on_one_line_on_a_crowded_board():
    heading = "How water moves around the Earth"
    result = layout_actions([title(heading)] + [box(s, s, "Step") for s in CORNERS])
    assert heading in texts(result)


# ---------------------------------------------------------------------------
# Wrapped decision / box labels
# ---------------------------------------------------------------------------

def test_long_decision_text_wraps_instead_of_being_cut():
    result = layout_actions([{"do": "add", "id": "q", "type": "decision", "slot": "center",
                              "text": "Is it raining today?"}])
    assert not any(t.endswith(ELLIPSIS) for t in texts(result))
    assert " ".join(texts(result)) == "Is it raining today?"
    assert len(texts(result)) > 1  # wrapped onto several lines inside the diamond


def test_short_decision_text_is_shown_in_full():
    result = layout_actions([{"do": "add", "id": "q", "type": "decision", "slot": "center",
                              "text": "Raining?"}])
    assert texts(result) == ["Raining?"]


# ---------------------------------------------------------------------------
# Several sketches on one board
# ---------------------------------------------------------------------------

def test_several_sketches_do_not_overlap():
    for slots in (CORNERS, GRID[:3] + GRID[6:]):
        result = layout_actions([title()] + [{"do": "add", "id": slot, "type": "sketch",
                                              "slot": slot, "shapes": SHAPES} for slot in slots])
        assert not result.errors and not overlaps(result)


def test_multiple_sketches_keep_their_labels_and_stay_on_the_board():
    result = layout_actions([title()] + [{"do": "add", "id": s, "type": "sketch",
                                          "slot": s, "shapes": SHAPES} for s in CORNERS])
    assert not result.errors and not overlaps(result)
    assert texts(result).count("part") == len(CORNERS)
    for op in result.ops:
        points = op.get("pts") or [[op.get("x"), op.get("y")]]
        if op["t"] in ("line", "arrow"):
            points = [[op["x"], op["y"]], [op["x2"], op["y2"]]]
        for x, y in points:
            assert 0 <= x <= 1000 and 0 <= y <= 620


def test_sketch_caption_stays_inside_its_component():
    result = layout_actions([{"do": "add", "id": "s", "type": "sketch", "slot": "center",
                              "text": "Rocket",
                              "shapes": [{"line": [[50, 5], [65, 30], [65, 75],
                                                   [35, 75], [35, 30], [50, 5]]},
                                         {"label": [82, 40, "window"]}]}])
    assert not result.errors
    rect = result.components["s"]["rect"]
    captions = [op for op in result.ops if op["t"] == "text" and op["text"] == "Rocket"]
    assert captions, "sketch caption was not drawn"
    for op in captions:
        assert rect["y"] <= op["y"] <= rect["y"] + rect["h"]


def test_sketch_shapes_are_clamped_and_invalid_ones_dropped():
    # The layout-API equivalent of the reference pack's board-endpoint check.
    shapes = [{"line": [[0, 0], [500, -20]]}, {"circle": [95, 50, 40]},
              {"oval": [50, 50, 30, 10]}, {"label": [50, 90, "base"]}, {"line": [["x", 1]]}]
    result = layout_actions([{"do": "add", "type": "sketch", "slot": "bottom-right",
                              "shapes": shapes}])
    assert not result.errors
    assert [op["t"] for op in result.ops] == ["path", "circle", "path", "text"]
    assert [w["code"] for w in result.warnings] == ["sketch_shapes_dropped"]
    for op in result.ops:
        for x, y in op.get("pts", [[op.get("x"), op.get("y")]]):
            assert 0 <= x <= 1000 and 0 <= y <= 620


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def test_comparison_table_shows_all_text_without_colliding():
    rows = [["Feature", "Petrol", "Electric"], ["Running cost", "High", "Low"],
            ["Refuel time", "5 minutes", "30 minutes or more, depending on the charger"],
            ["Exhaust", "Yes", "None"]]
    result = layout_actions([title(), {"do": "add", "id": "c", "type": "table", "slot": "center", "rows": rows}])
    assert not any(t.endswith(ELLIPSIS) for t in texts(result))
    box_rect = result.components["c"]["rect"]
    baselines = {op["text"]: op["y"] for op in result.ops if op["t"] == "text"}
    assert baselines["None"] - baselines["Yes"] < 1  # same row, not pushed down
    assert baselines["None"] < box_rect["y"] + box_rect["h"]


def test_short_table_shows_every_cell_on_its_own_row():
    rows = [["Feature", "Petrol", "Electric"], ["Cost", "High", "Low"],
            ["Exhaust", "Yes", "None"]]
    result = layout_actions([title("Cars"), {"do": "add", "id": "c", "type": "table",
                                             "slot": "center", "rows": rows}])
    assert not result.errors
    shown = texts(result)
    for row in rows:
        for cell in row:
            assert cell in shown
    baselines = {op["text"]: op["y"] for op in result.ops if op["t"] == "text"}
    assert baselines["Low"] == baselines["High"] == baselines["Cost"]
    assert baselines["None"] == baselines["Yes"] == baselines["Exhaust"]
    assert baselines["None"] > baselines["Low"]  # later row drawn lower


def test_table_stays_inside_the_board():
    rows = [["Feature", "Petrol", "Electric", "Hybrid"],
            ["Refuel time", "5 minutes", "30 minutes or more", "5 minutes"]]
    result = layout_actions([title(), {"do": "add", "id": "c", "type": "table",
                                       "slot": "center", "rows": rows}])
    assert not result.errors and not overlaps(result)
    rect = result.components["c"]["rect"]
    assert rect["x"] >= 0 and rect["y"] >= 0
    assert rect["x"] + rect["w"] <= 1000 and rect["y"] + rect["h"] <= 620


# ---------------------------------------------------------------------------
# Current API shape
# ---------------------------------------------------------------------------

def test_layout_actions_result_shape():
    result = layout_actions([box("b", "center", "Hi")])
    assert result.ok and result.errors == [] and result.warnings == []
    assert result.ops and all(op["t"] for op in result.ops)
    assert result.components["b"]["rect"]["w"] > 0
    assert result["ops"] == result.ops  # dict-style access mirrors the attributes


def test_compile_board_returns_the_same_layout_as_a_dict():
    actions = [box("b", "center", "Hi")]
    compiled = compile_board(actions)
    result = layout_actions(actions)
    assert compiled["ok"] is True
    assert compiled["ops"] == result.ops
    assert compiled["components"] == result.components
    assert compiled["width"] == 1000 and compiled["height"] == 620
