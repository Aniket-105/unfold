"""Layout checks for crowded and multi-diagram boards (no FastAPI or API keys needed)."""
from server.lesson.layout import layout_actions

SHAPES = [{"line": [[0, 0], [100, 100]]}, {"circle": [50, 50, 30]}, {"label": [80, 10, "part"]}]
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
GRID = ("top-left", "top-center", "top-right", "middle-left", "center",
        "middle-right", "bottom-left", "bottom-center", "bottom-right")


def title(text="Title"):
    return {"do": "add", "id": "t", "type": "text", "slot": "title", "text": text}


def overlaps(result):
    rects = [c["rect"] for c in result.components.values()]
    return [(a, b) for i, a in enumerate(rects) for b in rects[i + 1:]
            if a["x"] < b["x"] + b["w"] - 1 and b["x"] < a["x"] + a["w"] - 1
            and a["y"] < b["y"] + b["h"] - 1 and b["y"] < a["y"] + a["h"] - 1]


def texts(result):
    return [op["text"] for op in result.ops if op["t"] == "text"]


def test_nine_long_boxes_do_not_overlap():
    result = layout_actions([{"do": "add", "id": f"b{i}", "type": "box", "slot": slot,
                              "text": f"Step {i} of the water cycle"} for i, slot in enumerate(GRID)])
    assert not result.errors and not overlaps(result)


def test_several_sketches_do_not_overlap():
    for slots in (CORNERS, GRID[:3] + GRID[6:]):
        result = layout_actions([title()] + [{"do": "add", "id": slot, "type": "sketch",
                                              "slot": slot, "shapes": SHAPES} for slot in slots])
        assert not result.errors and not overlaps(result)


def test_long_decision_text_wraps_instead_of_being_cut():
    result = layout_actions([{"do": "add", "id": "q", "type": "decision", "slot": "center",
                              "text": "Is it raining today?"}])
    assert not any(t.endswith("\u2026") for t in texts(result))


def test_long_title_stays_on_one_line_on_a_crowded_board():
    heading = "How water moves around the Earth"
    result = layout_actions([title(heading)] + [{"do": "add", "id": s, "type": "box", "slot": s,
                                                 "text": "Step"} for s in CORNERS])
    assert heading in texts(result)


def test_comparison_table_shows_all_text_without_colliding():
    rows = [["Feature", "Petrol", "Electric"], ["Running cost", "High", "Low"],
            ["Refuel time", "5 minutes", "30 minutes or more, depending on the charger"],
            ["Exhaust", "Yes", "None"]]
    result = layout_actions([title(), {"do": "add", "id": "c", "type": "table", "slot": "center", "rows": rows}])
    assert not any(t.endswith("\u2026") for t in texts(result))
    box = result.components["c"]["rect"]
    baselines = {op["text"]: op["y"] for op in result.ops if op["t"] == "text"}
    assert baselines["None"] - baselines["Yes"] < 1  # same row, not pushed down
    assert baselines["None"] < box["y"] + box["h"]
