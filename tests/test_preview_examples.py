"""Hand-authored example boards (tools/examples) and the preview utility.

Everything here runs offline against ``server.lesson.layout``: no API keys,
no network. Preview output is written to pytest's ``tmp_path`` (outside the
repository), never into the repo tree.
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tools" / "examples"
sys.path.insert(0, str(ROOT))

from server.lesson.layout import layout_actions  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "preview_sketch", ROOT / "tools" / "preview_sketch.py")
preview = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preview)

ELLIPSIS = "\u2026"
EXPECTED_EXAMPLES = {"bicycle.json", "chip.json", "comparison.json", "heart.json",
                     "rocket.json", "tree.json", "volcano.json", "windmill.json"}


def example_files():
    return sorted(EXAMPLES.glob("*.json"))


def load_example(path):
    return json.loads(path.read_text(encoding="utf-8"))


def op_points(op):
    if op["t"] == "path":
        return op["pts"]
    if op["t"] in ("line", "arrow"):
        return [[op["x"], op["y"]], [op["x2"], op["y2"]]]
    if op["t"] == "rect":
        return [[op["x"], op["y"]], [op["x"] + op["w"], op["y"] + op["h"]]]
    if op["t"] == "circle":
        return [[op["x"] - op["r"], op["y"] - op["r"]],
                [op["x"] + op["r"], op["y"] + op["r"]]]
    return [[op["x"], op["y"]]]


def assert_ops_on_board(ops):
    for op in ops:
        for x, y in op_points(op):
            assert 0 <= x <= 1000 and 0 <= y <= 620, f"{op} leaves the board"


# ---------------------------------------------------------------------------
# Example files shipped in tools/examples/
# ---------------------------------------------------------------------------

def test_all_hand_authored_examples_are_present():
    assert EXPECTED_EXAMPLES <= {p.name for p in example_files()}


@pytest.mark.parametrize("path", example_files(), ids=lambda p: p.name)
def test_example_layouts_without_errors_and_stays_on_board(path):
    result = layout_actions(load_example(path)["board"])
    assert not result.errors, result.errors
    assert result.ops, "example produced no painter ops"
    assert not any(op.get("text", "").endswith(ELLIPSIS)
                   for op in result.ops if op["t"] == "text")
    assert_ops_on_board(result.ops)


@pytest.mark.parametrize("path", [p for p in example_files() if p.name != "comparison.json"],
                         ids=lambda p: p.name)
def test_sketch_example_labels_are_drawn(path):
    data = load_example(path)
    result = layout_actions(data["board"])
    shown = [op["text"] for op in result.ops if op["t"] == "text"]
    for action in data["board"]:
        if action.get("type") != "sketch":
            continue
        for shape in action.get("shapes", []):
            label = shape.get("label")
            if label:
                assert label[2] in shown, f"{path.name}: label {label[2]!r} not drawn"
        if action.get("text"):
            assert action["text"] in shown, f"{path.name}: caption not drawn"


def test_comparison_example_table_shows_every_cell():
    data = load_example(EXAMPLES / "comparison.json")
    result = layout_actions(data["board"])
    assert not result.errors
    shown_text = " ".join(op["text"] for op in result.ops if op["t"] == "text")
    for action in data["board"]:
        for row in action.get("rows", []):
            for cell in row:
                # Cells may wrap onto two lines; the joined words must survive.
                assert " ".join(cell.split()) in " ".join(shown_text.split()), cell


def test_rocket_example_caption_and_window_label():
    result = layout_actions(load_example(EXAMPLES / "rocket.json")["board"])
    shown = [op["text"] for op in result.ops if op["t"] == "text"]
    assert "Rocket" in shown and "window" in shown


# ---------------------------------------------------------------------------
# tools/preview_sketch.py helpers
# ---------------------------------------------------------------------------

def test_preview_actions_unwraps_board_envelopes():
    board = [{"do": "add", "id": "b", "type": "box", "slot": "center", "text": "Hi"}]
    assert preview._actions({"board": board}) == board
    assert preview._actions({"actions": board}) == board
    assert preview._actions(board) == board
    single = board[0]
    assert preview._actions(single) == [single]


def sample_ops():
    result = layout_actions([{"do": "add", "id": "thing", "type": "sketch", "slot": "center",
                              "text": "Rocket & <fuel>",
                              "shapes": [{"line": [[50, 5], [65, 30], [65, 75], [35, 75], [50, 5]]},
                                         {"circle": [50, 40, 8], "color": "blue"},
                                         {"label": [82, 40, "window"]}]}])
    assert not result.errors
    return result.ops


def test_write_svg_renders_ops_and_escapes_text(tmp_path):
    path = tmp_path / "rocket.svg"
    preview.write_svg(sample_ops(), path)
    svg = path.read_text(encoding="utf-8")
    assert svg.startswith("<svg") and "</svg>" in svg
    assert "<path" in svg and "<circle" in svg and "<text" in svg
    assert "window" in svg
    assert "&amp;" in svg and "&lt;" in svg  # caption text is escaped, not raw markup


def test_write_png_renders_when_pillow_is_available(tmp_path):
    path = tmp_path / "rocket.png"
    rendered = preview.write_png(sample_ops(), path)
    try:
        import PIL  # noqa: F401
    except ImportError:
        assert rendered is False
    else:
        assert rendered is True
        assert path.is_file() and path.stat().st_size > 0
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_preview_cli_writes_svg_outside_the_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["preview_sketch.py",
                                      str(EXAMPLES / "rocket.json"),
                                      "--out", str(tmp_path / "previews")])
    preview.main()
    assert (tmp_path / "previews" / "rocket.svg").is_file()
    assert not (ROOT / "previews").exists()


def test_preview_cli_default_output_is_outside_the_repo(tmp_path, monkeypatch):
    default_out = Path(tempfile.gettempdir()) / "smashpaper_previews"
    svg = default_out / "rocket.svg"
    svg.unlink(missing_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["preview_sketch.py", str(EXAMPLES / "rocket.json")])
    try:
        preview.main()
        assert svg.is_file()
        assert not (tmp_path / "previews").exists()
        assert not (ROOT / "previews").exists()
    finally:
        svg.unlink(missing_ok=True)
        png = default_out / "rocket.png"
        png.unlink(missing_ok=True)
