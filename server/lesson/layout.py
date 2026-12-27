"""Server-owned declarative board layout.

The model emits *what* to draw and *where it belongs semantically* (a slot),
never raw pixels.  This module is the single place that turns those
declarative actions into the painter operations the browser already knows
how to animate::

    {"t": "text",  "x": ..., "y": ..., "text": ..., "size": ..., "center": True, "c": ...}
    {"t": "rect",  "x": ..., "y": ..., "w": ..., "h": ..., "c": ...}
    {"t": "line",  "x": ..., "y": ..., "x2": ..., "y2": ..., "c": ...}
    {"t": "arrow", "x": ..., "y": ..., "x2": ..., "y2": ..., "c": ...}
    {"t": "circle", "x": ..., "y": ..., "r": ..., "c": ...}
    {"t": "path",  "pts": [[x, y], ...], "c": ...}

Canonical action format (from the architecture doc)::

    [
        {"do": "add", "id": "bat", "type": "battery", "slot": "left"},
        {"do": "add", "id": "r1", "type": "resistor", "slot": "right"},
        {"do": "connect", "from": "bat", "to": "r1"},
        {"do": "label", "target": "bat", "text": "9 V"},
    ]

Component kinds: ``text``, ``formula``, ``box``, ``arrow``, ``axes``,
``curve``, ``battery``, ``resistor``, ``wire``, ``table``.

Design rules:

* Deterministic: same actions in -> same ops out.  No randomness, no
  dependence on dict/hash ordering.
* Server-owned geometry: coordinates in the output are computed only here,
  from slots.  Raw coordinates in an action (``x``, ``y``, ``x2``, ``y2``,
  ``w``, ``h``, ``r``, ``pts``, ...) are rejected for that action, because
  letting a model pick pixels is the usual cause of overlaps.
* Safe bounds: every op is clamped/rerouted inside the 1000x620 board
  (with a margin), whatever the model asked for.
* Forgiving beats: an invalid action never crashes the beat and never
  sinks the valid ones.  It is skipped and reported in ``errors`` (with a
  machine-readable ``code``) so the caller can show the beat's spoken text
  and skip the drawing, per the architecture doc.

``layout_actions`` returns a :class:`LayoutResult`, which *is* the list of
painter ops (so it behaves like ``list[dict]``) and also carries
``.ops`` / ``.errors`` / ``.warnings`` / ``.components`` / ``.ok`` and
dict-style access (``result["ops"]``).  Use :func:`compile_board` if you
want a plain ``dict``.
"""

from __future__ import annotations

import copy
import math
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import diagrams

__all__ = [
    "BOARD_WIDTH",
    "BOARD_HEIGHT",
    "SAFE_LEFT",
    "SAFE_TOP",
    "SAFE_RIGHT",
    "SAFE_BOTTOM",
    "COMPONENT_KINDS",
    "COMPONENT_TYPES",
    "SUPPORTED_TYPES",
    "SUPPORTED_ACTIONS",
    "SLOTS",
    "SLOT_CENTERS",
    "CANONICAL_SLOTS",
    "VALID_COLORS",
    "LayoutError",
    "LayoutResult",
    "Component",
    "BoardLayout",
    "Layout",
    "LayoutEngine",
    "layout_actions",
    "layout_board",
    "validate_actions",
    "validate_board",
    "actions_to_ops",
    "board_actions_to_ops",
    "convert_actions",
    "render_actions",
    "compile_board",
    "compile_actions",
    "layout_beat",
    "validate_beat",
    "slot_rect",
    "slot_center",
    "normalize_slot",
    "normalize_kind",
]

# --------------------------------------------------------------------------
# Board geometry (matches the painter in Smashpaper_v14.html / server/main.py)
# --------------------------------------------------------------------------

BOARD_WIDTH = 1000
BOARD_HEIGHT = 620
MARGIN_X = 40
MARGIN_Y = 32
SAFE_LEFT = MARGIN_X
SAFE_TOP = MARGIN_Y
SAFE_RIGHT = BOARD_WIDTH - MARGIN_X
SAFE_BOTTOM = BOARD_HEIGHT - MARGIN_Y

VALID_COLORS = ("white", "yellow", "pink", "blue", "green", "orange")
PAINTER_OPS = ("text", "rect", "line", "arrow", "circle", "path")

COMPONENT_KINDS = (
    "text",
    "formula",
    "box",
    "decision",
    "terminator",
    "io",
    "arrow",
    "axes",
    "curve",
    "battery",
    "resistor",
    "wire",
    "table",
    "illustration",
    "sketch",
)
COMPONENT_TYPES = COMPONENT_KINDS
SUPPORTED_TYPES = COMPONENT_KINDS
SUPPORTED_ACTIONS = ("add", "connect", "label", "remove", "clear")

MAX_ACTIONS = 48
MAX_COMPONENTS = 24
MAX_OPS = 240
MAX_TEXT_LENGTH = 100
MAX_TABLE_ROWS = 6
MAX_TABLE_COLS = 5
MAX_CURVE_POINTS = 33
MAX_SKETCH_SHAPES = 80
MAX_SKETCH_POINTS = 40
MIN_FONT_SIZE = 16
MAX_FONT_SIZE = 54
# Painter convention (see fit_board_ops in server/main.py).
CHAR_WIDTH_FACTOR = 0.54

_RAW_COORD_KEYS = (
    "x", "y", "x2", "y2", "cx", "cy",
    "w", "h", "r",
    "width", "height",
    "pts", "points",
    "coords", "coordinate", "coordinates",
    "rect", "bbox", "bounds", "origin",
)

# --------------------------------------------------------------------------
# Slots
# --------------------------------------------------------------------------

# Canonical slot regions on the default 1000x620 board: (x, y, w, h).
_BASE_SLOT_RECTS: dict[str, tuple[float, float, float, float]] = {
    "title": (200, 32, 600, 68),
    "top-left": (40, 60, 280, 160),
    "top-center": (360, 60, 280, 160),
    "top-right": (680, 60, 280, 160),
    "middle-left": (40, 240, 280, 160),
    "center": (360, 240, 280, 160),
    "middle-right": (680, 240, 280, 160),
    "bottom-left": (40, 420, 280, 160),
    "bottom-center": (360, 420, 280, 160),
    "bottom-right": (680, 420, 280, 160),
    "footer": (300, 548, 400, 52),
}

_GRID_SLOTS = (
    "top-left", "top-center", "top-right",
    "middle-left", "center", "middle-right",
    "bottom-left", "bottom-center", "bottom-right",
)

CANONICAL_SLOTS = tuple(_BASE_SLOT_RECTS.keys())


def _slot_rects(width: float, height: float) -> dict[str, tuple[float, float, float, float]]:
    sx = width / BOARD_WIDTH
    sy = height / BOARD_HEIGHT
    return {
        name: (round(x * sx, 1), round(y * sy, 1), round(w * sx, 1), round(h * sy, 1))
        for name, (x, y, w, h) in _BASE_SLOT_RECTS.items()
    }


def _slot_centers(rects: dict[str, tuple[float, float, float, float]]) -> dict[str, tuple[float, float]]:
    return {
        name: (round(x + w / 2, 1), round(y + h / 2, 1))
        for name, (x, y, w, h) in rects.items()
    }


SLOTS: dict[str, tuple[float, float, float, float]] = _slot_rects(BOARD_WIDTH, BOARD_HEIGHT)
SLOT_CENTERS: dict[str, tuple[float, float]] = _slot_centers(SLOTS)

_SLOT_ALIASES: dict[str, str] = {name: name for name in _BASE_SLOT_RECTS}
_SLOT_ALIASES.update({
    "heading": "title", "header": "title", "top-title": "title",
    "page-title": "title", "title-bar": "title",
    "top": "top-center", "top-middle": "top-center",
    "upper-center": "top-center", "upper-middle": "top-center",
    "center-top": "top-center", "middle-top": "top-center", "north": "top-center",
    "left": "middle-left", "left-center": "middle-left", "center-left": "middle-left",
    "middleleft": "middle-left", "west": "middle-left", "mid-left": "middle-left",
    "left-middle": "middle-left",
    "right": "middle-right", "right-center": "middle-right", "center-right": "middle-right",
    "middleright": "middle-right", "east": "middle-right", "mid-right": "middle-right",
    "right-middle": "middle-right",
    "middle": "center", "mid": "center", "central": "center", "main": "center",
    "center-center": "center", "centre": "center", "stage": "center",
    "bottom": "bottom-center", "bottom-middle": "bottom-center",
    "center-bottom": "bottom-center", "middle-bottom": "bottom-center",
    "south": "bottom-center", "lower-center": "bottom-center", "lower-middle": "bottom-center",
    "upper-left": "top-left", "northwest": "top-left", "north-west": "top-left", "nw": "top-left",
    "upper-right": "top-right", "northeast": "top-right", "north-east": "top-right", "ne": "top-right",
    "lower-left": "bottom-left", "southwest": "bottom-left", "south-west": "bottom-left", "sw": "bottom-left",
    "lower-right": "bottom-right", "southeast": "bottom-right", "south-east": "bottom-right", "se": "bottom-right",
    "footer-bar": "footer", "bottom-title": "footer", "caption": "footer",
    "topleft": "top-left", "topright": "top-right",
    "bottomleft": "bottom-left", "bottomright": "bottom-right",
    "top-left-corner": "top-left", "top-right-corner": "top-right",
    "bottom-left-corner": "bottom-left", "bottom-right-corner": "bottom-right",
})


def normalize_slot(value: Any) -> str | None:
    """Return the canonical slot name for ``value``, or ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) or (isinstance(value, float) and float(value).is_integer()):
        number = int(value)
        return _GRID_SLOTS[number - 1] if 1 <= number <= 9 else None
    if not isinstance(value, str):
        return None
    s = value.strip().lower().replace("_", "-").replace("centre", "center")
    s = re.sub(r"\s+", "-", s).strip("-")
    if not s:
        return None
    for prefix in ("slot-", "position-", "pos-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s in _SLOT_ALIASES:
        return _SLOT_ALIASES[s]
    compact = s.replace("-", "")
    if compact in _SLOT_ALIASES:
        return _SLOT_ALIASES[compact]
    if s.isdigit():
        number = int(s)
        return _GRID_SLOTS[number - 1] if 1 <= number <= 9 else None
    match = re.fullmatch(r"([abc])([123])", s)
    if match:
        col = "abc".index(match.group(1))
        row = int(match.group(2)) - 1
        return _GRID_SLOTS[row * 3 + col]
    match = re.fullmatch(r"r(?:ow)?-?([123])-?(?:c(?:ol)?)-?([123])", s)
    if match:
        row = int(match.group(1)) - 1
        col = int(match.group(2)) - 1
        return _GRID_SLOTS[row * 3 + col]
    match = re.fullmatch(r"r(?:ow)?-?([123])", s)
    if match:
        return _GRID_SLOTS[(int(match.group(1)) - 1) * 3 + 1]
    return None


def slot_rect(slot: Any, width: float = BOARD_WIDTH, height: float = BOARD_HEIGHT) -> tuple[float, float, float, float] | None:
    """Canonical ``(x, y, w, h)`` region for a slot name, or ``None``."""
    canonical = normalize_slot(slot)
    if canonical is None:
        return None
    return _slot_rects(float(width), float(height))[canonical]


def slot_center(slot: Any, width: float = BOARD_WIDTH, height: float = BOARD_HEIGHT) -> tuple[float, float] | None:
    rect = slot_rect(slot, width, height)
    if rect is None:
        return None
    x, y, w, h = rect
    return (round(x + w / 2, 1), round(y + h / 2, 1))


# --------------------------------------------------------------------------
# Errors / results
# --------------------------------------------------------------------------


class LayoutError(ValueError):
    """Raised only in strict mode (``strict=True``) for the first bad action."""

    def __init__(self, code: str, message: str, index: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.index = index


def _round(value: float) -> float:
    return round(float(value), 1)


@dataclass
class Component:
    """A placed component: server-computed geometry for one ``add`` action."""

    id: str
    kind: str
    slot: str
    x: float
    y: float
    w: float
    h: float
    text: str = ""
    color: str = "white"
    font_size: int = 28
    props: dict[str, Any] = field(default_factory=dict)
    index: int = 0
    removed: bool = False

    @property
    def type(self) -> str:  # noqa: A003 - mirrors the action field name
        return self.kind

    @property
    def rect(self) -> dict[str, float]:
        return {"x": _round(self.x), "y": _round(self.y), "w": _round(self.w), "h": _round(self.h)}

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.kind,
            "kind": self.kind,
            "slot": self.slot,
            "rect": self.rect,
            "x": _round(self.x), "y": _round(self.y),
            "w": _round(self.w), "h": _round(self.h),
            "text": self.text,
            "color": self.color,
        }


class LayoutResult(list):
    """Painter ops as a list, with validation metadata attached.

    Behaves like the ``list[dict]`` of ops, and additionally supports
    ``result["ops"]`` / ``result.get("errors")`` / ``result.to_dict()``.
    """

    _KEYS = ("ops", "errors", "warnings", "components", "ok", "valid", "width", "height")

    def __init__(
        self,
        ops: Iterable[dict[str, Any]] = (),
        errors: Iterable[dict[str, Any]] = (),
        warnings: Iterable[dict[str, Any]] = (),
        components: dict[str, Any] | None = None,
        width: float = BOARD_WIDTH,
        height: float = BOARD_HEIGHT,
    ):
        super().__init__(copy.deepcopy(list(ops)))
        self._errors = copy.deepcopy(list(errors))
        self._warnings = copy.deepcopy(list(warnings))
        self._components = copy.deepcopy(dict(components or {}))
        self._width = float(width)
        self._height = float(height)

    # -- list-of-ops view -------------------------------------------------
    @property
    def ops(self) -> list[dict[str, Any]]:
        return copy.deepcopy(list(self))

    @property
    def errors(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._errors)

    @property
    def warnings(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._warnings)

    @property
    def components(self) -> dict[str, Any]:
        return copy.deepcopy(self._components)

    @property
    def ok(self) -> bool:
        return not self._errors

    @property
    def valid(self) -> bool:
        return not self._errors

    @property
    def width(self) -> float:
        return self._width

    @property
    def height(self) -> float:
        return self._height

    @property
    def board_width(self) -> float:
        return self._width

    @property
    def board_height(self) -> float:
        return self._height

    # -- dict view ---------------------------------------------------------
    def _mapping(self) -> dict[str, Any]:
        return {
            "ops": self.ops,
            "errors": self.errors,
            "warnings": self.warnings,
            "components": self.components,
            "ok": self.ok,
            "valid": self.valid,
            "width": self._width,
            "height": self._height,
        }

    def to_dict(self) -> dict[str, Any]:
        return self._mapping()

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._KEYS:
            return self._mapping()[key]
        return default

    def keys(self):  # type: ignore[override]
        return list(self._KEYS)

    def items(self):  # type: ignore[override]
        return self._mapping().items()

    def values(self):  # type: ignore[override]
        return self._mapping().values()

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, str):
            if key in ("board_width", "board_height"):
                return self._width if key == "board_width" else self._height
            if key in self._KEYS:
                return self._mapping()[key]
            raise KeyError(key)
        return super().__getitem__(key)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, str) and item in self._KEYS:
            return True
        return super().__contains__(item)

    def __repr__(self) -> str:
        return f"LayoutResult({list.__repr__(self)}, ok={self.ok}, errors={len(self._errors)})"


# --------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------

_KIND_ALIASES: dict[str, str] = {
    "label": "text",
    "equation": "formula",
    "formula-text": "formula",
    "rectangle": "box", "square": "box", "node": "box", "block": "box",
    "panel": "box", "card": "box",
    "diamond": "decision", "condition": "decision", "oval": "terminator",
    "start-end": "terminator", "parallelogram": "io",
    "axis": "axes", "graph": "axes", "coordinate-system": "axes",
    "plot": "curve", "sine": "curve", "sin": "curve", "wave": "curve",
    "waveform": "curve", "function": "curve",
    "battery-cell": "battery", "cell": "battery",
    "wire-line": "wire", "line": "wire", "connector": "wire",
}


def normalize_kind(value: Any) -> str | None:
    """Return the canonical component kind for ``value``, or ``None``."""
    if not isinstance(value, str):
        return None
    s = re.sub(r"\s+", "-", value.strip().lower().replace("_", "-")).strip("-")
    if s in COMPONENT_KINDS:
        return s
    if s in _KIND_ALIASES:
        return _KIND_ALIASES[s]
    if s.endswith("s") and s[:-1] in COMPONENT_KINDS:
        return s[:-1]
    if s.endswith("es") and s[:-2] in COMPONENT_KINDS:
        return s[:-2]
    return None


_VERB_ALIASES: dict[str, str] = {
    "place": "add", "create": "add", "draw": "add", "insert": "add", "new": "add", "show": "add",
    "link": "connect", "join": "connect", "wire": "connect", "connect-to": "connect",
    "annotate": "label", "caption": "label",
    "delete": "remove", "erase": "remove", "drop": "remove",
    "clear-board": "clear", "wipe": "clear", "reset": "clear",
}

_NAMED_SIZES = {"small": 22, "medium": 28, "normal": 28, "large": 36, "title": 40, "heading": 40, "x-large": 44}
_KIND_FONT = {"text": 28, "formula": 32, "box": 28, "arrow": 24, "axes": 24,
              "curve": 24, "battery": 24, "resistor": 24, "wire": 24, "table": 22,
              "decision": 24, "terminator": 24, "io": 24, "illustration": 20,
              "sketch": 22}
_KIND_SIZES: dict[str, tuple[float, float]] = {
    "decision": (280, 150), "terminator": (240, 90), "io": (260, 110),
    "text": (280, 56), "formula": (320, 72), "box": (260, 120), "arrow": (200, 64),
    "axes": (340, 260), "curve": (340, 220), "battery": (180, 110),
    "resistor": (200, 90), "wire": (240, 48), "table": (380, 200),
    "illustration": (260, 150), "sketch": (400, 300),
}
# Which text-ish field carries an add action's primary/companion text, in order.
_TEXT_FIELDS = {
    "text": ("text", "label", "value", "content", "title", "caption"),
    "formula": ("text", "label", "value", "content", "title", "caption"),
    "box": ("text", "label", "title", "caption", "value"),
    "table": ("title", "caption", "text", "label"),
    "axes": ("title", "caption", "text", "label"),
    "illustration": ("text", "label", "caption", "title"),
    "sketch": ("text", "label", "caption", "title"),
}
_DEFAULT_TEXT_FIELDS = ("text", "label", "value", "caption", "title")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _coerce_text(value: Any) -> str | None:
    """Coerce a model value to text, or ``None`` if it is not text-like."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return value.strip()
    if _is_finite_number(value):
        number = float(value)
        return str(int(number)) if number.is_integer() else str(number)
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            coerced = _coerce_text(item)
            if coerced is None:
                return None
            parts.append(coerced)
        return "\n".join(p for p in parts if p)
    return None


def _clean_lines(text: str, max_lines: int) -> list[str]:
    lines = [line.strip()[:MAX_TEXT_LENGTH] for line in str(text).splitlines()]
    lines = [line for line in lines if line != ""]
    return lines[:max_lines] if lines else ([""] if max_lines else [])


def _text_width(text: str, size: float) -> float:
    return len(text) * size * CHAR_WIDTH_FACTOR


def _fit_single_line(text: str, max_width: float, size: int) -> tuple[str, int, bool]:
    """Shrink then truncate one line so its estimate fits ``max_width``."""
    display = text
    truncated = False
    size = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(size)))
    while size > MIN_FONT_SIZE and _text_width(display, size) > max_width:
        size -= 2
    if _text_width(display, size) > max_width and max_width > 0:
        max_chars = int(max_width / (size * CHAR_WIDTH_FACTOR))
        if max_chars <= 0:
            display = ""
        elif len(display) > max_chars:
            display = display[:max_chars - 1] + "…" if max_chars >= 2 else display[:1]
            truncated = True
    return display, size, truncated


def _fit_lines(
    lines: list[str],
    max_width: float,
    size: int,
    *,
    wrap: bool = False,
    max_lines: int = 3,
) -> tuple[list[str], int, bool]:
    """Fit lines to a width, optionally wrapping; returns (lines, size, truncated)."""
    truncated = False
    if len(lines) > max_lines:
        truncated = True
        lines = lines[:max_lines]
    if not lines:
        return [""], size, truncated
    if wrap:
        current = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(size)))
        while True:
            chars = max(8, int(max_width / (current * CHAR_WIDTH_FACTOR)))
            wrapped: list[str] = []
            for line in lines:
                wrapped.extend(textwrap.wrap(line, width=chars, break_long_words=True,
                                              break_on_hyphens=False) or [""])
            if len(wrapped) <= max_lines or current <= MIN_FONT_SIZE:
                lines = wrapped
                size = current
                break
            current -= 2
        if len(lines) > max_lines:
            truncated = True
            lines = lines[:max_lines]
            last = lines[-1]
            lines[-1] = last[:max(0, len(last) - 1)] + "…"
        fitted: list[str] = []
        for line in lines:
            one, size, cut = _fit_single_line(line, max_width, size)
            truncated = truncated or cut
            fitted.append(one)
        return fitted, size, truncated
    fitted = []
    for line in lines:
        one, size, cut = _fit_single_line(line, max_width, size)
        truncated = truncated or cut
        fitted.append(one)
    return fitted, size, truncated


def _resolve_font_size(action: dict[str, Any], default: int) -> tuple[int, bool]:
    """Returns (size, invalid_present)."""
    for key in ("size", "font_size", "fontsize", "fontSize"):
        if key not in action:
            continue
        value = action[key]
        if isinstance(value, str) and value.strip().lower().replace("_", "-") in _NAMED_SIZES:
            return _NAMED_SIZES[value.strip().lower().replace("_", "-")], False
        number = _finite_float(value)
        if number is None:
            return default, True
        return max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(round(number)))), False
    return default, False


def _resolve_scale(action: dict[str, Any]) -> tuple[float, bool]:
    if "scale" in action:
        number = _finite_float(action["scale"])
        if number is None or number <= 0:
            return 1.0, True
        return max(0.5, min(2.0, float(number))), False
    size_hint = action.get("size_class") or action.get("component_size")
    if isinstance(size_hint, str):
        hint = size_hint.strip().lower().replace("_", "-")
        named = {"small": 0.8, "tiny": 0.7, "medium": 1.0, "normal": 1.0,
                 "large": 1.25, "x-large": 1.5, "big": 1.25}
        if hint in named:
            return named[hint], False
        return 1.0, True
    return 1.0, False


def _resolve_color(action: dict[str, Any]) -> tuple[str, bool]:
    for key in ("color", "colour", "c"):
        if key in action:
            value = action[key]
            if isinstance(value, str) and value.strip().lower() in VALID_COLORS:
                return value.strip().lower(), False
            return "white", True
    return "white", False


def _normalize_direction(value: Any, default: str = "right") -> tuple[str, bool]:
    if value is None:
        return default, False
    if not isinstance(value, str):
        return default, True
    s = value.strip().lower().replace("_", "-")
    mapping = {
        "right": "right", "east": "right", "horizontal": "right", "→": "right", "->": "right",
        "left": "left", "west": "left", "←": "left", "<-": "left",
        "down": "down", "south": "down", "vertical-down": "down",
        "up": "up", "north": "up", "vertical-up": "up",
        "vertical": "down", "horizontal-line": "right",
    }
    if s in mapping:
        return mapping[s], False
    return default, True


def _id_string(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    coerced = _coerce_text(value)
    if coerced is None:
        return None
    coerced = coerced.strip()
    return coerced[:64] if coerced else None


def _first_present(action: dict[str, Any], keys: Iterable[str]) -> tuple[str | None, Any]:
    for key in keys:
        if key in action:
            return key, action[key]
    return None, None


def _sketch_numbers(value: Any, count: int) -> list[float] | None:
    """Read ``count`` numbers on the 0-100 sketch grid, clamped to it."""
    if not isinstance(value, (list, tuple)) or len(value) < count:
        return None
    numbers = [_finite_float(item) for item in value[:count]]
    if any(number is None for number in numbers):
        return None
    return [max(0.0, min(100.0, number)) for number in numbers]


def _smooth(points: list) -> list:
    """Catmull-Rom spline through ``points``."""
    ext = [points[0]] + points + [points[-1]]
    out = [points[0]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for step in range(1, 7):
            t = step / 6
            out.append([0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t
                               + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t * t * t) for k in (0, 1)])
    return out


def _parse_sketch(raw: Any) -> tuple[list[tuple[str, Any, str | None]], int]:
    """Return the usable (kind, data, color) shapes and how many were dropped."""
    if not isinstance(raw, list):
        return [], 0
    shapes: list[tuple[str, Any, str | None]] = []
    dropped = max(0, len(raw) - MAX_SKETCH_SHAPES)
    for item in raw[:MAX_SKETCH_SHAPES]:
        shape = None
        if isinstance(item, dict):
            color = item.get("color") if item.get("color") in VALID_COLORS else None
            if isinstance(item.get("line"), list):
                points = [_sketch_numbers(p, 2) for p in item["line"][:MAX_SKETCH_POINTS]]
                if len(points) >= 2 and all(points):
                    shape = ("line", points, color)
            elif "circle" in item:
                values = _sketch_numbers(item["circle"], 3)
                if values and values[2] > 0:
                    shape = ("circle", values, color)
            elif "oval" in item:
                values = _sketch_numbers(item["oval"], 4)
                if values and values[2] > 0 and values[3] > 0:
                    shape = ("oval", values, color)
            elif "rect" in item:
                values = _sketch_numbers(item["rect"], 4)
                if values and values[2] > 0 and values[3] > 0:
                    x, y, w, h = values
                    shape = ("line", [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], color)
            elif "arc" in item:  # [cx, cy, rx, ry, start degrees, end degrees], clockwise from 3 o'clock
                values = _sketch_numbers(item["arc"], 6)
                if values and values[2] > 0 and values[3] > 0:
                    cx, cy, rx, ry, start, end = values
                    steps = 20
                    angles = [math.radians(start + (end - start) * i / steps) for i in range(steps + 1)]
                    shape = ("line", [[cx + rx * math.cos(a), cy + ry * math.sin(a)] for a in angles], color)
            elif isinstance(item.get("curve"), list):  # smooth line through the points
                points = [_sketch_numbers(p, 2) for p in item["curve"][:MAX_SKETCH_POINTS]]
                if len(points) >= 3 and all(points):
                    shape = ("line", _smooth(points), color)
            elif "label" in item:
                value = item["label"]
                if isinstance(value, list) and len(value) >= 3:
                    position = _sketch_numbers(value, 2)
                    text = str(value[2]).strip()[:40]
                    if position and text:
                        shape = ("label", (position, text), color)
        if shape is None:
            dropped += 1
        else:
            shapes.append(shape)
    return shapes, dropped


def _raw_coordinate_key(action: dict[str, Any]) -> str | None:
    for key in _RAW_COORD_KEYS:
        if key in action:
            return key
    # A structured position/slot is coordinates in disguise; a string is a slot.
    for key in ("position", "slot", "place", "location", "area", "region"):
        if key in action and isinstance(action[key], (dict, list, tuple)):
            return key
    return None


def _extract_actions(payload: Any) -> tuple[list[Any] | None, tuple[str, str] | None]:
    """Normalise the accepted envelopes to a list of actions."""
    if isinstance(payload, (list, tuple)):
        return list(payload), None
    if isinstance(payload, dict):
        for key in ("board", "actions"):
            if isinstance(payload.get(key), (list, tuple)):
                return list(payload[key]), None
            if isinstance(payload.get(key), dict):
                return [payload[key]], None
        if isinstance(payload.get("ops"), (list, tuple)):
            return list(payload["ops"]), None
        if any(k in payload for k in ("do", "op", "action", "verb", "type", "kind", "t", "from", "to", "target")):
            return [payload], None
        return [], ("missing_field", "No board actions were provided (expected a list, or a dict with a 'board'/'actions' list).")
    if payload is None:
        return [], None
    if isinstance(payload, (str, bytes, bytearray)):
        return None, ("invalid_payload", "Board actions must be a list of action objects, not text.")
    try:
        return list(payload), None  # any other iterable of actions
    except TypeError:
        return None, ("invalid_payload", "Board actions must be a list of action objects.")


def _parse_table_data(action: dict[str, Any]) -> tuple[list[list[str]] | None, bool, bool]:
    """Returns (rows, invalid, truncated).  Pure: no warnings emitted here."""
    truncated = False

    def cell(value: Any) -> str | None:
        if isinstance(value, (dict, list, tuple, set)):
            return None
        coerced = _coerce_text(value)
        return None if coerced is None else coerced[:40]

    def normalise_row(item: Any) -> list[str] | None:
        if isinstance(item, (list, tuple)):
            out: list[str] = []
            for value in item:
                text = cell(value)
                if text is None:
                    return None
                out.append(text)
            return out
        if isinstance(item, dict):
            out = []
            for value in item.values():
                text = cell(value)
                if text is None:
                    return None
                out.append(text)
            return out
        text = cell(item)
        return None if text is None else [text]

    rows_raw: Any = None
    found_rows = False
    for key in ("rows", "data", "table", "cells"):
        if key in action:
            candidate = action[key]
            if key == "rows" and isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                continue
            rows_raw = candidate
            found_rows = True
            break
    rows: list[list[str]] | None = None
    if found_rows:
        if isinstance(rows_raw, dict) and isinstance(rows_raw.get("rows"), (list, tuple)):
            rows_raw = rows_raw["rows"]
        if isinstance(rows_raw, (list, tuple)):
            if len(rows_raw) == 0:
                return None, True, False
            rows = []
            for item in rows_raw:
                row = normalise_row(item)
                if row is None:
                    return None, True, False
                rows.append(row)
        else:
            return None, True, False
    else:
        # Count-based empty grid: {"do":"add","type":"table","cols":3,"rows":2}
        # Numeric "rows" is skipped above so it is handled as a count here.
        def count(keys: Iterable[str], default: int) -> tuple[int, bool]:
            for key in keys:
                if key in action:
                    number = _finite_float(action[key])
                    if number is None or int(number) < 1:
                        return default, True
                    return int(number), False
            return default, False

        col_count, bad_cols = count(("cols", "col_count", "columns", "ncols"), 0)
        if isinstance(action.get("columns"), (list, tuple)):
            col_count, bad_cols = 0, False
        row_count, bad_rows = count(("rows", "row_count", "nrows", "rows_count"), 0)
        if bad_cols or bad_rows:
            return None, True, False
        if col_count == 0 and row_count == 0:
            return None, True, False
        col_count = col_count or 2
        row_count = row_count or 2
        if row_count > MAX_TABLE_ROWS or col_count > MAX_TABLE_COLS:
            truncated = True
        row_count = min(row_count, MAX_TABLE_ROWS)
        col_count = min(col_count, MAX_TABLE_COLS)
        rows = [[""] * col_count for _ in range(row_count)]

    headers: list[str] | None = None
    for key in ("headers", "header", "columns", "column_names"):
        value = action.get(key)
        if isinstance(value, (list, tuple)):
            headers = []
            for item in value:
                text = cell(item)
                if text is None:
                    return None, True, False
                headers.append(text)
            break
    if headers:
        rows = [headers] + (rows or [])

    if not rows:
        return None, True, False
    width = max(len(row) for row in rows)
    if width == 0:
        return None, True, False
    if len(rows) > MAX_TABLE_ROWS:
        truncated = True
        rows = rows[:MAX_TABLE_ROWS]
    if width > MAX_TABLE_COLS:
        truncated = True
        width = MAX_TABLE_COLS
    rows = [(row + [""] * width)[:width] for row in rows]
    return rows, False, truncated


def _parse_curve_values(action: dict[str, Any]) -> tuple[list[float] | None, bool, bool]:
    """Returns (values or None, present, invalid)."""
    for key in ("values", "data", "series", "y_values", "points_y"):
        if key not in action:
            continue
        raw = action[key]
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            return None, True, True
        values: list[float] = []
        for item in raw:
            number = _finite_float(item)
            if number is None:
                return None, True, True
            values.append(float(number))
        truncated = len(values) > 32
        return values[:32], True, False
    return None, False, False


def _curve_shape(action: dict[str, Any]) -> str:
    hint = ""
    for key in ("shape", "curve_type", "function", "expr", "expression"):
        if isinstance(action.get(key), str):
            hint = action[key].strip().lower()
            break
    if not hint and isinstance(action.get("kind"), str):
        hint = action["kind"].strip().lower()
    if "cos" in hint:
        return "cosine"
    if "sin" in hint or "wave" in hint:
        return "sine"
    if "quad" in hint or "parab" in hint:
        return "quadratic"
    if "exp" in hint:
        return "exponential"
    if "log" in hint:
        return "log"
    if "sqrt" in hint or "square-root" in hint:
        return "sqrt"
    if "tri" in hint:
        return "triangle"
    if "lin" in hint or "straight" in hint or "diag" in hint:
        return "line"
    return "sine"


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


class _Engine:
    def __init__(self, width: float, height: float, strict: bool = False):
        if not _is_finite_number(width) or not _is_finite_number(height) or width <= 0 or height <= 0:
            raise ValueError("Board width and height must be positive numbers.")
        self.width = float(width)
        self.height = float(height)
        self.strict = bool(strict)
        self._sketch_plan: dict[int, tuple[str, tuple[float, float, float, float]]] = {}
        self._footer_zone: tuple[float, float, float, float] | None = None
        self.sx = self.width / BOARD_WIDTH
        self.sy = self.height / BOARD_HEIGHT
        self.safe_left = MARGIN_X * self.sx
        self.safe_right = self.width - MARGIN_X * self.sx
        self.safe_top = MARGIN_Y * self.sy
        self.safe_bottom = self.height - MARGIN_Y * self.sy
        if self.safe_right <= self.safe_left or self.safe_bottom <= self.safe_top:
            raise ValueError("Board is too small for a safe drawing margin.")
        self.slot_rects = _slot_rects(self.width, self.height)
        self.slot_centers = _slot_centers(self.slot_rects)
        self.components: dict[str, Component] = {}
        # (owner, op) pairs in drawing order.  Owner is a component id, or
        # ("connect", from_id, to_id) so `remove` can drop dependent ops.
        self._tagged: list[tuple[Any, dict[str, Any]]] = []
        self.errors: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self._auto_id = 0
        self._auto_slot_index = 0
        self._reserved_rects: list[tuple[float, float, float, float]] = []
        self._auto_total = 0
        self._crowded = False
        self._solo = False

    # -- bookkeeping --------------------------------------------------------
    def _fail(self, index: int | None, code: str, message: str, field_name: str | None = None) -> None:
        entry: dict[str, Any] = {"index": index, "action_index": index, "code": code, "message": message}
        if field_name is not None:
            entry["field"] = field_name
        self.errors.append(entry)
        if self.strict:
            raise LayoutError(code, message, index)

    def _warn(self, index: int | None, code: str, message: str, field_name: str | None = None) -> None:
        entry: dict[str, Any] = {"index": index, "action_index": index, "code": code, "message": message}
        if field_name is not None:
            entry["field"] = field_name
        self.warnings.append(entry)

    def _active_components(self) -> list[Component]:
        return [c for c in self.components.values() if not c.removed]

    def _owner_alive(self, owner: Any) -> bool:
        if isinstance(owner, tuple) and owner and owner[0] == "connect":
            for ref in owner[1:]:
                comp = self.components.get(ref)
                if comp is not None and comp.removed:
                    return False
            return True
        comp = self.components.get(owner)
        return comp is None or not comp.removed

    def snapshot(self) -> LayoutResult:
        tagged = [(owner, copy.deepcopy(op)) for owner, op in self._tagged if self._owner_alive(owner)]
        ops = [op for _, op in tagged]
        # Component rectangles can be apart while their labels (usually drawn
        # just above each rectangle) still collide. Nudge only text ops onto
        # the nearest clear row, keeping their horizontal alignment intact.
        placed_text: list[tuple[float, float, float, float]] = []
        step = max(22.0 * self.sy, 20.0)
        for owner, op in tagged:
            if op.get("t") != "text" or not isinstance(op.get("text"), str):
                continue
            size = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(op.get("size", 24))))
            width = min(self.width, _text_width(op["text"], size))
            cx = float(op.get("x", self.width / 2))
            left, right = cx - width / 2 - 5, cx + width / 2 + 5
            baseline = float(op.get("y", self.height / 2))
            component = self.components.get(owner) if isinstance(owner, str) else None
            if (component and component.kind in {"box", "decision", "terminator", "io", "table"}) or (isinstance(owner, tuple) and owner[0] == "connect"):
                placed_text.append((left, baseline - size - 4, right, baseline + 5))
                continue

            def bounds_at(y: float) -> tuple[float, float, float, float]:
                return left, y - size - 4, right, y + 5

            offsets = [0.0]
            for ring in range(1, 15):
                offsets.extend((-step * ring, step * ring))
            chosen = baseline
            for offset in offsets:
                candidate = max(size + 4, min(self.height - 5, baseline + offset))
                rect = bounds_at(candidate)
                if not any(not (rect[2] <= other[0] or other[2] <= rect[0] or
                                rect[3] <= other[1] or other[3] <= rect[1])
                           for other in placed_text):
                    chosen = candidate
                    break
            op["y"] = _round(chosen)
            placed_text.append(bounds_at(chosen))
        components = {c.id: c.to_dict() for c in self._active_components()}
        return LayoutResult(ops, self.errors, self.warnings, components, self.width, self.height)

    def _op_count(self) -> int:
        return sum(1 for owner, _ in self._tagged if self._owner_alive(owner))

    # -- geometry -----------------------------------------------------------
    def _clamp_number(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))

    def _clamp_rect_center(self, cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
        w = min(w, self.safe_right - self.safe_left)
        h = min(h, self.safe_bottom - self.safe_top)
        x = self._clamp_number(cx - w / 2, self.safe_left, self.safe_right - w)
        y = self._clamp_number(cy - h / 2, self.safe_top, self.safe_bottom - h)
        return (x, y, w, h)

    @staticmethod
    def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 10.0) -> bool:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        return not (ax + aw + pad <= bx or bx + bw + pad <= ax or ay + ah + pad <= by or by + bh + pad <= ay)

    def _find_rect(
        self,
        preferred: tuple[float, float],
        w: float,
        h: float,
        existing: list[tuple[float, float, float, float]],
    ) -> tuple[tuple[float, float, float, float], bool]:
        """First non-overlapping rect near ``preferred``; (rect, overlapped)."""
        offsets: list[tuple[int, int]] = [(0, 0)]
        candidates: list[tuple[int, int]] = []
        for radius in (1, 2, 3):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    if max(abs(dx), abs(dy)) == radius:
                        candidates.append((dx, dy))
        candidates.sort(key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0]))
        offsets.extend(candidates)
        step_x, step_y = w + 24 * self.sx, h + 24 * self.sy
        for dx, dy in offsets:
            rect = self._clamp_rect_center(preferred[0] + dx * step_x, preferred[1] + dy * step_y, w, h)
            if not any(self._overlaps(rect, other) for other in existing):
                return rect, False
        return self._clamp_rect_center(preferred[0], preferred[1], w, h), True

    def _auto_centers(self, count: int) -> list[tuple[float, float]]:
        if count <= 0:
            return []
        if count == 1:
            row_sizes = [1]
        elif count == 2:
            row_sizes = [2]
        elif count == 3:
            row_sizes = [3]
        elif count == 4:
            row_sizes = [2, 2]
        elif count == 5:
            row_sizes = [3, 2]
        elif count == 6:
            row_sizes = [3, 3]
        elif count == 7:
            row_sizes = [2, 3, 2]
        elif count == 8:
            row_sizes = [3, 3, 2]
        else:
            row_sizes = [3, 3, 3]
        y_by_rows = {
            1: [310.0],
            2: [185.0, 435.0],
            3: [140.0, 320.0, 500.0],
        }
        x_by_cols = {1: [500.0], 2: [255.0, 745.0], 3: [180.0, 500.0, 820.0]}
        centers: list[tuple[float, float]] = []
        ys = y_by_rows[len(row_sizes)]
        for row, cols in enumerate(row_sizes):
            for x in x_by_cols[cols]:
                centers.append((x * self.sx, ys[row] * self.sy))
        return centers

    # -- painter op builders --------------------------------------------------
    def _text_op(self, cx: float, baseline: float, text: str, size: int, color: str) -> dict[str, Any]:
        size = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(size)))
        est = _text_width(text, size)
        if est <= self.safe_right - self.safe_left:
            cx = self._clamp_number(cx, self.safe_left + est / 2, self.safe_right - est / 2)
        else:
            cx = (self.safe_left + self.safe_right) / 2
        baseline = self._clamp_number(baseline, size, self.height - 4)
        return {"t": "text", "x": _round(cx), "y": _round(baseline), "text": text,
                "size": int(size), "center": True, "c": color}

    def _line_op(self, p1: tuple[float, float], p2: tuple[float, float], color: str, arrow: bool = False) -> dict[str, Any]:
        return {"t": "arrow" if arrow else "line",
                "x": _round(self._clamp_number(p1[0], 0, self.width)),
                "y": _round(self._clamp_number(p1[1], 0, self.height)),
                "x2": _round(self._clamp_number(p2[0], 0, self.width)),
                "y2": _round(self._clamp_number(p2[1], 0, self.height)),
                "c": color}

    def _rect_op(self, rect: tuple[float, float, float, float], color: str) -> dict[str, Any]:
        x, y, w, h = rect
        return {"t": "rect", "x": _round(x), "y": _round(y), "w": _round(w), "h": _round(h), "c": color}

    def _path_op(self, points: list[tuple[float, float]], color: str) -> dict[str, Any]:
        pts = [[_round(self._clamp_number(p[0], 0, self.width)),
                _round(self._clamp_number(p[1], 0, self.height))] for p in points]
        return {"t": "path", "pts": pts, "c": color}

    def _label_ops(
        self,
        rect: tuple[float, float, float, float],
        text: str,
        size: int,
        color: str,
        position: str,
    ) -> tuple[list[dict[str, Any]], bool, int]:
        """Label ops around/inside ``rect``; returns (ops, truncated, used_size)."""
        x, y, w, h = rect
        cx, cy = x + w / 2, y + h / 2
        if position == "inside":
            max_width = max(40 * self.sx, w - 16 * self.sx)
        elif position in ("left", "right"):
            max_width = 260 * self.sx
        else:
            max_width = min(self.safe_right - self.safe_left, max(w * 1.5, 300 * self.sx))
        # Text inside a shape wraps onto more lines before it shrinks or is cut.
        lines, used_size, truncated = _fit_lines(_clean_lines(text, 3), max_width, size,
                                                 wrap=position == "inside", max_lines=3)
        line_h = used_size * 1.3
        block_h = line_h * len(lines)
        ops: list[dict[str, Any]] = []
        for i, line in enumerate(lines):
            if not line:
                continue
            if position == "above":
                lcx, baseline = cx, y - 10 * self.sy - (len(lines) - 1 - i) * line_h
            elif position == "below":
                lcx, baseline = cx, y + h + 10 * self.sy + used_size * 0.85 + i * line_h
            elif position == "left":
                lcx = x - 12 * self.sx - _text_width(line, used_size) / 2
                baseline = cy - block_h / 2 + used_size * 0.95 + i * line_h
            elif position == "right":
                lcx = x + w + 12 * self.sx + _text_width(line, used_size) / 2
                baseline = cy - block_h / 2 + used_size * 0.95 + i * line_h
            else:  # inside / center
                lcx, baseline = cx, cy - block_h / 2 + used_size * 0.95 + i * line_h
            ops.append(self._text_op(lcx, baseline, line, used_size, color))
        return ops, truncated, used_size

    # -- component sizing -------------------------------------------------------
    def _table_columns(self, rows: list[list[str]], font: int) -> list[float]:
        """Preferred column widths: wide enough for the text, within limits."""
        return [max(110.0, min(260.0, max(_text_width(row[c], font) for row in rows) + 24)) * self.sx
                for c in range(len(rows[0]))]

    def _table_dimensions(self, rows: list[list[str]], scale: float) -> tuple[float, float, float, float]:
        solo = 1.35 if self._solo else 1.0  # a lone table can be read from the back row
        columns = self._table_columns(rows, _KIND_FONT["table"])
        max_w = (self.safe_right - self.safe_left) * 0.92
        max_h = (self.safe_bottom - self.safe_top) * 0.72
        total_w = min(sum(columns) * scale * solo, max_w)
        total_h = min(len(rows) * 52 * self.sy * scale * solo, max_h)
        return total_w, total_h, total_w / len(rows[0]), total_h / len(rows)

    def _default_size(self, kind: str, text: str, font: int, scale: float,
                      table_rows: list[list[str]] | None, slot: str | None = None) -> tuple[float, float]:
        # The title and footer have their own strips, so they are never narrowed.
        crowded = self._crowded and slot not in ("title", "footer")
        base_w, base_h = _KIND_SIZES[kind]
        w, h = base_w * self.sx * scale, base_h * self.sy * scale
        if kind in ("text", "formula"):
            target = min((self.safe_right - self.safe_left) * 0.88,
                         (560 if kind == "text" else 620) * self.sx)
            lines = _clean_lines(text, 4) or [""]
            fitted, used, _ = _fit_lines(lines, target, font, wrap=True, max_lines=4)
            longest = max((_text_width(line, used) for line in fitted), default=0)
            if crowded:  # stay inside one grid column
                target = min(target, 280 * self.sx)
                fitted, used, _ = _fit_lines(lines, target - 28 * self.sx, font, wrap=True, max_lines=4)
                longest = max((_text_width(line, used) for line in fitted), default=0)
            w = self._clamp_number(max(w, longest + 28 * self.sx), 140 * self.sx, target)
            h = max(h, len(fitted) * used * 1.35 + 20 * self.sy)
        elif kind == "box" and text:
            longest = max((_text_width(line, font) for line in _clean_lines(text, 3)), default=0)
            cap = (280 if crowded else 560) * self.sx
            w = self._clamp_number(max(w, longest + 36 * self.sx), min(w, cap), cap)
            fitted, used, _ = _fit_lines(_clean_lines(text, 3), w - 16 * self.sx, font, wrap=True, max_lines=3)
            h = max(h, len(fitted) * used * 1.35 + 24 * self.sy)
        elif kind == "table" and table_rows:
            w, h, _, _ = self._table_dimensions(table_rows, scale)
        return (min(w, self.safe_right - self.safe_left),
                min(h, self.safe_bottom - self.safe_top))

    # -- component rendering ------------------------------------------------------
    def _render_component(self, comp: Component) -> tuple[list[dict[str, Any]], bool]:
        """Returns (ops, truncated_any_text)."""
        kind = comp.kind
        rect = (comp.x, comp.y, comp.w, comp.h)
        color = comp.color
        truncated = False

        def add_label(text: str, size: int, position: str = "above") -> list[dict[str, Any]]:
            nonlocal truncated
            if not text.strip():
                return []
            ops, cut, _used = self._label_ops(rect, text, size, color, position)
            truncated = truncated or cut
            return ops

        if kind in ("text", "formula"):
            max_width = min(comp.w, (self.safe_right - self.safe_left) * 0.94)
            lines, used, cut = _fit_lines(_clean_lines(comp.text, 4), max_width,
                                          comp.font_size, wrap=True, max_lines=4)
            truncated = truncated or cut
            cx, cy = comp.center
            line_h = used * 1.3
            block_h = line_h * len(lines)
            ops = [self._text_op(cx, cy - block_h / 2 + used * 0.95 + i * line_h, line, used, color)
                   for i, line in enumerate(lines) if line]
            return ops, truncated

        if kind == "box":
            ops = [self._rect_op(rect, color)]
            if comp.text.strip():
                ops.extend(add_label(comp.text, comp.font_size, "inside"))
                for op in ops[1:]:
                    if op.get("t") == "text":
                        op["max_width"] = max(20, comp.w - 20 * self.sx)
            return ops, truncated

        if kind in ("decision", "terminator", "io"):
            x, y, w, h = rect
            cx, cy = comp.center
            if kind == "decision":
                pts = [(cx,y),(x+w,cy),(cx,y+h),(x,cy),(cx,y)]
                inset = .24
            elif kind == "io":
                pts = [(x+w*.15,y),(x+w,y),(x+w*.85,y+h),(x,y+h),(x+w*.15,y)]
                inset = .17
            else:
                radius = min(h/2, w/4)
                pts = [(x+w-radius+radius*math.cos(a), cy+radius*math.sin(a))
                       for a in [(-math.pi/2)+i*math.pi/12 for i in range(13)]]
                pts += [(x+radius+radius*math.cos(a), cy+radius*math.sin(a))
                        for a in [(math.pi/2)+i*math.pi/12 for i in range(13)]]
                pts.append(pts[0])
                inset = .14
            ops = [self._path_op(pts, color)]
            if comp.text:
                inner = (x+w*inset, y+h*.22, w*(1-2*inset), h*.56)
                labels, truncated, _ = self._label_ops(inner, comp.text, comp.font_size, color, "inside")
                for label in labels:
                    label["max_width"] = inner[2]-8
                ops.extend(labels)
            return ops, truncated

        if kind == "arrow":
            direction = comp.props.get("direction", "right")
            cx, cy = comp.center
            ops = []
            if direction == "left":
                ops.append(self._line_op((comp.x + comp.w - 6, cy), (comp.x + 6, cy), color, arrow=True))
            elif direction == "up":
                ops.append(self._line_op((cx, comp.y + comp.h - 6), (cx, comp.y + 6), color, arrow=True))
            elif direction == "down":
                ops.append(self._line_op((cx, comp.y + 6), (cx, comp.y + comp.h - 6), color, arrow=True))
            else:
                ops.append(self._line_op((comp.x + 6, cy), (comp.x + comp.w - 6, cy), color, arrow=True))
            ops.extend(add_label(comp.text, comp.font_size, "above"))
            return ops, truncated

        if kind == "axes":
            x, y, w, h = rect
            pad_l, pad_r, pad_t, pad_b = 38 * self.sx, 30 * self.sx, 30 * self.sy, 38 * self.sy
            ox, oy = x + pad_l, y + h - pad_b
            x_end, y_end = x + w - pad_r, y + pad_t
            ops = [self._line_op((ox, oy), (x_end, oy), color, arrow=True),
                   self._line_op((ox, oy), (ox, y_end), color, arrow=True)]
            for tick in range(1, 5):  # ticks along both axes
                tx = ox + (x_end - ox) * tick / 5
                ops.append(self._line_op((tx, oy - 5 * self.sy), (tx, oy + 5 * self.sy), color))
                ty = oy - (oy - y_end) * tick / 5
                ops.append(self._line_op((ox - 5 * self.sx, ty), (ox + 5 * self.sx, ty), color))
            # When the paired curve supplies numeric samples, label the y
            # ticks with the same range used to plot those samples. Without
            # these labels, min/max normalization makes every data series fill
            # the graph while hiding the values that give its height meaning.
            curve = next((candidate for candidate in self._active_components()
                          if candidate.kind == "curve" and candidate.slot == comp.slot
                          and candidate.props.get("values")), None)
            if curve is not None:
                values = curve.props["values"]
                low, high = min(values), max(values)
                if math.isclose(low, high):
                    low, high = low - 1, high + 1
                tick_font = max(12, min(16, comp.font_size - 8))
                for tick in range(6):
                    value = high - (high - low) * tick / 5
                    ty = y_end + (oy - y_end) * tick / 5
                    ops.append(self._text_op(ox - 24 * self.sx, ty + 5 * self.sy,
                                             f"{value:.3g}", tick_font, color))
            font = comp.font_size
            x_label = comp.props.get("xlabel", "x")
            y_label = comp.props.get("ylabel", "y")
            if x_label:
                display, used, cut = _fit_single_line(str(x_label), w, font)
                truncated = truncated or cut
                ops.append(self._text_op(x_end - 6, oy + used + 6 * self.sy, display, used, color))
            if y_label:
                display, used, cut = _fit_single_line(str(y_label), h, font)
                truncated = truncated or cut
                ops.append(self._text_op(ox, y_end + used - 2, display, used, color))
            title = comp.props.get("title", "")
            if title:
                ops.extend(add_label(title, font, "above"))
            return ops, truncated

        if kind == "curve":
            x, y, w, h = rect
            # Use the same plotting bounds as axes, regardless of action order.
            left, right = x + 38 * self.sx, x + w - 30 * self.sx
            top, bottom = y + 30 * self.sy, y + h - 38 * self.sy
            points = self._curve_points(comp, left, right, top, bottom)
            ops: list[dict[str, Any]] = []
            if comp.props.get("show_axes"):
                ops.append(self._line_op((left, bottom), (right, bottom), color, arrow=True))
                ops.append(self._line_op((left, bottom), (left, top), color, arrow=True))
            ops.append(self._path_op(points, color))
            ops.extend(add_label(comp.text, comp.font_size, "above"))
            return ops, truncated

        if kind == "battery":
            ops = self._render_battery(comp)
            ops.extend(add_label(comp.text, comp.font_size, "above"))
            return ops, truncated

        if kind == "resistor":
            ops = [self._path_op(self._resistor_points(comp), color)]
            ops.extend(add_label(comp.text, comp.font_size, "above"))
            return ops, truncated

        if kind == "wire":
            direction = comp.props.get("direction", "right")
            cx, cy = comp.center
            if direction in ("up", "down"):
                points = [(cx, comp.y + 6), (cx, comp.y + comp.h - 6)]
            elif direction == "left":
                points = [(comp.x + comp.w - 6, cy), (comp.x + 6, cy)]
            else:
                points = [(comp.x + 6, cy), (comp.x + comp.w - 6, cy)]
            ops = [self._line_op(points[0], points[1], color)]
            ops.extend(add_label(comp.text, comp.font_size, "above"))
            return ops, truncated

        if kind == "table":
            return self._render_table(comp, add_label)

        if kind == "illustration":
            ops = self._render_illustration(comp)
            ops.extend(add_label(comp.text, comp.font_size, "below"))
            return ops, truncated

        if kind == "sketch":
            # The caption stays inside the component so neighbours cannot cover it.
            room = 34 * self.sy if comp.text.strip() else 0
            ops = self._render_sketch(comp, comp.h - room)
            if room:
                ops.append(self._text_op(comp.center[0], comp.y + comp.h - 8 * self.sy,
                                         comp.text[:48], comp.font_size, color))
            return ops, truncated

        return [], truncated

    def _render_sketch(self, comp: Component, height: float) -> list[dict[str, Any]]:
        """Scale model-drawn shapes to fill the component, keeping proportions."""
        shapes = comp.props["shapes"]
        xs: list[float] = []
        ys: list[float] = []
        for shape, data, _color in shapes:
            if shape == "line":
                xs += [p[0] for p in data]
                ys += [p[1] for p in data]
            elif shape == "label":
                xs.append(data[0][0])
                ys.append(data[0][1])
            else:
                px, py, rx = data[:3]
                ry = data[3] if shape == "oval" else rx
                xs += [max(0, px - rx), min(100, px + rx)]
                ys += [max(0, py - ry), min(100, py + ry)]
        # Models often draw in one corner of the grid, so fit what was drawn.
        span_x = max(max(xs) - min(xs), 20)
        span_y = max(max(ys) - min(ys), 20)
        unit = min(comp.w / span_x, height / span_y)
        mid_x, mid_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

        def pt(px: float, py: float) -> tuple[float, float]:
            return (comp.x + comp.w / 2 + (px - mid_x) * unit,
                    comp.y + height / 2 + (py - mid_y) * unit)

        ops: list[dict[str, Any]] = []
        strokes: list[list[tuple[float, float]]] = []
        labels = []
        for shape, data, own_color in shapes:
            color = own_color or comp.color
            if shape == "label":
                labels.append((data, color))
                continue
            if shape == "line":
                points = [pt(*p) for p in data]
                ops.append(self._path_op(points, color))
            else:
                if shape == "circle":
                    px, py, radius = data
                    rx = ry = min(radius, px, py, 100 - px, 100 - py)
                else:
                    px, py, rx, ry = data
                points = [pt(max(0, min(100, px + rx * math.cos(math.tau * i / 32))),
                             max(0, min(100, py + ry * math.sin(math.tau * i / 32))))
                          for i in range(33)]
                if shape == "circle":
                    cx, cy = pt(px, py)
                    ops.append({"t": "circle", "x": _round(cx), "y": _round(cy),
                                "r": _round(rx * unit), "c": color})
                else:
                    ops.append(self._path_op(points, color))
            strokes.append(points)

        # Sample the strokes, then move each label to the clearest nearby spot.
        dots = [(a[0] + (b[0] - a[0]) * i / 24, a[1] + (b[1] - a[1]) * i / 24)
                for points in strokes for a, b in zip(points, points[1:]) for i in range(25)]
        taken: list[tuple[float, float, float, float]] = []
        size = MIN_FONT_SIZE + 2
        caption = comp.text[:48].strip()
        if caption:
            # Reserve the caption first so that no label is placed on it.
            half = _text_width(caption, comp.font_size) / 2 + 4
            taken.append((comp.center[0] - half, comp.y + comp.h - 8 * self.sy - comp.font_size,
                          2 * half, comp.font_size + 8))
        for ((px, py), text), color in labels:
            x, y = pt(px, py)
            half = _text_width(text, size) / 2 + 4

            def cost(offset: tuple[float, float]) -> tuple[int, float]:
                box = (x + offset[0] - half, y + offset[1] - size, 2 * half, size + 6)
                hits = sum(box[0] <= dx <= box[0] + box[2] and box[1] <= dy <= box[1] + box[3]
                           for dx, dy in dots)
                hits += 1000 * sum(self._overlaps(box, other, 2) for other in taken)
                return hits, abs(offset[0]) + abs(offset[1])

            step = min(half, 60)  # a label must stay close to the part it names
            dx, dy = min(((sx * step, sy) for sx in (0, -1, 1, -2, 2)
                          for sy in (0, -22, 22, -44, 44)), key=cost)
            op = self._text_op(x + dx, y + dy, text, size, color)
            taken.append((op["x"] - half, op["y"] - size, 2 * half, size + 6))
            ops.append(op)
        return ops

    def _render_illustration(self, comp: Component) -> list[dict[str, Any]]:
        """Draw a recognizable subject with server-owned vector geometry."""
        x, y, w, h = comp.x, comp.y, comp.w, comp.h
        color = comp.color

        def pt(px: float, py: float) -> tuple[float, float]:
            return (x + px * w, y + py * h)

        def path(points: list[tuple[float, float]]) -> dict[str, Any]:
            return self._path_op([pt(px, py) for px, py in points], color)

        def circle(px: float, py: float, radius: float) -> dict[str, Any]:
            cx, cy = pt(px, py)
            return {"t": "circle", "x": _round(cx), "y": _round(cy),
                    "r": _round(min(w, h) * radius), "c": color}

        subject = comp.props.get("subject")
        if subject == "brain":
            return [
                path([(.50,.17),(.39,.10),(.29,.14),(.24,.23),(.17,.25),(.14,.36),(.18,.45),(.15,.55),(.22,.65),(.30,.68),(.38,.74),(.50,.71),(.62,.74),(.70,.66),(.79,.63),(.84,.53),(.81,.43),(.84,.34),(.77,.25),(.70,.23),(.65,.14),(.55,.12),(.50,.17)]),
                path([(.50,.17),(.49,.30),(.51,.42),(.49,.55),(.50,.71)]),
                path([(.28,.24),(.35,.21),(.41,.27),(.37,.34),(.28,.35),(.23,.42)]),
                path([(.20,.48),(.29,.44),(.37,.49),(.34,.58),(.26,.62)]),
                path([(.58,.20),(.66,.18),(.72,.27),(.67,.35),(.58,.33),(.54,.40)]),
                path([(.56,.47),(.65,.42),(.75,.46),(.77,.54),(.68,.61),(.59,.57)]),
                path([(.50,.70),(.50,.82),(.46,.88),(.54,.88),(.50,.82)]),
            ]
        if subject == "car":
            return [
                path([(.10,.60),(.15,.54),(.26,.50),(.36,.31),(.47,.25),(.67,.25),(.78,.39),(.87,.47),(.93,.54),(.95,.64),(.92,.70),(.12,.70),(.10,.60)]),
                path([(.32,.48),(.40,.33),(.49,.29),(.57,.29),(.57,.48),(.32,.48)]),
                path([(.61,.29),(.66,.29),(.75,.40),(.78,.48),(.61,.48),(.61,.29)]),
                path([(.12,.57),(.22,.57)]), path([(.84,.53),(.91,.55)]),
                circle(.29,.69,.105), circle(.76,.69,.105),
                circle(.29,.69,.038), circle(.76,.69,.038),
                path([(.39,.58),(.52,.58)]), path([(.61,.58),(.68,.58)]),
            ]
        if subject == "tree":
            return [
                path([(.46,.86),(.46,.55),(.39,.46),(.43,.40),(.40,.32),(.46,.26),(.48,.18),(.55,.20),(.60,.26),(.67,.27),(.71,.35),(.69,.43),(.75,.50),(.69,.57),(.68,.86),(.58,.86),(.57,.56),(.51,.56),(.52,.86)]),
                path([(.49,.55),(.38,.43),(.31,.41)]), path([(.59,.53),(.70,.41),(.78,.39)]),
                path([(.49,.69),(.38,.59),(.31,.58)]), path([(.58,.69),(.68,.59),(.75,.57)]),
                path([(.43,.86),(.70,.86)]),
            ]
        if subject == "sun":
            ops = [circle(.5,.49,.235)]
            for i in range(12):
                angle = (math.tau * i) / 12
                inner = (.5 + math.cos(angle)*.29, .49 + math.sin(angle)*.29)
                outer = (.5 + math.cos(angle)*.41, .49 + math.sin(angle)*.41)
                ops.append(path([inner, outer]))
            ops.extend([path([(.42,.46),(.45,.44)]), path([(.55,.44),(.58,.46)]),
                        path([(.42,.55),(.47,.59),(.53,.59),(.58,.55)])])
            return ops
        return [
            circle(.50,.19,.095),
            path([(.44,.29),(.39,.34),(.38,.53),(.43,.57),(.44,.43),(.45,.59),(.55,.59),(.56,.43),(.57,.57),(.62,.53),(.61,.34),(.56,.29)]),
            path([(.41,.34),(.32,.45),(.25,.58),(.20,.57)]),
            path([(.59,.34),(.68,.45),(.75,.58),(.80,.57)]),
            path([(.46,.58),(.44,.76),(.40,.90),(.35,.92)]),
            path([(.54,.58),(.56,.76),(.60,.90),(.65,.92)]),
            path([(.32,.45),(.29,.42)]), path([(.68,.45),(.71,.42)]),
        ]

    def _render_battery(self, comp: Component) -> list[dict[str, Any]]:
        x, y, w, h = comp.x, comp.y, comp.w, comp.h
        cx, cy = comp.center
        color = comp.color
        direction = comp.props.get("direction", "right")
        if direction in ("up", "down"):
            long_half = min(42 * self.sx, w / 2 - 6)
            short_half = min(18 * self.sx, w / 2 - 6)
            top_y, bot_y = cy - 8 * self.sy, cy + 8 * self.sy
            return [
                self._line_op((cx, y + 4), (cx, top_y), color),
                self._line_op((cx - long_half, top_y), (cx + long_half, top_y), color),
                self._line_op((cx - short_half, bot_y), (cx + short_half, bot_y), color),
                self._line_op((cx, bot_y), (cx, y + h - 4), color),
            ]
        long_half = min(42 * self.sy, h / 2 - 6)
        short_half = min(18 * self.sy, h / 2 - 6)
        left_x, right_x = cx - 8 * self.sx, cx + 8 * self.sx
        return [
            self._line_op((x + 4, cy), (left_x, cy), color),
            self._line_op((left_x, cy - long_half), (left_x, cy + long_half), color),
            self._line_op((right_x, cy - short_half), (right_x, cy + short_half), color),
            self._line_op((right_x, cy), (x + w - 4, cy), color),
        ]

    def _resistor_points(self, comp: Component) -> list[tuple[float, float]]:
        x, y, w, h = comp.x, comp.y, comp.w, comp.h
        cx, cy = comp.center
        direction = comp.props.get("direction", "right")
        peaks = 6
        if direction in ("up", "down"):
            amp = max(8 * self.sx, min(22 * self.sx, w / 2 - 8))
            lead = 24 * self.sy
            start, end = y + lead, y + h - lead
            points = [(cx, y + 4), (cx, start)]
            for i in range(1, peaks):
                py = start + (end - start) * i / peaks
                px = cx + (amp if i % 2 else -amp)
                points.append((px, py))
            points.append((cx, end))
            points.append((cx, y + h - 4))
            return points
        amp = max(8 * self.sy, min(22 * self.sy, h / 2 - 8))
        lead = 24 * self.sx
        start, end = x + lead, x + w - lead
        points = [(x + 4, cy), (start, cy)]
        for i in range(1, peaks):
            px = start + (end - start) * i / peaks
            py = cy + (-amp if i % 2 else amp)
            points.append((px, py))
        points.append((end, cy))
        points.append((x + w - 4, cy))
        return points

    def _curve_points(self, comp: Component, left: float, right: float,
                      top: float, bottom: float) -> list[tuple[float, float]]:
        values = comp.props.get("values")
        steps = MAX_CURVE_POINTS
        if values and len(values) >= 2:
            low, high = min(values), max(values)
            if math.isclose(low, high):
                low, high = low - 1, high + 1
            points = []
            for i, value in enumerate(values):
                t = i / (len(values) - 1)
                px = left + (right - left) * t
                py = bottom - (value - low) / (high - low) * (bottom - top)
                points.append((px, py))
            return points
        shape = comp.props.get("shape", "sine")
        cycles = comp.props.get("cycles", 1.25)
        mid = (top + bottom) / 2
        amp = (bottom - top) / 2
        slope = comp.props.get("slope", 1)
        points = []
        for i in range(steps):
            t = i / (steps - 1)
            px = left + (right - left) * t
            if shape == "cosine":
                offset = math.cos(2 * math.pi * cycles * t)
            elif shape == "quadratic":
                offset = 8 * (t - 0.5) ** 2 - 1
            elif shape == "exponential":
                offset = 2 * ((math.exp(2.2 * t) - 1) / (math.exp(2.2) - 1)) - 1
            elif shape == "log":
                offset = 2 * (math.log1p(6 * t) / math.log1p(6)) - 1
            elif shape == "sqrt":
                offset = 2 * math.sqrt(t) - 1
            elif shape == "triangle":
                phase = (t * cycles) % 1.0
                offset = 4 * abs(phase - 0.5) - 1
            elif shape == "line":
                offset = (2 * t - 1) * slope
                offset = max(-1.0, min(1.0, offset)) if slope != 0 else 0.0
            else:  # sine
                offset = math.sin(2 * math.pi * cycles * t)
            if shape != "line" and slope < 0:
                offset = -offset
            points.append((px, mid - offset * amp))
        return points

    def _render_table(self, comp: Component, add_label) -> tuple[list[dict[str, Any]], bool]:
        rows: list[list[str]] = comp.props.get("rows") or []
        if not rows:
            return [], False
        truncated = False
        columns = self._table_columns(rows, comp.font_size)
        columns = [width * comp.w / sum(columns) for width in columns]
        lefts = [comp.x + sum(columns[:c]) for c in range(len(columns))]
        cell_h = comp.h / len(rows)
        ops = [self._rect_op((comp.x, comp.y, comp.w, comp.h), comp.color)]
        for r in range(1, len(rows)):
            ly = comp.y + r * cell_h
            ops.append(self._line_op((comp.x, ly), (comp.x + comp.w, ly), comp.color))
        for lx in lefts[1:]:
            ops.append(self._line_op((lx, comp.y), (lx, comp.y + comp.h), comp.color))
        for r, row in enumerate(rows):
            # The first row is the header, as in a spreadsheet.
            color = "yellow" if r == 0 and comp.color == "white" else comp.color
            for c, value in enumerate(row):
                if not value.strip():
                    continue
                lines, used, cut = _fit_lines([value], max(24 * self.sx, columns[c] - 12 * self.sx),
                                              comp.font_size, wrap=True, max_lines=2)
                truncated = truncated or cut
                ccx = lefts[c] + columns[c] / 2
                ccy = comp.y + r * cell_h + cell_h / 2
                for i, line in enumerate(lines):
                    if line:
                        baseline = ccy + used * 0.35 + (i - (len(lines) - 1) / 2) * used * 1.15
                        ops.append(self._text_op(ccx, baseline, line, used, color))
        title = comp.props.get("title", "")
        if title:
            ops.extend(add_label(title, comp.font_size, "above"))
        return ops, truncated

    # -- reference resolution ---------------------------------------------------
    def _get_component(self, ref: Any) -> Component | None:
        key = _id_string(ref)
        if key is None:
            return None
        comp = self.components.get(key)
        return comp if comp is not None and not comp.removed else None

    def _resolve_ref(self, ref: Any) -> Component | None:
        """Component by id, else a component occupying a named slot, else a
        pseudo-component centred on that slot (allows slot-to-slot wires)."""
        comp = self._get_component(ref)
        if comp is not None:
            return comp
        canonical = normalize_slot(ref) if isinstance(ref, (str, int, float)) else None
        if canonical is None:
            return None
        for candidate in self._active_components():
            if candidate.slot == canonical:
                return candidate
        cx, cy = self.slot_centers[canonical]
        w, h = 120 * self.sx, 80 * self.sy
        rect = self._clamp_rect_center(cx, cy, w, h)
        return Component(id=f"slot:{canonical}", kind="box", slot=canonical,
                         x=rect[0], y=rect[1], w=rect[2], h=rect[3])

    @staticmethod
    def _border_point(rect: tuple[float, float, float, float], toward: tuple[float, float]) -> tuple[float, float]:
        x, y, w, h = rect
        cx, cy = x + w / 2, y + h / 2
        dx, dy = toward[0] - cx, toward[1] - cy
        if math.isclose(dx, 0.0) and math.isclose(dy, 0.0):
            return (cx, cy)
        scale_x = (w / 2) / abs(dx) if dx != 0 else math.inf
        scale_y = (h / 2) / abs(dy) if dy != 0 else math.inf
        scale = min(scale_x, scale_y)
        return (cx + dx * scale, cy + dy * scale)

    # -- pre-scan ---------------------------------------------------------------
    def _prescan(self, actions: list[Any]) -> None:
        # Four or more items (not counting title/footer) must share grid columns.
        self._crowded = sum(
            1 for a in actions[:MAX_ACTIONS]
            if isinstance(a, dict) and self._infer_verb(a) == "add"
            and normalize_slot(a.get("slot")) not in ("title", "footer")) >= 4
        self._solo = sum(
            1 for a in actions[:MAX_ACTIONS]
            if isinstance(a, dict) and self._infer_verb(a) == "add"
            and normalize_slot(a.get("slot")) not in ("title", "footer")) == 1
        reserved: list[tuple[float, float, float, float]] = []
        seen_ids: set[str] = set()
        auto = 0
        for action in actions[:MAX_ACTIONS]:
            if not isinstance(action, dict) or _raw_coordinate_key(action) is not None:
                continue
            verb = self._infer_verb(action)
            if verb != "add":
                continue
            kind_raw = _first_present(action, ("type", "kind", "component", "component_type"))[1]
            if kind_raw is None and _coerce_text(_first_present(action, _DEFAULT_TEXT_FIELDS)[1]):
                kind_raw = "text"
            kind = normalize_kind(kind_raw) or normalize_kind(verb)
            if kind is None:
                verb_kind = self._verb_as_kind(action)
                kind = verb_kind
            if kind is None:
                continue
            slot_key, slot_raw = _first_present(action, ("slot", "position", "place", "location", "area", "region", "cell"))
            if slot_raw is None:
                auto += 1
                continue
            canonical = normalize_slot(slot_raw)
            if canonical is None:
                continue
            id_key, id_raw = _first_present(action, ("id", "component_id"))
            comp_id = _id_string(id_raw) if id_key is not None else None
            if comp_id is not None:
                if comp_id in seen_ids:
                    continue
                seen_ids.add(comp_id)
            table_rows = None
            if kind == "table":
                table_rows, invalid, _cut = _parse_table_data(action)
                if invalid:
                    continue
            text = _coerce_text(_first_present(action, _TEXT_FIELDS.get(kind, _DEFAULT_TEXT_FIELDS))[1]) or ""
            font, _bad = _resolve_font_size(action, _KIND_FONT[kind])
            scale, _bad_scale = _resolve_scale(action)
            w, h = self._default_size(kind, text, font, scale, table_rows, canonical)
            cx, cy = self.slot_centers[canonical]
            reserved.append(self._clamp_rect_center(cx, cy, w, h))
        self._reserved_rects = reserved
        self._auto_total = auto

    # -- verb inference -----------------------------------------------------------
    def _verb_as_kind(self, action: dict[str, Any]) -> str | None:
        verb = self._raw_verb(action)
        return normalize_kind(verb) if verb is not None else None

    def _raw_verb(self, action: dict[str, Any]) -> str | None:
        for key in ("do", "op", "action", "verb"):
            value = action.get(key)
            if isinstance(value, str) and value.strip():
                return re.sub(r"\s+", "-", value.strip().lower().replace("_", "-")).strip("-")
        return None

    def _infer_verb(self, action: dict[str, Any]) -> str:
        raw = self._raw_verb(action)
        if raw is not None:
            normalised = _VERB_ALIASES.get(raw, raw)
            if normalised == "arrow" and _first_present(action, ("from", "from_id", "source", "to", "to_id", "target"))[0] is not None:
                return "connect"
            return normalised
        if action.get("t") in PAINTER_OPS:
            return "unknown"  # painter op supplied as an action: raw coordinates
        if _first_present(action, ("type", "kind", "component", "component_type"))[0] is not None:
            return "add"
        if _first_present(action, ("from", "from_id", "source", "to", "to_id"))[0] is not None:
            return "connect"
        if _first_present(action, ("target", "component_id"))[0] is not None:
            return "label"
        if _first_present(action, _DEFAULT_TEXT_FIELDS)[0] is not None:
            return "add"
        return "unknown"

    # -- processing ---------------------------------------------------------------
    def process(self, payload: Any) -> LayoutResult:
        actions, error = _extract_actions(payload)
        if error is not None:
            code, message = error
            self._fail(None, code, message)
            return self.snapshot()
        if actions is None:
            self._fail(None, "invalid_payload", "Board actions must be a list of action objects.")
            return self.snapshot()
        if len(actions) > MAX_ACTIONS:
            self._fail(MAX_ACTIONS, "too_many_actions",
                       f"At most {MAX_ACTIONS} board actions are allowed; extra actions were ignored.")
            actions = actions[:MAX_ACTIONS]
        if self._layout_flowchart(actions):
            return self.snapshot()
        self._prescan(actions)
        self._sketch_plan = self._plan_sketches(actions)
        for index, action in enumerate(actions):
            try:
                self._process_action(index, action)
            except LayoutError:
                raise
            except Exception as exc:  # never let one bad action sink the beat
                self._fail(index, "invalid_action", f"Action could not be laid out ({exc.__class__.__name__}).")
        return self.snapshot()

    def _plan_sketches(self, actions: list[Any]) -> dict[int, tuple[str, tuple[float, float, float, float]]]:
        """Give every sketch a grid cell and size it from what else is on the board.

        Returns ``{action index: (slot, rect)}``.  An empty plan keeps the
        ordinary one-at-a-time placement.
        """
        if self.components:
            return {}
        sketches: list[tuple[int, str | None]] = []
        others: set[str] = set()
        title = footer = False
        for index, action in enumerate(actions):
            if not isinstance(action, dict):
                continue
            verb = self._infer_verb(action)
            if verb in ("remove", "clear"):
                return {}
            if verb != "add":
                continue
            kind = normalize_kind(action.get("type") or action.get("kind"))
            slot = normalize_slot(_first_present(
                action, ("slot", "position", "place", "location", "area", "region", "cell"))[1])
            if kind == "sketch":
                if _parse_sketch(action.get("shapes"))[0] and slot not in ("title", "footer"):
                    sketches.append((index, slot))
            elif slot == "title":
                title = True
            elif slot == "footer":
                footer = True
            elif kind in ("arrow", "wire") and _first_present(action, ("from", "from_id", "source"))[0]:
                continue
            elif slot is None:
                return {}  # its position is not known yet
            else:
                others.add(slot)
        if not sketches or len(sketches) + len(others) > len(_GRID_SLOTS):
            return {}

        cells = {name: divmod(number, 3) for number, name in enumerate(_GRID_SLOTS)}
        chosen: dict[int, str] = {}
        taken = set(others)
        for index, slot in sketches:  # honour free requested slots first
            if slot in cells and slot not in taken:
                chosen[index] = slot
                taken.add(slot)
        for index, slot in sketches:
            if index in chosen:
                continue
            row, col = cells.get(slot or "center", (1, 1))
            free = [name for name in _GRID_SLOTS if name not in taken]
            chosen[index] = min(free, key=lambda n: (abs(cells[n][0] - row) * 2 + abs(cells[n][1] - col)))
            taken.add(chosen[index])

        top = 112 if title else 40
        bottom = 490 if footer else 592
        if footer:  # a long footer wraps upward, so keep that strip clear
            self._footer_zone = (200 * self.sx, 500 * self.sy, 600 * self.sx, 120 * self.sy)
        plan = {}
        if not others:
            # Only diagrams: the used rows and columns share the whole board.
            rows = sorted({cells[n][0] for n in chosen.values()})
            gap_x, gap_y = 48, 24
            height = (bottom - top - gap_y * (len(rows) - 1)) / len(rows)
            for index, slot in chosen.items():
                row = cells[slot][0]
                cols = sorted(cells[n][1] for n in chosen.values() if cells[n][0] == row)
                width = min(640, (920 - gap_x * (len(cols) - 1)) / len(cols))
                left = 500 - (width * len(cols) + gap_x * (len(cols) - 1)) / 2
                x = left + cols.index(cells[slot][1]) * (width + gap_x)
                y = top + rows.index(row) * (height + gap_y)
                plan[index] = (slot, (x * self.sx, y * self.sy, width * self.sx, height * self.sy))
            return plan

        # Mixed board: neighbours stay put; a sketch grows into empty rows of its column.
        for index, slot in chosen.items():
            row, col = cells[slot]
            first = last = row
            while first > 0 and _GRID_SLOTS[(first - 1) * 3 + col] not in taken:
                first -= 1
                taken.add(_GRID_SLOTS[first * 3 + col])
            while last < 2 and _GRID_SLOTS[(last + 1) * 3 + col] not in taken:
                last += 1
                taken.add(_GRID_SLOTS[last * 3 + col])
            x, y0, width, _ = _BASE_SLOT_RECTS[_GRID_SLOTS[first * 3 + col]]
            _, y1, _, h1 = _BASE_SLOT_RECTS[_GRID_SLOTS[last * 3 + col]]
            y0, y1 = max(y0, top), min(y1 + h1, bottom)
            plan[index] = (slot, (x * self.sx, y0 * self.sy, width * self.sx, (y1 - y0) * self.sy))
        return plan

    def _layout_flowchart(self, actions: list[Any]) -> bool:
        """Arrange simple acyclic flowcharts in rows with space for branches."""
        nodes, edges = {}, []
        title = None
        annotations = []
        for action in actions:
            if not isinstance(action, dict) or _raw_coordinate_key(action) is not None:
                return False
            verb = self._infer_verb(action)
            if verb == "add":
                kind = normalize_kind(action.get("type") or action.get("kind"))
                if kind == "text" and normalize_slot(action.get("slot")) == "title" and title is None:
                    title = str(_first_present(action, _DEFAULT_TEXT_FIELDS)[1] or "")[:100]
                    continue
                key = _id_string(action.get("id"))
                if kind not in {"box", "decision", "terminator", "io"} or not key or key in nodes:
                    return False
                nodes[key] = (kind, action)
            elif verb == "connect":
                a = _id_string(_first_present(action, ("from", "from_id", "source", "start", "a"))[1])
                b = _id_string(_first_present(action, ("to", "to_id", "target", "end", "b"))[1])
                edges.append((a, b, action))
            elif verb == "label":
                annotations.append(action)
            else:
                return False
        for action in annotations:
            target = _id_string(_first_present(action, ("target", "component", "component_id", "id"))[1])
            label = str(_first_present(action, ("text", "label", "value"))[1] or "")
            if target not in nodes:
                return False
            kind, node = nodes[target]
            if not _first_present(node, _DEFAULT_TEXT_FIELDS)[1]:
                nodes[target] = (kind, dict(node, text=label))
        if not any(kind == "decision" for kind, _ in nodes.values()) or not edges or len(nodes) > 12:
            return False
        if any(a not in nodes or b not in nodes or a == b for a,b,_ in edges):
            return False
        incoming = {key: 0 for key in nodes}
        outgoing = {key: [] for key in nodes}
        unique = []
        seen = set()
        for a,b,action in edges:
            if (a,b) in seen:
                continue
            seen.add((a,b)); unique.append((a,b,action))
            incoming[b] += 1; outgoing[a].append(b)
        ready = [key for key in nodes if incoming[key] == 0]
        ranks = {key: 0 for key in nodes}
        visited = 0
        while ready:
            key = ready.pop(0); visited += 1
            for child in outgoing[key]:
                ranks[child] = max(ranks[child], ranks[key]+1)
                incoming[child] -= 1
                if incoming[child] == 0:
                    ready.append(child)
        if visited != len(nodes):
            return False
        rows = [[key for key in nodes if ranks[key] == rank] for rank in range(max(ranks.values())+1)]
        if len(rows) > 5 or max(map(len, rows)) > 4:
            return False
        # Place siblings in their parent's order to reduce crossing branches.
        for rank in range(1, len(rows)):
            previous = {key: i for i, key in enumerate(rows[rank-1])}
            def parent_order(key):
                parents = [previous[a] for a,b,_ in unique if b == key and a in previous]
                return sum(parents)/len(parents) if parents else len(previous)/2
            rows[rank].sort(key=parent_order)
        top = self.safe_top + (55*self.sy if title else 0)
        row_h = (self.safe_bottom-top)/len(rows)
        node_h = min(90*self.sy, row_h*.55)
        for rank, row in enumerate(rows):
            lane = (self.safe_right-self.safe_left)/len(row)
            node_w = min(250*self.sx, lane*.74)
            for col, key in enumerate(row):
                kind, action = nodes[key]
                cx = self.safe_left + lane*(col+.5)
                cy = top + row_h*(rank+.5)
                color, bad_color = _resolve_color(action)
                label = str(_first_present(action, _DEFAULT_TEXT_FIELDS)[1] or "")[:100]
                font, bad_font = _resolve_font_size(action, 24)
                action_index = next((i for i, candidate in enumerate(actions) if candidate is action), 0)
                if bad_color:
                    self._warn(action_index, "invalid_color", "Unknown color; white was used instead.")
                if bad_font:
                    self._warn(action_index, "invalid_font_size", "Font size was out of range; a safe size was used.")
                self.components[key] = Component(id=key, kind=kind, slot="center", x=cx-node_w/2,
                    y=cy-node_h/2, w=node_w, h=node_h, text=label, color=color, font_size=font)
        for a,b,action in unique:
            color, _ = _resolve_color(action)
            label = str(_first_present(action, ("label", "text", "caption"))[1] or "")[:30]
            made = self._connection_ops(self.components[a], self.components[b], color, action.get("arrow", True) is not False, 22, label)
            if made:
                self._tagged.extend((("connect",a,b), op) for op in made[0])
        for key, comp in self.components.items():
            ops, _ = self._render_component(comp)
            self._tagged.extend((key, op) for op in ops)
        if title:
            text, size, _ = _fit_single_line(title, self.safe_right-self.safe_left, 32)
            self._tagged.append(("flow-title", self._text_op(self.width/2, self.safe_top+size, text, size, "yellow")))
        return True

    def _process_action(self, index: int, action: Any) -> None:
        if not isinstance(action, dict):
            self._fail(index, "not_an_object", "Each board action must be an object.")
            return
        raw_key = _raw_coordinate_key(action)
        if raw_key is not None:
            self._fail(index, "raw_coordinates",
                       f"Raw coordinate field '{raw_key}' is not allowed; use a slot instead.",
                       field_name=raw_key)
            return
        verb = self._infer_verb(action)
        verb_kind = normalize_kind(verb)
        if verb_kind is not None and verb not in SUPPORTED_ACTIONS:
            # {"do":"battery", ...} is shorthand for adding that component.
            self._do_add(index, action, forced_kind=verb_kind)
            return
        if verb == "add":
            self._do_add(index, action)
        elif verb == "connect":
            self._do_connect(index, action, default_arrow=False)
        elif verb == "label":
            self._do_label(index, action)
        elif verb == "remove":
            self._do_remove(index, action)
        elif verb == "clear":
            self.components.clear()
            self._tagged.clear()
            self._auto_id = 0
            self._auto_slot_index = 0
        else:
            raw = self._raw_verb(action)
            if raw is not None:
                self._fail(index, "unknown_action",
                           f"Unknown board action '{raw}'. Supported actions: {', '.join(SUPPORTED_ACTIONS)}.")
            else:
                self._fail(index, "missing_field",
                           "Board action is missing a 'do' field (add, connect, or label).", field_name="do")

    # -- add ---------------------------------------------------------------------
    def _do_add(self, index: int, action: dict[str, Any], forced_kind: str | None = None) -> None:
        if len(self._active_components()) >= MAX_COMPONENTS:
            self._fail(index, "too_many_components",
                       f"At most {MAX_COMPONENTS} components can be placed on one board.")
            return
        kind_key, kind_raw = _first_present(action, ("type", "kind", "component", "component_type"))
        if forced_kind is not None:
            kind: str | None = forced_kind
        elif kind_raw is not None:
            kind = normalize_kind(kind_raw)
            if kind is None:
                self._fail(index, "unknown_type",
                           f"Unknown component type {kind_raw!r}. Supported types: {', '.join(COMPONENT_KINDS)}.",
                           field_name=kind_key or "type")
                return
        else:
            # Forgiving inference from payload shape.
            if any(k in action for k in ("rows", "headers", "cols")):
                kind = "table"
            elif any(k in action for k in ("values", "shape", "expr")):
                kind = "curve"
            elif _coerce_text(_first_present(action, _DEFAULT_TEXT_FIELDS)[1]):
                kind = "text"
            else:
                self._fail(index, "missing_type",
                           "An 'add' action needs a component 'type'.", field_name="type")
                return

        # id (auto-generated deterministically when omitted)
        id_key, id_raw = _first_present(action, ("id", "component_id", "name"))
        comp_id = _id_string(id_raw) if id_key is not None else None
        if id_key is not None and comp_id is None and id_raw is not None and not (isinstance(id_raw, str) and not id_raw.strip()):
            self._warn(index, "invalid_id", "Component id was not usable; a generated id was used.", field_name=id_key)
        if comp_id is not None and comp_id in self.components and not self.components[comp_id].removed:
            self._fail(index, "duplicate_id", f"A component with id '{comp_id}' already exists.", field_name="id")
            return
        generated_id = comp_id is None
        if generated_id:
            while True:
                self._auto_id += 1
                candidate = f"c{self._auto_id}"
                if candidate not in self.components:
                    comp_id = candidate
                    break

        # slot
        slot_key, slot_raw = _first_present(action, ("slot", "position", "place", "location", "area", "region", "cell"))
        canonical_slot: str | None = None
        if slot_key is not None:
            canonical_slot = normalize_slot(slot_raw)
            if canonical_slot is None:
                self._fail(index, "unknown_slot",
                           f"Unknown slot {slot_raw!r}. Use a slot such as 'left', 'center', or 'top-right'.",
                           field_name=slot_key)
                return

        # colour / font / scale (warnings, not fatal)
        color, bad_color = _resolve_color(action)
        if bad_color:
            self._warn(index, "invalid_color", "Unknown colour; 'white' was used.", field_name="color")
        scale, bad_scale = _resolve_scale(action)
        if bad_scale:
            self._warn(index, "invalid_size", "Invalid size/scale; the default size was used.", field_name="size")
        font, bad_font = _resolve_font_size(action, _KIND_FONT[kind])
        if bad_font:
            self._warn(index, "invalid_size", "Invalid font size; the default size was used.", field_name="size")

        if kind == "table" and self._solo and font == _KIND_FONT["table"]:
            font = 28

        # primary / companion text
        text_key, text_raw = _first_present(action, _TEXT_FIELDS.get(kind, _DEFAULT_TEXT_FIELDS))
        text = _coerce_text(text_raw) if text_key is not None else ""
        if text is None:
            self._fail(index, "invalid_text", "Component text must be plain text.", field_name=text_key or "text")
            return
        text = text or ""
        if kind in ("text", "formula") and not text.strip():
            self._fail(index, "empty_text", f"A '{kind}' component needs non-empty text.", field_name=text_key or "text")
            return

        # kind-specific payloads
        props: dict[str, Any] = {}
        table_rows: list[list[str]] | None = None
        if kind == "illustration":
            raw_subject = _coerce_text(action.get("subject")) if "subject" in action else None
            subject_aliases = {
                "brain": "brain", "human brain": "brain", "car": "car", "automobile": "car",
                "tree": "tree", "sun": "sun", "star": "sun", "person": "person",
                "human": "person", "human figure": "person",
            }
            subject = subject_aliases.get((raw_subject or "").strip().lower())
            if subject is None:
                self._fail(index, "invalid_illustration",
                           "An illustration needs subject: brain, car, tree, sun, or person.",
                           field_name="subject")
                return
            props["subject"] = subject
        if kind == "sketch":
            shapes, dropped = _parse_sketch(action.get("shapes"))
            if not shapes:
                self._fail(index, "invalid_sketch",
                           "A sketch needs 'shapes': lines, circles, ovals or labels on a 0-100 grid.",
                           field_name="shapes")
                return
            if dropped:
                self._warn(index, "sketch_shapes_dropped", f"{dropped} sketch shapes could not be used.")
            props["shapes"] = shapes
        if kind == "table":
            table_rows, invalid, cut = _parse_table_data(action)
            if invalid or table_rows is None:
                self._fail(index, "invalid_table",
                           "A table needs 'rows' (a list of rows of cell text) or row/column counts.")
                return
            if cut:
                self._warn(index, "table_truncated",
                           f"Table was limited to {MAX_TABLE_ROWS} rows and {MAX_TABLE_COLS} columns.")
            props["rows"] = table_rows
            props["title"] = text
        if kind == "axes":
            for prop_key, fields, default in (
                ("xlabel", ("xlabel", "x_label", "x-axis-label", "x_axis_label"), "x"),
                ("ylabel", ("ylabel", "y_label", "y-axis-label", "y_axis_label"), "y"),
            ):
                _k, raw_value = _first_present(action, fields)
                coerced = _coerce_text(raw_value) if _k is not None else None
                props[prop_key] = (coerced if coerced is not None else default) or ""
            props["title"] = text
        if kind == "curve":
            values, present, invalid_values = _parse_curve_values(action)
            if invalid_values:
                self._fail(index, "invalid_values",
                           "Curve 'values' must be a list of at least two numbers.")
                return
            if present and values is not None:
                props["values"] = values
            props["shape"] = _curve_shape(action)
            cycles = _finite_float(action.get("cycles", action.get("frequency")))
            props["cycles"] = max(0.25, min(4.0, cycles)) if cycles is not None else 1.25
            neg = action.get("negative") is True or (isinstance(action.get("slope"), (int, float)) and action.get("slope") < 0)
            props["slope"] = -1 if neg else 1
            if action.get("axes") is True or action.get("show_axes") is True:
                props["show_axes"] = True
        if kind in ("arrow", "wire", "battery", "resistor"):
            direction, bad_dir = _normalize_direction(
                _first_present(action, ("direction", "dir", "orientation"))[1],
                default="right" if kind != "battery" else "right")
            if bad_dir:
                self._warn(index, "invalid_direction", "Unknown direction; 'right' was used.", field_name="direction")
            if direction == "vertical":
                direction = "down"
            props["direction"] = direction

        w, h = self._default_size(kind, text, font, scale, table_rows, canonical_slot)

        # placement
        existing = [(c.x, c.y, c.w, c.h) for c in self._active_components()]
        if self._footer_zone and canonical_slot != "footer":
            existing.append(self._footer_zone)
        planned = self._sketch_plan.get(index) if kind == "sketch" else None
        is_auto = planned is None and canonical_slot is None
        if planned:
            canonical_slot, rect = planned
        elif is_auto:
            canonical_slot = "center"  # replaced by the placed centre's nearest slot below
            centers = self._auto_centers(self._auto_total or 1)
            start = self._auto_slot_index
            ordered = centers[start:] + centers[:start] if centers else []
            # 3x3 grid as fallback candidates, in reading order.
            ordered += [self.slot_centers[name] for name in _GRID_SLOTS]
            rect: tuple[float, float, float, float] | None = None
            overlapped = True
            for centre in ordered:
                candidate, hit = self._find_rect(centre, w, h, existing + self._reserved_rects)
                # An auto rect must not sit on a reserved explicit rect either;
                # _find_rect already tested against it.  Accept first clean one
                # that is not merely the clamped reserved spot.
                if not hit and not any(self._overlaps(candidate, r) for r in self._reserved_rects):
                    rect, overlapped = candidate, False
                    break
                if rect is None:
                    rect, overlapped = candidate, hit
            assert rect is not None
            if overlapped:
                self._warn(index, "slot_overlap", "No free slot was available; the component was placed as closely as possible.")
            # Name the slot by the nearest canonical centre (for reporting).
            placed_cx, placed_cy = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
            canonical_slot = min(self.slot_centers,
                                 key=lambda n: (self.slot_centers[n][0] - placed_cx) ** 2 + (self.slot_centers[n][1] - placed_cy) ** 2)
            self._auto_slot_index += 1
        else:
            # Curves drawn on axes share the axes' plot area on purpose.
            axes_twin = None
            if kind in ("curve", "axes"):
                for other in self._active_components():
                    if other.kind == ("axes" if kind == "curve" else "curve") and other.slot == canonical_slot:
                        axes_twin = other
                        break
            if axes_twin is not None:
                rect = (axes_twin.x, axes_twin.y, axes_twin.w, axes_twin.h)
                w, h = rect[2], rect[3]
            else:
                preferred = self.slot_centers[canonical_slot]
                rect, overlapped = self._find_rect(preferred, w, h, existing)
                # Sketches and axes scale cleanly, so shrink them before letting them overlap.
                for factor in (0.85, 0.72, 0.6, 0.5):
                    if not (overlapped and kind in ("sketch", "axes")):
                        break
                    rect, overlapped = self._find_rect(preferred, w * factor, h * factor, existing)
                if overlapped:
                    self._warn(index, "slot_overlap",
                               f"Slot '{canonical_slot}' is crowded; the component was placed as closely as possible.")

        comp = Component(id=comp_id or "", kind=kind, slot=canonical_slot or "center",
                         x=rect[0], y=rect[1], w=rect[2], h=rect[3],
                         text=text, color=color, font_size=font, props=props, index=index)
        ops, truncated = self._render_component(comp)
        if kind in ("wire", "arrow"):
            # {"do":"add","type":"wire","from":"a","to":"b"} draws the wire
            # between those components instead of a standalone segment.
            _fk, from_raw = _first_present(action, ("from", "from_id", "source", "start", "a"))
            _tk, to_raw = _first_present(action, ("to", "to_id", "target", "end", "b"))
            if _fk is not None and _tk is not None:
                src = self._resolve_ref(from_raw)
                dst = self._resolve_ref(to_raw)
                if src is not None and dst is not None and src.id != dst.id:
                    made = self._connection_ops(src, dst, color, kind == "arrow" or action.get("arrow") is True,
                                                font, text)
                    if made is not None:
                        ops, cut = made
                        truncated = truncated or cut
                elif src is None or dst is None:
                    self._warn(index, "unknown_component",
                               "Wire/arrow endpoints were not found; a standalone segment was drawn instead.")
        if truncated:
            self._warn(index, "text_truncated", "Text was shortened to fit the board.")
        if self._op_count() + len(ops) > MAX_OPS:
            self._fail(index, "too_many_ops", f"At most {MAX_OPS} drawing operations are allowed per board.")
            return
        self.components[comp.id] = comp
        for op in ops:
            self._tagged.append((comp.id, op))

    # -- connect -------------------------------------------------------------------
    def _connection_ops(self, source: Component, dest: Component, color: str, arrow: bool,
                        font: int, label_text: str) -> tuple[list[dict[str, Any]], bool] | None:
        """Border-to-border line/arrow between two components (None if coincident)."""
        sc = (source.x + source.w / 2, source.y + source.h / 2)
        dc = (dest.x + dest.w / 2, dest.y + dest.h / 2)
        if math.hypot(dc[0] - sc[0], dc[1] - sc[1]) < 1:
            return None
        p1 = self._border_point((source.x, source.y, source.w, source.h), dc)
        p2 = self._border_point((dest.x, dest.y, dest.w, dest.h), sc)
        def diamond_border(comp, toward, default):
            if comp.kind != "decision":
                return default
            x, y = comp.center
            dx, dy = toward[0]-x, toward[1]-y
            scale = 1 / (abs(dx)/(comp.w/2) + abs(dy)/(comp.h/2))
            return x+dx*scale, y+dy*scale
        p1, p2 = diamond_border(source, dc, p1), diamond_border(dest, sc, p2)
        new_ops: list[dict[str, Any]] = [self._line_op(p1, p2, color, arrow=arrow)]
        route = []
        flow_shapes = {"box", "decision", "terminator", "io"}
        if source.kind in flow_shapes and dest.kind in flow_shapes:
            route = self._route_boxes(source, dest)
            if route and len(route) > 2:
                # Keep the arrowhead on the final segment of the route.
                new_ops = [self._path_op(route[:-1], color),
                           self._line_op(route[-2], route[-1], color, arrow=arrow)]
                p1, p2 = max(zip(route, route[1:]), key=lambda pair: math.dist(*pair))
        truncated = False
        if label_text:
            segments = list(zip(route, route[1:])) if route else [(p1, p2)]
            label_w = min(180*self.sx, max(48*self.sx, _text_width(label_text, font)+16*self.sx))
            label_h = font*1.5
            candidates = []
            for a, b in sorted(segments, key=lambda pair: math.dist(*pair), reverse=True):
                for fraction in (.5, .3, .7):
                    mx, my = a[0]+(b[0]-a[0])*fraction, a[1]+(b[1]-a[1])*fraction
                    if abs(a[0]-b[0]) >= abs(a[1]-b[1]):
                        candidates.extend([(mx-label_w/2, my-label_h-8), (mx-label_w/2, my+8)])
                    else:
                        candidates.extend([(mx+10, my-label_h/2), (mx-label_w-10, my-label_h/2)])
            occupied = [(c.x,c.y,c.w,c.h) for c in self._active_components()]
            def penalty(point):
                x,y = point
                rect = (x,y,label_w,label_h)
                outside = x < self.safe_left or y < self.safe_top or x+label_w > self.safe_right or y+label_h > self.safe_bottom
                return int(outside)*100 + sum(self._overlaps(rect, other, 5) for other in occupied)
            lx, ly = min(candidates, key=penalty) if candidates else (p1[0], p1[1])
            lx = self._clamp_number(lx, self.safe_left, self.safe_right-label_w)
            ly = self._clamp_number(ly, self.safe_top, self.safe_bottom-label_h)
            mid_rect = (lx, ly, label_w, label_h)
            label_ops, truncated, _used = self._label_ops(mid_rect, label_text, font, color, "inside")
            for op in label_ops:
                op["max_width"] = label_w - 16 * self.sx
                op["halo"] = True
            new_ops.extend(label_ops)
        return new_ops, truncated

    def _route_boxes(self, source: Component, dest: Component) -> list[tuple[float, float]]:
        """Choose a short orthogonal route around the other components."""
        gap = 16 * min(self.sx, self.sy)
        def ports(c: Component):
            x, y = c.center
            side = c.w*.075 if c.kind == "io" else 0
            return [((x, c.y), (x, c.y-gap)), ((x, c.y+c.h), (x, c.y+c.h+gap)),
                    ((c.x+side, y), (c.x-gap, y)), ((c.x+c.w-side, y), (c.x+c.w+gap, y))]
        obstacles = [c for c in self._active_components() if c.id not in (source.id, dest.id)]
        def blocked(a, b):
            for c in obstacles:
                l, r, t, d = c.x-gap/2, c.x+c.w+gap/2, c.y-gap/2, c.y+c.h+gap/2
                if a[0] == b[0] and l < a[0] < r and max(a[1], b[1]) > t and min(a[1], b[1]) < d:
                    return True
                if a[1] == b[1] and t < a[1] < d and max(a[0], b[0]) > l and min(a[0], b[0]) < r:
                    return True
            return False
        best, cost = [], float('inf')
        xs = [self.safe_left, self.safe_right] + [v for c in obstacles for v in (c.x-gap, c.x+c.w+gap)]
        ys = [self.safe_top, self.safe_bottom] + [v for c in obstacles for v in (c.y-gap, c.y+c.h+gap)]
        # A downward step leaves the bottom and enters the top, so it does not
        # share a side port with the arrow coming in.  Decisions branch sideways.
        downward = source.kind != "decision" and dest.y > source.y + source.h
        for start_side, (start, a) in enumerate(ports(source)):
            for end_side, (end, b) in enumerate(ports(dest)):
                candidates = [[a, (a[0], b[1]), b], [a, (b[0], a[1]), b]]
                candidates += [[a, (x, a[1]), (x, b[1]), b] for x in xs]
                candidates += [[a, (a[0], y), (b[0], y), b] for y in ys]
                for middle in candidates:
                    points = [start]
                    for point in middle + [end]:
                        if point != points[-1]:
                            points.append(point)
                    if any(not (0 <= x <= self.width and 0 <= y <= self.height) for x, y in points):
                        continue
                    if any(blocked(p, q) for p, q in zip(points, points[1:])):
                        continue
                    score = sum(math.dist(p, q) for p, q in zip(points, points[1:])) + len(points)*gap
                    if downward:
                        score += (self.width if start_side != 1 else 0) + (self.width/2 if end_side != 0 else 0)
                    if score < cost:
                        best, cost = points, score
        return best

    def _do_connect(self, index: int, action: dict[str, Any], default_arrow: bool = False) -> None:
        from_key, from_raw = _first_present(action, ("from", "from_id", "source", "start", "a"))
        to_key, to_raw = _first_present(action, ("to", "to_id", "target", "end", "b"))
        if from_key is None or to_key is None:
            missing = "from" if from_key is None else "to"
            self._fail(index, "missing_field", f"A 'connect' action needs both '{missing}' endpoints.", field_name=missing)
            return
        from_id_text, to_id_text = _id_string(from_raw), _id_string(to_raw)
        if from_id_text is None or to_id_text is None:
            self._fail(index, "missing_field", "Connect endpoints must be component ids or slot names.", field_name="from" if from_id_text is None else "to")
            return
        if from_id_text == to_id_text and normalize_slot(from_raw) is None:
            self._fail(index, "self_connection", "A component cannot be connected to itself.")
            return
        source = self._resolve_ref(from_raw)
        if source is None:
            self._fail(index, "unknown_component", f"Unknown connection source {from_raw!r}.", field_name=from_key)
            return
        dest = self._resolve_ref(to_raw)
        if dest is None:
            self._fail(index, "unknown_component", f"Unknown connection target {to_raw!r}.", field_name=to_key)
            return
        if source.id == dest.id:
            self._fail(index, "self_connection", "A component cannot be connected to itself.")
            return
        if any(owner == ("connect", source.id, dest.id) for owner, _ in self._tagged):
            self._warn(index, "duplicate_connection", "Repeated connection was skipped.")
            return
        color, bad_color = _resolve_color(action)
        if bad_color:
            self._warn(index, "invalid_color", "Unknown colour; 'white' was used.", field_name="color")
        font, bad_font = _resolve_font_size(action, 22)
        if bad_font:
            self._warn(index, "invalid_size", "Invalid font size; the default size was used.", field_name="size")
        arrow_flag = default_arrow
        if action.get("arrow") is True:
            arrow_flag = True
        if isinstance(action.get("style"), str) and action["style"].strip().lower() == "arrow":
            arrow_flag = True
        if (action.get("kind") == "arrow" or action.get("type") == "arrow"):
            arrow_flag = True

        label_key, label_raw = _first_present(action, ("label", "text", "value", "caption"))
        label_text = _coerce_text(label_raw) if label_key is not None else ""
        made = self._connection_ops(source, dest, color, arrow_flag, font, label_text or "")
        if made is None:
            self._fail(index, "zero_length_connection", "Connected components occupy the same place, so no line can be drawn.")
            return
        new_ops, cut = made
        if cut:
            self._warn(index, "text_truncated", "Connection label was shortened to fit the board.")
        owner = ("connect", source.id, dest.id)
        if self._op_count() + len(new_ops) > MAX_OPS:
            self._fail(index, "too_many_ops", f"At most {MAX_OPS} drawing operations are allowed per board.")
            return
        for op in new_ops:
            self._tagged.append((owner, op))

    # -- label ---------------------------------------------------------------------
    def _do_label(self, index: int, action: dict[str, Any]) -> None:
        target_key, target_raw = _first_present(action, ("target", "component", "component_id", "id", "object"))
        if target_key is None:
            slot_key, slot_raw = _first_present(action, ("slot", "position", "place", "location"))
            if slot_key is not None:
                target_key, target_raw = slot_key, slot_raw
        if target_key is None:
            self._fail(index, "missing_field", "A 'label' action needs a 'target' component.", field_name="target")
            return
        text_key, text_raw = _first_present(action, ("text", "label", "value", "content", "caption"))
        text = _coerce_text(text_raw) if text_key is not None else ""
        if text is None:
            self._fail(index, "invalid_text", "Label text must be plain text.", field_name=text_key or "text")
            return
        if not text:
            self._fail(index, "empty_text", "A 'label' action needs non-empty text.", field_name="text")
            return
        target = self._resolve_ref(target_raw)
        if target is None:
            self._fail(index, "unknown_component", f"Unknown label target {target_raw!r}.", field_name=target_key)
            return
        color, bad_color = _resolve_color(action)
        if bad_color:
            self._warn(index, "invalid_color", "Unknown colour; 'white' was used.", field_name="color")
        font, bad_font = _resolve_font_size(action, 24)
        if bad_font:
            self._warn(index, "invalid_size", "Invalid font size; the default size was used.", field_name="size")

        _pos_key, pos_raw = _first_present(action, ("position", "placement", "where", "anchor"))
        position = "above"
        if pos_raw is not None:
            if isinstance(pos_raw, str):
                lowered = pos_raw.strip().lower().replace("_", "-")
                mapping = {
                    "above": "above", "top": "above", "upper": "above", "over": "above",
                    "below": "below", "bottom": "below", "under": "below", "beneath": "below",
                    "left": "left", "west": "left",
                    "right": "right", "east": "right",
                    "inside": "inside", "center": "inside", "centre": "inside", "internal": "inside", "on": "inside",
                }
                if lowered in mapping:
                    position = mapping[lowered]
                elif normalize_slot(pos_raw) is not None and normalize_slot(pos_raw) in (
                        "top-left", "top-center", "top-right"):
                    position = "above"
                elif normalize_slot(pos_raw) is not None and normalize_slot(pos_raw) in (
                        "bottom-left", "bottom-center", "bottom-right"):
                    position = "below"
                else:
                    self._warn(index, "invalid_position", "Unknown label position; 'above' was used.", field_name="position")
            else:
                self._warn(index, "invalid_position", "Unknown label position; 'above' was used.", field_name="position")

        rect = (target.x, target.y, target.w, target.h)
        ops, cut, _used = self._label_ops(rect, text, font, color, position)
        if cut:
            self._warn(index, "text_truncated", "Label was shortened to fit the board.")
        if self._op_count() + len(ops) > MAX_OPS:
            self._fail(index, "too_many_ops", f"At most {MAX_OPS} drawing operations are allowed per board.")
            return
        owner = target.id
        for op in ops:
            self._tagged.append((owner, op))

    # -- remove ----------------------------------------------------------------------
    def _do_remove(self, index: int, action: dict[str, Any]) -> None:
        _key, raw = _first_present(action, ("target", "id", "component", "component_id", "ref"))
        if _key is None:
            self._fail(index, "missing_field", "A 'remove' action needs a 'target' component.", field_name="target")
            return
        comp = self._get_component(raw)
        if comp is None:
            self._fail(index, "unknown_component", f"Unknown component {raw!r} to remove.", field_name=_key)
            return
        comp.removed = True
        self._tagged = [(owner, op) for owner, op in self._tagged
                        if not (owner == comp.id or (isinstance(owner, tuple) and comp.id in owner[1:]))]


def _validate_board_size(width: Any, height: Any) -> tuple[float, float]:
    w = _finite_float(width)
    h = _finite_float(height)
    if w is None or h is None or w <= 0 or h <= 0:
        raise ValueError("Board width and height must be positive numbers.")
    return float(w), float(h)


def _board_size_from(width: Any, height: Any, options: dict[str, Any]) -> tuple[float, float]:
    if width is None and "board_width" in options:
        width = options.pop("board_width")
    if height is None and "board_height" in options:
        height = options.pop("board_height")
    board = options.pop("board", None) or options.pop("board_size", None) or options.pop("size", None)
    if isinstance(board, (list, tuple)) and len(board) == 2:
        width, height = board[0], board[1]
    elif isinstance(board, dict):
        width = board.get("width", width)
        height = board.get("height", height)
    return _validate_board_size(
        BOARD_WIDTH if width is None else width,
        BOARD_HEIGHT if height is None else height,
    )


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def layout_actions(actions: Any, strict: bool = False, width: float | None = None,
                   height: float | None = None, **options: Any) -> LayoutResult:
    """Convert declarative board actions into painter ops.

    Invalid actions are skipped and reported in ``result.errors``; valid
    actions still render.  With ``strict=True`` the first invalid action
    raises :class:`LayoutError` instead.
    """
    board_w, board_h = _board_size_from(width, height, options)
    routed = _layout_diagrams(actions, board_w, board_h, bool(strict))
    if routed is not None:
        return routed
    engine = _Engine(board_w, board_h, strict=bool(strict))
    result = engine.process(_auto_colors(actions))
    for op in result:
        if op["t"] == "rect" and op.get("c") != "white":
            op["tint"] = True
    return result


# --------------------------------------------------------------------------
# Diagram boards (server/lesson/diagrams)
# --------------------------------------------------------------------------

MAX_DIAGRAM_OPS = 1400
MAX_DIAGRAMS = 3


def _as_diagram(action: Any) -> dict[str, Any] | None:
    """The diagram spec inside an action, if it is one."""
    if not isinstance(action, dict):
        return None
    name = str(action.get("type") or action.get("kind") or "").strip().lower().replace("_", "-")
    if name == "diagram":
        inner = action.get("spec") if isinstance(action.get("spec"), dict) else {}
        spec = {**{k: v for k, v in action.items() if k not in ("type", "spec")}, **inner}
        if spec.get("kind") == "diagram" or "kind" not in spec:
            spec["kind"] = spec.get("diagram") or ("preset" if spec.get("name") else None)
        return spec
    # models often write the diagram kind straight into "type"
    if normalize_kind(name) is None and diagrams.kind_of(name):
        return {**action, "kind": name}
    return None


def _flow_as_graph(actions: list[Any]) -> dict[str, Any] | None:
    """A large box-and-arrow board is laid out far better by the graph renderer."""
    nodes, edges, extra = [], [], []
    for action in actions:
        if not isinstance(action, dict):
            return None
        verb = str(action.get("do") or action.get("action") or "add").lower()
        kind = normalize_kind(action.get("type") or action.get("kind"))
        if verb == "connect":
            edges.append({"from": action.get("from"), "to": action.get("to"),
                          "label": action.get("label") or action.get("text") or ""})
        elif verb == "add" and kind in ("box", "decision", "terminator", "io") and action.get("id"):
            nodes.append({"id": str(action["id"]), "text": action.get("text") or action.get("label"),
                          "shape": kind, "color": action.get("color")})
        elif verb == "add" and normalize_slot(action.get("slot")) in ("title", "footer"):
            extra.append(action)
        else:
            return None
    ids = {n["id"] for n in nodes}
    if len(nodes) < 6 or len(edges) < 5 or any(str(e["from"]) not in ids or str(e["to"]) not in ids for e in edges):
        return None
    return {"graph": {"kind": "graph", "nodes": nodes, "edges": edges}, "extra": extra}


def _layout_diagrams(actions: Any, width: float, height: float, strict: bool) -> LayoutResult | None:
    items, error = _extract_actions(actions)
    if error is not None or not items:
        return None
    items = items[:MAX_ACTIONS]
    found = [(i, spec) for i, spec in ((i, _as_diagram(a)) for i, a in enumerate(items)) if spec is not None]
    if found:
        others = [a for i, a in enumerate(items) if i not in {i for i, _ in found}]
    else:
        flow = _flow_as_graph(items)
        if flow is None:
            return None
        found, others = [(0, flow["graph"])], flow["extra"]

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def report(bucket, index, code, message):
        bucket.append({"index": index, "action_index": index, "code": code, "message": message})
        if strict and bucket is errors:
            raise LayoutError(code, message, index)

    title, captions = "", []
    for action in others:
        if not isinstance(action, dict):
            continue
        text = _coerce_text(_first_present(action, ("text", "label", "value"))[1]) or ""
        slot = normalize_slot(action.get("slot"))
        if text and slot == "title" and not title:
            title = text
        elif text and normalize_kind(action.get("type") or action.get("kind")) in ("text", "formula"):
            captions.append(text)
        else:
            report(warnings, None, "ignored_beside_diagram", "Only title and caption text can share a board with a diagram.")

    built = []
    for index, spec in found[:MAX_DIAGRAMS]:
        try:
            sheet, notes, own_title = diagrams.build(spec)
        except diagrams.DiagramError as exc:
            report(errors, index, "invalid_diagram", str(exc))
            continue
        except LayoutError:
            raise
        except Exception as exc:  # a malformed spec must never sink the beat
            report(errors, index, "invalid_diagram", f"Diagram could not be drawn ({exc.__class__.__name__}).")
            continue
        for note in notes:
            report(warnings, index, "diagram_note", note)
        built.append((index, sheet, own_title))
    if len(found) > MAX_DIAGRAMS:
        report(warnings, None, "too_many_diagrams", f"Only {MAX_DIAGRAMS} diagrams fit on one board.")

    ops: list[dict[str, Any]] = []
    sx, sy = width / BOARD_WIDTH, height / BOARD_HEIGHT
    top, bottom = 10.0, BOARD_HEIGHT - 10.0
    if not title and len(built) == 1:
        title = built[0][2]

    def heading(text, y, size, ink):
        text, size, _ = _fit_single_line(text, 960, size)
        ops.append({"t": "text", "x": 500.0, "y": y, "text": text, "c": ink, "size": size, "center": True})

    if built and title:
        heading(title, 38, 30, "yellow")
        top = 52.0
    if built and captions:
        for i, text in enumerate(captions[:2]):
            heading(text, BOARD_HEIGHT - 14 - 26 * (len(captions[:2]) - 1 - i), 20, "white")
        bottom -= 26 * len(captions[:2]) + 8

    components: dict[str, Any] = {}
    count = len(built)
    for n, (index, sheet, _) in enumerate(built):
        left, up, right, down = sheet.bounds()
        # side by side for tall pictures, stacked for wide ones
        stacked = count > 1 and all((b[1].bounds()[2] - b[1].bounds()[0]) > 1.8 * (b[1].bounds()[3] - b[1].bounds()[1])
                                    for b in built)
        if stacked:
            cell = (bottom - top) / count
            rect = (12.0, top + n * cell, BOARD_WIDTH - 24.0, cell - 8)
        else:
            cell = (BOARD_WIDTH - 24.0) / max(count, 1)
            rect = (12.0 + n * cell, top, cell - (10 if count > 1 else 0), bottom - top)
        part, scale = sheet.fit(*rect)
        if scale < 0.55:
            report(warnings, index, "diagram_small", "This diagram is dense; tap the board to enlarge it.")
        ops.extend(part)
        components[f"diagram{n + 1}"] = {"id": f"diagram{n + 1}", "type": "diagram",
                                         "rect": {"x": rect[0], "y": rect[1], "w": rect[2], "h": rect[3]}}
    if len(ops) > MAX_DIAGRAM_OPS:
        report(errors, None, "too_many_ops", "This diagram is too large; split it into two boards.")
        ops = ops[:MAX_DIAGRAM_OPS]
    if sx != 1 or sy != 1:
        for op in ops:
            if "pts" in op:
                op["pts"] = [[_round(x * sx), _round(y * sy)] for x, y in op["pts"]]
            else:
                op["x"], op["y"] = _round(op["x"] * sx), _round(op["y"] * sy)
    return LayoutResult(ops, errors, warnings, components, width, height)


def _auto_colors(payload: Any) -> Any:
    """Colour whatever the model left plain, so it need not spend tokens on style."""
    items, error = _extract_actions(payload)
    if error is not None or items is None:
        return payload
    palette = ("blue", "green", "pink", "orange", "yellow")
    out, boxes = [], 0
    for action in items:
        if isinstance(action, dict):
            kind = normalize_kind(action.get("type") or action.get("kind"))
            if kind in ("box", "decision", "terminator", "io") and not action.get("color"):
                action = {**action, "color": palette[boxes % 5]}
                boxes += 1
            elif kind == "sketch" and isinstance(action.get("shapes"), list):
                shapes = action["shapes"]
                if not any(isinstance(s, dict) and s.get("color") for s in shapes):
                    action = {**action, "shapes": [
                        {**s, "color": palette[i % 5]} if isinstance(s, dict) and "label" not in s else s
                        for i, s in enumerate(shapes)]}
        out.append(action)
    return out


def validate_actions(actions: Any, strict: bool = False, width: float | None = None,
                     height: float | None = None, **options: Any) -> LayoutResult:
    """Validate actions and lay them out; inspect ``.ok`` / ``.errors``."""
    return layout_actions(actions, strict=strict, width=width, height=height, **options)


def compile_board(actions: Any, strict: bool = False, width: float | None = None,
                  height: float | None = None, **options: Any) -> dict[str, Any]:
    """Like :func:`layout_actions` but returns a plain dict."""
    return layout_actions(actions, strict=strict, width=width, height=height, **options).to_dict()


def layout_beat(beat: Any, strict: bool = False, width: float | None = None,
                height: float | None = None, **options: Any) -> dict[str, Any]:
    """Lay out one lesson beat (``{"id", "say", "board": [...]}``).

    If the board cannot be drawn, ``drawing_skipped`` is true and
    ``fallback_text`` carries the spoken text, so the caller can show the
    text and skip the drawing (per the architecture doc).
    """
    board_w, board_h = _board_size_from(width, height, options)
    if isinstance(beat, dict):
        say = _coerce_text(_first_present(beat, ("say", "text", "explanation"))[1]) or ""
        beat_id = beat.get("id")
        actions: Any = None
        for key in ("board", "actions", "ops"):
            if key in beat:
                actions = beat[key]
                break
        if actions is None:
            result = LayoutResult([], [{
                "index": None, "action_index": None, "code": "missing_board",
                "message": "Beat has no 'board' actions; showing its text instead.",
            }], [], {}, board_w, board_h)
        else:
            result = layout_actions(actions, strict=strict, width=board_w, height=board_h)
    else:
        say = ""
        beat_id = None
        result = layout_actions(beat, strict=strict, width=board_w, height=board_h)
    skipped = not result.ops
    return {
        "id": beat_id,
        "say": say,
        "text": say,
        "ops": result.ops,
        "errors": result.errors,
        "warnings": result.warnings,
        "ok": result.ok,
        "valid": result.valid,
        "components": result.components,
        "drawing_skipped": skipped,
        "fallback_text": say if skipped else None,
    }


# Friendly aliases (the same conversion under the names callers reach for).
layout_board = layout_actions
validate_board = validate_actions
actions_to_ops = layout_actions
board_actions_to_ops = layout_actions
convert_actions = layout_actions
render_actions = layout_actions
compile_actions = compile_board
validate_beat = layout_beat


class BoardLayout:
    """Stateful builder for incremental boards (add / connect / label)."""

    def __init__(self, width: float = BOARD_WIDTH, height: float = BOARD_HEIGHT,
                 strict: bool = False, **options: Any):
        board_w, board_h = _board_size_from(width, height, dict(options, width=width, height=height)
                                            if "board" in options or "board_size" in options else options)
        self._engine = _Engine(board_w, board_h, strict=bool(strict))
        self._strict = bool(strict)

    # -- introspection ------------------------------------------------------
    @property
    def ops(self) -> list[dict[str, Any]]:
        return self._engine.snapshot().ops

    @property
    def errors(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._engine.errors)

    @property
    def warnings(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._engine.warnings)

    @property
    def components(self) -> dict[str, Any]:
        return {c.id: c.to_dict() for c in self._engine._active_components()}

    @property
    def ok(self) -> bool:
        return not self._engine.errors

    @property
    def valid(self) -> bool:
        return self.ok

    @property
    def width(self) -> float:
        return self._engine.width

    @property
    def height(self) -> float:
        return self._engine.height

    def __contains__(self, component_id: Any) -> bool:
        return self._engine._get_component(component_id) is not None

    def __len__(self) -> int:
        return len(self._engine._active_components())

    def __repr__(self) -> str:
        return f"BoardLayout(components={len(self)}, ops={len(self.ops)}, ok={self.ok})"

    def clear(self) -> None:
        self._engine = _Engine(self._engine.width, self._engine.height, strict=self._strict)

    def to_dict(self) -> dict[str, Any]:
        return self._engine.snapshot().to_dict()

    def layout(self, actions: Any = None) -> LayoutResult:
        """Apply ``actions`` (if given) and return a snapshot result."""
        if actions is None:
            return self._engine.snapshot()
        return self._engine.process(actions)

    # -- building -------------------------------------------------------------
    def _run_one(self, action: dict[str, Any]) -> bool:
        before = len(self._engine.errors)
        index = len(self._engine._tagged)  # only used for reporting position
        self._engine._process_action(index, action)
        return len(self._engine.errors) == before

    def add_component(self, kind: Any = None, component_id: Any = None, slot: Any = None,
                      text: Any = None, color: Any = None, **props: Any) -> str | None:
        """Add a component; returns its id, or ``None`` if it was rejected."""
        action: dict[str, Any] = {"do": "add"}
        actual_kind = kind if kind is not None else props.pop("type", None) or props.pop("component_type", None)
        if actual_kind is not None:
            action["type"] = actual_kind
        comp_id = component_id if component_id is not None else props.pop("id", None)
        if comp_id is None:
            comp_id = props.pop("component_id", None)
        if comp_id is not None:
            action["id"] = comp_id
        if slot is not None:
            action["slot"] = slot
        if text is not None:
            action["text"] = text
        if color is not None:
            action["color"] = color
        action.update(props)
        before_ids = set(self._engine.components)
        if not self._run_one(action):
            return None
        new_ids = [cid for cid in self._engine.components if cid not in before_ids]
        return new_ids[0] if new_ids else (_id_string(comp_id) or self._last_component_id())

    def _last_component_id(self) -> str | None:
        active = self._engine._active_components()
        return active[-1].id if active else None

    add = add_component

    def connect(self, from_id: Any, to_id: Any, *, label: Any = None, arrow: bool = False,
                color: Any = None, **props: Any) -> bool:
        """Connect two components (by id or slot); returns success."""
        action: dict[str, Any] = {"do": "connect", "from": from_id, "to": to_id}
        if label is not None:
            action["label"] = label
        if arrow:
            action["arrow"] = True
        if color is not None:
            action["color"] = color
        action.update(props)
        return self._run_one(action)

    link = connect

    def label(self, target: Any, text: Any = None, *, position: Any = None,
              color: Any = None, **props: Any) -> bool:
        """Label a component; returns success."""
        action: dict[str, Any] = {"do": "label", "target": target}
        if text is not None:
            action["text"] = text
        if position is not None:
            action["position"] = position
        if color is not None:
            action["color"] = color
        action.update(props)
        return self._run_one(action)

    annotate = label

    def remove(self, target: Any) -> bool:
        return self._run_one({"do": "remove", "target": target})


Layout = BoardLayout
LayoutEngine = BoardLayout
