"""Diagram engine: the model says what is connected to what; this code decides where it goes."""
from __future__ import annotations

from typing import Any

from . import analog, blocks, digital, graph, library, logic
from .canvas import Sheet, text_width
from .common import DiagramError, first, text_of

RENDERERS = {
    "logic": logic.draw, "blocks": blocks.draw, "graph": graph.draw, "timing": digital.timing,
    "pinout": digital.pinout, "bits": digital.bits, "memory": digital.memory, "table": digital.table,
    "kmap": digital.kmap, "circuit": analog.circuit, "sequence": analog.sequence,
}
ALIASES = {
    "gates": "logic", "logic-circuit": "logic", "logic-gates": "logic", "boolean": "logic",
    "block": "blocks", "block-diagram": "blocks", "architecture": "blocks",
    "flow": "graph", "flowchart": "graph", "state": "graph", "state-machine": "graph", "fsm": "graph",
    "tree": "graph", "hierarchy": "graph", "network": "graph", "mindmap": "graph", "er": "graph",
    "waveform": "timing", "timing-diagram": "timing", "wavedrom": "timing",
    "pin-diagram": "pinout", "ic": "pinout", "register": "bits", "bitfield": "bits", "frame": "bits",
    "memory-map": "memory", "stack": "memory", "karnaugh": "kmap", "k-map": "kmap",
    "schematic": "circuit", "sequence-diagram": "sequence", "protocol": "sequence",
}


def kind_of(value: Any) -> str | None:
    name = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    name = ALIASES.get(name, name)
    return name if name in RENDERERS or name == "preset" else None


def build(spec: dict) -> tuple[Sheet, list[str], str]:
    """Draw one diagram spec on its own sheet.  Returns (sheet, notes, title)."""
    if not isinstance(spec, dict):
        raise DiagramError("A diagram must be an object.")
    if isinstance(spec.get("spec"), dict):
        spec = {**spec["spec"], **{k: v for k, v in spec.items() if k != "spec"}}
    kind = kind_of(first(spec, "kind", "diagram"))
    title = text_of(spec.get("title"), 90)
    if kind == "preset" or (kind is None and spec.get("name") in library.PRESETS):
        name = text_of(first(spec, "name", "preset"), 30)
        if name not in library.PRESETS:
            raise DiagramError(f"Unknown preset {name!r}.")
        heading, _, preset = library.PRESETS[name]
        title = title or heading
        spec = {**preset, **{k: spec[k] for k in ("values", "table") if k in spec}}
        kind = spec["kind"]
    if kind is None:
        raise DiagramError("Unknown diagram kind; use one of: " + ", ".join(sorted(RENDERERS)) + ", preset.")
    sheet = Sheet()
    notes = RENDERERS[kind](spec, sheet)
    return sheet, notes, title
