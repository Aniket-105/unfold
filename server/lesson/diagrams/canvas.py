"""A drawing sheet that records painter ops in its own units, then fits them to the board."""
from __future__ import annotations

import math
from typing import Any

# Advance widths of the board font (Kalam 400), per 1000 units, for chars 32-126.
_WIDTHS = (
    401, 371, 331, 656, 534, 890, 704, 145, 485, 504, 357, 600, 228, 459, 237, 354, 500, 314, 581,
    571, 551, 537, 556, 461, 602, 488, 246, 306, 539, 631, 561, 518, 965, 608, 637, 599, 645, 585,
    523, 611, 670, 310, 468, 591, 546, 789, 677, 613, 543, 641, 584, 531, 535, 598, 532, 782, 624,
    575, 620, 453, 600, 450, 422, 608, 213, 469, 525, 445, 499, 450, 376, 475, 536, 238, 254, 469,
    245, 796, 533, 453, 478, 474, 331, 426, 387, 481, 422, 673, 427, 469, 440, 421, 368, 538, 594,
)
COLORS = ("white", "yellow", "pink", "blue", "green", "orange")
MIN_FONT = 9


def color(value: Any, default: str = "white") -> str:
    value = str(value or "").strip().lower()
    return value if value in COLORS else default


def text_width(text: str, size: float) -> float:
    total = 0
    for ch in str(text):
        code = ord(ch)
        total += _WIDTHS[code - 32] if 32 <= code < 127 else 620
    return total * size / 1000.0


def wrap(text: str, size: float, width: float, max_lines: int = 3) -> list[str]:
    """Greedy word wrap; the last line is cut with an ellipsis if text is left over."""
    lines: list[str] = []
    for part in str(text).split("\n"):
        line = ""
        for word in part.split():
            trial = f"{line} {word}".strip()
            if not line or text_width(trial, size) <= width:
                line = trial
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1] + "\u2026"
    return lines or [""]


class Sheet:
    def __init__(self):
        self.items: list[dict] = []
        self.taken: list[tuple[float, float, float, float]] = []  # areas labels must avoid

    # -- primitives ----------------------------------------------------------
    def text(self, x, y, text, size=18, c="white", anchor="middle", halo=False, reserve=True):
        """``y`` is the vertical centre of the line."""
        text = str(text)
        if not text:
            return
        width = text_width(text, size)
        left = x - width / 2 if anchor == "middle" else x - width if anchor == "end" else x
        self.items.append({"t": "text", "x": left, "y": y + size * 0.34, "text": text, "size": size,
                           "c": c, "w_": width, "halo": halo})
        if reserve:
            self.taken.append((left, y - size * 0.55, left + width, y + size * 0.55))

    def block(self, x, y, lines, size=18, c="white", anchor="middle", gap=1.2):
        """Lines of text centred vertically on ``y``."""
        top = y - (len(lines) - 1) * size * gap / 2
        for i, line in enumerate(lines):
            self.text(x, top + i * size * gap, line, size, c, anchor)

    def path(self, pts, c="white", lw=2.4, dash=False, fill=False, tint=False):
        if len(pts) >= 2:
            self.items.append({"t": "path", "pts": [(float(x), float(y)) for x, y in pts],
                               "c": c, "lw": lw, "dash": dash, "fill": fill, "tint": tint})

    def line(self, x1, y1, x2, y2, c="white", lw=2.4, dash=False):
        self.path([(x1, y1), (x2, y2)], c, lw, dash)

    def rect(self, x, y, w, h, c="white", lw=2.4, dash=False, fill=False, reserve=False, tint=True):
        self.path([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], c, lw, dash, fill, tint and c != "white")
        if reserve:
            self.taken.append((x, y, x + w, y + h))

    def ellipse(self, cx, cy, rx, ry, c="white", lw=2.4, fill=False, start=0.0, end=360.0, tint=False):
        steps = max(8, int(abs(end - start) / 12))
        pts = []
        for i in range(steps + 1):
            a = math.radians(start + (end - start) * i / steps)
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
        self.path(pts, c, lw, False, fill, tint)

    def dot(self, x, y, r=4.0, c="white"):
        self.ellipse(x, y, r, r, c, 1.5, True)

    def arrowhead(self, tail, tip, c="white", size=10.0, lw=2.0):
        dx, dy = tip[0] - tail[0], tip[1] - tail[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        ux, uy = dx / length, dy / length
        bx, by = tip[0] - ux * size, tip[1] - uy * size
        half = size * 0.48
        self.path([tip, (bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half), tip],
                  c, lw, False, True)

    # -- labels beside wires -------------------------------------------------
    def clear_of(self, box) -> bool:
        return not any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3]
                       for o in self.taken)

    def path_label(self, pts, text, size=15, c="yellow", near_start=False):
        """Put ``text`` beside a routed wire, in the first clear place."""
        width, height = text_width(text, size), size * 1.1
        segments = [(a, b) for a, b in zip(pts, pts[1:]) if a != b]
        if not segments:
            return
        if not near_start:
            segments.sort(key=lambda s: -(abs(s[1][0] - s[0][0]) + abs(s[1][1] - s[0][1])))
        fallback = None
        for a, b in segments:
            for frac in (0.5, 0.3, 0.7, 0.12, 0.88):
                x, y = a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac
                if abs(b[0] - a[0]) >= abs(b[1] - a[1]):
                    spots = [(x, y - height * 0.65), (x, y + height * 0.65)]
                else:
                    spots = [(x + width / 2 + 7, y), (x - width / 2 - 7, y)]
                for sx, sy in spots:
                    box = (sx - width / 2, sy - height / 2, sx + width / 2, sy + height / 2)
                    fallback = fallback or (sx, sy)
                    if self.clear_of(box):
                        self.text(sx, sy, text, size, c, halo=True)
                        return
        self.text(*fallback, text, size, c, halo=True)

    # -- output --------------------------------------------------------------
    def bounds(self) -> tuple[float, float, float, float]:
        xs, ys = [], []
        for item in self.items:
            if item["t"] == "text":
                xs += [item["x"], item["x"] + item["w_"]]
                ys += [item["y"] - item["size"] * 0.95, item["y"] + item["size"] * 0.25]
            else:
                xs += [p[0] for p in item["pts"]]
                ys += [p[1] for p in item["pts"]]
        if not xs:
            return (0.0, 0.0, 1.0, 1.0)
        return (min(xs), min(ys), max(xs), max(ys))

    def fit(self, x, y, w, h, max_scale=1.5) -> tuple[list[dict], float]:
        """Painter ops scaled uniformly into the rectangle, and the scale used."""
        left, top, right, bottom = self.bounds()
        bw, bh = max(right - left, 1.0), max(bottom - top, 1.0)
        scale = min(w / bw, h / bh, max_scale)
        ox = x + (w - bw * scale) / 2 - left * scale
        oy = y + (h - bh * scale) / 2 - top * scale

        def px(v):
            return round(max(0.0, min(1000.0, ox + v * scale)), 1)

        def py(v):
            return round(max(0.0, min(620.0, oy + v * scale)), 1)

        ops = []
        for item in self.items:
            if item["t"] == "text":
                size = max(MIN_FONT, min(54, item["size"] * scale))
                op = {"t": "text", "x": px(item["x"]), "y": py(item["y"]), "text": item["text"][:100],
                      "size": round(size, 1), "c": item["c"], "dense": True,
                      "max_width": round(max(20.0, item["w_"] * scale + 4), 1)}
                if item["halo"]:
                    op["halo"] = True
                ops.append(op)
                continue
            pts = [[px(a), py(b)] for a, b in item["pts"]]
            lw = round(max(1.0, min(4.0, item["lw"] * max(scale, 0.6))), 2)
            for start in range(0, len(pts) - 1, 199):  # the painter reads at most 200 points
                op = {"t": "path", "pts": pts[start:start + 200], "c": item["c"], "lw": lw}
                if item["dash"]:
                    op["dash"] = True
                if item["fill"]:
                    op["fill"] = True
                if item["tint"]:
                    op["tint"] = True
                ops.append(op)
        return ops, scale
