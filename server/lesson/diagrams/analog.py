"""Series/parallel circuit schematics and sequence (message) diagrams."""
from __future__ import annotations

from .canvas import Sheet, color, text_width, wrap
from .common import DiagramError, as_list, first, text_of

PART_W, PART_H = 100, 76


def _tree(value, depth=0, budget=None):
    budget = budget if budget is not None else [24]
    if depth > 4 or budget[0] <= 0:
        return None
    if isinstance(value, list):
        kids = [k for k in (_tree(v, depth + 1, budget) for v in value) if k]
        return ("series", kids) if len(kids) > 1 else kids[0] if kids else None
    if isinstance(value, dict):
        for key in ("series", "parallel"):
            if key in value:
                kids = [k for k in (_tree(v, depth + 1, budget) for v in as_list(value[key], 8)) if k]
                return (key, kids) if len(kids) > 1 else kids[0] if kids else None
        kind = str(first(value, "type", "part", default="resistor")).lower()
        budget[0] -= 1
        return ("part", kind, text_of(first(value, "label", "value", "name", "text"), 18))
    if isinstance(value, str) and value.strip():
        budget[0] -= 1
        word = value.split()[0].lower().rstrip("0123456789")
        kind = {"r": "resistor", "c": "capacitor", "l": "inductor", "d": "diode"}.get(word, word)
        return ("part", kind, text_of(value, 18))
    return None


def _size(node):
    if node[0] == "part":
        return max(PART_W, text_width(node[2], 16) + 20), PART_H
    sizes = [_size(k) for k in node[1]]
    if node[0] == "series":
        return sum(w for w, _ in sizes), max(h for _, h in sizes)
    return max(w for w, _ in sizes) + 50, sum(h for _, h in sizes)


def _part(sheet, kind, label, x, y, w):
    """Draw between (x, y) and (x + w, y)."""
    a, b, mid = x + w / 2 - 25, x + w / 2 + 25, x + w / 2
    ink = {"r": "orange", "c": "blue", "i": "green", "d": "pink", "l": "pink", "s": "yellow"}.get(kind[:1], "green")
    lead_a, lead_b = a, b
    if kind.startswith("resist"):
        sheet.path([(a, y)] + [(a + 50 * (i + 0.5) / 6, y + (-11 if i % 2 == 0 else 11)) for i in range(6)] + [(b, y)], ink)
    elif kind.startswith("capac"):
        lead_a, lead_b = mid - 6, mid + 6
        sheet.line(mid - 6, y - 17, mid - 6, y + 17, ink, 3)
        sheet.line(mid + 6, y - 17, mid + 6, y + 17, ink, 3)
    elif kind.startswith(("induct", "coil")):
        for i in range(4):
            sheet.ellipse(a + 6.25 + 12.5 * i, y, 6.25, 9, ink, start=180, end=360)
    elif kind.startswith(("diode", "led", "zener")):
        lead_a, lead_b = mid - 13, mid + 13
        sheet.path([(mid - 13, y - 14), (mid + 13, y), (mid - 13, y + 14), (mid - 13, y - 14)], ink)
        sheet.line(mid + 13, y - 14, mid + 13, y + 14, ink)
        if kind.startswith("led"):
            for dx in (0, 11):
                sheet.line(mid - 2 + dx, y - 16, mid + 8 + dx, y - 27, "yellow", 1.6)
                sheet.arrowhead((mid - 2 + dx, y - 16), (mid + 8 + dx, y - 27), "yellow", 6)
    elif kind.startswith(("switch", "key")):
        sheet.dot(a, y, 3.5, ink)
        sheet.dot(b, y, 3.5, ink)
        sheet.line(a, y, b - 4, y - 18, ink)
    elif kind.startswith(("battery", "cell", "source")):
        lead_a, lead_b = mid - 5, mid + 5
        sheet.line(mid - 5, y - 18, mid - 5, y + 18, ink, 2)
        sheet.line(mid + 5, y - 9, mid + 5, y + 9, ink, 4)
    else:  # lamp, meters, motor and anything unknown: a circle with a letter
        lead_a, lead_b = mid - 17, mid + 17
        sheet.ellipse(mid, y, 17, 17, ink)
        letter = {"ammeter": "A", "voltmeter": "V", "galvanometer": "G", "motor": "M"}.get(kind)
        if letter:
            sheet.text(mid, y, letter, 19, "white")
        elif kind.startswith(("lamp", "bulb")):
            sheet.line(mid - 12, y - 12, mid + 12, y + 12, ink)
            sheet.line(mid - 12, y + 12, mid + 12, y - 12, ink)
        else:
            sheet.text(mid, y, kind[:1].upper(), 19, "white")
    sheet.line(x, y, lead_a, y)
    sheet.line(lead_b, y, x + w, y)
    sheet.text(mid, y + 29, label, 16, "white")


def _draw_node(sheet, node, x, y, w):
    if node[0] == "part":
        _part(sheet, node[1], node[2], x, y, w)
        return
    if node[0] == "series":
        natural = sum(_size(k)[0] for k in node[1])
        at = x
        for child in node[1]:
            cw = _size(child)[0] * w / natural
            _draw_node(sheet, child, at, y, cw)
            at += cw
        return
    offset = y
    ys = []
    for child in node[1]:
        ys.append(offset)
        _draw_node(sheet, child, x + 25, offset, w - 50)
        sheet.line(x, offset, x + 25, offset)
        sheet.line(x + w - 25, offset, x + w, offset)
        offset += _size(child)[1]
    for edge in (x, x + w):
        sheet.line(edge, ys[0], edge, ys[-1])
        sheet.dot(edge, ys[0], 4)
        for mid_y in ys[1:-1]:
            sheet.dot(edge, mid_y, 4)


def circuit(spec: dict, sheet: Sheet) -> list[str]:
    """``{"source": "9 V", "series": ["R1", {"parallel": ["R2", "C1"]}]}``"""
    body = first(spec, "series", "parallel", "components", "parts", "load")
    if body is None:
        raise DiagramError('A circuit needs "series" or "parallel" parts.')
    if spec.get("parallel") is not None and spec.get("series") is None:
        body = {"parallel": body}
    node = _tree(body)
    if node is None:
        raise DiagramError("The circuit has no parts.")
    source = first(spec, "source", "supply", "battery")
    w, h = _size(node)
    w = max(w, 260)
    _draw_node(sheet, node, 90, 0, w)
    bottom = h - PART_H / 2 + 62
    left, right = 0, 90 + w + 40
    sheet.line(90 + w, 0, right, 0)
    sheet.line(right, 0, right, bottom)
    sheet.line(right, bottom, left, bottom)
    sheet.line(left, 0, 90, 0)
    if source is None:
        sheet.line(left, 0, left, bottom)
        return []
    label = text_of(first(source, "label", "value", "name"), 16) if isinstance(source, dict) else text_of(source, 16)
    ac = "ac" in (str(source.get("type", "")) if isinstance(source, dict) else str(source)).lower().split()
    mid = bottom / 2
    if ac:
        sheet.line(left, 0, left, mid - 20)
        sheet.line(left, mid + 20, left, bottom)
        sheet.ellipse(left, mid, 20, 20, "yellow")
        sheet.path([(left - 12 + i * 2, mid - 7 * __import__("math").sin(i / 12 * 6.283)) for i in range(13)], "yellow", 2)
    else:
        sheet.line(left, 0, left, mid - 6)
        sheet.line(left, mid + 6, left, bottom)
        sheet.line(left - 20, mid - 6, left + 20, mid - 6, "yellow", 2.2)
        sheet.line(left - 10, mid + 6, left + 10, mid + 6, "yellow", 4)
        sheet.text(left + 28, mid - 16, "+", 18, "yellow")
    sheet.text(left - 28, mid, label, 17, "yellow", "end")
    return []


def sequence(spec: dict, sheet: Sheet) -> list[str]:
    """``{"actors": ["CPU", "Memory"], "messages": [{"from": "CPU", "to": "Memory", "text": "address"}]}``"""
    actors = [text_of(first(a, "name", "text", "id") if isinstance(a, dict) else a, 24)
              for a in as_list(first(spec, "actors", "participants"), 7)]
    actors = [a for a in dict.fromkeys(actors) if a]
    messages = []
    for m in as_list(first(spec, "messages", "steps"), 20):
        if not isinstance(m, dict):
            continue
        a, b = text_of(first(m, "from", "source"), 24), text_of(first(m, "to", "target"), 24)
        if not (a and b):
            continue
        for name in (a, b):
            if name not in actors and len(actors) < 7:
                actors.append(name)
        if a in actors and b in actors:
            messages.append((a, b, text_of(first(m, "text", "label", "message"), 50), bool(m.get("dashed") or m.get("reply"))))
    if len(actors) < 2 or not messages:
        raise DiagramError('A sequence diagram needs "actors" and "messages".')
    widest = max((text_width(t, 16) / max(1, abs(actors.index(a) - actors.index(b))) for a, b, t, _ in messages), default=0)
    gap = max(170, min(300, widest + 30))
    x = {name: i * gap for i, name in enumerate(actors)}
    height = 70 + 46 * len(messages)
    for n, name in enumerate(actors):
        sheet.rect(x[name] - 70, -22, 140, 44, ("blue", "green", "pink", "orange")[n % 4], 2.6)
        sheet.block(x[name], 0, wrap(name, 17, 130, 2), 17, "white")
        sheet.line(x[name], 22, x[name], height, "blue", 1.2, True)
    for i, (a, b, text, dashed) in enumerate(messages):
        y = 72 + 46 * i
        ink = "green" if dashed else "white"
        if a == b:
            pts = [(x[a], y - 12), (x[a] + 40, y - 12), (x[a] + 40, y + 10), (x[a], y + 10)]
            sheet.path(pts, ink, 2.0, dashed)
            sheet.arrowhead(pts[-2], pts[-1], ink, 9)
            sheet.text(x[a] + 48, y, text, 16, "yellow", "start", halo=True)
        else:
            sheet.path([(x[a], y), (x[b], y)], ink, 2.2, dashed)
            sheet.arrowhead((x[a], y), (x[b], y), ink, 11)
            sheet.text((x[a] + x[b]) / 2, y - 12, text, 16, "yellow", halo=True)
    return []
