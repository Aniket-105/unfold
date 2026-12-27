"""Architecture / block diagrams: rows of blocks, buses, links and external signals."""
from __future__ import annotations

from .canvas import Sheet, color, text_width, wrap
from .common import DiagramError, as_list, first, snap, text_of
from .routing import DOWN, LEFT, RIGHT, UP, Router

GAP_X, GAP_Y, BUS_H, MAX_BLOCKS = 40, 60, 30, 48
FONT = 18


class _Block:
    def __init__(self, key, text, spec, row):
        self.key, self.text, self.spec, self.row = key, text, spec, row
        self.x = self.y = self.w = self.h = 0
        self.bus = False
        self.lines: list = []


def _read(spec: dict):
    rows: list = []
    blocks: dict = {}
    source = first(spec, "rows", "layers", "blocks", "components", default=[])
    source = as_list(source, 14)
    if source and all(isinstance(r, dict) and "bus" not in r for r in source):
        flat = as_list(first(spec, "rows", "layers", "blocks", "components"), MAX_BLOCKS)
        per = 2 if len(flat) <= 4 else 3 if len(flat) <= 9 else 4
        source = [flat[i:i + per] for i in range(0, len(flat), per)]

    def make(entry, row):
        if not isinstance(entry, dict):
            entry = {"text": entry}
        spacer = bool(entry.get("spacer"))
        text = "" if spacer else text_of(first(entry, "text", "label", "name", "title", "bus",
                                               default=entry.get("id")), 70)
        if not text and not spacer:
            return None
        key = text_of(entry.get("id"), 30) or text.lower().replace("\n", " ") or f"spacer{len(blocks)}"
        while key in blocks:
            key += "_"
        if len(blocks) >= MAX_BLOCKS:
            return None
        blocks[key] = _Block(key, text, entry, row)
        return blocks[key]

    for entry in source:
        if isinstance(entry, dict) and "bus" in entry:
            block = make(entry, len(rows))
            if block:
                block.bus = True
                rows.append([block])
            continue
        row = [b for b in (make(e, len(rows)) for e in as_list(entry, 8)) if b]
        if row:
            rows.append(row)
    if not any(not b.bus and not b.spec.get("spacer") for b in blocks.values()):
        raise DiagramError('A block diagram needs "rows", for example [["CPU","RAM"],{"bus":"Data bus"},["I/O"]].')
    return rows, blocks


def _find(blocks, ref):
    ref = text_of(ref, 70)
    if ref in blocks:
        return blocks[ref]
    low = ref.lower()
    for block in blocks.values():
        if low and low in (block.key.lower(), block.text.lower().replace("\n", " ")):
            return block
    return None


def draw(spec: dict, sheet: Sheet) -> list[str]:
    rows, blocks = _read(spec)
    notes: list[str] = []
    links = [l for l in as_list(first(spec, "links", "connections", "edges", "connect"), 60) if isinstance(l, dict)]
    externals = [e for e in as_list(first(spec, "externals", "external", "io"), 24) if isinstance(e, dict)]

    def degree(block):
        return sum(1 for l in links
                   for end in (l.get("from"), l.get("to")) if _find(blocks, end) is block)

    for block in blocks.values():
        if block.bus:
            continue
        longest = max((text_width(word, FONT) for word in block.text.split()), default=0)
        natural = min(190, max(110, text_width(block.text, FONT) * 0.62 + 30))
        block.w = snap(max(natural, longest + 24, 30 * degree(block) + 20) + 9, 20)
        block.lines = wrap(block.text, FONT, block.w - 16, 4)
        block.h = snap(max(60, len(block.lines) * FONT * 1.2 + 24) + 9, 20)

    normal = [r for r in rows if not r[0].bus]
    total_w = max(sum(b.w for b in r) + GAP_X * (len(r) - 1) for r in normal)
    total_w = snap(max(total_w, 420), 20)

    ext_top = any(_side_hint(e) == "top" for e in externals)
    y = 40 if ext_top else 0
    for i, row in enumerate(rows):
        if row[0].bus:
            bus = row[0]
            bus.x, bus.y, bus.w, bus.h = 0, y, total_w, BUS_H
            y += BUS_H + (40 if i + 1 < len(rows) else 0)
            continue
        height = max(b.h for b in row)
        free = total_w - GAP_X * (len(row) - 1)
        weight = sum(b.w for b in row)
        x = 0
        for j, block in enumerate(row):
            width = snap(free * block.w / weight, 20) if j < len(row) - 1 else total_w - x
            block.x, block.y, block.w, block.h = x, y, width, height
            block.lines = wrap(block.text, FONT, width - 16, 4)
            x += width + GAP_X
        following = rows[i + 1] if i + 1 < len(rows) else None
        busiest = sum(degree(b) for b in row)
        y += height + (40 if following and following[0].bus else max(GAP_Y, 30 + 8 * busiest) // 10 * 10)

    bottom = max(b.y + b.h for b in blocks.values())
    router = Router(-60, 0, total_w + 60, bottom + 40)
    for block in blocks.values():
        if not block.spec.get("spacer"):
            router.block(block.x, block.y, block.w, block.h)

    ports: dict = {}  # (block key, side) -> offsets already used

    def port(block, side, toward):
        used = ports.setdefault((block.key, side), [])
        horizontal = side in (UP, DOWN)
        start, size = (block.x, block.w) if horizontal else (block.y, block.h)
        low, high = start + 10, start + size - 10
        want = snap(min(high, max(low, toward)))
        for step in range(0, int(size // 10) + 1):
            for candidate in (want + 20 * step, want - 20 * step):
                if low <= candidate <= high and all(abs(candidate - u) >= 20 for u in used):
                    used.append(candidate)
                    return _point(block, side, candidate)
        used.append(want)
        return _point(block, side, want)

    ink_wire = "white"
    labels = []

    # blocks next to a bus are wired to it
    linked_to_bus = {(_find(blocks, l.get("from")), _find(blocks, l.get("to"))) for l in links}
    bus_jobs = []
    for i, row in enumerate(rows):
        if not row[0].bus:
            continue
        bus = row[0]
        for j, side in ((i - 1, DOWN), (i + 1, UP)):
            if not (0 <= j < len(rows)) or rows[j][0].bus:
                continue
            for block in rows[j]:
                if block.spec.get("spacer") or block.spec.get("bus") is False:
                    continue
                if (block, bus) in linked_to_bus or (bus, block) in linked_to_bus:
                    continue
                bus_jobs.append((block, bus, side))
    for block, bus, side in bus_jobs:
        a = port(block, side, block.x + block.w / 2)
        b = (a[0], bus.y if side == DOWN else bus.y + bus.h)
        pts = router.route(a, side, b, UP if side == DOWN else DOWN, bus.key)
        sheet.path(pts, color(bus.spec.get("color"), "yellow"), 2.6)
        both = block.spec.get("dir", "both")
        if both in ("both", "out"):
            sheet.arrowhead(pts[-2], pts[-1], color(bus.spec.get("color"), "yellow"), 9)
        if both in ("both", "in"):
            sheet.arrowhead(pts[1], pts[0], color(bus.spec.get("color"), "yellow"), 9)

    def span(link):
        a, b = _find(blocks, link.get("from")), _find(blocks, link.get("to"))
        return abs(a.x - b.x) + abs(a.y - b.y) if a and b else 0

    for number, link in enumerate(sorted(links, key=span)):
        a, b = _find(blocks, link.get("from")), _find(blocks, link.get("to"))
        if a is None or b is None or a is b:
            notes.append(f"Unknown link {link.get('from')!r} -> {link.get('to')!r} was skipped.")
            continue
        if a.y + a.h <= b.y:
            side_a, side_b = DOWN, UP
        elif b.y + b.h <= a.y:
            side_a, side_b = UP, DOWN
        else:
            side_a, side_b = (RIGHT, LEFT) if a.x < b.x else (LEFT, RIGHT)
        aim_a = (b.x + b.w / 2) if side_a in (UP, DOWN) else (b.y + b.h / 2)
        if b.bus:
            aim_a = a.x + a.w / 2
        start = port(a, side_a, aim_a)
        aim_b = start[0] if side_b in (UP, DOWN) else start[1]
        end = port(b, side_b, aim_b)
        ink = color(link.get("color"), ink_wire)
        pts = router.route(start, side_a, end, side_b, f"link{number}")
        sheet.path(pts, ink, 2.2, bool(link.get("dashed")))
        sheet.arrowhead(pts[-2], pts[-1], ink, 10)
        if link.get("both") or link.get("dir") == "both":
            sheet.arrowhead(pts[1], pts[0], ink, 10)
        label = text_of(first(link, "label", "text"), 24)
        if label:
            labels.append((pts, label, ink))

    for number, block in enumerate(blocks.values()):
        if block.spec.get("spacer"):
            continue
        ink = color(block.spec.get("color"), "yellow" if block.bus else ("blue", "green", "pink", "orange")[number % 4])
        sheet.rect(block.x, block.y, block.w, block.h, ink, 2.6, bool(block.spec.get("dashed")), reserve=True)
        if block.bus:
            # bus caption goes where no connector crosses it
            sheet.text(block.x + block.w / 2, block.y + block.h / 2, block.text, 17, ink, halo=True)
        else:
            sheet.block(block.x + block.w / 2, block.y + block.h / 2, block.lines, FONT, "white")

    for index, item in enumerate(externals):
        block = _find(blocks, first(item, "to", "from", "block", "of"))
        text = text_of(first(item, "text", "label", "name"), 30)
        if block is None or not text:
            notes.append("An external signal had no matching block or text.")
            continue
        side = _open_side(block, blocks, _side_hint(item))
        if side is None:
            notes.append(f"No free side for external signal '{text}'.")
            continue
        used = ports.get((block.key, side), [])
        aim = (block.x + block.w / 2) if side in (UP, DOWN) else (block.y + block.h / 2)
        if used:
            aim = max(used) + 30
        anchor = port(block, side, aim)
        dx, dy = {UP: (0, -40), DOWN: (0, 40), LEFT: (-40, 0), RIGHT: (40, 0)}[side]
        far = (anchor[0] + dx, anchor[1] + dy)
        direction = str(item.get("dir", "in")).lower()
        sheet.line(*far, *anchor, "green", 2.2)
        if direction in ("in", "both"):
            sheet.arrowhead(far, anchor, "green", 9)
        if direction in ("out", "both"):
            sheet.arrowhead(anchor, far, "green", 9)
        if side in (LEFT, RIGHT):
            sheet.block(far[0] + (-6 if side == LEFT else 6), far[1], wrap(text, 14, 100, 3), 14, "green",
                        "end" if side == LEFT else "start")
        else:
            neighbours = sum(1 for e in externals if _find(blocks, first(e, "to", "from", "block", "of")) is block)
            lines = wrap(text, 14, block.w / max(1, neighbours) + 20, 2)
            sheet.block(far[0], far[1] + (-12 if side == UP else 12), lines, 14, "green")

    for pts, label, ink in labels:
        sheet.path_label(pts, label, 14, "yellow")
    return notes


def _point(block, side, along):
    if side == UP:
        return (int(along), block.y)
    if side == DOWN:
        return (int(along), block.y + block.h)
    if side == LEFT:
        return (block.x, int(along))
    return (block.x + block.w, int(along))


def _side_hint(item):
    return {"top": "top", "up": "top", "bottom": "bottom", "down": "bottom",
            "left": "left", "right": "right"}.get(str(item.get("side", "")).lower())


def _open_side(block, blocks, hint):
    """A side of the block with nothing between it and the edge of the drawing."""
    def free(side):
        for other in blocks.values():
            if other is block or other.spec.get("spacer"):
                continue
            across_x = other.x < block.x + block.w - 4 and block.x + 4 < other.x + other.w
            across_y = other.y < block.y + block.h - 4 and block.y + 4 < other.y + other.h
            if (side == UP and across_x and other.y < block.y) or (side == DOWN and across_x and other.y > block.y):
                return False
            if (side == LEFT and across_y and other.x < block.x) or (side == RIGHT and across_y and other.x > block.x):
                return False
        return True

    order = [LEFT, RIGHT, UP, DOWN]
    if hint:
        wanted = {"top": UP, "bottom": DOWN, "left": LEFT, "right": RIGHT}[hint]
        order.remove(wanted)
        order.insert(0, wanted)
    return next((side for side in order if free(side)), None)
