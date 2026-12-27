"""Flowcharts, state machines, hierarchies and any other node-and-edge picture."""
from __future__ import annotations

from .canvas import Sheet, color, text_width, wrap
from .common import DiagramError, as_list, first, snap, text_of
from .routing import DOWN, LEFT, RIGHT, UP, Router

MAX_NODES, MAX_EDGES, FONT = 40, 70, 17
_SHAPES = {"box": "box", "process": "box", "rect": "box", "decision": "diamond", "diamond": "diamond",
           "condition": "diamond", "terminator": "pill", "start": "pill", "end": "pill", "pill": "pill",
           "io": "io", "input": "io", "output": "io", "parallelogram": "io", "state": "circle",
           "circle": "circle", "final": "double", "accept": "double", "double": "double"}


class _Node:
    def __init__(self, key, text, shape, ink):
        self.key, self.text, self.shape, self.color = key, text, shape, ink
        self.x = self.y = 0
        lines = wrap(text, FONT, 150, 4)
        widest = max(text_width(l, FONT) for l in lines)
        high = len(lines) * FONT * 1.2
        if shape in ("circle", "double"):
            lines = wrap(text, FONT, 100, 4)
            widest = max(text_width(l, FONT) for l in lines)
            size = snap(max(70, widest + 22, len(lines) * FONT * 1.2 + 30) + 9, 20)
            self.w = self.h = size
        elif shape == "diamond":
            self.w = snap(max(140, widest * 1.55 + 40) + 9, 20)
            self.h = snap(max(80, high * 1.9 + 34) + 9, 20)
        else:
            self.w = snap(max(120, widest + (60 if shape == "io" else 34)) + 9, 20)
            self.h = snap(max(60, high + 24) + 9, 20)
        self.lines = lines

    def port(self, side, offset=0):
        cx, cy = self.x + self.w // 2, self.y + self.h // 2
        if side == UP:
            return (cx + offset, self.y)
        if side == DOWN:
            return (cx + offset, self.y + self.h)
        if side == LEFT:
            return (self.x, cy + offset)
        return (self.x + self.w, cy + offset)

    def surface(self, side, offset):
        """Where a wire entering at ``port`` actually meets the outline."""
        x, y = self.port(side, offset)
        cx, cy = self.x + self.w / 2, self.y + self.h / 2
        rx, ry = self.w / 2, self.h / 2
        if self.shape in ("circle", "double"):
            if side in (UP, DOWN):
                dy = ry * (1 - ((x - cx) / rx) ** 2) ** 0.5
                return (x, cy - dy if side == UP else cy + dy)
            dx = rx * (1 - ((y - cy) / ry) ** 2) ** 0.5
            return (cx - dx if side == LEFT else cx + dx, y)
        if self.shape == "io" and side in (LEFT, RIGHT):
            return (x + (10 if side == LEFT else -10), y)
        return (x, y)


def read(spec: dict):
    nodes: dict = {}

    def add(ref, **extra):
        if ref in nodes:
            return nodes[ref]
        if len(nodes) >= MAX_NODES:
            return None
        text = text_of(extra.get("text"), 80) or ref
        shape = _SHAPES.get(str(extra.get("shape", "")).lower(), default_shape)
        nodes[ref] = _Node(ref, text, shape, color(extra.get("color"), ""))
        return nodes[ref]

    default_shape = _SHAPES.get(str(spec.get("shape", "")).lower(), "box")
    if str(spec.get("kind", "")).lower().startswith("state"):
        default_shape = "circle"
    for item in as_list(first(spec, "nodes", "states", "steps"), MAX_NODES):
        if isinstance(item, dict):
            key = text_of(first(item, "id", "name", "text", "label"), 40)
            if key:
                add(key, text=first(item, "text", "label", "name", default=key),
                    shape=first(item, "shape", "type", default=""), color=item.get("color"))
        else:
            key = text_of(item, 40)
            if key:
                add(key)
    edges = []
    for item in as_list(first(spec, "edges", "links", "transitions", "connections"), MAX_EDGES):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            item = {"from": item[0], "to": item[1], "label": item[2] if len(item) > 2 else ""}
        if not isinstance(item, dict):
            continue
        a = text_of(first(item, "from", "source"), 40)
        b = text_of(first(item, "to", "target"), 40)
        if a and b and add(a) and add(b):
            edges.append((a, b, text_of(first(item, "label", "text", "on", "input"), 28), bool(item.get("dashed"))))
    for item in as_list(spec.get("nodes"), MAX_NODES):  # hierarchies may give parents instead of edges
        if isinstance(item, dict) and item.get("parent"):
            a = text_of(item["parent"], 40)
            b = text_of(first(item, "id", "name", "text", "label"), 40)
            if a in nodes and b in nodes:
                edges.append((a, b, "", False))
    if not nodes:
        raise DiagramError('A graph needs "nodes" or "edges".')
    return nodes, edges


def _rank(nodes, edges):
    """Longest-path layers, after turning the edges that close loops around."""
    out: dict = {k: [] for k in nodes}
    for i, (a, b, _, _) in enumerate(edges):
        if a != b:
            out[a].append((b, i))
    back, state = set(), {}
    order: list = []
    targets = {b for a, b, _, _ in edges if a != b}
    roots = [k for k in nodes if k not in targets] + list(nodes)
    for root in roots:
        if root in state:
            continue
        stack = [(root, iter(out[root]))]
        state[root] = 1
        while stack:
            key, it = stack[-1]
            step = next(it, None)
            if step is None:
                state[key] = 2
                order.append(key)
                stack.pop()
                continue
            nxt, i = step
            if state.get(nxt) == 1:
                back.add(i)
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(out[nxt])))
    level = {k: 0 for k in nodes}
    for key in reversed(order):
        for nxt, i in out[key]:
            if i not in back:
                level[nxt] = max(level[nxt], level[key] + 1)
    return level, back


def draw(spec: dict, sheet: Sheet) -> list[str]:
    direction = str(first(spec, "direction", "dir", default="")).upper()
    if direction:
        _draw(spec, sheet, direction in ("LR", "RIGHT", "HORIZONTAL"))
        return []
    # no direction asked for: keep whichever way up comes out larger on the board
    trials = []
    for across in (False, True):
        trial = Sheet()
        _draw(spec, trial, across)
        left, top, right, bottom = trial.bounds()
        scale = min(960 / max(right - left, 1), 550 / max(bottom - top, 1), 1.5)
        trials.append((scale * (1.08 if across == str(spec.get("kind", "")).startswith("state") else 1), across, trial))
    best = max(trials, key=lambda t: t[0])[2]
    sheet.items += best.items
    sheet.taken += best.taken
    return []


def _draw(spec: dict, sheet: Sheet, across: bool) -> None:
    nodes, edges = read(spec)
    level, back = _rank(nodes, edges)
    indegree: dict = {}
    for a, b, _, _ in edges:
        indegree[b] = indegree.get(b, 0) + 1
    tree = not back and all(n <= 1 for n in indegree.values()) and not any(e[2] for e in edges) \
        and not any(n.shape == "diamond" for n in nodes.values())
    layers = [[k for k in nodes if level[k] == n] for n in range(max(level.values()) + 1)]
    layers = [l for l in layers if l]

    near: dict = {k: [] for k in nodes}
    for a, b, _, _ in edges:
        if a != b:
            near[a].append(b)
            near[b].append(a)
    index = {k: i for layer in layers for i, k in enumerate(layer)}
    for sweep in range(6):  # order each layer to reduce crossings
        for layer in (layers if sweep % 2 == 0 else layers[::-1]):
            layer.sort(key=lambda k: (sum(index[n] - 0 for n in near[k]) / len(near[k])) if near[k] else index[k])
            for i, k in enumerate(layer):
                index[k] = i

    breadth = (lambda n: n.h) if across else (lambda n: n.w)
    depth = (lambda n: n.w) if across else (lambda n: n.h)
    gap = 50
    where: dict = {}
    for layer in layers:
        total = sum(breadth(nodes[k]) for k in layer) + gap * (len(layer) - 1)
        at = -total / 2
        for k in layer:
            where[k] = at + breadth(nodes[k]) / 2
            at += breadth(nodes[k]) + gap
    for sweep in range(8):  # pull connected nodes into line, keeping them apart
        for layer in (layers if sweep % 2 == 0 else layers[::-1]):
            want = [(sum(where[n] for n in near[k]) / len(near[k])) if near[k] else where[k] for k in layer]
            placed = []
            for k, w in zip(layer, want):
                low = -1e9 if not placed else placed[-1][1] + (breadth(nodes[placed[-1][0]]) + breadth(nodes[k])) / 2 + gap
                placed.append((k, max(w, low)))
            drift = sum(p - w for (_, p), w in zip(placed, want)) / len(placed)
            for k, p in placed:
                where[k] = p - drift

    offset = 0
    for number, layer in enumerate(layers):
        deep = max(depth(nodes[k]) for k in layer)
        for k in layer:
            node = nodes[k]
            a = snap(where[k] - breadth(node) / 2, 10)
            b = snap(offset + (deep - depth(node)) / 2)
            node.x, node.y = (b, a) if across else (a, b)
        leaving = [t for t in edges if t[0] in layer]
        room = 40 + 5 * len(leaving)
        if across:
            room = max(room, 30 + max((text_width(t[2], 14) for t in leaving), default=0))
        offset += deep + snap(min(room, 190))

    left = min(n.x for n in nodes.values())
    top = min(n.y for n in nodes.values())
    for n in nodes.values():
        n.x -= left
        n.y -= top
    right = max(n.x + n.w for n in nodes.values())
    bottom = max(n.y + n.h for n in nodes.values())
    router = Router(-40, -40, right + 40, bottom + 40)
    for n in nodes.values():
        router.block(n.x, n.y, n.w, n.h)

    forward = (RIGHT, LEFT) if across else (DOWN, UP)
    sides = []
    decided: dict = {}
    for i, (a, b, label, dashed) in enumerate(edges):
        u, v = nodes[a], nodes[b]
        if a == b:
            sides.append(None)
            continue
        if i in back or level[a] >= level[b]:
            if across:
                s = t = DOWN if (u.y + v.y) / 2 > bottom / 2 else UP
            else:
                s = t = LEFT if (u.x + v.x) / 2 + u.w / 2 < right / 2 else RIGHT
            if level[a] == level[b] and i not in back:
                s, t = (DOWN, UP) if across and u.y < v.y else (UP, DOWN) if across else \
                       (RIGHT, LEFT) if u.x < v.x else (LEFT, RIGHT)
        else:
            s, t = forward
            if u.shape == "diamond":  # later branches leave from the sides of a decision
                used = decided.setdefault(a, set())
                lateral = (v.y + v.h / 2 - u.y - u.h / 2) if across else (v.x + v.w / 2 - u.x - u.w / 2)
                options = [s]
                low, high = (UP, DOWN) if across else (LEFT, RIGHT)
                options = [low, s, high] if lateral < -20 else [high, s, low] if lateral > 20 else [s, high, low]
                s = next((o for o in options if o not in used), s)
                used.add(s)
        sides.append((s, t))

    # spread the wires that share a side of a node
    groups: dict = {}
    for i, pair in enumerate(sides):
        if pair:
            a, b = edges[i][0], edges[i][1]
            groups.setdefault((a, pair[0]), []).append((i, 0, b))
            groups.setdefault((b, pair[1]), []).append((i, 1, a))
    offsets: dict = {}
    for (key, side), members in groups.items():
        node = nodes[key]
        axis_y = side in (LEFT, RIGHT)
        members.sort(key=lambda m: (nodes[m[2]].y if axis_y else nodes[m[2]].x, m[1]))
        size = node.h if axis_y else node.w
        if node.shape == "diamond":
            spread = [0] * len(members)
        else:
            step = 20 if len(members) * 20 < size - 10 else 10
            spread = [snap((j - (len(members) - 1) / 2) * step) for j in range(len(members))]
            limit = snap(size / 2) - 10
            spread = [max(-limit, min(limit, o)) for o in spread]
        for (i, end, _), o in zip(members, spread):
            offsets[(i, end)] = 0 if tree else o

    labels = []
    order = sorted(range(len(edges)), key=lambda i: (i in back, abs(level[edges[i][0]] - level[edges[i][1]])))
    for i in order:
        a, b, label, dashed = edges[i]
        u, v = nodes[a], nodes[b]
        ink = "orange" if i in back else "white"
        if sides[i] is None:  # self loop, on whichever of top or bottom is free
            below = any(key == a and side == UP for key, side in groups)
            sign = 1 if below else -1
            x, y = u.x + u.w / 2, u.y + (u.h if below else 0)
            pts = [(x - 16, y - 3 * sign), (x - 28, y + 32 * sign), (x + 28, y + 32 * sign), (x + 16, y - 3 * sign)]
            sheet.path(pts, ink, 2.0)
            sheet.arrowhead(pts[-2], pts[-1], ink, 9)
            if label:
                sheet.text(x, y + 44 * sign, label, 14, "yellow", halo=True)
            continue
        s, t = sides[i]
        so, to = offsets[(i, 0)], offsets[(i, 1)]
        net = f"from:{a}" if tree else f"e{i}" if label else f"into:{b}:{t}"
        pts = router.route(u.port(s, so), s, v.port(t, to), t, net)
        pts = [u.surface(s, so)] + pts + [v.surface(t, to)]
        if not dashed and ink == "white" and label.lower() in ("yes", "no"):
            ink = "green" if label.lower() == "yes" else "pink"
        sheet.path(pts, ink, 2.2, dashed)
        sheet.arrowhead(pts[-2] if pts[-2] != pts[-1] else pts[-3], pts[-1], ink, 10)
        if label:
            labels.append((pts, label, u.shape == "diamond"))

    for key, n in nodes.items():
        cx, cy = n.x + n.w / 2, n.y + n.h / 2
        n.color = n.color or ("orange" if n.shape == "io" else ("blue", "green", "yellow", "pink", "orange")[level[key] % 5])
        if n.shape == "diamond":
            sheet.path([(cx, n.y), (n.x + n.w, cy), (cx, n.y + n.h), (n.x, cy), (cx, n.y)], "pink", 2.6, tint=True)
        elif n.shape in ("circle", "double"):
            sheet.ellipse(cx, cy, n.w / 2, n.h / 2, n.color, 2.6, tint=True)
            if n.shape == "double":
                sheet.ellipse(cx, cy, n.w / 2 - 6, n.h / 2 - 6, n.color, 2.0)
        elif n.shape == "pill":
            r = n.h / 2
            sheet.line(n.x + r, n.y, n.x + n.w - r, n.y, "green", 2.6)
            sheet.line(n.x + r, n.y + n.h, n.x + n.w - r, n.y + n.h, "green", 2.6)
            sheet.ellipse(n.x + r, cy, r, r, "green", 2.6, start=90, end=270)
            sheet.ellipse(n.x + n.w - r, cy, r, r, "green", 2.6, start=-90, end=90)
        elif n.shape == "io":
            sheet.path([(n.x + 20, n.y), (n.x + n.w, n.y), (n.x + n.w - 20, n.y + n.h), (n.x, n.y + n.h),
                        (n.x + 20, n.y)], n.color, 2.6, tint=True)
        else:
            sheet.rect(n.x, n.y, n.w, n.h, n.color, 2.6)
        sheet.taken.append((n.x, n.y, n.x + n.w, n.y + n.h))
        sheet.block(cx, cy, n.lines, FONT, "white")
    if tree:
        for net in router.edges:
            for x, y in router.junctions(net):
                sheet.dot(x, y, 3.5)
    for pts, label, early in labels:
        sheet.path_label(pts, label, 14, "yellow", near_start=early)
