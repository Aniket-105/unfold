"""Logic circuits from boolean expressions or gate lists, with optional truth table and signal values."""
from __future__ import annotations

import itertools
import re

from .canvas import Sheet, color, text_width
from .common import DiagramError, as_list, first, snap, text_of
from .routing import LEFT, RIGHT, Router

GATES = ("AND", "OR", "NOT", "NAND", "NOR", "XOR", "XNOR", "BUF")
MAX_GATES, MAX_INPUTS = 40, 16
_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[01]|[~!\u00ac'&*.\u00b7\u2227|+\u2228^\u2295(),]|\u2019)")


def tokenize(expression: str) -> list[str]:
    tokens, pos = [], 0
    expression = expression.strip()
    while pos < len(expression):
        match = _TOKEN.match(expression, pos)
        if not match:
            raise DiagramError(f"Cannot read '{expression[pos:pos + 8]}' in a logic expression.")
        word = match.group(1)
        # textbook shorthand: ABC means A.B.C (names such as CLK, EN or Cin are left alone)
        if re.fullmatch(r"[ABCDWXYZ]{2,5}", word) and len(set(word)) == len(word):
            tokens.extend(word)
        else:
            tokens.append(word)
        pos = match.end()
    return tokens


class _Parser:
    """OR < XOR < AND (also implied by a space) < NOT."""

    def __init__(self, expression: str):
        self.tokens = tokenize(expression)
        self.pos = 0
        self.depth = 0

    def peek(self) -> str:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.pos += 1
        return token

    def parse(self):
        node = self.level(0)
        if self.peek():
            raise DiagramError(f"Unexpected '{self.peek()}' in a logic expression.")
        return node

    LEVELS = ((("|", "+", "\u2228"), "OR", "NOR"), (("^", "\u2295"), "XOR", "XNOR"),
              (("&", "*", ".", "\u00b7", "\u2227"), "AND", "NAND"))

    def level(self, i: int):
        if i == 3:
            return self.unary()
        symbols, name, negated = self.LEVELS[i]
        node = self.level(i + 1)
        chained = False
        while True:
            token = self.peek()
            upper = token.upper()
            implied = i == 2 and (token == "(" or upper == "NOT" or token in ("~", "!", "\u00ac")
                                  or (re.match(r"[A-Za-z_01]", token) is not None
                                      and upper not in ("OR", "NOR", "XOR", "XNOR", "AND", "NAND")))
            if token in symbols or upper == name:
                self.take()
                kind = name
            elif upper == negated:
                self.take()
                kind = negated
            elif implied:
                kind = name
            else:
                return node
            right = self.level(i + 1)
            if kind == name and chained and node[0] == name:
                node = (name, node[1] + (right,))  # A&B&C is one three-input gate
            else:
                node = (kind, (node, right))
            chained = True

    def unary(self):
        self.depth += 1
        if self.depth > 60:
            raise DiagramError("That logic expression is nested too deeply.")
        token = self.take()
        upper = token.upper()
        if token in ("~", "!", "\u00ac") or (upper == "NOT" and self.peek()):
            node = _negate(self.unary())
        elif upper in GATES and self.peek() == "(":
            self.take()
            args = [self.level(0)]
            while self.peek() == ",":
                self.take()
                args.append(self.level(0))
            self._close()
            if upper in ("NOT", "BUF"):
                node = _negate(args[0]) if upper == "NOT" else ("BUF", (args[0],))
            else:
                node = (upper, tuple(args)) if len(args) > 1 else args[0]
        elif token == "(":
            node = self.level(0)
            self._close()
            node = ("GROUP", (node,))
        elif token in ("0", "1"):
            node = ("CONST", token)
        elif re.match(r"[A-Za-z_]", token):
            node = ("VAR", token)
        else:
            raise DiagramError("A logic expression is incomplete.")
        while self.peek() in ("'", "\u2019"):
            self.take()
            node = _negate(node)
        self.depth -= 1
        return node

    def _close(self):
        if self.take() != ")":
            raise DiagramError("A bracket is not closed in a logic expression.")


def _negate(node):
    while node[0] == "GROUP":
        node = node[1][0]
    merged = {"AND": "NAND", "OR": "NOR", "XOR": "XNOR", "NAND": "AND", "NOR": "OR", "XNOR": "XOR"}
    if node[0] in merged:
        return (merged[node[0]], node[1])
    return ("NOT", (node,))


def parse(expression: str):
    def strip(node):
        if node[0] == "GROUP":
            return strip(node[1][0])
        if node[0] in ("VAR", "CONST"):
            return node
        return (node[0], tuple(strip(a) for a in node[1]))

    return strip(_Parser(expression).parse())


def evaluate(kind: str, values: list[int]) -> int:
    if kind in ("AND", "NAND"):
        out = int(all(values))
    elif kind in ("OR", "NOR"):
        out = int(any(values))
    elif kind in ("XOR", "XNOR"):
        out = sum(values) % 2
    else:
        out = values[0] if values else 0
    return 1 - out if kind in ("NAND", "NOR", "XNOR", "NOT") else out


def build_netlist(spec: dict):
    """Return (inputs, gates{id: (type, [sources], label)}, outputs[(name, source)])."""
    inputs: list[str] = []
    gates: dict = {}
    outputs: list = []
    shared: dict = {}

    def use_input(name):
        if name not in inputs:
            if len(inputs) >= MAX_INPUTS:
                raise DiagramError("Too many logic inputs (16 at most).")
            inputs.append(name)
        return name

    def add(node):
        if node[0] == "VAR":
            return use_input(node[1])
        if node[0] == "CONST":
            return use_input(node[1])
        if node not in shared:  # a repeated sub-expression reuses the same gate
            if len(gates) >= MAX_GATES:
                raise DiagramError("Too many gates (40 at most); split the circuit.")
            sources = [add(a) for a in node[1]]
            shared[node] = f"#{len(gates)}"
            gates[shared[node]] = (node[0], sources, "")
        return shared[node]

    listed = as_list(first(spec, "gates"), MAX_GATES)
    if listed:
        known = {text_of(first(g, "id", "name", "output"), 16) for g in listed if isinstance(g, dict)}
        for gate in listed:
            if not isinstance(gate, dict):
                continue
            key = text_of(first(gate, "id", "name", "output"), 16)
            kind = text_of(first(gate, "type", "gate", "kind", default="AND"), 12).upper()
            sources = [text_of(s, 16) for s in as_list(first(gate, "inputs", "in", "from"), 8)]
            sources = [s for s in sources if s]
            if not key or not sources:
                continue
            gates[key] = (kind, sources, text_of(gate.get("label"), 12))
        for kind, sources, _ in list(gates.values()):
            for source in sources:
                if source not in known:
                    use_input(source)
        wanted = first(spec, "outputs", "output", default=list(gates)[-1:])
        items = wanted.items() if isinstance(wanted, dict) else [(None, w) for w in as_list(wanted, 8)]
        for name, ref in items:
            if isinstance(ref, dict):
                name, ref = ref.get("name", name), first(ref, "from", "source", "id")
            ref = text_of(ref, 16)
            if ref in gates or ref in inputs:
                outputs.append((text_of(name or ref, 16), ref))
    else:
        wanted = first(spec, "outputs", "expressions", "expression", "expr", "output")
        if isinstance(wanted, str):
            wanted = [p for p in re.split(r"[;\n]|,(?![^()]*\))", wanted) if p.strip()]
        if isinstance(wanted, dict):
            items = list(wanted.items())
        else:
            items = []
            for i, entry in enumerate(as_list(wanted, 8)):
                if isinstance(entry, dict):
                    items.append((first(entry, "name", default=f"Y{i + 1}"), first(entry, "expr", "expression")))
                else:
                    name, eq, body = str(entry).partition("=")
                    items.append((name.strip(), body) if eq else (None, name))
        for i, (name, body) in enumerate(items[:8]):
            if not body:
                continue
            label = text_of(name, 16) or ("Y" if len(items) == 1 else f"Y{i + 1}")
            outputs.append((label, add(parse(str(body)[:300]))))
    if not outputs or (not gates and not inputs):
        raise DiagramError('A logic diagram needs "outputs", for example {"Y": "A & B | ~C"}, or a "gates" list.')
    return inputs, gates, outputs


def simulate(inputs, gates, assignment: dict) -> dict:
    """Signal values; iterates so that latches with feedback settle where they can."""
    values = {name: (1 if name == "1" else 0 if name == "0" else int(bool(assignment.get(name, 0))))
              for name in inputs}
    for key in gates:
        values[key] = int(bool(assignment.get(key, 0)))
    for _ in range(len(gates) + 2):
        changed = False
        for key, (kind, sources, _) in gates.items():
            if kind in GATES:
                out = evaluate(kind, [values[s] for s in sources])
                changed |= out != values[key]
                values[key] = out
        if not changed:
            break
    return values


def _levels(inputs, gates):
    level = {name: 0 for name in inputs}
    visiting: set = set()

    def depth(key):
        if key in level:
            return level[key]
        visiting.add(key)
        deepest = 0
        for source in gates[key][1]:
            if source not in visiting:  # ignore feedback edges when ranking
                deepest = max(deepest, depth(source))
        visiting.discard(key)
        level[key] = deepest + 1
        return level[key]

    for key in gates:
        depth(key)
    return level


def _draw_gate(sheet, kind, x, y, h, c):
    """Body spans x..x+60; the output leaves from (x+60, y+h/2)."""
    mid = y + h / 2
    bubble = kind in ("NAND", "NOR", "XNOR", "NOT")
    end = x + (50 if bubble else 60)
    if kind in ("AND", "NAND"):
        r = (end - x) / 2
        sheet.path([(x + r, y), (x, y), (x, y + h), (x + r, y + h)], c)
        sheet.ellipse(x + r, mid, r, h / 2, c, start=-90, end=90)
    elif kind in ("OR", "NOR", "XOR", "XNOR"):
        top = [(x + (end - x) * t, y + (h / 2) * t * t) for t in (i / 10 for i in range(11))]
        bottom = [(px, 2 * mid - py) for px, py in top]
        back = [(x + 12 * (1 - (2 * i / 10 - 1) ** 2), y + h * i / 10) for i in range(11)]
        sheet.path(top, c)
        sheet.path(bottom, c)
        sheet.path(back, c)
        if kind in ("XOR", "XNOR"):
            sheet.path([(px - 8, py) for px, py in back], c)
    else:
        sheet.path([(x, mid - 18), (end, mid), (x, mid + 18), (x, mid - 18)], c)
    if bubble:
        sheet.ellipse(x + 55, mid, 5, 5, c)


def _pin_offset(kind, index, count, h):
    """(y offset, extra stub length) of an input pin."""
    offset = h / 2 if count == 1 else 10 + 20 * index
    stub = 0.0
    if kind in ("OR", "NOR", "XOR", "XNOR"):
        t = offset / h
        stub = 12 * (1 - (2 * t - 1) ** 2) - (8 if kind in ("XOR", "XNOR") else 0)
    return offset, stub


def draw(spec: dict, sheet: Sheet) -> list[str]:
    inputs, gates, outputs = build_netlist(spec)
    notes: list[str] = []
    level = _levels(inputs, gates)
    depth = max(level.values(), default=0)

    sizes = {}
    for key, (kind, sources, label) in gates.items():
        if kind in GATES:
            sizes[key] = (60, max(40, 20 * len(sources)))
        else:  # flip-flops, multiplexers, adders... drawn as a labelled block
            sizes[key] = (max(80, snap(text_width(label or kind, 16) + 40)), max(60, 20 * len(sources) + 20))

    # vertical order: inputs as listed, each gate near the average of what feeds it
    centre = {name: i * 50 + 20 for i, name in enumerate(inputs)}
    columns = [[k for k in gates if level[k] == n] for n in range(1, depth + 1)]
    pos = {}
    for column in columns:
        wanted = []
        for key in column:
            feeding = [centre[s] for s in gates[key][1] if s in centre]
            wanted.append((sum(feeding) / len(feeding) if feeding else 0, key))
        floor = -40
        for want, key in sorted(wanted, key=lambda p: p[0]):
            h = sizes[key][1]
            y = max(floor, 10 * round((want - h / 2) / 10))
            pos[key] = y
            centre[key] = y + h / 2
            floor = y + h + 30

    name_w = snap(max((text_width(n, 20) for n in inputs), default=20) + 20)
    x = name_w + 40
    col_x = {}
    for n, column in enumerate(columns, 1):
        fan = sum(len(gates[k][1]) for k in column)
        x += min(140, 20 + fan * 8) if n > 1 else min(140, 10 + fan * 8)
        col_x[n] = snap(x)
        x = col_x[n] + max((sizes[k][0] for k in column), default=60) + 40
    out_x = snap(x + 30)

    router = Router(0, -40, out_x, max([centre[k] for k in centre] + [0]) + 100)
    for key in gates:
        w, h = sizes[key]
        router.block(col_x[level[key]], pos[key], w, h)
    source_port = {}
    for name in inputs:
        y = int(centre[name])
        source_port[name] = (name_w, y)
        router.block(0, y - 10, name_w - 10, 20)
    for key in gates:
        w, h = sizes[key]
        source_port[key] = (col_x[level[key]] + w, pos[key] + h // 2)

    assignment = first(spec, "values", "inputs_values", "simulate")
    signals = simulate(inputs, gates, assignment) if isinstance(assignment, dict) else None
    inks = {"AND": "blue", "NAND": "blue", "OR": "green", "NOR": "green", "XOR": "pink", "XNOR": "pink"}

    jobs = []
    for key, (kind, sources, _) in gates.items():
        w, h = sizes[key]
        for i, source in enumerate(sources):
            offset, stub = _pin_offset(kind, i, len(sources), h) if kind in GATES else (20 + 20 * i, 0)
            jobs.append((source, (col_x[level[key]], int(pos[key] + offset)), stub))
    for i, (name, source) in enumerate(outputs):
        y = source_port[source][1]
        while any(abs(y - p[1]) < 30 for _, p, _ in jobs if p[0] == out_x):
            y += 30
        jobs.append((source, (out_x, y), 0))

    for source, target, stub in sorted(jobs, key=lambda j: abs(j[1][0] - source_port[j[0]][0])):
        if source not in source_port:
            continue
        pts = router.route(source_port[source], RIGHT, target, LEFT, source)
        ink_now = "white" if signals is None else ("green" if signals[source] else "pink")
        sheet.path(pts, ink_now, 2.0)
        if stub > 0.5:
            sheet.line(target[0], target[1], target[0] + stub, target[1], ink_now, 2.0)
    for net in router.edges:
        for jx, jy in router.junctions(net):
            sheet.dot(jx, jy, 3.6, "white" if signals is None else ("green" if signals[net] else "pink"))

    for name in inputs:
        y = source_port[name][1]
        shown = name if signals is None else f"{name}={signals[name]}"
        sheet.text(name_w - 10, y, shown, 20, "yellow", "end")
        sheet.dot(name_w, y, 3.2, "yellow")
    for key, (kind, sources, label) in gates.items():
        w, h = sizes[key]
        gx, gy = col_x[level[key]], pos[key]
        ink = color(spec.get("color"), inks.get(kind, "orange"))
        if kind in GATES:
            _draw_gate(sheet, kind, gx, gy, h, ink)
            sheet.taken.append((gx, gy, gx + w, gy + h))
            if label:
                sheet.text(gx + 30, gy - 9, label, 13, "yellow", halo=True)
            if kind not in ("NOT", "BUF"):  # the triangle speaks for itself
                sheet.text(gx + (26 if kind.endswith("AND") else 29), gy + h / 2, kind, 10 if len(kind) > 3 else 11, ink)
        else:
            sheet.rect(gx, gy, w, h, ink, reserve=True)
            sheet.text(gx + w / 2, gy + h / 2, label or kind, 16, ink)
    for (name, source), (_, target, _) in zip(outputs, jobs[-len(outputs):]):
        sheet.dot(target[0], target[1], 3.2, "yellow")
        shown = name if signals is None else f"{name}={signals[source]}"
        sheet.text(target[0] + 10, target[1], shown, 20, "yellow", "start")

    if spec.get("table") or spec.get("truth_table"):
        notes += _truth_table(sheet, inputs, gates, outputs, signals)
    return notes


def _truth_table(sheet, inputs, gates, outputs, signals) -> list[str]:
    variables = [n for n in inputs if n not in ("0", "1")]
    feedback = _has_cycle(gates)
    if len(variables) > 4 or feedback or any(g[0] not in GATES for g in gates.values()):
        return ["A truth table is only drawn for combinational circuits with up to 4 inputs."]
    heads = variables + [name for name, _ in outputs]
    widths = [max(34, text_width(h, 17) + 16) for h in heads]
    left = sheet.bounds()[2] + 50
    top, row_h = sheet.bounds()[1] + 10, 24
    total, rows = sum(widths), 2 ** len(variables)
    x = left
    for i, (head, w) in enumerate(zip(heads, widths)):
        sheet.text(x + w / 2, top, head, 17, "yellow" if i < len(variables) else "green")
        x += w
    sheet.line(left, top + 14, left + total, top + 14)
    split = left + sum(widths[: len(variables)])
    sheet.line(split, top - 12, split, top + 14 + rows * row_h + 4)
    for r, combo in enumerate(itertools.product((0, 1), repeat=len(variables))):
        values = simulate(inputs, gates, dict(zip(variables, combo)))
        cells = list(combo) + [values[source] for _, source in outputs]
        y = top + 28 + r * row_h
        current = signals is not None and all(signals[v] == b for v, b in zip(variables, combo))
        if current:
            sheet.rect(left - 4, y - 11, total + 8, 22, "orange", 1.8)
        x = left
        for value, w in zip(cells, widths):
            sheet.text(x + w / 2, y, value, 16)
            x += w
    return []


def _has_cycle(gates) -> bool:
    state: dict = {}

    def visit(key):
        if state.get(key) == 1:
            return True
        if state.get(key) == 2 or key not in gates:
            return False
        state[key] = 1
        found = any(visit(s) for s in gates[key][1])
        state[key] = 2
        return found

    return any(visit(k) for k in gates)
