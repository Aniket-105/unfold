"""Electronics course pictures: timing waveforms, IC pinouts, register bits, memory maps, tables, K-maps."""
from __future__ import annotations

import itertools
import re

from .canvas import Sheet, color, text_width, wrap
from .common import DiagramError, as_list, first, number, text_of
from .logic import parse, evaluate

PALETTE = ("blue", "green", "pink", "orange", "yellow", "white")


# -- timing ------------------------------------------------------------------
def timing(spec: dict, sheet: Sheet) -> list[str]:
    """``{"signals": [{"name": "CLK", "wave": "p......."}, {"name": "D", "wave": "x3.x", "data": ["A"]}]}``"""
    signals = []
    for item in as_list(first(spec, "signals", "signal", "waves"), 12):
        if not isinstance(item, dict):
            continue
        wave = item.get("wave", item.get("values"))
        if isinstance(wave, (list, tuple)):
            wave = "".join(text_of(v, 1) or "." for v in wave)
        wave = re.sub(r"\s", "", str(wave or ""))[:40]
        if wave:
            data = item.get("data", [])
            data = data.split() if isinstance(data, str) else [text_of(d, 20) for d in as_list(data, 20)]
            signals.append((text_of(first(item, "name", "label", default=""), 24), wave, data,
                            color(item.get("color"), "")))
    if not signals:
        raise DiagramError('A timing diagram needs "signals" with "wave" strings such as "p...." or "0.1.0".')
    ticks = max(len(w) for _, w, _, _ in signals)
    cell = max(30, min(80, 840 / ticks))
    left = max(text_width(n, 19) for n, _, _, _ in signals) + 18
    row, high, slant = 54, 30, min(7.0, cell / 6)
    bottom = row * len(signals)
    marks = [text_of(m, 10) for m in as_list(first(spec, "marks", "states", "ticks"), 40)]
    for t in range(ticks + 1):
        sheet.line(left + t * cell, -4, left + t * cell, bottom - 12, "blue", 0.7, True)
    for t, mark in enumerate(marks[:ticks]):
        sheet.text(left + (t + 0.5) * cell, -18, mark, 15, "yellow")
    for r, (name, wave, data, ink) in enumerate(signals):
        ink = ink or ("yellow" if wave[0] in "pPnN" else PALETTE[r % 4])
        top = r * row
        low_y, high_y, mid = top + high, top, top + high / 2
        sheet.text(left - 12, mid, name, 19, ink, "end")
        segments: list = []  # [state, start tick, length]
        for t, ch in enumerate(wave):
            if ch in ".|" and segments:
                segments[-1][2] += 1
            else:
                segments.append([ch if ch not in ".|" else "x", t, 1])
        used, previous = 0, None
        for state, start, length in segments:
            x0, x1 = left + start * cell, left + (start + length) * cell
            if state in "pPnN":
                first_high = state in "pP"
                for k in range(length):
                    a = x0 + k * cell
                    one, two = (high_y, low_y) if first_high else (low_y, high_y)
                    sheet.path([(a, two), (a, one), (a + cell / 2, one), (a + cell / 2, two), (a + cell, two)], ink, 2.2)
                previous = low_y if first_high else high_y
            elif state in "01lLhH":
                y = high_y if state in "1hH" else low_y
                if previous is not None and previous != y:
                    sheet.path([(x0, previous), (x0 + slant, y), (x1, y)], ink, 2.2)
                else:
                    sheet.line(x0, y, x1, y, ink, 2.2)
                previous = y
            elif state in "zZ":
                sheet.path([(x0, previous if previous is not None else mid), (x0 + slant, mid), (x1, mid)], ink, 2.2)
                previous = mid
            else:  # bus value or unknown
                sheet.path([(x0, mid), (x0 + slant, high_y), (x1 - slant, high_y), (x1, mid)], ink, 2.2)
                sheet.path([(x0, mid), (x0 + slant, low_y), (x1 - slant, low_y), (x1, mid)], ink, 2.2)
                if state in "xX":
                    for k in range(int((x1 - x0) // 10)):
                        hx = x0 + slant + k * 10
                        if hx + 8 < x1 - slant:
                            sheet.line(hx, low_y - 2, hx + 8, high_y + 2, ink, 0.9)
                else:
                    value = data[used] if used < len(data) else ""
                    used += 1
                    size = 15
                    while size > 10 and text_width(value, size) > x1 - x0 - 8:
                        size -= 1
                    sheet.text((x0 + x1) / 2, mid, value, size, "white")
                previous = mid
        for t, ch in enumerate(wave):
            if ch == "|":
                sheet.line(left + (t + 0.5) * cell, -4, left + (t + 0.5) * cell, bottom - 12, "orange", 1.4, True)
    caption = text_of(first(spec, "caption", "note"), 90)
    if caption:
        sheet.text(left + ticks * cell / 2, bottom + 14, caption, 17, "white")
    return []


# -- pinout ------------------------------------------------------------------
def pinout(spec: dict, sheet: Sheet) -> list[str]:
    """``{"name": "555", "pins": ["GND", "TRIG", ...]}`` numbered anticlockwise from pin 1."""
    raw = first(spec, "pins")
    if isinstance(raw, dict):
        keys = sorted((k for k in raw if str(k).isdigit()), key=int)
        raw = [raw[k] for k in keys]
    pins = []
    for item in as_list(raw, 64):
        if isinstance(item, dict):
            pins.append((text_of(first(item, "name", "label", "text"), 24), color(item.get("color"), "")))
        else:
            pins.append((text_of(item, 24), ""))
    if not pins:
        left = [text_of(p, 24) for p in as_list(spec.get("left"), 32)]
        right = [text_of(p, 24) for p in as_list(spec.get("right"), 32)]
        pins = [(p, "") for p in left + right[::-1]]
    if len(pins) < 2:
        raise DiagramError('A pinout needs a "pins" list in pin-number order.')
    if len(pins) % 2:
        pins.append(("NC", ""))
    half = len(pins) // 2
    step, width = 26, 170
    height = half * step + 20
    sheet.rect(0, 0, width, height, "blue", 2.8)
    sheet.ellipse(width / 2, 0, 16, 13, "blue", 2.4, start=0, end=180)
    sheet.block(width / 2, height / 2, wrap(text_of(first(spec, "name", "chip", "title", default="IC"), 40), 24, width - 60, 4),
                24, "yellow")
    for i, (name, ink) in enumerate(pins):
        leftside = i < half
        row = i if leftside else len(pins) - 1 - i
        y = 20 + row * step
        x0, x1 = (-24, 0) if leftside else (width, width + 24)
        upper = name.upper()
        ink = ink or ("pink" if upper.startswith(("VCC", "VDD", "V+")) else "yellow" if upper.startswith(("GND", "VSS")) else "green" if leftside else "orange")
        sheet.rect(x0, y - 7, 24, 14, ink, 1.6)
        sheet.text(14 if leftside else width - 14, y, i + 1, 13, "white", "start" if leftside else "end")
        sheet.text(x0 - 8 if leftside else x1 + 8, y, name, 17, ink, "end" if leftside else "start")
    return []


# -- register bits -----------------------------------------------------------
def bits(spec: dict, sheet: Sheet) -> list[str]:
    """``{"registers": [{"name": "PSW", "address": "D0H", "bits": ["CY", ...], "notes": ["CY: carry"]}]}``"""
    registers = [r for r in as_list(first(spec, "registers", default=[spec]), 6) if isinstance(r, dict)]
    y, drawn = 0, 0
    width = 640
    for reg in registers:
        fields = []
        for item in as_list(first(reg, "bits", "fields"), 32):
            if isinstance(item, dict):
                span = int(max(1, min(32, number(first(item, "width", "bits", "size"), 1))))
                fields.append((text_of(first(item, "name", "label"), 18), span, color(item.get("color"), "")))
            else:
                fields.append((text_of(item, 18) or "-", 1, ""))
        if not fields:
            continue
        total = sum(f[1] for f in fields)
        cell = width / total
        name = text_of(first(reg, "name", "register", "title", default="Register"), 30)
        address = text_of(reg.get("address"), 20)
        sheet.text(0, y, name + (f"  (address {address})" if address else ""), 21, "yellow", "start")
        y += 36
        x, bit = 0.0, total - 1
        for index, (label, span, ink) in enumerate(fields):
            w = cell * span
            ink = ink or PALETTE[index % 4]
            sheet.rect(x, y, w, 44, ink, 2.4)
            sheet.text(x + w / 2, y - 10, f"D{bit}" if span == 1 else f"D{bit}\u2013D{bit - span + 1}", 12, "white")
            size = 18
            while size > 9 and text_width(label, size) > w - 6:
                size -= 1
            sheet.text(x + w / 2, y + 22, label, size, "white")
            x, bit = x + w, bit - span
        y += 58
        notes = [text_of(n, 80) for n in as_list(first(reg, "notes", "legend", "description"), 16)]
        columns = 2 if len(notes) > 3 and all(text_width(n, 15) < width / 2 - 10 for n in notes) else 1
        per = (len(notes) + columns - 1) // columns if notes else 0
        for i, note in enumerate(notes):
            sheet.text((i // per) * (width / 2 + 10), y + (i % per) * 21, note, 15, "white", "start")
        y += per * 21 + 22
        drawn += 1
    if not drawn:
        raise DiagramError('A register picture needs "bits" or "fields".')
    return []


# -- memory map --------------------------------------------------------------
def _address(value):
    match = re.fullmatch(r"\s*(?:0x)?([0-9A-Fa-f]+)\s*[Hh]?\s*", str(value or ""))
    return int(match.group(1), 16) if match else None


def memory(spec: dict, sheet: Sheet) -> list[str]:
    """``{"maps": [{"name": "Data RAM", "regions": [{"start": "00H", "end": "7FH", "text": "RAM"}]}]}``"""
    maps = [m for m in as_list(first(spec, "maps", default=[spec]), 4) if isinstance(m, dict)]
    x, drawn = 0, 0
    for block in maps:
        regions = [r for r in as_list(first(block, "regions", "sections", "areas"), 16) if isinstance(r, dict)]
        if not regions:
            continue
        starts = [_address(r.get("start")) for r in regions]
        if all(s is not None for s in starts):
            regions = [r for _, _, r in sorted(((-s, i, r) for i, (s, r) in enumerate(zip(starts, regions))))]
        width, gutter = 210, 70
        left = x + gutter
        sheet.text(left + width / 2, -24, text_of(first(block, "name", "title", default=""), 28), 20, "yellow")
        y = 0
        for i, region in enumerate(regions):
            lines = wrap(text_of(first(region, "text", "label", "name", default=""), 80), 17, width - 16, 3)
            note = text_of(region.get("note"), 60)
            high = max(48, len(lines) * 21 + (20 if note else 0) + 16)
            ink = color(region.get("color"), PALETTE[i % 4])
            sheet.rect(left, y, width, high, ink, 2.6)
            sheet.block(left + width / 2, y + high / 2 - (9 if note else 0), lines, 17, "white")
            if note:
                sheet.text(left + width / 2, y + high - 13, note[:36], 13, ink)
            start, end = text_of(region.get("start"), 10), text_of(region.get("end"), 10)
            if end:
                sheet.text(left - 8, y + 11, end, 14, "white", "end")
            if start:
                sheet.text(left - 8, y + high - 11, start, 14, "white", "end")
            y += high + 6
        x = left + width + 40
        drawn += 1
    if not drawn:
        raise DiagramError('A memory map needs "regions" with start, end and text.')
    return []


# -- table -------------------------------------------------------------------
def table(spec: dict, sheet: Sheet) -> list[str]:
    header = [text_of(c, 40) for c in as_list(first(spec, "header", "columns", "headers"), 8)]
    rows = []
    for row in as_list(first(spec, "rows", "data"), 24):
        if isinstance(row, dict):
            row = [row.get(h, "") for h in header] if header else list(row.values())
        rows.append([text_of(c, 70) for c in as_list(row, 8)])
    if not header and rows:
        header, rows = rows[0], rows[1:]
    if not header:
        raise DiagramError('A table needs "header" and "rows".')
    count = max([len(header)] + [len(r) for r in rows])
    grid = [r + [""] * (count - len(r)) for r in [header] + rows]
    widths = [min(280, max(60, max(text_width(r[i], 17) for r in grid) + 22)) for i in range(count)]
    y = 0
    for n, row in enumerate(grid):
        cells = [wrap(c, 17, w - 14, 3) for c, w in zip(row, widths)]
        high = max(len(c) for c in cells) * 21 + 12
        x = 0
        for lines, w in zip(cells, widths):
            sheet.rect(x, y, w, high, "yellow" if n == 0 else "blue", 2.0 if n == 0 else 1.4)
            sheet.block(x + w / 2, y + high / 2, lines, 17, "yellow" if n == 0 else "green" if widths.index(w) == 0 and x == 0 else "white")
            x += w
        y += high
    return []


# -- Karnaugh map ------------------------------------------------------------
def prime_implicants(n: int, ones: set, dontcare: set) -> list[tuple[int, int]]:
    """(value, mask) pairs; mask bits are the variables that were eliminated."""
    current = {(m, 0) for m in ones | dontcare}
    primes: set = set()
    while current:
        merged, following = set(), set()
        for a, b in itertools.combinations(sorted(current), 2):
            if a[1] == b[1]:
                diff = a[0] ^ b[0]
                if diff and not diff & (diff - 1):
                    following.add((a[0] & ~diff, a[1] | diff))
                    merged |= {a, b}
        primes |= current - merged
        current = following
    return sorted(primes)


def minimise(n: int, ones: set, dontcare: set) -> list[tuple[int, int]]:
    """A smallest set of prime implicants covering every 1 (exact for up to 4 variables)."""
    if not ones:
        return []
    primes = [p for p in prime_implicants(n, ones, dontcare) if any(m & ~p[1] == p[0] for m in ones)]
    covers = [{m for m in ones if m & ~p[1] == p[0]} for p in primes]
    literals = [n - bin(p[1]).count("1") for p in primes]
    best: list = [None, (99, 99)]

    def search(left: set, chosen: list, cost: int):
        score = (len(chosen), cost)
        if not left:
            if score < best[1]:
                best[0], best[1] = list(chosen), score
            return
        if (len(chosen) + 1, cost) >= best[1]:
            return
        target = min(left, key=lambda m: sum(m in c for c in covers))
        for i in sorted((i for i, c in enumerate(covers) if target in c), key=lambda i: -len(covers[i] & left)):
            search(left - covers[i], chosen + [i], cost + literals[i])

    search(set(ones), [], 0)
    return [primes[i] for i in best[0]]


def term_text(n: int, implicant: tuple, names: list) -> str:
    value, mask = implicant
    parts = []
    for i, name in enumerate(names):
        bit = 1 << (n - 1 - i)
        if not mask & bit:
            parts.append(name if value & bit else name + "'")
    joiner = "" if all(len(v) == 1 for v in names) else "\u00b7"
    return joiner.join(parts) or "1"


def kmap(spec: dict, sheet: Sheet) -> list[str]:
    """``{"variables": ["A","B","C"], "minterms": [1,3,5,7], "dontcares": []}`` or ``{"expression": "A&B | C"}``."""
    names = [text_of(v, 8) for v in as_list(first(spec, "variables", "vars"), 5)]
    names = [v for v in names if v]
    expression = first(spec, "expression", "expr", "function")
    ones: set = set()
    dontcare: set = set()
    if expression and not first(spec, "minterms", "ones"):
        tree = parse(str(expression).split("=")[-1][:200])
        found: list = []

        def walk(node):
            if node[0] == "VAR" and node[1] not in found:
                found.append(node[1])
            elif node[0] not in ("VAR", "CONST"):
                for child in node[1]:
                    walk(child)

        walk(tree)
        names = names or sorted(found)

        def value(node, env):
            if node[0] == "VAR":
                return env.get(node[1], 0)
            if node[0] == "CONST":
                return int(node[1])
            return evaluate(node[0], [value(c, env) for c in node[1]])

        if 2 <= len(names) <= 4:
            for m in range(2 ** len(names)):
                env = {v: (m >> (len(names) - 1 - i)) & 1 for i, v in enumerate(names)}
                if value(tree, env):
                    ones.add(m)
    else:
        for key, bucket in ((first(spec, "minterms", "ones"), ones), (first(spec, "dontcares", "dont_cares", "d"), dontcare)):
            for m in as_list(key, 32):
                v = number(m)
                if v is not None and v == int(v) and 0 <= v < 16:
                    bucket.add(int(v))
    if not names:
        top = max(ones | dontcare, default=3)
        names = list("ABCD")[: 2 if top < 4 else 3 if top < 8 else 4]
    n = len(names)
    if not 2 <= n <= 4:
        raise DiagramError("A Karnaugh map is drawn for 2, 3 or 4 variables.")
    ones = {m for m in ones if m < 2 ** n}
    dontcare = {m for m in dontcare if m < 2 ** n} - ones
    row_bits = n // 2
    col_bits = n - row_bits
    gray = {1: [0, 1], 2: [0, 1, 3, 2]}
    rows, cols = gray[row_bits], gray[col_bits]
    size = 70
    for c, value in enumerate(cols):
        sheet.text((c + 0.5) * size, -18, format(value, f"0{col_bits}b"), 18, "yellow")
    for r, value in enumerate(rows):
        sheet.text(-18, (r + 0.5) * size, format(value, f"0{row_bits}b"), 18, "yellow", "end")
    sheet.line(0, 0, -44, -40, "yellow", 1.6)
    sheet.text(-30, -12, "".join(names[:row_bits]), 18, "yellow", "end")
    sheet.text(-10, -42, "".join(names[row_bits:]), 18, "yellow", "start")
    for r, rv in enumerate(rows):
        for c, cv in enumerate(cols):
            m = (rv << col_bits) | cv
            sheet.rect(c * size, r * size, size, size, "white", 1.6)
            sheet.text((c + 0.5) * size, (r + 0.5) * size, "1" if m in ones else "X" if m in dontcare else "0",
                       26, "white" if m in ones or m in dontcare else "blue")
            sheet.text((c + 1) * size - 5, (r + 1) * size - 9, m, 10, "blue", "end")
    groups = minimise(n, ones, dontcare)

    def runs(indices, length):
        """Contiguous runs, remembering which ends wrap round the map."""
        out, run = [], []
        for i in range(length):
            if i in indices:
                run.append(i)
            elif run:
                out.append(run)
                run = []
        if run:
            out.append(run)
        return out

    terms = []
    for g, (value, mask) in enumerate(groups):
        ink = ("orange", "green", "pink", "yellow")[g % 4]
        rset = {r for r, rv in enumerate(rows) if (rv & ~(mask >> col_bits)) == (value >> col_bits)}
        cset = {c for c, cv in enumerate(cols) if (cv & ~(mask & ((1 << col_bits) - 1))) == (value & ((1 << col_bits) - 1))}
        inset = 5 + 4 * (g % 4)
        for rr in runs(rset, len(rows)):
            for cr in runs(cset, len(cols)):
                sheet.rect(cr[0] * size + inset, rr[0] * size + inset, len(cr) * size - 2 * inset,
                           len(rr) * size - 2 * inset, ink, 2.6)
        terms.append((term_text(n, (value, mask), names), ink))
    y = len(rows) * size + 28
    name = text_of(spec.get("name"), 10) or "F"
    full = len(ones | dontcare) == 2 ** n and ones
    result = "1" if full else " + ".join(t for t, _ in terms) or "0"
    sheet.text(len(cols) * size / 2, y, f"{name} = {result}", 22, "yellow")
    return []
