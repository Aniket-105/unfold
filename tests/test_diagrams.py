"""Diagram engine checks (no FastAPI or API keys needed)."""
import asyncio
import itertools
import math
import random

import pytest

from server.lesson.diagrams import assistant, digital, library, logic
from server.lesson.diagrams.canvas import Sheet
from server.lesson.layout import layout_actions


def draw(kind, **spec):
    return layout_actions([{"do": "add", "type": "diagram", "kind": kind, **spec}])


def check_ops(result):
    for op in result.ops:
        assert op["t"] in ("text", "path", "rect", "line", "arrow", "circle")
        points = op["pts"] if "pts" in op else [[op["x"], op["y"]]]
        assert len(points) <= 200
        for x, y in points:
            assert math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1000 and 0 <= y <= 620


@pytest.mark.parametrize("name", sorted(library.PRESETS))
def test_every_preset_draws_cleanly(name):
    result = draw("preset", name=name)
    assert result.ops and not result.errors and not result.warnings
    check_ops(result)


def outputs_for(spec, assignment):
    inputs, gates, outputs = logic.build_netlist(spec)
    values = logic.simulate(inputs, gates, assignment)
    return {name: values[source] for name, source in outputs}


@pytest.mark.parametrize("expression, truth", [
    ("A & B | ~C", lambda a, b, c: (a and b) or not c),
    ("(A ^ B) ^ C", lambda a, b, c: a ^ b ^ c),
    ("AB + BC + CA", lambda a, b, c: a + b + c >= 2),
    ("A'B'C + A B", lambda a, b, c: (not a and not b and c) or (a and b)),
    ("NAND(A, B, C)", lambda a, b, c: not (a and b and c)),
    ("(A+B)'(C+0)", lambda a, b, c: (not (a or b)) and c),
    ("A NOR B XOR NOT C", lambda a, b, c: not (a or (b ^ (1 - c)))),
])
def test_logic_expressions_mean_what_they_say(expression, truth):
    for a, b, c in itertools.product((0, 1), repeat=3):
        assert outputs_for({"outputs": {"Y": expression}}, {"A": a, "B": b, "C": c})["Y"] == int(bool(truth(a, b, c)))


def test_preset_adders_add():
    for a, b, c in itertools.product((0, 1), repeat=3):
        out = outputs_for(library.PRESETS["full-adder"][2], {"A": a, "B": b, "Cin": c})
        assert 2 * out["Cout"] + out["Sum"] == a + b + c


def test_latches_set_and_reset():
    sr = library.PRESETS["sr-latch"][2]
    assert outputs_for(sr, {"S": 1, "R": 0}) == {"Q": 1, "Q'": 0}
    assert outputs_for(sr, {"S": 0, "R": 1}) == {"Q": 0, "Q'": 1}
    d = library.PRESETS["d-latch"][2]
    assert outputs_for(d, {"D": 1, "E": 1})["Q"] == 1
    assert outputs_for(d, {"D": 0, "E": 1})["Q"] == 0


@pytest.mark.parametrize("n, trials", [(2, None), (3, None), (4, 400)])
def test_karnaugh_answers_match_the_minterms(n, trials):
    rng = random.Random(n)
    size = 2 ** n
    cases = [(m, 0) for m in range(2 ** size)] if trials is None else \
        [(rng.getrandbits(size), rng.getrandbits(size) & rng.getrandbits(size)) for _ in range(trials)]
    for on, dc in cases:
        ones = {i for i in range(size) if on >> i & 1}
        free = {i for i in range(size) if dc >> i & 1} - ones
        terms = digital.minimise(n, ones, free)
        covered = {m for m in range(size) if any(m & ~mask == value for value, mask in terms)}
        assert ones <= covered <= ones | free


def test_wires_of_different_signals_never_lie_on_top_of_each_other():
    from server.lesson.diagrams import routing
    captured = []
    original = routing.Router.route

    def spy(self, *args):
        captured.append(self)
        return original(self, *args)

    routing.Router.route = spy
    try:
        for name, (_, _, spec) in library.PRESETS.items():
            if spec["kind"] != "logic":
                continue
            captured.clear()
            logic.draw(spec, Sheet())
            edges = captured[-1].edges
            for a, b in itertools.combinations(edges, 2):
                assert not edges[a] & edges[b], (name, a, b)
    finally:
        routing.Router.route = original


def test_large_box_and_arrow_board_is_laid_out_as_a_graph():
    board = [{"do": "add", "id": f"n{i}", "type": "box", "text": f"Step {i}"} for i in range(9)]
    board += [{"do": "connect", "from": f"n{i}", "to": f"n{i + 1}"} for i in range(8)]
    result = layout_actions(board)
    assert not result.errors and "diagram1" in result.components
    assert all(any(op.get("text") == f"Step {i}" for op in result.ops) for i in range(9))


def test_bad_specs_are_reported_not_raised():
    for spec in ({"kind": "logic"}, {"kind": "logic", "outputs": "A &"}, {"kind": "nope"},
                 {"kind": "blocks", "rows": []}, {"kind": "kmap", "variables": list("ABCDE")},
                 {"kind": "logic", "outputs": "(" * 400 + "A"}, {"kind": "preset", "name": "x"}):
        result = layout_actions([{"do": "add", "type": "diagram", **spec}])
        assert result.errors and not result.ops, spec


JUNK = [None, 0, -5, 1e308, float("nan"), "", "A", "A&B", "x" * 500, "\u00e9\u4e2d", [], {}, [[]], [1, 2, 3],
        {"id": "a"}, True, "0000H", "FFFFH", "p..x.|3", ["A", ["B", {"x": 1}]], {"series": []}]
KEYS = ("rows links externals nodes edges outputs gates signals pins registers bits fields maps regions header "
        "variables minterms dontcares expression series parallel source actors messages direction values table "
        "id text from to label type name wave data start end width inputs shape bus side dir").split()


def junk(rng, depth=0):
    roll = rng.random()
    if depth > 2 or roll < 0.45:
        return rng.choice(JUNK)
    if roll < 0.72:
        return [junk(rng, depth + 1) for _ in range(rng.randint(0, 6))]
    return {rng.choice(KEYS): junk(rng, depth + 1) for _ in range(rng.randint(0, 6))}


def test_random_specs_never_crash():
    rng = random.Random(7)
    kinds = ["logic", "blocks", "graph", "timing", "pinout", "bits", "memory", "table", "kmap", "circuit", "sequence"]
    for _ in range(3000):
        spec = {rng.choice(KEYS): junk(rng) for _ in range(rng.randint(1, 8))}
        result = layout_actions([{"do": "add", "type": "diagram", **spec, "kind": rng.choice(kinds)}])
        check_ops(result)
        for error in result.errors:  # a clean message, not a swallowed programming error
            assert "could not be drawn" not in error["message"], (spec, error)


def test_random_large_diagrams_stay_in_bounds():
    rng = random.Random(3)
    for _ in range(25):
        names = [f"Node {i}" for i in range(rng.randint(2, 30))]
        check_ops(draw("graph", nodes=names, edges=[[rng.choice(names), rng.choice(names), "x"]
                                                    for _ in range(rng.randint(1, 45))]))
        ids = [f"b{i}" for i in range(rng.randint(3, 24))]
        rows = [ids[i:i + 4] for i in range(0, len(ids), 4)]
        rows.insert(1, {"bus": "bus", "id": "bus"})
        check_ops(draw("blocks", rows=rows, links=[{"from": rng.choice(ids), "to": rng.choice(ids)}
                                                  for _ in range(20)]))


@pytest.mark.parametrize("request_text, expected", [
    ("draw the 8051 pin diagram", "8051-pinout"), ("8051 architecture block diagram", "8051-block"),
    ("draw TMOD register", "8051-tmod"), ("8051 internal RAM map", "8051-ram"),
    ("draw a full adder", "full-adder"), ("SR latch using NOR gates", "sr-latch"),
    ("full adder using NAND gates only", None), ("4-bit full adder", None), ("draw the 8086 architecture", None),
    ("8051 serial mode 1 timing", None), ("draw ie a plant", None),
])
def test_ready_made_diagrams_are_only_used_when_they_fit(request_text, expected):
    assert library.match(request_text) == expected


def test_draw_request_uses_web_notes_and_retries_a_bad_reply():
    prompts, replies = [], [
        {"board": [{"do": "add", "type": "diagram", "kind": "logic", "outputs": "A &"}]},
        {"say": "done", "board": [{"do": "add", "type": "diagram", "kind": "graph", "edges": [["a", "b"]]}]},
    ]

    async def chat(prompt):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    async def search(query):
        return [{"title": "Ref", "url": "https://example.org", "content": "ZEBRA-FACT"}]

    result = asyncio.run(assistant.draw_request("how a kettle works", "", layout_actions, chat, search))
    assert result["ops"] and result["say"] == "done" and result["sources"][0]["title"] == "Ref"
    assert "ZEBRA-FACT" in prompts[0] and "problems" in prompts[1]


def test_draw_request_without_a_key():
    result = asyncio.run(assistant.draw_request("8051 pinout", "", layout_actions, None))
    assert result["checked"] and result["ops"]
    with pytest.raises(LookupError):
        asyncio.run(assistant.draw_request("draw a volcano", "", layout_actions, None))


def test_a_failed_web_search_does_not_stop_the_drawing():
    async def chat(prompt):
        return {"board": [{"do": "add", "type": "diagram", "kind": "table", "header": ["a"], "rows": [["1"]]}]}

    async def search(query):
        raise RuntimeError("offline")

    assert asyncio.run(assistant.draw_request("list things", "", layout_actions, chat, search))["ops"]
