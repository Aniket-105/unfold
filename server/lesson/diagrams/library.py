"""Hand-checked diagrams that need no model: 8051 reference pictures and standard logic circuits."""
from __future__ import annotations

import re

_PINS = (["P1.%d" % i for i in range(8)] + ["RST", "P3.0 RXD", "P3.1 TXD", "P3.2 INT0'", "P3.3 INT1'",
         "P3.4 T0", "P3.5 T1", "P3.6 WR'", "P3.7 RD'", "XTAL2", "XTAL1", "GND"]
         + ["P2.%d A%d" % (i, i + 8) for i in range(8)] + ["PSEN'", "ALE/PROG'", "EA'/VPP"]
         + ["P0.%d AD%d" % (i, i) for i in range(7, -1, -1)] + ["VCC"])


def _pin_color(name):
    for prefix, ink in (("P0", "green"), ("P1", "blue"), ("P2", "pink"), ("P3", "orange")):
        if name.startswith(prefix):
            return ink
    return "yellow"


def _reg(name, address, bits, notes):
    return {"kind": "bits", "registers": [{"name": name, "address": address, "bits": bits, "notes": notes}]}


def _logic(outputs, **extra):
    return {"kind": "logic", "outputs": outputs, **extra}


PRESETS: dict = {
    "8051-block": ("8051 architecture (block diagram)",
        "The CPU, memories, timers, interrupt control, serial port and I/O ports share one 8-bit internal bus.",
        {"kind": "blocks",
         "rows": [[{"id": "int", "text": "Interrupt control"}, {"id": "rom", "text": "Program ROM 4 KB"},
                   {"id": "ram", "text": "Data RAM 128 B + SFRs"}, {"id": "tim", "text": "Timer 0 and Timer 1"}],
                  {"bus": "8-bit internal data bus", "id": "bus"},
                  [{"id": "osc", "text": "Oscillator", "bus": False},
                   {"id": "cpu", "text": "CPU (ALU, A, B, PSW, SP, DPTR, PC)", "color": "pink"},
                   {"id": "bc", "text": "Bus control"}, {"id": "io", "text": "I/O ports P0 P1 P2 P3"},
                   {"id": "ser", "text": "Serial port (UART)"}]],
         "links": [{"from": "osc", "to": "cpu", "label": "clock"}],
         "externals": [{"to": "int", "text": "INT0' INT1'", "side": "top"},
                       {"to": "tim", "text": "T0 T1", "side": "top"},
                       {"to": "osc", "text": "XTAL1 XTAL2", "side": "bottom"},
                       {"to": "bc", "text": "ALE PSEN' EA' RST", "side": "bottom", "dir": "both"},
                       {"to": "io", "text": "32 I/O lines", "side": "bottom", "dir": "both"},
                       {"to": "ser", "text": "TXD RXD", "side": "bottom", "dir": "both"}]}),
    "8051-pinout": ("8051 pin diagram (40-pin DIP)",
        "Pins 32 to 39 are port 0 and the multiplexed low address and data lines; pins 21 to 28 give the high address byte.",
        {"kind": "pinout", "name": "8051", "pins": [{"name": n, "color": _pin_color(n)} for n in _PINS]}),
    "8051-memory": ("8051 memory organisation",
        "Program and data memory are separate. EA' tied high runs the first 4 KB from the chip.",
        {"kind": "memory", "maps": [
            {"name": "Program (EA'=1)", "regions": [
                {"start": "0000H", "end": "0FFFH", "text": "Internal ROM 4 KB", "color": "green"},
                {"start": "1000H", "end": "FFFFH", "text": "External ROM 60 KB", "color": "blue", "note": "read with PSEN'"}]},
            {"name": "Internal data", "regions": [
                {"start": "00H", "end": "7FH", "text": "RAM 128 bytes", "color": "green"},
                {"start": "80H", "end": "FFH", "text": "Special function registers", "color": "pink", "note": "direct addressing"}]},
            {"name": "External data", "regions": [
                {"start": "0000H", "end": "FFFFH", "text": "External RAM up to 64 KB", "color": "orange", "note": "MOVX, RD' and WR'"}]}]}),
    "8051-ram": ("8051 internal RAM map",
        "The lowest 32 bytes hold four register banks, then 16 bit-addressable bytes, then general RAM.",
        {"kind": "memory", "maps": [{"name": "Internal RAM", "regions": [
            {"start": "00H", "end": "07H", "text": "Register bank 0 (R0-R7)", "color": "green"},
            {"start": "08H", "end": "0FH", "text": "Register bank 1", "color": "green"},
            {"start": "10H", "end": "17H", "text": "Register bank 2", "color": "green"},
            {"start": "18H", "end": "1FH", "text": "Register bank 3", "color": "green"},
            {"start": "20H", "end": "2FH", "text": "Bit-addressable area (bits 00H-7FH)", "color": "yellow"},
            {"start": "30H", "end": "7FH", "text": "General purpose RAM and stack", "color": "blue"}]}]}),
    "8051-sfr": ("8051 special function registers", "Each register has a fixed direct address from 80H to FFH.",
        {"kind": "table", "header": ["Register", "Address", "Register", "Address"], "rows": [
            ["P0", "80H", "SCON", "98H"], ["SP", "81H", "SBUF", "99H"], ["DPL", "82H", "P2", "A0H"],
            ["DPH", "83H", "IE", "A8H"], ["PCON", "87H", "P3", "B0H"], ["TCON", "88H", "IP", "B8H"],
            ["TMOD", "89H", "PSW", "D0H"], ["TL0 / TL1", "8AH / 8BH", "ACC", "E0H"],
            ["TH0 / TH1", "8CH / 8DH", "B", "F0H"], ["P1", "90H", "", ""]]}),
    "8051-psw": ("8051 PSW register", "PSW holds the arithmetic flags and selects the register bank.",
        _reg("PSW", "D0H", ["CY", "AC", "F0", "RS1", "RS0", "OV", "-", "P"],
             ["CY: carry flag", "AC: auxiliary carry", "F0: user flag", "RS1 RS0: register bank select",
              "OV: overflow flag", "P: parity of A"])),
    "8051-tcon": ("8051 TCON register", "The upper four bits run the timers; the lower four serve external interrupts.",
        _reg("TCON", "88H", ["TF1", "TR1", "TF0", "TR0", "IE1", "IT1", "IE0", "IT0"],
             ["TF1/TF0: timer overflow flags", "TR1/TR0: timer run control", "IE1/IE0: external interrupt flags",
              "IT1/IT0: 1 = falling edge, 0 = low level"])),
    "8051-tmod": ("8051 TMOD register", "The high nibble configures Timer 1 and the low nibble Timer 0.",
        _reg("TMOD", "89H", ["GATE", "C/T'", "M1", "M0", "GATE", "C/T'", "M1", "M0"],
             ["D7-D4: Timer 1", "D3-D0: Timer 0", "GATE: also need INTx' high", "C/T': 1 = counter, 0 = timer",
              "M1M0 = 00: 13-bit, 01: 16-bit", "M1M0 = 10: auto-reload, 11: split"])),
    "8051-scon": ("8051 SCON register", "SCON sets the serial mode and holds the transmit and receive flags.",
        _reg("SCON", "98H", ["SM0", "SM1", "SM2", "REN", "TB8", "RB8", "TI", "RI"],
             ["SM0 SM1: serial mode", "SM2: multiprocessor mode", "REN: receive enable", "TB8: 9th bit sent",
              "RB8: 9th bit received", "TI: transmit done", "RI: byte received"])),
    "8051-ie": ("8051 IE register", "EA enables interrupts as a whole and each source also has its own bit.",
        _reg("IE", "A8H", ["EA", "-", "-", "ES", "ET1", "EX1", "ET0", "EX0"],
             ["EA: global enable", "ES: serial", "ET1: Timer 1", "EX1: external 1", "ET0: Timer 0", "EX0: external 0"])),
    "8051-ip": ("8051 IP register", "A 1 puts that source in the high priority level.",
        _reg("IP", "B8H", ["-", "-", "-", "PS", "PT1", "PX1", "PT0", "PX0"],
             ["PS: serial", "PT1: Timer 1", "PX1: external 1", "PT0: Timer 0", "PX0: external 0"])),
    "8051-pcon": ("8051 PCON register", "PCON controls the baud-rate doubler and the low power modes.",
        _reg("PCON", "87H", ["SMOD", "-", "-", "-", "GF1", "GF0", "PD", "IDL"],
             ["SMOD: double baud rate", "GF1 GF0: general flags", "PD: power down", "IDL: idle mode"])),
    "8051-interrupts": ("8051 interrupts and vectors", "Within one priority level the sources are polled from top to bottom.",
        {"kind": "table", "header": ["Source", "Flag", "Vector address", "Enable bit"], "rows": [
            ["External 0", "IE0", "0003H", "EX0"], ["Timer 0", "TF0", "000BH", "ET0"],
            ["External 1", "IE1", "0013H", "EX1"], ["Timer 1", "TF1", "001BH", "ET1"],
            ["Serial port", "RI or TI", "0023H", "ES"]]}),
    "8051-fetch": ("8051 external program fetch (one machine cycle, simplified)",
        "ALE latches the low address from port 0, then PSEN' goes low to read the instruction. This happens twice per machine cycle.",
        {"kind": "timing", "marks": ["S1P1", "P2", "S2P1", "P2", "S3P1", "P2", "S4P1", "P2", "S5P1", "P2", "S6P1", "P2"],
         "signals": [{"name": "XTAL2", "wave": "pppppppppppp"},
                     {"name": "ALE", "wave": "01.0...1.0.."},
                     {"name": "PSEN'", "wave": "0.1.0..1..0."},
                     {"name": "P0", "wave": "3.4.3...4.3.", "data": ["INST", "PCL", "INST", "PCL", "INST"]},
                     {"name": "P2", "wave": "3.3.....3...", "data": ["PCH", "PCH", "PCH"]}],
         "caption": "12 oscillator periods = 1 machine cycle"}),
    "uart-frame": ("UART frame sending 'A' (41H), 8N1", "The line idles high, then a start bit, eight data bits LSB first, and a stop bit.",
        {"kind": "timing", "marks": ["idle", "start", "D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "stop", "idle"],
         "signals": [{"name": "TXD", "wave": "1010....0101"}]}),
    "half-adder": ("Half adder", "Sum is A XOR B and carry is A AND B.",
        _logic({"Sum": "A ^ B", "Carry": "A & B"}, table=True)),
    "full-adder": ("Full adder", "Two XOR gates make the sum; two ANDs and an OR make the carry.",
        _logic({"Sum": "(A ^ B) ^ Cin", "Cout": "A & B | (A ^ B) & Cin"})),
    "half-subtractor": ("Half subtractor", "Difference is A XOR B and borrow is NOT A AND B.",
        _logic({"Diff": "A ^ B", "Borrow": "~A & B"}, table=True)),
    "mux-2": ("2-to-1 multiplexer", "S chooses which input reaches Y.",
        _logic({"Y": "~S & I0 | S & I1"})),
    "mux-4": ("4-to-1 multiplexer", "Each AND gate passes one input for one value of S1 S0.",
        _logic({"Y": "~S1 & ~S0 & I0 | ~S1 & S0 & I1 | S1 & ~S0 & I2 | S1 & S0 & I3"})),
    "decoder-2": ("2-to-4 decoder", "Exactly one output is high for each input pair.",
        _logic({"Y0": "~A1 & ~A0", "Y1": "~A1 & A0", "Y2": "A1 & ~A0", "Y3": "A1 & A0"})),
    "sr-latch": ("SR latch with NOR gates", "Each NOR output feeds the other gate, so the pair remembers the last set or reset.",
        {"kind": "logic", "gates": [{"id": "Q", "type": "NOR", "inputs": ["R", "Qbar"]},
                                    {"id": "Qbar", "type": "NOR", "inputs": ["S", "Q"]}],
         "outputs": {"Q": "Q", "Q'": "Qbar"}}),
    "d-latch": ("Gated D latch with NAND gates", "While E is 1, Q follows D; when E is 0, Q holds.",
        {"kind": "logic", "gates": [{"id": "n", "type": "NOT", "inputs": ["D"]},
                                    {"id": "s", "type": "NAND", "inputs": ["D", "E"]},
                                    {"id": "r", "type": "NAND", "inputs": ["n", "E"]},
                                    {"id": "Q", "type": "NAND", "inputs": ["s", "Qb"]},
                                    {"id": "Qb", "type": "NAND", "inputs": ["r", "Q"]}],
         "outputs": {"Q": "Q", "Q'": "Qb"}}),
}

# Each preset is offered only when every pattern is found in a short request.
_8051 = r"\b(8051|at89c51|89c51|mcs-?51)\b"
_MATCH = [
    ("8051-pinout", [_8051, r"\bpin"]),
    ("8051-ram", [_8051, r"\b(internal ram|ram (map|organi)|register banks?)"]),
    ("8051-memory", [_8051, r"\bmemory (map|organi)"]),
    ("8051-sfr", [_8051, r"\b(sfrs?|special function)"]),
    *[(f"8051-{r}", [rf"\b{r}\b", rf"{_8051}|\bregister\b"]) for r in ("psw", "tcon", "tmod", "scon", "pcon")],
    ("8051-ie", [_8051, r"\b(IE register|interrupt enable)"]),
    ("8051-ip", [_8051, r"\b(IP register|interrupt priority)"]),
    ("8051-interrupts", [_8051, r"\b(interrupts|vector)"]),
    ("8051-fetch", [_8051, r"\b(timing|machine cycle|fetch cycle)"]),
    ("8051-block", [_8051, r"\b(architecture|block diagram|internal (structure|diagram))"]),
    ("half-adder", [r"\bhalf[ -]adder"]),
    ("full-adder", [r"\bfull[ -]adder"]),
    ("half-subtractor", [r"\bhalf[ -]subtract"]),
    ("decoder-2", [r"\b(2[ -]?(to|:|x)[ -]?4) (line )?decoder"]),
    ("mux-4", [r"\b4[ -]?(to|:|x)[ -]?1 (mux|multiplexer)"]),
    ("mux-2", [r"\b2[ -]?(to|:|x)[ -]?1 (mux|multiplexer)"]),
    ("sr-latch", [r"\b(sr|rs)[ -](latch|flip[ -]?flop)"]),
    ("d-latch", [r"\bd[ -]latch"]),
]
# A request with its own conditions ("using NAND only", "4-bit") needs a fresh diagram.
_CUSTOM = r"\b(using|only|with|without|nand|nor|cmos|transistors?|\d+[ -]?bits?|compare|versus|vs|serial mode|mode \d|how|why|explain)\b"


def match(request: str) -> str | None:
    text = " ".join(str(request or "").split())
    if not text or len(text.split()) > 14:
        return None
    for key, patterns in _MATCH:
        if all(re.search(p, text, re.I) for p in patterns):
            rest = text
            for pattern in patterns:
                rest = re.sub(pattern, " ", rest, flags=re.I)
            if re.search(_CUSTOM, rest, re.I) and not (key == "sr-latch" and re.search(r"\bnor\b", rest, re.I)):
                return None
            return key
    return None
