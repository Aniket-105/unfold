"""Preview sketches the way the server draws them, without calling any AI.

Usage (from the smashpaper folder):
    python tools/preview_sketch.py tools/examples/rocket.json
    python tools/preview_sketch.py my_sketch.json --out previews/

The input is a JSON file holding either one board action, a list of actions,
or the board list the model returned. The script writes an SVG (opens in any
browser) and a PNG when Pillow is installed. Paste a model's output into a file,
preview it, adjust the shapes or prompt, and repeat.

Generated previews are written outside the repository by default (in the
system temporary directory); pass ``--out`` explicitly to choose another
folder, for example ``--out previews/``.
"""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.lesson.layout import layout_actions  # noqa: E402

COLORS = {"blue": "#2563eb", "orange": "#ea580c", "green": "#16a34a",
          "pink": "#db2777", "yellow": "#ca8a04", "white": "#111111"}

DEFAULT_OUT = Path(tempfile.gettempdir()) / "smashpaper_previews"


def _actions(data):
    if isinstance(data, dict) and isinstance(data.get("board"), list):
        return data["board"]
    if isinstance(data, dict) and isinstance(data.get("actions"), list):
        return data["actions"]
    if isinstance(data, list):
        return data
    return [data]


def _head(start, end, size):
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    return [end] + [(end[0] - size * math.cos(angle + d), end[1] - size * math.sin(angle + d))
                    for d in (0.45, -0.45)]


def write_svg(ops, path, width=1000, height=620):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#fff"/>']
    for op in ops:
        color = COLORS.get(op.get("c"), "#222")
        if op["t"] == "path":
            d = "M " + " L ".join(f"{x} {y}" for x, y in op["pts"])
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" '
                         f'stroke-linecap="round" stroke-linejoin="round"/>')
        elif op["t"] == "circle":
            parts.append(f'<circle cx="{op["x"]}" cy="{op["y"]}" r="{op["r"]}" fill="none" '
                         f'stroke="{color}" stroke-width="3"/>')
        elif op["t"] in ("line", "arrow"):
            parts.append(f'<line x1="{op["x"]}" y1="{op["y"]}" x2="{op["x2"]}" y2="{op["y2"]}" '
                         f'stroke="#555" stroke-width="2"/>')
            if op["t"] == "arrow":
                tip = _head((op["x"], op["y"]), (op["x2"], op["y2"]), 12)
                parts.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in tip) + '" fill="#555"/>')
        elif op["t"] == "rect":
            parts.append(f'<rect x="{op["x"]}" y="{op["y"]}" width="{op["w"]}" height="{op["h"]}" '
                         f'fill="none" stroke="#555" stroke-width="2"/>')
        elif op["t"] == "text":
            text = (str(op["text"]).replace("&", "&amp;").replace("<", "&lt;")
                    .replace(">", "&gt;"))
            anchor = "middle" if op.get("center") else "start"
            parts.append(f'<text x="{op["x"]}" y="{op["y"]}" font-family="Arial, sans-serif" '
                         f'font-size="{op.get("size", 16)}" text-anchor="{anchor}" fill="#111">{text}</text>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def write_png(ops, path, width=1000, height=620, scale=1.5):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False
    font_path = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                  "/System/Library/Fonts/Helvetica.ttc",
                                  "C:/Windows/Fonts/arial.ttf") if Path(p).exists()), None)
    img = Image.new("RGB", (int(width * scale), int(height * scale)), "white")
    draw = ImageDraw.Draw(img)
    for op in ops:
        color = COLORS.get(op.get("c"), "#222")
        if op["t"] == "path":
            draw.line([(x * scale, y * scale) for x, y in op["pts"]], fill=color, width=3)
        elif op["t"] == "circle":
            r, x, y = op["r"] * scale, op["x"] * scale, op["y"] * scale
            draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=3)
        elif op["t"] in ("line", "arrow"):
            start = (op["x"] * scale, op["y"] * scale)
            end = (op["x2"] * scale, op["y2"] * scale)
            draw.line([start, end], fill="#555", width=2)
            if op["t"] == "arrow":
                draw.polygon(_head(start, end, 12 * scale), fill="#555")
        elif op["t"] == "rect":
            draw.rectangle([op["x"] * scale, op["y"] * scale, (op["x"] + op["w"]) * scale,
                            (op["y"] + op["h"]) * scale], outline=color, width=2)
        elif op["t"] == "text":
            font = ImageFont.truetype(font_path, int(op.get("size", 16) * scale)) if font_path else None
            draw.text((op["x"] * scale, op["y"] * scale), str(op["text"]), fill="#111", font=font,
                      anchor="ms" if op.get("center") else "ls")
    img.save(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_file")
    parser.add_argument("--out", default=None,
                        help="output folder (default: %(default)s, outside the repository)")
    args = parser.parse_args()

    data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    result = layout_actions(_actions(data))
    out = Path(args.out) if args.out else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.json_file).stem
    write_svg(result.ops, out / f"{stem}.svg")
    png = write_png(result.ops, out / f"{stem}.png")

    print(f"Wrote {out / (stem + '.svg')}" + (f" and {out / (stem + '.png')}" if png else " (install Pillow for PNG)"))
    for error in result.errors:
        print("ERROR:", error)
    for warning in result.warnings:
        print("WARNING:", warning)


if __name__ == "__main__":
    main()
