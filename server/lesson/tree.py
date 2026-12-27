"""Lay out a rooted hierarchy on the logical chalkboard."""
from __future__ import annotations

from typing import Any


def tree_ops(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not 1 <= len(nodes) <= 20:
        raise ValueError("A hierarchy needs between 1 and 20 nodes.")
    labels = {}
    children = {}
    parents = {}
    for node in nodes:
        key = str(node.get("id") or "").strip()
        label = str(node.get("label") or "").strip()[:60]
        if not key or not label or key in labels:
            raise ValueError("Each node needs a unique ID and a label.")
        labels[key] = label
        children[key] = []
        parents[key] = str(node["parent"]) if node.get("parent") is not None else None
    roots = [key for key, parent in parents.items() if parent is None]
    if len(roots) != 1:
        raise ValueError("A hierarchy needs exactly one root.")
    for key, parent in parents.items():
        if parent is not None:
            if parent not in children or parent == key:
                raise ValueError("A node has an invalid parent.")
            children[parent].append(key)
    positions = {}
    visiting = set()
    leaf = 0

    def visit(key: str, depth: int) -> float:
        nonlocal leaf
        if key in visiting:
            raise ValueError("A hierarchy cannot contain a cycle.")
        visiting.add(key)
        if children[key]:
            xs = [visit(child, depth + 1) for child in children[key]]
            x = (xs[0] + xs[-1]) / 2
        else:
            x = float(leaf)
            leaf += 1
        positions[key] = (x, depth)
        return x

    visit(roots[0], 0)
    if len(positions) != len(nodes):
        raise ValueError("All nodes must belong to the root.")
    depth = max(d for _, d in positions.values())
    lane = 920 / max(leaf, 1)
    row = 510 / max(depth, 1)
    if lane < 72 or (depth and row < 72):
        raise ValueError("This hierarchy is too dense for one board.")
    width = min(230, lane - 14)
    height = min(72, row - 16)
    coords = {key: (40 + lane * (x + .5), 55 + d * row if depth else 310)
              for key, (x, d) in positions.items()}
    ops = []
    for key, kids in children.items():
        if not kids:
            continue
        x, y = coords[key]
        bus = y + row / 2
        xs = [coords[k][0] for k in kids]
        ops.append({"t": "path", "c": "blue", "pts": [[x, y + height / 2], [x, bus]]})
        ops.append({"t": "path", "c": "blue", "pts": [[min(xs), bus], [max(xs), bus]]})
        for child in kids:
            cx, cy = coords[child]
            ops.append({"t": "path", "c": "blue", "pts": [[cx, bus], [cx, cy - height / 2]]})
    for key, (x, y) in coords.items():
        ops.append({"t": "rect", "x": x-width/2, "y": y-height/2, "w": width, "h": height,
                    "c": "yellow" if parents[key] is None else "blue"})
        ops.append({"t": "text", "x": x, "y": y+8, "text": labels[key], "size": 24,
                    "center": True, "max_width": width-14, "c": "white"})
    return ops
