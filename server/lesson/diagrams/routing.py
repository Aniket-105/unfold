"""Orthogonal wire routing on a grid (A*), so wires go around parts and do not pile up.

All ports and box edges must be multiples of ``G``.
"""
from __future__ import annotations

import heapq

G = 10
RIGHT, DOWN, LEFT, UP = 0, 1, 2, 3
STEP = ((1, 0), (0, 1), (-1, 0), (0, -1))


class Router:
    def __init__(self, left: float, top: float, right: float, bottom: float):
        self.min_x, self.min_y = int(left // G) - 6, int(top // G) - 6
        self.max_x, self.max_y = int(right // G) + 7, int(bottom // G) + 7
        self.blocked: set = set()
        self.used: dict = {}  # cell -> {net: set of orientations}
        self.edges: dict = {}  # net -> set of unit segments
        self.budget = 600_000  # total search steps, so a huge spec cannot stall the server

    def block(self, x, y, w, h, margin=0):
        """Forbid cells inside the box (and on its outline when ``margin`` is 0 or more)."""
        for cx in range(int((x - margin) // G), int((x + w + margin) // G) + 1):
            for cy in range(int((y - margin) // G), int((y + h + margin) // G) + 1):
                if x - margin <= cx * G <= x + w + margin and y - margin <= cy * G <= y + h + margin:
                    self.blocked.add((cx, cy))

    def _cost(self, cell, direction, net):
        cost = 1.0
        axis = direction % 2
        for other, axes in self.used.get(cell, {}).items():
            if other == net:
                return 0.4
            cost += 40.0 if axis in axes else 3.0
        side = ((0, 1), (0, -1)) if axis == 0 else ((1, 0), (-1, 0))
        for dx, dy in side:  # keep parallel wires of different nets apart
            for other, axes in self.used.get((cell[0] + dx, cell[1] + dy), {}).items():
                if other != net and axis in axes:
                    cost += 1.5
        return cost

    def route(self, start, start_dir, end, end_dir, net):
        """Points from ``start`` to ``end``; ``*_dir`` is the way the port faces."""
        s = (round(start[0] / G), round(start[1] / G))
        e = (round(end[0] / G), round(end[1] / G))
        a = (s[0] + STEP[start_dir][0], s[1] + STEP[start_dir][1])
        b = (e[0] + STEP[end_dir][0], e[1] + STEP[end_dir][1])
        cells = self._search(a, start_dir, b, (end_dir + 2) % 4, net)
        if cells is None:  # boxed in: take a simple dog-leg rather than losing the wire
            mid = (b[0], a[1]) if start_dir % 2 == 0 else (a[0], b[1])
            cells = _line(a, mid) + _line(mid, b)[1:]
        cells = [s] + cells + [e]
        cells = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
        for p, q in zip(cells, cells[1:]):
            for u, v in zip(_line(p, q), _line(p, q)[1:]):
                axis = 0 if u[1] == v[1] else 1
                for cell in (u, v):
                    self.used.setdefault(cell, {}).setdefault(net, set()).add(axis)
                self.edges.setdefault(net, set()).add((min(u, v), max(u, v)))
        return simplify([(x * G, y * G) for x, y in cells])

    def _search(self, a, a_dir, b, arrive, net):
        def h(c):
            return (abs(c[0] - b[0]) + abs(c[1] - b[1])) * 0.9

        start = (a, a_dir)
        best = {start: 0.0}
        came: dict = {}
        heap = [(h(a), 0.0, a, a_dir)]
        while heap and self.budget > 0:
            _, cost, cell, direction = heapq.heappop(heap)
            if cost > best.get((cell, direction), 1e18):
                continue
            self.budget -= 1
            if cell == b:
                path, key = [cell], (cell, direction)
                while key in came:
                    key = came[key]
                    path.append(key[0])
                return path[::-1]
            for nd in range(4):
                if nd == (direction + 2) % 4:
                    continue
                nxt = (cell[0] + STEP[nd][0], cell[1] + STEP[nd][1])
                if not (self.min_x <= nxt[0] <= self.max_x and self.min_y <= nxt[1] <= self.max_y):
                    continue
                if nxt in self.blocked and nxt != b:
                    continue
                total = cost + self._cost(nxt, nd, net)
                if nd != direction:
                    total += 5.0
                    if any(other != net for other in self.used.get(cell, {})):
                        total += 8.0
                if nxt == b and nd != arrive:
                    total += 5.0
                if total < best.get((nxt, nd), 1e18):
                    best[(nxt, nd)] = total
                    came[(nxt, nd)] = (cell, direction)
                    heapq.heappush(heap, (total + h(nxt), total, nxt, nd))
        return None

    def junctions(self, net):
        """Points where a net branches, to be marked with a dot."""
        degree: dict = {}
        for u, v in self.edges.get(net, ()):
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
        return [(x * G, y * G) for (x, y), d in degree.items() if d >= 3]


def _line(p, q):
    """Cells from p to q along one axis."""
    dx = (q[0] > p[0]) - (q[0] < p[0])
    dy = (q[1] > p[1]) - (q[1] < p[1])
    cells = [p]
    x, y = p
    while (x, y) != q:
        x, y = x + (dx if x != q[0] else 0), y + (dy if x == q[0] else 0)
        cells.append((x, y))
    return cells


def simplify(pts):
    """Drop repeated points and points in the middle of a straight run."""
    out: list = []
    for p in pts:
        if out and p == out[-1]:
            continue
        if len(out) >= 2 and ((out[-2][0] == out[-1][0] == p[0]) or (out[-2][1] == out[-1][1] == p[1])):
            out[-1] = p
        else:
            out.append(p)
    return out
