"""Orthographic and isometric linework for unions of axis-aligned rectangular cells."""

from itertools import pairwise, product
from math import sqrt


SQRT3_2 = sqrt(3) / 2
EPSILON = 1e-8


def grid_edges(grid, filled):
    """Yield only actual solid edges, removing flat internal grid subdivisions."""
    for axis in range(3):
        u, v = [index for index in range(3) if index != axis]
        for longitudinal, first, second in product(
            range(len(grid[axis]) - 1), range(len(grid[u])), range(len(grid[v]))
        ):
            start = [0, 0, 0]
            start[axis] = longitudinal
            start[u] = first
            start[v] = second
            neighbors = []
            for du, dv in product((-1, 0), repeat=2):
                cell = start.copy()
                cell[u] += du
                cell[v] += dv
                neighbors.append(tuple(cell) in filled)
            count = sum(neighbors)
            diagonal = count == 2 and neighbors[0] == neighbors[3]
            if count in (1, 3) or diagonal:
                end = start.copy()
                end[axis] += 1
                yield tuple(grid[i][start[i]] for i in range(3)), tuple(grid[i][end[i]] for i in range(3))


def hidden(point, toward, boxes):
    for low, high in boxes:
        near, far = 1e-7, float("inf")
        for p, d, lo, hi in zip(point, toward, low, high):
            if abs(d) < EPSILON:
                if p < lo - EPSILON or p > hi + EPSILON:
                    break
            else:
                t1, t2 = sorted(((lo - p) / d, (hi - p) / d))
                near, far = max(near, t1), min(far, t2)
                if far - near <= EPSILON:
                    break
        else:
            return True
    return False


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def crossing_parameters(a, b, c, d):
    """Return parameters where another projected edge meets this segment."""
    ux, uy = b[0] - a[0], b[1] - a[1]
    vx, vy = d[0] - c[0], d[1] - c[1]
    rx, ry = c[0] - a[0], c[1] - a[1]
    determinant = ux * vy - uy * vx
    if abs(determinant) > EPSILON:
        t = (rx * vy - ry * vx) / determinant
        s = (rx * uy - ry * ux) / determinant
        if 0 < t < 1 and -EPSILON <= s <= 1 + EPSILON:
            yield t
    elif abs(rx * uy - ry * ux) < EPSILON:
        base = ux * ux + uy * uy
        for p in (c, d):
            t = ((p[0] - a[0]) * ux + (p[1] - a[1]) * uy) / base
            if 0 < t < 1:
                yield t


def project(grid, cells, view):
    """Return (point, point, layer) segments. Cells are zero-based indices into grid."""
    if len(grid) != 3 or any(len(axis) < 2 or any(b <= a for a, b in pairwise(axis)) for axis in grid):
        raise ValueError("Provide three strictly increasing coordinate axes.")
    filled = set(cells)
    if not filled or any(len(cell) != 3 or any(not 0 <= i < len(g) - 1 for i, g in zip(cell, grid)) for cell in filled):
        raise ValueError("Provide occupied cells inside the coordinate grid.")
    views = {
        "front": (lambda p: (p[0], p[2]), (0, -1, 0)),
        "top": (lambda p: (p[0], p[1]), (0, 0, 1)),
        "left": (lambda p: (grid[1][-1] - p[1], p[2]), (-1, 0, 0)),
        "isometric": (lambda p: (SQRT3_2 * (p[0] - p[1]), 0.5 * (p[0] + p[1]) + p[2]), (-1, -1, 1)),
    }
    if view not in views:
        raise ValueError("Supported views are front, top, left and isometric.")
    plane, toward = views[view]
    boxes = [(tuple(grid[k][i] for k, i in enumerate(cell)),
              tuple(grid[k][i + 1] for k, i in enumerate(cell))) for cell in sorted(filled)]
    edges = [(a, b, plane(a), plane(b)) for a, b in grid_edges(grid, filled) if plane(a) != plane(b)]
    result = {}
    for a, b, c, d in edges:
        parameters = {0.0, 1.0}
        for _, _, start, end in edges:
            parameters.update(round(t, 9) for t in crossing_parameters(c, d, start, end))
        for t1, t2 in pairwise(sorted(parameters)):
            if t2 - t1 < EPSILON:
                continue
            occluded = hidden(lerp(a, b, (t1 + t2) / 2), toward, boxes)
            if view == "isometric" and occluded:
                continue
            segment = tuple(sorted(tuple(round(v, 7) for v in lerp(c, d, t)) for t in (t1, t2)))
            if result.get(segment) != "outline":
                result[segment] = "hidden" if occluded else "outline"
    return [(a, b, layer) for (a, b), layer in sorted(result.items(), key=lambda row: row[1] != "hidden")]
