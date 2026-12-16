# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A face of glyphs: layers of marks, each a greyscale picture on a flat disc
of its own (plan 18, The glyph face).

Generic: the marks' strokes, which layer has which of them and what each of
his expressions does to a layer all come from the face data it is given
(desktop/model/design/face.json, all rights reserved). A mark is drawn in a
square cell of `cell` units, y up, as lines with round ends, each with its
own alpha. A layer has one mark at its middle, or a run of them repeated
round a band, each turned to face outward. Needs no Blender.

Places in a picture are in UV units, from its lower left, v up, its middle
at (0.5, 0.5) and its edge, which is the disc's, 0.5 from there.
"""

import math

ARC_STEP = 12.0     # degrees between an arc's points


def _segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n))
    ex, ey = px - (ax + t * dx), py - (ay + t * dy)
    return math.sqrt(ex * ex + ey * ey)


def _inside(px, py, points):
    """Whether a point is inside a closed line (even and odd crossings)."""
    odd = False
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        if (ay > py) != (by > py) and px < ax + (py - ay) * (bx - ax) / (by - ay):
            odd = not odd
    return odd


def points(line):
    """A line's points, in its mark's cell: as listed, or along its arc,
    [x, y, radius, from, to], whose angles are degrees from +x toward +y."""
    if "arc" not in line:
        return [tuple(p) for p in line["points"]]
    x, y, r, start, end = line["arc"]
    steps = max(1, math.ceil(abs(end - start) / ARC_STEP))
    turns = [math.radians(start + (end - start) * n / steps) for n in range(steps + 1)]
    return [(x + r * math.cos(a), y + r * math.sin(a)) for a in turns]


def strokes(face, layer):
    """Every line of a layer, in UV units: (points, half its width, alpha,
    whether it is filled)."""
    cell, out = face["cell"], []

    def draw(mark, scale, place):
        for line in face["marks"][mark]:
            at = [place((x - cell / 2) * scale, (y - cell / 2) * scale) for x, y in points(line)]
            out.append((at, layer["stroke"] / 2 * scale, line["alpha"], line.get("fill", False)))

    if "centre" in layer:
        draw(layer["centre"], layer["size"] / cell, lambda u, v: (0.5 + u, 0.5 + v))
        return out
    (inner, outer), run = layer["band"], layer["marks"] * layer["times"]
    for i, mark in enumerate(run):
        phi = math.pi / 2 - 2 * math.pi * i / len(run)
        nx, ny = math.cos(phi), math.sin(phi)   # outward: the mark's up
        tx, ty = ny, -nx                        # along the ring: the mark's right
        cx, cy = 0.5 + (inner + outer) / 2 * nx, 0.5 + (inner + outer) / 2 * ny
        draw(mark, (outer - inner) / cell,
             lambda u, v, n=(cx, cy, tx, ty, nx, ny): (n[0] + u * n[2] + v * n[4], n[1] + u * n[3] + v * n[5]))
    return out


def texture(face, layer):
    """A layer as N x N grey values, rows from the bottom (as Blender's
    image pixels and UV v run), 0 where nothing glows and 1 in a stroke,
    each edge softened over one pixel."""
    n = face["texture"]
    px = 1.0 / n
    grey = [0.0] * (n * n)
    for at, half, alpha, filled in strokes(face, layer):
        reach = half + px
        us, vs = [p[0] for p in at], [p[1] for p in at]
        i0, i1 = max(0, int((min(us) - reach) * n)), min(n - 1, int((max(us) + reach) * n) + 1)
        j0, j1 = max(0, int((min(vs) - reach) * n)), min(n - 1, int((max(vs) + reach) * n) + 1)
        pairs = list(zip(at, at[1:])) or [(at[0], at[0])]       # one point is a dot
        for j in range(j0, j1 + 1):
            v = (j + 0.5) * px
            row = j * n
            for i in range(i0, i1 + 1):
                u = (i + 0.5) * px
                d = min(_segment_distance(u, v, *a, *b) for a, b in pairs)
                cover = 1.0 if filled and _inside(u, v, at) else max(0.0, min(1.0, (half - d) / px + 0.5))
                if cover * alpha > grey[row + i]:
                    grey[row + i] = cover * alpha
    return grey


def turn_speed(layer):
    """MToon's UV rotation, in radians a second.

    three-vrm adds speed x seconds to a phase, then samples at
    mat2(c, -s, s, c) * (uv - 0.5) + 0.5: GLSL fills a mat2 by columns, so
    that turns the sample point by -phase and the picture by +phase, in
    glTF's UV axes. Blender's exporter flips v, so on the disc glTF's v runs
    down his face while u runs to his left (the viewer's right): +phase is
    clockwise, seen from the front."""
    turn = layer.get("turn")
    if turn is None:
        return 0.0
    speed = 2 * math.pi / turn["seconds"]
    return speed if turn["clockwise"] else -speed


def shift(change):
    """A texture-transform bind: the scale and the offset that draw a layer's
    picture `size` times its size (one number, or across and up) and move its
    middle by `move`, (right, up) as he is seen from the front, in UV units.

    three-vrm samples at uv * scale + offset, in glTF's UV axes, whose v runs
    down his face. So a picture drawn larger is sampled at a smaller scale,
    and one whose middle is to appear at 0.5 + move needs
    (0.5 + move) * scale + offset = 0.5."""
    size = change.get("size", 1.0)
    across, up = size if isinstance(size, (list, tuple)) else (size, size)
    right, rise = change.get("move", (0.0, 0.0))
    scale = (1 / across, 1 / up)
    return scale, (0.5 - (0.5 + right) * scale[0], 0.5 - (0.5 - rise) * scale[1])
