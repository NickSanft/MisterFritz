# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A ring of glyphs drawn into a greyscale texture (plan 18, The glyph face).

Generic: the mark's strokes, the ring's band and count all come from the
face data it is given (desktop/model/design/face.json, all rights reserved).
A mark is drawn in a square cell of `cell` units, y up, as polylines with
round caps and their own alpha; the ring repeats it round the band, each
turned to face outward. Needs no Blender.
"""

import math


def _segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n))
    ex, ey = px - (ax + t * dx), py - (ay + t * dy)
    return math.sqrt(ex * ex + ey * ey)


def ring_segments(face):
    """Every stroke segment of the ring, in UV units: (ax, ay, bx, by, alpha)."""
    ring, mark = face["ring"], face["mark"]
    inner, outer = ring["band"]
    cell = mark["cell"]
    scale = (outer - inner) / cell             # UV units per mark unit
    mid = (inner + outer) / 2
    out = []
    for i in range(ring["marks"]):
        phi = math.pi / 2 - 2 * math.pi * i / ring["marks"]
        nx, ny = math.cos(phi), math.sin(phi)  # outward: the mark's up
        tx, ty = ny, -nx                       # along the ring: the mark's right
        cx, cy = 0.5 + mid * nx, 0.5 + mid * ny

        def uv(p):
            u, v = (p[0] - cell / 2) * scale, (p[1] - cell / 2) * scale
            return cx + u * tx + v * nx, cy + u * ty + v * ny

        for line in mark["lines"]:
            pts = [uv(p) for p in line["points"]]
            for a, b in zip(pts, pts[1:]):
                out.append((a[0], a[1], b[0], b[1], line["alpha"]))
    return out


def ring_texture(face):
    """The ring as N x N grey values, rows from the bottom (as Blender's
    image pixels and UV v run), 0 where nothing glows and 1 in a stroke,
    each edge softened over one pixel."""
    n = face["texture"]
    mark = face["mark"]
    scale = (face["ring"]["band"][1] - face["ring"]["band"][0]) / mark["cell"]
    half = mark["stroke"] / 2 * scale
    px = 1.0 / n
    grey = [0.0] * (n * n)
    for ax, ay, bx, by, alpha in ring_segments(face):
        reach = half + px
        i0, i1 = max(0, int((min(ax, bx) - reach) * n)), min(n - 1, int((max(ax, bx) + reach) * n) + 1)
        j0, j1 = max(0, int((min(ay, by) - reach) * n)), min(n - 1, int((max(ay, by) + reach) * n) + 1)
        for j in range(j0, j1 + 1):
            v = (j + 0.5) * px
            row = j * n
            for i in range(i0, i1 + 1):
                d = _segment_distance((i + 0.5) * px, v, ax, ay, bx, by)
                cover = max(0.0, min(1.0, (half - d) / px + 0.5))
                if cover * alpha > grey[row + i]:
                    grey[row + i] = cover * alpha
    return grey


def turn_speed(face):
    """MToon's UV rotation, in radians a second.

    three-vrm adds speed x seconds to a phase, then samples at
    mat2(c, -s, s, c) * (uv - 0.5) + 0.5: GLSL fills a mat2 by columns, so
    that turns the sample point by -phase and the picture by +phase, in
    glTF's UV axes. Blender's exporter flips v, so on the disc glTF's v runs
    down his face while u runs to his left (the viewer's right): +phase is
    clockwise, seen from the front."""
    ring = face["ring"]
    speed = 2 * math.pi / ring["periodSeconds"]
    return speed if ring["clockwise"] else -speed


def centred(scale):
    """A texture-transform bind's scale and the offset that keeps it centred
    on (0.5, 0.5): uv * s + (1 - s) / 2."""
    return (scale, scale), ((1 - scale) / 2, (1 - scale) / 2)
