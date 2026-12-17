# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""What he works with (plan 18, M5): a tome that opens and whose page turns,
a quill, and the line of glyphs he writes in the air.

Each is a mesh of its own, wholly one bone's, and unseen until a clip brings
it out: as his file has it, all of it is at one point inside him. A custom
expression moves its points to where they belong, by a morph of its own
name, and morphs add up, so some build on others: his tome comes out shut,
and opens after.

Generic: the sizes, the places and which of his marks he writes come from
the data it is given (desktop/model/design/props.json, all rights reserved).
Plain Python in glTF's axes, no Blender, so CI tests it.
"""

import math

import fritz_glyphs
import fritz_rig as rig
from fritz_mesh import Mesh

NAME = "GlyphProps"     # their material: what is lit on them takes his glyphs' colour
PROUD = 0.0006          # how far what lies on a cover stands off it, in metres
SHAFT_SIDES = 4
FAINT = 0.6             # a mark's line with less alpha than this is the fainter ink


class Prop:
    """A mesh of one bone's, hidden at one point, and where each morph moves
    its points from there."""

    def __init__(self, name, data, mesh):
        self.name, self.bone, self.inside = name, data["bone"], tuple(data["inside"])
        self.faces, self.tags = mesh.faces, mesh.tags
        self.verts = [self.inside] * len(mesh.verts)
        self.morphs = {}

    def morph(self, name, after, before=None):
        """The morph `name` takes it from one state to another, each a list
        of points: from its hiding place, if no state is before it."""
        before = before or self.verts
        self.morphs[name] = [rig._add(self.inside, rig._sub(a, b)) for a, b in zip(after, before, strict=True)]


def placed(data, points):
    """A prop's points where it hangs on his bone in his T-pose: turned about
    z, then y, then x, in radians (as a clip's pose is), and moved."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(a), math.sin(a)) for a in data["turn"])
    out = []
    for x, y, z in points:
        x, y = x * cz - y * sz, x * sz + y * cz
        x, z = x * cy + z * sy, z * cy - x * sy
        y, z = y * cx - z * sx, y * sx + z * cx
        out.append(rig._add(data["at"], (x, y, z)))
    return out


# --- shapes ------------------------------------------------------------------

def solid(m, rings, tag, flip=False):
    """A closed part from rings of points, each counterclockwise seen from
    the last one's side (or clockwise, to flip it)."""
    runs = [m.loop(ring, {}) for ring in rings]
    faces = [(a[k], a[(k + 1) % len(a)], b[(k + 1) % len(a)], b[k]) for a, b in zip(runs, runs[1:]) for k in range(len(a))]
    for f in (*faces, runs[0][::-1], runs[-1]):
        m.face(f[::-1] if flip else f, tag)


def sheet(m, points, tag, both=False):
    """A flat piece, seen from the side its points go round counterclockwise
    on, or from both."""
    m.face(m.loop(points, {}), tag)
    if both:
        m.face(m.loop(points[::-1], {}), tag)


def drawn(m, face, mark, stroke, place, tags, both=False):
    """One of his face's marks in flat pieces: place(right, up) puts a point
    of it, from its middle, in units of its cell. tags has that of its lines
    and of its fainter ones."""
    half = stroke / 2
    for line in face["marks"][mark]:
        at = [(x - face["cell"] / 2, y - face["cell"] / 2) for x, y in fritz_glyphs.points(line)]
        tag = tags[line["alpha"] < FAINT]
        for a, b in zip(at, at[1:]):
            long = math.dist(a, b)
            if long == 0:                               # a dot
                sheet(m, [place(a[0] + half * math.cos(k * math.pi / 4), a[1] + half * math.sin(k * math.pi / 4))
                          for k in range(8)], tag, both)
                continue
            # Its ends are square, and half its width over, so corners close.
            (dx, dy) = ((q - p) / long * half for p, q in zip(a, b))
            sheet(m, [place(*p) for p in ((a[0] - dx + dy, a[1] - dy - dx), (b[0] + dx + dy, b[1] + dy - dx),
                                          (b[0] + dx - dy, b[1] + dy + dx), (a[0] - dx - dy, a[1] - dy + dx))], tag, both)
        if line.get("fill"):
            # Each loop of it between two visits to where it starts.
            ends = [n for n, p in enumerate(at) if p == at[0]]
            for i, j in zip(ends, ends[1:]):
                loop = at[i:j]
                area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(loop, loop[1:] + loop[:1]))
                sheet(m, [place(*p) for p in (loop if area > 0 else loop[::-1])], tag, both)


# --- his props ---------------------------------------------------------------

def tome(t, face, open=0, lift=0, turn=0):
    """His tome, its spine's middle at (0, 0, 0): x to the right of who reads
    it, y up the page and z out of it. Shut, its covers stand on its spine;
    open, they lie to either side, so many degrees up. Its loose page lies
    on the right, is lifted until it stands, and turned to lie on the left:
    half of each at once is half the way over."""
    m = Mesh()
    cover, pages, up = t["cover"], t["pages"], math.radians(t["lean"] if open else 90)
    hinge, high = pages["thick"], cover["tall"] / 2
    fold = pages["thick"] * t["fold"] if open else 0    # how far over the spine its pages meet

    for side in (1, -1):
        def at(out, y, over, side=side):
            """`out` from the spine along the cover, and `over` it."""
            return (side * (hinge + out * math.cos(up) - over * math.sin(up)), y, out * math.sin(up) + over * math.cos(up))

        def leaf(wide, tall, over, inner=None):
            near = [inner(y) if inner else at(0, y, over) for y in (-tall, tall)]
            return [near[0], at(wide, -tall, over), at(wide, tall, over), near[1]]

        flip = side < 0
        solid(m, [leaf(cover["wide"], high, -cover["thick"]), leaf(cover["wide"], high, 0)], "tome", flip)
        tall = pages["tall"] / 2
        solid(m, [leaf(pages["wide"], tall, 0),
                  leaf(pages["wide"], tall, pages["thick"], (lambda y: (0, y, fold)) if open else None)], "page", flip)
        under, c, far = -cover["thick"] - PROUD, t["corner"], cover["wide"]
        for y in (-1, 1):
            corner = [at(far, y * high, under), at(far, y * (high - c), under), at(far - c, y * high, under)]
            sheet(m, corner[::-1] if flip != (y < 0) else corner, "silver")
    mark = t["sigil"]
    unit = mark["size"] / face["cell"]
    # On the front cover, which is to the left of who reads it.
    drawn(m, face, mark["mark"], mark["stroke"],
          lambda u, v: at(cover["wide"] / 2 + u * unit, v * unit, -cover["thick"] - PROUD), ("silver", "silver"))

    spine = [(-hinge, -high), (hinge, -high), (hinge, high), (-hinge, high)]
    solid(m, [[(x, y, z) for x, y in spine] for z in (-cover["thick"], 0)], "spine")
    for y, wide in t["bands"]:
        sheet(m, [(x, v, -cover["thick"] - PROUD) for x, v in
                  ((-hinge, y - wide / 2), (-hinge, y + wide / 2), (hinge, y + wide / 2), (hinge, y - wide / 2))], "silver")

    wide, tall = pages["wide"], pages["tall"] / 2
    if open:
        flat = (hinge + wide * math.cos(up) - pages["thick"] * math.sin(up), wide * math.sin(up) + pages["thick"] * math.cos(up) + PROUD)
    else:
        flat = (0, wide)
    edge = (flat[0] * (1 - 2 * turn), flat[1] + (fold + math.hypot(flat[0], flat[1] - fold) - flat[1]) * lift)
    sheet(m, [(0, -tall, fold), (edge[0], -tall, edge[1]), (edge[0], tall, edge[1]), (0, tall, fold)], "page", both=True)
    return m


def quill(q):
    """His quill, its nib's point at (0, 0, 0) and its feather up y, lying in
    x and y, and bent a little to one side."""
    m = Mesh()
    long = q["vane"][-1][0]

    def middle(y):
        return q["bend"] * (y / long) ** 2

    def ring(y, r):
        turns = [math.pi * (2 * k + 1) / SHAFT_SIDES for k in range(SHAFT_SIDES)]
        return [(middle(y) + r * math.sin(a), y, r * math.cos(a)) for a in turns]

    solid(m, [ring(y, r) for y, r in q["nib"]], "silver")
    solid(m, [ring(y, r) for y, r in q["shaft"]], "shaft")
    for (y0, l0, r0), (y1, l1, r1) in zip(q["vane"], q["vane"][1:]):
        a, b = middle(y0), middle(y1)
        sheet(m, [(a + r0, y0, 0), (b + r1, y1, 0), (b - l1, y1, 0), (a - l0, y0, 0)], "feather", both=True)
    return m


def written(w, face, size=1):
    """The line he writes: each of its marks upright where he writes it, for
    whoever faces him to read, at this share of its size."""
    m, unit = Mesh(), size * w["size"] / face["cell"]
    for n, (mark, (x, y, z)) in enumerate(w["marks"], 1):
        start = len(m.verts)
        drawn(m, face, mark, w["stroke"], lambda u, v: (x + u * unit, y + v * unit, z), ("ink", "faint"), both=True)
        m.marks[f"line_{n}"] = list(range(start, len(m.verts)))
    return m


def props(data, face):
    """Everything he works with."""
    t, q, w = data["tome"], data["quill"], data["line"]
    shut, opened, lifted, over = (placed(t, tome(t, face, *state).verts) for state in ((), (1,), (1, 1), (1, 0, 1)))
    book = Prop("Tome", t, tome(t, face))
    book.morph("prop_tome", shut)
    book.morph("tome_open", opened, shut)
    book.morph("page_lift", lifted, opened)
    book.morph("page_turn", over, opened)

    pen = Prop("Quill", q, quill(q))
    pen.morph("prop_quill", placed(q, quill(q).verts))

    # Its marks come out together, each still a point, and open one by one.
    whole, points = written(w, face), written(w, face, 0).verts
    line = Prop("Writing", w, whole)
    line.morph("prop_line", points)
    for name, its in whole.marks.items():
        line.morph(name, [whole.verts[i] if its[0] <= i <= its[-1] else p for i, p in enumerate(points)], points)
    return [book, pen, line]
