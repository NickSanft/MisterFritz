# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""What he works with (plan 18, M5): a tome that opens and whose page turns,
a quill, the line of glyphs he writes in the air, and a watch with a lid, on
a chain to his vest's pocket; and what he conjures with, a sigil in the air
and a second pair of his gloves, see-through, that move by themselves.

Each is a mesh of its own, wholly one bone's, and unseen until a clip brings
it out: as his file has it, all of it is at one point inside him. A custom
expression moves its points to where they belong, by a morph of its own
name, and morphs add up, so some build on others: his tome comes out shut,
and opens after. His second hands are his own gloves, as fritz_body.py makes
them, with their fingers as a pose says: they are on no bone of his arms, and
a morph each takes them up, apart, down, and away.

Generic: the sizes, the places and which of his marks he writes come from
the data it is given (desktop/model/design/props.json, all rights reserved).
Plain Python in glTF's axes, no Blender, so CI tests it.
"""

import math

import fritz_body as body
import fritz_glyphs
import fritz_rig as rig
from fritz_mesh import Mesh, mirrored, subdivided

NAME = "GlyphProps"     # their material: what is lit on them takes his glyphs' colour
GHOST = "GlyphGhost"    # that of his second hands, which are see-through
SMALL = 0.01            # how much of their size those have where they hide
PROUD = 0.0006          # how far what lies on a cover stands off it, in metres
SHAFT_SIDES = 4
ROUND = 24              # sides of what is round on his watch
ARC = 4                 # straight pieces in each step of his sigil's ring
FAINT = 0.6             # a mark's line with less alpha than this is the fainter ink


class Prop:
    """A mesh of one bone's, hidden at one point, and where each morph moves
    its points from there. Or one that is `seen` through, which hides as a
    hundredth of its size round that point: a morph carries no normals, so
    its own have to be right for the light round its edges, and a point has
    none."""

    def __init__(self, name, data, mesh, seen=()):
        self.name, self.bone, self.inside = name, data["bone"], tuple(data["inside"])
        self.faces, self.tags = mesh.faces, mesh.tags
        self.material = GHOST if seen else NAME
        middle = [(min(c) + max(c)) / 2 for c in zip(*seen)]
        self.verts = [rig._add(self.inside, rig._mul(rig._sub(p, middle), SMALL)) for p in seen] or [self.inside] * len(mesh.verts)
        self.morphs = {}

    def morph(self, name, after, before=None):
        """The morph `name` takes it from one state to another, each a list
        of points: from its hiding place, if no state is before it."""
        before = before or self.verts
        self.morphs[name] = [rig._add(v, rig._sub(a, b)) for v, a, b in zip(self.verts, after, before, strict=True)]


def turned(turn, points):
    """Points turned about z, then y, then x, in radians (as a clip's pose
    is)."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(a), math.sin(a)) for a in turn)
    out = []
    for x, y, z in points:
        x, y = x * cz - y * sz, x * sz + y * cz
        x, z = x * cy + z * sy, z * cy - x * sy
        y, z = y * cx - z * sx, y * sx + z * cx
        out.append((x, y, z))
    return out


def placed(data, points):
    """A prop's points where it hangs on his bone in his T-pose: turned, and
    moved."""
    return [rig._add(data["at"], p) for p in turned(data["turn"], points)]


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


def disc(radius, z, sides=ROUND):
    """Points round (0, 0, z), counterclockwise seen from over it."""
    return [(radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides), z) for k in range(sides)]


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


def watch(w, face, lid=0):
    """His watch, its dial's middle at (0, 0, 0): x to the right of who reads
    it, y up to its twelve and z out of it. Its lid, hinged at its twelve,
    lies over the dial, or is this many degrees open. Its crown, and the ring
    its chain is on, are at its nine."""
    m, r, thick = Mesh(), w["radius"], w["thick"]
    solid(m, [disc(r * 0.8, -thick), disc(r, -thick * 0.6), disc(r, 0)], "silver")
    sheet(m, [(-x, y, z) for x, y, z in disc(r * 0.62, -thick - PROUD)], "steel")
    sheet(m, disc(r * 0.86, PROUD), "page")
    unit = r * w["numeral"] / face["cell"]
    for hour, mark in enumerate(w["numerals"], 1):
        x, y = (r * 0.64 * c for c in (math.sin(hour * math.pi / 6), math.cos(hour * math.pi / 6)))
        drawn(m, face, mark, w["stroke"], lambda u, v: (x + u * unit, y + v * unit, 2 * PROUD), ("spine", "spine"))
    for n, (hour, long, wide) in enumerate(w["hands"], 3):
        s, c = math.sin(hour * math.pi / 6), math.cos(hour * math.pi / 6)
        sheet(m, [(r * (x * c + y * s), r * (y * c - x * s), n * PROUD)
                  for x, y in ((0, -0.14), (wide, 0), (0, long), (-wide, 0))], "tome")

    a = math.radians(lid)

    def turned(points):
        return [(x, r + (y - r) * math.cos(a) + z * math.sin(a), z * math.cos(a) - (y - r) * math.sin(a)) for x, y, z in points]

    under, over = w["lid"]["gap"], w["lid"]["gap"] + w["lid"]["thick"]
    solid(m, [turned(p) for p in (disc(r, under), disc(r, (under + over) / 2), disc(r * 0.84, over))], "silver")
    sheet(m, turned(disc(r * 0.76, over + PROUD)), "steel")
    mark = w["lid"]["sigil"]
    unit = r * mark["size"] / face["cell"]
    drawn(m, face, mark["mark"], mark["stroke"], lambda u, v: turned([(u * unit, v * unit, over + 2 * PROUD)])[0], ("silver", "silver"))

    stem, crown, ring = -thick / 2, r * 1.16, r * w["ring"]
    solid(m, [[(-x, r * 0.1 * math.sin(k * math.pi / 3), stem + r * 0.1 * math.cos(k * math.pi / 3)) for k in range(6)]
              for x in (r * 0.98, crown)], "silver")
    inner, outer = ([(x - crown - ring * 0.8, y, z) for x, y, z in disc(of, stem, 10)] for of in (ring * 0.66, ring))
    for k in range(10):
        j = (k + 1) % 10
        sheet(m, [inner[k], outer[k], outer[j], inner[j]], "silver", both=True)
    return m


def chain(c, to):
    """His watch's chain, from in his vest's pocket to where its ring is,
    hanging by a share `sag` of how far that is. Its links lean to one side
    and the other by turns, so none is ever seen on its edge for long."""
    m, span = Mesh(), rig._sub(to, c["inside"])
    sag = c["sag"] * rig._length(span)

    def at(f):
        x, y, z = rig._add(c["inside"], rig._mul(span, f))
        return x, y - 4 * sag * f * (1 - f), z

    for k in range(c["links"]):
        a, b = at(k / c["links"]), at((k + 1) / c["links"])
        along = rig._sub(b, a)
        level = rig._unit(rig._cross(along, (0, 1, 0)))
        upright = rig._unit(rig._cross(level, along))
        across = rig._unit((rig._sub if k % 2 else rig._add)(level, upright))
        # Each reaches a little into the next.
        row = [(rig._add(a, rig._mul(along, f)), rig._mul(across, c["wide"] / 2 * wide))
               for f, wide in ((-0.12, 0.4), (0.2, 1), (0.8, 1), (1.12, 0.4))]
        sheet(m, [rig._add(p, s) for p, s in row] + [rig._sub(p, s) for p, s in row[::-1]], ("silver", "steel")[k % 2], both=True)
    return m


def sigil(s, face, open=True):
    """The sigil his second hands trace, upright, for whoever faces him to
    read: dark ground, as behind his face, with a dim ring on it; a ring of
    light in as many steps as it has marks, each a piece of it down either
    side and a mark inside that; then his own in the middle. Not open, its
    ground is a point, each piece is where the hands begin it, and each mark
    is a point where it will be."""
    m, (cx, cy, cz) = Mesh(), s["at"]
    each = math.pi / len(s["marks"])

    def ground(r, over, tag, sides=ROUND):
        sheet(m, [(cx + x * open, cy + y * open, cz - over * PROUD) for x, y, _ in disc(r, 0, sides)], tag)

    def mark(name, size, stroke, x, y):
        unit = size / face["cell"] * open
        drawn(m, face, name, stroke, lambda u, v: (x + u * unit, y + v * unit, cz), ("ink", "faint"))

    ground(s["radius"] + s["wide"], 3, "void", 2 * ROUND)
    ground(s["radius"] * s["dim"], 2, "dim")
    ground(s["radius"] * s["dim"] - s["wide"] / 2, 1, "void")
    m.marks["sigil_ground"] = list(range(len(m.verts)))
    for n, name in enumerate(s["marks"]):
        start = len(m.verts)
        for side in (1, -1):
            def at(r, turn):
                return cx + side * r * math.sin(turn * each), cy + r * math.cos(turn * each), cz

            for k in range(ARC):
                a, b = n + k / ARC * open, n + (k + 1) / ARC * open
                out = s["wide"] / 2 * open
                piece = [at(s["radius"] + out, a), at(s["radius"] + out, b), at(s["radius"] - out, b), at(s["radius"] - out, a)]
                sheet(m, piece[::-side], "ink")
            mark(name, s["size"], s["stroke"], *at(s["radius"] * s["in"], n + 0.5)[:2])
        m.marks[f"sigil_{n + 1}"] = list(range(start, len(m.verts)))
    start = len(m.verts)
    mark(s["middle"]["mark"], s["middle"]["size"], s["middle"]["stroke"], cx, cy)
    m.marks[f"sigil_{len(s['marks']) + 1}"] = list(range(start, len(m.verts)))
    return m


def gloves(h, how, table, garments):
    """Both his second hands, each a glove with a cuff and no arm, its
    fingers as `how` poses his left one's, its wrist where that puts it."""
    js, g = rig.t_pose(table), garments["hand"]
    wrist, rx, rz, _ = rig.station(js, "elbowL", "wristL", 1.0)
    k, m = body.swell(body.LIMB), Mesh()
    cuff, run = h["cuff"], None
    for back, size in (*cuff, (0, 1)):
        ring = m.loop(body.round_arm((wrist[0] - back, *wrist[1:]), rx * k * size, rz * k * size), {body.HAND: 1.0})
        if run:
            m.strip(run, ring, "glove")
        else:
            m.face(ring[::-1], "glove")
        run = ring
    body.hand(m, g, js["wristL"], run)
    # His own gloves' shape, at the corners theirs are made from.
    m.verts = subdivided(m).verts[:len(m.verts)]
    bones = {b["name"]: b for b in body.finger_bones(table, garments)}

    def bent(bone, p):
        """A point of one of his fingers, as they are bent."""
        while bone in bones:
            head = bones[bone]["head"]
            p = rig._add(head, turned(how["fingers"].get(bone, (0, 0, 0)), [rig._sub(p, head)])[0])
            bone = bones[bone]["parent"]
        return p

    posed = []
    for p, weights in zip(m.verts, m.weights):
        each = [rig._mul(rig._sub(bent(bone, p), wrist), share) for bone, share in weights.items()]
        posed.append(tuple(sum(c) for c in zip(*each)))
    m.verts = placed(how, posed)
    both = mirrored(m, weld=False)
    # What is see-through hides only what is drawn after it: the nearest
    # first, for whoever faces him, or one finger would show through another.
    near = sorted(range(len(both.faces)), key=lambda n: -max(both.verts[v][2] for v in both.faces[n]))
    both.faces, both.tags = ([of[n] for n in near] for of in (both.faces, both.tags))
    return both


def props(data, face, table, garments):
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

    # What goes round something isn't taken straight there, or it would cut
    # the corner, and his watch's lid shrink on its way: another morph has it
    # where it is half way. The lid swings round its hinge, and the chain's
    # end goes up with his hand.
    def swung(prop, name, half, a, b):
        prop.morph(name, half, [rig._mul(rig._add(p, q), 0.5) for p, q in zip(a, b)])

    d, c = data["watch"], data["chain"]
    shut, half, opened = (placed(d, watch(d, face, d["lid"]["opens"] * f).verts) for f in (0, 0.5, 1))
    clock = Prop("Watch", d, watch(d, face))
    clock.morph("prop_watch", shut)
    clock.morph("watch_open", opened, shut)
    swung(clock, "watch_swing", half, shut, opened)
    first, half, last = (chain(c, to).verts for to in c["ring"])
    links = Prop("Chain", c, chain(c, c["ring"][0]))
    links.morph("prop_chain", first)
    links.morph("chain_drawn", last, first)
    swung(links, "chain_swing", half, first, last)

    s, h = data["sigil"], data["hands"]
    whole, points = sigil(s, face), sigil(s, face, False).verts
    traced = Prop("Sigil", s, whole)
    traced.morph("prop_sigil", points)
    for name, its in whole.marks.items():
        traced.morph(name, [whole.verts[i] if its[0] <= i <= its[-1] else p for i, p in enumerate(points)], points)

    # They come out with a finger at the top of it each, to trace it down
    # either side, or open, to be sent away: each a pair of its own, or one
    # of them would have the other's normals.
    trace, go = (gloves(h, h[how], table, garments) for how in ("traces", "goes"))

    def by(points, x, y, z):
        """The left one's points moved so, and the right one's its mirror."""
        half = len(points) // 2
        return [rig._add(p, (x if n < half else -x, y, z)) for n, p in enumerate(points)]

    pair = Prop("Hands", h, trace, trace.verts)
    pair.morph("hands_trace", trace.verts)
    pair.morph("hands_apart", by(trace.verts, s["radius"], 0, 0), trace.verts)
    pair.morph("hands_down", by(trace.verts, 0, -2 * s["radius"], 0), trace.verts)
    sent, off = Prop("HandsSent", h, go, go.verts), by(go.verts, *h["away"])
    sent.morph("hands_go", go.verts)
    sent.morph("hands_away", off, go.verts)
    # Gone, each is a point there, which nothing shows of.
    left = off[:len(off) // 2]
    x, y, z = ((min(c) + max(c)) / 2 for c in zip(*left))
    sent.morph("hands_gone", by([(0, y, z)] * len(off), x, 0, 0), off)
    return [book, pen, line, clock, links, traced, pair, sent]
