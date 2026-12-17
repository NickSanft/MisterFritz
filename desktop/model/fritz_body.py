# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A clothed figure, box-modelled from a proportion table and his garments'
data (plan 18, How the scripts model him, M2a).

The clothes are the body: there is no body under them. His coat and sleeves,
cuffs and gloves are one cage of quads, mirrored and smoothed once; his
trousers are another. His tails, collars, lapels, vest, cravat, buttons and
shoes are parts of their own, and his head is an egg with a hollow cut into
its front. Every part is closed, and every vertex knows its bones.

It is generic: his sizes and shapes come from desktop/model/design/ (all
rights reserved). What's here says where the loops run, how the parts join,
and which way each sheet is laid. Plain Python in glTF's axes, no Blender,
so CI tests it.
"""

import math

import fritz_rig as rig
from fritz_mesh import Front, Mesh, join, laid, loops, mirrored, slab, subdivided

PASSES = 3              # times the cages are rebuilt to meet the table
HEAD_SIDES = 40
HEAD_RINGS = (5, 8)     # from the hollow's rim to the crown, and on to the back
BUTTON_SIDES = 10

# The cage's columns down his left half, as angles from his left toward his
# front: from the middle of his back to the middle of his front.
COLUMNS = [-90.0 + 22.5 * c for c in range(9)]
SLEEVE = (2, 6)         # his sleeve leaves his coat between these columns
LIMB = 12               # vertices round a limb
HAND = "leftHand"       # the bone his fingers' hang from


# --- small helpers -------------------------------------------------------------

def swell(sides):
    """How much wider a cage's ring must be than the round it smooths to."""
    return 4 / (3 + math.cos(2 * math.pi / sides))


def rows_at(rows, y):
    """Rows of numbers read down him, the first of each its height: the rest
    at height y, joined straight between rows and held past the ends."""
    if y >= rows[0][0]:
        return list(rows[0][1:])
    for above, below in zip(rows, rows[1:]):
        if y >= below[0]:
            f = (above[0] - y) / (above[0] - below[0])
            return [a + (b - a) * f for a, b in zip(above[1:], below[1:])]
    return list(rows[-1][1:])


def _power(v, square):
    return math.copysign(abs(v) ** (2 / square), v) if abs(v) > 1e-12 else 0.0


def oval(y, rx, rz, z, degrees, square=2.0):
    """Points round him at one height, at angles from his left toward his
    front. square 2 is an ellipse; more is boxier."""
    out = []
    for d in degrees:
        a = math.radians(d)
        out.append((rx * _power(math.cos(a), square), y, z + rz * _power(math.sin(a), square)))
    return out


class Fit:
    """The cages' marked rings: what the table says each should measure, and
    how far each is scaled so the smoothed ring does."""

    def __init__(self):
        self.scale, self.targets = {}, {}

    def ring(self, name, rx, rz):
        self.targets[name] = (rx, rz)
        kx, kz = self.scale.get(name, (1.0, 1.0))
        return rx * kx, rz * kz

    def measure(self, mesh):
        """Each marked ring's half-widths as built, in its own two axes."""
        return {name: ring_size([mesh.verts[v] for v in mesh.marks[name]], name) for name in self.targets
                if name in mesh.marks}

    def adjust(self, mesh):
        for name, (rx, rz) in self.measure(mesh).items():
            kx, kz = self.scale.get(name, (1.0, 1.0))
            wx, wz = self.targets[name]
            self.scale[name] = (kx * wx / rx, kz * wz / rz)


def ring_size(points, name):
    """A ring's half-widths (rx, rz). In the T-pose an arm's rx runs up and
    down; everywhere else it runs across him, from the middle for his
    trunk."""
    def half(k):
        values = [p[k] for p in points]
        return (max(values) - min(values)) / 2

    if rig.mirror_joint(name) in ARM_RINGS or name in ARM_RINGS:
        return half(1), half(2)
    if name.endswith(("L", "R")):
        return half(0), half(2)
    return max(abs(p[0]) for p in points), half(2)


ARM_RINGS = set(rig.ARM) | {rig.mirror_joint(n) for n in rig.ARM}      # only ever asked, never walked


# --- his coat, sleeves and hands ---------------------------------------------------

def opening(torso, y):
    """Half the width of his coat's opening at a height."""
    return rows_at(torso["opening"], y)[0]


def coat_row(torso, y, rx, rz, z, inset=0.0):
    """A row of his coat's half: round to the edge of its front, then back
    by how proud it stands, and across his vest to the middle."""
    square, k = torso["square"], swell(len(COLUMNS) * 2 - 2)
    rx, rz = (rx - inset) * k, (rz - inset) * k
    row = oval(y, rx, rz, z, COLUMNS[:7], square)
    x = opening(torso, y)
    front = z + rz * (1 - (x / rx) ** square) ** (1 / square)
    return row + [(x, y, front), (x - 0.001, y, front - torso["proud"]), (0.0, y, z + rz - 0.0015)]


def coat(table, garments, js, fit):
    """His left half of one part: the coat to its waist with its front open
    on his vest, the sleeve, the shirt cuff and the gloved hand."""
    torso, m = garments["torso"], Mesh()
    shoulder, waist = js["shoulderL"], js["waist"]
    chest = {"upperChest": 1.0}
    hole = rig.ring_weights("armhole")

    def row(y, rx, rz, z, weights, inset=0.0, mark=None):
        if mark:
            rx, rz = fit.ring(mark, rx, rz)
        run = m.loop(coat_row(torso, y, rx, rz, z, inset), weights)
        if mark:
            m.marks[mark] = run
        return run

    top = [row(y, rx, rz, z, w) for (y, rx, rz, z), w in
           zip(torso["shoulders"], (rig.ring_weights("neckBase"), chest, chest))]
    above = top[-1]
    middle = row(shoulder[1], *torso["armhole"], chest)
    below = row(*torso["armpit"], chest)
    lower = [below]
    for a, b, fractions in (("chest", "ribs", (0.0, 0.5, 1.0)), ("ribs", "waist", (0.5, 1.0))):
        for f in fractions:
            (_, yy, zz), rrx, rrz, weights = rig.station(js, a, b, f)
            mark = a if f == 0.0 else b if f == 1.0 else None
            lower.append(row(yy, rrx, rrz, zz, weights, mark=mark))
    first, last = SLEEVE
    for k in range(first, last + 1):
        for run in (above, middle, below):
            m.weights[run[k]] = dict(hole)

    def quads(upper, lower_row, skip=range(0)):
        for c in range(len(upper) - 1):
            if c not in skip:
                tag = "vest" if c == len(upper) - 2 else "coat"
                m.face((upper[c], upper[c + 1], lower_row[c + 1], lower_row[c]), tag)

    for upper, lower_row in zip(top, top[1:]):
        quads(upper, lower_row)
    quads(above, middle, range(first, last))
    quads(middle, below, range(first, last))
    for upper, lower_row in zip(lower, lower[1:]):
        quads(upper, lower_row)
    m.face(list(reversed(top[0])), "coat")
    hem = row(waist[1] + 0.001, waist[3], waist[4], waist[2], rig.ring_weights("waist"), inset=torso["hem"])
    quads(lower[-1], hem)
    m.face(hem, "coat")
    m.crease(lower[-1], closed=False)
    for c in (7, 8):
        m.crease([r[c] for r in [*top, middle, *lower]], closed=False)

    hole_loop = ([above[c] for c in range(4, last + 1)] + [middle[last]]
                 + [below[c] for c in range(last, first - 1, -1)] + [middle[first]]
                 + [above[c] for c in (2, 3)])
    sleeve(m, table, garments, js, fit, hole_loop)
    # The middle columns inside the sleeve's hole join nothing: drop them.
    return without(m, [middle[c] for c in range(first + 1, last)])


def without(m, unused):
    """The mesh without vertices no face uses."""
    gone = dict.fromkeys(unused)
    at, out = {}, Mesh()
    for v, (p, w) in enumerate(zip(m.verts, m.weights)):
        if v not in gone:
            at[v] = out.vert(p, w)
    for f, tag in zip(m.faces, m.tags):
        out.face([at[v] for v in f], tag)
    out.sharp = {tuple(sorted((at[a], at[b]))): True for a, b in m.sharp}
    out.marks = {name: [at[v] for v in run if v in at] for name, run in m.marks.items()}
    return out


def round_arm(centre, ru, rf):
    """A ring round an arm out along x: from the top, forward and down."""
    out = []
    for j in range(LIMB):
        a = 2 * math.pi * j / LIMB
        out.append((centre[0], centre[1] + ru * math.cos(a), centre[2] + rf * math.sin(a)))
    return out


def sleeve(m, table, garments, js, fit, start):
    g, cuffs, k = garments["sleeve"], garments["cuff"], swell(LIMB)
    elbow, wrist = table["joints"]["elbowL"], table["joints"]["wristL"]

    def down(y):
        """A height at rest, as a fraction of the forearm."""
        return (elbow[1] - y) / (elbow[1] - wrist[1])

    ends, cuff = down(table["garment"]["sleeve"]), down(table["garment"]["cuff"])
    run = start

    def ring(a, b, f, tag, size=None, mark=None, sharp=False, bones=None, pad=0.0):
        nonlocal run
        centre, rx, rz, weights = rig.station(js, a, b, f)
        weights = bones or weights
        rx, rz = size or (rx, rz)
        if mark:
            rx, rz = fit.ring(mark, rx + pad / 2, rz)
            rx -= pad / 2
        new = m.loop([(px, py + pad * share, pz) for (px, py, pz), share in
                      zip(round_arm(centre, rx * k, rz * k), g["padded"])], weights)
        m.strip(run, new, tag)
        if mark:
            m.marks[mark] = new
        if sharp:
            m.crease(new)
        run = new

    ring("shoulderL", "elbowL", 0.0, "coat", mark="shoulderL", pad=g["pad"])
    # Past his shoulder's bend already, and then short of his elbow's: the
    # sleeve turns a corner there, its bend nearly all between the cage's rings
    # at `fold` either side, rather than curving like a hose. The three rings
    # in the middle turn half as far, and so keep their girth.
    upper, fore = (math.dist(js[a][:3], js["elbowL"][:3]) for a in ("shoulderL", "wristL"))
    fold = g["fold"]
    for f in (0.14, 0.34, 0.62, 1 - fold / upper):
        ring("shoulderL", "elbowL", f, "coat", bones={"leftUpperArm": 1.0})
    ring("shoulderL", "elbowL", 1 - fold / 6 / upper, "coat")
    ring("elbowL", "wristL", 0.0, "coat", mark="elbowL")
    _, rx, rz, _ = rig.station(js, "elbowL", "wristL", ends)
    ease = (g["rx"] - rx, g["rz"] - rz)         # the sleeve's room at its end, none at his elbow
    below = {"leftLowerArm": 1.0}
    for f, bones in ((fold / 6 / fore, None), (fold / fore, below), (0.42, below), (0.68, None)):
        _, rx, rz, _ = rig.station(js, "elbowL", "wristL", f)
        ring("elbowL", "wristL", f, "coat", (rx + ease[0] * f / ends, rz + ease[1] * f / ends), bones=bones)
    ring("elbowL", "wristL", ends, "coat", (g["rx"], g["rz"]), sharp=True)
    ring("elbowL", "wristL", ends, "coat", (cuffs["rx"], cuffs["rz"]), sharp=True)
    ring("elbowL", "wristL", cuff, "cuff", (cuffs["rx"], cuffs["rz"]), sharp=True)
    _, rx, rz, _ = rig.station(js, "elbowL", "wristL", cuff)
    ring("elbowL", "wristL", cuff, "cuff", (rx, rz), sharp=True)
    ring("elbowL", "wristL", 1.0, "glove", mark="wristL")
    hand(m, garments["hand"], js["wristL"], run)


def hand(m, g, wrist, run):
    """The palm, flat, its fingers side by side from its end and its thumb
    from its front edge."""
    rows = palm(g, wrist)
    rings = [m.loop(points, {HAND: 1.0}) for points in rows]
    m.strip(run, rings[0], "glove")
    for n, (upper, lower) in enumerate(zip(rings, rings[1:])):
        for j in range(LIMB):
            if n == 0 and j in (2, 3):
                continue                        # his thumb comes out here
            m.face((upper[j], upper[(j + 1) % LIMB], lower[(j + 1) % LIMB], lower[j]), "glove")
    for d in digits(g, rows):
        run = [rings[r][j] for r, j in d.corners]
        for v in run:
            m.weights[v] = d.weights(0.0)
        for far, size in g["taper"]:
            new = m.loop(d.ring(far, size), d.weights(far))
            m.strip(run, new, "glove")
            run = new
        m.face(run, "glove")


def palm(g, wrist):
    """His palm's rings of points, from his wrist's side out. The last has
    three more than LIMB, across its middle: his fingers' corners."""
    x, y, z = wrist[:3]
    k = swell(LIMB)
    across, thick = g["across"], g["thick"]     # from its middle to its edge

    def flat(d, ru, rf):
        side = [(0, 1), (1, 1), (2, 1), (3, 1), (2, -1), (1, -1),
                (0, -1), (-1, -1), (-2, -1), (-3, 1), (-2, 1), (-1, 1)]
        return [(x + d, y + ru * k * up * thick[abs(i)], z + rf * k * math.copysign(across[abs(i)], i))
                for i, up in side]

    rows = [flat(*row) for row in g["palm"]]
    rows[-1] += [(x + g["palm"][-1][0], y, rows[-1][j][2]) for j in (11, 0, 1)]
    return rows


def digits(g, rows):
    """His thumb, and his fingers from the back of his hand to the front,
    growing from his palm's rings of points."""
    top, middle, bottom = (10, 11, 0, 1, 2), (9, LIMB, LIMB + 1, LIMB + 2, 3), (8, 7, 6, 5, 4)
    end = len(rows) - 1
    corners = [[(0, 2), (0, 3), (0, 4), (1, 4), (1, 3), (1, 2)]]
    corners += [[(end, j) for j in (top[n], top[n + 1], middle[n + 1], bottom[n + 1], bottom[n], middle[n])]
                for n in range(len(g["fingers"]))]
    return [Digit(c, rows, **{"joints": g["joints"], "bend": g["bend"], **d})
            for c, d in zip(corners, [g["thumb"], *g["fingers"]])]


class Digit:
    """A finger or thumb, growing from six corners of his palm, each (ring,
    point): spread turns it forward, and drop down, from straight out along
    the arm (degrees). It starts stand metres forward of them, so a thumb
    clears the palm it lies beside. bones has its bones' names, out from his
    hand; joints, how far along it each begins; and bend, how far to either
    side of that the one before it still has a share. How far along is
    always a share of its length."""

    def __init__(self, corners, rows, bones, joints, bend, length, radius, spread, drop=0.0, stand=0.0):
        self.corners, self.length, self.radius = corners, length, radius
        self.bones, self.joints, self.bend = bones, joints, bend
        s, d = math.radians(spread), math.radians(drop)
        along = (math.cos(s) * math.cos(d), -math.sin(d), math.sin(s) * math.cos(d))
        front = (-math.sin(s), 0.0, math.cos(s))
        self.up = (along[2] * front[1] - along[1] * front[2], along[0] * front[2] - along[2] * front[0],
                   along[1] * front[0] - along[0] * front[1])
        self.along, self.front = along, front
        self.base = [sum(rows[r][j][k] for r, j in corners) / len(corners) for k in range(3)]
        self.base[2] += stand

    def at(self, far):
        """The point on its middle this far along."""
        return tuple(b + a * self.length * far for b, a in zip(self.base, self.along))

    def ring(self, far, size):
        """Six points round it, size being how much of its radius it has
        left there."""
        r, centre, out = self.radius * swell(6) * size, self.at(far), []
        for j in range(6):
            a = math.radians(-30 + 60 * j)
            out.append([c + u * r * math.cos(a) + f * r * math.sin(a) for c, u, f in zip(centre, self.up, self.front)])
        return out

    def weights(self, far):
        """Whose a ring this far along is: one bone's, but round a joint
        shared by the two that meet there."""
        out = {HAND: 1.0}
        for bone, joint, bend in zip(self.bones, self.joints, self.bend, strict=True):
            out = rig.blend(out, {bone: 1.0}, min(1.0, max(0.0, 0.5 + (far - joint) / (2 * bend))))
        return out


def finger_bones(table, garments):
    """The bones of his fingers and thumbs, as fritz_rig.bones gives the rest
    of him in his T-pose: his left hand's, then his right's."""
    g, left = garments["hand"], []
    for d in digits(g, palm(g, rig.t_pose(table)["wristL"])):
        ends, parent = [d.at(far) for far in (*d.joints, 1.0)], HAND
        for name, head, tail in zip(d.bones, ends[:-1], ends[1:], strict=True):
            left.append({"name": name, "head": head, "tail": tail, "parent": parent, "humanoid": True})
            parent = name
    return rig.both_sides(left)


# --- his trousers and shoes -----------------------------------------------------------

def trousers(garments, js, fit):
    """His left half: from under his coat's hem over his hips, then one leg,
    with the fork between them."""
    g, m = garments["trousers"], Mesh()
    k, square = swell(len(COLUMNS) * 2 - 2), g["square"]

    def row(y, rx, rz, z, weights, mark=None):
        if mark:
            rx, rz = fit.ring(mark, rx, rz)
        run = m.loop(oval(y, rx * k, rz * k, z, COLUMNS, square), weights)
        if mark:
            m.marks[mark] = run
        return run

    waist, hips = js["waist"], js["hips"]
    half = [(a + b) / 2 for a, b in zip(g["waist"], (hips[1], hips[3], hips[4], hips[2]))]
    rows = [row(*g["top"], rig.ring_weights("waist")),
            row(*g["waist"], rig.ring_weights("waist")),
            row(half[0], half[1] * g["flank"], half[2], half[3],
                rig.weights_between("waist", "hips", (waist[1] - half[0]) / (waist[1] - hips[1]))),
            row(hips[1], hips[3], hips[4], hips[2], {"hips": 1.0}, mark="hips"),
            row(*g["seat"], {"hips": 1.0})]
    for upper, lower in zip(rows, rows[1:]):
        m.strip(upper, lower, "trousers", closed=False)
    m.face(list(reversed(rows[0])), "trousers")
    seat = rows[-1]
    for c, ring in ((3, "seat"), (4, "hipL"), (5, "seat")):     # his hip's side goes with his leg
        m.weights[seat[c]] = rig.ring_weights(ring)
    fork = [m.vert((0.0, y, z), {"hips": 1.0}) for y, z in g["fork"]]

    kl = swell(LIMB)
    run = [*seat, *fork]
    turns = [(c - 4) * 30.0 for c in range(len(COLUMNS))] + [150.0, 180.0, 210.0]

    def leg(centre, rx, rz, weights, mark=None, sharp=False):
        nonlocal run
        if mark:
            rx, rz = fit.ring(mark, rx, rz)
        points = [(centre[0] + p[0], p[1], p[2]) for p in oval(centre[1], rx * kl, rz * kl, centre[2], turns)]
        new = m.loop(points, weights)
        m.strip(run, new, "trousers")
        if mark:
            m.marks[mark] = new
        if sharp:
            m.crease(new)
        run = new

    for f in (0.2, 0.42, 0.68, 0.9):
        leg(*rig.station(js, "hipL", "kneeL", f))
    centre, rx, rz, weights = rig.station(js, "kneeL", "calfL", 0.0)
    leg(centre, rx, rz, weights, mark="kneeL")
    leg(*rig.station(js, "kneeL", "calfL", 0.4))
    centre, rx, rz, weights = rig.station(js, "calfL", "ankleL", 0.0)
    leg(centre, rx, rz, weights, mark="calfL")
    shin, hem = g["shin"], g["hem"]
    centre, _, _, weights = rig.station(js, "calfL", "ankleL", 0.5)
    leg(centre, shin["rx"], shin["rz"], weights)
    foot = (js["ankleL"][0], hem["y"], hem["z"])
    for inset, sharp in ((0.0, True), (0.004, True)):
        leg(foot, hem["rx"] - inset, hem["rz"] - inset, {"leftLowerLeg": 1.0}, sharp=sharp)
    m.face(run, "trousers")
    return m


def shoe(garments):
    """His left shoe, heel to toe: each row is [z, x, half-width, sole, top],
    and section is its outline there, [across, up] as shares of the row,
    with the corners its sole turns at."""
    rows, section = garments["shoe"]["rows"], garments["shoe"]["section"]
    m = loops([[(x + half * across, sole + (top - sole) * up, z) for across, up in section]
               for z, x, half, sole, top in rows], [{"leftFoot": 1.0}] * len(rows), "shoe")
    n = len(section)
    for corner in garments["shoe"]["soleCorners"]:
        m.crease([r * n + corner for r in range(len(rows))], closed=False)
    return m


# --- his neck and head --------------------------------------------------------------

def neck(js, head, g):
    """From inside his collar up into his head: its end is inside, below his
    head's widest line, and a share of his neck's size."""
    turns = [360.0 * n / LIMB for n in range(LIMB)]
    points, weights = [], []
    for f in (0.0, 0.4, 0.75, 1.0):
        (_, y, z), rx, rz, w = rig.station(js, "neckBase", "neckTop", f)
        points.append(oval(y, rx * swell(LIMB), rz * swell(LIMB), z, turns))
        weights.append(w)
    _, _, z, rx, rz = js["neckTop"]
    points.append(oval(head["widest"] - g["inside"], rx * g["size"], rz * g["size"], (z + head["z"]) / 2, turns))
    weights.append({"neck": 0.5, "head": 0.5})
    points.reverse()
    weights.reverse()
    return loops(points, weights, "head")


def skull(table, narrow):
    """The egg, with the hollow of his face cut into its front: rings round
    the line he looks along, from the hollow's floor (narrow: its size, of
    its rim's) out over its rim and round to the back of his head."""
    head, hollow = table["head"], table["hollow"]
    centre, across, up, out = rig.face_plane(table)
    rim = rig.hollow_rim(table, HEAD_SIDES)
    floor = []
    for p in rim:
        d = rig._sub(p, centre)
        flat = rig._add(rig._mul(across, narrow * rig._dot(d, across)), rig._mul(up, narrow * rig._dot(d, up)))
        floor.append(rig._add(rig._sub(centre, rig._mul(out, hollow["inset"])), flat))
    middle = (0.0, hollow["y"], head["z"])
    runs = [floor, rim]
    directions = []
    for p in rim:
        x, y, z = rig._unit(rig._sub(p, middle))
        directions.append((math.acos(z), math.atan2(y, x)))
    before, after = HEAD_RINGS
    for step in range(1, before + after):       # the last would be one point
        ring = []
        for lean, round_ in directions:
            if step <= before:
                a = lean + (math.pi / 2 - lean) * step / before
            else:
                a = math.pi / 2 * (1 + (step - before) / after)
            toward = (math.sin(a) * math.cos(round_), math.sin(a) * math.sin(round_), math.cos(a))
            ring.append(rig.on_egg(head, middle, toward))
        runs.append(ring)
    runs = [list(reversed(r)) for r in runs]
    m = loops(runs, [{"head": 1.0}] * len(runs), "head")
    m.tags[:] = ["hollow" if n < HEAD_SIDES else tag for n, tag in enumerate(m.tags)]
    m.tags[-2] = "hollow"                       # the floor, which loops() closes first
    m.crease(list(range(HEAD_SIDES)))
    m.crease(list(range(HEAD_SIDES, 2 * HEAD_SIDES)))
    return m


# --- what is laid over them -------------------------------------------------------------

def _thick(outer, thickness):
    """The inner side of a sheet that hangs round him: each point moved in
    by its thickness, square to the sheet."""
    last, end = len(outer) - 1, len(outer[0]) - 1
    inner = []
    for r, row in enumerate(outer):
        moved = []
        for c, p in enumerate(row):
            across = rig._sub(row[min(end, c + 1)], row[max(0, c - 1)])
            down = rig._sub(outer[min(last, r + 1)][c], outer[max(0, r - 1)][c])
            moved.append(rig._sub(p, rig._mul(rig._unit(rig._cross(across, down)), thickness)))
        inner.append(moved)
    return inner


class Tail:
    """His left tail's cloth: it leaves from under his coat's hem, lies over
    his trousers at the hips, and falls to its own curve at the hem. A place
    on it is how far round it is, from the middle of his back (0) to its
    front edge (1), and how high."""

    def __init__(self, table, garments, js):
        g = self.g = garments["tails"]
        self.cut, self.square = table["garment"], garments["trousers"]["square"]
        self.waist, self.hips = js["waist"], js["hips"]
        self.trunk = [[self.waist[1], *(r - g["under"] for r in self.waist[3:]), self.waist[2]],
                      [self.hips[1], *(r + g["lift"] + g["thickness"] for r in self.hips[3:]), self.hips[2]]]

    def hem(self, u):
        return self.cut["tailsHem"] + self.cut["tailsRound"] * u * u

    def at(self, u, y):
        """The point on its outside there."""
        g, cut, hips = self.g, self.cut, self.hips[1]
        rx, rz, z = rows_at(self.trunk, y)
        over = oval(y, rx, rz, z, [-90 + (rows_at(g["front"], y)[0] + 90) * u], self.square)[0]
        a = math.pi / 2 * u
        fall = (cut["tailsWidth"] * math.sin(a), y,
                cut["tailsHemFront"] - (cut["tailsHemFront"] - cut["tailsBack"]) * math.cos(a))
        f = min(1.0, max(0.0, (hips - y) / (hips - cut["tailsHem"])))
        apart = cut["vent"] + cut["tailsPart"] * f * f * (1 - u)
        return (apart + over[0] + (fall[0] - over[0]) * f, y, over[2] + (fall[2] - over[2]) * f)

    def weights(self, y):
        """Whose it is this high up: his waist's and hips' under his coat,
        then each of its own bones' in turn, all that one's half way down
        it and shared evenly near the joints between."""
        waist, hips, joints = self.waist[1], self.hips[1], self.g["joints"]
        out = rig.weights_between("waist", "hips", min(1.0, max(0.0, (waist - y) / (waist - hips))))
        above = self.g["top"]
        for bone, head, foot in zip(self.g["bones"], joints, joints[1:]):
            half = (head + foot) / 2
            out = rig.blend(out, {bone: 1.0}, min(1.0, max(0.0, (above - y) / (above - half))))
            above = half
        return out

    def bones(self):
        """Its bones, down the line the design gives: each from its joint to
        the next, and one at their end, which nothing follows, for the last
        one's spring to hold."""
        g, u, parent, out = self.g, self.g["line"], "hips", []
        ends = [self.at(u, y) for y in (*g["joints"], self.hem(u))]
        for name, head, foot in zip(g["bones"], ends[:-1], ends[1:], strict=True):
            out.append({"name": name, "head": head, "tail": foot, "parent": parent, "humanoid": False})
            parent = name
        return out


def tail(table, garments, js):
    """His left tail, as a closed sheet."""
    cloth, g = Tail(table, garments, js), garments["tails"]
    rows, cols = g["rows"], g["columns"]
    outer = []
    for r in range(rows):
        row = []
        for c in range(cols):
            u = c / (cols - 1)
            down = (r / (rows - 1)) ** g["sweep"]               # its rows closer where it sweeps back
            row.append(cloth.at(u, g["top"] + (cloth.hem(u) - g["top"]) * down))
        outer.append(row)
    return slab(outer, _thick(outer, g["thickness"]), "coat", [[cloth.weights(p[1]) for p in row] for row in outer])


def collar(js, g, top, tag):
    """A collar standing round his neck, open at the front. spread is how
    far its foot turns out, to his sides and to his front and back."""
    columns = 15
    reach = 180.0 - g["gap"]
    turns = [-90.0 + reach * (2 * c / (columns - 1) - 1) for c in range(columns)]
    base, neck_top = js["neckBase"], js["neckTop"]
    outer = []
    for r in range(4):
        v = r / 3                               # 0 at its top, 1 at its foot
        row = []
        for d in turns:
            forward = (math.sin(math.radians(d)) + 1) / 2
            high = top - g["drop"] * forward * forward
            y = high + (g["bottom"] - high) * v
            f = min(1.0, max(0.0, (y - base[1]) / (neck_top[1] - base[1])))
            rx = base[3] + (neck_top[3] - base[3]) * f + g["lift"] + g["spread"][0] * v * v
            rz = base[4] + (neck_top[4] - base[4]) * f + g["lift"] + g["spread"][1] * v * v
            row.append(oval(y, rx, rz, base[2] + (neck_top[2] - base[2]) * f, [d])[0])
        outer.append(row)
    weights = [[dict(rig.ring_weights("neckBase"))] * columns for _ in outer]
    return slab(outer, _thick(outer, g["thickness"]), tag, weights)


def spaced(heights, most):
    """The same heights with more between, none further apart than most."""
    out = [heights[0]]
    for a, b in zip(heights, heights[1:]):
        n = max(1, math.ceil(abs(b - a) / most - 1e-9))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def lapel(garments, front):
    """His left lapel, lying on his coat from the collar to the button it
    folds at: each row is [height, how far out it reaches]."""
    g, torso = garments["lapel"], garments["torso"]
    grid = []
    for y in spaced([row[0] for row in g["rows"]], 0.025):
        inner, outer = opening(torso, y) + 0.001, rows_at(g["rows"], y)[0]
        grid.append([(outer + (inner - outer) * c / 3, y) for c in range(4)])
    return laid(grid, front, g["lift"], "lapel")


def vest(table, garments, over_shirt, over_trousers):
    """His vest's left half: below its V it fills his coat's opening, and
    under the hem it comes to a point."""
    g, cut, torso = garments["vest"], table["garment"], garments["torso"]
    neck_y = table["joints"]["neckBase"][1]
    v = (neck_y + cut["cutaway"]) / 2           # where the model sheet puts the V
    middle = 0.0006                             # its two halves meet at the buttons
    grid = []
    for y in spaced([g["neck"], v, g["bottom"]], 0.03):
        outer = opening(torso, y) - 0.002
        inner = max(middle, outer * g["open"] * (y - v) / (g["neck"] - v))
        grid.append([(outer + (inner - outer) * c / 3, y) for c in range(4)])
    points = [(cut["vestSides"], cut["cutaway"]), (cut["vestPoints"], cut["vestPoint"]),
              (middle, cut["vestPoint"] + g["notch"] * cut["vestPoints"])]
    reach = points[0][0] - points[1][0]         # its columns stand closer where his side turns away
    xs = [points[0][0] - reach * (c / 8) ** 1.5 for c in range(9)] + [points[1][0] / 2, middle]
    below = []
    for r in range(4):
        row = []
        for x in xs:
            a, b = (points[0], points[1]) if x >= points[1][0] else (points[1], points[2])
            foot = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
            row.append((x, g["drop"] + (foot - g["drop"]) * r / 3))
        below.append(row)
    return [laid(grid, over_shirt, g["lift"], "vest"), laid(below, over_trousers, g["lift"], "vest")]


def cravat(garments):
    """His cravat: a knot at his throat and the fall below it. Each row is
    [height, half-width, half-depth, how far forward]; knot says how many
    of the bands between them are the knot's."""
    g = garments["cravat"]
    sides = 12
    turns = [360.0 * n / sides for n in range(sides)]
    k = swell(sides)
    points = [oval(y, rx * k, rz * k, z, turns, g["square"]) for y, rx, rz, z in g["rows"]]
    knot = garments["collars"]["shirt"]["bottom"]           # above his collar's foot it turns with his neck
    weights = [rig.ring_weights("neckBase") if row[0] > knot else {"upperChest": 1.0} for row in g["rows"]]
    m = loops(points, weights, "cravat")
    m.tags[:sides * g["knot"]] = ["knot"] * (sides * g["knot"])
    m.tags[-2] = "knot"                         # its top, which loops() closes first
    return subdivided(m)


def button(x, y, radius, g, coat, over_lapels):
    """A button leaning as his coat does there, on the highest cloth under
    it, so a lapel's edge never covers part of it; its back is sunk into his
    coat."""
    z, weights = coat.at(x, y)
    lean = [(coat.at(x + dx, y + dy)[0] - coat.at(x - dx, y - dy)[0]) / (2 * radius)
            for dx, dy in ((radius, 0.0), (0.0, radius))]

    def ring(r, up):
        points = []
        for n in range(BUTTON_SIDES):
            a = 2 * math.pi * n / BUTTON_SIDES
            dx, dy = radius * r * math.cos(a), radius * r * math.sin(a)
            points.append((x + dx, y + dy, z + lean[0] * dx + lean[1] * dy + up))
        return points

    stand = max(over_lapels.at(px, py)[0] - pz for r in (0.0, 0.5, 1.0) for px, py, pz in ring(r, 0.0))
    return loops([ring(1.0, -0.005), ring(1.0, stand + g["height"] * g["edge"]),
                  ring(g["crown"], stand + g["height"])], [weights] * 3, "button")


# --- all of him ------------------------------------------------------------------------

def parts(table, garments):
    """Every part of him, as (name, mesh), and the rings the table sizes."""
    js, fit = rig.t_pose(table), Fit()

    def cages():                                # whole before they're smoothed, so his middle is as round
        return [subdivided(mirrored(half)) for half in (coat(table, garments, js, fit), trousers(garments, js, fit))]

    for _ in range(PASSES):
        for mesh in cages():
            fit.adjust(mesh)
    body, legs = cages()
    on_coat, on_legs = Front(body), Front(legs)
    folds = lapel(garments, on_coat)
    over_lapels = Front(join([body, folds]))
    collars, cut = garments["collars"], table["garment"]
    buttons = cut["buttons"]
    out = [("coat", body), ("trousers", legs),
           ("shoes", mirrored(subdivided(shoe(garments)), weld=False)),
           ("neck", subdivided(neck(js, table["head"], garments["neck"]))),
           ("head", skull(table, garments["hollow"]["floor"])),
           ("tails", mirrored(tail(table, garments, js), weld=False)),
           ("shirt collar", collar(js, collars["shirt"], cut["collar"] + collars["shirt"]["rise"], "shirt")),
           ("coat collar", collar(js, collars["coat"], cut["collar"], "lapel")),
           ("lapels", mirrored(folds, weld=False))]
    upper, lower = vest(table, garments, on_coat, on_legs)
    out += [("vest", mirrored(upper, weld=False)), ("vest points", mirrored(lower, weld=False)),
            ("cravat", cravat(garments))]
    half = [button(buttons["x"], y, buttons["radius"], garments["button"], on_coat, over_lapels) for y in buttons["y"]]
    out.append(("buttons", mirrored(join(half), weld=False)))
    return out, dict(fit.targets)


def bones(table, garments):
    """Every bone he has, in his T-pose: his rig's, his fingers', and his
    coat's tails'."""
    return (rig.bones(table) + finger_bones(table, garments)
            + rig.both_sides(Tail(table, garments, rig.t_pose(table)).bones()))


def figure(table, garments):
    """All of him as one mesh, its weights tidied to four bones each, and
    the half-widths the table gives each ring it marks."""
    made, targets = parts(table, garments)
    m = join([mesh for _, mesh in made])
    m.weights = [rig.tidy(w) for w in m.weights]
    for name in list(targets):
        if name.endswith("L"):
            targets[rig.mirror_joint(name)] = targets[name]
    return m, targets
