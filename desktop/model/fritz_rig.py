# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A humanoid's rig and block-out shape, as plain geometry (plan 18, M1).

Everything here is in glTF's axes (y up, +x his left, +z forward) and needs
no Blender, so CI tests it on its own; build_fritz.py turns it into Blender
data. It is generic: every measure, and the rig on his landmarks, comes from
desktop/model/design/ (all rights reserved).

The shape is lofted: an elliptical ring at each landmark of each chain, two
more inside each segment so joints can bend, and caps at the ends. A ring's
half-widths are the landmark's (rx, rz), turned with the limb: down a leg rx
runs across him and rz front to back; along an arm in the T-pose, rx runs up
and down. The head is an egg of rings from crown to chin.
"""

import json
import math
from pathlib import Path

DESIGN = Path(__file__).resolve().parent / "design"
DOWN = (0.0, -1.0, 0.0)
SIDES = 16          # vertices round each ring
BETWEEN = 2         # rings added inside each segment, for bending
EGG_UPPER = 5       # rings from the widest line up to the crown
EGG_LOWER = 6       # and down to the chin
DISC_SIDES = 48
DISC_GAP = 0.002    # the glyph disc stands this far in front of the face
MAX_INFLUENCES = 4

# His rig on his landmarks (design/rig.json, all rights reserved): the
# bones of his left side and middle, as (bone, head point, tail point,
# parent); the helper bones, as (bone, share): a copy of a bone, parented as
# it is, that turns by that share of its turn through a Copy Rotation
# constraint, so the joint keeps its girth (plan 18, How the scripts model
# him); how each landmark's ring is shared among the bones meeting there;
# and the arm, from the shoulder out, straightened along x for the T-pose.
# His right mirrors his left throughout.
_RIG = json.loads((DESIGN / "rig.json").read_text(encoding="utf-8"))
RIG = [tuple(b) for b in _RIG["bones"]]
HELPERS = [tuple(h) for h in _RIG["helpers"]]
RING_WEIGHTS = _RIG["ringWeights"]
ARM = list(_RIG["tPoseArm"])


def load(name, design=DESIGN):
    return json.loads((Path(design) / name).read_text(encoding="utf-8"))


# --- names and mirroring ---------------------------------------------------

def mirror_joint(name):
    return name[:-1] + "R" if name.endswith("L") else name


def mirror_bone(name):
    return "right" + name[len("left"):] if name.startswith("left") else name


def helper_name(bone):
    return bone + "Helper"


# --- small vector helpers ----------------------------------------------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _length(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _length(a)
    if n < 1e-12:
        raise ValueError("a segment of no length has no direction")
    return _mul(a, 1.0 / n)


def _lerp(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


def _rotate(v, axis, angle):
    """Rodrigues: v turned by angle round the unit axis."""
    c, s = math.cos(angle), math.sin(angle)
    return _add(_add(_mul(v, c), _mul(_cross(axis, v), s)), _mul(axis, _dot(axis, v) * (1 - c)))


def frame(tangent):
    """The ring's two axes for a limb running along tangent: the turn that
    takes straight down onto it, applied to x (rx's axis) and z (rz's).
    Their cross product is the tangent, so faces built round them face out."""
    t = _unit(tangent)
    c = max(-1.0, min(1.0, _dot(DOWN, t)))
    if c > 1 - 1e-12:
        return (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    if c < -1 + 1e-12:          # straight up: half a turn round z
        return (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    axis = _unit(_cross(DOWN, t))
    angle = math.acos(c)
    return _rotate((1.0, 0.0, 0.0), axis, angle), _rotate((0.0, 0.0, 1.0), axis, angle)


# --- landmarks -------------------------------------------------------------

def landmarks(table):
    """Every landmark where the table puts it, arms down, his right mirrored
    from his left. Values are [x, y, z, rx, rz]."""
    return _mirrored({name: list(j) for name, j in table["joints"].items()})


def t_pose(table):
    """Every landmark, his right mirrored from his left, with each arm
    straightened out sideways at the shoulder's height: the VRM rest pose.
    Each arm segment keeps its length. Values are [x, y, z, rx, rz]."""
    js = {name: list(j) for name, j in table["joints"].items()}
    x, y, z = js[ARM[0]][:3]
    for prev, name in zip(ARM, ARM[1:]):
        length = _length(_sub(table["joints"][name][:3], table["joints"][prev][:3]))
        x += length
        js[name][:3] = [x, y, z]
    return _mirrored(js)


def _mirrored(js):
    out = {}
    for name, j in js.items():
        out[name] = j
        if name.endswith("L"):
            out[mirror_joint(name)] = [-j[0], *j[1:]]
    return out


def point(name, js, table):
    """A named point: a landmark, or one of the two the rig adds."""
    head = table["head"]
    if name == "crown":
        return (0.0, head["top"], head["z"])
    if name in ("clavicleL", "clavicleR"):
        shoulder = js["shoulderL" if name == "clavicleL" else "shoulderR"]
        side = 1.0 if name == "clavicleL" else -1.0
        return (side * js["neckBase"][3], shoulder[1], shoulder[2])
    return tuple(js[name][:3])


# --- the rig ---------------------------------------------------------------

def bones(table, straight=True):
    """Every bone, his left then his right, then the helpers: name, head,
    tail, parent, and whether it is a VRM humanoid bone. In the T-pose, or
    (straight=False) with his arms where the table puts them."""
    js = t_pose(table) if straight else landmarks(table)
    left = [(n, h, t, p) for n, h, t, p in RIG]
    right = [(mirror_bone(n), mirror_joint(h), mirror_joint(t), p and mirror_bone(p))
             for n, h, t, p in RIG if n.startswith("left")]
    out = [{"name": n, "head": point(h, js, table), "tail": point(t, js, table),
            "parent": p, "humanoid": True} for n, h, t, p in left + right]
    by_name = {b["name"]: b for b in out}
    for bone, _ in HELPERS:
        for name in (bone, mirror_bone(bone)):
            source = by_name[name]
            out.append({"name": helper_name(name), "head": source["head"], "tail": source["tail"],
                        "parent": source["parent"], "humanoid": False})
    return out


def helpers():
    """(helper, the bone it copies, its share of the turn), both sides."""
    return [(helper_name(n), n, share) for bone, share in HELPERS for n in (bone, mirror_bone(bone))]


def ring_weights(joint):
    if joint in RING_WEIGHTS:
        return dict(RING_WEIGHTS[joint])
    left = joint[:-1] + "L" if joint.endswith("R") else None
    if left in RING_WEIGHTS:
        return {mirror_bone(b): w for b, w in RING_WEIGHTS[left].items()}
    raise ValueError(f"no ring weights for {joint!r}: add it to design/rig.json's ringWeights")


def segment_bone(a, b):
    """The bone a segment between two landmarks belongs to: the one both
    rings share most, else the bone that ends at the second."""
    wa, wb = ring_weights(a), ring_weights(b)
    shared = [n for n in wa if n in wb]
    if shared:
        return max(shared, key=lambda n: (wa[n] + wb[n], -shared.index(n)))
    for name, _, tail, _ in RIG:
        for n, t in ((name, tail), (mirror_bone(name), mirror_joint(tail))):
            if t == b:
                return n
    raise ValueError(f"no bone for the segment {a}-{b}")


def blend(wa, wb, f):
    out = {}
    for name, w in wa.items():
        out[name] = out.get(name, 0.0) + w * (1 - f)
    for name, w in wb.items():
        out[name] = out.get(name, 0.0) + w * f
    return out


def tidy(weights):
    """At most four influences, largest first (ties by name), summing to 1."""
    kept = sorted(((w, n) for n, w in weights.items() if w > 1e-9), key=lambda p: (-p[0], p[1]))
    kept = kept[:MAX_INFLUENCES]
    total = sum(w for w, _ in kept)
    return {n: w / total for w, n in kept}


# --- the shape ---------------------------------------------------------------

def chains(table):
    out = []
    for chain in table["chains"]:
        out.append(list(chain))
        if any(n.endswith("L") for n in chain):
            out.append([mirror_joint(n) for n in chain])
    return out


def chain_rings(chain, js):
    """A ring at each landmark and BETWEEN more inside each segment:
    (centre, rx, rz, tangent, weights)."""
    pos = [tuple(js[n][:3]) for n in chain]
    dirs = [_unit(_sub(b, a)) for a, b in zip(pos, pos[1:])]
    rings = []
    for i, name in enumerate(chain):
        if 0 < i < len(chain) - 1:
            tangent = _add(dirs[i - 1], dirs[i])
        else:
            tangent = dirs[min(i, len(dirs) - 1)]
        rings.append((pos[i], js[name][3], js[name][4], tangent, ring_weights(name)))
        if i == len(chain) - 1:
            break
        nxt = chain[i + 1]
        owner = {segment_bone(name, nxt): 1.0}
        for k in range(1, BETWEEN + 1):
            f = k / (BETWEEN + 1)
            if f <= 0.5:
                w = blend(ring_weights(name), owner, f / 0.5)
            else:
                w = blend(owner, ring_weights(nxt), (f - 0.5) / 0.5)
            rings.append((_lerp(pos[i], pos[i + 1], f), js[name][3] + (js[nxt][3] - js[name][3]) * f,
                          js[name][4] + (js[nxt][4] - js[name][4]) * f, dirs[i], w))
    return rings


def egg_half(head, y):
    """The head's half-width and half-depth at height y: an ellipse above
    its widest line, narrowing below it to the chin's point."""
    w, d = head["width"] / 2, head["depth"] / 2
    if y >= head["widest"]:
        u = (y - head["widest"]) / (head["top"] - head["widest"])
        k = math.sqrt(max(0.0, 1 - u * u))
        return w * k, d * k
    u = (head["widest"] - y) / (head["widest"] - head["chin"])
    k = math.sqrt(max(0.0, 1 - u * u))
    return ((w - (w - head["chinWidth"] / 2) * u) * k, (d - (d - head["chinDepth"] / 2) * u) * k)


def egg_rings(table):
    head = table["head"]
    ys = [head["widest"] + (head["top"] - head["widest"]) * i / EGG_UPPER for i in range(EGG_UPPER - 1, 0, -1)]
    ys.append(head["widest"])
    ys += [head["widest"] - (head["widest"] - head["chin"]) * i / EGG_LOWER for i in range(1, EGG_LOWER)]
    return [((0.0, y, head["z"]), *egg_half(head, y), DOWN, {"head": 1.0}) for y in ys]


def loft(rings, start_cap, end_cap, verts, faces, weights):
    """Rings into a tube, appended to verts/faces/weights. A cap is a point
    (and its weights) the end ring closes onto."""
    base = len(verts)
    for centre, rx, rz, tangent, w in rings:
        a1, a2 = frame(tangent)
        for k in range(SIDES):
            th = 2 * math.pi * k / SIDES
            verts.append(_add(centre, _add(_mul(a1, rx * math.cos(th)), _mul(a2, rz * math.sin(th)))))
            weights.append(tidy(w))
    for i in range(len(rings) - 1):
        r0, r1 = base + i * SIDES, base + (i + 1) * SIDES
        for k in range(SIDES):
            k1 = (k + 1) % SIDES
            faces.append((r0 + k, r0 + k1, r1 + k1, r1 + k))
    for cap, ring, flip in ((start_cap, 0, True), (end_cap, len(rings) - 1, False)):
        c = len(verts)
        verts.append(cap[0])
        weights.append(tidy(cap[1]))
        r = base + ring * SIDES
        for k in range(SIDES):
            k1 = (k + 1) % SIDES
            faces.append((c, r + k1, r + k) if flip else (c, r + k, r + k1))


def body(table):
    """The grey mannequin: (verts, faces, weights), one tube per chain and
    the head's egg, in glTF axes."""
    js = t_pose(table)
    verts, faces, weights = [], [], []
    for chain in chains(table):
        rings = chain_rings(chain, js)
        loft(rings, (rings[0][0], rings[0][4]), (rings[-1][0], rings[-1][4]), verts, faces, weights)
    head = table["head"]
    loft(egg_rings(table), ((0.0, head["top"], head["z"]), {"head": 1.0}),
         ((0.0, head["chin"], head["z"]), {"head": 1.0}), verts, faces, weights)
    return verts, faces, weights


def disc(table, face):
    """The glyph disc: a flat fan in front of the face's hollow, facing
    forward, its UVs centred on (0.5, 0.5). Returns (verts, faces, uvs).

    It stands clear of the egg over its whole height, not only at its
    centre: the egg is deepest at its widest line, which the disc may span."""
    head, hollow = table["head"], table["hollow"]
    y = hollow["y"]
    r = face["discRadius"]
    deepest = min(max(head["widest"], y - r), y + r)
    z = head["z"] + egg_half(head, deepest)[1] + DISC_GAP
    verts, uvs = [(0.0, y, z)], [(0.5, 0.5)]
    for k in range(DISC_SIDES):
        th = 2 * math.pi * k / DISC_SIDES
        verts.append((r * math.cos(th), y + r * math.sin(th), z))
        uvs.append((0.5 + 0.5 * math.cos(th), 0.5 + 0.5 * math.sin(th)))
    faces = [(0, 1 + k, 1 + (k + 1) % DISC_SIDES) for k in range(DISC_SIDES)]
    return verts, faces, uvs
