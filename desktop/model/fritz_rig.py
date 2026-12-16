# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A humanoid's rig, his landmarks and his head's egg, as plain geometry
(plan 18, M1).

Everything here is in glTF's axes (y up, +x his left, +z forward) and needs
no Blender, so CI tests it on its own. fritz_body.py models him on it, and
build_fritz.py turns both into Blender data. It is generic: every measure,
and the rig on his landmarks, comes from desktop/model/design/ (all rights
reserved).

A landmark's half-widths are (rx, rz), turned with the limb: down a leg rx
runs across him and rz front to back; along an arm in the T-pose, rx runs up
and down.
"""

import json
import math
from pathlib import Path

DESIGN = Path(__file__).resolve().parent / "design"
DISC_SIDES = 72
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


def mirror_point(p):
    return (-p[0], *p[1:])


def both_sides(left):
    """Some bones of his left side, then the same of his right."""
    return left + [{**b, "name": mirror_bone(b["name"]), "parent": mirror_bone(b["parent"]),
                    "head": mirror_point(b["head"]), "tail": mirror_point(b["tail"])} for b in left]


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
    """Every bone but his fingers' and his tails' (fritz_body.bones has them
    all), his left then his right, then the helpers: name, head, tail,
    parent, and whether it is a VRM humanoid bone. In the T-pose, or (straight=False) with his arms
    where the table puts them."""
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

def weights_between(a, b, f):
    """The weights a ring has a fraction f of the way between two landmarks:
    from the first's share, through the segment's own bone, to the second's."""
    owner = {segment_bone(a, b): 1.0}
    if f <= 0.5:
        return blend(ring_weights(a), owner, f / 0.5)
    return blend(owner, ring_weights(b), (f - 0.5) / 0.5)


def station(js, a, b, f):
    """A ring's place a fraction f of the way between two landmarks: its
    centre, its half-widths (rx, rz) and its weights."""
    ja, jb = js[a], js[b]
    return _lerp(ja[:3], jb[:3], f), *_lerp(ja[3:], jb[3:], f), weights_between(a, b, f)


def egg_half(head, y):
    """The head's half-width and half-depth at height y, as the model sheet
    draws its egg: a half-ellipse above its widest line, and below it a
    cubic curve that narrows to the chin. (0, 0) off either end."""
    top, widest, chin = head["top"], head["widest"], head["chin"]
    upper = (head["width"] / 2, head["depth"] / 2)
    lower = (head["chinWidth"] / 2, head["chinDepth"] / 2)
    if y > top or y < chin:
        return 0.0, 0.0
    if y >= widest:
        k = math.sqrt(max(0.0, 1 - ((y - widest) / (top - widest)) ** 2))
        return upper[0] * k, upper[1] * k

    def curve(a, b, c, d, t):
        return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d

    bend = widest + 0.55 * (chin - widest)
    lo, hi = 0.0, 1.0                       # its height falls as t rises
    for _ in range(50):
        mid = (lo + hi) / 2
        if curve(widest, bend, chin, chin, mid) > y:
            lo = mid
        else:
            hi = mid
    return tuple(curve(u, u, w, 0.0, (lo + hi) / 2) for u, w in zip(upper, lower))


def on_egg(head, origin, toward):
    """Where a line from a point inside the head meets its surface."""
    def inside(s):
        x, y, z = _add(origin, _mul(toward, s))
        if not head["chin"] < y < head["top"]:
            return False
        w, d = egg_half(head, y)
        return (x / w) ** 2 + ((z - head["z"]) / d) ** 2 < 1

    lo, hi = 0.0, head["top"] - head["chin"]
    if not inside(lo):
        raise ValueError(f"{origin} is not inside his head")
    for _ in range(60):
        mid = (lo + hi) / 2
        if inside(mid):
            lo = mid
        else:
            hi = mid
    return _add(origin, _mul(toward, hi))


def face_plane(table):
    """The plane his face's hollow is cut to: (centre, across, up, out). It
    runs through the hollow's top and its bottom where they lie on the egg's
    front, so it leans as his face does."""
    head, hollow = table["head"], table["hollow"]
    ends = []
    for y in (hollow["y"] + hollow["height"] / 2, hollow["y"] - hollow["height"] / 2):
        ends.append((0.0, y, head["z"] + egg_half(head, y)[1]))
    up = _unit(_sub(*ends))
    return _lerp(*ends, 0.5), (1.0, 0.0, 0.0), up, _cross((1.0, 0.0, 0.0), up)


def hollow_rim(table, sides):
    """The hollow's rim, from his left up over the top: the table's oval,
    seen straight on, all of it in the plane his face is cut to."""
    hollow = table["hollow"]
    (_, cy, cz), _, up, _ = face_plane(table)
    out = []
    for k in range(sides):
        th = 2 * math.pi * k / sides
        y = hollow["y"] + hollow["height"] / 2 * math.sin(th)
        out.append((hollow["width"] / 2 * math.cos(th), y, cz + (y - cy) * up[2] / up[1]))
    return out


def smooth(t):
    return t * t * (3 - 2 * t)


def hung(layer, hang, turn, r):
    """Where a ring's point goes when it hangs under the middle: `turn`
    degrees round from the ring's bottom (his left is more) and `r` out.
    Both in the disc's units, (right, up) from its middle as he is seen from
    the front. The ring is laid along an arc, its bottom at the arc's middle
    and either side of it toward an end, and shrinks to nothing toward its
    top: as its picture turns, its marks come in small at one end and go out
    at the other. What is outward on the ring is downward on the arc."""
    far, side = abs(turn), math.copysign(1.0, turn)
    gone = min(1.0, max(0.0, (far - hang["keep"]) / (hang["gone"] - hang["keep"])))
    out = (r - sum(layer["band"]) / 2) * hang["size"] * (1.0 - smooth(gone))
    radius = hang["round"]
    bend = side * min(1.0, far / hang["gone"]) * hang["half"] / radius
    return (radius + out) * math.sin(bend), radius - hang["low"] - (radius + out) * math.cos(bend)


def lays_out(change):
    """Whether what an expression does to a layer lays it out anew."""
    return "hang" in change or "stretch" in change


def disc(table, face, layer, change={}):
    """A glyph layer's own piece of the disc: flat, the layer's gap behind
    the hollow's rim, leaning as his face does, and only as much of it as
    the layer spans, so those behind show through the middle. Its UVs are
    the whole disc's, centred on (0.5, 0.5). It is cut at its top, where a
    ring parts to hang. `change` is what an expression does to the layer:
    hung or stretched, it has the same faces and UVs. Returns (verts, faces,
    uvs)."""
    centre, across, up, out = face_plane(table)
    centre = _sub(centre, _mul(out, layer["gap"]))
    size, (inner, outer) = face["discRadius"] / 0.5, layer["span"]
    row = DISC_SIDES + 1
    round_ = [(360 * k / DISC_SIDES - 180, r) for r in ([outer, inner] if inner else [outer]) for k in range(row)]
    at = [(r * math.sin(math.radians(turn)), -r * math.cos(math.radians(turn))) for turn, r in round_]
    if not inner:
        at.append((0.0, 0.0))
    wide, tall = change.get("stretch", (1.0, 1.0))
    put = [(u * wide, v * tall) for u, v in at] if "hang" not in change else [hung(layer, change["hang"], turn, r) for turn, r in round_]
    verts = [_add(centre, _add(_mul(across, u * size), _mul(up, v * size))) for u, v in put]
    faces = [(k, k + 1, row + k + 1, row + k) if inner else (k, k + 1, row) for k in range(DISC_SIDES)]
    return verts, faces, [(0.5 + u, 0.5 + v) for u, v in at]

