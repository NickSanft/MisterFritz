# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""Build his clips: design/clips.json to a VRM Animation file each, in
desktop/public/anims (plan 18, His animations).

    python desktop/model/fritz_clips.py            write them
    python desktop/model/fritz_clips.py --check    say whether they are up to date

No Blender: a clip is only how each bone is turned and when, and how much
shows of what he works with (fritz_props.py), so CI builds them again and
compares (tests/test_model_clips.py). Standard library only.

A .vrma is a glTF binary whose nodes are his bones in the T-pose, none of
them turned, and whose one animation turns them; an expression is a node
besides, whose place along x is how much of it shows. The desk's
three-vrm-animation lays it on whatever model he wears.

A clip may be another as in a mirror (`mirrors`): each bone of one side
the other's, turned so. Each bone's axes are the world's at the T-pose,
with x across him, so a turn about x is the same in a mirror and one about
y or z goes the other way.
"""

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fritz_body as body  # noqa: E402
import fritz_props  # noqa: E402
import fritz_rig as rig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "public" / "anims"
STANDS = "stands"
# Samples a second: what lies between two is turned straight from one to the
# next, so this is as often as he is drawn.
RATE = 30
# Seconds what he works with takes to come or to go, at the least: much of it
# is lit, and nothing on him flashes.
SLOWEST_FLASH = 1 / 3


# --- turns -------------------------------------------------------------------

def quaternion(turn):
    """A turn about x, then y, then z, as three.js's Euler "XYZ" has it."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(a / 2), math.sin(a / 2)) for a in turn)
    return (sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz, cx * cy * cz - sx * sy * sz)


def slerp(a, b, f):
    """`f` of the way from one to the other, by the shorter way round."""
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0:
        b, dot = tuple(-x for x in b), -dot
    if dot > 1 - 1e-9:
        return a
    angle = math.acos(dot)
    wa, wb = math.sin((1 - f) * angle), math.sin(f * angle)
    return tuple((wa * x + wb * y) / math.sin(angle) for x, y in zip(a, b))


def ease(f):
    """0 to 1, starting and stopping gently: speed and its change are both
    nothing at either end, so no limb jerks."""
    return f * f * f * (f * (f * 6 - 15) + 10)


def between(a, b, f):
    return a + (b - a) * f


def along(keys, n, f):
    """`f` of the way from one key of what shows to the next, where it goes
    on through one or both of them without stopping: at the speed, there,
    that the keys to either side have between them, or less where that would
    take it past a key."""
    def speed(i):
        if not through(keys[i]) or turns(keys, i):
            return 0
        (t0, a), (t1, b), (t2, c) = (key[:2] for key in keys[i - 1:i + 2])
        # Within three times the slope to either side, it never turns back.
        return math.copysign(min(abs((c - a) / (t2 - t0)), 3 * abs((b - a) / (t1 - t0)), 3 * abs((c - b) / (t2 - t1))), c - a)

    (t0, a), (t1, b) = keys[n][:2], keys[n + 1][:2]
    u, v = (speed(i) * (t1 - t0) for i in (n, n + 1))
    return a + f * (u + f * (3 * (b - a) - 2 * u - v + f * (u + v - 2 * (b - a))))


def turns(keys, i):
    """Whether what shows goes back from key `i`, or stays: no further on."""
    before, at_, after = (key[1] for key in keys[i - 1:i + 2])
    return (at_ - before) * (after - at_) <= 0


def through(key):
    """Whether what shows goes on through a key: one that says so."""
    return len(key) > 2


# --- mirrors -----------------------------------------------------------------

SIDE = re.compile(r"^(left|right)(?=[A-Z])")


def other_side(name):
    """The bone on his other side: rightHand for leftHand; one in his
    middle is itself."""
    return SIDE.sub(lambda m: "right" if m[1] == "left" else "left", name)


def mirror(turn):
    """A turn as in a mirror across his middle: about x the same, about y
    and z the other way."""
    x, y, z = turn
    return [x, -y + 0.0, -z + 0.0]


def resolved(said, sided=frozenset()):
    """Each clip by its name, one that `mirrors` another made from it: the
    same keys and what it brings out, each bone's poses its mirror's. Raises
    where one can't be: what it mirrors mirrors nothing itself, a bone it
    turns has to stand as its mirror does, and it brings out nothing that
    is on one side of him (`sided`), which would stay on that side."""
    stands, out = said["stands"], {}
    for name, clip in said["clips"].items():
        if "mirrors" not in clip:
            out[name] = clip
            continue
        of = said["clips"].get(clip["mirrors"])
        if set(clip) != {"mirrors"} or of is None or "mirrors" in of:
            raise ValueError(f"{name}: a mirror says only which of his clips it mirrors, one that mirrors none")
        if set(of.get("shows", {})) & set(sided):
            raise ValueError(f"{name}: {sorted(set(of['shows']) & set(sided))} would stay on the same side of him")
        moves = []
        for move in of["moves"]:
            for bone in sorted({b for pose in move["poses"].values() for b in pose}):
                stood, its = stands.get(bone, (0, 0, 0)), stands.get(other_side(bone), (0, 0, 0))
                if any(abs(a - b) > 1e-9 for a, b in zip(mirror(stood), its)):
                    raise ValueError(f"{name}: he doesn't stand with {other_side(bone)} as {bone} in a mirror")
            moves.append({"keys": move["keys"],
                          "poses": {p: {other_side(b): mirror(t) for b, t in pose.items()} for p, pose in move["poses"].items()}})
        out[name] = {**of, "moves": moves}
    return out


# --- clips -------------------------------------------------------------------

def at(keys, t, mix=slerp):
    """How a bone is turned at `t`, by its keys: [(time, quaternion)]. Or
    with `between`, how much of something shows: [(time, share)], and a
    third part to a key if it goes on through it."""
    if t <= keys[0][0]:
        return keys[0][1]
    for n, ((t0, a, *on), (t1, b, *more)) in enumerate(zip(keys, keys[1:])):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return along(keys, n, f) if on or more else mix(a, b, ease(f))
    return keys[-1][1]


def in_turn(name, clip, what, keys):
    """Raises unless there are keys, one after another, within the clip."""
    times = [t for t, *_ in keys]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])) or times[0] < 0 or times[-1] > clip["seconds"]:
        raise ValueError(f"{name}: {what}'s keys must come one after another, within its {clip['seconds']} s: {times}")


def shown(name, clip, known):
    """How much shows, and when, of each of the expressions the clip brings
    out. Raises, saying what is wrong with it."""
    for what, keys in clip.get("shows", {}).items():
        if what not in known:
            raise ValueError(f"{name}: he works with no {what}")
        in_turn(name, clip, what, keys)
        if any(not 0 <= share <= 1 for _, share, *_ in keys):
            raise ValueError(f"{name}: {what} shows from 0 to 1: {keys}")
        if any(key[2:] not in ([], ["on"]) for key in keys) or through(keys[0]) or through(keys[-1]):
            raise ValueError(f"{name}: {what} may go \"on\" through a key between its first and its last: {keys}")
        stops = [key[:2] for i, key in enumerate(keys) if not through(key) or turns(keys, i)]
        if any(a != b and t1 - t0 < SLOWEST_FLASH for (t0, a), (t1, b) in zip(stops, stops[1:])) or any(
                abs(b - a) * SLOWEST_FLASH > t1 - t0 for (t0, a, *_), (t1, b, *_) in zip(keys, keys[1:])):
            raise ValueError(f"{name}: {what} comes or goes in less than {SLOWEST_FLASH:.2f} s: {keys}")
    return {what: [tuple(k) for k in keys] for what, keys in clip.get("shows", {}).items()}


def checked(name, clip, stands, known):
    """Each bone the clip turns, and its keys. Raises, saying what is wrong
    with it."""
    out = {}
    for move in clip["moves"]:
        in_turn(name, clip, "a move", move["keys"])
        poses = move["poses"]
        turned = {bone for pose in poses.values() for bone in pose}
        for _, pose in move["keys"]:
            if pose != STANDS and turned - poses.get(pose, {}).keys():
                raise ValueError(f"{name}: {pose} doesn't say how {sorted(turned - poses.get(pose, {}).keys())} turn")
        for bone in sorted(turned):
            if bone not in known:
                raise ValueError(f"{name}: he has no {bone}")
            if bone in out:
                raise ValueError(f"{name}: {bone} is in two moves")
            out[bone] = [(t, quaternion(stands.get(bone, (0, 0, 0)) if pose == STANDS else poses[pose][bone]))
                         for t, pose in move["keys"]]
    return out


def tracks(clip, keys, mix=slerp):
    """Each bone's times and turns, sampled: the first and the last only, of
    one that never moves. Or with `between`, each expression's and how much
    of it shows."""
    n = round(clip["seconds"] * RATE)
    times = [i * clip["seconds"] / n for i in range(n + 1)]
    out = {}
    for what, ks in keys.items():
        still = all(v == ks[0][1] for _, v, *_ in ks)
        out[what] = [(t, at(ks, t, mix)) for t in (times if not still else (0, clip["seconds"]))]
    return out


def vrma(name, clip, stands, bones, copyright, expressions=()):
    """The clip's file, as bytes: the same for the same design, whatever
    machine makes it (each number is rounded first)."""
    keys = checked(name, clip, stands, {b["name"] for b in bones})
    shows = shown(name, clip, expressions)
    index = {b["name"]: i for i, b in enumerate(bones)}
    nodes = []
    for b in bones:
        from_ = next(p["head"] for p in bones if p["name"] == b["parent"]) if b["parent"] else (0, 0, 0)
        node = {"name": b["name"], "translation": [round(a - o, 6) for a, o in zip(b["head"], from_)]}
        children = [index[c["name"]] for c in bones if c["parent"] == b["name"]]
        nodes.append({**node, "children": children} if children else node)
    for what in shows:
        index[what] = len(nodes)
        nodes.append({"name": what})
    data, views, accessors, samplers, channels, shared = b"", [], [], [], [], {}

    def accessor(values, kind, **more):
        nonlocal data
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": 4 * len(values)})
        data += struct.pack(f"<{len(values)}f", *values)
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "type": kind,
                          "count": len(values) // {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[kind], **more})
        return len(accessors) - 1

    def channel(what, path, kind, samples):
        times = tuple(round(t, 6) for t, _ in samples)
        if times not in shared:
            shared[times] = accessor(times, "SCALAR", min=[times[0]], max=[times[-1]])
        values = accessor([round(c, 6) + 0.0 for _, v in samples for c in v], kind)
        samplers.append({"input": shared[times], "output": values, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": index[what], "path": path}})

    for bone, samples in tracks(clip, keys).items():
        channel(bone, "rotation", "VEC4", samples)
    for what, samples in tracks(clip, shows, between).items():
        channel(what, "translation", "VEC3", [(t, (share, 0, 0)) for t, share in samples])
    gltf = {
        "asset": {"version": "2.0", "generator": "Mister Fritz desktop/model/fritz_clips.py", "copyright": copyright},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": {
            "specVersion": "1.0",
            "humanoid": {"humanBones": {b["name"]: {"node": index[b["name"]]} for b in bones}},
            **({"expressions": {"custom": {what: {"node": index[what]} for what in shows}}} if shows else {}),
        }},
        "scene": 0, "scenes": [{"nodes": [index[n] for n in (*(b["name"] for b in bones if not b["parent"]), *shows)]}], "nodes": nodes,
        "animations": [{"name": name, "samplers": samplers, "channels": channels}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}],
    }
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(data))
            + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data)


def build(design=rig.DESIGN):
    """Every clip's file, by its name."""
    said = rig.load("clips.json", design)
    table, garments = rig.load("proportions.json", design), rig.load("garments.json", design)
    bones = [b for b in body.bones(table, garments) if b["humanoid"]]
    copyright = rig.load("meta.json", design)["copyright"]
    face = rig.load("face.json", design)
    props = fritz_props.props(rig.load("props.json", design), face, table, garments)
    expressions = [*face["flares"], *(name for prop in props for name in prop.morphs)]
    sided = {name for prop in props if SIDE.match(prop.bone) for name in prop.morphs}
    return {f"{name}.vrma": vrma(name, clip, said["stands"], bones, copyright, expressions)
            for name, clip in resolved(said, sided).items()}


def stale(files, out):
    """The names in `out` that aren't what they should be, or shouldn't be
    there."""
    there = {p.name for p in out.glob("*")} if out.is_dir() else set()
    return sorted(there - files.keys() | {n for n, b in files.items() if n not in there or (out / n).read_bytes() != b})


def main(argv=None):
    p = argparse.ArgumentParser(description="Build his clips from design/clips.json.")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--check", action="store_true", help="write nothing; exit 1 if any file isn't up to date")
    args = p.parse_args(argv)
    files = build()
    if args.check:
        wrong = stale(files, args.out)
        print(f"Not up to date: {', '.join(wrong)}" if wrong else f"{len(files)} clips, up to date.")
        return 1 if wrong else 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name in stale(files, args.out):
        if name not in files:
            print(f"{name} is none of his clips: take it away yourself.")
    for name, data in files.items():
        (args.out / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
