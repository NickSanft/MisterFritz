# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""What of him swings, worked out from design/springs.json before Blender
sees it (plan 18, M2c): the capsules his legs are to it, and each chain of
bones with its springs' settings and how far each may turn. No Blender, so
CI tests it.

A joint's limit is a VRM spherical one (VRMC_springBone_limit): a bone may
turn so far up or down (its pitch) and to either side (its yaw) of a middle.
His tails hang near one corner of what they may do, not in its middle:
behind them is room, before them his legs, and beside each the other. So
the middle is turned away from where they hang."""

import math

import fritz_rig as rig


def colliders(table, springs):
    """Each capsule, his left side's then his right's: its group, the bone
    it goes with, its two ends in his T-pose, and its radius."""
    js, out = rig.t_pose(table), []
    for group, capsules in springs["colliders"].items():
        for side in (lambda n: n, _right):
            for bone, start, end, radius in capsules:
                out.append({"group": group, "bone": side(bone), "from": tuple(js[side(start)][:3]),
                            "to": tuple(js[side(end)][:3]), "radius": radius})
    return out


def _right(name):
    """A bone's name, or a landmark's, on his right."""
    return rig.mirror_bone(rig.mirror_joint(name))


def limit(back, forward, left, right):
    """Lets a bone hanging down turn this far each way (degrees): its pitch
    and its yaw to either side of their middle, and the turn from where it
    hangs to that middle, as a quaternion (w, x, y, z). Every bone runs
    along its own y, and one hanging has x to his left and z behind him: so
    the turn is back about x, then to his left about z, which keeps where
    it hangs exactly on the edge when it has no room on a side."""
    pitch, yaw = math.radians(back - forward) / 4, math.radians(left - right) / 4      # halves: a quaternion's
    (cp, sp), (cy, sy) = (math.cos(pitch), math.sin(pitch)), (math.cos(yaw), math.sin(yaw))
    return {"pitch": math.radians(back + forward) / 2, "yaw": math.radians(left + right) / 2,
            "rotation": (cy * cp, cy * sp, -sy * sp, -sy * cp)}


def chains(springs):
    """Each chain, his left side's then his right's: its name, the groups it
    meets, and its joints from the top: each bone and its settings. The last
    joint, the end, has no spring of its own."""
    out = []
    for s in springs["springs"]:
        for side, left, right in ((lambda n: n, "out", "in"), (_right, "in", "out")):
            joints = [{"bone": side(bone), "radius": radius, "stiffness": stiffness, "gravity": gravity,
                       "drag": drag, "limit": limit(*turns)}
                      for bone, radius, stiffness, gravity, drag, *turns in zip(
                          s["bones"][:-1], s["radius"], s["stiffness"], s["gravity"], s["drag"],
                          s["back"], s["forward"], s[left], s[right], strict=True)]
            out.append({"name": side(s["bones"][0]), "against": list(s["against"]),
                        "joints": joints, "end": side(s["bones"][-1])})
    return out
