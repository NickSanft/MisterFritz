"""Plan 18, M4: his clips' files (desktop/model/fritz_clips.py).

No Blender in them, so the committed files are built again here and
compared. How they look on him is the desk's to check, on his own body
(desktop/src/avatar/acts.test.ts).
"""

import importlib.util
import io
import json
import math
import struct
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "model"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, MODEL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "path", [str(MODEL), *sys.path]):
        spec.loader.exec_module(mod)
    return mod


clips = _module("fritz_clips")
WHY = "build his clips again: python desktop/model/fritz_clips.py"


def turned(q, v):
    """The point `v`, turned by the quaternion `q`."""
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


class Read:
    """A .vrma, read back."""

    def __init__(self, data):
        magic, version, length = struct.unpack_from("<4sII", data)
        assert (magic, version, length) == (b"glTF", 2, len(data))
        size, kind = struct.unpack_from("<I4s", data, 12)
        assert kind == b"JSON" and size % 4 == 0
        self.json = json.loads(data[20:20 + size])
        size2, kind = struct.unpack_from("<I4s", data, 20 + size)
        assert kind == b"BIN\0" and 28 + size + size2 == len(data)
        self.bin = data[28 + size:]
        self.names = [n["name"] for n in self.json["nodes"]]

    def values(self, accessor):
        a = self.json["accessors"][accessor]
        view = self.json["bufferViews"][a["bufferView"]]
        wide = {"SCALAR": 1, "VEC4": 4}[a["type"]]
        assert a["componentType"] == 5126 and view["byteLength"] == 4 * wide * a["count"]
        flat = struct.unpack_from(f"<{wide * a['count']}f", self.bin, view["byteOffset"])
        return list(flat) if wide == 1 else list(zip(*[iter(flat)] * 4))

    def turns(self):
        """Each bone's [(time, quaternion)]."""
        (animation,) = self.json["animations"]
        out = {}
        for c in animation["channels"]:
            s = animation["samplers"][c["sampler"]]
            assert c["target"]["path"] == "rotation" and s["interpolation"] == "LINEAR"
            out[self.names[c["target"]["node"]]] = list(zip(self.values(s["input"]), self.values(s["output"]), strict=True))
        return out


class TestTheCommittedFiles(unittest.TestCase):
    def test_they_are_what_the_design_says(self):
        self.assertEqual(clips.stale(clips.build(), clips.OUT), [], WHY)
        self.assertEqual(clips.OUT, ROOT / "desktop" / "public" / "anims")

    def test_every_one_is_his_and_whole(self):
        said = clips.rig.load("clips.json")
        bones = [b for b in clips.body.bones(clips.rig.load("proportions.json"), clips.rig.load("garments.json")) if b["humanoid"]]
        for name, clip in said["clips"].items():
            with self.subTest(clip=name):
                f = Read((clips.OUT / f"{name}.vrma").read_bytes())
                ext = f.json["extensions"]["VRMC_vrm_animation"]
                self.assertEqual(f.json["extensionsUsed"], ["VRMC_vrm_animation"])
                self.assertEqual(ext["specVersion"], "1.0")
                self.assertEqual({b: f.names[n["node"]] for b, n in ext["humanoid"]["humanBones"].items()},
                                 {b["name"]: b["name"] for b in bones})
                self.assertEqual(set(ext), {"specVersion", "humanoid"}, "no expressions, and nowhere to look")
                self.assertIn("All rights reserved", f.json["asset"]["copyright"])
                # His T-pose: each bone where his body has it, none turned.
                at, todo = {}, [(n, (0, 0, 0)) for n in f.json["scenes"][0]["nodes"]]
                for n, start in todo:
                    node = f.json["nodes"][n]
                    self.assertEqual(set(node) - {"children"}, {"name", "translation"})
                    at[node["name"]] = tuple(a + b for a, b in zip(start, node["translation"]))
                    todo += [(c, at[node["name"]]) for c in node.get("children", [])]
                for b in bones:
                    self.assertLess(math.dist(at[b["name"]], b["head"]), 1e-4, b["name"])
                for bone, samples in f.turns().items():
                    times = [t for t, _ in samples]
                    self.assertEqual(times[0], 0)
                    self.assertAlmostEqual(times[-1], clip["seconds"], places=5)
                    self.assertLess(max(b - a for a, b in zip(times, times[1:])),
                                    1.01 / clips.RATE if len(times) > 2 else math.inf)
                    for _, q in samples:
                        self.assertAlmostEqual(math.hypot(*q), 1, places=5)
                    # One that doesn't move isn't written out at every frame.
                    self.assertTrue(len(times) == 2 or len({q for _, q in samples}) > 2, bone)

    def test_his_legs_stay_clear_of_his_tails(self):
        """His tails meet his legs only along their bones, so a clip may take
        a leg only so far back, or out (desktop/model/README.md)."""
        for name in clips.rig.load("clips.json")["clips"]:
            for bone, samples in Read((clips.OUT / f"{name}.vrma").read_bytes()).turns().items():
                if not bone.endswith("UpperLeg"):
                    continue
                for t, q in samples:
                    x, y, z = turned(q, (0, -1, 0))
                    back, out = math.degrees(math.atan2(-z, -y)), math.degrees(math.atan2(abs(x), -y))
                    self.assertTrue(back < 30 and out < 5, f"{name}: {bone} at {t:.2f} s, {back:.0f}° back and {out:.0f}° out")


class TestTheTurns(unittest.TestCase):
    def test_a_turn_is_about_x_then_y_then_z_in_its_own_axes(self):
        for turn, point, to in (
            ((math.pi / 2, 0, 0), (0, 1, 0), (0, 0, 1)),
            ((0, math.pi / 2, 0), (0, 0, 1), (1, 0, 0)),
            ((0, 0, math.pi / 2), (1, 0, 0), (0, 1, 0)),
            # As three.js's "XYZ": the last is laid on first.
            ((math.pi / 2, math.pi / 2, 0), (1, 0, 0), (0, 1, 0)),
            ((math.pi / 2, 0, math.pi / 2), (1, 0, 0), (0, 0, 1)),
            ((0, math.pi / 2, math.pi / 2), (0, 1, 0), (0, 0, 1)),
        ):
            with self.subTest(turn=turn):
                self.assertLess(math.dist(turned(clips.quaternion(turn), point), to), 1e-12)

    def test_half_way_is_half_the_turn_the_short_way_round(self):
        none, right = clips.quaternion((0, 0, 0)), clips.quaternion((0, 0, 1))
        half = clips.quaternion((0, 0, 0.5))
        for there in (right, tuple(-c for c in right)):
            self.assertLess(math.dist(clips.slerp(none, there, 0.5), half), 1e-12)
        self.assertEqual(clips.slerp(none, none, 0.5), none)

    def test_it_starts_and_stops_gently(self):
        self.assertEqual([clips.ease(f) for f in (0, 0.5, 1)], [0, 0.5, 1])
        steps = [clips.ease((i + 1) / 100) - clips.ease(i / 100) for i in range(100)]
        self.assertTrue(all(s > 0 for s in steps))
        self.assertLess(max(steps[0], steps[-1]), 2e-5)
        self.assertLess(max(steps), 0.019)

    def test_before_between_and_after_its_keys(self):
        a, b = clips.quaternion((0, 0, 0)), clips.quaternion((1, 0, 0))
        keys = [(1, a), (2, b), (3, b), (4, a)]
        for t, want in ((0, a), (1, a), (1.5, clips.quaternion((0.5, 0, 0))), (2, b), (2.5, b), (4, a), (9, a)):
            self.assertLess(math.dist(clips.turn_at(keys, t), want), 1e-12, t)


class TestWhatItRefuses(unittest.TestCase):
    KNOWN = {"head", "chest"}

    def checked(self, *moves, seconds=2):
        return clips.checked("nod", {"seconds": seconds, "moves": list(moves)}, {"head": [0.5, 0, 0]}, self.KNOWN)

    def test_a_sound_one_goes_by_its_poses_and_how_he_stands(self):
        got = self.checked({"keys": [[0, "stands"], [1, "down"]], "poses": {"down": {"head": [1, 0, 0], "chest": [0, 1, 0]}}})
        self.assertEqual(got, {
            "chest": [(0, (0, 0, 0, 1)), (1, clips.quaternion((0, 1, 0)))],
            "head": [(0, clips.quaternion((0.5, 0, 0))), (1, clips.quaternion((1, 0, 0)))],
        })

    def test_it_says_what_is_wrong(self):
        down = {"down": {"head": [1, 0, 0]}}
        nod = {"keys": [[0, "stands"], [1, "down"]], "poses": down}
        for moves, why in (
            ([{"keys": [[0, "down"]], "poses": down}], "one after another"),
            ([{"keys": [[1, "stands"], [1, "down"]], "poses": down}], "one after another"),
            ([{"keys": [[-1, "stands"], [1, "down"]], "poses": down}], "one after another"),
            ([{"keys": [[0, "stands"], [2.5, "down"]], "poses": down}], "within its 2 s"),
            ([{"keys": [[0, "stands"], [1, "up"]], "poses": down}], "up doesn't say how \\['head'\\] turn"),
            ([{"keys": [[0, "up"], [1, "down"]], "poses": {**down, "up": {"chest": [0, 0, 0]}}}], "doesn't say how"),
            ([{"keys": nod["keys"], "poses": {"down": {"tail": [0, 0, 0]}}}], "he has no tail"),
            ([nod, nod], "head is in two moves"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, f"nod: .*{why}"):
                self.checked(*moves)


class TestTheCommand(unittest.TestCase):
    def run_it(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            return clips.main([str(a) for a in args]), out.getvalue()

    def test_it_writes_them_and_tells_when_they_are_stale(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "new" / "anims"
            code, said = self.run_it("--check", "--out", out)
            self.assertEqual(code, 1)
            self.assertIn("bow.vrma, listen.vrma", said)
            self.assertFalse(out.exists(), "--check writes nothing")
            self.assertEqual(self.run_it("--out", out)[0], 0)
            self.assertEqual(self.run_it("--check", "--out", out), (0, "2 clips, up to date.\n"))
            bow = out / "bow.vrma"
            bow.write_bytes(bow.read_bytes()[:-1] + b"!")
            (out / "jig.vrma").write_bytes(b"")
            self.assertEqual(self.run_it("--check", "--out", out), (1, "Not up to date: bow.vrma, jig.vrma\n"))
            code, said = self.run_it("--out", out)
            self.assertIn("jig.vrma is none of his clips", said)
            self.assertEqual(clips.stale(clips.build(), out), ["jig.vrma"], "left for a person to take away")


if __name__ == "__main__":
    unittest.main()
