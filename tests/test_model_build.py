"""Plan 18, M1 to M3: the build scripts in desktop/model/, without Blender.

CI never runs Blender. What it can check is everything the scripts decide
before Blender sees it: the pinned tools, the command's order, the rig and
its weights, his head's egg, his glyphs, and the licences. His clothed
body has its own tests (test_model_body.py), and so have his clips
(test_model_clips.py) and what he works with (test_model_props.py). The headless export itself is
proved by hand (desktop/model/README.md) and recorded in the commit.
"""

import ast
import copy
import importlib.util
import io
import itertools
import json
import logging
import math
import re
import struct
import subprocess
import sys
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "model"
PLAN = ROOT / "plans" / "18-fritz-model.md"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, MODEL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rig = _module("fritz_rig")
glyphs = _module("fritz_glyphs")
palette = _module("fritz_palette")
with mock.patch.object(sys, "path", [str(MODEL), *sys.path]):
    springs = _module("fritz_springs")
run = _module("run")


def _build_module():
    """build_fritz.py, imported against a stand-in bpy: its own checks run
    before Blender builds anything, and those are tested here."""
    bpy = types.ModuleType("bpy")
    bpy.app = types.SimpleNamespace(version=(5, 2, 5), version_string="5.2.5 LTS")
    with mock.patch.dict(sys.modules, {"bpy": bpy, "addon_utils": types.ModuleType("addon_utils"),
                                       "mathutils": mock.MagicMock()}), \
            mock.patch.object(sys, "path", list(sys.path)):
        spec = importlib.util.spec_from_file_location("build_fritz", MODEL / "build_fritz.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, bpy


build, fake_bpy = _build_module()

REQUIRED = ["hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm",
            "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg",
            "rightLowerLeg", "rightFoot"]


def table():
    return rig.load("proportions.json")


def face():
    return rig.load("face.json")


def dist(a, b):
    return math.dist(a, b)


class TestTheScriptsAreGpl(unittest.TestCase):
    """The owner's answer 6: generic scripts GPL-3.0-or-later, his design
    data reserved (tested with the sheet, in test_model_sheet)."""

    def test_every_script_says_so_first(self):
        scripts = sorted(p for p in MODEL.rglob("*.py") if "design" not in p.relative_to(MODEL).parts)
        self.assertGreaterEqual(len(scripts), 4)
        for f in scripts:
            with self.subTest(script=f.name):
                lines = f.read_text(encoding="utf-8").splitlines()
                self.assertEqual(lines[0], "# SPDX-License-Identifier: GPL-3.0-or-later")
                self.assertRegex(lines[1], r"^# Copyright \(C\) \d{4} \S")

    def test_the_licence_is_beside_them(self):
        text = (MODEL / "COPYING").read_text(encoding="utf-8")
        self.assertIn("GNU GENERAL PUBLIC LICENSE", text.splitlines()[0])
        self.assertIn("Version 3, 29 June 2007", text.splitlines()[1])
        self.assertIn("END OF TERMS AND CONDITIONS", text)


class TestTheToolsArePinned(unittest.TestCase):
    """Blender 5.2.5 and the VRM add-on 4.10.5, by name and hash, the same
    in the plan, the README and the scripts."""

    def test_the_readme_repeats_the_plans_hashes(self):
        plan = PLAN.read_text(encoding="utf-8")
        readme = (MODEL / "README.md").read_text(encoding="utf-8")
        hashes = re.findall(r"sha256 `([0-9a-f]{64})`", plan)
        self.assertEqual(len(hashes), 2)
        for h in hashes:
            self.assertIn(h, readme)
        for name in ("blender-5.2.5-windows-x64.zip", "VRM_Addon_for_Blender-Extension-4_10_5.zip"):
            self.assertIn(name, plan)
            self.assertIn(name, readme)

    def test_the_build_pins_the_plans_versions(self):
        tree = ast.parse((MODEL / "build_fritz.py").read_text(encoding="utf-8"))
        values = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and t.id in ("BLENDER", "ADDON", "TOLERANCE")}
        self.assertEqual(values, {"BLENDER": (5, 2, 5), "ADDON": "4.10.5", "TOLERANCE": 0.00055})

    def test_run_looks_where_the_readme_unpacks_them(self):
        readme = (MODEL / "README.md").read_text(encoding="utf-8")
        for folder in ("blender-5.2.5", "vrm-addon-4.10.5"):
            self.assertIn(folder, readme)
            self.assertIn(folder, (MODEL / "run.py").read_text(encoding="utf-8"))


class TestTheCommand(unittest.TestCase):
    def test_the_exit_code_is_set_before_the_script_runs(self):
        """Blender runs arguments in order: after --python, a failed build
        would exit 0."""
        cmd = run.command("blender.exe", "build_fritz.py", "addon", ["--out", "x.vrm"])
        self.assertEqual(cmd[cmd.index("--python-exit-code") + 1], "1")
        self.assertLess(cmd.index("--python-exit-code"), cmd.index("--python"))
        for flag in ("--background", "--factory-startup", "-noaudio", "--offline-mode", "--disable-autoexec"):
            self.assertLess(cmd.index(flag), cmd.index("--python"), flag)
        self.assertEqual(cmd[0], "blender.exe")
        self.assertEqual(cmd[cmd.index("--python"):], ["--python", "build_fritz.py", "--", "--addon-dir", "addon",
                                                        "--out", "x.vrm"])

    def tools(self, d):
        blender = Path(d) / "blender.exe"
        blender.write_bytes(b"")
        addon = Path(d) / "addon"
        (addon / "io_scene_vrm").mkdir(parents=True)
        (addon / "io_scene_vrm" / "blender_manifest.toml").write_text('version = "4.10.5"\n', encoding="utf-8")
        return blender, addon

    def test_it_passes_the_rest_on_and_returns_blenders_code(self):
        with TemporaryDirectory() as d:
            blender, addon = self.tools(d)
            done = subprocess.CompletedProcess([], 7)
            with mock.patch.object(run.subprocess, "run", return_value=done) as ran:
                code = run.main(["--blender", str(blender), "--addon-dir", str(addon), "--check", "f.vrm"])
            self.assertEqual(code, 7)
            cmd = ran.call_args.args[0]
            self.assertEqual(cmd[0], str(blender))
            self.assertEqual(cmd[cmd.index("--python") + 1], str(MODEL / "build_fritz.py"))
            self.assertEqual(cmd[-4:], ["--addon-dir", str(addon), "--check", "f.vrm"])

    def test_it_runs_the_review(self):
        with TemporaryDirectory() as d:
            blender, addon = self.tools(d)
            with mock.patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)) as ran:
                code = run.main(["--blender", str(blender), "--addon-dir", str(addon), "--script", "review.py",
                                 "--out-dir", "o"])
            self.assertEqual(code, 1)
            cmd = ran.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--python") + 1], str(MODEL / "review.py"))
            self.assertEqual(cmd[-4:], ["--addon-dir", str(addon), "--out-dir", "o"])

    def refused(self, *argv):
        err = io.StringIO()
        with mock.patch.object(run.subprocess, "run") as ran, redirect_stderr(err):
            code = run.main(list(argv))
        ran.assert_not_called()
        return code, err.getvalue()

    def test_it_says_where_the_tools_are_missing(self):
        with TemporaryDirectory() as d:
            blender, addon = self.tools(d)
            code, err = self.refused("--blender", str(Path(d) / "none.exe"), "--addon-dir", str(addon))
            self.assertEqual(code, 2)
            self.assertIn("No Blender at", err)
            self.assertIn("README", err)
            code, err = self.refused("--blender", str(blender), "--addon-dir", str(Path(d) / "none"))
            self.assertEqual(code, 2)
            self.assertIn("No VRM add-on in", err)

    def test_it_runs_only_this_folders_scripts(self):
        with TemporaryDirectory() as d:
            blender, addon = self.tools(d)
            for script in ("../scripts/model_sheet.py", "nope.py", "README.md", "design",
                           "fritz_rig.py", "fritz_glyphs.py", "run.py", "./build_fritz.py"):
                with self.subTest(script=script):
                    code, err = self.refused("--blender", str(blender), "--addon-dir", str(addon),
                                             "--script", script)
                    self.assertEqual(code, 2)
                    self.assertIn("No build script", err)


def manifest(folder, version):
    addon = Path(folder) / f"addon-{version}"
    (addon / "io_scene_vrm").mkdir(parents=True, exist_ok=True)
    (addon / "io_scene_vrm" / "blender_manifest.toml").write_text(f'version = "{version}"\n', encoding="utf-8")
    return addon


def glb(images):
    """A minimal binary glTF holding these images."""
    views, at = [], 0
    for im in images:
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(im)})
        at += len(im)
    doc = json.dumps({"bufferViews": views, "images": [{"bufferView": i} for i in range(len(images))]}).encode()
    doc += b" " * (-len(doc) % 4)
    binary = b"".join(images)
    binary += b"\0" * (-len(binary) % 4)
    body = struct.pack("<II", len(doc), 0x4E4F534A) + doc + struct.pack("<II", len(binary), 0x004E4942) + binary
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


class TestTheBuildChecksFirst(unittest.TestCase):
    """What build_fritz.py refuses before Blender builds anything."""

    def setUp(self):
        fake_bpy.app.version = (5, 2, 5)

    def test_it_refuses_any_other_blender_or_add_on(self):
        with TemporaryDirectory() as d:
            build.pinned(manifest(d, "4.10.5"))
            with self.assertRaisesRegex(RuntimeError, "VRM add-on 4.10.5, not 4.10.4"):
                build.pinned(manifest(d, "4.10.4"))
            fake_bpy.app.version = (5, 2, 4)
            with self.assertRaisesRegex(RuntimeError, "Blender 5.2.5"):
                build.pinned(manifest(d, "4.10.5"))

    def main(self, addon, *args):
        return build.main(["blender.exe", "--background", "--", "--addon-dir", str(addon), *args])

    def test_it_checks_the_versions_and_the_bone_before_building(self):
        with TemporaryDirectory() as d, mock.patch.object(build, "enable_addon") as enabled, \
                mock.patch.object(build, "build") as built:
            with self.assertRaisesRegex(RuntimeError, "4.10.5"):
                self.main(manifest(d, "4.10.4"), "--out", "x.vrm")
            with self.assertRaisesRegex(RuntimeError, r"--omit-bone Hips: no humanoid bone of that name"):
                self.main(manifest(d, "4.10.5"), "--out", "x.vrm", "--omit-bone", "Hips")
            enabled.assert_not_called()
            built.assert_not_called()
            for bone in ("leftIndexDistal", "hips"):
                with self.assertRaisesRegex(RuntimeError, "stopped before exporting"):
                    self.main(manifest(d, "4.10.5"), "--out", "x.vrm", "--omit-bone", bone, "--fail")
                self.assertEqual(built.call_args.args[-1], bone)
            self.assertEqual(enabled.call_count, 2)
            self.assertEqual(list(built.call_args.args[:7]), [rig.load(f"{name}.json") for name in
                             ("proportions", "garments", "face", "palette", "springs", "props", "meta")])

    def test_check_compares_the_images_byte_for_byte(self):
        a = glb([b"\x89PNG-one", b"\x89PNG-two"])
        self.assertEqual(build.images(a), [b"\x89PNG-one", b"\x89PNG-two"])
        self.assertEqual(build.same_images(a, glb([b"\x89PNG-one", b"\x89PNG-two"])), [])
        self.assertEqual(build.same_images(a, glb([b"\x89PNG-one", b"\x89PNG-tw0"])),
                         ["image 1 differs (8 bytes, now 8)"])
        self.assertEqual(build.same_images(a, glb([b"\x89PNG-one"])), ["2 images, now 1"])
        with self.assertRaisesRegex(RuntimeError, "not a binary glTF"):
            build.images(b"{}")

    def test_the_add_ons_lines_still_reach_stderr(self):
        """It adds no handler of its own; logging's last resort prints them
        only while no handler listens, so Heard prints them itself."""
        heard = build.Heard(echo=True)
        record = logging.LogRecord("io_scene_vrm", 30, "", 0, "[VRM Add-on:WARNING]   - %s",
                                                 ("No hips",), None)
        err = io.StringIO()
        with redirect_stderr(err):
            heard.emit(record)
        self.assertEqual(err.getvalue(), "[VRM Add-on:WARNING]   - No hips\n")
        self.assertEqual(heard.findings, ["No hips"])
        quiet = build.Heard(echo=False)
        err = io.StringIO()
        with redirect_stderr(err):
            quiet.emit(record)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(quiet.findings, ["No hips"])


class TestTheRig(unittest.TestCase):
    def setUp(self):
        self.t = table()
        self.bones = rig.bones(self.t)
        self.by = {b["name"]: b for b in self.bones}

    def test_it_is_a_vrm_humanoid(self):
        humanoid = [b["name"] for b in self.bones if b["humanoid"]]
        self.assertEqual(len(humanoid), len(set(humanoid)))
        for name in REQUIRED + ["chest", "upperChest", "neck", "leftShoulder", "rightShoulder"]:
            self.assertIn(name, humanoid)
        for b in self.bones:
            with self.subTest(bone=b["name"]):
                self.assertTrue(b["parent"] is None or b["parent"] in self.by)
                self.assertGreater(dist(b["head"], b["tail"]), 0.01)
        self.assertEqual([b["name"] for b in self.bones if b["parent"] is None], ["hips"])

    def test_he_stands_in_an_exact_t_pose(self):
        js = rig.t_pose(self.t)
        for side, sign in (("L", 1), ("R", -1)):
            arm = [n[:-1] + side for n in rig.ARM]
            for prev, name in zip(arm, arm[1:]):
                with self.subTest(joint=name):
                    self.assertEqual(js[name][1:3], js[arm[0]][1:3])        # level with the shoulder
                    self.assertGreater(sign * (js[name][0] - js[prev][0]), 0)  # outward
                    left = [n[:-1] + "L" for n in (prev, name)]
                    self.assertAlmostEqual(dist(js[name][:3], js[prev][:3]),
                                           dist(self.t["joints"][left[1]][:3], self.t["joints"][left[0]][:3]))
        for name in ("hipL", "kneeL", "ankleL", "chest", "neckTop"):
            self.assertEqual(js[name], self.t["joints"][name])

    def test_the_bones_run_between_his_landmarks(self):
        js = rig.t_pose(self.t)
        self.assertEqual(self.by["leftUpperArm"]["head"], tuple(js["shoulderL"][:3]))
        self.assertEqual(self.by["leftUpperArm"]["tail"], tuple(js["elbowL"][:3]))
        self.assertEqual(self.by["rightLowerLeg"]["tail"], tuple(js["ankleR"][:3]))
        self.assertEqual(self.by["head"]["tail"], (0.0, self.t["head"]["top"], self.t["head"]["z"]))
        clavicle = self.by["leftShoulder"]["head"]
        self.assertEqual(clavicle, (self.t["joints"]["neckBase"][3], js["shoulderL"][1], js["shoulderL"][2]))

    def test_his_right_mirrors_his_left(self):
        for b in self.bones:
            if b["name"].startswith("left"):
                r = self.by["right" + b["name"][4:]]
                with self.subTest(bone=b["name"]):
                    for end in ("head", "tail"):
                        self.assertEqual(r[end], (-b[end][0] + 0.0, b[end][1], b[end][2]))
                    self.assertEqual(r["parent"], rig.mirror_bone(b["parent"]))

    def test_his_rig_is_design_data(self):
        """The bones on his landmarks and the ring weights are his design
        (design/rig.json); the GPL script names no bone but the head."""
        data = rig.load("rig.json")
        self.assertEqual(rig.RIG, [tuple(b) for b in data["bones"]])
        self.assertEqual(rig.HELPERS, [tuple(h) for h in data["helpers"]])
        self.assertEqual(rig.RING_WEIGHTS, data["ringWeights"])
        self.assertEqual(rig.ARM, data["tPoseArm"])
        source = (MODEL / "fritz_rig.py").read_text(encoding="utf-8")
        for name, *_ in data["bones"]:
            if name != "head":
                self.assertNotIn(f'"{name}"', source)

    def test_the_helpers_copy_their_bone_and_turn_half_as_far(self):
        self.assertEqual(rig.helpers(), [("leftUpperArmHelper", "leftUpperArm", 0.5),
                                         ("rightUpperArmHelper", "rightUpperArm", 0.5),
                                         ("leftLowerArmHelper", "leftLowerArm", 0.5),
                                         ("rightLowerArmHelper", "rightLowerArm", 0.5)])
        for helper, source, _ in rig.helpers():
            h, s = self.by[helper], self.by[source]
            self.assertEqual((h["head"], h["tail"], h["parent"]), (s["head"], s["tail"], s["parent"]))
            self.assertFalse(h["humanoid"])


class TestWhatSwings(unittest.TestCase):
    """design/springs.json, worked out for the VRM file."""

    def setUp(self):
        self.t, self.s = table(), rig.load("springs.json")

    @staticmethod
    def turned(back=0.0, left=0.0):
        """Where a bone points that hung along its y and has been turned this
        far back and to his left (degrees)."""
        b, a = math.radians(back), math.radians(left)
        return (math.sin(a), math.cos(a) * math.cos(b), math.cos(a) * math.sin(b))

    @staticmethod
    def past(limit, d):
        """How far a direction is past a spherical limit (degrees), as
        VRMC_springBone_limit reads it: in the limit's own space, its pitch
        is about x from y, and its yaw is how far it leans to x."""
        w, *q = limit["rotation"]
        q = [-c for c in q]                                     # the way back
        t = [2 * c for c in (q[1] * d[2] - q[2] * d[1], q[2] * d[0] - q[0] * d[2], q[0] * d[1] - q[1] * d[0])]
        x, y, z = (d[k] + w * t[k] + (q[(k + 1) % 3] * t[(k + 2) % 3] - q[(k + 2) % 3] * t[(k + 1) % 3]) for k in range(3))
        return max(math.degrees(abs(math.atan2(z, y)) - limit["pitch"]), math.degrees(abs(math.asin(x)) - limit["yaw"]))

    def test_a_bone_may_turn_as_far_as_the_design_says_each_way(self):
        for back, forward, left, right in ((50, 0, 6, 0.5), (35, 4, 1, 8), (20, 20, 5, 5), (30, 0, 0, 0)):
            limit = springs.limit(back, forward, left, right)
            with self.subTest(back=back, forward=forward, left=left, right=right):
                self.assertAlmostEqual(sum(c * c for c in limit["rotation"]), 1.0)
                self.assertLess(self.past(limit, self.turned()), 1e-6)          # it can always hang
                for way in ({"back": back}, {"back": -forward}, {"left": left}, {"left": -right}):
                    ((axis, far),) = way.items()
                    self.assertAlmostEqual(self.past(limit, self.turned(**way)), 0.0, delta=0.1)
                    further = {axis: far + math.copysign(3.0, far or -1.0)}
                    self.assertGreater(self.past(limit, self.turned(**further)), 2.5)

    def test_his_legs_are_capsules_from_joint_to_joint_on_both_sides(self):
        js, made = rig.t_pose(self.t), springs.colliders(self.t, self.s)
        self.assertEqual([(c["group"], c["bone"]) for c in made],
                         [("legs", f"{side}{leg}Leg") for side in ("left", "right") for leg in ("Upper", "Lower")])
        for c, (start, end, widest) in zip(made, [("hip", "knee", "hip"), ("knee", "ankle", "calf")] * 2):
            side = "L" if c["bone"].startswith("left") else "R"
            self.assertEqual((c["from"], c["to"]), (tuple(js[start + side][:3]), tuple(js[end + side][:3])))
            self.assertGreater(c["radius"], js[end + side][4])          # about as thick as his leg is there
            self.assertLess(c["radius"], js[widest + side][4])

    def test_each_tail_is_a_chain_and_his_right_mirrors_his_left(self):
        left, right = springs.chains(self.s)
        (said,) = self.s["springs"]
        self.assertEqual([j["bone"] for j in left["joints"]] + [left["end"]], said["bones"])
        self.assertEqual((left["name"], right["name"]), ("leftTail1", "rightTail1"))
        self.assertEqual(right["end"], "rightTailEnd")
        for n, (a, b) in enumerate(zip(left["joints"], right["joints"], strict=True)):
            self.assertEqual(b["bone"], rig.mirror_bone(a["bone"]))
            for key in ("radius", "stiffness", "gravity", "drag"):
                self.assertEqual(a[key], said[key][n])
                self.assertEqual(b[key], a[key])
            back, forward, out, inward = (said[key][n] for key in ("back", "forward", "out", "in"))
            self.assertEqual(a["limit"], springs.limit(back, forward, out, inward))     # out is to his left
            self.assertEqual(b["limit"], springs.limit(back, forward, inward, out))
        self.assertEqual((left["against"], right["against"]), (["legs"], ["legs"]))

    def test_a_setting_for_each_bone_or_it_is_refused(self):
        for key in ("radius", "stiffness", "gravity", "drag", "back", "forward", "out", "in"):
            said = copy.deepcopy(self.s)
            said["springs"][0][key].pop()
            with self.subTest(missing=key), self.assertRaises(ValueError):
                springs.chains(said)


class TestTheWeights(unittest.TestCase):
    """How a ring between two landmarks is shared among their bones."""

    def setUp(self):
        self.t = table()

    def assertWeights(self, got, want):
        self.assertEqual(set(got), set(want))
        for bone, w in want.items():
            self.assertAlmostEqual(got[bone], w, msg=bone)

    def test_a_ring_goes_from_one_joint_to_the_bone_to_the_next_joint(self):
        shoulder, elbow = rig.ring_weights("shoulderL"), rig.ring_weights("elbowL")
        self.assertWeights(rig.weights_between("shoulderL", "elbowL", 0.0), shoulder)
        self.assertWeights({b: w for b, w in rig.weights_between("shoulderL", "elbowL", 0.5).items() if w},
                           {"leftUpperArm": 1.0})
        self.assertWeights(rig.weights_between("shoulderL", "elbowL", 0.25),
                           {"leftShoulder": 0.125, "leftUpperArmHelper": 0.25, "leftUpperArm": 0.625})
        self.assertWeights(rig.weights_between("shoulderL", "elbowL", 0.75),
                           {"leftUpperArm": 0.525, "leftLowerArmHelper": 0.45, "leftLowerArm": 0.025})
        self.assertWeights({b: w for b, w in rig.weights_between("shoulderL", "elbowL", 1.0).items() if w}, elbow)

    def test_a_station_lies_between_its_landmarks(self):
        js = rig.t_pose(self.t)
        a, b = js["kneeR"], js["calfR"]
        centre, rx, rz, weights = rig.station(js, "kneeR", "calfR", 0.25)
        for got, want in zip((*centre, rx, rz), (p + (q - p) * 0.25 for p, q in zip(a, b))):
            self.assertAlmostEqual(got, want)
        self.assertEqual(max(weights, key=weights.get), "rightLowerLeg")

    def test_a_segment_belongs_to_the_bone_its_ends_share(self):
        self.assertEqual(rig.segment_bone("elbowL", "wristL"), "leftLowerArm")
        self.assertEqual(rig.segment_bone("ankleR", "heelR"), "rightFoot")
        self.assertEqual(rig.segment_bone("neckBase", "upperChest"), "upperChest")
        # sharing nothing, it belongs to the bone that ends where it does
        self.assertEqual(rig.segment_bone("neckBase", "shoulderL"), "leftShoulder")
        self.assertEqual(rig.segment_bone("neckBase", "shoulderR"), "rightShoulder")

    def test_a_segment_shared_twice_goes_to_the_larger_share(self):
        with mock.patch.dict(rig.RING_WEIGHTS, {"ribs": {"chest": 0.3, "spine": 0.7},
                                                "waist": {"chest": 0.4, "spine": 0.6}}):
            self.assertEqual(rig.segment_bone("ribs", "waist"), "spine")
        with mock.patch.dict(rig.RING_WEIGHTS, {"ribs": {"chest": 0.5, "spine": 0.5},
                                                "waist": {"chest": 0.5, "spine": 0.5}}):
            self.assertEqual(rig.segment_bone("ribs", "waist"), "chest")    # a tie: the first named

    def test_a_landmark_with_no_weights_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "elbowTipL"):
            rig.weights_between("elbowL", "elbowTipL", 0.5)

    def test_the_tidy_weights_keep_four_largest(self):
        self.assertEqual(rig.tidy({"a": 0.1, "b": 0.4, "c": 0.2, "d": 0.2, "e": 0.1}),
                         {"b": 0.4 / 0.9, "c": 0.2 / 0.9, "d": 0.2 / 0.9, "a": 0.1 / 0.9})
        self.assertEqual(rig.tidy({"x": 2.0, "y": 0.0}), {"x": 1.0})


class TestTheEgg(unittest.TestCase):
    def setUp(self):
        self.t = table()
        self.head = self.t["head"]

    def test_it_narrows_to_his_chin_and_his_crown(self):
        head = self.head
        self.assertEqual(rig.egg_half(head, head["widest"]), (head["width"] / 2, head["depth"] / 2))
        self.assertEqual(rig.egg_half(head, head["top"]), (0.0, 0.0))
        for got in rig.egg_half(head, head["chin"]):
            self.assertAlmostEqual(got, 0.0, places=6)
        for y in (head["top"] + 0.001, head["chin"] - 0.001):
            self.assertEqual(rig.egg_half(head, y), (0.0, 0.0))
        up = (head["top"] + head["widest"]) / 2
        self.assertAlmostEqual(rig.egg_half(head, up)[0], head["width"] / 2 * math.sqrt(0.75))
        self.assertAlmostEqual(rig.egg_half(head, up)[1], head["depth"] / 2 * math.sqrt(0.75))
        for y in (1.69, 1.72, 1.76):
            wider, narrower = rig.egg_half(head, y + 0.01), rig.egg_half(head, y)
            self.assertTrue(wider[0] > narrower[0] and wider[1] > narrower[1])

    def test_a_line_from_inside_meets_its_surface(self):
        head = self.head
        middle = (0.0, 1.775, head["z"])
        for toward in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.6, 0.0, 0.8), (0.0, -0.6, -0.8)):
            x, y, z = rig.on_egg(head, middle, toward)
            w, d = rig.egg_half(head, y)
            with self.subTest(toward=toward):
                if toward == (0.0, 1.0, 0.0):
                    self.assertAlmostEqual(y, head["top"])
                elif toward == (0.0, -1.0, 0.0):
                    self.assertAlmostEqual(y, head["chin"])
                else:
                    self.assertAlmostEqual((x / w) ** 2 + ((z - head["z"]) / d) ** 2, 1.0, places=6)
        with self.assertRaisesRegex(ValueError, "not inside"):
            rig.on_egg(head, (0.0, 1.5, 0.0), (0.0, 1.0, 0.0))

    def test_his_face_is_cut_to_a_plane_through_the_hollows_top_and_bottom(self):
        hollow = self.t["hollow"]
        centre, across, up, out = rig.face_plane(self.t)
        for y in (hollow["y"] + hollow["height"] / 2, hollow["y"] - hollow["height"] / 2):
            p = (0.0, y, self.head["z"] + rig.egg_half(self.head, y)[1])       # on the egg
            self.assertAlmostEqual(rig._dot(rig._sub(p, centre), out), 0.0)
        self.assertGreater(out[2], 0.9)             # it faces forward
        self.assertLess(out[1], 0.0)                # and a little down
        for a, b in ((across, up), (up, out), (out, across)):
            self.assertAlmostEqual(rig._dot(a, b), 0.0)
        self.assertEqual(across, (1.0, 0.0, 0.0))

    def test_the_hollows_rim_is_the_tables_oval_in_that_plane(self):
        hollow = self.t["hollow"]
        centre, _, _, out = rig.face_plane(self.t)
        rim = rig.hollow_rim(self.t, 40)
        self.assertEqual(len(rim), 40)
        for p in rim:
            self.assertAlmostEqual(rig._dot(rig._sub(p, centre), out), 0.0)
            self.assertAlmostEqual((p[0] / (hollow["width"] / 2)) ** 2
                                   + ((p[1] - hollow["y"]) / (hollow["height"] / 2)) ** 2, 1.0)
        self.assertAlmostEqual(rim[0][0], hollow["width"] / 2)        # from his left, up over the top
        self.assertGreater(rim[10][1], rim[0][1])


def layer(f, name):
    return next(x for x in f["layers"] if x["name"] == name)


class TestTheGlyphDiscs(unittest.TestCase):
    def test_each_lies_in_the_hollow_behind_its_rim_facing_out(self):
        t, f = table(), face()
        centre, across, up, out = rig.face_plane(t)
        hollow = t["hollow"]
        for one in f["layers"]:
            verts, faces, uvs = rig.disc(t, f, one)
            inner, outer = one["span"]
            size = f["discRadius"] / 0.5
            middle = rig._sub(centre, rig._mul(out, one["gap"]))
            self.assertTrue(0 < one["gap"] < hollow["inset"])           # clear of the hollow's floor
            reach = set()
            for p, (u, v) in zip(verts, uvs):
                d = rig._sub(p, middle)
                self.assertAlmostEqual(rig._dot(d, out), 0.0)
                self.assertLess((p[0] / (hollow["width"] / 2)) ** 2
                                + ((p[1] - hollow["y"]) / (hollow["height"] / 2)) ** 2, 1.0)    # inside the rim
                self.assertAlmostEqual(u, 0.5 + rig._dot(d, across) / size)
                self.assertAlmostEqual(v, 0.5 + rig._dot(d, up) / size)
                reach.add(round(math.hypot(u - 0.5, v - 0.5), 6))
            self.assertEqual(reach, {inner, outer}, one["name"])
            area = 0.0
            for corners in faces:
                a, b, c = (verts[n] for n in corners[:3])
                self.assertGreater(rig._dot(rig._cross(rig._sub(b, a), rig._sub(c, a)), out), 0)
                flat = [uvs[n] for n in corners]
                area += sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(flat, flat[1:] + flat[:1])) / 2
            whole = rig.DISC_SIDES / 2 * math.sin(2 * math.pi / rig.DISC_SIDES)      # of a disc that many-sided
            self.assertAlmostEqual(area, whole * (outer ** 2 - inner ** 2))

    def test_the_nearer_leave_the_middle_to_those_behind(self):
        layers = face()["layers"]
        for near, far in zip(layers, layers[1:]):
            self.assertLess(near["gap"], far["gap"])
            self.assertEqual(near["span"][0], far["span"][1])
        self.assertEqual(layers[-1]["span"][0], 0.0)


class TestTheRingLaidOutAnew(unittest.TestCase):
    """The smile he is pleased with, the frown he is weary with, and the tall
    oval he is alarmed with."""

    def setUp(self):
        self.t, self.f = table(), face()
        self.ring = layer(self.f, "GlyphRing")
        self.hangs = {name: changes["GlyphRing"]["hang"] for name, changes in self.f["expressions"].items() if "hang" in changes.get("GlyphRing", {})}

    def test_a_smile_bends_up_at_its_ends_and_a_frown_down(self):
        self.assertEqual(set(self.hangs), {"happy", "sad"})
        mid = sum(self.ring["band"]) / 2
        for name, hang in self.hangs.items():
            at = lambda turn, r=mid, hang=hang: rig.hung(self.ring, hang, turn, r)     # noqa: E731
            x, y = at(0)
            self.assertAlmostEqual(x, 0.0)
            self.assertAlmostEqual(y, -hang["low"])
            run = [at(turn) for turn in range(0, hang["gone"] + 1)]
            self.assertAlmostEqual(sum(dist(a, b) for a, b in zip(run, run[1:])), hang["half"], places=3)
            way = 1 if name == "happy" else -1
            for a, b in zip(run, run[1:]):
                self.assertLess(a[0], b[0])                             # his left is more
                self.assertGreater(way * (b[1] - a[1]), 0, name)
            for turn in (20, 60, 130):
                (x, y), (u, v) = at(turn), at(-turn)
                self.assertAlmostEqual(u, -x)
                self.assertAlmostEqual(v, y)

    def test_its_marks_point_down_and_shrink_to_nothing_at_its_ends(self):
        inner, outer = self.ring["span"]
        for hang in self.hangs.values():
            at = lambda turn, r, hang=hang: rig.hung(self.ring, hang, turn, r)         # noqa: E731
            self.assertLess(at(0, outer)[1], at(0, inner)[1])
            tall = [dist(at(turn, inner), at(turn, outer)) for turn in range(0, 181)]
            for turn, got in enumerate(tall):
                if turn <= hang["keep"]:
                    self.assertAlmostEqual(got, (outer - inner) * hang["size"])
                elif turn >= hang["gone"]:
                    self.assertAlmostEqual(got, 0.0)
                else:
                    self.assertTrue(tall[turn + 1] < got < tall[turn - 1])

    def test_it_is_the_same_ring_parted_at_its_top(self):
        verts, faces, uvs = rig.disc(self.t, self.f, self.ring)
        ends = rig.DISC_SIDES                                           # the first and the last of its outer edge
        self.assertLess(dist(verts[0], verts[ends]), 1e-12)
        self.assertGreater(verts[0][1], max(v[1] for v in verts[1:ends]))
        self.assertFalse(any(0 in f and ends in f for f in faces))
        centre, _, up, out = rig.face_plane(self.t)
        for hang in self.hangs.values():
            hung, same, as_ever = rig.disc(self.t, self.f, self.ring, {"hang": hang})
            self.assertEqual((same, as_ever), (faces, uvs))
            self.assertGreater(dist(hung[0], hung[ends]), 0.01)
            for v in hung:
                self.assertAlmostEqual(rig._dot(rig._sub(v, centre), out), -self.ring["gap"])
            size = self.f["discRadius"] / 0.5
            x, y = rig.hung(self.ring, hang, 45.0, self.ring["span"][0])
            k = rig.DISC_SIDES * 225 // 360 + rig.DISC_SIDES + 1        # 45 degrees past its bottom, its inner edge
            self.assertAlmostEqual(hung[k][0], x * size)
            self.assertAlmostEqual(rig._dot(rig._sub(hung[k], centre), up), y * size)

    def test_it_stretches_from_its_middle(self):
        change = self.f["expressions"]["surprised"]["GlyphRing"]
        wide, tall = change["stretch"]
        self.assertGreater(tall, wide)
        centre, across, up, _ = rig.face_plane(self.t)
        (verts, faces, uvs), (oval, same, as_ever) = (rig.disc(self.t, self.f, self.ring, c) for c in ({}, change))
        self.assertEqual((same, as_ever), (faces, uvs))
        for p, q in zip(verts, oval):
            p, q = rig._sub(p, centre), rig._sub(q, centre)
            self.assertAlmostEqual(rig._dot(q, across), wide * rig._dot(p, across))
            self.assertAlmostEqual(rig._dot(q, up), tall * rig._dot(p, up))

    def test_it_never_leaves_his_face_nor_covers_his_dots(self):
        """His face, on its way to each and from any to any other: the desk
        never shows more of them than one between them. His dots, once it is
        there: on its way, its top comes down past them."""
        hollow, rest = self.t["hollow"], rig.disc(self.t, self.f, self.ring)[0]
        anew = [changes["GlyphRing"] for changes in self.f["expressions"].values() if rig.lays_out(changes.get("GlyphRing", {}))]
        self.assertEqual(len(anew), 3)
        laid = [rig.disc(self.t, self.f, self.ring, change)[0] for change in anew]
        for weights in itertools.product([n / 4 for n in range(5)], repeat=3):
            if sum(weights) > 1:
                continue
            for p, *goes in zip(rest, *laid):
                x, y, _ = (p[i] + sum(w * (q[i] - p[i]) for w, q in zip(weights, goes)) for i in range(3))
                self.assertLess((x / (hollow["width"] / 2)) ** 2 + ((y - hollow["y"]) / (hollow["height"] / 2)) ** 2, 1.0, weights)
        dots = layer(self.f, "GlyphDots")
        reach = max(math.hypot(u - 0.5, v - 0.5) + half for at, half, *_ in glyphs.strokes(self.f, dots) for u, v in at)
        (swell, _), _ = glyphs.shift(self.f["expressions"]["aa"]["GlyphDots"])
        for hang in self.hangs.values():
            near = min(math.hypot(*rig.hung(self.ring, hang, turn / 4, self.ring["span"][0])) for turn in range(4 * hang["gone"]))
            self.assertGreater(near, reach / swell)


class TestTheGlyphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = face()
        cls.small = {**cls.f, "texture": 256}
        cls.grey = {one["name"]: glyphs.texture(cls.small, one) for one in cls.f["layers"]}

    def test_each_layer_is_lit_where_its_strokes_are(self):
        """The light it holds is about its lines' area: each a run of
        capsules, or a filled shape with its edge, times its alpha."""
        n = self.small["texture"]
        for one in self.f["layers"]:
            grey = self.grey[one["name"]]
            self.assertEqual(len(grey), n * n)
            self.assertTrue(all(0.0 <= g <= 1.0 for g in grey))
            self.assertAlmostEqual(max(grey), 1.0)
            area = 0.0
            for at, half, alpha, filled in glyphs.strokes(self.f, one):
                length = sum(dist(a, b) for a, b in zip(at, at[1:]))
                closed = len(at) > 2 and dist(at[0], at[-1]) < 1e-9
                ink = 2 * half * length + (0.0 if closed else math.pi * half * half)
                if filled:
                    ink = ink / 2 + abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(at, at[1:]))) / 2
                area += alpha * ink * n * n
            self.assertLess(abs(sum(grey) - area) / area, 0.15, one["name"])

    def test_each_stroke_is_drawn_where_it_is(self):
        """Lit along its whole length, in rows from the bottom; and dark
        wherever no stroke comes near."""
        n = self.small["texture"]
        for one in self.f["layers"]:
            grey, lines = self.grey[one["name"]], glyphs.strokes(self.f, one)
            lit = lambda u, v: grey[int(v * n) * n + int(u * n)]        # noqa: E731
            for at, _, alpha, _ in lines:
                for (ax, ay), (bx, by) in zip(at, at[1:] or at):
                    for k in (0, 0.25, 0.5, 0.75, 1):
                        self.assertGreater(lit(ax + k * (bx - ax), ay + k * (by - ay)), 0.95 * alpha, one["name"])
            dark = 0
            for i, j in itertools.product(range(4, n, 8), repeat=2):
                u, v = (i + 0.5) / n, (j + 0.5) / n
                if all(min(glyphs._segment_distance(u, v, *a, *b) for a, b in zip(at, at[1:] or at)) > half + 1 / n
                       and not (filled and glyphs._inside(u, v, at)) for at, half, _, filled in lines):
                    self.assertEqual(lit(u, v), 0.0, one["name"])
                    dark += 1
            self.assertGreater(dark, 500, one["name"])

    def test_a_run_of_marks_goes_round_its_band_each_facing_out(self):
        """Its cell's y runs outward and its x along the ring, clockwise from
        an upright one at the top."""
        for one in self.f["layers"]:
            if "band" not in one:
                continue
            inner, outer = one["band"]
            cell = self.f["cell"]
            scale = (outer - inner) / cell
            run = one["marks"] * one["times"]
            drawn = iter(glyphs.strokes(self.f, one))
            for n, mark in enumerate(run):
                turn = -2 * math.pi * n / len(run)
                for line in self.f["marks"][mark]:
                    at, half, alpha, _ = next(drawn)
                    self.assertAlmostEqual(half, one["stroke"] / 2 * scale)
                    self.assertEqual(alpha, line["alpha"])
                    for (x, y), (u, v) in zip(glyphs.points(line), at, strict=True):
                        x, y = (x - cell / 2) * scale, inner + y * scale
                        self.assertAlmostEqual(u, 0.5 + x * math.cos(turn) - y * math.sin(turn))
                        self.assertAlmostEqual(v, 0.5 + x * math.sin(turn) + y * math.cos(turn))
            self.assertIsNone(next(drawn, None))

    def test_one_mark_stands_upright_at_the_middle(self):
        core = layer(self.f, "GlyphCore")
        scale = core["size"] / self.f["cell"]
        for (at, *_), line in zip(glyphs.strokes(self.f, core), self.f["marks"][core["centre"]], strict=True):
            for (x, y), (u, v) in zip(glyphs.points(line), at, strict=True):
                self.assertAlmostEqual(u, 0.5 + (x - 12) * scale)
                self.assertAlmostEqual(v, 0.5 + (y - 12) * scale)

    def test_a_line_is_its_points_or_its_arc(self):
        self.assertEqual(glyphs.points({"points": [[1, 2], [3, 4]]}), [(1, 2), (3, 4)])
        quarter = glyphs.points({"arc": [10, 5, 4, 0, 90]})
        for got, want in ((quarter[0], (14, 5)), (quarter[-1], (10, 9))):
            self.assertAlmostEqual(got[0], want[0])
            self.assertAlmostEqual(got[1], want[1])
        self.assertTrue(all(abs(math.dist(p, (10, 5)) - 4) < 1e-9 for p in quarter))
        self.assertTrue(all(math.dist(a, b) < 1 for a, b in zip(quarter, quarter[1:])))

    def test_a_filled_shape_is_lit_inside(self):
        f = {"texture": 64, "cell": 24, "marks": {"box": [{"alpha": 0.5, "fill": True, "points": [[4, 4], [20, 4], [20, 20], [4, 20], [4, 4]]}]}}
        one = {"centre": "box", "size": 1.0, "stroke": 1}
        self.assertEqual(glyphs.texture(f, one)[32 * 64 + 32], 0.5)
        f["marks"]["box"][0]["fill"] = False
        self.assertEqual(glyphs.texture(f, one)[32 * 64 + 32], 0.0)

    def test_it_turns_once_a_period_the_way_it_says(self):
        """three-vrm turns the picture by +phase in glTF's UV axes, whose v
        runs down his face: so clockwise, seen from the front, is +."""
        self.assertAlmostEqual(glyphs.turn_speed({"turn": {"seconds": 40, "clockwise": True}}), 2 * math.pi / 40)
        self.assertAlmostEqual(glyphs.turn_speed({"turn": {"seconds": 22, "clockwise": False}}), -2 * math.pi / 22)
        self.assertEqual(glyphs.turn_speed({}), 0.0)

    def test_a_bind_draws_it_that_size_there(self):
        """Sampled at uv x scale + offset, with v down his face."""
        for change, size, move in (({}, (1, 1), (0, 0)), ({"size": 0.8}, (0.8, 0.8), (0, 0)),
                                   ({"size": [1.0, 0.4]}, (1.0, 0.4), (0, 0)),
                                   ({"size": 1.25, "move": [0.1, 0.05]}, (1.25, 1.25), (0.1, 0.05))):
            (sx, sy), (ox, oy) = glyphs.shift(change)
            # The picture's middle, and points 0.1 right of it and 0.1 over it.
            for x, y in ((0, 0), (0.1, 0), (0, 0.1)):
                u, v = 0.5 + move[0] + x * size[0], 0.5 - move[1] - y * size[1]
                self.assertAlmostEqual(u * sx + ox, 0.5 + x)
                self.assertAlmostEqual(v * sy + oy, 0.5 - y)

    def test_only_a_layer_that_doesnt_turn_is_moved(self):
        """A picture is moved before it is turned, so a turning one's move
        would go round with it."""
        for name, changes in self.f["expressions"].items():
            for which, change in changes.items():
                if "move" in change or isinstance(change.get("size"), list):
                    self.assertNotIn("turn", layer(self.f, which), name)

    def test_no_layer_is_drawn_past_its_own_disc_whatever_he_does(self):
        """Every look, with or without a blink and a wide mouth, under each
        mood and as one gives way to another (the desk never shows more of
        two than one between them); and each expression alone. three-vrm adds
        up what each changes of a bind's scale and offset."""
        looks = [{**x, **y} for x in ({}, {"lookLeft": 1.0}, {"lookRight": 1.0}) for y in ({}, {"lookUp": 1.0}, {"lookDown": 1.0})]
        fast = [{}, {"blink": 1.0}, {"aa": 1.0}, {"blink": 1.0, "aa": 1.0}]
        names = ("happy", "surprised", "sad")
        moods = [{}, *({a: 1.0} for a in names), *({a: n / 4, b: 1 - n / 4} for a, b in itertools.combinations(names, 2) for n in (1, 2, 3))]
        cases = [{**a, **b, **c} for a in looks for b in fast for c in moods] + [{name: 1.0} for name in self.f["expressions"]]
        rim = math.cos(math.pi / rig.DISC_SIDES)            # a disc's edge is many-sided
        for one in self.f["layers"]:
            lines = glyphs.strokes(self.f, one)
            inner, outer = one["span"]
            for case in cases:
                scale, offset = [1.0, 1.0], [0.0, 0.0]
                for name, weight in case.items():
                    s, o = glyphs.shift(self.f["expressions"][name].get(one["name"], {}))
                    for i in (0, 1):
                        scale[i] += weight * (s[i] - 1)
                        offset[i] += weight * o[i]
                near, far = 1.0, 0.0
                for at, half, _, filled in lines:
                    put = [((u - offset[0]) / scale[0] - 0.5, (1 - v - offset[1]) / scale[1] - 0.5) for u, v in at]
                    half /= min(scale)
                    far = max(far, max(math.hypot(*p) for p in put) + half)
                    near = min(near, min(glyphs._segment_distance(0, 0, *a, *b) for a, b in zip(put, put[1:] or put)) - half)
                self.assertLess(far, outer * rim, (one["name"], case))
                if inner:
                    self.assertGreater(near, inner, (one["name"], case))


class TestTheFileSaysWhoseHeIs(unittest.TestCase):
    """The owner's answer 1: only his author may use him; no passing on, no
    changes; credited."""

    def test_the_meta(self):
        meta = rig.load("meta.json")
        self.assertEqual(meta["avatarPermission"], "onlyAuthor")
        self.assertIs(meta["allowRedistribution"], False)
        self.assertEqual(meta["modification"], "prohibited")
        self.assertEqual(meta["creditNotation"], "required")
        self.assertIn("All rights reserved.", meta["copyright"])


class TestHisColours(unittest.TestCase):
    """fritz_palette.py: a swatch for each garment, in two small pictures."""

    @classmethod
    def setUpClass(cls):
        cls.p = rig.load("palette.json")

    def test_the_palette_is_hex(self):
        for name, pair in {**self.p["swatches"], "outline": [self.p["outline"]["colour"]],
                           "glyphBase": [self.p["glyphBase"]]}.items():
            for colour in pair:
                self.assertRegex(colour, r"^#[0-9a-f]{6}$", name)

    def test_every_garment_is_darker_in_shade(self):
        for name, (colour, shade) in self.p["swatches"].items():
            for lit, dark in zip(palette.rgb(colour), palette.rgb(shade)):
                self.assertLess(dark, lit, name)

    def test_each_garment_samples_its_own_colour_well_inside_its_swatch(self):
        n, side = self.p["size"], self.p["side"]
        pictures = [palette.picture(self.p, shade) for shade in (False, True)]
        self.assertEqual([len(p) for p in pictures], [n * n, n * n])
        for tag, pair in self.p["swatches"].items():
            u, v = palette.middle(self.p, tag)
            for picture, colour in zip(pictures, pair):
                for dx in (-0.4, 0.0, 0.4):         # of a swatch
                    for dy in (-0.4, 0.0, 0.4):
                        x, y = int((u + dx / side) * n), int((v + dy / side) * n)
                        self.assertEqual(picture[y * n + x], palette.rgb(colour), (tag, dx, dy))
        # A cell nobody has.
        self.assertEqual(pictures[0][-1], (0, 0, 0))

    def test_a_garments_outline_can_have_a_share_of_the_width(self):
        n, side = self.p["size"], self.p["side"]
        self.assertLessEqual(set(self.p["outline"]["share"]), set(self.p["swatches"]))
        half = {**self.p, "outline": {**self.p["outline"], "share": {"coat": 0.5, "cuff": 0.0}}}
        picture = palette.widths(half)
        for tag in self.p["swatches"]:
            u, v = palette.middle(self.p, tag)
            self.assertEqual(picture[int(v * n) * n + int(u * n)], ({"coat": 128, "cuff": 0}.get(tag, 255),) * 3, tag)
        self.assertEqual((len(picture), side), (n * n, 4))

    def test_no_two_garments_share_a_swatch(self):
        self.assertEqual(len({palette.middle(self.p, tag) for tag in self.p["swatches"]}), len(self.p["swatches"]))
        names = list(self.p["swatches"])
        four, five = ({**self.p, "side": 2, "swatches": {k: self.p["swatches"][k] for k in names[:n]}} for n in (4, 5))
        palette.picture(four, False)
        with self.assertRaisesRegex(ValueError, f"2 x 2 swatches have no room for {names[4]}"):
            palette.picture(five, False)

    def test_an_edge_is_sharp_only_with_nothing_outlined_beside_it(self):
        mesh = types.SimpleNamespace(faces=[(0, 1, 2), (2, 1, 3), (3, 1, 4), (5, 6, 7), (7, 6, 8)],
                                     tags=["button", "button", "coat", "coat", "coat"],
                                     sharp={(1, 2): True, (1, 3): True, (0, 2): True, (6, 7): True, (5, 7): True})
        self.assertEqual(palette.crisp(self.p, mesh), {(1, 2): True, (0, 2): True})

    def test_only_what_the_design_says_is_plain(self):
        self.assertLessEqual(set(self.p["plain"]), set(self.p["swatches"]))
        for tag in self.p["swatches"]:
            self.assertEqual(palette.material(self.p, tag), int(tag in ("button", "hollow")), tag)


if __name__ == "__main__":
    unittest.main()
