"""Plan 18, M1 and M2: the build scripts in desktop/model/, without Blender.

CI never runs Blender. What it can check is everything the scripts decide
before Blender sees it: the pinned tools, the command's order, the rig and
its weights, his head's egg, the glyph ring, and the licences. His clothed
body has its own tests (test_model_body.py). The headless export itself is
proved by hand (desktop/model/README.md) and recorded in the commit.
"""

import ast
import copy
import importlib.util
import io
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
                self.assertEqual(built.call_args.args[6], bone)
            self.assertEqual(enabled.call_count, 2)
            self.assertEqual(list(built.call_args.args[:6]), [rig.load(f"{name}.json") for name in
                             ("proportions", "garments", "face", "palette", "springs", "meta")])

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
                           {"leftUpperArm": 0.625, "leftLowerArmHelper": 0.25, "leftLowerArm": 0.125})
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


class TestTheGlyphDisc(unittest.TestCase):
    def test_it_lies_in_the_hollow_just_behind_its_rim_facing_out(self):
        t, f = table(), face()
        verts, faces, uvs = rig.disc(t, f)
        centre, across, up, out = rig.face_plane(t)
        hollow = t["hollow"]
        for v in verts:
            self.assertAlmostEqual(rig._dot(rig._sub(v, centre), out), -rig.DISC_GAP)
            self.assertLess((v[0] / (hollow["width"] / 2)) ** 2
                            + ((v[1] - hollow["y"]) / (hollow["height"] / 2)) ** 2, 1.0)    # inside the rim
        self.assertLess(rig.DISC_GAP, hollow["inset"])              # and clear of the hollow's floor
        for v in verts[1:]:
            self.assertAlmostEqual(dist(v, verts[0]), f["discRadius"])
        for a, b, c in faces:
            normal = rig._cross(rig._sub(verts[b], verts[a]), rig._sub(verts[c], verts[a]))
            self.assertGreater(rig._dot(normal, out), 0)
        self.assertEqual(uvs[0], (0.5, 0.5))
        for p, (u, v) in zip(verts[1:], uvs[1:]):
            d = rig._sub(p, verts[0])
            self.assertAlmostEqual(u, 0.5 + 0.5 * rig._dot(d, across) / f["discRadius"])
            self.assertAlmostEqual(v, 0.5 + 0.5 * rig._dot(d, up) / f["discRadius"])


class TestTheGlyphRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = face()
        cls.grey = glyphs.ring_texture(cls.f)

    def test_it_glows_only_in_its_band(self):
        n = self.f["texture"]
        inner, outer = self.f["ring"]["band"]
        mark = self.f["mark"]
        slack = mark["stroke"] / 2 * (outer - inner) / mark["cell"] + 2 / n
        lit = 0
        for j in range(n):
            for i in range(n):
                g = self.grey[j * n + i]
                self.assertTrue(0.0 <= g <= 1.0)
                if g > 0:
                    lit += 1
                    r = math.hypot((i + 0.5) / n - 0.5, (j + 0.5) / n - 0.5)
                    self.assertTrue(inner - slack <= r <= outer + slack, (i, j, r))
        self.assertGreater(lit, 1000)
        self.assertEqual(max(self.grey), 1.0)
        self.assertEqual(len(self.grey), n * n)

    def test_its_marks_repeat_round_the_ring(self):
        segs = glyphs.ring_segments(self.f)
        marks = self.f["ring"]["marks"]
        per = len(segs) // marks
        self.assertEqual(per * marks, len(segs))
        step = -2 * math.pi / marks

        def turn(x, y):
            return (0.5 + (x - 0.5) * math.cos(step) - (y - 0.5) * math.sin(step),
                    0.5 + (x - 0.5) * math.sin(step) + (y - 0.5) * math.cos(step))

        for k in range(per):
            ax, ay, bx, by, alpha = segs[k]
            rx, ry, sx, sy, beta = segs[k + per]
            for got, want in zip((rx, ry, sx, sy), (*turn(ax, ay), *turn(bx, by))):
                self.assertAlmostEqual(got, want)
            self.assertEqual(alpha, beta)

    def test_the_first_mark_stands_upright_at_the_top(self):
        """Its cell's y runs outward and its x along the ring, so at the top
        a point (x, y) of the cell lands right of centre by x and up from
        the band's inner edge by y."""
        inner, outer = self.f["ring"]["band"]
        mark = self.f["mark"]
        scale = (outer - inner) / mark["cell"]
        segs = iter(glyphs.ring_segments(self.f))
        for line in mark["lines"]:
            for (px, py), (qx, qy) in zip(line["points"], line["points"][1:]):
                ax, ay, bx, by, _ = next(segs)
                for got, want in ((ax, 0.5 + (px - mark["cell"] / 2) * scale), (ay, 0.5 + inner + py * scale),
                                  (bx, 0.5 + (qx - mark["cell"] / 2) * scale), (by, 0.5 + inner + qy * scale)):
                    self.assertAlmostEqual(got, want)

    def test_its_strokes_are_their_width(self):
        """The light it holds is about the strokes' area: each a capsule of
        the stroke's width, times its alpha (joins overlap a little)."""
        n = self.f["texture"]
        mark = self.f["mark"]
        scale = (self.f["ring"]["band"][1] - self.f["ring"]["band"][0]) / mark["cell"]
        half = mark["stroke"] / 2 * scale * n                 # in pixels
        area = 0.0
        for ax, ay, bx, by, alpha in glyphs.ring_segments(self.f):
            length = math.hypot(bx - ax, by - ay) * n
            area += alpha * (2 * half * length + math.pi * half * half)
        self.assertLess(abs(sum(self.grey) - area) / area, 0.1)

    def test_a_secondary_stroke_glows_less(self):
        alphas = sorted({line["alpha"] for line in self.f["mark"]["lines"]})
        self.assertEqual(sorted({a for *_, a in glyphs.ring_segments(self.f)}), alphas)
        self.assertLess(alphas[0], 1.0)
        self.assertIn(round(alphas[0], 2), {round(g, 2) for g in self.grey})

    def test_it_turns_once_a_period_the_way_it_says(self):
        """three-vrm turns the picture by +phase in glTF's UV axes, whose v
        runs down his face: so clockwise, seen from the front, is +."""
        f = copy.deepcopy(self.f)
        period = f["ring"]["periodSeconds"]
        f["ring"]["clockwise"] = True
        self.assertAlmostEqual(glyphs.turn_speed(f), 2 * math.pi / period)
        f["ring"]["clockwise"] = False
        self.assertAlmostEqual(glyphs.turn_speed(f), -2 * math.pi / period)

    def test_speech_never_pushes_a_mark_off_the_disc(self):
        """aa's bind scales the UVs round their centre, drawing the picture
        larger by 1/scale: every lit texel must still fall inside the rim
        (a polygon, so its inscribed circle)."""
        n = self.f["texture"]
        rim = 0.5 * math.cos(math.pi / rig.DISC_SIDES)
        reach = max(math.hypot((i + 0.5) / n - 0.5, (j + 0.5) / n - 0.5)
                    for j in range(n) for i in range(n) if self.grey[j * n + i] > 0)
        reach += math.sqrt(0.5) / n
        self.assertLess(reach / self.f["binds"]["aa"]["scale"], rim)

    def test_a_scale_bind_stays_centred(self):
        (sx, sy), (ox, oy) = glyphs.centred(0.85)
        self.assertEqual((sx, sy), (0.85, 0.85))
        self.assertAlmostEqual(0.5 * sx + ox, 0.5)
        self.assertAlmostEqual(0.5 * sy + oy, 0.5)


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
