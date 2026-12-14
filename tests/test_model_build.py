"""Plan 18, M1: the build scripts in desktop/model/, without Blender.

CI never runs Blender. What it can check is everything the scripts decide
before Blender sees it: the pinned tools, the command's order, the rig, the
lofted shape and its weights, the glyph ring, and the licences. The headless
export itself is proved by hand (desktop/model/README.md) and recorded in
the commit.
"""

import ast
import copy
import importlib.util
import io
import json
import logging
import math
import os
import re
import struct
import subprocess
import sys
import textwrap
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
run = _module("run")


def _build_module():
    """build_fritz.py, imported against a stand-in bpy: its own checks run
    before Blender builds anything, and those are tested here."""
    bpy = types.ModuleType("bpy")
    bpy.app = types.SimpleNamespace(version=(5, 2, 5), version_string="5.2.5 LTS")
    with mock.patch.dict(sys.modules, {"bpy": bpy, "addon_utils": types.ModuleType("addon_utils")}), \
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


def directed_edges(faces):
    out = []
    for f in faces:
        out += [(f[i], f[(i + 1) % len(f)]) for i in range(len(f))]
    return out


def signed_volume(verts, faces):
    """Positive when every face of a closed surface faces outward."""
    total = 0.0
    for f in faces:
        a = verts[f[0]]
        for b, c in zip((verts[i] for i in f[1:-1]), (verts[i] for i in f[2:])):
            total += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                      + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    return total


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
            with self.assertRaisesRegex(RuntimeError, "stopped before exporting"):
                self.main(manifest(d, "4.10.5"), "--out", "x.vrm", "--omit-bone", "hips", "--fail")
            enabled.assert_called_once()
            self.assertEqual(built.call_args.args[4], "hips")
            self.assertEqual(built.call_args.args[0], table())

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
        self.assertEqual(rig.helpers(), [("leftLowerArmHelper", "leftLowerArm", 0.5),
                                         ("rightLowerArmHelper", "rightLowerArm", 0.5)])
        for helper, source, _ in rig.helpers():
            h, s = self.by[helper], self.by[source]
            self.assertEqual((h["head"], h["tail"], h["parent"]), (s["head"], s["tail"], s["parent"]))
            self.assertFalse(h["humanoid"])


class TestTheShape(unittest.TestCase):
    def setUp(self):
        self.t = table()
        self.verts, self.faces, self.weights = rig.body(self.t)

    def test_every_face_is_whole_and_every_vertex_weighted(self):
        bones = {b["name"] for b in rig.bones(self.t)}
        n = len(self.verts)
        self.assertEqual(len(self.weights), n)
        for f in self.faces:
            self.assertIn(len(f), (3, 4))
            self.assertTrue(all(0 <= i < n for i in f))
        for w in self.weights:
            self.assertLessEqual(len(w), rig.MAX_INFLUENCES)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=9)
            self.assertLessEqual(set(w), bones)

    def tubes(self):
        js = rig.t_pose(self.t)
        for chain in rig.chains(self.t):
            rings = rig.chain_rings(chain, js)
            v, f, w = [], [], []
            rig.loft(rings, (rings[0][0], {}), (rings[-1][0], {}), v, f, w)
            yield chain[0] + "-" + chain[-1], v, f
        v, f, w = [], [], []
        head = self.t["head"]
        rig.loft(rig.egg_rings(self.t), ((0.0, head["top"], head["z"]), {}), ((0.0, head["chin"], head["z"]), {}),
                 v, f, w)
        yield "head", v, f

    def test_each_tube_is_closed_and_faces_outward(self):
        """Every edge is crossed once each way (closed, every face turned
        the same way round), and the volume is positive (that way is out)."""
        for name, v, f in self.tubes():
            with self.subTest(tube=name):
                edges = directed_edges(f)
                self.assertEqual(len(edges), len(set(edges)))
                self.assertEqual(set(edges), {(b, a) for a, b in edges})
                self.assertGreater(signed_volume(v, f), 0)

    def test_he_stands_on_the_floor_and_reaches_his_crown(self):
        ys = [v[1] for v in self.verts]
        self.assertGreaterEqual(min(ys), -1e-9)       # nothing below the floor
        self.assertLess(min(ys), 0.002)               # and his soles within 2 mm of it
        self.assertAlmostEqual(max(ys), self.t["head"]["top"], places=9)

    def test_his_rings_are_the_tables_sizes(self):
        """A ring's half-widths are its landmark's: down a leg rx is across
        him; along an arm in the T-pose it is up and down."""
        js = rig.t_pose(self.t)
        for chain, joint, across, deep in ((["hipL", "kneeL", "calfL"], "kneeL", 0, 2),
                                           (rig.ARM, "elbowL", 1, 2)):
            ring = next(r for r in rig.chain_rings(chain, js) if r[0] == tuple(js[joint][:3]))
            v, f, w = [], [], []
            rig.loft([ring, ring], (ring[0], {}), (ring[0], {}), v, f, w)
            pts = v[:rig.SIDES]
            with self.subTest(joint=joint):
                self.assertAlmostEqual(max(abs(p[across] - ring[0][across]) for p in pts), js[joint][3], places=3)
                self.assertAlmostEqual(max(abs(p[deep] - ring[0][deep]) for p in pts), js[joint][4], places=3)

    def test_a_joints_ring_is_square_to_both_its_segments(self):
        js = rig.t_pose(self.t)
        chain = ["hipL", "kneeL", "calfL", "ankleL", "heelL"]
        rings = rig.chain_rings(chain, js)
        knee = next(r for r in rings if r[0] == tuple(js["kneeL"][:3]))
        unit = rig._unit
        bisector = rig._add(unit(rig._sub(js["kneeL"][:3], js["hipL"][:3])),
                            unit(rig._sub(js["calfL"][:3], js["kneeL"][:3])))
        for got, want in zip(unit(knee[3]), unit(bisector)):
            self.assertAlmostEqual(got, want)

    def test_rings_between_landmarks_step_evenly(self):
        js = rig.t_pose(self.t)
        rings = rig.chain_rings(rig.ARM, js)
        a, b = js["shoulderL"], js["elbowL"]
        for k, r in enumerate(rings[1:1 + rig.BETWEEN], start=1):
            f = k / (rig.BETWEEN + 1)
            with self.subTest(ring=k):
                for got, want in zip(r[0], rig._lerp(a[:3], b[:3], f)):
                    self.assertAlmostEqual(got, want)
                self.assertAlmostEqual(r[1], a[3] + (b[3] - a[3]) * f)
                self.assertAlmostEqual(r[2], a[4] + (b[4] - a[4]) * f)

    def test_his_head_moves_with_his_head_alone(self):
        head = self.t["head"]
        ys = [r[0][1] for r in rig.egg_rings(self.t)]
        self.assertEqual(ys, sorted(ys, reverse=True))          # crown to chin, in order
        self.assertTrue(head["chin"] < ys[-1] and ys[0] < head["top"])
        start = len(self.verts) - (len(ys) * rig.SIDES + 2)
        for w in self.weights[start:]:
            self.assertEqual(w, {"head": 1.0})

    def test_he_is_symmetric(self):
        seen = {tuple(round(c, 6) + 0.0 for c in v) for v in self.verts}
        for v in self.verts:
            self.assertIn((round(-v[0], 6) + 0.0, round(v[1], 6) + 0.0, round(v[2], 6) + 0.0), seen)

    def test_two_builds_are_the_same_whatever_the_hash_seed(self):
        """Nothing may take its order from a set: Blender's Python ignores
        PYTHONHASHSEED, so a set's order could differ from build to build."""
        code = textwrap.dedent("""
            import hashlib, importlib.util, sys
            def load(name):
                spec = importlib.util.spec_from_file_location(name, sys.argv[1] + "/" + name + ".py")
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                return m
            rig, glyphs = load("fritz_rig"), load("fritz_glyphs")
            t, f = rig.load("proportions.json"), rig.load("face.json")
            out = repr((rig.bones(t), rig.helpers(), rig.body(t), rig.disc(t, f), glyphs.ring_texture(f)))
            print(hashlib.sha256(out.encode()).hexdigest())""")
        seen = set()
        for seed in ("0", "1", "4242"):
            done = subprocess.run([sys.executable, "-c", code, str(MODEL)], capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONHASHSEED=seed), timeout=120, check=True)
            seen.add(done.stdout.strip())
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen.pop()), 64)

    def test_joints_share_their_rings_and_limbs_belong_to_their_bone(self):
        js = rig.t_pose(self.t)
        rings = rig.chain_rings(rig.ARM, js)
        at = {r[0]: r[4] for r in rings}
        self.assertEqual(at[tuple(js["elbowL"][:3])],
                         {"leftUpperArm": 0.25, "leftLowerArmHelper": 0.5, "leftLowerArm": 0.25})
        self.assertEqual(at[tuple(js["shoulderL"][:3])], {"leftShoulder": 0.5, "leftUpperArm": 0.5})
        between = rings[1:3]                      # inside the upper arm
        for r in between:
            self.assertEqual(max(r[4], key=r[4].get), "leftUpperArm")
            self.assertGreater(r[4]["leftUpperArm"], 0.6)
        # each still carries a little of the joint it is nearer
        expected = [{"leftShoulder": 1 / 6, "leftUpperArm": 5 / 6},
                    {"leftUpperArm": 0.75, "leftLowerArmHelper": 1 / 6, "leftLowerArm": 1 / 12}]
        for r, want in zip(between, expected):
            self.assertEqual(set(r[4]), set(want))
            for bone, w in want.items():
                self.assertAlmostEqual(r[4][bone], w)
        self.assertEqual(len(rings), len(rig.ARM) + (len(rig.ARM) - 1) * rig.BETWEEN)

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
        t = copy.deepcopy(self.t)
        t["joints"]["elbowTipL"] = [0.21, 1.15, -0.04, 0.02, 0.02]
        t["chains"].append(["elbowL", "elbowTipL"])
        with self.assertRaisesRegex(ValueError, "elbowTipL"):
            rig.body(t)

    def test_the_egg_narrows_to_his_chin_and_his_crown(self):
        head = self.t["head"]
        self.assertEqual(rig.egg_half(head, head["widest"]), (head["width"] / 2, head["depth"] / 2))
        self.assertEqual(rig.egg_half(head, head["top"]), (0.0, 0.0))
        self.assertEqual(rig.egg_half(head, head["chin"]), (0.0, 0.0))
        up = head["widest"] + 0.04
        down = head["widest"] - (up - head["widest"]) * (head["widest"] - head["chin"]) / (head["top"] - head["widest"])
        # an egg, not a ball: as far below its widest line as above, it is
        # clearly narrower (the taper toward the chin)
        self.assertLess(rig.egg_half(head, down)[0], 0.97 * rig.egg_half(head, up)[0])
        self.assertLess(rig.egg_half(head, down)[1], 0.97 * rig.egg_half(head, up)[1])

    def test_the_tidy_weights_keep_four_largest(self):
        self.assertEqual(rig.tidy({"a": 0.1, "b": 0.4, "c": 0.2, "d": 0.2, "e": 0.1}),
                         {"b": 0.4 / 0.9, "c": 0.2 / 0.9, "d": 0.2 / 0.9, "a": 0.1 / 0.9})
        self.assertEqual(rig.tidy({"x": 2.0, "y": 0.0}), {"x": 1.0})


class TestTheGlyphDisc(unittest.TestCase):
    def test_it_stands_clear_of_his_face_all_the_way_up(self):
        """The egg is deepest at its widest line, which the disc may span:
        no part of the disc may sink into the face."""
        t, f = table(), face()
        verts, _, _ = rig.disc(t, f)
        head = t["head"]
        z = verts[0][2]
        self.assertTrue(all(v[2] == z for v in verts))
        lo, hi = min(v[1] for v in verts), max(v[1] for v in verts)
        self.assertTrue(lo < head["widest"] < hi)   # this table's disc spans it
        for k in range(201):
            y = lo + (hi - lo) * k / 200
            self.assertGreater(z, head["z"] + rig.egg_half(head, y)[1])
        for v in rig.body(t)[0]:
            if lo <= v[1] <= hi and abs(v[0]) <= f["discRadius"]:
                self.assertLess(v[2], z)
        self.assertAlmostEqual(z - (head["z"] + head["depth"] / 2), rig.DISC_GAP)

    def test_it_stands_in_front_of_his_face_facing_forward(self):
        t, f = table(), face()
        verts, faces, uvs = rig.disc(t, f)
        head, hollow = t["head"], t["hollow"]
        centre = verts[0]
        self.assertEqual(centre[1], hollow["y"])
        self.assertGreater(centre[2], head["z"] + rig.egg_half(head, hollow["y"])[1])
        for v in verts[1:]:
            self.assertAlmostEqual(dist(v, centre), f["discRadius"])
        for a, b, c in faces:
            n = ((verts[b][0] - verts[a][0]) * (verts[c][1] - verts[a][1])
                 - (verts[b][1] - verts[a][1]) * (verts[c][0] - verts[a][0]))
            self.assertGreater(n, 0)                       # its normal points along +z
        self.assertEqual(uvs[0], (0.5, 0.5))
        for (x, y, _), (u, v) in zip(verts[1:], uvs[1:]):
            self.assertAlmostEqual(u, 0.5 + 0.5 * x / f["discRadius"])
            self.assertAlmostEqual(v, 0.5 + 0.5 * (y - centre[1]) / f["discRadius"])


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

    def test_the_palette_is_hex(self):
        for name, colour in rig.load("palette.json").items():
            if name != "about":
                self.assertRegex(colour, r"^#[0-9a-f]{6}$", name)


if __name__ == "__main__":
    unittest.main()
