"""Plan 18, M1: what review.py decides, without Blender.

review.py poses, renders and reads him in Blender; fritz_review.py works out
everything from what it reads: his rest pose, the table's outline as the
model sheet draws it, the silhouette's numbers and overlap, closed meshes,
the shoulder's girth, and the gates. The renders themselves are proved by
hand (desktop/model/README.md) and recorded in the commit.
"""

import copy
import importlib.util
import math
import os
import re
import subprocess
import sys
import textwrap
import types
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "model"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, MODEL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fr = _module("fritz_review")
rig = fr.rig
sheet = fr.sheet
W, H = fr.WIDTH, fr.HEIGHT


def table():
    return rig.load("proportions.json")


def blank():
    return bytearray(W * H)


def box(mask, h0, h1, y0, y1):
    fr._fill(mask, y0, y1, lambda y: (h0, h1))
    return mask


class TestHisRestPose(unittest.TestCase):
    """The build stands him in the T-pose; the table and the sheet have his
    arms down. review.py turns the arm bones back to the table's places."""

    def test_only_the_arms_turn_parents_first(self):
        names = [n for n, _, _ in fr.rest_targets(table())]
        self.assertEqual(names, ["leftUpperArm", "leftLowerArm", "leftHand",
                                 "rightUpperArm", "rightLowerArm", "rightHand"])

    def test_each_bone_runs_to_the_tables_landmark(self):
        t = table()
        js = rig.landmarks(t)
        ends = {"leftUpperArm": ("shoulderL", "elbowL"), "leftLowerArm": ("elbowL", "wristL"),
                "leftHand": ("wristL", "knucklesL"), "rightHand": ("wristR", "knucklesR")}
        targets = {n: (h, tl) for n, h, tl in fr.rest_targets(t)}
        for bone, (a, b) in ends.items():
            with self.subTest(bone=bone):
                self.assertEqual(targets[bone], (tuple(js[a][:3]), tuple(js[b][:3])))

    def test_the_t_pose_keeps_each_length_so_the_chain_still_joins(self):
        t = table()
        straight = {b["name"]: b for b in rig.bones(t)}
        for name, head, tail in fr.rest_targets(t):
            with self.subTest(bone=name):
                b = straight[name]
                self.assertAlmostEqual(math.dist(head, tail), math.dist(b["head"], b["tail"]), places=12)

    def test_the_rig_gives_both_poses(self):
        t = table()
        bent, straight = rig.bones(t, straight=False), rig.bones(t)
        self.assertEqual([b["name"] for b in bent], [b["name"] for b in straight])
        moved = {b["name"] for b, s in zip(bent, straight) if (b["head"], b["tail"]) != (s["head"], s["tail"])}
        self.assertEqual(moved, {"leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm",
                                 "rightHand", "leftLowerArmHelper", "rightLowerArmHelper"})
        self.assertEqual(rig.landmarks(t)["elbowR"], [-t["joints"]["elbowL"][0], *t["joints"]["elbowL"][1:]])


class TestTheTablesOutline(unittest.TestCase):
    """The outline is the model sheet's own drawing, so reading it back must
    give the sheet's own numbers: that tests the reading and the drawing."""

    @classmethod
    def setUpClass(cls):
        cls.t = table()
        cls.front = fr.outline(cls.t, "front")
        cls.straight = fr.outline(cls.t, "front", straight=True)

    def test_reading_it_gives_the_sheets_numbers(self):
        got = fr.silhouette_measures(self.front, self.straight, self.t)
        want = sheet.measures(self.t)
        slack = fr.SLACK_PX * fr.pixel()
        for name, value in got.items():
            with self.subTest(measure=name):
                self.assertLessEqual(abs(value - want[name]), self.t["tolerance"] * want[name] + slack)
        for name in ("height", "waist", "hips", "crotch"):
            self.assertLessEqual(abs(got[name] - want[name]), slack, name)

    def test_his_arms_hide_his_chest_at_rest_but_not_in_the_t_pose(self):
        chest = self.t["joints"]["chest"][1]
        self.assertGreater(fr.run_width(self.front, chest), 1.2 * sheet.measures(self.t)["chest"])
        self.assertAlmostEqual(fr.run_width(self.straight, chest), sheet.measures(self.t)["chest"], delta=0.003)

    def test_from_behind_he_is_the_front_turned_round(self):
        back = fr.outline(self.t, "back")
        for j in range(0, H, 7):
            row = self.front[j * W:(j + 1) * W]
            self.assertEqual(back[j * W:(j + 1) * W], row[::-1], j)

    def test_from_the_side_his_head_sits_at_its_depth(self):
        t = copy.deepcopy(self.t)
        side = fr.outline(t, "side")
        widest = t["head"]["widest"]
        j = fr._row(widest)
        row = side[j * W:(j + 1) * W]
        left, right = row.find(1), row.rfind(1)
        self.assertAlmostEqual((fr.column_h(left) + fr.column_h(right)) / 2, t["head"]["z"], delta=fr.pixel())
        self.assertAlmostEqual(fr.column_h(right) - fr.column_h(left) + fr.pixel(), t["head"]["depth"],
                               delta=2 * fr.pixel())

    def test_the_egg_is_the_sheets(self):
        """The sheet draws the lower egg as a cubic in screen pixels, to two
        decimals; drawn here in millimetres (y down), at its middle the curve
        passes through the same point as ours."""
        head = self.t["head"]
        mm = 1000.0
        path = sheet._egg(0.0, -head["top"] * mm, -head["widest"] * mm, -head["chin"] * mm,
                          head["width"] / 2 * mm, head["chinWidth"] / 2 * mm)
        c = [float(n) / mm for n in re.findall(r"-?\d+\.\d+", path.split("C", 1)[1].split("C", 1)[0])]
        p0 = (head["width"] / 2, head["widest"])
        p1, p2, p3 = (c[0], -c[1]), (c[2], -c[3]), (c[4], -c[5])
        x = (p0[0] + 3 * p1[0] + 3 * p2[0] + p3[0]) / 8
        y = (p0[1] + 3 * p1[1] + 3 * p2[1] + p3[1]) / 8
        self.assertAlmostEqual(fr.egg_half(head, "front", y), x, delta=0.00002)
        self.assertAlmostEqual(fr.egg_half(head, "front", head["widest"]), head["width"] / 2)
        self.assertAlmostEqual(fr.egg_half(head, "side", head["widest"]), head["depth"] / 2)
        self.assertAlmostEqual(fr.egg_half(head, "front", head["top"]), 0.0)
        self.assertAlmostEqual(fr.egg_half(head, "front", head["chin"]), 0.0, places=6)
        self.assertIsNone(fr.egg_half(head, "front", head["top"] + 0.001))
        self.assertIsNone(fr.egg_half(head, "front", head["chin"] - 0.001))

    def test_the_t_pose_table_straightens_only_the_arms(self):
        t = fr.t_posed(self.t)
        js = rig.t_pose(self.t)
        for name in self.t["joints"]:
            self.assertEqual(t["joints"][name], js[name], name)
        self.assertEqual(t["head"], self.t["head"])
        self.assertIsNot(t, self.t)
        self.assertNotEqual(self.t["joints"]["elbowL"], t["joints"]["elbowL"])


class TestReadingASilhouette(unittest.TestCase):
    def test_overlap(self):
        a = box(blank(), -0.1, 0.1, 1.0, 1.2)
        b = box(blank(), 0.0, 0.2, 1.0, 1.2)
        self.assertEqual(fr.iou(bytes(a), bytes(a)), 1.0)
        self.assertAlmostEqual(fr.iou(bytes(a), bytes(b)), 1 / 3, delta=0.01)
        self.assertEqual(fr.iou(bytes(a), bytes(box(blank(), 0.3, 0.4, 0.2, 0.3))), 0.0)
        self.assertEqual(fr.iou(bytes(blank()), bytes(blank())), 1.0)

    # Boxes whose sides fall on pixel edges (multiples of a pixel, from a
    # centre that is one too) read back exactly.
    def test_heights_and_widths(self):
        m = box(blank(), -0.2, 0.2, 0.5, 1.5)
        box(m, 0.3, 0.35, 0.2, 0.6)                 # a hand beside him, lower down
        self.assertAlmostEqual(fr.top(bytes(m)), 1.5, delta=1e-9)
        self.assertAlmostEqual(fr.run_width(bytes(m), 1.0), 0.4, delta=1e-9)
        self.assertEqual(fr.run_width(bytes(m), 1.0, 0.32), 0.0)
        self.assertEqual(fr.run_width(bytes(m), 1.0, 0.2 + fr.pixel() / 2), 0.0)   # just past his edge
        self.assertAlmostEqual(fr.run_width(bytes(m), 0.4, 0.32), 0.05, delta=1e-9)
        self.assertAlmostEqual(fr.lowest(bytes(m), 0.28, 0.4), 0.2, delta=1e-9)
        self.assertAlmostEqual(fr.lowest(bytes(m), -0.1, 0.1), 0.5, delta=1e-9)
        self.assertIsNone(fr.lowest(bytes(m), -0.45, -0.4))
        self.assertAlmostEqual(fr.run_bottom(bytes(m)), 0.5, delta=1e-9)

    def test_an_oval(self):
        m = blank()
        fr._ellipse(m, 0.1, 1.0, 0.2, 0.4)
        for f in (0.0, 0.5, 0.8):
            y = 1.0 + 0.4 * f
            with self.subTest(f=f):
                self.assertAlmostEqual(fr.run_width(bytes(m), y, 0.1), 0.4 * math.sqrt(1 - f * f),
                                       delta=2 * fr.pixel())
        self.assertAlmostEqual(fr.top(bytes(m)), 1.4, delta=fr.pixel())

    def test_the_widest_run_over_a_band(self):
        m = box(blank(), -0.1, 0.1, 0.0, 1.0)
        box(m, -0.15, 0.15, 0.5, 0.52)
        self.assertAlmostEqual(fr.widest(bytes(m), 0.4, 0.6), 0.3, delta=1e-9)
        self.assertAlmostEqual(fr.widest(bytes(m), 0.6, 0.8), 0.2, delta=1e-9)
        self.assertAlmostEqual(fr.widest(bytes(m), 0.45, 0.505), 0.3, delta=1e-9)   # the band's own ends count

    def test_the_first_run_down_his_middle_ends_at_the_crotch(self):
        m = box(blank(), -0.1, 0.1, 0.9, 1.8)          # his trunk
        box(m, -0.1, 0.1, 0.0, 0.1)                    # something below, apart from it
        self.assertAlmostEqual(fr.run_bottom(bytes(m)), 0.9, delta=1e-9)

    def test_an_empty_render_is_refused(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            fr.top(bytes(blank()))
        trunk = bytes(box(blank(), -0.1, 0.1, 0.9, 1.8))
        with self.assertRaisesRegex(ValueError, "no hand"):
            fr.silhouette_measures(trunk, trunk, table())

    def test_a_frame_maps_pixels_to_metres(self):
        self.assertAlmostEqual(fr.pixel(), fr.SPAN / H)
        self.assertAlmostEqual(fr.row_y(fr._row(1.234)), 1.234, delta=fr.pixel() / 2)
        self.assertAlmostEqual(fr.column_h(fr._column(-0.3)), -0.3, delta=fr.pixel() / 2)
        self.assertAlmostEqual(fr.column_h(0) + fr.column_h(W - 1), 0.0)
        self.assertAlmostEqual(fr.row_y(0) - fr.row_y(H - 1), fr.SPAN - fr.pixel())


class TestHisMeshes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = table()
        cls.verts, cls.faces, cls.weights = rig.body(cls.t)

    def test_every_part_of_the_block_out_is_closed(self):
        self.assertEqual(fr.open_edges(self.faces), 0)
        self.assertEqual(fr.open_edges(self.faces[1:]), 4)
        self.assertEqual(fr.edges([(0, 1, 2)]), {(0, 1): 1, (1, 2): 1, (0, 2): 1})

    def test_its_loose_parts_are_its_tubes(self):
        parts = fr.loose_parts(self.faces)
        self.assertEqual(len(parts), len(rig.chains(self.t)) + 1)
        self.assertEqual(sorted(n for p in parts for n in p), list(range(len(self.faces))))
        for p in parts:
            self.assertEqual(fr.open_edges([self.faces[n] for n in p]), 0)
        self.assertEqual(fr.loose_parts([(0, 1, 2), (5, 6, 7), (2, 3, 4)]), [[0, 2], [1]])
        self.assertEqual(fr.loose_parts([(7, 8, 9), (1, 2, 9)]), [[0, 1]])

    def test_crossings_are_counted_once_and_never_with_themselves(self):
        """mathutils leaves out faces sharing an edge; a polygon's own two
        triangles report it against itself."""
        self.assertEqual(fr.crossings([(0, 0), (3, 3)]), 0)
        self.assertEqual(fr.crossings([(0, 2), (2, 0), (3, 2), (0, 1)]), 3)
        self.assertEqual(fr.crossings([]), 0)

    def test_the_shoulder_ring_is_the_arms_own(self):
        js = rig.t_pose(self.t)
        for landmark in ("shoulderL", "shoulderR"):
            ring = fr.first_ring(self.t, landmark)
            self.assertEqual(len(ring), rig.SIDES)
            x, y, z, rx, rz = js[landmark]
            for n in ring:
                v = self.verts[n]
                self.assertAlmostEqual(v[0], x)
                self.assertAlmostEqual(((v[1] - y) / rx) ** 2 + ((v[2] - z) / rz) ** 2, 1.0)
            side = "left" if landmark == "shoulderL" else "right"
            for n in ring:
                self.assertEqual(set(self.weights[n]), {f"{side}Shoulder", f"{side}UpperArm"})
        with self.assertRaisesRegex(ValueError, "elbowL"):
            fr.first_ring(self.t, "elbowL")

    def test_every_landmark_has_its_ring_where_the_build_puts_it(self):
        js = rig.t_pose(self.t)
        found = fr.rings(self.t)
        self.assertEqual(len(found), sum(len(c) for c in rig.chains(self.t)))
        for chain, landmark, ring in found:
            with self.subTest(chain=chain[0], landmark=landmark):
                self.assertEqual(len(ring), rig.SIDES)
                for got, want in zip(fr.ring_centre(self.verts, ring), js[landmark][:3]):
                    self.assertAlmostEqual(got, want)
        everything = [n for _, _, ring in found for n in ring]
        self.assertEqual(len(everything), len(set(everything)))

    def test_ring_sizes_are_the_tables(self):
        sizes = fr.ring_sizes(self.verts, self.t)
        js = rig.t_pose(self.t)
        for s in sizes:
            with self.subTest(landmark=s["landmark"], chain=s["chain"]):
                self.assertAlmostEqual(s["rx"], js[s["landmark"]][3])
                self.assertAlmostEqual(s["rz"], js[s["landmark"]][4])
                self.assertEqual((s["tableRx"], s["tableRz"]), tuple(js[s["landmark"]][3:5]))
        self.assertEqual(fr.rings_off(sizes, self.t["tolerance"]), 0)
        wide = [dict(s) for s in sizes]
        wide[3]["rx"] *= 1.03
        wide[7]["rz"] *= 0.97
        self.assertEqual(fr.rings_off(wide, self.t["tolerance"]), 2)
        wide[3]["rx"] = wide[3]["tableRx"] * 1.019
        self.assertEqual(fr.rings_off(wide, self.t["tolerance"]), 1)

    def test_a_rings_girth(self):
        circle = [(math.cos(2 * math.pi * k / 360), math.sin(2 * math.pi * k / 360), 0.0) for k in range(360)]
        self.assertAlmostEqual(fr.girth(circle), 2 * math.pi, places=3)
        self.assertAlmostEqual(fr.girth([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]), 4.0)

    def test_his_head_runs_from_crown_to_chin(self):
        head = self.t["head"]
        self.assertAlmostEqual(fr.head_unit(self.verts, self.weights), head["top"] - head["chin"], places=9)
        self.assertAlmostEqual(fr.head_unit(self.verts, self.weights), self.t["height"] / self.t["heads"],
                               delta=self.t["tolerance"] * 0.01)
        neck_heavy = [{**w, "head": 0.99} if "head" in w else w for w in self.weights]
        with self.assertRaises(ValueError):            # nothing moves with the head alone
            fr.head_unit(self.verts, neck_heavy)

    def test_influences(self):
        self.assertEqual(fr.influence_problems(self.weights), 0)
        self.assertEqual(fr.influence_problems([{"a": 0.5, "b": 0.5}, {"a": 0.9},
                                                {"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2, "e": 0.2}]), 2)


def fine():
    """Measurements that pass every gate: the table's own numbers."""
    t = table()
    want = sheet.measures(t)
    m = {name: want[name] for name in ("shoulders", "chest", "waist", "hips", "crotch", "fingertips", "knee")}
    m.update(height=t["height"], head=t["head"]["top"] - t["head"]["chin"], iou={v: 0.95 for v in fr.OUTLINED},
             triangles=3000, materials=2, texture=512, drawCalls=2, influenceProblems=0, shapeKeys=0,
             unskinned=0, openEdges=0, selfIntersections=0, ringsOff=0, girth={"left": 0.95, "right": 0.95})
    return m


class TestTheGates(unittest.TestCase):
    def failing(self, **changes):
        m = fine()
        for key, value in changes.items():
            if isinstance(value, dict):
                m[key] = {**m[key], **value}
            else:
                m[key] = value
        return [g["gate"] for g in fr.gates(m, table()) if not g["pass"]]

    def test_the_tables_own_numbers_pass(self):
        self.assertEqual(self.failing(), [])
        r = fr.report(fine(), table(), "workbench")
        self.assertIs(r["passed"], True)
        self.assertEqual(r["engine"], "workbench")
        self.assertEqual(r["frame"]["pixel"], fr.pixel())
        self.assertEqual(len(r["gates"]), 25)

    def test_each_gate_fails_alone(self):
        t = table()
        want = sheet.measures(t)
        slack = fr.SLACK_PX * fr.pixel()
        cases = {
            "height": dict(height=1.84),
            "shoulders": dict(shoulders=want["shoulders"] * 1.021 + slack),
            "chest": dict(chest=want["chest"] * 0.979 - slack),
            "fingertips": dict(fingertips=want["fingertips"] * 1.03),
            "knee": dict(knee=want["knee"] * 1.021),
            "heads tall": dict(head=(t["head"]["top"] - t["head"]["chin"]) * 1.03),
            "side silhouette against the table (IoU)": dict(iou={"side": 0.9199}),
            "triangles": dict(triangles=30001),
            "materials": dict(materials=13),
            "texture": dict(texture=2048),
            "drawCalls": dict(drawCalls=33),
            "influenceProblems": dict(influenceProblems=1),
            "shapeKeys": dict(shapeKeys=1),
            "unskinned": dict(unskinned=1),
            "openEdges": dict(openEdges=1),
            "ringsOff": dict(ringsOff=1),
            "selfIntersections": dict(selfIntersections=1),
            "left shoulder's girth at rest, of its T-pose girth": dict(girth={"left": 0.8999}),
        }
        for gate, change in cases.items():
            with self.subTest(gate=gate):
                failed = self.failing(**change)
                self.assertIn(gate, failed)
                if gate != "height":
                    self.assertEqual(failed, [gate])
        # too tall for the range and the table, and so too many heads
        self.assertEqual(self.failing(height=1.96), ["height", "height against the table", "heads tall"])

    def test_the_margins_are_the_tables_tolerance_and_a_pixels_slack(self):
        want = sheet.measures(table())
        slack = fr.SLACK_PX * fr.pixel()
        edge = want["waist"] * (1 + table()["tolerance"]) + slack
        self.assertEqual(self.failing(waist=edge - 1e-9), [])
        self.assertEqual(self.failing(waist=edge + 1e-6), ["waist"])
        self.assertEqual(self.failing(iou={"front": fr.IOU_MIN}), [])
        self.assertEqual(self.failing(**fr.BUDGETS), [])
        self.assertEqual(self.failing(girth={"right": fr.GIRTH_MIN}), [])

    def test_a_failure_says_so(self):
        r = fr.report({**fine(), "openEdges": 3}, table(), "cycles")
        self.assertIs(r["passed"], False)
        bad = [g for g in r["gates"] if not g["pass"]]
        self.assertEqual([(g["gate"], g["value"], g["limit"]) for g in bad], [("openEdges", 3, "0")])

    def test_the_guides_are_the_sheets(self):
        t = table()
        rows = fr.guide_rows(t)
        unit = t["height"] / t["heads"]
        self.assertEqual(rows[0], fr._row(t["height"]))
        self.assertEqual(rows[-1], fr._row(0.0))
        self.assertEqual(len(rows), math.floor(t["heads"]) + 2)
        self.assertAlmostEqual(fr.row_y(rows[1]), t["height"] - unit, delta=fr.pixel())


class TestTheSameWhateverTheHashSeed(unittest.TestCase):
    def test_the_review_decides_the_same(self):
        code = textwrap.dedent("""
            import hashlib, importlib.util, sys
            spec = importlib.util.spec_from_file_location("fritz_review", sys.argv[1] + "/fritz_review.py")
            fr = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fr)
            t = fr.rig.load("proportions.json")
            v, f, w = fr.rig.body(t)
            h = hashlib.sha256(repr((fr.rest_targets(t), fr.loose_parts(f), fr.guide_rows(t))).encode())
            for view in fr.OUTLINED:
                h.update(fr.outline(t, view))
            print(h.hexdigest())""")
        seen = set()
        for seed in ("0", "1", "4242"):
            done = subprocess.run([sys.executable, "-c", code, str(MODEL)], capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONHASHSEED=seed), timeout=120, check=True)
            seen.add(done.stdout.strip())
        self.assertEqual(len(seen), 1)


class TestPicturesStayOut(unittest.TestCase):
    def test_inside_the_repo_or_not(self):
        self.assertTrue(fr.inside_repo(ROOT / "desktop" / "public"))
        self.assertTrue(fr.inside_repo(ROOT))
        with TemporaryDirectory() as d:
            self.assertFalse(fr.inside_repo(Path(d) / "review"))

    def test_review_refuses_before_it_builds(self):
        stubs = {name: types.ModuleType(name) for name in ("bpy", "addon_utils", "numpy", "mathutils",
                                                            "mathutils.bvhtree")}
        stubs["mathutils"].Vector = object
        stubs["mathutils.bvhtree"].BVHTree = object
        with mock.patch.dict(sys.modules, stubs), mock.patch.object(sys, "path", list(sys.path)):
            review = _module("review")
        here = ROOT / f"review-here-{uuid.uuid4().hex}"     # unique, and removed if a fault makes it
        self.addCleanup(lambda: here.rmdir() if here.is_dir() else None)
        with mock.patch.object(review, "review") as reviewed, mock.patch.object(review.build_fritz, "pinned") as pin:
            with self.assertRaisesRegex(RuntimeError, "stay out of the repo"):
                review.main(["blender", "--", "--addon-dir", "a", "--out-dir", str(here)])
            reviewed.assert_not_called()
            pin.assert_not_called()
        self.assertFalse(here.exists())
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            review.arguments(["b", "--", "--addon-dir", "a", "--out-dir", "o", "--engine", "eevee"])
        self.assertEqual(review.arguments(["b", "--", "--addon-dir", "a", "--out-dir", "o"]).engine, "auto")


if __name__ == "__main__":
    unittest.main()
