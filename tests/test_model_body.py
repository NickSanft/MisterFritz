"""Plan 18, M2: his clothed body, as the scripts model it before Blender.

fritz_mesh.py is the kit (a cage, mirrored and smoothed, and cloth laid on
it); fritz_body.py builds him with it from design/. Blender only carries the
result into a VRM, so what matters about his shape is tested here. How he
looks is checked by review.py and by the owner's eye.
"""

import collections
import copy
import importlib.util
import io
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
import types
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "model"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, MODEL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


with mock.patch.object(sys, "path", [str(MODEL), *sys.path]):
    body = _module("fritz_body")
    palette = _module("fritz_palette")
    springs = _module("fritz_springs")
    glyphs = _module("fritz_glyphs")
rig = body.rig
kit = sys.modules["fritz_mesh"]


def closed(faces):
    """Every edge is run along once each way: closed, and wound one way."""
    count = kit.directed(faces)
    return all(n == 1 and count.get((b, a)) == 1 for (a, b), n in count.items())


def cube():
    """A cube of side 2, its faces outward, its weights a straight ramp in x."""
    m = kit.Mesh()
    for x, y, z in itertools.product((-1, 1), repeat=3):
        m.vert((x, y, z), {"a": (1 + x) / 2, "b": (1 - x) / 2})
    for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        m.face(f, "side" if f != (2, 3, 7, 6) else "top")
    return m


def ring(y, r=1.0, n=8):
    """A ring going from his left toward his front, as the cages' rows do."""
    return [(r * math.cos(2 * math.pi * k / n), y, r * math.sin(2 * math.pi * k / n)) for k in range(n)]


class TestTheKit(unittest.TestCase):
    def test_a_strip_faces_out_going_down_him(self):
        m = kit.loops([ring(1.0), ring(0.0)], [{"a": 1.0}] * 2, "t")
        self.assertTrue(closed(m.faces))
        self.assertAlmostEqual(kit.volume(m.verts, m.faces), 2 * math.sqrt(2))     # an octagon, 1 m tall
        self.assertEqual(kit.triangles(m.faces), 8 * 2 + 2 * 6)
        with self.assertRaisesRegex(ValueError, "8 and 7"):
            m.strip(list(range(8)), list(range(7)), "t")

    def test_the_cube_is_as_it_should_be(self):
        m = cube()
        self.assertTrue(closed(m.faces))
        self.assertAlmostEqual(kit.volume(m.verts, m.faces), 8.0)

    def test_joining_keeps_each_part_and_its_marks(self):
        a, b = cube(), cube()
        a.marks["one"] = [0, 1]
        b.marks["two"] = [2, 3]
        b.crease([0, 1], closed=False)
        m = kit.join([a, b])
        self.assertEqual((len(m.verts), len(m.faces)), (16, 12))
        self.assertEqual(m.marks, {"one": [0, 1], "two": [10, 11]})
        self.assertEqual(list(m.sharp), [(8, 9)])
        self.assertEqual(m.faces[6], tuple(v + 8 for v in cube().faces[0]))
        with self.assertRaisesRegex(ValueError, "'one'"):
            kit.join([a, a])

    def half(self):
        """Half a prism, open at x = 0: a run down his back, left and front."""
        m = kit.Mesh()
        upper, lower = ([m.vert((x, y, z), {"leftHand": 1.0}) for x, z in ((0, -1), (1, -1), (1, 1), (0, 1))]
                        for y in (1.0, 0.0))
        m.strip(upper, lower, "t", closed=False)
        m.face(list(reversed(upper)), "t")
        m.face(lower, "t")
        m.crease([upper[1], upper[2]], closed=False)
        m.marks.update(top=upper, sideL=[upper[1], upper[2]])
        return m

    def test_a_half_and_its_reflection_make_one_closed_part(self):
        m = kit.mirrored(self.half())
        self.assertTrue(closed(m.faces))
        self.assertAlmostEqual(kit.volume(m.verts, m.faces), 4.0)
        self.assertEqual(len(m.verts), 12)                      # the four on the middle are shared
        for v in m.marks["sideR"]:
            self.assertEqual(m.verts[v][0], -1.0)
            self.assertEqual(m.weights[v], {"rightHand": 1.0})
        self.assertEqual(len(m.marks["top"]), 6)
        self.assertEqual(len(m.sharp), 2)
        self.assertEqual({tuple(m.verts[v][0] for v in e) for e in m.sharp}, {(1.0, 1.0), (-1.0, -1.0)})
        apart = kit.mirrored(self.half(), weld=False)
        self.assertEqual(len(apart.verts), 16)

    def test_smoothing_is_catmull_clarks(self):
        """A cube's corners go to 5/9, its edges' middles to 3/4 and its
        faces' middles stay: the textbook first step."""
        m = cube()
        m.marks["corner"] = [7]
        s = kit.subdivided(m)
        self.assertEqual((len(s.verts), len(s.faces)), (26, 24))
        self.assertTrue(closed(s.faces))
        self.assertGreater(kit.volume(s.verts, s.faces), 0)
        for got in s.verts[7]:
            self.assertAlmostEqual(got, 5 / 9)
        self.assertEqual(s.marks, {"corner": [7]})
        reach = sorted({round(max(abs(c) for c in v), 6) for v in s.verts})
        self.assertEqual(reach, [round(5 / 9, 6), 0.75, 1.0])
        self.assertEqual(s.tags.count("top"), 4)
        for v, w in zip(s.verts, s.weights):                    # the weights blend as the points do
            self.assertAlmostEqual(w["a"], (1 + v[0]) / 2)
            self.assertAlmostEqual(sum(w.values()), 1.0)

    def test_a_sharp_edge_is_smoothed_along_itself_alone(self):
        m = cube()
        m.crease([2, 3, 7, 6])                                  # round its top
        s = kit.subdivided(m)
        self.assertEqual(s.verts[7], (0.75, 1.0, 0.75))         # the loop's corner stays at the top
        self.assertEqual(len(s.sharp), 8)
        for a, b in s.sharp:
            self.assertEqual((s.verts[a][1], s.verts[b][1]), (1.0, 1.0))
        for e in kit.directed(cube().faces):
            m.sharp[kit.edge(*e)] = True
        s = kit.subdivided(m)
        self.assertEqual(s.verts[:8], [tuple(float(c) for c in v) for v in cube().verts])
        self.assertAlmostEqual(kit.volume(s.verts, s.faces), 8.0)

    def test_one_sharp_edge_at_a_corner_changes_nothing_there(self):
        m = cube()
        m.crease([6, 7], closed=False)
        for got in kit.subdivided(m).verts[7]:
            self.assertAlmostEqual(got, 5 / 9)

    def test_an_open_edge_counts_as_sharp(self):
        m = cube()
        del m.faces[3], m.tags[3]                               # no top
        self.assertEqual(kit.subdivided(m).verts[7], (0.75, 1.0, 0.75))

    def test_the_front_is_what_faces_forward_nearest(self):
        near, far = cube(), cube()
        near.verts = [(x * 0.5, y * 0.5, z + 1) for x, y, z in near.verts]
        front = kit.Front(kit.join([far, near]))
        self.assertAlmostEqual(front.at(0.31, -0.27)[0], 2.0)
        self.assertAlmostEqual(front.at(0.31, -0.27)[1]["a"], 0.81)
        self.assertAlmostEqual(front.at(0.81, -0.27)[0], 1.0)
        with self.assertRaisesRegex(ValueError, "x = 1.200"):
            front.at(1.2, 0.0)
        behind = cube()
        behind.faces, behind.tags = behind.faces[4:5], behind.tags[4:5]     # the face looking back alone
        with self.assertRaisesRegex(ValueError, "nothing to lay on"):
            kit.Front(behind).at(0.31, -0.27)

    def test_the_front_of_a_slope_is_between_its_corners(self):
        m = kit.Mesh()
        for p, bone in (((0, 0, 0), "a"), ((1, 0, 3), "b"), ((0, 1, 6), "c")):
            m.vert(p, {bone: 1.0})
        m.face((0, 1, 2), "t")
        z, w = kit.Front(m).at(0.2, 0.3)
        self.assertAlmostEqual(z, 0.2 * 3 + 0.3 * 6)
        for bone, share in (("a", 0.5), ("b", 0.2), ("c", 0.3)):
            self.assertAlmostEqual(w[bone], share)

    def test_a_sheet_lies_proud_of_the_cloth_and_is_closed(self):
        front = kit.Front(cube())
        grid = [[(0.5 - 0.2 * c, 0.4 - 0.1 * r) for c in range(4)] for r in range(3)]
        m = kit.laid(grid, front, 0.05, "t", sink=0.01)
        self.assertTrue(closed(m.faces))
        self.assertAlmostEqual(kit.volume(m.verts, m.faces), 0.6 * 0.2 * 0.06)
        self.assertEqual(sorted({round(v[2], 9) for v in m.verts}), [0.99, 1.05])
        self.assertEqual(len(m.sharp), 2 * 10)                  # round the rim, outside and in
        self.assertAlmostEqual(m.weights[0]["a"], 0.75)

    def test_a_soft_corner_leans_to_its_wider_face(self):
        m = kit.Mesh()
        for p in ((0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0), (0, 0, -1), (4, 0, -1)):
            m.vert(p, {"a": 1.0})
        m.face((0, 1, 2, 3), "t")                               # 12 square, facing +z
        m.face((0, 4, 5, 1), "t")                               # 4 square, facing -y
        got = kit.leaning(m, [(0, 1)])
        self.assertEqual(sorted(got), [0, 1])
        for v in (0, 1):
            for c, want in zip(got[v], (0.0, -4 / math.sqrt(160), 12 / math.sqrt(160))):
                self.assertAlmostEqual(c, want)
        # Wherever it stands.
        m.verts = [(x + 7, y - 5, z + 3) for x, y, z in m.verts]
        for c, want in zip(kit.leaning(m, [(0, 1)])[0], got[0]):
            self.assertAlmostEqual(c, want)
        self.assertEqual(kit.leaning(m, []), {})
        m.face((3, 2, 1, 0), "t")                               # the first face again, turned round
        with self.assertRaisesRegex(ValueError, "round vertex 2 point every way"):
            kit.leaning(m, [(2, 3)])


class TestHisBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.g = rig.load("proportions.json"), rig.load("garments.json")
        cls.made, cls.targets = body.parts(cls.t, cls.g)
        cls.parts = dict(cls.made)
        cls.him, cls.sizes = body.figure(cls.t, cls.g)
        cls.js = rig.t_pose(cls.t)

    def tagged(self, *tags, part=None):
        m = self.parts[part] if part else self.him
        return [m.verts[v] for v in sorted({v for f, t in zip(m.faces, m.tags) if t in tags for v in f})]

    def test_every_part_is_closed_and_faces_outward(self):
        self.assertEqual([name for name, _ in self.made],
                         ["coat", "trousers", "shoes", "neck", "head", "tails", "shirt collar", "coat collar",
                          "lapels", "vest", "vest points", "cravat", "buttons"])
        for name, m in self.made:
            with self.subTest(part=name):
                self.assertTrue(closed(m.faces))
                self.assertGreater(kit.volume(m.verts, m.faces), 0)
                self.assertEqual({v for f in m.faces for v in f}, set(range(len(m.verts))))     # none unused
                self.assertEqual(len(m.faces), len(m.tags))

    def test_each_pair_is_wound_outward_on_both_sides(self):
        """A pair whose halves were wound opposite ways would pass a total."""
        for name in ("shoes", "tails", "lapels", "vest", "vest points", "buttons"):
            m = self.parts[name]
            for side in (1, -1):
                faces = [f for f in m.faces if side * sum(m.verts[v][0] for v in f) > 0]
                with self.subTest(part=name, side=side):
                    self.assertEqual(len(faces), len(m.faces) // 2)
                    self.assertTrue(closed(faces))
                    self.assertGreater(kit.volume(m.verts, faces), 0)

    def test_his_weights_are_whole_and_name_his_bones(self):
        bones = {b["name"] for b in body.bones(self.t, self.g)}
        self.assertEqual(len(self.him.weights), len(self.him.verts))
        for w in self.him.weights:
            self.assertLessEqual(len(w), rig.MAX_INFLUENCES)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=9)
            self.assertLessEqual(set(w), bones)
        used = {b for w in self.him.weights for b in w}
        # And every bone moves something, but the two that only mark where a tail ends.
        self.assertEqual(bones - used, {"leftTailEnd", "rightTailEnd"})

    def test_he_is_symmetric(self):
        """Each vertex of his left has a twin, its weights on the twin bones,
        and his right has no others."""
        def key(p):             # to 0.01 mm, the steps set where no design number falls
            return tuple(math.floor(c * 1e5 + 0.3137) for c in (abs(p[0]), *p[1:]))

        at = {}
        for p, w in zip(self.him.verts, self.him.weights):
            if p[0] <= 1e-9:
                at.setdefault(key(p), []).append(w)
        def other(b):
            return "left" + b[5:] if b.startswith("right") else rig.mirror_bone(b)

        self.assertEqual(sum(p[0] > 1e-9 for p in self.him.verts), sum(p[0] < -1e-9 for p in self.him.verts))
        for p, w in zip(self.him.verts, self.him.weights):
            if p[0] < 0:
                continue
            twins = at.get(key(p), [])
            want = {other(b): v for b, v in w.items()}
            self.assertTrue(any(all(abs(t.get(b, 0) - want.get(b, 0)) < 1e-6 for b in {*t, *want}) for t in twins), p)

    def test_his_rings_measure_what_the_table_says(self):
        pad = self.g["sleeve"]["pad"]
        self.assertEqual(list(self.targets), ["chest", "ribs", "waist", "shoulderL", "elbowL", "wristL", "hips",
                                              "kneeL", "calfL"])
        for name, (rx, rz) in self.sizes.items():
            got = body.ring_size([self.him.verts[v] for v in self.him.marks[name]], name)
            with self.subTest(ring=name):
                extra = pad / 2 if name.startswith("shoulder") else 0.0
                self.assertEqual((rx, rz), (self.js[name][3] + extra, self.js[name][4]))
                self.assertAlmostEqual(got[0], rx, delta=0.002 * rx)
                self.assertAlmostEqual(got[1], rz, delta=0.002 * rz)
        self.assertEqual(self.sizes["kneeR"], self.sizes["kneeL"])
        self.assertIn("wristR", self.sizes)

    def test_what_is_laid_on_him_is_never_under_him(self):
        """Not at its corners alone: a flat face can cut through a bend."""
        coat, legs = kit.Front(self.parts["coat"]), kit.Front(self.parts["trousers"])
        for name, cloth in (("lapels", coat), ("vest", coat), ("vest points", legs)):
            m, lowest = self.parts[name], 1.0
            for f in m.faces:
                if len(f) != 4 or min(abs(m.verts[v][0]) for v in f) > 0.0995 and name == "vest points":
                    continue                                    # past there his side turns away
                a, b, c, _ = (m.verts[v] for v in f)
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-9:
                    continue                                    # its back or its rim
                for shares in ((1, 1, 1, 1), (1, 1, 0, 0), (0, 1, 1, 0), (0, 0, 1, 1), (1, 0, 0, 1)):
                    x, y, z = (sum(s * m.verts[v][k] for s, v in zip(shares, f)) / sum(shares) for k in range(3))
                    lowest = min(lowest, z - cloth.at(x, y)[0])
            with self.subTest(part=name):
                self.assertGreater(lowest, 0.0005)

    def test_an_arms_ring_is_measured_up_and_down(self):
        points = [(5.0, 1.0, 0.0), (5.1, 3.0, 0.0), (5.0, 2.0, 3.0), (5.0, 2.0, -3.0)]
        self.assertEqual(body.ring_size(points, "elbowR"), (1.0, 3.0))
        self.assertAlmostEqual(body.ring_size(points, "kneeL")[0], 0.05)
        self.assertAlmostEqual(body.ring_size(points, "chest")[0], 5.1)

    def test_he_stands_on_the_floor_and_reaches_his_crown(self):
        ys = [v[1] for v in self.him.verts]
        self.assertAlmostEqual(min(ys), 0.0, places=9)
        self.assertAlmostEqual(max(ys), self.t["head"]["top"], places=6)
        self.assertLess(max(v[1] for v in self.tagged("trousers")), self.js["neckBase"][1])

    def test_his_middle_is_as_round_as_the_rest_of_him(self):
        """Smoothed whole, then: halves smoothed apart would leave a keel
        down his back and the fork of his trousers sharp."""
        for name, height in (("coat", 1.42), ("trousers", 1.06)):
            m = self.parts[name]
            over = {}
            for n, f in enumerate(m.faces):
                for a, b in zip(f, f[1:] + f[:1]):
                    over.setdefault(kit.edge(a, b), []).append(n)
            worst = 0.0
            for (a, b), (p, q) in over.items():
                if m.verts[a][0] == m.verts[b][0] == 0.0 and m.verts[a][2] < -0.05 and abs(m.verts[a][1] - height) < 0.06:
                    u, v = (self.normal(m, m.faces[n]) for n in (p, q))
                    worst = max(worst, math.degrees(math.acos(min(1.0, sum(i * j for i, j in zip(u, v))))))
            with self.subTest(part=name):
                self.assertGreater(worst, 0.0)
                self.assertLess(worst, 9.0)

    @staticmethod
    def normal(m, f):
        a, b, c = (m.verts[v] for v in f[:3])
        return rig._unit(rig._cross(rig._sub(b, a), rig._sub(c, a)))

    def test_he_keeps_to_the_budgets(self):
        total = kit.triangles(self.him.faces)
        self.assertLess(total, 18000)            # of 30,000: his face, props and spectral hands come later
        self.assertGreater(total, 8000)

    def test_his_head_is_the_egg_with_a_hollow_cut_in_its_front(self):
        head, hollow = self.t["head"], self.t["hollow"]
        m = self.parts["head"]
        self.assertTrue(all(w == {"head": 1.0} for w in m.weights))
        ys = [v[1] for v in m.verts]
        self.assertAlmostEqual(max(ys), head["top"], places=6)
        self.assertAlmostEqual(min(ys), head["chin"], places=6)
        centre, _, _, out = rig.face_plane(self.t)
        depth = [rig._dot(rig._sub(v, centre), out) for v in m.verts]
        n = body.HEAD_SIDES
        for d in depth[:n]:
            self.assertAlmostEqual(d, -hollow["inset"])         # the floor
        for d in depth[n:2 * n]:
            self.assertAlmostEqual(d, 0.0)                      # the rim
        self.assertLessEqual(max(depth), 1e-9)                  # nothing stands before his face
        self.assertEqual(m.tags.count("hollow"), n + 1)
        floor = m.faces[-2]
        self.assertEqual((m.tags[-2], set(floor)), ("hollow", set(range(n))))
        self.assertEqual(len(m.sharp), 2 * n)                   # the rim and the floor are crisp
        for (x, y, z) in m.verts[2 * n:]:
            w, d = rig.egg_half(head, y)
            if w > 1e-6:
                self.assertAlmostEqual((x / w) ** 2 + ((z - head["z"]) / d) ** 2, 1.0, places=4)

    def test_his_neck_goes_up_into_his_head_and_down_into_his_coat(self):
        ys = [v[1] for v in self.parts["neck"].verts]
        self.assertGreater(max(ys), self.t["head"]["chin"] + 0.05)
        self.assertLess(min(ys), self.g["torso"]["shoulders"][0][0])

    def along(self, y):
        """A height down his lowered forearm, as a place along the T-pose's."""
        elbow, wrist = self.t["joints"]["elbowL"], self.t["joints"]["wristL"]
        f = (elbow[1] - y) / (elbow[1] - wrist[1])
        return self.js["elbowL"][0] + (self.js["wristL"][0] - self.js["elbowL"][0]) * f

    def test_his_sleeve_cuff_and_glove_end_where_the_table_says(self):
        cut = self.t["garment"]
        m = self.parts["coat"]
        sleeve, cuff = self.along(cut["sleeve"]), self.along(cut["cuff"])
        self.assertAlmostEqual(max(v[0] for v in self.tagged("coat", part="coat")), sleeve, places=6)
        self.assertAlmostEqual(min(v[0] for v in self.tagged("cuff", part="coat") if v[0] > 0), sleeve, places=6)
        self.assertAlmostEqual(max(v[0] for v in self.tagged("cuff", part="coat")), cuff, places=6)
        x, y = sleeve, self.js["wristL"][1]
        reach = [v[1] - y for v in m.verts if abs(v[0] - x) < 1e-6]
        self.assertAlmostEqual(max(reach), self.g["sleeve"]["rx"], delta=0.0005)     # a step, not a slope
        self.assertTrue(any(abs(r - self.g["cuff"]["rx"]) < 0.0005 for r in reach))

    def test_his_hand_is_as_long_as_the_table_says(self):
        tip = self.js["fingertipsL"]
        reach = max(v[0] for v in self.tagged("glove")) - tip[0]
        self.assertAlmostEqual(reach, sheet_reach(tip), delta=0.02 * (tip[0] - self.js["wristL"][0]))
        ahead = [v for v in self.tagged("glove") if v[0] > 0 and v[2] > self.js["wristL"][2] + 0.06]
        self.assertTrue(ahead)                                  # his thumb, forward of his palm
        self.assertLess(max(v[0] for v in ahead), self.js["knucklesL"][0] + 0.03)

    def test_his_fingers_have_a_vrms_bones(self):
        bones = body.finger_bones(self.t, self.g)
        fingers = [(f, ("Proximal", "Intermediate", "Distal")) for f in ("Little", "Ring", "Middle", "Index")]
        want = {}
        for side in ("left", "right"):
            for finger, joints in [("Thumb", ("Metacarpal", "Proximal", "Distal")), *fingers]:
                parent = f"{side}Hand"
                for joint in joints:
                    want[f"{side}{finger}{joint}"] = parent
                    parent = f"{side}{finger}{joint}"
        self.assertEqual({b["name"]: b["parent"] for b in bones}, want)
        self.assertEqual(len(bones), 30)
        by = {b["name"]: b for b in bones}
        for n, b in enumerate(bones):
            self.assertTrue(b["humanoid"])
            self.assertLess([c["name"] for c in bones].index(b["parent"]) if b["parent"] in by else -1, n)
            if b["parent"] in by:
                self.assertEqual(b["head"], by[b["parent"]]["tail"])
            if b["name"].startswith("left"):
                r = by["right" + b["name"][4:]]
                for end in ("head", "tail"):
                    self.assertEqual(r[end], (-b[end][0], *b[end][1:]))
        # From the back of his hand to the front, his thumb ahead of them all.
        z = [by[f"left{f}Proximal"]["head"][2] for f in ("Little", "Ring", "Middle", "Index")]
        self.assertEqual(z, sorted(z))
        self.assertGreater(by["leftThumbMetacarpal"]["head"][2], z[-1])

    @staticmethod
    def turned(p, pivot, cross, drop):
        """A point of his left hand, turned about a joint (degrees): drop
        toward his palm, as his fingers close, then cross under it, as his
        thumb does."""
        x, y, z = (a - b for a, b in zip(p, pivot))
        c, s = math.cos(math.radians(drop)), math.sin(math.radians(drop))
        x, y = c * x + s * y, c * y - s * x
        c, s = math.cos(math.radians(cross)), math.sin(math.radians(cross))
        x, z = c * x + s * z, c * z - s * x
        return tuple(a + b for a, b in zip((x, y, z), pivot))

    def test_his_fingers_bend_where_their_bones_meet(self):
        """Round each joint the glove is shared half and half, and at a right
        angle the cloth on the inside of the bend doesn't cross itself."""
        verts, weights = self.him.verts, self.him.weights
        bones = {b["name"]: b for b in body.finger_bones(self.t, self.g)}
        for finger in ("Little", "Ring", "Middle", "Index"):
            chain = [f"left{finger}{j}" for j in ("Proximal", "Intermediate", "Distal")]
            for before, joint in zip(chain, chain[1:]):
                at, moving = bones[joint]["head"], chain[chain.index(joint):]
                share = {n: sum(w.get(b, 0.0) for b in moving) for n, w in enumerate(weights) if joint in w}
                with self.subTest(joint=joint):
                    ring = [n for n, s in share.items() if set(weights[n]) == {before, joint} and abs(s - 0.5) < 1e-6]
                    self.assertEqual(len(ring), 12)
                    middle = [sum(verts[n][k] for n in ring) / 12 for k in range(3)]
                    self.assertLess(math.dist(middle, at), 0.0005)
                    bent = {n: tuple(a + (b - a) * s for a, b in zip(verts[n], self.turned(verts[n], at, 0, 90)))
                            for n, s in share.items()}
                    crossed, faces = [], [f for f in self.him.faces if all(n in share for n in f)]
                    self.assertGreater(len(faces), 40)
                    for f in faces:
                        turn = 90 * sum(share[n] for n in f) / len(f)
                        want = self.turned(self.normal(self.him, f), (0, 0, 0), 0, turn)
                        now = self.normal(types.SimpleNamespace(verts=bent), f)
                        if sum(a * b for a, b in zip(now, want)) <= 0:
                            crossed.append(f)
                    self.assertEqual(crossed, [])

    def test_he_can_snap_his_fingers(self):
        """His thumb's tip and his middle finger's touch, each joint well
        within what a hand can do."""
        bones = {b["name"]: b for b in body.finger_bones(self.t, self.g)}

        def tip(finger, turns):
            chain = [bones[f"left{finger}{joint}"] for joint, _, _ in turns]
            p = chain[-1]["tail"]
            for bone, (_, cross, drop) in zip(reversed(chain), reversed(turns)):
                p = self.turned(p, bone["head"], cross, drop)
            return p

        thumb = tip("Thumb", [("Metacarpal", 64, 27), ("Proximal", 42, 17), ("Distal", 23, 8)])
        middle = tip("Middle", [("Proximal", 0, 72), ("Intermediate", 0, 74), ("Distal", 0, 34)])
        touching = self.g["hand"]["thumb"]["radius"] + self.g["hand"]["fingers"][2]["radius"]
        self.assertLess(math.dist(thumb, middle), touching)

    def test_past_the_bend_his_sleeve_moves_with_his_arm_alone(self):
        """A little shoulder left on it would push the lowered sleeve out."""
        shoulder, elbow = self.js["shoulderL"][0], self.js["elbowL"][0]
        seen = 0
        for v, w in zip(self.parts["coat"].verts, self.parts["coat"].weights):
            if shoulder + 0.18 * (elbow - shoulder) < v[0] < shoulder + 0.3 * (elbow - shoulder):
                self.assertGreater(w.get("leftUpperArm", 0.0), 0.999)
                seen += 1
        self.assertGreaterEqual(seen, 24)

    def bent(self, degrees):
        """His coat's points with his left forearm bent forward this far, its
        helper bone half as far, as the desk skins him."""
        at = self.js["elbowL"][:3]

        def turned(p, a):
            x, z = p[0] - at[0], p[2] - at[2]
            return (at[0] + x * math.cos(a) - z * math.sin(a), p[1], at[2] + x * math.sin(a) + z * math.cos(a))

        out = []
        for p, w in zip(self.parts["coat"].verts, self.parts["coat"].weights):
            moved = {"leftLowerArm": turned(p, math.radians(degrees)), "leftLowerArmHelper": turned(p, math.radians(degrees / 2))}
            out.append(tuple(sum(w[b] * moved.get(b, p)[k] for b in w) for k in range(3)))
        return out

    def test_his_elbow_keeps_its_thickness_when_bent(self):
        """Blended over the length of his arm, the sleeve curved like a hose,
        and bent as he listens it lost over a third of its thickness."""
        x, fold = self.js["elbowL"][0], self.g["sleeve"]["fold"]
        rings = {}
        for v, p in enumerate(self.parts["coat"].verts):
            if abs(p[0] - x) < fold:
                rings.setdefault(round(p[0] - x, 4), []).append(v)
        self.assertEqual({len(ring) for ring in rings.values()}, {24})
        self.assertTrue(min(rings) < 0 < max(rings) and 0 in rings, sorted(rings))

        def thick(ring, degrees):
            points = self.bent(degrees)
            return max(math.dist(points[a], points[b]) for a in ring for b in ring)

        self.assertAlmostEqual(thick(rings[0], 0), 2 * self.js["elbowL"][4], delta=0.001)
        for degrees in (45, 90, 124, 149):      # the last two, his bow and his listening
            for off, ring in rings.items():
                # At the corner nearly all of it; beside it, where one bone
                # gives way to the next, some goes however it is blended.
                with self.subTest(bent=degrees, off=off):
                    self.assertGreater(thick(ring, degrees), (0.75 if off else 0.9) * thick(ring, 0))
        # And either side of the corner it is straight, one bone's alone.
        for side, bone in ((-1, "leftUpperArm"), (1, "leftLowerArm")):
            beyond = [w.get(bone, 0.0) for p, w in zip(self.parts["coat"].verts, self.parts["coat"].weights)
                      if 1.3 * fold < side * (p[0] - x) < 0.1]
            self.assertGreaterEqual(len(beyond), 24)
            self.assertGreater(min(beyond), 0.999)

    def test_the_side_of_his_hip_goes_with_his_leg(self):
        """So a step or a bow doesn't fold his trousers at the fork alone."""
        m, seat = self.parts["trousers"], self.g["trousers"]["seat"]
        level = [(v, w) for v, w in zip(m.verts, m.weights) if abs(v[1] - seat[0]) < 0.004]
        for side, leg in ((1, "leftUpperLeg"), (-1, "rightUpperLeg")):
            out = [w.get(leg, 0.0) for v, w in level if side * v[0] > 0.9 * seat[1]]
            self.assertTrue(out)
            self.assertGreater(min(out), 0.25)
        back = [w for v, w in zip(m.verts, m.weights) if abs(v[0]) < 0.02 and v[2] < -0.09 and abs(v[1] - seat[0]) < 0.01]
        self.assertTrue(back)
        self.assertGreater(min(w["hips"] for w in back), 0.8)

    def test_his_coat_is_cut_at_the_waist_and_open_on_his_vest(self):
        cut, torso = self.t["garment"], self.g["torso"]
        trunk = [v for v in self.tagged("coat", "vest", part="coat")]
        self.assertAlmostEqual(min(v[1] for v in trunk), cut["cutaway"])
        hem, under = (max(v[0] for v in trunk if lo < v[1] - cut["cutaway"] < hi)
                      for lo, hi in ((-1e-9, 1e-9), (1e-4, 6e-4)))
        self.assertAlmostEqual(hem - under, torso["hem"] / 2, delta=0.001)      # it turns under, flat
        self.assertAlmostEqual(body.opening(torso, 1.235), torso["opening"][-1][1])
        m = self.parts["coat"]
        creases = {}
        for e in m.sharp:                                       # the coat's edge, and the vest's behind it
            for v in e:
                x, y, z = m.verts[v]
                if 0 < x < 0.06 and 1.26 < y < 1.5:
                    creases.setdefault(round(y, 5), []).append((x, z))
        self.assertGreater(len(creases), 5)
        for y, edge in creases.items():
            edge.sort()
            (_, vest), (x, coat) = edge[0], edge[-1]
            self.assertAlmostEqual(coat - vest, torso["proud"], delta=0.002)
            self.assertAlmostEqual(x, body.opening(torso, y), delta=0.003)

    def test_his_tails_fall_from_under_his_coat_to_his_calf(self):
        cut, g = self.t["garment"], self.g["tails"]
        tails = self.parts["tails"].verts
        self.assertAlmostEqual(min(v[1] for v in tails), cut["tailsHem"], delta=0.002)
        self.assertGreater(max(v[1] for v in tails), cut["cutaway"])
        self.assertAlmostEqual(min(v[2] for v in tails if v[1] < cut["tailsHem"] + 0.002), cut["tailsBack"], delta=0.002)
        self.assertGreaterEqual(min(abs(v[0]) for v in tails), cut["vent"] - g["thickness"])
        hem = [v[0] for v in tails if 0 < v[0] and v[1] < cut["tailsHem"] + 0.05]
        self.assertAlmostEqual(max(hem), cut["vent"] + cut["tailsWidth"], delta=0.006)     # as wide as the table says
        self.assertAlmostEqual(min(hem), cut["vent"] + cut["tailsPart"], delta=0.004)       # they part toward the hem
        self.assertAlmostEqual(max(v[2] for v in tails if v[1] < cut["tailsHem"] + cut["tailsRound"] + 0.002),
                               cut["tailsHemFront"], delta=0.004)
        cloth = body.Tail(self.t, self.g, self.js)                              # slowly at first, then faster
        self.assertAlmostEqual(cloth.at(0.0, (self.js["hips"][1] + cut["tailsHem"]) / 2)[0],
                               cut["vent"] + cut["tailsPart"] / 4)
        self.assertAlmostEqual(min(v[1] for v in tails if v[2] > cut["tailsHemFront"] - 0.002),
                               cut["tailsHem"] + cut["tailsRound"], delta=0.002)        # their front edges end higher

    def test_his_tails_show_on_both_sides_of_his_legs_from_the_front(self):
        """Seen from straight ahead, from his fingertips down to where their
        hem is rounded off: a strip wide enough to see on his desk."""
        def reach(part, y, side):
            return max(side * v[0] for v in self.parts[part].verts if abs(v[1] - y) < 0.035)

        for side in (1, -1):
            for y in (0.66, 0.6, 0.54, 0.48):
                self.assertGreater(reach("tails", y, side), reach("trousers", y, side) + 0.03, (side, y))

    def test_his_tails_have_bones_down_behind_his_legs(self):
        g, every = self.g["tails"], body.bones(self.t, self.g)
        self.assertEqual([b["name"] for b in every[:len(rig.bones(self.t)) + 30]],
                         [b["name"] for b in rig.bones(self.t) + body.finger_bones(self.t, self.g)])
        tails = every[len(rig.bones(self.t)) + 30:]
        left, right = tails[:4], tails[4:]
        self.assertEqual([b["name"] for b in left], g["bones"])
        self.assertEqual([b["parent"] for b in left], ["hips", *g["bones"][:-1]])
        for b, above in zip(left[1:], left):
            self.assertEqual(b["head"], above["tail"])
        self.assertAlmostEqual(left[-1]["tail"][1], self.t["garment"]["tailsHem"], delta=0.01)      # they reach its hem
        self.assertEqual([b["head"][1] for b in left], g["joints"])
        self.assertTrue(all(g["top"] > y > self.t["garment"]["tailsHem"] for y in g["joints"]))
        cloth = [v for v in self.parts["tails"].verts if v[0] > 0]
        for b in left:
            self.assertFalse(b["humanoid"])
            near = [v for v in cloth if abs(v[1] - b["head"][1]) < 0.05]
            self.assertLess(min(v[0] for v in near), b["head"][0])                  # cloth to either side of it
            self.assertGreater(max(v[0] for v in near), b["head"][0] + 0.03)
            self.assertLess(min(math.dist(v, b["head"]) for v in cloth), 0.05)      # and it in the cloth
        for b in left[1:]:                              # behind his leg, so that his leg can push it
            leg = min((self.js[j] for j in ("hipL", "kneeL", "calfL")), key=lambda j: abs(j[1] - b["head"][1]))
            self.assertLess(abs(b["head"][0] - leg[0]), leg[3], b["name"])
            self.assertLess(b["head"][2], leg[2] - leg[4], b["name"])
        for a, b in zip(left, right, strict=True):
            self.assertEqual((b["name"], b["parent"]), (rig.mirror_bone(a["name"]), rig.mirror_bone(a["parent"])))
            for end in ("head", "tail"):
                self.assertEqual(b[end], (-a[end][0], *a[end][1:]))

    def test_his_tails_swing_by_their_bones_alone_below_his_coat(self):
        g, m = self.g["tails"], self.parts["tails"]
        own, joints = g["bones"][:-1], g["joints"]
        halves = [(a + b) / 2 for a, b in zip(joints, joints[1:])]
        for v, w in zip(m.verts, m.weights):
            side = [rig.mirror_bone(b) for b in own] if v[0] < 0 else own
            share = [w.get(b, 0.0) for b in side]
            still = w.get("hips", 0.0) + w.get("spine", 0.0)
            self.assertAlmostEqual(sum(share) + still, 1.0)
            if v[1] > g["top"] - 0.001:
                self.assertEqual(sum(share), 0.0)           # where his coat covers it, it is his coat's
            if v[1] < halves[0]:
                self.assertAlmostEqual(still, 0.0)
            if v[1] < halves[-1]:
                self.assertAlmostEqual(share[-1], 1.0)
            self.assertLessEqual(sum(s > 1e-9 for s in share), 2)
            for s, joint in zip(zip(share, share[1:]), joints[1:]):
                if abs(v[1] - joint) < 0.01:
                    self.assertAlmostEqual(s[0], 0.5, delta=0.06)       # bends at the joint
                    self.assertAlmostEqual(s[1], 0.5, delta=0.06)
        cloth = body.Tail(self.t, self.g, self.js)
        self.assertGreater(cloth.weights(joints[0])[own[0]], 0.3)           # it gives from where his coat ends
        for joint, above, below in zip(joints[1:], own, own[1:]):
            self.assertEqual({above: 0.5, below: 0.5}, {b: round(s, 9) for b, s in cloth.weights(joint).items() if s > 1e-9})

    def test_his_tails_hang_clear_of_his_trousers(self):
        """Below his coat's hem no point of a tail is inside his legs: a line
        back from it crosses his trousers an even number of times."""
        legs = self.parts["trousers"]
        tris = [tuple(legs.verts[v] for v in (f[0], f[k], f[k + 1])) for f in legs.faces for k in range(1, len(f) - 1)]
        inside = 0
        for x, y, z in self.parts["tails"].verts:
            if y > self.t["garment"]["cutaway"] - 0.005 or x < 0:
                continue
            x, y, crossed = x + 1.3e-7, y + 1.7e-7, 0
            for a, b, c in tris:
                if not min(a[1], b[1], c[1]) <= y <= max(a[1], b[1], c[1]):
                    continue
                area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if abs(area) < 1e-15:
                    continue
                s = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area
                t = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area
                if s >= 0 and t >= 0 and s + t <= 1 and a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]) < z:
                    crossed += 1
            inside += crossed % 2
        self.assertEqual(inside, 0)

    def test_his_collars_stand_round_his_neck_open_at_the_front(self):
        cut, g = self.t["garment"], self.g["collars"]
        for name, top in (("shirt", cut["collar"] + g["shirt"]["rise"]), ("coat", cut["collar"])):
            verts = self.parts[f"{name} collar"].verts
            with self.subTest(collar=name):
                self.assertAlmostEqual(max(v[1] for v in verts), top, delta=0.002)
                self.assertAlmostEqual(max(v[1] for v in verts if v[2] < -0.05), top, delta=0.002)     # high behind
                middle = [v for v in verts if abs(v[0]) < 0.008 and v[2] > 0]
                self.assertEqual(middle, [])
        self.assertLess(cut["collar"] + g["shirt"]["rise"], self.t["head"]["chin"])

    def test_his_lapels_and_buttons_lie_on_his_coat(self):
        coat = kit.Front(self.parts["coat"])
        lapels, g = self.parts["lapels"], self.g["lapel"]
        proud = [v[2] - coat.at(v[0], v[1])[0] for v in lapels.verts]
        self.assertAlmostEqual(max(proud), g["lift"], delta=0.0005)
        peak = max(g["rows"], key=lambda r: r[1])
        self.assertAlmostEqual(max(v[0] for v in lapels.verts), peak[1])
        self.assertAlmostEqual(max(lapels.verts, key=lambda v: v[0])[1], peak[0])
        buttons, spec = self.parts["buttons"], self.t["garment"]["buttons"]
        faces, folds = kit.Front(buttons), kit.Front(lapels)
        on_lapel = 0
        for side in (1, -1):
            for y in spec["y"]:
                with self.subTest(side=side, y=y):
                    stands = faces.at(side * spec["x"], y)[0] - coat.at(side * spec["x"], y)[0]
                    self.assertGreater(stands, 0.8 * self.g["button"]["height"])
                    self.assertLess(stands, self.g["button"]["height"] + g["lift"] + 0.001)
                    try:
                        fold = folds.at(side * spec["x"], y)[0]
                    except ValueError:
                        continue                                # this one is on his coat
                    self.assertGreater(faces.at(side * spec["x"], y)[0] - fold, 0.8 * self.g["button"]["height"])
                    on_lapel += 1
        self.assertGreater(on_lapel, 0)
        under = kit.Front(kit.join([self.parts["coat"], lapels]))
        for side in (1, -1):                                    # and no lapel's edge covers part of one
            for y in spec["y"]:
                for n in range(24):
                    a = 2 * math.pi * n / 24
                    at = (side * spec["x"] + 0.0084 * math.cos(a), y + 0.0084 * math.sin(a))
                    with self.subTest(side=side, y=y, turn=15 * n):
                        self.assertGreater(faces.at(*at)[0] - under.at(*at)[0], 0.001)
        for v in buttons.verts[:body.BUTTON_SIDES]:             # nor can you see behind one
            self.assertLess(v[2], coat.at(v[0], v[1])[0])
        self.assertEqual(len(fr_parts(buttons.faces)), 2 * len(spec["y"]))
        wide = max(v[0] for v in buttons.verts) - min(v[0] for v in buttons.verts if v[0] > 0)
        self.assertAlmostEqual(wide, 2 * spec["radius"], delta=0.0002)

    def test_his_shoes_stand_flat_on_a_crisp_sole(self):
        m, rows = self.parts["shoes"], len(self.g["shoe"]["rows"])
        self.assertEqual(len(m.sharp), 2 * 2 * 2 * (rows - 1))  # each shoe's two edges, each edge split by smoothing
        flat = min(v[1] for v in m.verts)
        self.assertTrue(any(abs(m.verts[a][1] - flat) < 1e-9 for a, _ in m.sharp))
        self.assertTrue({v for e in m.sharp for v in e} <= {v for f in m.faces for v in f})

    def test_his_vest_fills_the_opening_and_comes_to_two_points(self):
        cut = self.t["garment"]
        v = (self.js["neckBase"][1] + cut["cutaway"]) / 2
        inner = {}
        for x, y, _ in self.parts["vest"].verts:
            if x > 0:
                inner[round(y, 6)] = min(x, inner.get(round(y, 6), 1.0))
        for y, x in inner.items():
            with self.subTest(y=y):
                (self.assertLess if y < v + 1e-6 else self.assertGreater)(x, 0.001)        # the V, then buttoned
        low = min(self.parts["vest points"].verts, key=lambda p: (p[1], -p[0]))
        self.assertAlmostEqual(low[1], cut["vestPoint"])
        self.assertAlmostEqual(abs(low[0]), cut["vestPoints"], delta=0.0001)

    def test_his_cravat_has_a_knot_at_his_throat(self):
        rows = self.g["cravat"]["rows"]
        knot, fall = ([self.him.verts[v][1] for f, t in zip(self.him.faces, self.him.tags) if t == tag for v in f]
                      for tag in ("knot", "cravat"))
        self.assertAlmostEqual(min(knot), max(fall))
        self.assertAlmostEqual(min(knot), rows[self.g["cravat"]["knot"]][0], delta=0.003)
        self.assertGreater(max(knot), rows[1][0])

    def test_each_of_his_garments_has_a_colour(self):
        self.assertEqual(set(self.him.tags), set(rig.load("palette.json")["swatches"]))

    def test_he_is_built_from_his_design(self):
        """Change a garment or the table and he changes: the script holds no
        size of its own."""
        t, g = copy.deepcopy(self.t), copy.deepcopy(self.g)
        t["garment"]["tailsHem"] += 0.1
        t["joints"]["chest"][3] = 0.17
        g["hand"]["fingers"][2]["length"] += 0.03
        m, sizes = body.figure(t, g)
        self.assertAlmostEqual(min(v[1] for f, tag in zip(m.faces, m.tags) if tag == "coat"
                                   for v in (m.verts[n] for n in f)), self.t["garment"]["tailsHem"] + 0.1, delta=0.002)
        self.assertEqual(sizes["chest"][0], 0.17)
        self.assertAlmostEqual(body.ring_size([m.verts[v] for v in m.marks["chest"]], "chest")[0], 0.17, delta=0.0005)
        longest = max(v[0] for v in self.him.verts)
        self.assertAlmostEqual(max(v[0] for v in m.verts) - longest, 0.03, delta=0.002)

    def test_every_number_of_his_garments_is_read(self):
        """The scripts are GPL and his design isn't, so his shapes live in
        design/; a number nothing reads would mean one has slipped back."""
        seen = set()

        class Read(Mapping):
            def __init__(self, data, path=()):
                self.data, self.path = data, path

            def __getitem__(self, key):
                value, path = self.data[key], (*self.path, key)
                if isinstance(value, dict):
                    return Read(value, path)
                if isinstance(value, list) and isinstance(value[0], dict):
                    return [Read(v, path) for v in value]
                seen.add(path)
                return value

            def __iter__(self):
                return iter(self.data)

            def __len__(self):
                return len(self.data)

        def entries(node, path=()):
            for key, value in node.items():
                for v in value if isinstance(value, list) and isinstance(value[0], dict) else [value]:
                    if isinstance(v, dict):
                        yield from entries(v, (*path, key))
                    else:
                        yield (*path, key)

        with mock.patch.object(body, "PASSES", 0):
            body.figure(self.t, Read(self.g))
            body.bones(self.t, Read(self.g))
        self.assertEqual(seen, set(entries(self.g)) - {("about",)})
        self.assertGreater(len(seen), 60)

    def test_rows_join_straight_and_hold_past_their_ends(self):
        rows = [[2.0, 10.0, 1.0], [1.0, 20.0, 3.0], [0.0, 0.0, 3.0]]
        self.assertEqual(body.rows_at(rows, 3.0), [10.0, 1.0])
        self.assertEqual(body.rows_at(rows, 1.5), [15.0, 2.0])
        self.assertEqual(body.rows_at(rows, 0.25), [5.0, 3.0])
        self.assertEqual(body.rows_at(rows, -1.0), [0.0, 3.0])
        self.assertEqual(body.spaced([1.0, 0.7, 0.65], 0.1)[-1], 0.65)
        gaps = [a - b for a, b in zip(body.spaced([1.0, 0.7, 0.65], 0.1), body.spaced([1.0, 0.7, 0.65], 0.1)[1:])]
        self.assertEqual([round(x, 6) for x in gaps], [0.1, 0.1, 0.1, 0.05])

    def test_two_builds_are_the_same_whatever_the_hash_seed(self):
        """Nothing may take its order from a set: Blender's Python ignores
        PYTHONHASHSEED, so a set's order could differ from build to build."""
        code = textwrap.dedent("""
            import hashlib, sys
            sys.dont_write_bytecode = True
            sys.path.insert(0, sys.argv[1])
            import fritz_body, fritz_glyphs
            rig = fritz_body.rig
            t, g, f = (rig.load(n + ".json") for n in ("proportions", "garments", "face"))
            m, sizes = fritz_body.figure(t, g)
            out = repr((fritz_body.bones(t, g), rig.helpers(), m.verts, m.weights, m.faces, m.tags, list(m.sharp), m.marks,
                        sizes, [(rig.disc(t, f, one), fritz_glyphs.texture(dict(f, texture=128), one)) for one in f["layers"]]))
            print(hashlib.sha256(out.encode()).hexdigest())""")
        seen = set()
        for seed in ("0", "1", "4242"):
            done = subprocess.run([sys.executable, "-c", code, str(MODEL)], capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONHASHSEED=seed), timeout=120, check=True)
            seen.add(done.stdout.strip())
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen.pop()), 64)


def sheet_reach(joint):
    """How far the model sheet rounds a joint off past its centre."""
    return min(joint[3], joint[4])


def fr_parts(faces):
    """How many loose parts these faces make."""
    parts = []
    for f in faces:
        touching = [p for p in parts if p & set(f)]
        parts = [p for p in parts if not p & set(f)] + [set(f).union(*touching)]
    return parts


class Exported:
    """One mesh of a .vrm: its vertices, each with its weights by bone name,
    and its triangles, each with its material's name and the two colours it
    shows, lit and in shade."""

    def __init__(self, path, mesh):
        data = path.read_bytes()
        n = struct.unpack_from("<I", data, 12)[0]
        self.doc, self.bin = json.loads(data[20:20 + n]), data[28 + n:]
        node = next(x for x in self.doc["nodes"] if x.get("mesh") is not None and x["name"] == mesh)
        skin = self.doc["skins"][node["skin"]]
        bones = [self.doc["nodes"][j]["name"] for j in skin["joints"]]
        # A bone's head is where its inverse bind matrix (by columns) takes to 0.
        self.binds = dict(zip(bones, self.read(skin["inverseBindMatrices"])))
        self.heads = {bone: tuple(-sum(m[4 * k + r] * m[12 + r] for r in range(3)) for k in range(3))
                      for bone, m in self.binds.items()}
        self.verts, self.weights, self.triangles, self.normals = [], [], [], {}
        for part in self.doc["meshes"][node["mesh"]]["primitives"]:
            at, material = part["attributes"], self.doc["materials"][part["material"]]
            self.verts += self.read(at["POSITION"])
            self.normals[material["name"]] = list(zip(self.read(at["POSITION"]), self.read(at["NORMAL"])))
            self.weights += [{bones[j]: w for j, w in zip(js, ws) if w} for js, ws in
                             zip(self.read(at["JOINTS_0"]), self.read(at["WEIGHTS_0"]))]
            if "baseColorTexture" not in material["pbrMetallicRoughness"]:
                continue        # his second hands', which are one colour
            lit = self.picture(material["pbrMetallicRoughness"]["baseColorTexture"])
            dark = self.picture(material["extensions"]["VRMC_materials_mtoon"]["shadeMultiplyTexture"])
            uvs = self.read(at["TEXCOORD_0"])
            corners = [uvs[i] for i, in self.read(part["indices"])]
            for three in zip(corners[::3], corners[1::3], corners[2::3]):
                shown = {tuple(p.getpixel((int(u * p.width), int(v * p.height))) for p in (lit, dark)) for u, v in three}
                self.triangles.append((material["name"], *sorted(shown)))

    def picture(self, texture):
        """An embedded picture: as glTF's v runs, its rows go down."""
        image = self.doc["images"][self.doc["textures"][texture["index"]]["source"]]
        view = self.doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        return Image.open(io.BytesIO(self.bin[start:start + view["byteLength"]])).convert("RGB")

    def read(self, accessor):
        a = self.doc["accessors"][accessor]
        view = self.doc["bufferViews"][a["bufferView"]]
        each = struct.Struct("<" + {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
                             * {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[a["componentType"]])
        start, stride = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride", each.size)
        return [each.unpack_from(self.bin, start + i * stride) for i in range(a["count"])]


class TestTheCommittedModel(unittest.TestCase):
    """desktop/public/fritz.vrm is what the app wears, and CI can't rebuild
    it. This is what it can do: catch a change to his shape, his weights or
    his colours that was committed without building him again. (run.py
    --check compares everything, in Blender.)"""

    WHY = "build him again: python desktop/model/run.py --out desktop/public/fritz.vrm"

    @classmethod
    def setUpClass(cls):
        cls.him, _ = body.figure(rig.load("proportions.json"), rig.load("garments.json"))
        cls.file = Exported(ROOT / "desktop" / "public" / "fritz.vrm", "Body")

    def test_his_bones_are_where_the_scripts_put_them(self):
        bones = body.bones(rig.load("proportions.json"), rig.load("garments.json"))
        nodes = self.file.doc["nodes"]
        parents = {nodes[c]["name"]: n["name"] for n in nodes for c in n.get("children", ())}
        human = {name: nodes[b["node"]]["name"] for name, b in self.file.doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items()}
        self.assertEqual(human, {b["name"]: b["name"] for b in bones if b["humanoid"]})
        for b in bones:
            with self.subTest(bone=b["name"]):
                self.assertLess(math.dist(self.file.heads[b["name"]], b["head"]), 0.00001, self.WHY)
                self.assertEqual(parents.get(b["name"]), b["parent"])

    def test_his_tails_have_the_springs_his_design_says(self):
        table, design = rig.load("proportions.json"), rig.load("springs.json")
        said, nodes = self.file.doc["extensions"]["VRMC_springBone"], self.file.doc["nodes"]
        name = lambda n: nodes[n]["name"]                       # noqa: E731

        def near(got, want, places=5):
            self.assertEqual(len(got), len(want))
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=places, msg=self.WHY)

        capsules = springs.colliders(table, design)
        for got, want in zip(said["colliders"], capsules, strict=True):
            self.assertEqual(name(got["node"]), want["bone"], self.WHY)
            shape, m = got["shape"]["capsule"], self.file.binds[want["bone"]]
            for end, point in (("offset", want["from"]), ("tail", want["to"])):     # in its bone's own space
                near(shape[end], [sum(m[4 * k + r] * point[k] for k in range(3)) + m[12 + r] for r in range(3)])
            near([shape["radius"]], [want["radius"]])
        self.assertEqual([g["name"] for g in said["colliderGroups"]], list(design["colliders"]))
        for group in said["colliderGroups"]:
            self.assertEqual(group["colliders"], [n for n, c in enumerate(capsules) if c["group"] == group["name"]])
        for got, want in zip(said["springs"], springs.chains(design), strict=True):
            self.assertEqual((got["name"], [name(j["node"]) for j in got["joints"]]),
                             (want["name"], [*(j["bone"] for j in want["joints"]), want["end"]]), self.WHY)
            self.assertEqual([said["colliderGroups"][g]["name"] for g in got["colliderGroups"]], want["against"])
            for a, b in zip(got["joints"], want["joints"]):
                near([a["hitRadius"], a["stiffness"], a["gravityPower"], a["dragForce"]],
                     [b["radius"], b["stiffness"], b["gravity"], b["drag"]])
                near(a["gravityDir"], (0.0, -1.0, 0.0))
                limit = a["extensions"]["VRMC_springBone_limit"]["limit"]["spherical"]
                w, *xyz = b["limit"]["rotation"]
                near([limit["pitch"], limit["yaw"], *limit["rotation"]], [b["limit"]["pitch"], b["limit"]["yaw"], *xyz, w])

    def test_it_is_the_body_these_scripts_build(self):
        him, file = self.him, self.file
        self.assertEqual(len(file.triangles), sum(len(f) - 2 for f in him.faces))

        def same(a, b):
            return math.dist(a[0], b[0]) < 1e-5 and \
                all(abs(a[1].get(k, 0) - b[1].get(k, 0)) < 1e-3 for k in a[1].keys() | b[1].keys())

        def unmatched(these, those):
            """How many of these have no vertex among those in the same place with the same weights."""
            cells = {}
            for v in those:
                cells.setdefault(tuple(math.floor(c * 1000) for c in v[0]), []).append(v)
            return sum(not any(same(v, w) for near in itertools.product(*(
                           {math.floor((c - 1e-5) * 1000), math.floor((c + 1e-5) * 1000)} for c in v[0]))
                       for w in cells.get(near, ())) for v in these)

        built, shipped = list(zip(him.verts, him.weights)), list(zip(file.verts, file.weights))
        self.assertEqual(unmatched(built, shipped), 0, self.WHY)
        self.assertEqual(unmatched(shipped, built), 0, self.WHY)

    def test_each_garment_shows_its_own_colours(self):
        design, want = rig.load("palette.json"), collections.Counter()
        for face, tag in zip(self.him.faces, self.him.tags):
            material = (palette.OUTLINED, palette.PLAIN)[palette.material(design, tag)]
            want[material, tuple(palette.rgb(c) for c in design["swatches"][tag])] += len(face) - 2
        self.assertEqual(collections.Counter(self.file.triangles), want, self.WHY)
        self.assertGreater(len(want), 10)

    def test_his_face_is_the_one_his_design_draws(self):
        table, design, file = rig.load("proportions.json"), rig.load("face.json"), self.file
        for layer in design["layers"]:
            with self.subTest(layer=layer["name"]):
                mesh = next(m for m in file.doc["meshes"] if m["name"] == layer["name"])
                part, = mesh["primitives"]
                verts, faces, uvs = rig.disc(table, design, layer)
                anew = {name: changes[layer["name"]] for name, changes in {**design["expressions"], **design["flares"]}.items()
                        if rig.lays_out(changes.get(layer["name"], {}))}
                self.assertEqual(mesh.get("extras", {}).get("targetNames", []), list(anew), self.WHY)
                laid = [rig.disc(table, design, layer, change)[0] for change in anew.values()]
                # glTF's v runs down, and its morphs are how far each vertex goes.
                want = [(*p, u, 1 - v, *(a - b for q in goes for a, b in zip(q, p))) for p, (u, v), *goes in zip(verts, uvs, *laid)]
                at = [file.read(a) for a in (part["attributes"]["POSITION"], part["attributes"]["TEXCOORD_0"],
                                             *(target["POSITION"] for target in part.get("targets", [])))]
                got = [tuple(itertools.chain(*vertex)) for vertex in zip(*at, strict=True)]
                self.assertEqual(len(got), len(want), self.WHY)
                for w in want:
                    self.assertLess(min(math.dist(w, g) for g in got), 1e-5, self.WHY)
                self.assertEqual(file.doc["accessors"][part["indices"]]["count"], 3 * sum(len(f) - 2 for f in faces), self.WHY)
                picture = file.picture(file.doc["materials"][part["material"]]["emissiveTexture"])
                n = design["texture"]
                self.assertEqual(picture.size, (n, n), self.WHY)
                # Its rows go down, and the texture's up.
                shown = picture.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
                want = glyphs.texture(design, layer)
                self.assertEqual(len(shown), 3 * len(want))
                off = max(abs(shown[3 * i + c] - 255 * grey) for i, grey in enumerate(want) for c in range(3))
                self.assertLess(off, 1, self.WHY)

    def test_his_outline_never_tears(self):
        """It is his clothes again, pushed out along their normals: where a
        corner had two, it would come apart."""
        at = {}
        for p, n in self.file.normals[palette.OUTLINED]:
            at.setdefault(tuple(round(c, 5) for c in p), []).append(n)
        self.assertGreater(len(at), 5000)
        self.assertEqual([p for p, ns in at.items() if any(math.dist(ns[0], n) > 0.01 for n in ns)], [], self.WHY)

    def test_his_soft_corners_keep_his_cloth_flat(self):
        crisp, at = palette.crisp(rig.load("palette.json"), self.him), {}
        for p, n in self.file.normals[palette.OUTLINED]:
            at.setdefault(tuple(round(c, 4) for c in p), []).append(n)
        want = kit.leaning(self.him, [e for e in self.him.sharp if e not in crisp])
        found = {v: at.get(tuple(round(c, 4) for c in self.him.verts[v]), []) for v in want}
        self.assertGreater(sum(map(bool, found.values())), 0.9 * len(want))     # the rest fell across a rounding
        self.assertEqual([v for v, ns in found.items() if ns and min(math.dist(n, want[v]) for n in ns) > 0.02], [], self.WHY)
        # What has no outline keeps its crisp edges: two normals along each.
        split = {}
        for p, n in self.file.normals[palette.PLAIN]:
            split.setdefault(tuple(round(c, 5) for c in p), []).append(n)
        self.assertGreater(len(crisp), 20)
        self.assertEqual(sum(any(math.dist(ns[0], n) > 0.1 for n in ns) for ns in split.values()),
                         len({v for e in crisp for v in e}), self.WHY)

    def test_he_is_outlined_and_shaded_as_his_design_says(self):
        design, doc = rig.load("palette.json"), self.file.doc
        line, shading = design["outline"], design["shading"]
        for name in (palette.OUTLINED, palette.PLAIN):
            (material,) = [m for m in doc["materials"] if m["name"] == name]
            toon = material["extensions"]["VRMC_materials_mtoon"]
            self.assertFalse(material.get("doubleSided", False))        # every part of him is closed
            self.assertAlmostEqual(toon["shadingToonyFactor"], shading["toony"], places=5)
            self.assertAlmostEqual(toon["shadingShiftFactor"], shading["shift"], places=5)
            for share in (*material["pbrMetallicRoughness"]["baseColorFactor"][:3], *toon["shadeColorFactor"]):
                self.assertAlmostEqual(share, design["lit"], places=5)
            if name == palette.PLAIN:
                self.assertEqual(toon.get("outlineWidthMode", "none"), "none")
                continue
            self.assertEqual(toon["outlineWidthMode"], "worldCoordinates")
            self.assertAlmostEqual(toon["outlineWidthFactor"], line["width"], places=6)
            widths = self.file.picture(toon["outlineWidthMultiplyTexture"])
            for tag in design["swatches"]:
                u, v = palette.middle(design, tag)
                self.assertEqual(widths.getpixel((int(u * widths.width), int((1 - v) * widths.height))),
                                 (round(255 * line["share"].get(tag, 1.0)),) * 3, tag)
            self.assertLess(line["share"]["glove"], 1.0)                # or his fingers run together
            for c, want in zip(toon["outlineColorFactor"], palette.rgb(line["colour"])):
                self.assertAlmostEqual(c, want / 255 / 12.92, places=5)      # dark enough to be on sRGB's straight part


if __name__ == "__main__":
    unittest.main()
