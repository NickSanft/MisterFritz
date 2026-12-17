"""Plan 18, M5: what he works with (desktop/model/fritz_props.py).

Its shapes, before Blender sees them, and that the committed model has them
as the design says. How they sit in his hands is the desk's to check, on
his own body at work (desktop/src/avatar/acts.test.ts).
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

from test_model_body import Exported, _module, body, closed, kit, palette, rig

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "model"
with mock.patch.object(sys, "path", [str(MODEL), *sys.path]):
    props = _module("fritz_props")


def design():
    return rig.load("props.json"), rig.load("face.json")


def everything(data, face):
    return props.props(data, face, rig.load("proportions.json"), rig.load("garments.json"))


def normal(verts, face):
    """A face's, as long as twice its area (Newell's)."""
    at = [verts[n] for n in face]
    return [sum(a[j] * b[k] - a[k] * b[j] for a, b in zip(at, at[1:] + at[:1])) for j, k in ((1, 2), (2, 0), (0, 1))]


def volume(verts, faces):
    """What closed faces hold, less than nothing if they face inward."""
    return sum(sum(a * b for a, b in zip(verts[f[0]], normal(verts, f))) for f in faces) / 6


def parts(mesh):
    """Its faces by the loose part each is in, as fritz_props made them."""
    out, n = [], 0
    for face, tag in zip(mesh.faces, mesh.tags):
        if out and min(face) < n:
            out[-1][1].append(face)
        else:
            out.append((tag, [face]))
        n = max(n, max(face) + 1)
    return out


def shows_through(points, triangles, step=0.003, apart=0.003):
    """Seen from the front, as they are drawn one after another, each hiding
    what is behind it from then on: how much of what they cover has two of
    them blended, one at least so far behind the other."""
    layers = {}
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in ([points[n] for n in t] for t in triangles):
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if area <= 1e-12:
            continue        # its back
        for i in range(math.ceil(min(ax, bx, cx) / step), math.floor(max(ax, bx, cx) / step) + 1):
            for j in range(math.ceil(min(ay, by, cy) / step), math.floor(max(ay, by, cy) / step) + 1):
                x, y = i * step, j * step
                v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area
                w = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area
                if min(v, w, 1 - v - w) < 0:
                    continue
                z = az + v * (bz - az) + w * (cz - az)
                drawn = layers.setdefault((i, j), [])
                if not drawn or z > drawn[-1]:
                    drawn.append(z)
    return sum(max(zs) - min(zs) > apart for zs in layers.values()) / len(layers)


class TestHisTome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.face = design()
        cls.t = cls.d["tome"]
        cls.shut, cls.open = props.tome(cls.t, cls.face), props.tome(cls.t, cls.face, 1)

    def test_its_covers_pages_and_spine_are_solid_shut_or_open(self):
        """Closed and facing out, so no side of it is ever missing: nothing
        of him is drawn from behind."""
        cover, pages = self.t["cover"], self.t["pages"]
        want = {"tome": cover["wide"] * cover["tall"] * cover["thick"], "page": pages["wide"] * pages["tall"] * pages["thick"],
                "spine": 2 * pages["thick"] * cover["tall"] * cover["thick"]}
        for mesh, opened in ((self.shut, False), (self.open, True)):
            solids = [(tag, faces) for tag, faces in parts(mesh) if len(faces) > 2]
            self.assertEqual([tag for tag, _ in solids], ["tome", "page", "tome", "page", "spine"])
            for tag, faces in solids:
                self.assertTrue(closed(faces), (tag, opened))
                # Open, its pages reach over the spine to meet.
                self.assertAlmostEqual(volume(mesh.verts, faces) / want[tag], 1, delta=0.15 if tag == "page" and opened else 1e-9)

    def test_shut_its_covers_stand_and_its_pages_lie_between(self):
        cover, thick = self.t["cover"], self.t["pages"]["thick"]
        for x, y, z in self.shut.verts:
            self.assertLessEqual(abs(x), thick + cover["thick"] + props.PROUD + 1e-9)
            self.assertLessEqual(abs(y), cover["tall"] / 2 + 1e-9)
            self.assertTrue(-cover["thick"] - props.PROUD - 1e-9 <= z <= cover["wide"] + 1e-9)
        page = [self.shut.verts[n] for f, tag in zip(self.shut.faces, self.shut.tags) if tag == "page" for n in f]
        self.assertLessEqual(max(abs(x) for x, _, _ in page), thick + 1e-9)

    def test_open_it_lies_to_either_side_so_many_degrees_up(self):
        cover = [self.open.verts[n] for f, tag in zip(self.open.faces, self.open.tags) if tag == "tome" for n in f]
        for side in (1, -1):
            x, _, z = max((v for v in cover if v[0] * side > 0), key=lambda v: v[2])
            self.assertAlmostEqual(math.degrees(math.atan2(z, abs(x) - self.t["pages"]["thick"])), self.t["lean"], delta=0.01)

    def test_its_loose_page_goes_over_from_right_to_left(self):
        """It lies on the pages, never in them, shut or open, at either end;
        standing, it is as wide as it was; and it is seen from both sides."""
        pages = self.t["pages"]
        fold = pages["thick"] * self.t["fold"]
        at = {}
        for name, state in (("right", (1,)), ("up", (1, 1)), ("left", (1, 0, 1))):
            mesh = props.tome(self.t, self.face, *state)
            self.assertEqual((mesh.faces, mesh.tags), (self.shut.faces, self.shut.tags), "the same mesh, moved")
            (one, two) = [f for f, tag in zip(mesh.faces, mesh.tags) if tag == "page"][-2:]
            corners = [mesh.verts[n] for n in one]
            self.assertEqual([mesh.verts[n] for n in two], corners[::-1])
            edge = {(round(x, 9), round(z, 9)) for x, _, z in corners} - {(0, round(fold, 9))}
            ((x, z),) = edge
            self.assertAlmostEqual(max(y for _, y, _ in corners), pages["tall"] / 2)
            at[name] = (x, z)
        self.assertEqual(at["left"], (-at["right"][0], at["right"][1]))
        self.assertEqual(at["up"][0], at["right"][0])
        self.assertAlmostEqual(at["up"][1] - fold, math.hypot(at["right"][0], at["right"][1] - fold), places=6)
        # Just over the pages under it, at its edge and at the fold.
        up = math.radians(self.t["lean"])
        x, z = at["right"]
        over = z * math.cos(up) - (x - pages["thick"]) * math.sin(up) - pages["thick"]
        self.assertTrue(0 < over < 2 * props.PROUD, over)
        # Half of each at once is half the way over: upright.
        half = [(a + b + c + d) / 2 for a, b, c, d in zip(at["right"], at["up"], at["left"], at["right"])]
        self.assertAlmostEqual(half[0] - at["right"][0], 0, places=6)

    def test_its_silver_lies_on_the_outside_of_its_covers(self):
        """Its corners, its sigil and the bands round its spine, all facing
        away from its pages; its sigil on the front cover alone."""
        up = math.radians(self.t["lean"])
        fronts = 0
        for tag, faces in parts(self.open):
            if tag != "silver":
                continue
            (face,) = faces
            at = [self.open.verts[n] for n in face]
            x, _, z = (c / len(at) for c in map(sum, zip(*at)))
            facing = normal(self.open.verts, face)
            size = math.hypot(*facing)
            if abs(x) < self.t["pages"]["thick"]:
                want = (0, 0, -1)
            else:
                side = math.copysign(1, x)
                want = (side * math.sin(up), 0, -math.cos(up))
                out = (abs(x) - self.t["pages"]["thick"]) * math.sin(up) - z * math.cos(up)
                self.assertAlmostEqual(out, self.t["cover"]["thick"] + props.PROUD, places=6)
                fronts += side < 0
            self.assertLess(math.dist([c / size for c in facing], want), 1e-6, at)
        self.assertGreater(fronts, 4, "its two corners, and its sigil")


class TestHisQuill(unittest.TestCase):
    def test_its_point_is_where_he_writes_and_its_feather_is_up(self):
        q = design()[0]["quill"]
        mesh = props.quill(q)
        self.assertLess(min(math.hypot(*v) for v in mesh.verts), 0.001)
        self.assertGreaterEqual(min(y for _, y, _ in mesh.verts), 0)
        self.assertAlmostEqual(max(y for _, y, _ in mesh.verts), q["vane"][-1][0])
        for tag, faces in parts(mesh):
            if tag == "feather":
                continue
            self.assertTrue(closed(faces), tag)
            self.assertGreater(volume(mesh.verts, faces), 0, tag)

    def test_its_feather_is_seen_from_both_sides(self):
        mesh = props.quill(design()[0]["quill"])
        facing = [normal(mesh.verts, f)[2] for f, tag in zip(mesh.faces, mesh.tags) if tag == "feather"]
        self.assertEqual((sum(z > 0 for z in facing), sum(z < 0 for z in facing)), (len(facing) // 2,) * 2)


class TestWhatHeWrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.face = design()
        cls.w = cls.d["line"]
        cls.mesh = props.written(cls.w, cls.face)

    def test_each_mark_is_one_of_his_where_the_design_puts_it(self):
        self.assertEqual(list(self.mesh.marks), [f"line_{n + 1}" for n in range(len(self.w["marks"]))])
        self.assertEqual(sorted(n for its in self.mesh.marks.values() for n in its), list(range(len(self.mesh.verts))))
        reach = (self.w["size"] + self.w["size"] * self.w["stroke"] / self.face["cell"]) / 2 * math.sqrt(2)
        for (mark, at), its in zip(self.w["marks"], self.mesh.marks.values()):
            self.assertIn(mark, self.face["marks"])
            points = [self.mesh.verts[n] for n in its]
            self.assertTrue(all(z == at[2] for _, _, z in points), mark)
            self.assertLess(max(math.dist(p, at) for p in points), reach, mark)
            self.assertGreater(max(y for _, y, _ in points) - min(y for _, y, _ in points), 0.4 * self.w["size"], mark)

    def test_it_is_for_whoever_faces_him_to_read(self):
        """He writes from his left to theirs: as they see it, each mark the
        right way round and after the one before it."""
        across = [at[0] for _, at in self.w["marks"]]
        self.assertEqual(across, sorted(across, reverse=True), "outward from him, toward his right")
        unit = self.w["size"] / self.face["cell"]
        for (mark, at), its in zip(self.w["marks"], self.mesh.marks.values()):
            lines = [props.fritz_glyphs.points(line) for line in self.face["marks"][mark]]
            for x, y in (p for line in lines for p in line):
                want = (at[0] + (x - self.face["cell"] / 2) * unit, at[1] + (y - self.face["cell"] / 2) * unit, at[2])
                self.assertLess(min(math.dist(want, self.mesh.verts[n]) for n in its), self.w["stroke"] * unit, (mark, x, y))

    def test_it_is_seen_from_both_sides(self):
        facing = [normal(self.mesh.verts, f)[2] for f in self.mesh.faces]
        self.assertEqual(sum(z > 0 for z in facing), sum(z < 0 for z in facing))
        self.assertTrue(all(facing))

    def test_a_fainter_line_is_in_the_fainter_ink(self):
        face = {"cell": 10, "marks": {"two": [{"alpha": 1, "points": [[2, 2], [8, 2]]}, {"alpha": 0.4, "points": [[2, 8], [8, 8]]}]}}
        with mock.patch.object(props.fritz_glyphs, "points", lambda line: line["points"]):
            mesh = props.written({**self.w, "marks": [["two", [0, 0, 0]]]}, face)
        self.assertEqual(mesh.tags, ["ink", "ink", "faint", "faint"])
        for f, tag in zip(mesh.faces, mesh.tags):
            self.assertEqual(all(mesh.verts[n][1] < 0 for n in f), tag == "ink")

    def test_a_filled_mark_is_filled_and_a_dot_is_round(self):
        square = [(2, 2), (8, 2), (8, 8), (2, 8), (2, 2)]
        for way in (1, -1):
            lines = [{"alpha": 1, "fill": True, "points": square[::way]}, {"alpha": 1, "points": [(5, 5), (5, 5)]}]
            m = kit.Mesh()
            with mock.patch.object(props.fritz_glyphs, "points", lambda line: line["points"]):
                props.drawn(m, {"cell": 10, "marks": {"it": lines}}, "it", 0.5, lambda u, v: (u, v, 0), ("ink", "faint"))
            areas = [normal(m.verts, f)[2] / 2 for f in m.faces]
            self.assertTrue(all(a > 0 for a in areas), "each faces whoever reads it")
            self.assertEqual([round(a, 6) for a in areas[:5]], [3.25, 3.25, 3.25, 3.25, 36], way)
            self.assertEqual([len(f) for f in m.faces], [4, 4, 4, 4, 4, 8])


class TestHisWatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.face = design()
        cls.w = cls.d["watch"]
        cls.shut, cls.open = props.watch(cls.w, cls.face), props.watch(cls.w, cls.face, cls.w["lid"]["opens"])

    def test_its_case_lid_and_crown_are_solid_shut_or_open(self):
        for mesh in (self.shut, self.open):
            solids = [(tag, faces) for tag, faces in parts(mesh) if len(faces) > 2]
            self.assertEqual([tag for tag, _ in solids], ["silver"] * 3)
            for _, faces in solids:
                self.assertTrue(closed(faces))
                self.assertGreater(volume(mesh.verts, faces), 0)
            self.assertEqual((mesh.faces, mesh.tags), (self.shut.faces, self.shut.tags), "the same mesh, moved")

    def test_its_back_and_its_lid_are_inlaid_each_on_its_outside(self):
        inlays = [(normal(self.shut.verts, f)[2], self.shut.verts[f[0]][2])
                  for tag, faces in parts(self.shut) if tag == "steel" for f in faces]
        (back, under), (front, over) = sorted(inlays)
        self.assertTrue(back < 0 < front)
        self.assertAlmostEqual(under, -self.w["thick"] - props.PROUD)
        self.assertAlmostEqual(over, self.w["lid"]["gap"] + self.w["lid"]["thick"] + props.PROUD)

    def test_its_dial_reads_the_right_way_round(self):
        """Its twelve up and its three to the right, for who reads it; each
        numeral upright, where its hour is, and inside its rim."""
        r, cell = self.w["radius"], self.face["cell"]
        ink = [faces for tag, faces in parts(self.shut) if tag == "spine"]
        self.assertEqual(len(self.w["numerals"]), 12)
        unit, hours = r * self.w["numeral"] / cell, []
        for hour, mark in enumerate(self.w["numerals"], 1):
            x, y = (0.64 * r * f(hour * math.pi / 6) for f in (math.sin, math.cos))
            hours.append((x, y))
            for line in self.face["marks"][mark]:
                for u, v in props.fritz_glyphs.points(line):
                    want = (x + (u - cell / 2) * unit, y + (v - cell / 2) * unit)
                    gap = min(math.dist(want, self.shut.verts[i][:2]) for (f,) in ink for i in f)
                    self.assertLess(gap, self.w["stroke"] * unit, (hour, mark))
        for (f,) in ink:
            for n in f:
                self.assertLess(min(math.dist(self.shut.verts[n][:2], at) for at in hours), 0.71 * r * self.w["numeral"], "and nothing else")
        for tag, faces in parts(self.shut):
            if tag in ("spine", "tome", "page"):
                (face,) = faces
                at = [self.shut.verts[n] for n in face]
                self.assertGreater(normal(self.shut.verts, face)[2], 0, "seen from over it")
                self.assertLess(max(math.hypot(x, y) for x, y, _ in at), 0.9 * r)
                self.assertTrue(all(0 < z < self.w["lid"]["gap"] for _, _, z in at), "under its lid")

    def test_its_hands_point_to_their_hours_one_over_the_other(self):
        hands = [[self.shut.verts[n] for n in faces[0]] for tag, faces in parts(self.shut) if tag == "tome"]
        self.assertEqual(len(hands), 2)
        for (hour, long, _), at in zip(self.w["hands"], hands):
            x, y, _ = max(at, key=lambda p: math.hypot(*p[:2]))
            self.assertAlmostEqual(math.hypot(x, y), long * self.w["radius"])
            self.assertAlmostEqual(math.degrees(math.atan2(x, y)) % 360, hour * 30)
        self.assertNotEqual(hands[0][0][2], hands[1][0][2])

    def test_its_lid_lies_over_its_dial_and_swings_up_from_its_twelve(self):
        lid = self.w["lid"]
        r, top = self.w["radius"], lid["gap"] + lid["thick"] + 2 * props.PROUD
        moved = [n for n, (a, b) in enumerate(zip(self.shut.verts, self.open.verts)) if math.dist(a, b) > 1e-9]
        self.assertTrue(all(lid["gap"] - 1e-9 <= self.shut.verts[n][2] <= top + 1e-9 for n in moved))
        for n in moved:
            (x, y, z), (x1, y1, z1) = self.shut.verts[n], self.open.verts[n]
            self.assertAlmostEqual(x, x1)
            self.assertAlmostEqual(math.hypot(y - r, z), math.hypot(y1 - r, z1), msg="round its hinge")
        far = min(moved, key=lambda n: self.shut.verts[n][1])
        _, y, z = self.open.verts[far]
        self.assertGreater(y, r, "over the dial, not across it")
        self.assertGreater(z, 0, "on the side of who reads it")
        # Its sigil is on its outside, shut or open.
        a = math.radians(lid["opens"])
        out = (0, math.sin(a), math.cos(a))
        marks = [f for tag, faces in parts(self.open) if len(faces) == 1 and set(faces[0]) <= set(moved) for f in faces]
        self.assertGreater(len(marks), 10)
        for f in marks:
            facing = normal(self.open.verts, f)
            self.assertLess(math.dist([c / math.hypot(*facing) for c in facing], out), 1e-6)

    def test_its_chain_hangs_from_his_pocket_to_its_ring(self):
        c = self.d["chain"]
        for to in c["ring"]:
            mesh = props.chain(c, to)
            self.assertEqual(len(mesh.faces), 2 * c["links"])
            self.assertEqual(mesh.tags[:4], ["silver", "silver", "steel", "steel"])
            middles = [[sum(mesh.verts[n][k] for n in f) / len(f) for k in range(3)] for f in mesh.faces[::2]]
            span = math.dist(c["inside"], to)
            for end, at in ((middles[0], c["inside"]), (middles[-1], to)):
                self.assertLess(math.dist(end, at), span / c["links"])
            # Lowest, of the straight line, at its middle, by its sag.
            under = [(a + (b - a) * (k + 0.5) / c["links"]) - m[1]
                     for k, m in enumerate(middles) for a, b in [(c["inside"][1], to[1])]]
            self.assertAlmostEqual(max(under), 4 * c["sag"] * span / 4, delta=0.01 * span)
            for f, g in zip(mesh.faces[::2], mesh.faces[1::2]):
                self.assertEqual(sorted(mesh.verts[n] for n in f), sorted(mesh.verts[n] for n in g), "seen from both sides")
            # One leans one way and the next the other, so the light catches them by turns.
            one, two = (normal(mesh.verts, f) for f in mesh.faces[:3:2])
            lean = sum(a * b for a, b in zip(one, two)) / math.hypot(*one) / math.hypot(*two)
            self.assertLess(abs(lean), 0.1)


class TestHisSigil(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.face = design()
        cls.s = cls.d["sigil"]
        cls.m = props.sigil(cls.s, cls.face)
        cls.at = [rig._sub(v, cls.s["at"]) for v in cls.m.verts]

    def step(self, n):
        return [(f, tag) for f, tag in zip(self.m.faces, self.m.tags) if f[0] in set(self.m.marks[f"sigil_{n}"])]

    def test_all_of_it_faces_whoever_faces_him(self):
        for f in self.m.faces:
            x, y, z = normal(self.m.verts, f)
            self.assertTrue(z > 0 and math.hypot(x, y) < 1e-9 * z, f)

    def test_its_ring_is_whole_each_step_of_it_going_on_from_the_last_down_either_side(self):
        r, wide, n = self.s["radius"], self.s["wide"], len(self.s["marks"])
        for k in range(n):
            pieces = [[self.at[i] for i in f] for f, _ in self.step(k + 1) if all(abs(math.hypot(*self.at[i][:2]) - r) < wide for i in f)]
            self.assertEqual(len(pieces), 2 * props.ARC)
            for side in (1, -1):
                its = [math.degrees(math.atan2(side * x, y)) for p in pieces if side * sum(x for x, _, _ in p) > 0 for x, y, _ in p]
                self.assertEqual((round(min(its), 6), round(max(its), 6)), (180 * k / n, 180 * (k + 1) / n))
                self.assertEqual(len({round(a, 6) for a in its}), props.ARC + 1)
            for x, y, _ in (c for p in pieces for c in p):
                self.assertAlmostEqual(abs(math.hypot(x, y) - r), wide / 2)

    def test_its_marks_stand_inside_the_ring_upright_and_one_of_each_to_a_side(self):
        s, n = self.s, len(self.s["marks"])
        for k in range(n):
            its = [self.at[i] for f, _ in self.step(k + 1) for i in f if math.hypot(*self.at[i][:2]) < s["radius"] - s["wide"]]
            for side in (1, -1):
                half = [(x, y) for x, y, _ in its if side * x > 0]
                a = (k + 0.5) * math.pi / n
                x, y = side * s["radius"] * s["in"] * math.sin(a), s["radius"] * s["in"] * math.cos(a)
                for u, v in half:
                    self.assertLess(max(abs(u - x), abs(v - y)), s["size"] / 2 + 0.003, "where it belongs")
                    self.assertGreater(math.hypot(u, v), s["radius"] * s["dim"], "clear of the dim ring")
            left, right = ([(round(x - side * s["radius"] * s["in"] * math.sin(a), 6), round(y, 6)) for x, y, _ in its if side * x > 0] for side in (-1, 1))
            self.assertEqual(sorted(left), sorted(right), "the same way round on either side, not its mirror image")

    def test_his_own_is_its_middle_on_dark_ground(self):
        s = self.s
        out = [math.hypot(*self.at[i][:2]) for f, _ in self.step(len(s["marks"]) + 1) for i in f]
        self.assertLess(max(out), s["radius"] * s["dim"])
        self.assertGreater(max(out), s["middle"]["size"] * 0.3)
        ground = [(tag, {round(math.hypot(*self.at[i][:2]), 6) for i in f}, self.at[f[0]][2])
                  for f, tag in zip(self.m.faces, self.m.tags) if f[0] in set(self.m.marks["sigil_ground"])]
        self.assertEqual([(tag, out) for tag, out, _ in ground], [
            ("void", {round(s["radius"] + s["wide"], 6)}), ("dim", {round(s["radius"] * s["dim"], 6)}),
            ("void", {round(s["radius"] * s["dim"] - s["wide"] / 2, 6)})])
        depths = [z for _, _, z in ground]
        self.assertEqual(sorted(depths), depths)
        self.assertLess(depths[-1], 0, "behind what is drawn on it")

    def test_not_open_its_pieces_are_where_the_hands_begin_them(self):
        shut = props.sigil(self.s, self.face, False)
        self.assertEqual((shut.faces, shut.tags, shut.marks), (self.m.faces, self.m.tags, self.m.marks))
        r, n = self.s["radius"], len(self.s["marks"])
        at = {name: {tuple(round(c, 6) for c in rig._sub(shut.verts[i], self.s["at"])[:2]) for i in its} for name, its in shut.marks.items()}
        self.assertEqual((at["sigil_ground"], at[f"sigil_{n + 1}"]), ({(0, 0)}, {(0, 0)}))
        for k in range(n):
            a, b = k * math.pi / n, (k + 0.5) * math.pi / n
            want = {(round(side * q * math.sin(c), 6) + 0.0, round(q * math.cos(c), 6)) for side in (1, -1) for q, c in ((r, a), (r * self.s["in"], b))}
            self.assertEqual(at[f"sigil_{k + 1}"], want)


class TestHisSecondHands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = design()[0]["hands"]
        cls.table, cls.garments = rig.load("proportions.json"), rig.load("garments.json")
        cls.wrist = {b["name"]: b["head"] for b in body.bones(cls.table, cls.garments)}["leftHand"]

    def gloves(self, how):
        return props.gloves(self.h, how, self.table, self.garments)

    def halves(self, mesh):
        n = len(mesh.verts) // 2
        return [[f for f in mesh.faces if (f[0] < n) == left] for left in (True, False)]

    def test_each_is_closed_and_the_other_its_mirror_image(self):
        for how in ("traces", "goes"):
            mesh = self.gloves(self.h[how])
            for faces in self.halves(mesh):
                self.assertTrue(closed(faces))
                self.assertTrue(8e-5 < volume(mesh.verts, faces) < 5e-4, "facing out, as big as a hand, in cubic metres")
            n = len(mesh.verts) // 2
            self.assertEqual(len(mesh.faces), len(mesh.tags))
            for (x, y, z), to in zip(mesh.verts[:n], mesh.verts[n:], strict=True):
                self.assertLess(math.dist((-x, y, z), to), 1e-12)
            self.assertEqual(set(mesh.tags), {"glove"})

    def test_no_finger_shows_through_another_from_the_front(self):
        for how in ("traces", "goes"):
            mesh = self.gloves(self.h[how])
            threes = [(f[0], b, c) for f in mesh.faces for b, c in zip(f[1:], f[2:])]
            self.assertLess(shows_through(mesh.verts, threes), 0.01, how)
            if how == "traces":     # its curled fingers are in front of its palm
                self.assertGreater(shows_through(mesh.verts, threes[::-1]), 0.05, "the other way round it would")

    def test_they_are_his_own_gloves_with_a_cuff_and_no_arm(self):
        mine = self.gloves({"at": self.wrist, "turn": [0, 0, 0], "fingers": {}})
        him, _ = body.figure(self.table, self.garments)
        left = mine.verts[:len(mine.verts) // 2]
        past = [v for v in left if v[0] > self.wrist[0] + 0.03]
        self.assertGreater(len(past), 200)
        near = [v for v in him.verts if v[0] > self.wrist[0]]
        for v in past:
            self.assertLess(min(math.dist(v, w) for w in near), 1e-6)
        self.assertGreater(min(v[0] for v in left), self.wrist[0] - 0.06, "no further up his arm than a cuff")
        wide = [max(z) - min(z) for z in ([v[2] for v in left if abs(v[0] - self.wrist[0] + back) < 0.005] for back in (0.037, 0))]
        self.assertGreater(wide[0], 1.05 * wide[1], wide)

    def test_its_fingers_bend_as_the_pose_says(self):
        """Each about its own joint, with those past it, and none of the
        others."""
        straight = self.gloves({"at": self.wrist, "turn": [0, 0, 0], "fingers": {}}).verts
        bent = self.gloves({"at": self.wrist, "turn": [0, 0, 0], "fingers": {"leftIndexProximal": [0, 0, -math.pi / 2]}}).verts
        joint = {b["name"]: b["head"] for b in body.finger_bones(self.table, self.garments)}["leftIndexProximal"]
        n = len(straight) // 2
        moved = [(a, b) for a, b in zip(straight[:n], bent[:n]) if math.dist(a, b) > 1e-9]
        self.assertTrue(40 < len(moved) < 200, len(moved))
        tip, to = max(moved, key=lambda pair: pair[0][0])
        x, y, z = rig._sub(tip, joint)
        self.assertLess(math.dist(to, rig._add(joint, (y, -x, z))), 1e-9, "a quarter turn toward his palm")


class TestHowTheyComeOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.face = design()
        cls.all = {p.name: p for p in everything(cls.d, cls.face)}

    def at(self, prop, *names):
        """Its points with these morphs whole."""
        moved = list(prop.verts)
        for name in names:
            moved = [rig._add(a, rig._sub(b, c)) for a, b, c in zip(moved, prop.morphs[name], prop.verts, strict=True)]
        return moved

    def same(self, got, want):
        self.assertLess(max(math.dist(a, b) for a, b in zip(got, want, strict=True)), 1e-9)

    def test_each_is_at_one_point_until_its_morphs_put_it_in_place(self):
        (t, q, w), f = (self.d[k] for k in ("tome", "quill", "line")), self.face
        tome, quill, line = (self.all[n] for n in ("Tome", "Quill", "Writing"))
        for prop, data in ((tome, t), (quill, q), (line, w)):
            self.assertEqual(set(prop.verts), {tuple(data["inside"])})
            self.assertEqual(prop.bone, data["bone"])
        self.same(self.at(tome, "prop_tome"), props.placed(t, props.tome(t, f).verts))
        opened = ("prop_tome", "tome_open")
        self.same(self.at(tome, *opened), props.placed(t, props.tome(t, f, 1).verts))
        self.same(self.at(tome, *opened, "page_lift"), props.placed(t, props.tome(t, f, 1, 1).verts))
        self.same(self.at(tome, *opened, "page_turn"), props.placed(t, props.tome(t, f, 1, 0, 1).verts))
        self.same(self.at(quill, "prop_quill"), props.placed(q, props.quill(q).verts))
        whole = props.written(w, f)
        out = self.at(line, "prop_line")
        for (_, at), its in zip(w["marks"], whole.marks.values()):
            self.same([out[n] for n in its], [at] * len(its))
        self.same(self.at(line, "prop_line", "line_2", "line_3"),
                  [v if n in whole.marks["line_2"] + whole.marks["line_3"] else out[n] for n, v in enumerate(whole.verts)])
        self.same(self.at(line, "prop_line", *whole.marks), whole.verts)

    def test_his_watch_and_its_chain_go_round_and_not_straight_across(self):
        """Half of its way and all of its swing is half way round."""
        d, c, f = self.d["watch"], self.d["chain"], self.face
        clock, links = self.all["Watch"], self.all["Chain"]
        for prop, data in ((clock, d), (links, c)):
            self.assertEqual((set(prop.verts), prop.bone), ({tuple(data["inside"])}, data["bone"]))
        a, half, b = (props.placed(d, props.watch(d, f, d["lid"]["opens"] * k / 2).verts) for k in range(3))
        self.same(self.at(clock, "prop_watch"), a)
        self.same(self.at(clock, "prop_watch", "watch_open"), b)
        first, between, last = (props.chain(c, to).verts for to in c["ring"])
        self.same(self.at(links, "prop_chain"), first)
        self.same(self.at(links, "prop_chain", "chain_drawn"), last)
        for prop, (out, along, swing), (p, q), want in ((clock, ("prop_watch", "watch_open", "watch_swing"), (a, b), half),
                                                        (links, ("prop_chain", "chain_drawn", "chain_swing"), (first, last), between)):
            moved = [rig._add(v, rig._mul(rig._sub(g, prop.inside), 0.5)) for v, g in zip(self.at(prop, out, swing), prop.morphs[along])]
            self.same(moved, want)

    def test_his_sigil_comes_out_a_step_at_a_time(self):
        s, traced = self.d["sigil"], self.all["Sigil"]
        whole, points = props.sigil(s, self.face), props.sigil(s, self.face, False)
        self.assertEqual((set(traced.verts), traced.bone), ({tuple(s["inside"])}, s["bone"]))
        self.assertEqual(list(traced.morphs), ["prop_sigil", "sigil_ground", *(f"sigil_{n + 1}" for n in range(len(s["marks"]) + 1))])
        self.same(self.at(traced, "prop_sigil"), points.verts)
        its = set(whole.marks["sigil_ground"] + whole.marks["sigil_2"])
        self.same(self.at(traced, "prop_sigil", "sigil_ground", "sigil_2"), [whole.verts[n] if n in its else p for n, p in enumerate(points.verts)])
        self.same(self.at(traced, *traced.morphs), whole.verts)

    def test_his_second_hands_come_out_either_way_and_go_apart_down_and_away(self):
        h, pair, sent = self.d["hands"], self.all["Hands"], self.all["HandsSent"]
        trace, go = (props.gloves(h, h[how], rig.load("proportions.json"), rig.load("garments.json")).verts for how in ("traces", "goes"))
        # Small where they hide, not a point: the light round their edges
        # goes by their normals, which a point has none of. So each way they
        # come out is a pair of its own, its normals right for that one.
        for prop, out in ((pair, trace), (sent, go)):
            self.assertEqual(prop.bone, h["bone"])
            for c, inside in zip(zip(*prop.verts), h["inside"]):
                self.assertAlmostEqual((min(c) + max(c)) / 2, inside)
            middle = [(min(c) + max(c)) / 2 for c in zip(*out)]
            for v, p in zip(prop.verts, out, strict=True):
                self.assertLess(math.dist(rig._sub(v, h["inside"]), rig._mul(rig._sub(p, middle), props.SMALL)), 1e-9)
            self.assertLess(max(math.dist(v, h["inside"]) for v in prop.verts), 0.005)
        self.same(self.at(pair, "hands_trace"), trace)
        self.same(self.at(sent, "hands_go"), go)
        r, n, (ax, ay, az) = self.d["sigil"]["radius"], len(trace) // 2, h["away"]
        sides = [1] * n + [-1] * n
        self.same(self.at(pair, "hands_trace", "hands_apart"), [(x + s * r, y, z) for s, (x, y, z) in zip(sides, trace)])
        self.same(self.at(pair, "hands_trace", "hands_down"), [(x, y - 2 * r, z) for x, y, z in trace])
        self.same(self.at(sent, "hands_go", "hands_away"), [(x + s * ax, y + ay, z + az) for s, (x, y, z) in zip(sides, go)])
        # And gone, each is a point, in the middle of where it was.
        gone = self.at(sent, "hands_go", "hands_away", "hands_gone")
        for s, its, was in ((1, gone[:n], go[:n]), (-1, gone[n:], go[n:])):
            x, y, z = ((min(c) + max(c)) / 2 for c in zip(*was))
            self.same(its, [(x + s * ax, y + ay, z + az)] * n)

    def test_only_what_is_seen_through_is_of_another_material(self):
        self.assertEqual({p.name: p.material for p in self.all.values() if p.material != props.NAME}, {"Hands": props.GHOST, "HandsSent": props.GHOST})
        self.assertTrue(props.GHOST.startswith("Glyph"), "or the desk wouldn't light it in the accent")

    def test_a_pose_turns_it_as_a_clips_does(self):
        """About z first, then y, then x, as three.js's Euler "XYZ"."""
        half = math.pi / 2
        for turn, to in (((half, 0, 0), (1, -3, 2)), ((0, half, 0), (3, 2, -1)), ((0, 0, half), (-2, 1, 3)), ((half, 0, half), (-2, -3, 1))):
            ((x, y, z),) = props.placed({"at": [10, 20, 30], "turn": turn}, [(1, 2, 3)])
            self.assertLess(math.dist((x - 10, y - 20, z - 30), to), 1e-12, turn)


class TestTheCommittedModel(unittest.TestCase):
    """desktop/public/fritz.vrm, which CI can't build again (as
    test_model_body.py's)."""

    WHY = "build him again: python desktop/model/run.py --out desktop/public/fritz.vrm"

    def test_it_has_what_the_design_says(self):
        data, face = design()
        colours = data["colours"]
        pictures = [[tuple(c / 255 for c in pixel) for pixel in p] for p in palette.lit(colours)]
        seen = 0
        for prop in everything(data, face):
            with self.subTest(prop=prop.name):
                solid = prop.material == props.NAME
                file = Exported(ROOT / "desktop" / "public" / "fritz.vrm", prop.name)
                seen += 1
                self.assertEqual({tuple(w.items()) for w in file.weights}, {((prop.bone, 1.0),)}, self.WHY)
                for v in file.verts:
                    self.assertLess(min(math.dist(v, w) for w in set(prop.verts)), 1e-5, self.WHY)
                mesh = next(m for m in file.doc["meshes"] if m["name"] == prop.name)
                (part,) = mesh["primitives"]
                self.assertEqual(mesh["extras"]["targetNames"], list(prop.morphs), self.WHY)
                # Each corner of its triangles: where every morph takes it,
                # and the swatch it shows.
                moved = [file.read(target["POSITION"]) for target in part["targets"]]
                uvs = file.read(part["attributes"]["TEXCOORD_0"])
                got = {(*(round(c, 4) + 0.0 for goes in (m[i] for m in moved) for c in goes), *(round(c, 3) for c in uvs[i]))
                       for (i,) in file.read(part["indices"])}
                want = set()
                for f, tag in zip(prop.faces, prop.tags):
                    u, v = palette.middle(colours, tag) if solid else (0.5, 0.5)
                    for n in f:
                        goes = [rig._sub(morph[n], prop.verts[n]) for morph in prop.morphs.values()]
                        want.add((*(round(c, 4) + 0.0 for g in goes for c in g), round(u, 3), round(1 - v, 3)))
                for w in want:
                    self.assertLess(min(math.dist(w, g) for g in got), 4e-4, self.WHY)
                for g in got:
                    self.assertLess(min(math.dist(w, g) for w in want), 4e-4, self.WHY)
                self.assertEqual(file.doc["accessors"][part["indices"]]["count"], 3 * sum(len(f) - 2 for f in prop.faces), self.WHY)
                material = file.doc["materials"][part["material"]]
                self.assertEqual(material["name"], prop.material)
                if not solid:
                    out = [tuple(a + b for a, b in zip(v, by)) for v, by in zip(file.verts, moved[0])]
                    corners = [i for (i,) in file.read(part["indices"])]
                    self.assertLess(shows_through(out, list(zip(corners[::3], corners[1::3], corners[2::3]))), 0.01, self.WHY)
                    self.ghostly(file, prop, material)
                    continue
                for texture, pixels in ((material["pbrMetallicRoughness"]["baseColorTexture"], pictures[0]),
                                        (material["emissiveTexture"], pictures[1])):
                    shown = file.picture(texture)
                    n = colours["size"]
                    self.assertEqual(shown.size, (n, n), self.WHY)
                    for tag in colours["swatches"]:
                        u, v = palette.middle(colours, tag)
                        x, y = int(u * n), int(v * n)
                        self.assertLess(math.dist([c / 255 for c in shown.getpixel((x, n - 1 - y))], pixels[y * n + x]), 0.01, (tag, self.WHY))
        self.assertEqual(seen, 8)

    def ghostly(self, file, prop, material):
        """His second hands are dark and see-through, lit in grey round their
        edges, by normals that point out of them though they hide small."""
        said = design()[0]["hands"]["ghost"]
        toon = material["extensions"]["VRMC_materials_mtoon"]
        self.assertEqual((material["alphaMode"], toon["transparentWithZWrite"], material.get("doubleSided", False)), ("BLEND", True, False), self.WHY)
        for got, want in ((material["pbrMetallicRoughness"]["baseColorFactor"], (0, 0, 0, said["alpha"])),
                          (material["emissiveFactor"], (said["glow"],) * 3), (toon["parametricRimColorFactor"], (said["rim"],) * 3),
                          ((toon["parametricRimFresnelPowerFactor"], toon.get("rimLightingMixFactor", 1)), (said["fresnel"], 0))):
            self.assertLess(math.dist(got, want), 1e-5, self.WHY)
        self.assertEqual(toon.get("outlineWidthMode", "none"), "none", "a speck where they hide")
        (normals,) = file.normals.values()
        out = {}
        for f in prop.faces:
            turned = normal(prop.verts, f)
            for n in f:
                out[n] = rig._add(out.get(n, (0, 0, 0)), turned)
        for at, way in normals:
            n = min(out, key=lambda i: math.dist(prop.verts[i], at))
            self.assertGreater(sum(a * b for a, b in zip(way, out[n])) / math.hypot(*out[n]), 0.6, self.WHY)

    def test_every_colour_of_the_design_is_used_and_his_glow_is_his_inks(self):
        data, face = design()
        tags = {tag for p in everything(data, face) if p.material == props.NAME for tag in p.tags}
        self.assertEqual(tags, set(data["colours"]["swatches"]))
        for tag, (colour, glow) in data["colours"]["swatches"].items():
            self.assertRegex(colour, "^#[0-9a-f]{6}$")
            self.assertTrue(0 <= glow <= 1, tag)
            self.assertEqual(glow > 0, tag in ("page", "ink", "faint", "dim"), tag)
        self.assertLess(data["colours"]["swatches"]["faint"][1], data["colours"]["swatches"]["ink"][1])


if __name__ == "__main__":
    unittest.main()
