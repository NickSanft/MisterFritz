"""Fritz's proportion table and the model sheet drawn from it (plan 18, C0).

The table is what plan 18's scripts will build him to, so it is checked
here against the plan's own brief, as numbers: a build that met the table
but not the brief would be the wrong figure. The sheet is checked as a
drawing of that table, the same each time, and kept out of the repo.
"""
import copy
import importlib.util
import io
import json
import math
import re
import unittest
import uuid
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "desktop" / "scripts" / "model_sheet.py"
DESIGN = ROOT / "desktop" / "model" / "design"

spec = importlib.util.spec_from_file_location("model_sheet", SCRIPT)
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

SVG = "{http://www.w3.org/2000/svg}"


def table() -> dict:
    return ms.load()


class TestTheTableIsHis(unittest.TestCase):
    """Plan 18's brief, § The look: about 1.9 m and eight and a half heads
    tall, with long forearms and fingers, a narrow waist and high shoulders,
    the tails falling to the middle of the calf."""

    @classmethod
    def setUpClass(cls):
        cls.t = table()
        cls.m = ms.measures(cls.t)
        cls.unit = cls.t["height"] / cls.t["heads"]

    def test_he_is_1_9_m_and_eight_and_a_half_heads(self):
        self.assertEqual(self.t["height"], 1.9)
        self.assertEqual(self.t["heads"], 8.5)
        self.assertAlmostEqual(self.m["head"], self.unit, delta=self.unit * self.t["tolerance"])
        self.assertEqual(self.t["tolerance"], 0.02)

    def test_his_forearms_and_hands_are_long(self):
        # Against the usual 0.146 and 0.108 of the height (Drillis and Contini).
        self.assertGreaterEqual(self.m["forearm"] / self.m["height"], 0.15)
        self.assertGreaterEqual(self.m["hand"] / self.m["height"], 0.11)
        # Long, not monstrous: his fingertips hang between his crotch and knee.
        self.assertLess(self.m["knee"], self.m["fingertips"])
        self.assertLess(self.m["fingertips"], self.m["crotch"])

    def test_his_waist_is_narrow(self):
        self.assertLessEqual(self.m["waist"], 0.8 * self.m["chest"])
        self.assertLessEqual(self.m["waist"], 0.8 * self.m["hips"])

    def test_his_shoulders_are_high_and_his_widest(self):
        self.assertGreater(self.m["shoulders"], self.m["hips"])
        self.assertGreater(self.m["shoulders"], self.m["chest"])
        # Square, not sloping: they fall less than 3 cm from his neck's base.
        joints = self.t["joints"]
        self.assertLess(joints["neckBase"][1] - joints["shoulderL"][1], 0.03)

    def test_his_neck_is_long(self):
        """A smooth egg on a long neck: past the usual 0.052 of his height
        from chin to shoulders."""
        self.assertGreaterEqual(self.m["neck"], 0.45 * self.unit)
        self.assertGreaterEqual(self.m["neck"], 0.052 * self.m["height"])

    def test_his_legs_are_long(self):
        self.assertGreaterEqual(self.m["crotch"] / self.m["height"], 0.47)

    def test_his_tails_fall_to_the_middle_of_his_calf_and_show_past_his_legs(self):
        """From the front too, which the owner asked for."""
        calf, cut = self.t["joints"]["calfL"], self.t["garment"]
        self.assertAlmostEqual(self.m["tailsHem"], calf[1], delta=0.03)
        self.assertGreater(cut["vent"] + cut["tailsWidth"], calf[0] + calf[3] + 0.05)
        self.assertLess(cut["vent"] + cut["tailsPart"], calf[0] + calf[3])          # his legs show between them, no more

    def test_his_hollow_is_in_his_face(self):
        head, hollow = self.t["head"], self.t["hollow"]
        self.assertGreater(hollow["y"] - hollow["height"] / 2, head["chin"])
        self.assertLess(hollow["y"] + hollow["height"] / 2, head["top"])
        self.assertLess(hollow["width"], head["width"])

    def test_his_buttons_are_two_columns_of_three(self):
        buttons = self.t["garment"]["buttons"]
        self.assertEqual(len(buttons["y"]), 3)
        self.assertGreater(buttons["x"], 0)
        # On his coat's front: above where it cuts away, below his collar.
        for y in buttons["y"]:
            self.assertGreater(y, self.t["garment"]["cutaway"])
            self.assertLess(y, self.t["joints"]["neckBase"][1])


class TestTheDesignIsReserved(unittest.TestCase):
    """His design data is all rights reserved, and generic scripts never
    take its place (plan 18, the owner's answer 6)."""

    def test_the_notice_says_so(self):
        notice = (DESIGN / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("All rights reserved.", notice)

    def test_nothing_in_it_carries_a_licence_for_reuse(self):
        for f in sorted(p for p in DESIGN.rglob("*") if p.is_file()):
            with self.subTest(file=f.name):
                self.assertNotIn(b"SPDX-License-Identifier", f.read_bytes())


class TestABrokenTableIsRefused(unittest.TestCase):
    def broken(self, change) -> str:
        t = copy.deepcopy(table())
        change(t)
        with self.assertRaises(ValueError) as caught:
            ms.check(t)
        return str(caught.exception)

    def test_a_missing_part(self):
        self.assertIn("'chains'", self.broken(lambda t: t.pop("chains")))

    def test_a_part_the_sheet_reads_missing(self):
        def no_knee(t):
            t["joints"].pop("kneeL")
            t["chains"][3] = ["hipL", "calfL", "ankleL", "heelL"]
        self.assertEqual("no joint 'kneeL', which the sheet measures", self.broken(no_knee))
        for part in ("cuff", "tailsPart", "tailsRound"):
            self.assertIn(repr(part), self.broken(lambda t: t["garment"].pop(part)))
        self.assertIn("'chin'", self.broken(lambda t: t["head"].pop("chin")))
        self.assertIn("'inset'", self.broken(lambda t: t["hollow"].update(inset="deep")))
        self.assertIn("buttons", self.broken(lambda t: t["garment"]["buttons"].update(y=[])))
        self.assertIn("'radius'", self.broken(lambda t: t["garment"]["buttons"].pop("radius")))
        self.assertIn("buttons", self.broken(lambda t: t["garment"]["buttons"]["y"].append("top")))

    def test_heads_no_one_has(self):
        self.assertIn("heads tall", self.broken(lambda t: t.update(heads=0)))
        self.assertIn("heads tall", self.broken(lambda t: t.update(heads=20)))

    def test_a_joint_below_the_floor(self):
        self.assertIn("below the floor", self.broken(lambda t: t["joints"]["toeL"].__setitem__(1, 0.01)))

    def test_anything_else_is_said_not_thrown(self):
        """A shape check() didn't foresee still comes out as ValueError,
        which the command says rather than printing a traceback."""
        with TemporaryDirectory() as d:
            odd = Path(d) / "t.json"
            for shape in ({**table(), "chains": 5}, {**table(), "joints": []},
                          {**table(), "head": []}):
                odd.write_text(json.dumps(shape), encoding="utf-8")
                with self.subTest(shape=str(shape)[:30]), self.assertRaises(ValueError):
                    ms.load(odd)

    def test_a_height_no_one_has(self):
        def tall(t):
            t["height"] = 19
            t["head"]["top"] = 19
        self.assertEqual("a height of 19 m", self.broken(tall))

    def test_a_head_out_of_order(self):
        self.assertIn("head", self.broken(lambda t: t["head"].update(widest=1.95)))
        self.assertIn("head", self.broken(lambda t: t["head"].update(top=1.8)))

    def test_a_joint_of_the_wrong_shape(self):
        self.assertIn("elbowL", self.broken(lambda t: t["joints"].update(elbowL=[0.2, 1.2, 0.0, 0.03])))
        self.assertIn("elbowL", self.broken(lambda t: t["joints"].update(elbowL=[0.2, 1.2, 0.0, 0.03, "x"])))

    def test_a_radius_of_nothing(self):
        self.assertIn("kneeL", self.broken(lambda t: t["joints"]["kneeL"].__setitem__(3, 0)))
        self.assertIn("kneeL", self.broken(lambda t: t["joints"]["kneeL"].__setitem__(4, -0.01)))

    def test_a_joint_outside_him(self):
        self.assertIn("toeL", self.broken(lambda t: t["joints"]["toeL"].__setitem__(1, -0.01)))
        self.assertIn("neckTop", self.broken(lambda t: t["joints"]["neckTop"].__setitem__(1, 2.0)))

    def test_a_left_joint_on_his_right(self):
        self.assertIn("wristL", self.broken(lambda t: t["joints"]["wristL"].__setitem__(0, -0.2)))
        self.assertIn("wristL", self.broken(lambda t: t["joints"]["wristL"].__setitem__(0, 0)))

    def test_a_centre_joint_off_his_centre(self):
        self.assertIn("waist", self.broken(lambda t: t["joints"]["waist"].__setitem__(0, 0.01)))

    def test_a_chain_to_nowhere(self):
        self.assertIn("'tailL'", self.broken(lambda t: t["chains"].append(["hips", "tailL"])))
        self.assertIn("joins nothing", self.broken(lambda t: t["chains"].append(["hips"])))

    def test_a_file_that_isnt_json(self):
        with TemporaryDirectory() as d:
            bad = Path(d) / "proportions.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                ms.load(bad)
            with self.assertRaises(ValueError):
                ms.load(Path(d) / "missing.json")


class TestTheMeasures(unittest.TestCase):
    """How each printed number is taken, on a table changed to tell the
    ways apart."""

    def test_his_hips_are_his_widest_below_the_waist(self):
        t = table()
        t["joints"]["hipL"][0], t["joints"]["hipL"][3] = 0.1, 0.07    # thighs out past the trunk
        self.assertAlmostEqual(ms.measures(t)["hips"], 2 * 0.17)
        t["joints"]["hipL"][0] = 0.05                                 # and within it
        self.assertAlmostEqual(ms.measures(t)["hips"], 2 * t["joints"]["hips"][3])

    def test_his_shoulders_are_measured_across_their_outsides(self):
        t = table()
        t["joints"]["shoulderL"][0], t["joints"]["shoulderL"][3] = 0.2, 0.05
        self.assertAlmostEqual(ms.measures(t)["shoulders"], 0.5)
        # Their tops by the lesser radius, as both views round them.
        t["joints"]["shoulderL"][4] = 0.04
        self.assertAlmostEqual(ms.measures(t)["shoulderTop"], t["joints"]["shoulderL"][1] + 0.04)

    def test_his_hand_ends_at_his_fingertips_not_their_joint(self):
        """By the lesser radius, as both views round it."""
        t = table()
        t["joints"]["fingertipsL"][1:] = [0.7, 0.0, 0.03, 0.011]
        self.assertAlmostEqual(ms.measures(t)["fingertips"], 0.689)
        self.assertAlmostEqual(ms.measures(t)["hand"], t["joints"]["wristL"][1] - 0.689)
        t["joints"]["fingertipsL"][3:] = [0.011, 0.03]
        self.assertAlmostEqual(ms.measures(t)["fingertips"], 0.689)

    def test_his_neck_runs_from_his_chin_to_his_shoulders_tops(self):
        t = table()
        t["joints"]["shoulderL"][1:] = [1.5, -0.01, 0.05, 0.04]
        self.assertAlmostEqual(ms.measures(t)["neck"], t["head"]["chin"] - 1.54)


class TestTheSheet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = table()
        cls.doc = ms.svg(cls.t)
        cls.root = ET.fromstring(cls.doc)

    def test_his_right_mirrors_his_left(self):
        js = ms.joints(self.t)
        for name, (x, y, z, rx, rz) in self.t["joints"].items():
            if name.endswith("L"):
                self.assertEqual(js[name[:-1] + "R"], [-x, y, z, rx, rz])
        # So the front view's figure is symmetric about his centre line.
        points = {(round(h, 9), round(y, 9))
                  for _, quads, discs in ms.shapes(self.t, "front")
                  for quad in quads for h, y in quad}
        self.assertEqual(points, {(round(-h, 9) + 0.0, y) for h, y in points})

    def test_the_back_is_the_front_turned_round(self):
        def corners(shapes, flip):
            return [(c, [sorted((round(flip * h, 9) + 0.0, round(y, 9)) for h, y in q) for q in qs],
                     [(round(flip * h, 9) + 0.0, y, across, up) for h, y, across, up in ds])
                    for c, qs, ds in shapes]
        self.assertEqual(corners(ms.shapes(self.t, "front"), -1),
                         corners(ms.shapes(self.t, "back"), 1))

    def test_a_disc_rounds_each_limb_joint_once(self):
        js = ms.joints(self.t)
        off_centre = sorted(n for n, j in js.items() if j[0] != 0)
        for view in ms.VIEWS:
            with self.subTest(view=view):
                discs = [d for _, _, ds in ms.shapes(self.t, view) for d in ds]
                self.assertEqual(len(discs), len(off_centre))
                if view != "side":      # where his left and right part
                    self.assertEqual(len(set(discs)), len(discs))
                    self.assertNotIn(0.0, {abs(h) for h, _, _, _ in discs})
                # Rounded up and down by the lesser radius, so the views agree
                # on where a limb ends, and nothing reaches below the floor.
                for h, y, across, up in discs:
                    j = next(j for j in js.values() if j[1] == y and abs(j[ms._axis(view)[0]]) == abs(h))
                    self.assertEqual(up, min(j[3], j[4]))
                    self.assertGreaterEqual(y - up, -1e-9)

    def test_a_limb_pointing_at_the_eye_draws(self):
        """A segment with no length in a view (here, shoulder level with the
        neck's base, seen from the side) is drawn, not divided by."""
        t = table()
        t["joints"]["shoulderL"][1:3] = [t["joints"]["neckBase"][1], t["joints"]["neckBase"][2]]
        ms.check(t)
        self.assertIn("<svg", ms.svg(t))

    def test_the_side_uses_his_depths(self):
        js = ms.joints(self.t)
        discs = {(round(h, 9), round(y, 9), across) for _, _, ds in ms.shapes(self.t, "side")
                 for h, y, across, _ in ds}
        z, y, rz = js["kneeL"][2], js["kneeL"][1], js["kneeL"][4]
        self.assertIn((round(z, 9), round(y, 9), rz), discs)

    def test_his_trunk_is_sliced_straight_across(self):
        """Slices of the trunk meet without slivers, whichever way it leans."""
        for view in ms.VIEWS:
            for chain, quads, _ in ms.shapes(self.t, view):
                if chain[0] == "neckTop":
                    for quad in quads:
                        self.assertEqual(quad[0][1], quad[3][1])
                        self.assertEqual(quad[1][1], quad[2][1])

    def test_it_has_three_views_and_the_numbers(self):
        views = [g.get("id") for g in self.root.iter(f"{SVG}g") if g.get("class") == "view"]
        self.assertEqual(views, ["front", "side", "back"])
        text = " ".join(e.text or "" for e in self.root.iter(f"{SVG}text"))
        self.assertIn("Height 1.90 m, 8.5 heads of 22.4 cm", text)
        self.assertIn("his neck 10.3 cm to his shoulders", text)
        self.assertIn("Shoulders 0.44 m, chest 0.32 m, waist 0.24 m, hips 0.31 m.", text)
        self.assertIn("Coat tails to 0.380 m, the middle of his calf.", text)
        self.assertIn("forearm 0.292 m (15.4%)", text)

    def test_his_coats_tails_part_flare_and_are_rounded_off(self):
        g, js = self.t["garment"], self.t["joints"]
        his_right, his_left = ms.coat_tails(self.t, "back")
        self.assertEqual([(-x, y) for x, y in his_right], his_left)
        self.assertEqual(ms.coat_tails(self.t, "front"), [his_right, his_left])
        inner, hem = his_left[1:4], his_left[4:]
        self.assertEqual(inner[0], (g["vent"], g["cutaway"]))
        self.assertEqual(inner[1], (g["vent"], js["hips"][1]))                  # parted by the vent alone, to his hips
        self.assertAlmostEqual(inner[2][0], g["vent"] + g["tailsPart"] / 4)     # then by more and more
        self.assertAlmostEqual(hem[0][0], g["vent"] + g["tailsPart"])
        self.assertEqual(hem[0][1], g["tailsHem"])
        self.assertAlmostEqual(hem[-1][0], g["vent"] + g["tailsWidth"])
        self.assertAlmostEqual(hem[-1][1], g["tailsHem"] + g["tailsRound"])
        (behind,) = ms.coat_tails(self.t, "side")
        self.assertAlmostEqual(behind[2][0], g["tailsBack"])
        self.assertAlmostEqual(behind[-1][0], g["tailsHemFront"])
        self.assertLess(max(x for x, _ in hem), g["vent"] + g["tailsWidth"] + 0.01)
        for run in (hem, behind[2:]):
            rise = [b[1] - a[1] for a, b in zip(run, run[1:])]
            self.assertEqual(rise, sorted(rise))                                # rounded, not cut straight
            self.assertGreater(rise[0], 0)

    def test_his_coats_tails_are_drawn_behind_and_from_the_side(self):
        drawn = {g.get("id"): [[tuple(map(float, p.split(","))) for p in e.get("points").split()]
                               for e in g.iter() if e.get("class") == "tails"]
                 for g in self.root.iter(f"{SVG}g") if g.get("class") == "view"}
        self.assertEqual(drawn["front"], [])
        for view in ("side", "back"):
            want = ms.coat_tails(self.t, view)
            self.assertEqual(len(drawn[view]), len(want))
            for got, tail in zip(drawn[view], want):
                (x0, y0), (h0, v0) = got[0], tail[0]
                for (x, y), (h, v) in zip(got, tail, strict=True):      # as large as the figure, and no other shape
                    self.assertAlmostEqual(x - x0, (h - h0) * ms.SCALE, delta=0.02)
                    self.assertAlmostEqual(y - y0, (v0 - v) * ms.SCALE, delta=0.02)

    def test_a_guide_at_every_head_unit_from_his_crown(self):
        """Counted down from the crown, as figures are measured: 1 falls on
        his chin, and the half unit on the floor."""
        guides = [float(e.get("y1")) for e in self.root.iter(f"{SVG}line") if e.get("class") == "guide"]
        self.assertEqual(len(guides), 10)       # the crown, 1 to 8, and the floor
        self.assertEqual(guides, sorted(guides))
        step = self.t["height"] / self.t["heads"] * ms.SCALE
        gaps = [b - a for a, b in zip(guides, guides[1:])]
        for gap in gaps[:-1]:
            self.assertAlmostEqual(gap, step, places=1)
        self.assertAlmostEqual(gaps[-1], step / 2, places=1)
        labels = [e.text for e in self.root.iter(f"{SVG}text") if e.get("text-anchor") == "end"]
        self.assertEqual(labels, ["0", "1", "2", "3", "4", "5", "6", "7", "8", "8.5"])
        self.assertAlmostEqual(guides[1], guides[-1] - self.t["head"]["chin"] * ms.SCALE, places=0)

    def test_he_stands_his_height_in_every_view(self):
        """From the floor guide to the top guide is his height, to scale,
        and his head reaches the top one."""
        guides = sorted(float(e.get("y1")) for e in self.root.iter(f"{SVG}line") if e.get("class") == "guide")
        self.assertAlmostEqual(guides[-1] - guides[0], self.t["height"] * ms.SCALE, places=1)
        heads = [e for e in self.root.iter(f"{SVG}path") if e.get("class") == "body"]
        self.assertEqual(len(heads), 3)
        for head in heads:
            top = float(re.search(r"A[\d.]+,[\d.]+ 0 0 1 [\d.]+,([\d.]+)", head.get("d")).group(1)) \
                - float(re.search(r"A[\d.]+,([\d.]+)", head.get("d")).group(1))
            self.assertAlmostEqual(top, guides[0], places=1)

    def test_his_near_limbs_are_drawn_over_him_from_the_side(self):
        side = next(g for g in self.root.iter(f"{SVG}g") if g.get("id") == "side")
        fills = [e.get("fill") for e in side if e.get("class") == "body" and e.tag != f"{SVG}path"]
        near = [f for f in fills if f == ms.NEAR]
        self.assertTrue(near, "nothing drawn as his near side")
        # All of them last: nothing of the rest is drawn over them.
        self.assertEqual(fills[-len(near):], near)
        near_parts = [c for c, _, _ in ms.shapes(self.t, "side") if ms.near(c)]
        # His right: he faces right on the sheet, his left away from the eye.
        self.assertEqual(sorted(map(tuple, near_parts)),
                         [("ankleR", "toeR"), ("hipR", "kneeR", "calfR", "ankleR", "heelR"),
                          ("shoulderR", "elbowR", "wristR", "knucklesR", "fingertipsR")])
        for view in ("front", "back"):
            g = next(g for g in self.root.iter(f"{SVG}g") if g.get("id") == view)
            self.assertNotIn(ms.NEAR, [e.get("fill") for e in g])

    def test_his_hollow_shows_from_the_front_and_side_only(self):
        hollows = {g.get("id"): [e for e in g if e.get("class") == "hollow"]
                   for g in self.root.iter(f"{SVG}g") if g.get("class") == "view"}
        self.assertEqual({v: len(h) for v, h in hollows.items()}, {"front": 1, "side": 1, "back": 0})
        self.assertEqual(hollows["front"][0].get("fill"), ms.DARK)
        # From the side it is cut by his head's own outline, so it can't
        # hang off his face.
        self.assertEqual(hollows["side"][0].get("clip-path"), "url(#head-side)")
        clip = next(c for c in self.root.iter(f"{SVG}clipPath") if c.get("id") == "head-side")
        side = next(g for g in self.root.iter(f"{SVG}g") if g.get("id") == "side")
        head = next(e for e in side if e.tag == f"{SVG}path" and e.get("class") == "body")
        self.assertEqual(clip[0].get("d"), head.get("d"))

    def test_the_same_table_draws_the_same_sheet(self):
        self.assertEqual(ms.svg(table()), self.doc)

    def test_it_reaches_for_nothing(self):
        """Safe to open anywhere: no script, no link, nothing fetched (a
        url() only ever names a clip in the sheet itself)."""
        self.assertNotRegex(self.doc, r"(?i)<script|href=|url\((?!#)|<image|<foreignObject|on\w+=")
        self.assertIn("url(#head-side)", self.doc)


class TestTheCommand(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = ms.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_it_writes_the_sheet_where_asked(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "sheet.svg"
            code, said, _ = self.run_main("--out", str(out))
            self.assertEqual(code, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), ms.svg(table()))
            self.assertIn("forearm: 0.292 m", said)

    def test_it_never_writes_a_picture_into_the_repo(self):
        name = f"fritz-sheet-{uuid.uuid4().hex}.svg"     # no file is there already
        for place in (ROOT / name, ROOT / "desktop" / "model" / name):
            with self.subTest(place=place):
                try:
                    code, _, err = self.run_main("--out", str(place))
                    self.assertEqual(code, 2)
                    self.assertIn("out of the repo", err)
                    self.assertFalse(place.exists())
                finally:
                    place.unlink(missing_ok=True)       # should it ever have been written

    def test_a_broken_table_is_said_and_nothing_written(self):
        with TemporaryDirectory() as d:
            bad, out = Path(d) / "t.json", Path(d) / "sheet.svg"
            t = table()
            t["joints"]["kneeL"][3] = 0
            bad.write_text(json.dumps(t), encoding="utf-8")
            code, _, err = self.run_main("--out", str(out), "--table", str(bad))
            self.assertEqual(code, 1)
            self.assertIn("kneeL", err)
            self.assertFalse(out.exists())


if __name__ == "__main__":                    # pragma: no cover
    unittest.main()
