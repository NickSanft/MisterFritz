"""Plan 28, F38: the art kit (art/build.py), and what it has drawn.

Everything is drawn again here and compared with the files committed, as his
movements are (test_model_clips.py). How it looks is for eyes.
"""
import importlib
import io
import json
import re
import struct
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from PIL import Image

import oracle

REPO = Path(__file__).resolve().parents[1]
ICONS = REPO / "desktop" / "src-tauri" / "icons"
DISCORD = REPO / "discord_art"
WHY = "draw them again: python art/build.py"

sys.path.insert(0, str(REPO / "art"))
try:
    arcana, build, deck, ink, sigils = (importlib.import_module(name) for name in ("arcana", "build", "deck", "ink", "sigils"))
finally:
    sys.path.remove(str(REPO / "art"))


def light(rgb):
    """A colour's light, as WCAG reckons contrast."""
    parts = [c / 255 / 12.92 if c / 255 <= 0.03928 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def contrast(one, other):
    a, b = sorted((light(one), light(other)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def rgb(hexed):
    return tuple(int(hexed[i:i + 2], 16) for i in (1, 3, 5))


class TestWhatIsCommitted(unittest.TestCase):
    def test_every_picture_is_as_it_would_be_drawn_now(self):
        for path, data in build.drawn():
            with self.subTest(path.name):
                self.assertTrue(path.is_file(), WHY)
                self.assertTrue(build.same(path.read_bytes(), data), WHY)

    def test_nothing_is_left_of_what_is_no_longer_drawn(self):
        drawn = {path for path, _ in build.pictures()}
        self.assertEqual({p for p in DISCORD.rglob("*") if p.suffix in (".png", ".webp")}, {p for p in drawn if DISCORD in p.parents})
        self.assertEqual({p for p in ICONS.iterdir() if p.name != "NOTICE"}, {p for p in drawn if p.parent == ICONS})

    def test_it_stays_small(self):
        files = [p for folder in (DISCORD, ICONS) for p in folder.rglob("*") if p.is_file()]
        self.assertLess(sum(p.stat().st_size for p in files), 2.75 * 1024 * 1024)

    def test_each_seal_has_its_number(self):
        numbers = json.loads((DISCORD / "seals.json").read_text(encoding="utf-8"))
        self.assertEqual(list(numbers), list(build.SEALS))
        self.assertTrue(all(isinstance(n, int) and n > 0 for n in numbers.values()))

    def test_a_notice_stands_by_everything_drawn_from_his_face(self):
        for folder in (DISCORD, ICONS, REPO / "art" / "design"):
            self.assertIn("All rights reserved", (folder / "NOTICE").read_text(encoding="utf-8"))
        # The lifted sigils' own licence, and which seals carry one. The
        # calendar is one of those drawn for him (docs/LIFTED.md).
        notice = (DISCORD / "NOTICE").read_text(encoding="utf-8")
        lifted = sorted(name for name, (kind, mark, _) in build.SEALS.items() if kind == "sigil" and mark != "calendar")
        self.assertIn(f"The seals named {', '.join(lifted[:-1])} and {lifted[-1]} carry sigils",
                      " ".join(notice.split()))
        self.assertIn("Copyright (c) 2026 Divora Contributors", notice)


class TestDrawingAgain(unittest.TestCase):
    """What the script does with a seal that has changed, in a folder of its own."""

    def setUp(self):
        here = tempfile.TemporaryDirectory()
        self.addCleanup(here.cleanup)
        self.at = Path(here.name)
        keep = {name: getattr(build, name) for name in ("ROOT", "ICONS", "DISCORD", "NUMBERS", "SEALS", "pictures")}
        self.addCleanup(lambda: [setattr(build, k, v) for k, v in keep.items()])
        build.ROOT, build.DISCORD, build.NUMBERS = self.at, self.at, self.at / "seals.json"
        self.drawn = {"bell": "#ffffff", "note": "#ffffff"}
        build.SEALS = self.drawn
        build.pictures = lambda: [
            (self.at / "seals" / f"{name}.png", lambda paint=paint: build._png(Image.new("RGBA", (4, 4), paint)))
            for name, paint in self.drawn.items()]

    def run_it(self, *said):
        with unittest.mock.patch("sys.stdout", io.StringIO()) as out:
            code = build.main(list(said))
        return code, out.getvalue().split("\n")[:-1]

    def numbers(self):
        return json.loads((self.at / "seals.json").read_text(encoding="utf-8"))

    def test_only_a_seal_that_looks_otherwise_gets_the_next_number(self):
        self.assertEqual(self.run_it(), (False, ["seals/bell.png", "seals/note.png"]))
        self.assertEqual(self.numbers(), {"bell": 1, "note": 1})
        self.assertEqual(self.run_it(), (False, ["all as drawn"]))
        self.drawn["bell"] = "#fefefe"      # a step of rounding, on another machine
        self.assertEqual(self.run_it(), (False, ["all as drawn"]))
        self.drawn["bell"] = "#ff0000"
        self.assertEqual(self.run_it("--only", "note"), (False, ["all as drawn"]))
        self.assertEqual(self.run_it(), (False, ["seals/bell.png"]))
        self.assertEqual(self.numbers(), {"bell": 2, "note": 1})
        # Its picture thrown away first: Discord still has it by that name.
        (self.at / "seals/bell.png").unlink()
        self.drawn["bell"] = "#00ff00"
        self.assertEqual(self.run_it(), (False, ["seals/bell.png"]))
        self.assertEqual(self.numbers(), {"bell": 3, "note": 1})

    def test_a_check_writes_nothing_and_fails(self):
        self.assertEqual(self.run_it("--check"), (True, ["seals/bell.png", "seals/note.png"]))
        self.assertEqual(list(self.at.iterdir()), [])


class TestHisIcon(unittest.TestCase):
    def test_the_ico_has_every_size_and_32_first(self):
        data = (ICONS / "icon.ico").read_bytes()
        nothing, kind, count = struct.unpack_from("<3H", data)
        sizes, end = [], 6 + 16 * count
        for n in range(count):
            w, h, _, _, planes, bits, long, at = struct.unpack_from("<4B2H2I", data, 6 + 16 * n)
            self.assertEqual((at, planes, bits), (end, 1, 32), "one after the other")
            picture = Image.open(io.BytesIO(data[at:at + long]))
            self.assertEqual((picture.size, picture.mode), ((w or 256, h or 256), "RGBA"))
            sizes.append(w or 256)
            end = at + long
        self.assertEqual((nothing, kind, end), (0, 1, len(data)))
        self.assertEqual(sizes[0], 32, "Tauri takes the first for his windows")
        self.assertEqual(sorted(sizes), [16, 20, 24, 32, 40, 48, 64, 256])

    def test_one_drawn_anew_gets_into_the_next_build(self):
        """Tauri's own build step doesn't look whether it changed: a build on
        the same PC kept the old one."""
        self.assertIn('println!("cargo:rerun-if-changed=icons");', (REPO / "desktop/src-tauri/build.rs").read_text(encoding="utf-8"))

    def test_every_picture_the_installer_names_is_drawn(self):
        named = json.loads((REPO / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))["bundle"]["icon"]
        for icon in named:
            self.assertIn(ICONS / Path(icon).name, {path for path, _ in build.pictures()})

    def test_the_trays_states_differ_at_every_size(self):
        sheet, x = Image.open(ICONS / "tray.png"), 0
        for size in build.TRAY_SIZES:
            cut = [sheet.crop((x, row * 48, x + size, row * 48 + size)) for row in range(4)]
            for n, one in enumerate(cut):
                self.assertEqual(one.getpixel((size // 2, 0))[3], 255, "to the edge")
                self.assertEqual(one.getpixel((0, 0))[3] < 128, True, "a round corner")
                for other in cut[n + 1:]:
                    self.assertFalse(build.same(build._png(one), build._png(other)), size)
            x += size
        self.assertEqual(sheet.size, (x, 4 * 48))

    def test_the_brand_is_the_desks(self):
        tokens = (REPO / "desktop" / "src" / "divora" / "tokens.css").read_text(encoding="utf-8")
        told = re.search(r"--grad: linear-gradient\((\d+)deg, (.*)\);", tokens)
        self.assertEqual(int(told[1]), build.BRAND_DEGREES)
        self.assertEqual([(int(p) / 100, c.lower()) for c, p in re.findall(r"(#\w{6}) (\d+)%", told[2])], list(build.BRAND))

    def test_no_bare_arrow_points_up_in_a_public_picture(self):
        self.assertEqual(sorted(build.SIX), sorted(set(build.FACE) - {"tick", "dot", "bow"}))
        self.assertNotEqual(build.SIX[0], "spire")
        self.assertEqual({s["alpha"] for s in build.whole(ink.of_face(build.FACE["spire"], 3))}, {1.0})
        self.assertNotIn("spire", {mark for _, mark, _ in build.SEALS.values()})


class TestHisOracle(unittest.TestCase):
    def test_two_and_twenty_and_a_back(self):
        """The files are the brain's: it finds a card's by its name."""
        self.assertEqual([(number, name) for number, name, _ in arcana.FACES], [(card.number, card.name) for card in oracle.CARDS])
        self.assertEqual(list(arcana.drawn()), [*(card.file for card in oracle.CARDS), "back", "cover"])
        for name in arcana.drawn():
            card = Image.open(DISCORD / "oracle" / f"{name}.webp")
            self.assertEqual((card.size, card.mode), ((480, 824), "RGBA"), name)

    def test_a_back_doesnt_tell_which_way_up_its_card_is(self):
        back = Image.open(DISCORD / "oracle" / "back.webp")
        self.assertEqual(back.tobytes(), back.rotate(180).tobytes())

    def test_nothing_is_told_by_place_alone(self):
        """Every card has its name on it, under its scene and not in it."""
        blank = np.asarray(deck.card(lambda sheet: None, "0", " ").convert("L"), int)
        for card in oracle.CARDS:
            with self.subTest(card.name):
                there = np.asarray(Image.open(DISCORD / "oracle" / f"{card.file}.webp").convert("L"), int)
                self.assertGreater((np.abs(there - blank)[deck.BOTTOM + 20:-20] > 60).sum(), 900)


class TestHisSeals(unittest.TestCase):
    def test_discord_takes_them(self):
        for name in build.SEALS:
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z]{2,24}$")
                path = DISCORD / "seals" / f"{name}.png"
                self.assertEqual(Image.open(path).size, (128, 128))
                self.assertLess(path.stat().st_size, 256 * 1024)
        picture = Image.open(DISCORD / "avatar.png")
        self.assertEqual((picture.size, picture.mode), ((1024, 1024), "RGB"))

    def test_each_reads_on_either_theme(self):
        for name, (_, _, paint) in build.SEALS.items():
            self.assertGreater(contrast(rgb(paint), rgb(build.INK)), 4.5, name)
        self.assertGreater(contrast(rgb(build.INK), (255, 255, 255)), 4.5, "the light theme")

    def test_no_line_is_too_thin_for_a_line_of_text(self):
        for name in build.SEALS:
            strokes = []
            with unittest.mock.patch.object(ink, "placed", side_effect=lambda mark, *a: strokes.extend(mark) or []):
                build.seal(name)
            self.assertGreaterEqual(min(s["width"] for s in strokes if not s["fill"] or s["width"]), 2, name)

    def test_red_is_in_the_one_that_says_no_alone(self):
        self.assertEqual([name for name, (_, _, paint) in build.SEALS.items() if paint == build.RED], ["refused"])


class TestTheSigils(unittest.TestCase):
    def test_all_but_one_can_be_read(self):
        named = re.search(r"export type SigilName =(.*?);", sigils.SOURCE.read_text(encoding="utf-8"), re.S)[1]
        self.assertEqual(set(sigils.drawn()), set(re.findall(r'"(\w+)"', named)))
        for name in sigils.drawn():
            if name == "eq":        # its knobs are filled with the page's own colour
                with self.assertRaisesRegex(ValueError, "a colour of its own"):
                    sigils.read(name)
                continue
            with self.subTest(name):
                points = [p for stroke in sigils.read(name) for p in stroke["points"]]
                self.assertTrue(points and all(0 <= v <= 24 for p in points for v in p), points)

    def test_a_path_goes_where_its_letters_say(self):
        def path(d):
            return [[(round(x, 3), round(y, 3)) for x, y in line] for line in sigils._path(d)]
        self.assertEqual(path("M1 2 L3 4 H5 V6 Z"), [[(1, 2), (3, 4), (5, 4), (5, 6), (1, 2)]])
        self.assertEqual(path("M1 2 3 4 l1 1 h1 v-1 m1 1 h.5"), [[(1, 2), (3, 4), (4, 5), (5, 5), (5, 4)], [(6, 5), (6.5, 5)]])
        (arc,) = path("M4 12 A8 8 0 0 1 20 12")
        self.assertEqual((arc[len(arc) // 2], arc[-1]), ((12, 4), (20, 12)), "over the top")
        (arc,) = path("M4 12 a8 8 0 0 0 16 0")
        self.assertEqual((arc[len(arc) // 2], arc[-1]), ((12, 20), (20, 12)), "under it")
        (large,) = path("M12 4 A8 8 0 1 1 4 12")
        self.assertIn((20, 12), large, "the long way round")
        (small,) = path("M12 4 A8 8 0 0 0 4 12")
        self.assertTrue(all(x <= 12 and y <= 12 for x, y in small))
        (curve,) = path("M0 0 C0 4 4 4 4 0 S8 -4 8 0")
        self.assertIn((2, 3), curve)
        self.assertIn((6, -3), curve, "the handle mirrored")

    def test_what_it_cannot_read_stops_it(self):
        for d in ("M1 2 A4 5 0 0 1 3 3", "M1 2 L3"):
            with self.assertRaises(ValueError):
                sigils._path(d)
        for drawing in ("<text>a</text>", '<rect x="1" y="1" width="2" height="2" transform="scale(2)" />'):
            with self.assertRaises(ValueError):
                list(sigils._strokes(sigils.ET.fromstring(drawing), {}))


class TestTheInk(unittest.TestCase):
    def picture(self, mark, size=24):
        sheet = ink.Sheet(size)
        sheet.draw(ink.placed(mark, size / 24, size / 2, size / 2), "#ffffff")
        return sheet.picture().getchannel("A")

    def test_a_line_is_as_wide_as_it_says_and_round_at_its_ends(self):
        line = [{"points": [(6, 12), (18, 12)], "width": 4, "fill": False, "alpha": 1.0}]
        a = self.picture(line)
        self.assertEqual([a.getpixel((12, y)) for y in range(8, 16)], [0, 0, 255, 255, 255, 255, 0, 0])
        self.assertEqual((a.getpixel((4, 12)) > 128, a.getpixel((3, 12)), a.getpixel((4, 10)) < 128), (True, 0, True))

    def test_a_shape_is_filled_and_no_joint_shows(self):
        square = [(6, 6), (18, 6), (18, 18), (6, 18), (6, 6)]
        a = self.picture([{"points": square, "width": 0, "fill": True, "alpha": 0.5}] * 2)
        self.assertEqual({a.getpixel((x, y)) for x in range(6, 18) for y in range(6, 18)}, {128})
        self.assertEqual((a.getpixel((5, 12)), a.getpixel((18, 12))), (0, 0))

    def test_his_faces_marks_are_drawn_the_right_way_up(self):
        a = self.picture(ink.of_face(build.FACE["key"], 3))
        self.assertGreater(a.getpixel((12, 1)), 128, "its ring is at the top")
        self.assertGreater(a.getpixel((18, 21)), 128, "its bit at the foot, to the right")
        turned = ink.Sheet(24)
        turned.draw(ink.placed(ink.of_face(build.FACE["key"], 3), 1, 12, 12, 90), "#ffffff")
        self.assertGreater(turned.picture().getpixel((22, 12))[3], 128, "clockwise")

    def test_colours_go_the_way_css_turns_them(self):
        across = ink.gradient(4, ((0, "#000000"), (1, "#ffffff")), 90)
        self.assertEqual([round(v, 3) for v in across[0, :, 0]], [0.125, 0.375, 0.625, 0.875])
        down = ink.gradient(4, ((0, "#000000"), (1, "#ffffff")), 180)
        self.assertEqual([round(v, 3) for v in down[:, 0, 0]], [0.125, 0.375, 0.625, 0.875])
