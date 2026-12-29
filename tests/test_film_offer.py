"""film_offer: what the cinema can offer of a title, from what Plex says of
its file (plans/29-plex-watch-together.md, C19)."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import film_offer
from cinema.order import order
from film_offer import NotOffered, offer, within
from plex_client import File, Title, Track

PICTURE = Track("picture", "h264", width=1920, height=818, depth=8, index=0, kbps=10_000, chroma="4:2:0")
SOUND = Track("sound", "ac3", language="English", label="English (AC3 5.1)", channels=6, index=1, tag="en", chosen=True)
WORDS = Track("subtitle", "srt", language="Deutsch", index=2, tag="de")


def film(*tracks, **more):
    return File(**{"path": "C:\\Films\\one.mkv", "size": 1_180_090_590, "seconds": 888.0, "kbps": 10_631, "tracks": tracks or (PICTURE, SOUND, WORDS), **more})


def title(*files, kind="film"):
    return Title(key="1", kind=kind, name="Sintel", files=files or (film(),))


def rungs(**more):
    return [(r.name, r.label, r.kbps) for r in offer(title(film(replace(PICTURE, **more), SOUND))).rungs]


class TestTheRungs(unittest.TestCase):
    def test_the_original_wherever_a_browser_can_take_it(self):
        for more, there in ((dict(), True), (dict(codec="hevc", depth=10, bright="pq"), True), (dict(codec="av1"), True), (dict(codec="vp9"), True),
                            (dict(depth=10), False), (dict(codec="hevc", depth=12), False), (dict(chroma="4:4:4"), False), (dict(codec="mpeg2video"), False),
                            (dict(codec="vc1"), False), (dict(codec=""), False), (dict(interlaced=True), False),
                            (dict(depth=None, chroma=""), True)):
            with self.subTest(more):
                got = offer(title(film(replace(PICTURE, **more), SOUND)))
                self.assertEqual(got.original, there)
                self.assertEqual([w.endswith("So the original isn't offered.") for w in got.why], [] if there else [True])
                self.assertTrue(got.original or got.rungs[0].name == "large", "everybody can be shown something")

    def test_what_is_made_beside_it(self):
        self.assertEqual(rungs(), [("original", "original", 0), ("small", "720p", 3000)], "every browser plays it, and it is modest")
        self.assertEqual(rungs(kbps=30_000), [("original", "original", 0), ("large", "1080p", 8000), ("small", "720p", 3000)])
        self.assertEqual(rungs(codec="hevc"), [("original", "original", 0), ("large", "1080p", 8000), ("small", "720p", 3000)])
        self.assertEqual(rungs(codec="hevc", width=3840, height=1600, kbps=60_000)[1:], [("large", "1080p", 8000), ("small", "720p", 3000)])
        self.assertEqual(rungs(kbps=3500), [("original", "original", 0)], "as thin as what would be made")
        self.assertEqual(rungs(width=720, height=576, codec="mpeg2video"), [("large", "576p", 3000)], "never larger than it is")
        self.assertEqual(rungs(width=1280, height=720, codec="mpeg2video"), [("large", "720p", 5000), ("small", "720p", 3000)])
        self.assertEqual(rungs(kbps=None, codec="hevc")[1:], [("large", "1080p", 8000), ("small", "720p", 3000)])

    def test_the_disk_it_wants(self):
        got = offer(title())
        made, sound = 3000, 384 + 192
        self.assertEqual(got.needs, int((made + sound) * 125 * 888 * 1.05) + got.size)
        without = offer(title(film(replace(PICTURE, interlaced=True), SOUND)))
        self.assertEqual(without.needs, int((8000 + made + sound) * 125 * 888 * 1.05), "its own size isn't wanted twice")


class TestItsTracks(unittest.TestCase):
    def test_the_chosen_sound_first_and_six_at_most(self):
        sounds = [Track("sound", "aac", index=n, channels=2, chosen=n == 5) for n in range(1, 9)]
        got = offer(title(film(PICTURE, *sounds)))
        self.assertEqual([t.index for t in got.sounds], [5, 1, 2, 3, 4, 6])
        self.assertEqual(got.why, ("It has 8 sound tracks, and 6 are offered.",))
        self.assertEqual(offer(title(film(PICTURE))).why, ("It has no sound.",))

    def test_subtitles_that_are_text_and_in_the_file(self):
        others = (Track("subtitle", "pgs", index=3), Track("subtitle", "ass", index=4, forced=True), Track("subtitle", "srt"))
        got = offer(title(film(PICTURE, SOUND, WORDS, *others)))
        self.assertEqual([t.index for t in got.words], [2, 4])
        self.assertEqual([w[:22] for w in got.why], ["1 of its subtitles are", "1 of its subtitles lie"])

    def test_what_the_cinema_is_told_is_an_order_and_neither_name_nor_place(self):
        for one in (film(), film(replace(PICTURE, codec="hevc", bright="hlg", stretched=True), replace(SOUND, channels=None, label="", language=""), replace(WORDS, tag=""))):
            said = json.loads(json.dumps(offer(title(one)).asked()))
            read = order({**said, "key": "1"})
            self.assertEqual((read.size, read.lasts), (one.size, 888.0))
            self.assertNotIn("Films", json.dumps(said))
            self.assertNotIn("Sintel", json.dumps(said))
            self.assertNotIn("Films", repr(offer(title(one))))
        self.assertEqual((read.picture.bright, read.picture.plain, read.sounds[0].name, read.sounds[0].channels), ("hlg", False, "Track 1", 2))
        self.assertEqual((film_offer._MOST_SOUNDS, film_offer._MOST_WORDS), (6, 40))


class TestTheFile(unittest.TestCase):
    def test_what_isnt_offered(self):
        for files, kind, why in (((film(parts=2),), "film", "several files"), ((film(SOUND),), "film", "hasn't looked"), ((film(path=""),), "film", "hasn't looked"),
                                 ((film(size=None),), "film", "hasn't looked"), ((film(seconds=None),), "film", "hasn't looked"),
                                 ((film(replace(PICTURE, index=None)),), "film", "hasn't looked"), ((film(),), "show", "single episode")):
            with self.subTest(why), self.assertRaises(NotOffered) as no:
                offer(title(*files, kind=kind))
            self.assertIn(why, str(no.exception))
        with self.assertRaises(NotOffered):
            offer(Title(key="1", kind="film", name="x"))
        self.assertTrue(offer(title(kind="episode")).original)

    def test_dolbys_own_colours_arent_made_into_others(self):
        dolby = film(replace(PICTURE, codec="hevc", width=3840, height=2160, dolby_only=True), path="dolby")
        with self.assertRaises(NotOffered) as no:
            offer(title(dolby))
        self.assertIn("Dolby Vision alone", str(no.exception))
        self.assertEqual(offer(title(dolby, film(path="other"))).path, "other")

    def test_the_best_of_its_versions(self):
        disc, small, big, bigger = (film(replace(PICTURE, codec="vc1", width=3840, height=2160), path="disc"), film(replace(PICTURE, width=1280, height=720), path="small"),
                                    film(path="big"), film(path="bigger", size=2 * 10**9))
        self.assertEqual(offer(title(disc, small, bigger, big, film(parts=3))).path, "bigger")

    def test_only_from_inside_a_library(self):
        with tempfile.TemporaryDirectory() as folder:
            top = Path(folder)
            for name in ("Films/a", "Films 2", "else"):
                (top / name).mkdir(parents=True)
                (top / name / "one.mkv").write_bytes(b"x")
            films = str(top / "Films")
            there = str(top / "Films" / "a" / "one.mkv")
            self.assertTrue(os.path.samefile(within(there, [str(top / "none"), films]), there))
            for path in (top / "else" / "one.mkv", top / "Films 2" / "one.mkv", top / "Films" / ".." / "else" / "one.mkv", top / "Films", top / "Films" / "none.mkv", ""):
                with self.subTest(str(path)[-20:]), self.assertRaises(NotOffered):
                    within(str(path), [films])
            for folders in ([], [""]):
                with self.assertRaises(NotOffered):
                    within(there, folders)
            try:
                os.symlink(top / "else" / "one.mkv", top / "Films" / "link.mkv")
            except OSError:
                return                              # Windows lets few make one
            with self.assertRaises(NotOffered):
                within(str(top / "Films" / "link.mkv"), [films])


if __name__ == "__main__":
    unittest.main()
