"""A film being cut (plans/29-plex-watch-together.md, C19): cinema/'s order,
boxes, cuts, film, films and lists, with a stand-in for ffmpeg
(converter_standin.py) that is started and read as ffmpeg is.

With FRITZ_TRY_FFMPEG at an ffmpeg.exe, a small film is cut by the real one
too."""
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cinema_line
import converter_standin as standin
from cinema import boxes, cuts, films, lists
from cinema import film as filming
from cinema.order import order
from cinema.rooms import No

# Python itself: in a virtual environment python.exe only starts the real one,
# and as ffmpeg is given no console, Windows would open a window for that one.
CONVERTER = (getattr(sys, "_base_executable", None) or sys.executable, "-I", "-S", standin.__file__)
KEYS = (0, 2, 4.5, 9, 13, 14, 20, 26)
STARTS = [0, 4.5, 9, 13, 20, 26]                                # pieces are of four seconds at least


def handed_in(path):
    """The film as Fritz hands it in, but into this very process."""
    if os.name == "nt":
        return cinema_line._handed_in(str(path), os.getpid())
    return [os.open(path, os.O_RDONLY) for _ in range(3)]


def asked(path, **more):
    """What he says of it."""
    return {"handles": handed_in(path), "key": "1", "size": os.path.getsize(path), "lasts": 30.0, "needs": 10**7,
            "picture": {"track": 0, "codec": "h264", "original": True, "bright": "", "plain": True},
            "made": [{"name": "large", "width": 1920, "height": 1080, "kbps": 8000}, {"name": "small", "width": 1280, "height": 720, "kbps": 3000}],
            "sounds": [{"track": 1, "channels": 6, "name": "English", "language": "en"}, {"track": 2, "channels": 2, "name": "English", "language": "en"}],
            "words": [{"track": 3, "name": "English", "language": "en", "forced": False}], **more}


def ordered(**more):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "a film"
        path.write_bytes(b"x")
        said = asked(path, **more)
        films._shut(films._opened(said["handles"]))
    return order(said)


class Cutting(unittest.TestCase):
    """A folder for the films, and the stand-in to cut them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "cut").mkdir()
        self.films = films.Films(self.folder / "cut", CONVERTER)
        self.addCleanup(self.films.close)
        spare = patch.object(films, "SPARE", 0)
        spare.start()
        self.addCleanup(spare.stop)

    def film(self, name="film.mkv", **goes):
        path = self.folder / name
        standin.film(path, **{"keys": KEYS, **goes})
        return path

    def cut(self, more=None, **goes):
        return self.films.cut(asked(self.film(**goes), **{"lasts": goes.get("lasts", 30.0), **(more or {})}))

    def until(self, so, seconds=30):
        end = time.monotonic() + seconds
        while not (there := so()):
            self.assertLess(time.monotonic(), end, "it never came to that")
            time.sleep(0.01)
        return there

    def done(self, film):
        self.until(lambda: all(lane.finished for lane in film.lanes) and film.has_words is not None)
        return film

    def fits(self, film, starts=STARTS, ends=30.0):
        """Every piece begins where the lists say it does."""
        for lane in film.lanes:
            at = starts if lane.lane != "sound" else cuts.sound_starts(ends)
            self.assertEqual([round(one, 3) for one in lane.places.starts], [round(one, 3) for one in at], lane.lane)
            for rung in lane.rungs:
                self.assertEqual(sorted(rung.pieces), list(range(len(at))), rung.name)
                for k, piece in rung.pieces.items():
                    said = piece.file.read_bytes()[piece.at:piece.at + piece.size]
                    self.assertEqual(said[4:8], b"moof")
                    first, _ = boxes._times(said)
                    self.assertAlmostEqual(first / 90_000 - cuts.AHEAD, at[k], delta=0.001, msg=f"{rung.name} {k}")
                    self.assertIn(f"{rung.name} from {at[k]:.2f}".encode(), said)


class TestTheOrder(unittest.TestCase):
    def test_what_is_no_order(self):
        good = {**asked_without_a_film(), "handles": [1, 2, 3]}
        order(good)
        track, made, sound = good["picture"], good["made"][0], good["sounds"][0]
        for more in (dict(key=1), dict(key="../x"), dict(key="1" * 19), dict(size=0), dict(size=True), dict(size=2**43), dict(lasts=math.nan),
                     dict(lasts=0), dict(lasts="30"), dict(lasts=math.inf), dict(lasts=13 * 3600), dict(needs=-1), dict(picture=None),
                     dict(picture={**track, "bright": "dolby"}), dict(picture={**track, "codec": "h264 -y"}), dict(picture={**track, "original": 1}),
                     dict(picture={**track, "track": "0"}), dict(made=[{**made, "name": "../x"}]), dict(made=[made, made]), dict(made=[made] * 3),
                     dict(made=[{**made, "width": 10**6}]), dict(made=[{**made, "kbps": 0}]), dict(made=None), dict(made={}),
                     dict(picture={**track, "original": False}, made=[]), dict(sounds=[sound] * 2), dict(sounds=[sound] * 7),
                     dict(sounds=[{**sound, "track": 0}]), dict(sounds=[{**sound, "name": None}]), dict(sounds=[{**sound, "language": "en\n"}]),
                     dict(sounds=["1"]), dict(words=[{**sound, "track": 9}]), dict(words=[{**sound, "track": 9, "forced": "no"}])):
            with self.subTest(str(more)[:70]), self.assertRaises(No):
                order({**good, **more})

    def test_a_tracks_name_is_shown_and_no_more(self):
        said = asked_without_a_film()
        for name, reads in (('Director\'s "own"\r\n#EXT-X-KEY', "Director's own #EXT-X-KEY"), ("\u202e\x00", "A track"), ("x" * 200, "x" * 80)):
            said["sounds"][0]["name"] = name
            self.assertEqual(order(said).sounds[0].name, reads)
        self.assertNotIn("Director", repr(order(asked_without_a_film(sounds=[{"track": 1, "channels": 2, "name": "Director", "language": ""}]))))


def asked_without_a_film(**more):
    with patch(f"{__name__}.handed_in", return_value=[1, 2, 3]), patch("os.path.getsize", return_value=1000):
        return asked("nowhere", **more)


class TestTheBoxes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "growing.mp4"

    def _read(self, *pieces):
        growing, got = boxes.Growing(self.path), []
        self.assertEqual(list(growing.more()), [], "it isn't there yet")
        with open(self.path, "wb", buffering=0) as file:
            for piece in pieces:
                file.write(piece)
                got.append(list(growing.more()))
        growing.close()
        return growing, got

    def test_only_what_is_whole_is_told_however_it_comes(self):
        head = standin.head()
        one, two = standin.fragment(10, 12, b"first", late=3000), standin.fragment(12, 14.5, b"second")
        growing, got = self._read(head[:30], head[30:] + one[:50], one[50:-1], one[-1:] + two)
        self.assertEqual(growing.head, head)
        self.assertEqual([len(g) for g in got], [0, 0, 0, 2])
        first, second = got[-1]
        self.assertEqual((first.start, first.at, first.size), (10, len(head), len(one)))
        self.assertEqual((second.start, second.at, second.size), (12, len(head) + len(one), len(two)))
        self.assertAlmostEqual(second.end, 14.5, 3)

    def test_a_picture_that_is_due_later_than_it_is_read_begins_then(self):
        """Pictures aren't kept in the order they are shown."""
        _, got = self._read(standin.head() + standin.fragment(10, 12, b"x", late=7500))
        self.assertEqual(got[0][0].start, 10)

    def test_what_no_ffmpeg_writes(self):
        good = standin.head()
        for bad in (b"\0\0\0\3moof" + bytes(20), good + standin.box(b"moof", bytes(30)), standin.box(b"moov", bytes(30)),
                    good + standin.box(b"moof", standin.box(b"traf", b"\0\0\xff\xfftrun"))):
            with self.subTest(bad[-30:]), self.assertRaises(boxes.NotAFilm):
                self._read(bad)
            self.path.unlink()

    def test_its_picture_as_a_browser_is_asked_for_it(self):
        for kind, its, said in ((b"avc1", standin.box(b"avcC", standin.AVC), "avc1.64001F"), (b"hvc1", standin.box(b"hvcC", standin.HEVC), "hvc1.2.4.L153.B0"),
                                (b"av01", standin.box(b"av1C", standin.AV1), "av01.0.08M.10"), (b"vp09", standin.box(b"vpcC", standin.VP9), "vp09.02.41.10")):
            self.assertEqual(boxes.picture(standin.head(kind, its, 1920, 816)), (said, 1920, 816))
        with self.assertRaises(boxes.NotAFilm):
            boxes.picture(standin.head(b"mp4v"))


class TestWhatFfmpegIsAsked(unittest.TestCase):
    def _all(self, one):
        """Each way of each lane, from the beginning and from elsewhere."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        sounds = [f"{kind}-{s.track}" for s in one.sounds for kind in ("wide", "two")]
        for ways in (cuts.as_it_is(one), cuts.sound(one, sounds), cuts.made(one, STARTS, True, Path(folder.name)), cuts.made(one, STARTS, False, Path(folder.name))):
            for way in ways:
                for k in (0, 3):
                    yield way.run(k, {name: f"{name}-1.mp4" for name in way.rungs})

    def test_a_piece_is_read_from_a_little_before(self):
        one = ordered(sounds=[], words=[])
        for source, seek in ((True, "10.995000"), (False, "7.995000")):
            with tempfile.TemporaryDirectory() as folder:
                for way in cuts.made(one, STARTS, source, Path(folder)):
                    said = way.run(3, {"large": "l", "small": "s"})
                    self.assertEqual(said[said.index("-ss") + 1], seek)
                    self.assertIn("[0:0]trim=start=12.995000,", said[said.index("-filter_complex") + 1])
                    self.assertNotIn("-ss", way.run(0, {"large": "l", "small": "s"}))
                    self.assertNotIn("trim", " ".join(way.run(0, {"large": "l", "small": "s"})))

    def test_nothing_of_the_files_own_is_in_a_command_nor_in_what_it_writes(self):
        one = ordered(sounds=[{"track": 1, "channels": 6, "name": "-y ../x", "language": "en"}], words=[])
        for command in self._all(one):
            self.assertNotIn("-y ../x", command)
            self.assertEqual(command[command.index("-i") + 1], "fd:", "it is handed in, and has no name")
            _, each = standin.outputs(command)
            for name, options in each:
                self.assertRegex(name, r"^[a-z]+(-\d+)?-1\.mp4$")
                self.assertEqual((options["-map_metadata"], options["-map_chapters"]), ("-1", "-1"), "or heads would differ")
                self.assertEqual((options["-output_ts_offset"], options["-avoid_negative_ts"]), ("10", "disabled"))

    def test_the_ways_to_cut(self):
        plain, dvd, bright = (ordered(picture={"track": 0, "codec": "hevc", "original": True, "bright": bright, "plain": plain})
                              for bright, plain in (("", True), ("", False), ("pq", True)))

        def how(one):
            return [("cuda" in c, c[c.index("-c:v") + 1], c[c.index("-filter_complex") + 1])
                    for way in cuts.made(one, STARTS, True, Path()) for c in [way.run(0, {"large": "l", "small": "s"})]]
        self.assertEqual([(card, by) for card, by, _ in how(plain)], [(True, "h264_nvenc"), (False, "h264_nvenc"), (False, "libx264")])
        self.assertEqual([(card, by) for card, by, _ in how(dvd)], [(False, "h264_nvenc"), (False, "libx264")])
        self.assertTrue(all("bwdif" in picture for *_, picture in how(dvd)))
        self.assertTrue(all("tonemap" in picture and "smpte2084" in picture for *_, picture in how(bright)))
        self.assertIn("hvc1", cuts.as_it_is(plain)[0].run(0, {"original": "o"}), "Apple's players take no other")
        self.assertFalse(any("tonemap" in picture for *_, picture in how(plain)))


class TestAFilm(Cutting):
    def test_all_of_it_is_cut_and_each_lane_begins_its_pieces_where_the_others_do(self):
        film = self.done(self.cut())
        self.fits(film)
        self.assertEqual([lane.lane for lane in film.lanes], ["original", "sound", "made"])
        self.assertEqual([rung.name for rung in film.lanes[1].rungs], ["wide-1", "two-1", "two-2"], "in five channels only what has them")
        self.assertEqual({lane._runs for lane in film.lanes}, {1})
        said = film.said()
        self.assertEqual((said["film"], said["key"], said["broken"]), (film.id, "1", []))
        self.assertEqual(said["done"], {"original": 1.0, "sound": 1.0, "made": 1.0})
        self.assertGreater(said["size"], 1000)
        self.assertEqual(said["needs"], 10**7, "what it was said to come to")
        self.assertIn(b"words of 0:3", film.words(3).read_bytes())

    def test_it_can_be_watched_while_it_is_cut(self):
        film = self.cut(slow={"original": 0.05}, lasts=120.0, keys=[k * 4 for k in range(30)])
        self.until(lambda: lists.master(film))
        self.assertFalse(film.lanes[0].finished)
        growing = lists.pieces(film, "original")
        self.assertNotIn("ENDLIST", growing)
        self.assertTrue(0 < film.said()["done"]["original"] < 1)
        self.fits(self.done(film), [k * 4 for k in range(30)], 120.0)
        whole = lists.pieces(film, "original")
        self.assertTrue(whole.startswith(growing), "what was said once stays so")
        self.assertTrue(whole.endswith("#EXT-X-ENDLIST\n"))

    def test_what_somebody_waits_for_is_made_next_and_the_gap_after(self):
        keys = [k * 5 for k in range(60)]
        film = self.cut(slow={"made": 0.1, "sound": 0.1}, lasts=300.0, keys=keys)
        made, sound = film.lanes[2], film.lanes[1]
        self.until(lambda: film.picture.whole and made.has(0) and sound.has(0))
        for lane, k in ((made, 57), (sound, 47)):
            lane.want(k)
            began = time.monotonic()
            self.until(lambda: lane.has(k))
            self.assertLess(time.monotonic() - began, filming.WAITING_S + 1, "all before it would be five seconds")
            self.assertFalse(lane.has(k - 5))
        self.fits(self.done(film), keys, 300.0)
        self.assertGreaterEqual(made._runs, 3)

    def test_one_that_is_near_is_waited_for(self):
        film = self.cut(slow={"made": 0.05}, lasts=100.0, keys=[k * 5 for k in range(20)])
        made = film.lanes[2]
        self.until(lambda: made.has(0) and film.picture.whole)
        with patch.object(filming, "TURN_S", 0):
            made.want(made._at + 3)
            self.done(film)
        self.assertEqual(made._runs, 1)

    def test_many_who_wait_are_served_in_turn_and_whoever_asks_for_more_waits_for_one_all_the_same(self):
        film = self.done(self.cut(lasts=300.0, keys=[k * 5 for k in range(60)]))
        lane, now = film.lanes[2], [100.0]
        with patch.object(filming.time, "monotonic", lambda: now[0]):
            for rung in lane.rungs:
                rung.pieces = {k: rung.pieces[k] for k in range(3)}
            lane.finished, lane._turn = False, None
            for who, k in (("a", 50), ("b", 30), ("a", 40), ("c", 999), ("b", 30)):
                lane.want(k, who)
            self.assertEqual(lane._waited_for(), 30, "one each, and who changes their mind goes to the end")
            self.assertEqual(lane._next(), 30)
            lane._at = 3
            self.assertFalse(lane._elsewhere(0), "a run has its turn")
            now[0] += filming.TURN_S
            self.assertTrue(lane._elsewhere(0))
            lane.gaps.add(30)
            self.assertEqual(lane._waited_for(), 40)
            now[0] += filming.WAITING_S
            self.assertIsNone(lane._waited_for(), "they have gone")
            lane.want(999)
            self.assertFalse(lane._elsewhere(0), "nobody gets what there won't be")
            self.assertTrue(lane.never(999))
            self.assertFalse(lane.never(20))
            lane.finished = True

    def test_one_viewer_goes_on_beside_a_crowd_that_jumps_about(self):
        """Each run has its turn, so all of it is cut in some multiple of the
        time, however many ask for whatever."""
        film = self.cut(slow={"made": 0.02}, lasts=1000.0, keys=[k * 5 for k in range(200)])
        made = film.lanes[2]
        self.until(lambda: made.begun() and film.picture.whole)
        with patch.object(filming, "TURN_S", 0.2):
            def crowd():
                for n in range(50):
                    made.want(n * 37 % 200, n)
                return made.finished
            self.until(crowd)
        self.assertLess(made._runs, 60)
        self.assertEqual(film.said()["broken"], [])

    def test_the_next_way_is_tried_where_one_comes_to_nothing(self):
        film = self.done(self.cut(ways={"made": 2, "original": 1, "sound": 1}))
        self.assertFalse(film.has_words, "they came with the original, and it had to go without")
        with self.assertRaises(KeyError):
            film.words(3)
        self.assertEqual([rung.name for rung in film.lanes[1].rungs], ["wide-1", "two-1"], "a track alone")
        self.fits(film)
        self.assertEqual(film.said()["broken"], [])

    def test_a_card_that_takes_one_picture_and_not_two_leaves_it_to_the_next_way(self):
        """The first of the two had begun, with a head of the card's own."""
        with self.assertLogs("cinema.film", "WARNING"):
            film = self.done(self.cut(refuses={"made": 2}))
        self.assertEqual(film.said()["broken"], [])
        self.fits(film)
        self.assertEqual({rung.head[rung.head.index(b"mvhd") + 103] for rung in film.lanes[2].rungs}, {2})

    def test_a_sound_nothing_can_be_read_of_costs_only_itself(self):
        sounds = [{"track": n, "channels": 2, "name": "x", "language": ""} for n in (1, 2, 4)]
        for bad, left in ((1, ["two-2", "two-4"]), (4, ["two-1", "two-2"])):
            film = self.done(self.films.cut(asked(self.film(unreadable=bad), key=str(bad), sounds=sounds)))
            self.assertEqual(([rung.name for rung in film.lanes[1].rungs], film.said()["broken"]), (left, []))
            self.assertEqual(lists.master(film).count("TYPE=AUDIO"), 2)
            self.assertTrue(film.lanes[1].never(0))

    def test_a_converter_that_cant_be_started_is_tried_again_and_then_given_up(self):
        no_program = self.folder / "none.exe"
        no_program.write_bytes(b"no program")
        no_program.chmod(0o700)
        self.films._converter = (str(no_program),)
        with patch.object(filming, "AGAIN_S", (0.01, 0.01)), self.assertLogs("cinema.film", "WARNING"):
            film = self.done(self.cut())
        self.assertEqual((film.has_words, film.said()["broken"], film.hopeless()), (False, ["original", "sound", "made"], True))
        os.rename(self.folder / "film.mkv", self.folder / "moved.mkv")
        (self.folder / "moved.mkv").unlink()                         # nobody has it open
        self.assertNotIn("m3u8", lists.master(film))
        # Asked for once more, it is begun afresh.
        self.films._converter = CONVERTER
        started = subprocess.Popen
        later = iter([OSError(5, "Access is denied")] * 4)

        def held_back(*args, **more):
            if refusal := next(later, None):
                raise refusal
            return started(*args, **more)
        with patch.object(filming, "AGAIN_S", (0.01,) * 5), patch.object(filming.subprocess, "Popen", held_back), \
                self.assertLogs("cinema.film", "WARNING") as logs:
            again = self.done(self.cut())
        self.assertIsNot(again, film)
        self.assertEqual(len(logs.output), 4)
        self.assertFalse(again.hopeless())
        self.fits(again)

    def test_a_film_whose_original_cant_be_sent_is_made_by_the_clock(self):
        with self.assertLogs("cinema.film", "WARNING"):
            film = self.done(self.cut(ways={"original": 9}))
        self.assertEqual((film.said()["broken"], film.said()["done"]["original"]), (["original"], 1.0))
        self.until(lambda: film.has_words)
        self.assertEqual(film.lanes[2].places.starts, [0, 6, 12, 18, 24])
        film.lanes = film.lanes[1:]
        self.fits(film, [0, 6, 12, 18, 24])

    def test_one_without_an_original_has_its_words_all_the_same(self):
        film = self.done(self.cut({"picture": {"track": 0, "codec": "mpeg2video", "original": False, "bright": "", "plain": False}}))
        self.assertEqual([lane.lane for lane in film.lanes], ["sound", "made"])
        self.fits(film, [0, 6, 12, 18, 24])
        self.assertIn(b"words of 0:3", film.words(3).read_bytes())
        self.assertNotIn("original", lists.master(film))

    def test_a_run_that_breaks_off_is_gone_on_from_and_one_that_always_does_is_told(self):
        again = self.folder / "again"
        with patch.object(filming, "AGAIN_S", (0.01,) * 4), self.assertLogs("cinema.film", "WARNING"):
            film = self.cut(fails={"made": 4, "sound": 0}, until={"made": str(again), "sound": str(again)})
            self.until(lambda: film.lanes[1].finished)
            self.done(film)
        self.fits(replace_lanes(film, "original", "made"))
        self.assertEqual(film.lanes[2]._runs, 3)
        self.assertEqual(film.said()["broken"], ["sound"])
        self.assertIsNotNone(lists.master(film), "it is a film without its sound")

    def test_an_original_that_breaks_off_is_all_there_is(self):
        with self.assertLogs("cinema.film", "WARNING"):
            film = self.done(self.cut(fails={"original": 5}))
        self.assertEqual(film.said()["broken"], ["original"])
        self.assertEqual(film.picture.starts, [0, 4.5, 9], "the piece it was at isn't whole")
        for name in ("large", "small"):
            pieces = film.rung(name)[1].pieces
            self.assertEqual(sorted(pieces), [0, 1, 2])
            said = pieces[2].file.read_bytes()[pieces[2].at:pieces[2].at + pieces[2].size]
            self.assertEqual(said.count(b"moof"), 1, "and not all the rest of the film in the last")
        self.assertTrue(lists.pieces(film, "original").endswith("#EXT-X-ENDLIST\n"))

    def test_a_recording_that_drops_out_goes_on_after_it(self):
        no_original = {"picture": {"track": 0, "codec": "mpeg2video", "original": False, "bright": "", "plain": False}}
        film = self.cut({**no_original, "lasts": 60.0}, lasts=60.0, gap=[19, 41], slow={"made": 0.05})
        made = film.lanes[1]
        self.until(made.begun)
        made.want(5)                                    # in the middle of it
        self.done(film)
        self.assertEqual((sorted(film.rung("large")[1].pieces), made.gaps, made.count(), film.said()["broken"]), ([0, 1, 2, 3, 7, 8, 9], {4, 5, 6}, 10, []))
        said = lists.pieces(film, "large")
        gap = "#EXTINF:6.000000,\n#EXT-X-GAP\n"
        self.assertIn(f"#EXTINF:6.000000,\nlarge/3.m4s\n{gap}large/4.m4s\n{gap}large/5.m4s\n{gap}large/6.m4s\n#EXTINF:6.000000,\nlarge/7.m4s\n", said)
        self.assertEqual((said.count("#EXT-X-GAP"), "TARGETDURATION:6\n" in said), (3, True))
        self.assertTrue(made.never(5))
        late = self.done(self.cut({**no_original, "key": "2"}, gap=[0, 11]))
        self.assertTrue(lists.pieces(late, "small").partition("#EXTINF:")[2].startswith(
            "6.000000,\n#EXT-X-GAP\nsmall/0.m4s\n#EXTINF:6.000000,\n#EXT-X-GAP\nsmall/1.m4s\n#EXTINF:6.000000,\nsmall/2.m4s\n"))
        self.assertIsNotNone(lists.master(late))

    def test_a_film_shorter_than_plex_says_has_an_end_all_the_same(self):
        film = self.done(self.cut(ends=21.0))
        self.assertEqual(film.picture.starts, STARTS[:5])
        sound = film.lanes[1]
        self.assertEqual(sound.count(), 4)
        self.assertEqual(lists.pieces(film, "two-1").count("#EXTINF"), 4)
        self.assertEqual(film.said()["broken"], ["original"], "the file breaks off, whatever ffmpeg made of that")
        self.assertFalse(film.lanes[0].broken, "it is all there is of it: cut afresh, it comes to the same")
        self.assertEqual(self.done(self.cut({"key": "2"}, ends=29.5)).said()["broken"], [], "its last picture was a little earlier")

    def test_a_converter_that_neither_writes_nor_ends_is_ended(self):
        with patch.object(filming, "STUCK_S", 3.0), self.assertLogs("cinema.film", "WARNING") as logs:
            film = self.done(self.cut(hangs={"made": 1}))
        self.assertIn("A run of the made has written nothing for 3 seconds", "".join(logs.output))
        self.fits(film)
        self.assertEqual(film.said()["broken"], [])
        # The last way there is has longer, and then there is no more to try.
        with patch.multiple(filming, STUCK_S=1.0, LAST_S=2.0), self.assertLogs("cinema.film", "WARNING") as logs:
            film = self.done(self.cut({"key": "2"}, hangs={"made": 99}))
        said = [seconds for seconds in (1, 2) for line in logs.output if f"has written nothing for {seconds} seconds" in line]
        self.assertEqual((said[0], said[-1], sorted(set(said))), (1, 2, [1, 2]))
        self.assertEqual(film.said()["broken"], ["made"])

    def test_what_comes_to_far_more_than_the_film_is_ended(self):
        with patch.object(filming, "_ROOM", 1_000_000), self.assertLogs("cinema.film", "ERROR") as logs:
            film = self.done(self.cut({"needs": 0}, swells={"made": 400_000}))
        self.assertIn("far more than the film", "".join(logs.output))
        self.assertEqual(film.said()["broken"], ["made"])
        self.assertLess(sum(one.stat().st_size for one in film.folder.iterdir()), 8_000_000)
        for command in (way.run(0, {"original": "o"}) for way in cuts.as_it_is(film.order)):
            limits = [int(command[i + 1]) for i, one in enumerate(command) if one == "-fs"]
            self.assertGreater(limits[0], film.order.size * 1.1)
            self.assertEqual(len(limits), command.count("-map"), "of what is copied, each")

    def test_an_original_no_player_knows_is_left_out_of_the_list(self):
        film = self.done(self.cut(unknown=True))
        said = lists.master(film)
        self.assertNotIn("original.m3u8", said)
        self.assertEqual((said.count("#EXT-X-STREAM-INF"), "large.m3u8" in said), (2, True))
        self.assertEqual(film.said()["broken"], ["original"])

    def test_one_that_isnt_wanted_leaves_nothing(self):
        film = self.cut(slow=dict.fromkeys(("original", "made", "sound"), 0.2), lasts=300.0, keys=range(0, 300, 5))
        self.until(lambda: all(lane.begun() for lane in film.lanes))
        self.assertTrue(film.folder.is_dir())
        self.films.drop(film.id).join(20)
        self.assertFalse(film.folder.exists())
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("cut-")])
        self.assertEqual(list(self.films), [])
        # The owner can do with the file what they like.
        (self.folder / "film.mkv").unlink()

    def test_its_owner_can_move_the_file_while_it_is_cut(self):
        film = self.cut(slow={"made": 0.05})
        os.rename(self.folder / "film.mkv", self.folder / "moved.mkv")
        self.fits(self.done(film))


def replace_lanes(film, *names):
    """The film, to be looked at by these lanes alone."""
    class _Seen:
        lanes = [lane for lane in film.lanes if lane.lane in names]
    return _Seen


class TestItsLists(Cutting):
    def test_what_there_is_to_choose_from(self):
        film = self.done(self.cut(codec="hevc", more={"picture": {"track": 0, "codec": "hevc", "original": True, "bright": "pq", "plain": True}}))
        self.assertEqual(lists.master(film).splitlines(), [
            "#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-INDEPENDENT-SEGMENTS", "#EXT-X-START:TIME-OFFSET=0",
            '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="two",NAME="English (1)",LANGUAGE="en",DEFAULT=YES,AUTOSELECT=YES,CHANNELS="2",URI="two-1.m3u8"',
            '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="two",NAME="English (2)",LANGUAGE="en",DEFAULT=NO,AUTOSELECT=YES,CHANNELS="2",URI="two-2.m3u8"',
            '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="wide",NAME="English (1)",LANGUAGE="en",DEFAULT=YES,AUTOSELECT=YES,CHANNELS="6",URI="wide-1.m3u8"',
            '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="wide",NAME="English (2)",LANGUAGE="en",DEFAULT=NO,AUTOSELECT=YES,CHANNELS="2",URI="two-2.m3u8"',
            '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="words",NAME="English",LANGUAGE="en",DEFAULT=NO,AUTOSELECT=NO,FORCED=NO,URI="words-3.m3u8"',
            *(line for name, kbps, codec, size, bright, sound in (
                ("original", film.order.size * 8 / 30_000, "hvc1.2.4.L153.B0", "1280x720", "PQ", "wide"),
                ("large", 8000, "avc1.64001F", "1280x720", "SDR", "two"), ("small", 3000, "avc1.64001F", "640x360", "SDR", "two"))
              for line in (f'#EXT-X-STREAM-INF:BANDWIDTH={round(kbps * 1500) + 384_000},AVERAGE-BANDWIDTH={round(kbps * 1000) + 192_000},'
                           f'CODECS="{codec},mp4a.40.2",RESOLUTION={size},VIDEO-RANGE={bright},AUDIO="{sound}",SUBTITLES="words"', f"{name}.m3u8"))])

    def test_a_rungs_pieces(self):
        film = self.done(self.cut())
        lines = lists.pieces(film, "small").splitlines()
        self.assertEqual(lines[:7], ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:15", "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:EVENT",
                                     "#EXT-X-START:TIME-OFFSET=0", '#EXT-X-MAP:URI="small/head.mp4"'])
        self.assertEqual(lines[7:11], ["#EXTINF:4.500000,", "small/0.m4s", "#EXTINF:4.500000,", "small/1.m4s"])
        self.assertEqual((lines[-3:], len(lines)), (["#EXTINF:4.000000,", "small/5.m4s", "#EXT-X-ENDLIST"], 20))
        self.assertIn("TARGETDURATION:6\n", lists.pieces(film, "two-1"))
        for name in ("large", "original", "two-2"):
            self.assertIn(f'URI="{name}/head.mp4"', lists.pieces(film, name))
        with self.assertRaises(KeyError):
            lists.pieces(film, "wide-2")

    def test_subtitles_are_on_the_films_clock(self):
        film = self.done(self.cut())
        self.assertIn("\nwords-3.vtt\n", lists.words(film, 3))
        said = lists.on_our_clock(film.words(3).read_bytes()).decode()
        self.assertTrue(said.startswith("WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:900000\n\n00:01.000 --> "), said)

    def test_one_with_neither_sound_nor_words(self):
        film = self.done(self.cut({"sounds": [], "words": [], "made": []}))
        self.assertEqual([line for line in lists.master(film).splitlines() if "MEDIA" in line or "AUDIO" in line or "SUBTITLES" in line], [])
        self.assertNotIn("mp4a", lists.master(film))


class TestTheFilms(Cutting):
    def _no(self, why, more=None, path=None):
        said = {**asked(path or self.film()), **(more or {})}
        with self.assertRaises(No) as no:
            self.films.cut(said)
        self.assertIn(why, str(no.exception))
        self.assertEqual(set(os.listdir(self.folder / "cut")), {f.folder.name for f in self.films})

    def test_the_same_film_is_cut_once(self):
        film = self.cut()
        self.assertIs(self.cut(), film)
        path = self.folder / "film.mkv"
        sounds = asked(path)["sounds"]
        self.assertIs(self.films.cut(asked(path, sounds=sounds[::-1])), film, "another sound was chosen in Plex")
        self.assertIsNot(self.films.cut(asked(path, key="2")), film)
        with self.assertRaises(No) as no:
            self.films.cut(asked(path, made=[]), [None, film])
        self.assertIn("cut in another way", str(no.exception))
        self.assertIn(film, list(self.films))
        with patch.object(self.films, "space", return_value=5), self.assertRaises(No):
            self.films.cut(asked(path, made=[]))
        self.assertIn(film, list(self.films), "it stays where the other has no room")
        other = self.films.cut(asked(path, made=[]))
        self.assertNotIn(film, list(self.films), "no room showed it")
        self.assertEqual((other.order.key, len(list(self.films))), ("1", 2))

    def test_what_was_left_by_one_that_never_came_to_its_end_is_deleted(self):
        there = self.folder / "cut"
        (there / "film-0011").mkdir()
        (there / "film-0011" / "large-1.mp4").write_bytes(b"x")
        (there / "something").write_bytes(b"x")
        with self.assertLogs("cinema.films", "INFO"):
            self.films.clear_left()
        self.assertEqual(os.listdir(there), ["something"])

    def test_what_isnt_cut(self):
        path = self.film()
        self._no("isn't the film it says", {"size": 5})
        self._no("isn't handed in", {"handles": [1]})
        for handles in (None, [1, 2, "3"], [1, 2, True], [0, 0, 0], [-1, 1, 1]):
            films._shut(films._opened(handed_in(path)))
            with self.assertRaises(No):
                self.films.cut({**asked_without_a_film(), "handles": handles})
        read, write = os.pipe()
        self.addCleanup(os.close, write)
        with self.assertRaises(No):
            films_of_a_pipe = [os.dup(read) for _ in range(3)]
            with patch.object(films, "_opened", return_value=films_of_a_pipe):
                self.films.cut({**asked_without_a_film(), "size": 0 + 1})
        os.close(read)
        for one in films_of_a_pipe:
            with self.assertRaises(OSError):
                os.fstat(one)
        with patch.object(films, "SPARE", 10**18):
            self._no("room for it on the disk")
        self.films._converter = (str(self.folder / "none.exe"),)
        self._no("no converter")

    @unittest.skipUnless(os.name == "nt", "handles are Windows'")
    def test_a_handle_that_is_none(self):
        with self.assertRaises(No) as no:
            self.films.cut({**asked_without_a_film(), "handles": [0x7FFFFFF0, 0x7FFFFFF4, 0x7FFFFFF8]})
        self.assertIn("isn't open", str(no.exception))

    def test_four_at_most_and_room_for_what_is_under_way(self):
        path = self.film(slow=dict.fromkeys(("original", "made", "sound"), 0.3))
        before = self.films.space()
        for key in "1234":
            self.films.cut(asked(path, key=key, needs=10**9))
        self.assertLess(self.films.space(), before - 3 * 10**9, "what they still want is theirs")
        self._no("4 films already", {"key": "5"})

    def test_one_nobody_watches_goes_after_three_days(self):
        now = [1_000_000.0]
        self.films._clock = lambda: now[0]
        self.assertIsNone(self.films.left())
        shown, not_shown = (self.films.cut(asked(self.film(), key=key)) for key in "12")
        self.assertEqual(self.films.left(), 3600, "the PC's clock may be set")
        now[0] += films.UNUSED - 10
        self.films.run_out([shown, None])
        self.assertEqual((set(self.films), self.films.left()), ({shown, not_shown}, 10))
        now[0] += 10
        self.films.run_out([shown])
        self.assertEqual(list(self.films), [shown])
        with self.assertRaises(No):
            self.films.of(not_shown.id)
        for odd in (None, [], "x"):
            with self.assertRaises(No):
                self.films.of(odd)


@unittest.skipUnless(os.environ.get("FRITZ_TRY_FFMPEG"), "FRITZ_TRY_FFMPEG names no ffmpeg")
class TestWithTheRealOne(Cutting):
    def test_a_small_film(self):
        """Two sounds, key pictures wherever they fall, and pictures kept in
        another order than they are shown."""
        ffmpeg, path = os.environ["FRITZ_TRY_FFMPEG"], self.folder / "small.mkv"
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=60", "-f", "lavfi", "-i", "sine=duration=60",
                        "-map", "0", "-map", "1", "-map", "1", "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-force_key_frames",
                        "0,3,7.5,11,19,31,33,41.25,55", "-g", "1000", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac:a:0", "6", "-ac:a:1", "2", path], check=True)
        self.films._converter = (ffmpeg,)
        film = self.films.cut(asked(path, lasts=60.0, words=[], made=[{"name": "small", "width": 320, "height": 240, "kbps": 500}]))
        self.until(lambda: film.picture.whole and film.lanes[2].has(0))
        film.lanes[2].want(5)
        self.done(film)
        self.assertEqual(film.said()["broken"], [])
        self.assertEqual([round(one, 3) for one in film.picture.starts], [0, 7.5, 19, 31, 41.25, 55])
        for lane in film.lanes:
            for rung in lane.rungs:
                self.assertEqual(sorted(rung.pieces), list(range(lane.count())), rung.name)
                scale = boxes._scale(rung.head)
                for k, piece in rung.pieces.items():
                    first, _ = boxes._times(piece.file.read_bytes()[piece.at:piece.at + piece.size])
                    self.assertAlmostEqual(first / scale - cuts.AHEAD, lane.places.starts[k], delta=0.002, msg=f"{rung.name} {k}")
        self.assertIn("RESOLUTION=320x180", lists.master(film))


if __name__ == "__main__":
    unittest.main()
