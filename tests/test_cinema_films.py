"""cinema_films: a film made ready, and an evening with it (plan 29, C24).
Against test_plex_client's Plex server and a cinema that is only a list."""
import sqlite3
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import cinema_films
import cinema_line
import film_offer
import plex_client
from cinema_films import NotNow, carries, described, far
from cinema_line import Away, Door, Film, Here, No, Now, Over, Room, Shut
from film_offer import NotOffered, offer
from test_discord_plex import HouseCase
from test_film_offer import PICTURE, SOUND, WORDS, film, title

GB = 10**9
ROOM, FILM = "ab" * 8, "cd" * 8


def here(**more) -> Here:
    return Here(**{"port": 5000, "word": "0f" * 32, "address": "https://cinema.test", "door": "shut", **more})


class ACinema:
    """In place of cinema_line.Cinema: what it was asked, and what there is."""

    def __init__(self):
        self.door = Door("4711", "https://cinema.test")
        self.rooms, self.films, self.asked, self.free = {}, {}, [], 500 * GB
        self.fails: dict[str, Exception] = {}
        self.done = {"original": 0.25, "sound": 1.0, "made": 0.1}

    def _once(self, what, *more):
        self.asked.append((what, *more))
        if what in self.fails:
            raise self.fails[what]

    def space(self):
        self._once("space")
        return self.free

    def how(self):
        self._once("how")
        return Now(list(self.rooms.values()), list(self.films.values()))

    def cut(self, key, path, what):
        self._once("cut", key, path, what)
        return self.films.setdefault(key, Film(FILM, key, 7 * GB, self.done))

    def drop(self, film):
        self._once("drop", film)
        self.films = {key: one for key, one in self.films.items() if one.id != film}
        return film

    def open(self, title, people, hosts, until, film=None, poster=None):
        self._once("open", title, list(people), list(hosts), film, poster)
        self.rooms[ROOM] = Room(ROOM, f"/{'w' * 43}/", until, 0, 0, film)
        return self.rooms[ROOM]

    def name(self, room, people, hosts):
        self._once("name", room, list(people), list(hosts))
        if room not in self.rooms:
            raise No("there is no such evening")
        return self.rooms[room]

    def has(self, room):
        return room in self.rooms

    def end(self, room, keep=False):
        self._once("end", room, keep)
        was = self.rooms.pop(room, None)
        if was is None:
            raise No("there is no such evening")
        over = Over(room, "ended", was.came, was.served)
        if cinema_line.heard:
            cinema_line.heard(over)
        return over


class CinemaCase(HouseCase):
    """A cinema the desktop app has told him of, and a film it can show."""

    def setUp(self):
        super().setUp()
        self.beside(here())
        self.offered = offer(title())
        for target, name, value in (
                (film_offer, "offer", lambda one: self.offered), (film_offer, "within", lambda path, folders: self.within(path, folders)),
                (cinema_films, "_names", {}), (cinema_line, "heard", None), (cinema_line, "looked", None), (cinema_line, "POSSIBLE", True)):
            patched = patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def within(self, path, folders):
        self.assertEqual((path, folders), ("C:\\Films\\one.mkv", ["C:\\Films"]), "the folders of the library it is in")
        return path

    def beside(self, said: Here | None, there: ACinema | None = None) -> None:
        self.cinema = there or ACinema() if said and said.port else None
        for name, value in (("_here", said), ("_made", self.cinema)):
            patched = patch.object(cinema_line, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def no(self, words: str, call, *args) -> str:
        with self.assertRaises(NotNow) as caught:
            call(*args)
        self.assertIn(words, str(caught.exception))
        return str(caught.exception)


class TestWhatItOffers(unittest.TestCase):
    def test_in_words(self):
        for picture, says in (
                ({}, "It shows the film's own picture, 1080p at 10 Mbps, and 720p to whoever can't have that. It takes 1.6 GB of the disk."),
                (dict(codec="hevc", width=3840, height=1600, kbps=60_000, bright="pq"),
                 "It shows the film's own picture, 4K in HDR at 60 Mbps, and 1080p and 720p to whoever can't have that."),
                (dict(kbps=3500), "It shows the film's own picture, 1080p at 4 Mbps. It takes"),
                (dict(interlaced=True), "It shows 1080p and 720p, made from the film. ")):
            with self.subTest(picture):
                self.assertIn(says, described(offer(title(film(replace(PICTURE, **picture), SOUND, WORDS)))))

    def test_what_the_line_carries(self):
        big = offer(title(film(replace(PICTURE, codec="hevc", width=3840, height=1600, kbps=60_000), SOUND)))
        for line, says in ((None, "Each who sees the film's own picture takes 75 Mbps of your line."),
                           (460, "Your line carries the film's own picture to 6 at once; whoever is beyond that sees a smaller one."),
                           (2000, "Your line carries the film's own picture to 26 at once."),
                           (40, "Your line can't carry the film's own picture even to one: they see a smaller one.")):
            self.assertEqual(carries(big, line), says)
        self.assertEqual(carries(offer(title(film(replace(PICTURE, interlaced=True), SOUND))), 460), "", "there is none")
        self.assertEqual(carries(offer(title(film(replace(PICTURE, kbps=None), SOUND))), 460), "", "Plex doesn't say")

    def test_how_far_it_is(self):
        one = Film(FILM, "1", 1, {"original": 0.255, "sound": 1.0, "made": 0.1}, frozenset({"made"}))
        self.assertEqual(far(one, offer(title())), "the film's own picture at 25 %, the sound is ready, 720p is broken off")
        self.assertEqual(cinema_films.how_far(one), 0.1)

    def test_sizes(self):
        self.assertEqual([cinema_films.gb(size) for size in (1.18e9, 9.94e9, 9.96e9, 61.4e9)], ["1.2 GB", "9.9 GB", "10 GB", "61 GB"])


class TestGettingItReady(CinemaCase):
    def setUp(self):
        super().setUp()
        self.ready()

    def test_it_is_cut(self):
        self.assertIsNone(cinema_films.looked("1").film)
        got = cinema_films.ready("1")
        self.assertEqual((got.title.name, got.film.key), ("Sintel", "1"))
        self.assertEqual(self.cinema.asked[-1], ("cut", "1", "C:\\Films\\one.mkv", self.offered.asked()))
        self.assertEqual(cinema_films.looked("1").film, got.film)

    def test_not_what_he_may_not_show(self):
        self.no(plex_client.NotFound.words, cinema_films.ready, "5")
        self.assertEqual(self.cinema.asked, [])

    def test_only_a_file_in_its_own_library(self):
        with patch.object(self, "within", side_effect=NotOffered("It lies outside.")):
            self.no("It lies outside.", cinema_films.ready, "1")
        self.assertEqual(self.cinema.asked, [], "and it isn't handed in")

    def test_while_there_is_room(self):
        self.cinema.free = GB
        self.no("The film wants 1.6 GB of the disk, and there are 1.0 GB to spare.", cinema_films.ready, "1")
        self.cinema.films["1"] = Film(FILM, "1", 7 * GB, self.cinema.done)
        self.assertTrue(cinema_films.ready("1").film, "it had its room as it was begun")

    def test_within_what_his_owner_gives_it(self):
        there = self.cinema
        there.films["9"] = Film("ef" * 8, "9", 9 * GB, there.done)
        self.beside(here(disk=10), there)
        self.no("wants 1.6 GB of the disk. The cinema may use 10 GB, by Settings › Plex, and 9.0 GB of that are taken, or will be.", cinema_films.ready, "1")
        self.beside(here(disk=11), there)
        self.assertTrue(cinema_films.ready("1").film)

    def test_one_that_is_being_cut_counts_in_full(self):
        there = self.cinema
        self.beside(here(disk=10), there)
        there.films["9"] = Film("ef" * 8, "9", GB, there.done, needs=9 * GB)
        self.no("and 9.0 GB of that are taken, or will be.", cinema_films.ready, "1")
        there.films["9"] = Film("ef" * 8, "9", 8 * GB, dict.fromkeys(there.done, 1.0), needs=9 * GB)
        self.assertTrue(cinema_films.ready("1").film, "one that is done takes what it takes")

    def test_why_there_can_be_none(self):
        for said, says in ((None, cinema_films.NOT_TOLD), (here(port=0, word="", wants="It is switched off."), "It is switched off."),
                           (here(wants="It has no name."), "It has no name."), (here(port=0, word=""), cinema_films.NO_ANSWER)):
            self.beside(said)
            self.assertEqual(cinema_films.why_not(), says)
            self.no(says, cinema_films.ready, "1")
        self.beside(here())
        self.assertEqual(cinema_films.why_not(), "")

    def test_what_goes_wrong_is_said(self):
        for what, wrong, says in (("cut", OSError("C:\\secret"), cinema_films.NO_FILE), ("how", Away("x"), cinema_films.NO_ANSWER),
                                  ("cut", No("too many"), cinema_films.WONT)):
            self.cinema.fails = {what: wrong}
            self.assertEqual(self.no("", cinema_films.ready, "1"), says)
        self.cinema.fails, self.house.up = {}, False
        self.no("isn't answering", cinema_films.ready, "1")

    def test_an_evening(self):
        room, link = cinema_films.opened("1", [1, 2], [1], b"\xff\xd8")
        self.assertEqual(link, f"https://cinema.test/{'w' * 43}/")
        self.assertEqual(self.cinema.asked[-1], ("open", "Sintel (2010)", [1, 2], [1], FILM, b"\xff\xd8"))
        self.assertAlmostEqual(room.until, time.time() + 6 * 60 * 60, delta=30)
        self.cinema.door = None
        self.no(cinema_films.NOT_ON_DISCORD, cinema_films.opened, "1", [1], [1], None)

    def test_what_a_film_is_called(self):
        self.assertEqual(cinema_films.name("2"), "Sin City (2005)")
        self.house.up = False
        self.assertEqual((cinema_films.name("2"), cinema_films.name("1")), ("Sin City (2005)", cinema_films.A_FILM))


class TestTheDoor(unittest.TestCase):
    """cinema_line.opens: until the desktop app says that it is open."""

    def setUp(self):
        for name, value in (("_here", None), ("_made", None), ("_app", ""), ("_FAILING_S", 0.1), ("_SETTLES_S", 0.0)):
            patched = patch.object(cinema_line, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        look = patch.object(cinema_line, "_look")
        look.start()
        self.addCleanup(look.stop)

    def opens(self, *more):
        """For an evening that is on."""
        cinema_line.cinema()._rooms[ROOM] = time.time() + 60
        return cinema_line.opens(ROOM, *more)

    def test_open(self):
        cinema_line.told(here(door="open"))
        self.assertTrue(self.opens(0.1))

    def test_it_opens_meanwhile(self):
        import threading
        cinema_line.told(here(door="shut"))
        for after, door in ((0.03, "opening"), (0.06, "failed"), (0.09, "opening"), (0.15, "open")):
            threading.Timer(after, cinema_line.told, [here(door=door)]).start()
        self.assertTrue(self.opens(10))
        self.assertEqual(cinema_line.here().door, "open")

    def test_one_that_was_open_for_another_evening(self):
        """The desktop app begins it anew for this one."""
        import threading
        cinema_line.told(here(door="open"))
        with patch.object(cinema_line, "_SETTLES_S", 0.3):
            for after, door in ((0.05, "opening"), (0.6, "failed")):
                threading.Timer(after, cinema_line.told, [here(door=door, why="It broke off.")]).start()
            with self.assertRaisesRegex(Shut, "It broke off."):
                self.opens(10)
            cinema_line.told(here(door="open"))
            began = time.monotonic()
            self.assertTrue(self.opens(10))
        self.assertLess(time.monotonic() - began, 5)

    def test_an_evening_that_is_over_or_given_up(self):
        import threading
        cinema_line.told(here(door="opening"))
        with patch.object(cinema_line, "_LOOKS_S", 0.02):
            threading.Timer(0.05, cinema_line.cinema()._rooms.clear).start()
            self.assertFalse(self.opens(30))
            given_up = threading.Event()
            threading.Timer(0.05, given_up.set).start()
            self.assertFalse(self.opens(30, lambda: not given_up.is_set()))

    def test_it_never_does(self):
        cinema_line.told(here(door="opening", why="No certificate."))
        with self.assertRaisesRegex(Shut, "No certificate."):
            self.opens(0.05)
        cinema_line.told(here(door="failed", why="The port is taken."))
        began = time.monotonic()
        with self.assertRaisesRegex(Shut, "The port is taken."):
            self.opens(30)
        self.assertLess(time.monotonic() - began, 5, "one that failed for a while isn't waited for")

    def test_it_is_gone(self):
        for said in (None, here(port=0, word="")):
            cinema_line.told(said)
            with self.assertRaises(Away):
                cinema_line.opens(ROOM, 1)


class TestThePeople(HouseCase):
    def test_an_evening_forgets_them(self):
        import film_nights
        from film_nights import Evening, Last
        film_nights.on(Evening(9, 8, 7, False, "1", "Sintel", ROOM, 99, 1, (1001, 1002)))
        self.assertEqual((film_nights.export("discord-1001"), film_nights.export("discord-1"), film_nights.export("discord-3")), ([9], [9], []))
        self.assertTrue(film_nights.forget("discord-1001"))
        self.assertTrue(film_nights.forget("discord-1"))
        self.assertFalse(film_nights.forget("discord-3"))
        [one] = film_nights.evenings()
        self.assertEqual((one.host, one.people), (0, (1002,)))
        with self.assertRaises(sqlite3.IntegrityError):
            film_nights.on(one._replace(room="ef" * 8))
        self.assertTrue(film_nights.posted(one._replace(people=(1001, 1002), thread=3, post=4)))
        self.assertEqual(film_nights.evenings(), [one._replace(thread=3, post=4)], "who was forgotten meanwhile stays so")
        film_nights.changed(one._replace(people=(5,), everybody=True, thread=9, post=9))
        self.assertEqual(film_nights.evenings(), [one._replace(people=(5,), everybody=True, thread=3, post=4)])
        self.assertIsNone(film_nights.last())
        self.assertEqual(film_nights.off(ROOM, Last(100, 3, 99)).thread, 3)
        self.assertIsNone(film_nights.off(ROOM, Last(200, None, None)), "it is closed once")
        self.assertFalse(film_nights.posted(one))
        self.assertEqual((film_nights.evenings(), film_nights.last()), ([], Last(100, 3, 99)))
        film_nights.unsaid(one._replace(host=1, people=(5,)))
        self.assertEqual(film_nights.still_unsaid(), [one._replace(host=0, people=())], "nobody's number is kept")
        film_nights.now_said(ROOM)
        self.assertEqual(film_nights.still_unsaid(), [])


if __name__ == "__main__":
    unittest.main()
