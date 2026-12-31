"""cinema/: plans/29-plex-watch-together.md, C18. The program on its own, over
real sockets of this PC's: nobody without the word is answered at either door,
nothing of the brain's is in it, and an evening ends when it should."""
import ast
import asyncio
import base64
import contextlib
import json
import math
import os
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import converter_standin as standin
from cinema import SPEAKS, films, page, rooms, talk
from cinema import __main__ as program
from cinema.clock import Clock
from test_cinema_film import CONVERTER, asked

REPO = Path(__file__).resolve().parent.parent
WORD = "w" * 64
DOOR = {"app": "4711", "address": "https://cinema.test"}


def hello(word=WORD, ago=0, **more):
    """Fritz's first line."""
    at, once = int(time.time()) - ago, secrets.token_hex(32)
    return {"speaks": SPEAKS, "at": at, "once": once, "proof": talk.proof(word.encode(), "fritz", at, once), **more}


class _Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class TestRooms(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.rooms = rooms.Rooms(self.clock)

    def _open(self, title="Sintel", people=("1", "2"), hosts=("1",), until=None):
        return self.rooms.open(title, list(people), list(hosts), self.clock.now + 60 if until is None else until, **DOOR)

    def test_a_room_is_behind_its_own_word_until_its_hour(self):
        a, b = self._open(), self._open("Another")
        self.assertNotEqual((a.id, a.word), (b.id, b.word))
        self.assertGreaterEqual(len(a.word), 43)                     # 32 bytes
        self.assertEqual(a.path, f"/{a.word}/")
        self.assertIs(self.rooms.behind(a.word), a)
        self.assertIs(self.rooms.behind(b.word), b)
        for guess in ("", a.id, a.word[:-1], a.word + "a", a.word.swapcase(), "\udc80"):
            self.assertIsNone(self.rooms.behind(guess), guess)
        self.clock.now += 60
        self.assertIsNone(self.rooms.behind(a.word), "its hour has come, though nobody has looked yet")
        self.assertEqual({o.room for o in self.rooms.run_out()}, {a.id, b.id})
        self.assertEqual((list(self.rooms), self.rooms.left()), ([], None))

    def test_a_poster_is_a_jpeg_or_none(self):
        def opened(poster):
            return self.rooms.open("Sintel", ["1"], [], self.clock.now + 60, **DOOR, poster=poster)

        room = opened(base64.b64encode(b"\xff\xd8\xffJPEG").decode())
        self.assertEqual((room.poster, opened(None).poster), (b"\xff\xd8\xffJPEG", b""))
        self.assertNotIn("JPEG", repr(room))
        for no in ("", "x", 5, base64.b64encode(b"<svg onload=x>").decode(), base64.b64encode(b"\xff\xd8\xff" + b"x" * 150_000).decode(), "\u0661"):
            with self.subTest(str(no)[:20]), self.assertRaises(rooms.No):
                opened(no)

    def test_the_word_the_film_and_the_people_are_in_no_repr(self):
        said = repr(self._open("Sintel", ["123456789"], []))
        for private in ("Sintel", "123456789", self.rooms.__iter__().__next__().word):
            self.assertNotIn(private, said)

    def test_what_makes_no_room(self):
        now = self.clock.now
        for what in (dict(title=""), dict(title="  "), dict(title="x" * 201), dict(title=None), dict(people=()),
                     dict(people=("1",) * 51), dict(people=("somebody",)), dict(people=(1,)), dict(people=("١",)), dict(people=("1" * 21,)),
                     dict(hosts=("3",)), dict(until=now), dict(until=now - 1), dict(until=now + 6 * 3600 + 1),
                     dict(until=math.nan), dict(until=math.inf), dict(until=True), dict(until="soon")):
            with self.subTest(**{k: str(v)[:20] for k, v in what.items()}), self.assertRaises(rooms.No):
                self._open(**what)
        for people in ("12", None, {"1": 1}):
            with self.assertRaises(rooms.No):
                self.rooms.open("Sintel", people, [], now + 60, **DOOR)
        self.assertEqual(list(self.rooms), [])
        self._open(until=now + 6 * 3600)

    def test_no_more_than_four_at_once(self):
        first = [self._open() for _ in range(rooms.MOST_ROOMS)][0]
        with self.assertRaises(rooms.No):
            self._open()
        self.rooms.end(first.id)
        self._open()

    def test_an_end_says_how_many_came(self):
        room = self._open()
        room.guests.came |= {"1", "2"}
        room.served = 5
        self.assertEqual(self.rooms.end(room.id), rooms.Over(room.id, "ended", 2, 5))
        for gone in (room.id, None, [], "x"):
            with self.assertRaises(rooms.No):
                self.rooms.end(gone)

    def test_it_sleeps_a_minute_at_most_and_not_at_all_past_an_hour(self):
        self._open(until=self.clock.now + 3600)
        self.assertEqual(self.rooms.left(), 60)
        self._open(until=self.clock.now + 5)
        self.assertEqual(self.rooms.left(), 5)
        self.clock.now += 100                                       # the PC slept
        self.assertEqual(self.rooms.left(), 0)

    def _watched(self):
        """One that has six hours, and whose only guest has just left the film."""
        room = self._open(until=self.clock.now + rooms.LONGEST)
        room.clock = Clock(7200.0, self.clock)
        room.guests.came.add("1")
        one = room.clock.follow("1", 8)
        room.clock.play()
        room.clock.leave(one)
        return room

    def _by(self, minutes):
        """Looked at every minute, as the cinema does."""
        over = []
        for _ in range(minutes):
            self.assertGreater(self.rooms.left(), 0)
            self.clock.now += 60
            over += self.rooms.run_out()
        return over

    def test_one_that_nobody_watches_any_more_is_over_before_its_hour(self):
        room, waits = self._watched(), self._open(until=self.clock.now + rooms.LONGEST)
        self.assertEqual((self._by(29), self.rooms.left()), ([], 60))
        self.clock.now += 50
        self.assertEqual((self.rooms.run_out(), self.rooms.left()), ([], 10))
        self.clock.now += 10
        self.assertEqual(self.rooms.left(), 0)
        self.assertEqual(self.rooms.run_out(), [rooms.Over(room.id, "left", 1, 0)])
        self.assertEqual((self._by(300), list(self.rooms)), ([], [waits]), "nobody has seen that one's film yet")
        self.assertEqual([one.why for one in self._by(30)], ["time"])

    def test_whoever_is_asked_late_has_time_to_come(self):
        room = self._watched()
        self._by(28)
        self.rooms.name(room.id, ["1", "2", "3"], ["1"])
        self.assertEqual(self._by(20), [])
        for same in (["1", "2", "3"], ["1", "3"]):            # Fritz says it again, or one of them is off it
            self.rooms.name(room.id, same, ["1"])
        self.assertEqual(self._by(9), [])
        self.assertEqual(self._by(1), [rooms.Over(room.id, "left", 1, 0)])

    def test_after_this_pc_slept_they_have_their_half_hour_anew(self):
        for first in (self.rooms.run_out, self.rooms.left):
            room = self._watched()
            self._by(20)
            self.clock.now += 2 * 3600
            self.assertIn(first(), ([], 60))
            self.assertEqual(self._by(29), [])
            self.assertEqual(self._by(1), [rooms.Over(room.id, "left", 1, 0)])


class _Running(unittest.IsolatedAsyncioTestCase):
    """The whole program but its box and its input, on the loop it runs on."""

    @classmethod
    def setUpClass(cls):
        if os.name == "nt":
            before = asyncio.get_event_loop_policy()
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            cls.addClassCleanup(asyncio.set_event_loop_policy, before)

    async def asyncSetUp(self):
        doors = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
        self.fritz, self.page = (d.getsockname()[1] for d in doors)
        self.stop, ready = asyncio.Event(), asyncio.Event()
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "cut").mkdir()
        self.films = films.Films(self.folder / "cut", CONVERTER)
        built = patch.object(page, "SITE", self._site())
        built.start()
        self.addCleanup(built.stop)
        self.run_ = asyncio.create_task(program.run(WORD, *doors, self.films, self.stop, ready.set))
        await asyncio.wait_for(ready.wait(), 10)
        self.assertIsInstance(asyncio.get_running_loop(), program.LOOP)

    async def asyncTearDown(self):
        self.stop.set()
        await asyncio.wait_for(self.run_, 10)

    def _site(self):
        """A page as `pnpm build:cinema` leaves one, which nothing here waits for."""
        site = self.folder / "site"
        site.mkdir()
        for name in ("watch.js", "look.css", "mark.svg", "space-mono.woff2", "licences.txt", "watch.js.map"):
            (site / name).write_bytes(f"/* {name} */".encode())
        return site

    async def _raw(self, port, said, more=b""):
        """Everything it answers to `said`, until it hangs up; None if it does
        so without a byte."""
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(said)
            answer = await asyncio.wait_for(reader.read(), 10)
        except ConnectionError:
            answer = b""
        finally:
            writer.close()
        return answer or None

    async def _line(self, first=None):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.fritz)
        self.addAsyncCleanup(self._closed, writer)
        welcome = await self._say(reader, writer, first or hello())
        return reader, writer, welcome

    @staticmethod
    async def _closed(writer):
        writer.close()

    @staticmethod
    async def _hear(reader):
        return json.loads(await asyncio.wait_for(reader.readline(), 10))

    async def _say(self, reader, writer, what):
        writer.write(json.dumps(what).encode() + b"\n")
        return await self._hear(reader)

    async def _open(self, reader, writer, seconds=60.0, title="Sintel", **more):
        said = await self._say(reader, writer, {"n": 1, "ask": "open", "title": title, "people": ["1", "2"], "hosts": ["1"],
                                                "until": time.time() + seconds, **DOOR, **more})
        return said["yes"]

    async def _cut(self, reader, writer, key="1", more=None, **goes):
        """A film of the stand-in's, on its way."""
        path = self.folder / "film.mkv"
        standin.film(path, **goes)
        with patch.object(films, "SPARE", 0):
            said = await self._say(reader, writer, {"n": 9, "ask": "cut", **asked(path, key=key, **(more or {}))})
        return said["yes"]


def _rooms_of(running):
    """The rooms of the program that runs in this task."""
    return running.get_coro().cr_frame.f_locals["rooms"]


def pass_for(room, person="1"):
    """What a browser sends along that this person has signed in with."""
    return f"Cookie: {page._pass(room)}={room.guests.let_in(person)}"


def _get(path, *headers, method="GET"):
    return "\r\n".join([f"{method} {path} HTTP/1.1", "Host: cinema.test", *headers, "", ""]).encode("latin-1")


class TestNobodyWithoutTheWord(_Running):
    async def test_not_a_byte_at_fritzs_door(self):
        used = hello()
        await self._line(used)
        for said in (b"\n", b"{}\n", b"[]\n", b"null\n", b"rubbish\n", b"\xff\xfe\n", b"[" * 60_000 + b"\n", b"x" * 70_000,
                     *(json.dumps(one).encode() + b"\n" for one in (
                         used, hello("x" * 64), hello(WORD[:-1]), hello(ago=60), hello(ago=-60), hello(proof=None), hello(proof="\udc80"),
                         hello(proof="0" * 64), hello(once="é" * 64), hello(once=[]), hello(at="now"), hello(at=True), hello(at=10**400),
                         {"word": WORD, "speaks": 1})),
                     b'{"ask": "how"}\n', _get("/"), _get(f"/?word={WORD}")):
            with self.subTest(said=said[:30]), self.assertNoLogs("cinema.talk", "INFO"):
                self.assertIsNone(await self._raw(self.fritz, said))

    async def test_one_who_says_nothing_is_hung_up_on(self):
        with patch.object(talk, "PATIENCE", 0.1):
            self.assertIsNone(await self._raw(self.fritz, b""))
            self.assertIsNone(await self._raw(self.fritz, b'{"word": "'))

    async def test_not_a_byte_at_the_pages_door(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]
        for said in (_get("/"), _get("/favicon.ico"), _get("/robots.txt"), _get("/" + "x" * 43 + "/"), _get(path[:-2] + "/"), _get(path[1:]),
                     _get("/" + path), _get("/x" + path), _get("/back"), _get("/back?state="), _get("/back?code=x&state=" + path[1:-2]),
                     _get(f"/back?code=x&state={path[1:-1]}.x&state={path[1:-1]}.x"), _get(f"/back?state={path[1:-1]}.x&x=" + "x" * 5000),
                     _get(f"/back/?state={path[1:-1]}.x"), _get("/", method="OPTIONS"), _get("*", method="OPTIONS"),
                     _get("/", "Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13", "Sec-WebSocket-Key: eA=="),
                     _get("/", "Expect: 100-continue", "Content-Length: 5", method="POST"),
                     _get("cinema.test:443", method="CONNECT"), _get("/", "x: " + "y" * 100_000),
                     b"rubbish\r\n\r\n", b"GET / HTTP/9.9\r\n\r\n", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03" + b"x" * 300 + b"\r\n\r\n",
                     json.dumps(hello()).encode() + b"\n\r\n\r\n"):
            with self.subTest(said=said[:60]):
                self.assertIsNone(await self._raw(self.page, said))

    async def test_one_who_asks_for_nothing_is_hung_up_on_at_the_page_too(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]
        with patch.object(page, "PATIENCE", 0.2):
            for said in (b"", b"GET / HT", _get("/")[:-2], _get(path)[:-2]):
                with self.subTest(said=said[-20:]):
                    self.assertIsNone(await self._raw(self.page, said))
            # Nor may one who was answered keep it with half a request more.
            answer = await self._raw(self.page, _get(path) + b"GET / HT")
            self.assertEqual(answer.count(b"HTTP/1.1"), 1)

    async def test_one_line_too_many_is_hung_up_on_and_the_rest_are_not(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]
        with patch.object(page, "MOST_LINES", 3), patch.object(talk, "MOST_STRANGERS", 3):
            for port, asks in ((self.page, _get(path)), (self.fritz, json.dumps(hello()).encode() + b"\n")):
                held = [await asyncio.open_connection("127.0.0.1", port) for _ in range(3)]
                await asyncio.sleep(0.05)
                self.assertIsNone(await self._raw(port, asks))
                held[0][1].write(asks)
                self.assertTrue(await asyncio.wait_for(held[0][0].read(10), 10))
                [w.close() for _, w in held]
                await asyncio.sleep(0.05)

    async def test_an_evenings_link_is_answered_while_it_lasts(self):
        reader, writer, _ = await self._line()
        yes = await self._open(reader, writer)
        said = await self._raw(self.page, _get(yes["path"], "Connection: close"))
        head, _, body = said.partition(b"\r\n\r\n")
        lines = head.decode().lower().split("\r\n")
        self.assertEqual(lines[0], "http/1.1 200 ok")
        self.assertIn("cache-control: no-store", lines)
        self.assertIn("connection: close", (await self._raw(self.page, _get(yes["path"]))).decode().lower().split("\r\n"), "a line is for one question")
        self.assertIn("referrer-policy: no-referrer", lines)
        self.assertIn("x-content-type-options: nosniff", lines)
        self.assertTrue(any(h.startswith("content-security-policy: default-src 'none'") for h in lines), lines)
        self.assertFalse([h for h in lines if h.startswith(("server:", "date:"))], "it says nothing of what it is")
        self.assertNotIn(b"Sintel", said, "nobody is told the film before they have shown who they are")
        self.assertTrue(body)
        self.assertEqual((await self._raw(self.page, _get(yes["path"], "Connection: close", method="HEAD")))[-4:], b"\r\n\r\n")
        self.assertIn(b" 404 ", (await self._raw(self.page, _get(yes["path"] + "nothing", "Connection: close"))).split(b"\r\n")[0])
        over = await self._say(reader, writer, {"n": 2, "ask": "end", "room": yes["room"]})
        self.assertEqual(over, {"n": 2, "yes": {"room": yes["room"], "why": "ended", "came": 0, "served": 0}})
        self.assertIsNone(await self._raw(self.page, _get(yes["path"])))


class TestTheTalk(_Running):
    async def test_a_room_is_opened_looked_at_and_ended(self):
        reader, writer, welcome = await self._line()
        self.assertRegex(welcome.pop("proof"), "^[0-9a-f]{64}$")
        self.assertEqual(welcome, {"speaks": SPEAKS, "pid": os.getpid(), "rooms": [], "films": [], "over": []})
        with self.assertLogs("cinema.talk", "INFO") as logs:
            yes = await self._open(reader, writer)
        self.assertEqual((yes["came"], yes["served"], yes["film"]), (0, 0, None))
        self.assertEqual(await self._say(reader, writer, {"n": 5, "ask": "how"}), {"n": 5, "yes": {"rooms": [yes], "films": []}})
        said = "\n".join(logs.output)
        for private in ("Sintel", yes["path"].strip("/"), WORD):
            self.assertNotIn(private, said)
        for no in ({"ask": "open"}, {"ask": "end", "room": "x"}, {"ask": "sing"}, {}):
            answer = await self._say(reader, writer, {"n": 6, **no})
            self.assertEqual((answer["n"], list(answer)), (6, ["n", "no"]))

    async def test_an_evening_ends_by_its_hour_and_he_is_told(self):
        reader, writer, _ = await self._line()
        yes = await self._open(reader, writer, seconds=0.3)
        self.assertEqual(await self._hear(reader), {"told": "over", "room": yes["room"], "why": "time", "came": 0, "served": 0})
        self.assertIsNone(await self._raw(self.page, _get(yes["path"])))

    async def test_one_that_ended_while_he_was_away_is_told_him_once(self):
        reader, writer, _ = await self._line()
        yes = await self._open(reader, writer, seconds=0.4)
        writer.close()
        await asyncio.sleep(0.8)
        again = (await self._line())[2]
        self.assertEqual(again["over"], [{"room": yes["room"], "why": "time", "came": 0, "served": 0}])
        self.assertEqual((await self._line())[2]["over"], [])

    async def test_a_new_line_takes_the_place_of_the_old_and_finds_the_rooms(self):
        reader, writer, _ = await self._line()
        yes = await self._open(reader, writer)
        after = await self._line()
        self.assertEqual(after[2]["rooms"], [yes])
        with self.assertRaises((ConnectionError, asyncio.IncompleteReadError)):
            if await asyncio.wait_for(reader.readline(), 10) == b"":
                raise ConnectionResetError
        self.assertEqual((await self._say(*after[:2], {"n": 1, "ask": "how"}))["yes"]["rooms"], [yes])

    async def test_what_is_no_line_of_json_ends_the_line_and_no_more(self):
        for said in (b"rubbish\n", b"[]\n", b"[" * 60_000 + b"\n", b"x" * 70_000 + b"\n"):
            reader, writer, _ = await self._line()
            writer.write(said)
            with self.subTest(said=said[:10]):
                try:
                    self.assertEqual(await asyncio.wait_for(reader.read(), 10), b"")
                except ConnectionError:
                    pass
        self.assertEqual((await self._line())[2]["rooms"], [])

    async def test_it_tells_him_what_ends_with_it(self):
        reader, writer, _ = await self._line()
        yes = await self._open(reader, writer)
        self.stop.set()
        self.assertEqual((await self._hear(reader))["why"], "stopping")
        self.assertEqual(await asyncio.wait_for(reader.read(), 10), b"")
        await asyncio.wait_for(self.run_, 10)
        with self.assertRaises(OSError):
            await self._raw(self.page, _get(yes["path"]))

    async def test_another_version_is_named_in_the_log(self):
        with self.assertLogs("cinema.talk", "WARNING"):
            self.assertEqual((await self._line(hello(speaks=SPEAKS + 1)))[2]["speaks"], SPEAKS)

    def test_a_short_word_keeps_nobody_out(self):
        with self.assertRaises(ValueError):
            talk.Talk("short", rooms.Rooms(), self.films)

    async def test_a_film_is_cut_shown_and_goes_with_its_last_evening(self):
        reader, writer, _ = await self._line()
        self.assertGreater((await self._say(reader, writer, {"n": 1, "ask": "space"}))["yes"]["bytes"], -1)
        with self.assertLogs("cinema", "INFO") as logs:
            film = await self._cut(reader, writer)
        self.assertEqual((film["key"], film["broken"], set(film["done"])), ("1", [], {"original", "sound", "made"}))
        one, two = [await self._open(reader, writer, film=film["film"]) for _ in range(2)]
        self.assertEqual(one["film"], film["film"])
        self.assertIn("a room shows", (await self._say(reader, writer, {"n": 2, "ask": "drop", "film": film["film"]}))["no"])
        for private in ("English", "film.mkv", str(self.folder)):
            self.assertNotIn(private, "\n".join(logs.output))
        await self._say(reader, writer, {"n": 3, "ask": "end", "room": one["room"]})
        self.assertEqual([f["film"] for f in (await self._say(reader, writer, {"n": 4, "ask": "how"}))["yes"]["films"]], [film["film"]])
        await self._say(reader, writer, {"n": 5, "ask": "end", "room": two["room"]})
        self.assertEqual((await self._say(reader, writer, {"n": 6, "ask": "how"}))["yes"], {"rooms": [], "films": []})
        again = await self._cut(reader, writer)
        self.assertNotEqual(again["film"], film["film"])
        self.assertEqual(await self._say(reader, writer, {"n": 7, "ask": "drop", "film": again["film"]}), {"n": 7, "yes": {"film": again["film"]}})
        for no in ({"ask": "drop", "film": again["film"]}, {"ask": "drop"}, {"ask": "cut"}, {"ask": "open", "film": "x"}):
            self.assertEqual(list(await self._say(reader, writer, {"n": 8, **no})), ["n", "no"])

    async def test_one_no_evening_shows_goes_after_its_days(self):
        with patch.object(films, "UNUSED", 0.5):
            reader, writer, _ = await self._line()
            film = await self._cut(reader, writer)
            for _ in range(200):
                there = (await self._say(reader, writer, {"n": 4, "ask": "how"}))["yes"]["films"]
                if not there:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(there, [], film)

    async def test_all_of_it_goes_with_the_cinema(self):
        reader, writer, _ = await self._line()
        slow = dict.fromkeys(("original", "sound", "made"), 0.2)
        await self._cut(reader, writer, slow=slow)
        self.stop.set()
        await asyncio.wait_for(self.run_, 20)
        self.assertEqual(list((self.folder / "cut").iterdir()), [])


class TestTheFilmsPage(_Running):
    """As a player asks for it."""

    async def _get(self, path, method="GET", person="1"):
        there = self.shown_in
        said = await self._raw(self.page, _get(path, "Connection: close", *([pass_for(there, person)] if person else []), method=method))
        head, _, body = (said or b"").partition(b"\r\n\r\n")
        lines = head.decode().lower().split("\r\n")
        return int(lines[0].split(" ")[1]), dict(line.split(": ", 1) for line in lines[1:]), body

    async def _shown(self, **goes):
        reader, writer, _ = await self._line()
        film = await self._cut(reader, writer, **goes)
        room = await self._open(reader, writer, film=film["film"])
        self.shown_in = _rooms_of(self.run_).of(room["room"])
        return reader, writer, room, room["path"] + "film/", next(iter(self.films))

    async def test_its_poster_for_those_who_are_in(self):
        reader, writer, _ = await self._line()
        with_one, without = [await self._open(reader, writer, **more) for more in ({"poster": base64.b64encode(b"\xff\xd8\xffJPEG").decode()}, {})]
        for room, there in ((with_one, True), (without, False)):
            self.shown_in = _rooms_of(self.run_).of(room["room"])
            _, _, page = await self._get(room["path"])
            self.assertEqual(f'data-poster="{room["path"]}poster.jpg"'.encode() in page, there)
            status, headers, picture = await self._get(room["path"] + "poster.jpg")
            self.assertEqual((status, picture == b"\xff\xd8\xffJPEG"), (200, True) if there else (404, False))
            if there:
                self.assertEqual((headers["content-type"], headers["cache-control"]), ("image/jpeg", "no-store"))
            self.assertNotEqual((await self._get(room["path"] + "poster.jpg", person=None))[0], 200, "a stranger sees no poster")

    async def test_all_a_player_asks_for(self):
        reader, writer, room, at, film = await self._shown()
        status, headers, master = await self._get(at + "master.m3u8")
        self.assertEqual((status, headers["content-type"], headers["cache-control"]), (200, "application/vnd.apple.mpegurl", "no-store"))
        named = [line for line in master.decode().splitlines() if line and not line.startswith("#")]
        self.assertEqual(named, ["original.m3u8", "large.m3u8", "small.m3u8"])
        served = 0
        for name, kind in (*((name, "video/mp4") for name in ("original", "large", "small")), ("wide-1", "audio/mp4"), ("two-2", "audio/mp4")):
            status, _, listed = await self._get(f"{at}{name}.m3u8")
            self.assertEqual(status, 200)
            status, headers, head = await self._get(f"{at}{name}/head.mp4")
            self.assertEqual((status, headers["content-type"], head[4:8]), (200, kind, b"ftyp"))
            for k in (0, 3):
                status, headers, piece = await self._get(f"{at}{name}/{k}.m4s")
                self.assertEqual((status, headers["content-type"], int(headers["content-length"])), (200, kind, len(piece)))
                self.assertIn(f"{name} from ".encode(), piece)
                self.assertIn(f"{name}/{k}.m4s", listed.decode() if name != "original" else (await self._get(f"{at}{name}.m3u8"))[2].decode())
                served += len(piece)
        self.assertEqual((await self._say(reader, writer, {"n": 2, "ask": "how"}))["yes"]["rooms"][0]["served"], served)
        self.assertEqual((await self._get(at + "words-3.m3u8"))[0], 200)
        status, headers, words = await self._get(at + "words-3.vtt")
        self.assertEqual((status, headers["content-type"]), (200, "text/vtt; charset=utf-8"))
        self.assertIn(b"words of 0:3", words)
        with patch.object(film, "words", return_value=self.folder / "gone"):
            self.assertEqual((await self._get(at + "words-3.vtt"))[0], 404)
        status, headers, nothing = await self._get(at + "small/0.m4s", "HEAD")
        self.assertEqual((status, nothing), (200, b""))
        self.assertGreater(int(headers["content-length"]), 0)
        for none in ("", "x", "small", "small/", "small/head.m4s", "small/00.m4s", "small/6.m4s", "small/99999.m4s", "small/-1.m4s", "wide-2/0.m4s", "wide-2.m3u8",
                     "words-1.vtt", "words-3.srt", "../film/small/0.m4s", "%2e%2e/x", "small-1.mp4", "small/0.m4s/", "large/0.m4s%00", "SMALL/0.m4s", "keys-0.txt"):
            with self.subTest(none):
                self.assertEqual((await self._get(at + none))[0], 404)
        self.assertEqual((await self._get(at + "small/0.m4s", "POST"))[0], 404)

    async def test_nobody_has_a_film_by_another_evenings_link(self):
        reader, writer, room, at, film = await self._shown()
        other = await self._open(reader, writer)
        self.assertEqual((await self._get(at + "master.m3u8"))[0], 200)
        self.assertEqual((await self._get(at + "master.m3u8", person=None))[0], 403)
        self.assertEqual((await self._get(other["path"] + "film/master.m3u8"))[0], 403)
        self.shown_in = _rooms_of(self.run_).of(other["room"])
        self.assertEqual((await self._get(other["path"] + "film/master.m3u8"))[0], 404)
        self.assertEqual((await self._get(at + "master.m3u8"))[0], 403)
        self.assertIsNone(await self._raw(self.page, _get(f"/{'x' * 43}/film/master.m3u8")))
        await self._say(reader, writer, {"n": 3, "ask": "end", "room": room["room"]})
        self.assertIsNone(await self._raw(self.page, _get(at + "master.m3u8")))

    async def test_what_isnt_cut_yet_is_made_next_and_waited_for_or_named_so(self):
        keys = list(range(0, 300, 5))
        reader, writer, room, at, film = await self._shown(lasts=300.0, keys=keys, slow={"made": 0.1, "sound": 0.1}, more={"lasts": 300.0})
        self.assertEqual((await self._get(at + "master.m3u8"))[0], 200)
        began = time.monotonic()
        status, _, piece = await self._get(at + "large/50.m4s")
        self.assertEqual(status, 200)
        self.assertIn(b"large from 250.00", piece)
        self.assertLess(time.monotonic() - began, 4, "all before it would be five seconds")
        with patch.object(page, "YET_S", 0.05):
            self.assertEqual((await self._get(at + "large/30.m4s"))[0], 503)
        self.assertEqual((await self._get(at + "large/30.m4s"))[0], 200)

    async def _one_who_stops(self, at, film):
        """Somebody who has taken a little of a large piece."""
        lane, rung = film.rung("small")
        while not lane.finished:
            await asyncio.sleep(0.02)
        big = film.folder / "big"
        big.write_bytes(b"x" * 30_000_000)
        rung.pieces[0] = type(rung.pieces[0])(big, 0, 30_000_000)
        answer, asks = await asyncio.open_connection("127.0.0.1", self.page)
        asks.write(_get(at + "small/0.m4s", pass_for(self.shown_in)))
        return answer, asks, len(await answer.read(100_000))

    async def test_whoever_takes_no_more_of_a_piece_is_hung_up_on(self):
        with patch.object(page, "STALLED_S", 0.3):
            _, _, room, at, film = await self._shown()
            _, asks, _ = await self._one_who_stops(at, film)
            self.addAsyncCleanup(self._closed, asks)
            there = self.shown_in.guests
            self.assertEqual(len(there.lines), 1)
            for _ in range(200):
                if not there.lines:
                    break
                await asyncio.sleep(0.02)
            self.assertFalse(there.lines)

    async def test_an_evening_that_ends_takes_its_film_in_the_middle_of_a_piece(self):
        reader, writer, room, at, film = await self._shown()
        answer, asks, got = await self._one_who_stops(at, film)
        # And one who never reads another byte.
        _, other, _ = await self._one_who_stops(at, film)
        self.addAsyncCleanup(self._closed, other)
        await self._say(reader, writer, {"n": 3, "ask": "end", "room": room["room"]})
        with contextlib.suppress(ConnectionError):
            while some := await asyncio.wait_for(answer.read(1_000_000), 10):
                got += len(some)
        asks.close()
        self.assertLess(got, 30_000_000)
        for _ in range(100):
            if not film.folder.exists():
                break
            await asyncio.sleep(0.05)
        self.assertFalse(film.folder.exists())


class TestTheProgram(unittest.TestCase):
    def test_nothing_of_the_brains_is_in_it(self):
        """One hole in the page mustn't be a way to all that Fritz knows and
        can do: it is on Python's own library and the web packages alone."""
        allowed = {"uvicorn"}
        for path in sorted((REPO / "cinema").rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [] if node.level else [node.module]
                else:
                    continue
                for name in names:
                    with self.subTest(file=path.name, name=name):
                        self.assertTrue(name.split(".")[0] in sys.stdlib_module_names | allowed)
        for path in REPO.glob("*.py"):
            self.assertNotIn("cinema", {a.name.split(".")[0] for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                                        if isinstance(n, ast.Import) for a in n.names}, path.name)

    def test_what_it_loads_has_none_of_his_modules(self):
        """As the desk runs it: by its file, with the brain's folder above it."""
        ask = ("import runpy, sys; runpy.run_path(sys.argv[1], run_name='looked at'); "
               "print('\\n'.join(sorted({m.split('.')[0] for m in sys.modules})))")
        said = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", ask, str(REPO / "cinema" / "__main__.py")],
                              capture_output=True, text=True, timeout=60, check=True, cwd=tempfile.gettempdir()).stdout.split()
        self.assertIn("cinema", said)
        self.assertEqual({p.stem for p in REPO.glob("*.py")} & set(said), set())

    def test_untold_it_says_so_and_stops(self):
        for told in (b"", b'{"word": '):
            done = subprocess.run([sys.executable, "-I", str(REPO / "cinema" / "__main__.py")], input=told, capture_output=True, timeout=60)
            self.assertEqual(done.returncode, 1)
            self.assertIn(b"the desk app starts it", done.stderr)

    @unittest.skipUnless(os.name == "nt", "a socket is handed on so by Windows alone")
    def test_it_runs_from_one_line_until_its_input_closes(self):
        doors = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
        ports = [d.getsockname()[1] for d in doors]
        p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(REPO / "cinema" / "__main__.py")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.kill)
        # A venv's python.exe starts another, which is the one that listens.
        its = _the_one_that_runs(p.pid)
        shared = {whose: d.share(its).hex() for whose, d in zip(("fritz", "page"), doors)} | {"side": None}
        p.stdin.write(json.dumps({"word": WORD, "doors": shared, "converter": "Z:\\none.exe"}).encode() + b"\n")
        p.stdin.flush()
        said = b""
        while program.READY.encode() not in said:
            piece = p.stdout.readline()
            self.assertTrue(piece, said)
            said += piece
        for door in doors:
            door.close()
        # Windows' usual loop closes a door for good after some of these.
        for port in ports * 60:
            many = []
            for _ in range(20):
                many.append(one := socket.socket())
                one.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
                one.setblocking(False)
                one.connect_ex(("127.0.0.1", port))
            time.sleep(0.001)
            for one in many:                        # reset, before most of them were let in
                one.close()
            time.sleep(0.01)
        with socket.create_connection(("127.0.0.1", ports[1]), 10) as page_:
            page_.sendall(_get("/"))
            with contextlib.suppress(ConnectionError):
                self.assertEqual(page_.recv(100), b"")
        with socket.create_connection(("127.0.0.1", ports[0]), 10) as line, line.makefile("rwb") as f:
            f.write(json.dumps(hello()).encode() + b"\n")
            f.flush()
            self.assertEqual(json.loads(f.readline())["rooms"], [])
        p.stdin.close()
        said += p.stdout.read()
        self.assertEqual(p.wait(30), 0, said)
        self.assertNotIn(WORD.encode(), said)


def _the_one_that_runs(pid):
    if sys.prefix == sys.base_prefix:
        return pid
    import psutil
    until = time.monotonic() + 30
    while time.monotonic() < until:
        # Windows may give it a console window's host for a child besides.
        if its := [c.pid for c in psutil.Process(pid).children() if c.name().lower().startswith("python")]:
            return its[0]
        time.sleep(0.02)
    raise AssertionError("the venv's python started nothing")


if __name__ == "__main__":
    unittest.main()
