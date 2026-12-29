"""cinema/: plans/29-plex-watch-together.md, C18. The program on its own, over
real sockets of this PC's: nobody without the word is answered at either door,
nothing of the brain's is in it, and an evening ends when it should."""
import ast
import asyncio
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

from cinema import SPEAKS, page, rooms, talk
from cinema import __main__ as program

REPO = Path(__file__).resolve().parent.parent
WORD = "w" * 64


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
        return self.rooms.open(title, list(people), list(hosts), self.clock.now + 60 if until is None else until)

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
                self.rooms.open("Sintel", people, [], now + 60)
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
        room.came |= {"1", "2"}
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
        self.run_ = asyncio.create_task(program.run(WORD, *doors, self.stop, ready.set))
        await asyncio.wait_for(ready.wait(), 10)
        self.assertIsInstance(asyncio.get_running_loop(), program.LOOP)

    async def asyncTearDown(self):
        self.stop.set()
        await asyncio.wait_for(self.run_, 10)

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

    async def _open(self, reader, writer, seconds=60.0, title="Sintel"):
        said = await self._say(reader, writer, {"n": 1, "ask": "open", "title": title, "people": ["1", "2"], "hosts": ["1"],
                                                "until": time.time() + seconds})
        return said["yes"]


def _get(path, *headers, method="GET"):
    return "\r\n".join([f"{method} {path} HTTP/1.1", "Host: cinema.test", *headers, "", ""]).encode()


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
                     _get("/" + path), _get("/x" + path), _get("/", method="OPTIONS"), _get("*", method="OPTIONS"),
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
        self.assertEqual(welcome, {"speaks": SPEAKS, "rooms": [], "over": []})
        with self.assertLogs("cinema.talk", "INFO") as logs:
            yes = await self._open(reader, writer)
        self.assertEqual((yes["came"], yes["served"]), (0, 0))
        self.assertEqual(await self._say(reader, writer, {"n": 5, "ask": "how"}), {"n": 5, "yes": {"rooms": [yes]}})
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
            talk.Talk("short", rooms.Rooms())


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
        shared = {whose: d.share(its).hex() for whose, d in zip(("fritz", "page"), doors)}
        p.stdin.write(json.dumps({"word": WORD, "doors": shared}).encode() + b"\n")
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
