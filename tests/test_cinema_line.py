"""cinema_line: Fritz's side of the talk (plans/29-plex-watch-together.md, C18),
with the cinema's own side of it at the other end, and with one that says what
no cinema does."""
import asyncio
import contextlib
import http.client
import json
import os
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlsplit

import cinema
import cinema_line
import converter_standin as standin
import discord_sign_in
from cinema import films, order, rooms, talk
from cinema.__main__ import LOOP, run
from cinema_line import SPEAKS, Away, Cinema, Door, Film, Here, Later, No, Now, Over, Unsure
from test_cinema_film import CONVERTER, asked_without_a_film

WORD = "w" * 64
NOTHING = Now([], [])
HERE = Door("4711", "https://cinema.test")


class _Beside:
    """The cinema, on a thread of this process; at the same port each time."""

    def __init__(self, folder):
        self.folder = Path(folder)
        with socket.create_server(("127.0.0.1", 0)) as free:
            self.port = free.getsockname()[1]
        self._thread = None

    def start(self):
        up = threading.Event()

        async def on():
            self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
            doors = socket.create_server(("127.0.0.1", self.port)), socket.create_server(("127.0.0.1", 0))
            self.page = doors[1].getsockname()[1]
            listens = asyncio.Event()
            running = asyncio.ensure_future(run(WORD, *doors, films.Films(self.folder, CONVERTER), self._stop, listens.set))
            while not listens.is_set() and not running.done():
                await asyncio.sleep(0.01)
            if not running.done():
                self.rooms = running.get_coro().cr_frame.f_locals["rooms"]
                up.set()                    # and not before: a test may ask for the rooms at once
            await running

        self._thread = threading.Thread(target=lambda: asyncio.run(on(), loop_factory=LOOP), daemon=True)
        self._thread.start()
        assert up.wait(10)

    def stop(self):
        if self._thread is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(10)
            assert not self._thread.is_alive()
            self._thread = None


class _Case(unittest.TestCase):
    def setUp(self):
        self.over: queue.Queue[Over] = queue.Queue()
        self.new: queue.Queue[bool] = queue.Queue()
        waits = patch.object(cinema_line, "AGAIN_S", (0.02,))
        waits.start()
        self.addCleanup(waits.stop)

    def _cinema(self, port, word=WORD):
        there = Cinema(("127.0.0.1", port), word, self.over.put, self._who, lambda: self.new.put(True))
        there.door = HERE
        self.addCleanup(self._let_go, there)
        return there

    def _who(self, door, code, secret):
        """In Discord's place."""
        raise AssertionError("nobody has signed in")

    @staticmethod
    def _let_go(there):
        with there._lock:
            there._rooms.clear()                                    # so that he calls no more
            there._unsure = 0.0
        if line := there._line:
            line.hang_up()

    def _told(self) -> Over:
        return self.over.get(timeout=10)

    def _until(self, so):
        until = time.monotonic() + 10
        while not so():
            self.assertLess(time.monotonic(), until, "it never came to that")
            time.sleep(0.01)


class TestWithTheCinema(_Case):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.beside = _Beside(self.folder)
        self.addCleanup(self.beside.stop)
        self.fritz = self._cinema(self.beside.port)

    def _open(self, seconds=60.0):
        return self.fritz.open("Sintel", [1, "2"], [1], time.time() + seconds)

    def test_he_hears_of_each_new_line_once(self):
        for _ in range(2):
            self.beside.start()
            self.fritz.how()
            self.fritz.how()
            self.assertTrue(self.new.get(timeout=10))
            self.assertTrue(self.new.empty())
            self.beside.stop()
            self._until(lambda: self.fritz._line is None)

    def test_an_end_that_didnt_reach_it(self):
        self.beside.start()
        self.fritz.how()
        self.beside.stop()
        self._until(lambda: self.fritz._line is None)
        with self.assertRaises(Away):
            self.fritz.end("ab" * 8)
        self.new.get(timeout=10)
        self.beside.start()
        self.assertTrue(self.new.get(timeout=10), "he calls by himself")

    def test_a_room_is_opened_looked_at_and_ended(self):
        self.beside.start()
        room = self._open()
        self.assertRegex(room.path, r"^/[\w-]{43}/$")
        self.assertNotIn(room.path, repr(room))
        self.assertEqual(self.fritz.how(), Now([room], []))
        self.assertEqual(self.fritz.end(room.id), Over(room.id, "ended", 0, 0))
        self.assertEqual(self._told(), Over(room.id, "ended", 0, 0))
        self.assertEqual(self.fritz.how(), NOTHING)
        with self.assertRaises(No) as no:
            self.fritz.end(room.id)
        self.assertIn("no such room", str(no.exception))
        self.assertTrue(self.over.empty(), "told once")

    def test_while_there_is_none_he_is_away_and_finds_it_once_there_is(self):
        with self.assertRaises(Away):
            self.fritz.how()
        self.beside.start()
        self.assertEqual(self.fritz.how(), NOTHING)
        self.beside.stop()
        self._until(lambda: self.fritz._line is None)
        with self.assertRaises(Away):
            self.fritz.how()
        self.beside.start()
        self.assertEqual(self.fritz.how(), NOTHING)

    def test_without_the_word_it_is_as_if_there_were_none(self):
        self.beside.start()
        with self.assertRaises(Away):
            self._cinema(self.beside.port, "x" * 64).how()

    def test_he_is_told_when_an_evening_ends_by_itself(self):
        self.beside.start()
        room = self._open(0.3)
        self.assertEqual(self._told(), Over(room.id, "time", 0, 0))

    def test_he_calls_again_while_a_room_is_open_and_finds_it(self):
        self.beside.start()
        room = self._open(2.0)
        broken = self.fritz._line
        broken.hang_up()
        self._until(lambda: self.fritz._line not in (None, broken))
        self.assertEqual(self.fritz.how(), Now([room], []))
        self.assertEqual(self._told(), Over(room.id, "time", 0, 0))

    def test_he_doesnt_call_again_when_nothing_is_open(self):
        self.beside.start()
        self.assertEqual(self.fritz.how(), NOTHING)
        with patch.object(cinema_line, "_wait", side_effect=AssertionError("he waited")) as waited:
            self.fritz._line.hang_up()
            self._until(lambda: self.fritz._line is None)
            self._until(lambda: not [t for t in threading.enumerate() if t.name == "cinema-line"])
        waited.assert_not_called()

    def test_one_that_stops_says_what_ends_with_it(self):
        self.beside.start()
        room = self._open()
        self.beside.stop()
        self.assertEqual(self._told(), Over(room.id, "stopping", 0, 0))

    def test_an_evening_the_cinema_lost_is_over_once_it_is_back(self):
        self.beside.start()
        lost = self._open()
        with patch("cinema.talk.Talk._tell"):                       # it was ended, and couldn't say so
            self.beside.stop()
        self.beside.start()
        self.assertEqual(self._told(), Over(lost.id, "lost"))
        self.assertEqual(self.fritz.how(), NOTHING)
        self.assertTrue(self.over.empty())

    def test_one_that_can_t_be_reached_is_called_until_its_hour(self):
        self.beside.start()
        lost = self._open(0.5)
        with patch.object(cinema_line, "_Line", side_effect=TimeoutError()) as calls, patch("cinema.talk.Talk._tell"):
            self.beside.stop()
            self.assertEqual(self._told(), Over(lost.id, "lost"))
        self.assertGreater(calls.call_count, cinema_line._REFUSED)

    def test_where_nobody_listens_any_more_it_is_gone(self):
        """The desktop app was ended, and couldn't say so. Its hour is far."""
        self.beside.start()
        lost, seen = self._open(3600), []
        real = cinema_line._Line

        def calls(address):
            try:
                return real(address)
            except OSError as e:
                seen.append(type(e))
                raise
        with patch.object(cinema_line, "_Line", calls), patch("cinema.talk.Talk._tell"):
            self.beside.stop()
            self.assertEqual(self._told(), Over(lost.id, "lost"))
        self.assertEqual(seen, [ConnectionRefusedError] * cinema_line._REFUSED)
        self.assertFalse(self.fritz.has(lost.id))

    def test_another_fritz_finds_the_rooms_and_hears_of_their_end(self):
        self.beside.start()
        room = self._open(1.0)
        self.fritz._rooms.clear()                                   # he is gone, and calls no more
        another = self._cinema(self.beside.port)
        self.assertEqual(another.how(), Now([room], []))
        self.assertEqual(self._told(), Over(room.id, "time", 0, 0))

    def test_many_at_once_each_have_their_own_answer(self):
        self.beside.start()
        got = []
        threads = [threading.Thread(target=lambda: got.append(self._open())) for _ in range(4)]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        self.assertEqual({r.id for r in self.fritz.how().rooms}, {r.id for r in got})
        self.assertEqual(len(got), 4)

    def _signs_in(self, room, code="a-code"):
        """As a browser does: what it is answered at the end, and with which cookies."""
        def get(path, cookie=""):
            there = http.client.HTTPConnection("127.0.0.1", self.beside.page, timeout=20)
            try:
                there.request("GET", path, headers={"Cookie": cookie} if cookie else {})
                answer = there.getresponse()
                answer.read()
                return answer
            finally:
                there.close()

        asked = get(room.path + "in")
        question = dict(parse_qsl(urlsplit(asked.headers["location"]).query))
        answer = get("/back?" + urlencode({"code": code, "state": question["state"]}), asked.headers["set-cookie"].partition(";")[0])
        status = 303 if answer.headers["location"] == room.path else get(answer.headers["location"]).status
        return status, answer.headers.get_all("set-cookie")

    def test_he_says_who_somebody_is_and_the_cinema_lets_them_in_or_not(self):
        self.beside.start()
        room, heard = self._open(), []

        def broken():
            return 1 / 0

        for says, status in ((lambda: "1", 303), (lambda: "9", 403), (lambda: None, 403), (broken, 503), (lambda: self._raise(Later("x")), 503)):
            self.fritz._who = lambda door, code, secret, says=says: (heard.append((door, code, len(secret))), says())[1]
            with self.subTest(status), self.assertLogs("cinema_line") if says is broken else contextlib.nullcontext():
                got, cookies = self._signs_in(room)
                self.assertEqual((got, len(cookies)), (status, 2 if status == 303 else 1))
        self.assertEqual(heard, [(HERE, "a-code", 43)] * 5)
        self.fritz.door = None
        self.assertEqual(self._signs_in(room)[0], 503)
        self.assertEqual(len(heard), 5, "without an address of its own nobody is asked")
        self.assertEqual(self.fritz.how().rooms[0].came, 1)
        self.assertEqual(self.fritz._signing_in, 0)

    @staticmethod
    def _raise(e):
        raise e

    def test_another_list_for_an_evening(self):
        self.beside.start()
        room = self._open()
        self.assertEqual(self.fritz.name(room.id, [3, "1"], [3]), room)
        self.fritz._who = lambda *_: "3"
        self.assertEqual(self._signs_in(room)[0], 303)
        for no in ((room.id, [], []), (room.id, [1], [2]), ("ab" * 8, [1], [])):
            with self.assertRaises(No):
                self.fritz.name(*no)

    def test_more_may_come_to_an_evening_than_one_list_names(self):
        self.beside.start()
        room = self._open(3600)
        it = self.beside.rooms.of(room.id)
        it.guests.came |= {str(n) for n in range(rooms.MOST_PEOPLE * 3)}
        self.assertEqual(self.fritz.how().rooms[0].came, 150)
        self.assertEqual(self.fritz.end(room.id).came, 150)

    def test_without_a_door_no_evening_is_opened(self):
        self.fritz.door = None
        with self.assertRaises(No):                                 # there is no cinema either, and he doesn't look
            self._open()

    def test_an_end_that_cant_be_written_down_breaks_nothing(self):
        self.beside.start()
        self.fritz._tell = lambda over: 1 / 0
        room = self._open()
        with self.assertLogs("cinema_line", "ERROR"):
            self.fritz.end(room.id)
        self.assertEqual(self.fritz.how(), NOTHING)

    def _film(self, **goes):
        path = self.folder / "film.mkv"
        standin.film(path, **goes)
        said = asked_without_a_film(size=path.stat().st_size)
        del said["handles"], said["key"]
        return str(path), said

    @unittest.skipUnless(os.name == "nt", "the cinema runs on Windows")
    def test_a_film_is_handed_in_cut_and_shown(self):
        self.beside.start()
        path, what = self._film()
        with patch.object(films, "SPARE", 0):
            self.assertGreater(self.fritz.space(), 0)
            film = self.fritz.cut("4711", path, what)
        self.assertEqual((film.key, set(film.done), film.broken), ("4711", {"original", "sound", "made"}, frozenset()))
        self._until(lambda: set(self.fritz.how().films[0].done.values()) == {1.0})
        os.rename(path, path + ".moved")                            # it is let go of
        room = self.fritz.open("Sintel", [1], [], time.time() + 60, film.id)
        self.assertEqual(room.film, film.id)
        with self.assertRaises(No):
            self.fritz.drop(film.id)
        self.fritz.end(room.id, keep=True)
        self.assertEqual([one.id for one in self.fritz.how().films], [film.id], "nobody came, and it is wanted again")
        self.fritz.end(self.fritz.open("Sintel", [1], [], time.time() + 60, film.id).id)
        self.assertEqual(self.fritz.how(), NOTHING)
        with self.assertRaises(No):
            self.fritz.drop(film.id)

    def test_with_its_poster(self):
        self.beside.start()
        rooms_ = self.beside.rooms
        for poster, there in ((b"\xff\xd8\xff" + b"x" * 1000, True), (None, False), (b"\xff\xd8\xff" + b"x" * 150_000, False)):
            room = self.fritz.open("Sintel", [1], [], time.time() + 60, poster=poster)
            self.assertEqual(rooms_.of(room.id).poster, poster if there else b"")
            self.fritz.end(room.id)
        with self.assertRaises(No):
            self.fritz.open("Sintel", [1], [], time.time() + 60, poster=b"<svg>")

    @unittest.skipUnless(os.name == "nt", "the cinema runs on Windows")
    def test_a_file_that_isnt_there_is_no_talk_at_all(self):
        self.beside.start()
        _, what = self._film()
        with self.assertRaises(OSError):
            self.fritz.cut("1", str(self.folder / "none.mkv"), what)
        self.assertEqual(self.fritz.how(), NOTHING)

    @unittest.skipUnless(os.name == "nt", "handles are Windows'")
    def test_a_file_is_handed_in_to_be_read_and_no_more(self):
        path, _ = self._film()
        ask = ("import msvcrt, os, sys\n"
               "for line in sys.stdin:\n"
               "    print(os.getpid(), flush=True) if line == 'who\\n' else None\n"
               "    if line != 'who\\n':\n"
               "        for h in map(int, line.split()):\n"
               "            fd = msvcrt.open_osfhandle(h, os.O_BINARY)\n"
               "            try: os.write(fd, b'x'); print('written', flush=True)\n"
               "            except OSError: print(len(os.read(fd, 10)), flush=True)\n")
        with subprocess.Popen([sys.executable, "-I", "-c", ask], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
            other.stdin.write("who\n")
            other.stdin.flush()
            handles = cinema_line._handed_in(path, int(other.stdout.readline()))
            self.assertEqual(len(set(handles)), order.HANDLES)
            other.stdin.write(" ".join(map(str, handles)) + "\n")
            other.stdin.flush()
            self.assertEqual([other.stdout.readline() for _ in handles], ["10\n"] * 3, "each has a place in it of its own")
            with self.assertRaises(OSError):
                cinema_line._handed_in(path + ".none", other.pid)
            other.stdin.close()
        with self.assertRaises(OSError):
            cinema_line._handed_in(path, 2**32 - 4)

    def test_they_speak_the_same_words(self):
        self.assertEqual(cinema_line._HANDLES, order.HANDLES)
        self.assertEqual(cinema_line._ROOMS, films.MOST_FILMS)
        self.assertEqual(cinema_line.SPEAKS, cinema.SPEAKS)
        self.assertEqual(cinema_line._ROOMS, rooms.MOST_ROOMS)
        self.assertEqual(cinema_line._MOST, rooms.MOST_PEOPLE)
        self.assertLessEqual(talk.UNTOLD, cinema_line._MOST)
        self.assertGreater(cinema_line._LONGEST_S, rooms.LONGEST)
        # They don't count alike, and one that is itself is never cut off.
        self.assertGreaterEqual(cinema_line._AT_THE_DOOR, 2 * talk.MOST_AT_THE_DOOR)
        self.assertGreaterEqual(cinema_line._ASKED, 2 * talk.MOST_ASKED)
        self.assertEqual(cinema_line._WITHIN_S, talk.WITHIN_S)
        self.assertEqual((discord_sign_in.MOST, discord_sign_in.WITHIN_S), (talk.MOST_ASKED, talk.WITHIN_S))

    def test_the_word_itself_is_never_said(self):
        door = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(door.close)
        heard = queue.Queue()

        def squat():
            caller, _ = door.accept()
            with caller, caller.makefile("rwb") as f:
                heard.put(f.readline())
                f.write(json.dumps({**WELCOME, "proof": "0" * 64}).encode() + b"\n")
                f.flush()
                f.readline()

        threading.Thread(target=squat, daemon=True).start()
        with self.assertRaises(Away):
            self._cinema(door.getsockname()[1]).how()
        self.assertNotIn(WORD.encode(), heard.get(timeout=10))


HOUR = time.time() + 3600
ROOM = {"room": "ab" * 8, "path": "/" + "p" * 43 + "/", "until": HOUR, "came": 0, "served": 0, "film": None}
FILM = {"film": "cd" * 8, "key": "1", "size": 5, "needs": 9, "done": {"original": 1.0, "made": 0.25}, "broken": ["original"]}
SIGNS_IN = {"told": "who", "asked": "ef" * 8, "room": "ab" * 8, "code": "a-code", "secret": "s" * 43}
OVER = {"room": "ab" * 8, "why": "time", "came": 1, "served": 2}
WELCOME = {"speaks": SPEAKS, "pid": 4711, "rooms": [], "films": [], "over": []}


class TestWithOneThatIsntItself(_Case):
    """The cinema answers the internet one day. One taken over there says
    whatever it likes to him, and nothing comes of it."""

    def _says(self, *lines, welcome=WELCOME):
        """One that knows the word, welcomes him with that, and answers each
        thing he says with the next of `lines`."""
        door = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(door.close)

        def answer():
            caller, _ = door.accept()
            with caller, caller.makefile("rwb") as f:
                once = json.loads(f.readline())["once"]
                known = {"proof": talk.proof(WORD.encode(), "cinema", once)}
                for i, said in enumerate((welcome, *lines)):
                    if i and not f.readline():
                        return
                    if not i and isinstance(said, dict):
                        said = {**known, **said}
                    f.write(said if isinstance(said, bytes) else json.dumps(said).encode() + b"\n")
                    f.flush()
                f.readline()

        threading.Thread(target=answer, daemon=True).start()
        return self._cinema(door.getsockname()[1])

    def test_a_welcome_that_is_none(self):
        odd = {**ROOM, "path": "https://elsewhere.test/"}
        for welcome in (b"rubbish\n", b"[]\n", b"[" * 60_000 + b"\n", b"x" * 70_000 + b"\n", b"\xff\n", {}, {"rooms": [], "over": None},
                        {**WELCOME, "rooms": [odd]}, {**WELCOME, "rooms": [ROOM] * 5}, {**WELCOME, "over": [OVER] * 51},
                        {**WELCOME, "over": [{**OVER, "why": "x"}]}, {**WELCOME, "over": [{**OVER, "why": []}]}, {**WELCOME, "proof": None},
                        {**WELCOME, "proof": "é"}, {**WELCOME, "proof": "0" * 64}, {**WELCOME, "pid": None}, {**WELCOME, "pid": -1}, {**WELCOME, "pid": 2**32},
                        {**WELCOME, "films": None}, {**WELCOME, "films": [FILM] * 5}):
            with self.subTest(str(welcome)[:40]), self.assertRaises(Away):
                self._says(welcome=welcome).how()
        self.assertTrue(self.over.empty())

    def test_one_that_never_ends_its_first_line(self):
        door = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(door.close)

        def drip():
            caller, _ = door.accept()
            with caller:
                try:
                    while True:
                        caller.sendall(b" ")
                        time.sleep(0.02)
                except OSError:
                    pass

        threading.Thread(target=drip, daemon=True).start()
        with patch.object(cinema_line, "ANSWER_S", 0.3), self.assertRaises(Away):
            self._cinema(door.getsockname()[1]).how()

    def test_an_answer_that_is_none(self):
        for more in ({"path": "/x/"}, {"path": ROOM["path"] + "\n"}, {"path": None}, {"room": "../x"}, {"until": "soon"}, {"until": float("nan")},
                     {"until": True}, {"until": 10**400}, {"until": 0}, {"until": HOUR + 6 * 3600}, {"came": -1}, {"came": 10**6}, {"came": True}, {"served": 1.5}, {"served": 2**70}):
            with self.subTest(more), self.assertLogs("cinema_line", "WARNING"), self.assertRaises(Away):
                self._says({"n": 1, "yes": {**ROOM, **more}}).open("Sintel", [1], [], HOUR)
        for answer in ({"n": 2, "yes": ROOM}, {"n": True, "yes": ROOM}, {"n": [], "yes": ROOM}, {}, {"told": "over"}, {"told": []},
                       *({"n": 1, "yes": yes} for yes in ({}, [], None, "x", 1))):
            for asks in (lambda there: there.open("Sintel", [1], [], HOUR), Cinema.how, lambda there: there.end("x"), Cinema.space, lambda there: there.drop("x")):
                with self.subTest(answer), self.assertRaises(Away):
                    asks(self._says(answer))
        self.assertTrue(self.over.empty())

    def test_a_film_that_is_none(self):
        done = FILM["done"]
        self.assertEqual(self._says({"n": 1, "yes": {"rooms": [], "films": [FILM]}}).how().films, [Film("cd" * 8, "1", 5, done, frozenset({"original"}), 9)])
        for more in ({"film": None}, {"film": "../x"}, {"key": 1}, {"key": "x"}, {"size": -1}, {"size": 1.5}, {"needs": None}, {"needs": -1}, {"done": {}}, {"done": None}, {"done": {"x": 1.0}},
                     {"done": {**done, "made": 1.1}}, {"done": {**done, "made": float("nan")}}, {"done": {**done, "made": True}}, {"broken": None}, {"broken": ["sound"]},
                     {"broken": [[]]}, {"broken": ["original"] * 4}):
            with self.subTest(more), self.assertRaises(Away):
                self._says({"n": 1, "yes": {"rooms": [], "films": [{**FILM, **more}]}}).how()

    def test_what_he_didnt_ask_ends_the_line(self):
        """It can neither fill his memory nor make up evenings for his log."""
        def line(what):
            return json.dumps(what).encode() + b"\n"

        answer = line({"n": 1, "yes": {"rooms": [], "films": []}})
        for more in (line({"n": 2, "yes": ROOM}), line({"n": 1, "no": "x"}), line({"told": "over", **OVER}), line({"told": "more"}), line(SIGNS_IN)):
            with self.subTest(more), self.assertLogs("cinema_line", "WARNING"):
                there = self._says(answer + more * 5000)
                self.assertEqual(there.how(), NOTHING)
                self._until(lambda: there._line is None)
            self.assertEqual(there._rooms, {})
        self.assertTrue(self.over.empty())

    def test_a_guest_that_makes_no_sense_ends_the_line_and_discord_isnt_asked(self):
        opened = json.dumps({"n": 1, "yes": ROOM}).encode() + b"\n"
        for more in ({"room": "cd" * 8}, {"room": None}, {"asked": "x"}, {"asked": None}, {"code": ""}, {"code": "a b"}, {"code": "a\n"}, {"code": "x" * 513},
                     {"code": None}, {"code": "é"}, {"secret": "x"}, {"secret": "x" * 44}, {"secret": "&" * 43}, {"secret": []}):
            with self.subTest(more), self.assertLogs("cinema_line", "WARNING"):
                there = self._says(opened + json.dumps({**SIGNS_IN, **more}).encode() + b"\n")
                there.open("Sintel", [1], [], HOUR)
                self._until(lambda: there._line is None)
                there._rooms.clear()

    def test_it_cant_have_him_ask_about_more_at_once_than_come(self):
        go, asked = threading.Event(), []
        self.addCleanup(go.set)
        there = self._says(json.dumps({"n": 1, "yes": ROOM}).encode() + b"\n" + (json.dumps(SIGNS_IN).encode() + b"\n") * 100)
        there._who = lambda *_: (asked.append(1), go.wait(10))[0]
        there.open("Sintel", [1], [], HOUR)
        self._until(lambda: len(asked) == cinema_line._AT_THE_DOOR)
        time.sleep(0.1)
        self.assertEqual(len(asked), cinema_line._AT_THE_DOOR)
        self.assertIsNotNone(there._line)

    def test_one_with_more_guests_than_it_lets_through_isnt_itself(self):
        there = self._says(json.dumps({"n": 1, "yes": ROOM}).encode() + b"\n" + (json.dumps(SIGNS_IN).encode() + b"\n") * (cinema_line._ASKED + 1))
        asked = []
        there._who = lambda *_: asked.append(1)
        with self.assertLogs("cinema_line", "WARNING") as logs:
            there.open("Sintel", [1], [], HOUR)
            self._until(lambda: there._line is None)
        there._rooms.clear()
        self.assertIn("makes no sense", logs.output[0])
        self.assertLessEqual(len(asked), cinema_line._ASKED)

    def test_an_end_that_makes_no_sense_doesnt_stop_him_calling(self):
        odd = {"told": "over", "room": ROOM["room"], "why": []}
        there = self._says(json.dumps({"n": 1, "yes": ROOM}).encode() + b"\n" + json.dumps(odd).encode() + b"\n")
        called = threading.Event()

        def wait(seconds):
            there._rooms.clear()
            called.set()

        with patch.object(cinema_line, "_wait", wait), self.assertLogs("cinema_line", "WARNING"):
            there.open("Sintel", [1], [], HOUR)
            self.assertTrue(called.wait(10))

    def test_one_that_reads_nothing_holds_nobody_up(self):
        door = socket.socket()
        door.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        door.bind(("127.0.0.1", 0))
        door.listen()
        self.addCleanup(door.close)

        def welcome():
            caller, _ = door.accept()
            self.addCleanup(caller.close)
            once = json.loads(caller.makefile("rb").readline())["once"]
            caller.sendall(json.dumps({**WELCOME, "proof": talk.proof(WORD.encode(), "cinema", once)}).encode() + b"\n")

        threading.Thread(target=welcome, daemon=True).start()
        there = self._cinema(door.getsockname()[1])
        with patch.object(cinema_line, "ANSWER_S", 0.5), self.assertRaises(Away):
            there.open("x" * 30_000_000, [1], [], HOUR)

    def test_one_that_says_nothing_is_away(self):
        with patch.object(cinema_line, "ANSWER_S", 0.2), self.assertRaises(Away):
            self._says(b"").how()

    def test_its_no_is_cut_and_plain(self):
        for said, reads in (("x" * 900, "x" * 200), ("a\x1b[31m", "it doesn't say why"), ("a\nb", "it doesn't say why"), (None, "it doesn't say why")):
            with self.subTest(said), self.assertRaises(No) as no:
                self._says({"n": 1, "no": said}).how()
            self.assertEqual(str(no.exception), reads)

    def test_every_end_the_cinema_knows_is_one_to_him(self):
        whys = ("ended", "time", "left", "stopping")
        welcome = {**WELCOME, "over": [{**OVER, "why": why} for why in whys]}
        self._says({"n": 1, "yes": {"rooms": [], "films": []}}, welcome=welcome).how()
        self.assertEqual([self._told().why for _ in whys], list(whys))

    def test_the_evenings_of_a_fritz_before_him_are_news_once(self):
        there = self._says({"n": 1, "yes": {"rooms": [], "films": []}}, welcome={**WELCOME, "over": [OVER]})
        self.assertEqual(there.how(), NOTHING)
        self.assertEqual(self._told(), Over(OVER["room"], "time", 1, 2))
        there._line.hang_up()
        self._until(lambda: there._line is None)
        again = self._says({"n": 2, "yes": {"rooms": [], "films": []}}, welcome={**WELCOME, "over": [OVER, {**OVER, "room": "cd" * 8}]})
        there._address = again._address
        self.assertEqual(there.how(), NOTHING)
        self.assertTrue(self.over.empty(), "he has known them all since")

    def test_one_that_keeps_breaking_off_is_called_less_and_less(self):
        waits = []
        door = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(door.close)

        def break_off():
            while True:
                try:
                    caller, _ = door.accept()
                except OSError:
                    return
                with caller, caller.makefile("rwb") as f:
                    once = json.loads(f.readline())["once"]
                    f.write(json.dumps({**WELCOME, "rooms": [ROOM], "proof": talk.proof(WORD.encode(), "cinema", once)}).encode() + b"\n")

        threading.Thread(target=break_off, daemon=True).start()
        there = self._cinema(door.getsockname()[1])

        def wait(seconds):
            waits.append(seconds)
            if len(waits) == 5:
                there._rooms.clear()

        with patch.object(cinema_line, "AGAIN_S", (1, 2, 3)), patch.object(cinema_line, "_wait", wait):
            with contextlib.suppress(Away):
                there.how()
            self._until(lambda: len(waits) >= 5)
        self.assertEqual(waits[:5], [1, 2, 3, 3, 3])

    def test_what_he_asked_may_have_come_about(self):
        """It hung up before it answered: he calls until he knows."""
        for ask in (lambda there: there.open("Sintel", [1], [], HOUR), lambda there: there.end("ab" * 8)):
            door = socket.create_server(("127.0.0.1", 0))
            self.addCleanup(door.close)

            def answer(door=door):
                for rooms_there in ([], [ROOM]):
                    caller, _ = door.accept()
                    with caller, caller.makefile("rwb") as f:
                        known = {"proof": talk.proof(WORD.encode(), "cinema", json.loads(f.readline())["once"])}
                        f.write(json.dumps({**WELCOME, **known, "rooms": rooms_there}).encode() + b"\n")
                        f.flush()
                        f.readline()

            threading.Thread(target=answer, daemon=True).start()
            there = self._cinema(door.getsockname()[1])
            with self.assertRaises(Unsure):
                ask(there)
            self._until(lambda: there.has("ab" * 8))
            self.assertEqual((there._unsure, self.new.get(timeout=10), self.new.get(timeout=10)), (0.0, True, True), "and each line is told of")
            self._let_go(there)

    def test_another_version_is_named(self):
        with self.assertLogs("cinema_line", "WARNING"):
            self._says({"n": 1, "yes": {"rooms": [], "films": []}}, welcome={**WELCOME, "speaks": SPEAKS + 1}).how()


class TestTheOneHeWasToldOf(unittest.TestCase):
    """By the desktop app beside him (companion_api)."""

    def setUp(self):
        self.looked = queue.Queue()
        for name, value in (("_made", None), ("_here", None), ("_app", ""), ("heard", None), ("looked", lambda: self.looked.put(True)), ("AGAIN_S", (0.02, 0.02)),
                            ("audit_log", unittest.mock.MagicMock())):
            patched = patch.object(cinema_line, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    @staticmethod
    def _here(port=5000, word=WORD, address="https://cinema.test", door="shut", **more):
        return Here(port, word, address, door, **more)

    def _looks_over(self):
        for one in threading.enumerate():
            if one.name == "cinema-look":
                one.join(10)

    def test_until_then_he_knows_of_none(self):
        self.assertEqual((cinema_line.cinema(), cinema_line.here()), (None, None))
        with patch.object(threading, "Thread") as thread:
            cinema_line.told(self._here(port=0, word="", wants="It is switched off."))
            thread.assert_not_called()
        self.assertEqual((cinema_line.cinema(), cinema_line.here().wants), (None, "It is switched off."))

    def test_he_looks_what_is_open_there(self):
        now = Now([], [])
        with patch.object(Cinema, "how", side_effect=[Away("starting"), No("x"), now]), self.assertLogs("cinema_line", "INFO") as logs:
            cinema_line.told(self._here())
            self._looks_over()
        self.assertTrue(self.looked.empty(), "nothing is new to him there")
        cinema_line.cinema()._news()
        self.assertTrue(self.looked.get(timeout=10))
        self.assertIn("with 0 rooms open and 0 films cut", logs.output[0])
        self.assertNotIn(WORD, str(logs.output) + repr(cinema_line.here()))

    def test_one_that_never_answers_isnt_asked_for_good(self):
        with patch.object(Cinema, "how", side_effect=Away("x")) as how, self.assertLogs("cinema_line", "INFO") as logs:
            cinema_line.told(self._here())
            self._looks_over()
        self.assertEqual(how.call_count, 3)
        self.assertIn("doesn't answer", logs.output[0])

    def test_the_same_one_is_kept_and_another_takes_its_place(self):
        with patch.object(Cinema, "how", return_value=NOTHING):
            cinema_line.told(self._here())
            first = cinema_line.cinema()
            cinema_line.told(self._here(door="open", line=460))
            self.assertIs(cinema_line.cinema(), first)
            first._rooms["ab" * 8] = time.time() + 60
            heard = []
            with patch.object(cinema_line, "heard", heard.append):
                cinema_line.told(self._here(word="v" * 64))
            self.assertEqual(heard, [Over("ab" * 8, "lost")], "what was open there is gone with it")
            self.assertIsNot(cinema_line.cinema(), first)
            cinema_line.told(None)
            self.assertIsNone(cinema_line.cinema())
            self._looks_over()

    def test_it_has_a_door_once_he_is_on_discord_and_it_has_a_name(self):
        with patch.object(Cinema, "how", return_value=NOTHING):
            cinema_line.told(self._here(address=""))
            self.assertIsNone(cinema_line.cinema().door)
            cinema_line.on_discord("4711")
            self.assertIsNone(cinema_line.cinema().door)
            cinema_line.told(self._here())
            self.assertEqual(cinema_line.cinema().door, HERE)
            cinema_line.told(self._here(word="v" * 64))
            self.assertEqual(cinema_line.cinema().door, HERE)
            self._looks_over()

    def test_an_end_is_written_down_without_the_film(self):
        with patch.object(Cinema, "how", return_value=NOTHING):
            cinema_line.told(self._here())
            cinema_line.cinema()._tell(Over("ab" * 8, "time", 3, 99))
            self._looks_over()
        cinema_line.audit_log.assert_called_once_with("cinema_over", why="time", came=3, bytes_sent=99)


if __name__ == "__main__":
    unittest.main()
