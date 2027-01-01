"""The cinema's clock (plans/29-plex-watch-together.md, C22): where the film is
for everybody, by itself with a pretend time, and then over real sockets of
this PC's. The pages' half has its tests beside it, in desktop/src/cinema."""
import asyncio
import contextlib
import json
import math
import re
import socket
import time
import unittest
from asyncio.selector_events import _SelectorTransport
from unittest.mock import patch

from cinema import clock, guests, in_step, page, rooms
from cinema.clock import GATHER_S, GONE_S, LEAD_S, WAIT_S, Clock
from test_cinema import REPO, _get, _rooms_of, _Running, pass_for
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

LASTS = 600.0


class TestTheClock(unittest.TestCase):
    def setUp(self):
        self.time = 5000.0
        self.clock = Clock(LASTS, lambda: self.time)

    def _on(self, seconds):
        """Time goes by, looked at as somebody who follows it does."""
        until = self.time + seconds
        while self.time < until:
            self.time = min(until, self.time + max(0.001, min(self.clock.look(), in_step.BEAT_S)))
        self.clock.look()

    def _is(self, at, runs=True, plays=None):
        self.assertAlmostEqual(self.clock.where(self.clock.now()), at, 3)
        self.assertEqual((self.clock.since is not None, self.clock.plays), (runs, runs if plays is None else plays))

    def _guests(self, n, ready=True):
        those = [self.clock.follow(str(i), 8) for i in range(n)]
        for one in those:
            if ready:
                self.clock.ready(one, self.clock.place)
        return those

    def test_it_runs_from_a_moment_that_is_still_to_come(self):
        self._guests(3)
        self.clock.play()
        self.assertEqual(self.clock.said(False, 3)["since"], round(self.clock.now() + LEAD_S, 4))
        self._is(0.0)
        self._on(LEAD_S)
        self._is(0.0)
        self._on(12.5)
        self._is(12.5)
        self.clock.play()                                   # it does already
        self._is(12.5)
        self.clock.pause()
        self._on(100)
        self._is(12.5, runs=False)
        self.clock.pause()
        self.clock.play()
        self._on(LEAD_S + 1)
        self._is(13.5)

    def test_a_jump_is_another_place(self):
        those = self._guests(2)
        self.clock.play()
        self._on(20)
        self.clock.seek(300)
        self.assertEqual((self.clock.place, self.clock.said(False, 2)["for"]), (2, 2))
        self._is(300, runs=False, plays=True)
        self.clock.ready(those[0], 1)                       # it hasn't heard of the jump yet
        self.clock.ready(those[1], 2)
        self._is(300, runs=False, plays=True)
        self.clock.ready(those[0], 2)
        self._on(LEAD_S + 1)
        self._is(301)
        for asked, comes in ((-5, 0.0), (1e300, LASTS)):
            self.clock.pause()
            self.clock.seek(asked)
            self._is(comes, runs=False)

    def test_a_start_waits_for_whoever_isnt_ready_and_not_for_long(self):
        ok, slow, new = [*self._guests(2), *self._guests(1, ready=False)]
        self.clock.seek(100)
        self.clock.play()
        self.clock.ready(ok, 2)
        self.assertEqual(self.clock.missing(), [slow], "who has yet to play at all is waited for by nobody")
        self._on(GATHER_S - 0.1)
        self._is(100, runs=False, plays=True)
        self._on(0.1 + LEAD_S + 2)
        self._is(102)
        # Once is enough: the next start is without them, until they can play again.
        self.clock.seek(200)
        self.clock.ready(ok, 3)
        self._on(LEAD_S)
        self._is(200)
        self.clock.ready(slow, 3)
        self.clock.seek(300)
        self.assertEqual(self.clock.missing(), [ok, slow])
        self.clock.leave(slow)
        self.clock.out(ok)
        self._on(LEAD_S)
        self._is(300)
        self.assertEqual(self.clock.followers, [ok, new])

    def test_a_guest_who_stalls_stops_nobody(self):
        [one, *_] = self._guests(5)
        self.clock.play()
        self._on(LEAD_S + 10)
        self.clock.stalled(one)
        self._on(10)
        self._is(20)

    def test_unless_a_host_has_everyone_waited_for(self):
        [one, other, new] = [*self._guests(2), *self._guests(1, ready=False)]
        self.clock.let(wait=True)
        self.clock.play()
        self._on(LEAD_S + 10)
        self.clock.stalled(new)                             # it never played
        self._is(10)
        self.clock.stalled(one)
        self._is(10, runs=False, plays=True)
        self._on(WAIT_S - 1)
        self._is(10, runs=False, plays=True)
        self.clock.ready(one, 1)
        self._on(LEAD_S + 5)
        self._is(15)
        # That ends, too, and then they are waited for no more.
        self.clock.stalled(one)
        self._on(WAIT_S + LEAD_S + 5)
        self._is(20)
        self.clock.stalled(one)
        self._is(20)
        # And with the switch off nobody waits on.
        self.clock.ready(one, 1)
        self.clock.stalled(one)
        self.clock.let(wait=False)
        self._on(GATHER_S + LEAD_S + 1)
        self._is(21)
        self.clock.stalled(other)
        self._is(21)

    def test_it_stops_at_the_films_end_and_plays_again_from_its_beginning(self):
        [one] = self._guests(1)
        self.clock.seek(LASTS - 5)
        self.clock.ready(one, 2)
        self.clock.play()
        self._on(LEAD_S + 30)
        self._is(LASTS, runs=False)
        self.assertEqual(self.clock.look(), math.inf)
        place = self.clock.place
        self.clock.play()
        self._is(0.0, runs=False, plays=True)
        self.assertEqual(self.clock.place, place + 1)

    def test_without_a_film_there_is_nothing_to_play(self):
        empty = Clock(0.0, lambda: self.time)
        for do in (empty.play, empty.pause, lambda: empty.seek(50), empty.play):
            do()
            self.time += 100
            self.assertEqual((empty.look(), empty.plays, empty.where(empty.now())), (math.inf, False, 0.0))

    def test_the_film_is_where_the_last_one_left_it(self):
        """And where it was when this PC went to sleep."""
        self._guests(1)
        self.clock.play()
        self._on(LEAD_S + 30)
        self.time += GONE_S - 1                             # a line that is lost for a while stops nothing
        self.clock.look()
        self._is(30 + GONE_S - 1)
        self.time += 3 * 3600
        self.assertEqual(self.clock.look(), math.inf)
        self._is(30 + GONE_S - 1, runs=False)
        self.clock.play()
        self._on(LEAD_S + 1)
        self._is(30 + GONE_S)

    def test_it_knows_how_long_nobody_has_watched(self):
        [one] = self._guests(1)
        self._on(3600)
        self.clock.leave(one)
        self.time += 3600
        self.assertEqual(self.clock.idle(), 0, "it hasn't run: they looked in before the hour")
        self.clock.comes()
        self.time += 3600
        self.assertEqual(self.clock.idle(), 0)
        [one] = self._guests(1)
        self.clock.play()
        self.assertEqual(self.clock.idle(), 0)
        self._on(LEAD_S + 60)
        self.assertLess(self.clock.idle(), 0.01)
        self.clock.pause()
        self._on(3600)
        self.assertLess(self.clock.idle(), 0.01, "it stands, and they are there")
        self.clock.leave(one)
        self.time += 1000
        self.assertAlmostEqual(self.clock.idle(), 1000, 1)
        self.clock.comes()
        self.assertEqual(self.clock.idle(), 0)
        # They left while it ran, and one is back after where it would have ended.
        [one] = self._guests(1)
        self.clock.play()
        self._on(LEAD_S + 60)
        self.clock.leave(one)
        self.time += LASTS
        self.assertAlmostEqual(self.clock.idle(), LASTS, 1)
        self._guests(1)
        self.clock.look()
        self.assertEqual(self.clock.idle(), 0)

    def test_nobody_watches_a_film_that_came_to_its_end(self):
        [one] = self._guests(1)
        self.clock.seek(LASTS - 60)
        self.clock.ready(one, 2)
        self.clock.play()
        self._on(LEAD_S + 60 + 1000)
        self.assertTrue(1000 <= self.clock.idle() <= 1000 + in_step.BEAT_S, self.clock.idle())
        self.clock.seek(LASTS - 60)                         # that again
        self._on(1000)
        self.assertLess(self.clock.idle(), 0.01)
        self.clock.seek(LASTS)
        self._on(1000)
        self.assertGreaterEqual(self.clock.idle(), 1000)
        self.clock.play()                                   # and from its beginning
        self._on(1)
        self.assertLess(self.clock.idle(), 0.01)

    def test_an_end_is_the_end_to_the_last_digit(self):
        """Or a page left there would seem to have the film paused."""
        self.time = 0.0
        there = Clock(1976.74, lambda: self.time)
        there.play()
        there.since, there._seen, self.time = 4637.3781571, 6610.0, 6614.1181571
        self.assertLess(there.where(there.now()), there.lasts, "as the numbers have it")
        there.look()
        self.assertEqual((there.at, there.since), (there.lasts, None))

    def test_nobody_is_told_how_long_this_pc_has_run(self):
        self.assertEqual(self.clock.now(), 0.0)

    def test_the_oldest_page_makes_room(self):
        those = [self.clock.follow("1", 3) for _ in range(5)]
        self.clock.follow("2", 3)
        self.assertEqual([one.bye for one in those], ["elsewhere", "elsewhere", "", "", ""])


class TestThePagesHalf(unittest.TestCase):
    def test_both_halves_use_the_same_words(self):
        """The page's is TypeScript, and nothing else holds them together."""
        page_side = (REPO / "desktop/src/cinema/inStep.ts").read_text(encoding="utf-8")
        film = re.search(r"export interface Film \{\n(.*?)\n\}", page_side, re.S)[1]
        self.assertEqual(set(re.findall(r"^  (\w+):", film, re.M)), set(Clock(1.0).said(False, 1)))
        byes = re.search(r"export type Bye = (.*?);", page_side)[1]
        self.assertEqual(set(re.findall(r'"(\w+)"', byes)), {"over", "out", "elsewhere", "odd"})
        says = re.search(r"export type Said =(.*?);\n\n", page_side, re.S)[1]
        self.assertEqual(set(re.findall(r'"(\w+)"', says)), {"ready", "stalled", "out", "play", "pause", "seek", "anyone", "wait"})


class TestInStep(_Running):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.reader, self.writer, _ = await self._line()
        said = await self._open(self.reader, self.writer)
        self.room = _rooms_of(self.run_).of(said["room"])
        self.room.clock.lasts = LASTS
        self.at, self.pages = f"ws://127.0.0.1:{self.page}{self.room.path}clock", []
        # What it looks at anyway, now and then, would hide a word that is missing.
        slowly = patch.object(in_step, "BEAT_S", 1000.0)
        slowly.start()
        self.addCleanup(slowly.stop)

    def _headers(self, person="1", room=None):
        name, _, value = pass_for(room or self.room, person).partition(": ")
        return {name: value}

    async def _page(self, person="1", ready=True, headers=None, **more):
        """One page of theirs, and where it is told the film is."""
        it = await connect(self.at, origin="https://cinema.test", additional_headers=headers or self._headers(person), compression=None,
                           ping_interval=None, close_timeout=1, **more)
        self.pages.append(it)
        said = await self._told(it)
        if ready:
            await self._says(it, {"is": "ready", "place": said["place"]})
        return it, said

    async def asyncTearDown(self):
        for it in self.pages:                   # or the cinema waits for them to hang up
            it.transport.abort()
        await super().asyncTearDown()

    @staticmethod
    async def _says(it, *what):
        for one in what:
            await it.send(one if isinstance(one, (str, bytes)) else json.dumps(one))

    @staticmethod
    async def _told(it, so=lambda said: True):
        """The next it is told that is so."""
        async with asyncio.timeout(10):
            while not so(said := json.loads(await it.recv())):
                pass
        return said

    async def _bye(self, it):
        """Why it has to go, whatever it is told before; None if it is hung up
        on without a word."""
        said = {}
        with contextlib.suppress(ConnectionClosed):
            async with asyncio.timeout(10):
                while "bye" not in said:
                    said = json.loads(await it.recv())
        await it.close()
        return said.get("bye")

    async def _until(self, so):
        for _ in range(500):
            if so():
                return
            await asyncio.sleep(0.01)
        self.fail("it never came to that")

    async def test_two_pages_hear_the_same(self):
        one, first = await self._page("1")
        two, other = await self._page("2")
        self.assertEqual(first, {"at": 0.0, "since": None, "plays": False, "place": 1, "lasts": LASTS, "for": 0, "here": 1, "named": 2,
                                 "holds": True, "host": True, "anyone": False, "wait": False})
        guest = {"holds": False, "host": False}
        self.assertEqual({**other, "for": 0}, {**first, "here": 2, **guest})
        await self._says(one, {"do": "play"})
        both = [await self._told(it, lambda said: said["since"]) for it in (one, two)]
        self.assertEqual(both[1], {**both[0], **guest})
        self.assertTrue(both[0]["plays"])
        await self._says(one, {"do": "seek", "at": 120.5})
        for it in (one, two):
            said = await self._told(it, lambda said: said["place"] == 2)
            self.assertEqual((said["at"], said["since"], said["plays"]), (120.5, None, True))
            await self._says(it, {"is": "ready", "place": 2})
        for it in (one, two):
            self.assertEqual((await self._told(it, lambda said: said["since"]))["at"], 120.5)
        await self._says(one, {"do": "pause"})
        both = [await self._told(it, lambda said: not said["plays"]) for it in (one, two)]
        self.assertEqual(both[0]["at"], both[1]["at"])

    async def test_how_many_are_here_is_people_and_not_pages(self):
        with patch.object(in_step, "COUNT_S", 0.0):
            host, _ = await self._page("1")
            again, first = await self._page("1")
            self.assertEqual((first["here"], first["named"]), (1, 2))
            guest, other = await self._page("2")
            self.assertEqual(other["here"], 2)
            await self._told(host, lambda said: said["here"] == 2)
            guest.transport.abort()
            await self._told(host, lambda said: said["here"] == 1)
            again.transport.abort()                         # they still have the other
            await self._until(lambda: len(self.room.clock.followers) == 1)
            self.assertEqual(self.room.clock.said(True, 2)["here"], 1)

    async def test_a_host_stays_one_where_everybody_may_hold_it(self):
        host, _ = await self._page("1")
        guest, _ = await self._page("2")
        await self._says(host, {"do": "anyone", "on": True})
        said = [await self._told(it, lambda said: said["anyone"]) for it in (host, guest)]
        self.assertEqual([(one["holds"], one["host"]) for one in said], [(True, True), (True, False)])

    async def test_a_page_learns_what_time_it_is_here(self):
        it, _ = await self._page()
        for t in (0, 12.25, 2**52):
            before = self.room.clock.now()
            await self._says(it, {"t": t})
            said = await self._told(it, lambda said: "t" in said)
            self.assertEqual(said["t"], t)
            self.assertLessEqual(before - 1e-4, said["came"])
            self.assertLessEqual(said["came"], said["now"] + 1e-4)
            self.assertLessEqual(said["now"], self.room.clock.now() + 1e-4)

    async def test_only_a_host_holds_it_unless_they_let_the_others(self):
        host, _ = await self._page("1")
        guest, _ = await self._page("2")
        for do in ({"do": "play"}, {"do": "seek", "at": 5}, {"do": "anyone", "on": True}, {"do": "wait", "on": True}):
            await self._says(guest, do, {"t": 1})
            await self._told(guest, lambda said: "t" in said)
        its = self.room.clock
        self.assertEqual((its.plays, its.place, its.anyone, its.wait), (False, 1, False, False))
        await self._says(host, {"do": "anyone", "on": True})
        self.assertTrue((await self._told(guest))["holds"])
        await self._says(guest, {"do": "play"}, {"do": "anyone", "on": False}, {"do": "wait", "on": True})
        await self._told(host, lambda said: said["since"])
        self.assertEqual((its.anyone, its.wait), (True, False), "the switches stay the host's")
        # And so does what Fritz says of the hosts, in the middle of it.
        await self._say(self.reader, self.writer, {"n": 2, "ask": "name", "room": self.room.id, "people": ["1", "2"], "hosts": ["2"]})
        await self._says(guest, {"do": "anyone", "on": False})
        self.assertFalse((await self._told(host, lambda said: not said["anyone"]))["holds"])

    async def test_one_who_takes_nothing_holds_up_nobody_and_goes(self):
        """And hears where the film is by then, and not where it was."""
        host, _ = await self._page("1")
        cookie = pass_for(self.room, "2")
        deaf = socket.create_connection(("127.0.0.1", self.page))
        self.addCleanup(deaf.close)
        deaf.sendall(_get(f"{self.room.path}clock", cookie, "Origin: https://cinema.test", *self.SHAKES))
        await self._until(lambda: len(self.room.clock.followers) == 2)
        [_, its] = self.room.clock.followers
        with patch.object(in_step, "TAKES_S", 1.0), patch.object(in_step, "SAYS_AT_ONCE", math.inf):
            long, n = "x" * 4000, 0
            real = clock.Clock.said
            with patch.object(clock.Clock, "said", lambda *of: {**real(*of), "more": long}):       # to fill what lies between sooner
                began = time.monotonic()
                while its in self.room.clock.followers and time.monotonic() - began < 20:
                    n += 1
                    await self._says(host, {"do": "seek", "at": n % 500 + 0.5})
                    said = await self._told(host, lambda said: said["at"] == n % 500 + 0.5)
                    self.assertEqual(said["place"], n + 1)
        self.assertNotIn(its, self.room.clock.followers)

    SHAKES = ("Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13", "Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==")

    async def test_nobody_without_the_word_is_told_there_is_one(self):
        ours = f"{self.room.path}clock"
        for path in ("/clock", "/" + "x" * 43 + "/clock", ours[1:], "/" + ours, "/x" + ours, "/back"):
            with self.subTest(path[:9]):
                self.assertIsNone(await self._raw(self.page, _get(path, "Origin: https://cinema.test", *self.SHAKES)))
        # Nor by a handshake that is none, whose answer isn't ours.
        for shakes in ((*self.SHAKES[:3], "Sec-WebSocket-Key: eA=="), self.SHAKES[:3], (*self.SHAKES[:2], self.SHAKES[3]),
                       (*self.SHAKES[:2], "Sec-WebSocket-Version: 8", self.SHAKES[3]), (*self.SHAKES, "Sec-WebSocket-Key: " + "A" * 22 + "=="),
                       (*self.SHAKES, *(f"x-{n}: y" for n in range(200))), (*self.SHAKES, "x: " + "y" * 9000)):
            for path in ("/clock", ours):
                with self.subTest(shakes=shakes[-1][:30], path=path[:9]), patch.object(page, "PATIENCE", 0.3):
                    self.assertIsNone(await self._raw(self.page, _get(path, "Origin: https://cinema.test", *shakes)))
        self.assertEqual(self.room.clock.followers, [])

    async def test_no_page_is_pinged(self):
        """uvicorn 0.38 pings nobody whatever it is told, and later ones do."""
        self.assertIsNone(page.server(None, None).config.ws_ping_interval)

    async def test_a_strangers_handshakes_leave_no_line_behind(self):
        """Of those websockets stumbles over: uvicorn would count each for
        ever, and with enough of them nobody comes in any more."""
        host = self._headers()
        with patch.object(page, "MOST_LINES", 3), self.assertNoLogs(level="ERROR"):
            for more in (("Sec-WebSocket-Protocol: \xe9",), ("Origin: \xe9",), ("Sec-WebSocket-Extensions: \xe9",), ("x: \xe9",)) * 2:
                with self.subTest(more):
                    self.assertIsNone(await self._raw(self.page, _get("/clock", *self.SHAKES, *more)))
            for key in ("\xe9", "\xe9" * 24):
                self.assertIsNone(await self._raw(self.page, _get("/clock", *self.SHAKES[:3], f"Sec-WebSocket-Key: {key}")))
            it, _ = await self._page(headers=host)
            await self._says(it, {"t": 1})
            await self._told(it, lambda said: "t" in said)

    async def test_a_refusal_nobody_takes_keeps_no_line(self):
        ask = _get(f"{self.room.path}clock", "Origin: https://cinema.test", *self.SHAKES)

        def waits(line):
            """As it closes where something is still to be sent."""
            line._closing = True
            line._loop._remove_reader(line._sock_fd)

        with patch.object(page, "PATIENCE", 0.3), patch.object(_SelectorTransport, "close", waits):
            self.assertIn(b" 403 ", await self._raw(self.page, ask))
        # Nor does one come to a handshake that hasn't taken the answers before it.
        with patch.object(_SelectorTransport, "get_write_buffer_size", lambda line: 1):
            self.assertIsNone(await self._raw(self.page, ask))

    async def test_it_wants_a_pass_and_our_own_page(self):
        other = await self._open(self.reader, self.writer)
        elsewhere = _rooms_of(self.run_).of(other["room"])
        good = self._headers()
        for origin, headers, at in (("https://cinema.test", {}, self.at), ("https://cinema.test", self._headers(room=elsewhere), self.at),
                                    ("https://evil.test", good, self.at), (None, good, self.at), ("null", good, self.at),
                                    ("https://cinema.test.evil.test", good, self.at), ("http://cinema.test", good, self.at),
                                    ("https://cinema.test", good, self.at + "s"), ("https://cinema.test", good, self.at[:-5])):
            with self.subTest(origin=origin, at=at[-6:]), self.assertRaises(InvalidStatus) as no:
                await connect(at, origin=origin, additional_headers=headers, compression=None)
            self.assertEqual(no.exception.response.status_code, 403)
        # Two of them is a handshake no browser makes.
        with self.assertRaises(InvalidMessage):
            await connect(self.at, origin="https://cinema.test", additional_headers={**good, "origin": "https://evil.test"}, compression=None)
        self.assertEqual(self.room.clock.followers, [])

    async def test_what_no_page_says_ends_it(self):
        for said in ("", "rubbish", "[]", "null", "1", "{}", '{"t": NaN}', '{"t": 1e999}', '{"t": -1}', '{"t": true}', '{"t": "1"}',
                     '{"t": 1, "x": 1}', '{"t": 1' + "0" * 900 + "}", "[" * 1000, '{"is": "ready"}', '{"is": "ready", "place": true}',
                     '{"is": "ready", "place": 1.0}', '{"is": "well"}', '{"is": "stalled", "place": 1}', '{"do": "stop"}', '{"do": "play", "at": 1}',
                     '{"do": "seek", "at": 1' + "0" * 900 + "}", '{"do": "seek"}', '{"do": "seek", "at": NaN}', '{"do": "seek", "at": Infinity}', '{"do": "seek", "at": false}',
                     '{"do": "anyone", "on": 1}', '{"do": "wait"}', '{"do": ["play"]}'):
            with self.subTest(said=said[:40]):
                it, _ = await self._page(ready=False)
                await self._says(it, said)
                self.assertEqual(await self._bye(it), "odd")
        it, _ = await self._page(ready=False)
        await self._says(it, '{"t": 1, "x": "' + "y" * page.SAID_BYTES + '"}')
        self.assertIsNone(await self._bye(it))
        self.assertEqual((self.room.clock.plays, self.room.clock.place), (False, 1))

    async def test_a_page_has_only_so_much_to_say(self):
        it, _ = await self._page()
        with contextlib.suppress(ConnectionClosed):
            for _ in range(in_step.SAYS_AT_ONCE + 200):
                await self._says(it, {"do": "play"})
        self.assertEqual(await self._bye(it), "odd")
        # At its own pace it goes on for ever.
        it, _ = await self._page()
        with patch.object(in_step, "SAYS_A_SECOND", 1e6):
            for t in range(in_step.SAYS_AT_ONCE * 3):
                await self._says(it, {"t": t})
                self.assertEqual((await self._told(it, lambda said: "t" in said))["t"], t)

    async def test_a_heap_of_words_at_once_isnt_even_read(self):
        it, _ = await self._page()
        # One letter each, as a browser frames it.
        with self.assertLogs("cinema.page", "INFO") as logs, patch.object(page._Socket, "handle_text") as read:
            it.transport.write((b"\x81\x81" + bytes(4) + b"x") * 50_000)
            self.assertIsNone(await self._bye(it))
        self.assertIn("far too much at once", logs.output[0])
        self.assertLess(read.call_count, 2 * page._FLOOD // 7)

    async def test_whoever_has_to_go_is_told_why(self):
        pages = [(await self._page(person))[0] for person in ("1", "2", "2")]
        await self._say(self.reader, self.writer, {"n": 2, "ask": "name", "room": self.room.id, "people": ["1"], "hosts": ["1"]})
        self.assertEqual([await self._bye(it) for it in pages[1:]], ["out"] * 2)
        with patch.object(in_step, "MOST_PAGES", 2):
            headers = self._headers()
            theirs = [(await self._page(headers=headers))[0] for _ in range(2)]
        self.assertEqual(await self._bye(pages[0]), "elsewhere")
        await self._until(lambda: len(self.room.clock.followers) == 2)
        # A fifth browser takes the place of their first.
        for _ in range(guests.MOST_DEVICES):
            self.room.guests.let_in("1")
        self.room.clock.wake()
        self.assertEqual([await self._bye(it) for it in theirs], ["out"] * 2)
        it, _ = await self._page()
        await self._say(self.reader, self.writer, {"n": 3, "ask": "end", "room": self.room.id})
        self.assertEqual(await self._bye(it), "over")
        self.assertIsNone(await self._raw(self.page, _get(f"{self.room.path}clock", "Origin: https://cinema.test", *self.SHAKES)))

    async def test_whoever_has_to_go_holds_nothing_any_more_and_doesnt_stay(self):
        with patch.object(in_step, "BYE_S", 0.5):
            for bye in ("odd", "out"):
                with self.subTest(bye):
                    it, _ = await self._page()
                    if bye == "odd":
                        await self._says(it, "rubbish")
                    else:
                        for _ in range(guests.MOST_DEVICES):
                            self.room.guests.let_in("1")
                        self.room.clock.wake()
                    self.assertEqual(await self._told(it, lambda said: "bye" in said), {"bye": bye})
                    await self._says(it, {"do": "seek", "at": 50})
                    with self.assertRaises(ConnectionClosed):
                        await self._told(it)
        self.assertEqual(self.room.clock.place, 1)

    async def test_somebody_who_takes_nothing_is_out_as_soon_as_the_others(self):
        """Though they can't be told."""
        self.room.clock.anyone = True
        guest, _ = await self._page("2")
        [its] = self.room.clock.followers
        waits = asyncio.Event()

        async def full(*_):                     # as their line is, some time after they stop reading
            waits.set()
            await asyncio.sleep(100)

        with patch.object(in_step, "_say", full):
            await self._says(guest, {"t": 1})
            await asyncio.wait_for(waits.wait(), 5)
            self.room.guests.name(frozenset("1"), frozenset("1"))
            self.room.clock.wake()
            await self._says(guest, {"do": "seek", "at": 50})
            await self._until(lambda: its.bye)
        self.assertEqual((its.bye, self.room.clock.place), ("out", 1))

    async def test_an_evenings_hour_ends_it_too(self):
        it, _ = await self._page()
        self.room.until = 0.0
        self.room.clock.wake()
        self.assertEqual(await self._bye(it), "over")

    async def test_an_evening_they_have_all_left_is_over_and_fritz_is_told(self):
        with patch.object(rooms, "IDLE", 0.5), patch.object(in_step, "BEAT_S", 0.05):
            it, _ = await self._page()
            await self._says(it, {"do": "play"})
            await self._told(it, lambda said: said.get("since") is not None)
            other = await self._open(self.reader, self.writer)          # whose film hasn't run
            await asyncio.sleep(1)
            self.assertEqual(len(list(_rooms_of(self.run_))), 2, "they are there")
            await it.close()
            self.assertEqual(await self._hear(self.reader), {"told": "over", "room": self.room.id, "why": "left", "came": 1, "served": 0})
            self.assertIsNone(await self._raw(self.page, _get(self.room.path)))
            await asyncio.sleep(1)
            self.assertEqual([one.id for one in _rooms_of(self.run_)], [other["room"]])

    async def test_one_that_says_nothing_any_more_is_gone(self):
        it, _ = await self._page()
        with patch.object(in_step, "QUIET_S", 0.2), patch.object(in_step, "BEAT_S", 0.05), patch.object(in_step, "BYE_S", 0.05):
            self.room.clock.wake()
            self.assertIsNone(await self._bye(it))
        await self._until(lambda: not self.room.clock.followers)

    async def test_a_start_that_gathers_isnt_told_of_each_who_is_ready(self):
        host, _ = await self._page("1")
        signed_in = self._headers("2")          # once: the oldest of many sign-ins are forgotten
        those = [(await self._page("2", headers=signed_in))[0] for _ in range(6)]
        await self._until(lambda: sum(one.counts for one in self.room.clock.followers) == 7)
        await self._says(host, {"do": "play"})
        await self._told(host, lambda said: said["since"])
        await self._says(host, {"do": "seek", "at": 50})
        self.assertEqual((await self._told(host))["for"], 7)
        for it in those:
            await self._says(it, {"is": "ready", "place": 2})
            await asyncio.sleep(0.02)
        said = await self._told(host)
        self.assertEqual((said["for"], said["since"]), (1, None), "once, after a while, and how many it is by then")
        await self._says(host, {"is": "ready", "place": 2})
        began = time.monotonic()
        self.assertTrue((await self._told(host))["since"])
        self.assertLess(time.monotonic() - began, in_step.COUNT_S / 2, "and that it runs at once")

    async def test_one_whose_line_breaks_is_waited_for_by_nobody(self):
        host, _ = await self._page("1")
        guest, _ = await self._page("2")
        await self._until(lambda: all(one.counts for one in self.room.clock.followers))
        await self._says(host, {"do": "play"}, {"do": "seek", "at": 50}, {"is": "ready", "place": 2})
        await self._told(host, lambda said: said["for"] == 1)
        guest.transport.abort()
        began = time.monotonic()
        self.assertTrue((await self._told(host, lambda said: said["for"] == 0))["since"])
        self.assertLess(time.monotonic() - began, GATHER_S / 2)

    async def test_a_socket_isnt_hung_up_on_for_its_quiet(self):
        """As a line that asks for no page is."""
        with patch.object(page, "PATIENCE", 0.1):
            it, _ = await self._page(ready=False)
            await asyncio.sleep(0.5)
        await self._says(it, {"t": 1})
        await self._told(it, lambda said: "t" in said)

    async def test_what_no_browser_sends_ends_it_without_a_word(self):
        """Some of it would get past the limit to what a page says."""
        async def pieces():
            yield "{"
            await asyncio.sleep(1)
            yield "}"

        for name, sends in (("a ping", lambda it: it.ping()), ("a pong", lambda it: it.pong()), ("bytes", lambda it: it.send(b"{}")),
                            ("a piece", lambda it: it.send(pieces())), ("no text", lambda it: it.send(b"\xff", text=True))):
            with self.subTest(name), self.assertNoLogs(level="ERROR"):
                it, _ = await self._page()
                with contextlib.suppress(ConnectionClosed):
                    await sends(it)
                self.assertIsNone(await self._bye(it))
        await self._until(lambda: not self.room.clock.followers)

    async def test_the_cinema_stops_with_pages_open(self):
        those = [(await self._page())[0] for _ in range(3)]
        deaf = socket.create_connection(("127.0.0.1", self.page))
        self.addCleanup(deaf.close)
        deaf.sendall(_get(f"{self.room.path}clock", pass_for(self.room, "2"), "Origin: https://cinema.test", *self.SHAKES))
        await self._until(lambda: len(self.room.clock.followers) == 4)
        for it in those:                        # theirs are slow lines: what they are told is taken late,
            it.transport.pause_reading()
        self.stop.set()
        for _ in range(8):
            await asyncio.sleep(0.05)
            for it in those:                    # and they go on asking until then
                with contextlib.suppress(ConnectionClosed):
                    await self._says(it, {"t": 1})
        for it in those:
            it.transport.resume_reading()
        self.assertEqual({await self._bye(it) for it in those}, {"over"})
        await asyncio.wait_for(asyncio.shield(self.run_), 10)

    async def test_the_film_says_how_long_it_is(self):
        film = await self._cut(self.reader, self.writer)
        said = await self._open(self.reader, self.writer, film=film["film"])
        room = _rooms_of(self.run_).of(said["room"])
        self.assertEqual(room.clock.lasts, room.film.order.lasts)
        self.assertGreater(room.clock.lasts, 0)

    async def test_its_word_and_its_people_are_in_no_log(self):
        with self.assertLogs(level="DEBUG") as logs, contextlib.suppress(InvalidMessage):
            it, _ = await self._page("2")
            await self._says(it, "rubbish")
            await self._bye(it)
            await self._say(self.reader, self.writer, {"n": 3, "ask": "end", "room": self.room.id})
        theirs = "\n".join(one.getMessage() for one in logs.records if not one.name.startswith("websockets"))    # this test's own end
        self.assertIn("A room has ended", theirs)
        self.assertNotIn(self.room.word, theirs)
        self.assertNotIn("'2'", theirs)
        follower = clock.Follower("4711")
        self.assertNotIn("4711", repr(follower))
