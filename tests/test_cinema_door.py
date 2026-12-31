"""The cinema's door (plans/29-plex-watch-together.md, C20): who comes in, by
the evening's link and what Discord says of them, over real sockets of this
PC's, with these tests in Fritz's place. And `discord_sign_in`, which asks
Discord for him, with one in Discord's place."""
import asyncio
import base64
import functools
import hashlib
import html
import json
import re
import socket
import time
import unittest
from collections import deque
from unittest.mock import patch
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import discord_sign_in
import httpx
from cinema import guests, in_step, page, rooms, talk
from discord_sign_in import Door, Later
from test_cinema import DOOR, _get, _rooms_of, _Running, pass_for
from websockets.asyncio.client import connect


class _Browser:
    """As much of one as the door needs: it keeps its cookies."""

    def __init__(self, test):
        self._test, self.kept, self.set = test, {}, []

    async def get(self, path, method="GET"):
        """Status, headers and body; 0 where it is hung up on."""
        its = ["Cookie: " + "; ".join(f"{name}={value}" for name, value in self.kept.items())] if self.kept else []
        said = await self._test._raw(self._test.page, _get(path, "Connection: close", *its, method=method))
        if said is None:
            return 0, {}, ""
        head, _, body = said.partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        headers = [line.split(": ", 1) for line in lines[1:]]
        self.set = [value for name, value in headers if name == "set-cookie"]
        for cookie in self.set:
            name, _, value = cookie.partition(";")[0].partition("=")
            self.kept[name] = value
            if "Max-Age=0" in cookie:
                del self.kept[name]
        status, headers = int(lines[0].split(" ")[1]), dict(headers)
        if path.startswith("/back") and method == "GET":
            self._test.assertEqual((status, body), (303, b""), "its code stays in no address bar")
            self._test.assertNotIn("code", headers["location"])
            if "/no/" in headers["location"]:
                return await self.get(headers["location"])
        return status, headers, body.decode()


class TestTheDoor(_Running):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.reader, self.writer, _ = await self._line()
        self.room = await self._open(self.reader, self.writer)
        self.there = _rooms_of(self.run_).of(self.room["room"])
        self.link = self.room["path"]

    async def _to_discord(self, browser, link=None, how="in"):
        """What the question at Discord is asked with."""
        status, headers, _ = await browser.get((link or self.link) + how)
        self.assertEqual(status, 303)
        return dict(parse_qsl(urlsplit(headers["location"]).query, strict_parsing=True))

    @staticmethod
    def _back(question, **said):
        return "/back?" + urlencode({"code": "a-code", "state": question["state"], "iss": "https://discord.com", **said})

    async def _asked(self, who, n=70):
        """In Fritz's place: what he is told, and answers."""
        told = await self._hear(self.reader)
        self.assertEqual(told["told"], "who")
        self.assertEqual(await self._say(self.reader, self.writer, {"n": n, "ask": "is", "asked": told["asked"], "who": who}),
                         {"n": n, "yes": {"asked": told["asked"]}})
        return told

    async def _comes_in(self, browser, who, link=None):
        question = await self._to_discord(browser, link)
        answer, told = await asyncio.gather(browser.get(self._back(question)), self._asked(who))
        return answer, question, told

    async def _isnt_asked(self):
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.reader.readline(), 0.05)

    async def test_somebody_who_is_named_comes_in_by_what_discord_says(self):
        browser = _Browser(self)
        status, headers, door = await browser.get(self.link)
        self.assertEqual((status, browser.kept), (200, {}))
        self.assertIn(f'href="{self.link}in"', door)
        self.assertNotIn("Sintel", door)
        self.there.clock._watched = -1700.0             # the others left a while ago
        with self.assertLogs("cinema", "INFO") as logs:
            (status, headers, _), question, told = await self._comes_in(browser, "2")
        self.assertEqual({name: value for name, value in question.items() if name not in ("state", "code_challenge")}, {
            "client_id": "4711", "response_type": "code", "scope": "identify", "redirect_uri": "https://cinema.test/back",
            "code_challenge_method": "S256", "prompt": "none"})
        self.assertTrue(question["state"].startswith(self.link.strip("/") + "."))
        self.assertEqual((told["code"], told["room"]), ("a-code", self.room["room"]))
        self.assertEqual(question["code_challenge"], base64.urlsafe_b64encode(hashlib.sha256(told["secret"].encode()).digest()).rstrip(b"=").decode())
        self.assertRegex(told["secret"], r"^[\w-]{43}$")
        self.assertNotIn(told["secret"], str(browser.kept) + str(question))
        self.assertEqual((status, headers["location"]), (303, self.link))
        self.assertLess(self.there.clock.idle(), 60, "the evening isn't ended under them")
        # Nothing of the sign-in is left in the browser, and the pass is for this evening alone.
        self.assertEqual(list(browser.kept), [f"__Host-pass-{self.room['room']}"])
        given = browser.set[-1].split("; ")
        self.assertEqual(given[1:5], ["Path=/", "Secure", "HttpOnly", "SameSite=Lax"])
        self.assertLessEqual(int(given[5].removeprefix("Max-Age=")), 60)
        self.assertIn("Sintel", (await browser.get(self.link))[2])
        self.assertEqual((await self._say(self.reader, self.writer, {"n": 5, "ask": "how"}))["yes"]["rooms"][0]["came"], 1)
        said = "\n".join(logs.output)
        for private in ("a-code", told["secret"], question["state"], next(iter(browser.kept.values())), "Sintel"):
            self.assertNotIn(private, said)

    async def test_a_fifth_browser_of_theirs_has_the_first_one_go_at_once(self):
        browsers = [_Browser(self) for _ in range(guests.MOST_DEVICES + 1)]
        await self._comes_in(browsers[0], "2")
        with patch.object(in_step, "BEAT_S", 1000.0):
            kept = "; ".join(f"{name}={value}" for name, value in browsers[0].kept.items())
            first = await connect(f"ws://127.0.0.1:{self.page}{self.link}clock", origin=self.there.address, additional_headers={"Cookie": kept})
            self.addCleanup(first.transport.abort)
            for one in browsers[1:]:
                await self._comes_in(one, "2")
            async with asyncio.timeout(5):
                while "bye" not in (said := json.loads(await first.recv())):
                    pass
        self.assertEqual(said, {"bye": "out"})

    async def test_somebody_who_isnt_named_doesnt_whoever_gave_them_the_link(self):
        browser = _Browser(self)
        with self.assertLogs("cinema", "INFO") as logs:
            (status, _, told), _, _ = await self._comes_in(browser, "99")
        self.assertEqual((status, browser.kept, self.there.guests.came), (403, {}, set()))
        self.assertNotIn("Sintel", told)
        self.assertNotIn("99", "\n".join(logs.output))
        self.assertIn(f'href="{self.link}in?again"', told)
        self.assertEqual((await browser.get(self.link + "no/thing"))[0], 404)
        self.assertEqual((await self._to_discord(browser, how="in?again"))["prompt"], "consent")
        self.assertEqual((await browser.get(self.link + "film/master.m3u8"))[0], 403)

    async def test_whoever_only_has_the_link_keeps_no_guest_from_the_film(self):
        """However many ask at once, there is room for those who are in."""
        asks, guest = self.there.guests.asks, pass_for(self.there, "1")
        with patch.object(guests, "MOST_STRANGERS", 2):
            two = [_Browser(self) for _ in range(2)]
            backs = [self._back(await self._to_discord(browser)) for browser in two]
            waiting = [asyncio.create_task(browser.get(back)) for browser, back in zip(two, backs)]
            told = [await self._hear(self.reader) for _ in two]             # Fritz thinks about it
            self.assertEqual(asks[None], 2)
            self.assertEqual((await _Browser(self).get(self.link))[0], 0, "the third is hung up on")
            self.assertIn(b"Sintel", await self._raw(self.page, _get(self.link, guest)))
            for n, one in enumerate(told):
                await self._say(self.reader, self.writer, {"n": n, "ask": "is", "asked": one["asked"], "who": "nobody"})
            self.assertEqual([status for status, *_ in await asyncio.gather(*waiting)], [403, 403])
            self.assertEqual((asks[None], (await _Browser(self).get(self.link))[0]), (0, 200))

    async def test_a_code_that_is_nobodys_opens_nothing(self):
        for who, status in (("nobody", 403), ("later", 503)):
            browser = _Browser(self)
            with self.subTest(who):
                self.assertEqual(((await self._comes_in(browser, who))[0][0], browser.kept), (status, {}))
        # What is no code, or their no at Discord, isn't even asked about.
        for said in ({"code": ""}, {"code": "é"}, {"code": "x" * 600}, {"code": "a b"}, {"code": "a\n"}, {"error": "access_denied", "code": ""}):
            browser = _Browser(self)
            with self.subTest(said):
                self.assertEqual((await browser.get(self._back(await self._to_discord(browser), **said)))[0], 403)
        self.assertEqual((await browser.get(self._back(await self._to_discord(browser)), "HEAD"))[0], 404)
        await self._isnt_asked()

    async def test_a_sign_in_ends_in_the_browser_it_began_in(self):
        """An address they were sent back to can be passed on, or sent to
        somebody to sign them in as somebody else."""
        one, other = _Browser(self), _Browser(self)
        question, others = await self._to_discord(one), await self._to_discord(other)
        word = self.link.strip("/")
        for browser, back in ((_Browser(self), self._back(question)), (other, self._back(question)), (one, self._back(others)),
                              (one, self._back(question, state=word)), (one, self._back(question, state=word + ".")),
                              (one, self._back(question, state=word + ".é")), (one, self._back(question, iss="https://discord.test"))):
            with self.subTest(back[-60:]):
                self.assertEqual((await browser.get(back))[0], 400)
        with patch.object(guests, "SIGN_IN_S", -1):
            self.assertEqual((await one.get(self._back(question)))[0], 400)
        with patch.object(self.there.guests, "_clock", lambda: time.time() - 60):
            self.assertEqual((await one.get(self._back(question)))[0], 400)
        # A neighbour's page can't set a cookie of that name, but one that has
        # an odd blank before it: to Python they are the same.
        for blank in ("\xa0", "\x85"):
            planted = _Browser(self)
            planted.kept = {blank + name: value for name, value in one.kept.items()}
            with self.subTest(blank):
                self.assertEqual((await planted.get(self._back(question)))[0], 400)
        await self._isnt_asked()
        answer, _ = await asyncio.gather(one.get(self._back(question)), self._asked("1"))
        self.assertEqual(answer[0], 303)
        self.assertEqual((await one.get(self._back(question)))[0], 400, "and once")

    async def test_a_pass_is_for_its_own_evening(self):
        other = await self._open(self.reader, self.writer, title="Another")
        browser, borrowed = _Browser(self), _Browser(self)
        await self._comes_in(browser, "1")
        [token] = browser.kept.values()
        for kept in ({f"__Host-pass-{other['room']}": token}, dict(browser.kept), {f"__Host-pass-{other['room']}": ""},
                     {f"__Host-pass-{other['room']}": "é"}, {f"__Host-pass-{other['room']}": "x" * 43}):
            borrowed.kept = kept
            with self.subTest(kept):
                self.assertNotIn("Another", (await borrowed.get(other["path"]))[2])
                self.assertEqual((await borrowed.get(other["path"] + "film/master.m3u8"))[0], 403)
        # A sign-in at the one isn't one at the other either.
        question = await self._to_discord(browser)
        browser.kept[f"__Host-in-{other['room']}"] = browser.kept[f"__Host-in-{self.room['room']}"]
        state = other["path"].strip("/") + "." + question["state"].partition(".")[2]
        self.assertEqual((await browser.get(self._back(question, state=state)))[0], 400)
        # Somebody at both has both.
        await self._comes_in(browser, "1", other["path"])
        self.assertIn("Another", (await browser.get(other["path"]))[2])
        self.assertIn("Sintel", (await browser.get(self.link))[2])

    async def test_nobody_comes_in_once_the_evening_is_over(self):
        browser, late = _Browser(self), _Browser(self)
        await self._comes_in(browser, "1")
        question = await self._to_discord(late)
        coming = asyncio.create_task(late.get(self._back(question)))
        told = await self._hear(self.reader)
        await self._say(self.reader, self.writer, {"n": 5, "ask": "end", "room": self.room["room"]})
        await self._say(self.reader, self.writer, {"n": 6, "ask": "is", "asked": told["asked"], "who": "2"})
        self.assertEqual(await coming, (0, {}, ""))
        for path in (self.link, self.link + "in", self.link + "film/master.m3u8", self._back(question)):
            self.assertEqual((await browser.get(path))[0], 0)

    async def test_without_fritz_they_are_told_to_wait_and_his_answers_are_looked_at(self):
        browser = _Browser(self)
        question = await self._to_discord(browser)
        coming = asyncio.create_task(browser.get(self._back(question)))
        asked = (await self._hear(self.reader))["asked"]
        for no in ({"asked": "x", "who": "1"}, {"asked": [], "who": "1"}, {"who": "1"}, {"asked": asked}, {"asked": asked, "who": 1},
                   {"asked": asked, "who": "1\n"}, {"asked": asked, "who": "somebody"}):
            self.assertEqual(list(await self._say(self.reader, self.writer, {"n": 8, "ask": "is", **no})), ["n", "no"])
        self.assertFalse(coming.done())
        self.writer.close()
        self.assertEqual((await coming)[0], 503)
        self.assertEqual((await browser.get(self._back(await self._to_discord(browser))))[0], 503)
        # One who is started again meanwhile doesn't know what the other was asked.
        self.reader, self.writer, _ = await self._line()
        question = await self._to_discord(browser)
        coming = asyncio.create_task(browser.get(self._back(question)))
        asked = (await self._hear(self.reader))["asked"]
        self.reader, self.writer, _ = await self._line()
        self.assertEqual((await coming)[0], 503)
        self.assertEqual(list(await self._say(self.reader, self.writer, {"n": 1, "ask": "is", "asked": asked, "who": "1"})), ["n", "no"])
        with patch.object(talk, "WHO_S", 0.1):
            self.assertEqual((await browser.get(self._back(await self._to_discord(browser))))[0], 503)
        await self._hear(self.reader)
        with patch.object(talk, "MOST_AT_THE_DOOR", 0):
            self.assertEqual((await browser.get(self._back(await self._to_discord(browser))))[0], 503)
        await self._isnt_asked()

    async def test_he_is_asked_so_often_in_ten_minutes_and_no_more(self):
        """One sign-in can be tried again and again with codes made up."""
        browser = _Browser(self)
        question = await self._to_discord(browser)
        its = self.run_.get_coro().cr_frame.f_locals["talk"]
        now = asyncio.get_running_loop().time()
        its._asked.extend([now - talk.WITHIN_S + 60] + [now] * (talk.MOST_ASKED - 1))
        self.assertEqual((await browser.get(self._back(question)))[0], 503)
        await self._isnt_asked()
        its._asked[0] = now - talk.WITHIN_S - 1
        self.assertEqual((await self._comes_in(browser, "1"))[0][0], 303)
        self.assertEqual((await browser.get(self._back(await self._to_discord(browser))))[0], 503)

    async def test_another_list_lets_others_in_and_puts_out_who_isnt_on_it(self):
        one, two, new = _Browser(self), _Browser(self), _Browser(self)
        await self._comes_in(one, "1")
        await self._comes_in(two, "2")
        self.assertEqual((await self._comes_in(new, "3"))[0][0], 403)
        for no in ({"people": [], "hosts": []}, {"people": ["1"], "hosts": ["2"]}, {"people": ["x"], "hosts": []}, {"people": ["1"], "hosts": [], "room": "x"}):
            self.assertEqual(list(await self._say(self.reader, self.writer, {"n": 7, "ask": "name", "room": self.room["room"], **no})), ["n", "no"])
        yes = await self._say(self.reader, self.writer, {"n": 7, "ask": "name", "room": self.room["room"], "people": ["1", "3"], "hosts": []})
        self.assertEqual((yes["yes"]["path"], yes["yes"]["came"]), (self.link, 2))
        self.assertEqual((await self._comes_in(new, "3"))[0][0], 303)
        for browser, inside in ((one, True), (two, False), (new, True)):
            self.assertEqual("Sintel" in (await browser.get(self.link))[2], inside)

    def test_a_person_has_so_many_browsers_and_the_oldest_goes(self):
        here = guests.Guests(frozenset({"1", "2"}), frozenset())
        self.assertIsNone(here.let_in("3"))
        others = here.let_in("2")
        first, *more = [here.let_in("1") for _ in range(guests.MOST_DEVICES + 1)]
        self.assertIsNone(here.shown(first))
        self.assertEqual({here.shown(one)[1] for one in more}, {"1"})
        self.assertEqual(here.shown(others)[1], "2")
        self.assertNotIn(others, repr(vars(here)))
        here.send_home()
        self.assertIsNone(here.shown(others))

    def test_a_room_has_a_door(self):
        for app, address in (("", None), (4711, None), ("x", None), ("1\n", None), ("٣", None), *(("4711", bad) for bad in (
                None, "", "https://", "https://cinema", "http://cinema.test", "https://cinema.test/", "https://cinema.test/x", "https://a@cinema.test",
                "https://cinema.test:", "https://cinema.test:x", "https://cinema.test\n", "https://.test", "https://" + "a." * 130 + "test",
                "http://127.0.0.1", "http://127.0.0.2:80", "https://cinema.test?x", "javascript:x"))):
            with self.subTest((app, address)), self.assertRaises(rooms.No):
                rooms.Rooms().open("Sintel", ["1"], [], time.time() + 60, app, address or DOOR["address"] if app != "4711" else address)
        for address in ("https://cinema.test", "https://a-b.c.example.org:8443", "http://127.0.0.1:8377"):
            self.assertEqual(rooms.Rooms().open("Sintel", ["1"], [], time.time() + 60, "4711", address).address, address)


class TestThePage(_Running):
    """What a browser gets of the page a film is watched on: the HTML around
    it, and the files that were built."""
    async def _browsers(self, title="Sintel"):
        """One of somebody who is in, and a stranger's who has the link."""
        reader, writer, _ = await self._line()
        room = _rooms_of(self.run_).of((await self._open(reader, writer, title=title))["room"])
        there, stranger = _Browser(self), _Browser(self)
        name, _, value = pass_for(room).removeprefix("Cookie: ").partition("=")
        there.kept[name] = value
        return room, there, stranger

    async def test_a_stranger_has_its_look_and_nothing_that_runs(self):
        room, there, stranger = await self._browsers()
        for name, kind in (("look.css", "text/css; charset=utf-8"), ("mark.svg", "image/svg+xml"), ("space-mono.woff2", "font/woff2"),
                           ("licences.txt", "text/plain; charset=utf-8")):
            status, headers, body = await stranger.get(f"{room.path}site/{name}")
            self.assertEqual((status, headers["content-type"], body), (200, kind, f"/* {name} */"))
        self.assertEqual((await stranger.get(room.path + "site/watch.js"))[0], 403)
        self.assertEqual((await there.get(room.path + "site/watch.js"))[::2], (200, "/* watch.js */"))
        room.guests.send_home()
        self.assertEqual((await there.get(room.path + "site/watch.js"))[0], 403)

    async def test_it_has_what_was_built_and_no_other_file(self):
        room, there, _ = await self._browsers()
        (self.folder / "secret.txt").write_text("not for them")
        (self.folder / "site/late.js").write_text("nor this, as it runs already")
        for name in ("", "watch.js.map", "late.js", "nothing.js", "../secret.txt", "%2e%2e/secret.txt", "..%2fsecret.txt", "..\\secret.txt", "./watch.js",
                     "/watch.js", "WATCH.JS", "watch.js/", "watch.js%00"):
            with self.subTest(name):
                self.assertEqual((await there.get(f"{room.path}site/{name}"))[0], 404)

    async def test_what_a_page_may_do(self):
        """The door runs nothing. The film's page runs what is from here, and
        talks to nobody else."""
        room, there, stranger = await self._browsers()
        may = {}
        for browser in (there, stranger):
            _, headers, body = await browser.get(room.path)
            may[browser] = dict(one.partition(" ")[::2] for one in headers["content-security-policy"].split("; "))
            self.assertEqual("<script" in body, browser is there)
            self.assertNotRegex(body, r"<style|style=|\son\w+=|https?://")
            for address in re.findall(r'(?:src|href)="([^"]*)"', body):
                self.assertTrue(address.startswith(room.path), address)
        look = {"default-src": "'none'", "base-uri": "'none'", "form-action": "'none'", "frame-ancestors": "'none'",
                "style-src": "'self'", "font-src": "'self'", "img-src": "'self'"}
        self.assertEqual(may[stranger], look)
        self.assertEqual(may[there], {**look, "script-src": "'self'", "media-src": "'self' blob: data:", "connect-src": "'self' wss://cinema.test"})
        _, headers, _ = await there.get(room.path + "site/watch.js")
        self.assertEqual(headers["content-security-policy"], page._NOTHING_AT_ALL)

    async def test_a_films_name_is_words_to_it(self):
        title = """<script>"it's" & {that}</script>"""
        room, there, stranger = await self._browsers(title)
        _, _, body = await there.get(room.path)
        self.assertEqual((body.count("<script"), body.count(html.escape(title))), (1, 2))
        self.assertNotIn("script>&quot;", (await stranger.get(room.path))[2])


class TestAPageThatIsntBuilt(_Running):
    def _site(self):
        return self.folder / "nowhere"

    async def test_they_are_told_and_still_come_in(self):
        reader, writer, _ = await self._line()
        room = _rooms_of(self.run_).of((await self._open(reader, writer))["room"])
        browser = _Browser(self)
        self.assertEqual((await browser.get(room.path))[0], 200)
        name, _, value = pass_for(room).removeprefix("Cookie: ").partition("=")
        browser.kept[name] = value
        status, _, body = await browser.get(room.path)
        self.assertEqual(status, 503)
        self.assertIn("without the page", body)


class TestWhatOnePersonHas(_Running):
    """Of the film, with a pass."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.reader, self.writer, _ = await self._line()

    async def _shown(self, **goes):
        film = await self._cut(self.reader, self.writer, **goes)
        said = await self._open(self.reader, self.writer, film=film["film"])
        room = _rooms_of(self.run_).of(said["room"])
        return room, said["path"] + "film/", next(iter(self.films))

    async def _asks(self, path, *cookie):
        said = await self._raw(self.page, _get(path, "Connection: close", *cookie))
        return int(said.split(b" ")[1]) if said else 0

    async def _begun(self, path, cookie):
        """One that waits, or doesn't take what it is sent."""
        answer, asks = await asyncio.open_connection("127.0.0.1", self.page)
        self.addAsyncCleanup(self._closed, asks)
        asks.write(_get(path, cookie))
        return answer, asks

    async def _until(self, so):
        for _ in range(300):
            if so():
                return
            await asyncio.sleep(0.02)
        self.fail("it never came to that")

    async def test_whoever_is_taken_off_the_list_has_no_more_of_it(self):
        room, at, film = await self._shown()
        lane, rung = film.rung("small")
        await self._until(lambda: lane.finished)
        big = film.folder / "big"
        big.write_bytes(b"x" * 30_000_000)
        rung.pieces[0] = type(rung.pieces[0])(big, 0, 30_000_000)
        one, two = pass_for(room, "1"), pass_for(room, "2")
        (ones, _), (twos, _) = [await self._begun(at + "small/0.m4s", cookie) for cookie in (one, two)]
        got = [len(await answer.read(100_000)) for answer in (ones, twos)]
        await self._say(self.reader, self.writer, {"n": 3, "ask": "name", "room": room.id, "people": ["1"], "hosts": []})
        for i, answer in enumerate((ones, twos)):
            try:
                while some := await asyncio.wait_for(answer.read(1_000_000), 10):
                    got[i] += len(some)
                    if got[i] > 30_000_000:                          # with its headers
                        break
            except ConnectionError:
                pass
        self.assertGreater(got[0], 30_000_000)
        self.assertLess(got[1], 30_000_000)
        self.assertEqual([await self._asks(at + "small/0.m4s", cookie) for cookie in (two, "Cookie: x=y")], [403, 403])

    async def test_one_who_takes_nothing_more_is_out_as_well(self):
        room, at, film = await self._shown()
        lane, rung = film.rung("small")
        await self._until(lambda: lane.finished)
        big = film.folder / "big"
        big.write_bytes(b"x" * 30_000_000)
        rung.pieces[0] = type(rung.pieces[0])(big, 0, 30_000_000)
        for person in ("1", "2"):
            answer, _ = await self._begun(at + "small/0.m4s", pass_for(room, person))
            await answer.read(1000)
        # Until nothing more goes: a line that still moves looks for itself.
        before = -1
        while before != room.served:
            before = room.served
            await asyncio.sleep(0.3)
        self.assertLess(before, 60_000_000)
        self.assertEqual(len(room.guests.lines), 2)
        room.guests.name(frozenset({"1"}), frozenset())
        await asyncio.wait_for(self._until(lambda: len(room.guests.lines) == 1), 5)

    async def test_nobody_holds_a_line_by_taking_no_answer(self):
        room, at, film = await self._shown()
        with patch.object(page, "STALLED_S", 0.5):
            for path in (room.path, at + "small.m3u8"):
                asks = socket.create_connection(("127.0.0.1", self.page))
                self.addCleanup(asks.close)
                asks.setblocking(False)
                more, gone = _get(path, pass_for(room, "1")) * 200, False
                until = time.monotonic() + 15
                while not gone and time.monotonic() < until:
                    try:
                        asks.send(more)
                    except BlockingIOError:
                        pass
                    except ConnectionError:
                        gone = True
                    await asyncio.sleep(0.005)
                with self.subTest(path[-10:]):
                    self.assertTrue(gone)
        await self._until(lambda: not room.guests.asks["1"])

    async def test_whoever_is_taken_off_while_waiting_for_a_piece_doesnt_get_it(self):
        keys = list(range(0, 300, 5))
        room, at, film = await self._shown(lasts=300.0, keys=keys, slow={"made": 0.1}, more={"lasts": 300.0})
        answer, _ = await self._begun(at + "small/59.m4s", pass_for(room, "2"))
        await self._until(lambda: room.guests.asks["2"])
        room.guests.name(frozenset({"1"}), frozenset())
        got = b""
        try:
            got = await asyncio.wait_for(answer.read(), 15)
        except ConnectionError:
            pass
        self.assertEqual(got, b"")

    async def test_one_person_has_so_much_at_once_and_another_theirs(self):
        room, at, film = await self._shown(lasts=300.0, keys=list(range(0, 300, 5)), slow={"made": 0.5}, more={"lasts": 300.0})
        # What they wait for won't come: so it is their hanging up that ends it.
        with patch.object(guests, "MOST_ASKS", 2), patch.object(film.rung("small")[0], "want"), patch.object(page, "YET_S", 60):
            held = [await self._begun(at + "small/59.m4s", pass_for(room, "1")) for _ in range(2)]
            await self._until(lambda: room.guests.asks["1"] == 2)
            self.assertEqual(await self._asks(at + "master.m3u8", pass_for(room, "1")), 503)
            self.assertEqual(await self._asks(at + "master.m3u8", pass_for(room, "2")), 200)
            for _, asks in held:
                asks.close()
            await self._until(lambda: not room.guests.asks["1"])     # nobody waits any more, so nothing is held
            self.assertEqual(await self._asks(at + "master.m3u8", pass_for(room, "1")), 200)

    async def test_one_person_has_so_much_altogether(self):
        room, at, film = await self._shown()
        self.assertEqual(await self._asks(at + "small/0.m4s", pass_for(room, "1")), 200)
        self.assertGreater(room.guests.taken["1"], 0)
        room.guests.taken["1"] = guests.ENOUGH * max(film.order.needs, film.order.size)
        self.assertEqual(await self._asks(at + "small/0.m4s", pass_for(room, "1")), 403)
        self.assertEqual(await self._asks(at + "small/0.m4s", pass_for(room, "2")), 200)

    async def test_one_person_waits_for_one_piece_of_a_lane_and_it_is_the_last_they_asked_for(self):
        room, at, film = await self._shown(lasts=300.0, keys=list(range(0, 300, 5)), slow={"made": 0.3}, more={"lasts": 300.0})
        lane, _ = film.rung("small")
        wanted = []
        with patch.object(lane, "want", side_effect=lambda k, who: wanted.append((k, who))):
            await self._begun(at + "small/40.m4s", pass_for(room, "1"))
            await self._until(lambda: wanted)
            await self._begun(at + "large/50.m4s", pass_for(room, "1"))
            await self._begun(at + "small/55.m4s", pass_for(room, "2"))
            await self._until(lambda: {k for k, _ in wanted} == {40, 50, 55})
            del wanted[:]
            await self._until(lambda: len(wanted) > 6)
        self.assertEqual(set(wanted), {(50, (room.id, "1")), (55, (room.id, "2"))})

    async def test_what_is_cut_already_is_no_wish(self):
        """A phone that plays what there is ends no other's wait."""
        room, at, film = await self._shown(lasts=300.0, keys=list(range(0, 300, 5)), slow={"made": 0.3}, more={"lasts": 300.0})
        lane, rung = film.rung("small")
        await self._until(lambda: 0 in rung.pieces)
        wanted = []
        with patch.object(lane, "want", side_effect=lambda k, who: wanted.append(k)):
            await self._begun(at + "small/40.m4s", pass_for(room, "1"))
            await self._until(lambda: wanted)
            self.assertEqual(await self._asks(at + "small/0.m4s", pass_for(room, "1")), 200)
            del wanted[:]
            await self._until(lambda: wanted)
        self.assertEqual(set(wanted), {40})


HERE = Door("4711", "https://cinema.test")


class TestAskingDiscord(unittest.TestCase):
    def setUp(self):
        self.heard = []
        for name, value in (("_asked", deque()), ("_full", False)):
            put = patch.object(discord_sign_in, name, value)
            put.start()
            self.addCleanup(put.stop)

    def _who(self, *answers, code="a-code"):
        """With one that answers with each of these in turn."""
        left = list(answers)

        def answer(request):
            self.heard.append(request)
            one = left.pop(0)
            if isinstance(one, Exception):
                raise one
            status, said = one
            return httpx.Response(status, **({"json": said} if not isinstance(said, bytes) else {"content": said}))

        with patch.object(httpx, "Client", functools.partial(httpx.Client, transport=httpx.MockTransport(answer))):
            return discord_sign_in.who(HERE, code, "s" * 43)

    TOKEN = (200, {"access_token": "a-token", "token_type": "Bearer", "expires_in": 604800, "refresh_token": "r", "scope": "identify"})

    def test_it_says_who_it_is_and_takes_no_secret(self):
        with self.assertNoLogs("discord_sign_in"):
            self.assertEqual(self._who(self.TOKEN, (200, {"id": "80351110224678912", "username": "x"})), "80351110224678912")
        token, me = self.heard
        self.assertEqual((token.method, str(token.url)), ("POST", "https://discord.com/api/v10/oauth2/token"))
        self.assertEqual(token.headers["content-type"], "application/x-www-form-urlencoded")
        self.assertEqual(parse_qs(token.content.decode()), {
            "client_id": ["4711"], "grant_type": ["authorization_code"], "code": ["a-code"], "redirect_uri": ["https://cinema.test/back"],
            "code_verifier": ["s" * 43]})
        self.assertNotIn("authorization", token.headers)
        self.assertEqual((me.method, str(me.url), me.headers["authorization"]), ("GET", "https://discord.com/api/v10/users/@me", "Bearer a-token"))

    def test_a_code_that_is_nobodys(self):
        with self.assertNoLogs("discord_sign_in"):
            self.assertIsNone(self._who((400, {"error": "invalid_grant", "error_description": "Invalid \"code\" in request."})))

    def test_while_it_cant_be_asked_they_wait(self):
        for answers in ([(401, {"error": "invalid_client"})], [(400, {"error": "invalid_request"})], [(429, {"message": "x"})], [(500, b"<html>")],
                        [(200, [])], [(200, {})], [(200, {"access_token": 5})], [httpx.ConnectError("a-code")], [httpx.ReadTimeout("x")],
                        [(302, b"")], [(400, {"error": ["a-code"]})], [(400, {"error": "a-code\n"})],
                        [self.TOKEN, (401, {})], [self.TOKEN, (200, {})], [self.TOKEN, (200, {"id": 5})], [self.TOKEN, (200, {"id": "x"})],
                        [self.TOKEN, (200, b"")], [self.TOKEN, httpx.ReadError("a-token")]):
            with self.subTest(answers[-1]), self.assertLogs("discord_sign_in", "WARNING") as logs, self.assertRaises(Later):
                self._who(*answers)
            for private in ("a-code", "a-token", "s" * 43):
                self.assertNotIn(private, "\n".join(logs.output))
        with self.assertLogs("discord_sign_in", "WARNING") as logs, self.assertRaises(Later):
            self._who((401, {"error": "invalid_client"}))
        self.assertIn("401, invalid_client", logs.output[0], "what the owner has to look up")

    def test_a_stranger_with_the_link_cant_have_discord_asked_for_ever(self):
        nobodys = (400, {"error": "invalid_grant"})
        with patch.object(discord_sign_in, "MOST", 3), patch.object(discord_sign_in.time, "monotonic", lambda: self.now):
            self.now = 1000.0
            for _ in range(3):
                self.assertIsNone(self._who(nobodys))
            with self.assertLogs("discord_sign_in", "WARNING") as logs:
                for _ in range(50):
                    with self.assertRaises(Later):
                        self._who(nobodys)
            self.assertEqual((len(logs.output), len(self.heard)), (1, 3), "said once, or they would fill his log")
            self.now += discord_sign_in.WITHIN_S + 1
            self.assertIsNone(self._who(nobodys))

    def test_they_mean_the_same_address(self):
        self.assertEqual(discord_sign_in.BACK, guests.BACK)


if __name__ == "__main__":
    unittest.main()
