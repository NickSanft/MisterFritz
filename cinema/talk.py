"""What Fritz says to the cinema, and what it tells him.

A line of JSON each way, over a socket that never leaves this PC. The desk app
made a word as it started and gave it to them both. Neither ever says it: his
first line has a proof that he knows it, made for that line alone, and the
answer has the cinema's own, as another program might be at this port while the
cinema is off. Nothing is said to anybody without the word: a wrong proof, none
within `PATIENCE`, or something that isn't a line of JSON (a browser's request,
say), and the line is hung up without an answer.

    he:   {"speaks": 5, "at": 1767000000, "once": "…", "proof": "…"}
    it:   {"speaks": 5, "proof": "…", "pid": 4711, "rooms": […], "films": […], "over": […]}
    he:   {"n": 6, "ask": "cut", "handles": [644, 648, 652], "key": "1", …}
    it:   {"n": 6, "yes": {"film": "…", "done": {"original": 0.02, …}, …}}
    he:   {"n": 7, "ask": "open", "film": "…", "title": "…", "people": ["…"], "hosts": [], "until": 1767000000,
           "app": "…", "address": "https://…", "poster": "…"}
    it:   {"n": 7, "yes": {"room": "…", "path": "/…/"}}      or   {"n": 7, "no": "why"}
    he:   {"n": 8, "ask": "name", "room": "…", "people": ["…"], "hosts": []}
    it:   {"told": "over", "room": "…", "why": "time", "came": 3, "served": 0}
    it:   {"told": "who", "asked": "…", "room": "…", "code": "…", "secret": "…"}
    he:   {"n": 9, "ask": "is", "asked": "…", "who": "…"}

A film comes as handles of Windows' own: the box can open none of the owner's
files, so he opens it, for reading, and hands it into this process, whose
number the welcome says. `order.py` has the rest of what a cut is.

A guest comes back from Discord with a code. The cinema can't ask Discord whose
it is, so he does, and says so: one of Discord's numbers, "nobody", or "later"
where he can't ask just now.

He keeps the line open, as the cinema has no way to call him: its box lets
nothing out. A new line with the word takes the place of the one before, which
belongs to a Fritz who has been started again.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import socket
import time
from collections import deque
from dataclasses import asdict
from typing import Callable

from . import SPEAKS
from .films import Films
from .rooms import No, Over, Room, Rooms

logger = logging.getLogger(__name__)

PATIENCE = 5.0          # for his first line
FRESH = 10              # seconds a proof of his is good for, once
MOST_STRANGERS = 20     # who haven't said their first line yet
LINE_BYTES = 256 * 1024     # there is a poster in one of his
UNTOLD = 50             # evenings that ended while nobody was on the line
WHO_S = 25.0            # for him to ask Discord who somebody is
MOST_AT_THE_DOOR = 20   # whom he is asked about at once: they are all called in the same minute
MOST_ASKED = 100        # and in WITHIN_S: he has Discord asked about no more
WITHIN_S = 600.0
_HEX = re.compile(r"[0-9a-f]{64}")
_WHO = re.compile(r"[0-9]{1,20}|nobody|later")


class Later(Exception):
    """Nobody can say just now who that is."""


def _said(room: Room) -> dict:
    """A room as he is told of it: he knows its film and its people."""
    return {"room": room.id, "path": room.path, "until": room.until, "came": len(room.guests.came), "served": room.served,
            "film": room.film.id if room.film else None}


def proof(word: bytes, *said: object) -> str:
    """That whoever says this knows the word. `cinema_line` has the same."""
    return hmac.new(word, "|".join(str(one) for one in said).encode("ascii"), hashlib.sha256).hexdigest()


class Talk:
    def __init__(self, word: str, rooms: Rooms, films: Films) -> None:
        if len(word) < 32:
            raise ValueError("the word is too short to keep anybody out")
        self._word = word.encode("utf-8")
        self._rooms, self._films = rooms, films
        self._line: asyncio.StreamWriter | None = None
        self._strangers = 0
        self._used: dict[str, int] = {}             # his proofs of the last FRESH seconds
        self._untold: deque[Over] = deque(maxlen=UNTOLD)
        self._at_the_door: dict[str, asyncio.Future[str]] = {}      # whom he is asked about
        self._asked: deque[float] = deque(maxlen=MOST_ASKED)        # when, of the last so many
        self._changed = asyncio.Event()

    async def listen(self, door: socket.socket) -> asyncio.Server:
        return await asyncio.start_server(self._met, sock=door, limit=LINE_BYTES)

    # ── One line ───────────────────────────────────────────────────────────

    async def _met(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._strangers >= MOST_STRANGERS:
            writer.transport.abort()
            return
        self._strangers += 1
        try:
            once = await self._knows_the_word(reader)
        finally:
            self._strangers -= 1
        if once is None:
            writer.transport.abort()
            return
        try:
            before, self._line = self._line, writer
            if before is not None:
                before.transport.abort()
                self._nobody_answers()
            self._say(writer, {"speaks": SPEAKS, "proof": proof(self._word, "cinema", once), "pid": os.getpid(),
                               **self._how(), "over": [asdict(o) for o in self._untold]})
            self._untold.clear()
            logger.info("Fritz is on the line.")
            while line := await reader.readline():
                self._say(writer, self._answer(line))
                await writer.drain()
        except (ConnectionError, ValueError):        # ValueError: a line past LINE_BYTES, or one that isn't JSON
            pass
        finally:
            if self._line is writer:
                self._line = None
                logger.info("Fritz has hung up.")
                self._nobody_answers()
            writer.close()

    async def _knows_the_word(self, reader: asyncio.StreamReader) -> str | None:
        """What his proof was made with, if it is one."""
        try:
            first = json.loads(await asyncio.wait_for(reader.readline(), PATIENCE))
        except (TimeoutError, ValueError, ConnectionError, RecursionError):
            return None
        if not isinstance(first, dict):
            return None
        at, once, his = first.get("at"), first.get("once"), first.get("proof")
        if type(at) is not int or not all(isinstance(one, str) and _HEX.fullmatch(one) for one in (once, his)):
            return None
        now = int(time.time())
        if not hmac.compare_digest(his, proof(self._word, "fritz", at, once)) or abs(now - at) > FRESH or once in self._used:
            return None
        self._used = {one: when for one, when in self._used.items() if abs(now - when) <= FRESH} | {once: at}
        if first.get("speaks") != SPEAKS:
            logger.warning("Fritz speaks %r and the cinema %d: one of them wants starting again.", first.get("speaks"), SPEAKS)
        return once

    @staticmethod
    def _say(writer: asyncio.StreamWriter, what: dict) -> None:
        writer.write(json.dumps(what).encode("ascii") + b"\n")

    def _answer(self, line: bytes) -> dict:
        try:
            said = json.loads(line)
        except RecursionError:
            raise ValueError("nested past reading") from None
        if not isinstance(said, dict):
            raise ValueError("not an object")
        n = said.get("n")
        try:
            return {"n": n, "yes": self._do(said)}
        except No as e:
            return {"n": n, "no": str(e)}

    def _how(self) -> dict:
        return {"rooms": [_said(r) for r in self._rooms], "films": [f.said() for f in self._films]}

    def _do(self, said: dict) -> dict:
        match said.get("ask"):
            case "space":
                return {"bytes": self._films.space()}
            case "cut":
                film = self._films.cut(said, [room.film for room in self._rooms])
                self._changed.set()
                logger.info("A film is being cut: %d of its lanes.", len(film.lanes))
                return film.said()
            case "drop":
                film = self._films.of(said.get("film"))
                if any(room.film is film for room in self._rooms):
                    raise No("a room shows that film")
                self._films.drop(film.id)
                return {"film": film.id}
            case "open":
                film = None if said.get("film") is None else self._films.of(said["film"])
                room = self._rooms.open(said.get("title"), said.get("people"), said.get("hosts"), said.get("until"),
                                        said.get("app"), said.get("address"), film, said.get("poster"))
                self._changed.set()
                logger.info("A room is open: %d may come.", len(room.guests.people))
                return _said(room)
            case "name":
                room = self._rooms.name(said.get("room"), said.get("people"), said.get("hosts"))
                logger.info("A room has another list: %d may come.", len(room.guests.people))
                return _said(room)
            case "is":
                return self._told_who(said.get("asked"), said.get("who"))
            case "how":
                return self._how()
            case "end":
                [over] = self._ending(lambda: [self._rooms.end(said.get("room"))], said.get("keep") is True)
                self._changed.set()
                logger.info("A room has ended (%s): %d came.", over.why, over.came)
                return asdict(over)
            case _:
                raise No("the cinema doesn't know that word")

    def _ending(self, end: Callable[[], list[Over]], keep: bool = False) -> list[Over]:
        """End rooms, and with each its film, unless another shows it too, or
        it is to be kept: nobody came to that evening."""
        shown = {room.film for room in self._rooms}
        over = end()
        for film in () if keep else shown - {room.film for room in self._rooms} - {None}:
            self._films.drop(film.id)
        return over

    # ── Who somebody is ────────────────────────────────────────────────────

    async def who(self, room: Room, code: str, secret: str) -> str | None:
        """Discord's number for whoever came back with that code; None if it
        is nobody's. Later while he can't say, or too many want to know."""
        if self._line is None or self._line.transport.is_closing() or len(self._at_the_door) >= MOST_AT_THE_DOOR:
            raise Later
        loop = asyncio.get_running_loop()
        if len(self._asked) == self._asked.maxlen and loop.time() - self._asked[0] < WITHIN_S:
            raise Later
        self._asked.append(loop.time())
        asked = secrets.token_hex(8)
        answer = self._at_the_door[asked] = loop.create_future()
        try:
            self._say(self._line, {"told": "who", "asked": asked, "room": room.id, "code": code, "secret": secret})
            who = await asyncio.wait_for(answer, WHO_S)
        except TimeoutError:
            raise Later from None
        finally:
            del self._at_the_door[asked]
        if who == "later":
            raise Later
        return None if who == "nobody" else who

    def _told_who(self, asked: object, who: object) -> dict:
        answer = self._at_the_door.get(asked) if isinstance(asked, str) else None
        if answer is None or answer.done():
            raise No("nobody waits for that any more")
        if not isinstance(who, str) or not _WHO.fullmatch(who):
            raise No("that is nobody")
        answer.set_result(who)
        return {"asked": asked}

    def _nobody_answers(self) -> None:
        """He was asked over a line that is gone."""
        for answer in self._at_the_door.values():
            if not answer.done():
                answer.set_result("later")

    # ── What it tells him by itself ────────────────────────────────────────

    def _tell(self, over: Over) -> None:
        logger.info("A room has ended (%s): %d came.", over.why, over.came)
        if self._line is not None and not self._line.transport.is_closing():
            self._say(self._line, {"told": "over", **asdict(over)})
        else:
            self._untold.append(over)

    async def keep_time(self) -> None:
        """End each evening at its hour, or once nobody watches any more, and
        delete a film no evening shows. While there is neither it sleeps."""
        while True:
            self._changed.clear()
            left = min((one for one in (self._rooms.left(), self._films.left()) if one is not None), default=None)
            try:
                await asyncio.wait_for(self._changed.wait(), left)
            except TimeoutError:
                for over in self._ending(self._rooms.run_out):
                    self._tell(over)
                self._films.run_out(room.film for room in self._rooms)

    async def close(self) -> None:
        """The cinema stops: he is told what ends with it."""
        for over in self._rooms.end_all("stopping"):
            self._tell(over)
        if self._line is not None:
            self._line.close()
