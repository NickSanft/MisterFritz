"""What Fritz says to the cinema, and what it tells him.

A line of JSON each way, over a socket that never leaves this PC. The desk app
made a word as it started and gave it to them both. Neither ever says it: his
first line has a proof that he knows it, made for that line alone, and the
answer has the cinema's own, as another program might be at this port while the
cinema is off. Nothing is said to anybody without the word: a wrong proof, none
within `PATIENCE`, or something that isn't a line of JSON (a browser's request,
say), and the line is hung up without an answer.

    he:   {"speaks": 1, "at": 1767000000, "once": "…", "proof": "…"}
    it:   {"speaks": 1, "proof": "…", "rooms": […], "over": […]}
    he:   {"n": 7, "ask": "open", "title": "…", "people": ["…"], "hosts": [], "until": 1767000000}
    it:   {"n": 7, "yes": {"room": "…", "path": "/…/"}}      or   {"n": 7, "no": "why"}
    it:   {"told": "over", "room": "…", "why": "time", "came": 3, "served": 0}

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
import re
import socket
import time
from collections import deque
from dataclasses import asdict

from . import SPEAKS
from .rooms import No, Over, Room, Rooms

logger = logging.getLogger(__name__)

PATIENCE = 5.0          # for his first line
FRESH = 10              # seconds a proof of his is good for, once
MOST_STRANGERS = 20     # who haven't said their first line yet
LINE_BYTES = 64 * 1024
UNTOLD = 50             # evenings that ended while nobody was on the line
_HEX = re.compile(r"[0-9a-f]{64}")


def _said(room: Room) -> dict:
    """A room as he is told of it: he knows its film and its people."""
    return {"room": room.id, "path": room.path, "until": room.until, "came": len(room.came), "served": room.served}


def proof(word: bytes, *said: object) -> str:
    """That whoever says this knows the word. `cinema_line` has the same."""
    return hmac.new(word, "|".join(str(one) for one in said).encode("ascii"), hashlib.sha256).hexdigest()


class Talk:
    def __init__(self, word: str, rooms: Rooms) -> None:
        if len(word) < 32:
            raise ValueError("the word is too short to keep anybody out")
        self._word = word.encode("utf-8")
        self._rooms = rooms
        self._line: asyncio.StreamWriter | None = None
        self._strangers = 0
        self._used: dict[str, int] = {}             # his proofs of the last FRESH seconds
        self._untold: deque[Over] = deque(maxlen=UNTOLD)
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
            self._say(writer, {"speaks": SPEAKS, "proof": proof(self._word, "cinema", once),
                               "rooms": [_said(r) for r in self._rooms], "over": [asdict(o) for o in self._untold]})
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

    def _do(self, said: dict) -> dict:
        match said.get("ask"):
            case "open":
                room = self._rooms.open(said.get("title"), said.get("people"), said.get("hosts"), said.get("until"))
                self._changed.set()
                logger.info("A room is open: %d may come.", len(room.people))
                return _said(room)
            case "how":
                return {"rooms": [_said(r) for r in self._rooms]}
            case "end":
                over = self._rooms.end(said.get("room"))
                self._changed.set()
                logger.info("A room has ended (%s): %d came.", over.why, over.came)
                return asdict(over)
            case _:
                raise No("the cinema doesn't know that word")

    # ── What it tells him by itself ────────────────────────────────────────

    def _tell(self, over: Over) -> None:
        logger.info("A room has ended (%s): %d came.", over.why, over.came)
        if self._line is not None and not self._line.transport.is_closing():
            self._say(self._line, {"told": "over", **asdict(over)})
        else:
            self._untold.append(over)

    async def keep_time(self) -> None:
        """End each evening at its hour. While there is no room it sleeps."""
        while True:
            self._changed.clear()
            left = self._rooms.left()
            try:
                await asyncio.wait_for(self._changed.wait(), left)
            except TimeoutError:
                for over in self._rooms.run_out():
                    self._tell(over)

    async def close(self) -> None:
        """The cinema stops: he is told what ends with it."""
        for over in self._rooms.end_all("stopping"):
            self._tell(over)
        if self._line is not None:
            self._line.close()
