"""What a page and the cinema say to each other while the film is on.

A line of JSON each way, over a WebSocket at the evening's link that only
somebody with a pass gets (`page.py`). The other end is
desktop/src/cinema/inStep.ts.

    page:    {"t": 12.5}                                what time is it? By its own clock it is 12.5
    cinema:  {"t": 12.5, "came": 731.02, "now": 731.03}
    cinema:  {"at": 63.2, "since": 730.4, "plays": true, "place": 3, "lasts": 888.03, "for": 0,
              "here": 3, "named": 5, "holds": false, "host": false, "anyone": false, "wait": false}
    page:    {"is": "ready", "place": 3}                it can play on from there
    page:    {"is": "stalled"}      {"is": "out"}       its line is slow; its person has stopped it
    page:    {"do": "play"}         {"do": "pause"}     {"do": "seek", "at": 120.5}
    page:    {"do": "anyone", "on": true}               {"do": "wait", "on": true}
    cinema:  {"bye": "over"}                            and the page hangs up

The film is `now - since` past `at` where it runs, and at `at` where `since` is
null; `plays` with no `since` is a start that waits, `for` so many. `here` are
so many of the `named`: nobody here knows their names (`guests.py`). It is
goodbye when the evening is "over", their pass is none any more ("out"), they
have too many pages open ("elsewhere") or this one makes no sense ("odd").

A page is told where the film is whenever that is something else, and only the
last of it. Whoever takes nothing for a while hears where the film is by then,
and not where it was, and nobody else waits meanwhile.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
from typing import Awaitable, Callable

from .clock import Clock, Follower
from .rooms import Room, Rooms

MOST_PAGES = 8          # of one person's at once
SAYS_A_SECOND, SAYS_AT_ONCE = 20, 60
QUIET_S = 150.0         # one that says nothing for so long is gone: it asks for the time far oftener
TAKES_S = 30.0          # and so is one that takes nothing
BEAT_S = 10.0           # the clock is looked at, whatever happens
COUNT_S = 1.0           # how many are here or waited for is said no oftener, where nothing else is new
_COUNTS = {"for": 0, "here": 0}
BYE_S = 1.5             # for a page to hang up by itself: whoever does it first may lose what is on its way.
                        # Less than the cinema has to close in (`page.server`)

Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]


async def follow(rooms: Rooms, room: Room, there: bytes, person: str, line: asyncio.Transport, receive: Receive, send: Send) -> None:
    """Keep one page in step, until it is gone or has to go."""
    one = room.clock.follow(person, MOST_PAGES)
    both = [asyncio.ensure_future(_hears(room, there, one, receive)), asyncio.ensure_future(_tells(rooms, room, there, one, send))]
    try:
        try:
            await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
        finally:
            room.clock.leave(one)
        if one.bye:
            await asyncio.wait(both, timeout=BYE_S)
    finally:
        line.abort()
        for ended in both:
            ended.cancel()
        for ended in await asyncio.gather(*both, return_exceptions=True):
            if isinstance(ended, Exception):
                raise ended


# ── What it says ───────────────────────────────────────────────────────────


async def _hears(room: Room, there: bytes, one: Follower, receive: Receive) -> None:
    clock, spent, before = room.clock, 0.0, 0.0
    while (said := await receive())["type"] == "websocket.receive":
        if one.bye:
            continue
        if not room.guests.good(there):     # who takes nothing hasn't been told yet
            one.bye = "out"
            one.woken.set()
            continue
        now = one.heard = clock.now()
        spent, before = max(0.0, spent - (now - before) * SAYS_A_SECOND) + 1, now
        try:
            if spent > SAYS_AT_ONCE:
                raise ValueError("more than a page has to say")
            _heard(room, one, json.loads(said.get("text") or ""), now)
        except (ValueError, OverflowError, RecursionError):
            one.bye = "odd"
            one.woken.set()


def _heard(room: Room, one: Follower, said: object, now: float) -> None:
    """ValueError for what no page of ours says."""
    clock = room.clock
    match said:
        case {"t": int() | float() as t, **more} if not more and type(t) is not bool and 0 <= t < 2**53:
            one.asked.append((t, now))
            one.woken.set()
        case {"is": "ready", "place": int() as place, **more} if not more and type(place) is not bool:
            clock.ready(one, place)
        case {"is": "stalled", **more} if not more:
            clock.stalled(one)
        case {"is": "out", **more} if not more:
            clock.out(one)
        case {"do": str() as do, **more}:
            _hold(clock, do, more, one.person in room.guests.hosts)
        case _:
            raise ValueError("nothing a page says")


def _hold(clock: Clock, do: str, more: dict, host: bool) -> None:
    """Hold the film, if they may. From somebody who may not any more, and
    whose page has yet to hear of it, nothing comes of it."""
    match do, more:
        case ("play" | "pause"), _ if not more:
            act = clock.play if do == "play" else clock.pause
        case "seek", {"at": int() | float() as at} if len(more) == 1 and type(at) is not bool and math.isfinite(at):
            act = functools.partial(clock.seek, float(at))
        case ("anyone" | "wait"), {"on": bool() as on} if len(more) == 1:
            act = functools.partial(clock.let, **{do: on}) if host else None
        case _:
            raise ValueError("nothing to be done")
    if act is not None and (host or clock.anyone):
        act()


# ── What it is told ────────────────────────────────────────────────────────


async def _tells(rooms: Rooms, room: Room, there: bytes, one: Follower, send: Send) -> None:
    clock, told, when = room.clock, {}, 0.0
    while True:
        one.woken.clear()
        try:
            async with asyncio.timeout(TAKES_S):
                if rooms.behind(room.word) is not room:
                    one.bye = "over"
                elif not room.guests.good(there):
                    one.bye = "out"
                if one.bye:
                    await _say(send, {"bye": one.bye})
                    return
                if clock.now() - one.heard > QUIET_S:
                    return
                left = clock.look()
                while one.asked:
                    t, came = one.asked.popleft()
                    await _say(send, {"t": t, "came": round(came, 5), "now": round(clock.now(), 5)})
                says = clock.said(one.person in room.guests.hosts, len(room.guests.people))
                # As a start gathers, that count changes with each of them. What
                # is on a poor line is in the way of the word that matters.
                early = when + COUNT_S - clock.now()
                if says != told and {**says, **_COUNTS} == {**told, **_COUNTS} and early > 0:
                    left = min(left, early)
                elif says != told:
                    told, when = says, clock.now()
                    await _say(send, says)
        except (TimeoutError, OSError):             # they take nothing, or are gone
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(one.woken.wait(), min(left, BEAT_S))


async def _say(send: Send, what: dict) -> None:
    await send({"type": "websocket.send", "text": json.dumps(what)})
