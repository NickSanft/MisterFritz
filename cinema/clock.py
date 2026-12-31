"""Where an evening's film is, for everybody who watches it.

The cinema's clock is the truth: where the film is, whether it runs, and since
when. Each page works out how far its own clock is off this one, and so where
the film should be (desktop/src/cinema/inStep.ts). This is that clock, and what
moves it; the socket that carries it is in `page.py`.

- **A start is one moment for everybody.** It lies a little ahead, so that word
  of it is with them all by then. And it waits for whoever could play before
  and can't yet from the new place, but not for long: once.
- **A guest who stalls stops nobody.** They catch up by themselves. Only where
  a host has switched on "wait for everyone" does the film stand for them, and
  that ends, too.
- **Nothing here runs by itself.** Whoever has word for a guest looks first
  (`look`), and learns when there is something to look for again. Where nobody
  has looked for a minute, nobody was here, or this PC slept: the film is then
  where they left it.
- **It knows how long nobody has watched.** They have all left, or the film came
  to its end and a page stands there forgotten: the evening is over soon then
  (`rooms.py`), and with it the door is shut.
"""
from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

LEAD_S = 0.3            # from "it runs" to its running: longer than a word takes to most
GATHER_S = 5.0          # a start waits for whoever isn't ready
WAIT_S = 30.0           # and "wait for everyone" for whoever stalls
GONE_S = 60.0           # nobody was here for so long


@dataclass(eq=False)
class Follower:
    """One page that keeps in step. A person may have several."""
    person: str = field(repr=False)
    ready: int | None = None        # the place it can play on from
    counts: bool = False            # it is waited for: it could play once, and wasn't given up on since
    bye: str = ""                   # it has to go, and why (`in_step.py`): nothing it says counts any more
    heard: float = 0.0              # when it last said anything
    woken: asyncio.Event = field(default_factory=asyncio.Event, repr=False)     # there may be word for it
    # When by its own clock it asked for the time, and when by this one that came.
    asked: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=4), repr=False)


class Clock:
    """One evening's. Its times are seconds since it was made."""

    def __init__(self, lasts: float, tick: Callable[[], float] = time.perf_counter) -> None:
        self._tick, self._made = tick, tick()
        self.lasts = lasts              # the film; 0 while there is none
        self.plays = False              # it is wanted to
        self.since: float | None = None  # it runs, since then; None: it stands
        self.at = 0.0                   # and was here at that moment
        self.place = 1                  # goes up with every jump
        self.anyone = False             # may hold it, and not the hosts alone
        self.wait = False               # for everyone
        self.followers: list[Follower] = []
        self._until = 0.0               # then it starts, whoever isn't ready
        self._seen = 0.0                # when anybody last looked
        self._watched: float | None = None      # when the film was last there for somebody; None: it hasn't run yet

    def now(self) -> float:
        return self._tick() - self._made

    def where(self, now: float) -> float:
        return self.at if self.since is None else min(self.lasts, self.at + max(0.0, now - self.since))

    def look(self) -> float:
        """Bring it up to now. In how many seconds there is something to look
        for again, if nothing happens before."""
        now, before = self.now(), self._seen
        self._seen = now
        if self.since is not None:
            if now - before > GONE_S:
                self._stand(before)
                self.plays = False
            elif (left := self.since + self.lasts - self.at - now) > 0:
                self._watched = now
                return left
            else:
                self._stand(now)
                self.at, self.plays = self.lasts, False     # to the last digit
        if self._watched is not None and self.at < self.lasts:
            self._watched = now
        self._go(now)
        if self.since is not None:
            return self.since + self.lasts - self.at - now
        return self._until - now if self.plays else math.inf

    def idle(self) -> float:
        """For how long nobody has watched: they have all left, or it came to
        its end. 0 until it has run once, as people look in before the hour
        and leave again."""
        return 0.0 if self._watched is None else self.now() - self._watched

    def comes(self) -> None:
        """Somebody may be here in a moment."""
        if self._watched is not None:
            self._watched = self.now()

    # ── Who holds it ───────────────────────────────────────────────────────

    def play(self) -> None:
        self.look()
        if self.plays or not self.lasts:
            return
        if self.at >= self.lasts:               # once more, from its beginning
            self._jump(0.0)
        self._gather()

    def pause(self) -> None:
        self.look()
        self._stand(self.now())
        self.plays = False

    def seek(self, at: float) -> None:
        self.look()
        self._jump(min(max(0.0, at), self.lasts))
        if self.plays:
            self._gather()

    def let(self, anyone: bool | None = None, wait: bool | None = None) -> None:
        """Let the guests hold it, too; wait for everyone."""
        self.look()
        if anyone is not None:
            self.anyone = anyone
        if wait is not None:
            self.wait = wait
            self._until = min(self._until, self.now() + GATHER_S)
        self.wake()

    # ── Who follows it ─────────────────────────────────────────────────────

    def follow(self, person: str, most: int) -> Follower:
        """One more page of theirs, in the place of their oldest where they
        have so many."""
        theirs = [one for one in self.followers if one.person == person and not one.bye]
        for one in theirs[:max(0, len(theirs) - most + 1)]:
            one.bye, one.counts = "elsewhere", False
            one.woken.set()
        new = Follower(person, heard=self.now())
        self.followers.append(new)
        self.wake()
        return new

    def leave(self, one: Follower) -> None:
        self.followers.remove(one)
        self._waited_for()
        self.wake()

    def ready(self, one: Follower, place: int) -> None:
        """It can play on from there."""
        if place != self.place:                 # it was, before a jump it hasn't heard of
            return
        one.ready, one.counts = place, True
        self._waited_for()

    def stalled(self, one: Follower) -> None:
        self.look()
        one.ready = None
        if self.wait and one.counts and self.since is not None:
            self._stand(self.now())
            self._until = self.now() + WAIT_S
        self._waited_for()

    def out(self, one: Follower) -> None:
        """Its person has stopped it for themselves, or their phone has."""
        one.ready, one.counts = None, False
        self._waited_for()

    def missing(self) -> list[Follower]:
        """Whom a start waits for."""
        if not self.plays or self.since is not None:
            return []
        return [one for one in self.followers if one.counts and one.ready != self.place]

    def said(self, host: bool, named: int) -> dict:
        """As a page is told of it, whose person is a host or isn't, on an
        evening for so many."""
        return {"at": round(self.at, 4), "since": None if self.since is None else round(self.since, 4), "plays": self.plays,
                "place": self.place, "lasts": self.lasts, "for": len(self.missing()),
                "here": len({one.person for one in self.followers if not one.bye}), "named": named,
                "holds": host or self.anyone, "host": host, "anyone": self.anyone, "wait": self.wait}

    def wake(self) -> None:
        """There may be word for them all."""
        for one in self.followers:
            one.woken.set()

    # ── How it moves ───────────────────────────────────────────────────────

    def _stand(self, now: float) -> None:
        self.at, self.since = self.where(now), None
        self.wake()

    def _jump(self, at: float) -> None:
        self.at, self.since = at, None
        self.place += 1
        for one in self.followers:
            one.ready = None
        self.wake()

    def _gather(self) -> None:
        now = self.now()
        self.plays, self._until = True, now + GATHER_S
        self._go(now)
        self.wake()

    def _waited_for(self) -> None:
        """One more or one less of them."""
        if self.plays and self.since is None:
            self._go(self.now())
            self.wake()

    def _go(self, now: float) -> None:
        """It runs, if it is to and nobody is waited for any longer."""
        if not self.plays or self.since is not None:
            return
        missing = self.missing()
        if missing and now < self._until:
            return
        for one in missing:                     # until they can play again
            one.counts = False
        self.since, self._watched = now + LEAD_S, now
        self.wake()
