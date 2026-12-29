"""The rooms there are: one for each evening, in memory and nowhere else."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import asyncio

    from .film import Film

# An evening ends by itself after this long, whatever Fritz says.
LONGEST = 6 * 60 * 60
MOST_ROOMS = 4
MOST_PEOPLE = 50
TITLE_CHARS = 200


class No(Exception):
    """What isn't done, and why: words for Fritz's log."""


@dataclass
class Room:
    id: str
    # In the evening's link, and in no log: whoever hasn't got it isn't
    # answered.
    word: str = field(repr=False)
    title: str = field(repr=False)
    people: frozenset[str] = field(repr=False)       # by Discord's own number
    hosts: frozenset[str] = field(repr=False)        # who holds play and pause
    until: float
    film: Film | None = field(default=None, repr=False)     # None: it is still to come
    came: set[str] = field(default_factory=set, repr=False)
    served: int = 0                                  # bytes of its film
    lines: set[asyncio.Transport] = field(default_factory=set, repr=False)      # over which some of it goes just now

    @property
    def path(self) -> str:
        return f"/{self.word}/"


@dataclass(frozen=True)
class Over:
    """An evening that has ended, as Fritz is told of it."""
    room: str
    why: str            # "ended" (he said so), "time" or "stopping"
    came: int
    served: int


def _names(said: object, what: str) -> frozenset[str]:
    if not isinstance(said, list) or len(said) > MOST_PEOPLE:
        raise No(f"{what} isn't a list of {MOST_PEOPLE} at most")
    if not all(isinstance(one, str) and one.isascii() and one.isdigit() and len(one) <= 20 for one in said):
        raise No(f"{what} has somebody who isn't one of Discord's numbers")
    return frozenset(said)


class Rooms:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._open: dict[str, Room] = {}

    def __iter__(self):
        return iter(list(self._open.values()))

    def open(self, title: object, people: object, hosts: object, until: object, film: Film | None = None) -> Room:
        """A room for one film and the people named, until then."""
        if not isinstance(title, str) or not title.strip() or len(title) > TITLE_CHARS:
            raise No(f"the title isn't 1 to {TITLE_CHARS} characters")
        named, holding = _names(people, "people"), _names(hosts, "hosts")
        if not named:
            raise No("nobody is named")
        if not holding <= named:
            raise No("a host isn't one of the people")
        now = self._clock()
        # A bool is an int, and NaN is under no limit and over none.
        if isinstance(until, bool) or not isinstance(until, (int, float)) or not now < until <= now + LONGEST:
            raise No(f"until isn't a time in the next {LONGEST // 3600} hours")
        if len(self._open) >= MOST_ROOMS:
            raise No(f"there are {MOST_ROOMS} rooms already")
        room = Room(secrets.token_hex(8), secrets.token_urlsafe(32), title.strip(), named, holding, float(until), film)
        self._open[room.id] = room
        return room

    def end(self, room_id: object, why: str = "ended") -> Over:
        room = self._open.pop(room_id, None) if isinstance(room_id, str) else None
        if room is None:
            raise No("there is no such room")
        for line in list(room.lines):
            line.abort()
        return Over(room.id, why, len(room.came), room.served)

    def end_all(self, why: str) -> list[Over]:
        return [self.end(room.id, why) for room in self]

    def run_out(self) -> list[Over]:
        """End those whose hour has come."""
        now = self._clock()
        return [self.end(room.id, "time") for room in self if room.until <= now]

    def left(self) -> float | None:
        """Seconds until the next evening's hour; None while there is none.
        Never past a minute: the PC's clock may be set, or the PC sleep."""
        return min((max(0.0, min(60.0, room.until - self._clock())) for room in self), default=None)

    def behind(self, word: str) -> Room | None:
        """The room that word opens, if its evening is still on. Each is
        compared in the same time whatever it holds, so an answer's speed
        tells nobody how near a guess came."""
        given, found = _digest(word), None
        for room in self:
            if hmac.compare_digest(given, _digest(room.word)) and self._clock() < room.until:
                found = room
        return found


def _digest(word: str) -> bytes:
    return hashlib.sha256(word.encode("utf-8", "surrogatepass")).digest()
