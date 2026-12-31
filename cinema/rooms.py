"""The rooms there are: one for each evening, in memory and nowhere else."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Collection

from .clock import Clock
from .guests import Guests

if TYPE_CHECKING:
    from .film import Film

# An evening ends by itself after this long, whatever Fritz says.
LONGEST = 6 * 60 * 60
# And sooner once its film has run and nobody has watched for so long: the door
# stands open for nobody then.
IDLE = 30 * 60
# It is looked at every minute. Where nobody has for so long, this PC slept, and
# those it cut off get their time to come back.
SLEPT = 2 * 60
MOST_ROOMS = 4
MOST_PEOPLE = 50
TITLE_CHARS = 200
POSTER_BYTES = 150_000
_NUMBER = re.compile(r"[0-9]{1,20}")
# What stands before the evening's link. Without a certificate only where
# nothing leaves this PC, to try it.
_ADDRESS = re.compile(r"https://(?=.{1,253}(?::|\Z))[a-z0-9-]{1,63}(?:\.[a-z0-9-]{1,63})+(?::[0-9]{1,5})?|http://127\.0\.0\.1:[0-9]{1,5}")


class No(Exception):
    """What isn't done, and why: words for Fritz's log."""


@dataclass
class Room:
    id: str
    # In the evening's link, and in no log: whoever hasn't got it isn't
    # answered.
    word: str = field(repr=False)
    title: str = field(repr=False)
    guests: Guests = field(repr=False)
    app: str                                         # Discord's number for the application that asks who they are
    address: str = field(repr=False)                 # what the door is reached by, up to the first /
    until: float
    clock: Clock = field(repr=False)                 # where its film is
    film: Film | None = field(default=None, repr=False)     # None: it is still to come
    poster: bytes = field(default=b"", repr=False)          # a JPEG, for those who are let in
    served: int = 0                                  # bytes of its film

    @property
    def path(self) -> str:
        return f"/{self.word}/"


@dataclass(frozen=True)
class Over:
    """An evening that has ended, as Fritz is told of it."""
    room: str
    why: str            # "ended" (he said so), "time", "left" (nobody watches any more) or "stopping"
    came: int
    served: int


def _names(said: object, what: str) -> frozenset[str]:
    if not isinstance(said, list) or len(said) > MOST_PEOPLE:
        raise No(f"{what} isn't a list of {MOST_PEOPLE} at most")
    if not all(isinstance(one, str) and _NUMBER.fullmatch(one) for one in said):
        raise No(f"{what} has somebody who isn't one of Discord's numbers")
    return frozenset(said)


def _picture(said: object) -> bytes:
    """The film's poster: a JPEG, or none."""
    if said is None:
        return b""
    try:
        picture = base64.b64decode(said, validate=True) if isinstance(said, str) else b""
    except ValueError:
        picture = b""
    if not picture.startswith(b"\xff\xd8\xff") or len(picture) > POSTER_BYTES:
        raise No(f"the poster isn't a JPEG of {POSTER_BYTES} bytes at most")
    return picture


def _list(people: object, hosts: object) -> tuple[frozenset[str], frozenset[str]]:
    named, holding = _names(people, "people"), _names(hosts, "hosts")
    if not named:
        raise No("nobody is named")
    if not holding <= named:
        raise No("a host isn't one of the people")
    return named, holding


class Rooms:
    """`words` hears the words that open one whenever that changes: what
    stands at the forwarded port lets nobody in without (C21)."""

    def __init__(self, clock: Callable[[], float] = time.time, words: Callable[[Collection[str]], None] = lambda words: None) -> None:
        self._clock, self._words = clock, words
        self._open: dict[str, Room] = {}
        self._looked = clock()

    def _changed(self) -> None:
        self._words([room.word for room in self])

    def __iter__(self):
        return iter(list(self._open.values()))

    def open(self, title: object, people: object, hosts: object, until: object, app: object, address: object,
             film: Film | None = None, poster: object = None) -> Room:
        """A room for one film and the people named, until then."""
        if not isinstance(title, str) or not title.strip() or len(title) > TITLE_CHARS:
            raise No(f"the title isn't 1 to {TITLE_CHARS} characters")
        guests = Guests(*_list(people, hosts), self._clock)
        if not isinstance(app, str) or not _NUMBER.fullmatch(app):
            raise No("app isn't one of Discord's numbers")
        if not isinstance(address, str) or not _ADDRESS.fullmatch(address):
            raise No("the address isn't one that a door can have")
        now, picture = self._clock(), _picture(poster)
        # A bool is an int, and NaN is under no limit and over none.
        if isinstance(until, bool) or not isinstance(until, (int, float)) or not now < until <= now + LONGEST:
            raise No(f"until isn't a time in the next {LONGEST // 3600} hours")
        if len(self._open) >= MOST_ROOMS:
            raise No(f"there are {MOST_ROOMS} rooms already")
        room = Room(secrets.token_hex(8), secrets.token_urlsafe(32), title.strip(), guests, app, address, float(until),
                    Clock(film.order.lasts if film else 0.0), film, picture)
        self._open[room.id] = room
        self._changed()
        return room

    def of(self, room_id: object) -> Room:
        room = self._open.get(room_id) if isinstance(room_id, str) else None
        if room is None:
            raise No("there is no such room")
        return room

    def name(self, room_id: object, people: object, hosts: object) -> Room:
        """Another list for a room there is."""
        room = self.of(room_id)
        before, (named, holding) = room.guests.people, _list(people, hosts)
        room.guests.name(named, holding)
        if named - before:          # they are being called to it
            room.clock.comes()
        room.clock.wake()           # who may hold it, and who is out
        return room

    def end(self, room_id: object, why: str = "ended") -> Over:
        room = self.of(room_id)
        del self._open[room.id]
        self._changed()
        room.guests.send_home()
        room.clock.wake()
        return Over(room.id, why, len(room.guests.came), room.served)

    def end_all(self, why: str) -> list[Over]:
        return [self.end(room.id, why) for room in self]

    def _look(self) -> float:
        """What time it is, for whoever keeps it."""
        now, before = self._clock(), self._looked
        self._looked = now
        if now - before > SLEPT:
            for room in self:
                room.clock.comes()
        return now

    def run_out(self) -> list[Over]:
        """End those whose hour has come, and those that nobody watches any more."""
        now = self._look()
        due = [(room.id, "time" if room.until <= now else "left") for room in self if room.until <= now or room.clock.idle() >= IDLE]
        return [self.end(room, why) for room, why in due]

    def left(self) -> float | None:
        """Seconds until one could be over; None while there is none. Never
        past a minute: the PC's clock may be set, or the PC sleep."""
        now = self._look()
        return min((max(0.0, min(60.0, room.until - now, IDLE - room.clock.idle())) for room in self), default=None)

    def lasts(self, room: Room) -> float:
        """Seconds until its hour."""
        return room.until - self._clock()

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
