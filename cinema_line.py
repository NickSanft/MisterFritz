"""Fritz's side of the talk with the cinema (plans/29-plex-watch-together.md, C18).

The cinema (`cinema/`) is a program of its own that the desktop app runs beside
him, in a box. It shows a film to the people he names, and he only says to it:
cut this film, open a room for it and these people until this hour, how is it
going, end it. `cinema/talk.py` has the words of it.

It asks him one thing: who somebody is that comes back from Discord with a
code, which he has Discord say (`discord_sign_in`).

- **He calls, and it never does.** The desktop app tells him where it is and
  the word they share, in his environment. A brain run by hand has neither, and
  so no cinema.
- **Nothing is asked while nothing goes on.** He tries once as he starts, for
  the rooms of a Fritz before him, and then only when he has something to say.
  The line is kept open once there is one, as the cinema tells him over it when
  an evening ends by itself. Only while a room is open does he call again when
  the line breaks.
- **What it says is a stranger's word.** One day the cinema answers the
  internet, and he doesn't. So whatever he didn't ask, or isn't in the few
  shapes he knows, ends the line, and nothing it says is shown or handed on as
  text.
- **The film is handed in open.** The cinema can open no file of the owner's.
  He opens this one, for reading and nothing else, and has Windows put that
  into the cinema's process (`_handed_in`). Which file it may be is settled by
  `film_offer.within`.
- **An evening's end is in the audit log:** how many came and how much was
  sent, never which film it was or who.
- Every call blocks: from an event loop, through bot_adapters.run_blocking.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import queue
import re
import secrets
import socket
import threading
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

import discord_sign_in
from discord_sign_in import Door, Later
from observability import audit_log

logger = logging.getLogger(__name__)

SPEAKS = 3                  # the cinema's own SPEAKS: which words these are
CONNECT_S = 3.0
ANSWER_S = 10.0
LINE_BYTES = 64 * 1024
# Between two calls while a room is open and the line is broken; the last of
# them again and again. The desktop app starts one that failed within seconds.
AGAIN_S = (1.0, 2.0, 5.0, 10.0, 30.0)
HELD_S = 60.0               # a line that lasted so long was a good one

_now = time.time
_wait = time.sleep

_ROOM = re.compile(r"[0-9a-f]{16}")
_PATH = re.compile(r"/[A-Za-z0-9_-]{43}/")
_PROOF = re.compile(r"[0-9a-f]{64}")
_KEY = re.compile(r"[0-9]{1,18}")
_CODE = re.compile(r"[A-Za-z0-9._~-]{1,512}")
_SECRET = re.compile(r"[A-Za-z0-9_-]{43}")
_MOST = 50                  # people in a room, and evenings told of at once
_ROOMS = 4                  # rooms there are at most, and films
# Whom it asks about at once, and in so many seconds: twice what the cinema
# lets through (talk.MOST_AT_THE_DOOR, MOST_ASKED), as they don't count alike.
_AT_THE_DOOR = 20
_ASKED, _WITHIN_S = 200, 600.0
_CAME = 100_000             # to an evening: its list may change as often as he likes
_HANDLES = 3                # to a film: one for each converter at work
_LANES = frozenset({"original", "sound", "made"})
_LONGEST_S = 6 * 60 * 60 + 60   # a room's hour from now, and a minute for luck
_WHY = frozenset({"ended", "time", "stopping"})
_LOST = "lost"              # his own: the cinema knows the room no more


class Away(Exception):
    """There is no cinema on the line: it is off, or starting again."""


class No(Exception):
    """The cinema was asked, and won't."""


@dataclass(frozen=True)
class Room:
    id: str
    # The end of the evening's link. Whoever has it finds the door: it is
    # for those invited, and in no log.
    path: str = field(repr=False)
    until: float
    came: int
    served: int
    film: str | None = None


@dataclass(frozen=True)
class Film:
    """A film that is cut or being cut."""
    id: str
    key: str                    # Plex's number for it, as he gave it
    size: int                   # bytes there are of it
    # How much of the film each lane has, from 0 to 1: "original", "sound"
    # and "made". Those that ended before the film did are broken.
    done: dict[str, float]
    broken: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Now:
    """What there is at the cinema."""
    rooms: list[Room]
    films: list[Film]


@dataclass(frozen=True)
class Over:
    """An evening that ended. How many came and what was sent isn't known of
    one the cinema lost."""
    room: str
    why: str
    came: int | None = None
    served: int | None = None


class _Odd(ValueError):
    """Not what a cinema says."""


def _count(said: object, most: int) -> int:
    if type(said) is not int or not 0 <= said <= most:
        raise _Odd("a count")
    return said


def _match(shape: re.Pattern[str], said: object) -> str:
    if not isinstance(said, str) or not shape.fullmatch(said):
        raise _Odd("a name")
    return said


def _room(said: object) -> Room:
    if not isinstance(said, dict):
        raise _Odd("a room")
    until = said.get("until")
    # NaN is in no such span.
    if type(until) not in (int, float) or not 0 < until <= _now() + _LONGEST_S:
        raise _Odd("an hour")
    return Room(_match(_ROOM, said.get("room")), _match(_PATH, said.get("path")), float(until),
                _count(said.get("came"), _CAME), _count(said.get("served"), 2**63),
                None if said.get("film") is None else _match(_ROOM, said["film"]))


def _film(said: object) -> Film:
    if not isinstance(said, dict) or not isinstance(said.get("done"), dict):
        raise _Odd("a film")
    done, broken = said["done"], _each(said.get("broken"), len(_LANES))
    if not done or not _LANES >= set(done) or not all(isinstance(one, str) and one in done for one in broken) \
            or not all(type(share) in (int, float) and 0 <= share <= 1 for share in done.values()):
        raise _Odd("how far it is")
    return Film(_match(_ROOM, said.get("film")), _match(_KEY, said.get("key")), _count(said.get("size"), 2**63),
                {lane: float(share) for lane, share in done.items()}, frozenset(broken))


def _over(said: object) -> Over:
    if not isinstance(said, dict) or not isinstance(said.get("why"), str) or said["why"] not in _WHY:
        raise _Odd("an end")
    return Over(_match(_ROOM, said.get("room")), said["why"], _count(said.get("came"), _CAME), _count(said.get("served"), 2**63))


def _each(said: object, most: int) -> list:
    if not isinstance(said, list) or len(said) > most:
        raise _Odd("a list")
    return said


def _now_there(said: object) -> Now:
    if not isinstance(said, dict):
        raise _Odd("what there is")
    return Now([_room(one) for one in _each(said.get("rooms"), _ROOMS)], [_film(one) for one in _each(said.get("films"), _ROOMS)])


def _space(said: object) -> int:
    return _count(said.get("bytes") if isinstance(said, dict) else None, 2**63)


def _dropped(said: object) -> str:
    return _match(_ROOM, said.get("film") if isinstance(said, dict) else None)


def _heard_who(said: object) -> str:
    return _match(_ROOM, said.get("asked") if isinstance(said, dict) else None)


# What is asked, and how its answer is read.
_READ: dict[str, Callable[[object], object]] = {
    "open": _room, "name": _room, "how": _now_there, "end": _over, "space": _space, "cut": _film, "drop": _dropped, "is": _heard_who}


def proof(word: str, *said: object) -> str:
    """That whoever says this knows the word. `cinema/talk.py` has the same."""
    return hmac.new(word.encode("utf-8"), "|".join(str(one) for one in said).encode("ascii"), hashlib.sha256).hexdigest()


def _handed_in(path: str, pid: int) -> list[int]:
    """The film opened for reading, and handed into the process `pid`: the
    handles by which it knows them there. Its owner can move or delete the file
    meanwhile. OSError when it can't be opened, or there is no such process."""
    if sys.platform != "win32":
        raise OSError("the cinema runs on Windows")
    import _winapi
    read, whoever, there_already = 0x80000000, 0x1 | 0x2 | 0x4, 3
    reads_it, waits = 0x120089, 0x40        # FILE_GENERIC_READ; PROCESS_DUP_HANDLE
    here, theirs = _winapi.GetCurrentProcess(), _winapi.OpenProcess(waits, False, pid)
    given: list[int] = []
    try:
        for _ in range(_HANDLES):
            # Each opened anew: two of the same opening share their place in
            # the file, and so would two converters.
            mine = _winapi.CreateFile(path, read, whoever, 0, there_already, 0, 0)
            try:
                given.append(int(_winapi.DuplicateHandle(here, mine, theirs, reads_it, False, 0)))
            finally:
                _winapi.CloseHandle(mine)
    except OSError:
        _taken_back(theirs, given)
        raise
    finally:
        _winapi.CloseHandle(theirs)
    return given


def _taken_back(theirs: int, given: list[int]) -> None:
    import _winapi
    close_theirs = 0x1                      # DUPLICATE_CLOSE_SOURCE
    for one in given:
        with contextlib.suppress(OSError):
            _winapi.CloseHandle(_winapi.DuplicateHandle(theirs, one, _winapi.GetCurrentProcess(), 0, False, close_theirs))


class _Line:
    """One connection."""

    # The cinema's own number among Windows' processes, by its word for it.
    # One that lied would have a film opened for another program to read.
    pid = 0

    def __init__(self, address: tuple[str, int]) -> None:
        self._socket = socket.create_connection(address, CONNECT_S)
        # Not makefile(): that keeps the socket open after a close(), and on
        # Windows only a close surely ends another thread's wait in recv().
        self._heard = bytearray()
        self.began = time.monotonic()
        self.answers: queue.SimpleQueue[object] = queue.SimpleQueue()
        # The one question that is out, if there is one: its number and what
        # it asks.
        self.asked: tuple[int, str] | None = None

    def welcomed(self, word: str) -> dict:
        """The word proven by them both, and never said: another program may
        be at this port while the cinema is off."""
        at, once = int(time.time()), secrets.token_hex(32)
        self.say({"speaks": SPEAKS, "at": at, "once": once, "proof": proof(word, "fritz", at, once)})
        welcome = self.hear() or {}
        if not hmac.compare_digest(_match(_PROOF, welcome.get("proof")), proof(word, "cinema", once)):
            raise _Odd("somebody else")
        self.pid = _count(welcome.get("pid"), 2**32 - 1)
        # From here on it may say nothing for as long as it likes.
        self._socket.settimeout(None)
        return welcome

    @contextmanager
    def in_time(self) -> Iterator[None]:
        """The socket's own patience is for each piece of a line, and it has
        none once he was welcomed; this is for all of what is done."""
        late = threading.Timer(ANSWER_S, self.hang_up)
        late.daemon = True
        late.start()
        try:
            yield
        finally:
            late.cancel()

    def say(self, what: dict) -> None:
        self._socket.sendall(json.dumps(what).encode("ascii") + b"\n")

    def hear(self) -> dict | None:
        """The next line; None once it has hung up."""
        while (end := self._heard.find(b"\n")) < 0:
            if len(self._heard) >= LINE_BYTES:
                raise _Odd("a line without an end")
            piece = self._socket.recv(LINE_BYTES)
            if not piece:
                return None
            self._heard += piece
        line = bytes(self._heard[:end])
        del self._heard[:end + 1]
        said = json.loads(line)
        if not isinstance(said, dict):
            raise _Odd("a line")
        return said

    def hang_up(self) -> None:
        try:
            # Elsewhere than on Windows it is this that ends such a wait.
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()


class Cinema:
    """The one he knows. `over` hears of each evening's end, once, on a thread
    of this class's or the caller's. `who` says who signed in at the door."""

    # Where its guests come in. Without one no evening is opened, and nobody
    # is asked who they are.
    door: Door | None = None

    def __init__(self, address: tuple[str, int], word: str, over: Callable[[Over], None],
                 who: Callable[[Door, str, str], str | None] = discord_sign_in.who) -> None:
        self._address, self._word, self._tell, self._who = address, word, over, who
        self._signing_in = 0                # whom he is asking Discord about
        self._asked: deque[float] = deque(maxlen=_ASKED)    # when it asked, of the last so many
        self._asking = threading.Lock()     # one call or question at a time
        self._lock = threading.Lock()       # what is below
        self._line: _Line | None = None
        self._rooms: dict[str, float] = {}  # those he knows to be open, and until when
        self._n = 0
        self._new = True                    # he has never been on the line
        self._tries = 0                     # calls since the last good line

    # ── What he says ───────────────────────────────────────────────────────

    def space(self) -> int:
        """Bytes there are for a film, beside those there are already."""
        return self._answered("space")

    def cut(self, key: str, path: str, what: dict) -> Film:
        """Have the film at `path` cut: Plex's number for it, and what
        `film_offer.Offer.asked` says. One that is there already is answered
        as it is. `path` has been through `film_offer.within`. OSError when
        the file can't be opened."""
        return self._answered("cut", lambda line: {"handles": _handed_in(path, line.pid)}, key=key, **what)

    def drop(self, film: str) -> str:
        """That film isn't wanted any more. No while a room shows it: it goes
        by itself when the evening ends."""
        return self._answered("drop", film=film)

    def open(self, title: str, people: Iterable[int | str], hosts: Iterable[int | str], until: float,
             film: str | None = None) -> Room:
        if self.door is None:
            raise No("there is no door to ask anybody to")
        return self._answered("open", title=title, people=[str(p) for p in people], hosts=[str(h) for h in hosts],
                              until=until, film=film, app=self.door.app, address=self.door.address)

    def name(self, room: str, people: Iterable[int | str], hosts: Iterable[int | str]) -> Room:
        """Another list for that evening. Whoever isn't on it is out at once."""
        return self._answered("name", room=room, people=[str(p) for p in people], hosts=[str(h) for h in hosts])

    def how(self) -> Now:
        return self._answered("how")

    def end(self, room: str) -> Over:
        return self._answered("end", room=room)

    def _answered(self, ask: str, more: Callable[[_Line], dict] | None = None, **said: object):
        with self._asking:
            line = self._on_the_line()
            if more is not None:
                said |= more(line)
            self._n += 1
            line.asked = self._n, ask
            try:
                with line.in_time():
                    line.say({"n": self._n, "ask": ask, **said})
                    answer = line.answers.get(timeout=ANSWER_S)
            except (OSError, queue.Empty) as e:
                line.hang_up()
                raise Away("the cinema doesn't answer") from e
            if answer is None:
                raise Away("the cinema hung up")
            if isinstance(answer, No):
                raise answer
            return answer

    # ── The line ───────────────────────────────────────────────────────────

    def _on_the_line(self) -> _Line:
        """The line there is, or a new one. `_asking` is held."""
        with self._lock:
            if self._line is not None:
                return self._line
        try:
            line = _Line(self._address)
        except OSError as e:
            raise Away("there is no cinema to talk to") from e
        try:
            with line.in_time():
                welcome = line.welcomed(self._word)
            rooms = _now_there(welcome).rooms
            ended = [_over(o) for o in _each(welcome.get("over"), _MOST)]
        except Exception as e:      # whatever it is that it said
            line.hang_up()
            raise Away("the cinema doesn't welcome him") from e
        if welcome.get("speaks") != SPEAKS:
            logger.warning("The cinema is of another version than Fritz: start the desktop app again.")
        with self._lock:
            known, self._rooms = self._rooms, {r.id: r.until for r in rooms}
            self._line = line
            new, self._new = self._new, False
        # Those of a Fritz before him are news once. Later he knows them all.
        ended = [o for o in ended if new or o.room in known]
        told = {o.room for o in ended}
        # One that started again has none of the rooms it had.
        ended += [Over(room, _LOST) for room in known if room not in told and room not in self._rooms]
        for over in ended:
            self._ended(over)
        threading.Thread(target=self._listen, args=(line,), name="cinema-line", daemon=True).start()
        return line

    def _listen(self, line: _Line) -> None:
        """All it says, until the line breaks. What is open is known from
        here alone: an answer is heard of before whoever asked has it."""
        try:
            while (said := line.hear()) is not None:
                if "n" in said:
                    line.answers.put(self._answer(line, said))
                elif said.get("told") == "over":
                    self._over(_over(said))
                elif said.get("told") == "who":
                    self._signs_in(said)
                else:
                    raise _Odd("what he doesn't know")
        except OSError:
            pass
        except Exception as e:      # whatever it is that it said
            logger.warning("What the cinema said makes no sense (%s). The line is closed.", type(e).__name__)
        finally:
            line.hang_up()
            with self._lock:
                if self._line is line:
                    self._line = None
            line.answers.put(None)
        if time.monotonic() - line.began >= HELD_S:
            self._tries = 0
        self._call_again()

    def _answer(self, line: _Line, said: dict) -> object:
        asked, line.asked = line.asked, None
        if asked is None or type(said["n"]) is not int or said["n"] != asked[0]:
            raise _Odd("an answer to nothing")
        if "yes" not in said:
            return No(_plain(said.get("no")))
        answer = _READ[asked[1]](said["yes"])
        if isinstance(answer, Room):
            with self._lock:
                self._rooms[answer.id] = answer.until
                if len(self._rooms) > _ROOMS:
                    raise _Odd("a room too many")
        elif isinstance(answer, Over):
            self._over(answer)
        return answer

    def _signs_in(self, said: dict) -> None:
        """Somebody has come back from Discord."""
        asked, room = _match(_ROOM, said.get("asked")), _match(_ROOM, said.get("room"))
        code, secret = _match(_CODE, said.get("code")), _match(_SECRET, said.get("secret"))
        with self._lock:
            if room not in self._rooms:
                raise _Odd("a guest of nothing")
            now = time.monotonic()
            if len(self._asked) == self._asked.maxlen and now - self._asked[0] < _WITHIN_S:
                raise _Odd("more guests than it lets through")
            self._asked.append(now)
            if self._signing_in >= _AT_THE_DOOR:
                return                      # it gives up on them by itself
            self._signing_in += 1
        threading.Thread(target=self._say_who, args=(asked, code, secret), name="cinema-who", daemon=True).start()

    def _say_who(self, asked: str, code: str, secret: str) -> None:
        try:
            who = "later"
            try:
                if self.door is not None:
                    who = self._who(self.door, code, secret) or "nobody"
            except Later:                   # it is in his log already
                pass
            except Exception:
                logger.exception("Somebody at the cinema's door has to wait.")
            self._answered("is", asked=asked, who=who)
        except (Away, No):                  # whoever it was has gone
            pass
        finally:
            with self._lock:
                self._signing_in -= 1

    def _over(self, over: Over) -> None:
        with self._lock:
            if self._rooms.pop(over.room, None) is None:
                raise _Odd("the end of nothing")
        self._ended(over)

    def _ended(self, over: Over) -> None:
        try:
            self._tell(over)
        except Exception:
            logger.exception("An evening's end wasn't written down.")

    def _call_again(self) -> None:
        """While a room is open: its end would be heard of by nobody."""
        while True:
            with self._lock:
                if self._line is not None or not self._rooms:
                    return
                if max(self._rooms.values()) < _now():
                    lost, self._rooms = list(self._rooms), {}
                    break
            _wait(AGAIN_S[min(self._tries, len(AGAIN_S) - 1)])
            self._tries += 1
            try:
                with self._asking:
                    self._on_the_line()
                return
            except Away:
                pass
        for room in lost:
            self._ended(Over(room, _LOST))


def _plain(said: object) -> str:
    """Its reason, for his log and nobody else."""
    text = said if isinstance(said, str) and said.isprintable() else "it doesn't say why"
    return text[:200]


# ── The one the desktop app told him of ────────────────────────────────────


def _write_down(over: Over) -> None:
    logger.info("An evening at the cinema is over (%s).", over.why)
    audit_log("cinema_over", why=over.why, came=over.came, bytes_sent=over.served)


_made: Cinema | None = None
_making = threading.Lock()


def cinema() -> Cinema | None:
    """The cinema beside him, whether it is on just now or not. None where
    there is none: he is run by hand, or by a desktop app without one."""
    global _made
    with _making:
        if _made is None:
            address, word = os.environ.get("CINEMA_ADDRESS", ""), os.environ.get("CINEMA_WORD", "")
            if not address or not word:
                return None
            host, _, port = address.rpartition(":")
            try:
                # Their word is for this PC alone.
                if not ipaddress.ip_address(host).is_loopback or not 0 < int(port) < 65536:
                    raise ValueError
            except ValueError:
                logger.warning("CINEMA_ADDRESS isn't a port of this PC's own: Fritz has no cinema.")
                return None
            _made = Cinema((host, int(port)), word, _write_down)
        return _made


def _look(there: Cinema) -> None:
    try:
        now = there.how()
    except (Away, No):
        logger.info("The cinema is off.")
    else:
        logger.info("The cinema is on, with %d rooms open and %d films cut.", len(now.rooms), len(now.films))


def start() -> bool:
    """At the brain's start: whether the cinema beside him is on, and what is
    open in it, looked at once on a thread of its own. Whether one went."""
    there = cinema()
    if there is None:
        return False
    threading.Thread(target=_look, args=(there,), name="cinema-look", daemon=True).start()
    return True
