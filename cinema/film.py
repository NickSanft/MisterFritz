"""One film being cut, and what there is of it.

Each lane of the cutting (`cuts.py`) is a thread with one ffmpeg at a time. It
reads what ffmpeg writes while it writes it, and knows each piece by its place
in the film. So a film can be watched from its beginning while the rest is
still made, and somebody who wants a part nobody has made yet has a run begun
there: the gap it leaves is filled later.
"""
from __future__ import annotations

import logging
import math
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from itertools import chain
from pathlib import Path
from typing import Callable, Hashable, Iterable, Iterator, NamedTuple, Sequence

from . import boxes, cuts
from .order import Order

logger = logging.getLogger(__name__)

SHORTEST = 4.0              # a piece of the original, where its key pictures allow
NEAR = 8                    # pieces ahead that a run is waited for, rather than another begun
TURN_S = 1.0                # a run is left at work so long, whoever waits for another part
WAITING_S = 2.0             # somebody who hasn't asked again since has gone
TICK = 0.05                 # between two looks at what ffmpeg wrote
# A run that writes nothing for so long won't: the card's driver hangs, or the
# file sends it round. The first is for one with another way behind it, as the
# whole list waits for its first piece; the last way may be a slow one.
STUCK_S, LAST_S = 60.0, 300.0
WORDS_S = 3600.0            # for subtitles alone, which say nothing on the way: a slow disk, and a very large film
WHOLE = 0.97                # of its length a film has to have, or it broke off: the last picture may end a little early
AGAIN_S = (0.5, 2.0, 5.0, 15.0)     # after a run that couldn't begin, or made nothing where one did before
_ROOM = 100_000_000         # beside what a film was said to come to, for one run
_CLOSE = 0.02               # two times this near are the same
# Windows: no window, not even a hidden one, which would be a process more
# than the box allows; and after whatever the PC's owner is doing.
_QUIETLY = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


class Piece(NamedTuple):
    file: Path
    at: int
    size: int


class Rung:
    """One picture or one sound of the film, in pieces."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.head: bytes | None = None
        self.pieces: dict[int, Piece] = {}


class Places:
    """Where each piece begins, in seconds of the film: the same for every
    picture. `whole` once no more of them will come."""

    def __init__(self, starts: Sequence[float] = (), end: float = 0.0) -> None:
        self.starts, self.end, self.whole = list(starts), end, bool(starts)

    def of(self, when: float) -> int | None:
        """The piece this time is in; None while that isn't known."""
        k = bisect_right(self.starts, when + _CLOSE) - 1
        return max(k, 0) if self.whole or k < len(self.starts) - 1 else None

    def past(self, when: float) -> bool:
        """Whether the last of them has ended by then."""
        return self.whole and when >= self.end - _CLOSE

    def settled(self) -> int:
        """How many begin and end where is known."""
        return len(self.starts) if self.whole else max(0, len(self.starts) - 1)

    def lasts(self, k: int) -> float:
        return max((self.starts[k + 1] if k + 1 < len(self.starts) else self.end) - self.starts[k], 0.001)


class _Out:
    """What one run writes for one rung."""

    def __init__(self, rung: Rung, file: Path) -> None:
        self.rung, self.file, self.growing = rung, file, boxes.Growing(file)
        self.waiting: list[boxes.Fragment] = []             # whose place isn't known yet
        self.open: tuple[int, int, int] | None = None       # the piece it is at: which, where, how much
        self.through = False                                # it is past the last place there is

    def at(self, began: int) -> int:
        return self.open[0] if self.open else sys.maxsize if self.through else began


class Lane(threading.Thread):
    """One of a film's lanes. What it knows of its pieces is under the film's
    own lock."""

    def __init__(self, film: Film, name: str, handle: int, places: Places, rungs: list[Rung],
                 ways: Callable[[], list[cuts.Way]]) -> None:
        super().__init__(name=f"cut-{name}", daemon=True)
        self.film, self.lane, self.places, self.rungs = film, name, places, rungs
        self._every_rung = rungs                    # `rungs` are those of the way it is cut in
        self._handle, self._find_ways, self._ways = handle, ways, []
        self._runs = self._failed = 0
        self._wanted: dict[Hashable, tuple[int, float]] = {}    # by whom, and when they last asked
        self._at = 0                                # the piece that is being made
        self._turn: float | None = None             # since when this run has had something to show
        self._end: int | None = None                # the first one there will never be
        self.gaps: set[int] = set()                 # where the film has nothing of this
        self.finished = False
        self.broken = False                         # it finished, and not at the film's end
        self.short = False                          # its file does, long before the hour it should

    # ── What there is ──────────────────────────────────────────────────────

    def _whole(self) -> Iterator[int]:
        """The pieces there are of every rung."""
        return (k for k in self.rungs[0].pieces if all(k in rung.pieces for rung in self.rungs))

    def has(self, k: int) -> bool:
        """Whether nothing is left to do for this one."""
        return k in self.gaps or all(k in rung.pieces for rung in self.rungs)

    def never(self, k: int) -> bool:
        """Whether it won't come, if it isn't there."""
        return self.finished or k in self.gaps or self.places.whole and k >= self.count()

    def count(self) -> int:
        """The pieces there are or will be, as far as is known."""
        there = self.places.settled()
        return there if self._end is None else min(there, self._end)

    def begun(self) -> bool:
        with self.film.lock:
            return self.finished or any(True for _ in self._whole())

    def share(self) -> float:
        """How much of the film is cut, from 0 to 1."""
        if self.finished:
            return 1.0
        with self.film.lock:
            cut = sum(self.places.lasts(k) for k in range(self.count()) if self.has(k))
        return min(0.999, cut / self.film.order.lasts)

    def want(self, k: int, who: Hashable = None) -> None:
        """`who` waits for this piece, and says so again until it is there.
        Each has one that is waited for, and they are made in turn: whoever
        asks for a hundred is no more to it than whoever asks for one."""
        with self.film.lock:
            before = self._wanted.get(who)
            if before is not None and before[0] != k:
                del self._wanted[who]               # to the end of the row
            self._wanted[who] = k, time.monotonic()

    def _waited_for(self) -> int | None:
        """What somebody has waited for longest."""
        now = time.monotonic()
        self._wanted = {who: (k, at) for who, (k, at) in self._wanted.items() if now - at < WAITING_S and not self.has(k)}
        count = self.count()
        return next((k for k, _ in self._wanted.values() if k < count), None)

    # ── What to do next ────────────────────────────────────────────────────

    def _next(self) -> int | None:
        """The piece the next run begins with; None once all is done."""
        while not self.film.over:
            with self.film.lock:
                if (wanted := self._waited_for()) is not None:
                    return wanted
                count = self.count()
                at = min(self._at, count)
                for k in chain(range(at, count), range(at)):
                    if not self.has(k):
                        return k
                if self.places.whole:
                    return None
            time.sleep(TICK)
        return None

    def _elsewhere(self, began: int) -> bool:
        """Whether this run is better ended: somebody waits for another part,
        or what comes next is there already."""
        with self.film.lock:
            if not self.has(began):
                return False                        # whatever is wanted, it makes one first
            if self._turn is None:
                self._turn = time.monotonic()
            if self.has(self._at):
                return True
            wanted = self._waited_for()
            return (wanted is not None and not self._at <= wanted <= self._at + NEAR
                    and time.monotonic() - self._turn >= TURN_S)

    def run(self) -> None:
        try:
            while (k := self._next()) is not None:
                self._cut(k)
        except Exception:
            self.broken = True
            logger.exception("The %s of a film can't be cut any further.", self.lane)
            with self.film.lock:
                self._end = next((k for k in range(self.count()) if not self.has(k)), self.count())
        finally:
            try:
                self._last()
            finally:
                os.close(self._handle)
                self.finished = True
                self._wanted = {}

    def _last(self) -> None:
        pass

    # ── One run ────────────────────────────────────────────────────────────

    def _cut(self, k: int) -> None:
        if not self._ways:
            self._ways = self._find_ways()
        self._runs += 1
        names = {rung.name: f"{rung.name}-{self._runs}.mp4" for rung in self.rungs}
        outs = [_Out(rung, self.film.folder / names[rung.name]) for rung in self.rungs]
        had, self._at, self._turn = sum(1 for _ in self._whole()), k, None
        try:
            converting = self.film.converting(self._handle, self._ways[0].run(k, names))
        except OSError as e:
            logger.warning("A run of the %s couldn't begin: %s", self.lane, e.strerror)
            self._again()
            return
        with converting as at_work:
            # Counted in looks, and not by a clock: that goes on while the PC
            # sleeps.
            written, still = 0, 0
            patience = STUCK_S if len(self._ways) > 1 else LAST_S
            try:
                while True:
                    ended = at_work.ended()         # first: what it wrote is all there then
                    for out in outs:
                        self._read(k, out)
                    before, written = written, sum(out.growing.size for out in outs)
                    still = 0 if ended or written != before else still + 1
                    if written > 2 * self.film.order.needs + _ROOM:
                        raise RuntimeError("it comes to far more than the film does")
                    if still * TICK >= patience:
                        logger.warning("A run of the %s has written nothing for %d seconds, and is ended.", self.lane, patience)
                        break
                    if through := all(out.through for out in outs):
                        break
                    self._at = max(k, min(out.at(k) for out in outs))
                    if self.film.over or not ended and self._elsewhere(k):
                        self._failed = 0
                        return
                    # It may be done before the original is, whose places
                    # its last pieces are waiting for.
                    if ended and not any(out.waiting for out in outs):
                        break
                    time.sleep(TICK)
            finally:
                for out in outs:
                    out.growing.close()
        code = 0 if through else at_work.code       # past the end it was stopped, and needn't have been
        if code == 0:
            for out in outs:
                self._close(k, out)
        made = sum(1 for _ in self._whole()) - had
        if not made or code:
            logger.warning("A run of the %s ended with %d after %d pieces: %s", self.lane, code, made, at_work.said())
        self._ended(k, code, made)

    def _ended(self, k: int, code: int, made: int) -> None:
        if not any(True for _ in self._whole()):
            # Of one rung there may be something, and of another nothing, as
            # where a card takes one picture at a time. The next way begins
            # afresh: its heads are others.
            with self.film.lock:
                for rung in self.rungs:
                    rung.head = None
                    rung.pieces.clear()
                self.gaps.clear()
            self._ways.pop(0)
            if not self._ways:
                raise RuntimeError("there is no way left to")
            self.rungs = [rung for rung in self._every_rung if rung.name in self._ways[0].rungs]
        elif code == 0:                             # it came to the film's end
            self._failed = 0
            with self.film.lock:
                last = max(max(rung.pieces, default=-1) for rung in self.rungs)
                self._end = max(k, last + 1)
                if k <= last and not self.has(k):
                    self.gaps.add(k)
        elif made:
            self._failed = 0
        else:
            self._again()

    def _again(self) -> None:
        """Later: the disk may be full for the moment, or the card's memory,
        or what guards the PC holds the converter back."""
        if self._failed == len(AGAIN_S):
            raise RuntimeError("it has been tried often enough")
        self.film.pause(AGAIN_S[self._failed])
        self._failed += 1

    def _read(self, began: int, out: _Out) -> None:
        out.waiting += out.growing.more()
        if out.rung.head is not None and out.growing.head not in (None, out.rung.head):
            raise RuntimeError("two runs of a rung don't fit together")
        while out.waiting:
            if self._past(out.waiting[0]):          # nobody asks for what comes now
                self._close(began, out)
                out.waiting.clear()
                out.through = True
                return
            if (k := self._place(out.waiting[0])) is None:
                return
            fragment = out.waiting.pop(0)
            if out.open is None or out.open[0] != k:
                self._nothing_in(range(began if out.open is None else out.open[0] + 1, k))
                self._close(began, out)
                out.open = k, fragment.at, 0
            out.open = k, out.open[1], out.open[2] + fragment.size

    def _nothing_in(self, places: Iterable[int]) -> None:
        """A run went over them without a picture: a recording drops out."""
        with self.film.lock:
            self.gaps.update(k for k in places if not self.has(k))

    def _past(self, fragment: boxes.Fragment) -> bool:
        with self.film.lock:
            return self.places.past(fragment.start - cuts.AHEAD)

    def _place(self, fragment: boxes.Fragment) -> int | None:
        with self.film.lock:
            return self.places.of(fragment.start - cuts.AHEAD)

    def _close(self, began: int, out: _Out) -> None:
        """The piece it was at is whole."""
        if out.open is None:
            return
        k, at, size = out.open
        out.open = None
        if k >= began:                              # a sound's first is only its run-up
            with self.film.lock:
                out.rung.head = out.growing.head    # with its first piece, and not before
                out.rung.pieces.setdefault(k, Piece(out.file, at, size))


class Original(Lane):
    """The film as it is, once from its beginning to its end. Its key pictures
    say where a piece can begin, and the made rungs begin theirs there too."""

    def _next(self) -> int | None:
        return None if self.places.whole or self.film.over else 0

    def _elsewhere(self, _began: int) -> bool:
        return False

    def _place(self, fragment: boxes.Fragment) -> int | None:
        start = fragment.start - cuts.AHEAD
        with self.film.lock:
            starts = self.places.starts
            if not starts or start >= starts[-1] + SHORTEST - _CLOSE:
                starts.append(start)
            self.places.end = fragment.end - cuts.AHEAD
            return len(starts) - 1

    def _ended(self, k: int, code: int, made: int) -> None:
        if made:
            # Broken off, it is all there is: whatever broke it is in the way
            # of the others too. The file itself may, and that is no fault to
            # ffmpeg; nor is a kind of picture that no player knows.
            self._that_was_it(made)
            self.broken = code != 0 or not self._can_be_told()
            self.short = self.places.end < WHOLE * self.film.order.lasts
            self.film.has_words = len(self._ways) > 1 and not code
        else:
            super()._ended(k, code, made)

    def _can_be_told(self) -> bool:
        try:
            return bool(boxes.picture(self.rungs[0].head))
        except boxes.NotAFilm:
            return False

    def _that_was_it(self, made: int) -> None:
        with self.film.lock:
            if made < len(self.places.starts):
                self.places.end = self.places.starts[made]
                del self.places.starts[made:]
            self.places.whole = True

    def _last(self) -> None:
        if self.places.whole or self.film.over:
            return
        if made := len(self.rungs[0].pieces):
            self._that_was_it(made)
        else:
            self.film.by_the_clock()
        self.film.cut_words(self._handle)


class _AtWork:
    """One ffmpeg, from its start to its end, whichever way that comes."""

    def __init__(self, command: list[str], handle: int, folder: Path) -> None:
        os.lseek(handle, 0, os.SEEK_SET)
        self._process = subprocess.Popen(command, stdin=handle, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                         cwd=folder, creationflags=_QUIETLY)
        self._said = b""
        self._hearing = threading.Thread(target=self._hear, daemon=True)
        self._hearing.start()

    def _hear(self) -> None:
        """All it says is read, or it would wait for that; the end is kept."""
        while said := self._process.stderr.read(4096):
            self._said = (self._said + said)[-2000:]

    def __enter__(self) -> _AtWork:
        return self

    def __exit__(self, *_: object) -> None:
        self._process.kill()
        self._process.wait()
        self._hearing.join(5)
        self._process.stderr.close()

    def ended(self) -> bool:
        return self._process.poll() is not None

    @property
    def code(self) -> int:
        return self._process.wait()

    def said(self) -> str:
        return " ".join("".join(c if c.isprintable() else " " for c in self._said.decode("utf-8", "replace")).split())[-300:]


class Film:
    """`handles` are three to the same film, open for reading, and this one's
    from now on: each converter at work wants its own place in it."""

    def __init__(self, order: Order, handles: Sequence[int], folder: Path, converter: Sequence[str]) -> None:
        self.id, self.order = secrets.token_hex(8), order
        self.folder, self._converter = folder / f"film-{self.id}", tuple(converter)
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self.has_words: bool | None = None          # whether its subtitles are there; None until that is known
        # Plain, for the box: tempfile's own would lock ffmpeg out of it.
        os.mkdir(self.folder)

        self._clock = [k * cuts.EVERY for k in range(math.ceil(order.lasts / cuts.EVERY))]
        self.clocked = not order.picture.original
        self.picture = Places() if order.picture.original else Places(self._clock, order.lasts)
        sounds = [name for one in order.sounds for name in ([f"wide-{one.track}"] if one.channels > 2 else []) + [f"two-{one.track}"]]
        self.lanes: list[Lane] = []
        self._threads: list[threading.Thread] = []
        first, second, third = handles
        if order.picture.original:
            self.lanes.append(Original(self, "original", first, self.picture, [Rung("original")], lambda: cuts.as_it_is(order)))
        else:
            self._threads.append(threading.Thread(target=self._words_alone, args=(first,), name="cut-words", daemon=True))
        if order.sounds:
            self.lanes.append(Lane(self, "sound", second, Places(cuts.sound_starts(order.lasts), order.lasts),
                                   [Rung(name) for name in sounds], lambda: cuts.sound(order, sounds)))
        else:
            os.close(second)
        if order.made:
            self.lanes.append(Lane(self, "made", third, self.picture, [Rung(one.name) for one in order.made],
                                   lambda: cuts.made(order, self.picture.starts, not self.clocked, self.folder)))
        else:
            os.close(third)
        self._whose = {rung.name: (lane, rung) for lane in self.lanes for rung in lane.rungs}

    def start(self) -> None:
        self._threads += self.lanes
        for thread in self._threads:
            thread.start()

    # ── For its lanes ──────────────────────────────────────────────────────

    @property
    def over(self) -> bool:
        return self._stop.is_set()

    def pause(self, seconds: float) -> None:
        self._stop.wait(seconds)

    def converting(self, handle: int, what: list[str]) -> _AtWork:
        return _AtWork([*self._converter, *what], handle, self.folder)

    def by_the_clock(self) -> None:
        """There is no original after all, and so none of its key pictures."""
        with self.lock:
            self.clocked = True
            self.picture.starts, self.picture.end, self.picture.whole = list(self._clock), self.order.lasts, True

    def cut_words(self, handle: int) -> None:
        """The subtitles in a run of their own, where they can't come with
        the original."""
        if not self.order.words:
            return
        there = False
        try:
            for wait in (*AGAIN_S, None):
                try:
                    there = self._words_in_one_go(handle)
                    break
                except OSError as e:
                    logger.warning("The subtitles of a film can't be read yet: %s", e.strerror)
                    if wait is not None:
                        self.pause(wait)
        finally:
            self.has_words = there

    def _words_in_one_go(self, handle: int) -> bool:
        with self.converting(handle, cuts.words_alone(self.order)) as at_work:
            looks = 0
            while not at_work.ended():
                if self.over or (looks := looks + 1) * TICK >= WORDS_S:
                    return False
                time.sleep(TICK)
        if at_work.code:
            logger.warning("The subtitles of a film can't be read: %s", at_work.said())
        return at_work.code == 0

    def _words_alone(self, handle: int) -> None:
        try:
            self.cut_words(handle)
        finally:
            os.close(handle)

    # ── For the page ───────────────────────────────────────────────────────

    def rung(self, name: str) -> tuple[Lane, Rung]:
        """KeyError where there is none of that name."""
        return self._whose[name]

    def words(self, track: int) -> Path | None:
        """Those subtitles, once they are whole. KeyError where there are
        none, or never will be."""
        if self.has_words is False or track not in {one.track for one in self.order.words}:
            raise KeyError(track)
        return self.folder / cuts.words_file(track) if self.has_words else None

    # ── For Fritz ──────────────────────────────────────────────────────────

    def hopeless(self) -> bool:
        """Whether there is no picture of it that is whole, nor will be."""
        return not any(not lane.broken for lane in self.lanes if lane.lane != "sound")

    def size(self) -> int:
        try:
            with os.scandir(self.folder) as there:
                # Asked of the file: what the folder says of one that is
                # being written is old.
                return sum(os.stat(one.path).st_size for one in there)
        except OSError:
            return 0

    def said(self) -> dict:
        return {"film": self.id, "key": self.order.key, "size": self.size(), "needs": self.order.needs,
                "done": {lane.lane: round(lane.share(), 3) for lane in self.lanes},
                "broken": [lane.lane for lane in self.lanes if lane.broken or lane.short]}

    def stop(self) -> threading.Thread:
        """It isn't wanted any more: what is at work for it ends, and what
        there is of it goes. On a thread, which is given back: somebody may
        still have a piece of it open."""
        self._stop.set()

        def clear() -> None:
            for at_work in self._threads:
                at_work.join()
            for _ in range(120):
                shutil.rmtree(self.folder, ignore_errors=True)
                if not self.folder.exists():
                    return
                time.sleep(0.5)
            logger.warning("What was cut of a film couldn't be deleted. It goes with the cinema's box.")

        clearing = threading.Thread(target=clear, name="clear-film", daemon=True)
        clearing.start()
        return clearing
