"""The films that are cut or being cut, and the disk they take.

They lie in the one folder the box may write to, under names that say nothing.
A film goes when its evening ends, or once nobody has opened a room for it in
three days, and all of them go with the cinema.
"""
from __future__ import annotations

import logging
import os
import shutil
import stat
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .film import Film
from .order import HANDLES, Order, order
from .rooms import No

logger = logging.getLogger(__name__)

MOST_FILMS = 4
UNUSED = 3 * 24 * 60 * 60
SPARE = 10 * 10**9          # bytes of the disk that stay free, whatever is cut


def _opened(said: object) -> list[int]:
    """The film, three times over: Fritz opened it, and handed it into this
    process. They are this process's own from then on."""
    if not isinstance(said, list) or len(said) != HANDLES or not all(type(one) is int and one > 0 for one in said):
        raise No(f"the film isn't handed in {HANDLES} times")
    if os.name != "nt":
        return list(said)
    import msvcrt
    handles: list[int] = []
    try:
        for one in said:
            handles.append(msvcrt.open_osfhandle(one, os.O_RDONLY | os.O_BINARY))
    except OSError as e:
        _shut(handles)
        raise No("what is handed in isn't open") from e
    return handles


def _shut(handles: Iterable[int]) -> None:
    for one in handles:
        try:
            os.close(one)
        except OSError:
            pass


def _is_the_film(handle: int, size: int) -> bool:
    try:
        there = os.fstat(handle)
    except OSError:
        return False
    return stat.S_ISREG(there.st_mode) and there.st_size == size


def _whatever_comes_first(one: Order) -> Order:
    """Its tracks as they lie in the file. Which of them Fritz names first is
    its owner's choice in Plex, and may be another tomorrow."""
    return replace(one, sounds=tuple(sorted(one.sounds, key=lambda s: s.track)))


class Films:
    def __init__(self, folder: Path, converter: Sequence[str] = (), clock: Callable[[], float] = time.time) -> None:
        self._folder, self._converter, self._clock = folder, tuple(converter), clock
        self._there: dict[str, Film] = {}
        self._used: dict[str, float] = {}

    def __iter__(self):
        return iter(list(self._there.values()))

    def of(self, film: object) -> Film:
        there = self._there.get(film) if isinstance(film, str) else None
        if there is None:
            raise No("there is no such film")
        self._used[there.id] = self._clock()
        return there

    def space(self, instead: Film | None = None) -> int:
        """Bytes there are for another film, once those under way have all
        they want; or for one in the place of `instead`."""
        wanting = sum(max(0, film.order.needs - film.size()) for film in self if film is not instead)
        given_back = instead.size() if instead is not None else 0
        return max(0, shutil.disk_usage(self._folder).free + given_back - SPARE - wanting)

    def cut(self, said: dict, shown: Iterable[Film | None] = ()) -> Film:
        """Begin to cut a film, or say which it is if that has begun. One that
        has come to nothing, or is another file by now, is cut afresh, unless
        a room shows it."""
        handles = _opened(said.get("handles"))
        try:
            wanted = order(said)
            same = next((film for film in self if film.order.key == wanted.key), None)
            if same is not None:
                other = _whatever_comes_first(same.order) != _whatever_comes_first(wanted)
                if not other and not same.hopeless():
                    return self.of(same.id)
                if any(film is same for film in shown):
                    raise No("that film is there already, cut in another way" if other else "that film can't be cut")
            if not self._converter or not os.path.isfile(self._converter[0]):
                raise No("there is no converter to cut it with")
            if len(self._there) - (same is not None) >= MOST_FILMS:
                raise No(f"there are {MOST_FILMS} films already")
            if not all(_is_the_film(one, wanted.size) for one in handles):
                raise No("what is handed in isn't the film it says")
            if wanted.needs > self.space(instead=same):
                raise No("there isn't room for it on the disk")
            if same is not None:
                self.drop(same.id)
            film = Film(wanted, handles, self._folder, self._converter)
            handles = []
        finally:
            _shut(handles)
        self._there[film.id] = film
        self._used[film.id] = self._clock()
        film.start()
        return film

    def drop(self, film_id: str) -> threading.Thread:
        self._used.pop(film_id, None)
        return self._there.pop(film_id).stop()

    def clear_left(self) -> None:
        """What a cinema that never came to its own end left, as when the PC
        lost its power. Before anything is cut."""
        for left in self._folder.glob("film-*"):
            logger.info("A film that was left from before is deleted.")
            shutil.rmtree(left, ignore_errors=True)

    def run_out(self, shown: Iterable[Film | None]) -> None:
        """Those no room shows, and none has for three days."""
        now, shown = self._clock(), {film.id for film in shown if film is not None}
        for film in self:
            if film.id in shown:
                self._used[film.id] = now
            elif self._used[film.id] + UNUSED <= now:
                logger.info("A film nobody has watched is deleted.")
                self.drop(film.id)

    def left(self) -> float | None:
        """Seconds until one could run out. Never past an hour: the PC's clock
        may be set, or the PC sleep."""
        return min((max(0.0, min(3600.0, used + UNUSED - self._clock())) for used in self._used.values()), default=None)

    def close(self) -> None:
        for clearing in [self.drop(film.id) for film in self]:
            clearing.join(1.5)
