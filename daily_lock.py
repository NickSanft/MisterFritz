"""One lock a day, the same for everybody: four sigils of his seven, each once,
in the right order, in seven tries (plan 28, F33). It is Bulls and Cows, which
is older than any newspaper. /lock plays it (discord_games.Lock).

The day's answer is drawn the first time anybody asks, by the system's own
chance, and kept in fritz.db: it can't be worked out from the date. What
somebody tried is kept beside it, so that nobody begins again by asking again;
all of it for that day and the next.
"""
from __future__ import annotations

import contextlib
import json
import logging
import random
import sqlite3
from datetime import date, datetime, time, timedelta
from typing import NamedTuple

import fritz_utils

SIGILS = ("watch", "bell", "eye", "quill", "memory", "compass", "blade")
LONG, TRIES = 4, 7
_CHANCE = random.SystemRandom()
logger = logging.getLogger(__name__)

Try = tuple[str, ...]


class Game(NamedTuple):
    day: str
    answer: Try
    tries: tuple[Try, ...]

    @property
    def opened(self) -> bool:
        return self.answer in self.tries

    @property
    def over(self) -> bool:
        return self.opened or len(self.tries) >= TRIES

    def met(self, one: Try) -> tuple[int, int]:
        """How many of a try are in their place, and how many belong elsewhere."""
        in_place = sum(sigil == right for sigil, right in zip(one, self.answer))
        return in_place, len(set(one) & set(self.answer)) - in_place


def _today() -> date:
    return datetime.now().date()


def next_at(day: str) -> int:
    """When there is another: at midnight here, as Discord writes times."""
    return int(datetime.combine(date.fromisoformat(day) + timedelta(days=1), time()).timestamp())


@contextlib.contextmanager
def _kept():
    """Where they are, for one piece of work: another waits until it is done.
    Not for the event loop."""
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS lock_days (day TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS lock_tries "
                     "(user_id TEXT NOT NULL, day TEXT NOT NULL, tries TEXT NOT NULL, PRIMARY KEY (user_id, day))")
        # Yesterday's stays, for whoever is at it past midnight.
        old = ((_today() - timedelta(days=1)).isoformat(),)
        conn.execute("DELETE FROM lock_days WHERE day < ?", old)
        conn.execute("DELETE FROM lock_tries WHERE day < ?", old)
        yield conn


def _game(conn, user_id: str, day: str) -> Game | None:
    row = conn.execute("SELECT answer FROM lock_days WHERE day = ?", (day,)).fetchone()
    if row is None:
        return None
    tried = conn.execute("SELECT tries FROM lock_tries WHERE user_id = ? AND day = ?", (user_id, day)).fetchone()
    return Game(day, tuple(json.loads(row[0])), tuple(map(tuple, json.loads(tried[0]))) if tried else ())


def _todays(conn, user_id: str) -> Game:
    day = _today().isoformat()
    conn.execute("INSERT OR IGNORE INTO lock_days VALUES (?, ?)", (day, json.dumps(_CHANCE.sample(SIGILS, LONG))))
    return _game(conn, user_id, day)


def look(user_id: str) -> Game:
    """Today's, as far as they are with it."""
    with _kept() as conn:
        return _todays(conn, user_id)


def attempt(user_id: str, day: str, one: Try) -> Game:
    """That day's, after this try: as it was, where it is over or they tried
    that before. Today's, if that day's is gone."""
    if len(one) != LONG or len(set(one)) != LONG or not set(one) <= set(SIGILS):
        raise ValueError("no such try")
    with _kept() as conn:
        game = _game(conn, user_id, day)
        if game is None:
            return _todays(conn, user_id)
        if game.over or one in game.tries:
            return game
        conn.execute("INSERT OR REPLACE INTO lock_tries VALUES (?, ?, ?)", (user_id, day, json.dumps([*game.tries, one])))
        return _game(conn, user_id, day)


def tidy() -> None:
    """Throw away those of days gone by, though nobody plays. Nightly
    (scheduler)."""
    try:
        with _kept():
            pass
    except (OSError, sqlite3.Error) as e:
        logger.warning("Old locks are still kept: %s", e)


def forget(user_id: str) -> bool:
    """Throw away what that person tried. Whether there was any."""
    with _kept() as conn:
        return conn.execute("DELETE FROM lock_tries WHERE user_id = ?", (user_id,)).rowcount > 0


def export(user_id: str) -> list[dict]:
    """What is kept of it, for /export."""
    with _kept() as conn:
        rows = conn.execute("SELECT day, tries FROM lock_tries WHERE user_id = ? ORDER BY day", (user_id,)).fetchall()
    return [{"day": day, "tries": json.loads(tries)} for day, tries in rows]
