"""The tables his games on Discord are played at, and the post he keeps in a
server, which is one of them (plan 28, F36 and F34): all that a button beneath
one has to know. It is kept in fritz.db, so the button works, and the game ends
when it said it would, though he was started anew meanwhile.

What anybody said there is in a seat of their own, and in no table's `state`:
so /forget has one place to take it from. All of it goes as the table is over.

It imports nothing of discord.py (discord_table has that side), and none of it
is for the event loop: it waits for whatever else writes to fritz.db.
"""
from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import time
from typing import NamedTuple

import fritz_utils

logger = logging.getLogger(__name__)

# One that ended this long ago, with him on Discord never since.
_FORGOTTEN_S = 30 * 24 * 60 * 60


class Table(NamedTuple):
    id: int                         # never one's that was before it: an old button finds nothing
    kind: str
    guild: int
    channel: int
    message: int                    # 0 until it is up
    by: str                         # "discord-7"; "" once they had him forget them
    state: dict
    ends: float
    picture: bytes | None
    seats: dict[str, dict]          # by whose they are, as they came

    def of(self, what: str) -> dict:
        """What each of them said of that."""
        return {who: said[what] for who, said in self.seats.items() if what in said}


@contextlib.contextmanager
def _kept():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS tables (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, guild INTEGER NOT NULL, "
                     "channel INTEGER NOT NULL, message INTEGER NOT NULL, by_user TEXT NOT NULL, state TEXT NOT NULL, ends REAL NOT NULL, "
                     "picture BLOB)")
        conn.execute("CREATE TABLE IF NOT EXISTS seats (table_id INTEGER NOT NULL, user_id TEXT NOT NULL, said TEXT NOT NULL, "
                     "UNIQUE (table_id, user_id))")
        yield conn


def _one(conn, number: int) -> Table | None:
    row = conn.execute("SELECT id, kind, guild, channel, message, by_user, state, ends, picture FROM tables WHERE id = ?",
                       (number,)).fetchone()
    if row is None:
        return None
    seats = conn.execute("SELECT user_id, said FROM seats WHERE table_id = ? ORDER BY rowid", (number,)).fetchall()
    return Table(*row[:6], json.loads(row[6]), *row[7:], {who: json.loads(said) for who, said in seats})


def lay(kind: str, guild: int, channel: int, by: str, state: dict, ends: float, picture: bytes | None = None) -> Table:
    with _kept() as conn:
        number = conn.execute("INSERT INTO tables (kind, guild, channel, message, by_user, state, ends, picture) "
                              "VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
                              (kind, guild, channel, by, json.dumps(state), ends, picture)).lastrowid
        return _one(conn, number)


def look(number: int) -> Table | None:
    with _kept() as conn:
        return _one(conn, number)


def there(kind: str, guild: int, channel: int | None = None) -> Table | None:
    """The one of that kind in the server, or in one channel of it."""
    with _kept() as conn:
        row = conn.execute("SELECT id FROM tables WHERE kind = ? AND guild = ?" + (" AND channel = ?" if channel else "")
                           + " ORDER BY id DESC", (kind, guild, *([channel] if channel else []))).fetchone()
        return _one(conn, row[0]) if row else None


def change(number: int, *, message: int | None = None, state: dict | None = None, ends: float | None = None,
           emptied: bool = False) -> Table | None:
    """That one, with what is given in place of what was there; and `emptied`
    of who sat at it."""
    new = {"message": message, "state": None if state is None else json.dumps(state), "ends": ends}
    new = {column: value for column, value in new.items() if value is not None}
    with _kept() as conn:
        conn.execute(f"UPDATE tables SET {', '.join(f'{column} = ?' for column in new)} WHERE id = ?", (*new.values(), number))
        if emptied:
            conn.execute("DELETE FROM seats WHERE table_id = ?", (number,))
        return _one(conn, number)


def sit(number: int, who: str, **said) -> Table | None:
    """What they say there, beside what they said before."""
    with _kept() as conn:
        table = _one(conn, number)
        if table is None:
            return None
        conn.execute("INSERT INTO seats VALUES (?, ?, ?) ON CONFLICT (table_id, user_id) DO UPDATE SET said = excluded.said",
                     (number, who, json.dumps({**table.seats.get(who, {}), **said})))
        return _one(conn, number)


def deal(number: int, its: dict[str, dict], state: dict, ends: float) -> None:
    """Something to each of those at it, and the table goes on. Whoever has
    left it meanwhile (forget, which waits for nobody) gets nothing."""
    with _kept() as conn:
        table = _one(conn, number)
        for who, said in its.items():
            if table is not None and who in table.seats:
                conn.execute("UPDATE seats SET said = ? WHERE table_id = ? AND user_id = ?",
                             (json.dumps({**table.seats[who], **said}), number, who))
        conn.execute("UPDATE tables SET state = ?, ends = ? WHERE id = ?", (json.dumps(state), ends, number))


def rise(number: int, who: str) -> Table | None:
    """They leave it."""
    with _kept() as conn:
        conn.execute("DELETE FROM seats WHERE table_id = ? AND user_id = ?", (number, who))
        return _one(conn, number)


def clear(number: int) -> None:
    with _kept() as conn:
        conn.execute("DELETE FROM seats WHERE table_id = ?", (number,))
        conn.execute("DELETE FROM tables WHERE id = ?", (number,))


def next_end() -> float | None:
    with _kept() as conn:
        return conn.execute("SELECT MIN(ends) FROM tables").fetchone()[0]


def due(now: float) -> list[int]:
    with _kept() as conn:
        return [number for number, in conn.execute("SELECT id FROM tables WHERE ends <= ? ORDER BY ends", (now,))]


def tidy() -> None:
    """Throw away what ended long ago, and nobody was there to end. Nightly
    (scheduler)."""
    try:
        for number in due(time.time() - _FORGOTTEN_S):
            clear(number)
    except (OSError, sqlite3.Error) as e:
        logger.warning("Old tables are still kept: %s", e)


def forget(user_id: str) -> bool:
    """Throw away what that person said at any, and that they laid one. The
    table stays, for the others. Whether there was anything."""
    with _kept() as conn:
        said = conn.execute("DELETE FROM seats WHERE user_id = ?", (user_id,)).rowcount
        return conn.execute("UPDATE tables SET by_user = '' WHERE by_user = ?", (user_id,)).rowcount + said > 0


def export(user_id: str) -> list[dict]:
    """What is kept of it, for /export."""
    with _kept() as conn:
        numbers = [number for number, in conn.execute(
            "SELECT id FROM tables WHERE by_user = ? UNION SELECT table_id FROM seats WHERE user_id = ?", (user_id, user_id))]
        its = [_one(conn, number) for number in numbers]
    return [{"kind": one.kind, "server": one.guild, "channel": one.channel, "yours": one.by == user_id, "said": one.seats.get(user_id, {})}
            for one in its if one]
