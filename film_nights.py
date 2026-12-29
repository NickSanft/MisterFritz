"""What is kept of film nights (plan 29, C5), in fritz.db: the evenings that
are to come, and who is to show a film on their screen tonight. The rest is
discord_film_night's.

A server has one showing at a time, and of nobody's name anything but numbers:
who shows it, and whom they asked him to call. It is gone once the film is
over. It reaches nothing that reaches the agent, and it blocks.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
from typing import NamedTuple

import fritz_utils


class Night(NamedTuple):
    """An event of his on a server's calendar, and its film's key in Plex."""
    event: int
    guild: int
    channel: int                # where it was asked for, and where its card goes up
    film: str
    starts: int
    owners: bool                # his owner asked for it, who may in any server


class Showing(NamedTuple):
    guild: int
    channel: int                # the card's
    card: int
    in_words: bool              # it is a plain message, as Discord refused the card
    film: str
    name: str
    room: int                   # the voice channel
    host: int
    called: tuple[int, ...]     # whom to call once it begins
    since: int
    begun: bool = False
    post: int = 0               # what he said then


@contextlib.contextmanager
def _db():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS film_nights (event INTEGER PRIMARY KEY, guild INTEGER NOT NULL, "
                     "channel INTEGER NOT NULL, film TEXT NOT NULL, starts INTEGER NOT NULL, owners INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS film_showings (guild INTEGER PRIMARY KEY, channel INTEGER NOT NULL, "
                     "card INTEGER NOT NULL, in_words INTEGER NOT NULL, film TEXT NOT NULL, name TEXT NOT NULL, room INTEGER NOT NULL, "
                     "host INTEGER NOT NULL, called TEXT NOT NULL, since INTEGER NOT NULL, begun INTEGER NOT NULL, post INTEGER NOT NULL)")
        yield conn


# ── The evenings to come ───────────────────────────────────────────────────


def expect(night: Night) -> None:
    """That one, or its time anew."""
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO film_nights VALUES (?, ?, ?, ?, ?, ?)", night)


def expected() -> list[Night]:
    with _db() as conn:
        rows = conn.execute("SELECT event, guild, channel, film, starts, owners FROM film_nights ORDER BY starts")
        return [one._replace(owners=bool(one.owners)) for one in map(Night._make, rows)]


def done(event: int) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM film_nights WHERE event = ?", (event,))


# ── Who shows one ──────────────────────────────────────────────────────────


def keep(showing: Showing) -> None:
    """In place of any other of that server."""
    row = showing._replace(called=json.dumps(showing.called))
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO film_showings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row)


def showings() -> list[Showing]:
    with _db() as conn:
        rows = conn.execute("SELECT guild, channel, card, in_words, film, name, room, host, called, since, begun, post FROM film_showings")
        return [one._replace(in_words=bool(one.in_words), called=tuple(json.loads(one.called)), begun=bool(one.begun))
                for one in map(Showing._make, rows)]


def begin(guild: int, card: int) -> tuple[int, ...] | None:
    """It has begun: whom to call, who are kept no longer. None if it isn't
    there any more, as whoever shows it had themselves forgotten."""
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT called FROM film_showings WHERE guild = ? AND card = ?", (guild, card)).fetchone()
        conn.execute("UPDATE film_showings SET begun = 1, called = '[]' WHERE guild = ? AND card = ?", (guild, card))
    return row and tuple(json.loads(row[0]))


def said(guild: int, card: int, post: int) -> None:
    """What he said as it began, if it is there still."""
    with _db() as conn:
        conn.execute("UPDATE film_showings SET post = ? WHERE guild = ? AND card = ?", (post, guild, card))


def over(guild: int) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM film_showings WHERE guild = ?", (guild,))


def forget(user_id: str) -> bool:
    """Call them to nothing any more, and forget what they show. Whether
    there was any of it."""
    platform, number = fritz_utils.split_user_id(user_id)
    if platform != "discord" or not number.isdigit():
        return False
    them = int(number)
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")         # one may begin, or end, just then
        had = conn.execute("DELETE FROM film_showings WHERE host = ?", (them,)).rowcount > 0
        for guild, called in conn.execute("SELECT guild, called FROM film_showings").fetchall():
            if them in (all_of_them := json.loads(called)):
                conn.execute("UPDATE film_showings SET called = ? WHERE guild = ?",
                             (json.dumps([who for who in all_of_them if who != them]), guild))
                had = True
    return had


def export(user_id: str) -> list[int]:
    """The servers in which they show a film, or are to be called to one, for
    /export."""
    platform, number = fritz_utils.split_user_id(user_id)
    if platform != "discord" or not number.isdigit():
        return []
    return [one.guild for one in showings() if int(number) in (one.host, *one.called)]
