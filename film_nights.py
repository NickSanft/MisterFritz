"""What is kept of film nights (plan 29, C5 and C24), in fritz.db: the
evenings that are to come, who is to show a film on their screen tonight, and
which evening is on at the cinema. The rest is discord_film_night's and
discord_cinema's.

A server has one showing and one evening at a time, and of nobody's name
anything but numbers: who shows it, and whom they asked. It is gone once the
film is over. Of the last evening at the cinema there is how many came and how
much was sent, and neither who nor what. It reaches nothing that reaches the
agent, and it blocks.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
from typing import Callable, NamedTuple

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


class Evening(NamedTuple):
    """One that is on at the cinema."""
    guild: int
    channel: int                # the card's
    card: int
    in_words: bool
    film: str
    name: str
    room: str                   # the cinema's own name for it
    until: int
    host: int                   # who opened it, and holds the film
    people: tuple[int, ...]     # who may come besides
    everybody: bool = False     # they all hold it
    thread: int = 0             # where its link is
    post: int = 0               # and in what he said there


class Last(NamedTuple):
    """The last evening there was at the cinema. None where that was gone
    before it could say."""
    at: int
    came: int | None
    served: int | None


@contextlib.contextmanager
def _db():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS film_nights (event INTEGER PRIMARY KEY, guild INTEGER NOT NULL, "
                     "channel INTEGER NOT NULL, film TEXT NOT NULL, starts INTEGER NOT NULL, owners INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS film_showings (guild INTEGER PRIMARY KEY, channel INTEGER NOT NULL, "
                     "card INTEGER NOT NULL, in_words INTEGER NOT NULL, film TEXT NOT NULL, name TEXT NOT NULL, room INTEGER NOT NULL, "
                     "host INTEGER NOT NULL, called TEXT NOT NULL, since INTEGER NOT NULL, begun INTEGER NOT NULL, post INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS cinema_evenings (guild INTEGER PRIMARY KEY, channel INTEGER NOT NULL, "
                     "card INTEGER NOT NULL, in_words INTEGER NOT NULL, film TEXT NOT NULL, name TEXT NOT NULL, room TEXT NOT NULL, "
                     "until INTEGER NOT NULL, host INTEGER NOT NULL, people TEXT NOT NULL, everybody INTEGER NOT NULL, "
                     "thread INTEGER NOT NULL, post INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS cinema_unsaid (room TEXT PRIMARY KEY, evening TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS cinema_last (one INTEGER PRIMARY KEY CHECK (one = 1), at INTEGER NOT NULL, "
                     "came INTEGER, served INTEGER)")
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


# ── At the cinema ──────────────────────────────────────────────────────────


# Who hears that somebody may come to an evening no more: they had themselves
# forgotten, or were taken off the server's list.
struck: Callable[[int], None] | None = None


def on(evening: Evening) -> None:
    """sqlite3.IntegrityError while another is on in that server."""
    with _db() as conn:
        conn.execute("INSERT INTO cinema_evenings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     evening._replace(people=json.dumps(evening.people)))


def _evenings(conn) -> list[Evening]:
    rows = conn.execute("SELECT guild, channel, card, in_words, film, name, room, until, host, people, everybody, thread, post "
                        "FROM cinema_evenings")
    return [one._replace(in_words=bool(one.in_words), people=tuple(json.loads(one.people)), everybody=bool(one.everybody))
            for one in map(Evening._make, rows)]


def evenings() -> list[Evening]:
    with _db() as conn:
        return _evenings(conn)


def uninvite(guild: int, user_id: str) -> bool:
    """They may ask him for no film in that server any more, and come to none
    of its evenings. Whether they were asked to one."""
    platform, number = fritz_utils.split_user_id(user_id)
    if platform != "discord" or not number.isdigit():
        return False
    them = int(number)
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        evening = next((one for one in _evenings(conn) if one.guild == guild and them in one.people), None)
        if evening is not None:
            conn.execute("UPDATE cinema_evenings SET people = ? WHERE guild = ?",
                         (json.dumps([who for who in evening.people if who != them]), guild))
    if evening is not None and struck is not None:
        struck(them)
    return evening is not None


def changed(evening: Evening) -> None:
    """Who may come, and who holds the film, by now."""
    with _db() as conn:
        conn.execute("UPDATE cinema_evenings SET people = ?, everybody = ? WHERE room = ?",
                     (json.dumps(evening.people), evening.everybody, evening.room))


def posted(evening: Evening) -> bool:
    """Where its link is to be, and in what he said there once he has: it is
    quite open then. Whether the evening is on still."""
    with _db() as conn:
        return conn.execute("UPDATE cinema_evenings SET thread = ?, post = ? WHERE room = ?",
                            (evening.thread, evening.post, evening.room)).rowcount > 0


def off(room: str, last: Last | None = None) -> Evening | None:
    """That evening is over, and `last` what came of it. None where it was
    over before: nobody closes one twice."""
    with _db() as conn:
        # Two may end it at once, and one of them has it.
        conn.execute("BEGIN IMMEDIATE")
        was = next((one for one in _evenings(conn) if one.room == room), None)
        if was is not None:
            conn.execute("DELETE FROM cinema_evenings WHERE room = ?", (room,))
            if last is not None:
                conn.execute("INSERT OR REPLACE INTO cinema_last VALUES (1, ?, ?, ?)", last)
        return was


def unsaid(evening: Evening) -> None:
    """It is over, and its card or its thread doesn't say so yet. Nobody's
    number is kept with it."""
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO cinema_unsaid VALUES (?, ?)", (evening.room, json.dumps(evening._replace(host=0, people=()))))


def still_unsaid() -> list[Evening]:
    with _db() as conn:
        return [one._replace(people=()) for (kept,) in conn.execute("SELECT evening FROM cinema_unsaid") for one in [Evening(*json.loads(kept))]]


def now_said(room: str) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM cinema_unsaid WHERE room = ?", (room,))


def last() -> Last | None:
    with _db() as conn:
        row = conn.execute("SELECT at, came, served FROM cinema_last").fetchone()
    return row and Last._make(row)


def forget(user_id: str) -> bool:
    """Call them to nothing any more, and forget what they show and which
    evening they may come to. Whether there was any of it."""
    platform, number = fritz_utils.split_user_id(user_id)
    if platform != "discord" or not number.isdigit():
        return False
    them, invited = int(number), False
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")         # one may begin, or end, just then
        had = conn.execute("DELETE FROM film_showings WHERE host = ?", (them,)).rowcount > 0
        for guild, called in conn.execute("SELECT guild, called FROM film_showings").fetchall():
            if them in (all_of_them := json.loads(called)):
                conn.execute("UPDATE film_showings SET called = ? WHERE guild = ?",
                             (json.dumps([who for who in all_of_them if who != them]), guild))
                had = True
        for guild, host, people in conn.execute("SELECT guild, host, people FROM cinema_evenings").fetchall():
            if them in (all_of_them := json.loads(people)) or them == host:
                conn.execute("UPDATE cinema_evenings SET host = ?, people = ? WHERE guild = ?",
                             (0 if them == host else host, json.dumps([who for who in all_of_them if who != them]), guild))
                had = invited = True
    if invited and struck is not None:
        struck(them)
    return had


def export(user_id: str) -> list[int]:
    """The servers in which they show a film, are to be called to one, or may
    come to an evening at the cinema, for /export."""
    platform, number = fritz_utils.split_user_id(user_id)
    if platform != "discord" or not number.isdigit():
        return []
    them = int(number)
    return sorted({*(one.guild for one in showings() if them in (one.host, *one.called)),
                   *(one.guild for one in evenings() if them in (one.host, *one.people))})
