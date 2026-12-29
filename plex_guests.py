"""Whom he finds a film for, and out of which libraries (plan 29, C2).

His owner may ask anywhere. Anybody else only in a server his owner switched it
on in, and there only once they are named, or everybody is let in. And nobody is
shown a library that his owner hasn't ticked: one of their own films from home
is in Plex as any other is.

What is kept is in fritz.db: the servers, the accounts named in each, and the
libraries ticked, each with the Plex server it is on. No names, and nothing of
what anybody looked for. It reaches nothing that reaches the agent, and only
`find` and `look` reach Plex: they block.
"""
from __future__ import annotations

import contextlib
import re
import sqlite3

import fritz_utils
import plex_client

# A title as he writes it, with the year it is from.
_OF_YEAR = re.compile(r"(.*\S)\s*\(((?:18|19|20)\d\d)\)")
# As many titles of a kind as are looked through, the most that Plex is asked
# for: those of a library that isn't ticked are among them.
_LOOKS_AT = 50


class NoneTicked(plex_client.PlexError):
    words = "I haven't been told which of the Plex libraries I may show. My owner says so with /plex libraries."


class TooMany(plex_client.PlexError):
    words = "Too much in the library begins like that for me to look through. Give me more of the title."


@contextlib.contextmanager
def _db():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS plex_places (guild_id INTEGER PRIMARY KEY, everyone INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS plex_guests "
                     "(guild_id INTEGER NOT NULL, user_id TEXT NOT NULL, PRIMARY KEY (guild_id, user_id))")
        conn.execute("CREATE TABLE IF NOT EXISTS plex_shown "
                     "(server TEXT NOT NULL, library TEXT NOT NULL, PRIMARY KEY (server, library))")
        yield conn


# ── Who ────────────────────────────────────────────────────────────────────


def is_owner(user_id: str) -> bool:
    return bool(user_id) and fritz_utils.resolve_identity(user_id) == fritz_utils.ROOT_USER


def may_ask(user_id: str, guild_id: int | None) -> bool:
    """Whether that account may, in that server, or in no server. An account is
    named itself, whoever it is linked to: it is what his owner picked."""
    if is_owner(user_id):
        return True
    if not user_id or guild_id is None:
        return False
    with _db() as conn:
        return conn.execute("SELECT 1 FROM plex_places WHERE guild_id = ? AND (everyone OR EXISTS "
                            "(SELECT 1 FROM plex_guests WHERE guild_id = plex_places.guild_id AND user_id = ?))",
                            (guild_id, user_id)).fetchone() is not None


def switch_on(guild_id: int, everyone: bool) -> None:
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO plex_places VALUES (?, ?)", (guild_id, everyone))


def switch_off(guild_id: int) -> bool:
    """Whether it was on. Those named stay so, for when it is on again."""
    with _db() as conn:
        return conn.execute("DELETE FROM plex_places WHERE guild_id = ?", (guild_id,)).rowcount > 0


def place(guild_id: int) -> str:
    """"off", "named" or "everyone"."""
    with _db() as conn:
        row = conn.execute("SELECT everyone FROM plex_places WHERE guild_id = ?", (guild_id,)).fetchone()
    return "off" if row is None else "everyone" if row[0] else "named"


def name(guild_id: int, user_id: str) -> bool:
    """Whether they weren't named there yet."""
    with _db() as conn:
        return conn.execute("INSERT OR IGNORE INTO plex_guests VALUES (?, ?)", (guild_id, user_id)).rowcount > 0


def strike(guild_id: int, user_id: str) -> bool:
    """Whether they were named there."""
    with _db() as conn:
        return conn.execute("DELETE FROM plex_guests WHERE guild_id = ? AND user_id = ?", (guild_id, user_id)).rowcount > 0


def named(guild_id: int) -> list[str]:
    with _db() as conn:
        return [user for user, in conn.execute("SELECT user_id FROM plex_guests WHERE guild_id = ? ORDER BY rowid", (guild_id,))]


def forget(user_id: str) -> bool:
    """Take them off every list. Whether they were on any."""
    with _db() as conn:
        return conn.execute("DELETE FROM plex_guests WHERE user_id = ?", (user_id,)).rowcount > 0


def export(user_id: str) -> list[int]:
    """The servers they are named in, for /export."""
    with _db() as conn:
        return [guild for guild, in conn.execute("SELECT guild_id FROM plex_guests WHERE user_id = ? ORDER BY guild_id", (user_id,))]


# ── What ───────────────────────────────────────────────────────────────────


def ticked(server: str) -> set[str]:
    """The keys of the libraries of that Plex server that he may show."""
    with _db() as conn:
        return {library for library, in conn.execute("SELECT library FROM plex_shown WHERE server = ?", (server,))}


def tick(server: str, libraries) -> None:
    """Those, and none of its others."""
    with _db() as conn:
        conn.execute("DELETE FROM plex_shown WHERE server = ?", (server,))
        conn.executemany("INSERT OR IGNORE INTO plex_shown VALUES (?, ?)", [(server, library) for library in libraries])


def show(server: str, library: str, on: bool) -> None:
    """That one of its libraries, or not that one any more."""
    with _db() as conn:
        conn.execute("INSERT OR IGNORE INTO plex_shown VALUES (?, ?)" if on else
                     "DELETE FROM plex_shown WHERE server = ? AND library = ?", (server, library))


def _may_show(server: str) -> set[str]:
    if shown := ticked(server):
        return shown
    raise NoneTicked()


def find(words: str, most: int) -> list[plex_client.Title]:
    """What he may show that is called something like that, as Plex has it in
    order: at most `most`. That there is none is only said if it is known."""
    shown = _may_show(plex_client.server().id)
    found = plex_client.search(words, _LOOKS_AT)
    if not (his := [one for one in found if one.library in shown]) and len(found) >= _LOOKS_AT:
        raise TooMany()
    return his[:most]


def meant(words: str, most: int) -> list[plex_client.Title]:
    """Which of them `words` may mean: one that is called just that is that
    one, whatever else it is the beginning of. "Dune (2021)" is that year's."""
    words, year = " ".join(words.split()), None
    if of := _OF_YEAR.fullmatch(words):
        words, year = of[1], int(of[2])
    found = find(words, _LOOKS_AT)
    if year:
        found = [one for one in found if one.year == year] or found
    same = [one for one in found if one.name.casefold() == words.casefold()]
    return same if len(same) == 1 else found[:most]


def look(key: str) -> tuple[plex_client.Title, str]:
    """That title in full, and the number of the server it is on. One he may
    not show is as one that isn't there."""
    server = plex_client.server().id
    shown, title = _may_show(server), plex_client.title(key)
    if title.library not in shown:
        raise plex_client.NotFound()
    return title, server


# ── How he says it ─────────────────────────────────────────────────────────


def length(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    return " ".join(filter(None, (f"{hours} h" if hours else "", f"{rest} min" if rest or not hours else "")))


def facts(title: plex_client.Title) -> list[str]:
    """What it is, how long, and for whom."""
    if title.kind == "episode":
        what = " ".join(filter(None, ("An episode", f"{title.season}×{title.episode:02}" if title.season is not None and title.episode is not None else "")))
    else:
        what = {"film": "A film", "season": "A season"}.get(title.kind, "A show")
    long = f"{'some ' if title.kind == 'show' else ''}{length(title.minutes)}{' an episode' if title.kind == 'show' else ''}" if title.minutes else ""
    return [one for one in (what, long, title.rated) if one]


def called(title: plex_client.Title) -> str:
    """Its name in full: an episode's is seldom enough."""
    name = f"{title.show}: {title.name}" if title.show else title.name
    return f"{name} ({title.year})" if title.year and not title.show else name
