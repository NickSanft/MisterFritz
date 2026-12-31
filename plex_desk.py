"""Settings › Plex at the desk (plan 29, C3): his owner lets him into their Plex
server there, says where their films are, and who may ask him for one.

companion_api hands it each question, of his owner's desks alone and whoever
runs his brain, as Discord's own commands do most of the same (discord_plex).
It answers with how things stand afterwards, in the part that was asked about:
the server, his servers on Discord, or the cinema (C24). The film evenings
there are opened from Discord alone; here they can be looked at and ended.

It imports nothing of discord.py: a brain that isn't on Discord has desks too.
It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Protocol

import cinema_films
import cinema_line
import discord_sign_in
import film_nights
import fritz_utils
import plex_client
import plex_guests
import plex_keys
import widgets
from companion_protocol import (CinemaEvening, CinemaFilm, CinemaLast, PlexAsk, PlexCinema, PlexLibrary, PlexPerson, PlexPlace,
                                PlexSaid, PlexState)

logger = logging.getLogger(__name__)

# What a library is called, unless Plex has one of that name.
_NAMED = {"films": "Films", "shows": "Shows"}

OFF = "I don't look at Plex: it is switched off for me."
NOWHERE_SAFE = "There is nowhere safe to keep a sign-in here: set GW2_KEY_SECRET, and start me again."
NOBODY_CAME = "Nobody allowed me on Plex's page in time. Begin again when you like."
SIGN_IN_FAILED = "The sign-in came to nothing. My log says why."
SIGNED_OUT = "I am signed out here. Take Mister Fritz off your devices at app.plex.tv too, under Settings, Authorized Devices."
NOT_IN = "I wasn't signed in."
NO_FOLDER = "There is no such folder on the PC I run on."
NOT_BESIDE = "The Plex server is on another PC, so I can't give it a folder of this one's. Add the library in Plex itself."
MADE = "Plex has it as “{name}”, and is looking through it. I may show what is in it."
HAD = "Plex had that folder already, as “{name}”. I may show what is in it."
NOT_ON_DISCORD = "I am not on Discord just now, so there is nobody there to ask me."
NOT_THERE = "I am not in that server any more."
NOT_LOOKED_UP = "Discord didn't tell me who is there. Try again shortly."
TOLD_S = 15.0
NO_CINEMA = "The cinema doesn't answer me just now."
ENDED = "The evening is over."
NOT_ON = "That evening was over already."
DELETED = "The film is deleted here. Plex's own is untouched."
SHOWS_IT = "That film is being shown, or is gone already."


class No(Exception):
    """What wasn't done, and why, in his words."""


class Servers(Protocol):
    """His servers on Discord, as they are asked for from a thread of the
    pool's (discord_plex.Servers)."""

    def names(self) -> list[tuple[int, str]]: ...

    def people(self, accounts: dict[int, list[str]]) -> dict[tuple[int, str], tuple[str, str]]:
        """What those are called there, and their handles: without whoever he
        can't find."""
        ...

    def knows(self, address: str) -> bool | None:
        """Whether Discord sends people back to that door after its sign-in."""
        ...

    def find(self, guild_id: int, words: str) -> list[tuple[str, str, str]] | None:
        """Those whose name there begins like that: account, name, handle.
        None when Discord didn't say."""
        ...


# Once he has logged in there (discord_plex.keep).
servers: Servers | None = None

# The sign-in his owner has to approve on Plex's page, and why the last one
# came to nothing.
_LOCK = threading.Lock()
_begun: plex_client.SignIn | None = None
_nothing = ""


# ── His way in ─────────────────────────────────────────────────────────────


def _sign_in(asked: PlexAsk) -> str:
    """Begin one, or go on with the one another desk began. A thread of its own
    waits for Plex: nobody else need."""
    global _begun, _nothing
    with _LOCK:
        if _begun is None:
            _nothing = ""
            try:
                _begun = plex_client.SignIn()
            except plex_keys.NoSecret:
                raise No(NOWHERE_SAFE) from None
            threading.Thread(target=_wait_for, args=(_begun,), name="plex-sign-in", daemon=True).start()
    return ""


def _wait_for(begun: plex_client.SignIn) -> None:
    global _begun, _nothing
    why = ""
    try:
        if not begun.wait():
            why = NOBODY_CAME
    except plex_client.PlexError as e:
        why = str(e)
    except Exception as e:
        logger.error("plex: a sign-in failed (%s)", type(e).__name__)
        why = SIGN_IN_FAILED
    with _LOCK:
        if _begun is begun:         # stopped, it is nobody's
            _begun, _nothing = None, why


def _stop_sign_in(asked: PlexAsk | None = None) -> str:
    global _begun, _nothing
    with _LOCK:
        if _begun is not None:
            _begun.stop()
        _begun, _nothing = None, ""
    return ""


def _sign_out(asked: PlexAsk) -> str:
    _stop_sign_in()
    return SIGNED_OUT if plex_keys.drop().was_in else NOT_IN


# ── The library ────────────────────────────────────────────────────────────


def _same(folder: str) -> str:
    return os.path.normcase(os.path.normpath(folder))


def _add_library(asked: PlexAsk) -> str:
    """A library of that folder, which he may show from then on. One that Plex
    has of it already is that one."""
    folder = asked.folder.strip()
    if not fritz_utils.plex_is_here():
        raise No(NOT_BESIDE)
    if not os.path.isabs(folder) or not os.path.isdir(folder):      # Plex takes it from its own place
        raise No(NO_FOLDER)
    server, there = plex_client.server().id, plex_client.libraries()
    said, library = HAD, next((one for one in there if one.kind == asked.kind and _same(folder) in map(_same, one.folders)), None)
    if library is None:
        name = _NAMED[asked.kind]
        if any(one.name == name for one in there):
            name = os.path.basename(os.path.normpath(folder)) or name
        said, library = MADE, plex_client.make_library(name, asked.kind, folder)
    plex_guests.show(server, library.key, True)
    return said.format(name=library.name)


def _scan(asked: PlexAsk) -> str:
    plex_client.scan(asked.library)
    return ""


def _show(asked: PlexAsk) -> str:
    plex_guests.show(plex_client.server().id, asked.library, asked.action == "show")
    return ""


def _libraries(shown: set[str]) -> list[PlexLibrary]:
    """Those of films and shows, and what each comes to. Once Plex is too slow
    to say so of one, or gone, it isn't asked of the rest: the desk waits."""
    told, asks = [], True
    for one in plex_client.libraries():
        if one.kind not in _NAMED:
            continue
        holds = None
        try:
            holds = plex_client.holds(one) if asks else None
        except plex_client.PlexError as e:
            logger.info("plex: a library couldn't be counted (%s)", type(e).__name__)
            asks = not isinstance(e, (plex_client.Slow, plex_client.NotRunning))
        told.append(PlexLibrary(
            key=one.key, name=one.name, kind=one.kind, folders=list(one.folders), titles=holds.titles if holds else None,
            unmatched=holds.unmatched if holds else 0, called=list(holds.called) if holds else [], scanning=one.scanning, shown=one.key in shown))
    return told


# ── A newer version ────────────────────────────────────────────────────────

NEWER = "Plex has a newer version, {version}: see Settings › Plex."
# His own note is left where it is for so long.
_HIS_NOTE_STAYS = timedelta(days=1)
# The version he has told his owner of.
_told = ""


def _note(newer: str) -> None:
    """That on his card on his owner's desk, once for each version; and off
    it again once it is in."""
    global _told
    if newer == _told:
        return
    owner, there = fritz_utils.ROOT_USER, widgets.note_of(fritz_utils.ROOT_USER)
    ours = there is not None and there.text == NEWER.format(version=_told)
    if newer and there is not None and not ours and datetime.now(timezone.utc) - datetime.fromisoformat(there.at) < _HIS_NOTE_STAYS:
        return                      # the next night, then
    if newer or ours:
        widgets.leave_note(owner, NEWER.format(version=newer) if newer else "")
    _told = newer


def nightly() -> None:
    """Whether Plex has a newer version (scheduler, while nobody is about). He
    puts none in: that restarts the server, and somebody may be watching."""
    if not fritz_utils.PLEX_ENABLED or plex_keys.load() is None:
        return
    try:
        newer = _plain(plex_client.update().newer)
    except plex_client.PlexError as e:
        logger.info("plex: whether there is a newer version can't be told tonight (%s)", type(e).__name__)
        return
    logger.info("plex: %s", f"there is a newer version, {newer}" if newer else "it is the newest version")
    _note(newer)


def _plain(version: str | None) -> str:
    return (version or "").split("-")[0]


def _newer() -> tuple[str, int | None]:
    """A newer version, and then how many are watching something."""
    newer = ""
    try:
        newer = _plain(plex_client.update(look=False).newer)
        if not newer:
            _note("")
        return newer, len(plex_client.playing()) if newer else 0
    except plex_client.PlexError as e:
        logger.info("plex: how it stands with a newer version it didn't say (%s)", type(e).__name__)
        return newer, None if newer else 0


# ── How it stands ──────────────────────────────────────────────────────────


def _state() -> PlexState:
    """How the server stands: as far as it says, and why no further."""
    begun = _begun
    sign_in = "waiting" if begun is not None else "in" if plex_keys.load() is not None else "out"
    known = {"enabled": True, "beside": fritz_utils.plex_is_here(), "server": "away", "version": "",
             "why": _nothing if sign_in == "out" else "", "sign_in": sign_in,
             "page": begun.url if begun is not None else "", "account": "", "plex_pass": False, "open_outside": False, "newer": "", "watching": 0,
             "libraries": []}
    try:
        here = plex_client.server()
        known |= {"version": here.version.split("-")[0], "server": "up" if here.claimed else "unclaimed"}
        if not here.claimed:
            raise plex_client.NoOwner()
        if sign_in == "in":
            # The libraries first: they are what the page is for.
            known["libraries"] = _libraries(plex_guests.ticked(here.id))
            whose = plex_client.account()
            known |= {"account": whose.name, "plex_pass": whose.plex_pass, "open_outside": whose.open_outside}
            known["newer"], known["watching"] = _newer()
    except plex_client.SignedOut as e:
        # The keys he has are of no more use: he is as good as out.
        known |= {"sign_in": "out", "why": str(e), "libraries": []}
    except plex_client.PlexError as e:
        known |= {"why": str(e)}
    return PlexState(**known)


# ── Who may ask, on Discord ────────────────────────────────────────────────


def _on_discord() -> Servers:
    if servers is None:
        raise No(NOT_ON_DISCORD)
    return servers


def _guild(asked: PlexAsk) -> int:
    guild_id = int(asked.place)
    if guild_id not in dict(_on_discord().names()):
        raise No(NOT_THERE)
    return guild_id


def _place(asked: PlexAsk) -> str:
    guild_id = _guild(asked)
    if asked.who == "off":
        plex_guests.switch_off(guild_id)
    else:
        plex_guests.switch_on(guild_id, everyone=asked.who == "everyone")
    return ""


def _allow(asked: PlexAsk) -> str:
    guild_id = _guild(asked)
    if not plex_guests.is_owner(asked.person):      # who may ask anywhere
        plex_guests.name(guild_id, asked.person)
    return ""


def _remove(asked: PlexAsk) -> str:
    guild_id = _guild(asked)
    plex_guests.strike(guild_id, asked.person)
    film_nights.uninvite(guild_id, asked.person)
    return ""


def _find(asked: PlexAsk) -> list[PlexPerson]:
    found = _on_discord().find(_guild(asked), asked.words)
    if found is None:
        raise No(NOT_LOOKED_UP)
    return [PlexPerson(person=account, name=name, handle=handle) for account, name, handle in found if not plex_guests.is_owner(account)]


def _places() -> list[PlexPlace]:
    his = _on_discord()
    guilds = his.names()
    named = {guild_id: plex_guests.named(guild_id) for guild_id, _ in guilds}
    called = his.people({guild_id: accounts for guild_id, accounts in named.items() if accounts})

    def person(guild_id: int, account: str) -> PlexPerson:
        name, handle = called.get((guild_id, account), ("", ""))
        return PlexPerson(person=account, name=name, handle=handle)

    return [PlexPlace(place=str(guild_id), name=name, who=plex_guests.place(guild_id),
                      people=[person(guild_id, account) for account in named[guild_id]]) for guild_id, name in guilds]


# ── The cinema ─────────────────────────────────────────────────────────────


def _the_cinema() -> cinema_line.Cinema:
    there = cinema_line.cinema()
    if there is None:
        raise No(NO_CINEMA)
    return there


def _end_evening(asked: PlexAsk) -> str:
    try:
        _the_cinema().end(asked.evening)
    except cinema_line.Away:
        raise No(NO_CINEMA) from None
    except cinema_line.No:
        raise No(NOT_ON) from None
    return ENDED


def _drop_film(asked: PlexAsk) -> str:
    try:
        _the_cinema().drop(asked.evening)
    except cinema_line.Away:
        raise No(NO_CINEMA) from None
    except cinema_line.No:
        raise No(SHOWS_IT) from None
    return DELETED


_door: tuple[str, bool | None, float] = ("", None, 0.0)     # where it is, whether Discord knows it, and until when that is taken as so


def _knows(address: str) -> bool | None:
    """Whether Discord knows that door. Settings asks every few seconds while
    something goes on there, and Discord isn't asked as often."""
    global _door
    if not address or servers is None:
        return None
    if _door[0] == address and time.monotonic() < _door[2]:
        return _door[1]
    known = None
    try:
        known = servers.knows(address)
    except Exception as e:
        logger.info("Whether Discord knows the cinema's door couldn't be asked: %s", type(e).__name__)
    _door = (address, known, time.monotonic() + TOLD_S)
    return known


def _cinema() -> PlexCinema:
    here, there = cinema_line.here(), cinema_line.cinema()
    now = None
    if there is not None:
        with contextlib.suppress(cinema_line.Away, cinema_line.No):
            now = there.how()
    names = {one.room: one.name for one in film_nights.evenings()}
    films = {film.id: cinema_films.name(film.key) for film in now.films} if now else {}
    address, last = here.address if here else "", film_nights.last()
    return PlexCinema(
        there=now is not None,
        evenings=[CinemaEvening(evening=room.id, name=names.get(room.id) or films.get(room.film, cinema_films.A_FILM), until=int(room.until),
                                came=room.came, served=room.served) for room in (now.rooms if now else [])],
        films=[CinemaFilm(evening=film.id, name=films[film.id], size=film.size, done=cinema_films.how_far(film), broken=bool(film.broken),
                          shown=any(room.film == film.id for room in now.rooms)) for film in (now.films if now else [])],
        last=CinemaLast(at=last.at, came=last.came, served=last.served) if last else None,
        back=address + discord_sign_in.BACK if address else "", known=_knows(address))


# ── What is asked ──────────────────────────────────────────────────────────

_OF_THE_SERVER: dict[str, Callable[[PlexAsk], str]] = {
    "status": lambda asked: "", "sign_in": _sign_in, "stop_sign_in": _stop_sign_in, "sign_out": _sign_out,
    "add_library": _add_library, "scan": _scan, "show": _show, "hide": _show}
_OF_DISCORD: dict[str, Callable[[PlexAsk], str]] = {
    "places": lambda asked: _on_discord() and "", "place": _place, "allow": _allow, "remove": _remove}
_OF_THE_CINEMA: dict[str, Callable[[PlexAsk], str]] = {
    "cinema": lambda asked: "", "end_evening": _end_evening, "drop_film": _drop_film}


def answer(asked: PlexAsk) -> PlexSaid:
    """`asked`, done, and how things stand after it. Not for a loop's own
    thread: it waits for Plex, for Discord and for fritz.db."""
    said = {"ask_id": asked.ask_id, "text": "", "done": True, "state": None, "places": None, "people": None}
    if not fritz_utils.PLEX_ENABLED:
        off = PlexState(enabled=False, beside=False, server="away", version="", why="", sign_in="out", page="", account="",
                        plex_pass=False, open_outside=False, newer="", watching=0, libraries=[])
        return PlexSaid(**{**said, "text": OFF, "done": asked.action == "status", "state": off})
    try:
        if asked.action == "find":
            said["people"] = _find(asked)
        else:
            said["text"] = (_OF_THE_SERVER | _OF_DISCORD | _OF_THE_CINEMA)[asked.action](asked)
    except (No, plex_client.PlexError) as e:
        said |= {"text": str(e), "done": False}
    if asked.action in _OF_THE_SERVER:
        said["state"] = _state()
    elif asked.action in _OF_THE_CINEMA:
        said["cinema"] = _cinema()
    elif asked.action in _OF_DISCORD and servers is not None:
        try:
            said["places"] = _places()
        except Exception as e:
            # What was asked for is done by now, or refused with its own words.
            logger.warning("plex: how his servers stand couldn't be told (%s)", type(e).__name__)
            if asked.action == "places":
                said |= {"text": NOT_LOOKED_UP, "done": False}
    return PlexSaid(**said)
