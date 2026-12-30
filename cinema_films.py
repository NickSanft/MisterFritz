"""A film made ready for the cinema, and an evening with it
(plans/29-plex-watch-together.md, C24): what Fritz does between Plex on the one
side and the cinema (cinema_line) on the other.

He finds the title among those he may show, reads from Plex what its file is
made of and where it lies, and checks that this is inside a folder of the
library it is in. Only such a file is ever handed to the cinema.

All of it blocks. What doesn't go is told as NotNow, in words for his owner:
nobody else can ask for it. It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import contextlib
import logging
import time
from typing import Iterable, Iterator, NamedTuple

import cinema_line
import film_offer
import plex_client
import plex_guests
from cinema_line import Away, Cinema, Film, Here, Room
from film_offer import NotOffered, Offer
from plex_client import Title

logger = logging.getLogger(__name__)

NOT_TOLD = "It runs with my desktop app on this PC, and that hasn't told me of it since I started."
NO_ANSWER = "It doesn't answer. The desktop app starts it again by itself: give it a moment."
NO_FILE = "Its file couldn't be opened just now."
NOT_ON_DISCORD = "I am not on Discord just now, and its sign-in is the way in."
WONT = "It wouldn't have it. My log says why."
NO_ROOM = "The film wants {needs} of the disk, and there are {space} to spare."
OVER_LIMIT = "The film wants {needs} of the disk. The cinema may use {limit}, by Settings › Plex, and {used} of that are taken, or will be."
A_FILM = "A film"

# What is added to a film's own width for what else the line carries.
_MORE = 1.25


class NotNow(Exception):
    """What doesn't go, in words for his owner."""


class Ready(NamedTuple):
    title: Title
    offer: Offer
    film: Film | None           # as the cinema has it: None where it hasn't


def gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size < 9.95e9 else f"{size / 1e9:.0f} GB"


def why_not() -> str:
    """Why no evening can be opened just now, by what the desktop app said
    last; "" if one can. It asks nobody."""
    here = cinema_line.here()
    if here is None:
        return NOT_TOLD
    return here.wants or ("" if cinema_line.cinema() else NO_ANSWER)


def _there() -> tuple[Here, Cinema]:
    if why := why_not():
        raise NotNow(why)
    here, there = cinema_line.here(), cinema_line.cinema()
    if here is None or there is None:       # it went that moment
        raise NotNow(NO_ANSWER)
    return here, there


# ── What it offers ─────────────────────────────────────────────────────────


def _size(offer: Offer) -> str:
    width, height = offer.picture.width or 0, offer.picture.height or 0
    if width >= 3200:
        return "4K"
    return "1080p" if width > 1280 or height > 720 else "720p" if width > 1024 or height > 576 else f"{height}p"


def described(offer: Offer) -> str:
    """What friends will see, what it takes of the disk, and what isn't
    offered and why."""
    made = [rung.label for rung in offer.rungs if rung.kbps]
    others = " and ".join(made)
    if offer.original:
        wide = f" at {round(offer.picture.kbps / 1000)} Mbps" if (offer.picture.kbps or 0) >= 1000 else ""
        first = f"the film's own picture, {_size(offer)}{' in HDR' if offer.picture.bright else ''}{wide}"
        shows = f"It shows {first}" + (f", and {others} to whoever can't have that." if made else ".")
    else:
        shows = f"It shows {others}, made from the film."
    return " ".join((shows, *offer.why, f"It takes {gb(offer.needs)} of the disk."))


def carries(offer: Offer, line: int | None) -> str:
    """What the original asks of the owner's line, which sends `line` Mbps if
    they said so."""
    kbps = offer.picture.kbps or 0
    if not offer.original or not kbps:
        return ""
    each = kbps * _MORE / 1000
    if line is None:
        return f"Each who sees the film's own picture takes {each:.0f} Mbps of your line." if each >= 1 else ""
    many = int(line / each)
    if not many:
        return "Your line can't carry the film's own picture even to one: they see a smaller one."
    return f"Your line carries the film's own picture to {many} at once{'' if many >= 25 else '; whoever is beyond that sees a smaller one'}."


# ── The film ───────────────────────────────────────────────────────────────


_names: dict[str, str] = {}      # by Plex's number for each, of those asked after


def name(key: str) -> str:
    """What that film is called: for his owner's own list."""
    if key not in _names:
        try:
            _names[key] = plex_guests.called(plex_guests.look(key)[0])
        except plex_client.PlexError:
            return A_FILM
    return _names[key]


def _found(key: str) -> tuple[Title, Offer, str]:
    """The title, what of it is offered, and its file as Windows has it."""
    title, _ = plex_guests.look(key)
    _names[key] = plex_guests.called(title)
    offer = film_offer.offer(title)
    folders = [folder for one in plex_client.libraries() if one.key == title.library for folder in one.folders]
    return title, offer, film_offer.within(offer.path, folders)


@contextlib.contextmanager
def in_words() -> Iterator[None]:
    """Whatever doesn't go in here, as he says it."""
    try:
        yield
    except (NotOffered, plex_client.PlexError) as e:
        raise NotNow(f"{e} {getattr(e, 'cure', '')}".rstrip()) from e
    except Away as e:
        raise NotNow(NO_ANSWER) from e
    except cinema_line.No as e:
        logger.warning("The cinema won't: %s", e)
        raise NotNow(WONT) from e
    except OSError as e:
        logger.warning("A film's file couldn't be handed in: %s", type(e).__name__)
        raise NotNow(NO_FILE) from e


def _fits(here: Here, there: Cinema, films: list[Film], offer: Offer) -> None:
    # One that is still being cut takes more than it does now.
    used = sum(film.size if how_far(film) >= 1 else max(film.size, film.needs) for film in films)
    if here.disk is not None and offer.needs + used > here.disk * 10**9:
        raise NotNow(OVER_LIMIT.format(needs=gb(offer.needs), limit=f"{here.disk} GB", used=gb(used)))
    if offer.needs > (space := there.space()):
        raise NotNow(NO_ROOM.format(needs=gb(offer.needs), space=gb(space)))


def looked(key: str) -> Ready:
    """What there is to say of that title before anything is done with it."""
    _, there = _there()
    with in_words():
        title, offer, _ = _found(key)
        return Ready(title, offer, next((film for film in there.how().films if film.key == key), None))


def ready(key: str) -> Ready:
    """Have that title cut, or go on with it: how far it is."""
    here, there = _there()
    with in_words():
        title, offer, path = _found(key)
        films = there.how().films
        if not any(film.key == key for film in films):
            _fits(here, there, films, offer)        # its room is made as it is begun
        return Ready(title, offer, there.cut(key, path, offer.asked()))


def opened(key: str, people: Iterable[int], hosts: Iterable[int], poster: bytes | None) -> tuple[Room, str]:
    """An evening with that title, for those people, until its hour: and the
    whole of its link. Nobody comes in before the door is open
    (cinema_line.opens)."""
    film = ready(key)
    _, there = _there()
    door = there.door
    if door is None:
        raise NotNow(NOT_ON_DISCORD)
    with in_words():
        room = there.open(name(key)[:200], people, hosts, time.time() + cinema_line.LONGEST_S, film.film.id, poster)
    return room, door.address + room.path


def how_far(film: Film) -> float:
    """Of all its lanes: 1 once nobody waits for any of it."""
    return min(film.done.values())


def far(film: Film, offer: Offer) -> str:
    """How far each part of it is."""
    made = " and ".join(rung.label for rung in offer.rungs if rung.kbps)
    named = {"original": "the film's own picture", "sound": "the sound", "made": made}
    parts = []
    for lane in ("original", "sound", "made"):
        if lane in film.done:
            share = film.done[lane]
            parts.append(f"{named[lane]} {'is broken off' if lane in film.broken else 'is ready' if share >= 1 else f'at {int(share * 100)} %'}")
    return ", ".join(parts)
