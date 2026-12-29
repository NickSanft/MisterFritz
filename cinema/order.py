"""What Fritz orders: which film, and what is to be cut from it.

He has it from Plex (`film_offer.py` in his own code), and it is read here as
strictly as if he were anybody: it ends up in a program's command line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .rooms import No

LONGEST_FILM = 12 * 60 * 60
MOST_BYTES = 2**42
HANDLES = 3                 # to the film: one for each converter at work
MOST_SOUNDS, MOST_WORDS = 6, 40
_KEY = re.compile(r"[0-9]{1,18}")
_LANGUAGE = re.compile(r"[A-Za-z0-9-]{1,20}")
_CODEC = re.compile(r"[a-z0-9_]{0,20}")


@dataclass(frozen=True)
class Picture:
    track: int
    codec: str
    original: bool          # it is sent as it is, too
    bright: str             # "pq" or "hlg" for HDR, else ""
    plain: bool             # whole pictures of square points


@dataclass(frozen=True)
class Made:
    name: str               # "large" or "small"
    width: int              # it fits into this, and is never made larger
    height: int
    kbps: int


@dataclass(frozen=True)
class Sound:
    track: int
    channels: int
    name: str = field(repr=False)
    language: str


@dataclass(frozen=True)
class Words:
    track: int
    name: str = field(repr=False)
    language: str
    forced: bool


@dataclass(frozen=True)
class Order:
    key: str                # Plex's number for the title: he knows it by that
    size: int               # of the film's file
    lasts: float            # seconds
    needs: int              # bytes of disk, at the most
    picture: Picture
    made: tuple[Made, ...]
    sounds: tuple[Sound, ...]
    words: tuple[Words, ...]


def _each(said: object, name: str, most: int) -> list[dict]:
    there = said.get(name) if isinstance(said, dict) else None
    if not isinstance(there, list) or len(there) > most or not all(isinstance(one, dict) for one in there):
        raise No(f"{name} isn't a list of {most} at most")
    return there


def _int(said: dict, name: str, least: int, most: int) -> int:
    value = said.get(name)
    if type(value) is not int or not least <= value <= most:
        raise No(f"{name} isn't a number from {least} to {most}")
    return value


def _yes(said: dict, name: str) -> bool:
    value = said.get(name)
    if type(value) is not bool:
        raise No(f"{name} isn't yes or no")
    return value


def _word(said: dict, name: str, shape: re.Pattern[str]) -> str:
    value = said.get(name)
    if not isinstance(value, str) or not shape.fullmatch(value):
        raise No(f"{name} isn't one")
    return value


def _name(said: dict) -> str:
    """Whoever made the file wrote it, and it is shown to people."""
    value = said.get("name")
    if not isinstance(value, str):
        raise No("a track has no name")
    return " ".join("".join(c if c.isprintable() and c != '"' else " " for c in value).split())[:80] or "A track"


def _language(said: dict) -> str:
    """Empty where the file doesn't say."""
    return "" if said.get("language") == "" else _word(said, "language", _LANGUAGE)


def _picture(said: object) -> Picture:
    if not isinstance(said, dict):
        raise No("there is no picture")
    bright = said.get("bright")
    if bright not in ("", "pq", "hlg"):
        raise No("bright isn't a kind of HDR")
    return Picture(_int(said, "track", 0, 999), _word(said, "codec", _CODEC), _yes(said, "original"), bright, _yes(said, "plain"))


def order(said: dict) -> Order:
    lasts = said.get("lasts")
    # NaN is in no such span.
    if type(lasts) not in (int, float) or not 1 <= lasts <= LONGEST_FILM:
        raise No(f"lasts isn't a time of up to {LONGEST_FILM // 3600} hours")
    made = tuple(Made(_word(one, "name", re.compile("large|small")), _int(one, "width", 16, 4096),
                      _int(one, "height", 16, 4096), _int(one, "kbps", 100, 50_000)) for one in _each(said, "made", 2))
    sounds = tuple(Sound(_int(one, "track", 0, 999), _int(one, "channels", 1, 64), _name(one), _language(one))
                   for one in _each(said, "sounds", MOST_SOUNDS))
    words = tuple(Words(_int(one, "track", 0, 999), _name(one), _language(one), _yes(one, "forced"))
                  for one in _each(said, "words", MOST_WORDS))
    picture = _picture(said.get("picture"))
    for names in ([one.name for one in made], [picture.track, *(one.track for one in (*sounds, *words))]):
        if len(set(names)) < len(names):
            raise No("the same is asked for twice")
    if not picture.original and not made:
        raise No("no picture is asked for")
    return Order(_word(said, "key", _KEY), _int(said, "size", 1, MOST_BYTES), float(lasts),
                 _int(said, "needs", 0, 2 * MOST_BYTES), picture, made, sounds, words)
