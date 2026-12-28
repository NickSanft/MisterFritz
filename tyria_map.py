"""A piece of the painted map of Tyria with its names off, and four zones it
may be in: what *Where in Tyria?* asks (plan 28, F36; discord_parlour).

The zones and their places are in gw2_data/zones.json, which
scripts/build_gw2_zones.py makes. The map is ArenaNet's, asked for as it is
needed, in tiles that anybody may ask for: it needs no key, and what is asked
says nothing of who plays. Nothing of it is kept.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import functools
import io
import json
import logging
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageStat

logger = logging.getLogger(__name__)

ZONES = Path(__file__).resolve().parent / "gw2_data" / "zones.json"
TILES = "https://tiles.guildwars2.com/1/1"          # the continent, and its surface
# Each step in is twice as near, and at the seventh a dot is one of the places'
# own units. The sixth is the nearest at which a zone looks like itself.
_ZOOM, _PER_DOT, _TILE = 6, 2, 256
SIZE = (720, 405)
RING = 30                       # round the middle, which is the place
MOST_EMPTY = 0.25               # of a piece: beyond the edge of the world there are no tiles
BAREST = 8                      # how much there is to see in one, on average (_to_see)
_TRIES = 5
AMONG = 4                       # names to choose from
_NEAR = 7                       # the others are of the zones this near

CHANCE = random.SystemRandom()
_client = httpx.Client(timeout=httpx.Timeout(8.0), follow_redirects=False)


class NoMap(Exception):
    """ArenaNet had no piece of it to give."""


class Zone(NamedTuple):
    name: str
    region: str
    levels: tuple[int, int]
    places: tuple[tuple[str, int, int], ...]

    @property
    def middle(self) -> tuple[float, float]:
        return tuple(sum(place[i] for place in self.places) / len(self.places) for i in (1, 2))


class Somewhere(NamedTuple):
    zone: Zone
    place: str                  # what the ring is round
    among: tuple[str, ...]      # the zone's name and three others', by the alphabet
    picture: bytes              # a JPEG


@functools.cache
def zones() -> tuple[Zone, ...]:
    return tuple(Zone(one["name"], one["region"], tuple(one["levels"]), tuple(map(tuple, one["places"])))
                 for one in json.loads(ZONES.read_text(encoding="utf-8"))["zones"])


def _tile(at: tuple[int, int]) -> Image.Image | None:
    answer = _client.get(f"{TILES}/{_ZOOM}/{at[0]}/{at[1]}.jpg")
    if answer.status_code in (403, 404):
        return None             # there is none of the empty sea
    answer.raise_for_status()
    return Image.open(io.BytesIO(answer.content)).convert("RGB")


def _to_see(picture: Image.Image) -> float:
    """How much stands out in it: 5 to 7 in open water, 15 and more in most."""
    small = picture.convert("L").resize((SIZE[0] // 4, SIZE[1] // 4), Image.BOX).filter(ImageFilter.FIND_EDGES)
    return ImageStat.Stat(small.crop((2, 2, small.width - 2, small.height - 2))).mean[0]


def piece(x: int, y: int) -> bytes:
    """The map round that place, a ring about it. Raises NoMap where too much
    of it is nowhere, or nothing is painted, and what httpx and Pillow do."""
    wide, tall = SIZE
    left, top = round(x / _PER_DOT) - wide // 2, round(y / _PER_DOT) - tall // 2
    needed = [(a, b) for a in range(left // _TILE, (left + wide - 1) // _TILE + 1)
              for b in range(top // _TILE, (top + tall - 1) // _TILE + 1)]
    with ThreadPoolExecutor(len(needed)) as pool:
        tiles = list(zip(needed, pool.map(_tile, needed)))
    picture, there = Image.new("RGB", SIZE), Image.new("L", SIZE)
    for (a, b), tile in tiles:
        if tile is not None:
            at = a * _TILE - left, b * _TILE - top
            picture.paste(tile, at)
            there.paste(255, (*at, at[0] + _TILE, at[1] + _TILE))
    if there.histogram()[0] > MOST_EMPTY * wide * tall:
        raise NoMap("too much of it is empty")
    if _to_see(picture) < BAREST:
        raise NoMap("there is nothing to know it by")
    # Drawn larger and brought down, as his other pictures are.
    f, middle = 4, RING + 6
    ring = Image.new("RGBA", (2 * middle * f,) * 2)
    pen = ImageDraw.Draw(ring)
    for r, line, colour in ((RING + 4, 9, "#120d1fd0"), (RING + 2, 5, "#e9b14c")):
        pen.ellipse([(middle - r) * f, (middle - r) * f, (middle + r) * f, (middle + r) * f], outline=colour, width=line * f)
    ring = ring.resize((2 * middle,) * 2, Image.LANCZOS)
    picture.paste(ring, (wide // 2 - middle, tall // 2 - middle), ring)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=88)
    return out.getvalue()


def _others(zone: Zone) -> list[str]:
    near = sorted((one for one in zones() if one != zone), key=lambda one: math.dist(one.middle, zone.middle))
    return [one.name for one in CHANCE.sample(near[:_NEAR], AMONG - 1)]


def somewhere() -> Somewhere:
    """Any zone, as likely as another, and any place in it. Raises NoMap.
    Not for the event loop: it waits for ArenaNet."""
    for _ in range(_TRIES):
        zone = CHANCE.choice(zones())
        place, x, y = CHANCE.choice(zone.places)
        try:
            picture = piece(x, y)
        except NoMap:
            continue
        except (httpx.HTTPError, OSError) as e:
            logger.warning("ArenaNet's map didn't answer: %s", type(e).__name__)
            raise NoMap("no answer") from e
        return Somewhere(zone, place, tuple(sorted([zone.name, *_others(zone)])), picture)
    raise NoMap("nothing but bare pieces")
