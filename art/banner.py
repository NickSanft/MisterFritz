"""His banner on Discord (plan 28, F23): he holds the moon up before his
circle, and it is as it is that night. One picture to each eighth of its way
round, from the new moon on; discord_banner.py puts them up in turn.

The avatar covers the bottom left, so nothing is there but sky.
"""
import copy
import functools
import json
import math
from pathlib import Path

import him
import ink
import numpy as np

SIZE = (1360, 480)      # what Discord shows at 680 by 240, twice as fine
EIGHTHS = 8
FINE = 2

NIGHT, DUSK, GLOW = "#07050d", "#1a1236", "#4a34a0"
MOON, SEA, EARTHLIT = "#f4e9cc", "#cdbf9f", "#2b2348"
GOLD, LILAC = "#e9b14c", "#cfc3ff"

MIDDLE, RADIUS = (836, 250), 76         # the moon's, and the circle's round it
RING, HOURS = 176, 280                   # where his marks stand, and the hours beyond them
STARS = 130

POSES = Path(__file__).resolve().parent / "design" / "poses.json"

# The moon's seas as they are seen from the north of the earth, each by the
# middle of it (degrees east and north on the moon) and how far it reaches.
_SEAS = (
    (-16, 33, 19), (18, 28, 11.5), (30, 9, 14), (59, 17, 8), (51, -6, 12), (35, -15, 6.5), (-17, -20, 11), (-39, -24, 7.5),
    (-58, 20, 17), (-52, 3, 15), (-34, 6, 13), (-23, -9, 9), (4, 13, 5), *((east, 57 - abs(east) / 9, 4.5) for east in range(-42, 38, 8)),
)


def moon(n, size, dusk=0.16):
    """The moon at the `n`th eighth of its way: its colour, and how much of
    each pixel it covers. Lit on the right as it grows, as it is seen from
    the north of the earth. `dusk`: how wide the light takes to go."""
    along = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = along[None, :] * 1.02, -along[:, None] * 1.02
    far = np.hypot(x, y)
    z = np.sqrt(np.clip(1 - far * far, 0, 1))
    dark = np.zeros((size, size))
    for east, north, wide in _SEAS:
        a, b = math.radians(east), math.radians(north)
        apart = np.degrees(np.arccos(np.clip(x * math.sin(a) * math.cos(b) + y * math.sin(b) + z * math.cos(a) * math.cos(b), -1, 1)))
        dark = np.maximum(dark, np.clip((wide * 1.2 - apart) / (wide * 0.5), 0, 1))
    dark = dark * dark * (3 - 2 * dark)
    turn = 2 * math.pi * n / EIGHTHS
    lit = np.clip((x * math.sin(turn) - z * math.cos(turn)) / dusk, 0, 1)[..., None]
    if n == 0:
        lit = lit * 0
    ground = ink.colour(MOON) * (1 - dark[..., None]) + ink.colour(SEA) * dark[..., None]
    unlit = ink.colour(EARTHLIT) * (1 - 0.18 * dark[..., None])
    return ground * lit + unlit * (1 - lit), np.clip((1 - far) * size / 2 + 0.5, 0, 1)


def share_lit(n):
    return (1 - math.cos(2 * math.pi * n / EIGHTHS)) / 2


@functools.cache
def _his():
    """Him, as the sheet is drawn. The same in all eight."""
    said = json.loads(POSES.read_text(encoding="utf-8"))["holds the moon up"]
    drawn = him.drawn(said["bones"], (620, SIZE[1]), 500, -0.14, 1.99, said["turned"])
    return [np.kron(part, np.ones((FINE, FINE, 1)[:part.ndim])) for part in drawn]


def _round(x, y, r, wide=0.0, alpha=1.0):
    return {"points": ink.arc(x, y, r, 0, 360), "width": wide, "fill": not wide, "alpha": alpha}


def _circle():
    """The circle's lines, and the hours marked round it."""
    x, y = MIDDLE
    for r, wide, alpha in ((RADIUS + 26, 1.0, 0.5), (RING - 24, 1.2, 0.75), (RING + 24, 2.0, 0.95), (HOURS, 1.2, 0.5),
                           (HOURS + 86, 1.0, 0.3)):
        yield _round(x, y, r, wide, alpha)
    for n in range(72):
        a, long = math.radians(n * 5), 13 if n % 6 == 0 else 6
        yield {"points": [(x + r * math.sin(a), y - r * math.cos(a)) for r in (HOURS, HOURS + long)], "width": 1.2,
               "fill": False, "alpha": 0.5}


def _stars():
    chance = np.random.RandomState(28)      # its numbers are the same for good, whatever numpy
    for _ in range(STARS):
        x, y, r, alpha = (chance.uniform(*most) for most in ((0, SIZE[0]), (0, SIZE[1]), (0.5, 1.5), (0.2, 0.75)))
        yield _round(x, y, r, alpha=alpha)


def _across():
    """Each pixel's place, as the picture is drawn."""
    w, h = SIZE
    return (np.arange(w * FINE) + 0.5) / FINE, (np.arange(h * FINE) + 0.5)[:, None] / FINE


def sky(marks):
    """What is behind the moon and him, the same in all eight. `marks` are his
    six, as they stand round every public picture of his (build.py)."""
    sheet = ink.Sheet(SIZE, FINE)
    x, y = _across()
    near = np.exp(-(np.hypot(x - MIDDLE[0] - 60, (y - MIDDLE[1]) * 1.15) / 330) ** 2)[..., None] * 0.8
    dusk = np.clip((x - 60) / 760, 0, 1)
    dusk = (dusk * dusk * (3 - 2 * dusk))[None, :, None]
    ground = ink.colour(NIGHT) * (1 - dusk) + ink.colour(DUSK) * dusk
    sheet.lay(np.ones(near.shape[:2]), ground * (1 - near) + ink.colour(GLOW) * near)
    sheet.draw(list(_stars()), LILAC)
    sheet.draw(list(_circle()), GOLD)
    sheet.draw([stroke for mark in marks for stroke in mark], LILAC)
    return sheet


def banner(n, behind):
    """The banner for the `n`th eighth, before that sky."""
    sheet = copy.deepcopy(behind)

    def left(size):
        return [at * FINE - size // 2 for at in MIDDLE]

    lit = 2 * MIDDLE[1] * FINE          # as far as the top edge, and there it is nothing any more
    along = (np.arange(lit) + 0.5 - lit / 2) / FINE
    off = np.maximum(np.hypot(along[None, :], along[:, None]) - RADIUS, 0)
    glow = np.exp(-(off / 34) ** 1.2) * 0.5 * share_lit(n)
    x, y = left(lit)
    sheet.lay(glow[:sheet.full[1] - y], MOON, x, y)
    size = 2 * round(RADIUS * 1.02) * FINE
    paint, cover = moon(n, size)
    sheet.lay(cover, paint, *left(size))
    sheet.draw([_round(*MIDDLE, RADIUS, 1.2, 0.6)], MOON)
    paint, cover = _his()
    sheet.lay(cover, paint, sheet.full[0] - cover.shape[1])
    return sheet.picture().convert("RGB")
