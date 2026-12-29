"""The pictures his cards on Discord carry, drawn as they are asked for (plan
28, F28, F31 and F32): a legendary's plate, a hand of cards, dice. Each a PNG
of some tens of KB, in some tens of milliseconds, with Pillow alone; not on the
event loop.

What one shows is in the words beside it too, for whoever can't see it. It
reaches nothing that reaches the agent.
"""
from __future__ import annotations

import functools
import io
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ART = Path(__file__).resolve().parent / "discord_art"
_FONT = ART / "fonts" / "bricolage-grotesque-latin-wght-normal.woff2"

# art/build.py's, and the paper his cards are printed on.
INK, RIM, LILAC, GOLD, DIM, FAINT = "#120d1f", "#7c5cf6", "#cfc3ff", "#e9b14c", "#3b3059", "#8f82ba"
PAPER, BLACK, RED = "#f5eddd", "#1d1533", "#b41f43"

WIDE = 720              # as wide as Discord shows one, on a screen of twice the points
_FINE = 3               # how much larger it is drawn, so that its edges are smooth


@functools.lru_cache(maxsize=64)
def _font(size: int, weight: int = 700) -> ImageFont.FreeTypeFont:
    """His own, or Pillow's where that can't be read."""
    try:
        font = ImageFont.truetype(str(_FONT), size)
        font.set_variation_by_axes([weight])
        return font
    except (OSError, NotImplementedError):
        return ImageFont.load_default(size)


def _png(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()


def _shrunk(picture: Image.Image) -> Image.Image:
    return picture.resize((picture.width // _FINE, picture.height // _FINE), Image.LANCZOS)


def _around(x: float, y: float, r: float, *turns: float) -> list[tuple[float, float]]:
    """Points on a circle, by degrees clockwise from the top."""
    return [(x + r * math.sin(math.radians(a)), y - r * math.cos(math.radians(a))) for a in turns]


# --- A legendary's plate -------------------------------------------------------

_PLATE_TALL = 300
_GAP = 9                # degrees between two of its parts


def plate(steps: list[tuple[str, bool, bool]], called: str = "parts") -> bytes:
    """His circle, an arc of it for each of `steps` (its name, whether it is in
    hand, whether something toward it is): gold, violet or dark. `called`: what
    they are, for the middle, "1 of 4 parts in hand"."""
    f = _FINE
    picture = Image.new("RGBA", (WIDE * f, _PLATE_TALL * f))
    draw = ImageDraw.Draw(picture)
    draw.rounded_rectangle((0, 0, picture.width - 1, picture.height - 1), 18 * f, INK)
    x, y, r = picture.width / 2, picture.height / 2, 116 * f
    for far, line in ((132, 1), (94, 1)):
        draw.ellipse((x - far * f, y - far * f, x + far * f, y + far * f), outline=DIM, width=line * f)
    for (ax, ay), (bx, by) in zip(_around(x, y, 128 * f, *range(0, 360, 10)), _around(x, y, 132 * f, *range(0, 360, 10))):
        draw.line((ax, ay, bx, by), RIM, f)
    each = 360 / len(steps)
    for n, (name, held, begun) in enumerate(steps):
        start, end = n * each + _GAP / 2, (n + 1) * each - _GAP / 2
        paint = GOLD if held else RIM if begun else DIM
        # Pillow's angles go clockwise from three o'clock.
        draw.arc((x - r, y - r, x + r, y + r), start - 90, end - 90, paint, 15 * f)
        for px, py in _around(x, y, r - 7.5 * f, start, end):
            draw.ellipse((px - 7.5 * f, py - 7.5 * f, px + 7.5 * f, py + 7.5 * f), paint)
        [(tx, ty)] = _around(x, y, 148 * f, (start + end) / 2)
        right = tx > x
        size, room = 20, (picture.width - tx if right else tx) - 16 * f
        while size > 11 and draw.textlength(name, _font(size * f, 600)) > room:
            size -= 1
        while draw.textlength(name, _font(size * f, 600)) > room:
            name = name.rstrip("…")[:-1].rstrip() + "…"
        draw.text((tx, ty), name, GOLD if held else LILAC, _font(size * f, 600), anchor="lm" if right else "rm")
    held = sum(1 for _, held, _ in steps if held)
    draw.text((x, y - 12 * f), f"{held} of {len(steps)}", GOLD if held else LILAC, _font(46 * f), anchor="mm")
    draw.text((x, y + 27 * f), f"{called} in hand", LILAC, _font(18 * f, 500), anchor="mm")
    return _png(_shrunk(picture))


# --- A hand of cards -----------------------------------------------------------

_CARD = (112, 158)
_ROW = 12               # cards in a row, one over the other where there is no room beside it


def _heart(x: float, y: float, s: float, down: int = 1) -> list[tuple[float, float]]:
    turns = [math.radians(a) for a in range(0, 360, 6)]
    return [(x + s * 16 * math.sin(t) ** 3 / 34,
             y - down * s * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t) + 2.5) / 34)
            for t in turns]


def _suit(draw: ImageDraw.ImageDraw, suit: str, x: float, y: float, s: float) -> None:
    """The sign of a suit, `s` across, its middle at (x, y)."""
    paint = RED if suit in ("Hearts", "Diamonds") else BLACK
    if suit == "Hearts":
        draw.polygon(_heart(x, y, s), paint)
    elif suit == "Diamonds":
        draw.polygon([(x, y - s * .56), (x + s * .4, y), (x, y + s * .56), (x - s * .4, y)], paint)
    else:
        draw.polygon([(x, y + s * .05), (x + s * .2, y + s * .52), (x - s * .2, y + s * .52)], paint)
        if suit == "Spades":
            draw.polygon(_heart(x, y - s * .06, s * .96, -1), paint)
        else:
            r = s * .235
            for cx, cy in ((x, y - s * .27), (x - s * .25, y + s * .1), (x + s * .25, y + s * .1), (x, y)):
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), paint)


@functools.lru_cache(maxsize=54)
def _face(rank: str, suit: str) -> Image.Image:
    f, (w, h) = _FINE, _CARD
    picture = Image.new("RGBA", (w * f, h * f))
    draw = ImageDraw.Draw(picture)
    edge = (0, 0, w * f - 1, h * f - 1)
    if rank == "Joker":
        paint = "#f2567a" if suit == "Red" else LILAC
        draw.rounded_rectangle(edge, 11 * f, INK, paint, 3 * f)
        draw.rounded_rectangle((8 * f, 8 * f, (w - 8) * f, (h - 8) * f), 6 * f, None, DIM, f)
        x, y = w * f / 2, h * f / 2
        for side in (-1, 1):            # his tie
            draw.polygon([(x, y), (x + side * 34 * f, y - 21 * f), (x + side * 34 * f, y + 21 * f)], paint)
        draw.ellipse((x - 9 * f, y - 9 * f, x + 9 * f, y + 9 * f), INK, paint, 3 * f)
        for at in (32, h - 32):
            draw.text((x, at * f), "JOKER", paint, _font(17 * f), anchor="mm")
        return _shrunk(picture)
    paint = RED if suit in ("Hearts", "Diamonds") else BLACK
    draw.rounded_rectangle(edge, 11 * f, PAPER, "#b9a98a", f)
    short = rank if rank.isdigit() else rank[0]
    x, y = w * f / 2, h * f / 2
    corner = Image.new("RGBA", picture.size)
    of = ImageDraw.Draw(corner)
    of.text((19 * f, 20 * f), short, paint, _font((24 if len(short) < 2 else 20) * f), anchor="mm")
    _suit(of, suit, 19 * f, 43 * f, 17 * f)
    picture.alpha_composite(corner)
    picture.alpha_composite(corner.rotate(180))
    if rank in ("Jack", "Queen", "King"):
        draw.rounded_rectangle((33 * f, 22 * f, (w - 33) * f, (h - 22) * f), 5 * f, None, paint, f)
        draw.text((x, y - 16 * f), short, paint, _font(50 * f), anchor="mm")
        _suit(draw, suit, x, y + 31 * f, 25 * f)
    else:
        _suit(draw, suit, x, y, (56 if rank == "Ace" else 38) * f)
    return _shrunk(picture)


def hand(cards: list[tuple[str, str]]) -> bytes:
    """The cards drawn (rank, suit), first to last, the corner of each seen."""
    (w, h), gap = _CARD, 8
    rows = [cards[n:n + _ROW] for n in range(0, len(cards), _ROW)]
    picture = Image.new("RGBA", (WIDE, len(rows) * (h + gap) - gap))
    step = min(w + gap, (WIDE - w) // max(1, len(rows[0]) - 1))
    left = (WIDE - w - step * (len(rows[0]) - 1)) // 2
    for n, row in enumerate(rows):
        for i, (rank, suit) in enumerate(row):
            picture.alpha_composite(_face(rank, suit), (left + i * step, n * (h + gap)))
    return _png(picture)


# --- His oracle ----------------------------------------------------------------

_OLD = (480, 824)       # one of the old cards, as art/arcana.py draws it


def _old(name: str, w: int) -> Image.Image:
    with Image.open(ART / "oracle" / f"{name}.webp") as card:
        return card.convert("RGBA").resize((w, round(w * _OLD[1] / _OLD[0])), Image.LANCZOS)


def oracle(cards: list[tuple[str, bool]]) -> bytes:
    """The old cards as they lie: each its file's name, and whether it is
    reversed. One on the deck it came from, three in a row, or five as a table
    is laid: whoever sits at it, and what is served."""
    if len(cards) == 1:
        rows, w, gap = [cards], 270, 0
    else:
        rows, w, gap = ([cards[:-3]] if len(cards) > 3 else []) + [cards[-3:]], 230, 15
    h = round(w * _OLD[1] / _OLD[0])
    picture = Image.new("RGBA", (WIDE, len(rows) * (h + gap) - gap))
    if len(cards) == 1:
        for n in (3, 2, 1):             # what is left of the deck, askew
            under = _old("back", w).rotate(-4 * n, Image.BICUBIC, expand=True)
            under = under.resize((round(under.width * h / under.height), h), Image.LANCZOS)
            picture.alpha_composite(under, ((WIDE - w) // 2 - 50 + 46 * n, 0))
    for n, row in enumerate(rows):
        left = (WIDE - len(row) * (w + gap) + gap) // 2 - (50 if len(cards) == 1 else 0)
        for i, (name, turned) in enumerate(row):
            card = _old(name, w)
            picture.alpha_composite(card.transpose(Image.Transpose.ROTATE_180) if turned else card, (left + i * (w + gap), n * (h + gap)))
    return _png(picture)


# --- The moon, and an event's cover --------------------------------------------

_MOON_AT = (600, 252)           # its middle on the cover: art/cover.py's


def moon(eighth: int) -> bytes:
    """The moon at that eighth of its way round, from 0, the new moon."""
    with Image.open(ART / "moons" / f"{eighth}.webp") as picture:
        return _png(picture)


def cover(eighth: int) -> bytes:
    """What an event of that night has over it: his circle, the moon in it."""
    with Image.open(ART / "cover.webp") as behind, Image.open(ART / "moons" / f"{eighth}.webp") as its:
        whole = behind.convert("RGBA")
        whole.alpha_composite(its.convert("RGBA"), tuple(at - side // 2 for at, side in zip(_MOON_AT, its.size)))
    return _png(whole.convert("RGB"))


# Where a film's poster stands on that night's cover, clear of his circle.
_POSTER = (76, 48, 332, 432)
# The most of a poster that is worked on: Plex is asked for one of 400 by 600.
_POSTER_POINTS = 4_000_000


def film_cover(eighth: int, poster: bytes) -> bytes:
    """The same for a film night: its poster beside the circle, in a thin
    frame. One that is no picture, or too large, raises ValueError or OSError."""
    with Image.open(io.BytesIO(poster), formats=("JPEG", "PNG", "WEBP")) as its:
        if its.width * its.height > _POSTER_POINTS:
            raise ValueError("the poster is too large")
        left, top, right, bottom = _POSTER
        shown = ImageOps.fit(its.convert("RGB"), (right - left, bottom - top), Image.Resampling.LANCZOS)
    with Image.open(io.BytesIO(cover(eighth))) as behind:
        whole = behind.convert("RGB")
    whole.paste(shown, (left, top))
    ImageDraw.Draw(whole).rectangle((left - 5, top - 5, right + 4, bottom + 4), outline=GOLD, width=2)
    return _png(whole)


# --- Dice ----------------------------------------------------------------------

_DIE = 118
DICE_SHOWN = 6
# The outline of each kind, as corners by degrees from the top.
_CORNERS = {4: (0, 120, 240), 6: (45, 135, 225, 315), 8: (0, 90, 180, 270), 10: (0, 72, 108, 180, 252, 288),
            12: tuple(range(0, 360, 36)), 20: tuple(range(0, 360, 60))}


def _die(sides: int, says: str, kept: bool, best: bool) -> Image.Image:
    f = _FINE
    picture = Image.new("RGBA", (_DIE * f, _DIE * f))
    draw = ImageDraw.Draw(picture)
    x = y = _DIE * f / 2
    r = _DIE * f * .46
    paint = GOLD if best else LILAC if kept else DIM
    line = 4 * f
    corners = _CORNERS.get(sides)
    if sides == 4:
        y += r * .22
    if corners:
        outline = _around(x, y, r * (1.05 if sides in (4, 6) else 1), *corners)
        draw.polygon(outline, INK)
        inner = {20: (0, 120, 240), 12: (0, 72, 144, 216, 288)}.get(sides)
        if inner:
            face = _around(x, y, r * .68, *inner)
            for point in face:
                near = sorted(outline, key=lambda p: math.dist(p, point))[:3 if sides == 20 else 1]
                for corner in near:
                    draw.line((*point, *corner), DIM, 2 * f)
            draw.line([*face, face[0]], DIM, 2 * f, joint="curve")
        draw.line([*outline, *outline[:2]], paint, line, joint="curve")
    else:
        draw.ellipse((x - r, y - r, x + r, y + r), INK, paint, line)
    size = {4: 34, 6: 50, 8: 44}.get(sides, 40) - 7 * max(0, len(says) - 2)
    draw.text((x, y), says, paint if kept else FAINT, _font(max(16, size) * f), anchor="mm")
    if not kept:
        draw.line((x - r * .62, y + r * .62, x + r * .62, y - r * .62), "#f2567a", 3 * f)
    return _shrunk(picture)


def dice(rolled: list[tuple[int, str, bool, bool]]) -> bytes:
    """Up to DICE_SHOWN of them in a row: the sides of each, what it shows,
    whether it counts, and whether it is a natural 20."""
    picture = Image.new("RGBA", (WIDE, _DIE))
    step = _DIE + 2
    left = (WIDE - step * len(rolled) + 2) // 2
    for i, one in enumerate(rolled):
        picture.alpha_composite(_die(*one), (left + i * step, 0))
    return _png(picture)
