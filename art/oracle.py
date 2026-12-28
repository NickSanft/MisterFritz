"""The faces of his oracle: the 22 old cards in his own hand (plan 28, F35).
Flat shapes on violet, with a gold line wherever one ends, as he is drawn
himself (him.py).

Every picture is ours. The names are centuries old; nothing is traced from,
or laid out after, anybody's deck.
"""
import json
import math
from pathlib import Path

import banner
import him
import ink
import numpy as np
import sigils
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIZE = (480, 824)
FINE = 2
X = SIZE[0] / 2

NIGHT, INK, DUSK, DEEP, VIOLET, RIM = "#07050d", "#120d1f", "#1a1236", "#271b50", "#35256e", "#7c5cf6"
GOLD, PAPER, LILAC, HAZE = "#e9b14c", "#f4e9cc", "#cfc3ff", "#4a34a0"

LEFT, TOP, RIGHT, BOTTOM = 24, 26, 456, 712        # what the scene has of the card
NOOK = 27                                           # how far its corners are cut away

_FONT = ROOT / "discord_art" / "fonts" / "bricolage-grotesque-latin-wght-normal.woff2"
FACE = json.loads((ROOT / "desktop" / "model" / "design" / "face.json").read_text(encoding="utf-8"))["marks"]
POSES = json.loads((ROOT / "art" / "design" / "poses.json").read_text(encoding="utf-8"))
SIX = ("moon", "gate", "key", "wave", "fork", "spire")


# --- What a scene is made of ---------------------------------------------------


def line(points, wide=1.6, alpha=1.0):
    return {"points": list(points), "width": wide, "fill": False, "alpha": alpha}


def shape(points, alpha=1.0):
    return {"points": list(points), "width": 0, "fill": True, "alpha": alpha}


def oval(x, y, rx, ry=None, start=0, end=360):
    ry = rx if ry is None else ry
    return [(x + rx * a, y + ry * b) for a, b in ink.arc(0, 0, 1, start, end)]


def bend(*points):
    """Along a curve from the first of those points to the last."""
    return [points[0], *sigils.curve(points)]


def out(x, y, r, degrees):
    """The point that far from there, clockwise from straight up."""
    a = math.radians(degrees)
    return x + r * math.sin(a), y - r * math.cos(a)


def star(x, y, r, turn=0, points=4, waist=0.3):
    corners = [out(x, y, r * (waist if n % 2 else 1), turn + 180 / points * n) for n in range(points * 2)]
    return shape([*corners, corners[0]])


def mark(name, x, y, tall, turn=0, wide=2.4):
    """One of his face's marks, nothing in it faint."""
    return [{**stroke, "alpha": 1.0} for stroke in ink.placed(ink.of_face(FACE[name], wide), tall / ink.BOX, x, y, turn)]


def thing(sheet, points, fill, wide=1.8, edge=GOLD):
    """A flat shape with a line round it."""
    sheet.draw([shape(points)], fill)
    sheet.draw([line([*points, points[0]], wide)], edge)


def glow(sheet, x, y, *steps):
    """Light in steps, as a woodcut has it: discs, each its radius and colour."""
    for r, paint in steps:
        sheet.draw([shape(oval(x, y, r))], paint)


def ground(sheet, paint):
    sheet.draw([shape([(0, 0), (SIZE[0], 0), SIZE, (0, SIZE[1])])], paint)


def sprinkled(seed, many, box, least=0.6, most=1.6, away=()):
    """Stars by chance, the same for good, and none in `away`'s circles."""
    chance, some = np.random.RandomState(seed), []
    while len(some) < many:
        x, y, r, alpha = (chance.uniform(*reach) for reach in ((box[0], box[2]), (box[1], box[3]), (least, most), (0.35, 0.9)))
        if all(math.dist((x, y), (ax, ay)) > ar for ax, ay, ar in away):
            some.append(shape(oval(x, y, r), alpha))
    return some


def circle(sheet, x, y, r, marked=True):
    """His circle, the hours round it and his six marks in it."""
    band = r * 0.16
    sheet.draw([line(oval(x, y, r), 2.2), line(oval(x, y, r - band), 1.2),
                *(line([out(x, y, r + 4, n * 6), out(x, y, r + (12 if n % 5 == 0 else 7), n * 6)], 1.2, 0.7) for n in range(60))], GOLD)
    if marked:
        for n, name in enumerate(SIX):
            sheet.draw(mark(name, *out(x, y, r - band / 2, n * 60), band * 0.8, n * 60, 2.8), LILAC)


def person(sheet, pose, scale, middle, top, **how):
    """Him, or what `how` leaves of him (him.drawn)."""
    said = POSES[pose] if isinstance(pose, str) else pose
    paint, cover = him.drawn(said["bones"], SIZE, scale, middle, top, said.get("turned", 0.0), wide=1.8, **how)
    sheet.lay(*(np.kron(part, np.ones((FINE, FINE, 1)[:part.ndim])) for part in (cover, paint)))


def moon(sheet, x, y, r, eighth):
    size = 2 * round(r * 1.02) * FINE
    paint, cover = banner.moon(eighth, size, 0.05)
    sheet.lay(cover, paint, round(x * FINE - size / 2), round(y * FINE - size / 2))


FINGERS = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")


def _of(side, *parts):
    return [name for name in him.bones() if name.startswith(side) and any(part in name for part in parts)]


def put(points, x, y, k=1.0, turn=0.0, flip=1):
    """Points round nothing, `k` times as large, turned clockwise, at (x, y)."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    return [(x + k * (c * flip * a - s * b), y + k * (s * flip * a + c * b)) for a, b in points]


def crescent(x, y, r, turn=0):
    """A thin moon, open to the right until it is turned."""
    return shape(put([*ink.arc(0, 0, 1, 60, 300), *reversed(ink.arc(0.42, 0, 0.87, 84, 276))], x, y, r, turn))


def drop(x, y, r):
    return shape([*bend((x, y - r * 1.9), (x + r * 0.2, y - r * 0.7), (x + r * 0.72, y - r * 0.4)), *oval(x, y, r * 0.75, None, -30, 210),
                  *bend((x - r * 0.72, y - r * 0.4), (x - r * 0.2, y - r * 0.7), (x, y - r * 1.9))])


def hand(sheet, side, wrist, tilt, twist, curls, thumb, scale, dyed):
    """One of his hands, reaching in from that side of him, its wrist there.
    `twist` turns it about its own arm; `tilt`, the whole arm."""
    s = -1 if side == "left" else 1
    each = curls if isinstance(curls[0], tuple) else (curls,) * 4
    pose = {f"{side}UpperArm": [twist, 0, 0]}
    for finger, its in zip(("Index", "Middle", "Ring", "Little"), each):
        pose |= {f"{side}{finger}{joint}": [0, 0, s * a] for joint, a in zip(("Proximal", "Intermediate", "Distal"), its)}
    pose |= {f"{side}Thumb{joint}": [0, s * a, 0] for joint, a in zip(("Metacarpal", "Proximal", "Distal"), thumb)}
    x, y = him.stands(f"{side}Hand")[:2]
    x, y = x * math.cos(tilt) - y * math.sin(tilt), x * math.sin(tilt) + y * math.cos(tilt)
    person(sheet, {"bones": pose, "turned": (0, 0, tilt)}, scale, x - (wrist[0] - X) / scale, y + wrist[1] / scale,
           bones=_of(side, "LowerArm", *FINGERS), dyed=dyed)


def teacup(sheet, x, y, k, turn, full):
    def at(points):
        return put(points, x, y, k, turn)
    sheet.draw([line(at(oval(25, -3, 9, 8, -110, 110)), 4.5 * k)], GOLD)
    thing(sheet, at([(-26, -14), *bend((-26, -14), (-24, 14), (-8, 15)), *bend((8, 15), (24, 14), (26, -14))]), PAPER)
    if full:
        thing(sheet, at([(-32, 15), (32, 15), (24, 20), (-24, 20)]), PAPER)
        for n in (-9, 3, 13):
            sheet.draw([line(at(bend((n, -20), (n - 9, -30), (n + 9, -36), (n, -48))), 1.8)], PAPER)
    else:
        sheet.draw([line(at([(-26, -14), (26, -14)]), 3)], GOLD)


def chain(sheet, way, long):
    """Links along that way, one flat and one on its edge."""
    steps = [0.0]
    for a, b in zip(way, way[1:]):
        steps.append(steps[-1] + math.dist(a, b))
    many = int(steps[-1] / long)
    for n in range(many):
        d = (n + 0.5) * steps[-1] / many
        x, y = (np.interp(d, steps, [p[i] for p in way]) for i in (0, 1))
        ax, ay = (np.interp(d + 1, steps, [p[i] for p in way]) - at for i, at in ((0, x), (1, y)))
        turn = math.degrees(math.atan2(ay, ax))
        sheet.draw([line(put(oval(0, 0, long * 0.72, long * (0.42 if n % 2 else 0.1)), x, y, 1, turn), 2)], GOLD)


def tower(sheet, x, y, w, tall):
    thing(sheet, [(x - w, y + tall), (x - w * 0.86, y + 26), (x + w * 0.86, y + 26), (x + w, y + tall)], INK, 2)
    top = [(x - w * 1.15, y + 26), (x - w * 1.15, y)]
    for n in range(3):
        a = x - w * 1.15 + n * w * 0.92
        top += [(a, y), (a + w * 0.46, y), (a + w * 0.46, y + 9), (a + w * 0.92, y + 9)]
    thing(sheet, [*top[:-2], (x + w * 1.15, y), (x + w * 1.15, y + 26)], INK, 2)
    for dy in (56, 118):
        thing(sheet, [(x - 6, y + dy + 22), (x - 6, y + dy + 6), *oval(x, y + dy + 6, 6, 8, 180, 360), (x + 6, y + dy + 22)], GOLD, 1)


# Beasts made of stars: where those are, and what runs between them. A line
# that comes back to where it began has something of the beast in it.
HOUND = ([(86, 0), (62, 10), (52, 26), (40, 40), (24, 62), (12, 92), (0, 78), (34, 104), (44, 84), (62, 74), (64, 104), (74, 104), (72, 56), (74, 26)],
         [(0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 0), (5, 6)])
WOLF = ([(88, 0), (66, 6), (54, 0), (54, 22), (38, 36), (22, 58), (10, 88), (-14, 70), (-6, 98), (32, 104), (44, 82), (60, 72), (62, 104), (74, 104), (74, 58), (78, 28)],
        [(0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 0), (6, 7, 8, 6)])
CRAYFISH = ([(50, 22), (61, 36), (59, 62), (55, 82), (68, 100), (50, 94), (32, 100), (45, 82), (41, 62), (39, 36),
             (78, 34), (74, 14), (80, 0), (86, 12), (98, 6), (92, 24), (22, 34), (26, 14), (20, 0), (14, 12), (2, 6), (8, 24)],
            [(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0), (10, 11, 12, 13, 14, 15, 10), (16, 17, 18, 19, 20, 21, 16), (1, 10), (9, 16)])


def figure(sheet, its, x, y, k, flip=1):
    stars, lines = its
    at = put(stars, x, y, k, 0, flip)
    sheet.draw([shape([at[n] for n in run], 0.24) for run in lines if run[0] == run[-1]], LILAC)
    sheet.draw([line([at[n] for n in run], 1.3, 0.85) for run in lines], LILAC)
    sheet.draw([star(*p, 8 if n % 4 == 0 else 5) for n, p in enumerate(at)], PAPER)


# --- The frame, the same on all ------------------------------------------------


def _window(bottom):
    """The scene's edge, its corners cut away in a quarter of a circle."""
    corners = ((LEFT, TOP, 90, 0), (RIGHT, TOP, 180, 90), (RIGHT, bottom, 270, 180), (LEFT, bottom, 360, 270))
    return [p for x, y, start, end in corners for p in ink.arc(x, y, NOOK, start, end)]


def _written(sheet, text, x, y, size, paint, weight=700, apart=0.0):
    """Words with their middle at (x, y), each letter `apart` from the next."""
    font = ImageFont.truetype(str(_FONT), size * FINE)
    font.set_variation_by_axes([weight])
    page = Image.new("L", sheet.full)
    pen, apart = ImageDraw.Draw(page), apart * FINE
    at = x * FINE - (font.getlength(text) + apart * (len(text) - 1)) / 2
    for n, letter in enumerate(text):
        pen.text((at + font.getlength(text[:n]) + apart * n, y * FINE), letter, 255, font, anchor="lm")
    sheet.lay(np.asarray(page, float) / 255, paint)


def framed(sheet, number, name):
    """The card round its scene: what is outside the window goes, and it gets
    its lines, its number and its name."""
    w, h = SIZE
    card = ink.covered(sheet.full, [shape([(x * FINE, y * FINE) for x, y in ink.rounded(0, 0, w, h, 26)])])
    bottom = BOTTOM if name else h - TOP        # their back is the same either way up
    window = _window(bottom)
    inside = ink.covered(sheet.full, [shape([(x * FINE, y * FINE) for x, y in window])])
    sheet.lay(1 - inside, INK)
    sheet.draw([line([*window, window[0]], 2.4)], GOLD)
    edge = ink.rounded(7, 7, w - 14, h - 14, 20)
    sheet.draw([line(edge, 1.4)], GOLD)
    sheet.draw([line(ink.rounded(1.5, 1.5, w - 3, h - 3, 25), 3)], RIM)
    sheet.draw([star(x, y, 9) for x in (LEFT + 3, RIGHT - 3) for y in (TOP + 3, bottom - 3)], GOLD)
    if name:
        plaque = [(X - 34, TOP), (X - 25, TOP - 13), (X + 25, TOP - 13), (X + 34, TOP), (X + 25, TOP + 13), (X - 25, TOP + 13)]
        thing(sheet, plaque, INK, 1.8)
        _written(sheet, number, X, TOP, 17, GOLD, 700, 1.0)
        _written(sheet, name.upper(), X, (BOTTOM + h - 7) / 2 + 1, 31 if len(name) < 15 else 25, PAPER, 700, 2.4)
    sheet.a, sheet.rgb = sheet.a * card, sheet.rgb * card[..., None]


# --- The scenes ----------------------------------------------------------------


def magician(sheet):
    """He lifts the lid, and the sky is under it."""
    table, dish = 566, 106
    ground(sheet, DUSK)
    glow(sheet, X + 24, 300, (300, DEEP), (222, VIOLET))
    sheet.draw(sprinkled(1, 70, (LEFT, TOP, RIGHT, table), away=[(X + 24, 300, 210)]), LILAC)
    circle(sheet, X + 24, 300, 190)
    sheet.draw(mark("bow", X + 24, 190, 58, wide=2.0), GOLD)
    # What the dish lets out.
    for wide, much in ((54, 0.28), (28, 0.3)):
        sheet.draw([shape([(dish - wide, table - 8), (dish + wide, table - 8), (dish + wide + 12, 286), (dish - wide - 12, 286)], much)], PAPER)
    person(sheet, "lifts the lid", 372, -0.065, 2.57)
    moon(sheet, dish - 4, 440, 27, 1)
    sheet.draw([star(406, 424, 15), star(384, 440, 7), star(396, 384, 8)], PAPER)
    sheet.draw([star(dish + 30, 492, 12), star(dish - 34, 384, 10), star(dish + 26, 366, 14), star(dish - 24, 512, 8),
                star(dish + 2, 336, 7), star(dish + 4, 536, 6)], PAPER)
    # The lid, held by its knob.
    def lid(points):
        return put(points, 108, 264, 1, 10)
    thing(sheet, lid(oval(0, -62, 8)), GOLD, 1.2)
    thing(sheet, lid([(-64, 0), *oval(0, 0, 58, 55, 180, 360), (64, 0), (64, 6), (-64, 6)]), LILAC)
    sheet.draw([line(lid(oval(0, 0, 44, 42, 200, 250)), 3)], PAPER)
    person(sheet, "lifts the lid", 372, -0.065, 2.57, bones=_of("right", *FINGERS))
    # On the table: a cup, a coin, a knife and a candle.
    cup, candle = 366, 424
    thing(sheet, [(cup - 13, table), (cup - 3, table - 7), (cup - 3, table - 24), *bend((cup - 3, table - 24), (cup - 22, table - 28), (cup - 19, table - 56)),
                  *bend((cup + 19, table - 56), (cup + 22, table - 28), (cup + 3, table - 24)), (cup + 3, table - 7), (cup + 13, table)], LILAC)
    thing(sheet, [(candle - 15, table), (candle - 5, table - 8), (candle - 5, table - 32), (candle + 5, table - 32), (candle + 5, table - 8), (candle + 15, table)], PAPER)
    glow(sheet, candle, table - 46, (17, HAZE))
    sheet.draw([shape([*bend((candle, table - 33), (candle - 12, table - 42), (candle, table - 64)),
                       *bend((candle, table - 64), (candle + 12, table - 42), (candle, table - 33))])], GOLD)
    # The table, its cloth, and the moon's way round along the hem.
    ground_at = [(0, table), (480, table), (480, 760), (0, 760)]
    thing(sheet, ground_at, INK, 2.2)
    for n in range(4):
        x = LEFT + n * 108
        thing(sheet, bend((x, table), (x + 12, table + 74), (x + 96, table + 74), (x + 108, table)), DEEP, 1.8)
        sheet.draw([line(bend((x - 4, table + 4), (x + 8, table + 88), (x + 100, table + 88), (x + 112, table + 4)), 1.1)], GOLD)
        sheet.draw([star(x + 54, table + 26, 9)], GOLD)
    for n, x in enumerate(range(80, 401, 64)):
        moon(sheet, x, 676, 15, n + 1 if n < 3 else n + 2)
        sheet.draw([line(oval(x, 676, 15), 1.4)], GOLD)
    thing(sheet, [(dish - 74, table - 9), (dish + 74, table - 9), (dish + 56, table), (dish - 56, table)], LILAC)
    thing(sheet, oval(X + 74, table - 5, 16, 5), GOLD, 1.4, INK)


THEIRS = {"glove": (INK, NIGHT), "coat": (LILAC, "#9c8fda"), "shirt": (GOLD, "#a87c2f")}


def lovers(sheet):
    """Two pairs of gloves. Above, the dark one is laid in the white; below,
    the white in the dark."""
    y = (TOP + BOTTOM) / 2
    ground(sheet, DUSK)
    glow(sheet, X, y, (262, DEEP), (176, VIOLET), (104, HAZE))
    sheet.draw(sprinkled(6, 80, (LEFT, TOP, RIGHT, BOTTOM), away=[(X, y, 176)]), LILAC)
    sheet.draw([line(oval(X, y, 176), 2.2), line(oval(X, y, 164), 1.0)], GOLD)
    sheet.draw([shape([out(X, y, 60, a - 4), out(X, y, 88 if n % 2 else 112, a), out(X, y, 60, a + 4)])
                for n, a in enumerate(range(0, 360, 15))], GOLD)
    sheet.draw([star(X, TOP + 62, 15), star(X - 26, TOP + 74, 7), star(X + 26, TOP + 74, 7)], GOLD)
    glow(sheet, X, y, (56, PAPER), (48, INK))
    sheet.draw([crescent(X - 3, y, 34, -40)], PAPER)
    sheet.draw([star(X + 17, y - 6, 9)], GOLD)

    def offered(wrist, dyed):
        hand(sheet, "left", wrist, 0.10, -2.45, (0.12, 0.2, 0.12), (0.1, 0.1, 0.0), 660, dyed)

    def laid(wrist, dyed):
        hand(sheet, "right", wrist, 0.16, 0.5, (0.22, 0.34, 0.2), (0.3, 0.1, 0.0), 660, dyed)

    offered((150, 222), {})
    laid((322, 176), THEIRS)
    # The same from the other side: the scene is turned about its middle, and
    # they are drawn once more.
    moved = round((SIZE[1] - TOP - BOTTOM) * FINE)
    sheet.a, sheet.rgb = (np.roll(it[::-1, ::-1], -moved, 0) for it in (sheet.a, sheet.rgb))
    sheet.draw([star(X, TOP + 62, 15), star(X - 26, TOP + 74, 7), star(X + 26, TOP + 74, 7)], GOLD)
    offered((150, 222), {})
    laid((322, 176), THEIRS)


def wheel(sheet):
    """His circle as a wheel: the moon's way round is its rim, and somebody in
    a white glove keeps it going."""
    x, y, r = X, 388, 178
    ground(sheet, DUSK)
    glow(sheet, x, y, (276, DEEP), (214, VIOLET))
    sheet.draw(sprinkled(10, 80, (LEFT, TOP, RIGHT, BOTTOM), away=[(x, y, 214)]), LILAC)
    sheet.draw([line([out(x, y, r + 6, n * 5), out(x, y, r + (18 if n % 6 == 0 else 11), n * 5)], 1.4) for n in range(72)], GOLD)
    glow(sheet, x, y, (r, INK), (r - 46, DEEP))
    for n in range(6):
        a = n * 60 + 30
        thing(sheet, [out(x, y, 60, a - 5), out(x, y, r - 46, a - 3.4), out(x, y, r - 46, a + 3.4), out(x, y, 60, a + 5)], HAZE, 1.6)
        sheet.draw([star(*out(x, y, 96, a), 8, a)], GOLD)
        sheet.draw(mark(SIX[n], *out(x, y, 96, n * 60), 32, n * 60, 2.6), LILAC)
    sheet.draw([line(oval(x, y, r), 2.8), line(oval(x, y, r - 46), 2.2), line(oval(x, y, r - 40), 1), line(oval(x, y, r - 6), 1)], GOLD)
    for n in range(8):
        at = out(x, y, r - 23, n * 45)
        moon(sheet, *at, 15.5, (n + 4) % 8)
        sheet.draw([line(oval(*at, 15.5), 1.3)], GOLD)
        sheet.draw([star(*out(x, y, r - 23, n * 45 + 22.5), 5, n * 45 + 22.5)], GOLD)
    glow(sheet, x, y, (60, INK))
    sheet.draw([line(oval(x, y, 60), 2.4), line(oval(x, y, 53), 1)], GOLD)
    sheet.draw(mark("bow", x, y, 74, wide=2.0), PAPER)
    # What goes up is full; what comes down isn't.
    teacup(sheet, x, y - r - 19, 1.0, 0, True)
    teacup(sheet, *out(x, y, r + 44, 46), 0.95, 112, False)
    sheet.draw([star(432, 272, 8), star(422, 296, 5), star(438, 318, 10), star(444, 350, 5), star(438, 380, 7), star(446, 412, 4)], GOLD)
    hand(sheet, "right", (376, 640), -0.78, 0.9, ((0.05, 0.05, 0.05), (1.1, 1.4, 0.7), (1.2, 1.4, 0.7), (1.2, 1.4, 0.7)), (0.6, 0.4, 0.2), 560, {})


def devil(sheet):
    """His empty coat on its stand, and the shadow that makes of it."""
    floor = 596
    coat = {"bones": {"leftUpperArm": [0, 0, -1.22], "rightUpperArm": [0, 0, 1.22]}}
    scale, top = 300, 2.4
    ground(sheet, DUSK)
    glow(sheet, X + 56, 250, (380, DEEP), (268, VIOLET), (176, HAZE))
    # The shadow on the wall, larger than what throws it.
    _, cover = him.drawn(coat["bones"], SIZE, scale, 0, top, worn=("coat", "lapel"), wide=1.8)
    much, aside, f = 1.3, 80, FINE
    big = Image.fromarray((cover * 255).astype("uint8")).resize((round(SIZE[0] * much * f), round(SIZE[1] * much * f)), Image.BICUBIC)
    shade = Image.new("L", sheet.full)
    shade.paste(big, (round((X + aside - X * much) * f), round((1 - much) * (floor + 8) * f)))
    x, y = X + aside, 124
    head = [shape(oval(x, y, 31, 40)), shape([(x - 34, 190), (x + 34, 190), (x + 26, 460), (x - 26, 460)]), shape([(x - 17, y + 20), (x + 17, y + 20), (x + 24, y + 66), (x - 24, y + 66)])]
    for side in (-1, 1):
        head.append(shape([(x + side * 10, y - 34), *bend((x + side * 10, y - 34), (x + side * 66, y - 30), (x + side * 60, y - 84)),
                           *bend((x + side * 60, y - 84), (x + side * 98, y - 6), (x + side * 26, y - 6))]))
    head = ink.covered(sheet.full, [{**s, "points": [(a * f, b * f) for a, b in s["points"]]} for s in head])
    sheet.lay(np.maximum(np.asarray(shade, float) / 255, head) * 0.9, NIGHT)
    for side in (-1, 1):
        sheet.draw([shape([*bend((x + side * 6, y + 4), (x + side * 13, y - 7), (x + side * 21, y - 5)),
                           *bend((x + side * 21, y - 5), (x + side * 15, y + 6), (x + side * 6, y + 4))])], PAPER)
    # The floor, and his circle on it.
    thing(sheet, [(0, floor), (480, floor), (480, 760), (0, 760)], INK, 2.2)
    for r, wide in ((186, 2.0), (158, 1.2), (66, 1.2)):
        sheet.draw([line(oval(X, floor + 56, r, r * 0.27), wide)], GOLD)
    for n in range(12):
        a, b = oval(X, floor + 56, 158, 158 * 0.27)[n * 5], oval(X, floor + 56, 186, 186 * 0.27)[n * 5]
        sheet.draw([line([a, b], 1.2)], GOLD)
    # The stand, and the coat's lining behind it.
    sheet.draw([shape([(X - 24, 246), (X + 24, 246), (X + 18, 380), (X + 34, floor + 14), (X - 34, floor + 14), (X - 18, 380)])], NIGHT)
    thing(sheet, [(X - 5, 156), (X + 5, 156), (X + 6, floor + 50), (X - 6, floor + 50)], HAZE)
    for side in (-1, 1):
        thing(sheet, [*bend((X, floor + 34), (X + side * 24, floor + 46), (X + side * 58, floor + 66)),
                      *bend((X + side * 52, floor + 74), (X + side * 24, floor + 58), (X, floor + 56))], HAZE)
        thing(sheet, [*bend((X + side * 4, 172), (X + side * 54, 176), (X + side * 44, 122)),
                      *bend((X + side * 44, 122), (X + side * 74, 194), (X + side * 4, 191))], HAZE)
    thing(sheet, oval(X, 153, 9), GOLD, 1.4, INK)
    person(sheet, coat, scale, 0, top, worn=("coat", "lapel", "button"))
    # The chains lie loose, their cuffs open.
    for side in (-1, 1):
        way = bend((X + side * 8, floor + 46), (X + side * 70, floor + 116), (X + side * 118, floor + 92), (X + side * 150, floor + 72))
        chain(sheet, way, 9)
        sheet.draw([line([(X + side * 166 + side * a, floor + 64 + b) for a, b in ink.arc(0, 0, 15, -140, 130)], 5)], GOLD)


def moonlit(sheet):
    """The hound and the wolf are stars, and the way goes on between two
    towers."""
    x, y, r = X, 202, 88
    shore, hills = 598, 476
    ground(sheet, DUSK)
    glow(sheet, x, y, (330, DEEP), (222, VIOLET), (140, HAZE))
    sheet.draw(sprinkled(18, 70, (LEFT, TOP, RIGHT, hills), away=[(x, y, 142)]), LILAC)
    sheet.draw([shape([out(x, y, r + 8, a - 3), out(x, y, r + (22 if n % 2 else 38), a), out(x, y, r + 8, a + 3)])
                for n, a in enumerate(range(0, 360, 12))], GOLD)
    moon(sheet, x, y, r, 2)
    sheet.draw([line(oval(x, y, r), 2.2)], GOLD)
    for n, (dx, dy) in enumerate(((-92, 126), (-52, 154), (-14, 172), (28, 164), (66, 146), (100, 118), (-6, 212), (16, 238))):
        sheet.draw([drop(x + dx, y + dy, 9 - n % 3)], GOLD)
    # The hills, the towers and the way between them.
    thing(sheet, [(0, 500), *bend((0, 500), (90, 440), (180, 480), (X, 470)), *bend((X, 470), (320, 440), (400, 500), (480, 452)), (480, 760), (0, 760)], DEEP, 2)
    for side in (-1, 1):
        tower(sheet, x + side * 184, 322, 25, 220)
    thing(sheet, [(0, 560), *bend((0, 560), (110, 500), (170, 560), (X, 530)), *bend((X, 530), (330, 506), (390, 566), (480, 536)), (480, 760), (0, 760)], INK, 2)
    way = [*bend((226, shore + 6), (330, 572), (150, 548), (X - 3, 474)), *bend((X + 5, 474), (190, 548), (400, 566), (282, shore + 6))]
    thing(sheet, way, PAPER, 1.6)
    figure(sheet, HOUND, 98, 392, 1.2)
    figure(sheet, WOLF, 382, 392, 1.2, -1)
    # The pool, and what comes up out of it.
    thing(sheet, [(0, shore), *bend((0, shore), (120, shore + 16), (X, shore - 12), (480, shore + 8)), (480, 760), (0, 760)], VIOLET, 2.2)
    for n in range(5):
        for m in range(4 + n % 2):
            at = LEFT + 30 + m * 112 - (n % 2) * 56
            sheet.draw([line(bend((at, shore + 28 + n * 18), (at + 12, shore + 21 + n * 18), (at + 24, shore + 28 + n * 18), (at + 36, shore + 35 + n * 18),
                                  (at + 48, shore + 28 + n * 18)), 1.5, 0.7)], LILAC)
    figure(sheet, CRAYFISH, X - 50, shore + 6, 1.0)


def back(sheet):
    """The same either way up, as nobody may know from it how a card lies."""
    x, y = X, SIZE[1] / 2
    ground(sheet, DUSK)
    for n in range(-8, 9):
        for m in range(-13, 14):
            if (n + m) % 2 == 0:
                at = x + n * 30, y + m * 30
                sheet.draw([star(*at, 5)], HAZE)
    lattice = []
    for n in range(-24, 25, 2):
        lattice += [line([(x + n * 30 - 450, y - 450), (x + n * 30 + 450, y + 450)], 1), line([(x + n * 30 + 450, y - 450), (x + n * 30 - 450, y + 450)], 1)]
    sheet.draw(lattice, HAZE)
    glow(sheet, x, y, (178, INK), (164, DEEP), (112, VIOLET))
    sheet.draw([line(oval(x, y, 178), 2.6), line(oval(x, y, 164), 1.2), line(oval(x, y, 112), 1.8), line(oval(x, y, 104), 1),
                *(line([out(x, y, 166, n * 5), out(x, y, 176, n * 5)], 1.3) for n in range(72))], GOLD)
    for n, name in enumerate(("moon", "gate", "key") * 2):
        sheet.draw(mark(name, *out(x, y, 138, n * 60), 38, n * 60, 2.6), LILAC)
        sheet.draw([star(*out(x, y, 138, n * 60 + 30), 9, n * 60 + 30)], GOLD)
    sheet.draw([shape([out(x, y, 66, a - 4), out(x, y, 80 if n % 2 else 96, a), out(x, y, 66, a + 4)]) for n, a in enumerate(range(0, 360, 15))], GOLD)
    glow(sheet, x, y, (60, INK))
    sheet.draw(mark("bow", x, y, 118, wide=1.8), PAPER)
    for turn in (0, 180):
        cx, cy = out(x, y, 270, turn)
        glow(sheet, cx, cy, (50, INK))
        sheet.draw([line(oval(cx, cy, 50), 2.2), line(oval(cx, cy, 43), 1)], GOLD)
        sheet.draw([crescent(*out(cx, cy, -2, turn), 28, turn + 90)], PAPER)
        sheet.draw([star(*out(cx, cy, -13, turn), 9, turn)], GOLD)


FACES = {
    1: ("I", "The Magician", magician),
    6: ("VI", "The Lovers", lovers),
    10: ("X", "Wheel of Fortune", wheel),
    15: ("XV", "The Devil", devil),
    18: ("XVIII", "The Moon", moonlit),
}


def card(n):
    """The card of that number, or the back they share."""
    number, name, scene = FACES[n] if n is not None else ("", "", back)
    sheet = ink.Sheet(SIZE, FINE)
    scene(sheet)
    framed(sheet, number, name)
    return sheet.picture()
