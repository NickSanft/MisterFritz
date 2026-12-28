"""What the cards of his oracle are made with (plan 28, F35): the frame they
all have, and the things and beasts in them. What is on each is in arcana.py.

Flat shapes on violet, with a gold line wherever one ends, as he is drawn
himself (him.py).
"""
import json
import math

import banner
import him
import ink
import numpy as np
import sigils
from marks import FACE, ROOT, SIX, whole
from PIL import Image, ImageDraw, ImageFont

SIZE = (480, 824)
FINE = 2
X = SIZE[0] / 2

NIGHT, INK, DUSK, DEEP, VIOLET, RIM = "#07050d", "#120d1f", "#1a1236", "#271b50", "#35256e", "#7c5cf6"
GOLD, PAPER, LILAC, HAZE = "#e9b14c", "#f4e9cc", "#cfc3ff", "#4a34a0"

LEFT, TOP, RIGHT, BOTTOM = 24, 26, 456, 712        # what the scene has of the card
NOOK = 27                                           # how far its corners are cut away

_FONT = ROOT / "discord_art" / "fonts" / "bricolage-grotesque-latin-wght-normal.woff2"
POSES = json.loads((ROOT / "art" / "design" / "poses.json").read_text(encoding="utf-8"))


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
    return whole(ink.placed(ink.of_face(FACE[name], wide), tall / ink.BOX, x, y, turn))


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


def of_him(side, *parts):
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


def hand(sheet, side, wrist, tilt, twist, curls, thumb, scale, dyed=None, parts=("LowerArm", *FINGERS)):
    """One of his hands, reaching in from that side of him, its wrist there.
    `twist` turns it about its own arm; `tilt`, the whole arm. `parts`: what of
    the arm is there."""
    s = -1 if side == "left" else 1
    each = curls if isinstance(curls[0], tuple) else (curls,) * 4
    pose = {f"{side}UpperArm": [twist, 0, 0]}
    for finger, its in zip(("Index", "Middle", "Ring", "Little"), each):
        pose |= {f"{side}{finger}{joint}": [0, 0, s * a] for joint, a in zip(("Proximal", "Intermediate", "Distal"), its)}
    pose |= {f"{side}Thumb{joint}": [0, s * a, 0] for joint, a in zip(("Metacarpal", "Proximal", "Distal"), thumb)}
    x, y = him.stands(f"{side}Hand")[:2]
    x, y = x * math.cos(tilt) - y * math.sin(tilt), x * math.sin(tilt) + y * math.cos(tilt)
    person(sheet, {"bones": pose, "turned": (0, 0, tilt)}, scale, x - (wrist[0] - X) / scale, y + wrist[1] / scale,
           bones=of_him(side, *parts), dyed=dyed)


def pillar(sheet, x, top, foot, w, paint):
    thing(sheet, [(x - w, foot), (x - w, top), (x + w, top), (x + w, foot)], paint)
    for at in (-0.45, 0, 0.45):
        sheet.draw([line([(x + w * at, top + 16), (x + w * at, foot - 16)], 1.1, 0.6)], GOLD)
    for y, up in ((top, 1), (foot, -1)):
        thing(sheet, [(x - w * 1.35, y), (x + w * 1.35, y), (x + w * 1.12, y + up * 14), (x - w * 1.12, y + up * 14)], paint)


def rose(sheet, x, y, r, paint=PAPER):
    for n in range(5):
        thing(sheet, oval(*out(x, y, r * 0.55, n * 72), r * 0.52), paint, 1.4)
    thing(sheet, oval(x, y, r * 0.5), paint, 1.4)
    sheet.draw([line([out(x, y, r * 0.4 * (1 - n / 40), n * 22) for n in range(34)], 1.4)], GOLD)


def leaf(sheet, x, y, long, turn, paint=HAZE):
    thing(sheet, put([*bend((0, 0), (long * 0.3, -long * 0.55), (0, -long)), *bend((0, -long), (-long * 0.3, -long * 0.55), (0, 0))], x, y, 1, turn), paint, 1.4)
    sheet.draw([line(put([(0, 0), (0, -long * 0.72)], x, y, 1, turn), 1.1)], GOLD)


def key(sheet, x, y, long, turn, paint=GOLD):
    """A key, its bow up, its middle there."""
    def at(points):
        return put(points, x, y, long / 100, turn)
    thing(sheet, at([(-4, -22), (4, -22), (4, 50), (-4, 50)]), paint, 1.4, INK)
    for y0, wide in ((26, 22), (38, 16)):
        thing(sheet, at([(4, y0), (wide, y0), (wide, y0 + 7), (4, y0 + 7)]), paint, 1.4, INK)
    sheet.draw([line(at(oval(0, -36, 13)), long * 0.075 + 2.6)], INK)
    sheet.draw([line(at(oval(0, -36, 13)), long * 0.075)], paint)


def hat(sheet, x, y, k, turn=0.0):
    """A top hat, the middle of its brim there."""
    def at(points):
        return put(points, x, y, k, turn)
    thing(sheet, at([(-19, 0), *bend((-19, 0), (-16, -20), (-21, -40)), *bend((21, -40), (16, -20), (19, 0))]), INK)
    thing(sheet, at([(-19, 0), (-18, -10), (18, -10), (19, 0)]), VIOLET, 1.4)
    thing(sheet, at([(-33, -5), *bend((-33, -5), (0, 9), (33, -5)), *bend((33, -5), (30, 3), (0, 7), (-30, 3), (-33, -5))]), INK)


def crown(sheet, x, y, k):
    """A crown, the middle of its foot there."""
    def at(points):
        return put(points, x, y, k)
    thing(sheet, at([(-30, 0), (-38, -40), (-19, -22), (0, -50), (19, -22), (38, -40), (30, 0)]), GOLD, 1.6, INK)
    for a, b in ((-38, -44), (0, -55), (38, -44)):
        thing(sheet, oval(*at([(a, b)])[0], 5 * k), PAPER, 1.4, INK)


def lid(sheet, x, y, k, turn=0.0):
    """What keeps a dish warm, the middle of its rim there."""
    def at(points):
        return put(points, x, y, k, turn)
    thing(sheet, at(oval(0, -62, 8)), GOLD, 1.2)
    thing(sheet, at([(-64, 0), *oval(0, 0, 58, 55, 180, 360), (64, 0), (64, 6), (-64, 6)]), LILAC)
    sheet.draw([line(at(oval(0, 0, 44, 42, 200, 250)), 3 * k)], PAPER)


def salver(sheet, x, y, w):
    thing(sheet, [(x - w, y - 3), (x + w, y - 3), *bend((x + w, y - 3), (x + w * 0.8, y + 6), (x + w * 0.6, y + 6)), (x - w * 0.6, y + 6),
                  *bend((x - w * 0.6, y + 6), (x - w * 0.8, y + 6), (x - w, y - 3))], LILAC, 1.6)


def rays(sheet, x, y, near, far, longer, many, start=0, end=360):
    """Light round something, every other ray longer."""
    for n in range(many):
        a = start + (end - start) * n / many
        half = 0.27 * (end - start) / many
        sheet.draw([shape([out(x, y, near, a - half), out(x, y, longer if n % 2 else far, a), out(x, y, near, a + half)])], GOLD)


def sunflower(sheet, x, y, r, foot, sway=0):
    sheet.draw([line(bend((x + sway, foot), (x + sway, (y + foot) / 2), (x, y)), 2.4)], GOLD)
    for side in (-1, 1):
        leaf(sheet, x + sway * 0.8, (y + foot) / 2 + 20 + side * 8, r * 1.1, side * 62)
    for n in range(12):
        thing(sheet, put([*bend((0, 0), (r * 0.3, -r * 0.7), (0, -r)), *bend((0, -r), (-r * 0.3, -r * 0.7), (0, 0))], x, y, 1, n * 30), GOLD, 1.2, INK)
    thing(sheet, oval(x, y, r * 0.44), INK, 1.4)
    sheet.draw([shape(oval(*out(x, y, r * 0.25, n * 60), 1.3)) for n in range(6)], GOLD)


def cloud(sheet, x, y, k, paint):
    parts = [oval(x + a * k, y + b * k, r * k) for a, b, r in ((-34, 4, 20), (-6, -8, 28), (26, 0, 23))]
    parts.append([(x - 52 * k, y + 6 * k), (x + 48 * k, y + 6 * k), (x + 54 * k, y + 23 * k), (x - 58 * k, y + 23 * k)])
    sheet.draw([line([*part, part[0]], 3.6) for part in parts], GOLD)
    sheet.draw([shape(part) for part in parts], paint)


def flame(sheet, x, y, tall, paint=GOLD):
    sheet.draw([shape([*bend((x, y), (x - tall * 0.42, y - tall * 0.3), (x, y - tall)), *bend((x, y - tall), (x + tall * 0.42, y - tall * 0.3), (x, y))])], paint)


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
LION = ([(2, 26), (14, 44), (8, 66), (30, 64), (78, 60), (150, 112), (154, 158), (136, 158), (126, 118), (84, 108), (70, 124), (78, 158), (60, 158),
         (46, 122), (26, 96), (126, 24), (150, 20), (176, 42), (164, 62), (134, 68), *(out(138, 46, 44 if n % 2 else 60, n * 22.5) for n in range(16))],
        [(0, 1, 2, 3), (3, 4, 30, 29, 28, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 3), (15, 16, 17, 18, 19, 15), (*range(20, 36), 20)])
WOLF = ([(88, 0), (66, 6), (54, 0), (54, 22), (38, 36), (22, 58), (10, 88), (-14, 70), (-6, 98), (32, 104), (44, 82), (60, 72), (62, 104), (74, 104), (74, 58), (78, 28)],
        [(0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 0), (6, 7, 8, 6)])
CRAYFISH = ([(50, 22), (61, 36), (59, 62), (55, 82), (68, 100), (50, 94), (32, 100), (45, 82), (41, 62), (39, 36),
             (78, 34), (74, 14), (80, 0), (86, 12), (98, 6), (92, 24), (22, 34), (26, 14), (20, 0), (14, 12), (2, 6), (8, 24)],
            [(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0), (10, 11, 12, 13, 14, 15, 10), (16, 17, 18, 19, 20, 21, 16), (1, 10), (9, 16)])


def figure(sheet, its, x, y, k, flip=1, paint=LILAC):
    stars, lines = its
    at = put(stars, x, y, k, 0, flip)
    sheet.draw([shape([at[n] for n in run], 0.24) for run in lines if run[0] == run[-1]], paint)
    sheet.draw([line([at[n] for n in run], 1.3, 0.85) for run in lines], paint)
    sheet.draw([star(*p, 8 if n % 4 == 0 else 5) for n, p in enumerate(at)], PAPER)


# --- The frame, the same on all ------------------------------------------------


def _window(bottom):
    """The scene's edge, its corners cut away in a quarter of a circle."""
    corners = ((LEFT, TOP, 90, 0), (RIGHT, TOP, 180, 90), (RIGHT, bottom, 270, 180), (LEFT, bottom, 360, 270))
    return [p for x, y, start, end in corners for p in ink.arc(x, y, NOOK, start, end)]


def _written(sheet, text, x, y, size, paint, weight=700, apart=0.0):
    """Words with their middle at (x, y), each letter `apart` from the next."""
    # Laid out by Pillow itself: Raqm, which only some computers have, would
    # put the letters elsewhere, and the pictures are compared.
    font = ImageFont.truetype(str(_FONT), size * FINE, layout_engine=ImageFont.Layout.BASIC)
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


def card(scene, number="", name=""):
    """That scene as a card, or their back where it has no name."""
    sheet = ink.Sheet(SIZE, FINE)
    scene(sheet)
    framed(sheet, number, name)
    return sheet.picture()
