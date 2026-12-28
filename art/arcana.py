"""The 22 old cards in his own hand (plan 28, F35), and their back.

Every picture is ours. The names are centuries old; nothing is traced from,
or laid out after, anybody's deck.
"""
import functools
import math

import him
import ink
import numpy as np
from deck import (BOTTOM, CRAYFISH, DEEP, DUSK, FINE, FINGERS, GOLD, HAZE, HOUND, INK, LEFT, LILAC, LION, NIGHT, PAPER, RIGHT,
                  SIZE, TOP, VIOLET, WOLF, X, bend, card, chain, circle, cloud, crescent, crown, drop, figure, flame, glow,
                  ground, hand, hat, key, leaf, lid, line, mark, moon, of_him, out, oval, person, pillar, put, rays, rose,
                  salver, shape, sprinkled, star, sunflower, teacup, thing, tower)
from marks import SIX
from PIL import Image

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
    lid(sheet, 108, 264, 1, 10)         # held by its knob
    person(sheet, "lifts the lid", 372, -0.065, 2.57, bones=of_him("right", *FINGERS))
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


def priestess(sheet):
    """A curtain between two pillars, and what is behind it."""
    y, floor = 330, 606
    ground(sheet, NIGHT)
    glow(sheet, X, y, (230, DUSK), (150, DEEP), (92, VIOLET))
    sheet.draw(sprinkled(2, 60, (150, 170, 330, floor), away=[(X, y, 60)]), LILAC)
    moon(sheet, X, y, 46, 4)
    sheet.draw([line(oval(X, y, 46), 2), line(oval(X, y, 58), 1)], GOLD)
    for n in range(7):
        w = 34 - n * 4
        sheet.draw([line([(X - w, floor - 14 - n * 15), (X + w, floor - 14 - n * 15)], 2.4, 0.9)], PAPER)
    for side in (-1, 1):
        fall = [(X + side * 2, 150), *bend((X + side * 2, 150), (X + side * 16, 330), (X + side * 98, 432)), *bend((X + side * 92, 446), (X + side * 72, 520), (X + side * 88, floor)),
                (X + side * 160, floor), (X + side * 160, 150)]
        thing(sheet, fall, VIOLET, 2)
        for n in range(1, 5):
            a = 2 + n * 32
            sheet.draw([line([*bend((X + side * a, 150), (X + side * (a + 14), 330), (X + side * (98 + n * 7), 434)),
                              *bend((X + side * (94 + n * 7), 446), (X + side * (80 + n * 10), 520), (X + side * (88 + n * 14), floor))], 1.2, 0.75)], GOLD)
        for a, b in ((60, 196), (96, 262), (128, 210), (124, 330), (112, 520), (132, 570)):
            sheet.draw([star(X + side * a, b, 6)], GOLD)
    thing(sheet, [(60, 138), (420, 138), (420, 152), (60, 152)], INK)
    for n in range(12):
        sheet.draw([line(oval(100 + n * 25.4, 150, 7), 2)], GOLD)
    thing(sheet, [(X - 104, 430), (X - 82, 436), (X - 84, 450), (X - 106, 446)], GOLD, 1.4, INK)
    thing(sheet, [(0, floor), (480, floor), (480, 760), (0, 760)], INK, 2.2)
    for n, w in enumerate((176, 206)):
        thing(sheet, [(X - w, floor + 30 + n * 32), (X + w, floor + 30 + n * 32), (X + w + 6, floor + 62 + n * 32), (X - w - 6, floor + 62 + n * 32)], DEEP, 1.8)
    pillar(sheet, 72, 110, floor, 28, INK)
    pillar(sheet, 408, 110, floor, 28, LILAC)
    sheet.draw(mark("moon", 72, 350, 40, 0, 2.6), LILAC)
    sheet.draw(mark("key", 408, 350, 40, 0, 2.6), VIOLET)
    hand(sheet, "right", (380, 416), 0.06, 0.2, (0.9, 1.2, 0.6), (0.9, 0.7, 0.6), 560)


def empress(sheet):
    """Everything she has grows, the teapot too."""
    x, y = X - 4, 420
    ground(sheet, DUSK)
    glow(sheet, X, 330, (310, DEEP), (222, VIOLET), (140, HAZE))
    sheet.draw(sprinkled(3, 50, (LEFT, TOP, RIGHT, 480), away=[(X, 330, 222)]), LILAC)
    for n in range(12):
        sheet.draw([star(*out(X, 330, 196, -88 + n * 16), 12 if n % 2 else 9)], PAPER)
    thing(sheet, [(0, 560), *bend((0, 560), (120, 510), (X, 530), (360, 510), (480, 560)), (480, 760), (0, 760)], INK, 2.2)
    for n in range(11):                 # the corn
        at, tall = 46 + n * 39, 118 + (n * 37 % 40)
        if 150 < at < 330:
            continue
        sheet.draw([line(bend((at, 690), (at + 4, 620), (at + (6 if at < X else -6), 690 - tall)), 1.6)], GOLD)
        for m in range(6):
            for side in (-1, 1):
                sheet.draw([shape(put([*bend((0, 0), (5, -6), (0, -14)), *bend((0, -14), (-5, -6), (0, 0))], at + (6 if at < X else -6) + side * 4, 690 - tall + 10 + m * 9, 1, side * 28))], GOLD)
    # The pot: its handle, its spout, itself, its lid.
    sheet.draw([line(bend((x - 84, y - 48), (x - 176, y - 84), (x - 168, y + 60), (x - 74, y + 44)), 19)], GOLD)
    sheet.draw([line(bend((x - 84, y - 48), (x - 176, y - 84), (x - 168, y + 60), (x - 74, y + 44)), 15)], LILAC)
    thing(sheet, [*bend((x + 82, y + 34), (x + 142, y + 30), (x + 118, y - 54), (x + 162, y - 76)), *bend((x + 146, y - 90), (x + 96, y - 62), (x + 112, y - 20), (x + 78, y - 28))], LILAC, 2)
    thing(sheet, [(x - 52, y + 78), (x + 52, y + 78), (x + 66, y + 100), (x - 66, y + 100)], LILAC, 2)
    thing(sheet, oval(x, y, 106, 86), LILAC, 2.2)
    sheet.draw([line(bend((x - 104, y - 18), (x - 40, y + 8), (x + 40, y + 8), (x + 104, y - 18)), 1.4), line(bend((x - 104, y + 18), (x - 40, y + 48), (x + 40, y + 48), (x + 104, y + 18)), 1.4)], GOLD)
    thing(sheet, [*oval(x, y - 74, 58, 34, 180, 360), (x - 58, y - 74)], PAPER, 2)
    crown(sheet, x, y - 104, 1)
    # What it pours has taken root.
    vine = bend((x + 156, y - 84), (x + 194, y - 130), (x + 176, y + 40), (x + 186, y + 112))
    sheet.draw([line(vine, 3)], GOLD)
    for n, (at, turn) in enumerate(((7, 70), (11, -60), (15, 80), (18, -70))):
        leaf(sheet, *vine[min(at, len(vine) - 1)], 24, turn)
    rose(sheet, x - 34, y + 4, 24)
    rose(sheet, x + 26, y + 12, 28)
    rose(sheet, x - 2, y - 24, 20)
    leaf(sheet, x - 58, y + 8, 26, -70)
    leaf(sheet, x + 56, y + 14, 26, 78)
    rose(sheet, x + 170, y - 104, 17)
    rose(sheet, 112, 640, 17)
    rose(sheet, 374, 648, 19)
    rose(sheet, X, 616, 22)
    leaf(sheet, X - 24, 620, 26, -72)
    leaf(sheet, X + 24, 620, 26, 72)


def hierophant(sheet):
    """Two fingers raised, and two keys: one opens, one shuts."""
    x, y = X, 292
    ground(sheet, DUSK)
    arch = [(LEFT + 34, 640), (LEFT + 34, 250), *oval(X, 250, X - LEFT - 34, 190, 180, 360), (RIGHT - 34, 640)]
    thing(sheet, arch, DEEP, 2.4)
    glow(sheet, x, y, (164, VIOLET), (110, HAZE))
    sheet.draw([shape([out(x, y, 118, a - 2.4), out(x, y, 158 if n % 2 else 178, a), out(x, y, 118, a + 2.4)]) for n, a in enumerate(range(-120, 121, 12))], GOLD)
    sheet.draw([line(oval(x, y, 110), 2), line(oval(x, y, 102), 1)], GOLD)
    inner = [(LEFT + 48, 640), (LEFT + 48, 250), *oval(X, 250, X - LEFT - 48, 176, 180, 360), (RIGHT - 48, 640)]
    sheet.draw([line(inner, 1.1)], GOLD)
    for side in (-1, 1):                # candles
        at = X + side * 134
        thing(sheet, [(at - 20, 606), (at - 5, 596), (at - 5, 440), (at + 5, 440), (at + 5, 596), (at + 20, 606)], PAPER)
        glow(sheet, at, 420, (20, HAZE))
        flame(sheet, at, 438, 32)
    thing(sheet, [(0, 606), (480, 606), (480, 760), (0, 760)], INK, 2.2)
    for n, w in enumerate((150, 184)):
        thing(sheet, [(X - w, 606 + n * 22), (X + w, 606 + n * 22), (X + w, 628 + n * 22), (X - w, 628 + n * 22)], DEEP, 1.8)
    hand(sheet, "right", (X, 432), -math.pi / 2, -math.pi / 2, ((0.0, 0.05, 0.03), (0.0, 0.05, 0.03), (1.35, 1.5, 0.8), (1.4, 1.5, 0.8)), (0.75, 0.6, 0.4), 940)
    key(sheet, X, 560, 176, 45, GOLD)
    key(sheet, X, 560, 176, -45, LILAC)
    sheet.draw(mark("bow", X, 566, 44, wide=2.2), PAPER)


def strength(sheet):
    """The lion is all stars, and lets itself be stroked."""
    ground(sheet, DUSK)
    glow(sheet, 250, 330, (310, DEEP), (230, VIOLET), (140, HAZE))
    sheet.draw(sprinkled(8, 90, (LEFT, TOP, RIGHT, 520), away=[(250, 330, 120)]), LILAC)
    circle(sheet, X, 150, 80, False)
    sheet.draw(mark("bow", X, 150, 84, wide=1.8), GOLD)
    thing(sheet, [(0, 560), *bend((0, 560), (120, 520), (X, 552), (360, 580), (480, 540)), (480, 760), (0, 760)], INK, 2.2)
    figure(sheet, LION, 44, 300, 1.75)
    for n in range(9):
        at = 48 + n * 48
        sheet.draw([line(bend((at, 712), (at + 4, 680), (at + (n % 3 - 1) * 9, 640 + n * 23 % 30)), 1.8)], GOLD)
        rose(sheet, at + (n % 3 - 1) * 9, 636 + n * 23 % 30, 13)
        leaf(sheet, at + 1, 690, 18, 55 if n % 2 else -55)
    hand(sheet, "right", (400, 262), 0.62, 0.55, ((0.2, 0.3, 0.2), (0.25, 0.35, 0.2), (0.3, 0.4, 0.2), (0.35, 0.45, 0.25)), (0.2, 0.1, 0.0), 620)


def justice(sheet):
    """A sword, and what hangs from its guard is even."""
    y = 236
    ground(sheet, DUSK)
    glow(sheet, X, 330, (320, DEEP), (232, VIOLET), (130, HAZE))
    sheet.draw(sprinkled(11, 60, (LEFT, TOP, RIGHT, 560), away=[(X, 330, 232)]), LILAC)
    sheet.draw([line(oval(X, 330, 232), 1.4), line(oval(X, 330, 222), 1)], GOLD)
    thing(sheet, [(0, 596), (480, 596), (480, 760), (0, 760)], INK, 2.2)
    for n, w in enumerate((112, 158, 204)):
        thing(sheet, [(X - w, 580 + n * 34), (X + w, 580 + n * 34), (X + w, 614 + n * 34), (X - w, 614 + n * 34)], DEEP if n % 2 else VIOLET, 1.8)
    # The sword, its point in the stone.
    thing(sheet, [(X - 15, y + 12), (X + 15, y + 12), (X + 12, 580), (X - 12, 580)], PAPER, 2)
    sheet.draw([line([(X, y + 16), (X, 572)], 1.6)], GOLD)
    thing(sheet, [(X - 9, y - 84), (X + 9, y - 84), (X + 9, y), (X - 9, y)], VIOLET, 1.8)
    for n in range(6):
        sheet.draw([line([(X - 9, y - 74 + n * 13), (X + 9, y - 80 + n * 13)], 1.6)], GOLD)
    thing(sheet, oval(X, y - 98, 17), GOLD, 1.8, INK)
    sheet.draw(mark("bow", X, y - 98, 24, wide=2.4), INK)
    # Its guard is the beam.
    thing(sheet, [(X - 152, y - 4), *bend((X - 152, y - 4), (X - 70, y - 12), (X, y - 12), (X + 70, y - 12), (X + 152, y - 4)), (X + 152, y + 7),
                  *bend((X + 152, y + 7), (X + 60, y + 6), (X, y + 18), (X - 60, y + 6), (X - 152, y + 7))], GOLD, 1.6, INK)
    for side in (-1, 1):
        at = X + side * 142
        thing(sheet, oval(X + side * 154, y + 1, 8), GOLD, 1.6, INK)
        for a in (-52, 0, 52):
            chain(sheet, [(at, y + 8), (at + a, y + 190)], 9)
        thing(sheet, [(at - 62, y + 190), *bend((at - 62, y + 190), (at - 44, y + 232), (at + 44, y + 232), (at + 62, y + 190))], LILAC, 2)
        sheet.draw([line([(at - 66, y + 190), (at + 66, y + 190)], 4)], GOLD)
    # In one a feather, in the other a cup; neither goes down.
    a, b = X - 142, y + 186
    thing(sheet, put([*bend((-44, 8), (-20, -26), (46, -30)), *bend((46, -30), (20, 6), (-44, 8))], a, b - 16), PAPER, 1.6)
    sheet.draw([line(put(bend((-52, 12), (-10, 0), (40, -26)), a, b - 16), 1.6)], GOLD)
    teacup(sheet, X + 142, b - 21, 1.0, 0, True)


def death(sheet):
    """The sand has run out, and where it was something flowers."""
    top, foot, neck = 156, 600, 372
    ground(sheet, DUSK)
    glow(sheet, X, 520, (330, DEEP), (240, VIOLET), (150, HAZE))
    sheet.draw(sprinkled(13, 80, (LEFT, TOP, RIGHT, 440), away=[(X, 300, 130)]), LILAC)
    sheet.draw([shape([out(X, 520, 158, a - 2.4), out(X, 520, 206 if n % 2 else 230, a), out(X, 520, 158, a + 2.4)]) for n, a in enumerate(range(-84, 85, 12))], GOLD)
    thing(sheet, [(0, 536), *bend((0, 536), (130, 500), (X, 540), (350, 500), (480, 540)), (480, 760), (0, 760)], INK, 2.2)
    sheet.draw([crescent(96, 128, 38, 24)], PAPER)
    glass = [(X - 92, top + 22), *bend((X - 92, top + 22), (X - 96, neck - 62), (X - 9, neck - 26), (X - 9, neck)),
             *bend((X - 9, neck), (X - 9, neck + 26), (X - 96, neck + 62), (X - 92, foot - 22)), (X + 92, foot - 22),
             *bend((X + 92, foot - 22), (X + 96, neck + 62), (X + 9, neck + 26), (X + 9, neck)), *bend((X + 9, neck), (X + 9, neck - 26), (X + 96, neck - 62), (X + 92, top + 22))]
    sheet.draw([shape(glass, 0.82)], NIGHT)
    thing(sheet, [(X - 91, foot - 22), (X - 90, foot - 62), *bend((X - 90, foot - 62), (X - 40, foot - 74), (X, foot - 122), (X + 40, foot - 74), (X + 90, foot - 62)), (X + 91, foot - 22)], GOLD, 1.6, INK)
    stem = bend((X, foot - 80), (X - 12, neck + 40), (X + 8, neck - 10), (X, 270))
    sheet.draw([line(stem, 4.4)], INK)
    sheet.draw([line(stem, 3)], LILAC)
    leaf(sheet, X - 2, 452, 34, -56, LILAC)
    leaf(sheet, X - 2, 474, 34, 58, LILAC)
    leaf(sheet, X + 3, 322, 30, 62, LILAC)
    rose(sheet, X, 246, 44)
    sheet.draw([line([*glass, glass[0]], 2.4), line(bend((X - 78, top + 40), (X - 80, neck - 92), (X - 50, neck - 70)), 3, 0.9)], PAPER)
    for y in (top, foot - 22):
        thing(sheet, [(X - 116, y), (X + 116, y), (X + 116, y + 22), (X - 116, y + 22)], VIOLET, 2)
        for n in range(5):
            sheet.draw([star(X - 80 + n * 40, y + 11, 7)], GOLD)
    for side in (-1, 1):
        at = X + side * 105
        thing(sheet, [(at - 5, top + 22), (at + 5, top + 22), (at + 5, foot - 22), (at - 5, foot - 22)], HAZE, 1.8)
        for y in (top + 70, neck, foot - 70):
            thing(sheet, oval(at, y, 9, 13), HAZE, 1.8)
    # A moth, for the light.
    for side in (-1, 1):
        thing(sheet, put([(0, 0), *bend((0, 0), (10, -34), (40, -30)), *bend((40, -30), (38, -4), (0, 0))], 408, 196, 1, 14, side), LILAC, 1.6)
        thing(sheet, put([(0, 2), *bend((0, 2), (30, 2), (26, 24)), *bend((26, 24), (8, 24), (0, 2))], 408, 196, 1, 14, side), LILAC, 1.6)
        sheet.draw([star(*put([(24, -18)], 408, 196, 1, 14, side)[0], 6)], VIOLET)
    thing(sheet, put(oval(0, 0, 4, 14), 408, 196, 1, 14), PAPER, 1.4)
    for a, b in ((60, 640), (120, 676), (372, 668), (424, 640)):
        rose(sheet, a, b, 12)
        leaf(sheet, a + 8, b + 8, 16, 100)
    glow(sheet, X, 676, (3, GOLD))
    sheet.draw([star(X, 660, 11), star(X - 40, 676, 6), star(X + 40, 676, 6)], GOLD)


def fool(sheet):
    """Out he goes with a full cup, and there is no more ground."""
    edge = 600
    ground(sheet, DUSK)
    glow(sheet, 262, 330, (300, DEEP), (214, VIOLET), (138, HAZE))
    rays(sheet, 262, 330, 150, 178, 200, 36)
    sheet.draw(sprinkled(20, 60, (LEFT, TOP, RIGHT, 520), away=[(262, 330, 214)]), LILAC)
    sheet.draw([crescent(94, 108, 30, 24)], PAPER)
    for far, paint, tops in ((0, DEEP, ((300, 640), (352, 580), (398, 626), (440, 566), (480, 620))), (1, DUSK, ((240, 700), (312, 652), (372, 690), (420, 640), (480, 690)))):
        thing(sheet, [(200, 760), *tops, (480, 760)], paint, 1.8)
    thing(sheet, [(0, edge + 4), *bend((0, edge + 4), (80, edge - 6), (150, edge)), (226, edge), (248, edge + 12), (232, edge + 34), (252, edge + 58), (222, edge + 84), (234, 760), (0, 760)], INK, 2.2)
    for a, b, long in ((60, 640, 40), (150, 632, 52), (112, 672, 60), (190, 690, 30), (58, 700, 34)):
        sheet.draw([line([(a, b), (a + long, b - 5)], 1.4, 0.7)], GOLD)
    figure(sheet, HOUND, 40, edge - 112, 1.02)
    person(sheet, "steps off the edge", 250, 0.02, 2.42)
    # All he has, on a stick; and what he won't put down.
    sheet.draw([line([(304, 268), (86, 190)], 7.4)], GOLD)
    sheet.draw([line([(303, 268), (87, 190)], 4)], PAPER)
    for side in (-1, 1):
        thing(sheet, put([(0, 0), *bend((0, 0), (side * 12, -20), (side * 24, -12)), (side * 10, 2)], 88, 196), LILAC, 1.6)
    thing(sheet, [*bend((82, 198), (44, 214), (50, 262)), *bend((50, 262), (66, 288), (88, 286)), *bend((88, 286), (124, 286), (126, 250)), *bend((126, 250), (124, 214), (94, 198))], LILAC, 1.8)
    sheet.draw(mark("bow", 88, 246, 40, wide=2.2), VIOLET)
    person(sheet, "steps off the edge", 250, 0.02, 2.42, bones=of_him("right", *FINGERS))
    salver(sheet, 392, 218, 42)
    teacup(sheet, 390, 195, 0.95, 0, True)


def emperor(sheet):
    """He sits, for once."""
    ground(sheet, DUSK)
    glow(sheet, X, 250, (330, DEEP), (236, VIOLET), (160, HAZE))
    sheet.draw(sprinkled(4, 50, (LEFT, TOP, RIGHT, 400), away=[(X, 250, 200)]), LILAC)
    for tops in (((0, 520), (62, 420), (112, 500), (150, 460), (190, 560)), ((290, 560), (338, 452), (380, 506), (428, 408), (480, 520))):
        thing(sheet, [(tops[0][0], 760), *tops, (tops[-1][0], 760)], DEEP, 1.8)
    thing(sheet, [(0, 600), (480, 600), (480, 760), (0, 760)], INK, 2.2)
    for n, w in enumerate((156, 194)):
        thing(sheet, [(X - w, 590 + n * 40), (X + w, 590 + n * 40), (X + w, 630 + n * 40), (X - w, 630 + n * 40)], VIOLET if n else DEEP, 1.8)
    # His chair, a ram's horns on it.
    thing(sheet, [(X - 92, 590), (X - 92, 180), *bend((X - 92, 180), (X - 88, 104), (X, 100), (X + 88, 104), (X + 92, 180)), (X + 92, 590)], VIOLET, 2.4)
    sheet.draw([line([(X - 78, 590), (X - 78, 184), *bend((X - 78, 184), (X - 74, 118), (X, 114), (X + 74, 118), (X + 78, 184)), (X + 78, 590)], 1.2)], GOLD)
    for row in range(5):
        for n in range(4 - row % 2):
            sheet.draw([star(X - 48 + n * 32 + row % 2 * 16, 160 + row * 48, 6)], GOLD)
    for side in (-1, 1):
        curl = [out(X + side * 112, 170, 34 * (1 - n / 46), side * (-60 + n * 13)) for n in range(38)]
        horn = [(X + side * 74, 132), *bend((X + side * 74, 132), (X + side * 86, 124), curl[0]), *curl]
        sheet.draw([line(horn, 15)], GOLD)
        sheet.draw([line(horn, 11)], PAPER)
        sheet.draw([line([out(*horn[n], 5, 0), out(*horn[n], 5, 180)], 1.1, 0.8) for n in range(6, 44, 5)], GOLD)
        at = X + side * 116
        thing(sheet, [(at - 15, 590), (at - 13, 392), (at + 13, 392), (at + 15, 590)], INK, 2)
        thing(sheet, [(at - 22, 378), (at + 22, 378), (at + 19, 396), (at - 19, 396)], VIOLET, 2)
    crown(sheet, X, 104, 0.9)
    thing(sheet, [(X - 92, 440), (X + 92, 440), (X + 92, 474), (X - 92, 474)], INK, 2)
    person(sheet, "sits on his throne", 285, 0, 2.40)
    key(sheet, 347, 326, 236, 5)
    person(sheet, "sits on his throne", 285, 0, 2.40, bones=of_him("left", *FINGERS))


def chariot(sheet):
    """Two that would go two ways, and one who holds them."""
    floor, rim = 566, 404
    ground(sheet, DUSK)
    glow(sheet, X, 300, (330, DEEP), (238, VIOLET), (150, HAZE))
    sheet.draw(sprinkled(7, 60, (LEFT, TOP, RIGHT, floor), away=[(X, 300, 160)]), LILAC)
    for x, w in ((60, 44), (118, 30), (372, 36), (428, 50)):
        thing(sheet, [(x - w, floor), (x - w, 460), (x, 460 - w), (x + w, 460), (x + w, floor)], DEEP, 1.6)
    for side in (-1, 1):                # what holds the roof up
        at = X + side * 116
        thing(sheet, [(at - 5, rim), (at - 5, 130), (at + 5, 130), (at + 5, rim)], PAPER, 1.6)
    person(sheet, "holds the reins", 300, 0, 2.52)
    thing(sheet, [(0, floor), (480, floor), (480, 760), (0, 760)], INK, 2.2)
    thing(sheet, [(X - 136, 140), (X - 136, 92), *bend((X - 136, 92), (X - 60, 60), (X, 60), (X + 60, 60), (X + 136, 92)), (X + 136, 140)], VIOLET, 2.2)
    for n in range(8):
        a = X - 136 + n * 34
        thing(sheet, [(a, 140), *oval(a + 17, 140, 17, 20, 180, 0)], LILAC if n % 2 else VIOLET, 1.8)
    for n in range(7):
        sheet.draw([star(X - 114 + n * 38, 112 - 14 * math.cos((n - 3) / 2), 9 if n % 2 else 6)], GOLD)
    for side in (-1, 1):                # its wheels
        x, y = X + side * 146, floor - 62
        sheet.draw([line(oval(x, y, 52), 15)], GOLD)
        sheet.draw([line(oval(x, y, 52), 11)], INK)
        for n in range(8):
            sheet.draw([line([(x, y), out(x, y, 46, n * 45)], 5)], GOLD)
        thing(sheet, oval(x, y, 13), VIOLET, 2)
        sheet.draw([star(x, y, 9)], GOLD)
    thing(sheet, [(X - 112, rim), (X + 112, rim), *bend((X + 112, rim), (X + 108, 500), (X + 72, floor)), (X - 72, floor), *bend((X - 72, floor), (X - 108, 500), (X - 112, rim))], VIOLET, 2.2)
    thing(sheet, [(X - 124, rim - 8), (X + 124, rim - 8), (X + 120, rim + 8), (X - 120, rim + 8)], GOLD, 1.6, INK)
    for side in (-1, 1):                # wings
        for n, long in enumerate((62, 50, 36)):
            thing(sheet, put([*bend((26, -6 + n * 11), (long * 0.8, -22 + n * 12), (26 + long, -20 + n * 14)), *bend((26 + long, -20 + n * 14), (long * 0.9, 4 + n * 10), (24, 5 + n * 10))], X, 480, 1, 0, side), PAPER, 1.4)
    thing(sheet, oval(X, 482, 33), INK, 2)
    sheet.draw(mark("bow", X, 482, 50, wide=2.0), PAPER)
    person(sheet, "holds the reins", 300, 0, 2.52, bones=of_him("right", "Hand", *FINGERS) + of_him("left", "Hand", *FINGERS))
    figure(sheet, HOUND, 176, 588, 1.12, -1)
    figure(sheet, HOUND, 304, 588, 1.12, 1, GOLD)
    for side in (-1, 1):
        for a in (0, 5):
            sheet.draw([line(bend((X + side * 66, 390 + a), (X + side * 44, 520), (X + side * (132 + a), 632)), 1.8)], GOLD)


def hermit(sheet):
    """High up and by himself, with a light for whoever comes."""
    lamp, at = 117, 262
    ground(sheet, NIGHT)
    glow(sheet, lamp, at, (300, DUSK), (190, DEEP), (112, VIOLET), (62, HAZE))
    sheet.draw(sprinkled(9, 110, (LEFT, TOP, RIGHT, 600), away=[(lamp, at, 112), (230, 400, 90)]), LILAC)
    for tops in (((0, 600), (54, 520), (96, 566), (140, 500), (200, 600)), ((300, 600), (366, 486), (404, 540), (446, 470), (480, 530))):
        thing(sheet, [(tops[0][0], 760), *tops, (tops[-1][0], 760)], DUSK, 1.6)
    thing(sheet, [(0, 740), *bend((0, 740), (90, 690), (150, 626)), *bend((150, 626), (230, 598), (350, 612)), *bend((350, 612), (410, 660), (480, 700)), (480, 760), (0, 760)], INK, 2.2)
    snow = [*bend((128, 646), (180, 600), (240, 604), (330, 602), (372, 632)), (344, 626), (330, 648), (300, 630), (276, 660), (240, 634), (214, 656), (190, 634), (160, 652), (152, 638)]
    thing(sheet, snow, PAPER, 1.8)
    person(sheet, "holds the lamp up", 255, -0.10, 2.45)
    # The lamp: its ring, its roof, a star in its glass.
    sheet.draw([line([(lamp, 164), (lamp, 206)], 2)], GOLD)
    sheet.draw([line(oval(lamp, 214, 9), 2.4)], GOLD)
    thing(sheet, [(lamp - 24, 290), (lamp - 19, 242), (lamp + 19, 242), (lamp + 24, 290)], PAPER, 2)
    sheet.draw([star(lamp, 266, 21, 0, 8, 0.5)], GOLD)
    thing(sheet, [(lamp - 28, 243), *bend((lamp - 28, 243), (lamp - 14, 236), (lamp - 7, 222)), *bend((lamp + 7, 222), (lamp + 14, 236), (lamp + 28, 243))], INK, 2)
    thing(sheet, [(lamp - 30, 290), (lamp + 30, 290), (lamp + 26, 300), (lamp - 26, 300)], INK, 2)
    # His umbrella does for a staff.
    def rolled(points):
        return put(points, 236, 294, 1, 5)
    sheet.draw([line(rolled([(0, 306), (0, -30), *oval(-14, -30, 14, 16, 90, -90)]), 9)], GOLD)
    sheet.draw([line(rolled([(0, 304), (0, -30), *oval(-14, -30, 14, 16, 90, -90)]), 5)], PAPER)
    thing(sheet, rolled([(-5, 40), (5, 40), *bend((5, 40), (17, 110), (4, 268)), *bend((-4, 268), (-17, 110), (-5, 40))]), VIOLET, 1.8)
    sheet.draw([line(rolled(bend((-9, 82), (0, 92), (11, 80))), 1.4), line(rolled(bend((-3, 44), (3, 140), (0, 262))), 1.2)], GOLD)
    person(sheet, "holds the lamp up", 255, -0.10, 2.45, bones=of_him("left", *FINGERS))
    person(sheet, "holds the lamp up", 255, -0.10, 2.45, bones=of_him("right", *FINGERS))


def hanged(sheet):
    """It all looks different from there, and nothing is spilled."""
    ground(sheet, DUSK)
    glow(sheet, X, 604, (330, DEEP), (220, VIOLET), (118, HAZE))
    sheet.draw(sprinkled(12, 80, (LEFT, 120, RIGHT, BOTTOM), away=[(X, 604, 118)]), LILAC)
    rays(sheet, X, 604, 72, 92, 104, 32)
    sheet.draw([line(oval(X, 604, 66), 2)], GOLD)
    for at in (74, 406):
        thing(sheet, [(at - 13, 760), (at - 11, 96), (at + 11, 96), (at + 13, 760)], INK, 2.2)
    thing(sheet, [(52, 78), (428, 78), (428, 102), (52, 102)], INK, 2.2)
    for a, b, turn in ((62, 78, -30), (92, 78, 20), (140, 78, -14), (180, 78, 26), (296, 78, -22), (336, 78, 16), (390, 78, -18), (418, 78, 34), (85, 190, 60), (63, 300, -62),
                       (395, 236, -60), (417, 330, 62), (395, 440, -62), (85, 400, 60), (417, 560, 60), (63, 640, -62)):
        leaf(sheet, a, b, 28, turn)
    sheet.draw([line([(230, 102), (230, 160)], 4.4)], GOLD)
    for side, low in ((-1, 560), (1, 548)):         # his coat-tails, which fall as anybody's
        thing(sheet, [(X + side * 14, 390), (X + side * 42, 400), *bend((X + side * 42, 400), (X + side * 66, 470), (X + side * 52, low)), (X + side * 24, low + 8)], INK, 2)
    person(sheet, "hangs by a foot", 258, -0.02, 0.52, bones=[bone for bone in him.bones() if "Tail" not in bone])
    for n in range(3):          # what he hangs by
        sheet.draw([line(bend((216, 160 + n * 5), (230, 168 + n * 5), (246, 160 + n * 5)), 3.2)], GOLD)
    salver(sheet, 112, 548, 46)
    teacup(sheet, 112, 525, 0.95, 0, True)


def temperance(sheet):
    """From one into the other, and not a drop beside it."""
    shore = 596
    ground(sheet, DUSK)
    glow(sheet, X, 160, (330, DEEP), (220, VIOLET), (116, HAZE))
    rays(sheet, X, 160, 126, 150, 170, 40)
    sheet.draw(sprinkled(14, 60, (LEFT, TOP, RIGHT, shore), away=[(X, 160, 180)]), LILAC)
    thing(sheet, [(0, 560), *bend((0, 560), (70, 500), (130, 540)), *bend((130, 540), (300, 560), (400, 490)), (480, 540), (480, 760), (0, 760)], DUSK, 1.6)
    thing(sheet, [(0, 580), (480, 580), (480, 760), (0, 760)], VIOLET, 2)
    for a, b in ((356, 598), (420, 612), (330, 640), (398, 652), (300, 676), (366, 692), (430, 676)):
        sheet.draw([line(bend((a - 24, b), (a - 12, b - 6), (a, b), (a + 12, b + 6), (a + 24, b)), 1.4, 0.8)], LILAC)
    thing(sheet, [(0, shore), *bend((0, shore), (120, shore - 8), (236, shore + 12)), *bend((236, shore + 12), (262, 640), (216, 676), (232, 760)), (0, 760)], INK, 2.2)
    person(sheet, "pours from high up", 262, 0.0, 2.42)
    sheet.draw([line(oval(286, 628, 34, 8), 1.6), line(oval(286, 628, 52, 13), 1.2, 0.7)], PAPER)
    # The pot, held by its handle, and what comes out of it.
    def pot(points):
        return put(points, 176, 246, 0.42, 30)
    sheet.draw([line(pot(bend((-84, -40), (-150, -70), (-146, 50), (-74, 40))), 9)], GOLD)
    sheet.draw([line(pot(bend((-84, -40), (-150, -70), (-146, 50), (-74, 40))), 5.6)], LILAC)
    thing(sheet, pot([*bend((82, 34), (142, 30), (118, -54), (162, -76)), *bend((146, -90), (96, -62), (112, -20), (78, -28))]), LILAC)
    thing(sheet, pot([(-52, 78), (52, 78), (66, 100), (-66, 100)]), LILAC)
    thing(sheet, pot(oval(0, 0, 106, 86)), LILAC)
    thing(sheet, pot([*oval(0, -74, 58, 34, 180, 360), (-58, -74)]), PAPER)
    thing(sheet, pot(oval(0, -116, 13)), GOLD, 1.2, INK)
    pours = bend((251, 252), (300, 246), (328, 280), (330, 342))
    sheet.draw([line(pours, 7)], GOLD)
    sheet.draw([line(pours, 3.6)], PAPER)
    person(sheet, "pours from high up", 262, 0.0, 2.42, bones=of_him("right", *FINGERS))
    teacup(sheet, 330, 344, 0.9, 0, False)
    for a, b, tall in ((52, 584, 52), (78, 590, 70), (108, 588, 46)):
        sheet.draw([line([(a, b + 14), (a, b - tall)], 1.8)], GOLD)
        leaf(sheet, a, b + 8, 40, 24)
        leaf(sheet, a, b + 8, 40, -24)
        rose(sheet, a, b - tall, 14)


def struck(sheet):
    """The lid blows off, and everything comes down."""
    x, top, foot = 226, 262, 660
    ground(sheet, NIGHT)
    glow(sheet, x, top - 20, (300, DUSK), (206, DEEP), (128, VIOLET))
    sheet.draw(sprinkled(16, 40, (LEFT, TOP, RIGHT, 600), away=[(x, top, 206)]), LILAC)
    for a, b, k in ((66, 86, 1.0), (404, 70, 1.15), (424, 300, 0.8), (44, 330, 0.8)):
        cloud(sheet, a, b, k, DUSK)
    for side, tall, turn in ((0, 78, -18), (1, 96, 2), (2, 72, 20), (3, 54, 34)):
        thing(sheet, put([*bend((0, 10), (-tall * 0.44, -tall * 0.3), (0, -tall)), *bend((0, -tall), (tall * 0.44, -tall * 0.3), (0, 10))], x - 36 + side * 24, top + 4, 1, turn), GOLD, 1.6, INK)
        thing(sheet, put([*bend((0, 8), (-tall * 0.22, -tall * 0.16), (0, -tall * 0.55)), *bend((0, -tall * 0.55), (tall * 0.22, -tall * 0.16), (0, 8))], x - 36 + side * 24, top + 4, 1, turn), PAPER, 1.2, INK)
    thing(sheet, [(0, 690), (70, 640), (118, 664), (160, 622), (300, 618), (338, 660), (400, 632), (480, 684), (480, 760), (0, 760)], INK, 2.2)
    thing(sheet, [(x - 78, foot), (x - 62, top + 20), (x + 62, top + 20), (x + 78, foot)], INK, 2.2)
    thing(sheet, [(x - 72, top + 22), (x - 72, top - 4), (x - 50, top + 6), (x - 30, top - 8), (x - 8, top + 8), (x + 16, top - 6), (x + 36, top + 6), (x + 56, top - 8), (x + 72, top + 4), (x + 72, top + 22)], INK, 2.2)
    for row in range(8):                # its stones
        y = top + 58 + row * 42
        for n in range(3):
            a, wall = x - 44 + n * 40 + row % 2 * 18, x + 62 + 16 * (y - top - 20) / (foot - top - 20)
            if a + 12 < wall:
                sheet.draw([line([(a, y), (min(a + 20, wall - 6), y)], 1.3, 0.6)], GOLD)
    for a, b in ((x, top + 74), (x - 28, top + 176), (x + 26, top + 244)):
        thing(sheet, [(a - 12, b + 34), (a - 12, b + 8), *oval(a, b + 8, 12, 15, 180, 360), (a + 12, b + 34)], GOLD, 1.6, INK)
        flame(sheet, a, b + 34, 30, PAPER)
    bolt = [(30, 60), (112, 132), (90, 142), (168, 196), (150, 208), (x - 12, top + 2), (132, 214), (152, 204), (64, 150), (88, 138), (30, 84)]
    thing(sheet, bolt, PAPER, 2)
    lid(sheet, 318, 158, 1.12, 34)
    teacup(sheet, 392, 420, 0.95, 128, False)
    hat(sheet, 84, 442, 0.95, -146)
    def spoon(points):
        return put(points, 366, 536, 1, 28)
    sheet.draw([line(spoon([(0, -12), (0, 50)]), 6)], GOLD)
    sheet.draw([line(spoon([(0, -12), (0, 49)]), 2.8)], LILAC)
    thing(sheet, spoon(oval(0, -26, 11, 16)), LILAC, 1.6)
    thing(sheet, put(oval(0, 0, 27, 8), 108, 556, 1, -32), PAPER, 1.6)
    for a, b in ((420, 480), (376, 356), (118, 372), (60, 510), (330, 470), (144, 498), (404, 584), (88, 610)):
        sheet.draw([drop(a, b, 5)], GOLD)


def starlit(sheet):
    """Seven stars make a ladle, and it isn't empty."""
    shore = 560
    ground(sheet, DUSK)
    glow(sheet, X, 178, (330, DEEP), (222, VIOLET), (122, HAZE))
    sheet.draw(sprinkled(17, 110, (LEFT, TOP, RIGHT, shore - 60), away=[(X, 178, 122)]), LILAC)
    sheet.draw([star(X, 178, 82, 22.5, 8, 0.5)], GOLD)
    sheet.draw([star(X, 178, 112, 0, 4, 0.2), star(X, 178, 60, 45, 4, 0.3)], PAPER)
    thing(sheet, oval(X, 178, 19), INK, 1.8)
    sheet.draw(mark("bow", X, 178, 27, wide=2.4), PAPER)
    thing(sheet, [(0, 520), *bend((0, 520), (90, 470), (190, 530)), *bend((190, 530), (330, 560), (400, 486), (480, 500)), (480, 760), (0, 760)], DUSK, 1.8)
    # The seven, and what is between them.
    seven = [(152, 398), (170, 470), (258, 456), (262, 376), (318, 340), (364, 318), (420, 322)]
    sheet.draw([shape([*seven[:4], seven[0]], 0.28)], LILAC)
    sheet.draw([line([*seven[:4], seven[0]], 1.8), line(seven[3:], 1.8)], LILAC)
    sheet.draw([star(a, b, 17) for a, b in seven], PAPER)
    thing(sheet, [(0, shore), (480, shore), (480, 760), (0, 760)], VIOLET, 2.2)
    for n, (a, b) in enumerate(((140, 424), (131, 456), (136, 492), (127, 526))):
        sheet.draw([star(a, b, 10 - n % 2 * 3)], GOLD)
    for r in (16, 34, 54):
        sheet.draw([line(oval(130, 586, r, r * 0.26), 1.8, 1 - r / 90)], PAPER)
    sheet.draw([star(X, 628, 52, 0, 4, 0.16)], LILAC)          # the great one again, in the water
    for a, b in ((196, 604), (290, 598), (300, 640), (188, 652), (236, 690), (352, 616), (96, 640), (150, 690)):
        sheet.draw([line(bend((a - 22, b), (a - 11, b - 5), (a, b), (a + 11, b + 5), (a + 22, b)), 1.4, 0.8)], LILAC)
    thing(sheet, [(480, 610), *bend((480, 610), (400, 606), (356, 650)), *bend((356, 650), (320, 680), (330, 760)), (480, 760)], INK, 2.2)
    teacup(sheet, 404, 640, 1.1, 0, True)
    thing(sheet, [(0, 640), *bend((0, 640), (60, 640), (84, 690)), (92, 760), (0, 760)], INK, 2.2)
    for a, tall in ((40, 74), (58, 52)):
        sheet.draw([line(bend((a, 690), (a + 4, 660), (a - 4, 690 - tall)), 1.8)], GOLD)
        rose(sheet, a - 4, 690 - tall, 12)


def sunlit(sheet):
    """Sunrise, as it is served."""
    y = 224
    ground(sheet, DEEP)
    glow(sheet, X, y, (330, VIOLET), (236, HAZE), (176, LILAC))
    for n in range(24):                 # one straight, one that wavers
        if n % 2:
            sway = [out(X, y, 112 + m * 1.7, n * 15 + 2.4 * math.sin(m / 5.6)) for m in range(43)]
            sheet.draw([line(sway, 5)], GOLD)
        else:
            thing(sheet, [out(X, y, 104, n * 15 - 5), out(X, y, 188, n * 15), out(X, y, 104, n * 15 + 5)], GOLD, 1.2, INK)
    thing(sheet, oval(X, y, 100), GOLD, 2.4, INK)
    sheet.draw([line(oval(X, y, 88), 1.6)], INK)
    sheet.draw(mark("bow", X, y - 14, 104, wide=1.8), INK)
    # An egg cup, and the tray it came on.
    cup = [(X - 84, 268), *bend((X - 84, 268), (X - 82, 338), (X - 18, 352)), *bend((X - 18, 352), (X - 10, 366), (X - 40, 384)), (X + 40, 384), *bend((X + 40, 384), (X + 10, 366), (X + 18, 352)), *bend((X + 18, 352), (X + 82, 338), (X + 84, 268))]
    thing(sheet, cup, PAPER, 2.2)
    sheet.draw([line([(X - 87, 270), (X + 87, 270)], 6)], GOLD)
    sheet.draw([line(bend((X - 76, 304), (X - 30, 322), (X + 30, 322), (X + 76, 304)), 1.6)], GOLD)
    hand(sheet, "right", (X + 4, 580), -math.pi / 2, math.pi / 2, ((-0.1, 0.1, 0.1), (-0.05, 0.05, 0.05), (-0.05, 0.1, 0.1), (-0.1, 0.15, 0.1)), (0.5, 0.2, 0.1), 860)
    salver(sheet, X, 389, 122)
    for a, b, r, sway in ((64, 520, 36, 6), (132, 566, 28, -4), (350, 560, 29, 6), (416, 512, 37, -8)):
        sunflower(sheet, a, b, r, 720, sway)
    for a, b in ((0, 188), (292, 480)):             # a wall with a gap for his arm
        thing(sheet, [(a, 654), (b, 654), (b, 760), (a, 760)], INK, 2.2)
        for row in range(3):
            for n in range(5):
                at = a + 14 + n * 44 + row % 2 * 20
                if at + 26 < b - 6:
                    sheet.draw([line([(at, 670 + row * 16), (at + 26, 670 + row * 16)], 1.3, 0.7)], GOLD)


def judgement(sheet):
    """The bell goes, and up they get."""
    x, y = 214, 196
    ground(sheet, DUSK)
    glow(sheet, x, y, (360, DEEP), (250, VIOLET), (150, HAZE))
    rays(sheet, x, y + 20, 128, 158, 186, 26, 98, 262)
    sheet.draw(sprinkled(21, 60, (LEFT, TOP, RIGHT, 520), away=[(x, y, 190)]), LILAC)
    # The bell on its arm, and the cord that swings it.
    thing(sheet, [(LEFT - 4, 72), (424, 72), (424, 86), (LEFT - 4, 86)], INK, 2)
    sheet.draw([line([(412, 86), (412, 520)], 4.6)], GOLD)
    def bell(points):
        return put(points, x, 96, 1, 11)
    sheet.draw([line(bell(oval(0, 6, 13)), 6)], GOLD)
    thing(sheet, bell(oval(-18, 168, 15)), PAPER, 1.8, INK)
    thing(sheet, bell([(-22, 22), *bend((-22, 22), (-58, 30), (-54, 104), (-92, 144)), (-92, 156), (92, 156), (92, 144), *bend((92, 144), (54, 104), (58, 30), (22, 22))]), GOLD, 2, INK)
    sheet.draw([line(bell([(-88, 142), (88, 142)]), 2), line(bell(bend((-60, 116), (-20, 122), (20, 122), (60, 116))), 1.6)], INK)
    sheet.draw(mark("bow", *bell([(0, 78)])[0], 58, 11, 2.0), INK)
    thing(sheet, [(0, 590), *bend((0, 590), (120, 566), (X, 584), (360, 600), (480, 570)), (480, 760), (0, 760)], INK, 2.2)
    # Three hatboxes, and those who were in them.
    for a, b, k, up in ((88, 618, 0.84, 70), (202, 650, 1.0, 108), (316, 622, 0.84, 62)):
        thing(sheet, [(a - 50 * k, b - 34 * k), (a - 50 * k, b + 30 * k), *oval(a, b + 30 * k, 50 * k, 13 * k, 180, 0), (a + 50 * k, b - 34 * k)], VIOLET, 2)
        for n in (-30, -10, 10, 30):
            sheet.draw([line([(a + n * k, b - 24 * k), (a + n * k, b + (41 - abs(n) * 0.1) * k)], 1.2, 0.7)], GOLD)
        thing(sheet, oval(a, b - 34 * k, 50 * k, 13 * k), NIGHT, 2)
        sheet.draw([shape([(a - 34 * k, b - 34 * k), (a + 34 * k, b - 34 * k), (a + 44 * k, b - (40 + up) * k), (a - 44 * k, b - (40 + up) * k)], 0.26)], PAPER)
        thing(sheet, put([*oval(0, 0, 54, 14, 180, 360), *oval(0, 14, 54, 14, 0, 180)], a + 70 * k, b + 6 * k, k, 74), LILAC, 1.8)
        hat(sheet, a, b - up * k, 1.12 * k, -8 if a < X else 7)
    hand(sheet, "right", (414, 562), -math.pi / 2, -math.pi / 2, (1.2, 1.5, 0.8), (-0.7, -0.6, -0.7), 560)


def world(sheet):
    """A year goes round, and he is in step."""
    y = 368
    ground(sheet, DUSK)
    glow(sheet, X, y, (340, DEEP), (252, VIOLET))
    sheet.draw([shape(oval(X, y, 152, 246))], HAZE)
    sheet.draw(sprinkled(22, 60, (LEFT, TOP, RIGHT, BOTTOM), away=[(X, y - 90, 170), (X, y + 90, 170)]), LILAC)
    sheet.draw([line(oval(X, y, 160, 254), 2.4)], GOLD)
    for n in range(1, 22):              # it grows from the foot up, on either side
        r = math.radians(n * 180 / 22)
        way = math.degrees(math.atan2(-160 * math.cos(r), 254 * math.sin(r)))
        for side in (-1, 1):
            for off in (-38, 38):
                leaf(sheet, X + side * 160 * math.sin(r), y - 254 * math.cos(r), 27, side * (way + off), DEEP if off < 0 else HAZE)
    for at in (y - 254, y + 254):       # a ribbon where it is tied
        for side in (-1, 1):
            thing(sheet, put([(0, 0), *bend((0, 0), (16, -20), (34, -13)), *bend((34, 13), (16, 20), (0, 0))], X, at, 1, 0, side), LILAC, 1.6)
        thing(sheet, oval(X, at, 7), LILAC, 1.6)
    person(sheet, "dances in the ring", 204, -0.01, 2.80)
    for a, b, turn in ((116, 220, 12), (364, 288, -10)):
        def wand(points):
            return put(points, a, b, 1, turn)
        sheet.draw([line(wand([(0, -46), (0, 46)]), 6)], GOLD)
        sheet.draw([line(wand([(0, -45), (0, 45)]), 2.8)], PAPER)
        sheet.draw([star(*wand([(0, end)])[0], 13, turn) for end in (-52, 52)], PAPER)
    person(sheet, "dances in the ring", 204, -0.01, 2.80, bones=of_him("right", *FINGERS) + of_him("left", *FINGERS))
    for n, (a, b) in enumerate(((74, 88), (406, 88), (406, 648), (74, 648))):
        thing(sheet, oval(a, b, 29), INK, 2)
        sheet.draw([line(oval(a, b, 23), 1)], GOLD)
        sheet.draw(mark(("moon", "key", "wave", "gate")[n], a, b, 34, 0, 2.6), PAPER)


def covered(sheet):
    """What stands for a card until its lid is lifted."""
    table = 640
    ground(sheet, DUSK)
    glow(sheet, X, 474, (380, DEEP), (270, VIOLET), (196, HAZE))
    sheet.draw(sprinkled(23, 80, (LEFT, TOP, RIGHT, table), away=[(X, 474, 200)]), LILAC)
    rays(sheet, X, table, 226, 262, 290, 26, -84, 90)
    for n in range(7):
        x, y = out(X, table, 390, -27 + n * 9)
        moon(sheet, x, y, 17, n + 1)
        sheet.draw([line(oval(x, y, 17), 1.2)], GOLD)
    thing(sheet, [(0, table), (480, table), (480, 900), (0, 900)], INK, 2.2)
    for n in range(4):
        x = LEFT + n * 108
        thing(sheet, bend((x, table), (x + 12, table + 86), (x + 96, table + 86), (x + 108, table)), DEEP, 1.8)
        sheet.draw([line(bend((x - 4, table + 4), (x + 8, table + 102), (x + 100, table + 102), (x + 112, table + 4)), 1.1)], GOLD)
        sheet.draw([star(x + 54, table + 34, 9)], GOLD)
    lid(sheet, X, table - 16, 2.7)
    sheet.draw(mark("bow", X, table - 78, 84, wide=1.8), VIOLET)
    salver(sheet, X, table - 6, 198)


FACES = [
    ("0", "The Fool", fool),
    ("I", "The Magician", magician),
    ("II", "The High Priestess", priestess),
    ("III", "The Empress", empress),
    ("IV", "The Emperor", emperor),
    ("V", "The Hierophant", hierophant),
    ("VI", "The Lovers", lovers),
    ("VII", "The Chariot", chariot),
    ("VIII", "Strength", strength),
    ("IX", "The Hermit", hermit),
    ("X", "Wheel of Fortune", wheel),
    ("XI", "Justice", justice),
    ("XII", "The Hanged Man", hanged),
    ("XIII", "Death", death),
    ("XIV", "Temperance", temperance),
    ("XV", "The Devil", devil),
    ("XVI", "The Tower", struck),
    ("XVII", "The Star", starlit),
    ("XVIII", "The Moon", moonlit),
    ("XIX", "The Sun", sunlit),
    ("XX", "Judgement", judgement),
    ("XXI", "The World", world),
]


# What has no name on it: the back they share, and one under its lid.
BLANK = {"back": back, "cover": covered}


def called(name):
    """A card's file, by its name: "wheel-of-fortune"."""
    return name.lower().removeprefix("the ").replace(" ", "-")


def drawn():
    """Every picture of the deck by its file's name, and what draws it."""
    return {**{called(name): functools.partial(card, scene, number, name) for number, name, scene in FACES},
            **{name: functools.partial(card, scene) for name, scene in BLANK.items()}}
