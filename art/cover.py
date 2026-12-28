"""The cover of an event he puts on a server's calendar (plan 28, F37): a
curtain held back from his circle, and in it the moon as it is that night. The
moon is a picture of its own, one to each eighth of its way round, as his
banner has; discord_pictures.py puts it where it belongs.

No hour is marked on it: each reader's is another, and Discord says theirs.
"""
import math

import him
import ink
import numpy as np
from deck import DEEP, DUSK, FINE, GOLD, HAZE, INK, LILAC, NIGHT, VIOLET, bend, circle, glow, line, moon, of_him, oval, rays, shape, sprinkled, star, thing

SIZE = (1200, 480)          # half as fine again as what Discord asks for, 800 by 320
MIDDLE, RADIUS, RING = (600, 252), 92, 196      # the moon's, and the circle's round it
MOON = 190                  # a side of its own picture
RAIL = 22


def _half(sheet, side):
    """Half the curtain, from the middle of its rail to where it is tied back."""
    x, foot = MIDDLE[0], SIZE[1] + 20

    def at(points):
        return [(x + side * a, b) for a, b in points]
    fall = [(196, RAIL), *bend((196, RAIL), (232, 190), (404, 318)), *bend((396, 336), (352, 408), (372, foot)), (640, foot), (640, RAIL)]
    thing(sheet, at(fall), VIOLET, 2.4)
    for n in range(1, 8):
        a = 196 + n * 56
        sheet.draw([line(at([*bend((a, RAIL), (a + 26 - n * 2, 190), (404 + n * 13, 320)), *bend((398 + n * 13, 336), (366 + n * 24, 408), (376 + n * 32, foot))]),
                         1.3, 0.7)], GOLD)
    for a, b, r in ((300, 92, 9), (372, 170, 7), (452, 78, 7), (520, 190, 9), (560, 104, 6), (452, 262, 6), (424, 420, 8), (516, 392, 6), (560, 300, 7)):
        sheet.draw([star(x + side * a, b, r)], GOLD)


def _hand():
    """His, reaching in from the right for the curtain's edge."""
    curls, thumb = (0.9, 1.2, 0.6), (0.9, 0.7, 0.6)
    pose = {"rightUpperArm": [0.2, 0, 0]}
    for finger in ("Index", "Middle", "Ring", "Little"):
        pose |= {f"right{finger}{joint}": [0, 0, a] for joint, a in zip(("Proximal", "Intermediate", "Distal"), curls)}
    pose |= {f"rightThumb{joint}": [0, a, 0] for joint, a in zip(("Metacarpal", "Proximal", "Distal"), thumb)}
    wide, tall, scale, tilt = 420, 300, 700, 0.1
    x, y = him.stands("rightHand")[:2]
    x, y = x * math.cos(tilt) - y * math.sin(tilt), x * math.sin(tilt) + y * math.cos(tilt)
    paint, cover = him.drawn(pose, (wide, tall), scale, x - (128 - wide / 2) / scale, y + 150 / scale, (0, 0, tilt), wide=1.8,
                             bones=of_him("right", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))
    return [np.kron(part, np.ones((FINE, FINE, 1)[:part.ndim])) for part in (cover, paint)]


def curtain():
    """All of it but the moon, which is the only thing that changes."""
    sheet, (x, y), (w, h) = ink.Sheet(SIZE, FINE), MIDDLE, SIZE
    sheet.draw([shape([(0, 0), (w, 0), (w, h), (0, h)])], NIGHT)
    glow(sheet, x, y, (430, INK), (330, DUSK), (250, DEEP), (160, VIOLET), (118, HAZE))
    sheet.draw(sprinkled(37, 90, (150, 30, 1050, h), away=[(x, y, RING + 16)]), LILAC)
    rays(sheet, x, y, RADIUS + 14, RADIUS + 30, RADIUS + 44, 36)
    circle(sheet, x, y, RING)
    for side in (-1, 1):
        _half(sheet, side)
    thing(sheet, [(-9, RAIL - 9), (w + 9, RAIL - 9), (w + 9, RAIL + 7), (-9, RAIL + 7)], INK, 2)
    sheet.draw([line(oval(a, RAIL, 9), 2.2) for a in range(24, w, 48) if abs(a - x) > 190], GOLD)
    thing(sheet, [(x - 416, 306), (x - 388, 314), (x - 392, 336), (x - 420, 328)], GOLD, 1.6, INK)
    left, top = 876, 168                # so far right that his sleeve ends beyond the edge
    its, paint = _hand()
    seen = (w - left) * FINE
    sheet.lay(its[:, :seen], paint[:, :seen], left * FINE, top * FINE)
    return sheet.picture().convert("RGB")


def alone(n):
    """The moon at the `n`th eighth of its way, in its ring."""
    middle = MOON / 2
    sheet = ink.Sheet(MOON, FINE)
    moon(sheet, middle, middle, RADIUS, n)
    sheet.draw([line(oval(middle, middle, RADIUS), 2)], GOLD)
    return sheet.picture()
