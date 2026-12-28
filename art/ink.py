"""Lines and shapes drawn into a picture, with numpy alone: what every picture
in the art kit is made of (plan 28, F38).

A mark is a list of strokes in a box of 24 by 24, y down: dicts of `points`,
`width` (0 for none), `fill`, `alpha`. They come from the desk's sigils
(sigils.py) and from marks drawn as his face's are (`of_face`).

The same numbers make the same picture on any machine, to within a step or two
of the 255 each colour has.
"""
import math

import numpy as np
from PIL import Image

BOX = 24
_ARC_STEP = 6.0     # degrees between an arc's points


def arc(x, y, r, start, end):
    """Points along an arc, its angles in degrees from +x toward +y."""
    steps = max(1, math.ceil(abs(end - start) / _ARC_STEP))
    turns = [math.radians(start + (end - start) * n / steps) for n in range(steps + 1)]
    return [(x + r * math.cos(a), y + r * math.sin(a)) for a in turns]


def rounded(x, y, w, h, r):
    """A rectangle's outline, closed, its corners round."""
    r = min(r, w / 2, h / 2)
    corners = ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180))
    points = [p for cx, cy, start in corners for p in arc(cx, cy, r, start, start + 90)]
    return [*points, points[0]]


def of_face(lines, width):
    """A mark drawn as his face's are (desktop/model/design/face.json): each
    line its `points` or an `arc`, y up."""
    return [{"points": [(px, BOX - py) for px, py in (arc(*line["arc"]) if "arc" in line else line["points"])],
             "width": width, "fill": line.get("fill", False), "alpha": line.get("alpha", 1.0)} for line in lines]


def placed(mark, scale, x, y, turn=0.0):
    """The mark `scale` pixels a unit, its middle at (x, y), turned clockwise
    by `turn` degrees."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    half = BOX / 2

    def at(px, py):
        u, v = (px - half) * scale, (py - half) * scale
        return x + c * u - s * v, y + s * u + c * v

    return [{**stroke, "points": [at(*p) for p in stroke["points"]], "width": stroke["width"] * scale} for stroke in mark]


def colour(hexed):
    return np.array([int(hexed[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def gradient(size, stops, degrees):
    """A square of colour that changes along a line, as CSS draws one:
    `degrees` clockwise from straight up."""
    a = math.radians(degrees)
    along = (np.arange(size) + 0.5) / size - 0.5
    reach = abs(math.sin(a)) + abs(math.cos(a))
    t = (along[None, :] * math.sin(a) - along[:, None] * math.cos(a)) / reach + 0.5
    where, colours = [p for p, _ in stops], np.array([colour(c) for _, c in stops])
    return np.dstack([np.interp(t, where, colours[:, i]) for i in range(3)])


def _window(points, reach, w, h):
    """The rows and columns that hold those points and `reach` round them."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1 = max(0, math.floor(min(xs) - reach)), min(w, math.ceil(max(xs) + reach))
    y0, y1 = max(0, math.floor(min(ys) - reach)), min(h, math.ceil(max(ys) + reach))
    return slice(y0, max(y0, y1)), slice(x0, max(x0, x1))


def _far(points, reach, w, h):
    """How far each pixel is from a line through those points, where that is
    within `reach`; endless elsewhere."""
    out = np.full((h, w), np.inf)
    for (ax, ay), (bx, by) in zip(points, points[1:] or points):
        rows, columns = _window([(ax, ay), (bx, by)], reach, w, h)
        X = np.arange(columns.start, columns.stop)[None, :] + 0.5
        Y = np.arange(rows.start, rows.stop)[:, None] + 0.5
        dx, dy = bx - ax, by - ay
        n = dx * dx + dy * dy
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / n, 0, 1) if n else 0.0
        out[rows, columns] = np.minimum(out[rows, columns], np.hypot(X - ax - t * dx, Y - ay - t * dy))
    return out


def _within(points, w, h):
    """Which pixels a closed line goes round (even and odd crossings)."""
    odd = np.zeros((h, w), bool)
    X, Y = np.arange(w) + 0.5, np.arange(h) + 0.5
    for (ax, ay), (bx, by) in zip(points, [*points[1:], points[0]]):
        rows = np.nonzero((ay > Y) != (by > Y))[0]
        if len(rows):
            odd[rows] ^= X[None, :] < (ax + (Y[rows] - ay) * (bx - ax) / (by - ay))[:, None]
    return odd


def _both(size):
    """A picture's width and height: one number is a square."""
    return (size, size) if isinstance(size, int) else size


def covered(size, mark):
    """How much of each pixel the mark covers, 0 to 1, its own alphas in it.
    Where two strokes meet, the fuller one counts, so no joint shows."""
    wide, tall = _both(size)
    out = np.zeros((tall, wide))
    for stroke in mark:
        points, half = stroke["points"], stroke["width"] / 2
        if not half and not stroke["fill"]:
            continue
        there = _window(points, half + 1, wide, tall)
        h, w = (part.stop - part.start for part in there)
        points = [(x - there[1].start, y - there[0].start) for x, y in points]
        far = _far([*points, points[0]] if stroke["fill"] else points, half + 1, w, h)
        if stroke["fill"]:
            far = np.where(_within(points, w, h), -far, far)
        out[there] = np.maximum(out[there], np.clip(half - far + 0.5, 0, 1) * stroke["alpha"])
    return out


def softened(cover, sigma):
    """`cover` as light that spreads: a Gaussian blur."""
    reach = math.ceil(sigma * 3)
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    bell /= bell.sum()
    for axis in (0, 1):
        cover = np.apply_along_axis(np.convolve, axis, cover, bell, "same")
    return cover


class Sheet:
    """A picture that starts out clear, `size` pixels square or (wide, tall).
    Drawn `fine` times as large and then brought down, which is what makes the
    small ones even."""

    def __init__(self, size, fine=2):
        self.size, self.fine = _both(size), fine
        self.full = tuple(n * fine for n in self.size)
        self.side = self.full[0]
        self.rgb, self.a = np.zeros((*self.full[::-1], 3)), np.zeros(self.full[::-1])

    def lay(self, cover, paint, x=0, y=0):
        """`paint`, a hex or a picture of colour, over what is there: its top
        left at (x, y), as drawn."""
        paint, at = colour(paint) if isinstance(paint, str) else paint, np.s_[y:y + cover.shape[0], x:x + cover.shape[1]]
        a, rgb, on = self.a[at], self.rgb[at], cover > 0
        if on.mean() < 0.4:         # much of it leaves all as it is, a handful of stars say
            cover, paint = cover[on], paint if paint.ndim == 1 else paint[on]
        else:
            on = np.s_[:]
        a[on] = cover + a[on] * (1 - cover)
        # Kept multiplied by its alpha, so bringing it down mixes it right.
        rgb[on] = paint * cover[..., None] + rgb[on] * (1 - cover[..., None])

    def draw(self, mark, paint):
        """A mark in this picture's own pixels (`placed`)."""
        f = self.fine
        mark = [{**s, "points": [(x * f, y * f) for x, y in s["points"]], "width": s["width"] * f} for s in mark]
        if not mark:
            return
        rows, columns = _window([p for s in mark for p in s["points"]], max(s["width"] for s in mark) / 2 + 1, *self.full)
        near = [{**s, "points": [(x - columns.start, y - rows.start) for x, y in s["points"]]} for s in mark]
        self.lay(covered((columns.stop - columns.start, rows.stop - rows.start), near),
                 paint if isinstance(paint, str) else paint[rows, columns], columns.start, rows.start)

    def picture(self):
        (w, h), f = self.size, self.fine
        a = self.a.reshape(h, f, w, f).mean((1, 3))
        rgb = self.rgb.reshape(h, f, w, f, 3).mean((1, 3)) / np.maximum(a, 1e-9)[..., None]
        rgb[a <= 0] = 0
        return Image.fromarray((np.dstack([rgb, a]) * 255 + 0.5).clip(0, 255).astype("uint8"), "RGBA")
