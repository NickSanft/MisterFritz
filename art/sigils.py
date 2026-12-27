"""The desk's sigils, read from where they are drawn, so that a mark is drawn
once: desktop/src/divora/sigils/Sigil.tsx, whose every attribute is a plain
word or number (plan 28, F38)."""
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import ink

SOURCE = Path(__file__).resolve().parents[1] / "desktop" / "src" / "divora" / "sigils" / "Sigil.tsx"
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")
_COMMAND = re.compile(r"([A-Za-z])([^A-Za-z]*)")
_TAKES = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}
_CURVE_STEPS = 14


def drawn():
    """Every sigil's drawing in that file, by its name."""
    text = SOURCE.read_text(encoding="utf-8")
    text = text[text.index("const SIGILS"):text.index("export interface SigilProps")]
    text = re.sub(r"^\s*//.*$", "", text, flags=re.M)
    return {m[1]: (m[2] or m[3]).strip()
            for m in re.finditer(r"^  (\w+): \(\) => (?:\((.*?)^  \)|(<.*?/>)),", text, re.M | re.S)}


def read(name):
    """One of them, as ink.py draws a mark."""
    return list(_strokes(ET.fromstring(drawn()[name]), {}))


def _strokes(node, given):
    has = {**given, **node.attrib}
    if node.tag == "g":
        for child in node:
            yield from _strokes(child, has)
        return
    if node.tag == "path":
        lines = _path(has["d"])
    elif node.tag == "circle":
        lines = [ink.arc(float(has["cx"]), float(has["cy"]), float(has["r"]), 0, 360)]
    elif node.tag == "rect":
        lines = [ink.rounded(*(float(has[k]) for k in ("x", "y", "width", "height")), float(has.get("rx", 0)))]
    else:
        raise ValueError(f"a sigil has a <{node.tag}>, which this can't read")
    if "transform" in has:
        kind, numbers = has["transform"].split("(")
        if kind != "rotate":
            raise ValueError(f"a sigil has a {kind}, which this can't read")
        lines = [_turned(line, *(float(n) for n in _NUMBER.findall(numbers))) for line in lines]
    if has.get("fill", "currentColor") not in ("none", "currentColor"):
        raise ValueError("a sigil has a colour of its own, which this can't read")
    fill = has.get("fill", "currentColor") != "none"
    width = float(has.get("stroke-width", 1)) if has.get("stroke", "none") != "none" else 0.0
    if "stroke-dasharray" in has:
        dash, gap = (float(n) for n in _NUMBER.findall(has["stroke-dasharray"]))
        lines = [piece for line in lines for piece in _dashed(line, dash, gap)]
    for line in lines:
        yield {"points": line, "width": width, "fill": fill, "alpha": float(has.get("opacity", 1))}


def _turned(line, degrees, cx, cy):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [(cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy)) for x, y in line]


def _dashed(line, dash, gap):
    piece, on, left = [line[0]], True, dash
    for (ax, ay), (bx, by) in zip(line, line[1:]):
        long, at = math.dist((ax, ay), (bx, by)), 0.0
        while long - at > left:
            at += left
            here = (ax + (bx - ax) * at / long, ay + (by - ay) * at / long)
            if on:
                yield [*piece, here]
            on, left, piece = not on, gap if on else dash, [here]
        left -= long - at
        piece.append((bx, by))
    if on:
        yield piece


def _curve(points):
    """Along a Bézier curve of any degree, its first point left out."""
    def at(t):
        some = points
        while len(some) > 1:
            some = [((1 - t) * ax + t * bx, (1 - t) * ay + t * by) for (ax, ay), (bx, by) in zip(some, some[1:])]
        return some[0]
    return [at(n / _CURVE_STEPS) for n in range(1, _CURVE_STEPS + 1)]


def _round(x, y, r, large, sweep, bx, by):
    """A path's arc of a circle, from (x, y) to (bx, by)."""
    far = math.dist((x, y), (bx, by))
    r = max(r, far / 2)
    off = math.sqrt(max(0.0, r * r - far * far / 4)) * (1 if large != sweep else -1) / far
    cx, cy = (x + bx) / 2 - (by - y) * off, (y + by) / 2 + (bx - x) * off
    start, end = (math.degrees(math.atan2(py - cy, px - cx)) for px, py in ((x, y), (bx, by)))
    turn = (end - start) % 360 if sweep else -((start - end) % 360)
    return ink.arc(cx, cy, r, start, start + turn)[1:]


def _path(d):
    lines, x, y, bend = [], 0.0, 0.0, None      # bend: a curve's last handle
    for command, rest in _COMMAND.findall(d):
        kind, numbers = command.upper(), [float(n) for n in _NUMBER.findall(rest)]
        if kind == "Z":
            lines[-1].append(lines[-1][0])
            x, y = lines[-1][0]
            continue
        takes = _TAKES[kind]
        if not numbers or len(numbers) % takes:
            raise ValueError(f"a sigil's path has {command}{rest}")
        for at in range(0, len(numbers), takes):
            n = numbers[at:at + takes]
            ox, oy = (x, y) if command.islower() else (0.0, 0.0)
            if kind == "M" and at == 0:
                x, y = n[0] + ox, n[1] + oy
                lines.append([(x, y)])
                bend = None
                continue
            handles = None
            if kind == "H":
                points = [(n[0] + ox, y)]
            elif kind == "V":
                points = [(x, n[0] + oy)]
            elif kind == "A":
                if n[0] != n[1]:
                    raise ValueError("a sigil's path has an arc of an ellipse, which this can't read")
                points = _round(x, y, n[0], n[3], n[4], n[5] + ox, n[6] + oy)
            else:
                points = [(n[i] + ox, n[i + 1] + oy) for i in range(0, takes, 2)]
                if kind in "ST":
                    points.insert(0, (2 * x - bend[0], 2 * y - bend[1]) if bend else (x, y))
                if kind in "CSQT":
                    handles, points = points, _curve([(x, y), *points])
            lines[-1] += points
            bend = handles[-2] if handles else None
            x, y = points[-1]
    return lines
