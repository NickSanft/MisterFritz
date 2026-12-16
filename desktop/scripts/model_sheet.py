"""Draw Fritz's model sheet (plan 18's checkpoint C0) from his proportion table.

Front, side and back, to one scale, with a guide at every head unit counted
down from the crown, his coat's lines over the figure and the numbers that
matter beside it, as one SVG. Nothing to install: run it with any Python 3.

    python desktop/scripts/model_sheet.py --out %TEMP%\\fritz-sheet.svg

The table is desktop/model/design/proportions.json, his design data (all
rights reserved: its NOTICE). This script is generic: everything of his it
draws, it reads from there. Pictures of him stay out of the repo (plan 18),
so it refuses to write one inside it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "desktop" / "model" / "design" / "proportions.json"

VIEWS = ("front", "side", "back")
SCALE = 300.0            # px per metre: a 1.9 m figure is 570 px tall
VIEW_W = 300.0           # each view's width, px
MARGIN = 70.0            # left and right, for the guides' labels
TOP = 60.0               # the title's room
FOOT = 150.0             # the numbers' room under the figures

# The drawing's own inks, plain greys: not his palette, which is design data.
PAPER, FIGURE, NEAR, LINE = "#f4f2f8", "#a9a5b4", "#8f8a99", "#2a2533"
DARK, OVERLAY, GUIDE, METAL = "#1b1822", "#3b3550", "#d6d1e2", "#ffffff"

# What the measures and the drawing read, so a table without them is refused
# by name rather than failing halfway through a drawing.
JOINTS = ("neckBase", "upperChest", "chest", "waist", "hips", "crotch", "shoulderL",
          "elbowL", "wristL", "fingertipsL", "hipL", "kneeL", "ankleL")
HEAD = ("top", "chin", "widest", "z", "width", "chinWidth", "depth", "chinDepth")
HOLLOW = ("y", "width", "height", "inset")
GARMENT = ("collar", "vestSides", "vestPoints", "vestPoint", "cutaway", "tailsHem",
           "tailsWidth", "tailsPart", "tailsRound", "vent", "tailsBack", "tailsHemFront", "sleeve", "cuff")


def load(path: Path = TABLE) -> dict:
    """The table, checked. Raises ValueError saying what is wrong."""
    try:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from None
    try:
        check(table)
    except (KeyError, TypeError, IndexError, AttributeError) as e:     # a shape check() didn't foresee
        raise ValueError(f"the table's shape: {e!r}") from None
    return table


def _numbers(where: str, d: dict, keys: tuple[str, ...]) -> None:
    for key in keys:
        if not isinstance(d.get(key), (int, float)) or isinstance(d.get(key), bool):
            raise ValueError(f"{where}: no number for {key!r}")


def check(t: dict) -> None:
    """Every part the drawing reads is there; every joint is where a body
    could have it; every chain names joints that exist."""
    if not isinstance(t, dict):
        raise ValueError("the table is not an object")
    for key in ("height", "heads", "tolerance", "head", "hollow", "joints", "chains", "garment"):
        if key not in t:
            raise ValueError(f"no {key!r} in the table")
    height = t["height"]
    if not (isinstance(height, (int, float)) and 1.0 < height < 2.5):
        raise ValueError(f"a height of {height!r} m")
    if not (isinstance(t["heads"], (int, float)) and 4 <= t["heads"] <= 12):
        raise ValueError(f"{t['heads']!r} heads tall")
    _numbers("head", t["head"], HEAD)
    _numbers("hollow", t["hollow"], HOLLOW)
    _numbers("garment", t["garment"], GARMENT)
    buttons = t["garment"].get("buttons")
    if not (isinstance(buttons, dict) and isinstance(buttons.get("y"), list) and buttons["y"]):
        raise ValueError("garment: buttons need an x, a y for each row, and a radius")
    _numbers("garment buttons", {**buttons, "y": 0}, ("x", "radius"))
    _numbers("garment buttons", dict(enumerate(buttons["y"])), tuple(range(len(buttons["y"]))))
    head = t["head"]
    if not (head["chin"] < head["widest"] < head["top"] == height):
        raise ValueError("the head must run chin < widest < top, with its top his height")
    for name, joint in t["joints"].items():
        if not (isinstance(joint, list) and len(joint) == 5
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in joint)):
            raise ValueError(f"{name}: a joint is [x, y, z, rx, rz]")
        x, y, _z, rx, rz = joint
        if rx <= 0 or rz <= 0:
            raise ValueError(f"{name}: its radii must be more than 0")
        if not 0 <= y <= height:
            raise ValueError(f"{name}: y = {y} is outside him (0 to {height} m)")
        if name.endswith("L") and x <= 0:
            raise ValueError(f"{name}: his left is +x, so x must be more than 0")
        if not name.endswith("L") and x != 0:
            raise ValueError(f"{name}: a joint on his centre line has x = 0 (or name it …L)")
        if x != 0 and y - min(rx, rz) < -1e-9:
            raise ValueError(f"{name}: it reaches below the floor")
    for name in JOINTS:
        if name not in t["joints"]:
            raise ValueError(f"no joint {name!r}, which the sheet measures")
    for chain in t["chains"]:
        if not isinstance(chain, list) or len(chain) < 2:
            raise ValueError(f"a chain of {chain!r} joins nothing")
        for name in chain:
            if name not in t["joints"]:
                raise ValueError(f"a chain names {name!r}, which isn't a joint")


def joints(t: dict) -> dict[str, list[float]]:
    """Every joint, his right side mirrored from his left."""
    out = {}
    for name, (x, y, z, rx, rz) in t["joints"].items():
        out[name] = [x, y, z, rx, rz]
        if name.endswith("L"):
            out[name[:-1] + "R"] = [-x, y, z, rx, rz]
    return out


def chains(t: dict) -> list[list[str]]:
    """Every chain, those of his left drawn again for his right."""
    out = []
    for chain in t["chains"]:
        out.append(chain)
        if any(n.endswith("L") for n in chain):
            out.append([n[:-1] + "R" if n.endswith("L") else n for n in chain])
    return out


def _dist(a: list[float], b: list[float]) -> float:
    return math.dist(a[:3], b[:3])


def reach(joint: list[float]) -> float:
    """How far a joint's rounding reaches up or down: the lesser of its
    radii, so the front and side views agree on where a limb ends."""
    return min(joint[3], joint[4])


def measures(t: dict) -> dict[str, float]:
    """The numbers the sheet prints, and that the brief is checked against."""
    j, head = t["joints"], t["head"]
    tip = j["fingertipsL"][1] - reach(j["fingertipsL"])
    return {
        "height": t["height"],
        "head": head["top"] - head["chin"],
        "neck": head["chin"] - (j["shoulderL"][1] + reach(j["shoulderL"])),
        "shoulders": 2 * (j["shoulderL"][0] + j["shoulderL"][3]),
        "shoulderTop": j["shoulderL"][1] + reach(j["shoulderL"]),
        "chest": 2 * j["chest"][3],
        "waist": 2 * j["waist"][3],
        "hips": 2 * max(j["hips"][3], j["hipL"][0] + j["hipL"][3]),
        "crotch": j["crotch"][1],
        "knee": j["kneeL"][1],
        "fingertips": tip,
        "upperArm": _dist(j["shoulderL"], j["elbowL"]),
        "forearm": _dist(j["elbowL"], j["wristL"]),
        "hand": j["wristL"][1] - tip,
        "thigh": _dist(j["hipL"], j["kneeL"]),
        "shin": _dist(j["kneeL"], j["ankleL"]),
        "tailsHem": t["garment"]["tailsHem"],
    }


def _axis(view: str) -> tuple[int, int, float]:
    """(coordinate index, radius index, sign) of a view's horizontal."""
    return {"front": (0, 3, 1.0), "side": (2, 4, 1.0), "back": (0, 3, -1.0)}[view]


Quad = list[tuple[float, float]]
Disc = tuple[float, float, float, float]


def shapes(t: dict, view: str) -> list[tuple[list[str], list[Quad], list[Disc]]]:
    """The figure in one view, in metres (h across, y up), chain by chain:
    a quad for each segment, and an oval (h, y, across, up) at each joint off
    his centre line, with the first chain that reaches it. A segment between
    two joints on his centre line is a slice of his trunk, so its sides are
    straight across from its joints; a limb's are square to the limb, or
    straight across where the limb points at the eye."""
    i, r, sign = _axis(view)
    js = joints(t)
    seen: set[str] = set()
    parts = []
    for chain in chains(t):
        quads = []
        for a, b in zip(chain, chain[1:]):
            (ha, ya, ra), (hb, yb, rb) = ((sign * js[n][i], js[n][1], js[n][r]) for n in (a, b))
            length = math.hypot(hb - ha, yb - ya)
            if (js[a][0] == 0 and js[b][0] == 0) or length < 1e-9:
                nh, ny = 1.0, 0.0
            else:
                nh, ny = -(yb - ya) / length, (hb - ha) / length
            quads.append([(ha + nh * ra, ya + ny * ra), (hb + nh * rb, yb + ny * rb),
                          (hb - nh * rb, yb - ny * rb), (ha - nh * ra, ya - ny * ra)])
        discs = []
        for n in chain:
            if js[n][0] != 0 and n not in seen:
                seen.add(n)
                discs.append((sign * js[n][i], js[n][1], js[n][r], reach(js[n])))
        parts.append((chain, quads, discs))
    return parts


def coat_tails(t: dict, view: str) -> list[list[tuple[float, float]]]:
    """His coat's tails as polygons in a view's plane, in metres. The vent
    parts them, and more toward the hem, which rises, rounded, from his
    back's middle to each one's front edge."""
    g, waist, hips = t["garment"], t["joints"]["waist"], t["joints"]["hips"]
    low = g["tailsHem"]
    round_it = [(k / 4, math.pi / 8 * k) for k in range(5)]
    if view == "side":
        deep = g["tailsHemFront"] - g["tailsBack"]
        return [[(waist[2] - waist[4], g["cutaway"]), (hips[2] - hips[4], hips[1]),
                 *((g["tailsHemFront"] - deep * math.cos(a), low + g["tailsRound"] * u * u) for u, a in round_it)]]
    vent = [(g["vent"] + g["tailsPart"] * f * f, hips[1] + (low - hips[1]) * f) for f in (0.0, 0.5)]
    hem = [(g["vent"] + g["tailsPart"] * (1 - u) + g["tailsWidth"] * math.sin(a), low + g["tailsRound"] * u * u)
           for u, a in round_it]
    return [[(side * x, y) for x, y in [(waist[3], g["cutaway"]), (g["vent"], g["cutaway"]), *vent, *hem]]
            for side in (-1, 1)]


def near(chain: list[str]) -> bool:
    """A chain all on his right: the side the side view sees, since he faces
    +z (right, on the sheet) with +x, his left, away from the eye."""
    return all(n.endswith("R") for n in chain)


def _egg(cx: float, top: float, widest: float, chin: float, upper: float, lower: float) -> str:
    """An egg, in screen px: a half-ellipse above `widest`, and below it two
    curves that narrow to `lower` either side of the chin."""
    k = widest + 0.55 * (chin - widest)
    return (f"M{cx - upper:.2f},{widest:.2f} "
            f"A{upper:.2f},{widest - top:.2f} 0 0 1 {cx + upper:.2f},{widest:.2f} "
            f"C{cx + upper:.2f},{k:.2f} {cx + lower:.2f},{chin:.2f} {cx:.2f},{chin:.2f} "
            f"C{cx - lower:.2f},{chin:.2f} {cx - upper:.2f},{k:.2f} {cx - upper:.2f},{widest:.2f} Z")


def _line(a: tuple[float, float], b: tuple[float, float], attrs: str) -> str:
    return f'<line class="coat" x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" {attrs}/>'


def _points(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)


def svg(t: dict) -> str:
    """The sheet, as an SVG document. The same table gives the same bytes."""
    height = t["height"]
    unit = height / t["heads"]
    width = 2 * MARGIN + VIEW_W * len(VIEWS)
    page_h = TOP + height * SCALE + 30 + FOOT
    floor = TOP + height * SCALE + 10

    def px(view_no: int, h: float, y: float) -> tuple[float, float]:
        return MARGIN + VIEW_W * (view_no + 0.5) + h * SCALE, floor - y * SCALE

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{page_h:.0f}" '
           f'viewBox="0 0 {width:.0f} {page_h:.0f}" font-family="sans-serif">',
           f'<rect width="100%" height="100%" fill="{PAPER}"/>',
           f'<text x="{MARGIN:.0f}" y="32" font-size="18" fill="{LINE}">Mister Fritz: model sheet '
           f'(plan 18, checkpoint C0)</text>',
           f'<text x="{MARGIN:.0f}" y="50" font-size="12" fill="{LINE}">From '
           f'desktop/model/design/proportions.json. Head units ({unit * 100:.1f} cm) counted '
           f'down from the crown; coat lines dashed.</text>']
    # Guides: the crown, one per head unit below it, and the floor.
    marks = {f"{k}": height - k * unit for k in range(math.floor(t["heads"]) + 1)}
    marks[f"{t['heads']:g}"] = 0.0
    for label, y in sorted(marks.items(), key=lambda m: -m[1]):
        sy = floor - y * SCALE
        out.append(f'<line class="guide" x1="{MARGIN:.0f}" y1="{sy:.2f}" x2="{width - MARGIN:.0f}" '
                   f'y2="{sy:.2f}" stroke="{GUIDE}" stroke-width="1"/>')
        out.append(f'<text x="{MARGIN - 8:.0f}" y="{sy + 4:.2f}" font-size="11" text-anchor="end" '
                   f'fill="{LINE}">{escape(label)}</text>')
        out.append(f'<text x="{width - MARGIN + 8:.0f}" y="{sy + 4:.2f}" font-size="11" '
                   f'fill="{LINE}">{y:.2f} m</text>')
    head, hollow, g = t["head"], t["hollow"], t["garment"]
    js = joints(t)
    dash = f'stroke="{OVERLAY}" stroke-width="1.6" stroke-dasharray="5 3" fill="none"'
    for n, view in enumerate(VIEWS):
        i, r, sign = _axis(view)
        out.append(f'<g class="view" id="{view}">')
        cx, _ = px(n, 0, 0)
        out.append(f'<text x="{cx:.2f}" y="{page_h - FOOT + 10:.2f}" font-size="14" '
                   f'text-anchor="middle" fill="{LINE}">{view}</text>')
        parts = shapes(t, view)
        if view == "side":
            # His near arm and leg over the rest, as a model sheet draws them.
            parts = [p for p in parts if not near(p[0])] + [p for p in parts if near(p[0])]
        for chain, quads, discs in parts:
            fill = f'fill="{NEAR if view == "side" and near(chain) else FIGURE}"'
            for quad in quads:
                out.append(f'<polygon class="body" points="{_points([px(n, h, y) for h, y in quad])}" {fill}/>')
            for h, y, across, up in discs:
                x, sy = px(n, h, y)
                out.append(f'<ellipse class="body" cx="{x:.2f}" cy="{sy:.2f}" rx="{across * SCALE:.2f}" '
                           f'ry="{up * SCALE:.2f}" {fill}/>')
        # His head: an egg, seen from the front or the side.
        hz = head["z"] if view == "side" else 0.0
        hx, _ = px(n, hz, 0)
        upper = (head["depth"] if view == "side" else head["width"]) / 2 * SCALE
        lower = (head["chinDepth"] if view == "side" else head["chinWidth"]) / 2 * SCALE
        top, widest, chin = (floor - head[k] * SCALE for k in ("top", "widest", "chin"))
        egg = _egg(hx, top, widest, chin, upper, lower)
        out.append(f'<path class="body" d="{egg}" fill="{FIGURE}"/>')
        hy = floor - hollow["y"] * SCALE
        half = hollow["height"] / 2 * SCALE
        if view == "front":
            out.append(f'<ellipse class="hollow" cx="{hx:.2f}" cy="{hy:.2f}" rx="{hollow["width"] / 2 * SCALE:.2f}" '
                       f'ry="{half:.2f}" fill="{DARK}"/>')
            for side in (-1, 1):
                for by in g["buttons"]["y"]:
                    x, sy = px(n, side * g["buttons"]["x"], by)
                    out.append(f'<circle class="button" cx="{x:.2f}" cy="{sy:.2f}" '
                               f'r="{g["buttons"]["radius"] * SCALE:.2f}" fill="{METAL}" stroke="{LINE}" stroke-width="0.8"/>')
        elif view == "side":
            # The hollow set into his face: an oval cut by the head's own outline.
            out.append(f'<clipPath id="head-side"><path d="{egg}"/></clipPath>')
            out.append(f'<ellipse class="hollow" clip-path="url(#head-side)" cx="{hx + upper:.2f}" cy="{hy:.2f}" '
                       f'rx="{(upper - lower) + hollow["inset"] * SCALE:.2f}" ry="{half:.2f}" fill="{DARK}"/>')
        # His coat: dashed lines over the figure, from the garment's numbers.
        if view == "front":
            waist = js["waist"][r]
            out.append(_line(px(n, -waist, g["cutaway"]), px(n, waist, g["cutaway"]), dash))
            neck = js["neckBase"]
            for side in (-1, 1):
                # The vest's V from his collar, and its two points below the waist.
                out.append(_line(px(n, side * neck[3], neck[1]), px(n, 0, (neck[1] + g["cutaway"]) / 2), dash))
                out.append(_line(px(n, side * g["vestSides"], g["cutaway"]),
                                 px(n, side * g["vestPoints"], g["vestPoint"]), dash))
        if view in ("front", "back"):
            for name in ("wristL", "wristR"):
                x, half_w = sign * js[name][0], js[name][r] * 1.4
                for y in (g["sleeve"], g["cuff"]):
                    out.append(_line(px(n, x - half_w, y), px(n, x + half_w, y), dash))
        if view == "back":
            for tail in coat_tails(t, view):
                pts = [px(n, x, y) for x, y in tail]
                out.append(f'<polygon class="tails" points="{_points(pts)}" fill="{OVERLAY}" '
                           f'fill-opacity="0.15" stroke="{OVERLAY}" stroke-width="1.6" stroke-dasharray="5 3"/>')
        if view == "side":
            neck = js["neckBase"]
            pts = [px(n, z, y) for z, y in coat_tails(t, view)[0]]
            out.append(f'<polyline class="tails" points="{_points(pts)}" {dash}/>')
            out.append(_line(px(n, neck[2] - neck[4], g["collar"]),
                             px(n, neck[2] - neck[4], js["upperChest"][1]), dash))
        out.append("</g>")
    # The numbers.
    m = measures(t)
    rows = [
        f"Height {m['height']:.2f} m, {t['heads']:g} heads of {unit * 100:.1f} cm "
        f"(his head {m['head'] * 100:.1f} cm, his neck {m['neck'] * 100:.1f} cm to his shoulders). "
        f"Crotch at {m['crotch']:.3f} m ({m['crotch'] / height:.0%}), knee at {m['knee']:.2f} m.",
        f"Shoulders {m['shoulders']:.2f} m, chest {m['chest']:.2f} m, waist {m['waist']:.2f} m, "
        f"hips {m['hips']:.2f} m. Coat tails to {m['tailsHem']:.3f} m, the middle of his calf.",
        f"Upper arm {m['upperArm']:.3f} m ({m['upperArm'] / height:.1%}), forearm {m['forearm']:.3f} m "
        f"({m['forearm'] / height:.1%}), hand {m['hand']:.3f} m ({m['hand'] / height:.1%}); "
        f"fingertips at {m['fingertips']:.3f} m.",
        f"Thigh {m['thigh']:.3f} m, shin {m['shin']:.3f} m. Each may differ by "
        f"{t['tolerance']:.0%} in the built model.",
    ]
    for k, row in enumerate(rows):
        out.append(f'<text class="measure" x="{MARGIN:.0f}" y="{page_h - FOOT + 45 + 22 * k:.2f}" '
                   f'font-size="13" fill="{LINE}">{escape(row)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="where to write the SVG (outside the repo)")
    ap.add_argument("--table", type=Path, default=TABLE, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if inside_repo(args.out):
        print(f"{args.out}: pictures of him stay out of the repo (plan 18); "
              "write it somewhere else, such as %TEMP%", file=sys.stderr)
        return 2
    try:
        table = load(args.table)
    except ValueError as e:
        print(f"The proportion table won't do: {e}", file=sys.stderr)
        return 1
    args.out.write_text(svg(table), encoding="utf-8")
    for name, value in measures(table).items():
        print(f"{name:>12}: {value:.3f} m")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
