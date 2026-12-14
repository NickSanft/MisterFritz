# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""What review.py decides, as plain Python (plan 18, Checking his look).

review.py runs in Blender: it poses him, renders him and reads his meshes.
Everything it then works out is here, so CI tests it without Blender:
- the bones his rest pose turns, from the table;
- the table's own outline, drawn as the model sheet draws it, as a mask the
  size of a render;
- what a silhouette measures, and how far it overlaps that outline (IoU);
- closed meshes, loose parts, overlapping faces and a ring's girth;
- the gates, and what metrics.json says.

Every view is a frame of WIDTH x HEIGHT pixels, SPAN metres tall, centred
CENTRE metres up. A view's horizontal is h: his x (his left) from the front,
his z (forward) from his right side, and -x from behind, as the sheet draws
them. A mask is bytes, one per pixel, 1 inside him, rows from the top.
"""

import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rig = _load("fritz_rig", HERE / "fritz_rig.py")
sheet = _load("model_sheet", ROOT / "desktop" / "scripts" / "model_sheet.py")

# The camera's turn about his vertical, in degrees from the front; negative
# turns it toward his right, where the sheet's side view stands.
ANGLES = {"front": 0.0, "side": -90.0, "back": 180.0, "three-quarter": -35.0}
OUTLINED = ("front", "side", "back")     # the views the sheet draws
WIDTH, HEIGHT = 800, 1600
SPAN = 2.0
CENTRE = 0.98
SLACK_PX = 1.5            # a silhouette's edge is good to about this many pixels

IOU_MIN = 0.92
GIRTH_MIN = 0.9
HEIGHT_RANGE = (1.85, 1.95)
BUDGETS = {"triangles": 30000, "materials": 12, "texture": 1024, "drawCalls": 32}


def pixel():
    """One pixel's size, in metres."""
    return SPAN / HEIGHT


def column_h(i):
    return (i + 0.5 - WIDTH / 2) * pixel()


def row_y(j):
    return CENTRE + (HEIGHT / 2 - j - 0.5) * pixel()


def _row(y):
    return round(HEIGHT / 2 - 0.5 - (y - CENTRE) / pixel())


def _column(h):
    return round(h / pixel() + WIDTH / 2 - 0.5)


def inside_repo(path):
    """Pictures of him stay out of the repo (plan 18: every picture stays in
    the scratch folder)."""
    try:
        Path(path).resolve().relative_to(ROOT)
    except ValueError:
        return False
    return True


# --- his rest pose ---------------------------------------------------------

def _direction(bone):
    return rig._unit(rig._sub(bone["tail"], bone["head"]))


def rest_targets(table):
    """The humanoid bones his rest pose turns, parents first, each with the
    head and tail the table gives it: his arms, lowered from the T-pose to
    where the table puts them. The T-pose keeps each length, so a child's
    head lands where its parent's tail has gone."""
    straight = {b["name"]: b for b in rig.bones(table)}
    out = []
    for b in rig.bones(table, straight=False):
        if b["humanoid"] and math.dist(_direction(b), _direction(straight[b["name"]])) > 1e-9:
            out.append((b["name"], b["head"], b["tail"]))
    return out


# --- the table's outline ---------------------------------------------------

def _fill(mask, y_lo, y_hi, span):
    """Fill each row whose centre lies in [y_lo, y_hi] between span(y)'s
    ends, every pixel whose centre lies inside."""
    j0 = max(0, math.ceil(HEIGHT / 2 - 0.5 - (y_hi - CENTRE) / pixel()))
    j1 = min(HEIGHT - 1, math.floor(HEIGHT / 2 - 0.5 - (y_lo - CENTRE) / pixel()))
    for j in range(j0, j1 + 1):
        ends = span(row_y(j))
        if ends is None:
            continue
        i0 = max(0, math.ceil(ends[0] / pixel() + WIDTH / 2 - 0.5))
        i1 = min(WIDTH - 1, math.floor(ends[1] / pixel() + WIDTH / 2 - 0.5))
        if i1 >= i0:
            mask[j * WIDTH + i0:j * WIDTH + i1 + 1] = b"\x01" * (i1 - i0 + 1)


def _polygon(mask, points):
    ys = [p[1] for p in points]

    def span(y):
        xs = []
        for (xa, ya), (xb, yb) in zip(points, points[1:] + points[:1]):
            if ya == yb:
                if ya == y:
                    xs += [xa, xb]
            elif min(ya, yb) <= y <= max(ya, yb):
                xs.append(xa + (y - ya) * (xb - xa) / (yb - ya))
        return (min(xs), max(xs)) if xs else None

    _fill(mask, min(ys), max(ys), span)


def _ellipse(mask, h, y, across, up):
    def span(row):
        k = 1 - ((row - y) / up) ** 2
        if k < 0:
            return None
        return h - across * math.sqrt(k), h + across * math.sqrt(k)

    _fill(mask, y - up, y + up, span)


def egg_half(head, view, y):
    """The sheet's egg at a height: a half-ellipse above the widest line,
    and below it a cubic curve that narrows to the chin (model_sheet._egg),
    as half its width in the view."""
    side = view == "side"
    upper = (head["depth"] if side else head["width"]) / 2
    lower = (head["chinDepth"] if side else head["chinWidth"]) / 2
    top, widest, chin = head["top"], head["widest"], head["chin"]
    if y > top or y < chin:
        return None
    if y >= widest:
        return upper * math.sqrt(max(0.0, 1 - ((y - widest) / (top - widest)) ** 2))
    k = widest + 0.55 * (chin - widest)
    xs, ys = (upper, upper, lower, 0.0), (widest, k, chin, chin)

    def bezier(c, t):
        return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t * t * c[2] + t ** 3 * c[3]

    lo, hi = 0.0, 1.0                       # its height falls as t rises
    for _ in range(50):
        mid = (lo + hi) / 2
        if bezier(ys, mid) > y:
            lo = mid
        else:
            hi = mid
    return bezier(xs, (lo + hi) / 2)


def t_posed(table):
    """The table with its arms straightened into the T-pose, so the sheet's
    drawing can show him as the build stands him."""
    js = rig.t_pose(table)
    out = dict(table)
    out["joints"] = {name: js[name] for name in table["joints"]}
    return out


def outline(table, view, straight=False):
    """The table's outline in a view, as the model sheet draws it (its
    chains' quads, its joints' ovals and the egg of his head), as a mask.
    Arms down, or in the T-pose (straight)."""
    t = t_posed(table) if straight else table
    mask = bytearray(WIDTH * HEIGHT)
    for _, quads, discs in sheet.shapes(t, view):
        for quad in quads:
            _polygon(mask, list(quad))
        for h, y, across, up in discs:
            _ellipse(mask, h, y, across, up)
    head = table["head"]
    centre = head["z"] if view == "side" else 0.0

    def span(y):
        half = egg_half(head, view, y)
        return None if half is None else (centre - half, centre + half)

    _fill(mask, head["chin"], head["top"], span)
    return bytes(mask)


# --- reading a silhouette --------------------------------------------------

def iou(a, b):
    """How far two masks overlap: shared pixels over the pixels of either."""
    x, y = int.from_bytes(a, "big"), int.from_bytes(b, "big")
    union = (x | y).bit_count()
    return (x & y).bit_count() / union if union else 1.0


def top(mask):
    """The height of his highest pixel's upper edge."""
    if mask.find(1) < 0:
        raise ValueError("the silhouette is empty: nothing was rendered")
    j = mask.find(1) // WIDTH
    return row_y(j) + pixel() / 2


def run_width(mask, y, h=0.0):
    """The width of the run of pixels through (h, y), along its row."""
    j, i = _row(y), _column(h)
    row = mask[j * WIDTH:(j + 1) * WIDTH]
    if not row[i]:
        return 0.0
    left = row.rfind(0, 0, i) + 1
    right = row.find(0, i)
    right = WIDTH if right < 0 else right
    return (right - left) * pixel()


def widest(mask, y_lo, y_hi, h=0.0):
    """The widest run through h, over rows from y_lo up to y_hi."""
    return max(run_width(mask, row_y(j), h) for j in range(_row(y_hi), _row(y_lo) + 1))


def run_bottom(mask, h=0.0):
    """The lower edge of the first run down the column through h: from the
    crown down his middle, that is his crotch."""
    i = _column(h)
    column = mask[i::WIDTH]
    start = column.find(1)
    end = column.find(0, start)
    return row_y((HEIGHT if end < 0 else end) - 1) - pixel() / 2


def lowest(mask, h_lo, h_hi):
    """The lower edge of the lowest pixel in the columns from h_lo to h_hi."""
    i0, i1 = _column(h_lo), _column(h_hi)
    for j in range(HEIGHT - 1, -1, -1):
        if any(mask[j * WIDTH + i0:j * WIDTH + i1 + 1]):
            return row_y(j) - pixel() / 2
    return None


def silhouette_measures(rest_front, t_front, table):
    """The model sheet's numbers, read from his silhouettes: from the front
    at rest, and from the front in the T-pose for his chest and waist, which
    his arms hide at rest."""
    j = table["joints"]
    shoulder, hand = j["shoulderL"], j["fingertipsL"]
    reach = sheet.reach(shoulder)
    across = max(hand[3], hand[4]) * 2
    if lowest(rest_front, hand[0] - across, hand[0] + across) is None:
        raise ValueError("no hand in the silhouette where the table puts his left hand")
    return {
        "height": top(rest_front),
        "shoulders": widest(rest_front, shoulder[1] - reach, shoulder[1] + reach),
        "chest": run_width(t_front, j["chest"][1]),
        "waist": run_width(t_front, j["waist"][1]),
        "hips": widest(rest_front, j["hipL"][1], j["hips"][1]),
        "crotch": run_bottom(rest_front),
        "fingertips": lowest(rest_front, hand[0] - across, hand[0] + across),
    }


# --- his meshes --------------------------------------------------------------

def edges(faces):
    """Each edge, by its two vertices, and how many faces use it."""
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            key = (a, b) if a < b else (b, a)
            count[key] = count.get(key, 0) + 1
    return count


def open_edges(faces):
    """Edges not shared by exactly two faces: a closed part has none."""
    return sum(1 for n in edges(faces).values() if n != 2)


def loose_parts(faces):
    """The faces of each connected part, as lists of face indices, in the
    order of each part's first face."""
    parent = {}

    def find(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for f in faces:
        for v in f[1:]:
            ra, rb = find(f[0]), find(v)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    parts = {}
    for n, f in enumerate(faces):
        parts.setdefault(find(f[0]), []).append(n)
    return list(parts.values())


def crossings(pairs):
    """Pairs of faces that cross, from a BVH tree's overlap with itself,
    counted once each. mathutils already passes over faces that share an
    edge, and counts faces meeting at a corner only where they truly cross;
    a polygon's own triangles overlap themselves, under one index."""
    return len({(a, b) if a < b else (b, a) for a, b in pairs if a != b})


def rings(table):
    """Each landmark's ring, chain by chain, as rig.body lays the block-out
    out (each chain's rings in order, then its two caps): (chain, landmark,
    vertex indices). A landmark two chains share has a ring in each."""
    js = rig.t_pose(table)
    out, base = [], 0
    for chain in rig.chains(table):
        for n, landmark in enumerate(chain):
            start = base + n * (rig.BETWEEN + 1) * rig.SIDES
            out.append((chain, landmark, list(range(start, start + rig.SIDES))))
        base += len(rig.chain_rings(chain, js)) * rig.SIDES + 2
    return out


def first_ring(table, landmark):
    """The ring where the chain that starts at this landmark begins: for
    shoulderL, where his left arm's tube begins. The ring that closes the
    neck's chain there shares some of its points."""
    for chain, at, indices in rings(table):
        if chain[0] == landmark and at == landmark:
            return indices
    raise ValueError(f"no chain starts at {landmark!r}")


def ring_sizes(verts, table):
    """Every landmark ring's half-width and half-depth as built (from its
    opposite points: a quarter of the way round is its depth), beside the
    table's, in the T-pose."""
    js = rig.t_pose(table)
    half, quarter = rig.SIDES // 2, rig.SIDES // 4
    out = []
    for chain, landmark, ring in rings(table):
        rx = math.dist(verts[ring[0]], verts[ring[half]]) / 2
        rz = math.dist(verts[ring[quarter]], verts[ring[quarter + half]]) / 2
        out.append({"chain": f"{chain[0]}-{chain[-1]}", "landmark": landmark, "rx": rx, "rz": rz,
                    "tableRx": js[landmark][3], "tableRz": js[landmark][4]})
    return out


def rings_off(sizes, tolerance):
    """How many rings are wider or deeper than the table allows, or less."""
    return sum(1 for s in sizes
               if abs(s["rx"] - s["tableRx"]) > tolerance * s["tableRx"]
               or abs(s["rz"] - s["tableRz"]) > tolerance * s["tableRz"])


def ring_centre(verts, ring):
    return tuple(sum(verts[n][k] for n in ring) / len(ring) for k in range(3))


def girth(points):
    """A closed ring's perimeter."""
    return sum(math.dist(a, b) for a, b in zip(points, points[1:] + points[:1]))


def head_unit(verts, weights):
    """His head's height: from the crown to the chin, over the vertices that
    move with the head alone."""
    ys = [v[1] for v, w in zip(verts, weights) if w.get("head", 0.0) >= 0.999]
    return max(ys) - min(ys)


def influence_problems(weights):
    """Vertices with more than four influences, or weights not summing to 1."""
    return sum(1 for w in weights
               if sum(1 for x in w.values() if x > 1e-9) > 4 or abs(sum(w.values()) - 1) > 1e-4)


# --- the gates ---------------------------------------------------------------

def gates(measured, table):
    """Each gate: what it checks, the value, the limit, and whether it passes."""
    want = sheet.measures(table)
    tol = table["tolerance"]
    slack = SLACK_PX * pixel()
    out = []

    def gate(name, value, ok, limit):
        out.append({"gate": name, "value": value, "limit": limit, "pass": bool(ok)})

    def near(name, value, expected, extra):
        margin = tol * expected + extra
        gate(name, value, abs(value - expected) <= margin, f"{expected:.4f} ± {margin:.4f}")

    lo, hi = HEIGHT_RANGE
    gate("height", measured["height"], lo <= measured["height"] <= hi, f"{lo}–{hi} m")
    near("height against the table", measured["height"], table["height"], slack)
    heads = measured["height"] / measured["head"]
    near("heads tall", heads, table["heads"], 0.0)
    for name in ("shoulders", "chest", "waist", "hips", "crotch", "fingertips"):
        near(name, measured[name], want[name], slack)
    near("knee", measured["knee"], want["knee"], 0.0)
    for view in OUTLINED:
        value = measured["iou"][view]
        gate(f"{view} silhouette against the table (IoU)", value, value >= IOU_MIN, f"≥ {IOU_MIN}")
    for name, limit in BUDGETS.items():
        gate(name, measured[name], measured[name] <= limit, f"≤ {limit}")
    for name in ("ringsOff", "influenceProblems", "shapeKeys", "unskinned", "openEdges", "selfIntersections"):
        gate(name, measured[name], measured[name] == 0, "0")
    for side, value in measured["girth"].items():
        gate(f"{side} shoulder's girth at rest, of its T-pose girth", value, value >= GIRTH_MIN,
             f"≥ {GIRTH_MIN}")
    return out


def report(measured, table, engine):
    """What metrics.json says."""
    checked = gates(measured, table)
    return {
        "engine": engine,
        "frame": {"width": WIDTH, "height": HEIGHT, "span": SPAN, "centre": CENTRE, "pixel": pixel()},
        "measured": measured,
        "gates": checked,
        "passed": all(g["pass"] for g in checked),
    }


def guide_rows(table):
    """The rows of the guide lines drawn over each picture: the crown, one
    per head unit below it, and the floor, as on the sheet."""
    unit = table["height"] / table["heads"]
    ys = [table["height"] - k * unit for k in range(math.floor(table["heads"]) + 1)] + [0.0]
    return sorted({_row(y) for y in ys})
