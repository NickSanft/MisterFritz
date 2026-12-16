# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""A small mesh kit for a box-modelled figure (plan 18, How the scripts
model him): a cage of loops joined by quads, mirrored, smoothed by one level
of Catmull-Clark with creases, and cloth laid over it.

Plain Python, no Blender, so CI tests it. Axes are glTF's: y up, +x his
left, +z forward. Every vertex carries its bone weights as {bone: share},
and every step that makes a new vertex blends them as it blends positions.
Nothing takes its order from a set, so two builds match.
"""

import math

from fritz_rig import mirror_bone


class Mesh:
    """Vertices, their weights, faces wound outward, a tag for each face,
    the edges to keep sharp, and loops worth finding again by name."""

    def __init__(self):
        self.verts, self.weights = [], []
        self.faces, self.tags = [], []
        self.sharp = {}             # edge -> True: a dict, for its order
        self.marks = {}             # name -> vertex indices

    def vert(self, p, weights):
        self.verts.append(tuple(float(v) for v in p))
        self.weights.append(dict(weights))
        return len(self.verts) - 1

    def loop(self, points, weights):
        """A run of vertices sharing the same weights."""
        return [self.vert(p, weights) for p in points]

    def face(self, indices, tag):
        self.faces.append(tuple(indices))
        self.tags.append(tag)

    def strip(self, upper, lower, tag, closed=True):
        """Quads between two runs of the same length. They face outward when
        the runs go clockwise, seen looking from upper toward lower: from his
        back round his left side to his front, going down him."""
        if len(upper) != len(lower):
            raise ValueError(f"a strip between {len(upper)} and {len(lower)} vertices")
        n = len(upper)
        for k in range(n if closed else n - 1):
            k1 = (k + 1) % n
            self.face((upper[k], upper[k1], lower[k1], lower[k]), tag)

    def crease(self, run, closed=True):
        for a, b in zip(run, run[1:] + (run[:1] if closed else [])):
            self.sharp[edge(a, b)] = True


def edge(a, b):
    return (a, b) if a < b else (b, a)


def join(meshes):
    """Several meshes as one, each part as it was. A mark used twice is an
    error: marks name one loop each."""
    out = Mesh()
    for m in meshes:
        base = len(out.verts)
        out.verts += m.verts
        out.weights += [dict(w) for w in m.weights]
        out.faces += [tuple(v + base for v in f) for f in m.faces]
        out.tags += m.tags
        for a, b in m.sharp:
            out.sharp[(a + base, b + base)] = True
        for name, run in m.marks.items():
            if name in out.marks:
                raise ValueError(f"two loops are marked {name!r}")
            out.marks[name] = [v + base for v in run]
    return out


def mirrored(half, weld=True):
    """His left half and its reflection. With weld, vertices at x = 0 are
    shared, so a half left open down the middle becomes one closed part.
    A mark ending in L gets an R twin; any other loop, its twin's vertices
    after its own."""
    out = join([half])
    twin = []
    for p, w in zip(half.verts, half.weights):
        if weld and p[0] == 0.0:
            twin.append(len(twin))
            continue
        twin.append(out.vert((-p[0], p[1], p[2]), {mirror_bone(b): v for b, v in w.items()}))
    for f, tag in zip(half.faces, half.tags):
        out.face([twin[v] for v in reversed(f)], tag)
    for a, b in half.sharp:
        out.sharp[edge(twin[a], twin[b])] = True
    for name, run in half.marks.items():
        other = [twin[v] for v in run]
        if name.endswith("L"):
            out.marks[name[:-1] + "R"] = other
        else:
            out.marks[name] = run + [v for v in other if v not in run]
    return out


# --- smoothing -----------------------------------------------------------------

def _mix(mesh, shares):
    """The point and weights that blend vertices: [(vertex, share)], summing
    to 1."""
    p, w = [0.0, 0.0, 0.0], {}
    for v, share in shares:
        q = mesh.verts[v]
        for k in range(3):
            p[k] += q[k] * share
        for bone, value in mesh.weights[v].items():
            w[bone] = w.get(bone, 0.0) + value * share
    return tuple(p), w


def subdivided(mesh):
    """One level of Catmull-Clark. The cage's vertices keep their numbers,
    so its marks still hold; then come a vertex for each edge and one for
    each face. A sharp edge (or an open one) is smoothed along itself alone,
    and a vertex where three or more meet stays where it is."""
    out = Mesh()
    edges, around, touching = {}, [[] for _ in mesh.verts], [[] for _ in mesh.verts]
    for n, f in enumerate(mesh.faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edges.setdefault(edge(a, b), []).append(n)
        for v in f:
            touching[v].append(n)
    for a, b in edges:
        around[a].append(b)
        around[b].append(a)

    def sharp(e):
        return e in mesh.sharp or len(edges[e]) != 2

    def spread(shares):
        """Merge repeated vertices' shares, in the order they came."""
        total = {}
        for v, s in shares:
            total[v] = total.get(v, 0.0) + s
        return list(total.items())

    def face_shares(n, share):
        f = mesh.faces[n]
        return [(v, share / len(f)) for v in f]

    for v in range(len(mesh.verts)):
        n = len(around[v])
        ends = [w for w in around[v] if sharp(edge(v, w))]
        if n == 0 or len(ends) > 2:
            shares = [(v, 1.0)]
        elif len(ends) == 2:
            shares = [(v, 0.75), (ends[0], 0.125), (ends[1], 0.125)]
        else:
            shares = [(v, (n - 3) / n + 1 / n)]
            shares += [(w, 1 / (n * n)) for w in around[v]]
            for f in touching[v]:
                shares += face_shares(f, 1 / (n * len(touching[v])))
        p, w = _mix(mesh, spread(shares))
        out.vert(p, w)
    edge_vertex = {}
    for e, faces in edges.items():
        if sharp(e):
            shares = [(e[0], 0.5), (e[1], 0.5)]
        else:
            shares = [(e[0], 0.25), (e[1], 0.25)]
            for f in faces:
                shares += face_shares(f, 0.25)
        p, w = _mix(mesh, spread(shares))
        edge_vertex[e] = out.vert(p, w)
    for n, f in enumerate(mesh.faces):
        p, w = _mix(mesh, face_shares(n, 1.0))
        centre = out.vert(p, w)
        for k, v in enumerate(f):
            after, before = f[(k + 1) % len(f)], f[k - 1]
            out.face((v, edge_vertex[edge(v, after)], centre, edge_vertex[edge(before, v)]), mesh.tags[n])
    for e in mesh.sharp:
        for v in e:
            out.sharp[edge(v, edge_vertex[e])] = True
    out.marks = {name: list(run) for name, run in mesh.marks.items()}
    return out


def leaning(mesh, edges):
    """One normal for each vertex on these edges, {vertex: normal}: the mean
    of its faces', each counted by its size. Between a wide face and a
    narrow one it leans only a little off the wide one, so cloth keeps its
    flat look right up to an edge that isn't sharp."""
    total = {v: [0.0, 0.0, 0.0] for e in edges for v in e}
    for f in mesh.faces:
        if not any(v in total for v in f):
            continue
        across = [0.0, 0.0, 0.0]                # twice the face's area, along its normal
        for a, b in zip(f, f[1:] + f[:1]):
            p, q = mesh.verts[a], mesh.verts[b]
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                across[k] += p[i] * q[j] - p[j] * q[i]
        for v in f:
            if v in total:
                total[v] = [t + n for t, n in zip(total[v], across)]
    out = {}
    for v, n in total.items():
        size = math.sqrt(sum(c * c for c in n))
        if size < 1e-12:
            raise ValueError(f"the faces round vertex {v} point every way")
        out[v] = tuple(c / size for c in n)
    return out


# --- cloth laid on cloth ---------------------------------------------------------

class Front:
    """The front of a mesh, to lay things on: for a point (x, y) it gives how
    far forward the cloth comes there, and its weights there."""

    CELL = 0.02

    def __init__(self, mesh):
        self.mesh, self.cells = mesh, {}
        for f in mesh.faces:
            for k in range(1, len(f) - 1):
                tri = (f[0], f[k], f[k + 1])
                (ax, ay, _), (bx, by, _), (cx, cy, _) = (mesh.verts[v] for v in tri)
                if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) <= 1e-12:
                    continue                     # it faces away from the front
                for i in range(self._cell(min(ax, bx, cx)), self._cell(max(ax, bx, cx)) + 1):
                    for j in range(self._cell(min(ay, by, cy)), self._cell(max(ay, by, cy)) + 1):
                        self.cells.setdefault((i, j), []).append(tri)

    def _cell(self, v):
        return math.floor(v / self.CELL)

    def at(self, x, y):
        best = None
        for tri in self.cells.get((self._cell(x), self._cell(y)), ()):
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (self.mesh.verts[v] for v in tri)
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            sb = ((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) / area
            sc = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / area
            sa = 1.0 - sb - sc
            if min(sa, sb, sc) < -1e-9:
                continue
            z = az * sa + bz * sb + cz * sc
            if best is None or z > best[0]:
                best = (z, tri, (sa, sb, sc))
        if best is None:
            raise ValueError(f"nothing to lay on at x = {x:.3f}, y = {y:.3f}")
        z, tri, shares = best
        return z, _mix(self.mesh, list(zip(tri, shares)))[1]


def slab(outer, inner, tag, weights):
    """A closed sheet from two grids of points, [row][column], rows down and
    columns as a strip's run goes: outer is the side that faces out. weights
    is a grid too. Its rim is sharp on both sides."""
    m = Mesh()
    rows, cols = len(outer), len(outer[0])
    a = [[m.vert(outer[r][c], weights[r][c]) for c in range(cols)] for r in range(rows)]
    b = [[m.vert(inner[r][c], weights[r][c]) for c in range(cols)] for r in range(rows)]
    for r in range(rows - 1):
        m.strip(a[r], a[r + 1], tag, closed=False)
        m.strip(b[r + 1], b[r], tag, closed=False)
    rim = ([(0, c) for c in range(cols)] + [(r, cols - 1) for r in range(1, rows)]
           + [(rows - 1, c) for c in range(cols - 2, -1, -1)] + [(r, 0) for r in range(rows - 2, 0, -1)])
    over = [a[r][c] for r, c in rim]
    under = [b[r][c] for r, c in rim]
    m.strip(under, over, tag)
    m.crease(over)
    m.crease(under)
    return m


def laid(grid, front, lift, tag, sink=0.002):
    """A sheet laid on the front of some cloth: a grid of (x, y), rows down
    and columns from his left to his right, standing lift proud of the
    cloth, its back just under it."""
    found = [[front.at(x, y) for x, y in row] for row in grid]
    outer = [[(x, y, z + lift) for (x, y), (z, _) in zip(row, at)] for row, at in zip(grid, found)]
    inner = [[(x, y, z - sink) for (x, y), (z, _) in zip(row, at)] for row, at in zip(grid, found)]
    return slab(outer, inner, tag, [[w for _, w in at] for at in found])


def loops(points, weights, tag):
    """A closed part from loops of points, first to last, each joined to the
    next and the two ends closed with one face each. weights has a set for
    each loop."""
    m = Mesh()
    runs = [m.loop(p, w) for p, w in zip(points, weights)]
    for upper, lower in zip(runs, runs[1:]):
        m.strip(upper, lower, tag)
    m.face(list(reversed(runs[0])), tag)
    m.face(runs[-1], tag)
    return m


# --- checks ------------------------------------------------------------------------

def directed(faces):
    """Each edge as each face runs along it, and how often. On a closed part
    wound one way, every edge is run along once each way."""
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            count[(a, b)] = count.get((a, b), 0) + 1
    return count


def volume(verts, faces):
    """A closed part's volume: more than 0 when its faces are wound outward."""
    total = 0.0
    for f in faces:
        a = verts[f[0]]
        for k in range(1, len(f) - 1):
            b, c = verts[f[k]], verts[f[k + 1]]
            total += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                      + a[2] * (b[0] * c[1] - b[1] * c[0]))
    return total / 6


def triangles(faces):
    return sum(len(f) - 2 for f in faces)
