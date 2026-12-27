"""Him, drawn from his own model with numpy alone (plan 28, F39): flat, in his
own colours, with a line wherever a shape ends, a fold turns or one part of
him meets another.

The model is desktop/public/fritz.vrm, which the desk wears, so he looks the
same in a picture as he does there. A pose gives a bone's turns from the
T-pose about x, y and z, in radians, as his movements do
(desktop/model/design/clips.json). His poses for pictures are in
art/design/poses.json.

What he works with (his tome, his quill, his second hands) stays out of
it, and nothing hangs: his coat's tails are as they are in the T-pose. So do
the marks round his face: this small they are specks, and one of them is an
arrow whose crossbar would be the first thing to go (build.py's SIX).
"""
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = Path(__file__).resolve().parents[1] / "desktop" / "public" / "fritz.vrm"
PARTS = ("Body", "GlyphCore", "GlyphDots")

_KINDS = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_TAKES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_LIGHT = np.array([-0.6, 1.2, 1.5]) / np.linalg.norm([-0.6, 1.2, 1.5])     # from where the moon is, and above
# Where a line is drawn: a step this deep, in metres, or a fold this sharp.
_STEP, _FOLD = 0.02, 0.55


def _matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _turn(angles):
    """A turn about x, then y, then z, as his movements have it (three.js's
    Euler "XYZ"), as x, y, z, w."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(a / 2), math.sin(a / 2)) for a in angles)
    return np.array([sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz,
                     cx * cy * sz + sx * sy * cz, cx * cy * cz - sx * sy * sz])


def _half(q):
    """Half of that turn: what the bones that help his shoulders and elbows
    along take of the bone beside them."""
    q = q + [0, 0, 0, 1] if q[3] >= 0 else [0, 0, 0, 1] - q
    return q / np.linalg.norm(q)


class Model:
    def __init__(self, path=MODEL):
        data = path.read_bytes()
        long = struct.unpack_from("<I", data, 12)[0]
        self.said, self.packed = json.loads(data[20:20 + long]), data[28 + long:]
        self.nodes = self.said["nodes"]
        self.parent = {child: n for n, node in enumerate(self.nodes) for child in node.get("children", ())}
        self.stood = {}
        self.bones = {bone: its["node"] for bone, its in self.said["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items()}
        self.helps = {n: node["extensions"]["VRMC_node_constraint"]["constraint"]["rotation"]["source"]
                      for n, node in enumerate(self.nodes) if "VRMC_node_constraint" in node.get("extensions", {})}

    def _read(self, n):
        said = self.said["accessors"][n]
        view, kind, wide = self.said["bufferViews"][said["bufferView"]], np.dtype(_KINDS[said["componentType"]]), _TAKES[said["type"]]
        at, step = view.get("byteOffset", 0) + said.get("byteOffset", 0), view.get("byteStride", kind.itemsize * wide)
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(self.packed, "u1")[at:], (said["count"], kind.itemsize * wide), (step, 1))
        return np.ascontiguousarray(rows).view(kind).reshape(said["count"], wide)

    def _picture(self, n):
        view = self.said["bufferViews"][self.said["images"][self.said["textures"][n]["source"]]["bufferView"]]
        at = view.get("byteOffset", 0)
        return np.asarray(Image.open(io.BytesIO(self.packed[at:at + view["byteLength"]])).convert("RGB"), float) / 255

    def _stands(self, n):
        """Where a node is in the T-pose, as a matrix."""
        if n not in self.stood:
            node, here = self.nodes[n], np.eye(4)
            here[:3, :3] = _matrix(node.get("rotation", (0, 0, 0, 1))) * np.array(node.get("scale", (1, 1, 1)))
            here[:3, 3] = node.get("translation", (0, 0, 0))
            self.stood[n] = self._stands(self.parent[n]) @ here if n in self.parent else here
        return self.stood[n]

    def posed(self, pose):
        """His parts in that pose, each as what it is made of and the places,
        ways, places in its picture and triangles of its corners."""
        turned = {self.bones[bone]: _turn(angles) for bone, angles in pose.items()}
        turned |= {n: _half(turned[of]) for n, of in self.helps.items() if of in turned}
        went = {}

        def goes(n):
            """How a node is turned and where it has gone, from the T-pose."""
            if n not in went:
                its = _matrix(turned[n]) if n in turned else np.eye(3)
                here = self._stands(n)[:3, 3]
                if n in self.parent:
                    turn, place = goes(self.parent[n])
                    went[n] = turn @ its, place + turn @ (here - self._stands(self.parent[n])[:3, 3])
                else:
                    went[n] = its, here
            return went[n]

        for node in self.nodes:
            if "mesh" not in node or self.said["meshes"][node["mesh"]]["name"] not in PARTS:
                continue
            skin = self.said["skins"][node["skin"]]
            bound = self._read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
            for part in self.said["meshes"][node["mesh"]]["primitives"]:
                has = {name: self._read(n) for name, n in part["attributes"].items()}
                at, way = has["POSITION"].astype(float), has["NORMAL"].astype(float)
                places, ways = np.zeros_like(at), np.zeros_like(way)
                for j, n in enumerate(skin["joints"]):
                    much = ((has["JOINTS_0"] == j) * has["WEIGHTS_0"].astype(float)).sum(1)
                    held = much > 0
                    if held.any():
                        turn, place = goes(n)
                        stood = self._stands(n) @ bound[j]
                        off = at[held] @ stood[:3, :3].T + stood[:3, 3] - self._stands(n)[:3, 3]
                        places[held] += much[held, None] * (off @ turn.T + place)
                        ways[held] += much[held, None] * (way[held] @ stood[:3, :3].T @ turn.T)
                yield (self.said["materials"][part["material"]], places, ways, has["TEXCOORD_0"].astype(float),
                       self._read(part["indices"]).reshape(-1, 3).astype(int))


def _seen(parts, size, scale, middle, top):
    """What each pixel shows: which part, how near, which way it faces and
    where in its picture it is. `scale` is pixels to a metre; `middle` and
    `top` are the metres at the picture's middle and its top."""
    w, h = size
    which, near = np.full((h, w), -1), np.full((h, w), -np.inf)
    ways, spots = np.zeros((h, w, 3)), np.zeros((h, w, 2))
    for n, (_, places, facing, spot, corners) in enumerate(parts):
        flat = np.c_[(places[:, 0] - middle) * scale + w / 2, (top - places[:, 1]) * scale]
        a, b, c = (flat[corners[:, i]] for i in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        low, high = np.floor(np.minimum(np.minimum(a, b), c)).astype(int), np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        low, high = np.maximum(low, 0), np.minimum(high, (w, h))
        for t in np.nonzero((area < -1e-6) & (low < high).all(1))[0]:      # those that face the viewer
            rows, columns = slice(low[t, 1], high[t, 1]), slice(low[t, 0], high[t, 0])
            x, y = np.arange(low[t, 0], high[t, 0]) + 0.5 - a[t, 0], (np.arange(low[t, 1], high[t, 1]) + 0.5 - a[t, 1])[:, None]
            (bx, by), (cx, cy) = b[t] - a[t], c[t] - a[t]
            v, u = (x * cy - y * cx) / area[t], (bx * y - by * x) / area[t]
            shares = np.stack([1 - v - u, v, u], -1)
            depth = shares @ places[corners[t], 2]
            shown = (shares >= 0).all(-1) & (depth > near[rows, columns])
            if shown.any():
                which[rows, columns][shown], near[rows, columns][shown] = n, depth[shown]
                ways[rows, columns][shown] = shares[shown] @ facing[corners[t]]
                spots[rows, columns][shown] = shares[shown] @ spot[corners[t]]
    return which, near, ways / np.maximum(np.linalg.norm(ways, axis=2, keepdims=True), 1e-9), spots


def _painted(model, parts, which, ways, spots):
    """Each pixel's colour, lit in two tones, and a number for what has it, by
    which one part of him is told from another. The marks of his face shine,
    and are nobody's edge (-2)."""
    paint, what = np.zeros((*which.shape, 3)), np.full(which.shape, -1)
    for n, (made, *_) in enumerate(parts):
        here = which == n
        x, y = (spots[here] % 1).T

        def off(picture):
            return picture[np.minimum((y * picture.shape[0]).astype(int), picture.shape[0] - 1),
                           np.minimum((x * picture.shape[1]).astype(int), picture.shape[1] - 1)]

        if made["name"].startswith("Glyph"):
            paint[here], what[here] = off(model._picture(made["emissiveTexture"]["index"])) * [0.73, 0.66, 1.0], -2
            continue
        colours = off(model._picture(made["pbrMetallicRoughness"]["baseColorTexture"]["index"]))
        shades = off(model._picture(made["extensions"]["VRMC_materials_mtoon"]["shadeMultiplyTexture"]["index"]))
        lit = np.clip((ways[here] @ _LIGHT + 0.1) / 0.1, 0, 1)[:, None]
        paint[here] = shades * (1 - lit) + colours * lit
        what[here] = (np.round(colours * 255) @ [65536, 256, 1]).astype(int)
    return paint, what


def _lines(which, near, ways, what, wide):
    """Where a line goes, `wide` pixels across."""
    line, there = np.zeros(which.shape, bool), which >= 0
    near = np.where(there, near, -1e3)
    for here, before in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        both = there[here] & there[before]
        line[here] |= np.abs(near[here] - near[before]) > _STEP
        line[here] |= both & (what[here] != -2) & (what[before] != -2) & (
            (what[here] != what[before]) | ((ways[here] * ways[before]).sum(2) < _FOLD))
    reach = math.floor(wide / 2)
    padded, grown = np.pad(line, reach), np.zeros_like(line)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            if (dx - reach) ** 2 + (dy - reach) ** 2 <= wide * wide / 4:
                grown |= padded[dy:dy + line.shape[0], dx:dx + line.shape[1]]
    return grown


def drawn(pose, size, scale, middle, top, turned=0.0, line="#e9b14c", wide=1.4, fine=3):
    """Him in that pose, `turned` that far to one side, as colour and how much
    of each pixel he covers. `size`, `scale` and `wide` are in pixels; he is
    drawn `fine` times as large and brought down."""
    model, (w, h) = Model(), size
    c, s = math.cos(turned), math.sin(turned)
    way = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    parts = [(made, places @ way.T, ways @ way.T, spots, corners) for made, places, ways, spots, corners in model.posed(pose)]
    which, near, ways, spots = _seen(parts, (w * fine, h * fine), scale * fine, middle, top)
    paint, what = _painted(model, parts, which, ways, spots)
    lines = _lines(which, near, ways, what, wide * fine)
    paint[lines] = [int(line[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    cover = ((which >= 0) | lines).astype(float)

    def down(x):
        return x.reshape(h, fine, w, fine, -1).mean((1, 3))

    much = down(cover)
    return down(paint * cover[..., None]) / np.maximum(much, 1e-9), much[..., 0]
