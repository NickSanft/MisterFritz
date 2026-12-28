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
import functools
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop" / "public" / "fritz.vrm"
# What he wears, each told by its own colour (his cuffs have his shirt's).
WORN = {name: tones[0] for name, tones in json.loads(
    (ROOT / "desktop" / "model" / "design" / "palette.json").read_text(encoding="utf-8"))["swatches"].items()}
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
        ways, places in its picture and triangles of its corners, and the bone
        that moves each corner most."""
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
                most, by = np.zeros(len(at)), np.full(len(at), -1)
                for j, n in enumerate(skin["joints"]):
                    much = ((has["JOINTS_0"] == j) * has["WEIGHTS_0"].astype(float)).sum(1)
                    held = much > 0
                    by[much > most], most = n, np.maximum(much, most)
                    if held.any():
                        turn, place = goes(n)
                        stood = self._stands(n) @ bound[j]
                        off = at[held] @ stood[:3, :3].T + stood[:3, 3] - self._stands(n)[:3, 3]
                        places[held] += much[held, None] * (off @ turn.T + place)
                        ways[held] += much[held, None] * (way[held] @ stood[:3, :3].T @ turn.T)
                yield (self.said["materials"][part["material"]], places, ways, has["TEXCOORD_0"].astype(float),
                       self._read(part["indices"]).reshape(-1, 3).astype(int), np.array([*self._called, ""])[by])

    @functools.cached_property
    def _called(self):
        return [node.get("name", "") for node in self.nodes]


def _seen(parts, size, scale, x0, y0):
    """What each pixel shows: which part, how near, which way it faces and
    where in its picture it is. `scale` is pixels to a metre; his own middle
    comes out at `x0`, and the ground he stands on at `y0`."""
    w, h = size
    which, near = np.full((h, w), -1), np.full((h, w), -np.inf)
    ways, spots = np.zeros((h, w, 3)), np.zeros((h, w, 2))
    for n, (_, places, facing, spot, corners) in enumerate(parts):
        flat = np.c_[places[:, 0] * scale + x0, y0 - places[:, 1] * scale]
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


def _hex(colours):
    return np.round(colours * 255).astype(int) @ [65536, 256, 1]


def _off(picture, spots):
    """The colours at those places of one of the model's pictures."""
    x, y = (spots % 1).T
    return picture[np.minimum((y * picture.shape[0]).astype(int), picture.shape[0] - 1),
                   np.minimum((x * picture.shape[1]).astype(int), picture.shape[1] - 1)]


def _cloth(model, made):
    return model._picture(made["pbrMetallicRoughness"]["baseColorTexture"]["index"])


def _worn(names):
    return [int(WORN[name][1:], 16) for name in names]


def _painted(model, parts, which, ways, spots, dyed):
    """Each pixel's colour, lit in two tones, and a number for what has it, by
    which one part of him is told from another. The marks of his face shine,
    and are nobody's edge (-2). `dyed`: other colours for some of what he
    wears, each lit and in shade."""
    paint, what = np.zeros((*which.shape, 3)), np.full(which.shape, -1)
    for n, (made, *_) in enumerate(parts):
        here = which == n
        if made["name"].startswith("Glyph"):
            paint[here], what[here] = _off(model._picture(made["emissiveTexture"]["index"]), spots[here]) * [0.73, 0.66, 1.0], -2
            continue
        colours = _off(_cloth(model, made), spots[here])
        shades = _off(model._picture(made["extensions"]["VRMC_materials_mtoon"]["shadeMultiplyTexture"]["index"]), spots[here])
        what[here] = worn = _hex(colours)
        for name, tones in dyed.items():
            for tone, hexed in zip((colours, shades), tones):
                tone[np.isin(worn, _worn([name]))] = [int(hexed[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lit = np.clip((ways[here] @ _LIGHT + 0.1) / 0.1, 0, 1)[:, None]
        paint[here] = shades * (1 - lit) + colours * lit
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


@functools.cache
def _model():
    return Model()


def bones():
    return [name for name in _model()._called if name]


def stands(bone):
    """Where a bone's joint is in the T-pose."""
    return _model()._stands(_model().bones[bone])[:3, 3]


def drawn(pose, size, scale, middle, top, turned=0.0, line="#e9b14c", wide=1.4, fine=3, worn=None, bones=None, dyed=None):
    """Him in that pose, `turned` that far to one side (or about x, y and z),
    as colour and how much of each pixel he covers. `size`, `scale` and `wide`
    are in pixels; he is drawn `fine` times as large and brought down. `worn`
    and `bones` leave only that of him: his gloves, say, or what one arm
    moves."""
    model, (w, h) = _model(), size
    way = _matrix(_turn(turned if isinstance(turned, (tuple, list)) else (0, turned, 0)))
    parts = []
    for made, places, ways, spots, corners, by in model.posed(pose):
        if worn is not None:
            if made["name"].startswith("Glyph"):
                continue
            corners = corners[np.isin(_hex(_off(_cloth(model, made), spots[corners].mean(1))), _worn(worn))]
        if bones is not None:
            corners = corners[np.isin(by[corners], list(bones)).all(1)]
        if len(corners):
            parts.append((made, places @ way.T, ways @ way.T, spots, corners))
    # Only as much of the picture as has him in it, its line and all.
    k, x0, y0 = scale * fine, (w / 2 - middle * scale) * fine, top * scale * fine
    has = np.concatenate([np.zeros((0, 3)), *(places[corners.ravel()] for _, places, _, _, corners in parts)])
    left, right, high, low = (
        int(np.clip(edge, 0, most)) for edge, most in (
            (((has[:, 0] * k + x0).min(initial=w * fine) - wide * fine) // fine - 1, w),
            (((has[:, 0] * k + x0).max(initial=0) + wide * fine) // fine + 2, w),
            (((y0 - has[:, 1] * k).min(initial=h * fine) - wide * fine) // fine - 1, h),
            (((y0 - has[:, 1] * k).max(initial=0) + wide * fine) // fine + 2, h)))
    out, much = np.zeros((h, w, 3)), np.zeros((h, w))
    if left >= right or high >= low:
        return out, much
    which, near, ways, spots = _seen(parts, ((right - left) * fine, (low - high) * fine), k, x0 - left * fine, y0 - high * fine)
    paint, what = _painted(model, parts, which, ways, spots, dyed or {})
    lines = _lines(which, near, ways, what, wide * fine)
    paint[lines] = [int(line[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    cover = ((which >= 0) | lines).astype(float)

    def down(x):
        return x.reshape(low - high, fine, right - left, fine, -1).mean((1, 3))

    here = np.s_[high:low, left:right]
    much[here] = down(cover)[..., 0]
    out[here] = down(paint * cover[..., None]) / np.maximum(much[here], 1e-9)[..., None]
    return out, much
