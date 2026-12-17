# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""Review Fritz's build headless (plan 18, Checking his look): build him as
build_fritz.py does, pose him, render him, measure him, and write
metrics.json beside the pictures. Numbers first, then pictures.

Run it through run.py, which keeps Blender's arguments in the safe order:

    python desktop/model/run.py --script review.py --out-dir %TEMP%\\fritz-review

Its own arguments, after Blender's "--":
  --addon-dir DIR    the folder holding io_scene_vrm (run.py passes it)
  --out-dir DIR      where the pictures and metrics.json go; never inside
                     the repo, where pictures of him don't belong
  --engine NAME      auto (Workbench, else Cycles on the CPU), workbench or
                     cycles

The views are orthographic: his front, his right side, his back and a
three-quarter view, in his rest pose (arms where the table puts them), each
with a guide line at every head unit. The front is also rendered in the
T-pose, to measure his chest and waist, which his arms hide at rest; that
frame cuts off his outstretched arms, so it isn't kept as a picture.
fritz_review.py works out everything from what this script reads.

Exits 1 when a gate fails (metrics.json says which), or when anything
raises. Nothing takes its order from a set.
"""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_fritz  # noqa: E402  (its main runs only as Blender's script)
import fritz_review  # noqa: E402

BACKDROP = (0.16, 0.16, 0.18)
GUIDE = (0.33, 0.52, 0.80)
GLYPH_VIEW = 0.9
PAPER, INK = (0.93, 0.92, 0.95), (0.0, 0.0, 0.0)      # the silhouettes' two colours
# Workbench draws each garment in a grey of its own, so the pictures show how
# he is layered. They are not his colours: those are design data.
PART_VIEW = {"coat": 0.10, "lapel": 0.17, "trousers": 0.07, "shoe": 0.13, "vest": 0.30, "shirt": 0.75,
             "cuff": 0.75, "cravat": 0.42, "knot": 0.36, "button": 0.8, "glove": 0.65, "head": 0.06, "hollow": 0.02}
# mathutils counts two faces meeting at a corner as crossing only where the
# line they share has a squared length over this (1 mm long, here). At 0,
# the flat fans that cap his tubes "cross" at their centre by rounding alone.
CROSSING_EPSILON = 1e-6


def arguments(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="review.py", allow_abbrev=False)
    p.add_argument("--addon-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engine", choices=("auto", "workbench", "cycles"), default="auto")
    return p.parse_args(argv)


def gltf_xyz(co):
    """Blender (z up, -y forward) to glTF (y up, +z forward)."""
    return (co[0], co[2], -co[1])


# --- what the build holds ------------------------------------------------------

def weights_of(obj):
    names = {g.index: g.name for g in obj.vertex_groups}
    return [{names[g.group]: g.weight for g in v.groups if g.weight > 0} for v in obj.data.vertices]


def budgets(arm, meshes, face, props, table, garments):
    anew = {layer["name"] for layer in face["layers"]
            if any(build_fritz.fritz_rig.lays_out(changes.get(layer["name"], {}))
                   for changes in {**face["expressions"], **face["flares"]}.values())}
    anew |= {prop.name for prop in build_fritz.fritz_props.props(props, face, table, garments)}
    triangles, used, calls = 0, [], 0
    for obj in meshes:
        mesh = obj.data
        mesh.calc_loop_triangles()
        triangles += len(mesh.loop_triangles)
        slots = sorted({p.material_index for p in mesh.polygons})
        for slot in slots:
            material = mesh.materials[slot]
            if material.name not in used:
                used.append(material.name)
            mt = material.vrm_addon_extension.mtoon1
            outlined = mt.enabled and mt.extensions.vrmc_materials_mtoon.outline_width_mode != "none"
            calls += 2 if outlined else 1
    images = [img for img in bpy.data.images if img.users and img.size[0]]
    return {
        "triangles": triangles,
        "materials": len(used),
        "texture": max((max(img.size) for img in images), default=0),
        "drawCalls": calls,
        # Those of his face that a mood or a clip lays out anew have them, and
        # what he works with, and no other.
        "shapeKeys": len(anew ^ {obj.name for obj in meshes if obj.data.shape_keys is not None}),
        "unskinned": sum(1 for obj in meshes
                         if not obj.vertex_groups
                         or not any(m.type == "ARMATURE" and m.object == arm for m in obj.modifiers)),
        "influenceProblems": sum(fritz_review.influence_problems(weights_of(obj)) for obj in meshes),
    }


def posed_verts(obj):
    """His vertices as the armature now poses them, in glTF axes."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        return [gltf_xyz(v.co) for v in mesh.vertices]
    finally:
        evaluated.to_mesh_clear()


def self_intersections(verts, faces, weights):
    """Faces that cross another face of their own closed part, and those
    where his sleeve only rests against his coat. The parts overlap each
    other by design (a cuff's cloth under a sleeve's, his neck in his
    collar)."""
    wrong = resting = 0
    co = [build_fritz.blender_xyz(v) for v in verts]
    for part in fritz_review.loose_parts(faces):
        own = [faces[n] for n in part]
        tree = BVHTree.FromPolygons(co, own, epsilon=CROSSING_EPSILON)
        found = fritz_review.crossings(tree.overlap(tree), own, weights)
        wrong, resting = wrong + found[0], resting + found[1]
    return wrong, resting


# --- his rest pose -------------------------------------------------------------

def pose_rest(arm, table):
    """Turn each bone fritz_review.rest_targets names, parents first, so it
    runs from its table head to its table tail."""
    for name, head, tail in fritz_review.rest_targets(table):
        pb = arm.pose.bones[name]
        m = pb.matrix.copy()
        along = (m.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        want = (Vector(build_fritz.blender_xyz(tail)) - Vector(build_fritz.blender_xyz(head))).normalized()
        turned = (along.rotation_difference(want).to_matrix() @ m.to_3x3()).to_4x4()
        turned.translation = m.translation
        pb.matrix = turned
        bpy.context.view_layer.update()
        for end, point in (("head", head), ("tail", tail)):
            got = gltf_xyz(getattr(arm.pose.bones[name], end))
            if math.dist(got, point) > 1e-4:
                raise RuntimeError(f"{name}'s {end} posed at {got}, not the table's {point}")


# --- pictures --------------------------------------------------------------------

class Camera:
    def __init__(self, scene, engine):
        self.scene, self.wanted, self.engine = scene, engine, None
        data = bpy.data.cameras.new("Review")
        data.type, data.sensor_fit, data.ortho_scale = "ORTHO", "VERTICAL", fritz_review.SPAN
        self.obj = bpy.data.objects.new("Review", data)
        scene.collection.objects.link(self.obj)
        scene.camera = self.obj
        r = scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = fritz_review.WIDTH, fritz_review.HEIGHT, 100
        r.film_transparent = True
        r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "VERTEX"
        self.use("cycles" if engine == "cycles" else "workbench")

    def use(self, engine):
        self.engine = engine
        if engine == "workbench":
            self.scene.render.engine = "BLENDER_WORKBENCH"
            return
        self.scene.render.engine = "CYCLES"
        self.scene.cycles.device = "CPU"
        self.scene.cycles.samples = 4
        # The build starts from an empty scene, with no world and no lamp:
        # an even white world lights him for Cycles.
        world = bpy.data.worlds.new("Review")
        world.color = (1.0, 1.0, 1.0)
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        self.scene.world = world

    def shoot(self, view, folder):
        """The view's pixels, RGBA as floats, rows from the top."""
        a = math.radians(fritz_review.ANGLES[view])
        self.obj.location = (5 * math.sin(a), -5 * math.cos(a), fritz_review.CENTRE)
        self.obj.rotation_euler = (math.pi / 2, 0.0, a)
        path = Path(folder) / f"{view}.png"
        self.scene.render.filepath = str(path)
        try:
            bpy.ops.render.render(write_still=True)
            rgba = self.read(path)
        except RuntimeError as error:
            if self.wanted != "auto" or self.engine != "workbench":
                raise
            print(f"Workbench would not render here ({error}): Cycles on the CPU instead.", flush=True)
            self.use("cycles")
            bpy.ops.render.render(write_still=True)
            rgba = self.read(path)
        return rgba

    @staticmethod
    def read(path):
        """A render's pixels, refusing a blank one."""
        image = bpy.data.images.load(str(path), check_existing=False)
        try:
            w, h = image.size
            if (w, h) != (fritz_review.WIDTH, fritz_review.HEIGHT):
                raise RuntimeError(f"{path.stem} rendered {w}x{h}")
            pixels = np.empty(w * h * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
        finally:
            bpy.data.images.remove(image)
        if not (pixels[3::4] > 0.5).any():
            raise RuntimeError(f"{path.stem} rendered nothing")
        return pixels.reshape(h, w, 4)[::-1]


def mask(rgba):
    return (rgba[:, :, 3] > 0.5).astype(np.uint8).tobytes()


def paint(obj, greys):
    """Give each face a grey, for Workbench to draw. Only the review does:
    nothing it paints is ever exported."""
    layer = obj.data.color_attributes.new("Part", "FLOAT_COLOR", "CORNER")
    for polygon, grey in zip(obj.data.polygons, greys):
        for n in polygon.loop_indices:
            layer.data[n].color = (grey, grey, grey, 1.0)
    obj.data.color_attributes.active_color = layer


def save_picture(rgba, rows, path):
    """Him over a dark backdrop, with the guide lines behind him."""
    alpha = rgba[:, :, 3:4]
    out = rgba[:, :, :3] * alpha + np.array(BACKDROP, dtype=np.float32) * (1 - alpha)
    for j in rows:
        behind = rgba[j, :, 3] < 0.5
        out[j, behind] = GUIDE
    write_png(out, path)


def save_silhouettes(masks, path):
    """The views side by side in flat black: what checkpoint C2 judges."""
    size = (fritz_review.HEIGHT, fritz_review.WIDTH)
    him = np.concatenate([np.frombuffer(m, dtype=np.uint8).reshape(size) for m in masks], axis=1)
    write_png(np.where(him[:, :, None] > 0, np.float32(INK), np.float32(PAPER)), path)


def write_png(rgb, path):
    h, w = rgb.shape[:2]
    full = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=2)[::-1]
    image = bpy.data.images.new(path.stem, w, h, alpha=True)
    try:
        image.pixels.foreach_set(full.astype(np.float32).ravel())
        image.filepath_raw, image.file_format = str(path), "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


# --- the review ------------------------------------------------------------------

def review(args):
    build_fritz.pinned(args.addon_dir)
    design = [build_fritz.fritz_rig.load(f"{name}.json") for name in build_fritz.DESIGN]
    table, garments, face = design[:3]
    props = design[build_fritz.DESIGN.index("props")]
    build_fritz.enable_addon(args.addon_dir)
    arm = build_fritz.build(*design, None)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    body = bpy.data.objects["Body"]
    faces = [tuple(p.vertices) for p in body.data.polygons]
    rest = [gltf_xyz(v.co) for v in body.data.vertices]

    him, targets = build_fritz.fritz_body.figure(table, garments)     # its tags and marks, which Blender drops
    if len(him.verts) != len(rest) or him.faces != faces:
        raise RuntimeError("Blender's mesh isn't the one fritz_body made")
    paint(body, [PART_VIEW[tag] for tag in him.tags])
    for obj in meshes:
        if obj is not body:
            paint(obj, [GLYPH_VIEW] * len(obj.data.polygons))

    measured = budgets(arm, meshes, face, props, table, garments)
    measured["openEdges"] = fritz_review.open_edges(faces)
    measured["rings"] = fritz_review.ring_sizes(rest, him.marks, targets)
    measured["ringsOff"] = fritz_review.rings_off(measured["rings"], table["tolerance"])
    measured["tailsHem"] = fritz_review.tails_hem(rest, faces, him.tags)
    measured["head"] = fritz_review.head_unit(rest, weights_of(body))
    rows = fritz_review.guide_rows(table)
    camera = Camera(bpy.context.scene, args.engine)
    with tempfile.TemporaryDirectory() as raw:
        t_pose = camera.shoot("front", raw)

        pose_rest(arm, table)
        posed = posed_verts(body)
        measured["selfIntersections"], measured["sleeveAgainstCoat"] = self_intersections(posed, faces, him.weights)
        measured["girth"] = {}
        for side, landmark in (("left", "shoulderL"), ("right", "shoulderR")):
            ring = him.marks[landmark]
            measured["girth"][side] = (fritz_review.girth([posed[n] for n in ring])
                                       / fritz_review.girth([rest[n] for n in ring]))
        measured["knee"] = fritz_review.ring_centre(posed, him.marks["kneeL"])[1]

        masks = {}
        for view in fritz_review.ANGLES:
            rgba = camera.shoot(view, raw)
            masks[view] = mask(rgba)
            save_picture(rgba, rows, args.out_dir / f"{view}.png")
    save_silhouettes([masks[view] for view in fritz_review.ANGLES], args.out_dir / "silhouettes.png")
    measured.update(fritz_review.silhouette_measures(masks["front"], mask(t_pose), table))
    measured["iou"] = {view: fritz_review.iou(masks[view], fritz_review.outline(table, view))
                       for view in fritz_review.OUTLINED}
    return fritz_review.report(measured, table, camera.engine)


def main(argv):
    args = arguments(argv)
    if fritz_review.inside_repo(args.out_dir):
        raise RuntimeError(f"pictures of him stay out of the repo, so not in {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = review(args)
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for g in result["gates"]:
        value = g["value"]
        shown = f"{value:.4f}" if isinstance(value, float) else str(value)
        print(f"{'pass' if g['pass'] else 'FAIL'}  {g['gate']}: {shown} ({g['limit']})", flush=True)
    failed = [g["gate"] for g in result["gates"] if not g["pass"]]
    print(f"Rendered with {result['engine']}; wrote {args.out_dir}.", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(result['gates'])} gates failed: {', '.join(failed)}")


if __name__ == "__main__":     # as Blender's --python runs it; tests import it
    main(sys.argv)
