# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""Build Fritz's VRM headless, in Blender 5.2.5 with the VRM add-on 4.10.5
(plan 18, How he is built): his clothed figure, box-modelled from the
proportion table and his garments' data (fritz_body.py), in his own flat
colours and outlined (fritz_palette.py), on the humanoid armature with helper
bones at his shoulders and elbows, his face: three layers of glyphs that his
expressions move and light (fritz_glyphs.py), and what he works with, which
his clips bring out (fritz_props.py).

Run it through run.py, which keeps Blender's arguments in the safe order.
Its own arguments, after Blender's "--":
  --addon-dir DIR    the folder holding io_scene_vrm (run.py passes it)
  --out FILE         write the VRM here
  --check FILE       build into a temporary file, and compare it with FILE
                     through the add-on's vrm_diff at its tolerance, and
                     its images byte for byte (vrm_diff doesn't read them)
  --save-blend FILE  also save the .blend, to export from Blender's window
  --fail             stop before exporting (proves a failed build exits 1)
  --omit-bone NAME   leave a humanoid bone unassigned (proves validation
                     refuses, with its own message); any other name is
                     refused before building

Any failure raises, so Blender exits 1. Nothing takes its order from a set:
Blender's Python ignores PYTHONHASHSEED, and two builds must match.
"""

import argparse
import json
import logging
import struct
import sys
import tempfile
import tomllib
from pathlib import Path

import addon_utils
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fritz_body  # noqa: E402
import fritz_glyphs  # noqa: E402
import fritz_mesh  # noqa: E402
import fritz_palette  # noqa: E402
import fritz_props  # noqa: E402
import fritz_rig  # noqa: E402
import fritz_springs  # noqa: E402

BLENDER = (5, 2, 5)
ADDON = "4.10.5"
TOLERANCE = 0.00055     # vrm_diff's float tolerance, as the add-on's own tests use
DESIGN = ("proportions", "garments", "face", "palette", "springs", "props", "meta")    # what build() reads, in its order


def arguments(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="build_fritz.py", allow_abbrev=False)
    p.add_argument("--addon-dir", type=Path, required=True)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path)
    where.add_argument("--check", type=Path)
    p.add_argument("--save-blend", type=Path)
    p.add_argument("--fail", action="store_true")
    p.add_argument("--omit-bone")
    return p.parse_args(argv)


def pinned(addon_dir):
    """Refuse any Blender but 5.2.5 and any add-on but 4.10.5."""
    if tuple(bpy.app.version) != BLENDER:
        raise RuntimeError(f"this needs Blender {'.'.join(map(str, BLENDER))}, not {bpy.app.version_string}")
    manifest = addon_dir / "io_scene_vrm" / "blender_manifest.toml"
    version = tomllib.loads(manifest.read_text(encoding="utf-8")).get("version")
    if version != ADDON:
        raise RuntimeError(f"this needs the VRM add-on {ADDON}, not {version} ({manifest})")


def enable_addon(addon_dir):
    """As the add-on's own tests do: on sys.path, enabled, then an empty
    scene. --factory-startup keeps any installed copy out."""
    sys.path.insert(0, str(addon_dir))

    def failed(error):
        raise RuntimeError(f"the VRM add-on would not enable: {error}") from error

    if addon_utils.enable("io_scene_vrm", default_set=True, handle_error=failed) is None:
        raise RuntimeError("the VRM add-on would not enable")
    bpy.ops.wm.read_homefile(use_empty=True)


# --- Blender data ----------------------------------------------------------

def blender_xyz(p):
    """glTF (y up, +z forward) to Blender (z up, -y forward)."""
    return (p[0], -p[2], p[1])


def linear(hex_colour):
    """An sRGB hex colour as linear RGB, as Blender's colour values are."""
    out = []
    for i in (1, 3, 5):
        c = int(hex_colour[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def snake(name):
    return "".join("_" + c.lower() if c.isupper() else c for c in name)


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_armature(bones, omit):
    data = bpy.data.armatures.new("Armature")
    arm = link(bpy.data.objects.new("Armature", data))
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for b in bones:
        eb = data.edit_bones.new(b["name"])
        eb.head, eb.tail, eb.roll = blender_xyz(b["head"]), blender_xyz(b["tail"]), 0.0
    for b in bones:
        if b["parent"]:
            data.edit_bones[b["name"]].parent = data.edit_bones[b["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")

    for helper, source, share in fritz_rig.helpers():
        c = arm.pose.bones[helper].constraints.new("COPY_ROTATION")
        c.target, c.subtarget = arm, source
        c.mix_mode, c.owner_space, c.target_space = "ADD", "LOCAL", "LOCAL"
        c.use_x = c.use_y = c.use_z = True
        c.influence = share

    ext = data.vrm_addon_extension
    ext.spec_version = "1.0"
    # Unsaid, the add-on takes it for one of its first version's, and turns
    # where he looks from into that version's axes as it exports him.
    ext.addon_version = tuple(int(n) for n in ADDON.split("."))
    humanoid = ext.vrm1.humanoid
    humanoid.human_bones.initial_automatic_bone_assignment = False
    for b in bones:
        if b["humanoid"] and b["name"] != omit:
            getattr(humanoid.human_bones, snake(b["name"])).node.bone_name = b["name"]
    humanoid.pose = "restPositionPose"
    return arm


def mtoon(name, base, shade, glow=0.0):
    """An MToon material, without an outline, its colours linear. Its glow is
    set every time, and so is the glow's strength: the add-on's default
    emissive is white, which would light up anything left at it, but at
    Blender's default strength, 0, which would leave even his glyphs dark."""
    m = bpy.data.materials.new(name)
    mt = m.vrm_addon_extension.mtoon1
    mt.enabled = True
    mt.pbr_metallic_roughness.base_color_factor = (*base, 1.0)
    mt.emissive_factor = (glow, glow, glow)
    mt.extensions.khr_materials_emissive_strength.emissive_strength = 1.0
    mt.extensions.vrmc_materials_mtoon.shade_color_factor = shade
    mt.extensions.vrmc_materials_mtoon.outline_width_mode = "none"
    return m


def swatches(palette):
    """His colours, his colours in shade, and how much of its width each
    garment's outline has, as three pictures in the file."""
    return [painted(palette, name, pixels) for name, pixels in (
        ("Colours", fritz_palette.picture(palette, False)), ("Shades", fritz_palette.picture(palette, True)),
        ("Outlines", fritz_palette.widths(palette)))]


def painted(palette, name, pixels):
    img = bpy.data.images.new(name, palette["size"], palette["size"], alpha=False)
    img.pixels.foreach_set([c / 255 for r, g, b in pixels for c in (r, g, b, 255)])
    img.pack()
    return img


def dressed(palette):
    """His two materials, drawn with an outline and without. Both take their
    colours from the same pictures. The outline keeps its own colour
    whatever light he stands in, so that the theme's lean on it shows."""
    colours, shades, widths = swatches(palette)
    line, shading, share, made = palette["outline"], palette["shading"], (palette["lit"],) * 3, []
    for name in (fritz_palette.OUTLINED, fritz_palette.PLAIN):
        m = mtoon(name, share, share)
        mt = m.vrm_addon_extension.mtoon1
        mt.double_sided = False             # every part of him is closed
        mt.pbr_metallic_roughness.base_color_texture.index.source = colours
        toon = mt.extensions.vrmc_materials_mtoon
        toon.shade_multiply_texture.index.source = shades
        toon.shading_toony_factor, toon.shading_shift_factor = shading["toony"], shading["shift"]
        if name == fritz_palette.OUTLINED:
            toon.outline_width_mode, toon.outline_width_factor = "worldCoordinates", line["width"]
            toon.outline_width_multiply_texture.index.source = widths
            toon.outline_color_factor, toon.outline_lighting_mix_factor = linear(line["colour"]), 0.0
        made.append(m)
    return made


def skinned(name, arm, verts, faces, weights, materials, uvs, of=None, sharp=(), normals=None):
    """A mesh on his armature, smooth but for its sharp edges. uvs are its
    vertices', or with `of`, which material each face has, its faces'.
    normals has those of the vertices that don't take Blender's own."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([blender_xyz(v) for v in verts], [], faces, shade_flat=False)
    if sharp:
        for e in mesh.edges:
            e.use_edge_sharp = tuple(sorted(e.vertices)) in sharp
    layer = mesh.uv_layers.new(name="UVMap")
    for n, polygon in enumerate(mesh.polygons):
        for loop in polygon.loop_indices:
            layer.data[loop].uv = uvs[mesh.loops[loop].vertex_index if of is None else n]
    for m in materials:
        mesh.materials.append(m)
    if of is not None:
        mesh.polygons.foreach_set("material_index", of)
    mesh.update()
    if normals:                             # one of no length keeps Blender's own
        mesh.normals_split_custom_set([blender_xyz(normals.get(loop.vertex_index, (0.0, 0.0, 0.0)))
                                       for loop in mesh.loops])
    obj = link(bpy.data.objects.new(name, mesh))
    obj.parent = arm
    obj.modifiers.new("Armature", "ARMATURE").object = arm
    groups = {}
    for i, w in enumerate(weights):
        for bone, value in w.items():
            groups.setdefault(bone, {}).setdefault(value, []).append(i)
    for bone in sorted(groups):
        vg = obj.vertex_groups.new(name=bone)
        for value in sorted(groups[bone]):
            vg.add(groups[bone][value], value, "REPLACE")
    return obj


def glyph_image(face, layer):
    n = face["texture"]
    grey = fritz_glyphs.texture(face, layer)
    img = bpy.data.images.new(layer["name"], n, n, alpha=False)
    rgba = []
    for g in grey:
        rgba += (g, g, g, 1.0)
    img.pixels.foreach_set(rgba)
    img.pack()
    return img


def faced(arm, table, face, palette):
    """His face: each layer of glyphs on its own piece of the disc, glowing
    over black; what each of his expressions does to them; and where he
    looks from. Returns how many vertices it has."""
    black, made, count = linear(palette["glyphBase"]), {}, 0
    vrm = arm.data.vrm_addon_extension.vrm1
    own = {}
    for name in face["flares"]:             # his own, for a clip to show
        own[name] = vrm.expressions.custom.add()
        own[name].custom_name = name
    expressions = {name: (own.get(name) or getattr(vrm.expressions.preset, snake(name)), changes)
                   for name, changes in {**face["expressions"], **face["flares"]}.items()}
    for layer in face["layers"]:
        glyph = made[layer["name"]] = mtoon(layer["name"], black, black, layer["glow"])
        mt = glyph.vrm_addon_extension.mtoon1
        mt.emissive_texture.index.source = glyph_image(face, layer)
        # On the desk his face is a tenth of its picture's size, or less: read
        # without its smaller copies, its marks would flicker as they turn.
        mt.emissive_texture.index.sampler.min_filter = "LINEAR_MIPMAP_LINEAR"
        mt.extensions.vrmc_materials_mtoon.uv_animation_rotation_speed_factor = fritz_glyphs.turn_speed(layer)
        verts, faces, uvs = fritz_rig.disc(table, face, layer)
        obj = skinned(layer["name"], arm, verts, faces, [{"head": 1.0}] * len(verts), [glyph], uvs)
        count += len(verts)
        for name, (expression, changes) in expressions.items():
            change = changes.get(layer["name"], {})
            if not fritz_rig.lays_out(change):
                continue
            if obj.data.shape_keys is None:
                obj.shape_key_add(name="Basis", from_mix=False)
            key = obj.shape_key_add(name=name, from_mix=False)
            for point, v in zip(key.data, fritz_rig.disc(table, face, layer, change)[0], strict=True):
                point.co = blender_xyz(v)
            bind = expression.morph_target_binds.add()
            bind.node.mesh_object_name, bind.index, bind.weight = obj.name, key.name, 1.0

    for expression, changes in expressions.values():
        for layer, change in changes.items():
            if "size" in change or "move" in change:
                bind = expression.texture_transform_binds.add()
                bind.material = made[layer]
                bind.scale, bind.offset = fritz_glyphs.shift(change)
            if "glow" in change:
                bind = expression.material_color_binds.add()
                bind.material, bind.type = made[layer], "emissionColor"
                bind.target_value = (*(change["glow"],) * 3, 1.0)

    look = vrm.look_at
    own = arm.data.bones["head"].matrix_local.inverted()
    look.offset_from_head_bone = own @ Vector(blender_xyz(fritz_rig.face_plane(table)[0]))
    look.type = "expression"
    for way, most in (("horizontal_inner", "yaw"), ("horizontal_outer", "yaw"), ("vertical_down", "pitch"), ("vertical_up", "pitch")):
        reach = getattr(look, f"range_map_{way}")
        reach.input_max_value, reach.output_scale = face["look"][most], 1.0
    return count


def ghostly(g):
    """The material of his second hands: dark and see-through, with a faint
    glow of its own and a brighter one round its edges, both grey, for the
    desk to light in the theme's accent. Only its nearest side shows, from
    the front: its faces are drawn in the order fritz_props.py has them."""
    material = mtoon(fritz_props.GHOST, (0.0,) * 3, (0.0,) * 3, g["glow"])
    mt = material.vrm_addon_extension.mtoon1
    mt.pbr_metallic_roughness.base_color_factor = (0.0, 0.0, 0.0, g["alpha"])
    mt.alpha_mode, mt.double_sided = "BLEND", False
    toon = mt.extensions.vrmc_materials_mtoon
    toon.transparent_with_z_write = True
    toon.parametric_rim_color_factor = (g["rim"],) * 3
    toon.parametric_rim_fresnel_power_factor, toon.parametric_rim_lift_factor = g["fresnel"], 0.0
    toon.rim_lighting_mix_factor = 0.0
    return material


def equipped(arm, props, face, palette, table, garments):
    """What he works with, each a mesh of its own with a custom expression for
    each of its morphs. One material for all of it but his second hands,
    without an outline, which would leave a speck where it hides. Its colours
    are the same in light and in shade, since its normals are those of a
    point. Returns how many vertices it has."""
    share, count = (palette["lit"],) * 3, 0
    material = mtoon(fritz_props.NAME, share, share, 1.0)
    mt = material.vrm_addon_extension.mtoon1
    mt.double_sided = False
    colours, glows = (painted(props["colours"], name, pixels)
                      for name, pixels in zip(("Props", "PropsGlow"), fritz_palette.lit(props["colours"]), strict=True))
    mt.pbr_metallic_roughness.base_color_texture.index.source = colours
    mt.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source = colours
    mt.emissive_texture.index.source = glows
    ghost = ghostly(props["hands"]["ghost"])
    for prop in fritz_props.props(props, face, table, garments):
        solid = prop.material == fritz_props.NAME
        obj = skinned(prop.name, arm, prop.verts, prop.faces, [{prop.bone: 1.0}] * len(prop.verts), [material if solid else ghost],
                      [fritz_palette.middle(props["colours"], tag) if solid else (0.5, 0.5) for tag in prop.tags], of=[0] * len(prop.faces))
        obj.shape_key_add(name="Basis", from_mix=False)
        for name, moved in prop.morphs.items():
            key = obj.shape_key_add(name=name, from_mix=False)
            for point, v in zip(key.data, moved, strict=True):
                point.co = blender_xyz(v)
            expression = arm.data.vrm_addon_extension.vrm1.expressions.custom.add()
            expression.custom_name = name
            bind = expression.morph_target_binds.add()
            bind.node.mesh_object_name, bind.index, bind.weight = obj.name, key.name, 1.0
        count += len(prop.verts)
    return count


def sprung(arm, table, springs):
    """What swings on him: VRM spring bones, the capsules they meet, and how
    far each may turn."""
    ext = arm.data.vrm_addon_extension.spring_bone1
    ext.initial_automatic_spring_bone_assignment = False        # none but these
    groups = {}
    for c in fritz_springs.colliders(table, springs):
        made = ext.add_collider(bpy.context, arm)
        made.node.bone_name, made.shape_type = c["bone"], "Capsule"
        own, capsule = arm.data.bones[c["bone"]].matrix_local.inverted(), made.shape.capsule
        capsule.offset, capsule.tail = (own @ Vector(blender_xyz(c[end])) for end in ("from", "to"))
        capsule.radius = c["radius"]
        if c["group"] not in groups:
            groups[c["group"]] = ext.add_collider_group()
            groups[c["group"]].vrm_name = c["group"]
        groups[c["group"]].add_collider().collider_uuid = made.uuid
    for chain in fritz_springs.chains(springs):
        spring = ext.add_spring()
        spring.vrm_name = chain["name"]
        for j in chain["joints"]:
            joint = spring.joints.add()
            joint.node.bone_name = j["bone"]
            joint.hit_radius, joint.stiffness, joint.drag_force = j["radius"], j["stiffness"], j["drag"]
            joint.gravity_power, joint.gravity_dir = j["gravity"], blender_xyz((0.0, -1.0, 0.0))
            limit, asked = joint.vrmc_spring_bone_limit, j["limit"]
            limit.limit_type, limit.rotation = "SPHERICAL", asked["rotation"]
            limit.spherical_pitch, limit.spherical_yaw = asked["pitch"], asked["yaw"]
        spring.joints.add().node.bone_name = chain["end"]
        for group in chain["against"]:
            spring.collider_groups.add().collider_group_uuid = groups[group].uuid


def build(table, garments, face, palette, springs, props, meta, omit):
    arm = make_armature(fritz_body.bones(table, garments), omit)
    sprung(arm, table, springs)

    him, _ = fritz_body.figure(table, garments)
    crisp = fritz_palette.crisp(palette, him)
    skinned("Body", arm, him.verts, him.faces, him.weights, dressed(palette),
            [fritz_palette.middle(palette, tag) for tag in him.tags],
            of=[fritz_palette.material(palette, tag) for tag in him.tags], sharp=crisp,
            normals=fritz_mesh.leaning(him, [e for e in him.sharp if e not in crisp]))

    others = faced(arm, table, face, palette) + equipped(arm, props, face, palette, table, garments)

    m = arm.data.vrm_addon_extension.vrm1.meta
    m.vrm_name, m.version, m.copyright_information = meta["name"], meta["version"], meta["copyright"]
    for author in meta["authors"]:
        m.authors.add().value = author
    m.avatar_permission = meta["avatarPermission"]
    m.commercial_usage = meta["commercialUsage"]
    m.credit_notation = meta["creditNotation"]
    m.allow_redistribution = meta["allowRedistribution"]
    m.modification = meta["modification"]
    print(f"Built: {len(him.verts) + others} vertices, {len(arm.data.bones)} bones.", flush=True)
    return arm


# --- checks and export --------------------------------------------------------

class Heard(logging.Handler):
    """What the add-on says while validating and exporting. The validator
    logs each fatal finding as "  - <message>", among a good deal of
    bone-search chatter; the findings are kept for the error raised.

    The add-on adds no handler of its own: its warnings reach stderr through
    logging's last resort, which stops once any handler is attached. So
    while this one listens it prints them itself, unless something else
    already would (echo)."""

    MARK = "]   - "

    def __init__(self, echo):
        super().__init__(logging.WARNING)
        self.echo = echo
        self.findings = []

    def emit(self, record):
        line = record.getMessage()
        if self.echo:
            print(line, file=sys.stderr, flush=True)
        if self.MARK in line:
            self.findings.append(line.split(self.MARK, 1)[1])


def finished(result, what, heard=None):
    if result != {"FINISHED"}:
        said = ("\n".join(f"- {f}" for f in heard.findings) if heard and heard.findings
                else "(no findings logged: see the add-on's lines above)")
        raise RuntimeError(f"{what} returned {sorted(result)}:\n{said}")


def export(arm, out):
    logger = logging.getLogger("io_scene_vrm")
    heard = Heard(echo=not logger.hasHandlers())
    logger.addHandler(heard)
    try:
        finished(bpy.ops.vrm.model_validate(show_successful_message=False, armature_object_name=arm.name),
                 "vrm.model_validate", heard)
        finished(bpy.ops.export_scene.vrm(filepath=str(out), armature_object_name=arm.name),
                 "export_scene.vrm", heard)
    finally:
        logger.removeHandler(heard)
    data = out.read_bytes()
    if data[:4] != b"glTF":
        raise RuntimeError(f"{out} is not a binary glTF")
    return data


def images(glb):
    """Each embedded image's bytes, in order. vrm_diff compares the glTF
    JSON and the accessors, not image data, so --check compares these too."""
    if glb[:4] != b"glTF":
        raise RuntimeError("not a binary glTF")
    length, kind = struct.unpack_from("<II", glb, 12)
    if kind != 0x4E4F534A:
        raise RuntimeError("a binary glTF's first chunk must be its JSON")
    doc = json.loads(glb[20:20 + length])
    at = 20 + length
    binary = b""
    if at + 8 <= len(glb):
        size, kind = struct.unpack_from("<II", glb, at)
        if kind == 0x004E4942:
            binary = glb[at + 8:at + 8 + size]
    out = []
    for image in doc.get("images", []):
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        out.append(binary[start:start + view["byteLength"]])
    return out


def same_images(old, new):
    """A list of how the two files' images differ, empty when they match."""
    a, b = images(old), images(new)
    if len(a) != len(b):
        return [f"{len(a)} images, now {len(b)}"]
    return [f"image {i} differs ({len(x)} bytes, now {len(y)})" for i, (x, y) in enumerate(zip(a, b)) if x != y]


def main(argv):
    args = arguments(argv)
    pinned(args.addon_dir)
    table, garments, face, palette, springs, props, meta = (fritz_rig.load(f"{name}.json") for name in DESIGN)
    if args.omit_bone is not None:
        humanoid = [b["name"] for b in fritz_body.bones(table, garments) if b["humanoid"]]
        if args.omit_bone not in humanoid:
            raise RuntimeError(f"--omit-bone {args.omit_bone}: no humanoid bone of that name "
                               f"(they are {', '.join(humanoid)})")
    enable_addon(args.addon_dir)
    arm = build(table, garments, face, palette, springs, props, meta, args.omit_bone)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend), check_existing=False)
    if args.fail:
        raise RuntimeError("stopped before exporting, as asked (--fail)")
    if args.out:
        data = export(arm, args.out)
        print(f"Wrote {args.out} ({len(data)} bytes).", flush=True)
        return
    from io_scene_vrm.importer.vrm_diff import vrm_diff
    with tempfile.TemporaryDirectory() as tmp:
        data = export(arm, Path(tmp) / "fritz.vrm")
    old = args.check.read_bytes()
    differences = vrm_diff(old, data, TOLERANCE) + same_images(old, data)
    if differences:
        raise RuntimeError(f"the build differs from {args.check}:\n" + "\n".join(differences[:40]))
    print(f"Same as {args.check}, within {TOLERANCE}, and its images byte for byte.", flush=True)


if __name__ == "__main__":     # as Blender's --python runs it; tests import it
    main(sys.argv)
