# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""Flat colours by garment, as small pictures of swatches (plan 18, The
look): one of each garment's own colour, one of its colour in shade, and one
of how much of its width its outline has. Every face of a garment samples
the middle of its swatch, so a whole figure of a dozen colours takes two
materials: one drawn with an outline, and one for what is drawn without.

Generic: which garment has which colour comes from the palette it is given
(desktop/model/design/palette.json, all rights reserved). Needs no Blender.
"""

OUTLINED, PLAIN = "Cloth", "Trim"       # his two materials, in their order


def rgb(hex_colour):
    """An sRGB hex colour as three bytes."""
    return tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))


def _cell(palette, tag):
    """A garment's swatch, as (column, row) from the pictures' lower left."""
    n, side = list(palette["swatches"]).index(tag), palette["side"]
    if n >= side * side:
        raise ValueError(f"{side} x {side} swatches have no room for {tag}")
    return n % side, n // side


def middle(palette, tag):
    """Where a garment's faces sample the pictures: (u, v), v up."""
    column, row = _cell(palette, tag)
    return (column + 0.5) / palette["side"], (row + 0.5) / palette["side"]


def picture(palette, shade):
    """The swatches as size x size pixels of (r, g, b) bytes, rows from the
    bottom (as Blender's image pixels run): the garments' colours, or theirs
    in shade. A cell nobody has is black."""
    return _painted(palette, {tag: rgb(pair[1 if shade else 0]) for tag, pair in palette["swatches"].items()})


def widths(palette):
    """The share of its width each garment's outline has, as a picture laid
    out the same way: all of it, unless the palette's outline says less."""
    share = palette["outline"]["share"]
    return _painted(palette, {tag: (round(255 * share.get(tag, 1.0)),) * 3 for tag in palette["swatches"]})


def lit(colours):
    """What he works with, in pictures of its own laid out the same way: each
    part's colour, and the grey of its glow."""
    both = colours["swatches"].items()
    return (_painted(colours, {tag: rgb(colour) for tag, (colour, _) in both}),
            _painted(colours, {tag: (round(255 * glow),) * 3 for tag, (_, glow) in both}))


def _painted(palette, by_tag):
    size, side = palette["size"], palette["side"]
    colours = {_cell(palette, tag): colour for tag, colour in by_tag.items()}
    return [colours.get((x * side // size, y * side // size), (0, 0, 0)) for y in range(size) for x in range(size)]


def crisp(palette, mesh):
    """Which of a mesh's sharp edges stay sharp: those with nothing outlined
    beside them. An outline is the same mesh pushed out along its normals,
    and a sharp edge has two, so the line would tear open there."""
    outlined = {}
    for face, tag in zip(mesh.faces, mesh.tags):
        if not material(palette, tag):
            for a, b in zip(face, (*face[1:], face[0])):
                outlined[(min(a, b), max(a, b))] = True
    return {e: True for e in mesh.sharp if e not in outlined}


def material(palette, tag):
    """Which of his two materials a garment is drawn with: 0 or 1."""
    return 1 if tag in palette["plain"] else 0
