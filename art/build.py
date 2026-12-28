"""Every picture of the art kit, drawn from data (plan 28, F38):

    python art/build.py            draw them all where they belong
    python art/build.py --check    say which would come out otherwise
    python art/build.py --only icon

With numpy and Pillow alone, which he needs anyway. The marks have one source
each: his face's are in desktop/model/design/face.json, the desk's sigils in
desktop/src/divora/sigils/Sigil.tsx, and the rest in art/design/marks.json.
He himself is drawn from the model the desk wears (him.py). The cards of his
oracle are in arcana.py.
tests/test_art.py draws them all again and compares, so a mark that changes
there needs this run once more.

Not shipped: what it draws is.
"""
import argparse
import functools
import io
import json
import math
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

import arcana
import banner
import cover
import ink
import numpy as np
import sigils
from marks import FACE, OURS, ROOT, SIX, whole
from PIL import Image

ICONS = ROOT / "desktop" / "src-tauri" / "icons"
DISCORD = ROOT / "discord_art"
NUMBERS = DISCORD / "seals.json"

WHITE = "#ffffff"
BRAND = ((0.0, "#4f46e5"), (0.42, "#7c5cf6"), (1.0, "#db2777"))      # tokens.css, --grad
BRAND_DEGREES = 120

# How far two drawings of one picture may be apart, of 255, and how many of its
# pixels may be further: machines round otherwise, and where two of his folds
# meet that may be the one or the other.
NEAR, STRAY = 2, 1e-4


def _six(x, y, far, tall, width):
    """His six marks round (x, y), that far from it and that tall."""
    for n, name in enumerate(SIX):
        turn = 360 / len(SIX) * n
        a = math.radians(turn)
        yield ink.placed(whole(ink.of_face(FACE[name], width)), tall / ink.BOX, x + far * math.sin(a), y - far * math.cos(a), turn)


def _round_him(size, far, tall, width):
    """His six marks round the middle of a picture, by shares of its size."""
    return _six(size / 2, size / 2, size * far, size * tall, width)


# --- The app's icon and the tray's --------------------------------------------

ICO_SIZES = (32, 16, 20, 24, 40, 48, 64, 256)       # 32 first: Tauri takes the first for his windows
PNG_SIZES = {"32x32.png": 32, "128x128.png": 128, "128x128@2x.png": 256, "icon.png": 512}
# Windows draws a tray icon at 16 px times the screen's scale, 100% to 300%.
# tray.rs cuts its icons out of the one picture by these.
TRAY_SIZES = (16, 20, 24, 28, 32, 40, 48)
TRAY_STATES = (("", False, False), ("hidden", True, False), ("muted", False, True), ("both", True, True))


def _tie(size, hidden):
    """What the tile carries under 64 px. Under 24 the ring round the tie is
    mush, so there the tie goes alone, its edges near whole pixels."""
    middle = size / 2
    if size >= 24:
        mark = FACE["bow"][:1] if hidden else FACE["bow"]
        return ink.placed(ink.of_face(mark, 2.1), size * 0.8 / ink.BOX, middle, middle)
    if hidden:
        return [{"points": ink.arc(middle, middle, size * 0.31, 0, 360), "width": 1.5, "fill": False, "alpha": 1.0}]
    w, h = round(size * 0.34) - 0.3, round(size * 0.24) - 0.3
    corners = ((0, 0), (-w, -h), (-w, h), (0, 0), (w, h), (w, -h))
    return [{"points": [(middle + x, middle + y) for x, y in corners], "width": 0.6, "fill": True, "alpha": 1.0}]


def tile(size, hidden=False, muted=False):
    """His mark, white on the brand's colours: the tie alone, then in its ring,
    and from 64 px with his six marks round it. `hidden` leaves the tie off;
    `muted` puts a stroke through it."""
    sheet = ink.Sheet(size, 8 if size < 64 else 2)
    colours = ink.gradient(sheet.side, BRAND, BRAND_DEGREES)
    full = [{"points": ink.rounded(0, 0, size, size, size * 0.2), "width": 0, "fill": True, "alpha": 1.0}]
    sheet.draw(full, colours)
    if size >= 64:
        sheet.draw(ink.placed(ink.of_face(FACE["bow"], 2.0), size * 0.5 / ink.BOX, size / 2, size / 2), WHITE)
        for mark in _round_him(size, 0.375, 0.15, 3.4):
            sheet.draw(mark, WHITE)
    else:
        sheet.draw(_tie(size, hidden), WHITE)
    if muted:
        line = {"points": [(size * 0.17, size * 0.83), (size * 0.83, size * 0.17)], "fill": False, "alpha": 1.0}
        sheet.draw([{**line, "width": size * 0.26}], colours)
        sheet.draw([{**line, "width": max(1.6, size * 0.095)}], WHITE)
    return sheet.picture()


def ico():
    """The .ico, by hand: Pillow sorts one by size, whatever it is given."""
    pictures = [_png(tile(size)) for size in ICO_SIZES]
    at = 6 + 16 * len(pictures)
    head = struct.pack("<3H", 0, 1, len(pictures))
    for size, data in zip(ICO_SIZES, pictures):
        head += struct.pack("<4B2H2I", size % 256, size % 256, 0, 0, 1, 32, len(data), at)
        at += len(data)
    return head + b"".join(pictures)


def tray():
    """Every tray icon in one picture: a row to a state, a column to a size."""
    tall = max(TRAY_SIZES)
    out = Image.new("RGBA", (sum(TRAY_SIZES), tall * len(TRAY_STATES)))
    for row, (_, hidden, muted) in enumerate(TRAY_STATES):
        x = 0
        for size in TRAY_SIZES:
            out.paste(tile(size, hidden, muted), (x, row * tall))
            x += size
    return out


# --- What Discord shows -------------------------------------------------------

INK, RIM, LILAC, GOLD, GREEN, RED, DIM = "#120d1f", "#7c5cf6", "#cfc3ff", "#e9b14c", "#34c795", "#f2567a", "#8d7fbe"

# His seals: what each carries, where that is drawn, and in what colour. Gold
# is for what he makes and what is due; red is in the one that says no.
SEALS = {
    "fritz": ("face", "bow", LILAC),
    "halt": ("ours", "halt", LILAC),
    "done": ("sigil", "check", GREEN),
    "refused": ("sigil", "x", RED),
    "caution": ("sigil", "warning", GOLD),
    "library": ("ours", "library", LILAC),
    "abroad": ("ours", "abroad", LILAC),
    "memory": ("face", "key", LILAC),
    "quill": ("ours", "quill", LILAC),
    "eye": ("sigil", "eye", LILAC),
    "conjure": ("ours", "conjure", GOLD),
    "watch": ("ours", "watch", GOLD),
    "bell": ("ours", "bell", GOLD),
    "diary": ("sigil", "calendar", LILAC),
    "note": ("ours", "note", LILAC),
    "letter": ("ours", "letter", LILAC),
    "vote": ("ours", "vote", LILAC),
    "papers": ("sigil", "folder", LILAC),
    "errand": ("face", "gate", LILAC),
    "compass": ("ours", "compass", LILAC),
    "scales": ("ours", "scales", LILAC),
    "trunk": ("ours", "trunk", LILAC),
    "blade": ("ours", "blade", GOLD),
    "laurel": ("ours", "laurel", GOLD),
    "open": ("ours", "open", DIM),
    "dice": ("ours", "dice", GOLD),
    "cards": ("ours", "cards", LILAC),
}
SEAL_SIZE = 128
_LINE = 2.9         # of the 24 a mark is across: under 2 it is gone at the 22 px of a line of text


def seal(name):
    """A dark disc with a violet rim and a mark on it. The disc is what makes
    it legible on Discord's light theme, where a bare violet mark washes out."""
    kind, mark, paint = SEALS[name]
    if kind == "sigil":
        strokes = [{**s, "width": s["width"] and max(_LINE, s["width"])} for s in sigils.read(mark)]
    else:
        strokes = ink.of_face((FACE if kind == "face" else OURS)[mark], _LINE)
    sheet, middle = ink.Sheet(SEAL_SIZE, 4), SEAL_SIZE / 2
    disc = {"points": ink.arc(middle, middle, middle - 0.5, 0, 360), "width": 0, "fill": True, "alpha": 1.0}
    sheet.draw([disc], RIM)
    sheet.draw([{**disc, "points": ink.arc(middle, middle, middle * 0.9, 0, 360)}], INK)
    sheet.draw(ink.placed(strokes, SEAL_SIZE * 0.62 / ink.BOX, middle, middle), paint)
    return sheet.picture()


def avatar(size=1024):
    """His picture for Discord: the ringed tie with his six marks round it, lit
    from behind. Square, as Discord cuts the circle itself."""
    sheet = ink.Sheet(size, 2)
    n = sheet.side
    along = (np.arange(n) + 0.5) / n - 0.5
    far = np.clip(np.hypot(along[None, :], along[:, None]) * 2, 0, 1)[..., None]
    sheet.lay(np.ones((n, n)), ink.colour("#1c1433") * (1 - far) + ink.colour("#07050d") * far)
    marks = [*_round_him(size, 0.385, 0.15, 3.2),
             ink.placed(ink.of_face(FACE["bow"], 2.6), size * 0.36 / ink.BOX, size / 2, size / 2)]
    lit = [{**s, "points": [(x * 2, y * 2) for x, y in s["points"]], "width": s["width"] * 2} for m in marks for s in m]
    # The light is wide and smooth: drawn at an eighth of the size, it is the same.
    small = [{**s, "points": [(x / 16, y / 16) for x, y in s["points"]], "width": s["width"] / 16} for s in lit]
    glow = np.clip(ink.softened(ink.covered(n // 16, small), n / 16 / 45) * 1.3, 0, 1)
    glow = np.asarray(Image.fromarray(glow.astype("float32")).resize((n, n), Image.BICUBIC), float).clip(0, 1)
    sheet.lay(glow, RIM)
    sheet.lay(ink.covered(n, lit), "#c9bbff")
    return sheet.picture().convert("RGB")


@functools.cache
def _sky():
    return banner.sky(list(_six(*banner.MIDDLE, banner.RING, 34, 2.2)))


# --- Drawing them where they belong -------------------------------------------


def _png(picture):
    out = io.BytesIO()
    picture.save(out, "PNG", optimize=True)
    return out.getvalue()


def _webp(picture):
    """Half a PNG's size, and nothing lost of it, what is clear included."""
    out = io.BytesIO()
    picture.save(out, "WEBP", lossless=True, exact=True, quality=100, method=4)
    return out.getvalue()


def pictures():
    """Every file of the kit, and what draws it."""
    yield ICONS / "icon.ico", ico
    for name, size in PNG_SIZES.items():
        yield ICONS / name, lambda size=size: _png(tile(size))
    yield ICONS / "tray.png", lambda: _png(tray())
    yield DISCORD / "avatar.png", lambda: _png(avatar())
    for n in range(banner.EIGHTHS):
        yield DISCORD / "banners" / f"{n}.png", lambda n=n: _png(banner.banner(n, _sky()))
        yield DISCORD / "moons" / f"{n}.webp", lambda n=n: _webp(cover.alone(n))
    yield DISCORD / "cover.webp", lambda: _webp(cover.curtain())
    for name in SEALS:
        yield DISCORD / "seals" / f"{name}.png", lambda name=name: _png(seal(name))
    for name, card in arcana.drawn().items():
        yield DISCORD / "oracle" / f"{name}.webp", lambda card=card: _webp(card())


def drawn(some=None):
    """Each of those files, or of all, with its bytes; four at a time."""
    some = list(pictures() if some is None else some)
    with ThreadPoolExecutor(4) as pool:
        yield from zip((path for path, _ in some), pool.map(lambda one: one[1](), some))


def _read(data):
    """The pictures in a file's bytes: one, or an .ico's in their order."""
    if data[:4] != b"\0\0\1\0":
        return [Image.open(io.BytesIO(data)).convert("RGBA")]
    entries = [struct.unpack_from("<4B2H2I", data, 6 + 16 * n) for n in range(struct.unpack_from("<H", data, 4)[0])]
    return [Image.open(io.BytesIO(data[at:at + long])).convert("RGBA") for *_, long, at in entries]


def same(one, other):
    """Whether two files' pictures are the same to look at. Never their bytes:
    each version of Pillow packs a PNG its own way."""
    ones, others = _read(one), _read(other)
    return [p.size for p in ones] == [p.size for p in others] and all(
        (np.abs(np.asarray(a, int) - np.asarray(b, int)).max(2) > NEAR).mean() <= STRAY for a, b in zip(ones, others))


def _numbers():
    """How many times each of his seals has been drawn. A new drawing goes to
    Discord under a new name, ending in its number (discord_seals.py), as the
    messages already sent point at the old one."""
    return json.loads(NUMBERS.read_text(encoding="utf-8")) if NUMBERS.is_file() else {}


def main(argv=None):
    asked = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    asked.add_argument("--check", action="store_true", help="write nothing; say which would come out otherwise")
    asked.add_argument("--only", help="the files with this in their path")
    asked = asked.parse_args(argv)
    numbers, stale = _numbers(), []
    told_of = [(path, draw) for path, draw in pictures() if (asked.only or "") in path.relative_to(ROOT).as_posix()]
    for path, data in drawn(told_of):
        told, there = path.relative_to(ROOT).as_posix(), path.is_file()
        if there and same(path.read_bytes(), data):
            continue
        stale.append(told)
        if path.parent.name == "seals":
            numbers[path.stem] = numbers.get(path.stem, 0) + 1      # its file gone or not: Discord may have it
        if not asked.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    numbers = {name: numbers.get(name, 1) for name in SEALS}
    if numbers != _numbers() and not asked.check:
        NUMBERS.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(stale) or "all as drawn")
    return bool(stale and asked.check)


if __name__ == "__main__":
    sys.exit(main())
