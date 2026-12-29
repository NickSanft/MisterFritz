"""What the cinema can offer of a title (plans/29-plex-watch-together.md, C19).

Plex says what a file is made of (`plex_client.File`), and from that alone this
settles what is cut from it before anybody comes:

- **the original:** the picture as it is, bit for bit, where a browser can take
  it at all;
- **one or two made rungs,** for whoever can't, or whose line is thin. Never
  larger than the film is, and none that the original is as good as;
- **the sound** of every track a browser can be given, and the subtitles that
  are text;
- **the disk** all that wants for the evening.

`asked()` is what the cinema is told of it (`cinema/order.py` reads it): numbers
and the tracks' names. Neither the film's name nor its place is among it.
Nothing here asks anybody anything.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from plex_client import File, Title, Track

# The pictures a browser can be sent as they are: every one takes H.264, and
# the others where the device has the means. How many bits a colour, at most.
_AS_IT_IS = {"h264": 8, "hevc": 10, "av1": 10, "vp9": 10}
_TEXT = frozenset({"srt", "subrip", "ass", "ssa", "mov_text", "webvtt", "vtt", "text"})
# The made rungs, by what they fit into. The first is for whoever can't be
# shown the original, the second for a thin line.
_LARGE, _SMALL = (1920, 1080), (1280, 720)
# An original every browser plays, no wider than this, is as good as a made
# 1080p, and is sent in its place.
_MODEST_KBPS = 12_000
_WIDE_KBPS, _TWO_KBPS = 384, 192     # a sound track as it is and in stereo
_MOST_SOUNDS, _MOST_WORDS = 6, 40    # cinema/order.py takes no more


class NotOffered(Exception):
    """The cinema can't show this title, and why: words for its owner."""


@dataclass(frozen=True)
class Rung:
    name: str           # the cinema's word: "original", "large" or "small"
    label: str          # "original", "1080p", "720p"
    width: int = 0      # a made one fits into this
    height: int = 0
    kbps: int = 0


@dataclass(frozen=True)
class Offer:
    path: str = field(repr=False)       # checked by nobody yet: see `within`
    size: int
    seconds: float
    picture: Track
    rungs: tuple[Rung, ...]
    sounds: tuple[Track, ...]
    words: tuple[Track, ...]            # subtitles
    needs: int                          # bytes of disk, while it is there
    why: tuple[str, ...] = ()           # what isn't offered, a sentence each

    @property
    def original(self) -> bool:
        return self.rungs[0].name == "original"

    def asked(self) -> dict:
        """As the cinema is told."""
        return {
            "size": self.size, "lasts": self.seconds, "needs": self.needs,
            "picture": {"track": self.picture.index, "codec": self.picture.codec, "original": self.original,
                        "bright": self.picture.bright, "plain": not (self.picture.interlaced or self.picture.stretched)},
            "made": [{"name": r.name, "width": r.width, "height": r.height, "kbps": r.kbps} for r in self.rungs if r.kbps],
            "sounds": [{"track": t.index, "channels": t.channels or 2, "name": _name(t), "language": t.tag} for t in self.sounds],
            "words": [{"track": t.index, "name": _name(t), "language": t.tag, "forced": t.forced} for t in self.words],
        }


def _name(track: Track) -> str:
    return track.label or track.language or f"Track {track.index}"


def _not_as_it_is(picture: Track) -> str:
    """Why the picture isn't sent untouched; empty where it is."""
    bits = _AS_IT_IS.get(picture.codec)
    if bits is None:
        return f"No browser plays its picture ({picture.codec or 'of a kind Plex does not name'})."
    if picture.interlaced:
        return "Its picture is interlaced, as a television took it, and a browser wants whole ones."
    if (picture.depth or 8) > bits or picture.chroma not in ("", "4:2:0"):
        return "No browser plays colours stored so finely."
    return ""


def _fitted(picture: Track, into: tuple[int, int]) -> tuple[int, int]:
    """Its size once it fits, never larger than it is."""
    width, height = picture.width or into[0], picture.height or into[1]
    by = min(1.0, into[0] / width, into[1] / height)
    return round(width * by), round(height * by)


def _made(picture: Track, name: str, into: tuple[int, int]) -> Rung:
    width, height = _fitted(picture, into)
    if width > 1280 or height > 720:
        label, kbps = "1080p", 8000
    elif width > 1024 or height > 576:
        label, kbps = "720p", 3000 if name == "small" else 5000
    else:
        label, kbps = f"{height}p", 3000
    return Rung(name, label, *into, kbps)


def _rungs(picture: Track, file: File, original: bool) -> tuple[Rung, ...]:
    kbps = picture.kbps or file.kbps or _MODEST_KBPS + 1
    rungs = [Rung("original", "original")] if original else []
    everybody = original and picture.codec == "h264" and _fitted(picture, _LARGE) == (picture.width, picture.height)
    large, small = _made(picture, "large", _LARGE), _made(picture, "small", _SMALL)
    if not everybody or kbps > _MODEST_KBPS:
        rungs.append(large)
    # For a thin line, and only if it asks for much less than what there is.
    if (large.kbps if rungs[-1] is large else kbps) > 1.5 * small.kbps:
        rungs.append(small)
    return tuple(rungs)


def _of(file: File) -> Offer:
    if file.parts > 1:
        raise NotOffered("It lies in several files, one after the other, and the cinema takes one.")
    pictures = [t for t in file.tracks if t.kind == "picture" and t.index is not None]
    if not pictures or not file.path or not file.size or not file.seconds:
        raise NotOffered("Plex doesn't say what its file is made of: it hasn't looked into it yet, or can't.")
    picture, why = pictures[0], []
    if picture.dolby_only:
        # Its colours are Dolby's own, and ffmpeg takes them for ordinary ones.
        raise NotOffered("Its picture is in Dolby Vision alone: hardly a browser shows it, and made into another it would be green and purple.")
    if not_so := _not_as_it_is(picture):
        why.append(f"{not_so} So the original isn't offered.")
    rungs = _rungs(picture, file, not not_so)

    sounds = [t for t in file.tracks if t.kind == "sound" and t.index is not None]
    # The one Plex would play first, then as they lie in the file.
    sounds.sort(key=lambda t: not t.chosen)
    if len(sounds) > _MOST_SOUNDS:
        why.append(f"It has {len(sounds)} sound tracks, and {_MOST_SOUNDS} are offered.")
    if not sounds:
        why.append("It has no sound.")
    subtitles = [t for t in file.tracks if t.kind == "subtitle"]
    words = [t for t in subtitles if t.index is not None and t.codec in _TEXT]
    if drawn := sum(t.index is not None and t.codec not in _TEXT for t in subtitles):
        why.append(f"{drawn} of its subtitles are pictures, as on discs, which a browser doesn't show.")
    if beside := sum(t.index is None for t in subtitles):
        why.append(f"{beside} of its subtitles lie beside the film and not in it. Those aren't offered yet.")

    kbps = sum(r.kbps for r in rungs) + sum(_TWO_KBPS + (_WIDE_KBPS if (t.channels or 2) > 2 else 0) for t in sounds[:_MOST_SOUNDS])
    # A twentieth more: what the pieces themselves take, and an encoder's whims.
    needs = int(kbps * 1000 / 8 * file.seconds * 1.05) + (file.size if not not_so else 0)
    return Offer(path=file.path, size=file.size, seconds=file.seconds, picture=picture, rungs=rungs,
                 sounds=tuple(sounds[:_MOST_SOUNDS]), words=tuple(words[:_MOST_WORDS]), needs=needs, why=tuple(why))


def offer(of: Title) -> Offer:
    """What the cinema can offer of `of`, which plex_client.title() gave in
    full. Of several versions, the one with the best picture."""
    if of.kind not in ("film", "episode"):
        raise NotOffered("Only a film or a single episode can be shown.")
    offers, refused = [], NotOffered("Plex has no file of it.")
    for file in of.files:
        try:
            offers.append(_of(file))
        except NotOffered as e:
            refused = e
    if not offers:
        raise refused
    return max(offers, key=lambda o: (o.original, (o.picture.width or 0) * (o.picture.height or 0), o.size))


def within(path: str, folders: list[str]) -> str:
    """`path` as Windows itself has it, if it is a file inside one of
    `folders`, Plex's libraries' own. A film may be handed to the cinema only
    from there, whatever Plex says of where it is."""
    real = os.path.realpath(path)
    for folder in folders:
        top = os.path.normcase(os.path.realpath(folder)).rstrip(os.sep) + os.sep
        if folder and os.path.normcase(real).startswith(top):
            if os.path.isfile(real):
                return real
            raise NotOffered("Its file isn't there just now.")
    raise NotOffered("Its file isn't in a folder of Plex's libraries.")
