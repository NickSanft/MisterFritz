"""What ffmpeg has written of a film, read as it writes it.

A file of its is a *fragmented MP4*: first what a player has to know of it (the
head), then the film in fragments, each whole in itself and saying when it
begins. Boxes in boxes, each with its length first (ISO/IEC 14496-12).
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Iterator, NamedTuple


class Fragment(NamedTuple):
    start: float        # seconds: when its first picture or sound is due
    end: float
    at: int             # where in the file, and how much
    size: int


class NotAFilm(ValueError):
    """Not what ffmpeg writes."""


def _boxes(b: bytes, at: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    while at + 8 <= end:
        size, kind = struct.unpack_from(">I4s", b, at)
        head = 8
        if size == 1:
            size, head = struct.unpack_from(">Q", b, at + 8)[0], 16
        if size < head or at + size > end:
            raise NotAFilm("a box longer than what it is in")
        yield kind, at + head, at + size
        at += size


def _find(b: bytes, *path: bytes, at: int = 0, end: int | None = None) -> tuple[int, int]:
    end = len(b) if end is None else end
    for kind, start, stop in _boxes(b, at, end):
        if kind == path[0]:
            return (start, stop) if len(path) == 1 else _find(b, *path[1:], at=start, end=stop)
    raise NotAFilm(f"no {path[0].decode()} in it")


def _scale(moov: bytes) -> int:
    """How many of the file's own ticks are a second."""
    at, _ = _find(moov, b"moov", b"trak", b"mdia", b"mdhd")
    return struct.unpack_from(">I", moov, at + (20 if moov[at] else 12))[0]


def _times(moof: bytes) -> tuple[int, int]:
    """When a fragment's first sample is due, and when its last ends."""
    traf = _find(moof, b"moof", b"traf")
    head, _ = _find(moof, b"tfhd", at=traf[0], end=traf[1])
    flags, usual, at = struct.unpack_from(">I", moof, head)[0], 0, head + 8
    at += (8 if flags & 0x1 else 0) + (4 if flags & 0x2 else 0)
    if flags & 0x8:
        usual = struct.unpack_from(">I", moof, at)[0]
    when, _ = _find(moof, b"tfdt", at=traf[0], end=traf[1])
    now = struct.unpack_from(">Q" if moof[when] else ">I", moof, when + 4)[0]
    first = None
    for kind, at, _ in _boxes(moof, *traf):
        if kind != b"trun":
            continue
        flags, count = struct.unpack_from(">II", moof, at)
        at += 8 + (4 if flags & 0x1 else 0) + (4 if flags & 0x4 else 0)
        each = sum(4 for one in (0x100, 0x200, 0x400, 0x800) if flags & one)
        if first is None and count:
            # Pictures aren't kept in the order they are shown.
            late = at + each - 4
            first = now + (struct.unpack_from(">i", moof, late)[0] if flags & 0x800 else 0)
        now += sum(struct.unpack_from(">I", moof, at + n * each)[0] for n in range(count)) if flags & 0x100 else count * usual
    if first is None:
        raise NotAFilm("a fragment with nothing in it")
    return first, now


class Growing:
    """A file that is still being written: what is whole of it so far."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._file = None
        self._at = 0
        self._scale = 0
        self._begun: tuple[int, float, float] | None = None     # a fragment whose film isn't all there
        self.head: bytes | None = None
        self.size = 0                                   # as it was at the last look

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def more(self) -> Iterator[Fragment]:
        """The fragments that have become whole since the last look."""
        if self._file is None:
            try:
                self._file = open(self._path, "rb", buffering=0)
            except FileNotFoundError:
                return
        self.size = there = os.fstat(self._file.fileno()).st_size
        while self._at + 8 <= there:
            self._file.seek(self._at)
            start = self._file.read(16)
            size, kind = struct.unpack_from(">I4s", start)
            if size == 1:
                if len(start) < 16:
                    return
                size = struct.unpack_from(">Q", start, 8)[0]
            if size < 8:
                raise NotAFilm("a box shorter than its own length")
            if self._at + size > there:
                return
            if kind == b"moov":
                self._file.seek(0)
                self.head = self._file.read(self._at + size)
                self._scale = _scale(self.head)
            elif kind == b"moof":
                self._file.seek(self._at)
                first, end = _times(self._file.read(size))
                self._begun = self._at, first / self._scale, end / self._scale
            elif kind == b"mdat" and self._begun is not None:
                at, first, end = self._begun
                self._begun = None
                yield Fragment(first, end, at, self._at + size - at)
            self._at += size


# ── What a player asks before it takes any of it ───────────────────────────


def picture(head: bytes) -> tuple[str, int, int]:
    """Its codec as a browser is asked for it, and its size."""
    at, end = _find(head, b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd")
    kind, start, stop = next(_boxes(head, at + 8, end), (b"", 0, 0))
    if kind not in _CODECS:
        raise NotAFilm("a picture of an odd kind")
    width, height = struct.unpack_from(">HH", head, start + 24)
    box, read = _CODECS[kind]
    at, _ = _find(head, box, at=start + 78, end=stop)
    return read(kind.decode(), head[at:]), width, height


def _avc(kind: str, b: bytes) -> str:
    return f"{kind}.{b[1:4].hex().upper()}"


def _hevc(kind: str, b: bytes) -> str:
    fits = int(f"{int.from_bytes(b[2:6]):032b}"[::-1], 2)
    more = b[6:12].rstrip(b"\0")
    return ".".join([kind, f"{('', 'A', 'B', 'C')[b[1] >> 6]}{b[1] & 31}", f"{fits:X}",
                     f"{'H' if b[1] & 32 else 'L'}{b[12]}", *(f"{one:X}" for one in more)])


def _av1(kind: str, b: bytes) -> str:
    profile, level, tier = b[1] >> 5, b[1] & 31, b[2] >> 7
    bits = 8 if not b[2] & 64 else 12 if profile == 2 and b[2] & 32 else 10
    return f"{kind}.{profile}.{level:02}{'H' if tier else 'M'}.{bits:02}"


def _vp9(kind: str, b: bytes) -> str:
    return f"{kind}.{b[4]:02}.{b[5]:02}.{b[6] >> 4:02}"


_CODECS = {b"avc1": (b"avcC", _avc), b"hvc1": (b"hvcC", _hevc), b"av01": (b"av1C", _av1), b"vp09": (b"vpcC", _vp9)}
