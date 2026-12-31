"""A film's lists, as a player asks for them (HTTP Live Streaming, RFC 8216):
what there is to choose from, and each choice's pieces.

They are written here and nobody reads ffmpeg's own: on Windows it can't put a
new one in the place of one that somebody is reading.

A rung's list names every piece the film will have as soon as that is known,
cut or not. While the original is still being copied, it isn't, and the list
grows: a player asks for it again until it has an end.
"""
from __future__ import annotations

import math

from . import boxes, cuts
from .film import Film

_START = ["#EXTM3U", "#EXT-X-VERSION:7"]
# A player begins near the end of a list that has none yet, unless told.
_FROM_THE_BEGINNING = "#EXT-X-START:TIME-OFFSET=0"
# How long a piece can be, a growing list says before it knows, and it can't
# take that back. The original's own key pictures are seldom further apart.
_LONGEST = 15
_STEREO, _WIDE = "two", "wide"


def master(film: Film) -> str | None:
    """None until each lane has something to show, or never will."""
    if not all(lane.begun() for lane in film.lanes):
        return None
    order = film.order
    there = {name for lane in film.lanes for rung in lane.rungs if rung.pieces for name in [rung.name]}
    lines = [*_START, "#EXT-X-INDEPENDENT-SEGMENTS", _FROM_THE_BEGINNING]
    groups = []
    for group in (_STEREO, _WIDE):
        tracks = [one for one in order.sounds if f"{group}-{one.track}" in there]
        # One that has only two channels is in both, or nobody could keep it.
        tracks = [one for one in order.sounds if one in tracks or (group == _WIDE and f"{_STEREO}-{one.track}" in there)] if tracks else []
        for n, one in enumerate(tracks):
            wide = f"{_WIDE}-{one.track}" in there and group == _WIDE
            lines.append(f'#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="{group}",NAME="{_named(order.sounds, one)}",{_language(one)}'
                         f'DEFAULT={"NO" if n else "YES"},AUTOSELECT=YES,CHANNELS="{6 if wide else 2}",'
                         f'URI="{_WIDE if wide else _STEREO}-{one.track}.m3u8"')
        if tracks:
            groups.append(group)
    if film.has_words is not False:
        lines += [f'#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="words",NAME="{_named(order.words, one)}",{_language(one)}'
                  f'DEFAULT=NO,AUTOSELECT=NO,FORCED={"YES" if one.forced else "NO"},URI="words-{one.track}.m3u8"' for one in order.words]
    words = ',SUBTITLES="words"' if any("TYPE=SUBTITLES" in line for line in lines) else ""
    for name, kbps in [("original", order.size * 8 / order.lasts / 1000), *((one.name, one.kbps) for one in order.made)]:
        if name not in there:
            continue
        try:
            codec, width, height = boxes.picture(film.rung(name)[1].head)
        except boxes.NotAFilm:                  # no player would know what to make of it, and there are others
            continue
        bright = order.picture.bright.upper() if name == "original" else ""
        sound = _WIDE if _WIDE in groups and name == "original" else _STEREO if _STEREO in groups else ""
        lines += [f'#EXT-X-STREAM-INF:BANDWIDTH={round(kbps * 1500) + 384_000},AVERAGE-BANDWIDTH={round(kbps * 1000) + 192_000},'
                  f'CODECS="{codec}{",mp4a.40.2" if sound else ""}",RESOLUTION={width}x{height},VIDEO-RANGE={bright or "SDR"}'
                  + (f',AUDIO="{sound}"' if sound else "") + words, f"{name}.m3u8"]
    return "\n".join(lines) + "\n"


def _named(all_of_them: tuple, one) -> str:
    """A player tells tracks apart by their names alone."""
    same = [other for other in all_of_them if other.name == one.name]
    return one.name if len(same) == 1 else f"{one.name} ({same.index(one) + 1})"


def _language(one) -> str:
    return f'LANGUAGE="{one.language}",' if one.language else ""


def pieces(film: Film, name: str) -> str | None:
    """A rung's list; None while it has no piece at all. KeyError where there
    is no such rung."""
    lane, rung = film.rung(name)
    with film.lock:
        whole = lane.places.whole
        lasts = [lane.places.lasts(k) for k in range(lane.count())]
        gaps = set(lane.gaps)
    if gaps.issuperset(range(len(lasts))) or rung.head is None:
        return None
    longest = max([*lasts, 0 if film.clocked or lane.lane == "sound" else _LONGEST])
    lines = [*_START, f"#EXT-X-TARGETDURATION:{math.ceil(longest)}", "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:EVENT",
             _FROM_THE_BEGINNING, f'#EXT-X-MAP:URI="{name}/head.mp4"']
    for k, seconds in enumerate(lasts):
        # A place where the film is broken is said to be one. A player moves all
        # that follows a piece that lasts longer than there is of it.
        lines += [f"#EXTINF:{seconds:.6f},", *(["#EXT-X-GAP"] if k in gaps else []), f"{name}/{k}.m4s"]
    return "\n".join([*lines, *(["#EXT-X-ENDLIST"] if whole else [])]) + "\n"


def words(film: Film, track: int) -> str:
    """The one piece that subtitles are."""
    return "\n".join([*_START, f"#EXT-X-TARGETDURATION:{math.ceil(film.order.lasts)}", "#EXT-X-PLAYLIST-TYPE:VOD",
                      f"#EXTINF:{film.order.lasts:.3f},", cuts.words_file(track), "#EXT-X-ENDLIST"]) + "\n"


def on_our_clock(vtt: bytes) -> bytes:
    """Subtitles as ffmpeg wrote them, told when the film begins."""
    _, _, rest = vtt.partition(b"\n")
    return b"WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:%d\n" % (cuts.AHEAD * 90_000) + rest
