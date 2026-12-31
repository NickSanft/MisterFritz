"""What ffmpeg is asked for: a command for each lane of a film's cutting.

A film is cut in up to three lanes, each one ffmpeg at a time: the original and
its subtitles, the sound, and the made rungs. They are cut apart, begin wherever
somebody wants to watch, and have to fit together all the same. What makes that
so (tried with ffmpeg 9.1):

- **One clock.** Every time stamp is the film's own, and `AHEAD` more: the
  first pictures of some films are due before nought. `-copyts` keeps them, and
  no muxer is let shift them.
- **The same places.** The made rungs begin a piece where the original does, at
  the key pictures the film came with (`source`), or by the clock where there is
  no original. The sound's pieces are all of `SOUND_FRAMES` frames.
- **The same head.** What a player has to know first is the same whichever run
  wrote it: nothing of the film's own names or chapters goes in.

The film comes over ffmpeg's input, already open (`fd:`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

from .order import Made, Order


class Way(NamedTuple):
    """One way to cut a lane. If nothing comes of it, the next is tried."""
    # The command, from the piece a run begins with and the file each rung
    # goes to, in the film's own folder.
    run: Callable[[int, dict[str, str]], list[str]]
    rungs: tuple[str, ...]


def words_file(track: int) -> str:
    return f"words-{track}.vtt"


AHEAD = 10.0
RATE = 48_000
SOUND_FRAMES = 280                              # of 1024 samples: 5.97 s
SOUND_S = SOUND_FRAMES * 1024 / RATE
PRIMING = 1024 / RATE                           # an AAC encoder's first frame is before the film
EVERY = 6.0                                     # by the clock
A_HAIR = 0.005                                  # less than any picture's time
# Read before a run's first piece, and not kept. Some recordings can be begun
# anywhere, and be read only from their next key picture on: so it has to begin
# before the one that is wanted, or by the clock before whichever is the last.
TO_THE_KEY, BY_THE_CLOCK = 2.0, 5.0
# What is copied comes to no more than there was, and a little for its boxes.
# A file can be made to say the same bytes over and over.
_WORDS_BYTES = 20_000_000

# However much of a track can't be read, the rest is worth having: what is
# wrong with one mustn't end the run of the others.
_LANE = ["-hide_banner", "-nostdin", "-v", "error", "-y", "-copyts", "-start_at_zero", "-max_error_rate", "1"]
_NOTHING_ELSE = ["-map_metadata", "-1", "-map_chapters", "-1"]
_CARD = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]


def _pieces(flags: str) -> list[str]:
    return [*_NOTHING_ELSE, "-output_ts_offset", f"{AHEAD:g}", "-avoid_negative_ts", "disabled",
            "-movflags", f"{flags}+empty_moov+default_base_moof+frag_discont+negative_cts_offsets+skip_trailer",
            "-flush_packets", "1", "-f", "mp4"]


_PICTURES = ["-video_track_timescale", "90000", *_pieces("+frag_keyframe")]


def _film(at: float, *before: str) -> list[str]:
    """The film from there on; from its very beginning at nought, wherever
    that is."""
    return [*_LANE, *before, *(["-ss", f"{at:.6f}"] if at > 0 else []), "-i", "fd:"]


# ── The original, and the subtitles ────────────────────────────────────────


def as_it_is(order: Order) -> list[Way]:
    """In one go from its beginning, as fast as the disk gives it."""
    def way(words: list[str]) -> Way:
        def run(_k: int, files: dict[str, str]) -> list[str]:
            tag = ["-tag:v", "hvc1"] if order.picture.codec == "hevc" else []
            most = order.size + order.size // 10 + 10_000_000
            return [*_film(0), "-map", f"0:{order.picture.track}", "-c:v", "copy", *tag, "-fs", str(most), *_PICTURES, files["original"], *words]
        return Way(run, ("original",))
    return [way(_words(order)), way([])] if order.words else [way([])]


def _words(order: Order) -> list[str]:
    return [part for one in order.words for part in
            ("-map", f"0:{one.track}", "-c:s", "webvtt", "-fs", str(_WORDS_BYTES), "-f", "webvtt", words_file(one.track))]


def words_alone(order: Order) -> list[str]:
    """Where there is no original for them to come with."""
    return [*_film(0), *_words(order)]


# ── The sound ──────────────────────────────────────────────────────────────


def sound_starts(lasts: float) -> list[float]:
    return [k * SOUND_S - PRIMING for k in range(math.ceil((lasts + PRIMING) / SOUND_S))]


def sound(order: Order, rungs: list[str]) -> list[Way]:
    """Each track as it is, five channels and the deep one at most, and in
    stereo. One that can't be read at all takes the others with it, so what is
    tried next is all but one of them, whichever that is, and then each
    alone."""
    def way(tracks: list[int]) -> Way:
        def run(k: int, files: dict[str, str]) -> list[str]:
            # A piece early: an encoder's first frame is half silence, and
            # that piece isn't kept.
            at = max(0, k - 1) * SOUND_S
            fill = f"aresample={RATE}:async=1:first_pts={round(at * RATE)},apad"
            said = _film(at)
            for name, file in files.items():
                kind, _, track = name.partition("-")
                layout, kbps = ("5.1", 384) if kind == "wide" else ("stereo", 192)
                said += ["-map", f"0:{track}", "-af", f"{fill},aformat=channel_layouts={layout}", "-to", f"{order.lasts:.3f}",
                         "-c:a", "aac", "-b:a", f"{kbps}k",
                         # Half a frame less than it is to be.
                         "-frag_duration", str(int((SOUND_FRAMES - 0.5) * 1024 / RATE * 1e6)), *_pieces(""), file]
            return said
        return Way(run, tuple(name for name in rungs if int(name.partition("-")[2]) in tracks))
    tracks = list(dict.fromkeys(int(name.partition("-")[2]) for name in rungs))
    but_one = [[one for one in tracks if one != bad] for bad in reversed(tracks)]
    tried = dict.fromkeys(tuple(some) for some in (tracks, *but_one, *([one] for one in tracks)) if some)
    return [way(list(some)) for some in tried]


# ── The made rungs ─────────────────────────────────────────────────────────

_FIT = "force_original_aspect_ratio=decrease:force_divisible_by=2"
_CURVES = {"pq": "smpte2084", "hlg": "arib-std-b67"}


def _ordinary(bright: str) -> str:
    """HDR's colours turned down to an ordinary screen's: a film's white where
    a screen has its own, and what is brighter rolled off."""
    return (f"setparams=color_primaries=bt2020:color_trc={_CURVES[bright]}:colorspace=bt2020nc,zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


_COLOURS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]


def _split(of: str, first: str, made: tuple[Made, ...], fit: Callable[[Made], str]) -> str:
    """One picture read once, and made in each size."""
    if len(made) == 1:
        return f"{of}{first}{fit(made[0])}[{made[0].name}]"
    names = "".join(f"[to_{one.name}]" for one in made)
    return ";".join([f"{of}{first}split={len(made)}{names}", *(f"[to_{one.name}]{fit(one)}[{one.name}]" for one in made)])


def _on_the_card(order: Order, of: str) -> str:
    def fit(one: Made) -> str:
        return f"scale_cuda=w='min(iw,{one.width})':h='min(ih,{one.height})':{_FIT}:format=yuv420p"
    return _split(of, "", order.made, fit)


def _on_the_processor(order: Order, of: str) -> str:
    def fit(one: Made) -> str:
        return f"scale=w='min(iw,{one.width})':h='min(ih,{one.height})':{_FIT}:flags=lanczos,format=yuv420p"
    first = ""
    if not order.picture.plain:
        first = "bwdif=mode=send_frame:deint=interlaced,scale=w='trunc(iw*sar/2)*2':h='trunc(ih/2)*2',setsar=1,"
    if order.picture.bright:
        # Made small before its colours are turned down: that is the slow part.
        first += fit(order.made[0]).replace("yuv420p", "yuv420p10le") + f",{_ordinary(order.picture.bright)},"
    return _split(of, first, order.made, fit)


def _bright_on_the_card(order: Order, of: str) -> str:
    """Read and made small on the card, and its colours turned down on the
    processor: the card has no way to."""
    one = order.made[0]
    first = (f"scale_cuda=w='min(iw,{one.width})':h='min(ih,{one.height})':{_FIT}:format=p010le,"
             f"hwdownload,format=p010le,{_ordinary(order.picture.bright)},")

    def fit(one: Made) -> str:
        return f"scale=w='min(iw,{one.width})':h='min(ih,{one.height})':{_FIT}:flags=lanczos"
    return _split(of, first, order.made, fit)


_NVENC = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-no-scenecut", "1"]
_X264 = ["-c:v", "libx264", "-preset", "veryfast", "-sc_threshold", "0"]


def made(order: Order, starts: Sequence[float], source: bool, folder: Path) -> list[Way]:
    """From one reading of the film. On the graphics card wherever it can,
    else by the processor, which every PC has. `starts` is where the pieces
    begin, and may still grow while the key pictures are the film's own."""
    def way(before: list[str], picture: Callable[[Order, str], str], encoder: list[str]) -> Way:
        def run(k: int, files: dict[str, str]) -> list[str]:
            at, of = 0.0, f"[0:{order.picture.track}]"
            if k:
                first = starts[k] - A_HAIR
                at, of = max(0.0, first - (TO_THE_KEY if source else BY_THE_CLOCK)), f"{of}trim=start={first:.6f},"
            keys = ["-force_key_frames", "source"]
            if not source:
                # By their times, one and all: a rule ("every six seconds")
                # is counted from where the run began. A file has room for a
                # long film's, and a command line hasn't.
                there = folder / f"keys-{k}.txt"
                there.write_text(",".join(f"{at:.3f}" for at in starts[k:]), encoding="ascii")
                keys = ["-/force_key_frames", there.name]
            said = [*_film(at, *before), "-filter_complex", picture(order, of)]
            for one in order.made:
                said += ["-map", f"[{one.name}]", *encoder, "-profile:v", "high", "-b:v", f"{one.kbps}k",
                         "-maxrate", f"{one.kbps * 3 // 2}k", "-bufsize", f"{one.kbps * 2}k", "-fps_mode", "passthrough",
                         *keys, "-forced-idr", "1", "-g", "480",
                         *(_COLOURS if order.picture.bright else []), *_PICTURES, files[one.name]]
            return said
        return Way(run, tuple(one.name for one in order.made))
    by_hand = [way([], _on_the_processor, _NVENC), way([], _on_the_processor, _X264)]
    if not order.picture.plain:
        return by_hand
    return [way(_CARD, _bright_on_the_card if order.picture.bright else _on_the_card, _NVENC), *by_hand]
