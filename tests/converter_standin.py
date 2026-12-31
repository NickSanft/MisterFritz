"""A stand-in for ffmpeg, as the cinema starts it (cinema/cuts.py): it reads
the same command line, and writes what looks the same from outside, with a line
of text where a picture or a sound would be.

    python converter_standin.py …ffmpeg's arguments… < the film

"The film" is a line of JSON: how long it lasts, where its key pictures are,
and what goes wrong with it. `film` writes one. Also here, for the tests of
what reads such files: `head` and `fragment`.
"""
import json
import math
import os
import re
import struct
import sys
import time

AHEAD = 10.0
SOUND_S = 280 * 1024 / 48_000
_ALONE = {"-hide_banner", "-nostdin", "-y", "-copyts", "-start_at_zero"}

# As ffmpeg 9.1 wrote them of four films.
AVC = bytes.fromhex("0164001fffe1001967640 01facd9405005bb016c80000003008000001e078c18cb01000668ebe3cb22c0".replace(" ", ""))
HEVC = bytes([1, 2]) + bytes.fromhex("20000000") + bytes.fromhex("b00000000000") + bytes([153, 240, 0])
AV1 = bytes([0x81, 8, 0x4C, 0])
VP9 = bytes([1, 0, 0, 0, 2, 41, 0xA0, 9, 16, 9, 0, 0])


def box(kind, *of):
    said = b"".join(of)
    return struct.pack(">I4s", 8 + len(said), kind) + said


def head(kind=b"avc1", its=box(b"avcC", AVC), width=1280, height=720, scale=90_000, by=0):
    """What a player has to know first."""
    if kind == b"mp4a":
        entry = box(kind, bytes(28), its)
    else:
        entry = box(kind, bytes(24), struct.pack(">HH", width, height), bytes(50), its)
    stbl = box(b"stbl", box(b"stsd", struct.pack(">II", 0, 1), entry))
    mdhd = box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, scale, 0), bytes(4))
    return box(b"ftyp", b"iso5") + box(b"moov", box(b"mvhd", bytes(99), bytes([by])), box(b"trak", box(b"mdia", mdhd, box(b"minf", stbl))))


def fragment(start, end, said, scale=90_000, late=0):
    """One that begins and ends then, in seconds of its own clock. `late` is
    how many ticks after it is read its first picture is due."""
    first, last = round(start * scale), round(end * scale)
    tfhd = box(b"tfhd", struct.pack(">II", 0x020000, 1))
    tfdt = box(b"tfdt", struct.pack(">IQ", 1 << 24, first - late))
    trun = box(b"trun", struct.pack(">III", 0x0901, 2, 0), struct.pack(">IiIi", 1, late, last - first - 1 + late, late))
    return box(b"moof", box(b"mfhd", bytes(8)), box(b"traf", tfhd, tfdt, trun)) + box(b"mdat", said)


def film(path, lasts=30.0, keys=(0, 2, 4.5, 9, 13, 14, 20, 26), **goes):
    """`goes`: "codec" of the original; "slow", by lane, seconds each fragment takes;
    "fails", by lane, how many fragments it writes before it breaks off; "ways",
    by lane, how many ways of cutting it come to nothing; "until", by lane, a
    file it breaks off without; "ends", where the film does after all; "gap", a
    time it has no picture in; "refuses", by lane, how many ways of cutting it
    are refused once the first file has two pieces; "unreadable", a sound track
    nothing can be read of; "hangs", by lane, how many ways of cutting it
    neither write nor end; "swells", by lane, bytes more in each fragment;
    "unknown", an original of a kind no player knows."""
    said = json.dumps({"lasts": lasts, "keys": list(keys), **goes}).encode("utf-8")
    with open(path, "wb") as f:
        f.write(said + b"\n" + b"." * 1000)


def outputs(args):
    """What comes before the film, and each file with its own options."""
    at = args.index("-i")
    before, each, now, rest = args[:at], [], {}, iter(args[at + 2:])
    for one in rest:
        if one.startswith("-"):
            now[one] = next(rest)
        else:
            each.append((one, now))
            now = {}
    return before, each


def lane_of(options):
    if options.get("-c:s"):
        return "words"
    if options.get("-c:a"):
        return "sound"
    return "original" if options["-c:v"] == "copy" else "made"


def starts_of(options, of, at):
    """Where each of its fragments begins, and the film's end."""
    ends = of.get("ends", of["lasts"])
    lane = lane_of(options)
    if lane == "sound":
        first = round(at / SOUND_S)
        return [k * SOUND_S - 1024 / 48_000 for k in range(first, math.ceil(ends / SOUND_S))], ends
    if "-/force_key_frames" in options:
        with open(options["-/force_key_frames"], encoding="ascii") as f:
            keys = [float(one) for one in f.read().split(",")]
    else:
        keys = of["keys"]
    gap = of.get("gap", (0, 0))
    return [one for one in keys if at <= one < ends and not gap[0] <= one < gap[1]], ends


def main(args):
    os.lseek(0, 0, os.SEEK_SET)
    of = json.loads(os.read(0, 64 * 1024).split(b"\n")[0])
    before, each = outputs(args)
    at = float(before[before.index("-ss") + 1]) if "-ss" in before else 0.0
    if trimmed := re.search(r"trim=start=([0-9.]+)", each[0][1].get("-filter_complex", "")):
        at = float(trimmed[1])
    lane = lane_of(each[0][1])
    way = 0 if "cuda" in before else 1 if any("h264_nvenc" in o.values() for _, o in each) else 2
    if lane == "original":
        way = 0 if len(each) > 1 else 1
    elif lane == "sound":
        way = 0 if len({o["-map"] for _, o in each}) > 1 else 1
    if way < of.get("ways", {}).get(lane, 0) or lane == "sound" and any(o["-map"] == f"0:{of.get('unreadable')}" for _, o in each):
        sys.exit("it can't be done this way")
    if way < of.get("hangs", {}).get(lane, 0):
        time.sleep(600)
    refused = way < of.get("refuses", {}).get(lane, 0)
    files = []
    for name, options in each:
        if lane_of(options) == "words":
            with open(name, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"WEBVTT\n\n00:01.000 --> 00:02.000\nwords of {options['-map']}\n")
            continue
        kind = {"copy": {"hevc": (b"hvc1", box(b"hvcC", HEVC)), "av1": (b"av01", box(b"av1C", AV1)), "vp9": (b"vp09", box(b"vpcC", VP9))}
                .get(of.get("codec"), (b"avc1", box(b"avcC", AVC)))}.get(options.get("-c:v"), (b"avc1", box(b"avcC", AVC)))
        if lane == "sound":
            kind = b"mp4a", box(b"esds", bytes(8))
        elif lane == "original" and of.get("unknown"):
            kind = b"avc3", kind[1]
        file = open(name, "wb", buffering=0)
        # A head is the encoder's own.
        file.write(head(*kind, *((640, 360) if name.startswith("small") else (1280, 720)), by=way if lane == "made" else 0))
        files.append((name.partition(".")[0].rpartition("-")[0], file, *starts_of(options, of, at)))
    most = of.get("fails", {}).get(lane)
    for n in range(max((len(starts) for _, _, starts, _ in files), default=0)):
        if refused and n:
            files = files[:1]
        if refused and n == 3:
            sys.exit("the card takes no more")
        if n == most and not os.path.exists(of.get("until", {}).get(lane, "")):
            sys.exit("it broke off")
        for name, file, starts, end in files:
            if n < len(starts):
                until = starts[n + 1] if n + 1 < len(starts) else end
                file.write(fragment(starts[n] + AHEAD, until + AHEAD, f"{name} from {starts[n]:.2f} ".encode() * 20 + bytes(of.get("swells", {}).get(lane, 0))))
        time.sleep(of.get("slow", {}).get(lane, 0))


if __name__ == "__main__":
    main(sys.argv[1:])
