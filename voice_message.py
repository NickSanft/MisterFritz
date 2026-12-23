"""What he says, as a Discord voice message (plan 23, R27).

A voice message is a message of its own: one Ogg Opus file, how long it lasts,
how loud it is along the way, and no words. Discord takes one as a message in
a channel, but not as the answer to a command that had to be put off, as all
that he says aloud has to be. So it goes as a reply to that answer.

discord.py reads voice messages and can't send one (its pull request 10230).
So send() builds the request with the library's own function and adds what that
leaves out. tests/test_voice_message.py holds it to the library as installed;
once discord.py sends them itself, send() can go.

The sound is made with the Opus that discord.py brings for voice calls (the
system's, off Windows), so FFmpeg isn't needed here either. The library makes
packets of it, and the file around them is written here: RFC 7845, in the
pages of RFC 3533.
"""
from __future__ import annotations

import base64
import io
import logging
import math
import secrets
import struct
from typing import TYPE_CHECKING

import discord
from discord.http import handle_message_parameters

from kokoro_voice import SAMPLE_RATE

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

# ── the file ─────────────────────────────────────────────────────────────────

# What Discord's own apps send, in thousands of bits a second.
_KBPS = 32
# A packet holds 20 ms. Ogg counts in 48,000ths of a second, whatever the
# sound's own rate.
_FRAME = SAMPLE_RATE // 50
_TICKS = 48_000 // SAMPLE_RATE
# What the encoder puts before the sound, in 48,000ths. A player skips it.
_PRE_SKIP = 312
# A second to a page. A packet is no bigger than its sound was, 960 bytes, so
# it takes four of a page's 255 places at most.
_PACKETS_A_PAGE = 50
_FIRST, _LAST = 2, 4


class _Encoder(discord.opus.Encoder):
    """The library's, which is for calls, at his own rate and in one
    channel."""
    SAMPLING_RATE = SAMPLE_RATE
    CHANNELS = 1


def _crc_table() -> list[int]:
    table = []
    for value in range(256):
        value <<= 24
        for _ in range(8):
            value = (value << 1 ^ 0x04C11DB7 if value & 0x80000000 else value << 1) & 0xFFFFFFFF
        table.append(value)
    return table


_CRC = _crc_table()


def _crc(data: bytes) -> int:
    """Ogg's own, which isn't zlib's: the same polynomial, from the other end."""
    crc = 0
    for byte in data:
        crc = (crc << 8 & 0xFFFFFFFF) ^ _CRC[crc >> 24 ^ byte]
    return crc


def _page(number: int, packets: list[bytes], ticks: int, flags: int = 0) -> bytes:
    """One page of Ogg: `ticks` is how far the sound is at its end."""
    places = b"".join(b"\xff" * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    # The third number names the stream, of which there is one.
    head = struct.pack("<4sBBQII", b"OggS", 0, flags, ticks, 1, number)
    rest = bytes([len(places)]) + places + b"".join(packets)
    return head + struct.pack("<I", _crc(head + bytes(4) + rest)) + rest


def possible() -> bool:
    """Whether there is an Opus here to make one with."""
    try:
        discord.opus.Encoder.get_opus_version()
    except discord.opus.OpusNotLoaded:
        return False
    return True


def ogg_opus(samples: np.ndarray) -> bytes | None:
    """`samples` (24,000 a second, from -1 to 1) as an Ogg Opus file; None
    where there is no Opus. Slow: for a worker thread."""
    import numpy as np

    try:
        encoder = _Encoder(bitrate=_KBPS, fec=False, signal_type="voice")
    except discord.opus.OpusNotLoaded:
        return None
    # To the end of a packet, with room for what goes before the sound.
    packets_needed = math.ceil((len(samples) + _PRE_SKIP // _TICKS) / _FRAME)
    whole = np.zeros(packets_needed * _FRAME, "<i2")
    whole[:len(samples)] = np.clip(samples, -1, 1) * 32_767
    packets = [encoder.encode(whole[at:at + _FRAME].tobytes(), _FRAME) for at in range(0, len(whole), _FRAME)]

    pages = [_page(0, [struct.pack("<8sBBHIhB", b"OpusHead", 1, 1, _PRE_SKIP, SAMPLE_RATE, 0, 0)], 0, _FIRST),
             _page(1, [struct.pack("<8sI5sI", b"OpusTags", 5, b"Fritz", 0)], 0)]
    for at in range(0, len(packets), _PACKETS_A_PAGE):
        some = packets[at:at + _PACKETS_A_PAGE]
        last = at + len(some) == len(packets)
        # The last page says where the sound ends, not where its packets do.
        ticks = _PRE_SKIP + len(samples) * _TICKS if last else (at + len(some)) * _FRAME * _TICKS
        pages.append(_page(len(pages), some, ticks, _LAST if last else 0))
    return b"".join(pages)


# ── the message ──────────────────────────────────────────────────────────────

def waveform(samples: np.ndarray) -> str:
    """How loud it is along the way, as Discord draws it: a byte for each
    tenth of a second, 256 at most, the loudest 255."""
    import numpy as np

    points = min(256, math.ceil(len(samples) / (SAMPLE_RATE // 10)))
    loud = np.array([np.sqrt(np.mean(np.square(part))) for part in np.array_split(samples, points)])
    scaled = loud * 255 / max(loud.max(), 1e-6)
    return base64.b64encode(scaled.round().astype(np.uint8).tobytes()).decode()


class _VoiceFile(discord.File):
    """A file that also says how it sounds."""

    def __init__(self, sound: bytes, samples: np.ndarray):
        super().__init__(io.BytesIO(sound), "voice-message.ogg")
        self._sounds = {"duration_secs": round(len(samples) / SAMPLE_RATE, 2), "waveform": waveform(samples)}

    def to_dict(self, index: int) -> dict:
        return {**super().to_dict(index), **self._sounds}


async def send(channel, sound: bytes, samples: np.ndarray, under: discord.Message) -> discord.Message | None:
    """Send `sound`, which ogg_opus made of `samples`, to `channel` as a voice
    message, in reply to `under`, a message of his own: it can't say itself
    what it is for. None if Discord wouldn't have it: in a server his role
    needs Send Voice Messages."""
    reply = under.to_reference(fail_if_not_exists=False).to_message_reference_dict()
    with handle_message_parameters(file=_VoiceFile(sound, samples), flags=discord.MessageFlags(voice=True),
                                   message_reference=reply, allowed_mentions=discord.AllowedMentions.none(),
                                   # The library's requests are tried again, and
                                   # by this Discord knows one it has had.
                                   nonce=secrets.randbits(64)) as params:
        # The library calls every file plain bytes, and Discord reads how it
        # sounds only of one that says it is sound.
        params.multipart[-1]["content_type"] = "audio/ogg"
        try:
            sent = await channel._state.http.send_message(channel.id, params=params)
        except discord.HTTPException as e:
            logger.info("No voice message in channel %s: %s", channel.id, e)
            return None
    return channel._state.create_message(channel=channel, data=sent)
