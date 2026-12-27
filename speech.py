"""What he says aloud on Discord, and which voice says it (plan 23, R40).

Kokoro, the desk's own voice (kokoro_voice.py), once its files are fetched;
or Coqui's XTTS, the [voice] extra's (tts.py), where VOICE_ENGINE asks for it,
or where it is installed and Kokoro's files aren't there. Both say a sentence
as samples, 24,000 a second, and neither leaves a file behind: a reply may be
nobody else's business.

FFmpeg has no part in it. Discord plays 48,000 samples a second in two
channels, which is every sample twice over with one worked out between, and
the library encodes that itself.
"""
from __future__ import annotations

import io
import logging
import re
import sys
import threading
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import discord

import fritz_utils
from companion_tts import SentenceChunker
from kokoro_voice import SAMPLE_RATE, VOICES, KokoroVoice, NothingToSay
from scheduler import unstamped

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

# The most of one reply he says aloud, in characters: some two minutes. He is
# asked to keep a spoken one under thirty words, and may not.
LONGEST_CHARS = 2_000

# Discord's own marks, which are for the eye: a mention, a channel, an emoji
# of the server's.
_DISCORD_MARKS = re.compile(r"<(?:@[!&]?|#|a?:\w+:)\d+>")

_NO_KOKORO = ("I have no voice on this instance yet. The desktop app fetches it (Settings › Voice), and so does "
              "`python desktop/scripts/fetch_voice.py`; then only ask me again. If `KOKORO_DIR` is set I look there "
              "alone: fetch it into that folder, with `--dest`.")
# Off Windows there is no desktop app, and fetch_voice.py has no folder of its
# own to fetch into: one is named, which he reads as he starts.
_NO_KOKORO_ELSEWHERE = ("I have no voice on this instance yet. Fetch it with `python desktop/scripts/fetch_voice.py "
                        "--dest` and a folder, name that folder in `KOKORO_DIR`, install the system's `espeak-ng`, "
                        "and restart me.")
_NO_ESPEAK = ("My voice is on this instance, but not `espeak-ng`, which it needs. Install the system's; "
              "then only ask me again.")
_NO_XTTS = ("I regret that I have no voice on this instance. Install the optional speech dependencies with "
            "`pip install -c requirements.txt -e \".[voice]\"` and restart me.")
_NOT_AGREED = ("My voice is on this instance, but whoever runs me hasn't agreed to its licence: Coqui's, for "
               "non-commercial use (<https://coqui.ai/cpml>). If they do, they set `COQUI_TOS_AGREED=1` and restart me.")
_NOT_YET = "My voice is still being made ready. Do ask me again in a little while."


class Voice(Protocol):
    def say(self, text: str) -> np.ndarray:
        """A sentence, as samples from -1 to 1. Slow: for a worker thread."""


class NotAgreed(Exception):
    """XTTS's licence isn't agreed to, which is for the owner alone to do."""


class Xtts:
    """Coqui's XTTS, behind the same `say`."""

    def __init__(self):
        from TTS.utils.manage import ModelManager
        from tts import TTSEngine

        # Before it fetches the model, Coqui's library asks whoever sits at
        # the console to agree to its licence, and waits for good: here that
        # is somewhere among the log's lines, or nobody at all, in a
        # container. So it is told no, and load says how to agree.
        # COQUI_TOS_AGREED, or having agreed before, keeps it from asking.
        asked = []
        ask, ModelManager.ask_tos = ModelManager.__dict__["ask_tos"], staticmethod(lambda folder: asked.append(folder))
        try:
            self._engine = TTSEngine()
        except Exception as e:
            if asked:
                raise NotAgreed from e
            raise
        finally:
            ModelManager.ask_tos = ask
        self._speaking = threading.Lock()

    def say(self, text: str) -> np.ndarray:
        with self._speaking:            # its file is named by the text
            path = Path(self._engine.generate_speech(text))
            try:
                return read_wav(path.read_bytes())
            finally:
                path.unlink(missing_ok=True)


# ── which voice ──────────────────────────────────────────────────────────────

_voice: Voice | None = None
_loading = threading.Lock()     # held while load is at it
_not_agreed = False


def _kokoro() -> KokoroVoice:
    return KokoroVoice(fritz_utils.KOKORO_DIR, fritz_utils.KOKORO_VOICE)


def voice() -> Voice | None:
    """His voice, or None. Kokoro is looked for each time it isn't his, so
    one fetched while he runs is his at once, in XTTS's place too."""
    global _voice
    if fritz_utils.VOICE_ENGINE == "kokoro" and not isinstance(_voice, KokoroVoice):
        kokoro = _kokoro()
        if not kokoro.missing():
            _voice = kokoro
            logger.info("He speaks as %s, with Kokoro.", kokoro.voice)
            if kokoro.voice != fritz_utils.KOKORO_VOICE:
                logger.warning("KOKORO_VOICE is none of his voices, which are %s.", ", ".join(VOICES))
    return _voice


def lacking() -> str | None:
    """What whoever wants his voice is told when he has none."""
    if voice():
        return None
    if _loading.locked():
        return _NOT_YET
    if fritz_utils.VOICE_ENGINE == "xtts":
        return _NOT_AGREED if _not_agreed else _NO_XTTS
    if _kokoro().missing() == ["espeak-ng"]:
        return _NO_ESPEAK
    return _NO_KOKORO if sys.platform == "win32" else _NO_KOKORO_ELSEWHERE


def load() -> None:
    """Find him a voice as he starts. Slow when it is XTTS, whose import alone
    takes some 17 seconds, and its first download much longer: for a worker
    thread, and nothing waits for it. Never raises. Asked again while it is at
    it, it leaves it at that."""
    global _voice, _not_agreed
    if not _loading.acquire(blocking=False):
        return
    kokoro = ""
    try:
        if voice() is not None:
            return
        if fritz_utils.VOICE_ENGINE == "kokoro":
            kokoro = f"Kokoro isn't in {fritz_utils.KOKORO_DIR} (no {', '.join(_kokoro().missing())}), and "
        _voice = Xtts()
    except ImportError as e:
        logger.warning("He has no voice, so /voice is disabled: %sthe [voice] extra isn't installed (%s).", kokoro, e)
    except NotAgreed:
        _not_agreed = True
        logger.warning("He has no voice, so /voice is disabled: %sthe licence of XTTS isn't agreed to. It is Coqui's, for "
                       "non-commercial use (https://coqui.ai/cpml). If you agree to it, set COQUI_TOS_AGREED=1 where he "
                       "is started, or in .env, and restart him.", kokoro)
    except Exception:
        # The extra is there and its engine won't come up: a failed download
        # of its 2 GB, no room on the graphics card, a broken cache.
        logger.exception("TTS failed to load, so /voice is disabled: %sthe [voice] extra is broken.", kokoro)
    else:
        logger.info("He speaks with XTTS.")
    finally:
        _loading.release()


# ── what he says ─────────────────────────────────────────────────────────────

def sentences(text: str) -> list[str]:
    """A reply as it is said, cut as the desk's is (companion_tts): no
    Markdown, a link by its words, and Discord's times in words. The first
    LONGEST_CHARS of it, to the end of a sentence."""
    chunker = SentenceChunker()
    text = _DISCORD_MARKS.sub("", unstamped(text))
    said, length = [], 0
    for sentence in [*chunker.feed(text), *chunker.flush()]:
        length += len(sentence)
        if length > LONGEST_CHARS:
            logger.info("The rest of a long reply isn't said aloud.")
            # One sentence that is too long by itself is cut at a word.
            return said or [sentence[:LONGEST_CHARS].rpartition(" ")[0] or sentence[:LONGEST_CHARS]]
        said.append(sentence)
    return said


def say(speaker: Voice, text: str) -> np.ndarray | None:
    """The whole of a reply, a sentence after another; None when there is no
    word in it. Slow: for a worker thread."""
    import numpy as np

    said = []
    for sentence in sentences(text):
        try:
            said.append(speaker.say(sentence))
        except NothingToSay:
            continue
    return np.concatenate(said) if said else None


# ── as Discord takes it ──────────────────────────────────────────────────────

def _to_int16(samples: np.ndarray) -> np.ndarray:
    import numpy as np
    return (np.clip(samples, -1, 1) * 32_767).astype("<i2")


def as_wav(samples: np.ndarray) -> bytes:
    """`samples` as a file anybody can play."""
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(_to_int16(samples).tobytes())
    return out.getvalue()


def read_wav(raw: bytes) -> np.ndarray:
    import numpy as np
    with wave.open(io.BytesIO(raw)) as f:
        kind = (f.getnchannels(), f.getsampwidth(), f.getframerate())
        if kind != (1, 2, SAMPLE_RATE):
            raise ValueError(f"not the sound he makes: {kind} channels, bytes and rate")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2") / np.float32(32_768)


def doubled(samples: np.ndarray) -> np.ndarray:
    """`samples` at twice the rate: his own, and between each two of them one
    worked out from the sixteen on either side. Only repeating them would put
    a hiss over his voice."""
    import numpy as np

    weights = np.sinc(np.arange(-15.5, 16)) * np.kaiser(32, 8)
    out = np.empty(2 * len(samples), np.float32)
    out[0::2] = samples
    out[1::2] = np.convolve(samples, weights)[16:16 + len(samples)]
    return out


def for_a_channel(samples: np.ndarray) -> discord.AudioSource:
    """`samples` as a call plays them: in two channels, and to the end of a
    frame, as the library leaves out a last one that isn't whole."""
    import numpy as np

    sound = _to_int16(np.repeat(doubled(samples), 2)).tobytes()
    frame = discord.opus.Encoder.FRAME_SIZE
    return discord.PCMAudio(io.BytesIO(sound + bytes(-len(sound) % frame)))
