"""His voice, spoken by the brain: Kokoro on the CPU (plan 23, R40).

The desk speaks for itself (desktop/src-tauri/src/kokoro_tts.rs, with
tts_phonemize.rs and tts_tokens.rs). This is their twin, for where the desk
isn't: Discord. It uses the files the desk uses, in the folder Settings ›
Voice or desktop/scripts/fetch_voice.py puts them in, so a voice sounds the
same in both; which one speaks here is KOKORO_VOICE's to say, not the desk's
setting's. Text goes to espeak-ng, which says it in the phonetic alphabet; those
letters are Kokoro's tokens; and Kokoro's model, with the voice's style, makes
sound of them: mono, 24,000 samples a second. espeak-ng leaves out the commas
and the stops, which Kokoro has tokens for too, so they are put back
(`clauses`).

The two are held together by desktop/src-tauri/voice-cases.json, which the
tests of each read. What isn't the desk's here:

- ONNX Runtime is the brain's own package, not the folder's DLL.
- Its memory is given back after each line. Kept, as it is by default, it
  grows to the longest line he has ever said (575 MB after fifteen seconds of
  speech, against 210); it takes no longer this way.
- All of it is let go after ten quiet minutes (quiet_spell.py), as the desk
  does too, and loaded again at the next line, in about half a second.
- Off Windows, espeak-ng is the system's, if there is one.

espeak-ng is GPL-3.0: it is only ever run, as a program of its own, and never
shipped with him. Nothing here logs what he says, only how long it was.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from quiet_spell import QuietSpell

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
# The longest text one call will speak, in characters.
MAX_TEXT_CHARS = 2_000
# Four of the processor's cores, none of them spinning: he may be asked while
# somebody is playing.
THREADS = 4
# The most a piece of text given to Kokoro holds, so its phonemes stay under
# Kokoro's 510 as a rule; `_pieces` halves one that doesn't.
CHUNK_CHARS = 300
MAX_PHONEMES = 510
STYLE_DIM = 256
# He takes a tenth of a second over a sentence; never this.
ESPEAK_TIMEOUT_SEC = 20

MODEL_FILE = "kokoro-v1.0.int8.onnx"
VOICES_FILE = "voices-divora.bin"
CONFIG_FILE = "kokoro-config.json"

DEFAULT_VOICE = "bm_george"
# The voices of the pack, and the language espeak-ng reads each in.
VOICES = {
    "af_heart": "en-us",
    "af_bella": "en-us",
    "af_aoede": "en-us",
    "am_michael": "en-us",
    "am_puck": "en-us",
    "bf_emma": "en-gb",
    "bm_george": "en-gb",
}


class CannotSpeak(Exception):
    """Why a line wasn't spoken. Never holds the line."""


class NothingToSay(CannotSpeak):
    """There is no letter or digit in it."""


# ── text into pieces ─────────────────────────────────────────────────────────

def split_text(text: str, max_chars: int) -> list[str]:
    """`text` cut after each stop, and a sentence longer than `max_chars`
    between its words."""
    if not max_chars:
        return []
    sentences, sentence = [], ""
    for letter in text:
        sentence += letter
        if letter in ".!?…\n":
            sentences.append(sentence.strip())
            sentence = ""
    sentences.append(sentence.strip())
    out = []
    for sentence in filter(None, sentences):
        if len(sentence) <= max_chars:
            out.append(sentence)
            continue
        piece = ""
        for word in sentence.split():
            if piece and len(piece) + 1 + len(word) > max_chars:
                out.append(piece)
                piece = ""
            piece = f"{piece} {word}" if piece else word
        out.append(piece)
    return out


def chunks(text: str) -> list[str]:
    """`text` in the pieces Kokoro is given: whole when it fits, as cutting at
    every stop reads "3.50" as "3." and "50". A piece with no letter or digit
    in it is left out: espeak-ng reads a lone "!" as "exclamation"."""
    text = text.strip()
    pieces = [text] if len(text) <= CHUNK_CHARS else split_text(text, CHUNK_CHARS)
    return [piece for piece in pieces if any(letter.isalnum() for letter in piece)]


def halves(text: str) -> tuple[str, str] | None:
    """`text` cut at the space nearest its middle; None if it has none."""
    middle = len(text) // 2
    spaces = [i for i, letter in enumerate(text) if letter.isspace()]
    if not spaces:
        return None
    at = min(spaces, key=lambda i: abs(i - middle))
    first, rest = text[:at].strip(), text[at + 1:].strip()
    return (first, rest) if first and rest else None


# ── text into phonemes ───────────────────────────────────────────────────────

# What ends a clause, but for the dash; and what may stand after it, or before
# a word.
_ENDS = ";:,.!?…"
_CLOSERS = "\"'”’)]}»"
_OPENERS = "([{\"'“‘«"
# Said even with a mark after them: "5 %."
_SIGNS = "%‰°€$£¥=+×÷&@#"
# Said the same without their stop, at which espeak-ng ends a clause.
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "cf", "approx"})


def _mark(run: str) -> str:
    """The one mark Kokoro is given for a run of them: "?" for "?!", and ","
    for the ".," of "in the U.K., sir"."""
    for mark in "?!…":
        if mark in run:
            return mark
    return "…" if run.count(".") > 1 else run[-1:]


def clauses(text: str) -> list[tuple[str, str]]:
    """`text` cut where a voice would pause: each clause's words, and the mark
    after it, one of ;:,.!?…— or none. A mark is one only at a word's end, so
    "3.50" and "7:45" are whole, and so are "Mr. Fritz", "e.g." and "J. R.",
    and what goes on in small letters: "tea, cake, etc. and so on"."""
    out: list[tuple[str, str]] = []
    said: list[str] = []
    words = text.replace("—", " — ").split()
    for n, word in enumerate(words):
        if any(letter.isalnum() for letter in word):
            core = word.rstrip(_CLOSERS)
            body = core.rstrip(_ENDS)
            run = core[len(body):]
            if run == "." and n + 1 < len(words):
                short = body.lstrip(_OPENERS).lower()
                if short in _ABBREVIATIONS:
                    said.append(body)
                    continue
                if words[n + 1][0].islower() or short == "a":
                    said.append(core)           # "a" would be said as the word
                    continue
                if short != "i" and all(len(part) == 1 and part.isalpha() for part in short.split(".")):
                    said.append(body)
                    continue
            said.append(body if run else word)
            mark = _mark(run)
        elif not word.strip("-–—"):
            mark = "—"
        else:
            mark = _mark("".join(letter for letter in word if letter in _ENDS))
            sign = "".join(letter for letter in word if letter in _SIGNS) if mark else word
            if sign:
                said.append(sign)
        if mark and said:
            out.append((" ".join(said), mark))
            said = []
    return [*out, (" ".join(said), "")] if said else out


def punctuated(phonemes: list[str], marks: list[str]) -> str:
    """Each clause's phonemes with its mark, as Kokoro was taught them."""
    return " ".join(said + (" —" if mark == "—" else mark) for said, mark in zip(phonemes, marks) if said)


def clean_ipa(raw: str) -> str:
    """espeak-ng's answer as one line of phonemes: without its marks of a
    change of language, "(en)", and the ties it puts in "tʃ", which Kokoro
    has as two letters."""
    kept, in_mark = [], False
    for letter in raw:
        if letter in "()":
            in_mark = letter == "("
        elif not in_mark and letter not in "\u0361\u200d":
            kept.append(" " if letter in "\n\r\t" else letter)
    return " ".join(filter(None, "".join(kept).strip().split(" ")))


def espeak_args(lang: str, data: bool) -> list[str]:
    """What espeak-ng is run with. Never the text, which it reads from its
    stdin: an argument goes by way of Windows' code page, which has no room
    for much of what he writes. Nor the folder of its `data`, where it is
    started instead: that is in somebody's own, which may be C:\\Users\\José."""
    return ["-q", "--ipa", "-v", lang, *(["--path", "."] if data else []), "--stdin"]


def token_ids(phonemes: str, vocab: dict[str, int]) -> list[int]:
    """The phonemes as Kokoro's tokens, with its padding (0) at both ends. One
    it doesn't know is left out, and so are those past its most."""
    return [0, *(vocab[p] for p in phonemes[:MAX_PHONEMES] if p in vocab), 0]


def read_vocab(config: str) -> dict[str, int]:
    return {letter: token for letter, token in json.loads(config)["vocab"].items() if len(letter) == 1}


# ── the voices ───────────────────────────────────────────────────────────────

def voice_and_language(name: str) -> tuple[str, str]:
    """`name` if it is one of his voices, else George; and its language."""
    name = name if name in VOICES else DEFAULT_VOICE
    return name, VOICES[name]


def read_pack(raw: bytes) -> dict[str, np.ndarray]:
    """DivoraVoice's pack of voices: each one's styles, a row for each length
    of line. "DVTS", then its version, how many voices, rows and columns, and
    each voice's name and numbers, all little-endian."""
    import numpy as np

    try:
        if raw[:4] != b"DVTS":
            raise ValueError("no DVTS")
        _version, count, rows, dim = struct.unpack_from("<4I", raw, 4)
        if not rows or not dim:
            raise ValueError("no styles")
        at, voices = 20, {}
        for _ in range(count):
            length, = struct.unpack_from("<I", raw, at)
            name = raw[at + 4:at + 4 + length]
            at += 4 + length
            voices[name.decode("utf-8")] = np.frombuffer(raw, "<f4", rows * dim, at).reshape(rows, dim)
            at += rows * dim * 4
    except (struct.error, ValueError) as e:
        raise CannotSpeak(f"{VOICES_FILE} can't be read: {e}") from e
    return voices


def style_for(styles: np.ndarray, ids: list[int]) -> np.ndarray:
    """The row for a line of so many tokens, its padding not counted."""
    return styles[min(len(ids) - 2, len(styles) - 1)]


# ── the engine ───────────────────────────────────────────────────────────────

class KokoroVoice:
    """Kokoro, from the files in `folder`: loaded at the first line, and kept
    until a quiet spell. One line at a time; a second waits."""

    def __init__(self, folder: str | Path, voice: str = DEFAULT_VOICE):
        self.folder = Path(folder).absolute()
        self.voice, self._lang = voice_and_language(voice)
        self._speaking = threading.Lock()
        self._quiet = QuietSpell(self._speaking, self._let_go)
        self._session = None

    def missing(self) -> list[str]:
        """What isn't there, or is where he may not look. Nothing is opened."""
        names = [MODEL_FILE, VOICES_FILE, CONFIG_FILE]
        if sys.platform == "win32":
            names += ["espeak-ng.exe", "libespeak-ng.dll", "espeak-ng-data/phontab"]
        # Not Path.is_file, which raises for a folder that is closed to him.
        lacks = [name for name in names if not os.path.isfile(self.folder / name)]
        return lacks if self._espeak()[0] else [*lacks, "espeak-ng"]

    def _espeak(self) -> tuple[str | None, Path | None]:
        """espeak-ng, and the folder its data is in when that isn't its own."""
        if sys.platform == "win32":
            return str(self.folder / "espeak-ng.exe"), self.folder
        return shutil.which("espeak-ng"), None

    def say(self, text: str) -> np.ndarray:
        """`text` in his voice: 24,000 samples a second, each from -1 to 1.
        Slow: for a worker thread."""
        import numpy as np

        if len(text) > MAX_TEXT_CHARS:
            raise CannotSpeak(f"too long to say at once ({len(text)} characters, at most {MAX_TEXT_CHARS})")
        began = time.perf_counter()
        with self._speaking:
            said = []
            try:
                for chunk in chunks(text):
                    self._load()
                    said += map(self._render, self._pieces(chunk))
            finally:
                self._quiet.used()
        if not said:
            raise NothingToSay("nothing to say")
        samples = np.concatenate(said)
        logger.info("Spoke %d characters: %.1f s of speech in %.1f s",
                    len(text), len(samples) / SAMPLE_RATE, time.perf_counter() - began)
        return samples

    def _pieces(self, chunk: str) -> list[list[int]]:
        """`chunk` as tokens, in two or more pieces when its phonemes are more
        than Kokoro takes: numbers and initials have many more of them than
        letters."""
        phonemes = self._phonemes(chunk)
        if len(phonemes) > MAX_PHONEMES and (both := halves(chunk)):
            return [ids for half in both for ids in self._pieces(half)]
        ids = token_ids(phonemes, self._vocab)
        # None that Kokoro knows: nothing to say.
        return [ids] if len(ids) > 2 else []

    def _phonemes(self, text: str) -> str:
        """`text` in phonemes, with its punctuation. espeak-ng is asked once,
        with a blank line between the clauses, and says each on a line of its
        own. Where it says one on more, or on none, which is rare, it is asked
        for each by itself."""
        cut = clauses(text)
        if not cut:
            return ""
        said, marks = [clause for clause, _ in cut], [mark for _, mark in cut]
        lines = [line for line in map(clean_ipa, self._ask("\n\n".join(said)).splitlines()) if line]
        if len(lines) != len(said):
            lines = [clean_ipa(self._ask(clause)) for clause in said]
        return punctuated(lines, marks)

    def _ask(self, text: str) -> str:
        program, data = self._espeak()
        # Not his own surroundings, which hold his bot's token.
        env = {name: os.environ[name] for name in ("SYSTEMROOT", "PATH", "HOME") if name in os.environ}
        if sys.platform == "win32":
            # espeak-ng asks for Microsoft's Visual C++ files, which Windows
            # doesn't come with. The desk's installer puts them beside Python.
            env["PATH"] = os.pathsep.join(filter(None, (os.path.dirname(sys.executable), env.get("PATH"))))
        try:
            # The newline isn't optional: --stdin overwrites the last byte.
            ran = subprocess.run(
                [program, *espeak_args(self._lang, data is not None)], cwd=data, env=env, input=text.encode("utf-8", "replace") + b"\n",
                capture_output=True, timeout=ESPEAK_TIMEOUT_SEC, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            # Its words hold the program and its arguments, never the text,
            # which goes in at stdin.
            raise CannotSpeak(f"espeak-ng couldn't be run: {e}") from e
        if ran.returncode:
            raise CannotSpeak(f"espeak-ng ended with {ran.returncode}: {ran.stderr.decode('utf-8', 'replace').strip()[:200]}")
        return ran.stdout.decode("utf-8", "replace")

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort

        began = time.perf_counter()
        self._vocab = read_vocab((self.folder / CONFIG_FILE).read_text(encoding="utf-8"))
        voices = read_pack((self.folder / VOICES_FILE).read_bytes())
        # One the pack lacks is George's too.
        self._styles = voices.get(self.voice, voices.get(DEFAULT_VOICE))
        if self._styles is None or self._styles.shape[1] != STYLE_DIM:
            raise CannotSpeak(f"{VOICES_FILE} hasn't the voice {DEFAULT_VOICE}")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = THREADS, 1
        for threads in ("intra_op", "inter_op"):
            options.add_session_config_entry(f"session.{threads}.allow_spinning", "0")
        self._giving_back = ort.RunOptions()
        self._giving_back.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        self._session = ort.InferenceSession(str(self.folder / MODEL_FILE), options, providers=["CPUExecutionProvider"])
        logger.info("Kokoro loaded in %.1f s (%s)", time.perf_counter() - began, self.voice)

    def _let_go(self) -> None:
        if self._session is not None:
            self._session = self._styles = self._vocab = self._giving_back = None
            logger.info("Kokoro let go, after a quiet spell")

    def _render(self, ids: list[int]) -> np.ndarray:
        import numpy as np

        inputs = {"tokens": np.array([ids], np.int64), "style": style_for(self._styles, ids)[None],
                  "speed": np.ones(1, np.float32)}
        return self._session.run(None, inputs, self._giving_back)[0].reshape(-1)
