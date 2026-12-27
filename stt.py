"""stt.py — faster-whisper speech-to-text for MisterFritz."""

import logging
import os
import tempfile
import threading
from contextlib import contextmanager

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent

from fritz_utils import (
    FFMPEG_PATH,
    FFPROBE_PATH,
    WHISPER_BEAM_SIZE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_INITIAL_PROMPT,
    WHISPER_LANGUAGE,
    WHISPER_MODEL,
    WHISPER_VAD_FILTER,
)
from observability import METRICS
from quiet_spell import QuietSpell

AudioSegment.converter = FFMPEG_PATH
AudioSegment.ffmpeg = FFMPEG_PATH
AudioSegment.ffprobe = FFPROBE_PATH

logger = logging.getLogger(__name__)

_whisper_model = None  # lazy-loaded singleton
# Held while it is loaded or let go: Discord and the desk both ask from a pool
# of threads, and two first clips would load it twice. Not while a clip is
# heard: CTranslate2 takes turns between them, half a minute of sound at a
# time, so a word at the desk needn't wait for the end of a long recording.
_hearing = threading.Lock()
_clips = 0  # being heard now
_vad_unusable = False  # set once Whisper's voice activity filter fails to load

_RATE = 16000             # what Whisper listens to, in samples a second
_TARGET_DBFS = -20.0      # normalise clips to this loudness level
_SILENCE_THRESH_OFFSET = -16  # dB below clip dBFS → silence threshold
_MIN_SILENCE_MS = 100     # runs of silence shorter than this are kept
# Whisper's own is four, whatever the processor has. About half of its cores,
# as two of them may be one core's; past eight there is little more to gain.
_THREADS = min(8, max(4, (os.cpu_count() or 4) // 2))


def _let_go() -> None:
    """Whisper's weights, some 250 MB, after a quiet spell. CTranslate2 reads
    them again from where it had them, in under a second. A new WhisperModel
    would ask Hugging Face for its files each time, and it left some 25 MB
    behind at each round (plan 26, E5). Not while a clip is being heard: as
    that ends, the spell begins again."""
    if _whisper_model is not None and not _clips:
        _whisper_model.model.unload_model()
        logger.info("faster-whisper model let go, after a quiet spell")


_quiet = QuietSpell(_hearing, _let_go)


def _listen_once(model) -> None:
    """Have `model` listen to a clip's first half minute once, and not twice.
    With no language set, faster-whisper has Whisper's encoder hear it to tell
    which it is, throws away what came of that, and has it hear the same again
    for the words: half the wait of a short line. Here the first is kept for
    the second. Each clip is heard on one thread, so each thread keeps its
    own; and it is used only for the very same sound, so if faster-whisper
    comes to do it otherwise, it is as if this weren't here."""
    if not hasattr(model, "detect_language"):
        return                              # before faster-whisper 1.1, which did it otherwise
    detect, encode = model.detect_language, model.encode
    kept = threading.local()

    def detect_language(audio=None, features=None, **how):
        if features is None:
            return detect(audio=audio, **how)
        if features.shape[-1] < 2:
            return "en", 0.0, []            # no speech was found: no words to come, in any language
        kept.asked, kept.first = True, None
        try:
            # Without the last frame, a hundredth of a second of the silence
            # put after the clip, which is left out for the words too.
            return detect(features=features[..., :-1], **how)
        finally:
            kept.asked = False

    def encode_once(features):
        first, kept.first = getattr(kept, "first", None), None
        if first is not None and np.array_equal(first[0], features):
            return first[1]
        heard = encode(features)
        if getattr(kept, "asked", False):
            kept.first = (features, heard)
        return heard

    model.detect_language, model.encode = detect_language, encode_once


def _get_model():
    """Whisper, loaded. Called with `_hearing` held."""
    global _whisper_model
    if _whisper_model is not None and not _whisper_model.model.model_is_loaded:
        try:
            _whisper_model.model.load_model()
            logger.info("faster-whisper model loaded again")
        except RuntimeError as e:
            logger.warning("Whisper's files can't be read again (%s): starting over", e)
            _whisper_model = None
    if _whisper_model is None:
        from faster_whisper import WhisperModel  # deferred — heavy import
        logger.info(
            "Loading faster-whisper model '%s' on device '%s' (compute_type='%s')",
            WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE,
        )
        _whisper_model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
            # 0 is as OMP_NUM_THREADS says, where somebody has set it.
            cpu_threads=0 if os.environ.get("OMP_NUM_THREADS") else _THREADS,
        )
        _listen_once(_whisper_model)
        logger.info("faster-whisper model loaded")
    return _whisper_model


@contextmanager
def _whisper():
    """Whisper, loaded, for as long as a clip is heard with it."""
    global _clips
    with _hearing:
        model = _get_model()
        _clips += 1
    try:
        yield model
    finally:
        with _hearing:
            _clips -= 1
            _quiet.used()


def _open(audio_file_path: str) -> AudioSegment:
    """The clip. pydub reads a WAV itself and has ffmpeg read the rest. On a
    PC without ffmpeg, faster-whisper's own reader does (PyAV, with FFmpeg's
    libraries in it), so a Discord voice note is heard there too."""
    try:
        return AudioSegment.from_file(audio_file_path)
    except FileNotFoundError:
        from faster_whisper.audio import decode_audio  # deferred, as the model is
        heard = decode_audio(audio_file_path, sampling_rate=_RATE)  # one channel, from -1 to 1
        return AudioSegment((heard * 32768).astype("<i2").tobytes(), sample_width=2, frame_rate=_RATE, channels=1)


def length_s(audio_file_path: str) -> float | None:
    """How long the clip is, by what its file says: none of it is decoded, so
    a long one can be turned down at once. None if the file doesn't say, or
    can't be read here."""
    try:
        import av  # deferred, and faster-whisper's: without it nothing is heard either
        with av.open(audio_file_path) as clip:
            return clip.duration / av.time_base         # no number, if it doesn't say
    except Exception as e:
        logger.debug("The length of a clip can't be read: %s", type(e).__name__)
        return None


def _preprocess(audio: AudioSegment) -> AudioSegment:
    """Normalise volume and trim leading/trailing silence."""
    # Normalise to a consistent loudness so quiet recordings aren't missed
    if audio.dBFS != float("-inf"):
        audio = audio.apply_gain(_TARGET_DBFS - audio.dBFS)

    # Trim leading/trailing silence so Whisper's VAD isn't confused by padding
    silence_thresh = audio.dBFS + _SILENCE_THRESH_OFFSET
    nonsilent = detect_nonsilent(
        audio,
        min_silence_len=_MIN_SILENCE_MS,
        silence_thresh=silence_thresh,
    )
    if nonsilent:
        audio = audio[nonsilent[0][0]:nonsilent[-1][1]]

    return audio


def _transcribe_with(model, wav_path: str, kwargs: dict):
    """model.transcribe, and without the voice activity filter, from then on,
    if the filter can't load: faster-whisper's Silero needs onnxruntime, and
    without it every clip failed, while the desk was still offered audio-in."""
    global _vad_unusable
    try:
        return model.transcribe(wav_path, **kwargs)
    except RuntimeError as e:
        if not kwargs.get("vad_filter") or "onnxruntime" not in str(e):
            raise
        _vad_unusable = True
        logger.warning(
            "Whisper's voice activity filter can't load (%s). Clips are heard "
            "without it from now on, a silent one slowly: install onnxruntime, "
            "or set WHISPER_VAD_FILTER=false.", e,
        )
        return model.transcribe(wav_path, **{**kwargs, "vad_filter": False})


def transcribe(audio_file_path: str) -> str | None:
    """
    Convert an audio file to text using local faster-whisper.

    Accepts any format readable by pydub (ogg, mp3, m4a, wav, …).
    Returns the transcribed string, or None on failure.
    """
    wav_path = None
    try:
        audio = _open(audio_file_path)
        audio = audio.set_frame_rate(_RATE).set_channels(1)
        audio = _preprocess(audio)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        audio.export(wav_path, format="wav")
        logger.info("Preprocessed '%s' → '%s' for Whisper", audio_file_path, wav_path)

        kwargs = dict(
            beam_size=WHISPER_BEAM_SIZE,
            initial_prompt=WHISPER_INITIAL_PROMPT,
            # What Silero hears no speech in is passed over, not decoded: a
            # clip of a quiet room comes back "" quickly (see fritz_utils).
            vad_filter=WHISPER_VAD_FILTER and not _vad_unusable,
        )
        if WHISPER_LANGUAGE:
            kwargs["language"] = WHISPER_LANGUAGE

        with _whisper() as model:
            segments, info = _transcribe_with(model, wav_path, kwargs)
            # They come as they are heard, so they are all read in here.
            text = " ".join(seg.text for seg in segments).strip()
        # How much was heard at INFO, and the words only at DEBUG: they are
        # the speaker's. (main_discord logs a Discord voice note's so too.)
        logger.info(
            "Whisper transcription (lang=%s, prob=%.2f): %d characters",
            info.language, info.language_probability, len(text),
        )
        logger.debug("Whisper transcription: %r", text)
        # "" for a clip Whisper heard nothing in — silence, a half second
        # of fumbling, a recording of a quiet room — and None only when the
        # transcription itself failed. Both used to come back as None, so the
        # caller could not tell "you said nothing" from "I could not hear
        # you", and ended up saying neither.
        return text

    except Exception as exc:
        METRICS.record_error("whisper_stt", exc)
        logger.warning("Whisper STT failed for '%s': %s", audio_file_path, exc)
        return None

    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
