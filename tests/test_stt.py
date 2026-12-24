"""
Tests for stt.py (faster-whisper speech-to-text).

All heavy dependencies (faster_whisper, pydub) are mocked so no model
download or audio file is required to run these tests.
"""
import importlib.util
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_faster_whisper_stub(transcription: str = "hello world"):
    """
    Return a (stub_module, mock_model, MockWhisperModel) triple.

    faster-whisper API:
        model = WhisperModel(name, device=..., compute_type=...)
        segments, info = model.transcribe(path, ...)
        text = " ".join(seg.text for seg in segments)
    """
    stub = types.ModuleType("faster_whisper")

    mock_segment = MagicMock()
    mock_segment.text = transcription

    mock_info = MagicMock()
    mock_info.language = "en"
    mock_info.language_probability = 0.99

    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([mock_segment], mock_info)

    MockWhisperModel = MagicMock(return_value=mock_model)
    stub.WhisperModel = MockWhisperModel

    return stub, mock_model, MockWhisperModel


def _make_audio_mock(dbfs: float = -20.0):
    """Return a pydub AudioSegment mock that supports the full processing chain."""
    audio = MagicMock()
    audio.dBFS = dbfs
    audio.set_frame_rate.return_value = audio
    audio.set_channels.return_value = audio
    audio.apply_gain.return_value = audio
    audio.__getitem__ = MagicMock(return_value=audio)  # audio[start:end]
    return audio


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestTranscribe(unittest.TestCase):

    def setUp(self):
        import stt
        stt._whisper_model = None
        stt._vad_unusable = False
        stt._clips = 0

    def tearDown(self):
        import stt
        stt._whisper_model = None
        stt._vad_unusable = False
        stt._clips = 0

    # ------------------------------------------------------------------
    # Happy path
    # ------------------------------------------------------------------

    def test_returns_transcribed_text(self):
        """Happy path: audio file → transcribed string."""
        stub, _, _ = _make_faster_whisper_stub("good evening")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertEqual(result, "good evening")

    def test_logs_how_much_was_heard_never_what_but_at_debug(self):
        """A voice note's words are the speaker's: INFO says how many
        characters were heard, and only DEBUG says them."""
        stub, _, _ = _make_faster_whisper_stub("remind me about the biopsy")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            with self.assertLogs("stt", level="DEBUG") as caught:
                stt.transcribe("audio.ogg")

        info = [r.getMessage() for r in caught.records
                if r.levelname == "INFO" and r.getMessage().startswith("Whisper transcription")]
        self.assertEqual(info, ["Whisper transcription (lang=en, prob=0.99): 26 characters"])
        debug = [r.getMessage() for r in caught.records if r.levelname == "DEBUG"]
        self.assertTrue(any("biopsy" in m for m in debug), debug)
        self.assertFalse(any("biopsy" in r.getMessage() for r in caught.records if r.levelno > 10))

    def test_joins_multiple_segments(self):
        """Multiple segments are joined with spaces into a single string."""
        stub = types.ModuleType("faster_whisper")
        seg1, seg2 = MagicMock(), MagicMock()
        seg1.text = "Hello"
        seg2.text = "world"
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.99
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([seg1, seg2], info)
        stub.WhisperModel = MagicMock(return_value=mock_model)
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertEqual(result, "Hello world")

    def test_strips_whitespace_from_result(self):
        """Leading/trailing whitespace in Whisper output is stripped."""
        stub, _, _ = _make_faster_whisper_stub("  hello there  ")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertEqual(result, "hello there")

    # ------------------------------------------------------------------
    # Failure / edge cases
    # ------------------------------------------------------------------

    def test_returns_none_on_model_load_failure(self):
        """WhisperModel() raising → returns None, does not propagate."""
        stub = types.ModuleType("faster_whisper")
        stub.WhisperModel = MagicMock(side_effect=RuntimeError("CUDA OOM"))
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertIsNone(result)

    def test_returns_none_on_transcribe_failure(self):
        """model.transcribe() raising → returns None, does not propagate."""
        stub = types.ModuleType("faster_whisper")
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("inference error")
        stub.WhisperModel = MagicMock(return_value=mock_model)
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertIsNone(result)

    def test_returns_empty_string_when_the_clip_held_no_speech(self):
        """A clip with no speech in it → "", not None.

        Both used to be None, so the caller could not tell "you said nothing"
        from "I could not hear you" and said neither. main_discord now answers
        each differently, which is only possible because of this.
        """
        stub, _, _ = _make_faster_whisper_stub("")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertEqual(result, "")

    def test_whitespace_only_is_no_speech_either(self):
        """Whitespace-only transcription → "", for the same reason."""
        stub, _, _ = _make_faster_whisper_stub("   ")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            result = stt.transcribe("audio.ogg")

        self.assertEqual(result, "")

    def test_returns_none_on_audio_load_failure(self):
        """AudioSegment.from_file() raising → returns None, does not propagate."""
        stub, _, _ = _make_faster_whisper_stub("ignored")

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", side_effect=Exception("bad file")):
            import stt
            result = stt.transcribe("not_a_real_file.ogg")

        self.assertIsNone(result)

    def test_a_voice_note_is_heard_without_ffmpeg(self):
        """No ffmpeg on the PC: faster-whisper's own decoder reads the clip,
        sample for sample."""
        import numpy as np
        import wave

        samples = np.array([0, 8000, -8000, 32767, -32768] * 3200, dtype="<i2")
        stub, model, _ = _make_faster_whisper_stub("good evening")
        audio = types.ModuleType("faster_whisper.audio")
        audio.decode_audio = MagicMock(return_value=samples.astype("float32") / 32768)
        heard = {}

        def transcribe(path, **_):
            with wave.open(path) as w:
                # Told here: unittest takes minutes over how two long clips differ.
                heard.update(rate=w.getframerate(), channels=w.getnchannels(), same=w.readframes(w.getnframes()) == samples.tobytes())
            return model.transcribe.return_value

        model.transcribe.side_effect = transcribe
        with patch.dict(sys.modules, {"faster_whisper": stub, "faster_whisper.audio": audio}), \
             patch("stt.AudioSegment.from_file", side_effect=FileNotFoundError("ffprobe")), \
             patch("stt._preprocess", side_effect=lambda clip: clip):
            import stt
            self.assertEqual(stt.transcribe("voice-message.ogg"), "good evening")
        audio.decode_audio.assert_called_once_with("voice-message.ogg", sampling_rate=16000)
        self.assertEqual(heard, {"rate": 16000, "channels": 1, "same": True})

    def test_returns_none_without_ffmpeg_or_faster_whisper(self):
        with patch.dict(sys.modules, {"faster_whisper": None, "faster_whisper.audio": None}), \
             patch("stt.AudioSegment.from_file", side_effect=FileNotFoundError("ffprobe")):
            import stt
            self.assertIsNone(stt.transcribe("voice-message.ogg"))

    # ------------------------------------------------------------------
    # Singleton
    # ------------------------------------------------------------------

    def test_model_loaded_only_once(self):
        """WhisperModel must be constructed exactly once across multiple calls."""
        stub, _, MockWhisperModel = _make_faster_whisper_stub("hi")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            stt.transcribe("a.ogg")
            stt.transcribe("b.ogg")
            stt.transcribe("c.ogg")

        MockWhisperModel.assert_called_once()

    def _heard_each(self, stub, *paths):
        import stt
        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=_make_audio_mock()), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            return [stt.transcribe(path) for path in paths]

    def test_its_weights_are_let_go_after_a_quiet_spell_and_read_again(self):
        import stt
        stub, model, made = _make_faster_whisper_stub("hi")
        weights = model.model
        weights.model_is_loaded = True
        weights.unload_model.side_effect = lambda: setattr(weights, "model_is_loaded", False)
        weights.load_model.side_effect = lambda: setattr(weights, "model_is_loaded", True)
        with patch.object(stt, "_quiet", stt.QuietSpell(stt._hearing, stt._let_go, 0.1)):
            self._heard_each(stub, "a.ogg")
            weights.unload_model.assert_not_called()
            end = time.monotonic() + 5
            while weights.model_is_loaded and time.monotonic() < end:
                time.sleep(0.01)
        weights.unload_model.assert_called_once_with()
        model.transcribe.side_effect = lambda *a, **k: (
            self.assertTrue(weights.model_is_loaded), ([types.SimpleNamespace(text="hi")], MagicMock(language_probability=1.0)))[1]
        self.assertEqual(self._heard_each(stub, "b.ogg", "c.ogg"), ["hi", "hi"])
        weights.load_model.assert_called_once_with()
        made.assert_called_once()       # which asks Hugging Face for its files

    def test_its_files_gone_meanwhile_it_starts_over(self):
        import stt
        stub, model, made = _make_faster_whisper_stub("hi")
        model.model.model_is_loaded = False
        model.model.load_model.side_effect = RuntimeError("Unable to open file 'model.bin'")
        stt._whisper_model = model
        with self.assertLogs(stt.logger, "WARNING"):
            self.assertEqual(self._heard_each(stub, "a.ogg"), ["hi"])
        made.assert_called_once()

    def test_nothing_to_let_go_of(self):
        import stt
        stt._let_go()

    def test_a_clip_that_fails_begins_the_spell_too(self):
        import stt
        stub, model, _ = _make_faster_whisper_stub()
        model.transcribe.side_effect = RuntimeError("no memory")
        with patch.object(stt._quiet, "used") as used:
            self.assertEqual(self._heard_each(stub, "a.ogg"), [None])
        used.assert_called_once_with()

    def _together(self, model, stub, words, paths):
        """`paths` heard at once, each by `words`, which has the clip's name;
        returns what each heard, in the order they ended."""
        import stt
        model.transcribe.side_effect = lambda path, **k: (
            words(threading.current_thread().name), MagicMock(language_probability=1.0))
        heard = []
        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=_make_audio_mock()), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            clips = [threading.Thread(target=lambda p=p: heard.append((p, stt.transcribe(p))), name=p) for p in paths]
            for clip in clips:
                clip.start()
            for clip in clips:
                clip.join(10)
        self.assertEqual(stt._clips, 0)
        return heard

    def test_first_clips_together_load_it_once(self):
        """The desk and Discord ask from a pool of threads."""
        stub, model, made = _make_faster_whisper_stub()
        made.side_effect = lambda *a, **k: (time.sleep(0.05), model)[1]
        heard = self._together(model, stub, lambda _: [types.SimpleNamespace(text="hi")], ["a", "b", "c", "d"])
        self.assertEqual(sorted(heard), [(name, "hi") for name in "abcd"])
        made.assert_called_once()

    def test_a_word_doesnt_wait_for_the_end_of_a_long_recording(self):
        stub, model, _ = _make_faster_whisper_stub()
        said, begun = threading.Event(), threading.Event()

        def words(clip):
            if clip == "long":
                begun.set()
                yield types.SimpleNamespace(text="once" if said.wait(5) else "nobody else was heard")
            else:
                begun.wait(5)
                yield types.SimpleNamespace(text="stop")
                said.set()
        # Which of them ends last is chance: `said` is set before the short one is back.
        self.assertEqual(sorted(self._together(model, stub, words, ["long", "short"])),
                         [("long", "once"), ("short", "stop")])

    def test_never_let_go_while_a_clip_is_heard(self):
        """One longer than a quiet spell; and the spell begins as it ends."""
        import stt
        stub, model, _ = _make_faster_whisper_stub()
        weights = model.model

        def words(_):
            time.sleep(0.3)
            weights.unload_model.assert_not_called()
            yield types.SimpleNamespace(text="hi")
        with patch.object(stt, "_quiet", stt.QuietSpell(stt._hearing, stt._let_go, 0.1)):
            with stt._hearing:
                stt._quiet.used()       # by a clip before
            self.assertEqual(self._together(model, stub, words, ["a"]), [("a", "hi")])
            end = time.monotonic() + 5
            while not weights.unload_model.called and time.monotonic() < end:
                time.sleep(0.01)
        weights.unload_model.assert_called_once_with()

    def test_one_that_wont_load_isnt_counted(self):
        import stt
        stub, model, made = _make_faster_whisper_stub("hi")
        made.side_effect = [RuntimeError("no memory"), model]
        self.assertEqual(self._heard_each(stub, "a.ogg"), [None])
        self.assertEqual(stt._clips, 0)
        self.assertEqual(self._heard_each(stub, "a.ogg"), ["hi"])

    # ------------------------------------------------------------------
    # Audio preprocessing
    # ------------------------------------------------------------------

    def test_audio_resampled_to_16khz_mono(self):
        """Audio is converted to 16 kHz mono before preprocessing."""
        stub, _, _ = _make_faster_whisper_stub("test")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            stt.transcribe("audio.ogg")

        audio.set_frame_rate.assert_called_once_with(16000)
        audio.set_channels.assert_called_once_with(1)

    def test_normalisation_applied_to_non_silent_audio(self):
        """apply_gain must be called when audio is not completely silent."""
        stub, _, _ = _make_faster_whisper_stub("test")
        audio = _make_audio_mock(dbfs=-35.0)  # quiet audio

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            stt.transcribe("audio.ogg")

        audio.apply_gain.assert_called_once()

    def test_normalisation_skipped_for_silent_audio(self):
        """apply_gain must NOT be called when dBFS is -inf (completely silent)."""
        stub, _, _ = _make_faster_whisper_stub("")
        audio = _make_audio_mock(dbfs=float("-inf"))

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[]):
            import stt
            stt.transcribe("audio.ogg")

        audio.apply_gain.assert_not_called()

    def test_silence_trim_applied_when_nonsilent_regions_found(self):
        """Audio is sliced to the nonsilent region when detect_nonsilent returns data."""
        stub, _, _ = _make_faster_whisper_stub("trimmed")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[200, 800]]):
            import stt
            stt.transcribe("audio.ogg")

        audio.__getitem__.assert_called_once()

    def test_silence_trim_skipped_when_all_silent(self):
        """Audio is not sliced when detect_nonsilent returns empty list."""
        stub, _, _ = _make_faster_whisper_stub("")
        audio = _make_audio_mock(dbfs=float("-inf"))

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[]):
            import stt
            stt.transcribe("audio.ogg")

        audio.__getitem__.assert_not_called()

    # ------------------------------------------------------------------
    # Temp file cleanup
    # ------------------------------------------------------------------

    def test_temp_wav_deleted_on_success(self):
        """Temporary WAV file is removed after a successful transcription."""
        stub, _, _ = _make_faster_whisper_stub("cleanup test")
        audio = _make_audio_mock()
        created = []

        def fake_export(path, format):
            open(path, "w").close()
            created.append(path)

        audio.export = fake_export

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            stt.transcribe("audio.ogg")

        for p in created:
            self.assertFalse(os.path.exists(p), f"Temp file not cleaned up: {p}")

    def test_temp_wav_deleted_on_failure(self):
        """Temporary WAV is removed even when Whisper raises."""
        stub = types.ModuleType("faster_whisper")
        stub.WhisperModel = MagicMock(side_effect=Exception("fail"))
        audio = _make_audio_mock()
        created = []

        def fake_export(path, format):
            open(path, "w").close()
            created.append(path)

        audio.export = fake_export

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]):
            import stt
            stt.transcribe("audio.ogg")

        for p in created:
            self.assertFalse(os.path.exists(p), f"Temp file not cleaned up: {p}")

    # ------------------------------------------------------------------
    # Whisper kwargs
    # ------------------------------------------------------------------

    def test_language_forwarded_when_set(self):
        """WHISPER_LANGUAGE is forwarded to model.transcribe() when set."""
        stub, mock_model, _ = _make_faster_whisper_stub("bonjour")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
             patch("stt.WHISPER_LANGUAGE", "fr"):
            import stt
            stt.transcribe("audio.ogg")

        _, kwargs = mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("language"), "fr")

    def test_language_not_forwarded_when_none(self):
        """language kwarg is absent when WHISPER_LANGUAGE is None."""
        stub, mock_model, _ = _make_faster_whisper_stub("hello")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
             patch("stt.WHISPER_LANGUAGE", None):
            import stt
            stt.transcribe("audio.ogg")

        _, kwargs = mock_model.transcribe.call_args
        self.assertNotIn("language", kwargs)

    def test_beam_size_forwarded(self):
        """WHISPER_BEAM_SIZE is forwarded to model.transcribe()."""
        stub, mock_model, _ = _make_faster_whisper_stub("test")
        audio = _make_audio_mock()

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
             patch("stt.WHISPER_BEAM_SIZE", 8):
            import stt
            stt.transcribe("audio.ogg")

        _, kwargs = mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("beam_size"), 8)

    def test_initial_prompt_forwarded(self):
        """WHISPER_INITIAL_PROMPT is forwarded to model.transcribe()."""
        stub, mock_model, _ = _make_faster_whisper_stub("test")
        audio = _make_audio_mock()
        prompt = "Custom context prompt."

        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
             patch("stt.WHISPER_INITIAL_PROMPT", prompt):
            import stt
            stt.transcribe("audio.ogg")

        _, kwargs = mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), prompt)

    def test_vad_filter_forwarded(self):
        """WHISPER_VAD_FILTER is forwarded as vad_filter, on or off: on, a
        clip of a quiet room is passed over rather than decoded."""
        for on in (True, False):
            with self.subTest(on=on):
                stub, mock_model, _ = _make_faster_whisper_stub("test")
                audio = _make_audio_mock()
                with patch.dict(sys.modules, {"faster_whisper": stub}), \
                     patch("stt.AudioSegment.from_file", return_value=audio), \
                     patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
                     patch("stt.WHISPER_VAD_FILTER", on), \
                     patch("stt._whisper_model", None):
                    import stt
                    stt.transcribe("audio.ogg")
                _, kwargs = mock_model.transcribe.call_args
                self.assertIs(kwargs.get("vad_filter"), on)

    def _heard(self, mock_model, stub):
        audio = _make_audio_mock()
        with patch.dict(sys.modules, {"faster_whisper": stub}), \
             patch("stt.AudioSegment.from_file", return_value=audio), \
             patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
             patch("stt.WHISPER_VAD_FILTER", True):
            import stt
            return stt.transcribe("audio.ogg")

    def test_heard_without_the_filter_from_then_on_when_it_cannot_load(self):
        """faster-whisper raises this before a segment when onnxruntime is
        missing or won't load: every clip failed, though audio-in was offered."""
        stub, mock_model, _ = _make_faster_whisper_stub("hello")
        heard = mock_model.transcribe.return_value
        mock_model.transcribe.side_effect = [
            RuntimeError("Applying the VAD filter requires the onnxruntime package"), heard, heard]
        import stt
        with self.assertLogs(stt.logger, "WARNING") as logs:
            self.assertEqual(self._heard(mock_model, stub), "hello")
        self.assertIn("WHISPER_VAD_FILTER=false", logs.output[0])
        self.assertEqual([c.kwargs["vad_filter"] for c in mock_model.transcribe.call_args_list], [True, False])
        self.assertEqual(self._heard(mock_model, stub), "hello")
        self.assertEqual([c.kwargs["vad_filter"] for c in mock_model.transcribe.call_args_list],
                         [True, False, False], "not tried again")

    def test_any_other_failure_is_still_a_failure(self):
        for error, vad in ((RuntimeError("CUDA failed"), True),
                           (RuntimeError("requires the onnxruntime package"), False)):
            with self.subTest(error=str(error), vad=vad):
                stub, mock_model, _ = _make_faster_whisper_stub("hello")
                mock_model.transcribe.side_effect = error
                audio = _make_audio_mock()
                with patch.dict(sys.modules, {"faster_whisper": stub}), \
                     patch("stt.AudioSegment.from_file", return_value=audio), \
                     patch("stt.detect_nonsilent", return_value=[[0, 1000]]), \
                     patch("stt.WHISPER_VAD_FILTER", vad), \
                     patch("stt._whisper_model", None):
                    import stt
                    self.assertIsNone(stt.transcribe("audio.ogg"))
                self.assertEqual(mock_model.transcribe.call_count, 1)
                self.assertFalse(stt._vad_unusable)



class TestHowLongAClipIs(unittest.TestCase):
    """Read from what the file says of itself (discord_reading asks before a
    recording is listened to)."""

    def _length(self, av):
        import stt
        with patch.dict(sys.modules, {"av": av}):
            return stt.length_s("clip.mp3")

    def test_as_its_file_says(self):
        av = types.ModuleType("av")
        av.time_base, av.open = 1_000_000, MagicMock()
        clip = av.open.return_value.__enter__.return_value
        clip.duration = 90_500_000
        self.assertEqual(self._length(av), 90.5)
        av.open.assert_called_once_with("clip.mp3")
        clip.duration = None
        self.assertIsNone(self._length(av), "one that doesn't say")
        av.open.side_effect = ValueError("no clip")
        self.assertIsNone(self._length(av))
        self.assertIsNone(self._length(None), "nothing here to read it with")

    @unittest.skipUnless(importlib.util.find_spec("av"), "needs the voice extra's PyAV")
    def test_of_a_real_one(self):
        import wave

        import stt
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "clip.wav")
            with wave.open(path, "wb") as clip:
                clip.setnchannels(1)
                clip.setsampwidth(2)
                clip.setframerate(16000)
                clip.writeframes(b"\0\0" * 24000)
            self.assertEqual(stt.length_s(path), 1.5)
            self.assertIsNone(stt.length_s(os.path.join(folder, "none.wav")))


if __name__ == "__main__":
    unittest.main()
