"""What he says aloud on Discord, and which voice says it (speech.py, plan 23,
R40). No voice is loaded: Kokoro's files aren't there, or are empty, and XTTS
is a stand-in."""
import contextlib
import genericpath
import io
import math
import os
import pathlib
import sys
import tempfile
import types
import unittest
import wave
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import discord
import numpy as np

import fritz_utils
import kokoro_voice
import speech
from kokoro_voice import KokoroVoice, NothingToSay
from scheduler import moment
from tests.test_kokoro_voice import WINDOWS_FILES

RATE = 24_000
XTTS = speech.Xtts


class Voices(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        self.xtts = MagicMock(name="Xtts")
        for patcher in (patch.object(speech, "_voice", None), patch.object(speech, "Xtts", self.xtts),
                        patch.multiple(fritz_utils, KOKORO_DIR=str(self.folder), KOKORO_VOICE="bm_george",
                                       VOICE_ENGINE="kokoro"),
                        patch.object(kokoro_voice.shutil, "which", lambda name: f"/usr/bin/{name}")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fetch(self):
        for name in (kokoro_voice.MODEL_FILE, kokoro_voice.VOICES_FILE, kokoro_voice.CONFIG_FILE, *WINDOWS_FILES):
            (self.folder / name).parent.mkdir(exist_ok=True)
            (self.folder / name).touch()


class TestWhichVoice(Voices):
    def test_kokoro_as_soon_as_it_is_fetched(self):
        """With him running already: nobody should have to start him again."""
        self.assertIsNone(speech.voice())
        self.assertIsNotNone(speech.lacking())
        self.fetch()
        with self.assertLogs("speech", "INFO") as log:
            voice = speech.voice()
        self.assertIsInstance(voice, KokoroVoice)
        self.assertEqual(log.output, ["INFO:speech:He speaks as bm_george, with Kokoro."])
        self.assertIsNone(speech.lacking())
        self.assertIs(speech.voice(), voice, "and it is kept, with its model")
        self.xtts.assert_not_called()

    def test_and_in_the_extras_place(self):
        speech.load()
        self.assertIs(speech.voice(), self.xtts.return_value)
        self.fetch()
        self.assertIsInstance(speech.voice(), KokoroVoice)

    def test_what_he_lacks_is_what_would_help(self):
        """The desktop app is Windows' alone; elsewhere the script wants a
        folder, whose name he reads as he starts, and espeak-ng is the
        system's."""
        with patch.object(sys, "platform", "win32"):
            self.assertIn("The desktop app fetches it (Settings › Voice)", speech.lacking())
            self.assertIn("only ask me again", speech.lacking())
            self.assertIn("If `KOKORO_DIR` is set I look there alone", speech.lacking())
            self.assertNotIn(str(self.folder), speech.lacking(), "whose name may be somebody's")
        with patch.object(sys, "platform", "linux"):
            said = speech.lacking()
            for part in ("fetch_voice.py --dest`", "`KOKORO_DIR`", "`espeak-ng`", "restart me"):
                self.assertIn(part, said)
            self.assertNotIn("desktop app", said)
            with patch.object(kokoro_voice.shutil, "which", lambda name: None):
                self.assertEqual(speech.lacking(), said)
                self.fetch()
                self.assertIn("Install the system's; then only ask me again.", speech.lacking())
            self.assertIsNone(speech.lacking())

    def test_a_folder_that_is_closed_to_him_stops_nothing(self):
        """All that follows in on_ready, the commands and the schedules, waits
        for this one."""
        self.fetch()
        self.xtts.side_effect = ImportError("No module named 'torch'")
        with patch("os.stat", side_effect=PermissionError(13, "Permission denied")), \
                patch("os.path.isfile", genericpath.isfile), self.assertLogs("speech", "WARNING") as log:
            speech.load()
            self.assertIsNone(speech.voice())
            self.assertIsNotNone(speech.lacking())
        self.assertIn("kokoro-v1.0.int8.onnx", log.output[0])
        with patch.object(speech, "_kokoro", side_effect=RuntimeError("anything")), self.assertLogs("speech", "ERROR"):
            speech.load()

    def test_the_voice_he_is_given(self):
        self.fetch()
        with patch.object(fritz_utils, "KOKORO_VOICE", "af_heart"):
            self.assertEqual(speech.voice().voice, "af_heart")

    def test_a_voice_he_hasnt_is_said_and_is_george(self):
        with patch.object(fritz_utils, "KOKORO_VOICE", "Baldur"):
            with self.assertNoLogs("speech"):
                speech.voice()              # not at each look
            self.fetch()
            with self.assertLogs("speech", "WARNING") as log:
                self.assertEqual(speech.voice().voice, "bm_george")
        self.assertIn("af_heart, af_bella", log.output[0])

    def test_he_starts_with_kokoro_when_it_is_there(self):
        self.fetch()
        speech.load()
        self.assertIsInstance(speech.voice(), KokoroVoice)
        self.xtts.assert_not_called()

    def test_without_it_the_extra_speaks_if_it_is_installed(self):
        speech.load()
        self.assertIs(speech.voice(), self.xtts.return_value)
        self.assertIsNone(speech.lacking())
        speech.load()
        self.xtts.assert_called_once()

    def test_the_extra_when_it_is_asked_for(self):
        self.fetch()
        with patch.object(fritz_utils, "VOICE_ENGINE", "xtts"):
            self.assertIsNone(speech.voice())
            self.assertIn('pip install -c requirements.txt -e ".[voice]"', speech.lacking())
            self.xtts.side_effect = ImportError("No module named 'torch'")
            with self.assertLogs("speech", "WARNING") as log:
                speech.load()
            self.assertNotIn("Kokoro", log.output[0], "which he wasn't asked for")
            self.xtts.side_effect = None
            speech.load()
            self.assertIs(speech.voice(), self.xtts.return_value)

    def test_neither_is_a_warning_that_says_what_isnt_there(self):
        self.xtts.side_effect = ImportError("No module named 'torch'")
        with self.assertLogs("speech", "WARNING") as log:
            speech.load()
        self.assertEqual([r.levelname for r in log.records], ["WARNING"])
        for says in ("/voice is disabled", str(self.folder), "kokoro-v1.0.int8.onnx", "No module named 'torch'"):
            self.assertIn(says, log.output[0])
        self.assertIsNone(speech.voice())

    def test_an_extra_that_is_broken_is_an_error_and_stops_nothing(self):
        self.xtts.side_effect = RuntimeError("CUDA out of memory")
        with self.assertLogs("speech", "ERROR") as log:
            speech.load()
        self.assertIn("CUDA out of memory", log.output[0])
        self.assertIsNone(speech.voice())


@contextlib.contextmanager
def coqui(engine):
    """Coqui's library, as far as his voice goes into it: the class whose
    ask_tos asks at the console (TTS/utils/manage.py, 0.27.3), and `engine`,
    which is given it, for TTSEngine."""
    class ModelManager:
        @staticmethod
        def ask_tos(folder):
            raise AssertionError("asked at the console, for good")

        def fetch(self, agreed):
            if not agreed and not self.ask_tos("its folder"):
                raise Exception(" [!] You must agree to the terms of service to use this model.")

    manage = types.SimpleNamespace(ModelManager=ModelManager)
    with patch.dict("sys.modules", {"TTS": types.ModuleType("TTS"), "TTS.utils": types.ModuleType("TTS.utils"),
                                    "TTS.utils.manage": manage,
                                    "tts": types.SimpleNamespace(TTSEngine=lambda: engine(ModelManager()))}):
        yield ModelManager


class TestItsLicence(Voices):
    """Coqui's, for non-commercial use: whether it is agreed to is the
    owner's to say, and nobody is waited for."""

    def setUp(self):
        super().setUp()
        for patcher in (patch.object(speech, "Xtts", XTTS), patch.object(speech, "_not_agreed", False)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_unagreed_he_has_no_voice_and_says_how_to_agree(self):
        with coqui(lambda manager: manager.fetch(False)) as manager, self.assertLogs("speech", "WARNING") as log, \
                patch.object(fritz_utils, "VOICE_ENGINE", "xtts"), patch("builtins.input", side_effect=AssertionError):
            asks = manager.ask_tos
            speech.load()
            self.assertIs(manager.ask_tos, asks, "his own to ask again")
            self.assertIsNone(speech.voice())
            for part in ("licence", "`COQUI_TOS_AGREED=1`", "coqui.ai/cpml"):
                self.assertIn(part, speech.lacking())
        self.assertEqual([r.levelname for r in log.records], ["WARNING"])
        self.assertIn("set COQUI_TOS_AGREED=1", log.output[0])
        self.assertNotIn("COQUI_TOS_AGREED", os.environ, "never for them")

    def test_agreed_it_is_only_fetched(self):
        engine = MagicMock()
        with coqui(lambda manager: manager.fetch(True) or engine):
            speech.load()
        self.assertIs(speech.voice()._engine, engine)

    def test_what_else_goes_wrong_is_still_an_error(self):
        def breaks(manager):
            raise RuntimeError("CUDA out of memory")
        with coqui(breaks), self.assertLogs("speech", "ERROR") as log:
            speech.load()
        self.assertIn("CUDA out of memory", log.output[0])
        self.assertFalse(speech._loading.locked(), "and it can be tried again")


class TestXtts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = pathlib.Path(folder.name) / "speech_1.wav"
        engine = MagicMock(generate_speech=MagicMock(return_value=str(self.file)))
        with coqui(lambda manager: engine):
            self.xtts = speech.Xtts()

    def test_its_file_is_read_and_goes(self):
        self.file.write_bytes(speech.as_wav(np.array([0, 0.5, -0.5], np.float32)))
        np.testing.assert_allclose(self.xtts.say("Good evening"), [0, 0.5, -0.5], atol=1e-4)
        self.assertFalse(self.file.exists())

    def test_nor_does_one_that_cant_be_read_stay(self):
        self.file.write_bytes(b"not a wav")
        with self.assertRaises(wave.Error):
            self.xtts.say("Good evening")
        self.assertFalse(self.file.exists())


class TestWhatIsSaid(unittest.TestCase):
    def test_it_is_for_the_ear(self):
        at = datetime(datetime.now(timezone.utc).year, 12, 23, 14, tzinfo=timezone.utc)
        for text, said in (
            ("**Good evening**, sir. See [the page](https://example.com/a_b).", ["Good evening, sir.", "See the page."]),
            ("## Today\n- The *kettle* is on.\n- So is `the light`.", ["Today, The kettle is on.", "So is the light."]),
            (f"It is at <t:{at.timestamp():.0f}:F> (<t:{at.timestamp():.0f}:R>), sir.",
             [f"It is at {at:%A} 23 December at 2 PM (UTC), sir."]),
            # With its year, once that is over.
            ("It was at <t:1608732000:F>, sir.", ["It was at Wednesday 23 December 2020 at 2 PM (UTC), sir."]),
            ("Ask <@123>, <@!4>, <@&5> or <#6> <a:wave:78>now.", ["Ask , ,  or now."]),
            ("", []), ("  \n ", []),
        ):
            with self.subTest(text), patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "UTC"):
                self.assertEqual([" ".join(s.split()) for s in speech.sentences(text)], [" ".join(s.split()) for s in said])

    def test_the_rest_of_a_long_one_isnt(self):
        sentence = "This sentence is of forty characters, I. "
        self.assertEqual(speech.LONGEST_CHARS, 50 * 40)
        with self.assertNoLogs("speech"):
            self.assertEqual(speech.sentences(sentence * 50), [sentence.strip()] * 50)
        with self.assertLogs("speech", "INFO") as log:
            said = speech.sentences(sentence * 51)
        self.assertEqual(len(said), 50)
        self.assertNotIn("forty", log.output[0])

    def test_nor_the_rest_of_one_long_sentence(self):
        [said] = speech.sentences("word " * 500)
        self.assertEqual((len(said), said[-5:]), (1_999, " word"))
        [said] = speech.sentences("w" * 2_500)
        self.assertEqual(len(said), 2_000)

    def test_a_sentence_after_another(self):
        speaker = MagicMock()
        speaker.say.side_effect = lambda s: np.full(2, len(s), np.float32)
        self.assertEqual(speech.say(speaker, "Good evening, sir. How do you do, sir?").tolist(), [18, 18, 19, 19])

    def test_what_has_no_words_is_passed_over(self):
        speaker = MagicMock()
        speaker.say.side_effect = [np.ones(1), NothingToSay(), np.ones(2)]
        self.assertEqual(len(speech.say(speaker, "Good evening, sir. ? ! ? ! ? ! ? How do you do, sir?")), 3)
        speaker.say.side_effect = NothingToSay()
        self.assertIsNone(speech.say(speaker, "?!"))
        self.assertIsNone(speech.say(speaker, ""))

    def test_what_goes_wrong_is_the_callers(self):
        speaker = MagicMock(say=MagicMock(side_effect=kokoro_voice.CannotSpeak("no phontab")))
        with self.assertRaises(kokoro_voice.CannotSpeak):
            speech.say(speaker, "Good evening")


def tone(hertz, rate, seconds=0.1, loud=0.5):
    return (loud * np.sin(2 * math.pi * hertz * np.arange(int(rate * seconds)) / rate)).astype(np.float32)


class TestAsDiscordTakesIt(unittest.TestCase):
    def test_a_file_anybody_can_play(self):
        raw = speech.as_wav(np.array([0, 1, -1, 2, -2], np.float32))
        with wave.open(io.BytesIO(raw)) as f:
            self.assertEqual(f.getparams()[:4], (1, 2, RATE, 5))
        np.testing.assert_allclose(speech.read_wav(raw), [0, 1, -1, 1, -1], atol=1e-4)

    def test_only_his_own_kind_is_read(self):
        for channels, width, rate in ((2, 2, RATE), (1, 1, RATE), (1, 2, 22_050)):
            out = io.BytesIO()
            with wave.open(out, "wb") as f:
                f.setnchannels(channels)
                f.setsampwidth(width)
                f.setframerate(rate)
                f.writeframes(bytes(8))
            with self.subTest(rate), self.assertRaisesRegex(ValueError, "not the sound he makes"):
                speech.read_wav(out.getvalue())

    def test_twice_the_rate_is_the_same_sound(self):
        for hertz in (200, 1_000, 8_000):
            slow, fast = tone(hertz, RATE), tone(hertz, 2 * RATE)
            made = speech.doubled(slow)
            np.testing.assert_array_equal(made[0::2], slow)
            self.assertEqual(len(made), len(fast))
            # But for the ends, where there is nothing on one side.
            np.testing.assert_allclose(made[64:-64], fast[64:-64], atol=2e-3)
        for short in (1, 5, 31, 32, 33):
            self.assertEqual(len(speech.doubled(np.ones(short, np.float32))), 2 * short)

    def test_a_call_plays_all_of_it_in_both_ears(self):
        """In whole frames of a fiftieth of a second: the library leaves out a
        last one that isn't."""
        samples = tone(300, RATE, seconds=0.105)
        source = speech.for_a_channel(samples)
        self.assertIsInstance(source, discord.PCMAudio)
        self.assertFalse(source.is_opus())
        frames = []
        while frame := source.read():
            frames.append(np.frombuffer(frame, "<i2"))
        self.assertEqual([len(frame) for frame in frames], [1920] * 6)
        heard = np.concatenate(frames)
        np.testing.assert_array_equal(heard[0::2], heard[1::2])
        np.testing.assert_allclose(heard[0:4 * len(samples):4] / 32_767, samples, atol=1e-4)
        smooth = tone(300, 2 * RATE, seconds=0.105)
        np.testing.assert_allclose(heard[128:4 * len(samples) - 128:2] / 32_767, smooth[64:-64], atol=1e-3)
        self.assertFalse(heard[4 * len(samples):].any(), "and silence to the end of the frame")
        # Nothing is added where it ends with one.
        self.assertEqual(len(speech.for_a_channel(np.ones(480, np.float32)).stream.getvalue()), 3840)

    def test_the_library_plays_it_without_ffmpeg(self):
        """Encoded as a call does it. discord.py brings Opus on Windows alone."""
        try:
            encoder = discord.opus.Encoder()
        except Exception as e:
            self.skipTest(f"no Opus here: {e!r}")
        frame = speech.for_a_channel(tone(300, RATE)).read()
        self.assertGreater(len(encoder.encode(frame, encoder.SAMPLES_PER_FRAME)), 20)


if __name__ == "__main__":
    unittest.main()
