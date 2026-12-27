"""His voice in the brain (kokoro_voice.py, plan 23, R40), held to the desk's
own by desktop/src-tauri/voice-cases.json, which the desk's tests read too.

The model, espeak-ng and their files are stand-ins, but in
TestTheRealVoice, which needs them fetched and FRITZ_TTS_TEST_DIR to say
where."""
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime

import kokoro_voice as kv
from kokoro_voice import CannotSpeak, KokoroVoice, NothingToSay

CASES = json.loads((pathlib.Path(__file__).resolve().parent.parent / "desktop" / "src-tauri" / "voice-cases.json")
                   .read_text(encoding="utf-8"))
WINDOWS_FILES = ("espeak-ng.exe", "libespeak-ng.dll", "espeak-ng-data/phontab")
SECRET = "the owner's mail says so"


def pack(voices=("af_heart", "bm_george"), rows=4, dim=256, tag=b"DVTS") -> bytes:
    """A pack whose styles say whose they are: voice n's row r is all 100n + r."""
    out = tag + struct.pack("<4I", 1, len(voices), rows, dim)
    for n, name in enumerate(voices):
        out += struct.pack("<I", len(name)) + name.encode()
        out += b"".join(np.full(dim, 100 * n + r, "<f4").tobytes() for r in range(rows))
    return out


class TestAsTheDeskDoes(unittest.TestCase):
    """Each case is the desk's too: change one here and its test fails there."""

    def test_the_numbers_and_the_names(self):
        for name, ours in (("sampleRate", kv.SAMPLE_RATE), ("maxTextChars", kv.MAX_TEXT_CHARS),
                           ("chunkChars", kv.CHUNK_CHARS), ("maxPhonemes", kv.MAX_PHONEMES), ("threads", kv.THREADS),
                           ("styleDim", kv.STYLE_DIM), ("files", [kv.MODEL_FILE, kv.VOICES_FILE, kv.CONFIG_FILE]),
                           ("defaultVoice", kv.DEFAULT_VOICE), ("voices", kv.VOICES)):
            with self.subTest(name):
                self.assertEqual(CASES[name], ours)

    def test_the_pieces(self):
        for case in CASES["chunks"]:
            self.assertEqual(kv.chunks(case["text"]), case["pieces"], case)
        for case in CASES["split"]:
            self.assertEqual(kv.split_text(case["text"], case["max"]), case["pieces"], case)
        for case in CASES["halves"]:
            self.assertEqual(kv.halves(case["text"]), case["halves"] and tuple(case["halves"]), case)

    def test_the_phonemes_and_tokens(self):
        for case in CASES["ipa"]:
            self.assertEqual(kv.clean_ipa(case["raw"]), case["clean"], case)
        for case in CASES["args"]:
            self.assertEqual(kv.espeak_args(case["lang"], case["data"]), case["args"])
        for case in CASES["clauses"]:
            self.assertEqual([list(clause) for clause in kv.clauses(case["text"])], case["clauses"], case["text"])
        for case in CASES["punctuated"]:
            self.assertEqual(kv.punctuated(case["phonemes"], case["marks"]), case["said"], case)
        vocab = kv.read_vocab(CASES["config"])
        self.assertEqual(len(vocab), 7)
        for case in CASES["tokens"]:
            self.assertEqual(kv.token_ids(case["phonemes"], vocab), case["ids"], case)
        cut = CASES["tokensCut"]
        self.assertEqual(len(kv.token_ids(cut["phoneme"] * cut["times"], vocab)), cut["ids"])

    def test_the_style(self):
        for case in CASES["styleRow"]:
            styles = np.arange(case["rows"])[:, None]
            self.assertEqual(kv.style_for(styles, [0] * case["ids"]), [case["row"]], case)

    def test_an_unknown_voice_is_george(self):
        self.assertEqual(kv.voice_and_language("af_heart"), ("af_heart", "en-us"))
        for name in ("", "BM_GEORGE", "Baldur Sanjin"):
            self.assertEqual(kv.voice_and_language(name), ("bm_george", "en-gb"))


class TestThePack(unittest.TestCase):
    def test_each_voice_has_its_own_styles(self):
        voices = kv.read_pack(pack())
        self.assertEqual(list(voices), ["af_heart", "bm_george"])
        self.assertEqual(voices["bm_george"].shape, (4, 256))
        self.assertEqual([row[0] for row in voices["bm_george"]], [100, 101, 102, 103])
        self.assertEqual(voices["af_heart"][3][255], 3)

    def test_one_that_isnt_right_is_refused(self):
        whole = pack()
        for raw in (b"", b"DVTS", whole[:-1], whole[:30], pack(tag=b"DVTX"), pack(rows=0), pack(dim=0),
                    whole.replace(b"af_heart", b"\xff" * 8)):
            with self.subTest(raw[:40]), self.assertRaisesRegex(CannotSpeak, "voices-divora.bin can't be read"):
                kv.read_pack(raw)


class Speaking(unittest.TestCase):
    """His voice with its files there, a model that answers as many samples as
    it is given tokens, and an espeak-ng that says each word is "hello", and
    each clause on a line of its own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        for name in (kv.MODEL_FILE, *WINDOWS_FILES):
            (self.folder / name).parent.mkdir(exist_ok=True)
            (self.folder / name).touch()
        (self.folder / kv.CONFIG_FILE).write_text(json.dumps({"vocab": {c: n + 1 for n, c in enumerate("helo ")}}))
        (self.folder / kv.VOICES_FILE).write_bytes(pack())
        self.asked, self.given = [], []

        def run(args, **how):
            self.asked.append((args, how))
            clauses = how["input"].decode().split("\n\n")
            said = "\r\n".join(" " + " ".join(["he(en)llo"] * len(clause.split())) for clause in clauses)
            return types.SimpleNamespace(returncode=0, stdout=f"{said}\n".encode(), stderr=b"")

        def infer(outputs, inputs, options):
            self.given.append(inputs)
            return [np.full((1, inputs["tokens"].size), len(self.given), np.float32)]

        self.session = MagicMock()
        self.session.run.side_effect = infer
        self.made = MagicMock(return_value=self.session)
        self.run = MagicMock(side_effect=run)
        for patcher in (patch.object(onnxruntime, "InferenceSession", self.made),
                        patch.object(kv.subprocess, "run", self.run),
                        patch.object(kv.shutil, "which", lambda name: f"/usr/bin/{name}")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.voice = KokoroVoice(self.folder)


class TestWhatItNeeds(Speaking):
    def test_all_of_it_is_there(self):
        self.assertEqual(self.voice.missing(), [])
        with patch.object(kv.sys, "platform", "linux"):
            self.assertEqual(self.voice.missing(), [])
        self.run.assert_not_called()
        self.made.assert_not_called()

    def test_each_file_missing_is_named(self):
        with patch.object(kv.sys, "platform", "win32"):
            for name in (kv.MODEL_FILE, kv.VOICES_FILE, kv.CONFIG_FILE, *WINDOWS_FILES):
                was = (self.folder / name).read_bytes()
                (self.folder / name).unlink()
                self.assertEqual(self.voice.missing(), [name])
                (self.folder / name).write_bytes(was)
        self.assertEqual(len(KokoroVoice(self.folder / "elsewhere").missing()),
                         6 if kv.sys.platform == "win32" else 3)

    def test_off_windows_espeak_is_the_systems(self):
        with patch.object(kv.sys, "platform", "linux"):
            for name in WINDOWS_FILES:
                (self.folder / name).unlink()
            self.assertEqual(self.voice.missing(), [])
            self.voice.say("Good evening.")
            self.assertEqual(self.asked[0][0], ["/usr/bin/espeak-ng", "-q", "--ipa", "-v", "en-gb", "--stdin"])
            with patch.object(kv.shutil, "which", lambda name: None):
                self.assertEqual(self.voice.missing(), ["espeak-ng"])


class TestSaying(Speaking):
    def test_a_sentence(self):
        with self.assertLogs("kokoro_voice", "INFO") as log:
            samples = self.voice.say(SECRET)
        self.assertEqual(samples.dtype, np.float32)
        [given] = self.given
        # "hello hello hello hello hello", and a pad at each end.
        self.assertEqual(samples.tolist(), [1] * 31)
        self.assertEqual((given["tokens"].shape, given["tokens"].dtype), ((1, 31), np.int64))
        self.assertEqual((given["tokens"][0][0], given["tokens"][0][-1], given["tokens"][0][1]), (0, 0, 1))
        self.assertEqual((given["style"].shape, given["style"].dtype), ((1, 256), np.float32))
        self.assertEqual(given["style"][0][0], 103, "George's, the last row he has")
        self.assertEqual((given["speed"].tolist(), given["speed"].dtype), ([1], np.float32))
        self.assertNotIn("owner", "".join(log.output))
        self.assertIn("24 characters", log.output[-1])

    def test_a_short_line_has_its_own_style(self):
        self.run.side_effect = lambda args, **how: types.SimpleNamespace(returncode=0, stdout=b"h", stderr=b"")
        self.voice.say("a")
        self.assertEqual(self.given[0]["style"][0][0], 101)

    def test_the_pauses_are_kept(self):
        """espeak-ng leaves the commas and the stops out, and Kokoro was given
        none: "Two things, sir: the car is ready" was said in one breath."""
        text = "Two things, sir: tea is served \u2014 shall I pour?"
        self.assertEqual(self.voice._phonemes(text), "hello hello, hello: hello hello hello \u2014 hello hello hello?")
        self.assertEqual([how["input"] for _, how in self.asked], [b"Two things\n\nsir\n\ntea is served\n\nshall I pour\n"],
                         "asked once: each time is a program started")
        self.assertEqual(self.voice._phonemes("\u2014"), "")
        self.assertEqual(len(self.asked), 1, "there is nothing to ask")

    def test_a_clause_said_on_two_lines_keeps_its_place(self):
        """As "A. Hartley" is, and an odd letter may be on none: each clause
        is then asked for by itself, or the marks would be put elsewhere."""
        lines = {"A. Hartley": b" e\r\n h\r\n", "sir": b" s\r\n", "A. Hartley\n\nsir": b" e\r\n h\r\n s\r\n"}
        self.run.side_effect = lambda args, **how: types.SimpleNamespace(
            returncode=0, stdout=lines[how["input"].decode().removesuffix("\n")], stderr=b"")
        self.assertEqual(self.voice._phonemes("A. Hartley, sir."), "e h, s.")
        self.assertEqual(self.run.call_count, 3)

    def test_espeak_is_given_the_text_alone_and_out_of_sight(self):
        with patch.object(kv.sys, "platform", "win32"), \
                patch.dict(os.environ, {"DISCORD_BOT_TOKEN": "hush", "SYSTEMROOT": "C:\\Windows"}), \
                patch.object(subprocess, "CREATE_NO_WINDOW", 0x0800_0000, create=True):
            self.voice.say("Caf\u00e9 \u2014 \u017bukowski's")
        [(args, how)] = self.asked
        self.assertEqual(args, [str(self.folder / "espeak-ng.exe"), "-q", "--ipa", "-v", "en-gb",
                                "--path", ".", "--stdin"])
        self.assertEqual(how["cwd"], self.folder)
        self.assertEqual(how["input"], "Caf\u00e9\n\n\u017bukowski's\n".encode())
        self.assertEqual(how["creationflags"], 0x0800_0000)
        self.assertEqual(how["env"].get("SYSTEMROOT"), "C:\\Windows")
        self.assertLessEqual(set(how["env"]), {"SYSTEMROOT", "PATH", "HOME"})
        self.assertGreater(how["timeout"], 0)

    def test_the_name_of_somebodys_folder_never_reaches_espeak(self):
        """An argument goes by way of Windows' code page: in the folder of a
        José it found nothing, and in Łukasz's it crashed."""
        theirs = self.folder / "Łukasz José" / "tts"
        theirs.mkdir(parents=True)
        for name in (kv.MODEL_FILE, kv.CONFIG_FILE, kv.VOICES_FILE):
            shutil.copy(self.folder / name, theirs)
        with patch.object(kv.sys, "platform", "win32"):
            KokoroVoice(theirs).say("Good evening.")
        [((program, *args), how)] = self.asked
        self.assertEqual((program, how["cwd"]), (str(theirs / "espeak-ng.exe"), theirs))
        self.assertTrue(all(arg.isascii() for arg in args), args)

    def test_a_folder_named_from_his_own_is_still_found(self):
        # Told where to start espeak-ng, Windows would look for it from there.
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.folder.parent)
        voice = KokoroVoice(self.folder.name)
        self.assertTrue(voice.folder.is_absolute())
        self.assertTrue(voice.folder.samefile(self.folder))

    def test_what_a_pc_hasnt_of_visual_c_is_beside_his_python(self):
        with patch.object(kv.sys, "platform", "win32"), patch.dict(os.environ, {"PATH": "elsewhere"}), \
                patch.object(kv.sys, "executable", os.path.join("brain", "python", "python.exe")):
            self.voice.say("Good evening.")
            del os.environ["PATH"]
            self.voice.say("Good evening.")
        beside = os.path.join("brain", "python")
        self.assertEqual([how["env"]["PATH"] for _, how in self.asked], [os.pathsep.join([beside, "elsewhere"]), beside])

    def test_the_voice_he_was_given_and_its_language(self):
        KokoroVoice(self.folder, "af_heart").say("Hi")
        self.assertEqual(self.asked[0][0][4], "en-us")
        self.assertLess(self.given[0]["style"][0][0], 100)
        # One the pack hasn't is George's, in the language asked for.
        KokoroVoice(self.folder, "am_puck").say("Hi")
        self.assertGreaterEqual(self.given[1]["style"][0][0], 100)

    def test_what_is_too_long_for_kokoro_is_said_in_halves(self):
        """120 words are 719 phonemes: twice what it takes, and none is lost."""
        samples = self.voice.say("1 " * 120)
        self.assertEqual(len(self.asked), 3)
        self.assertEqual([given["tokens"].size for given in self.given], [361, 361])
        self.assertEqual(samples.tolist(), [1] * 361 + [2] * 361, "in their order")

    def test_one_word_too_long_for_kokoro_is_cut(self):
        self.run.side_effect = lambda args, **how: types.SimpleNamespace(returncode=0, stdout=b"h" * 600, stderr=b"")
        self.voice.say("Llanfair")
        self.assertEqual(self.given[0]["tokens"].size, 512)

    def test_what_has_nothing_to_say(self):
        for text in ("", "...", "\U0001f642"):
            with self.assertRaises(NothingToSay):
                self.voice.say(text)
        self.made.assert_not_called()
        # Nor what Kokoro has no sound for.
        self.run.side_effect = lambda args, **how: types.SimpleNamespace(returncode=0, stdout=b"zzz", stderr=b"")
        with self.assertRaises(NothingToSay):
            self.voice.say("Hm")
        self.session.run.assert_not_called()

    def test_what_is_too_long_is_refused(self):
        self.voice.say("word " * 400)
        with self.assertRaisesRegex(CannotSpeak, r"2001 characters, at most 2000"):
            self.voice.say("w" * 2_001)

    def test_espeaks_failures_never_hold_what_he_said(self):
        """What went wrong is told whole, down to the log's traceback: the
        text goes in at stdin, so no error has it."""
        for error, says in ((subprocess.TimeoutExpired, "timed out after 20 seconds"), (OSError, "Access is denied")):
            def run(args, error=error, **how):
                raise error(5, "Access is denied", args[0]) if error is OSError else error(args, how["timeout"], output=b"")
            self.run.side_effect = run
            with self.assertRaisesRegex(CannotSpeak, f"^espeak-ng couldn't be run: .*{says}") as said:
                self.voice.say(SECRET)
            self.assertNotIn(SECRET, "".join(traceback.format_exception(said.exception)))
        self.run.side_effect = lambda args, **how: types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"no phontab\n")
        with self.assertRaisesRegex(CannotSpeak, "^espeak-ng ended with 1: no phontab$"):
            self.voice.say(SECRET)


class TestTheModel(Speaking):
    def test_it_is_loaded_at_the_first_line_and_kept(self):
        self.made.assert_not_called()
        self.voice.say("One. Two.")
        self.voice.say("Three.")
        self.made.assert_called_once()

    def test_let_go_after_a_quiet_spell_and_loaded_again(self):
        self.voice._quiet._quiet_s = 0.1
        self.voice.say("Hi")
        self.assertIsNotNone(self.voice._session)
        end = time.monotonic() + 5
        while self.voice._session is not None and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual((self.voice._session, self.voice._styles, self.voice._vocab, self.voice._giving_back),
                         (None,) * 4)
        self.assertEqual(len(self.voice.say("Hi")), 7)
        self.assertEqual(self.made.call_count, 2)

    def test_a_line_that_fails_begins_the_spell_too(self):
        self.session.run.side_effect = RuntimeError("no memory")
        with patch.object(self.voice._quiet, "used") as used, self.assertRaises(RuntimeError):
            self.voice.say("Hi")
        used.assert_called_once_with()

    def test_four_threads_none_spinning_and_its_memory_given_back(self):
        self.voice.say("Hi")
        (model, options), how = self.made.call_args
        self.assertEqual(model, str(self.folder / kv.MODEL_FILE))
        self.assertEqual(how, {"providers": ["CPUExecutionProvider"]})
        self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (4, 1))
        for threads in ("intra_op", "inter_op"):
            self.assertEqual(options.get_session_config_entry(f"session.{threads}.allow_spinning"), "0")
        self.assertEqual(self.session.run.call_args.args[2]
                         .get_run_config_entry("memory.enable_memory_arena_shrinkage"), "cpu:0")

    def test_one_that_wont_load_is_tried_again(self):
        self.made.side_effect = [RuntimeError("no memory"), self.session]
        with self.assertRaises(RuntimeError):
            self.voice.say("Hi")
        self.voice.say("Hi")
        self.assertEqual(self.made.call_count, 2)

    def test_a_pack_must_have_george_and_be_kokoros(self):
        for wrong in (pack(voices=("af_heart",)), pack(dim=8)):
            (self.folder / kv.VOICES_FILE).write_bytes(wrong)
            with self.assertRaisesRegex(CannotSpeak, "hasn't the voice bm_george"):
                self.voice.say("Hi")
        self.made.assert_not_called()

    def test_one_line_at_a_time(self):
        at_once, most = 0, 0
        infer = self.session.run.side_effect

        def slowly(*args):
            nonlocal at_once, most
            at_once += 1
            most = max(most, at_once)
            time.sleep(0.02)
            at_once -= 1
            return infer(*args)
        self.session.run.side_effect = slowly
        lines = [threading.Thread(target=self.voice.say, args=("Hi",)) for _ in range(4)]
        for line in lines:
            line.start()
        for line in lines:
            line.join()
        self.assertEqual((most, len(self.given)), (1, 4))
        self.made.assert_called_once()


REAL = os.environ.get("FRITZ_TTS_TEST_DIR")


@unittest.skipUnless(REAL, "needs the fetched voice (FRITZ_TTS_TEST_DIR)")
class TestTheRealVoice(unittest.TestCase):
    """The desk's `the_brain_really_says_it_the_same`, from here."""

    def test_nothing_of_visual_cs_is_asked_for_but_what_he_is_given(self):
        sys.path.insert(0, str(pathlib.Path(kv.__file__).parent / "scripts"))
        self.addCleanup(sys.path.pop, 0)
        import build_brain_pack
        asked = {name for file in ("onnxruntime.dll", "espeak-ng.exe", "libespeak-ng.dll")
                 for name in build_brain_pack.imports(pathlib.Path(REAL) / file) if name.startswith(("vcruntime", "msvcp", "concrt"))}
        self.assertEqual(asked, set(CASES["visualC"]))

    def test_he_speaks_from_the_folder_of_somebody_with_an_accent(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("José Ñandú", "Łukasz 日本"):
                theirs = pathlib.Path(folder) / name
                theirs.mkdir()
                for file in ("espeak-ng.exe", "libespeak-ng.dll"):
                    shutil.copy(pathlib.Path(REAL) / file, theirs)
                shutil.copytree(pathlib.Path(REAL) / "espeak-ng-data", theirs / "espeak-ng-data")
                for case in CASES["spoken"]:
                    self.assertEqual(KokoroVoice(theirs, case["voice"])._phonemes(case["text"]), case["phonemes"], name)

    def test_he_says_it_as_the_desk_does(self):
        vocab = kv.read_vocab((pathlib.Path(REAL) / kv.CONFIG_FILE).read_text(encoding="utf-8"))
        for case in CASES["spoken"]:
            with self.subTest(case["text"]):
                voice = KokoroVoice(REAL, case["voice"])
                self.assertEqual(voice.missing(), [])
                phonemes = voice._phonemes(case["text"])
                self.assertEqual(phonemes, case["phonemes"])
                self.assertEqual(kv.token_ids(phonemes, vocab), case["ids"])
                samples = voice.say(case["text"])
                self.assertEqual(len(samples), case["samples"])
                self.assertTrue(0.01 < np.sqrt((samples ** 2).mean()) < 0.5 and abs(samples).max() < 1)


if __name__ == "__main__":
    unittest.main()
