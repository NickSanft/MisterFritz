"""
Tests for scripts/setup.py: its file helpers (parse_env, write_env), and which
questions it asks for what setup_steps.py answers. The steps themselves are
tested in tests/test_setup_steps.py.
"""
import _thread
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


# Load scripts/setup.py as a module without changing sys.path globally.
_SETUP_PATH = Path(__file__).resolve().parent.parent / "scripts" / "setup.py"
_spec = importlib.util.spec_from_file_location("fritz_setup", _SETUP_PATH)
fritz_setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fritz_setup)


class TestWhichPython(unittest.TestCase):
    def said(self, *version) -> str:
        with patch.object(fritz_setup.sys, "version_info", version), patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.stderr", out):
            fritz_setup.check_python()
        return out.getvalue()

    def test_one_he_runs_on_is_ok(self):
        for minor in (12, 13):
            self.assertIn(f"Python 3.{minor} OK", self.said(3, minor, 1))

    def test_one_too_new_for_what_he_is_pinned_to_is_told_and_goes_on(self):
        for minor in (14, 15):
            said = self.said(3, minor, 0)
            self.assertNotIn("OK", said)
            self.assertIn("not him yet", said)
            self.assertIn("with 3.12 or 3.13", said)

    def test_one_too_old_is_the_end_of_it(self):
        """And isn't sent for one that is too new."""
        with patch.object(fritz_setup, "err") as said, self.assertRaises(SystemExit):
            self.said(3, 11, 9)
        self.assertIn("Install 3.12, or one after it but before 3.14", said.call_args.args[0])


class TestParseEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_returns_empty_dict_when_file_missing(self):
        result = fritz_setup.parse_env(self.tmp / "nope.env")
        self.assertEqual(result, {})

    def test_parses_key_value_pairs(self):
        path = self.tmp / ".env"
        path.write_text(
            "FOO=bar\n"
            "BAZ=qux\n",
            encoding="utf-8",
        )
        self.assertEqual(fritz_setup.parse_env(path), {"FOO": "bar", "BAZ": "qux"})

    def test_ignores_comments_and_blanks(self):
        path = self.tmp / ".env"
        path.write_text(
            "# a comment\n"
            "\n"
            "KEY=value\n"
            "  # indented comment\n",
            encoding="utf-8",
        )
        self.assertEqual(fritz_setup.parse_env(path), {"KEY": "value"})

    def test_handles_equals_in_value(self):
        # partition("=") stops at the first =, so KEY=a=b yields ('KEY', 'a=b')
        path = self.tmp / ".env"
        path.write_text("URL=http://host:8080/path?x=1\n", encoding="utf-8")
        self.assertEqual(
            fritz_setup.parse_env(path),
            {"URL": "http://host:8080/path?x=1"},
        )

    def test_strips_whitespace_around_key_and_value(self):
        path = self.tmp / ".env"
        path.write_text("  KEY  =  value  \n", encoding="utf-8")
        self.assertEqual(fritz_setup.parse_env(path), {"KEY": "value"})


class TestWhatAValueSays(unittest.TestCase):
    def test_as_the_brain_reads_it(self):
        """In quotes, or with a comment behind it, it was taken with them: he
        was looked for at an address in quotes, and Discord was asked about a
        token that had them."""
        from dotenv import dotenv_values
        for line, says in (('A="http://a-pc:11434"', "http://a-pc:11434"), ("A='x' # his", "x"), ('A="a # b"', "a # b"),
                           ("A=x   # his", "x"), ("A=x#y", "x#y"), ("A = x ", "x"), ("export A=x", "x"), ("export\tA=x", "x"),
                           ('A=""', ""), ("A=", ""), ('A="x" #"', "x"), ("A=it's", "it's")):
            with self.subTest(line=line):
                path = Path(tempfile.mkdtemp()) / ".env"
                path.write_text(line + "\n", encoding="utf-8")
                self.assertEqual(fritz_setup.value_of(fritz_setup.parse_env(path), "A"), says)
                self.assertEqual(dotenv_values(path)["A"], says)
        self.assertEqual(fritz_setup.value_of({}, "A"), "")
        # And what is written back is read as what it was.
        for value in ("plain", "", "Nick #1", "#1", "a#1", "'quoted'", '"quoted"', "it's #1", "http://127.0.0.1:11434"):
            with self.subTest(written=value):
                path.write_text(f"A={fritz_setup.as_written(value)}\n", encoding="utf-8")
                self.assertEqual(dotenv_values(path)["A"], value)
                self.assertEqual(fritz_setup.value_of(fritz_setup.parse_env(path), "A"), value)
        self.assertEqual(fritz_setup.as_written("discord-42"), "discord-42")
        self.assertEqual(fritz_setup.value_of({"A": "# paste it here"}, "A"), "", "an empty one, with a note")


class TestWriteEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        # Build a minimal .env.example in the tmp dir and point the module at it.
        self.example = self.tmp / ".env.example"
        self.env = self.tmp / ".env"
        self.example.write_text(
            "# header\n"
            "DISCORD_BOT_TOKEN=\n"
            "ROOT_USER=\n"
            "OLLAMA_HOST=http://127.0.0.1:11434\n"
            "WHISPER_MODEL=small\n",
            encoding="utf-8",
        )

    def _patch_paths(self):
        return (
            patch.object(fritz_setup, "ENV_EXAMPLE", self.example),
            patch.object(fritz_setup, "ENV_PATH", self.env),
        )

    def test_writes_fresh_env_from_template(self):
        p1, p2 = self._patch_paths()
        with p1, p2:
            fritz_setup.write_env({
                "DISCORD_BOT_TOKEN": "abc123",
                "ROOT_USER": "alice",
                "OLLAMA_HOST": "http://127.0.0.1:11434",
            })
        result = fritz_setup.parse_env(self.env)
        self.assertEqual(result["DISCORD_BOT_TOKEN"], "abc123")
        self.assertEqual(result["ROOT_USER"], "alice")
        self.assertEqual(result["OLLAMA_HOST"], "http://127.0.0.1:11434")
        # Untouched keys preserve their defaults from the template.
        self.assertEqual(result["WHISPER_MODEL"], "small")

    def test_preserves_template_comments_and_structure(self):
        p1, p2 = self._patch_paths()
        with p1, p2:
            fritz_setup.write_env({"DISCORD_BOT_TOKEN": "tok"})
        content = self.env.read_text(encoding="utf-8")
        self.assertIn("# header", content)
        # The line should be replaced in-place, not appended.
        self.assertIn("DISCORD_BOT_TOKEN=tok", content)
        self.assertNotIn("DISCORD_BOT_TOKEN=\n", content)

    def test_backs_up_existing_env(self):
        # Pre-existing .env should be backed up before being overwritten.
        self.env.write_text("OLD_CONTENT=keep\n", encoding="utf-8")
        p1, p2 = self._patch_paths()
        with p1, p2:
            fritz_setup.write_env({"DISCORD_BOT_TOKEN": "new"})
        backups = list(self.tmp.glob(".env.bak.*"))
        self.assertEqual(len(backups), 1)
        self.assertIn("OLD_CONTENT=keep", backups[0].read_text(encoding="utf-8"))

    def test_appends_unknown_keys_at_end(self):
        # Keys not in the template should still land in the file.
        p1, p2 = self._patch_paths()
        with p1, p2:
            fritz_setup.write_env({"DISCORD_BOT_TOKEN": "tok", "CUSTOM_KEY": "x"})
        result = fritz_setup.parse_env(self.env)
        self.assertEqual(result["CUSTOM_KEY"], "x")


def _failed(why: str) -> Exception:
    return fritz_setup.setup_steps.Failed(why, f"said for {why}")


OWNER = {"id": "42", "name": "Some One"}
BOT = {"bot": "fritz", "application_id": "7", "owner": OWNER}


class WizardCase(unittest.TestCase):
    def asked(self, step, *args, confirms=(), prompts=(), **steps):
        """Run `step`, answering its questions in order and setup_steps'
        functions as given. Every answer must be used: one left over is a
        question that wasn't asked."""
        with patch.object(fritz_setup, "confirm", side_effect=list(confirms)) as self.confirm, \
                patch.object(fritz_setup, "prompt", side_effect=list(prompts)) as self.prompt, \
                patch.object(fritz_setup, "err") as self.err, patch.object(fritz_setup, "warn") as self.warn, \
                patch.multiple(fritz_setup.setup_steps, **{"OLLAMA_HOST": "http://127.0.0.1:11434", **steps}):
            try:
                return step(*args)
            finally:
                self.assertEqual((self.confirm.call_count, self.prompt.call_count), (len(confirms), len(prompts)))


class TestTheDiscordBot(WizardCase):
    def gather(self, existing, answers, **questions):
        self.discord = MagicMock(side_effect=answers)
        return self.asked(fritz_setup.gather_discord, existing, discord=self.discord, **questions)

    def test_a_new_token(self):
        self.assertEqual(self.gather(None, [BOT], prompts=["new"]), ("new", BOT))
        self.discord.assert_called_once_with("new")

    def test_a_refused_one_is_asked_for_again(self):
        self.assertEqual(self.gather(None, [_failed("refused"), _failed("not_a_token"), BOT], prompts=["a", "b", "c"]),
                         ("c", BOT))
        self.assertEqual([c.args[0] for c in self.err.call_args_list], ["said for refused", "said for not_a_token"])

    def test_the_one_in_env_is_kept_once_discord_takes_it(self):
        self.assertEqual(self.gather("old", [BOT], confirms=[True]), ("old", BOT))

    def test_or_replaced(self):
        self.assertEqual(self.gather("old", [BOT], confirms=[False], prompts=["new"]), ("new", BOT))
        self.assertEqual(self.gather("old", [_failed("refused"), BOT], confirms=[True], prompts=["new"]), ("new", BOT))

    def test_with_no_network_it_can_be_kept_unchecked(self):
        """It worked until now, and a wizard with no network used to call it
        wrong and ask for another."""
        self.assertEqual(self.gather("old", [_failed("no_discord")], confirms=[True, True]), ("old", None))
        self.assertTrue(self.confirm.call_args.kwargs["default"])

    def test_a_new_one_unchecked_is_only_kept_if_they_say_so(self):
        self.assertEqual(self.gather(None, [_failed("no_discord"), BOT], confirms=[False], prompts=["a", "b"]),
                         ("b", BOT))
        self.assertFalse(self.confirm.call_args.kwargs["default"])

    def test_a_bot_anyone_can_add_is_said_so(self):
        self.gather(None, [{**BOT, "public": True}], prompts=["new"])
        self.assertIn("Public Bot", self.warn.call_args.args[0])
        self.gather(None, [{**BOT, "public": False}], prompts=["new"])
        self.warn.assert_not_called()


class TestTheOwner(WizardCase):
    def gather(self, *args, **questions):
        return self.asked(fritz_setup.gather_root_user, *args, **questions)

    def test_the_bots_owner_needs_no_number(self):
        self.assertEqual(self.gather(None, OWNER, confirms=[True]), "discord-42")

    def test_unless_it_is_somebody_else(self):
        self.assertEqual(self.gather(None, OWNER, confirms=[False], prompts=["43"]), "discord-43")

    def test_or_discord_wasnt_asked(self):
        self.assertEqual(self.gather(None, None, prompts=["43"]), "discord-43")

    def test_the_one_in_env_is_kept(self):
        """Whoever the bot belongs to: they chose it."""
        self.assertEqual(self.gather("discord-5", OWNER, confirms=[True]), "discord-5")
        self.assertIn("discord-5", self.confirm.call_args.args[0])


class TestTheModels(WizardCase):
    def ensure(self, *models, answers=None, **questions):
        self.models = MagicMock(side_effect=answers)
        self.asked(fritz_setup.ensure_models, "http://host",
                   [dict(zip(("name", "ready", "download"), m)) for m in models], models=self.models, **questions)

    def test_only_what_isnt_ready_is_got(self):
        self.ensure(("a", True, 0), ("b", False, 0), ("c", False, 5_000_000_000), ("d", False, 9_000_000_000))
        self.assertEqual([c.args for c in self.models.call_args_list],
                         [([name], "http://host", fritz_setup._show_download, later)
                          for name, later in (("b", 14_000_000_000), ("c", 9_000_000_000), ("d", 0))])

    def test_no_room_for_them_all_is_asked_about_once(self):
        self.ensure(("a", False, 1), ("b", False, 2), ("c", False, 3), answers=[{}, _failed("no_room")], confirms=[True])
        self.assertEqual(self.models.call_count, 2)

    def test_one_that_fails_is_said_and_the_rest_are_their_choice(self):
        two = (("a", False, 1), ("b", False, 1))
        self.ensure(*two, answers=[_failed("ollama_refused"), {}], confirms=[True])
        self.assertEqual(self.models.call_count, 2)
        self.err.assert_called_once_with("said for ollama_refused")
        with self.assertRaises(SystemExit):
            self.ensure(*two, answers=[_failed("ollama_refused")], confirms=[False])

    def test_ctrl_c_is_heard_while_ollama_says_nothing(self):
        """As Windows delivers it: to the main thread, and only between its
        own steps, never inside a wait for the network."""
        let_go = threading.Event()
        self.addCleanup(let_go.set)
        began = time.monotonic()
        threading.Timer(0.5, _thread.interrupt_main).start()
        with self.assertRaises(SystemExit):
            self.ensure(("a", False, 1), answers=lambda *args: let_go.wait(20))
        self.assertLess(time.monotonic() - began, 10)
        self.assertIn("Run this again", self.err.call_args.args[0])

    def test_no_ollama_ends_it_with_how_to_get_it(self):
        with self.assertRaises(SystemExit):
            self.asked(fritz_setup.check_ollama, "http://host", ollama=MagicMock(side_effect=_failed("no_ollama")))
        self.err.assert_called_once_with("said for no_ollama")
        self.assertEqual(self.asked(fritz_setup.check_ollama, "http://host", ollama=MagicMock(
            return_value={"version": "0", "models": ["his"]})), ["his"])

    def test_a_download_is_counted_on_a_terminal_only(self):
        for terminal in (True, False):
            out = io.StringIO()
            out.isatty = lambda: terminal
            with self.subTest(terminal=terminal), patch.object(fritz_setup.sys, "stdout", out):
                fritz_setup._show_download({"doing": "downloading", "done": 1_500_000_000, "total": 6_000_000_000})
                fritz_setup._show_download({"doing": "checking"})
                fritz_setup._show_download({"doing": "ready"})
            self.assertEqual("1.5 of 6.0 GB (25%)" in out.getvalue(), terminal)
            self.assertEqual(bool(out.getvalue()), terminal)


class TestAModelOfTheirOwn(WizardCase):
    def see(self, thinking, fast, contexts, **questions):
        self.set_context = MagicMock()
        self.context = MagicMock(side_effect=contexts)
        self.asked(fritz_setup.mind_their_own, "http://host", thinking, fast, context=self.context,
                   set_context=self.set_context, **questions)

    def test_one_with_no_context_is_given_his_if_they_say_so(self):
        self.see("a", "b", contexts=[None, 8192], confirms=[True])
        self.set_context.assert_called_once_with("a", "http://host")
        self.assertIn("a has no context set on it", self.warn.call_args.args[0])
        self.see("a", "a", contexts=[None], confirms=[False])
        self.set_context.assert_not_called()

    def test_what_is_quick_needs_none_and_setups_own_have_it(self):
        self.see("gpt-oss", "a", contexts=[None])
        self.context.assert_called_once_with("a", "http://host")
        self.warn.assert_not_called()
        self.see("gemma4-fritz", "gemma4-fritz", contexts=[])

    def test_one_that_isnt_there_or_wont_have_it_is_said_and_no_end_of_it(self):
        self.see("a", "b", contexts=[_failed("no_model"), 1])
        self.warn.assert_called_once_with("said for no_model")
        with self.assertRaises(AssertionError):
            self.set_context.assert_called()


class TestAnotherOllamaInTheEnvironment(WizardCase):
    def said(self, there: str, host: str = "http://127.0.0.1:11434") -> int:
        with patch.dict(os.environ, {"OLLAMA_HOST": there}):
            self.asked(fritz_setup.mind_the_environment, host)
        return self.warn.call_count

    def test_it_goes_before_env_so_it_is_said(self):
        self.assertEqual(self.said("http://a-pc:11434"), 1)
        for part in ("http://a-pc:11434", "http://127.0.0.1:11434", "before .env"):
            self.assertIn(part, self.warn.call_args.args[0])
        self.assertEqual(self.said("file:///x"), 1)

    def test_the_same_one_by_another_name_is_nothing_to_say(self):
        for there in ("", "0.0.0.0", "localhost:11434", "http://127.0.0.1:11434/"):
            with self.subTest(there=there):
                self.assertEqual(self.said(there), 0)


class TestTheWholeWizard(WizardCase):
    def wizard(self, env: str = "", downloads: dict | None = None, **questions) -> dict[str, str]:
        """The .env it leaves, begun with `env`."""
        self.discord = MagicMock(return_value=BOT)
        self.ollama = MagicMock(return_value={"version": "0", "models": [
            {"name": name, "ready": False, "download": (downloads or {}).get(name, 1)}
            for name in ("gemma4-fritz", "gpt-oss", "llama3.2", "llava", "mxbai-embed-large")]})
        self.models = MagicMock()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(fritz_setup, "ENV_PATH", Path(os.path.realpath(tmp)) / ".env"), \
                patch.object(fritz_setup.sys, "argv", ["setup.py"]), \
                patch.object(fritz_setup, "cuda_hint"), \
                patch.object(fritz_setup, "memory_hint") as self.memory_hint, patch("builtins.print"):
            if env:
                fritz_setup.ENV_PATH.write_text(env, encoding="utf-8")
            self.asked(fritz_setup.main, discord=self.discord, ollama=self.ollama,
                       models=self.models, **questions)
            self.text = fritz_setup.ENV_PATH.read_text(encoding="utf-8")
            return fritz_setup.parse_env(fritz_setup.ENV_PATH)

    def test_what_discord_said_reaches_the_owners_question(self):
        written = self.wizard(prompts=["new"], confirms=[False, True])
        self.assertEqual({k: written[k] for k in ("DISCORD_BOT_TOKEN", "ROOT_USER", "OLLAMA_HOST")},
                         {"DISCORD_BOT_TOKEN": "new", "ROOT_USER": "discord-42",
                          "OLLAMA_HOST": "http://127.0.0.1:11434"})

    def test_run_again_it_keeps_what_is_there(self):
        kept = {"DISCORD_BOT_TOKEN": "old", "ROOT_USER": "discord-5", "OLLAMA_HOST": "http://a-pc:11434",
                "WEATHER_UNIT": "celsius", "SOMETHING_OF_THEIRS": "x", "THINKING_OLLAMA_MODEL": "gpt-oss",
                "FAST_OLLAMA_MODEL": "llama3.2"}
        written = self.wizard("".join(f"{k}={v}\n" for k, v in kept.items()), confirms=[True, True, True])
        self.assertEqual({k: written.get(k) for k in kept}, kept)
        self.ollama.assert_called_once_with("http://a-pc:11434")
        self.memory_hint.assert_called_once_with("http://a-pc:11434")
        self.assertEqual([c.args[:2] for c in self.models.call_args_list],
                         [([name], "http://a-pc:11434") for name in ("gpt-oss", "llama3.2", "llava", "mxbai-embed-large")])
        self.assertEqual(written["VISION_MODEL"], "")

    def test_what_env_has_in_quotes_or_with_a_note_is_used_without(self):
        env = ('DISCORD_BOT_TOKEN="old"\nROOT_USER=discord-5   # me\nOLLAMA_HOST=\'http://a-pc:11434\' # upstairs\n'
               'WEATHER_PLACE="1,2 Here"   # kept as it stands\nexport THINKING_OLLAMA_MODEL=gpt-oss\n')
        written = self.wizard(env, confirms=[True, True, True])
        self.ollama.assert_called_once_with("http://a-pc:11434")
        self.discord.assert_called_once_with("old")
        self.assertEqual({k: written[k] for k in ("DISCORD_BOT_TOKEN", "ROOT_USER", "OLLAMA_HOST", "THINKING_OLLAMA_MODEL", "WEATHER_PLACE")},
                         {"DISCORD_BOT_TOKEN": "old", "ROOT_USER": "discord-5", "OLLAMA_HOST": "http://a-pc:11434",
                          "THINKING_OLLAMA_MODEL": "gpt-oss", "WEATHER_PLACE": '"1,2 Here"   # kept as it stands'})
        self.assertNotIn("\nexport ", self.text, "it would have come after what was chosen, and won")

    def test_a_name_with_a_number_sign_is_whole_when_it_is_written_back(self):
        written = self.wizard("DISCORD_BOT_TOKEN=old\nROOT_USER='Nick #1'\n", confirms=[False, True, True])
        self.assertEqual(fritz_setup.value_of(written, "ROOT_USER"), "Nick #1")

    def test_another_ollama_in_the_environment_is_said_as_he_is_set_up(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "http://a-pc:11434"}):
            self.wizard(prompts=["new"], confirms=[False, True])
        self.assertIn("goes before .env", " ".join(c.args[0] for c in self.warn.call_args_list))

    def test_the_smallest_is_got_first(self):
        """Then Ollama has a folder that can be looked at for room."""
        self.wizard(prompts=["new"], confirms=[False, True], downloads={"gemma4-fritz": 8, "mxbai-embed-large": 1})
        self.assertEqual([c.args[0] for c in self.models.call_args_list], [["mxbai-embed-large"], ["gemma4-fritz"]])

    def test_a_model_of_their_own_is_looked_at(self):
        env = "DISCORD_BOT_TOKEN=old\nROOT_USER=discord-5\nTHINKING_OLLAMA_MODEL=qwen3:8b\nFAST_OLLAMA_MODEL=llama3.2\n"
        looked = MagicMock(return_value=8192)
        self.wizard(env, confirms=[True, True, True], context=looked)
        looked.assert_called_once_with("qwen3:8b", "http://127.0.0.1:11434")

    def test_only_what_he_thinks_with_is_got_and_written_down(self):
        for gpt_oss, his, eyes in ((False, "gemma4-fritz", []), (True, "gpt-oss", [["llava"]])):
            with self.subTest(gpt_oss=gpt_oss):
                written = self.wizard(prompts=["new"], confirms=[gpt_oss, True])
                self.assertEqual([c.args[0] for c in self.models.call_args_list],
                                 [[his], *eyes, ["mxbai-embed-large"]])
                self.assertEqual((written["THINKING_OLLAMA_MODEL"], written["FAST_OLLAMA_MODEL"]), (his, his))
                self.assertEqual(written["VISION_MODEL"], "", "what goes with it, whichever it comes to be")

    def test_the_llava_an_older_setup_wrote_down_gives_way_if_they_say_so(self):
        older = "DISCORD_BOT_TOKEN=old\nROOT_USER=discord-5\nVISION_MODEL=llava\n"
        for gemma, eyes, got in ((True, "", []), (False, "llava", [["llava"]])):
            with self.subTest(gemma=gemma):
                written = self.wizard(older, confirms=[False, gemma, True, True])
                self.assertEqual(written["VISION_MODEL"], eyes)
                self.assertEqual([c.args[0] for c in self.models.call_args_list],
                                 [["gemma4-fritz"], *got, ["mxbai-embed-large"]])

    def test_names_in_quotes_are_his_models_too(self):
        """dotenv reads them without: he thinks with Gemma 4, and it sees."""
        quoted = ("DISCORD_BOT_TOKEN=old\nROOT_USER=discord-5\nTHINKING_OLLAMA_MODEL=\"gemma4-fritz\"\n"
                  "FAST_OLLAMA_MODEL='gemma4-fritz:latest'\nVISION_MODEL=\"llava\"\n")
        written = self.wizard(quoted, confirms=[False, True, True, True])
        self.assertEqual([written[k] for k in ("THINKING_OLLAMA_MODEL", "FAST_OLLAMA_MODEL", "VISION_MODEL")],
                         ["gemma4-fritz", "gemma4-fritz", ""])
        self.assertEqual([c.args[0] for c in self.models.call_args_list], [["gemma4-fritz"], ["mxbai-embed-large"]])

    def test_what_he_sees_with_is_got_when_env_names_one_of_his(self):
        written = self.wizard("DISCORD_BOT_TOKEN=old\nROOT_USER=discord-5\nVISION_MODEL=gemma4-fritz\n",
                              confirms=[True, True, True])
        self.assertEqual((written["THINKING_OLLAMA_MODEL"], written["VISION_MODEL"]), ("gpt-oss", "gemma4-fritz"))
        self.assertEqual([c.args[0] for c in self.models.call_args_list],
                         [["gemma4-fritz"], ["gpt-oss"], ["mxbai-embed-large"]])


class TestWhatHeSeesWith(WizardCase):
    def eyes(self, thinking, named=None, **questions):
        return self.asked(fritz_setup.choose_eyes, {} if named is None else {"VISION_MODEL": named}, thinking, **questions)

    def test_only_llava_is_asked_about_and_only_where_gemma_4_can(self):
        for thinking, named in (("gemma4-fritz", None), ("gemma4-fritz", ""), ("gemma4-fritz", "qwen3-vl"),
                                ("gpt-oss", "llava"), ("llama3.2", None)):
            with self.subTest(thinking=thinking, named=named):
                self.assertEqual(self.eyes(thinking, named), named or "")
                self.confirm.assert_not_called()
        self.assertEqual(self.eyes("gemma4:12b", "llava", confirms=[True]), "")
        self.assertEqual(self.eyes("gemma4-fritz", "llava", confirms=[False]), "llava")

    def test_a_name_as_people_write_it_is_that_model(self):
        """Or it would be neither asked about nor got."""
        for named in ("llava:latest", '"llava"', "'llava:latest'"):
            with self.subTest(named=named):
                self.assertEqual(self.eyes("gemma4-fritz", named, confirms=[True]), "")
                self.assertEqual(self.eyes("gpt-oss", named), "llava")
        self.assertEqual(self.eyes("gpt-oss", "gemma4:12b"), "gemma4:12b")


class TestWhatHeThinksWith(WizardCase):
    MODELS = [{"name": "gemma4-fritz", "ready": False, "download": 8_022_000_000},
              {"name": "gpt-oss", "ready": True, "download": 0}]

    def choose(self, env=None, **questions):
        with patch.object(fritz_setup, "info") as self.info, patch.object(fritz_setup, "section"):
            return self.asked(fritz_setup.choose_models, env or {}, self.MODELS, **questions)

    def test_gemma_4_unless_they_would_rather_have_gpt_oss(self):
        self.assertEqual(self.choose(confirms=[False]), ("gemma4-fritz", "gemma4-fritz"))
        self.assertIn("Gemma 4 (8 GB to download)", self.info.call_args.args[0])
        self.confirm.assert_called_once_with("Use gpt-oss instead (here already)?", default=False)
        self.assertEqual(self.choose(confirms=[True]), ("gpt-oss", "gpt-oss"))

    def test_what_env_has_is_offered_and_kept_when_chosen_again(self):
        older = {"THINKING_OLLAMA_MODEL": "gpt-oss", "FAST_OLLAMA_MODEL": "llama3.2"}
        self.assertEqual(self.choose(older, confirms=[True]), ("gpt-oss", "llama3.2"))
        self.assertIs(self.confirm.call_args.kwargs["default"], True)
        self.assertEqual(self.choose(older, confirms=[False]), ("gemma4-fritz", "gemma4-fritz"))
        gemma = {"THINKING_OLLAMA_MODEL": "gemma4-fritz", "FAST_OLLAMA_MODEL": "llama3.2"}
        self.assertEqual(self.choose(gemma, confirms=[False]), ("gemma4-fritz", "llama3.2"))
        self.assertIs(self.confirm.call_args.kwargs["default"], False)
        self.assertEqual(self.choose(gemma, confirms=[True]), ("gpt-oss", "gpt-oss"))
        # The README's advice for a 16 GB card, before Gemma 4: gpt-oss thought.
        self.assertEqual(self.choose({"FAST_OLLAMA_MODEL": "gpt-oss"}, confirms=[True]), ("gpt-oss", "gpt-oss"))
        self.assertIs(self.confirm.call_args.kwargs["default"], True)

    def test_a_model_of_their_own_is_theirs_to_keep(self):
        own = {"THINKING_OLLAMA_MODEL": "qwen3.5:9b"}
        self.assertEqual(self.choose(own, confirms=[True]), ("qwen3.5:9b", "qwen3.5:9b"))
        self.assertIn("qwen3.5:9b", self.confirm.call_args.args[0])
        self.assertEqual(self.choose({**own, "FAST_OLLAMA_MODEL": "llama3.2"}, confirms=[True]),
                         ("qwen3.5:9b", "llama3.2"))
        self.assertEqual(self.choose(own, confirms=[False, False]), ("gemma4-fritz", "gemma4-fritz"))

    def test_they_are_his_models(self):
        for name in (fritz_setup.GEMMA, fritz_setup.GPT_OSS, fritz_setup.MEMORY):
            self.assertIn(name, fritz_setup.setup_steps.MODELS)
        source = (_SETUP_PATH.parents[1] / "fritz_utils.py").read_text(encoding="utf-8")
        self.assertIn(f'"THINKING_OLLAMA_MODEL", "{fritz_setup.GEMMA}")', source)


class TestOllamasMemory(unittest.TestCase):
    """Two settings of Ollama's own, printed and never set (plan 26, E1)."""
    HERE = "http://127.0.0.1:11434"

    def said(self, system: str = "Windows", host: str = HERE, **there) -> str:
        unset = {name: "" for name in fritz_setup.setup_steps.OLLAMA_MEMORY}
        with patch.dict(os.environ, {**unset, **there}), patch.object(fritz_setup.platform, "system", return_value=system), \
                patch.object(fritz_setup, "_NO_COLOR", True), patch("sys.stdout", new_callable=io.StringIO) as out:
            before = dict(os.environ)
            fritz_setup.memory_hint(host)
            self.assertEqual(dict(os.environ), before)
            return out.getvalue()

    def test_as_each_system_takes_them(self):
        for system, lines in (
                ("Windows", ("    setx LLAMA_ARG_CTX_CHECKPOINTS 8\n", "    setx LLAMA_ARG_CACHE_RAM 4096\n", "quit Ollama")),
                ("Darwin", ("    launchctl setenv LLAMA_ARG_CTX_CHECKPOINTS 8\n", "    launchctl setenv LLAMA_ARG_CACHE_RAM 4096\n",
                            "quit Ollama")),
                ("Linux", ('      Environment="LLAMA_ARG_CTX_CHECKPOINTS=8"\n', '      Environment="LLAMA_ARG_CACHE_RAM=4096"\n',
                           "systemctl edit ollama", "systemctl restart ollama"))):
            with self.subTest(system=system):
                said = self.said(system)
                for line in lines:
                    self.assertIn(line, said)
                self.assertIn("not only Fritz", said)
                self.assertEqual(("setx" in said, "launchctl" in said, "systemctl" in said),
                                 (system == "Windows", system == "Darwin", system == "Linux"))

    def test_one_that_is_there_is_left_out(self):
        said = self.said(LLAMA_ARG_CTX_CHECKPOINTS="16")
        self.assertNotIn("setx LLAMA_ARG_CTX_CHECKPOINTS", said)
        self.assertIn("setx LLAMA_ARG_CACHE_RAM 4096", said)
        self.assertEqual(self.said(LLAMA_ARG_CTX_CHECKPOINTS="16", LLAMA_ARG_CACHE_RAM="1").splitlines()[-1],
                         "✓ The two settings that keep it down are there already.")

    def test_elsewhere_what_this_script_sees_is_not_what_ollama_has(self):
        """There it is the service's, or launchd's."""
        for system in ("Linux", "Darwin"):
            with self.subTest(system=system):
                self.assertEqual(self.said(system, LLAMA_ARG_CTX_CHECKPOINTS="16", LLAMA_ARG_CACHE_RAM="1"), self.said(system))
        self.assertIn("forgets them as it restarts", self.said("Darwin"))
        self.assertNotIn("forgets", self.said("Linux") + self.said())

    def test_an_ollama_elsewhere_is_not_this_pcs_to_set(self):
        self.assertEqual(self.said(host="http://a-pc:11434"), "")

    def test_the_readme_gives_the_same_two(self):
        readme = (_SETUP_PATH.parent.parent / "README.md").read_text(encoding="utf-8")
        for name, value in fritz_setup.setup_steps.OLLAMA_MEMORY.items():
            self.assertIn(f"`{name}={value}`", readme)
            self.assertIn(f"  setx {name} {value}\n", readme)


class TestGoogleStep(unittest.TestCase):
    """--google: the owner's Google, read-only (plan 14 PR 16)."""

    def test_it_runs_the_google_step_alone(self):
        with patch.object(fritz_setup.sys, "argv", ["setup.py", "--google"]), \
                patch.object(fritz_setup, "google_setup") as google, \
                patch.object(fritz_setup, "check_python") as wizard:
            fritz_setup.main()
        google.assert_called_once_with()
        wizard.assert_not_called()

    def test_settings_in_env_are_kept_or_asked_for(self):
        existing = {"GOOGLE_USER_EMAIL": "owner@example.com", "GOOGLE_OAUTH_CLIENT_ID": "id"}
        with patch.object(fritz_setup, "confirm", side_effect=[True, False]) as kept, \
                patch.object(fritz_setup, "prompt", side_effect=["new-id", "secret"]) as asked:
            values = fritz_setup.gather_google_settings(existing)
        self.assertEqual(values, {"GOOGLE_USER_EMAIL": "owner@example.com", "GOOGLE_OAUTH_CLIENT_ID": "new-id",
                                  "GOOGLE_OAUTH_CLIENT_SECRET": "secret"})
        self.assertEqual(kept.call_count, 2, "asked to keep only what is there")
        # Nothing in .env is shown back as a default.
        for call in asked.call_args_list:
            self.assertEqual((len(call.args), call.kwargs), (1, {}))

    def test_settings_written_then_the_sign_in_run(self):
        """In production confirmed: the settings and GOOGLE_MCP_ENABLED to
        .env, then the brain's sign-in, its answer said either way."""
        import types
        settings = {"GOOGLE_USER_EMAIL": "owner@example.com", "GOOGLE_OAUTH_CLIENT_ID": "id",
                    "GOOGLE_OAUTH_CLIENT_SECRET": "secret"}
        for signed, said, left_out in ((True, "success", []), (True, "success", ["Gmail", "Google Drive"]),
                                       (False, "err", ["Gmail"])):
            fake = types.SimpleNamespace(sign_in=lambda say: signed, SIGN_IN_WAIT_S=300.0,
                                         credentials_dir=lambda: "folder", left_out=lambda: left_out)
            with patch.object(fritz_setup, "confirm", side_effect=[True, True]), \
                    patch.object(fritz_setup, "parse_env", return_value={"ROOT_USER": "r"}), \
                    patch.object(fritz_setup, "gather_google_settings", return_value=settings), \
                    patch.object(fritz_setup, "write_env") as written, \
                    patch.dict(fritz_setup.sys.modules, {"google_mcp": fake}), \
                    patch.dict(os.environ, {}, clear=False), \
                    patch.object(fritz_setup, "warn") as warned, \
                    patch.object(fritz_setup, "success") as good, patch.object(fritz_setup, "err") as bad:
                fritz_setup.google_setup()
                self.assertEqual(os.environ["GOOGLE_OAUTH_CLIENT_ID"], "id")
            written.assert_called_once_with({"ROOT_USER": "r", **settings, "GOOGLE_MCP_ENABLED": "true"})
            (good if said == "success" else bad).assert_called_once()
            (bad if said == "success" else good).assert_not_called()
            # What they didn't allow him is said, once signed in.
            self.assertEqual(["Gmail, Google Drive" in str(call) for call in warned.call_args_list],
                             [True] if signed and left_out else [])

    def test_not_in_production_and_not_going_on_stops_before_anything(self):
        with patch.object(fritz_setup, "confirm", side_effect=[False, False]), \
                patch.object(fritz_setup, "write_env") as written, \
                patch.object(fritz_setup, "parse_env") as read:
            fritz_setup.google_setup()
        written.assert_not_called()
        read.assert_not_called()


class TestGoogleDocsStep(unittest.TestCase):
    """--google-docs: suggestions on the owner's docs (plan 30, R2)."""

    def asked(self, *answers, key=False, there=False, signs_in=True, env=None, taken_back=True, stopped=False):
        """What is written to .env, and the key's module, with the questions
        answered so."""
        import types
        keys = MagicMock(**{"sign_in.return_value": signs_in, "there.return_value": key or there, "forget.return_value": (True, taken_back)})
        if taken_back is None:
            keys.forget.side_effect = PermissionError("in use")
        fake = types.SimpleNamespace(docs_key=lambda: {"account": "fritz@example.com"} if key or keys.sign_in.called and signs_in else {},
                                     SIGN_IN_WAIT_S=300.0, docs_key_file=lambda: "his/key.json")
        self.said = []
        with patch.object(fritz_setup, "confirm", side_effect=answers) as asked, \
                patch.object(fritz_setup, "parse_env", return_value={"ROOT_USER": "r", **(env or {})}), \
                patch.object(fritz_setup, "write_env") as written, \
                patch.object(fritz_setup, "info", self.said.append), \
                patch.object(fritz_setup, "success", self.said.append), patch.object(fritz_setup, "err") as self.bad, \
                patch.object(fritz_setup, "_hearing_ctrl_c", side_effect=KeyboardInterrupt if stopped else lambda run: run()), \
                patch.dict(fritz_setup.sys.modules, {"google_mcp": fake, "google_docs_key": keys}):
            fritz_setup.google_docs_setup()
        self.assertEqual(asked.call_count, len(answers))
        return [call.args[0] for call in written.call_args_list], keys

    def test_it_runs_alone(self):
        with patch.object(fritz_setup.sys, "argv", ["setup.py", "--google-docs"]), \
                patch.object(fritz_setup, "google_docs_setup") as docs, patch.object(fritz_setup, "google_setup") as google, \
                patch.object(fritz_setup, "check_python") as first:
            fritz_setup.main()
        docs.assert_called_once_with()
        google.assert_not_called()
        first.assert_not_called()

    def test_signed_in_it_is_on(self):
        written, keys = self.asked(True)
        self.assertEqual(written, [{"ROOT_USER": "r", "GOOGLE_DOCS_SUGGEST": "true"}])
        keys.forget.assert_not_called()
        said = " ".join(self.said)
        self.assertIn("edit, create and delete all", said, "what Google will say is said first")
        self.assertLess(said.index("Make him one"), said.index("Signed in as fritz@example.com"))
        self.assertIn("Share a doc with that address as an Editor", said)

    def test_what_was_changed_in_env_meanwhile_stays(self):
        """Google's page is open for minutes: .env is read after it."""
        import types
        now = {"ROOT_USER": "r"}
        keys = MagicMock(**{"there.return_value": False, "sign_in.side_effect": lambda **_: now.update(CHANGED="since") or True})
        fake = types.SimpleNamespace(docs_key=lambda: {"account": "x"} if "CHANGED" in now else {}, SIGN_IN_WAIT_S=300.0)
        with patch.object(fritz_setup, "confirm", return_value=True), patch.object(fritz_setup, "parse_env", lambda path: dict(now)), \
                patch.object(fritz_setup, "write_env") as written, patch.dict(fritz_setup.sys.modules, {"google_mcp": fake, "google_docs_key": keys}):
            fritz_setup.google_docs_setup()
        written.assert_called_once_with({"ROOT_USER": "r", "CHANGED": "since", "GOOGLE_DOCS_SUGGEST": "true"})

    def test_not_signed_in_or_not_wanted_nothing_is_changed(self):
        for answers, signs_in, tries in (((True,), False, 1), ((False,), True, 0)):
            with self.subTest(answers=answers):
                written, keys = self.asked(*answers, signs_in=signs_in)
                self.assertEqual((written, keys.sign_in.call_count), ([], tries))
                self.assertEqual(self.bad.called, tries == 1)

    def test_a_key_that_isnt_used_can_be_taken_away_too(self):
        """Switched off by hand, or made for another address of theirs."""
        for more in ({"key": True}, {"there": True}, {"there": True, "env": {"GOOGLE_DOCS_SUGGEST": "true"}}):
            with self.subTest(more):
                written, keys = self.asked(True, **more)
                self.assertEqual([one["GOOGLE_DOCS_SUGGEST"] for one in written], ["false"])
                keys.forget.assert_called_once_with()
                self.assertIn("which he isn't using", " ".join(self.said))

    def test_one_that_cant_be_deleted_is_said_to_be_there(self):
        written, _ = self.asked(True, key=True, taken_back=None)
        self.assertEqual([one["GOOGLE_DOCS_SUGGEST"] for one in written], ["false"])
        self.assertIn("his/key.json", self.bad.call_args.args[0])
        self.assertNotIn("deleted here", " ".join(self.said))

    def test_ctrl_c_stops_the_wait(self):
        written, keys = self.asked(True, stopped=True)
        self.assertEqual(written, [])
        self.assertIn("Stopped", self.bad.call_args.args[0])

    def test_there_already_it_can_be_taken_away_or_made_anew(self):
        there = {"key": True, "env": {"GOOGLE_DOCS_SUGGEST": "true"}}
        for taken_back in (True, False):
            written, keys = self.asked(True, taken_back=taken_back, **there)
            self.assertEqual(written, [{"ROOT_USER": "r", "GOOGLE_DOCS_SUGGEST": "false"}])
            keys.forget.assert_called_once_with()
            keys.sign_in.assert_not_called()
            self.assertIs("myaccount.google.com/connections" in " ".join(self.said), not taken_back)
        written, keys = self.asked(False, False, **there)
        self.assertEqual((written, keys.mock_calls), ([], []))
        written, keys = self.asked(False, True, True, **there)
        self.assertEqual((written[0]["GOOGLE_DOCS_SUGGEST"], keys.sign_in.call_count), ("true", 1))
        # And one that fails leaves the one before.
        written, keys = self.asked(False, True, True, signs_in=False, **there)
        self.assertEqual((written, self.bad.call_args.args[0]), ([], "Nothing was changed."))

    def test_a_key_switched_off_is_signed_in_for_again(self):
        written, _ = self.asked(False, True, True, key=True, env={"GOOGLE_DOCS_SUGGEST": "false"})
        self.assertEqual(written[0]["GOOGLE_DOCS_SUGGEST"], "true")


class TestPlexStep(unittest.TestCase):
    """--plex: the server fetched and put in, claimed, and him let in (plan 29, C3)."""
    LISTED = {"computer": {"Windows": {"version": "1.44.0.1-abc", "releases": [
        {"build": "windows-x86", "url": "https://downloads.plex.tv/old.exe", "checksum": "0" * 40},
        {"build": "windows-x86_64", "url": "https://downloads.plex.tv/new.exe", "checksum": "AB" * 20}]}}}

    def setUp(self):
        self.stands = ["away"]                   # what the server says, one after another
        self.wrote, self.said, self.ran, self.signed_in = [], [], [], []
        self.plex_client = MagicMock(main=lambda argv: self.signed_in.append(argv) or 0)
        self.plex_desk = MagicMock(**{"answer.return_value": MagicMock(done=True, text="It is made.")})
        self.keys = MagicMock(**{"load.return_value": None})
        for patched in (
                patch.object(fritz_setup, "plex_claimed", self.claimed), patch.object(fritz_setup, "parse_env", return_value={"ROOT_USER": "r"}),
                patch.object(fritz_setup, "write_env", self.wrote.append), patch.object(fritz_setup, "_plex_program", return_value=None),
                patch.object(fritz_setup, "plex_newest", return_value=("1.44.0.1", "https://downloads.plex.tv/new.exe", "ab" * 20)),
                patch.object(fritz_setup, "_fetch_plex"), patch.object(fritz_setup, "held", self.held), patch.object(fritz_setup, "_keep_plex_in"),
                patch.object(fritz_setup, "is_plexs", self.is_plexs),
                patch.object(fritz_setup.time, "sleep"), patch.object(fritz_setup.time, "monotonic", itertools.count(0, 3).__next__), patch.object(fritz_setup.sys, "platform", "win32"),
                patch.object(fritz_setup, "err", lambda text: self.said.append(text)),
                patch.object(fritz_setup.subprocess, "run", self.run_it), patch.object(fritz_setup.subprocess, "Popen", self.ran.append),
                patch.dict(fritz_setup.sys.modules, {"plex_client": self.plex_client, "plex_desk": self.plex_desk, "plex_keys": self.keys}),
                patch.dict(os.environ), patch("sys.stdout", new_callable=io.StringIO)):
            patched.start()
            self.addCleanup(patched.stop)
        self.ends, self.theirs, self.holds = 0, True, False

    @contextlib.contextmanager
    def held(self, _):
        self.holds = True
        yield
        self.holds = False

    def is_plexs(self, *_):
        self.assertTrue(self.holds, "somebody could change it after")
        return self.theirs

    def claimed(self, url):
        now = self.stands.pop(0) if len(self.stands) > 1 else self.stands[0]
        return {"away": None, "nobodys": False, "theirs": True}[now]

    def run_it(self, command, **_):
        self.assertTrue(self.holds, "somebody could change it before")
        self.ran.append(command)
        return MagicMock(returncode=self.ends)

    def answers(self, *said):
        return patch.object(fritz_setup, "confirm", side_effect=list(said))

    def test_it_runs_that_step_alone(self):
        with patch.object(fritz_setup.sys, "argv", ["setup.py", "--plex"]), patch.object(fritz_setup, "plex_setup") as plex, \
                patch.object(fritz_setup, "check_python") as wizard:
            fritz_setup.main()
        plex.assert_called_once_with()
        wizard.assert_not_called()

    def test_fetched_put_in_claimed_and_him_let_in(self):
        self.stands = ["away", "away", "nobodys", "nobodys", "nobodys", "theirs"]
        with self.answers(True, True, False, False), patch.object(fritz_setup, "prompt", return_value="D:\\Films"):
            fritz_setup.plex_setup()
        self.assertEqual([command[1:] for command in self.ran], [["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]])
        fritz_setup._keep_plex_in.assert_called_once_with()
        self.assertEqual(self.wrote, [{"ROOT_USER": "r", "PLEX_ENABLED": "true"}])
        self.assertEqual((os.environ["PLEX_ENABLED"], self.signed_in, self.said), ("true", [["sign-in"]], []))
        [asked] = [call.args[0] for call in self.plex_desk.answer.call_args_list]
        self.assertEqual((asked.action, asked.kind, asked.folder), ("add_library", "films", "D:\\Films"))

    def test_nothing_is_fetched_or_run_without_a_yes(self):
        with self.answers(False):
            fritz_setup.plex_setup()
        fritz_setup._fetch_plex.assert_not_called()
        self.assertEqual((self.ran, self.wrote), ([], []))

    def test_what_isnt_plexs_isnt_run(self):
        self.theirs = False
        with self.answers(True):
            fritz_setup.plex_setup()
        self.assertEqual((self.ran, self.wrote), ([], []))
        self.assertIn("isn't signed by Plex", self.said[0])
        fritz_setup._keep_plex_in.assert_not_called()

    def test_a_no_to_windows_and_an_installer_that_fails(self):
        for self.ends, says in ((2, "wasn't told yes"), (5, "ended with 5"), (1, "ended with 1")):
            self.said.clear()
            with self.answers(True):
                fritz_setup.plex_setup()
            self.assertIn(says, self.said[0])
        self.assertEqual(self.wrote, [])

    def test_a_download_that_breaks_off(self):
        fritz_setup._fetch_plex.side_effect = ConnectionResetError("gone")
        with self.answers(True):
            fritz_setup.plex_setup()
        self.assertEqual((self.ran, self.wrote), ([], []))
        self.assertIn("couldn't be fetched and run (ConnectionResetError)", self.said[0])

    def test_one_that_is_there_already(self):
        self.stands, self.keys.load.return_value = ["theirs"], "his keys"
        with self.answers(False, False):
            fritz_setup.plex_setup()
        self.assertEqual((self.ran, self.signed_in, self.wrote), ([], [], [{"ROOT_USER": "r", "PLEX_ENABLED": "true"}]))

    def test_one_that_isnt_running_is_started(self):
        program = Path("C:/Plex/Plex Media Server.exe")
        self.stands = ["away", "away", "theirs"]
        fritz_setup._plex_program.return_value = program
        with self.answers(False, False), patch.object(fritz_setup.subprocess, "Popen") as started:
            fritz_setup.plex_setup()
        self.assertEqual(started.call_args.args, ([str(program)],))
        fritz_setup._fetch_plex.assert_not_called()
        fritz_setup._keep_plex_in.assert_called_once_with()

    def test_it_waits_only_so_long(self):
        for stands, says in ((["away"], "hasn't answered yet"), (["nobodys"], "Nobody claimed it yet")):
            self.stands = stands
            with self.answers(True):
                fritz_setup.plex_setup()
            self.assertIn(says, self.said[-1])
        self.assertEqual(self.wrote, [], "what isn't theirs is not switched on")

    def test_a_server_somewhere_else_is_theirs_to_start(self):
        for where, platform in (({"PLEX_URL": "http://192.0.2.7:32400/"}, "win32"), ({}, "linux")):
            with patch.object(fritz_setup, "parse_env", return_value=where), patch.object(fritz_setup.sys, "platform", platform):
                fritz_setup.plex_setup()
            self.assertIn("No Plex server answers at", self.said[-1])
        self.assertEqual(self.ran, [])


class TestWhatPlexLists(unittest.TestCase):
    def listed(self, said) -> tuple:
        with patch.object(fritz_setup, "_plex_get", return_value=io.BytesIO(json.dumps(said).encode())):
            return fritz_setup.plex_newest()

    def test_the_one_for_this_pc(self):
        self.assertEqual(self.listed(TestPlexStep.LISTED), ("1.44.0.1", "https://downloads.plex.tv/new.exe", "ab" * 20))

    def test_nothing_but_plexs_own(self):
        for odd in ({"url": "https://plex.tv.evil.test/new.exe"}, {"url": "http://downloads.plex.tv/new.exe"}, {"checksum": "ab"}):
            said = json.loads(json.dumps(TestPlexStep.LISTED))
            said["computer"]["Windows"]["releases"][1].update(odd)
            with self.subTest(odd), self.assertRaises(ValueError):
                self.listed(said)

    def test_whole_and_signed_or_not_at_all(self):
        whole = b"MZ" + bytes(3_000_000)
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout", new_callable=io.StringIO):
            for sha1, signed, good in ((hashlib.sha1(whole).hexdigest(), True, True), ("0" * 40, True, False), (hashlib.sha1(whole).hexdigest(), False, False)):
                answer = MagicMock(headers={"Content-Length": "3000002"}, read=io.BytesIO(whole).read)
                answer.__enter__.return_value = answer
                with patch.object(fritz_setup, "_plex_get", return_value=answer), patch.object(fritz_setup, "signed_by_plex", return_value=signed):
                    fritz_setup._fetch_plex("https://downloads.plex.tv/new.exe", Path(folder, "x.exe"))
                    self.assertIs(fritz_setup.is_plexs(Path(folder, "x.exe"), sha1), good)
                self.assertEqual(Path(folder, "x.exe").read_bytes(), whole)

    @unittest.skipUnless(fritz_setup.sys.platform == "win32", "Windows' own")
    def test_what_is_held_is_read_and_not_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "x.exe")
            file.write_bytes(b"MZ")
            with fritz_setup.held(file):
                self.assertEqual(file.read_bytes(), b"MZ")
                for change in (lambda: file.write_bytes(b"another"), file.unlink, lambda: file.rename(Path(folder, "y.exe"))):
                    self.assertRaises(OSError, change)
            file.write_bytes(b"another")
            with self.assertRaises(OSError), fritz_setup.held(Path(folder, "none.exe")):
                pass

    def test_whose_signature_it_is(self):
        for subject, theirs in (('CN="Plex, Inc.", O="Plex, Inc.", L=Campbell, C=US', True), ("CN=Plex, O=Plex Fans, C=US", False), ("", False)):
            with patch.object(fritz_setup.subprocess, "run", return_value=MagicMock(stdout=subject + "\n")):
                self.assertIs(fritz_setup.signed_by_plex(Path("x.exe")), theirs)

    def test_how_a_server_answers(self):
        for said, stands in (({"claimed": True, "machineIdentifier": "a"}, True), ({"claimed": "0", "machineIdentifier": "a"}, False),
                             ({"machineIdentifier": "a"}, None), ({"claimed": True, "machineIdentifier": ""}, None)):
            with patch.object(fritz_setup, "_plex_get", return_value=io.BytesIO(json.dumps({"MediaContainer": said}).encode())):
                self.assertIs(fritz_setup.plex_claimed("http://127.0.0.1:32400"), stands)
        with patch.object(fritz_setup, "_plex_get", side_effect=fritz_setup.urllib.error.URLError("refused")):
            self.assertIsNone(fritz_setup.plex_claimed("http://127.0.0.1:32400"))


if __name__ == "__main__":
    unittest.main()
