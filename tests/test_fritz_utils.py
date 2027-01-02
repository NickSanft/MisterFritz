import contextlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, mock_open, patch

import fritz_utils as fu


class TestGetKeyFromJsonConfig(unittest.TestCase):
    def setUp(self):
        # The cache is shared across all callers, so each test must start fresh.
        fu._load_config_json.cache_clear()

    def tearDown(self):
        fu._load_config_json.cache_clear()

    def test_returns_value_for_existing_key(self):
        data = json.dumps({"my_key": "my_value"})
        with patch("builtins.open", mock_open(read_data=data)):
            result = fu.get_key_from_json_config_file("my_key")
        self.assertEqual(result, "my_value")

    def test_returns_none_for_missing_key(self):
        data = json.dumps({"other_key": "value"})
        with patch("builtins.open", mock_open(read_data=data)):
            result = fu.get_key_from_json_config_file("nonexistent")
        self.assertIsNone(result)

    def test_returns_none_when_file_not_found(self):
        with patch("builtins.open", side_effect=FileNotFoundError):
            result = fu.get_key_from_json_config_file("any_key")
        self.assertIsNone(result)

    def test_returns_none_for_invalid_json(self):
        with patch("builtins.open", mock_open(read_data="not valid json {{{")):
            result = fu.get_key_from_json_config_file("key")
        self.assertIsNone(result)


class TestConfigJsonCaching(unittest.TestCase):
    """The parsed dict is memoised — repeat key lookups must not re-open the file."""

    def setUp(self):
        fu._load_config_json.cache_clear()

    def tearDown(self):
        fu._load_config_json.cache_clear()

    def test_file_is_opened_at_most_once_per_cache_lifetime(self):
        data = json.dumps({"a": "1", "b": "2", "c": "3"})
        m = mock_open(read_data=data)
        with patch("builtins.open", m):
            self.assertEqual(fu.get_key_from_json_config_file("a"), "1")
            self.assertEqual(fu.get_key_from_json_config_file("b"), "2")
            self.assertEqual(fu.get_key_from_json_config_file("c"), "3")
        # 3 key lookups but only 1 file open.
        self.assertEqual(m.call_count, 1)

    def test_cache_clear_resumes_file_reads(self):
        data = json.dumps({"k": "v"})
        m = mock_open(read_data=data)
        with patch("builtins.open", m):
            fu.get_key_from_json_config_file("k")
            fu._load_config_json.cache_clear()
            fu.get_key_from_json_config_file("k")
        self.assertEqual(m.call_count, 2)


class TestValidateConfig(unittest.TestCase):
    def test_raises_when_token_missing(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", None), \
             patch.object(fu, "ROOT_USER", "someone"):
            with self.assertRaises(RuntimeError) as ctx:
                fu.validate_config()
        self.assertIn("DISCORD_BOT_TOKEN", str(ctx.exception))

    def test_raises_when_root_user_missing(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "sometoken"), \
             patch.object(fu, "ROOT_USER", None):
            with self.assertRaises(RuntimeError) as ctx:
                fu.validate_config()
        self.assertIn("ROOT_USER", str(ctx.exception))

    def test_raises_listing_all_missing_fields(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", None), \
             patch.object(fu, "ROOT_USER", None):
            with self.assertRaises(RuntimeError) as ctx:
                fu.validate_config()
        msg = str(ctx.exception)
        self.assertIn("DISCORD_BOT_TOKEN", msg)
        self.assertIn("ROOT_USER", msg)

    def test_passes_when_all_set(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "token"), \
             patch.object(fu, "ROOT_USER", "user"):
            fu.validate_config()  # must not raise


class TestThinkFor(unittest.TestCase):
    """The `think` each chat model is sent (plan 18, M9): Gemma 4's off
    unless OLLAMA_THINK says, any other's its own way."""

    def test_unset_gemma_4_is_off_and_any_other_its_own_way(self):
        with patch.object(fu, "OLLAMA_THINK", None):
            for model in ("gemma4-fritz", "gemma4:12b", "GEMMA4", "registry.ollama.ai/library/gemma4:12b"):
                self.assertIs(fu.think_for(model), False, model)
            for model in ("gpt-oss", "gpt-oss:20b", "llama3.2", "gemma3:12b", "my-gemma4", "gemma4/x"):
                self.assertIsNone(fu.think_for(model), model)

    def test_set_it_is_every_models(self):
        with patch.object(fu, "OLLAMA_THINK", False):
            for model in ("gemma4-fritz", "gpt-oss", "qwen3.5:9b"):
                self.assertIs(fu.think_for(model), False, model)

    def test_gemma_4_is_his_model_by_default(self):
        import importlib
        gone = ("THINKING_OLLAMA_MODEL", "FAST_OLLAMA_MODEL", "OLLAMA_THINK")
        # Without the developer's .env, which reload would read again.
        try:
            with patch.dict(os.environ), patch("dotenv.load_dotenv"):
                for name in gone:
                    os.environ.pop(name, None)
                importlib.reload(fu)
                self.assertEqual((fu.THINKING_OLLAMA_MODEL, fu.FAST_OLLAMA_MODEL), ("gemma4-fritz", "gemma4-fritz"))
                self.assertIs(fu.think_for(fu.THINKING_OLLAMA_MODEL), False)
        finally:
            importlib.reload(fu)


class TestParseThink(unittest.TestCase):
    """OLLAMA_THINK: blank leaves each model to think_for, false turns
    thinking off, and nothing else is taken."""

    def test_blank_sends_none_and_false_turns_it_off(self):
        from fritz_utils import parse_think
        for raw in (None, "", "   \t"):
            self.assertIsNone(parse_think(raw), repr(raw))
        for raw in ("false", " False ", "OFF", "no", "0"):
            self.assertIs(parse_think(raw), False, raw)

    def test_anything_else_stops_the_start_saying_so(self):
        from fritz_utils import parse_think
        for raw in ("true", "on", "1", "low", "high", "fals", " maybe "):
            with self.subTest(raw=raw), self.assertRaises(ValueError) as caught:
                parse_think(raw)
            self.assertEqual(str(caught.exception), f"OLLAMA_THINK={raw.strip()!r}: set it to false, to turn the "
                                                    "models' thinking off, or leave it blank")

    def test_read_at_start(self):
        import importlib
        import os

        import fritz_utils
        # Without the developer's .env, which reload would read again.
        try:
            for set_to, read in (("off", False), (" ", None)):
                with self.subTest(set_to=set_to), patch.dict(os.environ, {"OLLAMA_THINK": set_to}),                         patch("dotenv.load_dotenv"):
                    importlib.reload(fritz_utils)
                    self.assertIs(fritz_utils.OLLAMA_THINK, read)
            with patch.dict(os.environ, {"OLLAMA_THINK": "maybe"}), patch("dotenv.load_dotenv"),                     self.assertRaises(ValueError):
                importlib.reload(fritz_utils)
        finally:
            importlib.reload(fritz_utils)


class TestConstantDefaults(unittest.TestCase):
    def test_ollama_host_default_is_localhost(self):
        self.assertIn("127.0.0.1", fu.OLLAMA_HOST)

    def test_model_names_are_non_empty(self):
        for attr in ("THINKING_OLLAMA_MODEL", "FAST_OLLAMA_MODEL",
                     "EMBEDDING_MODEL", "VISION_MODEL"):
            with self.subTest(attr=attr):
                self.assertTrue(getattr(fu, attr))

    def test_what_he_sees_with_goes_with_what_he_thinks_with_unless_it_is_named(self):
        for named, thinking, eyes in (
                (None, None, "gemma4-fritz"), (None, "gemma4-fritz", "gemma4-fritz"), ("", "gpt-oss", "llava"),
                ("  ", "llama3.2", "llava"), ("llava", "gemma4-fritz", "llava"), (" qwen3-vl ", "gemma4-fritz", "qwen3-vl"),
                ("gemma4-fritz", "gpt-oss", "gemma4-fritz")):
            with self.subTest(named=named, thinking=thinking):
                said = {name: value for name, value in (("VISION_MODEL", named), ("THINKING_OLLAMA_MODEL", thinking))
                        if value is not None}
                self.assertEqual(self._afresh(said), eyes)

    @staticmethod
    def _afresh(settings: dict[str, str]) -> str:
        """VISION_MODEL as a brain begun with `settings` has it."""
        with tempfile.TemporaryDirectory() as home:
            env = {name: value for name, value in os.environ.items() if name not in ("VISION_MODEL", "THINKING_OLLAMA_MODEL")}
            done = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", "import fritz_utils; print('eyes:' + fritz_utils.VISION_MODEL)"],
                cwd=pathlib.Path(__file__).resolve().parent.parent, env={**env, "FRITZ_HOME": os.path.realpath(home), **settings},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return done.stdout.strip().rpartition("eyes:")[2] if done.returncode == 0 else done.stderr

    def test_path_constants_are_non_empty(self):
        for attr in ("DOC_FOLDER", "CHROMA_DB_PATH", "CHAT_DB_NAME"):
            with self.subTest(attr=attr):
                self.assertTrue(getattr(fu, attr))

    def test_numeric_tunables_are_sane(self):
        self.assertGreater(fu.SUMMARIZE_THRESHOLD, 0)
        self.assertGreaterEqual(fu.HISTORY_TOKEN_BUDGET, 0)  # 0 = window disabled
        self.assertGreater(fu.MEMORY_INJECT_MAX_CHARS, 0)
        self.assertGreaterEqual(fu.STREAM_MIN_CHARS, 1)
        self.assertGreater(fu.DISCORD_STREAM_MIN_INTERVAL, 0)
        self.assertGreater(fu.BLOCKING_POOL_SIZE, 0)
        self.assertGreaterEqual(fu.IMAGE_GEN_MAX_CONCURRENCY, 1)  # 0 deadlocks /gen
        self.assertGreaterEqual(fu.TTS_MAX_CONCURRENCY, 1)
        for attr in ("SUMMARIZE_THRESHOLD", "HISTORY_TOKEN_BUDGET",
                     "MEMORY_INJECT_MAX_CHARS", "STREAM_MIN_CHARS",
                     "BLOCKING_POOL_SIZE", "IMAGE_GEN_MAX_CONCURRENCY",
                     "TTS_MAX_CONCURRENCY"):
            with self.subTest(attr=attr):
                self.assertIsInstance(getattr(fu, attr), int)
        self.assertIsInstance(fu.DISCORD_STREAM_MIN_INTERVAL, float)

    def test_bool_tunables_are_bools(self):
        for attr in ("SUMMARIZE_ASYNC", "CHAT_CODE_HIGHLIGHT", "DISCORD_ERROR_DETAIL"):
            with self.subTest(attr=attr):
                self.assertIsInstance(getattr(fu, attr), bool)
        # Defaults: summariser off-path and highlighting on; error detail off.
        self.assertFalse(fu.DISCORD_ERROR_DETAIL)

    def test_ffmpeg_path_is_string(self):
        self.assertIsInstance(fu.FFMPEG_PATH, str)
        self.assertTrue(fu.FFMPEG_PATH)

    def test_ffprobe_path_is_string(self):
        self.assertIsInstance(fu.FFPROBE_PATH, str)
        self.assertTrue(fu.FFPROBE_PATH)


class TestEnvVarOverride(unittest.TestCase):
    def test_env_var_overrides_default(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "http://custom-host:9999"}):
            # re-read directly since the constant is already set at import time;
            # test the helper logic instead
            import importlib
            # Just verify the env var is readable
            self.assertEqual(os.environ.get("OLLAMA_HOST"), "http://custom-host:9999")

    def test_env_or_json_prefers_env(self):
        with patch.dict(os.environ, {"_TEST_KEY": "env_value"}):
            result = os.environ.get("_TEST_KEY") or fu.get_key_from_json_config_file("_test_key")
        self.assertEqual(result, "env_value")


class TestIsAdmin(unittest.TestCase):
    """is_admin() should accept ROOT_USER or anyone in ADMIN_USERS."""

    def test_root_user_is_admin(self):
        with patch.object(fu, "ROOT_USER", "alice"), \
             patch.object(fu, "ADMIN_USERS", frozenset()):
            self.assertTrue(fu.is_admin("alice"))

    def test_admin_users_member_is_admin(self):
        with patch.object(fu, "ROOT_USER", "alice"), \
             patch.object(fu, "ADMIN_USERS", frozenset({"bob", "carol"})):
            self.assertTrue(fu.is_admin("bob"))
            self.assertTrue(fu.is_admin("carol"))

    def test_unknown_user_is_not_admin(self):
        with patch.object(fu, "ROOT_USER", "alice"), \
             patch.object(fu, "ADMIN_USERS", frozenset({"bob"})):
            self.assertFalse(fu.is_admin("dave"))

    def test_empty_user_id_is_not_admin(self):
        with patch.object(fu, "ROOT_USER", "alice"), \
             patch.object(fu, "ADMIN_USERS", frozenset()):
            self.assertFalse(fu.is_admin(""))
            self.assertFalse(fu.is_admin(None))

    def test_no_root_user_set_admin_list_still_works(self):
        # Deployments that drop ROOT_USER entirely in favour of ADMIN_USERS.
        with patch.object(fu, "ROOT_USER", None), \
             patch.object(fu, "ADMIN_USERS", frozenset({"alice"})):
            self.assertTrue(fu.is_admin("alice"))
            self.assertFalse(fu.is_admin("bob"))


class TestMessageSource(unittest.TestCase):
    def test_all_variants_exist(self):
        from fritz_utils import MessageSource
        self.assertIsNotNone(MessageSource.DISCORD_TEXT)
        self.assertIsNotNone(MessageSource.DISCORD_TEXT_AND_IMAGE)
        self.assertIsNotNone(MessageSource.DISCORD_VOICE)
        self.assertIsNotNone(MessageSource.LOCAL)

    def test_variants_are_distinct(self):
        from fritz_utils import MessageSource
        values = [e.value for e in MessageSource]
        # All values should be distinct
        self.assertEqual(len(values), len(set(str(v) for v in values)))




class TestIsAdminCanonical(unittest.TestCase):
    """Admin follows the immutable id, not the name.

    ADMIN_LEGACY_NAME_MATCH exists so a pre-migration config keeps working for
    one release; it ships FALSE (DECISIONS #6) so there is no impersonation
    window. These pin both halves — the plan named this class and it was never
    written.
    """

    def test_canonical_root_is_admin(self):
        with patch.object(fu, "ROOT_USER", "discord-1"),              patch.object(fu, "ADMIN_USERS", frozenset()):
            self.assertTrue(fu.is_admin("discord-1"))

    def test_someone_else_is_not(self):
        with patch.object(fu, "ROOT_USER", "discord-1"),              patch.object(fu, "ADMIN_USERS", frozenset()):
            self.assertFalse(fu.is_admin("discord-2"))

    def test_admin_users_membership_counts(self):
        with patch.object(fu, "ROOT_USER", None),              patch.object(fu, "ADMIN_USERS", frozenset({"discord-7"})):
            self.assertTrue(fu.is_admin("discord-7"))

    def test_a_display_name_is_ignored_when_the_flag_is_off(self):
        """The whole point: renaming yourself to the owner's handle grants
        nothing."""
        with patch.object(fu, "ROOT_USER", "divora"),              patch.object(fu, "ADMIN_LEGACY_NAME_MATCH", False):
            self.assertFalse(fu.is_admin("discord-99", display_name="divora"))

    def test_a_display_name_is_honoured_when_the_flag_is_on(self):
        with patch.object(fu, "ROOT_USER", "divora"),              patch.object(fu, "ADMIN_LEGACY_NAME_MATCH", True):
            self.assertTrue(fu.is_admin("discord-99", display_name="divora"))

    def test_a_canonical_root_cannot_be_matched_by_name_even_with_the_flag_on(self):
        """Once ROOT_USER is canonical the legacy shim grants nothing — no
        display name equals "discord-1". Migrating the config is what actually
        closes the rename hole, not flipping the flag."""
        with patch.object(fu, "ROOT_USER", "discord-1"),              patch.object(fu, "ADMIN_LEGACY_NAME_MATCH", True):
            self.assertFalse(fu.is_admin("discord-99", display_name="discord-1"))

    def test_none_is_never_admin(self):
        with patch.object(fu, "ROOT_USER", "discord-1"):
            self.assertFalse(fu.is_admin(None))


class TestValidateConfigWarnsOnLegacyAdminNames(unittest.TestCase):
    """A config still using display names is a live impersonation risk with the
    flag on, and silently broken admin commands with it off. Either way the
    operator should be told at startup, by name."""

    def test_it_names_every_non_canonical_entry(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "x"),              patch.object(fu, "ROOT_USER", "divora"),              patch.object(fu, "ADMIN_USERS", frozenset({"someone_else"})),              patch.object(fu, "ADMIN_LEGACY_NAME_MATCH", False):
            with self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.validate_config()
        blob = " ".join(logs.output)
        self.assertIn("divora", blob)
        self.assertIn("someone_else", blob)

    def test_without_discord_it_still_names_every_non_canonical_entry(self):
        """require_discord=False drops the token requirement and nothing else:
        main_local.py runs with it, and the same admin config applies there."""
        with patch.object(fu, "DISCORD_BOT_TOKEN", None), \
             patch.object(fu, "ROOT_USER", "divora"), \
             patch.object(fu, "ADMIN_USERS", frozenset({"someone_else"})), \
             patch.object(fu, "ADMIN_LEGACY_NAME_MATCH", False):
            with self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.validate_config(require_discord=False)
        blob = " ".join(logs.output)
        self.assertIn("divora", blob)
        self.assertIn("someone_else", blob)

    def test_without_discord_a_missing_token_is_not_an_error(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", None), \
             patch.object(fu, "ROOT_USER", "discord-1"):
            fu.validate_config(require_discord=False)
            with self.assertRaises(RuntimeError) as caught:
                fu.validate_config()
        self.assertIn("DISCORD_BOT_TOKEN", str(caught.exception))

    def test_a_fully_canonical_config_warns_about_nothing_without_discord_either(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", None), \
             patch.object(fu, "ROOT_USER", "discord-1"), \
             patch.object(fu, "ADMIN_USERS", frozenset({"discord-2"})), \
             patch.object(fu, "_CLAMPED_KNOBS", []):
            with self.assertNoLogs("fritz_utils", level="WARNING"):
                fu.validate_config(require_discord=False)

    def test_a_fully_canonical_config_warns_about_nothing(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "x"),              patch.object(fu, "ROOT_USER", "discord-1"),              patch.object(fu, "ADMIN_USERS", frozenset({"discord-2"})),              patch.object(fu, "_CLAMPED_KNOBS", []):
            with self.assertNoLogs("fritz_utils", level="WARNING"):
                fu.validate_config()

if __name__ == "__main__":
    unittest.main()


class TestConcurrencyKnobsCannotDeadlock(unittest.TestCase):
    """asyncio.Semaphore(0) is legal and simply never releases.

    IMAGE_GEN_MAX_CONCURRENCY=0 therefore did not fail — it made /gen hang on
    `async with` until Discord expired the interaction 15 minutes later, every
    time, with nothing in the log to explain it. The helper clamps so the bot
    cannot deadlock, and records so validate_config can say so out loud once
    logging is configured (a warning at import time may have nowhere to go).
    """

    def setUp(self):
        self._saved = list(fu._CLAMPED_KNOBS)
        fu._CLAMPED_KNOBS.clear()

    def tearDown(self):
        fu._CLAMPED_KNOBS[:] = self._saved

    def test_zero_is_clamped_to_one(self):
        with patch.dict(os.environ, {"_KNOB": "0"}):
            self.assertEqual(fu._at_least_one("_KNOB", "1"), 1)
        self.assertEqual(fu._CLAMPED_KNOBS, [("_KNOB", "0")])

    def test_negative_is_clamped_to_one(self):
        with patch.dict(os.environ, {"_KNOB": "-3"}):
            self.assertEqual(fu._at_least_one("_KNOB", "1"), 1)

    def test_non_numeric_is_clamped_and_quoted_back(self):
        """A typo is a different mistake from setting 0 and should read that
        way in the warning."""
        with patch.dict(os.environ, {"_KNOB": "abc"}):
            self.assertEqual(fu._at_least_one("_KNOB", "1"), 1)
        self.assertEqual(fu._CLAMPED_KNOBS, [("_KNOB", "'abc'")])

    def test_a_valid_value_passes_through_and_records_nothing(self):
        with patch.dict(os.environ, {"_KNOB": "4"}):
            self.assertEqual(fu._at_least_one("_KNOB", "1"), 4)
        self.assertEqual(fu._CLAMPED_KNOBS, [])

    def test_shipped_knobs_are_all_usable(self):
        for name in ("BLOCKING_POOL_SIZE", "IMAGE_GEN_MAX_CONCURRENCY",
                     "TTS_MAX_CONCURRENCY", "RELAY_MAX_BODY_CHARS",
                     "RELAY_MAX_PER_SENDER_PER_HOUR",
                     "RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR",
                     "RELAY_REPLY_WINDOW_MIN", "RELAY_RETENTION_DAYS"):
            self.assertGreaterEqual(getattr(fu, name), 1, name)

    def test_relay_counts_are_clamped_not_bare_ints(self):
        """A relay cap of 0 rejects every message and reads as a real limit.

        Checking the source rather than the values, because the values are
        identical either way until someone sets the env var to 0 - which is
        exactly the case a bare int() would sail straight through.
        """
        src = pathlib.Path(fu.__file__).read_text(encoding="utf-8")
        for name in ("RELAY_MAX_BODY_CHARS", "RELAY_MAX_PER_SENDER_PER_HOUR",
                     "RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR",
                     "RELAY_REPLY_WINDOW_MIN", "RELAY_RETENTION_DAYS"):
            line = next(ln for ln in src.splitlines()
                        if ln.startswith(name + ":"))
            self.assertIn("_at_least_one", line, name)

    def test_validate_config_warns_when_the_agent_tool_knob_is_set(self):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "x"),              patch.object(fu, "ROOT_USER", "discord-1"),              patch.object(fu, "_CLAMPED_KNOBS", []),              patch.object(fu, "RELAY_ENABLED", False),              patch.object(fu, "RELAY_AGENT_TOOL_ENABLED", True):
            with self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.validate_config()
        self.assertTrue(any("RELAY_AGENT_TOOL_ENABLED" in m for m in logs.output))

    def test_validate_config_quiet_when_relay_knobs_are_coherent(self):
        # (True, True) is the relay tool switched on, and says nothing.
        for enabled, tool in ((True, False), (False, False), (True, True)):
            with self.subTest(relay=enabled, tool=tool):
                with patch.object(fu, "DISCORD_BOT_TOKEN", "x"),                      patch.object(fu, "ROOT_USER", "discord-1"),                      patch.object(fu, "ADMIN_USERS", frozenset()),                      patch.object(fu, "_CLAMPED_KNOBS", []),                      patch.object(fu, "RELAY_ENABLED", enabled),                      patch.object(fu, "RELAY_AGENT_TOOL_ENABLED", tool):
                    with self.assertNoLogs("fritz_utils", level="WARNING"):
                        fu.validate_config()

    def test_only_a_plain_no_lets_everybody_run_programs(self):
        """A line in .env with its value rubbed out did, and nothing said so."""
        probe = ("import importlib, json, os, sys\nimport fritz_utils\nout = {}\n"
                 "for said in json.loads(sys.argv[1]):\n"
                 "    os.environ['EXEC_REQUIRE_ADMIN'] = said\n"
                 "    out[said] = importlib.reload(fritz_utils).EXEC_REQUIRE_ADMIN\n"
                 "del os.environ['EXEC_REQUIRE_ADMIN']\n"
                 "out['unset'] = importlib.reload(fritz_utils).EXEC_REQUIRE_ADMIN\n"
                 "print(json.dumps(out))")
        on, off = ("", "  ", "true", "1", "yes", "nonsense"), ("false", "0", "no", " OFF ")
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run([sys.executable, "-X", "utf8", "-c", probe, json.dumps([*on, *off])],
                                  cwd=pathlib.Path(__file__).resolve().parent.parent,
                                  env={**os.environ, "FRITZ_HOME": os.path.realpath(home)},
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]),
                         {**dict.fromkeys(on, True), **dict.fromkeys(off, False), "unset": True})

    def test_he_warns_while_everybody_may_run_programs(self):
        def said(**knobs):
            with patch.multiple(fu, DISCORD_BOT_TOKEN="x", ROOT_USER="discord-1", _CLAMPED_KNOBS=[], **knobs), \
                    self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.logging.getLogger("fritz_utils").warning("so that there is one")
                fu.validate_config()
            return any("EXEC_REQUIRE_ADMIN is off" in line for line in logs.output)

        self.assertTrue(said(EXEC_REQUIRE_ADMIN=False))
        self.assertFalse(said(EXEC_REQUIRE_ADMIN=True))
        self.assertFalse(said(EXEC_REQUIRE_ADMIN=False, EXEC_ALLOWED_COMMANDS=frozenset()), "there is nothing to run")

    def test_validate_config_warns_about_a_clamped_knob(self):
        fu._CLAMPED_KNOBS.append(("IMAGE_GEN_MAX_CONCURRENCY", "0"))
        with patch.object(fu, "DISCORD_BOT_TOKEN", "x"), \
             patch.object(fu, "ROOT_USER", "discord-1"):
            with self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.validate_config()
        self.assertTrue(any("IMAGE_GEN_MAX_CONCURRENCY" in m for m in logs.output))


class TestTheRelayToolsKnob(unittest.TestCase):
    """RELAY_AGENT_TOOL_ENABLED offers the relay tool (plan 12, PR 9), which
    carries through the relay: set without RELAY_ENABLED it does nothing, and
    the operator who set it is told so."""

    def _validate(self, relay: bool, tool: bool):
        with patch.object(fu, "DISCORD_BOT_TOKEN", "x"), \
             patch.object(fu, "ROOT_USER", "discord-1"), \
             patch.object(fu, "ADMIN_USERS", frozenset()), \
             patch.object(fu, "_CLAMPED_KNOBS", []), \
             patch.object(fu, "RELAY_ENABLED", relay), \
             patch.object(fu, "RELAY_AGENT_TOOL_ENABLED", tool):
            with self.assertLogs("fritz_utils", level="WARNING") as logs:
                fu.validate_config()
        return "; ".join(logs.output)

    def test_it_warns_when_the_relay_is_off(self):
        said = self._validate(relay=False, tool=True)
        for part in ("RELAY_AGENT_TOOL_ENABLED", "RELAY_ENABLED=false", "not offered"):
            with self.subTest(part=part):
                self.assertIn(part, said)

    def test_it_is_off_unless_set(self):
        src = pathlib.Path(fu.__file__).read_text(encoding="utf-8")
        line = next(ln for ln in src.splitlines() if ln.startswith("RELAY_AGENT_TOOL_ENABLED:"))
        self.assertIn('"RELAY_AGENT_TOOL_ENABLED", "false"', line)

    def test_only_the_brain_reads_it(self):
        """Where the tool is offered (mister_fritz._relay_offered), and the
        startup check: nowhere else decides it."""
        import ast
        repo = pathlib.Path(__file__).resolve().parents[1]
        readers = set()
        for path in sorted(repo.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Name) and node.id == "RELAY_AGENT_TOOL_ENABLED"
                        or isinstance(node, ast.Attribute) and node.attr == "RELAY_AGENT_TOOL_ENABLED"):
                    readers.add(path.name)
        self.assertEqual(readers, {"fritz_utils.py", "mister_fritz.py"})

    def test_env_example_says_it_is_off_and_needs_the_relay(self):
        env = (pathlib.Path(__file__).resolve().parents[1] / ".env.example"
               ).read_text(encoding="utf-8")
        section = env[env.index("RELAY_AGENT_TOOL_ENABLED") - 400:
                      env.index("RELAY_AGENT_TOOL_ENABLED")]
        self.assertIn("Off unless set", section)
        self.assertIn("RELAY_ENABLED", section)
        self.assertNotIn("does nothing today", section)


class TestGoogleKnobs(unittest.TestCase):
    """Plan 14 PR 15: the owner's Google, read-only. Each knob is read by
    google_mcp at call time, documented in README's own table and in
    .env.example, and off unless set."""

    KNOBS = ("GOOGLE_MCP_ENABLED", "GOOGLE_MCP_COMMAND", "GOOGLE_USER_EMAIL", "GOOGLE_WEB_ENABLED",
             "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET", "GOOGLE_MCP_CREDENTIALS_DIR", "FRITZ_GOOGLE")
    # And the desktop app's own token folder for its brain, read into
    # GOOGLE_MCP_CREDENTIALS_DIR rather than a knob of its own.
    # And whether he may write on a doc, which is asked where that is done.
    DOCUMENTED = (*KNOBS[:4], "GOOGLE_DOCS_SUGGEST", *KNOBS[4:], "FRITZ_GOOGLE_TOKENS")
    REPO = pathlib.Path(__file__).resolve().parents[1]

    def test_the_shipped_defaults(self):
        src = (self.REPO / "fritz_utils.py").read_text(encoding="utf-8")
        for expected in ('os.environ.get("GOOGLE_MCP_ENABLED", "false")',
                         'GOOGLE_MCP_DEFAULT = "uvx"',
                         'os.environ.get("GOOGLE_MCP_COMMAND", "").strip() or GOOGLE_MCP_DEFAULT',
                         'os.environ.get("FRITZ_GOOGLE", "").strip()',
                         'FRITZ_GOOGLE_TOKENS: str = os.environ.get("FRITZ_GOOGLE_TOKENS", "").strip()',
                         "    or FRITZ_GOOGLE_TOKENS\n",
                         'os.environ.get("GOOGLE_USER_EMAIL", "").strip() or None',
                         '"com.divora.fritz", "google"'):
            with self.subTest(expected=expected):
                self.assertIn(expected, src)

    def test_read_by_google_mcp_at_call_time(self):
        import ast
        tree = ast.parse((self.REPO / "google_mcp.py").read_text(encoding="utf-8"))
        read = {node.attr for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "fritz_utils"}
        self.assertLessEqual(set(self.KNOBS), read)

    def test_documented_in_their_own_table_and_in_env_example(self):
        readme = (self.REPO / "README.md").read_text(encoding="utf-8")
        section = readme[readme.index("### Google, read-only\n"):]
        section = section[:section.index("\n### ", 1)]
        self.assertEqual(re.findall(r"^\| `([A-Z_]+)` \|", section, flags=re.M), list(self.DOCUMENTED))
        self.assertNotIn("Reserved", section)
        env = (self.REPO / ".env.example").read_text(encoding="utf-8")
        block = env[env.index("Google, read-only, yours alone"):]
        block = block[:block.index("\n\n")]
        self.assertEqual(re.findall(r"^# ([A-Z_]+)=", block, flags=re.M), list(self.DOCUMENTED))
        self.assertNotIn("RESERVED", block)


class TestDesktopCompanionKnobs(unittest.TestCase):
    """Plan 14: the desktop companion's knobs, declared by P4 ahead of the
    code that reads them.

    The refusals hold whatever is built, because each describes a
    configuration no build should allow. PR 1 made three knobs live, PR 9 a
    fourth, COMPANION_TTS, whose unbuilt xtts says so, and plan 17's PR 20 the
    last, COMPANION_BIND; a scan of the tree keeps them read.
    (GOOGLE_MCP_ENABLED, reserved here until PR 15, has its own class above.)
    """

    LIVE = ("COMPANION_ENABLED", "COMPANION_TOKEN", "COMPANION_MAX_CLIENTS", "COMPANION_TTS", "COMPANION_BIND")
    TOKEN = "t" * 43

    def _patched(self, **knobs):
        values = {"DISCORD_BOT_TOKEN": "x", "ROOT_USER": "discord-1", "ADMIN_USERS": frozenset(),
                  "_CLAMPED_KNOBS": [], "RELAY_AGENT_TOOL_ENABLED": False, "ADMIN_PANEL_PASSWORD": "pw",
                  "COMPANION_ENABLED": False, "COMPANION_TOKEN": None, "COMPANION_BIND": "127.0.0.1",
                  "COMPANION_MAX_CLIENTS": 2, "COMPANION_TTS": "local", "GOOGLE_MCP_ENABLED": False,
                  "GOOGLE_USER_EMAIL": None, "GOOGLE_OAUTH_CLIENT_ID": None, "GOOGLE_OAUTH_CLIENT_SECRET": None}
        values.update(knobs)
        stack = contextlib.ExitStack()
        for name, value in values.items():
            stack.enter_context(patch.object(fu, name, value))
        return stack

    def _warnings(self, **knobs) -> str:
        with self._patched(**knobs), self.assertLogs("fritz_utils", level="WARNING") as logs:
            fu.validate_config()
        return "; ".join(logs.output)

    def _logged(self, **knobs) -> str:
        """Like _warnings, but nothing logged is an answer too: ""."""
        lines = []

        class _Collect(logging.Handler):
            def emit(self, record):
                lines.append(record.getMessage())

        log = logging.getLogger("fritz_utils")
        handler, level = _Collect(logging.WARNING), log.level
        log.addHandler(handler)
        log.setLevel(logging.WARNING)
        try:
            with self._patched(**knobs):
                fu.validate_config()
        finally:
            log.removeHandler(handler)
            log.setLevel(level)
        return "; ".join(lines)

    def _refusal(self, **knobs) -> str:
        with self._patched(**knobs), self.assertRaises(RuntimeError) as caught:
            fu.validate_config()
        return str(caught.exception)

    def test_the_shipped_defaults(self):
        """Read from source, so a developer's own .env cannot decide it."""
        src = pathlib.Path(fu.__file__).read_text(encoding="utf-8")
        for expected in ('os.environ.get("COMPANION_ENABLED", "false")',
                         'os.environ.get("COMPANION_TOKEN") or None',
                         'os.environ.get("COMPANION_BIND", "127.0.0.1")',
                         '_at_least_one("COMPANION_MAX_CLIENTS", "2")',
                         'os.environ.get("COMPANION_TTS", "local")',
                         'os.environ.get("GOOGLE_MCP_ENABLED", "false")',
                         # On unless turned off: a silent clip is passed over.
                         'os.environ.get("WHISPER_VAD_FILTER", "true")'):
            with self.subTest(expected=expected):
                self.assertIn(expected, src)

    def test_the_widgets_defaults(self):
        """PR 14: weather for Murfreesboro, Tennessee in fahrenheit unless
        told otherwise, the owner's call; the host's zone unless one is named."""
        src = pathlib.Path(fu.__file__).read_text(encoding="utf-8")
        for expected in ('os.environ.get("WEATHER_LATITUDE", "35.85")',
                         'os.environ.get("WEATHER_LONGITUDE", "-86.39")',
                         'os.environ.get("WEATHER_UNIT", "fahrenheit")',
                         '(os.environ.get("SCHEDULE_TIMEZONE") or "").strip() or _host_zone()'):
            with self.subTest(expected=expected):
                self.assertIn(expected, src)

    def test_the_host_zone_without_zoneinfos_posix_or_right_trees(self):
        for name, zone in (("posix/America/Chicago", "America/Chicago"), ("right/Europe/London", "Europe/London"),
                           ("Asia/Tokyo", "Asia/Tokyo")):
            with self.subTest(name=name), patch("tzlocal.get_localzone_name", return_value=name):
                self.assertEqual(fu._host_zone(), zone)

    def test_a_zone_is_spelled_exactly_wherever_it_is_checked(self):
        """On a case-blind filesystem (Windows, macOS) ZoneInfo loads
        america/chicago; a schedule kept in that name wouldn't load on Linux.
        Such a filesystem is stood in for here, so the check runs on any."""
        import zoneinfo
        with patch.object(zoneinfo, "ZoneInfo", lambda key: object()):
            for zone in ("america/chicago", "America/chicago", "America/Chicago."):
                with self.subTest(zone=zone), patch.object(fu, "SCHEDULE_TIMEZONE", zone):
                    self.assertIn("spelled exactly", self._refusal())
            with patch.object(fu, "SCHEDULE_TIMEZONE", "America/Chicago"), self._patched():
                fu.validate_config()
        with patch.object(zoneinfo, "available_timezones", lambda: {"Europe/London"}), \
                patch.object(fu, "SCHEDULE_TIMEZONE", "America/Chicago"):
            self.assertIn("SCHEDULE_TIMEZONE", self._refusal())

    def test_the_host_zone_is_an_iana_name_or_utc(self):
        from zoneinfo import ZoneInfo
        ZoneInfo(fu._host_zone())
        with patch("tzlocal.get_localzone_name", side_effect=RuntimeError("no zone")):
            self.assertEqual(fu._host_zone(), "UTC")
        with patch("tzlocal.get_localzone_name", return_value=None):
            self.assertEqual(fu._host_zone(), "UTC")

    def test_a_zone_this_machine_doesnt_know_is_refused(self):
        for zone in ("Mars/Olympus_Mons", "America/Chicag", "../etc", "america/chicago", "America/Chicago."):
            with self.subTest(zone=zone), patch.object(fu, "SCHEDULE_TIMEZONE", zone):
                self.assertIn("SCHEDULE_TIMEZONE", self._refusal())
        for zone in ("America/Chicago", "Europe/London", "UTC"):
            with self.subTest(zone=zone), patch.object(fu, "SCHEDULE_TIMEZONE", zone), self._patched():
                fu.validate_config()

    def test_the_weather_place(self):
        cases = {("35.85", "-86.39"): (35.85, -86.39), ("", ""): None, ("-90", "180"): (-90.0, 180.0)}
        for (lat, lon), place in cases.items():
            with self.subTest(lat=lat, lon=lon), patch.object(fu, "WEATHER_LATITUDE", lat), \
                    patch.object(fu, "WEATHER_LONGITUDE", lon):
                self.assertEqual(fu.weather_place(), place)
        for lat, lon, why in (("35.85", "", "together"), ("", "-86.39", "together"), ("north", "-86.39", "numbers"),
                              ("91", "0", "off the globe"), ("0", "-180.5", "off the globe")):
            with self.subTest(lat=lat, lon=lon), patch.object(fu, "WEATHER_LATITUDE", lat), \
                    patch.object(fu, "WEATHER_LONGITUDE", lon):
                with self.assertRaises(ValueError) as caught:
                    fu.weather_place()
                self.assertIn(why, str(caught.exception))
                self.assertIn(why, self._refusal())

    def test_the_weather_place_s_name(self):
        """WEATHER_PLACE's name while its numbers are the place's, as the
        desktop app reads it (setup.rs, Place::of); the default's own while
        the numbers are the default's; otherwise none (plan 22, R5)."""
        paris = "48.85,2.35 Paris, Île-de-France, France"
        cases = (
            (("48.85", "2.35", paris), "Paris, Île-de-France, France"),
            # Moved by hand, it isn't called that any more; nor written
            # otherwise than the app writes it.
            (("48.86", "2.35", paris), None),
            (("48.850", "2.35", paris), None),
            (("48.85", "2.35", "48.85,2.35"), None),
            (("48.85", "2.35", "48.85,2.35 "), None),
            (("48.85", "2.35", "Paris"), None),
            (("48.85", "2.35", ""), None),
            # The default place, named or not.
            (("35.85", "-86.39", ""), "Murfreesboro, Tennessee"),
            (("35.85", "-86.39", "35.85,-86.39 Murfreesboro, Tennessee, United States"),
             "Murfreesboro, Tennessee, United States"),
            (("35.85", "-86.39", paris), "Murfreesboro, Tennessee"),
            # No weather.
            (("", "", ""), None),
            (("", "", ",  Nowhere"), None),
            # What the file couldn't show taken out, and kept to the app's length.
            (("1.00", "2.00", "1.00,2.00 Bad\x1bTown\t"), "BadTown"),
            # Only those: Rust's char::is_control keeps a no-break space.
            (("1.00", "2.00", "1.00,2.00 Saint\u00a0Louis"), "Saint\u00a0Louis"),
            (("1.00", "2.00", "1.00,2.00 " + "x" * 300), "x" * fu.WEATHER_NAME_MAX_CHARS),
        )
        for (lat, lon, place), name in cases:
            with self.subTest(lat=lat, lon=lon, place=place), patch.object(fu, "WEATHER_LATITUDE", lat), \
                    patch.object(fu, "WEATHER_LONGITUDE", lon), patch.object(fu, "WEATHER_PLACE", place):
                self.assertEqual(fu.weather_place_name(), name)

    def test_a_weather_unit_it_doesnt_know_is_refused(self):
        with patch.object(fu, "WEATHER_UNIT", "kelvin"):
            self.assertIn("WEATHER_UNIT", self._refusal())
        with patch.object(fu, "WEATHER_UNIT", "celsius"), self._patched():
            fu.validate_config()

    def test_the_defaults_start_cleanly_and_quietly(self):
        with self._patched(), self.assertNoLogs("fritz_utils", level="WARNING"):
            fu.validate_config()

    # Every spelling here binds every interface: asyncio resolves the host with
    # getaddrinfo, and glibc (the Docker image) reads "0" and "0x0" as 0.0.0.0.
    WILDCARDS = ("0.0.0.0", " 0.0.0.0 ", "::", "[::]", "", "::0", "[::0]", "0::",
                 "0:0:0:0:0:0:0:0", "::0.0.0.0", "::%1", "0", "0x0", "000.000.000.000", "::ffff:0.0.0.0")

    def test_a_wildcard_bind_is_refused_enabled_or_not(self):
        """The token is the only gate on /companion; every interface is too
        many. Decided by the address, not the spelling."""
        for bind in self.WILDCARDS:
            for enabled in (False, True):
                with self.subTest(bind=bind, enabled=enabled):
                    said = self._refusal(COMPANION_BIND=bind, COMPANION_ENABLED=enabled,
                                         COMPANION_TOKEN=self.TOKEN)
                    self.assertIn("COMPANION_BIND", said)
                    self.assertIn("every network interface", said)

    def test_one_ip_address_is_taken_and_nothing_else(self):
        """PR 20 binds the address itself, so it must be one: a host name
        could name another machine, or several addresses."""
        for bind in ("localhost", "fritz-pc.tailnet.ts.net", "[::1]", "100.64.0.7:8001",
                     "100.64.0.7,100.64.0.8", "100.64.0.256",
                     # A zone Python's bind would drop; IPv4 in IPv6's clothes.
                     "fe80::1%12", "::ffff:100.64.0.7", "::ffff:127.0.0.1"):
            with self.subTest(bind=bind):
                said = self._refusal(COMPANION_BIND=bind, COMPANION_ENABLED=True, COMPANION_TOKEN=self.TOKEN)
                self.assertIn(f"COMPANION_BIND={bind!r} is not one plain IP address", said)
        for bind in ("100.64.0.7", "100.127.255.254", "fd7a:115c:a1e0::7", "127.0.0.2", "::1"):
            with self.subTest(bind=bind):
                self.assertEqual(self._logged(COMPANION_BIND=bind, COMPANION_ENABLED=True,
                                              COMPANION_TOKEN=self.TOKEN), "")

    def test_an_address_outside_tailscale_is_warned_about(self):
        """Anyone who can reach it can try the token, and nothing encrypts
        it; Tailscale's ranges and loopback are quiet."""
        for bind in ("192.168.1.20", "100.63.255.255", "100.128.0.1", "2001:db8::7", "fd7a:115c:a1e1::7"):
            with self.subTest(bind=bind):
                said = self._warnings(COMPANION_BIND=bind, COMPANION_ENABLED=True, COMPANION_TOKEN=self.TOKEN)
                self.assertIn(f"COMPANION_BIND={bind} is not a Tailscale address", said)
                self.assertIn("COMPANION_TOKEN", said)

    def test_a_bind_with_the_companion_off_says_it_does_nothing(self):
        said = self._warnings(COMPANION_BIND="100.64.0.7", COMPANION_ENABLED=False)
        self.assertIn("COMPANION_BIND=100.64.0.7 does nothing while COMPANION_ENABLED is off", said)
        self.assertEqual(self._logged(COMPANION_BIND="127.0.0.1", COMPANION_ENABLED=False), "")

    def test_an_enabled_companion_needs_a_token(self):
        said = self._refusal(COMPANION_ENABLED=True, COMPANION_TOKEN=None)
        self.assertIn("COMPANION_TOKEN is not set", said)
        self.assertIn("token_urlsafe", said)

    def test_the_live_knobs_set_well_start_quietly(self):
        self.assertEqual(self._logged(COMPANION_ENABLED=True, COMPANION_TOKEN=self.TOKEN,
                                      COMPANION_MAX_CLIENTS=3), "")

    def test_an_enabled_companion_with_no_panel_to_serve_it_says_so(self):
        """main_discord starts without ADMIN_PANEL_PASSWORD, panel and all
        left off, and /companion with it."""
        said = self._warnings(COMPANION_ENABLED=True, COMPANION_TOKEN=self.TOKEN,
                              ADMIN_PANEL_PASSWORD=None)
        self.assertIn("ADMIN_PANEL_PASSWORD is not set", said)
        self.assertIn("/companion", said)
        self.assertEqual(self._logged(COMPANION_ENABLED=False, ADMIN_PANEL_PASSWORD=None), "")

    def test_an_unknown_tts_mode_is_refused(self):
        # Values as they arrive after parsing, which strips and lowercases.
        for mode in ("kokoro", "piper", "none"):
            with self.subTest(mode=mode):
                self.assertIn("COMPANION_TTS", self._refusal(COMPANION_TTS=mode))
        for mode in ("local", "xtts", "off"):
            with self.subTest(mode=mode), self._patched(COMPANION_TTS=mode):
                fu.validate_config()          # accepted: no refusal

    def test_a_short_token_is_named_and_a_long_one_is_not(self):
        self.assertIn("COMPANION_TOKEN is 8 characters", self._warnings(COMPANION_TOKEN="abcdefgh"))
        self.assertIn("COMPANION_TOKEN is 31 characters", self._warnings(COMPANION_TOKEN="t" * 31))
        self.assertNotIn("characters", self._logged(COMPANION_TOKEN="t" * 32))
        self.assertNotIn("characters", self._logged(COMPANION_TOKEN=self.TOKEN))

    def test_values_are_parsed_as_the_environment_gives_them(self):
        """Every other test patches the parsed values, so this one reads a real
        environment in a fresh interpreter: whitespace and case are forgiven,
        and a padded wildcard is still refused."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        probe = ("import fritz_utils as f, json\n"
                 "out = {'tts': f.COMPANION_TTS, 'bind': f.COMPANION_BIND,\n"
                 "       'voice': [f.VOICE_ENGINE, f.KOKORO_VOICE, f.KOKORO_DIR], 'replies': f.DISCORD_VOICE_REPLIES,\n"
                 "       'takes': [f.DISCORD_FILE_MAX_MB, f.DISCORD_RECORDING_MAX_MIN]}\n"
                 "try:\n    f.validate_config(); out['started'] = True\n"
                 "except RuntimeError as e:\n    out['started'] = str(e)\n"
                 "print(json.dumps(out))")

        def parse(**env):
            full = {**os.environ, "DISCORD_BOT_TOKEN": "x", "ROOT_USER": "discord-1", **env}
            proc = subprocess.run([sys.executable, "-c", probe], cwd=repo, env=full,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            return json.loads(proc.stdout.strip().splitlines()[-1])

        out = parse(COMPANION_TTS=" XTTS ", COMPANION_BIND=" 127.0.0.1 ")
        self.assertEqual((out["tts"], out["bind"], out["started"]), ("xtts", "127.0.0.1", True))
        # His voice on Discord (plan 23, R40): a name left empty in .env is
        # none given.
        self.assertEqual((out["voice"][:2], out["replies"]), (["kokoro", "bm_george"], True))
        out = parse(VOICE_ENGINE=" ", KOKORO_VOICE=" ", KOKORO_DIR=" ", APPDATA="here", DISCORD_VOICE_REPLIES=" ")
        self.assertEqual(out["voice"], ["kokoro", "bm_george", os.path.join("here", "com.divora.fritz", "tts")])
        self.assertTrue(out["replies"])
        out = parse(VOICE_ENGINE=" XTTS ", KOKORO_VOICE=" bf_emma ", KOKORO_DIR=" there ", DISCORD_VOICE_REPLIES=" False ")
        self.assertEqual((out["voice"], out["replies"]), (["xtts", "bf_emma", "there"], False))
        self.assertTrue(parse(DISCORD_VOICE_REPLIES=" Yes ")["replies"])
        # What he takes with a message (R9).
        self.assertEqual(parse(DISCORD_FILE_MAX_MB=" ", DISCORD_RECORDING_MAX_MIN="")["takes"], [25, 10])
        self.assertEqual(parse(DISCORD_FILE_MAX_MB=" 8 ", DISCORD_RECORDING_MAX_MIN="3")["takes"], [8, 3])
        self.assertIn("VOICE_ENGINE='piper' is not one of kokoro, xtts", parse(VOICE_ENGINE="piper")["started"])
        out = parse(COMPANION_BIND=" 0.0.0.0 ")
        self.assertIn("every network interface", out["started"])

    def test_xtts_says_it_is_not_built_and_the_built_modes_say_nothing(self):
        """PR 9 built local and off; xtts, the brain's own speech, is still to
        come, and an operator who sets it must hear that nothing is spoken."""
        said = self._warnings(COMPANION_TTS="xtts")
        self.assertIn("COMPANION_TTS=xtts does nothing yet", said)
        self.assertIn("not built", said)
        self.assertIn("no speech at all", said)
        for mode in ("local", "off"):
            with self.subTest(mode=mode):
                self.assertEqual(self._logged(COMPANION_TTS=mode), "")

    def test_a_bind_never_moves_the_panel(self):
        """COMPANION_BIND adds a listener for /companion alone
        (test_companion_bind); the panel and the chat stay on loopback."""
        import admin_panel
        with self._patched(COMPANION_BIND="100.64.0.7"):
            self.assertEqual(admin_panel.server_config(app=None, port=0).host, "127.0.0.1")

    def test_google_says_what_it_still_needs(self):
        """PR 15: on, without the address every call is made for, or without
        the OAuth client sign-in needs, it says so; with both, nothing."""
        said = self._warnings(GOOGLE_MCP_ENABLED=True)
        self.assertIn("GOOGLE_USER_EMAIL is not set", said)
        self.assertIn("GOOGLE_OAUTH_CLIENT_ID or GOOGLE_OAUTH_CLIENT_SECRET is not set", said)
        said = self._logged(GOOGLE_MCP_ENABLED=True, GOOGLE_USER_EMAIL="owner@example.com",
                            GOOGLE_OAUTH_CLIENT_ID="id", GOOGLE_OAUTH_CLIENT_SECRET="secret")
        self.assertNotIn("GOOGLE", said)
        self.assertNotIn("GOOGLE", self._logged(GOOGLE_MCP_ENABLED=False))

    @staticmethod
    def _readers(knob):
        """Every line outside fritz_utils that names `knob` other than as a
        comment. bring_over.py names every setting, and reads none."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        return [f"{path.name}:{number}"
                for path in sorted(repo.glob("*.py")) if path.name not in ("fritz_utils.py", "bring_over.py")
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                if knob in line and not line.strip().startswith("#")]

    def test_the_live_ones_are_read(self):
        """The other side of it: a knob no longer warned about must do
        something. Read by code, as `fritz_utils.KNOB` at call time, not
        merely named in a docstring or a comment. That it is read where it
        matters is test_companion_api's to show, by behaviour (a log line
        reading it would satisfy this scan)."""
        import ast
        repo = pathlib.Path(__file__).resolve().parents[1]
        for knob in self.LIVE:
            readers = [path.name for path in sorted(repo.glob("*.py")) if path.name != "fritz_utils.py"
                       for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                       if isinstance(node, ast.Attribute) and node.attr == knob
                       and isinstance(node.value, ast.Name) and node.value.id == "fritz_utils"
                       and isinstance(node.ctx, ast.Load)]
            reader = {"COMPANION_ENABLED": "admin_panel.py",
                      "COMPANION_BIND": "companion_bind.py"}.get(knob, "companion_api.py")
            with self.subTest(knob=knob):
                self.assertIn(reader, readers, f"no code reads fritz_utils.{knob}")

    @staticmethod
    def _env_example_blocks() -> dict[str, str]:
        """.env.example's companion section: each knob's own comment, the
        lines between the previous knob (or the header's bare "#") and its
        `# KNOB=` line."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        env = (repo / ".env.example").read_text(encoding="utf-8")
        lines = env[env.index("Desktop companion (plan 14)"):].splitlines()[1:]
        blocks, current = {}, []
        for line in lines:
            knob = re.match(r"# ([A-Z_]+)=", line)
            if knob:
                blocks[knob.group(1)], current = " ".join(current), []
            elif line.strip() == "#":
                current = []
            elif line.startswith("#"):
                current.append(line.lstrip("# "))
            else:
                break
        return blocks

    def test_the_documentation_says_they_are_all_live(self):
        blocks = self._env_example_blocks()
        self.assertEqual(list(blocks), list(self.LIVE))
        # Decision 32: the token is its own secret.
        self.assertIn("deliberately separate from", blocks["COMPANION_TOKEN"])
        for knob in self.LIVE:
            with self.subTest(env=knob):
                self.assertNotIn("RESERVED", blocks[knob])
        env = (pathlib.Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
        header = env[env.index("Desktop companion (plan 14)"):].split("\n#\n", 1)[0]
        self.assertIn("All five are live", header)
        self.assertNotIn("RESERVED", header)
        repo = pathlib.Path(__file__).resolve().parents[1]
        readme = (repo / "README.md").read_text(encoding="utf-8")
        section = readme[readme.index("### Desktop companion settings\n"):]
        section = section[:section.index("\n### ", 1)]
        self.assertNotIn("eserved", section)
        self.assertIn("All five are live", section)
        self.assertEqual(re.findall(r"^\| `([A-Z_]+)` \|", section, flags=re.M), list(self.LIVE))


class TestGuildWars2Knobs(unittest.TestCase):
    """plans/15-guild-wars-2.md, G2: four settings declared ahead of the
    slices that read them, each saying so when set; and the secret, which
    is warned about when short or kept beside the database it protects."""

    _patched = TestDesktopCompanionKnobs._patched
    _warnings = TestDesktopCompanionKnobs._warnings
    _logged = TestDesktopCompanionKnobs._logged
    KNOBS = {"GW2_ENABLED": "G4", "GW2_KEY_SECRET": "G4", "GW2_IN_PUBLIC": "G5", "GW2_WEB_ENABLED": "G5"}
    SECRET = "SeCrEt" * 7

    def setUp(self):
        # A folder of the test's own for .env: never a developer's.
        import tempfile
        self.folder = tempfile.mkdtemp(prefix="fritz-dotenv-")
        self.addCleanup(shutil.rmtree, self.folder, True)
        patcher = patch.object(fu, "_DOTENV_DIR", self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, name: str, text: str) -> None:
        with open(os.path.join(self.folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def test_off_by_default_and_silent(self):
        self.assertEqual((fu.GW2_ENABLED, fu.GW2_KEY_SECRET, fu.GW2_IN_PUBLIC, fu.GW2_WEB_ENABLED),
                         (False, None, False, False))
        self.assertNotIn("GW2", self._logged())

    def test_none_says_it_does_nothing_yet(self):
        """All four are live since G5. Of the gate's two, only the web chat's
        is warned about, naming the one thing that proves who is typing
        there."""
        for knob in self.KNOBS:
            with self.subTest(knob=knob):
                said = self._logged(**{knob: self.SECRET if knob == "GW2_KEY_SECRET" else True})
                self.assertNotIn("does nothing yet", said)
                self.assertNotIn(self.SECRET, said)
        said = self._warnings(GW2_WEB_ENABLED=True)
        self.assertIn("GW2_WEB_ENABLED is on", said)
        self.assertIn("CHAT_PASSWORD is the only proof of who is typing", said)
        self.assertNotIn("GW2", self._logged(GW2_IN_PUBLIC=True))

    def test_googles_on_the_web_chat_is_warned_about_as_well(self):
        """Mail behind a name that is typed, and nothing said so."""
        self.assertFalse(fu.GOOGLE_WEB_ENABLED)
        google = {"GOOGLE_MCP_ENABLED": True, "GOOGLE_USER_EMAIL": "a@example.com", "GOOGLE_OAUTH_CLIENT_ID": "x",
                  "GOOGLE_OAUTH_CLIENT_SECRET": "y"}
        said = self._warnings(**google, GOOGLE_WEB_ENABLED=True)
        self.assertIn("GOOGLE_WEB_ENABLED is on", said)
        self.assertIn("CHAT_PASSWORD is the only proof of who is typing", said)
        self.assertNotIn("GOOGLE_WEB_ENABLED", self._logged(**google))
        self.assertNotIn("GOOGLE_WEB_ENABLED", self._logged(GOOGLE_WEB_ENABLED=True), "with no Google there is nothing to read")

    def test_suggestions_without_his_google_are_warned_about(self):
        self.assertFalse(fu.GOOGLE_DOCS_SUGGEST)
        self.assertIn("GOOGLE_DOCS_SUGGEST does nothing without GOOGLE_MCP_ENABLED", self._warnings(GOOGLE_DOCS_SUGGEST=True))
        google = {"GOOGLE_MCP_ENABLED": True, "GOOGLE_USER_EMAIL": "a@example.com", "GOOGLE_OAUTH_CLIENT_ID": "x",
                  "GOOGLE_OAUTH_CLIENT_SECRET": "y"}
        self.assertNotIn("GOOGLE_DOCS_SUGGEST", self._logged(**google, GOOGLE_DOCS_SUGGEST=True))

    def test_a_short_secret_is_named_by_its_length_alone(self):
        said = self._warnings(GW2_KEY_SECRET="hunter2")
        self.assertIn("GW2_KEY_SECRET is 7 characters long", said)
        self.assertNotIn("hunter2", said)
        self.assertIn("is 31 characters long", self._warnings(GW2_KEY_SECRET="x" * 31))
        self.assertNotIn("characters long", self._logged(GW2_KEY_SECRET="x" * 32))

    def test_one_kept_in_a_dotenv_is_named_by_the_file(self):
        """setup.py's backups hold what .env held; .env.example is no .env."""
        for name in (".env", ".env.bak.1796747071", ".env.example"):
            self.write(name, f"ROOT_USER=discord-1\nGW2_KEY_SECRET={self.SECRET}\n")
        said = self._warnings(GW2_KEY_SECRET=self.SECRET)
        self.assertIn("GW2_KEY_SECRET is set in .env and .env.bak.1796747071, beside the database", said)
        self.assertNotIn(".env.example", said)
        self.assertNotIn(self.SECRET, said)

    def test_a_dotenv_without_it_is_not_named(self):
        self.write(".env", "GW2_KEY_SECRET=\nGW2_ENABLED=true\n")
        self.write(".env.bak.1", "# GW2_KEY_SECRET=commented out\n")
        self.assertNotIn("is set in", self._logged(GW2_KEY_SECRET=self.SECRET))
        # Unset, the files are not even read.
        self.write(".env", f"GW2_KEY_SECRET={self.SECRET}\n")
        self.assertNotIn("is set in", self._logged())

    def test_values_are_parsed_as_the_environment_gives_them(self):
        repo = pathlib.Path(__file__).resolve().parents[1]
        probe = ("import fritz_utils as f, json\n"
                 "print(json.dumps([f.GW2_ENABLED, f.GW2_KEY_SECRET, f.GW2_IN_PUBLIC, f.GW2_WEB_ENABLED]))")

        def parse(**env):
            full = {**os.environ, "DISCORD_BOT_TOKEN": "x", "ROOT_USER": "discord-1", **env}
            proc = subprocess.run([sys.executable, "-c", probe], cwd=repo, env=full,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            return json.loads(proc.stdout.strip().splitlines()[-1])

        self.assertEqual(parse(GW2_ENABLED="TRUE", GW2_KEY_SECRET="  padded  ", GW2_IN_PUBLIC="1",
                               GW2_WEB_ENABLED="yes"), [True, "padded", True, True])
        self.assertEqual(parse(GW2_ENABLED="no", GW2_KEY_SECRET="   ", GW2_IN_PUBLIC="false",
                               GW2_WEB_ENABLED=""), [False, None, False, False])

    def test_unset_they_are_off(self):
        """Their defaults, with none of them in the environment (conftest pins
        them) and no .env read (a developer's might set them)."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        probe = ("import dotenv\ndotenv.load_dotenv = lambda *a, **k: False\n"
                 "import fritz_utils as f, json\n"
                 "print(json.dumps([f.GW2_ENABLED, f.GW2_KEY_SECRET, f.GW2_IN_PUBLIC, f.GW2_WEB_ENABLED]))")
        env = {k: v for k, v in os.environ.items() if k not in self.KNOBS}
        env.update(DISCORD_BOT_TOKEN="x", ROOT_USER="discord-1")
        proc = subprocess.run([sys.executable, "-c", probe], cwd=repo, env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual(json.loads(proc.stdout.strip().splitlines()[-1]), [False, None, False, False])

    def test_the_g4_ones_are_live_and_quiet(self):
        """GW2_ENABLED and GW2_KEY_SECRET do what they say since G4, so
        neither warns that it does nothing."""
        with patch.object(fu, "sys", MagicMock(platform="win32")):
            said = self._logged(GW2_ENABLED=True, GW2_KEY_SECRET=self.SECRET)
        self.assertNotIn("GW2", said)

    def test_on_with_nowhere_to_keep_a_key_says_so(self):
        """Off Windows, without GW2_KEY_SECRET, every registration is refused:
        the operator hears why at startup rather than from a user."""
        for platform, secret, enabled, warned in (("linux", None, True, True),
                                                  ("linux", "x" * 40, True, False),
                                                  ("win32", None, True, False),
                                                  ("linux", None, False, False)):
            with self.subTest(platform=platform, secret=bool(secret), enabled=enabled),                     patch.object(fu, "sys", MagicMock(platform=platform)):
                said = self._logged(GW2_ENABLED=enabled, GW2_KEY_SECRET=secret)
                self.assertEqual("there is nowhere to keep a Guild Wars 2 key" in said, warned, said)
                if warned:
                    self.assertIn("set GW2_KEY_SECRET", said)

    def test_the_pointer_follows_the_flag(self):
        reply = "Refused."
        self.assertEqual(fu.with_gw2_pointer(reply), reply)
        with patch.object(fu, "GW2_ENABLED", True):
            self.assertEqual(fu.with_gw2_pointer(reply), f"{reply} {fu.GW2_REGISTER_POINTER}")
        self.assertIn("privately with /gw2 register", fu.GW2_REGISTER_POINTER)

    def test_who_reads_them(self):
        """secret_box reads the secret, and the store, Plex's host command and
        its page at the desk name it when there is none; the store, /gw2's commands, the desk's form (companion_api),
        the cog's boot, the executor's tool helper, the item and
        achievement indexes' jobs, and what a Discord server may have of the
        game without a key (discord_almanac, discord_parlour) read GW2_ENABLED; only the gate
        reads the other two; only the store calls secret_box, and Plex's keys
        do; and nothing outside the store calls its save(): registration is register()."""
        allowed = {"GW2_ENABLED": ("bot_commands.py:", "companion_api.py:", "discord_almanac.py:", "discord_parlour.py:", "gw2_achievements.py:",
                                   "gw2_card.py:", "gw2_items.py:", "gw2_store.py:", "main_discord.py:", "mister_fritz.py:"),
                   "GW2_KEY_SECRET": ("secret_box.py:", "gw2_store.py:", "plex_client.py:", "plex_desk.py:"),
                   "GW2_IN_PUBLIC": ("gw2_tools.py:",), "GW2_WEB_ENABLED": ("gw2_tools.py:",)}
        for knob in self.KNOBS:
            with self.subTest(knob=knob):
                readers = TestDesktopCompanionKnobs._readers(knob)
                self.assertTrue(readers)
                self.assertEqual([r for r in readers if not r.startswith(allowed[knob])], [])
        self.assertEqual(sorted({r.split(":")[0] for r in TestDesktopCompanionKnobs._readers("GW2_ENABLED")}),
                         ["bot_commands.py", "companion_api.py", "discord_almanac.py", "discord_parlour.py", "gw2_achievements.py", "gw2_card.py", "gw2_items.py",
                          "gw2_store.py", "main_discord.py", "mister_fritz.py"])
        callers = [r for r in TestDesktopCompanionKnobs._readers("secret_box")
                   if not r.startswith(("secret_box.py:", "gw2_store.py:", "plex_keys.py:"))]
        self.assertEqual(callers, [])
        self.assertEqual(TestDesktopCompanionKnobs._readers("gw2_store.save"), [])


def _jwt_part(obj) -> str:
    import base64
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


# Made up, in a Guild Wars 2 API key's shape: 8-4-4-4-20-4-4-4-12 hex.
_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
_UUID = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
_HEADER = _jwt_part({"alg": "HS256"})
_SUBTOKEN = f"{_HEADER}.{_jwt_part({'permissions': ['account', 'wallet'], 'exp': 1})}.c2lnbmF0dXJl"
_OTHER_JWT = f"{_HEADER}.{_jwt_part({'sub': '42', 'permissions': ['admin']})}.c2lnbmF0dXJl"


class TestSecretShaped(unittest.TestCase):
    """plans/15-guild-wars-2.md G1: what every chat path refuses."""

    def test_a_key_anywhere_in_a_message(self):
        self.assertEqual(len(_KEY), 72)
        for text in (_KEY, _KEY.lower(), f"here: {_KEY}.", f"```{chr(10)}{_KEY}{chr(10)}```",
                     f"`{_KEY}`", f"key={_KEY}&x"):
            with self.subTest(text=text):
                self.assertTrue(fu.secret_shaped(text))
                self.assertTrue(fu.secret_shaped(text, whole=True))

    def test_white_space_only_beside_a_hyphen(self):
        for spaced in (_KEY.replace("-", " - "), _KEY.replace("-", "-" + chr(10)),
                       _KEY.replace("-6071", chr(9) + "-6071")):
            with self.subTest(spaced=spaced):
                self.assertTrue(fu.secret_shaped(spaced))
                # Too loose to delete a guild message for.
                self.assertFalse(fu.secret_shaped(spaced, whole=True))
        # Inside a run, it is not a key at all.
        broken = _KEY[:40] + " " + _KEY[40:]
        self.assertFalse(fu.secret_shaped(broken))

    def test_two_uuids_are_not_a_key(self):
        for text in (f"{_UUID} {_UUID}", f"{_UUID}{chr(10)}{_UUID}", f"{_UUID}-{_UUID}", _UUID):
            with self.subTest(text=text):
                self.assertFalse(fu.secret_shaped(text))

    def test_even_with_more_hex_run_into_it(self):
        # Pasted twice, or with a word that starts a-f run into it.
        for text in (_KEY + _KEY, "F" + _KEY, _KEY + "0", "codeword" + _KEY,
                     _KEY + "and thanks"):
            with self.subTest(text=text):
                self.assertTrue(fu.secret_shaped(text))
                self.assertTrue(fu.secret_shaped(text, whole=True))

    def test_arenanets_subtokens_and_no_other_jwt(self):
        self.assertTrue(fu.secret_shaped(f"token {_SUBTOKEN} please"))
        self.assertTrue(fu.secret_shaped(_SUBTOKEN, whole=True))
        for other in (_OTHER_JWT, f"{_HEADER}.{_jwt_part({'sub': '1'})}.sig",
                      f"{_HEADER}.{_jwt_part({'permissions': []})}.sig",
                      f"{_HEADER}.{_jwt_part({'permissions': ['account', 'admin']})}.sig",
                      f"{_HEADER}.eyJub3QganNvbg.sig"):
            with self.subTest(other=other):
                self.assertFalse(fu.secret_shaped(other))
        # A payload the pattern lets through begins '{"'; the reader alone
        # can be handed one that is not an object.
        self.assertFalse(fu._gw2_subtoken(_jwt_part(["account"])))

    def test_nothing_is_nothing(self):
        for text in ("", None, 42, "an ordinary message"):
            with self.subTest(text=text):
                self.assertFalse(fu.secret_shaped(text))


class TestMaskSecrets(unittest.TestCase):
    """For log lines: every key, spaced or not, and every JWT, ArenaNet's or not."""

    def test_masks_keys_and_every_jwt(self):
        masked = fu.mask_secrets(f"a {_KEY} b {_KEY.replace('-', ' - ')} c {_OTHER_JWT} d {_SUBTOKEN} e")
        self.assertEqual(masked, "a [redacted] b [redacted] c [redacted] d [redacted] e")

    def test_a_key_pasted_twice(self):
        self.assertEqual(fu.mask_secrets(_KEY + _KEY), "[redacted][redacted]")
        self.assertEqual(fu.mask_secrets("F" + _KEY + "0"), "F[redacted]0")

    def test_a_key_broken_beside_a_hyphen_as_a_repr_or_json_shows_it(self):
        for gap in ("\n", "\t", "\xa0", "\u2028"):
            with self.subTest(gap=repr(gap)):
                self.assertEqual(fu.mask_secrets(repr(_KEY.replace("-", gap + "-"))), "'[redacted]'")
                self.assertEqual(fu.mask_secrets(json.dumps(_KEY.replace("-", "-" + gap))), '"[redacted]"')

    def test_a_jwt_run_into_a_word_or_another(self):
        self.assertEqual(fu.mask_secrets("Bearer" + _OTHER_JWT), "Bearer[redacted]")
        self.assertEqual(fu.mask_secrets(_OTHER_JWT + _SUBTOKEN), "[redacted][redacted]")
        self.assertTrue(fu.secret_shaped("token" + _SUBTOKEN))
        self.assertTrue(fu.secret_shaped(_OTHER_JWT + _SUBTOKEN))

    def test_a_payload_nested_too_deep_is_no_subtoken(self):
        import base64
        deep = base64.urlsafe_b64encode(b"[" * 100_000).decode().rstrip("=")
        self.assertFalse(fu._gw2_subtoken(deep))
        self.assertFalse(fu.secret_shaped(f"eyJhbGciOiJIUzI1NiJ9.eyJ{deep}.sig"))

    def test_the_signature_stops_where_another_token_starts(self):
        cases = {
            "eyJa.eyJb.c": "#", "eyJa.eyJb.": "#", "x eyJa.eyJb.c, y": "x #, y", "eyJa.eyJb": "eyJa.eyJb",
            "eyJa.eyJb.ceyJa.eyJb.c": "##", "eyJa.eyJb.eyJa.eyJb.c": "##", "eyJa.eyJb.c.eyJd.eyJe.f": "#.#",
            "eyJa.b.eyJc.eyJd.e": "eyJa.b.#", "eyJeyJ.eyJ.": "#", "eyJa.eyJb.ceyJd": "#", "eyJa.eyJb,eyJc.eyJd.": "eyJa.eyJb,#",
        }
        for text, masked in cases.items():
            with self.subTest(text=text):
                self.assertEqual(fu.mask_secrets(text), masked.replace("#", "[redacted]"))

    def test_text_made_to_keep_him_busy_doesnt(self):
        """A pattern read each of these over and over: a file of them on
        Discord held up everybody for as long as that took."""
        for text in ("eyJ" * 400_000, "eyJ.eyJ." + "eyJ" * 400_000, "eyJa." * 200_000, "eyJ.eyJ" * 100_000):
            with self.subTest(text=text[:12]):
                began = time.monotonic()
                fu.secret_shaped(text)
                fu.mask_secrets(text)
                self.assertLess(time.monotonic() - began, 5)

    def test_leaves_the_rest(self):
        text = f"uuid {_UUID} and 1234 and eyJ alone"
        self.assertEqual(fu.mask_secrets(text), text)
