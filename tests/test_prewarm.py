"""
Tests for the Ollama pre-warm helper (Phase 12).

We mock the `ollama` module so the tests don't require a live Ollama
instance — what we care about is that prewarm_models passes the right
arguments and silently swallows failures.
"""
import pathlib
import subprocess
import sys
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

REPO = pathlib.Path(__file__).resolve().parent.parent


def _install_fake_ollama() -> types.ModuleType:
    """Replace the real ollama module in sys.modules with a MagicMock-backed stub.

    ollama_recovery (which the pre-warm calls through) is imported first, so it
    and langchain_ollama bind the real module: imported under the stub, they
    would fail and every pre-warm with them."""
    import ollama_recovery  # noqa: F401
    fake = types.ModuleType("ollama")
    fake.chat = MagicMock()
    fake.embed = MagicMock()
    fake.show = MagicMock()
    fake.generate = MagicMock()
    sys.modules["ollama"] = fake
    return fake


def _wait_for(thread: threading.Thread, timeout: float = 2.0) -> None:
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise AssertionError("Pre-warm thread did not complete in time")


class TestPrewarmModels(unittest.TestCase):
    def setUp(self):
        self._real_ollama = sys.modules.get("ollama")
        self.fake = _install_fake_ollama()
        # Import after sys.modules is patched so prewarm's `import ollama`
        # picks up the stub on first use.
        import importlib
        import prewarm
        importlib.reload(prewarm)
        self.prewarm = prewarm

    def tearDown(self):
        if self._real_ollama is not None:
            sys.modules["ollama"] = self._real_ollama
        else:
            sys.modules.pop("ollama", None)

    def test_chat_models_are_pre_warmed(self):
        t = self.prewarm.prewarm_models(
            chat_models=("alpha", "beta"),
            embedding_models=(),
            keep_alive="5m",
        )
        _wait_for(t)
        self.assertEqual(self.fake.chat.call_count, 2)
        models_called = [c.kwargs.get("model") for c in self.fake.chat.call_args_list]
        self.assertEqual(set(models_called), {"alpha", "beta"})

    def test_chat_prewarm_uses_single_token_and_passes_keep_alive(self):
        t = self.prewarm.prewarm_models(
            chat_models=("alpha",),
            embedding_models=(),
            keep_alive="-1",
        )
        _wait_for(t)
        call = self.fake.chat.call_args_list[0]
        self.assertEqual(call.kwargs["model"], "alpha")
        self.assertEqual(call.kwargs["keep_alive"], "-1")
        self.assertEqual(call.kwargs["options"], {"num_predict": 1})

    def test_the_model_left_loaded_is_warmed_over_a_long_prompt(self):
        """A runner's first large batch is slow once: Gemma 4 took 16.8 s
        over its first 1,024 tokens, and the first turn paid it. The last
        warmed is the one left loaded; the others give way to it."""
        _wait_for(self.prewarm.prewarm_models(chat_models=("llava", "llama3.2", "gemma4-fritz"),
                                              keep_alive="5m"))
        said = [(c.kwargs["model"], c.kwargs["messages"]) for c in self.fake.chat.call_args_list]
        self.assertEqual(said, [("llava", [{"role": "user", "content": "."}]),
                                ("llama3.2", [{"role": "user", "content": "."}]),
                                ("gemma4-fritz", [{"role": "user", "content": self.prewarm.WARM_CHAT}])])
        # Over one whole batch of 1,024 tokens, at four characters a token
        # or more; the embedder's well under its 512.
        self.assertGreater(len(self.prewarm.WARM_CHAT), 4 * 1024 + 1000)
        self.assertLess(len(self.prewarm.WARM_EMBED), 4 * 300)
        self.assertGreater(len(self.prewarm.WARM_EMBED), 4 * 100)

    def _reading(self, read_prompt, chat=None) -> list:
        """What is asked of whom, in order, where he has a prompt to read."""
        did = []
        self.fake.chat.side_effect = chat or (lambda **k: did.append((k["model"], k["messages"][0]["content"])))
        self.fake.embed.side_effect = lambda **k: did.append(k["model"])
        _wait_for(self.prewarm.prewarm_models(chat_models=("llava", "gemma4-fritz"), embedding_models=("mxbai-embed-large",),
                                              read_prompt=lambda: read_prompt(did)))
        return did

    def test_his_own_prompt_is_read_in_place_of_the_long_one(self):
        """Last of all, as it may wait for his tools to load."""
        did = self._reading(lambda did: did.append("his prompt"))
        self.assertEqual(did, [("llava", "."), ("gemma4-fritz", "."), "mxbai-embed-large", "his prompt"])

    def test_where_it_can_t_be_read_the_long_one_is(self):
        def fails(did):
            raise RuntimeError("no tools")
        with self.assertLogs(self.prewarm.logger, "INFO") as logs:
            did = self._reading(fails)
        self.assertEqual(did, [("llava", "."), ("gemma4-fritz", "."), "mxbai-embed-large", ("gemma4-fritz", self.prewarm.WARM_CHAT)])
        self.assertTrue(any("His prompt could not be read ahead (RuntimeError)" in line for line in logs.output))

    def test_a_model_that_would_not_load_is_asked_no_more(self):
        def missing(**k):
            raise RuntimeError("ollama down")
        self.assertEqual(self._reading(lambda did: did.append("his prompt"), chat=missing), ["mxbai-embed-large"])

    def test_embedding_models_use_the_endpoint_memory_searches_use(self):
        """/api/embed, over a few sentences: the first memory search, of 21
        tokens, took 6.8 s after a warm-up of one."""
        t = self.prewarm.prewarm_models(
            chat_models=(),
            embedding_models=("mxbai-embed-large",),
            keep_alive="5m",
        )
        _wait_for(t)
        self.fake.embed.assert_called_once()
        self.assertEqual(self.fake.embed.call_args.kwargs,
                         {"model": "mxbai-embed-large", "input": self.prewarm.WARM_EMBED, "keep_alive": "5m"})
        from langchain_ollama import OllamaEmbeddings
        import inspect
        self.assertIn("self._client.embed(", inspect.getsource(OllamaEmbeddings.embed_documents))

    def test_empty_model_names_are_filtered_out(self):
        # Passing None or "" for a model (e.g. a blank FAST_OLLAMA_MODEL) must not crash.
        t = self.prewarm.prewarm_models(
            chat_models=("alpha", "", None),
            embedding_models=("",),
            keep_alive="5m",
        )
        _wait_for(t)
        self.assertEqual(self.fake.chat.call_count, 1)
        self.fake.embed.assert_not_called()

    def test_chat_failures_are_swallowed(self):
        # A failing pre-warm must not propagate or crash subsequent ones.
        self.fake.chat.side_effect = [RuntimeError("ollama down"), None]
        t = self.prewarm.prewarm_models(
            chat_models=("alpha", "beta"),
            embedding_models=(),
            keep_alive="5m",
        )
        _wait_for(t)
        # Both models were attempted; the first failed, the second still went through.
        self.assertEqual(self.fake.chat.call_count, 2)

    def test_a_model_ollama_has_not_got_is_said(self):
        class Missing(Exception):
            status_code = 404
        self.fake.chat.side_effect = [Missing("model 'gemma4-fritz' not found"), None]
        with self.assertLogs(self.prewarm.logger, "WARNING") as said:
            _wait_for(self.prewarm.prewarm_models(chat_models=("gemma4-fritz", "beta"), embedding_models=(),
                                                  keep_alive="5m"))
        self.assertEqual(len(said.output), 1)
        self.assertIn("Ollama has no model 'gemma4-fritz': make it", said.output[0])
        self.assertEqual(self.fake.chat.call_count, 2)

    def test_thread_is_daemon(self):
        t = self.prewarm.prewarm_models(
            chat_models=("alpha",),
            embedding_models=(),
            keep_alive="5m",
        )
        self.assertTrue(t.daemon, "Pre-warm thread must be a daemon so it doesn't block bot exit")
        _wait_for(t)


class TestKeepAliveConfig(unittest.TestCase):
    """Phase 12: OLLAMA_KEEP_ALIVE is plumbed end-to-end."""

    def test_default_is_five_minutes(self):
        # Reload fritz_utils in a clean env so the env override doesn't leak in
        # from outside.
        import importlib
        import os
        # And without the developer's .env, which reload would read again: the
        # default is the code's, whatever a local .env pins.
        with patch.dict(os.environ, {}, clear=False) as env, patch("dotenv.load_dotenv"):
            env.pop("OLLAMA_KEEP_ALIVE", None)
            import fritz_utils
            importlib.reload(fritz_utils)
            self.assertEqual(fritz_utils.OLLAMA_KEEP_ALIVE, "5m")
        importlib.reload(fritz_utils)

    def test_env_var_overrides_default(self):
        import importlib
        import os
        with patch.dict(os.environ, {"OLLAMA_KEEP_ALIVE": "30m"}):
            import fritz_utils
            importlib.reload(fritz_utils)
            self.assertEqual(fritz_utils.OLLAMA_KEEP_ALIVE, "30m")
        importlib.reload(fritz_utils)

    def test_a_bare_number_goes_to_ollama_as_a_number(self):
        # Ollama parses a STRING keep_alive with Go's time.ParseDuration, which
        # refuses "-1" or "300" ("time: missing unit in duration": HTTP 400 on
        # every request; only a bare "0" gets through); as numbers of seconds
        # it takes them all.
        from fritz_utils import parse_keep_alive
        self.assertEqual(parse_keep_alive("-1"), -1)
        self.assertIs(type(parse_keep_alive("-1")), int)
        self.assertEqual(parse_keep_alive("0"), 0)
        self.assertEqual(parse_keep_alive(" 300 "), 300)
        self.assertEqual(parse_keep_alive("+60"), 60)

    def test_a_duration_goes_as_written(self):
        from fritz_utils import parse_keep_alive
        for d in ("5m", "-1m", "30s", "1h", "1h30m"):
            self.assertEqual(parse_keep_alive(d), d)

    def test_unset_or_blank_is_five_minutes(self):
        from fritz_utils import parse_keep_alive
        for raw in (None, "", "   "):
            self.assertEqual(parse_keep_alive(raw), "5m")

    def test_the_setting_is_parsed(self):
        import importlib
        import os
        with patch.dict(os.environ, {"OLLAMA_KEEP_ALIVE": "-1"}):
            import fritz_utils
            importlib.reload(fritz_utils)
            self.assertEqual(fritz_utils.OLLAMA_KEEP_ALIVE, -1)
        importlib.reload(fritz_utils)


class TestWarmingOrder(unittest.TestCase):
    """The last model warmed is the one left loaded on a small GPU, so the
    thinking model goes last; a model in two roles is warmed once."""

    def setUp(self):
        self._real_ollama = sys.modules.get("ollama")
        # ollama_recovery binds the real ollama before the fake goes in.
        import ollama_recovery  # noqa: F401
        self.fake = _install_fake_ollama()
        import importlib
        import prewarm
        importlib.reload(prewarm)
        self.prewarm = prewarm

    def tearDown(self):
        if self._real_ollama is not None:
            sys.modules["ollama"] = self._real_ollama
        else:
            sys.modules.pop("ollama", None)

    def _warmed(self, **kw):
        _wait_for(self.prewarm.prewarm_models(**kw))
        return [c.kwargs["model"] for c in self.fake.chat.call_args_list]

    def test_the_thinking_model_is_warmed_last(self):
        import fritz_utils
        with patch.multiple(fritz_utils, THINKING_OLLAMA_MODEL="gpt-oss", FAST_OLLAMA_MODEL="llama3.2",
                            VISION_MODEL="llava", EMBEDDING_MODEL="mxbai-embed-large"):
            models = self.prewarm.configured_models()
        self.assertEqual(self._warmed(**models), ["llama3.2", "gpt-oss"])

    def test_the_one_that_looks_at_pictures_is_looked_for_not_loaded(self):
        """Plan 26, E4: the first picture loads it. It took 8 GB of the card
        at every start, or was thrown out again at once."""
        self._warmed(**self._with_llava())
        self.fake.show.assert_called_once_with("llava")
        self.fake.generate.assert_not_called()      # which loads one as well as a chat does
        self.assertEqual([c.kwargs["model"] for c in self.fake.embed.call_args_list], ["mxbai-embed-large"])

    def _with_llava(self) -> dict:
        import fritz_utils
        with patch.multiple(fritz_utils, THINKING_OLLAMA_MODEL="gpt-oss", FAST_OLLAMA_MODEL="gpt-oss",
                            VISION_MODEL="llava", EMBEDDING_MODEL="mxbai-embed-large"):
            return self.prewarm.configured_models()

    def test_one_that_isnt_there_is_said_at_the_start(self):
        """And not only once somebody sends a picture. His prompt is read all the same."""
        class Missing(Exception):
            status_code = 404
        self.fake.show.side_effect = Missing("model 'llava' not found")
        read = MagicMock()
        with self.assertLogs(self.prewarm.logger, "WARNING") as said:
            self.assertEqual(self._warmed(**self._with_llava(), read_prompt=read), ["gpt-oss"])
        self.assertEqual(len(said.output), 1)
        self.assertIn("Ollama has no model 'llava': make it", said.output[0])
        read.assert_called_once_with()

    def test_an_ollama_that_cant_say_alarms_nobody(self):
        self.fake.show.side_effect = ConnectionError("refused")
        read = MagicMock()
        with self.assertNoLogs(self.prewarm.logger, "WARNING"):
            self._warmed(**self._with_llava(), read_prompt=read)
        read.assert_called_once_with()

    def test_gemma_4_doing_it_all_is_warmed_alone(self):
        """No llava is loaded beside it, or in its place, or asked after."""
        import fritz_utils
        with patch.multiple(fritz_utils, THINKING_OLLAMA_MODEL="gemma4-fritz", FAST_OLLAMA_MODEL="gemma4-fritz",
                            VISION_MODEL=fritz_utils.eyes_for("gemma4-fritz"), EMBEDDING_MODEL="mxbai-embed-large"):
            models = self.prewarm.configured_models()
        self.assertEqual(self._warmed(**models), ["gemma4-fritz"])
        self.fake.show.assert_not_called()

    def test_a_model_in_two_roles_is_warmed_once_at_its_last_place(self):
        self.assertEqual(self._warmed(chat_models=("gpt-oss", "llava", "gpt-oss"), keep_alive="5m"),
                         ["llava", "gpt-oss"])

    def test_zero_is_kept(self):
        # `keep_alive or "5m"` once turned 0 (unload at once) into five minutes.
        self._warmed(chat_models=("alpha",), keep_alive=0)
        self.assertEqual(self.fake.chat.call_args.kwargs["keep_alive"], 0)

    def test_a_runner_crash_is_recovered(self):
        import ollama_recovery
        crash = ollama_recovery.ollama.ResponseError(
            "llama-server process has terminated: exit status 0xc0000409", 500)
        self.fake.chat.side_effect = [crash, None]
        with patch.object(ollama_recovery, "make_room", return_value=["llava:latest"]) as room, \
                self.assertLogs("ollama_recovery", "WARNING"):
            self.assertEqual(self._warmed(chat_models=("gpt-oss",), keep_alive="5m"),
                             ["gpt-oss", "gpt-oss"])
        room.assert_called_once()


class _Ollama:
    """What it has loaded, as (name, how much longer it is kept), and what was asked of it."""

    def __init__(self, *loaded, fails=None):
        now = datetime.now(timezone.utc)
        self.loaded = [types.SimpleNamespace(model=name, expires_at=now + kept if kept else None) for name, kept in loaded]
        self.asked, self.fails = [], fails or {}

    def ps(self):
        if "ps" in self.fails:
            raise self.fails["ps"]
        return types.SimpleNamespace(models=self.loaded)

    def _ask(self, how, model, **more):
        self.asked.append((how, model, more))
        if model in self.fails:
            raise self.fails[model]

    def generate(self, model, **more):
        self._ask("generate", model, **more)

    def embed(self, model, **more):
        self._ask("embed", model, **more)


FOR_GOOD = timedelta(days=292 * 365)


class TestLettingGo(unittest.TestCase):
    """Plan 26, E1: what he pins is pinned while he runs."""

    def setUp(self):
        import fritz_utils
        import prewarm
        self.prewarm = prewarm
        for name, value in (("THINKING_OLLAMA_MODEL", "gemma4-fritz"), ("FAST_OLLAMA_MODEL", "llama3.2:3b"), ("VISION_MODEL", "llava"),
                            ("EMBEDDING_MODEL", "mxbai-embed-large"), ("OLLAMA_KEEP_ALIVE", -1)):
            p = patch.object(fritz_utils, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_his_pinned_ones_are_kept_five_minutes_more(self):
        ollama = _Ollama(("gemma4-fritz:latest", FOR_GOOD), ("llama3.2:3b", FOR_GOOD), ("mxbai-embed-large:latest", FOR_GOOD))
        with self.assertLogs(self.prewarm.logger, "INFO") as said:
            self.assertEqual(self.prewarm.let_go(ollama), ["gemma4-fritz", "llama3.2:3b", "mxbai-embed-large"])
        # No prompt and nothing to embed: neither asks anything of a model.
        self.assertEqual(ollama.asked, [("generate", "gemma4-fritz:latest", {"keep_alive": "5m"}), ("generate", "llama3.2:3b", {"keep_alive": "5m"}),
                                        ("embed", "mxbai-embed-large:latest", {"input": "", "keep_alive": "5m"})])
        self.assertIn("lets go of gemma4-fritz, llama3.2:3b, mxbai-embed-large in 5m", said.output[0])

    def test_what_is_not_his_or_not_pinned_is_left_alone(self):
        ollama = _Ollama(("somebody-elses:latest", FOR_GOOD), ("gemma4-fritz:other", FOR_GOOD), ("gemma4-fritz:latest", timedelta(minutes=30)),
                         ("llava:latest", None), ("mxbai-embed-large:latest", timedelta(days=364)))
        with self.assertNoLogs(self.prewarm.logger, "INFO"):
            self.assertEqual(self.prewarm.let_go(ollama), [])
        self.assertEqual(ollama.asked, [])

    def test_where_he_pins_none_ollama_is_not_asked(self):
        import fritz_utils
        for kept in ("5m", 300, 0, "1h"):
            with self.subTest(kept=kept), patch.object(fritz_utils, "OLLAMA_KEEP_ALIVE", kept):
                ollama = MagicMock()
                self.assertEqual(self.prewarm.let_go(ollama), [])
                self.assertEqual(ollama.mock_calls, [])

    def test_a_length_below_nothing_pins_too(self):
        import fritz_utils
        with patch.object(fritz_utils, "OLLAMA_KEEP_ALIVE", "-1m"):
            self.assertEqual(self.prewarm.let_go(_Ollama(("llava:latest", FOR_GOOD))), ["llava"])

    def test_no_ollama_holds_nothing_up(self):
        with self.assertLogs(self.prewarm.logger, "INFO") as said:
            self.assertEqual(self.prewarm.let_go(_Ollama(fails={"ps": ConnectionError("http://a-secret-host")})), [])
        self.assertIn("ConnectionError", said.output[0])
        self.assertNotIn("secret", said.output[0])

    def test_one_that_fails_leaves_none_of_the_others_pinned(self):
        """As one that is still loading does: it answers once it is loaded."""
        ollama = _Ollama(("gemma4-fritz:latest", FOR_GOOD), ("llava:latest", FOR_GOOD), ("mxbai-embed-large:latest", FOR_GOOD),
                         fails={"gemma4-fritz:latest": TimeoutError("http://a-secret-host")})
        with self.assertLogs(self.prewarm.logger, "INFO") as said:
            self.assertEqual(self.prewarm.let_go(ollama), ["llava", "mxbai-embed-large"])
        self.assertIn("let go of gemma4-fritz (TimeoutError)", said.output[0])
        self.assertIn("lets go of llava, mxbai-embed-large in 5m", said.output[1])
        self.assertNotIn("secret", "".join(said.output))

    def test_it_stops_asking_a_slow_one(self):
        ollama = _Ollama(("gemma4-fritz:latest", FOR_GOOD), ("llama3.2:3b", FOR_GOOD), ("llava:latest", FOR_GOOD))
        with patch.object(self.prewarm.time, "monotonic", side_effect=[0, 1, 4.9, 5.1]):
            self.assertEqual(self.prewarm.let_go(ollama), ["gemma4-fritz", "llama3.2:3b"])
        # And all of it fits in the ten seconds the desktop app gives him.
        self.assertLess(self.prewarm.LET_GO_ALL_S + self.prewarm.LET_GO_EACH_S, 8)

    def test_the_ollama_it_asks_is_his_with_a_short_wait(self):
        import fritz_utils
        import ollama
        with patch.object(fritz_utils, "OLLAMA_HOST", "http://127.0.0.1:9"), patch.object(ollama, "Client") as made:
            made.return_value = _Ollama(("llava", FOR_GOOD))
            self.assertEqual(self.prewarm.let_go(), ["llava"])
        made.assert_called_once_with(host="http://127.0.0.1:9", timeout=2.0)

    def test_it_comes_after_a_turn_that_was_under_way(self):
        """In a process of its own, as it is what Python does as it ends."""
        code = ("import time, prewarm\n"
                "from concurrent.futures import ThreadPoolExecutor\n"
                "prewarm.let_go = lambda: print('let go', flush=True)\n"
                "prewarm.let_go_at_the_end()\n"
                "ThreadPoolExecutor().submit(lambda: (time.sleep(0.5), print('the turn is done', flush=True)))\n"
                "raise SystemExit(3)\n")
        ran = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual((ran.returncode, ran.stdout.split("\n")), (3, ["the turn is done", "let go", ""]), ran.stderr)

    def test_discords_brain_has_it_too(self):
        """Its last block runs only as a script. Before he pins any (the
        warm-up), and only for a brain that holds the store and its port: one
        that can't start has pinned none, and would let go of another's."""
        source = (REPO / "main_discord.py").read_text(encoding="utf-8")
        source = source[source.index("if __name__ == '__main__':"):]
        steps = [source.index(step) for step in ("brain_lock.hold(", "    stop_when_told(stopping)", "    start_metrics_server()",
                                                 "    let_go_at_the_end()", "    start_what_needs_no_discord()", "run_discord(DISCORD_BOT_TOKEN")]
        self.assertEqual(steps, sorted(steps))


if __name__ == "__main__":
    unittest.main()
