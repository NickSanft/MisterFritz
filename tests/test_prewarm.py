"""
Tests for the Ollama pre-warm helper (Phase 12).

We mock the `ollama` module so the tests don't require a live Ollama
instance — what we care about is that prewarm_models passes the right
arguments and silently swallows failures.
"""
import json
import pathlib
import subprocess
import sys
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import httpx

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
    fake.ps = MagicMock(return_value=types.SimpleNamespace(models=[]))
    fake.Client = MagicMock(return_value=fake)
    sys.modules["ollama"] = fake
    return fake


def _wait_for(thread, timeout: float = 2.0) -> None:
    """Until his models are loaded, and no longer: it goes on looking where
    they are pinned, as a developer's .env may have it."""
    until = time.monotonic() + timeout
    while thread.loading() and time.monotonic() < until:
        time.sleep(0.002)
    sys.modules["prewarm"]._ending.set()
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

    def _reading(self, read_prompt, fails=None) -> list:
        """What is asked of whom, in order, where he has a prompt to read."""
        did = []
        self.fake.chat.side_effect = fails or (lambda **k: did.append((k["model"], k["messages"][0]["content"])))
        self.fake.generate.side_effect = fails or (lambda **k: did.append(("loaded", k)))
        self.fake.embed.side_effect = lambda **k: did.append(k["model"])
        _wait_for(self.prewarm.prewarm_models(chat_models=("llava", "gemma4-fritz"), embedding_models=("mxbai-embed-large",),
                                              read_prompt=lambda: read_prompt(did)))
        return did

    def test_his_own_prompt_is_read_in_place_of_the_long_one(self):
        """Last of all, as it may wait for his tools to load. The model is
        asked nothing before it: one word had Ollama copy what it had read
        off the graphics card, and nine times it crashed over that."""
        did = self._reading(lambda did: did.append("his prompt"))
        self.assertEqual(did, [("llava", "."), self.ONLY_LOADED, "mxbai-embed-large", "his prompt"])

    # With a prompt, or anything else to go by, Ollama would have it answer.
    ONLY_LOADED = ("loaded", {"model": "gemma4-fritz", "keep_alive": "5m"})

    def test_where_it_can_t_be_read_the_long_one_is(self):
        def fails(did):
            raise RuntimeError("no tools")
        with self.assertLogs(self.prewarm.logger, "INFO") as logs:
            did = self._reading(fails)
        self.assertEqual(did, [("llava", "."), self.ONLY_LOADED, "mxbai-embed-large", ("gemma4-fritz", self.prewarm.WARM_CHAT)])
        self.assertTrue(any("His prompt could not be read ahead (RuntimeError)" in line for line in logs.output))

    def test_a_model_that_would_not_load_is_asked_no_more(self):
        def missing(**k):
            raise RuntimeError("ollama down")
        self.assertEqual(self._reading(lambda did: did.append("his prompt"), fails=missing), ["mxbai-embed-large"])

    def test_one_loaded_for_his_prompt_is_minded_as_any_other(self):
        """What it was loaded for, that it isn't there, and a crash as it
        loads, after which it is loaded once more."""
        import fritz_utils
        import ollama_recovery
        read = MagicMock()

        def warmed():
            self.prewarm._ending.clear()        # which _wait_for sets
            _wait_for(self.prewarm.prewarm_models(chat_models=("mine",), read_prompt=read))

        self._loaded_for(mine=4096)
        with patch.object(fritz_utils, "MODEL_CONTEXT", 32768), self.assertLogs("prewarm", "WARNING") as said:
            warmed()
        self.assertIn("mine was loaded for 4,096 tokens", said.output[0])
        read.assert_called_once_with()

        class Missing(Exception):
            status_code = 404
        read.reset_mock()
        self.fake.generate.side_effect = Missing("model 'mine' not found")
        with self.assertLogs("prewarm", "WARNING") as said:
            warmed()
        self.assertIn("Ollama has no model 'mine': make it", said.output[0])
        read.assert_not_called()

        self.fake.generate.reset_mock()
        self.fake.generate.side_effect = [ollama_recovery.ollama.ResponseError(ollama_recovery.RUNNER_CRASH, 500), None]
        with patch.object(ollama_recovery, "make_room", return_value=[]), self.assertLogs("ollama_recovery", "WARNING"):
            warmed()
        self.assertEqual(self.fake.generate.call_count, 2)
        read.assert_called_once_with()
        self.fake.chat.assert_not_called()

    def test_a_crash_over_his_prompt_leaves_nothing_unloaded(self):
        """It is asked again (RecoveringChatOllama), but the crash has the
        embedder unloaded, and nothing else loads that before it is needed.
        Without one it isn't asked again: on a small card it would put out the
        model that has just read his prompt."""
        from observability import METRICS

        def crashes(did):
            METRICS.increment("ollama_runner_crash")
            did.append("his prompt")

        def fails_too(did):
            crashes(did)
            raise RuntimeError("no tools")
        begun = [("llava", "."), self.ONLY_LOADED, "mxbai-embed-large", "his prompt"]
        self.assertEqual(self._reading(crashes), [*begun, "mxbai-embed-large"])
        self.prewarm._ending.clear()        # which _wait_for sets
        self.assertEqual(self._reading(fails_too), [*begun, ("gemma4-fritz", self.prewarm.WARM_CHAT), "mxbai-embed-large"])

    def test_nor_is_one_that_isnt_there_asked_twice(self):
        from observability import METRICS

        class Missing(Exception):
            status_code = 404
        self.fake.embed.side_effect = Missing("model 'finder' not found")
        with self.assertLogs("prewarm", "WARNING") as said:
            _wait_for(self.prewarm.prewarm_models(chat_models=("mine",), embedding_models=("finder",),
                                                  read_prompt=lambda: METRICS.increment("ollama_runner_crash")))
        self.assertEqual(len(said.output), 1)
        self.fake.embed.assert_called_once()

    def test_kept_for_no_time_it_is_not_said_to_be_loaded(self):
        """OLLAMA_KEEP_ALIVE=0: to Ollama that call is an unload."""
        for did, said in (("unload", 0), ("load", 1)):
            with self.subTest(did), self.assertLogs("prewarm", "INFO") as log:
                self.prewarm.logger.info("so that there is a line")
                self.fake.generate.return_value = types.SimpleNamespace(done_reason=did)
                self.assertIsNone(self.prewarm._prewarm_one(self.fake, "mine", 0, None))
            self.assertEqual(sum("Pre-warmed" in line for line in log.output), said)

    def test_what_loads_a_model_asks_it_nothing(self):
        """As it goes to Ollama, whose rule is: no prompt, and it is only
        loaded."""
        import ollama_recovery
        sent = {}

        def answers(request):
            sent[request.url.path] = json.loads(request.content)
            return httpx.Response(200, json={"model": "mine", "response": "", "done": True, "done_reason": "load"})
        client = ollama_recovery.ollama.Client(host="http://127.0.0.1:9", transport=httpx.MockTransport(answers))
        self.assertIsNone(self.prewarm._prewarm_one(client, "mine", -1, None))
        self.assertEqual(list(sent), ["/api/generate"])
        self.assertEqual({k: v for k, v in sent["/api/generate"].items() if v not in (None, "", False)},
                         {"model": "mine", "keep_alive": -1})

    def _loaded_for(self, **contexts):
        self.fake.ps.return_value = types.SimpleNamespace(models=[
            types.SimpleNamespace(model=name.replace("_", "-") + ":latest", context_length=holds)
            for name, holds in contexts.items()])

    def test_a_model_loaded_for_too_little_is_said(self):
        """One pulled by hand has no num_ctx: Ollama gave it 4,096 tokens, and
        nothing anywhere said why he forgot every question."""
        import fritz_utils
        # What is quick has small jobs, which fit: "he forgets" isn't so of it.
        self._loaded_for(mine=4096, quick=4096, mxbai_embed_large=512)
        with patch.object(fritz_utils, "MODEL_CONTEXT", 32768), self.assertLogs("prewarm", "WARNING") as log:
            _wait_for(self.prewarm.prewarm_models(chat_models=("quick", "mine"), embedding_models=("mxbai-embed-large",)))
        self.assertEqual(len(log.output), 1)
        for part in ("mine was loaded for 4,096 tokens", "counts on 32,768", "num_ctx"):
            self.assertIn(part, log.output[0])
        self.assertEqual(self.prewarm.small, {"mine": 4096})

    def test_what_he_was_told_it_holds_is_enough(self):
        import fritz_utils
        for counts_on, holds in ((8192, 8192), (0, 4096), (32768, None), (32768, 0), (32768, 131072)):
            with self.subTest(counts_on=counts_on, holds=holds), patch.object(fritz_utils, "MODEL_CONTEXT", counts_on), \
                    patch.dict(self.prewarm.small, {"mine": 4096}), self.assertNoLogs("prewarm", "WARNING"):
                self._loaded_for(mine=holds)
                _wait_for(self.prewarm.prewarm_models(chat_models=("mine",)))
                self.prewarm._ending.clear()
                self.assertEqual(self.prewarm.small, {}, "and once it is right, no longer")

    def test_an_ollama_that_wont_say_is_no_failure(self):
        looks = []

        def ps():
            looks.append(1)
            if len(looks) > 1:
                raise ConnectionError("refused")
            return types.SimpleNamespace(models=[])
        self.fake.ps.side_effect = ps
        with self.assertNoLogs("prewarm", "WARNING"):
            _wait_for(self.prewarm.prewarm_models(chat_models=("mine",)))
        self.fake.chat.assert_called_once()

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


class _ComesAndGoes:
    """An Ollama that is quit, updated and started: `there` or not, what it
    has `loaded`, and what it `did`. `quits`: how many times it goes away over
    a model it is asked to load, for two looks or none."""

    def __init__(self, fake, there=True):
        self.there, self.loaded, self.did = there, [], []
        self.quits, self.back_at_once, self.looks, self.back_after = {}, False, 0, None
        fake.ps.side_effect = self.ps
        fake.chat.side_effect = fake.generate.side_effect = lambda **k: self.load(k["model"])
        fake.embed.side_effect = lambda **k: self.load(k["model"])

    def quit(self, back_after=None):
        self.there, self.loaded, self.back_after = False, [], back_after

    def ps(self):
        self.looks += 1
        if not self.there and self.back_after is not None:
            self.back_after -= 1
            if self.back_after < 0:
                self.there, self.back_after = True, None
        if not self.there:
            raise ConnectionError("refused")
        return types.SimpleNamespace(models=[types.SimpleNamespace(model=f"{m}:latest") for m in self.loaded])

    def load(self, model):
        if not self.there:
            raise ConnectionError("refused")
        self.did.append(model)
        if self.quits.get(model):
            self.quits[model] -= 1
            self.quit(back_after=2)
            self.there = self.back_at_once
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        self.loaded.append(model)


class TestAnOllamaThatIsAway(unittest.TestCase):
    """It was updating itself as he started, on 25 December 2026: his one
    try failed without a word, and his models stayed unloaded for good."""

    HIS = ["gemma4-fritz", "mxbai-embed-large", "his prompt"]

    def setUp(self):
        real = sys.modules.get("ollama")
        fake = _install_fake_ollama()
        self.addCleanup(lambda: sys.modules.__setitem__("ollama", real) if real else sys.modules.pop("ollama", None))
        import importlib
        import prewarm
        importlib.reload(prewarm)
        self.prewarm, self.ollama = prewarm, _ComesAndGoes(fake)
        self.addCleanup(prewarm._ending.set)
        for name in ("AWAY_LOOK_S", "LOOK_S"):
            p = patch.object(prewarm, name, 0.002)
            p.start()
            self.addCleanup(p.stop)

    def start(self, keep_alive=-1, read_prompt=None, chat_models=("gemma4-fritz",)):
        return self.prewarm.prewarm_models(
            chat_models=chat_models, embedding_models=("mxbai-embed-large",), keep_alive=keep_alive,
            read_prompt=read_prompt or (lambda: self.ollama.load("his prompt")))

    def until(self, true):
        end = time.monotonic() + 5
        while not true():
            self.assertLess(time.monotonic(), end, "it never came")
            time.sleep(0.001)

    def looks(self, more=5):
        """Until he has looked some more."""
        seen = self.ollama.looks
        self.until(lambda: self.ollama.looks >= seen + more)

    def test_it_is_waited_for(self):
        self.ollama.there = False
        with self.assertLogs(self.prewarm.logger, "INFO") as said:
            t = self.start()
            self.looks()
            self.assertTrue(t.loading(), "they are still to come")
            self.assertEqual(self.ollama.did, [])
            self.ollama.there = True
            self.until(lambda: not t.loading())
        self.assertEqual(self.ollama.did, self.HIS)
        self.assertEqual(sum("can't be reached" in line for line in said.output), 1, "said once")

    def test_waited_for_where_they_arent_pinned_too_and_then_no_more(self):
        self.ollama.there = False
        for kept in ("5m", 0, 300):
            with self.subTest(kept):
                self.ollama.did.clear()
                self.ollama.quit(back_after=3)
                t = self.start(keep_alive=kept)
                t.join(5)
                self.assertFalse(t.is_alive(), "nothing is looked for any longer")
                self.assertFalse(t.loading())
                self.assertEqual(self.ollama.did, self.HIS)

    def test_gone_as_he_loads_them_he_begins_again(self):
        """Whichever of them it was at, and though it is there again before
        he has looked."""
        for at, thing, at_once in ((at, thing, at_once) for at, thing in enumerate(self.HIS) for at_once in (False, True)):
            with self.subTest(thing, at_once=at_once):
                self.ollama.did.clear()
                self.ollama.quits, self.ollama.back_at_once = {thing: 1}, at_once
                t = self.start(keep_alive="5m")
                t.join(5)
                self.assertFalse(t.is_alive())
                self.assertEqual(self.ollama.did, self.HIS[:at + 1] + self.HIS)

    def test_an_error_as_it_stops_is_its_going_too(self):
        """It answers what it was asked, and is gone."""
        class Stopping(Exception):
            status_code = 500

        def read():
            self.ollama.did.append("his prompt")
            if len(self.ollama.did) == 3:
                sys.modules["ollama"].chat.side_effect = stops
                raise Stopping("shutting down")

        def stops(**_):
            sys.modules["ollama"].chat.side_effect = lambda **k: self.ollama.load(k["model"])
            self.ollama.quit(back_after=2)
            raise Stopping("shutting down")
        t = self.start(keep_alive="5m", read_prompt=read)
        t.join(5)
        self.assertEqual(self.ollama.did, self.HIS * 2)

    def test_gone_at_the_very_last(self):
        """His prompt can't be read, and the long text finds nobody there."""
        def read():
            self.ollama.did.append("his prompt")
            if len(self.ollama.did) == 3:
                self.ollama.quits, self.ollama.back_at_once = {"gemma4-fritz": 1}, True
                raise RuntimeError("its runner was killed first")
        t = self.start(keep_alive="5m", read_prompt=read)
        t.join(5)
        self.assertEqual(self.ollama.did, [*self.HIS, "gemma4-fritz", *self.HIS])

    def test_one_that_is_gone_without_a_word_is_given_up(self):
        """On another PC, say: nothing closes the connection. The ollama
        module's own functions would wait for good."""
        t = self.start(keep_alive="5m")
        t.join(5)
        looks, loads = (c.kwargs["timeout"] for c in sys.modules["ollama"].Client.call_args_list)
        self.assertEqual(looks, self.prewarm.LOOK_TIMEOUT_S)
        self.assertEqual((loads.read, loads.connect), (self.prewarm.LOAD_TIMEOUT_S, self.prewarm.LOOK_TIMEOUT_S))
        # And asked again, whether or not it is there by then.
        def silence(**k):
            sys.modules["ollama"].chat.side_effect = lambda **k: self.ollama.load(k["model"])
            self.ollama.quit(back_after=2)
            self.ollama.there = there
            raise httpx.ReadTimeout("no answer")
        for there in (False, True):
            with self.subTest(there=there):
                self.ollama.did.clear()
                sys.modules["ollama"].chat.side_effect = silence
                t = self.start(keep_alive="5m")
                t.join(5)
                self.assertEqual(self.ollama.did, self.HIS)

    def test_pinned_ones_are_loaded_again_once_it_is_back(self):
        t = self.start()
        self.until(lambda: not t.loading())
        self.assertEqual(self.ollama.did, self.HIS)
        # More often than TRIES, as each goes well in the end.
        for _ in range(self.prewarm.TRIES + 1):
            self.ollama.did.clear()
            self.looks()
            self.assertEqual(self.ollama.did, [], "not before")
            self.ollama.quit()
            self.until(t.loading)
            self.ollama.quits = {"gemma4-fritz": 1}
            self.ollama.there = True
            self.until(lambda: not t.loading())
            self.assertEqual(self.ollama.did, ["gemma4-fritz", *self.HIS])

    def test_what_is_still_loaded_is_not_loaded_again(self):
        """It was only slow to answer, or somebody's message came first."""
        t = self.start()
        self.until(lambda: not t.loading())
        self.ollama.did.clear()
        self.ollama.there = False
        self.until(t.loading)
        self.ollama.there = True
        self.until(lambda: not t.loading())
        self.assertEqual(self.ollama.did, [])

    def test_named_with_its_tag_it_is_still_the_same(self):
        t = self.start(chat_models=("gemma4-fritz:latest",))
        self.until(lambda: not t.loading())
        self.ollama.loaded = ["gemma4-fritz"]           # as Ollama names it: with ":latest"
        self.ollama.did.clear()
        self.ollama.there = False
        self.until(t.loading)
        self.ollama.there = True
        self.until(lambda: not t.loading())
        self.assertEqual(self.ollama.did, [])

    def test_unloaded_by_somebody_it_stays_so(self):
        """`ollama stop`, for the card's sake: Ollama was there all along."""
        t = self.start()
        self.until(lambda: not t.loading())
        self.ollama.did.clear()
        self.ollama.loaded.clear()
        self.looks()
        self.assertEqual((self.ollama.did, t.loading()), ([], False))

    def test_one_that_never_lives_through_it_is_left_alone(self):
        self.ollama.quits = {"gemma4-fritz": 99}
        with self.assertLogs(self.prewarm.logger, "WARNING") as said:
            t = self.start()
            t.join(5)
        self.assertFalse(t.is_alive())
        self.assertFalse(t.loading(), "nobody is told that they are coming")
        self.assertEqual(self.ollama.did, ["gemma4-fritz"] * self.prewarm.TRIES)
        self.assertEqual(len(said.output), 1)

    def test_any_other_failure_is_not_tried_again(self):
        def fails():
            self.ollama.did.append("his prompt")
            raise httpx.ReadTimeout("slow")
        t = self.start(keep_alive="5m", read_prompt=fails)
        t.join(5)
        self.assertEqual(self.ollama.did, [*self.HIS, "gemma4-fritz"])

    def test_nothing_is_begun_once_he_ends(self):
        self.ollama.there = False
        t = self.start()
        self.looks()
        with patch.object(self.prewarm, "let_go") as let_go:
            self.prewarm._at_the_end()
        let_go.assert_called_once_with()
        t.join(5)
        self.assertFalse(t.is_alive())

    def test_nor_gone_on_with(self):
        """What is being loaded as he ends is; none after it would be let go of."""
        for at, thing in enumerate(self.HIS):
            with self.subTest(thing):
                self.prewarm._ending.clear()
                self.ollama.did.clear()

                def load(model, thing=thing):
                    self.ollama.did.append(model)
                    if model == thing:
                        self.prewarm._ending.set()
                with patch.object(self.ollama, "load", load), self.assertNoLogs(self.prewarm.logger, "WARNING"):
                    t = self.start()
                    t.join(5)
                self.assertFalse(t.is_alive())
                self.assertEqual(self.ollama.did, self.HIS[:at + 1])

    def test_what_ollamas_own_client_raises(self):
        """Of one that isn't there, and of one that goes as it is asked."""
        import socket
        import ollama_recovery
        client = ollama_recovery.ollama.Client
        with socket.create_server(("127.0.0.1", 0)) as server:
            host = f"http://127.0.0.1:{server.getsockname()[1]}"

            def hang_up():
                connection, _ = server.accept()
                connection.recv(1)
                connection.close()
            threading.Thread(target=hang_up, daemon=True).start()
            with self.assertRaises(Exception) as gone:
                client(host=host, timeout=5).chat(model="any", messages=[])
        with self.assertRaises(Exception) as away:
            client(host=host, timeout=5).chat(model="any", messages=[])
        for raised in (gone.exception, away.exception, ollama_recovery.OllamaAway("refused")):
            self.assertTrue(self.prewarm._is_away(raised), repr(raised))
        for raised in (None, httpx.ReadTimeout("slow"), ollama_recovery.ollama.ResponseError("crash", 500), RuntimeError("no tools")):
            self.assertFalse(self.prewarm._is_away(raised), repr(raised))

    def test_which_ollama_and_what_counts_as_an_answer(self):
        import fritz_utils
        fake = sys.modules["ollama"]
        with patch.object(fritz_utils, "OLLAMA_HOST", "http://box.test:1"):
            t = self.start(keep_alive="5m")
            t.join(5)
        self.assertEqual([c.kwargs["host"] for c in fake.Client.call_args_list], ["http://box.test:1"] * 2)
        for code, there in ((404, True), (401, True), (500, False), (502, False), (530, False)):
            error = RuntimeError("?")
            error.status_code = code
            fake.ps.side_effect = error
            self.assertEqual(t._loaded() is not None, there, code)

    def test_how_often_he_looks(self):
        """Seldom, once they are loaded; and he is soon there when it is."""
        import importlib
        looks = importlib.reload(self.prewarm)
        waits = []
        with patch.object(looks, "_ending", MagicMock(is_set=lambda: False, wait=lambda s: waits.append(s) or len(waits) == 4)):
            self.ollama.quit(back_after=2)
            t = self.start()
            t.join(5)
        self.assertEqual(waits, [looks.AWAY_LOOK_S] * 2 + [looks.LOOK_S] * 2)
        self.assertLessEqual(looks.AWAY_LOOK_S, 15)
        self.assertGreaterEqual(looks.LOOK_S, 30)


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
            self._warmed(**self._with_llava(), read_prompt=read)
        self.assertEqual([c.kwargs["model"] for c in self.fake.generate.call_args_list], ["gpt-oss"])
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

    # As it loads; and one that was loaded already, for the brain before
    # him: seen on 2026-12-26, and he started without his model.
    CRASHES = ("llama-server process has terminated: exit status 0xc0000409",
               "model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, "
               "check ollama server logs for details: CUDA error: out of memory")

    def test_a_runner_crash_is_recovered(self):
        import ollama_recovery
        for said in self.CRASHES:
            with self.subTest(said=said[:20]):
                self.prewarm._ending.clear()        # which _wait_for sets
                self.fake.chat.reset_mock()
                self.fake.chat.side_effect = [ollama_recovery.ollama.ResponseError(said, 500), None]
                with patch.object(ollama_recovery, "make_room", return_value=["llava:latest"]) as room, \
                        self.assertLogs("ollama_recovery", "WARNING"), self.assertNoLogs(self.prewarm.logger, "WARNING"):
                    self.assertEqual(self._warmed(chat_models=("gpt-oss",), keep_alive="5m"),
                                     ["gpt-oss", "gpt-oss"])
                room.assert_called_once()

    def test_an_embedder_that_isnt_there_is_said_too(self):
        class Missing(Exception):
            status_code = 404
        self.fake.embed.side_effect = Missing("model 'finder' not found")
        with self.assertLogs(self.prewarm.logger, "WARNING") as said:
            self._warmed(chat_models=("one",), embedding_models=("finder",), keep_alive="5m")
        self.assertEqual(len(said.output), 1)
        self.assertIn("Ollama has no model 'finder': make it", said.output[0])
        self.assertIn("EMBEDDING_MODEL", said.output[0])

    def test_one_that_could_not_be_loaded_is_said(self):
        """His first message loads it, or fails: his log says beforehand
        what Ollama had to say. The others are warmed all the same."""
        import ollama_recovery
        failed = ollama_recovery.ollama.ResponseError(self.CRASHES[1], 500)
        self.fake.chat.side_effect = [failed, failed, None]
        self.fake.embed.side_effect = failed
        with patch.object(ollama_recovery, "make_room", return_value=[]), self.assertLogs("ollama_recovery", "WARNING"), \
                self.assertLogs(self.prewarm.logger, "WARNING") as said:
            self.assertEqual(self._warmed(chat_models=("one", "two"), embedding_models=("finder",), keep_alive="5m"),
                             ["one", "one", "two"])
        self.assertEqual(len(said.output), 2)
        for model, line in zip(("one", "finder"), said.output):
            self.assertIn(f"could not load {model} ahead (", line)
            self.assertIn("CUDA error: out of memory", line)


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
