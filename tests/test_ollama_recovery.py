"""Recovering when Ollama's runner crashes (ollama_recovery).

No Ollama is needed: the crash is Ollama's own ResponseError, raised by fakes
standing in for the client, and the model list is a fake `ps()`; or it is a
small server's here, for Ollama's own client.
"""
import asyncio
import http.server
import json
import re
import socket
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import ollama
from langchain_core.messages import HumanMessage

import ollama_recovery
from bot_adapters import why_not
from ollama_recovery import (
    CannotThink,
    ModelMissing,
    OllamaAway,
    RecoveringChatOllama,
    call_with_recovery,
    is_runner_crash,
    is_unread_tool_call,
    make_room,
    without_the_call,
)

CRASH_TEXT = (
    "llama-server process has terminated: exit status 0xc0000409: The system "
    "detected an overrun of a stack-based buffer in this application. CUDA error"
)


# Of one that was loaded already, as Ollama 0.40.26 said it on 2026-12-26 at a
# restart of the brain's: before it answered, and once it had begun to.
STOPPED = ("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, "
           "check ollama server logs for details")
STOPPED_TEXT = STOPPED + ": CUDA error: out of memory"
RUNNING_TEXT = "an error was encountered while running the model: CUDA error: out of memory"
# To a request that waited for that runner: its process gone, or not yet and
# nobody at its port, on Windows and elsewhere.
GONE_TEXTS = (
    "llama-server process no longer running: 0xc0000409 CUDA error",
    'health resp: Get "http://127.0.0.1:61933/health": dial tcp 127.0.0.1:61933: connectex: No connection could be made '
    "because the target machine actively refused it.",
    "connection refused",
)


def crash(text: str = CRASH_TEXT) -> ollama.ResponseError:
    """What Ollama returned for the crash, as the client raises it."""
    return ollama.ResponseError(json.dumps({"error": text}), 500)


def ps(*names):
    return types.SimpleNamespace(models=[types.SimpleNamespace(model=n) for n in names])


class FakeOllama:
    """`ps()` lists what is loaded; `generate(keep_alive=0)` unloads it."""

    def __init__(self, *loaded):
        self.loaded = list(loaded)
        self.unloaded = []

    def ps(self):
        return ps(*self.loaded)

    def generate(self, model, keep_alive):
        assert keep_alive == 0
        self.unloaded.append(model)
        self.loaded.remove(model)


class TheCrashIsRecognised(unittest.TestCase):
    def test_the_runner_crash_is_one(self):
        for text in (CRASH_TEXT, STOPPED, STOPPED_TEXT, RUNNING_TEXT, *GONE_TEXTS):
            self.assertTrue(is_runner_crash(crash(text)), text)

    def test_other_errors_are_not(self):
        self.assertFalse(is_runner_crash(ollama.ResponseError("model 'x' not found", 404)))
        self.assertFalse(is_runner_crash(ollama.ResponseError(CRASH_TEXT, 400)), "not a 500")
        self.assertFalse(is_runner_crash(ollama.ResponseError("out of memory", 500)))
        # Broken off among the words, which comes as a line of the answer.
        self.assertFalse(is_runner_crash(ollama.ResponseError(RUNNING_TEXT)))
        self.assertFalse(is_runner_crash(RuntimeError(CRASH_TEXT)), "not Ollama's error")

    def test_a_model_that_cannot_load_is_not(self):
        # It fails every time: unloading the others and asking again only
        # makes them load again, for a second failure.
        self.assertFalse(is_runner_crash(ollama.ResponseError(
            "llama-server process has terminated: exit status 1: "
            "error loading model: unknown model architecture: 'x'", 500)))


class OneLoadedBesideAFullCard(unittest.TestCase):
    def test_it_is_unloaded_and_no_other(self):
        """Ollama's ps gives how much of each is on the card."""
        def model(name, size, on_card):
            return types.SimpleNamespace(model=name, size=size, size_vram=on_card)

        client = MagicMock()
        client.ps.return_value.models = [model("whole", 10, 10), model("half", 10, 4), model("beside", 10, 0),
                                         model("beside too", 10, None)]
        self.assertEqual(ollama_recovery.unload_the_split(client), ["half", "beside", "beside too"])
        self.assertEqual([c.kwargs for c in client.generate.call_args_list],
                         [{"model": name, "keep_alive": 0} for name in ("half", "beside", "beside too")])


class TheRecoveryClient(unittest.TestCase):
    def test_its_requests_have_a_timeout(self):
        # The brain's other direct calls have none; recovery must not hold a
        # turn longer than it saves.
        with patch.object(ollama_recovery.ollama, "Client") as client:
            ollama_recovery._client()
        self.assertEqual(client.call_args.kwargs["timeout"], ollama_recovery.REQUEST_TIMEOUT_S)
        self.assertLessEqual(ollama_recovery.REQUEST_TIMEOUT_S, 30)


class MakingRoom(unittest.TestCase):
    def test_every_other_model_is_unloaded(self):
        fake = FakeOllama("mxbai-embed-large:latest", "gpt-oss:latest", "llava:latest")
        self.assertEqual(make_room("gpt-oss", fake, wait_s=1),
                         ["mxbai-embed-large:latest", "llava:latest"])
        self.assertEqual(fake.loaded, ["gpt-oss:latest"])

    def test_the_tag_is_the_same_model(self):
        for asked, loaded in (("gpt-oss", "gpt-oss:latest"), ("gpt-oss:latest", "gpt-oss"),
                              ("gpt-oss:20b", "gpt-oss:20b")):
            fake = FakeOllama(loaded, "llava:latest")
            make_room(asked, fake, wait_s=1)
            self.assertEqual(fake.loaded, [loaded], asked)

    def test_another_tag_is_another_model(self):
        fake = FakeOllama("gpt-oss:20b")
        make_room("gpt-oss", fake, wait_s=1)
        self.assertEqual(fake.unloaded, ["gpt-oss:20b"])

    def test_it_waits_for_them_to_go(self):
        # Ollama unloads in the background: ps() still lists the model a while.
        fake = FakeOllama("llava:latest", "gpt-oss:latest")
        fake.generate = lambda model, keep_alive: None  # asked, not yet gone
        polls = []

        def ps_():
            polls.append(1)
            if len(polls) >= 3:
                fake.loaded = ["gpt-oss:latest"]
            return ps(*fake.loaded)

        fake.ps = ps_
        with patch.object(ollama_recovery.time, "sleep"):
            make_room("gpt-oss", fake, wait_s=5)
        self.assertGreaterEqual(len(polls), 3)

    def test_an_unload_that_fails_is_not_fatal(self):
        fake = FakeOllama("llava:latest", "mxbai-embed-large:latest")
        fake.generate = MagicMock(side_effect=[ConnectionError("gone"), None])
        with self.assertLogs("ollama_recovery", "WARNING"):
            make_room("gpt-oss", fake, wait_s=0)
        self.assertEqual(fake.generate.call_count, 2, "the second is still unloaded")


class CallWithRecovery(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOllama("llava:latest", "gpt-oss:latest")
        p = patch.object(ollama_recovery, "_client", return_value=self.fake)
        p.start()
        self.addCleanup(p.stop)

    def test_a_crash_is_asked_again_alone(self):
        calls = []

        def chat(**kw):
            calls.append(list(self.fake.loaded))
            if len(calls) == 1:
                raise crash()
            return "reply"

        with self.assertLogs("ollama_recovery", "WARNING") as logs:
            self.assertEqual(call_with_recovery("gpt-oss", chat, model="gpt-oss"), "reply")
        self.assertEqual(calls, [["llava:latest", "gpt-oss:latest"], ["gpt-oss:latest"]])
        self.assertIn("crashed as it loaded", logs.output[0])
        self.assertIn("llava:latest", logs.output[0])

    def test_one_that_was_loaded_already_too(self):
        """And the log has what Ollama had to say, not only where it says
        to look for it."""
        for text in (STOPPED_TEXT, RUNNING_TEXT):
            with self.subTest(text=text[:20]):
                self.fake.loaded = ["llava:latest", "gemma4-fritz:latest"]
                chat = MagicMock(side_effect=[crash(text), "reply"])
                with self.assertLogs("ollama_recovery", "WARNING") as logs:
                    self.assertEqual(call_with_recovery("gemma4-fritz", chat), "reply")
                self.assertEqual(self.fake.loaded, ["gemma4-fritz:latest"])
                self.assertIn("gemma4-fritz crashed as it was asked", logs.output[0])
                self.assertIn("CUDA error: out of memory", logs.output[0])

    def test_the_others_stay_where_it_was_not_for_memory(self):
        for text in (STOPPED, *GONE_TEXTS):
            with self.subTest(text=text[:20]):
                chat = MagicMock(side_effect=[crash(text), "reply"])
                with self.assertLogs("ollama_recovery", "WARNING") as logs:
                    self.assertEqual(call_with_recovery("gemma4-fritz", chat), "reply")
                self.assertEqual(self.fake.unloaded, [])
                self.assertIn("Unloaded nothing and asking again.", logs.output[0])

    def test_once_only(self):
        chat = MagicMock(side_effect=[crash(), crash(), "never"])
        with self.assertLogs("ollama_recovery", "WARNING"), self.assertRaises(ollama.ResponseError):
            call_with_recovery("gpt-oss", chat)
        self.assertEqual(chat.call_count, 2)

    def test_other_errors_are_not_retried(self):
        chat = MagicMock(side_effect=ollama.ResponseError("model 'x' not found", 404))
        with self.assertRaises(ollama.ResponseError):
            call_with_recovery("x", chat)
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(self.fake.unloaded, [])

    def test_the_crash_is_counted(self):
        with patch.object(ollama_recovery.METRICS, "increment") as inc, \
                self.assertLogs("ollama_recovery", "WARNING"):
            call_with_recovery("gpt-oss", MagicMock(side_effect=[crash(), "ok"]))
        inc.assert_called_once_with("ollama_runner_crash")

    def test_a_retry_is_made_even_if_ollama_cannot_be_asked(self):
        self.fake.ps = MagicMock(side_effect=ConnectionError("down"))
        chat = MagicMock(side_effect=[crash(), "ok"])
        with self.assertLogs("ollama_recovery", "WARNING"):
            self.assertEqual(call_with_recovery("gpt-oss", chat), "ok")


def _chunk(text, done=False):
    return {"model": "gpt-oss", "created_at": "2026-11-12T00:00:00Z",
            "message": {"role": "assistant", "content": text}, "done": done,
            **({"done_reason": "stop"} if done else {})}


class OllamasOwnClient(unittest.TestCase):
    """The crash as it comes over the wire: a 500 of JSON before the first
    word, streamed or not; a line of the answer after it."""

    def setUp(self):
        test = self
        self.asked, self.replies = [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            def answer(self, status, *lines):
                body = "".join(json.dumps(line) + "\n" for line in lines).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.answer(200, {"models": [{"model": "gemma4-fritz:latest"}]})

            def do_POST(self):
                test.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.answer(*test.replies.pop(0))

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f"http://127.0.0.1:{server.server_port}"
        p = patch.object(ollama_recovery.fritz_utils, "OLLAMA_HOST", host)
        p.start()
        self.addCleanup(p.stop)
        self.llm = RecoveringChatOllama(model="gemma4-fritz", base_url=host)

    def test_before_the_first_word_he_asks_again(self):
        texts = (STOPPED_TEXT, RUNNING_TEXT, *GONE_TEXTS)
        for text in texts:
            self.replies = [(500, {"error": text}), (200, _chunk("Good "), _chunk("evening.", done=True))]
            with self.assertLogs("ollama_recovery", "WARNING"):
                self.assertEqual("".join(c.content for c in self.llm.stream("hello")), "Good evening.")
        self.assertEqual([a["stream"] for a in self.asked], [True] * 2 * len(texts))

    def test_among_his_words_he_does_not(self):
        self.replies = [(200, _chunk("Good "), {"error": RUNNING_TEXT}), (200, _chunk("never", done=True))]
        said = []
        with self.assertNoLogs("ollama_recovery", "WARNING"), self.assertRaises(ollama.ResponseError):
            for c in self.llm.stream("hello"):
                said.append(c.content)
        self.assertEqual((said, len(self.asked)), (["Good "], 1))


class TheChatModelRecovers(unittest.TestCase):
    """RecoveringChatOllama, over a fake client: the real request path of
    ChatOllama (_create_chat_stream > self._client.chat) is what is wrapped."""

    def setUp(self):
        self.fake = FakeOllama("mxbai-embed-large:latest", "gpt-oss:latest")
        p = patch.object(ollama_recovery, "_client", return_value=self.fake)
        p.start()
        self.addCleanup(p.stop)
        self.llm = RecoveringChatOllama(model="gpt-oss")
        self.answers = []
        self.llm._client = types.SimpleNamespace(chat=self._chat)

    def _chat(self, **params):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return iter(answer)

    def test_a_crash_before_the_first_word_is_asked_again(self):
        for text in (CRASH_TEXT, STOPPED_TEXT, RUNNING_TEXT):
            with self.subTest(text=text[:20]):
                self.fake.loaded, self.fake.unloaded = ["mxbai-embed-large:latest", "gpt-oss:latest"], []
                self.answers = [crash(text), [_chunk("Good "), _chunk("evening.", done=True)]]
                with self.assertLogs("ollama_recovery", "WARNING"):
                    reply = self.llm.invoke([HumanMessage("hello")])
                self.assertEqual(reply.content, "Good evening.")
                self.assertEqual(self.fake.unloaded, ["mxbai-embed-large:latest"])

    def test_streaming_too(self):
        self.answers = [crash(), [_chunk("Good "), _chunk("evening.", done=True)]]
        with self.assertLogs("ollama_recovery", "WARNING"):
            text = "".join(c.content for c in self.llm.stream([HumanMessage("hello")]))
        self.assertEqual(text, "Good evening.")

    def test_a_crash_after_words_went_out_is_not_retried(self):
        def broken():
            yield _chunk("Good ")
            raise crash()

        self.answers = [broken(), [_chunk("never", done=True)]]
        with self.assertRaises(ollama.ResponseError):
            list(self.llm.stream([HumanMessage("hello")]))
        self.assertEqual(len(self.answers), 1, "no second request")
        self.assertEqual(self.fake.unloaded, [])

    def test_two_crashes_are_the_callers(self):
        self.answers = [crash(), crash(), [_chunk("never", done=True)]]
        with self.assertLogs("ollama_recovery", "WARNING"), self.assertRaises(ollama.ResponseError):
            self.llm.invoke([HumanMessage("hello")])

    def test_other_errors_pass_through(self):
        self.answers = [ollama.ResponseError("model 'gpt-oss' not found", 404)]
        with self.assertRaises(ollama.ResponseError):
            self.llm.invoke([HumanMessage("hello")])
        self.assertEqual(self.fake.unloaded, [])

    def test_async_too(self):
        answers = [crash(), [_chunk("Good "), _chunk("evening.", done=True)]]

        async def achat(**params):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer

            async def gen():
                for c in answer:
                    yield c
            return gen()

        self.llm._async_client = types.SimpleNamespace(chat=achat)
        with self.assertLogs("ollama_recovery", "WARNING"):
            reply = asyncio.run(self.llm.ainvoke([HumanMessage("hello")]))
        self.assertEqual(reply.content, "Good evening.")
        self.assertEqual(self.fake.unloaded, ["mxbai-embed-large:latest"])


MISSING = "model 'gemma4-fritz' not found"


class WhyHeCannotThink(unittest.TestCase):
    """Ollama away, or without the model: neither was told from any other
    failure, and every question had "that did not go to plan" for an answer."""

    def _raised(self, wrong: Exception, model: str = "gemma4-fritz") -> Exception:
        """What `wrong`, of the client's making, comes to where the model is
        asked: the same whole, streamed and async."""
        def chat(**params):
            raise wrong

        async def achat(**params):
            raise wrong

        llm = RecoveringChatOllama(model=model)
        llm._client, llm._async_client = types.SimpleNamespace(chat=chat), types.SimpleNamespace(chat=achat)
        raised = []
        for ask in (lambda: llm.invoke([HumanMessage("hello")]), lambda: list(llm.stream([HumanMessage("hello")])),
                    lambda: asyncio.run(llm.ainvoke([HumanMessage("hello")]))):
            with self.assertRaises(Exception) as caught:
                ask()
            raised.append(caught.exception)
        self.assertEqual(len({(type(e), str(e)) for e in raised}), 1, raised)
        return raised[0]

    def test_nothing_answers_where_ollama_should_be(self):
        # httpx's own of a streamed request, Python's of a whole one, and one
        # of a PC that is off.
        for wrong in (httpx.ConnectError("refused"), ConnectionError("Failed to connect to Ollama."), httpx.ConnectTimeout("")):
            with self.subTest(type(wrong).__name__):
                raised = self._raised(wrong)
                self.assertIsInstance(raised, OllamaAway)
                self.assertIsInstance(raised, httpx.TransportError, "of the kind it was")
                self.assertIs(raised.__cause__, wrong)
                self.assertIn(str(wrong) or "ConnectTimeout", str(raised))
                self.assertIn("I can't reach Ollama", why_not(raised, owner=True))

    def test_nobody_is_there_in_earnest(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))        # and never listens
            llm = RecoveringChatOllama(model="gemma4-fritz", base_url=f"http://127.0.0.1:{taken.getsockname()[1]}")
            with self.assertRaises(OllamaAway):
                llm.invoke([HumanMessage("hello")])

    def test_ollama_has_not_got_the_model(self):
        raised = self._raised(ollama.ResponseError(MISSING, 404))
        self.assertIsInstance(raised, ModelMissing)
        self.assertIsInstance(raised, ollama.ResponseError, "of the kind it was")
        self.assertEqual((raised.status_code, raised.error), (404, MISSING))
        self.assertIn("`gemma4-fritz`", why_not(raised, owner=True))

    def test_more_than_he_can_be_asked_at_once(self):
        """It had the general words, each time it was sent, and nothing said
        that it was too long."""
        for said in ("the prompt is longer than the context length (33353 > 32768); shorten it",
                     "the request exceeds the available context size, try increasing it"):
            raised = self._raised(ollama.ResponseError(said, 400))
            self.assertIsInstance(raised, ollama_recovery.TooLong)
            self.assertIsInstance(raised, ollama.ResponseError, "of the kind it was")
            self.assertEqual((raised.status_code, raised.error), (400, said))
            for owner in (True, False):
                self.assertIn("more than I can keep in mind at once", why_not(raised, owner=owner))
        for said, status in (("invalid options", 400), ("the prompt is longer than the context length", 500)):
            self.assertIsNone(why_not(self._raised(ollama.ResponseError(said, status))), said)

    def test_who_runs_him_says_where_the_model_is_to_be_had(self):
        for desk, where in (("true", "Settings \u203a Brain"), ("false", "Prerequisites")):
            with patch.dict("os.environ", {"FRITZ_STOP_WITH_STDIN": desk}):
                said = why_not(self._raised(ollama.ResponseError(MISSING, 404)), owner=True)
            self.assertIn(where, said)

    def test_the_desk_is_said_to_fetch_only_what_it_does(self):
        """Settings counts a model named by hand as his, and has no button
        that gets it."""
        with patch.dict("os.environ", {"FRITZ_STOP_WITH_STDIN": "true"}):
            for model in ("gemma4-fritz", "gemma4-fritz:latest", "gpt-oss", "llama3.2", "qwen3:30b", "gpt-oss:120b"):
                said = why_not(self._raised(ollama.ResponseError(MISSING, 404), model), owner=True)
                self.assertIn(f"`{model}`", said)
                its = model in ollama_recovery.THE_DESKS or model.endswith(":latest")
                self.assertEqual("Brain fetches it" in said, its, said)
                self.assertEqual("Have Ollama fetch it" in said, not its, said)
        setup = (Path(ollama_recovery.__file__).parent / "desktop" / "src-tauri" / "src" / "setup.rs").read_text(encoding="utf-8")
        self.assertEqual(ollama_recovery.THE_DESKS, tuple(re.findall(r'(?m)^const (?:GEMMA|LARGE|SMALL): &str = "(.+)";', setup)))

    def test_the_readme_says_how_under_that_name(self):
        readme = (Path(ollama_recovery.__file__).parent / "README.md").read_text(encoding="utf-8")
        self.assertRegex(readme, r"(?m)^#+ Prerequisites$")

    def test_anybody_else_hears_only_that_he_cannot(self):
        for wrong in (httpx.ConnectError("refused"), ollama.ResponseError(MISSING, 404)):
            said = why_not(self._raised(wrong))
            self.assertIn("cannot think just now", said)
            for his in ("Ollama", "gemma4", "Settings", "README"):
                self.assertNotIn(his, said)

    def test_any_other_failure_is_what_it_was(self):
        # A 404 that names no model is of something else at that address; an
        # answer cut off was begun.
        for wrong in (ollama.ResponseError("404 page not found", 404), ollama.ResponseError(MISSING, 500),
                      httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("cut off"), RuntimeError("x")):
            with self.subTest(str(wrong)):
                raised = self._raised(wrong)
                self.assertNotIsInstance(raised, CannotThink)
                self.assertIs(type(raised), type(wrong))
                self.assertIsNone(why_not(raised))
                self.assertIsNone(why_not(raised, owner=True))

    def test_after_a_crash_too(self):
        # Ollama itself went, as its runner did.
        answers = [crash(), httpx.ConnectError("refused")]

        def chat(**params):
            raise answers.pop(0)

        llm = RecoveringChatOllama(model="gemma4-fritz")
        llm._client = types.SimpleNamespace(chat=chat)
        with patch.object(ollama_recovery, "make_room", return_value=[]), \
                self.assertLogs("ollama_recovery", "WARNING"), self.assertRaises(OllamaAway):
            llm.invoke([HumanMessage("hello")])


UNREAD = ("error parsing tool call: raw='{\"note\":\"He said \"ring Dr Patel re the biopsy\"\"}', "
          "err=invalid character 'r' after object key:value pair")


class AToolCallOllamaCouldNotRead(unittest.TestCase):
    """Ollama's error for a tool call it couldn't read holds the call as the
    model wrote it, the person's words in its arguments; every surface logs
    and audits the error's text, so the call is taken out of it."""

    def test_the_call_is_taken_out_its_length_and_the_reason_kept(self):
        quiet = without_the_call(ollama.ResponseError(UNREAD, 500))
        self.assertNotIn("Patel", str(quiet))
        self.assertIn("error parsing tool call: raw=<", str(quiet))
        self.assertIn("characters, not kept>, err=invalid character", str(quiet))
        self.assertEqual(quiet.status_code, 500)
        # Ollama sends it as JSON; the client unwraps it.
        quiet = without_the_call(ollama.ResponseError('{"error": "error parsing tool call: raw=\'{x}\'"}', 500))
        self.assertNotIn("{x}", str(quiet))

    def test_other_errors_are_left_as_they_are(self):
        for e in (crash(), ollama.ResponseError("model 'x' not found", 404)):
            self.assertIs(without_the_call(e), e)

    def test_it_is_told_apart_with_or_without_the_call(self):
        """The executor asks the model once more for this, and only this."""
        self.assertTrue(is_unread_tool_call(ollama.ResponseError(UNREAD, 500)))
        self.assertTrue(is_unread_tool_call(without_the_call(ollama.ResponseError(UNREAD, 500))))
        for other in (crash(), ollama.ResponseError("model 'x' not found", 404), ValueError(UNREAD), None):
            self.assertFalse(is_unread_tool_call(other), other)

    def test_the_chat_model_raises_it_without_the_call(self):
        llm = RecoveringChatOllama(model="gpt-oss")
        answers = [ollama.ResponseError(UNREAD, 500)]

        def chat(**params):
            raise answers.pop(0)

        llm._client = types.SimpleNamespace(chat=chat)
        with self.assertRaises(ollama.ResponseError) as raised:
            llm.invoke([HumanMessage("hello")])
        self.assertNotIn("Patel", str(raised.exception))
        self.assertIsNone(raised.exception.__cause__)
        self.assertTrue(raised.exception.__suppress_context__, "the original, with the call, is not chained")

    def test_on_the_retry_after_a_crash_too(self):
        """The first turn after a reload is often a crash and a retry: the
        retry's error goes without the call as well."""
        fake = FakeOllama("mxbai-embed-large:latest", "gpt-oss:latest")
        with patch.object(ollama_recovery, "_client", return_value=fake), \
                self.assertLogs("ollama_recovery", "WARNING"):
            answers = [crash(), ollama.ResponseError(UNREAD, 500)]
            llm = RecoveringChatOllama(model="gpt-oss")

            def chat(**params):
                raise answers.pop(0)

            llm._client = types.SimpleNamespace(chat=chat)
            with self.assertRaises(ollama.ResponseError) as raised:
                llm.invoke([HumanMessage("hello")])
            self.assertNotIn("Patel", str(raised.exception))
            self.assertTrue(raised.exception.__suppress_context__)
            self.assertEqual(answers, [], "it was the retry's")

            answers = [crash(), ollama.ResponseError(UNREAD, 500)]
            llm = RecoveringChatOllama(model="gpt-oss")

            async def achat(**params):
                raise answers.pop(0)

            llm._async_client = types.SimpleNamespace(chat=achat)
            with self.assertRaises(ollama.ResponseError) as raised:
                asyncio.run(llm.ainvoke([HumanMessage("hello")]))
            self.assertNotIn("Patel", str(raised.exception))
            self.assertEqual(answers, [], "it was the retry's")

    def test_after_words_went_out_too(self):
        """A model thinks out loud before its call: an error after the first
        chunk is not retried, and goes without the call."""
        llm = RecoveringChatOllama(model="gpt-oss")

        def chat(**params):
            def stream():
                yield _chunk("Let me see. ")
                raise ollama.ResponseError(UNREAD, 500)
            return stream()

        llm._client = types.SimpleNamespace(chat=chat)
        with self.assertRaises(ollama.ResponseError) as raised:
            list(llm.stream([HumanMessage("hello")]))
        self.assertNotIn("Patel", str(raised.exception))

    def test_async_too(self):
        llm = RecoveringChatOllama(model="gpt-oss")

        async def achat(**params):
            raise ollama.ResponseError(UNREAD, 500)

        llm._async_client = types.SimpleNamespace(chat=achat)
        with self.assertRaises(ollama.ResponseError) as raised:
            asyncio.run(llm.ainvoke([HumanMessage("hello")]))
        self.assertNotIn("Patel", str(raised.exception))


class TheBrainUsesIt(unittest.TestCase):
    """Every chat model the brain makes, and its direct Ollama calls."""

    def test_the_conversation_models(self):
        import inspect

        import mister_fritz
        self.assertIsInstance(mister_fritz.ollama_instance, RecoveringChatOllama)
        self.assertIsInstance(mister_fritz.fast_ollama_instance, RecoveringChatOllama)
        source = inspect.getsource(mister_fritz)
        self.assertIn("ollama_instance = chat_model(THINKING_OLLAMA_MODEL)\n", source)
        self.assertIn("fast_ollama_instance = chat_model(FAST_OLLAMA_MODEL)\n", source)
        self.assertNotIn("ChatOllama(", source)

    def test_the_document_models(self):
        # document_engine is a stub under test (conftest), so read its source.
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "document_engine.py").read_text(encoding="utf-8")
        self.assertIn("thinking_llm = chat_model(THINKING_OLLAMA_MODEL, temperature=0)", source)
        self.assertIn("fast_llm = chat_model(FAST_OLLAMA_MODEL, temperature=0)", source)
        self.assertNotIn("ChatOllama(", source)

    def test_memory_extraction(self):
        import agent_tools
        reply = types.SimpleNamespace(message=types.SimpleNamespace(content='{"facts": []}'))
        with patch.object(agent_tools, "_ollama_client") as client, \
                patch.object(ollama_recovery, "_client", return_value=FakeOllama()), \
                self.assertLogs("ollama_recovery", "WARNING"):
            client.Client.return_value.chat.side_effect = [crash(), reply]
            agent_tools._extract_and_store_memories(
                "web-owner", "I live in a small flat with a cold kitchen, as it happens.",
                "Then your dough will want a longer rise; give it the warmest shelf you have.")
        self.assertEqual(client.Client.return_value.chat.call_count, 2)

    def test_memory_extraction_thinks_as_set(self):
        import agent_tools
        import fritz_utils
        reply = types.SimpleNamespace(message=types.SimpleNamespace(content='{"facts": []}'))
        for set_to, fast, think in ((None, "gemma4-fritz", False), (None, "gpt-oss", None),
                                    (False, "gpt-oss", False)):
            with self.subTest(set_to=set_to, fast=fast), patch.object(agent_tools, "_ollama_client") as client, \
                    patch.object(fritz_utils, "OLLAMA_THINK", set_to), \
                    patch.object(agent_tools, "FAST_OLLAMA_MODEL", fast):
                chat = client.Client.return_value.chat
                chat.return_value = reply
                agent_tools._extract_and_store_memories(
                    "web-owner", "I live in a small flat with a cold kitchen, as it happens.",
                    "Then your dough will want a longer rise; give it the warmest shelf you have.")
                self.assertEqual(chat.call_args.kwargs["model"], fast)
                self.assertIs(chat.call_args.kwargs["think"], think)

    def test_image_analysis(self):
        import inspect

        import agent_tools
        source = inspect.getsource(agent_tools)
        self.assertIn("call_with_recovery(\n        VISION_MODEL,\n        eyes.chat,",
                      source.replace("\r\n", "\n"))


class TheModelsThinkAsSet(unittest.TestCase):
    """think_for on every request the brain's chat models make (plan 18,
    M9: Gemma 4 12B, its thinking off, took 2.4 s a turn rather than 7.8)."""

    def sent(self, model) -> dict:
        # What langchain-ollama asks Ollama, as pinned.
        return model._chat_params([HumanMessage(content="hi")])

    def test_made_as_set(self):
        import fritz_utils
        for set_to, name, think in ((None, "gemma4-fritz", False), (None, "gpt-oss", None),
                                    (False, "gpt-oss", False), (False, "gemma4-fritz", False)):
            with self.subTest(set_to=set_to, name=name), patch.object(fritz_utils, "OLLAMA_THINK", set_to), \
                    patch.object(fritz_utils, "OLLAMA_KEEP_ALIVE", 42), patch.object(fritz_utils, "OLLAMA_TIMEOUT", 7.5):
                model = ollama_recovery.chat_model(name, temperature=0)
                self.assertIsInstance(model, RecoveringChatOllama)
                sent = self.sent(model)
                self.assertIs(sent["think"], think)
                self.assertEqual((sent["model"], sent["keep_alive"], sent["options"].get("temperature")),
                                 (name, 42, 0))
                self.assertEqual(model.client_kwargs, {"timeout": 7.5})
        self.assertIsNone(self.sent(ollama_recovery.chat_model("gpt-oss"))["options"].get("temperature"))


if __name__ == "__main__":
    unittest.main()
