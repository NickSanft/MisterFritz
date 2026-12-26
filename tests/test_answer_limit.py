"""The brain's small limits (plan 26, E7): how long one answer may be, how
long picking out memories may take, how long the embedder stays, and what numpy
sets aside. How many documents are read at once is in test_document_engine.py.

Ollama is a stand-in on a real port, so what is checked is what it is sent and
what is made of its answers, through the real client and the real agent. What
it answers of a cut call is what Ollama 0.40.25 does (model/parsers/gemma4.go):
it closes what a Gemma 4 left open, and hands half a call on as a whole one.
"""
import ast
import json
import pathlib
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import httpx
import ollama
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.tools import tool

import agent_tools
import fritz_utils
import mister_fritz
import ollama_recovery
import storage

REPO = pathlib.Path(__file__).resolve().parents[1]


def _part(content="", *, calls=(), ended=None, wrote=7) -> dict:
    """One line of /api/chat's answer; `ended` is the last one's done_reason."""
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"function": {"name": name, "arguments": args}} for name, args in calls]
    end = {"done": True, "done_reason": ended, "eval_count": wrote} if ended else {"done": False}
    return {"model": "m", "created_at": "2026-12-24T00:00:00Z", "message": message, **end}


class _Ollama(unittest.TestCase):
    """`answers`: what it says to each /api/chat, in turn, a list of parts.
    `asked`: each request's path and body."""

    def setUp(self):
        self.answers, self.asked = [], []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                test.asked.append((self.path, body))
                if self.path == "/api/embed":
                    parts = [{"model": "m", "embeddings": [[0.1, 0.2] for _ in body["input"]]}]
                else:
                    parts = test.answers.pop(0)
                self.send_response(200)
                self.end_headers()
                for part in parts:
                    self.wfile.write((json.dumps(part) + "\n").encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.host = f"http://127.0.0.1:{server.server_port}"

    def model(self, **more):
        model = ollama_recovery.chat_model("gemma4-fritz", **more)
        model._client = ollama.Client(host=self.host, timeout=10)
        return model


class AnAnswerThatRunsOn(_Ollama):
    def turn(self, *answers, **metadata):
        """A turn of the real agent's, with a tool that writes a file."""
        self.answers = list(answers)
        self.written = []

        @tool
        def write_file(path: str, content: str) -> str:
            """Write a file."""
            self.written.append((path, content))
            return "Written."

        agent = create_agent(self.model(), tools=[write_file])
        flags = mister_fritz._TurnFlags()
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(
                {"messages": [HumanMessage(content="write my notes up", id="h1")], "image_paths": [], "user_image_paths": []},
                config={"metadata": {"user_id": "tester", "turn_flags": flags, **metadata}})
        self.counted = [c.args[0] for c in counted.call_args_list]
        self.flags = flags
        return out["messages"][-1].content

    HALF = [_part(calls=[("write_file", {"path": "notes.md", "content": "The first ha"})], ended="length", wrote=4096)]
    WHOLE = [_part(calls=[("write_file", {"path": "notes.md", "content": "The first half."})]), _part(ended="stop")]

    def test_half_a_call_is_never_run_and_he_is_asked_again(self):
        """The file there would have been written over with half of the new one."""
        with self.assertLogs("ollama_recovery", "WARNING") as cut, self.assertLogs(mister_fritz.logger, "WARNING") as again:
            said = self.turn(self.HALF, self.WHOLE, [_part("It is written."), _part(ended="stop")])
        self.assertEqual(said, "It is written.")
        self.assertEqual(self.written, [("notes.md", "The first half.")])
        self.assertEqual([body["messages"][-1]["content"] for _, body in self.asked],
                         [self.asked[0][1]["messages"][-1]["content"], mister_fritz.CALL_CUT, "Written."])
        self.assertIn("4096 tokens", cut.output[0])
        self.assertNotIn("notes.md", " ".join(cut.output + again.output))       # what he was writing is theirs
        self.assertIn("cut and not run; asked once more", again.output[0])
        self.assertIn("agent.tool_call_cut", self.counted)
        self.assertNotIn("agent.tool_call_unread", self.counted)
        self.assertFalse(self.flags.bound_hit)

    def test_nor_with_words_or_a_whole_call_before_it(self):
        for before in ([_part("Let me write that up.")], [_part(calls=[("write_file", {"path": "a.md", "content": "One."})])]):
            with self.subTest(before=before), self.assertLogs(level="WARNING"):
                said = self.turn([*before, *self.HALF], [_part("Done."), _part(ended="stop")], cancel_event=threading.Event())
                self.assertEqual((said, self.written), ("Done.", []))

    def test_twice_ends_the_turn_in_words(self):
        """On the real model: asked for a file longer than the limit, it was
        cut both times, and the turn had ended in a bare error."""
        streamed = []
        with self.assertLogs(level="WARNING"):
            said = self.turn(self.HALF, self.HALF, streaming_callback=lambda delta, whole, restart: streamed.append(whole))
        self.assertEqual((len(self.asked), self.written), (2, []))
        self.assertEqual((said, streamed), (mister_fritz.CUT_TWICE, [mister_fritz.CUT_TWICE]))
        self.assertTrue(self.flags.bound_hit)
        self.assertIn("agent.tool_call_cut_twice", self.counted)
        self.assertNotIn("agent.recursion_limit", self.counted)

    def test_what_ran_before_the_second_is_kept(self):
        with self.assertLogs(level="WARNING"):
            said = self.turn(self.HALF, [_part("One file at a time."), *self.WHOLE], self.HALF)
        self.assertEqual(self.written, [("notes.md", "The first half.")])
        self.assertEqual(said, f"One file at a time.\n\n{mister_fritz.CUT_TWICE}")

    def test_nor_an_error_after_a_reply_of_no_words(self):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.turn([_part(ended="stop")], self.HALF), mister_fritz.CUT_TWICE)

    def test_one_a_gemma_left_unreadable_is_asked_again_too(self):
        """Where what was cut can't be closed, Ollama says so."""
        for error in ('invalid arguments in call to tool "write_file": unexpected end of JSON input\nrepair failed to '
                      'produce valid JSON arguments', "expected '{' in tool call", "expected 'call:' prefix",
                      'llama-server returned invalid tool call arguments for "write_file": unexpected end of JSON input'):
            with self.subTest(error=error), self.assertLogs(mister_fritz.logger, "WARNING"):
                self.assertEqual(self.turn([{"error": error}], [_part("Done."), _part(ended="stop")]), "Done.")
                self.assertEqual(self.asked[-1][1]["messages"][-1]["content"], mister_fritz.CALL_UNREAD)

    def test_what_he_was_writing_is_not_in_the_error(self):
        """A Gemma 4's tool name is all it wrote before the first brace."""
        for said, kept in (('invalid arguments in call to tool "write_file": bad', True),
                           ('invalid arguments in call to tool "He said \\"ring Dr Patel\\" today": bad', False),
                           ('llama-server returned invalid tool call arguments for "ring Dr Patel": bad', False)):
            with self.subTest(said=said):
                error = ollama_recovery.without_the_call(ollama.ResponseError(said, 500))
                self.assertEqual(error.error == said, kept)
                self.assertNotIn("Patel", str(error))
                self.assertTrue(str(error).startswith(said.split('"')[0]) and ": bad" in str(error))
                self.assertTrue(ollama_recovery.is_unread_tool_call(error))

    def test_he_is_not_told_to_write_a_file_in_parts(self):
        """write_file writes the whole file anew each time."""
        self.assertIn("Never put a part of a file in the place of a whole one", mister_fritz.CALL_CUT)

    def test_the_stream_ends_on_the_reply_that_stands(self):
        """One asked again, where that failed: the last words streamed were
        the failed ones', and Discord shows the whole it is handed."""
        streamed = []

        class Agent:
            def stream(self, *args, **kwargs):
                yield "messages", (AIMessageChunk(content="Another go", id="b"), {})
                yield "values", {"messages": [AIMessage(content="And ano", response_metadata={"done_reason": "length"})]}

        with patch.object(mister_fritz, "_get_conversation_agent", return_value=Agent()), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            out = mister_fritz.executor(
                {"messages": [HumanMessage(content="go on", id="h1")], "image_paths": [], "user_image_paths": []},
                config={"metadata": {"user_id": "tester",
                                     "streaming_callback": lambda delta, whole, restart: streamed.append(whole)}})
        self.assertEqual(streamed[-1], out["messages"][-1].content)
        self.assertTrue(streamed[-1].startswith("And ano\n\n"))

    def test_words_cut_are_kept_and_he_says_so(self):
        streamed = []
        with self.assertLogs("ollama_recovery", "WARNING"):
            said = self.turn([_part("And another thing. "), _part("And ano", ended="length", wrote=4096)],
                             streaming_callback=lambda delta, whole, restart: streamed.append(whole))
        self.assertEqual(said, f"And another thing. And ano\n\n{mister_fritz.RAN_ON}")
        self.assertEqual(streamed[-1], said)                      # the web chat and his voice read the stream alone
        self.assertIn("agent.ran_on", self.counted)
        self.assertTrue(self.flags.bound_hit)                     # a reminder then has its own words too
        self.assertEqual(len(self.asked), 1)

    def test_an_answer_that_ended_by_itself_is_left_as_it_was(self):
        with self.assertNoLogs("ollama_recovery", "WARNING"):
            self.assertEqual(self.turn([_part("Good evening."), _part(ended="stop")]), "Good evening.")
        self.assertNotIn("agent.ran_on", self.counted)
        self.assertFalse(self.flags.bound_hit)

    def test_nothing_but_the_limit_is_asked_again_as_a_reply_of_no_words(self):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.turn([_part(" \n", ended="length")], [_part("Here."), _part(ended="stop")]), "Here.")
        self.assertEqual(self.asked[-1][1]["messages"][-1]["content"], mister_fritz.SAY_SOMETHING)
        # Twice: no words of his to say that he ran on after.
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.turn([_part(ended="length")], [_part(ended="length")]).strip(), "")

    def test_one_they_stopped_ends_as_a_stop_does(self):
        stop = threading.Event()

        class Agent:
            def stream(self, *args, **kwargs):
                cut = AIMessage(content="And ano", response_metadata={"done_reason": "length"})
                yield "messages", (AIMessageChunk(content="And ano", id="a"), {})
                yield "values", {"messages": [cut]}
                stop.set()
                yield "values", {"messages": [cut]}

        with patch.object(mister_fritz, "_get_conversation_agent", return_value=Agent()), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            out = mister_fritz.executor(
                {"messages": [HumanMessage(content="go on", id="h1")], "image_paths": [], "user_image_paths": []},
                config={"metadata": {"user_id": "tester", "cancel_event": stop}})
        self.assertEqual(out["messages"][-1].content, "And ano" + mister_fritz.INTERRUPTED_MARK)


class EveryAnswerHasALimit(_Ollama):
    def limit(self, model):
        self.answers = [[_part("Yes.", ended="stop")]]
        model.invoke([HumanMessage("hello")])
        return self.asked[-1][1]["options"].get("num_predict")

    def test_as_set(self):
        self.assertEqual(self.limit(self.model()), fritz_utils.ANSWER_MAX_TOKENS)
        with patch.object(fritz_utils, "ANSWER_MAX_TOKENS", 900):
            self.assertEqual(self.limit(self.model(temperature=0)), 900)
        for none in (0, -1):
            with patch.object(fritz_utils, "ANSWER_MAX_TOKENS", none):
                self.assertIsNone(self.limit(self.model()))

    def test_well_over_the_longest_true_one(self):
        """A page of code was some 1,300; one that ran on was 13,150."""
        self.assertGreaterEqual(fritz_utils.ANSWER_MAX_TOKENS, 3 * 1300)
        self.assertLess(fritz_utils.ANSWER_MAX_TOKENS, 13150 / 3)

    def test_a_model_being_warmed_up_reaches_its_own_unremarked(self):
        self.answers = [[_part("Good", ended="length", wrote=1)]]
        with self.assertNoLogs("ollama_recovery", "WARNING"):
            self.model().model_copy(update={"num_predict": 1}).invoke([HumanMessage(".")])

    def test_async_too(self):
        import asyncio
        self.answers = [AnAnswerThatRunsOn.HALF]
        model = ollama_recovery.chat_model("gemma4-fritz")
        model._async_client = ollama.AsyncClient(host=self.host, timeout=10)
        with self.assertLogs("ollama_recovery", "WARNING"), self.assertRaises(ollama_recovery.CutToolCall):
            asyncio.run(model.ainvoke([HumanMessage("hello")]))

    def test_on_the_retry_after_a_crash_too(self):
        self.answers = [AnAnswerThatRunsOn.HALF]
        model = self.model()
        chat, first = model._client.chat, [ollama.ResponseError(ollama_recovery.RUNNER_CRASH, 500)]

        def crashes_once(**params):
            if first:
                raise first.pop()
            return chat(**params)

        with patch.object(ollama_recovery, "recover"), patch.object(model._client, "chat", crashes_once), \
                self.assertLogs("ollama_recovery", "WARNING"), self.assertRaises(ollama_recovery.CutToolCall):
            model.invoke([HumanMessage("hello")])


class PickingOutMemories(_Ollama):
    def test_it_has_a_time_limit_and_a_length(self):
        self.answers = [[_part('{"facts": ["Has a cold kitchen"]}', ended="stop")]]
        with patch.object(fritz_utils, "OLLAMA_HOST", self.host), patch.object(fritz_utils, "OLLAMA_TIMEOUT", 7.5), \
                patch.object(agent_tools._ollama_client, "Client", side_effect=ollama.Client) as made, \
                patch.object(agent_tools, "add_memory") as kept:
            agent_tools._extract_and_store_memories(
                "web-owner", "I live in a small flat with a cold kitchen, as it happens.",
                "Then your dough will want a longer rise; give it the warmest shelf you have.")
        made.assert_called_once_with(host=self.host, timeout=7.5)
        self.assertEqual(self.asked[0][1]["options"], {"num_predict": agent_tools._EXTRACTION_TOKENS})
        self.assertEqual([c.args[2] for c in kept.call_args_list], ["Has a cold kitchen"])


class TheEmbedder(_Ollama):
    def test_it_stays_as_long_as_is_set(self):
        """`"5m"` is Ollama's own way, and refused by langchain-ollama's class."""
        for kept in ("5m", "1h", -1, 0, 300):
            with self.subTest(kept=kept), patch.object(fritz_utils, "OLLAMA_KEEP_ALIVE", kept):
                embedder = ollama_recovery.embedder()
                embedder._client = embedder.looks._client = ollama.Client(host=self.host, timeout=10)
                self.assertEqual(embedder.embed_query("a cold kitchen"), [0.1, 0.2])
                self.assertEqual(embedder.embed_documents(["a", "b"]), [[0.1, 0.2]] * 2)
                for path, body in self.asked[-2:]:
                    self.assertEqual((path, body["model"], body["keep_alive"]),
                                     ("/api/embed", fritz_utils.EMBEDDING_MODEL, kept))

    def test_what_a_turn_waits_for_has_a_time_limit(self):
        """None is the library's own way: an Ollama that hung on the look for
        his memories, which every turn begins with, held it for good. A whole
        document's pieces go in one request, and may take longer."""
        with patch.object(fritz_utils, "OLLAMA_TIMEOUT", 7.5), patch.object(storage, "_embeddings", None):
            documents, memories = ollama_recovery.embedder(), storage._get_embeddings()
        limits = [e._client._client.timeout.read for e in (documents.looks, documents, memories)]
        self.assertEqual((limits, memories.looks), ([7.5, None, 7.5], None))

    def test_one_that_hangs_is_given_up(self):
        listens = socket.create_server(("127.0.0.1", 0))        # and never answers
        self.addCleanup(listens.close)
        with patch.object(fritz_utils, "OLLAMA_TIMEOUT", 0.3):
            embedder = ollama_recovery.embedder()
        embedder.looks._client = ollama.Client(host=f"http://127.0.0.1:{listens.getsockname()[1]}", timeout=0.3)
        with self.assertRaises(httpx.TimeoutException):
            embedder.embed_query("a cold kitchen")

    def test_every_one_is_made_so(self):
        for path in sorted(REPO.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            with self.subTest(module=path.name):
                self.assertNotIn("OllamaEmbeddings(model", source.replace(" ", ""))


class WhatHeSetsAside(unittest.TestCase):
    ENTRIES = ("main_discord.py", "main_local.py", "main_telegram.py")

    def test_numpy_is_told_before_anything_can_load_it(self):
        for name in self.ENTRIES:
            with self.subTest(entry=name):
                for node in ast.parse((REPO / name).read_text(encoding="utf-8")).body:
                    told = ast.unparse(node) == "os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')"
                    if told:
                        break
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        self.assertIn(ast.unparse(node), ("import os", "from __future__ import annotations"))
                self.assertTrue(told)


if __name__ == "__main__":
    unittest.main()
