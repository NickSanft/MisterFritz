"""
Tests for the LangGraph nodes in mister_fritz.py — the conversation window the
executor feeds its ReAct sub-agent, token streaming, and off-path summarisation.

mister_fritz initialises ChatOllama clients, SqliteSaver, and writes a Mermaid
diagram at import time. We stub heavy modules (image_generator, document_engine)
before importing, but ChatOllama itself is real — we patch the instance after
import to control what invoke() returns.
"""
import contextlib
import inspect
import datetime
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import threading
import time
import typing
import unittest
from unittest.mock import ANY, MagicMock, patch

import httpx
import ollama

# ddgs / image_generator / document_engine are stubbed in tests/conftest.py
# before any test module is collected.

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langchain_core.language_models.fake_chat_models import (  # noqa: E402
    GenericFakeChatModel,
)
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain.agents.middleware import (  # noqa: E402
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)

import agent_tools  # noqa: E402
import companion_protocol  # noqa: E402
import fritz_utils  # noqa: E402
import mister_fritz  # noqa: E402
import mood_tags  # noqa: E402
import widgets  # noqa: E402
from mister_fritz import _history_window, executor  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent


def _thread(n_pairs: int, body: str = "x" * 40) -> list:
    """A realistic checkpointed transcript: alternating Human/AI turns."""
    msgs = []
    for i in range(n_pairs):
        msgs.append(HumanMessage(content=f"q{i} {body}", id=f"h{i}"))
        msgs.append(AIMessage(content=f"a{i} {body}", id=f"a{i}"))
    return msgs


def _notes(given: dict) -> list[str]:
    """What he was told to know for the turn (KNOWN_NOTE), a line each."""
    head, _, rest = given["messages"][-1].content.partition(f"\n    Notes:\n        {mister_fritz.KNOWN_NOTE}\n")
    return [line[8:] for line in re.split(r"\n    (?:Context|Question):\n", rest)[0].split("\n")] if rest and not head else []


def _rules(given: dict) -> list[str]:
    """What his answer was to keep to, told after their words (format_turn's `rules`), a line each."""
    _, found, rest = given["messages"][-1].content.partition("\n    Before you answer:\n")
    return [line[8:] for line in rest.removesuffix("\n    ").split("\n")] if found else []


class _RecordingAgent:
    """Stands in for the compiled ReAct agent; captures inputs and stream_mode.

    Yields (mode, payload) tuples, which is what LangGraph produces whenever
    stream_mode is a LIST — even a one-element one. A bare string yields raw
    payloads instead, which is why the executor always passes a list.
    """

    def __init__(self, reply="Very well, sir.", script=None):
        self.seen = None
        self.stream_mode = None
        self._reply = reply
        self._script = script

    def stream(self, inputs, config=None, stream_mode=None):
        self.seen = inputs
        self.config = config
        self.stream_mode = stream_mode
        if self._script is not None:
            yield from self._script
            return
        yield ("values", {"messages": [AIMessage(content=self._reply)]})


def _run_executor(state, agent, **patches):
    """Invoke executor with the heavy collaborators stubbed out.

    executor takes the no-file-tools path (and therefore
    _get_conversation_agent()) only when metadata has no workspace_root, no
    channel_id and no schedule_manager, and the user isn't the owner (who is
    offered desk_note).
    """
    defaults = {
        "search_memories_internal": lambda *a, **k: "{}",
        "get_user_profile": lambda *a, **k: {},
        "_when": lambda *a, **k: "",
    }
    defaults.update(patches)
    with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
         patch.object(mister_fritz, "_when", side_effect=defaults["_when"]), \
         patch.object(mister_fritz, "search_memories_internal",
                      side_effect=defaults["search_memories_internal"]), \
         patch.object(mister_fritz, "get_user_profile",
                      side_effect=defaults["get_user_profile"]):
        return executor(state, config={"metadata": {"user_id": "tester"}})


class TestHistoryWindow(unittest.TestCase):
    """The sub-agent is compiled without a checkpointer, so this window is the
    model's entire short-term memory for the turn."""

    def test_returns_all_messages_when_under_budget(self):
        msgs = _thread(3)
        window = _history_window(msgs)
        self.assertEqual(len(window), len(msgs))
        # Identity is preserved, so ids and roles survive the trim.
        self.assertTrue(all(a is b for a, b in zip(window, msgs)))

    def test_trims_oldest_when_over_budget(self):
        msgs = _thread(20, "y" * 400)
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", 500):
            window = _history_window(msgs)
        self.assertGreater(len(window), 0)
        self.assertLess(len(window), len(msgs))
        # The newest turn is always kept — it is the question being asked.
        self.assertIs(window[-1], msgs[-1])

    def test_returns_empty_when_newest_message_alone_exceeds_budget(self):
        # The reason callers must have a fallback rather than trusting the
        # window to be non-empty.
        msgs = [HumanMessage(content="x" * 100000, id="h")]
        self.assertEqual(_history_window(msgs), [])

    def test_returns_empty_for_empty_input(self):
        self.assertEqual(_history_window([]), [])

    def test_zero_budget_returns_empty_kill_switch(self):
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", 0):
            self.assertEqual(_history_window(_thread(3)), [])

    def test_window_never_opens_on_an_ai_message(self):
        # A window starting mid-exchange reads as though the user said nothing.
        msgs = [AIMessage(content="a", id="1"), HumanMessage(content="b", id="2"),
                AIMessage(content="c", id="3"), HumanMessage(content="d", id="4")]
        window = _history_window(msgs)
        self.assertEqual(window[0].type, "human")

    def test_trim_failure_is_non_fatal(self):
        with patch.object(mister_fritz, "count_tokens_approximately", side_effect=RuntimeError("boom")), \
                self.assertLogs(mister_fritz.logger, "WARNING"):
            self.assertEqual(_history_window(_thread(2)), [])

    def _begins(self, conversation: list, budget: int) -> list:
        """On each turn of it, the message its window begins with, and how
        much that holds, having checked that it ends with the turn's own."""
        found = []
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", budget):
            for i, message in enumerate(conversation, 1):
                if isinstance(message, HumanMessage):
                    window = _history_window(conversation[:i])
                    if window:
                        # The turn's own message whole, and each before it whole or as it is kept.
                        self.assertIs(window[-1], message)
                        self.assertIsInstance(window[0], HumanMessage)
                        for told, said in zip(window, conversation[i - len(window):i]):
                            self.assertIn(told.content, (said.content, mister_fritz._as_kept(said).content))
                    size = mister_fritz.count_tokens_approximately(window)
                    self.assertLessEqual(size, budget)
                    found.append((window[0].id if window else None, size))
        return found

    def test_it_is_cut_in_steps(self):
        """Its front is what the model reads anew from: it used to change on
        every turn once the conversation had outgrown the budget."""
        turns = self._begins(_thread(60, "y" * 200), 1000)
        starts = [start for start, _ in turns]
        held = [starts.count(start) for start in dict.fromkeys(starts)]
        self.assertGreater(held[0], 5, "all of it, until it is over")
        self.assertGreater(len(held), 10, "and it is cut again and again")
        self.assertTrue(all(n >= 2 for n in held[:-1]), held)
        for (before, _), (start, size) in zip(turns, turns[1:]):
            if start != before:
                self.assertTrue(600 < size <= 750, size)

    def test_a_long_message_leaves_less_of_what_was_before(self):
        # Three quarters wouldn't hold it, so it has what the budget does.
        long = [*_thread(4, "y" * 200), HumanMessage(content="z" * 3300, id="long"), AIMessage(content="Quite.", id="a"),
                HumanMessage(content="and now?", id="now"), AIMessage(content="w" * 200, id="b"), HumanMessage(content="then?", id="then")]
        *_, (at_it, size), (after, _), (at_last, _) = self._begins(long, 1000)
        self.assertEqual((at_it, after, at_last), ("h3", "h3", "h1"), "once room has to be made, it is made of what is long")
        self.assertGreater(size, 900)

    def test_a_pasted_text_is_whole_for_as_long_as_it_fits(self):
        """The next question is of it, as often as not: it was cut to 600
        characters as soon as it was answered."""
        text = "What does the third clause say?\n" + "clause " * 1100
        asked = [HumanMessage(content=text, id="text"), AIMessage(content="That the rent is due.", id="a"),
                 HumanMessage(content="and the fourth?", id="now")]
        window = _history_window(asked)
        self.assertEqual(len(window), 3)
        self.assertTrue(all(a is b for a, b in zip(window, asked)))
        self.assertGreater(len(text), 0.25 * 4 * mister_fritz.HISTORY_TOKEN_BUDGET, "long enough to be shortened")

    def test_one_that_fits_no_window_goes_alone_and_ends_nothing(self):
        """By the turn after a text file it was gone, and with it his answer
        about it and that Anna comes on Friday."""
        anna = "My sister Anna arrives on Friday at ten."
        long = [HumanMessage(content=anna, id="anna"), AIMessage(content="Very good.", id="a0"),
                HumanMessage(content="What was the best month?\n\n[The file sums.csv:]\n" + "z" * 9000 + "the end", id="long"),
                AIMessage(content="May. My second point is June.", id="a"), HumanMessage(content="and your second point?", id="now"),
                AIMessage(content="As before.", id="b"), HumanMessage(content="When does she arrive?", id="so")]
        self.assertEqual([start for start, _ in self._begins(long, 1000)], ["anna", None, "anna", "anna"])
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", 1000):
            now, later = _history_window(long[:5]), _history_window(long)
        self.assertEqual([m.content for m in (now[0], now[3], now[4])], [anna, long[3].content, long[4].content])
        self.assertTrue(now[3] is long[3] and now[4] is long[4])
        its = now[2].content
        self.assertTrue(its.startswith("What was the best month?\n\n[The file sums.csv:]\nzzz"), its)
        self.assertTrue(its.endswith("the end"), its)
        self.assertIn(mister_fritz._LEFT_OUT_SINCE, its)
        self.assertEqual(len(its), 1000 + len(mister_fritz._LEFT_OUT_SINCE))
        self.assertEqual([m.id for m in later], [m.id for m in long])
        self.assertEqual(later[2].content, its, "the same each turn, or all behind it is read anew")
        self.assertEqual(long[2].content.count("z"), 9000, "what is kept with the conversation is whole")

    def test_what_is_long_and_what_is_not(self):
        """A quarter of the budget; and nothing is cut to be longer than it was."""
        note = mister_fritz._LEFT_OUT_SINCE
        for budget, long in ((1000, 1000), (1, 1), (3, 3)):
            with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", budget):
                for kind in (HumanMessage, AIMessage):
                    fits = kind(content="#" * (long + len(note)))
                    self.assertIs(mister_fritz._as_kept(fits), fits)
                    over = kind(content="#" * (long + len(note)) + "$", id="7", additional_kwargs={"gw2": True})
                    short = mister_fritz._as_kept(over)
                    self.assertEqual(len(short.content), long + len(note))
                    self.assertEqual(short.content.endswith("$"), budget == 1000)
                    self.assertEqual((short.id, short.additional_kwargs, type(short)), ("7", {"gw2": True}, kind))
                    parts = kind(content=[{"type": "text", "text": "y" * 9000}])
                    self.assertIs(mister_fritz._as_kept(parts), parts)

    def test_a_long_answer_of_his_ends_nothing_either(self):
        long = [*_thread(1), AIMessage(content="w" * 9000, id="a"), HumanMessage(content="go on", id="now")]
        self.assertEqual(self._begins(long, 1000)[-1][0], "h0")


class TestExecutorInputs(unittest.TestCase):
    """What the executor actually hands the model."""

    def _state(self, messages, **over):
        state = {
            "messages": messages, "image_paths": [], "user_image_paths": [],
            "original_request": "", "plan": [], "current_step": 0,
            "step_results": [],
        }
        state.update(over)
        return state

    def test_simple_mode_passes_the_window_with_roles(self):
        msgs = _thread(2) + [HumanMessage(content="and now?", id="h9")]
        agent = _RecordingAgent()
        _run_executor(self._state(msgs), agent)
        sent = agent.seen["messages"]
        self.assertEqual(sent[0][0], "system")
        # Speaker roles survive — this is what the AIMessage fix bought.
        self.assertEqual([m.type for m in sent[1:]],
                         ["human", "ai", "human", "ai", "human"])

    def test_turn_framing_is_applied_to_the_current_turn_only(self):
        """The framing is an instruction about THIS turn. Replaying it on older
        turns spent context on boilerplate and carried stale per-turn
        instructions (e.g. voice mode's "30 words or less") forward."""
        older = HumanMessage(content="first question", id="h1",
                             additional_kwargs={"ctx": "User is speaking from Discord. "
                                                       "Please answer in 30 words or less."})
        current = HumanMessage(content="second question", id="h2",
                               additional_kwargs={"ctx": "User is texting from Discord (User ID: alice)"})
        agent = _RecordingAgent()
        _run_executor(self._state([older, AIMessage(content="ok", id="a1"), current]), agent)
        sent = agent.seen["messages"]
        bodies = [m.content for m in sent[1:] if not isinstance(m, tuple)]
        # The old turn is replayed as the user's actual words, unwrapped.
        self.assertEqual(bodies[0], "first question")
        self.assertNotIn("30 words or less", bodies[0])
        # The current turn carries its framing.
        self.assertIn("Context:", bodies[-1])
        self.assertIn("User is texting from Discord (User ID: alice)", bodies[-1])
        self.assertIn("second question", bodies[-1])

    def test_message_without_ctx_is_passed_through_unchanged(self):
        """Fritz's own replies, and anything checkpointed before ctx existed."""
        msgs = [HumanMessage(content="plain old turn", id="h1")]
        agent = _RecordingAgent()
        _run_executor(self._state(msgs), agent)
        bodies = [m.content for m in agent.seen["messages"][1:] if not isinstance(m, tuple)]
        self.assertEqual(bodies, ["plain old turn"])

    def test_simple_mode_does_not_duplicate_the_latest_turn(self):
        # history[-1] IS the current turn; appending a ("user", ...) entry too
        # would ask the question twice.
        msgs = _thread(1) + [HumanMessage(content="unique-marker-42", id="h9")]
        agent = _RecordingAgent()
        _run_executor(self._state(msgs), agent)
        rendered = [m if isinstance(m, tuple) else m.content
                    for m in agent.seen["messages"]]
        occurrences = sum(1 for m in rendered
                          if isinstance(m, str) and "unique-marker-42" in m)
        self.assertEqual(occurrences, 1)

    def test_simple_mode_returns_ai_message_not_bare_string(self):
        # Regression guard for the add_messages coercion bug: a bare str is
        # stored as a HumanMessage, making the transcript unreadable.
        agent = _RecordingAgent()
        result = _run_executor(
            self._state([HumanMessage(content="hi", id="h1")]), agent)
        self.assertIsInstance(result["messages"][0], AIMessage)

    def test_zero_budget_reproduces_the_old_single_message_input(self):
        # The rollback contract: HISTORY_TOKEN_BUDGET=0 must be byte-identical
        # to pre-window behaviour, with no deploy required.
        msgs = _thread(2) + [HumanMessage(content="latest turn", id="h9")]
        agent = _RecordingAgent()
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", 0):
            _run_executor(self._state(msgs), agent)
        sent = agent.seen["messages"]
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0][0], "system")
        self.assertIs(sent[1], msgs[-1])

    def test_oversized_latest_message_still_reaches_the_model(self):
        # The window is [] here; the executor must fall back rather than send
        # a system-prompt-only input.
        msgs = [HumanMessage(content="z" * 100000, id="h1")]
        agent = _RecordingAgent()
        _run_executor(self._state(msgs), agent)
        sent = agent.seen["messages"]
        self.assertEqual(len(sent), 2)
        self.assertIs(sent[1], msgs[0])

    def test_no_message_at_all_is_not_a_system_prompt_alone(self):
        agent = _RecordingAgent()
        _run_executor(self._state([]), agent)
        self.assertEqual(agent.seen["messages"][1:], [("user", "")])


class TestHeKnowsWhatTimeItIs(unittest.TestCase):
    """Nothing told him, and last night's "good night" stood right above
    this morning's "good morning"."""

    NOW = datetime.datetime(2026, 12, 25, 2, 55, tzinfo=datetime.timezone.utc)

    def setUp(self):
        clock = MagicMock(wraps=datetime.datetime)
        clock.now.side_effect = lambda zone=None: self.NOW.astimezone(zone)
        clock.fromisoformat = datetime.datetime.fromisoformat
        for target, name, value in ((mister_fritz, "datetime", MagicMock(datetime=clock, timezone=datetime.timezone, timedelta=datetime.timedelta)),
                                    (mister_fritz.fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"),
                                    (mister_fritz, "get_user_profile", lambda user_id: self.profile)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.profile = {}

    def _told(self, *ago, scheduled=False, by=None, asked="Good morning.", beside="") -> str:
        """With messages of theirs so many minutes `ago`, the newest last."""
        said = [HumanMessage(content="x", additional_kwargs={
            "ts": (self.NOW - datetime.timedelta(minutes=m)).isoformat(timespec="seconds"), **({"by": by} if by else {})}) for m in ago]
        return mister_fritz._when([*said, AIMessage(content="Good night.", additional_kwargs={"ts": self.NOW.isoformat()}),
                                   HumanMessage(content=asked)], "discord-1", scheduled, beside)

    TODAY = "It is Thursday 24 December 2026, 20:55 (America/Chicago)."
    AHEAD = (" The days to come: Friday 25 December, Saturday 26 December, Sunday 27 December, Monday 28 December, "
             "Tuesday 29 December, Wednesday 30 December, Thursday 31 December.")

    def test_the_day_and_the_time_where_he_keeps_it(self):
        self.assertEqual(self._told(), self.TODAY)
        self.profile = {"timezone": "somewhere warm"}
        self.assertEqual(self._told(), self.TODAY)

    def test_theirs_where_he_knows_it(self):
        self.profile = {"timezone": "Asia/Tokyo"}
        self.assertEqual(self._told(), "It is Friday 25 December 2026, 11:55 (Asia/Tokyo).")
        told = self._told(asked="What's on my calendar on Friday?")
        self.assertTrue(told.startswith("It is Friday 25 December 2026, 11:55 (Asia/Tokyo). The days to come: Saturday 26 December, "), told)
        self.assertTrue(told.endswith(", Thursday 31 December, Friday 1 January."), told)

    def test_the_days_to_come_where_one_is_spoken_of(self):
        """The model can't count them: Friday's diary was looked for on
        another day. On every message they cost it lookups of other things."""
        for asked in ("Remind me on Friday at noon.", "what's on MONDAYS?", "Anything on this week?", "a quiet weekend?", "free thurs?",
                      "Lunch on Wed, then."):
            with self.subTest(asked=asked):
                self.assertEqual(self._told(asked=asked), self.TODAY + self.AHEAD)
        for asked in ("Which character has Marauder's gear?", "Remind me tomorrow at nine.", "Is it sunny?", "Money, money.", "my friend"):
            with self.subTest(asked=asked):
                self.assertEqual(self._told(asked=asked), self.TODAY)
        self.assertEqual(self._told(asked="Remind me of this.", beside="Dinner on Friday?"), self.TODAY + self.AHEAD)
        before = [HumanMessage(content="What's on my calendar on Friday?"), AIMessage(content="Nothing, sir."), HumanMessage(content="And at noon?")]
        self.assertEqual(mister_fritz._when(before, "discord-1"), self.TODAY + self.AHEAD)
        # What he said of one himself, in passing, asks for none.
        his = [HumanMessage(content="Hello."), AIMessage(content="I trust your Friday was tolerable."), HumanMessage(content="It was.")]
        self.assertEqual(mister_fritz._when(his, "discord-1"), self.TODAY)

    def test_what_came_beside_the_message_counts(self):
        agent = _RecordingAgent()
        state = {"messages": [HumanMessage(content="Remind me of this.", additional_kwargs={"ctx": "User is texting"})],
                 "image_paths": [], "user_image_paths": []}
        for quoted, told in (("Dinner on Friday?", True), ("Dinner?", False)):
            flags = mister_fritz._TurnFlags()
            flags.quoted = quoted
            with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                    patch.object(mister_fritz, "search_memories_internal", return_value="{}"):
                executor(state, config={"metadata": {"user_id": "tester", "turn_flags": flags}})
            self.assertEqual(self.AHEAD in agent.seen["messages"][-1].content, told, quoted)

    def test_how_long_since_they_wrote(self):
        for ago, said in ((0, None), (59, None), (60, "an hour"), (89, "an hour"), (91, "2 hours"), (540, "9 hours"),
                          (47 * 60, "47 hours"), (48 * 60, "2 days"), (9 * 24 * 60, "9 days")):
            with self.subTest(minutes=ago):
                self.assertEqual(self._told(99999, ago),
                                 self.TODAY + (f" Their last message before this one in this conversation was {said} ago." if said else ""))
        self.assertEqual(self._told(540, scheduled=True), self.TODAY, "a schedule's is none of theirs")
        self.assertEqual(self._told(540, by=mister_fritz.BY_REMINDER), self.TODAY, "nor is one before")

    def test_one_from_before_messages_had_a_time(self):
        self.assertEqual(mister_fritz._when([HumanMessage(content="x"), HumanMessage(content="y")], "discord-1"), self.TODAY)
        self.assertEqual(mister_fritz._when([], ""), self.TODAY)

    def test_what_goes_wrong_costs_the_turn_nothing(self):
        with patch.object(mister_fritz, "get_user_profile", side_effect=RuntimeError("locked")):
            self.assertEqual(self._told(), self.TODAY)
        broken = HumanMessage(content="x", additional_kwargs={"ts": "yesterday"})
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            self.assertEqual(mister_fritz._when([broken, HumanMessage(content="y")], "discord-1"), "")

    def test_it_stands_first_and_only_on_the_message_he_answers(self):
        agent = _RecordingAgent()
        before = HumanMessage(content="Good night.", additional_kwargs={
            "ctx": "User is texting", "ts": (self.NOW - datetime.timedelta(hours=9)).isoformat()})
        state = {"messages": [before, AIMessage(content="Sleep well."), HumanMessage(content="Good morning.", additional_kwargs={
            "ctx": "User is texting"})], "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"):
            executor(state, config={"metadata": {"user_id": "tester"}})
            [_, first, _, last] = agent.seen["messages"]
            executor({**state}, config={"metadata": {"user_id": "tester", "surface": "scheduler"}})
        self.assertEqual(first.content, "Good night.")
        when = f"{self.TODAY} Their last message before this one in this conversation was 9 hours ago."
        self.assertIn(f"\n    Context:\n        {when}\n        User is texting\n    Question:\n", last.content)
        self.assertIn(self.TODAY, agent.seen["messages"][-1].content)
        self.assertNotIn("Their last message", agent.seen["messages"][-1].content)

    def test_its_figures_are_none_he_was_shown(self):
        """The checks of a Guild Wars 2 reply hold its figures against what he
        was shown: the 24th vouched for 24 clovers he made up."""
        said = HumanMessage(content="How many clovers have I? I had 7.", additional_kwargs={"ctx": "User is texting"})
        framed = mister_fritz._framed_for_model(said, known="They have 3 cats.", when=self.TODAY)
        self.assertIn(self.TODAY, framed.content)
        reply = AIMessage(content="You have 24 Mystic Clovers, sir.")
        _, [shown] = mister_fritz._what_it_was_shown({"messages": [framed, reply]})
        self.assertEqual([figure in shown for figure in ("24", "2026", "20:55", "I had 7", "3 cats")], [False, False, False, True, True])
        self.assertEqual(mister_fritz.gw2_tools.unsourced_counts(reply.content, [shown]), ["24"])
        self.assertNotIn("2026", mister_fritz._said_to_him(framed))
        # Nor is one told that says nothing else of where it was written.
        bare = mister_fritz._framed_for_model(HumanMessage(content="hello"), known="They have 3 cats.", when=self.TODAY)
        self.assertNotIn(self.TODAY, bare.content)

    def test_a_reply_may_say_what_day_it_is(self):
        """Told the date, he says it: "as of 24 December" was a count nothing
        gave, and the whole reply was thrown away and asked again."""
        when = (self.TODAY + self.AHEAD.replace("Thursday 31 December", "Thursday 31 December, Friday 1 January")
                + " Their last message before this one in this conversation was 19 hours ago.")
        said = HumanMessage(content="How many clovers have I?", additional_kwargs={"ctx": "User is texting"})
        framed = mister_fritz._framed_for_model(said, when=when)
        gw2 = mister_fritz.gw2_tools
        for reply, made_up in (
                ("As of 24 December, sir, you hold 7.", []), ("On December 24th, 2026 you held 7.", []),
                ("It is **24 December 2026**, 20:55: 7.", []), ("As of the 24th of December, at 8:55 pm: 7.", []),
                ("24 Dec: 7 of them.", []), ("As of 2026-12-24 you hold 7.", []), ("You last asked 19 hours ago: 7.", []),
                ("In 2026 you have found 7.", []), ("You hold 7, and it resets on Monday, 28 December.", []),
                ("On December 31st, 2026 you hold 7.", []), ("On the 1st of January, 2027, you will hold 7.", []),
                ("As of 24 December you hold 24 clovers.", ["24"]), ("You hold 2026 clovers, sir.", ["2026"]),
                ("As of 23 December you hold 7.", ["23"]), ("You hold 28 clovers.", ["28"]), ("You hold 19 clovers.", ["19"])):
            with self.subTest(reply=reply):
                answer = ToolMessage(content="Mystic Clover: 7", tool_call_id="1", name="gw2_find_item")
                its, shown = mister_fritz._what_it_was_shown({"messages": [
                    framed, AIMessage(content="", tool_calls=[{"name": "gw2_find_item", "args": {}, "id": "1"}]), answer,
                    AIMessage(content=reply)]})
                self.assertEqual(gw2.unsourced_counts(its, shown), made_up)
                self.assertEqual(gw2.unshown(its, shown), made_up)
        its, _ = mister_fritz._what_it_was_shown({"messages": [HumanMessage(content="hi"), AIMessage(content="As of 24 December.")]})
        self.assertEqual(its, "As of 24 December.", "nor is it told in a turn without the time")


class TestWhatHeKnowsGoesWithTheMessage(unittest.TestCase):
    """A model reads anew all that follows the first word that changed, and
    the tools follow the system prompt: a memory in it cost him all of his
    11,000 tokens on every message (plan 26, E2)."""

    def _turn(self, said="hello", ctx="User is typing to you at their desk", budget=4096, profile=None, **memories) -> dict:
        agent = _RecordingAgent()
        state = {"messages": [*_thread(1), HumanMessage(content=said, id="h9", additional_kwargs={"ctx": ctx} if ctx else {})],
                 "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "HISTORY_TOKEN_BUDGET", budget):
            _run_executor(state, agent, search_memories_internal=lambda *a, **k: json.dumps(memories),
                          get_user_profile=lambda *a, **k: profile or {})
        return agent.seen

    PROFILE = {"relationship_level": "trusted", "timezone": "Europe/Oslo", "communication_style": "dry",
               "interests": ["tea", "clocks"], "dislikes": ["haste"], "notes": "Works nights.", "interaction_count": 30}

    def test_the_system_prompt_is_the_same_whoever_asks_and_whatever(self):
        given = self._turn("What do I like?", memory_of_pie="They like pie.", profile=self.PROFILE)
        self.assertEqual(given["messages"][0], ("system", mister_fritz.CACHED_SYSTEM_PROMPT))
        self.assertEqual(self._turn("Good night.")["messages"][0], given["messages"][0])

    def test_all_of_it_stands_above_their_words(self):
        given = self._turn("What do I like?", memory_of_pie="They like pie.", profile=self.PROFILE)
        self.assertEqual(given["messages"][-1].content, f"""
    Notes:
        {mister_fritz.KNOWN_NOTE}
        User profile:
            Relationship with this user: trusted
            Timezone: Europe/Oslo \u2014 always pass this as timezone_name when calling get_current_time, and use it for all time/scheduling references
            Communication style: dry
            Known interests: clocks, tea
            Known dislikes: haste
            Notes: Works nights.
        What you remember of them (search_memories finds more, and the whole of one cut short):
        - They like pie.
    Context:
        User is typing to you at their desk
    Question:
        What do I like?
    """)
        # Nor is any of it on a message before.
        self.assertEqual([m.content for m in given["messages"][1:-1]], [m.content for m in _thread(1)])

    def test_a_turn_with_nothing_known_is_told_of_no_notes(self):
        given = self._turn()["messages"][-1].content
        self.assertEqual(given, "\n    Context:\n        User is typing to you at their desk\n    Question:\n        hello\n    ")

    def test_nor_need_it_say_where_they_are(self):
        given = self._turn(ctx="", tea="They take it black.")
        self.assertEqual(_notes(given), ["What you remember of them (search_memories finds more, and the whole of one cut short):",
                                         "- They take it black."])
        self.assertTrue(given["messages"][-1].content.endswith("\n    Question:\n        hello\n    "))
        self.assertNotIn("Context:", given["messages"][-1].content)

    def test_what_the_answer_must_keep_to_comes_after_their_words(self):
        self.assertEqual(mister_fritz.format_turn("hello", "At their desk", "They like pie.", "Call it.\nThen say so."), f"""
    Notes:
        {mister_fritz.KNOWN_NOTE}
        They like pie.
    Context:
        At their desk
    Question:
        hello
    Before you answer:
        Call it.
        Then say so.
    """)
        # With nothing else to say of the turn, and never as something said.
        framed = mister_fritz._framed_for_model(HumanMessage(content="hello"), rules="Call it.")
        self.assertEqual(framed.content, "\n    Question:\n        hello\n    Before you answer:\n        Call it.\n    ")
        self.assertEqual(mister_fritz._said_to_him(framed), "hello")

    def test_with_no_window_it_goes_all_the_same(self):
        given = self._turn(budget=0, tea="They take it black.")
        self.assertEqual([len(given["messages"]), _notes(given)[-1]], [2, "- They take it black."])

    def test_what_was_said_is_told_from_what_he_knew(self):
        """For the checks of what a reply names: a source in his notes is
        none that a tool gave, nor one the person named."""
        given = self._turn("And then?", memory="They do fractals of an evening.")
        [last] = given["messages"][-1:]
        self.assertIn("fractals", last.content)
        self.assertEqual(mister_fritz._said_to_him(last), self._turn("And then?")["messages"][-1].content)
        self.assertEqual(mister_fritz._said_to_him(self._turn("And then?", ctx="", memory="Fractals.")["messages"][-1]), "And then?")
        reply = AIMessage(content="It comes from fractals, sir.")
        with patch.object(mister_fritz.gw2_tools, "unsourced_sources", lambda said, sources: sources):
            self.assertEqual(mister_fritz._unsourced_sources({"messages": [last, reply]}), [mister_fritz._said_to_him(last)])
        # A figure he knew of them is one he was shown, as it ever was.
        self.assertIn(last.content, mister_fritz._what_it_was_shown({"messages": [last, reply]})[1])

    def test_a_profile_that_can_t_be_read_costs_the_turn_nothing(self):
        for broken in (RuntimeError("locked"), None):
            with patch.object(mister_fritz, "get_user_profile", side_effect=broken, return_value={"interests": 3}), \
                    patch.object(mister_fritz, "search_memories_internal", side_effect=RuntimeError("no Ollama")), \
                    self.assertLogs(mister_fritz.logger, "WARNING") as logs:
                self.assertEqual(mister_fritz._memories({"metadata": {"user_id": "a"}}, "tea"), "")
                self.assertEqual(mister_fritz._profile("a"), "" if broken else "User profile:\n    Relationship with this user: "
                                                                             "stranger\n    Known interests: 3")
            self.assertEqual(len(logs.output), 2 if broken else 1)

    def test_a_long_profile_is_cut(self):
        """To the newest of it, and he is told where the rest is."""
        with patch.object(mister_fritz, "get_user_profile", return_value={"interests": [f"interest {i}" for i in range(200)]}):
            head, _, line = mister_fritz._profile("a").split("\n")
        self.assertEqual(head, "User profile (search_memories finds the whole of what is cut short):")
        self.assertLess(len(line), mister_fritz.PROFILE_LINE_CHARS + 30)
        self.assertRegex(line, r"^    Known interests: interest 199, interest 198, .*\u2026$")


class TestTheMemoriesThatComeUnasked(unittest.TestCase):
    """They fit the room there is beside a message, nearest first."""

    HEAD = "What you remember of them (search_memories finds more, and the whole of one cut short):"

    def _lines(self, *memories, room=1500) -> list[str]:
        self.asked = []

        def search(config, query, **how):
            self.asked.append((config["metadata"]["user_id"], query, how))
            return json.dumps({f"m{i}": what for i, what in enumerate(memories)})
        with patch.object(mister_fritz, "search_memories_internal", search), \
                patch.object(mister_fritz, "MEMORY_INJECT_MAX_CHARS", room), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            said = mister_fritz._memories({"metadata": {"user_id": "discord-1"}}, "a word")
        self.cut = [c.args[0] for c in counted.call_args_list] == ["memory_inject_truncated"]
        head, *lines = said.split("\n")
        self.assertEqual(head, self.HEAD if lines else "")
        self.assertLessEqual(len("\n".join(lines)), room)
        return lines

    def test_so_many_and_no_more_are_asked_for(self):
        self.assertEqual(self._lines("They like pie."), ["- They like pie."])
        self.assertEqual((self.asked, self.cut), ([("discord-1", "a word", {"nearest": mister_fritz.MEMORIES_A_TURN})], False))
        self.assertEqual((self._lines(), self.cut), ([], False), "no line that says there are some")

    def test_one_said_twice_is_told_once(self):
        self.assertEqual(self._lines("They like pie.", "They like  pie."), ["- They like pie."])

    def test_a_long_one_is_cut_at_a_word_and_leaves_room_for_the_rest(self):
        """A conversation's summary is longer than all the room there is, and
        was once dropped for it, and once left no room for the others."""
        long, short = self._lines("Summary made at noon \r\n " + "a word of it " * 300, "They like pie.")
        self.assertEqual(short, "- They like pie.")
        self.assertTrue(long.startswith("- Summary made at noon a word of it "))
        self.assertRegex(long, r" (?:a|word|of|it)\u2026$")
        self.assertTrue(560 < len(long) <= 602, len(long))
        self.assertTrue(self.cut)
        self.assertEqual(self._lines("v" * 9000), ["- " + "v" * 599 + "\u2026"], "one word is cut where it must be")

    def test_what_doesn_t_fit_gives_way_to_the_shorter_behind_it(self):
        lines = self._lines("a" * 550, "b" * 550, "c" * 550, "They like pie.")
        self.assertEqual([line[2] for line in lines], ["a", "b", "T"])
        self.assertTrue(self.cut)

    def test_the_room_is_never_passed(self):
        for room in (0, 1, 40, 500, 1500, 4000):
            with self.subTest(room=room):
                self._lines(*("v" * n for n in (3, 30, 300, 3000)), room=room)

    def _stopped_or_not(self, search, stopped):
        with patch.object(mister_fritz, "search_memories_internal", search):
            return mister_fritz._memories({"metadata": {"user_id": "discord-1", "cancel_event": stopped}}, "a word")

    def test_a_stop_ends_the_look_for_them(self):
        """Ollama is asked for it before the model is, and may hang on it:
        Stop did nothing until it answered."""
        stopped, let_go = threading.Event(), threading.Event()
        self.addCleanup(let_go.set)

        def hangs(*_, **__):
            stopped.set()
            let_go.wait(20)
            return json.dumps({"m": "They like pie."})
        began = time.monotonic()
        self.assertEqual(self._stopped_or_not(hangs, stopped), "")
        self.assertLess(time.monotonic() - began, 5)

    def test_one_that_can_be_stopped_and_isnt_has_them(self):
        said = self._stopped_or_not(lambda *_, **__: json.dumps({"m": "They like pie."}), threading.Event())
        self.assertEqual(said, f"{self.HEAD}\n- They like pie.")
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            self.assertEqual(self._stopped_or_not(MagicMock(side_effect=RuntimeError("no Ollama")), threading.Event()), "")
        self.assertIn("no Ollama", logs.output[0])

    def test_no_words_of_theirs_or_nobody_known_asks_nothing(self):
        with patch.object(mister_fritz, "search_memories_internal", side_effect=AssertionError("asked")):
            self.assertEqual(mister_fritz._memories({"metadata": {"user_id": "discord-1"}}, ""), "")
            self.assertEqual(mister_fritz._memories({"metadata": {}}, "a word"), "")


class TestChunkText(unittest.TestCase):
    """ChatOllama emits str content today, but langchain-core v1 can make it a
    list of content blocks. `.text` normalises both."""

    def test_str_content_returned(self):
        self.assertEqual(mister_fritz._chunk_text(AIMessageChunk(content="hi")), "hi")

    def test_text_property_is_preferred(self):
        msg = MagicMock()
        msg.text = "from text"
        msg.content = "from content"
        self.assertEqual(mister_fritz._chunk_text(msg), "from text")

    def test_callable_text_is_invoked(self):
        msg = MagicMock()
        msg.text = lambda: "called"
        msg.content = "ignored"
        self.assertEqual(mister_fritz._chunk_text(msg), "called")

    def test_list_content_returns_empty_string(self):
        msg = MagicMock()
        msg.text = None
        msg.content = [{"type": "text", "text": "block"}]
        self.assertEqual(mister_fritz._chunk_text(msg), "")


class TestDeltaEmitter(unittest.TestCase):
    """The contract: streaming_callback(delta, accumulated, restart)."""

    def setUp(self):
        self.calls = []

    def _emitter(self, min_chars=1):
        return mister_fritz._DeltaEmitter(
            lambda d, a, r: self.calls.append((d, a, r)), min_chars=min_chars)

    def test_single_segment_emits_delta_and_accumulated(self):
        em = self._emitter()
        em.feed("Very", segment_id="s1")
        em.feed(" well", segment_id="s1")
        em.feed(", sir.", segment_id="s1")
        self.assertEqual(self.calls, [
            ("Very", "Very", True),
            (" well", "Very well", False),
            (", sir.", "Very well, sir.", False),
        ])
        # The invariant the whole design rests on.
        self.assertEqual("".join(d for d, _, _ in self.calls), self.calls[-1][1])

    def test_new_segment_resets_accumulator_and_flags_restart(self):
        # The preamble-then-tool-call-then-answer case, verified to happen for
        # real: the two halves arrive under different chunk ids.
        em = self._emitter()
        em.feed("Let me look. ", segment_id="turn1")
        em.feed("I found it sir.", segment_id="turn2")
        self.assertEqual(self.calls, [
            ("Let me look. ", "Let me look. ", True),
            ("I found it sir.", "I found it sir.", True),
        ])

    def test_min_chars_buffers_until_threshold(self):
        em = self._emitter(min_chars=5)
        em.feed("a", segment_id="s")
        em.feed("a", segment_id="s")
        em.feed("a", segment_id="s")
        self.assertEqual(self.calls, [])
        em.feed("bb", segment_id="s")
        self.assertEqual(self.calls, [("aaabb", "aaabb", True)])

    def test_flush_emits_sub_threshold_tail(self):
        # Without this the last few characters of every reply are stranded.
        em = self._emitter(min_chars=100)
        em.feed("short tail", segment_id="s")
        self.assertEqual(self.calls, [])
        em.flush()
        self.assertEqual(self.calls, [("short tail", "short tail", True)])

    def test_flush_is_a_noop_when_buffer_empty(self):
        em = self._emitter()
        em.flush()
        em.feed("x", segment_id="s")
        em.flush()
        self.assertEqual(len(self.calls), 1)

    def test_none_callback_is_a_noop(self):
        em = mister_fritz._DeltaEmitter(None)
        em.feed("anything", segment_id="s")
        em.flush()  # must not raise

    def test_empty_text_is_ignored(self):
        em = self._emitter()
        em.feed("", segment_id="s")
        self.assertEqual(self.calls, [])

    def test_callback_exception_is_swallowed(self):
        # A broken UI consumer must not kill the turn.
        def boom(d, a, r):
            raise RuntimeError("consumer exploded")
        em = mister_fritz._DeltaEmitter(boom)
        em.feed("x", segment_id="s")  # must not raise


def _chunk(text, cid):
    return AIMessageChunk(content=text, id=cid)


class TestExecutorTokenStreaming(unittest.TestCase):
    """The executor's stream loop: values drive progress, messages drive tokens."""

    def _state(self, **over):
        state = {
            "messages": [HumanMessage(content="hello", id="h1")],
            "image_paths": [], "user_image_paths": [], "original_request": "",
            "plan": [], "current_step": 0, "step_results": [],
        }
        state.update(over)
        return state

    def _run(self, script, state=None, with_callback=True):
        calls, progress = [], []
        agent = _RecordingAgent(script=script)
        metadata = {"user_id": "tester"}
        if with_callback:
            metadata["streaming_callback"] = lambda d, a, r: calls.append((d, a, r))
        metadata["progress_callback"] = progress.append
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}):
            result = executor(state or self._state(), config={"metadata": metadata})
        return agent, calls, progress, result

    def test_ai_message_chunks_become_deltas(self):
        script = [
            ("messages", (_chunk("Very", "t1"), {})),
            ("messages", (_chunk(" well", "t1"), {})),
            ("messages", (_chunk(", sir.", "t1"), {})),
            ("values", {"messages": [AIMessage(content="Very well, sir.")]}),
        ]
        _agent, calls, _p, _r = self._run(script)
        self.assertEqual([d for d, _, _ in calls], ["Very", " well", ", sir."])
        self.assertEqual([r for _, _, r in calls], [True, False, False])
        self.assertEqual(calls[-1][1], "Very well, sir.")

    def test_tool_messages_in_the_messages_stream_are_ignored(self):
        # The messages stream carries whole ToolMessages from the tools node;
        # only AIMessageChunks are LLM tokens.
        script = [
            ("messages", (ToolMessage(content="tool output", tool_call_id="c1"), {})),
            ("messages", (_chunk("real", "t1"), {})),
            ("values", {"messages": [AIMessage(content="real")]}),
        ]
        _agent, calls, _p, _r = self._run(script)
        self.assertEqual([d for d, _, _ in calls], ["real"])

    def test_new_chunk_id_restarts_the_segment(self):
        # Preamble, tool call, then the real answer under a NEW id. Without
        # restart the client would render "Let me look. I found it sir."
        script = [
            ("messages", (_chunk("Let me look. ", "t1"), {})),
            ("messages", (_chunk("I found it sir.", "t2"), {})),
            ("values", {"messages": [AIMessage(content="I found it sir.")]}),
        ]
        _agent, calls, _p, _r = self._run(script)
        self.assertEqual([r for _, _, r in calls], [True, True])
        self.assertEqual(calls[-1][1], "I found it sir.")

    def test_tool_calls_in_values_still_fire_progress_once(self):
        tool_call = {"name": "search_web", "args": {}, "id": "c1", "type": "tool_call"}
        ai = AIMessage(content="", tool_calls=[tool_call])
        script = [
            ("values", {"messages": [ai]}),
            ("values", {"messages": [ai]}),          # same tool again
            ("values", {"messages": [AIMessage(content="done")]}),
        ]
        _agent, _calls, progress, _r = self._run(script)
        # Asserted against the registry rather than a literal, so rewording a
        # notice does not fail a test that is really about de-duplication.
        self.assertEqual(progress, [mister_fritz.TOOL_NOTICES["search_web"]])
        self.assertEqual(len(progress), 1, "the same tool must notify once")

    def _told(self, *names, act_callback=True, turn_flags=None):
        """What each callback is told, in order, as a turn calls the tools
        `names` one after another (a tuple of names: called together)."""
        told = []
        calls = [AIMessage(content="", tool_calls=[{"name": n, "args": {}, "id": f"c{i}{j}", "type": "tool_call"}
                                                   for j, n in enumerate(each if isinstance(each, tuple) else (each,))])
                 for i, each in enumerate(names)]
        script = [("values", {"messages": [m]}) for m in (*calls, AIMessage(content="done"))]
        metadata = {"user_id": "tester", "progress_callback": lambda said: told.append(said)}
        if turn_flags is not None:
            metadata["turn_flags"] = turn_flags
        if act_callback:
            metadata["act_callback"] = lambda act, card: told.append((act, card))
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=_RecordingAgent(script=script)), \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}):
            executor(self._state(), config={"metadata": metadata})
        return told

    def test_an_act_comes_just_before_its_tools_notice_and_once(self):
        said = mister_fritz.TOOL_NOTICES
        self.assertEqual(self._told("search_web", "desk_note", "search_web", "roll_dice", "execute_command"),
                         [("read", None), said["search_web"], ("place", "desk"), said["desk_note"],
                          ("snap", None), said["execute_command"]])

    def test_a_picture_is_said_only_where_he_makes_them(self):
        """Called all the same where he wasn't offered it, he was said to be
        conjuring one."""
        with patch.object(mister_fritz.image_guard, "lacking", return_value=None):
            [act, said] = self._told("generate_image")
        self.assertEqual(said, mister_fritz.TOOL_NOTICES["generate_image"])
        with patch.object(mister_fritz.image_guard, "lacking", return_value="I make none."):
            self.assertEqual(self._told("generate_image"), [])

    def test_a_tool_refusing_guild_wars_2_is_neither_said_nor_acted(self):
        """While Guild Wars 2 is in the turn, a note, a memory, a reminder
        and the web refuse (agent_tools.GW2_REFUSING): the desk was shown
        him hop to the card for a note never left (the owner's checks,
        20 December). Other tools are said and acted as ever."""
        said = mister_fritz.TOOL_NOTICES
        for mark in ("gw2_ran", "gw2_in_view"):
            flags = mister_fritz._TurnFlags()
            setattr(flags, mark, True)
            self.assertEqual(self._told("desk_note", "save_memory", "search_web", "search_memories",
                                        turn_flags=flags),
                             [("read", None), said["search_memories"]], mark)
        # A gw2 tool called beside one: that one refuses too.
        self.assertEqual(self._told(("gw2_account", "desk_note")),
                         [("read", None), said["gw2_account"]])
        # So do these, with somebody else's words in the turn, and Google's.
        flags = mister_fritz._TurnFlags()
        flags.quoted, flags.read_the_web = "Six o'clock?", True
        self.assertEqual(agent_tools.QUOTED_REFUSING, {"desk_note", "save_memory"})
        with patch.object(mister_fritz.google_mcp, "is_tool", lambda name: name == "roll_dice"), \
                patch.dict(mister_fritz.TOOL_NOTICES, roll_dice="Looking at your mail."):
            self.assertEqual(self._told("desk_note", "save_memory", "roll_dice", "search_documents", "search_web",
                                        turn_flags=flags), [("read", None), said["search_web"]])
        # The owner's documents he would look in, were they everybody's.
        # (Not offered them here, for the turn to be the recording agent's.)
        with patch.multiple(mister_fritz.fritz_utils, DOCUMENTS_SHARED=True, may_search_documents=lambda who: False):
            self.assertEqual(self._told("search_documents", turn_flags=flags), [("read", None), said["search_documents"]])
        # And these, once the turn has read their Google.
        flags = mister_fritz._TurnFlags()
        flags.untrusted = True
        self.assertEqual(self._told(*sorted(agent_tools.READ_REFUSING), "read_file", turn_flags=flags),
                         [("read", None), said["read_file"]])
        self.assertLessEqual(agent_tools.READ_REFUSING, set(said))
        with patch.object(mister_fritz.google_mcp, "unasked", side_effect=lambda flags, kept: kept == "") as unasked:
            self.assertEqual(self._told("save_memory", "desk_note", "write_file", turn_flags=mister_fritz._TurnFlags()),
                             [("write", None), said["write_file"]], "nor what repeats them, later")
        self.assertEqual(unasked.call_count, 2)
        # With no Guild Wars 2 in the turn, each as before.
        self.assertEqual(self._told("desk_note", "save_memory", turn_flags=mister_fritz._TurnFlags()),
                         [("place", "desk"), said["desk_note"], ("write", None), said["save_memory"]])

    def test_each_tool_refusing_guild_wars_2_refuses_it_and_has_a_notice(self):
        self.assertEqual(agent_tools.GW2_REFUSING, frozenset({
            "scrape_web", "search_web", "save_memory", "schedule_message", "desk_note",
            "relay_message"}))
        self.assertLessEqual(agent_tools.GW2_REFUSING, set(mister_fritz.TOOL_NOTICES))
        source = inspect.getsource(agent_tools)
        self.assertEqual(source.count("if gw2_tools.in_this_turn(config):"), len(agent_tools.GW2_REFUSING))

    def test_a_notice_needs_no_act_nor_anyone_to_tell_it_to(self):
        self.assertEqual(self._told("search_web", act_callback=False), [mister_fritz.TOOL_NOTICES["search_web"]])
        with patch.dict(mister_fritz.TOOL_ACTS, clear=True):
            self.assertEqual(self._told("search_web"), [mister_fritz.TOOL_NOTICES["search_web"]])

    def test_each_tool_with_a_notice_has_an_act_the_desk_knows(self):
        acts = mister_fritz.TOOL_ACTS
        self.assertEqual(set(acts), set(mister_fritz.TOOL_NOTICES))
        self.assertLessEqual(set(acts.values()), set(typing.get_args(companion_protocol.ToolAct)))
        # A card for each tool that places something, and for no other.
        self.assertEqual(set(mister_fritz.TOOL_CARDS), {tool for tool, act in acts.items() if act == "place"})
        self.assertLessEqual(set(mister_fritz.TOOL_CARDS.values()), widgets.WIDGETS)

    def test_requests_values_and_messages_when_a_callback_is_present(self):
        script = [("values", {"messages": [AIMessage(content="x")]})]
        agent, _c, _p, _r = self._run(script)
        self.assertEqual(agent.stream_mode, ["values", "messages"])

    def test_requests_values_only_without_a_callback(self):
        # Still a LIST — a bare string would change the payload shape and the
        # loop's tuple unpacking would blow up.
        script = [("values", {"messages": [AIMessage(content="x")]})]
        agent, _c, _p, _r = self._run(script, with_callback=False)
        self.assertEqual(agent.stream_mode, ["values"])

    def test_chunks_below_the_threshold_are_coalesced_then_flushed(self):
        """STREAM_MIN_CHARS buffers small chunks so a 40-token/s stream does
        not schedule 40 cross-thread hops per second.

        The old version of this test asserted only that the tail arrived,
        which is true at ANY threshold — so it passed even with the buffering
        disabled entirely. Counting the CALLS is what distinguishes them.
        """
        script = [
            ("messages", (_chunk("a", "t1"), {})),
            ("messages", (_chunk("b", "t1"), {})),
            ("messages", (_chunk("c", "t1"), {})),
            ("values", {"messages": [AIMessage(content="abc")]}),
        ]
        with patch.object(mister_fritz, "STREAM_MIN_CHARS", 999):
            _agent, buffered, _p, _r = self._run(script)
        with patch.object(mister_fritz, "STREAM_MIN_CHARS", 1):
            _agent, unbuffered, _p, _r = self._run(script)

        # Buffered: one flush at the end. Unbuffered: one call per chunk.
        self.assertEqual(len(buffered), 1,
                         "chunks were not coalesced — the threshold is inert")
        self.assertEqual(len(unbuffered), 3)
        # Either way the full text arrives.
        self.assertEqual("".join(d for d, _, _ in buffered), "abc")
        self.assertEqual("".join(d for d, _, _ in unbuffered), "abc")

class TestLangGraphMessagesContract(unittest.TestCase):
    """Third-party canary. Pins the exact upstream behaviour the executor
    depends on, so a langgraph / langchain-core bump fails loudly here instead
    of silently reverting streaming to nothing.

    Hermetic: a scripted BaseChatModel, no Ollama and no network.
    """

    @staticmethod
    def _build_agent():
        from typing import Iterator, Optional

        from langchain_core.callbacks import CallbackManagerForLLMRun
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
        from langchain_core.tools import tool
        from langchain.agents import create_agent

        @tool(parse_docstring=True)
        def lookup(query: str) -> str:
            """Look something up.

            Args:
                query: what to look up.
            """
            return "5"

        class ScriptedModel(BaseChatModel):
            turn: int = 0

            @property
            def _llm_type(self) -> str:
                return "scripted"

            def bind_tools(self, tools, **kw):
                return self

            def _stream(self, messages, stop=None,
                        run_manager: Optional[CallbackManagerForLLMRun] = None,
                        **kwargs) -> Iterator[ChatGenerationChunk]:
                self.turn += 1
                if self.turn == 1:
                    for piece in ["Let ", "me ", "look. "]:
                        c = ChatGenerationChunk(message=AIMessageChunk(content=piece))
                        if run_manager:
                            run_manager.on_llm_new_token(piece, chunk=c)
                        yield c
                    yield ChatGenerationChunk(message=AIMessageChunk(
                        content="",
                        tool_calls=[{"name": "lookup", "args": {"query": "x"},
                                     "id": "call_1", "type": "tool_call"}]))
                else:
                    for piece in ["I ", "found ", "it."]:
                        c = ChatGenerationChunk(message=AIMessageChunk(content=piece))
                        if run_manager:
                            run_manager.on_llm_new_token(piece, chunk=c)
                        yield c

            def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
                text = "".join(
                    c.message.content for c in self._stream(messages, stop, run_manager))
                return ChatResult(generations=[ChatGeneration(
                    message=AIMessage(content=text))])

        return create_agent(ScriptedModel(), tools=[lookup])

    def setUp(self):
        self.agent = self._build_agent()
        self.inputs = {"messages": [("system", "terse"), ("user", "go")]}

    def test_list_stream_mode_yields_mode_payload_tuples(self):
        for item in self.agent.stream(self.inputs, stream_mode=["values", "messages"]):
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)

    def test_one_element_list_still_yields_tuples(self):
        # Why the executor always passes a list, even for values-only.
        first = next(iter(self.agent.stream(self.inputs, stream_mode=["values"])))
        self.assertIsInstance(first, tuple)
        self.assertEqual(first[0], "values")

    def test_bare_string_yields_raw_payloads(self):
        # The shape the executor must NOT ask for.
        first = next(iter(self.agent.stream(self.inputs, stream_mode="values")))
        self.assertNotIsInstance(first, tuple)

    def test_messages_mode_emits_ai_message_chunks(self):
        chunks = [p[0] for m, p in
                  self.agent.stream(self.inputs, stream_mode=["values", "messages"])
                  if m == "messages" and isinstance(p[0], AIMessageChunk)]
        self.assertGreaterEqual(len(chunks), 6)

    def test_messages_mode_also_emits_tool_messages(self):
        # Which is exactly why the executor filters on AIMessageChunk.
        from langchain_core.messages import ToolMessage as _TM
        tools = [p[0] for m, p in
                 self.agent.stream(self.inputs, stream_mode=["values", "messages"])
                 if m == "messages" and isinstance(p[0], _TM)]
        self.assertGreaterEqual(len(tools), 1)

    def test_chunk_id_is_stable_within_a_turn_and_changes_across_turns(self):
        # The free segment key the emitter uses for `restart`.
        runs = []
        for m, p in self.agent.stream(self.inputs, stream_mode=["values", "messages"]):
            if m == "messages" and isinstance(p[0], AIMessageChunk):
                if not runs or runs[-1] != p[0].id:
                    runs.append(p[0].id)
        self.assertEqual(len(runs), 2, "preamble and answer must be separate segments")


class TestGraphShape(unittest.TestCase):
    """Plan mode is gone: START → executor → (summarize | END)."""

    def test_graph_has_only_executor_and_summarize(self):
        nodes = set(mister_fritz.app.get_graph().nodes)
        self.assertEqual(nodes, {"__start__", "__end__", "executor",
                                 "summarize_conversation"})

    def test_planner_and_synthesizer_are_gone(self):
        self.assertFalse(hasattr(mister_fritz, "planner"))
        self.assertFalse(hasattr(mister_fritz, "synthesizer"))
        self.assertFalse(hasattr(mister_fritz, "route_executor"))

    def test_state_has_no_vestigial_plan_fields(self):
        keys = set(mister_fritz.EnhancedState.__annotations__)
        for gone in ("plan", "current_step", "step_results", "original_request"):
            with self.subTest(field=gone):
                self.assertNotIn(gone, keys)

    def test_should_continue_routes_on_the_threshold(self):
        under = {"messages": ["m"] * (mister_fritz.SUMMARIZE_THRESHOLD)}
        over = {"messages": ["m"] * (mister_fritz.SUMMARIZE_THRESHOLD + 1)}
        self.assertEqual(mister_fritz.should_continue(under), "__end__")
        self.assertEqual(mister_fritz.should_continue(over), "summarize_conversation")


class TestMemoryKey(unittest.TestCase):
    """Replaces a full 20B round trip whose only output was a label string."""

    def test_builds_a_memory_of_slug(self):
        key = mister_fritz._make_memory_key(
            "Summary made at 2026\r\n The user discussed the pie incident at length")
        self.assertTrue(key.startswith("memory_of_"))
        self.assertIn("pie", key)

    def test_skips_the_timestamp_preamble(self):
        key = mister_fritz._make_memory_key(
            "Summary made at 2026-08-14T10:00:00\r\n They like tea")
        self.assertNotIn("2026", key)

    def test_is_bounded(self):
        key = mister_fritz._make_memory_key("word " * 200)
        self.assertLessEqual(len(key), 64)

    def test_handles_empty_and_punctuation_only(self):
        self.assertEqual(mister_fritz._make_memory_key(""), "memory_of_conversation")
        self.assertEqual(mister_fritz._make_memory_key("!!! ???"), "memory_of_conversation")

    def test_makes_no_network_call(self):
        # The point of the change: no model is consulted for a label.
        with patch.object(mister_fritz, "ollama_instance") as m:
            mister_fritz._make_memory_key("something happened")
        m.invoke.assert_not_called()


class TestOffPathSummarisation(unittest.TestCase):
    """The reply used to block behind three LLM calls, two on the 20B model."""

    def setUp(self):
        # The in-flight guard is keyed per user and module-global. A worker
        # still draining from a previous test would make the next one's
        # summarisation correctly SKIP, which looks like a failure.
        with mister_fritz._summarize_lock:
            mister_fritz._summarize_inflight.clear()
        # Distinct user per test, so even a straggler cannot collide.
        self._user = f"user_{self._testMethodName[:24]}"
        # The threads here are five messages long: a trim keeps two of those.
        short = patch.object(mister_fritz, "SUMMARIZE_THRESHOLD", 4)
        short.start()
        self.addCleanup(short.stop)

    def tearDown(self):
        with mister_fritz._summarize_lock:
            mister_fritz._summarize_inflight.clear()

    def _await_worker(self, timeout=5):
        """Block until the background summariser has fully finished.

        Called INSIDE the patch context. A worker that outlives its patches
        would otherwise wander into the next test's mocks — which is exactly
        how a passing suite starts reporting phantom calls.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with mister_fritz._summarize_lock:
                if self._user not in mister_fritz._summarize_inflight:
                    return True
            time.sleep(0.01)
        return False

    def _state(self, n=5):
        return {"messages": [HumanMessage(content=f"m{i}", id=f"h{i}")
                             for i in range(n)],
                "image_paths": [], "user_image_paths": []}

    def _config(self):
        return {"metadata": {"user_id": self._user, "thread_id": self._user}}

    def test_llm_calls_happen_off_the_graph_thread(self):
        # Asserting "not yet called" would be racy — the worker can legitimately
        # win. What matters is WHERE the call runs: not on the thread the graph
        # (and therefore the user's reply) is waiting on.
        graph_thread = threading.get_ident()
        seen = {}
        done = threading.Event()

        def record(*a, **k):
            seen["thread"] = threading.get_ident()
            done.set()
            return MagicMock(content="a summary")

        with patch.object(mister_fritz, "ollama_instance") as thinking, \
             patch.object(mister_fritz, "fast_ollama_instance"), \
             patch.object(mister_fritz, "add_memory"), \
             patch.object(mister_fritz, "update_user_profile"):
            thinking.invoke.side_effect = record
            result = mister_fritz.summarize_conversation(self._state(), self._config())
            self.assertTrue(done.wait(timeout=5), "summariser never ran")
            self.assertTrue(self._await_worker(), "worker did not finish")

        self.assertNotEqual(seen["thread"], graph_thread)
        # The trim is what the node actually returns, and it stays synchronous.
        self.assertTrue(all(type(m).__name__ == "RemoveMessage"
                            for m in result["messages"]))

    def test_the_node_returns_before_the_summary_finishes(self):
        # The latency win: the reply is not gated on the 20B call.
        release = threading.Event()
        started = threading.Event()

        def slow(*a, **k):
            started.set()
            release.wait(timeout=5)
            return MagicMock(content="s")

        with patch.object(mister_fritz, "ollama_instance") as thinking, \
             patch.object(mister_fritz, "fast_ollama_instance"), \
             patch.object(mister_fritz, "add_memory"), \
             patch.object(mister_fritz, "update_user_profile"):
            thinking.invoke.side_effect = slow
            began = time.monotonic()
            result = mister_fritz.summarize_conversation(self._state(), self._config())
            elapsed = time.monotonic() - began
            self.assertTrue(started.wait(timeout=5))
            release.set()
            self.assertTrue(self._await_worker(), "worker did not finish")
        self.assertLess(elapsed, 1.0, "node blocked on the summariser")
        self.assertTrue(result["messages"])

    def test_trim_leaves_the_last_two_messages(self):
        """The trim runs AFTER the executor appended its reply, so keeping only
        the last message left a lone AIMessage — and the next turn opened its
        history window on an answer with no question attached. That is the same
        amnesia the window exists to fix, arriving every SUMMARIZE_THRESHOLD
        messages."""
        state = self._state(n=5)
        with patch.object(mister_fritz, "_summarize_and_profile"):
            result = mister_fritz.summarize_conversation(state, self._config())
        removed = {m.id for m in result["messages"]}
        survivors = [m.id for m in state["messages"] if m.id not in removed]
        self.assertEqual(survivors, ["h3", "h4"])

    def test_the_surviving_pair_is_a_real_exchange(self):
        """Same rule against a realistic alternating transcript: what is left
        behind is a question and its answer, not a dangling half."""
        state = {"messages": _thread(3), "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "_summarize_and_profile"):
            result = mister_fritz.summarize_conversation(state, self._config())
        removed = {m.id for m in result["messages"]}
        survivors = [m for m in state["messages"] if m.id not in removed]
        self.assertEqual([m.type for m in survivors], ["human", "ai"])

    def test_trim_is_a_no_op_on_a_thread_shorter_than_one_exchange(self):
        state = self._state(n=1)
        with patch.object(mister_fritz, "_summarize_and_profile"):
            result = mister_fritz.summarize_conversation(state, self._config())
        self.assertEqual(result["messages"], [])

    def test_sync_mode_runs_inline(self):
        # The rollback lever: SUMMARIZE_ASYNC=false restores the old ordering.
        with patch.object(mister_fritz, "SUMMARIZE_ASYNC", False), \
             patch.object(mister_fritz, "_summarize_and_profile") as work:
            mister_fritz.summarize_conversation(self._state(), self._config())
        work.assert_called_once()

    def test_concurrent_turns_do_not_stack_summaries(self):
        # Rapid-fire turns would otherwise run several 20B summaries of nearly
        # the same transcript at once.
        release = threading.Event()
        started = threading.Event()

        def slow(*a, **k):
            started.set()
            release.wait(timeout=5)

        with patch.object(mister_fritz, "_summarize_and_profile",
                          side_effect=slow) as work:
            mister_fritz.summarize_conversation(self._state(), self._config())
            self.assertTrue(started.wait(timeout=5))
            # Second turn while the first is still in flight.
            mister_fritz.summarize_conversation(self._state(), self._config())
            release.set()
            self.assertTrue(self._await_worker(), "worker did not finish")
        # One summary, not two, despite two threshold crossings.
        self.assertEqual(work.call_count, 1)

    def test_worker_failure_does_not_break_the_node(self):
        with patch.object(mister_fritz, "SUMMARIZE_ASYNC", False), \
             patch.object(mister_fritz, "ollama_instance") as thinking:
            thinking.invoke.side_effect = RuntimeError("ollama down")
            result = mister_fritz.summarize_conversation(self._state(), self._config())
        # The trim still happened; the turn is not lost to a summariser failure.
        self.assertTrue(result["messages"])


class TestProfileSignalsSchema(unittest.TestCase):
    def test_schema_has_the_expected_fields(self):
        fields = set(mister_fritz.ProfileSignals.model_fields)
        self.assertEqual(fields, {"communication_style", "interests",
                                  "dislikes", "notes"})

    def test_defaults_are_empty_not_none(self):
        # An absent field must mean "no evidence", not a null the profile
        # writer then has to defend against.
        s = mister_fritz.ProfileSignals()
        self.assertEqual(s.communication_style, "")
        self.assertEqual(s.interests, [])
        self.assertEqual(s.dislikes, [])

    def test_extraction_uses_structured_output(self):
        captured = {}

        def fake_structured(schema):
            captured["schema"] = schema
            m = MagicMock()
            m.invoke.return_value = mister_fritz.ProfileSignals(interests=["tea"])
            return m

        with patch.object(mister_fritz, "ollama_instance") as thinking, \
             patch.object(mister_fritz, "fast_ollama_instance") as fast, \
             patch.object(mister_fritz, "add_memory"), \
             patch.object(mister_fritz, "update_user_profile") as upd:
            thinking.invoke.return_value = MagicMock(content="a summary")
            fast.with_structured_output = fake_structured
            mister_fritz._summarize_and_profile(
                [HumanMessage(content="hi", id="h")], "alice")
        self.assertIs(captured["schema"], mister_fritz.ProfileSignals)
        upd.assert_called_once()
        self.assertEqual(upd.call_args.args[1]["interests"], ["tea"])


class TestCheckpointStoresWhatTheUserSaid(unittest.TestCase):
    """The transcript holds the user's words, not the prompt scaffolding.

    ask_stuff used to checkpoint the fully-framed prompt, so /chat rendered
    "Context: User is texting from Discord (User ID: nick) Question: …" as the
    user's own message on every reload.
    """

    def _captured_inputs(self, text, source=None, **kwargs):
        captured = {}

        def _fake_stream(payload, config, **_kw):
            captured["inputs"] = payload
            return iter(())

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
             patch.object(mister_fritz.app, "get_state") as get_state:
            get_state.return_value = MagicMock(values={"messages": []})
            mister_fritz.ask_stuff(
                text, source or mister_fritz.MessageSource.DISCORD_TEXT,
                "discord-1", display_name="nick", **kwargs)
        return captured["inputs"]

    def test_content_is_the_raw_user_text(self):
        inputs = self._captured_inputs("what is dirtying my git status?")
        msg = inputs["messages"][0]
        self.assertEqual(msg.content, "what is dirtying my git status?")
        self.assertNotIn("Context:", msg.content)
        self.assertNotIn("User ID", msg.content)

    def test_framing_travels_in_additional_kwargs(self):
        inputs = self._captured_inputs("hello")
        kw = inputs["messages"][0].additional_kwargs
        self.assertIn("User is texting from Discord", kw["ctx"])
        self.assertIn("nick", kw["ctx"])
        self.assertIn("ts", kw)

    def test_where_he_can_set_no_reminder_he_is_told(self):
        """He has no tool for one there, and might say that it was set."""
        manager = MagicMock()
        for surface, channel, schedules, told in (
                ("discord", None, None, "None is set, ask in a message on Discord"), ("discord", None, manager, "their direct messages are shut"),
                ("telegram", None, None, "nowhere else either"), ("web", None, manager, "Discord, or their desk"),
                ("discord", 5, manager, None), ("desk", None, manager, None), ("scheduler", 5, None, None), (None, None, None, None)):
            with self.subTest(surface=surface, channel=channel, told=told):
                ctx = self._captured_inputs("remind me at nine", surface=surface, channel_id=channel,
                                            schedule_manager=schedules)["messages"][0].additional_kwargs["ctx"]
                self.assertEqual("You can set no reminder here." in ctx, told is not None)
                self.assertNotIn("{", ctx)
                offered = mister_fritz._offered_to({"user_id": "discord-1", "surface": surface, "channel_id": channel,
                                                    "schedule_manager": schedules})
                if surface not in ("scheduler", None):
                    self.assertEqual("schedule_message" in offered.tools, told is None)

    def test_where_others_read_it_he_is_told(self):
        """In a Telegram group, and where a schedule posts to a channel, what
        he remembers of somebody went with the turn and nothing said so."""
        for surface, private, about, told in (
                ("telegram", False, None, True), ("telegram", True, None, False), ("scheduler", False, None, True),
                ("scheduler", True, None, False), ("desk", True, None, False), ("web", True, None, False),
                ("discord", False, "This is the channel: others there have your answer too.", False),
                ("somewhere new", None, None, True)):
            with self.subTest(surface=surface, private=private):
                ctx = self._captured_inputs("what is on?", surface=surface, private=private,
                                            about=about)["messages"][0].additional_kwargs["ctx"]
                self.assertEqual(mister_fritz.OTHERS_READ_IT in ctx, told)

    def test_the_owners_web_chat_is_told_where_to_ask_for_their_mail(self):
        google = {"GOOGLE_MCP_ENABLED": True, "ROOT_USER": "discord-1"}
        for surface, settings, told in (("web", google, True), ("desk", google, False), ("web", {**google, "GOOGLE_WEB_ENABLED": True}, False),
                                        ("web", {**google, "ROOT_USER": "discord-2"}, False), ("web", {"ROOT_USER": "discord-1"}, False)):
            with self.subTest(surface=surface, settings=settings), patch.multiple(fritz_utils, **settings):
                ctx = self._captured_inputs("any mail?", surface=surface, private=True)["messages"][0].additional_kwargs["ctx"]
                self.assertEqual(mister_fritz.NO_GOOGLE in ctx, told)

    def test_a_schedules_turn_is_gone_through_for_no_facts(self):
        """Its words are the same each time: a daily one was learnt from daily.
        Nor is one he kept something of himself."""
        def stream(payload, config, **_):
            config["metadata"]["turn_flags"].remembered = self.kept
            yield {"messages": [AIMessage(content="The bins, sir.")]}
        for surface, self.kept, learns in (("discord", False, True), ("scheduler", False, False), ("discord", True, False)):
            with self.subTest(surface=surface, kept=self.kept), patch.object(mister_fritz.app, "stream", side_effect=stream), \
                    patch.object(mister_fritz, "extract_memories_background") as extract:
                mister_fritz.ask_stuff("the bins", mister_fritz.MessageSource.LOCAL, "discord-1", surface=surface)
            self.assertEqual(extract.called, learns)

    def test_a_reminder_is_kept_as_one(self):
        """Nobody typed it, so no later turn is told they asked it."""
        for surface, by in (("scheduler", mister_fritz.BY_REMINDER), ("discord", None)):
            kw = self._captured_inputs("the bins", surface=surface)["messages"][0].additional_kwargs
            self.assertEqual(kw.get("by"), by)

    def test_voice_terseness_does_not_enter_the_transcript(self):
        """A DISCORD_VOICE turn's "30 words or less" is an instruction for that
        turn. Stored in the content it would replay into every later text
        reply through the history window."""
        inputs = self._captured_inputs(
            "how are you", source=mister_fritz.MessageSource.DISCORD_VOICE)
        msg = inputs["messages"][0]
        self.assertEqual(msg.content, "how are you")
        self.assertIn("30 words or less", msg.additional_kwargs["ctx"])


class TestAskStuffIdentity(unittest.TestCase):
    """ask_stuff is where the identity used to be mangled.

    It did `re.sub(r'[^a-zA-Z0-9]', '', user_id)` and put the result in both
    `configurable` and `metadata`. The executor read it back out of metadata to
    key the memory namespace — so every memory was written under the STRIPPED
    id while privacy.forget_memories deleted the RAW one. Nothing here may
    transform the id.
    """

    def _invoke(self, user_id, **kwargs):
        captured = {}

        def _fake_stream(payload, config, **_kw):
            captured["config"] = config
            return iter(())

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
             patch.object(mister_fritz.app, "get_state") as get_state:
            get_state.return_value = MagicMock(values={"messages": []})
            mister_fritz.ask_stuff(
                "hello", mister_fritz.MessageSource.LOCAL, user_id, **kwargs)
        return captured["config"]

    def test_what_the_turn_reports_reaches_whoever_asked(self):
        """The reply as Discord is to show it, though the one kept, and
        remembered, has its times in words; and that the bound was hit."""
        def stream(payload, config, **_):
            flags = config["metadata"]["turn_flags"]
            flags.stamped, flags.bound_hit = "At <t:1798131600:F>.", True
            yield {"messages": [AIMessage(content="At eleven.")]}
        with patch.object(mister_fritz.app, "stream", side_effect=stream), \
                patch.object(mister_fritz, "extract_memories_background") as remembered:
            said = mister_fritz.ask_stuff("when?", mister_fritz.MessageSource.LOCAL, "discord-1", surface="discord")
        self.assertEqual((said["text"], said["bound_hit"]), ("At <t:1798131600:F>.", True))
        remembered.assert_called_once_with("discord-1", "when?", "At eleven.", ANY)
        with patch.object(mister_fritz.app, "stream", side_effect=lambda *a, **k: iter([{"messages": [AIMessage(content="Tea.")]}])), \
                patch.object(mister_fritz, "extract_memories_background"):
            said = mister_fritz.ask_stuff("tea?", mister_fritz.MessageSource.LOCAL, "discord-1", surface="discord")
        self.assertEqual((said["text"], said["bound_hit"]), ("Tea.", False))

    def test_the_discord_account_that_asked_reaches_metadata(self):
        """Whom a reminder set on the turn mentions (plan 23, R4)."""
        self.assertEqual(self._invoke("discord-1", discord_id=2)["metadata"]["discord_id"], 2)
        self.assertIsNone(self._invoke("web-alice")["metadata"]["discord_id"])

    def test_identity_reaches_metadata_verbatim(self):
        uid = "web-alice_smith-42"
        config = self._invoke(uid)
        self.assertEqual(config["metadata"]["user_id"], uid)
        self.assertEqual(config["configurable"]["user_id"], uid)

    def test_the_turn_is_given_who_to_tell_of_an_act(self):
        told = MagicMock()
        self.assertIs(self._invoke("web-alice", act_callback=told)["metadata"]["act_callback"], told)
        self.assertIsNone(self._invoke("web-alice")["metadata"]["act_callback"])

    def test_thread_id_defaults_to_the_identity(self):
        uid = "discord-123456789"
        config = self._invoke(uid)
        self.assertEqual(config["configurable"]["thread_id"], uid)

    def test_explicit_thread_id_wins(self):
        config = self._invoke("web-alice", thread_id="web-alice#7")
        self.assertEqual(config["configurable"]["thread_id"], "web-alice#7")
        # …but does not contaminate the memory namespace.
        self.assertEqual(config["metadata"]["user_id"], "web-alice")

    def test_channel_key_scopes_the_thread_only_when_enabled(self):
        import fritz_utils
        with patch.object(fritz_utils, "THREADS_PER_CHANNEL", False):
            off = self._invoke("discord-1", channel_key="999")
        with patch.object(fritz_utils, "THREADS_PER_CHANNEL", True):
            on = self._invoke("discord-1", channel_key="999")
        self.assertEqual(off["configurable"]["thread_id"], "discord-1")
        self.assertEqual(on["configurable"]["thread_id"], "discord-1#999")
        # The namespace never branches by channel — memories are per person.
        self.assertEqual(on["metadata"]["user_id"], "discord-1")

    def test_identity_links_are_resolved(self):
        import fritz_utils
        with patch.object(fritz_utils, "IDENTITY_LINKS", {"web-a": "discord-1"}):
            config = self._invoke("web-a")
        self.assertEqual(config["metadata"]["user_id"], "discord-1")
        self.assertEqual(config["configurable"]["thread_id"], "discord-1")


# Made up, in a Guild Wars 2 API key's shape (plans/15-guild-wars-2.md, G1).
_GW2_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"


class TestAPastedKeyGoesNoFurther(unittest.TestCase):
    """A prompt holding a GW2 key is answered at once, and nothing keeps it:
    no turn runs (so no checkpoint), no memory is extracted, no line is
    logged, not even the prompt at DEBUG."""

    def _ask(self, text):
        streamed = []

        def _fake_stream(payload, config, **_kw):
            streamed.append(payload)
            return iter(())

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
             patch.object(mister_fritz, "extract_memories_background") as extract, \
             patch.object(mister_fritz.identity_store, "record") as record:
            result = mister_fritz.ask_stuff(
                text, mister_fritz.MessageSource.DISCORD_TEXT, "discord-1",
                display_name="nick")
        return result, streamed, extract, record

    def test_the_turn_never_runs(self):
        with self.assertNoLogs("mister_fritz", level="DEBUG"):
            result, streamed, extract, record = self._ask(f"my key is {_GW2_KEY} thanks")
        self.assertEqual(result["text"], mister_fritz.fritz_utils.PASTED_KEY_REPLY)
        self.assertEqual((result["image_paths"], result["interrupted"]), ([], False))
        self.assertEqual(streamed, [])
        extract.assert_not_called()
        record.assert_not_called()

    def test_any_other_prompt_still_runs(self):
        result, streamed, extract, _ = self._ask("my key is lost, sadly")
        self.assertEqual(len(streamed), 1)
        self.assertNotEqual(result["text"], mister_fritz.fritz_utils.PASTED_KEY_REPLY)


class TestThePlanBeneathHisReply(unittest.TestCase):
    """gw2_legendary's plans, beneath his reply as they are, where it is
    read whole (turn_flags.gw2_beneath): Gemma 4 cut them, told to give
    every line (plan 18, M9)."""

    def _ask(self, source, surface, plans=(), said="Nearly there, sir. \n"):
        seen = []

        def _fake_stream(payload, config, **_kw):
            flags = config["metadata"]["turn_flags"]
            seen.append(flags.gw2_beneath)
            if isinstance(flags.gw2_beneath, list):
                flags.gw2_beneath.extend(plans)            # as gw2_legendary keeps them
            yield {"messages": [AIMessage(content=said)], "image_paths": []}

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
             patch.object(mister_fritz, "extract_memories_background") as extract, \
             patch.object(mister_fritz.identity_store, "record"):
            result = mister_fritz.ask_stuff("how far am I from Sunblade?", source, "discord-1",
                                            display_name="nick", surface=surface)
        self.own_words = result["own_words"]
        return seen[0], result["text"], extract

    def test_room_where_his_reply_is_read_whole(self):
        text = mister_fritz.MessageSource.DISCORD_TEXT
        for surface in ("discord", "telegram", "web"):
            with self.subTest(surface=surface):
                self.assertEqual(self._ask(text, surface)[0], [])
        self.assertEqual(mister_fritz.BENEATH_SURFACES, {"discord", "telegram", "web"})
        # The answer to a voice note is said aloud as well, without the plan.
        for source in (mister_fritz.MessageSource.DISCORD_VOICE_NOTE, mister_fritz.MessageSource.DISCORD_VOICE_CHAT):
            self.assertEqual(self._ask(source, "discord")[0], [])
        # /voice speaks it, the desk's bubble drops all but its last lines,
        # a reminder's post is cut at 2,000 characters.
        for source, surface in ((mister_fritz.MessageSource.DISCORD_VOICE, "discord"),
                                (mister_fritz.MessageSource.DESKTOP_TEXT, "desk"),
                                (mister_fritz.MessageSource.LOCAL, "scheduler"), (text, None)):
            with self.subTest(source=source, surface=surface):
                room, said, _ = self._ask(source, surface, ("Plan A",))
                self.assertIsNone(room)
                self.assertEqual(said, "Nearly there, sir. \n")

    def test_beneath_his_words_each_once(self):
        _, said, extract = self._ask(mister_fritz.MessageSource.DISCORD_TEXT, "discord",
                                     ("Plan A", "Plan B", "Plan A"))
        self.assertEqual(said, "Nearly there, sir.\n\nPlan A\n\nPlan B")
        self.assertEqual(self.own_words, "Nearly there, sir. \n")      # all that is said aloud
        # No plan built: as he said it. A reply of no words: the plan alone.
        self.assertEqual(self._ask(mister_fritz.MessageSource.DISCORD_TEXT, "discord")[1],
                         "Nearly there, sir. \n")
        self.assertEqual(self._ask(mister_fritz.MessageSource.DISCORD_TEXT, "web", ("Plan A",), said="")[1],
                         "Plan A")
        # A reply that is not text is left as it is.
        parts = [{"type": "text", "text": "Here."}]
        self.assertEqual(self._ask(mister_fritz.MessageSource.DISCORD_TEXT, "discord", ("Plan A",),
                                   said=parts)[1], parts)


def _a_tool():
    from langchain_core.tools import tool

    @tool
    def x() -> str:
        """x"""
        return "x"

    return x


class TestAgentCache(unittest.TestCase):
    """Discord passes channel_id AND schedule_manager on every message, so the
    tool-carrying branch always ran and the cached fast path was dead on the
    primary surface — every turn rebuilt the tool registry (including the
    skills/ importlib walk) and recompiled a ReAct agent before the model saw
    a token.

    The cache key is the tool-set identity. Getting it wrong is worse than not
    caching: schedule_message / list_my_schedules / cancel_reminder are
    closures bound to channel_id and user_id, so a key missing either would
    hand one person another's schedule tools.
    """

    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()

    tearDown = setUp

    def _state(self):
        return {"messages": [HumanMessage(content="hi", id="h1")],
                "image_paths": [], "user_image_paths": []}

    def _run(self, user_id, channel_id, manager, builds):
        def _fake_create_agent(model, tools=None, **kwargs):
            builds.append(user_id)
            return _RecordingAgent()
        cfg = {"metadata": {"user_id": user_id, "channel_id": channel_id,
                            "schedule_manager": manager}}
        with patch.object(mister_fritz, "create_agent", _fake_create_agent),              patch.object(mister_fritz, "search_memories_internal",
                          side_effect=lambda *a, **k: "{}"),              patch.object(mister_fritz, "get_user_profile",
                          side_effect=lambda *a, **k: {}):
            executor(self._state(), config=cfg)

    def test_repeat_turns_reuse_one_agent(self):
        manager, builds = MagicMock(), []
        for _ in range(3):
            self._run("discord-1", 100, manager, builds)
        self.assertEqual(len(builds), 1, "the agent was rebuilt on every turn")

    def test_a_different_user_gets_its_own_agent(self):
        manager, builds = MagicMock(), []
        self._run("discord-1", 100, manager, builds)
        self._run("discord-2", 100, manager, builds)
        self.assertEqual(builds, ["discord-1", "discord-2"])

    def test_a_different_channel_gets_its_own_agent(self):
        manager, builds = MagicMock(), []
        self._run("discord-1", 100, manager, builds)
        self._run("discord-1", 200, manager, builds)
        self.assertEqual(len(builds), 2,
                         "schedule_message is bound to the channel it posts in")

    def test_the_desk_sets_its_own_and_the_web_chat_none(self):
        """The web chat hands a manager with no channel too, and has nowhere
        to show a reminder; the two are the same person, asked one after the
        other. Discord's is as ever, at the desk's side or not."""
        manager, offered = MagicMock(), []

        def _fake_create_agent(model, tools=None, **kwargs):
            offered.append({t.name: t.description for t in tools})
            return _RecordingAgent()

        def ask(**metadata):
            cfg = {"metadata": {"user_id": "discord-1", "schedule_manager": manager, **metadata}}
            with patch.object(mister_fritz, "create_agent", _fake_create_agent), \
                    patch.object(mister_fritz, "_per_user_tools", lambda *a, **k: ({"x": (_a_tool(), "x")}, ())), \
                    patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                    patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}):
                executor(self._state(), config=cfg)

        three = {"schedule_message", "list_my_schedules", "cancel_reminder"}
        ask(surface="desk", private=True)
        self.assertLessEqual(three, set(offered[-1]))
        self.assertIn("shows on the user's desktop", offered[-1]["schedule_message"])
        ask(surface="web", private=True)
        self.assertEqual(len(offered), 2, "built apart")
        self.assertFalse(three & set(offered[-1]))
        ask(surface="discord", channel_id=100)
        self.assertIn("current Discord channel", offered[-1]["schedule_message"])
        self.assertIn("never work out the one from the other", " ".join(offered[-1]["schedule_message"].split()))
        ask(surface="desk", private=True)
        self.assertEqual(len(offered), 3, "the desk's is kept")

    def test_the_owners_tools_are_in_the_key(self):
        """A decision that changes the tools changes the key: the same
        person, channel and manager, once the owner and once not, is two
        agents, the owner's with desk_note."""
        manager, builds = MagicMock(), []
        offered = []

        def _fake_create_agent(model, tools=None, **kwargs):
            builds.append(1)
            offered.append(sorted(t.name for t in tools))
            return _RecordingAgent()

        cfg = {"metadata": {"user_id": "discord-1", "channel_id": 100, "schedule_manager": manager}}
        for root in ("discord-1", "discord-9", "discord-1"):
            with patch.object(fritz_utils, "ROOT_USER", root), \
                    patch.object(fritz_utils, "COMPANION_ENABLED", True), \
                    patch.object(fritz_utils, "COMPANION_TOKEN", "a-test-token"), \
                    patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", "a-test-password"), \
                    patch.object(mister_fritz, "create_agent", _fake_create_agent), \
                    patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                    patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}):
                executor(self._state(), config=cfg)
        self.assertEqual(len(builds), 2, "the owner's agent is kept, and another's built")
        self.assertIn("desk_note", offered[0])
        self.assertNotIn("desk_note", offered[1])

    def test_the_cache_is_bounded(self):
        manager, builds = MagicMock(), []
        for i in range(mister_fritz._AGENT_CACHE_MAX + 5):
            self._run(f"discord-{i}", 100, manager, builds)
        self.assertLessEqual(len(mister_fritz._AGENT_CACHE),
                             mister_fritz._AGENT_CACHE_MAX)

if __name__ == "__main__":
    unittest.main()


class TestTheOwnersDeskNote(unittest.TestCase):
    """PR 13: desk_note is the owner's alone, on any of their conversations
    (the user id is resolved, so a desk or a web chat linked to the owner is
    the owner), and he sees the note he left on their turns."""

    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        import widgets
        self.widgets = widgets
        for d in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES, widgets._FORGOTTEN):
            p = patch.dict(d, clear=True)
            p.start()
            self.addCleanup(p.stop)
        for name, value in (("ROOT_USER", "discord-1"), ("COMPANION_ENABLED", True),
                            ("COMPANION_TOKEN", "a-test-token"), ("ADMIN_PANEL_PASSWORD", "a-test-password")):
            p = patch.object(fritz_utils, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_only_the_owner_is_offered_it(self):
        tools, decided = mister_fritz._per_user_tools("discord-1")
        self.assertEqual(set(tools), {"search_documents", "desk_note"})
        self.assertEqual(decided, ("search_documents", "desk_note"))
        self.assertEqual(tools["desk_note"][1], mister_fritz.DESK_NOTE_LINE)
        for other in ("discord-2", "web-discord-1", ""):
            self.assertEqual(mister_fritz._per_user_tools(other), ({}, ()), other)
        # No owner set: nobody, not even an empty id.
        with patch.object(fritz_utils, "ROOT_USER", ""):
            self.assertEqual(mister_fritz._per_user_tools(""), ({}, ()))

    def test_only_by_a_brain_that_serves_desks(self):
        """With the companion off, without its token, or without the admin
        panel it is served by (which starts only with its password), no desk
        can be served, so a note would go on no card: not offered, and the
        decision is in the cache key."""
        for enabled, token, password in ((False, "a-test-token", "pw"), (True, None, "pw"), (True, "", "pw"),
                                         (True, "a-test-token", None), (True, "a-test-token", "")):
            with patch.object(fritz_utils, "COMPANION_ENABLED", enabled), \
                    patch.object(fritz_utils, "COMPANION_TOKEN", token), \
                    patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", password):
                self.assertNotIn("desk_note", mister_fritz._per_user_tools("discord-1")[1], (enabled, token, password))

    def test_the_documents_are_the_owners_unless_shared(self):
        """By whichever account of theirs is linked. Anybody else's turn has
        no tool that looks in them, and once they are shared, has."""
        with patch.object(fritz_utils, "IDENTITY_LINKS", {"desktop-nick-pc": "discord-1"}):
            for shared in (False, True):
                with patch.object(fritz_utils, "DOCUMENTS_SHARED", shared):
                    offered = {who: "search_documents" in mister_fritz._offered_to({"user_id": who}).tools
                               for who in ("discord-1", "desktop-nick-pc", "discord-2", "web-discord-1", "")}
                self.assertEqual(offered, {"discord-1": True, "desktop-nick-pc": True, "discord-2": shared,
                                           "web-discord-1": shared, "": shared})
        self.assertNotIn("search_documents", mister_fritz.get_conversation_tools_description(), "nor by the way")

    def _turn(self, user_id):
        built = []

        def _fake_create_agent(model, tools=None, **kwargs):
            agent = _RecordingAgent()
            built.append((sorted(t.name for t in tools), agent))
            return agent

        shared = _RecordingAgent()
        with patch.object(mister_fritz, "create_agent", _fake_create_agent), \
                patch.object(mister_fritz, "_get_conversation_agent", return_value=shared), \
                patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}):
            executor({"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []},
                     config={"metadata": {"user_id": user_id}})
        return built, shared

    def test_the_owner_has_it_at_a_desk_or_the_web_chat_too(self):
        built, shared = self._turn("discord-1")
        self.assertEqual(len(built), 1, "the owner's own agent, with no channel")
        self.assertIn("desk_note", built[0][0])
        self.assertIsNone(shared.seen)
        built, shared = self._turn("discord-2")
        self.assertEqual(built, [], "anyone else: the shared agent, without it")
        self.assertIsNotNone(shared.seen)

    def test_he_sees_the_note_he_left_on_the_owners_turns(self):
        """On each of the owner's turns, as it is then: never in a cached
        prompt, which the next note, or a forget, would leave stale."""
        def prompt():
            built, _ = self._turn("discord-1")
            [(cached, agent)] = mister_fritz._AGENT_CACHE.values()
            self.assertEqual(agent.seen["messages"][0], ("system", cached))
            return "\n".join(_notes(agent.seen))

        # Left before the owner's agent is built: shown, and not cached.
        note = self.widgets.leave_note("discord-1", "Mind the kettle at four.")
        self.assertIn(f"Your note on your desk (left {note.at}): Mind the kettle at four.", prompt())
        [(cached, _)] = mister_fritz._AGENT_CACHE.values()
        self.assertNotIn("kettle", cached)
        # A new note: the new one alone, on the agent built before it.
        self.widgets.leave_note("discord-1", "Post the letters.")
        now = prompt()
        self.assertIn("Post the letters.", now)
        self.assertNotIn("kettle", now)
        # Forgotten: none.
        self.widgets.forget("discord-1")
        self.assertNotIn("Your note on your desk", prompt())
        # Nobody else's turn is told of theirs.
        self.widgets.leave_note("discord-2", "theirs")
        _, shared = self._turn("discord-2")
        self.assertEqual(_notes(shared.seen), [])
        self.assertNotIn("Your note on your desk", str(shared.seen))

    def test_a_bad_call_s_words_never_reach_the_log(self):
        """LangGraph writes a call's arguments into the error a bad call gets
        ("Error invoking tool 'desk_note' with kwargs {...}"), which the
        failure log would otherwise print: it is counted, and logged by name."""
        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[
                {"name": "desk_note", "args": {"text": "a very private kettle"}, "id": "c1"}]),
            AIMessage(content="Hm."),
        ]))
        state = {"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "ollama_instance", model), \
                patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}), \
                patch.object(mister_fritz.METRICS, "increment") as counted, \
                self.assertLogs(level="DEBUG") as logs:
            executor(state, config={"metadata": {"user_id": "discord-1", "desk_since": 0}})
        self.assertIn("tool.error.desk_note", [c.args[0] for c in counted.call_args_list])
        self.assertTrue(any("tool desk_note failed" in line for line in logs.output))
        self.assertNotIn("private kettle", "\n".join(logs.output))
        self.assertIsNone(self.widgets.note_of("discord-1"))
        # Fritz's own tools whose failures are logged without their words
        # (relay_message's are someone's message); Google's and Guild Wars 2's
        # are found by name (google_mcp.is_tool, gw2_tools.is_tool;
        # test_gw2_tools.TestTheFailureLog).
        self.assertEqual(mister_fritz._WORDS_TOOLS, frozenset({"desk_note", "relay_message", "create_poll", "propose_event", "propose_film_night",
                                                               "schedule_message", "find_to_watch"}))

    def test_the_note_is_left_through_a_real_agent_and_its_turn_s_desk_since(self):
        """The tool reads desk_since from the config the agent hands it (the
        turn's metadata, through get_config_values): a real agent whose
        model calls desk_note, once on a turn begun before a forget, once on
        one begun after."""
        def run(since):
            mister_fritz._AGENT_CACHE.clear()
            model = _ScriptedModel(messages=iter([
                AIMessage(content="", tool_calls=[
                    {"name": "desk_note", "args": {"note": "Mind the kettle."}, "id": "c1"}]),
                AIMessage(content="Noted, sir."),
            ]))
            state = {"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []}
            with patch.object(mister_fritz, "ollama_instance", model), \
                    patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                    patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}):
                executor(state, config={"metadata": {"user_id": "discord-1", "desk_since": since}})

        self.widgets.forget("discord-1")
        run(since=0)
        self.assertIsNone(self.widgets.note_of("discord-1"), "begun before the forget: none left")
        run(since=1)
        self.assertEqual(self.widgets.note_of("discord-1").text, "Mind the kettle.")

    def test_a_turn_notes_its_desk_once_it_holds_its_thread(self):
        """desk_since: the resolved identity's forgettings once the turn holds
        its thread's gate, so a forget that held the thread first is behind
        it (its note may be left on the fresh conversation), and one that
        comes while it runs keeps its note from being left."""
        self.widgets.forget("discord-1")
        captured = {}
        real_gate = mister_fritz.one_turn_at_a_time

        @contextlib.contextmanager
        def gate_after_a_forget(*a, **k):
            # A forget that held the thread while the turn waited for it.
            self.widgets.forget("discord-1")
            with real_gate(*a, **k):
                yield

        def _fake_stream(payload, config, **_kw):
            # What the stream is handed, as it is handed it.
            captured["since"] = config["metadata"]["desk_since"]
            return iter(())

        with patch.object(fritz_utils, "IDENTITY_LINKS", {"desktop-pc": "discord-1"}), \
                patch.object(mister_fritz, "one_turn_at_a_time", gate_after_a_forget), \
                patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
                patch.object(mister_fritz.app, "get_state") as get_state:
            get_state.return_value = MagicMock(values={"messages": []})
            mister_fritz.ask_stuff("hello", mister_fritz.MessageSource.LOCAL, "desktop-pc")
        # The resolved identity's, counted after the forget it waited behind.
        self.assertEqual(captured["since"], 2)


class TestMemoryKeyIsMadeOfContentWords(unittest.TestCase):
    """The key is a Chroma metadata key AND part of the embedded document, so
    a slug of pure grammar makes every memory look alike."""

    def test_stopwords_are_filtered_out(self):
        key = mister_fritz._make_memory_key(
            "The user said that they would like to discuss the pie incident")
        for stop in ("the", "that", "they", "would", "to"):
            self.assertNotIn(f"_{stop}_", key)
        self.assertIn("user", key)
        self.assertIn("pie", key)

    def test_an_all_stopword_summary_still_yields_something(self):
        key = mister_fritz._make_memory_key("the and of to it")
        self.assertTrue(key.startswith("memory_of_"))
        self.assertGreater(len(key), len("memory_of_"))

    def test_key_stays_within_the_length_cap(self):
        key = mister_fritz._make_memory_key("supercalifragilistic " * 30)
        self.assertLessEqual(len(key), mister_fritz._MEMORY_KEY_MAX)

    def test_timestamp_preamble_is_skipped(self):
        key = mister_fritz._make_memory_key(
            "Summary made at 2026-01-01T00:00:00 \r\n Nick prefers oxblood")
        self.assertNotIn("2026", key)
        self.assertIn("oxblood", key)


class TestProfileSignalsWireSchema(unittest.TestCase):
    """Two contracts on purpose: the wire schema requires all four fields so
    the model cannot answer {} and produce no profile update, while the Python
    defaults keep "absent" meaning "no evidence"."""

    def test_every_field_is_required_in_the_json_schema(self):
        schema = mister_fritz.ProfileSignals.model_json_schema()
        self.assertEqual(sorted(schema["required"]),
                         ["communication_style", "dislikes", "interests", "notes"])

    def test_python_defaults_are_unchanged(self):
        s = mister_fritz.ProfileSignals()
        self.assertEqual((s.communication_style, s.interests, s.dislikes, s.notes),
                         ("", [], [], ""))


class TestSourceInfoCarriesBothIdentifiers(unittest.TestCase):
    """The display name and the canonical id are different things, and the
    prompt used to present the name under the label "User ID" — telling the
    model that Divora's user id was "Divora"."""

    def test_both_values_appear_and_are_labelled(self):
        line = mister_fritz.get_source_info(
            mister_fritz.MessageSource.DISCORD_TEXT, "Divora", "discord-285249831696465921")
        self.assertIn("name: Divora", line)
        self.assertIn("User ID: discord-285249831696465921", line)

    def test_the_name_is_not_presented_as_the_id(self):
        line = mister_fritz.get_source_info(
            mister_fritz.MessageSource.DISCORD_TEXT, "Divora", "discord-1")
        self.assertNotIn("User ID: Divora", line)

    def test_two_argument_callers_still_work(self):
        """Backward compatible: without an id the name stands in, which is the
        old behaviour, so existing callers and tests are unaffected."""
        line = mister_fritz.get_source_info(
            mister_fritz.MessageSource.LOCAL, "dave")
        self.assertIn("dave", line)
        self.assertIn("CLI", line)

    def test_every_source_carries_the_pair(self):
        for source in mister_fritz.MessageSource:
            with self.subTest(source=source):
                line = mister_fritz.get_source_info(source, "alice", "discord-9")
                self.assertIn("name: alice", line)
                self.assertIn("User ID: discord-9", line)


class _Ratelimit(Exception):
    """Shaped like ddgs's own exception, which tests never import: conftest
    replaces the whole ddgs module with a MagicMock, so the real class is not
    a class here. _is_transient matches on the module name for that reason."""

    __module__ = "ddgs.exceptions"


class _ScriptedModel(GenericFakeChatModel):
    """A model that calls one tool, then answers. create_agent binds tools to
    the model, and the stock fakes do not implement bind_tools."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """Each message whole: the stock one streams none that only calls a tool."""
        said = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs).generations[0].message
        yield ChatGenerationChunk(message=AIMessageChunk(content=said.content, tool_calls=said.tool_calls))


def _calls_then_answers(tool_name: str, answer: str = "done"):
    return _ScriptedModel(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": tool_name, "args": {}, "id": "call-1"}]),
        AIMessage(content=answer),
    ]))


def _middleware_without_waiting():
    """The real middleware stack, with the retry backoff taken out."""
    middleware = mister_fritz._agent_middleware()
    for item in middleware:
        for attr, value in (("initial_delay", 0), ("backoff_factor", 0), ("jitter", False)):
            if hasattr(item, attr):           # only the retry one waits
                setattr(item, attr, value)
    return middleware


def _agent_for(tool_fn):
    """One turn's agent, over one tool, with the real middleware."""
    from langchain.agents import create_agent
    return create_agent(_calls_then_answers(tool_fn.name), tools=[tool_fn],
                        middleware=_middleware_without_waiting())


_A_TURN = {"messages": [HumanMessage(content="go on then")]}


class TestAToolThatRaisesDoesNotEndTheTurn(unittest.TestCase):
    """LangGraph's tool node re-raises anything that is not a tool INVOCATION
    error, so before the middleware a search timeout or a ValueError travelled
    out of the agent, out of ask_stuff, and the person got the generic failure
    copy instead of an answer."""

    def run_turn(self, tool_fn):
        return _agent_for(tool_fn).invoke(_A_TURN)

    def test_a_bad_argument_is_handed_back_to_the_model(self):
        calls = []

        @tool
        def roll(faces: int = 0) -> str:
            """Roll a die."""
            calls.append(1)
            raise ValueError("num_dice must be at least 1")

        result = self.run_turn(roll)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(failure.status, "error")
        self.assertIn("num_dice must be at least 1", failure.content)
        self.assertEqual(result["messages"][-1].content, "done")
        self.assertEqual(len(calls), 1, "a bad argument is not worth retrying")

    def test_a_transient_failure_is_retried_and_can_succeed(self):
        calls = []

        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            calls.append(1)
            if len(calls) == 1:
                raise _Ratelimit("429")
            return "the answer"

        with patch.object(mister_fritz.METRICS, "increment") as counted:
            result = self.run_turn(search)
        [carried] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(carried.content, "the answer")
        self.assertNotEqual(carried.status, "error")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("tool.error.search", [c.args[0] for c in counted.call_args_list])

    def test_a_transient_failure_that_persists_still_answers(self):
        calls = []

        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            calls.append(1)
            raise _Ratelimit("429")

        result = self.run_turn(search)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(failure.status, "error")
        self.assertEqual(len(calls), 3, "one attempt and two retries")
        self.assertEqual(result["messages"][-1].content, "done")

    def test_the_failure_is_still_recorded_on_the_way_out(self):
        """Nothing raises any more, so nothing reaches the error path that
        used to record it. The model's copy is not the operator's."""
        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            raise RuntimeError("upstream is down")

        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            self.run_turn(search)
        self.assertIn("tool.error.search", [c.args[0] for c in counted.call_args_list])
        self.assertIn("upstream is down", " ".join(logs.output))

    def test_a_wrongly_typed_argument_is_recorded_too(self):
        """The tool node answers this one itself, before the body runs, so
        nothing is ever raised — and a local model gets arguments wrong far
        more often than tools break."""
        @tool
        def roll(faces: int) -> str:
            """Roll a die."""
            return "6"

        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[
                {"name": "roll", "args": {"faces": "not a number at all"}, "id": "c1"}]),
            AIMessage(content="done"),
        ]))
        from langchain.agents import create_agent
        agent = create_agent(model, tools=[roll], middleware=_middleware_without_waiting())
        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            result = agent.invoke(_A_TURN)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(failure.status, "error")
        self.assertIn("tool.error.roll", [c.args[0] for c in counted.call_args_list])

    def test_a_tool_the_model_invented_is_recorded_too(self):
        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[
                {"name": "search_the_whole_internet", "args": {}, "id": "c1"}]),
            AIMessage(content="done"),
        ]))

        @tool
        def roll(faces: int = 1) -> str:
            """Roll a die."""
            return "6"

        from langchain.agents import create_agent
        agent = create_agent(model, tools=[roll], middleware=_middleware_without_waiting())
        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            agent.invoke(_A_TURN)
        self.assertIn("tool.error.search_the_whole_internet",
                      [c.args[0] for c in counted.call_args_list])

    def test_a_raising_tool_is_recorded_exactly_once(self):
        """Two middlewares see it — the converter and the recorder — and only
        one of them counts."""
        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            raise RuntimeError("upstream is down")

        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            self.run_turn(search)
        self.assertEqual([c.args[0] for c in counted.call_args_list].count(
            "tool.error.search"), 1)

    def test_an_internal_failure_names_its_type_and_nothing_else(self):
        """A tool's exception message can carry an absolute path, a query or a
        token. The model's context is replayed every turn, summarised into
        Chroma and quoted back to the person, so only the type goes in."""
        @tool
        def read_file(path: str = "") -> str:
            """Read a file."""
            raise PermissionError(r"C:\Users\nicho\secrets\id_rsa is not readable")

        result = self.run_turn(read_file)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertIn("PermissionError", failure.content)
        self.assertNotIn("id_rsa", failure.content)
        self.assertNotIn("secrets", failure.content)

    def test_a_tools_own_refusal_is_passed_along_in_its_own_words(self):
        """Those sentences are written for the model to read."""
        @tool
        def roll(faces: int = 0) -> str:
            """Roll a die."""
            raise ValueError("num_dice must be at least 1")

        result = self.run_turn(roll)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertIn("num_dice must be at least 1", failure.content)

    def test_but_not_when_it_names_a_path(self):
        """file_tools' own ValueErrors carry the workspace's absolute path, and
        the carve-out for a tool's own wording must not smuggle it through."""
        @tool
        def read_file(path: str = "") -> str:
            """Read a file."""
            raise ValueError(r"Workspace directory does not exist: "
                             r"C:\Users\nicho\workspaces\discord-285249831696465921")

        result = self.run_turn(read_file)
        [failure] = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertIn("ValueError", failure.content)
        self.assertNotIn("nicho", failure.content)
        self.assertNotIn("285249831696465921", failure.content)

    def test_what_counts_as_naming_a_path(self):
        for text, pathy in (("num_dice must be at least 1", False),
                            ("that is not a valid colour", False),
                            (r"no such file: C:\Users\nicho\x.txt", True),
                            ("no such file: /home/nicho/x.txt", True),
                            (r"\\fileserver\share\x.txt", True)):
            with self.subTest(text=text):
                self.assertEqual(bool(mister_fritz._MENTIONS_A_PATH.search(text)), pathy)

    def test_only_transient_failures_are_retried(self):
        self.assertTrue(mister_fritz._is_transient(_Ratelimit("429")))
        self.assertTrue(mister_fritz._is_transient(httpx.ReadTimeout("slow")))
        self.assertTrue(mister_fritz._is_transient(
            httpx.ConnectError("no route")))          # a TransportError
        self.assertFalse(mister_fritz._is_transient(ValueError("bad argument")))
        self.assertFalse(mister_fritz._is_transient(RuntimeError("upstream is down")))
        # One that says its kind alone goes by the one it stands for.
        self.assertTrue(mister_fritz._is_transient(agent_tools.KindAlone(_Ratelimit("429"))))
        self.assertFalse(mister_fritz._is_transient(agent_tools.KindAlone(ValueError("bad argument"))))

    def test_a_stubbed_search_library_cannot_break_the_retry_check(self):
        """conftest puts a MagicMock in sys.modules for ddgs. isinstance()
        against a MagicMock raises TypeError, so building the retry set out of
        imported exception classes would fail inside the retry loop."""
        self.assertIsInstance(sys.modules["ddgs"], MagicMock)
        self.assertFalse(mister_fritz._is_transient(Exception("plain")))


class TestTheAsyncPathRecordsItToo(unittest.IsolatedAsyncioTestCase):
    """Nothing awaits the agent today — ask_stuff is synchronous and runs in
    the worker pool — but ToolErrorMiddleware takes a separate async handler,
    and we give it none: on_error serves both paths. This proves it, because
    the alternative is an await-time RuntimeError nobody would see until a
    tool failed on an async turn."""

    async def test_a_failure_is_recorded_when_the_agent_is_awaited(self):
        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            raise RuntimeError("upstream is down")

        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            result = await _agent_for(search).ainvoke(_A_TURN)
        self.assertIn("tool.error.search", [c.args[0] for c in counted.call_args_list])
        self.assertEqual(result["messages"][-1].content, "done")


class TestEveryAgentIsBuiltWithIt(unittest.TestCase):
    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()
        mister_fritz._conversation_react_agent = None
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)

    def middleware_of(self, create_agent):
        create_agent.assert_called_once()
        return create_agent.call_args.kwargs["middleware"]

    def test_the_shared_conversation_agent(self):
        with patch.object(mister_fritz, "create_agent") as create_agent:
            mister_fritz._get_conversation_agent()
        self.assert_the_stack(self.middleware_of(create_agent))

    def assert_the_stack(self, middleware):
        """Recorder OUTSIDE, then error conversion, then retry. langchain
        composes the first entry as the outermost. Reversed, the first failure
        would be converted and nothing would ever be retried; and a recorder
        anywhere but outermost cannot see the failures the tool node answers
        by itself, without raising."""
        recorder, converter, retry, refused, fitted = middleware
        self.assertIsInstance(recorder, mister_fritz._ToolFailuresAreVisible)
        self.assertIsInstance(converter, ToolErrorMiddleware)
        self.assertIsInstance(retry, ToolRetryMiddleware)
        self.assertEqual(retry.on_failure, "error")
        self.assertIsInstance(refused, mister_fritz._RefusedIsRefused)
        self.assertIsInstance(fitted, mister_fritz._TheQuestionStays)

    def test_and_the_per_user_agent_the_bot_actually_builds(self):
        """Discord passes channel_id and a schedule_manager on every message,
        so this is the path that serves real turns."""
        state = {"messages": [HumanMessage(content="hello")],
                 "image_paths": [], "user_image_paths": []}
        config = {"metadata": {"user_id": "tester", "channel_id": 1,
                               "schedule_manager": MagicMock()}}
        with patch.object(mister_fritz, "create_agent") as create_agent, \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}):
            create_agent.return_value.stream.return_value = iter(
                [("values", {"messages": [AIMessage(content="hi")]})])
            executor(state, config=config)
        self.assert_the_stack(self.middleware_of(create_agent))


class TestTheGraphDiagram(unittest.TestCase):
    """It used to be a PNG rendered by POSTing the graph to mermaid.ink, which
    put a network call in the import path and left a 0-byte file behind when
    that call failed."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_it_is_mermaid_text_written_beside_the_code(self):
        mister_fritz._write_diagram()
        [written] = list(self.tmp.iterdir())
        self.assertEqual(written.name, "mister_fritz_diagram.mmd")
        text = written.read_text(encoding="utf-8")
        self.assertIn("graph", text.lower())
        self.assertIn(mister_fritz.EXECUTOR_NODE, text)

    def test_a_failed_render_leaves_the_last_good_one_alone(self):
        """The tracked PNG was 0 bytes because open() truncated it before the
        renderer raised. Render first, write second."""
        mister_fritz._write_diagram()
        before = (self.tmp / "mister_fritz_diagram.mmd").read_text(encoding="utf-8")
        graph = MagicMock()
        graph.draw_mermaid.side_effect = RuntimeError("renderer is unhappy")
        with patch.object(mister_fritz.app, "get_graph", return_value=graph):
            mister_fritz._write_diagram()          # must not raise
        self.assertEqual((self.tmp / "mister_fritz_diagram.mmd").read_text(encoding="utf-8"),
                         before)

    def test_no_diagram_writer_reaches_the_network(self):
        """draw_mermaid_png() POSTs to mermaid.ink. draw_mermaid() does not."""
        for module in ("mister_fritz.py", "document_engine.py"):
            with self.subTest(module=module):
                source = (REPO / module).read_text(encoding="utf-8")
                # The call, not the word: both modules explain in a comment
                # why the PNG renderer is not used.
                self.assertNotIn(".draw_mermaid_png(", source)
                self.assertIn(".draw_mermaid()", source)

    def test_each_module_still_writes_one_at_import(self):
        """Tests run with FRITZ_WRITE_DIAGRAMS=0, so the import-time call
        itself is only visible in the source."""
        for module in ("mister_fritz.py", "document_engine.py"):
            with self.subTest(module=module):
                source = (REPO / module).read_text(encoding="utf-8")
                gate = 'if os.environ.get("FRITZ_WRITE_DIAGRAMS", "1") != "0":'
                self.assertIn(gate + "\n    _write_diagram()", source)


class TestTheGraphIsCompiledWithoutAStore(unittest.TestCase):
    """LangGraph hands a store to nodes and tools that ask for one, and
    nothing in this graph does. What used to be passed was a
    langchain_core key-value store, which is not the same protocol, so it
    could not have served even if something had asked."""

    def test_nothing_builds_one_at_import(self):
        self.assertFalse(hasattr(mister_fritz, "store"))

    def test_and_compile_is_not_given_one(self):
        source = (REPO / "mister_fritz.py").read_text(encoding="utf-8")
        compile_call = source.split("app = workflow.compile(", 1)[1].split(")", 1)[0]
        self.assertNotIn("store", compile_call)


class TestOneTurnIsBounded(unittest.TestCase):
    """LangGraph's default recursion limit moved from 25 to 10007 across
    1.0.x/1.2.x. That bound is the only thing between a model that has started
    looping and an afternoon of GPU time on one worker-pool thread, so the
    repo sets it rather than inheriting whatever the library currently thinks."""

    def test_the_limit_rides_on_the_config_the_agent_is_given(self):
        config = mister_fritz.get_config_values({"metadata": {"user_id": "u"}})
        self.assertEqual(config["recursion_limit"], fritz_utils.AGENT_RECURSION_LIMIT)

    def test_it_is_not_whatever_langgraph_defaults_to(self):
        from langgraph._internal._config import DEFAULT_RECURSION_LIMIT
        self.assertLess(fritz_utils.AGENT_RECURSION_LIMIT, DEFAULT_RECURSION_LIMIT,
                        "the point of setting it is that the library's default is no bound")

    def test_a_looping_model_is_stopped(self):
        """A model that calls the same tool forever. Without a bound this test
        would not fail — it would never finish."""
        from langgraph.errors import GraphRecursionError
        calls = []

        @tool
        def search(query: str = "") -> str:
            """Search the web."""
            calls.append(1)
            return "nothing useful"

        class _Looping(_ScriptedModel):
            def invoke(self, *args, **kwargs):
                return AIMessage(content="", tool_calls=[
                    {"name": "search", "args": {}, "id": f"call-{len(calls)}"}])

        from langchain.agents import create_agent
        agent = create_agent(_Looping(messages=iter([])), tools=[search],
                             middleware=mister_fritz._agent_middleware())
        with self.assertRaises(GraphRecursionError):
            agent.invoke(_A_TURN, config=mister_fritz.get_config_values(
                {"metadata": {"user_id": "u"}}))
        self.assertLessEqual(len(calls), fritz_utils.AGENT_RECURSION_LIMIT)

    def test_the_executor_hands_it_to_the_agent(self):
        state = {"messages": [HumanMessage(content="hello")],
                 "image_paths": [], "user_image_paths": []}
        agent = _RecordingAgent()
        _run_executor(state, agent)
        self.assertEqual(agent.config["recursion_limit"], fritz_utils.AGENT_RECURSION_LIMIT)


class TestAWordlessReplyIsAskedAgain(unittest.TestCase):
    """gpt-oss, after four gw2_account calls, ended its turn in 292 ms with
    no words, and the person was told Fritz had nothing to say. A reply of no
    words is asked for once more, over all the run had."""

    class _Runs:
        """Each stream() plays the next script, its inputs recorded."""

        def __init__(self, *scripts):
            self.scripts = list(scripts)
            self.given, self.configs = [], []

        def stream(self, inputs, config=None, stream_mode=None):
            self.given.append(inputs)
            self.configs.append(config)
            yield from self.scripts.pop(0)

    _TOOL = [AIMessage(content="", tool_calls=[{"name": "gw2_account", "args": {"what": "equipment"},
                                                 "id": "c1"}]),
             ToolMessage(content="What Ana wears now: …", name="gw2_account", tool_call_id="c1")]

    def _turn(self, *scripts, **metadata):
        state = {"messages": [HumanMessage(content="what gathering tools has each?", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        agent = self._Runs(*scripts)
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}), \
             patch.object(mister_fritz.METRICS, "increment") as counted:
            out = executor(state, config={"metadata": {"user_id": "tester", **metadata}})
        return agent, out, [c.args[0] for c in counted.call_args_list]

    def _ran(self, *last):
        return [("values", {"messages": [SystemMessage(content="persona"), HumanMessage(content="q"),
                                         *self._TOOL, *last]})]

    def test_asked_once_more_over_what_it_had(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            agent, out, counted = self._turn(self._ran(AIMessage(content="")),
                                             [("values", {"messages": [AIMessage(content="A sickle, sir.")]})])
        self.assertEqual(out["messages"], [out["messages"][-1]])
        self.assertEqual(out["messages"][-1].content, "A sickle, sir.")
        again = agent.given[1]["messages"]
        self.assertEqual(again[:-1], self._ran()[0][1]["messages"])       # all it had, the silence dropped
        self.assertEqual(again[-1], ("user", mister_fritz.SAY_SOMETHING))
        self.assertIn("agent.empty_reply", counted)
        self.assertIn("without a word", " ".join(logs.output))
        # A few steps more, not a second whole bound.
        self.assertEqual([c["recursion_limit"] for c in agent.configs],
                         [fritz_utils.AGENT_RECURSION_LIMIT,
                          min(fritz_utils.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS)])
        self.assertLess(mister_fritz.ASKED_AGAIN_STEPS, fritz_utils.AGENT_RECURSION_LIMIT)

    def test_a_tag_alone_or_white_space_is_no_word(self):
        for silence in (f"[mood:{mood_tags.MOODS[0]}] ", "  \n ", [{"type": "text", "text": " "}]):
            with self.subTest(silence=silence), self.assertLogs(mister_fritz.logger, "WARNING"):
                agent, out, _ = self._turn(self._ran(AIMessage(content=silence)),
                                           [("values", {"messages": [AIMessage(content="Here.")]})])
                self.assertEqual(len(agent.given), 2)
                self.assertEqual(out["messages"][-1].content, "Here.")

    def test_only_once(self):
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            agent, out, counted = self._turn(self._ran(AIMessage(content="")),
                                             [("values", {"messages": [AIMessage(content="")]})])
        self.assertEqual(len(agent.given), 2)
        self.assertEqual(out["messages"][-1].content, "")
        self.assertEqual(counted.count("agent.empty_reply"), 1)

    def test_words_a_stop_or_the_bound_are_not_asked_again(self):
        agent, out, counted = self._turn(self._ran(AIMessage(content="A sickle.")))
        self.assertEqual((len(agent.given), out["messages"][-1].content), (1, "A sickle."))
        self.assertNotIn("agent.empty_reply", counted)

        def stopped_in_the_model():
            yield from self._ran(AIMessage(content=""))
            raise mister_fritz._TurnCancelled()
        agent, out, counted = self._turn(stopped_in_the_model())
        self.assertEqual(len(agent.given), 1)
        self.assertEqual(out["messages"][-1].content, mister_fritz.INTERRUPTED_MARK.strip())
        self.assertNotIn("agent.empty_reply", counted)

        stop = threading.Event()

        def stopped_as_it_ended():                    # after the stream's last check
            yield from self._ran(AIMessage(content=""))
            stop.set()
        agent, _, counted = self._turn(stopped_as_it_ended(), cancel_event=stop)
        self.assertEqual(len(agent.given), 1)
        self.assertNotIn("agent.empty_reply", counted)

        def bound():
            from langgraph.errors import GraphRecursionError
            yield ("values", {"messages": [AIMessage(content="")]})
            raise GraphRecursionError("Recursion limit of 40 reached")
        flags = mister_fritz._TurnFlags()
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            agent, out, counted = self._turn(bound(), turn_flags=flags)
        self.assertTrue(flags.bound_hit)
        self.assertEqual(len(agent.given), 1)
        self.assertIn("round in circles", out["messages"][-1].content)
        self.assertNotIn("agent.empty_reply", counted)

    def test_a_time_on_discord_is_kept_in_words(self):
        """`<t:...>` is one to Discord alone: the web chat, a later turn
        elsewhere and what is remembered of this one read what is kept."""
        import scheduler
        reply = "I shall remind you on <t:1798131600:F> (<t:1798131600:R>), sir."
        for surface, shown in (("discord", reply), ("scheduler", reply), ("desk", None)):
            with self.subTest(surface=surface):
                flags = mister_fritz._TurnFlags()
                _, out, _ = self._turn(self._ran(AIMessage(content=reply)), surface=surface, turn_flags=flags)
                self.assertEqual(out["messages"][-1].content, scheduler.unstamped(reply))
                self.assertNotIn("<t:", out["messages"][-1].content)
                self.assertEqual(flags.stamped, shown)
        flags = mister_fritz._TurnFlags()
        self._turn(self._ran(AIMessage(content="At nine, sir.")), surface="discord", turn_flags=flags)
        self.assertIsNone(flags.stamped)

    def test_a_failed_asking_again_ends_the_turn_as_it_was(self):
        def fails():
            yield ("values", {"messages": [HumanMessage(content="note"), AIMessage(content="Half a thou")]})
            raise RuntimeError("Ollama went away")
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            agent, out, counted = self._turn(self._ran(AIMessage(content="")), fails())
        self.assertEqual(len(agent.given), 2)
        self.assertEqual(out["messages"][-1].content, "")
        self.assertIn("agent.empty_reply_failed", counted)
        self.assertIn("asking again failed (RuntimeError)", " ".join(logs.output))

    def test_the_bound_or_a_stop_while_asking_again(self):
        def bound():
            from langgraph.errors import GraphRecursionError
            yield ("values", {"messages": [HumanMessage(content=mister_fritz.SAY_SOMETHING), AIMessage(
                content="Still looking, sir.", tool_calls=[{"name": "gw2_account", "args": {}, "id": "c2"}])]})
            raise GraphRecursionError("Recursion limit of 8 reached")
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, counted = self._turn(self._ran(AIMessage(content="")), bound())
        reply = out["messages"][-1].content
        self.assertTrue(reply.startswith("Still looking, sir.\n\n") and "round in circles" in reply, reply)
        self.assertIn("agent.recursion_limit", counted)

        def stopped():
            yield ("messages", (_chunk("Half of it", "t2"), {}))
            raise mister_fritz._TurnCancelled()
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, _ = self._turn(self._ran(AIMessage(content="")), stopped())
        self.assertEqual(out["messages"][-1].content, "Half of it" + mister_fritz.INTERRUPTED_MARK)

    def test_no_plan_beneath_a_reply_cut_short(self):
        """By a stop or the bound (TestThePlanBeneathHisReply): the plans
        are let go. His words are kept as he said them, plan or not."""
        def flags(*plans):
            made = mister_fritz._TurnFlags()
            made.gw2_beneath = list(plans)
            return made

        kept = flags("Plan A")
        _, out, _ = self._turn(self._ran(AIMessage(content="Nearly there, sir.")), turn_flags=kept)
        self.assertEqual((out["messages"][-1].content, kept.gw2_beneath), ("Nearly there, sir.", ["Plan A"]))

        def stopped():
            yield ("messages", (_chunk("Half of it", "t1"), {}))
            raise mister_fritz._TurnCancelled()
        cut = flags("Plan A")
        _, out, _ = self._turn(stopped(), turn_flags=cut)
        self.assertEqual((out["messages"][-1].content, cut.gw2_beneath),
                         ("Half of it" + mister_fritz.INTERRUPTED_MARK, []))

        def bound():
            from langgraph.errors import GraphRecursionError
            yield ("values", {"messages": [AIMessage(content="Still looking, sir.", tool_calls=[
                {"name": "gw2_legendary", "args": {}, "id": "c2"}])]})
            raise GraphRecursionError("Recursion limit of 8 reached")
        cut = flags("Plan A")
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, _ = self._turn(bound(), turn_flags=cut)
        self.assertIn("round in circles", out["messages"][-1].content)
        self.assertEqual(cut.gw2_beneath, [])
        # /voice, the desk, a reminder: nothing to let go.
        _, out, _ = self._turn(stopped(), turn_flags=mister_fritz._TurnFlags())
        self.assertEqual(out["messages"][-1].content, "Half of it" + mister_fritz.INTERRUPTED_MARK)

    _UNREAD = ("error parsing tool call: raw=<169 characters, not kept>, err=invalid character 'T' looking "
               "for beginning of value")

    def _unread(self, *before):
        def run():
            yield from before
            raise ollama.ResponseError(self._UNREAD, 500)
        return run()

    def test_a_tool_call_ollama_could_not_read_is_asked_again(self):
        """Live: four calls refused, then one that wasn't JSON, and Ollama's
        500 ended the turn: "I'm afraid that did not go to plan"."""
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            agent, out, counted = self._turn(self._unread(*self._ran()),
                                             [("values", {"messages": [AIMessage(content="A sickle, sir.")]})])
        self.assertEqual(out["messages"][-1].content, "A sickle, sir.")
        again = agent.given[1]["messages"]
        self.assertEqual(again[:-1], self._ran()[0][1]["messages"])           # all it had, tool results too
        self.assertEqual(again[-1], ("user", mister_fritz.CALL_UNREAD))
        self.assertEqual(agent.configs[1]["recursion_limit"],
                         min(fritz_utils.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS))
        self.assertIn("agent.tool_call_unread", counted)
        self.assertNotIn("agent.empty_reply", counted)
        self.assertIn("could not read; asked once more", " ".join(logs.output))
        # Before anything was streamed back: from the turn's own input.
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            agent, out, _ = self._turn(self._unread(), [("values", {"messages": [AIMessage(content="Here.")]})])
        self.assertEqual(agent.given[1]["messages"][:-1], agent.given[0]["messages"])
        self.assertEqual(out["messages"][-1].content, "Here.")

    def test_only_once_and_only_that(self):
        def again():
            raise ollama.ResponseError("error parsing tool call: raw=<9 characters, not kept>, err=again", 500)
            yield
        agent = self._Runs(self._unread(*self._ran()), again())
        with self.assertLogs(mister_fritz.logger, "WARNING"), self.assertRaises(ollama.ResponseError) as caught, \
                patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            executor({"messages": [HumanMessage(content="q", id="h1")], "image_paths": [], "user_image_paths": []},
                     config={"metadata": {"user_id": "tester", "cancel_event": threading.Event()}})
        self.assertEqual(len(agent.given), 2)                              # asked again once, not a third time
        self.assertIn("err=again", str(caught.exception))                  # the second try's error, as it was
        for other in (ollama.ResponseError("model 'gpt-oss' not found", 404), RuntimeError("down")):
            def fails(e=other):
                raise e
                yield
            agent = self._Runs(fails())
            with self.subTest(other=other), self.assertRaises(type(other)), \
                    patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                    patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                    patch.object(mister_fritz, "get_user_profile", return_value={}):
                executor({"messages": [HumanMessage(content="q", id="h1")], "image_paths": [], "user_image_paths": []},
                         config={"metadata": {"user_id": "tester"}})
            self.assertEqual(len(agent.given), 1)

    def test_not_after_a_stop(self):
        stop = threading.Event()

        def stopped_then_unread():
            yield from self._ran()
            stop.set()
            raise ollama.ResponseError(self._UNREAD, 500)
        agent, out, counted = self._turn(stopped_then_unread(), cancel_event=stop)
        self.assertEqual(len(agent.given), 1)
        # They stopped him: that is what it says, and not that he failed.
        self.assertEqual(out["messages"][-1].content, mister_fritz.INTERRUPTED_MARK.strip())
        self.assertIn("turn_cancelled", counted)

    def test_nor_as_an_error_when_stopped_while_asked_again(self):
        stop = threading.Event()

        def stopped_then_unread():
            stop.set()
            raise ollama.ResponseError(self._UNREAD, 500)
            yield
        for first in (self._unread(*self._ran()), self._ran(AIMessage(content=""))):
            stop.clear()
            with self.assertLogs(mister_fritz.logger, "WARNING"):
                agent, out, counted = self._turn(first, stopped_then_unread(), cancel_event=stop)
            self.assertEqual(len(agent.given), 2)
            self.assertEqual(out["messages"][-1].content, mister_fritz.INTERRUPTED_MARK.strip())
            self.assertIn("turn_cancelled", counted)

    def test_a_drawing_is_kept_once(self):
        drawn = ToolMessage(content="output/cat.png", name="generate_image", tool_call_id="c9")
        first = [SystemMessage(content="persona"), HumanMessage(content="draw a cat"), drawn]
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, _ = self._turn([("values", {"messages": [*first, AIMessage(content="")]})],
                                   [("values", {"messages": [*first, HumanMessage(content="note"),
                                                             AIMessage(content="Your cat.")]})])
        self.assertEqual(out["image_paths"], ["output/cat.png"])
        self.assertEqual(out["messages"][-1].content, "Your cat.")

    def test_a_pending_tool_call_or_nothing_at_all_is_not_silence(self):
        self.assertFalse(mister_fritz._said_nothing({"messages": self._TOOL[:1]}))
        self.assertFalse(mister_fritz._said_nothing({"messages": self._TOOL}))      # a tool's output last
        self.assertFalse(mister_fritz._said_nothing(None))
        self.assertFalse(mister_fritz._said_nothing({"messages": []}))
        self.assertTrue(mister_fritz._said_nothing({"messages": [AIMessage(content="")]}))
        self.assertEqual(mister_fritz._without_the_silence(self._TOOL), self._TOOL)

    def test_its_words_are_streamed(self):
        calls = []
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            self._turn(self._ran(AIMessage(content="")),
                       [("messages", (_chunk("A sickle, sir.", "t2"), {})),
                        ("values", {"messages": [AIMessage(content="A sickle, sir.")]})],
                       streaming_callback=lambda d, a, r: calls.append((d, a, r)))
        self.assertEqual(calls, [("A sickle, sir.", "A sickle, sir.", True)])


class TestAFailedRenderIsNotAnImagePath(unittest.TestCase):
    """generate_image's result is collected by NAME into image_paths, and
    Discord opens each entry as a file. Now that a raising tool comes back as
    a ToolMessage instead of killing the turn, that message carries a sentence
    where a path used to be."""

    def _state(self):
        return {"messages": [HumanMessage(content="draw me a cat", id="h1")],
                "image_paths": [], "user_image_paths": []}

    def test_an_error_from_generate_image_is_left_out(self):
        failed = ToolMessage(content="generate_image failed with RuntimeError. Tell the "
                                     "person it did not work, and carry on without it.",
                             name="generate_image", tool_call_id="c1", status="error")
        agent = _RecordingAgent(script=[("values", {"messages": [
            failed, AIMessage(content="I could not draw it.")]})])
        out = _run_executor(self._state(), agent)
        self.assertEqual(out["image_paths"], [])

    def test_a_real_render_still_arrives(self):
        drawn = ToolMessage(content="output/cat.png", name="generate_image",
                            tool_call_id="c1")
        agent = _RecordingAgent(script=[("values", {"messages": [
            drawn, AIMessage(content="Your cat.")]})])
        out = _run_executor(self._state(), agent)
        self.assertEqual(out["image_paths"], ["output/cat.png"])


class TestATurnThatHitsItsBoundEndsInWords(unittest.TestCase):
    """GraphRecursionError escaping the executor is caught far away in
    on_message, which replaces the placeholder — and everything streamed into
    it — with the generic failure copy, and leaves the thread holding a
    half-finished turn."""

    class _Looping:
        """Streams one real payload, then hits the bound."""

        def stream(self, inputs, config=None, stream_mode=None):
            from langgraph.errors import GraphRecursionError
            yield ("values", {"messages": [AIMessage(content="Let me look that up.")]})
            raise GraphRecursionError("Recursion limit of 40 reached")

    def test_the_person_is_told_plainly_and_it_is_counted(self):
        state = {"messages": [HumanMessage(content="do the thing", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz.METRICS, "increment") as counted, \
             self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            out = _run_executor(state, self._Looping())
        reply = out["messages"][-1].content
        self.assertIn("Let me look that up.", reply)      # what was streamed survives
        self.assertIn("round in circles", reply)
        self.assertIn("agent.recursion_limit", [c.args[0] for c in counted.call_args_list])
        self.assertIn("super-step bound", " ".join(logs.output))

    class _StreamedThenLooping:
        """Streams `said` as tokens (if any), then hits the bound."""

        def __init__(self, said):
            self.said = said

        def stream(self, inputs, config=None, stream_mode=None):
            from langgraph.errors import GraphRecursionError
            if self.said:
                yield ("messages", (_chunk(self.said, "t1"), {}))
            yield ("values", {"messages": [AIMessage(content=self.said)]})
            raise GraphRecursionError("Recursion limit of 40 reached")

    def _streamed(self, said):
        calls = []
        state = {"messages": [HumanMessage(content="do the thing", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        metadata = {"user_id": "tester", "streaming_callback": lambda d, a, r: calls.append((d, a, r))}
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=self._StreamedThenLooping(said)), \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}), \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            out = executor(state, config={"metadata": metadata})
        return calls, out["messages"][-1].content

    def test_why_it_stopped_is_streamed_too(self):
        """A consumer that reads only the stream (the web chat, the desk's
        voice) hears why, not just the last preamble."""
        calls, reply = self._streamed("Let me try that again, sir.")
        delta, accumulated, restart = calls[-1]
        self.assertTrue(delta.startswith("\n\n") and "round in circles" in delta, delta)
        self.assertFalse(restart, "more of the same segment")
        self.assertEqual(accumulated, reply, "the note follows what was streamed, as it does the reply here")
        # With nothing streamed before, it is the whole of a new segment.
        calls, reply = self._streamed("")
        self.assertEqual(calls, [(reply, reply, True)])
        self.assertIn("round in circles", reply)
        # Sent at once, however short a delta the emitter would hold back.
        with patch.object(mister_fritz, "STREAM_MIN_CHARS", 999):
            calls, reply = self._streamed("Let me try that again, sir.")
        self.assertEqual([a for _d, a, _r in calls][-1], reply)

    class _ToolsThenLooping:
        """A turn's own messages, as the agent's last values before the bound:
        `before` from the history window, the turn's question, then `turn`.
        Each of `streamed` is streamed as its own segment first."""

        def __init__(self, turn, before=(), streamed=()):
            self.turn, self.before, self.streamed = list(turn), list(before), list(streamed)

        def stream(self, inputs, config=None, stream_mode=None):
            from langgraph.errors import GraphRecursionError
            for i, said in enumerate(self.streamed):
                yield ("messages", (_chunk(said, f"s{i}"), {}))
            yield ("values", {"messages": [*self.before, HumanMessage(content="do the thing"), *self.turn]})
            raise GraphRecursionError("Recursion limit of 40 reached")

    @staticmethod
    def _call(name, n):
        return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": f"c{n}"}])

    def _bounded(self, agent):
        state = {"messages": [HumanMessage(content="do the thing", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            return _run_executor(state, agent)["messages"][-1].content

    def test_never_a_tools_raw_output(self):
        """At AGENT_RECURSION_LIMIT the last message is a tool's: the reply
        was its raw output and the note (PR 9's live check)."""
        raw = '{"results": [{"url": "https://example.com", "snippet": "raw"}]}'
        reply = self._bounded(self._ToolsThenLooping([
            AIMessage(content="Let me look that up.", tool_calls=[{"name": "search_web", "args": {}, "id": "c0"}]),
            ToolMessage(content=raw, name="search_web", tool_call_id="c0"),
            AIMessage(content="One more try, sir.", tool_calls=[{"name": "search_web", "args": {}, "id": "c1"}]),
            self._call("search_web", 2),
            ToolMessage(content=raw, name="search_web", tool_call_id="c2"),
        ]))
        self.assertNotIn("results", reply)
        self.assertTrue(reply.startswith("One more try, sir.\n\n"), reply)
        self.assertIn("round in circles", reply)
        self.assertNotIn("Let me look that up.", reply, "the last thing said, not every preamble")

    def test_only_this_turns_words_without_their_mood(self):
        # Nothing said in this turn: the note alone, never an answer from
        # before the question.
        reply = self._bounded(self._ToolsThenLooping(
            [self._call("search_web", 0), ToolMessage(content="raw", name="search_web", tool_call_id="c0")],
            before=[HumanMessage(content="and yesterday?"), AIMessage(content="An answer from yesterday.")]))
        self.assertTrue(reply.startswith("I found myself going round in circles"), reply)
        reply = self._bounded(self._ToolsThenLooping([
            AIMessage(content="[mood:joy] Splendid, let me see.", tool_calls=[{"name": "x", "args": {}, "id": "c0"}]),
            ToolMessage(content="raw", name="x", tool_call_id="c0")]))
        self.assertTrue(reply.startswith("Splendid, let me see.\n\n"), reply)
        # A part that was only a tag shows nothing, here or in the stream.
        reply = self._bounded(self._ToolsThenLooping([
            AIMessage(content="Let me see.", tool_calls=[{"name": "x", "args": {}, "id": "c0"}]),
            ToolMessage(content="raw", name="x", tool_call_id="c0"),
            AIMessage(content="[mood:joy]", tool_calls=[{"name": "x", "args": {}, "id": "c1"}]),
            ToolMessage(content="raw", name="x", tool_call_id="c1")]))
        self.assertTrue(reply.startswith("I found myself going round in circles"), reply)

    def test_the_reply_is_what_the_stream_ended_on(self):
        calls = []
        state = {"messages": [HumanMessage(content="do the thing", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        metadata = {"user_id": "tester", "streaming_callback": lambda d, a, r: calls.append((d, a, r))}
        agent = self._ToolsThenLooping([
            AIMessage(content="Let me look.", tool_calls=[{"name": "x", "args": {}, "id": "c0"}]),
            ToolMessage(content="raw", name="x", tool_call_id="c0"),
            AIMessage(content="Once more.", tool_calls=[{"name": "x", "args": {}, "id": "c1"}]),
            ToolMessage(content="raw", name="x", tool_call_id="c1"),
            self._call("x", 2), ToolMessage(content="raw", name="x", tool_call_id="c2"),
        ], streamed=["Let me look.", "Once more."])
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
             patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
             patch.object(mister_fritz, "get_user_profile", return_value={}), \
             self.assertLogs(mister_fritz.logger, "WARNING"):
            reply = executor(state, config={"metadata": metadata})["messages"][-1].content
        self.assertEqual(calls[-1][1], reply)
        self.assertTrue(reply.startswith("Once more.\n\n"), reply)

    def test_a_turn_that_does_not_hit_it_says_nothing_about_circles(self):
        state = {"messages": [HumanMessage(content="hello", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        out = _run_executor(state, _RecordingAgent(reply="Good day."))
        self.assertNotIn("circles", out["messages"][-1].content)


class TestWhatABadCallsLogNames(unittest.TestCase):
    """_rejected names what the tool itself rejects (its args_schema, which
    LangGraph's tool node calls it with) in its schema's own words: field
    names and pydantic's codes, never a value or a key the model made up.
    Each case is checked against tool.invoke, which the tool node calls."""

    @staticmethod
    def named(t, args):
        request = MagicMock()
        request.tool = t
        request.tool_call = {"name": t.name, "args": args, "id": "c1"}
        return mister_fritz._rejected(request)

    @staticmethod
    def strict():
        from pydantic import BaseModel, ConfigDict, Field, field_validator
        from langchain_core.tools import StructuredTool

        class Args(BaseModel):
            model_config = ConfigDict(extra="forbid")
            q: str
            start: str = Field("", alias="from")

            @field_validator("q")
            @classmethod
            def not_twice(cls, value):
                if value == "xx":
                    raise ValueError("not that")
                return value

        def lookup(q: str, start: str = "") -> str:
            raise RuntimeError("the body ran")

        return StructuredTool.from_function(lookup, name="lookup", description="Look it up.", args_schema=Args)

    def test_what_the_tool_rejects_is_named(self):
        from pydantic import ValidationError
        t = self.strict()
        for args, said in (({"q": "a", "Zojja's key": "Zojja's words"}, "another argument (extra_forbidden)"),
                           ({"q": "xx"}, "q (value_error)"),
                           ({"q": "a", "from": 5}, "start (string_type)"),
                           ({}, "q (missing)"),
                           ({"q": 1, "from": 2}, "q (string_type), start (string_type)")):
            with self.subTest(args=args):
                with self.assertRaises(ValidationError):
                    t.invoke(args)
                self.assertEqual(self.named(t, args), said)

    def test_a_call_the_tool_takes_names_nothing(self):
        """Its schema coerces what a stricter copy would refuse: the body ran."""
        from pydantic import BaseModel, ConfigDict
        from langchain_core.tools import StructuredTool

        class Args(BaseModel):
            model_config = ConfigDict(coerce_numbers_to_str=True)
            q: str

        def lookup(q: str) -> str:
            raise RuntimeError("the body ran")

        t = StructuredTool.from_function(lookup, name="lookup", description="Look it up.", args_schema=Args)
        with self.assertRaisesRegex(RuntimeError, "the body ran"):
            t.invoke({"q": 5})
        self.assertEqual(self.named(t, {"q": 5}), "")
        self.assertEqual(self.named(self.strict(), {"q": "a", "from": "b"}), "")

    def test_injected_arguments_are_left_out(self):
        """LangGraph fills these in; the model never gives them."""
        from typing import Annotated
        from langchain_core.runnables import RunnableConfig
        from langchain_core.tools import InjectedToolCallId

        @tool
        def look(q: int, config: RunnableConfig, call: Annotated[str, InjectedToolCallId]) -> str:
            """Look."""
            return ""

        self.assertEqual(self.named(look, {"q": "many"}), "q (int_parsing)")
        self.assertEqual(self.named(look, {"q": 3}), "")

    def test_repeats_are_told_once_and_only_a_few(self):
        @tool
        def add(nums: list[int]) -> str:
            """Add."""
            return ""

        @tool
        def six(a: int, b: int, c: int, d: int, e: int, f: int) -> str:
            """Six."""
            return ""

        self.assertEqual(self.named(add, {"nums": ["x"] * 7}), "nums (int_parsing)")
        self.assertEqual(self.named(six, {}), "a (missing), b (missing), c (missing), d (missing), …")

    def test_it_never_raises(self):
        from pydantic import BaseModel, ValidationError

        class Need(BaseModel):
            x: int

        try:
            Need.model_validate({})
        except ValidationError as error:
            invalid = error
        for raised in (invalid, RuntimeError("no")):
            with self.subTest(raised=type(raised).__name__):
                broken = MagicMock()
                type(broken).args_schema = property(lambda self, e=raised: (_ for _ in ()).throw(e))
                self.assertEqual(self.named(broken, {"x": 1}), "")
        request = MagicMock()
        request.tool = None
        self.assertEqual(mister_fritz._rejected(request), "")
        request.tool, request.tool_call = self.strict(), {"args": "not a dict"}
        self.assertEqual(mister_fritz._rejected(request), "")
