"""
What he still knows of a conversation as it goes on: after a trim, after a turn
that failed, and in a turn that looks up more than his model can hold.
"""
import asyncio
import itertools
import unittest
from typing import Any
from unittest.mock import patch

from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool

import fritz_utils
import mister_fritz
import setup_steps
import tokens
from fritz_utils import MessageSource
from mister_fritz import LEFT_OUT, NEVER_ANSWERED, READ_TOO_MUCH

_NUMBERS = itertools.count(1)
CONTEXT = 32768


def _said(messages) -> list[str]:
    return [str(m.content) for m in messages]


def _exchanges(n: int) -> list:
    return [m for i in range(n) for m in (HumanMessage(content=f"q{i}", id=f"h{i}"), AIMessage(content=f"a{i}", id=f"a{i}"))]


class _Model(BaseChatModel):
    """Says what it is told to, and keeps what it was given each time, as
    Ollama hands it on: what is past its context goes from the front, all but
    the system prompt and the last message."""

    says: list
    given: Any = None
    whole: Any = None

    @property
    def _llm_type(self) -> str:
        return "keeps-what-it-was-given"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self, messages):
        self.whole.append(list(messages))
        fits = list(messages)
        while len(fits) > 2 and sum(tokens.about(str(m.content)) for m in fits) > CONTEXT:
            del fits[1 if isinstance(fits[0], SystemMessage) else 0]
        self.given.append(fits)
        said = self.says.pop(0) if self.says else "Very well, sir."
        if isinstance(said, Exception):
            raise said
        return AIMessage(content=said) if isinstance(said, str) else said

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        said = self._next(messages)
        yield ChatGenerationChunk(message=AIMessageChunk(content=said.content, tool_calls=said.tool_calls))


class _Turns(unittest.TestCase):
    """Whole turns, through the real graph and the real agent."""

    def setUp(self):
        self.thread = f"keeping-{next(_NUMBERS)}"
        self.model = _Model(says=[], given=[], whole=[])
        self.tools: list = []
        for name, value in (("search_memories_internal", "{}"), ("get_user_profile", {}), ("extract_memories_background", None)):
            p = patch.object(mister_fritz, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(mister_fritz, "_summarize_and_profile")
        self.summed = p.start()
        self.addCleanup(p.stop)

    def ask(self, words: str, *says, **kwargs) -> dict:
        self.model.says[:] = says
        agent = create_agent(self.model, tools=self.tools, middleware=mister_fritz._agent_middleware())
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=agent), \
                patch.object(mister_fritz, "SUMMARIZE_ASYNC", False):
            return mister_fritz.ask_stuff(words, MessageSource.LOCAL, "local-keeping", thread_id=self.thread, **kwargs)

    def kept(self) -> list:
        return mister_fritz.app.get_state({"configurable": {"thread_id": self.thread}}).values.get("messages", [])


class TestATrimKeepsTheTalkUnderWay(_Turns):
    def test_he_never_loses_the_last_few_exchanges(self):
        """Every fifteenth exchange all but one was gone from what he read."""
        for n in range(24):
            self.ask(f"question {n}", f"answer {n}")
            seen = " ".join(_said(self.model.given[-1]))
            for before in range(max(0, n - 5), n):
                self.assertIn(f"answer {before}", seen, f"as he was asked question {n}")
        self.assertGreaterEqual(self.summed.call_count, 1)
        self.assertLessEqual(len(self.kept()), fritz_utils.SUMMARIZE_THRESHOLD)

    def test_what_goes_is_summed_up_once_and_what_stays_isnt_yet(self):
        for n in range(27):
            self.ask(f"question {n}", f"answer {n}")
        summed = [m for call in self.summed.call_args_list for m in _said(call.args[0])]
        self.assertGreaterEqual(self.summed.call_count, 2)
        self.assertEqual(len(summed), len(set(summed)), "none twice")
        self.assertEqual(summed + _said(self.kept()), [x for n in range(27) for x in (f"question {n}", f"answer {n}")])

    def trimmed(self, messages, threshold=30) -> list[str]:
        with patch.object(mister_fritz, "SUMMARIZE_THRESHOLD", threshold), patch.object(mister_fritz, "SUMMARIZE_ASYNC", False):
            gone = {m.id for m in mister_fritz.summarize_conversation({"messages": messages}, {"metadata": {"user_id": "u"}})["messages"]}
        return [m.id for m in messages if m.id not in gone]

    def test_what_stays_begins_with_the_person(self):
        self.assertEqual(self.trimmed(_exchanges(16)), [m.id for m in _exchanges(16)[-12:]])
        # A question that failed has the pairs out of step.
        odd = [*_exchanges(15), HumanMessage(content="lost", id="lost"), HumanMessage(content="q", id="h-last"), AIMessage(content="a", id="a-last")]
        stays = self.trimmed(odd)
        self.assertTrue(stays[0].startswith("h") and len(stays) <= 12, stays)

    def test_a_small_threshold_still_trims(self):
        """Else a summary would be made at every turn."""
        for threshold, stay in ((4, 2), (8, 4), (1, 2), (0, 2), (200, 12)):
            with self.subTest(threshold=threshold):
                self.assertEqual(len(self.trimmed(_exchanges(110), threshold)), stay)

    def test_a_question_that_failed_goes_into_the_summary_as_one(self):
        self.trimmed([HumanMessage(content="lost", id="lost"), *_exchanges(16)])
        said = _said(self.summed.call_args.args[0])
        self.assertEqual(said[:3], ["lost", NEVER_ANSWERED, "q0"])


class TestAQuestionThatWasNeverAnswered(_Turns):
    def fails(self, words: str) -> None:
        with self.assertRaises(ConnectionError):
            self.ask(words, ConnectionError("Ollama is away"))

    def test_the_next_message_doesnt_come_behind_open_questions(self):
        self.ask("Good morning", "Good morning, sir.")
        for words in ("Add milk to my list", "Fritz?", "What's the weather?"):
            self.fails(words)
        self.ask("Good evening", "Good evening, sir.")
        given = self.model.given[-1][1:]
        self.assertEqual([m.type for m in given], ["human", "ai"] * 4 + ["human"])
        self.assertEqual(_said(given)[2:8], ["Add milk to my list", NEVER_ANSWERED, "Fritz?", NEVER_ANSWERED, "What's the weather?", NEVER_ANSWERED])
        self.assertIn("Good evening", given[-1].content)

    def test_try_again_still_has_something_to_mean(self):
        self.fails("Add milk to my list")
        self.ask("Try again, please")
        self.assertIn("Add milk to my list", _said(self.model.given[-1]))

    def test_it_is_told_and_not_kept(self):
        """Kept, it would count as an exchange, and close a Guild Wars 2 follow-up."""
        self.fails("Add milk to my list")
        self.ask("Good evening", "Good evening, sir.")
        self.assertEqual(_said(self.kept()), ["Add milk to my list", "Good evening", "Good evening, sir."])

    def test_the_same_words_each_time(self):
        """Or he reads the whole of what follows anew at every message."""
        self.fails("Add milk to my list")
        self.ask("Good evening", "Good evening, sir.")
        self.ask("How are you?", "Well, sir.")
        first, second = (_said(given) for given in self.model.given[-2:])
        self.assertEqual(second[:3], first[:3])
        self.assertEqual(second[2], NEVER_ANSWERED)

    def test_nothing_is_added_to_a_conversation_that_went_well(self):
        self.assertEqual(mister_fritz._closed(_exchanges(3)), _exchanges(3))
        self.assertEqual(mister_fritz._closed([]), [])


def _calls(*numbers) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "read_page", "args": {"number": n}, "id": f"call-{n}"} for n in numbers])


def _figures(n: int, rows: int = 100) -> str:
    return f"PAGE {n}\n" + "\n".join(" | ".join(f"{(n + i * 7919 + j * 104729) % 100000 / 100:.2f}" for j in range(8)) for i in range(rows))


class TestATurnThatLooksUpMoreThanFits(_Turns):
    QUESTION = "Compare these pages, and leave out anything of sport"

    def setUp(self):
        super().setUp()

        @tool
        def read_page(number: int) -> str:
            """Read a page of figures."""
            return _figures(number) if number else "There is no such page."

        self.tools = [read_page]
        self.each = tokens.about(_figures(1))

    def asked(self, pages: int, at_once: bool = False, **kwargs) -> dict:
        steps = [_calls(*range(1, pages + 1))] if at_once else [_calls(n) for n in range(1, pages + 1)]
        return self.ask(self.QUESTION, *steps, "The third is the dearest, sir.", **kwargs)

    def pages(self, given) -> list[str]:
        return [m.content.split("\n")[0] for m in given if isinstance(m, ToolMessage)]

    def test_what_was_asked_is_always_there(self):
        """Four pages of figures pushed it out of what the model read, and he
        answered of the last one, not knowing what was asked."""
        for at_once in (False, True):
            with self.subTest(at_once=at_once), self.assertLogs("mister_fritz", "WARNING"):
                self.thread = f"keeping-{next(_NUMBERS)}"
                self.asked(8, at_once)
                for given in self.model.given:
                    self.assertTrue(any(self.QUESTION in s for s in _said(given)))
                    self.assertLessEqual(sum(map(mister_fritz._tokens_of, given)), CONTEXT - fritz_utils.ANSWER_MAX_TOKENS)
                self.assertEqual(self.pages(self.model.given[-1])[-1], "PAGE 8", "the newest, which he hasn't read")

    def test_the_oldest_go_and_no_more_than_must(self):
        with self.assertLogs("mister_fritz", "WARNING"):
            self.asked(7)
        room = CONTEXT - fritz_utils.ANSWER_MAX_TOKENS
        for whole in self.model.given:
            pages = self.pages(whole)
            out = [p for p in pages if p.startswith("(Left out")]
            self.assertEqual(pages[:len(out)], out, "the oldest first")
            if out:
                self.assertGreater(sum(map(mister_fritz._tokens_of, whole)) + self.each, room, "one more would have fitted")
        # What was left out once stays so: the model would read it all anew.
        counts = [sum(m.content == LEFT_OUT for m in given if isinstance(m, ToolMessage)) for given in self.model.given]
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1], 0)

    def test_they_are_told_and_it_is_logged_once(self):
        heard = []
        with patch.object(mister_fritz.METRICS, "increment") as counted, self.assertLogs("mister_fritz", "WARNING"):
            said = self.ask(self.QUESTION, *(_calls(n) for n in (1, 2, 3, 4, 5, 0)), "The third is the dearest, sir.",
                            streaming_callback=lambda delta, so_far, restart: heard.append(so_far))
        self.assertEqual(said["text"], f"The third is the dearest, sir.\n\n{READ_TOO_MUCH}")
        self.assertEqual(heard[-1], said["text"], "as it is streamed too")
        left = [sum(m.content == LEFT_OUT for m in given) for given in self.model.given]
        self.assertEqual(left[-2:], [1, 1], "still out as he answers")
        self.assertEqual(sum(c.args[0] == "agent.left_out" for c in counted.call_args_list), 1)

    def test_it_is_said_of_what_the_answer_was_given_without(self):
        """Asked once more with less beside it, a tool taken away say, he may have had it all."""
        flags = mister_fritz._TurnFlags()
        messages = self.results(*(_figures(n) for n in range(6)))
        with patch.object(mister_fritz, "_flags_of_this_turn", return_value=flags), self.assertLogs("mister_fritz", "WARNING"):
            self.fitted(messages)
            self.assertGreater(flags.left_out, 0)
            self.fitted(messages[:5])
        self.assertEqual(flags.left_out, 0)

    def test_an_ordinary_turn_is_left_alone(self):
        said = self.asked(2)
        self.assertEqual(said["text"], "The third is the dearest, sir.")
        self.assertEqual(self.pages(self.model.given[-1]), ["PAGE 1", "PAGE 2"])
        # The next one too: what a turn looked up isn't in the conversation.
        with self.assertLogs("mister_fritz", "WARNING"):
            self.asked(6)
        self.assertEqual(self.ask("Thank you", "Not at all.")["text"], "Not at all.")

    def fitted(self, messages, tools=()) -> list:
        seen = []
        request = ModelRequest(model=self.model, messages=messages, tools=list(tools))
        mister_fritz._TheQuestionStays().wrap_model_call(request, seen.append)
        again = []

        async def later(r):
            again.append(r)
        asyncio.run(mister_fritz._TheQuestionStays().awrap_model_call(request, later))
        self.assertEqual(_said(seen[0].messages), _said(again[0].messages))
        self.assertEqual(_said(request.messages), _said(messages), "the agent's own are as they were")
        return seen[0].messages

    def results(self, *contents) -> list:
        return [HumanMessage(content=self.QUESTION), *(m for i, content in enumerate(contents) for m in (
            _calls(i), ToolMessage(content=content, tool_call_id=f"call-{i}", name="read_page", id=f"t{i}")))]

    def test_one_result_alone_can_be_too_long(self):
        """A tool with no limit of its own pushed the question out by itself."""
        @tool
        def read_page(number: int) -> str:
            """Read a page of figures."""
            return _figures(number, rows=900)

        self.tools = [read_page]
        said = self.asked(1)
        given = self.model.given[-1]
        self.assertTrue(any(self.QUESTION in s for s in _said(given)))
        page = given[-1].content
        self.assertTrue(page.startswith("PAGE 1\n") and page.endswith(mister_fritz.CUT_SHORT))
        self.assertLessEqual(tokens.about(page), mister_fritz.LONGEST_RESULT + 50)
        self.assertEqual(said["text"], "The third is the dearest, sir.", "the model was told, as by any tool that stops short")
        # Nor does it cost him the others.
        self.asked(2)
        self.assertNotIn(LEFT_OUT, _said(self.model.given[-1]))

    def test_a_call_is_as_long_as_it_is_sent(self):
        """Not with each Russian letter as six: a page he had written was
        counted for twelve, and what he had read before it left out."""
        page = "Сегодня утром он пошёл на рынок и купил много свежих фруктов. " * 120
        wrote = AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"path": "a.txt", "content": page}, "id": "w"}])
        self.assertLess(mister_fritz._tokens_of(wrote), tokens.about(page) + 60)

        def much(number: int) -> str:
            """Read."""
        much.__doc__ = page
        self.assertLess(mister_fritz._TheQuestionStays()._of_the_tools([tool(much)]), tokens.about(page) + 100)

    def test_what_is_short_stays(self):
        """A refusal is counted by its words, and a picture's place is no gain."""
        refusal = "No. " * 200 + mister_fritz.NOT_THIS_TURN[0]
        with self.assertLogs("mister_fritz", "WARNING"):
            left = self.fitted(self.results(refusal, "C:/pictures/a.png", *(_figures(n) for n in range(6))))
        said = [m.content for m in left if isinstance(m, ToolMessage)]
        self.assertEqual(said[:3], [refusal, "C:/pictures/a.png", LEFT_OUT])
        self.assertEqual([m.tool_call_id for m in left if isinstance(m, ToolMessage)], [f"call-{i}" for i in range(8)])

    def test_the_tools_and_the_calls_count(self):
        """His tools alone are some 8,000 tokens for the owner."""
        def much(number: int) -> str:
            """Read."""
        much.__doc__ = "Read. " + "It reads one page of the many. " * 900
        messages = self.results(*(_figures(n) for n in range(4)))
        self.assertNotIn(LEFT_OUT, _said(self.fitted(messages)))
        with self.assertLogs("mister_fritz", "WARNING"):
            self.assertIn(LEFT_OUT, _said(self.fitted(messages, [tool(much)])))
        long = AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"content": _figures(9)}, "id": "w"}])
        with self.assertLogs("mister_fritz", "WARNING"):
            self.assertIn(LEFT_OUT, _said(self.fitted([*messages[:-2], long, ToolMessage(content="done", tool_call_id="w"), *messages[-2:]])))

    def test_only_this_turns_go(self):
        """A note to the model that isn't the person's begins no turn."""
        messages = [*self.results(*(_figures(n) for n in range(6))), HumanMessage(content=mister_fritz.SAY_SOMETHING)]
        with self.assertLogs("mister_fritz", "WARNING"):
            self.assertIn(LEFT_OUT, _said(self.fitted(messages)))
        messages[-1] = HumanMessage(content="And now?")
        self.assertNotIn(LEFT_OUT, _said(self.fitted(messages)))

    def test_another_context(self):
        messages = self.results(*(_figures(n) for n in range(6)))
        with patch.object(fritz_utils, "MODEL_CONTEXT", 0):
            self.assertNotIn(LEFT_OUT, _said(self.fitted(messages)), "left to Ollama")
        with patch.object(fritz_utils, "MODEL_CONTEXT", 131072):
            self.assertNotIn(LEFT_OUT, _said(self.fitted(messages)))
        with patch.object(fritz_utils, "MODEL_CONTEXT", 8192), self.assertLogs("mister_fritz", "WARNING"):
            self.assertEqual(_said(self.fitted(messages)).count(LEFT_OUT), 5, "never the newest")
        with patch.object(fritz_utils, "ANSWER_MAX_TOKENS", 0), self.assertLogs("mister_fritz", "WARNING"):
            self.assertIn(LEFT_OUT, _said(self.fitted(messages)), "an answer without a limit has room kept for it as well")

    def test_it_is_his_models_own_context(self):
        self.assertEqual(fritz_utils.MODEL_CONTEXT, setup_steps.CONTEXT)

    def test_said_beneath_one_that_ran_on_too(self):
        with patch.object(mister_fritz, "_ran_on", return_value=True), self.assertLogs("mister_fritz", "WARNING"):
            said = self.asked(5)
        self.assertTrue(said["text"].endswith(f"\n\n{READ_TOO_MUCH}\n\n{mister_fritz.RAN_ON}"))


if __name__ == "__main__":
    unittest.main()
