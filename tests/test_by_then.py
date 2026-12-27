"""A turn that is stopped says what it had done by then (plan 27, no. 35).

A reminder set just before he was stopped stayed set, while the tool's answer
went with the turn: neither the person nor his next turn knew of it. Each tool
that does something notes it on the turn (fritz_utils.did), and a reply cut
short ends with that (mister_fritz._by_then), kept with the conversation too.

The turns here run the real agent and graph with test_cancel's models.
"""
import subprocess
import tempfile
import threading
import types
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool

import agent_tools
import discord_polls
import file_tools
import fritz_utils
import mister_fritz
import programs
from mister_fritz import INTERRUPTED_MARK
from test_cancel import _Harness, _NarratesThenCallsATool, _SlowModel

STANDS = "What was done stands unless you tell me otherwise."


class _CallsThenGoesOn(_SlowModel):
    """Calls `slow_lookup`, then answers a word at a time."""

    heard: Any = None

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        if self.record.calls:
            yield from super()._stream(messages, stop, run_manager, **kwargs)
            return
        self.record.calls += 1
        yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
            {"name": "slow_lookup", "args": "{}", "id": "call_1", "index": 0, "type": "tool_call_chunk"}]))


class TestAStoppedTurnSaysWhatItDid(_Harness):

    def setUp(self):
        super().setUp()
        self.stop = threading.Event()

    def doing(self, *acts, stops=True):
        """A tool that has done `acts`, and is told to stop meanwhile."""
        from langchain_core.runnables import RunnableConfig

        @tool
        def slow_lookup(config: RunnableConfig) -> str:
            """Do something."""
            if stops:
                self.stop.set()
            for act in acts:
                fritz_utils.did(config, act)
            return "done"
        return slow_lookup

    def stopped(self, *acts):
        agent = self.real_agent(_NarratesThenCallsATool(record=self.record), tools=[self.doing(*acts)])
        return self.ask(agent, streaming_callback=lambda *a: None, cancel_event=self.stop)

    def test_stopped_while_the_tool_ran(self):
        """The commonest: the tool's answer never reaches the turn at all."""
        said = self.stopped("set a reminder for four")
        line = f"By then I had already set a reminder for four. {STANDS}"
        self.assertTrue(said["interrupted"])
        self.assertEqual(said["text"], f"Let me look.\n\n{line}{INTERRUPTED_MARK}")
        self.assertEqual(said["by_then"], line)
        # His next turn reads it here.
        self.assertEqual(self.stored_messages()[-1].content, said["text"])

    def test_stopped_as_he_told_them(self):
        agent = self.real_agent(_CallsThenGoesOn(record=self.record), tools=[self.doing("set a reminder for four", stops=False)])
        callback, _seen = self.cancel_after(self.stop, 3)
        said = self.ask(agent, streaming_callback=callback, cancel_event=self.stop)
        self.assertTrue(said["text"].startswith("w0 w1 w2"), said["text"])
        self.assertTrue(said["text"].endswith(f"\n\nBy then I had already set a reminder for four. {STANDS}{INTERRUPTED_MARK}"), said["text"])

    def test_not_in_the_code_he_was_writing(self):
        """Discord shows no time there, and it looked like his code."""
        model = _NarratesThenCallsATool(record=self.record)
        agent = self.real_agent(model, tools=[self.doing("set a reminder for four")])
        real = type(model)._stream

        def in_code(it, *args, **kwargs):
            yield ChatGenerationChunk(message=AIMessageChunk(content="So:\n```python\nprint(1)\n"))
            yield from real(it, *args, **kwargs)
        with patch.object(type(model), "_stream", in_code):
            said = self.ask(agent, streaming_callback=lambda *a: None, cancel_event=self.stop)
        self.assertEqual(said["text"], "So:\n```python\nprint(1)\nLet me look.\n```\n\n"
                                       f"By then I had already set a reminder for four. {STANDS}{INTERRUPTED_MARK}")

    def test_it_tells_no_reply_from_another(self):
        """A reply on Discord to one of his is looked for by eight words in a
        row (_placed), which this line has on every reply cut short: taken for
        another's, a Guild Wars 2 answer passed for an ordinary one."""
        line = mister_fritz._by_then(["set a reminder for four"])
        tea, gold = (AIMessage(content=f"{said}\n\n{line}{INTERRUPTED_MARK}") for said in
                     ("The kettle has been on since a quarter past three", "You hold two hundred gold and some silver in all"))
        written = "[Written by you on 27 December 2026:]\n"
        for quoted, found in ((tea.content, [tea]), (gold.content, [gold]), (f"You never said so.\n\n{line}", []), (line, []),
                              # Cut off in it, as a long message is.
                              (f"You never said so.\n\n{line[:-12]}", [])):
            with self.subTest(quoted=quoted):
                self.assertEqual(mister_fritz._placed(written + quoted, [tea, gold]), found)

    def test_a_turn_that_ends_without_a_word_says_what_it_did(self):
        class Silent(_NarratesThenCallsATool):
            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                if self.record.calls:
                    self.record.calls += 1
                    yield ChatGenerationChunk(message=AIMessageChunk(content=""))
                    return
                yield from super()._stream(messages, stop, run_manager, **kwargs)
        for acts, text in (((), ""), (("set a reminder for four",), "I have set a reminder for four.")):
            with self.subTest(acts=acts), self.assertLogs(mister_fritz.logger, "WARNING"):
                self.record.calls, heard = 0, []
                agent = self.real_agent(Silent(record=self.record), tools=[self.doing(*acts, stops=False)])
                said = self.ask(agent, streaming_callback=lambda delta, *a: heard.append(delta))
                self.assertEqual((said["text"], said["interrupted"], said["by_then"]), (text, False, ""))
                self.assertTrue("".join(heard).endswith(text), heard)

    def test_nothing_done_nothing_said(self):
        said = self.stopped()
        self.assertEqual((said["text"], said["by_then"]), (f"Let me look.{INTERRUPTED_MARK}", ""))

    def test_a_turn_that_ends_by_itself_leaves_it_to_his_answer(self):
        agent = self.real_agent(_NarratesThenCallsATool(record=self.record), tools=[self.doing("set a reminder", stops=False)])
        said = self.ask(agent, streaming_callback=lambda *a: None, cancel_event=self.stop)
        self.assertEqual((said["text"], said["by_then"], said["interrupted"]), ("the real answer", "", False))

    def test_the_line(self):
        by_then = mister_fritz._by_then
        self.assertEqual(by_then([]), "")
        self.assertEqual(by_then(["a", "b", "a"]), f"By then I had already a and b. {STANDS}")
        self.assertEqual(by_then(["a", "b", "c"]), f"By then I had already a, b and c. {STANDS}")
        self.assertEqual(by_then([*"abcdefgh"]), f"By then I had already a, b, c, d, e, f and done 2 more. {STANDS}")

    def test_a_turn_out_of_steps_says_it_too(self):
        """He ends on his apology there, and no answer tells of it."""
        class Always(_SlowModel):
            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                self.record.calls += 1
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                    {"name": "slow_lookup", "args": "{}", "id": f"call_{self.record.calls}", "index": 0, "type": "tool_call_chunk"}]))
        agent = self.real_agent(Always(record=self.record), tools=[self.doing("set a reminder for four", stops=False)])
        with patch.object(mister_fritz, "AGENT_RECURSION_LIMIT", 8), self.assertLogs(mister_fritz.logger, "WARNING"):
            said = self.ask(agent)
        self.assertTrue(said["bound_hit"])
        self.assertIn("round in circles", said["text"])
        self.assertTrue(said["text"].endswith(f"By then I had already set a reminder for four. {STANDS}"), said["text"])


class TestWhatEachToolNotes(unittest.TestCase):
    """What was done, once it was; and nothing for a refusal or a failure."""

    ME = "discord-1"

    def did(self, tool, args, **metadata) -> list[str]:
        flags = mister_fritz._TurnFlags()
        self.said = tool.invoke(args, config={"metadata": {"user_id": self.ME, **metadata, "turn_flags": flags}})
        return flags.did

    def test_a_reminder(self):
        manager = MagicMock()
        manager.schedule_once.return_value = manager.remind.return_value = "ab12cd34"
        here = agent_tools.make_schedule_message_tool(self.ME, 4242, manager)
        [act] = self.did(here, {"message": "tea", "at": "2035-12-24 09:00", "timezone_name": "Europe/Paris"})
        self.assertRegex(act, r"^set a reminder for <t:2082096000:F> \(<t:\d+:R>\), with the ID `ab12cd34`$")
        self.assertEqual(self.did(here, {"message": "tea"}), [])
        desk = agent_tools.make_desk_reminder_tool(self.ME, manager)
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "Europe/Paris"):
            [act] = self.did(desk, {"message": "tea", "at": "2035-12-24 09:00", "timezone_name": "Europe/Paris"})
        self.assertEqual(act, "set a reminder for Monday 24 December 2035 at 09:00 (Europe/Paris), with the ID ab12cd34")
        self.assertIn("for Monday 24 December 2035 at 09:00 (Europe/Paris). It will show", self.said)
        manager.remind.side_effect = manager.schedule_once.side_effect = RuntimeError("no")
        with self.assertLogs(agent_tools.logger, "WARNING"):
            self.assertEqual(self.did(desk, {"message": "tea", "delay_minutes": 5}), [])
        self.assertEqual(self.did(here, {"message": "tea", "delay_minutes": 5}), [])

    def test_one_struck(self):
        manager = MagicMock()
        strike = agent_tools.make_cancel_reminder_tool(self.ME, manager)
        self.assertEqual(set(strike.args), {"schedule_id"})
        manager.remove_schedule.return_value = True
        self.assertEqual(self.did(strike, {"schedule_id": "ab12cd34"}), ["struck `ab12cd34` from the diary"])
        manager.remove_schedule.return_value = False
        self.assertEqual(self.did(strike, {"schedule_id": "ab12cd34"}), [])
        manager.remove_schedule.side_effect = PermissionError("Not yours.")
        self.assertEqual(self.did(strike, {"schedule_id": "ab12cd34"}), [])
        self.assertEqual(self.said, "Not yours.")

    def test_a_message_carried(self):
        carry = agent_tools.make_relay_tool(self.ME, None)
        turn = {"relay": {"text": "tell Sam I'll be late"}}
        args = {"recipient_name": "Sam", "message": "They will be late."}
        for said, act in (("DELIVERED: carried", ["carried your message to Sam"]), ("FAILED: no", []), ("AMBIGUOUS: Sam, Sam", [])):
            with self.subTest(said=said), patch.object(agent_tools.relay_service, "relay", return_value=said):
                self.assertEqual(self.did(carry, args, **turn), act)
                self.assertEqual(self.said, said)

    def test_a_poll(self):
        polls = MagicMock()
        asked = {"question": "Which day?", "answers": ["Friday", "Saturday"]}
        for said, act in (("POSTED: so", ["put up the poll"]), ("FAILED: no", [])):
            polls.put_up.return_value = said
            self.assertEqual(self.did(agent_tools.create_poll, asked, polls=polls), act)
        for do, said, act in (("look", "It stands.", []), ("close", discord_polls.CLOSED, ["closed the poll"]),
                              ("remove", discord_polls.REMOVED, ["taken the poll away"]),
                              ("close", discord_polls.CLOSED_BEFORE, []), ("remove", discord_polls.NONE_HERE, [])):
            polls.see_to.return_value = said
            self.assertEqual(self.did(agent_tools.channel_poll, {"do": do}, polls=polls), act)

    def test_his_desk_note(self):
        import widgets
        self.enterContext(patch.dict(widgets._NOTES, clear=True))
        note = agent_tools.make_desk_note_tool(self.ME)
        self.assertEqual(self.did(note, {"note": "a very private kettle"}), ["changed the note on my desk"])
        self.assertEqual(self.did(note, {"note": ""}), ["taken the note off my desk"])
        self.assertEqual(self.did(note, {"note": ""}), [], "there was none")
        with patch.object(widgets, "leave_note", side_effect=widgets.Forgotten("since")):
            self.assertEqual(self.did(note, {"note": "x"}), [])

    def test_a_memory(self):
        with patch.object(agent_tools, "add_memory", return_value="Added"):
            self.assertEqual(self.did(agent_tools.save_memory, {"fact": "They like tea."}), ["made a note of what you told me"])
        with patch.object(agent_tools, "add_memory", side_effect=agent_tools.storage.Forgotten("since")):
            self.assertEqual(self.did(agent_tools.save_memory, {"fact": "They like tea."}), [])

    def test_the_files(self):
        self.enterContext(patch.object(fritz_utils, "ROOT_USER", self.ME))
        here = {"workspace_root": self.enterContext(tempfile.TemporaryDirectory())}
        write = {"path": "a.txt", "content": "one"}
        self.assertEqual(self.did(file_tools.write_file, write, **here), ["written 'a.txt'"])
        self.assertEqual(self.did(file_tools.write_file, write, **here), ["changed 'a.txt'"])
        self.assertEqual(self.did(file_tools.edit_file, {"path": "a.txt", "old_text": "one", "new_text": "two"}, **here), ["changed 'a.txt'"])
        self.assertEqual(self.did(file_tools.edit_file, {"path": "a.txt", "old_text": "one", "new_text": "two"}, **here), [])
        self.assertEqual(self.did(file_tools.write_file, {**write, "path": "."}, **here), [])
        # Its first word alone: the rest may be long, or nobody else's to read.
        self.assertEqual(self.did(file_tools.execute_command, {"command": 'python -c "print(1)"'}, **here), ["run `python`"])
        self.assertIn("Exit code: 0", self.said)
        self.assertEqual(self.did(file_tools.execute_command, {"command": "format c:"}, **here), [])

    def test_a_command_goes_by_the_name_he_gave_it(self):
        """On Windows npm is run by its whole path, with their user name in it."""
        self.enterContext(patch.object(fritz_utils, "ROOT_USER", self.ME))
        self.enterContext(patch.object(file_tools, "_as_run", return_value=["C:/Users/nick/npm.CMD", "test"]))
        here = {"workspace_root": self.enterContext(tempfile.TemporaryDirectory())}
        for comes, act in (({"return_value": subprocess.CompletedProcess([], 0, "", "")}, "run `npm`"),
                           ({"side_effect": programs.Stopped("npm")}, "begun `npm`, which was ended part way"),
                           ({"side_effect": subprocess.TimeoutExpired("npm", 5)}, "begun `npm`, which ran out of time part way")):
            with patch.object(file_tools.programs, "run", **comes):
                self.assertEqual(self.did(file_tools.execute_command, {"command": "npm test"}, **here), [act])

    def test_a_command_ended_part_way(self):
        """It is ended as he is stopped (programs.run), whatever it had done."""
        self.enterContext(patch.object(fritz_utils, "ROOT_USER", self.ME))
        here = {"workspace_root": self.enterContext(tempfile.TemporaryDirectory())}
        for why, act in ((programs.Stopped("python"), "begun `python`, which was ended part way"),
                         (subprocess.TimeoutExpired("python", 5), "begun `python`, which ran out of time part way")):
            with patch.object(file_tools.programs, "run", side_effect=why):
                self.assertEqual(self.did(file_tools.execute_command, {"command": "python a.py"}, **here), [act])
        with patch.object(file_tools.programs, "run", side_effect=FileNotFoundError):
            self.assertEqual(self.did(file_tools.execute_command, {"command": "python a.py"}, **here), [])

    def test_without_a_turn_there_is_nowhere_to_note_it(self):
        for config in (None, {}, {"metadata": None}, {"metadata": {}}, {"metadata": {"turn_flags": types.SimpleNamespace()}}):
            fritz_utils.did(config, "set a reminder")


if __name__ == "__main__":
    unittest.main()
