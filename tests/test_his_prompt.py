"""The prompt as Ollama is given it: the same from one message to the next but
for its end, and read before the first of them (plan 26, E2).

A real ChatOllama and a real agent, over a client that only writes down what
it is asked: what a model can take up again is decided by the very words it is
given, tools and all, and no stand-in for the agent would show those.
"""
import contextlib
import json
import sqlite3
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver

import fritz_utils
import google_mcp
import main_discord
import mister_fritz
import ollama_recovery
import relay_service
import widgets
from mister_fritz import MessageSource, ask_stuff, read_his_prompt

MANAGER = MagicMock()
# What each place's turns come with (main_discord._answer_to, companion_api).
DM = {"surface": "discord", "private": True, "channel_id": 7, "schedule_manager": MANAGER}
SERVER = {"surface": "discord", "private": False, "channel_id": 8, "schedule_manager": MANAGER,
          "polls": MagicMock(), "events": MagicMock()}
FILMS = {**SERVER, "plex": True}
DESK = {"surface": "desk", "private": True, "schedule_manager": MANAGER}
WEB = {"surface": "web", "private": True, "schedule_manager": MANAGER}


class PromptCase(unittest.TestCase):

    def setUp(self):
        self.given: list[dict] = []
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        model = ollama_recovery.chat_model("gemma4-fritz")
        model._client = types.SimpleNamespace(chat=self.chat)
        self.memories = {}
        for name, value in (("ollama_instance", model), ("_conversation_react_agent", None),
                            ("search_memories_internal", lambda *a, **k: json.dumps(self.memories)),
                            ("get_user_profile", lambda user_id: {"interests": sorted(self.memories.values())}),
                            ("extract_memories_background", MagicMock())):
            stack.enter_context(patch.object(mister_fritz, name, value))
        stack.enter_context(patch.object(fritz_utils, "RELAY_ENABLED", True))
        stack.enter_context(patch.object(fritz_utils, "RELAY_AGENT_TOOL_ENABLED", True))
        stack.enter_context(patch.object(fritz_utils, "PLEX_ENABLED", True))
        self.carries = stack.enter_context(patch.object(relay_service, "can_carry", return_value=True))
        stack.callback(mister_fritz._AGENT_CACHE.clear)
        mister_fritz._AGENT_CACHE.clear()

    def chat(self, **asked):
        self.given.append(asked)
        yield {"model": "gemma4-fritz", "created_at": "2026-12-24T00:00:00Z", "done": True, "done_reason": "stop",
               "message": {"role": "assistant", "content": f"Very well, sir ({len(self.given)})."}}

    def ask(self, said: str, thread: str, user="discord-41", **place) -> dict:
        """What the model is given for a message of theirs."""
        source = MessageSource.DESKTOP_TEXT if place["surface"] == "desk" else MessageSource.DISCORD_TEXT
        relay = None
        if place["surface"] == "discord":           # as main_discord has it, whatever they said
            ctx = MagicMock(content=said, raw_mentions=[], mentions=[], guild=None if place["private"] else MagicMock(id=9))
            relay = main_discord._relay_turn(ctx, user)
        before = len(self.given)
        ask_stuff(said, source, user, thread_id=thread, relay=relay, **place)
        [asked] = self.given[before:]
        return asked


class TestOnlyItsEndChanges(PromptCase):

    def test_over_a_conversation(self):
        """Whatever is remembered, noted on his desk, put up in the channel
        or asked: the character, the tools and all that was said before."""
        for name, place in (("dm", DM), ("server", SERVER), ("desk", DESK), ("web", WEB)):
            with self.subTest(place=name), patch.object(fritz_utils, "ROOT_USER", "discord-41"), \
                    patch.object(fritz_utils, "COMPANION_ENABLED", True), patch.object(fritz_utils, "COMPANION_TOKEN", "a-test-token"), \
                    patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", "pw"):
                turns = []
                for n in range(5):
                    self.memories = {f"m{n}": f"They keep {n} clocks."}
                    widgets.leave_note("discord-41", f"Wind clock {n}.")
                    # The fourth has no words, as a picture alone has none.
                    turns.append(self.ask(f"And number {n}?" if n != 3 else "", f"prompt-{name}", **place))
                self.assertGreater(len(turns[0]["tools"]), 9)
                for before, after in zip(turns, turns[1:]):
                    self.assertEqual(after["tools"], before["tools"])
                    self.assertEqual(after["messages"][:len(before["messages"]) - 1], before["messages"][:-1])
                    self.assertEqual(len(after["messages"]), len(before["messages"]) + 2)
                for n, turn in enumerate(turns):
                    said = turn["messages"][-1]["content"]
                    self.assertIn(f"They keep {n} clocks.", said)
                    self.assertEqual("What you remember of them" in said, n != 3)
                    self.assertIn(f"Wind clock {n}.", said)
                    self.assertNotIn("clock", json.dumps(turn["messages"][:-1]), "none of it is kept with the conversation")


class TestReadBeforeTheFirstMessage(PromptCase):

    def test_it_is_the_very_prompt_a_message_there_has(self):
        for name, place in (("dm", DM), ("server", SERVER), ("desk", DESK), ("web", WEB)):
            for user in ("discord-41", "discord-42"):
                with self.subTest(place=name, user=user), patch.object(fritz_utils, "ROOT_USER", "discord-41"), \
                        patch.object(fritz_utils, "COMPANION_ENABLED", True), \
                        patch.object(fritz_utils, "COMPANION_TOKEN", "a-test-token"), \
                        patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", "pw"):
                    kept = {k: v for k, v in {**place, "user_id": user}.items() if isinstance(v, (str, int))}
                    self.carries.return_value = False           # he isn't on Discord yet, as he starts
                    with patch.object(mister_fritz, "_asked_in_most", return_value=kept), \
                            self.assertLogs(mister_fritz.logger, "INFO") as logs:
                        read_his_prompt(MANAGER)
                    self.assertRegex(logs.output[-1], rf"His prompt is read \({place['surface']}, \d+ tools, [\d.]+ s\)$")
                    self.carries.return_value = True
                    read = self.given[-1]
                    asked = self.ask("Good morning.", f"first-{name}-{user}", user, **place)
                    self.assertEqual(read["messages"][0], asked["messages"][0])
                    self.assertEqual(len(read["messages"]), 2)
                    self.assertEqual({**read["options"], "num_predict": None}, {**asked["options"], "num_predict": None})
                    self.assertEqual(read["options"]["num_predict"], 1)
                    for same in ("tools", "model", "think", "keep_alive"):
                        self.assertEqual(read[same], asked[same], same)

    def test_an_aside_comes_after_the_very_same(self):
        """/oracle's reading (plan 28, F35): or whoever wrote next would wait
        while he reads his prompt again."""
        for name, place in (("dm", DM), ("server", SERVER), ("films", FILMS)):
            for user in ("discord-41", "discord-42"):
                with self.subTest(place=name, user=user), patch.object(fritz_utils, "ROOT_USER", "discord-41"):
                    read = self.aside("Read these.", user, place, plex=place.get("plex", False))
                    self.assertEqual("find_to_watch" in str(read["tools"]), user == "discord-41" or name == "films")
                    asked = self.ask("Good morning.", f"aside-{name}-{user}", user, **place)
                    self.assertEqual(read["messages"], [asked["messages"][0], {"role": "user", "content": "Read these.", "images": []}])
                    for same in ("tools", "model", "think", "keep_alive"):
                        self.assertEqual(read[same], asked[same], same)
                    self.assertEqual({**read["options"], "num_predict": None}, {**asked["options"], "num_predict": None})
                    self.assertEqual(read["options"]["num_predict"], mister_fritz._ASIDE_TOKENS)

    def aside(self, asked, user, place, **more):
        before = len(self.given)
        self.said = mister_fritz.aside(
            asked, user, private=place["private"], channel_id=place["channel_id"], schedule_manager=MANAGER,
            relay={"sender": user, "guild_id": None if place["private"] else 9}, **more)
        return self.given[before] if len(self.given) > before else None

    def test_an_aside_is_no_part_of_any_conversation(self):
        self.memories = {"m": "They keep bees."}
        with patch.object(mister_fritz, "app") as graph, patch.object(mister_fritz.checkpointer, "put") as kept, \
                self.assertNoLogs(mister_fritz.logger, "INFO"):
            read = self.aside("Read the Moon.", "discord-41", SERVER)
        kept.assert_not_called()
        self.assertEqual(graph.mock_calls, [])
        self.assertNotIn("bees", json.dumps(read["messages"]))
        mister_fritz.extract_memories_background.assert_not_called()

    def test_what_comes_back_of_an_aside(self):
        def says(content, **more):
            def chat(**asked):
                self.given.append(asked)
                yield {"model": "m", "created_at": "2026-12-24T00:00:00Z", "done": True, "done_reason": "stop",
                       "message": {"role": "assistant", "content": content, **more}}
            return patch.object(mister_fritz.ollama_instance._client, "chat", chat)
        with says("[mood: amused] The Moon, then.\n"):
            self.aside("Read.", "discord-41", DM)
        self.assertEqual(self.said, "The Moon, then.")
        with says("", tool_calls=[{"function": {"name": "roll_dice", "arguments": {"what": "1d20"}}}]):
            self.aside("Read.", "discord-41", DM)
        self.assertEqual(self.said, "", "the tool isn't run")
        self.assertIsNone(self.aside("My key is " + "ABCDEF01-2345-6789-ABCD-EF0123456789ABCDEF01-2345-6789-ABCD-EF0123456789", "discord-41", DM))
        self.assertEqual(self.said, "")

    def test_an_aside_of_a_model_that_thinks_first(self):
        """Its thoughts count as what it says does: 400 tokens were none left."""
        with patch.object(fritz_utils, "think_for", return_value=None):
            read = self.aside("Read.", "discord-41", DM)
        self.assertEqual(read["options"]["num_predict"], fritz_utils.ANSWER_MAX_TOKENS)

    def test_an_aside_that_is_no_longer_wanted(self):
        given_up = threading.Event()
        given_up.set()
        self.aside("Read.", "discord-41", DM, cancel_event=given_up)
        self.assertEqual(self.said, "")
        # Nor does he stay up for one, once he is told to go (stop_turns).
        going = []

        def chat(**asked):
            going.extend(mister_fritz._UNDER_WAY)
            going[0].set()
            yield {"model": "m", "created_at": "2026-12-24T00:00:00Z", "done": False, "message": {"role": "assistant", "content": "The"}}
        with patch.object(mister_fritz.ollama_instance._client, "chat", chat):
            self.aside("Read.", "discord-41", DM)
        self.assertEqual((len(going), self.said), (1, ""))

    def test_where_nobody_has_asked_it_is_the_owner_s_on_his_first_surface(self):
        with patch.object(mister_fritz, "_asked_in_most", return_value={}) as where, \
                patch.object(mister_fritz, "_offered_to", side_effect=mister_fritz._offered_to) as offered, \
                patch.object(fritz_utils, "ROOT_USER", "discord-41"):
            read_his_prompt(MANAGER, ("desk", "web"))
            read_his_prompt(MANAGER)
        self.assertEqual([c.args for c in where.call_args_list], [(("desk", "web"),), (("discord",),)])
        self.assertEqual([(c.args[0]["user_id"], c.args[0]["surface"], c.args[0]["private"], c.args[0]["schedule_manager"])
                          for c in offered.call_args_list], [("discord-41", "desk", True, MANAGER), ("discord-41", "discord", True, MANAGER)])
        names = [{tool["function"]["name"] for tool in given["tools"]} for given in self.given]
        self.assertEqual(["schedule_message" in each for each in names], [True, True])
        self.assertEqual(["relay_message" in each for each in names], [False, True])

    def test_what_voice_asks_has_no_relay(self):
        with patch.object(mister_fritz, "_asked_in_most", return_value={"user_id": "discord-41", "surface": "discord", "private": False}):
            read_his_prompt(MANAGER)
        names = {tool["function"]["name"] for tool in self.given[-1]["tools"]}
        self.assertFalse({"relay_message", "create_poll", "propose_event", "schedule_message"} & names)

    def test_a_google_that_takes_long_is_not_waited_for(self):
        """Or the first message in that time would find not even the runner
        awake."""
        now = [0.0]
        with patch.object(mister_fritz, "_asked_in_most", return_value={"user_id": "discord-41", "surface": "desk", "private": True}), \
                patch.object(fritz_utils, "ROOT_USER", "discord-41"), patch.object(google_mcp, "loading", return_value=True), \
                patch.object(mister_fritz.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(mister_fritz.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            read_his_prompt(MANAGER)
        self.assertAlmostEqual(now[0], mister_fritz.GOOGLE_WAIT_S, delta=0.3)
        self.assertLessEqual(mister_fritz.GOOGLE_WAIT_S, 20)
        self.assertEqual(len(self.given), 1)

    def test_the_owner_s_google_is_waited_for_and_nobody_else_s(self):
        loading = [True, True, False]
        for user, left in (("discord-42", 3), ("discord-41", 0)):
            with patch.object(mister_fritz, "_asked_in_most", return_value={"user_id": user, "surface": "desk", "private": True}), \
                    patch.object(fritz_utils, "ROOT_USER", "discord-41"), patch.object(mister_fritz.time, "sleep"), \
                    patch.object(google_mcp, "loading", side_effect=lambda: loading.pop(0)):
                read_his_prompt(MANAGER)
            self.assertEqual(len(loading), left)


class TestWhereHeIsAskedInMost(unittest.TestCase):

    def setUp(self):
        self.saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
        self.addCleanup(self.saver.conn.close)
        p = patch.object(mister_fritz, "checkpointer", self.saver)
        p.start()
        self.addCleanup(p.stop)

    def turns(self, count: int, *checkpoints, ns="", **place) -> None:
        for n in range(count):
            for source in checkpoints or ("input", "loop", "loop"):
                self.saver.put({"configurable": {"thread_id": place.get("user_id", "x"), "checkpoint_ns": ns}, "metadata": {
                    "progress_callback": print, "polls": object(), **place}}, empty_checkpoint(), {"source": source, "step": n}, {})

    def test_the_place_with_the_most_of_the_last_turns(self):
        self.assertEqual(mister_fritz._asked_in_most(), {})
        self.turns(3, user_id="discord-1", surface="desk", private=True)
        self.turns(2, user_id="discord-1", surface="discord", private=True, channel_id=7)
        self.turns(2, user_id="discord-1", surface="discord", private=True, channel_id=9)
        self.turns(3, user_id="discord-2", surface="discord", private=False, channel_id=8)
        self.turns(9, user_id="discord-1", surface="scheduler", private=False, channel_id=8)
        self.turns(9, user_id="discord-1")
        found = mister_fritz._asked_in_most()
        self.assertEqual((found["user_id"], found["surface"], found["private"], found["channel_id"]), ("discord-1", "discord", True, 9),
                         "two channels are one place, and the last of them it is")
        self.assertNotIn("polls", found)
        self.assertEqual(mister_fritz._asked_in_most(("desk", "web"))["surface"], "desk")
        self.assertEqual(mister_fritz._asked_in_most(("telegram",)), {})

    def test_only_the_last_of_them_count(self):
        self.turns(9, user_id="discord-1", surface="desk", private=True)
        self.turns(2, user_id="discord-1", surface="web", private=True)
        with patch.object(mister_fritz, "_LATELY", 9):
            self.assertEqual(mister_fritz._asked_in_most()["surface"], "web")
        self.assertEqual(mister_fritz._asked_in_most()["surface"], "desk")

    def test_a_workspace_is_another_place(self):
        self.turns(2, user_id="discord-1", surface="discord", private=True, channel_id=7, workspace_root="C:/work")
        self.turns(1, user_id="discord-1", surface="discord", private=True, channel_id=7)
        self.assertEqual(mister_fritz._asked_in_most()["workspace_root"], "C:/work")

    def test_a_store_that_can_t_be_read_has_none(self):
        self.saver.conn.close()
        self.assertEqual(mister_fritz._asked_in_most(), {})

    def test_a_real_turn_says_where_it_was(self):
        """What the graph itself keeps of a turn, and not only what is made
        up above."""
        agent = MagicMock()
        agent.stream = lambda *a, **k: iter([("values", {"messages": [HumanMessage(content="hi"), AIMessage(content="Sir.")]})])
        app = mister_fritz.workflow.compile(checkpointer=self.saver)
        with patch.object(mister_fritz, "app", app), patch.object(mister_fritz, "create_agent", lambda *a, **k: agent), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            mister_fritz._AGENT_CACHE.clear()
            self.addCleanup(mister_fritz._AGENT_CACHE.clear)
            ask_stuff("hi", MessageSource.DISCORD_TEXT, "discord-41", thread_id="where", **FILMS)
        found = mister_fritz._asked_in_most()
        self.assertEqual({k: found.get(k) for k in ("user_id", "surface", "private", "channel_id", "polls", "plex")},
                         {"user_id": "discord-41", "surface": "discord", "private": False, "channel_id": 8, "polls": None, "plex": True})


if __name__ == "__main__":
    unittest.main()
