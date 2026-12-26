"""Where something in Guild Wars 2 comes from (the owner's checks, 20 December).

Asked how to get Stabilized Dark Energy, a legendary's plan in view, Gemma 4
called no tool and named fractals' final bosses and achievement rewards. No
gw2 tool says where an item comes from, and the web is refused with an answer
of one in view: such a turn is told to say only what a tool said, or that the
Guild Wars 2 Wiki will, and one with none in view to look it up there first; a
reply naming a source nothing it was shown names is held back, and asked once
more.
"""
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

import gw2_tools
import mister_fritz

from test_gw2_tools import _ExecutorCase  # noqa: E402
from test_gw2_untooled import _DM, _TP, _Runs, _ends  # noqa: E402
from test_mister_fritz import _rules  # noqa: E402

_ASKED = "How do I get Stabilized Dark Energy in Guild Wars 2?"
_MADE_UP = ("[mood:dry] Stabilized Dark Energy is obtained by defeating the final bosses in Fractals of the "
            "Mists, and as a reward for certain achievements, sir.")
_KNOWN = "[mood:dry] I don't know where that comes from, sir; the Guild Wars 2 Wiki will say."


class TestAsksWhereFrom(unittest.TestCase):

    def test_asked(self):
        asks = gw2_tools.asks_where_from
        for text in ("How do I get Stabilized Dark Energy?", "how can I farm Mystic Clovers",
                     "Where do I find Obsidian Shards?", "Where does Mystic Coin drop?",
                     "Where are Globs of Ectoplasm sold?", "How to obtain an Amalgamated Gemstone?",
                     "What drops Charged Lodestones?"):
            with self.subTest(text=text):
                self.assertTrue(asks(text, True))
        self.assertTrue(asks("How do I get Stabilized Dark Energy in GW2?", False))     # the game named
        self.assertTrue(asks("Guild Wars question: where can I buy Ectoplasm?", False))

    def test_not_asked(self):
        asks = gw2_tools.asks_where_from
        self.assertFalse(asks("How do I get Stabilized Dark Energy?", False))           # not the talk
        for text in ("How do I feel about it?", "How many Mystic Clovers do I need?",
                     "Where is my note?", "What time is it?", "", None):
            with self.subTest(text=text):
                self.assertFalse(asks(text, True))


class TestUnsourcedSources(unittest.TestCase):

    def test_the_made_up_answer(self):
        named = gw2_tools.unsourced_sources
        self.assertEqual(named(_MADE_UP, ["How do I get it?"]), ["bosses", "Fractals", "achievements"])
        self.assertEqual(named(_MADE_UP, ["Is it from fractals?", "your achievements: ..."]), ["bosses"])
        self.assertEqual(named(_KNOWN, []), [])

    def test_each_kind_once_as_first_written(self):
        named = gw2_tools.unsourced_sources
        self.assertEqual(named("A vendor sells it; merchants too. It drops in raids, dropped by a boss.", []),
                         ["vendor", "drops", "raids", "boss"])
        self.assertEqual(named("Try WvW, or world vs. world reward tracks, or PvP.", []),
                         ["WvW", "reward tracks", "PvP"])
        self.assertEqual(named("You salvage it, or farm the meta event.", ["salvaging"]), ["farm", "meta event"])


class TestTheTurn(_ExecutorCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_TP)

    def turn(self, *scripts, said=_ASKED, ran=False, before=(), **metadata):
        runs = _Runs(*scripts)
        mister_fritz._AGENT_CACHE.clear()
        flags = metadata.pop("turn_flags", None) or mister_fritz._TurnFlags()
        flags.gw2_ran = ran
        state = {"messages": [*before, HumanMessage(content=said, id="h9")], "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "create_agent", lambda *a, **k: runs), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(state, config={"metadata": {
                "user_id": "discord-1", "turn_flags": flags, **{**_DM, **metadata}}})
        return runs, out, [c.args[0] for c in counted.call_args_list]

    @staticmethod
    def written(text, segment):
        return ("messages", (AIMessageChunk(content=text, id=segment), {}))

    def test_told_and_asked_once_more(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(AIMessage(content=_MADE_UP)), _ends(AIMessage(content=_KNOWN)))
        self.assertEqual(_rules(runs.given[0]), [mister_fritz.GW2_WHERE_WEB])
        again = runs.given[1]["messages"]
        self.assertEqual(again[:-1], _ends()[0][1]["messages"])                # the made-up reply left out
        self.assertEqual(again[-1], ("user", mister_fritz.GW2_WHERE_FROM_WEB.format(
            words='"bosses" and "Fractals" and "achievements"')))
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_KNOWN)[1])
        self.assertNotIn("Fractals", str(out))
        self.assertEqual([c for c in counted if c.startswith("agent.gw2_")], ["agent.gw2_where"])
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model named 3 source(s) no tool gave; "
                                       "asked once more"])
        self.assertEqual(runs.configs[1]["recursion_limit"],
                         min(mister_fritz.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS))

    def test_the_web_can_be_read_until_an_answer_is_in_view(self):
        """Told that it can't on a first question, he said "I don't know" of
        what one search would find."""
        for wording in (mister_fritz.GW2_WHERE_WEB, mister_fritz.GW2_WHERE_FROM_WEB):
            self.assertIn("search_web", wording)
            self.assertNotIn("can't be read", wording)
        for wording in (mister_fritz.GW2_WHERE_NOTE, mister_fritz.GW2_WHERE_FROM):
            self.assertNotIn("search_web", wording)
        # Every one of them lets a question that is not of the game be.
        for wording in (mister_fritz.GW2_WHERE_WEB, mister_fritz.GW2_WHERE_NOTE, mister_fritz.GW2_WHERE_FROM,
                        mister_fritz.GW2_WHERE_FROM_WEB):
            self.assertIn("answer it as ever", wording)
            self.assertNotIn("{web}", wording)
            self.assertNotIn("{source}", wording)
        now = datetime.now(timezone.utc).isoformat()
        seen = [HumanMessage(content="how far is Twilight?", id="h0"),
                AIMessage(content="Two gifts to go.", id="a0", additional_kwargs={"ts": now, "gw2": True})]
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, _, _ = self.turn(_ends(AIMessage(content=_MADE_UP)), _ends(AIMessage(content=_KNOWN)),
                                   said="How do I get Stabilized Dark Energy?", before=seen)
        self.assertEqual(_rules(runs.given[0]), [mister_fritz.GW2_WHERE_NOTE])
        self.assertTrue(runs.given[1]["messages"][-1][1].startswith(mister_fritz.GW2_WHERE_FROM[:50]))
        self.assertNotIn("search_web", runs.given[1]["messages"][-1][1])

    def test_the_web_is_not_named_once_a_gw2_tool_ran(self):
        """search_web refuses then, so he isn't told to use it."""
        plan = [AIMessage(content="", tool_calls=[{"name": "gw2_legendary", "args": {}, "id": "l"}]),
                ToolMessage(content="- 1 Stabilized Dark Energy", name="gw2_legendary", tool_call_id="l")]
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, _, _ = self.turn(_ends(*plan, AIMessage(content=_MADE_UP)), _ends(*plan, AIMessage(content=_KNOWN)),
                                   ran=True)
        self.assertNotIn("search_web", runs.given[1]["messages"][-1][1])

    def test_not_after_an_answer_that_is_no_longer_shown(self):
        """The next morning, "Where can I buy stamps?" was answered "the Guild
        Wars 2 Wiki will say"."""
        for hours in (0.5, 14):
            then = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
            gone = [HumanMessage(content="how much karma?", id="h0"),
                    AIMessage(content="50,000.", id="a0", additional_kwargs={"ts": then, "gw2": True}),
                    HumanMessage(content="thanks", id="h1"), AIMessage(content="Sir.", id="a1"),
                    HumanMessage(content="and tea?", id="h2"), AIMessage(content="Sir.", id="a2")]
            for said in ("Where can I buy stamps?", "How do I get to the airport?"):
                with self.subTest(hours=hours, said=said):
                    runs, _, counted = self.turn(_ends(AIMessage(content="From any vendor, sir.")), said=said, before=gone)
                    self.assertEqual((len(runs.given), _rules(runs.given[0])), (1, []))

    def test_a_reply_naming_none_stands(self):
        runs, out, counted = self.turn(_ends(AIMessage(content=_KNOWN)))
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_where", counted)

    def test_only_on_such_a_turn(self):
        for said in ("Good evening! Tell me a story.", "How do I get Stabilized Dark Energy?"):   # not the talk
            with self.subTest(said=said):
                runs, out, counted = self.turn(_ends(AIMessage(content=_MADE_UP)), said=said)
                self.assertEqual(len(runs.given), 1)
                self.assertEqual(_rules(runs.given[0]), [])
                self.assertNotIn("agent.gw2_where", counted)

    def test_held_from_the_first_word(self):
        """Discord edits its message, and the desk speaks, as a reply is
        written: the made-up one is never shown, the one asked again is."""
        shown = []
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(
                [self.written(_MADE_UP, "m1"), *_ends(AIMessage(content=_MADE_UP))],
                [self.written(_KNOWN, "m2"), *_ends(AIMessage(content=_KNOWN))],
                streaming_callback=lambda delta, accumulated, restart=False: shown.append(accumulated))
        self.assertFalse([s for s in shown if "Fractals" in s])
        self.assertEqual(shown[-1], mister_fritz.mood_tags.strip_leading(_KNOWN)[1])

    def test_asking_again_failing_leaves_the_reply(self):
        flags = mister_fritz._TurnFlags()

        def down():
            flags.left_out = 2                         # no room for what it looked up; the first reply had it all
            raise RuntimeError("ollama down")
            yield
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(AIMessage(content=_MADE_UP)), down, turn_flags=flags)
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_MADE_UP)[1])
        self.assertIn("agent.gw2_where_failed", counted)
        self.assertIn("asking again failed (RuntimeError); the reply stands", logs.output[-1])

    def test_not_once_a_tool_not_of_guild_wars_2_let_it_go(self):
        memories = [AIMessage(content="", tool_calls=[{"name": "search_memories", "args": {}, "id": "m"}]),
                    ToolMessage(content="{}", name="search_memories", tool_call_id="m")]
        runs, out, counted = self.turn(_ends(*memories, AIMessage(content=_MADE_UP)))
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_where", counted)

    def test_once_a_turn(self):
        """Asked once more of a source, a count no tool gave then stands."""
        plan = [AIMessage(content="", tool_calls=[{"name": "gw2_legendary", "args": {}, "id": "l"}]),
                ToolMessage(content="- 25 Mystic Clover (77 needed; 52 held)", name="gw2_legendary",
                            tool_call_id="l")]
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(_ends(*plan, AIMessage(content="It drops in raids, sir.")),
                                           _ends(*plan, AIMessage(content="You need 197 more, sir.")), ran=True)
        self.assertEqual(len(runs.given), 2)
        self.assertEqual([c for c in counted if c.startswith("agent.gw2_")], ["agent.gw2_where"])
        self.assertEqual(out["messages"][-1].content, "You need 197 more, sir.")
