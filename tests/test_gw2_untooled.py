"""Guild Wars 2 answers no tool read (plans/21, A5's first live try).

Gemma 4 answered "Could you tell me what my open items are to sell?" and
"Can you see what is in my delivery box?" with listings, prices and coin it
made up, calling no tool. A turn whose words ask about a part of the
person's own account is told which tool reads it; one that still ends on
a reply with no tool called, where nobody has seen that reply yet, is asked
once more.
"""
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

import gw2_tools
import mister_fritz
from agent_tools import Sight

from test_gw2_tools import _ALL, _ExecutorCase  # noqa: E402
from test_mister_fritz import _rules  # noqa: E402

_TP = (*_ALL, "tradingpost")
_OFFERED = {"gw2_account", "gw2_wallet", "gw2_prices", "gw2_find_item", "gw2_legendary", "gw2_goal",
            "gw2_achievements", "gw2_trading_post"}
_DM = {"surface": "discord", "private": True}
_MADE_UP = "Your delivery box holds 1,920,912,361 gold, sir."
_READ = "Nothing waits in your delivery box, sir."


class TestWhatTheirWordsAsk(unittest.TestCase):

    def topics(self, text, in_talk=False, offered=_OFFERED):
        return [name for name, _ in gw2_tools.topics(text, offered, in_talk)]

    def test_by_name_alone(self):
        def named(text):
            return [name for name, _ in gw2_tools.topics(text, _OFFERED, True, weak=False)]
        self.assertEqual(self.topics("Is that more than 10 gold?", in_talk=True), ["gw2_wallet"])
        self.assertEqual(named("Is that more than 10 gold?"), [])
        self.assertEqual(named("How much gold do I have in GW2?"), [])
        self.assertEqual(named("What else is in my delivery box, and my gold?"), ["gw2_trading_post"])

    def test_the_two_from_the_live_try(self):
        self.assertEqual(self.topics("Could you tell me what my open items are to sell?", in_talk=True),
                         ["gw2_trading_post"])
        self.assertEqual(self.topics("Can you see what is in my delivery box?"), ["gw2_trading_post"])

    def test_strong_words_whatever_came_before(self):
        for text, tools in (("my buy orders", ["gw2_trading_post"]), ("Tradingpost listings?", ["gw2_trading_post"]),
                            ("How many laurels have I?", ["gw2_wallet"]),
                            ("show my achievement points", ["gw2_achievements"]),
                            ("my legendary armor, how far?", ["gw2_legendary"]),
                            ("what's in material storage", ["gw2_find_item"]),
                            ("What did I buy from the Wizard's Vault?", ["gw2_account"]),
                            ("which world bosses are left", ["gw2_account"]),
                            ("my WvW rank", ["gw2_account"])):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text), tools)

    def test_weak_words_only_in_the_talk_and_in_a_question(self):
        for text in ("Could you tell me what my open items are to sell?", "how much gold do I have?",
                     "How much karma do I have?", "show my achievements", "what's in my wallet?",
                     "what fractals are up", "where is my mystic coin", "anything in my TP?"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text), [])
                self.assertTrue(self.topics(text, in_talk=True))
        # Not a question: nothing, in the talk or not.
        for text in ("I sold my car yesterday", "thanks, the gold arrived", "lovely outfits at the ball"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text, in_talk=True), [])
        # Words of every day are no part of the account, in the talk or not.
        for text in ("How are you today?", "What currency does Japan use?", "Did I leave my wallet there?",
                     "What did you order for me?", "Can you pick up the pace?"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text), [])
        for text in ("How are you today?", "Can you pick up the pace?", "Any luck with the weather?"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text, in_talk=True), [])
        # The game named is the talk.
        self.assertEqual(self.topics("what did I sell in GW2?"), ["gw2_trading_post"])
        self.assertEqual(self.topics("how much gold have I in Guild Wars?"), ["gw2_wallet"])
        self.assertEqual(self.topics("Is my legendary done?", in_talk=True), ["gw2_legendary"])

    def test_what_the_review_s_players_asked(self):
        """In the talk: none of these named a part, so an answer made up to
        any was shown as it was written."""
        for text, tool in (("How much ecto do I have?", "gw2_find_item"), ("Do I own any Mystic Clovers?", "gw2_find_item"),
                           ("Do I own Twilight?", "gw2_legendary"), ("How far am I from Aurora?", "gw2_legendary"),
                           ("What do I still need for the Bifrost?", "gw2_legendary"),
                           ("how far am i from twilight?", "gw2_legendary"), ("Is Vision done?", "gw2_legendary"),
                           ("is my sunrise finished?", "gw2_legendary"), ("How close am I to HOPE?", "gw2_legendary"),
                           ("What is my goal?", "gw2_goal"), ("What is Ana Vell wearing?", "gw2_account"),
                           ("What does Ana have in her bags?", "gw2_account"), ("What's in Ana's bags?", "gw2_account"),
                           ("What level is my thief?", "gw2_account"), ("Which mounts do I have?", "gw2_account"),
                           ("What raids have I done this week?", "gw2_account"), ("What's left in the vault?", "gw2_account"),
                           ("What titles do I have?", "gw2_account"), ("Which expansions do I own?", "gw2_account"),
                           ("What's my magic find?", "gw2_account"), ("What's my AP?", "gw2_achievements"),
                           ("Are my orders filled yet?", "gw2_trading_post"),
                           ("What did I spend this week?", "gw2_trading_post")):
            with self.subTest(text=text):
                self.assertIn(tool, self.topics(text, in_talk=True))
                self.assertIn(tool, self.topics(f"In GW2: {text}"))
                self.assertEqual(self.topics(text), [])                       # said cold, words of every day
        # What the purse holds is in the purse, and an item of its name no part of it.
        for text in ("How much gold do I have?", "How much karma do I have left?", "how many laurels do I have"):
            self.assertEqual(self.topics(text, in_talk=True), ["gw2_wallet"], text)
        self.assertIn("gw2_find_item", self.topics("How many mystic coins do I have?", in_talk=True))
        for text in ("Do I have to log in?", "When is sunrise?", "How long is eternity?", "Is there hope?",
                     "What should I wear to my sister's wedding on 4 June?", "Is there a train strike on Friday?",
                     "What titles did Le Guin win the Hugo for?", "Do I have time for a nap before 3?",
                     "I hope I'm done by five, is that likely?", "Vision has progressed, or is it left behind?",
                     "Which level is the car park on?", "Is that done. Hope so?"):
            self.assertEqual(self.topics(text, in_talk=True), [], text)
        self.assertEqual(self.topics("Did I make Quip yet? How close was it?", in_talk=True, offered={"gw2_wallet"}), [])
        with patch.object(gw2_tools.gw2_forge, "load", side_effect=gw2_tools.gw2_forge.ForgeDataError("x")):
            self.assertEqual(self.topics("How far am I from Aurora?", in_talk=True), [])

    def test_surely_of_their_account(self):
        def surely(text, in_talk=False):
            return gw2_tools.surely(text, gw2_tools.topics(text, _OFFERED, in_talk), in_talk)
        for text in ("Can you see what is in my delivery box?", "my buy orders", "my open sell orders?",
                     "How many laurels have I?", "how many buy orders do I have open", "Do I have any laurels left?",
                     "do I still have a badge of honor", "my legendary armor, how far?", "show my achievement points",
                     "what's in the wizard's vault", "WvW rank?", "any Volatile Magic?", "Trading post listings in GW2?",
                     "What did I sell on the trading post yesterday?", "Which world bosses did I kill today?",
                     "Which raid wings am I missing?"):
            with self.subTest(text=text):
                self.assertTrue(surely(text))
        cold = ("How do I prune a laurel hedge?", "How do sell orders work on Robinhood?", "Tradingpost listings?",
                "My paladin found a legendary weapon last session. Name it?", "what's in material storage",
                "My grandfather earned a badge of honor in 1944, and I'm named after him.",
                "Can you help me plan material storage for the garage?", "What was the hero's choice at the end?",
                "How do raid encounters work in World of Warcraft?", "my neighbour's laurels are dying")
        for text in cold:
            with self.subTest(text=text):
                self.assertTrue(self.topics(text))           # the note is still given: it says "if"
                self.assertFalse(surely(text))
                self.assertTrue(surely(text, in_talk=True))
        # Lately the talk: a weak word said of their own, and of no item.
        for text, sure in (("How much gold do I have?", True), ("my dailies?", True), ("Which dungeons did I run?", True),
                           ("How much milk do I have left?", False), ("Is there gold in Wales?", False),
                           ("Where is my umbrella?", False)):
            found = gw2_tools.topics(text, _OFFERED, True)
            self.assertTrue(found, text)
            self.assertEqual((gw2_tools.surely(text, found, False, lately=True), surely(text)), (sure, False), text)
        self.assertFalse(surely("Good evening."))
        self.assertFalse(gw2_tools.surely(None, [("gw2_wallet", "wallet")], True))
        self.assertTrue(gw2_tools.surely("any with viper stats?", [("gw2_stats", "gear")], False))

    def test_only_tools_offered_at_most_two_strong_first(self):
        self.assertEqual(self.topics("my delivery box?", offered={"gw2_account"}), [])
        self.assertEqual(self.topics("what's in my wallet, my achievements and the wizard's vault?"), ["gw2_account"])
        self.assertEqual(self.topics("what's in my wallet, my achievements and the wizard's vault?", in_talk=True),
                         ["gw2_account", "gw2_wallet"])
        self.assertEqual(self.topics("How much gold if I sell what's in my material storage?", in_talk=True),
                         ["gw2_find_item", "gw2_trading_post"])
        self.assertEqual(self.topics("my wallet and achievements?", in_talk=True), ["gw2_wallet", "gw2_achievements"])
        # A part named once, by its strong words and weak alike.
        self.assertEqual(self.topics("how many laurels and how much gold?", in_talk=True), ["gw2_wallet"])
        self.assertEqual(gw2_tools.TOPICS_NAMED, 2)
        for nothing in ("", "   ", None, 5, "Good evening, Fritz."):
            self.assertEqual(self.topics(nothing, in_talk=True), [])

    def test_each_part_is_named_for_the_model(self):
        [(name, what)] = gw2_tools.topics("my delivery box?", _OFFERED, False)
        self.assertEqual(mister_fritz._gw2_parts([(name, what)]),
                         "Trading Post orders, sales or delivery box (gw2_trading_post)")
        self.assertEqual(mister_fritz._gw2_parts(gw2_tools.topics("my wallet and achievements?", _OFFERED, True)),
                         "wallet (gw2_wallet) or achievements (gw2_achievements)")


class _Runs:
    """Each stream() plays the next script, its inputs and config kept."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.given, self.configs = [], []

    def stream(self, inputs, config=None, stream_mode=None):
        self.given.append(inputs)
        self.configs.append(config)
        script = self.scripts.pop(0)
        if isinstance(script, Exception):
            raise script
        yield from (script() if callable(script) else script)


def _ends(*last):
    return [("values", {"messages": [SystemMessage(content="persona"), HumanMessage(content="q"), *last]})]


_TOOL = [AIMessage(content="", tool_calls=[{"name": "gw2_trading_post", "args": {"what": "delivery"}, "id": "c1"}]),
         ToolMessage(content="Nothing waits in your trading post's delivery box.", name="gw2_trading_post",
                     tool_call_id="c1")]


def _streamed(text, shown, case):
    """A reply written, and seen as it is, then whole."""
    def script():
        yield ("messages", (AIMessageChunk(content=text, id="m1"), {}))
        yield ("messages", (AIMessageChunk(content=" And that is all I know of it, sir, I fear.", id="m1"), {}))
        case.assertTrue(shown, "held back")
        yield from _ends(AIMessage(content=text))
    return script


class TestTheTurn(_ExecutorCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_TP)

    def turn(self, *scripts, said="Can you see what is in my delivery box?", before=(), saw=None, **metadata):
        runs = _Runs(*scripts)
        mister_fritz._AGENT_CACHE.clear()          # each turn its own scripted agent
        state = {"messages": [*before, HumanMessage(content=said, id="h1")], "image_paths": [],
                 "user_image_paths": []}
        if saw is not None:             # what is in the picture that came with it, "" being that he couldn't see
            sight = Sight(1)
            sight.seen, sight.unseen = ({1: saw}, []) if saw else ({}, [1])
            metadata["user_image_paths"] = ["shot.png"]
        with patch.object(mister_fritz, "create_agent", lambda *a, **k: runs), \
                patch.object(mister_fritz, "look_over", lambda *a, **k: sight), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(state, config={"metadata": {"user_id": "discord-1", **{**_DM, **metadata}}})
        return runs, out, [c.args[0] for c in counted.call_args_list]

    @staticmethod
    def told(given) -> str:
        return "\n".join(_rules(given))

    def test_told_the_tool_and_asked_once_more(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(AIMessage(content=_MADE_UP)), _ends(*_TOOL, AIMessage(content=_READ)))
        note = mister_fritz.GW2_TOPIC_NOTE.format(
            parts="Trading Post orders, sales or delivery box (gw2_trading_post)")
        self.assertEqual(_rules(runs.given[0]), [note])
        again = runs.given[1]["messages"]
        self.assertEqual(again[:-1], _ends()[0][1]["messages"])            # the made-up reply left out
        self.assertEqual(again[-1], ("user", mister_fritz.GW2_UNTOOLED.format(
            parts="Trading Post orders, sales or delivery box (gw2_trading_post)")))
        self.assertEqual(out["messages"][-1].content, _READ)
        self.assertNotIn(_MADE_UP, str(out))
        self.assertIn("agent.gw2_untooled", counted)
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model answered of Guild Wars 2 (gw2_trading_post) "
                                       "with no tool; asked once more"])
        self.assertEqual(runs.configs[1]["recursion_limit"],
                         min(mister_fritz.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS))

    def test_said_cold_of_something_else_it_is_answered_once(self):
        """A hedge of laurels: told what to do if it is of the game, and the
        reply is neither held back, asked for again, nor kept from memory."""
        for said in ("How do I prune a laurel hedge?", "My paladin found a legendary weapon. Name it?"):
            with self.subTest(said=said):
                flags, shown = mister_fritz._TurnFlags(), []
                runs, out, counted = self.turn(
                    _streamed("In spring, sir.", shown, self), said=said, turn_flags=flags,
                    streaming_callback=lambda delta, accumulated, restart=False: shown.append(accumulated))
                self.assertEqual(len(runs.given), 1)
                self.assertEqual(len(_rules(runs.given[0])), 1)
                self.assertFalse(flags.gw2_topic)
                self.assertNotIn("agent.gw2_untooled", counted)
        flags = mister_fritz._TurnFlags()
        self.turn(_ends(*_TOOL, AIMessage(content=_READ)), turn_flags=flags)
        self.assertTrue(flags.gw2_topic)

    def test_said_cold_an_excuse_is_no_affair_of_the_game_s(self):
        runs, _, counted = self.turn(_ends(AIMessage(content="One moment, sir. In spring, as a rule.")),
                                     said="How do I prune a laurel hedge?")
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_excuse", counted)

    def test_the_number_they_asked_about_is_worked_with(self):
        """"How far am I from fractal level 100?": 13 is in no tool's answer,
        and his right one was dropped."""
        level = [AIMessage(content="", tool_calls=[{"name": "gw2_account", "args": {"what": "progress"}, "id": "c"}]),
                 ToolMessage(content="Fractal level: 87", name="gw2_account", tool_call_id="c")]
        flags = mister_fritz._TurnFlags()
        flags.gw2_ran = True
        for said, before in (("How far am I from fractal level 100?", ()),
                             ("How far am I from fractal level 100?", [HumanMessage(content="3" * 5000, id="p0"),
                                                                      AIMessage(content="Pi, sir.", id="p1")])):
            with self.subTest(before=bool(before)):
                runs, out, counted = self.turn(_ends(*level, AIMessage(content="You are at 87: 13 levels to go.")),
                                               said=said, before=before, turn_flags=flags)
                self.assertEqual((len(runs.given), out["messages"][-1].content), (1, "You are at 87: 13 levels to go."))
                self.assertFalse([c for c in counted if c.startswith("agent.gw2_")])

    def test_the_next_day_s_questions_are_not_of_it(self):
        """Within the hour a weak word is told of; after it, "how many eggs
        do I have left?" is about eggs. And with other things said since, one
        is surely of the game only where it is said of their own."""
        for hours, within in ((0.5, True), (14, False)):
            then = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
            before = [HumanMessage(content="how much karma?", id="h01"),
                      AIMessage(content="50,000.", id="a01", additional_kwargs={"ts": then, "gw2": True}),
                      HumanMessage(content="thanks", id="h02"), AIMessage(content="Sir.", id="a02"),
                      HumanMessage(content="and tea?", id="h03"), AIMessage(content="Sir.", id="a03")]
            for said, times in (("How many eggs do I have left?", 1), ("Any update on the parcel?", 1),
                                ("Can you recommend a good dungeon crawler?", 1), ("How much karma have I now?", 2),
                                ("What did I sell yesterday?", 2)):
                with self.subTest(hours=hours, said=said):
                    flags = mister_fritz._TurnFlags()
                    runs, _, _ = self.turn(*[_ends(AIMessage(content="None that I know of, sir."))] * 2, said=said,
                                           before=before, turn_flags=flags)
                    self.assertEqual(flags.gw2_topic, within and times == 2)
                    self.assertEqual((len(runs.given), len(_rules(runs.given[0]))), (times, 1) if within else (1, 0))
                    # What was asked is told him all the same.
                    self.assertIn("how much karma?", str(runs.given[0]["messages"][-1]))

    def test_a_tool_called_is_answer_enough(self):
        for called in (_TOOL, [AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": "w"}]),
                               ToolMessage(content="a page", name="search_web", tool_call_id="w")]):
            with self.subTest(called=called[0].tool_calls[0]["name"]):
                runs, out, counted = self.turn(_ends(*called, AIMessage(content=_READ)))
                self.assertEqual(len(runs.given), 1)
                self.assertNotIn("agent.gw2_untooled", counted)

    def test_what_a_picture_shows_is_answer_enough(self):
        """A figure of a screenshot that came with it is where he read it; but
        not one it doesn't show, nor a reply of none, which may be made up."""
        def answers(text, given):
            return [("values", {"messages": [*(HumanMessage(content=m[1]) if isinstance(m, tuple) else m
                                               for m in given), AIMessage(content=text)]})]

        shot, said = "A window holding 12 gold and 30 coins.", "Are there 5 of these in my delivery box?"
        for saw, says, kept in ((shot, "It holds 12 gold, sir.", True), (shot, "There are 30, sir, and not 5.", True),
                                (shot, "It holds 77 gold, sir.", False), (shot, "There are 30, sir, and 9 more.", False),
                                (shot, "None of them, sir.", False), (shot, "All 5, sir.", False),
                                ("", "It is empty, sir.", False), (None, "It is empty, sir.", False)):
            with self.subTest(saw=saw, says=says):
                shown = [HumanMessage(content=f"> {saw}\n{said}")]
                scripts = [answers(says, shown)] + ([] if kept else [_ends(*_TOOL, AIMessage(content=_READ))])
                runs, out, counted = self.turn(*scripts, said=said, saw=saw)
                self.assertEqual(len(runs.given), 1 if kept else 2)
                self.assertEqual("agent.gw2_untooled" in counted, not kept)

    def test_a_gw2_tool_run_is_enough(self):
        flags = mister_fritz._TurnFlags()
        flags.gw2_ran = True
        runs, out, _ = self.turn(_ends(AIMessage(content=_READ)), turn_flags=flags)
        self.assertEqual(len(runs.given), 1)

    @staticmethod
    def written(text, segment):
        return ("messages", (AIMessageChunk(content=text, id=segment), {}))

    def test_held_back_where_it_streams(self):
        """Discord edits its message, and the desk speaks, as a reply is
        written: the made-up one is never shown, the one asked again is."""
        shown = []
        runs, out, counted = self.turn(
            [self.written(_MADE_UP, "m1"), *_ends(AIMessage(content=_MADE_UP))],
            [*_ends(_TOOL[0]), *_ends(*_TOOL), self.written(_READ, "m2"), *_ends(*_TOOL, AIMessage(content=_READ))],
            streaming_callback=lambda delta, accumulated, restart=False: shown.append(accumulated))
        self.assertEqual(len(runs.given), 2)
        self.assertIn("agent.gw2_untooled", counted)
        self.assertFalse([s for s in shown if "1,920" in s])
        self.assertEqual(shown[-1], _READ)
        self.assertEqual(out["messages"][-1].content, _READ)

    def test_the_reply_that_stands_is_shown_and_its_mood_told(self):
        """Should asking again fail, the made-up reply stands, shown as it
        was written (the tail the emitter held with it) and its mood told;
        asked again, its mood is never told."""
        made_up = "[mood:pleased] " + _MADE_UP
        first = [self.written(made_up[:-4], "m1"), self.written(made_up[-4:], "m1"),
                 *_ends(AIMessage(content=made_up))]

        def began_then_down():
            yield from _ends(_TOOL[0])
            yield self.written("[mood:weary] Begun", "m2")
            raise RuntimeError("ollama down")
        read = [*_ends(_TOOL[0]), *_ends(*_TOOL), self.written("[mood:dry] " + _READ, "m2"),
                *_ends(*_TOOL, AIMessage(content="[mood:dry] " + _READ))]
        for min_chars in (1, 7):
            shown, told = [], []
            with self.subTest(min_chars=min_chars), patch.object(mister_fritz, "STREAM_MIN_CHARS", min_chars), \
                    self.assertLogs(mister_fritz.logger, "WARNING"):
                self.turn(first, began_then_down, mood_callback=told.append,
                          streaming_callback=lambda d, acc, restart=False: shown.append((d, acc, restart)))
                self.assertEqual((told, shown[0][2], "".join(d for d, _, _ in shown), shown[-1][1]),
                                 (["pleased"], True, _MADE_UP, _MADE_UP))
        told = []
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            self.turn(first, read, mood_callback=told.append, streaming_callback=lambda d, acc, restart=False: None)
        self.assertEqual(told, ["dry"])

    def test_a_reply_with_a_tool_streams_on(self):
        shown = []

        def answered():
            yield self.written("Let me look, sir.", "m1")
            self.assertEqual(shown, [])                         # held...
            yield from _ends(_TOOL[0])
            self.assertEqual(shown, ["Let me look, sir."])     # ...let go at the call, before the answer
            yield from _ends(*_TOOL)
            yield self.written(_READ, "m2")
            yield from _ends(*_TOOL, AIMessage(content=_READ))
        runs, out, counted = self.turn(answered,
                                       streaming_callback=lambda d, accumulated, restart=False: shown.append(accumulated))
        self.assertEqual(shown, ["Let me look, sir.", _READ])
        self.assertNotIn("agent.gw2_untooled", counted)

    def test_held_only_on_such_a_turn_and_let_go_at_the_end(self):
        shown = []
        callback = lambda d, accumulated, restart=False: shown.append(accumulated)   # noqa: E731

        def live():
            yield self.written("Good evening, sir.", "m1")
            self.assertEqual(shown, ["Good evening, sir."])
            yield from _ends(AIMessage(content="Good evening, sir."))
        self.turn(live, said="Good evening!", streaming_callback=callback)
        # Not asked again (a gw2 tool ran): what waited is shown at the end.
        shown.clear()
        flags = mister_fritz._TurnFlags()
        flags.gw2_ran = True
        runs, out, _ = self.turn([self.written(_READ, "m1"), *_ends(AIMessage(content=_READ))],
                                 streaming_callback=callback, turn_flags=flags)
        self.assertEqual((len(runs.given), shown), (1, [_READ]))

    def test_words_asking_nothing_of_the_account(self):
        runs, out, counted = self.turn(_ends(AIMessage(content="Good evening, sir.")), said="Good evening!")
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("Guild Wars 2: nothing of their account", self.told(runs.given[0]))

    def test_weak_words_in_the_talk(self):
        said = "Could you tell me what my open items are to sell?"
        runs, _, _ = self.turn(_ends(AIMessage(content=_READ)), said=said)
        self.assertNotIn("Guild Wars 2: nothing of their account", self.told(runs.given[0]))
        before = [HumanMessage(content="my wallet?", id="h0"),
                  AIMessage(content="12 gold, sir.", additional_kwargs={"ts": mister_fritz._now_iso(), "gw2": True})]
        runs, _, _ = self.turn(_ends(AIMessage(content=_READ)), said=said, before=before)
        self.assertIn("Guild Wars 2: nothing of their account", self.told(runs.given[0]))
        # A reply that only saw one is the talk too, though not shown
        # (_just_asked), and a /gw2 command just run.
        before[-1] = AIMessage(content="As I said.", additional_kwargs={"ts": mister_fritz._now_iso(), "gw2_seen": True})
        runs, _, _ = self.turn(_ends(AIMessage(content=_READ)), said=said, before=before)
        self.assertIn("Guild Wars 2: nothing of their account", self.told(runs.given[0]))
        gw2_tools.note_asked("discord-1", "/gw2 wallet")
        runs, _, _ = self.turn(_ends(AIMessage(content=_READ)), said=said)
        self.assertIn("Guild Wars 2: nothing of their account", self.told(runs.given[0]))

    def test_a_follow_up_answered_from_the_answer_in_view(self):
        """Of a part not asked by name, with a Guild Wars 2 answer in view: a
        reply from it stands, no tool called (the probe asked it again in
        every run); one giving a figure it wasn't shown is asked again, as
        is one of a part asked by name, and one with no answer in view."""
        box = "Waiting in your delivery box: 12 gold, 34 silver, 56 copper and 6 items, sir."
        in_view = [HumanMessage(content="What is in my delivery box?", id="h0"),
                   AIMessage(content=box, additional_kwargs={"ts": mister_fritz._now_iso(), "gw2": True})]

        def ends(before, said, reply):
            return [("values", {"messages": [SystemMessage(content="persona"), *before,
                                             HumanMessage(content=said, id="h1"), AIMessage(content=reply)]})]
        said = "Is that more than 10 gold?"
        for asked, reply in ((said, "Indeed, sir: 12 gold, 34 silver and 56 copper, and 6 items besides."),
                             (said, "It is, by a margin of two gold."), (said, "It is: 2 gold more than 10 gold."),
                             ("How much gold would 3 of those hold?", "37 gold, 3 silver and 68 copper, sir."),
                             ("Is that more than 10 gold in Guild Wars 2?", "It is, sir.")):    # the game is no part
            with self.subTest(stands=(asked, reply)):
                runs, out, counted = self.turn(ends(in_view, asked, reply), said=asked, before=in_view)
                self.assertEqual((len(runs.given), out["messages"][-1].content), (1, reply))
                self.assertNotIn("agent.gw2_untooled", counted)
        for before, asked, reply in ((in_view, said, "It holds 1,920 gold, sir."),
                                     (in_view, said, "It holds 12 gold and 9 items, sir."),
                                     (in_view, "What else is in my delivery box?", box),
                                     ([], "How much gold do I have?", "Nothing, sir.")):
            if not before:
                gw2_tools.note_asked("discord-1", "/gw2 tradingpost")     # the talk, with no answer in view
            with self.subTest(asked_again=(asked, reply)), self.assertLogs(mister_fritz.logger, "WARNING"):
                runs, out, counted = self.turn(ends(before, asked, reply), _ends(*_TOOL, AIMessage(content=_READ)),
                                               said=asked, before=before)
                self.assertEqual((len(runs.given), out["messages"][-1].content), (2, _READ))
                self.assertIn("agent.gw2_untooled", counted)

    def test_not_for_a_reminder(self):
        runs, _, _ = self.turn(_ends(AIMessage(content=_MADE_UP)), surface="scheduler")
        self.assertEqual(len(runs.given), 1)

    def test_asking_again_failing_leaves_the_reply(self):
        flags = mister_fritz._TurnFlags()

        def part_then_down():
            yield from _ends(_TOOL[0])                 # the run so far, a tool call pending
            flags.gw2_ran = True                       # ...that ran, and set what it sets
            flags.gw2_beneath = ["a plan"]
            flags.left_out = 2                         # no room for what it looked up; the first reply had it all
            raise RuntimeError("ollama down")
        for failing in (RuntimeError("ollama down"), part_then_down):
            flags.gw2_ran, flags.gw2_beneath = False, None
            with self.subTest(failing=failing), self.assertLogs(mister_fritz.logger, "WARNING") as logs:
                runs, out, counted = self.turn(_ends(AIMessage(content=_MADE_UP)), failing, turn_flags=flags)
            self.assertEqual(out["messages"][-1].content, _MADE_UP)
            self.assertIn("agent.gw2_untooled_failed", counted)
            self.assertIn("asking again failed (RuntimeError); the reply stands", logs.output[-1])
            # No tool's answer: not marked as one, and no plan beneath it.
            self.assertEqual((flags.gw2_ran, flags.gw2_beneath), (False, None))
            self.assertNotIn("gw2", out["messages"][-1].additional_kwargs)
            self.assertTrue(flags.gw2_topic)

    def test_once_a_turn(self):
        """A wordless reply is asked again first (SAY_SOMETHING); its answer
        is not asked a second time."""
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(_ends(AIMessage(content="")), _ends(AIMessage(content=_MADE_UP)))
        self.assertEqual(len(runs.given), 2)
        self.assertEqual(runs.given[1]["messages"][-1], ("user", mister_fritz.SAY_SOMETHING))
        self.assertNotIn("agent.gw2_untooled", counted)

    def test_a_reply_still_calling_a_tool_or_with_no_words(self):
        self.assertFalse(mister_fritz._answered_untooled(None))
        self.assertFalse(mister_fritz._answered_untooled({"messages": []}))
        self.assertFalse(mister_fritz._answered_untooled(_ends(_TOOL[0])[0][1]))
        calling = AIMessage(content="Let me look, sir.", tool_calls=_TOOL[0].tool_calls)
        self.assertFalse(mister_fritz._answered_untooled(_ends(calling)[0][1]))
        self.assertFalse(mister_fritz._answered_untooled(_ends(AIMessage(content="[mood:pleased] "))[0][1]))
        self.assertFalse(mister_fritz._answered_untooled(_ends(*_TOOL, AIMessage(content=_READ))[0][1]))
        self.assertTrue(mister_fritz._answered_untooled(_ends(AIMessage(content=_MADE_UP))[0][1]))
        # Tools of an earlier turn are not this one's.
        earlier = {"messages": [HumanMessage(content="a"), *_TOOL, AIMessage(content="x"), HumanMessage(content="b"),
                                AIMessage(content=_MADE_UP)]}
        self.assertTrue(mister_fritz._answered_untooled(earlier))
