"""Every character's equipment templates, and excuses no tool gave.

A player asked for "a complete list of all equipment templates for all
characters", with each piece's tier and stats (22 December). gw2_account
could only say what one character wore, its tier and most pieces' stats left
out, so it asked "Which character?". Fritz wrote "[Data unavailable]" by the
first of them, said the tool gave him a null result, and then that he was
still waiting for it: he had called no tool for either.
"""
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

import gw2_client
import gw2_store
import gw2_tools
import mister_fritz
from agent_tools import Sight

from test_gw2_tools import _ALL, _KEY, AccountCase, _character, _ExecutorCase, _Flags, _ok  # noqa: E402
from test_gw2_untooled import _DM, _OFFERED, _Runs, _ends  # noqa: E402
from test_mister_fritz import _rules  # noqa: E402

_ASKED = ("Can you give me a complete list of all equipment templates for all characters, including the tier of "
          "each piece of equipment (exotic, ascended, etc.) as well as the stat distribution?")
# What he wrote, the characters' names left out.
_UNAVAILABLE = ("I shall start with the first few.\n\n**Ana**\n*   **Weapon:** [Data unavailable]\n"
                "*   **Armor:** [Data unavailable]")
_NULL = ("The specific tool I am tasked with using to retrieve your character's information is currently returning a "
         "null result for those entries. I shall attempt to re-query the system. One moment, if you please.")
_WAITING = ("I am very much still here. I am currently awaiting a more coherent response from the data systems "
            "regarding your equipment, but I shall persevere.")

_ITEMS = [{"id": 1, "name": "Zojja's Visor", "rarity": "Ascended", "details": {"infix_upgrade": {"id": 161}}},
          {"id": 2, "name": "Twilight", "rarity": "Legendary", "details": {"stat_choices": [161, 162]}},
          {"id": 3, "name": "Pearl Broadsword", "rarity": "Exotic", "details": {"infix_upgrade": {"id": 162}}},
          {"id": 4, "name": "Relic of the Fractal", "rarity": "Exotic", "details": {}},
          {"id": 5, "name": "Superior Rune", "rarity": "Exotic", "details": {"infix_upgrade": {"id": 999}}},
          {"id": 6, "name": "Odd Thing"}]
_STATS = [{"id": 161, "name": "Berserker's"}, {"id": 162, "name": "Viper's"}]


def _piece(item, slot, **more):
    return {"id": item, "slot": slot, "location": "Equipped", **more}


_FIRST = {"tab": 1, "name": "Power  Greatsword", "is_active": True, "equipment": [
    _piece(2, "WeaponA1", stats={"id": 162}), _piece(1, "Helm", upgrades=[5]), _piece(1, "Coat"),
    _piece(3, "Boots"), _piece(4, "Relic")]}
_SECOND = {"tab": 2, "name": "", "is_active": False, "equipment": [
    _piece(3, "WeaponB1"), _piece(6, "Amulet"), _piece(77, "Ring1"), _piece(78, "Relic"), _piece(1, "FutureSlot")]}
_EMPTY = [{"tab": n, "name": "", "is_active": False, "equipment": []} for n in (3, 4)]
_HEAD = "Each of your {} characters' equipment templates, by number, most played first:"
_ZOJJA = "\n".join([
    "- Zojja Two",
    "  1 “Power Greatsword” (worn now): weapons 1 Legendary Viper's; armor 2 Ascended Berserker's, 1 Exotic Viper's; "
    "Relic of the Fractal (Exotic)",
    "  2: weapons 1 Exotic Viper's; trinkets 2 ArenaNet does not name; a relic ArenaNet does not name; "
    "other 1 Ascended Berserker's",
    "  empty: 3 and 4"])


class Templates(AccountCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_ALL)
        self.every(("Ana", 3, []), ("Zojja Two", 900, [_SECOND, *_EMPTY, _FIRST]))
        self.answer("/v2/items", _ok(_ITEMS))
        self.answer("/v2/itemstats", _ok(_STATS))

    def every(self, *characters):
        self.answer("/v2/characters", _ok([_character(name, hours, equipment_tabs=tabs)
                                           for name, hours, tabs in characters]))


class TestEveryCharacter(Templates):

    def test_every_template_with_its_rarity_and_stats_in_one_request(self):
        flags = _Flags()
        self.assertEqual(self.ask("equipment", flags), "\n".join([
            _HEAD.format(2), _ZOJJA, "- Ana", "  ArenaNet lists no equipment templates"]))
        self.assertTrue(flags.gw2_ran)
        [asked] = self.sent_to("/v2/characters")
        self.assertEqual(asked.url.params["ids"], "all")
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"])
        # The names, public, asked once for them all.
        [items], [stats] = self.sent_to("/v2/items"), self.sent_to("/v2/itemstats")
        self.assertEqual(items.url.params["ids"], "1,2,3,4,6,77,78")
        self.assertEqual(stats.url.params["ids"], "161,162")
        self.assertNotIn("Authorization", items.headers)

    def test_beneath_his_reply_where_it_is_read(self):
        """The model is told the person sees the list, and gets it too."""
        flags = _Flags()
        flags.gw2_beneath = []
        said = self.ask("equipment", flags)
        note, rest = said.split("\n", 1)
        self.assertEqual(note, gw2_tools.TEMPLATES_BENEATH)
        self.assertEqual(flags.gw2_beneath, [rest])
        self.assertTrue(rest.startswith(f"{_HEAD.format(2)}\n- Zojja Two"))
        flags.gw2_beneath = []
        for more in ({"slots": "armor"}, {"character": "Zed"}):          # one kind, or one character: his to say
            self.ask("equipment", flags, **more)
        self.assertEqual(flags.gw2_beneath, [])

    def test_too_many_keep_whole_characters_and_the_rest_is_said(self):
        names = [f"Character number {i:02d}" for i in range(gw2_tools.CHARACTERS_SHOWN + 2)]
        tabs = [{**_FIRST, "tab": n, "name": "A rather long template name " * 2} for n in range(1, 4)]
        self.every(*((name, 100 - i, tabs) for i, name in enumerate(names)))
        said = self.ask("equipment")
        kept = said.count("\n- ")
        self.assertLessEqual(len(said), gw2_tools.EVERY_CHARACTER_MAX_CHARS)
        self.assertEqual(said.count("Relic of the Fractal"), 3 * kept)                         # each one whole
        self.assertTrue(said.endswith(f"\n…and {len(names) - kept} more characters, not shown: name one to see it."))
        flags = _Flags()
        flags.gw2_beneath = []
        told = self.ask("equipment", flags)
        [shown] = flags.gw2_beneath
        self.assertLessEqual(len(told), gw2_tools.EVERY_CHARACTER_MAX_CHARS)
        self.assertLessEqual(len(shown), gw2_tools.TEMPLATES_MAX_CHARS)
        self.assertGreater(shown.count("\n- "), kept)
        self.assertTrue(told.endswith(f"\n…and {len(names) - told.count(chr(10) + '- ')} more characters, in the "
                                      "list they are shown."), told[-90:])
        self.assertTrue(shown.endswith("more characters, not shown: name one to see it."))
        # How many there are is said, so a reply that counts them made nothing up.
        self.assertEqual(gw2_tools.unsourced_counts(f"All {len(names)} of your characters are listed below, sir.",
                                                    [told]), [])
        # /gw2 equip shows the person the list itself, so it is as long.
        self.assertEqual(gw2_tools.account("discord-1", None, "equipment", called="/gw2 equip"), shown)

    def test_no_characters_no_templates_and_junk(self):
        self.every(("Ana", 1, None), ("Bo", 9, [{"tab": "1"}, "junk", {"tab": 2, "equipment": "junk"},
                                                {"tab": 3, "equipment": 5}]))
        self.assertEqual(self.ask("equipment"), "\n".join([
            _HEAD.format(2), "- Bo", "  empty: 2 and 3", "- Ana", "  ArenaNet lists no equipment templates"]))
        self.assertEqual(self.sent_to("/v2/items"), [])
        self.answer("/v2/characters", _ok([]))
        self.assertEqual(self.ask("equipment"), "You have no characters.")

    def test_the_stats_chosen_before_the_item_s_own_and_the_one_worn_unnamed(self):
        chosen = [_piece(1, "Helm", stats={"id": 162})]
        self.every(("Ana", 1, [{"tab": 1, "name": "Spare", "is_active": False, "equipment": chosen},
                               {"tab": 2, "name": "", "is_active": True, "equipment": chosen}]))
        self.assertEqual(self.ask("equipment"), "\n".join([
            "Your one character's equipment templates, by number:", "- Ana", "  1 “Spare”: armor 1 Ascended Viper's", "  2 (worn now): armor 1 Ascended Viper's"]))

    def test_never_shown_to_others(self):
        with self.assertRaises(gw2_tools.PrivateAnswer):
            gw2_tools.account("discord-1", None, "equipment", shared=True, called="/gw2 equip")
        self.assertEqual(self.keys_sent(), [])

    def test_taken_before_the_names_fail(self):
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/items", httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("equipment")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)


_UNSHOWN = "\nArenaNet doesn't show its other equipment templates just now."


class TestOneCharacter(Templates):

    _TABS = "/v2/characters/Zojja Two/equipmenttabs"
    _WORN = ("What Zojja Two wears now:\n"
             "Weapon set 1, main hand: Twilight (Legendary, Viper's)\n"
             "Head: Zojja's Visor (Ascended, Berserker's) with Superior Rune")

    def setUp(self):
        super().setUp()
        self.answer("/v2/characters", _ok(["Zojja Two"]))
        self.answer("/v2/characters/Zojja Two/equipment", _ok({"equipment": _FIRST["equipment"][:2]}))
        self.answer(self._TABS, _ok([_FIRST, _SECOND, *_EMPTY]))

    def test_rarity_the_stats_an_item_always_has_and_its_other_templates(self):
        self.assertEqual(self.ask("equipment", character="Zojja Two"), "\n".join([
            self._WORN, "Zojja Two's other equipment templates, not worn now, by number:", _ZOJJA.split("\n")[2]]))
        [asked] = self.sent_to(self._TABS)
        self.assertEqual(asked.url.params["tabs"], "all")

    def test_only_what_it_wears_where_that_is_what_was_asked(self):
        shared = gw2_tools.account("discord-1", None, "equipment", "Zojja Two", shared=True)
        self.assertEqual(shared, self._WORN)
        self.assertNotIn("template", self.ask("equipment", character="Zojja Two", slots="armor"))
        self.assertEqual(self.sent_to(self._TABS), [])

    def test_none_with_anything_in_it_or_none_shown(self):
        for tabs, more in ((_ok([_FIRST, *_EMPTY]), ""), (httpx.Response(404, json={"text": "no such id"}), ""),
                           (_ok("junk"), ""), (httpx.Response(500, json={}), _UNSHOWN)):
            with self.subTest(more=more):
                self.answer(self._TABS, tabs)
                self.assertEqual(self.ask("equipment", character="Zojja Two"), self._WORN + more)

    def test_a_refused_key_is_still_one(self):
        with patch.object(gw2_client, "get", side_effect=gw2_client.KeyNotAccepted(401)), \
                self.assertRaises(gw2_client.KeyNotAccepted):
            gw2_tools._other_templates("a key", "Ana")
        for failure in (gw2_client.AccountFailing(), httpx.ReadTimeout("slow")):
            with patch.object(gw2_client, "get", side_effect=failure):
                self.assertEqual(gw2_tools._other_templates("a key", "Ana"), [_UNSHOWN.strip()])

    def test_all_its_templates_fit(self):
        """Every slot filled, with runes and infusions, and six more."""
        slots = [slot for group in gw2_tools.SLOT_GROUPS.values() for slot in group]
        worn = [_piece(1, slot, upgrades=[5, 5], infusions=[7, 7, 7]) for slot in slots]
        self.answer("/v2/characters/Zojja Two/equipment", _ok({"equipment": worn}))
        self.answer(self._TABS, _ok([{**_FIRST, "equipment": worn, "tab": n, "is_active": n == 1,
                                      "name": "A name of some length"} for n in range(1, 8)]))
        said = self.ask("equipment", character="Zojja Two")
        self.assertGreater(len(said), gw2_tools.MAX_CHARS)
        self.assertIn("\n  7 “A name of some length”: ", said)
        self.assertNotIn("cut short", said)

    def test_wearing_nothing_its_templates_are_still_said(self):
        self.answer("/v2/characters/Zojja Two/equipment", _ok({"equipment": []}))
        self.assertTrue(self.ask("equipment", character="Zojja Two").startswith(
            "Zojja Two wears nothing ArenaNet lists.\nZojja Two's other equipment templates, not worn now, by number:\n"
            "  2: weapons"))


class TestTheirWords(unittest.TestCase):

    def test_templates_and_gear_are_the_account(self):
        def topics(text, in_talk=False):
            return [name for name, _ in gw2_tools.topics(text, _OFFERED, in_talk)]
        self.assertEqual(topics(_ASKED), ["gw2_account"])
        for text in ("What gear set should my D&D paladin wear?", "Is the landing gear set right?",
                     "Yes, all of my characters", "What gear do they have?", "Show all the characters",
                     "which is equipped"):
            with self.subTest(text=text):
                self.assertEqual(topics(text), [])
                self.assertEqual(topics(text, True), ["gw2_account"])
        for text in ("Yes, my gear arrived", "Lovely gear, thank you"):
            self.assertEqual(topics(text, True), [])

    def test_asks_if_stuck(self):
        stuck = gw2_tools.asks_if_stuck
        for text in ("Why is the data unavailable?", "Are you still working", "Any progress?", "Try it again please",
                     "did that work", "what happened", "Why isn't it there?", "Are you done"):
            with self.subTest(text=text):
                self.assertTrue(stuck(text, True))
                self.assertFalse(stuck(text, False))
        self.assertTrue(stuck("Why is my GW2 data unavailable?", False))
        for text in ("Why don't you like elves?", "Thank you, Fritz", "How are you today?", "What is my karma?", "", None, 5):
            with self.subTest(text=text):
                self.assertFalse(stuck(text, True))


# Each way a tool says that ArenaNet, its data or the key can't answer.
_FAILURES = (
    *(e.words for e in (gw2_client.GW2Error, gw2_client.KeyNotAccepted, gw2_client.AccountFailing,
                        gw2_client.Unavailable)),
    str(gw2_client.ScopeMissing(("progression",))), str(gw2_client.ScopeMissing(("progression", "builds"))),
    gw2_tools.NO_KEY, gw2_tools.NOT_TAKEN, gw2_tools.REJECTED_NOW, gw2_tools.INDEX_BUILDING, gw2_tools.INDEX_PARTIAL,
    gw2_tools.FORGE_BROKEN, gw2_tools.COLLECTIONS_NONE, gw2_tools.COLLECTIONS_SOME, gw2_tools.COST_UNREAD,
    gw2_tools.ARMOR_UNREAD, gw2_tools.ACHIEVEMENTS_BUILDING, gw2_tools.ACHIEVEMENTS_UNREAD,
    "ArenaNet couldn't show your luck just now.", "ArenaNet lists no public dailies just now.",
    "ArenaNet could not show your bank just now, so it is not in this.", "ArenaNet doesn't show your mounts just now.",
    "Still to do: 3 steps, which ArenaNet doesn't name just now.",
    "Finishers need the progression permission, which your key lacks.",
    "I can't plan Aurora: my recipe data, from 1 December, has no recipe.")


class TestExcuses(unittest.TestCase):

    def test_what_he_wrote(self):
        said = gw2_tools.unsaid_excuses
        which = "Which character? Yours are: Ana, Anabel."
        self.assertEqual(said(_UNAVAILABLE, [which]), ["Data unavailable"])
        self.assertEqual(said(_NULL, []), ["null", "re-query"])
        self.assertEqual(said(_WAITING, []), ["I am currently awaiting"])
        for text in ("Weapon: *Unavailable*", "The data is currently not available, sir.", "The tool returned nothing.",
                     "One moment, please. I shall see to it.", "I'm still retrieving your gear.",
                     "There is a technical difficulty, sir.", "I shall let you know once it answers."):
            with self.subTest(text=text):
                self.assertTrue(said(text, [which]))

    def test_the_commoner_ways_to_say_it(self):
        """The review's: nearly none of these was found, and the person was
        told that ArenaNet, or their key, was at fault."""
        said = gw2_tools.unsaid_excuses
        which = "Which character? Yours are: Ana, Anabel."
        for text in ("ArenaNet is down at the moment, sir.", "The request timed out.", "The API is not responding.",
                     "ArenaNet's servers are currently offline.", "The API isn't responding, sir.",
                     "ArenaNet appears to be having difficulties.", "The connection seems to be down.",
                     "ArenaNet's servers did not respond.", "An error occurred while reading your account.",
                     "I ran into an error, sir.", "I encountered an unexpected error.",
                     "I was unable to retrieve your equipment.", "I could not reach your account.",
                     "I couldn't load your characters.", "I am unable to retrieve your gear just now.",
                     "I have been unable to reach ArenaNet.", "Your key seems to be invalid, sir.",
                     "Your API key has expired.", "Your key lacks the permission.", "The tool came back empty.",
                     "The query failed, sir."):
            with self.subTest(text=text):
                self.assertTrue(said(text, [which], True))
                self.assertEqual(said(text, [which]), [])                    # with no gw2 tool run, words of every day
                self.assertEqual(said(text, ["ArenaNet isn't answering just now."], True), [])
        for text in ("The data isn't available, sir.", "I'm working on it, sir.", "One moment, sir.",
                     "I'll get back to you shortly.", "I shall come back to you with it."):
            with self.subTest(text=text):
                self.assertTrue(said(text, [which]))
        self.assertEqual(said("The data is unavailable: the request timed out.", [which], True),
                         ["data is unavailable"])                            # each kind once

    def test_one_a_tool_gave_is_no_excuse(self):
        said = gw2_tools.unsaid_excuses
        for source in _FAILURES:
            with self.subTest(source=source):
                self.assertEqual(said("The data is unavailable, sir; I shall try again.", ["Fine.", source]), [])
                self.assertTrue(gw2_tools.says_it_failed(source))

    def test_an_answer_holds_none(self):
        for text in ("It is not available on the Trading Post, sir.", "You are still working toward Aurora.",
                     "The search returned nothing for 'Foo'.", "That recipe is not available in my data.",
                     "That is all your data. Twilight is unavailable for coin.", "12 gold is awaiting you.", "Your data says the item is not available on the Trading Post.",
                     "Zojja Two wears Twilight (Legendary, Viper's), sir.", "Which of them did you mean, sir?",
                     "There is nothing in your delivery box.", "You are still 25 Mystic Clovers short.", "", None):
            with self.subTest(text=text):
                self.assertEqual(gw2_tools.unsaid_excuses(text, [_ZOJJA]), [])
                self.assertEqual(gw2_tools.unsaid_excuses(text, [_ZOJJA], True), [])
        # Nor what he can't do, a price that is down, or a match.
        for text in ("I cannot read your mail, sir.", "I can't access another's account.", "Ecto is down to 27 silver.",
                     "Your server is down 2,000 points to Kodash.", "Your server is down by a hair, sir.",
                     "Your server is down roughly 2,000 points on Red, sir.", "Your server is down a few thousand, sir.",
                     "I cannot retrieve what is in your guild's bank, sir, as no tool of mine reads it.",
                     "I could not read your mail, sir, but your purse holds 456 gold.",
                     "I can't load your template for you, sir.", "ArenaNet doesn't answer such questions, sir.",
                     "I could not say, sir.", "You have failed that achievement twice.",
                     "The dungeon has a timer; it ran out.", "Your Black Lion Chest keys number 4.",
                     "ArenaNet released it in 2012.", "I shall read them out: Ana and Anabel."):
            with self.subTest(text=text):
                self.assertEqual(gw2_tools.unsaid_excuses(text, [_ZOJJA], True), [])

    def test_a_long_message_is_soon_looked_through(self):
        for text in ("why " * 25_000, "why is it " * 10_000, "I am " * 20_000, "timed " * 15_000):
            begun = time.monotonic()
            gw2_tools.asks_if_stuck(text, True)
            gw2_tools.unsaid_excuses(text, [], True)
            self.assertLess(time.monotonic() - begun, 3, text[:12])
        self.assertTrue(gw2_tools.asks_if_stuck("Why on earth is it null, Fritz?", True))

    def test_no_list_of_ours_is_a_failure(self):
        """The tools' ordinary words excuse nothing."""
        for source in (_ZOJJA, "Which character? Yours are: Ana.", gw2_tools.TEMPLATES_BENEATH, gw2_tools.BENEATH,
                       "WvW: no team just now.", "  2 “Fix later”: armor 6 Ascended Viper's", _HEAD,
                       "Weapon set 1, main hand: an item ArenaNet does not name", "You have no character called 'Zed'.",
                       "  ArenaNet lists no equipment templates", "Gift of Exploration: not on the Trading Post.", ""):
            self.assertFalse(gw2_tools.says_it_failed(source), source)


_CALL = AIMessage(content="", tool_calls=[{"name": "gw2_account", "args": {"what": "equipment"}, "id": "c1"}])


def _answered(text, status="success"):
    return [_CALL, ToolMessage(content=text, name="gw2_account", tool_call_id="c1", status=status)]


class TestTheTurn(_ExecutorCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_ALL)

    def turn(self, *scripts, said="Why is the data unavailable?", ran=False, talk=True, failed=False, **metadata):
        runs = _Runs(*scripts)
        mister_fritz._AGENT_CACHE.clear()
        flags = mister_fritz._TurnFlags()
        flags.gw2_ran = ran
        before = [HumanMessage(content="Yes, all of my characters", id="h0"),
                  AIMessage(content=_UNAVAILABLE, id="a0", additional_kwargs={
                      "gw2": True, **({"gw2_failed": True} if failed else {})})] if talk else []
        state = {"messages": [*before, HumanMessage(content=said, id="h1")], "image_paths": [],
                 "user_image_paths": []}
        with patch.object(mister_fritz, "create_agent", lambda *a, **k: runs), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(state, config={"metadata": {
                "user_id": "discord-1", "turn_flags": flags, **_DM, **metadata}})
        self.flags = flags
        return runs, out, [c.args[0] for c in counted.call_args_list if c.args[0].startswith("agent.gw2_")]

    def test_a_failure_their_picture_shows_is_no_excuse_of_his(self):
        """They send the message they got, and he says what it says."""
        for saw, asked in (("A window that reads: the results are not available", []), ("Red words: Network error", []),
                           ("A cat on a rug.", ["agent.gw2_excuse"])):
            sight = Sight(1)
            sight.seen[1] = saw
            with self.subTest(saw=saw), patch.object(mister_fritz, "look_over", lambda *a, **k: sight):
                runs, out, counted = self.turn(_ends(AIMessage(content=_NULL)), _ends(AIMessage(content="Quite, sir.")),
                                               user_image_paths=["shot.png"])
                self.assertEqual((counted, len(runs.given)), (asked, 1 + len(asked)))

    def test_a_null_no_tool_gave_is_asked_again(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(AIMessage(content=_NULL)),
                                           _ends(*_answered(_ZOJJA), AIMessage(content="There they are, sir.")))
        self.assertEqual(_rules(runs.given[0])[-1], mister_fritz.GW2_STUCK_NOTE)
        again = runs.given[1]["messages"]
        self.assertEqual(again[:-1], _ends()[0][1]["messages"])                       # the excuse left out
        self.assertEqual(again[-1], ("user", mister_fritz.GW2_EXCUSED.format(words='"null" and "re-query"')))
        self.assertEqual(out["messages"][-1].content, "There they are, sir.")
        self.assertEqual(counted, ["agent.gw2_excuse"])
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model gave 2 excuse(s) no tool gave; "
                                       "asked once more"])
        self.assertEqual(runs.configs[1]["recursion_limit"],
                         min(mister_fritz.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS))

    def test_after_a_tool_that_failed_at_nothing(self):
        """The turn it began on: told "Which character?", he wrote "[Data
        unavailable]". Before the coin and the counts, and once."""
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(
                _ends(*_answered("Which character? Yours are: Ana."), AIMessage(content=f"{_UNAVAILABLE} 777 gold.")),
                _ends(*_answered("Which character? Yours are: Ana."), AIMessage(content="Which one, sir? 313 gold.")),
                said="Yes, them all, Fritz", ran=True)
        self.assertEqual((len(runs.given), counted), (2, ["agent.gw2_excuse"]))
        self.assertEqual(out["messages"][-1].content, "Which one, sir? 313 gold.")

    def test_arenanet_is_not_down_unless_a_tool_said_so(self):
        down = "ArenaNet is down at the moment, sir. The request timed out."
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(
                _ends(*_answered("Which character? Yours are: Ana."), AIMessage(content=down)),
                _ends(*_answered("Which character? Yours are: Ana."), AIMessage(content="Which one, sir?")),
                said="What gear do I have in GW2?", ran=True, talk=False)
        self.assertEqual((len(runs.given), counted), (2, ["agent.gw2_excuse"]))
        self.assertEqual(out["messages"][-1].content, "Which one, sir?")
        # No tool of the game's run, and nothing asked of it: his own affair.
        runs, out, counted = self.turn(_ends(AIMessage(content="The request timed out, I believe.")),
                                       said="Why did the web shop fail?", talk=False)
        self.assertEqual((len(runs.given), counted), (1, []))

    def test_what_a_tool_couldn_t_show_may_be_said(self):
        """The Wizard's Vault from before a reset, and a price ArenaNet left
        out: told that none failed, he took his right answer back."""
        old = gw2_tools._old_news("today's objectives", datetime(2026, 12, 9, 12, tzinfo=timezone.utc),
                                  datetime(2026, 12, 8, 23, tzinfo=timezone.utc))
        for answer, replies in (
                (f"The Wizard's Vault:\n{old}\nWeekly: 1 of 1 done.\nToday's fractals: 3, 4 and 5.",
                 ("Today's information isn't available until you next log in, sir.",
                  "I couldn't retrieve today's objectives, sir: the game hasn't saved your account since the reset.")),
                ("Dusk: ArenaNet gives no price for it just now.",
                 ("I could not obtain a price for Dusk just now, sir.",
                  "ArenaNet's price data isn't available for Dusk just now, sir."))):
            for reply in replies:
                with self.subTest(reply=reply):
                    runs, out, counted = self.turn(_ends(*_answered(answer), AIMessage(content=reply)),
                                                   said="What are my dailies?", ran=True)
                    self.assertEqual((len(runs.given), counted), (1, []))

    def test_a_check_that_fails_costs_no_answer(self):
        for name, check in (("unsourced_coin", gw2_tools), ("unsourced_counts", gw2_tools), ("_made_up_excuses", mister_fritz)):
            with self.subTest(name=name), patch.object(check, name, side_effect=ValueError("secret 4300 digits")), \
                    self.assertLogs(mister_fritz.logger, "WARNING") as logs:
                runs, out, counted = self.turn(_ends(*_answered(_ZOJJA), AIMessage(content="There they are, sir.")),
                                               said="What does Zojja wear?", ran=True)
            self.assertEqual((len(runs.given), counted), (1, ["agent.gw2_check_failed"]))
            self.assertEqual(out["messages"][-1].content, "There they are, sir.")
            self.assertIn("(ValueError)", logs.output[0])
            self.assertNotIn("secret", str(logs.output))
        # Nor does one asked of a picture make him call it made up.
        sight = Sight(1)
        sight.seen[1] = "A window holding 12 gold."
        with patch.object(mister_fritz, "look_over", lambda *a, **k: sight), \
                patch.object(gw2_tools, "unshown", side_effect=ValueError("x")), \
                self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(_ends(AIMessage(content="12 gold, sir.")), user_image_paths=["shot.png"],
                                           said="Is that my delivery box?", talk=False)
        self.assertEqual((len(runs.given), counted), (1, ["agent.gw2_check_failed"]))

    def test_a_tool_that_did_fail_may_be_said_to_have(self):
        for answers in (_answered("ArenaNet isn't answering just now."), _answered("what: bad", status="error")):
            runs, out, counted = self.turn(_ends(*answers, AIMessage(content=_NULL)), ran=True)
            self.assertEqual((len(runs.given), counted), (1, []))

    def test_the_turn_they_said_which(self):
        """"Yes, all of my characters", answered with no tool: no figure is
        in it, so nothing else asked again."""
        for made_up in (_UNAVAILABLE, "One moment, please, sir. I shall retrieve them."):
            with self.subTest(made_up=made_up), self.assertLogs(mister_fritz.logger, "WARNING"):
                runs, out, counted = self.turn(
                    _ends(AIMessage(content=made_up)),
                    _ends(*_answered(_ZOJJA), AIMessage(content="There they are, sir.")), said="Yes, all of my characters")
                self.assertEqual((out["messages"][-1].content, counted), ("There they are, sir.", ["agent.gw2_excuse"]))

    def test_a_tool_that_failed_the_turn_before(self):
        """What he says of it then is no excuse; and the reply it failed on
        is marked, a fine one not."""
        true = "ArenaNet wasn't answering when I asked, so the data was unavailable, sir."
        runs, out, counted = self.turn(_ends(AIMessage(content=true)), failed=True)
        self.assertEqual((len(runs.given), counted), (1, []))
        self.assertEqual(_rules(runs.given[0])[-1], mister_fritz.GW2_STUCK_FAILED)
        for answers, marked in ((_answered("ArenaNet's API isn't answering just now. Try again shortly."), True),
                                (_answered("what: bad", status="error"), True), (_answered(_ZOJJA), None)):
            runs, out, counted = self.turn(_ends(*answers, AIMessage(content="There, sir.")), ran=True)
            said = out["messages"][-1].additional_kwargs
            self.assertEqual((said["gw2"], said.get("gw2_failed")), (True, marked))

    def test_only_on_such_a_turn(self):
        for said, talk in (("Thank you, Fritz", True), ("Why is the data unavailable?", False)):
            with self.subTest(said=said):
                runs, out, counted = self.turn(_ends(AIMessage(content=_NULL)), said=said, talk=talk)
                self.assertEqual((len(runs.given), counted), (1, []))
                self.assertNotIn(mister_fritz.GW2_STUCK_NOTE, str(runs.given[0]))
        runs, out, counted = self.turn(_ends(AIMessage(content="I hadn't looked, sir. Which one do you mean?")))
        self.assertEqual((len(runs.given), counted), (1, []))

    def test_held_from_the_first_word(self):
        def written(text, segment):
            return ("messages", (AIMessageChunk(content=text, id=segment), {}))
        shown = []
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            self.turn([written(_WAITING, "m1"), *_ends(AIMessage(content=_WAITING))],
                      [written("I hadn't looked, sir.", "m2"), *_ends(AIMessage(content="I hadn't looked, sir."))],
                      said="Are you still working",
                      streaming_callback=lambda delta, accumulated, restart=False: shown.append(accumulated))
        self.assertTrue(shown)
        self.assertFalse([s for s in shown if "awaiting" in s])
        self.assertEqual(shown[-1], "I hadn't looked, sir.")

    def test_asking_again_failing_leaves_the_reply_and_its_marks(self):
        def fails():
            yield from _ends(*_answered(_ZOJJA))
            self.running.gw2_ran = True
            raise RuntimeError("ollama down")
        made = mister_fritz._TurnFlags

        def kept():
            self.running = made()
            return self.running
        with patch.object(mister_fritz, "_TurnFlags", kept), self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(AIMessage(content=_NULL)), fails)
        self.assertEqual(out["messages"][-1].content, _NULL)
        self.assertFalse(self.running.gw2_ran)                                      # no tool's answer is in it
        self.assertEqual(counted, ["agent.gw2_excuse", "agent.gw2_excuse_failed"])
        self.assertIn("asking again failed (RuntimeError); the reply stands", logs.output[-1])


if __name__ == "__main__":
    unittest.main()
