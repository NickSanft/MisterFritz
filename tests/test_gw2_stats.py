"""What a stat combination is, and which gear has one (gw2_stats).

Asked for any gear with "the giver stat distribution" (22 December), Fritz
called no tool and said there was none, made up what Giver's gives, then
read a list with none in it and named the Marauder trinkets there. Asked
again which character had them, he said so again, with no tool.
"""
import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import gw2_client
import gw2_stats
import gw2_tools
import mister_fritz

from test_gw2_templates import _piece
from test_gw2_tools import _ALL, _KEY, AccountCase, _character, _ExecutorCase, _Flags, _ok  # noqa: E402
from test_gw2_untooled import _DM, _OFFERED, _Runs, _ends  # noqa: E402
from test_mister_fritz import _notes, _rules  # noqa: E402

# What was asked, in order, and what he answered the third time.
_ANY = "Any with givers in the list?"
_MEANT = "Giver stat distribution is what I meant"
_THIS = "Do I have any piece of equipment equipped or in my interview with this stat distribution?"
_WHICH = "Can you tell me which character has the giver stat distribution items equipped?"
_MARAUDER = ("I can confirm that you do indeed have a \"Giver\" piece currently in use. On your character **Ana** you "
             "have **3 Ascended Marauder** trinkets equipped, the specific \"Giver\" items being worn.")
_GIVERS = ("Giver's gives Toughness most, then Healing Power and Concentration, or, on some pieces, Expertise most, "
           "then Vitality.")


class TestTheNames(unittest.TestCase):

    def test_what_each_gives(self):
        gives = {name: gw2_stats.gives(sets) for name, sets in gw2_stats.COMBINATIONS.items()}
        self.assertEqual(gw2_tools._stats_line("Giver's", gw2_stats.COMBINATIONS["Giver's"]), _GIVERS)
        self.assertEqual(gives["Marauder"], "Power and Precision most, then Vitality and Ferocity")
        self.assertEqual(gives["Viper's"], "Power and Condition Damage most, then Precision and Expertise")
        self.assertEqual(gives["Celestial"], "every attribute alike")
        self.assertEqual(gives["Mighty"], "Power")
        for sets in gw2_stats.COMBINATIONS.values():
            for said in sets:
                self.assertLessEqual(set(said.replace("; ", ", ").split(", ")), set(gw2_stats.ATTRIBUTES.values()))

    def test_read_from_arenanets_list(self):
        def entry(name, *given):
            return {"id": 1, "name": name, "attributes": [{"attribute": a, "multiplier": m, "value": 0} for a, m in given]}
        whole = entry("New  One's", ("Healing", 0.25), ("Toughness", 0.35), ("BoonDuration", 0.25))
        self.assertEqual(gw2_stats.sets_of([
            entry("New One's", ("Toughness", 0.35)), whole, entry("New One's", ("Vitality", 0.25), ("Precision", 0.35)),
            entry("Rabid and Apothecary's", ("Power", 1)), entry("", ("Power", 1)), entry("Odd", ("AgonyResistance", 1)),
            entry("Nought", ("Power", 0)), "junk", {"name": 5}, {"name": "None"}]),
            {"New One's": ("Toughness; Healing Power, Concentration", "Precision; Vitality")})
        self.assertEqual(gw2_stats.sets_of(None), {})

    def test_each_is_found_as_it_is_said(self):
        names = gw2_stats.COMBINATIONS
        for name in names:
            stem = name.removesuffix("'s")
            for said in (name, stem.lower(), f"{stem}'s", f"{stem}\u2019s stats", f"the {name} stat distribution",
                         f"{stem} gear", stem if stem.endswith("s") else f"{stem}s"):
                self.assertEqual(gw2_stats.named(said, names), name, said)
        self.assertEqual(gw2_stats.named("zerk", names), "Berserker's")
        for said in ("", None, "the set", "vipr", "Aurora", 5):
            self.assertIsNone(gw2_stats.named(said, names), said)
        self.assertEqual(gw2_stats.nearest("vipr", names), ["Viper's"])

    def test_the_note_has_every_full_one_and_no_other(self):
        lines = gw2_stats.note().split("\n")[1:]
        self.assertIn("Giver's: Toughness; Healing Power, Concentration | or, on some pieces: Expertise; Vitality", lines)
        self.assertIn("Marauder: Power, Precision; Vitality, Ferocity", lines)
        self.assertEqual([line.split(":")[0] for line in lines],
                         [name for name, sets in gw2_stats.COMBINATIONS.items()
                          if len(sets[0].replace(";", ",").split(",")) >= 3])
        self.assertNotIn("Mighty:", gw2_stats.note())

    def test_of_a_turn_that_names_some_it_has_those_alone(self):
        """The whole list is most of the room there is beside a message."""
        head, *lines = gw2_stats.note(["Giver's", "Mighty"]).split("\n")
        self.assertEqual(lines, ["Giver's: Toughness; Healing Power, Concentration | or, on some pieces: Expertise; Vitality",
                                 "Mighty: Power"])
        self.assertTrue(head.endswith("The others are not here: gw2_stats knows them.)"))
        self.assertLess(len(gw2_stats.note(["Giver's"])), 800)
        self.assertGreater(len(gw2_stats.note()), 2500)


    def test_one_that_asks_for_others_has_the_whole_list(self):
        """He can look one up by its name alone, not by what it gives."""
        for said, wanted in (
                ("What does Viper's give?", ["Viper's"]),
                ("I'd like to know what Viper's stats are", ["Viper's"]),
                ("Any with givers in the list?", ["Giver's"]),
                ("Is there something like Viper's stats but with toughness?", []),
                ("Which stats are like Viper's?", []),
                ("Is there an alternative to Viper's stats?", []),
                ("Which stats give condition damage, other than Trailblazer's stats?", []),
                ("Does Viper's give any vitality?", []),
                ("What gives toughness?", []), ("the stats, please", []), (None, [])):
            with self.subTest(said=said):
                self.assertEqual(gw2_stats.asked_about(said), wanted)


class TestTheirWords(unittest.TestCase):

    def topics(self, text, in_talk=True):
        return [name for name, _ in gw2_tools.topics(text, {**dict.fromkeys(_OFFERED), "gw2_stats": None}, in_talk)]

    def test_their_gear_with_one_is_the_tool_s(self):
        for text in (_ANY, _MEANT, _THIS, _WHICH, "Any with givers?", "Is any of my gear Marauder's?", "do i have those stats",
                     "I don't think I have vipers", "Do I have any zerk gear?", "Which of my characters has cele gear?",
                     "Which of my characters wears Berserker's?", "Do I have any Berserker's rings?",
                     "Is any of my armor Soldier's?", "Who has Viper\u2019s?", "Does Marrok have Giver's?",
                     "Is my ring Viper's?", "show me my viper gear", "Can you give me a list of my marauder gear?"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text), ["gw2_stats"])
                self.assertTrue(gw2_stats.speaks_of_stats(text, True))
        for text in (_MEANT, _WHICH, "Do I have viper stats?", "Do I have any Berserker's gear in GW2?"):
            self.assertEqual(self.topics(text, False), ["gw2_stats"], text)
        self.assertEqual(self.topics("Which equipment templates of mine have Viper's gear?"),
                         ["gw2_stats", "gw2_account"])

    def test_nothing_else_is(self):
        for text in ("What does Viper's give?", "I forget, what does Viper's give?", "Is Marauder's the same as Giver's?",
                     "Should I use Viper's or Trailblazer's on my necromancer?", "How do I craft Viper's armor?",
                     "How much is my Marauder gear worth?", "I met a quest giver who has more", "What stats are there?",
                     "I prefer Viper's to that", "Harrier's is lovely",
                     "Do I have a commander's tag?", "I have a sinister plan", "I have dire news", "I have a berserker",
                     "Which character has the most hours?", "", None, 5):
            with self.subTest(text=text):
                self.assertNotIn("gw2_stats", self.topics(text))
        # Outside talk of the game, only a name with "stats" is of it.
        for text in (_ANY, "Do I need a cleric's robe for D&D?", "My D&D character has a marauder set, any ideas?",
                     "Is my Dodge Viper gear shift broken?", "Do I have a trailblazer set of tires?"):
            with self.subTest(text=text):
                self.assertEqual(self.topics(text, False), [])
                self.assertFalse(gw2_stats.speaks_of_stats(text, False))
        # Not offered (no inventories permission), it isn't named.
        self.assertNotIn("gw2_stats", [name for name, _ in gw2_tools.topics(_WHICH, _OFFERED, True)])

    def test_a_turn_that_speaks_of_stats(self):
        for text in (_ANY, _THIS, "What gives concentration?", "Is Marauder's the same as Giver's?", "best stats for a healer"):
            self.assertTrue(gw2_stats.speaks_of_stats(text, True), text)
            self.assertFalse(gw2_stats.speaks_of_stats(text, False), text)
        self.assertTrue(gw2_stats.speaks_of_stats("What do viper stats do?", False))
        for text in ("How much gold have I?", "How are you?", "", None):
            self.assertFalse(gw2_stats.speaks_of_stats(text, True), text)

    def test_what_was_asked_that_no_tool_named(self):
        lists = "  4 (worn now): trinkets 3 Ascended Marauder"
        unread = gw2_stats.unread
        self.assertEqual(unread(_ANY, "None, sir.", [lists]), ["Giver's"])          # whatever he says of it
        self.assertEqual(unread(_THIS, _MARAUDER, [lists]), ["Giver's"])            # named by him alone
        self.assertEqual(unread(_THIS, _MARAUDER, []), ["Giver's", "Marauder"])
        self.assertEqual(unread(_ANY, _MARAUDER, [lists, _GIVERS]), [])
        self.assertEqual(unread("Do I have Marauder's?", "Three, sir, not Giver's.", [lists]), [])
        self.assertEqual(unread(_THIS, "None, sir.", [None]), [])


_ITEMS = [{"id": 1, "name": "Visor", "type": "Armor", "rarity": "Ascended", "details": {"infix_upgrade": {"id": 628}}},
          {"id": 2, "name": "Twilight", "type": "Weapon", "rarity": "Legendary", "details": {"stat_choices": [628, 9]}},
          {"id": 3, "name": "Janthir's Gaze", "type": "Trinket", "rarity": "Ascended", "details": {"infix_upgrade": {"id": 9}}},
          {"id": 4, "name": "Giver's Jewel", "type": "UpgradeComponent", "rarity": "Exotic",
           "details": {"infix_upgrade": {"id": 628}}},
          {"id": 5, "name": "Mace", "type": "Weapon", "rarity": "Exotic", "details": {"infix_upgrade": {"id": 630}}},
          {"id": 6, "name": "Old Cape", "type": "Back", "details": {"infix_upgrade": {"id": 628}}}]
_STATS = [{"id": 628, "name": "Giver's"}, {"id": 630, "name": "Giver's"}, {"id": 9, "name": "Marauder"}]


def _slot(item, **more):
    return {"id": item, "count": 1, **more}


def _tab(n, *pieces, name="", active=False):
    return {"tab": n, "name": name, "is_active": active, "equipment": list(pieces)}


class TestTheTool(AccountCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_ALL)
        for name in ("_PUBLIC_LISTS",):
            patcher = patch.dict(getattr(gw2_tools, name), clear=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        ana = _character("Ana", 3, equipment_tabs=[_tab(4, *(_piece(3, s) for s in ("Ring1", "Ring2", "Amulet")), active=True)])
        zojja = _character("Zojja  Two", 900, equipment_tabs=[
            _tab(2, _piece(1, "Helm"), _piece(1, "Coat"), _piece(6, "Backpack"), _piece(2, "WeaponA1", stats={"id": 9})),
            _tab(1, _piece(2, "WeaponA1", stats={"id": 630}), _piece(3, "Ring1"), name="Heals", active=True)])
        zojja["bags"] = [{"id": 1, "size": 20, "inventory": [None, _slot(5), _slot(4), _slot(1, count=2), "junk"]}, None]
        self.answer("/v2/characters", _ok([ana, zojja]))
        self.answer("/v2/account/bank", _ok([None, *[_slot(1)] * 10, _slot(3)]))
        self.answer("/v2/account/inventory", _ok([_slot(2)]))
        self.answer("/v2/items", _ok(_ITEMS))
        self.answer("/v2/itemstats", _ok(_STATS))

    def stats(self, name, flags=None):
        import gw2_store
        row = gw2_store.status("discord-1")
        return self.call(gw2_tools.make_gw2_tools("discord-1", row.permissions)["gw2_stats"][0], flags, name=name)

    def test_every_piece_that_has_it_and_no_other(self):
        flags = _Flags()
        self.assertEqual(self.stats("givers", flags), "\n".join([
            _GIVERS, "Your gear with Giver's stats (a piece in several templates is in each):",
            "- Zojja Two, equipment template 1 “Heals” (worn now), 1 piece: weapons 1 Legendary",
            "- Zojja Two, equipment template 2, 3 pieces: armor 2 Ascended; trinkets 1 of no rarity named",
            "- Zojja Two's bags, 1 piece: Mace (Exotic)",
            "- Bank, 10 pieces: " + ", ".join(["Visor (Ascended)"] * 8) + ", and 2 more"]))
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"] * 3)
        for public in ("/v2/items", "/v2/itemstats"):
            [asked] = self.sent_to(public)
            self.assertNotIn("Authorization", asked.headers)

    def test_none_is_said_and_where_was_searched(self):
        """What Fritz was asked: a list with Marauder in it, and no Viper's."""
        said = self.stats("Viper's stats")
        self.assertEqual(said, "\n".join([
            "Viper's gives Power and Condition Damage most, then Precision and Expertise.",
            "No gear searched has Viper's stats: not in your 2 characters' equipment templates and bags, your bank and "
            "your shared inventory slots. Gear with other stats is not Viper's."]))
        self.assertIn("\n- Ana, equipment template 4 (worn now), 3 pieces: trinkets 3 Ascended\n",
                      self.stats("marauder's") + "\n")

    def test_what_arenanet_doesnt_name(self):
        """A piece it names no item for still has the stats chosen for it;
        one of no stats it names is counted, not taken for none."""
        ana = _character("Ana", 3, equipment_tabs=[_tab(1, _piece(99, "Ring1", stats={"id": 628}), _piece(98, "Ring2"),
                                                        _piece(2, "WeaponA1", stats={"id": 777}), _piece(2, "WeaponA2"),
                                                        _piece(1, "FutureSlot"))])
        # No templates given: what it wears, not what waits in another.
        bo = _character("Bo", 1, equipment=[_piece(1, "Helm"), {**_piece(1, "Coat"), "location": "Armory"}])
        self.answer("/v2/characters", _ok([bo, ana]))
        self.answer("/v2/account/bank", _ok([_slot(97, stats={"id": 628}), _slot(96)]))
        self.assertEqual(self.stats("Giver's"), "\n".join([
            _GIVERS, "Your gear with Giver's stats (a piece in several templates is in each):",
            "- Ana, equipment template 1, 2 pieces: trinkets 1 of no rarity named; other 1 Ascended",
            "- Bo (worn now), 1 piece: armor 1 Ascended", f"- Bank, 1 piece: {gw2_tools.UNNAMED}",
            "ArenaNet doesn't name the stats of 2 other pieces, so I can't tell whether they have them."]))

    def test_stats_listed_with_no_name_are_known_not_to_be_it(self):
        """The gear a character starts in: ArenaNet lists its stats, with a
        blank name."""
        self.answer("/v2/itemstats", _ok([*_STATS, {"id": 112, "name": "", "attributes": []}, "junk", {"name": "No id"}]))
        self.answer("/v2/characters", _ok([_character("Ana", 3, equipment_tabs=[
            _tab(1, _piece(2, "WeaponA1", stats={"id": 112}), _piece(1, "Helm"))])]))
        self.answer("/v2/account/bank", _ok([]))
        self.assertEqual(self.stats("Giver's").split("\n")[2:], ["- Ana, equipment template 1, 1 piece: armor 1 Ascended"])

    def test_the_most_played_first_and_too_many_cut_whole(self):
        self.answer("/v2/characters", _ok([
            _character(f"Character number {i:02d}", i, equipment_tabs=[
                _tab(n, _piece(1, "Helm"), name="A rather long template name") for n in range(1, 9)]) for i in range(20)]))
        said = self.stats("Giver's")
        self.assertLess(said.index("number 19"), said.index("number 18"))
        self.assertGreater(len(said), gw2_tools.MAX_CHARS)
        self.assertLessEqual(len(said), gw2_tools.EVERY_CHARACTER_MAX_CHARS)
        self.assertTrue(said.endswith("cut short."))
        self.assertTrue(all(line.endswith("armor 1 Ascended") for line in said.split("\n")[2:-1]))

    def test_a_name_there_isnt_sends_no_key(self):
        self.answer("/v2/itemstats", _ok([*_STATS, {"id": 5, "name": "Brandnew's", "attributes": [
            {"attribute": "Power", "multiplier": 0.35, "value": 0}]}]))
        said = self.stats("vipr")
        self.assertTrue(said.startswith("Guild Wars 2 has no stats called 'vipr'. The nearest: Viper's. There are: Apostate's, "))
        self.assertIn(", Brandnew's, Bringer's, ", said)
        self.assertEqual(self.keys_sent(), [])
        self.assertTrue(self.stats("brandnew").startswith("Brandnew's gives Power.\nNo gear searched has Brandnew's stats"))
        self.assertNotIn("nearest", self.stats("quite another thing"))
        self.assertEqual(self.stats("Viper's, Marauder's and Giver's"),
                         "One combination at a time: ask for Viper's, then for Marauder and Giver's.")

    def test_arenanets_list_down_is_no_proof_there_is_none(self):
        self.answer("/v2/itemstats", httpx.Response(503, json={}))
        said = self.stats("Brandnew's")
        self.assertTrue(said.startswith("I know no stats called \"Brandnew's\", and ArenaNet couldn't show its list of them "
                                        "just now. There are: Apostate's, "), said[:150])
        self.assertTrue(gw2_tools.says_it_failed(said))

    def test_what_a_key_lacks_or_arenanet_cant_show_is_said(self):
        self.save(permissions=("account", "characters", "inventories"))
        self.answer("/v2/account/bank", httpx.Response(503, json={}))
        plain = [_character("Ana", 3)]
        self.answer("/v2/characters", _ok(plain))
        self.assertEqual(self.stats("Marauder"), "\n".join([
            "Marauder gives Power and Precision most, then Vitality and Ferocity.",
            "No gear searched has Marauder stats: not in your one character's bags and your shared inventory slots. Gear with "
            "other stats is not Marauder.",
            "Not searched: what your characters wear (needs the builds permission).",
            "ArenaNet could not show your bank just now, so it was not searched."]))
        for path in ("/v2/characters", "/v2/account/inventory"):
            self.answer(path, httpx.Response(503, json={}))
        with self.assertRaises(gw2_client.GW2Error):
            self.stats("Marauder")

    def test_offered_with_the_inventories_permission(self):
        made = gw2_tools.make_gw2_tools("discord-1", ("account", "inventories"))
        self.assertEqual(made["gw2_stats"][1], gw2_tools.STATS_LINE)
        self.assertNotIn("gw2_stats", gw2_tools.make_gw2_tools("discord-1", ("account", "characters")))
        self.assertIn("gw2_stats", mister_fritz.TOOL_NOTICES)
        self.assertIn("gw2_stats", mister_fritz.TOOL_ACTS)


def _called(tool, said, **args):
    return [AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": "c1"}]),
            ToolMessage(content=said, name=tool, tool_call_id="c1")]


_NONE = f"{_GIVERS}\nNo gear searched has Giver's stats: not in your bank. Gear with other stats is not Giver's."
_READ = "None of your gear is Giver's, sir."


class TestTheTurn(_ExecutorCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_ALL)

    def turn(self, *scripts, said=_ANY, ran=False, talk=True):
        runs = _Runs(*scripts)
        mister_fritz._AGENT_CACHE.clear()
        flags = mister_fritz._TurnFlags()
        flags.gw2_ran = ran
        before = [HumanMessage(content="Every template, please", id="h0"),
                  AIMessage(content="There they are, sir.", id="a0", additional_kwargs={"gw2": True})] if talk else []
        state = {"messages": [*before, HumanMessage(content=said, id="h1")], "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "create_agent", lambda *a, **k: runs), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(state, config={"metadata": {"user_id": "discord-1", "turn_flags": flags, **_DM}})
        return runs, out["messages"][-1].content, [c.args[0] for c in counted.call_args_list
                                                   if c.args[0].startswith("agent.gw2_")]

    def test_told_what_each_is_and_asked_for_the_tool(self):
        """His four questions: an answer with no tool, with no figure in it
        and one in view, isn't let stand."""
        for said in (_ANY, _MEANT, _THIS, _WHICH):
            with self.subTest(said=said), self.assertLogs(mister_fritz.logger, "WARNING"):
                runs, reply, counted = self.turn(
                    _ends(AIMessage(content="There are none, sir.")),
                    _ends(*_called("gw2_stats", _NONE, name="Giver's"), AIMessage(content=_READ)), said=said)
                self.assertEqual(_rules(runs.given[0]), [mister_fritz.GW2_TOPIC_NOTE.format(
                    parts="gear with a stat combination (gw2_stats)")])
                # What each gives is in the tool's answer: beside the question it is answered from, with no tool.
                self.assertEqual(_notes(runs.given[0]), [])
                self.assertEqual((reply, counted), (_READ, ["agent.gw2_untooled"]))

    _LISTS = "- Ana\n  4 (worn now): trinkets 3 Ascended Marauder"

    def test_an_answer_from_what_names_none_is_asked_again(self):
        """As it was: the list read, and Marauder taken for it. A denial
        too, as that list may be cut."""
        for said, reply in ((_THIS, f"{_MARAUDER} 777 gold."), (_ANY, "None, sir."), (_WHICH, _MARAUDER)):
            with self.subTest(said=said), self.assertLogs(mister_fritz.logger, "WARNING") as logs:
                runs, last, counted = self.turn(
                    _ends(*_called("gw2_account", self._LISTS, what="equipment"), AIMessage(content=reply)),
                    _ends(*_called("gw2_stats", _NONE, name="Giver's"), AIMessage(content=_READ)), said=said, ran=True)
                self.assertEqual(runs.given[1]["messages"][-1],
                                 ("user", mister_fritz.GW2_STATS_UNREAD.format(names="Giver's")))
                self.assertNotIn(reply, [m.content for m in runs.given[1]["messages"][:-1]])
                self.assertEqual((last, counted), (_READ, ["agent.gw2_stats"]))
                self.assertEqual(logs.output, ["WARNING:mister_fritz:1 stat combination(s) asked about, named by no "
                                               "tool; asked once more"])

    def test_so_is_one_made_after_it_was_asked_to_call_a_tool(self):
        flags = mister_fritz._TurnFlags

        def another():
            self.running.gw2_ran = True            # as the tool itself does
            yield from _ends(*_called("gw2_account", self._LISTS, what="equipment"), AIMessage(content=_MARAUDER))

        def kept():
            self.running = flags()
            return self.running
        with patch.object(mister_fritz, "_TurnFlags", kept), self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, last, counted = self.turn(
                _ends(AIMessage(content="There are none, sir.")), another,
                _ends(*_called("gw2_stats", _NONE, name="Giver's"), AIMessage(content=_READ)))
        self.assertEqual((len(runs.given), last, counted), (3, _READ, ["agent.gw2_untooled", "agent.gw2_stats"]))

    def test_one_a_tool_named_stands(self):
        for said, called, reply in (
                ("Do I have any Viper's?", _called("gw2_account", "armor 6 Ascended Viper's", what="equipment"), "Six, sir."),
                (_ANY, _called("gw2_stats", _NONE, name="Giver's"), "Those are Marauder, sir, not Giver's."),
                (_THIS, _called("gw2_stats", _NONE, name="Giver's"), "Those are Marauder, sir, not Giver's."),
                (_ANY, _called("gw2_stats", "ArenaNet isn't answering just now.", name="Giver's"), "I can't tell, sir."),
                ("What gear does Ana wear?", _called("gw2_account", self._LISTS, what="equipment"), "Marauder, not Viper's.")):
            with self.subTest(said=said, reply=reply):
                runs, last, counted = self.turn(_ends(*called, AIMessage(content=reply)), said=said, ran=True)
                self.assertEqual((len(runs.given), last, counted), (1, reply, []))

    def test_another_name_looked_up_is_not_it(self):
        other = _called("gw2_stats", "Viper's gives Power.\nNo gear searched has Viper's stats.", name="Viper's")
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, last, counted = self.turn(_ends(*other, AIMessage(content="Three Giver's trinkets, sir.")),
                                         _ends(*_called("gw2_stats", _NONE, name="Giver's"), AIMessage(content=_READ)), ran=True)
        self.assertEqual((last, counted), (_READ, ["agent.gw2_stats"]))

    def test_what_one_gives_needs_no_tool(self):
        reply = "Power and Condition Damage most, sir, then Precision and Expertise."
        runs, said, counted = self.turn(_ends(AIMessage(content=reply)), said="What does Viper's give?")
        self.assertEqual(_notes(runs.given[0]), gw2_stats.note(["Viper's"]).split("\n"))
        self.assertEqual((said, counted), (reply, []))

    def test_one_like_it_has_them_all(self):
        runs, *_ = self.turn(_ends(AIMessage(content="Trailblazer's, sir.")), said="Is there something like Viper's but with toughness?")
        self.assertEqual(_notes(runs.given[0]), gw2_stats.note().split("\n"))
        # Of theirs too: which are like it, no tool tells him.
        runs, *_ = self.turn(_ends(*_called("gw2_stats", _NONE, name="Trailblazer's"), AIMessage(content="None, sir.")), ran=True,
                             said="Do I have anything like Viper's but with toughness?")
        self.assertEqual((_notes(runs.given[0]), len(_rules(runs.given[0]))), (gw2_stats.note().split("\n"), 1))

    def test_no_names_where_stats_arent_the_talk(self):
        for said, talk in (("How are you today, Fritz?", True), (_ANY, False)):
            runs, *_ = self.turn(_ends(AIMessage(content="Well, sir.")), said=said, talk=talk)
            self.assertNotIn("stat combinations", str(runs.given[0]))
        # Nor where their own gear is asked for with its stats: "a complete
        # list" was taken to be the one in his notes (24 December).
        runs, *_ = self.turn(_ends(*_called("gw2_account", "armor 6 Ascended Viper's", what="equipment"),
                                   AIMessage(content="There, sir.")), ran=True, talk=False,
                             said="A list of all my equipment templates, with the stat distribution?")
        self.assertEqual(_notes(runs.given[0]), [])
        self.assertIn("(gw2_account)", _rules(runs.given[0])[0])


if __name__ == "__main__":
    unittest.main()
