"""gw2_achievements, the tool, and the index's lookups it uses
(plans/21-gw2-achievements.md, A2).

A store of each test's own, ArenaNet behind httpx.MockTransport
(test_gw2_tools.GW2Case), and an achievement index written straight into
fritz.db, with its job stood in for (test_gw2_item_tools.ItemToolsCase).
"""
import json
import sqlite3
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

import gw2_achievements
import gw2_client
import gw2_items
import gw2_store
import gw2_tools

from test_gw2_item_tools import ItemToolsCase  # noqa: E402
from test_gw2_tools import _Flags, _ok  # noqa: E402

_GENERAL, _HOT = "G-GENERAL", "G-HOT"
GROUPS = [(_GENERAL, "General", 1), (_HOT, "Heart of Thorns", 2)]
# (id, name, place, group, achievements)
CATEGORIES = [(1, "Slayer", 1, _GENERAL, [10, 11, 12]), (2, "Collections", 2, _HOT, [20, 99]),
              (3, "Masteries", 3, _HOT, [21, 30, 31]), (4, "Hidden", 4, None, [40])]


def _a(i, name, tiers, flags=("Permanent",), **more):
    return {"id": i, "name": name, "requirement": f"Do {name}.", "description": "", "flags": list(flags),
            "tiers": [{"count": c, "points": p} for c, p in tiers], **more}


ACHIEVEMENTS = [
    _a(10, "Centaur Slayer", [(10, 1), (50, 5), (100, 10)]),
    _a(11, "Destroyer Slayer", [(25, 5), (100, 10)]),
    _a(12, "Daily Harvester", [(1, 10)], flags=("Daily",)),
    _a(20, "Ember Collection", [(5, 10)], bits=[
        {"type": "Item", "id": 800, "text": "Find the ember."}, {"type": "Skin", "id": 700},
        {"type": "Minipet", "id": 600}, {"type": "Text", "text": "Light the torch."}, {"type": "Item", "id": 801}]),
    _a(21, "Ember Collection", [(3, 5)]),
    _a(30, "Repeat Runner", [(1, 2), (5, 3)], flags=("Repeatable",), point_cap=20),
    _a(31, "Gliding", [(3, 5)], requirement="Glide <c=@flavor>far</c>   and wide."),
    _a(40, "Lonely", [(1, 1)]),
]
PROGRESS = [
    {"id": 10, "current": 60, "max": 100, "done": False},
    {"id": 11, "current": 100, "max": 100, "done": True},
    {"id": 12, "current": 1, "max": 1, "done": True},
    {"id": 20, "current": 2, "max": 5, "done": False, "bits": [0, 3]},
    {"id": 30, "current": 2, "max": 5, "done": False, "repeated": 3},
    {"id": 31, "current": 1, "max": 3, "done": False},
    {"id": 5000, "current": 3, "max": 10, "done": False},
]


def index(achievements=ACHIEVEMENTS, categories=CATEGORIES, groups=GROUPS, complete=True):
    with gw2_items._connect() as conn:
        for statement in gw2_achievements._SCHEMA:
            conn.execute(statement)
        for table in ("gw2_achievements", "gw2_achievement_categories", "gw2_achievement_groups"):
            conn.execute(f"DELETE FROM {table}")
        gw2_achievements._keep(conn, achievements)
        conn.executemany("INSERT INTO gw2_achievement_groups (id, name, folded, place) VALUES (?, ?, ?, ?)",
                         [(g, name, gw2_items.fold(name), place) for g, name, place in groups])
        conn.executemany("INSERT INTO gw2_achievement_categories (id, name, folded, place, group_id, achievements) "
                         "VALUES (?, ?, ?, ?, ?, ?)",
                         [(i, name, gw2_items.fold(name), place, group, json.dumps(listed))
                          for i, name, place, group, listed in categories])
        conn.execute("UPDATE gw2_achievements_meta SET build = 1, completed_at = ? WHERE id = 1",
                     (datetime.now(timezone.utc).isoformat() if complete else None,))


class TestLookingUp(ItemToolsCase):
    """The index's lookups: what they find, and that they ask nothing."""

    def setUp(self):
        super().setUp()
        index()

    def test_a_name_exactly_then_by_its_start_then_anywhere(self):
        found = gw2_achievements.search("centaur slayer")
        self.assertEqual(found, [gw2_achievements.Found(10, "Centaur Slayer", "Slayer", True)])
        self.assertEqual([f.id for f in gw2_achievements.search("slayer")], [10, 11])
        self.assertFalse(any(f.exact for f in gw2_achievements.search("slayer")))
        self.assertEqual([f.id for f in gw2_achievements.search("Ember Collections")], [20, 21])
        self.assertTrue(all(f.exact for f in gw2_achievements.search("Ember Collections")))
        self.assertEqual([(f.id, f.category) for f in gw2_achievements.search("ember")], [(20, "Collections"),
                                                                                          (21, "Masteries")])
        self.assertEqual(gw2_achievements.search("  "), [])
        self.assertEqual(gw2_achievements.search("100%"), [])
        self.assertEqual(self.requests, [])

    def test_by_its_start_before_anywhere(self):
        index([*ACHIEVEMENTS, _a(50, "Slayer of Many", [(1, 1)])])
        self.assertEqual([f.id for f in gw2_achievements.search("slayer")], [50, 10, 11])

    def test_within_a_category_or_group(self):
        self.assertEqual([f.id for f in gw2_achievements.search("ember", within=(21, 30))], [21])
        self.assertEqual(gw2_achievements.search("slayer", within=()), [])

    def test_at_most_one_past_the_most(self):
        index([_a(100 + n, f"Gold {n}", [(1, 1)]) for n in range(9)], categories=[])
        self.assertEqual(len(gw2_achievements.search("gold")), gw2_achievements.FOUND_MAX)
        self.assertEqual(len(gw2_achievements.search("gold", limit=50)), gw2_achievements.FOUND_MAX + 1)
        self.assertEqual(gw2_achievements.search("gold 1")[0].category, "")

    def test_a_category_or_a_group(self):
        place = gw2_achievements.places("heart of thorns")
        self.assertEqual(place, [gw2_achievements.Place(
            "group", "Heart of Thorns", (20, 99, 21, 30, 31),
            (("Collections", (20, 99)), ("Masteries", (21, 30, 31))), exact=True)])
        self.assertEqual(gw2_achievements.places("slayers"), [gw2_achievements.Place(
            "category", "Slayer", (10, 11, 12), group="General", exact=True)])
        # Groups first, then the shortest names.
        self.assertEqual([p.name for p in gw2_achievements.places("e")],
                         ["General", "Heart of Thorns", "Hidden", "Slayer", "Masteries"])
        self.assertEqual([p.name for p in gw2_achievements.places("e", 50)][-1], "Collections")
        self.assertEqual(gw2_achievements.places("hidden")[0].group, "")
        self.assertEqual(gw2_achievements.places(""), [])
        # By its words, where the whole of it finds none; named so but for the marks, exact.
        for said, exact in (("thorns of the heart", False), ("heart-of-thorns", True), ("thorns zzz", None)):
            self.assertEqual([(p.name, p.exact) for p in gw2_achievements.places(said)][:1],
                             [] if exact is None else [("Heart of Thorns", exact)], said)

    def test_a_group_first_of_two_matched_as_well(self):
        index(groups=[*GROUPS, ("G-SLAYER", "Slayer", 3)])
        self.assertEqual([p.kind for p in gw2_achievements.places("slayer")], ["group", "category"])

    def test_entries_and_categories(self):
        self.assertEqual(set(gw2_achievements.entries([10, 99, 10, True])), {10})
        self.assertEqual(gw2_achievements.entries(["10", None, 10.5]), {})
        self.assertEqual(gw2_achievements.entries([10])[10]["name"], "Centaur Slayer")
        self.assertEqual(gw2_achievements.categories_of([10, 21, 99, 7]), {10: "Slayer", 21: "Masteries",
                                                                           99: "Collections"})

    def test_one_in_two_categories_is_said_with_the_first(self):
        index(categories=[*CATEGORIES, (5, "Also Here", 5, _HOT, [10, 21])])
        self.assertEqual(gw2_achievements.categories_of([10, 21]), {10: "Slayer", 21: "Masteries"})
        self.assertEqual(gw2_achievements.search("centaur slayer")[0].category, "Slayer")

    def test_nothing_before_the_index_was_once_complete(self):
        index(complete=False)
        self.assertEqual(gw2_achievements.search("centaur slayer"), [])
        self.assertEqual(gw2_achievements.places("slayer"), [])
        self.assertEqual(gw2_achievements.entries([10]), {})

    def test_nothing_without_an_index(self):
        with gw2_items._connect() as conn:
            conn.execute("DROP TABLE gw2_achievements")
        self.assertEqual(gw2_achievements.search("centaur slayer"), [])
        self.assertEqual(gw2_achievements.places("slayer"), [])
        self.assertEqual(gw2_achievements.entries([10]), {})
        self.assertEqual(gw2_achievements.categories_of([10]), {})


class AchievementToolCase(ItemToolsCase):

    def setUp(self):
        super().setUp()
        index()
        self.save(permissions=("account", "progression", "inventories"))
        self.answer("/v2/account/achievements", _ok(PROGRESS))
        self.answer("/v2/account", _ok({"id": "x", "name": "Someone.1234", "daily_ap": 100, "monthly_ap": 20}))
        self.answer("/v2/items", _ok([{"id": 801, "name": "Ember Core"}]))
        self.answer("/v2/skins", _ok([{"id": 700, "name": "Sun Skin"}]))
        self.answer("/v2/minis", _ok([{"id": 600, "name": "Mini Sun"}]))

    def ask(self, flags=None, **args) -> str:
        return self.call(self.tool("gw2_achievements"), flags, **args)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


class TestOne(AchievementToolCase):

    def test_its_progress(self):
        flags = _Flags()
        said = self.ask(flags, name="centaur slayer")
        self.assertEqual(said.splitlines(), ["Centaur Slayer (Slayer)", "It asks: Do Centaur Slayer.",
                                             "Progress: 60 of 100; tier 2 of 3 reached, 6 of 16 points."])
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.achievements_kicked, [True])
        self.assertEqual(self.paths(), ["/v2/account/achievements"])
        self.assertNotIn("ids", self.requests[0].url.params)
        self.assertEqual(len(self.keys_sent()), 1)

    def test_a_tier_s_count_reached_is_that_tier_reached(self):
        # More than it asks is all of it.
        for current, line in ((50, "Progress: 50 of 100; tier 2 of 3 reached, 6 of 16 points."),
                              (140, "Progress: 100 of 100; tier 3 of 3 reached, 16 of 16 points.")):
            self.answer("/v2/account/achievements", _ok([{"id": 10, "current": current, "max": 100}]))
            self.assertEqual(self.ask(name="centaur slayer").splitlines()[-1], line)

    def test_a_collection_s_steps_still_to_do(self):
        said = self.ask(name="Ember Collection", category="collections").splitlines()
        self.assertEqual(said[2:], ["Progress: 2 of 5; tier 0 of 1 reached, 0 of 10 points.", "Steps done: 2 of 5.",
                                    "Still to do: Sun Skin; Mini Sun; Ember Core."])
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], "801")
        self.assertNotIn("Authorization", self.sent_to("/v2/skins")[0].headers)

    def test_a_step_with_no_name_is_said_by_its_words_or_counted(self):
        self.answer("/v2/skins", httpx.Response(503, json={"text": "busy"}))
        self.answer("/v2/items", _ok([{"id": 800, "name": "Ember Shard"}, {"id": 801, "name": "Ember Core"}]))
        self.answer("/v2/account/achievements", _ok([{"id": 20, "current": 0, "max": 5}]))
        said = self.ask(name="Ember Collection", category="collections").splitlines()
        self.assertEqual(said[-1], "Still to do: Ember Shard: Find the ember; Mini Sun; Light the torch; Ember Core; "
                                   "and 1 more.")

    def test_steps_it_can_name_none_of(self):
        for path in ("/v2/items", "/v2/skins", "/v2/minis"):
            self.answer(path, httpx.Response(503, json={"text": "busy"}))
        self.answer("/v2/account/achievements", _ok([{"id": 20, "current": 4, "max": 5, "bits": [0, 1, 3, 4]}]))
        said = self.ask(name="Ember Collection", category="collections").splitlines()
        self.assertEqual(said[-2:], ["Steps done: 4 of 5.", "Still to do: 1 step, which ArenaNet doesn't name just now."])

    def test_at_most_so_many_steps_named(self):
        bits = [{"type": "Text", "text": f"Step {n}."} for n in range(gw2_tools.STEPS_LISTED + 3)]
        index([*ACHIEVEMENTS[:3], {**ACHIEVEMENTS[3], "bits": bits}, *ACHIEVEMENTS[4:]])
        said = self.ask(name="Ember Collection", category="collections").splitlines()
        # Steps 0 and 3 are done.
        self.assertEqual(said[-1], "Still to do: " + "; ".join(f"Step {n}" for n in (1, 2, *range(4, 12)))
                         + "; and 1 more.")

    def test_done(self):
        self.assertIn("Done: all 15 points.", self.ask(name="Destroyer Slayer"))
        # A collection done: ArenaNet hides its steps, and none is said.
        self.answer("/v2/account/achievements", _ok([{"id": 20, "done": True}]))
        said = self.ask(name="Ember Collection", category="Collections")
        self.assertEqual(said.splitlines()[2:], ["Done: all 10 points."])

    def test_not_started(self):
        said = self.ask(name="lonely").splitlines()
        self.assertEqual(said, ["Lonely (Hidden)", "It asks: Do Lonely.", "Not started: 0 of 1, 1 point."])
        index([*ACHIEVEMENTS, _a(41, "No Tiers", [])], categories=[])
        self.assertEqual(self.ask(name="no tiers").splitlines()[-1], "Not started.")

    def test_a_repeatable_one(self):
        said = self.ask(name="repeat runner").splitlines()
        self.assertEqual(said[2:], ["Progress: 2 of 5; tier 1 of 2 reached, 17 of 20 points.",
                                    "It repeats: finished 3 times so far."])
        self.answer("/v2/account/achievements", _ok([{"id": 30, "current": 1, "max": 5, "repeated": 9}]))
        self.assertIn("20 of 20 points", self.ask(name="repeat runner"))
        # Done once, it is still under way: its first finish counts, the rest is this round.
        self.answer("/v2/account/achievements", _ok([{"id": 30, "current": 1, "max": 5, "done": True}]))
        self.assertEqual(self.ask(name="repeat runner").splitlines()[2:],
                         ["Progress: 1 of 5; tier 1 of 2 reached, 5 of 20 points.", "It repeats."])

    def test_its_words_without_markup_on_one_line(self):
        self.assertIn("It asks: Glide far and wide.", self.ask(name="Gliding"))
        long = _a(31, "Gliding", [(3, 5)], requirement="word " * 100)
        index([*ACHIEVEMENTS[:6], long, ACHIEVEMENTS[7]])
        line = self.ask(name="Gliding").splitlines()[1]
        self.assertTrue(line.endswith("word…"))
        self.assertLessEqual(len(line), len("It asks: ") + gw2_tools.WORDS_MAX + 1)

    def test_the_description_when_it_has_no_requirement(self):
        index([*ACHIEVEMENTS[:7], {**ACHIEVEMENTS[7], "requirement": "", "description": "<c=@flavor>Alone.</c>"}])
        self.assertIn("It asks: Alone.", self.ask(name="lonely"))

    def test_one_matched_in_part_alone_is_answered(self):
        self.assertTrue(self.ask(name="glid").startswith("Gliding (Masteries)"))


class TestWhichOne(AchievementToolCase):
    """A name it can't settle on sends no key."""

    def test_by_its_words(self):
        # One of them: it. Its words in a group's or category's name too.
        self.assertEqual(self.ask(name="slayer of centaurs").splitlines()[0], "Centaur Slayer (Slayer)")
        self.assertEqual([f.id for f in gw2_achievements.search("slayer of centaurs", within=(20,))], [])
        self.assertEqual(self.ask(name="collection, ember", category="collections").splitlines()[0],
                         self.ask(name="Ember Collection", category="collections").splitlines()[0])

    def test_none_by_that_name(self):
        self.assertEqual(self.ask(name="zzz"), "I know of no Guild Wars 2 achievement called 'zzz'.")
        self.assertEqual(self.ask(name="lonely", category="slayer"),
                         "I know of no Guild Wars 2 achievement called 'lonely' in Slayer.")
        self.assertEqual(self.requests, [])

    def test_several_by_the_whole_name_are_each_answered(self):
        """No more words could tell two of one name apart."""
        said = self.ask(name="ember collection").splitlines()
        self.assertEqual(said[0], "Ember Collection (Collections)")
        self.assertEqual(said[5:], ["", "Ember Collection (Masteries)", "It asks: Do Ember Collection.",
                                    "Not started: 0 of 3, 5 points."])
        self.assertEqual(self.paths()[0], "/v2/account/achievements")
        self.assertEqual(len(self.keys_sent()), 1)

    def test_at_most_so_many_of_one_name(self):
        twins = [(5 + n, f"Twins {n}", 5 + n, None, [300 + n]) for n in range(gw2_tools.EXACT_SHOWN + 1)]
        index([*ACHIEVEMENTS, *(_a(300 + n, "Twin", [(1, 1)]) for n in range(gw2_tools.EXACT_SHOWN + 1))],
              categories=[*CATEGORIES, *twins])
        said = self.ask(name="twin").splitlines()
        self.assertEqual([line for line in said if line.startswith("Twin (")],
                         [f"Twin (Twins {n})" for n in range(gw2_tools.EXACT_SHOWN)])
        self.assertEqual(said[-1], "More are called 'twin' as well.")
        index([*ACHIEVEMENTS, *(_a(300 + n, "Twin", [(1, 1)]) for n in range(gw2_tools.EXACT_SHOWN))],
              categories=[*CATEGORIES, *twins])
        self.assertNotIn("More are called", self.ask(name="twin"))

    def test_a_name_as_typed_before_its_singular(self):
        index([*ACHIEVEMENTS, _a(70, "Explorer", [(1, 1)]), _a(71, "Explorers", [(1, 1)])])
        for asked, named in (("explorers", "Explorers"), ("Explorer", "Explorer")):
            said = self.ask(name=asked)
            self.assertEqual((said.splitlines()[0], said.count("\n\n")), (named, 0))
        index(groups=[*GROUPS, ("G-FEST", "Festival", 3)], categories=[*CATEGORIES, (5, "Festivals", 5, None, [])])
        self.assertEqual([(p.name, p.exact) for p in gw2_achievements.places("festivals")],
                         [("Festivals", True), ("Festival", False)])
        self.assertTrue(self.ask(category="festivals").startswith("Festivals:"))

    def test_several_in_part(self):
        self.assertEqual(self.ask(name="slayer"),
                         "No Guild Wars 2 achievement is called 'slayer'. The closest: Centaur Slayer (Slayer); "
                         "Destroyer Slayer (Slayer). Ask which they mean.")
        index([_a(100 + n, f"Gold {n}", [(1, 1)]) for n in range(9)], categories=[])
        self.assertTrue(self.ask(name="gold").endswith("Gold 3; Gold 4; and more. Ask which they mean."))
        index([_a(100 + n, f"Gold {n}", [(1, 1)]) for n in range(gw2_achievements.FOUND_MAX)], categories=[])
        self.assertTrue(self.ask(name="gold").endswith("Gold 3; Gold 4. Ask which they mean."))
        self.assertEqual(self.requests, [])

    def test_a_place_none_or_several(self):
        self.assertEqual(self.ask(category="zzz"),
                         "I know of no Guild Wars 2 achievement category or group called 'zzz'.")
        self.assertEqual(self.ask(category="e"),
                         "No Guild Wars 2 achievement category or group is called 'e'. The closest: General (a "
                         "group); Heart of Thorns (a group); Hidden; Slayer (General); Masteries (Heart of Thorns); "
                         "and more. Ask which they mean.")
        self.assertEqual(self.requests, [])
        # Two of one name are each answered.
        index(categories=[*CATEGORIES, (5, "Slayer", 5, _HOT, [])])
        self.assertEqual(self.ask(category="slayer").splitlines()[-2:],
                         ["", "Slayer (Heart of Thorns): 0 of 0 achievements done, 0 more started; 0 of 0 points."])
        # A name is looked for in each.
        index(categories=[*CATEGORIES, (5, "Slayer", 5, _HOT, [21])])
        self.assertTrue(self.ask(name="ember collection", category="slayer").startswith("Ember Collection (Slayer)\n"))

    def test_while_the_index_is_being_made(self):
        index(complete=False)
        self.assertEqual(self.ask(name="centaur slayer"), gw2_tools.ACHIEVEMENTS_BUILDING)
        self.assertEqual(self.ask(), gw2_tools.ACHIEVEMENTS_BUILDING)
        self.assertEqual(self.achievements_kicked, [True, True])
        self.assertEqual(self.requests, [])

    def test_an_index_it_cannot_read(self):
        with patch.object(gw2_achievements, "ready", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("gw2_tools", "WARNING") as logged:
            self.assertEqual(self.ask(), gw2_tools.ACHIEVEMENTS_UNREAD)
        self.assertEqual(logged.output, ["WARNING:gw2_tools:gw2: the achievement index could not be read "
                                         "(OperationalError)"])
        with patch.object(gw2_achievements, "entries", return_value={}):
            self.assertEqual(self.ask(name="lonely"), gw2_tools.ACHIEVEMENTS_UNREAD)
        self.assertEqual(self.requests, [])

    def test_an_index_it_cannot_read_once_arenanet_answered(self):
        with patch.object(gw2_achievements, "entries", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("gw2_tools", "WARNING") as logged:
            self.assertEqual(self.ask(), gw2_tools.ACHIEVEMENTS_UNREAD)
        self.assertEqual(logged.output, ["WARNING:gw2_tools:gw2: the achievement index could not be read "
                                         "(OperationalError)"])
        self.assertEqual(self.paths(), ["/v2/account/achievements"])

    def test_a_job_that_does_not_start_costs_the_answer_nothing(self):
        with patch.object(gw2_achievements, "kick", side_effect=RuntimeError("can't start new thread")), \
                self.assertLogs("gw2_tools", "WARNING"):
            self.assertTrue(self.ask(name="lonely").startswith("Lonely"))


class TestAPlace(AchievementToolCase):

    def test_a_category(self):
        said = self.ask(category="slayer").splitlines()
        self.assertEqual(said, ["Slayer (General): 2 of 3 achievements done, 1 more started; 31 of 41 points.",
                                "Nearest to done in it:", "- Centaur Slayer: 60 of 100"])
        self.assertEqual(self.paths(), ["/v2/account/achievements"])

    def test_a_group(self):
        said = self.ask(category="Heart of Thorns").splitlines()
        self.assertEqual(said, [
            "Heart of Thorns: 0 of 4 achievements done, 3 more started; 17 of 40 points.",
            "- Collections: 0 of 1 done", "- Masteries: 0 of 3 done",
            "Nearest to done in it:", "- Ember Collection (Collections): 2 of 5", "- Gliding (Masteries): 1 of 3",
            "1 achievement it lists is not in ArenaNet's data, so not counted."])

    def test_many_categories_in_a_group(self):
        many = [(100 + n, f"Part {n}", 10 + n, _HOT, []) for n in range(gw2_tools.PARTS_LISTED + 2)]
        index(categories=[*CATEGORIES, *many])
        said = self.ask(category="Heart of Thorns").splitlines()
        self.assertIn("- …and 4 more categories", said)
        # Its first 25 each on a line: Collections, Masteries and Parts 0 to 22.
        self.assertIn("- Part 22: 0 of 0 done", said)
        self.assertNotIn("- Part 23: 0 of 0 done", said)
        index(categories=[*CATEGORIES, *many[:-3]])
        self.assertIn("- …and 1 more category", self.ask(category="Heart of Thorns").splitlines())

    def test_nothing_started_in_it(self):
        self.answer("/v2/account/achievements", _ok([{"id": 40, "current": 0, "max": 1}]))
        self.assertEqual(self.ask(category="hidden"), "Hidden: 0 of 1 achievement done, 0 more started; 0 of 1 point.")

    def test_a_name_within_it(self):
        self.assertTrue(self.ask(name="ember", category="masteries").startswith("Ember Collection (Masteries)"))

    def test_its_own_categories_named_though_another_lists_them_first(self):
        index(categories=[(5, "Also Here", 0, _GENERAL, [31]), *CATEGORIES])
        self.assertIn("- Gliding (Masteries): 1 of 3", self.ask(category="heart of thorns").splitlines())
        self.assertTrue(self.ask(name="gliding", category="heart of thorns").startswith("Gliding (Masteries)\n"))
        self.assertTrue(self.ask(name="gliding", category="also here").startswith("Gliding (Also Here)\n"))
        self.assertTrue(self.ask(name="gliding").startswith("Gliding (Also Here)\n"))
        # Of two of the group's own, the first.
        index(categories=[*CATEGORIES, (5, "Masteries Too", 9, _HOT, [31])])
        self.assertIn("- Gliding (Masteries): 1 of 3", self.ask(category="heart of thorns").splitlines())
        self.assertTrue(self.ask(name="gliding", category="heart of thorns").startswith("Gliding (Masteries)\n"))


class TestTheNearest(AchievementToolCase):

    def test_closest_first(self):
        said = self.ask(nearest=True).splitlines()
        self.assertEqual(said, [
            "Nearest to done (started and not done; dailies, weeklies and repeatables left out):",
            "- Centaur Slayer (Slayer): 60 of 100", "- Ember Collection (Collections): 2 of 5",
            "- Gliding (Masteries): 1 of 3",
            "1 achievement on your account is not in ArenaNet's data (the API doesn't name it), so not listed here."])

    def test_ties_by_fewest_to_go_and_at_most_so_many(self):
        many = [_a(200 + n, f"Even {n:02}", [(2 * (n + 1), 1)]) for n in range(gw2_tools.NEAREST_SHOWN + 2)]
        index([*ACHIEVEMENTS, *many])
        self.answer("/v2/account/achievements", _ok([{"id": 200 + n, "current": n + 1} for n in range(len(many))]))
        said = self.ask(nearest=True).splitlines()[1:]
        self.assertEqual(said, [f"- Even {n:02}: {n + 1} of {2 * (n + 1)}" for n in range(gw2_tools.NEAREST_SHOWN)])

    def test_what_is_left_out(self):
        index([*ACHIEVEMENTS, _a(60, "Weekly", [(5, 1)], flags=("Weekly",)), _a(61, "Monthly", [(5, 1)],
                                                                             flags=("Monthly",)),
               _a(62, "Untiered", [])])
        self.answer("/v2/account/achievements", _ok([
            {"id": 60, "current": 4}, {"id": 61, "current": 4}, {"id": 62, "current": 4},
            {"id": 30, "current": 4, "max": 5}, {"id": 11, "current": 99, "done": True},
            {"id": 10, "current": 0, "max": 100}, {"id": 31, "current": 3, "max": 3},
            {"id": 5000, "current": 1, "done": True}]))
        self.assertEqual(self.ask(nearest=True), "You have no achievement started and not yet done, leaving out "
                                                 "dailies, weeklies and repeatables.")

    def test_what_the_game_never_counts_as_nearly_done(self):
        index([*ACHIEVEMENTS, _a(63, "Odd One", [(100, 1)], flags=("Permanent", "IgnoreNearlyComplete"))])
        self.answer("/v2/account/achievements", _ok([{"id": 63, "current": 99, "max": 100}]))
        self.assertTrue(self.ask(nearest=True).startswith("You have no achievement started"))

    def test_the_account_s_max_before_the_last_tier(self):
        self.answer("/v2/account/achievements", _ok([{"id": 10, "current": 60, "max": 80}]))
        self.assertIn("- Centaur Slayer (Slayer): 60 of 80", self.ask(nearest=True))


class TestThePoints(AchievementToolCase):

    def test_in_all_with_the_warning(self):
        said = self.ask().splitlines()
        self.assertEqual(said, [
            f"Achievement points: 158, {gw2_tools.POINTS_WARNING}.", "- From achievements: 38",
            "- From dailies and monthlies: 120", "Achievements done: 2; started and not yet done: 5.",
            "1 achievement on your account is not in ArenaNet's data (the API doesn't name it), so their points "
            "aren't counted."])
        self.assertEqual(self.paths(), ["/v2/account/achievements", "/v2/account"])
        self.assertEqual(len(self.keys_sent()), 2)

    def test_started_means_some_progress(self):
        self.answer("/v2/account/achievements", _ok([{"id": 10, "current": 0}, {"id": 11, "current": 3}]))
        self.assertIn("Achievements done: 0; started and not yet done: 1.", self.ask())

    def test_without_dailies_when_arenanet_can_t_say(self):
        self.answer("/v2/account", httpx.Response(503, json={"text": "busy"}))
        said = self.ask().splitlines()
        self.assertEqual(said[:2], [f"Achievement points: 38, {gw2_tools.POINTS_WARNING}.",
                                    "- From achievements: 38"])
        self.assertIn("ArenaNet couldn't show the points from dailies and monthlies just now, so they aren't "
                      "counted.", said)
        self.answer("/v2/account", _ok({"id": "x"}))
        self.assertTrue(self.ask().startswith("Achievement points: 38,"))

    def test_the_cap_and_repeats(self):
        # `repeated` counts every time it was finished, the first too; a round
        # whose last tier is reached is one of them.
        for entry, earned in (({"id": 30, "repeated": 2, "current": 3}, 12),
                              ({"id": 30, "repeated": 2, "current": 5}, 10),
                              ({"id": 30, "repeated": 1, "current": 0, "done": True}, 5),
                              ({"id": 30, "repeated": 9}, 20),
                              ({"id": 10, "done": True}, 16),
                              ({"id": 10, "current": 9}, 0),
                              ({"id": 10, "current": 10}, 1),
                              ({"id": 10, "current": -4}, 0),
                              ({"id": 12, "done": True}, 0)):
            with self.subTest(entry=entry):
                self.answer("/v2/account/achievements", _ok([entry]))
                self.assertIn(f"- From achievements: {earned}\n", self.ask())

    def test_a_cap_of_none_is_no_cap(self):
        index([*ACHIEVEMENTS[:5], {**ACHIEVEMENTS[5], "point_cap": -1}, *ACHIEVEMENTS[6:]])
        self.answer("/v2/account/achievements", _ok([{"id": 30, "repeated": 9}]))
        self.assertIn("- From achievements: 45\n", self.ask())

    def test_an_answer_it_can_make_nothing_of(self):
        self.answer("/v2/account/achievements", _ok({"text": "odd"}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask()


class TestWhoIsOffered(AchievementToolCase):

    def test_only_with_the_progression_permission(self):
        self.assertIn("gw2_achievements", gw2_tools.make_gw2_tools("discord-1", ("account", "progression")))
        self.assertNotIn("gw2_achievements", gw2_tools.make_gw2_tools("discord-1", ("account", "inventories")))
        made = gw2_tools.make_gw2_tools("discord-1", ("account", "progression"))
        self.assertEqual(made["gw2_achievements"][1], gw2_tools.ACHIEVEMENTS_LINE)

    def test_its_schema_takes_no_key_token_or_user(self):
        self.assertEqual(set(self.tool("gw2_achievements").args), {"name", "category", "nearest"})

    def test_a_key_that_lost_the_permission(self):
        tool = self.tool("gw2_achievements")
        self.save(permissions=("account", "inventories"))
        said = self.call(tool, name="lonely")
        self.assertIn("progression", said)
        self.assertEqual(self.requests, [])

    def test_no_key(self):
        tool = self.tool("gw2_achievements")
        gw2_store.forget("discord-1")
        self.assertEqual(self.call(tool), gw2_tools.NO_KEY)
        self.assertEqual(self.requests, [])
