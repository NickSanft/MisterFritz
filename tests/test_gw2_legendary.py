"""gw2_legendary and the gw2_legendary tool: plans/16-gw2-legendary-planner.md,
L2. A small recipe file of our own (gw2_forge.parse, so it keeps the file's
rules): first the tree and the netting alone, then the tool, with ArenaNet
behind httpx.MockTransport (test_gw2_item_tools.ItemToolsCase).
"""
import copy
import datetime
import logging
import unittest
from unittest.mock import patch

import httpx

import gw2_client
import gw2_forge
import gw2_legendary
import gw2_store
import gw2_tools
import mister_fritz

from test_gw2_item_tools import ItemToolsCase  # noqa: E402
from test_gw2_tools import _Flags, _ok  # noqa: E402


def _item(i, count):
    return {"type": "Item", "id": i, "count": count}


def _money(i, count):
    return {"type": "Currency", "id": i, "count": count}


# Sunblade (1), from its precursor (2, a crafting recipe to learn), two
# gifts (3 bought, 4 from the forge) and 100 Ore (10, stored). The gift
# bought takes currencies, Legendary Insight's old item (77302), 10 clovers
# (11: stored, but walked, a random forge result) and Philosopher's Stones
# (16: ten a go), which the other gift wants too. Banner (30) needs emblems
# two vendors trade for each other. 5 and 31 couldn't be placed; 6 and 7
# share a name.
PLAN = {
    "about": {"retrieved": "2026-12-12"},
    "expand": [11],
    "targets": [1, 5, 6, 7, 30, 31],
    "unreached": {"5": "no recipe, vendor or container the walk could read",
                  "31": "no recipe, vendor or container the walk could read"},
    "items": {"1": "Sunblade", "2": "Dawnblade", "3": "Gift of Sun", "4": "Gift of Mastery", "5": "Unplaced",
              "6": "Twinblade", "7": "Twinblade", "10": "Ore", "11": "Clover", "12": "Coin of the Realm",
              "13": "Spirit of Dawn", "14": "Gift of Battle", "15": "Bloodstone", "16": "Philosopher's Stone",
              "20": "Emblem of the Avenger", "21": "Emblem of the Conqueror", "30": "Banner",
              "31": "Sunblade Reborn", "77302": "Legendary Insight"},
    "stored": [10, 11, 12],
    "currencies": {"1": "Coin", "23": "Spirit Shard", "70": "Legendary Insight"},
    "recipes": [
        {"output": 1, "source": "forge", "count": 1, "route": True,
         "ingredients": [_item(2, 1), _item(3, 1), _item(4, 1), _item(10, 100)]},
        {"output": 2, "source": "craft", "count": 1, "route": True, "recipe_id": 9001,
         "disciplines": ["Weaponsmith"], "rating": 500, "flags": ["LearnedFromItem"],
         "ingredients": [_item(10, 50), _item(13, 1)]},
        {"output": 3, "source": "vendor", "count": 1, "route": True,
         "ingredients": [_money(23, 100), _money(1, 50000), _item(11, 10), _item(77302, 5), _item(16, 5)]},
        {"output": 4, "source": "forge", "count": 1, "route": True,
         "ingredients": [_item(10, 250), _item(14, 1), _item(15, 1), _item(16, 5)]},
        {"output": 11, "source": "forge", "count": 0.31, "guaranteed": False, "route": True,
         "ingredients": [_item(12, 1), _item(10, 1)]},
        {"output": 15, "source": "vendor", "count": 1, "route": True, "ingredients": [_money(23, 200)]},
        {"output": 16, "source": "vendor", "count": 10, "route": True, "ingredients": [_money(23, 1)]},
        {"output": 6, "source": "forge", "count": 1, "route": True, "ingredients": [_item(10, 1)]},
        {"output": 7, "source": "forge", "count": 1, "route": True, "ingredients": [_item(10, 2)]},
        {"output": 20, "source": "vendor", "count": 5, "route": True, "ingredients": [_item(21, 1)]},
        {"output": 21, "source": "vendor", "count": 1, "route": True, "ingredients": [_item(20, 100)]},
        {"output": 30, "source": "forge", "count": 1, "route": True, "ingredients": [_item(20, 10)]},
    ],
}
FORGE = gw2_forge.parse(copy.deepcopy(PLAN))
IT = "Item"
CU = "Currency"
SOURCE = ("From my recipe data of 12 December 2026: the Guild Wars 2 Wiki's contributors (GFDL 1.3) and "
          "ArenaNet.")


def _changed(change):
    data = copy.deepcopy(PLAN)
    change(data)
    return gw2_forge.parse(data)


class TestFindingALegendary(unittest.TestCase):

    def test_by_its_whole_name_before_part_of_one(self):
        self.assertEqual(gw2_legendary.match(FORGE, "  SUNBLADE "), [1])
        self.assertEqual(gw2_legendary.match(FORGE, "reborn"), [31])
        self.assertEqual(gw2_legendary.match(FORGE, "sun blade"), [1, 31])     # every word inside a name
        self.assertEqual(gw2_legendary.match(FORGE, "blade"), [1, 31, 6, 7])  # by name, then id
        self.assertEqual(gw2_legendary.match(FORGE, "blade moon"), [])

    def test_only_the_files_targets(self):
        self.assertEqual(gw2_legendary.match(FORGE, "Dawnblade"), [])
        self.assertEqual(gw2_legendary.match(FORGE, "ore"), [])

    def test_nothing_for_nothing(self):
        for asked in ("", "   ", "!!", "'"):
            self.assertEqual(gw2_legendary.match(FORGE, asked), [], asked)

    def test_names_fold_case_accents_and_apostrophes(self):
        self.assertEqual(gw2_legendary.fold("Aurene’s  Insight"), "aurenes insight")
        self.assertEqual(gw2_legendary.fold("Aurene's"), "aurenes")
        self.assertEqual(gw2_legendary.fold("Eikasia, Mists-Grasper"), "eikasia mists grasper")
        self.assertEqual(gw2_legendary.fold("Éclair"), "eclair")


class TestTheTree(unittest.TestCase):

    def test_each_item_before_what_it_needs(self):
        tree = gw2_legendary.tree(FORGE, 1)
        self.assertEqual(tree.order, ((IT, 1), (IT, 2), (IT, 3), (IT, 4), (IT, 13), (CU, 1), (IT, 11), (CU, 70), (IT, 14),
                                      (IT, 15), (IT, 16), (IT, 12), (IT, 10), (CU, 23)))
        self.assertEqual(tree.root, (IT, 1))
        self.assertEqual(set(tree.recipes), {(IT, 1), (IT, 2), (IT, 3), (IT, 4), (IT, 11), (IT, 15), (IT, 16)})
        self.assertEqual(tree.cut, frozenset())

    def test_legendary_insight_s_old_item_is_its_currency(self):
        self.assertEqual(dict(gw2_legendary.tree(FORGE, 1).needs[(IT, 3)]),
                         {(CU, 23): 100, (CU, 1): 50000, (IT, 11): 10, (CU, 70): 5, (IT, 16): 5})
        self.assertEqual(gw2_legendary.key_of("Item", 98327), (CU, 70))
        self.assertEqual(gw2_legendary.key_of("Item", 10), (IT, 10))
        self.assertEqual(gw2_legendary.key_of("Currency", 77302), (CU, 77302))

    def test_two_ingredients_that_become_one_are_summed(self):
        forge = _changed(lambda d: d["recipes"][2]["ingredients"].append(_money(70, 2)))
        self.assertEqual(dict(gw2_legendary.tree(forge, 1).needs[(IT, 3)])[(CU, 70)], 7)

    def test_a_loop_is_cut_where_it_comes_back(self):
        """Banner needs the Avenger's emblem, which the Conqueror's buys,
        which the Avenger's buys: the Avenger's is the one to get."""
        tree = gw2_legendary.tree(FORGE, 30)
        self.assertEqual(tree.order, ((IT, 30), (IT, 20)))
        self.assertEqual(tree.cut, frozenset({(IT, 20)}))
        self.assertEqual(set(tree.recipes), {(IT, 30)})
        self.assertEqual(gw2_legendary.net(tree, {}).wanted, {(IT, 30): 1, (IT, 20): 10})

    def test_a_loop_through_the_target_leaves_it_a_leaf(self):
        forge = _changed(lambda d: d["recipes"][4]["ingredients"].append(_item(1, 1)))
        tree = gw2_legendary.tree(forge, 1)
        self.assertEqual((tree.order, dict(tree.recipes), tree.cut), (((IT, 1),), {}, frozenset({(IT, 1)})))

    def test_past_its_depth_an_item_is_a_leaf(self):
        with patch.object(gw2_legendary, "DEPTH_MAX", 1):
            tree = gw2_legendary.tree(FORGE, 1)
        self.assertEqual(set(tree.recipes), {(IT, 1)})
        self.assertEqual(tree.order, ((IT, 1), (IT, 2), (IT, 3), (IT, 4), (IT, 10)))
        with patch.object(gw2_legendary, "DEPTH_MAX", 2):
            self.assertEqual(set(gw2_legendary.tree(FORGE, 1).recipes), {(IT, 1), (IT, 2), (IT, 3), (IT, 4)})

    def test_a_stored_material_is_a_leaf_unless_walked(self):
        forge = _changed(lambda d: d.update(expand=[]))
        self.assertNotIn((IT, 11), gw2_legendary.tree(forge, 1).recipes)
        self.assertIn((IT, 11), gw2_legendary.tree(FORGE, 1).recipes)


class TestNetting(unittest.TestCase):

    def setUp(self):
        self.tree = gw2_legendary.tree(FORGE, 1)

    def test_from_nothing(self):
        plan = gw2_legendary.net(self.tree, {})
        self.assertEqual(plan.goes, {(IT, 1): 1, (IT, 2): 1, (IT, 3): 1, (IT, 4): 1, (IT, 11): 33, (IT, 15): 1,
                                     (IT, 16): 1})
        self.assertEqual({k: plan.left(k) for k in self.tree.order if k not in self.tree.recipes},
                         {(IT, 13): 1, (CU, 1): 50000, (CU, 70): 5, (IT, 14): 1, (IT, 12): 33, (IT, 10): 433,
                          (CU, 23): 301})
        # Below the clover's random result, and nothing else.
        self.assertEqual(plan.rough, frozenset({(IT, 12), (IT, 10)}))

    def test_rough_carries_down_every_level(self):
        forge = _changed(lambda d: d["recipes"][4]["ingredients"].append(_item(16, 6)))
        plan = gw2_legendary.net(gw2_legendary.tree(forge, 1), {})
        self.assertEqual(plan.rough, frozenset({(IT, 12), (IT, 10), (IT, 16), (CU, 23)}))

    def test_a_material_two_branches_want_is_rounded_once(self):
        """Five stones for each gift, ten to a go: one go, not two."""
        plan = gw2_legendary.net(self.tree, {})
        self.assertEqual((plan.wanted[(IT, 16)], plan.goes[(IT, 16)]), (10, 1))
        self.assertEqual(plan.wanted[(CU, 23)], 100 + 200 + 1)

    def test_what_is_held_is_taken_off_and_a_held_part_cuts_its_branch(self):
        plan = gw2_legendary.net(self.tree, {(IT, 4): 1, (IT, 10): 250, (IT, 16): 3, (CU, 70): 4, (IT, 12): 40,
                                             (CU, 23): 120})
        self.assertNotIn((IT, 4), plan.goes)
        self.assertEqual(plan.took[(IT, 4)], 1)
        for gone in ((IT, 14), (IT, 15)):
            self.assertNotIn(gone, plan.wanted)
            self.assertNotIn(gone, plan.took)
        self.assertEqual((plan.wanted[(IT, 10)], plan.took[(IT, 10)], plan.left((IT, 10))), (183, 183, 0))
        self.assertEqual((plan.wanted[(IT, 16)], plan.took[(IT, 16)], plan.goes[(IT, 16)]), (5, 3, 1))
        self.assertEqual((plan.left((CU, 70)), plan.left((CU, 23))), (1, 0))
        self.assertEqual(plan.left((IT, 12)), 0)

    def test_the_target_held_is_the_end_of_it(self):
        plan = gw2_legendary.net(self.tree, {(IT, 1): 2})
        self.assertEqual((plan.goes, plan.wanted, plan.took), ({}, {(IT, 1): 1}, {(IT, 1): 1}))

    def test_a_count_is_rounded_up_once_float_error_forgiven(self):
        for count, rounded in ((31 / 0.31, 100), (100.2, 101), (3, 3), (0.5, 1), (2.0000000001, 2)):
            self.assertEqual(gw2_legendary.whole(count), rounded, count)
        forge = _changed(lambda d: d["recipes"][2]["ingredients"][2].update(count=31))
        self.assertEqual(gw2_legendary.net(gw2_legendary.tree(forge, 1), {}).goes[(IT, 11)], 100)


def _armory(*ids, two=()):
    return _ok([{"id": i, "max_count": 2 if i in two else 1} for i in ids])


class LegendaryCase(ItemToolsCase):
    """PLAN as the recipe data, a key with every permission, and an account
    that holds nothing."""

    def setUp(self):
        super().setUp()
        self.forge = FORGE
        patcher = patch.object(gw2_forge, "load", lambda path=None: self.forge)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.save(permissions=("account", "builds", "characters", "inventories", "unlocks", "wallet"))
        for path in ("/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                     "/v2/account/legendaryarmory", "/v2/account/wallet", "/v2/account/recipes"):
            self.answer(path, _ok([]))
        self.answer("/v2/legendaryarmory", _armory(1, 5, 6, 7, 30, 31))

    def plan(self, name, flags=None):
        return self.call(self.tool("gw2_legendary"), flags, name=name)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


_ACCOUNT_READS = ["/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                  "/v2/account/legendaryarmory"]


class TestThePlan(LegendaryCase):

    def test_from_nothing(self):
        self.answer("/v2/account/recipes", _ok([9001, 5]))
        flags = _Flags()
        self.assertEqual(self.plan("sunblade", flags).splitlines(), [
            "What Sunblade takes, beyond what you hold:",
            "Currencies still to get:",
            "- 5g 0s 0c",
            "- 5 Legendary Insight",
            "- 301 Spirit Shard",
            "Still to get:",
            "- about 33 Coin of the Realm",
            "- 1 Gift of Battle, no recipe I know of",
            "- about 433 Ore",
            "- 1 Spirit of Dawn, no recipe I know of",
            "To make, first to last:",
            "- 10 Philosopher's Stone: bought, 1 time",
            "- 1 Bloodstone: bought",
            "- 10 Clover: Mystic Forge, about 33 times",
            "- 1 Gift of Mastery: Mystic Forge",
            "- 1 Gift of Sun: bought",
            "- 1 Dawnblade: Weaponsmith 500",
            "- 1 Sunblade: Mystic Forge",
            gw2_tools.ROUGH_NOTE,
            SOURCE])
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.paths(), [*_ACCOUNT_READS, "/v2/account/wallet", "/v2/account/recipes"])
        self.assertEqual(self.sent_to("/v2/characters")[0].url.params["ids"], "all")
        self.assertEqual(len(self.keys_sent()), 7)

    def test_what_is_held_and_what_is_not_an_ingredient(self):
        """A copy in the legendary armory, or an item slotted into gear, is
        not to be used; Legendary Insight's old items count as its
        currency."""
        self.answer("/v2/account/bank", _ok([{"id": 10, "count": 200}, {"id": 77302, "count": 3},
                                             {"id": 4, "count": 1}, None]))
        self.answer("/v2/account/materials", _ok([{"id": 10, "count": 50}, {"id": 12, "count": 40}]))
        self.answer("/v2/characters", _ok([{"name": "Ana", "bags": [{"id": 8932, "inventory": [
            {"id": 16, "count": 3}]}], "equipment": [{"id": 99, "location": "Equipped", "upgrades": [16]}]}]))
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 2, "count": 1}]))
        self.answer("/v2/account/wallet", _ok([{"id": 23, "value": 120}, {"id": 70, "value": 1},
                                               {"id": 1, "value": 30000}, {"id": 2, "value": 0}, "x",
                                               {"id": "23", "value": 5}, {"id": 70, "value": True},
                                               {"id": True, "value": 10000}, {"id": 70, "value": -3}]))
        self.assertEqual(self.plan("Sunblade").splitlines(), [
            "What Sunblade takes, beyond what you hold:",
            "Held toward it: 1 Gift of Mastery, 3 Philosopher's Stone.",
            "Currencies still to get:",
            "- 2g 0s 0c (5g 0s 0c needed, 3g 0s 0c held)",
            "- 1 Legendary Insight (5 needed, 4 held)",
            "Still to get:",
            "- 1 Spirit of Dawn, no recipe I know of",
            "To make, first to last:",
            "- 2 Philosopher's Stone: bought, 1 time",
            "- 10 Clover: Mystic Forge, about 33 times",
            "- 1 Gift of Sun: bought",
            "- 1 Dawnblade: Weaponsmith 500, recipe not learned yet",
            "- 1 Sunblade: Mystic Forge",
            "Not counted, as they can't go into a recipe: Dawnblade (your legendary armory), Philosopher's Stone "
            "(slotted into gear).",
            gw2_tools.ROUGH_NOTE,
            SOURCE])

    def test_a_copy_not_needed_is_not_named_and_the_names_are_capped(self):
        self.answer("/v2/characters", _ok([{"name": "Ana", "bags": [{"id": 8932, "inventory": [
            {"id": 16, "count": 10}]}], "equipment": [{"id": 99, "location": "Equipped", "upgrades": [16, 1]}]}]))
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 2, "count": 1}, {"id": 3, "count": 1}]))
        said = self.plan("Sunblade").splitlines()
        self.assertIn("Not counted, as they can't go into a recipe: Dawnblade (your legendary armory), Gift of Sun "
                      "(your legendary armory).", said)
        with patch.object(gw2_tools, "UNUSED_SHOWN", 1):
            self.assertIn("Not counted, as they can't go into a recipe: Dawnblade (your legendary armory), and 1 "
                          "more.", self.plan("Sunblade").splitlines())

    def test_a_material_partly_held(self):
        self.answer("/v2/account/materials", _ok([{"id": 10, "count": 400}]))
        self.assertIn("- about 33 Ore (433 needed, 400 held)", self.plan("Sunblade").splitlines())

    def test_a_recipe_known_is_not_to_learn_and_unknown_is(self):
        self.answer("/v2/account/recipes", _ok([9001]))
        self.assertIn("- 1 Dawnblade: Weaponsmith 500\n", self.plan("Sunblade"))
        self.answer("/v2/account/recipes", _ok(["9001", 7]))
        self.assertIn("- 1 Dawnblade: Weaponsmith 500, recipe not learned yet\n", self.plan("Sunblade"))
        self.answer("/v2/account/recipes", _ok([{"id": 9001}, 9001]))
        self.assertNotIn("not learned", self.plan("Sunblade"))

    def test_an_answer_it_can_make_nothing_of_is_not_read(self):
        self.answer("/v2/account/recipes", _ok(5))
        said = self.plan("Sunblade").splitlines()
        self.assertNotIn("not learned", "\n".join(said))
        self.assertEqual(said[-1], "ArenaNet could not show which recipes you know just now, so it was not "
                                   "searched.")
        self.answer("/v2/account/wallet", _ok({"23": 500}))
        said = self.plan("Sunblade").splitlines()
        self.assertIn("Currencies it takes (your wallet was not read):", said)
        self.assertIn("- 301 Spirit Shard", said)
        self.assertEqual(said[-1], "ArenaNet could not show your wallet and which recipes you know just now, so "
                                   "they were not searched.")

    def test_recipes_are_read_only_when_one_to_make_must_be_learned(self):
        self.answer("/v2/account/bank", _ok([{"id": 2, "count": 1}]))
        said = self.plan("Sunblade")
        self.assertNotIn("/v2/account/recipes", self.paths())
        self.assertIn("Held toward it: 1 Dawnblade.", said)
        # Not held, but learned with the discipline: nothing to look up.
        self.requests.clear()
        self.answer("/v2/account/bank", _ok([]))
        self.forge = _changed(lambda d: d["recipes"][1].update(flags=["AutoLearned"]))
        said = self.plan("Sunblade")
        self.assertIn("- 1 Dawnblade: Weaponsmith 500\n", said)
        self.assertNotIn("not learned", said)
        self.assertNotIn("/v2/account/recipes", self.paths())

    def test_only_arenanet_s_recipes_are_learned(self):
        """A recipe flagged to learn with no ArenaNet id can't be looked up."""
        self.forge = _changed(lambda d: d["recipes"][3].update(flags=["LearnedFromItem"]))
        self.answer("/v2/account/recipes", _ok([9001]))
        self.assertNotIn("not learned", self.plan("Sunblade"))

    def test_about_carries_down_and_to_the_times(self):
        self.forge = _changed(lambda d: d["recipes"][4]["ingredients"].append(_item(16, 6)))
        said = self.plan("Sunblade").splitlines()
        self.assertIn("- about 208 Philosopher's Stone: bought, about 21 times", said)
        self.assertIn("- about 321 Spirit Shard", said)

    def test_a_day_is_said_in_full(self):
        self.assertEqual(gw2_tools._day(datetime.date(2026, 1, 5)), "5 January 2026")

    def test_no_wallet_read_when_nothing_costs_a_currency(self):
        self.plan("banner")
        self.assertEqual(self.paths(), _ACCOUNT_READS)

    def test_a_loop_s_item_is_still_to_get(self):
        self.assertEqual(self.plan("Banner").splitlines(), [
            "What Banner takes, beyond what you hold:", "Still to get:",
            "- 10 Emblem of the Avenger, or bought with Emblem of the Conqueror",
            "To make, first to last:", "- 1 Banner: Mystic Forge", SOURCE])

    def test_how_a_crafting_recipe_without_its_details_is_said(self):
        recipe = gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(), route=True, recipe_id=1,
                                  disciplines=(), rating=500)
        self.assertEqual(gw2_tools._how(recipe), "crafted")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(),
                                                         route=True, recipe_id=1, disciplines=("A", "B"),
                                                         rating=0)), "crafted")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(),
                                                         route=True, recipe_id=1, disciplines=("Armorsmith",
                                                                                               "Tailor"),
                                                         rating=400)), "Armorsmith/Tailor 400")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="container", count=1, ingredients=(),
                                                         route=True)), "opened")


class TestTheTargetHeld(LegendaryCase):

    def test_in_the_legendary_armory(self):
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade"), "Sunblade is yours already: it is in your legendary armory.")
        # How many it holds is public: asked with no key.
        self.assertEqual(self.paths(), [*_ACCOUNT_READS, "/v2/legendaryarmory"])
        self.assertIsNone(self.sent_to("/v2/legendaryarmory")[0].headers.get("Authorization"))

    def test_one_of_two_plans_another(self):
        """A ring, or a one-handed weapon: the armory holds two."""
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 1}]))
        self.answer("/v2/legendaryarmory", _armory(1, 5, two=(1,)))
        said = self.plan("sunblade").splitlines()
        self.assertEqual(said[0], "Your legendary armory holds 1 of 2 Sunblade. What another takes, beyond what you "
                                  "hold:")
        self.assertIn("- 1 Sunblade: Mystic Forge", said)
        # The copy owned is the first line's, not one left out of a recipe.
        self.assertFalse([line for line in said if line.startswith("Not counted")])
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade"), "You hold Sunblade already. Your legendary armory holds 1 of 2.")
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 2}]))
        self.assertEqual(self.plan("sunblade"), "Sunblade is yours already: it is in your legendary armory. It "
                                                "holds 2 of 2, as many as it can.")

    def test_how_many_the_armory_holds_is_asked_only_of_one_owned(self):
        self.plan("sunblade")
        self.assertEqual(self.sent_to("/v2/legendaryarmory"), [])
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 1}]))
        for answer in (httpx.Response(500, json={}), _ok([{"id": 1, "max_count": "2"}])):
            gw2_tools._ARMORY_ITEMS = None
            self.answer("/v2/legendaryarmory", answer)
            with self.subTest(answer=answer):
                self.assertEqual(self.plan("sunblade"), "Sunblade is yours already: it is in your legendary armory.")

    def test_held_but_not_in_the_armory(self):
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade"), "You hold Sunblade already.")
        self.assertEqual(self.paths(), _ACCOUNT_READS)

    def test_said_with_what_was_not_searched(self):
        self.save(permissions=("account", "inventories"))
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade").splitlines(), [
            "You hold Sunblade already.",
            "Not searched: your characters' bags (needs the characters permission); what your characters wear "
            "(needs the builds and characters permissions); your legendary armory (needs the unlocks "
            "permission)."])


class TestWhatWasNotRead(LegendaryCase):

    def test_without_the_wallet_or_unlocks(self):
        self.save(permissions=("account", "builds", "characters", "inventories"))
        said = self.plan("sunblade").splitlines()
        self.assertIn("Currencies it takes (your wallet was not read):", said)
        self.assertNotIn("Currencies still to get:", said)
        self.assertNotIn("not learned", "\n".join(said))
        self.assertEqual(said[-1], "Not searched: your legendary armory (needs the unlocks permission); your wallet "
                                   "(needs the wallet permission); which recipes you know (needs the unlocks "
                                   "permission).")
        self.assertEqual(self.paths(), _ACCOUNT_READS[:4])

    def test_a_read_arenanet_fails_is_named(self):
        self.answer("/v2/account/wallet", httpx.Response(500, json={}))
        self.answer("/v2/account/recipes", httpx.ReadTimeout("slow"))
        said = self.plan("sunblade").splitlines()
        self.assertIn("Currencies it takes (your wallet was not read):", said)
        self.assertNotIn("not learned", "\n".join(said))
        self.assertEqual(said[-1], "ArenaNet could not show your wallet and which recipes you know just now, so "
                                   "they were not searched.")

    def test_none_of_the_account_shown_raises(self):
        for path in _ACCOUNT_READS:
            self.answer(path, httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.plan("sunblade")

    def test_without_inventories_nothing_is_read(self):
        tool = self.tool("gw2_legendary")                   # as a cached agent holds it
        self.save(permissions=("account", "wallet", "unlocks"))
        self.assertEqual(self.call(tool, name="sunblade"), str(gw2_client.ScopeMissing(("inventories",))))
        self.assertEqual(self.requests, [])


class TestANameItCannotPlan(LegendaryCase):
    """Said before the key is claimed: nothing is sent."""

    def said(self, name):
        said = self.plan(name)
        self.assertEqual(self.keys_sent(), [])
        return said

    def test_several_match(self):
        self.assertEqual(self.said("blade"), "Several legendaries match: Sunblade, Sunblade Reborn, Twinblade. "
                                             "Ask by the whole name.")
        self.assertEqual(self.requests, [])
        with patch.object(gw2_tools, "LEGENDARY_CHOICES", 2):
            self.assertEqual(self.said("blade"), "Several legendaries match: Sunblade, Sunblade Reborn, and 1 "
                                                 "more. Ask by the whole name.")

    def test_one_the_data_could_not_place(self):
        self.assertEqual(self.said("Sunblade Reborn"), "I can't plan Sunblade Reborn: my recipe data, from 12 "
                                                       "December 2026, has no recipe, vendor or container for it.")
        self.assertEqual(self.requests, [])

    def test_two_of_one_name(self):
        self.assertEqual(self.said("twinblade"), "2 legendaries are called Twinblade, and I can't tell them apart "
                                                 "yet.")
        self.forge = _changed(lambda d: d["unreached"].update({"7": "no recipe"}))
        self.assertTrue(self.plan("twinblade").startswith("What Twinblade takes"))

    def test_a_name_it_does_not_know(self):
        self.assertEqual(self.said("Moonblade"), "My recipe data (12 December 2026) has no legendary called "
                                                 "'Moonblade'.")
        self.assertEqual(self.kicked, [True])

    def test_one_newer_than_the_data(self):
        self.index({40: "Moonblade", 41: "Moonblade Shard"})
        self.answer("/v2/legendaryarmory", _armory(1, 5, 6, 7, 30, 31, 40))
        self.assertEqual(self.said("moonblade"), "Moonblade is in the legendary armory, but newer than my recipe "
                                                 "data (12 December 2026): scripts/build_gw2_forge.py on my host "
                                                 "brings that up to date.")
        # One the data covers already is not newer.
        self.index({1: "Sunblade Shard"})
        self.answer("/v2/legendaryarmory", _armory(1))
        self.assertTrue(self.said("sunblade shard").startswith("My recipe data"))

    def test_no_name(self):
        self.assertEqual(self.said("   "), "Which legendary? Give its name.")
        self.assertEqual(self.requests, [])

    def test_recipe_data_it_cannot_read(self):
        def broken(path=None):
            raise gw2_forge.ForgeDataError("recipe 3 has no ingredients")

        with patch.object(gw2_forge, "load", broken), self.assertLogs("gw2_tools", logging.WARNING) as logs:
            self.assertEqual(self.said("sunblade"), gw2_tools.FORGE_BROKEN)
        self.assertIn("recipe 3 has no ingredients", logs.output[0])
        self.assertEqual(self.requests, [])

    def test_no_usable_key_says_so_first(self):
        gw2_store.forget("discord-1")
        tool = gw2_tools._make_legendary("discord-1")
        self.assertEqual(self.call(tool, name="sunblade"), gw2_tools.NO_KEY)


class TestTheTool(LegendaryCase):

    def test_offered_with_inventories_and_takes_only_a_name(self):
        self.assertNotIn("gw2_legendary", gw2_tools.make_gw2_tools("discord-1", ("account", "wallet")))
        made = gw2_tools.make_gw2_tools("discord-1", ("account", "inventories"))
        self.assertEqual(made["gw2_legendary"][1], gw2_tools.LEGENDARY_LINE)
        self.assertEqual(set(made["gw2_legendary"][0].args), {"name"})
        self.assertIn("gw2_legendary", gw2_tools.NAMES)
        self.assertIn("gw2_legendary", mister_fritz.TOOL_NOTICES)

    def test_never_past_the_cap_and_what_comes_after_is_kept(self):
        with patch.object(gw2_tools, "MAX_CHARS", 300):
            said = self.plan("sunblade")
        self.assertLessEqual(len(said), 300)
        self.assertTrue(said.endswith(f"{gw2_tools._CUT}\n{gw2_tools.ROUGH_NOTE}\n{SOURCE}"), said)

    def test_names_for_autocomplete(self):
        self.assertEqual(gw2_tools.legendary_names(""), ["Banner", "Sunblade", "Twinblade"])
        self.assertEqual(gw2_tools.legendary_names("BLADE"), ["Sunblade", "Twinblade"])
        self.assertEqual(gw2_tools.legendary_names("sun blade"), ["Sunblade"])
        self.assertEqual(gw2_tools.legendary_names(None), ["Banner", "Sunblade", "Twinblade"])

        def broken(path=None):
            raise gw2_forge.ForgeDataError("gone")

        with patch.object(gw2_forge, "load", broken):
            self.assertEqual(gw2_tools.legendary_names("sun"), [])
        self.assertEqual(self.requests, [])


class TestTheRealData(unittest.TestCase):
    """gw2_data/forge.json, planned from nothing: every target it places has
    a tree that ends, and a few known ones look as the game makes them."""

    def setUp(self):
        self.forge = gw2_forge.load()

    def test_every_placed_target(self):
        for target in self.forge.targets - set(self.forge.unreached):
            with self.subTest(target=target):
                tree = gw2_legendary.tree(self.forge, target)
                plan = gw2_legendary.net(tree, {})
                self.assertEqual(plan.goes[tree.root], 1)
                self.assertLessEqual(len(tree.order), 400)
                for key in tree.order:
                    self.assertGreaterEqual(plan.left(key), 0)

    def test_eternity(self):
        tree = gw2_legendary.tree(self.forge, 30689)
        plan = gw2_legendary.net(tree, {})
        self.assertEqual({gw2_tools._part(self.forge, k) for k in tree.recipes} >= {"Sunrise", "Twilight", "Dusk",
                                                                                    "Dawn", "Gift of Fortune"},
                         True)
        clover = (IT, 19675)
        self.assertEqual(plan.wanted[clover], 2 * 77)
        self.assertEqual(plan.goes[clover], 497)   # 154 at 0.31 a go
        self.assertIn((IT, 19721), plan.rough)      # ectoplasm, below the clovers

    def test_its_loops_are_cut_at_the_item_first_needed(self):
        tree = gw2_legendary.tree(self.forge, 30689)
        self.assertEqual(tree.cut, frozenset())
        cut = {gw2_tools._part(self.forge, k) for t in self.forge.targets - set(self.forge.unreached)
               for k in gw2_legendary.tree(self.forge, t).cut}
        self.assertLessEqual(cut, {"Emblem of the Conqueror", "Emblem of the Avenger", "Grandmaster Mark Shard",
                                   "Box of Grandmaster Marks"})


if __name__ == "__main__":
    unittest.main()
