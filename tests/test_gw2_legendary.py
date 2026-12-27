"""gw2_legendary and the gw2_legendary tool: plans/16-gw2-legendary-planner.md,
L2 to L4 (the collections on the way, armor sets and the cost). A small recipe file of our own (gw2_forge.parse, so it keeps the file's
rules): first the tree and the netting alone, then the tool, with ArenaNet
behind httpx.MockTransport (test_gw2_item_tools.ItemToolsCase).
"""
import copy
import datetime
import logging
import sqlite3
import time
import unittest
from unittest.mock import patch

import httpx

import gw2_achievements
import gw2_client
import gw2_forge
import gw2_legendary
import gw2_store
import gw2_tools
import mister_fritz

from test_gw2_achievements import index_achievements  # noqa: E402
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

    def test_the_cheaper_offer_for_as_many_as_are_left(self):
        """The Moot takes five Boxes o' Fun: 80 gems each, or five for 320."""
        forge = gw2_forge.load()
        moot = gw2_legendary.tree(forge, next(i for i in forge.targets if forge.name(i) == "The Moot"))
        for held, gems, goes in ((0, 320, 1), (1, 320, 1), (2, 240, 3), (3, 160, 2), (4, 80, 1), (5, None, None)):
            with self.subTest(held=held):
                plan = gw2_legendary.net(moot, {(IT, 20000): held})
                self.assertEqual((plan.wanted.get((CU, 4)), plan.goes.get((IT, 20000))), (gems, goes))
                said = "\n".join(gw2_tools._plan_lines(forge, moot, plan, wallet=True, learned=None, unused=[])[0])
                bought = f"- {5 - held} Box o' Fun: " if gems else None
                line = next((x for x in said.splitlines() if x.startswith("-") and "Box o' Fun: " in x), "")
                self.assertTrue(line.startswith(bought) if bought else not line, line)
                # So many at a time: said where the bundle is what to buy.
                self.assertEqual("1 time" in line, held < 2, line)

    def test_the_target_held_is_the_end_of_it(self):
        plan = gw2_legendary.net(self.tree, {(IT, 1): 2})
        self.assertEqual((plan.goes, plan.wanted, plan.took), ({}, {(IT, 1): 1}, {(IT, 1): 1}))

    def test_a_set_is_one_tree_with_a_root_for_each_piece(self):
        tree = gw2_legendary.tree(SETS, 41, 42, 41)
        self.assertEqual((tree.target, tree.others, tree.roots), (41, (42,), ((IT, 41), (IT, 42))))
        self.assertEqual(tree.order[:2], ((IT, 41), (IT, 42)))
        plan = gw2_legendary.net(tree, {(IT, 47): 1})
        self.assertEqual((plan.wanted[(IT, 47)], plan.took[(IT, 47)], plan.wanted[(IT, 10)]), (2, 1, 10))
        self.assertEqual((gw2_legendary.tree(SETS, 41).roots, gw2_legendary.tree(SETS, 41).others), (((IT, 41),), ()))

    def test_a_root_another_needs_comes_after_it(self):
        tree = gw2_legendary.tree(FORGE, 2, 1)
        self.assertEqual(len(tree.order), len(set(tree.order)))
        self.assertLess(tree.order.index((IT, 1)), tree.order.index((IT, 2)))
        self.assertEqual(gw2_legendary.net(tree, {}).wanted[(IT, 2)], 2)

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
        for target, name, value in ((gw2_forge, "load", lambda path=None: self.forge),
                                    (gw2_tools, "_COLLECTIONS", None), (gw2_tools, "_ARMOR", None)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.save(permissions=("account", "builds", "characters", "inventories", "progression", "unlocks", "wallet"))
        self.answer("/v2/achievements/categories", _ok([{"id": c, "achievements": []}
                                                         for c in gw2_tools.LEGENDARY_CATEGORIES]))
        for path in ("/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                     "/v2/account/legendaryarmory", "/v2/account/wallet", "/v2/account/recipes"):
            self.answer(path, _ok([]))
        self.answer("/v2/legendaryarmory", _armory(1, 5, 6, 7, 30, 31))
        self.answer("/v2/commerce/prices", _ok([]))

    def plan(self, name, flags=None, raw=False, **more):
        """The tool's answer, less the line said before a plan to the model
        (gw2_tools.BENEATH, TestShownBeneathHisReply), unless `raw`."""
        said = self.call(self.tool("gw2_legendary"), flags, name=name, **more)
        return said if raw else said.replace(f"{gw2_tools.BENEATH}\n", "", 1)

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
            "- 5 gold",
            "- 5 Legendary Insight",
            "- 301 Spirit Shard",
            "Still to get:",
            "- about 33 Coin of the Realm",
            "- 1 Gift of Battle, no recipe I know of",
            "- about 433 Ore",
            "- 1 Spirit of Dawn, no recipe I know of",
            "Still to make, first to last:",
            "- 10 Philosopher's Stone: buy, 1 time",
            "- 1 Bloodstone: buy",
            "- 10 Clover: Mystic Forge, about 33 times",
            "- 1 Gift of Mastery: Mystic Forge",
            "- 1 Gift of Sun: buy",
            "- 1 Dawnblade: Weaponsmith 500",
            "- 1 Sunblade: Mystic Forge",
            gw2_tools.ROUGH_NOTE,
            SOURCE])
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.paths(), [*_ACCOUNT_READS, "/v2/account/wallet", "/v2/account/recipes",
                                        "/v2/commerce/prices", "/v2/achievements/categories"])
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
            "- 2 gold (5 gold needed; 3 gold held)",
            "- 1 Legendary Insight (5 needed; 4 held)",
            "Still to get:",
            "- 1 Spirit of Dawn, no recipe I know of",
            "Still to make, first to last:",
            "- 2 Philosopher's Stone: buy, 1 time",
            "- 10 Clover: Mystic Forge, about 33 times",
            "- 1 Gift of Sun: buy",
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
        self.assertIn("- about 33 Ore (433 needed; 400 held)", self.plan("Sunblade").splitlines())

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
        self.assertIn("- about 208 Philosopher's Stone: buy, about 21 times", said)
        self.assertIn("- about 321 Spirit Shard", said)

    def test_a_day_is_said_in_full(self):
        self.assertEqual(gw2_tools._day(datetime.date(2026, 1, 5)), "5 January 2026")

    def test_no_wallet_read_when_nothing_costs_a_currency(self):
        self.plan("banner")
        self.assertEqual(self.paths(), [*_ACCOUNT_READS, "/v2/commerce/prices", "/v2/achievements/categories"])

    def test_a_loop_s_item_is_still_to_get(self):
        self.assertEqual(self.plan("Banner").splitlines(), [
            "What Banner takes, beyond what you hold:", "Still to get:",
            "- 10 Emblem of the Avenger, or buy with Emblem of the Conqueror",
            "Still to make, first to last:", "- 1 Banner: Mystic Forge", SOURCE])

    def test_how_a_crafting_recipe_without_its_details_is_said(self):
        recipe = gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(), route=True, recipe_id=1,
                                  disciplines=(), rating=500)
        self.assertEqual(gw2_tools._how(recipe), "craft")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(),
                                                         route=True, recipe_id=1, disciplines=("A", "B"),
                                                         rating=0)), "craft")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="craft", count=1, ingredients=(),
                                                         route=True, recipe_id=1, disciplines=("Armorsmith",
                                                                                               "Tailor"),
                                                         rating=400)), "Armorsmith/Tailor 400")
        self.assertEqual(gw2_tools._how(gw2_forge.Recipe(output=2, source="container", count=1, ingredients=(),
                                                         route=True)), "open its container")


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

    def test_said_first_when_the_goal_is_another(self):
        """JUST_RUN goes first in these answers too."""
        self.assertIsNotNone(gw2_store.set_goal("discord-1", "Banner"))
        flags = _Flags()
        flags.gw2_asked = ("/gw2 legendary", "sunblade", None)
        just = ("For Sunblade, which they just ran /gw2 legendary for. Their saved goal is Banner: for that, call "
                "gw2_legendary with its name.\n")
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan(None, flags), just + "Sunblade is yours already: it is in your legendary armory.")
        self.answer("/v2/account/legendaryarmory", _ok([]))
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan(None, flags), just + "You hold Sunblade already.")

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
        self.assertEqual(self.paths(), [*_ACCOUNT_READS[:4], "/v2/commerce/prices", "/v2/achievements/categories"])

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
        said = self.plan(name, _beneath(), raw=True)     # no plan: nothing said before it (BENEATH)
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
        # And no goal saved (L5): the model is told to call again.
        self.assertEqual(self.said("   "), gw2_tools.NAME_IT)
        self.assertEqual(self.requests, [])
        # /gw2 legendary asks the person.
        self.assertEqual(gw2_tools.legendary("discord-1", None, None, called="/gw2 legendary"), gw2_tools.NO_GOAL)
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


def _achievement(i, name, most, *, rewards=(), bits=None, flags=("Permanent",)):
    entry = {"id": i, "name": name, "type": "ItemSet", "flags": list(flags),
             "tiers": [{"count": 1, "points": 5}, {"count": most, "points": 5}],
             "rewards": [{"type": "Title", "id": 9}] + [{"type": "Item", "id": r, "count": 1} for r in rewards]}
    if bits is not None:
        entry["bits"] = bits
    return entry


# Sunblade's series: I to III lead to Dawnblade, which III names; IV rewards
# Gift of Sun, so it leads there. Envoy leads nowhere in Sunblade's tree, and
# Banner's own (repeatable) leads to Banner, no title naming a part.
ACHIEVEMENTS = [
    _achievement(101, "Sunblade I: The Experimental Daysword", 4, rewards=(900,), bits=[
        {"type": "Text", "text": "Burn a heart."}, {"type": "Item", "id": 800, "text": "Find the ember."},
        {"type": "Item", "id": 801}, {"type": "Text", "text": "Light the torch."}]),
    _achievement(102, "Sunblade II: The Perfected Daysword", 2, bits=[{"type": "Skin", "id": 700},
                                                                       {"type": "Minipet", "id": 600}]),
    _achievement(103, "Sunblade III: Dawnblade", 1, rewards=(901,)),
    _achievement(104, "Sunblade IV: The Sun", 1, rewards=(3,)),
    _achievement(105, "Envoy Armor I: Experimental Armor", 18, rewards=(902,)),
    _achievement(106, "Banner: Raid Victories", 25, flags=("Permanent", "Repeatable")),
]
CATEGORIES = [{"id": 114, "achievements": [{"id": 101}, {"id": 102}, {"id": 103}, {"id": 104}]},
              {"id": 125, "achievements": [105, 106, True, "107"]},
              *({"id": c, "achievements": []} for c in (118, 173, 316, 441, 453))]


def _linked(forge, target, achievements):
    tree = gw2_legendary.tree(forge, target)
    return {gw2_tools._part(forge, k): [a.name for a in v]
            for k, v in gw2_legendary.links(forge, tree, achievements).items()}


def _parsed(entries=ACHIEVEMENTS):
    return [gw2_tools._achievement(e) for e in entries]


class TestTheLinks(unittest.TestCase):

    def test_a_reward_in_the_tree_else_the_series(self):
        self.assertEqual(_linked(FORGE, 1, _parsed()), {
            "Gift of Sun": ["Sunblade IV: The Sun"],
            "Dawnblade": ["Sunblade I: The Experimental Daysword", "Sunblade II: The Perfected Daysword",
                          "Sunblade III: Dawnblade"]})
        self.assertEqual(_linked(FORGE, 30, _parsed()), {"Banner": ["Banner: Raid Victories"]})

    def test_a_series_no_title_of_which_names_a_part_leads_to_the_target(self):
        mine = _parsed([_achievement(1, "Sunblade I: Something Else", 1), _achievement(2, "Sunblade: Kills", 9)])
        self.assertEqual(_linked(FORGE, 1, mine), {"Sunblade": ["Sunblade I: Something Else", "Sunblade: Kills"]})

    def test_the_part_first_in_the_tree_s_order(self):
        """A reward of two parts, and titles naming two: the part nearer the
        target (the precursor, not what it is made from)."""
        mine = _parsed([_achievement(1, "Prize", 1, rewards=(13, 2)), _achievement(2, "Sunblade I: Spirit of Dawn", 1),
                        _achievement(3, "Sunblade II: Dawnblade", 1)])
        self.assertEqual(_linked(FORGE, 1, mine), {"Dawnblade": ["Prize", "Sunblade I: Spirit of Dawn",
                                                                 "Sunblade II: Dawnblade"]})

    def test_a_sub_collection_goes_where_its_collection_goes(self):
        """Its reward is a step of the other: after it, whatever its name or
        series says."""
        family = _achievement(1, "Sunblade IV: A Family", 2, rewards=(3,), bits=[{"type": "Item", "id": 50},
                                                                                  {"type": "Item", "id": 51}])
        hunt = _achievement(2, "Sunblade I: The Hunt", 1, bits=[{"type": "Item", "id": 52}])
        mine = _parsed([family, hunt, _achievement(3, "Sunblade III: Dawnblade", 1),
                        _achievement(4, "Sunblade IV: Baby Book", 1, rewards=(51,)),       # Family's: not Dawnblade
                        _achievement(5, "A Tour", 1, rewards=(50,)),                       # no series: still Family's
                        _achievement(6, "Sunblade I: A Journal", 1, rewards=(52,)),        # the Hunt's, after it
                        _achievement(7, "Elsewhere", 1, rewards=(99,), bits=[{"type": "Item", "id": 53}]),
                        _achievement(8, "Of Elsewhere", 1, rewards=(53,)),                 # leads nowhere
                        _achievement(9, "Itself", 1, rewards=(54,), bits=[{"type": "Item", "id": 54}]),
                        _achievement(10, "Sunblade I: Aside", 1, rewards=(53,))])           # its series, then
        self.assertEqual(_linked(FORGE, 1, mine), {
            "Gift of Sun": ["Sunblade IV: A Family", "A Tour", "Sunblade IV: Baby Book"],
            "Dawnblade": ["Sunblade I: Aside", "Sunblade I: The Hunt", "Sunblade I: A Journal",
                          "Sunblade III: Dawnblade"]})

    def test_sub_collections_of_each_other(self):
        mine = _parsed([_achievement(1, "Sunblade I: B", 1, rewards=(60,), bits=[{"type": "Item", "id": 61}]),
                        _achievement(2, "Sunblade II: A", 1, rewards=(61,), bits=[{"type": "Item", "id": 60}])])
        self.assertEqual(_linked(FORGE, 1, mine), {"Sunblade": ["Sunblade I: B", "Sunblade II: A"]})

    def test_a_sub_collection_by_an_item_step_of_the_lower_id(self):
        # 53 is an item step of 2 and 1: 1's, the lower id. 54 is a skin step, no reward's.
        mine = _parsed([_achievement(2, "Elsewhere", 1, bits=[{"type": "Item", "id": 53}]),
                        _achievement(1, "Sunblade I: The Hunt", 1, bits=[{"type": "Item", "id": 53},
                                                                         {"type": "Skin", "id": 54}]),
                        _achievement(3, "A Journal", 1, rewards=(53,)),
                        _achievement(4, "A Sketch", 1, rewards=(54,))])
        self.assertEqual(_linked(FORGE, 1, mine), {"Sunblade": ["Sunblade I: The Hunt", "A Journal"]})

    def test_a_collection_whose_reward_is_its_own_step_is_no_sub_collection(self):
        mine = _parsed([_achievement(1, "Sunblade I: B Other", 1),
                        _achievement(2, "Sunblade I: A Self", 1, rewards=(55,), bits=[{"type": "Item", "id": 55}])])
        self.assertEqual(_linked(FORGE, 1, mine), {"Sunblade": ["Sunblade I: A Self", "Sunblade I: B Other"]})

    def test_a_set_has_no_series(self):
        mine = _parsed([_achievement(1, "Dawn Guard Helm: The Forging", 1)])
        self.assertEqual(_linked(SETS, 41, mine), {"Dawn Guard Helm": ["Dawn Guard Helm: The Forging"]})
        self.assertEqual(gw2_legendary.links(SETS, gw2_legendary.tree(SETS, 41, 42), mine), {})

    def test_a_title_counts_from_a_member_its_reward_places(self):
        mine = _parsed([_achievement(1, "Sunblade I: The Device", 1),
                        _achievement(2, "Sunblade III: Dawnblade", 1, rewards=(3,))])
        self.assertEqual(_linked(FORGE, 1, mine), {"Dawnblade": ["Sunblade I: The Device"],
                                                   "Gift of Sun": ["Sunblade III: Dawnblade"]})

    def test_only_the_target_s_own_series(self):
        mine = _parsed([_achievement(1, "Sunblade Reborn I: Dawnblade", 1), _achievement(2, "Legendary: Sunblade", 1),
                        _achievement(3, "Sunblade", 1), _achievement(4, "SUNBLADE II: dawnblade", 1),
                        _achievement(5, "Sunblade ii: Dawnblade", 1)])    # ArenaNet's numerals are capitals
        self.assertEqual(_linked(FORGE, 1, mine), {"Dawnblade": ["SUNBLADE II: dawnblade"]})

    def test_the_series_pattern(self):
        for name, series, title in (("Twilight II: The Perfected Nightsword", "Twilight", "The Perfected Nightsword"),
                                    ("The Moot I: The Experimental Mace", "The Moot", "The Experimental Mace"),
                                    ("Klobjarne Geirr: Journey of the Claw", "Klobjarne Geirr", "Journey of the Claw"),
                                    ("Chuka and Champawat X: Tigris", "Chuka and Champawat", "Tigris"),
                                    ("Envoy Armor II: Refined Armor", "Envoy Armor", "Refined Armor")):
            with self.subTest(name=name):
                self.assertEqual(gw2_legendary.SERIES.fullmatch(name).groups(), (series, title))
        self.assertIsNone(gw2_legendary.SERIES.fullmatch("Legendary Ring Owner"))

    def test_an_achievement_it_can_use(self):
        good = gw2_tools._achievement(ACHIEVEMENTS[0])
        self.assertEqual((good.id, good.name, good.most, good.rewards), (101, "Sunblade I: The Experimental Daysword",
                                                                          4, frozenset({900})))
        self.assertEqual(good.steps[2], gw2_legendary.Step("Item", 801, ""))
        for broken in ({"id": True, "name": "X", "tiers": [{"count": 1}]}, {"id": 1, "name": " ", "tiers": [{"count": 1}]},
                       {"id": 1, "name": "X", "tiers": []}, {"id": 1, "name": "X", "tiers": [{"count": 0}, 5]},
                       {"id": 1, "name": "X"}, {"id": 1, "name": "X", "tiers": {"count": 1}}, [1]):
            with self.subTest(broken=broken):
                self.assertIsNone(gw2_tools._achievement(broken))
        odd = gw2_tools._achievement({"id": 1, "name": "X", "tiers": [{"count": 4}, {"count": 2}, {"count": True}],
                                      "rewards": [{"type": "Item", "id": "2"}, 3, {"type": "Item", "id": 4}],
                                      "bits": [5, {"type": 7, "id": True, "text": "A  b"}]})
        self.assertEqual((odd.most, odd.rewards), (4, frozenset({4})))
        # A bit it can't read keeps its place: the account counts by index.
        self.assertEqual(odd.steps, (gw2_legendary.Step("", None, ""), gw2_legendary.Step("", None, "A b")))
        self.assertEqual(gw2_tools._achievement({"id": 1, "name": "X", "tiers": [{"count": 1}], "bits": {}}).steps, ())
        self.assertEqual(odd.repeatable, False)
        for flags, repeatable in ((["Permanent", "Repeatable"], True), ("Repeatable", False), (None, False)):
            entry = {"id": 1, "name": "X", "tiers": [{"count": 9.5}, {"count": 2}], "flags": flags}
            with self.subTest(flags=flags):
                self.assertEqual(gw2_tools._achievement(entry).repeatable, repeatable)
                self.assertEqual(gw2_tools._achievement(entry).most, 2)
        # A step's words are kept whole, to STEP_KEEP: they are cut when said.
        long = gw2_tools._achievement({"id": 1, "name": "X", "tiers": [{"count": 1}],
                                       "bits": [{"type": "Text", "text": "w " * 300}]})
        self.assertEqual(len(long.steps[0].text), gw2_tools.STEP_KEEP)

    def test_a_long_step_is_cut_at_a_word(self):
        words = "Take the Sextant, Astrolabe and Star Charts to the Durmand Priory " * 3
        cut = gw2_tools._clipped(words)
        self.assertLessEqual(len(cut), gw2_tools.STEP_MAX + 1)
        self.assertEqual(cut, words[:gw2_tools.STEP_MAX].rsplit(" ", 1)[0].rstrip(" ,") + "…")
        self.assertTrue(words.startswith(cut[:-1]))
        self.assertEqual(gw2_tools._clipped("x" * 150), "x" * gw2_tools.STEP_MAX + "…")
        self.assertEqual(gw2_tools._clipped("Ends, at the limit. " + "y" * 200), "Ends, at the limit…")
        exact = "z" * gw2_tools.STEP_MAX
        self.assertEqual(gw2_tools._clipped(f" {exact} "), exact)
        self.assertEqual(gw2_tools._clipped(None), "")


class CollectionsCase(LegendaryCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/achievements/categories", _ok(CATEGORIES))
        self.answer("/v2/achievements", _ok(ACHIEVEMENTS))
        self.answer("/v2/account/achievements", _ok([{"id": 101, "current": 1, "max": 4, "bits": [0, True]},
                                                      {"id": 104, "done": True}, {"id": "102"}, {"done": True}, 7]))
        self.answer("/v2/items", _ok([{"id": 800, "name": "Ember"}, {"id": 801, "name": "Ember Core"}]))
        self.answer("/v2/skins", _ok([{"id": 700, "name": "Sun Skin"}]))
        self.answer("/v2/minis", _ok([{"id": 600, "name": "Mini Sun"}]))

    def section(self, said=None):
        lines = (said if said is not None else self.plan("Sunblade")).splitlines()
        start = lines.index(next(line for line in lines if line.startswith("Collections on the way")))
        return lines[start:lines.index("Still to make, first to last:")]


class TestTheCollections(CollectionsCase):

    def test_with_the_account_s_progress(self):
        said = self.plan("Sunblade").splitlines()
        self.assertEqual(said[said.index("- 1 Spirit of Dawn, no recipe I know of") + 1:
                              said.index("Still to make, first to last:")], [
            "Collections on the way:",
            "- Sunblade IV: The Sun (for Gift of Sun): done, but Gift of Sun isn't held (it may have gone into an "
            "earlier craft).",
            "- Sunblade I: The Experimental Daysword (for Dawnblade): 1 of 4 done. Next: Ember: Find the ember; "
            "Ember Core; and 1 more.",
            "- Sunblade II: The Perfected Daysword (for Dawnblade): 0 of 2 done.",
            "- Sunblade III: Dawnblade (for Dawnblade): 0 of 1 done."])
        self.assertEqual(said[-1], SOURCE)
        self.assertEqual(self.paths()[-6:], ["/v2/account/recipes", "/v2/commerce/prices", "/v2/achievements/categories",
                                             "/v2/achievements", "/v2/account/achievements", "/v2/items"])
        for path in ("/v2/achievements/categories", "/v2/achievements", "/v2/items"):
            self.assertIsNone(self.sent_to(path)[0].headers.get("Authorization"), path)
        self.assertEqual(self.sent_to("/v2/account/achievements")[0].url.params.get("ids"), None)
        self.assertEqual(self.sent_to("/v2/achievements")[0].url.params["ids"], "101,102,103,104,105,106")
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], "800,801")
        # In name order, whatever order ArenaNet lists them in.
        gw2_tools._COLLECTIONS = None
        self.answer("/v2/achievements", _ok(ACHIEVEMENTS[::-1]))
        self.assertEqual(self.plan("Sunblade").splitlines(), said)

    def test_a_series_done_is_not_a_part_held(self):
        self.answer("/v2/account/achievements", _ok([{"id": i, "done": True} for i in (101, 102, 103)]))
        self.assertEqual(self.section()[2:], ["- Sunblade I: The Experimental Daysword (for Dawnblade): done.",
                                             "- Sunblade II: The Perfected Daysword (for Dawnblade): done.",
                                             "- Sunblade III: Dawnblade (for Dawnblade): done."])

    def test_the_first_open_one_of_a_part_names_its_next_steps(self):
        self.answer("/v2/account/achievements", _ok([{"id": 101, "done": True}, {"id": 102, "current": 0}]))
        self.assertEqual(self.section()[3], "- Sunblade II: The Perfected Daysword (for Dawnblade): 0 of 2 done. "
                                            "Next: Sun Skin; Mini Sun.")
        # None of its steps can be named: no "Next".
        self.answer("/v2/skins", httpx.Response(500, json={}))
        self.answer("/v2/minis", _ok([]))
        self.assertEqual(self.section()[3], "- Sunblade II: The Perfected Daysword (for Dawnblade): 0 of 2 done.")
        # Nothing done: every step left, those past STEPS_SHOWN counted, and
        # only the steps said named.
        self.answer("/v2/account/achievements", _ok([]))
        self.requests.clear()
        self.assertEqual(self.section()[2], "- Sunblade I: The Experimental Daysword (for Dawnblade): 0 of 4 done. "
                                            "Next: Burn a heart; Ember: Find the ember; and 2 more.")
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], "800")

    def test_a_step_it_can_t_name_is_counted_not_said(self):
        self.answer("/v2/items", httpx.Response(500, json={}))
        self.assertEqual(self.section()[2], "- Sunblade I: The Experimental Daysword (for Dawnblade): 1 of 4 done. "
                                            "Next: Find the ember; Light the torch; and 1 more.")
        self.answer("/v2/items", _ok([{"id": 801, "name": " "}, {"id": True, "name": "X"}]))
        self.assertTrue(self.section()[2].endswith("Next: Find the ember; Light the torch; and 1 more."))

    def test_its_numbers(self):
        self.answer("/v2/account/achievements", _ok([{"id": 101, "current": 7, "max": 5, "bits": 5},
                                                     {"id": 102, "current": True, "max": 0},
                                                     {"id": 103, "done": 1}, {"id": 104, "done": "true"}]))
        section = self.section()
        self.assertEqual(section[1], "- Sunblade IV: The Sun (for Gift of Sun): 0 of 1 done.")
        self.assertTrue(section[2].startswith("- Sunblade I: The Experimental Daysword (for Dawnblade): 5 of 5 done. "
                                              "Next: Burn a heart; Ember: Find the ember;"))
        self.assertEqual(section[3:], ["- Sunblade II: The Perfected Daysword (for Dawnblade): 0 of 2 done.",
                                       "- Sunblade III: Dawnblade (for Dawnblade): 0 of 1 done."])

    def test_a_part_held_shows_none_of_its_own(self):
        self.answer("/v2/account/bank", _ok([{"id": 2, "count": 1}]))
        self.assertEqual(self.section(), ["Collections on the way:", "- Sunblade IV: The Sun (for Gift of Sun): done, "
                                          "but Gift of Sun isn't held (it may have gone into an earlier craft)."])
        # None left to show: progress isn't read at all.
        self.answer("/v2/account/bank", _ok([{"id": 2, "count": 1}, {"id": 3, "count": 1}]))
        self.requests.clear()
        self.assertNotIn("Collections", self.plan("Sunblade"))
        self.assertNotIn("/v2/account/achievements", self.paths())

    def test_banner_s_own_repeats(self):
        said = self.plan("Banner").splitlines()
        self.assertIn("Collections on the way:", said)
        self.assertIn("- Banner: Raid Victories (for Banner): 0 of 25 done; it repeats.", said)
        for repeated, words in ((2, ", finished 2 times so far"), (1, ", finished 1 time so far"), (True, ""),
                                (0, "")):
            self.answer("/v2/account/achievements", _ok([{"id": 106, "done": True, "current": 25, "max": 25,
                                                         "repeated": repeated}]))
            with self.subTest(repeated=repeated):
                self.assertIn(f"- Banner: Raid Victories (for Banner): 25 of 25 done; it repeats{words}.",
                              self.plan("Banner").splitlines())
        # Done, a repeatable still names its next steps: here one of words alone, with an id.
        self.answer("/v2/achievements", _ok([*ACHIEVEMENTS[:5], {**ACHIEVEMENTS[5], "bits": [
            {"type": "Text", "id": 7, "text": "Win a raid."}]}]))
        self.answer("/v2/account/achievements", _ok([{"id": 106, "done": True, "current": 25, "max": 25}]))
        with patch.object(gw2_tools, "_COLLECTIONS", None):
            said = self.plan("Banner").splitlines()
        self.assertIn("- Banner: Raid Victories (for Banner): 25 of 25 done; it repeats. Next: Win a raid.", said)

    def test_a_step_said_by_its_name_then_its_words_cut_at_a_word(self):
        long = "Take the sextant and the astrolabe to the Durmand Priory, then read the star charts there " * 2
        mine = [{**ACHIEVEMENTS[0], "bits": [{"type": "Item", "id": 800, "text": long}]}, *ACHIEVEMENTS[1:]]
        self.answer("/v2/achievements", _ok(mine))
        self.answer("/v2/account/achievements", _ok([]))
        line = self.section()[2]
        step = line.split("Next: ", 1)[1]
        self.assertEqual(step, gw2_tools._clipped("Ember: " + long) + ".")
        self.assertTrue(step.startswith("Ember: Take the sextant"))
        self.assertTrue(step.endswith("….") and len(step) <= gw2_tools.STEP_MAX + 2)

    def test_a_sub_collection_follows_its_own(self):
        notes = _achievement(107, "Sunblade I: Hunter's Notes", 2, rewards=(801,))
        self.answer("/v2/achievements/categories", _ok([{"id": 114, "achievements": [101, 102, 103, 104, 107]},
                                                        *CATEGORIES[1:]]))
        self.answer("/v2/achievements", _ok([*ACHIEVEMENTS, notes]))
        self.assertEqual([line.split(" (for")[0] for line in self.section()[1:]], [
            "- Sunblade IV: The Sun", "- Sunblade I: The Experimental Daysword", "- Sunblade I: Hunter's Notes",
            "- Sunblade II: The Perfected Daysword", "- Sunblade III: Dawnblade"])


class TestTheProgressNotRead(CollectionsCase):

    def test_without_the_progression_permission(self):
        self.save(permissions=("account", "builds", "characters", "inventories", "unlocks", "wallet"))
        said = self.plan("Sunblade")
        self.assertEqual(self.section(said), [
            "Collections on the way (your progress was not read):",
            "- Sunblade IV: The Sun (for Gift of Sun)",
            "- Sunblade I: The Experimental Daysword (for Dawnblade)",
            "- Sunblade II: The Perfected Daysword (for Dawnblade)",
            "- Sunblade III: Dawnblade (for Dawnblade)"])
        self.assertEqual(said.splitlines()[-1], "Not searched: your achievement progress (needs the progression "
                                                "permission).")
        self.assertNotIn("/v2/account/achievements", self.paths())
        self.assertNotIn("/v2/items", self.paths())

    def test_a_failed_or_unreadable_answer(self):
        for answer in (httpx.Response(500, json={}), _ok({"id": 101}), httpx.ReadTimeout("slow")):
            self.answer("/v2/account/achievements", answer)
            with self.subTest(answer=answer):
                said = self.plan("Sunblade")
                self.assertEqual(self.section(said)[0], "Collections on the way (your progress was not read):")
                self.assertEqual(said.splitlines()[-1], "ArenaNet could not show your achievement progress just now, "
                                                        "so it was not searched.")


class TestTheIndex(CollectionsCase):

    def test_kept_a_day(self):
        self.plan("Sunblade")
        self.plan("Sunblade")
        self.assertEqual(len(self.sent_to("/v2/achievements/categories")), 1)
        self.assertEqual(self.sent_to("/v2/achievements/categories")[0].url.params["ids"],
                         "114,118,125,173,316,441,453")
        until, found, whole = gw2_tools._COLLECTIONS
        self.assertTrue(whole)
        self.assertAlmostEqual(until - time.monotonic(), gw2_tools._NAMES_TTL_S, delta=60)
        gw2_tools._COLLECTIONS = (time.monotonic() - 1, found, whole)
        self.plan("Sunblade")
        self.assertEqual(len(self.sent_to("/v2/achievements/categories")), 2)

    def test_one_missing_is_said_and_asked_again_soon(self):
        self.answer("/v2/achievements", _ok(ACHIEVEMENTS[1:]))
        said = self.plan("Sunblade").splitlines()
        self.assertEqual(said[-2:], [gw2_tools.COLLECTIONS_SOME, SOURCE])
        self.assertNotIn("- Sunblade I: The Experimental Daysword", "\n".join(said))
        until, _, whole = gw2_tools._COLLECTIONS
        self.assertFalse(whole)
        self.assertAlmostEqual(until - time.monotonic(), gw2_tools.COLLECTIONS_RETRY_S, delta=60)
        # One answered but unusable is not missing.
        gw2_tools._COLLECTIONS = None
        self.answer("/v2/achievements", _ok([*ACHIEVEMENTS[1:], {"id": 101, "name": "Broken"}]))
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, self.plan("Sunblade"))
        # Nor is one a category lists in a shape it can't read.
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, self.plan("Sunblade"))

    def test_a_category_missing(self):
        self.answer("/v2/achievements/categories", _ok(CATEGORIES[1:]))
        said = self.plan("Sunblade").splitlines()
        self.assertEqual(said[-2], gw2_tools.COLLECTIONS_SOME)
        self.assertIn("- Banner: Raid Victories (for Banner): 0 of 25 done; it repeats.", self.plan("Banner").splitlines())

    def test_none_listed(self):
        for answer in (httpx.Response(500, json={}), httpx.ReadTimeout("slow")):
            gw2_tools._COLLECTIONS = None
            self.answer("/v2/achievements/categories", answer)
            with self.subTest(answer=answer):
                said = self.plan("Sunblade").splitlines()
                self.assertEqual(said[-2:], [gw2_tools.COLLECTIONS_NONE, SOURCE])
                self.assertNotIn("Collections on the way:", said)
                self.assertIsNone(gw2_tools._COLLECTIONS)   # asked again next time
        for answer in (_ok({"id": 114}), _ok([5, {"id": 999, "achievements": [101]}])):
            gw2_tools._COLLECTIONS = None
            self.answer("/v2/achievements/categories", answer)
            with self.subTest(answer=answer):
                self.assertEqual(self.plan("Sunblade").splitlines()[-2], gw2_tools.COLLECTIONS_NONE)
        self.answer("/v2/achievements/categories", _ok(CATEGORIES))
        gw2_tools._COLLECTIONS = None
        self.answer("/v2/achievements", httpx.Response(500, json={}))
        self.assertEqual(self.plan("Sunblade").splitlines()[-2], gw2_tools.COLLECTIONS_NONE)

    def test_a_batch_arenanet_drops(self):
        """ArenaNet's random 404: get_many leaves the batch out, so the index
        lacks them all, and says so."""
        self.answer("/v2/achievements", httpx.Response(404, json={"text": "all ids provided are invalid"}))
        said = self.plan("Sunblade").splitlines()
        self.assertEqual(said[-2], gw2_tools.COLLECTIONS_NONE)


def _beneath():
    """A turn whose reply is read: what the executor shows beneath it."""
    flags = _Flags()
    flags.gw2_beneath = []
    return flags


class TestShownBeneathHisReply(LegendaryCase):
    """Gemma 4, its thinking off, gave the Incinerator's 55 lines in four
    sentences, and 7 items of about 30 when asked for a full list (plan 18,
    M9's live trial); told to give every line, it still cut the plan. The
    plan goes beneath his reply (turn_flags.gw2_beneath), and the model is
    told so."""

    def test_kept_to_show_and_the_model_told(self):
        flags = _beneath()
        said = self.plan("sunblade", flags, raw=True)
        self.assertTrue(said.startswith(f"{gw2_tools.BENEATH}\nWhat Sunblade takes"), said)
        self.assertEqual(said.count(gw2_tools.BENEATH), 1)
        self.assertEqual(flags.gw2_beneath, [said.removeprefix(f"{gw2_tools.BENEATH}\n")])
        self.assertNotIn(gw2_tools.BENEATH, flags.gw2_beneath[0])
        self.plan("sunblade", flags)                    # each plan built, the executor shows once
        self.assertEqual(len(flags.gw2_beneath), 2)

    def test_not_where_his_reply_is_only_spoken(self):
        """The desk, /voice on Discord, a reminder, which leave gw2_beneath
        None: the model has the plan to answer from, and is told nothing of
        it."""
        whole = self.plan("sunblade", _beneath())
        for flags in (None, _Flags(), "not a list"):
            with self.subTest(flags=flags):
                if isinstance(flags, str):
                    flags, kept = _Flags(), flags
                    flags.gw2_beneath = kept
                self.assertEqual(self.plan("sunblade", flags, raw=True), whole)

    def test_coin_held_and_needed_kept_apart(self):
        """Coin in words has commas of its own: 3 gold, 25 silver, 7 copper."""
        self.answer("/v2/account/bank", _ok([{"id": 77302, "count": 3}, {"id": 4, "count": 1}]))
        self.answer("/v2/account/wallet", _ok([{"id": 1, "value": 32507}]))
        self.assertIn("- 1 gold, 74 silver, 93 copper (5 gold needed; 3 gold, 25 silver, 7 copper held)",
                      self.plan("Sunblade").splitlines())

    def test_the_command_shows_the_plan_itself(self):
        flags = _beneath()
        said = gw2_tools.legendary("discord-1", {"metadata": {"turn_flags": flags}}, "sunblade",
                                   called="/gw2 legendary")
        self.assertNotIn(gw2_tools.BENEATH, said)
        self.assertEqual(said, self.plan("sunblade"))
        self.assertEqual(flags.gw2_beneath, [])

    def test_not_before_what_is_no_plan(self):
        flags = _beneath()
        self.assertFalse(self.plan("blade", flags, raw=True).startswith(gw2_tools.BENEATH))
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade", flags, raw=True), "You hold Sunblade already.")
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 1, "count": 1}]))
        self.assertEqual(self.plan("sunblade", flags, raw=True), "Sunblade is yours already: it is in your "
                                                                "legendary armory.")
        self.assertEqual(flags.gw2_beneath, [])


class TestTheTool(LegendaryCase):

    def test_it_takes_a_name_and_a_weight(self):
        made = gw2_tools.make_gw2_tools("discord-1")
        self.assertEqual(made["gw2_legendary"][1], gw2_tools.LEGENDARY_LINE)
        self.assertEqual(set(made["gw2_legendary"][0].args), {"name", "weight"})
        self.assertIn("gw2_goal", made)
        self.assertEqual(made["gw2_legendary"][0].args["weight"]["anyOf"][0]["enum"], ["light", "medium", "heavy"])
        self.assertIn("gw2_legendary", gw2_tools.NAMES)
        self.assertIn("gw2_legendary", mister_fritz.TOOL_NOTICES)

    def test_a_weight_it_cannot_use_is_none_never_a_refused_call(self):
        """A weight of "not applicable" was refused once, and the model
        made its answer up rather than call again."""
        seen = []
        made = gw2_tools.make_gw2_tools("discord-1")
        with patch.object(gw2_tools, "legendary", lambda user, config, name, weight: seen.append(weight) or "said"), \
                patch.object(gw2_tools, "goal", lambda user, config, name, weight, clear: seen.append(weight) or "said"):
            for tool_name in ("gw2_legendary", "gw2_goal"):
                tool = made[tool_name][0]
                for said, meant in (("not applicable", None), ("none", None), ("", None), (None, None), (3, None),
                                    (["heavy"], None), ("light or heavy", None), ("heavy", "heavy"),
                                    (" Heavy ", "heavy"), ("Heavy armor", "heavy"), ("Light-weight", "light"),
                                    ("MEDIUM", "medium"), ("(heavy)", "heavy"), ("heavy.", "heavy"),
                                    ("not heavy", None), ("non-heavy", None), ("no weight", None)):
                    with self.subTest(tool=tool_name, weight=said):
                        seen.clear()
                        self.assertEqual(tool.invoke({"name": "Sunblade", "weight": said}), "said")
                        self.assertEqual(seen, [meant])
                # Still offered as the three.
                self.assertEqual(tool.tool_call_schema.model_json_schema()["properties"]["weight"]["anyOf"][0]["enum"],
                                 ["light", "medium", "heavy"])

    def test_never_past_the_cap_and_what_comes_after_is_kept(self):
        most = 300 + len(gw2_tools.BENEATH) + 1         # as much room for the plan as before it
        flags = _beneath()
        with patch.object(gw2_tools, "LEGENDARY_MAX_CHARS", most):
            said = self.plan("sunblade", flags, raw=True)
        self.assertLessEqual(len(said), most)
        self.assertTrue(said.startswith(f"{gw2_tools.BENEATH}\nWhat Sunblade takes"), said)
        self.assertTrue(said.endswith(f"{gw2_tools._CUT}\n{gw2_tools.ROUGH_NOTE}\n{SOURCE}"), said)
        # Beneath his reply, as cut for the model.
        self.assertEqual(flags.gw2_beneath, [said.removeprefix(f"{gw2_tools.BENEATH}\n")])

    def test_a_plan_has_a_cap_of_its_own(self):
        """Other tools' MAX_CHARS is not a plan's."""
        whole = self.plan("sunblade")
        with patch.object(gw2_tools, "MAX_CHARS", 300):
            self.assertEqual(self.plan("sunblade"), whole)
        self.assertGreater(len(whole), 300)
        self.assertNotIn(gw2_tools._CUT, whole)

    def test_too_long_the_middle_steps_go_first(self):
        whole = self.plan("sunblade", raw=True)
        made = whole.splitlines()[whole.splitlines().index(gw2_tools.MAKE_HEADING) + 1:-2]
        with patch.object(gw2_tools, "LEGENDARY_MAX_CHARS", len(whole) - 1):
            said = self.plan("sunblade").splitlines()
        self.assertIn(gw2_tools.MAKE_HEADING, said)
        self.assertEqual(said[-3], made[-1])         # the legendary's own step
        self.assertIn(made[0], said)                  # the next to do
        # Its line is longer than a short step, so one left out may not do.
        self.assertTrue(any(ln.endswith("between these, left out to fit") for ln in said), said)
        self.assertNotIn(gw2_tools._CUT.strip(), "\n".join(said))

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


# Armor (plans/16, L4), id: (name, weight, slot). 43, a coat, is "Sublime",
# in its set all the same; 81 is aquatic, in no set; 82 is medium's one piece.
_PIECES = {
    41: ("Dawn Guard Helm", "Heavy", "Helm"), 42: ("Dawn Guard Pauldrons", "Heavy", "Shoulders"),
    43: ("Sublime Dawn Guard Breastplate", "Heavy", "Coat"), 44: ("Dawn Guard Gauntlets", "Heavy", "Gloves"),
    45: ("Dawn Guard Tassets", "Heavy", "Leggings"), 46: ("Dawn Guard Greaves", "Heavy", "Boots"),
    51: ("Mistforged Dawn Guard Helm", "Heavy", "Helm"), 52: ("Mistforged Dawn Guard Pauldrons", "Heavy", "Shoulders"),
    53: ("Mistforged Dawn Guard Breastplate", "Heavy", "Coat"), 54: ("Mistforged Dawn Guard Gauntlets", "Heavy", "Gloves"),
    55: ("Mistforged Dawn Guard Tassets", "Heavy", "Leggings"), 56: ("Mistforged Dawn Guard Greaves", "Heavy", "Boots"),
    61: ("Dawn Guard Cowl", "Light", "Helm"), 62: ("Dawn Guard Mantle", "Light", "Shoulders"),
    63: ("Dawn Guard Vestments", "Light", "Coat"), 64: ("Dawn Guard Gloves", "Light", "Gloves"),
    65: ("Dawn Guard Pants", "Light", "Leggings"), 66: ("Dawn Guard Shoes", "Light", "Boots"),
    71: ("Dusk Light Crown", "Light", "Helm"), 72: ("Dusk Light Mantle", "Light", "Shoulders"),
    73: ("Dusk Light Regalia", "Light", "Coat"), 74: ("Dusk Light Gloves", "Light", "Gloves"),
    75: ("Dusk Light Pants", "Light", "Leggings"), 76: ("Dusk Light Shoes", "Light", "Boots"),
    81: ("Aquahelm of the Tide", "Heavy", "HelmAquatic"), 82: ("Lone Mask", "Medium", "Helm"),
}


def _with_armor(data):
    for i, (name, _, _) in _PIECES.items():
        data["items"][str(i)] = name
        data["targets"].append(i)
        data["recipes"].append({"output": i, "source": "forge", "count": 1, "route": True,
                                "ingredients": [_item(47, 1), _item(10, 5)]})
    data["items"]["47"] = "Gift of the Guard"
    data["stored"].append(47)


SETS = _changed(_with_armor)
_DETAILS = ([{"id": i, "type": "Armor", "details": {"type": slot, "weight_class": weight}}
             for i, (_, weight, slot) in _PIECES.items()]
            + [{"id": i, "type": "Weapon", "details": {"type": "Sword"}} for i in PLAN["targets"]])


def _pieces(*ids):
    return [gw2_legendary.Piece(i, _PIECES[i][1], _PIECES[i][2]) for i in ids]


class TestTheSets(unittest.TestCase):

    def test_by_name_then_weight_each_in_the_slots_order(self):
        pieces = [*_pieces(*reversed(list(_PIECES))), gw2_legendary.Piece(999, "Heavy", "Helm"),  # 999: no name
                  gw2_legendary.Piece(61, "Heavy", "HelmAquatic")]  # an aquatic helm with the set's words: in none
        self.assertEqual(gw2_legendary.sets(SETS, pieces), {
            "Dawn Guard": {"Heavy": (41, 42, 43, 44, 45, 46), "Light": (61, 62, 63, 64, 65, 66)},
            "Mistforged Dawn Guard": {"Heavy": (51, 52, 53, 54, 55, 56)},
            "Dusk": {"Light": (71, 72, 73, 74, 75, 76)}})

    def test_a_slot_short_or_doubled_makes_no_set(self):
        short = gw2_legendary.sets(SETS, [p for p in _pieces(*_PIECES) if p.id != 44])
        self.assertEqual((set(short), set(short["Dawn Guard"])), ({"Dawn Guard", "Mistforged Dawn Guard", "Dusk"},
                                                                  {"Light"}))
        doubled = gw2_legendary.sets(SETS, [*_pieces(*_PIECES), gw2_legendary.Piece(61, "Heavy", "Helm")])
        self.assertEqual(set(doubled["Dawn Guard"]), {"Light"})

    def test_a_name_in_two_weights_is_one_set(self):
        def shout(data):
            _with_armor(data)
            for i in range(61, 67):
                data["items"][str(i)] = data["items"][str(i)].replace("Dawn Guard", "DAWN GUARD")
        found = gw2_legendary.sets(_changed(shout), _pieces(*_PIECES))
        self.assertEqual(found["DAWN GUARD"], {"Light": (61, 62, 63, 64, 65, 66), "Heavy": (41, 42, 43, 44, 45, 46)})
        self.assertNotIn("Dawn Guard", found)


class SetsCase(LegendaryCase):
    """SETS as the recipe data, and ArenaNet's details of its targets."""

    def setUp(self):
        super().setUp()
        self.forge = SETS
        self.answer("/v2/items", _ok(_DETAILS))


class TestASet(SetsCase):

    def test_its_weight_is_asked_for_and_nothing_of_the_account_read(self):
        self.assertEqual(self.plan("dawn guard"), "Dawn Guard armor comes in light and heavy: ask again with its weight.")
        self.assertEqual(self.paths(), ["/v2/items"])
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], ",".join(map(str, sorted(SETS.targets))))
        self.assertEqual(self.plan("dawn guard", weight="medium"),
                         "Dawn Guard armor comes in light and heavy: ask again with its weight.")
        self.assertEqual(self.paths(), ["/v2/items"])

    def test_the_set_just_run_with_its_weight(self):
        heavy = self.plan("dawn guard", weight="heavy")
        self.assertNotIn("ask again with its weight", heavy)
        light = self.plan("dawn guard", weight="light")
        self.assertNotIn("ask again with its weight", light)
        self.assertNotEqual(light, heavy)
        flags = _Flags()
        flags.gw2_asked = ("/gw2 legendary", "Dawn Guard", "heavy")
        self.assertEqual(self.plan(None, flags), heavy)
        self.assertEqual(self.plan(None, flags, weight="light"), light)        # a weight given now wins
        flags.gw2_asked = ("/gw2 legendary", "Dawn Guard", None)
        self.assertEqual(self.plan(None, flags, weight="heavy"), heavy)        # none with it: the model's
        self.assertEqual(self.plan(None, flags), self.plan("dawn guard"))      # neither: asked for
        # Its goal another weight: said first, by the set's title.
        self.assertIsNotNone(gw2_store.set_goal("discord-1", "Dawn Guard", "light"))
        flags.gw2_asked = ("/gw2 legendary", "Dawn Guard", "heavy")
        self.assertEqual(self.plan(None, flags), "For the heavy Dawn Guard set, which they just ran /gw2 legendary "
                                                 "for. Their saved goal is the light Dawn Guard set: for that, call "
                                                 "gw2_legendary with its name.\n" + heavy)
        self.assertEqual(self.plan(None, flags, weight="light"), light)        # the goal itself
        # Neither weight, and the goal that set: asked for, nothing said first.
        flags.gw2_asked = ("/gw2 legendary", "dawn guard", None)
        self.assertEqual(self.plan(None, flags), self.plan("dawn guard"))

    def test_the_whole_name_wins_and_several_are_named(self):
        said, found = gw2_tools._legendary_target("dawn guard", " Heavy ")
        self.assertEqual((said, found[1].roots, found[2]),
                         (None, tuple((IT, i) for i in range(41, 47)), "the heavy Dawn Guard set"))
        # Every word, not any: "guard" alone is in both.
        self.assertEqual(gw2_tools._legendary_target("guard mistforged", "heavy")[1][2],
                         "the heavy Mistforged Dawn Guard set")
        self.assertEqual(self.plan("guard", weight="heavy"),
                         "Several armor sets match: Dawn Guard, Mistforged Dawn Guard. Ask by the whole name.")
        with patch.object(gw2_tools, "LEGENDARY_CHOICES", 1):
            self.assertEqual(self.plan("guard"), "Several armor sets match: Dawn Guard, and 1 more. Ask by the whole "
                                                 "name.")

    def test_planned_from_one_pool(self):
        self.answer("/v2/account/bank", _ok([{"id": 47, "count": 3}, {"id": 42, "count": 1}]))
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 44, "count": 1}]))
        self.assertEqual(self.plan("Dawn Guard", weight="heavy").splitlines(), [
            "What the heavy Dawn Guard set takes, beyond what you hold:",
            "Already yours: Dawn Guard Pauldrons (held), Dawn Guard Gauntlets (your legendary armory).",
            "Still to get:",
            "- 1 Gift of the Guard (4 needed; 3 held)",
            "- 20 Ore",
            "Still to make, first to last:",
            "- 1 Dawn Guard Greaves: Mystic Forge",
            "- 1 Dawn Guard Tassets: Mystic Forge",
            "- 1 Sublime Dawn Guard Breastplate: Mystic Forge",
            "- 1 Dawn Guard Helm: Mystic Forge",
            SOURCE])
        self.assertEqual(self.paths(), ["/v2/items", *_ACCOUNT_READS, "/v2/commerce/prices",
                                        "/v2/achievements/categories"])

    def test_too_long_each_piece_left_to_make_keeps_its_step(self):
        """The cut is told how many of the last steps are pieces: those not
        yet the person's."""
        seen = []
        real = gw2_tools._plan_fitted

        def spy(lines, after, most=None, last=1):
            seen.append(last)
            return real(lines, after, most, last)
        with patch.object(gw2_tools, "_plan_fitted", spy):
            self.plan("Dawn Guard", weight="heavy")
            self.answer("/v2/account/legendaryarmory", _ok([{"id": 44, "count": 1}, {"id": 45, "count": 1}]))
            self.plan("Dawn Guard", weight="heavy")
        self.assertEqual(seen, [6, 4])

    def test_one_piece_left_and_none(self):
        self.answer("/v2/account/legendaryarmory", _ok([{"id": i, "count": 1} for i in range(41, 46)]))
        said = self.plan("Dawn Guard", weight="heavy").splitlines()
        self.assertEqual(said[:2], ["What the heavy Dawn Guard set takes, beyond what you hold:",
                                    "Already yours: Dawn Guard Helm (your legendary armory), Dawn Guard Pauldrons "
                                    "(your legendary armory), Sublime Dawn Guard Breastplate (your legendary armory), "
                                    "Dawn Guard Gauntlets (your legendary armory), Dawn Guard Tassets (your legendary "
                                    "armory)."])
        self.assertIn("- 1 Dawn Guard Greaves: Mystic Forge", said)
        self.answer("/v2/account/bank", _ok([{"id": 46, "count": 1}]))
        self.assertEqual(self.plan("Dawn Guard", weight="heavy"),
                         "The heavy Dawn Guard set is yours already: Dawn Guard Helm (your legendary armory), Dawn "
                         "Guard Pauldrons (your legendary armory), Sublime Dawn Guard Breastplate (your legendary "
                         "armory), Dawn Guard Gauntlets (your legendary armory), Dawn Guard Tassets (your legendary "
                         "armory), Dawn Guard Greaves (held).")
        self.assertIsNotNone(gw2_store.set_goal("discord-1", "Dawn Guard", "light"))
        flags = _Flags()
        flags.gw2_asked = ("/gw2 legendary", "Dawn Guard", "heavy")
        self.assertTrue(self.plan(None, flags).startswith(
            "For the heavy Dawn Guard set, which they just ran /gw2 legendary for. Their saved goal is the light Dawn "
            "Guard set: for that, call gw2_legendary with its name.\nThe heavy Dawn Guard set is yours already: "
            "Dawn Guard Helm (your legendary armory)"))

    def test_a_piece_it_cannot_plan(self):
        def stuck(data):
            _with_armor(data)
            data["unreached"]["46"] = "no recipe, vendor or container the walk could read"
            data["recipes"] = [r for r in data["recipes"] if r["output"] != 46]
        self.forge = _changed(stuck)
        self.assertEqual(self.plan("dawn guard", weight="heavy"),
                         "I can't plan the heavy Dawn Guard set: my recipe data, from 12 December 2026, has no "
                         "recipe, vendor or container for Dawn Guard Greaves.")

    def test_the_pieces_unread_are_said_and_not_kept(self):
        for answer in (httpx.Response(500, json={}), _ok(_DETAILS[1:]), _ok("nonsense")):
            with self.subTest(answer=answer):
                self.answer("/v2/items", answer)
                said = self.plan("dawn guard")
                self.assertTrue(said.startswith("Several legendaries match: Dawn Guard Cowl, "), said)
                self.assertTrue(said.endswith(f"Ask by the whole name. {gw2_tools.ARMOR_UNREAD}"), said)
                self.assertIsNone(gw2_tools._ARMOR)
        self.assertEqual(self.plan("dawn guard armor"), "My recipe data (12 December 2026) has no legendary called "
                                                        f"'dawn guard armor'. {gw2_tools.ARMOR_UNREAD}")

    def test_a_weight_or_armor_in_the_name(self):
        for name, weight, title in (("the heavy Dawn Guard armor", None, "the heavy Dawn Guard set"),
                                    ("the legendary Dawn Guard armour set", "heavy", "the heavy Dawn Guard set"),
                                    ("Dusk Light", None, "the light Dusk set"),
                                    ("Dawn Guard Light", "heavy", "the heavy Dawn Guard set"),
                                    ("Dawn Guard heavy light", None, "the heavy Dawn Guard set")):
            with self.subTest(name=name, weight=weight):
                said, found = gw2_tools._legendary_target(name, weight)
                self.assertEqual((said, found[2]), (None, title))
        self.assertEqual(self.plan("heavy armor"), "My recipe data (12 December 2026) has no legendary called "
                                                   f"'heavy armor'. {self.SETS_SAID}")

    SETS_SAID = "The legendary armor sets I can plan: Dawn Guard, Dusk and Mistforged Dawn Guard."

    def test_a_set_it_has_no_name_for_is_told_the_sets_it_has(self):
        """Asked for "the legendary PvP set", Fritz offered three sets of his
        own making. A name that says it is an armor set, or gives a weight,
        and names none, is told the sets there are, by ArenaNet's details;
        a name that says neither is told no more, and nothing is asked."""
        for name in ("The legendary PvP set", "PvP armour", "PvP armor-set", "pvp medium", "heavy pvp"):
            with self.subTest(name=name):
                self.assertEqual(self.plan(name), "My recipe data (12 December 2026) has no legendary called "
                                                  f"{name!r}. {self.SETS_SAID}")
        gw2_tools._ARMOR = None
        self.requests.clear()
        for name in ("the legendary PvP", "Moonblade"):
            with self.subTest(name=name):
                self.assertEqual(self.plan(name), f"My recipe data (12 December 2026) has no legendary called {name!r}.")
        self.assertEqual(self.sent_to("/v2/items"), [])

    def test_the_sets_unread_are_said(self):
        self.answer("/v2/items", httpx.Response(500, json={}))
        self.assertEqual(self.plan("the legendary PvP set"), "My recipe data (12 December 2026) has no legendary called "
                                                             f"'the legendary PvP set'. {gw2_tools.ARMOR_UNREAD}")

    def test_a_fragment_that_matches_more_than_sets_lists_them(self):
        # "e" is in the Mistforged set's name alone, but also in weapons and in pieces of no set.
        self.assertTrue(self.plan("e").startswith("Several legendaries match: "))
        self.assertEqual(len(self.sent_to("/v2/items")), 1)

    def test_the_cost_of_a_set_with_no_currency(self):
        self.answer("/v2/commerce/prices", _ok([{"id": 47, "sells": {"unit_price": 100, "quantity": 9}},
                                                {"id": 10, "sells": {"unit_price": 3, "quantity": 99}}]))
        said = self.plan("dawn guard", weight="heavy").splitlines()
        self.assertEqual(said[said.index("- 30 Ore") + 1],
                         "At the trading post's lowest listings now, the items still to get come to about 6 silver, 90 copper.")

    def test_the_pieces_kept_a_day(self):
        self.answer("/v2/items", _ok([*_DETAILS, 7, {"id": "41", "type": "Armor"},
                                      {"id": 999, "type": "Armor", "details": {"weight_class": "Heavy"}}]))
        self.plan("dawn guard")
        self.plan("dawn guard")
        self.assertEqual(len(self.sent_to("/v2/items")), 1)
        self.assertIn(gw2_legendary.Piece(999, "Heavy", ""), gw2_tools._ARMOR[1])
        later = time.monotonic() + gw2_tools._NAMES_TTL_S + 1
        with patch.object(gw2_tools.time, "monotonic", return_value=later):
            self.plan("dawn guard")
        self.assertEqual(len(self.sent_to("/v2/items")), 2)

    def test_asked_only_when_six_could_make_a_set(self):
        self.assertTrue(self.plan("blade").startswith("Several legendaries match"))   # four
        self.plan("Dawn Guard Helm")                                                  # one, by its whole name
        self.assertEqual(self.sent_to("/v2/items"), [])
        self.assertTrue(self.plan("es").startswith("Several legendaries match"))      # seven, and no set's
        self.assertEqual(len(self.sent_to("/v2/items")), 1)

    def test_set_names_offered_once_their_pieces_are_kept(self):
        dusk = ["Dusk Light Crown", "Dusk Light Gloves", "Dusk Light Mantle", "Dusk Light Pants", "Dusk Light Regalia",
                "Dusk Light Shoes"]
        self.assertEqual(gw2_tools.legendary_names("dusk"), dusk)
        self.assertEqual(self.plan("dusk"), "Dusk armor comes in light: ask again with its weight.")
        self.assertEqual(gw2_tools.legendary_names("dusk"), ["Dusk", *dusk])
        later = time.monotonic() + gw2_tools._NAMES_TTL_S + 1
        with patch.object(gw2_tools.time, "monotonic", return_value=later):
            self.assertEqual(gw2_tools.legendary_names("dusk"), dusk)
        self.assertEqual(len(self.requests), 1)


class TestTheCost(LegendaryCase):

    PRICED = [{"id": 12, "buys": {"unit_price": 40, "quantity": 5}, "sells": {"unit_price": 50, "quantity": 100}},
              {"id": 10, "buys": {"unit_price": 2, "quantity": 9}, "sells": {"unit_price": 3, "quantity": 9999}},
              {"id": 13, "buys": {"unit_price": 900, "quantity": 1}, "sells": {"unit_price": 1000, "quantity": 0}}]

    def cost(self) -> str:
        said = self.plan("sunblade").splitlines()
        return said[said.index("- 1 Spirit of Dawn, no recipe I know of") + 1]

    def test_what_is_still_to_get_at_the_lowest_listings(self):
        # About 33 Coin of the Realm at 50, about 433 Ore at 3.
        self.answer("/v2/commerce/prices", _ok(self.PRICED))
        self.assertEqual(self.cost(), "At the trading post's lowest listings now, the items still to get come to "
                                      "about 29 silver, 49 copper. That leaves out what it doesn't sell (Gift of "
                                      "Battle, Spirit of Dawn) and the currencies above.")
        self.assertEqual(self.sent_to("/v2/commerce/prices")[0].url.params["ids"], "12,14,10,13")

    def test_all_of_it_sold(self):
        self.answer("/v2/commerce/prices", _ok([*self.PRICED[:2], {"id": 13, "sells": {"unit_price": 1, "quantity": 1}},
                                                {"id": 14, "sells": {"unit_price": 2, "quantity": 1}}]))
        self.assertEqual(self.cost(), "At the trading post's lowest listings now, the items still to get come to "
                                      "about 29 silver, 52 copper. That leaves out the currencies above.")
        # Every currency held: none left out.
        self.answer("/v2/account/wallet", _ok([{"id": 1, "value": 50000}, {"id": 23, "value": 301},
                                               {"id": 70, "value": 5}]))
        self.assertEqual(self.cost(), "At the trading post's lowest listings now, the items still to get come to "
                                      "about 29 silver, 52 copper.")

    def test_a_few_it_doesn_t_sell_named(self):
        self.answer("/v2/commerce/prices", _ok([self.PRICED[1]]))
        with patch.object(gw2_tools, "UNSOLD_SHOWN", 2):
            self.assertEqual(self.cost(), "At the trading post's lowest listings now, the items still to get come "
                                          "to about 12 silver, 99 copper. That leaves out what it doesn't sell (Coin "
                                          "of the Realm, Gift of Battle, and 1 more) and the currencies above.")

    def test_none_of_it_sold_is_not_said(self):
        self.answer("/v2/commerce/prices", _ok([self.PRICED[2]]))
        self.assertNotIn("trading post", self.plan("sunblade"))

    def test_a_count_not_whole_is_priced_rounded_up(self):
        plan = gw2_legendary.Plan(wanted={(IT, 10): 2.5}, took={}, goes={}, rough=frozenset())
        self.answer("/v2/commerce/prices", _ok([self.PRICED[1]]))
        self.assertEqual(gw2_tools._cost_lines(FORGE, gw2_legendary.tree(FORGE, 10), plan),
                         ["At the trading post's lowest listings now, the items still to get come to about 9 copper."])

    def test_the_prices_unread(self):
        self.answer("/v2/commerce/prices", httpx.Response(500, json={}))
        self.assertEqual(self.cost(), gw2_tools.COST_UNREAD)

    def test_nothing_to_get_nothing_asked(self):
        self.answer("/v2/account/bank", _ok([{"id": 2, "count": 1}, {"id": 3, "count": 1}, {"id": 4, "count": 1},
                                             {"id": 10, "count": 100}]))
        self.plan("sunblade")
        self.assertEqual(self.sent_to("/v2/commerce/prices"), [])


class TestEachStepSaysWhatToDo(unittest.TestCase):
    """The other way round a loop is put as what to do, never as done."""

    def test_the_other_way(self):
        self.assertEqual(gw2_tools._ALSO, {"craft": "craft from", "forge": "forge from",
                                           "vendor": "buy with", "container": "open"})


class TestAPlanTooLong(unittest.TestCase):
    """_plan_fitted: steps go from the middle of what is still to make, the
    fewest that fit, the later ones kept by one more."""

    HEAD = ["What X takes, beyond what you hold:", "Still to get:", "- 5 Ore"]
    AFTER = ["From my recipe data."]

    def plan(self, n=10):
        steps = [f"- {i} Part {i:02d}: buy" for i in range(1, n + 1)]
        return self.HEAD + [gw2_tools.MAKE_HEADING] + steps, steps

    def size(self, lines):
        return len("\n".join(lines + self.AFTER))

    def test_whole_when_it_fits(self):
        lines, _ = self.plan()
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, self.size(lines)),
                         "\n".join(lines + self.AFTER))

    def test_the_fewest_from_the_middle(self):
        lines, steps = self.plan()
        for short in (1, 40, 70):          # all but the first and the last save 88
            most = self.size(lines) - short
            with self.subTest(most=most):
                said = gw2_tools._plan_fitted(lines, self.AFTER, most)
                self.assertLessEqual(len(said), most)
                got = said.splitlines()
                self.assertEqual(got[:4], self.HEAD + [gw2_tools.MAKE_HEADING])
                self.assertEqual(got[-1], self.AFTER[0])
                [between] = [ln for ln in got if "left out to fit" in ln]
                gone = int(between.split("…")[1].split()[0])
                kept = got[4:-1]
                at = kept.index(between)
                self.assertEqual(kept[:at], steps[:at])
                self.assertEqual(kept[at + 1:], steps[len(steps) - len(kept[at + 1:]):])
                self.assertEqual(at + 1 + gone + len(kept[at + 1:]), len(steps) + 1)
                self.assertIn(len(kept[at + 1:]) - at, (0, 1))          # the later ones by one more
                # One fewer gone would not have fitted.
                front = (len(steps) - gone + 1) // 2
                fewer = self.HEAD + [gw2_tools.MAKE_HEADING] + steps[:front] + [gw2_tools._between(gone - 1)] \
                    + steps[front + gone - 1:]
                if gone > 1:
                    self.assertGreater(self.size(fewer), most)

    def test_a_cut_that_fits_exactly_is_taken(self):
        lines, steps = self.plan()
        front = (len(steps) - 3) // 2
        tried = self.HEAD + [gw2_tools.MAKE_HEADING] + steps[:front] + [gw2_tools._between(3)] + steps[front + 3:]
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, self.size(tried)),
                         "\n".join(tried + self.AFTER))

    def test_one_step_or_many(self):
        self.assertEqual(gw2_tools._between(1), "- …1 more step between these, left out to fit")
        self.assertEqual(gw2_tools._between(12), "- …12 more steps between these, left out to fit")

    def test_the_first_and_the_last_always_stay(self):
        lines, steps = self.plan()
        least = self.HEAD + [gw2_tools.MAKE_HEADING, steps[0], gw2_tools._between(len(steps) - 2), steps[-1]]
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, self.size(least)), "\n".join(least + self.AFTER))
        # Shorter than that, it is cut from its end.
        most = self.size(least) - 1
        said = gw2_tools._plan_fitted(lines, self.AFTER, most)
        self.assertEqual(said, gw2_tools._fitted(lines, self.AFTER, most))
        self.assertTrue(said.endswith(f"{gw2_tools._CUT}\n{self.AFTER[0]}"), said)

    def test_each_piece_s_own_last_step_stays(self):
        """A set's pieces are its last steps: none goes in the cut."""
        lines, steps = self.plan(12)
        least = self.HEAD + [gw2_tools.MAKE_HEADING, steps[0], gw2_tools._between(7)] + steps[-4:]
        for most in (self.size(lines) - 1, self.size(lines) - 40, self.size(least)):
            with self.subTest(most=most):
                said = gw2_tools._plan_fitted(lines, self.AFTER, most, last=4).splitlines()
                self.assertTrue(any("left out to fit" in ln for ln in said), said)
                self.assertEqual(said[-5:-1], steps[-4:])
                self.assertEqual(said[4], steps[0])
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, self.size(least), last=4),
                         "\n".join(least + self.AFTER))
        # Cut gently, the rest are still split evenly, the later by one more.
        said = gw2_tools._plan_fitted(lines, self.AFTER, self.size(lines) - 1, last=4).splitlines()[4:-1]
        [at] = [i for i, ln in enumerate(said) if "left out to fit" in ln]
        self.assertEqual(said[:at], steps[:at])
        self.assertEqual(len(said) - 1 - at - at, 1)

    def test_two_steps_too_long_are_cut_from_their_end(self):
        lines, steps = self.plan(2)
        most = self.size(lines) - 1
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, most), gw2_tools._fitted(lines, self.AFTER, most))

    def test_with_nothing_to_make_as_ever(self):
        lines = self.HEAD + [f"- {i} Ore" for i in range(40)]
        self.assertEqual(gw2_tools._plan_fitted(lines, self.AFTER, 200), gw2_tools._fitted(lines, self.AFTER, 200))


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

    def test_each_series_leads_to_its_precursor(self):
        """Names and rewards as ArenaNet gave them on 13 December 2026."""
        def linked(name, *achievements):
            [target] = [i for i in gw2_legendary.match(self.forge, name) if self.forge.name(i) == name]
            return _linked(self.forge, target, [gw2_legendary.Achievement(n, a, 1, frozenset(r), ())
                                                for n, (a, r) in enumerate(achievements)])
        self.assertEqual(linked("Twilight", ("Twilight I: The Experimental Nightsword", {74838}),
                                ("Twilight III: Dusk", {76511})),
                         {"Dusk": ["Twilight I: The Experimental Nightsword", "Twilight III: Dusk"]})
        self.assertEqual(linked("Astralaria", ("Astralaria I: The Device", {74236}),
                                ("Astralaria III: The Mechanism", {73885}), ("Astralaria IV: The Cosmos", {72083})),
                         {"The Mechanism": ["Astralaria I: The Device", "Astralaria III: The Mechanism"],
                          "Gift of the Cosmos": ["Astralaria IV: The Cosmos"]})
        gift = next(i for i, n in self.forge.items.items() if n == "Gift of Family")
        family = gw2_legendary.Achievement(2974, "Chuka and Champawat IV: A Nontraditional Family", 9,
                                           frozenset({gift}), (gw2_legendary.Step("Item", 78246, ""),))
        book = gw2_legendary.Achievement(2913, "Chuka and Champawat IV: Baby Book", 15, frozenset({78246}), ())
        tigris = gw2_legendary.Achievement(2922, "Chuka and Champawat III: Tigris", 20, frozenset({78480}), ())
        [chuka] = gw2_legendary.match(self.forge, "Chuka and Champawat")
        self.assertEqual({gw2_tools._part(self.forge, k): [a.name for a in v] for k, v in gw2_legendary.links(
            self.forge, gw2_legendary.tree(self.forge, chuka), [book, tigris, family]).items()},
            {"Gift of Family": ["Chuka and Champawat IV: A Nontraditional Family", "Chuka and Champawat IV: Baby Book"],
             "Tigris": ["Chuka and Champawat III: Tigris"]})
        self.assertEqual(linked("Klobjarne Geirr", ("Klobjarne Geirr: Journey of the Claw", ()),
                                ("Klobjarne Geirr: Janthir Spear Kills", {103766})),
                         {"Klobjarne Geirr": ["Klobjarne Geirr: Journey of the Claw"],
                          "Memory of the Bearkin's Hunts": ["Klobjarne Geirr: Janthir Spear Kills"]})

    def test_what_is_still_to_make_says_what_to_do(self):
        """A player who held other parts, but no Gift of Reality, was told
        "1 Gift of Reality: bought" (a vendor's), and Fritz said it back as
        his. Held, it is named as held, and not to make."""
        [stars] = [i for i in gw2_legendary.match(self.forge, "Wages of Stars")
                   if self.forge.name(i) == "Wages of Stars"]
        tree = gw2_legendary.tree(self.forge, stars)
        reality = next(i for i, n in self.forge.items.items() if n == "Gift of Reality")
        clover = (IT, 19675)
        self.assertIn(clover, tree.order)

        def said(held):
            lines, _ = gw2_tools._plan_lines(self.forge, tree, gw2_legendary.net(tree, held), wallet=True,
                                             learned=None, unused=[])
            made = lines[lines.index("Still to make, first to last:") + 1:]
            return [ln for ln in lines if ln.startswith("Held toward it")], made

        held, made = said({clover: 52})
        self.assertEqual(held, ["Held toward it: 52 Mystic Clover."])
        self.assertIn("- 1 Gift of Reality: buy", made)
        self.assertIn("- 1 Wages of Stars: Mystic Forge", made)
        held, made = said({clover: 52, (IT, reality): 1})
        self.assertEqual(held, ["Held toward it: 1 Gift of Reality, 52 Mystic Clover."])
        self.assertFalse(any("Gift of Reality" in ln for ln in made))

    # The longest a price line can be: the most it leaves out by name.
    COST = [f"At the trading post's lowest listings now, the items still to get come to about 9,999 gold, 99 silver, "
            f"99 copper. That leaves out what it doesn't sell ({', '.join(['Gift of a Long Name'] * gw2_tools.UNSOLD_SHOWN)}, "
            f"and 12 more) and the currencies above."]

    def answer(self, *targets, title=None):
        tree = gw2_legendary.tree(self.forge, *targets)
        lines, after = gw2_tools._plan_lines(self.forge, tree, gw2_legendary.net(tree, {}), wallet=True,
                                             learned=frozenset(), unused=[], costs=self.COST, title=title)
        return tree, lines, after

    def test_every_plan_fits_whole_and_cut_keeps_its_first_and_last_step(self):
        """Planned from nothing, every recipe not learned, and the longest
        price line: every one fits LEGENDARY_MAX_CHARS, with room for its
        collections. Held to the old 3,000, each cut keeps its next step and
        the legendary's own."""
        cut = 0
        for target in self.forge.targets - set(self.forge.unreached):
            with self.subTest(target=target):
                _, lines, after = self.answer(target)
                whole = "\n".join(lines + after)
                self.assertLessEqual(len(whole), gw2_tools.LEGENDARY_MAX_CHARS - 1500)
                self.assertEqual(gw2_tools._plan_fitted(lines, after), whole)
                short = gw2_tools._plan_fitted(lines, after, 3000)
                self.assertLessEqual(len(short), 3000)
                if gw2_tools._CUT.strip() in short:    # its lists alone too long for the least cut
                    self.assertEqual(short, gw2_tools._fitted(lines, after, 3000))
                elif short != whole:
                    cut += 1
                    first = lines[lines.index(gw2_tools.MAKE_HEADING) + 1]
                    self.assertIn(first, short.splitlines())
                    self.assertIn(lines[-1], short.splitlines())
        self.assertGreater(cut, 20)

    def test_a_set_fits_and_each_piece_s_last_step_stays(self):
        """A set by its pieces' names (ArenaNet names the sets themselves):
        whole in LEGENDARY_MAX_CHARS, and, cut hard, still each piece's own
        Mystic Forge."""
        pieces = [t for t in self.forge.targets - set(self.forge.unreached)
                  if self.forge.name(t).startswith("Obsidian Heavy")]
        self.assertEqual(len(pieces), 6)
        tree, lines, after = self.answer(*pieces, title="the Obsidian heavy set")
        self.assertLessEqual(len("\n".join(lines + after)), gw2_tools.LEGENDARY_MAX_CHARS - 1500)
        self.assertEqual(len(tree.roots), 6)
        at = lines.index(gw2_tools.MAKE_HEADING) + 1
        steps = lines[at:]
        least = lines[:at] + [steps[0], gw2_tools._between(len(steps) - 7)] + steps[-6:]
        short = gw2_tools._plan_fitted(lines, after, len("\n".join(least + after)) + 20,
                                       last=len(tree.roots)).splitlines()
        self.assertIn(gw2_tools._between(len(steps) - 7), short)
        finals = lines[-6:]
        self.assertEqual(sorted(ln.split(":")[0] for ln in finals),
                         sorted(f"- 1 {self.forge.name(p)}" for p in pieces))
        for ln in finals:
            self.assertIn(ln, short)

    def test_its_loops_are_cut_at_the_item_first_needed(self):
        tree = gw2_legendary.tree(self.forge, 30689)
        self.assertEqual(tree.cut, frozenset())
        cut = {gw2_tools._part(self.forge, k) for t in self.forge.targets - set(self.forge.unreached)
               for k in gw2_legendary.tree(self.forge, t).cut}
        self.assertLessEqual(cut, {"Emblem of the Conqueror", "Emblem of the Avenger", "Grandmaster Mark Shard",
                                   "Box of Grandmaster Marks"})


class TestTheGoal(LegendaryCase):
    """plans/16, L5: a legendary kept in mind, which gw2_legendary answers
    for when it is given no name."""

    def goal(self, flags=None, **args):
        return self.call(self.tool("gw2_goal"), flags, **args)

    def test_saved_by_its_whole_name_and_answered_for(self):
        flags = _Flags()
        self.assertEqual(self.goal(flags, name="  sunblade "),
                         "I shall keep Sunblade in mind as your goal. Ask how far you are from your goal, or use "
                         "/gw2 legendary without a name, and I'll answer for it.")
        self.assertTrue(flags.gw2_ran)
        self.assertEqual((self.requests, self.keys_sent()), ([], []))
        kept = gw2_store.goal("discord-1")
        self.assertEqual((kept.name, kept.weight), ("Sunblade", None))
        self.assertEqual(self.goal(), "Your Guild Wars 2 goal is Sunblade.")
        self.assertEqual(self.requests, [])
        named = self.plan("Sunblade")
        self.assertTrue(named.startswith("What Sunblade takes"))
        for unnamed in (None, "", "   "):
            with self.subTest(name=unnamed):
                self.assertEqual(self.plan(unnamed), named)
        # A weight given with no name is the goal's, not this.
        self.assertEqual(self.plan(None, weight="heavy"), named)

    def test_the_turn_notes_that_it_was_set_or_cleared(self):
        """For a reply that is stopped before he says so (test_by_then)."""
        did = "your Guild Wars 2 goal"
        for args, acts in (({"name": "sunblade"}, [f"set {did}"]), ({}, []), ({"name": "blade"}, []),
                           ({"clear": True}, [f"cleared {did}"]), ({"clear": True}, [])):
            with self.subTest(args=args):
                flags = _Flags()
                flags.did = []
                self.goal(flags, **args)
                self.assertEqual(flags.did, acts)

    def test_one_at_a_time(self):
        self.goal(name="sunblade")
        self.goal(name="banner")
        self.assertEqual(self.goal(), "Your Guild Wars 2 goal is Banner.")
        self.assertTrue(self.plan(None).startswith("What Banner takes"))

    def test_a_name_it_cannot_plan_is_not_saved(self):
        for name, said in (("blade", "Several legendaries match: Sunblade, Sunblade Reborn, Twinblade. Ask by the "
                                     "whole name."),
                           ("unplaced", None), ("twinblade", None), ("sunblade reborn", None),
                           ("nothing like it", None)):
            with self.subTest(name=name):
                answer = self.goal(name=name)
                self.assertEqual(answer, said or self.plan(name))
                self.assertIsNone(gw2_store.goal("discord-1"))
        self.assertEqual(self.keys_sent(), [])

    def test_none_saved(self):
        self.assertEqual(self.goal(), gw2_tools.NO_GOAL_SAVED)
        self.assertEqual(self.goal(clear=True), gw2_tools.NO_GOAL_SAVED)
        self.assertEqual(self.plan(None), gw2_tools.NAME_IT)
        self.assertEqual(self.requests, [])

    def test_the_one_just_run_with_the_command(self):
        """Given no name, just after the person ran /gw2 legendary for one
        (turn_flags.gw2_asked): that one, over a goal saved. With thinking
        off, Gemma 4 was told "Which legendary?" after "this legendary"
        five times in five."""
        named = self.plan("Banner")
        self.assertTrue(named.startswith("What Banner takes"))
        flags = _Flags()
        flags.gw2_asked = ("/gw2 legendary", "banner", None)
        self.assertEqual(self.plan(None, flags), named)
        self.assertTrue(flags.gw2_ran)
        self.goal(name="sunblade")
        goal = self.plan(None)
        self.assertTrue(goal.startswith("What Sunblade takes"))
        # "How far am I from my goal?", asked with no name too, is told the
        # goal is another (the review's finding).
        just = ("For Banner, which they just ran /gw2 legendary for. Their saved goal is Sunblade: for that, call "
                "gw2_legendary with its name.")
        for unnamed in (None, "", "   "):
            with self.subTest(name=unnamed):
                self.assertEqual(self.plan(unnamed, flags), f"{just}\n{named}")
        # What was just run is said first, then what is done with the plan,
        # and neither is shown beneath his reply.
        flags.gw2_beneath = []
        self.assertEqual(self.plan(None, flags, raw=True), f"{just}\n{gw2_tools.BENEATH}\n{named}")
        self.assertEqual(flags.gw2_beneath, [named])
        flags.gw2_beneath = None
        self.assertEqual(self.plan("sunblade", flags), goal)          # a name given wins
        self.assertEqual(self.plan("banner", flags), named)           # nothing said first
        self.goal(name="banner")
        self.assertEqual(self.plan(None, flags), named)               # the goal itself: nothing said first
        # One it can't plan, just run: said first too, by the name run.
        self.goal(name="sunblade")
        flags.gw2_asked = ("/gw2 legendary", "blade", None)
        self.assertEqual(self.plan(None, flags, raw=True), "For “blade”, which they just ran /gw2 legendary for. Their saved "
                                                 "goal is Sunblade: for that, call gw2_legendary with its name.\n"
                                                 "Several legendaries match: Sunblade, Sunblade Reborn, Twinblade. "
                                                 "Ask by the whole name.")
        flags.gw2_asked = ("/gw2 legendary", " SunBlade", None)
        self.assertTrue(self.plan(None, flags).startswith("What Sunblade takes"))
        flags.gw2_asked = ("/gw2 legendary", "banner", None)
        # Another command, or one for their goal, or nothing: the goal.
        for other in (("/gw2 find", "banner", None), ("/gw2 legendary", None, None), None, ("banner",),
                      ["/gw2 legendary", "banner", None]):
            with self.subTest(other=other):
                flags.gw2_asked = other
                self.assertEqual(self.plan(None, flags), goal)
        gw2_store.clear_goal_of("discord-1")
        flags.gw2_asked = ("/gw2 find", "banner", None)
        self.assertEqual(self.plan(None, flags), gw2_tools.NAME_IT)

    def test_cleared(self):
        self.goal(name="sunblade")
        # clear wins over a name given with it.
        self.assertEqual(self.goal(name="twinblade", clear=True), gw2_tools.GOAL_CLEARED)
        self.assertIsNone(gw2_store.goal("discord-1"))
        self.assertEqual(self.plan(None), gw2_tools.NAME_IT)

    def test_cleared_by_the_resolved_id_once(self):
        # The tool's id is resolved already: clear_goal would resolve it again.
        asked = []
        with patch.object(gw2_store, "clear_goal_of", lambda user: asked.append(user) or True):
            self.assertEqual(self.goal(clear=True), gw2_tools.GOAL_CLEARED)
        self.assertEqual(asked, ["discord-1"])

    def test_a_goal_it_can_no_longer_plan(self):
        gw2_store.set_goal("discord-1", "Gone Blade")
        self.assertEqual(self.goal(), "Your Guild Wars 2 goal is Gone Blade.")
        self.assertEqual(self.plan(None), self.plan("Gone Blade"))
        self.assertEqual(self.keys_sent(), [])

    def test_only_for_somebody_gw2_legendary_serves(self):
        self.save(permissions=("account", "wallet"))
        tool = gw2_tools.make_gw2_tools("discord-1")["gw2_goal"][0]
        for args in ({"name": "sunblade"}, {}, {"clear": True}):
            with self.subTest(args=args):
                self.assertEqual(self.call(tool, **args), str(gw2_client.ScopeMissing(("inventories",))))
        self.assertIsNone(gw2_store.goal("discord-1"))
        gw2_store.forget("discord-1")
        self.assertEqual(self.call(tool, name="sunblade"), gw2_tools.NO_KEY)
        self.assertEqual(self.requests, [])

    def test_a_key_gone_before_it_is_kept(self):
        with patch.object(gw2_store, "set_goal", return_value=None):
            self.assertEqual(self.goal(name="sunblade"), gw2_tools.NO_KEY)

    def test_the_tool(self):
        made = gw2_tools.make_gw2_tools("discord-1")
        self.assertEqual(made["gw2_goal"][1], gw2_tools.GOAL_LINE)
        self.assertEqual(set(made["gw2_goal"][0].args), {"name", "weight", "clear"})
        self.assertEqual(made["gw2_goal"][0].args["weight"]["anyOf"][0]["enum"], ["light", "medium", "heavy"])
        self.assertIn("gw2_goal", gw2_tools.NAMES)
        self.assertIn("gw2_goal", mister_fritz.TOOL_NOTICES)
        self.assertNotIn("name", made["gw2_legendary"][0].tool_call_schema.model_json_schema().get("required", []))


class TestASetAsTheGoal(SetsCase):

    def test_kept_with_its_weight(self):
        self.assertEqual(self.call(self.tool("gw2_goal"), name="dawn guard"),
                         "Dawn Guard armor comes in light and heavy: ask again with its weight.")
        self.assertIsNone(gw2_store.goal("discord-1"))
        self.assertTrue(self.call(self.tool("gw2_goal"), name="dawn guard", weight="light").startswith(
            "I shall keep the light Dawn Guard set in mind as your goal."))
        self.assertEqual(gw2_store.goal("discord-1").weight, "light")
        self.assertTrue(self.call(self.tool("gw2_goal"), name="heavy dawn guard armor").startswith(
            "I shall keep the heavy Dawn Guard set in mind as your goal."))
        kept = gw2_store.goal("discord-1")
        self.assertEqual((kept.name, kept.weight), ("Dawn Guard", "heavy"))
        self.assertEqual(self.call(self.tool("gw2_goal")), "Your Guild Wars 2 goal is the heavy Dawn Guard set.")
        self.assertEqual(self.plan(None), self.plan("dawn guard", weight="heavy"))
        self.assertTrue(self.plan(None).startswith("What the heavy Dawn Guard set takes"))


class TestFromTheAchievementIndex(CollectionsCase):
    """The collections read from the achievement index once it is complete
    (plans/21-gw2-achievements.md, A1), and from ArenaNet until then."""

    def asked_for_achievements(self) -> list[str]:
        return [p for p in self.paths() if p in ("/v2/achievements", "/v2/achievements/categories")]

    def test_read_from_the_index_once_complete(self):
        said = self.plan("Sunblade")
        gw2_tools._COLLECTIONS = None
        self.requests.clear()
        index_achievements(CATEGORIES, ACHIEVEMENTS)
        self.assertEqual(self.plan("Sunblade"), said)
        self.assertEqual(self.asked_for_achievements(), [])
        self.assertIn("/v2/account/achievements", self.paths())
        self.assertEqual(self.achievements_kicked, [True, True])
        # Never kept beside it: the index is read each time.
        self.assertIsNone(gw2_tools._COLLECTIONS)

    def test_one_missing_from_the_index_is_asked_of_arenanet(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS[1:])
        said = self.plan("Sunblade")
        self.assertIn("- Sunblade I: The Experimental Daysword", said)
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, said)
        self.assertEqual(self.asked_for_achievements(), ["/v2/achievements/categories", "/v2/achievements"])
        # One held but unusable is not missing: the index alone.
        self.requests.clear()
        index_achievements(CATEGORIES, [*ACHIEVEMENTS[1:], {"id": 101, "name": "Broken"}])
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, self.plan("Sunblade"))
        self.assertEqual(self.asked_for_achievements(), [])

    def test_a_category_missing_from_the_index_is_asked_of_arenanet(self):
        index_achievements(CATEGORIES[1:], ACHIEVEMENTS)
        said = self.plan("Sunblade")
        self.assertIn("- Sunblade I: The Experimental Daysword", said)
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, said)

    def test_missing_from_both_the_one_with_more(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS[1:])
        self.answer("/v2/achievements", _ok(ACHIEVEMENTS[2:]))
        said = self.plan("Sunblade").splitlines()
        self.assertEqual(said[-2:], [gw2_tools.COLLECTIONS_SOME, SOURCE])
        self.assertIn("- Sunblade II: The Perfected Daysword (for Dawnblade): 0 of 2 done.", "\n".join(said))
        self.assertNotIn("- Sunblade I: The Experimental Daysword", "\n".join(said))

    def test_missing_from_both_arenanet_s_when_it_has_more(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS[3:])
        self.answer("/v2/achievements", _ok(ACHIEVEMENTS[1:]))
        said = self.plan("Sunblade")
        self.assertIn(gw2_tools.COLLECTIONS_SOME, said)
        self.assertIn("- Sunblade II: The Perfected Daysword", said)
        self.assertNotIn("- Sunblade I: The Experimental Daysword", said)

    def test_the_index_s_part_when_arenanet_cannot_say(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS[1:])
        self.answer("/v2/achievements/categories", httpx.Response(503, json={"text": "busy"}))
        said = self.plan("Sunblade")
        self.assertIn(gw2_tools.COLLECTIONS_SOME, said)
        self.assertIn("- Sunblade II: The Perfected Daysword", said)

    def test_arenanet_s_when_whole_though_the_index_has_more(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS[1:])
        self.answer("/v2/achievements/categories", _ok([{"id": c, "achievements": []}
                                                         for c in gw2_tools.LEGENDARY_CATEGORIES]))
        said = self.plan("Sunblade")
        self.assertNotIn(gw2_tools.COLLECTIONS_SOME, said)
        self.assertNotIn("Collections on the way", said)

    def test_an_index_never_completed_asks_arenanet(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS, complete=False)
        self.plan("Sunblade")
        self.assertEqual(self.asked_for_achievements(), ["/v2/achievements/categories", "/v2/achievements"])

    def test_an_index_it_cannot_read_asks_arenanet(self):
        with patch.object(gw2_achievements, "in_categories", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("gw2_tools", "WARNING") as logged:
            said = self.plan("Sunblade")
        self.assertIn("Sunblade I: The Experimental Daysword", said)
        self.assertEqual(logged.output, ["WARNING:gw2_tools:gw2: the achievement index could not be read "
                                         "(OperationalError)"])
        self.assertEqual(self.asked_for_achievements(), ["/v2/achievements/categories", "/v2/achievements"])

    def test_a_job_that_does_not_start_costs_the_answer_nothing(self):
        index_achievements(CATEGORIES, ACHIEVEMENTS)
        with patch.object(gw2_achievements, "kick", side_effect=RuntimeError("can't start new thread")), \
                self.assertLogs("gw2_tools", "WARNING") as logged:
            said = self.plan("Sunblade")
        self.assertIn("Sunblade I: The Experimental Daysword", said)
        self.assertEqual(logged.output, ["WARNING:gw2_tools:gw2: the achievement index's job did not start "
                                         "(RuntimeError)"])


if __name__ == "__main__":
    unittest.main()
