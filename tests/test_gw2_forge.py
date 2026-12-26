"""gw2_forge: the data file of how legendaries are made (plan 16, L1). A
small file of our own, then the rules it must keep, then the real one."""

import copy
import datetime
import json
import os
import tempfile
import unittest
from pathlib import Path

import gw2_forge
from gw2_forge import ForgeDataError

# A legendary (1) from a precursor (2), a gift (3) and 250 of a stored
# material (10); the gift from a vendor, for 200 of a currency (23) and a
# stored material walked all the same (11), which has a random forge result.
GOOD = {
    "about": {"retrieved": "2026-12-12", "licence": "GFDL-1.3-only"},
    "expand": [11],
    "targets": [1, 5],
    "unreached": {"5": "no recipe, vendor or container the walk could read"},
    "items": {"1": "Legendary", "2": "Precursor", "3": "Gift", "5": "Unplaced", "10": "Ore", "11": "Clover",
              "12": "Coin of the realm"},
    "stored": [10, 11],
    "currencies": {"23": "Spirit Shard"},
    "recipes": [
        {"output": 1, "source": "forge", "count": 1, "route": True,
         "ingredients": [{"type": "Item", "id": 2, "count": 1}, {"type": "Item", "id": 3, "count": 1},
                         {"type": "Item", "id": 10, "count": 125}, {"type": "Item", "id": 10, "count": 125}]},
        {"output": 2, "source": "craft", "count": 1, "route": True, "recipe_id": 9001,
         "disciplines": ["Weaponsmith"], "rating": 500, "flags": ["LearnedFromItem"],
         "ingredients": [{"type": "Item", "id": 10, "count": 5}]},
        {"output": 3, "source": "vendor", "count": 1, "route": True,
         "ingredients": [{"type": "Currency", "id": 23, "count": 200}, {"type": "Item", "id": 11, "count": 1}]},
        {"output": 3, "source": "container", "count": 1, "route": False,
         "ingredients": [{"type": "Item", "id": 12, "count": 1}]},
        {"output": 11, "source": "forge", "count": 0.31, "guaranteed": False, "route": True,
         "ingredients": [{"type": "Item", "id": 12, "count": 1}]},
    ],
}


def broken(change):
    data = copy.deepcopy(GOOD)
    change(data)
    return data


class TestAGoodFile(unittest.TestCase):
    def setUp(self):
        self.f = gw2_forge.parse(copy.deepcopy(GOOD))

    def test_it_is_read_whole(self):
        self.assertEqual(self.f.retrieved, datetime.date(2026, 12, 12))
        self.assertEqual(self.f.name(3), "Gift")
        self.assertIsNone(self.f.name(99))
        self.assertEqual(self.f.currencies[23], "Spirit Shard")
        self.assertEqual(self.f.targets, {1, 5})
        self.assertEqual(dict(self.f.unreached), {5: "no recipe, vendor or container the walk could read"})

    def test_each_item_has_one_route_and_its_others(self):
        self.assertEqual(self.f.route(3).source, "vendor")
        self.assertEqual([r.source for r in self.f.others(3)], ["container"])
        self.assertIsNone(self.f.route(10))
        self.assertEqual(self.f.others(10), ())

    def test_an_ingredient_named_twice_is_summed(self):
        ings = self.f.route(1).ingredients
        self.assertEqual([(i.kind, i.id, i.count) for i in ings], [("Item", 2, 1), ("Item", 3, 1), ("Item", 10, 250)])

    def test_a_crafting_recipe_keeps_arenanets_details(self):
        r = self.f.route(2)
        self.assertEqual((r.recipe_id, r.disciplines, r.rating, r.flags), (9001, ("Weaponsmith",), 500, ("LearnedFromItem",)))

    def test_a_random_result_is_an_average(self):
        r = self.f.route(11)
        self.assertEqual((r.count, r.guaranteed), (0.31, False))
        self.assertTrue(self.f.route(1).guaranteed)

    def test_a_stored_material_is_a_leaf_unless_expanded(self):
        self.assertTrue(self.f.leaf(10))
        self.assertFalse(self.f.leaf(11), "expanded: it has a route")
        self.assertTrue(self.f.leaf(5), "no recipe")
        self.assertFalse(self.f.leaf(1))

    def test_it_cannot_be_changed(self):
        with self.assertRaises(TypeError):
            self.f.items[4] = "x"
        with self.assertRaises(TypeError):
            self.f.recipes[4] = ()


class TestABrokenFileIsRefusedWhole(unittest.TestCase):
    CASES = {
        "not a table": lambda d: d.clear() or d.update({"x": 1}),
        "a key missing": lambda d: d.pop("stored"),
        "no date": lambda d: d["about"].pop("retrieved"),
        "a date that isn't one": lambda d: d["about"].update(retrieved="last week"),
        "an item id that isn't one": lambda d: d["items"].update({"0": "Zero"}),
        "an item key with a sign": lambda d: d["items"].update({"+7": "Seven"}),
        "an unnamed item": lambda d: d["items"].update({"7": " "}),
        "a target that isn't an id": lambda d: d["targets"].append(True),
        "unreached, not a target": lambda d: d["unreached"].update({"2": "x"}),
        "unreached, no reason": lambda d: d["unreached"].update({"5": None}),
        "a stored id that is negative": lambda d: d["stored"].append(-1),
        "an ingredient id of zero": lambda d: d["recipes"][0]["ingredients"][0].update(id=0),
        "a stored id of zero": lambda d: d["stored"].append(0),
        "a recipe that isn't a table": lambda d: d["recipes"].append([1]),
        "an unknown recipe key": lambda d: d["recipes"][0].update(note="x"),
        "an output not in items": lambda d: d["recipes"][0].update(output=99),
        "an output that is a bool": lambda d: d["recipes"][0].update(output=True),
        "an unknown source": lambda d: d["recipes"][0].update(source="salvage"),
        "a zero count": lambda d: d["recipes"][0].update(count=0),
        "a NaN count": lambda d: d["recipes"][4].update(count=float("nan")),
        "a bool count": lambda d: d["recipes"][0].update(count=True),
        "an endless count": lambda d: d["recipes"][4].update(count=float("inf")),
        "a guaranteed fraction": lambda d: d["recipes"][4].update(guaranteed=True),
        "guaranteed, not a bool": lambda d: d["recipes"][4].update(guaranteed="no"),
        "a route, not a bool": lambda d: d["recipes"][0].update(route=1),
        "no ingredients": lambda d: d["recipes"][0].update(ingredients=[]),
        "an ingredient short a key": lambda d: d["recipes"][0]["ingredients"][0].pop("count"),
        "an ingredient of an unknown type": lambda d: d["recipes"][0]["ingredients"][0].update(type="GuildUpgrade"),
        "an ingredient not in items": lambda d: d["recipes"][0]["ingredients"][0].update(id=99),
        "a currency not in currencies": lambda d: d["recipes"][2]["ingredients"][0].update(id=99),
        "an ingredient count of zero": lambda d: d["recipes"][0]["ingredients"][0].update(count=0),
        "a recipe that makes itself": lambda d: d["recipes"][0]["ingredients"][0].update(id=1),
        "five forge ingredients": lambda d: d["recipes"][0]["ingredients"].append({"type": "Item", "id": 11, "count": 1})
        or d["recipes"][0]["ingredients"].append({"type": "Item", "id": 12, "count": 1}),
        "a craft without its recipe id": lambda d: d["recipes"][1].pop("recipe_id"),
        "a craft without a rating": lambda d: d["recipes"][1].pop("rating"),
        "a craft without disciplines": lambda d: d["recipes"][1].update(disciplines=[]),
        "a forge recipe with a recipe id": lambda d: d["recipes"][0].update(recipe_id=5),
        "flags that aren't names": lambda d: d["recipes"][1].update(flags=[1]),
        "two routes": lambda d: d["recipes"][3].update(route=True),
        "no route": lambda d: d["recipes"][2].update(route=False),
    }

    def test_each_rule(self):
        for name, change in self.CASES.items():
            with self.subTest(name), self.assertRaises(ForgeDataError):
                gw2_forge.parse(broken(change))

    def test_the_good_file_passes_the_same_rules(self):
        gw2_forge.parse(copy.deepcopy(GOOD))

    def test_four_forge_ingredients_are_allowed(self):
        f = gw2_forge.parse(broken(lambda d: d["recipes"][0]["ingredients"].append({"type": "Item", "id": 11, "count": 1})))
        self.assertEqual(len(f.route(1).ingredients), 4)


class TestLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "gw2_forge.json"

    def test_it_reads_a_file_and_again_once_it_changes(self):
        self.path.write_text(json.dumps(GOOD), encoding="utf-8")
        first = gw2_forge.load(self.path)
        self.assertIs(gw2_forge.load(self.path), first, "read once")
        changed = broken(lambda d: d["about"].update(retrieved="2027-01-02"))
        self.path.write_text(json.dumps(changed), encoding="utf-8")
        st = os.stat(self.path)
        os.utime(self.path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self.assertEqual(gw2_forge.load(self.path).retrieved, datetime.date(2027, 1, 2))

    def test_a_missing_or_unreadable_file_is_refused(self):
        with self.assertRaises(ForgeDataError):
            gw2_forge.load(self.path)
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ForgeDataError):
            gw2_forge.load(self.path)
        self.path.write_bytes(b"\xff\xfe\x00")
        with self.assertRaises(ForgeDataError):
            gw2_forge.load(self.path)



class TestTheCommittedFile(unittest.TestCase):
    """gw2_data/forge.json, as scripts/build_gw2_forge.py wrote it."""

    def setUp(self):
        self.f = gw2_forge.load()

    def test_it_loads_and_covers_the_armory(self):
        self.assertGreater(len(self.f.targets), 150, "the legendary armory's weapons and armor")
        for t in self.f.targets:
            with self.subTest(item=t):
                self.assertTrue(self.f.route(t) is not None or t in self.f.unreached)
        self.assertLess(len(self.f.unreached), 10)

    def test_its_licence_and_source_are_beside_it(self):
        about = json.loads(gw2_forge.PATH.read_text(encoding="utf-8"))["about"]
        self.assertEqual(about["licence"], "GFDL-1.3-only")
        licence = gw2_forge.PATH.with_name("LICENSE").read_text(encoding="utf-8")
        self.assertIn("GNU Free Documentation License", licence)
        self.assertIn("Version 1.3, 3 November 2008", licence)
        self.assertIn("ArenaNet", licence)

    def test_what_is_bought_by_the_hundred_is_a_leaf(self):
        """Not 500 laurels for the 100 dyes of a Gift of Color, nor 34 guild
        commendations for blueprints."""
        for item in (20323, 42004, 43766):
            with self.subTest(item=self.f.name(item)):
                self.assertTrue(self.f.leaf(item))

    def test_the_offers_of_one_thing_at_one_kind_of_price(self):
        """A Box o' Fun is 80 gems, and five are 320."""
        self.assertEqual([(r.count, r.ingredients[0].count) for r in self.f.offers(20000)], [(1, 80), (5, 320)])
        several = [i for i in self.f.recipes if len(self.f.offers(i)) > 1]
        self.assertEqual(several, [20000])
        self.assertEqual(self.f.offers(1), ())
        crafted = next(i for i in self.f.recipes if self.f.route(i).source == "craft")
        self.assertEqual(self.f.offers(crafted), (self.f.route(crafted),))

    def test_a_known_tree(self):
        # Twilight (30704): Dusk and three gifts in the Mystic Forge, one of
        # them Gift of Fortune's 77 clovers, which come about 0.31 a combine.
        twilight = self.f.route(30704)
        self.assertEqual(twilight.source, "forge")
        self.assertIn(29185, {i.id for i in twilight.ingredients})
        fortune = self.f.route(19626)
        self.assertIn(("Item", 19675, 77), {(i.kind, i.id, i.count) for i in fortune.ingredients})
        clover = self.f.route(19675)
        self.assertFalse(clover.guaranteed)
        self.assertIn(19675, self.f.expand)


if __name__ == "__main__":
    unittest.main()
