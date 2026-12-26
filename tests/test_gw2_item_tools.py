"""gw2_prices and gw2_find_item: plans/15-guild-wars-2.md, G6 (commit 2).

A store of each test's own, ArenaNet behind httpx.MockTransport
(test_gw2_tools.GW2Case), and an item index written straight into fritz.db,
with the index's job stood in for (gw2_items.kick), and the achievement
index's too (gw2_achievements.kick).
"""
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

import gw2_achievements
import gw2_client
import gw2_items
import gw2_store
import gw2_tools
import mister_fritz

from test_gw2_store import _refused  # noqa: E402
from test_gw2_tools import GW2Case, _Flags, _ok  # noqa: E402

_INDEX = {1: "Mystic Coin", 3: "Pile of Mystic Coins", 4: "Mystic Clover", 11: "Glob of Ectoplasm",
          30: "Envoy Helmet", 40: "+9 Agony Infusion", 41: "Superior Rune of the Scholar", 50: "Legendary Sigil of Force", 31: "Envoy Coat", 32: "Twilight", 33: "Bolt", 8932: "20 Slot Invisible Bag",
          **{100 + i: f"Shard {i}" for i in range(7)}}
_TRADEABLE = (1, 4, 11, 33, 100, 101, 102, 103, 104, 105, 106)


class ItemToolsCase(GW2Case):
    """The index above, complete; the job's kick recorded, not run, and the
    achievement index's; prices asked for afresh."""

    def setUp(self):
        super().setUp()
        self.kicked: list[bool] = []
        self.achievements_kicked: list[bool] = []
        for target, name, value in ((gw2_tools, "_PRICES", {}), (gw2_tools, "_ARMORY_ITEMS", None),
                                    (gw2_items, "kick", lambda: self.kicked.append(True) or False),
                                    (gw2_achievements, "kick", lambda: self.achievements_kicked.append(True) or False)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.index(_INDEX, _TRADEABLE)

    def index(self, items, tradeable=(), complete=True):
        with gw2_items._connect() as conn:
            for statement in gw2_items._SCHEMA:
                conn.execute(statement)
            conn.execute("DELETE FROM gw2_items")
            for i, name in items.items():
                conn.execute("INSERT INTO gw2_items (id, name, folded, tradeable, fetched_at) VALUES (?, ?, ?, ?, ?)",
                             (i, name, gw2_items.fold(name), int(i in tradeable), 0.0))
            conn.execute("UPDATE gw2_items_meta SET build = 1, completed_at = ? WHERE id = 1",
                         (datetime.now(timezone.utc).isoformat() if complete else None,))

    def tool(self, name, user="discord-1"):
        row = gw2_store.status(user)
        return gw2_tools.make_gw2_tools(user, row.permissions)[name][0]

    def sent_to(self, path) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]


def _price(item_id, sell=(120, 5000), buy=(100, 7000)):
    return {"id": item_id, "whitelisted": False, "buys": {"unit_price": buy[0], "quantity": buy[1]},
            "sells": {"unit_price": sell[0], "quantity": sell[1]}}


class TestPrices(ItemToolsCase):

    def setUp(self):
        super().setUp()
        self.save()
        self.answer("/v2/commerce/prices", _ok([_price(1), _price(4, sell=(0, 0), buy=(0, 0))]))

    def price(self, flags=None, **args):
        return self.call(self.tool("gw2_prices"), flags, **args)

    def test_an_item_s_prices_from_the_index_and_no_key(self):
        self.assertEqual(self.price(item="mystic coin"),
                         "Mystic Coin: sells from 1 silver, 20 copper each (5,000 listed); buy orders up to 1 silver each "
                         "(7,000 wanted).\nPile of Mystic Coins: not on the Trading Post.")
        [asked] = self.sent_to("/v2/commerce/prices")
        self.assertEqual(asked.url.params["ids"], "1,3")
        self.assertEqual(self.keys_sent(), [])
        self.assertEqual(self.kicked, [True])

    def test_one_that_trades_with_no_price_given(self):
        """Its entry left out of ArenaNet's answer: never "not on the
        Trading Post" of what is."""
        self.answer("/v2/commerce/prices", _ok([_price(33)]))
        self.assertEqual(self.price(item="mystic coin"),
                         "Mystic Coin: ArenaNet gives no price for it just now.\n"
                         "Pile of Mystic Coins: not on the Trading Post.")

    def test_nobody_selling_and_no_buy_orders(self):
        self.assertEqual(self.price(item="Mystic Clover"),
                         "Mystic Clover: nobody is selling it; no buy orders.")

    def test_at_most_five_then_that_others_match(self):
        self.answer("/v2/commerce/prices", _ok([_price(100 + i) for i in range(7)]))
        said = self.price(item="shard").splitlines()
        self.assertEqual([line.split(":")[0] for line in said[:5]], [f"Shard {i}" for i in range(5)])
        self.assertEqual(said[5:], ["Other items match too: ask by the whole name for one of them."])
        [asked] = self.sent_to("/v2/commerce/prices")
        self.assertEqual(asked.url.params["ids"], "100,101,102,103,104")

    def test_kept_two_minutes_listed_or_not(self):
        self.price(item="mystic coin")
        self.price(item="mystic coin")
        self.assertEqual(len(self.sent_to("/v2/commerce/prices")), 1)
        for i in (1, 3):
            at, entry = gw2_tools._PRICES[i]
            gw2_tools._PRICES[i] = (at - gw2_tools.PRICES_TTL_S, entry)
        self.price(item="mystic coin")
        self.assertEqual(len(self.sent_to("/v2/commerce/prices")), 2)
        # One no longer asked about is dropped once old.
        gw2_tools._PRICES[1] = (gw2_tools._PRICES[1][0] - gw2_tools.PRICES_TTL_S, None)
        self.price(item="mystic clover")
        self.assertNotIn(1, gw2_tools._PRICES)

    def test_odd_entries_are_not_prices(self):
        self.answer("/v2/commerce/prices", _ok([{"id": "1", "sells": {}}, "x", {"id": 3, "sells": []},
                                                {"id": 33, "sells": {"unit_price": True, "quantity": 5},
                                                 "buys": {"unit_price": 7, "quantity": -1}}]))
        self.assertEqual(self.price(item="mystic coin"),
                         "Mystic Coin: ArenaNet gives no price for it just now.\n"
                         "Pile of Mystic Coins: nobody is selling it; no buy orders.")
        self.assertEqual(self.price(item="bolt"), "Bolt: nobody is selling it; no buy orders.")

    def test_the_gem_exchange_in_copper(self):
        """The 2019 bot divided a gem count by 10,000: ArenaNet's coins
        quantity is copper, and what it gives back is gems."""
        self.answer("/v2/commerce/exchange/coins", _ok({"coins_per_gem": 4762, "quantity": 21}))
        self.answer("/v2/commerce/exchange/gems", _ok({"coins_per_gem": 1800, "quantity": 720000}))
        self.assertEqual(self.price(gold_to_gems=10), "Buying gems with 10 gold gets 21 gems now, at 47 silver, 62 copper a gem.")
        self.assertEqual(self.sent_to("/v2/commerce/exchange/coins")[0].url.params["quantity"], "100000")
        self.assertEqual(self.price(gems_to_gold=400), "Selling 400 gems gets 72 gold now, at 18 silver a gem.")
        self.assertEqual(self.sent_to("/v2/commerce/exchange/gems")[0].url.params["quantity"], "400")
        self.answer("/v2/commerce/exchange/gems", _ok({"coins_per_gem": 1800, "quantity": 1800}))
        self.assertEqual(self.price(item="mystic clover", gold_to_gems=10, gems_to_gold=1),
                         "Mystic Clover: nobody is selling it; no buy orders.\n"
                         "Buying gems with 10 gold gets 21 gems now, at 47 silver, 62 copper a gem.\n"
                         "Selling 1 gem gets 18 silver now, at 18 silver a gem.")
        self.assertEqual(self.keys_sent(), [])

    def test_amounts_out_of_range_are_refused_before_any_call(self):
        for amount in (-1, gw2_tools.EXCHANGE_MAX + 1):
            with self.subTest(amount=amount):
                self.assertEqual(self.price(gold_to_gems=amount),
                                 "An amount to exchange is a whole number of gold, from 1 to 100,000.")
                self.assertEqual(self.price(gems_to_gold=amount),
                                 "An amount to exchange is a whole number of gems, from 1 to 100,000.")
        self.assertEqual(gw2_tools._priced("", True, 0),
                         "An amount to exchange is a whole number of gold, from 1 to 100,000.")
        self.assertEqual(self.price(), "Name an item, or an amount of gold or gems to exchange.")
        self.assertEqual(self.price(item="  "), "Name an item, or an amount of gold or gems to exchange.")
        self.assertEqual(self.requests, [])
        self.assertEqual(self.kicked, [])
        self.answer("/v2/commerce/exchange/coins", _ok({"coins_per_gem": 4762, "quantity": 21}))
        self.assertIn("gets 21 gems", self.price(gold_to_gems=gw2_tools.EXCHANGE_MAX))
        self.assertEqual(self.sent_to("/v2/commerce/exchange/coins")[0].url.params["quantity"], "1000000000")

    def test_too_few(self):
        self.answer("/v2/commerce/exchange/coins", _refused(400, "too few coins"))
        self.answer("/v2/commerce/exchange/gems", _refused(400, "too few gems"))
        self.assertEqual(self.price(gold_to_gems=1), "ArenaNet will not exchange as little as 1 gold.")
        self.assertEqual(self.price(gems_to_gold=1), "ArenaNet will not exchange as few as 1 gem.")
        self.answer("/v2/commerce/exchange/gems", _ok({"coins_per_gem": 1800, "quantity": 0}))
        self.assertEqual(self.price(gems_to_gold=2), "ArenaNet will not exchange as few as 2 gems.")

    def test_an_answer_that_is_not_a_rate(self):
        for body in ({"quantity": "21", "coins_per_gem": 4762}, {"quantity": 21}, {"quantity": 21, "coins_per_gem": 0},
                     [21]):
            self.answer("/v2/commerce/exchange/coins", _ok(body))
            with self.subTest(body=body), self.assertRaises(gw2_client.Unavailable):
                self.price(gold_to_gems=10)
        self.answer("/v2/commerce/exchange/coins", _refused(400, "ErrBadParam"))
        with self.assertRaises(gw2_client.BadAmount):
            self.price(gold_to_gems=10)

    def test_a_key_arenanet_refuses_just_now_is_no_matter(self):
        """No key is sent, so a try that is due is not claimed, and the
        refusals stand."""
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        before = gw2_store.status("discord-1")
        self.assertIn("Mystic Coin: sells from", self.price(item="mystic coin"))
        after = gw2_store.status("discord-1")
        self.assertEqual((after.fail_count, after.checked_at), (before.fail_count, before.checked_at))

    def test_marked_and_looked_at_again(self):
        flags = _Flags()
        self.price(flags, item="mystic coin")
        self.assertTrue(flags.gw2_ran)
        tool = self.tool("gw2_prices")
        gw2_store.forget("discord-1")
        flags, sent = _Flags(), len(self.requests)
        self.assertEqual(self.call(tool, flags, item="mystic coin"), gw2_tools.NO_KEY)
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(len(self.requests), sent)

    def test_how_long_goes_to_the_log(self):
        with self.assertLogs("gw2_tools", "INFO") as logs:
            self.price(item="mystic coin")
        self.assertRegex(logs.output[-1], r"gw2: gw2_prices ran in \d+\.\d s")

    def test_its_schema_takes_no_key_token_or_user(self):
        self.assertEqual(set(self.tool("gw2_prices").args), {"item", "gold_to_gems", "gems_to_gold"})


class TestAnIndexNotReady(ItemToolsCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=("account", "inventories"))
        self.answer("/v2/commerce/prices", _ok([_price(1)]))

    def test_a_name_it_lacks(self):
        self.assertEqual(self.call(self.tool("gw2_prices"), item="Zojja's Notes"),
                         "I know of no Guild Wars 2 item called \"Zojja's Notes\".")
        self.index(_INDEX, _TRADEABLE, complete=False)
        self.assertEqual(self.call(self.tool("gw2_prices"), item="Zojja's Notes"), gw2_tools.INDEX_BUILDING)
        self.assertEqual(self.call(self.tool("gw2_find_item"), name="zojja"), gw2_tools.INDEX_BUILDING)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.kicked, [True, True, True])

    def test_what_it_found_so_far(self):
        self.index(_INDEX, _TRADEABLE, complete=False)
        said = self.call(self.tool("gw2_prices"), item="mystic coin").splitlines()
        self.assertTrue(said[0].startswith("Mystic Coin: sells from"))
        self.assertEqual(said[-1], gw2_tools.INDEX_PARTIAL)
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 4}]))
        self.answer("/v2/account/materials", _ok([]))
        self.answer("/v2/account/inventory", _ok([]))
        said = self.call(self.tool("gw2_find_item"), name="mystic coin").splitlines()
        self.assertEqual(said[:3], ["Mystic Coin: 4 in all", "- Bank: 4", "Held nowhere searched: Pile of Mystic Coins."])
        self.assertEqual(said[3], gw2_tools.INDEX_PARTIAL)

    def test_no_index_at_all(self):
        with gw2_items._connect() as conn:
            conn.execute("DROP TABLE gw2_items")
        self.assertEqual(self.call(self.tool("gw2_prices"), item="mystic coin"), gw2_tools.INDEX_BUILDING)

    def test_a_job_that_will_not_start_costs_the_answer_nothing(self):
        with patch.object(gw2_items, "kick", side_effect=RuntimeError("can't start new thread")), \
                self.assertLogs("gw2_tools", "WARNING") as logs:
            said = self.call(self.tool("gw2_prices"), item="mystic coin")
        self.assertTrue(said.startswith("Mystic Coin: sells from"))
        self.assertEqual(logs.output, ["WARNING:gw2_tools:gw2: the item index's job did not start (RuntimeError)"])

    def test_only_an_item_asked_about_starts_the_job(self):
        with patch.object(gw2_items, "kick", wraps=lambda: False) as kick:
            self.call(self.tool("gw2_prices"), gold_to_gems=0)
            kick.assert_not_called()
            self.call(self.tool("gw2_prices"), item="bolt")
            kick.assert_called_once_with()


_FIND_ALL = ("account", "builds", "characters", "inventories", "unlocks")


def _ana(**more):
    return {"name": "Ana", "age": 36000, "level": 80, "race": "Asura", "profession": "Engineer",
            "bags": [{"id": 8932, "size": 20, "inventory": [None, {"id": 1, "count": 2}, {"id": 4, "count": 1}]},
                     None],
            "equipment": [{"id": 30, "slot": "Helm", "location": "Equipped", "upgrades": [41], "infusions": [40, 40]},
                          {"id": 31, "slot": "Coat", "location": "Armory"},
                          {"id": 32, "slot": "WeaponA1", "location": "EquippedFromLegendaryArmory",
                           "infusions": [40]},
                          {"id": 33, "slot": "WeaponB1", "location": "LegendaryArmory"}],
            **more}


class TestFindingAnItem(ItemToolsCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_FIND_ALL)
        self.answer("/v2/account/bank", _ok([None, {"id": 1, "count": 250}, {"id": 1, "count": 3},
                                             {"id": 99, "count": 5}]))
        self.answer("/v2/account/materials", _ok([{"id": 1, "category": 5, "count": 980},
                                                  {"id": 4, "category": 5, "count": 0}]))
        self.answer("/v2/account/inventory", _ok([None, {"id": 1, "count": 1}]))
        self.answer("/v2/characters", _ok([_ana()]))
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 32, "count": 1}, {"id": 33, "count": 2}]))
        self.answer("/v2/legendaryarmory", _ok([{"id": i, "max_count": 1} for i in (32, 33, 50, 51)]))

    def find(self, name, flags=None):
        return self.call(self.tool("gw2_find_item"), flags, name=name)

    def test_where_it_is(self):
        self.assertEqual(self.find("mystic coin"),
                         "Mystic Coin: 1,236 in all\n- Bank: 253\n- Material storage: 980\n"
                         "- Shared inventory slots: 1\n- Ana's bags: 2\n"
                         "Held nowhere searched: Pile of Mystic Coins.")
        self.assertEqual([r.url.path for r in self.requests],
                         ["/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                          "/v2/account/legendaryarmory"])
        self.assertEqual(self.sent_to("/v2/characters")[0].url.params["ids"], "all")
        self.assertEqual(len(self.keys_sent()), 5)
        self.assertEqual(self.kicked, [True])

    def test_items_of_one_name_are_told_apart(self):
        self.index({1: "Mystic Coin", 70: "Gift of Twilight", 71: "Gift of Twilight"})
        said = self.find("gift of twilight")
        self.assertEqual(said, "None of these is held anywhere searched: Gift of Twilight (item 70), "
                               "Gift of Twilight (item 71).")
        self.assertEqual(self.find("mystic coin").splitlines()[0], "Mystic Coin: 1,236 in all")

    def test_says_when_more_match_than_it_searched(self):
        self.index({i: f"Bolt Piece {i}" for i in range(100, 100 + gw2_items.FOUND_MAX + 2)})
        said = self.find("bolt piece")
        self.assertIn(f"Other items match too, and only these {gw2_items.FOUND_MAX} were searched: ask by the "
                      "whole name for another.", said)
        self.assertNotIn("Other items", self.find("mystic coin"))
        # Exactly as many as are searched: none other.
        self.index({i: f"Bolt Piece {i}" for i in range(100, 100 + gw2_items.FOUND_MAX)})
        self.assertNotIn("Other items", self.find("bolt piece"))

    def test_gear_worn_or_in_another_tab_and_the_legendary_armory(self):
        self.assertEqual(self.find("envoy"), "Envoy Coat: 1 in all\n- Ana's equipment: 1\n"
                                             "Envoy Helmet: 1 in all\n- Ana's equipment: 1")
        # A piece from the armory is counted there, worn or not.
        self.assertEqual(self.find("twilight"), "Twilight: 1 in all\n- Legendary armory: 1")
        self.assertEqual(self.find("bolt"), "Bolt: 2 in all\n- Legendary armory: 2")
        # A bag is in the bag slots.
        self.assertEqual(self.find("20 slot invisible bag"), "20 Slot Invisible Bag: 1 in all\n- Ana's bags: 1")

    def test_runes_sigils_and_infusions_slotted_into_gear(self):
        """Counted where the item they are in is. In gear from the legendary
        armory, named and not counted."""
        self.answer("/v2/account/bank", _ok([{"id": 30, "count": 1, "infusions": [40, True, "40"], "upgrades": "x"},
                                             {"id": 99, "count": 1, "upgrades": [41]}]))
        self.assertEqual(self.find("agony infusion"),
                         "+9 Agony Infusion: 3 in all\n- Bank, slotted into gear: 1\n"
                         "- Ana's equipment, slotted into gear: 2\n"
                         "- Also slotted into gear, not counted (the legendary armory may share it between characters and gear): Ana's gear from the legendary armory")
        self.assertEqual(self.find("rune of the scholar"),
                         "Superior Rune of the Scholar: 2 in all\n- Bank, slotted into gear: 1\n"
                         "- Ana's equipment, slotted into gear: 1")

    def test_slotted_only_into_gear_from_the_legendary_armory(self):
        gear = [{"id": 32, "location": "EquippedFromLegendaryArmory", "infusions": [40, 40], "upgrades": ["41"]},
                {"id": 33, "location": "LegendaryArmory", "upgrades": [41, 41]}, {"id": 30, "location": "Equipped"}]
        self.answer("/v2/characters", _ok([_ana(name="Ana", equipment=gear), _ana(name="Bo", equipment=gear[1:]),
                                           _ana(name="Cy", equipment=[{"id": 31, "location": "Armory",
                                                                       "infusions": [40]}])]))
        self.answer("/v2/account/bank", _ok([]))
        self.assertEqual(self.find("agony infusion"),
                         "+9 Agony Infusion: 1 in all\n- Cy's equipment, slotted into gear: 1\n"
                         "- Also slotted into gear, not counted (the legendary armory may share it between characters and gear): Ana's gear from the legendary armory")
        self.assertEqual(self.find("superior rune of the scholar"),
                         "Superior Rune of the Scholar: slotted into gear, not counted (the legendary armory may share it between characters and gear): Ana's gear from the legendary armory, "
                         "Bo's gear from the legendary armory")
        # Without builds, gear is not read at all.
        self.save(permissions=("account", "characters", "inventories"))
        self.assertTrue(self.find("superior rune of the scholar").startswith("None of these is held anywhere"))

    def test_a_legendary_upgrade_is_one_in_the_armory_wherever_it_is_slotted(self):
        """The legendary armory lends a legendary sigil to every piece it is
        slotted into: counted once, there, and where it is slotted named."""
        gear = [{"id": 30, "location": "Equipped", "upgrades": [50]}, {"id": 31, "location": "Armory", "upgrades": [50]}]
        self.answer("/v2/characters", _ok([_ana(equipment=gear)]))
        self.answer("/v2/account/bank", _ok([{"id": 30, "count": 1, "upgrades": [50]}]))
        self.answer("/v2/account/legendaryarmory", _ok([{"id": 50, "count": 1}]))
        expected = ("Legendary Sigil of Force: 1 in all\n- Legendary armory: 1\n"
                    "- Also slotted into gear, not counted (the legendary armory may share it between characters and gear): Bank, Ana's equipment")
        self.assertEqual(self.find("legendary sigil"), expected)
        # The armory's list is public, and asked for once a day.
        self.assertEqual(self.find("legendary sigil"), expected)
        self.assertEqual(len(self.sent_to("/v2/legendaryarmory")), 1)
        self.assertEqual(self.sent_to("/v2/legendaryarmory")[0].headers.get("Authorization"), None)
        self.assertEqual(self.sent_to("/v2/legendaryarmory")[0].url.params["ids"], "all")
        at, ids = gw2_tools._ARMORY_ITEMS
        gw2_tools._ARMORY_ITEMS = (at - gw2_tools._NAMES_TTL_S, ids)
        self.assertEqual(self.find("legendary sigil"), expected)
        self.assertEqual(len(self.sent_to("/v2/legendaryarmory")), 2)
        # Without the unlocks permission the armory is not read, and the
        # sigil is still not counted per slot.
        self.save(permissions=("account", "builds", "characters", "inventories"))
        self.assertTrue(self.find("legendary sigil").startswith(
            f"Legendary Sigil of Force: {gw2_tools._SHARED}Bank, Ana's equipment\n"))

    def test_the_armory_s_list_is_an_extra(self):
        """When ArenaNet cannot list which items the armory can hold (its
        public list), slotted items are counted where they are, and it is
        asked again next time."""
        self.answer("/v2/characters", _ok([_ana(equipment=[{"id": 30, "location": "Equipped", "upgrades": [50]}])]))
        for answer in (httpx.Response(500, json={}), _ok([]), _ok({"x": 1}), _ok([50, {"id": "50"}]),
                       httpx.ReadTimeout("timed out")):
            self.answer("/v2/legendaryarmory", answer)
            with self.subTest(answer=answer):
                self.assertEqual(self.find("legendary sigil"),
                                 "Legendary Sigil of Force: 1 in all\n- Ana's equipment, slotted into gear: 1")
        self.assertEqual(len(self.sent_to("/v2/legendaryarmory")), 5)
        self.assertIsNone(gw2_tools._ARMORY_ITEMS)
        # Not asked at all when nothing asked about is slotted anywhere.
        self.requests.clear()
        self.find("mystic coin")
        self.assertEqual(self.sent_to("/v2/legendaryarmory"), [])

    def test_none_held(self):
        self.assertEqual(self.find("mystic clover"), "Mystic Clover: 1 in all\n- Ana's bags: 1")
        self.answer("/v2/characters", _ok([]))
        self.assertEqual(self.find("mystic clover"),
                         "None of these is held anywhere searched: Mystic Clover.")

    def test_each_place_only_with_its_permissions(self):
        for permissions, asked, said in (
                (("account", "inventories"),
                 ["/v2/account/bank", "/v2/account/materials", "/v2/account/inventory"],
                 "Not searched: your characters' bags (needs the characters permission); what your characters "
                 "wear (needs the builds and characters permissions); your legendary armory (needs the unlocks "
                 "permission)."),
                (("account", "inventories", "characters", "unlocks"),
                 ["/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                  "/v2/account/legendaryarmory"],
                 "Not searched: what your characters wear (needs the builds permission).")):
            with self.subTest(permissions=permissions):
                self.requests.clear()
                self.save(permissions=permissions)
                found = self.find("envoy").splitlines()
                self.assertEqual([r.url.path for r in self.requests], asked)
                self.assertEqual(found, ["None of these is held anywhere searched: Envoy Coat, Envoy Helmet.", said])

    def test_offered_only_with_inventories(self):
        self.assertNotIn("gw2_find_item", gw2_tools.make_gw2_tools("discord-1", ("account", "characters")))
        self.assertEqual(gw2_tools.make_gw2_tools("discord-1", ("account", "inventories"))["gw2_find_item"][1],
                         gw2_tools.FIND_LINE)
        tool = self.tool("gw2_find_item")
        self.save(permissions=("account", "characters"))
        self.assertEqual(self.call(tool, name="mystic coin"), str(gw2_client.ScopeMissing(("inventories",))))
        self.assertEqual(self.requests, [])

    def test_arenanet_s_403_names_the_place(self):
        self.answer("/v2/account/legendaryarmory", _refused(403, "requires scope unlocks"))
        self.assertTrue(self.find("twilight").endswith("Not searched: your legendary armory (needs the unlocks "
                                                       "permission)."))
        self.answer("/v2/account/legendaryarmory", _refused(403, "requires scope"))
        self.assertTrue(self.find("twilight").endswith("Not searched: your legendary armory (needs a permission "
                                                       "your key lacks)."))

    def test_a_place_arenanet_cannot_show_is_named(self):
        self.answer("/v2/account/materials", httpx.Response(500, json={}))
        self.answer("/v2/characters", httpx.ReadTimeout("timed out"))
        said = self.find("mystic coin").splitlines()
        self.assertEqual(said[:4], ["Mystic Coin: 254 in all", "- Bank: 253", "- Shared inventory slots: 1",
                                    "Held nowhere searched: Pile of Mystic Coins."])
        self.assertEqual(said[4], "ArenaNet could not show your material storage and your characters' bags and "
                                  "gear just now, so they were not searched.")
        self.answer("/v2/characters", _ok([_ana()]))
        for answer in (_refused(503, "API not active"), _refused(404, "no"), _refused(400, "something odd")):
            self.answer("/v2/account/materials", answer)
            with self.subTest(answer=answer.status_code):
                self.assertTrue(self.find("mystic coin").endswith(
                    "ArenaNet could not show your material storage just now, so it was not searched."))

    def test_when_it_can_show_none_the_first_error_is_raised_and_the_key_not_forgiven(self):
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        for path in ("/v2/account/bank", "/v2/account/materials", "/v2/account/inventory", "/v2/characters",
                     "/v2/account/legendaryarmory"):
            self.answer(path, httpx.Response(500, json={}))
        self.answer("/v2/account/bank", httpx.ReadTimeout("timed out"))
        with self.assertRaises(httpx.ReadTimeout):
            self.find("mystic coin")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1)
        self.at("2026-12-09T12:11:00+00:00")
        self.answer("/v2/account/bank", httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.find("mystic coin")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1)
        # One place shown is ArenaNet taking the key.
        self.at("2026-12-09T13:11:00+00:00")
        self.answer("/v2/account/inventory", _ok([]))
        self.assertIn("could not show your bank, your material storage", self.find("mystic coin"))
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_a_refusal_partway_counts(self):
        self.answer("/v2/characters", _refused(400, "invalid key"))
        self.assertEqual(self.find("mystic coin"), gw2_tools.NOT_TAKEN)
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1)
        # After the bank's answer forgave the first, it starts a new run.
        self.at("2026-12-09T12:01:00+00:00")
        self.assertEqual(self.find("mystic coin"), gw2_tools.NOT_TAKEN)
        row = gw2_store.status("discord-1")
        self.assertEqual((row.fail_count, row.first_fail_at), (1, "2026-12-09T12:01:00+00:00"))
        self.answer("/v2/characters", _refused(400, "ErrBadData"))
        self.at("2026-12-09T12:02:00+00:00")
        with self.assertRaises(gw2_client.AccountFailing):
            self.find("mystic coin")

    def test_no_name(self):
        self.assertEqual(self.find("   "), "Which item? Give its name.")
        self.assertEqual(self.requests, [])

    def test_a_name_the_index_lacks_sends_nothing_and_claims_nothing(self):
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        before = gw2_store.status("discord-1")
        flags = _Flags()
        self.assertEqual(self.find("zojja", flags), "I know of no Guild Wars 2 item called 'zojja'.")
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.requests, [])
        after = gw2_store.status("discord-1")
        self.assertEqual((after.fail_count, after.checked_at), (before.fail_count, before.checked_at))
        # The try is still there to be claimed.
        self.assertIn("Mystic Coin: 1,236 in all", self.find("mystic coin"))
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_many_places(self):
        self.answer("/v2/characters", _ok([_ana(name=f"Char {i}") for i in range(10)]))
        said = self.find("mystic coin").splitlines()
        self.assertEqual(said[0], "Mystic Coin: 1,254 in all")
        self.assertEqual(said[1:10], ["- Bank: 253", "- Material storage: 980", "- Shared inventory slots: 1",
                                      *[f"- Char {i}'s bags: 2" for i in range(5)], "- …and 5 more places"])

    def test_odd_answers_are_left_out(self):
        self.answer("/v2/account/bank", _ok([{"id": "1", "count": 5}, {"id": True, "count": 5}, {"id": 1, "count": -3},
                                             {"id": 1, "count": "2"}, {"id": 1}, "x", None]))
        self.answer("/v2/account/materials", _ok({"id": 1}))
        self.answer("/v2/account/inventory", _ok([]))
        self.answer("/v2/characters", _ok([{"name": "", "bags": [{"id": 1}]}, {"name": "Ana", "bags": "x",
                                                                             "equipment": "x"},
                                           {"name": "N" * 60, "bags": [{"id": 8932, "inventory": [{"id": 1}]}],
                                            "equipment": [{"id": 1, "location": "Equipped"}, "x"]}, "x"]))
        self.assertEqual(self.find("mystic coin"),
                         f"Mystic Coin: 3 in all\n- Bank: 1\n- {'N' * 40}'s bags: 1\n- {'N' * 40}'s equipment: 1\n"
                         "Held nowhere searched: Pile of Mystic Coins.")

    def test_never_past_the_cap_and_the_items_are_cut_not_what_went_unread(self):
        self.answer("/v2/characters", _ok([_ana(name="N" * 38 + f"{i:02d}") for i in range(60)]))
        self.answer("/v2/account/materials", httpx.Response(500, json={}))
        self.save(permissions=("account", "builds", "characters", "inventories"))
        with patch.object(gw2_tools, "PLACES_SHOWN", 100):
            said = self.find("mystic coin")
        self.assertLessEqual(len(said), gw2_tools.MAX_CHARS)
        self.assertGreater(len(said), gw2_tools.MAX_CHARS - 60)
        self.assertIn(gw2_tools._CUT + "\nHeld nowhere searched: Pile of Mystic Coins.\n", said)
        # Cut between lines, so no count is shown cut short.
        self.assertRegex(said.split(gw2_tools._CUT)[0].splitlines()[-1], r"^- N{38}\d\d's bags: 2$")
        self.assertTrue(said.endswith("Not searched: your legendary armory (needs the unlocks permission).\n"
                                      "ArenaNet could not show your material storage just now, so it was not searched."))

    def test_fitted_at_a_whole_line(self):
        cap, cut = gw2_tools.MAX_CHARS, gw2_tools._CUT
        whole = ["x" * (cap - 1) + "y"]
        self.assertEqual(gw2_tools._fitted(whole, []), whole[0])         # exactly the cap fits
        self.assertEqual(gw2_tools._fitted(["a", "b"], ["c"]), "a\nb\nc")
        lines = ["- Ana's bags: 12,345"] * 200
        for after in ([], ["Not searched: your legendary armory (needs the unlocks permission)."]):
            with self.subTest(after=after):
                said = gw2_tools._fitted(lines, after)
                self.assertLessEqual(len(said), cap)
                self.assertGreater(len(said), cap - len(lines[0]) - 1)
                head, _, tail = said.partition(cut)
                self.assertEqual(set(head.splitlines()), {lines[0]})
                self.assertEqual(tail, "\n".join([""] + after) if after else "")
        self.assertEqual(gw2_tools._fitted([], ["c"]), "c")
        # No whole line fits: only that more was cut, then what went unread.
        self.assertEqual(gw2_tools._fitted(["x" * cap, "y"], ["c"]), cut.lstrip() + "\nc")
        self.assertEqual(gw2_tools._fitted(["a"] * 100, ["c" * cap]), cut.lstrip() + "\n" + "c" * cap)

    def test_how_long_goes_to_the_log_and_no_name_does(self):
        with self.assertLogs(level="DEBUG") as logs:     # every logger: the client's and the index's too
            self.find("mystic coin")
        self.assertTrue([line for line in logs.output if "gw2: gw2_find_item ran in" in line])
        self.assertFalse([line for line in logs.output if "Ana" in line or "mystic" in line.lower()])

    def test_its_schema_takes_no_key_token_or_user(self):
        self.assertEqual(set(self.tool("gw2_find_item").args), {"name"})


class TestWhatTheModelIsTold(ItemToolsCase):

    def test_each_has_a_notice_and_a_line(self):
        for name in ("gw2_prices", "gw2_find_item"):
            self.assertIn(name, mister_fritz.TOOL_NOTICES)
        self.assertIn("gem exchange", gw2_tools.PRICES_LINE)
        self.assertIn("legendary armory", gw2_tools.FIND_LINE)

    def test_the_index_is_quiet_in_the_log(self):
        self.save(permissions=_FIND_ALL)
        self.answer("/v2/commerce/prices", _ok([]))
        with self.assertLogs(level="DEBUG") as logs:     # every logger: the client's and the index's too
            self.call(self.tool("gw2_prices"), item="Mystic Coin")
        self.assertTrue([line for line in logs.output if "gw2: gw2_prices ran in" in line])
        self.assertFalse([line for line in logs.output if "mystic" in line.lower()])
