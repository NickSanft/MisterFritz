"""gw2_tools and the gate around them: plans/15-guild-wars-2.md, G5.

A store of each test's own and ArenaNet behind httpx.MockTransport
(test_gw2_store.ArenaNetCase). The executor runs with its agent stood in for,
or, where what a tool did matters, with a real agent over a scripted model.
"""
import ast
import dataclasses
import logging
import pathlib
import sqlite3
import typing
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent_tools
import fritz_utils
import gw2_client
import gw2_store
import gw2_tools
import mister_fritz
import secret_box
from observability import METRICS, get_health_snapshot

from test_gw2_store import ArenaNetCase, _KEY, _KEY2, _refused  # noqa: E402
from test_mister_fritz import _notes, _RecordingAgent, _rules, _ScriptedModel  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent

_CURRENCIES = [{"id": 1, "name": "Coin", "order": 101}, {"id": 2, "name": "Karma", "order": 102},
               {"id": 3, "name": "Laurel", "order": 104}, {"id": 4, "name": "Gem", "order": 103},
               {"id": 45, "name": "Volatile Magic", "order": 300},
               {"id": 46, "name": "Unbound Magic", "order": 301}]
_WALLET = [{"id": 1, "value": 1234567}, {"id": 2, "value": 50000}, {"id": 3, "value": 0},
           {"id": 4, "value": 12}, {"id": 45, "value": 7}]


def _ok(body, **headers):
    return httpx.Response(200, json=body, headers=headers)


class _Flags:
    def __init__(self):
        self.gw2_ran = False
        self.gw2_in_view = False


def _config(flags=None):
    return {"metadata": {"turn_flags": flags}}


class GW2Case(ArenaNetCase):
    """A store with GW2 on, ArenaNet answering the wallet, and the currency
    names asked for afresh."""

    def setUp(self):
        super().setUp()
        for target, name, value in ((gw2_tools, "_CURRENCIES", None),
                                    (gw2_store, "audit_log", lambda event, **f: self.audited.append((event, f)))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.answer("/v2/currencies", _ok(_CURRENCIES))
        self.answer("/v2/account/wallet", _ok(_WALLET))
        self.clock = ["2026-12-09T12:00:00+00:00"]
        patcher = patch.object(gw2_store, "_now", lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def at(self, when: str) -> None:
        self.clock[0] = when

    def wallet(self, user="discord-1"):
        return gw2_tools.make_gw2_tools(user)["gw2_wallet"][0]

    def call(self, tool, flags=None, **args):
        return tool.invoke(args, config=_config(flags))

    def keys_sent(self) -> list[str]:
        return [r.headers.get("Authorization") for r in self.requests if "Authorization" in r.headers]


class TestTheGate(unittest.TestCase):
    """The half that goes by where a turn came from."""

    def test_private_on_a_surface_that_knows_who_is_asking(self):
        for surface in ("discord", "telegram", "desk", "scheduler"):
            with self.subTest(surface=surface):
                self.assertTrue(gw2_tools.gate(surface, True))
                self.assertFalse(gw2_tools.gate(surface, False))
                with patch.object(fritz_utils, "GW2_IN_PUBLIC", True):
                    self.assertTrue(gw2_tools.gate(surface, False))

    def test_the_web_chat_only_with_its_setting(self):
        self.assertFalse(gw2_tools.gate("web", True))
        with patch.object(fritz_utils, "GW2_IN_PUBLIC", True):
            self.assertFalse(gw2_tools.gate("web", True))
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", True):
            self.assertTrue(gw2_tools.gate("web", True))
            self.assertFalse(gw2_tools.gate("web", False))

    def test_an_unknown_surface_never(self):
        with patch.object(fritz_utils, "GW2_IN_PUBLIC", True), patch.object(fritz_utils, "GW2_WEB_ENABLED", True):
            for surface in (None, "", "Discord", "local", "voice", "web "):
                self.assertFalse(gw2_tools.gate(surface, True), surface)

    def test_private_is_true_itself(self):
        for private in ("yes", 1, MagicMock()):
            self.assertFalse(gw2_tools.gate("discord", private), private)


class TestTheWallet(GW2Case):

    def test_what_is_held_in_the_game_s_order(self):
        self.save()
        flags = _Flags()
        said = self.call(self.wallet(), flags)
        self.assertEqual(said, "Your wallet, in the game's order:\nCoin: 123 gold, 45 silver, 67 copper\nKarma: 50,000\n"
                               "Gem: 12\nVolatile Magic: 7")
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"])
        for request in self.requests:
            self.assertNotIn(_KEY[:8], str(request.url))

    def test_coins(self):
        # In words, not 12g 34s 56c: Gemma 4 read "about 6,683g 90s 93c" as
        # 66,839,093 gold (plan 18, M9's live trial).
        for copper, shown in ((0, "0 copper"), (5, "5 copper"), (105, "1 silver, 5 copper"), (10000, "1 gold"),
                              (10005, "1 gold, 5 copper"), (1230000, "123 gold"),
                              (123456789, "12,345 gold, 67 silver, 89 copper")):
            self.assertEqual(gw2_tools.coins(copper), shown)

    def test_one_asked_about_by_name(self):
        self.save()
        tool = self.wallet()
        self.assertEqual(self.call(tool, currency="  karma "),
                         "Karma: 50,000\nAlso in your wallet:\nCoin: 123 gold, 45 silver, 67 copper\nGem: 12\nVolatile Magic: 7")
        # Held none of it: said so, not left out.
        self.assertTrue(self.call(tool, currency="Laurel").startswith("Laurel: 0\n"))
        # Part of a name: the few that hold it.
        self.assertTrue(self.call(tool, currency="magic").startswith("Volatile Magic: 7\nUnbound Magic: 0\n"))
        said = self.call(tool, currency="Glory")
        self.assertTrue(said.startswith("I know of no Guild Wars 2 currency called 'Glory'.\n"))
        self.assertIn("Your wallet, in the game's order:", said)

    def test_ten_then_how_many_more(self):
        """In ArenaNet's order, which is not the ids'."""
        many = [{"id": 100 + i, "name": f"Token {i:02d}", "order": 100 - i} for i in range(25)]
        self.answer("/v2/currencies", _ok(many))
        self.answer("/v2/account/wallet", _ok([{"id": 100 + i, "value": i + 1} for i in range(25)]))
        self.save()
        said = self.call(self.wallet())
        self.assertTrue(said.startswith("Your wallet, in the game's order:\nToken 24: 25\nToken 23: 24\n"), said)
        self.assertIn("Token 15: 16", said)
        self.assertNotIn("Token 14", said)
        # Live, one missing from the list was taken for none.
        self.assertTrue(said.endswith("\n…and 15 more, not shown: one missing here may still be held, so ask for it "
                                      "by name."), said)
        # So too after one asked about.
        self.assertTrue(self.call(self.wallet(), currency="token 00").endswith("…and 14 more, not shown: one missing "
                                                                              "here may still be held, so ask for it "
                                                                              "by name."))

    def test_by_whole_name_first_then_at_most_three(self):
        self.answer("/v2/currencies", _ok(_CURRENCIES + [
            {"id": 50, "name": "Gemstone", "order": 200}, {"id": 51, "name": "Spirit Shard", "order": 5},
            {"id": 52, "name": "Shard of A", "order": 6}, {"id": 53, "name": "Shard of B", "order": 7},
            {"id": 54, "name": "Shard of C", "order": 8}]))
        self.save()
        tool = self.wallet()
        self.assertTrue(self.call(tool, currency="gem").startswith("Gem: 12\nAlso in your wallet:\n"))
        said = self.call(tool, currency="shard")
        self.assertTrue(said.startswith("Spirit Shard: 0\nShard of A: 0\nShard of B: 0\nAlso in your wallet:"),
                        said)
        self.assertNotIn("Shard of C", said)

    def test_by_its_words_in_any_order(self):
        self.answer("/v2/currencies", _ok(_CURRENCIES + [
            {"id": 26, "name": "WvW Skirmish Claim Ticket", "order": 20},
            {"id": 24, "name": "Pristine Fractal Relic", "order": 21}, {"id": 7, "name": "Fractal Relic", "order": 22}]))
        self.save()
        tool = self.wallet()
        for asked, first in (("skirmish tickets", "WvW Skirmish Claim Ticket: 0"), ("pristine relics", "Pristine "
                             "Fractal Relic: 0"), ("tickets, wvw", "WvW Skirmish Claim Ticket: 0"),
                             ("fractal relics", "Fractal Relic: 0")):
            said = self.call(tool, currency=asked)
            self.assertTrue(said.startswith(first + "\n"), (asked, said))
        self.assertNotIn("know of no", self.call(tool, currency="magic, volatile magic"))
        self.assertTrue(self.call(tool, currency="skirmish relics").startswith(
            "I know of no Guild Wars 2 currency called 'skirmish relics'."))

    def test_coin_by_what_people_call_it(self):
        """Live, "gold" was told the game had no such currency."""
        self.save()
        tool = self.wallet()
        for asked in ("gold", " GOLD ", "Gold  coins", "gold coin", "golds", "gold pieces", "silver", "silver coins",
                      "copper", "Copper Coin", "money", "coins", "coin"):
            said = self.call(tool, currency=asked)
            self.assertTrue(said.startswith("Coin: 123 gold, 45 silver, 67 copper\nAlso in your wallet:\nKarma: 50,000"), (asked, said))
        # Only the whole word: "golden" is no denomination.
        self.assertTrue(self.call(tool, currency="golden").startswith("I know of no Guild Wars 2 currency called 'golden'."))

    def test_a_currency_named_like_coin_is_that_currency(self):
        self.answer("/v2/currencies", _ok(_CURRENCIES + [{"id": 60, "name": "Gold", "order": 400}]))
        self.save()
        self.assertTrue(self.call(self.wallet(), currency="gold").startswith("Gold: 0\nAlso in your wallet:"))

    def test_in_the_plural(self):
        self.answer("/v2/currencies", _ok(_CURRENCIES + [
            {"id": 50, "name": "Gemstone", "order": 200}, {"id": 51, "name": "Spirit Shard", "order": 5},
            {"id": 52, "name": "Glass", "order": 6}, {"id": 57, "name": "Glass Shard", "order": 20},
            {"id": 53, "name": "Badge of Honor", "order": 7},
            {"id": 54, "name": "Proof of Heroics", "order": 8}, {"id": 55, "name": "Trader's Key", "order": 9},
            {"id": 56, "name": "Ursus Oblige", "order": 10}]))
        self.save()
        tool = self.wallet()
        for asked, first in (("laurels", "Laurel: 0"), ("Spirit Shards", "Spirit Shard: 0"),
                             # The last word's s alone, as well as every
                             # word's, which makes "trader'" and "ursu".
                             ("trader's keys", "Trader's Key: 0"), ("ursus obliges", "Ursus Oblige: 0"),
                             # Then every word's.
                             ("badges  of honor", "Badge of Honor: 0"), ("proofs of heroics", "Proof of Heroics: 0"),
                             # The singular whole name before the plural inside another's.
                             ("gems", "Gem: 12"), ("Gemstones", "Gemstone: 0"),
                             # A whole name that ends in s is that name.
                             # Not "glas" first, which "Glass Shard" holds too.
                             ("glass", "Glass: 0\nAlso in your wallet:"),
                             # Then inside a name, in the singular too.
                             ("shards", "Spirit Shard: 0"), ("magics", "Volatile Magic: 7")):
            said = self.call(tool, currency=asked)
            self.assertTrue(said.startswith(first + "\n"), (asked, said))
        self.assertIn("\nUnbound Magic: 0\n", self.call(tool, currency="magics"))
        # Only a final s is dropped ("lauren" is no laurel), and never from
        # three letters or fewer: "ins" is not the "in" of "Coin", nor "es"
        # the "e" in many names.
        for asked in ("lauren", "ins", "es"):
            self.assertTrue(self.call(tool, currency=asked).startswith(f"I know of no Guild Wars 2 currency called '{asked}'."),
                            asked)

    def test_several_asked_about_together(self):
        """Live, "laurels and badges of honor" was one question, and the
        model asked the wallet for neither."""
        self.answer("/v2/currencies", _ok(_CURRENCIES + [{"id": 53, "name": "Badge of Honor", "order": 7}]))
        self.save()
        tool = self.wallet()
        for asked in ("laurels, badges of honor", "Laurels and Badges of Honor", "laurel; badge of honor",
                      "laurels & badges of honor", "laurels,badges of honor", "laurels AND badges of honor",
                      "laurels, and badges of honor"):
            said = self.call(tool, currency=asked)
            self.assertTrue(said.startswith("Laurel: 0\nBadge of Honor: 0\nAlso in your wallet:\nCoin: 123 gold, 45 silver, 67 copper\n"),
                            (asked, said))
        # In the order asked, and each once.
        self.assertEqual(self.call(tool, currency="karma, laurels, Karma"),
                         "Karma: 50,000\nLaurel: 0\nAlso in your wallet:\nCoin: 123 gold, 45 silver, 67 copper\nGem: 12\nVolatile Magic: 7")
        self.assertTrue(self.call(tool, currency="gold and silver").startswith("Coin: 123 gold, 45 silver, 67 copper\nAlso in your "
                                                                              "wallet:\nKarma: 50,000\n"))
        # One that names nothing is said so, and the others still answered.
        said = self.call(tool, currency="laurels, unicorns and karma")
        self.assertTrue(said.startswith("I know of no Guild Wars 2 currency called 'unicorns'.\nLaurel: 0\nKarma: 50,000\n"
                                        "Also in your wallet:\nCoin:"), said)
        # Separators alone ask about nothing.
        self.assertTrue(self.call(tool, currency=" , and ;").startswith("Your wallet, in the game's order:\n"))

    def test_a_name_that_holds_and_is_that_name(self):
        # "Salt" too, which "salt and pepper" split in two would name first.
        self.answer("/v2/currencies", _ok(_CURRENCIES + [{"id": 58, "name": "Candy Corn", "order": 30},
                                                        {"id": 59, "name": "Salt and Pepper", "order": 31},
                                                        {"id": 60, "name": "Salt", "order": 29}]))
        self.save()
        tool = self.wallet()
        for asked in ("salt and pepper", "Salt  AND Peppers"):
            self.assertTrue(self.call(tool, currency=asked).startswith("Salt and Pepper: 0\nAlso in your wallet:"),
                            asked)
        # Only the word "and": not the "and" of "candy".
        self.assertTrue(self.call(tool, currency="candy corn, karma").startswith("Candy Corn: 0\nKarma: 50,000\n"
                                                                                "Also in your wallet:"))

    def test_at_most_six_together(self):
        self.save()
        tool = self.wallet()
        six = "karma, laurel, gem, coin, volatile magic, unbound magic"
        held = "Karma: 50,000\nLaurel: 0\nGem: 12\nCoin: 123 gold, 45 silver, 67 copper\nVolatile Magic: 7\nUnbound Magic: 0"
        self.assertEqual(self.call(tool, currency=six), held)
        self.assertEqual(self.call(tool, currency=six + ", karma, glory"),
                         "Only the first 6 names asked about were looked up: ask again for the rest.\n" + held)
        # Each name cut to the cap, and what is asked as a whole too.
        said = self.call(tool, currency="x" * 70 + ", karma")
        self.assertTrue(said.startswith(f"I know of no Guild Wars 2 currency called '{'x' * 60}'.\nKarma: 50,000\n"), said)
        said = self.call(tool, currency="karma, " + "y" * 300)
        self.assertTrue(said.startswith(f"I know of no Guild Wars 2 currency called '{'y' * 60}'.\nKarma: 50,000\n"), said)
        # Past 200 characters nothing more is asked about: not karma here.
        said = self.call(tool, currency="y" * 198 + ", karma")
        self.assertTrue(said.startswith(f"I know of no Guild Wars 2 currency called '{'y' * 60}'.\nYour wallet, in the "
                                        "game's order:\n"), said)

    def test_it_says_it_takes_several(self):
        self.save()
        self.assertIn('"laurels, badges of honor"', self.wallet().args["currency"]["description"])

    def test_empty(self):
        self.answer("/v2/account/wallet", _ok([{"id": 1, "value": 0}]))
        self.save()
        self.assertEqual(self.call(self.wallet()), "Your wallet is empty.")
        # Only whole numbers are amounts.
        self.answer("/v2/account/wallet", _ok([{"id": 2, "value": True}, {"id": 1, "value": "5"},
                                               {"id": "4", "value": 3}, {"id": 4}, "junk"]))
        self.assertEqual(self.call(self.wallet()), "Your wallet is empty.")

    def test_never_past_the_cap(self):
        many = [{"id": i, "name": "N" * 60 + str(i), "order": i} for i in range(1, 300)]
        self.answer("/v2/currencies", _ok(many))
        self.answer("/v2/account/wallet", _ok([{"id": i, "value": 10 ** 12} for i in range(1, 300)]))
        self.save()
        with patch.object(gw2_tools, "WALLET_SHOWN", 1000):
            said = self.call(self.wallet())
        self.assertLessEqual(len(said), gw2_tools.MAX_CHARS)
        self.assertTrue(said.endswith(gw2_tools._CUT))

    def test_the_names_are_asked_for_once_a_day(self):
        self.save()
        tool = self.wallet()
        self.call(tool)
        self.call(tool)
        self.assertEqual(self.asked("/v2/currencies"), 1)
        # A second past the day: kept + 24 h can round to under a day when the
        # two straddle a power of two, as a machine up 12 to 36 hours makes them.
        with patch.object(gw2_tools.time, "monotonic", return_value=gw2_tools._CURRENCIES[0] + 24 * 3600 + 1):
            self.call(tool)
        self.assertEqual(self.asked("/v2/currencies"), 2)

    def test_the_names_are_arenanets_but_tidied(self):
        self.answer("/v2/currencies", _ok([{"id": 2, "name": " Kar\nma " + "x" * 100, "order": 1},
                                           {"id": "3", "name": "Bad"}, {"id": 4}, "junk"]))
        self.save()
        said = self.call(self.wallet())
        self.assertIn("Kar ma " + "x" * 53 + ": 50,000", said)
        self.assertIn("Currency 1: 123 gold, 45 silver, 67 copper", said)
        self.answer("/v2/currencies", _ok([]))
        gw2_tools._CURRENCIES = None
        with self.assertRaises(gw2_client.Unavailable):
            self.call(self.wallet())

    def test_its_schema_takes_no_key_token_or_user(self):
        self.save()
        tool = self.wallet()
        self.assertEqual(set(tool.args), {"currency"})
        self.assertEqual(set(gw2_tools.NAMES), {"gw2_account", "gw2_wallet", "gw2_prices", "gw2_find_item",
                                                "gw2_legendary", "gw2_goal", "gw2_achievements",
                                                "gw2_trading_post", "gw2_stats"})

    def test_every_one_is_offered_whatever_the_key_allows(self):
        """One left out was asked about all the same, and nothing told them
        what their key lacks, nor stood between them and an invented sum."""
        made = gw2_tools.make_gw2_tools("discord-1")
        self.assertEqual(set(made), gw2_tools.NAMES - {"gw2_trading_post"})
        self.assertEqual(set(gw2_tools.make_gw2_tools("discord-1", private=True)), gw2_tools.NAMES)
        self.assertEqual(made["gw2_wallet"][1], gw2_tools.WALLET_LINE)
        self.assertEqual(made["gw2_account"][1], gw2_tools.ACCOUNT_LINE)
        self.save(permissions=("account",))
        for name, args, lacks in (("gw2_wallet", {"currency": "gold"}, "wallet"),
                                  ("gw2_find_item", {"name": "mystic coin"}, "inventories"),
                                  ("gw2_stats", {"name": "Viper"}, "inventories"),
                                  ("gw2_legendary", {"name": "Twilight"}, "inventories"),
                                  ("gw2_goal", {}, "inventories"), ("gw2_achievements", {}, "progression")):
            with self.subTest(tool=name):
                flags = _Flags()
                self.assertEqual(self.call(made[name][0], flags, **args), str(gw2_client.ScopeMissing((lacks,))))
                self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.requests, [])


_ALL = ("account", "builds", "characters", "inventories", "progression", "unlocks", "wallet")
_GUILD_ID = "4BBB52AA-D768-4FC6-8EDE-C299F2822F0F"
_ACCOUNT_DATA = {
    "id": "00000000-1111-2222-3333-444444444444", "name": "Zojja.1234", "age": 1234 * 3600 + 59,
    "created": "2019-05-01T12:00:00Z", "world": 1001, "commander": True, "guilds": [_GUILD_ID, "x"],
    "guild_leader": [_GUILD_ID], "access": ["GuildWars2", "HeartOfThorns", "PathOfFire", "Brand<New>Thing", 5],
    "fractal_level": 100, "wvw": {"rank": 1234, "team_id": 11005}, "daily_ap": 12000, "monthly_ap": 345}
_MATCH = {"id": "1-3", "worlds": {"red": 11005, "blue": 11002, "green": 11003},
          "all_worlds": {"red": [11005], "blue": [11002], "green": [11003]}}


def _character(name, age_h, level=80, race="Asura", profession="Engineer", **more):
    return {"name": name, "age": age_h * 3600, "level": level, "race": race, "profession": profession,
            "bags": [{"id": 1, "size": 20, "inventory": [None]}], **more}


_EQUIPMENT = {"equipment": [
    {"id": 101, "slot": "Helm", "location": "Equipped", "tabs": [1], "stats": {"id": 161, "attributes": {}},
     "upgrades": [201], "infusions": [301, 302]},
    {"id": 102, "slot": "WeaponA1", "location": "EquippedFromLegendaryArmory", "tabs": [1, 2], "upgrades": [202]},
    {"id": 103, "slot": "Coat", "location": "Armory", "tabs": [2]},
    {"id": 104, "slot": "Boots", "location": "Equipped", "tabs": [1]},
    {"id": 105, "location": "Equipped", "count": 1},
    {"id": "106", "slot": "Gloves", "location": "Equipped"},
    {"id": 107, "slot": "Future<Slot>", "location": "Equipped"},
]}
_ITEMS = [{"id": 101, "name": "Perfected Envoy Helmet"}, {"id": 102, "name": "Twilight"},
          {"id": 201, "name": "Superior Rune of the Scholar"}, {"id": 202, "name": "Superior Sigil of Force"},
          {"id": 107, "name": "Gizmo"}, {"id": 103, "name": "Never Shown"}]
_VAULT_DAILY = {"meta_progress_current": 2, "meta_progress_complete": 4, "meta_reward_claimed": False,
                "objectives": [
                    {"id": 1, "title": "Complete 5 events", "track": "PvE", "acclaim": 10,
                     "progress_current": 5, "progress_complete": 5, "claimed": True},
                    {"id": 2, "title": "Win a PvP match", "track": "PvP", "acclaim": 10,
                     "progress_current": 1, "progress_complete": 1, "claimed": False},
                    {"id": 3, "title": "Gather 1000 things", "track": "PvE", "acclaim": 10,
                     "progress_current": 250, "progress_complete": 1000, "claimed": False},
                    {"id": 4, "title": "", "track": "PvE"}, "junk"]}
_VAULT_WEEKLY = {"meta_progress_current": 9, "meta_progress_complete": 6, "meta_reward_claimed": True,
                 "objectives": [{"id": 9, "title": "Weekly thing", "track": "WvW",
                                 "progress_current": 3, "progress_complete": 3, "claimed": True}]}
_VAULT_SPECIAL = {"objectives": [{"id": 20 + i, "title": f"Special {i}", "track": "PvE", "progress_current": i,
                                  "progress_complete": 2, "claimed": i == 2} for i in range(4)]}
_CATEGORIES = [
    {"id": 321, "name": "Daily End of Dragons", "achievements": [{"id": 7001}], "tomorrow": [{"id": 7002}]},
    {"id": 88, "name": "Daily Fractals", "achievements": [{"id": 6001}, {"id": 6002}], "tomorrow": [6003]},
    {"id": 79, "name": "Daily Halloween", "achievements": [{"id": 9001}], "tomorrow": [{"id": 9001}]}]
_ACHIEVEMENTS = [{"id": 6001, "name": "Daily Tier 4 Nightmare"}, {"id": 6002, "name": "Daily Recommended Fractal—Scale 5"},
                 {"id": 6003, "name": "Daily Tier 4 Aquatic Ruins"}, {"id": 7001, "name": "Daily Echovald Wilds Forager"},
                 {"id": 7002, "name": "Wandering Cantha"}, {"id": 9001, "name": "Daily Mad King's Lab"}]
_MASTERY_POINTS = {"totals": [{"region": "Central Tyria", "earned": 80, "spent": 75},
                              {"region": "Heart of Thorns", "earned": 60, "spent": 60}, {"region": "x"}],
                   "unlocked": [1, 2]}
_MASTERIES_HELD = [{"id": 1, "level": 4}, {"id": 2, "level": 2}, {"id": 3, "level": 0}, {"id": 99, "level": 1},
                   {"id": 4, "level": -1}]
_MASTERIES_PUBLIC = [{"id": i, "name": name, "order": order, "region": "Tyria", "levels": [{}] * levels}
                     for i, name, order, levels in ((1, "Exalted Lore", 1, 5), (2, "Gliding", 2, 6),
                                                    (3, "Skyscale", 3, 6), (4, "Jade Bots", 4, 3),
                                                    (5, "Fishing", 5, 3))]


class AccountCase(GW2Case):
    """A key with every permission gw2_account's parts need, and the public
    names asked for afresh."""

    def setUp(self):
        super().setUp()
        self.utc = [datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)]
        for target, name, value in ((gw2_tools, "_DAILIES", None), (gw2_tools, "_MASTERIES", None),
                                    (gw2_tools, "_TOTALS", {}), (gw2_tools, "_utc_now", lambda: self.utc[0])):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.answer("/v2/account", _ok(_ACCOUNT_DATA))
        self.answer("/v2/account/luck", _ok([{"id": "luck", "value": 1_234_567}]))
        self.answer("/v2/wvw/matches/overview", _ok(_MATCH))
        self.answer("/v2/achievements/categories", _ok(_CATEGORIES))
        self.answer("/v2/achievements", _ok(_ACHIEVEMENTS))

    def account(self, user="discord-1"):
        return gw2_tools.make_gw2_tools(user)["gw2_account"][0]

    def ask(self, what, flags=None, **args):
        return self.call(self.account(), flags, what=what, **args)

    def sent_to(self, path) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]


class TestTheAccountSummary(AccountCase):

    def test_what_it_says(self):
        self.save(permissions=_ALL)
        flags = _Flags()
        said = self.ask("summary", flags)
        self.assertEqual(said, "\n".join([
            "Account: Zojja.1234",
            "Age: made 2019-05-01, 1,234 hours played",
            "Has: the core game, Heart of Thorns, Path of Fire, Brand New Thing",
            "Commander tag: yes",
            "Guilds: 2",
            "Fractal level: 100",
            "WvW rank: 1,234",
            "Daily achievement points: 12,345 of the 15,000 cap earned, 2,655 left.",
            "Luck: 1,234,567 consumed, of the 4,295,450 for the most magic find luck gives (300%): 3,060,883 to go.",
            "WvW: your team is Red in North America tier 3 this week."]))
        self.assertTrue(flags.gw2_ran)
        # Never a guild's or the account's id; the matchup is public, asked
        # for by the team, with no key.
        self.assertNotIn(_GUILD_ID, said)
        self.assertNotIn(_ACCOUNT_DATA["id"], said)
        [match] = self.sent_to("/v2/wvw/matches/overview")
        self.assertEqual(match.url.params["world"], "11005")
        self.assertNotIn("Authorization", match.headers)
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"] * 2)     # the account, and its luck

    def test_the_matchup_found_in_all_worlds_or_not_at_all(self):
        self.save(permissions=_ALL)
        for match, line in (
                ({"id": "2-1", "worlds": {"red": 1, "blue": 2, "green": 3}, "all_worlds": {"green": [9, 11005]}},
                 "WvW: your team is Green in Europe tier 1 this week."),
                ({"id": "odd", "worlds": {"blue": 11005}}, "WvW: your team is Blue this week."),
                ({"id": "1-1", "worlds": {"red": 1}}, None), ({"worlds": "junk", "all_worlds": []}, None),
                ("junk", None)):
            with self.subTest(match=match):
                self.answer("/v2/wvw/matches/overview", _ok(match))
                said = self.ask("summary")
                if line:
                    self.assertTrue(said.endswith("\n" + line), said)
                else:
                    self.assertNotIn("WvW: your", said)
                    self.assertTrue(said.endswith("3,060,883 to go."), said)

    def test_no_match_or_no_team(self):
        self.save(permissions=_ALL)
        self.answer("/v2/wvw/matches/overview", _refused(404, "world not currently in a match"))
        self.assertTrue(self.ask("summary").endswith("\nWvW: your team is not in a match just now."))
        for failing in (httpx.Response(500, json={}), httpx.ReadTimeout("timed out"), _refused(400, "nope")):
            with self.subTest(failing=type(failing).__name__):
                self.answer("/v2/wvw/matches/overview", failing)
                said = self.ask("summary")
                self.assertTrue(said.endswith("3,060,883 to go."), said)
        asked = self.asked("/v2/wvw/matches/overview")
        for team in (0, None, "11005", True):
            with self.subTest(team=team):
                self.answer("/v2/account", _ok({**_ACCOUNT_DATA, "wvw": {"rank": 5, "team_id": team}}))
                said = self.ask("summary")
                if team == 0:
                    self.assertTrue(said.endswith("\nWvW: no team just now."))
                else:
                    self.assertNotIn("WvW: ", said.replace("WvW rank", ""))
        self.assertEqual(self.asked("/v2/wvw/matches/overview"), asked)

    def test_without_progression(self):
        """ArenaNet leaves those fields out; the summary names the permission."""
        self.save(permissions=("account",))
        bare = {k: v for k, v in _ACCOUNT_DATA.items() if k not in ("fractal_level", "daily_ap", "monthly_ap")}
        self.answer("/v2/account", _ok({**bare, "wvw": {"team_id": 11005}}))
        said = self.ask("summary")
        self.assertIn("Fractal level, WvW rank, daily achievement points and luck need the progression "
                      "permission, which your key lacks.", said)
        self.assertNotIn("Fractal level:", said)
        self.assertEqual(self.sent_to("/v2/account/luck"), [])
        self.assertNotIn("WvW rank:", said)
        self.assertIn("WvW: your team is Red", said)

    def test_the_cap_reached(self):
        self.save(permissions=_ALL)
        for daily, monthly in ((15000, 0), (14000, 1500), (14999, None)):
            with self.subTest(daily=daily, monthly=monthly):
                self.answer("/v2/account", _ok({**_ACCOUNT_DATA, "daily_ap": daily, "monthly_ap": monthly}))
                said = self.ask("summary")
                if daily + (monthly or 0) >= 15000:
                    self.assertIn(f"{daily + monthly:,} of the 15,000 cap earned, so dailies give no more.", said)
                else:
                    self.assertIn("14,999 of the 15,000 cap earned, 1 left.", said)

    def test_odd_answers_are_left_out(self):
        self.save(permissions=_ALL)
        self.answer("/v2/account", _ok({"name": " Zoj\nja.1234 ", "age": -3600, "created": "yesterday",
                                        "access": "GuildWars2", "commander": "yes", "guilds": 3,
                                        "daily_ap": True, "fractal_level": 1.5, "wvw": []}))
        luck = "\nLuck: 1,234,567 consumed, of the 4,295,450 for the most magic find luck gives (300%): 3,060,883 to go."
        self.assertEqual(self.ask("summary"), "Account: Zoj ja.1234" + luck)
        self.answer("/v2/account", _ok([]))
        self.assertEqual(self.ask("summary"), luck.strip())
        # By the permissions the key has, not by what an answer left out.
        self.save(permissions=tuple(p for p in _ALL if p != "progression"))
        self.assertEqual(self.ask("summary"), "Fractal level, WvW rank, daily achievement points and luck need the "
                                              "progression permission, which your key lacks.")


class TestTheCharacters(AccountCase):

    def test_most_played_first(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok([_character("Ana", 10), _character("Zojja Two", 900, 80, "Human", "Necromancer"),
                                           _character("New\nOne", 0, 2, "Charr<b>", None), {"name": ""}, "junk"]))
        said = self.ask("characters")
        self.assertEqual(said, "\n".join(["Your 3 characters, most played first:",
                                          "- Zojja Two: level 80 Human Necromancer, 900 hours played",
                                          "- Ana: level 80 Asura Engineer, 10 hours played",
                                          "- New One: level 2 Charrb, 0 hours played"]))
        [asked] = self.sent_to("/v2/characters")
        self.assertEqual(asked.url.params["ids"], "all")

    def test_the_gender_when_arenanet_gives_one_it_knows(self):
        """So the model need not guess a pronoun: it did, live."""
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok([
            _character("Ana", 5, gender="Female"), _character("Bo", 4, gender="Male"),
            _character("Cy", 3, gender="female"), _character("Di", 2, gender="Other<b>"),
            _character("Ed", 1, gender=["Male"])]))
        self.assertEqual(self.ask("characters").splitlines()[1:], [
            "- Ana: level 80 female Asura Engineer, 5 hours played",
            "- Bo: level 80 male Asura Engineer, 4 hours played",
            "- Cy: level 80 Asura Engineer, 3 hours played",
            "- Di: level 80 Asura Engineer, 2 hours played",
            "- Ed: level 80 Asura Engineer, 1 hour played"])

    def test_a_long_name_is_cut(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok([_character("Z" * 45, 1)]))
        self.assertIn("\n- " + "Z" * 40 + ": level 80", self.ask("characters"))

    def test_none_one_and_many(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok([]))
        self.assertEqual(self.ask("characters"), "You have no characters.")
        self.answer("/v2/characters", _ok([{"name": "Solo"}]))
        self.assertEqual(self.ask("characters"), "Your 1 character, most played first:\n- Solo: a character")
        self.answer("/v2/characters", _ok([_character(f"C{i:02d}", i) for i in range(25)]))
        said = self.ask("characters")
        self.assertIn("- C24:", said)
        self.assertNotIn("- C04:", said)
        self.assertTrue(said.endswith("\n…and 5 more."))

    def test_needs_the_characters_permission(self):
        self.save(permissions=("account",))
        self.assertEqual(self.ask("characters"), str(gw2_client.ScopeMissing(("characters",))))
        self.assertEqual(self.keys_sent(), [])


class TestWhatOneWears(AccountCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/characters", _ok(["Zojja Two", "Ana", "Anabel"]))
        self.answer("/v2/characters/Zojja Two/equipment", _ok(_EQUIPMENT))
        self.answer("/v2/items", _ok(_ITEMS))
        self.answer("/v2/itemstats", _ok([{"id": 161, "name": "Berserker's"}]))

    def test_what_is_worn_now_in_the_game_s_order(self):
        self.save(permissions=_ALL)
        said = self.ask("equipment", character="zojja two")
        self.assertEqual(said, "\n".join([
            "What Zojja Two wears now:",
            "Weapon set 1, main hand: Twilight with Superior Sigil of Force",
            "Head: Perfected Envoy Helmet (Berserker's) with Superior Rune of the Scholar, 2 infusions",
            "Feet: an item ArenaNet does not name",
            "Future Slot: Gizmo"]))
        # The name goes in the path, encoded, and nowhere else.
        [asked] = self.sent_to("/v2/characters/Zojja Two/equipment")
        self.assertIn(b"/v2/characters/Zojja%20Two/equipment", asked.url.raw_path)
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], "101,102,104,107,201,202")
        self.assertEqual(self.sent_to("/v2/itemstats")[0].url.params["ids"], "161")
        for request in self.sent_to("/v2/items") + self.sent_to("/v2/itemstats"):
            self.assertNotIn("Authorization", request.headers)

    def test_which_character(self):
        self.save(permissions=_ALL)
        self.assertEqual(self.ask("equipment", character="Zed"),
                         "You have no character called 'Zed'. Yours are: Zojja Two, Ana, Anabel.")
        self.assertEqual(self.ask("equipment", character="an"), "Which of these? Ana, Anabel.")
        # The whole name first, then the only one that holds it.
        self.answer("/v2/characters/Ana/equipment", _ok({"equipment": []}))
        self.assertEqual(self.ask("equipment", character=" ANA "), "Ana wears nothing ArenaNet lists.")
        self.assertTrue(self.ask("equipment", character="two").startswith("What Zojja Two wears now:"))
        self.assertEqual(self.asked("/v2/characters/Anabel/equipment"), 0)

    def test_shared_a_name_it_cannot_find_is_for_the_person_alone(self):
        """/gw2 equip shared: the list of characters is not the channel's."""
        self.save(permissions=_ALL)
        with self.assertRaises(gw2_tools.PrivateAnswer) as caught:
            gw2_tools.account("discord-1", None, "equipment", "Zed", shared=True)
        self.assertEqual(str(caught.exception), "You have no character called 'Zed'. Yours are: Zojja Two, Ana, Anabel.")
        with self.assertRaises(gw2_tools.PrivateAnswer):
            gw2_tools.account("discord-1", None, "equipment", "", shared=True)
        self.answer("/v2/characters/Ana/equipment", _ok({"equipment": []}))
        self.assertEqual(gw2_tools.account("discord-1", None, "equipment", "ana", shared=True),
                         "Ana wears nothing ArenaNet lists.")

    def test_a_name_is_one_segment_whatever_it_holds(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok(["Who?/x"]))
        self.answer("/v2/characters/Who?/x/equipment", _ok({"equipment": []}))
        self.assertEqual(self.ask("equipment", character="who"), "Who?/x wears nothing ArenaNet lists.")
        [asked] = self.sent_to("/v2/characters/Who?/x/equipment")
        self.assertTrue(asked.url.raw_path.startswith(b"/v2/characters/Who%3F%2Fx/equipment?"), asked.url.raw_path)
        self.assertEqual(set(asked.url.params), {"v"})

    def test_needs_builds_characters_and_inventories(self):
        self.save(permissions=("account", "characters"))
        self.assertEqual(self.ask("equipment", character="Ana"),
                         str(gw2_client.ScopeMissing(("builds", "inventories"))))
        self.assertEqual(self.keys_sent(), [])

    def test_the_name_reaches_no_log_line(self):
        self.save(permissions=_ALL)
        records: list[logging.LogRecord] = []
        handler = logging.Handler(logging.DEBUG)
        handler.emit = records.append
        root = logging.getLogger()
        root.addHandler(handler)
        before = root.level
        root.setLevel(logging.DEBUG)
        try:
            self.ask("equipment", character="Zojja Two")
            self.answer("/v2/characters/Zojja Two/equipment", _refused(400, "no such character"))
            with self.assertRaises(gw2_client.Refused):
                self.ask("equipment", character="Zojja Two")
        finally:
            root.setLevel(before)
            root.removeHandler(handler)
        logged = "\n".join(r.getMessage() for r in records)
        self.assertIn("/v2/characters", logged)
        self.assertNotIn("Zojja", logged)


class TestWhatSlotsAndKindsMean(unittest.TestCase):
    """gw2_account's slots and kind, read forgivingly: live, gpt-oss was
    refused four times by a strict list, then wrote a call that wasn't JSON."""

    GATHERING = ("gathering", ("Sickle", "Axe", "Pick"))

    def test_nothing_is_every_slot(self):
        for nothing in (None, "", "  ", [], [None, " "]):
            self.assertIsNone(gw2_tools._slots_asked(nothing), nothing)

    def test_a_group_however_it_is_said(self):
        for said in ("gathering", "Gathering", "GATHERING", "gathering tools", "Gathering_Tools", "gathering-tools",
                     "tools", "harvesting tools", ["Sickle", "Axe", "Pick"], ("pick", "sickle", "axe", "pick"),
                     ["harvesting sickle", "logging axe", "mining pick"], "sickle, axe and pick", "sickle/axe/pick",
                     ["gathering"], "Sickle AND Axe & Pick", "sickle_and_axe_and_pick", "sickle; axe; pick"):
            self.assertEqual(gw2_tools._slots_asked(said), self.GATHERING, said)
        for said, group in (("weapon", "weapons"), ("Weapons", "weapons"), ("armour", "armor"), ("relics", "relic"),
                            ("jade_bot", "jade bot"), ("Jade Bot", "jade bot"), ("jadebot", "jade bot"),
                            ("jewelry", "trinkets"), ("underwater", "aquatic"), ("fish", "fishing")):
            self.assertEqual(gw2_tools._slots_asked(said), (group, gw2_tools.SLOT_GROUPS[group]), said)
        for group, slots in gw2_tools.SLOT_GROUPS.items():
            self.assertEqual(gw2_tools._slots_asked(group), (group, slots))
            self.assertEqual(gw2_tools._slots_asked(list(slots)), (group, slots))

    def test_a_slot_by_its_name_or_ours(self):
        for said in ("mining pick", "Pick", "picks", "pickaxe", "mining_pick", "Mining-Pick"):
            self.assertEqual(gw2_tools._slots_asked(said), ("mining pick", ("Pick",)), said)
        for said in ("Helm", "helmet", "Helmets", "head"):
            self.assertEqual(gw2_tools._slots_asked(said), ("head", ("Helm",)), said)
        for said in ("accessories", "Accessory", ["Accessory1", "accessory 2"]):        # not every trinket
            self.assertEqual(gw2_tools._slots_asked(said),
                             ("accessory 1 and accessory 2", ("Accessory1", "Accessory2")), said)
        self.assertEqual(gw2_tools._slots_asked("rings"), ("ring 1 and ring 2", ("Ring1", "Ring2")))
        self.assertEqual(gw2_tools._slots_asked("weapon set 1, main hand"), ("weapon set 1, main hand", ("WeaponA1",)))
        self.assertEqual(gw2_tools._slots_asked(["fishing rod", "mining pick"]),
                         ("mining pick and fishing rod", ("Pick", "FishingRod")))
        self.assertEqual(gw2_tools._slots_asked("sickle, pick and rod"),
                         ("harvesting sickle, mining pick and fishing rod", ("Sickle", "Pick", "FishingRod")))
        for slot, said in gw2_tools._SLOTS.items():
            if slot not in [s for slots in gw2_tools.SLOT_GROUPS.values() if len(slots) == 1 for s in slots]:
                self.assertEqual(gw2_tools._slots_asked(slot), (said.lower(), (slot,)))
                self.assertEqual(gw2_tools._slots_asked(said), (said.lower(), (slot,)))

    def test_whole_groups_are_called_by_their_names(self):
        weapons, armor = gw2_tools.SLOT_GROUPS["weapons"], gw2_tools.SLOT_GROUPS["armor"]
        self.assertEqual(gw2_tools._slots_asked("armor and weapons"), ("weapons and armor", weapons + armor))
        self.assertEqual(gw2_tools._slots_asked(["head", "weapons"]), ("weapons and head", weapons + ("Helm",)))
        self.assertEqual(gw2_tools._slots_asked(["fishing rod", "gathering", "relic"]),
                         ("relic, gathering and fishing rod", ("Relic", "Sickle", "Axe", "Pick", "FishingRod")))
        self.assertEqual(gw2_tools._slots_asked(["Sickle", "Pick"]),
                         ("harvesting sickle and mining pick", ("Sickle", "Pick")))

    def test_a_word_it_cannot_read_is_said_to_the_model(self):
        for said in ("hats", ["gathering", "spoons"], 3, "sickle and spoons"):
            with self.subTest(said=said), self.assertRaises(ValueError) as caught:
                gw2_tools._slots_asked(said)
            self.assertIn("is no kind of equipment slot. Give one of weapons, armor, trinkets", str(caught.exception))
            self.assertIn('or a slot\'s name, such as "mining pick"', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            gw2_tools._slots_asked("x" * 300)
        self.assertLess(len(str(caught.exception)), 300)
        # No slash said back: the model would hear only that the tool failed.
        for said in ("C:\\gear", "hats\\\\caps"):
            with self.subTest(said=said), self.assertRaises(ValueError) as caught:
                gw2_tools._slots_asked(said)
            self.assertIsNone(mister_fritz._MENTIONS_A_PATH.search(str(caught.exception)), str(caught.exception))

    def test_kinds_however_they_are_said(self):
        for nothing in (None, "", "  "):
            self.assertIsNone(gw2_tools._kind_asked(nothing))
        for said, kind in (("skins", "skins"), ("Skin", "skins"), ("SKINS", "skins"), ("mail carriers", "mailcarriers"),
                           ("mail_carrier", "mailcarriers"), ("Mailcarrier", "mailcarriers"), ("home nodes", "nodes"),
                           ("node", "nodes"), ("Home Cats", "cats"), ("mini", "minis"), ("dye", "dyes")):
            self.assertEqual(gw2_tools._kind_asked(said), kind, said)
        for name in gw2_tools.UNLOCKS:
            self.assertEqual(gw2_tools._kind_asked(name), name)
        with self.assertRaises(ValueError) as caught:
            gw2_tools._kind_asked("hats")
        self.assertIn("'hats' is no collection I can count. Give one of dyes, skins", str(caught.exception))
        self.assertIn("or leave it out to count every one", str(caught.exception))
        for said in ("home", "Home ", "skins/dyes/minis", "C:\\skins"):          # "home" is two, not every one
            with self.subTest(said=said), self.assertRaises(ValueError) as caught:
                gw2_tools._kind_asked(said)
            self.assertIn("is no collection I can count. Give one of dyes", str(caught.exception))
            self.assertIsNone(mister_fritz._MENTIONS_A_PATH.search(str(caught.exception)), str(caught.exception))


class TestOneKindOnEveryCharacter(AccountCase):
    """gw2_account(what="equipment", slots=...): with a character, only those
    slots; without, those slots on every character, in one request."""

    _GATHERING = [
        {"id": 401, "slot": "Pick", "location": "Equipped"},
        {"id": 402, "slot": "Sickle", "location": "Equipped", "upgrades": [403]},
        {"id": 404, "slot": "Axe", "location": "Armory"},
        {"id": 101, "slot": "Helm", "location": "Equipped", "stats": {"id": 161}}]
    _ANA = [{"id": 405, "slot": "Axe", "location": "EquippedFromLegendaryArmory"}]

    def setUp(self):
        super().setUp()
        self.answer("/v2/characters", _ok(["Zojja Two", "Ana", "Anabel"]))
        self.answer("/v2/characters/Zojja Two/equipment", _ok({"equipment": self._GATHERING}))
        self.answer("/v2/items", _ok([{"id": 401, "name": "Unbound Mining Pick"},
                                      {"id": 402, "name": "Consortium Harvesting Sickle"},
                                      {"id": 403, "name": "Glyph of the Harvester"},
                                      {"id": 405, "name": "Bone Logging Axe"},
                                      {"id": 101, "name": "Perfected Envoy Helmet"}]))
        self.answer("/v2/itemstats", _ok([{"id": 161, "name": "Berserker's"}]))
        self.save(permissions=_ALL)

    def every(self, characters):
        """/v2/characters?ids=all as these (name, hours, equipment)."""
        self.answer("/v2/characters", _ok([_character(name, hours, equipment=worn)
                                           for name, hours, worn in characters]))

    def test_the_groups_cover_every_slot_once(self):
        grouped = [slot for slots in gw2_tools.SLOT_GROUPS.values() for slot in slots]
        self.assertEqual(sorted(grouped), sorted(gw2_tools._SLOTS))

    def test_every_character_in_one_request_most_played_first(self):
        self.every([("Anabel", 3, []), ("Zojja Two", 900, self._GATHERING), ("Ana", 40, self._ANA)])
        said = self.ask("equipment", slots="gathering")
        self.assertEqual(said, "\n".join([
            "What each character wears now, of their gathering, most played first:",
            "- Zojja Two: Harvesting sickle: Consortium Harvesting Sickle with Glyph of the Harvester; "
            "Mining pick: Unbound Mining Pick",
            "- Ana: Logging axe: Bone Logging Axe",
            "- Anabel: nothing there"]))
        [asked] = self.sent_to("/v2/characters")                            # one request, for them all
        self.assertEqual(asked.url.params["ids"], "all")
        self.assertEqual([r.url.path for r in self.requests if "equipment" in r.url.path], [])
        self.assertEqual(len(self.sent_to("/v2/items")), 1)                 # the names asked once, together
        self.assertEqual(self.sent_to("/v2/items")[0].url.params["ids"], "401,402,403,405")
        self.assertEqual(self.sent_to("/v2/itemstats"), [])                 # none of these has stats
        for request in self.sent_to("/v2/items"):
            self.assertNotIn("Authorization", request.headers)

    def test_one_character_s_slots_of_a_kind(self):
        self.assertEqual(self.ask("equipment", character="zojja", slots="gathering"), "\n".join([
            "What Zojja Two wears now, of its gathering:",
            "Harvesting sickle: Consortium Harvesting Sickle with Glyph of the Harvester",
            "Mining pick: Unbound Mining Pick"]))
        self.answer("/v2/characters/Anabel/equipment", _ok({"equipment": []}))
        self.assertEqual(self.ask("equipment", character="Anabel", slots="gathering"),
                         "Anabel wears nothing ArenaNet lists in its gathering slots.")
        self.assertEqual(self.ask("equipment", character="Anabel", slots="pick"),
                         "Anabel wears nothing ArenaNet lists in its mining pick slot.")
        self.assertEqual(self.ask("equipment", character="zojja", slots="armor"),
                         "What Zojja Two wears now, of its armor:\nHead: Perfected Envoy Helmet (Berserker's)")
        self.assertTrue(self.ask("equipment", character="zojja").startswith("What Zojja Two wears now:\nHead:"))

    def test_a_slot_group_given_as_kind(self):
        """With thinking off, Gemma 4 asked for the gathering tools with
        kind="gathering" (the collections' argument), was told "Which
        character?", and read each character in turn."""
        self.assertEqual(self.ask("equipment", character="zojja", kind="Harvesting tools"),
                         self.ask("equipment", character="zojja", slots="gathering"))
        self.every([("Zojja Two", 900, self._GATHERING), ("Ana", 40, self._ANA)])
        # A kind that names no slots is left out, as before.
        for kind in ("skins", " "):
            self.assertEqual(self.ask("equipment", kind=kind), self.ask("equipment"))
        self.assertTrue(self.ask("equipment").startswith("Each of your 2 characters' equipment templates"))
        want = self.ask("equipment", slots="gathering")
        self.assertTrue(want.startswith("What each character wears now, of their gathering"))
        before = len(self.requests)
        self.assertEqual(self.ask("equipment", kind="gathering"), want)
        made = [r.url.path for r in self.requests[before:] if "characters" in r.url.path]
        self.assertEqual(made, ["/v2/characters"])                           # one request, for them all
        # slots given win over a kind.
        self.assertEqual(self.ask("equipment", kind="weapons", slots="gathering"), want)
        self.assertEqual(self.ask("equipment", kind="skins", slots="gathering"), want)

    def test_no_characters_and_more_than_are_shown(self):
        self.answer("/v2/characters", _ok([]))
        self.assertEqual(self.ask("equipment", slots="gathering"), "You have no characters.")
        shown = gw2_tools.CHARACTERS_SHOWN
        self.every([(f"C{i:02d}", 100 - i, []) for i in range(shown + 3)])
        said = self.ask("equipment", slots="gathering")
        self.assertIn(f"- C{shown - 1:02d}: nothing there", said)
        self.assertNotIn(f"- C{shown:02d}:", said)
        self.assertTrue(said.endswith("\n…and 3 more characters, not shown: name one to see it."), said)
        self.every([(f"C{i:02d}", 100 - i, []) for i in range(shown + 1)])
        self.assertTrue(self.ask("equipment", slots="gathering").endswith(
            "\n…and 1 more character, not shown: name one to see it."))
        self.every([(f"C{i:02d}", 100 - i, []) for i in range(shown)])
        self.assertNotIn("…and", self.ask("equipment", slots="gathering"))

    def test_a_long_answer_keeps_whole_characters_and_says_how_many_are_left(self):
        names = [f"Character number {i:02d}" for i in range(gw2_tools.CHARACTERS_SHOWN)]
        worn = [{"id": 500 + i, "slot": slot, "location": "Equipped"}
                for i, slot in enumerate(gw2_tools.SLOT_GROUPS["armor"])]
        self.every([(name, 100 - i, worn) for i, name in enumerate(names)])
        self.answer("/v2/items", _ok([{"id": 500 + i, "name": "A rather long armour piece name " * 2}
                                      for i in range(6)]))
        said = self.ask("equipment", slots="armor")
        lines = said.split("\n")
        self.assertGreater(len(said), gw2_tools.MAX_CHARS)
        self.assertLessEqual(len(said), gw2_tools.EVERY_CHARACTER_MAX_CHARS)
        self.assertNotIn(gw2_tools._CUT.strip(), said)                    # never cut part way through one
        kept = [line for line in lines if line.startswith("- ")]
        self.assertTrue(all(line.count("; ") == 5 for line in kept))       # each character whole
        self.assertEqual(lines[-1], f"…and {len(names) - len(kept)} more characters, not shown: name one to see it.")
        # As full as whole lines allow: one more would not fit.
        self.assertGreater(len(said) + len(kept[0]) + 1, gw2_tools.EVERY_CHARACTER_MAX_CHARS)
        self.answer("/v2/characters", _ok(names))
        for name in names[:1]:
            self.answer(f"/v2/characters/{name}/equipment", _ok({"equipment": worn}))
        # One character's slots keep the usual cap; all it wears, with its
        # other templates after, has the longer one.
        for cap, slots in (("MAX_CHARS", "armor"), ("EVERY_CHARACTER_MAX_CHARS", None)):
            with patch.object(gw2_tools, cap, 150):
                named = self.ask("equipment", character="Character number 00", slots=slots)
                self.assertTrue(named.endswith(gw2_tools._CUT) and len(named) <= 150, named)
        with patch.object(gw2_tools, "MAX_CHARS", 150):
            self.every([(name, 100 - i, worn) for i, name in enumerate(names)])
            self.assertEqual(self.ask("equipment", slots="armor"), said)

    def test_the_note_has_its_room_to_the_character(self):
        self.every([(f"C{i}", 10 - i, []) for i in range(3)])
        head = "What each character wears now, of their gathering, most played first:"
        line = "- C0: nothing there"
        note = gw2_tools._LEFT_OUT.format(n=2, s="s")
        exact = len(head) + 1 + len(line) + 1 + len(note)
        with patch.object(gw2_tools, "EVERY_CHARACTER_MAX_CHARS", exact):
            self.assertEqual(self.ask("equipment", slots="gathering"), "\n".join([head, line, note]))
        with patch.object(gw2_tools, "EVERY_CHARACTER_MAX_CHARS", exact - 1):
            self.assertEqual(self.ask("equipment", slots="gathering"),
                             "\n".join([head, gw2_tools._LEFT_OUT.format(n=3, s="s")]))

    def test_taken_before_the_item_names_fail(self):
        self.every([("Ana", 40, self._ANA)])
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/items", httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("equipment", slots="gathering")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_through_the_tool_slots_as_words_and_a_stray_kind(self):
        self.every([("Zojja Two", 900, self._GATHERING)])
        tool = self.account()
        listed = self.call(tool, what="equipment", slots=["Sickle", "Axe", "Pick"])
        self.assertTrue(listed.startswith("What each character wears now, of their gathering, most played first:"))
        self.assertEqual(self.call(tool, what="equipment", slots="Gathering Tools"), listed)
        self.assertEqual(self.call(tool, what="equipment", slots="gathering", kind="tools"), listed)  # kind not read
        self.answer("/v2/characters", _ok(["Zojja Two"]))
        self.assertTrue(self.call(tool, what="equipment", character="Zojja Two", slots="mining pick")
                        .startswith("What Zojja Two wears now, of its mining pick:\nMining pick: Unbound"))
        sent = len(self.keys_sent())
        with self.assertRaises(ValueError):
            self.call(tool, what="equipment", slots="hats")
        self.assertEqual(len(self.keys_sent()), sent)                      # refused before the key

    def test_shared_every_character_is_refused_before_the_key_is_sent(self):
        self.at("2026-12-09T12:00:00+00:00")
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")                               # a try is due
        due = gw2_store.status("discord-1")
        with self.assertRaises(gw2_tools.PrivateAnswer) as caught:
            gw2_tools.account("discord-1", None, "equipment", "", shared=True, slots="gathering")
        self.assertEqual(str(caught.exception), "Which character? Name one to show it here.")
        self.assertEqual(self.keys_sent(), [])
        self.assertEqual(gw2_store.status("discord-1"), due)                # the try is not spent

    def test_needs_what_equipment_needs(self):
        self.save(permissions=("account", "characters"))
        self.assertEqual(self.ask("equipment", slots="gathering"),
                         str(gw2_client.ScopeMissing(("builds", "inventories"))))
        self.assertEqual(self.keys_sent(), [])


class TestTheVault(AccountCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/account/wizardsvault/daily", _ok(_VAULT_DAILY))
        self.answer("/v2/account/wizardsvault/weekly", _ok(_VAULT_WEEKLY))
        self.answer("/v2/account/wizardsvault/special", _ok(_VAULT_SPECIAL))

    def test_as_of_the_last_login_then_the_public_dailies(self):
        self.save(permissions=_ALL)
        said = self.ask("vault")
        self.assertEqual(said, "\n".join([
            "The Wizard's Vault, as of your last login (up to an hour old):",
            "Daily: 2 of 3 done. The daily reward needs 4 objectives, 2 counted so far: not claimed yet.",
            "- Complete 5 events (PvE): claimed",
            "- Win a PvP match (PvP): done",
            "- Gather 1000 things (PvE): 250 of 1,000",
            "Weekly: 1 of 1 done. The weekly reward needs 6 objectives, 6 counted so far: claimed.",
            "- Weekly thing (WvW): claimed",
            "Special: 2 of 4 done, 1 claimed.",
            "Today's and tomorrow's public dailies:",
            "Daily Fractals, today: Daily Tier 4 Nightmare; Daily Recommended Fractal—Scale 5",
            "Daily End of Dragons, today: Daily Echovald Wilds Forager",
            "Daily Fractals, tomorrow: Daily Tier 4 Aquatic Ruins",
            "Daily End of Dragons, tomorrow: Wandering Cantha"]))
        # When the game last saved the account, then each part.
        self.assertEqual(len(self.keys_sent()), 4)

    def saved(self, when, now="2026-12-09T12:00:00"):
        self.save(permissions=_ALL)
        self.answer("/v2/account", _ok({"id": "x", "last_modified": when}))
        with patch.object(gw2_tools, "_utc_now", lambda: datetime.fromisoformat(now + "+00:00")), \
                patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"):
            return self.ask("vault").splitlines()

    def test_not_since_the_daily_reset(self):
        """Until they log in, ArenaNet's lists are those of the last day
        played: never said to be today's."""
        said = self.saved("2026-12-08T23:10:00Z")
        self.assertEqual(said[:2], [
            "The Wizard's Vault:",
            "Nothing is shown for today's objectives: the game last saved your account on Tuesday at 5:10 PM CST, "
            "before the reset, so its lists are from before it. They catch up once you log in."])
        self.assertTrue(said[2].startswith("Weekly: 1 of 1 done."), said)
        self.assertFalse([line for line in said if line.startswith("Daily:")])
        self.assertEqual(self.sent_to("/v2/account/wizardsvault/daily"), [])

    def test_nor_the_weekly_one(self):
        said = self.saved("2026-11-02T18:00:00Z")
        # The day named by its date, once it is no longer of this week.
        self.assertTrue(said[1].startswith("Nothing is shown for today's objectives or this week's: the game last "
                                           "saved your account on 2 November at 12:00 PM CST"), said[1])
        self.assertTrue(said[2].startswith("Special: 2 of 4 done"), said)
        self.assertEqual(self.sent_to("/v2/account/wizardsvault/weekly"), [])

    def test_nor_the_weekly_one_alone(self):
        said = self.saved("2026-12-07T05:00:00Z", now="2026-12-07T09:00:00")          # Monday, reset at 07:30
        self.assertTrue(said[1].startswith("Nothing is shown for this week's objectives: the game last saved"), said[1])
        self.assertTrue(said[2].startswith("Daily: 2 of 3"), said)

    def test_saved_since_or_unknown(self):
        for when in ("2026-12-09T00:00:00Z", None, "yesterday"):
            with self.subTest(when=when):
                said = self.saved(when)
                self.assertEqual(said[0], "The Wizard's Vault, as of your last login (up to an hour old):")
                self.assertTrue(said[1].startswith("Daily: 2 of 3"))

    def test_taken_before_a_later_part_fails(self):
        self.save(permissions=_ALL)
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/account/wizardsvault/weekly", httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("vault")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_only_the_allowlisted_categories(self):
        """Festival categories are listed all year, so only these are asked
        for, and one sent anyway is left out."""
        self.assertEqual(gw2_tools.DAILY_CATEGORIES, (88, 321, 475))
        self.save(permissions=_ALL)
        said = self.ask("vault")
        [asked] = self.sent_to("/v2/achievements/categories")
        self.assertEqual(asked.url.params["ids"], "88,321,475")
        self.assertNotIn("Authorization", asked.headers)
        self.assertNotIn("Halloween", said)
        self.assertNotIn("Mad King", said)
        self.assertNotIn("9001", self.sent_to("/v2/achievements")[0].url.params["ids"])

    def test_asked_for_once_a_utc_day(self):
        self.save(permissions=_ALL)
        self.ask("vault")
        self.ask("vault")
        self.assertEqual(self.asked("/v2/achievements/categories"), 1)
        self.assertIsNone(gw2_tools._DAILIES[1])            # whole, and settled: all day
        self.utc[0] = datetime(2026, 12, 10, 0, 20, tzinfo=timezone.utc)
        self.ask("vault")
        self.assertEqual(self.asked("/v2/achievements/categories"), 2)

    def test_kept_a_few_minutes_when_not_whole_or_just_after_the_reset(self):
        """An empty answer, one naming fewer than it lists, or any in the first
        minutes after 00:00 UTC is asked for again after DAILIES_RETRY_S."""
        self.save(permissions=_ALL)
        cases = (("empty", lambda: self.answer("/v2/achievements/categories", _ok([]))),
                 ("a name missing", lambda: self.answer("/v2/achievements", _ok(_ACHIEVEMENTS[1:]))),
                 ("just after the reset", lambda: self.utc.__setitem__(0, datetime(2026, 12, 9, 0, 9, 59,
                                                                                    tzinfo=timezone.utc))))
        for name, arrange in cases:
            with self.subTest(case=name):
                gw2_tools._DAILIES = None
                self.answer("/v2/achievements/categories", _ok(_CATEGORIES))
                self.answer("/v2/achievements", _ok(_ACHIEVEMENTS))
                self.utc[0] = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
                arrange()
                asked = self.asked("/v2/achievements/categories")
                self.ask("vault")
                self.ask("vault")
                self.assertEqual(self.asked("/v2/achievements/categories"), asked + 1)
                expires = gw2_tools._DAILIES[1]
                self.assertIsNotNone(expires)
                with patch.object(gw2_tools.time, "monotonic", return_value=expires + 0.001):
                    self.ask("vault")
                self.assertEqual(self.asked("/v2/achievements/categories"), asked + 2)
        self.assertEqual(gw2_tools.DAILIES_SETTLE_S, 600)
        self.assertEqual(gw2_tools.DAILIES_RETRY_S, 300)

    def test_the_dailies_are_an_extra(self):
        """ArenaNet failing to list them costs that line alone: the Vault, or
        the missing permission, is still said, and nothing failed is kept."""
        failures = (("categories 500", "/v2/achievements/categories", httpx.Response(500, json={})),
                    ("categories off", "/v2/achievements/categories", _refused(503, "API not active")),
                    ("names off", "/v2/achievements", _refused(503, "API not active")),
                    ("a timeout", "/v2/achievements/categories", httpx.ReadTimeout("timed out")))
        for permissions in (_ALL, ("account",)):
            for name, path, failing in failures:
                with self.subTest(permissions=permissions, failure=name):
                    self.save(permissions=permissions)
                    gw2_tools._DAILIES = None
                    self.answer("/v2/achievements/categories", _ok(_CATEGORIES))
                    self.answer("/v2/achievements", _ok(_ACHIEVEMENTS))
                    self.answer(path, failing)
                    sent = len(self.keys_sent())
                    said = self.ask("vault")
                    self.assertTrue(said.endswith("\nArenaNet could not list the public dailies just now."), said)
                    if permissions == _ALL:
                        self.assertTrue(said.startswith("The Wizard's Vault, as of your last login"), said)
                        self.assertIn("\nSpecial: 2 of 4 done, 1 claimed.\n", said)
                        self.assertEqual(len(self.keys_sent()), sent + 4)
                    else:
                        self.assertEqual(said, str(gw2_client.ScopeMissing(("progression",)))
                                         + "\nArenaNet could not list the public dailies just now.")
                        self.assertEqual(len(self.keys_sent()), sent)
                    self.assertIsNone(gw2_tools._DAILIES)

    def test_without_progression_the_public_dailies_alone(self):
        self.save(permissions=("account",))
        said = self.ask("vault")
        self.assertTrue(said.startswith(str(gw2_client.ScopeMissing(("progression",)))
                                        + "\nToday's and tomorrow's public dailies:\nDaily Fractals, today:"), said)
        self.assertEqual(self.keys_sent(), [])
        self.answer("/v2/achievements/categories", _ok([]))
        gw2_tools._DAILIES = None
        self.assertTrue(self.ask("vault").endswith("\nArenaNet lists no public dailies just now."))

    def test_odd_answers(self):
        self.save(permissions=_ALL)
        self.answer("/v2/account/wizardsvault/daily", _ok([]))
        self.answer("/v2/account/wizardsvault/weekly", _ok({"objectives": "junk", "meta_progress_current": 1,
                                                            "meta_progress_complete": 2, "meta_reward_claimed": "yes"}))
        self.answer("/v2/account/wizardsvault/special", _ok({"objectives": [{"title": "T", "claimed": "yes"}]}))
        self.answer("/v2/achievements/categories", _ok([{"id": 88, "name": None, "achievements": [6001, "x", {"id": "6002"}],
                                                         "tomorrow": "junk"}, {"id": "321"}, "junk"]))
        said = self.ask("vault")
        self.assertIn("\nDaily: 0 of 0 done.\nWeekly: 0 of 0 done. The weekly reward needs 2 objectives, 1 counted so far: "
                      "not claimed yet.\n"
                      "Special: 0 of 1 done, 0 claimed.\n", said)
        self.assertTrue(said.endswith("\nDailies, today: Daily Tier 4 Nightmare"), said)


class TestTheMasteries(AccountCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/account/mastery/points", _ok(_MASTERY_POINTS))
        self.answer("/v2/account/masteries", _ok(_MASTERIES_HELD))
        self.answer("/v2/masteries", _ok(_MASTERIES_PUBLIC))

    def test_points_and_tracks(self):
        """ArenaNet's level is the last one trained, counted from 0 (checked
        against the points spent, 2026-12-09)."""
        self.save(permissions=_ALL)
        self.assertEqual(self.ask("progress"), "\n".join([
            "Mastery points, by region:",
            "- Central Tyria: 80 earned, 75 spent, 5 to spend",
            "- Heart of Thorns: 60 earned, 60 spent",
            "Mastery tracks: 1 complete, 2 under way, 2 not started.",
            "- Gliding: 3 of 6 levels",
            "- Skyscale: 1 of 6 levels"]))

    def test_the_public_tracks_once_a_day(self):
        self.save(permissions=_ALL)
        self.ask("progress")
        self.ask("progress")
        self.assertEqual(self.asked("/v2/masteries"), 1)
        with patch.object(gw2_tools.time, "monotonic", return_value=gw2_tools._MASTERIES[0] + 24 * 3600 + 1):
            self.ask("progress")
        self.assertEqual(self.asked("/v2/masteries"), 2)
        self.answer("/v2/masteries", _ok([{"id": 1, "name": "No levels", "levels": []}]))
        gw2_tools._MASTERIES = None
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("progress")

    def test_taken_before_the_public_names_fail(self):
        self.save(permissions=_ALL)
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/masteries", httpx.Response(500, json={}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("progress")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_many_under_way_and_none_held(self):
        self.save(permissions=_ALL)
        self.answer("/v2/masteries", _ok([{"id": i, "name": f"T{i:02d}", "order": i, "levels": [{}] * 9}
                                          for i in range(20)]))
        self.answer("/v2/account/masteries", _ok([{"id": i, "level": 1} for i in range(20)]))
        said = self.ask("progress")
        self.assertIn("- T11: 2 of 9 levels", said)
        self.assertNotIn("T12", said)
        self.assertTrue(said.endswith("\n…and 8 more under way."))
        self.answer("/v2/account/mastery/points", _ok({}))
        self.answer("/v2/account/masteries", _ok({}))
        gw2_tools._MASTERIES = None
        self.assertEqual(self.ask("progress"), "ArenaNet lists no mastery points for you.\n"
                                               "Mastery tracks: 0 complete, 0 under way, 20 not started.")

    def test_needs_progression(self):
        self.save(permissions=("account", "unlocks"))
        self.assertEqual(self.ask("progress"), str(gw2_client.ScopeMissing(("progression",))))
        self.assertEqual(self.keys_sent(), [])


class TestTheUnlocks(AccountCase):

    def setUp(self):
        super().setUp()
        for kind, (mine, everyone, _, _) in gw2_tools.UNLOCKS.items():
            self.answer(mine, _ok(list(range(len(kind)))))
            self.answer(everyone, _ok([0], **{"X-Result-Total": str(1000 * len(kind))}))

    def test_one_collection(self):
        self.save(permissions=_ALL)
        self.assertEqual(self.ask("unlocks", kind="skins"), "Skins: 5 of 5,000")
        [total] = self.sent_to("/v2/skins")
        self.assertEqual((total.url.params["page"], total.url.params["page_size"]), ("0", "1"))
        self.assertNotIn("Authorization", total.headers)

    def test_a_kind_as_a_model_says_it(self):
        self.save(permissions=_ALL)
        for said in ("Skin", "SKINS", " skins "):
            self.assertEqual(self.ask("unlocks", kind=said), "Skins: 5 of 5,000", said)
        self.assertEqual(self.ask("unlocks", kind="Home Cats"), "Home instance cats: 4 of 4,000")
        self.assertEqual(self.ask("unlocks", kind="mail carrier"), "Mail carriers: 12 of 12,000")
        sent = len(self.keys_sent())
        with self.assertRaises(ValueError):
            self.ask("unlocks", kind="hats")
        self.assertEqual(len(self.keys_sent()), sent)
        self.save(permissions=("account", "unlocks"))
        self.assertEqual(self.ask("unlocks", kind="home nodes"), str(gw2_client.ScopeMissing(("progression",))))

    def test_all_of_them(self):
        self.save(permissions=_ALL)
        self.answer("/v2/account/mounts/types", _ok(["raptor", "roller_beetle"]))
        self.answer("/v2/mounts/types", _ok(["raptor"], **{"X-Result-Total": "10"}))
        self.assertEqual(self.ask("unlocks"), "\n".join([
            "Dyes: 4 of 4,000", "Skins: 5 of 5,000", "Miniatures: 5 of 5,000", "Glider skins: 7 of 7,000",
            "Mail carriers: 12 of 12,000", "Finishers: 9 of 9,000", "Outfits: 7 of 7,000", "Recipes: 7 of 7,000",
            "Titles: 6 of 6,000", "Mounts: 2 of 10: Raptor, Roller Beetle", "Mount skins: 6 of 6,000",
            "Jade bot skins: 8 of 8,000", "Skiff skins: 6 of 6,000", "Novelties: 9 of 9,000", "Emotes: 6 of 6,000",
            "Homestead decorations: 11 of 11,000 kinds, 0 in all", "Homestead glyphs: 6 of 6,000",
            "Home instance nodes: 5 of 5,000", "Home instance cats: 4 of 4,000"]))
        self.assertEqual(len(self.keys_sent()), 19)

    def test_nodes_and_cats_need_progression_too(self):
        self.save(permissions=("account", "unlocks"))
        said = self.ask("unlocks")
        self.assertTrue(said.endswith("\nHomestead glyphs: 6 of 6,000\nHome instance nodes and home instance cats "
                                      "need the progression permission, which your key lacks."), said)
        self.assertEqual(self.asked("/v2/account/home/nodes") + self.asked("/v2/account/home/cats"), 0)
        sent = len(self.keys_sent())
        for kind in ("nodes", "cats"):
            self.assertEqual(self.ask("unlocks", kind=kind), str(gw2_client.ScopeMissing(("progression",))))
        self.assertEqual(self.ask("unlocks", kind="dyes"), "Dyes: 4 of 4,000")
        self.assertEqual(len(self.keys_sent()), sent + 1)
        self.save(permissions=("account", "progression"))
        self.assertEqual(self.ask("unlocks", kind="cats"), str(gw2_client.ScopeMissing(("unlocks",))))

    def test_finishers_with_charges_left_are_not_unlocked(self):
        self.save(permissions=_ALL)
        self.answer("/v2/account/finishers", _ok([{"id": 1, "permanent": True}, {"id": 2, "permanent": False, "quantity": 3},
                                                  {"id": 3, "permanent": True}, {"id": 4}]))
        self.assertEqual(self.ask("unlocks", kind="finishers"), "Finishers: 3 of 9,000")

    def test_the_totals_once_a_day_and_none_when_arenanet_gives_none(self):
        self.save(permissions=_ALL)
        self.ask("unlocks", kind="dyes")
        self.ask("unlocks", kind="dyes")
        self.assertEqual(self.asked("/v2/colors"), 1)
        with patch.object(gw2_tools.time, "monotonic", return_value=gw2_tools._TOTALS["/v2/colors"][0] + 24 * 3600 + 1):
            self.ask("unlocks", kind="dyes")
        self.assertEqual(self.asked("/v2/colors"), 2)
        for header in ({}, {"X-Result-Total": "lots"}, {"X-Result-Total": "0"}):
            with self.subTest(header=header):
                gw2_tools._TOTALS.clear()
                self.answer("/v2/colors", _ok([0], **header))
                self.answer("/v2/account/dyes", _ok({"not": "a list"}))
                self.assertEqual(self.ask("unlocks", kind="dyes"), "Dyes: 0")
        # No total is not kept: the next call asks again.
        gw2_tools._TOTALS.clear()
        self.answer("/v2/colors", _ok([0]))
        self.ask("unlocks", kind="dyes")
        asked = self.asked("/v2/colors")
        self.ask("unlocks", kind="dyes")
        self.assertEqual(self.asked("/v2/colors"), asked + 1)

    def test_a_total_is_an_extra(self):
        """ArenaNet failing to count a collection costs its "of N" alone, and
        is asked again next time."""
        self.save(permissions=_ALL)
        for failing in (_refused(503, "API not active"), httpx.Response(500, json={}), httpx.ReadTimeout("timed out")):
            with self.subTest(failing=type(failing).__name__):
                self.answer("/v2/home/cats", failing)
                said = self.ask("unlocks")
                self.assertTrue(said.startswith("Dyes: 4 of 4,000\n"), said)
                self.assertTrue(said.endswith("\nHome instance cats: 4"), said)
                self.assertNotIn("/v2/home/cats", gw2_tools._TOTALS)


class TestTheBags(AccountCase):
    """gw2_account(what="bags"): what one character carries, or the most of
    each on every character, from one keyed request."""

    _ZOJJA = [{"id": 9001, "size": 20, "inventory": [{"id": 501, "count": 250}, {"id": 502, "count": 3}, None,
                                                      {"id": 501, "count": 50}, {"id": 504}]},
              None,                                                        # a bag slot with no bag
              {"id": 9002, "size": 10, "inventory": [{"id": 503, "count": 3}, {"id": "x"}, {"id": 505, "count": 0}]}]

    def setUp(self):
        super().setUp()
        self.answer("/v2/items", _ok([{"id": 501, "name": "Mystic Coin"}, {"id": 502, "name": "Glob of Ectoplasm"},
                                      {"id": 503, "name": "Bolt of Silk"}, {"id": 505, "name": "Empty Thing"}]))
        self.characters([("Anabel", 3, []), ("Zojja Two", 900, self._ZOJJA),
                         ("Ana", 40, [{"id": 9001, "size": 20, "inventory": [None] * 20}])])
        self.save(permissions=_ALL)

    def characters(self, listed):
        self.answer("/v2/characters", _ok([_character(name, hours, bags=bags) for name, hours, bags in listed]))

    def test_one_character_the_most_of_each_first(self):
        self.assertEqual(self.ask("bags", character="zojja"), "\n".join([
            "In Zojja Two's bags (2 bags, 6 of 30 slots used), the most of each first:",
            "- Mystic Coin ×300",                                          # two stacks, counted together
            "- Bolt of Silk ×3",                                           # a tie, by name
            "- Glob of Ectoplasm ×3",
            "- an item ArenaNet does not name (item 504) ×1"]))            # no count is one
        self.assertEqual(self.ask("bags", character="Ana"), "Ana's bags are empty (1 bag, 20 slots).")
        self.assertEqual(self.ask("bags", character="anabel"), "Anabel has no bags.")
        self.assertEqual(self.ask("bags", character="an"), "Which of these? Ana, Anabel.")
        self.assertEqual(self.ask("bags", character="Bob"),
                         "You have no character called 'Bob'. Yours are: Zojja Two, Ana, Anabel.")
        self.answer("/v2/characters", _ok([]))
        self.assertEqual(self.ask("bags", character="Ana"), "You have no characters.")

    def test_every_character_in_one_keyed_request(self):
        sent = len(self.keys_sent())
        self.assertEqual(self.ask("bags"), "\n".join([
            "What each character carries in their bags, most played first, the most of each first (name one for "
            "all of it):",
            "- Zojja Two (6 of 30 slots used): Mystic Coin ×300; Bolt of Silk ×3; Glob of Ectoplasm ×3; "
            "an item ArenaNet does not name (item 504) ×1",
            "- Ana (0 of 20 slots used): empty",
            "- Anabel: no bags"]))
        self.assertEqual(len(self.keys_sent()), sent + 1)
        [keyed] = [r for r in self.requests[-3:] if "Authorization" in r.headers]
        self.assertEqual((keyed.url.path, keyed.url.params["ids"]), ("/v2/characters", "all"))
        for request in self.sent_to("/v2/items"):
            self.assertNotIn("Authorization", request.headers)
        self.ask("bags", character="Ana")
        self.assertEqual(len(self.keys_sent()), sent + 2)                  # one for one character too

    def test_every_character_names_so_many_kinds_each(self):
        ana = [{"id": 9001, "size": 20, "inventory": [{"id": 600 + i, "count": 10 + i} for i in range(10)]}]
        zojja = [{"id": 9001, "size": 20, "inventory": [{"id": 700 + i, "count": 1} for i in range(9)]}]
        self.characters([("Ana", 40, ana), ("Zojja Two", 900, zojja)])
        said = self.ask("bags").split("\n")
        self.assertEqual(said[1].count("×"), gw2_tools.BAG_KINDS_EACH)
        self.assertTrue(said[1].endswith("; and 1 more kind"), said[1])
        self.assertTrue(said[1].startswith("- Zojja Two (9 of 20 slots used): an item ArenaNet does not name "
                                           "(item 700) ×1;"), said[1])
        self.assertTrue(said[2].endswith("; and 2 more kinds"), said[2])
        self.assertIn("an item ArenaNet does not name (item 609) ×19; an item ArenaNet does not name (item 608) ×18",
                      said[2])                                             # most first
        # Only the names of those shown are asked for.
        asked = {int(i) for r in self.sent_to("/v2/items") for i in r.url.params["ids"].split(",")}
        self.assertEqual(asked, set(range(602, 610)) | set(range(700, 708)))

    def test_named_kinds_shown_by_name_chosen_at_a_tie_by_id(self):
        self.answer("/v2/items", _ok([{"id": 600 + i, "name": n} for i, n in enumerate(
            ["Zinc Ore", "Yew Log", "Xenon", "Willow Log", "Vial of Blood", "Unid Gear", "Topaz", "Sapphire",
             "Aardvark Hide"])] + [{"id": 620, "name": "Ascended Ring"}, {"id": 621, "name": "Ascended Ring"}]))
        nine = [{"id": 9001, "size": 20, "inventory": [{"id": 600 + i} for i in range(9)]}]
        self.characters([("Ana", 40, nine)])
        line = self.ask("bags").split("\n")[1]
        self.assertEqual(line, "- Ana (9 of 20 slots used): Sapphire ×1; Topaz ×1; Unid Gear ×1; Vial of Blood ×1; "
                               "Willow Log ×1; Xenon ×1; Yew Log ×1; Zinc Ore ×1; and 1 more kind")  # not Aardvark
        rings = [{"id": 9001, "size": 20, "inventory": [{"id": 620}, {"id": 621}, {"id": 600, "count": 2}]}]
        self.characters([("Ana", 40, rings)])
        self.assertEqual(self.ask("bags", character="Ana").split("\n")[1:],
                         ["- Zinc Ore ×2", "- Ascended Ring (item 620) ×1", "- Ascended Ring (item 621) ×1"])
        self.assertIn("Zinc Ore ×2; Ascended Ring (item 620) ×1; Ascended Ring (item 621) ×1", self.ask("bags"))

    def test_odd_bags_and_slots(self):
        held, bags, used, size = gw2_tools._carried({"bags": [
            {"id": 1, "size": 5}, {"id": 2, "size": "8", "inventory": "x"}, {"id": 3, "size": -2, "inventory": [
                {"id": 501, "count": None}, {"id": True}, {"id": 501, "count": 4}, 7, {"count": 3}]}]})
        self.assertEqual((held, bags, used, size), ({501: 4}, 3, 2, 5))
        self.assertEqual(gw2_tools._carried({"bags": None}), ({}, 0, 0, 0))
        self.assertEqual(gw2_tools._carried({}), ({}, 0, 0, 0))

    def test_one_character_s_long_list_is_cut_between_lines_and_said(self):
        full = [{"id": 9001, "size": 400, "inventory": [{"id": 1000 + i, "count": 1000 - i} for i in range(400)]}]
        self.characters([("Ana", 40, full)])
        said = self.ask("bags", character="Ana")
        self.assertLessEqual(len(said), gw2_tools.BAGS_MAX_CHARS)
        last = said.split("\n")[-1]
        shown = said.count("\n- ")
        self.assertEqual(last, f"…and {400 - shown} more kinds of item, not shown: ask where one is by name.")
        self.assertTrue(said.split("\n")[-2].startswith("- an item ArenaNet does not name (item "))
        self.assertNotIn(gw2_tools._CUT, said)
        # One left out, said so: a last line longer than the note.
        self.answer("/v2/items", _ok([{"id": 501, "name": "Mystic Coin"}, {"id": 502, "name": "Glob of Ectoplasm"},
                                      {"id": 503, "name": "Bolt of Silk"}, {"id": 506, "name": "L" * 50}]))
        self.characters([("Zojja Two", 900, [{"id": 9001, "size": 20, "inventory": [
            {"id": 501, "count": 5 * 10 ** 9}, {"id": 506, "count": 10 ** 9}, {"id": 502, "count": 4 * 10 ** 9},
            {"id": 503, "count": 3 * 10 ** 9}]}])])
        head, *items = self.ask("bags", character="Zojja").split("\n")
        self.assertEqual(items[-1], "- " + "L" * 50 + " ×1,000,000,000")
        self.assertGreater(len("\n" + items[-1]), len("\n" + gw2_tools._KINDS_LEFT.format(n=4, s="s")))
        most = len("\n".join([head, *items[:-1]])) + len("\n" + gw2_tools._KINDS_LEFT.format(n=4, s="s"))
        with patch.object(gw2_tools, "BAGS_MAX_CHARS", most):
            self.assertEqual(self.ask("bags", character="Zojja"), "\n".join(
                [head, *items[:-1], "…and 1 more kind of item, not shown: ask where one is by name."]))

    def test_the_room_is_exact(self):
        lines = ["x" * 10] * 5
        note = lambda n: f"…{n} more"                                       # noqa: E731
        whole = gw2_tools._as_fit("H", lines, note, 100)
        self.assertEqual(whole, "\n".join(["H", *lines]))
        exact = len("H") + 3 * 11 + len("\n" + note(5))
        self.assertEqual(gw2_tools._as_fit("H", lines, note, exact), "\n".join(["H", *lines[:3], "…2 more"]))
        self.assertEqual(gw2_tools._as_fit("H", lines, note, exact - 1), "\n".join(["H", *lines[:2], "…3 more"]))
        self.assertEqual(gw2_tools._as_fit("H", lines[:1], note, 100, of=4), "H\nxxxxxxxxxx\n…3 more")
        # Whole when all of it fits, with no room kept for a note it doesn't need.
        self.assertEqual(gw2_tools._as_fit("H", lines, note, len(whole)), whole)
        self.assertEqual(gw2_tools._as_fit("H", lines, note, len(whole) - 1), "\n".join(["H", *lines[:4], "…1 more"]))
        self.assertTrue(gw2_tools._as_fit("H", lines, note, len(whole), of=6).endswith("…2 more"))

    def test_every_character_past_the_shown_and_the_cap(self):
        one = [{"id": 9001, "size": 20, "inventory": [{"id": 501, "count": 1}]}]
        self.characters([("N" * 30 + f"{i:02d}", 100 - i, one) for i in range(25)])
        said = self.ask("bags").split("\n")
        self.assertEqual(len(said), 1 + gw2_tools.CHARACTERS_SHOWN + 1)
        self.assertEqual(said[-1], "…and 5 more characters, not shown: name one to see it.")
        self.assertEqual(said[1], "- " + "N" * 30 + "00 (1 of 20 slots used): Mystic Coin ×1")   # most played
        with patch.object(gw2_tools, "BAGS_MAX_CHARS", 1000):
            said = self.ask("bags")
        self.assertLessEqual(len(said), 1000)
        shown = said.count("\n- ")
        self.assertTrue(said.endswith(f"…and {25 - shown} more characters, not shown: name one to see it."), said)

    def test_needs_characters_and_inventories(self):
        self.save(permissions=("account", "characters"))
        self.assertEqual(self.ask("bags"), str(gw2_client.ScopeMissing(("inventories",))))
        self.save(permissions=("account", "inventories"))
        self.assertEqual(self.ask("bags", character="Ana"), str(gw2_client.ScopeMissing(("characters",))))
        self.assertEqual(self.keys_sent(), [])

    def test_shared_names_no_character_but_the_one_asked(self):
        before = len(self.keys_sent())
        with self.assertRaises(gw2_tools.PrivateAnswer) as caught:
            gw2_tools.account("discord-1", None, "bags", "", shared=True)
        self.assertEqual(str(caught.exception), "Which character? Name one to show it here.")
        self.assertEqual(len(self.keys_sent()), before)                    # before the key
        with self.assertRaises(gw2_tools.PrivateAnswer) as caught:
            gw2_tools.account("discord-1", None, "bags", "Bob", shared=True)
        self.assertIn("Yours are: Zojja Two, Ana, Anabel.", str(caught.exception))
        self.assertTrue(gw2_tools.account("discord-1", None, "bags", "zojja", shared=True)
                        .startswith("In Zojja Two's bags"))

    def test_a_part_as_a_model_says_it(self):
        for said, part in (("Inventory", "bags"), ("bag", "bags"), (" BAGS ", "bags"), ("inventories", "bags"),
                           ("Wizard's Vault", "vault"), ("masteries", "progress"), ("gear", "equipment"),
                           ("Equipment", "equipment"), ("account", "summary"), ("character", "characters"),
                           ("progression", "progress"), ("Equipments", "equipment"), ("vaults", "vault"),
                           ("daily", "vault"), ("unlock", "unlocks")):
            self.assertEqual(gw2_tools._loose_part(said), part, said)
        for other in ("everything", "", None, 3, "collections", "s", "summaries"):  # collections: achievements
            self.assertEqual(gw2_tools._loose_part(other), other)
        self.assertTrue(self.ask("Inventory", character="zojja").startswith("In Zojja Two's bags"))
        with self.assertRaises(Exception):
            self.ask("everything")


class TestTheAccountTool(AccountCase):

    def test_its_schema_takes_no_key_token_or_user(self):
        self.save(permissions=_ALL)
        tool = self.account()
        self.assertEqual(set(tool.args), {"what", "character", "kind", "slots"})
        # Words, read forgivingly (_slots_asked, _kind_asked), each name said.
        for name in gw2_tools.SLOT_GROUPS:
            self.assertIn(f'"{name}"', tool.args["slots"]["description"])
        for name in gw2_tools.UNLOCKS:
            self.assertIn(name, tool.args["kind"]["description"])
        self.assertEqual(tool.args["what"]["enum"],
                         ["summary", "characters", "equipment", "vault", "today", "progress", "unlocks", "bags"])
        self.assertEqual(set(gw2_tools._SECTIONS), set(tool.args["what"]["enum"]))
        with self.assertRaises(Exception):
            self.ask("everything")

    def test_it_says_where_the_dailies_are(self):
        """Live, the model searched the web for the daily fractals first,
        and asked for every collection when only skins were wanted."""
        self.save(permissions=_ALL)
        tool = self.account()
        what, kind = tool.args["what"]["description"], tool.args["kind"]["description"]
        for words in ("daily fractals", "End of Dragons dailies", "raid bounties", "not the web"):
            self.assertIn(words, what)
        self.assertIn('"skins" for skins', kind)
        self.assertIn("only to count every collection", kind)
        self.assertIn("daily fractals, End of Dragons dailies and raid bounties", gw2_tools.ACCOUNT_LINE)
        # Live, asked which gathering tools each character had, it read
        # each character's whole equipment, four calls in, then said nothing.
        slots, character = tool.args["slots"]["description"], tool.args["character"]["description"]
        self.assertIn('"gathering" (the harvesting sickle, logging axe and mining pick)', slots)
        self.assertIn("in one call: ask so, not character by character", slots)
        self.assertIn('or one slot, such as "mining pick"', slots)
        self.assertIn("Leave it out for every character.", character)
        # Asked for every character's templates, with each piece's tier and
        # stats, he was told "Which character?" and made up the rest.
        self.assertIn("with no character, every equipment template of every character, with rarity and stats, in "
                      "one call", what)
        self.assertIn("every character's equipment templates with rarity and stats", gw2_tools.ACCOUNT_LINE)
        self.assertIn('For "equipment", "bags" or "characters"', character)
        self.assertIn("one kind of equipment on them all (gathering tools, say)", gw2_tools.ACCOUNT_LINE)
        # Live, asked to check every character's bags, it said no tool could,
        # and sent the person to "a third-party API".
        self.assertIn('"bags" (what one character carries in its bags; with no character, the most of each on '
                      'every character, in one call; where one item is, wherever it is: gw2_find_item)', what)
        self.assertIn("what is in their bags", gw2_tools.ACCOUNT_LINE)

    def test_every_part_looks_again_and_forgives(self):
        """Through _answer: a refused key between tries sends nothing; a part
        ArenaNet answers forgets the refusals."""
        self.answer("/v2/characters", _ok(["Ana"]))
        self.answer("/v2/characters/Ana/equipment", _ok({"equipment": []}))
        self.answer("/v2/account/wizardsvault/daily", _ok({}))
        self.answer("/v2/account/wizardsvault/weekly", _ok({}))
        self.answer("/v2/account/wizardsvault/special", _ok({}))
        self.answer("/v2/account/mastery/points", _ok({}))
        self.answer("/v2/account/masteries", _ok([]))
        self.answer("/v2/masteries", _ok(_MASTERIES_PUBLIC))
        self.answer("/v2/account/skins", _ok([]))
        self.answer("/v2/skins", _ok([], **{"X-Result-Total": "10"}))
        for what, args in (("summary", {}), ("characters", {}), ("equipment", {"character": "Ana"}),
                           ("equipment", {"slots": "gathering"}), ("vault", {}), ("progress", {}),
                           ("unlocks", {"kind": "skins"}), ("bags", {}), ("bags", {"character": "Ana"})):
            with self.subTest(what=what, args=args):
                self.save(permissions=_ALL)
                tool = self.account()                # as a cached agent holds it
                self.at("2026-12-09T12:00:00+00:00")
                gw2_store.refused("discord-1", gw2_store.status("discord-1"))
                sent = len(self.keys_sent())
                self.assertEqual(self.call(tool, what=what, **args), gw2_tools.NOT_TAKEN)
                self.assertEqual(len(self.keys_sent()), sent)
                self.at("2026-12-09T12:01:00+00:00")
                self.assertNotEqual(self.call(tool, what=what, **args), gw2_tools.NOT_TAKEN)
                self.assertEqual(gw2_store.status("discord-1").fail_count, 0)
                gw2_store.forget("discord-1")
                self.assertEqual(self.call(tool, what=what, **args), gw2_tools.NO_KEY)

    def test_each_has_a_notice(self):
        for name in gw2_tools.NAMES:
            self.assertIn(name, mister_fritz.TOOL_NOTICES)

    def test_never_past_the_cap(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters", _ok([_character("N" * 19 + f"{i:02d}", i) for i in range(60)]))
        with patch.object(gw2_tools, "CHARACTERS_SHOWN", 60), patch.object(gw2_tools, "EVERY_CHARACTER_MAX_CHARS",
                                                                           gw2_tools.MAX_CHARS):
            said = self.ask("characters")
        self.assertLessEqual(len(said), gw2_tools.MAX_CHARS)
        self.assertTrue(said.endswith(gw2_tools._CUT))

    def test_a_refusal_partway_counts(self):
        self.save(permissions=_ALL)
        self.answer("/v2/account/mastery/points", _ok({}))
        self.answer("/v2/account/masteries", _refused(400, "invalid key"))
        self.assertEqual(self.ask("progress"), gw2_tools.NOT_TAKEN)
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1)

    def test_a_refusal_after_its_own_success_counts(self):
        """With refusals before, the part's first answer forgets them; a
        refusal after it starts a new run, not lost to the row first read."""
        self.save(permissions=_ALL)
        gw2_store.refused("discord-1", gw2_store.status("discord-1"))
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/account/mastery/points", _ok({}))
        self.answer("/v2/account/masteries", _refused(400, "invalid key"))
        self.assertEqual(self.ask("progress"), gw2_tools.NOT_TAKEN)
        row = gw2_store.status("discord-1")
        self.assertEqual((row.fail_count, row.first_fail_at), (1, "2026-12-09T12:01:00+00:00"))

    def test_a_refusal_counted_meanwhile_is_forgotten(self):
        """Another call's refusal lands between this call's keyed answers:
        ArenaNet took every request of this one, so it is forgotten."""
        self.save(permissions=_ALL)
        self.answer("/v2/account/mastery/points", _ok({}))
        self.answer("/v2/account/masteries", _ok([]))

        def meanwhile():
            gw2_store.refused("discord-1", gw2_store.status("discord-1"))
            return {1: ("Exalted Lore", 5, 1)}

        with patch.object(gw2_tools, "_masteries", side_effect=meanwhile):
            self.assertTrue(self.ask("progress").startswith("ArenaNet lists no mastery points"))
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)


class TestEachCallLooksAgain(GW2Case):
    """A cached agent outlives the key it was built for."""

    def test_a_forgotten_key_is_not_sent(self):
        self.save()
        tool = self.wallet()
        gw2_store.forget("discord-1")
        flags = _Flags()
        self.assertEqual(self.call(tool, flags), gw2_tools.NO_KEY)
        self.assertTrue(flags.gw2_ran, "marked before anything else")
        self.assertEqual(self.requests, [])

    def test_a_key_replaced_without_the_permission(self):
        self.save()
        tool = self.wallet()
        self.save(key=_KEY2, permissions=("account",))
        said = self.call(tool)
        self.assertEqual(said, str(gw2_client.ScopeMissing(("wallet",))))
        self.assertIn("wallet permission", said)
        self.assertEqual(self.requests, [])

    def test_arenanet_s_403_is_the_same_sentence(self):
        self.save()
        self.answer("/v2/account/wallet", _refused(403, "requires scope wallet"))
        self.assertEqual(self.call(self.wallet()), str(gw2_client.ScopeMissing(("wallet",))))

    def test_any_other_refusal_is_raised_in_its_fixed_words(self):
        self.save()
        for answer, error in ((_refused(400, "ErrBadData"), gw2_client.AccountFailing),
                              (httpx.Response(500, json={}), gw2_client.Unavailable),
                              (_refused(503, "API not active"), gw2_client.Disabled)):
            self.answer("/v2/account/wallet", answer)
            with self.subTest(error=error.__name__), self.assertRaises(error):
                self.call(self.wallet())
        # ErrBadData never counts against the key.
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_a_timeout_is_left_for_the_retry_middleware(self):
        self.save()
        self.answer("/v2/account/wallet", httpx.ReadTimeout("timed out"))
        with self.assertRaises(httpx.ReadTimeout):
            self.call(self.wallet())

    def test_how_long_goes_to_the_log_not_the_metrics(self):
        self.save()
        before = set(get_health_snapshot()["latencies"])
        with self.assertLogs("gw2_tools", "INFO") as logs:
            self.call(self.wallet())
        self.assertRegex(logs.output[0], r"gw2: gw2_wallet ran in \d+\.\d s")
        self.assertEqual(set(get_health_snapshot()["latencies"]), before)


class TestWhenArenaNetStopsTakingIt(GW2Case):
    """A refusal counts; a refused key is tried again after 1 min, 10 min,
    1 h, then every 6 h; a run of five or more refusals through a day, with
    no day between two, rejects it, said once."""

    # On the backoff, from the first refusal to the one that rejects.
    RUN = ("2026-12-09T12:00:00+00:00", "2026-12-09T12:01:00+00:00", "2026-12-09T12:11:00+00:00",
           "2026-12-09T13:11:00+00:00", "2026-12-09T19:11:00+00:00", "2026-12-10T01:11:00+00:00",
           "2026-12-10T07:11:00+00:00", "2026-12-10T13:11:00+00:00")

    def refuse(self):
        self.answer("/v2/account/wallet", _refused(400, "invalid key"))

    def run_of_refusals(self, tool) -> list[str]:
        self.refuse()
        said = []
        for when in self.RUN:
            self.at(when)
            said.append(self.call(tool))
        return said

    def test_refused_then_tried_again_on_the_backoff(self):
        self.save()
        tool = self.wallet()
        self.refuse()
        self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
        row = gw2_store.status("discord-1")
        self.assertEqual((row.status, row.fail_count, row.first_fail_at), ("active", 1, self.clock[0]))
        sent = len(self.requests)
        for when, tries in (("2026-12-09T12:00:59+00:00", False), ("2026-12-09T12:01:00+00:00", True),
                            ("2026-12-09T12:10:59+00:00", False), ("2026-12-09T12:11:00+00:00", True),
                            ("2026-12-09T13:10:59+00:00", False), ("2026-12-09T13:11:00+00:00", True),
                            ("2026-12-09T19:10:59+00:00", False), ("2026-12-09T19:11:00+00:00", True),
                            ("2026-12-10T01:11:00+00:00", True)):
            self.at(when)
            with self.subTest(when=when):
                self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
                self.assertEqual(len(self.requests) > sent, tries)
                sent = len(self.requests)
        self.assertEqual(gw2_store.status("discord-1").first_fail_at, "2026-12-09T12:00:00+00:00")

    def test_a_success_forgets_the_refusals(self):
        self.save()
        tool = self.wallet()
        self.refuse()
        self.call(tool)
        self.answer("/v2/account/wallet", _ok(_WALLET))
        self.at("2026-12-09T12:01:00+00:00")
        self.assertIn("Karma: 50,000", self.call(tool))
        row = gw2_store.status("discord-1")
        self.assertEqual((row.fail_count, row.first_fail_at, row.checked_at),
                         (0, None, "2026-12-09T12:01:00+00:00"))

    def test_a_run_through_a_day_rejects_the_key_and_says_so_once(self):
        row = self.save()
        tool = self.wallet()
        # Seven refusals in 19 hours are not a day; the eighth, 25 hours on, is.
        self.assertEqual(self.run_of_refusals(tool), [gw2_tools.NOT_TAKEN] * 7 + [gw2_tools.REJECTED_NOW])
        self.assertEqual(self.asked("/v2/account/wallet"), 8)
        after = gw2_store.status("discord-1")
        self.assertEqual((after.fail_count, after.first_fail_at), (8, self.RUN[0]))
        self.assertEqual(after.status, "rejected")
        self.assertGreater(after.rev, row.rev)
        self.assertFalse(gw2_store.usable(after))
        self.assertIn(("gw2_key_rejected", {"user_id": "discord-1", "result": "refused_for_a_day"}),
                      self.audited)
        # Its ciphertext stays.
        self.assertEqual(self.column("SELECT COUNT(*) FROM gw2_keys WHERE ciphertext != ''"), [1])
        # Again: no key to use, nothing sent, nothing more said of the day.
        sent = len(self.requests)
        self.assertEqual(self.call(tool), gw2_tools.NO_KEY)
        self.assertEqual(len(self.requests), sent)

    def test_nor_a_day_without_five_refusals(self):
        self.save()
        tool = self.wallet()
        self.refuse()
        for when, said in (("2026-12-09T12:00:00+00:00", gw2_tools.NOT_TAKEN),
                           ("2026-12-10T11:00:00+00:00", gw2_tools.NOT_TAKEN),     # 23 h on: the run goes on
                           ("2026-12-10T11:10:00+00:00", gw2_tools.NOT_TAKEN),
                           ("2026-12-10T12:10:00+00:00", gw2_tools.NOT_TAKEN),     # a day, but four
                           ("2026-12-10T18:10:00+00:00", gw2_tools.REJECTED_NOW)):  # five
            self.at(when)
            with self.subTest(when=when):
                self.assertEqual(self.call(tool), said)

    def test_a_day_without_a_try_starts_the_run_again(self):
        """Two refusals days apart, say ArenaNet's random ones [A4], are no
        run."""
        self.save()
        tool = self.wallet()
        self.refuse()
        self.call(tool)
        self.at("2026-12-11T12:00:00+00:00")
        self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
        row = gw2_store.status("discord-1")
        self.assertEqual((row.status, row.fail_count, row.first_fail_at),
                         ("active", 1, "2026-12-11T12:00:00+00:00"))

    def test_calls_made_together_count_one_refusal_and_send_a_due_try_once(self):
        """A model may call two tools at once: each read the row before
        either was refused."""
        self.save()
        tool = self.wallet()
        self.refuse()
        together = gw2_store.status("discord-1")
        self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
        with patch.object(gw2_store, "status", return_value=together):
            self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
        self.assertEqual(self.asked("/v2/account/wallet"), 2, "not yet refused when both were sent")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1, "counted once")
        # The try due a minute on: the call that claims it sends the key; the
        # other does not.
        self.at("2026-12-09T12:01:00+00:00")
        together = gw2_store.status("discord-1")
        with patch.object(gw2_store, "status", return_value=together):
            self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
            sent = len(self.requests)
            self.assertEqual(self.call(tool), gw2_tools.NOT_TAKEN)
        self.assertEqual(len(self.requests), sent, "the try was the first call's")
        self.assertEqual(gw2_store.status("discord-1").fail_count, 2)
        # Claimed before either is refused.
        self.at("2026-12-09T12:11:00+00:00")
        together = gw2_store.status("discord-1")
        self.assertTrue(gw2_store.take_try(together))
        self.assertFalse(gw2_store.take_try(together), "claimed")
        self.assertFalse(gw2_store.take_try(gw2_store.status("discord-1")), "not due from the claim")

    def test_a_refusal_read_before_others_were_counted_changes_nothing(self):
        """Not even winding the count back to its own."""
        self.save()
        tool = self.wallet()
        self.refuse()
        early = gw2_store.status("discord-1")
        self.call(tool)
        self.at("2026-12-09T12:01:00+00:00")
        self.call(tool)
        self.assertIsNone(gw2_store.refused("discord-1", early))
        row = gw2_store.status("discord-1")
        self.assertEqual((row.fail_count, row.first_fail_at), (2, "2026-12-09T12:00:00+00:00"))

    def test_taken_is_taken_whatever_fails_after(self):
        """ArenaNet answered the keyed request: the public names failing
        after it does not leave the key's refusals standing."""
        self.save()
        tool = self.wallet()
        self.refuse()
        self.call(tool)
        self.at("2026-12-09T12:01:00+00:00")
        self.answer("/v2/account/wallet", _ok(_WALLET))
        for failing in (httpx.Response(500, json={}), httpx.ReadTimeout("timed out")):
            gw2_tools._CURRENCIES = None
            self.answer("/v2/currencies", failing)
            with self.subTest(failing=type(failing).__name__), self.assertRaises(Exception):
                self.call(tool)
            row = gw2_store.status("discord-1")
            self.assertEqual((row.fail_count, row.first_fail_at), (0, None))

    def test_a_success_forgets_a_refusal_counted_meanwhile(self):
        self.save()
        tool = self.wallet()
        together = gw2_store.status("discord-1")
        self.refuse()
        self.call(tool)
        self.answer("/v2/account/wallet", _ok(_WALLET))
        with patch.object(gw2_store, "status", return_value=together):
            self.assertIn("Karma: 50,000", self.call(tool))
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_a_refusal_of_a_key_since_replaced_changes_nothing(self):
        row = self.save()
        self.save(key=_KEY2)
        self.assertIsNone(gw2_store.refused("discord-1", row))
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)
        self.assertIsNone(gw2_store.refused("nobody", row))

    def test_a_success_with_a_key_since_replaced_changes_nothing(self):
        self.save()
        self.refuse()
        self.call(self.wallet())
        row = gw2_store.status("discord-1")
        gw2_store.accepted("discord-1", row.rev + 1)
        self.assertEqual(gw2_store.status("discord-1").fail_count, 1)
        gw2_store.accepted("discord-1", row.rev)
        self.assertEqual(gw2_store.status("discord-1").fail_count, 0)

    def test_asked_for_its_status_it_is_put_to_arenanet_again(self):
        self.save()
        tool = self.wallet()
        self.run_of_refusals(tool)
        rejected = gw2_store.status("discord-1")
        said = gw2_store.describe_row(rejected, user_id="discord-1", again="/gw2 register")
        self.assertIn("ArenaNet has refused it since 2026-12-09.", said)
        self.assertIn("I can no longer use it.", said)
        # Still refused: nothing changes.
        self.answer("/v2/tokeninfo", _refused(400, "invalid key"))
        self.assertFalse(gw2_store.ask_again("discord-1"))
        self.assertEqual(gw2_store.status("discord-1"), rejected)
        # Taken: used again, with a new rev, and its refusals forgotten.
        self.answer("/v2/tokeninfo", _ok({"permissions": ["account", "wallet"], "type": "APIKey"}))
        self.assertTrue(gw2_store.ask_again("discord-1"))
        back = gw2_store.status("discord-1")
        self.assertEqual((back.status, back.fail_count, back.first_fail_at), ("active", 0, None))
        self.assertGreater(back.rev, rejected.rev)
        self.assertTrue(gw2_store.usable(back))
        self.assertIn(("gw2_key_taken_back", {"user_id": "discord-1", "result": "ok"}), self.audited)
        self.assertFalse(gw2_store.ask_again("discord-1"), "only a rejected key is asked about")
        self.assertEqual(self.keys_sent()[-2:], [f"Bearer {_KEY}"] * 2)

    def test_a_key_whose_secret_was_lost_is_not_asked_about(self):
        self.save()
        self.refuse()
        self.call(self.wallet())                     # a refusal on it, too
        # The environment's secret gone: a registration mints one of the
        # host's own, and rejects discord-1's.
        for target, name in ((fritz_utils, "GW2_KEY_SECRET"), (secret_box, "_BOX")):
            patcher = patch.object(target, name, None)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.save(typed="discord-2", key=_KEY2)
        sent = len(self.requests)
        self.assertEqual(gw2_store.status("discord-1").status, "rejected")
        self.assertFalse(gw2_store.ask_again("discord-1"))
        self.assertEqual(len(self.requests), sent)

    def test_nor_one_refused_for_a_day_then_its_secret_lost(self):
        self.save()
        tool = self.wallet()
        self.assertEqual(self.run_of_refusals(tool)[-1], gw2_tools.REJECTED_NOW)
        for target, name in ((fritz_utils, "GW2_KEY_SECRET"), (secret_box, "_BOX")):
            patcher = patch.object(target, name, None)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.save(typed="discord-2", key=_KEY2)
        self.assertIsNotNone(gw2_store.status("discord-1").first_fail_at)
        sent = len(self.requests)
        self.assertFalse(gw2_store.ask_again("discord-1"))
        self.assertEqual(len(self.requests), sent)

    def test_a_failing_key_s_status_says_so(self):
        self.save()
        self.refuse()
        self.call(self.wallet())
        said = gw2_store.describe_row(gw2_store.status("discord-1"), user_id="discord-1", again="x")
        self.assertIn("ArenaNet has refused it since 2026-12-09. I try it again now and then", said)
        # Still in use, so not put to ArenaNet by a status: the backoff decides.
        sent = len(self.requests)
        self.assertFalse(gw2_store.ask_again("discord-1"))
        self.assertEqual(len(self.requests), sent)


class _ExecutorCase(GW2Case):
    """The executor over a real store, with the agent it builds recorded."""

    def setUp(self):
        super().setUp()
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        for target, name, value in ((mister_fritz, "search_memories_internal", lambda *a, **k: "{}"),
                                    (mister_fritz, "get_user_profile", lambda *a, **k: {})):
            patcher = patch.object(target, name, side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.agents: list[tuple[list, _RecordingAgent]] = []   # every agent built, with its tools
        self.from_cache = False

    def offered(self, user="discord-1", messages=None, **metadata) -> tuple[list, object, dict]:
        """The tools of the agent that ran the turn ([] for the shared one),
        that agent, and what the executor returned. from_cache says whether it
        was one built for an earlier turn."""
        built = []

        def _fake_create_agent(model, tools=None, **kwargs):
            agent = _RecordingAgent()
            built.append((sorted(t.name for t in tools), agent))
            return agent

        for _, agent in self.agents:
            agent.seen = None
        shared = _RecordingAgent()
        state = {"messages": messages or [HumanMessage(content="hi", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "create_agent", _fake_create_agent), \
                patch.object(mister_fritz, "_get_conversation_agent", return_value=shared):
            out = mister_fritz.executor(state, config={"metadata": {"user_id": user, **metadata}})
        self.agents += built
        self.from_cache = False
        if built:
            return built[0][0], built[0][1], out
        if shared.seen is not None:
            return [], shared, out
        [(tools, agent)] = [(t, a) for t, a in self.agents if a.seen is not None]
        self.from_cache = True
        return tools, agent, out


_DM = {"surface": "discord", "private": True}
_GUILD = {"surface": "discord", "private": False}


class TestWhatTheyJustAsked(unittest.TestCase):
    """A /gw2 command, kept for the person's next chat turn: a player ran
    /gw2 legendary for Wages of Stars, asked in chat for a plan for "this
    legendary", and was given one for a PvP armor set in their profile."""

    def setUp(self):
        gw2_tools._LAST_ASKED.clear()
        self.addCleanup(gw2_tools._LAST_ASKED.clear)
        self.now = 1000.0
        patcher = patch.object(gw2_tools.time, "monotonic", side_effect=lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_what_they_ran_and_what_this_means_once(self):
        self.assertIsNone(gw2_tools.take_asked("discord-1"))
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Wages of Stars")
        self.assertEqual(gw2_tools.take_asked("discord-1"),
                         "Guild Wars 2: less than a minute ago, just before this, they ran /gw2 legendary for "
                         "“Wages of Stars”. You weren't shown its answer. If they now speak of something without "
                         "naming it (\"this legendary\", \"it\"), they mean that: ask your gw2 tools rather than "
                         "guess.")
        self.assertIsNone(gw2_tools.take_asked("discord-1"))          # taken: no other turn is told

    def test_said_with_its_labels(self):
        for args, kwargs, said in ((("/gw2 goal set", "Obsidian", "medium"), {}, "/gw2 goal set for “Obsidian” (medium)."),
                                   (("/gw2 legendary", None, "heavy"), {"goal": True}, "/gw2 legendary for their saved "
                                                                                       "goal (heavy)."),
                                   (("/gw2 legendary", "Twilight"), {"goal": True}, "/gw2 legendary for “Twilight”."),
                                   (("/gw2 account",), {}, "/gw2 account. You weren't"),
                                   (("/gw2 find", "  Mystic\n  Clover "), {}, "/gw2 find for “Mystic Clover”."),
                                   (("/gw2 price", "x" * 300), {}, f"/gw2 price for “{'x' * gw2_tools.gw2_items.NAME_MAX}”."),
                                   (("/gw2 price", "   "), {}, "/gw2 price. You weren't")):
            with self.subTest(args=args, kwargs=kwargs):
                gw2_tools.note_asked("discord-1", *args, **kwargs)
                taken = gw2_tools.take_asked("discord-1")
                self.assertIn(f" they ran {said}", taken)
                self.assertNotIn("\n", taken)

    def test_what_it_was_about_for_the_turn(self):
        """With the turn's flags, the command, what it was about and the
        weight too, for gw2_legendary given no name."""
        flags = _Flags()
        self.assertIsNone(gw2_tools.take_asked("discord-1", flags))
        self.assertFalse(hasattr(flags, "gw2_asked"))                  # none ran: nothing set
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "  Wages of\n Stars ", " heavy ")
        self.assertIn("“Wages of Stars” (heavy)", gw2_tools.take_asked("discord-1", flags))
        self.assertEqual(flags.gw2_asked, ("/gw2 legendary", "Wages of Stars", "heavy"))
        for args, kwargs, kept in ((("/gw2 legendary",), {"goal": True}, ("/gw2 legendary", None, None)),
                                   (("/gw2 price", "   ", ""), {}, ("/gw2 price", None, None)),
                                   (("/gw2 find", "Mystic Clover"), {}, ("/gw2 find", "Mystic Clover", None))):
            with self.subTest(args=args):
                gw2_tools.note_asked("discord-1", *args, **kwargs)
                gw2_tools.take_asked("discord-1", flags)
                self.assertEqual(flags.gw2_asked, kept)
        gw2_tools.note_asked("discord-1", "/gw2 account")
        self.assertIsNotNone(gw2_tools.take_asked("discord-1"))       # no flags: said, as before
        self.assertEqual(flags.gw2_asked, ("/gw2 find", "Mystic Clover", None))

    def test_each_persons_own_and_only_the_last(self):
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Twilight")
        gw2_tools.note_asked("discord-2", "/gw2 price", "Mystic Clover")
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Sunrise")
        self.assertNotIn("Twilight", gw2_tools.take_asked("discord-1"))
        self.assertIn("“Mystic Clover”", gw2_tools.take_asked("discord-2"))
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Twilight")
        gw2_tools.note_asked("discord-2", "/gw2 legendary", "Sunrise")
        gw2_tools.forget_asked("discord-1")
        self.assertIsNone(gw2_tools.take_asked("discord-1"))
        self.assertIsNotNone(gw2_tools.take_asked("discord-2"))
        gw2_tools.forget_asked("discord-9")      # nobody's: nothing happens

    def test_how_long_ago_and_kept_no_longer(self):
        for seconds, said in ((59, "less than a minute ago"), (60, "1 minute ago"), (119, "1 minute ago"),
                              (300, "5 minutes ago"), (gw2_tools.ASKED_KEPT_S - 1, "9 minutes ago")):
            self.now = 1000.0
            gw2_tools.note_asked("discord-1", "/gw2 legendary", "Twilight")
            self.now = 1000.0 + seconds
            self.assertTrue(gw2_tools.take_asked("discord-1").startswith(f"Guild Wars 2: {said}, just"), seconds)
        self.now = 1000.0
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Twilight")
        gw2_tools.note_asked("discord-2", "/gw2 account")
        self.now = 1000.0 + gw2_tools.ASKED_KEPT_S
        gw2_tools.note_asked("discord-3", "/gw2 account")
        self.assertIsNone(gw2_tools.take_asked("discord-1"))
        self.assertEqual(list(gw2_tools._LAST_ASKED), ["discord-3"])     # anyone's old is dropped


class TestTheGameRule(unittest.TestCase):
    """Never make the game up: said once to anyone offered the tools."""

    def test_said_once_with_the_tools_and_never_without(self):
        prompt = mister_fritz.get_system_description(gw2_tools.make_gw2_tools("discord-1"))
        self.assertEqual(prompt.count(gw2_tools.GAME_RULE), 1)
        self.assertNotIn(gw2_tools.GAME_RULE, mister_fritz.get_system_description({}))
        self.assertNotIn(gw2_tools.GAME_RULE, mister_fritz.CACHED_SYSTEM_PROMPT)

    def test_its_wording(self):
        """Never made up; called again only when the call was wrong, never
        through ArenaNet's outage or for a weight the person must give
        (the planner asks "ask again with its weight"); the web tools'
        pages count."""
        rule = gw2_tools.GAME_RULE
        for words in ("never from memory", "Never make up", "game mode such as PvP", "says your call was wrong",
                      "asks for a weight or a fuller name, ask the person", "ArenaNet", "tell the person so",
                      "call the tool with their own words and offer only names it gives", "Guild Wars 2 Wiki"):
            self.assertIn(words, rule)
        for name in ("search_web", "scrape_web"):
            self.assertIn(name, rule)
            self.assertIn(name, {t.name for t in mister_fritz.conversation_tools})
        self.assertNotIn("never answer without", rule)
        self.assertIn("ArenaNet", gw2_client.Unavailable.words)      # what it is told when ArenaNet is down


class TestWhatTheyJustAskedInTheExecutor(_ExecutorCase):
    """gw2_tools.note_asked, in his notes with the person's next turn the
    gate is open to, and with no other; never kept with the conversation."""

    def setUp(self):
        super().setUp()
        gw2_tools._LAST_ASKED.clear()
        self.addCleanup(gw2_tools._LAST_ASKED.clear)

    def told(self, **metadata) -> str:
        """All he was given."""
        _, agent, out = self.offered(**metadata)
        self.out, self.notes = out, _notes(agent.seen)
        return str(agent.seen)

    def test_the_turn_is_told_what_it_was_about(self):
        self.save()
        flags = mister_fritz._TurnFlags()
        self.assertIsNone(flags.gw2_asked)
        self.told(**_DM, turn_flags=flags)
        self.assertIsNone(flags.gw2_asked)                              # none ran
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Wages of Stars", "light")
        self.told(**_DM, turn_flags=flags)
        self.assertEqual(flags.gw2_asked, ("/gw2 legendary", "Wages of Stars", "light"))

    def test_on_the_next_turn_the_gate_is_open_to_and_no_other(self):
        gw2_tools.note_asked("discord-1", "/gw2 legendary", "Wages of Stars")
        self.assertNotIn("Wages of Stars", self.told(**_DM))          # no key: closed, and kept
        self.save()
        self.assertNotIn("Wages of Stars", self.told(**_GUILD))       # a guild channel: closed, and kept
        self.assertNotIn("Wages of Stars", self.told(surface="scheduler", private=True))   # a reminder: kept
        self.told(**_DM)
        self.assertTrue(self.notes[-1].startswith("Guild Wars 2: less than a minute ago, just before this, they ran /gw2 "
                                                  "legendary for “Wages of Stars”. You weren't shown its answer."), self.notes)
        self.assertNotIn("Wages of Stars", repr(self.out))              # nothing of it kept with the turn
        self.assertNotIn("Wages of Stars", self.told(**_DM))          # once
        gw2_tools.note_asked("discord-2", "/gw2 legendary", "Twilight")
        self.assertNotIn("Twilight", self.told(**_DM))                # another's
        self.assertNotIn("Wages of Stars", mister_fritz.CACHED_SYSTEM_PROMPT)


class TestTheGateInTheExecutor(_ExecutorCase):

    def test_no_gw2_in_anybody_s_prompt(self):
        self.assertNotIn("gw2", mister_fritz.CACHED_SYSTEM_PROMPT.lower())
        self.assertFalse([t.name for t in mister_fritz.conversation_tools if "gw2" in t.name])

    def test_registering_shows_them_on_the_next_turn_and_forgetting_hides_them(self):
        tools, _, _ = self.offered(**_DM)
        self.assertEqual(tools, [])
        self.save()
        tools, _, _ = self.offered(**_DM)
        self.assertEqual(tools.count("gw2_wallet"), 1)
        gw2_store.forget("discord-1")
        tools, _, _ = self.offered(**_DM)
        self.assertEqual(tools, [])

    def test_the_trading_post_only_on_a_private_turn(self):
        """plans/21, A5, question 7: spending is never shown to others, so a
        guild channel under GW2_IN_PUBLIC has the rest but not it."""
        self.save()
        with patch.object(fritz_utils, "GW2_IN_PUBLIC", True):
            public, decided = mister_fritz._per_user_tools("discord-1", **_GUILD)
        self.assertIn("gw2_account", public)
        self.assertNotIn("gw2_trading_post", public)
        self.assertNotIn("gw2_trading_post", decided)
        self.assertIn("gw2_trading_post", mister_fritz._per_user_tools("discord-1", **_DM)[0])

    def test_whatever_the_key_allows_he_can_say_what_it_lacks(self):
        self.save(permissions=("account",))
        tools, _, _ = self.offered(**_DM)
        self.assertEqual(sum(name.startswith("gw2_") for name in tools), len(gw2_tools.NAMES))

    def test_the_key_is_in_the_cache_key(self):
        """The same key, the same agent; any change to the key, a new one."""
        self.save()
        first, built, _ = self.offered(**_DM)
        self.assertFalse(self.from_cache)
        again, agent, _ = self.offered(**_DM)
        self.assertTrue(self.from_cache)
        self.assertIs(agent, built)
        self.save(key=_KEY2)                       # a new rev, the same tools
        rebuilt, _, _ = self.offered(**_DM)
        self.assertEqual(rebuilt, first)
        [key] = [k for k in mister_fritz._AGENT_CACHE if k[2] == "discord-1" and len(k[4]) > 1][-1:]
        self.assertEqual(key[4], (*gw2_tools.make_gw2_tools("discord-1", private=True),
                                  ("gw2", gw2_store.status("discord-1").rev)))

    def test_two_people_in_one_channel_never_share(self):
        self.save()
        manager = MagicMock()
        mine, _, _ = self.offered(channel_id=100, schedule_manager=manager, **_DM)
        theirs, _, _ = self.offered(user="discord-2", channel_id=100, schedule_manager=manager, **_DM)
        self.assertIn("gw2_wallet", mine)
        self.assertNotIn("gw2_wallet", theirs)

    def test_the_desk_then_a_reminder_to_a_guild_channel(self):
        """No channel_id on either: only the gate's outcome tells them apart.
        As the owner, so both have a tool of their own (desk_note) and are
        served from the cache the second time."""
        self.save()
        with patch.object(fritz_utils, "ROOT_USER", "discord-1"), \
                patch.object(fritz_utils, "COMPANION_ENABLED", True), \
                patch.object(fritz_utils, "COMPANION_TOKEN", "a-test-token"), \
                patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", "a-test-password"):
            for round_ in range(2):
                desk, desk_agent, _ = self.offered(surface="desk", private=True)
                self.assertEqual(self.from_cache, bool(round_))
                reminder, reminder_agent, _ = self.offered(surface="scheduler", private=False)
                self.assertEqual(self.from_cache, bool(round_))
                self.assertIn("gw2_wallet", desk)
                self.assertIn("desk_note", reminder)
                self.assertNotIn("gw2_wallet", reminder)
                self.assertIsNot(desk_agent, reminder_agent)
        # And without a tool of its own, the shared agent.
        reminder, _, _ = self.offered(surface="scheduler", private=False)
        self.assertEqual(reminder, [])

    def test_where_it_is_closed(self):
        self.save()
        for metadata in (_GUILD, {"surface": "web", "private": True}, {"surface": "telegram"},
                         {"surface": "nowhere", "private": True}, {"private": True}, {}):
            with self.subTest(metadata=metadata):
                tools, _, _ = self.offered(**metadata)
                self.assertEqual(tools, [])
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", True):
            tools, _, _ = self.offered(surface="web", private=True)
        self.assertIn("gw2_wallet", tools)
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            mister_fritz._AGENT_CACHE.clear()
            tools, _, _ = self.offered(**_DM)
        self.assertEqual(tools, [])

    def test_a_fault_costs_gw2_alone(self):
        self.save()
        with patch.object(fritz_utils, "ROOT_USER", "discord-1"), \
                patch.object(fritz_utils, "COMPANION_ENABLED", True), \
                patch.object(fritz_utils, "COMPANION_TOKEN", "a-test-token"), \
                patch.object(fritz_utils, "ADMIN_PANEL_PASSWORD", "a-test-password"):
            self.assertEqual(set(mister_fritz._per_user_tools("discord-1", surface="desk", private=True)[0]),
                             {"search_documents", "desk_note", *gw2_tools.NAMES})
            for broken in ((gw2_store, "status"), (gw2_store, "usable"), (gw2_tools, "make_gw2_tools"),
                           (gw2_tools, "gate")):
                with self.subTest(broken=broken[1]), \
                        patch.object(*broken, side_effect=sqlite3.OperationalError("disk I/O error")), \
                        patch.object(mister_fritz.METRICS, "increment") as counted, \
                        self.assertLogs("mister_fritz", "WARNING") as logs:
                    tools, decided = mister_fritz._per_user_tools("discord-1", surface="desk", private=True)
                self.assertEqual((set(tools), decided), ({"search_documents", "desk_note"},
                                                         ("search_documents", "desk_note", mister_fritz.GW2_SHUT)))
                counted.assert_called_once_with("gw2.gate_failed")
                self.assertEqual(logs.output, ["WARNING:mister_fritz:gw2: the gate failed (OperationalError); "
                                               "no Guild Wars 2 this turn"])
            with patch.object(gw2_store, "status", side_effect=sqlite3.OperationalError("x")):
                tools, agent, out = self.offered(surface="desk", private=True)
        self.assertIn("desk_note", tools)
        self.assertFalse([name for name in tools if name.startswith("gw2_")])
        self.assertEqual(out["messages"][0].content, "Very well, sir.")

    def test_closed_it_decides_what_one_without_gw2_would(self):
        self.save()
        self.assertEqual(mister_fritz._per_user_tools("discord-1", **_GUILD), ({}, ()))
        self.assertEqual(mister_fritz._per_user_tools("discord-1"), ({}, ()))
        tools, decided = mister_fritz._per_user_tools("discord-1", **_DM)
        self.assertEqual(decided, (*gw2_tools.make_gw2_tools("discord-1", private=True),
                                   ("gw2", gw2_store.status("discord-1").rev)))
        self.assertTrue(mister_fritz._gw2_open(decided))
        self.assertFalse(mister_fritz._gw2_open(("desk_note", mister_fritz.GW2_SHUT)))

    def test_a_key_that_can_t_be_used_is_said(self):
        """Refused for a day, or sealed under a secret since lost: without a
        word of it he guessed, for somebody he answered last week."""
        def ask(said, **metadata):
            mister_fritz._AGENT_CACHE.clear()
            tools, agent, _ = self.offered(messages=[HumanMessage(content=said, id="h1")], **{**_DM, **metadata})
            self.assertEqual(tools, [])
            return mister_fritz.GW2_KEY_SHUT in _rules(agent.seen)
        self.assertFalse(ask("How much gold do I have?"))                    # no key at all: nothing to say
        self.save()
        shut = dataclasses.replace(gw2_store.status("discord-1"), secret_id="another")
        for broken in ({"return_value": shut}, {"side_effect": sqlite3.OperationalError("disk I/O error")}):
            with self.subTest(broken=list(broken)), patch.object(gw2_store, "status", **broken):
                for said in ("How much gold do I have?", "What does my GW2 account say?", "my delivery box?"):
                    self.assertTrue(ask(said), said)
                self.assertTrue(ask("How much gold do I have?", surface="scheduler"))
                self.assertFalse(ask("Tell me a story."))
                self.assertFalse(ask("How much gold do I have?", **_GUILD))      # nothing of a key where others read

    def test_the_call_site_passes_the_turn_s_surface_and_privacy(self):
        tree = ast.parse((REPO / "mister_fritz.py").read_text(encoding="utf-8"))
        parts = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        def calls(where, name):
            return [n for n in ast.walk(where) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name]
        [asked] = calls(parts["executor"], "_offered_to")
        self.assertEqual(([ast.unparse(a) for a in asked.args], asked.keywords), (["metadata"], []))
        [call] = calls(tree, "_per_user_tools")
        self.assertEqual(calls(parts["_offered_to"], "_per_user_tools"), [call])
        self.assertEqual([ast.unparse(a) for a in call.args], ["user_id"])
        self.assertEqual({k.arg: ast.unparse(k.value) for k in call.keywords},
                         {"surface": "metadata.get('surface')", "private": "metadata.get('private') is True",
                          "plex": "metadata.get('plex') is True"})


def _gw2_reply(text="You hold 12 gems, sir.", mark="gw2", **ids):
    return AIMessage(content=text, additional_kwargs={"ts": "t", mark: True}, **ids)


class TestHistoryFollowsTheGate(_ExecutorCase):
    """A DM's Guild Wars 2 answer never reaches a guild @mention on the same
    thread."""

    def thread(self):
        return [HumanMessage(content="what's the weather", id="h0"), AIMessage(content="Rain, sir.", id="a0"),
                HumanMessage(content="how many gems have I", id="h1"), _gw2_reply(id="a1"),
                HumanMessage(content="and the time?", id="h2"), AIMessage(content="Noon.", id="a2"),
                HumanMessage(content="hello", id="h3")]

    @staticmethod
    def shown(agent) -> str:
        return "\n".join(str(m[1] if isinstance(m, tuple) else m.content) for m in agent.seen["messages"])

    def test_without_gw2(self):
        kept = mister_fritz._without_gw2(self.thread())
        self.assertEqual([m.id for m in kept], ["h0", "a0", "h2", "a2", "h3"])
        seen = [HumanMessage(content="q", id="h"), _gw2_reply(mark="gw2_seen", id="a"),
                HumanMessage(content="now", id="n")]
        self.assertEqual([m.id for m in mister_fritz._without_gw2(seen)], ["n"])
        # A mark is True itself.
        odd = [AIMessage(content="x", additional_kwargs={"gw2": "yes"}, id="a"),
               _gw2_reply(id="b"), HumanMessage(content="now", id="n")]
        self.assertEqual([m.id for m in mister_fritz._without_gw2(odd)], ["a", "n"])
        # A reply that opens the window drops alone, not with the last question.
        opening = [_gw2_reply(id="b"), AIMessage(content="Noon.", id="a"), HumanMessage(content="now", id="n")]
        self.assertEqual([m.id for m in mister_fritz._without_gw2(opening)], ["a", "n"])
        plain = self.thread()[:2]
        self.assertIs(mister_fritz._without_gw2(plain), plain)

    def test_a_guild_turn_is_shown_none_of_it(self):
        self.save()
        for metadata in (_GUILD, {"surface": "web", "private": True}, {}):
            mister_fritz._AGENT_CACHE.clear()
            with self.subTest(metadata=metadata):
                _, agent, out = self.offered(messages=self.thread(), **metadata)
                shown = self.shown(agent)
                self.assertNotIn("gems", shown)
                self.assertIn("Rain, sir.", shown)
                self.assertIn("Noon.", shown)
                self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})

    def test_nor_what_he_said_of_a_quoted_message_in_private(self):
        """It may have been an answer of his from their account, which no tool
        read on that turn (Ask Fritz about this)."""
        self.save()
        flags = mister_fritz._TurnFlags()
        flags.quoted = "You hold 12 gems, sir."
        asked = [HumanMessage(content="is that enough?", id="h1")]
        _, _, out = self.offered(messages=asked, turn_flags=flags, **_DM)
        [reply] = out["messages"]
        self.assertEqual(reply.additional_kwargs.keys(), {"ts", "quoted", "quoted_gw2"})
        told = AIMessage(content="Your 12 gems will do.", additional_kwargs=reply.additional_kwargs, id="a1")
        thread = [*self.thread()[:2], *asked, told, HumanMessage(content="hello", id="h3")]
        for metadata, shown in ((_GUILD, False), (_DM, True)):
            mister_fritz._AGENT_CACHE.clear()
            with self.subTest(metadata=metadata):
                _, agent, _ = self.offered(messages=thread, **metadata)
                self.assertEqual(("12 gems" in self.shown(agent), "is that enough?" in self.shown(agent)), (shown, shown))
                self.assertIn("Rain, sir.", self.shown(agent))

    def test_with_the_gate_closed_what_he_said_of_one_stays(self):
        flags = mister_fritz._TurnFlags()
        flags.quoted = "The gulls are plotting."
        _, _, out = self.offered(messages=[HumanMessage(content="are they?", id="h1")], turn_flags=flags, **_DM)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts", "quoted"})

    HIS = "[Written by you on 20 December 2026:]\n"

    def answered(self, answering, messages=None, **metadata):
        """A turn that is a reply to that message: its flags, and its reply's marks."""
        mister_fritz._AGENT_CACHE.clear()
        flags = mister_fritz._TurnFlags()
        flags.answering = answering
        _, agent, out = self.offered(messages=messages or self.thread(), turn_flags=flags, **metadata)
        for line in answering.splitlines():
            self.assertIn(f"> {line}\n", self.shown(agent))
        return flags, out["messages"][0].additional_kwargs.keys() - {"ts"}

    def test_a_reply_to_an_answer_of_their_account(self):
        """However old, it is in view again, and what he says after it is one."""
        self.save()
        long = "You hold 12 gems, 40 laurels and some 900 spirit shards, sir, by the last count of them."
        for mark in ("gw2", "gw2_seen", "quoted_gw2"):
            for text, quoted in (("You hold 12 gems, sir.", "You hold **12** gems, sir."), (long, long[:60] + "\n\n-# And a line beneath")):
                with self.subTest(mark=mark, text=text):
                    old = [HumanMessage(content="how many", id="h1"), _gw2_reply(text, mark=mark, id="a1"), *self.thread()[4:6] * 3,
                           HumanMessage(content="is that enough?", id="h9")]
                    flags, marks = self.answered(self.HIS + quoted, old, **_DM)
                    self.assertEqual((flags.gw2_in_view, flags.gw2_perhaps, marks), (True, False, {"gw2"}))

    def test_a_reply_to_another_of_the_conversation(self):
        self.save()
        old = [*self.thread()[:2], *self.thread()[4:]]
        theirs = self.HIS.replace("you", "the user")
        for quoted in (self.HIS + "Rain, sir.", self.HIS + "noon", theirs + "what's the weather",
                       theirs + "Look!\n\n[It has a picture.]", theirs + "How many gems?"):      # which is no answer, wherever it is
            flags, marks = self.answered(quoted, old, **_DM)
            self.assertEqual((flags.gw2_in_view, flags.gw2_perhaps, marks), (False, False, set()), quoted)

    def test_a_message_that_is_no_reply_places_none(self):
        self.save()
        old = [HumanMessage(content="well?", id="h1"), _gw2_reply("…", id="a1"), *self.thread()[4:6] * 3, HumanMessage(content="hello", id="h9")]
        flags, marks = self.answered("", old, **_DM)
        self.assertEqual((flags.gw2_in_view, flags.gw2_perhaps, marks), (False, False, set()))

    def test_a_question_above_an_answer_does_not_place_it(self):
        """/ask puts one there, and a question has no mark."""
        self.save()
        asked = "how many gems do I have left, and is that enough for two?"
        old = [HumanMessage(content=asked, id="h1"), _gw2_reply("You hold 12 gems, sir.", id="a1"), *self.thread()[4:6] * 3,
               HumanMessage(content="and for three?", id="h9")]
        flags, marks = self.answered(f"{self.HIS}> {asked}\nYou hold 12 gems, sir.", old, **_DM)
        self.assertEqual((flags.gw2_perhaps, marks), (True, {"quoted_gw2"}))

    def test_a_reply_to_one_shown_to_a_channel(self):
        """/gw2, shared: quoted to him, as he knows no more of it. What he says
        of it is for that channel, and not for the next."""
        def marks(quoted):
            mister_fritz._AGENT_CACHE.clear()
            flags = mister_fritz._TurnFlags()
            flags.quoted = quoted
            return self.offered(messages=[HumanMessage(content="is that enough?", id="h1")], turn_flags=flags,
                                **_GUILD)[2]["messages"][0].additional_kwargs.keys() - {"ts"}

        his, anns = self.HIS + "Your wallet: 1,234 gold", '[Written by "Ann" on 20 December 2026:]\nI hold 1,234 gold'
        self.assertEqual(marks(his), {"quoted"}, "they have no key")
        self.save()
        self.assertEqual((marks(his), marks(anns)), ({"quoted", "quoted_gw2"}, {"quoted"}))
        with patch.object(mister_fritz.fritz_utils, "GW2_ENABLED", False):
            self.assertEqual(marks(his), {"quoted"})
        with patch.object(mister_fritz.gw2_store, "status", side_effect=OSError), self.assertLogs("mister_fritz", "WARNING"):
            self.assertEqual(marks(his), {"quoted", "quoted_gw2"}, "for all he can tell")

    def test_the_summary_leaves_out_what_may_be_one(self):
        """It goes into what he remembers of them, wherever they ask."""
        said = [*self.thread()[:2], HumanMessage(content="is that enough?", id="h2"),
                _gw2_reply("Your 12 gems will do.", mark="quoted_gw2", id="a2"),
                HumanMessage(content="thanks", id="h3"), AIMessage(content="Not at all.", id="a3")]
        with patch.object(mister_fritz, "_summarize_and_profile") as summed, patch.object(mister_fritz, "SUMMARIZE_ASYNC", False), \
                patch.object(mister_fritz, "SUMMARIZE_THRESHOLD", 4):
            mister_fritz.summarize_conversation({"messages": said}, {"metadata": {"user_id": "discord-1"}})
        self.assertEqual([m.id for m in summed.call_args.args[0]], [m.id for m in said[:2]])

    def test_a_reply_to_one_he_cannot_place(self):
        """A summary has taken it, or it was never in the conversation: it may
        be of their account, wherever that is open."""
        old = [*self.thread()[:2], *self.thread()[4:]]
        for quoted in ("You hold 12 gems, sir.", "Rain", "hello", "It rains, sir, and will go on raining until six.", "..."):
            with self.subTest(quoted=quoted):
                self.assertEqual(self.answered(self.HIS + quoted, old, **_DM)[1], set(), "they have no key")
        self.save()
        for quoted in ("You hold 12 gems, sir.", "Rain", "hello", "It rains, sir, and will go on raining until six.", "..."):
            with self.subTest(quoted=quoted):
                flags, marks = self.answered(self.HIS + quoted, old, **_DM)
                self.assertEqual((flags.gw2_in_view, flags.gw2_perhaps, marks), (False, True, {"quoted_gw2"}))

    def test_nor_is_one_without_a_key_any_more(self):
        _, agent, _ = self.offered(messages=self.thread(), **_DM)
        self.assertNotIn("gems", self.shown(agent))

    def test_a_dm_is_shown_it_and_its_reply_marked_as_having_seen_it(self):
        self.save()
        flags = mister_fritz._TurnFlags()
        _, agent, out = self.offered(messages=self.thread(), turn_flags=flags, **_DM)
        self.assertIn("You hold 12 gems, sir.", self.shown(agent))
        self.assertTrue(flags.gw2_in_view)
        self.assertFalse(flags.gw2_ran)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts", "gw2_seen"})

    def test_a_reply_that_saw_an_answer_is_shown_only_beside_it(self):
        """Once the answer is out of the window, or trimmed away by a summary,
        a turn shown only the reply that saw it would go unmarked, and pass
        on what it repeats: so it is shown neither."""
        self.save()
        seen = _gw2_reply("As I said, sir: 12 gems.", mark="gw2_seen", id="a2")
        trimmed = [HumanMessage(content="enough for a sword?", id="h2"), seen,
                   HumanMessage(content="how many again?", id="h3")]
        flags = mister_fritz._TurnFlags()
        _, agent, out = self.offered(messages=trimmed, turn_flags=flags, **_DM)
        self.assertNotIn("12 gems", self.shown(agent))
        self.assertIn('they asked you, oldest first: "enough for a sword?". You answered', self.shown(agent))
        self.assertIn("how many again?", self.shown(agent))
        self.assertFalse(flags.gw2_in_view)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})
        # Out of the window, with the answer still in the thread.
        whole = self.thread()[:4] + trimmed
        with patch.object(mister_fritz, "_history_window", lambda messages: messages[-3:]):
            mister_fritz._AGENT_CACHE.clear()
            _, agent, out = self.offered(messages=whole, turn_flags=mister_fritz._TurnFlags(), **_DM)
        self.assertNotIn("12 gems", self.shown(agent))
        self.assertIn('"enough for a sword?". You answered', self.shown(agent))
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})
        # Beside it: shown both, and marked.
        flags = mister_fritz._TurnFlags()
        mister_fritz._AGENT_CACHE.clear()
        _, agent, out = self.offered(messages=whole, turn_flags=flags, **_DM)
        self.assertIn("As I said, sir: 12 gems.", self.shown(agent))
        self.assertTrue(flags.gw2_in_view)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts", "gw2_seen"})

    def test_shown_for_two_turns_after_the_answer_and_no_more(self):
        """Then it and the replies that saw it are hidden, and the turn is an
        ordinary one: not marked, so remembered and summarised."""
        self.save()
        self.assertEqual(mister_fritz.GW2_FOLLOW_UPS, 2)
        trail = [HumanMessage(content="how many gems", id="h1"), _gw2_reply(id="a1"),
                 HumanMessage(content="and karma?", id="h2"), _gw2_reply("Karma too.", mark="gw2_seen", id="a2"),
                 HumanMessage(content="nice", id="h3")]
        flags = mister_fritz._TurnFlags()
        _, agent, out = self.offered(messages=trail, turn_flags=flags, **_DM)
        self.assertIn("12 gems", self.shown(agent))
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts", "gw2_seen"})
        trail += [_gw2_reply("Indeed, sir.", mark="gw2_seen", id="a3"), HumanMessage(content="bread?", id="h4")]
        flags = mister_fritz._TurnFlags()
        mister_fritz._AGENT_CACHE.clear()
        _, agent, out = self.offered(messages=trail, turn_flags=flags, **_DM)
        shown = self.shown(agent)
        self.assertNotIn("12 gems", shown)
        self.assertNotIn("Karma too.", shown)
        self.assertNotIn("Indeed", shown)
        self.assertIn("bread?", shown)
        self.assertFalse(flags.gw2_in_view)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})

    def sickles_then_fractals(self):
        """The owner's chat of 15 December 2026: a question answered with no
        tool the day before, then one a tool answered and two about it."""
        return [HumanMessage(content="has anyone a sickle?", id="h0"), AIMessage(content="None, sir.", id="a0"),
                HumanMessage(content="in their bags too?", id="h1"), _gw2_reply("In none of 9 bags.", id="a1"),
                HumanMessage(content="the T4 fractals today?", id="h2"), _gw2_reply("The same as ever.", id="a2"),
                HumanMessage(content="which  are\nthey?", id="h3"), _gw2_reply("Mistral.", mark="gw2_seen", id="a3"),
                HumanMessage(content="there are three?", id="h4"), _gw2_reply("One, sir.", mark="gw2_seen", id="a4"),
                HumanMessage(content="That is not correct. Can you check?", id="h5",
                             additional_kwargs={"ctx": "User is texting from Discord (name: N)"})]

    def test_the_turn_after_is_told_what_they_had_just_asked(self):
        """He was shown the sickles and "That is not correct", and looked for
        sickles again."""
        self.save()
        messages = self.sickles_then_fractals()
        flags = mister_fritz._TurnFlags()
        _, agent, out = self.offered(messages=messages, turn_flags=flags, **_DM)
        *before, last = agent.seen["messages"][1:]
        self.assertEqual([m.id for m in before], ["h0", "a0"])
        self.assertIn("User is texting from Discord (name: N)\n", last.content)
        self.assertIn('oldest first: "the T4 fractals today?"; "which are they?"; "there are three?". You', last.content)
        self.assertLess(last.content.index("there are three?"), last.content.index("That is not correct."))
        for theirs in ("In none of 9 bags", "same as ever", "Mistral", "One, sir"):
            self.assertNotIn(theirs, self.shown(agent))
        # An ordinary turn, as it was: it may look on the web, and is kept.
        self.assertFalse(flags.gw2_in_view)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})
        # What is kept of theirs is what they said.
        self.assertEqual(messages[-1].content, "That is not correct. Can you check?")

    def test_nobody_else_is_told_it(self):
        """Not a guild, nor someone with no key any more, nor a reminder,
        which is not them speaking."""
        messages = self.sickles_then_fractals()
        for metadata in (_DM, _GUILD, {"surface": "scheduler", "private": True}):
            mister_fritz._AGENT_CACHE.clear()
            if metadata is not _DM:
                self.save()
            with self.subTest(metadata=metadata):
                _, agent, _ = self.offered(messages=messages, **metadata)
                for theirs in ("they asked you", "T4 fractals", "there are three?"):
                    self.assertNotIn(theirs, self.shown(agent))
                self.assertIn("That is not correct.", self.shown(agent))

    def test_nor_a_turn_that_sees_the_exchanges_before_it(self):
        messages = self.sickles_then_fractals()
        for few in (messages[:3], messages[:1], []):
            self.assertEqual(mister_fritz._just_asked(few), "")
        self.save()
        _, agent, _ = self.offered(messages=messages[:-2], **_DM)           # still in view
        self.assertIn("The same as ever.", self.shown(agent))
        self.assertNotIn("they asked you", self.shown(agent))

    def test_the_two_turns_after_are_told_too(self):
        """"I have checked, sir." "No, look again." was the sickles' once more."""
        messages = self.sickles_then_fractals()
        for more in range(4):
            told = mister_fritz._just_asked(messages)
            with self.subTest(more=more):
                self.assertEqual('"the T4 fractals today?"; "which are they?"; "there are three?"' in told, more <= 2)
                self.assertNotIn("sickle", told)
                self.assertNotIn("not correct", told)
            messages += [AIMessage(content="I have, sir."), HumanMessage(content="No, look again.")]

    def test_a_turn_that_failed_hides_nothing(self):
        """Its message is kept with no reply, and is shown as it is."""
        messages = self.sickles_then_fractals()
        again = [*messages, HumanMessage(content="Can you check, please?")]
        self.assertEqual(mister_fritz._just_asked(again), mister_fritz._just_asked(messages))
        self.assertIn('"there are three?"', mister_fritz._just_asked(again))
        # One in the middle of them.
        broken = [*messages[:6], HumanMessage(content="hello?"), *messages[6:]]
        self.assertEqual(mister_fritz._just_asked(broken), mister_fritz._just_asked(messages))

    def test_what_a_reminder_sent_is_not_theirs(self):
        bins = HumanMessage(content="Time for the bins", additional_kwargs={"by": mister_fritz.BY_REMINDER})
        messages = self.sickles_then_fractals()
        for mark in ("gw2", "gw2_seen"):
            with self.subTest(mark=mark):
                self.assertEqual(mister_fritz._just_asked([*messages[:-1], bins, _gw2_reply(mark=mark), messages[-1]]),
                                 mister_fritz._just_asked(messages))
        self.assertEqual(mister_fritz._just_asked([bins, _gw2_reply(), messages[-1]]), "")

    def test_no_figure_of_theirs_is_repeated(self):
        """The turn told is an ordinary one, whose reply is kept: "only 5,000
        gold?" says what his hidden answer did."""
        for asked, told in (("only 5,000 gold?", "only (a number) gold?"), ("I'm 12 short", "I'm (a number) short"),
                            ("3 gold or 2k karma", "(a number) gold or (a number)k karma"),
                            ("1 million?", "(a number) million?"), ("5 000.50 left", "(a number) left"),
                            ("which 3 T4 ones", "which 3 T4 ones")):
            with self.subTest(asked=asked):
                self.assertIn(f'first: "{told}". You',
                              mister_fritz._just_asked([HumanMessage(content=asked), _gw2_reply(),
                                                        HumanMessage(content="and?")]))
        long = [HumanMessage(content="why " * 200), _gw2_reply(), HumanMessage(content="and?")]
        self.assertLess(len(mister_fritz._just_asked(long)), 700)

    def test_how_long_ago_is_said_and_a_day_old_is_not_told(self):
        now = datetime.now(timezone.utc)
        for minutes, when in ((-200, "Shortly before this message they"), (20, "Shortly before this message they"),
                              (61, "About 1 hour ago they"), (19 * 60, "About 19 hours ago they"),
                              (24 * 60 + 1, None)):
            reply = _gw2_reply()
            reply.additional_kwargs["ts"] = (now - timedelta(minutes=minutes)).isoformat(timespec="seconds")
            told = mister_fritz._just_asked([HumanMessage(content="bags?"), reply, HumanMessage(content="and?")])
            with self.subTest(minutes=minutes):
                self.assertTrue(told.startswith(when) if when else told == "", told)

    def test_how_long_ago_goes_by_the_last_of_them(self):
        now = datetime.now(timezone.utc)
        messages = self.sickles_then_fractals()
        for at, minutes in ((5, 25 * 60), (7, 90), (9, 3)):
            messages[at].additional_kwargs["ts"] = (now - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        self.assertTrue(mister_fritz._just_asked(messages).startswith("Shortly before this message they"))

    def test_a_command_they_ran_since_is_what_they_mean(self):
        """He is told of the command: "what am I missing for it?" is about
        that, and not about what they asked before it."""
        self.save()
        self.addCleanup(gw2_tools.forget_asked, "discord-5")
        with patch.object(gw2_tools, "take_asked",
                          lambda user_id, flags=None: "Guild Wars 2: just before this, they ran /gw2 x."):
            _, agent, _ = self.offered(messages=self.sickles_then_fractals(), **_DM)
        self.assertIn("they ran /gw2 x.", self.shown(agent))
        self.assertNotIn("they asked you", self.shown(agent))

    def test_a_fresh_answer_brings_back_none_past_its_time(self):
        self.save()
        now = datetime.now(timezone.utc)
        messages = []
        for ago, words in ((19 * 60, "5,000 gold, sir."), (2, "Nightmare, sir.")):
            at = (now - timedelta(minutes=ago)).isoformat(timespec="seconds")
            messages += [HumanMessage(content=f"asked {ago} ago"),
                         AIMessage(content=words, additional_kwargs={"ts": at, "gw2": True})]
        flags = mister_fritz._TurnFlags()
        _, agent, _ = self.offered(messages=[*messages, HumanMessage(content="can I afford it?")],
                                   turn_flags=flags, **_DM)
        self.assertIn("Nightmare, sir.", self.shown(agent))
        self.assertTrue(flags.gw2_in_view)
        for old in ("5,000 gold", "asked 1140 ago"):
            self.assertNotIn(old, self.shown(agent))

    def test_told_it_too_when_the_message_alone_is_past_the_window(self):
        self.save()
        with patch.object(mister_fritz, "_history_window", lambda messages: []):
            _, agent, _ = self.offered(messages=self.sickles_then_fractals(), **_DM)
        self.assertIn('"there are three?"', self.shown(agent))
        self.assertIn("That is not correct.", self.shown(agent))

    def test_an_answer_an_hour_old_is_not_shown(self):
        """The day before's sickles were in view still when the fractals were
        asked about, which kept him off the web."""
        self.save()
        now = datetime.now(timezone.utc)
        for ago, seen in ((59, True), (61, False), (19 * 60, False), (-5, True)):
            at = (now - timedelta(minutes=ago)).isoformat(timespec="seconds")
            messages = [HumanMessage(content="how many gems", id="h1"),
                        AIMessage(content="12 gems, sir.", additional_kwargs={"ts": at, "gw2": True}, id="a1"),
                        HumanMessage(content="the fractals today?", id="h2")]
            flags = mister_fritz._TurnFlags()
            mister_fritz._AGENT_CACHE.clear()
            # What the turn is shown first: its answer, of fractals with no
            # tool, would be asked again (test_gw2_untooled).
            with self.subTest(ago=ago), patch.object(mister_fritz, "_answered_untooled", return_value=False):
                _, agent, _ = self.offered(messages=messages, turn_flags=flags, **_DM)
                self.assertEqual("12 gems" in self.shown(agent), seen)
                self.assertEqual(flags.gw2_in_view, seen)
                self.assertEqual('they asked you, oldest first: "how many gems".' in self.shown(agent), not seen)
                self.assertEqual("About 19 hours ago they" in self.shown(agent), ago == 19 * 60)
        # One with no time that can be read goes by the count alone.
        for stamp in ({}, {"ts": None}, {"ts": "t"}, {"ts": "2026-01-01T00:00:00"}):
            self.assertFalse(mister_fritz._older_than(AIMessage(content="x", additional_kwargs=stamp), 1), stamp)

    def test_the_summary_never_holds_it(self):
        captured = []
        state = {"messages": [*self.thread(), AIMessage(content="Good evening.", id="a3")]}
        with patch.object(mister_fritz, "SUMMARIZE_ASYNC", False), patch.object(mister_fritz, "SUMMARIZE_THRESHOLD", 4), \
                patch.object(mister_fritz, "_summarize_and_profile", lambda msgs, uid, since: captured.append(msgs)):
            out = mister_fritz.summarize_conversation(state, {"metadata": {"user_id": "discord-1"}})
        self.assertEqual([m.id for m in captured[0]], ["h0", "a0", "h2", "a2"])
        # The trim is what it was.
        self.assertEqual(len(out["messages"]), len(state["messages"]) - 2)

    def test_a_thread_that_was_all_gw2_is_not_summarised(self):
        captured = []
        state = {"messages": [HumanMessage(content="how many gems have I", id="h1"), _gw2_reply(id="a1"),
                              HumanMessage(content="and karma?", id="h2"), _gw2_reply("Karma too.", id="a2")]}
        self.assertEqual(mister_fritz._without_gw2(list(state["messages"])), [])
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous), patch.object(mister_fritz, "SUMMARIZE_ASYNC", asynchronous), \
                    patch.object(mister_fritz, "SUMMARIZE_THRESHOLD", 4), \
                    patch.object(mister_fritz, "_summarize_and_profile", lambda msgs, uid, since: captured.append(msgs)):
                out = mister_fritz.summarize_conversation(state, {"metadata": {"user_id": "discord-1"}})
                self.assertEqual(len(out["messages"]), len(state["messages"]) - 2)
        self.assertEqual(captured, [])

    def test_after_a_gw2_read_any_tool_s_failure_is_logged_by_name_alone(self):
        flags = mister_fritz._TurnFlags()
        config = {"metadata": {"turn_flags": flags}}
        with patch("langgraph.config.get_config", return_value=config):
            self.assertFalse(mister_fritz._words_tool("roll_dice"))
            for name in ("gw2_ran", "gw2_in_view"):
                setattr(flags, name, True)
                self.assertTrue(mister_fritz._words_tool("roll_dice"))
                setattr(flags, name, False)
        self.assertFalse(mister_fritz._words_tool("roll_dice"))            # outside a run


_REAL_MIDDLEWARE = mister_fritz._agent_middleware


def _middleware_without_waiting():
    """The real middleware stack, with the retry backoff taken out."""
    middleware = _REAL_MIDDLEWARE()
    for item in middleware:
        for attr, value in (("initial_delay", 0), ("backoff_factor", 0), ("jitter", False)):
            if hasattr(item, attr):
                setattr(item, attr, value)
    return middleware


class _Seeing(_ScriptedModel):
    """A scripted model that keeps every input it was given."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        _SEEN.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


_SEEN: list = []


class TestAGW2Turn(_ExecutorCase):
    """Through a real agent whose model calls gw2_wallet."""

    def setUp(self):
        super().setUp()
        _SEEN.clear()
        patcher = patch.object(mister_fritz, "_agent_middleware", _middleware_without_waiting)
        patcher.start()
        self.addCleanup(patcher.stop)

    def turn(self, messages=None, **metadata):
        model = _Seeing(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "gw2_wallet", "args": {}, "id": "c1"}]),
            AIMessage(content="You are rich, sir."),
        ]))
        flags = mister_fritz._TurnFlags()
        state = {"messages": messages or [HumanMessage(content="my wallet?", id="h1")],
                 "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "ollama_instance", model):
            out = mister_fritz.executor(state, config={"metadata": {
                "user_id": "discord-1", "turn_flags": flags, **(metadata or _DM)}})
        return out["messages"][0], flags

    def tool_said(self) -> str:
        return "\n".join(str(m.content) for seen in _SEEN for m in seen if isinstance(m, ToolMessage))

    def test_the_reply_is_marked_and_the_next_guild_turn_is_shown_none_of_it(self):
        self.save()
        reply, flags = self.turn()
        self.assertTrue(flags.gw2_ran)
        self.assertIs(reply.additional_kwargs.get("gw2"), True)
        self.assertIn("Coin: 123 gold, 45 silver, 67 copper", self.tool_said())
        _, agent, _ = self.offered(messages=[HumanMessage(content="my wallet?", id="h1"), reply,
                                             HumanMessage(content="hi all", id="h2")], **_GUILD)
        self.assertNotIn("rich", TestHistoryFollowsTheGate.shown(agent))
        self.assertNotIn("my wallet", TestHistoryFollowsTheGate.shown(agent))

    def test_a_turn_without_flags_of_its_own_is_marked_too(self):
        self.save()
        model = _Seeing(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "gw2_wallet", "args": {}, "id": "c1"}]),
            AIMessage(content="You are rich, sir."),
        ]))
        with patch.object(mister_fritz, "ollama_instance", model):
            out = mister_fritz.executor(
                {"messages": [HumanMessage(content="my wallet?", id="h1")], "image_paths": [],
                 "user_image_paths": []}, config={"metadata": {"user_id": "discord-1", **_DM}})
        self.assertIn("Coin: 123 gold, 45 silver, 67 copper", self.tool_said())
        self.assertIs(out["messages"][0].additional_kwargs.get("gw2"), True)

    def test_a_turn_cut_short_is_marked_too(self):
        import threading
        cancel = threading.Event()

        class _RanThenStopped:
            def stream(self, inputs, config=None, stream_mode=None):
                config["metadata"]["turn_flags"].gw2_ran = True     # as a tool does
                cancel.set()
                yield ("values", {"messages": [AIMessage(content="You have")]})

        flags = mister_fritz._TurnFlags()
        with patch.object(mister_fritz, "_get_conversation_agent", return_value=_RanThenStopped()):
            out = mister_fritz.executor(
                {"messages": [HumanMessage(content="my wallet?", id="h1")], "image_paths": [],
                 "user_image_paths": []},
                config={"metadata": {"user_id": "discord-1", "turn_flags": flags, "cancel_event": cancel, **_DM}})
        self.assertTrue(flags.interrupted)
        self.assertIs(out["messages"][0].additional_kwargs.get("gw2"), True)

    def test_the_sentinel_goes_nowhere(self):
        """The key, or the half of it tokeninfo calls its id, in no log line
        at DEBUG, no metric /health shows, no audit line, nothing the model
        is shown or says, whatever ArenaNet answers."""
        self.save()
        records: list[logging.LogRecord] = []
        handler = logging.Handler(logging.DEBUG)
        handler.emit = records.append
        root = logging.getLogger()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        formatter = logging.Formatter("%(name)s %(message)s")
        for name, answers in (("400", [_refused(400, "invalid key")]), ("401", [_refused(401, "Unauthorized")]),
                              ("403", [_refused(403, "requires scope wallet")]),
                              ("429", [httpx.Response(429, json={})]), ("500", [httpx.Response(500, json={})]),
                              ("timeout", [httpx.ReadTimeout("timed out")])):
            with self.subTest(answer=name):
                self.save()                          # a fresh row: no backoff left from the last
                mister_fritz._AGENT_CACHE.clear()
                self.answer("/v2/account/wallet", *answers)
                before = root.level
                earlier = get_health_snapshot()     # other tests' metrics share the process
                root.setLevel(logging.DEBUG)
                try:
                    reply, flags = self.turn()
                finally:
                    root.setLevel(before)
                self.assertTrue(flags.gw2_ran)
                snapshot = get_health_snapshot()
                latencies = " ".join(set(snapshot["latencies"]) - set(earlier["latencies"]))
                last_error = repr(snapshot["last_error"]) if snapshot["last_error"] != earlier["last_error"] else ""
                told = "\n".join([formatter.format(r) for r in records] + [self.tool_said(), str(reply.content),
                                 repr(self.audited), last_error, latencies])
                self.assertNotIn(_KEY[:36], told)
                self.assertNotIn(_KEY[36:], told)
                self.assertNotIn("gw2", latencies)
                self.assertNotIn("gw2", last_error)
        self.assertGreater(len(self.keys_sent()), 6)


class TestNoMemoryOfIt(unittest.TestCase):
    """ask_stuff extracts no memory from a turn Guild Wars 2 was in."""

    def ask(self, **set_flags):
        def _fake_stream(payload, config, **_kw):
            for name, value in set_flags.items():
                setattr(config["metadata"]["turn_flags"], name, value)
            yield {"messages": [AIMessage(content="Done, sir.")]}

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
                patch.object(mister_fritz, "extract_memories_background") as extract, \
                patch.object(mister_fritz.identity_store, "record"):
            mister_fritz.ask_stuff("hello", mister_fritz.MessageSource.DISCORD_TEXT, "discord-1",
                                   display_name="nick", surface="discord", private=True)
        return extract

    def test_skipped(self):
        self.ask().assert_called_once()
        self.ask(gw2_ran=True).assert_not_called()
        self.ask(gw2_in_view=True).assert_not_called()
        self.ask(gw2_topic=True).assert_not_called()          # test_gw2_untooled

    def test_the_turn_s_surface_and_privacy_reach_the_executor(self):
        seen = {}

        def _fake_stream(payload, config, **_kw):
            seen.update(config["metadata"])
            return iter(())

        with patch.object(mister_fritz.app, "stream", side_effect=_fake_stream), \
                patch.object(mister_fritz.identity_store, "record"):
            mister_fritz.ask_stuff("hello", mister_fritz.MessageSource.LOCAL, "discord-1", surface="desk",
                                   private=True)
            self.assertEqual((seen["surface"], seen["private"]), ("desk", True))
            mister_fritz.ask_stuff("hello", mister_fritz.MessageSource.LOCAL, "discord-1", private="yes")
            self.assertEqual((seen["surface"], seen["private"]), (None, False))


class TestTheWebChatPage(unittest.TestCase):
    """A web name linked to a Discord identity shares its thread: the page
    shows that thread's Guild Wars 2 answers only with GW2_WEB_ENABLED."""

    def page(self):
        import admin_panel
        thread = [HumanMessage(content="how many gems", id="h1"), _gw2_reply(id="a1"),
                  HumanMessage(content="will that do?", id="h3"), _gw2_reply("Your dozen will do.", mark="quoted_gw2", id="a3"),
                  HumanMessage(content="and the time?", id="h2"), AIMessage(content="Noon, sir.", id="a2")]
        with patch.object(mister_fritz, "said_so_far", return_value=thread):
            return " ".join(m["content"] for m in admin_panel._load_chat_history("web-alice"))

    def test_none_without_its_setting(self):
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", False):
            shown = self.page()
        self.assertNotIn("12 gems", shown)
        self.assertNotIn("how many gems", shown)
        self.assertNotIn("will do", shown, "nor what he said of such an answer, quoted to him")
        self.assertIn("Noon, sir.", shown)
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", True):
            shown = self.page()
        self.assertIn("You hold 12 gems, sir.", shown)
        self.assertIn("Your dozen will do.", shown)


class TestNothingCarriedOutOfIt(unittest.TestCase):
    """The desk note is shown on every one of the owner's turns, a guild one
    among them; a reminder's words run as a turn of their own, unmarked and
    remembered; a memory is searched on any turn. None is made on a turn
    Guild Wars 2 was in."""

    def test_no_memory_saved(self):
        """Live, the model wrote an account's figures into a save_memory call
        unasked; the owner chose that it refuse then."""
        def save(fact, flags):
            return agent_tools.save_memory.invoke({"fact": fact},
                                                  config={"metadata": {"user_id": "discord-1", "turn_flags": flags}})

        with patch.object(agent_tools, "add_memory", return_value="Memory saved.") as add:
            for name in ("gw2_ran", "gw2_in_view"):
                flags = mister_fritz._TurnFlags()
                setattr(flags, name, True)
                self.assertEqual(save("Has 12 gems.", flags), agent_tools.GW2_NO_MEMORY)
            add.assert_not_called()
            flags = mister_fritz._TurnFlags()
            flags.gw2_perhaps = True
            self.assertEqual(save("Has 12 gems.", flags), agent_tools.GW2_PERHAPS_NO_MEMORY)
            add.assert_not_called()
            self.assertEqual(save("Likes tea.", mister_fritz._TurnFlags()), "Memory saved.")
            add.assert_called_once_with("discord-1", "fact_likes_tea.", "Likes tea.", None)
            # A turn without flags, as before.
            self.assertEqual(save("Likes jam.", None), "Memory saved.")
        self.assertIn("Nothing is saved", agent_tools.GW2_NO_MEMORY)

    def test_no_web_while_an_account_is_in_view(self):
        """A page could ask for the account's figures in an address, as for
        the owner's mail: neither web tool goes out then."""
        config = {"metadata": {"user_id": "discord-1"}}
        with patch.object(agent_tools.web_page, "fetch") as fetch, patch.object(agent_tools, "DDGS") as ddgs:
            for name in ("gw2_ran", "gw2_in_view"):
                flags = mister_fritz._TurnFlags()
                setattr(flags, name, True)
                config["metadata"]["turn_flags"] = flags
                self.assertEqual(agent_tools.scrape_web.invoke({"url": "https://example.com/?g=12"}, config=config),
                                 agent_tools.GW2_NO_WEB)
                self.assertEqual(agent_tools.search_web.invoke({"text_to_search": "12 gems"}, config=config),
                                 agent_tools.GW2_NO_WEB)
            fetch.assert_not_called()
            ddgs.assert_not_called()
            ddgs.return_value.text.return_value = []
            config["metadata"]["turn_flags"] = mister_fritz._TurnFlags()
            self.assertEqual(agent_tools.search_web.invoke({"text_to_search": "bread"}, config=config), [])

    def test_each_says_when_to_ask_again(self):
        """An answer is shown for the two turns after it, so the third is
        the first that saves: "a couple of messages from now", said on the
        GW2 turn itself, was one short."""
        self.assertEqual(mister_fritz.GW2_FOLLOW_UPS, 2)
        for said in (agent_tools.GW2_NO_MEMORY, agent_tools.GW2_NO_NOTE, agent_tools.GW2_NO_REMINDER,
                     agent_tools.GW2_NO_DESK_REMINDER, agent_tools.GW2_NO_WEB):
            self.assertTrue(said.endswith("; they may ask again once two messages have passed without Guild Wars 2."), said)

    def test_no_reminder(self):
        manager = MagicMock()
        tool = agent_tools.make_schedule_message_tool("discord-1", 100, manager)
        for name in ("gw2_ran", "gw2_in_view"):
            flags = mister_fritz._TurnFlags()
            setattr(flags, name, True)
            self.assertEqual(tool.invoke({"delay_minutes": 60, "message": "You held 12 gems."},
                                         config={"metadata": {"turn_flags": flags}}),
                             agent_tools.GW2_NO_REMINDER)
        manager.schedule_once.assert_not_called()
        manager.schedule_once.return_value = "abcd1234"
        self.assertIn("Scheduled", tool.invoke({"delay_minutes": 60, "message": "Tea."},
                                               config={"metadata": {"turn_flags": mister_fritz._TurnFlags()}}))

    def test_no_reminder_at_the_desk(self):
        manager = MagicMock()
        tool = agent_tools.make_desk_reminder_tool("discord-1", manager)
        for name in ("gw2_ran", "gw2_in_view"):
            flags = mister_fritz._TurnFlags()
            setattr(flags, name, True)
            self.assertEqual(tool.invoke({"delay_minutes": 60, "message": "You held 12 gems."},
                                         config={"metadata": {"turn_flags": flags}}),
                             agent_tools.GW2_NO_DESK_REMINDER)
        manager.remind.assert_not_called()

    def test_no_desk_note(self):
        import widgets
        with patch.dict(widgets._NOTES, clear=True), patch.dict(widgets._LAST, clear=True):
            tool = agent_tools.make_desk_note_tool("discord-1")
            for name in ("gw2_ran", "gw2_in_view"):
                flags = mister_fritz._TurnFlags()
                setattr(flags, name, True)
                self.assertEqual(tool.invoke({"note": "12 gems"}, config={"metadata": {"turn_flags": flags}}),
                                 agent_tools.GW2_NO_NOTE)
                self.assertIsNone(widgets.note_of("discord-1"))
            flags = mister_fritz._TurnFlags()
            self.assertIn("Left on your desk", tool.invoke({"note": "kettle"},
                                                           config={"metadata": {"turn_flags": flags}}))


class TestNoSkillTakesTheirPlace(unittest.TestCase):

    def test_a_skill_never_replaces_a_caller_s_tool_nor_brings_gw2(self):
        mine, theirs, gw2, other = (MagicMock(name=n) for n in ("mine", "theirs", "gw2", "other"))
        skills = {"desk_note": (theirs, "a skill"), "gw2_wallet": (gw2, "a skill"), "roll_more": (other, "x")}
        with patch.object(agent_tools, "_load_skills", return_value=skills), \
                patch.object(agent_tools, "_SKILLS_REFUSED", set()), \
                self.assertLogs("agent_tools", "WARNING") as logs:
            tools = agent_tools.get_conversation_tools_description(extra_tools={"desk_note": (mine, "mine")})
            again = agent_tools.get_conversation_tools_description()
        self.assertIs(tools["desk_note"][0], mine)
        self.assertNotIn("gw2_wallet", tools)
        self.assertIs(tools["roll_more"][0], other)
        self.assertIs(again["desk_note"][0], theirs, "with no tool of the caller's, a skill may have the name")
        self.assertNotIn("gw2_wallet", again)
        self.assertEqual(len(logs.output), 2, "each name warned about once")

    def test_by_the_tool_s_own_name_too(self):
        """The agent offers a tool by its own name, not by its key here."""
        mine, as_mine, as_gw2 = MagicMock(), MagicMock(), MagicMock()
        as_mine.name, as_gw2.name = "desk_note", "gw2_wallet"
        skills = {"notes_plus": (as_mine, "a skill"), "wallet_plus": (as_gw2, "a skill")}
        with patch.object(agent_tools, "_load_skills", return_value=skills), \
                patch.object(agent_tools, "_SKILLS_REFUSED", set()), self.assertLogs("agent_tools", "WARNING"):
            tools = agent_tools.get_conversation_tools_description(extra_tools={"desk_note": (mine, "mine")})
        self.assertNotIn("notes_plus", tools)
        self.assertNotIn("wallet_plus", tools)
        self.assertIs(tools["desk_note"][0], mine)


class TestCappedAtAWholeLine(unittest.TestCase):

    def test_cut_after_a_whole_line_or_part_never_within_one(self):
        cut = gw2_tools._CUT
        with patch.object(gw2_tools, "MAX_CHARS", 40):
            self.assertEqual(gw2_tools._capped("a" * 10 + "\n" + "b" * 50), "a" * 10 + cut)
            self.assertEqual(gw2_tools._capped("x: 1; y: 2; " + "z" * 50), "x: 1; y: 2" + cut)
            self.assertEqual(gw2_tools._capped("c" * 60), "c" * (40 - len(cut)) + cut)
            self.assertEqual(gw2_tools._capped("short"), "short")
            self.assertLessEqual(len(gw2_tools._capped("a; " * 30)), 40)


class TestTheFailureLog(_ExecutorCase):
    """A GW2 tool's bad call is counted as GW2's and logged by its name alone."""

    def test_by_name_alone(self):
        self.save()
        mister_fritz._AGENT_CACHE.clear()
        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "gw2_wallet", "args": {"currency": 5, "oops": "Zojja's"},
                                               "id": "c1"}]),
            AIMessage(content="Hm."),
        ]))
        with patch.object(mister_fritz, "ollama_instance", model), \
                patch.object(mister_fritz.METRICS, "increment") as counted, \
                self.assertLogs(level="DEBUG") as logs:
            mister_fritz.executor({"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [],
                                   "user_image_paths": []}, config={"metadata": {"user_id": "discord-1", **_DM}})
        names = [c.args[0] for c in counted.call_args_list]
        self.assertIn("tool.error.gw2", names)
        self.assertNotIn("tool.error.gw2_wallet", names)
        [line] = [line for line in logs.output if "tool gw2_wallet failed" in line]
        # What its schema rejected, and why, without the value.
        self.assertIn("rejected: currency (string_type)", line)
        self.assertNotIn("Zojja", "\n".join(logs.output))
        self.assertTrue(mister_fritz._words_tool("gw2_wallet"))


class TestTheRejectedArgument(unittest.TestCase):
    """The warning names what a gw2 tool's schema rejected, never a value."""

    def logged(self, args, tool=None):
        request = MagicMock()
        request.tool = gw2_tools._make_goal("discord-1") if tool is None else tool
        request.tool.name = "gw2_goal"
        request.tool_call = {"name": "gw2_goal", "args": args, "id": "c1"}
        result = ToolMessage(content=f"Error invoking tool 'gw2_goal' with kwargs {args}",
                             tool_call_id="c1", status="error")
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs, patch.object(mister_fritz.METRICS, "increment"):
            mister_fritz._ToolFailuresAreVisible()._record(request, result)
        [line] = logs.output
        self.assertIn("tool gw2_goal failed", line)
        return line

    def test_a_value_it_doesnt_take(self):
        for clear, code in (("sometimes", "bool_parsing"), ("Zojja", "bool_parsing"), ([1], "bool_type")):
            with self.subTest(clear=clear):
                line = self.logged({"name": "Zojja's Ascension", "clear": clear})
                self.assertTrue(line.endswith(f"not logged; rejected: clear ({code}))"), line)
                self.assertNotIn("Zojja", line)
                self.assertNotIn("sometimes", line)

    def test_a_name_that_isnt_words(self):
        line = self.logged({"name": ["Zojja's Ascension"], "weight": 3, "clear": "sometimes"})
        self.assertIn("rejected: name (string_type), clear (bool_parsing))", line)
        self.assertNotIn("Zojja", line)

    def test_nothing_named_when_its_arguments_pass(self):
        """The tool itself raised: nothing of the call was wrong. A weight
        it cannot use is none (gw2_tools._loose_weight), never rejected."""
        for args in ({"name": "Zojja's Ascension", "weight": "heavy"}, {}, {"name": "x", "Zojja's key": 1},
                     {"name": "Zojja's Ascension", "weight": "not applicable"}, {"weight": 3}):
            with self.subTest(args=args):
                line = self.logged(args)
                self.assertTrue(line.endswith("not logged)"), line)
                self.assertNotIn("Zojja", line)

    def test_a_tool_without_a_schema_to_check(self):
        for tool in (MagicMock(args_schema={"type": "object"}), MagicMock(args_schema=None)):
            with self.subTest(tool=tool):
                self.assertTrue(self.logged({"weight": "Heavy"}, tool=tool).endswith("not logged)"))
        broken = MagicMock()
        type(broken).args_schema = property(lambda self: (_ for _ in ()).throw(RuntimeError("no")))
        self.assertTrue(self.logged({"weight": "Heavy"}, tool=broken).endswith("not logged)"))



class TestEveryCallerSaysWhereItIs(unittest.TestCase):
    """ask_stuff's surface and private, from every caller (gw2_tools.gate)."""

    EXPECTED = {"main_discord.py": [("'discord'", "private")],
                "bot_commands.py": [("'discord'", "False")],
                "main_telegram.py": [("'telegram'", "_private(update)")] * 2,
                "admin_panel.py": [("'web'", "True")],
                "companion_api.py": [("'desk'", "True")],
                "scheduler.py": [("'scheduler'", "private")]}

    def test_each_call(self):
        found = {}
        for path in sorted(REPO.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                named = getattr(node.func, "id", None) == "ask_stuff"
                handed = any(isinstance(a, ast.Name) and a.id == "ask_stuff" for a in node.args)
                if named or handed:
                    said = {k.arg: ast.unparse(k.value) for k in node.keywords}
                    found.setdefault(path.name, []).append((said.get("surface"), said.get("private")))
        self.assertEqual(found, self.EXPECTED)

    def test_a_message_s_turn_on_discord_and_ask_s(self):
        """main_discord._write asks for both: who says what is private."""
        tree = ast.parse((REPO / "main_discord.py").read_text(encoding="utf-8"))
        said = [ast.unparse(k.value) for node in ast.walk(tree) if isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "_write" for k in node.keywords if k.arg == "private"]
        self.assertEqual(said, ["isinstance(channel, discord.DMChannel)", "ephemeral or in_a_dm"])

    def test_telegram_s_private_chats(self):
        """Run from the source alone: CI has no telegram extra to import it
        with."""
        tree = ast.parse((REPO / "main_telegram.py").read_text(encoding="utf-8"))
        [found] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_private"]
        space = {"Update": object}
        exec(compile(ast.Module(body=[found], type_ignores=[]), "main_telegram.py", "exec"), space)
        for kind, private in (("private", True), ("group", False), ("supergroup", False), ("channel", False)):
            self.assertIs(space["_private"](MagicMock(effective_chat=MagicMock(type=kind))), private)
        self.assertFalse(space["_private"](MagicMock(effective_chat=None)))


if __name__ == "__main__":
    unittest.main()
