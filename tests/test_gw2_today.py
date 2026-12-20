"""gw2_account's "today" part, and /gw2 today (plans/21-gw2-achievements.md,
A3): what the account has done today and this week, each place read apart,
beside the public lists of what there is.

ArenaNet's answers are recorded ones (test_gw2_tools.GW2Case): no request
leaves the test.
"""
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

import fritz_utils
import gw2_client
import gw2_tools

from test_gw2_tools import _ALL, AccountCase, _ok  # noqa: E402

BOSSES = ["admiral_taidha_covington", "claw_of_jormag", "tequatl_the_sunless", "the_shatterer", "shadow_behemoth"]
CHESTS = ["auric_basin_heros_choice_chest", "verdant_brink_heros_choice_chest", "tangled_depths_heros_choice_chest"]
CRAFTS = ["charged_quartz_crystal", "lump_of_mithrillium"]
DUNGEONS = [{"id": "ascalonian_catacombs", "paths": [{"id": "ac_story", "type": "Story"},
                                                     {"id": "hodgins", "type": "Explorable"},
                                                     {"id": "detha", "type": "Explorable"}]},
            {"id": "caudecus_manor", "paths": [{"id": "cm_story", "type": "Story"}]}]
RAIDS = [{"id": "forsaken_thicket", "wings": [
            {"id": "spirit_vale", "events": [{"id": "vale_guardian", "type": "Boss"},
                                             {"id": "spirit_woods", "type": "Checkpoint"},
                                             {"id": "gorseval", "type": "Boss"}, {"id": "sabetha", "type": "Boss"}]},
            {"id": "salvation_pass", "events": [{"id": "slothasor", "type": "Boss"},
                                                {"id": "bandit_trio", "type": "Boss"},
                                                {"id": "matthias", "type": "Boss"}]}]},
         {"id": "hall_of_chains", "wings": [{"id": "hall_of_chains", "events": [
             {"id": "soulless_horror", "type": "Boss"}]}]}]
LISTINGS = [{"id": 1, "item_id": 19976, "item_count": 5, "type": "Normal", "cost": 30, "purchased": 2,
             "purchase_limit": 5},
            {"id": 2, "item_id": 19721, "item_count": 1, "type": "Featured", "cost": 100, "purchased": 1,
             "purchase_limit": 1},
            {"id": 3, "item_id": 70000, "item_count": 1, "type": "Normal", "cost": 10, "purchased": 0},
            {"id": 4, "item_id": 80000, "item_count": 1, "type": "Normal", "cost": 10, "purchased": 3}]
KEYED = ["/v2/account/worldbosses", "/v2/account/mapchests", "/v2/account/dailycrafting", "/v2/account/dungeons",
         "/v2/account/raids", "/v2/account/wizardsvault/listings"]
HEAD = ("Today and this week, as of the game's last save (it can be up to an hour old). The daily reset is next "
        "at 6:00 PM CST today, the weekly one (raids) on Monday 14 December at 1:30 AM CST.")


class TodayCase(AccountCase):

    def setUp(self):
        super().setUp()
        for target, name, value in ((gw2_tools, "_PUBLIC_LISTS", {}),
                                    (fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago")):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.save(permissions=_ALL)
        for path, data in (("/v2/account/worldbosses", ["admiral_taidha_covington", "tequatl_the_sunless",
                                                        "the_shatterer"]),
                           ("/v2/account/mapchests", ["auric_basin_heros_choice_chest"]),
                           ("/v2/account/dailycrafting", []),
                           ("/v2/account/dungeons", ["ac_story", "hodgins"]),
                           ("/v2/account/raids", ["vale_guardian", "spirit_woods", "gorseval", "slothasor",
                                                  "bandit_trio", "matthias"]),
                           ("/v2/account/wizardsvault/listings", LISTINGS),
                           ("/v2/account", {"id": "x", "last_modified": "2026-12-09T11:30:00Z"}),
                           ("/v2/worldbosses", BOSSES), ("/v2/mapchests", CHESTS), ("/v2/dailycrafting", CRAFTS),
                           ("/v2/dungeons", DUNGEONS), ("/v2/raids", RAIDS),
                           ("/v2/items", [{"id": 19976, "name": "Mystic Coin"},
                                          {"id": 19721, "name": "Glob of Ectoplasm"}])):
            self.answer(path, _ok(data))

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


class TestToday(TodayCase):

    def test_each_place_and_what_is_left(self):
        said = self.ask("today")
        self.assertEqual(said, "\n".join([
            HEAD,
            "World bosses today: 3 of 5 killed: Admiral Taidha Covington; Tequatl the Sunless; The Shatterer.",
            "Still to do: Claw of Jormag; Shadow Behemoth.",
            "Hero's choice chests today: 1 of 3 opened: Auric Basin.",
            "Still to do: Verdant Brink; Tangled Depths.",
            "Time-gated crafts today: 0 of 2 made.",
            "Still to do: Charged Quartz Crystal; Lump of Mithrillium.",
            "Dungeon paths today: 2 of 4: Ascalonian Catacombs (Ac Story, Hodgins).",
            "Raid encounters this week: 6 of 8 cleared.",
            "- Spirit Vale: left: Sabetha",
            "- Salvation Pass: all done",
            "- Hall of Chains: none done",
            "The Wizard's Vault shop this season: bought from 3 of 4 listings; 1 of the 2 listings with a limit "
            "has some left.",
            "- Mystic Coin ×5: bought 2 of 5",
            "- Glob of Ectoplasm: bought 1 of 1",
            "- an item ArenaNet doesn't name: bought 3"]))
        self.assertEqual([p for p in self.paths() if p.startswith("/v2/account")], ["/v2/account", *KEYED])
        self.assertEqual(len(self.keys_sent()), len(KEYED) + 1)
        for path in ("/v2/worldbosses", "/v2/raids", "/v2/dungeons", "/v2/items"):
            self.assertNotIn("Authorization", self.sent_to(path)[0].headers)
        self.assertEqual(self.sent_to("/v2/raids")[0].url.params["ids"], "all")
        self.assertNotIn("ids", self.sent_to("/v2/worldbosses")[0].url.params)

    def test_the_public_lists_asked_once_a_day(self):
        self.ask("today")
        self.ask("today")
        self.assertEqual(len(self.sent_to("/v2/worldbosses")), 1)
        self.assertEqual(len(self.sent_to("/v2/account/worldbosses")), 2)
        for path, (at, data) in list(gw2_tools._PUBLIC_LISTS.items()):
            gw2_tools._PUBLIC_LISTS[path] = (at - gw2_tools._NAMES_TTL_S, data)
        self.ask("today")
        self.assertEqual(len(self.sent_to("/v2/worldbosses")), 2)

    def test_a_place_arenanet_can_t_show(self):
        self.answer("/v2/account/raids", httpx.Response(503, json={"text": "busy"}))
        self.answer("/v2/account/mapchests", _ok({"text": "odd"}))
        said = self.ask("today").splitlines()
        self.assertFalse(any(line.startswith(("Raid", "Hero's")) for line in said))
        self.assertEqual(said[-1], "ArenaNet couldn't show the hero's choice chests and the raids just now.")
        self.assertIn("World bosses today: 3 of 5 killed: Admiral Taidha Covington; Tequatl the Sunless; "
                      "The Shatterer.", said)

    def test_none_it_can_show(self):
        for path in KEYED:
            self.answer(path, httpx.Response(503, json={"text": "busy"}))
        with self.assertRaises(gw2_client.Unavailable):     # told to the model, as the other parts' are
            self.ask("today")

    def test_a_place_the_key_lacks_a_permission_for(self):
        self.answer("/v2/account/wizardsvault/listings",
                    httpx.Response(403, json={"text": "requires scope account"}))
        said = self.ask("today").splitlines()
        self.assertEqual(said[-1], "Not shown: the Wizard's Vault shop (needs the account permission).")

    def test_without_the_public_lists(self):
        for path in ("/v2/worldbosses", "/v2/mapchests", "/v2/dailycrafting", "/v2/dungeons", "/v2/raids"):
            self.answer(path, httpx.Response(503, json={"text": "busy"}))
        said = self.ask("today").splitlines()
        self.assertEqual(said[1:8], [
            "World bosses today: 3 killed: Admiral Taidha Covington; Tequatl the Sunless; The Shatterer.",
            "Hero's choice chests today: 1 opened: Auric Basin.",
            "Time-gated crafts today: 0 made.",
            "Dungeon paths today: 2: Ac Story; Hodgins.",
            "Raid encounters this week: 6 cleared: Bandit Trio; Gorseval; Matthias; Slothasor; Spirit Woods; "
            "Vale Guardian.",
            "The Wizard's Vault shop this season: bought from 3 of 4 listings; 1 of the 2 listings with a "
            "limit has some left.",
            "- Mystic Coin ×5: bought 2 of 5"])
        self.assertEqual(gw2_tools._PUBLIC_LISTS, {})     # none kept: asked again next time

    def test_one_it_does_not_list_is_counted_and_named(self):
        self.answer("/v2/account/worldbosses", _ok(["drakkar", {"id": "the_shatterer"}, "drakkar", 7, ""]))
        self.answer("/v2/account/dungeons", _ok(["ac_story", "new_path"]))
        said = self.ask("today").splitlines()
        self.assertEqual(said[1], "World bosses today: 2 of 6 killed: Drakkar; The Shatterer.")
        self.assertIn("Dungeon paths today: 2 of 5: Ascalonian Catacombs (Ac Story); New Path.", said)

    def test_many_still_to_do(self):
        many = [f"boss_{n:02}" for n in range(gw2_tools.LEFT_LISTED + 2)]
        self.answer("/v2/worldbosses", _ok(many))
        self.answer("/v2/account/worldbosses", _ok([]))
        said = self.ask("today").splitlines()
        self.assertEqual(said[2], "Still to do: " + "; ".join(f"Boss {n:02}" for n in range(gw2_tools.LEFT_LISTED))
                         + "; and 2 more.")


class TestTheLastSave(TodayCase):
    """The lists update when the game saves the account: saved before a
    reset, what that reset empties is not asked for."""

    def saved(self, when):
        self.answer("/v2/account", _ok({"id": "x", "last_modified": when}))
        return self.ask("today").splitlines()

    def test_before_the_daily_reset(self):
        said = self.saved("2026-12-08T23:10:00Z")
        self.assertEqual(said[1], "Nothing is shown for today: the game last saved your account on Tuesday at 5:10 PM "
                                  "CST, before the reset, so its lists are from before it. They catch up once you log "
                                  "in.")
        self.assertTrue(said[2].startswith("Raid encounters this week: 6 of 8"))
        for path in ("/v2/account/worldbosses", "/v2/account/mapchests", "/v2/account/dailycrafting",
                     "/v2/account/dungeons"):
            self.assertEqual(self.sent_to(path), [])

    def test_before_the_weekly_reset_too(self):
        said = self.saved("2026-12-07T07:29:59Z")
        self.assertTrue(said[1].startswith("Nothing is shown for today or this week's raids: the game last saved "
                                           "your account on Monday at 1:29 AM CST"))
        self.assertTrue(said[2].startswith("The Wizard's Vault shop this season"))
        self.assertEqual(self.sent_to("/v2/account/raids"), [])

    def test_between_the_resets(self):
        self.utc[0] = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)      # a Monday, after both
        said = self.saved("2026-12-14T03:00:00Z")
        self.assertTrue(said[1].startswith("Nothing is shown for this week's raids: the game last saved your "
                                           "account on Sunday at 9:00 PM CST"))
        self.assertTrue(said[2].startswith("World bosses today: 3 of 5"))

    def test_saved_since_or_unknown(self):
        for when in ("2026-12-09T00:00:00Z", "2026-12-09T00:00:00+00:00", None, "yesterday", "2026-12-08T10:00:00",
                     7):
            with self.subTest(when=when):
                said = self.saved(when)
                self.assertTrue(said[1].startswith("World bosses today"), said[1])
        self.answer("/v2/account", httpx.Response(503, json={"text": "busy"}))
        self.assertTrue(self.ask("today").splitlines()[1].startswith("World bosses today"))

    def test_only_the_last_save_answered(self):
        for path in KEYED:
            self.answer(path, httpx.Response(503, json={"text": "busy"}))
        said = self.saved("2026-12-07T07:00:00Z")
        self.assertTrue(said[1].startswith("Nothing is shown for today or this week's raids"))
        self.assertEqual(said[-1], "ArenaNet couldn't show the Wizard's Vault shop just now.")


class TestTheShop(TodayCase):

    def test_none_listed(self):
        self.answer("/v2/account/wizardsvault/listings", _ok([]))
        self.assertEqual(self.ask("today").splitlines()[-1], "The Wizard's Vault shop lists nothing just now.")

    def test_nothing_bought(self):
        self.answer("/v2/account/wizardsvault/listings", _ok([{**r, "purchased": 0} for r in LISTINGS]))
        self.assertEqual(self.ask("today").splitlines()[-1],
                         f"The Wizard's Vault shop this season: nothing bought, {gw2_tools.SHOP_DOUBT}; 2 of the 2 "
                         "listings with a limit have some left.")
        self.assertEqual(self.sent_to("/v2/items"), [])

    def test_at_most_so_many_named(self):
        rows = [{"id": n, "item_id": 19976, "item_count": 1, "purchased": 1} for n in range(gw2_tools.SHOP_LISTED + 3)]
        self.answer("/v2/account/wizardsvault/listings", _ok(rows))
        said = self.ask("today").splitlines()
        self.assertEqual(said[-1], "- …and 3 more")
        self.assertEqual(said.count("- Mystic Coin: bought 1"), gw2_tools.SHOP_LISTED)
        self.answer("/v2/account/wizardsvault/listings", _ok(rows[:gw2_tools.SHOP_LISTED]))
        self.assertEqual(self.ask("today").splitlines()[-1], "- Mystic Coin: bought 1")

    def test_names_it_cannot_get(self):
        self.answer("/v2/items", httpx.Response(503, json={"text": "busy"}))
        self.assertIn("- an item ArenaNet doesn't name ×5: bought 2 of 5", self.ask("today").splitlines())


class TestTheResets(TodayCase):

    def resets(self, now, zone="America/Chicago") -> str:
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", zone):
            return gw2_tools._resets(now)

    def test_in_local_time(self):
        for now, zone, said in (
                (datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc), "Asia/Tokyo",
                 "The daily reset is next at 9:00 AM JST tomorrow, the weekly one (raids) on Monday 14 December at "
                 "4:30 PM JST."),
                (datetime(2026, 12, 14, 7, 0, tzinfo=timezone.utc), "UTC",
                 "The daily reset is next at 12:00 AM UTC tomorrow, the weekly one (raids) on Monday 14 December at "
                 "7:30 AM UTC."),
                # Once passed, a week on.
                (datetime(2026, 12, 14, 7, 30, tzinfo=timezone.utc), "UTC",
                 "The daily reset is next at 12:00 AM UTC tomorrow, the weekly one (raids) on Monday 21 December at "
                 "7:30 AM UTC."),
                # An evening here is the next day in UTC: tomorrow's reset, here.
                (datetime(2026, 12, 10, 3, 0, tzinfo=timezone.utc), "America/Chicago",
                 "The daily reset is next at 6:00 PM CST tomorrow, the weekly one (raids) on Monday 14 December at "
                 "1:30 AM CST."),
                (datetime(2026, 12, 13, 23, 59, tzinfo=timezone.utc), "America/Chicago",
                 "The daily reset is next at 6:00 PM CST today, the weekly one (raids) on Monday 14 December at "
                 "1:30 AM CST.")):
            with self.subTest(now=now, zone=zone):
                self.assertEqual(self.resets(now, zone), said)

    def test_a_zone_this_machine_does_not_know_is_utc(self):
        self.assertIn("12:00 AM UTC tomorrow", self.resets(datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
                                                            "Nowhere/Land"))


class TestAskingForIt(TodayCase):

    def test_by_other_words(self):
        for said in ("world bosses", "World Boss", "bosses", "raids", "raid", "dungeons", "map chests", "chests",
                     "time-gated", "Today", "daily crafting", "vault shop", "hero's choice", "this week"):
            with self.subTest(said=said):
                self.assertEqual(gw2_tools._loose_part(said), "today")
        self.assertEqual(gw2_tools._loose_part("dailies"), "vault")
        self.assertEqual(gw2_tools._loose_part("crafting"), "crafting")     # a discipline, maybe: refused

    def test_the_key_needs_progression(self):
        self.save(permissions=("account", "wallet"))
        said = self.ask("today")
        self.assertIn("progression", said)
        self.assertEqual(self.requests, [])
