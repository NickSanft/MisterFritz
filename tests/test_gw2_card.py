"""His Guild Wars 2 card on the desk (gw2_card.py; plan 28, F14): what a look
at the day's Wizard's Vault and the week's says, and how seldom he looks."""
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

import fritz_utils
import gw2_card
import gw2_client
import gw2_store
from tests.test_gw2_tools import AccountCase, _ACCOUNT_DATA, _KEY, _ok

ME = "discord-1"
DAILY = "/v2/account/wizardsvault/daily"
WEEKLY = "/v2/account/wizardsvault/weekly"
ARMORY = "/v2/account/legendaryarmory"
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
SAVED = {**_ACCOUNT_DATA, "last_modified": "2026-12-09T11:20:00Z"}


def objective(title="Complete 3 Events", now=1, of=3, claimed=False, **more):
    return {"id": 7, "title": title, "track": "PvE", "acclaim": 10, "progress_current": now, "progress_complete": of, "claimed": claimed, **more}


def vault(done=3, of=4, claimed=False, **more):
    return _ok({"meta_progress_current": done, "meta_progress_complete": of, "meta_reward_claimed": claimed,
                "objectives": [objective(claimed=claimed)], **more})


class CardCase(AccountCase):
    def setUp(self):
        super().setUp()
        self.clock = [1000.0]
        for p in (patch.dict(gw2_card._LOOKS, clear=True), patch.object(gw2_card, "_FAILING", set()),
                  patch.dict(gw2_card._GOLD, clear=True), patch.dict(gw2_card._KINDS, clear=True),
                  patch.object(gw2_client, "_JOB_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                  patch.object(gw2_card, "_now", lambda: self.utc[0]),
                  patch.object(gw2_card, "time", SimpleNamespace(monotonic=lambda: self.clock[0]))):
            p.start()
            self.addCleanup(p.stop)
        self.answer("/v2/account", _ok(SAVED))
        self.answer(DAILY, vault())
        self.answer(WEEKLY, vault(1, 6, objectives=[objective("Complete 10 Events", 1, 10)]))

    def later(self, seconds):
        self.clock[0] += seconds
        self.utc[0] += timedelta(seconds=seconds)

    def card(self):
        payload = gw2_card.get(ME)
        return payload and (payload.done, payload.of, payload.claimed, payload.why)

    def looks(self) -> int:
        return len(self.sent_to(DAILY))


class TestWhatItSays(CardCase):
    def test_how_far_the_day_is(self):
        self.save(permissions=("account", "progression"))
        self.assertEqual(gw2_card.get(ME).model_dump(), {
            "done": 3, "of": 4, "claimed": False, "why": None,
            "resets_at": "2026-12-10T00:00:00+00:00", "read_at": "2026-12-09T12:00:00+00:00", "gold": None,
            "daily": [{"title": "Complete 3 Events", "track": "PvE", "now": 1, "of": 3, "claimed": False}],
            "week": {"done": 1, "of": 6, "claimed": False, "resets_at": "2026-12-14T07:30:00+00:00",
                     "objectives": [{"title": "Complete 10 Events", "track": "PvE", "now": 1, "of": 10, "claimed": False}]}})
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"] * 3)

    def test_an_objective_is_as_the_game_says_it_and_no_longer_than_a_card_holds(self):
        self.save(permissions=("account", "progression"))
        self.answer(DAILY, vault(objectives=[
            objective("Log In", 1, 1, True), objective("Win a  Match\nor two", 5, 3, track="PvP"), objective("x" * 200, -2, 4),
            {"title": "Of no number", "track": None}, objective(""), objective(None), "Log In", None]))
        self.assertEqual([tuple(o.model_dump().values()) for o in gw2_card.get(ME).daily], [
            ("Log In", "PvE", 1, 1, True), ("Win a Match or two", "PvP", 3, 3, False), ("x" * 100, "PvE", 0, 4, False),
            ("Of no number", None, 0, 0, False)])
        self.later(900)
        self.answer(DAILY, vault(objectives=[objective(f"Number {n}") for n in range(40)]))
        self.assertEqual([o.title for o in gw2_card.get(ME).daily], [f"Number {n}" for n in range(12)])
        self.later(900)
        self.answer(DAILY, vault(objectives={"title": "not a list"}))
        self.assertEqual(gw2_card.get(ME).daily, [])

    def test_the_day_stands_without_a_week_that_cant_be_read(self):
        self.save(permissions=("account", "progression"))
        for what, answer in (("down", httpx.Response(503, json={"text": "API not active"})), ("not a list", _ok([])),
                             ("no count", _ok({"objectives": []})), ("gone", httpx.Response(404, json={"text": "no such id"}))):
            with self.subTest(what):
                gw2_card._LOOKS.clear()
                self.answer(WEEKLY, answer)
                with self.assertLogs("gw2_card", "INFO") as logs:
                    self.assertEqual((self.card(), gw2_card.get(ME).week), ((3, 4, False, None), None))
                self.assertNotIn(_KEY[:8], str(logs.output))

    def test_a_key_refused_at_the_week_alone_is_a_good_one(self):
        """ArenaNet took it twice a moment before, and refuses good ones now and then."""
        self.save(permissions=("account", "progression"))
        for answer in (httpx.Response(401, json={"text": "Invalid access token"}), httpx.Response(400, json={"text": "invalid key"})):
            gw2_card._LOOKS.clear()
            self.answer(WEEKLY, answer)
            self.assertEqual((self.card(), gw2_card.get(ME).week), ((3, 4, False, None), None))
        self.answer(DAILY, httpx.Response(401, json={"text": "Invalid access token"}))
        gw2_card._LOOKS.clear()
        self.assertEqual(self.card()[3], "refused")

    def test_more_done_than_it_wants_is_all_of_it(self):
        self.save(permissions=("account", "progression"))
        self.answer(DAILY, vault(done=7))
        self.assertEqual(self.card(), (4, 4, False, None))

    def test_none_of_todays_until_they_have_been_in_since_the_reset(self):
        """ArenaNet's list is that of the last day played."""
        self.save(permissions=("account", "progression"))
        self.answer("/v2/account", _ok({**SAVED, "last_modified": "2026-12-08T23:59:00Z"}))
        self.answer(DAILY, vault(done=4, claimed=True))
        self.assertEqual(self.card(), (0, 4, False, None))
        said = gw2_card.get(ME)
        self.assertEqual((said.daily, said.week.done, len(said.week.objectives)), ([], 1, 1), "the week is the same still")

    def test_nor_any_of_the_weeks_since_its_own(self):
        self.save(permissions=("account", "progression"))
        self.answer("/v2/account", _ok({**SAVED, "last_modified": "2026-12-07T07:29:00Z"}))
        self.answer(WEEKLY, vault(6, 6, True))
        self.assertEqual(gw2_card.get(ME).week.model_dump(), {
            "done": 0, "of": 6, "claimed": False, "resets_at": "2026-12-14T07:30:00+00:00", "objectives": []})
        gw2_card._LOOKS.clear()
        self.answer("/v2/account", _ok({**SAVED, "last_modified": "2026-12-07T07:30:00Z"}))
        self.assertEqual((gw2_card.get(ME).week.done, gw2_card.get(ME).daily), (6, []))

    def test_no_key_is_said_and_nothing_is_asked(self):
        self.assertEqual(self.card(), (0, 0, False, "key"))
        self.assertEqual(self.requests, [])

    def test_nor_with_one_that_may_not_say(self):
        self.save(permissions=("account",))
        self.assertEqual(self.card(), (0, 0, False, "permission"))
        self.assertEqual(self.requests, [])

    def test_one_arenanet_refuses(self):
        self.save(permissions=("account", "progression"))
        self.answer("/v2/account", httpx.Response(401, json={"text": "Invalid access token"}))
        self.assertEqual(self.card(), (0, 0, False, "refused"))
        asked = len(self.requests)
        self.assertEqual(self.card()[3], "refused")
        self.assertEqual(len(self.requests), asked, "not put to it again at once")

    def test_an_answer_that_tells_nothing_is_none(self):
        self.save(permissions=("account", "progression"))
        for what, path, answer in (("no save", "/v2/account", _ok({})), ("no count", DAILY, _ok({"objectives": []})),
                                   ("not a list", DAILY, _ok([])), ("nothing wanted", DAILY, vault(0, 0)),
                                   ("down", DAILY, httpx.Response(503, json={"text": "API not active"}))):
            with self.subTest(what):
                self.answer("/v2/account", _ok(SAVED))
                self.answer(path, answer)
                gw2_card._LOOKS.clear()
                gw2_card._FAILING.clear()
                with self.assertLogs("gw2_card", "WARNING") as logs:
                    self.assertIsNone(gw2_card.get(ME))
                self.assertNotIn(_KEY[:8], str(logs.output))


class TestWhatSettingsSaysOfIt(unittest.TestCase):
    """The card is off until its switch is turned on, and that says he looks by
    himself, and how often (plan 28, F14)."""

    def test_how_often_he_looks_is_said_before_it_is_turned_on(self):
        words = (Path(__file__).parents[1] / "desktop/src/control/cardStates.ts").read_text(encoding="utf-8")
        self.assertEqual(words.count(f"by himself, every {gw2_card.EVERY_S / 60:.0f} minutes."), 2)


class TestHowSeldomHeLooks(CardCase):
    def setUp(self):
        super().setUp()
        self.save(permissions=("account", "progression"))

    def test_once_a_quarter_hour(self):
        self.assertEqual(self.card(), (3, 4, False, None))
        self.assertEqual(gw2_card.next_in(ME), 900)
        self.assertEqual(gw2_card.ttl_left(ME), 1800)
        self.later(899)
        self.card()
        self.assertEqual((self.looks(), gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (1, 1, 901))
        self.later(1)
        self.answer(DAILY, vault(done=4))
        self.assertEqual((self.card(), self.looks()), ((4, 4, False, None), 2))

    def test_still_for_the_week_once_the_day_is_claimed(self):
        self.answer(DAILY, vault(4, 4, True))
        self.card()
        self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (900, 1800))
        self.later(900)
        self.answer(WEEKLY, vault(2, 6))
        self.assertEqual((self.card(), gw2_card.get(ME).week.done, self.looks()), ((4, 4, True, None), 2, 2))
        self.answer(WEEKLY, httpx.Response(503, json={"text": "API not active"}))
        self.later(900)
        self.assertEqual((gw2_card.get(ME).week, self.looks()), (None, 3))
        self.later(900)
        self.card()
        self.assertEqual(self.looks(), 4, "a week he couldn't read isn't one that is claimed")

    def test_still_for_an_objective_over_what_the_rewards_want(self):
        """The week lists nine and wants six: with both rewards claimed, the card still says how far the rest are."""
        self.answer(DAILY, vault(4, 4, True))
        done = [objective(f"Number {n}", 3, 3, True) for n in range(6)]
        for more, looks in (([objective("Complete 10 Events", 4, 10)], 2), ([objective("Complete 10 Events", 10, 10)], 3)):
            self.answer(WEEKLY, vault(6, 6, True, objectives=done + more))
            self.card()
            self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (900, 1800))
            self.later(900)
            self.assertEqual((self.card()[:3], self.looks()), ((4, 4, True), looks))
        self.later(900)
        self.answer(WEEKLY, vault(6, 6, True, objectives=done + [objective("Complete 10 Events", 10, 10, True)]))
        self.card()
        self.assertEqual((self.looks(), gw2_card.ttl_left(ME)), (4, 12 * 3600 - 3 * 900), "to the day's end")
        self.later(900)
        self.card()
        self.assertEqual(self.looks(), 4)

    def test_nor_is_a_day_still_to_be_claimed_let_go_for_a_week_that_is(self):
        """The reward itself, with each objective's already claimed."""
        self.answer(DAILY, vault(4, 4, objectives=[objective(claimed=True)]))
        self.answer(WEEKLY, vault(6, 6, True))
        self.card()
        self.later(900)
        self.card()
        self.assertEqual(self.looks(), 2)

    def test_and_just_after_the_weeks_reset(self):
        """Monday at 07:30 UTC, in the middle of the game's day."""
        self.utc[0] = datetime(2026, 12, 14, 7, 20, tzinfo=timezone.utc)
        self.answer("/v2/account", _ok({**SAVED, "last_modified": "2026-12-14T07:10:00Z"}))
        self.answer(DAILY, vault(4, 4, True))
        self.answer(WEEKLY, vault(6, 6, True))
        self.assertEqual(gw2_card.get(ME).week.resets_at, "2026-12-14T07:30:00+00:00")
        self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (600, 600))
        self.later(599)
        self.card()
        self.assertEqual(self.looks(), 1)
        self.later(1)
        said = gw2_card.get(ME)
        self.assertEqual((self.looks(), said.done, said.claimed), (2, 4, True), "the day is the same still")
        self.assertEqual((said.week.done, said.week.objectives, said.week.resets_at), (0, [], "2026-12-21T07:30:00+00:00"))

    def test_not_again_that_day_once_it_and_the_week_are_claimed(self):
        self.answer(DAILY, vault(4, 4, True))
        self.answer(WEEKLY, vault(6, 6, True))
        self.card()
        self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (900, 12 * 3600))
        self.later(11 * 3600)
        self.assertEqual((self.card(), self.looks()), ((4, 4, True, None), 1))
        self.assertEqual(gw2_card.next_in(ME), 900, "what he has is read again, for another key's sake")
        self.later(3601)
        self.assertEqual((self.card(), self.looks()), ((0, 4, False, None), 2))

    def test_and_just_after_the_reset_whatever_was_found(self):
        self.later(12 * 3600 - 300)
        self.card()
        self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (300, 300))
        self.later(301)
        self.card()
        self.assertEqual(self.looks(), 2)

    def test_what_he_found_stands_a_while_when_arenanet_is_away(self):
        self.card()
        self.answer(DAILY, httpx.Response(503, json={"text": "API not active"}))
        self.later(900)
        with self.assertLogs("gw2_card", "WARNING"):
            self.assertEqual(self.card(), (3, 4, False, None))
        self.assertEqual((gw2_card.next_in(ME), gw2_card.ttl_left(ME)), (900, 900))
        self.later(900)
        with self.assertNoLogs("gw2_card", "WARNING"):
            self.assertIsNone(self.card(), "half an hour old, and there is no newer")
        self.assertEqual(self.looks(), 3)
        self.assertIsNone(self.card())
        self.assertEqual(self.looks(), 3, "nor is it asked at once again")

    def test_nor_sooner_when_something_else_goes_wrong(self):
        self.card()
        self.later(900)
        with patch.object(gw2_card, "_look", side_effect=sqlite3.OperationalError("database is locked")), self.assertRaises(sqlite3.OperationalError):
            self.card()
        self.assertEqual(gw2_card.next_in(ME), 900)
        self.assertEqual((self.card(), self.looks()), ((3, 4, False, None), 1))

    def test_a_key_forgotten_takes_what_it_read_with_it(self):
        self.card()
        gw2_store.forget(ME)
        self.assertEqual(self.card(), (0, 0, False, "key"))
        self.save(permissions=("account", "progression"))
        self.assertEqual((self.card(), self.looks()), ((3, 4, False, None), 2))


# What ArenaNet asks of a key that is to read the armory (plans/15-guild-wars-2.md).
GOLD_NEEDS = ("inventories", "unlocks")


class TestTheGoldMarks(CardCase):
    """What kind each legendary in the armory is, for its mark in the study."""
    ALL = ("account", "inventories", "progression", "unlocks")
    THINGS = {30703: {"type": "Weapon", "details": {"type": "Greatsword"}}, 80384: {"type": "Armor", "details": {"type": "Helm"}},
              91234: {"type": "Trinket", "details": {"type": "Ring"}}, 74155: {"type": "Back"}, 101582: {"type": "Relic"}}

    def setUp(self):
        super().setUp()
        self.save(permissions=self.ALL)
        self.holds(91234, 30703)
        self.answer("/v2/items", self.items)

    def items(self, request):
        asked = [int(i) for i in request.url.params["ids"].split(",")]
        known = [{"id": i, "name": "Sunrise", **self.THINGS[i]} for i in asked if i in self.THINGS]
        return httpx.Response(200 if len(known) == len(asked) else 206 if known else 404, json=known or {"text": "all ids provided are invalid"})

    def holds(self, *ids):
        self.answer(ARMORY, _ok([{"id": i, "count": 1 + i % 2} for i in ids]))

    def gold(self):
        payload = gw2_card.get(ME)
        return payload and payload.gold

    def test_are_one_for_each_by_its_kind(self):
        self.assertEqual(self.gold(), ["greatsword", "ring"])
        self.holds(74155, 101582, 80384, 30703)
        self.later(3600)
        self.assertEqual(self.gold(), ["greatsword", "back", "helm", "relic"])
        self.assertEqual([r.url.params["ids"] for r in self.sent_to("/v2/items")], ["30703,91234", "74155,80384,101582"], "no item twice")
        self.assertTrue(all("Authorization" not in r.headers for r in self.sent_to("/v2/items")), "the key is no business of theirs")

    def test_are_asked_for_behind_everything_people_ask_themselves(self):
        behind = []
        with patch.object(gw2_client, "_JOB_BUCKET", SimpleNamespace(take=lambda: behind.append(1))):
            self.gold()
        self.assertEqual((len(behind), len(self.requests)), (5, 5), "the save, the day's vault, the week's, the armory, the items")

    def test_are_none_with_an_empty_armory_and_asked_after_no_item(self):
        self.holds()
        self.assertEqual((self.gold(), self.sent_to("/v2/items")), ([], []))

    def test_say_so_of_one_whose_kind_nobody_knows(self):
        self.holds(30703, 99999)
        self.assertEqual(self.gold(), ["greatsword", "legendary"])
        self.THINGS = {99999: {"type": "Weapon", "details": {"type": "A <b>new</b> one"}}}
        gw2_card._KINDS.clear()
        self.later(3600)
        self.assertEqual(self.gold(), ["legendary", "weapon"])
        self.assertEqual([gw2_card._kind(x) for x in ({}, {"details": []}, {"type": 3}, {"type": "Ünique"}, {"type": "x" * 21})], ["legendary"] * 5)

    def test_leave_out_what_isnt_one(self):
        self.answer(ARMORY, _ok([{"id": 30703, "count": 0}, {"id": "91234", "count": 1}, None, {"id": True, "count": 1}, {"id": 91234, "count": 2}]))
        self.assertEqual(self.gold(), ["ring"])

    def test_are_asked_for_once_an_hour_and_go_on_once_all_is_claimed(self):
        self.answer(DAILY, vault(4, 4, True))
        self.answer(WEEKLY, vault(6, 6, True))
        self.gold()
        self.holds(91234, 30703, 80384)
        for _ in range(3):
            self.later(900)
            self.assertEqual((self.gold(), len(self.sent_to(ARMORY))), (["greatsword", "ring"], 1))
        self.later(900)
        self.assertEqual((self.gold(), len(self.sent_to(ARMORY)), self.looks()), (["greatsword", "helm", "ring"], 2, 1))

    def test_stand_while_arenanet_has_no_answer_and_are_asked_for_a_quarter_hour_on(self):
        self.gold()
        for answer in (httpx.Response(503, json={"text": "API not active"}), _ok({"text": "what?"})):
            self.answer(ARMORY, answer)
            self.later(3600)
            before = len(self.sent_to(ARMORY))
            self.assertEqual(self.gold(), ["greatsword", "ring"])
            asked = len(self.sent_to(ARMORY)) - before
            self.assertGreater(asked, 0)
            self.later(899)
            self.gold()
            self.assertEqual(len(self.sent_to(ARMORY)) - before, asked)
        self.holds(80384)
        self.later(1)
        self.assertEqual(self.gold(), ["helm"])

    def test_arent_known_where_the_key_may_not_say_and_the_day_is_all_the_same(self):
        for lacks in GOLD_NEEDS:
            self.save(permissions=[p for p in self.ALL if p != lacks])
            self.assertEqual((self.gold(), self.card(), self.sent_to(ARMORY)), (None, (3, 4, False, None), []), lacks)
        self.save(permissions=("account", *GOLD_NEEDS))
        self.assertEqual((self.gold(), self.card()), (["greatsword", "ring"], (0, 0, False, "permission")))

    def test_are_known_still_of_a_key_that_is_refused_for_now_and_not_asked_for_by_it(self):
        self.gold()
        self.later(3600)
        self.answer("/v2/account", httpx.Response(401, json={"text": "Invalid access token"}))
        self.assertEqual((self.card()[3], self.gold()), ("refused", ["greatsword", "ring"]))
        self.assertEqual(len(self.sent_to(ARMORY)), 1)

    def test_go_with_the_key(self):
        self.gold()
        gw2_store.forget(ME)
        self.assertEqual((self.card()[3], self.gold()), ("key", None))
        self.holds()
        self.save(permissions=self.ALL)
        self.assertEqual(self.gold(), [])


class TestWhoIsTold(CardCase):
    def test_of_each_key_that_changes(self):
        told = []
        with patch.object(gw2_store, "_WATCHERS", [lambda who: 1 / 0, told.append]), self.assertLogs("gw2_store", "ERROR"), \
                patch.dict(fritz_utils.IDENTITY_LINKS, {ME: "discord-3"}):
            with patch.dict(fritz_utils.IDENTITY_LINKS, clear=True):
                self.save(permissions=("account", "progression"))
            self.assertEqual(told, [ME])
            gw2_store.forget("discord-2")
            self.assertEqual(told, [ME])
            self.assertEqual(gw2_store.move(ME, "discord-3").outcome, gw2_store.MOVE_MOVED)
            self.assertEqual(told, [ME, ME, "discord-3"])
            gw2_store.forget("discord-3")
            self.assertEqual(told[3:], ["discord-3"])

    def test_nothing_of_the_game_while_it_is_off(self):
        self.assertTrue(gw2_card.fed())
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            self.assertFalse(gw2_card.fed())
