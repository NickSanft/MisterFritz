"""His Guild Wars 2 card on the desk (gw2_card.py; plan 28, F14): what a look
at the day's Wizard's Vault says, and how seldom he looks."""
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
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
SAVED = {**_ACCOUNT_DATA, "last_modified": "2026-12-09T11:20:00Z"}


def vault(done=3, of=4, claimed=False, **more):
    return _ok({"meta_progress_current": done, "meta_progress_complete": of, "meta_reward_claimed": claimed,
                "objectives": [{"title": "A secret of theirs"}], **more})


class CardCase(AccountCase):
    def setUp(self):
        super().setUp()
        self.clock = [1000.0]
        for p in (patch.dict(gw2_card._LOOKS, clear=True), patch.object(gw2_card, "_FAILING", set()),
                  patch.object(gw2_client, "_JOB_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                  patch.object(gw2_card, "_now", lambda: self.utc[0]),
                  patch.object(gw2_card, "time", SimpleNamespace(monotonic=lambda: self.clock[0]))):
            p.start()
            self.addCleanup(p.stop)
        self.answer("/v2/account", _ok(SAVED))
        self.answer(DAILY, vault())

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
            "resets_at": "2026-12-10T00:00:00+00:00", "read_at": "2026-12-09T12:00:00+00:00"})
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"] * 2)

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

    def test_not_again_that_day_once_it_is_claimed(self):
        self.answer(DAILY, vault(4, 4, True))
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
