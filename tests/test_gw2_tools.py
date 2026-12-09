"""gw2_tools and the gate around them: plans/15-guild-wars-2.md, G5.

A store of each test's own and ArenaNet behind httpx.MockTransport
(test_gw2_store.ArenaNetCase). The executor runs with its agent stood in for,
or, where what a tool did matters, with a real agent over a scripted model.
"""
import ast
import logging
import pathlib
import sqlite3
import unittest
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
from test_mister_fritz import _RecordingAgent, _ScriptedModel  # noqa: E402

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
        row = gw2_store.status(user)
        return gw2_tools.make_gw2_tools(user, row.permissions)["gw2_wallet"][0]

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
        self.assertEqual(said, "Your wallet, in the game's order:\nCoin: 123g 45s 67c\nKarma: 50,000\n"
                               "Gem: 12\nVolatile Magic: 7")
        self.assertTrue(flags.gw2_ran)
        self.assertEqual(self.keys_sent(), [f"Bearer {_KEY}"])
        for request in self.requests:
            self.assertNotIn(_KEY[:8], str(request.url))

    def test_coins(self):
        for copper, shown in ((0, "0c"), (5, "5c"), (105, "1s 5c"), (10000, "1g 0s 0c"),
                              (123456789, "12,345g 67s 89c")):
            self.assertEqual(gw2_tools.coins(copper), shown)

    def test_one_asked_about_by_name(self):
        self.save()
        tool = self.wallet()
        self.assertEqual(self.call(tool, currency="  karma "),
                         "Karma: 50,000\nAlso in your wallet:\nCoin: 123g 45s 67c\nGem: 12\nVolatile Magic: 7")
        # Held none of it: said so, not left out.
        self.assertTrue(self.call(tool, currency="Laurel").startswith("Laurel: 0\n"))
        # Part of a name: the few that hold it.
        self.assertTrue(self.call(tool, currency="magic").startswith("Volatile Magic: 7\nUnbound Magic: 0\n"))
        said = self.call(tool, currency="Glory")
        self.assertTrue(said.startswith("Guild Wars 2 has no currency called 'Glory'.\n"))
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
        self.assertTrue(said.endswith("…and 15 more."))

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
        with patch.object(gw2_tools.time, "monotonic", return_value=gw2_tools._CURRENCIES[0] + 24 * 3600):
            self.call(tool)
        self.assertEqual(self.asked("/v2/currencies"), 2)

    def test_the_names_are_arenanets_but_tidied(self):
        self.answer("/v2/currencies", _ok([{"id": 2, "name": " Kar\nma " + "x" * 100, "order": 1},
                                           {"id": "3", "name": "Bad"}, {"id": 4}, "junk"]))
        self.save()
        said = self.call(self.wallet())
        self.assertIn("Kar ma " + "x" * 53 + ": 50,000", said)
        self.assertIn("Currency 1: 123g 45s 67c", said)
        self.answer("/v2/currencies", _ok([]))
        gw2_tools._CURRENCIES = None
        with self.assertRaises(gw2_client.Unavailable):
            self.call(self.wallet())

    def test_its_schema_takes_no_key_token_or_user(self):
        self.save()
        tool = self.wallet()
        self.assertEqual(set(tool.args), {"currency"})
        self.assertEqual(set(gw2_tools.NAMES), {"gw2_wallet"})

    def test_offered_only_with_the_wallet_permission(self):
        self.assertEqual(gw2_tools.make_gw2_tools("discord-1", ("account", "characters")), {})
        made = gw2_tools.make_gw2_tools("discord-1", ("account", "wallet"))
        self.assertEqual(set(made), {"gw2_wallet"})
        self.assertEqual(made["gw2_wallet"][1], gw2_tools.WALLET_LINE)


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

    def test_registering_again_is_a_new_tool_set(self):
        self.save(permissions=("account",))
        tools, _, _ = self.offered(**_DM)
        self.assertNotIn("gw2_wallet", tools or [])
        self.save(permissions=("account", "wallet"))
        tools, _, _ = self.offered(**_DM)
        self.assertIn("gw2_wallet", tools)
        gw2_store.forget("discord-1")
        self.save(permissions=("account",))
        tools, _, _ = self.offered(**_DM)
        self.assertNotIn("gw2_wallet", tools or [])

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
        self.assertEqual(key[4], ("gw2_wallet", ("gw2", gw2_store.status("discord-1").rev)))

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
                             {"desk_note", "gw2_wallet"})
            for broken in ((gw2_store, "status"), (gw2_store, "usable"), (gw2_tools, "make_gw2_tools"),
                           (gw2_tools, "gate")):
                with self.subTest(broken=broken[1]), \
                        patch.object(*broken, side_effect=sqlite3.OperationalError("disk I/O error")), \
                        patch.object(mister_fritz.METRICS, "increment") as counted, \
                        self.assertLogs("mister_fritz", "WARNING") as logs:
                    tools, decided = mister_fritz._per_user_tools("discord-1", surface="desk", private=True)
                self.assertEqual((set(tools), decided), ({"desk_note"}, ("desk_note",)))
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
        self.assertEqual(decided, ("gw2_wallet", ("gw2", gw2_store.status("discord-1").rev)))
        self.assertTrue(mister_fritz._gw2_open(decided))
        self.assertFalse(mister_fritz._gw2_open(("desk_note",)))

    def test_the_call_site_passes_the_turn_s_surface_and_privacy(self):
        tree = ast.parse((REPO / "mister_fritz.py").read_text(encoding="utf-8"))
        executor = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "executor")
        [call] = [n for n in ast.walk(executor) if isinstance(n, ast.Call)
                  and getattr(n.func, "id", None) == "_per_user_tools"]
        self.assertEqual([ast.unparse(a) for a in call.args], ["user_id"])
        self.assertEqual({k.arg: ast.unparse(k.value) for k in call.keywords},
                         {"surface": "metadata.get('surface')", "private": "metadata.get('private') is True"})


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
        self.assertNotIn("enough for a sword", self.shown(agent))
        self.assertIn("how many again?", self.shown(agent))
        self.assertFalse(flags.gw2_in_view)
        self.assertEqual(out["messages"][0].additional_kwargs.keys(), {"ts"})
        # Out of the window, with the answer still in the thread.
        whole = self.thread()[:4] + trimmed
        with patch.object(mister_fritz, "_history_window", lambda messages: messages[-3:]):
            mister_fritz._AGENT_CACHE.clear()
            _, agent, out = self.offered(messages=whole, turn_flags=mister_fritz._TurnFlags(), **_DM)
        self.assertNotIn("12 gems", self.shown(agent))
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

    def test_the_summary_never_holds_it(self):
        captured = []
        state = {"messages": self.thread()}
        with patch.object(mister_fritz, "SUMMARIZE_ASYNC", False), \
                patch.object(mister_fritz, "_summarize_and_profile", lambda msgs, uid: captured.append(msgs)):
            out = mister_fritz.summarize_conversation(state, {"metadata": {"user_id": "discord-1"}})
        self.assertEqual([m.id for m in captured[0]], ["h0", "a0", "h2", "a2", "h3"])
        # The trim is what it was.
        self.assertEqual(len(out["messages"]), len(state["messages"]) - 2)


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
        self.assertIn("Coin: 123g 45s 67c", self.tool_said())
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
        self.assertIn("Coin: 123g 45s 67c", self.tool_said())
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
                  HumanMessage(content="and the time?", id="h2"), AIMessage(content="Noon, sir.", id="a2")]
        snapshot = MagicMock(values={"messages": thread})
        with patch.object(mister_fritz.app, "get_state", return_value=snapshot):
            return " ".join(m["content"] for m in admin_panel._load_chat_history("web-alice"))

    def test_none_without_its_setting(self):
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", False):
            shown = self.page()
        self.assertNotIn("12 gems", shown)
        self.assertNotIn("how many gems", shown)
        self.assertIn("Noon, sir.", shown)
        with patch.object(fritz_utils, "GW2_WEB_ENABLED", True):
            self.assertIn("You hold 12 gems, sir.", self.page())


class TestNothingCarriedOutOfIt(unittest.TestCase):
    """The desk note is shown on every one of the owner's turns, a guild one
    among them; a reminder's words run as a turn of their own, unmarked and
    remembered. Neither is made on a turn Guild Wars 2 was in."""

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
        self.assertTrue(any("tool gw2_wallet failed" in line for line in logs.output))
        self.assertNotIn("Zojja", "\n".join(logs.output))
        self.assertTrue(mister_fritz._words_tool("gw2_wallet"))


class TestEveryCallerSaysWhereItIs(unittest.TestCase):
    """ask_stuff's surface and private, from every caller (gw2_tools.gate)."""

    EXPECTED = {"main_discord.py": [("'discord'", "isinstance(channel, discord.DMChannel)")],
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
