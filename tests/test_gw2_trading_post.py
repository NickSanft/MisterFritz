"""The trading post (plans/21-gw2-achievements.md, A5): open orders, what
was bought and sold in the last 90 days, read page by page, and the
delivery box; the key's tradingpost permission; never shown to a channel.

ArenaNet's answers are recorded ones (test_gw2_tools.GW2Case): no request
leaves the test.
"""
from unittest.mock import patch

import discord
import httpx

import bot_commands
import fritz_utils
import gw2_client
import gw2_tools

from test_gw2_tools import _ALL, AccountCase, _ok  # noqa: E402
from test_gw2_commands import CommandsCase  # noqa: E402
from test_bot_commands import _fake_interaction  # noqa: E402

_TP = (*_ALL, "tradingpost")
ITEMS = [{"id": 19721, "name": "Glob of Ectoplasm"}, {"id": 24295, "name": "Vial of Powerful Blood"}]
ORDERS = [{"id": 1, "item_id": 19721, "price": 2500, "quantity": 250, "created": "2026-12-08T10:00:00+00:00"},
          {"id": 2, "item_id": 24295, "price": 41000, "quantity": 10, "created": "2026-12-01T09:30:00+00:00"},
          {"id": 3, "item_id": 19721, "price": 0, "quantity": 5}, "junk", {"item_id": True, "price": 5, "quantity": 1}]
PAST = [{"item_id": 19721, "price": 2600, "quantity": 100, "purchased": "2026-12-08T20:00:00+00:00"},
        {"item_id": 24295, "price": 40000, "quantity": 5, "purchased": "2026-12-05T10:00:00+00:00"},
        {"item_id": 19721, "price": 2550, "quantity": 50, "purchased": "2026-11-20T10:00:00+00:00"},
        {"item_id": 99999, "price": 100, "quantity": 1, "purchased": "2026-09-01T10:00:00+00:00"}]
_PATHS = {"buying": "/v2/commerce/transactions/current/buys", "selling": "/v2/commerce/transactions/current/sells",
          "bought": "/v2/commerce/transactions/history/buys", "sold": "/v2/commerce/transactions/history/sells"}


def _row(n, day=8):
    return {"item_id": 19721, "price": 100, "quantity": 1, "purchased": f"2026-12-{day:02d}T{n:02d}:00:00+00:00"}


class TradingPostCase(AccountCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/items", _ok(ITEMS))

    def tool(self, user="discord-1"):
        permissions = gw2_tools.gw2_store.status(user).permissions
        return gw2_tools.make_gw2_tools(user, permissions, private=True)["gw2_trading_post"][0]

    def trade(self, what, rows=None, permissions=_TP, **args):
        self.save(permissions=permissions)
        if rows is not None:
            self.answer(_PATHS[what], _ok(rows) if isinstance(rows, list) else rows)
        return self.call(self.tool(), what=what, **args)


class TestTheOrders(TradingPostCase):

    def test_buy_orders(self):
        self.assertEqual(self.trade("buying", ORDERS), "\n".join([
            "Your 2 buy orders, newest first, 103 gold, 50 silver in all:",
            "- Glob of Ectoplasm: 250 at 25 silver each, since 2026-12-08",
            "- Vial of Powerful Blood: 10 at 4 gold, 10 silver each, since 2026-12-01"]))

    def test_sell_listings(self):
        said = self.trade("selling", [{**ORDERS[1], "quantity": 1}])
        self.assertEqual(said, "Your 1 sell listing, newest first, 4 gold, 10 silver in all at their prices, of which "
                               "the trading post takes 10% as each sells:\n"
                               "- Vial of Powerful Blood: 1 at 4 gold, 10 silver each, since 2026-12-01")

    def test_none(self):
        self.assertEqual(self.trade("buying", []), "You have no buy orders open.")
        self.assertEqual(self.trade("selling", ["junk"]), "You have nothing listed for sale.")

    def test_more_than_are_named(self):
        rows = [{"item_id": 19721, "price": 100, "quantity": 1, "created": "nonsense"}] * 23
        lines = self.trade("buying", rows).splitlines()
        self.assertEqual(lines[0], "Your 23 buy orders, newest first, 23 silver in all:")
        self.assertEqual(lines[1], "- Glob of Ectoplasm: 1 at 1 silver each")
        self.assertEqual(lines[-1], "…and 3 more.")
        self.assertEqual(len(lines), 1 + gw2_tools.TRADES_LISTED + 1)

    def test_an_item_with_no_name(self):
        self.answer("/v2/items", httpx.Response(503, json={"text": "busy"}))
        self.assertIn("- an item ArenaNet does not name: 250 at 25 silver each", self.trade("buying", ORDERS))
        self.answer("/v2/items", httpx.ReadTimeout("slow"))
        self.assertIn("- an item ArenaNet does not name: 10 at", self.trade("buying", ORDERS))


class TestThePast(TradingPostCase):

    def test_sold(self):
        self.assertEqual(self.trade("sold", PAST), "\n".join([
            "Sold on the trading post in the last 90 days: 4 sales, 156 items, for 58 gold, 76 silver; after the "
            "trading post's 15% in fees you keep about 49 gold, 94 silver, 60 copper.",
            "Most coin first:",
            "- Glob of Ectoplasm: 150 for 38 gold, 75 silver, last on 2026-12-08",
            "- Vial of Powerful Blood: 5 for 20 gold, last on 2026-12-05",
            "- an item ArenaNet does not name: 1 for 1 silver, last on 2026-09-01"]))

    def test_the_day_is_theirs_and_not_utc_s(self):
        """Sold at 8:30 in the evening in Tennessee, 02:30 the next day in
        UTC."""
        rows = [{"item_id": 19721, "price": 100, "quantity": 1, "purchased": "2026-12-08T02:30:00+00:00"}]
        for zone, day in (("America/Chicago", 7), ("UTC", 8)):
            with self.subTest(zone=zone), patch.object(fritz_utils, "SCHEDULE_TIMEZONE", zone):
                self.assertTrue(self.trade("sold", rows).endswith(f"last on 2026-12-0{day}"))

    def test_bought(self):
        said = self.trade("bought", PAST[1:2])
        self.assertEqual(said, "Bought on the trading post in the last 90 days: 1 purchase, 5 items, for 20 gold.\n"
                               "Most coin first:\n- Vial of Powerful Blood: 5 for 20 gold, last on 2026-12-05")

    def test_this_week(self):
        said = self.trade("sold", PAST, days=7)
        self.assertTrue(said.startswith("Sold on the trading post in the last 7 days: 2 sales, 105 items, for 46 gold; "
                                        "after the trading post's 15% in fees you keep about 39 gold, 10 silver.\n"),
                        said)
        self.assertNotIn("does not name", said)

    def test_the_days_kept_to_what_arenanet_keeps(self):
        for days, span in ((0, "the last 1 day:"), (-5, "the last 1 day:"), (1, "the last 1 day:"),
                           (500, "the last 90 days:")):
            with self.subTest(days=days):
                self.assertIn(span, self.trade("sold", [_row(11, day=9)], days=days))
        self.assertEqual(self.trade("sold", [], days=3), "Nothing sold on the trading post in the last 3 days.")
        self.assertEqual(self.trade("bought", []), "Nothing bought on the trading post in the last 90 days.")
        # Open orders take no days.
        self.assertTrue(self.trade("buying", ORDERS, days=1).startswith("Your 2 buy orders"))

    def test_more_items_than_are_named(self):
        rows = [{**_row(1), "item_id": 100 + n, "price": 1000 - n} for n in range(22)]
        lines = self.trade("sold", rows).splitlines()
        self.assertEqual(lines[-1], "…and 2 more items.")
        self.assertEqual(len(lines), 2 + gw2_tools.TRADES_LISTED + 1)
        self.assertIn(": 1 for 10 silver, last on 2026-12-08", lines[2])
        self.assertEqual(self.trade("sold", rows[:21]).splitlines()[-1], "…and 1 more item.")
        self.assertEqual(len(self.trade("sold", rows[:20]).splitlines()), 2 + gw2_tools.TRADES_LISTED)

    def test_a_time_with_no_zone(self):
        """Kept, as one with no time is, and never compared with now."""
        rows = [{**_row(1), "purchased": "2026-12-08T20:00:00"}, {**_row(1), "purchased": "2026-11-01"}, _row(1, 1)]
        said = self.trade("sold", rows, days=7)
        self.assertTrue(said.startswith("Sold on the trading post in the last 7 days: 2 sales, 2 items"), said)


class TestThePages(TradingPostCase):

    def setUp(self):
        super().setUp()
        patcher = patch.object(gw2_tools, "TRADES_PAGE", 2)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pages(self) -> list[tuple[str, str]]:
        return [(r.url.params["page"], r.url.params["page_size"]) for r in self.sent_to(_PATHS["sold"])]

    def test_read_until_arenanet_s_total(self):
        self.save(permissions=_TP)
        total = {"X-Result-Total": "5"}
        self.answer(_PATHS["sold"], _ok([_row(5), _row(4)], **total), _ok([_row(3), _row(2)], **total),
                    _ok([_row(1)], **total))
        said = self.call(self.tool(), what="sold")
        self.assertEqual(self.pages(), [("0", "2"), ("1", "2"), ("2", "2")])
        self.assertIn("5 sales, 5 items", said)
        self.assertNotIn("read no further", said)

    def test_a_full_last_page_asks_no_more(self):
        self.save(permissions=_TP)
        total = {"X-Result-Total": "4"}
        self.answer(_PATHS["sold"], _ok([_row(5), _row(4)], **total), _ok([_row(3), _row(2)], **total),
                    _ok([_row(1)], **total))
        self.assertIn("4 sales", self.call(self.tool(), what="sold"))
        self.assertEqual(self.pages(), [("0", "2"), ("1", "2")])

    def test_a_cap_and_it_is_said(self):
        self.save(permissions=_TP)
        for total, said in (({"X-Result-Total": "1000"}, "(These are the newest 4 of 1,000: I read no further.)"),
                            ({}, "(These are the newest 4: I read no further.)")):
            with self.subTest(total=total), patch.object(gw2_tools, "TRADES_PAGES_MAX", 2):
                self.requests.clear()
                self.answer(_PATHS["sold"], _ok([_row(5), _row(4)], **total), _ok([_row(3), _row(2)], **total),
                            _ok([_row(1)], **total))
                lines = self.call(self.tool(), what="sold").splitlines()
                self.assertEqual(lines[-1], said)
                self.assertEqual(self.pages(), [("0", "2"), ("1", "2")])

    def test_past_the_end(self):
        """An empty list's page 0 is out of range to ArenaNet; so is a page
        after the list shrank. Neither is a refusal."""
        self.assertTrue(issubclass(gw2_client.PageOutOfRange, gw2_client.Refused))
        out = httpx.Response(400, json={"text": "page out of range. Use page values 0 - -1."})
        with self.assertNoLogs("gw2_client", "WARNING"):
            self.assertEqual(self.trade("sold", out), "Nothing sold on the trading post in the last 90 days.")
        self.assertEqual(self.trade("buying", out), "You have no buy orders open.")
        total = {"X-Result-Total": "5"}
        self.answer(_PATHS["sold"], _ok([_row(5), _row(4)], **total), out)
        said = self.call(self.tool(), what="sold")
        self.assertIn("2 sales, 2 items", said)
        self.assertNotIn("read no further", said)
        # Any other 400 is still a refusal.
        with self.assertRaises(gw2_client.Refused):
            self.trade("sold", httpx.Response(400, json={"text": "something else"}))

    def test_a_row_seen_twice_counts_once(self):
        """A sale between two pages moves every row down one: the last of
        one page comes again at the top of the next."""
        self.save(permissions=_TP)
        total = {"X-Result-Total": "4"}
        rows = [{**_row(5 - n), "id": 10 - n} for n in range(4)]
        self.answer(_PATHS["sold"], _ok(rows[:2], **total), _ok(rows[1:3], **total))
        self.assertIn("3 sales, 3 items", self.call(self.tool(), what="sold"))
        # Rows with no id can't be told apart, so each counts.
        self.answer(_PATHS["sold"], _ok([_row(5), _row(5)], **total), _ok([_row(5), _row(4)], **total))
        self.assertIn("4 sales, 4 items", self.call(self.tool(), what="sold"))

    def test_an_older_row_in_a_page_is_passed_over(self):
        """Only a page that ends older than the days asked is the last."""
        self.save(permissions=_TP)
        total = {"X-Result-Total": "6"}
        self.answer(_PATHS["sold"], _ok([_row(5), _row(4, day=1)], **total), _ok([_row(3), _row(2, day=1)], **total))
        self.assertIn("1 sale, 1 item", self.call(self.tool(), what="sold", days=7))
        self.requests.clear()
        self.answer(_PATHS["sold"], _ok([_row(5, day=1), _row(4)], **total), _ok([_row(3), _row(2, day=1)], **total))
        said = self.call(self.tool(), what="sold", days=7)
        self.assertIn("2 sales, 2 items", said)
        self.assertEqual(self.pages(), [("0", "2"), ("1", "2")])

    def test_days_stop_at_the_first_older(self):
        self.save(permissions=_TP)
        total = {"X-Result-Total": "6"}
        self.answer(_PATHS["sold"], _ok([_row(5), _row(4, day=1)], **total), _ok([_row(3), _row(2)], **total))
        said = self.call(self.tool(), what="sold", days=7)
        self.assertEqual(self.pages(), [("0", "2")])
        self.assertIn("1 sale, 1 item", said)
        self.assertNotIn("read no further", said)


class TestTheDeliveryBox(TradingPostCase):

    def deliver(self, answer):
        self.save(permissions=_TP)
        self.answer("/v2/commerce/delivery", answer)
        return self.call(self.tool(), what="delivery")

    def test_what_waits(self):
        said = self.deliver(_ok({"coins": 123456, "items": [{"id": 19721, "count": 2}, {"id": 24295, "count": 1},
                                                             {"id": 19721, "count": 3}, {"id": 0, "count": 1},
                                                             {"id": 5, "count": True}, "junk"]}))
        self.assertEqual(said, "Waiting in your trading post's delivery box: 12 gold, 34 silver, 56 copper and 6 "
                               "items: Glob of Ectoplasm ×5; Vial of Powerful Blood.")

    def test_coin_or_items_alone(self):
        self.assertEqual(self.deliver(_ok({"coins": 500, "items": []})),
                         "Waiting in your trading post's delivery box: 5 silver.")
        self.assertEqual(self.deliver(_ok({"coins": 0, "items": [{"id": 24295, "count": 1}]})),
                         "Waiting in your trading post's delivery box: 1 item: Vial of Powerful Blood.")

    def test_nothing(self):
        for answer in (_ok({"coins": 0, "items": []}), _ok({}), _ok([]), _ok({"coins": -4, "items": "x"})):
            with self.subTest(answer=answer.content):
                self.assertEqual(self.deliver(answer), "Nothing waits in your trading post's delivery box.")

    def test_more_than_are_named(self):
        said = self.deliver(_ok({"coins": 0, "items": [{"id": 100 + n, "count": 1} for n in range(25)]}))
        self.assertTrue(said.startswith("Waiting in your trading post's delivery box: 25 items: "), said)
        self.assertTrue(said.endswith("; and 5 more."), said)


class TestTheGate(TradingPostCase):

    def test_offered_to_every_key_on_a_private_turn(self):
        for permissions in (("account",), _ALL, _TP):
            with self.subTest(permissions=permissions):
                made = gw2_tools.make_gw2_tools("discord-1", permissions, private=True)
                self.assertEqual(made["gw2_trading_post"][1], gw2_tools.TRADING_POST_LINE)
                for private in ({}, {"private": False}, {"private": 1}):
                    self.assertNotIn("gw2_trading_post", gw2_tools.make_gw2_tools("discord-1", permissions, **private))
        self.save(permissions=_TP)
        self.assertEqual(set(self.tool().args), {"what", "days"})

    def test_a_key_without_tradingpost_sends_nothing(self):
        said = self.trade("buying", ORDERS, permissions=_ALL)
        self.assertEqual(said, "Your key does not have the tradingpost permission. Permissions are fixed when a key "
                               "is made, so this needs a new key.")
        self.assertEqual(self.keys_sent(), [])
        self.assertEqual(self.sent_to(_PATHS["buying"]), [])

    def test_other_words_for_a_part(self):
        self.save(permissions=_TP)
        self.answer(_PATHS["buying"], _ok(ORDERS))
        self.answer(_PATHS["sold"], _ok(PAST))
        self.answer("/v2/commerce/delivery", _ok({}))
        for said, starts in (("Buy Orders", "Your 2 buy orders"), ("BUYING", "Your 2 buy orders"),
                             ("Delivery", "Nothing waits"),
                             ("sales", "Sold on"), ("sell history", "Sold on"),
                             ("delivery box", "Nothing waits"), ("pick-up", "Nothing waits")):
            with self.subTest(said=said):
                self.assertTrue(self.call(self.tool(), what=said).startswith(starts))
        with self.assertRaisesRegex(ValueError, r"'auction' is no part of the trading post I can read\. Give one of "
                                                r"buying, selling, bought, sold, delivery\."):
            gw2_tools.trading_post("discord-1", None, "auction")
        self.assertEqual(gw2_tools._loose_trade(5), 5)

    def test_arenanet_s_refusals(self):
        with self.assertRaises(gw2_client.GW2Error):
            self.trade("sold", httpx.Response(503, json={"text": "busy"}))
        with self.assertRaises(httpx.ReadTimeout):
            self.trade("sold", httpx.ReadTimeout("slow"))


class TestTheCommand(CommandsCase):

    async def run_tp(self, share=False, days=None, what="buying"):
        interaction = _fake_interaction("someone")
        choice = discord.app_commands.Choice(name=what, value=what)
        await self.cog.gw2_tradingpost.callback(self.cog, interaction, what=choice, days=days, share=share)
        return interaction

    async def test_only_ever_to_the_person(self):
        self.key(permissions=_TP)
        calls = []

        def fake(*given, called, **more):
            calls.append((given[1:], called))
            return "Your 2 buy orders."
        with patch.object(gw2_tools, "trading_post", fake):
            alone = await self.run_tp()
            shared = await self.run_tp(share=True, days=7, what="sold")
        self.assertEqual(calls, [((None, "buying", None), "/gw2 tradingpost"),
                                 ((None, "sold", 7), "/gw2 tradingpost")])
        for interaction in (alone, shared):
            interaction.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
            self.assertEqual(self.flags(interaction), [True])
        self.assertEqual(self.said(alone), ["Your 2 buy orders."])
        self.assertEqual(self.said(shared), [f"{gw2_tools.SHOWN_ALONE}\nYour 2 buy orders."])

    async def test_its_options(self):
        params = self.cog.gw2_tradingpost._params
        self.assertEqual([c.value for c in params["what"].choices], ["buying", "selling", "bought", "sold", "delivery"])
        self.assertEqual((params["days"].required, params["days"].min_value, params["days"].max_value),
                         (False, 1, gw2_tools.TRADES_DAYS))
        self.assertIn("`/gw2 tradingpost`", bot_commands._gw2_help(self.cog.gw2)[0])

    async def test_a_key_without_tradingpost(self):
        self.key()
        interaction = await self.run_tp()
        self.assertEqual(self.said(interaction), ["Your key does not have the tradingpost permission. Permissions are "
                                                  "fixed when a key is made, so this needs a new key."])
