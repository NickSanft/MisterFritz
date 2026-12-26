"""gw2_items: the item index and its job (plans/15-guild-wars-2.md, G6).

A fritz.db of each test's own (test_gw2_store.StoreCase), and a small
ArenaNet behind httpx.MockTransport that knows a build, a list of items and
a trading post, and answers ids= the way ArenaNet does: 206 when some are
unknown, 404 when all are.
"""
import ast
import logging
import pathlib
import sqlite3
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx

import fritz_utils
import gw2_client
import gw2_items
import gw2_store

from test_gw2_store import StoreCase  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent


class FakeArenaNet:
    """ArenaNet's item endpoints. `script` answers first, in order: a
    (path, status) to send instead of the real answer."""

    def __init__(self, count=450):
        self.build = 100
        self.items = {i: f"Item {i}" for i in range(1, count + 1)}
        self.listed_extra: list[int] = []      # listed, but no object behind it
        self.tradeable = [i for i in self.items if i % 3 == 0]
        self.requests: list[httpx.Request] = []
        self.script: list[tuple[str, int]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, params = request.url.path, request.url.params
        for n, (scripted_path, status) in enumerate(self.script):
            if scripted_path == path:
                del self.script[n]
                return httpx.Response(status, json={"text": "too many requests" if status == 429 else "busy"})
        if path == "/v2/build":
            return httpx.Response(200, json={"id": self.build})
        if path == "/v2/items" and "ids" not in params:
            return httpx.Response(200, json=sorted(self.items) + self.listed_extra)
        if path == "/v2/items":
            asked = [int(i) for i in params["ids"].split(",")]
            known = [{"id": i, "name": self.items[i], "type": "Trophy"} for i in asked if i in self.items]
            if not known:
                return httpx.Response(404, json={"text": "all ids provided are invalid"})
            return httpx.Response(206 if len(known) < len(asked) else 200, json=known)
        if path == "/v2/commerce/prices" and "ids" not in params:
            return httpx.Response(200, json=self.tradeable)
        return httpx.Response(404, json={"text": "no such endpoint"})

    def asked(self, path, *, with_ids=None) -> int:
        return sum(1 for r in self.requests if r.url.path == path
                   and (with_ids is None or ("ids" in r.url.params) is with_ids))

    def ids_asked(self) -> list[int]:
        return [int(i) for r in self.requests if r.url.path == "/v2/items" and "ids" in r.url.params
                for i in r.url.params["ids"].split(",")]


class ItemsCase(StoreCase):

    def setUp(self):
        super().setUp()
        self.arenanet = FakeArenaNet()
        self.waits: list[float] = []
        client = httpx.Client(base_url=gw2_client.BASE_URL, transport=httpx.MockTransport(self.arenanet),
                              follow_redirects=False)
        self.addCleanup(client.close)
        for target, name, value in (
                (gw2_client, "_CLIENT", client), (gw2_client, "_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                (gw2_client, "_JOB_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                (gw2_client, "_wait", self.waits.append),
                (gw2_items, "_RUNNING", False), (gw2_items, "_FAILED_AT", None), (gw2_items, "_CHECKED_AT", None)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def skipped(self) -> list[int]:
        return [i for (i,) in self.rows("SELECT id FROM gw2_items_skipped ORDER BY id")]

    def held(self) -> dict[int, tuple[str, int]]:
        return {i: (name, tradeable) for i, name, tradeable in self.rows("SELECT id, name, tradeable FROM gw2_items")}

    def rows(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def age(self, seconds):
        """The index as if completed `seconds` ago."""
        when = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
        self.write("UPDATE gw2_items_meta SET completed_at = ? WHERE id = 1", when)

    def fetched(self, ids, seconds):
        """`ids` as if fetched `seconds` ago."""
        for i in ids:
            self.write("UPDATE gw2_items SET fetched_at = ? WHERE id = ?", time.time() - seconds, i)

    def write(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            conn.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def answer_batches(self, when, response):
        """ArenaNet answering `response()` to every items?ids= batch for which
        `when(ids)` holds."""
        original = FakeArenaNet.__call__

        def answering(arenanet, request):
            if request.url.path == "/v2/items" and "ids" in request.url.params:
                if when([int(i) for i in request.url.params["ids"].split(",")]):
                    arenanet.requests.append(request)
                    return response()
            return original(arenanet, request)

        patcher = patch.object(FakeArenaNet, "__call__", answering)
        patcher.start()
        self.addCleanup(patcher.stop)
        return patcher

    def join_the_job(self):
        for thread in threading.enumerate():
            if thread.name == "gw2-items":
                thread.join(10)


class TestTheJob(ItemsCase):

    def test_the_first_run_keeps_every_item(self):
        done = gw2_items.refresh()
        self.assertEqual(done, gw2_items.Refreshed(listed=True, added=450, removed=0, tradeable=150, held=450))
        held = self.held()
        self.assertEqual(len(held), 450)
        self.assertEqual(held[3], ("Item 3", 1))
        self.assertEqual(held[4], ("Item 4", 0))
        # The list once, then only what it lacks, MAX_IDS at a time.
        self.assertEqual(self.arenanet.asked("/v2/items", with_ids=False), 1)
        self.assertEqual(self.arenanet.asked("/v2/items", with_ids=True), 3)
        self.assertEqual(sorted(self.arenanet.ids_asked()), list(range(1, 451)))
        self.assertEqual(self.arenanet.asked("/v2/commerce/prices"), 1)
        self.assertTrue(gw2_items.ready())
        self.assertEqual(self.rows("SELECT build FROM gw2_items_meta"), [(100,)])
        # No key went with any of it.
        self.assertFalse(any("Authorization" in r.headers for r in self.arenanet.requests))

    def test_on_the_same_build_and_within_a_day_only_the_build_is_asked(self):
        gw2_items.refresh()
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh(), gw2_items.Refreshed(listed=False, held=450))
        self.assertEqual([r.url.path for r in self.arenanet.requests[before:]], ["/v2/build"])

    def test_a_new_build_asks_only_for_what_changed(self):
        gw2_items.refresh()
        self.arenanet.build = 101
        for i in (1, 2):
            del self.arenanet.items[i]
        self.arenanet.items.update({1000: "Fresh Item", 1001: "Fresher Item"})
        self.arenanet.items[5] = "Renamed"
        before = len(self.arenanet.requests)
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.removed, done.held), (2, 2, 450))
        asked = [int(i) for r in self.arenanet.requests[before:] if "ids" in r.url.params
                 for i in r.url.params["ids"].split(",")]
        self.assertEqual(asked, [1000, 1001])
        held = self.held()
        self.assertNotIn(1, held)
        self.assertEqual(held[1000][0], "Fresh Item")
        # Only new ids are asked for: a renamed one keeps its old name until
        # its own is NAMES_AFTER_S old.
        self.assertEqual(held[5][0], "Item 5")
        self.assertEqual(self.rows("SELECT build FROM gw2_items_meta"), [(101,)])

    def test_a_day_old_index_is_listed_again_whatever_the_build(self):
        gw2_items.refresh()
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        self.arenanet.items[2000] = "Patch Day Item"
        self.assertEqual(gw2_items.refresh().added, 1)
        self.age(gw2_items.REFRESH_AFTER_S - 60)
        self.assertFalse(gw2_items.refresh().listed)

    def test_without_a_build_id_it_lists_every_time(self):
        gw2_items.refresh()
        original = FakeArenaNet.__call__
        for status, body in ((404, {"text": "no"}), (200, {"id": "100"}), (200, {"id": True}), (200, [100])):
            with self.subTest(body=body):
                def build_says(arenanet, request, _status=status, _body=body):
                    if request.url.path == "/v2/build":
                        arenanet.requests.append(request)
                        return httpx.Response(_status, json=_body)
                    return original(arenanet, request)

                with patch.object(FakeArenaNet, "__call__", build_says):
                    self.assertTrue(gw2_items.refresh().listed)
                self.assertEqual(self.rows("SELECT build FROM gw2_items_meta"), [(None,)])

    def test_ids_arenanet_lists_but_cannot_give_are_left_out_and_asked_again(self):
        self.arenanet.listed_extra = [5000, 5001]
        done = gw2_items.refresh()
        self.assertEqual(done.added, 450)
        self.assertTrue(gw2_items.ready())
        self.assertNotIn(5000, self.held())
        # A batch of them alone is a 404: asked for once more, and left out too.
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh().added, 0)
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[before:]
                          if r.url.path == "/v2/items" and "ids" in r.url.params], ["5000,5001"] * 2)

    def test_a_busy_answer_is_tried_again_once(self):
        self.arenanet.script = [("/v2/commerce/prices", 429)]
        gw2_items.refresh()
        self.assertEqual(self.waits, [gw2_client.RETRY_AFTER_S])
        self.assertEqual(self.arenanet.asked("/v2/commerce/prices"), 2)
        self.assertEqual(self.held()[3][1], 1)

    def test_one_slow_answer_is_asked_again_and_the_run_goes_on(self):
        slow = []

        def first_time(ids):
            if 250 in ids and not slow:
                slow.append(ids)
                return True
            return False

        def time_out():
            raise httpx.ReadTimeout("slow")

        self.answer_batches(first_time, time_out)
        with self.assertLogs("gw2_client", "INFO") as logged:
            done = gw2_items.refresh()
        self.assertEqual((done.added, done.skipped, done.held), (450, 0, 450))
        self.assertTrue(gw2_items.ready())
        self.assertEqual(self.arenanet.ids_asked().count(250), 2)    # slow, then its batch again whole
        self.assertEqual(self.waits, [gw2_client.SLOW_WAIT_S])
        self.assertEqual(logged.output, ["INFO:gw2_client:gw2: /v2/items gave no answer (ReadTimeout); asking again"])

    def test_a_run_that_stops_part_way_keeps_what_it_wrote_and_the_next_asks_the_rest(self):
        # The network drops on the second batch, each time it is asked for.
        batches = []

        def dropped(ids):
            batches.append(ids)
            return ids == batches[min(1, len(batches) - 1)] and len(batches) > 1

        def drop():
            raise httpx.ConnectError("dropped")

        patcher = self.answer_batches(dropped, drop)
        with self.assertRaises(httpx.ConnectError):
            gw2_items.refresh()
        patcher.stop()
        self.assertEqual(batches[1:], [batches[1]] * (gw2_client.SLOW_TRIES + 1))     # asked again, then stopped
        self.assertEqual(len(self.held()), 200)
        self.assertFalse(gw2_items.ready())
        before = len(self.arenanet.requests)
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.held), (250, 450))
        asked = [int(i) for r in self.arenanet.requests[before:] if "ids" in r.url.params
                 for i in r.url.params["ids"].split(",")]
        self.assertEqual(asked, list(range(201, 451)))
        self.assertTrue(gw2_items.ready())

    def test_a_batch_arenanet_cannot_give_is_halved_down_to_the_item_behind_it(self):
        patcher = self.answer_batches(lambda ids: 250 in ids, lambda: httpx.Response(500, json={"text": "oops"}))
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.skipped, done.held), (449, 1, 449))
        self.assertNotIn(250, self.held())
        self.assertTrue(gw2_items.ready())
        failed = [r for r in self.arenanet.requests if r.url.path == "/v2/items" and "ids" in r.url.params
                  and "250" in r.url.params["ids"].split(",")]
        # 200, 100, 50, 25, 13, 7, 4, 2, then 250 alone; and alone once more
        # at the end of the run, then an item ArenaNet gave: it gives that.
        self.assertEqual([len(r.url.params["ids"].split(",")) for r in failed],
                         [200, 100, 50, 25, 13, 7, 4, 2, 1, 1])
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[-3:-1]], ["250", "1"])
        # Every other item once, each failed batch's, and the witness.
        self.assertEqual(sorted(self.arenanet.ids_asked()), sorted([i for i in range(1, 451) if i != 250] + [
            i for r in failed for i in map(int, r.url.params["ids"].split(","))] + [1]))
        self.assertEqual(self.skipped(), [250])
        # Remembered: at the next listing, asked for alone, and not in a batch.
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh().skipped, 1)
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[before:]
                          if r.url.path == "/v2/items" and "ids" in r.url.params], ["250", "1"])
        # And kept once ArenaNet gives it.
        patcher.stop()
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.skipped, done.held), (1, 0, 450))
        self.assertEqual(self.skipped(), [])

    def test_a_remembered_item_no_longer_listed_is_forgotten(self):
        self.answer_batches(lambda ids: 250 in ids, lambda: httpx.Response(500, json={"text": "oops"}))
        gw2_items.refresh()
        self.assertEqual(self.skipped(), [250])
        del self.arenanet.items[250]
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh().skipped, 0)
        self.assertFalse([r for r in self.arenanet.requests[before:] if "ids" in r.url.params])
        self.assertEqual(self.skipped(), [])

    def test_an_item_a_passing_outage_caught_is_kept_in_the_same_run(self):
        # The first nine batches fail, down to item 1 alone; then ArenaNet is back.
        count = []
        self.answer_batches(lambda ids: len(count) < 9 and not count.append(1),
                            lambda: httpx.Response(500, json={"text": "oops"}))
        done = gw2_items.refresh()
        self.assertEqual(len(count), 9)
        self.assertEqual((done.added, done.skipped, done.held), (450, 0, 450))
        self.assertEqual(self.skipped(), [])

    def test_many_items_arenanet_cannot_give_still_let_the_index_complete(self):
        bad = set(range(20, 451, 37))
        self.assertEqual(len(bad), 12)
        self.answer_batches(lambda ids: bool(bad & set(ids)), lambda: httpx.Response(500, json={"text": "oops"}))
        runs, remembered = 0, []
        while not gw2_items.ready():
            runs += 1
            self.assertLessEqual(runs, 8)
            try:
                gw2_items.refresh()
            except gw2_client.Unavailable:
                pass
            remembered.append(len(self.skipped()))
        # Each run that stopped remembered more of them.
        self.assertEqual(remembered, sorted(remembered))
        self.assertEqual(len(set(remembered[:-1])), len(remembered) - 1)
        self.assertEqual(self.skipped(), sorted(bad))
        self.assertEqual(len(self.held()), 438)
        # A listing after that asks for each alone, each followed by an item
        # ArenaNet gave, and nothing more.
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh().skipped, 12)
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[before:]
                          if r.url.path == "/v2/items" and "ids" in r.url.params],
                         [asked for i in sorted(bad) for asked in (str(i), "1")])

    def test_the_items_down_through_the_last_pass_stop_the_run(self):
        gw2_items.refresh()
        self.arenanet.build = 101
        fresh = list(range(1001, 1013))
        self.arenanet.items.update({i: f"Fresh {i}" for i in fresh})
        patcher = self.answer_batches(lambda ids: True, lambda: httpx.Response(500, json={"text": "down"}))
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        # Twelve halve within FAILED_MAX; then neither they nor any witness is given.
        self.assertEqual(self.rows("SELECT build FROM gw2_items_meta"), [(100,)])
        self.assertEqual(self.skipped(), fresh)
        self.assertEqual(self.arenanet.asked("/v2/commerce/prices"), 1)
        patcher.stop()
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.skipped, done.held), (12, 0, 462))
        self.assertEqual(self.skipped(), [])
        self.assertEqual(self.rows("SELECT build FROM gw2_items_meta"), [(101,)])

    def test_a_witness_arenanet_no_longer_gives_is_not_an_outage(self):
        gw2_items.refresh()
        # Item 1's renewal fails, and so does item 2, the first witness.
        self.answer_batches(lambda ids: 1 in ids or 2 in ids, lambda: httpx.Response(500, json={"text": "oops"}))
        self.fetched([1], gw2_items.NAMES_AFTER_S + 60)
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        done = gw2_items.refresh()
        self.assertEqual((done.renewed, done.skipped), (0, 1))
        # Item 1 in its batch, alone; then witnesses, but never item 1 itself.
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[before:]
                          if r.url.path == "/v2/items" and "ids" in r.url.params], ["1", "1", "2", "3"])
        self.assertEqual(self.skipped(), [1])
        # A held item ArenaNet will not give keeps its last name meanwhile.
        self.assertEqual(self.held()[1][0], "Item 1")
        self.assertTrue(gw2_items.ready())

    def test_no_witness_given_is_an_outage(self):
        gw2_items.refresh()
        self.answer_batches(lambda ids: ids[0] <= gw2_items.WITNESSES + 1,
                            lambda: httpx.Response(500, json={"text": "oops"}))
        self.fetched([1], gw2_items.NAMES_AFTER_S + 60)
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertEqual(self.skipped(), [1])

    def test_with_no_item_to_tell_an_outage_by_the_run_stops(self):
        self.arenanet = FakeArenaNet(count=3)
        client = httpx.Client(base_url=gw2_client.BASE_URL, transport=httpx.MockTransport(self.arenanet))
        self.addCleanup(client.close)
        swapped = patch.object(gw2_client, "_CLIENT", client)
        swapped.start()
        self.addCleanup(swapped.stop)
        patcher = self.answer_batches(lambda ids: True, lambda: httpx.Response(500, json={"text": "down"}))
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertEqual(self.skipped(), [1, 2, 3])
        self.assertFalse(gw2_items.ready())
        patcher.stop()
        self.assertEqual(gw2_items.refresh().held, 3)
        self.assertTrue(gw2_items.ready())

    def test_a_network_drop_in_the_last_pass_still_remembers(self):
        singles = []

        def fail(ids):
            if 250 not in ids:
                return False
            if len(ids) == 1:
                singles.append(1)
            return True

        def answer():
            if len(singles) >= 2:
                raise httpx.ConnectError("dropped")
            return httpx.Response(500, json={"text": "oops"})

        self.answer_batches(fail, answer)
        with self.assertRaises(httpx.ConnectError):
            gw2_items.refresh()
        self.assertEqual(self.skipped(), [250])
        self.assertFalse(gw2_items.ready())

    def test_what_is_skipped_is_in_the_log(self):
        self.answer_batches(lambda ids: 250 in ids, lambda: httpx.Response(500, json={"text": "oops"}))
        with self.assertLogs("gw2_items", "INFO") as logged:
            gw2_items._run()
        self.assertEqual(logged.output[-1], "WARNING:gw2_items:gw2 items: ArenaNet would not give 1 items, "
                                            "even alone; asked again at the next listing")
        self.assertIsNone(gw2_items._FAILED_AT)

    def test_arenanet_down_stops_the_run(self):
        patcher = self.answer_batches(lambda ids: True, lambda: httpx.Response(500, json={"text": "down"}))
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertEqual(self.arenanet.asked("/v2/items", with_ids=True), gw2_items.FAILED_MAX + 1)
        self.assertEqual(self.arenanet.asked("/v2/commerce/prices"), 0)
        self.assertFalse(gw2_items.ready())
        # The items it got down to are remembered; once ArenaNet is back, each
        # is asked for alone, kept, and forgotten.
        self.assertEqual(self.skipped(), list(range(1, 11)))
        patcher.stop()
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.skipped, done.held), (450, 0, 450))
        self.assertEqual(self.skipped(), [])

    def test_an_endpoint_turned_off_is_not_halved(self):
        self.answer_batches(lambda ids: True, lambda: httpx.Response(503, json={"text": "API not active"}))
        with self.assertRaises(gw2_client.Disabled):
            gw2_items.refresh()
        self.assertEqual(self.arenanet.asked("/v2/items", with_ids=True), 1)

    def test_a_week_old_name_is_fetched_again_at_a_listing(self):
        gw2_items.refresh()
        self.arenanet.items[5] = "Renamed"
        self.fetched(range(1, 11), gw2_items.NAMES_AFTER_S + 60)
        self.fetched([11], gw2_items.NAMES_AFTER_S - 60)
        # Not before a listing.
        self.assertFalse(gw2_items.refresh().listed)
        self.assertEqual(self.held()[5][0], "Item 5")
        del self.arenanet.items[10]
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        done = gw2_items.refresh()
        self.assertEqual((done.added, done.renewed, done.removed, done.held), (0, 9, 1, 449))
        asked = [int(i) for r in self.arenanet.requests[before:] if "ids" in r.url.params
                 for i in r.url.params["ids"].split(",")]
        self.assertEqual(asked, list(range(1, 10)))
        self.assertEqual(self.held()[5][0], "Renamed")
        self.assertEqual(self.rows("SELECT folded FROM gw2_items WHERE id = 5"), [("renamed",)])
        # Now fresh: the next listing asks for none of them.
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.refresh().renewed, 0)
        self.assertFalse([r for r in self.arenanet.requests[before:] if "ids" in r.url.params])

    def test_an_empty_list_is_an_answer_gone_wrong(self):
        self.arenanet.items = {}
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertFalse(gw2_items.ready())

    def test_an_empty_trading_post_keeps_the_flags(self):
        gw2_items.refresh()
        self.arenanet.tradeable = []
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        done = gw2_items.refresh()
        self.assertEqual(done.tradeable, 0)
        self.assertEqual(self.held()[3][1], 1)
        # And a full one sets them again, both ways.
        self.arenanet.tradeable = [4]
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        gw2_items.refresh()
        self.assertEqual((self.held()[3][1], self.held()[4][1]), (0, 1))

    def test_names_are_tidied_and_junk_left_out(self):
        self.arenanet.items = {1: "  Twin\n Name ", 2: "x" * 300, 3: "", 4: "Fine"}
        original = FakeArenaNet.__call__

        def junk(arenanet, request):
            if request.url.path == "/v2/items" and "ids" in request.url.params:
                arenanet.requests.append(request)
                return httpx.Response(200, json=[{"id": 1, "name": "  Twin\n Name "}, {"id": 2, "name": "x" * 300},
                                                 {"id": 3, "name": ""}, {"id": True, "name": "Bool"},
                                                 {"id": "4", "name": "Text id"}, {"name": "No id"},
                                                 {"id": 6}, "junk", {"id": 4, "name": "Fine"}])
            return original(arenanet, request)

        with patch.object(FakeArenaNet, "__call__", junk):
            gw2_items.refresh()
        held = self.held()
        self.assertEqual(sorted(held), [1, 2, 4])
        self.assertEqual(held[1][0], "Twin Name")
        self.assertEqual(held[2][0], "x" * gw2_items.NAME_MAX)
        self.assertEqual(self.rows("SELECT folded FROM gw2_items WHERE id = 1"), [("twin name",)])

    def test_the_lists_only_whole_numbers(self):
        self.assertEqual(gw2_items._whole_ids([1, "2", True, 3.0, None, 4]), [1, 4])
        self.assertEqual(gw2_items._whole_ids({"ids": [1]}), [])


class TestStartingIt(ItemsCase):

    def test_not_while_gw2_is_off(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            self.assertFalse(gw2_items.start())
            self.assertFalse(gw2_items.kick())
        self.assertEqual(self.arenanet.requests, [])
        self.assertEqual(self.tables(), set())

    def test_at_the_start_only_when_somebody_has_a_usable_key(self):
        self.assertTrue(gw2_items.start())
        self.join_the_job()
        self.assertEqual(self.arenanet.requests, [])
        self.assertFalse(gw2_items._RUNNING)
        self.assertNotIn("gw2_items", self.tables())
        self.save()
        self.assertTrue(gw2_items.start())
        self.join_the_job()
        self.assertTrue(gw2_items.ready())
        self.assertFalse(gw2_items._RUNNING)

    def test_a_store_it_cannot_read_starts_nothing(self):
        with patch.object(gw2_store, "any_usable", side_effect=RuntimeError("no secret")), \
                self.assertLogs("gw2_items", "WARNING") as logged:
            gw2_items.start()
            self.join_the_job()
        self.assertIn("(RuntimeError)", logged.output[0])
        self.assertNotIn("no secret", logged.output[0])
        self.assertFalse(gw2_items._RUNNING)
        self.assertEqual(self.arenanet.requests, [])

    def test_one_run_at_a_time(self):
        gw2_items._RUNNING = True
        self.assertFalse(gw2_items.start())
        self.assertFalse(gw2_items.kick())
        self.assertEqual(self.arenanet.requests, [])

    def test_kicked_while_incomplete_or_a_day_old(self):
        self.assertTrue(gw2_items.kick())
        self.join_the_job()
        self.assertTrue(gw2_items.ready())
        self.assertFalse(gw2_items.kick())
        self.age(gw2_items.REFRESH_AFTER_S + 60)
        self.assertTrue(gw2_items.kick())
        self.join_the_job()
        self.assertFalse(gw2_items.kick())

    def test_kicked_to_ask_the_build_once_an_hour(self):
        self.assertTrue(gw2_items.kick())
        self.join_the_job()
        self.assertIsNotNone(gw2_items._CHECKED_AT)
        # Whole seconds, so that the hour is exactly an hour.
        checked = gw2_items._CHECKED_AT = 1000.0
        with patch.object(gw2_items.time, "monotonic", return_value=checked + gw2_items.BUILD_CHECK_S - 1):
            self.assertFalse(gw2_items.kick())
        before = len(self.arenanet.requests)
        with patch.object(gw2_items.time, "monotonic", return_value=checked + gw2_items.BUILD_CHECK_S):
            self.assertTrue(gw2_items.kick())
            self.join_the_job()
        # The same build: that one request.
        self.assertEqual([r.url.path for r in self.arenanet.requests[before:]], ["/v2/build"])
        self.assertEqual(gw2_items._CHECKED_AT, checked + gw2_items.BUILD_CHECK_S)
        # A new one: the lists, found within the hour.
        self.arenanet.build = 101
        self.arenanet.items[3000] = "Patch Day Item"
        with patch.object(gw2_items.time, "monotonic", return_value=checked + 2 * gw2_items.BUILD_CHECK_S):
            self.assertTrue(gw2_items.kick())
            self.join_the_job()
        self.assertIn(3000, self.held())

    def test_a_brain_that_started_without_a_key_is_kicked_by_the_first_tool(self):
        gw2_items.start()
        self.join_the_job()
        self.assertIsNone(gw2_items._CHECKED_AT)
        self.assertTrue(gw2_items.kick())
        self.join_the_job()
        self.assertTrue(gw2_items.ready())

    def test_a_failed_run_is_logged_by_its_type_and_waited_on(self):
        self.arenanet.script = [("/v2/items", 503), ("/v2/items", 503)]
        with self.assertLogs("gw2_items", "WARNING") as logged:
            self.assertTrue(gw2_items.kick())
            self.join_the_job()
        self.assertEqual(len(logged.output), 1)
        self.assertIn("the index job stopped (Unavailable)", logged.output[0])
        self.assertNotIn("api.guildwars2.com", logged.output[0])
        self.assertFalse(gw2_items._RUNNING)
        self.assertFalse(gw2_items.kick())
        # Whole seconds, so that the wait is exactly RETRY_AFTER_S.
        gw2_items._FAILED_AT = 1000.0
        with patch.object(gw2_items.time, "monotonic", return_value=1000.0 + gw2_items.RETRY_AFTER_S - 1):
            self.assertFalse(gw2_items.kick())
        with patch.object(gw2_items.time, "monotonic", return_value=1000.0 + gw2_items.RETRY_AFTER_S):
            self.assertTrue(gw2_items.kick())
            self.join_the_job()
        self.assertTrue(gw2_items.ready())
        self.assertIsNone(gw2_items._FAILED_AT)

    def test_a_run_that_lists_says_so_in_the_log(self):
        with self.assertLogs("gw2_items", "INFO") as logged:
            gw2_items._run()
        self.assertEqual(logged.output, ["INFO:gw2_items:gw2 items: the index holds 450 items (450 new, 0 renewed, "
                                         "0 gone, 150 tradeable)"])
        with self.assertNoLogs("gw2_items", "INFO"):
            gw2_items._run()

    def test_every_brain_starts_it_after_google_and_registering_never_does(self):
        for name in ("main_discord.py", "main_telegram.py", "main_local.py"):
            source = (REPO / name).read_text(encoding="utf-8")
            google = source.index("google_mcp.start()")
            self.assertIn("gw2_items.start()", source[google:google + 400], name)
        # Registering is gw2_store.register, from Discord's form or the host
        # command, which lives for seconds: it never reaches the job.
        tree = ast.parse((REPO / "gw2_store.py").read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertNotIn("gw2_items", imported)
        self.assertNotIn("gw2_items.start", (REPO / "bot_commands.py").read_text(encoding="utf-8"))


class TestSearching(ItemsCase):

    def setUp(self):
        super().setUp()
        self.arenanet.items = {
            1: "Mystic Coin", 2: "Mystic Coin Bag", 3: "Pile of Mystic Coins", 4: "Mystic Clover",
            5: "Gift of Battle", 6: "Gift of Battle", 7: "Bifröst", 8: "100% Pure", 9: "Snow_Flake",
            10: "Mjölnir's Shard", 11: "Glob of Ectoplasm", 12: "Ectoplasm", 13: "Ectoplasm Jar",
            14: "Shards Box", 15: "Shard Jar", 16: "Odd\\Name", 17: "Shard of Shards", 18: "Box of Shards"}
        self.arenanet.tradeable = [2, 6, 11, 15, 18]
        gw2_items.refresh()

    def found(self, name, **kw):
        return [item.id for item in gw2_items.search(name, **kw)]

    def test_exact_then_the_start_then_anywhere_tradeable_first_then_the_shortest(self):
        self.assertEqual(self.found("mystic coin"), [1, 2, 3])
        self.assertEqual(self.found("Mystic"), [2, 1, 4, 3])
        # Tradeable first among equals, and so within each form's own best.
        self.assertEqual(self.found("gift of battle"), [6, 5])
        self.assertEqual(self.found("gift of battle", limit=1), [6])
        # The start of a name before anywhere in one, tradeable or not.
        self.assertEqual(self.found("ectoplasm"), [12, 13, 11])
        self.assertEqual(gw2_items.search("ectoplasm")[2], gw2_items.Item(11, "Glob of Ectoplasm", True))

    def test_case_accents_and_spaces_aside(self):
        self.assertEqual(self.found("BIFROST"), [7])
        self.assertEqual(self.found("  mjolnir\u2019s   shard "), [10])

    def test_in_the_singular_too(self):
        # The coin itself, though a pile's name holds the plural.
        self.assertEqual(self.found("mystic coins"), [1, 2, 3])
        self.assertEqual(self.found("gifts of battle"), [6, 5])
        self.assertEqual(self.found("mystic clovers"), [4])

    def test_as_asked_before_the_singular(self):
        # Shard of Shards is found anywhere as asked, and by its start in the
        # singular: the better of the two is its place, before Box of Shards.
        self.assertEqual(self.found("shards"), [14, 15, 17, 18, 10])
        self.assertEqual(self.found("shard"), [15, 14, 17, 18, 10])
        self.assertEqual(gw2_items._singular("shards"), ["shards", "shard"])
        self.assertEqual(gw2_items._singular("gifts of battle"), ["gifts of battle", "gift of battle"])
        self.assertEqual(gw2_items._singular("bags of boots"), ["bags of boots", "bags of boot", "bag of boot"])
        self.assertEqual(gw2_items._singular("gas"), ["gas"])

    def test_the_best_of_every_form_however_many_each_finds(self):
        with patch.object(gw2_items, "FOUND_MAX", 2):
            self.assertEqual(self.found("mystic coins"), [1, 2])
            self.assertEqual(self.found("shards"), [14, 15])

    def test_wildcards_are_letters(self):
        self.assertEqual(self.found("100%"), [8])
        self.assertEqual(self.found("%"), [8])
        self.assertEqual(self.found("_"), [9])
        self.assertEqual(self.found("w_f"), [9])
        self.assertEqual(self.found("\\"), [16])
        self.assertEqual(gw2_items.search("odd\\name"), [gw2_items.Item(16, "Odd\\Name", False)])

    def test_at_most_found_max(self):
        self.assertEqual(len(self.found("i")), 8)
        with patch.object(gw2_items, "FOUND_MAX", 3):
            self.assertEqual(len(self.found("i", limit=50)), 4)     # one past, to tell "more match"
            self.assertEqual(len(self.found("i")), 3)
        self.assertEqual(len(self.found("i", limit=2)), 2)
        self.assertEqual(len(self.found("i", limit=0)), 1)
        self.assertEqual(gw2_items.FOUND_MAX, 10)

    def test_by_its_words_where_the_name_finds_nothing(self):
        self.arenanet.items.update({
            30: "Superior Rune of the Scholar", 31: "Minor Rune of the Scholar", 32: "Zojja's Claymore",
            33: "+9 Agony Infusion", 34: "+10 Agony Infusion", 35: "Jug of Omnomberry Juice",
            36: "Bloodstone-Warped Hide", 37: "Scholarly Tome", 38: "Superior Rune of Strength"})
        self.arenanet.tradeable += [30, 31, 33, 34]
        self.arenanet.build += 1
        gw2_items.refresh()
        for asked, found in (("scholar rune", [31, 30]), ("Superior Runes of Scholar", [30]),
                             ("superior scholar rune", [30]), ("rune, scholar?", [31, 30]),
                             ("zojjas claymore", [32]), ("claymore of zojja", [32]),
                             ("agony infusion +9", [33]), ("omnomberries juice", [35]),
                             ("bloodstone warped hide", [36]), ("coins mystic pile", [3]),
                             # Each word begins one of the name's, and all of them are there.
                             ("loymore zojjas", []), ("scholar unicorn", []), ("pure 100%", [8]), ("snow%flake x", [])):
            with self.subTest(asked=asked):
                self.assertEqual(self.found(asked), found)
        # Named so but for the marks: first, tradeable or not.
        self.arenanet.items[39] = "Bloodstone Warped Hide Box"
        self.arenanet.tradeable.append(39)
        self.arenanet.build += 1
        gw2_items.refresh()
        self.assertEqual(self.found("bloodstone warped hides", limit=1), [39])     # by its start, as before
        self.assertEqual(self.found("warped-bloodstone hide"), [39, 36])
        self.assertEqual(self.found("zojjas-claymore"), [32])

    def test_the_same_words_in_a_list_and_in_the_index(self):
        for asked, name, held in (("scholar rune", "Superior Rune of the Scholar", True), ("the", "The Bifrost", True),
                                  ("of", "Gift of Battle", True), ("", "Anything", False), ("...", "Anything", False),
                                  ("berries", "Omnom Berry", True), ("rose", "Primrose", False),
                                  ("skirmish tickets", "WvW Skirmish Claim Ticket", True)):
            with self.subTest(asked=asked, name=name):
                self.assertIs(gw2_items.holds_words(asked, name), held)

    def test_nothing_asked_finds_nothing(self):
        for asked in ("", "   ", None, 5, "...", "?!"):
            self.assertEqual(gw2_items.search(asked), [], asked)
        self.assertEqual(self.found("unicorn"), [])


class TestWithoutAnIndex(ItemsCase):

    def test_searching_finds_nothing_and_makes_nothing(self):
        self.assertEqual(gw2_items.search("mystic coin"), [])
        self.assertFalse(gw2_items.ready())
        self.assertEqual(self.tables(), set())

    def test_names_are_asked_for_and_not_kept(self):
        self.arenanet.items[7] = "  Seven\n Seas "
        got = gw2_items.names([3, 3, 7, 99999, True, "4"])
        self.assertEqual(got, {3: "Item 3", 7: "Seven Seas"})
        self.assertEqual(self.arenanet.ids_asked(), [3, 7, 99999])
        # On the interactive lane, without a key.
        asked = [r for r in self.arenanet.requests if "ids" in r.url.params]
        self.assertFalse(any("Authorization" in r.headers for r in asked))
        self.assertEqual(self.tables(), set())
        self.assertEqual(gw2_items.names([7, 3]), {3: "Item 3", 7: "Seven Seas"})
        self.assertEqual(self.arenanet.ids_asked(), [3, 7, 99999, 3, 7])
        self.assertEqual(gw2_items.names([]), {})
        self.assertEqual(gw2_items.names([99999]), {})

    def test_names_from_the_index_and_only_the_rest_asked(self):
        gw2_items.refresh()
        self.arenanet.items[7777] = "New Today"
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_items.names([1, 7777]), {1: "Item 1", 7777: "New Today"})
        self.assertEqual([r.url.params.get("ids") for r in self.arenanet.requests[before:]], ["7777"])
        # Only a listing knows whether it trades: kept by the next.
        self.assertNotIn(7777, self.held())

    def test_the_index_s_names_stand_when_the_rest_can_t_be_asked(self):
        gw2_items.refresh()
        for answer in (lambda: httpx.Response(503, json={"text": "busy"}),
                       lambda: httpx.Response(404, json={"error": "not found"})):
            self.answer_batches(lambda ids: True, answer)
            self.assertEqual(gw2_items.names([1, 2, 7777]), {1: "Item 1", 2: "Item 2"})
            with self.assertRaises(gw2_client.Unavailable):
                gw2_items.names([7777])

    def test_names_of_many_from_the_index_asks_nothing(self):
        gw2_items.refresh()
        before = len(self.arenanet.requests)
        got = gw2_items.names(range(1, 451))
        self.assertEqual(len(got), 450)
        self.assertEqual(got[450], "Item 450")
        self.assertEqual(len(self.arenanet.requests), before)


class TestAnyUsable(StoreCase):

    def test_only_an_active_key_under_the_secret_that_loads(self):
        self.assertFalse(gw2_store.any_usable())
        self.assertEqual(self.tables(), set())
        self.save()
        self.assertTrue(gw2_store.any_usable())
        with patch("secret_box.current_id", return_value=None):
            self.assertFalse(gw2_store.any_usable())
        with patch("secret_box.current_id", return_value="another"):
            self.assertFalse(gw2_store.any_usable())
        conn = sqlite3.connect(self.db)
        conn.execute("UPDATE gw2_keys SET status = 'rejected'")
        conn.commit()
        conn.close()
        self.assertFalse(gw2_store.any_usable())


class TestTheSlowerLane(unittest.TestCase):
    """The index's job: at most JOB_RATE a second, and only while the shared
    bucket holds JOB_RESERVE for everyone else."""

    def test_a_reserve_is_waited_past(self):
        clock, slept = [0.0], []

        def sleep(seconds):
            slept.append(seconds)
            clock[0] += seconds

        bucket = gw2_client.TokenBucket(10, 1.0, clock=lambda: clock[0], sleep=sleep)
        for _ in range(5):
            bucket.take()
        bucket.take(reserve=5)        # 5 left: one more than the reserve is needed
        self.assertEqual(slept, [1.0])
        bucket.take(reserve=0)
        self.assertEqual(slept, [1.0])

    def test_the_job_takes_from_both_and_everyone_else_from_one(self):
        taken = []

        class Recording:
            def __init__(self, name):
                self.name = name

            def take(self, reserve=0):
                taken.append((self.name, reserve))

        client = httpx.Client(base_url=gw2_client.BASE_URL,
                              transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[1])))
        with patch.object(gw2_client, "_CLIENT", client), patch.object(gw2_client, "_BUCKET", Recording("shared")), \
                patch.object(gw2_client, "_JOB_BUCKET", Recording("job")):
            gw2_client.get("/v2/items")
            self.assertEqual(taken, [("shared", 0)])
            taken.clear()
            gw2_client.get("/v2/items", background=True)
            self.assertEqual(taken, [("job", 0), ("shared", gw2_client.JOB_RESERVE)])
            taken.clear()
            gw2_client.get_many("/v2/items", [1, 2], background=True)
            self.assertEqual(taken, [("job", 0), ("shared", gw2_client.JOB_RESERVE)])
        client.close()

    def test_the_lane_is_slower_and_leaves_room(self):
        self.assertLess(gw2_client.JOB_RATE, gw2_client.RATE)
        self.assertLess(gw2_client.JOB_RESERVE, gw2_client.BURST)
        self.assertEqual(gw2_client._JOB_BUCKET.rate, gw2_client.JOB_RATE)


if __name__ == "__main__":
    logging.basicConfig()
    unittest.main()


class TestWhatTheFullReviewFoundInTheJob(ItemsCase):

    def test_a_lingering_rate_limit_stops_the_run_and_skips_nothing(self):
        self.answer_batches(lambda ids: True, lambda: httpx.Response(429, json={"text": "too many requests"}))
        with self.assertRaises(gw2_client.Busy):
            gw2_items.refresh()
        self.assertEqual(self.skipped(), [])
        self.assertEqual(self.arenanet.asked("/v2/items", with_ids=True), 2)      # the batch and its one retry
        self.assertEqual(self.rows("SELECT completed_at FROM gw2_items_meta"), [(None,)])

    def test_a_listing_cut_short_removes_nothing(self):
        gw2_items.refresh()
        held = self.held()
        self.arenanet.items = {i: n for i, n in self.arenanet.items.items() if i <= 200}     # 250 of 450 gone
        self.arenanet.build += 1
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertEqual(self.held(), held)
        self.arenanet.items = {i: f"Item {i}" for i in range(1, 301)}                         # 150 gone: real
        self.assertEqual(gw2_items.refresh().removed, 150)

    def test_the_same_long_drop_twice_is_believed(self):
        """ArenaNet really dropping that many must not stop the index for good."""
        gw2_items.refresh()
        self.arenanet.items = {i: n for i, n in self.arenanet.items.items() if i <= 200}
        self.arenanet.build += 1
        with self.assertRaises(gw2_client.Unavailable), self.assertLogs("gw2_items", "WARNING"):
            gw2_items.refresh()
        self.assertEqual(gw2_items.refresh().removed, 250)
        self.assertEqual(len(self.held()), 200)

    def test_what_an_answer_left_out_is_asked_for_once_more(self):
        """All of a batch said to be none of ArenaNet's, at random: without
        it 200 items had no name for a day."""
        said = []

        def first_time(ids):
            if 7 in ids and not said:
                said.append(ids)
                return True
            return False

        self.answer_batches(first_time, lambda: httpx.Response(404, json={"text": "all ids provided are invalid"}))
        self.assertEqual(gw2_items.refresh().held, 450)
        self.assertEqual(self.held()[7][0], "Item 7")

    def test_a_404_at_random_fails_the_batch(self):
        """Asked again by halves, and never as items there are none of."""
        self.answer_batches(lambda ids: 7 in ids and len(ids) > 100,
                            lambda: httpx.Response(404, json={"error": "not found"}))
        self.assertEqual(gw2_items.refresh().held, 450)
        self.assertEqual(self.skipped(), [])

    def test_every_batch_left_out_is_never_a_complete_index(self):
        self.answer_batches(lambda ids: True, lambda: httpx.Response(200, json=[]))
        with self.assertRaises(gw2_client.Unavailable):
            gw2_items.refresh()
        self.assertEqual(self.rows("SELECT completed_at FROM gw2_items_meta"), [(None,)])

    def test_odd_data_stops_the_job_and_it_waits(self):
        odd = UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed")
        with patch.object(gw2_items, "refresh", side_effect=odd), self.assertLogs("gw2_items", "WARNING") as logs:
            gw2_items._run()
        self.assertIsNotNone(gw2_items._FAILED_AT)
        self.assertFalse(gw2_items._RUNNING)
        self.assertIn("UnicodeEncodeError", "\n".join(logs.output))
        self.assertNotIn("ud800", "\n".join(logs.output))

    def test_a_lingering_429_is_busy_and_said_as_any_outage(self):
        self.arenanet.script = [("/v2/build", 429), ("/v2/build", 429)]
        with self.assertRaises(gw2_client.Busy) as caught:
            gw2_client.get("/v2/build")
        self.assertIsInstance(caught.exception, gw2_client.Unavailable)
        self.assertEqual(str(caught.exception), str(gw2_client.Unavailable()))
        self.arenanet.script = [("/v2/build", 503)] * 3
        with self.assertRaises(gw2_client.Unavailable) as caught:
            gw2_client.get("/v2/build")
        self.assertNotIsInstance(caught.exception, gw2_client.Busy)
