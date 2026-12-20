"""gw2_achievements: the achievement index and its job
(plans/21-gw2-achievements.md, A1).

A fritz.db of each test's own (test_gw2_store.StoreCase), and a small
ArenaNet behind httpx.MockTransport that knows a build, a list of
achievements, and the achievement panel's categories and groups, and answers
ids= the way ArenaNet does: 206 when some are unknown, 404 when all are.
"""
import json
import pathlib
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx

import fritz_utils
import gw2_achievements
import gw2_client
import gw2_items
import gw2_store

from test_gw2_store import StoreCase  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
_GROUP_A = "A4ED8379-5B6B-4ECC-B6E1-70C350C902D2"
_GROUP_B = "56A82BB9-6B07-4AB0-89EE-E4A6D68F5C47"


def index_achievements(categories, achievements, *, complete=True):
    """An index written straight into fritz.db: `categories` as ArenaNet
    gives them, and `achievements` kept as the job keeps them."""
    with gw2_items._connect() as conn:
        for statement in gw2_achievements._SCHEMA:
            conn.execute(statement)
        conn.execute("DELETE FROM gw2_achievements")
        conn.execute("DELETE FROM gw2_achievement_categories")
        gw2_achievements._keep(conn, achievements)
        for c in categories:
            conn.execute("INSERT INTO gw2_achievement_categories (id, name, folded, place, group_id, achievements) "
                         "VALUES (?, ?, ?, ?, NULL, ?)",
                         (c["id"], f"Category {c['id']}", f"category {c['id']}", 0,
                          json.dumps(gw2_achievements._listed_ids(c.get("achievements")))))
        conn.execute("UPDATE gw2_achievements_meta SET build = 1, completed_at = ? WHERE id = 1",
                     (datetime.now(timezone.utc).isoformat() if complete else None,))


def _entry(i):
    return {"id": i, "name": f"Achievement {i}", "description": f"Do thing {i}.", "requirement": "Do it.",
            "locked_text": "", "type": "Default", "flags": ["Permanent"], "tiers": [{"count": 1, "points": 5}],
            "bits": [{"type": "Text", "text": "A step."}], "rewards": [{"type": "Item", "id": 9000 + i, "count": 1}],
            "prerequisites": [], "point_cap": 0, "icon": "https://render.guildwars2.com/x.png"}


class FakeArenaNet:
    """ArenaNet's achievement endpoints. `script` answers first, in order: a
    (path, status) to send instead of the real answer. A batch of
    achievements holding one of `failing` is answered 503."""

    def __init__(self, count=450):
        self.build = 100
        self.achievements = {i: _entry(i) for i in range(1, count + 1)}
        self.categories = {
            1: {"id": 1, "name": "Slayer", "order": 20, "achievements": [3, 1, {"id": 2}, 1, True, "4"]},
            2: {"id": 2, "name": "Legendary Weapons", "order": 10,
                "achievements": list(range(10, count + 1)) + [count + 50]},
            3: {"id": 3, "name": "Hidden", "order": 30, "achievements": []},
        }
        self.groups = {_GROUP_A: {"id": _GROUP_A, "name": "General", "order": 1, "categories": [1, 3]},
                       _GROUP_B: {"id": _GROUP_B, "name": "Collections", "order": 2, "categories": [2]}}
        self.failing: set[int] = set()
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
        for endpoint, held, read in (("/v2/achievements", self.achievements, int),
                                     ("/v2/achievements/categories", self.categories, int),
                                     ("/v2/achievements/groups", self.groups, str)):
            if path != endpoint:
                continue
            if "ids" not in params:
                return httpx.Response(200, json=list(held))
            asked = [read(i) for i in params["ids"].split(",")]
            if endpoint == "/v2/achievements" and self.failing & set(asked):
                return httpx.Response(503, json={"text": "busy"})
            known = [held[i] for i in asked if i in held]
            if not known:
                return httpx.Response(404, json={"text": "all ids provided are invalid"})
            return httpx.Response(206 if len(known) < len(asked) else 200, json=known)
        return httpx.Response(404, json={"text": "no such endpoint"})

    def asked(self, path, *, with_ids=None) -> int:
        return sum(1 for r in self.requests if r.url.path == path
                   and (with_ids is None or ("ids" in r.url.params) is with_ids))

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


class AchievementsCase(StoreCase):

    def setUp(self):
        super().setUp()
        self.arenanet = FakeArenaNet()
        client = httpx.Client(base_url=gw2_client.BASE_URL, transport=httpx.MockTransport(self.arenanet),
                              follow_redirects=False)
        self.addCleanup(client.close)
        for target, name, value in (
                (gw2_client, "_CLIENT", client), (gw2_client, "_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                (gw2_client, "_JOB_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                (gw2_client, "_wait", lambda seconds: None), (gw2_items, "_DOUBTED", {}),
                (gw2_achievements, "_RUNNING", False), (gw2_achievements, "_FAILED_AT", None),
                (gw2_achievements, "_CHECKED_AT", None)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def rows(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def write(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            conn.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def held(self) -> set[int]:
        return {i for (i,) in self.rows("SELECT id FROM gw2_achievements")}

    def data(self, i) -> dict:
        return json.loads(self.rows("SELECT data FROM gw2_achievements WHERE id = ?", i)[0][0])

    def categories(self) -> dict[int, tuple]:
        return {i: (name, place, group, json.loads(listed)) for i, name, place, group, listed in self.rows(
            "SELECT id, name, place, group_id, achievements FROM gw2_achievement_categories")}

    def groups(self) -> dict[str, tuple]:
        return {i: (name, place) for i, name, place in self.rows("SELECT id, name, place FROM gw2_achievement_groups")}

    def skipped(self) -> list[int]:
        return [i for (i,) in self.rows("SELECT id FROM gw2_achievements_skipped ORDER BY id")]

    def age(self, seconds):
        """The index as if completed `seconds` ago."""
        when = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
        self.write("UPDATE gw2_achievements_meta SET completed_at = ? WHERE id = 1", when)

    def not_found(self, path, when, times=None):
        """ArenaNet answering 404 to `path`'s ids= batches for which
        `when(ids)` holds (the ids as given, strings): `times` times, or
        always."""
        real = FakeArenaNet.__call__
        left = [times]

        def answering(arenanet, request):
            if request.url.path == path and "ids" in request.url.params and left[0] != 0 \
                    and when(request.url.params["ids"].split(",")):
                arenanet.requests.append(request)
                if left[0] is not None:
                    left[0] -= 1
                return httpx.Response(404, json={"text": "all ids provided are invalid"})
            return real(arenanet, request)

        patcher = patch.object(FakeArenaNet, "__call__", answering)
        patcher.start()
        self.addCleanup(patcher.stop)

    def ids_asked(self, since=0) -> list[int]:
        return sorted(int(i) for r in self.arenanet.requests[since:]
                      if r.url.path == "/v2/achievements" and "ids" in r.url.params
                      for i in r.url.params["ids"].split(","))

    def join_the_job(self):
        for thread in threading.enumerate():
            if thread.name == "gw2-achievements":
                thread.join(10)


class TestTheJob(AchievementsCase):

    def test_a_first_run_keeps_every_achievement_category_and_group(self):
        done = gw2_achievements.refresh()
        self.assertEqual(done, gw2_achievements.Refreshed(listed=True, added=450, held=450, categories=3, groups=2))
        self.assertTrue(gw2_achievements.ready())
        self.assertEqual(self.held(), set(range(1, 451)))
        # Asked MAX_IDS at a time, on the slower lane.
        self.assertEqual(self.arenanet.asked("/v2/achievements", with_ids=True), 3)
        self.assertTrue(all(r.headers.get("Authorization") is None for r in self.arenanet.requests))

    def test_what_is_kept_of_one(self):
        self.arenanet.achievements[7].update(name="  Clean   Sweep ", description="x" * 5000)
        gw2_achievements.refresh()
        data = self.data(7)
        self.assertEqual(set(data), set(gw2_achievements.KEPT))
        self.assertNotIn("icon", data)
        self.assertEqual(data["name"], "Clean Sweep")
        self.assertEqual(len(data["description"]), gw2_achievements.TEXT_MAX)
        self.assertEqual(data["tiers"], [{"count": 1, "points": 5}])
        self.assertEqual(self.rows("SELECT name, folded FROM gw2_achievements WHERE id = 7"),
                         [("Clean Sweep", "clean sweep")])

    def test_one_without_a_name_is_left_out(self):
        self.arenanet.achievements[5]["name"] = "   "
        del self.arenanet.achievements[6]["name"]
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.held), (448, 448))
        self.assertEqual(self.held(), set(range(1, 451)) - {5, 6})

    def test_none_with_a_name_is_never_complete(self):
        for entry in self.arenanet.achievements.values():
            entry["name"] = ""
        with self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertFalse(gw2_achievements.ready())

    def test_categories_and_groups(self):
        gw2_achievements.refresh()
        self.assertEqual(self.categories(), {
            1: ("Slayer", 20, _GROUP_A, [3, 1, 2]),
            2: ("Legendary Weapons", 10, _GROUP_B, [*range(10, 451), 500]),
            3: ("Hidden", 30, _GROUP_A, []),
        })
        self.assertEqual(self.groups(), {_GROUP_A: ("General", 1), _GROUP_B: ("Collections", 2)})

    def test_a_category_in_no_group_has_none(self):
        self.arenanet.groups[_GROUP_A]["categories"] = [1]
        gw2_achievements.refresh()
        self.assertIsNone(self.categories()[3][2])

    def test_current_by_build_and_age_asks_only_the_build(self):
        gw2_achievements.refresh()
        before = len(self.arenanet.requests)
        self.assertEqual(gw2_achievements.refresh(), gw2_achievements.Refreshed(listed=False, held=450))
        self.assertEqual(self.arenanet.paths()[before:], ["/v2/build"])

    def test_without_a_build_it_lists_every_run(self):
        with patch.object(gw2_items, "_build", return_value=None):
            gw2_achievements.refresh()
            self.assertTrue(gw2_achievements.ready())
            self.assertTrue(gw2_achievements.refresh().listed)

    def test_a_day_old_index_lists_again_at_the_same_build(self):
        gw2_achievements.refresh()
        self.age(gw2_achievements.REFRESH_AFTER_S - 60)
        self.assertFalse(gw2_achievements.refresh().listed)
        self.age(gw2_achievements.REFRESH_AFTER_S + 60)
        done = gw2_achievements.refresh()
        self.assertTrue(done.listed)
        # None new, none a week old: the lists alone.
        self.assertEqual((done.added, done.renewed, done.removed), (0, 0, 0))

    def test_a_new_build_finds_the_new_and_drops_the_gone(self):
        gw2_achievements.refresh()
        self.arenanet.build = 101
        self.arenanet.achievements[900] = _entry(900)
        del self.arenanet.achievements[8]
        del self.arenanet.categories[3]
        self.arenanet.groups[_GROUP_A]["categories"] = [1]
        before = len(self.arenanet.requests)
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.renewed, done.removed, done.held, done.categories),
                         (1, 449, 1, 450, 2))
        self.assertEqual(self.held(), (set(range(1, 451)) - {8}) | {900})
        self.assertEqual(set(self.categories()), {1, 2})
        # After a game update, every achievement afresh: a build can change
        # one's steps.
        self.assertEqual(self.ids_asked(before), sorted(self.arenanet.achievements))

    def test_a_day_old_one_is_fetched_again_at_the_daily_listing(self):
        gw2_achievements.refresh()
        self.write("UPDATE gw2_achievements SET fetched_at = ? WHERE id IN (2, 3)",
                   time.time() - gw2_achievements.REFRESH_AFTER_S - 60)
        self.arenanet.achievements[2]["bits"] = [{"type": "Text", "text": "A new step."}]
        self.age(gw2_achievements.REFRESH_AFTER_S + 60)
        before = len(self.arenanet.requests)
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.renewed), (0, 2))
        self.assertEqual(self.ids_asked(before), [2, 3])
        self.assertEqual(self.data(2)["bits"], [{"type": "Text", "text": "A new step."}])

    def test_a_batch_answered_404_at_random_is_asked_again(self):
        self.not_found("/v2/achievements", lambda ids: "1" in ids, times=1)
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.held), (450, 450))
        self.assertTrue(gw2_achievements.ready())
        self.assertEqual(self.ids_asked(), sorted([*range(1, 451), *range(1, 201)]))

    def test_one_never_given_is_missing_but_the_rest_complete(self):
        self.not_found("/v2/achievements", lambda ids: "1" in ids)
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.held), (250, 250))
        self.assertTrue(gw2_achievements.ready())
        self.assertEqual(gw2_achievements.in_categories([1]), ([], False))
        # Asked once more, and not again until the next listing.
        self.assertEqual(self.ids_asked(), sorted([*range(1, 451), *range(1, 201)]))
        self.assertFalse(gw2_achievements.refresh().listed)

    def test_a_failed_batch_is_halved_and_one_never_given_is_skipped(self):
        self.arenanet.failing = {77}
        with self.assertLogs("gw2_achievements", "WARNING") as logged:
            gw2_achievements._run()
        self.assertEqual(self.held(), set(range(1, 451)) - {77})
        self.assertEqual(self.skipped(), [77])
        self.assertTrue(gw2_achievements.ready())
        self.assertEqual(logged.output, ["WARNING:gw2_achievements:gw2 achievements: ArenaNet would not give 1 "
                                         "achievements, even alone; asked again at the next listing"])
        # Asked again at the next listing, alone, and kept once given.
        self.arenanet.failing = set()
        self.arenanet.build = 101
        done = gw2_achievements.refresh()
        self.assertEqual((done.added, done.skipped), (1, 0))
        self.assertEqual(self.skipped(), [])

    def test_a_list_cut_short_is_doubted_once(self):
        gw2_achievements.refresh()
        self.arenanet.build = 101
        for i in range(240, 451):
            del self.arenanet.achievements[i]
        with self.assertLogs("gw2_items", "WARNING") as logged, self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertIn("gw2 achievements: ArenaNet's list leaves out 211 achievements the index holds",
                      logged.output[0])
        self.assertEqual(len(self.held()), 450)
        # The same list again is believed.
        done = gw2_achievements.refresh()
        self.assertEqual((done.removed, done.held), (211, 239))

    def test_a_twentieth_of_a_large_index_may_go_at_once(self):
        self.arenanet = FakeArenaNet(count=5000)
        with patch.object(gw2_client._CLIENT, "_transport", httpx.MockTransport(self.arenanet)):
            gw2_achievements.refresh()
            self.arenanet.build = 101
            for i in range(1, 250):
                del self.arenanet.achievements[i]
            # 249 left out of 5,000: more than GONE_MAX, fewer than a twentieth.
            self.assertEqual(gw2_achievements.refresh().removed, 249)
            self.arenanet.build = 102
            for i in range(250, 501):
                del self.arenanet.achievements[i]
            with self.assertLogs("gw2_items", "WARNING"), self.assertRaises(gw2_client.Unavailable):
                gw2_achievements.refresh()

    def test_more_than_three_categories_or_groups_gone_is_doubted(self):
        self.arenanet.categories.update({c: {"id": c, "name": f"C{c}", "achievements": []} for c in range(10, 20)})
        self.arenanet.groups.update({f"G{n}": {"id": f"G{n}", "name": f"G{n}", "categories": []} for n in range(6)})
        gw2_achievements.refresh()
        self.arenanet.build = 101
        for c in range(10, 13):
            del self.arenanet.categories[c]
        self.assertEqual(gw2_achievements.refresh().categories, 10)
        for which, gone, noun in (("categories", range(13, 17), "4 categories"),
                                  ("groups", [f"G{n}" for n in range(4)], "4 groups")):
            with self.subTest(which):
                self.arenanet.build += 1
                for i in gone:
                    del getattr(self.arenanet, which)[i]
                with self.assertLogs("gw2_items", "WARNING") as logged, self.assertRaises(gw2_client.Unavailable):
                    gw2_achievements.refresh()
                self.assertIn(f"leaves out {noun} the index holds", logged.output[0])
                self.assertTrue(gw2_achievements.refresh().listed)

    def test_a_category_answered_404_at_random_is_asked_again(self):
        self.not_found("/v2/achievements/categories", lambda ids: True, times=1)
        self.assertEqual(gw2_achievements.refresh().categories, 3)
        self.assertEqual(self.arenanet.asked("/v2/achievements/categories", with_ids=True), 2)

    def test_a_category_never_given_is_missing_but_the_rest_complete(self):
        real = FakeArenaNet.__call__

        def without_three(arenanet, request):
            response = real(arenanet, request)
            if request.url.path == "/v2/achievements/categories" and "ids" in request.url.params:
                return httpx.Response(206, json=[c for c in response.json() if c["id"] != 3])
            return response

        with patch.object(FakeArenaNet, "__call__", without_three):
            self.assertEqual(gw2_achievements.refresh().categories, 2)
        self.assertTrue(gw2_achievements.ready())
        self.assertEqual([r.url.params["ids"] for r in self.arenanet.requests
                          if r.url.path == "/v2/achievements/categories" and "ids" in r.url.params], ["1,2,3", "3"])
        self.assertEqual(gw2_achievements.in_categories([3]), ([], False))

    def test_no_groups_given_is_never_complete(self):
        self.not_found("/v2/achievements/groups", lambda ids: True)
        with self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertFalse(gw2_achievements.ready())

    def test_only_what_was_asked_is_kept(self):
        real = FakeArenaNet.__call__

        def with_another(arenanet, request):
            response = real(arenanet, request)
            if request.url.path == "/v2/achievements/categories" and "ids" in request.url.params:
                return httpx.Response(200, json=[*response.json(), {"id": 77, "name": "Unlisted", "achievements": []}])
            return response

        with patch.object(FakeArenaNet, "__call__", with_another):
            gw2_achievements.refresh()
        self.assertEqual(set(self.categories()), {1, 2, 3})

    def test_a_category_list_cut_short_is_doubted_too(self):
        self.arenanet.categories.update({c: {"id": c, "name": f"C{c}", "achievements": []} for c in range(10, 400)})
        gw2_achievements.refresh()
        self.arenanet.build = 101
        for c in range(10, 400):
            del self.arenanet.categories[c]
        with self.assertLogs("gw2_items", "WARNING") as logged, self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertIn("leaves out 390 categories", logged.output[0])
        self.assertEqual(len(self.categories()), 393)
        self.assertEqual(gw2_achievements.refresh().categories, 3)

    def test_an_empty_list_is_never_a_complete_index_of_nothing(self):
        for which in ("achievements", "categories", "groups"):
            with self.subTest(which):
                arenanet = FakeArenaNet()
                setattr(arenanet, which, {})
                self.arenanet.__dict__.update(arenanet.__dict__)
                with self.assertRaises(gw2_client.Unavailable):
                    gw2_achievements.refresh()
                self.assertFalse(gw2_achievements.ready())

    def test_none_given_is_never_complete(self):
        self.arenanet.failing = set(self.arenanet.achievements)
        with self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertFalse(gw2_achievements.ready())

    def test_a_category_batch_left_out_stops_short_of_complete(self):
        real = FakeArenaNet.__call__

        def no_categories(arenanet, request):
            if request.url.path == "/v2/achievements/categories" and "ids" in request.url.params:
                arenanet.requests.append(request)
                return httpx.Response(404, json={"text": "all ids provided are invalid"})
            return real(arenanet, request)

        with patch.object(FakeArenaNet, "__call__", no_categories), self.assertRaises(gw2_client.Unavailable):
            gw2_achievements.refresh()
        self.assertFalse(gw2_achievements.ready())
        # What was given is kept, and the next run completes.
        self.assertEqual(len(self.held()), 450)
        self.assertEqual(len(self.groups()), 2)
        self.assertEqual(gw2_achievements.refresh().categories, 3)
        self.assertTrue(gw2_achievements.ready())

    def test_one_category_left_out_keeps_what_it_held(self):
        gw2_achievements.refresh()
        self.arenanet.build = 101
        real = FakeArenaNet.__call__

        def without_two(arenanet, request):
            response = real(arenanet, request)
            if request.url.path == "/v2/achievements/categories" and "ids" in request.url.params:
                return httpx.Response(206, json=[c for c in response.json() if c["id"] != 2])
            return response

        self.arenanet.categories[1]["name"] = "Slayer Renamed"
        self.arenanet.categories[2]["name"] = "Legendary Weapons Renamed"
        with patch.object(FakeArenaNet, "__call__", without_two):
            self.assertEqual(gw2_achievements.refresh().categories, 3)
        self.assertEqual(self.categories()[1][0], "Slayer Renamed")
        self.assertEqual(self.categories()[2][0], "Legendary Weapons")

    def test_the_job_never_sends_a_key(self):
        self.save()
        gw2_achievements.refresh()
        self.assertTrue(self.arenanet.requests)
        self.assertTrue(all("Authorization" not in r.headers and "access_token" not in r.url.params
                            for r in self.arenanet.requests))


class TestStartingIt(AchievementsCase):

    def test_not_while_gw2_is_off(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            self.assertFalse(gw2_achievements.start())
            self.assertFalse(gw2_achievements.kick())
        self.assertEqual(self.arenanet.requests, [])
        self.assertEqual(self.tables(), set())

    def test_at_the_start_only_when_somebody_has_a_usable_key(self):
        self.assertTrue(gw2_achievements.start())
        self.join_the_job()
        self.assertEqual(self.arenanet.requests, [])
        self.assertFalse(gw2_achievements._RUNNING)
        self.assertNotIn("gw2_achievements", self.tables())
        self.save()
        self.assertTrue(gw2_achievements.start())
        self.join_the_job()
        self.assertTrue(gw2_achievements.ready())
        self.assertFalse(gw2_achievements._RUNNING)

    def test_a_store_it_cannot_read_starts_nothing(self):
        with patch.object(gw2_store, "any_usable", side_effect=RuntimeError("no secret")), \
                self.assertLogs("gw2_achievements", "WARNING") as logged:
            gw2_achievements.start()
            self.join_the_job()
        self.assertIn("(RuntimeError)", logged.output[0])
        self.assertNotIn("no secret", logged.output[0])
        self.assertFalse(gw2_achievements._RUNNING)
        self.assertEqual(self.arenanet.requests, [])

    def test_one_run_at_a_time(self):
        gw2_achievements._RUNNING = True
        self.assertFalse(gw2_achievements.start())
        self.assertFalse(gw2_achievements.kick())
        self.assertEqual(self.arenanet.requests, [])

    def test_a_thread_that_cannot_start_frees_the_job(self):
        with patch.object(gw2_achievements.threading, "Thread", side_effect=RuntimeError("can't start new thread")), \
                self.assertRaises(RuntimeError):
            gw2_achievements.kick()
        self.assertFalse(gw2_achievements._RUNNING)

    def test_kicked_while_incomplete_or_a_day_old(self):
        self.assertTrue(gw2_achievements.kick())
        self.join_the_job()
        self.assertTrue(gw2_achievements.ready())
        self.assertFalse(gw2_achievements.kick())
        self.age(gw2_achievements.REFRESH_AFTER_S + 60)
        self.assertTrue(gw2_achievements.kick())
        self.join_the_job()
        self.assertFalse(gw2_achievements.kick())

    def test_kicked_to_ask_the_build_once_an_hour(self):
        self.assertTrue(gw2_achievements.kick())
        self.join_the_job()
        self.assertIsNotNone(gw2_achievements._CHECKED_AT)
        # Whole seconds, so that the hour is exactly an hour.
        checked = gw2_achievements._CHECKED_AT = 1000.0
        with patch.object(gw2_achievements.time, "monotonic",
                          return_value=checked + gw2_achievements.BUILD_CHECK_S - 1):
            self.assertFalse(gw2_achievements.kick())
        before = len(self.arenanet.requests)
        with patch.object(gw2_achievements.time, "monotonic", return_value=checked + gw2_achievements.BUILD_CHECK_S):
            self.assertTrue(gw2_achievements.kick())
            self.join_the_job()
        self.assertEqual(self.arenanet.paths()[before:], ["/v2/build"])
        self.assertEqual(gw2_achievements._CHECKED_AT, checked + gw2_achievements.BUILD_CHECK_S)

    def test_an_index_it_cannot_read_is_not_kicked_within_the_hour(self):
        gw2_achievements._CHECKED_AT = time.monotonic()
        with patch.object(gw2_achievements, "_due", side_effect=sqlite3.OperationalError("locked")):
            self.assertFalse(gw2_achievements.kick())
        self.assertEqual(self.arenanet.requests, [])

    def test_a_failed_run_is_logged_by_its_type_and_waited_on(self):
        self.arenanet.script = [("/v2/achievements", 503), ("/v2/achievements", 503)]
        with self.assertLogs("gw2_achievements", "WARNING") as logged:
            self.assertTrue(gw2_achievements.kick())
            self.join_the_job()
        self.assertEqual(len(logged.output), 1)
        self.assertIn("the index job stopped (Unavailable)", logged.output[0])
        self.assertNotIn("api.guildwars2.com", logged.output[0])
        self.assertFalse(gw2_achievements._RUNNING)
        self.assertFalse(gw2_achievements.kick())
        gw2_achievements._FAILED_AT = 1000.0
        with patch.object(gw2_achievements.time, "monotonic",
                          return_value=1000.0 + gw2_achievements.RETRY_AFTER_S - 1):
            self.assertFalse(gw2_achievements.kick())
        with patch.object(gw2_achievements.time, "monotonic", return_value=1000.0 + gw2_achievements.RETRY_AFTER_S):
            self.assertTrue(gw2_achievements.kick())
            self.join_the_job()
        self.assertTrue(gw2_achievements.ready())
        self.assertIsNone(gw2_achievements._FAILED_AT)

    def test_a_run_that_lists_says_so_in_the_log(self):
        with self.assertLogs("gw2_achievements", "INFO") as logged:
            gw2_achievements._run()
        self.assertEqual(logged.output, ["INFO:gw2_achievements:gw2 achievements: the index holds 450 achievements "
                                         "(450 new, 0 renewed, 0 gone) in 3 categories"])
        with self.assertNoLogs("gw2_achievements", "INFO"):
            gw2_achievements._run()

    def test_every_brain_starts_it_beside_the_item_index(self):
        for name in ("main_discord.py", "main_telegram.py", "main_local.py"):
            source = (REPO / name).read_text(encoding="utf-8")
            items = source.index("gw2_items.start()")
            self.assertIn("gw2_achievements.start()", source[items:items + 100], name)
        self.assertNotIn("gw2_achievements", (REPO / "gw2_store.py").read_text(encoding="utf-8"))


class TestReadingIt(AchievementsCase):

    def test_none_until_the_index_was_once_complete(self):
        self.assertIsNone(gw2_achievements.in_categories([1]))
        self.assertFalse(gw2_achievements.ready())
        self.assertFalse(pathlib.Path(self.db).exists())
        self.save()
        self.assertIsNone(gw2_achievements.in_categories([1]))
        self.assertNotIn("gw2_achievements", self.tables())
        index_achievements([{"id": 1, "achievements": [1]}], [_entry(1)], complete=False)
        self.assertIsNone(gw2_achievements.in_categories([1]))
        self.assertFalse(gw2_achievements.ready())

    def test_in_the_order_asked_then_each_categorys_own(self):
        gw2_achievements.refresh()
        before = len(self.arenanet.requests)
        found, whole = gw2_achievements.in_categories([1, 3, 1, True])
        self.assertEqual([a["id"] for a in found], [3, 1, 2])
        self.assertTrue(whole)
        self.assertEqual(found[0], {**self.data(3), "id": 3})
        self.assertEqual(len(self.arenanet.requests), before)

    def test_one_in_two_categories_comes_once(self):
        self.arenanet.categories[3]["achievements"] = [2, 10]
        gw2_achievements.refresh()
        found, whole = gw2_achievements.in_categories([1, 3])
        self.assertEqual([a["id"] for a in found], [3, 1, 2, 10])
        self.assertTrue(whole)

    def test_only_whole_numbers_are_categories(self):
        gw2_achievements.refresh()
        self.assertEqual(gw2_achievements.in_categories(["2", None, 1.0]), ([], True))
        found, whole = gw2_achievements.in_categories(["2", 1])
        self.assertEqual([a["id"] for a in found], [3, 1, 2])
        self.assertTrue(whole)

    def test_an_index_part_made_is_not_there(self):
        self.write("CREATE TABLE gw2_achievements (id INTEGER PRIMARY KEY)")
        self.assertFalse(gw2_achievements.ready())
        self.assertIsNone(gw2_achievements.in_categories([1]))
        self.assertTrue(gw2_achievements._due())

    def test_one_it_does_not_hold_is_not_all_of_them(self):
        gw2_achievements.refresh()
        found, whole = gw2_achievements.in_categories([2])
        # 500 is listed in the category but not by ArenaNet.
        self.assertEqual(len(found), 441)
        self.assertFalse(whole)
        found, whole = gw2_achievements.in_categories([1, 99])
        self.assertEqual([a["id"] for a in found], [3, 1, 2])
        self.assertFalse(whole)

    def test_a_skipped_one_is_not_all_of_them(self):
        self.arenanet.failing = {2}
        with self.assertLogs("gw2_achievements", "WARNING"):
            gw2_achievements._run()
        found, whole = gw2_achievements.in_categories([1])
        self.assertEqual([a["id"] for a in found], [3, 1])
        self.assertFalse(whole)

    def test_read_as_one_snapshot(self):
        self.write("PRAGMA journal_mode=WAL")
        gw2_achievements.refresh()
        real = gw2_achievements._entries

        def meanwhile(conn, ids):
            self.write("DELETE FROM gw2_achievements")
            return real(conn, ids)

        with patch.object(gw2_achievements, "_entries", meanwhile):
            found, whole = gw2_achievements.in_categories([1])
        self.assertEqual([a["id"] for a in found], [3, 1, 2])
        self.assertTrue(whole)
        self.assertEqual(self.held(), set())

    def test_unreadable_rows_are_left_out(self):
        gw2_achievements.refresh()
        self.write("UPDATE gw2_achievements SET data = 'not json' WHERE id = 1")
        self.write("UPDATE gw2_achievement_categories SET achievements = '[' WHERE id = 3")
        found, whole = gw2_achievements.in_categories([1, 3])
        self.assertEqual([a["id"] for a in found], [3, 2])
        self.assertFalse(whole)

    def test_many_categories_and_achievements_in_one_ask(self):
        self.arenanet = FakeArenaNet(count=1200)
        self.arenanet.categories.update({c: {"id": c, "name": f"C{c}", "achievements": [c]}
                                         for c in range(10, 700)})
        with patch.object(gw2_client._CLIENT, "_transport", httpx.MockTransport(self.arenanet)):
            gw2_achievements.refresh()
        found, whole = gw2_achievements.in_categories(range(10, 700))
        self.assertEqual([a["id"] for a in found], list(range(10, 700)))
        self.assertTrue(whole)
        found, whole = gw2_achievements.in_categories([2])
        self.assertEqual(len(found), 1191)
