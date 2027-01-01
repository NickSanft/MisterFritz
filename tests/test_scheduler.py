import asyncio
import os
import re
import sqlite3
import tempfile
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from ollama_recovery import OllamaAway


def _make_manager(db_path: str):
    """Return a ScheduleManager pointed at db_path with a mock bot and scheduler."""
    import fritz_utils

    with patch.object(fritz_utils, "SCHEDULE_DB", db_path):
        # Re-import scheduler so it picks up the patched SCHEDULE_DB at module level.
        import importlib
        import scheduler as sched_mod
        importlib.reload(sched_mod)

        bot = MagicMock()
        manager = sched_mod.ScheduleManager(bot)
        # Replace the real APScheduler so no background threads start.
        manager.scheduler = MagicMock()
        return manager, sched_mod


def in_minutes(minutes: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(minutes=minutes)


def _unlink_db(path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        try:
            os.unlink(path + suffix)
        except OSError:
            pass


class TestScheduleManagerDB(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, self.sched_mod = _make_manager(self.db_path)

    def tearDown(self):
        try:
            os.unlink(self.db_path)
        except OSError:
            pass
        # Also clean up any WAL/SHM sidecar files that SQLite may have created.
        for ext in ("-wal", "-shm"):
            try:
                os.unlink(self.db_path + ext)
            except OSError:
                pass

    # ── add_schedule ────────────────────────────────────────────────────────

    def test_add_schedule_interval_returns_id(self):
        sid = self.manager.add_schedule("user1", 111, 999, "ping", "30m")
        self.assertEqual(len(sid), 8)

    def test_add_schedule_interval_writes_row(self):
        self.manager.add_schedule("user1", 111, 999, "ping", "30m", "my task")
        with sqlite3.connect(self.db_path) as c:
            rows = c.execute("SELECT * FROM schedules WHERE user_id='user1'").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][5], "30m")   # schedule_expr column
        self.assertEqual(rows[0][6], "my task")  # description column

    def test_add_schedule_cron_writes_row(self):
        self.manager.add_schedule("user2", 222, 888, "report", "0 9 * * *")
        with sqlite3.connect(self.db_path) as c:
            rows = c.execute("SELECT schedule_expr FROM schedules WHERE user_id='user2'").fetchall()
        self.assertEqual(rows[0][0], "0 9 * * *")

    def test_add_schedule_invalid_expr_raises_and_no_row(self):
        with self.assertRaises(ValueError):
            self.manager.add_schedule("user1", 111, 999, "ping", "bad_expr")
        with sqlite3.connect(self.db_path) as c:
            count = c.execute("SELECT COUNT(*) FROM schedules").fetchone()[0]
        self.assertEqual(count, 0)

    def test_add_schedule_registers_job_with_apscheduler(self):
        self.manager.add_schedule("user1", 111, 999, "ping", "1h")
        self.manager.scheduler.add_job.assert_called_once()

    def _manager_with_cap(self, cap: int):
        """Reload scheduler with both SCHEDULE_DB (so we stay on the temp DB)
        and MAX_SCHEDULES_PER_USER patched. Returns a fresh manager with the
        APScheduler stubbed out.
        """
        import fritz_utils
        import importlib
        with patch.object(fritz_utils, "SCHEDULE_DB", self.db_path), \
             patch.object(fritz_utils, "MAX_SCHEDULES_PER_USER", cap):
            importlib.reload(self.sched_mod)
            mgr = self.sched_mod.ScheduleManager(MagicMock())
            mgr.scheduler = MagicMock()
        return mgr

    def test_add_schedule_enforces_per_user_cap(self):
        # Phase 7c: MAX_SCHEDULES_PER_USER caps abuse. Patch low to keep the test
        # fast; the production default is 10.
        mgr = self._manager_with_cap(2)
        mgr.add_schedule("user1", 111, 999, "p1", "1h")
        mgr.add_schedule("user1", 111, 999, "p2", "1h")
        with self.assertRaises(self.sched_mod.TooManySchedules) as ctx:
            mgr.add_schedule("user1", 111, 999, "p3", "1h")
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIn("max", str(ctx.exception).lower())

    def test_per_user_cap_is_per_user_not_global(self):
        # user1 hitting their cap doesn't stop user2 from adding their own.
        mgr = self._manager_with_cap(1)
        mgr.add_schedule("user1", 111, 999, "p1", "1h")
        with self.assertRaises(ValueError):
            mgr.add_schedule("user1", 111, 999, "p2", "1h")
        # user2 still gets their first slot.
        mgr.add_schedule("user2", 222, 999, "p3", "1h")

    # ── list_all_schedules ──────────────────────────────────────────────────

    def test_list_all_schedules_returns_every_user(self):
        self.manager.add_schedule("alice", 111, 999, "p1", "1h")
        self.manager.add_schedule("bob", 222, 999, "p2", "2h")
        rows = self.manager.list_all_schedules()
        users = {r["user_id"] for r in rows}
        self.assertEqual(users, {"alice", "bob"})

    def test_list_all_schedules_includes_user_id_field(self):
        self.manager.add_schedule("alice", 111, 999, "p1", "1h")
        rows = self.manager.list_all_schedules()
        self.assertEqual(rows[0]["user_id"], "alice")
        for key in ("id", "prompt", "schedule", "created", "description"):
            self.assertIn(key, rows[0])

    # ── remove_schedule ─────────────────────────────────────────────────────

    def test_remove_schedule_success_returns_true(self):
        sid = self.manager.add_schedule("user1", 111, 999, "ping", "1h")
        result = self.manager.remove_schedule(sid, "user1")
        self.assertTrue(result)

    def test_remove_schedule_deletes_row(self):
        sid = self.manager.add_schedule("user1", 111, 999, "ping", "1h")
        self.manager.remove_schedule(sid, "user1")
        with sqlite3.connect(self.db_path) as c:
            count = c.execute("SELECT COUNT(*) FROM schedules").fetchone()[0]
        self.assertEqual(count, 0)

    def test_remove_schedule_not_found_returns_false(self):
        result = self.manager.remove_schedule("nonexistent", "user1")
        self.assertFalse(result)

    def test_remove_schedule_wrong_user_raises_permission_error(self):
        sid = self.manager.add_schedule("user1", 111, 999, "ping", "1h")
        with self.assertRaises(PermissionError):
            self.manager.remove_schedule(sid, "other_user")

    # ── list_schedules ──────────────────────────────────────────────────────

    def test_list_schedules_filters_by_user(self):
        self.manager.add_schedule("alice", 111, 999, "ping", "1h", "Alice's task")
        self.manager.add_schedule("bob", 222, 888, "pong", "2h", "Bob's task")
        result = self.manager.list_schedules("alice")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["description"], "Alice's task")

    def test_list_schedules_returns_expected_keys(self):
        self.manager.add_schedule("alice", 111, 999, "ping", "1h", "desc")
        result = self.manager.list_schedules("alice")
        self.assertIn("id", result[0])
        self.assertIn("prompt", result[0])
        self.assertIn("schedule", result[0])
        self.assertIn("created", result[0])
        self.assertIn("description", result[0])

    def test_list_schedules_empty_for_unknown_user(self):
        result = self.manager.list_schedules("nobody")
        self.assertEqual(result, [])

    # ── start ───────────────────────────────────────────────────────────────

    def test_start_restores_all_schedules(self):
        self.manager.add_schedule("user1", 111, 999, "ping", "30m")
        self.manager.add_schedule("user2", 222, 888, "pong", "1h")
        # Reset the mock call count before calling start().
        self.manager.scheduler.reset_mock()
        self.manager.start()
        # 2 user schedules + 1 internal WAL checkpoint job = 3 add_job calls.
        self.assertEqual(self.manager.scheduler.add_job.call_count, 3)
        # User-supplied IDs are restored.
        ids_passed = {c.kwargs.get("id") for c in self.manager.scheduler.add_job.call_args_list}
        self.assertIn("_internal_wal_checkpoint", ids_passed)

    def test_start_skips_corrupt_schedule_gracefully(self):
        # Insert a row with an invalid schedule_expr directly.
        with sqlite3.connect(self.db_path) as c:
            c.execute(
                "INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, description, "
                "created_at) VALUES (?,?,?,?,?,?,?,?)",
                ("badid123", "user1", 111, 999, "ping", "INVALID", None, "2024-01-01T00:00:00+00:00"),
            )
        self.manager.scheduler.reset_mock()
        # Should not raise — bad rows are warned and skipped. The internal
        # WAL checkpoint job still registers (it's not from the DB).
        self.manager.start()
        ids_passed = {c.kwargs.get("id") for c in self.manager.scheduler.add_job.call_args_list}
        self.assertEqual(ids_passed, {"_internal_wal_checkpoint"})

    # ── WAL checkpoint ──────────────────────────────────────────────────────

    def test_wal_checkpoint_runs_pragma_against_schedule_db(self):
        # _wal_checkpoint just executes a PRAGMA on the configured DB.
        # We can't easily inspect the result of TRUNCATE on a tiny test DB,
        # but the method must not raise.
        self.manager.add_schedule("user1", 111, 999, "ping", "1h")
        self.manager._wal_checkpoint()  # must not raise

    def test_wal_checkpoint_internal_job_is_not_in_list_all(self):
        # The internal job lives only in APScheduler, not the schedules table.
        # list_all_schedules() queries the DB, so it should never surface
        # the internal job's ID.
        self.manager.start()  # registers the internal job
        all_schedules = self.manager.list_all_schedules()
        ids = {s["id"] for s in all_schedules}
        self.assertNotIn("_internal_wal_checkpoint", ids)


class TestParseTrigger(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, _ = _make_manager(self.db_path)

    def tearDown(self):
        try:
            os.unlink(self.db_path)
        except OSError:
            pass
        for ext in ("-wal", "-shm"):
            try:
                os.unlink(self.db_path + ext)
            except OSError:
                pass

    def test_parse_trigger_minutes(self):
        trigger = self.manager._parse_trigger("30m")
        self.assertIsInstance(trigger, IntervalTrigger)

    def test_parse_trigger_hours(self):
        trigger = self.manager._parse_trigger("2h")
        self.assertIsInstance(trigger, IntervalTrigger)

    def test_parse_trigger_days(self):
        trigger = self.manager._parse_trigger("1d")
        self.assertIsInstance(trigger, IntervalTrigger)

    def test_parse_trigger_cron(self):
        trigger = self.manager._parse_trigger("0 9 * * *")
        self.assertIsInstance(trigger, CronTrigger)

    def test_parse_trigger_invalid_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.manager._parse_trigger("not_valid")

    def test_parse_trigger_partial_cron_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.manager._parse_trigger("0 9 * *")  # only 4 parts

    def test_no_time_at_all_and_forever_are_refused(self):
        """APScheduler takes no time for a second: "0m" was a turn each
        second."""
        for every, why in (("0m", "The shortest interval is '1m'"), ("00h", "The shortest interval is '1m'"),
                           ("99999999999d", "too long an interval"), ("3651d", "The longest is '3650d'")):
            with self.subTest(every=every):
                with self.assertRaisesRegex(ValueError, why):
                    self.manager.add_schedule("user1", 111, 999, "ping", every)
        self.assertEqual(self.manager.list_schedules("user1"), [])


class TestACronsDaysOfTheWeek(unittest.TestCase):
    """0 and 7 are Sunday in a cron. APScheduler's 0 is Monday, and what was
    typed went to it as it was: "1-5" ran from Tuesday to Saturday."""

    @staticmethod
    def _runs_on(expr: str) -> str:
        import scheduler
        trigger, at, days = scheduler.ScheduleManager._parse_trigger(expr, "UTC"), NOON, set()
        for _ in range(14):
            at = trigger.get_next_fire_time(None, at)
            days.add(at.weekday())
            at += timedelta(minutes=1)
        return " ".join("Mon Tue Wed Thu Fri Sat Sun".split()[d] for d in sorted(days))

    def test_they_run_on_the_days_a_cron_means(self):
        import scheduler
        for typed, kept, runs in (
                ("1-5", "mon-fri", "Mon Tue Wed Thu Fri"), ("0", "sun", "Sun"), ("7", "sun", "Sun"), ("1", "mon", "Mon"),
                ("7-2", "mon,tue,sun", "Mon Tue Sun"), ("0-7", "*", "Mon Tue Wed Thu Fri Sat Sun"),
                ("7-7", "sun", "Sun"), ("01-05", "mon-fri", "Mon Tue Wed Thu Fri"), ("00", "sun", "Sun"),
                ("6,0", "sat,sun", "Sat Sun"), ("5-7", "fri-sun", "Fri Sat Sun"), ("1,3,5", "mon,wed,fri", "Mon Wed Fri"),
                ("*/2", "tue,thu,sat,sun", "Tue Thu Sat Sun"), ("1-5/2", "mon,wed,fri", "Mon Wed Fri"), ("3/2", "wed,fri", "Wed Fri"),
                ("0-6", "*", "Mon Tue Wed Thu Fri Sat Sun"), ("sun-thu", "mon,tue,wed,thu,sun", "Mon Tue Wed Thu Sun"),
                ("fri-mon", "mon,fri,sat,sun", "Mon Fri Sat Sun"), ("MON-FRI", "mon-fri", "Mon Tue Wed Thu Fri"),
                ("*", "*", "Mon Tue Wed Thu Fri Sat Sun")):
            with self.subTest(typed=typed):
                expr = scheduler.read_every(f" 0  9 * * {typed} ")
                self.assertEqual(expr, f"0 9 * * {kept}")
                self.assertEqual(self._runs_on(expr), runs)

    def test_what_cant_be_read_is_refused(self):
        """Days he can't read as well, some of which APScheduler would take,
        and count from Monday: "1,mon#1" ran each Monday and Tuesday."""
        import scheduler
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            manager, _ = _make_manager(os.path.join(folder, "s.db"))
            for typed in ("0 9 * * 8", "0 9 * * */0", "0 9 * * xyz", "0 9 * * 1-", "0 9 * * 1,mon#1", "0 9 * * 10"):
                with self.subTest(typed=typed):
                    self.assertFalse(scheduler.can_run(typed))
                    with self.assertRaisesRegex(ValueError, "I can't read '.+' as days of the week"):
                        manager.add_schedule("user1", 111, 999, "ping", typed)
            self.assertEqual(manager.list_schedules("user1"), [])
        for typed in ("61 9 * * 1", "0 9 * *", "teatime", "1w", ""):
            self.assertFalse(scheduler.can_run(typed), typed)
        for typed in ("30m", " 2h ", "0 9 * * 1", "0 9 * * 01"):
            self.assertTrue(scheduler.can_run(typed), typed)

    def test_it_is_kept_as_it_was_meant_and_an_old_one_runs_as_it_did(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            manager, _ = _make_manager(os.path.join(folder, "s.db"))
            manager.add_schedule("user1", 111, 999, "ping", "0 9 * * 1")
            self.assertEqual(manager.list_schedules("user1")[0]["schedule"], "0 9 * * mon")
            with sqlite3.connect(os.path.join(folder, "s.db")) as c:
                c.execute("UPDATE schedules SET schedule_expr = '0 9 * * 1'")
            manager.scheduler.reset_mock()
            manager.start()
            trigger = manager.scheduler.add_job.call_args_list[0].kwargs["trigger"]
            self.assertEqual(trigger.get_next_fire_time(None, NOON).strftime("%A"), "Tuesday")


class TestWhenItNextRuns(unittest.IsolatedAsyncioTestCase):
    """Plan 23, R10, of the scheduler itself."""

    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.manager, self.module = _make_manager(os.path.join(folder.name, "s.db"))
        self.manager.scheduler = self.module._Scheduler()

    async def test_as_the_scheduler_has_it(self):
        early = self.manager.add_schedule("discord-1", 111, 999, "ping", "2h")
        self.assertIsNone(self.manager.next_run(early), "nothing runs until it has started")
        self.manager.start()
        self.addCleanup(self.manager.stop)
        now = datetime.now(timezone.utc)
        self.assertAlmostEqual((self.manager.next_run(early) - now).total_seconds(), 7200, delta=60)
        daily = self.manager.add_schedule("discord-1", 111, 999, "ping", "0 9 * * *")
        self.assertEqual((self.manager.next_run(daily).hour, self.manager.next_run(daily).minute), (9, 0))
        soon = self.manager.schedule_once(4242, "discord-1", in_minutes(10), "tea")
        self.assertAlmostEqual((self.manager.next_run(soon) - now).total_seconds(), 600, delta=60)
        longest = self.manager.add_schedule("discord-1", 111, 999, "ping", "3650d")
        self.assertEqual((self.manager.next_run(longest) - now).days, 3650)
        self.manager.remove_schedule(daily, "discord-1")
        self.assertIsNone(self.manager.next_run(daily))

    async def test_an_interval_counts_from_when_it_was_made_not_from_his_start(self):
        """From his start, a daily one never ran on a PC started every day."""
        daily = self.manager.add_schedule("discord-1", 111, 999, "ping", "1d")
        now = datetime.now(timezone.utc)
        naive = (now - timedelta(hours=1)).replace(tzinfo=None)
        for made, hours in ((now - timedelta(hours=20), 4), (now - timedelta(days=9, hours=1), 23), (naive, 23), ("now", 24)):
            with self.subTest(made=str(made)):
                with sqlite3.connect(self.module.SCHEDULE_DB) as c:
                    c.execute("UPDATE schedules SET created_at = ?", (made if isinstance(made, str) else made.isoformat(),))
                again = self.module.ScheduleManager(None)
                again.start()
                self.addCleanup(again.stop)
                self.assertAlmostEqual((again.next_run(daily) - now).total_seconds(), hours * 3600, delta=60)

    async def test_whom_each_is_for_goes_with_it_and_over_a_restart(self):
        pinged = self.manager.add_schedule("discord-1", 111, 999, "ping", "2h", ping=77)
        quiet = self.manager.add_schedule("discord-1", 111, 999, "ping", "2h")
        once = self.manager.schedule_once(4242, "discord-1", in_minutes(10), "tea", mention=88)

        def args(manager, job):
            return manager.scheduler.get_job(job).args
        self.assertEqual([args(self.manager, j)[3:5] for j in (pinged, quiet, once)],
                         [("ping", 77), ("ping", None), ("tea", 88)])
        self.assertEqual({s["id"]: s["ping"] for s in self.manager.list_schedules("discord-1")},
                         {pinged: True, quiet: False, once: True})
        again = self.module.ScheduleManager(MagicMock())
        again.start()
        self.addCleanup(again.stop)
        self.assertEqual([args(again, j)[3:5] for j in (pinged, quiet, once)], [("ping", 77), ("ping", None), ("tea", 88)])

    async def test_the_jobs_run_with_what_they_hold(self):
        """The arguments a job was booked with are those its function takes."""
        import inspect
        self.manager.add_schedule("discord-1", 111, 999, "ping", "2h", ping=77)
        self.manager.schedule_once(4242, "discord-1", in_minutes(10), "tea", mention=88)
        bound = {job.func.__name__: inspect.signature(job.func).bind(*job.args).arguments
                 for job in self.manager.scheduler.get_jobs()}
        self.assertEqual((bound["_run_task"]["prompt"], bound["_run_task"]["mention"]), ("ping", 77))
        self.assertEqual((bound["_say"]["words"], bound["_say"]["mention"]), ("tea", 88))

    def test_a_moment_as_discord_shows_it_and_in_words(self):
        import fritz_utils
        self.assertEqual(self.module.stamp(NOON), "<t:1798131600:F> (<t:1798131600:R>)")
        then = self.module.moment(NOON, "America/Chicago")
        self.assertIn(" at 11:00 (America/Chicago)", then)
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"):
            for said, words in (
                    (f"I shall, on {self.module.stamp(NOON)}, sir.", f"I shall, on {then}, sir."),
                    ("<t:1798131600:R>, or <t:1798131600>", f"{then}, or {then}"),
                    ("<t:1798131600:t> (<t:1798135200:R>)", f"{then} ({then.replace('11:00', '12:00')})"),
                    ("a <t:soon> b <tr> <t:99999999999999:F>", "a <t:soon> b <tr> <t:99999999999999:F>"),
                    ("`<t:1798131600:F>` is <t:1798131600:F>", f"`<t:1798131600:F>` is {then}"),
                    ("```\n<t:1798131600:F>\n```\n<t:1798131600:F>", f"```\n<t:1798131600:F>\n```\n{then}")):
                with self.subTest(said=said):
                    self.assertEqual(self.module.unstamped(said), words)
            self.assertIn(" 5138 at ", self.module.unstamped("<t:99999999999:F>"))


class TestAOneShotCanBeCancelledAndForgotten(unittest.TestCase):
    """A one-off reminder is as much its owner's as a schedule is: Fritz used
    to confirm one and then deny that it existed, and `/forget schedules` left
    it due to fire.

    These tests use a real (unstarted) AsyncIOScheduler rather than the
    MagicMock the rest of this file uses: pending jobs are visible to
    get_job/get_jobs/remove_job.
    """

    OWNER = "discord-111"
    OTHER = "discord-222"

    def setUp(self):
        import os
        import tempfile
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, self.sched_mod = _make_manager(self.db_path)
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        self.manager.scheduler = AsyncIOScheduler()
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        import os
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.db_path + suffix)
            except OSError:
                pass

    def _book(self, owner=OWNER, minutes=10, prompt="stand up"):
        return self.manager.schedule_once(4242, owner, in_minutes(minutes), prompt)

    def test_the_id_fritz_hands_out_can_be_cancelled(self):
        sid = self._book()
        self.assertTrue(self.manager.remove_schedule(sid, self.OWNER))
        self.assertIsNone(self.manager.scheduler.get_job(sid))

    def test_cancelling_it_twice_reports_the_second_as_absent(self):
        sid = self._book()
        self.manager.remove_schedule(sid, self.OWNER)
        self.assertFalse(self.manager.remove_schedule(sid, self.OWNER))

    def test_an_unknown_id_is_still_simply_absent(self):
        self.assertFalse(self.manager.remove_schedule("nosuchid", self.OWNER))

    def test_one_person_cannot_cancel_anothers(self):
        sid = self._book(owner=self.OTHER)
        with self.assertRaises(PermissionError):
            self.manager.remove_schedule(sid, self.OWNER)
        self.assertIsNotNone(self.manager.scheduler.get_job(sid),
                             "the job was removed despite the refusal")

    def test_forget_schedules_removes_one_shots_and_counts_them(self):
        """The privacy consequence: /forget schedules reports what it removed,
        and a one-shot used to be neither removed nor counted."""
        self._book(prompt="first")
        self._book(prompt="second")
        self.assertEqual(self.manager.remove_all_for_user(self.OWNER), 2)
        self.assertEqual(self.manager.scheduler.get_jobs(), [])

    def test_forget_schedules_counts_persisted_and_one_shot_together(self):
        persisted = self.manager.add_schedule(self.OWNER, 111, 4242, "ping", "30m")
        self._book()
        self.assertEqual(self.manager.remove_all_for_user(self.OWNER), 2)
        self.assertEqual(self.manager.list_schedules(self.OWNER), [])
        self.assertIsNone(self.manager.scheduler.get_job(persisted))
        self.assertEqual(self.manager.scheduler.get_jobs(), [])

    def test_forget_leaves_other_peoples_reminders_alone(self):
        mine = self._book()
        theirs = self._book(owner=self.OTHER)
        self.assertEqual(self.manager.remove_all_for_user(self.OWNER), 1)
        self.assertIsNone(self.manager.scheduler.get_job(mine))
        self.assertIsNotNone(self.manager.scheduler.get_job(theirs))

    def test_it_is_listed_and_does_not_count_as_a_schedule(self):
        import fritz_utils
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/New_York"):
            sid = self.manager.schedule_once(4242, self.OWNER, in_minutes(10), "stand up", mention=77)
        [listed] = self.manager.list_schedules(self.OWNER)
        self.assertEqual((listed["id"], listed["prompt"], listed["ping"], listed["at_the_desk"], listed["timezone"]),
                         (sid, "stand up", True, False, "America/New_York"))
        self.assertAlmostEqual(self.sched_mod.due(listed["schedule"]), self.manager.scheduler.get_job(sid).trigger.run_date,
                               delta=timedelta(seconds=1))
        for _ in range(self.sched_mod.MAX_SCHEDULES_PER_USER):
            self._book()
        self.manager.add_schedule(self.OWNER, 111, 4242, "ping", "30m")


if __name__ == "__main__":
    unittest.main()


class RunTaskCase(unittest.IsolatedAsyncioTestCase):
    """_run_task is what a schedule actually DOES, and almost none of it ran.

    Its recovery paths are the ones that matter: a reminder booked months ago
    fires into whatever the channel is now, which may be gone, or private, or
    hand back something too long to post. Each of those used to be reasoned
    about rather than executed.
    """

    def _manager(self):
        import scheduler
        manager = scheduler.ScheduleManager.__new__(scheduler.ScheduleManager)
        manager.bot = MagicMock()
        manager.scheduler = MagicMock()
        # A one-off reminder's row has tests of its own (TestAOneOffReminderIsKept).
        manager._is_kept, manager._let_go = MagicMock(return_value=True), MagicMock()
        return manager, scheduler

    @staticmethod
    def _channel():
        channel = MagicMock()
        channel.send = AsyncMock()
        return channel

    @staticmethod
    def _said(channel) -> list[str]:
        return [c.args[0] for c in channel.send.await_args_list]

    @staticmethod
    def _discord_error(cls, status: int):
        response = MagicMock()
        response.status = status
        return cls(response, {"code": 0, "message": "no"})

    async def _run(self, manager, scheduler_module, *, answer="the reminder",
                   raises=None, ask=None, words="stand up", **how):
        # Imported before sys.modules is patched, or it (and all it brings)
        # is thrown away with the patch, and a later import builds a second.
        import companion_api  # noqa: F401
        if ask is None:
            ask = MagicMock(side_effect=raises) if raises else MagicMock(
                return_value={"text": answer, "image_paths": []})
        with patch.dict(sys.modules,
                        {"mister_fritz": MagicMock(ask_stuff=ask)}):
            with patch.object(scheduler_module.identity_store, "display_name",
                              return_value="Nick"):
                await manager._run_task("sid1", "discord-1", 4242, words, **how)
        return ask


class TestAReminderFiresIntoWhateverTheChannelIsNow(RunTaskCase):
    async def test_a_channel_the_cache_has_lost_is_fetched(self):
        """get_channel only sees what is cached, and a bot restarted since the
        schedule was made has nothing cached."""
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(return_value=channel)
        await self._run(manager, module)
        manager.bot.fetch_channel.assert_awaited_once_with(4242)
        self.assertEqual(self._said(channel), ["the reminder"])

    async def test_a_deleted_channel_is_skipped_not_raised(self):
        """An exception here would escape into APScheduler's job runner, which
        logs it and moves on — so the reminder is lost either way, but the
        skip says which channel in the log."""
        import discord
        manager, module = self._manager()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(
            side_effect=self._discord_error(discord.NotFound, 404))
        with self.assertLogs("scheduler", level="WARNING") as caught:
            ask = await self._run(manager, module)
        ask.assert_not_called()
        self.assertIn("4242", "; ".join(caught.output))

    async def test_a_channel_it_may_no_longer_read_is_skipped(self):
        import discord
        manager, module = self._manager()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(
            side_effect=self._discord_error(discord.Forbidden, 403))
        with self.assertLogs("scheduler", level="WARNING"):
            ask = await self._run(manager, module)
        ask.assert_not_called()

    async def test_a_turn_that_fails_is_reported_in_the_channel(self):
        """Rather than vanishing: somebody asked to be reminded, and silence
        is indistinguishable from the reminder never having been set."""
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        with self.assertLogs(level="ERROR") as logs:
            await self._run(manager, module, raises=RuntimeError("ollama is down"))
        [said] = self._said(channel)
        self.assertIn("The task you scheduled, `sid1`, did not go to plan", said)
        # Why is for the log, which its ref finds.
        self.assertNotIn("ollama", said)
        ref = re.search(r"\(ref `(\w+)`\)", said).group(1)
        self.assertIn("ollama is down", "\n".join(logs.output))
        self.assertIn(f"[{ref}] scheduled_task failed", "\n".join(logs.output))
        channel.send.reset_mock()
        with self.assertLogs(level="ERROR"):
            await self._run(manager, module, raises=OllamaAway("refused"))
        [said] = self._said(channel)
        self.assertRegex(said, r"`sid1`, did not go to plan, I'm afraid\. .*cannot think just now.*\(ref `\w+`\)$")
        self.assertNotIn("Ollama", said)

    async def test_he_is_told_that_it_is_what_he_was_to_do(self):
        """Not that somebody sits at a terminal, waiting for him."""
        manager, module = self._manager()
        manager.bot.get_channel.return_value = self._channel()
        ask = await self._run(manager, module)
        from fritz_utils import MessageSource
        self.assertEqual(ask.call_args.args, ("stand up", MessageSource.SCHEDULE, "discord-1"))

    async def test_a_time_is_discords_there_and_in_words_on_a_desk(self):
        """In what he says, and in a one-off reminder's words."""
        words = "the raid is at <t:1798131600:t>"
        for once in (False, True):
            manager, module = self._manager()
            manager.bot.get_channel.return_value = channel = self._channel()
            with self.subTest(once=once), patch.object(module.CompanionSink, "ready", AsyncMock(return_value=True)), \
                    patch("companion_api.deliver_reminder", return_value=1) as desk:
                if once:
                    await manager._say("sid1", "discord-1", 4242, words, None, datetime.now(timezone.utc))
                else:
                    await self._run(manager, module, answer=words)
                self.assertEqual(self._said(channel), [words])
                [shown] = [c.args[1] for c in desk.call_args_list]
                self.assertEqual(shown, f"the raid is at {module.moment(NOON, module.fritz_utils.SCHEDULE_TIMEZONE)}")

    async def test_one_cut_short_as_he_is_stopped_posts_nothing(self):
        """Half of it would stand in the channel as if it were all."""
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        ask = MagicMock(return_value={"text": "Good morning, si", "image_paths": [], "interrupted": True})
        with self.assertLogs("scheduler", "WARNING") as logs:
            await self._run(manager, module, ask=ask)
        self.assertEqual(self._said(channel), [])
        self.assertIn("cut short", logs.output[0])

    async def test_an_empty_answer_still_posts_something(self):
        manager, module = self._manager()
        for answer in ("", None, " \n"):
            with self.subTest(answer=answer):
                manager.bot.get_channel.return_value = channel = self._channel()
                await self._run(manager, module, answer=answer)
                self.assertEqual(self._said(channel),
                                 ["I find I have nothing to say this time for the task you scheduled, `sid1`."])

    async def test_a_long_answer_goes_in_chunks_that_keep_its_code_whole(self):
        """Discord refuses anything over 2000 characters."""
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        await self._run(manager, module, answer="Here:\n```py\n" + "print('tea')\n" * 300 + "```")
        said = self._said(channel)
        self.assertGreater(len(said), 1)
        for chunk in said:
            self.assertLessEqual(len(chunk), 2000)
            self.assertEqual(chunk.count("```") % 2, 0, chunk[-40:])

    async def test_one_he_may_not_write_in_is_skipped(self):
        """Before the turn, which was the placeholder's part."""
        import discord
        for kind, denied in ((discord.TextChannel, "send_messages"), (discord.Thread, "send_messages_in_threads")):
            may = discord.Permissions.all()
            for allowed in (True, False):
                with self.subTest(kind=kind.__name__, allowed=allowed):
                    may.update(**{denied: allowed})
                    channel = MagicMock(spec=kind, guild=MagicMock(), send=AsyncMock())
                    channel.permissions_for.return_value = may
                    manager, module = self._manager()
                    manager.bot.get_channel.return_value = channel
                    if allowed:
                        ask = await self._run(manager, module)
                    else:
                        with self.assertLogs("scheduler", level="WARNING") as logs:
                            ask = await self._run(manager, module)
                        self.assertIn("No permission to write in channel 4242", logs.output[0])
                    self.assertEqual((ask.called, channel.send.await_count), (allowed, int(allowed)))
                    channel.permissions_for.assert_called_with(channel.guild.me)

    async def test_a_locked_thread_is_for_who_manages_them(self):
        import discord
        for locked, manages, allowed in ((True, False, False), (True, True, True), (False, False, True)):
            with self.subTest(locked=locked, manages=manages):
                may = discord.Permissions.all()
                may.update(manage_threads=manages)
                thread = MagicMock(spec=discord.Thread, guild=MagicMock(), locked=locked, send=AsyncMock())
                thread.permissions_for.return_value = may
                manager, module = self._manager()
                manager.bot.get_channel.return_value = thread
                self.assertEqual((await self._run(manager, module)).called, allowed)

    async def test_refused_as_he_begins_the_turn_isnt_run_for_it(self):
        """A DM shut to him, which has no permissions to ask about."""
        import discord
        shut = MagicMock(spec=discord.DMChannel, send=AsyncMock())
        shut.typing.return_value.__aenter__.side_effect = self._discord_error(discord.Forbidden, 403)
        manager, module = self._manager()
        manager.bot.get_channel.return_value = shut
        with self.assertLogs("scheduler", level="WARNING") as logs:
            ask = await self._run(manager, module)
        ask.assert_not_called()
        shut.send.assert_not_awaited()
        self.assertIn("nowhere to go", logs.output[-1])
        # A desk of theirs still has it.
        with patch.object(module.CompanionSink, "ready", AsyncMock(return_value=True)), \
                patch.object(module.CompanionSink, "deliver", AsyncMock(return_value=True)) as desk, \
                self.assertLogs("scheduler", level="WARNING"):
            ask = await self._run(manager, module)
        ask.assert_called_once()
        desk.assert_awaited_once()
        shut.send.assert_not_awaited()

    async def test_not_knowing_whether_he_may_he_tries(self):
        import discord
        orphan = MagicMock(spec=discord.Thread, guild=MagicMock(), send=AsyncMock())
        orphan.permissions_for.side_effect = discord.ClientException("Parent channel not found")
        unknown = MagicMock(spec=discord.TextChannel, guild=MagicMock(me=None), send=AsyncMock())
        for channel in (orphan, unknown):
            manager, module = self._manager()
            manager.bot.get_channel.return_value = channel
            await self._run(manager, module)
            channel.send.assert_awaited_once()


class TestAReminderNotifies(RunTaskCase):
    """Plan 23, R4: it is a new message, and in a server mentions whom it is
    for: a one-off always, a schedule if whoever made it said so."""

    HER = 123456789012345678

    async def sent(self, channel, answer="Tea, ma'am.", **how):
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel
        await self._run(manager, module, answer=answer, **how)
        return channel.send.await_args_list

    async def test_whom_it_is_for_and_nobody_else(self):
        [said] = await self.sent(self._channel(), f"Tea. <@99> @everyone <@{self.HER}>", mention=self.HER)
        self.assertEqual(said.args[0], f"<@{self.HER}> Tea. <@99> @everyone <@{self.HER}>")
        self.assertEqual(said.kwargs["allowed_mentions"].to_dict(), {"parse": [], "users": [self.HER]})

    async def test_nobody_unless_asked(self):
        [said] = await self.sent(self._channel())
        self.assertEqual((said.args, set(said.kwargs)), (("Tea, ma'am.",), {"nonce"}))

    async def test_not_in_a_dm_which_notifies_as_it_is(self):
        import discord
        dm = MagicMock(spec=discord.DMChannel, send=AsyncMock())
        [said] = await self.sent(dm, mention=self.HER)
        self.assertEqual((said.args, set(said.kwargs)), (("Tea, ma'am.",), {"nonce"}))

    async def test_a_list_still_begins_a_line_and_only_the_first_message_pings(self):
        first, *rest = await self.sent(self._channel(), "# Today\n" + "- tea\n" * 500, mention=self.HER)
        self.assertTrue(first.args[0].startswith(f"<@{self.HER}>\n# Today\n- tea\n"), first.args[0][:60])
        self.assertLessEqual(len(first.args[0]), 2000)
        self.assertTrue(rest)
        for said in rest:
            self.assertNotIn("allowed_mentions", said.kwargs)

    async def test_he_is_seen_typing_until_the_turn_is_done(self):
        order = []
        channel = self._channel()

        class Typing:
            async def __aenter__(self):
                order.append("typing")

            async def __aexit__(self, *exc):
                order.append("done")

        channel.typing = Typing
        channel.send.side_effect = lambda *a, **k: order.append("said")
        await self.sent(channel, ask=MagicMock(side_effect=lambda *a, **k: order.append("turn") or {"text": "Tea."}))
        self.assertEqual(order, ["typing", "turn", "done", "said"])
        order.clear()
        with self.assertLogs(level="ERROR"):
            await self.sent(channel, raises=RuntimeError("down"))
        self.assertEqual(order, ["typing", "done", "said"])

    async def test_not_being_seen_typing_costs_nothing_else(self):
        channel = self._channel()
        channel.typing.side_effect = OSError("no network")
        with self.assertLogs("scheduler", level="WARNING") as logs:
            [said] = await self.sent(channel)
        self.assertEqual(said.args, ("Tea, ma'am.",))
        self.assertIn("couldn't be shown at work: OSError", logs.output[0])


class TestTheZoneItWasMadeIn(unittest.TestCase):
    """Plan 13 Q1, the owner's call (plan 14 PR 14): one zone, SCHEDULE_TIMEZONE,
    kept with each schedule, so 9am means 9am there across a daylight-saving
    change or a move of the host; one made before keeps the host's zone."""

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.addCleanup(self._clean)

    def _clean(self):
        for ext in ("", "-wal", "-shm"):
            try:
                os.unlink(self.db_path + ext)
            except OSError:
                pass

    def manager(self):
        manager, module = _make_manager(self.db_path)
        return manager, module

    def test_a_new_schedule_keeps_the_zone_it_was_made_in(self):
        import fritz_utils
        manager, module = self.manager()
        # A zone no host of this project has, so the host's own can't pass for it.
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "Pacific/Chatham"):
            sid = manager.add_schedule("discord-1", 111, 999, "stand up", "0 9 * * *")
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "Europe/London"):
            later = manager.add_schedule("discord-1", 111, 999, "tea", "30m")
        with sqlite3.connect(self.db_path) as c:
            zones = dict(c.execute("SELECT id, timezone FROM schedules"))
        self.assertEqual(zones, {sid: "Pacific/Chatham", later: "Europe/London"})
        trigger = manager.scheduler.add_job.call_args_list[0].kwargs["trigger"]
        self.assertEqual(str(trigger.timezone), "Pacific/Chatham")
        listed = {s["id"]: s["timezone"] for s in manager.list_schedules("discord-1")}
        self.assertEqual(listed, zones)
        self.assertEqual({s["id"]: s["timezone"] for s in manager.list_all_schedules()}, zones)

    def test_nine_oclock_there_across_daylight_saving(self):
        from datetime import datetime, timezone as tz
        manager, module = self.manager()
        trigger = manager._parse_trigger("0 9 * * *", "America/Chicago")
        # US daylight saving begins at 2am on Sunday 8 March 2026: the 9am on
        # the 7th is still standard time, the 9am on the 9th is daylight time.
        winter = trigger.get_next_fire_time(None, datetime(2026, 3, 6, 16, 0, tzinfo=tz.utc))
        summer = trigger.get_next_fire_time(None, datetime(2026, 3, 8, 16, 0, tzinfo=tz.utc))
        self.assertEqual(winter.astimezone(tz.utc).hour, 15)    # 9am CST
        self.assertEqual(summer.astimezone(tz.utc).hour, 14)    # 9am CDT
        self.assertEqual((winter.hour, summer.hour), (9, 9))

    def test_restored_in_the_zone_it_was_made_in(self):
        import fritz_utils
        manager, module = self.manager()
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "Asia/Tokyo"):
            manager.add_schedule("discord-1", 111, 999, "stand up", "0 9 * * *")
        manager.scheduler.reset_mock()
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "UTC"):
            manager.start()
        restored = [c.kwargs["trigger"] for c in manager.scheduler.add_job.call_args_list
                    if c.kwargs.get("id") != "_internal_wal_checkpoint"]
        self.assertEqual([str(t.timezone) for t in restored], ["Asia/Tokyo"])

    def test_a_table_made_before_gains_the_column_and_its_rows_keep_the_hosts_zone(self):
        with sqlite3.connect(self.db_path) as c:
            c.execute("""CREATE TABLE schedules (id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                         channel_id INTEGER NOT NULL, guild_id INTEGER, prompt TEXT NOT NULL,
                         schedule_expr TEXT NOT NULL, description TEXT, created_at TEXT NOT NULL)""")
            c.execute("INSERT INTO schedules VALUES ('old00001','discord-1',111,999,'ping','0 9 * * *',NULL,"
                      "'2024-01-01T00:00:00+00:00')")
        manager, module = self.manager()
        with sqlite3.connect(self.db_path) as c:
            columns = [r[1] for r in c.execute("PRAGMA table_info(schedules)")]
        self.assertEqual(columns[-2:], ["timezone", "ping"])
        self.assertIsNone(manager.list_schedules("discord-1")[0]["timezone"])
        self.assertIs(manager.list_schedules("discord-1")[0]["ping"], False)
        manager.start()
        trigger = next(c.kwargs["trigger"] for c in manager.scheduler.add_job.call_args_list
                       if c.kwargs.get("id") == "old00001")
        self.assertEqual(str(trigger.timezone), str(CronTrigger(hour=9).timezone), "the host's, as before")
        # Whatever SCHEDULE_TIMEZONE says now (a zone neither host has).
        import fritz_utils
        manager.scheduler.reset_mock()
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "Pacific/Chatham"):
            manager.start()
        trigger = next(c.kwargs["trigger"] for c in manager.scheduler.add_job.call_args_list
                       if c.kwargs.get("id") == "old00001")
        self.assertEqual(str(trigger.timezone), str(CronTrigger(hour=9).timezone))
        # And made again (another start): the column is there already.
        self.manager()

    def test_a_zone_this_host_doesnt_know_falls_back_to_the_hosts_and_says_so(self):
        manager, module = self.manager()
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, created_at, "
                      "timezone) VALUES ('mars0001','discord-1',111,999,'ping','0 9 * * *','now','Mars/Olympus')")
        with self.assertLogs("scheduler", level="ERROR") as logs:
            manager.start()
        trigger = next(c.kwargs["trigger"] for c in manager.scheduler.add_job.call_args_list
                       if c.kwargs.get("id") == "mars0001")
        self.assertEqual(str(trigger.timezone), str(CronTrigger(hour=9).timezone))
        self.assertIn("Mars/Olympus", logs.output[0])
        # And it is listed in the zone it fires in.
        listed = next(s for s in manager.list_schedules("discord-1") if s["id"] == "mars0001")
        self.assertEqual(module.zone_of(listed), "the host's zone")

    def test_an_interval_in_a_zone_this_host_doesnt_know_is_no_error(self):
        manager, module = self.manager()
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, created_at, "
                      "timezone) VALUES ('int00001','discord-1',111,999,'ping','30m','now','Mars/Olympus')")
        with self.assertNoLogs("scheduler", level="ERROR"):
            manager.start()
        self.assertIn("int00001", {c.kwargs.get("id") for c in manager.scheduler.add_job.call_args_list})

    def test_a_bad_expression_in_an_unknown_zone_is_not_said_to_fire(self):
        manager, module = self.manager()
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, created_at, "
                      "timezone) VALUES ('bad00002','discord-1',111,999,'ping','INVALID','now','Mars/Olympus')")
        with self.assertLogs("scheduler", level="WARNING") as logs:
            manager.start()
        said = "; ".join(logs.output)
        self.assertNotIn("fires in the host", said)
        self.assertIn("Could not restore schedule bad00002", said)

    def test_a_bad_expression_is_not_blamed_on_its_zone(self):
        manager, module = self.manager()
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, created_at, "
                      "timezone) VALUES ('bad00001','discord-1',111,999,'ping','INVALID','now','America/Chicago')")
        with self.assertLogs("scheduler", level="WARNING") as logs:
            manager.start()
        said = "; ".join(logs.output)
        self.assertNotIn("doesn't know", said)
        self.assertIn("bad00001", said)
        self.assertNotIn("bad00001", {c.kwargs.get("id") for c in manager.scheduler.add_job.call_args_list})

    def test_fritz_says_a_crons_zone_too(self):
        import agent_tools
        manager = MagicMock()
        manager.list_schedules.return_value = [
            {"id": "abc", "schedule": "0 9 * * *", "description": "", "prompt": "stand up", "timezone": "Asia/Tokyo"}]
        said = agent_tools.make_list_schedules_tool("discord-1", manager).invoke({})
        self.assertIn("every `0 9 * * *` (Asia/Tokyo) → stand up", said)

    def test_when_says_a_crons_zone(self):
        import scheduler
        self.assertEqual(scheduler.when({"schedule": "0 9 * * *", "timezone": "America/Chicago"}),
                         "every `0 9 * * *` (America/Chicago)")
        self.assertEqual(scheduler.when({"schedule": "0 9 * * *", "timezone": None}),
                         "every `0 9 * * *` (the host's zone)")
        self.assertEqual(scheduler.when({"schedule": "30m", "timezone": "America/Chicago"}), "every `30m`")
        self.assertEqual(scheduler.when({"schedule": "0 9 * * *", "timezone": "Mars/Olympus"}),
                         "every `0 9 * * *` (the host's zone)", "a zone this host can't load isn't the one it fires in")


class TestAReminderSaysWhetherItIsPrivate(RunTaskCase):
    """plans/15-guild-wars-2.md, G5: a scheduled turn is private only when
    every sink that may deliver it is: a DM, or a desk. Guild Wars 2's gate
    goes by it."""

    async def turn(self, channel=None, *, gone=False, desks=0):
        import discord
        import companion_api
        manager, module = self._manager()
        if gone:
            manager.bot.get_channel.return_value = None
            manager.bot.fetch_channel = AsyncMock(side_effect=self._discord_error(discord.NotFound, 404))
        else:
            sent_channel = self._channel()
            if channel is not None:
                channel.send = sent_channel.send
            manager.bot.get_channel.return_value = channel or sent_channel
        with patch.object(companion_api, "desks_of", lambda identity: desks), \
                patch.object(companion_api, "deliver_reminder", lambda identity, text, sid: desks), \
                (self.assertLogs("scheduler", level="WARNING") if gone
                 else self.assertNoLogs("scheduler", level="ERROR")):
            ask = await self._run(manager, module)
        return ask.call_args.kwargs

    async def test_a_guild_channel_is_not(self):
        said = await self.turn()
        self.assertEqual((said["surface"], said["private"]), ("scheduler", False))
        said = await self.turn(desks=1)
        self.assertIs(said["private"], False, "the desk too, but the channel is everyone's")

    async def test_a_dm_or_a_desk_alone_is(self):
        import discord
        said = await self.turn(MagicMock(spec=discord.DMChannel), desks=1)
        self.assertEqual((said["surface"], said["private"]), ("scheduler", True))
        said = await self.turn(gone=True, desks=1)       # the channel is gone: warned of
        self.assertIs(said["private"], True)

    def test_each_sink_says(self):
        import discord
        import scheduler
        sink = scheduler.DiscordChannelSink(MagicMock(), 1)
        self.assertFalse(sink.private, "not ready, no channel: not private")
        sink.channel = MagicMock(spec=discord.TextChannel)
        self.assertFalse(sink.private)
        sink.channel = MagicMock(spec=discord.DMChannel)
        self.assertTrue(sink.private)
        self.assertIs(scheduler.CompanionSink.private, True)


class TestAReminderGoesWhereverItCan(RunTaskCase):
    """Plan 14 PR 14: through each sink that can take it, the Discord channel
    first (as before), then every desk connected as its owner."""

    def desks(self, count=1):
        import companion_api
        sent = []
        p1 = patch.object(companion_api, "desks_of", lambda identity: count if identity == "discord-1" else 0)
        p2 = patch.object(companion_api, "deliver_reminder",
                          lambda identity, text, sid: sent.append((identity, text, sid)) or count)
        for p in (p1, p2):
            p.start()
            self.addCleanup(p.stop)
        return sent

    async def test_to_the_channel_and_then_the_desk(self):
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = channel
        sent = self.desks()
        with self.assertLogs("scheduler", level="INFO") as logs:
            await self._run(manager, module, answer="Time for tea, sir.")
        self.assertEqual(self._said(channel), ["Time for tea, sir."])
        self.assertEqual(sent, [("discord-1", "Time for tea, sir.", "sid1")])
        self.assertIn("delivered to discord, desk", "; ".join(logs.output))

    async def test_to_the_desk_alone_when_the_channel_is_gone(self):
        import discord
        manager, module = self._manager()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(side_effect=self._discord_error(discord.NotFound, 404))
        sent = self.desks()
        with self.assertLogs("scheduler", level="WARNING"):
            ask = await self._run(manager, module, answer="Stand up, sir.")
        ask.assert_called_once()
        self.assertEqual(sent, [("discord-1", "Stand up, sir.", "sid1")])

    async def test_and_with_no_bot_at_all(self):
        manager, module = self._manager()
        manager.bot = None
        sent = self.desks()
        with self.assertNoLogs("scheduler", level="ERROR"):
            await self._run(manager, module, answer="Stand up, sir.")
        self.assertEqual([s[1] for s in sent], ["Stand up, sir."])

    async def test_a_desk_that_connects_while_the_turn_runs_gets_it(self):
        import discord
        import companion_api
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = channel   # the turn runs for the channel
        desks = [0]
        sent = []

        def answering(*a, **k):
            desks[0] = 1          # a desk connects mid-turn
            return {"text": "Late, sir.", "image_paths": []}

        with patch.object(companion_api, "desks_of", lambda identity: desks[0]), \
                patch.object(companion_api, "deliver_reminder", lambda identity, text, sid: sent.append(text) or desks[0]):
            await self._run(manager, module, ask=MagicMock(side_effect=answering))
        self.assertEqual(sent, ["Late, sir."])

    async def test_nowhere_to_go_is_not_run(self):
        import discord
        manager, module = self._manager()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(side_effect=self._discord_error(discord.NotFound, 404))
        self.desks(count=0)
        with self.assertLogs("scheduler", level="WARNING") as logs:
            ask = await self._run(manager, module)
        ask.assert_not_called()
        self.assertIn("nowhere to go", "; ".join(logs.output))

    async def test_its_owner_as_linked(self):
        """A desk linked to the Discord user (IDENTITY_LINKS) is that user."""
        manager, module = self._manager()
        manager.bot = None
        seen, delivered = [], []
        import companion_api
        linked = patch.object(module, "resolve_identity", lambda uid: "discord-owner" if uid == "discord-1" else uid)
        counted = patch.object(companion_api, "desks_of", lambda identity: seen.append(identity) or 1)
        sent = patch.object(companion_api, "deliver_reminder", lambda identity, text, sid: delivered.append(identity) or 1)
        with linked, counted, sent:
            await self._run(manager, module)
        self.assertEqual((seen, delivered), (["discord-owner"], ["discord-owner"]))

    async def test_a_sink_that_fails_leaves_the_others(self):
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = channel
        channel.send.side_effect = RuntimeError("discord fell over")
        sent = self.desks()
        with self.assertLogs("scheduler", level="ERROR"):
            await self._run(manager, module, answer="Still, sir.")
        self.assertEqual([s[1] for s in sent], ["Still, sir."])

    async def test_a_sink_that_fails_to_get_ready_is_left_out(self):
        manager, module = self._manager()
        manager.bot.get_channel.side_effect = RuntimeError("cache exploded")
        sent = self.desks()
        with self.assertLogs("scheduler", level="ERROR"):
            ask = await self._run(manager, module, answer="Still, sir.")
        ask.assert_called_once()
        self.assertEqual([s[1] for s in sent], ["Still, sir."])

    def test_the_discord_sink_comes_first(self):
        import scheduler
        manager = scheduler.ScheduleManager.__new__(scheduler.ScheduleManager)
        manager.bot = MagicMock()
        self.assertEqual([s.name for s in manager._sinks(4242)], ["discord", "desk"])


class TestAOneOffReminderIsSaid(RunTaskCase):
    """Its words, as he wrote them when he set it, with no turn that answers
    them; and again until they are through."""

    async def say(self, channel, *, late=timedelta(0), mention=None, desks=0, bot=True, **quick):
        import companion_api
        manager, module = self._manager()
        manager.bot = manager.bot if bot else None
        if bot:
            manager.bot.get_channel.return_value = channel
        ask = MagicMock()
        self.shown = []
        with patch.dict(sys.modules, {"mister_fritz": MagicMock(ask_stuff=ask)}), \
                patch.object(companion_api, "deliver_reminder", lambda identity, text, sid: self.shown.append(text) or desks), \
                patch.object(companion_api, "desks_of", lambda identity: desks), \
                patch.multiple(module, **{"POST_AGAIN_S": 0.01, **quick}):
            await manager._say("sid1", "discord-1", 4242, "It is time to stretch your legs.", mention,
                               datetime.now(timezone.utc) - late)
        ask.assert_not_called()
        manager._let_go.assert_called_once_with("sid1")

    async def test_as_it_was_written_and_to_a_desk_too(self):
        channel = self._channel()
        await self.say(channel, desks=1)
        self.assertEqual(self._said(channel), ["It is time to stretch your legs."])
        self.assertEqual(self.shown, ["It is time to stretch your legs."])
        await self.say(None, desks=1, bot=False)
        self.assertEqual(self.shown, ["It is time to stretch your legs."])

    async def test_it_mentions_who_asked(self):
        channel = self._channel()
        await self.say(channel, mention=77)
        self.assertEqual(self._said(channel), ["<@77> It is time to stretch your legs."])

    async def test_a_late_one_says_when_it_was_for(self):
        channel = self._channel()
        await self.say(channel, late=timedelta(hours=2), desks=1)
        [said] = self._said(channel)
        self.assertRegex(said, r"^It is time to stretch your legs\.\n\n\(This was for <t:\d+:F>\.\)$")
        self.assertNotIn("<t:", self.shown[0])
        self.assertIn("(This was for ", self.shown[0])

    async def test_again_until_the_network_is_back_and_the_desk_has_it_once(self):
        """As it is on a PC just woken."""
        import discord
        channel = self._channel()
        channel.send.side_effect = [OSError("no route"), self._discord_error(discord.DiscordServerError, 503), None]
        with self.assertLogs("scheduler", "INFO") as logs:
            await self.say(channel, desks=1)
        self.assertEqual(channel.send.await_count, 3)
        self.assertEqual(len(self.shown), 1)
        self.assertIn("trying again", logs.output[0])
        self.assertIn("delivered to desk, discord", logs.output[-1])

    async def test_nor_is_the_channel_found_at_first(self):
        import companion_api  # noqa: F401
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(side_effect=[OSError("no route"), channel])
        with patch.object(module, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            await manager._say("sid1", "discord-1", 4242, "Tea.", None, datetime.now(timezone.utc))
        self.assertEqual(self._said(channel), ["Tea."])

    async def test_what_a_schedule_had_him_do_is_sent_again_too_and_not_done_again(self):
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        channel.send.side_effect = [OSError("no route"), None]
        with patch.object(module, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            ask = await self._run(manager, module)
        ask.assert_called_once()
        self.assertEqual(self._said(channel), ["the reminder"] * 2)

    async def test_what_is_there_already_is_not_said_again_nor_anybody_mentioned_again(self):
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        parts = ["a" * 1900, "b" * 1900, "c" * 1900]
        channel.send.side_effect = [None, OSError("no route"), OSError("no route"), None, None]
        with patch.object(module, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            await self._run(manager, module, answer="\n".join(parts), mention=77)
        said = self._said(channel)
        self.assertEqual([one.strip()[-1] for one in said], ["a", "b", "b", "b", "c"])
        self.assertEqual(["<@77>" in one for one in said], [True] + [False] * 4)
        # Discord takes a message with the nonce of one it has for the same.
        nonces = [c.kwargs["nonce"] for c in channel.send.await_args_list]
        self.assertEqual((len(set(nonces)), nonces[1], nonces[2]), (3, nonces[3], nonces[3]))

    async def test_a_dm_not_found_yet_costs_a_schedule_nothing(self):
        """discord.py keeps no DM he hasn't written in, so it is asked for
        each time: with the network not back yet, that day's run was gone."""
        manager, module = self._manager()
        channel = self._channel()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(side_effect=[OSError("no route"), OSError("no route"), channel])
        with patch.object(module, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            ask = await self._run(manager, module)
        ask.assert_called_once()
        self.assertEqual(self._said(channel), ["the reminder"])
        manager.bot.fetch_channel = AsyncMock(side_effect=OSError("no route"))
        with patch.multiple(module, POST_AGAIN_S=0.01, POST_FOR_S=0.05), self.assertLogs("scheduler", "WARNING"):
            ask = await asyncio.wait_for(self._run(manager, module), 5)
        ask.assert_not_called()

    async def test_a_desk_isnt_kept_waiting_for_it(self):
        import companion_api
        manager, module = self._manager()
        channel, shown = self._channel(), []
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(side_effect=[OSError("no route"), OSError("no route"), channel])
        with patch.object(companion_api, "deliver_reminder", lambda who, text, sid: shown.append(text) or 1), \
                patch.object(companion_api, "desks_of", lambda who: 1), \
                patch.object(module, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            ask = await self._run(manager, module)
        ask.assert_called_once()
        self.assertIs(ask.call_args.kwargs["private"], False, "it may be a channel's, for all he knows")
        self.assertEqual((shown, self._said(channel)), (["the reminder"], ["the reminder"]))

    async def test_not_where_he_is_refused(self):
        import discord
        for refused in (self._discord_error(discord.Forbidden, 403), self._discord_error(discord.NotFound, 404)):
            channel = self._channel()
            channel.send.side_effect = refused
            with self.assertLogs("scheduler", "ERROR"):
                await self.say(channel)
            channel.send.assert_awaited_once()

    async def test_what_a_schedule_had_him_do_is_not_tried_for_ever(self):
        manager, module = self._manager()
        manager.bot.get_channel.return_value = channel = self._channel()
        channel.send.side_effect = OSError("no route")
        with patch.multiple(module, POST_AGAIN_S=0.01, POST_FOR_S=0.05), self.assertLogs("scheduler", "ERROR"):
            await asyncio.wait_for(self._run(manager, module), 5)
        self.assertGreater(channel.send.await_count, 1)


class TestAOneOffReminderIsKept(unittest.IsolatedAsyncioTestCase):
    """One set on Discord was in memory alone: gone if he was started again
    before its moment, and nobody told. On the real scheduler and store."""

    async def asyncSetUp(self):
        import companion_api
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.addCleanup(_unlink_db, self.db_path)
        self.module = _make_manager(self.db_path)[1]
        self.shown = []
        for stub in (patch.object(companion_api, "desks_of", lambda identity: 0),
                     patch.object(companion_api, "show_reminder", lambda who, text, sid: self.shown.append((who, text)) or True),
                     patch.object(self.module, "POST_AGAIN_S", 0.01)):
            stub.start()
            self.addCleanup(stub.stop)
        self.channel = MagicMock(guild=None, send=AsyncMock())
        self.manager = self.brain()

    def brain(self, discord=True):
        """He is started, again perhaps."""
        manager = self.module.ScheduleManager(MagicMock() if discord else None)
        if discord:
            manager.bot.get_channel.return_value = self.channel
        self.addCleanup(lambda: manager.scheduler.running and manager.stop())
        return manager

    def kept(self):
        return [s["prompt"] for s in self.manager.list_all_schedules()]

    def said(self):
        return [c.args[0] for c in self.channel.send.await_args_list]

    def was_for(self, sid, at):
        with sqlite3.connect(self.db_path) as c:
            c.execute("UPDATE schedules SET schedule_expr = ? WHERE id = ?", ("once " + at.isoformat(timespec="seconds"), sid))

    async def until(self, what):
        for _ in range(300):
            if what():
                return
            await asyncio.sleep(0.01)
        self.fail("it never came to that")

    async def test_over_a_restart(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(180), "Take the cake out.", mention=77)
        before = self.manager.scheduler.get_job(sid)
        again = self.brain()
        again.start(desk_only=True)
        self.assertIsNone(again.scheduler.get_job(sid), "it has no channel to go to yet")
        again.start()
        job = again.scheduler.get_job(sid)
        self.assertEqual((job.func.__name__, job.args[:5]), ("_say", (sid, "discord-1", 4242, "Take the cake out.", 77)))
        self.assertLess(abs(job.next_run_time - before.trigger.run_date), timedelta(seconds=1))
        self.assertEqual(job.args[5], job.next_run_time)
        self.assertIsNone(job.misfire_grace_time)

    async def test_one_that_fell_due_meanwhile_comes_late_and_once(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        at = datetime.now(timezone.utc) - timedelta(hours=9)
        self.was_for(sid, at)
        again = self.brain()
        again.start()
        await self.until(lambda: not self.kept())
        self.assertEqual(self.said(), [f"Tea.\n\n(This was for <t:{int(at.timestamp())}:F>.)"])
        self.brain().start()
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.said()), 1)

    async def test_one_set_before_the_schedules_start_is_not_booked_again(self):
        """Discord hands him messages before on_ready is done: it may even
        have been posted, and not let go yet."""
        self.manager.start(desk_only=True)
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        self.was_for(sid, datetime.now(timezone.utc))
        self.manager.scheduler.remove_job(sid)
        self.manager.start()
        self.assertIsNone(self.manager.scheduler.get_job(sid))

    async def test_without_discord_it_comes_at_the_desk(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea at <t:1798131600:t>.")
        self.was_for(sid, datetime.now(timezone.utc))
        self.brain(discord=False).start()
        await self.until(lambda: not self.kept())
        [(who, text)] = self.shown
        self.assertEqual((who, self.said()), ("discord-1", []))
        # In words there, as only Discord shows its times.
        self.assertRegex(text, r"^Tea at Thursday 24 December.* at \d\d:\d\d \(.+\)\.$")

    async def say(self, sid):
        await asyncio.wait_for(self.manager._say(sid, "discord-1", 4242, "Tea.", None, datetime.now(timezone.utc)), 5)

    async def test_until_it_is_posted_however_long_he_has_no_network(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        kept = []
        self.channel.send.side_effect = lambda *a, **k: kept.append(self.kept()) or (_ for _ in ()).throw(OSError("no route"))
        with patch.multiple(self.module, POST_FOR_S=0.03, POST_LATER_S=0.05), self.assertLogs("scheduler", "WARNING"):
            going = asyncio.create_task(self.say(sid))
            await self.until(lambda: len(kept) >= 6)
            self.channel.send.side_effect = None
            await going
        self.assertEqual((set(map(tuple, kept)), self.kept()), ({("Tea.",)}, []))

    async def test_a_refusal_that_passes_is_not_the_last_word(self):
        """Too many at once, or his token changed: the reminder was let go of
        unposted. Finding its channel may meet them too."""
        import discord
        for status in (401, 408, 429):
            for finding in (False, True):
                with self.subTest(status=status, finding=finding):
                    sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
                    self.channel.send = AsyncMock()
                    self.manager.bot.get_channel.return_value = None if finding else self.channel
                    no = RunTaskCase._discord_error(discord.HTTPException, status)
                    first = AsyncMock(side_effect=[no, self.channel if finding else None])
                    self.manager.bot.fetch_channel = first
                    if not finding:
                        self.channel.send = first
                    with self.assertLogs("scheduler", "WARNING"):
                        await self.say(sid)
                    self.assertEqual((first.await_count, self.said(), self.kept()), (2, ["Tea."] * (1 if finding else 2), []))

    async def test_nor_after_it_is_cancelled_or_forgotten(self):
        for take_away in (lambda sid: self.manager.remove_schedule(sid, "discord-1"),
                          lambda sid: self.manager.remove_all_for_user("discord-1")):
            sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
            self.channel.send = AsyncMock(side_effect=OSError("no route"))
            with self.assertLogs("scheduler", "WARNING"):
                going = asyncio.create_task(self.say(sid))
                await self.until(lambda: self.channel.send.await_count)
                self.assertTrue(take_away(sid))
                self.channel.send.side_effect = None
                tries = self.channel.send.await_count
                await going
            self.assertEqual(self.channel.send.await_count, tries)

    async def test_one_refused_is_let_go(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        self.channel.send.side_effect = RunTaskCase._discord_error(__import__("discord").Forbidden, 403)
        with self.assertLogs("scheduler", "ERROR"):
            await self.say(sid)
        self.assertEqual(self.kept(), [])

    async def test_one_posted_whose_row_wont_go_is_not_posted_again(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        real, tries = self.manager._let_go, []

        def locked_twice(which):
            tries.append(which)
            if len(tries) < 3:
                raise sqlite3.OperationalError("database is locked")
            real(which)

        with patch.object(self.manager, "_let_go", locked_twice), self.assertLogs("scheduler", "ERROR"):
            await self.say(sid)
        self.assertEqual((len(tries), self.said(), self.kept()), (3, ["Tea."], []))

    async def test_one_that_cant_be_looked_up_is_posted_all_the_same(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.")
        broken = MagicMock(side_effect=sqlite3.OperationalError("database is locked"))
        with patch.object(self.module.sqlite3, "connect", broken), self.assertLogs("scheduler", "WARNING"):
            self.assertIs(self.manager._is_kept(sid), True)


class TestWhatFellDueWhileThePcSlept(unittest.IsolatedAsyncioTestCase):
    """On the real scheduler, as a PC that wakes finds it: the job is in the
    store and its moment is past. A second past it, each was dropped."""

    async def asyncSetUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.addCleanup(_unlink_db, self.db_path)
        self.module = _make_manager(self.db_path)[1]
        self.manager = self._fresh()

    def _fresh(self):
        manager = self.module.ScheduleManager(MagicMock())
        manager._say, manager._run_task = AsyncMock(), AsyncMock()
        return manager

    async def _wakes(self, manager, schedule_id, asleep: timedelta):
        """The PC wakes `asleep` after the job's moment."""
        if not manager._started:
            manager.start()
        self.addCleanup(manager.stop)
        manager.scheduler.modify_job(schedule_id, next_run_time=datetime.now(timezone.utc) - asleep)
        for _ in range(20):
            await asyncio.sleep(0.01)

    async def test_a_reminder_comes_however_late(self):
        sid = self.manager.schedule_once(4242, "discord-1", in_minutes(5), "Tea.", mention=7)
        before = datetime.now(timezone.utc)
        await self._wakes(self.manager, sid, timedelta(days=2))
        self.manager._say.assert_awaited_once()
        *said, at = self.manager._say.await_args.args
        self.assertEqual(said, [sid, "discord-1", 4242, "Tea.", 7])
        self.assertAlmostEqual((at - before).total_seconds(), 300, delta=5, msg="and when it was for")

    async def test_what_repeats_runs_once_if_not_long_after(self):
        # Of the day's own time, the next is half a day off: with one that fell
        # due while it slept, that one runs, as it should.
        far = datetime.now(ZoneInfo(self.module.fritz_utils.SCHEDULE_TIMEZONE)) + timedelta(hours=12)
        for expr in (f"0 {far.hour} * * *", "1m"):
            for restored in (False, True):
                for asleep, runs in ((timedelta(hours=2), 1), (timedelta(hours=5), 0)):
                    with self.subTest(expr=expr, restored=restored, asleep=asleep):
                        manager = self._fresh()
                        manager.start()
                        sid = manager.add_schedule("discord-1", 4242, None, "the news", expr)
                        if restored:
                            manager.stop()
                            manager = self._fresh()
                        await self._wakes(manager, sid, asleep)
                        # What repeats each minute has one that isn't late, too.
                        self.assertEqual(manager._run_task.await_count, 1 if expr == "1m" else runs)
                        manager.remove_schedule(sid, "discord-1")


NOON = datetime(2026, 12, 24, 17, 0, tzinfo=timezone.utc)   # a Thursday, 12:00 in New York


class TestWhenAReminderAtTheDeskIsFor(unittest.TestCase):
    """The clock time they named, made a moment in code (plan 22)."""

    def setUp(self):
        import fritz_utils
        import scheduler
        self.scheduler = scheduler
        p = patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/New_York")
        p.start()
        self.addCleanup(p.stop)

    def test_the_next_time_it_is_that(self):
        for at, day, clock in (
            ("15:00", 24, "15:00"), ("3:00 PM", 24, "15:00"), ("3pm", 24, "15:00"), (" At 3 pm ", 24, "15:00"),
            ("15:00:30", 24, "15:00"),
            ("09:00", 25, "09:00"),      # gone today: tomorrow's
            ("12:00", 25, "12:00"),      # this very moment is not to come
            ("today 15:00", 24, "15:00"), ("tonight 8:00 PM", 24, "20:00"),
            ("tomorrow 15:00", 25, "15:00"), ("Tomorrow at 9 am", 25, "09:00"), ("tomorrow, 09:00", 25, "09:00"),
            ("friday 09:00", 25, "09:00"), ("on wednesday 09:00", 30, "09:00"),
            ("thursday 15:00", 24, "15:00"), ("thursday 09:00", 31, "09:00"),
            ("2026-12-28 09:00", 28, "09:00"), ("2026-12-28T09:00", 28, "09:00"),
            ("2027-02-28 09:00", 28, "09:00"),
            ("14:00", 24, "14:00"), ("07:00", 25, "07:00"), ("03:00", 25, "03:00"), ("0:30", 25, "00:30"),
            ("10:00", 25, "10:00"), ("3:00 am", 25, "03:00"),
        ):
            with self.subTest(at=at):
                found = self.scheduler.next_time(at, NOON)
                self.assertEqual(found.utcoffset(), timedelta(0))
                self.assertEqual(f"{found.astimezone(ZoneInfo('America/New_York')):%d %H:%M}", f"{day} {clock}")

    def test_one_in_either_half_of_the_day_is_asked_about(self):
        """"3:00" was three in the morning, whoever asked for it at noon."""
        for at in ("3:00", "at 3:00", "tomorrow 9:00", "today 5:15", "friday 5:15", "2026-12-28 9:00", "3:00:00"):
            clock = at.split()[-1]
            with self.subTest(at=at), self.assertRaises(ValueError) as why:
                self.scheduler.next_time(at, NOON)
            self.assertEqual(str(why.exception), f"{clock} is in the morning and in the afternoon: \"{clock} AM\" or \"{clock} PM\", "
                                                 "whichever they mean, and ask them if you can't tell. It is 12:00 now")

    def test_tonight_is_the_evening_and_the_small_hours_after_it(self):
        half_past_midnight = NOON + timedelta(hours=12, minutes=30)
        for now, at, day, clock in (
            (NOON, "tonight 8:00", 24, "20:00"), (NOON, "tonight at 08:00", 24, "20:00"), (NOON, "tonight 5:15", 24, "17:15"),
            (NOON, "tonight 11:30", 24, "23:30"), (NOON, "tonight 20:00", 24, "20:00"), (NOON, "tonight 8pm", 24, "20:00"),
            (NOON, "tonight 12:00", 25, "00:00"), (NOON, "tonight 12:30", 25, "00:30"), (NOON, "tonight 12:00 AM", 25, "00:00"),
            (NOON, "tonight 00:00", 25, "00:00"), (NOON, "tonight 1:00", 25, "01:00"), (NOON, "tonight 2 am", 25, "02:00"),
            (NOON - timedelta(hours=2), "tonight 12:00 PM", 24, "12:00"),
            (half_past_midnight, "tonight 2:00", 25, "02:00"), (half_past_midnight, "tonight 8:00", 25, "20:00"),
            (half_past_midnight, "tonight 12:00", 26, "00:00"),
        ):
            with self.subTest(now=now, at=at):
                found = self.scheduler.next_time(at, now).astimezone(ZoneInfo("America/New_York"))
                self.assertEqual(f"{found:%d %H:%M}", f"{day} {clock}")
        for at in ("tonight 9 am", "tonight 12:00 PM"):
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "has passed"):
                self.scheduler.next_time(at, NOON)

    def test_one_that_has_passed_or_cant_be_read_is_said(self):
        for at, said in (("today 09:00", self.scheduler.moment(NOON - timedelta(hours=3), "America/New_York") + " has passed"),
                         ("2026-12-01 09:00", "has passed"), ("2026-13-01 09:00", "I don't know the day '2026-13-01'"),
                         ("someday 09:00", "I don't know the day 'someday'"), ("3", "I can't read '3' as a time"),
                         ("25:00", "I can't read '25:00'"), ("in an hour", "I can't read"), ("", "I can't read")):
            with self.subTest(at=at), self.assertRaises(ValueError) as why:
                self.scheduler.next_time(at, NOON)
            self.assertIn(said, str(why.exception))

    def test_with_an_offset_it_is_a_clock_somewhere_else(self):
        """It was refused, and asked again without: hours out."""
        for at in ("2026-12-25 15:00+01:00", " 2026-12-25T15:00:00+01:00 ", "2026-12-25T14:00:00Z", "2026-12-25 09:00-05:00"):
            with self.subTest(at=at):
                found = self.scheduler.next_time(at, NOON)
                self.assertEqual((found, found.tzinfo), (datetime(2026, 12, 25, 14, tzinfo=timezone.utc), timezone.utc))
        with self.assertRaisesRegex(ValueError, r"Thursday 24 December( 2026)? at 09:00 .* has passed"):
            self.scheduler.next_time("2026-12-24 15:00+01:00", NOON)

    def test_by_the_clock_of_another_zone_the_day_is_that_ones_too(self):
        # Noon in New York is two in the morning, the day after, in Tokyo.
        for at, found in (("9:00 AM", (25, 0)), ("today 09:00", (25, 0)), ("tomorrow 09:00", (26, 0)), ("tonight 8:00", (25, 11))):
            with self.subTest(at=at):
                self.assertEqual(self.scheduler.next_time(at, NOON, "Asia/Tokyo"), datetime(2026, 12, *found, tzinfo=timezone.utc))
        with self.assertRaisesRegex(ValueError, "It is 02:00 now"):
            self.scheduler.next_time("3:00", NOON, "Asia/Tokyo")

    def test_a_year_that_isnt_this_one_is_said(self):
        """A model that names the wrong one is told so, and so is the owner."""
        now = datetime.now(ZoneInfo("America/New_York"))
        this = now.replace(month=6, day=15, hour=9, minute=5)
        self.assertEqual(self.scheduler.moment(this, "America/New_York"),
                         f"{this:%A} 15 June at 09:05 (America/New_York)")
        other = this.replace(year=now.year + 1)
        self.assertIn(f" 15 June {now.year + 1} at 09:05", self.scheduler.moment(other, "America/New_York"))

    def test_the_night_the_clocks_change(self):
        """1:30 comes twice on 1 November 2026, and 2:30 not at all on 8
        March 2026, when an hour later is meant."""
        utc = lambda *a: datetime(*a, tzinfo=timezone.utc)   # noqa: E731
        for now, at, found in ((utc(2026, 11, 1, 5, 0), "01:30", utc(2026, 11, 1, 5, 30)),
                               (utc(2026, 11, 1, 6, 10), "01:30", utc(2026, 11, 1, 6, 30)),
                               (utc(2026, 11, 1, 6, 10), "today 01:30", utc(2026, 11, 1, 6, 30)),
                               (utc(2026, 11, 1, 6, 40), "01:30", utc(2026, 11, 2, 6, 30)),
                               (utc(2026, 3, 8, 5, 0), "02:30", utc(2026, 3, 8, 7, 30))):
            with self.subTest(now=now, at=at):
                self.assertEqual(self.scheduler.next_time(at, now), found)

    def test_from_now_unless_told(self):
        found = self.scheduler.next_time("15:00")
        self.assertTrue(timedelta(0) < found - datetime.now(timezone.utc) <= timedelta(days=1, hours=1))

    def test_it_is_read_as_people_do_and_only_it(self):
        once = {"schedule": "once 2006-12-24T20:05:00+00:00", "timezone": "America/New_York"}
        said = "once, Sunday 24 December 2006 at 15:05 (America/New_York)"
        self.assertEqual((self.scheduler.when(once), self.scheduler.as_kept(once)), (said, said))
        self.assertIsNone(self.scheduler.zone_of(once))
        self.assertEqual(self.scheduler.due(once["schedule"]), datetime(2006, 12, 24, 20, 5, tzinfo=timezone.utc))
        self.assertIn("(the host's zone)", self.scheduler.when({**once, "timezone": "Mars/Olympus"}))
        for other in ("30m", "0 9 * * *", "once soon", "once 2026-12-24T20:05:00", "once"):
            with self.subTest(other=other):
                self.assertIsNone(self.scheduler.due(other))
                self.assertEqual(self.scheduler.as_kept({"schedule": other}), other)
        self.assertEqual(self.scheduler.when({"schedule": "30m"}), "every `30m`")


class TestAReminderSetAtTheDesk(unittest.IsolatedAsyncioTestCase):
    """Kept until a desk has shown it, and then gone (plan 22). The desks are
    a number here: companion_api.show_reminder's tests are its own."""

    ME = "desktop-nick-pc"

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, self.scheduler = _make_manager(self.db_path)
        self.addCleanup(self._cleanup)
        import companion_api
        # What each says of a reminder it is sent: whether that is the end of it.
        self.desks, self.shown, self.enough = 1, [], True

        def show(identity, text, schedule_id):
            if self.desks and schedule_id not in [s[2] for s in self.shown]:
                self.shown.append((identity, text, schedule_id))
                return self.enough
            return False

        for p in (patch.object(companion_api, "show_reminder", side_effect=show),
                  patch.object(companion_api, "desks_of", side_effect=lambda identity: self.desks),
                  patch.object(self.scheduler, "DESK_LOOK_S", 0.01)):
            p.start()
            self.addCleanup(p.stop)

    def _cleanup(self):
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.db_path + suffix)
            except OSError:
                pass

    def _in(self, **ago_or_ahead):
        return datetime.now(timezone.utc) + timedelta(**ago_or_ahead)

    def _set(self, at=None, words="Tea, sir.", who=ME):
        return self.manager.remind(who, at or self._in(minutes=5), words)

    def _rows(self):
        return [s["id"] for s in self.manager.list_all_schedules()]

    async def _fires(self, sid, words="Tea, sir.", who=ME):
        await asyncio.wait_for(self.manager._remind(sid, who, 0, words), 5)

    def test_it_is_kept_and_booked_however_late(self):
        at = datetime(2030, 1, 5, 9, 0, tzinfo=ZoneInfo("Europe/Paris"))
        sid = self._set(at)
        with sqlite3.connect(self.db_path) as c:
            row = c.execute("SELECT id, user_id, channel_id, prompt, schedule_expr, timezone FROM schedules").fetchone()
        import fritz_utils
        self.assertEqual(row, (sid, self.ME, 0, "Tea, sir.", "once 2030-01-05T08:00:00+00:00",
                               fritz_utils.SCHEDULE_TIMEZONE))
        call = self.manager.scheduler.add_job.call_args
        self.assertEqual((call.args[0], call.kwargs["args"], call.kwargs["id"]),
                         (self.manager._remind, [sid, self.ME, 0, "Tea, sir."], sid))
        self.assertEqual(call.kwargs["trigger"].run_date, at)
        self.assertIsNone(call.kwargs["misfire_grace_time"])

    async def test_it_is_shown_as_written_and_then_gone(self):
        sid = self._set(self._in(seconds=-1))
        await self._fires(sid)
        self.assertEqual(self.shown, [(self.ME, "Tea, sir.", sid)])
        self.assertEqual(self._rows(), [])

    async def test_it_goes_to_whom_its_desk_is_linked_to(self):
        import fritz_utils
        with patch.dict(fritz_utils.IDENTITY_LINKS, {self.ME: "discord-1"}):
            await self._fires(self._set())
        self.assertEqual(self.shown[0][0], "discord-1")

    async def test_with_no_desk_it_waits_for_one_and_says_so_once(self):
        self.desks = 0
        sid = self._set()
        with self.assertLogs(self.scheduler.logger, "INFO") as logs:
            task = asyncio.create_task(self._fires(sid))
            await asyncio.sleep(0.1)
            self.assertFalse(task.done())
            self.assertEqual(self._rows(), [sid])
            self.desks = 1
            await task
        self.assertEqual([s[2] for s in self.shown], [sid])
        self.assertEqual(sum("it waits for one" in line for line in logs.output), 1)
        self.assertNotIn("Tea", " ".join(logs.output))

    async def test_a_late_one_says_when_it_was_for(self):
        at = self._in(minutes=-3)
        await self._fires(self._set(at))
        import fritz_utils
        self.assertEqual(self.shown[0][1],
                         f"Tea, sir.\n\n(This was for {self.scheduler.moment(at, fritz_utils.SCHEDULE_TIMEZONE)}.)")
        await self._fires(self._set(self._in(seconds=-100)))
        self.assertEqual(self.shown[1][1], "Tea, sir.")

    async def test_one_cancelled_or_forgotten_as_it_waits_never_comes(self):
        for take_away in (lambda sid: self.manager.remove_schedule(sid, self.ME),
                          lambda sid: self.manager.remove_all_for_user(self.ME)):
            self.desks = 0
            sid = self._set()
            task = asyncio.create_task(self._fires(sid))
            await asyncio.sleep(0.05)
            self.manager.scheduler.remove_job.side_effect = LookupError("already run")
            self.assertTrue(take_away(sid))
            self.desks = 1
            await task
            self.assertEqual((self.shown, self._rows()), ([], []))

    async def test_a_failure_is_tried_again(self):
        import companion_api
        real = companion_api.show_reminder.side_effect
        tries = []

        def once_broken(*a, **k):
            tries.append(1)
            if len(tries) == 1:
                raise RuntimeError("a loop closing")
            return real(*a, **k)

        companion_api.show_reminder.side_effect = once_broken
        with self.assertLogs(self.scheduler.logger, "ERROR"):
            await self._fires(self._set())
        self.assertEqual((len(tries), len(self.shown)), (2, 1))

    async def test_one_sent_whose_row_wont_go_is_not_sent_again(self):
        real, tries = self.manager.shown, []

        def locked_once(sid):
            tries.append(sid)
            if len(tries) == 1:
                raise sqlite3.OperationalError("database is locked")
            real(sid)

        with patch.object(self.manager, "shown", locked_once), self.assertLogs(self.scheduler.logger, "ERROR"):
            sid = self._set()
            await self._fires(sid)
        import companion_api
        self.assertEqual((tries, companion_api.show_reminder.call_count, self._rows()), ([sid, sid], 1, []))

    async def test_a_desk_that_will_say_so_is_waited_for(self):
        """Sent, and kept until it is shown: he may be keeping quiet."""
        self.enough = False
        sid = self._set()
        with self.assertNoLogs(self.scheduler.logger, "INFO"):     # it doesn't wait for a desk: there is one
            task = asyncio.create_task(self._fires(sid))
            await asyncio.sleep(0.05)
        self.assertFalse(task.done())
        self.assertEqual((self._rows(), len(self.shown)), ([sid], 1))
        self.manager.shown(sid)
        await task
        self.assertEqual((self._rows(), len(self.shown)), ([], 1))

    def test_only_a_reminder_is_let_go_by_being_shown(self):
        repeats = self.manager.add_schedule(self.ME, 111, 999, "ping", "30m")
        self.manager.shown(repeats)
        self.assertEqual(self._rows(), [repeats])

    async def test_a_restart_keeps_them_and_what_fell_due_comes(self):
        """The real scheduler: one due while he was off, one a moment away,
        one for later; and a schedule that repeats, as ever."""
        late, soon, later = (self._set(self._in(hours=-3), "late"), self._set(self._in(seconds=0.3), "soon"),
                             self._set(self._in(hours=3), "later"))
        repeats = self.manager.add_schedule("discord-1", 111, 999, "ping", "30m")
        with patch.object(self.scheduler, "SCHEDULE_DB", self.db_path):
            again = self.scheduler.ScheduleManager(None)
            with self.assertNoLogs(self.scheduler.logger, "WARNING"):
                again.start()
            self.addCleanup(lambda: again.scheduler.running and again.stop())
            for _ in range(100):
                if len(self.shown) == 2:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual({job.id for job in again.scheduler.get_jobs()},
                             {later, repeats, "_internal_wal_checkpoint"})
            again.stop()
        self.assertEqual([s[2] for s in self.shown], [late, soon])
        self.assertIn("This was for", self.shown[0][1])
        self.assertEqual(self.shown[1][1], "soon")
        self.assertEqual(set(self._rows()), {later, repeats})

    async def test_one_set_before_he_has_logged_in_is_booked_once(self):
        """main_discord serves the desk before its login, which starts the
        scheduler: the reminder is in the store by then, and in the queue."""
        with patch.object(self.scheduler, "SCHEDULE_DB", self.db_path):
            early = self.scheduler.ScheduleManager(None)
            sid = early.remind(self.ME, self._in(hours=1), "Tea, sir.")
            early.start()
            self.addCleanup(lambda: early.scheduler.running and early.stop())
            self.assertEqual([j.id for j in early.scheduler.get_jobs() if j.id == sid], [sid])
            early.stop()

    async def test_the_desks_alone_before_the_login_and_the_rest_after(self):
        """main_discord's two starts: a reminder due comes with no Discord;
        the schedules wait for a channel to post in; and none is booked twice."""
        late, later = self._set(self._in(hours=-1), "late"), self._set(self._in(hours=1), "later")
        repeats = self.manager.add_schedule("discord-1", 111, 999, "ping", "30m")
        with patch.object(self.scheduler, "SCHEDULE_DB", self.db_path):
            manager = self.scheduler.ScheduleManager(None)
            self.addCleanup(lambda: manager.scheduler.running and manager.stop())
            manager.start(desk_only=True)
            ids = lambda: sorted(j.id for j in manager.scheduler.get_jobs())   # noqa: E731
            await asyncio.sleep(0.1)
            self.assertEqual([s[2] for s in self.shown], [late])
            self.assertEqual(ids(), sorted([later, "_internal_wal_checkpoint"]))
            with patch.object(manager, "_book_reminder") as booked:
                manager.start()
            booked.assert_not_called()
            self.assertTrue(manager.scheduler.running)
            self.assertEqual(ids(), sorted([later, repeats, "_internal_wal_checkpoint"]))
            manager.stop()

    def test_they_are_listed_and_dont_count_as_schedules(self):
        import fritz_utils
        for _ in range(fritz_utils.MAX_SCHEDULES_PER_USER + 1):
            self._set()
        self.manager.add_schedule(self.ME, 111, None, "ping", "30m")
        listed = self.manager.list_schedules(self.ME)
        self.assertEqual(len(listed), fritz_utils.MAX_SCHEDULES_PER_USER + 2)
        self.assertTrue(self.scheduler.when(listed[0]).startswith("once, "))
        with self.assertRaises(PermissionError):
            self.manager.remove_schedule(listed[0]["id"], "discord-2")


class TestTheClockIsLookedAt(unittest.TestCase):
    """A PC's sleep isn't counted in a long wait, so none is long."""

    def test_no_wait_is_longer_than_half_a_minute(self):
        import scheduler
        manager = scheduler.ScheduleManager(None)
        loop = manager.scheduler._eventloop = MagicMock()
        for asked, waited in ((3600, 30), (30, 30), (2.5, 2.5), (0, 0)):
            manager.scheduler._start_timer(asked)
            self.assertEqual(loop.call_later.call_args.args, (waited, manager.scheduler.wakeup))
        loop.call_later.reset_mock()
        manager.scheduler._start_timer(None)
        loop.call_later.assert_not_called()


class TestRemovalSurvivesAJobThatIsAlreadyGone(unittest.TestCase):
    """The schedules table and APScheduler's job store can disagree — a
    restart that failed partway, or a job already fired. Removal has to be
    about the row, with the job detached best-effort."""

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, self.sched_mod = _make_manager(self.db_path)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.db_path + suffix)
            except OSError:
                pass

    def test_remove_schedule_still_reports_the_row_it_deleted(self):
        sid = self.manager.add_schedule("discord-1", 111, 4242, "ping", "30m")
        self.manager.scheduler.remove_job.side_effect = Exception("no such job")
        self.assertTrue(self.manager.remove_schedule(sid, "discord-1"))
        self.assertEqual(self.manager.list_schedules("discord-1"), [])

    def test_remove_all_still_counts_the_rows_it_deleted(self):
        self.manager.add_schedule("discord-1", 111, 4242, "a", "30m")
        self.manager.add_schedule("discord-1", 111, 4242, "b", "30m")
        self.manager.scheduler.remove_job.side_effect = Exception("no such job")
        self.manager.scheduler.get_jobs.return_value = []
        self.assertEqual(self.manager.remove_all_for_user("discord-1"), 2)

    def test_a_one_shot_that_vanishes_mid_sweep_is_not_counted(self):
        """The count is what /forget reports, so it must not include a job the
        store refused to remove."""
        job = MagicMock()
        job.id = "oneshot1"
        job.args = ["oneshot1", "discord-1", 4242, "later"]
        self.manager.scheduler.get_jobs.return_value = [job]
        self.manager.scheduler.remove_job.side_effect = Exception("gone")
        self.assertEqual(self.manager.remove_all_for_user("discord-1"), 0)


class TestTheInternalUpkeepJob(unittest.TestCase):
    """The WAL checkpoint and stop() had never run. The checkpoint is the thing
    keeping fritz.db's write-ahead log from growing into hundreds of MB."""

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.manager, self.sched_mod = _make_manager(self.db_path)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self.db_path + suffix)
            except OSError:
                pass

    def _wal_size(self) -> int:
        path = self.db_path + "-wal"
        return os.path.getsize(path) if os.path.exists(path) else 0

    def test_the_checkpoint_truncates_the_write_ahead_log(self):
        """Asserted on the file, not on the log line. The whole point of this
        job is that the WAL stops growing: under WAL mode with heavy writes it
        reaches hundreds of MB before SQLite checkpoints on its own, and a log
        line saying "complete" is equally available to a PRAGMA that truncates
        nothing.

        The writer connection stays open, because the WAL is what a closed
        connection has already checkpointed away.
        """
        writer = sqlite3.connect(self.db_path)
        self.addCleanup(writer.close)
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE IF NOT EXISTS t (x TEXT)")
        writer.executemany("INSERT INTO t VALUES (?)", [("y" * 400,)] * 2000)
        writer.commit()
        self.assertGreater(self._wal_size(), 100_000,
                           "no write-ahead log to checkpoint")

        with self.assertLogs("scheduler", level="INFO") as caught:
            self.manager._wal_checkpoint()

        self.assertEqual(self._wal_size(), 0,
                         "the write-ahead log was not truncated")
        self.assertIn("WAL checkpoint", "; ".join(caught.output))

    def test_the_nights_work(self):
        """All of it, and late when the PC slept through the hour: APScheduler
        drops a job a second late unless it is told not to."""
        self.manager.start()
        (job,) = [c for c in self.manager.scheduler.add_job.call_args_list if c.kwargs.get("id") == "_internal_wal_checkpoint"]
        self.assertEqual((job.args[0], job.kwargs["misfire_grace_time"]), (self.manager._nightly, None))
        with patch.object(self.manager, "_wal_checkpoint") as checkpoint, \
                patch.object(self.sched_mod.cards, "tidy") as decks, \
                patch.object(self.sched_mod.daily_lock, "tidy") as locks, \
                patch.object(self.sched_mod.traces, "tidy") as tidy, \
                patch.object(self.sched_mod.uploads, "sweep") as sweep, \
                patch.object(self.sched_mod.plex_desk, "nightly", side_effect=RuntimeError("odd")) as plex, \
                self.assertLogs("scheduler", level="WARNING") as caught:
            self.manager._nightly()
        for done in (decks, locks, checkpoint, tidy, sweep, plex):
            done.assert_called_once_with()
        self.assertIn("plex: the nightly look at it failed (RuntimeError)", caught.output[0])

    def test_a_checkpoint_failure_is_logged_not_raised(self):
        """It runs from inside APScheduler; raising would only land in its job
        log, and the next run would try again anyway."""
        with patch.object(self.sched_mod.sqlite3, "connect",
                          side_effect=RuntimeError("disk gone")):
            with self.assertLogs("scheduler", level="WARNING") as caught:
                self.manager._wal_checkpoint()      # must not raise
        self.assertIn("disk gone", "; ".join(caught.output))

    def test_a_scheduler_that_refuses_the_upkeep_job_still_starts(self):
        """The checkpoint is upkeep. Failing to register it must not stop the
        schedules themselves from being restored."""
        self.manager.scheduler.add_job.side_effect = [
            Exception("refused"), None]
        with self.assertLogs("scheduler", level="WARNING"):
            self.manager.start()
        self.manager.scheduler.start.assert_called_once()

    def test_stop_shuts_the_scheduler_down_without_waiting(self):
        """Called when on_ready replaces a manager. Waiting would block the
        event loop on whatever job happened to be running."""
        self.manager.stop()
        self.manager.scheduler.shutdown.assert_called_once_with(wait=False)
