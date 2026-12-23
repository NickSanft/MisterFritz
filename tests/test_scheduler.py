import asyncio
import os
import sqlite3
import tempfile
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger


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
        with self.assertRaises(ValueError) as ctx:
            mgr.add_schedule("user1", 111, 999, "p3", "1h")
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


class TestAOneShotCanBeCancelledAndForgotten(unittest.TestCase):
    """`schedule_once` deliberately does not persist - a reminder that missed
    its moment should not fire on the next boot - so the APScheduler job store
    is a one-shot's only record.

    `remove_schedule` only ever read the schedules table, so it returned False
    for every id `schedule_message` handed out: Fritz confirmed a reminder and
    then denied it existed. `/forget schedules` missed them for the same
    reason, leaving the prompt booked and still due to fire.

    These tests use a real (unstarted) AsyncIOScheduler rather than the
    MagicMock the rest of this file uses, because the behaviour under test IS
    the job store: pending jobs are visible to get_job/get_jobs/remove_job,
    and the owner is args[1] exactly as schedule_once writes it.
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
        return self.manager.schedule_once(4242, owner, minutes, prompt)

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

    def test_a_job_with_no_identifiable_owner_is_not_claimed(self):
        """Reporting it as somebody else's would assert an owner there is no
        evidence for, so it is reported the way an absent id is."""
        self.manager.scheduler.add_job(
            lambda _only_arg: None, trigger=self.sched_mod.DateTrigger(
                run_date=self.sched_mod.datetime.now(self.sched_mod.timezone.utc)
                + self.sched_mod.timedelta(minutes=5)),
            args=["orphan"], id="orphan")
        self.assertFalse(self.manager.remove_schedule("orphan", self.OWNER))
        self.assertIsNotNone(self.manager.scheduler.get_job("orphan"))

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

    def test_a_persisted_job_is_not_counted_twice(self):
        """remove_all_for_user detaches the persisted jobs before sweeping the
        store, so the sweep must not find them again."""
        self.manager.add_schedule(self.OWNER, 111, 4242, "ping", "30m")
        self.assertEqual(self.manager.remove_all_for_user(self.OWNER), 1)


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
        return manager, scheduler

    @staticmethod
    def _channel():
        channel = MagicMock()
        status = MagicMock()
        status.edit = AsyncMock()
        channel.send = AsyncMock(return_value=status)
        return channel, status

    @staticmethod
    def _discord_error(cls, status: int):
        response = MagicMock()
        response.status = status
        return cls(response, {"code": 0, "message": "no"})

    async def _run(self, manager, scheduler_module, *, answer="the reminder",
                   raises=None, ask=None):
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
                await manager._run_task("sid1", "discord-1", 4242, "stand up")
        return ask


class TestAReminderFiresIntoWhateverTheChannelIsNow(RunTaskCase):
    async def test_a_channel_the_cache_has_lost_is_fetched(self):
        """get_channel only sees what is cached, and a bot restarted since the
        schedule was made has nothing cached."""
        manager, module = self._manager()
        channel, status = self._channel()
        manager.bot.get_channel.return_value = None
        manager.bot.fetch_channel = AsyncMock(return_value=channel)
        await self._run(manager, module)
        manager.bot.fetch_channel.assert_awaited_once_with(4242)
        status.edit.assert_awaited_once()
        self.assertIn("the reminder", status.edit.await_args.kwargs["content"])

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
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        with self.assertLogs("scheduler", level="ERROR"):
            await self._run(manager, module, raises=RuntimeError("ollama is down"))
        said = status.edit.await_args.kwargs["content"]
        self.assertIn("failed", said)
        self.assertIn("ollama is down", said)

    async def test_an_empty_answer_still_posts_something(self):
        manager, module = self._manager()
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        await self._run(manager, module, answer="")
        self.assertIn("No response generated",
                      status.edit.await_args.kwargs["content"])

    async def test_a_long_answer_is_chunked_across_follow_up_sends(self):
        """Discord refuses anything over 2000 characters, and the placeholder
        can only hold the first chunk."""
        manager, module = self._manager()
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        await self._run(manager, module, answer="y" * 4500)
        first = status.edit.await_args.kwargs["content"]
        self.assertEqual(len(first), 2000)
        # The placeholder send is call one; the rest are the extra chunks.
        extra = [c.args[0] for c in channel.send.await_args_list[1:]]
        self.assertEqual(len(first) + sum(len(c) for c in extra), 4500)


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
        self.assertEqual(columns[-1], "timezone")
        self.assertIsNone(manager.list_schedules("discord-1")[0]["timezone"])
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
            sent_channel, _ = self._channel()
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
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        sent = self.desks()
        with self.assertLogs("scheduler", level="INFO") as logs:
            await self._run(manager, module, answer="Time for tea, sir.")
        self.assertEqual(status.edit.await_args.kwargs["content"], "Time for tea, sir.")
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
        channel, status = self._channel()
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

    async def test_discords_placeholder_goes_up_before_the_turn(self):
        manager, module = self._manager()
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        self.desks(count=0)
        seen = []

        def answering(*a, **k):
            seen.append(channel.send.await_count)
            return {"text": "Tea, sir.", "image_paths": []}

        await self._run(manager, module, ask=MagicMock(side_effect=answering))
        self.assertEqual(seen, [1], "the placeholder was up when the turn ran")
        self.assertIn("Running scheduled task", channel.send.await_args_list[0].args[0])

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
        channel, status = self._channel()
        manager.bot.get_channel.return_value = channel
        status.edit = AsyncMock(side_effect=RuntimeError("discord fell over"))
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
        ):
            with self.subTest(at=at):
                found = self.scheduler.next_time(at, NOON)
                self.assertEqual(found.utcoffset(), timedelta(0))
                self.assertEqual(f"{found.astimezone(ZoneInfo('America/New_York')):%d %H:%M}", f"{day} {clock}")

    def test_one_that_has_passed_or_cant_be_read_is_said(self):
        for at, said in (("today 09:00", self.scheduler.moment(NOON - timedelta(hours=3), "America/New_York") + " has passed"),
                         ("2026-12-01 09:00", "has passed"), ("2026-13-01 09:00", "I don't know the day '2026-13-01'"),
                         ("someday 09:00", "I don't know the day 'someday'"), ("3", "I can't read '3' as a time"),
                         ("25:00", "I can't read '25:00'"), ("in an hour", "I can't read"), ("", "I can't read")):
            with self.subTest(at=at), self.assertRaises(ValueError) as why:
                self.scheduler.next_time(at, NOON)
            self.assertIn(said, str(why.exception))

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

    def test_a_delay_under_the_minimum_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.manager.schedule_once(4242, "discord-1", 0, "now please")
        self.assertIn("at least", str(caught.exception))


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
