"""His reminders on the desk's card (plan 28, F14): what comes next and what
came last, out of the real store and the real scheduler, not started."""
import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

from apscheduler.schedulers.asyncio import AsyncIOScheduler

import bells
import fritz_utils
import scheduler
import widgets

ME, ALSO_ME, ANOTHER = "discord-1", "desktop-nick-pc", "discord-2"


def ahead(**by) -> datetime:
    return (datetime.now(timezone.utc) + timedelta(**by)).replace(microsecond=0)


class BellsCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        fd, db = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.told = []
        for p in (patch.object(scheduler, "SCHEDULE_DB", db), patch.object(bells, "_WATCHERS", [self.told.append]),
                  patch.dict(bells._LAST, clear=True), patch.dict(fritz_utils.IDENTITY_LINKS, {ALSO_ME: ME}, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.manager = scheduler.ScheduleManager(None)
        self.manager.scheduler = AsyncIOScheduler(timezone="UTC")

    def card(self, who=ME) -> dict:
        return widgets.bells_payload(who, self.manager).model_dump()


class TestWhatComesNext(BellsCase):
    def test_nothing_does(self):
        self.assertEqual(self.card(), {"next": None, "last": None})

    def test_the_soonest_of_all_that_come_here(self):
        """Whichever account of theirs it was set under, since it comes to
        this desk; and nobody else's."""
        at = ahead(minutes=5)
        self.manager.schedule_once(7, ME, ahead(hours=2), "Later")
        self.manager.remind(ALSO_ME, at, "The **kettle**.\nMind it.")
        self.manager.schedule_once(7, ANOTHER, ahead(minutes=1), "Not theirs")
        self.assertEqual(self.card()["next"], {"at": at.isoformat(), "words": "The kettle. Mind it.", "again": False})
        self.assertEqual(self.card(ANOTHER)["next"]["words"], "Not theirs")
        self.assertEqual(self.card(ALSO_ME)["next"], None, "known by whom it is linked to")

    async def test_a_schedule_by_what_it_is_called(self):
        """Booked as one is once he runs: a job not yet in the store has no
        next moment."""
        self.manager.scheduler.start(paused=True)
        self.addCleanup(self.manager.scheduler.shutdown, wait=False)
        self.manager.add_schedule(ME, 7, None, "Tell me the weather, and what is on", "1h", "The morning round")
        nxt = self.card()["next"]
        self.assertEqual((nxt["words"], nxt["again"]), ("The morning round", True))
        self.assertLess(datetime.fromisoformat(nxt["at"]), ahead(minutes=61))
        sid = self.manager.add_schedule(ME, 7, None, "Tell me the time", "5m")
        self.assertEqual(self.card()["next"]["words"], "Tell me the time")
        self.manager.scheduler.modify_job(sid, next_run_time=ahead(minutes=-1))
        self.assertEqual(self.card()["next"]["words"], "The morning round", "it has run, or won't")

    def test_one_whose_moment_has_passed_is_next_until_it_comes(self):
        """It waits for a desk, for the owner in Quiet mode, or for Discord."""
        self.manager.remind(ME, ahead(minutes=5), "The other")
        sid = self.manager._keep_once(ME, 7, "Late already", ahead(hours=-1))
        self.assertEqual(self.card()["next"]["words"], "Late already")
        self.manager.shown(sid)
        self.assertEqual(self.card()["next"]["words"], "The other")

    def test_its_words_are_short_and_there_are_always_some(self):
        self.manager.remind(ME, ahead(minutes=5), "word " * 60)
        self.assertEqual(len(self.card()["next"]["words"]), widgets.BELL_MAX_CHARS)
        self.manager.remind(ME, ahead(minutes=1), "```\n```")
        self.assertEqual(self.card()["next"]["words"], "A reminder")

    def test_a_time_in_it_is_in_words(self):
        """There is no Discord on the card to show its own way of writing one."""
        self.manager.remind(ME, ahead(minutes=5), f"The train is at {scheduler.stamp(datetime(2026, 12, 28, 9, tzinfo=timezone.utc))}")
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "UTC"):
            self.assertNotIn("<t:", self.card()["next"]["words"])


class TestWhatCameLast(BellsCase):
    def test_one_shown_at_the_desk(self):
        """When it came, and not when it was for: that may be a night ago."""
        self.manager.shown(self.manager._keep_once(ALSO_ME, 7, "The kettle", ahead(hours=-13)))
        last = self.card()["last"]
        self.assertEqual((self.card()["next"], last["words"], last["again"]), (None, "The kettle", False))
        self.assertLess(abs(datetime.fromisoformat(last["at"]) - ahead()), timedelta(seconds=30))
        self.assertIsNone(self.card(ANOTHER)["last"])

    def test_one_cancelled_never_came(self):
        self.manager.remove_schedule(self.manager.remind(ME, ahead(minutes=5), "The kettle"), ME)
        self.assertEqual(self.card(), {"next": None, "last": None})

    async def test_one_posted_on_discord(self):
        at = ahead(seconds=0)
        sid = self.manager._keep_once(ME, 7, "The kettle", at)
        with patch.object(self.manager, "_post", AsyncMock()):
            await self.manager._say(sid, ME, 7, "The kettle", None, at)
        self.assertEqual(self.card()["last"]["words"], "The kettle")

    async def _runs(self, sid, prompt):
        with patch.object(self.manager, "_who_can_take_it", AsyncMock(return_value=([object()], []))), \
                patch.object(self.manager, "_post", AsyncMock()), \
                patch("mister_fritz.ask_stuff", return_value={"text": "All of what he found."}):
            await self.manager._run_task(sid, ME, 7, prompt)

    async def test_a_schedules_by_its_name_and_never_what_he_said(self):
        self.manager.scheduler.start(paused=True)
        self.addCleanup(self.manager.scheduler.shutdown, wait=False)
        sid = self.manager.add_schedule(ME, 7, None, "Tell me the weather", "1h", "The round")
        await self._runs(sid, "Tell me the weather")
        last = self.card()["last"]
        self.assertEqual((last["words"], last["again"]), ("The round", True))
        self.manager.remove_schedule(sid, ME)
        bells._LAST.clear()
        await self._runs(sid, "Tell me the weather")
        self.assertIsNone(self.card()["last"], "removed while he was at it")

    async def test_a_store_that_cant_be_read_costs_the_card_alone(self):
        nowhere = os.path.join(tempfile.gettempdir(), "no such folder", "fritz.db")
        with patch.object(scheduler, "SCHEDULE_DB", nowhere), self.assertLogs("scheduler", "WARNING") as logs:
            await self._runs("sid", "Tell me the weather")
        self.assertIn("for the desk's card", logs.output[-1])
        self.assertIsNone(bells.last(ME))

    def test_it_goes_once_it_is_answered(self):
        bells.rang(ME, bells.Bell(ahead(), "The kettle,\nagain"))
        bells.answered(ME, "Another")
        self.assertIsNotNone(self.card()["last"])
        bells.answered(ME, "The kettle, again")
        self.assertIsNone(self.card()["last"])

    def test_and_with_the_rest_when_they_are_forgotten(self):
        self.manager.shown(self.manager.remind(ME, ahead(minutes=5), "The kettle"))
        self.manager.remind(ME, ahead(minutes=5), "The other")
        self.assertEqual(self.manager.remove_all_for_user(ME), 1)
        self.assertEqual(self.card(), {"next": None, "last": None})


class TestWhoIsTold(BellsCase):
    """companion_api sends the card anew at each."""

    def _tells(self, do, of=ME):
        self.told.clear()
        got = do()
        self.assertEqual(set(self.told), {of} if of else set())
        return got

    def test_of_each_that_is_set_cancelled_shown_or_forgotten(self):
        sid = self._tells(lambda: self.manager.remind(ALSO_ME, ahead(minutes=5), "One"))
        self._tells(lambda: self.manager.shown(sid))
        self._tells(lambda: self.manager.shown(sid), of=None)
        sid = self._tells(lambda: self.manager.schedule_once(7, ME, ahead(minutes=5), "Two"))
        self._tells(lambda: self.manager.remove_schedule(sid, ME))
        self._tells(lambda: self.manager.add_schedule(ANOTHER, 7, None, "Three", "1h"), of=ANOTHER)
        self._tells(lambda: self.manager.remove_all_for_user(ANOTHER), of=ANOTHER)

    async def test_and_as_he_starts_and_one_runs(self):
        self.manager.add_schedule(ME, 7, None, "Three", "1h")
        self.told.clear()
        self.manager.start()
        self.addCleanup(self.manager.stop)
        self.assertEqual(self.told, [ME], "a schedule has a next moment only now")
        self.told.clear()
        with patch.object(self.manager, "_who_can_take_it", AsyncMock(return_value=([], []))):
            await self.manager._run_task("sid", ALSO_ME, 7, "Three")
        self.assertEqual(self.told, [ME], "with nowhere to go, its next moment has changed all the same")

    async def test_and_as_a_run_is_slept_through(self):
        """Told once its next is the one after: nothing else would have the
        card right again."""
        manager = self.manager = scheduler.ScheduleManager(None)
        sid = manager.add_schedule(ALSO_ME, 7, None, "The round", "0 9 * * *")
        manager.start()
        self.addCleanup(manager.stop)
        self.told.clear()
        with patch.object(manager, "_run_task", AsyncMock()) as ran, self.assertLogs("apscheduler", "WARNING"):
            manager.scheduler.modify_job(sid, next_run_time=ahead(hours=-4))
            for _ in range(100):
                await asyncio.sleep(0.02)
                if self.told:
                    break
        ran.assert_not_called()
        self.assertEqual(self.told, [ME])
        self.assertGreater(datetime.fromisoformat(self.card()["next"]["at"]), ahead(seconds=-1))

    def test_one_that_fails_leaves_the_rest_told(self):
        with patch.object(bells, "_WATCHERS", [lambda who: 1 / 0, self.told.append]), self.assertLogs("bells", "ERROR"):
            self._tells(lambda: bells.rang(ME, bells.Bell(ahead(), "One")))
