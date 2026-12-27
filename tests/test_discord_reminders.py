"""The buttons beneath a one-off reminder (discord_reminders.py; plan 28, F27):
on discord.py's own server, messages and buttons, and the real store, with
Discord itself stood in for."""
import asyncio
import copy
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import companion_api
import discord_reminders
import fritz_utils
import main_discord
import scheduler
from tests.test_discord_client import CHANNEL
from tests.test_discord_events import PROPOSAL as REMINDER, EventCase
from tests.test_discord_polls import ANN, BOB, STEWARD

# As main_discord gave it, before a test stands in for it.
HIS_KEEPER = discord_reminders._keeper
WORDS = "It is time to stretch your legs."
LABELS = ["Done", "In 10 minutes", "In an hour", "Tomorrow at 9"]


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


class ReminderCase(EventCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.shown = []         # on a desk
        for on, name, value in ((scheduler, "SCHEDULE_DB", self.db), (discord_reminders, "_keeper", None),
                                (companion_api, "desks_of", lambda who: 1),
                                (companion_api, "deliver_reminder", lambda who, text, sid: self.shown.append((who, text)) or 1)):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        discord_reminders._answered.clear()
        self.manager = scheduler.ScheduleManager(self.bot)
        self.manager.scheduler = MagicMock()
        discord_reminders.install(self.bot, lambda: self.manager)

    async def send_message(self, _, *, params):
        self.did.append(("send", params.payload))
        self.there[REMINDER] = {**self.his(REMINDER), "content": params.payload["content"], "components": params.payload.get("components") or []}
        return self.there[REMINDER]

    async def comes(self, words=WORDS, *, for_whom=ANN, late=timedelta(0)):
        """One he was asked for falls due."""
        self.did.clear()
        at = datetime.now(timezone.utc) - late
        number = self.manager._keep_once(f"discord-{for_whom}", CHANNEL, words, at, for_whom)
        await self.manager._say(number, f"discord-{for_whom}", CHANNEL, words, for_whom, at)
        self.before = copy.deepcopy(self.there[REMINDER]["components"]) if REMINDER in self.there else None

    def says(self) -> str:
        return self.there[REMINDER]["content"]

    def kept(self) -> list[dict]:
        with sqlite3.connect(self.db) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute("SELECT * FROM schedules ORDER BY created_at")]

    def due(self) -> datetime:
        [row] = self.kept()
        return scheduler.due(row["schedule_expr"])


class TestWhatIsBeneathOne(ReminderCase):
    async def test_the_four(self):
        await self.comes()
        [(_, sent)] = self.did
        self.assertEqual(sent["content"], f"<@{ANN}> {WORDS}")
        [row] = sent["components"]
        self.assertEqual([button["label"] for button in row["components"]], LABELS)
        self.assertEqual({button["custom_id"].rsplit(":")[-1] for button in row["components"]}, {str(ANN)})
        self.assertEqual(self.shown, [(f"discord-{ANN}", WORDS)])

    async def test_none_where_two_messages_hold_it(self):
        """Its words are read off the message again: half of them would come."""
        sent = []
        channel = MagicMock(send=AsyncMock(side_effect=lambda text, **how: sent.append(how)))
        for words, buttons in (("a " * 900, [True]), ("a " * 1500, [False, False])):
            with patch.object(self.bot, "get_channel", return_value=channel):
                await self.comes(words)
            self.assertEqual(["view" in how for how in sent], buttons)
            sent.clear()

    async def test_nor_under_the_rest_of_one_that_was_cut_off(self):
        """The second half goes again by itself, and is one message."""
        sent = []

        async def send(text, **how):
            sent.append("view" in how)
            if len(sent) == 2:
                raise OSError("no route")

        with patch.object(self.bot, "get_channel", return_value=MagicMock(send=send)), \
                patch.object(scheduler, "POST_AGAIN_S", 0.01), self.assertLogs("scheduler", "WARNING"):
            await self.comes("a " * 1500)
        self.assertEqual(sent, [False, False, False])

    async def test_none_under_a_schedule_nor_where_nobody_is_known(self):
        sent = []
        channel = MagicMock(send=AsyncMock(side_effect=lambda text, **how: sent.append(how)))
        for sink in (scheduler.DiscordChannelSink(self.bot, CHANNEL, ANN), scheduler.DiscordChannelSink(self.bot, CHANNEL, None, True)):
            sink.channel = channel
            await sink.deliver(f"discord-{ANN}", WORDS, schedule_id="0a1b2c3d")
        self.assertEqual(["view" in how for how in sent], [False, False])
        self.assertEqual([getattr(sink, "answered", None) for sink in self.manager._sinks(CHANNEL, ANN)], [False, None])

    async def test_in_a_dm_too(self):
        dm = MagicMock(spec=discord.DMChannel, send=AsyncMock())
        with patch.object(self.bot, "get_channel", return_value=dm):
            await self.comes()
        [said] = dm.send.await_args_list
        self.assertEqual(said.args, (WORDS,))
        self.assertEqual([button.item.label for button in said.kwargs["view"].children], LABELS)
        self.assertTrue(said.kwargs["view"].is_finished(), "or its classes would seem to be registered until he is restarted")

    async def test_they_are_there_from_the_start(self):
        """A button nobody was registered for does nothing, without a word."""
        registered = main_discord.client._connection._view_store._dynamic_items
        self.assertIn(discord_reminders.ReminderButton, registered.values())
        with patch.object(main_discord, "schedule_manager", self.manager):
            self.assertIs(HIS_KEEPER(), self.manager, "made after the buttons are")
        for answer in discord_reminders._ANSWERS:
            button = discord_reminders.ReminderButton(answer, 2 ** 64 - 1)
            self.assertEqual([cls for pattern, cls in registered.items() if pattern.fullmatch(button.custom_id)],
                             [discord_reminders.ReminderButton])


class TestAPress(ReminderCase):
    async def test_done(self):
        await self.comes()
        await self.press("Done")
        self.assertEqual((self.says(), self.there[REMINDER]["components"]), (f"-# ✅ Done: {WORDS}", []))
        self.assertEqual((self.kept(), self.told), ([], []))

    async def test_later(self):
        for label, minutes in (("In 10 minutes", 10), ("In an hour", 60)):
            with self.subTest(label):
                self.manager.remove_all_for_user(f"discord-{ANN}")
                discord_reminders._answered.clear()
                await self.comes()
                await self.press(label)
                self.assertLess(abs(self.due() - datetime.now(timezone.utc) - timedelta(minutes=minutes)), timedelta(seconds=20))
                [row] = self.kept()
                self.assertEqual((row["user_id"], row["channel_id"], row["prompt"], row["ping"]), (f"discord-{ANN}", CHANNEL, WORDS, ANN))
                self.assertEqual(self.says(), f"-# 🔔 Put off until <t:{int(self.due().timestamp())}:f>: {WORDS}")
                self.assertEqual(self.there[REMINDER]["components"], [])
                job = self.manager.scheduler.add_job.call_args
                self.assertEqual(job.args[0], self.manager._say)

    async def test_it_comes_again_as_it_was(self):
        """And can be put off again, however often, with nothing added to it."""
        await self.comes("Tea,\n- with milk", late=timedelta(hours=2))
        self.assertIn("(This was for <t:", self.says())
        for _ in range(3):
            await self.press("In an hour")
            [row] = self.kept()
            self.assertEqual(row["prompt"], "Tea,\n- with milk")
            self.assertTrue(self.says().endswith(": Tea, - with milk"), "one line")
            self.manager.remove_all_for_user(f"discord-{ANN}")
            discord_reminders._answered.clear()     # it is another message
            await self.comes(row["prompt"])
            self.assertEqual(self.says(), f"<@{ANN}>\nTea,\n- with milk")

    async def test_only_whom_it_is_for(self):
        await self.comes()
        for who in (BOB, STEWARD):
            await self.press("Done", "In an hour", who=who)
        self.assertEqual(self.told, [(discord_reminders.NOT_YOURS, None)] * 4)
        self.assertEqual((self.says(), self.kept()), (f"<@{ANN}> {WORDS}", []))

    async def test_two_at_once_are_one(self):
        await self.comes()
        await self.press("In an hour", "In an hour", "In 10 minutes", "Done")
        self.assertEqual(len(self.kept()), 1)
        self.assertLess(abs(self.due() - datetime.now(timezone.utc) - timedelta(hours=1)), timedelta(seconds=20))
        self.assertTrue(self.says().startswith("-# 🔔 Put off until "))

    async def test_a_press_discord_never_heard_the_answer_to(self):
        """It is set all the same; the next press says so, and sets no other."""
        await self.comes()
        before = dict(self.there[REMINDER])
        with patch.object(discord.Interaction, "edit_original_response", AsyncMock(side_effect=OSError("no route"))), \
                self.assertLogs("discord_reminders", "WARNING"):
            await self.press("In an hour")
        self.assertEqual((len(self.kept()), self.there[REMINDER]), (1, before))
        await self.press("Done")
        self.assertEqual(len(self.kept()), 1)
        self.assertTrue(self.says().startswith("-# 🔔 Put off until "))

    async def test_one_that_comes_too_late_for_discord_does_nothing(self):
        """They are told there that it failed. It was put off all the same,
        and Done couldn't stop it any more."""
        await self.comes()
        gone = discord.NotFound(MagicMock(status=404, reason="Not Found"), {"code": 10062, "message": "Unknown interaction"})
        with patch.object(discord.InteractionResponse, "defer", AsyncMock(side_effect=gone)), \
                self.assertLogs("discord_reminders", "WARNING"):
            await self.press("In an hour")
        self.assertEqual((self.kept(), self.says()), ([], f"<@{ANN}> {WORDS}"))
        await self.press("Done")
        self.assertEqual((self.kept(), self.says()), ([], f"-# ✅ Done: {WORDS}"))

    async def test_a_busy_fritz_db_holds_nobody_else_up(self):
        await self.comes()
        went_on = []

        def busy(*args, **how):
            loop.call_soon_threadsafe(went_on.append, True)
            deadline = time.monotonic() + 3
            while not went_on and time.monotonic() < deadline:
                time.sleep(0.01)
            raise sqlite3.OperationalError("database is locked")

        loop = asyncio.get_running_loop()
        with patch.object(self.manager, "schedule_once", busy), self.assertLogs("discord_reminders", "WARNING"):
            began = time.monotonic()
            await self.press("In an hour")
        self.assertLess(time.monotonic() - began, 2, "the loop stood still meanwhile")
        self.assertEqual(self.told, [(discord_reminders.NOT_KEPT, None)])

    async def test_what_he_keeps_of_those_answered(self):
        """Not their words, once they are on the message; nor of every one."""
        await self.comes()
        await self.press("In an hour")
        self.assertEqual(discord_reminders._answered, {REMINDER: None})
        await self.press("Done", message={**self.there[REMINDER], "content": WORDS, "components": self.before})
        self.assertTrue(self.says().startswith("-# 🔔 Put off until "), "a press that was on its way")
        with patch.object(discord_reminders, "_MOST_ANSWERED", 2):
            discord_reminders._answered.update({1: None, 2: None})
            del discord_reminders._answered[REMINDER]
            await self.comes()
            await self.press("Done")
        self.assertEqual(list(discord_reminders._answered), [2, REMINDER])

    async def test_one_that_cant_be_kept_stays_as_it_was(self):
        await self.comes()
        with patch.object(self.manager, "schedule_once", side_effect=sqlite3.OperationalError("disk full of legs")), \
                self.assertLogs("discord_reminders", "WARNING") as logs:
            await self.press("In an hour")
        self.assertEqual((self.told, self.says()), ([(discord_reminders.NOT_KEPT, None)], f"<@{ANN}> {WORDS}"))
        self.assertTrue(self.there[REMINDER]["components"], "to be pressed again")
        self.assertNotIn("legs", "".join(logs.output))
        await self.press("In an hour")
        self.assertEqual(len(self.kept()), 1)

    async def test_under_whom_they_are_linked_to(self):
        """As his tool keeps one: it is on that person's desk, and in their list."""
        await self.comes()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {f"discord-{ANN}": "desktop-ann"}):
            await self.press("In an hour")
        [row] = self.kept()
        self.assertEqual((row["user_id"], row["ping"]), ("desktop-ann", ANN))

    async def test_a_long_one_is_cut_in_the_line_alone(self):
        words = "Remember the milk. " * 40
        await self.comes(words)
        await self.press("In 10 minutes")
        self.assertLess(len(self.says()), 260)
        self.assertTrue(self.says().endswith("…"))
        self.assertEqual(self.kept()[0]["prompt"], words.strip())


class TestTomorrowAtNine(ReminderCase):
    def test_which_morning(self):
        """In Chicago, where the case's clock is: six hours behind in winter."""
        for now, then in (("2026-12-27 18:00", "2026-12-28 15:00"),          # noon there: tomorrow
                          ("2026-12-28 05:59", "2026-12-28 15:00"),          # 23:59
                          ("2026-12-28 06:30", "2026-12-28 15:00"),          # 00:30, and still up: the morning to come
                          ("2026-12-28 10:59", "2026-12-28 15:00"),          # 04:59
                          ("2026-12-28 11:00", "2026-12-29 15:00"),          # 05:00, and up already: tomorrow
                          ("2027-03-13 18:00", "2027-03-14 14:00")):         # the clocks go forward that night
            with self.subTest(now=now):
                self.assertEqual(scheduler.at_nine(_utc(now)), _utc(then))

    async def test_the_button(self):
        await self.comes()
        expected = scheduler.at_nine(datetime.now(timezone.utc))
        await self.press("Tomorrow at 9")
        self.assertEqual(self.due(), expected)
        self.assertEqual(self.says(), f"-# 🔔 Put off until <t:{int(expected.timestamp())}:f>: {WORDS}")


class TestItsWords(ReminderCase):
    def test_from_the_message(self):
        for posted, words in ((f"<@{ANN}> Tea.", "Tea."), ("Tea.", "Tea."), (f"<@{ANN}>\nTea.\n\n(This was for <t:1798131600:F>.)", "Tea."),
                              (f"<@{ANN}> Ask <@{BOB}>.", f"Ask <@{BOB}>."), (f"<@{BOB}> Tea.", f"<@{BOB}> Tea."),
                              ("At <t:1798131600:t>.", "At <t:1798131600:t>."),
                              ("(This was for <t:1798131600:F>.) No more.", "(This was for <t:1798131600:F>.) No more.")):
            with self.subTest(posted):
                self.assertEqual(scheduler.words_of(posted, ANN), words)
