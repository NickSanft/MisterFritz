"""/schedule list and /relay status, with a button beside each row (plan 23,
R33): on discord.py itself, down to its requests, and on the real scheduler
and the real relay's store."""
import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import discord

import bot_commands
import discord_answers
import fritz_utils
import relay_store
import scheduler
from stand_ins import as_synced, written
from test_discord_answers import PRESS, DiscordCase, _within

ME, OTHER = "discord-7", "discord-8"
HELP = "/relay block · /relay block-everyone · /relay unblock · /relay status · /relay forget-blocks"
BUTTON = discord.ComponentType.button.value


class ListCase(DiscordCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        for p in (patch.object(scheduler, "SCHEDULE_DB", os.path.join(folder.name, "s.db")),
                  patch.object(relay_store, "SCHEDULE_DB", os.path.join(folder.name, "s.db")),
                  patch.object(relay_store, "_INITIALISED", False),
                  patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"),
                  patch.object(scheduler, "MAX_SCHEDULES_PER_USER", 40),
                  patch("bot_commands.identity_store.record"),
                  patch("bot_commands.audit_log")):
            started = p.start()
            self.addCleanup(p.stop)
        self.audit = started
        self.manager = self.cog.schedule_manager = scheduler.ScheduleManager(None)
        self.manager.start()
        self.addCleanup(self.manager.stop)

    async def open(self, command) -> list[str]:
        """The command is used. What the list says."""
        await command.callback(self.cog, self.interaction())
        return self.says()

    def layout(self) -> list:
        sent = self.sent.get("data") or self.sent
        self.assertIsNone(sent.get("content"), "which Discord refuses beside a layout")
        self.assertEqual(sent["allowed_mentions"]["parse"], [], "nobody is pinged")
        return sent["components"]

    def says(self) -> list[str]:
        return written(self.layout())

    def buttons(self) -> list[tuple]:
        return [(one["label"], one["disabled"]) for one in _within(self.layout()) if one["type"] == BUTTON]

    def ids(self) -> list[str]:
        return [one["custom_id"] for one in _within(self.layout()) if one["type"] == BUTTON]

    async def press(self, *which: str, who="7") -> None:
        """Those buttons, one right after the other."""
        before = asyncio.all_tasks()
        for custom_id in which:
            self.pressed = "99"         # the list, which was his first response
            self.bot._connection._view_store.dispatch_view(BUTTON, custom_id, self.interaction(PRESS, who=who, custom_id=custom_id))
        ours = [task for task in asyncio.all_tasks() - before if "dispatch" in task.get_name()]
        self.assertEqual(len(ours), len(which), "a press nobody answers")
        await asyncio.wait_for(asyncio.gather(*ours), 5)

    def the_list(self) -> bot_commands._Rows:
        [one] = {item.view for items in self.bot._connection._view_store._views.values() for item in items.values()}
        return one

    def assert_fits(self) -> None:
        """What Discord refuses, and the library doesn't say."""
        self.assertLessEqual(len(list(_within(self.layout()))), 40)
        self.assertLessEqual(sum(map(len, self.says())), 4000)
        self.assertTrue(all(self.says()), "no piece of text is empty")


class TestSchedules(ListCase):
    def add(self, prompt="the weather", every="1h", who=ME, **more) -> str:
        return self.manager.add_schedule(who, 444, None, prompt, every, **more)

    def left(self) -> list[str]:
        return [s["prompt"] for s in self.manager.list_schedules(ME)]

    async def test_none(self):
        await self.cog.schedule_list.callback(self.cog, self.interaction())
        self.assertEqual(self.screen, [self.shown("You have no scheduled tasks. Use `/schedule add` to create one.", alone=True)])

    async def test_as_it_is_sent(self):
        first, second = self.add(), self.add("tea", "0 9 * * *", description="Tea")
        self.add("not mine", who=OTHER)
        title, one, two = await self.open(self.cog.schedule_list)
        self.assertEqual(title, "### Your scheduled tasks")
        self.assertRegex(one, rf"^`{first}` · every `1h`\nNext: <t:\d+:F> \(<t:\d+:R>\)\nthe weather$")
        self.assertRegex(two, rf"^`{second}` · every `0 9 \* \* \*` \(America/Chicago\) — Tea\nNext: .*\ntea$")
        self.assertEqual(self.buttons(), [("Remove", False)] * 2)
        flags = discord.MessageFlags._from_value(self.sent["data"]["flags"])
        self.assertTrue(flags.ephemeral and flags.components_v2)
        self.assertFalse([custom_id for custom_id in self.ids() if first in custom_id or second in custom_id])

    async def test_a_press_removes_that_one_and_leaves_it_in_its_place(self):
        for prompt in "abc":
            made = self.add(prompt, ping=7)
        title, one, two, three = await self.open(self.cog.schedule_list)
        first, second, _ = self.ids()
        await self.press(second)
        self.assertEqual(self.left(), ["a", "c"])
        self.assertEqual(self.requests[1:], ["POST callback", "PATCH @original"])
        self.assertEqual(self.buttons(), [("Remove", False), ("Removed", True), ("Remove", False)])
        gone = two.split("\n")
        self.assertEqual(self.says(), [title, one, f"Removed: {gone[0]}\nMentions you each time.\nb", three], "with what it takes to set it again")
        self.assertEqual(self.ids()[:2], [first, second], "or one pressed since would be answered by nobody")
        self.assertIsNone(self.manager.scheduler.get_job(gone[0].split("`")[1]))
        self.assertIsNotNone(self.manager.scheduler.get_job(made))

    async def test_two_at_once_and_one_twice(self):
        for prompt in "abc":
            self.add(prompt)
        await self.open(self.cog.schedule_list)
        first, second, _ = self.ids()
        with patch.object(self.manager, "remove_schedule", wraps=self.manager.remove_schedule) as removed:
            await self.press(first, second, first)
            self.assertEqual(removed.call_count, 2)
        self.assertEqual(self.left(), ["c"])
        self.assertEqual(self.buttons(), [("Removed", True), ("Removed", True), ("Remove", False)])

    async def test_one_that_went_elsewhere_is_removed_too(self):
        made = self.add()
        await self.open(self.cog.schedule_list)
        self.manager.remove_schedule(made, ME)
        await self.press(*self.ids())
        self.assertEqual(self.buttons(), [("Removed", True)])

    async def test_nothing_is_listened_for_once_all_are_gone(self):
        self.add("a"), self.add("b")
        await self.open(self.cog.schedule_list)
        first, second = self.ids()
        view = self.the_list()
        await self.press(first)
        self.assertFalse(view.is_finished())
        await self.press(second)
        self.assertTrue(view.is_finished())
        self.assertEqual(self.bot._connection._view_store._views, {})

    async def test_what_fails_is_said_and_the_row_stays(self):
        self.add()
        await self.open(self.cog.schedule_list)
        [button] = self.ids()
        with patch.object(self.manager, "remove_schedule", side_effect=OSError("disk")), self.assertLogs("bot_adapters", "ERROR"):
            await self.press(button)
        self.assertEqual(self.requests[1:], ["POST callback", "POST t"])
        self.assertTrue(self.screen[-1]["alone"])
        await self.press(button)
        self.assertEqual((self.left(), self.buttons()), ([], [("Removed", True)]), "and can be pressed again")

    async def test_a_change_discord_refuses_doesnt_undo_it(self):
        self.add("a"), self.add("b")
        await self.open(self.cog.schedule_list)
        first, second = self.ids()
        self.refuses = [None, OSError("no net")]
        with self.assertLogs("bot_commands", "INFO"):
            await self.press(first)
        self.assertEqual(self.left(), ["b"])
        await self.press(first)
        self.assertEqual(self.buttons(), [("Removed", True), ("Remove", False)], "and the next press shows it")
        self.refuses = [None, OSError("no net")]
        with self.assertLogs("bot_commands", "INFO"):
            await self.press(second)
        await self.press(second)
        self.assertEqual((self.left(), self.buttons()), ([], [("Removed", True)] * 2), "on the last of them too")

    async def test_it_is_theirs_alone(self):
        self.add()
        await self.open(self.cog.schedule_list)
        await self.press(*self.ids(), who="8")
        self.assertEqual((self.left(), self.screen[-1]), (["the weather"], self.shown("This list isn't yours.", alone=True)))

    async def test_after_ten_minutes_the_buttons_are_withdrawn(self):
        """While Discord still lets him: fifteen after the last press."""
        for i in range(14):
            self.add(str(i) + "p" * 900)
        await self.open(self.cog.schedule_list)
        view = self.the_list()
        self.assertLess(view.timeout, 900)
        opened = view.origin
        await self.press(self.ids()[0])
        self.assertIsNot(view.origin, opened)
        self.assertIs(view.origin.type, discord.InteractionType.component)
        await view.on_timeout()
        self.assertEqual(self.requests[-1], "PATCH @original")
        self.assertEqual(self.buttons(), [("Removed", True)] + [("Remove", True)] * 11)
        self.assertEqual(self.says()[-1], "The buttons have stopped working. Ask for the list again to have them back.")
        self.assert_fits()

    async def test_one_or_two_are_shown_whole(self):
        """1,500 characters are what /schedule add takes."""
        self.add("p" * 1500), self.add("q" * 1500, ping=7)
        _, one, two = await self.open(self.cog.schedule_list)
        self.assertTrue(one.endswith("\n" + "p" * 1500) and two.endswith("\n" + "q" * 1500))
        self.assert_fits()

    async def test_those_with_no_row_say_what_they_are(self):
        for i in range(12):
            self.add()
        plain, labelled = self.add("feed\nthe cat " + "p" * 200), self.add("tea", description="Tea")
        *_, rest = await self.open(self.cog.schedule_list)
        start = f"`{plain}` · every `1h` — feed the cat pp"
        self.assertRegex(rest, rf"to find them: {start}p+…, `{labelled}` · every `1h` — Tea$")

    async def test_however_many_and_however_long(self):
        discord_answers.learn(as_synced(self.bot))
        for count in (30, 13, 12, 6, 1):        # of which each round removes as many as eleven
            for s in self.manager.list_schedules(ME):
                self.manager.remove_schedule(s["id"], ME)
            for i in range(count):
                self.add(f"{i} " + "p" * 1400, "*/5,*/7 9 * * mon,wed,fri", description="d" * 100, ping=7)
            with self.subTest(count=count):
                _, *rows = await self.open(self.cog.schedule_list)
                self.assert_fits()
                self.assertEqual(len(self.buttons()), min(count, 12))
                self.assertTrue(all("Next: <t:" in row and ">)\nMentions" in row and "pppp" in row for row in rows[:12]), rows)
                self.assertEqual(len(rows), min(count, 13))
                if count > 12:
                    ids = [s["id"] for s in self.manager.list_schedules(ME)[12:]]
                    self.assertRegex(rows[12], rf"^And {count - 12} more, which have no button here; start typing in </schedule remove:\d+> "
                                               rf"to find them: `{ids[0]}` · every ")
                    self.assertEqual((rows[12].count("` · every"), rows[12].endswith(" …")), (6, True) if count == 30 else (1, False))
                await self.press(*self.ids()[:11])
                self.assert_fits()


class TestBlocks(ListCase):
    def block(self, number=8, label=None, who=ME) -> None:
        relay_store.block(who, number if number == relay_store.BLOCK_EVERYONE else f"discord-{number}", label=label)

    def left(self) -> list[str]:
        return relay_store.list_blocks(ME)

    async def test_none(self):
        await self.cog.relay_status.callback(self.cog, self.interaction())
        self.assertEqual(self.screen, [self.shown(
            "You are not blocking anyone. Anyone who shares a server with you and me can send you a message through me.\n" + HELP, alone=True)])

    async def test_as_it_is_sent(self):
        self.block(888888888888, label="@mal_ · Mal")
        self.block(99, label="<@99>")
        self.block("*")
        self.block(77, who=OTHER)
        says = await self.open(self.cog.relay_status)
        self.assertEqual(says, ["You are refusing messages from:", "**Everyone**, whether by name or not", "@mal\\_ · Mal", "<@99>", HELP])
        self.assertEqual(self.buttons(), [("Unblock", False)] * 3)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        self.assertTrue(discord.MessageFlags._from_value(self.sent["flags"]).components_v2)
        self.assertNotIn("888888888888", str(self.sent), "nor whom a row is, but as they were shown")

    async def test_while_the_relay_is_off(self):
        self.block()
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            says = await self.open(self.cog.relay_status)
            self.assertRegex(says[0], r"(?s)^The relay is switched off here.*\nYou are refusing messages from:$")
            await self.press(*self.ids())
        self.assertEqual(self.left(), [])

    async def test_a_press_lifts_that_one(self):
        self.block(88, label="@mal_ · Mal")
        self.block("*")
        await self.open(self.cog.relay_status)
        everyone, mal = self.ids()
        await self.press(everyone)
        self.assertEqual(self.left(), ["discord-88"])
        self.audit.assert_called_with("relay_unblock", user_id=ME, kind="everyone")
        self.assertEqual(self.says()[1:3], ["Your block on everyone is lifted. Anyone you blocked by name is still blocked.", "@mal\\_ · Mal"])
        await self.press(mal, mal)
        self.assertEqual(self.left(), [])
        self.assertEqual(self.audit.call_count, 2, "once for each, however quickly it is pressed again")
        self.audit.assert_called_with("relay_unblock", user_id=ME, kind="person")
        self.assertEqual(self.says()[2], "@mal\\_ · Mal may send you messages through me again.")
        self.assertEqual(self.buttons(), [("Unblocked", True)] * 2)

    async def test_a_press_is_answered_before_the_pool_is_waited_for(self):
        """It can be full for minutes; three seconds is all Discord gives."""
        self.block()
        await self.open(self.cog.relay_status)

        async def full(*_):
            self.assertEqual(self.requests[-1], "POST callback")
            raise OSError("full")
        with patch.object(bot_commands, "run_blocking", AsyncMock(side_effect=full)) as asked, self.assertLogs("bot_adapters", "ERROR"):
            await self.press(*self.ids())
        asked.assert_awaited_once()
        self.audit.assert_not_called()
        self.assertEqual(self.left(), ["discord-8"])

    async def test_however_many_and_however_long(self):
        for i in range(300):
            self.block(10 ** 17 + i, label="@" + "_" * 32 + " · " + "*" * 64)
        discord_answers.learn(as_synced(self.bot))
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            says = await self.open(self.cog.relay_status)
        self.assert_fits()
        self.assertEqual(len(self.buttons()), 12)
        more = says[-1].split("\n")[0]
        self.assertRegex(more, r"^And 288 more, which have no button here; start typing in </relay unblock:\d+> to find them: @(\\_){32} · ")
        self.assertTrue(more.endswith("\\* …"), "whole names, and that there are others")
        await self.press(*self.ids()[:11])
        await self.the_list().on_timeout()
        self.assert_fits()


if __name__ == "__main__":
    unittest.main()
