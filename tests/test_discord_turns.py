"""Stopping him on Discord (plan 23, R7): the button on the answer he is
writing, and taking back the message that asked for it. The turn is
main_discord's own; only the agent and Discord are stand-ins."""
import asyncio
import contextlib
import re
import threading
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord

import discord_status
import discord_turns
import main_discord
from discord_turns import NOT_THEIRS, NOTHING_TO_STOP, STOPPING, StopButton
from ollama_recovery import OllamaAway
from tests import test_discord_commands

ASKED, SHOWN, ASKER, OTHER = 700, 701, 4242, 5151


def _voice_note():
    """Whose message and client these are; by its own name here, its tests
    would be run again."""
    return test_discord_commands.TestAVoiceNoteThatCouldNotBeReadSaysSo()


def _gone():
    return discord.NotFound(MagicMock(status=404, reason="Not Found"), {"code": 10008, "message": "Unknown Message"})


class TurnCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.shown = []             # what the placeholder said, in turn
        self.button = None          # what is beneath it now
        self.said = "The tide is high, "
        self.thinks = threading.Event()
        self.go_on = threading.Event()      # he comes to his answer by himself
        self.addCleanup(self.go_on.set)
        self.asked = MagicMock()
        self.ctx = _voice_note()._message(content="how is the tide", audio=False)
        self.ctx.id = ASKED

        async def edit(content=None, view=discord.utils.MISSING, **_):
            if self.placeholder.delete.await_count:
                raise _gone()
            self.shown.append(content)
            if view is not discord.utils.MISSING:
                self.button = view

        async def send(content=None, view=None, **_):
            self.shown.append(content)
            self.button = view
            return self.placeholder
        self.placeholder = MagicMock(id=SHOWN, channel=self.ctx.channel, edit=AsyncMock(side_effect=edit), delete=AsyncMock())
        self.ctx.channel.send = AsyncMock(side_effect=send)
        client = _voice_note()._client()
        for on, name, value in ((main_discord, "client", client), (main_discord, "ask_stuff", self.ask_stuff),
                                (main_discord, "_cleanup_temp_files", MagicMock()),
                                (main_discord, "speech_to_text", AsyncMock(return_value="how is the tide")),
                                (main_discord.os, "makedirs", MagicMock()),
                                (main_discord, "_speaker_for", MagicMock(return_value=object())),
                                (main_discord, "_say_it_too", AsyncMock()),
                                (main_discord.workspace_store, "get", MagicMock(return_value=None)),
                                (main_discord.identity_store, "record", MagicMock()),
                                (discord_turns.fritz_utils, "ROOT_USER", "discord-1"),
                                (discord_turns.fritz_utils, "ADMIN_USERS", {"discord-77"}),
                                (discord_status, "LINE", discord_status.StatusLine())):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def ask_stuff(self, message, source, user_id, progress, streaming, *_, cancel_event=None, **__):
        """As mister_fritz's: a stopped turn gives what there was of it."""
        self.asked(message)
        self.progress = progress
        if self.said:
            streaming(self.said, self.said, False)
        self.thinks.set()
        while not self.go_on.wait(0.005):
            if cancel_event.is_set():
                return {"text": f"{self.said}{main_discord.INTERRUPTED_MARK}".strip(), "interrupted": True,
                        "image_paths": [__file__], "own_words": self.said}
        return {"text": "The tide is out.", "own_words": "The tide is out.", "image_paths": []}

    @contextlib.asynccontextmanager
    async def answering(self):
        """While he is at it; and then to the end of it."""
        turn = asyncio.create_task(main_discord.on_message(self.ctx))
        await asyncio.wait_for(asyncio.to_thread(self.thinks.wait), 5)
        try:
            yield
        finally:
            await asyncio.wait_for(turn, 5)
        self.assertEqual(discord_turns._turns, {})

    async def press(self, who=ASKER, name="sam", message=SHOWN):
        interaction = MagicMock(user=MagicMock(id=who), message=MagicMock(id=message))
        interaction.user.name = name
        interaction.response.send_message = AsyncMock()
        interaction.response.edit_message = AsyncMock()
        interaction.response.defer = AsyncMock()
        interaction.followup.send = AsyncMock()
        match = re.fullmatch(StopButton.__discord_ui_compiled_template__, f"fritz:stop:{ASKER}")
        await (await StopButton.from_custom_id(interaction, None, match)).callback(interaction)
        return interaction


class TestTheButton(TurnCase):
    async def test_it_is_there_while_he_thinks_and_gone_with_the_answer(self):
        async with self.answering():
            [item] = self.button.children
            self.assertEqual((item.item.custom_id, item.item.label), (f"fritz:stop:{ASKER}", "Stop"))
            # One with a time of its own wouldn't be there after a restart, and
            # one the library keeps would hide that it isn't known (relay_view).
            self.assertIsNone(self.button.timeout)
            self.assertTrue(self.button.is_finished())
            self.go_on.set()
        self.assertEqual(self.shown[-1], "The tide is out.")
        self.assertIsNone(self.button)

    async def test_whoever_asked_stops_him(self):
        async with self.answering():
            interaction = await self.press()
            interaction.response.defer.assert_awaited_once_with()
        self.assertEqual(self.shown[-1], f"The tide is high,\n\n{main_discord.STOPPED}")
        self.assertIsNone(self.button)
        self.ctx.channel.send.assert_awaited_once()         # and no picture, of a turn cut short
        self.asked.assert_called_once()

    async def test_he_says_that_he_is_stopping(self):
        handler = main_discord.StreamingMessageHandler(self.placeholder, asyncio.get_running_loop(), min_update_interval=0)
        with discord_turns.taking(ASKED, ASKER) as turn:
            turn.shows(handler)
            await handler.update_text("The tide")
            await self.press()
            self.assertTrue(turn.cancel.is_set())
        self.assertEqual(self.shown[-1], f"{STOPPING}\n\nThe tide")

    async def test_a_tools_notice_doesnt_take_its_place(self):
        with patch.object(main_discord.StreamingMessageHandler, "set_status", AsyncMock()) as status:
            async with self.answering():
                self.progress("Consulting the almanac.")
                await self.press()
                self.progress("Consulting the harbour.")
        self.assertEqual([c.args[0] for c in status.await_args_list], [STOPPING, "Consulting the almanac."])

    async def test_before_he_has_said_a_word(self):
        self.said = ""
        async with self.answering():
            await self.press()
        self.assertEqual(self.shown[-1], main_discord.STOPPED_UNSAID)

    async def test_an_admin_may_and_nobody_else(self):
        async with self.answering():
            interaction = await self.press(who=OTHER)
            interaction.response.send_message.assert_awaited_once_with(NOT_THEIRS, ephemeral=True)
            interaction.response.defer.assert_not_awaited()
            self.assertFalse(discord_turns._turns[ASKED].cancel.is_set())
            await self.press(who=77)
        self.assertIn(main_discord.STOPPED, self.shown[-1])

    async def test_a_voice_note_stopped_isnt_said_aloud(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                self.thinks.clear()
                self.ctx.clean_content = self.ctx.content = ""
                self.ctx.attachments = _voice_note()._message().attachments
                async with self.answering():
                    await self.press() if stopped else self.go_on.set()
                self.assertEqual(main_discord._say_it_too.await_count, 1, "only the first")
                self.go_on.clear()

    async def test_one_left_from_before_a_restart(self):
        interaction = await self.press()
        interaction.response.edit_message.assert_awaited_once_with(view=None)
        interaction.followup.send.assert_awaited_once_with(NOTHING_TO_STOP, ephemeral=True)

    async def test_discord_failing_him_still_stops_him(self):
        with discord_turns.taking(ASKED, ASKER) as turn, self.assertLogs("discord_turns", "WARNING"):
            turn.shows(MagicMock(message=self.placeholder, set_status=AsyncMock()))
            interaction = MagicMock(user=MagicMock(id=ASKER), message=MagicMock(id=SHOWN))
            interaction.response.defer = AsyncMock(side_effect=_gone())
            await StopButton(ASKER).callback(interaction)
        self.assertTrue(turn.cancel.is_set())


    async def test_one_turn_isnt_anothers(self):
        with discord_turns.taking(1, ASKER) as one, discord_turns.taking(2, ASKER) as two:
            for turn, shown in ((one, 11), (two, 12)):
                turn.shows(MagicMock(message=MagicMock(id=shown), set_status=AsyncMock()))
            await self.press(message=12)
            self.assertEqual((one.cancel.is_set(), two.cancel.is_set()), (False, True))
            with discord_turns.taking(3, ASKER):
                pass
            self.assertEqual(set(discord_turns._turns), {1, 11, 2, 12}, "the others go on")
        self.assertEqual(discord_turns._turns, {})


class TestNothingIsShownAfterTheEnd(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.message = MagicMock(edit=AsyncMock(), delete=AsyncMock())

    def handler(self, interval=0.0):
        return main_discord.StreamingMessageHandler(self.message, asyncio.get_running_loop(), min_update_interval=interval)

    @contextlib.contextmanager
    def at_once(self):
        """No waiting, but the loop goes round: what is under test may be a
        wait without an end."""
        slept, sleep = [], asyncio.sleep

        async def sleeps(seconds):
            slept.append(seconds)
            await sleep(0)
        with patch.object(asyncio, "sleep", sleeps):
            yield slept

    def edits(self):
        return [c.kwargs["content"] for c in self.message.edit.await_args_list]

    async def test_not_a_word_that_comes_late(self):
        handler = self.handler()
        await handler.final_update("the whole of it")
        await handler.update_text("the whole")
        await handler.set_status("Consulting the almanac.")
        self.assertEqual(self.edits(), ["the whole of it"])

    async def test_nor_one_that_was_waiting_its_turn(self):
        handler = self.handler(interval=0.2)
        handler.last_update_time = time.time()
        waiting = asyncio.create_task(handler.update_text("the who"))
        await asyncio.sleep(0.02)
        await handler.final_update("the whole of it")
        await waiting
        self.assertEqual(self.edits(), ["the whole of it"])

    async def test_nor_in_one_that_was_taken_away(self):
        handler = self.handler()
        await handler.withdraw()
        await handler.update_text("the who")
        self.assertEqual(self.edits(), [])

    async def test_a_lost_connection_doesnt_cost_the_answer(self):
        """aiohttp's, the system's, and one nobody has thought of. An answer
        was never sent, as the last edit waits for the one before it."""
        for lost in (aiohttp.ServerDisconnectedError(), OSError(104, "Connection reset by peer"), TimeoutError(),
                     discord.DiscordServerError(MagicMock(status=503, reason="Service Unavailable"), "?")):
            with self.subTest(type(lost).__name__), self.at_once() as slept, \
                    self.assertLogs("main_discord", "WARNING"):
                self.message.edit = AsyncMock(side_effect=[lost] * 3 + [lost, None])
                handler = self.handler()
                await handler.update_text("the who")
                self.assertEqual(self.message.edit.await_count, handler.MAX_EDIT_ATTEMPTS)
                await asyncio.wait_for(handler.final_update("the whole of it"), 5)
                self.assertEqual(self.edits()[3:], ["the whole of it"] * 2, "and that once more")
                self.assertEqual(slept, [2] * 3)
        self.message.edit = AsyncMock(side_effect=[ZeroDivisionError, None])
        handler = self.handler()
        with self.assertRaises(ZeroDivisionError):
            await handler.update_text("the who")
        await asyncio.wait_for(handler.final_update("the whole of it"), 5)
        self.assertEqual(self.edits()[-1], "the whole of it")

    async def test_and_when_it_stays_lost_that_is_the_end_of_it(self):
        self.message.edit.side_effect = OSError("no route to host")
        with self.at_once() as slept, self.assertLogs("main_discord", "WARNING"):
            await asyncio.wait_for(self.handler().final_update("the whole of it"), 5)
        self.assertEqual((self.message.edit.await_count, slept), (2, [2]))
        # Discord's no is one.
        self.message.edit = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=400, reason="?"), "?"))
        with self.assertLogs("main_discord", "WARNING"):
            await self.handler().final_update("the whole of it")
        self.assertEqual(self.message.edit.await_count, 1)

    async def test_and_its_being_gone_is_no_news(self):
        handler = self.handler()
        self.message.delete.side_effect = _gone()

        async def edit(**_):
            await handler.withdraw()
            raise _gone()
        self.message.edit.side_effect = edit
        with self.assertNoLogs("main_discord", "WARNING"):
            await handler.update_text("the who")
        self.message.delete.assert_awaited_once_with()


class TestRegistration(unittest.TestCase):
    def test_it_is_known_before_he_logs_in(self):
        """On the real client, which has sent nothing: one that isn't is
        invisible until he is started again."""
        registered = main_discord.client._connection._view_store._dynamic_items
        self.assertIs(registered.get(StopButton.__discord_ui_compiled_template__), StopButton)


class TestTheMessageIsTakenBack(TurnCase):
    async def takes_back(self, *ids):
        if len(ids) == 1:
            await main_discord.on_raw_message_delete(types.SimpleNamespace(message_id=ids[0]))
        else:
            await main_discord.on_raw_bulk_message_delete(types.SimpleNamespace(message_ids=set(ids)))

    async def test_he_stops_and_leaves_nothing(self):
        for ids in ((ASKED,), (1, ASKED, 3)):
            with self.subTest(ids=ids):
                self.thinks.clear()
                self.placeholder.delete.reset_mock()
                async with self.answering():
                    await self.takes_back(*ids)
                    self.placeholder.delete.assert_awaited()    # at once, not when he has done
                    shown = list(self.shown)
                self.assertEqual(self.shown, shown, "nothing after it")
                self.ctx.channel.send.assert_awaited_once()
                self.ctx.channel.send.reset_mock()

    async def test_another_message_is_nothing_to_him(self):
        async with self.answering():
            await self.takes_back(12345)
            await self.takes_back(SHOWN)        # his own: he sends the answer anew, as ever
            self.assertFalse(discord_turns._turns[ASKED].cancel.is_set())
            self.go_on.set()
        self.placeholder.delete.assert_not_awaited()
        self.assertEqual(self.shown[-1], "The tide is out.")

    async def test_an_answer_that_is_there_stays(self):
        async def edited(content=None, **_):
            await self.takes_back(ASKED)
            self.shown.append(content)
        async with self.answering():
            self.placeholder.edit.side_effect = edited
            self.go_on.set()
        self.assertEqual(self.shown[-1], "The tide is out.")
        self.placeholder.delete.assert_not_awaited()

    async def test_as_he_listens_to_it(self):
        self.ctx.clean_content = self.ctx.content = ""
        self.ctx.attachments = _voice_note()._message().attachments

        async def listens(_):
            await self.takes_back(ASKED)
            return None                     # which he would say he couldn't make out
        main_discord.speech_to_text.side_effect = listens
        await main_discord.on_message(self.ctx)
        self.ctx.channel.send.assert_not_awaited()
        self.asked.assert_not_called()
        main_discord._cleanup_temp_files.assert_called_once()

    async def test_as_he_begins(self):
        send = self.ctx.channel.send.side_effect

        async def sends(*a, **kw):
            await self.takes_back(ASKED)
            return await send(*a, **kw)
        self.ctx.channel.send.side_effect = sends
        await main_discord.on_message(self.ctx)
        self.placeholder.delete.assert_awaited_once_with()
        self.asked.assert_not_called()
        main_discord._cleanup_temp_files.assert_called_once()

    async def test_when_discord_isnt_there_he_tries_again(self):
        self.placeholder.delete.side_effect = [OSError("connection reset"), None]
        self.placeholder.edit.side_effect = None
        with self.assertLogs("main_discord", "WARNING"):
            async with self.answering():
                await self.takes_back(ASKED)
        self.assertEqual(self.placeholder.delete.await_count, 2)

    async def test_nor_an_error_is_shown(self):
        def fails(*a, **kw):
            self.ask_stuff(*a, **kw)
            raise RuntimeError("no model")
        with patch.object(main_discord, "ask_stuff", fails), self.assertLogs("bot_adapters", "ERROR"):
            async with self.answering():
                await self.takes_back(ASKED)
        self.assertNotIn("no model", str(self.shown))
        self.ctx.channel.send.assert_awaited_once()


class TestATurnThatFails(TurnCase):
    async def test_it_is_told_without_the_button_and_ollama_is_looked_for(self):
        def fails(*a, **kw):
            raise ConnectionError("no model")
        self.ctx.clean_content = self.ctx.content = ""
        self.ctx.attachments = _voice_note()._message().attachments
        with patch.object(main_discord, "ask_stuff", fails), self.assertLogs("bot_adapters", "ERROR"), \
                patch.object(discord_status.LINE, "doubt") as doubt:
            await main_discord.on_message(self.ctx)
        self.assertEqual(len(self.shown), 2)
        self.assertNotIn("nothing whatsoever", self.shown[-1])
        self.assertIsNone(self.button)
        doubt.assert_called_once_with()
        main_discord._say_it_too.assert_not_awaited()
        self.assertEqual(discord_status.LINE.says(), discord_status.READY)

    async def test_without_a_model_he_says_no_more_than_that_he_cannot_think(self):
        """Anybody may be asking: what is wrong at home is his owner's."""
        with patch.object(main_discord, "ask_stuff", side_effect=OllamaAway("refused")), \
                self.assertLogs("bot_adapters", "ERROR"), patch.object(discord_status.LINE, "doubt") as doubt:
            await main_discord.on_message(self.ctx)
        self.assertIn("I cannot think just now", self.shown[-1])
        self.assertNotIn("Ollama", self.shown[-1])
        doubt.assert_called_once_with()

    async def test_his_status_says_he_is_at_it(self):
        async with self.answering():
            self.assertEqual(discord_status.LINE.says(), discord_status.BUSY)
            self.go_on.set()
        self.assertEqual(discord_status.LINE.says(), discord_status.READY)


if __name__ == "__main__":
    unittest.main()
