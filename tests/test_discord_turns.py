"""Stopping him on Discord (plan 23, R7): the button on the answer he is
writing, and taking back the message that asked for it. The turn is
main_discord's own; only the agent and Discord are stand-ins."""
import asyncio
import contextlib
import re
import sqlite3
import threading
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord

import discord_status
import discord_turns
import google_mcp
import main_discord
import mister_fritz
from discord_turns import CALLED_AWAY, NOT_THEIRS, NOTHING_TO_STOP, STOPPING, StopButton
from ollama_recovery import OllamaAway
from tests import test_discord_commands

ASKED, SHOWN, ASKER, OTHER, IN = 700, 701, 4242, 5151, 9000


def _voice_note():
    """Whose message and client these are; by its own name here, its tests
    would be run again."""
    return test_discord_commands.TestAVoiceNoteThatCouldNotBeReadSaysSo()


def _noted():
    with discord_turns._notes() as conn:
        return conn.execute("SELECT message_id, channel_id FROM unfinished_answers ORDER BY message_id").fetchall()


def _forget_notes():
    with discord_turns._notes() as conn:
        conn.execute("DELETE FROM unfinished_answers")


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
        self.ctx.id, self.ctx.channel.id = ASKED, IN
        _forget_notes()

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
                                (discord_turns, "_leaving", False), (mister_fritz, "_leaving", False),
                                (discord_turns, "_answers", {}),
                                (discord_status, "LINE", discord_status.StatusLine(today=lambda: None))):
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

    async def press(self, who=ASKER, name="sam", message=SHOWN, content=main_discord.THINKING):
        interaction = MagicMock(user=MagicMock(id=who), message=MagicMock(id=message, content=content))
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
        """It said that he was thinking for good, once its button had gone."""
        discord_turns._note(SHOWN, IN)
        interaction = await self.press(content=f"{main_discord.THINKING}\n\nThe tide")
        interaction.response.edit_message.assert_awaited_once_with(content=f"The tide\n\n{CALLED_AWAY}", view=None)
        interaction.followup.send.assert_awaited_once_with(NOTHING_TO_STOP, ephemeral=True)
        self.assertEqual(_noted(), [])

    async def test_one_he_was_done_with_as_they_pressed(self):
        """What they pressed under isn't what stands there by now."""
        async with self.answering():
            self.go_on.set()
        interaction = await self.press(content=main_discord.THINKING)
        interaction.response.edit_message.assert_awaited_once_with(view=None)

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
                self.assertEqual(self.edits()[3:], ["the whole of it"] * 2, "and that again")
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
        self.assertEqual((self.message.edit.await_count, slept), (5, [2, 5, 15, 30]))
        # Discord's no is one.
        self.message.edit = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=400, reason="?"), "?"))
        with self.assertLogs("main_discord", "WARNING"):
            await self.handler().final_update("the whole of it")
        self.assertEqual(self.message.edit.await_count, 1)

    def channel_that(self, *does):
        """A channel whose sends each do the next of `does`, and that has what
        got there, by its text or the names and contents of its files."""
        does, self.there, self.nonces = list(does), [], []

        async def send(text=None, files=(), nonce=None, **_):
            self.nonces.append(nonce)
            what = does.pop(0) if does else None
            read = [(f.filename, f.fp.read()) for f in files]
            for file in files:
                file.close()                    # as discord.py, however it went
            if what is not None:
                raise what
            self.there.append(text if text is not None else read)
            return MagicMock(id=len(self.there))
        self.message.channel.send = send

    PIECES = [f"{n} " + "word " * 380 for n in range(1, 5)]
    LOST = (aiohttp.ServerDisconnectedError(), TimeoutError(), OSError(11001, "getaddrinfo failed"),
            discord.DiscordServerError(MagicMock(status=503, reason="Service Unavailable"), "?"))

    async def test_one_piece_that_doesnt_get_through_costs_none_of_the_others(self):
        """The rest of a long answer was dropped, and nobody told."""
        for lost in self.LOST:
            with self.subTest(type(lost).__name__), self.at_once() as slept, self.assertLogs("main_discord", "WARNING"):
                self.channel_that(None, lost, lost, lost, None, None, lost)
                handler = self.handler()
                with patch.object(main_discord, "split_into_chunks", lambda _: self.PIECES):
                    await handler.final_update("all of it", [("cat.png", b"a cat")])
                self.assertEqual(self.there, [*self.PIECES[1:], [("cat.png", b"a cat")]])
                self.assertEqual(slept, [2, 5, 15, 2])
                # The same one again, so that Discord knows it had it.
                self.assertEqual([len(set(part)) for part in (self.nonces[1:5], self.nonces, self.nonces[-2:])], [1, 4, 1])
                self.assertEqual(len(handler.sent), 5)

    async def test_and_where_the_rest_never_does_they_are_told(self):
        no = discord.Forbidden(MagicMock(status=403, reason="Forbidden"), "Missing Permissions")
        for lost, tries in ((self.LOST[0], 5), (no, 1)):
            with self.subTest(type(lost).__name__), self.at_once(), self.assertLogs("main_discord", "WARNING"):
                self.channel_that(None, *[lost] * tries)
                handler = self.handler()
                with patch.object(main_discord, "split_into_chunks", lambda _: self.PIECES):
                    await handler.final_update("all of it", [("cat.png", b"a cat")])
                # Nothing after a gap, as if it were all there.
                # And where it was Discord's no, asking again would bring the same.
                self.assertEqual(self.there, [self.PIECES[1], main_discord.NOT_HERE if lost is no else main_discord.NOT_ALL_OF_IT])
        with self.at_once(), self.assertLogs("main_discord", "WARNING"):
            self.channel_that(*[self.LOST[0]] * 6)
            with patch.object(main_discord, "split_into_chunks", lambda _: self.PIECES):
                await self.handler().final_update("all of it")
            self.assertEqual(self.there, [])

    async def test_told_to_stop_while_he_tries_he_says_so(self):
        """Nor does he come back to it as he next starts: the message it
        begins in was settled."""
        self.channel_that(None, self.LOST[0])
        handler, tries = self.handler(), asyncio.Event()

        async def waits(seconds):
            tries.set()
            await asyncio.Event().wait()
        turn = discord_turns.Turn(1, ASKER)
        turn.shown, turn.answered = handler, True
        with patch.object(discord_turns, "_turns", {1: turn}), patch.object(discord_turns, "_leaving", False), \
                patch.object(main_discord, "split_into_chunks", lambda _: self.PIECES), patch.object(asyncio, "sleep", waits), \
                self.assertLogs("main_discord", "WARNING"):
            sending = asyncio.create_task(handler.final_update("all of it"))
            await asyncio.wait_for(tries.wait(), 5)
            discord_turns.call_away()
            for _ in range(2):
                await discord_turns.last_words()
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)
        self.assertEqual(self.there, [self.PIECES[1], main_discord.NOT_ALL_OF_IT])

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


class TestHeIsToldToStop(TurnCase):
    """The answer under way went on saying that he was thinking for good, and
    he was killed as he finished it for nobody."""

    def setUp(self):
        super().setUp()
        self.stopped = MagicMock(side_effect=lambda: [t.cancel.set() for t in discord_turns._under_way()])
        for name, value in (("stop_turns", self.stopped), ("LEAVE_OFF_S", 5.0)):
            p = patch.object(main_discord, name, value)
            p.start()
            self.addCleanup(p.stop)

    async def test_what_he_had_written_stays_and_says_so(self):
        async with self.answering():
            await main_discord._leave_off()
            self.stopped.assert_called_once_with()
            # Before his client closes, which is next.
            self.assertEqual(self.shown[-1], f"The tide is high,\n\n{CALLED_AWAY}")
        self.assertIsNone(self.button)
        self.assertEqual(_noted(), [])

    async def test_before_a_word_of_it(self):
        self.said = ""
        async with self.answering():
            await main_discord._leave_off()
        self.assertEqual(self.shown[-1], CALLED_AWAY)

    async def test_one_they_had_stopped_themselves_says_that(self):
        async with self.answering():
            await self.press()
            await main_discord._leave_off()
        self.assertEqual(self.shown[-1], f"The tide is high,\n\n{main_discord.STOPPED}")

    async def test_one_that_cant_be_stopped_in_time(self):
        """A model being loaded, or a tool, isn't before it is done."""
        self.stopped.side_effect = None
        began = time.monotonic()
        async with self.answering():
            with patch.object(main_discord, "LEAVE_OFF_S", 0.2):
                await main_discord._leave_off()
            self.assertEqual(self.shown[-1], f"The tide is high, \n\n{CALLED_AWAY}")
            self.assertIsNone(self.button)
            self.go_on.set()
        self.assertLess(time.monotonic() - began, 4)

    async def test_nor_does_discord_hold_him_up(self):
        self.stopped.side_effect = None

        async def never(**_):
            await asyncio.sleep(30)
        async with self.answering():
            self.placeholder.edit.side_effect = never
            with patch.object(main_discord, "LEAVE_OFF_S", 0.1), patch.object(main_discord, "LAST_WORDS_S", 0.2), \
                    self.assertLogs("main_discord", "WARNING") as logs:
                await asyncio.wait_for(main_discord._leave_off(), 3)
            self.placeholder.edit.side_effect = None
            self.go_on.set()
        self.assertIn("called away", logs.output[0])

    async def test_one_asked_as_he_goes(self):
        await main_discord._leave_off()
        async with self.answering():
            next(iter(discord_turns._turns.values())).cancel.set()      # as _under_way does
        self.assertEqual(self.shown[-1], f"The tide is high,\n\n{CALLED_AWAY}")

    async def test_what_each_of_them_is_told(self):
        """One that they stopped, or that is whole and on its way out, isn't
        one he was called away from."""
        def turn(asked, **how):
            turn = discord_turns.Turn(asked, ASKER)
            turn.shown = MagicMock(leave_off=AsyncMock(), more_to_come=False)
            for name, value in how.items():
                setattr(turn, name, value)
            return turn
        under_way, stopped, whole = turn(1), turn(2), turn(3, answered=True)
        stopped.cancel.set()
        with patch.object(discord_turns, "_turns", {1: under_way, 2: stopped, 3: whole}):
            discord_turns.call_away()
            await discord_turns.last_words()
        self.assertEqual([t.called_away for t in (under_way, stopped, whole)], [True, False, True])
        under_way.shown.leave_off.assert_awaited_once_with(CALLED_AWAY)
        stopped.shown.leave_off.assert_not_awaited()
        whole.shown.leave_off.assert_not_awaited()

    async def test_nothing_goes_over_an_answer_that_is_there(self):
        handler = main_discord.StreamingMessageHandler(self.placeholder, asyncio.get_running_loop())
        await handler.final_update("The tide is out.")
        await handler.leave_off(CALLED_AWAY)
        self.assertEqual(self.shown[-1], "The tide is out.")

    async def test_with_nothing_under_way_he_goes_at_once(self):
        began = time.monotonic()
        await main_discord._leave_off()
        self.assertLess(time.monotonic() - began, 1)


class TestWhatHeNeverFinished(TurnCase):
    """Killed, he says nothing: he comes back to it."""

    def setUp(self):
        super().setUp()
        self.there = {}             # what stands in Discord, by message
        self.may_read = True

        async def fetch(message_id):
            if not self.may_read:
                raise discord.Forbidden(MagicMock(status=403, reason="Forbidden"), {"code": 50001, "message": "Missing Access"})
            if message_id not in self.there:
                raise _gone()
            return self.there[message_id]
        self.channel = MagicMock(fetch_message=AsyncMock(side_effect=fetch))
        self.channel.get_partial_message.side_effect = lambda message_id: self.there[message_id]
        self.back = MagicMock()
        self.back.get_partial_messageable.return_value = self.channel

    def left(self, message_id, content, button=True):
        self.there[message_id] = MagicMock(content=content, components=[object()] if button else [], edit=AsyncMock())
        discord_turns._note(message_id, IN)

    async def test_noted_only_while_he_writes_it(self):
        async with self.answering():
            self.assertEqual(_noted(), [(SHOWN, IN)])
            self.go_on.set()
        self.assertEqual(_noted(), [])

    async def test_and_when_its_message_is_taken_back(self):
        async with self.answering():
            await discord_turns.withdrawn(ASKED)
        self.assertEqual(_noted(), [])

    async def test_one_whose_end_discord_wouldnt_take_is_kept(self):
        async with self.answering():
            self.placeholder.edit.side_effect = discord.HTTPException(MagicMock(status=400, reason="Bad"), "no")
            self.go_on.set()
        self.assertEqual(_noted(), [(SHOWN, IN)])

    async def test_he_says_so_as_he_comes_back(self):
        self.left(1, main_discord.THINKING)
        self.left(2, "The tide is high, ")
        await discord_turns.tidy(self.back)
        self.back.get_partial_messageable.assert_called_with(IN)
        self.there[1].edit.assert_awaited_once_with(content=CALLED_AWAY, view=None)
        self.there[2].edit.assert_awaited_once_with(content=f"The tide is high,\n\n{CALLED_AWAY}", view=None)
        self.assertEqual(_noted(), [])

    async def test_a_whole_answer_is_left_as_it_is(self):
        """Killed just after the last of it, which takes the button away."""
        self.left(1, "The tide is out.", button=False)
        await discord_turns.tidy(self.back)
        self.there[1].edit.assert_not_awaited()
        self.assertEqual(_noted(), [])

    async def test_where_he_may_not_read_back(self):
        self.left(1, "The tide is high, ")
        self.may_read = False
        await discord_turns.tidy(self.back)
        self.there[1].edit.assert_awaited_once_with(content=CALLED_AWAY, view=None)
        self.assertEqual(_noted(), [])

    async def test_one_whose_answer_went_out_beside_it(self):
        """A slow answer is a reply of its own, and where he was thinking goes
        then: here Discord was away for that, and it is there still."""
        self.left(1, main_discord.THINKING)
        turn = discord_turns.Turn(ASKED, ASKER)
        turn.shown, turn._noted = MagicMock(settled=False, sent=[2]), 1
        turn.over()
        self.assertEqual(_noted(), [(1, IN)])
        interaction = await self.press(message=1)
        interaction.response.edit_message.assert_awaited_once_with(view=None)
        self.there[1].delete = AsyncMock()
        await discord_turns.tidy(self.back)
        self.there[1].delete.assert_awaited_once_with()
        self.there[1].edit.assert_not_awaited()
        self.assertEqual(_noted(), [])

    async def test_one_that_is_gone_and_one_he_cant_reach(self):
        self.left(1, main_discord.THINKING)
        self.left(2, main_discord.THINKING)
        self.left(3, main_discord.THINKING)
        del self.there[1]
        self.there[2].edit.side_effect = aiohttp.ClientError()
        with self.assertLogs("discord_turns", "WARNING"):
            await discord_turns.tidy(self.back)
        self.there[3].edit.assert_awaited_once()
        self.assertEqual(_noted(), [(2, IN)], "for the next time he connects")

    async def test_one_he_is_at_now_is_let_be(self):
        """He may be asked before he is done with all he does at a login."""
        async with self.answering():
            await discord_turns.tidy(self.back)
            self.assertEqual(_noted(), [(SHOWN, IN)])
            self.channel.fetch_message.assert_not_awaited()
            self.go_on.set()

    async def test_the_notes_are_locked(self):
        """It costs nobody their answer."""
        async def none():
            with patch.object(discord_turns, "_notes", side_effect=sqlite3.OperationalError("locked")), \
                    self.assertLogs("discord_turns", "WARNING"):
                await discord_turns.tidy(self.back)
                async with self.answering():
                    self.go_on.set()
        await none()
        self.assertEqual(self.shown[-1], "The tide is out.")


class TestWhereHeLeftIt(unittest.TestCase):
    def test_the_line_that_says_what_he_does_goes(self):
        asked = "> how is the tide"
        for notice in (main_discord.THINKING, "✍️ *Analyzing 2 image(s)...*", STOPPING,
                       mister_fritz.TOOL_NOTICES["search_web"], google_mcp.ANY_NOTICE[0], google_mcp.NOTICES[0][1]):
            for before, after in (("{}", CALLED_AWAY), ("{}\n\nIt is", f"It is\n\n{CALLED_AWAY}"),
                                  (f"{asked}\n{{}}", f"{asked}\n{CALLED_AWAY}"),
                                  (f"{asked}\n{{}}\n\nIt is", f"{asked}\n\n\nIt is\n\n{CALLED_AWAY}")):
                with self.subTest(notice=notice, before=before):
                    said = discord_turns.left_at(before.format(notice))
                    self.assertEqual(re.sub("\n+", "\n", said), re.sub("\n+", "\n", after))
                    self.assertNotIn(notice, said)

    def test_his_own_words_stay(self):
        self.assertEqual(discord_turns.left_at("It is\n\n🌐 high"), f"It is\n\n🌐 high\n\n{CALLED_AWAY}")

    def test_it_is_never_too_long_and_never_in_a_block_of_code(self):
        said = discord_turns.left_at("```py\n" + "x = 1\n" * 400)
        self.assertLessEqual(len(said), 2000)
        self.assertTrue(said.endswith(f"\n```\n\n{CALLED_AWAY}"))
        self.assertEqual(said.count("```"), 2)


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
