"""/ask (plan 23, R24): a turn of his that only whoever asked sees, in a
channel others read. From his own command tree down to what Discord is sent;
only the agent and Discord's answers are stand-ins."""
import asyncio
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord

import bot_commands
import discord_answers
import discord_reading
import discord_status
import discord_turns
import fritz_utils
import main_discord
import scheduler
from fritz_utils import MessageSource
from stand_ins import as_synced, written
from test_discord_answers import COMMAND, PRESS, DiscordCase

ASKER, OTHER, CHANNEL, SERVER, DM = 7, 8, 444, 55, 888
KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
ASKED, ANSWER = "how is the tide", "The tide is out."
ABOVE = f"> {ASKED}\n"
MAY = discord.Permissions(view_channel=True, send_messages=True)
GONE = discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message")


class AskCase(DiscordCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.cog._answer = main_discord._answer_command
        self.cog.schedule_manager = object()
        discord_turns.install(self.bot)
        self.http = self.bot.http
        self.http.start_private_message = AsyncMock(return_value={
            "id": str(DM), "type": 1, "recipients": [{"id": str(ASKER), "username": "sam", "discriminator": "0", "avatar": None}]})
        self.http.send_message = AsyncMock(side_effect=self.by_dm)
        self.http.send_files = AsyncMock(side_effect=self.by_dm)
        self.http.get_from_cdn = AsyncMock(side_effect=lambda url: self.contents)
        self.dms, self.contents = [], b"Low water at six."
        self.bot._connection._add_guild(discord.Guild(state=self.bot._connection, data={
            "id": str(SERVER), "name": "The Harbour", "owner_id": "1", "emojis": [], "features": [], "roles": []}))
        self.answer = {"text": ANSWER, "own_words": ANSWER, "image_paths": []}
        self.turns, self.thinks = [], lambda **_: None
        self.saved, self.tidied = [], []
        self.quiet = False
        for on, name, value in ((main_discord, "client", self.bot), (main_discord, "ask_stuff", self.ask_stuff),
                                (main_discord, "schedule_manager", self.cog.schedule_manager),
                                (main_discord, "DISCORD_STREAM_MIN_INTERVAL", 0.0),
                                (main_discord.google_mcp, "quiet_links", lambda _: self.quiet),
                                (main_discord, "speech_to_text", AsyncMock(return_value="when is high water")),
                                (main_discord, "_cleanup_temp_files", lambda paths, _: self.tidied.append(list(paths))),
                                (main_discord.workspace_store, "get", MagicMock(return_value="C:/theirs")),
                                (bot_commands.identity_store, "record", MagicMock()),
                                (discord_reading.os, "makedirs", MagicMock()),
                                (discord_turns, "_answers", {}),
                                (discord.Attachment, "save", self.saves()),
                                (discord_status, "LINE", discord_status.StatusLine())):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def saves(self):
        test = self

        async def save(attachment, path, **_):
            test.saved.append(path)
        return save

    async def by_dm(self, channel, *, params):
        self.assertEqual(channel, DM)
        self.dms.append((params.payload or {}).get("content") if not params.files else [f.filename for f in params.files])
        return self.message(str(900 + len(self.dms)), "")

    def ask_stuff(self, words, source, user, progress, stream, images, workspace, channel, schedules, **more):
        """As mister_fritz's, but for the answer."""
        self.turns.append({"words": words, "source": source, "user": user, "images": images, "workspace": workspace,
                           "channel": channel, "schedules": schedules, **more})
        self.thinks(progress=progress, stream=stream, cancel=more["cancel_event"])
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def used(self, prompt, server=True, file=None, may=MAY, **given) -> discord.Interaction:
        """What Discord sends as the command is used."""
        interaction = self.interaction(COMMAND, server=server)
        options = [{"name": "prompt", "type": 3, "value": prompt},
                   *({"name": name, "type": 5, "value": value} for name, value in given.items())]
        resolved = {}
        if file:
            options.append({"name": "file", "type": 11, "value": file["id"]})
            resolved = {"attachments": {file["id"]: file}}
        interaction.data = {"id": "3", "name": "ask", "type": 1, "options": options, "resolved": resolved}
        if server:
            guild = self.bot.get_guild(SERVER)
            interaction._app_permissions = may.value
            interaction.channel = discord.TextChannel(state=self.bot._connection, guild=guild, data={
                "id": str(CHANNEL), "type": 0, "name": "general", "position": 0})
        return interaction

    async def ask(self, prompt=ASKED, **how) -> list:
        """/ask, and what stands on the screen in the end."""
        for kept in (self.screen, self.requests, self.under, self.turns, self.dms, self.tidied):
            kept.clear()
        await asyncio.wait_for(self.bot.tree._call(self.used(prompt, **how)), 5)
        return self.screen

    @staticmethod
    def file(name="tides.txt", kind="text/plain", size=20) -> dict:
        return {"id": "9001", "filename": name, "size": size, "url": f"https://cdn/{name}", "proxy_url": f"https://m/{name}",
                "content_type": kind}

    def until(self, there):
        """For what is asked of him in a thread of his own."""
        for _ in range(500):
            if there():
                return
            threading.Event().wait(0.01)
        self.fail(f"it never came: {self.screen}")

    async def press_stop(self, who=ASKER):
        self.pressed = "99"
        before = asyncio.all_tasks()
        interaction = self.interaction(PRESS, server=True, who=str(who), custom_id=f"fritz:stop:{ASKER}")
        interaction.message = discord.Message(state=self.bot._connection, channel=interaction.channel, data={
            **self.message("99"), "components": self.under[0]})
        self.bot._connection._view_store.dispatch_view(2, f"fritz:stop:{ASKER}", interaction)
        await asyncio.gather(*(asyncio.all_tasks() - before))


class TestWhoSeesIt(AskCase):
    async def test_whoever_asked_alone(self):
        self.assertEqual(await self.ask(), [self.shown(ABOVE + ANSWER, alone=True)])
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        [turn] = self.turns
        self.assertEqual((turn["words"], turn["source"], turn["user"]), (ASKED, MessageSource.DISCORD_TEXT, "discord-7"))
        self.assertEqual((turn["surface"], turn["private"], turn["relay"], turn["discord_id"], turn["quoted"]),
                         ("discord", True, None, ASKER, ""))
        self.assertEqual((turn["polls"], turn["events"]), (None, None), "either would be there for everybody")
        self.assertEqual((turn["workspace"], turn["schedules"]), ("C:/theirs", self.cog.schedule_manager))
        self.assertEqual(turn["about"], 'This is the channel "general" in the server "The Harbour", but only they see your '
                                        "answer: nobody else there has it, nor what they asked.\n"
                                        + discord_reading.REMINDS_BY_DM + "\n" + discord_reading.not_from_a_command(True))
        self.assertFalse(self.dms)

    async def test_everybody_if_they_say_so(self):
        self.assertEqual(await self.ask(private=False), [self.shown(ABOVE + ANSWER)])
        [turn] = self.turns
        self.assertEqual((turn["private"], turn["channel"], turn["channel_key"], turn["polls"], turn["events"]),
                         (False, CHANNEL, str(CHANNEL), None, None))
        self.assertEqual(turn["about"], 'This is the channel "general" in the server "The Harbour": others there have your '
                                        "answer too.\n" + discord_reading.not_from_a_command(True))
        self.http.start_private_message.assert_not_awaited()

    async def test_whether_they_may_ask_for_films_there(self):
        with patch.object(main_discord.discord_plex, "invited", side_effect=lambda who, guild: guild is not None) as asked:
            await self.ask()
            self.assertIs(self.turns[0]["plex"], True)
            await self.ask(server=False)
            self.assertIs(self.turns[0]["plex"], False)
        self.assertEqual([call.args for call in asked.call_args_list], [("discord-7", SERVER), ("discord-7", None)])

    async def test_in_a_dm_it_stays(self):
        """What only one person sees goes when Discord is started again."""
        for private in (True, False):
            with self.subTest(private=private):
                self.assertEqual(await self.ask(server=False, private=private), [self.shown(ABOVE + ANSWER)])
                [turn] = self.turns
                self.assertEqual((turn["private"], turn["channel"], turn["channel_key"], turn["about"]),
                                 (True, CHANNEL, str(CHANNEL), discord_reading.ONLY_THEM))
        self.http.start_private_message.assert_not_awaited()

    async def test_every_piece_of_it(self):
        long = "The tide. " * 450
        picture = __file__
        self.answer = {"text": long, "own_words": long, "image_paths": [picture]}
        for private in (True, False):
            with self.subTest(private=private):
                screen = await self.ask(private=private)
                self.assertEqual({seen["alone"] for seen in screen}, {private})
                self.assertEqual("".join(seen["says"] or "" for seen in screen), ABOVE + long)
                self.assertEqual(screen[-1]["files"], ["test_discord_ask.py"])
                self.assertEqual(self.requests, ["POST callback", "PATCH @original", *["POST t"] * 3])

    async def test_a_reminder_is_theirs_as_well(self):
        """One is posted in the channel of the turn that sets it."""
        await self.ask()
        self.assertEqual(self.turns[0]["channel"], DM)
        for lost in (discord.Forbidden(MagicMock(status=403, reason="no"), "no"), aiohttp.ServerDisconnectedError()):
            self.bot._connection._private_channels.clear()
            self.bot._connection._private_channels_by_user.clear()
            self.http.start_private_message.side_effect = lost
            with self.subTest(lost=type(lost).__name__), self.assertLogs("main_discord", "WARNING"):
                self.assertEqual(await self.ask(), [self.shown(ABOVE + ANSWER, alone=True)])
            self.assertIsNone(self.turns[0]["channel"], "no tool to set one with, and never the channel")
            self.assertNotIn("reminder", self.turns[0]["about"])

    async def test_what_takes_a_message_he_is_told_of(self):
        """Asked for a poll here he might say it was up."""
        for relay, server, these in ((False, True, "can't make a poll or propose a server event. Only"),
                                     (True, True, "can't make a poll or propose a server event or carry a message to anybody. Only"),
                                     (True, False, "can't carry a message to anybody. Only"), (False, False, None)):
            with self.subTest(relay=relay, server=server), patch.object(fritz_utils, "RELAY_AGENT_TOOL_ENABLED", relay):
                await self.ask(server=server)
                [turn] = self.turns
                self.assertEqual("They used a command" in turn["about"], these is not None)
                self.assertIn(these or "", turn["about"])

    async def test_nor_is_it_set_where_he_can_only_answer(self):
        """A command he can answer where he may not write: a reminder is a
        message like any other, and would be lost."""
        for may in (discord.Permissions(view_channel=True), discord.Permissions(send_messages=True)):
            with self.subTest(may=may):
                self.assertEqual(await self.ask(private=False, may=may), [self.shown(ABOVE + ANSWER)])
                [turn] = self.turns
                self.assertEqual((turn["channel"], turn["channel_key"], turn["private"]), (DM, str(CHANNEL), False))
                self.assertIn("answer too.\n" + discord_reading.REMINDS_BY_DM + "\n", turn["about"])

    def test_a_private_thread_he_is_not_in(self):
        """Its parent's permissions are all he is told of."""
        may = discord.Permissions(view_channel=True, send_messages_in_threads=True)
        for private, him, more, writes in ((True, None, {}, False), (True, object(), {}, True), (False, None, {}, True),
                                           (True, None, {"manage_threads": True}, True)):
            thread = MagicMock(spec=discord.Thread, me=him, locked=False)
            thread.is_private.return_value = private
            there = MagicMock(channel=thread, app_permissions=may | discord.Permissions(**more))
            with self.subTest(private=private, him=him, more=more):
                self.assertIs(scheduler.may_write_there(there), writes)

    async def test_where_each_channel_has_its_own_conversation(self):
        """The one he has with somebody alone isn't the one before them all."""
        keys = []
        for private in (True, False):
            await self.ask(private=private)
            keys.append(self.turns[0]["channel_key"])
        with patch.object(fritz_utils, "THREADS_PER_CHANNEL", True):
            alone, all_ = (fritz_utils.thread_id_for("discord-7", key) for key in keys)
        self.assertEqual((alone, all_), ("discord-7#444-private", "discord-7#444"), "and /forget has both")


class TestWhereHeCanComeBackToIt(AskCase):
    """An answer he is stopped in the middle of says so once he is back: one
    that others see. One that only they see is no message he can find."""

    async def test_one_that_others_see_is_noted(self):
        for private, noted in ((True, []), (False, [CHANNEL])):
            with self.subTest(private=private), patch.object(discord_turns, "_note", return_value=False) as note:
                await self.ask(private=private)
                self.assertEqual([call.args[1] for call in note.call_args_list], noted)


class TestWhatTheyAsked(AskCase):
    async def test_it_stands_above_the_answer_from_the_first(self):
        seen = []

        def thinks(progress, stream, cancel):
            for say, words in ((progress, "Consulting the almanac."), (lambda w: stream(w, w), "The tide")):
                say(words)
                self.until(lambda: words in self.screen[0]["says"])
                seen.append(self.screen[0]["says"])
        self.thinks = thinks
        with patch.object(main_discord, "THINKING", "Thinking."), \
                patch.object(discord.InteractionResponse, "send_message", autospec=True,
                             side_effect=discord.InteractionResponse.send_message) as first:
            await self.ask()
        self.assertEqual(first.call_args.args[1], ABOVE + "Thinking.")
        self.assertIsInstance(self.turns[0]["sent_at"], float)
        self.assertEqual(seen, [ABOVE + "Consulting the almanac.\n\n", ABOVE + "Consulting the almanac.\n\nThe tide"])
        self.assertEqual(self.screen, [self.shown(ABOVE + ANSWER, alone=True)])

    async def test_as_text_alone_and_not_for_ever(self):
        [seen] = await self.ask("# *hi*\n<@123456789012345678> " + "so " * 200)
        above, answer = seen["says"].split("\n")
        self.assertRegex(above, r"^> \\?# \\\*hi\\\* <\u200b@\u200b123456789012345678> so so .*…$")
        self.assertLess(len(above), 300)
        self.assertEqual(answer, ANSWER)
        self.assertEqual(self.sent["allowed_mentions"], {"parse": []})
        self.assertIn("so " * 199, self.turns[0]["words"], "he has all of it")

    async def test_a_long_answer_streams_its_end_beneath_it(self):
        handler = main_discord.StreamingMessageHandler(MagicMock(), None, head=ABOVE)
        shown = handler._compose("word " * 900)
        self.assertEqual((len(shown), shown.startswith(ABOVE + "…")), (2000, True))


class TestAKey(AskCase):
    async def test_none_goes_any_further(self):
        """And the refusal is theirs alone, whoever was to see the answer."""
        for given in ({"prompt": f"my key is {KEY}"}, {"file": self.file(f"{KEY}.txt")}):
            with self.subTest(given=given):
                [seen] = await self.ask(private=False, **given)
                self.assertEqual((seen["alone"], self.turns), (True, []))
                self.assertIn(fritz_utils.PASTED_KEY_REPLY, seen["says"])
                self.assertNotIn(KEY, str(self.screen))

    async def test_nor_one_in_a_file(self):
        self.contents = f"key = {KEY}".encode()
        [seen] = await self.ask(file=self.file())
        self.assertTrue(seen["says"].startswith(ABOVE + fritz_utils.PASTED_KEY_REPLY), seen)
        self.assertEqual((self.turns, self.under[-1]), ([], []), "nor is there a turn, or a button left")
        # To a press of Stop that was on its way as this came, it is whole.
        self.assertIn(ASKER, discord_turns._answers.values())
        self.contents = b"low water, high water. " * 2000 + f"key = {KEY}".encode()
        [seen] = await self.ask(file=self.file(size=len(self.contents)))
        self.assertIn(fritz_utils.PASTED_KEY_REPLY, seen["says"], "further down than he reads")

    async def test_nor_one_that_is_heard(self):
        main_discord.speech_to_text.return_value = KEY
        [seen] = await self.ask(file=self.file("note.ogg", "audio/ogg"))
        self.assertIn(fritz_utils.PASTED_KEY_REPLY, seen["says"])
        self.assertEqual(self.turns, [])


class TestAFileWithIt(AskCase):
    async def test_he_takes_it_in(self):
        await self.ask(file=self.file())
        self.assertEqual(self.turns[0]["words"], f"{ASKED}\n\n[The file tides.txt:]\nLow water at six.")
        await self.ask(file=self.file("note.ogg", "audio/ogg"))
        self.assertIn("as it was heard:]\nwhen is high water", self.turns[0]["words"])
        self.assertIn(discord_reading.PARTLY_HEARD, self.turns[0]["about"])
        await self.ask(file=self.file("sea.png", "image/png"))
        self.assertEqual(self.turns[0]["earlier_images"], 0, "it is no reply")
        self.assertEqual((self.turns[0]["source"], self.turns[0]["images"]),
                         (MessageSource.DISCORD_TEXT_AND_IMAGE, [self.saved[-1]]))
        self.assertEqual(self.tidied, [[self.saved[-1]]], "and it is deleted after")

    async def test_or_says_why_not(self):
        pdf = self.file("tides.pdf", "application/pdf")
        [seen] = await self.ask(file=pdf)
        self.assertEqual(seen["says"], f"{ABOVE}{ANSWER}\n\n-# I can't open “tides.pdf”.")
        self.assertIn(discord_reading.NOT_ALL_READ, self.turns[0]["about"])
        [seen] = await self.ask(" ", file=pdf)
        self.assertTrue(seen["says"].endswith(f"I can't open “tides.pdf”. {discord_reading.WHAT_HE_READS}"), seen)
        self.assertEqual(self.turns, [])

    async def test_it_is_deleted_whatever_happens(self):
        self.refuses = [None, ZeroDivisionError()]
        with self.assertLogs("bot_adapters", "ERROR"):
            await self.ask(file=self.file("sea.png", "image/png"))
        self.assertEqual(self.tidied, [[self.saved[-1]]])


class TestStop(AskCase):
    async def test_he_is_stopped(self):
        """By whoever asked: in a channel, others may see the button."""
        begun = threading.Event()

        def thinks(progress, stream, cancel):
            begun.set()
            self.assertTrue(cancel.wait(5))
        self.thinks = thinks
        self.answer = {"text": "The tide [interrupted]", "interrupted": True, "image_paths": []}
        asked = asyncio.create_task(self.ask(private=False))
        while not begun.is_set():
            await asyncio.sleep(0.01)
        [row] = self.under[0]
        self.assertEqual(row["components"][0]["custom_id"], f"fritz:stop:{ASKER}")
        await self.press_stop(who=OTHER)
        self.assertEqual(self.screen[1], self.shown(discord_turns.NOT_THEIRS, alone=True))
        self.assertFalse(asked.done())
        await self.press_stop()
        await asked
        self.assertEqual(self.screen[0], self.shown(f"{ABOVE}The tide\n\n{main_discord.STOPPED}"))
        self.assertEqual((self.under[-1], discord_turns._turns), ([], {}))


class TestWhatGoesWrong(AskCase):
    async def test_with_the_model(self):
        self.answer = ConnectionError("no model")
        with self.assertLogs("bot_adapters", "ERROR"):
            [seen] = await self.ask()
        self.assertTrue(seen["alone"] and seen["says"].startswith(ABOVE) and "\n" in seen["says"], seen)
        self.assertNotIn(ANSWER, seen["says"])
        self.assertEqual(self.under[-1], [])

    async def test_somebody_deleted_where_he_was_thinking(self):
        self.refuses = [None, GONE]
        with self.assertLogs("main_discord", "WARNING"):
            screen = await self.ask(private=False)
        self.assertEqual(screen[1:], [self.shown(ABOVE + ANSWER)])

    async def test_no_previews_where_there_are_to_be_none(self):
        self.quiet = True
        self.answer = {"text": "See https://x.example. " * 100, "image_paths": []}
        flags = []
        request = self.request

        async def noted(_, route, session, **how):
            answer = await request(route, session, **how)
            flags.append((self.sent.get("data") or self.sent).get("flags"))
            return answer
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", noted):
            await self.ask()
        both = discord.MessageFlags(ephemeral=True, suppress_embeds=True).value
        self.assertEqual((self.requests, flags), (["POST callback", "PATCH @original", "POST t"], [both, None, both]))


class TestLongerThanDiscordWaits(AskCase):
    """It takes no change of a command's answer after fifteen minutes."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.assertEqual(main_discord._COMMAND_OPEN_S, 840)
        patched = patch.object(main_discord, "_COMMAND_OPEN_S", 0.05)
        patched.start()
        self.addCleanup(patched.stop)

    def is_told(self, progress, stream, cancel):
        self.until(lambda: self.screen[0]["says"] == ABOVE + main_discord.TOO_SLOW)
        stream("The tide", "The tide")      # which has nowhere to go
        threading.Event().wait(0.05)

    async def test_it_comes_as_a_direct_message(self):
        self.thinks = self.is_told
        self.answer = {"text": ANSWER, "image_paths": [__file__]}
        for private in (True, False):
            with self.subTest(private=private), self.assertLogs("main_discord", "WARNING"):
                self.assertEqual(await self.ask(private=private),
                                 [self.shown(ABOVE + main_discord.TOO_SLOW, alone=private)])
                self.assertEqual(self.dms, [ABOVE + ANSWER, ["test_discord_ask.py"]])
                self.assertEqual(self.under[-1], [], "a button that couldn't be taken away later")
                self.assertEqual(self.requests, ["POST callback", "PATCH @original"])

    async def test_he_says_it_after_what_he_was_writing(self):
        """An edit under way as the time comes is not to be the last."""
        def thinks(progress, stream, cancel):
            stream("The tide", "The tide")
            threading.Event().wait(0.3)
        self.thinks, request = thinks, self.request

        async def slow(_, route, session, **how):
            if "The tide" in str(how.get("payload")):
                await asyncio.sleep(0.15)
            return await request(route, session, **how)
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", slow), self.assertLogs("main_discord", "WARNING"):
            await self.ask()
        self.assertEqual(self.screen, [self.shown(ABOVE + main_discord.TOO_SLOW, alone=True)])
        self.assertEqual(self.dms, [ABOVE + ANSWER])

    async def test_not_as_the_answer_goes_out(self):
        """Its first piece would be written over, and its next sent elsewhere."""
        request, runs_out, over = self.request, main_discord._CommandAnswer.runs_out, asyncio.Event()

        async def noted(*what):
            await runs_out(*what)
            over.set()

        async def slow(_, *what, **how):
            if len(self.requests) == 1 and main_discord.TOO_SLOW not in str(how):
                await over.wait()
            return await request(*what, **how)
        self.answer = {"text": "The tide. " * 300, "image_paths": []}
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", slow), \
                patch.object(main_discord._CommandAnswer, "runs_out", noted), \
                patch.object(main_discord, "_COMMAND_OPEN_S", 1):       # it is to be answering by then
            await self.ask()
        self.assertEqual("".join(seen["says"] for seen in self.screen), ABOVE + "The tide. " * 300)
        self.assertEqual((self.requests, self.dms), (["POST callback", "PATCH @original", "POST t"], []))

    async def test_time_is_up_while_it_goes_out(self):
        """There in time, and Discord wasn't: the rest goes to them directly."""
        no_more = discord.HTTPException(MagicMock(status=401, reason="Unauthorized"), {"code": 50027, "message": "Invalid Webhook Token"})
        gone = discord.NotFound(MagicMock(status=404, reason="Not Found"), {"code": 10015, "message": "Unknown Webhook"})
        self.answer = {"text": "The tide. " * 300, "image_paths": [__file__]}
        for before in (1, 2, 3):
            for no in (no_more, gone):
                self.dms.clear()
                self.refuses = [None] * before + [no]
                with self.subTest(before=before, no=no.code), patch.object(main_discord, "_ANSWER_AGAIN_S", (0, 0, 0)), \
                        self.assertLogs("main_discord", "WARNING"):
                    screen = await self.ask()
                    # What stands there of it, and then what they were sent.
                    there = [seen["says"] for seen in screen][:before - 1]
                    self.assertEqual("".join([*there, *self.dms[:-1]]), ABOVE + "The tide. " * 300)
                    self.assertEqual((len(self.dms), self.dms[-1]), (4 - before, ["test_discord_ask.py"]))

    async def test_when_not_even_that_can_be_said(self):
        self.refuses = [None, aiohttp.ServerDisconnectedError()]
        self.thinks = lambda **_: self.until(lambda: len(self.requests) == 2)
        with self.assertLogs("main_discord", "WARNING"), self.assertNoLogs("bot_adapters", "ERROR"):
            await self.ask()
        self.assertEqual((self.dms, self.requests), ([ABOVE + ANSWER], ["POST callback", "PATCH @original"]))

    async def test_it_is_said_though_the_answer_comes_meanwhile(self):
        telling, request = threading.Event(), self.request
        self.thinks = lambda **_: self.assertTrue(telling.wait(5))

        async def slow(_, route, session, **how):
            if main_discord.TOO_SLOW in str((how.get("payload") or {}).get("content")):
                telling.set()
                await asyncio.sleep(0.15)
            return await request(route, session, **how)
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", slow), self.assertLogs("main_discord", "WARNING"):
            await self.ask()
        self.assertEqual(self.screen, [self.shown(ABOVE + main_discord.TOO_SLOW, alone=True)])
        self.assertEqual(self.dms, [ABOVE + ANSWER])

    async def test_nothing_is_left_waiting(self):
        with patch.object(main_discord, "_COMMAND_OPEN_S", 60):
            before = asyncio.all_tasks()
            await self.ask()
            await asyncio.sleep(0)
            self.assertEqual({task for task in asyncio.all_tasks() - before if not task.done()}, set())


class TestTheCommand(AskCase):
    async def test_as_discord_has_it(self):
        ask = self.bot.tree.get_command("ask").to_dict(self.bot.tree)
        self.assertEqual([(o["name"], o["type"], o["required"]) for o in ask["options"]],
                         [("prompt", 3, True), ("private", 5, False), ("file", 11, False)])
        self.assertEqual((ask["contexts"], ask["integration_types"]), ([0, 1], [0]))

    async def test_help_begins_with_it(self):
        discord_answers.learn(as_synced(self.bot))
        await self.cog.help_slash.callback(self.cog, self.interaction())
        self.assertRegex(written(self.sent["data"]["components"])[1], r"</ask:\d+>")


if __name__ == "__main__":
    unittest.main()
