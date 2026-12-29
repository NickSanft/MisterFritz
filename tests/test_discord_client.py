"""
Tests for what holds for every message, command and event of his on Discord
(plan 23, D2: main_discord.make_client, _addressed, _typing), on discord.py's
own bot with Discord's answers stood in for.
"""
import pathlib
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import bot_commands
import main_discord
import scheduler

FRITZ, OTHER, HIS_ROLE = 111111111111111111, 222222222222222222, 333333333333333333
CHANNEL = 444444444444444444
NOBODY = {"parse": []}


def _bot():
    bot = main_discord.make_client()
    bot._connection.user = types.SimpleNamespace(id=FRITZ, name="Fritz")
    return bot


def _said(content: str) -> dict:
    """A message as Discord answers with it once it is sent."""
    return {"id": "555555555555555555", "channel_id": str(CHANNEL), "content": content, "type": 0, "tts": False,
            "author": {"id": str(FRITZ), "username": "fritz", "discriminator": "0", "avatar": None},
            "timestamp": "2026-12-22T12:00:00+00:00", "edited_timestamp": None, "mention_everyone": False,
            "mentions": [], "mention_roles": [], "attachments": [], "embeds": [], "pinned": False}


class TestNobodyIsPinged(unittest.IsolatedAsyncioTestCase):
    """R2: a message's words ping whoever they name, unless it says not to."""

    WORDS = f"<@{OTHER}> <@&{HIS_ROLE}> @everyone @here"

    async def asyncSetUp(self):
        self.bot = _bot()
        self.http = self.bot.http
        self.http.send_message = AsyncMock(return_value=_said(self.WORDS))
        self.http.edit_message = AsyncMock(return_value=_said(self.WORDS))
        self.channel = self.bot.get_partial_messageable(CHANNEL)

    def sent(self, call) -> dict:
        return call.await_args.kwargs["params"].payload

    async def test_a_message_and_an_edit_ping_no_one(self):
        message = await self.channel.send(self.WORDS)
        self.assertEqual(self.sent(self.http.send_message)["allowed_mentions"], NOBODY)
        await message.edit(content=self.WORDS)
        self.assertEqual(self.sent(self.http.edit_message)["allowed_mentions"], NOBODY)

    async def test_a_reply_pings_no_one_either(self):
        message = await self.channel.send(self.WORDS)
        await message.reply(self.WORDS)
        self.assertEqual(self.sent(self.http.send_message)["allowed_mentions"], NOBODY)

    async def test_a_send_can_still_say_whom_it_pings(self):
        """R4's reminders and R18's long turns will."""
        await self.channel.send(self.WORDS, allowed_mentions=discord.AllowedMentions(users=[discord.Object(OTHER)]))
        self.assertEqual(self.sent(self.http.send_message)["allowed_mentions"], {"parse": [], "users": [OTHER]})

    async def test_a_reminder_pings_whom_it_is_for_alone(self):
        """R4, as Discord is sent it, over the bot's own default."""
        sink = scheduler.DiscordChannelSink(self.bot, CHANNEL, mention=OTHER + 1)
        sink.channel = self.channel
        await sink.deliver("discord-1", self.WORDS, schedule_id="sid1")
        payload = self.sent(self.http.send_message)
        self.assertEqual(payload["content"], f"<@{OTHER + 1}> {self.WORDS}")
        self.assertEqual(payload["allowed_mentions"], {"parse": [], "users": [OTHER + 1]})

    async def test_a_commands_answers_read_the_same_default(self):
        """discord.py's own: an interaction's answer and what follows it are
        given the connection's."""
        self.assertEqual(self.bot._connection.allowed_mentions.to_dict(), NOBODY)
        user = {"id": str(OTHER), "username": "sam", "discriminator": "0", "avatar": None}
        interaction = discord.Interaction(state=self.bot._connection, data={
            "id": "1", "application_id": "2", "type": 2, "token": "t", "version": 1, "user": user, "entitlements": [],
            "authorizing_integration_owners": {}, "context": 1, "app_permissions": "0", "attachment_size_limit": 1,
            "locale": "en-US", "data": {"id": "3", "name": "lore", "type": 1}})
        adapter = MagicMock()
        adapter.create_interaction_response = AsyncMock(return_value={"interaction": {
            "id": "1", "type": 2, "response_message_loading": False, "response_message_ephemeral": False}})
        adapter.execute_webhook = AsyncMock(return_value=_said(self.WORDS))
        with patch("discord.interactions.async_context", MagicMock(get=lambda: adapter)), \
                patch("discord.webhook.async_.async_context", MagicMock(get=lambda: adapter)):
            await interaction.response.send_message(self.WORDS)
            await interaction.followup.send(self.WORDS)
        self.assertEqual(adapter.create_interaction_response.await_args.kwargs["params"].payload["data"]
                         ["allowed_mentions"], NOBODY)
        self.assertEqual(adapter.execute_webhook.await_args.kwargs["payload"]["allowed_mentions"], NOBODY)


def _message(*mentions, roles=(), guild=True, everyone=False):
    his = types.SimpleNamespace(id=HIS_ROLE)
    return types.SimpleNamespace(
        mentions=[types.SimpleNamespace(id=i) for i in mentions], mention_everyone=everyone,
        role_mentions=[types.SimpleNamespace(id=i) for i in roles],
        guild=types.SimpleNamespace(me=None, self_role=his) if guild else None)


class TestWhoSummonsHim(unittest.TestCase):
    """R3, and the owner's fourth answer."""

    def addressed(self, message) -> bool:
        with patch.object(main_discord, "client", _bot()):
            return main_discord._addressed(message)

    def test_his_name_and_his_own_role_do(self):
        self.assertTrue(self.addressed(_message(FRITZ)))
        self.assertTrue(self.addressed(_message(OTHER, FRITZ, everyone=True)))
        self.assertTrue(self.addressed(_message(roles=[HIS_ROLE])))

    def test_an_announcement_and_anyone_elses_do_not(self):
        self.assertFalse(self.addressed(_message(everyone=True)))
        self.assertFalse(self.addressed(_message(OTHER, roles=[OTHER])))
        self.assertFalse(self.addressed(_message()))

    def test_a_server_that_gave_him_no_role(self):
        """Added without permissions, or a server Discord has said nothing of."""
        bare = _message(roles=[OTHER])
        bare.guild.self_role = None
        self.assertFalse(self.addressed(bare))
        self.assertFalse(self.addressed(_message(guild=False)))

    def test_discord_py_would_take_an_announcement_for_him(self):
        """Why it isn't asked. Once it no longer does, it could be."""
        me = object.__new__(discord.ClientUser)
        me.id = FRITZ
        self.assertTrue(me.mentioned_in(_message(everyone=True)))


class TestAnAnnouncementIsNoTurn(unittest.IsolatedAsyncioTestCase):
    async def test_nothing_is_said_or_kept(self):
        message = MagicMock(spec=discord.Message)
        plain = _message(everyone=True)
        message.mentions, message.role_mentions, message.guild = plain.mentions, plain.role_mentions, plain.guild
        message.mention_everyone, message.content, message.clean_content = True, "@everyone cake", "@everyone cake"
        message.channel = MagicMock(spec=discord.TextChannel)
        message.author, message.type = MagicMock(id=OTHER, display_name="Sam"), discord.MessageType.default
        with patch.object(main_discord, "client", _bot()), \
                patch.object(main_discord.identity_store, "record") as kept, \
                patch.object(main_discord, "ask_stuff") as asked:
            await main_discord.on_message(message)
        kept.assert_not_called()
        asked.assert_not_called()
        message.channel.send.assert_not_called()


class TestHisRoleAlone(unittest.IsolatedAsyncioTestCase):
    """R12: its mention doesn't bring the words along, nor a picture. He said
    there was nothing in it he could read, to somebody who had put it in
    writing."""

    async def said_to(self, content, *mentions, roles=(HIS_ROLE,)):
        message = MagicMock(spec=discord.Message)
        plain = _message(*mentions, roles=roles)
        message.mentions, message.role_mentions, message.guild = plain.mentions, plain.role_mentions, plain.guild
        message.mention_everyone = False
        message.content, message.clean_content, message.attachments = content, content, []
        message.channel = MagicMock(spec=discord.TextChannel)
        message.author, message.type = MagicMock(id=OTHER, display_name="Sam"), discord.MessageType.default
        bot = _bot()
        bot._connection.user.mention = f"<@{FRITZ}>"
        with patch.object(main_discord, "client", bot), \
                patch.object(main_discord.discord_status, "LINE"), \
                patch.object(main_discord.identity_store, "record") as self.kept, \
                patch.object(main_discord, "_answer", AsyncMock()) as self.answered:
            await main_discord.on_message(message)
        return [call.args[0] for call in message.channel.send.await_args_list]

    async def test_without_the_words_he_asks_to_be_named(self):
        said = await self.said_to("")
        self.assertEqual(said, [main_discord.NAME_ME.format(him=f"<@{FRITZ}>")])
        self.assertIn(f"<@{FRITZ}>", said[0])
        self.answered.assert_not_awaited()
        self.kept.assert_not_called()

    async def test_with_them_he_answers(self):
        self.assertEqual(await self.said_to(f"<@&{HIS_ROLE}> when is dinner?"), [])
        self.answered.assert_awaited_once()

    async def test_named_as_well_he_reads_it_whatever_it_holds(self):
        for roles in ((HIS_ROLE,), ()):
            with self.subTest(roles=roles):
                self.assertEqual(await self.said_to("", FRITZ, roles=roles), [])
                self.answered.assert_awaited_once()

    async def test_he_asks_it_of_nobody_who_spoke_to_somebody_else(self):
        self.assertEqual(await self.said_to("", OTHER, roles=[OTHER]), [])
        self.answered.assert_not_awaited()


class TestWhatDiscordTellsHim(unittest.TestCase):
    """R13: an event he doesn't ask for never comes, and nothing says so."""

    FOR = {
        "guilds": "servers, their channels and roles, and being added to one (discord_servers)",
        "guild_messages": "what is said to him in a server, and taken back (discord_turns)",
        "dm_messages": "what is said to him in private, and the replies the relay carries",
        "voice_states": "who is in which voice channel (/join, /voice), who shows a film there (discord_film_night), when nobody is left, and his own call",
    }

    def test_he_asks_for_what_he_uses_and_no_more(self):
        self.assertEqual({name for name, on in _bot().intents if on}, set(self.FOR))

    def test_none_of_it_is_privileged(self):
        """One that is has to be turned on on the bot's page first, or Discord
        refuses him (R12). The words of what is said to him come without."""
        privileged = {"members", "presences", "message_content"}
        self.assertLessEqual(privileged, {name for name, _ in discord.Intents.all()})
        self.assertEqual({name for name in privileged if getattr(_bot().intents, name)}, set())

    def test_nor_does_the_library_want_it_for_his_commands(self):
        """It warns at each start of a prefix it would need the words for."""
        self.assertIs(_bot().command_prefix, discord.ext.commands.when_mentioned)
        self.assertEqual(set(main_discord.client.commands), set())

    def test_he_keeps_no_messages_he_is_told_of(self):
        self.assertIsNone(_bot()._connection._messages)

    def test_nothing_of_his_listens_for_what_he_is_not_told(self):
        """Every event he handles is one of those above, or his own."""
        heard = {"on_ready", "on_resumed", "on_message", "on_raw_message_delete", "on_raw_bulk_message_delete",
                 "on_guild_join", "on_interaction", "on_voice_state_update"}
        here = {name for name in vars(main_discord.client) if name.startswith("on_")}
        self.assertEqual(here | set(main_discord.client.extra_events), heard)


class TestWhereHisCommandsAre(unittest.IsolatedAsyncioTestCase):
    """R5: as Discord is sent them, by the bot's own tree."""

    async def asyncSetUp(self):
        self.bot = _bot()
        await self.bot.add_cog(bot_commands.FritzCommands(self.bot))
        await self.bot.add_cog(bot_commands.GW2Commands(self.bot))
        kinds = (discord.AppCommandType.chat_input, discord.AppCommandType.message, discord.AppCommandType.user)
        self.sent = {c.name: c.to_dict(self.bot.tree) for kind in kinds for c in self.bot.tree.get_commands(type=kind)}

    def test_none_follows_an_account_into_other_servers(self):
        self.assertGreater(len(self.sent), 15)
        for name, command in self.sent.items():
            with self.subTest(name):
                self.assertEqual(command["integration_types"], [0])

    def test_in_a_server_and_in_a_dm_but_for_these(self):
        """What a command says of its own is laid over the bot's, so one that
        only said where it is would be in the other as well."""
        only = {"tell": [0], "join": [0], "leave": [0], "Block this sender": [1], "Tell through Fritz": [0],
                "whoisfritz": [0], "whereintyria": [0], "initiative": [0], "almanac": [0]}
        for name, command in self.sent.items():
            with self.subTest(name):
                self.assertEqual(command["contexts"], only.get(name, [0, 1]))

    def words(self):
        """Every option that takes words of the person's own."""
        def of(command, path):
            for option in command.get("options", []):
                if option["type"] in (1, 2):
                    yield from of(option, f"{path} {option['name']}")
                elif option["type"] == 3 and not option.get("choices"):
                    yield f"{path} {option['name']}", option
        for name, command in self.sent.items():
            yield from of(command, name)

    def test_what_is_typed_has_a_limit(self):
        """R8. Discord holds to it, before he is told of the command."""
        found = dict(self.words())
        for name, option in found.items():
            with self.subTest(name):
                self.assertGreaterEqual(option.get("min_length", 0), 1)
                # /ask's isn't said back whole: it can be as long as a message.
                self.assertLessEqual(option.get("max_length", 6000), 2000 if name == "ask prompt" else 1500)
        self.assertTrue(found["schedule add every"]["autocomplete"])
        self.assertTrue(found["schedule remove schedule_id"]["autocomplete"])
        self.assertEqual({n: found[n]["max_length"] for n in (
            "schedule add every", "schedule add prompt", "schedule add description", "schedule remove schedule_id",
            "voice message", "gen prompt", "lore query", "workspace set path", "relay block who", "relay unblock who")},
            {"schedule add every": 100, "schedule add prompt": 1500, "schedule add description": 100,
             "schedule remove schedule_id": 32, "voice message": 1500, "gen prompt": 1000, "lore query": 1000,
             "workspace set path": 260, "relay block who": 100, "relay unblock who": 100})


class TestWhereHeMayWrite(unittest.TestCase):
    """scheduler.may_write_in: asked of a reminder as it is due, and by /ask."""

    def test_by_what_he_may_there(self):
        channel = MagicMock(spec=discord.TextChannel)
        thread, locked = (MagicMock(spec=discord.Thread, locked=locked) for locked in (False, True))
        for where, may, writes in (
                (channel, {"view_channel": True, "send_messages": True}, True), (channel, {"send_messages": True}, False),
                (channel, {"view_channel": True, "send_messages_in_threads": True}, False),
                (thread, {"view_channel": True, "send_messages_in_threads": True}, True),
                (thread, {"view_channel": True, "send_messages": True}, False),
                (thread, {"send_messages_in_threads": True}, False),
                (locked, {"view_channel": True, "send_messages_in_threads": True}, False),
                (locked, {"view_channel": True, "send_messages_in_threads": True, "manage_threads": True}, True)):
            with self.subTest(where=type(where).__name__, may=may):
                self.assertIs(scheduler.may_write_in(where, discord.Permissions(**may)), writes)


class TestHeIsSeenTyping(unittest.IsolatedAsyncioTestCase):
    """R17, over discord.py's own typing()."""

    async def asyncSetUp(self):
        self.bot = _bot()
        self.http = self.bot.http
        self.http.send_typing = AsyncMock()
        self.bot._connection.loop = main_discord.asyncio.get_running_loop()
        self.channel = self.bot.get_partial_messageable(CHANNEL)

    async def test_while_it_lasts(self):
        async with main_discord._typing(self.channel):
            self.http.send_typing.assert_awaited_once_with(CHANNEL)
            shown = [t for t in main_discord.asyncio.all_tasks() if "do_typing" in repr(t)]
            self.assertEqual(len(shown), 1)
        await main_discord.asyncio.sleep(0)
        self.assertTrue(shown[0].cancelled(), "he is typing still")

    async def test_not_being_shown_costs_nothing_else(self):
        refusal = discord.Forbidden(MagicMock(status=403, reason="no"), "Missing Access")
        for why in (refusal, OSError("no network"), TimeoutError()):
            with self.subTest(why=type(why).__name__):
                self.http.send_typing.side_effect = why
                done = []
                with self.assertLogs("main_discord", "WARNING"):
                    async with main_discord._typing(self.channel):
                        done.append(True)
                self.assertEqual(done, [True])

    async def test_what_goes_wrong_meanwhile_is_not_hidden(self):
        with self.assertRaises(ZeroDivisionError):
            async with main_discord._typing(self.channel):
                raise ZeroDivisionError

    def test_a_voice_note_is_fetched_and_heard_under_it(self):
        body = pathlib.Path(main_discord.__file__).read_text(encoding="utf-8").split("async def on_message(", 1)[1]
        self.assertIn("            async with _typing(ctx.channel):\n                await discord_reading.read(", body)


if __name__ == "__main__":
    unittest.main()
