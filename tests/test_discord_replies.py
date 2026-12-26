"""His answers in a server are replies, and one that took him a while pings
whoever asked (plan 23, R18). The turn is main_discord's own, on discord.py's
own server, channel and messages, down to what Discord is sent; only the agent
and Discord's answers are stand-ins."""
import asyncio
import contextlib
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord

import discord_status
import discord_turns
import main_discord
from tests.test_discord_client import CHANNEL, FRITZ, HIS_ROLE, NOBODY, _bot, _said

ASKED, ASKER, SERVER, DM = 700, 4242, 666, 777
ANSWER = "The tide is out."
PINGS_THEM = {"parse": [], "replied_user": True}
REPLY = {"type": 0, "message_id": ASKED, "channel_id": CHANNEL, "guild_id": SERVER, "fail_if_not_exists": False}
MAY = discord.Permissions(view_channel=True, send_messages=True, read_message_history=True)
NO = discord.Forbidden(MagicMock(status=403, reason="no"), "no")
GONE = discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message")
THINKING = "✍️ *Mister Fritz is thinking...*"


class Asked(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = _bot()
        self.bot._connection.user.mention = f"<@{FRITZ}>"
        self.http = self.bot.http
        self.nonces = []                            # of what he sent: the first is message 801
        self.did = []                               # ("send" | "edit" | "delete", the message, what of it)
        self.stands = {}                            # what of his is in the channel: its words, by its number
        self.refuses = {}                           # what Discord says to the nth thing he does
        self.loses = {}                             # and what he hears of the nth that it did
        self.slept = []
        self.http.send_message = AsyncMock(side_effect=self.sends)
        self.http.edit_message = AsyncMock(side_effect=self.edits)
        self.http.delete_message = AsyncMock(side_effect=self.deletes)
        self.answer, self.takes, self.quiet = {"text": ANSWER, "own_words": ANSWER, "image_paths": []}, 0, False
        self.stopped = False
        sleep = asyncio.sleep

        async def sleeps(seconds):
            self.slept.append(seconds)
            await sleep(0)
        for on, name, value in ((main_discord, "client", self.bot), (main_discord, "ask_stuff", self.ask_stuff),
                                (main_discord, "_say_it_too", AsyncMock()), (main_discord, "_speaker_for", MagicMock()),
                                (main_discord.google_mcp, "quiet_links", lambda _: self.quiet),
                                (main_discord.workspace_store, "get", MagicMock(return_value=None)),
                                (main_discord.identity_store, "record", MagicMock()), (asyncio, "sleep", sleeps),
                                (main_discord.fritz_utils, "RELAY_ENABLED", False),
                                (discord_status, "LINE", discord_status.StatusLine())):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def _does(self, what, number, of=None):
        """Discord does it, unless it `refuses`; and he hears of it, unless
        that is lost."""
        self.did.append((what, int(number), of))
        if len(self.did) in self.refuses:
            raise self.refuses[len(self.did)]
        if what == "delete":
            del self.stands[int(number)]
        else:
            self.stands[int(number)] = of["content"]
        if len(self.did) in self.loses:
            raise self.loses[len(self.did)]
        return {**_said((of or {}).get("content", "")), "id": str(number), "channel_id": str(CHANNEL)}

    async def sends(self, _, *, params):
        nonce = params.payload["nonce"]             # one it has had is the message it made of it
        if nonce not in self.nonces:
            self.nonces.append(nonce)
        return self._does("send", 801 + self.nonces.index(nonce), params.payload)

    async def edits(self, _, number, *, params):
        return self._does("edit", number, params.payload)

    async def deletes(self, _, number, **__):
        self._does("delete", number)

    def took(self, seconds):
        [turn] = set(discord_turns._turns.values())
        turn.began -= seconds
        return turn

    def ask_stuff(self, *_, **__):
        """As mister_fritz's, having taken `takes` seconds."""
        turn = self.took(self.takes)
        if self.stopped:
            turn.cancel.set()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def server(self, may: discord.Permissions) -> discord.TextChannel:
        guild = discord.Guild(state=self.bot._connection, data={
            "id": str(SERVER), "name": "The Harbour", "owner_id": "1", "emojis": [], "features": [],
            "roles": [{"id": str(number), "name": name, "permissions": str(may.value), "position": 0, "color": 0,
                       "colors": {"primary_color": 0, "secondary_color": None, "tertiary_color": None}, "hoist": False,
                       "managed": False, "mentionable": False, "flags": 0, **more}
                      for number, name, more in ((SERVER, "@everyone", {}),
                                                 (HIS_ROLE, "Fritz", {"tags": {"bot_id": str(FRITZ)}}))],
            "members": [{"user": {"id": str(FRITZ), "username": "fritz", "discriminator": "0", "avatar": None},
                         "roles": [str(HIS_ROLE)], "joined_at": None, "deaf": False, "mute": False, "flags": 0}],
            "channels": [{"id": str(CHANNEL), "type": 0, "name": "general", "position": 0, "permission_overwrites": []}]})
        self.bot._connection._add_guild(guild)
        return guild.get_channel(CHANNEL)

    async def ask(self, content="how is the tide", may=MAY, channel=None, names=FRITZ, **more):
        """A message of ASKER's to him, in a server unless `channel` says
        otherwise; and what he did, in turn."""
        who = {"username": "sam", "discriminator": "0", "avatar": None}
        message = discord.Message(state=self.bot._connection, channel=channel or self.server(may), data={
            **_said(content), "id": str(ASKED), "author": {**who, "id": str(ASKER)},
            "mentions": [{**who, "id": str(names)}] if names else [], **more})
        for kept in (self.did, self.stands, self.slept, self.nonces):
            kept.clear()
        await asyncio.wait_for(main_discord.on_message(message), 5)
        return [what for what, *_ in self.did]

    def dm(self) -> discord.DMChannel:
        return discord.DMChannel(me=self.bot.user, state=self.bot._connection, data={
            "id": str(DM), "type": 1, "recipients": [{"id": str(ASKER), "username": "sam", "discriminator": "0", "avatar": None}]})


class TestARepliedAnswer(Asked):
    async def test_in_a_server_he_replies_and_pings_nobody(self):
        self.assertEqual(main_discord._LOOKED_AWAY_S, 30, "the README's half a minute")
        self.takes = 20         # well short of it, for a slow machine
        self.assertEqual(await self.ask(), ["send", "edit"])
        [(_, thinking, first), (_, edited, last)] = self.did
        self.assertEqual((first["message_reference"], first["allowed_mentions"]), (REPLY, NOBODY))
        self.assertEqual((edited, last["content"], last["allowed_mentions"], last["components"]),
                         (thinking, ANSWER, NOBODY, []))

    async def test_after_a_while_his_answer_is_a_new_reply_that_pings(self):
        self.takes = 31
        self.assertEqual(await self.ask(), ["send", "send", "delete"])
        [(_, thinking, _), (_, new, last), (_, gone, _)] = self.did
        self.assertEqual((last["content"], last["message_reference"], last["allowed_mentions"]), (ANSWER, REPLY, PINGS_THEM))
        self.assertEqual(last["components"], [], "no Stop")
        self.assertEqual(gone, thinking)
        self.assertEqual(new, thinking + 1)

    async def test_what_he_says_aloud_is_under_the_one_that_stays(self):
        def heard(read, *_):
            read.words, read.spoken = "how is the tide", True
        self.takes = 31
        with patch.object(main_discord.discord_reading, "read", AsyncMock(side_effect=heard)):
            await self.ask()
        [(_, _, under, _)] = [call.args for call in main_discord._say_it_too.await_args_list]
        self.assertEqual((under.id, self.did[-1][:2]), (802, ("delete", 801)))

    async def test_the_while_begins_with_the_question(self):
        """And not with his thinking: a long recording is listened to first."""
        def heard(read, *_):
            read.words = "how is the tide"
            self.took(31)
        with patch.object(main_discord.discord_reading, "read", AsyncMock(side_effect=heard)):
            self.assertEqual(await self.ask(), ["send", "send", "delete"])

    async def test_a_long_one_pings_once_and_where_it_begins(self):
        self.takes, self.answer["text"] = 31, "word " * 900
        self.assertEqual(await self.ask(), ["send", "send", "delete", "send", "send"])
        _, first, _, *rest = [of for *_, of in self.did]
        self.assertEqual(first["allowed_mentions"], PINGS_THEM)
        for more in rest:
            self.assertEqual((more["allowed_mentions"], more.get("message_reference")), (NOBODY, None))
        self.assertEqual("".join(one["content"] for one in (first, *rest)).split(), ["word"] * 900)

    async def test_an_error_after_a_while_pings_too(self):
        self.takes, self.answer = 31, ConnectionError("no model")
        with self.assertLogs("bot_adapters", "ERROR"):
            self.assertEqual(await self.ask(), ["send", "send", "delete"])
        self.assertEqual(self.did[1][2]["allowed_mentions"], PINGS_THEM)
        self.answer = None
        self.assertEqual(await self.ask(), ["send", "send", "delete"], "nor has he anything to say")

    async def test_one_he_was_told_to_stop_calls_nobody(self):
        """Whatever came of it: he had stopped, was done, or failed."""
        self.takes, self.stopped = 31, True
        for answer in ({**self.answer, "interrupted": True}, self.answer, ConnectionError("no model")):
            with self.subTest(answer=answer), patch.object(main_discord, "fritz_error", lambda *_, **__: "Alas."):
                self.answer = answer
                self.assertEqual(await self.ask(), ["send", "edit"])

    async def test_no_preview_of_a_link_in_a_new_one_either(self):
        self.takes, self.quiet = 31, True
        await self.ask()
        self.assertEqual(self.did[1][2]["flags"], discord.MessageFlags(suppress_embeds=True).value)


class TestWhereNoReplyIs(Asked):
    async def test_a_dm_stays_as_it_was(self):
        self.takes = 31
        self.assertEqual(await self.ask(channel=self.dm()), ["send", "edit"])
        self.assertNotIn("message_reference", self.did[0][2])

    async def test_nor_where_he_may_not_read_what_was_said(self):
        """Discord would refuse the reply, and there would be no answer."""
        self.takes = 31
        def unknown(*_):
            raise discord.ClientException("Parent channel not found")
        for how, may, *instead in (("his role may not", discord.Permissions(view_channel=True, send_messages=True)),
                                   ("a thread whose channel he doesn't know", MAY, discord.TextChannel, "permissions_for", unknown),
                                   ("a server that hasn't told him what he is in it", MAY, discord.Guild, "me", None)):
            with self.subTest(how), patch.object(*instead) if instead else contextlib.nullcontext():
                self.assertEqual(await self.ask(may=may), ["send", "edit"])
                self.assertNotIn("message_reference", self.did[0][2])


class TestWhatDoesntGetThrough(Asked):
    """The answer is there, and there once."""

    LOST = (aiohttp.ServerDisconnectedError(), OSError(104, "Connection reset by peer"), TimeoutError(),
            discord.DiscordServerError(MagicMock(status=503, reason="Service Unavailable"), "?"))

    async def does(self, did, stands, slept=(2,)):
        with self.assertLogs("main_discord", "WARNING"):
            self.assertEqual(await self.ask(), did)
        self.assertEqual((self.stands, self.slept), (stands, list(slept)))

    async def test_a_reply_discord_has_and_he_heard_nothing_of(self):
        self.takes = 31
        for lost in self.LOST:
            with self.subTest(lost=type(lost).__name__):
                self.loses = {2: lost}
                await self.does(["send", "send", "send", "delete"], {802: ANSWER})

    async def test_a_reply_that_never_got_there(self):
        self.takes = 31
        for lost in self.LOST:
            with self.subTest(lost=type(lost).__name__):
                self.refuses = {2: lost}
                await self.does(["send", "send", "send", "delete"], {802: ANSWER})
                self.assertEqual(self.did[2][2]["allowed_mentions"], PINGS_THEM)
                self.refuses = {2: lost, 3: lost}
                await self.does(["send", "send", "send", "edit"], {801: ANSWER})

    async def test_a_reply_discord_refuses(self):
        self.takes, self.refuses = 31, {2: NO}
        await self.does(["send", "send", "edit"], {801: ANSWER}, slept=())

    async def test_taking_away_where_he_was_thinking(self):
        self.takes = 31
        for lost in self.LOST:
            with self.subTest(lost=type(lost).__name__):
                self.refuses = {3: lost}
                await self.does(["send", "send", "delete", "delete"], {802: ANSWER})
        self.refuses = {3: self.LOST[0], 4: self.LOST[1]}
        settled = []
        with patch.object(discord_turns.Turn, "over", lambda turn: settled.append((turn.shown.settled, turn.shown.sent))):
            await self.does(["send", "send", "delete", "delete"], {801: THINKING, 802: ANSWER})
        self.assertEqual(settled, [(False, [802])], "it still says that he is thinking")
        self.refuses = {3: GONE}                    # somebody else took it away
        with self.assertNoLogs("main_discord", "WARNING"):
            await self.ask()

    async def test_somebody_took_it_away_before_he_was_done(self):
        self.refuses = {2: GONE}
        await self.does(["send", "edit", "send"], {801: THINKING, 802: ANSWER}, slept=())
        self.assertEqual((self.did[2][2]["message_reference"], self.did[2][2]["allowed_mentions"]), (REPLY, NOBODY))


class TestWhatElseHeSaysToAMessage(Asked):
    async def test_that_his_name_is_needed(self):
        self.assertEqual(await self.ask("", names=None, mention_roles=[str(HIS_ROLE)]), ["send"])
        self.assertIn("message_reference", self.did[0][2])

    async def test_what_he_cant_read(self):
        with patch.object(main_discord.discord_reading, "read", AsyncMock(
                side_effect=lambda read, *_: setattr(read, "refusal", "I can't read that."))):
            self.assertEqual(await self.ask(), ["send"])
        self.assertEqual((self.did[0][2]["content"], self.did[0][2]["message_reference"]), ("I can't read that.", REPLY))


if __name__ == "__main__":
    unittest.main()
