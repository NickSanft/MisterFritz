"""Tests for the polls he puts up (discord_polls.py; plan 23, R29): on
discord.py's own server, channel and messages, down to what Discord is sent,
with Discord itself stood in for. And for his tools for them (agent_tools)."""
import asyncio
import contextlib
import datetime
import os
import sqlite3
import tempfile
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from langchain_core.messages import AIMessage, HumanMessage

import agent_tools
import discord_here
import discord_polls
import fritz_utils
import google_mcp
import main_discord
import mister_fritz
from scheduler import stamp
from tests.test_discord_client import CHANNEL, FRITZ, HIS_ROLE, _bot, _said
from tests.test_discord_replies import SERVER, Asked
from tests.test_mister_fritz import _ScriptedModel

ANN, BOB, MOD, STEWARD, HARBOUR = 4242, 4343, 4444, 4545, 4646
MODERATORS = 31
MAY = discord.Permissions(view_channel=True, send_messages=True, read_message_history=True, send_polls=True)
NOT_FOUND = discord.NotFound(MagicMock(status=404, reason="Not Found"), {"code": 10008, "message": "Unknown Message"})
REFUSES = discord.HTTPException(MagicMock(status=400, reason="Bad Request"), {"code": 520002, "message": "Invalid channel type"})


def _who(who: int) -> dict:
    return {"id": str(who), "username": f"n{who}", "discriminator": "0", "avatar": None}


class PollCase(unittest.IsolatedAsyncioTestCase):
    """A channel in a server, where Ann, Bob, a moderator and one of Fritz's
    own admins are."""

    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.db = os.path.join(folder.name, "fritz.db")
        self.bot = _bot()
        self.bot._connection.loop = asyncio.get_running_loop()
        self.there = {}             # the polls that are there, by number, as Discord keeps them
        self.did = []               # what he had Discord do
        self.http = self.bot.http
        for name in ("send_message", "get_message", "end_poll", "delete_message"):
            setattr(self.http, name, AsyncMock(side_effect=getattr(self, name)))
        for on, name, value in ((fritz_utils, "SCHEDULE_DB", self.db), (fritz_utils, "is_admin", self.is_admin)):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        self.channel = self.server()

    @staticmethod
    def is_admin(user_id, *, display_name=None):
        return (user_id, display_name) == (f"discord-{STEWARD}", f"n{STEWARD}")

    async def send_message(self, _, *, params):
        payload = params.payload
        number = discord.utils.time_snowflake(datetime.datetime.now(datetime.timezone.utc)) + len(self.did)
        closes = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=payload["poll"]["duration"])
        poll = {**payload["poll"], "expiry": closes.isoformat(),
                "answers": [{**answer, "answer_id": i} for i, answer in enumerate(payload["poll"]["answers"], 1)]}
        self.did.append(("send", payload))
        self.there[number] = {**_said(""), "id": str(number), "poll": poll}
        reference = payload.get("message_reference")
        if reference:
            asked = {**_said("a poll, please"), "id": str(reference["message_id"]), "author": _who(reference["message_id"])}
            self.there[number].update(type=19, message_reference=reference, referenced_message=asked)
        return self.there[number]

    async def get_message(self, channel_id, number):
        self.assertEqual(channel_id, CHANNEL)
        if number not in self.there:
            raise NOT_FOUND
        return self.there[number]

    async def end_poll(self, channel_id, number):
        self.did.append(("end", number))
        return self.there[number]

    async def delete_message(self, channel_id, number, **_):
        self.did.append(("delete", number))
        del self.there[number]

    def server(self, his=MAY, everyones=MAY) -> discord.TextChannel:
        roles = ((SERVER, "@everyone", everyones, {}), (HIS_ROLE, "Fritz", his, {"tags": {"bot_id": str(FRITZ)}}),
                 (MODERATORS, "Moderators", discord.Permissions(manage_messages=True), {}))
        guild = discord.Guild(state=self.bot._connection, data={
            "id": str(SERVER), "name": "The Harbour", "owner_id": "1", "emojis": [], "features": [],
            "roles": [{"id": str(number), "name": name, "permissions": str(may.value), "position": 0, "color": 0,
                       "colors": {"primary_color": 0, "secondary_color": None, "tertiary_color": None}, "hoist": False,
                       "managed": False, "mentionable": False, "flags": 0, **more} for number, name, may, more in roles],
            "members": [{"user": _who(FRITZ), **self.member(FRITZ)}],
            "channels": [{"id": str(number), "type": 0, "name": "general", "position": 0, "permission_overwrites": []}
                         for number in (CHANNEL, HARBOUR)]})
        self.bot._connection._add_guild(guild)
        return guild.get_channel(CHANNEL)

    @staticmethod
    def member(who: int) -> dict:
        return {"roles": [str(role) for role in {FRITZ: [HIS_ROLE], MOD: [MODERATORS]}.get(who, ())], "joined_at": None,
                "deaf": False, "mute": False, "flags": 0}

    def here(self, who=ANN, channel=None, webhook=False) -> discord_polls.Here:
        """For a message of theirs. It has their own number, so that a reply
        to it says whose it is."""
        asked = discord.Message(state=self.bot._connection, channel=channel or self.channel, data={
            **_said("a poll, please"), "id": str(who), "author": _who(who), **({} if webhook else {"member": self.member(who)})})
        return discord_polls.Here(asked, asyncio.get_running_loop())

    async def put_up(self, question="Which day?", answers=("Friday", "Saturday"), hours=24.0, multiple=False, **where) -> str:
        return await asyncio.to_thread(self.here(**where).put_up, question, list(answers), hours, multiple)

    async def see_to(self, do="look", quoting=False, **where) -> str:
        return await asyncio.to_thread(self.here(**where).see_to, do, quoting)

    def votes(self, *counts, closed=False):
        [poll] = [message["poll"] for message in self.there.values()]
        poll["results"] = {"is_finalized": closed, "answer_counts": [
            {"id": i, "count": count, "me_voted": False} for i, count in enumerate(counts, 1) if count]}

    @contextlib.contextmanager
    def later(self, hours):
        """So much later, by his clock."""
        now = time.time
        with patch.object(discord_polls.time, "time", lambda: now() + hours * 3600):
            yield

    def closes(self) -> str:
        """When the poll that is there closes, as he says it."""
        [message] = self.there.values()
        at = datetime.datetime.fromisoformat(message["poll"]["expiry"])
        return stamp(at)[:-8]          # but for the last seconds of it: Discord's clock isn't his

    def assertSays(self, said, *parts):
        for part in parts:
            self.assertIn(part, said)


class TestOneIsPutUp(PollCase):
    async def test_what_discord_is_sent(self):
        said = await self.put_up("  Which\nday? ", ["Friday", " Saturday  night "], 48)
        [(_, sent)] = self.did
        self.assertEqual(sent["poll"], {
            "question": {"text": "Which day?"}, "allow_multiselect": False, "duration": 48, "layout_type": 1,
            "answers": [{"poll_media": {"text": "Friday"}}, {"poll_media": {"text": "Saturday night"}}]})
        self.assertEqual({k: v for k, v in sent["message_reference"].items() if k != "type"},
                         {"message_id": ANN, "channel_id": CHANNEL, "guild_id": SERVER, "fail_if_not_exists": False})
        self.assertEqual(sent["allowed_mentions"], {"parse": []}, "it pings nobody, whoever asked among them")
        self.assertTrue(said.startswith("POSTED: "))
        two_days = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=2)
        self.assertRegex(said, r"It closes <t:(\d+):F> \(<t:\1:R>\)\. Everyone")
        self.assertAlmostEqual(int(said.split("<t:")[1].split(":")[0]), two_days.timestamp(), delta=30)

    async def test_more_than_one_answer_each(self):
        await self.put_up(multiple=True)
        self.assertIs(self.did[0][1]["poll"]["allow_multiselect"], True)

    async def test_for_as_long_as_discord_has(self):
        for hours, lasts, says in ((0.5, 1, discord_polls.SHORTEST), (0, 1, discord_polls.SHORTEST), (1, 1, ""), (1.2, 2, ""),
                                   (768, 768, ""), (769, 768, discord_polls.LONGEST), (float("inf"), 768, discord_polls.LONGEST)):
            with self.subTest(hours=hours):
                self.did.clear()
                self.there.clear()
                said = await self.put_up(hours=hours)
                self.assertEqual(self.did[0][1]["poll"]["duration"], lasts)
                self.assertIn(f"R>).{says} Everyone", said)

    async def test_what_no_poll_is_made_of(self):
        long = "x" * 56
        for question, answers, says in (
                (" ", ["a", "b"], "FAILED: it has no question."),
                ("Which?", ["Tea", "tea ", " "], "FAILED: it has 1 different answers, and a poll takes 2 to 10."),
                ("Which?", [str(i) for i in range(11)], "FAILED: it has 11 different answers"),
                ("Which?", ["Tea", long], f'FAILED: "{long}" is 56 characters, and Discord takes 55 at most.'),
                ("x" * 301, ["a", "b"], "FAILED: the question is 301 characters, and Discord takes 300 at most.")):
            with self.subTest(says=says):
                said = await self.put_up(question, answers)
                self.assertTrue(said.startswith(says), said)
                self.assertIn(discord_polls.NOT_UP, said)
        self.assertEqual(self.did, [])
        self.assertIn("POSTED", await self.put_up("x" * 300, ["x" * 55, *map(str, range(9))]))

    async def test_each_answer_once_as_it_was_first_given(self):
        await self.put_up(answers=["Tea", "Coffee", "", "TEA", "Water"])
        self.assertEqual([one["poll_media"]["text"] for one in self.did[0][1]["poll"]["answers"]], ["Tea", "Coffee", "Water"])

    async def test_where_he_may_not(self):
        for without, lacks in (({"send_polls": False}, "Create Polls"), ({"read_message_history": False}, "Read Message History"),
                               ({"send_polls": False, "read_message_history": False}, "Create Polls and Read Message History")):
            may = discord.Permissions(MAY.value)
            may.update(**without)
            # @everyone's are his as well.
            self.channel = self.server(his=may, everyones=may)
            self.assertEqual(await self.put_up(), discord_polls.HE_MAY_NOT.format(lacks=lacks))
        self.assertEqual(self.did, [])

    async def test_for_somebody_who_may_not_themself(self):
        """The server says who may put up a poll: he is no way round it."""
        may = discord.Permissions(MAY.value)
        may.update(send_polls=False)
        self.channel = self.server(everyones=may)
        self.assertEqual(await self.put_up(), discord_polls.THEY_MAY_NOT)
        self.channel = self.server()
        self.assertEqual(await self.put_up(webhook=True), discord_polls.THEY_MAY_NOT, "a webhook is nobody there")
        self.assertEqual(self.did, [])

    async def test_in_a_thread_of_a_channel_he_does_not_know(self):
        thread = discord.Thread(guild=self.channel.guild, state=self.bot._connection, data={
            "id": "5151", "parent_id": "1", "owner_id": str(ANN), "name": "days", "type": 11, "message_count": 1, "member_count": 1,
            "thread_metadata": {"archived": False, "auto_archive_duration": 60, "archive_timestamp": "2026-12-23T12:00:00+00:00"}})
        self.assertEqual(await self.put_up(channel=thread),
                         discord_polls.HE_MAY_NOT.format(lacks="Create Polls and Read Message History"))

    async def test_what_goes_wrong(self):
        for wrong, says in ((REFUSES, "FAILED: Discord wouldn't have it (Invalid channel type)."), (RuntimeError("Which day?"), discord_here.BROKE)):
            self.http.send_message.side_effect = wrong
            with self.subTest(says=says), self.assertLogs("discord_here", "WARNING") as logged:
                self.assertEqual(await self.put_up(), says)
                self.assertNotIn("Which day?", "".join(logged.output))
        self.http.send_message.side_effect = self.send_message
        self.assertIn("POSTED", await self.put_up(), "and the next is no worse off")


class TestOneAtATime(PollCase):
    async def test_until_it_closes(self):
        await self.put_up()
        said = await self.put_up("Which hour?", who=BOB)
        self.assertSays(said, "FAILED: a poll of mine is open in this channel until ", self.closes(), discord_polls.NOT_UP)
        self.assertEqual(len(self.did), 1)
        with self.later(24.1):
            self.assertIn("POSTED", await self.put_up("Which hour?"))

    async def test_in_each_channel(self):
        await self.put_up()
        self.assertIn("POSTED", await self.put_up(channel=self.channel.guild.get_channel(HARBOUR)))

    async def test_not_once_somebody_took_it_away(self):
        await self.put_up()
        self.there.clear()
        self.assertIn("POSTED", await self.put_up("Which hour?"))

    async def test_two_at_once(self):
        sending, answers = asyncio.Event(), asyncio.Event()

        async def slowly(*how, **more):
            sending.set()
            await answers.wait()
            return await self.send_message(*how, **more)
        self.http.send_message.side_effect = slowly
        first = asyncio.create_task(self.put_up())
        await sending.wait()
        self.assertEqual(await self.put_up("Which hour?", who=BOB), discord_polls.GOING_UP)
        answers.set()
        self.assertIn("POSTED", await first)
        self.assertEqual(len(self.did), 1)

    async def test_he_knows_of_it_once_he_is_started_anew(self):
        """It is in fritz.db: where it is, and when it closes, and no more."""
        self.assertFalse(self.here().one())
        await self.put_up()
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            [(channel, message, closes_at)] = conn.execute("SELECT * FROM polls")
        self.assertEqual((channel, [message]), (CHANNEL, list(self.there)))
        self.assertAlmostEqual(closes_at, time.time() + 24 * 3600, delta=30)
        self.assertTrue(self.here(BOB).one())
        self.assertFalse(self.here(channel=self.channel.guild.get_channel(HARBOUR)).one())

    async def test_he_can_be_asked_for_a_week_how_one_went(self):
        await self.put_up()
        for days, still in ((1.5, True), (7.9, True), (8.1, False)):
            with self.later(days * 24):
                self.assertIs(self.here().one(), still)
                self.assertIs(await self.see_to() == discord_polls.NONE_HERE, not still)

    async def test_no_poll_is_told_of_where_that_cannot_be_read(self):
        with patch.object(discord_polls.sqlite3, "connect", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("discord_polls", "WARNING"):
            self.assertIs(self.here().one(), False)


class TestDiscordIsSlow(PollCase):
    async def test_it_goes_up_all_the_same(self):
        """He says he can't tell, and knows of it once it is there."""
        answers = asyncio.Event()

        async def slowly(*how, **more):
            await answers.wait()
            return await self.send_message(*how, **more)
        self.http.send_message.side_effect = slowly
        with patch.object(discord_here, "TIMEOUT_S", 0.05), self.assertLogs("discord_here", "WARNING"):
            self.assertEqual(await self.put_up(), discord_here.NO_WORD)
        self.assertEqual(await self.put_up("Which hour?"), discord_polls.GOING_UP, "nor is there a second")
        self.assertFalse(self.here().one())
        answers.set()
        for _ in range(100):
            if self.here().one():
                break
            await asyncio.sleep(0.01)
        self.assertEqual((self.here().one(), len(self.did)), (True, 1))


class TestSeeingToOne(PollCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.put = await self.put_up(who=ANN)
        [(self.number, self.was)] = self.there.items()
        self.did.clear()

    async def test_how_it_stands(self):
        self.votes(1, 3)
        said = await self.see_to(who=BOB)
        self.assertSays(said, f'"Which day?"\n- Friday: 1 vote\n- Saturday: 3 votes\nIt closes {self.closes()}')
        self.assertNotIn("more than one", said)
        self.assertEqual(self.did, [])
        self.there[self.number]["poll"]["allow_multiselect"] = True
        self.votes(0, 2)
        self.assertSays(await self.see_to(), "- Friday: 0 votes\n- Saturday: 2 votes\n", "Each of them may choose more than one.")
        with self.later(25):
            self.assertSays(await self.see_to(), "- Saturday: 2 votes\nIt has closed. Each of them")

    async def test_discord_gives_no_votes(self):
        """There are none, or it left them out: which, he can't say."""
        for left_out in (True, False):
            if not left_out:
                self.votes(0, 0)
            self.assertIs("results" in self.there[self.number]["poll"], not left_out)
            self.assertSays(await self.see_to(), f'"Which day?"\n- Friday\n- Saturday\n{discord_polls.NO_VOTES}\nIt closes ')

    async def test_who_may_have_it_closed_or_taken_away(self):
        for do in ("close", "remove"):
            self.assertEqual(await self.see_to(do, who=BOB), discord_polls.NOT_THEIRS)
            self.assertEqual(self.did, [])
        # Once the message that asked for it is gone, nobody can be told by it.
        self.there[self.number]["referenced_message"] = None
        self.assertEqual(await self.see_to("remove", who=ANN), discord_polls.NOT_THEIRS)
        for who in (MOD, STEWARD):
            self.did.clear()
            self.assertIn("CLOSED, and Discord says", await self.see_to("close", who=who))
            self.assertEqual(self.did, [("end", self.number)])
            await self.put_up("And?")
            self.there = {self.number: self.there[self.number]}
            discord_polls._keep(CHANNEL, self.number, time.time() + 3600)

    async def test_closed(self):
        self.votes(2, 1)
        said = await self.see_to("close")
        self.assertEqual(self.did, [("end", self.number)])
        self.assertTrue(said.startswith(discord_polls.CLOSED + '"Which day?"\n- Friday: 2 votes\n- Saturday: 1 vote'), said)
        self.assertClosed(said)
        self.did.clear()
        again = await self.see_to("close")
        self.assertTrue(again.startswith(discord_polls.CLOSED_BEFORE + '"Which day?"'), again)
        self.assertClosed(again)
        self.assertEqual(self.did, [], "and Discord would refuse it")
        self.assertIn("POSTED", await self.put_up("Which hour?"), "there is room for the next")

    def assertClosed(self, said):
        """With no word of when: it was to be tomorrow."""
        self.assertTrue(said.endswith("\nIt has closed."), said)
        self.assertNotIn("<t:", said)

    async def test_closed_though_discord_s_word_of_it_was_lost(self):
        """The library's second try is then refused, as it is closed."""
        self.http.end_poll.side_effect = discord.HTTPException(
            MagicMock(status=400, reason="Bad Request"), {"code": 520001, "message": "Poll expired"})
        said = await self.see_to("close")
        self.assertTrue(said.startswith(discord_polls.CLOSED), said)
        self.assertClosed(said)
        self.assertIn("POSTED", await self.put_up("Which hour?"), "there is room for the next")

    async def test_or_he_was_gone_before_it_came(self):
        self.votes(2, 1, closed=True)
        self.assertClosed(await self.see_to())
        self.assertAlmostEqual(discord_polls._kept(CHANNEL)[1], time.time(), delta=30)
        discord_polls._keep(CHANNEL, self.number, time.time() + 3600)
        self.assertIn("POSTED", await self.put_up("Which hour?"))

    async def test_discord_s_word_comes_once_the_channel_has_the_next(self):
        """That one stays the channel's."""
        for do, does, said in (("close", self.http.end_poll, discord_polls.CLOSED), ("remove", self.http.delete_message, discord_polls.REMOVED)):
            asked, answers = asyncio.Event(), asyncio.Event()

            async def slowly(*_, **__):
                asked.set()
                await answers.wait()
                return self.was
            does.side_effect = slowly
            first = asyncio.create_task(self.see_to(do))
            await asked.wait()
            self.there.clear()
            self.assertIn("POSTED", await self.put_up("Which hour?"))
            [new] = self.there
            answers.set()
            self.assertTrue((await first).startswith(said))
            self.assertEqual(discord_polls._kept(CHANNEL)[0], new, do)
            self.assertIn("It closes", await self.see_to())

    async def test_nor_is_it_taken_away_by_what_somebody_else_wrote(self):
        """A moderator's reply has him read the other's words with theirs."""
        def replies_to(who):
            here = self.here(MOD)
            here._asked.reference = MagicMock(resolved=discord.Message(state=self.bot._connection, channel=self.channel, data={
                **_said("take it away, Fritz"), "id": "77", "author": _who(who)}))
            return here
        self.assertEqual(await asyncio.to_thread(replies_to(BOB).see_to, "remove", True), discord_polls.NOT_ON_A_REPLY)
        self.assertEqual(self.did, [])
        self.assertEqual(await self.see_to("remove", quoting=True, who=BOB), discord_polls.NOT_THEIRS)
        # His own, theirs, and one Discord didn't show him the words of.
        for whose, quoting in ((FRITZ, True), (MOD, True), (BOB, False)):
            self.assertEqual(await asyncio.to_thread(replies_to(whose).see_to, "remove", quoting), discord_polls.REMOVED)
            self.setUpAnother()
        self.assertIn("CLOSED", await asyncio.to_thread(replies_to(BOB).see_to, "close", True), "which keeps the votes")

    def setUpAnother(self):
        """The same poll, there again."""
        self.there[self.number] = self.was
        discord_polls._keep(CHANNEL, self.number, time.time() + 3600)

    async def test_taken_away(self):
        self.assertEqual(await self.see_to("remove"), discord_polls.REMOVED)
        self.assertEqual(self.did, [("delete", self.number)])
        self.assertFalse(self.here().one())
        self.assertEqual(await self.see_to(), discord_polls.NONE_HERE)
        self.assertIn("POSTED", await self.put_up())

    async def test_taken_away_though_discord_s_word_of_it_was_lost(self):
        """The library's second try finds nothing there."""
        self.http.delete_message.side_effect = NOT_FOUND
        self.assertEqual(await self.see_to("remove"), discord_polls.REMOVED)
        self.assertFalse(self.here().one())

    async def test_somebody_else_took_it_away(self):
        self.there.clear()
        self.assertEqual(await self.see_to(), discord_polls.NONE_HERE)
        self.assertFalse(self.here().one())

    async def test_discord_will_not(self):
        self.http.end_poll.side_effect = REFUSES
        with self.assertLogs("discord_here", "WARNING"):
            self.assertEqual(await self.see_to("close"), "FAILED: Discord wouldn't have it (Invalid channel type).")
        self.assertIn("It closes", await self.see_to(), "it is as it was")
        self.http.delete_message.side_effect = discord.HTTPException(MagicMock(status=503, reason="Unavailable"), None)
        with self.assertLogs("discord_here", "WARNING"):
            self.assertEqual(await self.see_to("remove"), "FAILED: Discord wouldn't have it (503).")
        self.assertTrue(self.here().one())


class TestWhichTurnsHaveThem(Asked):
    """main_discord hands them to a turn in a server: not in a direct
    message, where nobody else would vote, nor to /ask, seen by one."""

    def ask_stuff(self, *how, **more):
        self.more = more
        return super().ask_stuff(*how, **more)

    async def test_in_a_server(self):
        await self.ask("a poll, please")
        polls = self.more["polls"]
        self.assertIsInstance(polls, discord_polls.Here)
        self.assertEqual((polls._asked.author.id, polls._channel.id, polls._loop), (4242, CHANNEL, asyncio.get_running_loop()))

    async def test_nowhere_else(self):
        await self.ask("a poll, please", channel=self.dm())
        self.assertIsNone(self.more["polls"])


class _Agent:
    def stream(self, *_, **__):
        return iter(())


class TestHisTools(unittest.TestCase):
    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        self.polls = MagicMock(spec=discord_polls.Here)
        self.polls.put_up.return_value, self.polls.see_to.return_value = "POSTED: so", "It stands."

    def offered(self, one=False, **metadata) -> list[dict]:
        """What each agent that was built for these turns is offered."""
        self.polls.one.return_value = one
        built = []

        def create(model, tools=None, **_):
            built.append({t.name: t for t in tools})
            return _Agent()
        with patch.object(mister_fritz, "create_agent", create), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            mister_fritz.executor({"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []},
                                  config={"metadata": {"user_id": "discord-1", "channel_id": 100, "surface": "discord",
                                                       "schedule_manager": self.manager, **metadata}})
        return built

    manager = MagicMock()

    def test_offered_where_there_are_polls(self):
        [none] = self.offered()
        self.assertFalse({"create_poll", "channel_poll"} & set(none))
        [first] = self.offered(polls=self.polls)
        self.assertIn("create_poll", first)
        self.assertNotIn("channel_poll", first)
        [with_one] = self.offered(polls=self.polls, one=True)
        self.assertLessEqual({"create_poll", "channel_poll"}, set(with_one))
        self.assertEqual(self.offered(polls=self.polls) + self.offered(polls=self.polls, one=True) + self.offered(), [], "each is kept")

    def test_through_a_real_agent(self):
        """The turn's polls reach the tool, in the config that the agent hands it."""
        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "create_poll", "id": "c1", "args": {
                "question": "Which day?", "answers": ["Friday", "Saturday"], "hours": 48}}]),
            AIMessage(content="It is up, sir.")]))
        told = []
        self.polls.one.return_value = False
        with patch.object(mister_fritz, "ollama_instance", model), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            mister_fritz.ask_stuff("a poll, please", mister_fritz.MessageSource.DISCORD_TEXT, "discord-1", told.append, surface="discord",
                                   thread_id="polls-real-agent", polls=self.polls, quoted="Friday or Saturday?")
        self.polls.put_up.assert_called_once_with("Which day?", ["Friday", "Saturday"], 48, False)
        self.assertEqual(told, [mister_fritz.TOOL_NOTICES["create_poll"]])

    def config(self, **flags) -> dict:
        turn = mister_fritz._TurnFlags()
        for name, value in flags.items():
            setattr(turn, name, value)
        return {"metadata": {"polls": self.polls, "turn_flags": turn}}

    def create(self, config, **more):
        return agent_tools.create_poll.invoke({"question": "Which day?", "answers": ["Friday", "Saturday"], **more}, config=config)

    def test_a_poll_is_put_up_by_the_turn_s_own(self):
        self.assertEqual(self.create(self.config()), "POSTED: so")
        self.polls.put_up.assert_called_once_with("Which day?", ["Friday", "Saturday"], 24, False)
        self.create(self.config(), hours="2", multiple=True)
        self.polls.put_up.assert_called_with("Which day?", ["Friday", "Saturday"], 2, True)

    def test_not_after_the_owner_s_mail_or_the_web(self):
        mail = self.config(untrusted=True)
        self.assertEqual(self.create(mail), f"FAILED: {google_mcp.NOT_AFTER_READING}")
        looked = self.config()
        self.assertFalse(google_mcp.looked_up_this_turn(looked))
        google_mcp.reads_the_web(looked)
        self.assertEqual(self.create(looked), agent_tools.POLL_AFTER_THE_WEB)
        self.polls.put_up.assert_not_called()
        # One they reply to is no page: "make a poll of this".
        quoted = self.config(quoted="Friday or Saturday?", read_the_web=True)
        self.assertEqual(self.create(quoted), "POSTED: so")
        google_mcp.reads_the_web(quoted)
        self.assertEqual(self.create(quoted), agent_tools.POLL_AFTER_THE_WEB, "but one may be read besides")

    def test_seeing_to_one(self):
        for asks, do in (({}, "look"), ({"do": "close"}, "close"), ({"do": "remove"}, "remove")):
            for quoted in ("", "so"):
                config = self.config(quoted=quoted, read_the_web=bool(quoted))
                self.assertEqual(agent_tools.channel_poll.invoke(asks, config=config), "It stands.")
                self.polls.see_to.assert_called_with(do, bool(quoted))

    def test_none_is_taken_away_after_the_owner_s_mail_or_the_web(self):
        for read in ("untrusted", "looked_up"):
            config = self.config(**{read: True})
            for do in ("look", "close"):
                self.assertEqual(agent_tools.channel_poll.invoke({"do": do}, config=config), "It stands.")
            self.polls.see_to.reset_mock()
            self.assertEqual(agent_tools.channel_poll.invoke({"do": "remove"}, config=config), agent_tools.POLL_NOT_REMOVED)
            self.polls.see_to.assert_not_called()

    def test_what_he_is_told_of_them(self):
        """What Discord takes, and what their answers begin with."""
        said = agent_tools.create_poll.description
        for told in (f"at most {discord_polls.QUESTION_CHARS} characters", f"{discord_polls.FEWEST_ANSWERS} to {discord_polls.MOST_ANSWERS} things",
                     f"at most {discord_polls.ANSWER_CHARS} characters", f"{discord_polls.FEWEST_HOURS} to {discord_polls.MOST_HOURS} (32 days)"):
            self.assertIn(told, said)
        self.assertTrue(discord_polls.POSTED.startswith("POSTED"))
        every = [value for name, value in vars(discord_polls).items() if name.isupper() and isinstance(value, str) and name not in (
            "NOT_UP", "POSTED", "SHORTEST", "LONGEST", "CLOSED", "CLOSED_BEFORE", "REMOVED", "NO_VOTES")]
        self.assertEqual([one for one in every if not one.startswith("FAILED: ")], [])
        self.assertEqual(set(agent_tools.POLL_LINES), {agent_tools.create_poll.name, agent_tools.channel_poll.name})
        self.assertLessEqual(set(agent_tools.POLL_LINES), set(mister_fritz.TOOL_NOTICES))


class TestAPollInWords(unittest.TestCase):
    def poll(self, *counts) -> discord.Poll:
        message = types.SimpleNamespace(_state=None, created_at=datetime.datetime(2026, 12, 23, tzinfo=datetime.timezone.utc))
        return discord.Poll._from_data(message=message, state=None, data={
            "question": {"text": "Which day?"}, "expiry": "2026-12-24T00:00:00+00:00", "allow_multiselect": False, "layout_type": 1,
            "answers": [{"answer_id": i, "poll_media": {"text": day}} for i, day in enumerate(("Friday", "Saturday"), 1)],
            **({"results": {"is_finalized": False, "answer_counts": [
                {"id": i, "count": count, "me_voted": False} for i, count in enumerate(counts, 1)]}} if counts else {})})

    def test_its_votes_where_there_are_any(self):
        self.assertEqual(discord_polls.in_words(self.poll()), "[A poll:]\nWhich day?\n- Friday\n- Saturday")
        self.assertEqual(discord_polls.in_words(self.poll(0, 1)), "[A poll:]\nWhich day?\n- Friday (0 votes)\n- Saturday (1 vote)")


if __name__ == "__main__":
    unittest.main()
