"""The relay tool (plan 12, PR 9): agent_tools.make_relay_tool and its guard
(decision 25), relay_agent.deliver on the bot's side, where mister_fritz
offers it, and what main_discord gives it.

deliver runs the real relay_store against a temp database, as /tell's tests
do (TellTestCase): what can go wrong is the tool and the store disagreeing
about what a row, a refusal or a charge means.
"""
import ast
import asyncio
import inspect
import pathlib
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from langchain_core.messages import HumanMessage

import agent_tools
import fritz_utils
import google_mcp
import gw2_tools
import main_discord
import mister_fritz
import relay_agent
import relay_format
import relay_service
import relay_store
from mister_fritz import executor
from test_mister_fritz import _RecordingAgent
from test_tell_command import (
    GUILD_ID,
    RECIPIENT,
    RECIPIENT_SNOWFLAKE,
    SENDER,
    SENDER_SNOWFLAKE,
    TellTestCase,
    _http_error,
    _member,
)

OTHER_GUILD = 13579
BOBBY_SNOWFLAKE = 333333333333333333
_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"


def _person(uid, name, display=None, nick=None, bot=False):
    member = _member(uid=uid, name=name, display=nick or display or name, bot=bot)
    member.global_name = display or name
    member.nick = nick
    return member


class _Guild:
    """A server, as fetch_member and query_members answer for it."""

    def __init__(self, gid, name, members):
        self.id = gid
        self.name = name
        self.members = {m.id: m for m in members}
        self.fetch_member = AsyncMock(side_effect=self._fetch)
        self.query_members = AsyncMock(side_effect=self._query)

    async def _fetch(self, uid):
        if uid in self.members:
            return self.members[uid]
        raise _http_error(discord.NotFound, 404, 10007)

    async def _query(self, query, limit, cache):
        q = query.casefold()
        return [m for m in self.members.values()
                if any(isinstance(n, str) and n.casefold().startswith(q)
                       for n in (m.name, m.global_name, m.nick))][:limit]


def _client(*guilds):
    client = MagicMock()
    client.user.id = 999
    client.guilds = list(guilds)
    client.get_guild = lambda gid: next((g for g in guilds if g.id == gid), None)
    return client


class TestDeliver(TellTestCase):
    """deliver in a guild turn unless a test says otherwise: there, what
    /tell says to its sender alone goes to their DMs."""

    def setUp(self):
        super().setUp()
        self.alice = _person(SENDER_SNOWFLAKE, "alice", "Alice")
        self.bob = _person(RECIPIENT_SNOWFLAKE, "bob", "Bob")
        self.guild = _Guild(GUILD_ID, "The Study", [self.alice, self.bob])
        self.client = _client(self.guild)

    async def deliver(self, name="Bob", body="She will be a little late.", guild_id=GUILD_ID,
                      mentions=(), client=None):
        return await relay_agent.deliver(client or self.client, sender=SENDER, guild_id=guild_id,
                                         name=name, body=body, mentions=mentions)

    async def in_a_dm(self, **kw):
        return await self.deliver(guild_id=None, **kw)

    def add(self, *members):
        for member in members:
            self.guild.members[member.id] = member

    def assert_nothing_sent(self):
        self.bob.send.assert_not_awaited()
        self.assertEqual(self.rows(), [])

    async def test_carried_as_tell_carries_it_with_his_wording_owned(self):
        said = await self.deliver()
        self.assertTrue(said.startswith("DELIVERED: carried by DM to @bob"), said)
        self.assertIn("copy", said)
        self.bob.send.assert_awaited_once()
        sent = self.bob.send.await_args.kwargs
        self.assertEqual(sent["embed"].description, "She will be a little late.")
        self.assertTrue(sent["embed"].author.name.startswith("@alice"))
        footer = sent["embed"].footer.text
        self.assertTrue(footer.startswith(relay_format.FOOTER_ASKED + " The Study."), footer)
        self.assertIn("the wording is mine", footer)
        self.assertIsNotNone(sent["view"])
        self.assert_no_mentions(sent["allowed_mentions"])
        [row] = self.rows()
        self.assertEqual((row["status"], row["composed"], row["guild_id"], row["sender_id"],
                          row["recipient_id"]),
                         (relay_store.STATUS_DELIVERED, 1, GUILD_ID, SENDER, RECIPIENT))
        self.assertIsNotNone(row["dm_message_id"])
        self.assertEqual([e["event"] for e in self.audit_events()], ["relay_sent"])
        # Their copy: the words were his, so this is where they see them.
        self.alice.send.assert_awaited_once()
        copy = self.alice.send.await_args.kwargs
        self.assertTrue(copy["embed"].footer.text.startswith(relay_format.FOOTER_ASKED_RECEIPT))
        self.assertEqual(copy["embed"].description, "She will be a little late.")
        self.assert_no_mentions(copy["allowed_mentions"])

    async def test_a_reply_to_it_is_known_as_a_relay(self):
        """relay_kind reads the footer back, so a reply routes, and a reply
        to the sender's copy is told it reaches no one."""
        await self.deliver()
        for sent, kind in ((self.bob.send.await_args, "relay"), (self.alice.send.await_args, "receipt")):
            message = MagicMock(spec=discord.Message)
            message.author.id = 999
            message.embeds = [sent.kwargs["embed"]]
            with self.subTest(kind=kind):
                self.assertEqual(relay_format.relay_kind(message, self.client.user), kind)

    async def test_without_a_copy_it_says_so(self):
        self.alice.send.side_effect = _http_error(discord.Forbidden, 403, 50007)
        said = await self.deliver()
        self.assertTrue(said.startswith("DELIVERED"))
        self.assertIn("could not leave them a copy", said)

    # -- whom: a mention by any name, a search by username alone ------------

    async def test_someone_they_mentioned_answers_by_any_name_without_a_search(self):
        self.bob.nick = "Robert"
        said = await self.deliver(name="Robert", mentions=(RECIPIENT_SNOWFLAKE,))
        self.assertTrue(said.startswith("DELIVERED"), said)
        self.guild.query_members.assert_not_awaited()

    async def test_a_mention_of_someone_else_is_no_answer_for_the_name(self):
        """"tell @Carol that Bob says hi": Carol is mentioned, Bob asked for."""
        carol = _person(444444444444444444, "carol", "Carol")
        self.add(carol)
        said = await self.deliver(mentions=(carol.id,))
        self.assertTrue(said.startswith("DELIVERED: carried by DM to @bob"), said)
        carol.send.assert_not_awaited()

    async def test_two_mentioned_who_answer_to_the_name_are_asked_about(self):
        bobby = _person(BOBBY_SNOWFLAKE, "bobby", "Bobby", nick="Bob")
        self.add(bobby)
        said = await self.deliver(mentions=(RECIPIENT_SNOWFLAKE, BOBBY_SNOWFLAKE))
        self.assertTrue(said.startswith('AMBIGUOUS: more than one member answers to "Bob"'), said)
        for handle in ("@bob", "@bobby"):
            self.assertIn(handle, said)
        bobby.send.assert_not_awaited()
        self.assert_nothing_sent()

    async def test_a_name_anyone_may_go_by_is_asked_about_not_sent_to(self):
        """A nickname or display name is anyone's to take; a username, no one
        else's. Found by a search, only a username is sent to."""
        mallory = _person(888888888888888888, "mallory", "Mallory", nick="Sam")
        self.add(mallory)
        said = await self.deliver(name="Sam")
        self.assertEqual(said, relay_agent.BORROWED.format(name='"Sam"', who="@mallory · Sam"))
        mallory.send.assert_not_awaited()
        self.assert_nothing_sent()

    async def test_a_username_another_goes_by_is_asked_about(self):
        mallory = _person(888888888888888888, "mallory", "Mallory", nick="bob")
        self.add(mallory)
        said = await self.deliver()
        self.assertTrue(said.startswith('AMBIGUOUS: more than one member answers to "Bob"'), said)
        mallory.send.assert_not_awaited()
        self.assert_nothing_sent()

    async def test_a_name_only_begun_is_offered_and_not_sent_to(self):
        said = await self.deliver(name="Bo")
        self.assertTrue(said.startswith('AMBIGUOUS: no one answers to "Bo" exactly'), said)
        self.assertIn("@bob", said)
        self.assertNotIn("@alice", said)                       # never themselves
        self.assert_nothing_sent()

    async def test_a_search_too_full_to_be_sure_of_sends_nothing(self):
        """Discord returns a page; whoever is past it is not seen, and one who
        is might only seem to be the one."""
        self.add(_person(1001, "bobcat"), _person(1002, "bobsled"))
        with patch.object(relay_agent, "MAX_FOUND", 3):
            said = await self.deliver()
        self.assertEqual(said, relay_agent.TOO_MANY.format(name='"Bob"'))
        self.assert_nothing_sent()

    async def test_no_one_by_that_name(self):
        said = await self.deliver(name="Carol")
        self.assertEqual(said, relay_agent.NO_ONE.format(name='"Carol"'))
        self.assert_nothing_sent()

    async def test_case_and_spacing_aside(self):
        self.bob.global_name = "Bob  Vimes"
        said = await self.deliver(name="bob vimes", mentions=(RECIPIENT_SNOWFLAKE,))
        self.assertTrue(said.startswith("DELIVERED"), said)

    # -- where: a guild's own server, or each a DM's sender shares ----------

    async def test_a_dm_looks_in_each_server_they_share(self):
        stranger_bob = _person(666666666666666666, "bob", "Bob")
        elsewhere = _Guild(OTHER_GUILD, "Not Theirs", [stranger_bob])   # they are not a member
        said = await self.in_a_dm(client=_client(elsewhere, self.guild))
        self.assertTrue(said.startswith("DELIVERED"), said)
        elsewhere.query_members.assert_not_awaited()
        stranger_bob.send.assert_not_awaited()
        [row] = self.rows()
        self.assertEqual(row["guild_id"], GUILD_ID)

    async def test_one_person_in_two_shared_servers_is_one_person(self):
        second = _Guild(OTHER_GUILD, "Also Theirs", [self.alice, self.bob])
        said = await self.in_a_dm(client=_client(second, self.guild))
        self.assertTrue(said.startswith("DELIVERED"), said)
        self.bob.send.assert_awaited_once()

    async def test_a_dm_finds_a_shared_server_past_fritz_s_first_ten(self):
        others = [_Guild(OTHER_GUILD + i, f"Other {i}", [self.bob]) for i in range(12)]
        said = await self.in_a_dm(client=_client(*others, self.guild))
        self.assertTrue(said.startswith("DELIVERED"), said)

    async def test_a_dm_with_no_shared_server(self):
        lonely = _Guild(OTHER_GUILD, "Elsewhere", [self.bob])
        said = await self.in_a_dm(client=_client(lonely))
        self.assertEqual(said, relay_agent.NO_SERVER)
        self.assert_nothing_sent()

    async def test_a_guild_turn_looks_in_its_own_server_alone(self):
        elsewhere = _Guild(OTHER_GUILD, "Elsewhere", [self.alice, _person(777777777777777777, "carol")])
        said = await self.deliver(name="carol", client=_client(self.guild, elsewhere))
        self.assertEqual(said, relay_agent.NO_ONE.format(name='"carol"'))
        elsewhere.fetch_member.assert_not_awaited()

    async def test_a_slow_lookup_sends_nothing(self):
        async def slow(**kw):
            await asyncio.sleep(5)
        self.guild.query_members.side_effect = slow
        with patch.object(relay_agent, "LOOKUP_SEC", 0.05):
            said = await self.deliver()
        self.assertEqual(said, relay_agent.SLOW)
        self.assert_nothing_sent()

    async def test_a_lookup_that_breaks_sends_nothing(self):
        self.guild.query_members.side_effect = RuntimeError("gateway")
        self.assertEqual(await self.deliver(), relay_agent.LOOKUP_BROKE)
        self.assert_nothing_sent()

    # -- refusals: one answer, one schedule, and in a server, privately -----

    async def test_in_a_dm_a_block_and_a_closed_inbox_read_alike(self):
        relay_store.block(RECIPIENT, SENDER)
        blocked = await self.in_a_dm()
        self.bob.send.assert_not_awaited()
        relay_store.unblock(RECIPIENT, SENDER)
        self.bob.send.side_effect = _http_error(discord.Forbidden, 403, 50007)
        closed = await self.in_a_dm()
        self.assertEqual(blocked, closed)
        self.assertEqual(blocked, "FAILED: " + relay_store.REFUSED)
        self.assertEqual([r["status"] for r in self.rows()], [relay_store.STATUS_REFUSED] * 2)
        self.assertEqual([e["event"] for e in self.audit_events()], ["relay_refused"] * 2)
        self.alice.send.assert_not_awaited()

    async def test_in_a_server_the_reason_goes_to_their_dms_not_the_channel(self):
        relay_store.block(RECIPIENT, SENDER)
        blocked = await self.deliver()
        relay_store.unblock(RECIPIENT, SENDER)
        self.bob.send.side_effect = _http_error(discord.Forbidden, 403, 50007)
        closed = await self.deliver()
        self.assertEqual((blocked, closed), (relay_agent.TOLD_PRIVATELY,) * 2)
        self.assertNotIn("accepting", blocked)
        told = [c.args[0] for c in self.alice.send.await_args_list]
        self.assertEqual(len(told), 2)
        self.assertEqual(told[0], told[1])
        self.assertIn(relay_store.REFUSED, told[0])
        self.assertIn("@bob", told[0])
        self.assert_no_mentions(self.alice.send.await_args.kwargs["allowed_mentions"])

    async def test_in_a_server_a_limit_is_told_privately_too(self):
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            said = await self.deliver()
        self.assertEqual(said, relay_agent.TOLD_PRIVATELY)
        self.assertIn("switched off", self.alice.send.await_args.args[0])

    async def test_a_reason_that_cannot_reach_them_is_not_said_either(self):
        self.alice.send.side_effect = _http_error(discord.Forbidden, 403, 50007)
        relay_store.block(RECIPIENT, SENDER)
        self.assertEqual(await self.deliver(), relay_agent.NOT_TOLD)

    async def test_a_refusal_s_window_runs_from_the_send_not_the_lookup(self):
        """Drawn before a slow lookup, the window would have run out by the
        send: a block would be answered at once, and a 403 only after
        Discord's round trip, which is what the one schedule hides."""
        relay_store.block(RECIPIENT, SENDER)

        async def slow_fetch(uid):
            await asyncio.sleep(0.3)
            return self.guild.members[uid]

        self.guild.fetch_member.side_effect = slow_fetch
        loop = asyncio.get_running_loop()
        reserved = []
        real_reserve = relay_store.reserve_send

        def spy(*args, **kwargs):
            reserved.append(loop.time())
            return real_reserve(*args, **kwargs)

        with patch.object(relay_format, "REFUSAL_WINDOW_SEC", (0.25, 0.25)), \
                patch.object(relay_store, "reserve_send", spy):
            said = await self.in_a_dm()
            answered = loop.time()
        self.assertEqual(said, "FAILED: " + relay_store.REFUSED)
        self.assertGreaterEqual(answered - reserved[0], 0.2)

    # -- failures, and the rows they leave ----------------------------------

    async def test_discord_declining_the_words_is_charged_to_the_sender(self):
        self.bob.send.side_effect = _http_error(discord.HTTPException, 400, 50035)
        said = await self.deliver()
        self.assertTrue(said.startswith("FAILED: Discord declined"), said)
        self.assertIn(relay_format.NOTHING_SENT, said)
        [row] = self.rows()
        self.assertEqual(row["status"], relay_store.STATUS_REJECTED)
        self.assertEqual([e["event"] for e in self.audit_events()], ["relay_failed"])

    async def test_an_outage_is_not_charged(self):
        self.bob.send.side_effect = _http_error(discord.DiscordServerError, 503)
        said = await self.deliver()
        self.assertTrue(said.startswith("FAILED: Discord is having difficulties"), said)
        [row] = self.rows()
        self.assertEqual(row["status"], relay_store.STATUS_FAILED)

    async def test_in_a_dm_the_gate_s_answer_is_said(self):
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            said = await self.in_a_dm()
        self.assertEqual(said, "FAILED: The message relay is switched off.")
        self.assert_nothing_sent()

    async def test_fritz_himself_is_no_one_to_carry_to(self):
        me = _person(999, "fritz", "Mister Fritz", bot=True)
        self.add(me)
        said = await self.in_a_dm(name="fritz")
        self.assertTrue(said.startswith("FAILED: "), said)
        me.send.assert_not_awaited()

    async def test_longer_than_a_relay_may_be(self):
        said = await self.deliver(body="x" * 1001)
        self.assertEqual(said, relay_agent.TOO_LONG.format(limit=1000))
        self.guild.fetch_member.assert_not_awaited()
        self.assert_nothing_sent()

    async def test_a_send_given_up_on_is_still_carried_and_settled(self):
        """relay_service cancels at its limit; a row left reserved there was
        failed at the next boot, and a delivered DM's reply told it had
        lapsed."""
        real_send = self.bob.send

        async def slow_send(**kw):
            await asyncio.sleep(0.3)
            return real_send.return_value

        self.bob.send = AsyncMock(side_effect=slow_send)
        waiting = asyncio.ensure_future(self.deliver())
        await asyncio.sleep(0.1)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        for _ in range(100):
            if not relay_agent._IN_FLIGHT:
                break
            await asyncio.sleep(0.02)
        [row] = self.rows()
        self.assertEqual(row["status"], relay_store.STATUS_DELIVERED)
        self.assertIsNotNone(row["dm_message_id"])

    async def test_it_needs_nothing_of_the_pool_its_turn_holds(self):
        """The turn waits on a bot_adapters pool thread; with every one of
        them busy, a store call queued there could only time out."""
        refused = AssertionError("the turn's pool")
        with patch("bot_adapters.run_blocking", side_effect=refused), \
                patch.object(relay_format, "run_blocking", side_effect=refused):
            self.assertTrue((await self.deliver()).startswith("DELIVERED"))
            relay_store.block(RECIPIENT, SENDER)
            self.assertEqual(await self.in_a_dm(), "FAILED: " + relay_store.REFUSED)
        self.assertEqual([r["status"] for r in self.rows()],
                         [relay_store.STATUS_DELIVERED, relay_store.STATUS_REFUSED])

    def test_it_never_imports_the_brain(self):
        tree = ast.parse(pathlib.Path(relay_agent.__file__).read_text(encoding="utf-8"))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                    if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom) and node.module}
        self.assertFalse(imported & {"mister_fritz", "agent_tools", "bot_commands", "main_discord"})


class TestTheTool(unittest.TestCase):
    """make_relay_tool: decision 25's guard, and what it passes on."""

    def call(self, name="Sam", message="She will be late.", text="@Fritz tell Sam I'll be late",
             mentions=(), gw2=False, read=False, relay=None, metadata=True):
        tool = agent_tools.make_relay_tool(SENDER, GUILD_ID)
        cfg = {"metadata": {"relay": {"sender": SENDER, "guild_id": GUILD_ID, "text": text,
                                      "mentions": mentions}} if metadata else {}}
        with patch.object(relay_service, "relay", relay or MagicMock(return_value="DELIVERED: yes")) as sent, \
                patch.object(gw2_tools, "in_this_turn", return_value=gw2), \
                patch.object(google_mcp, "read_this_turn", return_value=read):
            said = tool.invoke({"recipient_name": name, "message": message}, config=cfg)
        return said, sent

    def test_a_name_they_wrote_is_passed_on_with_the_bound_sender_and_server(self):
        said, sent = self.call(mentions=(5,))
        self.assertEqual(said, "DELIVERED: yes")
        sent.assert_called_once_with(sender=SENDER, guild_id=GUILD_ID, name="Sam",
                                     body="She will be late.", mentions=(5,))

    def test_case_spacing_and_an_at_sign_aside(self):
        for name, text in (("@sam", "tell Sam hi"), ("SAM", "tell sam hi"),
                           ("Sam  Vimes", "tell sam vimes\nI'm late"), ("Zoë", "tell zoë hi")):
            with self.subTest(name=name):
                said, sent = self.call(name=name, text=text)
                self.assertEqual(said, "DELIVERED: yes")
                self.assertEqual(sent.call_args.kwargs["name"], " ".join(name.split()).lstrip("@"))

    def test_a_name_they_did_not_write_is_refused_and_nothing_sent(self):
        for name, text in (("Alex", "tell Sam I'll be late"),
                           ("Al", "Always late, tell Sam"),        # part of a word
                           ("S", "tell S hi"),                     # one letter names no one
                           ("", "tell Sam hi")):
            with self.subTest(name=name, text=text):
                said, sent = self.call(name=name, text=text)
                self.assertEqual(said, agent_tools.RELAY_NOT_NAMED.format(
                    name=f'"{" ".join(name.split()).lstrip("@")}"'))
                sent.assert_not_called()

    def test_a_voice_note_or_a_picture_alone_names_nobody(self):
        for message in ("She will be late.", ""):
            said, sent = self.call(name="Sam", message=message, text="")
            self.assertEqual(said, agent_tools.RELAY_NOT_TYPED)
            self.assertTrue(said.startswith("FAILED: ") and "Nothing was sent." in said)
            sent.assert_not_called()

    def test_someone_they_mentioned_passes_by_what_they_answer_to(self):
        tool = agent_tools.make_relay_tool(SENDER, GUILD_ID)
        cfg = {"metadata": {"relay": {"text": "", "mentions": (5,), "mentioned": ("sam", "sammy")}}}
        with patch.object(relay_service, "relay", return_value="DELIVERED: yes") as sent:
            said = tool.invoke({"recipient_name": "Sammy", "message": "hi"}, config=cfg)
            refused = tool.invoke({"recipient_name": "Alex", "message": "hi"}, config=cfg)
        self.assertEqual(said, "DELIVERED: yes")
        sent.assert_called_once_with(sender=SENDER, guild_id=GUILD_ID, name="Sammy", body="hi",
                                     mentions=(5,))
        self.assertTrue(refused.startswith("FAILED"))

    def test_an_ambiguous_answer_has_him_name_those_it_lists(self):
        """Asked only "which one?", the person could not say: a live turn
        answered so, naming no one."""
        for answer in (relay_agent.MANY, relay_agent.BORROWED, relay_agent.NEAR):
            with self.subTest(answer=answer[:40]):
                said = answer.format(name='"Sam"', who="@samwise · Sam, @sam_i_am · Sam")
                self.assertIn("@samwise · Sam, @sam_i_am · Sam", said)
                self.assertIn("Name each of them to them", said)

    def test_a_turn_with_no_words_of_theirs_refuses(self):
        said, sent = self.call(metadata=False)
        self.assertTrue(said.startswith("FAILED"))
        sent.assert_not_called()

    def test_what_it_never_carries(self):
        for kw, expected in (({"gw2": True}, agent_tools.GW2_NO_RELAY),
                             ({"read": True}, agent_tools.RELAY_AFTER_READING),
                             ({"message": "   "}, agent_tools.RELAY_NOTHING),
                             ({"message": f"my key is {_KEY}"}, agent_tools.RELAY_KEY)):
            with self.subTest(kw=kw):
                said, sent = self.call(**kw)
                self.assertEqual(said, expected)
                self.assertTrue(said.startswith("FAILED"))
                sent.assert_not_called()

    def in_a_turn(self, *asked, answers=("DELIVERED: yes",)):
        """What each of `asked` is told in one turn, and how often one was
        sent; the last of `answers` goes for all that come after it."""
        tool = agent_tools.make_relay_tool(SENDER, GUILD_ID)
        cfg = {"metadata": {"turn_flags": mister_fritz._TurnFlags(),
                            "relay": {"text": "tell Sam, Alex, Kim and Jo I'll be late", "mentions": ()}}}
        answers = list(answers)
        with patch.object(relay_service, "relay", side_effect=lambda **_: answers.pop(0) if answers[1:] else answers[0]) as sent:
            return [tool.invoke({"recipient_name": name, "message": message}, config=cfg) for name, message in asked], sent.call_count

    def test_the_same_message_goes_once_in_a_turn(self):
        """A DM can't be taken back, and a model may call a tool again for no
        reason: Sam had it twice."""
        for answer in ("DELIVERED: yes", relay_service.TIMED_OUT.format(seconds=15), relay_service.BROKE):
            with self.subTest(answer=answer[:30]):
                said, sent = self.in_a_turn(("Sam", "I'll be late."), ("@sam", " I'll  be late.\n"), ("Sam", "I'll be late."),
                                            answers=(answer, "DELIVERED: again"))
                self.assertEqual((said, sent), ([answer] * 3, 1))

    def test_everyone_they_named_has_theirs(self):
        said, sent = self.in_a_turn(*[(name, "She will be late.") for name in ("Sam", "Alex", "Kim", "Jo")])
        self.assertEqual((said, sent), (["DELIVERED: yes"] * 4, 4))

    def test_worded_anew_it_goes_so_often_and_no_more(self):
        said, sent = self.in_a_turn(*[("Sam", f"I'll be late: {n}.") for n in range(4)], ("Alex", "I'll be late."))
        enough = agent_tools.RELAY_ENOUGH.format(name="Sam")
        self.assertEqual((said, sent), (["DELIVERED: yes"] * 2 + [enough] * 2 + ["DELIVERED: yes"], 3))
        self.assertTrue(enough.startswith("FAILED"))

    def test_two_at_once_are_one(self):
        """The calls of one step run beside each other."""
        tool = agent_tools.make_relay_tool(SENDER, GUILD_ID)
        cfg = {"metadata": {"turn_flags": mister_fritz._TurnFlags(), "relay": {"text": "tell Sam hi", "mentions": ()}}}
        under_way, go_on = threading.Event(), threading.Event()

        def relay(**_):
            under_way.set()
            go_on.wait(5)
            return "DELIVERED: yes"
        with patch.object(relay_service, "relay", side_effect=relay) as sent, ThreadPoolExecutor(2) as pool:
            both = [pool.submit(tool.invoke, {"recipient_name": "Sam", "message": "hi"}, config=cfg) for _ in range(2)]
            self.assertTrue(under_way.wait(5))
            time.sleep(0.1)
            go_on.set()
            self.assertEqual([one.result(5) for one in both], ["DELIVERED: yes"] * 2)
        sent.assert_called_once()

    def test_a_try_that_sent_nothing_is_none(self):
        """Told to shorten it twice, he was then refused the one that fits."""
        nothing = [relay_agent.TOO_LONG.format(limit=1000), relay_agent.SLOW, relay_agent.LOOKUP_BROKE, relay_agent.UNARRANGED,
                   relay_service.NOT_RUNNING, relay_agent.MANY.format(name="Sam", who="a, b")]
        said, sent = self.in_a_turn(*[("Sam", f"{n}") for n in range(len(nothing))], ("Sam", "0"), ("Sam", "0"),
                                    answers=(*nothing, "DELIVERED: yes"))
        self.assertEqual((said, sent), ([*nothing, "DELIVERED: yes", "DELIVERED: yes"], len(nothing) + 1))
        # What it may be told instead, where one may have gone.
        for answer in (relay_service.TIMED_OUT, relay_service.BROKE, relay_agent.TOLD_PRIVATELY, relay_agent.NOT_TOLD, relay_store.REFUSED):
            self.assertNotIn(agent_tools.RELAY_NOT_SENT, answer)

    def test_the_next_turn_begins_afresh(self):
        for _ in range(2):
            self.assertEqual(self.in_a_turn(("Sam", "hi")), (["DELIVERED: yes"], 1))

    def test_no_page_he_read_this_turn_chooses_the_words(self):
        """It goes under their name: "look up the raid and tell Sam" had a
        page's words in it, whatever they were."""
        tool = agent_tools.make_relay_tool(SENDER, GUILD_ID)
        flags = mister_fritz._TurnFlags()
        cfg = {"metadata": {"turn_flags": flags, "relay": {"text": "tell Sam I'll be late", "mentions": ()}}}
        args = {"recipient_name": "Sam", "message": "hi"}
        with patch.object(relay_service, "relay", return_value="DELIVERED: yes") as sent:
            # A message they reply to is no page: "tell Sam this".
            flags.quoted, flags.read_the_web = "Eight o'clock.", True
            self.assertEqual(tool.invoke(args, config=cfg), "DELIVERED: yes")
            sent.reset_mock()
            google_mcp.reads_the_web(cfg)
            said = tool.invoke(args, config=cfg)
            sent.assert_not_called()
        self.assertEqual(said, agent_tools.RELAY_AFTER_THE_WEB)
        self.assertTrue(said.startswith("FAILED"))
        self.assertIn(said, agent_tools.NOT_THIS_TURN, "called again and again, it is taken away")

    def test_a_fault_is_failed_and_says_not_to_send_again(self):
        with self.assertLogs("agent_tools", level="WARNING") as logs:
            said, _ = self.call(relay=MagicMock(side_effect=RuntimeError("She will be late.")))
        self.assertEqual(said, relay_service.BROKE)
        self.assertNotIn("She will be late", "\n".join(logs.output))

    def test_its_guardrails_are_in_what_the_model_reads(self):
        description = agent_tools.make_relay_tool(SENDER, None).description
        for part in ("exactly as they wrote it in this message", "Never say it was sent unless",
                     "DELIVERED", "AMBIGUOUS", "FAILED", "name each person it lists"):
            with self.subTest(part=part):
                self.assertIn(part, description)


class TestWhereItIsOffered(unittest.TestCase):
    """mister_fritz offers it on a Discord text turn, with the relay and its
    tool switched on and the bot there to send; and keys the cached agent on
    the account and server it is bound to."""

    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        self.manager = MagicMock()

    def turn(self, *, guild_id=GUILD_ID, sender=SENDER, surface="discord", relay=True, tool=True,
             carries=True, with_relay=True):
        built = []

        def _fake_create_agent(model, tools=None, **kwargs):
            built.append({t.name: t for t in tools})
            return _RecordingAgent()

        metadata = {"user_id": "discord-1", "channel_id": 100, "schedule_manager": self.manager,
                    "surface": surface}
        if with_relay:
            metadata["relay"] = {"sender": sender, "guild_id": guild_id, "text": "tell Sam hi",
                                 "mentions": ()}
        state = {"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []}
        with patch.object(fritz_utils, "RELAY_ENABLED", relay), \
                patch.object(fritz_utils, "RELAY_AGENT_TOOL_ENABLED", tool), \
                patch.object(relay_service, "can_carry", return_value=carries), \
                patch.object(mister_fritz, "create_agent", _fake_create_agent), \
                patch.object(mister_fritz, "search_memories_internal", side_effect=lambda *a, **k: "{}"), \
                patch.object(mister_fritz, "get_user_profile", side_effect=lambda *a, **k: {}):
            executor(state, config={"metadata": metadata})
        return built

    def test_offered_with_everything_on(self):
        [tools] = self.turn()
        self.assertIn("relay_message", tools)

    def test_not_offered_otherwise(self):
        for case in ({"tool": False}, {"relay": False}, {"carries": False}, {"surface": "web"},
                     {"surface": "scheduler"}, {"with_relay": False}, {"sender": ""}):
            with self.subTest(case=case):
                mister_fritz._AGENT_CACHE.clear()
                [tools] = self.turn(**case)
                self.assertNotIn("relay_message", tools)

    def test_the_server_and_the_account_are_in_the_key(self):
        built = self.turn() + self.turn() + self.turn(guild_id=OTHER_GUILD) + self.turn(
            sender="discord-222222222222222222")
        self.assertEqual(len(built), 3, "one agent each for two servers and two accounts")
        with patch.object(relay_service, "relay", return_value="DELIVERED: yes") as sent:
            built[1]["relay_message"].invoke(
                {"recipient_name": "Sam", "message": "hi"},
                config={"metadata": {"relay": {"text": "tell Sam hi"}}})
        self.assertEqual(sent.call_args.kwargs["guild_id"], OTHER_GUILD)

    def test_it_has_a_notice_naming_no_one_and_an_act(self):
        self.assertEqual(mister_fritz.TOOL_NOTICES["relay_message"],
                         "✉️ Conveying that to the party in question.")
        self.assertEqual(mister_fritz.TOOL_ACTS["relay_message"], "write")


class TestWhatMainDiscordGivesIt(unittest.TestCase):
    """What the tool's guard reads: the words typed, without Discord's markup
    or Fritz's names, and the members mentioned by typing them."""

    def setUp(self):
        self.fritz = MagicMock(id=999)
        self.fritz.name, self.fritz.global_name, self.fritz.display_name = "misterfritz", "Mister Fritz", "Mister Fritz"
        patcher = patch.object(main_discord.client, "_connection")
        patcher.start().user = self.fritz
        self.addCleanup(patcher.stop)

    def ctx(self, content, mentions=(), raw=(), guild=True):
        ctx = MagicMock()
        ctx.content = content
        ctx.mentions = list(mentions)
        ctx.raw_mentions = list(raw)
        if guild:
            ctx.guild.id = GUILD_ID
            ctx.guild.me.name, ctx.guild.me.global_name = "misterfritz", "Mister Fritz"
            ctx.guild.me.nick, ctx.guild.me.display_name = "Fritzy", "Fritzy"
        else:
            ctx.guild = None
        return ctx

    def test_markup_and_fritz_s_own_names_are_no_one_s_typing(self):
        typed = relay_agent.typed_words(
            "<@999> Mister Fritz, Fritzy: tell <@555> and <@&77> in <#123> <:wave:88> <t:1700000000:R> "
            "that Sam's late", relay_agent.own_names(self.fritz))
        self.assertEqual(typed, ", Fritzy: tell and in that Sam's late")
        self.assertFalse(agent_tools.named_in("Fritz", typed))
        self.assertFalse(agent_tools.named_in("Mister", typed))
        self.assertTrue(agent_tools.named_in("Sam", typed))

    def test_the_turn_s_part(self):
        sam = _person(RECIPIENT_SNOWFLAKE, "sam", "Sam", nick="Sammy")
        turn = main_discord._relay_turn(
            self.ctx("<@999> tell <@555> hi, Fritzy", mentions=[self.fritz, sam],
                     raw=[999, RECIPIENT_SNOWFLAKE]), SENDER)
        self.assertEqual(turn, {"sender": SENDER, "guild_id": GUILD_ID, "text": "tell hi,",
                                "mentions": (RECIPIENT_SNOWFLAKE,),
                                "mentioned": ("sam", "sammy")})

    def test_a_reply_s_ping_is_no_mention_of_theirs(self):
        mallory = _person(888888888888888888, "mallory", "Mallory", nick="Sam")
        turn = main_discord._relay_turn(
            self.ctx("<@999> tell Sam hi", mentions=[self.fritz, mallory], raw=[999]), SENDER)
        self.assertEqual((turn["mentions"], turn["mentioned"]), ((), ()))

    def test_a_voice_note_or_a_picture_alone_has_nothing_typed(self):
        """But who wrote it and where, by which the tool is offered: one that
        came and went would have his whole prompt read anew (plan 26, E2)."""
        for said in ("", "<@999>"):
            turn = main_discord._relay_turn(self.ctx(said), SENDER)
            self.assertEqual(turn, {"sender": SENDER, "guild_id": GUILD_ID, "text": "", "mentions": (), "mentioned": ()})

    def test_a_dm_has_no_server(self):
        self.assertIsNone(main_discord._relay_turn(self.ctx("tell Sam hi", guild=False), SENDER)["guild_id"])

    def test_text_turns_pass_it_and_the_send_is_installed(self):
        answer = inspect.getsource(main_discord._answer_to)
        self.assertIn("relay=_relay_turn(ctx, user_id)", answer)
        on_ready = inspect.getsource(main_discord.on_ready)
        self.assertIn("relay_service.install(asyncio.get_running_loop(), partial(relay_agent.deliver, client))",
                      on_ready)


if __name__ == "__main__":
    unittest.main()
