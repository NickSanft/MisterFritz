"""Joining a voice channel and leaving it (plan 23, R1): /join, /leave and
what they say when Discord won't have him. No Discord here: a channel is a
stand-in with the library's own permissions, and its call is ours, but in
TestTheLibrarysOwnCall, where the call is discord.py's and only Discord isn't."""
import array
import asyncio
import contextlib
import importlib.util
import io
import pathlib
import sys
import threading
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import discord_status
import discord_voice
import speech
from discord_voice import CannotJoin, JOIN_TIMEOUT_SEC, NOT_THERE, NotNow
from tests.test_bot_commands import _fake_interaction, _make_cog, _voice

ME = object()
REPO = pathlib.Path(__file__).resolve().parent.parent


def _permissions(**without) -> discord.Permissions:
    return discord.Permissions(**{"view_channel": True, "connect": True, "speak": True, **without})


class Channel:
    """A voice channel, in a server where he is `guild.voice_client`."""

    def __init__(self, id=1, guild=None, name="The Lounge", permissions=None, user_limit=0, members=()):
        self.id, self.name, self.user_limit, self.members = id, name, user_limit, list(members)
        self.guild = guild or types.SimpleNamespace(id=9, voice_client=None, me=ME, change_voice_state=AsyncMock())
        self.voice_states = {}
        self._permissions = _permissions() if permissions is None else permissions
        self.asked = []
        self.refuses = None

    def permissions_for(self, member):
        assert member is ME
        return self._permissions

    async def connect(self, **how):
        self.asked.append(how)
        # The library's own: there from the start of a call, not from its end.
        if self.guild.voice_client is not None:
            raise discord.ClientException("Already connected to a voice channel.")
        self.guild.voice_client = call = Call(self, connected=False)
        await asyncio.sleep(0)
        if self.refuses:
            self.guild.voice_client = None
            raise self.refuses
        call.connected = True
        return call


class Call:
    """What the library holds of a call: a discord.VoiceClient."""

    def __init__(self, channel, connected=True):
        self.channel, self.connected = channel, connected
        self.moves, self.moved = [], True
        self.left = []
        self.over = self.busy = self.asked_to_stay = False
        self.stays, self.given = 0, []
        self.begins = True

    def stay(self):
        self.stays += 1

    def say(self, sound):
        """What was in line before it, and whether he begins it: at once here."""
        self.given.append(sound)
        begun = asyncio.get_running_loop().create_future()
        begun.set_result(self.begins)
        return len(self.given) - 1, begun

    def is_connected(self):
        return self.connected

    async def move_to(self, channel, *, timeout):
        self.moves.append((channel.id, timeout))
        if self.moved:
            self.channel = channel

    @property
    def _connection(self):
        return self

    async def disconnect(self, *, force=False):
        self.left.append(force)
        self.connected = False
        self.channel.guild.voice_client = None


class TestWhyHeWontTry(unittest.TestCase):
    def test_nothing_is_wrong(self):
        self.assertIsNone(discord_voice.refusal(Channel(), ME, None))

    def test_whoever_asks_is_in_none(self):
        self.assertEqual(discord_voice.refusal(None, None, None), NOT_THERE)
        # First: he can't know where to go, whatever else is missing.
        self.assertEqual(discord_voice.refusal(None, None, "No voice."), NOT_THERE)

    def test_he_has_nothing_to_speak_with(self):
        self.assertEqual(discord_voice.refusal(Channel(), ME, "No voice."), "No voice.")

    def test_the_permission_he_lacks_is_named(self):
        for name, theirs in (("view_channel", "View Channel"), ("connect", "Connect"), ("speak", "Speak")):
            with self.subTest(name):
                why = discord_voice.refusal(Channel(permissions=_permissions(**{name: False})), ME, None)
                self.assertIn(f"*{theirs}*", why)
                self.assertIn("The Lounge", why)

    def test_one_that_follows_from_another_isnt_named(self):
        """The library takes Speak away with Connect, and everything with View
        Channel: the first of them is what there is to grant."""
        none = discord.Permissions.none()
        self.assertIn("*View Channel*", discord_voice.refusal(Channel(permissions=none), ME, None))
        only = discord.Permissions(view_channel=True)
        self.assertIn("*Connect*", discord_voice.refusal(Channel(permissions=only), ME, None))

    def test_the_channel_is_full(self):
        full = Channel(user_limit=2, members=["a", "b"])
        self.assertIn("The Lounge is full", discord_voice.refusal(full, ME, None))
        self.assertIsNone(discord_voice.refusal(Channel(user_limit=3, members=["a", "b"]), ME, None))
        self.assertIsNone(discord_voice.refusal(Channel(user_limit=0, members=["a", "b"]), ME, None), "no limit")
        self.assertIsNone(discord_voice.refusal(Channel(user_limit=2, members=["a", ME]), ME, None), "he is in it")
        allowed = _permissions(move_members=True)
        self.assertIsNone(discord_voice.refusal(Channel(permissions=allowed, user_limit=2, members=["a", "b"]), ME, None))

    def test_a_stage_isnt_for_him(self):
        self.assertIn("stage", discord_voice.refusal(MagicMock(spec=discord.StageChannel), ME, None))


class TestJoining(unittest.IsolatedAsyncioTestCase):
    async def test_he_joins_deaf_and_doesnt_wait_a_minute(self):
        channel = Channel()
        self.assertEqual(await discord_voice.join(channel), "Joined The Lounge!")
        self.assertEqual(channel.asked, [{"cls": discord_voice.Call, "timeout": JOIN_TIMEOUT_SEC, "self_deaf": True}])
        self.assertLessEqual(JOIN_TIMEOUT_SEC, 30)

    async def test_he_is_there_already(self):
        channel = Channel()
        await discord_voice.join(channel)
        self.assertEqual(await discord_voice.join(channel), "I am already in The Lounge, sir.")
        self.assertEqual((len(channel.asked), channel.guild.voice_client.moves), (1, []))

    async def test_he_comes_over_from_another_channel(self):
        first = Channel()
        await discord_voice.join(first)
        second = Channel(id=2, guild=first.guild, name="The Study")
        self.assertEqual(await discord_voice.join(second), "Joined The Study!")
        self.assertEqual(first.guild.voice_client.moves, [(2, JOIN_TIMEOUT_SEC)])
        self.assertEqual(second.asked, [])

    async def test_a_move_the_library_gave_up_on_isnt_one(self):
        """It logs that, and raises nothing."""
        first = Channel()
        await discord_voice.join(first)
        first.guild.voice_client.moved = False
        with self.assertRaisesRegex(CannotJoin, "The Study within 20 seconds"):
            await discord_voice.join(Channel(id=2, guild=first.guild, name="The Study"))

    async def test_a_call_that_was_lost_is_put_down_first(self):
        channel = Channel()
        lost = channel.guild.voice_client = Call(channel, connected=False)
        self.assertEqual(await discord_voice.join(channel), "Joined The Lounge!")
        self.assertEqual(lost.left, [True], "forced: one that isn't connected is otherwise left as it is")

    async def test_what_goes_wrong_is_told_apart(self):
        for refused, says in (
            (asyncio.TimeoutError(), r"did not put me through to The Lounge within 20 seconds"),
            (RuntimeError("davey library needed in order to use voice"), r"installed without.*pip install"),
            (discord.opus.OpusNotLoaded(), r"would not have me in The Lounge"),
            (discord.ConnectionClosed(MagicMock(close_code=4017), shard_id=None, code=4017), r"would not have me in The Lounge"),
        ):
            with self.subTest(type(refused).__name__):
                channel = Channel()
                channel.refuses = refused
                with self.assertRaisesRegex(CannotJoin, says) as caught:
                    await discord_voice.join(channel)
                self.assertIs(caught.exception.__cause__, refused, "the log has it")

    async def test_two_who_ask_at_once_get_him_once(self):
        channel = Channel()
        said = await asyncio.gather(discord_voice.join(channel), discord_voice.join(channel))
        self.assertEqual(said, ["Joined The Lounge!", "I am already in The Lounge, sir."])
        self.assertEqual(len(channel.asked), 1)

    async def test_a_server_waits_for_no_other(self):
        slow = Channel()
        held = asyncio.Event()

        async def connect(**_):
            await held.wait()
            slow.guild.voice_client = Call(slow)
            return slow.guild.voice_client
        slow.connect = connect
        first = asyncio.create_task(discord_voice.join(slow))
        await asyncio.sleep(0)
        other = Channel(guild=types.SimpleNamespace(id=10, voice_client=None, me=ME))
        self.assertEqual(await asyncio.wait_for(discord_voice.join(other), 1), "Joined The Lounge!")
        held.set()
        await first

    async def test_leaving(self):
        channel = Channel()
        self.assertFalse(await discord_voice.leave(None))
        self.assertFalse(await discord_voice.leave(channel.guild))
        await discord_voice.join(channel)
        call = channel.guild.voice_client
        self.assertTrue(await discord_voice.leave(channel.guild))
        self.assertEqual(call.left, [True])


class TestComingToSaySomething(unittest.IsolatedAsyncioTestCase):
    """R26: /voice's own way in, which takes him from nobody."""

    async def test_from_nowhere(self):
        channel = Channel()
        with self.assertRaisesRegex(NotNow, "I am in no voice channel here"):
            await discord_voice.come(channel.guild, None)
        await discord_voice.come(channel.guild, channel)
        self.assertTrue(channel.guild.voice_client.is_connected())

    async def test_he_is_there(self):
        channel = Channel()
        # Through, or being called again; and whoever asks is there or in none.
        for connected, asked in ((True, channel), (False, channel), (True, None)):
            here = channel.guild.voice_client = Call(channel, connected=connected)
            await discord_voice.come(channel.guild, asked)
            self.assertIs(channel.guild.voice_client, here)
            self.assertEqual((channel.asked, here.left, here.stays), ([], [], 1))

    async def test_he_is_leaving(self):
        channel = Channel()
        leaving = channel.guild.voice_client = Call(channel, connected=False)
        leaving.over = True
        with self.assertRaises(NotNow):
            await discord_voice.come(channel.guild, None)
        await discord_voice.come(channel.guild, channel)
        self.assertIsNot(channel.guild.voice_client, leaving)
        self.assertTrue(channel.guild.voice_client.is_connected())

    async def test_he_is_somewhere_else(self):
        den = Channel(id=2, name="The Den")
        lounge = Channel(guild=den.guild)
        here = den.guild.voice_client = Call(den)
        here.busy = True
        with self.assertRaisesRegex(NotNow, "I am speaking in The Den just now"):
            await discord_voice.come(den.guild, lounge)
        self.assertEqual(here.moves, [])
        here.busy = False
        await discord_voice.come(den.guild, lounge)
        self.assertEqual((here.moves, here.stays), ([(1, JOIN_TIMEOUT_SEC)], 1))

    async def test_two_ask_from_two_channels(self):
        """On his way to one, he is still in the other by what the library
        says: what is said to him then was for whoever is in the other."""
        den = Channel(id=2, name="The Den")
        lounge, guild, held = Channel(guild=den.guild), den.guild, asyncio.Event()
        here = guild.voice_client = Call(lounge)
        move_to = here.move_to

        async def slowly(channel, **how):
            await held.wait()
            await move_to(channel, **how)
        here.move_to = slowly

        async def asks(channel):
            await discord_voice.come(guild, channel)
            here.busy = True        # without waiting for anything else first
            return here.channel.name
        first, second, anywhere = (asyncio.create_task(asks(channel)) for channel in (den, lounge, None))
        await asyncio.sleep(0.02)
        self.assertFalse(second.done() or anywhere.done())
        held.set()
        self.assertEqual(await first, "The Den")
        with self.assertRaisesRegex(NotNow, "I am speaking in The Den just now"):
            await second
        self.assertEqual(await anywhere, "The Den")

    async def test_he_may_not(self):
        channel = Channel(permissions=_permissions(speak=False))
        with self.assertRaisesRegex(NotNow, "Speak"):
            await discord_voice.come(channel.guild, channel)
        self.assertEqual(channel.asked, [])

    async def test_he_tried(self):
        channel = Channel()
        channel.refuses = asyncio.TimeoutError()
        with self.assertRaises(CannotJoin) as caught:
            await discord_voice.come(channel.guild, channel)
        self.assertNotIsInstance(caught.exception, NotNow)


class TestLeftAlone(unittest.IsolatedAsyncioTestCase):
    async def left(self, *there, known=True):
        """Whether he leaves a channel these are in: himself (1), a bot (2),
        people (3 and 4)."""
        channel = Channel()
        guild = channel.guild
        guild.me = types.SimpleNamespace(id=1, bot=True)
        guild.get_member = lambda i: types.SimpleNamespace(id=i, bot=i < 3) if known or i == 1 else None
        channel.voice_states = dict.fromkeys(there)
        call = guild.voice_client = Call(channel)
        await discord_voice.leave_if_alone(guild)
        return call.left == [True]

    async def test_only_when_nobody_else_is_there(self):
        self.assertTrue(await self.left(1))
        self.assertTrue(await self.left(1, 2), "another bot is no company")
        self.assertFalse(await self.left(1, 3))
        self.assertFalse(await self.left(1, 2, 3, 4))
        self.assertFalse(await self.left(1, 2, known=False), "somebody he can't tell is taken for a person")
        self.assertFalse(await self.left(), "he is on his way out already")

    async def test_in_no_channel(self):
        guild = types.SimpleNamespace(id=9, voice_client=None)
        await discord_voice.leave_if_alone(guild)
        guild.voice_client = Call(None)     # nor in one he knows
        await discord_voice.leave_if_alone(guild)
        self.assertEqual(guild.voice_client.left, [])

    async def test_whoever_had_him_come_leaves_meanwhile(self):
        """He looks once he is in, not while he is let in: that would have
        ended the call being made."""
        channel = Channel()
        guild = channel.guild
        guild.me = types.SimpleNamespace(id=1, bot=True)
        channel.permissions_for = lambda member: _permissions()
        guild.get_member = lambda i: guild.me
        channel.voice_states = {1: None}
        held = asyncio.Event()

        async def connect(**how):
            guild.voice_client = Call(channel, connected=False)
            await held.wait()
            guild.voice_client.connected = True
            return guild.voice_client
        channel.connect = connect
        joining = asyncio.create_task(discord_voice.join(channel))
        await asyncio.sleep(0.01)
        looking = asyncio.create_task(discord_voice.leave_if_alone(guild))
        await asyncio.sleep(0.01)
        self.assertEqual(guild.voice_client.left, [])
        held.set()
        self.assertEqual(await joining, "Joined The Lounge!")
        await looking
        self.assertIsNone(guild.voice_client)

    async def test_he_looks_when_somebody_comes_or_goes(self):
        cog = _make_cog()
        self.assertIn(("on_voice_state_update", cog.on_voice_state_update), cog.get_listeners())
        member = MagicMock()
        lounge, den = (types.SimpleNamespace(channel=Channel(id=i)) for i in (1, 2))
        nowhere = types.SimpleNamespace(channel=None)
        with patch.object(discord_voice, "leave_if_alone", AsyncMock()) as looks:
            await cog.on_voice_state_update(member, lounge, lounge)     # muted, say
            looks.assert_not_awaited()
            for before, after in ((lounge, den), (lounge, nowhere), (nowhere, den)):
                await cog.on_voice_state_update(member, before, after)
                looks.assert_awaited_once_with(member.guild)
                looks.reset_mock()


class Server:
    """Discord, as far as discord.py's own voice client asks it for anything:
    where he is, and a voice server to talk to."""
    id = 9

    def __init__(self):
        self.calls, self.asked = {}, []
        self.me = types.SimpleNamespace(voice=None)
        self.answers = True         # to being asked to put him somewhere
        user = types.SimpleNamespace(id=42)
        client = types.SimpleNamespace(user=user, loop=asyncio.get_running_loop())
        client._connection = self.state = types.SimpleNamespace(
            loop=asyncio.get_running_loop(), user=user, _get_client=lambda: client,
            _get_voice_client=self.calls.get, _add_voice_client=self.calls.__setitem__,
            _remove_voice_client=lambda key: self.calls.pop(key, None))
        self.channels = {n: Room(self, n, name) for n, name in ((1, "The Lounge"), (2, "The Den"))}
        self.get_channel = self.channels.get

    @property
    def voice_client(self):
        return self.calls.get(self.id)

    async def change_voice_state(self, *, channel, self_mute=False, self_deaf=False):
        self.asked.append((channel and channel.id, self_deaf))
        if self.answers:
            asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(self.puts_him_in(channel)))

    async def puts_him_in(self, channel, server="a.example"):
        call = self.voice_client
        if call is None:
            return
        old = call._connection.ws if call.is_connected() or call.channel is not channel else None
        await call.on_voice_state_update({"channel_id": channel and str(channel.id), "session_id": "s"})
        if channel is not None:
            await self.gives_him(server)
            if old:
                await old.close(4014)

    async def gives_him(self, server):
        await self.voice_client.on_voice_server_update({"token": "t", "guild_id": "9", "endpoint": server})


class Room(discord.abc.Connectable):
    user_limit = 0

    def permissions_for(self, member):
        return _permissions()

    def __init__(self, guild, id, name):
        self.guild, self.id, self.name, self._state = guild, id, name, guild.state

    def _get_voice_client_key(self):
        return self.guild.id, "guild_id"

    def _get_voice_state_pair(self):
        return self.guild.id, self.id


class Socket:
    """To a voice server: open until somebody closes it."""
    seq_ack = -1

    def __init__(self):
        self.closed = asyncio.get_running_loop().create_future()

    async def speak(self, state):
        pass

    async def close(self, code=1000):
        if not self.closed.done():
            self.closed.set_result(code)

    async def poll_event(self):
        code = await asyncio.shield(self.closed)
        raise discord.ConnectionClosed(types.SimpleNamespace(close_code=code), shard_id=None, code=code)


class LibraryCase(unittest.IsolatedAsyncioTestCase):
    """A call of discord.py's own, to no Discord."""

    def setUp(self):
        self.arrives = None     # what Discord does as he reaches a voice server
        self.refused = None     # or what that one closes his call with
        self.hangs = False      # or it says nothing at all
        test = self

        async def connect_websocket(state, resume):
            state.state = discord.voice_state.ConnectionFlowState.websocket_connected
            return Socket()

        async def handshake(state):
            if test.refused:
                await state.ws.close(test.refused)
                await state.ws.poll_event()
            if test.arrives:
                asyncio.ensure_future(test.arrives())
                test.arrives = None
                await asyncio.sleep(0.05)
            if test.hangs:
                await state.ws.poll_event()
            state.state = discord.voice_state.ConnectionFlowState.connected

        of = discord.voice_state.VoiceConnectionState
        for patched in (patch.object(of, "_connect_websocket", connect_websocket),
                        patch.object(of, "_handshake_websocket", handshake),
                        patch.object(discord_voice, "LEAVE_TIMEOUT_SEC", 0.05),
                        patch.object(discord_voice, "LOOK_EVERY_SEC", 0.02)):
            patched.start()
            self.addCleanup(patched.stop)
        self.addCleanup(discord_voice._calls.clear)     # each has a server 9

    async def timed(self, doing):
        clock = asyncio.get_running_loop().time
        start = clock()
        with contextlib.suppress(CannotJoin):
            await doing
        return clock() - start

    async def until(self, true):
        async with asyncio.timeout(5):
            while not true():
                await asyncio.sleep(0.005)


class TestTheLibrarysOwnCall(LibraryCase):
    """What a call of discord.py's really does while it is made, moved and
    ended: it is the one that retries, waits and starts over."""

    async def test_in_across_and_out(self):
        server = Server()
        self.assertEqual(await discord_voice.join(server.channels[1]), "Joined The Lounge!")
        self.assertTrue(server.voice_client.is_connected())
        self.assertEqual(server.asked, [(1, True)])
        self.assertEqual(await discord_voice.join(server.channels[2]), "Joined The Den!")
        self.assertEqual(server.voice_client.channel.name, "The Den")
        self.assertEqual(server.asked[-1], (2, True), "deaf there too")
        self.assertTrue(await discord_voice.leave(server))
        self.assertEqual((server.voice_client, server.asked[-1]), (None, (None, False)))
        self.assertEqual(await discord_voice.join(server.channels[1]), "Joined The Lounge!", "and in again")
        await discord_voice.leave(server)

    async def test_a_call_the_library_forgot(self):
        """As it does when Discord has it begin anew. It ended none of them,
        and Discord gives him one in a server: the old one's end would be the
        new one's."""
        server = Server()
        await discord_voice.join(server.channels[1])
        forgotten = server.voice_client
        server.calls.clear()
        self.assertEqual(await discord_voice.join(server.channels[1]), "Joined The Lounge!")
        self.assertTrue(forgotten.over)
        self.assertTrue(server.voice_client.is_connected())
        self.assertIsNot(server.voice_client, forgotten)
        self.assertEqual(server.asked, [(1, True), (None, False), (1, True)])
        # Once.
        await discord_voice.leave(server)
        await discord_voice.join(server.channels[1])
        self.assertEqual(server.asked[3:], [(None, False), (1, True)])
        await discord_voice.leave(server)

    async def test_shown_out_as_a_lost_call_is_being_replaced(self):
        """The old one's end, coming late, isn't the new one's. Discord says
        nothing of one it had put out already."""
        server = Server()
        await discord_voice.join(server.channels[1])
        lost = server.voice_client
        lost._connection.state = LOST
        puts_him_in = server.puts_him_in

        async def says_nothing_of_leaving(channel, *how):
            if channel is not None:
                await puts_him_in(channel, *how)
        server.puts_him_in = says_nothing_of_leaving
        with patch.object(discord_voice, "LEAVE_TIMEOUT_SEC", 0.4):
            joining = asyncio.create_task(discord_voice.join(server.channels[1]))
            await asyncio.sleep(0.2)
            leaving = asyncio.create_task(discord_voice.leave(server))
            self.assertEqual(await joining, "Joined The Lounge!")
            self.assertFalse(leaving.done())
            await leaving
        self.assertIsNot(server.voice_client, lost)
        self.assertTrue(server.voice_client and server.voice_client.is_connected())
        await discord_voice.leave(server)

    async def test_no_answer_is_told_when_it_was_said_to_be(self):
        """The library waits as long again for Discord to say he has left."""
        server = Server()
        server.answers = False
        with patch.object(discord_voice, "JOIN_TIMEOUT_SEC", 1.0):
            self.assertLess(await self.timed(discord_voice.join(server.channels[1])), 1.6)
        self.assertIsNone(server.voice_client)

    async def test_he_doesnt_wait_to_be_told_he_has_left(self):
        """As he stops, nobody is there to hear it: discord.py calls this of
        every call he has, and the desktop app ends a brain that is slow."""
        server = Server()
        await discord_voice.join(server.channels[1])
        server.answers = False
        self.assertLess(await self.timed(server.voice_client.disconnect(force=True)), 1.0)
        self.assertEqual((server.voice_client, server.asked[-1]), (None, (None, False)))

    async def test_he_is_out_even_if_discord_cant_be_told(self):
        server = Server()
        await discord_voice.join(server.channels[1])
        with patch.object(server, "change_voice_state", lambda **how: asyncio.sleep(60)):
            self.assertLess(await self.timed(discord_voice.leave(server)), 1.0)
        self.assertIsNone(server.voice_client)

    async def test_leaving_stops_a_call_being_made(self):
        """One Discord closed, which the library waits a second to make again."""
        server = Server()
        self.refused = 4017
        joining = asyncio.ensure_future(discord_voice.join(server.channels[1]))
        await self.until(lambda: (None, False) in server.asked)
        making = server.voice_client._connection._connector
        self.assertFalse(making.done())
        self.assertTrue(await discord_voice.leave(server))
        self.assertTrue(making.done(), "or he would be back")
        with self.assertRaisesRegex(CannotJoin, "The call to The Lounge was ended"):
            await joining
        self.assertIsNone(server.voice_client)

    async def test_a_lost_call_being_made_again_doesnt_end_the_next(self):
        server = Server()
        await discord_voice.join(server.channels[1])
        lost = server.voice_client
        with self.assertLogs("discord.voice_state", "ERROR"):
            await lost._connection.ws.close(4006)
            await self.until(lambda: lost._connection.ws.closed.done())
            await asyncio.sleep(0.01)
        lost._connection.state = discord.voice_state.ConnectionFlowState.disconnected
        making = lost._connection._runner
        self.assertFalse(making.done())
        self.assertEqual(await discord_voice.join(server.channels[1]), "Joined The Lounge!")
        self.assertTrue(making.done())
        self.assertIsNot(server.voice_client, lost)
        await discord_voice.leave(server)

    async def test_the_library_beginning_again_isnt_the_end_of_it(self):
        """It cancels what /join waits for when Discord changes its mind."""
        server = Server()
        self.arrives = lambda: server.gives_him("b.example")
        self.assertLess(await self.timed(discord_voice.join(server.channels[1])), 1.0, "told as soon as he is in")
        self.assertEqual(await discord_voice.join(server.channels[1]), "I am already in The Lounge, sir.")
        await discord_voice.leave(server)

    async def test_put_in_another_channel_on_the_way(self):
        server = Server()
        self.arrives = lambda: server.puts_him_in(server.channels[2], "b.example")
        with self.assertRaisesRegex(CannotJoin, "put me in The Den instead"):
            await discord_voice.join(server.channels[1])
        await discord_voice.leave(server)

    async def test_begun_again_and_never_through(self):
        server = Server()

        async def begins_again():
            self.hangs = True
            await server.gives_him("b.example")
        self.arrives = begins_again
        with patch.object(discord_voice, "JOIN_TIMEOUT_SEC", 0.3), \
             self.assertRaisesRegex(CannotJoin, "did not put me through"):
            await discord_voice.join(server.channels[1])
        self.assertIsNone(server.voice_client, "nothing is left to stand in the next one's way")

    async def test_the_library_gives_up_as_the_time_does(self):
        """Neither is first for certain (Windows' timers may be 16 ms early),
        and it is no answer either way."""
        for after, says in ((0, "did not put me through"), (-0.016, "did not put me through"),
                            (-JOIN_TIMEOUT_SEC / 2, "was ended before I was through")):
            with self.subTest(after=after):
                server = Server()
                clock = types.SimpleNamespace(now=0.0)

                async def given_up(room, **how):
                    clock.now += JOIN_TIMEOUT_SEC + after
                    raise asyncio.CancelledError
                with patch.object(Room, "connect", given_up), \
                     patch.object(asyncio.get_running_loop(), "time", lambda: clock.now), \
                     self.assertRaisesRegex(CannotJoin, says):
                    await discord_voice.join(server.channels[1])

    async def test_whoever_asked_is_gone(self):
        server = Server()
        server.answers = False
        joining = asyncio.ensure_future(discord_voice.join(server.channels[1]))
        await self.until(lambda: server.asked)
        joining.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await joining
        await discord_voice.leave(server)


class Sound(discord.AudioSource):
    """So many packets of it, already Opus."""

    def __init__(self, packets=1):
        self.left = packets

    def is_opus(self):
        return True

    def read(self):
        self.left -= 1
        return b"a packet" if self.left >= 0 else b""


LOST = discord.voice_state.ConnectionFlowState.disconnected
THROUGH = discord.voice_state.ConnectionFlowState.connected


class Clock:
    """The loop, with a clock that can be put forward."""

    def __init__(self):
        self.loop, self.ahead = asyncio.get_running_loop(), 0.0

    def time(self):
        return self.loop.time() + self.ahead

    def __getattr__(self, name):
        return getattr(self.loop, name)


class TestHeSpeaksInTurn(LibraryCase):
    """R26, in the library's own call. What plays a sound is ours but in the
    last of these."""

    async def asyncSetUp(self):
        self.keys = True
        self.playing, self.played, self.breaks = None, [], None
        test = self

        def play(call, sound, *, after):
            if test.breaks:
                raise test.breaks
            test.assertIsNone(test.playing, "one at a time")
            test.playing = sound
            test.played.append(sound)
            test.after = after
        for patched in (patch.object(discord.voice_state.VoiceConnectionState, "can_encrypt", property(lambda _: test.keys)),
                        patch.object(discord_voice.Call, "play", play),
                        patch.object(discord_voice, "LOOK_EVERY_SEC", 0.005)):
            patched.start()
            self.addCleanup(patched.stop)
        self.server = Server()
        self.clock = self.server.state.loop = Clock()
        await self.joins()
        self.addAsyncCleanup(discord_voice.leave, self.server)

    async def joins(self):
        """And has been there a while."""
        await discord_voice.join(self.server.channels[1])
        self.call = self.server.voice_client
        await self.later(0)
        await self.later(discord_voice.SETTLE_SEC)

    async def later(self, seconds):
        """That much later, and he has looked since."""
        self.clock.ahead += seconds
        await asyncio.sleep(0.05)

    def ends(self, error=None):
        """As the library says it: from a thread of its own."""
        self.playing = None
        threading.Thread(target=self.after, args=(error,)).start()

    async def says(self, sound):
        await self.until(lambda: self.playing is sound)

    async def told(self, begun):
        return await asyncio.wait_for(begun, 5)

    async def test_one_after_another(self):
        self.assertFalse(self.call.busy)
        given = [self.call.say(sound) for sound in ("one", "two", "three")]
        self.assertEqual([before for before, _ in given], [0, 1, 2])
        self.assertTrue(self.call.busy)
        for sound, (_, begun) in zip(("one", "two", "three"), given, strict=True):
            await self.says(sound)
            self.assertIs(await self.told(begun), True)
            await self.later(0)
            self.assertEqual([b.done() for _, b in given], [n < len(self.played) for n in range(3)])
            self.ends()
        await self.until(lambda: not self.call.busy)
        self.assertEqual(self.call.say("four")[0], 0)
        await self.says("four")

    async def test_not_the_moment_he_is_there(self):
        """Nobody heard that, though the library sent it encrypted and all."""
        async def goes_elsewhere():
            await discord_voice.join(self.server.channels[2])

        async def is_put_elsewhere():
            self.call.channel = self.server.channels[1]     # by Discord, and no more than that

        async def is_called_again():
            self.call._connection.state = LOST
            await self.later(0)
            self.call._connection.state = THROUGH

        async def has_no_keys():
            self.keys = False
            await self.later(0)
            self.keys = True

        async def is_given_another_server():
            before = self.call.ws
            await self.server.gives_him("b.example")
            await self.until(lambda: self.call.ws is not before and self.call.is_connected())
        for happens, as_he_speaks in ((goes_elsewhere, False), (is_put_elsewhere, False), (is_called_again, False),
                                      (has_no_keys, False), (is_given_another_server, False),
                                      (is_given_another_server, True)):
            with self.subTest(happens.__name__, as_he_speaks=as_he_speaks):
                self.call.say("one")
                await self.says("one")      # where he has been a while, at once
                if as_he_speaks:
                    await happens()
                self.ends()
                await self.until(lambda: not self.call.busy)
                if not as_he_speaks:
                    await happens()
                await self.later(0)
                self.call.say("two")
                await self.later(3)
                self.assertIsNone(self.playing)
                await self.later(2.1)
                await self.says("two")
                self.ends()

    async def test_what_nobody_would_hear_isnt_said(self):
        self.call.say("heard")
        await self.says("heard")
        self.ends()
        self.keys = False
        await self.later(100)
        one, two = (self.call.say(sound)[1] for sound in ("one", "two"))
        await self.later(0)
        await self.later(JOIN_TIMEOUT_SEC - 3)
        self.assertFalse(one.done())
        with self.assertLogs(discord_voice.logger, "WARNING"):
            await self.later(3.1)
        self.assertIs(await self.told(one), False)
        self.assertFalse(two.done(), "it has a time of its own")
        self.keys = True
        await self.later(5.1)
        await self.says("two")
        self.assertIs(await self.told(two), True)

    async def test_a_lost_call_nobody_makes_again(self):
        """The library doesn't, when it can't reach the server: with it there
        he would be in the channel, and mute, for as long as somebody asks."""
        self.call._connection.state = LOST
        begun = [self.call.say(sound)[1] for sound in ("one", "two")]
        await self.later(0)
        with self.assertLogs(discord_voice.logger, "WARNING"):
            await self.later(JOIN_TIMEOUT_SEC + 0.1)
        self.assertEqual([await self.told(b) for b in begun], [False, False])
        await self.until(self.call._talk.done)
        self.assertIsNone(self.server.voice_client)
        await discord_voice.come(self.server, self.server.channels[1])
        self.assertTrue(self.server.voice_client.is_connected())

    async def test_what_he_hadnt_begun_when_it_ended(self):
        async def shown_out():
            await self.server.puts_him_in(None)
        for ends in (lambda: discord_voice.leave(self.server), shown_out):
            with self.subTest(ends):
                await self.joins()
                self.playing, call = None, self.call
                begun = [call.say(sound)[1] for sound in ("one", "two", "three")]
                await self.says("one")
                await ends()
                self.assertEqual([await self.told(b) for b in begun], [True, False, False])
                self.assertEqual((call.over, call.busy), (True, False))
                before, late = call.say("four")
                self.assertEqual((before, await self.told(late)), (0, False))
                await self.until(call._talk.done)
                self.assertIsNone(self.server.voice_client)

    async def test_whoever_asked_is_told_as_he_is_shown_out(self):
        """Not once Discord has said he is gone, which may take its time."""
        self.keys = False
        begun = self.call.say("one")[1]
        self.server.answers = False
        with patch.object(discord_voice, "LEAVE_TIMEOUT_SEC", 60):
            leaving = asyncio.create_task(discord_voice.leave(self.server))
            self.assertIs(await self.told(begun), False)
            self.assertFalse(leaving.done())
            self.assertTrue(self.call.over)
            leaving.cancel()

    async def test_one_that_goes_wrong_isnt_the_last(self):
        self.breaks = discord.ClientException("Not connected to voice.")
        with self.assertLogs(discord_voice.logger, "ERROR") as log:
            self.assertIs(await self.told(self.call.say("one")[1]), False)
        self.assertIn("Not connected to voice.", log.output[0])
        self.breaks = None
        two, three = (self.call.say(sound)[1] for sound in ("two", "three"))
        await self.says("two")
        with self.assertLogs(discord_voice.logger, "WARNING") as log:
            self.ends(OSError("the sound card is on fire"))
            await self.says("three")
        self.assertIn("on fire", log.output[0])
        self.assertEqual([await self.told(b) for b in (two, three)], [True, True])

    async def test_somebody_who_no_longer_waits(self):
        self.call.say("one")[1].cancel()
        self.call.say("two")
        await self.says("one")
        self.ends()
        await self.says("two")

    async def test_he_leaves_when_there_is_nothing_to_say(self):
        self.call.say("one")
        await self.says("one")
        await self.later(400)       # a long one
        self.ends()
        await self.until(lambda: not self.call.busy)
        await self.later(297)
        self.assertFalse(self.call.over)
        await discord_voice.join(self.server.channels[1])       # "I am already in"
        await self.later(297)
        self.assertFalse(self.call.over)
        await self.later(3.1)
        await self.until(lambda: self.server.voice_client is None)
        self.assertEqual(self.server.asked[-1], (None, False))
        await self.until(self.call._talk.done)
        self.assertIsNone(self.call._talk.exception())

    async def says_one(self, seconds=5.1):
        """A line of `seconds`, from its start to its end."""
        self.call.say("one")
        await self.later(discord_voice.SETTLE_SEC + 0.1)
        await self.says("one")
        await self.later(seconds)
        self.ends()
        await self.until(lambda: not self.call.busy)

    async def comes(self, channel=1):
        await discord_voice.come(self.server, self.server.channels[channel])
        self.call = self.server.voice_client
        await self.later(0)

    async def gone(self):
        await self.until(lambda: self.server.voice_client is None)
        self.assertEqual(self.server.asked[-1], (None, False))

    async def test_come_for_a_voice_he_leaves_once_he_has_said_it(self):
        await discord_voice.leave(self.server)
        await self.comes()
        with discord_voice.wanted(self.server):
            await self.later(200)           # he thinks of it
            self.assertFalse(self.call.over)
            await self.says_one(60)
        await self.later(8)
        self.assertFalse(self.call.over, "for whoever asks again at once")
        await self.later(2.1)
        await self.gone()

    async def test_and_not_while_he_thinks_of_another(self):
        await discord_voice.leave(self.server)
        await self.comes()
        with discord_voice.wanted(self.server):
            with discord_voice.wanted(self.server):
                await self.says_one()
            await self.later(60)
            self.assertFalse(self.call.over)
            await self.says_one()
        await self.later(10.1)
        await self.gone()

    async def test_if_nothing_came_of_it_he_goes_too(self):
        await discord_voice.leave(self.server)
        await self.comes()
        with contextlib.suppress(RuntimeError), discord_voice.wanted(self.server):
            await self.later(60)
            raise RuntimeError("no model")
        await self.gone()

    async def test_where_join_had_him_come_he_stays(self):
        async def join_first():
            await discord_voice.join(self.server.channels[1])
            await self.comes()

        async def join_after():
            await self.comes()
            await discord_voice.join(self.server.channels[1])
        for how in (join_first, join_after):
            with self.subTest(how.__name__):
                await discord_voice.leave(self.server)
                await how()
                self.call = self.server.voice_client
                await self.says_one()
                await self.later(290)
                self.assertFalse(self.call.over)

    async def test_whose_chat_he_answers_aloud(self):
        """R36: of the one channel that /join has him in."""
        one, two = self.server.channels.values()

        def answers():
            return [discord_voice.staying_in(channel) for channel in (one, two)]
        self.assertEqual(answers(), [None, None], "a room of ours, and no voice channel")
        with patch.object(discord, "VoiceChannel", Room):
            self.assertEqual(answers(), [self.call, None])
            self.call._connection.state = LOST
            self.assertEqual(answers(), [self.call, None], "he is being called again")
            self.call._connection.state = THROUGH
            await discord_voice.come(self.server, two)
            self.assertEqual(answers(), [None, None], "he came for /voice alone")
            await discord_voice.join(two)
            self.assertEqual(answers(), [None, self.call])
            self.call.over = True
            self.assertEqual(answers(), [None, None], "he is on his way out")
            self.call.over = False
            await discord_voice.leave(self.server)
            self.assertEqual(answers(), [None, None])

    async def test_but_not_in_another_channel_he_came_to_for_a_voice(self):
        await self.comes(2)
        self.assertEqual(self.call.channel.name, "The Den")
        await self.says_one()
        await self.later(10.1)
        await self.gone()

    async def test_join_has_him_stay_wherever_he_is_put(self):
        await discord_voice.leave(self.server)
        self.arrives = lambda: self.server.puts_him_in(self.server.channels[2], "b.example")
        with self.assertRaisesRegex(CannotJoin, "put me in The Den instead"):
            await discord_voice.join(self.server.channels[1])
        self.assertTrue(self.server.voice_client.asked_to_stay)

    async def test_a_voice_elsewhere_that_he_was_never_put_through_to(self):
        """He is still where /join had him come."""
        with patch.object(self.call, "move_to", AsyncMock()), self.assertRaisesRegex(CannotJoin, "did not put me through"):
            await discord_voice.come(self.server, self.server.channels[2])
        self.assertTrue(self.call.asked_to_stay)

    async def test_discord_has_him_begin_anew(self):
        """The library forgets every call then, even as he is being put
        through to one."""
        for how, stays in ((discord_voice.join, True), (lambda c: discord_voice.come(self.server, c), False)):
            with self.subTest(stays=stays):
                await discord_voice.leave(self.server)

                async def anew():
                    self.server.calls.clear()
                self.arrives = anew
                await how(self.server.channels[1])
                self.assertIsNone(self.server.voice_client)
                self.assertEqual(discord_voice._calls[9].asked_to_stay, stays)
                # And again, now that he is there.
                await self.comes()
                self.assertEqual(self.call.asked_to_stay, stays)
        await discord_voice.join(self.server.channels[1])
        self.server.calls.clear()
        await self.comes(2)
        self.assertFalse(self.call.asked_to_stay, "that was the other channel")

    async def test_in_a_channel_the_library_doesnt_know(self):
        await discord_voice.leave(self.server)
        await self.comes()
        await self.call.on_voice_state_update({"channel_id": "77", "session_id": "s"})
        self.assertIsNone(self.call.channel)
        await self.says_one()
        await self.later(10.1)
        await self.gone()
        await self.until(self.call._talk.done)
        self.assertIsNone(self.call._talk.exception())
        await discord_voice.join(self.server.channels[1])

    def test_who_is_wanted_is_counted_by_server(self):
        other = types.SimpleNamespace(id=10)
        with discord_voice.wanted(self.server), discord_voice.wanted(self.server), discord_voice.wanted(None):
            self.assertEqual((discord_voice._wanted[9], discord_voice._wanted[10]), (2, 0))
            with discord_voice.wanted(other):
                self.assertEqual(discord_voice._wanted[10], 1)
            self.assertEqual(discord_voice._wanted[10], 0)
        self.assertEqual(dict(discord_voice._wanted), {})

    async def test_but_not_from_under_somebody(self):
        """Whoever has him stay just then holds the door."""
        async with discord_voice._door(self.server):
            await self.later(301)
            self.call.stay()
        await self.later(0)
        self.assertFalse(self.call.over)
        async with discord_voice._door(self.server):
            await self.later(301)
            self.call.say("one")
        await self.says("one")
        self.assertFalse(self.call.over)

    def test_nothing_of_the_librarys_goes_by_these_names(self):
        ours = {name for name in vars(discord_voice.Call) if not name.startswith("__")} - {"disconnect", "cleanup", "play", "guild"}
        self.assertEqual({name for name in ours if hasattr(discord.VoiceClient, name)}, set())
        plain = discord.VoiceClient(self.server.state._get_client(), self.server.channels[1])
        self.assertEqual({"over", "asked_to_stay", "_line", "_last", "_talk", "_first"} & set(vars(plain)), set())

    async def test_with_the_librarys_own_player(self):
        sent = []
        with patch.object(discord_voice.Call, "play", discord.VoiceClient.play), \
                patch.object(discord_voice.Call, "send_audio_packet", lambda call, data, encode: sent.append((data, encode))):
            begun = [self.call.say(Sound(packets))[1] for packets in (2, 1)]
            self.assertEqual([await self.told(b) for b in begun], [True, True])
            await self.until(lambda: not self.call.busy)
        self.assertEqual(sent.count((b"a packet", False)), 3)

    async def test_he_has_the_door_until_he_is_out(self):
        """/leave comes as he ends a lost call: whoever has him come next has
        to wait until that is over."""
        self.call._connection.state = LOST
        self.call.say("one")
        await self.later(0)
        self.server.answers = False
        with patch.object(discord_voice, "LEAVE_TIMEOUT_SEC", 0.5), self.assertLogs(discord_voice.logger, "WARNING"):
            await self.later(JOIN_TIMEOUT_SEC + 0.1)
            self.assertTrue(discord_voice._door(self.server).locked())
            leaving = asyncio.create_task(discord_voice.leave(self.server))
            await asyncio.sleep(0.05)
            self.assertTrue(discord_voice._door(self.server).locked())
            await self.until(self.call._talk.done)
            await leaving
        self.assertFalse(discord_voice._door(self.server).locked())
        self.assertIsNone(self.server.voice_client)

    async def test_after_a_call_that_was_lost_as_he_spoke(self):
        """The library's player gives up on that sound without saying it has
        ended, and then plays no other: "Already playing audio."."""
        with patch.object(discord_voice.Call, "play", discord.VoiceClient.play), \
                patch.object(discord_voice.Call, "send_audio_packet", MagicMock()):
            self.assertIs(await self.told(self.call.say(Sound(10**6))[1]), True)
            self.call._connection.timeout = 0.05        # it waits as long to be called again
            self.call._connection.state = LOST
            await self.until(lambda: not self.call.busy)
            self.call._connection.state = THROUGH
            self.assertTrue(self.call.is_playing())
            begun = self.call.say(Sound())[1]
            await self.later(0)
            await self.later(5.1)
            self.assertIs(await self.told(begun), True)
            await self.until(lambda: not self.call.busy)


class TestTheCommands(unittest.IsolatedAsyncioTestCase):
    def asked_in(self, channel):
        interaction = _fake_interaction("someone")
        interaction.guild = channel.guild if channel else None
        interaction.user.voice = types.SimpleNamespace(channel=channel) if channel else None
        return interaction

    async def join(self, interaction, voice=True):
        fritz = _make_cog()
        with patch.object(speech, "voice", lambda: voice):
            await fritz.join_slash.callback(fritz, interaction)

    async def test_join_answers_discord_before_it_calls(self):
        """Discord waits three seconds for an answer, and a call takes longer:
        with none, whoever asked saw "The application did not respond"."""
        channel = Channel()
        interaction = self.asked_in(channel)
        connect = channel.connect

        async def late(**how):
            interaction.response.defer.assert_awaited_once()
            return await connect(**how)
        channel.connect = late
        await self.join(interaction)
        # And what they may ask of him there, which nothing else would tell them.
        interaction.said.assert_awaited_once_with(f"Joined The Lounge! {discord_voice.IN_ITS_CHAT}", ephemeral=False)
        interaction.response.send_message.assert_not_called()

    async def test_join_says_what_it_can_at_once_and_to_them_alone(self):
        for channel, cog, says in (
            (None, {}, NOT_THERE),
            (Channel(), {"voice": None}, "I have no voice on this instance"),
            (Channel(permissions=_permissions(speak=False)), {}, "Speak"),
        ):
            with self.subTest(says):
                interaction = self.asked_in(channel)
                await self.join(interaction, **cog)
                (said,), how = interaction.response.send_message.await_args
                self.assertIn(says, said)
                self.assertEqual(how, {"ephemeral": True})
                interaction.response.defer.assert_not_called()
                self.assertEqual(channel.asked if channel else [], [])

    async def test_join_from_a_dm(self):
        interaction = self.asked_in(None)
        del interaction.user.voice            # a User has none, only a Member
        await self.join(interaction)
        self.assertEqual(interaction.response.send_message.await_args.args, (NOT_THERE,))

    async def test_join_says_why_discord_wouldnt(self):
        channel = Channel()
        channel.refuses = asyncio.TimeoutError()
        interaction = self.asked_in(channel)
        with self.assertLogs("bot_adapters", "ERROR") as log:
            await self.join(interaction)
        (said,), how = interaction.said.await_args
        self.assertIn("within 20 seconds", said)
        self.assertEqual(how, {"ephemeral": False})     # where "is thinking…" was, for all to see
        self.assertIs(log.records[0].exc_info[0], asyncio.TimeoutError, "what the library raised, not what he says of it")

    async def test_leave(self):
        cog = _make_cog()
        channel = Channel()
        for interaction in (self.asked_in(None), self.asked_in(channel)):
            await cog.leave_slash.callback(cog, interaction)
            self.assertIn("not in a voice channel", interaction.response.send_message.await_args.args[0])
            interaction.response.defer.assert_not_called()
        await discord_voice.join(channel)
        interaction = self.asked_in(channel)
        await cog.leave_slash.callback(cog, interaction)
        interaction.response.defer.assert_awaited_once()
        interaction.said.assert_awaited_once_with("Disconnected.", ephemeral=False)
        self.assertIsNone(channel.guild.voice_client)

    async def voice(self, interaction, reply="Good evening, sir.", meanwhile=None, edit=None):
        """/voice; `meanwhile` happens while he thinks of his answer."""
        fritz = _make_cog()
        self.answer = interaction.said.return_value = MagicMock(edit=AsyncMock(side_effect=edit))

        def thinks(*_, **__):
            if meanwhile:
                asyncio.run_coroutine_threadsafe(meanwhile(), loop).result(5)
            if isinstance(reply, Exception):
                raise reply
            return {"text": reply}
        loop = asyncio.get_running_loop()
        with patch("bot_commands.ask_stuff", thinks), _voice(), \
                patch("bot_commands.voice_message.ogg_opus", return_value=b"OggS"), \
                patch("bot_commands.voice_message.send", AsyncMock()) as self.sent:
            await fritz.voice_slash.callback(fritz, interaction, message="say this")
        return [call.args[0] for call in interaction.said.await_args_list]

    def slowly(self, connect):
        async def connects(**how):
            await asyncio.sleep(0.2)
            return await connect(**how)
        return connects

    async def test_voice_comes_to_whoever_asks(self):
        """While he thinks: he isn't heard the moment he is there."""
        channel = Channel()

        async def there():
            async with asyncio.timeout(5):
                while not (channel.guild.voice_client and channel.guild.voice_client.is_connected()):
                    await asyncio.sleep(0)
        self.assertEqual(await self.voice(self.asked_in(channel), meanwhile=there), ["Playing voice for: 'say this'"])
        [sound] = channel.guild.voice_client.given
        self.assertEqual(len(sound.read()), 3840)
        self.sent.assert_not_awaited()

    async def test_voice_has_him_wanted_there_until_it_is_said(self):
        for reply in ("Good evening, sir.", RuntimeError("no model")):
            with self.subTest(reply=reply):
                wanted, channel = [], Channel()

                async def thinking():
                    wanted.append(discord_voice._wanted[9])

                def given(call, sound, say=Call.say):
                    wanted.append(discord_voice._wanted[9])
                    return say(call, sound)
                spoken = isinstance(reply, str)
                with patch.object(Call, "say", given), \
                     contextlib.nullcontext() if spoken else self.assertLogs("bot_adapters", "ERROR"):
                    await self.voice(self.asked_in(channel), reply=reply, meanwhile=thinking)
                self.assertEqual((wanted, dict(discord_voice._wanted)), ([1, 1] if spoken else [1], {}))
                self.assertFalse(channel.guild.voice_client.asked_to_stay)

    async def test_voice_from_a_dm(self):
        [said] = await self.voice(self.asked_in(None))
        self.assertEqual(said, "I am in no voice channel here, sir. I send it instead.")
        self.assertEqual(dict(discord_voice._wanted), {})

    async def test_voice_says_what_is_before_it(self):
        channel = Channel()
        said = []
        for _ in range(3):
            said += await self.voice(self.asked_in(channel))
        self.assertEqual(said, ["Playing voice for: 'say this'", "Playing voice for: 'say this', after the one before it",
                                "Playing voice for: 'say this', after the 2 before it"])
        self.assertEqual(len(channel.asked), 1)

    async def test_voice_from_somebody_in_no_channel(self):
        """He says it where he is, as before."""
        channel = Channel()
        await discord_voice.join(channel)
        interaction = self.asked_in(channel)
        interaction.user.voice = None
        self.assertEqual(await self.voice(interaction), ["Playing voice for: 'say this'"])
        self.assertEqual(len(channel.guild.voice_client.given), 1)
        # But he isn't had back into one he is just leaving.
        interaction = self.asked_in(channel)
        interaction.user.voice = None
        channel.guild.voice_client.over = True
        self.assertEqual(await self.voice(interaction), ["I am in no voice channel here, sir. I send it instead."])
        self.assertEqual(len(channel.asked), 1)
        self.sent.assert_awaited_once()

    async def test_voice_follows_them(self):
        """They went to another channel while he thought."""
        lounge = Channel()
        den = Channel(id=2, name="The Den", guild=lounge.guild)
        interaction = self.asked_in(lounge)

        async def moves():
            interaction.user.voice = types.SimpleNamespace(channel=den)
        await self.voice(interaction, meanwhile=moves)
        call = lounge.guild.voice_client
        self.assertEqual((call.channel.name, len(call.given)), ("The Den", 1))

    async def test_what_was_in_the_way_as_they_asked_may_be_gone(self):
        lounge = Channel()
        den = Channel(id=2, name="The Den", guild=lounge.guild)
        interaction = self.asked_in(lounge)
        await discord_voice.join(den)
        call = lounge.guild.voice_client
        call.busy = True

        async def falls_silent():
            await asyncio.sleep(0.05)
            call.busy = False
        self.assertEqual(await self.voice(interaction, meanwhile=falls_silent), ["Playing voice for: 'say this'"])
        self.assertEqual((call.channel.name, len(call.given)), ("The Lounge", 1))
        # Or they come into one themselves.
        await discord_voice.leave(lounge.guild)
        interaction = self.asked_in(lounge)
        interaction.user.voice = None

        async def comes_in():
            await asyncio.sleep(0.05)
            interaction.user.voice = types.SimpleNamespace(channel=lounge)
        self.assertEqual(await self.voice(interaction, meanwhile=comes_in), ["Playing voice for: 'say this'"])

    async def test_voice_sends_what_it_cant_say_there(self):
        for how, says in ((lambda c: setattr(c, "_permissions", _permissions(connect=False)), "my role lacks *Connect* there"),
                          (lambda c: setattr(c, "refuses", asyncio.TimeoutError()), "within 20 seconds"),
                          (lambda c: setattr(c, "refuses", ZeroDivisionError("?")), "The channel declined my company")):
            with self.subTest(says):
                channel = Channel()
                how(channel)
                with patch("bot_commands.METRICS.record_error") as counted, \
                        self.assertLogs("bot_commands", "WARNING") if channel.refuses else contextlib.nullcontext():
                    [said] = await self.voice(self.asked_in(channel))
                self.assertIn(says, said)
                self.assertTrue(said.endswith(" I send it instead."), said)
                self.assertEqual(len(channel.asked), bool(channel.refuses), "he tries it once")
                self.assertEqual([c.args for c in counted.call_args_list],
                                 [("discord_commands.voice.join", channel.refuses)] if channel.refuses else [])
                self.assertIs(self.sent.await_args.args[3], self.answer)

    async def test_voice_sends_what_he_didnt_get_to_say(self):
        channel = Channel()
        await discord_voice.join(channel)
        channel.guild.voice_client.begins = False
        for gone in (None, discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message")):
            self.assertEqual(len(await self.voice(self.asked_in(channel), edit=gone)), 1)
            self.assertIn("could not say it in the channel", self.answer.edit.await_args.kwargs["content"])
            self.sent.assert_awaited_once()
            self.assertIs(self.sent.await_args.args[3], self.answer)

    async def test_voice_with_nothing_to_say_leaves_nobody_waiting(self):
        """He is on his way in when it turns out there is nothing to say."""
        for reply in ("\U0001f642", RuntimeError("no model")):
            channel = Channel()
            channel.connect = self.slowly(channel.connect)
            with contextlib.nullcontext() if isinstance(reply, str) else self.assertLogs("bot_adapters", "ERROR"), \
                    patch("bot_commands.speech.say", return_value=None):
                await self.voice(self.asked_in(channel), reply=reply)
            self.assertTrue(channel.guild.voice_client.is_connected())
            self.assertEqual(channel.guild.voice_client.given, [])

    async def test_health_says_whether_he_would_be_heard(self):
        cog = _make_cog()
        for voice in (None, MagicMock()):
            interaction = _fake_interaction("someone")
            with patch.object(speech, "voice", lambda: voice), \
                    patch.object(discord_status.LINE, "mind", AsyncMock(return_value="well")):
                await cog.health_slash.callback(cog, interaction)
            up = interaction.said.await_args.kwargs["view"].up
            self.assertIn(f"**Voice channels** {discord_voice.readiness(voice is not None)}", up.numbers.parts[0])
            self.assertEqual("speech engine" in up.numbers.parts[0], voice is None)
            self.assertEqual("**My voice**:" in up.plain.parts[0], voice is None)


class TestTheTry(unittest.IsolatedAsyncioTestCase):
    """scripts/try_discord_voice.py, up to the sound itself."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("try_discord_voice", REPO / "scripts" / "try_discord_voice.py")
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def test_the_notes_are_what_discord_plays(self):
        """Two channels of 16-bit samples at 48,000 a second, starting and
        ending in silence, and never loud."""
        samples = array.array("h", self.script.notes())
        self.assertEqual(len(samples), 2 * 3 * 4 * int(48_000 * 0.45))
        self.assertEqual(samples[0::2], samples[1::2])
        self.assertLess(max(abs(s) for s in samples[:20]), 40)
        self.assertLess(max(abs(s) for s in samples[-20:]), 40)
        self.assertTrue(12_000 < max(samples) < 18_000)
        self.assertLess(len(samples) / 2 / 48_000, self.script.PLAY_SEC - 5, "with time to spare")

    async def play(self, keys=True, successes=90, failures=0, lost=False, error=None):
        channel = Channel()
        connect = channel.connect
        self.waited = []

        async def with_keys(**how):
            call = await connect(**how)
            call.can_encrypt = keys
            call.dave_session = keys and MagicMock()
            if keys:
                call.dave_session.get_encryption_stats.return_value = types.SimpleNamespace(
                    successes=successes, failures=failures)

            def play(source, after):
                self.waited = [w.args[0] for w in self.script.asyncio.sleep.await_args_list]
                call.connected = not lost
                after(error)
            call.play = play
            return call
        channel.connect = with_keys
        with contextlib.redirect_stdout(io.StringIO()) as said, \
             patch.object(self.script.asyncio, "sleep", AsyncMock()):
            went = await self.script.play(channel)
        self.assertIsNone(channel.guild.voice_client, "he leaves, whatever came of it")
        return went, said.getvalue()

    async def test_it_says_whether_the_notes_were_encrypted_and_played(self):
        for how, says in (({}, "played, 3 times, encrypted from end to end"), ({"keys": False}, "NOT encrypted"),
                          ({"failures": 3}, "NOT encrypted"),
                          ({"successes": 0}, "NOT encrypted"), ({"lost": True}, "The call was lost"),
                          ({"error": OSError("no")}, "couldn't be played: OSError('no')")):
            with self.subTest(says):
                went, said = await self.play(**how)
                self.assertEqual(went, how == {})
                self.assertIn(says, said)

    async def test_he_is_there_a_while_before_the_first_note(self):
        """Played as he came in, nobody heard them, and it said all was well."""
        await self.play()
        self.assertEqual(self.waited[-1], discord_voice.SETTLE_SEC)
        self.assertGreaterEqual(discord_voice.SETTLE_SEC, 5)

    async def test_what_went_unencrypted_is_counted(self):
        self.assertIn("(90 encrypted, 3 not)", (await self.play(failures=3))[1])
        self.assertIn("(no keys)", (await self.play(keys=False))[1])

    async def message(self, sound=b"OggS", writes=None, **sent):
        sent = types.SimpleNamespace(**{
            "flags": discord.MessageFlags(voice=True), "jump_url": "https://discord.com/channels/1/2/3",
            "attachments": [MagicMock(duration=5.4)], **sent}) if sent != {"none": True} else None
        voice_message = self.script.voice_message
        with contextlib.redirect_stdout(io.StringIO()) as said, \
             patch.object(voice_message, "ogg_opus", return_value=sound) as made, \
             patch.object(voice_message, "send", AsyncMock(return_value=sent)) as self.sent:
            self.chat = MagicMock(send=AsyncMock(return_value="the line", side_effect=writes))
            went = await self.script.message(self.chat)
        self.samples = made.call_args.args[0]
        return went, said.getvalue()

    async def test_the_notes_go_as_a_voice_message(self):
        went, said = await self.message()
        self.assertTrue(went)
        self.assertIn("a voice message of 5.4 seconds: https://discord.com/channels/1/2/3", said)
        self.sent.assert_awaited_once_with(self.chat, b"OggS", self.samples, "the line")
        self.assertEqual(len(self.samples), 3 * 4 * int(24_000 * 0.45), "at the rate of his voice")
        self.assertTrue(0.4 < self.samples.max() < 0.55)

    async def test_and_it_says_when_they_didnt(self):
        for how, says in (({"none": True}, "Send Voice Messages"), ({"sound": None}, "Opus wasn't found"),
                          ({"flags": discord.MessageFlags()}, "NOT as a voice message"),
                          ({"attachments": []}, "NOT as a voice message"),
                          ({"attachments": [MagicMock(**{"is_voice_message.return_value": False})]},
                           "NOT as a voice message")):
            with self.subTest(says):
                went, said = await self.message(**how)
                self.assertFalse(went)
                self.assertIn(says, said)
        went, said = await self.message(writes=discord.Forbidden(
            types.SimpleNamespace(status=403, reason="Forbidden"), "Missing Permissions"))
        self.assertFalse(went)
        self.assertIn("He can't write there: 403 Forbidden", said)
        self.sent.assert_not_awaited()

    async def test_what_it_is_told_to_do_is_what_it_does(self):
        """The whole of it, but for Discord."""
        chat = MagicMock(spec=discord.TextChannel)

        class Client:
            def __init__(self, intents):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            async def login(self, token):
                pass

            async def connect(self):
                await asyncio.Event().wait()

            async def wait_until_ready(self):
                pass

            def get_channel(self, id):
                return {5: chat}.get(id)

            async def fetch_channel(self, id):
                if id == 7:         # a direct message
                    return chat
                raise discord.NotFound(types.SimpleNamespace(status=404, reason="Not Found"), "Unknown Channel")

        for channel, went, code in ((5, True, 0), (5, False, 1), (7, True, 0), (6, True, 1)):
            with self.subTest(channel=channel, went=went), contextlib.redirect_stdout(io.StringIO()) as said, \
                 patch.object(self.script.discord, "Client", Client), \
                 patch.object(self.script.fritz_utils, "DISCORD_BOT_TOKEN", "x"), \
                 patch.object(self.script, "message", AsyncMock(return_value=went)) as message, \
                 patch.object(self.script, "play", AsyncMock()) as play:
                self.assertEqual(await self.script.main(channel, as_message=True), code)
                self.assertEqual(message.await_count, channel != 6)
                self.assertEqual("He sees no channel of that number" in said.getvalue(), channel == 6)
                self.assertEqual(await self.script.main(channel), 1, "nor is it a voice channel")
                play.assert_not_awaited()

    def test_it_wont_take_him_out_of_a_call_or_play_to_nobody(self):
        channel = Channel()
        me = channel.guild.me = types.SimpleNamespace(voice=None)
        channel.permissions_for = lambda member: _permissions() if member is me else None
        channel.voice_states = {}
        self.assertIn("Nobody is in The Lounge", self.script.in_the_way(channel))
        channel.voice_states = {5: "somebody"}
        self.assertIsNone(self.script.in_the_way(channel))
        me.voice = types.SimpleNamespace(channel=types.SimpleNamespace(name="The Den"))
        self.assertIn("in The Den already", self.script.in_the_way(channel))


class TestReadiness(unittest.TestCase):
    def ready(self, speaks=True, versions=None, opus=None):
        versions = {"davey": "0.1.7", "PyNaCl": "1.6.2"} if versions is None else versions
        with patch.object(discord_voice, "_version", versions.get), \
             patch.object(discord.opus.Encoder, "get_opus_version", MagicMock(side_effect=opus, return_value="1.5")):
            return discord_voice.readiness(speaks)

    def test_all_of_it_is_there(self):
        self.assertEqual(self.ready(), f"ready (discord.py {discord.__version__}, davey 0.1.7)")

    def test_what_is_missing_is_named(self):
        self.assertIn("not ready: davey isn't installed (", self.ready(versions={"PyNaCl": "1.6.2"}))
        self.assertIn("davey none)", self.ready(versions={"PyNaCl": "1.6.2"}))
        self.assertIn("not ready: PyNaCl isn't installed (", self.ready(versions={"davey": "0.1.7"}))
        self.assertIn("not ready: discord.py can't use this davey yet",
                      self.ready(versions={"davey": "0.2.0", "PyNaCl": "1.6.2"}))
        self.assertIn("this davey yet", self.ready(versions={"davey": "1.0", "PyNaCl": "1.6.2"}))
        with patch.object(discord.voice_state, "has_dave", False):
            self.assertIn("not ready: davey couldn't be loaded (", self.ready())
        with patch.object(discord.voice_client, "has_nacl", False):
            self.assertIn("not ready: PyNaCl couldn't be loaded (", self.ready())
        self.assertIn("not ready: Opus wasn't found (", self.ready(opus=discord.opus.OpusNotLoaded()))
        self.assertIn("not ready: he has no speech engine (", self.ready(speaks=False))
        self.assertIn("Opus wasn't found, he has no speech engine", self.ready(speaks=False, opus=OSError()))

    def test_the_encryption_is_really_there(self):
        """Not a stand-in: what this machine has. Without it he joins nothing."""
        self.assertIsNotNone(discord_voice._version("davey"))
        self.assertTrue(discord.voice_state.has_dave)
        self.assertTrue(discord.voice_client.has_nacl)

    @unittest.skipUnless(sys.platform == "win32", "elsewhere Opus is the system's, not discord.py's")
    def test_opus_comes_with_the_library_on_windows(self):
        discord.opus.Encoder.get_opus_version()

    def test_the_image_has_opus(self):
        """On Linux the library brings none, and looks for the system's."""
        installs = (REPO / "Dockerfile").read_text(encoding="utf-8").split("AS runtime")[1]
        self.assertRegex(installs, r"(?m)^    libopus0 \\$")


if __name__ == "__main__":
    unittest.main()
