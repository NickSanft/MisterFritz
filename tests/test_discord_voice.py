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
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import discord_voice
import speech
from discord_voice import CannotJoin, JOIN_TIMEOUT_SEC, NOT_THERE
from tests.test_bot_commands import _fake_interaction, _make_cog

ME = object()
REPO = pathlib.Path(__file__).resolve().parent.parent


def _permissions(**without) -> discord.Permissions:
    return discord.Permissions(**{"view_channel": True, "connect": True, "speak": True, **without})


class Channel:
    """A voice channel, in a server where he is `guild.voice_client`."""

    def __init__(self, id=1, guild=None, name="The Lounge", permissions=None, user_limit=0, members=()):
        self.id, self.name, self.user_limit, self.members = id, name, user_limit, list(members)
        self.guild = guild or types.SimpleNamespace(id=9, voice_client=None, me=ME, change_voice_state=AsyncMock())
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


class Server:
    """Discord, as far as discord.py's own voice client asks it for anything:
    where he is, and a voice server to talk to."""
    id = 9

    def __init__(self):
        self.calls, self.asked = {}, []
        self.me = types.SimpleNamespace(voice=None)
        self.answers = True         # to being asked to put him somewhere
        user = types.SimpleNamespace(id=42)
        client = types.SimpleNamespace(user=user)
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

    async def close(self, code=1000):
        if not self.closed.done():
            self.closed.set_result(code)

    async def poll_event(self):
        code = await asyncio.shield(self.closed)
        raise discord.ConnectionClosed(types.SimpleNamespace(close_code=code), shard_id=None, code=code)


class TestTheLibrarysOwnCall(unittest.IsolatedAsyncioTestCase):
    """What a call of discord.py's really does while it is made, moved and
    ended: it is the one that retries, waits and starts over."""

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


class TestTheCommands(unittest.IsolatedAsyncioTestCase):
    def asked_in(self, channel):
        interaction = _fake_interaction("someone")
        interaction.response.is_done = MagicMock(side_effect=lambda: interaction.response.defer.await_count > 0)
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
        interaction.followup.send.assert_awaited_once_with("Joined The Lounge!")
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
        (said,), how = interaction.followup.send.await_args
        self.assertIn("within 20 seconds", said)
        self.assertEqual(how, {"ephemeral": True})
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
        interaction.followup.send.assert_awaited_once_with("Disconnected.")
        self.assertIsNone(channel.guild.voice_client)

    async def test_health_says_whether_he_would_be_heard(self):
        cog = _make_cog()
        for voice in (None, MagicMock()):
            interaction = _fake_interaction("someone")
            with patch.object(speech, "voice", lambda: voice):
                await cog.health_slash.callback(cog, interaction)
            embed = interaction.response.send_message.await_args.kwargs["embed"]
            said = next(f.value for f in embed.fields if f.name == "Voice channels")
            self.assertEqual(said, discord_voice.readiness(voice is not None))
            self.assertEqual("speech engine" in said, voice is None)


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
        self.assertEqual(self.waited[-1], self.script.SETTLE_SEC)
        self.assertGreaterEqual(self.script.SETTLE_SEC, 5)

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
