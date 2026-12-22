"""Tests for which servers he is in, and who can add him (discord_servers)."""
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import discord_servers
import fritz_utils
import main_discord

OWNER, MINE, THEIRS = 111111111111111111, 222222222222222222, 333333333333333333


def _guild(number=THEIRS, name="Some *place*", members=12):
    return types.SimpleNamespace(id=number, name=name, member_count=members, leave=AsyncMock())


def _client(*guilds, public=True):
    owner = MagicMock(send=AsyncMock())
    return types.SimpleNamespace(application=types.SimpleNamespace(bot_public=public), guilds=list(guilds),
                                 get_user=MagicMock(return_value=None), fetch_user=AsyncMock(return_value=owner),
                                 owner=owner)


class ServersCase(unittest.IsolatedAsyncioTestCase):
    allowed: frozenset = frozenset()
    root = f"discord-{OWNER}"

    def setUp(self):
        for p in (patch.object(fritz_utils, "DISCORD_ALLOWED_GUILDS", self.allowed),
                  patch.object(fritz_utils, "ROOT_USER", self.root), patch.object(discord_servers, "_told", set())):
            p.start()
            self.addCleanup(p.stop)

    def told(self, client) -> list[str]:
        return [c.args[0] for c in client.owner.send.await_args_list]


class TestAddedToAServer(ServersCase):
    async def test_his_owner_is_told_which_and_how_big(self):
        client, guild = _client(), _guild()
        await discord_servers.joined(client, guild)
        client.fetch_user.assert_awaited_once_with(OWNER)
        [said] = self.told(client)
        self.assertIn(r"**Some \*place\***, 12 members.", said)
        self.assertIn("*Public Bot*", said)
        self.assertIn("`DISCORD_ALLOWED_GUILDS`", said)
        guild.leave.assert_not_awaited()
        # The name is a stranger's: it opens nothing and pings no one.
        how = client.owner.send.await_args.kwargs
        self.assertEqual((how["suppress_embeds"], how["allowed_mentions"].to_dict()), (True, {"parse": []}))

    async def test_a_bot_only_he_can_add_says_nothing_of_strangers(self):
        client = _client(public=False)
        await discord_servers.joined(client, _guild(members=1))
        [said] = self.told(client)
        self.assertIn("1 member.", said)
        self.assertNotIn("Public Bot", said)

    async def test_a_size_and_a_name_discord_does_not_say(self):
        client = _client(public=False)
        await discord_servers.joined(client, _guild(members=None, name=None))
        self.assertIn("**one with no name**, of a size Discord doesn't say.", self.told(client)[0])

    async def test_once_for_each_server(self):
        client = _client()
        for guild in (_guild(), _guild(), _guild(MINE)):
            await discord_servers.joined(client, guild)
        self.assertEqual(len(self.told(client)), 2)

    async def test_one_he_knows_already_is_not_fetched(self):
        client = _client()
        client.get_user.return_value = client.owner
        await discord_servers.joined(client, _guild())
        client.fetch_user.assert_not_awaited()
        self.assertEqual(len(self.told(client)), 1)

    async def test_the_bot_hands_it_on(self):
        with patch.object(discord_servers, "joined", AsyncMock()) as joined:
            guild = _guild()
            await main_discord.on_guild_join(guild)
        joined.assert_awaited_once_with(main_discord.client, guild)


class TestAnOwnerWhoCannotBeTold(ServersCase):
    root = "telegram-42"

    async def test_nobody_is_asked_for(self):
        client = _client()
        with self.assertLogs("discord_servers", "WARNING") as logs:
            await discord_servers.joined(client, _guild())
        self.assertIn("no Discord account", logs.output[0])
        client.fetch_user.assert_not_awaited()


class TestTheServersAllowedHim(ServersCase):
    allowed = frozenset({MINE})

    async def test_another_is_left_once_he_has_said_so(self):
        client, guild = _client(), _guild()
        order = []
        client.owner.send.side_effect = lambda *a, **k: order.append("told")
        guild.leave.side_effect = lambda: order.append("left")
        await discord_servers.joined(client, guild)
        self.assertEqual(order, ["told", "left"])
        self.assertIn("so I am leaving it.", self.told(client)[0])
        self.assertNotIn("Public Bot", self.told(client)[0])

    async def test_his_own_is_not(self):
        guild = _guild(MINE)
        await discord_servers.joined(_client(), guild)
        guild.leave.assert_not_awaited()

    async def test_it_is_left_though_his_owner_cannot_be_told(self):
        for why in (discord.Forbidden(MagicMock(status=403, reason="no"), "Cannot send messages to this user"),
                    OSError("no network"), TimeoutError()):
            with self.subTest(why=type(why).__name__), self.assertLogs("discord_servers", "WARNING"):
                discord_servers._told.clear()
                client, guild = _client(), _guild()
                client.owner.send.side_effect = why
                await discord_servers.joined(client, guild)
                guild.leave.assert_awaited_once()

    async def test_as_he_logs_in_he_leaves_what_he_was_added_to_meanwhile(self):
        mine, theirs, others = _guild(MINE), _guild(), _guild(THEIRS + 1)
        theirs.leave.side_effect = discord.HTTPException(MagicMock(status=500, reason="no"), "no")
        client = _client(mine, theirs, others)
        with self.assertLogs("discord_servers", "INFO") as logs:
            await discord_servers.look(client)
        self.assertIn(f"In 3 server(s): 'Some *place*' ({MINE}), ", logs.output[0])
        mine.leave.assert_not_awaited()
        theirs.leave.assert_awaited_once()
        others.leave.assert_awaited_once()
        self.assertEqual(len(self.told(client)), 2)
        self.assertIn(r"**Some \*place\***, 12 members. I am leaving it.", self.told(client)[0])


    async def test_a_list_with_none_of_his_servers_is_taken_for_a_mistake(self):
        """One digit wrong, or a channel's number, and he was out of them all."""
        client = _client(_guild(THEIRS), _guild(THEIRS + 1))
        for _ in range(2):                      # and again when he reconnects
            with self.assertLogs("discord_servers", "ERROR"):
                await discord_servers.look(client)
        for guild in client.guilds:
            guild.leave.assert_not_awaited()
        self.assertEqual(self.told(client), [discord_servers.NONE_LISTED])

    async def test_nor_is_being_in_no_server_one(self):
        with self.assertNoLogs("discord_servers", "WARNING"):
            await discord_servers.look(_client())


class TestNoList(ServersCase):
    async def test_he_leaves_none_and_tells_no_one_of_those_he_was_in(self):
        client, guild = _client(), _guild()
        client.guilds.append(guild)
        await discord_servers.look(client)
        guild.leave.assert_not_awaited()
        self.assertEqual(self.told(client), [])


class TestTheList(unittest.TestCase):
    def read(self, value):
        with patch.dict("os.environ", {"DISCORD_ALLOWED_GUILDS": value}):
            return fritz_utils._discord_ids("DISCORD_ALLOWED_GUILDS")

    def test_numbers_with_commas_between_them(self):
        self.assertEqual(self.read(f" {MINE}, {THEIRS},"), {MINE, THEIRS})
        self.assertEqual(self.read(" "), frozenset())

    def test_what_is_no_number_stops_him(self):
        """Left out of the list, its server would be one he leaves."""
        for wrong in (f"{MINE},my server", "42", f"{MINE} {THEIRS}", "٣" * 18):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "DISCORD_ALLOWED_GUILDS has"):
                self.read(wrong)


class TestWhoCanAddHim(unittest.TestCase):
    def test_it_is_said_once_he_has_logged_in(self):
        with self.assertLogs("discord_servers", "WARNING") as logs:
            discord_servers.warn_if_public(_client())
        self.assertIn("Public Bot", logs.output[0])
        for quiet in (_client(public=False), types.SimpleNamespace(application=None)):
            with self.assertNoLogs("discord_servers", "WARNING"):
                discord_servers.warn_if_public(quiet)


if __name__ == "__main__":
    unittest.main()
