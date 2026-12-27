"""*Tell through Fritz*, on a person (plan 23, R32): what Discord sends as the
menu is pressed and its form comes back, down to what it is asked to deliver.
On the real relay's store, as test_tell_command.py: what /tell does with the
words after that is its."""
import asyncio
import inspect
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import bot_commands
import fritz_utils
import main_discord
import relay_format
import relay_router
import relay_store
from test_discord_answers import DiscordCase
from test_tell_command import GUILD_ID, RECIPIENT, RECIPIENT_SNOWFLAKE, SENDER, SENDER_SNOWFLAKE, TellTestCase

MENU, SUBMIT = 2, 5
FRITZ = 9
KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
WORDS = {"type": 18, "id": 2, "component": {"type": 4, "custom_id": "words", "value": "hello"}}
OFF = "The message relay is switched off."


def _who(number, name="bob", **more) -> dict:
    return {"id": str(number), "username": name, "global_name": name.title(), "discriminator": "0", "avatar": None, **more}


def _as_member(user: dict, **more) -> dict:
    return {"user": user, "nick": None, "roles": [], "joined_at": "2026-01-01T00:00:00+00:00", "deaf": False, "mute": False,
            "flags": 0, "permissions": "0", **more}


class MenuCase(TellTestCase, DiscordCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.bot.loop = asyncio.get_running_loop()
        bot_commands.install(self.bot)
        self.http = self.bot.http
        self.bot._connection._add_guild(discord.Guild(state=self.bot._connection, data={
            "id": str(GUILD_ID), "name": "The Harbour", "owner_id": "1", "emojis": [], "features": [], "roles": []}))
        self.http.get_member = AsyncMock(side_effect=lambda guild, number: _as_member(_who(number)))
        self.http.start_private_message = AsyncMock(side_effect=lambda number: {"id": str(number + 1), "type": 1, "recipients": [_who(number)]})
        self.http.send_message = AsyncMock(return_value=self.message("900000000000000001"))

    async def discord_sends(self, kind: int, data: dict, *, server=True, installed=True) -> list:
        """That interaction comes in, and he is done with it. What is on their screen."""
        for kept in (self.screen, self.requests):
            kept.clear()
        me = _who(SENDER_SNOWFLAKE, "alice")
        before = asyncio.all_tasks()
        self.bot._connection.parse_interaction_create({
            "id": "1", "application_id": "2", "type": kind, "token": "t", "version": 1,
            **({"member": _as_member(me), "guild_id": str(GUILD_ID)} if server else {"user": me}),
            "entitlements": [], "authorizing_integration_owners": {"0": str(GUILD_ID)} if installed else {"1": str(SENDER_SNOWFLAKE)},
            "context": 0, "app_permissions": "0", "attachment_size_limit": 1, "locale": "en-US", "channel_id": "444",
            "channel": {"id": "444", "type": 0, "name": "general", "position": 0, "guild_id": str(GUILD_ID)} if server else {"id": "444", "type": 1},
            "data": data})
        await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before)), 5)
        return self.screen

    async def press(self, person=None, member=True, **how):
        """The menu, on that person. The form it opens, or None."""
        person = person or _who(RECIPIENT_SNOWFLAKE)
        there = {key: value for key, value in _as_member(person).items() if key != "user"}
        await self.discord_sends(MENU, {
            "id": "5", "name": "Tell through Fritz", "type": 2, "target_id": person["id"],
            "resolved": {"users": {person["id"]: person}, **({"members": {person["id"]: there}} if member else {})}}, **how)
        return self.sent["data"] if self.sent["type"] == 9 else None

    async def send(self, words="running late", number=RECIPIENT_SNOWFLAKE, form=None, **how) -> list:
        """The form comes back with those words."""
        return await self.discord_sends(SUBMIT, {
            "custom_id": form["custom_id"] if form else f"fritz:tell:{number}",
            "components": [{"type": 10, "id": 1}, {"type": 18, "id": 2, "component": {
                "type": 4, "custom_id": form["components"][1]["component"]["custom_id"] if form else "words", "value": words}}]}, **how)

    def delivered(self, to=RECIPIENT_SNOWFLAKE) -> list[str]:
        return [call.kwargs["params"].payload["embeds"][0]["description"] for call in self.http.send_message.await_args_list
                if call.args[0] == to + 1]


class TestTheMenu(MenuCase):
    async def test_as_discord_has_it(self):
        menu = self.bot.tree.get_command("Tell through Fritz", type=discord.AppCommandType.user).to_dict(self.bot.tree)
        self.assertEqual((menu["type"], menu["contexts"], menu["integration_types"]), (2, [0], [0]), "where /tell is")
        self.assertLessEqual(len(menu["name"]), 32)
        await self.bot.remove_cog("FritzCommands")
        self.assertEqual(self.bot.tree.get_commands(type=discord.AppCommandType.user), [])

    async def test_its_form(self):
        form = await self.press(_who(RECIPIENT_SNOWFLAKE, "bob", global_name="**Bob** <@1>"))
        whom, words = form["components"]
        self.assertEqual((form["title"], form["custom_id"]), ("Tell through Fritz", f"fritz:tell:{RECIPIENT_SNOWFLAKE}"))
        self.assertEqual(whom["content"], "To **@bob · \\*\\*Bob\\*\\* <\u200b1>**, as a direct message from me.")
        self.assertLessEqual(len(words["label"]), 45)
        self.assertLessEqual(len(words["description"]), 100, "which Discord refuses, and the library doesn't say")
        self.assertEqual((words["component"]["required"], words["component"]["style"], words["component"]["max_length"]), (True, 2, 1000))
        self.assertEqual((self.requests, self.rows()), (["POST callback"], []), "and nothing is kept yet")
        [kept] = self.bot._connection._view_store._modals.values()
        self.assertEqual(kept.timeout, relay_router.FORM_TIMEOUT_SEC, "one closed unsent isn't kept for good")

    async def test_the_longest_name_and_message(self):
        with patch.object(fritz_utils, "RELAY_MAX_BODY_CHARS", 9000):
            form = await self.press(_who(RECIPIENT_SNOWFLAKE, "b" * 32, global_name="*" * 32))
        self.assertLessEqual(len(form["components"][0]["content"]), 4000)
        self.assertEqual(form["components"][1]["component"]["max_length"], 4000)

    async def test_what_is_plainly_in_the_way_is_said_before_they_write(self):
        for person, how, said in (
                (_who(SENDER_SNOWFLAKE, "alice"), {}, "You are already talking to yourself."),
                (_who(77, "helper", bot=True), {}, "Bots don't read their messages."),
                (_who(FRITZ, "fritz", bot=True), {}, "I am already here, and reading. Just say it to me directly."),
                (None, {"member": False}, bot_commands.NOT_A_MEMBER),
                (None, {"member": False, "server": False}, bot_commands._OUTSIDE_A_SERVER),
                (None, {"installed": False}, bot_commands._OUTSIDE_A_SERVER)):
            with self.subTest(said=said, how=how):
                self.assertIsNone(await self.press(person, **how))
                self.assertEqual(self.screen, [self.shown(said, alone=True)])
        with patch.dict(fritz_utils.IDENTITY_LINKS, {RECIPIENT: SENDER}):
            self.assertIsNone(await self.press())
            self.assertEqual(self.screen, [self.shown("You are already talking to yourself.", alone=True)], "their other account")
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            self.assertIsNone(await self.press())
            self.assertEqual(self.screen, [self.shown(OFF, alone=True)])
        self.assertEqual(self.rows(), [])

    async def test_a_block_is_not(self):
        """It would tell anybody who has refused them, for a press."""
        for block in ((RECIPIENT, SENDER), (RECIPIENT, relay_store.BLOCK_EVERYONE)):
            relay_store.block(*block)
            self.assertIsNotNone(await self.press())
            self.assertEqual((self.requests, self.screen, self.rows()), (["POST callback"], [], []))

    async def test_help_has_it_where_the_relay_is_on(self):
        for on in (True, False):
            with patch.object(fritz_utils, "RELAY_ENABLED", on):
                await self.cog.help_slash.callback(self.cog, self.interaction_of())
            *_, help_ = self.bot._connection._view_store._synced_message_views.values()
            self.assertEqual("**Apps → Tell through Fritz**" in "\n".join(help_.up.topics["Talking to me"].says), on)

    def interaction_of(self):
        return DiscordCase.interaction(self)


class TestTheFormComesBack(MenuCase):
    async def test_their_words_are_carried_as_tell_does(self):
        form = await self.press()
        [said] = await self.send("  running *late*\n", form=form)
        self.assertTrue(said["alone"])
        self.assertIn(f"<@{RECIPIENT_SNOWFLAKE}>", said["says"])
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"], "put off first, and answered once")
        self.assertEqual(self.delivered(), ["  running *late*\n"])
        [row] = self.rows()
        self.assertEqual((row["sender_id"], row["recipient_id"], row["status"], row["guild_id"]), (SENDER, RECIPIENT, "delivered", GUILD_ID))
        self.assertEqual([event["event"] for event in self.audit_events()], ["relay_sent"])

    async def test_after_he_was_started_anew(self):
        """discord.py keeps an open form in memory alone. And his commands are
        there some time after he is, but what they press comes at once."""
        self.assertFalse(self.bot._connection._view_store._modals)
        await self.send()
        self.assertEqual(self.delivered(), ["running late"])
        await self.bot.remove_cog("FritzCommands")
        await self.send("later still")
        self.assertEqual(self.delivered(), ["running late", "later still"])

    def test_it_is_listened_for_from_the_start(self):
        """Once, however often it is said."""
        for client in (main_discord.client, self.bot):
            bot_commands.install(client)
            self.assertEqual(client.extra_events["on_interaction"].count(bot_commands.on_interaction), 1)
        source = inspect.getsource(main_discord)
        self.assertRegex(source, r"(?m)^bot_commands\.install\(client\)$", "as it is made, and not in on_ready")

    async def test_whom_their_client_says_is_a_member_or_nobody(self):
        """The id in it comes back from them."""
        self.http.get_member.side_effect = discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Member")
        self.assertEqual(await self.send(number=31337), [self.shown(bot_commands.NOT_A_MEMBER, alone=True)])
        self.http.get_member.assert_awaited_once_with(GUILD_ID, 31337)
        self.http.send_message.assert_not_awaited()
        self.assertEqual(self.rows(), [])

    async def test_each_rule_of_tells_holds(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            await self.send(f"use {KEY}")
        self.assertIn(fritz_utils.PASTED_KEY_REPLY, self.screen[0]["says"])
        self.assertIn("Nothing was sent", self.screen[0]["says"])
        self.assertEqual(await self.send(" \n "), [self.shown("There is nothing there to carry. Nothing was sent.", alone=True)])
        self.assertEqual(await self.send(installed=False), [self.shown(bot_commands._OUTSIDE_A_SERVER, alone=True)])
        self.assertEqual(await self.send(server=False), [self.shown(bot_commands._OUTSIDE_A_SERVER, alone=True)])
        self.http.get_member.assert_not_awaited()
        self.assertEqual(await self.send(number=SENDER_SNOWFLAKE), [self.shown("You are already talking to yourself.", alone=True)])
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            self.assertEqual(await self.send(), [self.shown(OFF, alone=True)])
        self.assertEqual((self.delivered(), self.rows()), ([], []))

    async def test_a_block_reads_as_closed_dms(self):
        """And is as long in coming: each is counted from after the wait for
        who they are, which would show in one alone."""
        done, waited = [], []

        async def until(deadline):
            waited.append(deadline)
        self.http.get_member.side_effect = lambda guild, number: done.append("found") or _as_member(_who(number))
        with patch.object(bot_commands, "_refusal_deadline", side_effect=lambda: done.append("counted") or 42.0), \
                patch.object(bot_commands, "_sleep_until", side_effect=until):
            relay_store.block(RECIPIENT, SENDER)
            blocked = [dict(one) for one in await self.send()]
            relay_store.unblock(RECIPIENT, SENDER)
            self.http.send_message.side_effect = discord.Forbidden(MagicMock(status=403, reason="Forbidden"), "Cannot send")
            closed = await self.send()
        self.assertEqual(blocked, [self.shown(relay_store.REFUSED, alone=True)])
        self.assertEqual(closed, blocked)
        self.assertEqual((done, waited), (["found", "counted"] * 2, [42.0, 42.0]))
        self.assertEqual([row["status"] for row in self.rows()], ["refused"] * 2)

    async def test_he_cannot_ask_who_they_are(self):
        self.http.get_member.side_effect = discord.HTTPException(MagicMock(status=500, reason="no"), "down")
        with self.assertLogs("bot_adapters", "ERROR"):
            [said] = await self.send()
        self.assertTrue(said["alone"])
        self.assertIn("Nothing was sent", said["says"])
        self.assertEqual((self.delivered(), self.rows()), ([], []))

    async def test_no_other_form_is_taken_for_it(self):
        relay_router.install(self.bot)
        with patch.object(self.cog, "_tell", AsyncMock()) as told, patch.object(relay_router, "_submit_reply", AsyncMock()) as replied:
            for custom_id in ("fritz:tell:", "fritz:tell:bob", f"fritz:tell:{'1' * 21}", f"x fritz:tell:{RECIPIENT_SNOWFLAKE}",
                              f"fritz:tell:{RECIPIENT_SNOWFLAKE} x", ""):
                await self.discord_sends(SUBMIT, {"custom_id": custom_id, "components": [WORDS]})
                self.assertEqual(self.requests, [], custom_id)
            await self.discord_sends(3, {"custom_id": f"fritz:tell:{RECIPIENT_SNOWFLAKE}", "component_type": 2, "components": [WORDS]})
            self.assertEqual(self.requests, [])
            told.assert_not_awaited()
            await self.discord_sends(SUBMIT, {"custom_id": "fritz:relay:form:0a1b2c3d", "components": []})
            replied.assert_awaited_once()
            await self.send()
            told.assert_awaited_once()
            replied.assert_awaited_once()

    def test_the_words_are_named_in_one_place(self):
        """Both forms are read by the same reader."""
        self.assertEqual(relay_router.submitted_words({"components": [{"type": 18, "component": {
            "custom_id": relay_router.words_field("x").component.custom_id, "value": "here"}}]}), "here")
        self.assertEqual(relay_format.NOTHING_SENT, "Nothing was sent.")


if __name__ == "__main__":
    unittest.main()
