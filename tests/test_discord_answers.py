"""Tests for discord_answers.py (plan 23, D7): that his first words to a
command take the place of "is thinking…" (R19), that a command he names can be
pressed, and /help (R21). On discord.py itself, down to its requests."""
import asyncio
import collections
import json
import pathlib
import re
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import bot_commands
import discord_answers
import fritz_utils
import relay_router
import scheduler
from discord_answers import linked, meanwhile, say
from stand_ins import as_synced, with_his_commands

COMMAND, PRESS = 2, 3
_FRITZ = {"id": "9", "username": "fritz", "discriminator": "0", "avatar": None}
_FLAG_ALONE = discord.MessageFlags(ephemeral=True).value


def _within(components):
    """Those, and all that are in them."""
    for one in components:
        yield one
        yield from _within([*one.get("components", ()), *([one["accessory"]] if "accessory" in one else ())])


class DiscordCase(unittest.IsolatedAsyncioTestCase):
    """Discord's end of an interaction: `self.screen` has the messages it
    shows, and who for."""

    async def asyncSetUp(self):
        self.bot = await with_his_commands()
        self.bot._connection.user = discord.ClientUser(state=self.bot._connection, data=_FRITZ)
        self.cog = self.bot.get_cog("FritzCommands")
        self.screen, self.requests, self.refuses = [], [], []
        self.sent, self.carried, self.under = None, [], []
        self.pressed, self.original, self.on = None, None, {}       # messages, by number; `on`, by what is on it
        patcher = patch("discord.webhook.async_.AsyncWebhookAdapter.request", self.request)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(discord_answers.learn, [])

    async def request(self, route, session, *, payload=None, multipart=None, files=None, **_):
        sent = payload or json.loads(multipart[0]["value"])
        asked = f"{route.method} {route.url.rsplit('/', 1)[1].split('?')[0]}"
        self.requests.append(asked)
        self.sent, self.carried = sent, [file.fp.read() for file in files or []]
        self.under.append((sent.get("data") or sent).get("components"))
        refusal = self.refuses.pop(0) if self.refuses else None
        if refusal is not None:
            raise refusal
        named = [file.filename for file in files or []]
        if asked == "POST callback":
            data = sent.get("data") or {}
            self.original = "99" if sent["type"] in (4, 5) else self.pressed
            if sent["type"] in (4, 5):
                self.screen.append({"says": data.get("content"), "alone": bool(data.get("flags", 0) & _FLAG_ALONE),
                                    "files": named})
            return {"interaction": {"id": "1", "type": 2, "response_message_loading": sent["type"] == 5,
                                    "response_message_ephemeral": False, "response_message_id": self.original}}
        if asked.startswith("PATCH ") and "content" not in sent:
            pass            # what is under it alone
        elif asked == "PATCH @original":
            self.screen[0].update(says=sent["content"], files=named)
        elif asked == "POST t":
            self.screen.append({"says": sent.get("content"), "alone": bool(sent.get("flags", 0) & _FLAG_ALONE),
                                "files": named})
        else:
            raise AssertionError(asked)
        number = (str(100 + len(self.requests)) if asked == "POST t" else self.original if asked == "PATCH @original"
                  else asked.split()[1])
        for one in _within(sent.get("components") or ()):
            if "custom_id" in one:
                self.on[one["custom_id"]] = number
        return self.message(number, sent.get("content", ""))

    @staticmethod
    def message(number: str, says: str = "") -> dict:
        return {"id": number, "channel_id": "444", "content": says, "type": 0, "tts": False, "author": _FRITZ,
                "timestamp": "2026-12-23T12:00:00+00:00", "edited_timestamp": None, "mention_everyone": False,
                "mentions": [], "mention_roles": [], "attachments": [], "embeds": [], "components": [], "pinned": False}

    def interaction(self, kind=COMMAND, server=False, who="7", **pressed):
        user = {"id": who, "username": "sam", "discriminator": "0", "avatar": None}
        member = {"user": user, "nick": "Sam *[the](x)* <@123456789012345678>", "roles": [], "joined_at": None, "deaf": False,
                  "mute": False, "flags": 0, "permissions": "0"}
        return discord.Interaction(state=self.bot._connection, data={
            "id": "1", "application_id": "2", "type": kind, "token": "t", "version": 1,
            **({"member": member, "guild_id": "55"} if server else {"user": user}),
            "entitlements": [], "authorizing_integration_owners": {}, "context": 1, "app_permissions": "0",
            "attachment_size_limit": 1, "locale": "en-US", "channel": {"id": "444", "type": 1}, "channel_id": "444",
            **({"message": self.message(self.pressed)} if self.pressed else {}),
            "data": {"id": "3", "name": "gen", "type": 1} if kind == COMMAND else
            {"custom_id": "x", "component_type": 2, **pressed}})

    @staticmethod
    def shown(says, alone=False, files=()):
        return {"says": says, "alone": alone, "files": list(files)}


# As with the [image] extra, which few who run these have.
_paints = patch.object(bot_commands.image_guard, "lacking", lambda: None)


@_paints
class TestHisFirstWordsGoWhereHeWasThinking(DiscordCase):
    """R19."""

    async def test_put_off_for_all_to_see(self):
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        first = await say(interaction, "one", ephemeral=True)
        second = await say(interaction, "two", ephemeral=True)
        await say(interaction, "three", ephemeral=False)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original", "POST t", "POST t"])
        self.assertEqual(self.screen, [self.shown("one"), self.shown("two", alone=True), self.shown("three")],
                         "the first is everybody's, whatever it was meant to be")
        self.assertEqual((first.content, second.content), ("one", "two"))

    async def test_put_off_for_them_alone(self):
        interaction = self.interaction()
        await interaction.response.defer(ephemeral=True, thinking=True)
        await say(interaction, "one", ephemeral=True)
        self.assertEqual(self.screen, [self.shown("one", alone=True)])

    async def test_not_put_off(self):
        interaction = self.interaction()
        self.assertIsNone(await say(interaction, "one", ephemeral=True))
        await say(interaction, "two", ephemeral=True)
        self.assertEqual(self.requests, ["POST callback", "POST t"])
        self.assertEqual(self.screen, [self.shown("one", alone=True), self.shown("two", alone=True)])

    async def test_a_press_has_no_such_place(self):
        """Its message is the one the button is on: that isn't written over."""
        interaction = self.interaction(PRESS)
        await interaction.response.defer()
        await say(interaction, "one", ephemeral=True)
        self.assertEqual(self.requests, ["POST callback", "POST t"])
        self.assertEqual(self.screen, [self.shown("one", alone=True)])

    async def test_but_one_that_asked_for_time_has(self):
        interaction = self.interaction(PRESS)
        await interaction.response.defer(ephemeral=True, thinking=True)
        await say(interaction, "one", ephemeral=True)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])

    async def test_a_file_goes_with_it_at_every_stage(self):
        def file():
            return discord.File(__file__, "it.txt")
        put_off, at_once = self.interaction(), self.interaction()
        await put_off.response.defer(thinking=True)
        await say(put_off, "one", ephemeral=False, file=file())
        await say(put_off, "two", ephemeral=False, file=file())
        await say(at_once, "three", ephemeral=False, file=file())
        self.assertEqual([message["files"] for message in self.screen], [["it.txt"]] * 3)

    async def test_first_words_discord_wont_take_leave_the_place_for_the_failure(self):
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        self.refuses.append(discord.HTTPException(MagicMock(status=400, reason="no"), "too long"))
        with self.assertRaises(discord.HTTPException):
            await say(interaction, "one", ephemeral=False)
        await say(interaction, "two", ephemeral=True)
        self.assertEqual(self.screen, [self.shown("two")])

    async def test_deleted_while_he_worked(self):
        """By a moderator, say. Each answer went to the message that was gone,
        and so did the word that it had failed."""
        def gone():
            self.refuses.append(discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message"))
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        gone()
        sent = await say(interaction, "one", ephemeral=False)
        await say(interaction, "two", ephemeral=False)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original", "POST t", "POST t"])
        self.assertEqual(self.screen[1:], [self.shown("one"), self.shown("two")])
        self.assertEqual(sent.content, "one")

    async def test_a_picture_whose_place_was_deleted(self):
        def gone_as_it_is_made(prompt):
            self.refuses.append(discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message"))
            return __file__
        await self.gen(gone_as_it_is_made)
        self.assertEqual(self.screen[1:], [self.shown("Here is your file!", files=["test_discord_answers.py"])])
        self.assertEqual(self.carried, [pathlib.Path(__file__).read_bytes()], "from its beginning")

    async def test_each_that_only_looks_something_up(self):
        him = self.cog
        for command, given, found, answer in (
            (him.lore_slash, {"query": "teapots"}, "query_documents", "Two pieces."),
            (him.draw_slash, {"num_cards": 1}, "draw_cards", "The Fool."),
            (him.cards_remaining_slash, {}, "get_remaining_card_number", "Forty."),
            (him.reload_deck_slash, {}, "reload_deck", "Done."),
            (him.export_slash, {}, "_export_too_large", "It is too large."),
        ):
            self.screen, self.requests = [], []
            with self.subTest(found), patch.object(bot_commands, found, return_value=answer), \
                    patch.object(bot_commands, "_EXPORT_MAX_BYTES", 0), \
                    patch.object(fritz_utils, "DOCUMENTS_SHARED", True), \
                    patch.object(bot_commands.privacy, "export_user_data", return_value={}):
                await command.callback(him, self.interaction(), **given)
                self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
                self.assertEqual(self.screen, [self.shown(answer, alone=command is him.export_slash)])

    async def test_guild_wars_2s_answers_show_no_previews(self):
        """Which an edit can't be told: they go as a follow-up."""
        gw2 = self.bot.get_cog("GW2Commands")
        interaction = self.interaction()
        with patch.object(bot_commands, "_gw2_gate", return_value=(MagicMock(user_id="discord-7"), None)), \
                patch.object(bot_commands.gw2_tools, "note_asked"), \
                patch.object(bot_commands.gw2_tools, "wallet", return_value="see https://x.example"):
            await gw2.gw2_wallet.callback(gw2, interaction)
        self.assertEqual(self.requests, ["POST callback", "POST t"])
        self.assertIn("https://x.example", self.sent["content"])
        self.assertEqual(self.sent["flags"], discord.MessageFlags(ephemeral=True, suppress_embeds=True).value)

    async def gen(self, render):
        """/gen while another picture is made, and what is seen meanwhile."""
        interaction = self.interaction()
        await self.cog._image_semaphore.acquire()
        with patch("bot_commands._render_image", render), patch("bot_adapters.logger"):
            asked = asyncio.create_task(self.cog.gen_slash.callback(self.cog, interaction, prompt="a teapot"))
            async with asyncio.timeout(5):
                while len(self.requests) < 2:
                    await asyncio.sleep(0)
            waiting = [dict(message) for message in self.screen]
            self.cog._image_semaphore.release()
            await asked
        return waiting

    async def test_a_picture_takes_the_place_of_its_queue(self):
        """It stayed, "Queued", above the picture."""
        [waiting] = await self.gen(lambda prompt: __file__)
        self.assertIn("Queued", waiting["says"])
        self.assertEqual(self.screen, [self.shown("Here is your file!", files=["test_discord_answers.py"])])

    async def test_and_so_does_its_failure(self):
        await self.gen(MagicMock(side_effect=RuntimeError("out of memory")))
        [only] = self.screen
        self.assertIn("did not go to plan", only["says"])

    async def test_meanwhile_is_no_answer(self):
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        await meanwhile(interaction, "wait")
        await say(interaction, "one", ephemeral=False)
        self.assertEqual(self.screen, [self.shown("one")])


class TestWhatIsUnderAGuildWars2Answer(DiscordCase):
    """R30 and R31, pressed as Discord has it pressed."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.gw2 = self.bot.get_cog("GW2Commands")
        self.asked = []
        for target, name, value in (
                (bot_commands, "_gw2_gate", lambda _: (MagicMock(user_id="discord-7", rev=1), None)),
                (bot_commands.gw2_tools, "note_asked", MagicMock()),
                (bot_commands.gw2_tools, "known_characters", lambda *_: ("Ana", "Bo")),
                (bot_commands.gw2_tools, "account", self.account)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def account(self, user, config, what, character="", *, called, shared, to_show):
        self.asked.append((what, character))
        if shared:
            raise bot_commands.gw2_tools.PrivateAnswer("You have no character called 'Zed'. Yours are: Ana, Bo.")
        if not character:
            return "Every template."
        to_show.append(f"{character} wears a hat.")
        return f"{character} wears a hat.\nIts other templates."

    async def wallet(self, text="12 gold, 3 silver", server=True):
        with patch.object(bot_commands.gw2_tools, "wallet", return_value=text):
            await self.gw2.gw2_wallet.callback(self.gw2, self.interaction(server=server))

    def what_is_under(self) -> dict:
        """The one thing that is under what was sent or changed last."""
        [row] = self.under[-1]
        [one] = row["components"]
        return one

    async def press(self, one, *values, who="7", server=True, times=1):
        self.pressed = self.on[one["custom_id"]]
        before = asyncio.all_tasks()
        for _ in range(times):
            interaction = self.interaction(PRESS, server=server, who=who, custom_id=one["custom_id"],
                                           component_type=one["type"], values=list(values))
            self.bot._connection._view_store.dispatch_view(one["type"], one["custom_id"], interaction)
        await asyncio.gather(*(asyncio.all_tasks() - before))

    async def test_show_everyone(self):
        discord_answers.learn(as_synced(self.bot))
        await self.wallet("12 gold, *3* silver")
        button = self.what_is_under()
        self.assertEqual((button["label"], button["type"]), ("Show everyone", 2))
        await self.press(button)
        self.assertEqual(self.requests[2:], ["POST callback", "POST t"])
        self.assertEqual(self.under[2], [], "the button goes as it is pressed")
        shown = self.screen[-1]
        self.assertIs(shown["alone"], False)
        head, said = shown["says"].split("\n")
        self.assertRegex(head, r"^\*\*Sam \\\*\\\[the\]\(x\)\\\* <\u200b@\u200b123456789012345678>\*\* shows this, from "
                               r"</gw2 wallet:\d+>:$")
        self.assertEqual(said, "12 gold, \\*3\\* silver")
        self.assertEqual(self.sent["flags"], discord.MessageFlags(suppress_embeds=True).value)
        self.assertEqual(self.sent["allowed_mentions"], {"parse": []})
        self.assertIsNone(self.under[-1], "and there is none under what was shown")
        await self.press(button)
        self.assertEqual(len(self.requests), 4, "once")

    async def test_pressed_twice_at_once(self):
        """Both were on their way before he saw the first."""
        await self.wallet()
        await self.press(self.what_is_under(), times=2)
        self.assertEqual(sorted(self.requests[2:]), ["POST callback", "POST callback", "POST t"])
        self.assertEqual([seen["alone"] for seen in self.screen[1:]], [True, False], "shown once")

    async def test_a_press_discord_had_given_up_on(self):
        """What was pressed is taken away: the press stops it, or puts its end
        off to when the message can't be changed."""
        async def equip():
            await self.gw2.gw2_equip.callback(self.gw2, self.interaction(server=True))
        for answer, picked in ((self.wallet, ()), (equip, ("Bo",))):
            with self.subTest(picked=picked):
                await answer()
                one, seen, shown = self.what_is_under(), len(self.requests), list(self.screen)
                on = self.on[one["custom_id"]]
                self.refuses.append(discord.NotFound(MagicMock(status=404, reason="no"), "no"))
                with self.assertLogs("bot_commands", "WARNING"):
                    await self.press(one, *picked)
                self.assertEqual((self.requests[seen:], self.under[-1]), (["POST callback", f"PATCH {on}"], []))
                await self.press(one, *picked)
                self.assertEqual((len(self.requests), self.screen), (seen + 2, shown), "and nothing was said")
        self.assertEqual(self.asked, [("equipment", "")])

    async def test_their_characters_never_in_the_channel(self):
        """What follows a defer for all to see is for all to see until
        something was sent, whatever it asks for."""
        self.refuses += [None, discord.HTTPException(MagicMock(status=500, reason="no"), "no")]
        with self.assertLogs("bot_commands", "WARNING"):
            await self.gw2.gw2_equip.callback(self.gw2, self.interaction(server=True), character="Zed", share=True)
        self.assertEqual(self.requests, ["POST callback", "POST t", "POST t"])
        self.assertEqual((self.screen[-1], self.under[-1]), (self.shown(bot_commands._GW2_FAILED), None))
        self.assertNotIn("Ana", str(self.screen) + str(self.under[2:]))

    async def test_only_by_whose_it_is(self):
        await self.wallet()
        await self.press(self.what_is_under(), who="8")
        self.assertEqual(self.requests[2:], ["POST callback"])
        self.assertEqual((self.screen[-1]["alone"], "12 gold" in self.screen[-1]["says"]), (True, False))

    async def test_what_discord_wouldnt_take(self):
        await self.wallet()
        self.refuses += [None, discord.HTTPException(MagicMock(status=403, reason="no"), "no")]
        with self.assertLogs("bot_commands", "WARNING"):
            await self.press(self.what_is_under())
        self.assertEqual(self.requests[2:], ["POST callback", "POST t", "POST t"])
        self.assertEqual(self.screen[-1], self.shown(bot_commands._GW2_NOT_SHOWN, alone=True))

    async def test_its_time_is_up(self):
        await self.wallet()
        [under] = self.bot._connection._view_store._synced_message_views.values()
        await under.on_timeout()
        self.assertEqual((self.requests[-1], self.under[-1]), ("PATCH 102", []))

    async def test_one_of_their_characters(self):
        await self.gw2.gw2_equip.callback(self.gw2, self.interaction(server=True))
        menu = self.what_is_under()
        self.assertEqual(([o["value"] for o in menu["options"]], menu["type"]), (["Ana", "Bo"], 3))
        for name in ("Bo", "Ana"):
            seen = len(self.requests)
            await self.press(menu, name)
            self.assertEqual(self.requests[seen:], ["POST callback", "POST t", "PATCH @original"])
            [[row], [under], [again]] = self.under[seen:]
            [busy], [menu] = row["components"], again["components"]
            self.assertEqual((busy["disabled"], busy["placeholder"]), (True, f"Looking at {name}\u2026"))
            self.assertEqual((menu["disabled"], menu["placeholder"]), (False, "What one of them wears"))
            self.assertEqual(self.screen[-1], self.shown(f"{name} wears a hat.\nIts other templates.", alone=True))
            self.assertEqual(under["components"][0]["label"], "Show everyone")
        self.assertEqual(self.asked, [("equipment", ""), ("equipment", "Bo"), ("equipment", "Ana")])
        await self.press(under["components"][0])
        self.assertTrue(self.screen[-1]["says"].endswith("from `/gw2 equip`:\nAna wears a hat."), self.screen[-1])

    async def test_in_a_private_message(self):
        await self.gw2.gw2_equip.callback(self.gw2, self.interaction())
        await self.press(self.what_is_under(), "Bo", server=False)
        self.assertEqual(self.requests[2:], ["POST callback", "POST t", "PATCH @original"])
        self.assertIsNone(self.under[-2], "nobody else to show it to")

    async def test_picked_while_another_runs(self):
        await self.gw2.gw2_equip.callback(self.gw2, self.interaction(server=True))
        menu = self.what_is_under()
        self.gw2._gw2_running.add("discord-7")
        await self.press(menu, "Bo")
        self.assertEqual(self.screen[-1], self.shown(bot_commands._GW2_ONE_AT_A_TIME, alone=True))
        self.assertEqual(self.requests[2:], ["POST callback", "POST t", "PATCH @original"],
                         "by the newer press's time, for the menu lasts from then")
        self.assertIs(self.what_is_under()["disabled"], False)
        self.gw2._gw2_running.clear()
        await self.press(menu, "Bo")
        self.assertIn("Bo wears a hat.", self.screen[-1]["says"])

    async def test_the_menus_time_is_up_after_a_pick(self):
        """By the pick's own fifteen minutes: the command's can be over."""
        await self.gw2.gw2_equip.callback(self.gw2, self.interaction())
        [under] = self.bot._connection._view_store._synced_message_views.values()
        await self.press(self.what_is_under(), "Bo", server=False)
        await under.on_timeout()
        self.assertEqual((self.requests[-1], self.under[-1]), ("PATCH @original", []))


class TestACommandHeNamesCanBePressed(DiscordCase):
    """R21."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.synced = as_synced(self.bot)
        self.number = {command.name: command.id for command in self.synced}

    def test_every_one_that_can_be_run_and_no_other(self):
        discord_answers.learn(self.synced)
        every = {one.qualified_name for command in self.bot.tree.get_commands(type=discord.AppCommandType.chat_input)
                 for one in bot_commands._runs(command)}
        self.assertEqual(set(discord_answers._mentions), every)
        self.assertGreater(len(every), 40)
        for name in ("voice", "relay block-everyone", "gw2 goal set"):
            self.assertIn(name, every)
            self.assertEqual(linked(f"/{name}"), f"</{name}:{self.number[name.split()[0]]}>")

    def test_as_it_is_written(self):
        discord_answers.learn(self.synced)
        relay, forget = self.number["relay"], self.number["forget"]
        for written, said in (
            ("`/forget all` clears those", f"</forget all:{forget}> clears those"),
            ("(/forget all on Discord).", f"(</forget all:{forget}> on Discord)."),
            ("/relay block \u00b7 /relay block-everyone", f"</relay block:{relay}> \u00b7 </relay block-everyone:{relay}>"),
            ("use /relay block.", f"use </relay block:{relay}>."),
            # Not one, or not the whole of one, or it is said with more.
            ("trim with `/forget`", None), ("/relay block-them", None), ("/relay blocks", None), ("/nothing", None),
            ("`/gw2 find Mystic Coin`", None), ("in either/voice", None), ("https://x.example/voice", None),
            (f"</forget all:{forget}>", None),
        ):
            with self.subTest(written):
                self.assertEqual(linked(written), said or written)

    def test_before_it_is_known_it_is_as_written(self):
        for known in (None, []):
            if known is not None:
                discord_answers.learn(known)
            self.assertEqual(linked("`/forget all` / /voice"), "`/forget all` / /voice")

    def test_what_discord_no_longer_has(self):
        """With GW2_ENABLED off he starts without /gw2."""
        discord_answers.learn(self.synced)
        discord_answers.learn([command for command in self.synced if command.name != "gw2"])
        self.assertEqual(linked("/gw2 register"), "/gw2 register")
        self.assertIn("</voice:", linked("/voice"))

    def test_none_he_points_at_is_missing(self):
        """A command renamed, and not here, would be told of all the same."""
        discord_answers.learn(self.synced)
        with patch.object(fritz_utils, "GW2_ENABLED", True):
            pointers = [bot_commands._RELAY_HELP, bot_commands._GW2_REGISTER, fritz_utils.with_gw2_pointer(""),
                        bot_commands._BLOCKS_KEPT,
                        relay_router.BLOCK_FAILED, relay_router.UNHANDLED, relay_router.BLOCK_GONE,
                        *(bot_commands._export_trim(section) for section in ("memories", "schedules", "relays"))]
        for words in pointers:
            with self.subTest(words):
                self.assertIn("</", linked(words))
                self.assertIsNone(re.search(r"(?<!<)/\w", linked(words)))

    async def test_where_he_says_it(self):
        discord_answers.learn(self.synced)
        interaction = self.interaction()
        with patch("bot_commands.workspace_store.get", return_value=None):
            await self.cog.workspace_status.callback(self.cog, interaction)
        self.assertIn(f"Run </workspace enable:{self.number['workspace']}> to", self.screen[0]["says"])

    async def test_what_forgetting_everything_leaves(self):
        """The one command that text is there to name."""
        discord_answers.learn(self.synced)
        pressable = f"use **</relay forget-blocks:{self.number['relay']}>**"
        await self.bot.tree.get_command("forget").get_command("all").callback(self.cog, self.interaction())
        self.assertIn(pressable, self.screen[0]["says"])
        self.assertLessEqual(len(self.screen[0]["says"]), 2000)
        self.assertIn(pressable, bot_commands._forget_all_report(collections.defaultdict(int)))

    async def test_what_somebody_typed_is_said_back_as_it_is(self):
        discord_answers.learn(self.synced)
        manager = self.cog.schedule_manager = MagicMock()
        for refusal, said in (
            (scheduler.TooManySchedules("Remove one with /schedule remove."),
             f"Remove one with </schedule remove:{self.number['schedule']}>."),
            (ValueError("Invalid schedule '/draw 5'."), "Invalid schedule '/draw 5'."),
        ):
            manager.add_schedule.side_effect = refusal
            await self.cog.schedule_add.callback(self.cog, self.interaction(), every="1h", prompt="cards")
            self.assertEqual(self.screen[-1]["says"], f"\u274c {said}")

    async def test_a_key_pasted_into_a_reply(self):
        discord_answers.learn(self.synced)
        tell = AsyncMock()
        key = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
        with patch.object(fritz_utils, "GW2_ENABLED", True):
            self.assertTrue(await relay_router._refused_key(key, tell))
        self.assertIn(f"</gw2 register:{self.number['gw2']}>", tell.await_args.args[0])


class TestHelp(DiscordCase):
    """/help has a line for each of his commands, made from them."""

    async def help(self, *, admin=False, dm=False, key=False) -> discord.Embed:
        interaction = MagicMock()
        interaction.user.id, interaction.user.name = 7, "sam"
        interaction.guild_id = None if dm else 5
        interaction.response.send_message = AsyncMock()
        with patch.object(fritz_utils, "ROOT_USER", "discord-7" if admin else "discord-8"), \
                patch.object(bot_commands, "_gw2_registered", AsyncMock(return_value=key)):
            await self.cog.help_slash.callback(self.cog, interaction)
        self.assertIs(interaction.response.send_message.await_args.kwargs["ephemeral"], True)
        return interaction.response.send_message.await_args.kwargs["embed"]

    def names(self, embed) -> list[str]:
        return re.findall(r"[`<]/([^`:]+)", "\n".join(field.value for field in embed.fields))

    def his(self) -> set[str]:
        return {one.qualified_name for command in self.bot.tree.get_commands(type=discord.AppCommandType.chat_input)
                for one in bot_commands._runs(command)}

    @_paints
    async def test_none_is_missing(self):
        """It named /workspace <path>, which was gone, and not /tell, /relay,
        /forget or /export."""
        names = self.names(await self.help(admin=True, key=True))
        self.assertEqual(set(names), self.his() - {"help"})
        names.remove("gw2 legendary")            # in the goal's line as well
        names.remove("ask")                      # and in how to talk to him
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[:5], ["ask", "voice", "gen", "lore", "schedule add"])

    async def test_a_new_one_is_there_by_itself(self):
        @discord.app_commands.command(name="sing", description="Hear him sing")
        async def sing(interaction):
            pass

        @discord.app_commands.command(name="dungeons", description="d")
        async def dungeons(interaction):
            pass
        self.bot.tree.add_command(sing)
        self.bot.tree.get_command("gw2").add_command(dungeons)
        embed = await self.help(key=True)
        self.assertIn("\u2022 `/sing` \u2014 Hear him sing", "\n".join(f.value for f in embed.fields))
        [line] = [line for f in embed.fields for line in f.value.split("\n") if "/gw2 dungeons" in line]
        self.assertIn(bot_commands._GW2_HELP_DATA, line)

    async def test_an_admins_commands_are_told_to_admins(self):
        self.assertEqual(set(self.names(await self.help(admin=True))) - set(self.names(await self.help())),
                         {"schedule list_all", "workspace set", "lore"}, "the documents are the owner's")

    async def test_the_documents_are_told_of_to_whom_they_are_for(self):
        for shared in (False, True):
            with patch.object(fritz_utils, "DOCUMENTS_SHARED", shared):
                said = await self.help()
            self.assertEqual("lore" in self.names(said), shared)
            self.assertEqual("documents" in "".join(f.value for f in said.fields), shared)
            self.assertNotIn("input/", "".join(f.value for f in said.fields))

    async def test_guild_wars_2_to_those_with_a_key(self):
        """The owner's decision (plan 15): nobody else hears of it."""
        without, with_one = await self.help(), await self.help(key=True)
        self.assertNotIn("uild", "".join(f.name + f.value for f in without.fields))
        self.assertIn("Guild Wars 2", [f.name for f in with_one.fields])
        self.bot.tree.remove_command("gw2")
        self.assertEqual(await self.help(key=True), without)

    async def test_tell_is_not_offered_while_it_is_off(self):
        with patch.object(fritz_utils, "RELAY_ENABLED", True):
            self.assertIn("tell message", self.names(await self.help()))
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            names = self.names(await self.help())
        self.assertNotIn("tell message", names)
        self.assertIn("relay block", names)

    async def test_what_a_private_message_has_not(self):
        def marked(embed):
            return [line for f in embed.fields for line in f.value.split("\n") if "(not in a private message)" in line]
        with patch.object(fritz_utils, "RELAY_ENABLED", True):
            self.assertEqual([re.search("/([a-z]+)", line)[1] for line in marked(await self.help(dm=True))],
                             ["tell", "join", "leave"])
            self.assertEqual(marked(await self.help()), [])

    async def test_it_fits_with_every_command_one_that_can_be_pressed(self):
        discord_answers.learn(as_synced(self.bot))
        for key in (False, True):
            embed = await self.help(admin=True, dm=True, key=key)
            self.assertNotIn("`/", "".join(field.value for field in embed.fields))
            self.assertLessEqual(len(embed), 6000)
            self.assertLessEqual(len(embed.fields), 25)
            for field in embed.fields:
                self.assertTrue(0 < len(field.value) <= 1024, (field.name, len(field.value)))
                self.assertEqual(field.value, field.value.strip("\n"))


if __name__ == "__main__":
    unittest.main()
