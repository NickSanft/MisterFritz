"""/gw2's data commands: plans/15-guild-wars-2.md, G7.

A store of each test's own, ArenaNet behind httpx.MockTransport, and an item
index written into fritz.db (test_gw2_item_tools.ItemToolsCase). Each command
is called as Discord would, through its callback, on a fake interaction.
"""
import asyncio
import logging
import re
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import httpx

import bot_commands
import fritz_utils
import front_desk
import gw2_client
import gw2_store
import gw2_tools

from test_bot_commands import FAKE_IDENTITY, _CHAIN, _fake_interaction  # noqa: E402
from test_gw2_item_tools import ItemToolsCase, _price  # noqa: E402
import test_gw2_tools  # noqa: E402  (its run of refusals; a class imported would run twice)
from test_gw2_achievement_tools import PROGRESS, index  # noqa: E402
from test_gw2_tools import _character, _ok, _refused  # noqa: E402

_ALL = ("account", "builds", "characters", "inventories", "progression", "unlocks", "wallet")
# Each data command, the arguments it is called with here, and what it runs:
# (the gw2_tools function, its arguments after user_id and config).
_COMMANDS = {
    "account": ({}, ("account", ("summary",), {})),
    "characters": ({}, ("account", ("characters", ""), {"shared": False, "to_show": []})),
    "equip": ({"character": "Ana"}, ("account", ("equipment", "Ana"), {"shared": False, "to_show": []})),
    "masteries": ({}, ("account", ("progress",), {})),
    "vault": ({}, ("account", ("vault",), {})),
    "today": ({}, ("account", ("today",), {})),                                                 # plans/21, A3
    "unlocks": ({"kind": None}, ("account", ("unlocks",), {"kind": None})),
    "wallet": ({"currency": None}, ("wallet", ("",), {})),
    "find": ({"item": "mystic coin"}, ("find_item", ("mystic coin",), {})),
    "price": ({"item": "mystic coin"}, ("prices", ("mystic coin",), {})),
    "exchange": ({"gold": 100, "gems": None}, ("prices", ("", 100, 0), {})),
    "legendary": ({"item": "twilight", "weight": None}, ("legendary", ("twilight", None), {})),  # plans/16
    "achievements": ({"name": None, "category": None, "nearest": False},                       # plans/21
                     ("achievements", ("", "", False), {})),
}


class CommandsCase(ItemToolsCase, unittest.IsolatedAsyncioTestCase):
    """The index, a key for the fake interaction's user with every
    permission, and no character names kept."""

    def setUp(self):
        super().setUp()
        for target, name, value in ((gw2_tools, "_KNOWN", {}), (gw2_tools, "_ASKED", {})):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cog = bot_commands.GW2Commands(MagicMock())

    def key(self, user=FAKE_IDENTITY, permissions=_ALL, **account):
        self.save(typed=user, permissions=permissions, **account)

    async def run_command(self, which, share=False, interaction=None, **args):
        interaction = interaction or _fake_interaction("someone")
        command = getattr(self.cog, f"gw2_{which}")
        await command.callback(self.cog, interaction, **{**_COMMANDS[which][0], **args}, share=share)
        return interaction

    @staticmethod
    def said(interaction) -> list[str]:
        return [c.args[0] for told in (interaction.response.send_message, interaction.said)
                for c in told.await_args_list]

    @staticmethod
    def flags(interaction) -> list[bool]:
        return [c.kwargs.get("ephemeral") for told in (interaction.response.send_message, interaction.said)
                for c in told.await_args_list]


class TestTheGroup(CommandsCase):

    async def test_every_command_fits_discord(self):
        group = self.cog.gw2
        # tradingpost: its own tests (test_gw2_trading_post), as it is never shared.
        self.assertEqual({c.name for c in group.commands},
                         {"register", "status", "forget", "goal", "tradingpost", *_COMMANDS})
        self.assertEqual({c.name for c in self.cog.goal.commands}, {"set", "clear"})
        self.assertIs(self.cog.goal.parent, group)
        self.assertLessEqual(len(group.commands), 25)
        self.assertLessEqual(len(self.cog.goal.description), 100)
        for command in [*group.commands, *self.cog.goal.commands]:
            if isinstance(command, discord.app_commands.Group):
                continue
            with self.subTest(command=command.name):
                self.assertLessEqual(len(command.description), 100)
                for parameter in command.parameters:
                    self.assertLessEqual(len(parameter.description), 100)
                    self.assertLessEqual(len(parameter.name), 32)
                if command.name in _COMMANDS:
                    share = {p.name: p for p in command.parameters}["share"]
                    self.assertEqual((share.type, share.required, share.default),
                                     (discord.AppCommandOptionType.boolean, False, False))

    async def test_its_options(self):
        options = {c.name: {p.name: p for p in c.parameters}
                   for c in [*self.cog.gw2.commands, *self.cog.goal.commands]
                   if not isinstance(c, discord.app_commands.Group)}
        self.assertEqual([c.value for c in options["unlocks"]["kind"].choices], list(gw2_tools.UNLOCKS))
        self.assertEqual([c.name for c in options["unlocks"]["kind"].choices][:3], ["Dyes", "Skins", "Miniatures"])
        self.assertFalse(options["unlocks"]["kind"].required)
        for amount in ("gold", "gems"):
            self.assertEqual((options["exchange"][amount].min_value, options["exchange"][amount].max_value),
                             (1, gw2_tools.EXCHANGE_MAX))
            self.assertFalse(options["exchange"][amount].required)
        for name, longest, required in (("find", 100, True), ("price", 100, True), ("legendary", 100, False),
                                        ("set", 100, True), ("equip", 40, False)):
            parameter = options[name]["item" if name != "equip" else "character"]
            # A string's lengths are kept as its min_value and max_value.
            self.assertEqual((parameter.required, parameter.min_value, parameter.max_value), (required, 1, longest))
        self.assertTrue(options["equip"]["character"].autocomplete)
        for name in ("legendary", "set"):
            self.assertTrue(options[name]["item"].autocomplete)
            self.assertEqual([(c.name, c.value) for c in options[name]["weight"].choices],
                             [("Light", "light"), ("Medium", "medium"), ("Heavy", "heavy")])
            self.assertFalse(options[name]["weight"].required)
        self.assertEqual((set(options["set"]), set(options["clear"])), ({"item", "weight"}, set()))
        self.assertEqual((options["wallet"]["currency"].required, options["wallet"]["currency"].max_value),
                         (False, 200))

    def test_help_names_every_command_within_a_field(self):
        lines = front_desk.gw2_lines(self.cog.gw2)
        self.assertLessEqual(len("\n".join(lines)), 1024)
        self.assertIn("unless you `share`", lines[0])
        for name in _COMMANDS:
            self.assertIn(f"`/gw2 {name}`", lines[0])
        for name in ("status", "register", "forget", "goal set", "goal clear"):
            self.assertNotIn(f"`/gw2 {name}`", lines[0])
            self.assertIn(f"`/gw2 {name}`", "\n".join(lines[1:]))


class TestWithoutAKey(CommandsCase):

    async def test_register_first_and_nothing_asked(self):
        for name in _COMMANDS:
            with self.subTest(command=name):
                interaction = await self.run_command(name, share=True)
                # Refused before the defer: to the person alone, shared or not.
                interaction.response.defer.assert_not_awaited()
                self.assertEqual(self.said(interaction), ["Register your key first with /gw2 register."])
                self.assertEqual(self.flags(interaction), [True])
        self.assertEqual(self.requests, [])

    async def test_a_key_it_cannot_use(self):
        self.key()
        with patch.object(gw2_store.secret_box, "current_id", return_value="another"):
            interaction = await self.run_command("wallet")
        self.assertEqual(self.said(interaction), ["I can no longer use your key. Register it again, or a new one, "
                                                  "with /gw2 register."])
        self.assertEqual(self.requests, [])


class TestBeforeAnythingRuns(CommandsCase):

    async def test_a_key_typed_into_a_box_is_refused_and_never_said_back(self):
        self.key()
        key = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
        for name, box in (("equip", "character"), ("wallet", "currency"), ("find", "item"), ("price", "item"),
                          ("legendary", "item"), ("achievements", "name"), ("achievements", "category")):
            with self.subTest(command=name, box=box):
                interaction = await self.run_command(name, share=True, **{box: f"mine is {key}"})
                interaction.response.defer.assert_not_awaited()
                said = self.said(interaction)
                self.assertEqual(said, [fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY)])
                self.assertEqual(self.flags(interaction), [True])
        self.assertEqual(self.requests, [])

    async def test_one_at_a_time_for_each_person(self):
        self.key()
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow(*args, **kwargs):
            started.set()
            release.wait(10)
            return "Done."

        with patch.object(gw2_tools, "wallet", slow):
            first = asyncio.ensure_future(self.run_command("wallet"))
            while not started.is_set():
                await asyncio.sleep(0.01)
            second = await self.run_command("wallet")
            self.assertEqual(self.said(second), [bot_commands._GW2_ONE_AT_A_TIME])
            second.response.defer.assert_not_awaited()
            release.set()
            done = await first
        self.assertEqual(self.said(done), ["Done."])
        self.assertEqual(self.cog._gw2_running, set())

    async def test_shared_a_name_it_cannot_find_goes_to_the_person_alone(self):
        self.key()
        with patch.object(gw2_tools, "account",
                          side_effect=gw2_tools.PrivateAnswer("You have no character called 'Zed'. Yours are: Ana.")):
            interaction = await self.run_command("equip", share=True, character="Zed")
        interaction.response.defer.assert_awaited_once_with(ephemeral=False, thinking=True)
        self.assertEqual(self.said(interaction), [bot_commands._GW2_ANSWERED_ALONE,
                                                  "You have no character called 'Zed'. Yours are: Ana."])
        self.assertEqual(self.flags(interaction), [False, True])
        with patch.object(gw2_tools, "account", side_effect=gw2_tools.PrivateAnswer("Yours are: Ana.")):
            interaction = await self.run_command("equip", character="Zed")
        self.assertEqual(self.said(interaction), ["Yours are: Ana."], "alone already")

    async def test_equip_with_no_name_is_every_character_and_never_the_channel_s(self):
        self.key()
        with patch.object(gw2_tools, "account", return_value="Every template.") as run:
            alone = await self.run_command("equip", character=None)
        self.assertEqual(self.said(alone), ["Every template."])
        self.assertEqual((run.call_args.args[2:], run.call_args.kwargs),
                         (("equipment", ""), {"called": "/gw2 equip", "shared": False, "to_show": []}))
        interaction = await self.run_command("equip", share=True, character=None)   # the real one: it says no name to share
        self.assertEqual(self.said(interaction)[0], bot_commands._GW2_ANSWERED_ALONE)
        self.assertEqual(self.flags(interaction), [False, True])
        self.assertEqual(self.cog._gw2_running, set())


def _on_the_card(view) -> list[str]:
    return [one.content for one in view.walk_children() if isinstance(one, discord.ui.TextDisplay)]


class TestWhatEachRuns(CommandsCase):

    async def test_each_runs_its_tool_s_summary_for_the_resolved_caller(self):
        """The same summary the model is given, for the id a turn would use."""
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.key(user=FAKE_IDENTITY)                     # kept for discord-9
            for name, (_, (function, args, kwargs)) in _COMMANDS.items():
                calls = []

                def fake(*given, called, ledger=None, **more):
                    calls.append((given, more, called))
                    return f"{called} said"
                with self.subTest(command=name), patch.object(gw2_tools, function, fake):
                    interaction = await self.run_command(name)
                    self.assertEqual(calls, [(("discord-9", None, *args), kwargs, f"/gw2 {name}")])
                    self.assertEqual(self.said(interaction), [f"/gw2 {name} said"])

    async def test_one_character(self):
        """/gw2 characters with a name: that one, with its Super Adventure
        Box (plans/21, A4); a key typed there is refused like any other."""
        self.key()
        calls = []

        def fake(*given, called, **more):
            calls.append(given[2:])
            return "said"
        with patch.object(gw2_tools, "account", fake):
            await self.run_command("characters", character="Zojja")
        self.assertEqual(calls, [("characters", "Zojja")])
        self.assertIs(self.cog.gw2_characters._params["character"].required, False)
        self.assertIsNotNone(self.cog.gw2_characters._params["character"].autocomplete)

    async def test_the_legendary_s_weight(self):
        self.key()
        calls = []

        def fake(*given, called, **more):
            calls.append(given[2:])
            return "said"
        with patch.object(gw2_tools, "legendary", fake):
            await self.run_command("legendary", item="perfected envoy",
                                   weight=discord.app_commands.Choice(name="Heavy", value="heavy"))
        self.assertEqual(calls, [("perfected envoy", "heavy")])
        calls.clear()
        with patch.object(gw2_tools, "legendary", fake):
            await self.run_command("legendary", item=None)
        self.assertEqual(calls, [(None, None)])

    async def test_the_unlocks_kind_and_the_exchange_s_gems(self):
        self.key()
        calls = []

        def fake(*given, called, ledger=None, **more):
            calls.append((given[2:], more))
            return "said"
        with patch.object(gw2_tools, "account", fake):
            await self.run_command("unlocks", kind=discord.app_commands.Choice(name="Skins", value="skins"))
        with patch.object(gw2_tools, "prices", fake):
            await self.run_command("exchange", gold=None, gems=400)
            await self.run_command("exchange", gold=5, gems=400)
        with patch.object(gw2_tools, "wallet", fake):
            await self.run_command("wallet", currency="karma")
        self.assertEqual(calls, [(("unlocks",), {"kind": "skins"}), (("", 0, 400), {}), (("", 5, 400), {}),
                                 (("karma",), {})])

    async def test_an_exchange_of_nothing_asks_for_an_amount(self):
        self.key()
        interaction = await self.run_command("exchange", gold=None, gems=None)
        self.assertEqual(self.said(interaction), ["Give an amount of gold, or of gems, to exchange."])
        self.assertEqual(self.requests, [])

    async def test_the_wallet_end_to_end(self):
        self.key()
        interaction = await self.run_command("wallet")
        [sent] = interaction.said.await_args_list
        self.assertEqual((sent.args, sent.kwargs["ephemeral"], sent.kwargs["allowed_mentions"].everyone), ((None,), True, False))
        self.assertEqual(_on_the_card(sent.kwargs["view"]), ["## ⚖️ Wallet", "**123 gold, 45 silver, 67 copper** Coin",
                                                             "**50,000** Karma\n**12** Gem\n**7** Volatile Magic"])
        self.assertEqual([one.label for one in sent.kwargs["view"].walk_children() if isinstance(one, discord.ui.Button)],
                         ["Show everyone"])
        shared = await self.run_command("wallet", share=True)
        self.assertEqual((self.flags(shared), len(list(shared.said.await_args.kwargs["view"].walk_children()))), ([False], 5))

    async def test_its_words_where_the_card_can_t_be_made(self):
        self.key()
        with patch.object(bot_commands.discord_ledgers, "card", side_effect=OSError("no font")), \
                self.assertLogs("bot_commands", "WARNING") as logs:
            [said] = self.said(await self.run_command("wallet"))
        self.assertTrue(said.startswith("Your wallet, in the game's order:\nCoin: 123 gold, 45 silver, 67 copper"), said)
        self.assertEqual([r.getMessage() for r in logs.records], ["could not make a /gw2 card, so its words go up: OSError"])

    async def test_a_card_that_can_t_be_sent_is_logged_not_raised(self):
        self.key()
        interaction = _fake_interaction("someone")
        interaction.said.side_effect = discord.HTTPException(MagicMock(status=500), "no")
        with self.assertLogs("bot_commands", "WARNING") as logs:
            await self.run_command("wallet", interaction=interaction)
        self.assertEqual([r.getMessage() for r in logs.records], ["could not deliver a /gw2 card: HTTPException"])
        self.assertEqual(self.cog._gw2_running, set())

    async def test_the_log_names_the_command_and_nothing_of_the_account(self):
        self.key()
        self.answer("/v2/characters", _ok([_character("Ana Ward", 1)]))
        self.answer("/v2/commerce/prices", _ok([_price(1)]))
        with self.assertLogs(level="DEBUG") as logs:     # every logger
            answers = [[text or "\n".join(_on_the_card(call.kwargs["view"])) for call in ran.said.await_args_list
                        for text in call.args] for ran in [await self.run_command(name)
                                                           for name in ("characters", "wallet", "price")]]
        said = [r.getMessage() for r in logs.records]
        for name in ("characters", "wallet", "price"):
            self.assertTrue([line for line in said if line.startswith(f"gw2: /gw2 {name} ran in")], said)
        private = ("Ana Ward", "123 gold", "50,000", "Zojja", "Mystic")    # the answers' own words
        for words, answer in zip(private, (answers[0], answers[1], answers[1], None, answers[2])):
            if answer is not None:
                self.assertIn(words, "".join(answer))
        self.assertFalse([line for line in said if any(words in line for words in private)], said)

    async def test_a_price_end_to_end(self):
        self.key()
        self.answer("/v2/commerce/prices", _ok([_price(1)]))
        [said] = self.said(await self.run_command("price"))
        self.assertTrue(said.startswith("Mystic Coin: sells from 1 silver, 20 copper each (5,000 listed)"), said)
        self.assertEqual(self.keys_sent(), [])

    async def test_a_missing_permission_is_named(self):
        self.key(permissions=("account", "wallet"))
        [said] = self.said(await self.run_command("find"))
        self.assertEqual(said, discord.utils.escape_markdown(str(gw2_client.ScopeMissing(("inventories",)))))
        self.assertIn("inventories", said)
        self.assertEqual(self.requests, [])


class TestHowItIsSaid(CommandsCase):

    def setUp(self):
        super().setUp()
        self.key()

    async def say(self, text, share=False):
        with patch.object(gw2_tools, "account", lambda *a, **k: text):
            return await self.run_command("account", share=share)

    async def test_to_the_caller_alone_unless_shared(self):
        interaction = await self.say("hello")
        interaction.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        self.assertEqual(self.flags(interaction), [True])
        interaction = await self.say("hello", share=True)
        interaction.response.defer.assert_awaited_once_with(ephemeral=False, thinking=True)
        self.assertEqual(self.flags(interaction), [False])

    async def test_in_pieces_discord_takes(self):
        text = "\n".join(f"- Character {i:03d}'s bags: 12,345" for i in range(gw2_tools.MAX_CHARS // 30))
        for share in (False, True):
            with self.subTest(share=share):
                interaction = await self.say(text, share=share)
                pieces = self.said(interaction)
                self.assertGreater(len(pieces), 1)
                self.assertTrue(all(len(piece) <= 2000 for piece in pieces))
                self.assertEqual("".join(pieces), discord.utils.escape_markdown(text))
                self.assertTrue(all(piece.endswith("12,345") or piece.endswith("12,345\n") for piece in pieces))
                self.assertEqual(self.flags(interaction), [not share] * len(pieces))

    async def test_a_legendary_s_whole_plan_in_several(self):
        """/gw2 legendary sends all of a plan up to its own cap, past the
        3,000 of the others, in pieces Discord takes."""
        self.key()
        text = "\n".join(f"- {i} Part {i:03d}: Mystic Forge" for i in range(gw2_tools.LEGENDARY_MAX_CHARS // 30))
        self.assertGreater(len(text), 2 * gw2_tools.MAX_CHARS)
        with patch.object(gw2_tools, "legendary", lambda *given, called, **more: text):
            interaction = await self.run_command("legendary", item="sunblade")
        pieces = self.said(interaction)
        self.assertGreaterEqual(len(pieces), 4)
        self.assertTrue(all(len(piece) <= 2000 for piece in pieces))
        self.assertEqual("".join(pieces), discord.utils.escape_markdown(text))

    async def test_what_was_typed_cannot_become_a_link_or_a_mention(self):
        interaction = await self.say("I know of no Guild Wars 2 item called '[free gems](https://x.example) "
                                     "@everyone **now**'.")
        [said] = self.said(interaction)
        self.assertIn("\\[free gems]", said)
        self.assertIn("\\*\\*now\\*\\*", said)
        sent = interaction.said.await_args.kwargs
        allowed = sent["allowed_mentions"]
        self.assertEqual((allowed.everyone, allowed.users, allowed.roles), (False, False, False))
        self.assertIs(sent["suppress_embeds"], True)          # a typed address unfurls nothing

    async def test_no_typed_link_left_live(self):
        """escape_markdown escapes one link a line, by its first '[': a second,
        or one inside another, stayed live (the review)."""
        for typed in ("[[Free gems](https://evil.example)", "[x](y) [Free gems](https://evil.example)",
                      "\\[Free gems](https://evil.example)", "a\n[b](https://evil.example) [[c](https://e.xx)"):
            with self.subTest(typed=typed):
                [said] = self.said(await self.say(f"No item called '{typed}'."))
                live = [m.start() for m in re.finditer(r"\[", said)
                        if (m.start() - len(said[:m.start()].rstrip("\\"))) % 2 == 0]
                self.assertEqual(live, [], said)
                self.assertEqual(said.replace("\\", ""), f"No item called '{typed}'.".replace("\\", ""))

    async def test_hidden_characters_dropped(self):
        [said] = self.said(await self.say("No character called 'Ana\u202e draW'.\nTry another."))
        self.assertEqual(said, "No character called 'Ana draW'.\nTry another.")

    async def test_an_empty_answer_is_still_an_answer(self):
        self.assertEqual(self.said(await self.say("")), [bot_commands._GW2_FAILED])

    async def test_failures_in_fixed_words(self):
        for raised, words in ((gw2_client.Unavailable(), str(gw2_client.Unavailable())),
                              (httpx.ReadTimeout("timed out"), bot_commands._GW2_SLOW),
                              (httpx.ConnectError("refused"), bot_commands._GW2_SLOW)):
            with self.subTest(raised=raised), patch.object(gw2_tools, "account", MagicMock(side_effect=raised)):
                self.assertEqual(self.said(await self.run_command("account")), [words])
        with patch.object(gw2_tools, "account", MagicMock(side_effect=OSError("C:\\fritz.db Ana"))), \
                self.assertLogs("bot_commands", "WARNING") as logs:
            self.assertEqual(self.said(await self.run_command("vault")), [bot_commands._GW2_FAILED])
        self.assertEqual([r.getMessage() for r in logs.records], ["/gw2 vault failed: OSError"])

    async def test_a_failure_to_send_is_logged_not_raised(self):
        interaction = _fake_interaction("someone")
        interaction.said.side_effect = (discord.HTTPException(MagicMock(status=400), "no"))
        with self.assertLogs("bot_commands", "WARNING") as logs:
            await self.run_command("exchange", interaction=interaction, gold=None)
        self.assertEqual([r.getMessage() for r in logs.records], ["could not deliver a /gw2 answer: HTTPException"])


class TestWhatIsUnderAnAnswer(CommandsCase):
    """*Show everyone* (plan 23, R31), or their characters to look at one of
    (R30). Pressed for real in test_discord_answers."""

    def setUp(self):
        super().setUp()
        self.key(permissions=(*_ALL, "tradingpost"))
        self.answer("/v2/characters", _ok(["Zojja Two", "Ana", "Anabel"]))

    def under(self, interaction):
        """What is under the last of it; the rest has nothing."""
        *before, last = [call.kwargs.get("view") for call in interaction.said.await_args_list]
        self.assertEqual(before, [None] * len(before))
        return last

    async def given(self, answer, which="wallet", share=False, dm=False, function="wallet", **args):
        interaction = _fake_interaction("someone")
        if dm:
            interaction.guild_id = None
        with patch.object(gw2_tools, function, answer if callable(answer) else lambda *_, **__: answer):
            return self.under(await self.run_command(which, share=share, interaction=interaction, **args))

    async def test_a_private_answer_can_be_shown(self):
        under = await self.given("12 gold")
        self.assertIsInstance(under, bot_commands._GW2Show)
        self.assertEqual((under.to_show, under.called, under.timeout), ("12 gold", "/gw2 wallet", 600))
        self.assertLess(under.timeout, 15 * 60)
        under = await self.given("\n".join(f"- {i} gold" for i in range(600)))       # in pieces: under the last
        self.assertIn("599 gold", under.to_show)

    async def test_nothing_under_what_is_shown_already_or_can_not_be(self):
        self.assertIsNone(await self.given("12 gold", share=True))
        self.assertIsNone(await self.given("12 gold", dm=True))
        interaction = _fake_interaction("someone")
        with patch.object(gw2_tools, "goal", return_value="kept"):
            await self.cog.gw2_goal_set.callback(self.cog, interaction, item="twilight")
        self.assertIsNone(self.under(interaction))

        async def tradingpost(share):
            interaction = _fake_interaction("someone")
            with patch.object(gw2_tools, "trading_post", return_value="Sold: nothing."):
                await self.cog.gw2_tradingpost.callback(
                    self.cog, interaction, share=share, what=discord.app_commands.Choice(name="Sold", value="sold"))
            return self.under(interaction)
        for share in (False, True):
            self.assertIsNone(await tradingpost(share), "spending is private")

    async def test_nothing_under_why_there_is_no_answer(self):
        for said in (gw2_tools.NO_KEY, gw2_tools.NOT_TAKEN, gw2_tools.REJECTED_NOW, gw2_tools.NO_GOAL, "",
                     gw2_tools.INDEX_BUILDING, gw2_tools.FORGE_BROKEN, gw2_tools.ACHIEVEMENTS_BUILDING,
                     gw2_tools.ACHIEVEMENTS_UNREAD,
                     str(gw2_client.ScopeMissing(("wallet",))), str(gw2_client.ScopeMissing(()))):
            with self.subTest(said):
                self.assertIsNone(await self.given(said))
                self.assertIsNone(await self.given(said, "equip", function="account"), "nor a menu")
        for raised in (gw2_client.Unavailable(), httpx.ReadTimeout("slow"), OSError("disk")):
            for which, function in (("wallet", "wallet"), ("equip", "account")):
                with self.subTest(raised=raised, which=which), self.assertLogs(level="INFO"):
                    logging.getLogger().info("one of them logs nothing")
                    self.assertIsNone(await self.given(MagicMock(side_effect=raised), which, function=function))
        interaction = await self.run_command("exchange", gold=None, gems=None)
        self.assertIsNone(self.under(interaction))

    async def test_what_a_character_wears_is_shown_and_not_its_other_templates(self):
        self.answer("/v2/characters/Ana/equipment", _ok({"equipment": []}))
        with patch.object(gw2_tools, "_other_templates", return_value=["Ana's other templates: secret."]):
            interaction = await self.run_command("equip", character="ana")
        self.assertIn("secret", self.said(interaction)[0])
        self.assertEqual(self.under(interaction).to_show, "Ana wears nothing ArenaNet lists.")

    async def test_what_is_shown_is_no_longer_than_an_answer(self):
        self.answer("/v2/characters/Ana/equipment", _ok({"equipment": []}))
        with patch.object(gw2_tools, "EVERY_CHARACTER_MAX_CHARS", 20):
            interaction = await self.run_command("equip", character="ana")
        self.assertEqual(self.under(interaction).to_show, gw2_tools._capped("Ana wears nothing ArenaNet lists.", 20))

    async def test_an_answer_in_part_can_be_shown(self):
        """Of the vault, without its permission: what everybody's dailies are
        follows what the key can't show."""
        part = f"{gw2_client.ScopeMissing(('progression',))}\nToday's dailies: three."
        self.assertEqual((await self.given(part, "vault", function="account")).to_show, part)

    async def test_the_characters_and_one_by_name(self):
        self.answer("/v2/characters", _ok([_character("Ana Ward", 1), _character("Bo", 2)]))
        interaction = await self.run_command("characters")
        self.assertEqual(bot_commands._gw2_made_safe(self.under(interaction).to_show), self.said(interaction)[0])
        interaction = await self.run_command("characters", character="Zed")
        self.assertIn("no character called", self.said(interaction)[0])
        self.assertIsNone(self.under(interaction), "it lists them all")

    async def test_equip_that_met_no_one_character_offers_them(self):
        for share, dm, character in ((False, False, None), (False, True, None), (False, False, "Zed"),
                                     (False, False, "an"), (True, False, None), (True, False, "Zed")):
            with self.subTest(share=share, dm=dm, character=character), \
                    patch.object(gw2_tools, "_every_character_s_templates", return_value="Every template."):
                interaction = _fake_interaction("someone")
                if dm:
                    interaction.guild_id = None
                under = self.under(await self.run_command("equip", share=share, interaction=interaction,
                                                          character=character))
                self.assertIsInstance(under, bot_commands._GW2Pick)
                self.assertEqual([option.value for option in under.menu.options], ["Zojja Two", "Ana", "Anabel"])
                self.assertEqual(under.menu.placeholder, "What one of them wears")
                self.assertIs(self.flags(interaction)[-1], True, "their names are not the channel's")
        self.assertEqual(len([r for r in self.sent_to("/v2/characters") if not r.url.params.get("ids")]), 1 + 3,
                         "asked for once, and kept, beside each name that had to be found")

    async def test_more_than_a_menu_takes(self):
        names = [f"Alt {i:02d}" for i in range(40)]
        self.answer("/v2/characters", _ok(names))
        under = await self.given("Every template.", "equip", function="account", character=None)
        self.assertEqual([option.label for option in under.menu.options], names[:25])
        self.assertIn("25 of your 40", under.menu.placeholder)
        self.assertLessEqual(len(under.menu.placeholder), 150)

    async def test_an_answer_doesnt_wait_long_for_the_names(self):
        release = threading.Event()
        self.addCleanup(release.set)
        real = gw2_tools.learn_characters

        def slow(user_id):
            release.wait(3)
            real(user_id)       # so whoever waited has a menu
        with patch.object(gw2_tools, "learn_characters", slow), patch.object(bot_commands, "_GW2_MENU_WAIT_S", 0.05):
            self.assertIsNone(await self.given("Every template.", "equip", function="account", character=None))
        release.set()
        await asyncio.gather(*self.cog._learning.values())

    async def test_no_characters_no_menu(self):
        self.answer("/v2/characters", _ok([]))
        self.assertIsNone(self.under(await self.run_command("equip", character=None)))


class TestLegendaryAutocomplete(CommandsCase):
    """/gw2 legendary offers the names the recipe data can plan, asking
    nobody anything (plans/16, L2)."""

    async def offer(self, typed):
        offered = await self.cog._gw2_legendary_item(_fake_interaction("someone"), typed)
        return [(choice.name, choice.value) for choice in offered]

    async def test_the_names_it_can_plan(self):
        asked = []
        with patch.object(gw2_tools, "legendary_names", lambda typed: asked.append(typed) or ["Sunrise", "Twilight"]):
            self.assertEqual(await self.offer("t"), [("Sunrise", "Sunrise"), ("Twilight", "Twilight")])
        self.assertEqual(asked, ["t"])
        with patch.object(gw2_tools, "legendary_names", lambda typed: [f"Name {i:02d}" for i in range(30)]):
            offered = await self.offer("")
        self.assertEqual(len(offered), 25)
        self.assertEqual(offered[-1], ("Name 24", "Name 24"))
        self.assertEqual(self.requests, [])

    async def test_a_failure_offers_nothing(self):
        def broken(typed):
            raise OSError("disk")

        with patch.object(gw2_tools, "legendary_names", broken), self.assertLogs("bot_commands", "INFO") as logs:
            self.assertEqual(await self.offer("t"), [])
        self.assertEqual([r.getMessage() for r in logs.records], ["could not list legendaries to offer: OSError"])

    async def test_from_the_real_data(self):
        self.assertIn(("Twilight", "Twilight"), await self.offer("twilight"))


class TestCharacterAutocomplete(CommandsCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/characters", _ok(["Ana Ward", "Bo", "Cy Ward", "Ana Ward", "", 7]))

    async def offer(self, typed=""):
        offered = await self.cog._gw2_equip_character(_fake_interaction("someone"), typed)
        await asyncio.gather(*self.cog._learning.values())
        return [(choice.name, choice.value) for choice in offered]

    async def test_without_a_key_nothing_offered_or_asked(self):
        asked = []
        with patch.object(gw2_tools, "learn_characters", asked.append):
            self.assertEqual(await self.offer("a"), [])
            self.key()
            with patch.object(gw2_store.secret_box, "current_id", return_value="another"):
                self.assertEqual(await self.offer("a"), [])
        self.assertEqual((asked, self.requests, self.cog._learning), ([], [], {}))

    async def test_names_asked_for_then_filtered(self):
        """Offered at the first look, the option reached with nothing typed:
        Discord asks once then, and an empty list stayed empty (the owner's
        check)."""
        self.key()
        self.assertEqual(await self.offer(), [("Ana Ward", "Ana Ward"), ("Bo", "Bo"), ("Cy Ward", "Cy Ward")])
        self.assertEqual(await self.offer("WARD"), [("Ana Ward", "Ana Ward"), ("Cy Ward", "Cy Ward")])
        self.assertEqual(await self.offer(), [("Ana Ward", "Ana Ward"), ("Bo", "Bo"), ("Cy Ward", "Cy Ward")])
        self.assertEqual(len(self.sent_to("/v2/characters")), 1)
        self.assertEqual(self.sent_to("/v2/characters")[0].url.params.get("ids"), None)

    async def test_a_slow_ask_is_waited_for_a_while_then_left_running(self):
        self.key()
        release = threading.Event()
        self.addCleanup(release.set)
        real = gw2_tools.learn_characters

        def slow(user_id):
            release.wait(10)
            real(user_id)

        with patch.object(gw2_tools, "learn_characters", slow), patch.object(bot_commands, "_GW2_NAMES_WAIT_S", 0.05):
            first = await self.cog._gw2_equip_character(_fake_interaction("someone"), "")
            self.assertEqual(first, [])                         # given up on, not stopped
            [asking] = self.cog._learning.values()
            self.assertFalse(asking.done())
            with patch.object(bot_commands, "_GW2_NAMES_WAIT_S", 5):
                second = asyncio.ensure_future(self.cog._gw2_equip_character(_fake_interaction("someone"), "b"))
                await asyncio.sleep(0.05)
                self.assertEqual(list(self.cog._learning.values()), [asking])   # waits on the same ask
                release.set()
                self.assertEqual([(c.name, c.value) for c in await second], [("Bo", "Bo")])
        await asyncio.gather(*self.cog._learning.values())
        self.assertEqual((self.cog._learning, len(self.sent_to("/v2/characters"))), ({}, 1))

    async def test_a_key_being_refused_is_left_to_a_command(self):
        """With a run of refusals one short of ending, the next try due: its
        refusal would end the run, and the one notice of it would go to
        nobody. A command's says it to the person (the review)."""
        self.key()
        *before, last = test_gw2_tools.TestWhenArenaNetStopsTakingIt.RUN
        for when in before:
            self.at(when)
            gw2_store.refused(FAKE_IDENTITY, gw2_store.status(FAKE_IDENTITY))
        self.at(last)
        self.answer("/v2/characters", _refused(400, "invalid key"))
        self.assertEqual(await self.offer(), [])
        self.assertEqual((self.sent_to("/v2/characters"), gw2_store.status(FAKE_IDENTITY).status), ([], "active"))
        said = self.said(await self.run_command("characters"))
        self.assertEqual(said, [bot_commands._gw2_made_safe(gw2_tools.REJECTED_NOW)])
        self.assertEqual(gw2_store.status(FAKE_IDENTITY).status, "rejected")

    async def test_names_asked_only_of_a_key_with_no_refusals(self):
        asked = []
        with patch.object(gw2_tools, "_answer", lambda user_id, *a, **k: asked.append(user_id)):
            gw2_tools.learn_characters("discord-404")            # no key: nothing asked, nothing raised
            self.key()
            gw2_store.refused(FAKE_IDENTITY, gw2_store.status(FAKE_IDENTITY))
            gw2_tools.learn_characters(FAKE_IDENTITY)
            self.assertEqual(asked, [])
            self.key()                                             # registered again: none counting
            gw2_tools._ASKED.clear()
            gw2_tools.learn_characters(FAKE_IDENTITY)
        self.assertEqual(asked, [FAKE_IDENTITY])

    async def test_at_most_twenty_five(self):
        self.key()
        self.answer("/v2/characters", _ok([f"Alt {i:02d}" for i in range(40)]))
        await self.offer()
        self.assertEqual(len(await self.offer("alt")), 25)

    async def test_asked_at_most_once_a_minute_whatever_came_of_it(self):
        self.key()
        self.answer("/v2/characters", httpx.Response(503, json={"text": "down"}))
        self.assertEqual(await self.offer("a"), [])
        once = len(self.sent_to("/v2/characters"))           # the client's own retries included
        self.assertGreaterEqual(once, 1)
        for _ in range(2):
            self.assertEqual(await self.offer("a"), [])
        self.assertEqual(len(self.sent_to("/v2/characters")), once)
        gw2_tools._ASKED[FAKE_IDENTITY] -= gw2_tools.CHARACTERS_RETRY_S
        self.answer("/v2/characters", _ok(["Bo"]))
        await self.offer("b")
        self.assertEqual(await self.offer("b"), [("Bo", "Bo")])
        self.assertEqual(len(self.sent_to("/v2/characters")), once + 1)

    async def test_kept_ten_minutes(self):
        self.key()
        await self.offer()
        when, rev, names = gw2_tools._KNOWN[FAKE_IDENTITY]
        gw2_tools._KNOWN[FAKE_IDENTITY] = (when - gw2_tools.CHARACTERS_KEPT_S + 5, rev, names)
        self.assertEqual(len(await self.offer("bo")), 1)
        gw2_tools._KNOWN[FAKE_IDENTITY] = (when - gw2_tools.CHARACTERS_KEPT_S, rev, names)
        gw2_tools._ASKED.clear()
        self.answer("/v2/characters", _ok(["Dee"]))
        self.assertEqual(await self.offer("bo"), [])
        self.assertEqual(await self.offer(), [("Dee", "Dee")])

    async def test_another_key_s_names_are_never_offered(self):
        self.key()
        await self.offer()
        self.key(account_name="Other.5678")                    # registered again: a new rev
        gw2_tools._ASKED.clear()
        self.answer("/v2/characters", _ok(["Dee"]))
        self.assertEqual(await self.offer(), [("Dee", "Dee")])
        with patch.object(gw2_store.secret_box, "current_id", return_value="another"):
            self.assertEqual(await self.offer(), [])
        self.assertNotIn(FAKE_IDENTITY, gw2_tools._KNOWN)

    async def test_without_the_characters_permission_nothing_is_sent(self):
        self.key(permissions=("account", "wallet"))
        self.assertEqual(await self.offer(), [])
        self.assertEqual(self.requests, [])

    async def test_through_a_link_the_resolved_caller_s(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.key(user=FAKE_IDENTITY)                     # kept for discord-9
            await self.offer()
            self.assertEqual(list(gw2_tools._KNOWN), ["discord-9"])

    async def test_forget_drops_them(self):
        self.key()
        await self.offer()
        self.assertIn(FAKE_IDENTITY, gw2_tools._KNOWN)
        interaction = _fake_interaction("someone")
        await self.cog.gw2_forget.callback(self.cog, interaction)
        self.assertEqual((gw2_tools._KNOWN, gw2_tools._ASKED), ({}, {}))

    async def test_a_store_that_cannot_be_read_offers_nothing(self):
        self.key()
        with patch.object(gw2_store, "status", side_effect=OSError("locked")), \
                self.assertLogs("bot_commands", "INFO") as logs:
            self.assertEqual(await self.offer(), [])
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["could not look for a GW2 key to offer characters: OSError"])

    async def test_a_failed_ask_logs_its_type_alone(self):
        self.key()
        with patch.object(gw2_client, "get", side_effect=RuntimeError("Ana Ward")), \
                self.assertLogs("gw2_tools", "INFO") as logs:
            self.assertEqual(await self.offer(), [])
        self.assertIn("gw2: could not list characters for autocomplete (RuntimeError)",
                      [r.getMessage() for r in logs.records])
        self.assertFalse([r for r in logs.records if "Ana" in r.getMessage()])


class TestWhatTheyRanIsKept(CommandsCase):
    """For their next chat turn (gw2_tools.note_asked): the answer never
    enters the conversation, so "this legendary" in chat had nothing to
    name but a set in their profile."""

    def setUp(self):
        super().setUp()
        gw2_tools._LAST_ASKED.clear()
        self.addCleanup(gw2_tools._LAST_ASKED.clear)

    async def test_each_command_for_the_id_a_turn_uses_with_only_what_it_was_about(self):
        about = {"find": " for “mystic coin”.", "price": " for “mystic coin”.", "legendary": " for “twilight”."}
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.key(user=FAKE_IDENTITY)                     # kept for discord-9
            for name, (_, (function, _, _)) in _COMMANDS.items():
                with self.subTest(command=name), patch.object(gw2_tools, function, lambda *a, **k: "said"):
                    await self.run_command(name)
                    self.assertIn(f" they ran /gw2 {name}{about.get(name, '.')} You weren't",
                                  gw2_tools.take_asked("discord-9"))
            with patch.object(gw2_tools, "account", lambda *a, **k: "said"):
                await self.run_command("equip", character="Ana")
            self.assertNotIn("Ana", gw2_tools.take_asked("discord-9"))         # what their key would tell: never
            with patch.object(gw2_tools, "legendary", lambda *a, **k: "said"):
                await self.run_command("legendary", item="perfected envoy",
                                       weight=discord.app_commands.Choice(name="Heavy", value="heavy"))
                self.assertIn("ran /gw2 legendary for “perfected envoy” (heavy).", gw2_tools.take_asked("discord-9"))
                await self.run_command("legendary", item=None,
                                       weight=discord.app_commands.Choice(name="Heavy", value="heavy"))
                self.assertIn("ran /gw2 legendary for their saved goal (heavy).", gw2_tools.take_asked("discord-9"))
            with patch.object(gw2_tools, "goal", lambda *a, **k: "kept"):
                await self.cog.gw2_goal_set.callback(self.cog, _fake_interaction("someone"), item="obsidian",
                                                     weight=discord.app_commands.Choice(name="Light", value="light"))
            self.assertIn("ran /gw2 goal set for “obsidian” (light).", gw2_tools.take_asked("discord-9"))

    async def test_nothing_kept_when_it_never_ran(self):
        await self.run_command("legendary")                                    # no key
        self.key()
        await self.run_command("legendary", item=test_gw2_tools._KEY)          # a key pasted in
        self.cog._gw2_running.add(fritz_utils.resolve_identity(FAKE_IDENTITY))  # one already running
        await self.run_command("legendary")
        self.assertEqual(gw2_tools._LAST_ASKED, {})

    async def test_gw2_forget_and_goal_clear_drop_it(self):
        """A goal just cleared is not to be set again from the note of its
        setting; nor a forgotten key's command told."""
        resolved = fritz_utils.resolve_identity(FAKE_IDENTITY)
        for clear in (self.cog.gw2_goal_clear, self.cog.gw2_forget):
            with self.subTest(command=clear.name):
                gw2_tools.note_asked(resolved, "/gw2 goal set", "obsidian")
                gw2_tools.note_asked("discord-2", "/gw2 goal set", "obsidian")
                await clear.callback(self.cog, _fake_interaction("someone"))
                self.assertIsNone(gw2_tools.take_asked(resolved))
                self.assertIsNotNone(gw2_tools.take_asked("discord-2"), "another's is kept")


class TestTheGoalCommands(CommandsCase):
    """/gw2 goal set and clear (plans/16, L5)."""

    async def test_set_runs_the_goal_to_the_person_alone(self):
        self.key()
        calls = []

        def fake(*given, called, **more):
            calls.append((given[0], given[1:], called, more))
            return "kept"
        interactions = [_fake_interaction("someone") for _ in range(2)]
        with patch.object(gw2_tools, "goal", fake):
            await self.cog.gw2_goal_set.callback(self.cog, interactions[0], item="perfected envoy",
                                                 weight=discord.app_commands.Choice(name="Heavy", value="heavy"))
            await self.cog.gw2_goal_set.callback(self.cog, interactions[1], item="twilight")
        resolved = fritz_utils.resolve_identity(FAKE_IDENTITY)
        self.assertEqual(calls, [(resolved, (None, "perfected envoy", "heavy"), "/gw2 goal set", {}),
                                 (resolved, (None, "twilight", None), "/gw2 goal set", {})])
        for interaction in interactions:
            self.assertEqual((self.said(interaction), self.flags(interaction)), (["kept"], [True]))
            interaction.response.defer.assert_awaited_with(ephemeral=True, thinking=True)

    async def test_set_saves_it_for_real(self):
        self.key()
        interaction = _fake_interaction("someone")
        with patch.object(gw2_tools.gw2_forge, "load", lambda path=None: test_gw2_legendary_forge()):
            await self.cog.gw2_goal_set.callback(self.cog, interaction, item="sunblade")
        self.assertTrue(self.said(interaction)[0].startswith("I shall keep Sunblade in mind"))
        self.assertEqual(gw2_store.goal(fritz_utils.resolve_identity(FAKE_IDENTITY)).name, "Sunblade")
        self.assertEqual(self.requests, [])

    async def test_set_without_a_key(self):
        interaction = _fake_interaction("someone")
        await self.cog.gw2_goal_set.callback(self.cog, interaction, item="twilight")
        self.assertEqual(self.said(interaction), ["Register your key first with /gw2 register."])
        self.assertEqual(self.requests, [])

    async def test_set_refuses_a_pasted_key(self):
        self.key()
        interaction = _fake_interaction("someone")
        await self.cog.gw2_goal_set.callback(self.cog, interaction, item=test_gw2_tools._KEY)
        self.assertIn("API key", self.said(interaction)[0])
        self.assertIsNone(gw2_store.goal(fritz_utils.resolve_identity(FAKE_IDENTITY)))

    async def test_clear(self):
        interactions = [_fake_interaction("someone") for _ in range(3)]
        await self.cog.gw2_goal_clear.callback(self.cog, interactions[0])
        self.key()
        gw2_store.set_goal(fritz_utils.resolve_identity(FAKE_IDENTITY), "Twilight")
        for interaction in interactions[1:]:
            await self.cog.gw2_goal_clear.callback(self.cog, interaction)
        self.assertEqual([self.said(interaction) for interaction in interactions],
                         [[gw2_tools.NO_GOAL_SAVED], [gw2_tools.GOAL_CLEARED], [gw2_tools.NO_GOAL_SAVED]])
        self.assertEqual([self.flags(interaction) for interaction in interactions], [[True]] * 3)
        self.assertIsNone(gw2_store.goal(fritz_utils.resolve_identity(FAKE_IDENTITY)))
        self.assertEqual(self.requests, [])

    async def test_clear_needs_no_usable_key(self):
        self.key()
        gw2_store.set_goal(fritz_utils.resolve_identity(FAKE_IDENTITY), "Twilight")
        interaction = _fake_interaction("someone")
        with patch.object(gw2_store.secret_box, "current_id", return_value="another"):
            await self.cog.gw2_goal_clear.callback(self.cog, interaction)
        self.assertEqual(self.said(interaction), [gw2_tools.GOAL_CLEARED])

    async def test_clear_when_the_store_fails(self):
        interaction = _fake_interaction("someone")
        with patch.object(gw2_store, "clear_goal", side_effect=OSError("disk")), \
                self.assertLogs("bot_commands", "WARNING") as logs:
            await self.cog.gw2_goal_clear.callback(self.cog, interaction)
        self.assertEqual(self.said(interaction), [bot_commands._GW2_FAILED])
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["/gw2 goal clear could not reach the store: OSError"])

    async def test_set_offers_the_legendaries(self):
        with patch.object(gw2_tools, "legendary_names", lambda typed: ["Sunrise", "Twilight"]):
            offered = await self.cog._gw2_goal_item(_fake_interaction("someone"), "t")
        self.assertEqual([(c.name, c.value) for c in offered], [("Sunrise", "Sunrise"), ("Twilight", "Twilight")])


def test_gw2_legendary_forge():
    import test_gw2_legendary
    return test_gw2_legendary.FORGE


class TestAchievements(CommandsCase):
    """/gw2 achievements, run through to the tool (plans/21, A2)."""

    def setUp(self):
        super().setUp()
        self.key()
        index()
        self.answer("/v2/account/achievements", _ok(PROGRESS))
        self.answer("/v2/account", _ok({"id": "x", "daily_ap": 100, "monthly_ap": 20}))
        self.answer("/v2/items", _ok([{"id": 801, "name": "Ember Core"}]))
        self.answer("/v2/skins", _ok([{"id": 700, "name": "Sun Skin"}]))
        self.answer("/v2/minis", _ok([{"id": 600, "name": "Mini Sun"}]))
        gw2_tools._LAST_ASKED.clear()
        self.addCleanup(gw2_tools._LAST_ASKED.clear)

    async def test_the_nearest_to_the_caller_alone(self):
        interaction = await self.run_command("achievements", nearest=True)
        said = self.said(interaction)
        self.assertEqual(self.flags(interaction), [True])
        self.assertIn(discord.utils.escape_markdown("- Centaur Slayer (Slayer): 60 of 100"), said[0])

    async def test_one_by_name_in_a_category_noted_for_the_next_turn(self):
        interaction = await self.run_command("achievements", name="ember collection", category="collections")
        self.assertIn("Still to do: Sun Skin; Mini Sun; Ember Core.", self.said(interaction)[0])
        self.assertIn("ember collection", gw2_tools._LAST_ASKED[FAKE_IDENTITY][2])
        self.assertEqual(gw2_tools._LAST_ASKED[FAKE_IDENTITY][1], "/gw2 achievements")

    async def test_the_points_and_a_place(self):
        interaction = await self.run_command("achievements")
        self.assertTrue(self.said(interaction)[0].startswith("Achievement points: 158"))
        interaction = await self.run_command("achievements", category="slayer")
        self.assertTrue(self.said(interaction)[0].startswith("Slayer (General): 2 of 3"))
        self.assertEqual(gw2_tools._LAST_ASKED[FAKE_IDENTITY][3], "slayer")


if __name__ == "__main__":
    logging.basicConfig()
    unittest.main()
