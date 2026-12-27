"""Tests for discord_cards.py (plan 28, F26): his cards on Discord, on
discord.py itself, down to its requests."""
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.components import _component_factory

import bot_commands
import discord_answers
import discord_cards
import discord_seals
from discord_cards import Card, Choose, Picture, Press, Up
from gw2_ledgers import Step
from stand_ins import as_synced
from test_discord_answers import DiscordCase, _within

V2 = discord.MessageFlags(components_v2=True).value
PNG = Picture("hand.png", b"a picture", "A hand of three cards")
WHOLE = Card("scales", "Your wallet", ("**12** gold", "3 laurels"), "Read a minute ago", PNG)


def _no(status=400):
    return discord.HTTPException(MagicMock(status=status, reason="no"), {"code": 50035, "message": "Invalid Form Body"})


class Counts(Up):
    """One to press, and a menu."""
    CALLED = "a.count"

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.n, self.next, self.fails = 0, None, False

    def rows(self):
        return [[Press("Again", self.again, "done")], [Choose("Which", [discord.SelectOption(label="Two")], self.chosen)]]

    async def again(self, interaction):
        if self.fails:
            raise RuntimeError("no more")
        self.n += 1
        await self.change(interaction, self.next or Card("scales", f"Pressed {self.n}"))

    async def chosen(self, interaction, which):
        await self.change(interaction, Card("scales", f"Chose {which}"))


class CardCase(DiscordCase):
    def says(self, under=None) -> list[str]:
        """The words in the card that was sent, or changed, last."""
        return [one["content"] for one in _within(self.under[-1] if under is None else under) if one["type"] == 10]

    def to_press(self, under=None) -> list[dict]:
        return [one for one in _within((self.under[-1] if under is None else under) or ()) if "custom_id" in one]

    async def up(self, card=WHOLE, who=7, **more):
        up = Counts(card, who, **more)
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        await up.put_up(interaction)
        return up


class TestACard(CardCase):
    async def test_where_he_was_thinking(self):
        await self.up()
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        self.assertEqual((self.sent["flags"], self.sent["allowed_mentions"]), (V2, {"parse": []}))
        [box] = self.sent["components"]
        self.assertEqual([one["type"] for one in box["components"]], [10, 12, 10, 14, 10, 10, 1, 1])
        self.assertEqual(self.says(), ["## ⚖️ Your wallet", "**12** gold", "3 laurels", "-# Read a minute ago"])
        [picture] = box["components"][1]["items"]
        self.assertEqual((picture["media"]["url"], picture["description"]), ("attachment://hand.png", PNG.shows))
        self.assertEqual((self.carried, self.screen[0]["files"]), ([PNG.data], ["hand.png"]))
        self.assertEqual([one.get("label") or one["placeholder"] for one in self.to_press()], ["Again", "Which"])

    async def test_nothing_he_said_meanwhile_stays_over_it(self):
        interaction = self.interaction()
        await interaction.response.defer(thinking=True)
        await discord_answers.meanwhile(interaction, "Queued")
        await Up(WHOLE).put_up(interaction)
        self.assertIsNone(self.sent["content"], "Discord refuses a card with words over it")

    async def test_at_once(self):
        interaction = self.interaction()
        await Up(Card("done", "There"), ephemeral=True).put_up(interaction)
        self.assertEqual((self.requests, self.screen), (["POST callback"], [self.shown(None, alone=True)]))
        self.assertTrue(self.sent["data"]["flags"] & V2)

    async def test_pressed(self):
        up = await self.up()
        for n in (1, 2):
            [again, _] = self.to_press()
            await self.press(again)
            self.assertEqual(self.requests[-2:], ["POST callback", "PATCH @original"])
            self.assertEqual((self.says(), self.sent["attachments"]), ([f"## ⚖️ Pressed {n}"], []), "nor is the picture there")
        [_, which] = self.to_press()
        await self.press(which, "Two")
        self.assertEqual(self.says(), ["## ⚖️ Chose Two"])
        [there] = self.bot._connection._view_store._views.values()
        self.assertEqual({custom_id for _, custom_id in there}, {one["custom_id"] for one in self.to_press()}, "and no others")
        self.assertEqual(up.n, 2)

    async def test_a_change_that_fails(self):
        """What was up is still there to press, and shows it then."""
        await self.up()
        was = self.to_press()[0]
        self.refuses += [None, _no(500)]
        with self.assertLogs(level="ERROR"):
            await self.press(was)
        await self.press(was)
        self.assertEqual((self.requests[-2:], self.says()), (["POST callback", "PATCH @original"], ["## ⚖️ Pressed 2"]))

    async def test_a_change_discord_refuses(self):
        """As where a seal in it was deleted meanwhile."""
        await self.up()
        self.refuses += [None, _no()]
        with self.assertLogs(discord_cards.logger, "WARNING"):
            await self.press(self.to_press()[0])
        self.assertEqual(self.requests[2:], ["POST callback", "PATCH @original", "PATCH @original", "POST t"])
        self.assertEqual((self.says(self.under[-2])[0], self.to_press(self.under[-2])), ("## ⚖️ Your wallet", []))
        self.assertEqual((self.says(), len(self.to_press())), (["## ⚖️ Pressed 1"], 2))

    async def test_a_press_that_changes_nothing(self):
        """The view's ten minutes begin anew, and Discord's fifteen with them."""
        up = await self.up()
        first, up.again = up._edit, AsyncMock()
        up._view.children[0].children[-2].children[0].act = up.again
        await self.press(self.to_press()[0])
        up.again.assert_awaited_once()
        self.assertNotEqual(up._edit, first)
        self.assertIs(up._edit.__self__, up.again.await_args.args[0], "through the press")

    async def test_only_by_whose_it_is(self):
        await self.up()
        [again, _] = self.to_press()
        await self.press(again, who="8")
        self.assertEqual(self.screen[-1], self.shown(Up.NOT_YOURS, alone=True))
        await self.up(who=None)
        await self.press(self.to_press()[0], who="8")
        self.assertEqual(self.says(), ["## ⚖️ Pressed 1"], "anybody's")

    async def test_a_press_that_fails(self):
        up = await self.up()
        up.fails = True
        with self.assertLogs(level="ERROR"):
            await self.press(self.to_press()[0])
        self.assertEqual(self.requests[-2:], ["POST callback", "POST t"])
        self.assertTrue(self.screen[-1]["alone"])

    async def test_its_time_is_up(self):
        """The card stays, picture and all: the words are in what is taken away."""
        up = await self.up()
        was, before = self.says(), up._view
        await before.on_timeout()
        self.assertEqual((self.says(), self.to_press(), self.carried), (was, [], [PNG.data]))
        # One that was changed has its time anew, and the one before it none.
        await self.up()
        up = self.bot._connection._view_store._synced_message_views
        [first] = up.values()
        await self.press(self.to_press()[0])
        self.assertTrue(first.is_finished())

    async def test_a_seal_that_is_gone(self):
        self.addCleanup(discord_seals._there.clear)
        discord_seals._there["done"] = "<:done:123456789012345678>"
        self.refuses += [None, discord.HTTPException(MagicMock(status=400, reason="no"), {"code": 50035, "message": "Invalid emoji"})]
        with self.assertLogs(discord_seals.logger, "WARNING"):
            await self.up()
        self.assertEqual(self.requests, ["POST callback", "PATCH @original", "PATCH @original"])
        self.assertEqual(self.to_press()[0]["emoji"]["name"], "✅")


class TestInWords(CardCase):
    async def test_one_discord_refuses(self):
        self.refuses += [None, _no()]
        with self.assertLogs(discord_cards.logger, "WARNING"):
            await self.up()
        self.assertEqual(self.requests, ["POST callback", "PATCH @original", "PATCH @original"])
        self.assertEqual(self.screen, [self.shown("**⚖️ Your wallet**\n\n**12** gold\n\n3 laurels\n-# Read a minute ago", files=["hand.png"])])
        self.assertFalse(self.sent.get("flags", 0) & V2)
        on = self.on[self.to_press()[0]["custom_id"]]
        await self.press(self.to_press()[0])
        self.assertEqual(self.requests[3:], ["POST callback", "PATCH @original", "POST t"])
        self.assertEqual(self.under[-2], [], "nothing is under what was up")
        self.assertEqual((self.says(self.under[-1]), on), (["## ⚖️ Pressed 1"], "99"))

    async def test_only_what_he_refuses(self):
        self.refuses += [None, _no(500)]
        with self.assertRaises(discord.HTTPException):
            await self.up()

    async def test_one_too_large(self):
        for name, card in (("words", Card("scales", "Long", ("word " * 780,))),
                           ("parts", Card("scales", "Many", tuple(f"part {n}" for n in range(20)))),
                           ("more parts than discord.py has", Card("scales", "Many", tuple(f"part {n}" for n in range(30)))),
                           ("bytes", Card("scales", "Wide", ("\U0001f9d9" * 1500,)))):
            with self.subTest(name):
                self.screen.clear()
                await self.up(card)
                self.assertFalse(self.sent.get("flags", 0) & V2)
                self.assertTrue(self.screen[0]["says"].startswith("**⚖️ "))
                self.assertTrue(all(len(one["says"]) <= 2000 for one in self.screen))
                self.assertEqual(len(self.to_press()), 2, "under the last of it")

    async def test_one_that_grew_too_large(self):
        up = await self.up()
        up.next = Card("scales", "Grown", ("word " * 780,))
        await self.press(self.to_press()[0])
        self.assertEqual(self.requests[2:4], ["POST callback", "PATCH @original"])
        self.assertEqual((self.says(self.under[3])[0], self.to_press(self.under[3])), ("## ⚖️ Your wallet", []))
        self.assertTrue(self.screen[1]["says"].startswith("**⚖️ Grown**"))
        self.assertEqual(len(self.to_press()), 2)

    async def test_its_time_is_up(self):
        self.refuses += [None, _no()]
        with self.assertLogs(discord_cards.logger, "WARNING"):
            up = await self.up()
        await up._view.on_timeout()
        self.assertEqual((self.requests[-1], self.sent["components"], "content" in self.sent), ("PATCH @original", [], False))


class TestAGuildWars2Card(CardCase):
    """Its two buttons (bot_commands._GW2Card)."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.gw2 = self.bot.get_cog("GW2Commands")
        for target, name, value in ((bot_commands, "_gw2_gate", lambda _: (MagicMock(user_id="discord-7", rev=1), None)),
                                    (bot_commands.gw2_tools, "note_asked", MagicMock()),
                                    (bot_commands.gw2_tools, "legendary", self.legendary)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def legendary(*_, ledger, **__):
        ledger.title, ledger.seal = "Twilight", "laurel"
        ledger.steps = [Step("Dusk", True), Step("Gift of Mastery", False)]
        return "What Twilight takes:\n- 77 Mystic *Clover*"

    async def ask(self, share=False, server=True):
        await self.gw2.gw2_legendary.callback(self.gw2, self.interaction(server=server), item="twilight", share=share)

    async def test_the_whole_plan(self):
        await self.ask()
        whole, show = self.to_press()
        self.assertEqual((whole["label"], show["label"]), ("The whole plan", "Show everyone"))
        self.assertEqual((self.requests, self.screen[0]["files"]), (["POST callback", "PATCH @original"], ["plate.png"]))
        await self.press(whole)
        self.assertEqual(self.requests[2:], ["POST callback", "POST t"])
        self.assertEqual(self.screen[-1], self.shown("What Twilight takes:\n\\- 77 Mystic \\*Clover\\*", alone=True))
        await self.press(whole, who="8")
        self.assertIn(Up.NOT_YOURS, self.screen[-1]["says"])

    async def test_show_everyone(self):
        discord_answers.learn(as_synced(self.bot))
        await self.ask()
        _, show = self.to_press()
        await self.press(show, times=2)
        self.assertEqual(sorted(self.requests[2:]), ["PATCH @original", "POST callback", "POST callback", "POST t"], "once")
        self.assertEqual([one["label"] for one in self.to_press(self.under[self.requests.index("PATCH @original", 2)])],
                         ["The whole plan"])
        shown = self.under[self.requests.index("POST t")]
        self.assertEqual((self.screen[-1], self.to_press(shown)), (self.shown(None, files=["plate.png"]), []))
        self.assertRegex(self.says(shown)[1], r"^\*\*Sam .*\*\* shows this, from </gw2 legendary:\d+>\.$")

    async def test_shown_already_or_nobody_to_show(self):
        await self.ask(share=True)
        [whole] = self.to_press()
        await self.press(whole, who="8")
        self.assertIn("Clover", self.screen[-1]["says"], "whoever sees it may see all of it")
        self.assertTrue(self.screen[-1]["alone"])
        await self.ask(server=False)
        self.assertEqual([one["label"] for one in self.to_press()], ["The whole plan"])

    async def test_it_could_not_be_shown(self):
        await self.ask()
        self.refuses += [None, None, _no(403)]
        with self.assertLogs("bot_commands", "WARNING"):
            await self.press(self.to_press()[1])
        self.assertEqual(self.screen[-1], self.shown(bot_commands._GW2_NOT_SHOWN, alone=True))


class TestReadAgain(unittest.TestCase):
    def test_what_a_card_says(self):
        view = discord_cards._as_card(Counts(WHOLE), [])
        message = MagicMock(components=[_component_factory(json.loads(json.dumps(one))) for one in view.to_components()])
        self.assertEqual(discord_cards.in_words(message),
                         "⚖️ Your wallet\n[A picture: A hand of three cards]\n**12** gold\n3 laurels\nRead a minute ago")
        self.assertEqual(discord_cards.in_words(MagicMock(components=[])), "")


if __name__ == "__main__":
    unittest.main()
