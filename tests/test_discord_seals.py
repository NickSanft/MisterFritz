"""His own seals in place of stock emoji on Discord (plan 28, F24): put up
once, worn where he shows what he does or how it went, and never in the way of
an answer."""
import asyncio
import base64
import json
import re
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import discord_events
import discord_reading
import discord_seals
import discord_turns
import google_mcp
import main_discord
import mister_fritz
from discord_seals import STOCK, dressed, mark, named, split
from discord_turns import CALLED_AWAY
from test_bot_commands import _fake_interaction, _make_cog
from test_discord_ask import ABOVE, ANSWER, ASKED, AskCase
from test_discord_reading import Reading
from test_discord_turns import TurnCase

REPO = Path(__file__).resolve().parent.parent
# All of them, as Discord writes each: its numbers are this long, and the library
# takes no shorter one.
WORN = {seal: f"<:{seal}:{number}>" for number, seal in enumerate(STOCK, 1300000000000000000)}
NOTICES = (main_discord.THINKING, main_discord.TOO_SLOW, "✍️ *Analyzing 2 image(s)...*", discord_turns.STOPPING,
           *mister_fritz.TOOL_NOTICES.values(), *(notice for _, notice, _ in google_mcp.NOTICES), google_mcp.ANY_NOTICE[0])


def _worn(test, seals=WORN) -> dict:
    """They are there, for this test."""
    there = patch.object(discord_seals, "_there", dict(seals))
    test.addCleanup(there.stop)
    return there.start()


def _refuses(status=400, code=50035, says="In components.0.components.0.emoji.id: Invalid emoji"):
    return discord.HTTPException(MagicMock(status=status, reason="no"), {"code": code, "message": says})


class TestTheTable(unittest.TestCase):
    def test_it_is_of_those_that_are_drawn(self):
        self.assertEqual(set(STOCK), set(json.loads((REPO / "discord_art/seals.json").read_text(encoding="utf-8"))))
        for seal in STOCK:
            self.assertRegex(seal, r"^[a-z]{2,29}$")        # Discord's own limit, with a number after it

    def test_each_stock_emoji_has_one_seal(self):
        every = [one for stock in STOCK.values() for one in stock.split()]
        self.assertEqual(len({one.rstrip("\ufe0f") for one in every}), len(every))

    def test_every_notice_of_his_has_one(self):
        """A tool's notice with an emoji that has none would stand among the
        seals in Discord's bright colours."""
        for notice in (*NOTICES, discord_events.SHALL_I, discord_events.MADE, discord_events.BEGUN):
            with self.subTest(notice):
                seal, said = split(notice)
                self.assertIn(seal, STOCK)
                self.assertTrue(notice.endswith(f" {said}"))

    def test_no_command_answers_with_a_stock_emoji_of_its_own(self):
        source = (REPO / "bot_commands.py").read_text(encoding="utf-8")
        self.assertEqual([one for stock in STOCK.values() for one in stock.split() if one in source], [])


class TestDressed(unittest.TestCase):
    def test_none_is_there(self):
        _worn(self, {})
        for notice in NOTICES:
            self.assertEqual(dressed(notice), notice)
        self.assertEqual((mark("done"), mark("library"), mark("diary")), ("✅", "📚", "📅"))
        self.assertEqual(discord_seals.on_button("halt", "⏹️"), "⏹️")

    def test_they_are(self):
        _worn(self)
        self.assertEqual(dressed("📚 Consulting the library."), f"{WORN['library']} Consulting the library.")
        self.assertEqual(dressed("✍ *Thinking.*\n\nTwo\nlines"), f"{WORN['fritz']} *Thinking.*\n\nTwo\nlines")
        self.assertEqual(mark("done"), WORN["done"])
        button = discord_seals.on_button("halt", "⏹️")
        self.assertEqual((button.name, button.id, button.animated), ("halt", int(WORN["halt"][7:-1]), False))

    def test_only_what_a_text_begins_with(self):
        _worn(self)
        for text in ("It is 📚 there", "📚", "📚there", "🐙 Hello.", "", "> 📚 Consulting", WORN["bell"] + " Ding"):
            with self.subTest(text):
                self.assertEqual(dressed(text), text)

    def test_one_that_isnt_there_yet(self):
        _worn(self, {"bell": WORN["bell"]})
        self.assertEqual((mark("bell"), mark("done"), dressed("📚 Consulting.")), (WORN["bell"], "✅", "📚 Consulting."))

    def test_it_is_known_again(self):
        """As itself, drawn anew, and as a stock emoji."""
        for led in ("📚", "📖", "<:library:5>", "<:library_2:77>", "<:library_31:123456789012345678>"):
            self.assertEqual(split(f"{led} Consulting.\n\nIt"), ("library", "Consulting.\n\nIt"))
        for led in ("<:kekw:5>", "<:librarys:5>", "<a:library:5>", "library"):
            self.assertEqual(split(f"{led} Consulting."), (None, f"{led} Consulting."))

    def test_the_model_has_its_name(self):
        self.assertEqual(named("<:library:5> Consulting <a:party_cat:7><:x:8>. a <b:c:9> :d: <:e:f>"),
                         ":library: Consulting :party_cat::x:. a <b:c:9> :d: <:e:f>")


class TestPuttingThemUp(unittest.IsolatedAsyncioTestCase):
    """With the library's own client: only what Discord answers is made up."""

    async def asyncSetUp(self):
        self.there = _worn(self, {})
        self.client = discord.Client(intents=discord.Intents.none())
        self.client._connection.application_id = 99
        self.kept = {}          # on Discord, by name: its number and its picture

        async def create(app, name, image):
            self.assertEqual((app, name in self.kept), (99, False))
            self.kept[name] = (str(5000 + len(self.kept)), image)
            return {"id": self.kept[name][0], "name": name}

        async def fetch(app):
            return {"items": [{"id": number, "name": name} for name, (number, _) in self.kept.items()]}
        self.client.http.create_application_emoji = AsyncMock(side_effect=create)
        self.client.http.get_application_emojis = AsyncMock(side_effect=fetch)
        begun = patch.object(discord_seals, "_putting_up", None)
        begun.start()
        self.addCleanup(begun.stop)

    async def login(self):
        discord_seals.put_up(self.client)
        if discord_seals._putting_up:
            await discord_seals._putting_up

    async def test_all_of_them_once(self):
        with self.assertLogs("discord_seals", "INFO") as log:
            await self.login()
        self.assertEqual(self.there, {seal: f"<:{seal}:{number}>" for seal, (number, _) in self.kept.items()})
        self.assertEqual(set(self.there), set(STOCK))
        for seal, (_, image) in self.kept.items():
            kind, picture = image.split(",")
            self.assertEqual(kind, "data:image/png;base64")
            self.assertEqual(base64.b64decode(picture), (REPO / f"discord_art/seals/{seal}.png").read_bytes())
        self.assertEqual(len(log.output), 1)
        # Another login, with all there: Discord isn't asked again.
        await self.login()
        self.assertEqual(self.client.http.get_application_emojis.await_count, 1)

    async def test_after_a_restart_none_is_made(self):
        self.kept = {seal: (str(number), "") for number, seal in enumerate(STOCK, 1)} | {"somebodys": ("77", "")}
        with self.assertNoLogs("discord_seals", "INFO"):
            await self.login()
        self.client.http.create_application_emoji.assert_not_awaited()
        self.assertEqual((len(self.there), self.there["fritz"]), (len(STOCK), "<:fritz:1>"))

    async def test_one_drawn_anew_has_a_new_name(self):
        """The old one stays: messages already sent have it."""
        self.kept = {seal: (str(number), "") for number, seal in enumerate(STOCK, 1)}
        wanted = discord_seals._wanted()
        self.assertEqual(wanted["bell"][0], "bell")
        numbers = json.dumps({seal: 3 if seal == "bell" else 1 for seal in STOCK})
        with patch.object(Path, "read_text", return_value=numbers):
            await self.login()
        self.assertEqual([call.args[1] for call in self.client.http.create_application_emoji.await_args_list], ["bell_3"])
        self.assertEqual(self.there["bell"], f"<:bell_3:{5000 + len(STOCK)}>")
        self.assertIn("bell", self.kept)

    async def test_discord_wont(self):
        """Partway: those that are there are worn, and the rest come at his
        next login."""
        create = self.client.http.create_application_emoji.side_effect

        async def three(app, name, image):
            if len(self.kept) == 3:
                raise _refuses(429, 0, "You are being rate limited.")
            return await create(app, name, image)
        self.client.http.create_application_emoji.side_effect = three
        with self.assertLogs("discord_seals", "WARNING") as log:
            await self.login()
        self.assertEqual((len(self.there), len(log.output)), (3, 1))
        self.assertIn("HTTPException", log.output[0])
        self.client.http.create_application_emoji.side_effect = create
        await self.login()
        self.assertEqual((set(self.there), len(self.kept)), (set(STOCK), len(STOCK)))

    async def test_nothing_of_it_is_there(self):
        """No network, or no pictures beside his code: he only says so."""
        for on, name, how in ((self.client.http, "get_application_emojis", {"side_effect": OSError("no")}),
                              (discord_seals, "_wanted", {"side_effect": FileNotFoundError("no")})):
            with self.subTest(name), patch.object(on, name, MagicMock(**how)), \
                    self.assertLogs("discord_seals", "WARNING"):
                await self.login()
            self.assertEqual(self.there, {})

    async def test_a_login_waits_for_none_and_starts_one(self):
        asked = asyncio.Event()

        async def never(app):
            asked.set()
            await asyncio.Event().wait()
        self.client.http.get_application_emojis.side_effect = never
        discord_seals.put_up(self.client)
        self.assertFalse(asked.is_set(), "it has begun before anything else could")
        first = discord_seals._putting_up
        await asyncio.wait_for(asked.wait(), 5)
        discord_seals.put_up(self.client)
        self.assertIs(discord_seals._putting_up, first)
        first.cancel()


class TestOneThatDiscordForgot(unittest.IsolatedAsyncioTestCase):
    """Deleted in its portal while he runs: Discord refuses the whole message
    whose button has it, which would be every answer of his."""

    async def test_it_goes_without(self):
        there, tried = _worn(self), []

        async def send():
            tried.append(mark("halt"))
            if len(tried) == 1:
                raise _refuses()
            return "there"
        with self.assertLogs("discord_seals", "WARNING"):
            self.assertEqual(await discord_seals.sent(send), "there")
        self.assertEqual((tried, there), ([WORN["halt"], "✋"], {}))

    async def test_two_at_once(self):
        """The first refusal takes the seals off, and the second one comes
        after that."""
        _worn(self)
        both, tried = asyncio.Barrier(2), []

        async def send():
            tried.append(mark("halt"))
            if len(tried) < 3:
                await both.wait()
                raise _refuses()
            return "there"
        with self.assertLogs("discord_seals", "WARNING"):
            self.assertEqual(await asyncio.wait_for(asyncio.gather(*map(discord_seals.sent, (send, send))), 5), ["there"] * 2)
        self.assertEqual(tried, [WORN["halt"]] * 2 + ["✋"] * 2)

    async def test_any_other_refusal_is_told(self):
        for refusal in (_refuses(403, 50013, "Missing Permissions"), _refuses(says="In content: Must be 2000 or fewer in length."),
                        _refuses(500, 0, "emoji"), OSError("no network")):
            there, send = _worn(self), AsyncMock(side_effect=refusal)
            with self.subTest(refusal), self.assertRaises(type(refusal)):
                await discord_seals.sent(send)
            self.assertEqual((send.await_count, there), (1, WORN))

    async def test_nor_twice(self):
        send = AsyncMock(side_effect=_refuses())
        for seals, times in ((WORN, 2), ({}, 1)):
            _worn(self, seals)
            send.reset_mock()
            with self.assertRaises(discord.HTTPException):
                await discord_seals.sent(send)
            self.assertEqual(send.await_count, times)


class TestAnAnswerWearsThem(TurnCase):
    async def test_while_he_is_at_it(self):
        _worn(self)
        self.said = ""
        with patch.object(main_discord, "DISCORD_STREAM_MIN_INTERVAL", 0.0):
            async with self.answering():
                [stop] = self.button.children
                self.assertEqual((stop.item.emoji.name, stop.item.label), ("halt", "Stop"))
                self.progress(mister_fritz.TOOL_NOTICES["search_documents"])
                for _ in range(300):
                    if len(self.shown) > 1:
                        break
                    await asyncio.sleep(0.01)
                self.go_on.set()
        self.assertEqual(self.shown[0], dressed(main_discord.THINKING))
        self.assertTrue(self.shown[0].startswith(WORN["fritz"]))
        self.assertEqual(self.shown[1].strip(), f"{WORN['library']} Consulting the library.")
        self.assertEqual(self.shown[-1], "The tide is out.", "none stays with the answer")

    async def test_he_answers_without_where_discord_wont_have_one(self):
        """A seal deleted in the portal."""
        _worn(self)
        send = self.ctx.channel.send.side_effect

        async def refused_once(content=None, view=None, **how):
            if view and isinstance(view.children[0].item.emoji, discord.PartialEmoji) and view.children[0].item.emoji.id:
                raise _refuses()
            return await send(content, view, **how)
        self.ctx.channel.send.side_effect = refused_once
        self.go_on.set()
        with self.assertLogs("discord_seals", "WARNING"):
            await asyncio.wait_for(main_discord.on_message(self.ctx), 10)
        self.assertEqual((self.shown[0], self.shown[-1]), (main_discord.THINKING, "The tide is out."))

    def test_one_he_never_finished(self):
        """After a restart, with its seal or without: before he knows of any
        he has."""
        for seals in (WORN, {seal: f"<:{seal}_4:9>" for seal in STOCK}, {}):
            _worn(self, seals)
            lines = [dressed(notice) for notice in NOTICES if notice != main_discord.TOO_SLOW]
            with patch.object(discord_seals, "_there", {}):
                for line in lines:
                    with self.subTest(line):
                        self.assertEqual(discord_turns.left_at(line), CALLED_AWAY)
                        self.assertEqual(discord_turns.left_at(f"> how\n{line}\n\nIt is"), f"> how\n\nIt is\n\n{CALLED_AWAY}")
        for his_own in ("📚 Consulting the tide tables.", "✍️ I wrote it.", "<:library:5> A book."):
            self.assertEqual(discord_turns.left_at(his_own), f"{his_own}\n\n{CALLED_AWAY}")


class TestACommandWearsThem(AskCase):
    async def test_ask(self):
        _worn(self)
        seen = []
        self.thinks = lambda **_: seen.extend((self.screen[0]["says"], str(self.under[0])))
        self.assertEqual(await self.ask(), [self.shown(ABOVE + ANSWER, alone=True)])
        self.assertEqual(seen[0], ABOVE + dressed(main_discord.THINKING))
        self.assertIn(f"'id': {WORN['halt'][7:-1]}, 'name': 'halt'", seen[1])

    async def test_ask_where_discord_wont_have_one(self):
        """Nothing was answered yet then, so it can be again."""
        _worn(self)
        request, asked = self.request, []

        async def picky(_, *what, payload=None, **how):
            asked.append(str(payload))
            if "'emoji': {'id': 1" in asked[-1]:
                raise _refuses()
            return await request(*what, payload=payload, **how)
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", picky), self.assertLogs("discord_seals", "WARNING"):
            self.assertEqual(await self.ask(), [self.shown(ABOVE + ANSWER, alone=True)])
        self.assertIn(WORN["fritz"], asked[0])
        self.assertIn(main_discord.THINKING, asked[1])

    async def test_what_comes_too_late(self):
        _worn(self)
        self.thinks = lambda **_: self.until(lambda: "longer than Discord" in str(self.screen[0]["says"]))
        with patch.object(main_discord, "_COMMAND_OPEN_S", 0.05):
            await self.ask()
        self.assertEqual(self.screen, [self.shown(ABOVE + dressed(main_discord.TOO_SLOW), alone=True)])
        self.assertIn(ASKED, ABOVE)

    async def test_how_it_went(self):
        _worn(self)
        cog, interaction = _make_cog(), _fake_interaction("sam")
        cog.schedule_manager = MagicMock(remove_schedule=MagicMock(return_value=False), list_schedules=MagicMock(return_value=[]))
        await cog.schedule_remove.callback(cog, interaction, "abc")
        self.assertEqual(interaction.response.send_message.await_args.args,
                         (f"{WORN['refused']} No schedule found with ID `abc`.",))


class TestTheModelSeesNone(Reading):
    async def test_in_what_they_say(self):
        await main_discord.on_message(self.message("is this <:kekw:123> or <a:sad_cat:9>?"))
        self.assertEqual(self.asked.call_args.args[0], "is this :kekw: or :sad_cat:?")

    async def test_nor_in_a_message_they_quote(self):
        message = self.message(f"{WORN['diary']} Shall I put this among the server's events? <:kekw:5>")
        self.assertEqual(discord_reading.glance(message), ":diary: Shall I put this among the server's events? :kekw:")

    async def test_nor_in_what_they_give_a_command(self):
        """/ask, and Ask Fritz about this."""
        got = discord_reading.Reading()
        await discord_reading.read_command(got, " is this <:kekw:5>? ", [], "discord-7", None)
        self.assertEqual(got.words, "is this :kekw:?")
        got = discord_reading.Reading()
        await discord_reading.read_chosen(got, self.message("The tide is out."), "why <:kekw:5>?", discord_reading.THEIR_OWN,
                                          "discord-7", None)
        self.assertEqual(got.words, "why :kekw:?")


class TestNoneIsLeftUndressed(unittest.TestCase):
    def test_each_notice_of_an_event(self):
        """Written with a stock emoji, for `dressed` to change."""
        source = (REPO / "discord_events.py").read_text(encoding="utf-8")
        for name in ("SHALL_I", "MADE", "BEGUN"):
            uses = re.findall(rf"[^\n]*\b{name}\b(?! = )[^\n]*", source)
            self.assertTrue(uses)
            for use in uses:
                self.assertIn(f"dressed({name}", use)


# Theirs are run where they are.
del AskCase, Reading, TurnCase

if __name__ == "__main__":
    unittest.main()
