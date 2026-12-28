"""Tests for his tables on Discord and the three games at them (plan 28, F36):
discord_table.py, tables.py and discord_parlour.py, on discord.py's own
messages, buttons and forms, down to what Discord is sent."""
import asyncio
import sqlite3
import unittest
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import bot_commands
import dice
import discord_cards
import discord_parlour
import discord_seals
import discord_table
import fritz_utils
import main_discord
import privacy
import scheduler
import tables
import tyria_map
from table_case import ANN, BOB, CABIN, CHANNEL, CY, KEEPER, MOD, SERVER, TableCase, no
from test_front_desk import KEY

HIS = "a spare key for the shed"
HILLS = tyria_map.Zone("Kessex Hills", "Kryta", (15, 25), (("Krait's Larder", 1, 2),))
AT = tyria_map.Somewhere(HILLS, "Krait's Larder", ("Caledon Forest", "Kessex Hills", "Lake Doric", "Lion's Arch"), b"a piece of the map")


class WhoCase(TableCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.asked = AsyncMock(return_value=HIS)
        for on, name, value in ((self.cog, "ask_for_a_game", self.asked),
                                (discord_parlour.WHO, "_asked", [one for one in discord_parlour.QUESTIONS if one != "What would you name a boat?"])):
            patched = patch.object(on, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    async def begun(self, *answers: tuple[int, str], minutes=5, dealt=False) -> int:
        await self.run_command("whoisfritz_slash", minutes=minutes)
        for who, said in answers:
            await self.answer(who, said)
        if dealt:
            # His is A, and then theirs as they came.
            with patch.object(dice.CHANCE, "sample", side_effect=lambda letters, many: list(letters)[:many]):
                await self.press("That's everybody")
        return self.up

    async def answer(self, who: int, said: str) -> None:
        await self.press("Answer", who)
        await self.fill_in(said, who=who)


class TestWhichOfYouIsFritz(WhoCase):
    async def test_a_whole_game(self):
        game = await self.begun((ANN, "The Leaky Bucket."), (BOB, "“Sea Biscuit”"))
        self.assertEqual(self.says(game)[2], "Answered: 2")
        self.assertNotIn("bucket", str(self.there), "nobody sees one before the others'")
        self.assertNotIn(HIS, str(self.there))
        with patch.object(dice.CHANCE, "sample", return_value=["B", "C", "A"]):
            await self.press("That's everybody")
        self.assertEqual(self.says(game)[2], f"**A**  sea biscuit\n**B**  {HIS}\n**C**  the leaky bucket", "all written alike")
        self.assertEqual(list(self.buttons(game)), ["A", "B", "C", "Show it"])
        self.assertNotIn("1001", str(self.there[game]["components"]), "nor who wrote it")
        await self.press("C", BOB)
        await self.press("A", CY)                           # who only looks on
        self.assertEqual(self.says(game)[3], "Guessed: 2")
        await self.press("B", ANN)                          # the last of those who answered
        said = self.says(game)
        self.assertEqual(said[0].split(" ", 2)[2], "Which of you was Fritz?")
        self.assertEqual(said[2], f"**A**  sea biscuit · <@{BOB}>, taken for me by 1\n**B**  {HIS} · **mine**\n"
                                  f"**C**  the leaky bucket · <@{ANN}>, taken for me by 1")
        self.assertEqual(said[3], f"Found me: <@{ANN}>")
        self.assertEqual(list(self.buttons(game)), ["Another"])
        self.assertIsNone(tables.next_end(), "nothing of it is kept")

    async def test_he_is_told_the_question_and_nothing_else(self):
        await self.begun((ANN, "The Leaky Bucket"), (BOB, "Sea Biscuit"), dealt=True)
        [call] = self.asked.await_args_list
        self.assertIn("What would you name a boat?", call.args[1])
        self.assertNotIn(str(ANN), call.args[1])

    async def test_he_doesn_t_give_himself_away(self):
        self.asked.side_effect = ["The household butler's pride, sir.", "x" * 121, "", "**Boaty_**\nWas that all right?"]
        await self.begun()
        self.assertEqual(self.asked.await_count, 3)
        self.assertIsNone(tables.next_end())
        self.assertEqual(self.there[self.up]["content"], discord_parlour.WhoIsFritz.AWAY)
        await self.begun()
        self.assertEqual(tables.there("who", SERVER, CHANNEL).state["his"], "boaty")

    async def test_where_he_can_t_think_there_is_no_game(self):
        self.asked.side_effect = partial(bot_commands.FritzCommands.ask_for_a_game, self.cog)
        with patch.object(self.cog, "_ask_apart", side_effect=ConnectionError("no model")), self.assertLogs("bot_adapters", "ERROR"):
            await self.begun()
        self.assertEqual(self.there[self.up]["content"], discord_parlour.WhoIsFritz.AWAY)
        self.assertIsNone(tables.next_end())

    async def test_what_somebody_wrote_is_words_alone(self):
        game = await self.begun((ANN, "**BIG** @everyone <@123456789012345678> [x](https://evil.example)"), (BOB, "b"), dealt=True)
        said = self.says(game)[2]
        for active in ("**big**", "@everyone", "<@123", "https://", " [x]("):
            self.assertNotIn(active, said)

    async def test_a_key_is_no_answer(self):
        game = await self.begun((ANN, KEY))
        self.assertEqual(self.told, [(ANN, discord_parlour.A_KEY)])
        self.assertEqual(self.says(game)[2], "Answered: 0")
        with sqlite3.connect(fritz_utils.SCHEDULE_DB) as conn:
            self.assertNotIn(KEY[:8].lower(), " ".join(conn.iterdump()).lower())

    async def test_a_better_one_takes_its_place(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        await self.press("Answer", ANN)
        [_, words] = self.forms[-1][1]["components"]
        self.assertEqual(words["component"]["value"], "one")
        await self.fill_in("three", who=ANN)
        self.assertEqual(self.says(game)[2], "Answered: 2")
        self.assertEqual(tables.there("who", SERVER).of("answer"), {f"discord-{ANN}": "three", f"discord-{BOB}": "two"})

    async def test_an_answer_that_comes_too_late(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        await self.press("Answer", CY)
        await self.press("That's everybody")
        await self.fill_in("three", who=CY, on=game)
        self.assertIn("had been read out", self.told[-1][1])
        self.assertNotIn("three", str(self.there[game]))

    async def test_only_so_many_answers(self):
        with patch.object(discord_parlour, "MOST", 2):
            game = await self.begun((ANN, "one"), (BOB, "two"), (CY, "three"))
            self.assertIn("as many as I can read out", self.told[-1][1])
            await self.answer(BOB, "four")
        self.assertEqual(self.says(game)[2], "Answered: 2")

    async def test_as_many_as_there_can_be_fit(self):
        self.bot._connection._messages = None
        game = await self.begun(*((2000 + n, "w" * 120) for n in range(discord_parlour.MOST)), dealt=True)
        self.assertEqual(len(self.buttons(game)), discord_parlour.MOST + 2)
        self.assertLess(sum(map(len, self.says(game))), 4000)
        await self.press("Show it")
        self.assertLess(sum(map(len, self.says(game))), 4000)

    async def test_guesses(self):
        game = await self.begun((ANN, "one"), (BOB, "two"), dealt=True)
        await self.press("B", ANN)
        self.assertEqual(self.told[-1], (ANN, "That one is your own."))
        await self.press("C", ANN)
        await self.press("A", ANN)          # another, as long as it lasts
        self.assertEqual(self.says(game)[3], "Guessed: 1")
        await self.press("A", BOB)
        self.assertEqual(self.says(game)[3], f"Found me: <@{ANN}>, <@{BOB}>")

    async def test_who_may_say_that_it_is_enough(self):
        for who, may in ((BOB, False), (KEEPER, False), (MOD, True), (ANN, True), (1, True)):
            with self.subTest(who=who):
                game = await self.begun((ANN, "one"), (BOB, "two"))
                await self.press("That's everybody", who)
                self.assertEqual("A" in self.buttons(game), may)
                if not may:
                    self.assertEqual(self.told[-1], (who, discord_parlour.NOT_YOURS))
                tables.clear(tables.there("who", SERVER).id)

    async def test_pressed_twice_it_is_enough_once(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        await self.press("That's everybody", ANN, MOD)
        self.assertIn("A", self.buttons(game), "the second didn't end what the first began")

    async def test_pressed_once_more_after_that_it_doesn_t_end_it(self):
        """By a phone that was slow to draw the card anew."""
        game = await self.begun((ANN, "one"), (BOB, "two"))
        was = self._message(game)
        await self.press("That's everybody")
        await self.press("That's everybody", was=was)
        self.assertIn("A", self.buttons(game))
        await self.press("Show it")
        self.assertEqual(list(self.buttons(game)), ["Another"])

    async def test_one_who_has_themselves_forgotten_while_it_is_read_out(self):
        game = await self.begun((ANN, "one"), (BOB, "two"), (CY, "three"))
        shows = discord_table.show

        async def meanwhile(*args, **more):
            await shows(*args, **more)
            tables.forget(f"discord-{CY}")
        with patch.object(discord_parlour, "show", meanwhile):
            await self.press("That's everybody")
        self.assertEqual(tables.export(f"discord-{CY}"), [], "nothing of theirs is kept again")
        await self.press("Show it")
        self.assertIn("Which of you was Fritz?", self.says(game)[0])
        self.assertNotIn("three", self.says(game)[2])

    async def test_it_goes_on_by_itself(self):
        game = await self.begun((ANN, "one"), (BOB, "two"), minutes=5)
        await self.later(299)
        self.assertIn("Answer", self.buttons(game))
        await self.later(1)
        self.assertIn("A", self.buttons(game))
        await self.later(300)
        self.assertEqual(self.says(game)[3], "Nobody found me. I am a little proud, and a little hurt.")

    async def test_with_one_alone_it_is_over(self):
        game = await self.begun((ANN, "one"))
        await self.later(300)
        self.assertIn("It takes two of you", self.says(game)[1])
        self.assertNotIn("one\n", self.says(game)[1])
        self.assertEqual((list(self.buttons(game)), tables.next_end()), (["Another"], None))

    async def test_another(self):
        game = await self.begun((ANN, "one"), minutes=7)
        await self.later(420)
        await self.press("Another", BOB)
        self.assertNotEqual(self.up, game)
        [new] = [tables.there("who", SERVER)]
        self.assertEqual((new.by, new.state["minutes"], list(self.buttons(game))), (f"discord-{BOB}", 7, ["Another"]))

    def test_the_questions(self):
        self.assertEqual(len(set(discord_parlour.QUESTIONS)), len(discord_parlour.QUESTIONS))
        who = discord_parlour.WhoIsFritz()
        asked = [who._question() for _ in range(120)]
        self.assertTrue(all(len(set(asked[at:at + 41])) == 41 for at in range(80)))

    def test_all_are_written_alike(self):
        for written, shown in (("The Dog.", "the dog"), ("“Oh—no…”", "oh-no..."), ("Wait...", "wait..."), ("  a\n b ", "a b"), ("It’s", "it's"),
                               ('"a" or "b"', '"a" or "b"'), ("Why?", "why?"), (".", "")):
            self.assertEqual(discord_parlour.alike(written), shown)


class TestATable(WhoCase):
    """What all of them have in common."""

    async def test_its_buttons_work_once_he_is_started_anew(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        self.started_anew()
        await self.press("That's everybody")
        self.assertIn("A", self.buttons(game))

    async def test_one_that_ended_while_he_was_away_is_ended_once_he_is_back(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        self.clock[0] += 5000
        with patch.object(discord_table, "CLOCK", discord_table._Clock()) as clock:
            clock.keep(self.bot)
            self.addCleanup(clock._keeping.cancel)
            for _ in range(200):
                if "A" in self.buttons(game):
                    break
                await asyncio.sleep(0.01)
        self.assertIn("A", self.buttons(game))

    async def test_a_new_one_that_ends_sooner_wakes_him(self):
        with patch.object(discord_table, "CLOCK", discord_table._Clock()) as clock:
            clock.keep(self.bot)
            self.addCleanup(clock._keeping.cancel)
            await asyncio.sleep(0.05)
            self.assertFalse(clock._keeping.done())
            game = await self.begun((ANN, "one"))
            self.clock[0] += 5000
            clock.moved()
            for _ in range(200):
                if "Another" in self.buttons(game):
                    break
                await asyncio.sleep(0.01)
        self.assertIn("Another", self.buttons(game))

    async def test_there_is_one_at_a_time_in_a_channel(self):
        game = await self.begun()
        await self.run_command("whoisfritz_slash", BOB, minutes=5)
        self.assertIn(f"https://discord.com/channels/{SERVER}/{CHANNEL}/{game}", self.told[-1][1])
        self.assertEqual(self.up, game)
        await self.run_command("whoisfritz_slash", BOB, channel=CABIN, minutes=5)
        self.assertNotEqual(self.up, game)

    async def test_when_it_is_over_at_the_latest(self):
        await self.begun((ANN, "one"), (BOB, "two"), minutes=5)
        for left in (600, 300):         # five for the answers, and five for the guesses
            await self.run_command("whoisfritz_slash", BOB, minutes=5)
            self.assertIn(f"It is over <t:{int(self.clock[0] + left)}:R> at the latest", self.told[-1][1])
            await self.press("That's everybody" if left == 600 else "Show it")

    async def test_nor_two_that_were_begun_at_once(self):
        thinks = asyncio.Event()

        async def slowly(*_):
            await thinks.wait()
            return HIS
        self.asked.side_effect = slowly
        both = [asyncio.create_task(self.run_command("whoisfritz_slash", who, minutes=5)) for who in (ANN, BOB)]
        await asyncio.sleep(0.05)
        thinks.set()
        await asyncio.gather(*both)
        self.assertEqual((self.told, len(self.there)), ([(BOB, "One is coming already.")], 1))

    async def test_where_he_can_t_see_the_channel_there_is_none(self):
        """He couldn't end it."""
        self.may = discord.Permissions(send_messages=True)
        for command in ("whoisfritz_slash", "initiative_slash"):
            await self.run_command(command, **({"minutes": 5} if "who" in command else {}))
            self.assertIn("View Channel", self.told[-1][1])
        self.assertEqual(self.there, {})

    async def test_a_button_of_one_that_is_over(self):
        await self.begun((ANN, "one"))
        tables.clear(tables.there("who", SERVER).id)        # and its card couldn't say so
        await self.press("Answer", BOB)
        self.assertEqual(self.told[-1], (BOB, discord_table.OVER))

    async def test_discord_doesn_t_answer_as_it_ends(self):
        game = await self.begun((ANN, "one"), (BOB, "two"))
        self.refuses = [ConnectionError(), no(discord.DiscordServerError, 503, 0)]
        with self.assertLogs("discord_table", "WARNING"):
            await self.later(300)
            await self.later(60)
        self.assertIn("Answer", self.buttons(game))
        await self.later(119)
        self.assertIn("Answer", self.buttons(game), "each time he waits longer")
        await self.later(1)
        self.assertIn("A", self.buttons(game))

    async def test_nor_for_a_whole_day(self):
        await self.begun((ANN, "one"))
        self.refuses = [ConnectionError()] * 100
        with self.assertLogs("discord_table", "WARNING"):
            for _ in range(40):
                await self.later(3600)
        self.assertIsNone(tables.next_end())

    async def test_one_that_was_put_off_as_it_ended_goes_on(self):
        """It was due as he looked, and somebody pressed before he came to it."""
        game = await self.begun((ANN, "one"), (BOB, "two"))
        await discord_table.CLOCK.end(tables.there("who", SERVER).id)
        self.assertIn("Answer", self.buttons(game))

    async def test_one_of_his_seals_was_deleted(self):
        """Discord refuses all of a message that has it on a button."""
        game = await self.begun((ANN, "one"))
        self.refuses = [discord.HTTPException(MagicMock(status=400, reason="Bad Request"), {
            "code": 50035, "message": "Invalid Form Body", "errors": {"components": {"_errors": [{"code": "X", "message": "Invalid emoji"}]}}})]
        with patch.dict(discord_seals._there, {"eye": "<:eye:123456789012345678>"}), self.assertLogs("discord_seals", "WARNING"):
            await self.later(300)
        self.assertEqual(list(self.buttons(game)), ["Another"])
        self.assertNotIn("123456789012345678", str(self.there[game]["components"]))

    async def test_its_message_was_deleted(self):
        game = await self.begun((ANN, "one"))
        del self.there[game]
        await self.later(300)
        self.assertIsNone(tables.next_end())

    async def test_what_goes_wrong_is_said_to_whoever_pressed(self):
        await self.begun()
        with patch.object(tables, "look", side_effect=sqlite3.OperationalError("database is locked")), self.assertLogs("bot_adapters", "ERROR"):
            await self.press("Answer", BOB)
        [(who, said)] = self.told
        self.assertEqual(who, BOB)
        self.assertNotIn("database", said)

    async def test_one_that_couldn_t_be_put_up_isn_t_kept(self):
        with patch.object(discord_table, "say", side_effect=no(discord.Forbidden, 403, 50001)), self.assertRaises(discord.Forbidden):
            await self.begun()
        self.assertIsNone(tables.next_end())

    def test_he_listens_to_them_from_the_start(self):
        self.assertIn(discord_table.Press, main_discord.client._connection._view_store._dynamic_items.values())
        self.assertEqual(sorted(discord_table.GAMES), ["almanac", "turns", "where", "who"])

    async def test_every_button_fits_in_what_discord_takes(self):
        most = discord_table.Press("almanac", 10 ** 18 - 1, "another", "w" * 24)
        self.assertLessEqual(len(most.custom_id), 100)
        self.assertTrue(discord_table.Press.__discord_ui_compiled_template__.fullmatch(most.custom_id))


class TestWhatIsKept(TableCase):
    def lay(self, by="discord-7", ends=10.0, **state) -> tables.Table:
        return tables.lay("who", 1, 2, by, state, ends)

    async def test_forgotten_and_exported(self):
        mine, theirs = self.lay(question="q"), self.lay("discord-8")
        for table in (mine, theirs):
            tables.sit(table.id, "discord-7", answer="one")
            tables.sit(table.id, "discord-8", answer="two")
        self.assertEqual(privacy.export_games("discord-7")["tables"], [
            {"kind": "who", "server": 1, "channel": 2, "yours": yours, "said": {"answer": "one"}} for yours in (True, False)])
        self.assertTrue(privacy.forget_games("discord-7"))
        self.assertEqual([(table.by, table.seats) for table in map(tables.look, (mine.id, theirs.id))],
                         [(by, {"discord-8": {"answer": "two"}}) for by in ("", "discord-8")])
        self.assertEqual(privacy.export_games("discord-7")["tables"], [])
        self.assertFalse(privacy.forget_games("discord-7"))

    async def test_what_one_says_stays_beside_what_they_said(self):
        table = self.lay()
        tables.sit(table.id, "discord-9", answer="a")
        tables.sit(table.id, "discord-7", answer="b")
        table = tables.sit(table.id, "discord-9", guess="B")
        self.assertEqual(list(table.seats.items()), [("discord-9", {"answer": "a", "guess": "B"}), ("discord-7", {"answer": "b"})])

    async def test_no_number_is_used_twice(self):
        first = self.lay()
        tables.sit(first.id, "discord-7", answer="a")
        tables.clear(first.id)
        self.assertNotEqual(self.lay().id, first.id)
        self.assertIsNone(tables.sit(first.id, "discord-7", answer="a"))
        self.assertEqual(tables.export("discord-8"), [])

    async def test_what_nobody_ended_goes_at_night(self):
        old, new = self.lay(ends=self.clock[0] - 31 * 86400), self.lay(ends=self.clock[0] - 86400)
        tables.sit(old.id, "discord-7", answer="a")
        manager = scheduler.ScheduleManager.__new__(scheduler.ScheduleManager)
        with patch.object(manager, "_wal_checkpoint"), patch.object(scheduler.traces, "tidy"), patch.object(scheduler.uploads, "sweep"):
            manager._nightly()
        self.assertEqual([tables.look(one.id) is not None for one in (old, new)], [False, True])


class TestWhereInTyria(TableCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        patched = patch.object(tyria_map, "somewhere", return_value=AT)
        patched.start()
        self.addCleanup(patched.stop)

    async def begun(self, minutes=3) -> int:
        await self.run_command("whereintyria_slash", cog=self.bot.get_cog("GW2Commands"), minutes=minutes)
        return self.up

    async def test_a_whole_game(self):
        game = await self.begun()
        self.assertEqual(self.there[game]["files"], {"where.jpg": AT.picture})
        self.assertEqual(list(self.buttons(game)), [*AT.among, "A hint", "Show it"])
        for told in ("Krait", "Kryta", '"zone"'):
            self.assertNotIn(told, str(self.there[game]["components"]), "nothing in it says which")
        await self.press("Lake Doric", ANN)
        await self.press("Kessex Hills", ANN)       # another guess
        await self.press("Lion's Arch", BOB)
        await self.press("A hint", CY)
        self.assertEqual(self.told[-1], (CY, "The ring is round *Krait's Larder*."))
        await self.press("Kessex Hills", CY)
        self.assertEqual({who for who, _ in self.told}, {ANN, BOB, CY}, "each alone")
        await self.press("Show it", ANN)
        said = self.says(game)
        self.assertTrue(said[0].endswith("Kessex Hills"))
        self.assertEqual(said[1:], ["The ring is round *Krait's Larder*, in Kryta, for levels 15 to 25.",
                                    f"Knew it: <@{ANN}>, <@{CY}> with the hint\nElsewhere: <@{BOB}>", "-# Map © ArenaNet"])
        self.assertEqual((self.there[game]["files"], tables.next_end()), ({"where.jpg": AT.picture}, None))

    async def test_it_ends_by_itself_though_he_was_started_anew(self):
        game = await self.begun(minutes=2)
        self.started_anew()
        await self.later(119)
        self.assertIn("Show it", self.buttons(game))
        await self.later(1)
        self.assertEqual(self.says(game)[2], "Nobody guessed.")
        self.assertEqual(self.there[game]["files"], {"where.jpg": AT.picture})

    async def test_where_he_may_put_up_no_picture_by_his_own_right(self):
        """Discord would refuse all of it, and nobody would be told."""
        self.server(*[discord.Permissions(view_channel=True, send_messages=True)] * 2)
        game = await self.begun()
        await self.later(180)
        self.assertTrue(self.says(game)[0].endswith("Kessex Hills"))
        self.assertEqual(self.there[game]["files"], {})

    async def test_only_so_that_they_end_it(self):
        game = await self.begun()
        await self.press("Show it", BOB)
        self.assertEqual(self.told, [(BOB, discord_parlour.NOT_YOURS)])
        self.assertIn("A hint", self.buttons(game))

    async def test_with_no_map_there_is_no_game(self):
        with patch.object(tyria_map, "somewhere", side_effect=tyria_map.NoMap("no answer")):
            await self.begun()
        self.assertEqual((self.there[self.up]["content"], tables.next_end()), (discord_parlour.WhereInTyria.NO_MAP, None))

    async def test_another_once_it_was_switched_off(self):
        game = await self.begun()
        await self.press("Show it")
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            await self.press("Another", BOB)
        self.assertEqual((self.up, self.told[-1]), (game, (BOB, "Guild Wars 2 is switched off here.")))
        await self.press("Another", BOB)
        self.assertNotEqual(self.up, game)


class TestTheOrderOfTurns(TableCase):
    async def begun(self, *joins: tuple[int, str, str]) -> int:
        await self.run_command("initiative_slash")
        for who, name, roll in joins:
            await self.join(who, name, roll)
        return self.up

    async def join(self, who: int, name: str, roll: str) -> None:
        await self.press("Join", who)
        await self.fill_in(name, roll, who=who)

    def order(self, on=None) -> list[str]:
        return self.says(on)[1].split("\n")

    async def test_who_is_next(self):
        await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"), (CY, "Goblin", "5"))
        self.assertEqual(self.order(), ["17 · Bob", "12 · Ann", "5 · Goblin"])
        await self.press("Begin")
        self.assertEqual(self.order()[0], "**➤ 17 · Bob**")
        self.assertTrue(self.says()[0].endswith("round 1"))
        for now, by in ((1, "Next turn"), (2, "Next turn"), (0, "Next turn"), (2, "Back"), (1, "Back")):
            await self.press(by)
            self.assertEqual([n for n, line in enumerate(self.order()) if "➤" in line], [now])
        self.assertTrue(self.says()[0].endswith("round 1"), "it went to the second, and back")
        await self.press("Back")
        await self.press("Back")
        self.assertIn("Begin", self.buttons(), "before the first turn there is none")

    async def test_of_two_alike(self):
        with patch.object(dice.CHANCE, "randint", side_effect=[14, 12, 15]):
            await self.begun((ANN, "Late", "15"), (ANN, "Quick", "+3"), (BOB, "Slow", "+3"), (CY, "Later", "+0"))
        self.assertEqual(self.order(), ["17 · Quick", "15 · Slow", "15 · Late", "15 · Later"])

    async def test_two_who_press_at_once_mean_the_same_turn(self):
        await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"), (CY, "Goblin", "5"))
        await self.press("Begin", ANN, BOB)
        self.assertIn("➤", self.order()[0])
        await self.press("Next turn", ANN, BOB, CY)
        self.assertIn("➤", self.order()[1])

    async def test_what_is_rolled(self):
        for asked, shows, came, adds in (("+3", [11], 14, 3), ("- 2", [11], 9, -2), ("−2", [11], 9, -2), ("17", [], 17, 0), ("", [8], 8, 0),
                                         ("1d20+3 adv", [4, 18], 21, 3), ("2d6+1d4", [1, 2, 3], 6, 0)):
            with self.subTest(asked), patch.object(dice.CHANCE, "randint", side_effect=shows):
                self.assertEqual(discord_parlour.Turns.rolled(asked)[:2], (came, adds))
        for asked in ("1d20; 1d4", "6d10>=8", "quick"):
            with self.subTest(asked), self.assertRaises(dice.Unreadable):
                discord_parlour.Turns.rolled(asked)

    async def test_what_can_t_be_read_is_said_to_them_alone(self):
        await self.begun((ANN, "Ann", "quick"))
        [(who, _)] = self.told
        self.assertEqual((who, self.order()), (ANN, ["Nobody is in it yet. Press *Join*."]))

    async def test_who_rolled_what_is_told_to_them(self):
        with patch.object(dice.CHANCE, "randint", side_effect=[11]):
            await self.begun((ANN, "**Ann**", "+3"))
        self.assertEqual(self.told, [(ANN, "\\*\\*Ann\\*\\*: 1d20 (11) + 3 = **14**")])

    async def test_only_those_who_are_in_it_press(self):
        await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"))
        await self.press("Begin", CY)
        self.assertEqual(self.told[-1], (CY, "That is for those who are in it."))
        await self.press("Begin", BOB)
        await self.press("End it", BOB)
        self.assertEqual(self.told[-1], (BOB, discord_parlour.NOT_YOURS))
        await self.press("End it", MOD)
        self.assertEqual((self.says()[1], self.buttons(), tables.next_end()), ("It is over, after 1 round.", {}, None))

    async def test_one_leaves_whose_turn_it_is(self):
        game = await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"), (BOB, "Wolf", "3"))
        await self.press("Begin")
        await self.press("Take out", BOB)
        [menu] = self.menu[1][0]["components"]
        self.assertEqual([one["label"] for one in menu["options"]], ["17 · Bob", "3 · Wolf"], "theirs alone")
        await self.choose(menu["options"][0]["value"])
        self.assertEqual(self.order(game), ["**➤ 12 · Ann**", "3 · Wolf"])
        await self.press("Take out", ANN, on=game)
        self.assertEqual(len(self.menu[1][0]["components"][0]["options"]), 2, "she began it")
        await self.press("Take out", CY, on=game)
        self.assertEqual(self.told[-1], (CY, "There is nobody of yours in it."))

    async def test_the_last_one_leaves(self):
        game = await self.begun((ANN, "Ann", "12"))
        await self.press("Begin")
        await self.press("Take out")
        await self.choose("1")
        self.assertEqual(self.order(game), ["Nobody is in it yet. Press *Join*."])
        self.assertEqual(list(self.buttons(game)), ["Join", "End it"])

    async def test_one_who_joins_later_has_a_place_in_it(self):
        await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"))
        await self.press("Begin")
        await self.press("Next turn")
        await self.join(CY, "Cy", "20")
        self.assertEqual(self.order(), ["20 · Cy", "17 · Bob", "**➤ 12 · Ann**"], "it is still her turn")

    async def test_asked_for_again_it_comes_down(self):
        game = await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"))
        await self.press("Begin")
        await self.run_command("initiative_slash", CY)
        self.assertEqual((game in self.there, self.up > game), (False, True))
        self.assertEqual(self.order()[0], "**➤ 17 · Bob**")
        await self.press("Next turn")
        self.assertIn("➤", self.order()[1])
        await self.later(12 * 3600)
        self.assertIn("I have put it away", self.says()[1], "it is the new one that is looked after")

    async def test_a_form_that_is_sent_once_it_came_down(self):
        game = await self.begun((ANN, "Ann", "12"))
        await self.press("Join", BOB)
        await self.run_command("initiative_slash", CY)
        await self.fill_in("Bob", "17", who=BOB, on=game)
        self.assertEqual((self.up > game, self.order()), (True, ["17 · Bob", "12 · Ann"]))
        self.assertEqual(self.told[-1], (BOB, "Bob: **17**"))

    async def test_asked_for_again_as_it_ends(self):
        game = await self.begun((ANN, "Ann", "12"))
        shows, coming = discord_table.show, []

        async def slowly(*args, **more):
            coming.append(asyncio.create_task(self.run_command("initiative_slash", BOB)))
            await asyncio.sleep(0.1)
            await shows(*args, **more)
        with patch.object(discord_parlour, "show", slowly):
            await self.press("End it")
        await coming[0]
        self.assertEqual(self.says(game)[1], "It is over.")
        self.assertEqual((self.up > game, self.order()), (True, ["Nobody is in it yet. Press *Join*."]))
        await self.join(BOB, "Bob", "17")
        self.assertEqual(self.order(), ["17 · Bob"])

    async def test_one_has_themselves_forgotten_whose_turn_it_is(self):
        for by, now in (("Next turn", "**➤ 10 · Cy**"), ("Back", "**➤ 20 · Ann**")):
            with self.subTest(by):
                game = await self.begun((ANN, "Ann", "20"), (BOB, "Bob", "15"), (CY, "Cy", "10"))
                await self.press("Begin")
                await self.press("Next turn")
                tables.forget(f"discord-{BOB}")
                await self.press(by)
                self.assertIn(now, self.order())
                self.assertTrue(self.says()[0].endswith("round 1"))
                await self.press("End it", on=game)

    async def test_and_somebody_joins_in_that_moment(self):
        await self.begun((ANN, "Ann", "20"), (BOB, "Bob", "15"), (CY, "Cy", "10"))
        await self.press("Begin")
        await self.press("Next turn")
        self.assertNotIn("15", str(tables.there("turns", SERVER).state), "what he rolled is his, and goes with him")
        tables.forget(f"discord-{BOB}")
        await self.join(MOD, "Mo", "12")
        await self.press("Next turn")
        self.assertEqual(self.order(), ["20 · Ann", "**➤ 12 · Mo**", "10 · Cy"])
        for _ in range(2):
            await self.press("Next turn")
        self.assertTrue(self.says()[0].endswith("round 2"))
        tables.forget(f"discord-{ANN}")
        await self.press("Back", CY)
        self.assertEqual((self.order(), self.says()[0].endswith("round 1")), (["12 · Mo", "**➤ 10 · Cy**"], True))

    async def test_only_so_many(self):
        with patch.object(discord_parlour.Turns, "MOST", 1):
            await self.begun((ANN, "Ann", "12"), (BOB, "Bob", "17"))
        self.assertEqual((self.told[-1], self.order()), ((BOB, discord_parlour.Turns.FULL), ["12 · Ann"]))

    async def test_as_many_as_there_can_be_fit(self):
        await self.run_command("initiative_slash")
        table = tables.there("turns", SERVER)
        tables.sit(table.id, f"discord-{ANN}", **{"in": [[n, "w" * 40, 100 + n, 0, ""] for n in range(24)]})
        await self.join(BOB, "Bob", "1")
        await self.join(CY, "Cy", "1")
        self.assertEqual(self.told[-1], (CY, discord_parlour.Turns.FULL))
        self.assertEqual(len(self.order()), 25)
        await self.press("Begin")
        self.assertLess(sum(map(len, self.says())), discord_cards.MOST_CHARS)

    async def test_it_is_put_away_after_half_a_day(self):
        game = await self.begun((ANN, "Ann", "12"))
        await self.later(11 * 3600)
        await self.press("Begin")
        await self.later(11 * 3600)
        self.assertIn("Next turn", self.buttons(game), "half a day after the last press")
        await self.later(3600)
        self.assertEqual((self.buttons(game), tables.next_end()), ({}, None))

    async def test_a_key_is_no_name(self):
        await self.begun((ANN, KEY, "12"), (ANN, "Ann", KEY))
        self.assertEqual(self.told, [(ANN, discord_parlour.A_KEY)] * 2)
        self.assertNotIn(KEY[:8], str(self.there))


if __name__ == "__main__":
    unittest.main()
