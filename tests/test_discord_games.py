"""Tests for discord_games.py (plan 28, F31 to F33), on discord.py itself."""
import asyncio
import contextlib
import io
import itertools
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import bot_commands
import cards
import daily_lock
import dice
import discord_cards
import discord_games
import discord_pictures
import discord_seals
import fritz_utils
from test_discord_cards import CardCase, _no
from test_front_desk import KEY


class GameCase(CardCase):
    def setUp(self):
        super().setUp()
        for lines in (discord_games._OF_A_20, discord_games._OF_A_1, discord_games._OF_A_ROLL):
            patcher = patch.object(lines, "NOW_AND_THEN", 0)
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def the_first_edit_is_slow(self):
        """So that one that didn't wait for it would be written over."""
        real, slow = discord_cards.Up._show, [0.1, 0]

        async def show(up, view):
            await asyncio.sleep(slow.pop(0) if slow else 0)
            await real(up, view)
        with patch.object(discord_cards.Up, "_show", show):
            yield

    def pressable(self, label):
        [one] = [one for one in self.to_press() if one.get("label") == label]
        return one


class TestTheLines(unittest.TestCase):
    def test_one_time_in_five_and_never_the_same_twice_running(self):
        lines = discord_games._Lines("a", "b", "c")
        said = [lines.one() for _ in range(5000)]
        spoken = [line for line in said if line]
        self.assertTrue(850 < len(spoken) < 1150, len(spoken))       # five deviations of it
        self.assertEqual(set(spoken), {"a", "b", "c"})
        self.assertFalse(any(one == other for one, other in zip(spoken, spoken[1:])))


class TestRoll(GameCase):
    async def roll(self, *shows, **asked):
        with patch.object(dice.CHANCE, "randint", side_effect=shows):
            await self.cog.roll_slash.callback(self.cog, self.interaction(), **asked)

    async def again(self, *shows, who="7"):
        with patch.object(dice.CHANCE, "randint", side_effect=shows):
            await self.press(self.pressable("Again"), who=who)

    async def test_every_die_is_shown(self):
        await self.roll(4, 18, 5, what="1d20+7 adv; 1d8+4 slashing")
        self.assertEqual(self.requests, ["POST callback"])
        self.assertEqual(self.says(), ["## 🎲 sam rolls", "2d20kh1 (~~4~~, 18) + 7 = **25**\nslashing: 1d8 (5) + 4 = **9**"])
        [box] = self.under[-1]
        [picture] = box["components"][1]["items"]
        self.assertEqual(picture["description"], "Dice that show 4, which doesn't count, 18, 5")
        self.assertEqual(Image.open(io.BytesIO(self.carried[0])).size[0], discord_pictures.WIDE)
        self.assertFalse(self.screen[0]["alone"])

    async def test_again_adds_a_line(self):
        await self.roll(3)
        self.assertEqual(self.says()[1:], ["1d20 (3) = **3**"])
        await self.again(20)
        self.assertEqual(self.requests[-2:], ["POST callback", "PATCH @original"])
        self.assertEqual(self.says()[1:], ["1d20 (3) = **3**", "1d20 (20) = **20** · a natural 20"])
        self.assertIn("Dice that show 20", str(self.under[-1]), "the dice of the last")
        self.assertEqual(len(self.carried), 1)

    async def test_pressed_twice_at_once_both_stand(self):
        await self.roll(3)
        with patch.object(dice.CHANCE, "randint", side_effect=[8, 9]), self.the_first_edit_is_slow():
            button = self.pressable("Again")
            await asyncio.gather(self.press(button), self.press(button))
        self.assertEqual(sorted(self.says()[1:]), ["1d20 (3) = **3**", "1d20 (8) = **8**", "1d20 (9) = **9**"])

    async def test_a_full_card_stays_and_another_begins(self):
        with patch.object(discord_games.Rolls, "MOST", 2):
            await self.roll(3)
            await self.again(4)
            full = self.says()
            await self.again(5)
        changed, new = self.under[-2:]
        self.assertEqual((self.says(changed), self.to_press(changed)), (full, []))
        self.assertEqual(self.says(new)[1:], ["1d20 (5) = **5**"])
        self.assertEqual(self.requests[-3:], ["POST callback", "PATCH @original", "POST t"])
        await self.again(6)
        self.assertEqual(self.says()[1:], ["1d20 (5) = **5**", "1d20 (6) = **6**"])

    async def test_many_long_ones_begin_another_too(self):
        await self.roll(*[4] * 100, what="100d6")
        for _ in range(9):
            await self.again(*[4] * 100)
        self.assertEqual(self.requests.count("POST t"), 1, "nine are on the first")
        self.assertTrue(all(sum(map(len, self.says(under))) < discord_cards.MOST_CHARS for under in self.under if under))

    async def test_somebody_elses_dice(self):
        await self.roll(3)
        await self.again(who="8")
        self.assertEqual(self.screen[-1], self.shown(discord_games.linked(discord_games.Rolls.NOT_YOURS), alone=True))
        self.assertEqual(self.says(self.under[0])[1:], ["1d20 (3) = **3**"])

    async def test_what_can_t_be_read_is_said_to_them_alone(self):
        await self.roll(what="two `dice`")
        self.assertEqual(self.screen, [self.shown("I can make nothing of `two 'dice'`.", alone=True)])
        self.assertEqual(self.under, [None])

    async def test_a_key_is_not_put_up(self):
        await self.roll(what=f"1d20 {KEY}")
        self.assertNotIn(KEY[:8], str(self.screen))
        self.assertTrue(self.screen[0]["alone"])

    async def test_what_they_call_a_roll_is_words_alone(self):
        await self.roll(3, what="1d20 a **big** @everyone [x](https://evil.example)")
        said = self.says()[1]
        self.assertNotIn("**big**", said)
        self.assertNotIn("@everyone", said)
        self.assertNotIn("://", said)
        self.assertIn("\\[x]", said)

    async def test_too_many_thrown_again_this_time(self):
        await self.roll(6, what="1d6rr<6")
        button = self.pressable("Again")
        with patch.object(dice, "THROWN_MAX", 3), patch.object(dice.CHANCE, "randint", return_value=1):
            await self.press(button)
        self.assertIn("more than 3 throws", self.screen[-1]["says"])
        self.assertTrue(self.screen[-1]["alone"])
        with patch.object(dice.CHANCE, "randint", return_value=6):
            await self.press(button)
        self.assertEqual(self.says()[1:], ["1d6rr<6 (6) = **6**"] * 2)

    async def test_many_dice_have_no_picture_but_for_a_natural_20(self):
        await self.roll(*[3] * 7, what="7d6")
        self.assertEqual(self.carried, [])
        await self.roll(20, *[3] * 7, what="1d20;7d6")
        self.assertIn("Dice that show 20", str(self.under[-1]))
        await self.roll(-1, 0, 1, what="3dF")
        self.assertIn("Dice that show −, 0, +", str(self.under[-1]))

    async def test_dice_that_can_t_be_drawn_are_rolled(self):
        with patch.object(discord_pictures, "dice", side_effect=OSError("no font")), self.assertLogs("discord_games", "WARNING"):
            await self.roll(3)
        self.assertEqual((self.says()[1:], self.carried), (["1d20 (3) = **3**"], []))

    async def test_refused_as_a_card_it_goes_up_in_words(self):
        self.refuses.append(_no())
        with self.assertLogs("discord_cards", "WARNING"):
            await self.roll(3)
        self.assertEqual(self.screen[-1]["says"], "**🎲 sam rolls**\n\n1d20 (3) = **3**")

    async def test_what_he_remarks(self):
        for shows, lines in ((20, discord_games._OF_A_20), (1, discord_games._OF_A_1), (7, discord_games._OF_A_ROLL)):
            with self.subTest(shows), patch.object(lines, "NOW_AND_THEN", 1):
                await self.roll(shows)
                self.assertIn(self.says()[1].split("\n-# ")[1], lines._lines)


class TestHand(GameCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        kept = patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db"))
        kept.start()
        self.addCleanup(kept.stop)

    def stack(self, *next_ones):
        with cards._decks() as conn:
            cards._keep(conn, "discord-7", cards.Deck(list(reversed(next_ones))))

    async def draw(self, num_cards):
        with patch.object(bot_commands.METRICS, "increment") as counted:
            await self.cog.draw_slash.callback(self.cog, self.interaction(), num_cards=num_cards)
        self.assertIn("discord_commands.draw", [call.args[0] for call in counted.call_args_list])

    async def test_a_hand(self):
        self.stack("7 of Clubs", "Queen of Hearts", "Red Joker", "2 of Spades")
        await self.draw(3)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        heading, named, comes_to, foot = self.says()
        self.assertEqual((heading, named, foot), ("## 🃏 sam draws 3 cards", "7 of Clubs · **Queen of Hearts** · Red Joker",
                                                  "-# 1 left in the deck"))
        self.assertRegex(comes_to, r"^\*\*Total number of Successes: 1\*\*\nQueen of Hearts! Add your charm to the number of "
                                   r"successes!\n1 failure\. .")
        [picture] = self.under[-1][0]["components"][1]["items"]
        self.assertEqual(picture["description"], "7 of Clubs, Queen of Hearts, Red Joker")
        self.assertEqual(Image.open(io.BytesIO(self.carried[0])).size[0], discord_pictures.WIDE)
        self.assertFalse(self.screen[0]["alone"])

    async def test_one_more_goes_into_the_same_hand(self):
        self.stack("Red Joker", "Ace of Spades", "2 of Spades")
        await self.draw(1)
        sorry = self.says()[2].split("\n")[-1]
        await self.press(self.pressable("Draw one more"))
        self.assertEqual(self.requests[-2:], ["POST callback", "PATCH @original"])
        heading, named, comes_to, foot = self.says()
        self.assertEqual((heading, named, foot), ("## 🃏 sam draws 2 cards", "Red Joker · **Ace of Spades**", "-# 1 left in the deck"))
        self.assertEqual(comes_to, f"**Total number of Successes: 1**\n{sorry}", "he says the same of the same failure")
        self.assertIn("Red Joker, Ace of Spades", str(self.under[-1]))

    async def test_a_deck_that_runs_out(self):
        self.stack("3 of Spades")
        await self.draw(1)
        self.assertEqual((self.says()[1], self.says()[-1]), ("3 of Spades · _a new deck_", "-# 54 left in the deck"))
        await self.press(self.pressable("Draw one more"))
        self.assertRegex(self.says()[1], r"^3 of Spades · _a new deck_ · \S.* of \S+$|Joker$")
        self.assertEqual(self.says()[-1], "-# 53 left in the deck")

    async def test_reshuffling_takes_nothing_out_of_it(self):
        self.stack("3 of Spades", "4 of Spades")
        await self.draw(1)
        for _ in range(2):
            await self.press(self.pressable("Reshuffle"))
            self.assertEqual((self.says()[1], self.says()[-1]), ("3 of Spades · _a new deck_", "-# 54 left in the deck"))
        with cards._decks() as conn:
            self.assertEqual(len(cards._kept(conn, "discord-7").cards), 54)

    async def test_one_card_a_press_however_fast(self):
        self.stack(*[f"{n} of Spades" for n in range(2, 10)])
        await self.draw(1)
        button = self.pressable("Draw one more")
        with self.the_first_edit_is_slow():
            await asyncio.gather(*(self.press(button) for _ in range(3)))
        self.assertEqual(self.says()[1], "2 of Spades · 3 of Spades · 4 of Spades · 5 of Spades")

    async def test_a_hand_grows_to_a_deck(self):
        await self.draw(40)
        with patch.object(discord_games.Hand, "MOST", 41):
            await self.press(self.pressable("Draw one more"))
            self.assertEqual([one["label"] for one in self.to_press()], ["Reshuffle"])
        self.assertEqual(self.says()[0], "## 🃏 sam draws 41 cards")

    async def test_a_whole_deck_goes_up_as_a_card(self):
        hand = discord_games.Hand(cards.draw(54, "discord-7"), "discord-7", 7, "S" * 32)
        self.assertIsNotNone(discord_cards._as_card(hand, hand.rows()))

    async def test_nobody_else_draws_from_it(self):
        await self.draw(1)
        await self.press(self.pressable("Draw one more"), who="8")
        self.assertEqual(self.screen[-1], self.shown(discord_games.linked(discord_games.Hand.NOT_YOURS), alone=True))
        self.assertIn("53 cards", cards.get_remaining_card_number("discord-7"))

    async def test_a_draw_that_fails_says_so(self):
        await self.draw(1)
        with patch.object(cards, "_keep", side_effect=sqlite3.OperationalError("disk full")), self.assertLogs("bot_adapters", "ERROR"):
            await self.press(self.pressable("Draw one more"))
        self.assertTrue(self.screen[-1]["alone"])
        self.assertIn("53 cards", cards.get_remaining_card_number("discord-7"))


class TestLock(GameCase):
    ANSWER = ("bell", "eye", "quill", "watch")

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db")),
                        patch.object(daily_lock._CHANCE, "sample", return_value=list(self.ANSWER)),
                        patch.object(discord_games._OF_ONE_OPENED, "NOW_AND_THEN", 0),
                        patch.object(discord_games._OF_ONE_SHUT, "NOW_AND_THEN", 0)):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def lock(self, server=True):
        await self.cog.lock_slash.callback(self.cog, self.interaction(server=server))

    async def attempt(self, *sigils):
        for one in sigils:
            await self.press(self.pressable(discord_games._NAMED[one]))
        await self.press(self.pressable("Try it"))

    def off(self):
        return [one["label"] for one in self.to_press() if one.get("disabled")]

    async def test_at_first(self):
        await self.lock()
        self.assertTrue(self.screen[0]["alone"])
        heading, rules, row, foot = self.says()
        self.assertEqual((heading, rules, row), ("## 🗝️ The day's lock", discord_games._RULES, "▫️ ▫️ ▫️ ▫️"))
        self.assertRegex(foot, r"^-# Try 1 of 7 · another <t:\d+:R>$")
        self.assertEqual([one["label"] for one in self.to_press()],
                         ["Watch", "Bell", "Eye", "Quill", "Key", "Compass", "Blade", "Try it", "Take one back"])
        self.assertEqual(self.off(), ["Try it", "Take one back"])

    async def test_four_are_picked_and_one_taken_back(self):
        await self.lock()
        for one in ("Bell", "Blade"):
            await self.press(self.pressable(one))
        self.assertEqual((self.says()[2], self.off()), ("🔔 🗡️ ▫️ ▫️", ["Bell", "Blade", "Try it"]))
        await self.press(self.pressable("Take one back"))
        self.assertEqual(self.says()[2], "🔔 ▫️ ▫️ ▫️")
        for one in ("Eye", "Watch", "Quill"):
            await self.press(self.pressable(one))
        self.assertEqual(self.off(), ["Watch", "Bell", "Eye", "Quill", "Key", "Compass", "Blade"])
        self.assertEqual(daily_lock.look("discord-7").tries, (), "nothing is tried before they say so")

    async def test_one_sigil_pressed_twice_at_once_is_picked_once(self):
        await self.lock()
        button = self.pressable("Bell")
        await asyncio.gather(self.press(button), self.press(button))
        self.assertEqual(self.says()[2], "🔔 ▫️ ▫️ ▫️")

    async def test_refused_as_a_card_it_is_still_theirs_alone(self):
        self.refuses += [None, _no()]
        with self.assertLogs("discord_cards", "WARNING"):
            await self.lock()
        self.assertIn("**🗝️ The day's lock**", self.screen[-1]["says"])
        await self.press(self.pressable("Bell"))
        self.assertEqual(self.requests[-1], "POST t")
        self.assertTrue(self.screen[-1]["alone"])

    async def test_a_try_and_the_one_that_opens_it(self):
        await self.lock()
        await self.attempt("bell", "quill", "memory", "blade")
        _, tried, row, foot = self.says()
        self.assertEqual((tried, row), ("🔔 🖋️ 🗝️ 🗡️ 1 in place, 1 elsewhere", "▫️ ▫️ ▫️ ▫️"))
        self.assertIn("Try 2 of 7", foot)
        await self.attempt(*self.ANSWER)
        _, tried, opens, foot = self.says()
        self.assertEqual(tried.split("\n")[1], "🔔 🔍 🖋️ ⏳ 4 in place, 0 elsewhere")
        self.assertEqual(opens, "**It opens**, on the second try of seven.")
        self.assertNotIn("Try", foot)
        self.assertEqual([one["label"] for one in self.to_press()], ["Show the room"])

    async def test_the_room_is_told_nothing_of_how(self):
        await self.lock()
        await self.attempt(*self.ANSWER)
        button = self.pressable("Show the room")
        await self.press(button)
        self.assertEqual(self.requests[-3:], ["POST callback", "PATCH @original", "POST t"])
        shown = self.screen[-1]
        self.assertFalse(shown["alone"])
        # Their name in the server, made safe.
        self.assertRegex(shown["says"], r"^🗝️ \*\*Sam \\\*\\\[the\].*\*\* opened the day's lock on the first try of seven\. ")
        self.assertFalse(any(mark in shown["says"] for mark in ("🔔", "🔍", "🖋️", "⏳")))
        self.assertEqual(self.to_press(self.under[-2]), [])
        seen = len(self.screen)
        await self.press(button)
        self.assertEqual(len(self.screen), seen, "shown once")

    async def test_seven_that_don_t(self):
        others = [one for one in itertools.permutations(self.ANSWER) if one != self.ANSWER][:7]
        for one in others[:6]:
            daily_lock.attempt("discord-7", daily_lock.look("discord-7").day, one)
        await self.lock()
        self.assertIn("Try 7 of 7", self.says()[-1])
        await self.attempt(*others[6])
        self.assertEqual(self.says()[2], "**It stays shut.** It was 🔔 🔍 🖋️ ⏳")
        await self.press(self.pressable("Show the room"))
        self.assertIn("** left the day's lock as shut as it was", self.screen[-1]["says"])

    async def test_asked_for_again_it_is_where_it_was(self):
        await self.lock()
        await self.attempt("bell", "quill", "memory", "blade")
        said = self.says()
        await self.lock()
        self.assertEqual(self.says(), said)
        await self.attempt(*self.ANSWER)
        await self.lock(server=False)
        self.assertIn("**It opens**", self.says()[2])
        self.assertEqual(self.to_press(), [], "there is no room to show")

    async def test_the_same_try_again_costs_nothing(self):
        await self.lock()
        for _ in range(2):
            await self.attempt("bell", "quill", "memory", "blade")
        self.assertIn("You tried that before", self.says()[2])
        self.assertIn("Try 2 of 7", self.says()[-1])
        await self.press(self.pressable("Bell"))
        await self.attempt("eye", "watch", "blade")
        self.assertNotIn("before", self.says()[2])

    async def test_pressed_twice_at_once_it_is_tried_once(self):
        await self.lock()
        for one in ("Bell", "Quill", "Key", "Blade"):
            await self.press(self.pressable(one))
        button = self.pressable("Try it")
        await asyncio.gather(self.press(button), self.press(button))
        self.assertEqual(len(daily_lock.look("discord-7").tries), 1)
        self.assertNotIn("before", self.says()[2])

    async def test_every_state_goes_up_as_a_card(self):
        game = daily_lock.Game("2026-12-27", self.ANSWER, tuple(itertools.permutations(self.ANSWER))[1:7])
        with patch.dict(discord_seals._there, {one: f"<:{one}_12:{10 ** 18}>" for one in discord_seals.STOCK}):
            lock = discord_games.Lock(game, "discord-7", 7, "S" * 32, in_a_room=True)
            self.assertIsNotNone(discord_cards._as_card(lock, lock.rows()))


if __name__ == "__main__":
    unittest.main()
