"""Tests for discord_games.py (plan 28, F31 to F33), on discord.py itself."""
import asyncio
import io
import unittest
from unittest.mock import patch

from PIL import Image

import dice
import discord_cards
import discord_games
import discord_pictures
from test_discord_cards import CardCase, _no
from test_front_desk import KEY


class GameCase(CardCase):
    def setUp(self):
        super().setUp()
        for lines in (discord_games._OF_A_20, discord_games._OF_A_1, discord_games._OF_A_ROLL):
            patcher = patch.object(lines, "NOW_AND_THEN", 0)
            patcher.start()
            self.addCleanup(patcher.stop)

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
        with patch.object(dice.CHANCE, "randint", side_effect=[8, 9]):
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


if __name__ == "__main__":
    unittest.main()
