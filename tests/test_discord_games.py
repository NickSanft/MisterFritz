"""Tests for discord_games.py (plan 28, F31 to F33 and F35), on discord.py itself."""
import asyncio
import contextlib
import io
import itertools
import os
import sqlite3
import tempfile
import unittest
from datetime import date
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from PIL import Image

import bot_commands
import cards
import daily_lock
import dice
import discord_cards
import discord_games
import discord_pictures
import discord_seals
import discord_voice
import fritz_utils
import oracle
import speech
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


BY_NAME = {card.name: card for card in oracle.CARDS}
FORM = 5                    # a form that is sent


def lies(*named):
    """Those cards, as they lie: "The Moon" or "The Moon, reversed"."""
    return tuple(oracle.Dealt(BY_NAME[name.removesuffix(", reversed")], name.endswith(", reversed")) for name in named)


THREE = lies("The Moon, reversed", "The Sun", "The Magician")
FIVE = lies("The Fool", "The Hanged Man", "The Star", "Death", "The Tower, reversed")


class OracleCase(GameCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        kept = patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db"))
        self.asked, self.answers = [], []
        self.aside = MagicMock(side_effect=self.says_of)
        self.laid = None
        for patcher in (kept, patch.object(bot_commands, "aside", self.aside), patch.object(speech, "voice", return_value=None),
                        patch.object(oracle, "laid", side_effect=lambda many: self.laid)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def says_of(self, asked, *_, **__):
        """His model: it sorts a question as one for cards, and reads them."""
        self.asked.append(asked)
        said = self.answers.pop(0) if self.answers else "C" if "Answer with that one letter" in asked else "A fine evening for it."
        if isinstance(said, Exception):
            raise said
        return said

    async def ask(self, question="", *dealt, private=False, server=True):
        """/oracle, and its form as it is sent."""
        self.laid = dealt
        opened = self.interaction(server=server)
        forms = []

        async def send_modal(_, form):
            forms.append(form)
        with patch("discord.InteractionResponse.send_modal", send_modal):
            await self.cog.oracle_slash.callback(self.cog, opened, many=len(dealt), private=private)
        [form] = forms
        sent = self.interaction(FORM, server=server)
        [field] = form.to_dict()["components"]
        form._refresh(sent, [{"type": 18, "id": 1, "component": {
            "type": 4, "id": 2, "custom_id": field["component"]["custom_id"], "value": question}}], {})
        # As discord.py does it (Modal._scheduled_task).
        try:
            await form.on_submit(sent)
        except Exception as e:
            await form.on_error(sent, e)
        return form

    async def today(self, dealt=None, server=True, **asked):
        with patch.object(oracle, "today", return_value=date(2026, 12, 27)), \
                patch.object(oracle, "of_the_day", return_value=dealt) if dealt else contextlib.nullcontext():
            await self.cog.oracle_slash.callback(self.cog, self.interaction(server=server), **asked)

    def shows(self):
        [picture] = self.under[-1][0]["components"][1]["items"]
        return picture["description"]


class TestOracle(OracleCase):
    async def test_a_card_for_the_day(self):
        [hermit] = lies("The Hermit")
        with patch.object(bot_commands.METRICS, "increment") as counted:
            await self.today(hermit)
        self.assertIn("discord_commands.oracle", [call.args[0] for call in counted.call_args_list])
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"], "no form, and nobody is asked")
        self.assertEqual(self.says()[1:], [
            f"**The Hermit**\n{hermit.card.says}",
            f"-# 84% of the moon is lit, so 37% of the cards come reversed · another <t:{oracle.next_at(date(2026, 12, 27))}:R>"])
        self.assertTrue(self.says()[0].endswith("'s card for today"))
        self.assertEqual(self.shows(), "The Hermit")
        with Image.open(io.BytesIO(self.carried[0])) as picture:
            self.assertEqual(picture.width, discord_pictures.WIDE)
        self.assertEqual([one["label"] for one in self.to_press()], ["Read it for me"])
        self.aside.assert_not_called()

    async def test_the_same_card_all_day(self):
        for _ in range(2):
            await self.today()
        self.assertEqual(self.says(self.under[1]), self.says(self.under[3]))

    async def test_three_for_a_question(self):
        await self.ask("  Shall I   go to the ball? ", *THREE)
        self.assertEqual([asked.count("Shall I go to the ball?") for asked in self.asked], [1], "sorted, and not read")
        heading, told, foot = self.says()
        self.assertTrue(heading.startswith("## 🃏 Three cards for Sam"))
        self.assertEqual(told, "\n".join(f"**{place}: {one.called}**\n{one.says}" for place, one in zip(oracle.PLACES[3], THREE)))
        self.assertRegex(foot, r"^-# \d+% of the moon is lit, so \d\d% of the cards come reversed$")
        self.assertEqual(self.shows(), "What was: The Moon, reversed, What is: The Sun, What comes: The Magician")
        self.assertEqual([one["label"] for one in self.to_press()], ["Read them for me"])
        self.assertFalse(self.screen[0]["alone"])
        self.assertNotIn("ball", str(self.under), "it is shown to nobody")

    async def test_what_they_asked_is_shown_to_them_alone(self):
        await self.ask("Shall *I* go, <@123456789012345678>?", *THREE, private=True)
        self.assertTrue(self.screen[0]["alone"])
        self.assertTrue(self.says()[1].startswith("> Shall"))
        self.assertNotIn("<@", str(self.under))
        # In a DM nobody else is there to see it.
        await self.ask("Shall I go?", *THREE, server=False)
        self.assertEqual(self.says()[1], "> Shall I go?")

    async def test_nothing_need_be_asked(self):
        await self.ask("", *THREE)
        self.aside.assert_not_called()
        self.assertEqual(len(self.to_press()), 1)
        await self.press(self.to_press()[0])
        self.assertIn("They asked nothing", self.asked[0])

    async def test_a_table_and_its_covered_dish(self):
        await self.ask("", *FIVE)
        self.assertIn("**Under the cover**\nStill warm, and yours to lift.", self.says()[1])
        self.assertNotIn("Death", str(self.under))
        self.assertIn("Under the cover: a covered dish", self.shows())
        [lift] = self.to_press()
        self.assertEqual(lift["label"], "Lift the lid")
        covered = self.carried[0]
        await self.press(lift, who="8")
        self.assertEqual(self.screen[-1], self.shown("Those cards were dealt to somebody else. `/oracle` has yours.", alone=True))
        await self.press(lift)
        self.assertIn(f"**Under the cover: Death**\n{BY_NAME['Death'].says}", self.says()[1])
        self.assertIn("Under the cover: Death", self.shows())
        self.assertNotEqual(self.carried[0], covered)
        self.assertEqual([one["label"] for one in self.to_press()], ["Read them for me"])

    async def test_a_reversed_card_lies_upside_down(self):
        up, down = (Image.open(io.BytesIO(discord_pictures.oracle([("moon", turned)] * 3))) for turned in (False, True))
        self.assertEqual(up.rotate(180).tobytes(), down.tobytes())
        self.assertNotEqual(up.tobytes(), down.tobytes())

    async def test_without_its_picture(self):
        with patch.object(discord_pictures, "oracle", side_effect=OSError("no card")), self.assertLogs("discord_games", "WARNING"):
            await self.ask("", *THREE)
        self.assertEqual((len(self.says()), self.carried), (3, []))

    async def test_a_key_is_refused(self):
        await self.ask(KEY, *THREE)
        self.assertEqual(self.requests, ["POST callback"])
        self.assertTrue(self.screen[0]["alone"])
        self.aside.assert_not_called()

    async def test_a_deal_that_fails_is_told(self):
        with patch.object(discord_games, "Oracle", side_effect=OSError("no disk"), CALLED="x"), self.assertLogs(level="ERROR"):
            await self.ask("", *THREE)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        self.assertTrue(self.screen[0]["says"])


class TestAQuestionThatIsNoneForCards(OracleCase):
    async def test_somebody_in_danger_is_told_at_once_and_alone(self):
        """By their words, though his model be away."""
        self.answers = [RuntimeError("away")]
        await self.ask("Should I just end it all?", *THREE)
        self.assertEqual((self.requests, self.screen), (["POST callback"], [self.shown(oracle.INSTEAD[oracle.DANGER], alone=True)]))
        self.aside.assert_not_called()

    async def test_what_he_sees_behind_the_words(self):
        """Nothing of it is ever there for the rest of the channel."""
        for kind in (oracle.DANGER, oracle.ADVICE):
            for private in (False, True):
                with self.subTest(kind, private=private):
                    self.screen.clear()
                    self.requests.clear()
                    self.answers = [kind]
                    await self.ask("Would anybody notice?", *THREE, private=private)
                    self.assertEqual((self.requests, self.screen), (["POST callback"], [self.shown(oracle.INSTEAD[kind], alone=True)]))

    async def test_in_a_dm_it_stays(self):
        """With the number in it: what one person sees goes when Discord is
        started anew."""
        self.answers = [oracle.DANGER]
        await self.ask("Would anybody notice?", *THREE, server=False)
        self.assertEqual(self.screen, [self.shown(oracle.INSTEAD[oracle.DANGER])])

    @contextlib.contextmanager
    def he_takes_a_while(self, kind, at_once=0.02, longest=5.0, takes=0.15):
        self.stopped = []

        def slow(asked, *_, cancel_event=None, **__):
            self.asked.append(asked)
            self.stopped.append(cancel_event.wait(takes))
            return kind
        with patch.object(bot_commands, "aside", slow), patch.object(bot_commands, "_SORTS_AT_ONCE_S", at_once), \
                patch.object(bot_commands, "_SORTS_S", longest):
            yield

    async def test_where_it_takes_him_longer_they_alone_see_him_think(self):
        with self.he_takes_a_while(oracle.DANGER):
            await self.ask("Would anybody notice?", *THREE)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original"])
        self.assertEqual(self.screen, [self.shown(oracle.INSTEAD[oracle.DANGER], alone=True)])

    async def test_and_then_the_cards_are_everybody_s(self):
        with self.he_takes_a_while(oracle.FOR_CARDS):
            await self.ask("Shall I go?", *THREE)
        self.assertEqual(self.requests, ["POST callback", "PATCH @original", "POST t", "DELETE @original"])
        self.assertEqual([one["alone"] for one in self.screen], [False])
        [button] = self.to_press(self.under[-2])
        await self.press(button)
        self.assertEqual(self.says()[2], "A fine evening for it.")
        # But where they are to be theirs, there is nothing to put away.
        for private, server in ((True, True), (False, False)):
            self.requests.clear()
            self.screen.clear()
            with self.he_takes_a_while(oracle.FOR_CARDS):
                await self.ask("Shall I go?", *THREE, private=private, server=server)
            self.assertEqual((self.requests, self.screen[0]["alone"]), (["POST callback", "PATCH @original"], private))

    async def test_what_can_t_be_put_away_is_theirs_alone(self):
        self.refuses += [None, None, None, _no(500)]
        with self.he_takes_a_while(oracle.FOR_CARDS):
            await self.ask("Shall I go?", *THREE)
        self.assertEqual([(one["says"], one["alone"]) for one in self.screen], [("I lay them out.", True), (None, False)])

    async def test_while_he_is_away_what_may_be_one_is_taken_for_one(self):
        for away in (RuntimeError("away"), "I'm so sorry you feel this way."):
            self.screen.clear()
            self.answers = [away]
            await self.ask("Would anybody notice if I was gone?", *THREE)
            self.assertEqual(self.screen, [self.shown(oracle.INSTEAD[oracle.DANGER], alone=True)])
        self.screen.clear()
        with self.he_takes_a_while("C", longest=0.02, takes=5):
            await self.ask("Would anybody notice if I was gone?", *THREE)
            for _ in range(100):
                if self.stopped:
                    break
                await asyncio.sleep(0.01)
        self.assertEqual(self.stopped, [True], "and he is told to stop")
        self.assertEqual(self.screen, [self.shown(oracle.INSTEAD[oracle.DANGER], alone=True)])

    async def test_and_any_other_is_dealt_and_seen_before_he_reads(self):
        """Refused then, the card looks as it does where he has no words."""
        for kind in (oracle.DANGER, oracle.ADVICE):
            self.screen.clear()
            self.asked.clear()
            self.answers = [RuntimeError("away"), kind]
            await self.ask("Would anybody notice?", *THREE)
            self.assertTrue(self.says()[1].startswith("**What was"))
            for times in (1, 2):
                await self.press(self.to_press()[0])
                self.assertEqual(self.screen[times], self.shown(oracle.INSTEAD[kind], alone=True))
                self.assertEqual(self.says()[2], f"_{discord_games.Oracle.WORDLESS}_")
                self.assertEqual([one["label"] for one in self.to_press()], ["Read them for me"])
            self.assertEqual(["Answer with that one letter" in asked for asked in self.asked], [True, True], "asked no more")

    async def test_one_he_can_t_sort_he_doesn_t_read(self):
        self.answers = ["Hm.", "Hm."]
        await self.ask("Would anybody notice?", *THREE)
        await self.press(self.to_press()[0])
        self.assertEqual(self.says()[2], f"_{discord_games.Oracle.WORDLESS}_")
        await self.press(self.to_press()[0])
        self.assertEqual(self.says()[2], "A fine evening for it.", "and is asked again")


class TestHisReading(OracleCase):
    async def read(self, **pressed):
        await self.press(self.to_press()[-1], **pressed)

    async def test_he_reads_them(self):
        with patch.object(bot_commands.discord_plex, "invited", side_effect=lambda *who: who == ("discord-7", 55)):
            await self.ask("Shall I go?", *THREE)
            before = len(self.under)
            await self.read()
        while_he_reads, after = [under for under in self.under[before:] if under]
        self.assertIn("_Let me turn them to the light._", self.says(while_he_reads))
        self.assertEqual(self.says(after)[2], "A fine evening for it.")
        self.assertEqual(self.to_press(after), [], "once")
        self.assertIn("don't say their question back", self.asked[-1])
        [_, call] = self.aside.call_args_list
        self.assertEqual(call.args[1], "discord-7")
        self.assertEqual({k: call.kwargs[k] for k in ("private", "channel_id", "relay", "plex")},
                         {"private": False, "channel_id": 444, "relay": {"sender": "discord-7", "guild_id": 55}, "plex": True})
        self.assertNotIn("Shall I go", str(self.under))

    async def test_only_for_whose_they_are(self):
        await self.ask("", *THREE)
        await self.read(who="8")
        self.assertEqual(self.screen[-1], self.shown(discord_games.Oracle.NOT_YOURS, alone=True))
        self.aside.assert_not_called()

    async def test_pressed_twice_at_once_they_are_read_once(self):
        with patch.object(self.cog, "_tell_cards") as tell:
            await self.ask("", *THREE)
            await self.read(times=2)
        tell.assert_called_once()
        self.assertEqual(self.aside.call_count, 1)
        self.assertEqual(self.says()[2], "A fine evening for it.")

    async def test_where_he_has_no_words_they_may_ask_again(self):
        await self.ask("", *THREE)
        self.answers = [""]
        await self.read()
        self.assertIn(discord_games.Oracle.WORDLESS, self.says()[2])
        await self.read()
        self.assertEqual(self.says()[2], "A fine evening for it.")

    async def test_where_he_can_t_it_is_said_and_the_button_is_back(self):
        await self.ask("", *THREE)
        self.answers = [ConnectionError("no Ollama")]
        with self.assertLogs(level="ERROR"):
            await self.read()
        self.assertTrue(self.screen[-1]["alone"])
        self.assertEqual(len(self.to_press(next(under for under in reversed(self.under) if under))), 1)

    async def test_a_reading_that_didn_t_get_onto_the_card_is_there_at_the_next_press(self):
        with patch.object(self.cog, "_tell_cards") as tell:
            await self.ask("", *THREE)
            self.refuses += [None, None, _no(500)]          # the press, "to the light", and the reading
            with self.assertLogs(level="ERROR"):
                await self.read()
            tell.assert_not_called()
            there = next(under for under in reversed(self.under) if under and self.to_press(under))
            self.assertIn("_Let me turn them to the light._", self.says(there))
            await self.press(self.to_press(there)[0])
            tell.assert_called_once()
        self.assertEqual((self.says()[2], self.aside.call_count), ("A fine evening for it.", 1))

    async def test_a_reading_that_is_too_long_ends_with_a_sentence(self):
        for text, most, whole in (("One. Two! Three", 11, "One. Two!"), ("One. Two!", 11, "One. Two!"), ("One. Two! Three and", 50, "One. Two!"),
                                  ('He said: "One."', 50, 'He said: "One."'), ("The Moon and the", 50, ""), ("", 5, "")):
            self.assertEqual(discord_games._whole_sentences(text, most), whole)
        await self.ask("", *FIVE)
        await self.press(self.to_press()[0])
        self.answers = ["He nods at them. " * 400]
        await self.read()
        self.assertTrue(self.says()[2].endswith("He nods at them."))
        self.assertEqual(self.requests[-1], "PATCH @original", "still a card, and no new message")

    async def test_aloud_to_whoever_sits_in_a_voice_channel(self):
        call, speaker = MagicMock(), MagicMock()
        come = AsyncMock(return_value=None)
        for private, sits, kept_out, said in ((False, True, None, 1), (True, True, None, 0), (False, False, None, 0),
                                              (False, True, discord_voice.CannotJoin("no"), 0)):
            with self.subTest(private=private, sits=sits, kept_out=kept_out):
                call.reset_mock()
                come.reset_mock()
                come.return_value = kept_out
                await self.ask("", *THREE, private=private)
                with patch.object(speech, "voice", return_value=speaker), patch.object(self.cog, "aloud", AsyncMock(return_value="samples")) as aloud, \
                        patch.object(self.cog, "_come", come), patch.object(speech, "for_a_channel", return_value="sound"), \
                        patch("discord.Member.voice", MagicMock(channel=object()) if sits else None), \
                        patch("discord.Interaction.guild", MagicMock(id=55, voice_client=call)):
                    await self.read()
                self.assertEqual([c.args for c in call.say.call_args_list], [("sound",)] * said)
                self.assertEqual(come.await_count, 2 if said else 1 if kept_out else 0)
                if said:
                    aloud.assert_awaited_once_with(speaker, "A fine evening for it.")
                self.assertEqual(self.says()[2], "A fine evening for it.")

    async def test_not_to_those_they_left(self):
        for now, said in ((None, 0), (MagicMock(channel=None), 0), (MagicMock(channel="elsewhere"), 1)):
            call = MagicMock()
            await self.ask("", *THREE)
            with patch.object(speech, "voice", return_value=MagicMock()), patch.object(self.cog, "aloud", AsyncMock(return_value="samples")), \
                    patch.object(self.cog, "_come", AsyncMock(return_value=None)), patch.object(speech, "for_a_channel"), \
                    patch("discord.Member.voice", PropertyMock(side_effect=[MagicMock(channel="there"), now])), \
                    patch("discord.Interaction.guild", MagicMock(id=55, voice_client=call)):
                await self.read()
            self.assertEqual(call.say.call_count, said, "he goes after them")

    async def test_a_voice_that_fails_is_for_the_log(self):
        await self.ask("", *THREE)
        with patch.object(speech, "voice", return_value=MagicMock()), patch.object(self.cog, "aloud", AsyncMock(side_effect=OSError("no espeak"))), \
                patch.object(self.cog, "_come", AsyncMock(return_value=None)), patch("discord.Member.voice", MagicMock(channel=object())), \
                patch("discord.Interaction.guild", MagicMock(id=55)), self.assertLogs("bot_commands", "WARNING"):
            await self.read()
        self.assertEqual(self.says()[2], "A fine evening for it.")


if __name__ == "__main__":
    unittest.main()
