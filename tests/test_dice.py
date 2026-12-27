"""Tests for dice.py (plan 28, F31)."""
import random
import unittest
from collections import Counter
from unittest.mock import patch

import dice
from dice import Unreadable


def _thrown(*shows):
    """Meanwhile the dice show these, and no more are thrown."""
    return patch.object(dice.CHANCE, "randint", side_effect=shows)


class TestWhatIsRolled(unittest.TestCase):
    def test_the_notation(self):
        for text, shows, said, total in (
            ("1d20+7", [12], "1d20 (12) + 7", 19),
            ("d6", [3], "d6 (3)", 3),
            (" 2D6 - 1 ", [3, 4], "2d6 (3, 4) − 1", 6),
            ("1d4 − 3", [1], "1d4 (1) − 3", -2),
            ("d%", [93], "d% (93)", 93),
            ("(1d8+3)*2", [5], "(1d8 (5) + 3) × 2", 16),
            ("1d6*2+1d4/2", [5, 3], "1d6 (5) × 2 + 1d4 (3) ÷ 2", 11),
            ("-1d4+10", [3], "−1d4 (3) + 10", 7),
            ("4d6kh3", [3, 6, 1, 6], "4d6kh3 (3, 6, ~~1~~, 6)", 15),
            ("4d6dl1", [3, 6, 1, 6], "4d6dl1 (3, 6, ~~1~~, 6)", 15),
            ("4d6pl", [3, 6, 1, 6], "4d6pl (3, 6, ~~1~~, 6)", 15),
            ("3d6kl", [3, 6, 1], "3d6kl (~~3~~, ~~6~~, 1)", 1),
            ("3d6dh1", [3, 6, 1], "3d6dh1 (3, ~~6~~, 1)", 4),
            ("2d6kh1", [4, 4], "2d6kh1 (4, ~~4~~)", 4),
            # All of them at first, and then what is thrown again.
            ("2d6rr1", [1, 5, 1, 2], "2d6rr1 (~~1~~, ~~1~~, 2, 5)", 7),
            ("2d6ro<3", [2, 6, 1], "2d6ro<3 (~~2~~, 1, 6)", 7),
            ("2d6e6", [6, 2, 6, 3], "2d6e6 (6!, 6!, 3, 2)", 17),
            ("2d6!", [6, 2, 6, 3], "2d6! (6!, 6!, 3, 2)", 17),
            ("2d6e>4kh1", [5, 2, 3], "2d6e>4kh1 (5!, ~~3~~, ~~2~~)", 5),
            ("2dF!", [1, 0, -1], "2dF! (+!, −, 0)", 0),
            ("6d10>=8", [8, 3, 10, 7, 9, 1], "6d10>=8 (8, ~~3~~, 10, ~~7~~, 9, ~~1~~)", 3),
            ("3d6<=2", [2, 3, 1], "3d6<=2 (2, ~~3~~, 1)", 2),
            ("6d10 >=8 + 2d10>=8", [8, 3, 10, 7, 9, 1, 8, 2], "6d10>=8 (8, ~~3~~, 10, ~~7~~, 9, ~~1~~) + 2d10>=8 (8, ~~2~~)", 4),
            # As people type it, and as Avrae has no word for: with a space.
            ("4d6 kh3 + 1", [3, 6, 1, 6], "4d6kh3 (3, 6, ~~1~~, 6) + 1", 16),
            ("4d6 dl1", [3, 6, 1, 6], "4d6dl1 (3, 6, ~~1~~, 6)", 15),
            ("2d6 rr1", [1, 5, 2], "2d6rr1 (~~1~~, 2, 5)", 7),
            ("1d20 without advantage", [4], "1d20 (4)", 4),
            ("1d20 with no disadvantage", [4], "1d20 (4)", 4),
            ("3d6=3", [2, 3, 1], "3d6=3 (~~2~~, 3, ~~1~~)", 1),
            ("4dF+1", [-1, 0, 1, 1], "4dF (−, 0, +, +) + 1", 2),
            ("1d20+7 adv", [4, 18], "2d20kh1 (~~4~~, 18) + 7", 25),
            ("1d20+7 dis", [4, 18], "2d20kl1 (4, ~~18~~) + 7", 11),
        ):
            with self.subTest(text), _thrown(*shows) as throws:
                [one] = dice.roll(text)
                self.assertEqual((one.sum(), one.total), (said, total))
                self.assertEqual(throws.call_count, len(shows))

    def test_both_kinds_of_luck_are_none(self):
        with _thrown(9):
            [one] = dice.roll("1d20 adv dis")
        self.assertEqual((one.sum(), one.label), ("1d20 (9)", ""))

    def test_luck_is_for_the_first_d20_alone(self):
        with _thrown(3, 4, 18, 7):
            [one] = dice.roll("1d6+1d20+1d20 to hit, with advantage")
        self.assertEqual(one.sum(), "1d6 (3) + 2d20kh1 (~~4~~, 18) + 1d20 (7)")
        self.assertEqual(one.label, "to hit,")

    def test_several_each_with_its_name(self):
        with _thrown(20, 5, 2):
            hit, fire, cold = dice.roll("1d20+7 to hit;; 1d8+4 fire damage ;1d4 cold")
        self.assertEqual([(one.label, one.total) for one in (hit, fire, cold)],
                         [("to hit", 27), ("fire damage", 9), ("cold", 2)])

    def test_a_name_is_whatever_is_no_sum(self):
        for name in ("fire", "phoenix fire", "placebo", "each of them", "rogue", "level 3 fireball", "vs AC 15", "to-hit", "e-bow"):
            with self.subTest(name), _thrown(4):
                [one] = dice.roll(f"1d20 {name}")
                self.assertEqual((one.label, one.total), (name, 4))

    def test_a_natural(self):
        for text, shows, natural in (("1d20+7", [20], 20), ("1d20", [1], 1), ("1d20 adv", [20, 3], 20), ("1d20 dis", [20, 3], 0),
                                     ("2d20", [20, 1], 0), ("1d6+1d20", [1, 1], 1), ("1d20>=15", [20], 0), ("1d12", [1], 0)):
            with self.subTest(text), _thrown(*shows):
                self.assertEqual(dice.roll(text)[0].natural, natural)


class TestWhatIsNot(unittest.TestCase):
    """Said, and nothing is rolled: never read as something else."""

    def test_each(self):
        for text, words in (
            ("", "nothing in that"), (" ; ", "nothing in that"), ("5", "no dice"), ("2 d6", "Two rolls|no dice"),
            ("hello", "nothing of `hello`"), ("4d6k3", "Say `kh`"), ("1d6x2", "as far as `1d6`, and can make nothing of `x2`"),
            ("1d6 2d8", "a `;` between"), ("1d6 d8", "a `;` between"), ("1d6 7", "nothing of `7`"), ("1d6 +", "breaks off"),
            ("(1d6", "never closed"), ("1d6)", "nothing of `)`"), ("1d6/0", "divided by nought"), ("1d6/(1-1)", "divided by nought"),
            ("0d6", "no dice at all"), ("1d0", "one side at the least"), ("101d6", "at most 100 dice"),
            ("60d6+60d6", "at most 100 dice"), ("60d6;60d6", "at most 100 dice"), ("1d1000001", "at most 100 dice"),
            ("99999999999999999999d6", "at most 100 dice"), ("1d6+9999999999", "no greater number"),
            ("*".join(["1000000"] * 20) + "*1d6", "more than I can count"), ("1d1rr1", "never be done"), ("1d6e<7", "never be done"),
            ("1d6rr>0", "never be done"), ("2d20 adv", "for one d20"), ("1d6 adv", "for one d20"), ("1d6kq2", "nothing of `kq2`"),
            ("(" * 11 + "1d6" + ")" * 11, "more than I can roll"), (";".join(["1d6"] * 11), "more than I can roll"),
            ("1d6" + " a" * 100, "more than I can roll"), ("1d6rr", "nothing of `rr`"),
            # What would be left out of the sum unsaid.
            ("6d6 x 100 gp", "whole sum comes first"), ("2d4 times 10", "whole sum"), ("1d20 plus 5", "whole sum"),
            ("4d6 drop lowest", "whole sum"), ("1d8 slashing + 3", "whole sum"), ("1d20 to hit plus 5", "whole sum"),
            ("1d20 adv plus five", "whole sum"),
            # What the books read differently.
            ("3d6!>4", "nothing of `!>4`"), ("3d6!!", "nothing of `!!`"), ("6d10>8", "Say `>=8` if it does, and `>=9` if it doesn't"),
            ("3d6 <3", "Say `<=3` if it does, and `<=2`"), ("2d6r<3", "Say `rr<=3` if it is, and `rr<3` if it isn't"),
            ("1d20+5d10>=8", "can't be added"), ("5d10>=8+1d20", "can't be added"),
            ("1d6e>", "nothing of `e>`"), ("1d6each", "nothing of `each`"), ("1d6e>4x", "nothing of `x`"),
        ):
            with self.subTest(text), self.assertRaisesRegex(Unreadable, words.replace("(", r"\(").replace(")", r"\)")):
                dice.roll(text)

    def test_one_that_goes_on_is_stopped(self):
        with patch.object(dice.CHANCE, "randint", return_value=5) as throws, self.assertRaisesRegex(Unreadable, "300 throws"):
            dice.roll("1d6rr5")
        self.assertEqual(throws.call_count, 300)

    def test_whatever_is_written_is_read_or_refused(self):
        """Nothing else comes of it, and nothing takes long."""
        chance, signs = random.Random(28), ["d", "2", "0", "20", "kh", "dl", "rr", "ro", "e", "!", ">", "<=", "=", "+", "-", "*",
                                            "/", "(", ")", " ", ";", "adv", "%", "f", "é", "½", "٣", "`", "fire", "1d6", "4dF"]
        for _ in range(20_000):
            text = "".join(chance.choices(signs, k=chance.randint(1, 12)))
            try:
                for one in dice.roll(text):
                    self.assertTrue(one.groups, text)
                    one.sum(), one.what(), one.comes_to()
            except Unreadable:
                pass


class TestTheOdds(unittest.TestCase):
    def test_a_die_is_even_and_from_the_system(self):
        self.assertIsInstance(dice.CHANCE, random.SystemRandom)
        seen = Counter(die.shows for _ in range(300) for die in dice.roll("100d6")[0].dice)
        self.assertEqual(set(seen), set(range(1, 7)))
        # 5,000 of each to be looked for: a fair die is within 350 of that but once in two million runs.
        self.assertTrue(all(abs(many - 5000) < 350 for many in seen.values()), seen)

    def test_fates(self):
        seen = Counter(die.shows for _ in range(30) for die in dice.roll("100dF")[0].dice)
        self.assertEqual(set(seen), {-1, 0, 1})


if __name__ == "__main__":
    unittest.main()
