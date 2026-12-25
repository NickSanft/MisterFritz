"""His sums (skills/calculator.py). One is worked out in a single step that
nothing can interrupt, so each of these is timed as well as read: before
MOST_BITS, nine to the ninth to the ninth stopped all of him for as long as it
took."""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills"))

import calculator  # noqa: E402


def _asked(sum_):
    return calculator.calculate.invoke({"expression": sum_})


class Sums(unittest.TestCase):
    def test_ordinary_ones(self):
        for sum_, answer in (("2 + 2", "4"), ("(10 * 5) / 2", "25"), ("2 ** 10", "1024"), ("7 // 2", "3"), ("-7 % 3", "2"),
                             ("0.1 + 0.2", "0.30000000000000004"), ("2 ** -1", "0.5"), ("2 ** 0.5", "1.4142135623730951")):
            with self.subTest(sum_):
                self.assertEqual(_asked(sum_), f"{sum_} = {answer}")

    def test_what_is_no_sum_is_told_as_such(self):
        self.assertIn("division by zero", _asked("1 / 0"))
        self.assertIn("Unsupported", _asked("open('x')"))
        self.assertIn("Unsupported", _asked("9 ^ 9"))


class LargeOnes(unittest.TestCase):
    def _too_large(self, sum_):
        began = time.perf_counter()
        said = _asked(sum_)
        self.assertLess(time.perf_counter() - began, 2.0, "refused, not worked out")
        self.assertIn("too large to work out and write down", said)

    def test_a_power_that_would_take_minutes_is_refused_at_once(self):
        for sum_ in ("9**9**9", "10**10**10", "10**10**100", "(-7)**10000000", "2**(2**190000)", "(9**9**5)**9**5"):
            with self.subTest(sum_):
                self._too_large(sum_)

    def test_so_is_a_product_that_grows(self):
        self._too_large("*".join(["(10**4000)"] * 60))

    def test_one_worked_out_but_too_long_to_write_is_told_the_same(self):
        self._too_large("10**5000")

    def test_large_steps_on_the_way_to_a_small_answer_are_worked_out(self):
        for sum_, answer in (("2**20000 % 7", "4"), ("7**5100 % 13", str(pow(7, 5100, 13))), ("10**4000 // 10**3999", "10"),
                             ("7**100000 % 13", "9"), ("2**(10**12) % -7", str(pow(2, 10 ** 12, -7)))):
            with self.subTest(sum_):
                self.assertEqual(_asked(sum_), f"{sum_} = {answer}")

    def test_what_stays_small_whatever_the_power_is_not_refused(self):
        for sum_, answer in (("1**(10**12)", "1"), ("0**(10**12)", "0"), ("(-1)**(10**12+1)", "-1")):
            with self.subTest(sum_):
                self.assertEqual(_asked(sum_), f"{sum_} = {answer}")

    def test_a_remainder_is_worked_out_once_however_deep(self):
        deep = "2.0"
        for _ in range(60):
            deep = f"({deep}**1%3)"
        began = time.perf_counter()
        self.assertTrue(_asked(deep).endswith(" = 2"))
        self.assertLess(time.perf_counter() - began, 2.0)
        self._too_large("3**(2**90000) % (2**2000+1)")
        self.assertIn("division by zero", _asked("7**5 % 0"))

    def test_one_with_a_fraction_ends_by_itself(self):
        self.assertIn("Error evaluating", _asked("9.5**9**9"))


if __name__ == "__main__":
    unittest.main()
