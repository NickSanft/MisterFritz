"""
How long a text is to his model (tokens.py), against Gemma 4's own tokenizer.

The counts were made with the one in gemma4:12b's own file, in December 2026.
"""
import json
import unittest

import tokens

# A text, and how many tokens it is.
SAMPLES = {
    "prose": ("He walked down to the harbour before breakfast, as he did on most days, and watched the boats come in. The "
              "wind had dropped in the night, and the water lay flat and grey under a sky of the same colour. " * 8, 369),
    "code": ("def total(prices, count):\n    if not prices:\n        return None\n    return sum(prices[:count]) / max(1, count)\n\n" * 12, 408),
    "json": (json.dumps([{"id": 19976 + 7 * i, "price": 12749 - 31 * i, "name": "Mystic Coin", "listed": True} for i in range(30)]), 991),
    "a log": ("\n".join(f"2026-12-25 22:{i:02}:{59 - i:02},{113 * i % 1000:03} INFO google_mcp: get_events ran in 2.{i % 10} s"
                        for i in range(40)), 1599),
    "figures": ("\n".join(" | ".join(f"{(i * 7919 + j * 104729) % 100000 / 100:.2f}" for j in range(8)) for i in range(30)), 1866),
    "tabs": ("\n".join("\t".join(f"{(i * 7919 + j * 104729) % 100000 / 100:.2f}" for j in range(8)) for i in range(60)), 3310),
    "rulers": (("Title\n" + "=" * 60 + "\nSome text here\n") * 30, 330),
    "a table": ("| Item | Buy | Sell |\n|---|---|---|\n" + "| Mystic Coin | 1g 27s | 1g 48s |\n" * 40, 853),
    "German": ("Heute Morgen ging er auf den Markt und kaufte viele frische Früchte, um für die Großfamilie zu kochen. " * 10, 271),
    "Russian": ("Сегодня утром он пошёл на рынок и купил много свежих фруктов, а потом приготовил обед. " * 10, 241),
    "Chinese": ("他今天早上去市场买了很多新鲜的水果和蔬菜，然后回家给家人做了一顿丰盛的午餐。" * 10, 260),
    "emoji": ("😀🎉💰🏆📜" * 30, 150),
}


class TestHowLongATextIs(unittest.TestCase):
    def test_near_enough(self):
        """Never far under: what is taken for less than it is pushes the
        person's question out of what his model reads."""
        for kind, (text, true) in SAMPLES.items():
            with self.subTest(kind):
                self.assertGreaterEqual(tokens.about(text), 0.9 * true)
                self.assertLessEqual(tokens.about(text), (1.1 if text.isascii() else 1.5) * true)

    def test_where_the_usual_rule_is_far_out(self):
        """Four characters to a token has a page of figures for a quarter of what it is."""
        text, true = SAMPLES["figures"]
        self.assertLess(len(text) / 4, 0.4 * true)

    def test_nothing_and_white_space(self):
        self.assertEqual(tokens.about(""), 0)
        self.assertLess(tokens.about("\n" * 500 + " " * 500), 5)

    def test_a_long_word_is_more_than_one(self):
        self.assertEqual(tokens.about("unceremoniously"), 3)
        self.assertEqual(tokens.about("the grey cat"), 3)
        self.assertGreater(tokens.about("QmFzZTY0IGlzIG1hZGUgb2Ygc3VjaA" * 20), 200)

    def test_cut_to_so_many(self):
        for kind, (text, _) in SAMPLES.items():
            for most in (1, 60, 10 ** 6):
                with self.subTest(kind, most=most):
                    short = tokens.cut(text, most)
                    self.assertTrue(text.startswith(short))
                    self.assertLessEqual(tokens.about(short), most)
                    if most == 60:
                        self.assertGreater(tokens.about(short), 45)
        self.assertEqual(tokens.cut(SAMPLES["prose"][0], 10 ** 6), SAMPLES["prose"][0])


if __name__ == "__main__":
    unittest.main()
