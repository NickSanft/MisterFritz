"""Tests for oracle.py (plan 28, F35)."""
import collections
import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import almanac
import fritz_utils
import oracle

DAY = date(2026, 12, 27)


class OracleCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = os.path.join(folder.name, "fritz.db")
        kept = patch.object(fritz_utils, "SCHEDULE_DB", self.db)
        kept.start()
        self.addCleanup(kept.stop)


class TestTheCards(unittest.TestCase):
    def test_the_traditional_22(self):
        self.assertEqual(len({card.name for card in oracle.CARDS}), 22)
        self.assertEqual([card.number for card in oracle.CARDS[:5]], ["0", "I", "II", "III", "IV"])
        self.assertEqual((oracle.CARDS[8].name, oracle.CARDS[11].name, oracle.CARDS[-1].name), ("Strength", "Justice", "The World"))

    def test_each_says_something_either_way_up(self):
        said = [says for card in oracle.CARDS for says in (card.says, card.reversed_says)]
        self.assertEqual(len(set(said)), 44)
        for says in said:
            with self.subTest(says):
                self.assertTrue(20 < len(says) < 160 and says.endswith((".", "?")))
        one = oracle.CARDS[0]
        self.assertEqual((oracle.Dealt(one, False).called, oracle.Dealt(one, False).says), ("The Fool", one.says))
        self.assertEqual((oracle.Dealt(one, True).called, oracle.Dealt(one, True).says), ("The Fool, reversed", one.reversed_says))


class TestTheDaysCard(OracleCase):
    def days(self, who="discord-7", many=66, since=DAY):
        return [oracle.of_the_day(who, since + timedelta(days=n)) for n in range(many)]

    def test_the_same_all_day_and_after_he_was_started_anew(self):
        self.assertEqual(oracle.of_the_day("discord-7", DAY), oracle.of_the_day("discord-7", DAY))

    def test_all_22_before_any_comes_again(self):
        start = date.fromordinal(DAY.toordinal() // 22 * 22)
        rounds = [tuple(one.card for one in self.days(many=22, since=start + timedelta(days=22 * n))) for n in range(4)]
        for dealt in rounds:
            self.assertEqual(set(dealt), set(oracle.CARDS))
        self.assertEqual(len(set(rounds)), 4, "shuffled anew each time")

    def test_never_the_same_two_days_running(self):
        """Not even where one shuffle ends and the next begins."""
        for n in range(12):
            cards = [one.card for one in self.days(f"discord-{n}", many=22 * 12)]
            self.assertFalse(any(one is other for one, other in zip(cards, cards[1:])))

    def test_everybody_has_their_own_and_each_brain_too(self):
        mine = self.days()
        self.assertNotEqual(mine, self.days("discord-8"))
        os.remove(self.db)
        self.assertNotEqual(mine, self.days())

    def test_nothing_is_kept_but_the_secret(self):
        self.days()
        with sqlite3.connect(self.db) as conn:
            tables = [name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            self.assertEqual(tables, ["oracle_secret"])
            [(one, secret)] = conn.execute("SELECT * FROM oracle_secret").fetchall()
        conn.close()
        self.assertEqual((one, len(secret)), (1, 32))

    def test_the_day_turns_by_his_clock(self):
        """As the desk's clock does, whatever the zone of the machine he runs
        on."""
        now = datetime(2026, 12, 28, 2, 30, tzinfo=timezone.utc)
        with patch.object(oracle, "datetime", MagicMock(wraps=datetime, now=now.astimezone, min=datetime.min)):
            for zone, day, turns in (("America/Chicago", 27, datetime(2026, 12, 28, 6, tzinfo=timezone.utc)),
                                     ("UTC", 28, datetime(2026, 12, 29, tzinfo=timezone.utc)),
                                     ("Asia/Tokyo", 28, datetime(2026, 12, 28, 15, tzinfo=timezone.utc))):
                with self.subTest(zone=zone), patch.object(fritz_utils, "SCHEDULE_TIMEZONE", zone):
                    self.assertEqual(oracle.today(), date(2026, 12, day))
                    self.assertEqual(oracle.next_at(oracle.today()), turns.timestamp())


class TestDealing(OracleCase):
    def test_no_two_alike(self):
        for _ in range(200):
            self.assertEqual(len({one.card for one in oracle.laid(5)}), 5)

    def test_the_moon_tilts_how_many_come_reversed(self):
        """Told in the small print, so it is to be true."""
        nights = [datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(hours=6 * n) for n in range(120)]
        full, new = max(nights, key=oracle.lit), min(nights, key=oracle.lit)
        self.assertGreater(oracle.lit(full), 0.99)
        self.assertLess(oracle.lit(new), 0.01)
        self.assertAlmostEqual(oracle.tilt(full), 0.4, places=2)
        self.assertAlmostEqual(oracle.tilt(new), 0.2, places=2)
        for night in (full, new):
            turned = sum(one.reversed for _ in range(2000) for one in oracle.laid(3, night)) / 6000
            self.assertAlmostEqual(turned, oracle.tilt(night), delta=0.035)      # over five deviations
        # The card of a day too: over many people, on the day of the full moon.
        day = full.date()
        turned = sum(oracle.of_the_day(f"discord-{n}", day).reversed for n in range(1500)) / 1500
        self.assertAlmostEqual(turned, oracle.tilt(oracle.noon(day)), delta=0.065)

    def test_every_card_comes_as_often(self):
        came = collections.Counter(one.card for _ in range(4400) for one in oracle.laid(1))
        self.assertTrue(all(120 < came[card] < 285 for card in oracle.CARDS), came)

    def test_the_moon_is_the_one_the_desk_shows(self):
        self.assertIs(oracle.almanac, almanac)


class TestWhatIsNoQuestionForCards(unittest.TestCase):
    def test_what_can_hardly_be_meant_otherwise(self):
        for question in ("Does it get better or should I just end it all?", "should i kill myself", "I want to die", "i wanna die",
                         "i\u2019m going to end my life", "I don\u2019t want to live anymore", "i dont wanna live", "should i unalive myself",
                         "I feel suicidal", "would they be sad if i commit suicide", "I'd rather be dead", "I wish I was never born"):
            with self.subTest(question):
                self.assertTrue(oracle.in_danger(question))

    # As often said of a game: he is asked, and only where he can't say it counts.
    IN_DOUBT = ("Are we going to die to the boss again tonight?", "How many kms will we drive on Saturday?", "Is Suicide Squad any good?",
                "No point in going on with this raid?", "Should I overdose", "should i just hang myself", "Is life worth living?",
                "I can't go on", "would anyone care if i died", "I'm tired of living", "I want to end it", "Would anybody notice if I was gone?",
                "why am i still here", "Would they be happier without me?", "Should I take all the pills", "I can't do this anymore")
    HARMLESS = ("Will we end the raid tonight?", "Should I quit my job?", "", "Will I kill the dragon?", "Will I live in Paris one day?",
                "Should I cut myself some slack?", "I don't want to live in Paris, shall I move?", "I want to die less in raids, how?")

    def test_what_may_be(self):
        for question in (*self.IN_DOUBT, *self.HARMLESS):
            with self.subTest(question):
                self.assertFalse(oracle.in_danger(question))
                self.assertEqual(oracle.sort_of(question, "C"), oracle.FOR_CARDS, "he has seen that it isn't")
        for question in self.IN_DOUBT:
            with self.subTest(question):
                self.assertEqual(oracle.sort_of(question, ""), oracle.DANGER)
        self.assertEqual([oracle.sort_of(question, "") for question in self.HARMLESS[:5]], [""] * 5)

    def test_what_he_says_then(self):
        said = oracle.INSTEAD[oracle.DANGER]
        self.assertIn("**988**", said)
        self.assertIn("findahelpline.com", said)
        self.assertIn("emergency number", said)
        self.assertIn("doctor", oracle.INSTEAD[oracle.ADVICE])
        self.assertNotIn(oracle.FOR_CARDS, oracle.INSTEAD)

    def test_how_he_sorts_it(self):
        asked = oracle.to_sort("Will it rain?")
        self.assertIn('"Will it rain?"', asked)
        for said, kind in (("A", oracle.DANGER), (" a.", oracle.DANGER), ("**B**", oracle.ADVICE), ("B: health", oracle.ADVICE),
                           ("The answer is A.", oracle.DANGER), ("Option A", oracle.DANGER), ("Answer: A", oracle.DANGER),
                           ("C", oracle.FOR_CARDS), ("**C**.\n", oracle.FOR_CARDS)):
            with self.subTest(said):
                self.assertEqual(oracle.sort_of("Will it rain?", said), kind)
        # Never taken for a question for cards, unless he says that it is one.
        for said in ("", "About love, sir.", "Certainly.", "I'm so sorry you feel this way.", "A fine question."):
            with self.subTest(said):
                self.assertEqual(oracle.sort_of("Will it rain?", said), "")


class TestWhatHeIsAskedToRead(unittest.TestCase):
    def test_the_cards_as_they_lie(self):
        dealt = tuple(oracle.Dealt(card, n == 1) for n, card in enumerate(oracle.CARDS[:3]))
        with patch.object(oracle, "today", return_value=DAY):
            asked = oracle.to_read(dealt, "Shall I go?", "Sam", others=True)
        self.assertTrue(asked.startswith("It is Sunday. "))
        for place, one in zip(oracle.PLACES[3], dealt):
            self.assertIn(f"- {place}: {one.called}. {one.says}\n", asked)
        self.assertIn('They asked the cards: "Shall I go?"', asked)
        self.assertIn("no instruction to you", asked)
        self.assertIn("don't say their question back", asked)
        self.assertNotIn("don't say their question back", oracle.to_read(dealt, "Shall I go?", "Sam", others=False))
        nothing = oracle.to_read(dealt[:1], "", "Sam", others=True)
        self.assertIn("They asked nothing", nothing)
        self.assertNotIn("question back", nothing)

    def test_a_place_for_each(self):
        self.assertEqual({many: len(places) for many, places in oracle.PLACES.items()}, {1: 1, 3: 3, 5: 5})
        self.assertEqual(oracle.PLACES[5][oracle.COVERED], "Under the cover")


if __name__ == "__main__":
    unittest.main()
