"""Tests for daily_lock.py (plan 28, F33)."""
import contextlib
import itertools
import os
import random
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from unittest.mock import patch

import daily_lock
import fritz_utils
from daily_lock import LONG, SIGILS, TRIES, Game, attempt, look

DAY = date(2026, 12, 27)
ANSWER = ("bell", "eye", "quill", "watch")
WRONG = [one for one in itertools.permutations(SIGILS, LONG) if one != ANSWER]


class LockCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db")),
                        patch.object(daily_lock._CHANCE, "sample", return_value=list(ANSWER))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.on(DAY)
        look("somebody")                # who asked first that day

    def on(self, day):
        patcher = patch.object(daily_lock, "_today", return_value=day)
        patcher.start()
        self.addCleanup(patcher.stop)

    def rows(self, table):
        with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]          # noqa: S608


class TestATry(unittest.TestCase):
    def test_how_near_it_is(self):
        game = Game("2026-12-27", ANSWER, ())
        for one, met in ((ANSWER, (4, 0)), (("eye", "bell", "watch", "quill"), (0, 4)), (("bell", "quill", "memory", "compass"), (1, 1)),
                         (("memory", "compass", "blade", "bell"), (0, 1)), (("bell", "eye", "watch", "quill"), (2, 2))):
            self.assertEqual(game.met(one), met, one)

    def test_a_careful_player_opens_it(self):
        """Whoever only tries what the answers so far allow: 4.5 tries on
        average, and never a lock that stays shut (plan 28)."""
        every, chance, took = list(itertools.permutations(SIGILS, LONG)), random.Random(28), []
        for _ in range(150):
            game, left = Game("", chance.choice(every), ()), every
            while not game.over:
                one = chance.choice(left)
                met = game.met(one)
                left = [other for other in left if Game("", other, ()).met(one) == met]
                game = game._replace(tries=(*game.tries, one))
            self.assertTrue(game.opened)
            took.append(len(game.tries))
        self.assertAlmostEqual(sum(took) / len(took), 4.5, delta=0.4)


class TestTheDaysLock(LockCase):
    def test_it_is_everybodys(self):
        self.assertEqual(look("a"), Game("2026-12-27", ANSWER, ()))
        with patch.object(daily_lock._CHANCE, "sample", return_value=list(SIGILS[:4])):
            self.assertEqual(look("b").answer, ANSWER, "drawn once a day")
            self.on(DAY + timedelta(days=1))
            self.assertEqual(look("a").answer, SIGILS[:4])

    def test_it_is_drawn_and_not_worked_out(self):
        self.assertIsInstance(daily_lock._CHANCE, random.SystemRandom)
        daily_lock._CHANCE.sample.assert_called_once_with(SIGILS, LONG)

    def test_what_they_tried_is_kept(self):
        attempt("a", "2026-12-27", WRONG[0])
        self.assertEqual(attempt("a", "2026-12-27", WRONG[1]).tries, (WRONG[0], WRONG[1]))
        self.assertEqual(look("a").tries, (WRONG[0], WRONG[1]))
        self.assertEqual(look("b").tries, ())

    def test_it_ends_opened_or_after_seven(self):
        attempt("a", "2026-12-27", ANSWER)
        self.assertTrue(look("a").opened)
        self.assertEqual(len(attempt("a", "2026-12-27", WRONG[0]).tries), 1)
        for n in range(TRIES):
            self.assertFalse(look("b").over)
            game = attempt("b", "2026-12-27", WRONG[n])
        self.assertEqual((game.over, game.opened), (True, False))
        self.assertEqual(attempt("b", "2026-12-27", ANSWER), game)

    def test_the_same_again_costs_nothing(self):
        for _ in range(2):
            self.assertEqual(attempt("a", "2026-12-27", WRONG[0]).tries, (WRONG[0],))

    def test_what_is_no_try(self):
        for one in ((), ("bell",) * 4, ("bell", "eye", "quill"), ("bell", "eye", "quill", "fritz")):
            with self.subTest(one), self.assertRaises(ValueError):
                attempt("a", "2026-12-27", one)

    def test_past_midnight(self):
        attempt("a", "2026-12-27", WRONG[0])
        self.on(DAY + timedelta(days=1))
        self.assertEqual(attempt("a", "2026-12-27", ANSWER).tries, (WRONG[0], ANSWER))
        self.assertEqual(look("a").tries, ())
        self.on(DAY + timedelta(days=3))
        game = attempt("a", "2026-12-27", ANSWER)
        self.assertEqual((game.day, game.tries), ("2026-12-30", ()), "another, and no try of it is spent")

    def test_the_night_throws_the_old_ones_away(self):
        attempt("a", "2026-12-27", WRONG[0])
        self.on(DAY + timedelta(days=1))
        daily_lock.tidy()
        self.assertEqual((self.rows("lock_days"), self.rows("lock_tries")), (1, 1))
        self.on(DAY + timedelta(days=2))
        daily_lock.tidy()
        self.assertEqual((self.rows("lock_days"), self.rows("lock_tries")), (0, 0))
        with patch.object(daily_lock.sqlite3, "connect", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("daily_lock", "WARNING"):
            daily_lock.tidy()

    def test_forgotten_and_exported(self):
        attempt("a", "2026-12-27", WRONG[0])
        attempt("b", "2026-12-27", WRONG[1])
        self.assertEqual(daily_lock.export("a"), [{"day": "2026-12-27", "tries": [list(WRONG[0])]}])
        self.assertEqual([daily_lock.forget("a"), daily_lock.forget("a")], [True, False])
        self.assertEqual((daily_lock.export("a"), len(daily_lock.export("b"))), ([], 1))

    def test_tries_at_once_are_all_kept(self):
        look("a")
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda one: attempt("a", "2026-12-27", one), WRONG[:6]))
        self.assertEqual(set(look("a").tries), set(WRONG[:6]))

    def test_the_next_is_at_midnight_here(self):
        self.assertEqual(datetime.fromtimestamp(daily_lock.next_at("2026-12-27")), datetime(2026, 12, 28))


if __name__ == "__main__":
    unittest.main()
