"""quiet_spell.py: what he holds for one job is let go after a quiet spell."""
import threading
import time
import unittest

import quiet_spell
from quiet_spell import QuietSpell


def until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.005)
    return true()


class TestQuietSpell(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.gone = []              # when it was let go, and whether the lock was held

    def spell(self, seconds):
        return QuietSpell(self.lock, lambda: self.gone.append((time.monotonic(), self.lock.locked())), seconds)

    def use(self, spell):
        with self.lock:
            spell.used()
            return time.monotonic()

    def test_ten_minutes_unless_told(self):
        self.assertEqual(quiet_spell.QUIET_S, 600)
        self.assertEqual(QuietSpell(self.lock, lambda: None)._quiet_s, 600)

    def test_let_go_once_with_the_lock_held(self):
        spell = self.spell(0.05)
        self.use(spell)
        self.assertTrue(until(lambda: self.gone))
        time.sleep(0.15)
        self.assertEqual([held for _, held in self.gone], [True])
        self.assertFalse(self.lock.locked())

    def test_each_use_begins_the_spell_again(self):
        spell = self.spell(0.3)
        for _ in range(6):
            last = self.use(spell)
            time.sleep(0.1)
        self.assertEqual(self.gone, [], "used all along")
        self.assertTrue(until(lambda: self.gone))
        self.assertGreaterEqual(self.gone[0][0] - last, 0.29)

    def test_never_while_it_is_being_used(self):
        spell = self.spell(0.05)
        with self.lock:
            spell.used()
            time.sleep(0.2)
            self.assertEqual(self.gone, [])
            spell.used()
        time.sleep(0.02)
        self.assertEqual(self.gone, [], "its spell began when it was last used")
        self.assertTrue(until(lambda: self.gone))

    def test_again_after_the_next_use(self):
        spell = self.spell(0.03)
        for n in (1, 2):
            self.use(spell)
            self.assertTrue(until(lambda n=n: len(self.gone) == n))

    def test_one_thread_however_often_it_is_used_and_it_keeps_nobody_waiting(self):
        spell = self.spell(60)
        before = set(threading.enumerate())
        for _ in range(20):
            self.use(spell)
        new = set(threading.enumerate()) - before
        self.addCleanup(spell._timer.cancel)
        self.assertEqual([thread.daemon for thread in new], [True])


if __name__ == "__main__":
    unittest.main()
