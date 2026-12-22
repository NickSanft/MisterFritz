"""The suite's own sandbox (conftest.py): every folder a test makes goes in
its run's, and each run takes away the sandboxes of runs that have ended."""

import os
import tempfile
import time
import unittest
from unittest.mock import patch

import conftest


class TheRunsSandbox(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.mkdtemp()
        self.old = time.time() - 3600

    def sandbox(self, name: str, *, old: bool = False) -> str:
        at = os.path.join(self.temp, name)
        os.makedirs(at)
        with open(os.path.join(at, "chat_history.db"), "w") as f:
            f.write("his history")
        if old:
            os.utime(at, (self.old, self.old))
        return at

    def test_a_tests_folders_go_in_the_runs_sandbox(self):
        self.assertEqual(os.path.dirname(self.temp), conftest._SANDBOX)
        self.assertTrue(os.path.basename(conftest._SANDBOX).startswith("fritz-tests-"))
        self.assertFalse(conftest._RUNNING.closed, "held for as long as the run is on")

    @unittest.skipUnless(os.name == "nt", "elsewhere an open file can be removed")
    def test_only_the_sandboxes_of_runs_that_have_ended_are_taken_away(self):
        ended = self.sandbox("fritz-tests-ended")
        open(os.path.join(ended, "running"), "w").close()
        on = self.sandbox("fritz-tests-on", old=True)
        held = open(os.path.join(on, "running"), "w")
        self.addCleanup(held.close)
        just_made = self.sandbox("fritz-tests-new")
        crashed = self.sandbox("fritz-tests-crashed", old=True)
        ours = self.sandbox("fritz-tests-ours", old=True)
        others = [self.sandbox(name, old=True) for name in ("fritz-gw2-x", "fritz-desk-tests-12")]

        conftest._tidy_runs_that_ended(self.temp, ours)

        self.assertFalse(os.path.exists(ended) or os.path.exists(crashed))
        for kept in (on, just_made, ours, *others):
            self.assertTrue(os.path.exists(os.path.join(kept, "chat_history.db")), kept)
        conftest._tidy_runs_that_ended(os.path.join(self.temp, "nowhere"), ours)

    def test_elsewhere_none_is_taken_away(self):
        ended = self.sandbox("fritz-tests-ended", old=True)
        with patch.object(conftest.os, "name", "posix"):
            conftest._tidy_runs_that_ended(self.temp, self.sandbox("fritz-tests-ours"))
        self.assertTrue(os.path.exists(ended))


if __name__ == "__main__":
    unittest.main()
