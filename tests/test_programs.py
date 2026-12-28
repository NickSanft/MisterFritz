"""A program is ended with everything it started (programs.run). They are
real ones: what subprocess.run did wrong was between them and Windows."""
import ctypes
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import psutil

import programs

# Writes its number to the file named, and stays, with the pipe it was given.
STAYS = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); print('up', flush=True); time.sleep(40)"


class ProgramsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.note = os.path.join(self.tmp, "pid")
        self.addCleanup(self._end_it)

    def _end_it(self):
        if (it := self.started()) is not None:
            it.kill()

    def started(self):
        """What the program started, while it runs."""
        try:
            with open(self.note) as f:
                it = psutil.Process(int(f.read()))
            # Linux has it as a zombie once it has ended, then for an instant,
            # as it is cleared away, as dead.
            over = (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
            return it if it.is_running() and it.status() not in over else None
        except (OSError, ValueError, psutil.NoSuchProcess):
            return None

    def write(self, code: str) -> list[str]:
        path = os.path.join(self.tmp, "it.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(code))
        return [sys.executable, path, self.note]

    def starts_another(self, then: str) -> list[str]:
        """It starts STAYS and, once that is up, does `then`."""
        return self.write(f"""
            import os, subprocess, sys, time
            subprocess.Popen([sys.executable, "-c", {STAYS!r}, sys.argv[1]], stdin=subprocess.DEVNULL)
            while not (os.path.exists(sys.argv[1]) and os.path.getsize(sys.argv[1])):
                time.sleep(0.02)
            {then}
        """)

    def gone(self):
        until = time.monotonic() + 5
        while self.started() is not None and time.monotonic() < until:
            time.sleep(0.05)
        self.assertIsNone(self.started(), "it runs on")


class TestOneThatEnds(ProgramsCase):
    def test_what_it_wrote_and_how_it_ended(self):
        argv = self.write("import sys; print('said', flush=True); sys.stderr.write('wrong'); sys.exit(3)")
        ran = programs.run(argv, within=20, cwd=self.tmp, encoding="utf-8")
        self.assertEqual((ran.args, ran.returncode, ran.stdout, ran.stderr), (argv, 3, "said\n", "wrong"))

    def test_more_than_a_pipe_holds(self):
        ran = programs.run(self.write("print('x' * 3_000_000)"), within=20, encoding="utf-8")
        self.assertEqual(len(ran.stdout), 3_000_001)

    def test_it_has_nothing_to_read(self):
        """One that asks something ends at once, and doesn't wait for a word
        that nobody can give it."""
        ran = programs.run(self.write("input('Sure? ')"), within=20, encoding="utf-8")
        self.assertIn("EOFError", ran.stderr)

    def test_it_isnt_there(self):
        with self.assertRaises(FileNotFoundError):
            programs.run(["no-such-program-of-his"], within=5)

    def test_what_it_leaves_running_is_left(self):
        """With a place of its own for what it writes, as a server started
        to stay has: only one out of time, or stopped, is ended whole."""
        ran = programs.run(self.write(f"""
            import os, subprocess, sys, time
            null = subprocess.DEVNULL
            subprocess.Popen([sys.executable, "-c", {STAYS!r}, sys.argv[1]], stdin=null, stdout=null, stderr=null)
            while not (os.path.exists(sys.argv[1]) and os.path.getsize(sys.argv[1])):
                time.sleep(0.02)
        """), within=20)
        self.assertEqual(ran.returncode, 0)
        self.assertIsNotNone(self.started())


class TestOutOfTime(ProgramsCase):
    def _ended(self, argv, within=2.0, **how):
        began = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            programs.run(argv, within=within, **how)
        self.assertEqual(raised.exception.timeout, within)
        return time.monotonic() - began

    def test_what_it_started_goes_with_it(self):
        self.assertLess(self._ended(self.starts_another("time.sleep(40)")), 4.5)
        self.gone()

    def test_and_goes_where_it_has_gone_itself(self):
        """A script that starts a server and ends: nothing leads to the
        server any more but the job, or the session, it is in."""
        self.assertLess(self._ended(self.starts_another("sys.exit()")), 4.5)
        self.gone()

    @unittest.skipUnless(os.name == "nt", "a job is Windows' own")
    def test_nothing_it_starts_at_once_gets_away(self):
        """Where his other threads are busy, it is a while from its start to
        its place in the job."""
        hold = programs._Family._hold

        def slowly(family):
            time.sleep(1.5)
            self.assertIsNone(self.started(), "it doesn't run before it is in the job")
            hold(family)
        with patch.object(programs._Family, "_hold", slowly):
            self._ended(self.starts_another("time.sleep(40)"), within=5.0)
        self.gone()

    @unittest.skipUnless(os.name == "nt", "a job is Windows' own")
    def test_one_that_cant_be_set_going_is_ended(self):
        """And isn't left there, never having run."""
        begun, popen = [], subprocess.Popen
        for name in ("_hold", "begin"):
            with self.subTest(name), patch.object(programs._Family, name, side_effect=OSError("no")), \
                    patch.object(programs.subprocess, "Popen", lambda *a, **k: begun.append(popen(*a, **k)) or begun[-1]), \
                    self.assertRaisesRegex(OSError, "no"):
                programs.run(self.write("pass"), within=20)
            self.addCleanup(begun[-1].kill)
            self.assertIsNotNone(begun[-1].wait(5))

    @unittest.skipUnless(os.name == "nt", "a job is Windows' own")
    def test_one_that_cant_be_kept_track_of_holds_nobody_up(self):
        """Its pipe is then held by what it started, which isn't found."""
        kernel = MagicMock(wraps=ctypes.WinDLL("kernel32", use_last_error=True))
        kernel.AssignProcessToJobObject = MagicMock(return_value=0)
        kernel.CreateJobObjectW = MagicMock(return_value=None)
        begun, popen = [], subprocess.Popen
        dll = ctypes.WinDLL
        with patch.object(programs.ctypes, "WinDLL", lambda name, **how: kernel if name == "kernel32" else dll(name, **how)), \
                patch.object(programs, "_CLOSE_S", 0.5), \
                patch.object(programs.subprocess, "Popen", lambda *a, **k: begun.append(popen(*a, **k)) or begun[0]), \
                self.assertLogs("programs", "WARNING"):
            self.assertLess(self._ended(self.starts_another("time.sleep(40)")), 4.5)
        [itself] = begun
        self.addCleanup(itself.kill)
        self.assertIsNotNone(itself.wait(5), "the command itself is ended all the same")


class TestStopped(ProgramsCase):
    def test_it_is_ended_as_soon_as_it_isnt_wanted(self):
        stopped = threading.Event()

        def once_it_is_up():
            while self.started() is None:
                time.sleep(0.02)
            stopped.set()
        threading.Thread(target=once_it_is_up, daemon=True).start()
        began = time.monotonic()
        with self.assertRaises(programs.Stopped):
            programs.run(self.starts_another("time.sleep(40)"), within=30, stopped=stopped)
        self.assertLess(time.monotonic() - began, 10)
        self.gone()

    def test_one_that_nobody_stops_runs_to_its_end(self):
        self.assertEqual(programs.run(self.write("pass"), within=20, stopped=threading.Event()).returncode, 0)


if __name__ == "__main__":
    unittest.main()
