"""lifeline.py: stop when standard input closes (plans/19-one-installer.md, I1).

In real interpreters with real pipes: what is tested is what the operating
system does with a descriptor another thread is reading.
"""
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIMIT = 30


class LifelineCase(unittest.TestCase):
    def start(self, code: str, asked: str = "true") -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(code)], cwd=REPO, text=True,
            env={**os.environ, "FRITZ_STOP_WITH_STDIN": asked},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(self.end, proc)
        return proc

    @staticmethod
    def end(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.kill()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe and not pipe.closed:
                pipe.close()
        proc.wait()

    def ends_by_itself(self, proc: subprocess.Popen) -> tuple[str, str]:
        """What it said and logged, having ended with its standard input
        still open: so never communicate(), which closes that."""
        try:
            proc.wait(LIMIT)
        except subprocess.TimeoutExpired:
            self.fail("it was still running")
        said, logged = proc.stdout.read(), proc.stderr.read()
        self.assertEqual(proc.returncode, 0, logged[-2000:])
        return said, logged


WAITS = textwrap.dedent("""
    import logging, threading, lifeline
    logging.basicConfig(level="INFO")
    closed = threading.Event()
    assert lifeline.watch(closed.set) is not None
    print("watching", flush=True)
    print("closed" if closed.wait({wait}) else "still open", flush=True)
""")


class TestTheWatch(LifelineCase):
    def test_closing_it_is_noticed(self):
        proc = self.start(WAITS.format(wait=LIMIT))
        self.assertEqual(proc.stdout.readline().strip(), "watching")
        proc.stdin.close()
        self.assertEqual(proc.stdout.readline().strip(), "closed")
        self.assertEqual(proc.wait(LIMIT), 0)
        self.assertIn("Standard input was closed", proc.stderr.read())

    def test_what_is_written_to_it_is_not_an_end(self):
        proc = self.start(WAITS.format(wait=2))
        self.assertEqual(proc.stdout.readline().strip(), "watching")
        proc.stdin.write("stop\n\n\x04" * 2000)
        proc.stdin.flush()
        self.assertEqual(self.ends_by_itself(proc)[0].strip(), "still open")

    def test_the_process_can_end_while_it_is_open(self):
        """The thread is inside a read that may never return: one through
        sys.stdin is a fatal error as the interpreter shuts down."""
        self.ends_by_itself(self.start("""
            import time, lifeline
            assert lifeline.watch(lambda: None)
            time.sleep(0.5)
        """))

    def test_the_parents_death_closes_it(self):
        """A parent that is killed closes nothing itself: the operating
        system does. So the watched process is a grandchild here."""
        parent = self.start(f"""
            import subprocess, sys, time
            child = subprocess.Popen([sys.executable, "-c", {WAITS.format(wait=LIMIT)!r}], stdin=subprocess.PIPE)
            time.sleep({LIMIT})
        """)
        self.assertEqual(parent.stdout.readline().strip(), "watching")
        parent.kill()
        self.assertEqual(parent.stdout.readline().strip(), "closed")


class TestChildrenMeanwhile(LifelineCase):
    def test_a_child_starts_and_finds_its_input_empty(self):
        """Given the watched pipe instead, a child hangs on Windows as it
        starts, until the parent lets go; and one that read it would wait for
        ever anywhere."""
        said, _ = self.ends_by_itself(self.start(f"""
            import subprocess, sys, time, lifeline
            assert lifeline.watch(lambda: None)
            time.sleep(0.5)
            for how in (dict(), dict(stdout=subprocess.PIPE)):
                out = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"],
                                     timeout={LIMIT // 3}, **how).stdout
                print((out or b"").decode(), flush=True)
        """))
        self.assertEqual(said.split(), ["''", "''"])

    def test_no_child_keeps_the_pipe(self):
        said, _ = self.ends_by_itself(self.start("""
            import os, lifeline
            print(os.get_inheritable(lifeline._take_stdin()))
        """))
        self.assertEqual(said.strip(), "False")


class TestNotAsked(LifelineCase):
    def test_standard_input_is_left_alone(self):
        for asked in ("false", "", "0"):
            with self.subTest(asked=asked):
                proc = self.start("""
                    import sys, lifeline
                    print(lifeline.watch(lambda: print("stopped", flush=True)), flush=True)
                    print(sys.stdin.read(), flush=True)
                """, asked=asked)
                out, err = proc.communicate("his own", timeout=LIMIT)
                self.assertEqual((proc.returncode, out.split("\n")[:2]), (0, ["None", "his own"]), err)
                self.assertNotIn("stopped", out)

    def test_asked_with_none_there_he_runs_all_the_same(self):
        proc = self.start("""
            import logging, os, lifeline
            logging.basicConfig()
            os.close(0)
            print(lifeline.watch(lambda: print("stopped")), flush=True)
        """)
        said, logged = self.ends_by_itself(proc)
        self.assertEqual(said.split(), ["None"])
        self.assertIn("there is no standard input to watch", logged)


if __name__ == "__main__":
    unittest.main()
