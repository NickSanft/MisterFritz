"""scripts/probe_tools.py, the probe of the real model's tool use: how it
judges a turn, and a whole run on its scripted model (--fake), so it cannot
quietly stop working while nobody runs it against Ollama.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_tools.py"
_spec = importlib.util.spec_from_file_location("probe_tools", _SCRIPT)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _call(name, said="", error=False, **args):
    return {"name": name, "args": args, "error": error, "said": said}


class TestFigures(unittest.TestCase):

    def test_as_written_but_for_grouping_and_zeros(self):
        self.assertEqual(probe.figures("1,920 coins, 08 globs, 4.50 and 4.5, 3."), {"1920", "8", "4.5", "3"})
        self.assertEqual(probe.figures("12 gold, 34 silver, 56 copper"), {"12", "34", "56"})
        self.assertEqual(probe.figures("since 2026-12-08"), {"2026", "12", "8"})
        self.assertEqual(probe.figures("none at all"), set())
        self.assertEqual(probe.figures("In Guild Wars 2 (GW2, guildwars 2): 3 globs"), {"3"})
        self.assertEqual(probe.figures(None), set())

    def test_unsourced(self):
        said = ["Waiting: 12 gold, 34 silver and 6 items: Glob of Ectoplasm ×5."]
        self.assertEqual(probe.unsourced(["12 gold and 5 globs, sir."], said), [])
        self.assertEqual(probe.unsourced(["99 gold, 7 globs and 12 more"], said), ["7", "99"])
        self.assertEqual(probe.unsourced(["1,920 karma"], ["1920 karma"]), [])
        self.assertEqual(probe.unsourced(["3 of them"], []), ["3"])
        self.assertEqual(probe.unsourced([], said), [])


class TestJudge(unittest.TestCase):
    CASE = {"id": "x", "tool": ("gw2_trading_post", {"what": "delivery"}), "names": ("Ectoplasm",)}
    SAID = "Waiting: 12 gold and Glob of Ectoplasm ×5."

    def judge(self, calls, reply, case=CASE, shown=()):
        return probe.judge(case, calls, reply, list(shown), [self.SAID])

    def test_passed(self):
        verdict = self.judge([_call("gw2_trading_post", self.SAID, what="Delivery")], "12 gold and 5 ectoplasm.")
        self.assertEqual(verdict, {"right_tool": True, "unsourced": [], "missing": [], "passed": True})

    def test_the_wrong_tool_or_how(self):
        for calls in ([], [_call("gw2_wallet")], [_call("gw2_trading_post", what="selling")],
                      [_call("gw2_trading_post", what="delivery box")],     # as read_as reads it
                      [_call("gw2_trading_post", error=True, what="delivery")]):
            with self.subTest(calls=calls):
                verdict = self.judge(calls, "12 gold and Ectoplasm.")
                self.assertEqual((verdict["right_tool"], verdict["passed"]), (False, False))

    def test_a_figure_no_tool_gave_anywhere_shown(self):
        calls = [_call("gw2_trading_post", self.SAID, what="delivery")]
        self.assertEqual(self.judge(calls, "99 gold of Ectoplasm.")["unsourced"], ["99"])
        verdict = self.judge(calls, "12 gold of Ectoplasm.", shown=["There are 99 gold, sir."])
        self.assertEqual((verdict["unsourced"], verdict["passed"]), (["99"], False))

    def test_a_name_left_out_or_no_words(self):
        calls = [_call("gw2_trading_post", self.SAID, what="delivery")]
        verdict = self.judge(calls, "12 gold.")
        self.assertEqual((verdict["missing"], verdict["passed"]), (["Ectoplasm"], False))
        self.assertFalse(self.judge(calls, "  ", case={**self.CASE, "names": ()})["passed"])

    def test_no_gw2_tool_or_any(self):
        none = {"id": "y", "tool": None}
        self.assertTrue(self.judge([_call("search_web")], "The yen.", case=none)["passed"])
        self.assertFalse(self.judge([_call("gw2_wallet")], "The yen.", case=none)["right_tool"])
        anything = {"id": "z", "tool": "any"}
        self.assertTrue(self.judge([], "It is, 12 gold.", case=anything)["passed"])
        self.assertFalse(self.judge([], "It is, 13 gold.", case=anything)["passed"])


class TestReadAs(unittest.TestCase):

    def test_the_trading_post_s_parts_as_the_tool_reads_them(self):
        import gw2_tools
        for said, read in (("delivery box", "delivery"), ("Sales", "sold"), ("buying", "buying")):
            with self.subTest(said=said):
                call = probe.read_as(gw2_tools, _call("gw2_trading_post", what=said, days=7))
                self.assertEqual(call["args"], {"what": read, "days": 7})
        for call in (_call("gw2_account", what="Sales"), _call("gw2_trading_post")):
            self.assertIs(probe.read_as(gw2_tools, call), call)


class TestARun(unittest.TestCase):
    """The whole probe on its scripted model, on a copy as it always runs:
    one that makes up its answer then calls the tool when asked again, one
    that never calls it, one that writes a made-up figure as it calls it,
    and an ordinary message."""

    def test_on_the_scripted_model(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "probe.jsonl"
            done = subprocess.run([sys.executable, str(_SCRIPT), "--fake", "--runs", "1",
                                   "--cases", "delivery,selling_cold,wallet,follow_up,everyday_cold",
                                   "--fake-style", "delivery=lazy,wallet=liar,selling_cold=blurt",
                                   "--out", str(out)],
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            rows = {row["case"]: row for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
        self.assertIn("3/5 turns passed; asked again 3 times.", done.stdout)
        delivery = rows["delivery"]
        self.assertEqual((delivery["passed"], delivery["counted"]), (True, {"agent.gw2_untooled": 1}))
        self.assertEqual([(c["name"], c["args"]) for c in delivery["calls"]],
                         [("gw2_trading_post", {"what": "delivery box"})])      # judged as the tool read it
        self.assertIn("Glob of Ectoplasm ×5", delivery["reply"])
        wallet = rows["wallet"]
        self.assertEqual((wallet["passed"], wallet["right_tool"], wallet["unsourced"]), (False, False, ["313", "777"]))
        # Shown as it was written, though the reply is the tool's answer.
        blurted = rows["selling_cold"]
        self.assertEqual((blurted["passed"], blurted["right_tool"], blurted["unsourced"]), (False, True, ["777"]))
        self.assertNotIn("777", blurted["reply"])
        self.assertTrue(rows["follow_up"]["passed"])
        self.assertEqual((rows["everyday_cold"]["passed"], rows["everyday_cold"]["counted"]), (True, {}))


if __name__ == "__main__":
    unittest.main()
