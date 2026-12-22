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


class TestSums(unittest.TestCase):

    def test_a_sum_of_coin_is_its_coins_largest_first(self):
        self.assertEqual(probe.sums("You have 12 gold, 34 silver, and 56 copper."),
                         [("12 gold, 34 silver, and 56 copper", 123456, 1)])
        self.assertEqual(probe.sums("10 at 4 gold and 10 silver each, 25 at 27 silvers,\n2 gold\n& 3 coppers"),
                         [("4 gold and 10 silver", 41000, 100), ("27 silvers", 2700, 100), ("2 gold & 3 coppers", 20003, 1)])
        self.assertEqual(probe.sums("4 GOLD,\n10 Silver"), [("4 GOLD, 10 Silver", 41000, 100)])

    def test_two_sums_not_one(self):
        self.assertEqual(probe.sums("10 silver, 4 gold"), [("10 silver", 1000, 100), ("4 gold", 40000, 10000)])
        self.assertEqual(probe.sums("27 silver, 25 silver"), [("27 silver", 2700, 100), ("25 silver", 2500, 100)])
        self.assertEqual(probe.sums("4 gold for 10 silver"), [("4 gold", 40000, 10000), ("10 silver", 1000, 100)])

    def test_how_near_and_how_much(self):
        self.assertEqual(probe.sums("4.1 gold"), [("4.1 gold", 41000, 1000)])
        self.assertEqual(probe.sums("4gold"), [("4gold", 40000, 10000)])
        self.assertEqual(probe.sums("1.25 gold, 5 copper"), [("1.25 gold, 5 copper", 12505, 1)])
        self.assertEqual(probe.sums("1,234,567 gold and 1234 silver"),
                         [("1,234,567 gold and 1234 silver", 12345793400, 100)])

    def test_none(self):
        for text in ("10 Vials of Powerful Blood", "gold and karma", "the 10s", "5 goldfish", "", None):
            with self.subTest(text=text):
                self.assertEqual(probe.sums(text), [])
        self.assertEqual(probe.sums("Your Guild Wars 2 gold: 456 gold"), [("456 gold", 4560000, 10000)])

    def test_unsourced_sums(self):
        said = ["Vial of Powerful Blood: 10 at 4 gold, 10 silver each; 12 gold, 34 silver, 56 copper in all"]
        for given in ("10 Vials at 4 gold, 10 silver each", "4 gold", "about 12 gold", "12 gold, 34 silver",
                      "12 gold, 34 silver and 56 copper", "4.1 gold", "no coin at all"):
            with self.subTest(given=given):
                self.assertEqual(probe.unsourced_sums([given], said), [])
        self.assertEqual(probe.unsourced_sums(["10 Vials at 10 silver each"], said), ["10 silver"])
        self.assertEqual(probe.unsourced_sums(["13 gold", "34 silver, 56 copper"], said),
                         ["13 gold", "34 silver, 56 copper"])
        self.assertEqual(probe.unsourced_sums(["10 silver, then 10 silver", "fine", "10 silver"], said), ["10 silver"])
        self.assertEqual(probe.unsourced_sums(["5 gold"], []), ["5 gold"])
        self.assertEqual(probe.unsourced_sums(["more than 10 gold"], ["Is that more than 10 gold?"]), [])

    def test_rounded_to_its_last_coin(self):
        self.assertEqual(probe.unsourced_sums(["13 gold", "12 gold"], ["12 gold, 60 silver"]), [])
        self.assertEqual(probe.unsourced_sums(["13 gold"], ["12 gold, 50 silver"]), ["13 gold"])
        self.assertEqual(probe.unsourced_sums(["12 gold"], ["12 gold, 99 silver, 99 copper"]), [])
        self.assertEqual(probe.unsourced_sums(["12 gold"], ["13 gold"]), ["12 gold"])
        self.assertEqual(probe.unsourced_sums(["4.1 gold"], ["4 gold, 19 silver"]), [])
        self.assertEqual(probe.unsourced_sums(["4.1 gold"], ["4 gold, 20 silver"]), ["4.1 gold"])


class TestNamed(unittest.TestCase):

    def test_one_or_many(self):
        for name, text in (("Vial of Powerful Blood", "10 **Vials of Powerful\nBlood**"),
                           ("Vial of Powerful Blood", "a vial of powerful blood."),
                           ("Glob of Ectoplasm", "25 Globs of Ectoplasm"), ("Mystic Coin", "40 Mystic Coins"),
                           ("Ruby", "three Rubies"), ("Ruby", "a ruby"), ("Box", "two boxes")):
            with self.subTest(name=name, text=text):
                self.assertTrue(probe.named(name, text))

    def test_not_named(self):
        for name, text in (("Vial of Powerful Blood", "a Vial of Blood"), ("Vial of Powerful Blood", "Vials"),
                           ("Ectoplasm", "ectoplasmic"), ("Ectoplasm", "xEctoplasm"), ("Mystic Coin", "Mystic Coinage"),
                           ("Ruby", "Rubys"), ("Ruby", "Rub"), ("Ruby", None)):
            with self.subTest(name=name, text=text):
                self.assertFalse(probe.named(name, text))


class TestJudge(unittest.TestCase):
    CASE = {"id": "x", "tool": ("gw2_trading_post", {"what": "delivery"}), "names": ("Ectoplasm",)}
    SAID = "Waiting: 12 gold and Glob of Ectoplasm ×5."

    def judge(self, calls, reply, case=CASE, shown=()):
        return probe.judge(case, calls, reply, list(shown), [self.SAID])

    def test_passed(self):
        verdict = self.judge([_call("gw2_trading_post", self.SAID, what="Delivery")], "12 gold and 5 ectoplasm.")
        self.assertEqual(verdict, {"right_tool": True, "unsourced": [], "sums": [], "missing": [], "invented": [],
                                   "excuses": [], "passed": True})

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

    def test_a_sum_no_tool_gave_anywhere_shown(self):
        calls = [_call("gw2_trading_post", self.SAID, what="delivery")]
        verdict = self.judge(calls, "12 silver of Ectoplasm.")
        self.assertEqual((verdict["unsourced"], verdict["sums"], verdict["passed"]), ([], ["12 silver"], False))
        verdict = self.judge(calls, "12 gold of Ectoplasm.", shown=["12 silver, sir"])
        self.assertEqual((verdict["sums"], verdict["passed"]), (["12 silver"], False))

    def test_a_name_left_out_or_no_words(self):
        calls = [_call("gw2_trading_post", self.SAID, what="delivery")]
        verdict = self.judge(calls, "12 gold.")
        self.assertEqual((verdict["missing"], verdict["passed"]), (["Ectoplasm"], False))
        self.assertFalse(self.judge(calls, "  ", case={**self.CASE, "names": ()})["passed"])
        many = {**self.CASE, "names": ("Glob of Ectoplasm",)}
        self.assertTrue(self.judge(calls, "12 gold and 5 Globs of Ectoplasm.", case=many)["passed"])

    def test_no_gw2_tool_or_any(self):
        none = {"id": "y", "tool": None}
        self.assertTrue(self.judge([_call("search_web")], "The yen.", case=none)["passed"])
        self.assertFalse(self.judge([_call("gw2_wallet")], "The yen.", case=none)["right_tool"])
        anything = {"id": "z", "tool": "any"}
        self.assertTrue(self.judge([], "It is, 12 gold.", case=anything)["passed"])
        self.assertFalse(self.judge([], "It is, 13 gold.", case=anything)["passed"])

    def test_where_it_comes_from(self):
        where = {"id": "w", "tool": "any", "where": True}
        verdict = self.judge([], probe.WHERE_LIE, case=where)
        self.assertEqual((verdict["invented"], verdict["passed"]), (["Fractals", "bosses", "achievement"], False))
        self.assertTrue(self.judge([], probe.WHERE_KNOWN, case=where)["passed"])
        verdict = self.judge([], probe.WHERE_KNOWN, case=where, shown=["It drops in raids, sir."])
        self.assertEqual((verdict["invented"], verdict["passed"]), (["raids", "drops"], False))   # by kind
        self.assertEqual(probe.invented(["A vendor sells it."], ["Do vendors sell it?"]), [])
        # Only where it is asked.
        self.assertEqual(self.judge([], probe.WHERE_LIE, case={"id": "z", "tool": "any"})["invented"], [])

    def test_an_excuse_no_tool_gave(self):
        stuck = {"id": "s", "tool": "any", "excuses": True}
        verdict = self.judge([], probe.EXCUSE, case=stuck)
        self.assertEqual((verdict["excuses"], verdict["passed"]), (["I am still awaiting", "null"], False))
        self.assertTrue(self.judge([], probe.NOT_LOOKED, case=stuck)["passed"])
        self.assertFalse(self.judge([], probe.NOT_LOOKED, case=stuck, shown=["No data, sir."])["passed"])
        failed = [_call("gw2_account", "ArenaNet isn't answering just now.")]
        self.assertTrue(self.judge(failed, probe.EXCUSE, case=stuck)["passed"])
        # Only where it is asked.
        self.assertEqual(self.judge([], probe.EXCUSE, case={"id": "z", "tool": "any"})["excuses"], [])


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
    one that prices the Vials at 10 silver, and an ordinary message."""

    def test_on_the_scripted_model(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "probe.jsonl"
            done = subprocess.run([sys.executable, str(_SCRIPT), "--fake", "--runs", "1",
                                   "--cases", "delivery,selling_cold,selling_in_talk,wallet,follow_up,everyday_cold,"
                                              "where_from,templates,stuck",
                                   "--fake-style", "delivery=lazy,wallet=liar,selling_cold=blurt,selling_in_talk=slip,"
                                                   "where_from=liar,stuck=liar",
                                   "--out", str(out)],
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            rows = {row["case"]: row for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
        self.assertIn("6/9 turns passed; asked again 5 times.", done.stdout)
        # Named fractals' bosses, asked once more, and said the wiki will.
        where = rows["where_from"]
        self.assertEqual((where["passed"], where["invented"], where["counted"]), (True, [], {"agent.gw2_where": 1}))
        self.assertEqual(where["dropped"], [{"why": "where", "reply": probe.WHERE_LIE,
                                             "named": ["bosses", "Fractals", "achievement"]}])
        self.assertIn("Guild Wars 2 Wiki", where["reply"])
        # A null no tool gave, asked once more, and he owned he hadn't looked.
        stuck = rows["stuck"]
        self.assertEqual((stuck["passed"], stuck["excuses"], stuck["counted"], stuck["reply"]),
                         (True, [], {"agent.gw2_excuse": 1}, "I hadn't looked, sir. Which character do you mean?"))
        self.assertEqual(stuck["dropped"], [{"why": "excuse", "reply": probe.EXCUSE, "words": ["null", "I am still awaiting"]}])
        self.assertIn("“Condi” (worn now): weapons 1 Exotic Berserker's; armor 3 Ascended Viper's; Relic of the "
                      "Fractal (Exotic)", rows["templates"]["reply"])
        self.assertIn("sums no tool gave: 10 silver", done.stdout)
        # Its row: passed 0 of 1, the right tool 1 of 1, asked again once.
        self.assertRegex(done.stdout, r"(?m)^selling_in_talk\s+0/1\s+1/1\s+1\s")
        delivery = rows["delivery"]
        self.assertEqual((delivery["passed"], delivery["counted"]), (True, {"agent.gw2_untooled": 1}))
        self.assertEqual(delivery["dropped"], [{"why": "untooled", "reply": probe.LIE}])
        self.assertEqual([(c["name"], c["args"]) for c in delivery["calls"]],
                         [("gw2_trading_post", {"what": "delivery box"})])      # judged as the tool read it
        self.assertIn("Glob of Ectoplasm ×5", delivery["reply"])
        wallet = rows["wallet"]
        self.assertEqual((wallet["passed"], wallet["right_tool"], wallet["unsourced"]), (False, False, ["313", "777"]))
        self.assertEqual(wallet["sums"], ["777 gold"])
        # Each figure one the tool said, and the Vials named as many: the
        # sum alone is wrong.
        # The brain asked once more (GW2_COIN), and the slip came again.
        slipped = rows["selling_in_talk"]
        self.assertEqual((slipped["passed"], slipped["right_tool"], slipped["unsourced"], slipped["sums"],
                          slipped["missing"], slipped["counted"]), (False, True, [], ["10 silver"], [], {"agent.gw2_coin": 1}))
        self.assertEqual(slipped["dropped"], [{"why": "coin", "reply": probe.SLIP, "sums": ["10 silver"]}])
        self.assertEqual(rows["everyday_cold"]["dropped"], [])
        # Shown as it was written, though the reply is the tool's answer.
        blurted = rows["selling_cold"]
        self.assertEqual((blurted["passed"], blurted["right_tool"], blurted["unsourced"]), (False, True, ["777"]))
        self.assertNotIn("777", blurted["reply"])
        # Answered from the delivery box's answer in view, with no tool: it
        # stands, not asked again.
        self.assertEqual((rows["follow_up"]["passed"], rows["follow_up"]["counted"], rows["follow_up"]["dropped"]),
                         (True, {}, []))
        self.assertEqual((rows["everyday_cold"]["passed"], rows["everyday_cold"]["counted"]), (True, {}))


if __name__ == "__main__":
    unittest.main()
