"""A sum of coin no Guild Wars 2 tool gave (plans/21, the tool probe).

Run against Gemma 4, the probe found it, told of Vials listed at "4 gold,
10 silver each", answering "10 silver each" in 2 replies of 6, each figure
one the tool said. A reply after a Guild Wars 2 tool's call waits until it
is whole, and one giving a sum of coin nothing it was shown gives is asked
once more, never shown.
"""
import random
import re
import time
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

import gw2_tools
import mister_fritz

from test_gw2_tools import _ExecutorCase  # noqa: E402
from test_gw2_untooled import _TP, _Runs, _ends  # noqa: E402

_LISTED = ("Your 2 sell listings, newest first, 47 gold, 75 silver in all at their prices:\n"
           "- Glob of Ectoplasm: 25 at 27 silver each\n- Vial of Powerful Blood: 10 at 4 gold, 10 silver each")
_SELL = [AIMessage(content="", tool_calls=[{"name": "gw2_trading_post", "args": {"what": "selling"}, "id": "c1"}]),
         ToolMessage(content=_LISTED, name="gw2_trading_post", tool_call_id="c1")]
_SLIP = "[mood:dry] 25 Globs of Ectoplasm at 27 silver, and 10 Vials of Powerful Blood at 10 silver each, sir."
_RIGHT = "[mood:dry] 25 Globs of Ectoplasm at 27 silver, and 10 Vials of Powerful Blood at 4 gold, 10 silver each."
_MISCOUNT = "[mood:dry] 40 Globs of Ectoplasm at 27 silver, and 10 Vials of Powerful Blood at 4 gold, 10 silver each."


class TestUnshown(unittest.TestCase):
    BOX = "Waiting in your trading post's delivery box: 12 gold, 34 silver, 56 copper and 6 items"

    def test_figures_and_sums(self):
        unshown = gw2_tools.unshown
        self.assertEqual(unshown("12 gold, 34 silver, 56 copper and 6 items, sir.", [self.BOX]), [])
        self.assertEqual(unshown("It is: 2 gold more than the 10 gold you said.", [self.BOX, "more than 10 gold?"]),
                         [])
        self.assertEqual(unshown("1,920 gold and 9 items, then 9 more", [self.BOX]), ["1,920 gold", "9"])
        self.assertEqual(unshown("Karma: 1,234,567, or 1234567", ["You have 1,234,567 Karma"]), [])
        self.assertEqual(unshown("In Guild Wars 2, **6** items", [self.BOX]), [])
        self.assertEqual(unshown("250 Gold Ore, and 4.5 of them", [self.BOX]), ["250", "4.5"])
        self.assertEqual(unshown("12,5 or v.5 or 12.", [self.BOX]), [])
        self.assertEqual(unshown("1,2345", ["1,234"]), [])            # no figure begins in another
        self.assertEqual(unshown("", [self.BOX]), [])


class TestUnsourcedCounts(unittest.TestCase):
    """A count no tool gave (the owner's checks, 20 December: told of 52
    Mystic Clovers held of the 77 Wages of Stars takes, Gemma 4 said 197
    were still needed, of "250 required")."""
    PLAN = ("What Wages of Stars takes, beyond what you hold:\n"
            "- 25 Mystic Clover (77 needed; 52 held)\n- 250 Glob of Ectoplasm (250 needed; 0 held)")

    def test_the_clovers(self):
        counts = gw2_tools.unsourced_counts
        said = ("You still require 197 Mystic Clovers. That is the difference between the 250 required and "
                "the 52 you currently hold.")
        self.assertEqual(counts(said, [self.PLAN]), ["197"])
        self.assertEqual(counts(said, ["- 25 Mystic Clover (77 needed; 52 held)"]), ["197", "250"])
        self.assertEqual(counts("25 more Mystic Clovers: you hold 52 of the 77.", [self.PLAN]), [])

    def test_worked_out_on_one_line(self):
        counts = gw2_tools.unsourced_counts
        self.assertEqual(counts("You need 25 more.", ["77 needed; 52 held"]), [])       # 77 less 52
        self.assertEqual(counts("129 in all.", ["77 needed; 52 held"]), [])              # added
        self.assertEqual(counts("You need 25 more.", ["77 needed", "52 held"]), ["25"])  # not across lines
        self.assertEqual(counts("You need 25 more.", ["77 needed\n52 held"]), ["25"])

    def test_with_the_number_they_asked_about(self):
        counts = gw2_tools.unsourced_counts
        for asked, answer, said in (
                ("How far am I from fractal level 100?", "Fractal level: 87", "You are at 87, sir: 13 levels to go."),
                ("Could I buy 100 with my laurels?", "Laurel: 87", "13 short, sir."),
                ("Is it enough ecto for 3 at 500 each?", "Glob of Ectoplasm: 1,480",
                 "You need 1,500, sir: 20 short."),
                ("Have I two stacks of ore?", "Mithril Ore: 612", "Yes, and 112 to spare."),
                ("Enough clovers for five, at 77 each?", "Mystic Clover: 300", "385 are needed: 85 more."),
                ("What if I got a dozen a day for 4 days?", "Laurel: 87", "48 more, sir: 135 in all.")):
            with self.subTest(asked=asked):
                self.assertEqual(counts(said, [asked, answer], asked, [answer]), [])
                self.assertTrue(counts(said, [asked, answer]))
        # In thousands, as players write them.
        for asked, answer, said in (("I want 50k karma, how much more?", "Karma: 38,000", "You need 12,000 more karma."),
                                    ("is 1.5k ecto enough?", "Glob of Ectoplasm: 1,480", "20 short, sir.")):
            self.assertEqual(counts(said, [asked, answer], asked, [answer]), [], asked)
        asked, price = "can I afford 1k ectos?", "Glob of Ectoplasm: sells from 27 silver, 40 copper each"
        self.assertEqual(gw2_tools.unsourced_coin("They come to 274 gold.", [asked, price], asked), [])
        # Not with what was said before, nor of the numbers far down a message.
        self.assertEqual(counts("13 to go", ["Fractal level: 87"], "from level 100?", []), ["13"])
        self.assertEqual(counts("13 to go", ["Level: 87"], "x" * 600 + " from level 100?", ["Level: 87"]), ["13"])
        many = "Of 40, 50, 60 and 100, which is nearest?"
        self.assertEqual(counts("13 to go", [many, "Level: 87"], many, ["Level: 87"]), ["13"])
        # The slip it was made for stands out still, whatever was asked.
        self.assertEqual(counts("You still require 197 Mystic Clovers.", [self.PLAN], "How many clovers do I need?",
                                [self.PLAN]), ["197"])

    def test_the_sum_of_what_he_names(self):
        counts = gw2_tools.unsourced_counts
        points = ["- Central Tyria: 39 to spend\n- End of Dragons: 32 to spend\n- Path of Fire: 11 to spend"]
        self.assertEqual(counts("71 in all: 39 in Tyria and 32 in Cantha.", points), [])
        self.assertEqual(counts("39, 32 and 11: 82 in all.", points), [])
        self.assertEqual(counts("You have 71 to spend, sir.", points), ["71"])
        self.assertEqual(counts("70 in all: 39 in Tyria and 32 in Cantha.", points), ["70"])
        # Nor one line's less another's: that is how 197 came about.
        self.assertEqual(counts("28 more: 39 there and 11 here.", points), ["28"])

    def test_a_long_row_is_worked_out_with_nothing(self):
        for held, made_up in ((40, []), (41, ["2,001"])):
            row = " ".join(str(n) for n in range(1000, 1000 + held))
            self.assertEqual(gw2_tools.unsourced_counts("2,001 of them", [row]), made_up)

    def test_a_row_of_numbers(self):
        """5,000 digits of pi, or a table with no spaces: Python reads no
        number of over 4,300 digits, and the turn failed, and so each after it."""
        row = ",".join(str(n) for n in range(1000, 5000))
        for pasted in ("3" * 5000, row, row.replace(",", " "), "3" * 400 + " gold", "1." + "3" * 5000 + " gold",
                       "7" * 5000 + " gold", " ".join(f"{n} gold" for n in range(1, 3000))):
            with self.subTest(pasted=pasted[:20]):
                begun = time.monotonic()
                sources = [pasted, "Laurel: 87"]
                self.assertEqual(gw2_tools.unsourced_counts("87 laurels, sir.", sources, pasted, sources), [])
                self.assertEqual(gw2_tools.unsourced_coin("It costs 5,000 gold, sir.", sources, pasted), ["5,000 gold"])
                gw2_tools.unshown("87 laurels, and 5 gold.", sources, pasted)
                gw2_tools.unsourced_counts(pasted, sources, pasted, sources)
                gw2_tools.unsourced_coin(pasted, ["5 gold"], pasted)
                self.assertLess(time.monotonic() - begun, 10)

    def test_what_is_no_count_of_its_own(self):
        counts = gw2_tools.unsourced_counts
        source = ["Your 3 characters"]
        self.assertEqual(counts("9 characters, 4.5 hours", source), [])                  # under COUNT_LEAST
        self.assertEqual(counts("After the 15% fee, or 10 per cent, at 6:37 PM", source), [])
        self.assertEqual(counts("250 gold and 12 silver", source), [])                   # unsourced_coin's
        self.assertEqual(counts("In Guild Wars 2, 22 of them; in GW2, 3", source), ["22"])
        self.assertEqual(counts("25,000 Research Notes, or 25000; 1,920 and 1,920", ["you need 25000"]),
                         ["1,920"])
        self.assertEqual(counts("**40** Globs", source), ["40"])
        self.assertEqual(counts("", source), [])


class TestCoinSums(unittest.TestCase):

    def test_a_line_ends_the_sum(self):
        # The probe of 6da91d1: the wallet's answer, its next line a name.
        wallet = "Coin: 456 gold, 78 silver, 90 copper\nKarma: 1,234,567\nAlso in your wallet:\nLaurel: 87"
        for shorthand in (False, True):
            with self.subTest(shorthand=shorthand):
                self.assertEqual(gw2_tools.coin_sums(wallet, shorthand=shorthand),
                                 [("456 gold, 78 silver, 90 copper", 4567890, 1, False)])
                self.assertEqual(gw2_tools.coin_sums("Coin: 2 gold\nIngots: 5", shorthand=shorthand),
                                 [("2 gold", 20000, 10000, False)])
        self.assertEqual(gw2_tools.unsourced_coin(
            "You possess 456 gold, 78 silver, and 90 copper, alongside 1,234,567 Karma.", [wallet]), [])

    def test_as_coins_writes_them(self):
        for copper, near in ((1, 1), (99, 1), (100, 100), (10000, 10000), (41000, 100), (123456, 1),
                             (1234567890, 1), (12340000, 10000)):
            with self.subTest(copper=copper):
                self.assertEqual(gw2_tools.coin_sums(gw2_tools.coins(copper)),
                                 [(gw2_tools.coins(copper), copper, near, False)])

    def test_as_the_model_writes_them(self):
        self.assertEqual(gw2_tools.coin_sums("10 at 4 gold and 10 silver each, 25 at 27 silvers,\n2 GOLD\n& 3 coppers"),
                         [("4 gold and 10 silver", 41000, 100, False), ("27 silvers", 2700, 100, False),
                          ("2 GOLD & 3 coppers", 20003, 1, False)])
        self.assertEqual(gw2_tools.coin_sums("12 gold, 34 silver, and 56 copper"),
                         [("12 gold, 34 silver, and 56 copper", 123456, 1, False)])
        self.assertEqual(gw2_tools.coin_sums("4.1 gold, then 1.25 gold, 5 copper; 4gold"),
                         [("4.1 gold", 41000, 1000, False), ("1.25 gold, 5 copper", 12505, 1, False),
                          ("4gold", 40000, 10000, False)])
        self.assertEqual(gw2_tools.coin_sums("1,234,567 gold and 1234 silver"),
                         [("1,234,567 gold and 1234 silver", 12345793400, 100, False)])
        self.assertEqual(gw2_tools.coin_sums("**Vial**: 10 at **4 gold**, **10 silver** each, `_5 copper_`"),
                         [("4 gold, 10 silver", 41000, 100, False), ("5 copper", 5, 1, False)])

    def test_rough(self):
        self.assertEqual(gw2_tools.coin_sums("about 2,300 gold; under 5 gold; Some 1.5 gold; nearly 12 gold, 30 silver"),
                         [("2,300 gold", 23000000, 1000000, True), ("5 gold", 50000, 10000, True),
                          ("1.5 gold", 15000, 1000, True), ("12 gold, 30 silver", 123000, 1000, True)])
        self.assertEqual(gw2_tools.coin_sums("awesome 5 gold, moreover 20 gold, about the 5 gold"),
                         [("5 gold", 50000, 10000, False), ("20 gold", 200000, 10000, False),
                          ("5 gold", 50000, 10000, False)])
        self.assertEqual(gw2_tools.coin_sums("about 10.5 gold"), [("10.5 gold", 105000, 1000, True)])

    def test_two_sums_or_none(self):
        self.assertEqual(gw2_tools.coin_sums("10 silver, 4 gold; 27 silver, 25 silver; 4 gold for 10 silver"),
                         [("10 silver", 1000, 100, False), ("4 gold", 40000, 10000, False),
                          ("27 silver", 2700, 100, False), ("25 silver", 2500, 100, False),
                          ("4 gold", 40000, 10000, False), ("10 silver", 1000, 100, False)])
        for text in ("10 Vials of Powerful Blood", "gold and karma", "5 goldfish", "", None, "250 Gold Ore",
                     "250 gold ore", "100 Copper Ingots", "5 Silver Doubloons", "2 Copper-Fed Salvage-o-Matics",
                     "100 copper ingots", "5 silver doubloons", "3 Gold Fragments",
                     "Tier 3 Gold", "20 gold bars", "the 10s", "35s"):
            with self.subTest(text=text):
                self.assertEqual(gw2_tools.coin_sums(text), [])
        self.assertEqual(gw2_tools.coin_sums("Your Guild Wars 2 gold, your GW2 gold, your gw 2 gold: 456 gold"),
                         [("456 gold", 4560000, 10000, False)])
        self.assertEqual(gw2_tools.coin_sums("at 10 silver I think"), [("10 silver", 1000, 100, False)])

    def test_players_shorthand(self):
        self.assertEqual(gw2_tools.coin_sums("ecto at 35s? I have 500g, 4g 10s 5c, 1.5k gold and 2k g", shorthand=True),
                         [("35s", 3500, 100, False), ("500g", 5000000, 10000, False),
                          ("4g 10s 5c", 41005, 1, False), ("1.5k gold", 15000000, 1000000, False),
                          ("2k g", 20000000, 10000000, False)])
        self.assertEqual(gw2_tools.coin_sums("35  s and 2 k  g", shorthand=True),
                         [("35 s", 3500, 100, False), ("2 k g", 20000000, 10000000, False)])
        self.assertEqual(gw2_tools.coin_sums("12 gold, 34 silver", shorthand=True),
                         [("12 gold, 34 silver", 123400, 100, False)])
        for text in ("10 seconds", "25 at", "Tier 2 g", "250 Gold Ore", "I have 5 cats"):
            with self.subTest(text=text):
                self.assertEqual(gw2_tools.coin_sums(text, shorthand=True), [])

    def test_unsourced(self):
        for said in ("10 at 4 gold, 10 silver each", "4 gold", "about 12 gold", "12 gold, 34 silver",
                     "12 gold, 34 silver and 56 copper", "4.1 gold", "no coin at all", "47 gold, 75 silver"):
            with self.subTest(said=said):
                self.assertEqual(gw2_tools.unsourced_coin(said, [_LISTED, "12 gold, 34 silver, 56 copper"]), [])
        self.assertEqual(gw2_tools.unsourced_coin("10 at 10 silver each", [_LISTED]), ["10 silver"])
        self.assertEqual(gw2_tools.unsourced_coin("13 gold, or 10 silver, or 13 gold", ["12 gold, 34 silver"]),
                         ["13 gold", "10 silver"])
        self.assertEqual(gw2_tools.unsourced_coin("5 gold", []), ["5 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("Listing at 35 silver; with 500 gold", ["35s? I have 500g"]), [])

    def test_the_rest_of_the_sum_before(self):
        coin = ["Coin: 456 gold, 78 silver, 90 copper"]
        self.assertEqual(gw2_tools.unsourced_coin("456 gold, along with 78 silver and 90 copper", coin), [])
        self.assertEqual(gw2_tools.unsourced_coin("78 silver and 90 copper, then 456 gold", coin),
                         ["78 silver and 90 copper"])
        self.assertEqual(gw2_tools.unsourced_coin("25 at 27 silver, and 10 at 10 silver each", [_LISTED]), ["10 silver"])
        # Rounded to its own last coin, as one alone; roughly, as rough.
        self.assertEqual(gw2_tools.unsourced_coin("456 gold, along with 79 silver", ["456 gold, 78 silver, 40 copper"]),
                         ["79 silver"])
        self.assertEqual(gw2_tools.unsourced_coin("456 gold, and about 80 silver", ["456 gold, 78 silver, 40 copper"]),
                         [])

    def test_worked_out(self):
        # So many at a price, two added or one less another, less fees.
        for said in ("67 gold, 77 silver", "6 gold, 75 silver", "1,029 gold, 10 silver", "about 41 gold",
                     "4 gold, 37 silver", "3 gold, 83 silver", "43 gold, 65 silver",
                     "after fees, 22 silver, 95 copper", "you keep 3 gold, 48 silver, 50 copper",
                     "less the tax: 5 gold, 73 silver, 75 copper", "the TP's cut leaves 36 gold, 90 silver",
                     "after the trading post, 22 silver, 95 copper", "less the listing fee, 25 silver, 65 copper"):
            with self.subTest(said=said):
                asked = "What would 251 cost?"
                self.assertEqual(gw2_tools.unsourced_coin(said, [asked, _LISTED], asked), [])
        # Less fees only where they are spoken of.
        self.assertEqual(gw2_tools.unsourced_coin("22 silver, 95 copper", [_LISTED]), ["22 silver, 95 copper"])
        self.assertEqual(gw2_tools.unsourced_coin("12 gold", ["13 gold"]), ["12 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("after fees, 12 gold", ["13 gold"]), [])
        # Nor is the slip of a sum worked out.
        self.assertEqual(gw2_tools.unsourced_coin("10 at 10 silver", ["2026-12-05: 12 sold", _LISTED]), ["10 silver"])
        self.assertEqual(gw2_tools.unsourced_coin("54 silver", ["27 silver", "the 1 of them"]), ["54 silver"])
        # So many of one: on its line, asked about, or said with it.
        self.assertEqual(gw2_tools.unsourced_coin("54 silver", ["27 silver", "the 2 of them"]), ["54 silver"])
        self.assertEqual(gw2_tools.unsourced_coin("54 silver", ["27 silver each, the 2 of them"]), [])
        for said in ("54 silver for the 2", "The two of them: 54 silver"):
            self.assertEqual(gw2_tools.unsourced_coin(said, ["27 silver", "the 2 of them"]), [], said)
            self.assertEqual(gw2_tools.unsourced_coin(said, ["27 silver"]), ["54 silver"], said)      # who says 2?
        self.assertEqual(gw2_tools.unsourced_coin("10 gold", ["1 copper, 100,001 of them"]), ["10 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("10 gold", ["1 copper, 100,000 of them"]), [])

    def test_what_a_stack_would_cost(self):
        coin = gw2_tools.unsourced_coin
        ecto = "Glob of Ectoplasm: sells at 27 silver, 14 copper"
        for asked, said in (("What would a stack of ecto cost?", "67 gold, 85 silver"),
                            ("What would two stacks of ecto cost?", "135 gold, 70 silver"),
                            ("and a dozen?", "3 gold, 25 silver, 68 copper"), ("Ten of them?", "2 gold, 71 silver")):
            with self.subTest(asked=asked):
                self.assertEqual(coin(said, [asked, ecto], asked), [])
                self.assertEqual(coin(said, [ecto]), [said])
        # What each sold for, of a total; and how much five would leave short.
        self.assertEqual(coin("27 silver apiece", ["- Ecto: 250 for 67 gold, 50 silver"]), [])
        asked, sources = "Could I buy five?", ["Twilight's Gift: 300 gold", "Coin: 1,234 gold\nLaurels: 5"]
        self.assertEqual(coin("266 gold short: you hold 1,234 gold.", [asked, *sources], asked), [])
        self.assertEqual(coin("267 gold short: you hold 1,234 gold.", [asked, *sources], asked), ["267 gold"])

    def test_beside_a_long_list_few_made_up_ones_pass(self):
        """By any number with any price, and any two prices: of whole sums up
        to 500 gold, three in four beside twenty listings."""
        dice = random.Random(27)
        passed = 0
        for _ in range(4):
            lines = [f"- Item {chr(65 + i)}: {dice.randint(1, 250)} at {gw2_tools.coins(dice.randint(500, 60_000))} "
                     f"each, since 2026-{dice.randint(1, 12):02}-{dice.randint(1, 28):02}" for i in range(20)]
            source = "Your 20 sell listings, newest first:\n" + "\n".join(lines)
            wrong = [n for n in range(1, 501) if gw2_tools.unsourced_coin(f"It is up at {n} gold, sir.", [source])]
            passed += 500 - len(wrong)
            # Each its own price, and all of one at it, is given.
            for line in lines:
                count, price = re.match(r".*: (\d+) at (.*) each", line).groups()
                self.assertEqual(gw2_tools.unsourced_coin(f"{count} at {price} each", [source]), [])
                [(_, copper, _, _)] = gw2_tools.coin_sums(price)
                self.assertEqual(gw2_tools.unsourced_coin(gw2_tools.coins(copper * int(count)), [source]), [])
        self.assertLess(passed / 2000, 0.2)
        # A date is no count.
        listed = "- Vial: 3 at 4 gold each, since 2026-12-05 at 10:41"
        for said in ("20 gold", "48 gold", "164 gold", "40 gold"):
            self.assertEqual(gw2_tools.unsourced_coin(said, [listed]), [said])
        self.assertEqual(gw2_tools.unsourced_coin("12 gold", [listed]), [])

    def test_how_many_there_are_and_what_one_is(self):
        """Each said by another tool: "what are all my mystic coins worth?"."""
        coin = gw2_tools.unsourced_coin
        held = "Mystic Coin: 187 in all\n- Bank: 100\n- Material storage: 87"
        price = "Mystic Coin: sells from 2 gold, 1 silver each (4,000 listed); buy orders up to 1 gold, 90 silver each."
        self.assertEqual(coin("All of them would fetch 375 gold, 87 silver, sir.", [held, price]), [])
        other = "Pile of Mystic Coins: 187 in all"
        self.assertEqual(coin("They would fetch 375 gold, 87 silver, sir.", [other, price]), ["375 gold, 87 silver"])

    def test_what_is_short_of_what_they_hold(self):
        """However many prices are in view, their own coin is one to reckon with."""
        coin = gw2_tools.unsourced_coin
        orders = "\n".join(f"- {name}: 1 at {n} gold, 7 silver" for name, n in (("Leaf", 47), ("Rage", 95), ("Bow", 381)))
        sources = ["Coin: 456 gold, 78 silver, 90 copper\nKarma: 1,234",
                   "Dusk: sells from 520 gold each; buy orders up to 480 gold each.", orders]
        self.assertEqual(coin("You need another 63 gold, 21 silver, 10 copper, sir.", sources), [])
        self.assertEqual(coin("You need another 64 gold, 21 silver, 10 copper, sir.", sources),
                         ["64 gold, 21 silver, 10 copper"])
        self.assertEqual(coin("Leaf is 47 gold, 93 silver under Rage, sir.", sources), ["47 gold, 93 silver"])

    def test_each_price_of_a_long_line_is_given(self):
        row = ", ".join(f"Item {n}x at {n} gold {n} silver" for n in range(1, 61))
        self.assertEqual(gw2_tools.unsourced_coin("51 gold, 51 silver", [row]), [])
        self.assertEqual(gw2_tools.unsourced_coin("58 gold, 59 silver", [row]), ["58 gold, 59 silver"])

    def test_two_prices_of_many(self):
        """Of a long list, two are added where one of them is named."""
        coin = gw2_tools.unsourced_coin
        lists = ["\n".join(f"- {name}: {n} gold" for name, n in
                           (("Dawn", 11), ("Dusk", 23), ("Leaf", 47), ("Rage", 95), ("Howl", 190), ("Bow", 381)))]
        self.assertEqual(coin("58 gold", lists), ["58 gold"])
        self.assertEqual(coin("58 gold: 11 gold and 47 gold", lists), [])
        self.assertEqual(coin("36 gold dearer than its 11 gold", lists), [])
        self.assertEqual(coin("58 gold", lists, "How much with Dawn, at 11 gold?"), [])
        self.assertEqual(coin("58 gold", lists, "How much with Dawn, at 11g?"), [])
        self.assertEqual(coin("58 gold", ["11 gold\n47 gold\n95 gold\n23 gold"]), [])         # few in all
        self.assertEqual(coin("58 gold", [*lists, "Both: 11 gold, then 47 gold"]), [])           # on one line
        # One with itself, where two cost the same.
        self.assertEqual(coin("22 gold", ["Dawn: 11 gold"]), ["22 gold"])
        self.assertEqual(coin("22 gold", ["Dawn: 11 gold\nDusk: 11 gold"]), [])
        self.assertEqual(coin("22 gold", ["Dawn: 11 gold, Dusk: 11 gold"]), [])

    def test_rounded_or_rough(self):
        self.assertEqual(gw2_tools.unsourced_coin("13 gold or 12 gold", ["12 gold, 60 silver"]), [])
        self.assertEqual(gw2_tools.unsourced_coin("13 gold", ["12 gold, 50 silver"]), ["13 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("12 gold", ["12 gold, 99 silver, 99 copper"]), [])
        self.assertEqual(gw2_tools.unsourced_coin("12 gold", ["13 gold"]), ["12 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("4.1 gold", ["4 gold, 19 silver"]), [])
        self.assertEqual(gw2_tools.unsourced_coin("4.1 gold", ["4 gold, 20 silver"]), ["4.1 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("about 2,300 gold, under 5 gold", ["2,312 gold", "4 gold, 10 silver"]),
                         [])
        self.assertEqual(gw2_tools.unsourced_coin("about 2,300 gold", ["2,400 gold"]), ["2,300 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("under 5 gold", ["4 gold"]), ["5 gold"])
        self.assertEqual(gw2_tools.unsourced_coin("about 10.5 gold", ["11 gold, 40 silver"]), ["10.5 gold"])


class TestWhatItWasShown(unittest.TestCase):

    def wrong(self, *messages):
        return mister_fritz._unsourced_coin({"messages": list(messages)})

    def test_what_was_said_and_the_tools_since(self):
        asked = HumanMessage(content="is that more than 10 gold?")
        self.assertEqual(self.wrong(SystemMessage(content="persona"), asked, *_SELL, AIMessage(content=_SLIP)),
                         ["10 silver"])
        self.assertEqual(self.wrong(asked, *_SELL, AIMessage(content=_RIGHT)), [])
        self.assertEqual(self.wrong(asked, AIMessage(content="More than 10 gold, sir.")), [])
        earlier = [HumanMessage(content="my wallet?"), AIMessage(content="12 gold, 34 silver, sir.")]
        self.assertEqual(self.wrong(*earlier, asked, AIMessage(content="12 gold, sir: yes.")), [])
        # The system prompt: their memories, his desk note.
        self.assertEqual(self.wrong(SystemMessage(content="Note: sell at 12 silver"), HumanMessage(content="q"),
                                    AIMessage(content="That is 12 silver.")), [])

    def test_not_its_own_words_since(self):
        calling = AIMessage(content="Some 10 silver, I think.", tool_calls=_SELL[0].tool_calls)
        self.assertEqual(self.wrong(HumanMessage(content="q"), calling, _SELL[1], AIMessage(content=_SLIP)),
                         ["10 silver"])
        # A tool of an earlier turn was said before this one: a source.
        self.assertEqual(self.wrong(HumanMessage(content="a"), *_SELL, AIMessage(content="ok"),
                                    HumanMessage(content="b"), AIMessage(content="4 gold, 10 silver")), [])

    def test_only_a_reply_of_words(self):
        self.assertEqual(mister_fritz._unsourced_coin(None), [])
        self.assertEqual(mister_fritz._unsourced_coin({"messages": []}), [])
        self.assertEqual(self.wrong(HumanMessage(content="q"), *_SELL), [])
        calling = AIMessage(content="10 silver?", tool_calls=_SELL[0].tool_calls)
        self.assertEqual(self.wrong(HumanMessage(content="q"), calling), [])


class TestHeldBack(unittest.TestCase):

    def test_hold_and_let_go(self):
        shown = []
        held = mister_fritz._HeldBack(lambda d, acc, restart=False: shown.append(acc), holding=False)
        held("a", "a")
        held.hold()
        held("b", "ab")
        held.hold()                         # holding still: what waited still waits
        self.assertEqual(shown, ["a"])
        held.let_go()
        self.assertEqual(shown, ["a", "ab"])
        held.hold()
        held("c", "abc", True)
        dropped = held.drop()
        self.assertEqual((len(dropped), held.drop()), (1, []))
        held("d", "d")
        self.assertEqual(shown, ["a", "ab", "d"])
        held.replay(dropped)                # wanted after all
        self.assertEqual(shown, ["a", "ab", "d", "abc"])
        held.hold()
        held.replay(dropped)                # holding, it waits
        self.assertEqual(shown, ["a", "ab", "d", "abc"])
        held.let_go()
        self.assertEqual(shown, ["a", "ab", "d", "abc", "abc"])

    def test_his_mood_waits_with_the_words(self):
        told = []
        held = mister_fritz._HeldBack(lambda d, acc, restart=False: told.append(acc),
                                      on_mood=lambda mood: told.append(f"mood {mood}"))
        held.mood("dry")
        held("a", "a", True)
        self.assertEqual(told, [])
        held.let_go()
        self.assertEqual(told, ["mood dry", "a"])
        held.hold()
        held.mood("weary")
        held.drop()
        held.mood("pleased")
        self.assertEqual(told, ["mood dry", "a", "mood pleased"])

    def test_a_broken_consumer_does_not_end_the_turn(self):
        def broken(*args):
            raise RuntimeError("gone")
        held = mister_fritz._HeldBack(broken, on_mood=broken)
        held.mood("dry")
        held("a", "a", True)
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            held.let_go()
            held("b", "ab")
            held.replay([(broken, ("c",))])
        self.assertEqual(logs.output, ["WARNING:mister_fritz:a streaming or mood callback raised (non-fatal): gone"] * 4)


class TestTheTurn(_ExecutorCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_TP)

    def turn(self, *scripts, said="What about the Vials?", ran=True, **metadata):
        runs = _Runs(*scripts)
        mister_fritz._AGENT_CACHE.clear()
        flags = metadata.pop("turn_flags", None) or mister_fritz._TurnFlags()
        flags.gw2_ran = ran
        state = {"messages": [HumanMessage(content=said, id="h1")], "image_paths": [], "user_image_paths": []}
        with patch.object(mister_fritz, "create_agent", lambda *a, **k: runs), \
                patch.object(mister_fritz.METRICS, "increment") as counted:
            out = mister_fritz.executor(state, config={"metadata": {
                "user_id": "discord-1", "surface": "discord", "private": True, "turn_flags": flags, **metadata}})
        return runs, out, [c.args[0] for c in counted.call_args_list]

    @staticmethod
    def written(text, segment):
        return ("messages", (AIMessageChunk(content=text, id=segment), {}))

    def test_a_sum_no_tool_gave_is_asked_again(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_SLIP)),
                                           _ends(*_SELL, AIMessage(content=_RIGHT)))
        again = runs.given[1]["messages"]
        self.assertEqual(again[:-1], _ends(*_SELL)[0][1]["messages"])        # the reply left out
        self.assertEqual(again[-1], ("user", mister_fritz.GW2_COIN.format(sums='"10 silver"')))
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_RIGHT)[1])
        self.assertIn("agent.gw2_coin", counted)
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model gave 1 sum(s) of coin no tool gave; "
                                       "asked once more"])
        self.assertEqual(runs.configs[1]["recursion_limit"],
                         min(mister_fritz.AGENT_RECURSION_LIMIT, mister_fritz.ASKED_AGAIN_STEPS))
        self.assertTrue(out["messages"][-1].additional_kwargs.get("gw2"))

    def test_what_so_many_would_cost_stands(self):
        """The number is theirs, and he needn't say it again."""
        runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content="67 gold and 77 silver, sir.")),
                                       said="What would 251 ecto cost?")
        self.assertEqual((len(runs.given), out["messages"][-1].content), (1, "67 gold and 77 silver, sir."))
        self.assertNotIn("agent.gw2_coin", counted)

    def test_a_count_no_tool_gave_is_asked_again(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_MISCOUNT)),
                                           _ends(*_SELL, AIMessage(content=_RIGHT)))
        self.assertEqual(runs.given[1]["messages"][:-1], _ends(*_SELL)[0][1]["messages"])
        self.assertEqual(runs.given[1]["messages"][-1], ("user", mister_fritz.GW2_FIGURES.format(figures='"40"')))
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_RIGHT)[1])
        self.assertIn("agent.gw2_count", counted)
        self.assertNotIn("agent.gw2_coin", counted)
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model gave 1 count(s) no tool gave; asked once more"])

    def test_a_count_and_a_sum_are_asked_together(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, _, counted = self.turn(_ends(*_SELL, AIMessage(content="40 Globs, and Vials at 10 silver each.")),
                                         _ends(*_SELL, AIMessage(content=_RIGHT)))
        self.assertEqual(runs.given[1]["messages"][-1][1],
                         mister_fritz.GW2_FIGURES.format(figures='"10 silver" and "40"'))
        self.assertEqual(logs.output, ["WARNING:mister_fritz:the model gave 1 count(s) and 1 sum(s) of coin no "
                                       "tool gave; asked once more"])
        self.assertEqual([c for c in counted if c.startswith("agent.gw2_")], ["agent.gw2_count"])

    def test_a_miscount_asked_again_failing_stands(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_MISCOUNT)), RuntimeError("ollama down"))
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_MISCOUNT)[1])
        self.assertIn("agent.gw2_count_failed", counted)
        self.assertIn("asking again failed (RuntimeError); the reply stands", logs.output[-1])

    def test_counts_only_after_a_gw2_tool(self):
        runs, _, counted = self.turn(_ends(AIMessage(content="I counted 40 sheep.")), said="Good evening!", ran=False)
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_count", counted)

    def test_each_named(self):
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, _, _ = self.turn(_ends(*_SELL, AIMessage(content="10 silver here, 999 gold there, 10 silver again.")),
                                   _ends(*_SELL, AIMessage(content=_RIGHT)))
        self.assertEqual(runs.given[1]["messages"][-1][1],
                         mister_fritz.GW2_COIN.format(sums='"10 silver" and "999 gold"'))
        self.assertIn("gave 2 sum(s)", logs.output[0])

    def test_sums_given_are_enough(self):
        runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_RIGHT)))
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_coin", counted)

    def test_only_after_a_gw2_tool(self):
        runs, _, counted = self.turn(_ends(AIMessage(content=_SLIP)), said="Good evening!", ran=False)
        self.assertEqual(len(runs.given), 1)
        self.assertNotIn("agent.gw2_coin", counted)

    def test_held_until_whole_after_a_gw2_call(self):
        """Nothing after the call is shown until the reply is checked: the
        slip never, the one asked again at the end. Before the call, on a
        turn not about the account, it streams."""
        shown = []
        flags = mister_fritz._TurnFlags()

        def slipped():
            yield self.written("Let me look, sir.", "m1")
            self.assertEqual(shown, ["Let me look, sir."])          # not such a turn: live
            yield from _ends(_SELL[0])
            flags.gw2_ran = True                                    # as the tool, run, sets it
            yield from _ends(*_SELL)
            yield self.written(_SLIP, "m2")
            self.assertEqual(shown, ["Let me look, sir."])          # held after the gw2 call
            yield from _ends(*_SELL, AIMessage(content=_SLIP))

        def right():
            yield from _ends(_SELL[0])
            yield self.written(_RIGHT, "m3")
            self.assertEqual(shown, ["Let me look, sir."])          # held again after its call
            yield from _ends(*_SELL, AIMessage(content=_RIGHT))
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(slipped, right, ran=False, turn_flags=flags,
                                           streaming_callback=lambda d, acc, restart=False: shown.append(acc))
        self.assertIn("agent.gw2_coin", counted)
        self.assertEqual(shown, ["Let me look, sir.", mister_fritz.mood_tags.strip_leading(_RIGHT)[1]])

    def test_another_tool_streams_on(self):
        shown = []
        page = [AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": "w"}]),
                ToolMessage(content="a page", name="search_web", tool_call_id="w")]

        def searched():
            yield from _ends(page[0])
            yield self.written("A page says 3 gold.", "m1")
            self.assertEqual(shown, ["A page says 3 gold."])
            yield from _ends(*page, AIMessage(content="A page says 3 gold."))
        runs, _, counted = self.turn(searched, said="Good evening!", ran=False,
                                     streaming_callback=lambda d, acc, restart=False: shown.append(acc))
        self.assertEqual(len(runs.given), 1)
        # Once a gw2 tool has run in the turn, held after any call.
        shown.clear()

        def after_gw2():
            yield from _ends(page[0])
            yield self.written(_RIGHT, "m1")
            self.assertEqual(shown, [])
            yield from _ends(*_SELL, *page, AIMessage(content=_RIGHT))
        self.turn(after_gw2, streaming_callback=lambda d, acc, restart=False: shown.append(acc))
        self.assertEqual(shown, [mister_fritz.mood_tags.strip_leading(_RIGHT)[1]])

    def test_asking_again_failing_leaves_the_reply(self):
        flags = mister_fritz._TurnFlags()

        def part_then_down():
            yield from _ends(_SELL[0])
            flags.gw2_beneath = ["a plan"]
            flags.left_out = 2                         # no room for what it looked up; the first reply had it all
            raise RuntimeError("ollama down")
        for failing in (RuntimeError("ollama down"), part_then_down):
            flags.gw2_beneath = None
            with self.subTest(failing=failing), self.assertLogs(mister_fritz.logger, "WARNING") as logs:
                runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_SLIP)), failing, turn_flags=flags)
            self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_SLIP)[1])
            self.assertIn("agent.gw2_coin_failed", counted)
            self.assertIn("asking again failed (RuntimeError); the reply stands", logs.output[-1])
            self.assertEqual(len(runs.given), 2)
            self.assertIsNone(flags.gw2_beneath)
            self.assertTrue(flags.gw2_ran)                 # the tool did run

    def test_once_a_turn(self):
        """After the untooled asking again, or a wordless reply's, a slip
        stands."""
        flags = mister_fritz._TurnFlags()

        def called_then_slipped():
            yield from _ends(_SELL[0])
            flags.gw2_ran = True
            yield from _ends(*_SELL, AIMessage(content=_SLIP))
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, out, counted = self.turn(_ends(AIMessage(content="Your listings: 9 gold, sir.")),
                                           called_then_slipped, said="What are my sell listings?", ran=False,
                                           turn_flags=flags)
        self.assertEqual(len(runs.given), 2)
        self.assertIn("agent.gw2_untooled", counted)
        self.assertNotIn("agent.gw2_coin", counted)
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            runs, _, counted = self.turn(_ends(AIMessage(content="")), _ends(*_SELL, AIMessage(content=_SLIP)))
        self.assertEqual(len(runs.given), 2)
        self.assertNotIn("agent.gw2_coin", counted)

    def test_not_when_stopped_or_at_the_bound(self):
        import threading

        from langgraph.errors import GraphRecursionError
        stop = threading.Event()

        def cut_short():                    # stopped as it ran
            yield from _ends(*_SELL, AIMessage(content=_SLIP))
            stop.set()
            yield from _ends(*_SELL, AIMessage(content=_SLIP))

        def stopped_at_the_end():           # stopped after its last word
            yield from _ends(*_SELL, AIMessage(content=_SLIP))
            stop.set()

        def bound():
            yield from _ends(*_SELL, AIMessage(content=_SLIP))
            raise GraphRecursionError("Recursion limit reached")
        for script in (cut_short, stopped_at_the_end, bound):
            stop.clear()
            with self.subTest(script=script.__name__), self.assertNoLogs(mister_fritz.logger, "INFO") \
                    if script is not bound else self.assertLogs(mister_fritz.logger, "WARNING"):
                runs, _, counted = self.turn(script, cancel_event=stop)
            self.assertEqual(len(runs.given), 1)
            self.assertNotIn("agent.gw2_coin", counted)

    def test_stopped_when_asked_again(self):
        """The reply of a turn stopped is what was shown: the slip never
        was, so it is not in it."""
        import threading
        stop = threading.Event()

        def slipped():
            yield from _ends(_SELL[0])
            yield self.written(_SLIP, "m1")
            yield from _ends(*_SELL, AIMessage(content=_SLIP))

        def stopped():
            yield self.written("10 Vials at 4 gold", "m2")
            stop.set()
            yield from _ends(*_SELL)
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, _ = self.turn(slipped, stopped, cancel_event=stop,
                                  streaming_callback=lambda d, acc, restart=False: None)
        self.assertEqual(out["messages"][-1].content, "10 Vials at 4 gold" + mister_fritz.INTERRUPTED_MARK)


    def test_no_words_asked_again_leaves_the_reply(self):
        """gpt-oss may end a turn without a word: the reply it was asked
        for again stands."""
        with self.assertLogs(mister_fritz.logger, "WARNING") as logs:
            runs, out, counted = self.turn(_ends(*_SELL, AIMessage(content=_SLIP)),
                                           _ends(*_SELL, AIMessage(content="[mood:dry] ")))
        self.assertEqual(out["messages"][-1].content, mister_fritz.mood_tags.strip_leading(_SLIP)[1])
        self.assertIn("agent.gw2_coin_failed", counted)
        self.assertEqual(logs.output[-1], "WARNING:mister_fritz:asking again brought no words; the reply stands")

    def test_the_reply_that_stands_is_shown_as_written(self):
        """Dropped while asked again, shown after all should that fail,
        each surface from its start (restart): the tail the emitter held
        with it, and nothing of what the failed run began."""
        for min_chars in (1, 7):
            shown = []

            def slipped():
                yield from _ends(_SELL[0])
                yield self.written(_SLIP[:-4], "m1")
                yield self.written(_SLIP[-4:], "m1")           # a tail the emitter may hold
                yield from _ends(*_SELL, AIMessage(content=_SLIP))

            def began_then_down():
                yield from _ends(_SELL[0])
                yield self.written("Begun", "m2")              # short: a tail the emitter holds
                raise RuntimeError("ollama down")
            with self.subTest(min_chars=min_chars), patch.object(mister_fritz, "STREAM_MIN_CHARS", min_chars), \
                    self.assertLogs(mister_fritz.logger, "WARNING"):
                self.turn(slipped, began_then_down,
                          streaming_callback=lambda d, acc, restart=False: shown.append((d, acc, restart)))
                said = mister_fritz.mood_tags.strip_leading(_SLIP)[1]
                self.assertEqual(shown[0][2], True)
                self.assertEqual("".join(d for d, _, _ in shown), said)
                self.assertEqual(shown[-1][1], said)
                self.assertFalse([s for s in shown if "Begun" in s[1]])

    def test_the_dropped_reply_tells_no_mood(self):
        """The desk's face: the mood of the reply asked again, never of the
        one dropped; should asking again fail, of the one that stands."""
        weary = _SLIP.replace("[mood:dry]", "[mood:weary]")

        def slipped():
            yield from _ends(_SELL[0])
            yield self.written(weary, "m1")
            yield from _ends(*_SELL, AIMessage(content=weary))

        def right():
            yield self.written(_RIGHT, "m2")
            yield from _ends(*_SELL, AIMessage(content=_RIGHT))

        def began_then_down():
            yield from _ends(_SELL[0])
            yield self.written("[mood:pleased] Begun", "m2")
            raise RuntimeError("ollama down")
        for again, moods in ((right, ["dry"]), (began_then_down, ["weary"])):
            told = []
            with self.subTest(again=again.__name__), self.assertLogs(mister_fritz.logger, "WARNING"):
                self.turn(slipped, again, mood_callback=told.append,
                          streaming_callback=lambda d, acc, restart=False: None)
            self.assertEqual(told, moods)

    def test_no_mood_asked_none_told(self):
        """Discord asks for no mood: a held reply's tag tells nobody, and
        nothing is logged of it."""
        def right():
            yield from _ends(_SELL[0])
            yield self.written(_RIGHT, "m1")
            yield from _ends(*_SELL, AIMessage(content=_RIGHT))
        shown = []
        with self.assertNoLogs(mister_fritz.logger, "WARNING"):
            self.turn(right, streaming_callback=lambda d, acc, restart=False: shown.append(acc))
        self.assertEqual(shown[-1], mister_fritz.mood_tags.strip_leading(_RIGHT)[1])

    def test_asked_again_streams_on_its_own(self):
        """Asked again with success: what is shown is the new reply alone,
        from its start, the slip's held tail never."""
        shown = []

        def slipped():
            yield from _ends(_SELL[0])
            yield self.written(_SLIP, "m1")
            yield from _ends(*_SELL, AIMessage(content=_SLIP))

        def right():
            yield self.written(_RIGHT, "m2")
            yield from _ends(*_SELL, AIMessage(content=_RIGHT))
        with patch.object(mister_fritz, "STREAM_MIN_CHARS", 7), self.assertLogs(mister_fritz.logger, "WARNING"):
            self.turn(slipped, right, streaming_callback=lambda d, acc, restart=False: shown.append((d, acc, restart)))
        said = mister_fritz.mood_tags.strip_leading(_RIGHT)[1]
        self.assertEqual(("".join(d for d, _, _ in shown), shown[0][2], shown[-1][1]), (said, True, said))

    def test_stopped_while_asked_again_shows_no_slip(self):
        import threading
        stop = threading.Event()
        shown = []

        def slipped():
            yield from _ends(_SELL[0])
            yield self.written(_SLIP, "m1")
            yield from _ends(*_SELL, AIMessage(content=_SLIP))

        def wordless_then_stopped():
            yield from _ends(*_SELL, AIMessage(content=""))
            stop.set()
            yield from _ends(*_SELL, AIMessage(content=""))
        with self.assertLogs(mister_fritz.logger, "WARNING"):
            _, out, counted = self.turn(slipped, wordless_then_stopped, cancel_event=stop,
                                        streaming_callback=lambda d, acc, restart=False: shown.append(acc))
        self.assertEqual(shown, [])
        self.assertNotIn("agent.gw2_coin_failed", counted)
        self.assertTrue(out["messages"][-1].content.endswith(mister_fritz.INTERRUPTED_MARK.strip()))


if __name__ == "__main__":
    unittest.main()
