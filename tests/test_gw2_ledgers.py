"""A /gw2 answer as a card (plan 28, F28): the rows gw2_tools fills beside its
words (gw2_ledgers), and the card made of them (discord_ledgers)."""
import io
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx
from PIL import Image

import discord_cards
import discord_ledgers
import discord_pictures
import gw2_tools
from bot_commands import _gw2_card_safe
from gw2_ledgers import Ledger, Part, Step
from test_gw2_legendary import LegendaryCase, SetsCase
from test_gw2_today import TodayCase
from test_gw2_tools import _VAULT_DAILY, _VAULT_SPECIAL, _VAULT_WEEKLY, GW2Case, _ok


def _rows(ledger) -> list:
    return [tuple(part) for part in ledger.parts]


class TestTodayAndTheVault(TodayCase):
    def both(self, what) -> tuple[str, Ledger]:
        """What is said, which is what the model has, and its rows."""
        ledger = Ledger()
        said = gw2_tools.account("discord-1", None, what, ledger=ledger)
        self.assertEqual(said, gw2_tools.account("discord-1", None, what), "the words are the same with one")
        return said, ledger

    def test_today(self):
        _, ledger = self.both("today")
        self.assertEqual((ledger.title, ledger.notes), ("Today and this week", []))
        self.assertEqual(_rows(ledger), [
            ("World bosses", "3 of 5 killed", False, (("Left", "Claw of Jormag; Shadow Behemoth"),)),
            ("Hero's choice chests", "1 of 3 opened", False, (("Left", "Verdant Brink; Tangled Depths"),)),
            ("Time-gated crafts", "0 of 2 made", False, (("Left", "Charged Quartz Crystal; Lump of Mithrillium"),)),
            ("Dungeon paths", "2 of 4 done", None, (("", "Ascalonian Catacombs (Ac Story, Hodgins)"),)),
            ("Raid encounters", "6 of 8 cleared", False, (("Spirit Vale", "left: Sabetha"), ("Hall of Chains", "none done"))),
            ("The Wizard's Vault shop this season", "", None,
             (("", "bought from 3 of 4 listings; 1 of the 2 listings with a limit has some left."),))])

    def test_all_done_and_no_public_list(self):
        self.answer("/v2/account/dailycrafting", _ok(["charged_quartz_crystal", "lump_of_mithrillium"]))
        self.answer("/v2/worldbosses", httpx.Response(503, json={"text": "busy"}))
        self.answer("/v2/account/raids", _ok([]))
        self.answer("/v2/account/mapchests", httpx.Response(503, json={"text": "busy"}))
        _, ledger = self.both("today")
        bosses, crafts, _, raids, _ = _rows(ledger)
        self.assertEqual(bosses, ("World bosses", "3 killed", None,
                                  (("", "Admiral Taidha Covington; Tequatl the Sunless; The Shatterer"),)))
        self.assertEqual(crafts, ("Time-gated crafts", "2 of 2 made", True, ()))
        self.assertEqual(raids, ("Raid encounters", "0 of 8 cleared", False, ()), "none is not every one by name")
        self.assertEqual(ledger.notes, ["ArenaNet couldn't show the hero's choice chests just now."])

    def test_the_vault(self):
        for path, data in (("daily", _VAULT_DAILY), ("weekly", _VAULT_WEEKLY), ("special", _VAULT_SPECIAL)):
            self.answer(f"/v2/account/wizardsvault/{path}", _ok(data))
        _, ledger = self.both("vault")
        self.assertEqual(ledger.title, "The Wizard's Vault")
        daily, weekly, special, everybody = _rows(ledger)
        self.assertEqual(daily, ("Daily", "2 of 3 done", False, (
            ("250 of 1,000", "Gather 1000 things (PvE)"), ("To claim", "Win a PvP match"),
            ("The reward", "2 of 4 objectives counted, not claimed yet"))))
        self.assertEqual(weekly, ("Weekly", "1 of 1 done", True, (("The reward", "claimed"),)))
        self.assertEqual(special, ("Special", "2 of 4 done, 1 claimed", None, ()))
        self.assertEqual((everybody[0], everybody[3][0]),
                         ("For everybody", ("Daily Fractals, today", "Daily Tier 4 Nightmare; Daily Recommended Fractal—Scale 5")))

    def test_none_where_it_ended_partway(self):
        """The key refused after the day's: what was filled is no answer."""
        self.answer("/v2/account/wizardsvault/daily", _ok(_VAULT_DAILY))
        self.answer("/v2/account/wizardsvault/weekly", httpx.Response(401, json={"text": "Invalid access token"}))
        ledger = Ledger()
        self.assertTrue(gw2_tools.no_answer(gw2_tools.account("discord-1", None, "vault", ledger=ledger)))
        self.assertEqual(ledger.title, "")


class TestTheWallet(GW2Case):
    def rows(self, currency=""):
        ledger = Ledger()
        said = gw2_tools.wallet("discord-1", None, currency, ledger=ledger)
        self.assertEqual(said, gw2_tools.wallet("discord-1", None, currency))
        return ledger

    def test_the_coin_then_the_rest(self):
        self.save()
        ledger = self.rows()
        self.assertEqual([part.lines for part in ledger.parts], [
            (("123 gold, 45 silver, 67 copper", "Coin"),),
            (("50,000", "Karma"), ("12", "Gem"), ("7", "Volatile Magic"))])
        self.assertEqual((ledger.title, ledger.notes), ("Wallet", []))

    def test_those_asked_for_first(self):
        self.save()
        ledger = self.rows("karma, Glory")
        self.assertEqual(ledger.notes, ["I know of no Guild Wars 2 currency called 'Glory'."])
        self.assertEqual(ledger.parts[0].lines, (("50,000", "Karma"),))
        self.assertNotIn(("50,000", "Karma"), ledger.parts[-1].lines)


class TestALegendary(LegendaryCase):
    def rows(self, name, weight=None):
        ledger = Ledger()
        said = gw2_tools.legendary("discord-1", None, name, weight, called="/gw2 legendary", ledger=ledger)
        self.assertEqual(said, gw2_tools.legendary("discord-1", None, name, weight, called="/gw2 legendary"))
        return said, ledger

    def test_what_it_is_made_of_and_what_is_nearest(self):
        self.answer("/v2/account/bank", _ok([{"id": 4, "count": 1}, {"id": 10, "count": 40}]))
        self.answer("/v2/account/wallet", _ok([{"id": 23, "value": 150}, {"id": 1, "value": 49999}]))
        said, ledger = self.rows("sunblade")
        self.assertEqual(ledger.title, "Sunblade")
        self.assertEqual({step.name for step in ledger.steps}, {"Dawnblade", "Gift of Mastery", "Gift of Sun", "100 Ore"})
        held = {step.name: (step.held, step.begun) for step in ledger.steps}
        self.assertEqual(held["Gift of Mastery"], (True, True))
        self.assertEqual({one for name, one in held.items() if name != "Gift of Mastery"} - {(False, True), (False, False)}, set())
        [nearest] = ledger.parts
        self.assertEqual(nearest.lines[0], ("4 gold, 99 silver, 99 copper of 5 gold", "Coin"))
        shares = [float(one[0].split(" of ")[0].replace(",", "")) for one in nearest.lines[1:]]
        self.assertGreater(shares[0], 0)
        self.assertLessEqual(len(nearest.lines), gw2_tools.NEAREST)
        self.assertEqual(ledger.foot, said.splitlines()[-1], "whose data it is")

    def test_none_where_there_is_no_plan(self):
        self.answer("/v2/account/bank", _ok([{"id": 1, "count": 1}]))
        for name in ("sunblade", "nothing like it"):
            self.assertEqual(self.rows(name)[1].title, "")


class TestASet(SetsCase):
    def test_its_pieces(self):
        ledger = Ledger()
        gw2_tools.legendary("discord-1", None, "dawn guard", "heavy", ledger=ledger)
        self.assertEqual((ledger.title, ledger.called), ("The heavy Dawn Guard set", "pieces"))
        self.assertGreater(len(ledger.steps), 1)


class TestTheCard(unittest.TestCase):
    WHEN = datetime(2026, 12, 28, tzinfo=timezone.utc)

    def card(self, **more):
        return discord_ledgers.card(Ledger("Wallet", "scales", **more), _gw2_card_safe)

    def test_its_parts(self):
        card = self.card(resets=[("The day resets", self.WHEN), ("the week", self.WHEN)], notes=["Not *shown*"], foot="An hour old",
                         parts=[Part("Bosses", "1 of 2 killed", False, (("Left", "Claw"),)), Part("Crafts", "2 of 2 made", True),
                                Part("", lines=(("12 gold", "Coin"), ("", "and more"))), Part("Shop", "", None, (("", "nothing"),))])
        at = int(self.WHEN.timestamp())
        self.assertEqual(card.parts, (f"The day resets <t:{at}:R>, the week <t:{at}:R>.\nNot \\*shown\\*",
                                      "▫️ **Bosses** 1 of 2 killed\n**Left** Claw", "✅ **Crafts** 2 of 2 made",
                                      "**12 gold** Coin\nand more", "**Shop**\nnothing"))
        self.assertEqual((card.heading, card.foot, card.picture), ("Wallet", "An hour old", None))

    def test_nothing_typed_is_live(self):
        [said] = self.card(notes=["None called '[a](https://evil.example) @everyone'"]).parts
        self.assertNotIn("://", said)
        self.assertIn("\\[a]", said)

    def test_the_plate(self):
        steps = [Step("Dusk", True, True), Step("Gift of Mastery", False, True), Step("Gift of Twilight", False)]
        card = self.card(steps=steps)
        self.assertEqual(card.parts, ("✅ Dusk\n▫️ Gift of Mastery · under way\n▫️ Gift of Twilight",))
        self.assertEqual(card.picture.shows, "1 of 3 parts in hand: Dusk")
        self.assertEqual(Image.open(io.BytesIO(card.picture.data)).size, (discord_pictures.WIDE, 300))
        self.assertIsNotNone(discord_cards._as_card(discord_cards.Up(card), []))
        for many in (1, 9):
            self.assertIsNone(self.card(steps=[Step("Dusk", False)] * many).picture, "that many can't be told apart")


class TestThePictures(unittest.TestCase):
    """They are looked at by eye; here, that each is there and of its size."""

    def drawn(self, data):
        picture = Image.open(io.BytesIO(data))
        self.assertLess(len(data), 200_000)
        self.assertTrue(picture.getbbox())
        return picture

    def test_a_plate(self):
        for n in range(2, 9):
            self.drawn(discord_pictures.plate([("A name that is far too long for the room beside it", bool(i % 2), True)
                                               for i in range(n)]))
        one, other = (discord_pictures.plate([("A", held, False), ("B", False, False)]) for held in (True, False))
        self.assertNotEqual(hash(one), hash(other))

    def test_without_his_font(self):
        self.addCleanup(discord_pictures._font.cache_clear)
        discord_pictures._font.cache_clear()
        with patch.object(discord_pictures, "_FONT", "nowhere.woff2"):
            self.drawn(discord_pictures.plate([("A", True, True), ("B", False, False)]))


if __name__ == "__main__":
    unittest.main()
