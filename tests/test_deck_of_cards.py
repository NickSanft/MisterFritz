import concurrent.futures
import contextlib
import os
import re
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime
from unittest.mock import patch

import cards
import fritz_utils
from cards import (
    Card, Deck, draw, get_remaining_card_number, reload_deck,
    SUITS, RANKS, SUCCESS_RANKS,
)


class TestCard(unittest.TestCase):
    def test_is_success_for_ace(self):
        self.assertTrue(Card("Ace", "Spades", "Ace of Spades").is_success())

    def test_is_success_for_jack(self):
        self.assertTrue(Card("Jack", "Hearts", "Jack of Hearts").is_success())

    def test_is_success_for_queen(self):
        self.assertTrue(Card("Queen", "Clubs", "Queen of Clubs").is_success())

    def test_is_success_for_king(self):
        self.assertTrue(Card("King", "Diamonds", "King of Diamonds").is_success())

    def test_is_not_success_for_number_card(self):
        for rank in ("2", "3", "5", "7", "10"):
            with self.subTest(rank=rank):
                self.assertFalse(Card(rank, "Spades", f"{rank} of Spades").is_success())

    def test_is_failure_for_joker(self):
        self.assertTrue(Card("Joker", "Red", "Red Joker").is_failure())
        self.assertTrue(Card("Joker", "Black", "Black Joker").is_failure())

    def test_is_not_failure_for_regular_card(self):
        self.assertFalse(Card("Ace", "Spades", "Ace of Spades").is_failure())

    def test_is_queen_of_hearts(self):
        self.assertTrue(Card("Queen", "Hearts", "Queen of Hearts").is_queen_of_hearts())

    def test_is_not_queen_of_hearts_wrong_suit(self):
        self.assertFalse(Card("Queen", "Spades", "Queen of Spades").is_queen_of_hearts())

    def test_is_not_queen_of_hearts_wrong_rank(self):
        self.assertFalse(Card("King", "Hearts", "King of Hearts").is_queen_of_hearts())


class TestDeck(unittest.TestCase):
    def setUp(self):
        self.deck = Deck()

    def test_deck_starts_with_54_cards(self):
        # 52 standard + 2 Jokers
        self.assertEqual(len(self.deck.cards), 54)

    def test_draw_card_reduces_deck_size(self):
        self.deck.draw_card()
        self.assertEqual(len(self.deck.cards), 53)

    def test_draw_card_returns_card(self):
        card = self.deck.draw_card()
        self.assertIsInstance(card, Card)

    def test_deck_contains_all_suits_and_ranks(self):
        all_cards = list(self.deck.cards)
        suit_rank_pairs = {(c.rank, c.suit) for c in all_cards if c.rank != "Joker"}
        for rank in RANKS:
            for suit in SUITS:
                with self.subTest(rank=rank, suit=suit):
                    self.assertIn((rank, suit), suit_rank_pairs)

    def test_deck_contains_two_jokers(self):
        jokers = [c for c in self.deck.cards if c.rank == "Joker"]
        self.assertEqual(len(jokers), 2)

    def test_can_draw_all_cards(self):
        drawn = [self.deck.draw_card() for _ in range(54)]
        self.assertEqual(len(drawn), 54)
        self.assertEqual(len(self.deck.cards), 0)


class KeptCase(unittest.TestCase):
    """With a fritz.db of its own."""

    user = "discord-1"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        kept = patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db"))
        kept.start()
        self.addCleanup(kept.stop)

    def left(self, user=None) -> list[str]:
        """The cards of a deck as it is kept, the next one last."""
        with cards._decks() as conn:
            deck = cards._kept(conn, user or self.user)
        return [card.description for card in deck.cards] if deck else []

    def stack(self, *next_ones, user=None):
        """A deck of these alone, in the order they are drawn."""
        with cards._decks() as conn:
            cards._keep(conn, user or self.user, Deck(list(reversed(next_ones))))


class TestDrawCards(KeptCase):
    def test_creates_deck_for_new_user(self):
        draw(1, self.user)
        self.assertEqual(len(self.left()), 53)

    def test_draw_more_than_deck_triggers_reload(self):
        # Draw all 54 cards — deck reloads mid-way
        drawn = draw(54, self.user)
        self.assertEqual([left for _, left in drawn], list(range(53, -1, -1)))
        self.assertEqual(len({card.description for card, _ in drawn}), 54)
        self.assertEqual(len(self.left()), 54)

    def test_remaining_decreases_after_draw(self):
        reload_deck(self.user)
        initial = len(self.left())
        draw(5, self.user)
        self.assertEqual(len(self.left()), initial - 5)

    def test_each_joker_is_a_failure_however_many(self):
        """Three or four, as the deck runs out and the next is begun, were "No
        failures, phew."."""
        for jokers, says in ((0, "No failures, phew."), (1, "1 failure. "), (2, "2 failures. "), (3, "3 failures. "), (4, "4 failures. ")):
            with self.subTest(jokers=jokers):
                before, after = min(jokers, 2), max(jokers - 2, 0)
                self.stack(*["Red Joker", "Black Joker"][:before], "2 of Clubs")
                fresh = Deck(list(reversed(["Red Joker", "Black Joker"][:after] + ["3 of Clubs", "4 of Clubs"])))
                with patch.object(cards, "Deck", side_effect=lambda left=None: Deck(left) if left else fresh):
                    drawn = draw(before + 1 + after, self.user)
                hand = [card for card, _ in drawn]
                self.assertEqual(sum(card.is_failure() for card in hand), jokers)
                self.assertEqual([left for _, left in drawn].count(0), 1)
                line = cards.tally(hand, cards.Sorry("one", "more"))[-1]
                self.assertEqual(line, says + {0: "", 1: "one"}.get(jokers, "more"))

    def test_what_a_hand_comes_to(self):
        def hand(*named):
            return Deck(list(named)).cards
        said = cards.sorry()
        self.assertIn(said.one, cards.FAILURE_MESSAGES)
        self.assertIn(said.more, cards.CRITICAL_FAILURE_MESSAGES)
        self.assertEqual(cards.tally(hand("Ace of Spades", "Jack of Clubs", "King of Hearts", "10 of Hearts"), said),
                         ["Total number of Successes: 3", "No failures, phew."])
        self.assertEqual(cards.tally(hand("Queen of Hearts", "Red Joker"), said),
                         ["Total number of Successes: 1", "Queen of Hearts! Add your charm to the number of successes!",
                          f"1 failure. {said.one}"])
        self.assertEqual(cards.tally(hand("Queen of Spades"), said)[0], "Total number of Successes: 1")


class TestADeckIsKept(KeptCase):
    """A restart gave everybody a new one, in the middle of a game."""

    def test_the_next_draw_goes_on_where_the_last_left_off(self):
        self.stack("Ace of Spades", "2 of Hearts", "Red Joker")
        [(card, left)] = draw(1, self.user)
        self.assertEqual((card.description, left), ("Ace of Spades", 2))
        self.assertEqual(self.left(), ["Red Joker", "2 of Hearts"])
        [(card, left)] = draw(1, self.user)
        self.assertEqual((card.description, left), ("2 of Hearts", 1))

    def test_everybody_has_their_own(self):
        draw(4, self.user)
        draw(1, "discord-2")
        self.assertEqual((len(self.left()), len(self.left("discord-2"))), (50, 53))

    def test_a_draw_that_fails_takes_no_card(self):
        self.stack("Ace of Spades", "2 of Hearts")
        with patch.object(cards, "_keep", side_effect=sqlite3.OperationalError("disk full")), self.assertRaises(sqlite3.Error):
            draw(1, self.user)
        self.assertEqual(self.left(), ["2 of Hearts", "Ace of Spades"])

    def test_not_for_good(self):
        now = time.time()
        with patch.object(cards.time, "time", return_value=now):
            draw(1, self.user)
        with patch.object(cards.time, "time", return_value=now + cards.KEPT_FOR_S - 1):
            self.assertEqual(len(self.left()), 53)
            draw(1, self.user)
        with patch.object(cards.time, "time", return_value=now + 2 * cards.KEPT_FOR_S - 2):
            self.assertEqual(len(self.left()), 52, "counted from the last draw")
        with patch.object(cards.time, "time", return_value=now + 2 * cards.KEPT_FOR_S):
            self.assertIn("don't have a deck", get_remaining_card_number(self.user))

    def test_the_night_throws_them_away_though_nobody_draws(self):
        draw(1, self.user)
        with patch.object(cards.time, "time", return_value=time.time() + cards.KEPT_FOR_S + 60):
            cards.tidy()
        with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM decks").fetchone(), (0,))
        with patch.object(cards.sqlite3, "connect", side_effect=sqlite3.OperationalError("database is locked")), \
                self.assertLogs("cards", "WARNING"):
            cards.tidy()

    def test_draws_at_once_never_share_a_card(self):
        """Each is on a thread of its own."""
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            drawn = [card.description for hand in pool.map(lambda _: draw(2, self.user), range(16)) for card, _ in hand]
        self.assertEqual((len(drawn), len(set(drawn)), len(self.left())), (32, 32, 22))

    def test_what_an_export_says_of_it(self):
        self.assertIsNone(cards.export(self.user))
        self.stack("Ace of Spades", "2 of Hearts")
        told = cards.export(self.user)
        self.assertEqual(told["cards_left"], 2)
        self.assertLess(abs(datetime.fromisoformat(told["last_used"]).timestamp() - time.time()), 60)
        self.assertNotIn("Ace", str(told), "which card comes next is for the game to tell")

    def test_it_can_be_thrown_away(self):
        draw(1, self.user)
        draw(1, "discord-2")
        self.assertIs(cards.forget(self.user), True)
        self.assertIs(cards.forget(self.user), False)
        self.assertEqual((self.left(), len(self.left("discord-2"))), ([], 53))


class TestGetRemainingAndReload(KeptCase):
    def test_remaining_no_deck_returns_message(self):
        result = get_remaining_card_number(self.user)
        self.assertIn("don't have a deck", result)

    def test_remaining_after_reload_is_54(self):
        reload_deck(self.user)
        result = get_remaining_card_number(self.user)
        self.assertIn("54", result)

    def test_reload_creates_fresh_deck(self):
        reload_deck(self.user)
        draw(10, self.user)
        reload_deck(self.user)
        self.assertEqual(len(self.left()), 54)

    def test_reload_returns_confirmation_message(self):
        result = reload_deck(self.user)
        self.assertIn(self.user, result)


if __name__ == "__main__":
    unittest.main()
