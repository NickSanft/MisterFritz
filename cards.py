"""A deck of cards for each person, for play at the table: /draw, /cards_remaining
and /reload_deck.

A deck is kept in fritz.db, in the order it was shuffled in, so that a game goes
on where it was after he was started again. It is kept under the account that
draws from it, as /schedule add's are, and for KEPT_FOR_S after the last draw.
"""
import contextlib
import json
import logging
import random
import sqlite3
import time
from datetime import datetime, timezone
from typing import NamedTuple

import fritz_utils

# Constants for suits, ranks, and success ranks
SUITS = ["Clubs", "Diamonds", "Hearts", "Spades"]
RANKS = ["Ace", "2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King"]
SUCCESS_RANKS = ['Ace', 'Jack', 'Queen', 'King']

# Predefined messages for various outcomes
NOT_NUMBER_MESSAGES = [
    "You really think numbers are letters, huh?",
    "You should really come with a warning label.",
    "You're not stupid! You just have bad luck when you're thinking."
]

FAILURE_MESSAGES = [
    "It couldn't be too bad, could it?",
    "Maybe you'll just slip on a banana peel."
]

CRITICAL_FAILURE_MESSAGES = [
    "Pray to your gods.",
    "Aw man, am I gonna die?",
    "This is funny in a cosmic sort of way."
]

# So a game that is played once a month still has its own.
KEPT_FOR_S = 40 * 24 * 60 * 60

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _decks():
    """Where they are kept, for one piece of work: another draw waits until it
    is done, and it is undone as a whole if it fails. Not for the event loop:
    it waits for whatever else writes to fritz.db, seconds perhaps."""
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS decks "
                     "(user_id TEXT PRIMARY KEY, cards TEXT NOT NULL, used_at REAL NOT NULL)")
        conn.execute("DELETE FROM decks WHERE used_at < ?", (time.time() - KEPT_FOR_S,))
        yield conn


def _kept(conn, user_id: str) -> "Deck | None":
    row = conn.execute("SELECT cards FROM decks WHERE user_id = ?", (user_id,)).fetchone()
    return Deck(json.loads(row[0])) if row else None


def _keep(conn, user_id: str, deck: "Deck") -> None:
    conn.execute("INSERT OR REPLACE INTO decks VALUES (?, ?, ?)",
                 (user_id, json.dumps([card.description for card in deck.cards]), time.time()))


def tidy() -> None:
    """Throw away those kept for long enough, though nobody draws any more.
    Nightly (scheduler)."""
    try:
        with _decks():
            pass
    except (OSError, sqlite3.Error) as e:
        logger.warning("Old decks of cards are still kept: %s", e)


def forget(user_id: str) -> bool:
    """Throw that person's deck away. Whether there was one."""
    with _decks() as conn:
        return conn.execute("DELETE FROM decks WHERE user_id = ?", (user_id,)).rowcount > 0


def export(user_id: str) -> dict | None:
    """What there is of that person's deck, for /export: not which card comes
    next, which would end the game."""
    with _decks() as conn:
        row = conn.execute("SELECT cards, used_at FROM decks WHERE user_id = ?", (user_id,)).fetchone()
    return row and {"cards_left": len(json.loads(row[0])),
                    "last_used": datetime.fromtimestamp(row[1], timezone.utc).isoformat(timespec="seconds")}


def _who(user_id: str, display_name: str | None) -> str:
    """Name to address the player by. The key is an opaque identity now, so the
    prose needs the display name passed alongside it."""
    return display_name or user_id


# Function to get a user's number of cards left
def get_remaining_card_number(user_id: str, display_name: str | None = None) -> str:
    who = _who(user_id, display_name)
    with _decks() as conn:
        deck = _kept(conn, user_id)
    if deck is None:
        return f"You don't have a deck, {who}. Stop trying to trick me."
    return f"You have {len(deck.cards)} cards remaining, {who}."

# Function to reload a user's deck
def reload_deck(user_id: str, display_name: str | None = None) -> str:
    """Reloads a new deck for the user, or creates one if not exists."""
    with _decks() as conn:
        _keep(conn, user_id, Deck())
    return f"A new deck of cards has been started for {_who(user_id, display_name)}."

class Drawn(NamedTuple):
    card: "Card"
    left: int           # how many there were after it. With none, a new deck was begun


def draw(num_cards: int, user_id: str) -> list[Drawn]:
    """The next so many of their deck, first to last."""
    with _decks() as conn:
        deck, drawn = _kept(conn, user_id) or Deck(), []
        for _ in range(num_cards):
            card = deck.draw_card()
            drawn.append(Drawn(card, len(deck.cards)))
            if not deck.cards:
                deck.cards = Deck().cards
        _keep(conn, user_id, deck)
    return drawn


class Sorry(NamedTuple):
    """What is said of failures: the same, however often a hand is counted."""
    one: str
    more: str


def sorry() -> Sorry:
    return Sorry(random.choice(FAILURE_MESSAGES), random.choice(CRITICAL_FAILURE_MESSAGES))


def tally(hand: "list[Card]", said: Sorry) -> list[str]:
    """What a hand comes to, by the rules of the house."""
    failures = sum(card.is_failure() for card in hand)
    lines = [f"Total number of Successes: {sum(card.is_success() for card in hand)}"]
    if any(card.is_queen_of_hearts() for card in hand):
        lines.append("Queen of Hearts! Add your charm to the number of successes!")
    # More than the two in a deck, where it ran out and the next was begun.
    return lines + ["No failures, phew." if not failures else f"1 failure. {said.one}" if failures == 1
                    else f"{failures} failures. {said.more}"]

# Class representing a deck of cards (with Jokers)
class Deck:
    def __init__(self, left: list[str] | None = None):
        """Initializes a deck of 52 cards plus two Jokers and shuffles them; or
        the cards `left` of one, by their descriptions, in the order they are in."""
        self.cards = [Card(rank, suit, f"{rank} of {suit}") for rank in RANKS for suit in SUITS]
        self.cards.append(Card("Joker", "Red", "Red Joker"))
        self.cards.append(Card("Joker", "Black", "Black Joker"))
        if left is None:
            random.shuffle(self.cards)
        else:
            known = {card.description: card for card in self.cards}
            self.cards = [known[description] for description in left]

    def draw_card(self):
        """Draws a card from the deck."""
        return self.cards.pop()

# Class representing a single card
class Card:
    def __init__(self, rank, suit, description):
        """Initializes a card with its rank, suit, and description."""
        self.rank = rank
        self.suit = suit
        self.description = description

    def is_success(self):
        """Checks if the card is a success (Ace, Jack, Queen, or King)."""
        return self.rank in SUCCESS_RANKS

    def is_failure(self):
        """Checks if the card is a Joker (failure)."""
        return self.rank == "Joker"

    def is_queen_of_hearts(self):
        """Checks if the card is the Queen of Hearts."""
        return self.suit == "Hearts" and self.rank == "Queen"
