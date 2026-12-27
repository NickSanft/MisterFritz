"""What a /gw2 answer says, in rows, for the card Discord shows it on (plan 28,
F28). gw2_tools fills one beside its text, which the model reads and which is
the same with one and without; discord_ledgers makes the card.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple


class Part(NamedTuple):
    title: str
    said: str = ""                              # beside the title: "3 of 13 killed"
    done: bool | None = None                    # None where nothing in it is done or left
    lines: tuple[tuple[str, str], ...] = ()     # what stands out, and what is said of it


class Step(NamedTuple):
    """One of the few things a legendary is made of, or a piece of a set."""
    name: str
    held: bool
    begun: bool = False                         # something toward it is held


@dataclass
class Ledger:
    title: str = ""             # set last: without one there is no more than the text
    seal: str = ""
    resets: list[tuple[str, datetime]] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)      # what couldn't be read, and why
    foot: str = ""
    steps: list[Step] = field(default_factory=list)     # drawn as a plate
    called: str = "parts"                               # what the steps are
