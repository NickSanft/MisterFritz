"""A /gw2 answer as a card (plan 28, F28): when it resets, what is done and
what is left, and a legendary's plate. gw2_tools says what is in it
(gw2_ledgers); bot_commands puts it up.

It reaches nothing that reaches the agent.
"""
import discord

import discord_pictures
import gw2_ledgers
from discord_cards import Card, Picture
from discord_seals import mark

_PLATE = range(2, 9)        # how many parts can be told apart on a plate


def card(ledger: gw2_ledgers.Ledger, safe) -> Card:
    """Not for the event loop, where it has a plate. `safe` makes a string fit
    to stand in a message: its own marks are the only ones in it."""
    def line(strong: str, said: str) -> str:
        return " ".join(filter(None, [f"**{safe(strong)}**" if strong else "", safe(said)]))

    head = []
    if ledger.resets:
        head.append(", ".join(f"{what} {discord.utils.format_dt(when, 'R')}" for what, when in ledger.resets) + ".")
    parts = ["\n".join([*head, *map(safe, ledger.notes)])]
    if ledger.steps:
        parts.append("\n".join(f"{mark('done' if step.held else 'open')} {safe(step.name)}"
                               + (" · under way" if step.begun and not step.held else "") for step in ledger.steps))
    for part in ledger.parts:
        seal = "" if part.done is None else f"{mark('done' if part.done else 'open')} "
        title = f"{seal}{line(part.title, part.said)}" if part.title else safe(part.said)
        parts.append("\n".join(filter(None, [title, *(line(*one) for one in part.lines)])))
    return Card(ledger.seal, safe(ledger.title), tuple(filter(None, parts)), safe(ledger.foot), _plate(ledger))


def _plate(ledger: gw2_ledgers.Ledger) -> Picture | None:
    if len(ledger.steps) not in _PLATE:
        return None
    held = [step.name for step in ledger.steps if step.held]
    return Picture("plate.png", discord_pictures.plate([tuple(step) for step in ledger.steps], ledger.called),
                   f"{len(held)} of {len(ledger.steps)} {ledger.called} in hand" + (f": {', '.join(held)}" if held else ""))
