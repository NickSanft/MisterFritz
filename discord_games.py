"""His games on Discord (plan 28, F31 to F33): /roll. bot_commands runs them;
here are their cards.

What a die shows is the system's own chance, in code, and no model says a word
of it: what he remarks is written below. Nothing is staked, and nothing kept
count of but the game.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import logging

import discord

import dice
import discord_cards
import discord_pictures
import relay_format
from discord_answers import linked, say
from discord_cards import Card, Picture

logger = logging.getLogger(__name__)


def _safe(text: str) -> str:
    """What somebody wrote, in a card that is his."""
    return relay_format.inert(text).replace("://", ":\u200b//")


class _Lines:
    """Written ones, for about one time in five, and never the same twice
    running."""
    NOW_AND_THEN = 0.2

    def __init__(self, *lines: str) -> None:
        self._lines, self._last = lines, ""

    def one(self) -> str:
        """Or nothing."""
        if dice.CHANCE.random() >= self.NOW_AND_THEN:
            return ""
        self._last = dice.CHANCE.choice([line for line in self._lines if line != self._last])
        return self._last


# --- /roll ---------------------------------------------------------------------

_OF_A_20 = _Lines("I shall have that one framed.", "Naturally. I polished it myself.", "Do try to look surprised.",
                  "Somebody will say that it is loaded. I have weighed it.")
_OF_A_1 = _Lines("I saw nothing.", "The table is uneven just there.", "We need not speak of it.",
                 "I have swept up worse.")
_OF_A_ROLL = _Lines("It came to rest against the teapot.", "Counted twice, and put away.",
                    "I was once asked to blow on them. I declined.", "The table is level. I looked.",
                    "One went under the sideboard. I read it where it lay.")


class Rolls(discord_cards.Up):
    """What was rolled, and *Again*, which adds a line: none is written over,
    so none can be hidden."""
    CALLED = "discord_commands.roll"
    NOT_YOURS = "Those are somebody else's dice. `/roll` has your own."
    # Of throws on a card, and characters. The next is on one of its own.
    MOST, MOST_CHARS = 10, 2800

    def __init__(self, asked: str, who: int, name: str) -> None:
        """Raises dice.Unreadable. Not on the event loop: the dice are drawn."""
        self.asked, self.name = asked, name
        said, picture = self._throw()
        self.thrown = [said]
        super().__init__(self._card(picture), who)

    def _throw(self) -> tuple[str, Picture | None]:
        rolls = dice.roll(self.asked)
        said = "\n".join((f"{_safe(one.label)}: " if one.label else "") + f"{one.sum()} = **{one.comes_to()}**"
                         + (f" {one.what()}" if one.counts else f" · {one.what()}" if one.what() else "") for one in rolls)
        naturals = {one.natural for one in rolls}
        remark = (_OF_A_20 if 20 in naturals else _OF_A_1 if 1 in naturals else _OF_A_ROLL).one()
        return said + (f"\n-# {remark}" if remark else ""), _drawn(rolls)

    def _card(self, picture: Picture | None) -> Card:
        return Card("dice", f"{_safe(self.name)} rolls", tuple(self.thrown), picture=picture)

    def rows(self) -> list[list[discord.ui.Item]]:
        return [[discord_cards.Press("Again", self.again, "dice")]]

    async def may_press(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.who:
            return True
        await interaction.response.send_message(linked(self.NOT_YOURS), ephemeral=True)
        return False

    async def again(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            try:
                said, picture = await asyncio.to_thread(self._throw)
            except dice.Unreadable as e:        # too many thrown again, this time
                await say(interaction, str(e), ephemeral=True)
                return
            full = len(self.thrown) >= self.MOST or sum(map(len, self.thrown)) + len(said) > self.MOST_CHARS
            if full:
                await self.lapse()
                self.thrown = []
            self.thrown.append(said)
            card = self._card(picture)
            if full:
                self.card = card
                await self.put_up(interaction)
            else:
                await self.change(interaction, card)


def _drawn(rolls: list[dice.Rolled]) -> Picture | None:
    """A few dice, or a natural 20 among many."""
    shown = [die for one in rolls for die in one.dice]
    if len(shown) > discord_pictures.DICE_SHOWN:
        shown = [die for one in rolls if one.natural == 20 for die in one.dice if die.counts and die.sides == die.shows == 20]
    if not 0 < len(shown) <= discord_pictures.DICE_SHOWN:
        return None
    try:
        # Fate's are cubes too.
        return Picture("dice.png", discord_pictures.dice([
            (die.sides or 6, die.face(), die.counts, die.counts and die.sides == die.shows == 20) for die in shown]),
            "Dice that show " + ", ".join(die.face() + ("" if die.counts else ", which doesn't count") for die in shown))
    except Exception as e:                      # they were rolled all the same
        logger.warning("could not draw the dice: %s", type(e).__name__)
        return None
