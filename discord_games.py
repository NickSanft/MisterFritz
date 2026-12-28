"""His games on Discord (plan 28, F31 to F33 and F35): /roll, /draw, /lock and
/oracle. bot_commands runs them; here are their cards.

What a die shows is the system's own chance, in code, and no model says a word
of it: what he remarks is written below. Nothing is staked, and nothing kept
count of but the game. Only of /oracle's cards does he say what he likes, once
he is asked to.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from datetime import date, datetime, timezone

import discord

import cards
import daily_lock
import dice
import discord_cards
import discord_pictures
import oracle
import relay_format
from bot_adapters import run_blocking
from discord_answers import linked, say
from discord_cards import Card, Picture
from discord_seals import mark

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


def _picture(name: str, draw, of: list, shows: str) -> Picture | None:
    """What was rolled or drawn stands, whether or not it can be shown."""
    try:
        return Picture(name, draw(of), shows)
    except Exception as e:
        logger.warning("could not draw %s: %s", name, type(e).__name__)
        return None


class _Theirs(discord_cards.Up):
    """One that only whoever began it may press."""

    async def may_press(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.who:
            return True
        await interaction.response.send_message(linked(self.NOT_YOURS), ephemeral=True)
        return False


# --- /roll ---------------------------------------------------------------------

_OF_A_20 = _Lines("I shall have that one framed.", "Naturally. I polished it myself.", "Do try to look surprised.",
                  "Somebody will say that it is loaded. I have weighed it.")
_OF_A_1 = _Lines("I saw nothing.", "The table is uneven just there.", "We need not speak of it.",
                 "I have swept up worse.")
_OF_A_ROLL = _Lines("It came to rest against the teapot.", "Counted twice, and put away.",
                    "I was once asked to blow on them. I declined.", "The table is level. I looked.",
                    "One went under the sideboard. I read it where it lay.")


class Rolls(_Theirs):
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
    # Fate's are cubes too.
    return _picture("dice.png", discord_pictures.dice, [
        (die.sides or 6, die.face(), die.counts, die.counts and die.sides == die.shows == 20) for die in shown],
        "Dice that show " + ", ".join(die.face() + ("" if die.counts else ", which doesn't count") for die in shown))


# --- /draw ---------------------------------------------------------------------

_NEW_DECK = "_a new deck_"


class Hand(_Theirs):
    """The cards drawn, and what they come to. *Draw one more* takes the next of
    the same deck into the same hand, and nothing in it is ever taken out."""
    CALLED = "discord_commands.draw"
    NOT_YOURS = "That is somebody else's hand. `/draw` has your own."
    MOST = 54           # that it grows to

    def __init__(self, drawn: list[cards.Drawn], deck_of: str, who: int, name: str) -> None:
        """Not on the event loop: the cards are painted."""
        self.deck_of, self.name, self.sorry = deck_of, name, cards.sorry()
        self.drawn: list[cards.Card | None] = []            # None, where a new deck was begun
        self.left = 0
        self._take(drawn)
        super().__init__(self._card(), who)

    def _take(self, drawn: list[cards.Drawn]) -> None:
        for card, self.left in drawn:
            self.drawn.append(card)
            if not self.left:
                self._anew()

    def _anew(self) -> None:
        if self.drawn[-1] is not None:
            self.drawn.append(None)
        self.left = len(cards.Deck().cards)

    @property
    def hand(self) -> list[cards.Card]:
        return [card for card in self.drawn if card]

    def _card(self) -> Card:
        hand = self.hand
        named = " · ".join(_NEW_DECK if card is None else f"**{card.description}**" if card.is_success() else card.description
                           for card in self.drawn)
        count = "1 card" if len(hand) == 1 else f"{len(hand)} cards"
        successes, *rest = cards.tally(hand, self.sorry)
        return Card("cards", f"{_safe(self.name)} draws {count}", (named, "\n".join((f"**{successes}**", *rest))),
                    f"{self.left} left in the deck",
                    _picture("hand.png", discord_pictures.hand, [(card.rank, card.suit) for card in hand],
                             ", ".join(card.description for card in hand)))

    def rows(self) -> list[list[discord.ui.Item]]:
        more = [discord_cards.Press("Draw one more", self.more, "cards")] if len(self.hand) < self.MOST else []
        return [[*more, discord_cards.Press("Reshuffle", self.reshuffle)]]

    async def more(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            if len(self.hand) < self.MOST:
                self._take(await run_blocking(cards.draw, 1, self.deck_of))
                await self.change(interaction, await asyncio.to_thread(self._card))

    async def reshuffle(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            await run_blocking(cards.reload_deck, self.deck_of)
            self._anew()
            await self.change(interaction, await asyncio.to_thread(self._card))


# --- /lock ---------------------------------------------------------------------

_NAMED = {"watch": "Watch", "bell": "Bell", "eye": "Eye", "quill": "Quill", "memory": "Key", "compass": "Compass",
          "blade": "Blade"}
_RULES = ("Four of my seven sigils open it, each of them once, in the right order. You have seven tries, and after each I say "
          "how many are in their place and how many belong elsewhere.")
_NTH = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")
_OF_ONE_OPENED = _Lines("I shall have to change it by tomorrow.", "The hinges want oil. I had not noticed.",
                        "I trust you will tell nobody how.", "And I had thought that one rather good.")
_OF_ONE_SHUT = _Lines("It has kept out better burglars.", "There is always tomorrow's.", "I should not take it to heart. The lock doesn't.")


class Lock(_Theirs):
    """The day's lock, for one person to see. What they tried is kept, and what
    they are about to try only here."""
    CALLED = "discord_commands.lock"

    def __init__(self, game: daily_lock.Game, user: str, who: int, name: str, *, in_a_room: bool) -> None:
        self.game, self.user, self.name = game, user, name
        self.picked: list[str] = []
        self.to_show, self.remark = in_a_room, ""
        super().__init__(self._card(), who, ephemeral=True)

    def _card(self) -> Card:
        game, parts = self.game, []
        if not game.tries:
            parts.append(_RULES)
        for one in game.tries:
            in_place, elsewhere = game.met(one)
            parts.append(f"{_row(one)} {in_place} in place, {elsewhere} elsewhere")
        parts = ["\n".join(parts)]
        if game.opened:
            parts.append(f"**It opens**, on the {_NTH[len(game.tries) - 1]} try of seven.")
        elif game.over:
            parts.append(f"**It stays shut.** It was {_row(game.answer)}")
        else:
            parts.append(_row([*self.picked, *["open"] * (daily_lock.LONG - len(self.picked))]))
        if self.remark:
            parts[-1] += f"\n-# {self.remark}"
        at = "" if game.over else f"Try {len(game.tries) + 1} of {daily_lock.TRIES} · "
        return Card("memory", "The day's lock", tuple(parts), f"{at}another <t:{daily_lock.next_at(game.day)}:R>")

    def rows(self) -> list[list[discord.ui.Item]]:
        if self.game.over:
            return [[discord_cards.Press("Show the room", self.show)]] if self.to_show else []
        full = len(self.picked) == daily_lock.LONG
        sigils = [discord_cards.Press(_NAMED[one], functools.partial(self.pick, one), one, disabled=full or one in self.picked)
                  for one in daily_lock.SIGILS]
        return [sigils[:4], sigils[4:], [
            discord_cards.Press("Try it", self.attempt, style=discord.ButtonStyle.primary, disabled=not full),
            discord_cards.Press("Take one back", self.back, disabled=not self.picked)]]

    async def pick(self, sigil: str, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            if len(self.picked) < daily_lock.LONG and sigil not in self.picked:
                self.picked.append(sigil)
            await self.change(interaction, self._card())

    async def back(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            del self.picked[-1:]
            await self.change(interaction, self._card())

    async def attempt(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            if len(self.picked) == daily_lock.LONG:         # pressed twice at once: tried once
                one, self.remark = tuple(self.picked), ""
                if one in self.game.tries:
                    self.remark = "You tried that before, so it costs you nothing."
                else:
                    self.game = await run_blocking(daily_lock.attempt, self.user, self.game.day, one)
                    if self.game.over:
                        self.remark = (_OF_ONE_OPENED if self.game.opened else _OF_ONE_SHUT).one()
                self.picked = []
            await self.change(interaction, self._card())

    async def show(self, interaction: discord.Interaction) -> None:
        """A line for the room, which spoils it for nobody."""
        async with self.one_at_a_time:
            if not self.to_show:
                return
            self.to_show = False
            await self.change(interaction)
        did = (f"opened the day's lock on the {_NTH[len(self.game.tries) - 1]} try of seven" if self.game.opened
               else "left the day's lock as shut as it was")
        await say(interaction, f"{mark('memory')} **{_safe(self.name)}** {did}. {linked('`/lock`')} is the same for everybody.",
                  ephemeral=False)


def _row(sigils) -> str:
    return " ".join(mark(one) for one in sigils)


# --- /oracle -------------------------------------------------------------------

class Oracle(_Theirs):
    """The old cards that were dealt to somebody, and what is written of each.
    Of five, one is under a lid until they lift it. *Read them for me* has him
    say what he makes of them: `ask` asks him, and `tell` says it aloud where
    they can hear it. What they asked and what he said are here alone, for as
    long as it is up."""
    CALLED = "discord_commands.oracle"
    NOT_YOURS = "Those cards were dealt to somebody else. `/oracle` has yours."
    MOST_CHARS = 2000           # of his reading
    WORDLESS = "I have looked at them for a good while, and can add nothing to what they say."

    def __init__(self, dealt: tuple[oracle.Dealt, ...], who: int, name: str, *, question: str = "", kind: str = oracle.FOR_CARDS,
                 day: date | None = None, alone: bool = False, ephemeral: bool = False, ask, tell) -> None:
        """Not on the event loop: the cards are laid out in a picture. `day`:
        whose card it is, of one. `alone`: whether nobody else sees them.
        `kind`: what the question is, or "" where he couldn't say yet."""
        self.dealt, self.name, self.question, self.day, self.alone = dealt, name, question, day, alone
        self.kind, self.ask, self.tell = kind, ask, tell
        self.covered = len(dealt) == 5
        self.reads, self.reading, self.remark, self.told = False, "", "", False
        self.moon = oracle.noon(day) if day else datetime.now(timezone.utc)
        super().__init__(self._card(), who, ephemeral=ephemeral)

    def _lies_covered(self, n: int) -> bool:
        return self.covered and n == oracle.COVERED

    def _card(self) -> Card:
        whose, many = _safe(self.name), len(self.dealt)
        places = oracle.PLACES[many]
        told = [f"**{place}**\nStill warm, and yours to lift." if self._lies_covered(n)
                else f"**{one.called}**\n{one.says}" if many == 1 else f"**{place}: {one.called}**\n{one.says}"
                for n, (place, one) in enumerate(zip(places, self.dealt))]
        parts = [f"> {_safe(self.question)}"] if self.question and self.alone else []
        parts.append("\n".join(told))
        if self.reads:
            parts.append("_Let me turn them to the light._")
        elif self.reading:
            parts.append(self.reading)
        elif self.remark:
            parts.append(f"_{self.remark}_")
        moon = f"{oracle.lit(self.moon):.0%} of the moon is lit, so {oracle.tilt(self.moon):.0%} of the cards come reversed"
        shown = [("cover", False) if self._lies_covered(n) else (one.card.file, one.reversed) for n, one in enumerate(self.dealt)]
        return Card(
            "cards", {1: f"{whose}'s card for today", 3: f"Three cards for {whose}", 5: f"A table laid for {whose}"}[many],
            tuple(parts), moon + (f" · another <t:{oracle.next_at(self.day)}:R>" if self.day else ""),
            _picture("oracle.png", discord_pictures.oracle, shown, ", ".join(
                f"{place}: a covered dish" if self._lies_covered(n) else one.called if many == 1 else f"{place}: {one.called}"
                for n, (place, one) in enumerate(zip(places, self.dealt)))))

    def rows(self) -> list[list[discord.ui.Item]]:
        if self.covered:
            return [[discord_cards.Press("Lift the lid", self.lift, style=discord.ButtonStyle.primary)]]
        if self.reading:
            return []
        return [[discord_cards.Press("Read it for me" if len(self.dealt) == 1 else "Read them for me", self.read, "eye")]]

    async def lift(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            self.covered = False
            await self.change(interaction, await asyncio.to_thread(self._card))

    async def read(self, interaction: discord.Interaction) -> None:
        async with self.one_at_a_time:
            try:
                # Pressed twice at once they are read once. Nor again where that
                # only didn't get onto the card: its button is there for it.
                if not self.reading:
                    self.reads, self.remark = True, ""
                    await self.change(interaction, await asyncio.to_thread(self._card))
                    await self._look(interaction)
            finally:
                self.reads = False
                await self.change(interaction, await asyncio.to_thread(self._card))
            told, self.told = self.told, bool(self.reading)
        if self.reading and not self.alone and not told:
            await self.tell(interaction, self.reading)

    async def _look(self, interaction: discord.Interaction) -> None:
        if self.kind != oracle.FOR_CARDS:
            self.kind = self.kind or oracle.sort_of(self.question, await self.ask(interaction, oracle.to_sort(self.question)))
        if self.kind == oracle.FOR_CARDS:
            said = await self.ask(interaction, oracle.to_read(self.dealt, self.question, self.name, others=not self.alone))
            self.reading = _whole_sentences(said, self.MOST_CHARS)
        elif self.kind:
            # On the card it is as if he had no words: why is theirs alone.
            await say(interaction, oracle.INSTEAD[self.kind], ephemeral=interaction.guild_id is not None)
        self.remark = "" if self.reading else self.WORDLESS


def _whole_sentences(text: str, most: int) -> str:
    """As much of it as fits, without one that isn't finished: he may have come
    to the end of what he may say."""
    text = text[:most]
    if text.endswith((".", "!", "?", "…", '"', "”", ")", "*")):
        return text
    return text[:max(text.rfind(end) for end in (". ", "! ", "? ", "… ", ".\n", "!\n", "?\n")) + 1]
