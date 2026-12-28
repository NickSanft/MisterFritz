"""His games for the table on Discord (plan 28, F36): *Which of you is Fritz?*,
*Where in Tyria?* and the order of turns. bot_commands begins them; a table
(discord_table) keeps them.

Nothing is staked and nobody's score is kept: as a game is over, all that is
left of it is its message. He thinks for one of them alone, once, and is told
the question then and nothing of who plays or what they wrote.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time

import discord

import dice
import discord_table
import fritz_utils
import relay_format
import tables
import tyria_map
from bot_adapters import run_blocking
from discord_answers import say
from discord_cards import Card, Picture
from discord_table import Form, Game, alone, mention, mentions, put_up, show, whose
from tables import Table

logger = logging.getLogger(__name__)

NOT_YOURS = "Only whoever began it, or somebody who keeps order here, may do that."
A_KEY = "That looks like a key or a password, so I have kept nothing of it."


def _safe(text: str) -> str:
    """What somebody wrote, on a card that is his."""
    return relay_format.inert(text).replace("://", ":\u200b//")


def _in(minutes: int) -> float:
    return time.time() + minutes * 60


# --- Which of you is Fritz? -----------------------------------------------------

QUESTIONS = (
    "What is the best thing you ever found in a coat pocket?",
    "What would you put in a museum about your own week?",
    "Which sound do you like more than you should?",
    "What did you last lose an argument about?",
    "What is always in your fridge, and why?",
    "Which chore do you secretly enjoy?",
    "What would you name a boat?",
    "What did you believe for far too long as a child?",
    "What do you always pack and never use?",
    "Which word do you never spell right?",
    "What is the worst present you ever had to pretend to like?",
    "What would you do with one more hour today?",
    "Which food would you give up last?",
    "What do you always say when you drop something?",
    "What is the oldest thing you still use?",
    "What would your autobiography be called?",
    "Which rule do you break without a second thought?",
    "What did you last buy that you didn't need?",
    "What is the strangest thing on your desk?",
    "Which smell takes you straight back somewhere?",
    "What would you like to be asked more often?",
    "What do you do when you can't sleep?",
    "Which song do you know all the words to, sadly?",
    "What is your worst habit in the kitchen?",
    "What would you hide under a floorboard?",
    "What was the last thing that made you laugh out loud?",
    "Which animal would make the worst neighbour?",
    "What do you collect without meaning to?",
    "What would you ban, if it were only for a day?",
    "Which job would you be terrible at?",
    "What is the best excuse you ever heard?",
    "What do you still do the way your family did it?",
    "Which game do you always win?",
    "What would you order if somebody else paid?",
    "What is the smallest thing that can ruin your morning?",
    "Which season do you defend against everybody?",
    "What is the last thing you fixed yourself?",
    "What would you take from a burning library?",
    "Which skill do you have that is of no use at all?",
    "What do you say to a cat you don't know?",
    "What did you think being grown up would be like?",
    "Which gadget has let you down the most?",
    "What would you serve to a visiting king?",
    "What do you always forget at the shop?",
    "Which place would you go back to tomorrow?",
    "What is the bravest thing you ate?",
    "What would you put on a sign by your front door?",
    "Which villain had a point?",
    "What is your most used excuse for being late?",
    "What would you do first if the power went out for a week?",
    "Which superstition do you keep, just in case?",
    "What was your first ever username like?",
    "What do you do to look busy?",
    "Which piece of advice did you ignore, and were right?",
    "What would you win a medal for?",
    "What is the longest you ever waited for something silly?",
    "Which board game ends friendships?",
    "What do you miss that nobody makes any more?",
    "What would you ask a ghost?",
    "Which weather suits you best?",
)
# How he is to write, for one answer: each time another, so that nobody learns
# to know him by it.
_MANNERS = (
    "in three to six words, no whole sentence",
    "in one plain sentence of at most ten words",
    "in one sentence with one small, exact detail in it",
    "offhand, the way people type on a phone",
    "with dry understatement, in at most twelve words",
    "a little embarrassed about it, in one short sentence",
)
_ASKS = """We are playing a parlour game on this server, and you play along. Everybody answers one question in private, \
yours is put among the answers with no name on it, and then they guess which one is yours. They all know that you play.

So for this one answer leave your own voice, and write as one of them might: a person at a keyboard, with an ordinary life. \
No courtesy, no butler, no tea, no silver, nothing of being an assistant or a program, no list, no emoji. Make something up \
that is everyday and particular, not the first thing that everybody would say, and not clever for its own sake.

Write it {manner}. The answer alone, nothing before or after it.

The question: {question}"""
_GIVES_HIM_AWAY = re.compile(r"\b(fritz|butlers?|sir|madam|as an ai|language model|assistant|teapots?|silverware|household|indeed|quite so)\b", re.I)
LONGEST = 120
MOST = 14               # answers, beside his: with it, and one button more, four rows
_LETTERS = "ABCDEFGHIJKLMNO"


def alike(text: str) -> str:
    """An answer as all of them are shown, his too: in small letters and with
    no full stop, as what gives him away is how he writes one."""
    for odd, plain in (("\u2018\u2019\u02bc", "'"), ("\u201c\u201d\u201e\u00ab\u00bb", '"'), ("\u2013\u2014", "-"), ("\u2026", "...")):
        text = text.translate(dict.fromkeys(map(ord, odd), plain))
    text = " ".join(text.split())
    if len(text) > 2 and text[0] == text[-1] == '"' and '"' not in text[1:-1]:
        text = text[1:-1].strip()
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    return text.lower()


class WhoIsFritz(Game):
    """He puts a question, each writes an answer in private, and his is among
    them."""

    KIND, MINUTES, MOST_MINUTES = "who", 5, 30
    AWAY = "I would have to answer it as well, and I can't think just now. Ask me again shortly."

    def __init__(self) -> None:
        self._asked: list[str] = []

    def _question(self) -> str:
        """None of the last forty."""
        question = dice.CHANCE.choice([one for one in QUESTIONS if one not in self._asked])
        self._asked = [*self._asked, question][-40:]
        return question

    async def begin(self, interaction: discord.Interaction, minutes: int, ask) -> None:
        """`ask(interaction, words)` is what he says to them, asked apart."""
        async with discord_table.another(interaction, self.KIND) as may:
            if not may:
                return
            await interaction.response.defer(thinking=True)
            question = self._question()
            his = await self._his(interaction, question, ask)
            if not his:
                await say(interaction, self.AWAY, ephemeral=False)
                return
            table = await asyncio.to_thread(
                tables.lay, self.KIND, interaction.guild_id, interaction.channel_id, whose(interaction.user),
                {"question": question, "his": his, "minutes": minutes}, _in(minutes))
            await put_up(interaction, table)

    @staticmethod
    async def _his(interaction, question: str, ask) -> str:
        """What he answers, or nothing. He has three tries at not sounding like
        himself."""
        for _ in range(3):
            said = await ask(interaction, _ASKS.format(manner=dice.CHANCE.choice(_MANNERS), question=question))
            said = alike(said.strip().split("\n")[0].strip(" *_`"))
            if said and len(said) <= LONGEST and not _GIVES_HIM_AWAY.search(said):
                return said
        logger.info("No answer of his would do for the game")
        return ""

    # What it shows.

    def card(self, table: Table) -> Card:
        state, answers = table.state, table.of("answer")
        question, ends = f"**{state['question']}**", f"<t:{int(table.ends)}:R>"
        if "letter" not in state:
            return Card("eye", "Which of you is Fritz?", (
                question + "\nPress *Answer* and write yours: nobody sees it before the others'. Mine will be among them, and I shall try "
                "to sound like one of you.",
                f"Answered: {len(answers)}"), f"The answers are read out {ends}, or once whoever began this presses *That's everybody*")
        guessed = sum("guess" in said for said in table.seats.values())
        return Card("eye", "Which of these is mine?", (question, self._listed(table), f"Guessed: {guessed}"),
                    f"One guess each, which you may change. I tell you {ends}, or once all who answered have guessed")

    @staticmethod
    def _letters(table: Table) -> dict[str, tuple[str, str]]:
        """Each letter's answer, and whose it is: nobody's for his."""
        its = {said["letter"]: (said["answer"], who) for who, said in table.seats.items() if "letter" in said}
        return dict(sorted({**its, table.state["letter"]: (table.state["his"], "")}.items()))

    def _listed(self, table: Table) -> str:
        return "\n".join(f"**{letter}**  {_safe(answer)}" for letter, (answer, _) in self._letters(table).items())

    def rows(self, table: Table) -> list[list[discord_table.Press]]:
        if "letter" not in table.state:
            return [[self.button(table, "answer", "Answer", style=discord.ButtonStyle.primary),
                     self.button(table, "enough", "That's everybody", "answers")]]
        each = [self.button(table, "guess", letter, letter) for letter in self._letters(table)]
        each.append(self.button(table, "enough", "Show it", "guesses"))
        return [each[at:at + 5] for at in range(0, len(each), 5)]

    def over(self, table: Table) -> float:
        return table.ends + (0 if "letter" in table.state else table.state["minutes"] * 60)

    # What is done at it.

    async def pressed(self, interaction, table, act, which) -> None:
        if act == "another":
            cog = interaction.client.get_cog("FritzCommands")
            await self.begin(interaction, int(which or self.MINUTES), cog.ask_for_a_game)
        elif act == "answer":
            await self._write(interaction, table)
        elif act == "guess":
            await self._guess(interaction, table.id, which)
        elif not self.theirs(interaction, table):
            await say(interaction, NOT_YOURS, ephemeral=True)
        else:
            await interaction.response.defer()
            async with alone(table.id):
                now = await asyncio.to_thread(tables.look, table.id)
                # Of two presses the second, or a late one, would end what the
                # first began.
                if now is not None and which == ("guesses" if "letter" in now.state else "answers"):
                    await self._on(now, interaction)

    async def _write(self, interaction, table: Table) -> None:
        if "letter" in table.state:
            await say(interaction, "The answers have been read out. You may still guess.", ephemeral=True)
            return
        said = table.seats.get(whose(interaction.user), {}).get("answer")
        form = Form("Which of you is Fritz?", self.KIND, lambda sent: self._answered(sent, table.id, words.component.value))
        words = discord.ui.Label(
            text="Your answer", description="All are shown in small letters. Who wrote which is told as the game ends.",
            component=discord.ui.TextInput(max_length=LONGEST, default=said))
        form.add_item(discord.ui.TextDisplay(f"**{table.state['question']}**"))
        form.add_item(words)
        await interaction.response.send_modal(form)

    async def _answered(self, interaction, number: int, words: str) -> None:
        if fritz_utils.secret_shaped(words):
            await say(interaction, A_KEY, ephemeral=True)
            return
        if not alike(words):
            await say(interaction, "There were no words in it.", ephemeral=True)
            return
        await interaction.response.defer()
        who = whose(interaction.user)
        async with alone(number):
            table = await asyncio.to_thread(tables.look, number)
            if table is None or "letter" in table.state:
                told = "The answers had been read out by then, so yours isn't among them." if table else discord_table.OVER
            elif who not in table.of("answer") and len(table.of("answer")) >= MOST:
                told = f"There are {MOST} answers, and that is as many as I can read out. You may guess, once they are."
            else:
                table = await asyncio.to_thread(tables.sit, number, who, answer=alike(words))
                await show(table, press=interaction)
                told = "I have it. Press *Answer* again if you think of a better one."
        await say(interaction, told, ephemeral=True)

    async def _guess(self, interaction, number: int, letter: str) -> None:
        await interaction.response.defer()
        who = whose(interaction.user)
        async with alone(number):
            table = await asyncio.to_thread(tables.look, number)
            if table is None or "letter" not in table.state:
                told = discord_table.OVER
            elif table.seats.get(who, {}).get("letter") == letter:
                told = "That one is your own."
            elif letter not in self._letters(table):
                told = "Whoever wrote that one has taken it back."
            else:
                table = await asyncio.to_thread(tables.sit, number, who, guess=letter)
                told = f"You say it is **{letter}**. You may change it as long as the game lasts."
                if all("guess" in said for said in table.seats.values()):
                    told = f"You say it is **{letter}**."
                    await self._tell(table, interaction)
                else:
                    await show(table, press=interaction)
        await say(interaction, told, ephemeral=True)

    async def time_is_up(self, table: Table) -> None:
        await self._on(table, None)

    async def _on(self, table: Table, press) -> None:
        """From the answers to the guesses, and from those to the end."""
        if "letter" in table.state:
            await self._tell(table, press)
            return
        answers = table.of("answer")
        if len(answers) < 2:
            await show(table, Card("eye", "Which of you is Fritz?", (
                f"**{table.state['question']}**\nIt takes two of you at least, so nobody finds out. I would have said: {_safe(table.state['his'])}",)),
                [self._again(table)], press)
            await asyncio.to_thread(tables.clear, table.id)
            return
        letters = dice.CHANCE.sample(_LETTERS[:len(answers) + 1], len(answers) + 1)
        its = dict(zip(answers, letters[1:]))
        table = table._replace(state={**table.state, "letter": letters[0]}, ends=_in(table.state["minutes"]),
                               seats={who: {**said, **({"letter": its[who]} if who in its else {})} for who, said in table.seats.items()})
        # Shown first: were it kept and not shown, there would be nothing to
        # guess with. Whoever presses meanwhile waits.
        await show(table, press=press)
        await asyncio.to_thread(tables.deal, table.id, {who: {"letter": letter} for who, letter in its.items()}, table.state, table.ends)
        discord_table.CLOCK.moved()

    async def _tell(self, table: Table, press) -> None:
        guesses, mine = table.of("guess"), table.state["letter"]
        lines = []
        for letter, (answer, who) in self._letters(table).items():
            taken = sum(guess == letter for guess in guesses.values())
            lines.append(f"**{letter}**  {_safe(answer)} · " + (
                "**mine**" if letter == mine else mention(who) + (f", taken for me by {taken}" if taken else "")))
        found = [who for who, guess in guesses.items() if guess == mine]
        await show(table, Card("eye", "Which of you was Fritz?", (
            f"**{table.state['question']}**", "\n".join(lines),
            f"Found me: {mentions(found)}" if found else "Nobody found me. I am a little proud, and a little hurt.")),
            [self._again(table)], press)
        await asyncio.to_thread(tables.clear, table.id)

    def _again(self, table: Table) -> list[discord_table.Press]:
        return [self.button(None, "another", "Another", str(table.state["minutes"]), seal="eye")]


# --- Where in Tyria? ------------------------------------------------------------

class WhereInTyria(Game):
    """A piece of the painted map, and four zones it may be in."""

    KIND, MINUTES, MOST_MINUTES = "where", 3, 30
    NO_MAP = "ArenaNet has no piece of the map for me just now. Ask me again shortly."
    _SHOWS = "A piece of the painted map of Tyria, with a gold ring in the middle"

    async def begin(self, interaction: discord.Interaction, minutes: int) -> None:
        if not fritz_utils.GW2_ENABLED:         # by the button of a game from before
            await say(interaction, "Guild Wars 2 is switched off here.", ephemeral=True)
            return
        async with discord_table.another(interaction, self.KIND) as may:
            if not may:
                return
            await interaction.response.defer(thinking=True)
            try:
                at = await run_blocking(tyria_map.somewhere)
            except tyria_map.NoMap:
                await say(interaction, self.NO_MAP, ephemeral=False)
                return
            table = await asyncio.to_thread(
                tables.lay, self.KIND, interaction.guild_id, interaction.channel_id, whose(interaction.user),
                {"among": at.among, "zone": at.zone.name, "region": at.zone.region, "levels": at.zone.levels, "place": at.place,
                 "minutes": minutes}, _in(minutes), at.picture)
            await put_up(interaction, table)

    def _card(self, table: Table, heading: str, *parts: str, foot: str) -> Card:
        return Card("compass", heading, parts, foot + "Map © ArenaNet", Picture("where.jpg", table.picture, self._SHOWS))

    def card(self, table: Table) -> Card:
        return self._card(table, "Where in Tyria?", "The ring is round a place in one of these four zones. One guess each, which you may "
                          "change, and only you see it.", foot=f"I tell you <t:{int(table.ends)}:R> · ")

    def rows(self, table: Table) -> list[list[discord_table.Press]]:
        return [[self.button(table, "guess", name, str(n)) for n, name in enumerate(table.state["among"])],
                [self.button(table, "hint", "A hint"), self.button(table, "enough", "Show it")]]

    async def pressed(self, interaction, table, act, which) -> None:
        if act == "another":
            await self.begin(interaction, int(which or self.MINUTES))
        elif act == "enough" and not self.theirs(interaction, table):
            await say(interaction, NOT_YOURS, ephemeral=True)
        elif act == "enough":
            await interaction.response.defer()
            async with alone(table.id):
                if table := await asyncio.to_thread(tables.look, table.id):
                    await self._tell(table, interaction)
        else:
            who = whose(interaction.user)
            said = {"hint": True} if act == "hint" else {"guess": table.state["among"][int(which)]}
            async with alone(table.id):
                there = await asyncio.to_thread(tables.sit, table.id, who, **said)
            await say(interaction, discord_table.OVER if there is None else
                      f"The ring is round *{table.state['place']}*." if act == "hint" else
                      f"You say **{said['guess']}**. You may change it as long as the game lasts.", ephemeral=True)

    async def time_is_up(self, table: Table) -> None:
        await self._tell(table, None)

    async def _tell(self, table: Table, press) -> None:
        state, guesses = table.state, table.of("guess")
        low, high = state["levels"]
        hinted = table.of("hint")
        knew = [mention(who) + (" with the hint" if who in hinted else "") for who, guess in guesses.items() if guess == state["zone"]]
        others = [who for who, guess in guesses.items() if guess != state["zone"]]
        said = "\n".join(filter(None, (f"Knew it: {', '.join(knew[:20])}" if knew else "", f"Elsewhere: {mentions(others)}" if others else "")))
        await show(table, self._card(
            table, f"{state['zone']}", f"The ring is round *{state['place']}*, in {state['region']}"
            + (f", for levels {low} to {high}." if 0 < low < high else "."), said or "Nobody guessed.", foot=""),
            [[self.button(None, "another", "Another", str(state["minutes"]), seal="compass")]], press)
        await asyncio.to_thread(tables.clear, table.id)


# --- The order of turns ---------------------------------------------------------

class Turns(Game):
    """Who is next, for a fight at a table of their own: one message that keeps
    the order. Whoever has the higher number comes first; of two alike, the one
    that adds more to the die, and then the one that joined first."""

    KIND, MOST = "turns", 25
    LASTS_S = 12 * 60 * 60
    _ADDS = re.compile(r"[+\-\u2212]\s?\d{1,3}")
    FULL = f"There are {MOST} in it, and that is as many as I keep in order."

    async def begin(self, interaction: discord.Interaction) -> None:
        """The channel's, brought down to where they are; or a new one."""
        if lacking := discord_table.lacks(interaction):
            await say(interaction, f"I may not see this channel, so I couldn't keep the order in it. My role lacks {lacking} here.", ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        async with alone((self.KIND, interaction.channel_id)):
            old = await asyncio.to_thread(tables.there, self.KIND, interaction.guild_id, interaction.channel_id)
            if old is None or not await self._moved(interaction, old.id):
                await put_up(interaction, await asyncio.to_thread(
                    tables.lay, self.KIND, interaction.guild_id, interaction.channel_id, whose(interaction.user),
                    {"turn": None, "round": 1, "next": 1}, time.time() + self.LASTS_S))

    async def _moved(self, interaction, number: int) -> bool:
        """Down to where they are, unless it has ended meanwhile."""
        async with alone(number):
            if (old := await asyncio.to_thread(tables.look, number)) is None:
                return False
            sent = await say(interaction, None, view=discord_table.layout(self.card(old), self.rows(old)), ephemeral=False,
                             allowed_mentions=discord_table.NOBODY)
            await asyncio.to_thread(tables.change, old.id, message=sent.id, ends=time.time() + self.LASTS_S)
        try:
            await discord_table.message_of(old).delete()
        except discord_table.UNDONE as e:
            logger.info("The order of turns has moved, and what was there before stays: %s", type(e).__name__)
        return True

    @staticmethod
    def order(table: Table) -> list[list]:
        """Each in it, [number, name, what it came to, what it adds, how], as
        they come."""
        return sorted((one for its in table.of("in").values() for one in its), key=lambda one: (-one[2], -one[3], one[0]))

    def card(self, table: Table) -> Card:
        order, turn = self.order(table), table.state["turn"]
        lines = [f"**➤ {came} · {_safe(name)}**" if number == turn else f"{came} · {_safe(name)}" for number, name, came, _, _ in order]
        return Card("blade", "The order of turns" + (f" · round {table.state['round']}" if turn else ""),
                    ("\n".join(lines) or "Nobody is in it yet. Press *Join*.",),
                    f"{len(order)} in it" + ("" if turn or not order else ". Begin once all of you are") if order else "")

    def rows(self, table: Table) -> list[list[discord_table.Press]]:
        order, state = self.order(table), table.state
        now = f"{state['turn']}-{state['round']}" if state["turn"] else ""
        steps = [self.button(table, "next", "Next turn" if now else "Begin", now or "0", style=discord.ButtonStyle.primary)] if order else []
        steps += [self.button(table, "back", "Back", now)] if now else []
        return [[*steps, self.button(table, "join", "Join")],
                [*([self.button(table, "out", "Take out")] if order else []), self.button(table, "end", "End it")]]

    async def pressed(self, interaction, table, act, which) -> None:
        who = whose(interaction.user)
        if act == "join":
            await self._ask_in(interaction, table)
        elif act == "out":
            await self._ask_out(interaction, table, who)
        elif not (self.theirs(interaction, table) or (act != "end" and table.seats.get(who, {}).get("in"))):
            await say(interaction, NOT_YOURS if act == "end" else "That is for those who are in it.", ephemeral=True)
        else:
            await interaction.response.defer()
            async with alone(table.id):
                if (table := await asyncio.to_thread(tables.look, table.id)) is None:
                    return
                if act == "end":
                    rounds = table.state["round"]
                    await show(table, Card("blade", "The order of turns", (
                        "It is over" + (f", after {rounds} round{'s' * (rounds != 1)}." if table.state["turn"] else "."),)), [], interaction)
                    await asyncio.to_thread(tables.clear, table.id)
                    return
                state = table.state
                # Two who press at once mean the same turn.
                if which == (f"{state['turn']}-{state['round']}" if state["turn"] else "0"):
                    table = await self._now(table, self._step(table, 1 if act == "next" else -1))
                await show(table, press=interaction)

    async def _now(self, table: Table, state: dict) -> Table:
        order = [one[0] for one in self.order(table)]
        if not state["turn"] or state["turn"] in order:
            state = {**state, "order": order}
        return await asyncio.to_thread(tables.change, table.id, state=state, ends=time.time() + self.LASTS_S) or table

    def _step(self, table: Table, by: int) -> dict:
        """One turn on, or back: from the last one in a round to the first in
        the next. Before the first there is none."""
        state, numbers = table.state, [one[0] for one in self.order(table)]
        turn = state["turn"]
        if not numbers or not turn:
            at = 0
        elif turn in numbers:
            at = numbers.index(turn) + by
        else:
            # Gone by /forget: from where they were, which is after whoever
            # is left of those before them.
            before = [one for one in state["order"][:state["order"].index(turn)] if one in numbers]
            at = (numbers.index(before[-1]) if before else -1) + (by > 0)
        if not numbers or (at < 0 and state["round"] == 1):
            return {**state, "turn": None}
        return {**state, "turn": numbers[at % len(numbers)], "round": state["round"] + (at >= len(numbers)) - (at < 0)}

    async def _ask_in(self, interaction, table: Table) -> None:
        name = discord.ui.Label(text="Who", component=discord.ui.TextInput(max_length=40, default=interaction.user.display_name[:40]))
        roll = discord.ui.Label(
            text="Initiative", description="+3 rolls a d20 and adds it; 17 is taken as it is; dice are rolled as /roll does. Empty: a d20",
            component=discord.ui.TextInput(max_length=60, required=False, placeholder="+3"))
        form = Form("Join the order of turns", self.KIND, lambda sent: self._join(sent, table.id, name.component.value, roll.component.value))
        form.add_item(name)
        form.add_item(roll)
        await interaction.response.send_modal(form)

    @classmethod
    def rolled(cls, asked: str) -> tuple[int, int, str]:
        """What it comes to, what is added to the die, and how. Raises
        dice.Unreadable."""
        asked = " ".join(asked.split())
        if re.fullmatch(r"\d{1,3}", asked):
            return int(asked), 0, ""
        adds = cls._ADDS.fullmatch(asked)
        asked = f"1d20{asked.replace(' ', '').replace(chr(0x2212), '-')}" if adds else asked or "1d20"
        rolls = dice.roll(asked)
        if len(rolls) != 1 or rolls[0].counts:
            raise dice.Unreadable("One roll with one sum, please: `+3`, `17` or `1d20+3`.")
        added = re.search(r"([+-])\s?(\d{1,3})(?=\D*$)", asked)
        return int(rolls[0].total), int(added[1] + added[2]) if added else 0, rolls[0].sum()

    async def _join(self, interaction, number: int, name: str, roll: str) -> None:
        if fritz_utils.secret_shaped(name) or fritz_utils.secret_shaped(roll):
            await say(interaction, A_KEY, ephemeral=True)
            return
        name = " ".join(name.split())
        if not name:
            await say(interaction, "It needs a name.", ephemeral=True)
            return
        try:
            came, adds, how = await asyncio.to_thread(self.rolled, roll)
        except dice.Unreadable as e:
            await say(interaction, str(e), ephemeral=True)
            return
        await interaction.response.defer()
        who = whose(interaction.user)
        async with alone(number):
            table = await asyncio.to_thread(tables.look, number)
            if table is None or len(self.order(table)) >= self.MOST:
                await say(interaction, self.FULL if table else discord_table.OVER, ephemeral=True)
                return
            its = [*table.seats.get(who, {}).get("in", []), [table.state["next"], name, came, adds, how]]
            table = await asyncio.to_thread(tables.sit, number, who, **{"in": its})
            table = await self._now(table, {**table.state, "next": table.state["next"] + 1})
            await show(table, press=interaction)
        await say(interaction, f"{_safe(name)}: " + (f"{how} = **{came}**" if how else f"**{came}**"), ephemeral=True)

    async def _ask_out(self, interaction, table: Table, who: str) -> None:
        its = self.order(table) if self.theirs(interaction, table) else self.order(table._replace(
            seats={who: table.seats.get(who, {})}))
        if not its:
            await say(interaction, "There is nobody of yours in it.", ephemeral=True)
            return
        # For them alone, on a message of its own: it needn't outlive him.
        view = discord.ui.View(timeout=300)
        menu = discord.ui.Select(placeholder="Who leaves it?", options=[
            discord.SelectOption(label=f"{came} · {name}"[:100], value=str(number)) for number, name, came, _, _ in its])

        async def chosen(press: discord.Interaction) -> None:
            await press.response.edit_message(content="Done.", view=None)
            try:
                await self._out(table.id, int(menu.values[0]))
            except Exception as e:
                await discord_table.failed(press, e, self.KIND)
        menu.callback = chosen
        view.add_item(menu)
        await say(interaction, "Who leaves it?", ephemeral=True, view=view)

    async def _out(self, number: int, gone: int) -> None:
        async with alone(number):
            table = await asyncio.to_thread(tables.look, number)
            if table is None:
                return
            state = table.state
            if state["turn"] == gone:
                state = self._step(table, 1)
                if state["turn"] == gone:       # the only one
                    state = {**state, "turn": None, "round": 1}
            for who, its in table.of("in").items():
                if any(one[0] == gone for one in its):
                    await asyncio.to_thread(tables.sit, number, who, **{"in": [one for one in its if one[0] != gone]})
            await show(await self._now(table, state))

    async def time_is_up(self, table: Table) -> None:
        await show(table, Card("blade", "The order of turns", ("I have put it away: nobody had pressed anything for half a day.",)), [])
        await asyncio.to_thread(tables.clear, table.id)


WHO, WHERE, TURNS = WhoIsFritz(), WhereInTyria(), Turns()
