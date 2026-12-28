"""A table on Discord (plan 28, F36): a card with buttons that work once he is
started anew, for everybody in the channel, and an end that comes by itself.
What is at one is a Game: discord_parlour has his three, and discord_almanac
the post he keeps in a server.

Every button on such a card is a DynamicItem, as the relay's are and by the
same rules (relay_router): it says in its id which table it is at, and what it
does. tables.py has the rest. One card has none of the other kind
(discord_cards says why).

What several do at one table at once is done one after the other, each to the
table as it is by then. It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import weakref
from dataclasses import replace

import aiohttp
import discord

import discord_here
import discord_seals
import fritz_utils
import tables
from bot_adapters import fritz_error, why_not
from discord_answers import say
from discord_cards import Card, on_it
from tables import Table

logger = logging.getLogger(__name__)

NOBODY = discord.AllowedMentions.none()
# What there is where Discord says no, or isn't to be reached.
UNDONE = (discord.HTTPException, aiohttp.ClientError, OSError)
OVER = "That one is over."
# How long he goes on trying to say that one is over, where Discord doesn't
# answer: a minute, two, four... until it has been a day.
_AGAIN_S, _MOST_AGAIN = 60, 24
# A PC that slept may think it is earlier than it is, until he looks.
_LOOKS_EVERY_S = 300

GAMES: dict[str, "Game"] = {}


def whose(user) -> str:
    """The account itself, whoever it is linked to: it is mentioned by it."""
    return fritz_utils.canonical_user_id("discord", user.id)


def mention(who: str) -> str:
    return f"<@{who.removeprefix('discord-')}>"


def mentions(some, most: int = 20) -> str:
    some = list(some)
    return ", ".join(map(mention, some[:most])) + (f" and {len(some) - most} more" if len(some) > most else "")


# One for each table that is in use, and gone with its last user.
_alone: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def alone(what) -> asyncio.Lock:
    """`async with alone(table.id)`: nobody else is at that table meanwhile."""
    lock = _alone.get(what)
    if lock is None:
        lock = _alone[what] = asyncio.Lock()
    return lock


class Press(discord.ui.DynamicItem[discord.ui.Button],
            template=r"fritz:table:(?P<kind>[a-z]+):(?P<table>\d{1,18}):(?P<act>[a-z]+)(?::(?P<which>[\w-]{1,24}))?"):
    """One button at a table, 0 for none in particular."""

    def __init__(self, kind: str, table: int, act: str, which: str = "", *, label: str = "", seal: str | None = None,
                 style=discord.ButtonStyle.secondary) -> None:
        self.kind, self.table, self.act, self.which, self.seal = kind, table, act, which, seal
        super().__init__(discord.ui.Button(label=label, style=style,
                                           custom_id=f"fritz:table:{kind}:{table}:{act}" + (f":{which}" if which else "")))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(match["kind"], int(match["table"]), match["act"], match["which"] or "", label=item.label or "")

    async def callback(self, interaction: discord.Interaction) -> None:
        try:
            game = GAMES.get(self.kind)
            table = await asyncio.to_thread(tables.look, self.table) if self.table else None
            if game is None or (self.table and table is None):
                await say(interaction, OVER, ephemeral=True)
            else:
                await game.pressed(interaction, table, self.act, self.which)
        except Exception as e:
            await failed(interaction, e, self.kind)


async def failed(interaction: discord.Interaction, error: Exception, kind: str) -> None:
    text = fritz_error(f"discord_table.{kind}", error, note=why_not(error))
    try:
        await say(interaction, text, ephemeral=True)
    except Exception as e:
        logger.warning("could not say what went wrong at a table: %s", type(e).__name__)


class Form(discord.ui.Modal):
    """One that is filled in for a table: `act` with the press that sent it."""

    def __init__(self, title: str, kind: str, act) -> None:
        # Not discord.py's default of never (bot_commands says why).
        super().__init__(title=title, timeout=30 * 60)
        self._kind, self._act = kind, act

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self._act(interaction)

    async def on_error(self, interaction: discord.Interaction, error: Exception, /) -> None:
        await failed(interaction, error, self._kind)


class Game:
    """One kind of table. Its card and what is under it are made from what is
    kept of the table alone, whenever they are needed."""

    KIND = ""
    # Whether it goes on until somebody ends it, however long Discord is away.
    LASTS = False

    def card(self, table: Table) -> Card:
        raise NotImplementedError

    def rows(self, table: Table) -> list[list[Press]]:
        return []

    def over(self, table: Table) -> float:
        """When it is over at the latest."""
        return table.ends

    async def pressed(self, interaction: discord.Interaction, table: Table | None, act: str, which: str) -> None:
        """A press that nobody has answered yet."""
        raise NotImplementedError

    async def time_is_up(self, table: Table) -> None:
        """With nobody else at it. What it raises has it asked again later, and
        the table is to be as it was then."""
        raise NotImplementedError

    def button(self, table: Table | None, act: str, label: str, which: str = "", **more) -> Press:
        return Press(self.KIND, table.id if table else 0, act, which, label=label, **more)

    def theirs(self, interaction: discord.Interaction, table: Table) -> bool:
        """Whether it is for them to end: they laid it, or keep order there."""
        user = interaction.user
        return (whose(user) == table.by or interaction.permissions.manage_messages
                or fritz_utils.is_admin(whose(user), display_name=user.name))


def layout(card: Card, rows: list[list[Press]]) -> discord.ui.LayoutView:
    view, box = discord.ui.LayoutView(timeout=None), card.box()
    for row in rows:
        for press in row:
            # Now, and not as it was made: discord_seals.sent asks for all of
            # it again where one of his seals is gone.
            press.item.emoji = on_it(press.seal) if press.seal else None
        box.add_item(discord.ui.ActionRow(*row))
    view.add_item(box)
    # Before it is sent, as the relay's (relay_router.relay_view says why).
    view.stop()
    return view


def lacks(interaction: discord.Interaction) -> str:
    """What he hasn't of what he needs to change a message of his there."""
    return "" if interaction.app_permissions.view_channel else "View Channel"


async def put_up(interaction: discord.Interaction, table: Table) -> Table | None:
    """In answer to a command or a press that was put off (defer, thinking)."""
    game = GAMES[table.kind]
    card, rows = game.card(table), game.rows(table)
    try:
        sent = await discord_seals.sent(lambda: say(interaction, None, view=layout(card, rows), ephemeral=False, file=card.file(),
                                                    allowed_mentions=NOBODY))
        table = await asyncio.to_thread(tables.change, table.id, message=sent.id)
    except BaseException:
        await asyncio.to_thread(tables.clear, table.id)
        raise
    CLOCK.moved()
    return table


async def show(table: Table, card: Card | None = None, rows: list[list[Press]] | None = None,
               press: discord.Interaction | None = None) -> None:
    """The table as it is now, or that, in its place: by way of a `press` of
    something on it that was put off, or by his own right to change it. That
    was on another message if the table has moved since."""
    game = GAMES[table.kind]
    card = card or game.card(table)
    rows = game.rows(table) if rows is None else rows
    pressed = press is not None and press.message is not None and press.message.id == table.message
    pictured, card = card.picture is not None, card if pressed else as_may_be(card, table)

    async def edit():
        how = {"view": layout(card, rows), "allowed_mentions": NOBODY,
               **({"attachments": [card.file()] if card.picture else []} if pictured else {})}
        if pressed:
            await press.edit_original_response(**how)
        else:
            await message_of(table).edit(**how)
    await discord_seals.sent(edit)


def as_may_be(card: Card, table: Table) -> Card:
    """Without its picture where he may put none up by his own right: Discord
    refuses all of it otherwise. A thread that was put away isn't among the
    channels he knows of."""
    guild = CLOCK.client.get_guild(table.guild)
    there = guild and guild.get_channel_or_thread(table.channel)
    return card if there and discord_here.may(guild.me, there).attach_files else replace(card, picture=None)


def message_of(table: Table) -> discord.PartialMessage:
    return CLOCK.client.get_partial_messageable(table.channel, guild_id=table.guild).get_partial_message(table.message)


def link(table: Table) -> str:
    return f"https://discord.com/channels/{table.guild}/{table.channel}/{table.message}"


class _Clock:
    """Ends each table when it said it would, and goes on with what ended
    while he was away."""

    def __init__(self) -> None:
        self.client, self._keeping = None, None
        self._changed: asyncio.Event | None = None
        self._tried: dict[int, int] = {}

    def keep(self, client) -> None:
        """From every login on. Waited for by nothing."""
        self.client = client
        if self._keeping is None or self._keeping.done():
            self._changed = asyncio.Event()
            self._keeping = asyncio.get_running_loop().create_task(self._keep(), name="His tables")

    def moved(self) -> None:
        """One may end sooner than those he knew of."""
        if self._changed is not None:
            self._changed.set()

    async def _keep(self) -> None:
        while True:
            self._changed.clear()
            rest: float | None = _AGAIN_S
            try:
                for number in await asyncio.to_thread(tables.due, time.time()):
                    await self.end(number)
                soonest = await asyncio.to_thread(tables.next_end)
                rest = None if soonest is None else min(max(soonest - time.time(), 0.05), _LOOKS_EVERY_S)
            except Exception:
                logger.warning("His tables on Discord couldn't be looked after just now", exc_info=True)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), rest)

    async def end(self, number: int) -> None:
        async with alone(number):
            table = await asyncio.to_thread(tables.look, number)
            if table is None or table.ends > time.time():
                return
            game, tried = GAMES.get(table.kind), self._tried.pop(number, 0)
            if game is None or (tried >= _MOST_AGAIN and not game.LASTS):
                await asyncio.to_thread(tables.clear, number)
                return
            try:
                await game.time_is_up(table)
            except (discord.NotFound, discord.Forbidden) as e:
                logger.info("A table is over, and its message is out of his reach: %s", type(e).__name__)
                await asyncio.to_thread(tables.clear, number)
            except Exception as e:
                logger.warning("A table's time is up, and that couldn't be shown: %s", type(e).__name__)
                self._tried[number] = tried + 1
                await asyncio.to_thread(tables.change, number, state=table.state,
                                        ends=time.time() + _AGAIN_S * min(2 ** min(tried, 6), 60))


CLOCK = _Clock()


def install(client, *games: Game) -> None:
    """Before he logs in: a button pressed before then finds nobody."""
    GAMES.update((game.KIND, game) for game in games)
    client.add_dynamic_items(Press)


# Those being laid, by their kind and channel: he may have to think first.
_coming: set[tuple[str, int]] = set()


@contextlib.asynccontextmanager
async def another(interaction: discord.Interaction, kind: str):
    """Whether there can be one of that kind in the channel now, and nobody
    else has one meanwhile. Whoever asked for it is told why not."""
    this = kind, interaction.channel_id
    if this in _coming:
        await say(interaction, "One is coming already.", ephemeral=True)
        yield False
        return
    _coming.add(this)
    try:
        yield not await _already(interaction, kind)
    finally:
        _coming.discard(this)


async def _already(interaction: discord.Interaction, kind: str) -> bool:
    if lacking := lacks(interaction):
        await say(interaction, f"I may not see this channel, so I couldn't keep a game in it. My role lacks {lacking} here.", ephemeral=True)
        return True
    table = await asyncio.to_thread(tables.there, kind, interaction.guild_id, interaction.channel_id)
    if table is None:
        return False
    await say(interaction, f"There is one here already: {link(table)}. It is over <t:{int(GAMES[kind].over(table))}:R> at the latest, and then "
                           "there can be another.", ephemeral=True)
    return True
