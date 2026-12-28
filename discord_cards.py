"""His cards on Discord (plan 28, F26): a heading with a seal, the body in
parts between thin rules, one small line, and at most one row to press. The
same strings make a plain message, for when Discord refuses the card or it
would be too large.

For answers somebody asked for. What has to ring on a phone stays a plain
message, as Discord notifies of a card with no words in it (its issue 7854);
so do refusals and failures.

What is under a card is for as long as he runs, and is taken away when its time
is up. A button that outlives him (a DynamicItem, as the relay's are) never
goes on one: as the ordinary ones beside it time out, discord.py forgets it
everywhere (its issue 10560). A table's card has those alone (discord_table).

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
from dataclasses import dataclass
from typing import NamedTuple

import discord

import discord_seals
from bot_adapters import fritz_error, split_into_chunks, why_not
from discord_answers import say
from discord_colours import VIOLET
from discord_seals import mark

logger = logging.getLogger(__name__)

# What Discord takes in one message, less a little: 40 parts, 4,000 characters.
MOST_PARTS = 38
MOST_CHARS = 3800
MOST_BYTES = 9000
# How long what is under one can be pressed: Discord lets him change a message
# for fifteen minutes after each press.
LASTS_S = 10 * 60
_NOBODY = discord.AllowedMentions.none()


class Picture(NamedTuple):
    name: str           # of the file, "hand.png"
    data: bytes
    shows: str          # its words, for whoever can't see it
    beside: bool = False            # small, beside the heading, and not across the card


@dataclass(frozen=True)
class Card:
    """`heading` and what is in `parts` are written as Discord's messages are:
    whoever makes one has made safe what others wrote in it."""
    seal: str
    heading: str
    parts: tuple[str, ...] = ()
    foot: str = ""
    picture: Picture | None = None

    def in_words(self) -> str:
        """Its plain twin."""
        said = "\n\n".join([f"**{mark(self.seal)} {self.heading}**", *self.parts])
        return f"{said}\n-# {self.foot}" if self.foot else said

    def file(self) -> discord.File | None:
        """Its picture, made anew each time: one is used up as it is sent."""
        return discord.File(io.BytesIO(self.picture.data), self.picture.name) if self.picture else None

    def box(self) -> discord.ui.Container:
        heading, shown = discord.ui.TextDisplay(f"## {mark(self.seal)} {self.heading}"), self.picture
        at, says = (f"attachment://{shown.name}", shown.shows[:256]) if shown else ("", "")
        if shown and shown.beside:
            heading = discord.ui.Section(heading, accessory=discord.ui.Thumbnail(at, description=says))
        box = discord.ui.Container(heading, accent_colour=VIOLET)
        if shown and not shown.beside:
            box.add_item(discord.ui.MediaGallery(discord.MediaGalleryItem(at, description=says)))
        for i, part in enumerate(self.parts):
            if i:
                box.add_item(discord.ui.Separator())
            box.add_item(discord.ui.TextDisplay(part))
        if self.foot:
            box.add_item(discord.ui.TextDisplay(f"-# {self.foot}"))
        return box


def on_it(seal: str) -> discord.PartialEmoji | str:
    """A seal on a button, or in a menu."""
    return discord_seals.on_button(seal, discord_seals.STOCK[seal].split()[0])


class Press(discord.ui.Button):
    """`act`, with the press, which was answered by then: what it does can wait
    on a full pool for longer than Discord does."""

    def __init__(self, label: str, act, seal: str | None = None, style=discord.ButtonStyle.secondary, **more) -> None:
        super().__init__(label=label, style=style, emoji=on_it(seal) if seal else None, **more)
        self.act = act

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        self.view.up.pressed(interaction)
        await self.act(interaction)


class Choose(discord.ui.Select):
    """The same, with which of `options` was chosen."""

    def __init__(self, asks: str, options: list[discord.SelectOption], act) -> None:
        super().__init__(placeholder=asks, options=options)
        self.act = act

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        self.view.up.pressed(interaction)
        await self.act(interaction, self.values[0])


class _Lapses:
    """What the two kinds of message that he puts up have in common."""
    up: "Up"

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await self.up.may_press(interaction)

    async def on_timeout(self) -> None:
        await self.up.lapse()

    async def on_error(self, interaction: discord.Interaction, error: Exception, item) -> None:
        await self.up.failed(interaction, error)


class _AsCard(_Lapses, discord.ui.LayoutView):
    def __init__(self, up: "Up", items) -> None:
        super().__init__(timeout=LASTS_S if items else None)
        self.up, self.card = up, up.card
        box = up.card.box()
        for row in items:
            box.add_item(discord.ui.ActionRow(*row))
        self.add_item(box)


class _AsWords(_Lapses, discord.ui.View):
    def __init__(self, up: "Up", items) -> None:
        super().__init__(timeout=LASTS_S)
        self.up = up
        for i, row in enumerate(items):
            for item in row:
                item.row = i
                self.add_item(item)


def _as_card(up: "Up", items) -> _AsCard | None:
    """None where Discord would refuse it."""
    try:
        view = _AsCard(up, items)
    except ValueError:              # more parts than discord.py lets one have
        return None
    fits = (view.total_children_count <= MOST_PARTS and view.content_length() <= MOST_CHARS
            and len(json.dumps(view.to_components()).encode()) <= MOST_BYTES)
    return view if fits else None


class Up:
    """A card that is put up, and what is under it to press. `who` may, or
    anybody where that is None."""

    NOT_YOURS = "Only the person whose answer it is can use that."
    # What a failure under it is called, in the log and the counts.
    CALLED = "discord_card"

    def __init__(self, card: Card, who: int | None = None, *, ephemeral: bool = False) -> None:
        self.card, self.who, self.ephemeral = card, who, ephemeral
        self.one_at_a_time = asyncio.Lock()
        self._view: _AsCard | _AsWords | None = None
        self._edit = None           # how the message is changed: from its sending, or from the last press

    def rows(self) -> list[list[discord.ui.Item]]:
        """What is under it now, made anew each time: one row, as a rule."""
        return []

    async def may_press(self, interaction: discord.Interaction) -> bool:
        if self.who is None or interaction.user.id == self.who:
            return True
        await interaction.response.send_message(self.NOT_YOURS, ephemeral=True)
        return False

    async def failed(self, interaction: discord.Interaction, error: Exception) -> None:
        text = fritz_error(self.CALLED, error, note=why_not(error))
        try:
            await say(interaction, text, ephemeral=True)
        except Exception as e:
            logger.warning("could not say what went wrong under a card: %s", type(e).__name__)

    async def put_up(self, interaction: discord.Interaction) -> None:
        """As a card, or in words where that can't be."""
        self._let_go()

        async def as_card():
            view = _as_card(self, self.rows())
            if view is None:
                return False
            return view, await say(interaction, None, view=view, ephemeral=self.ephemeral, file=self.card.file(),
                                   allowed_mentions=_NOBODY)
        try:
            sent = await discord_seals.sent(as_card)
        except discord.HTTPException as e:
            if e.status != 400:
                raise
            logger.warning("Discord refused a card (%s): it goes up in words.", e.code)
            sent = False
        if sent:
            self._has(interaction, *sent)
        else:
            await self._in_words(interaction)

    async def _in_words(self, interaction: discord.Interaction) -> None:
        *first, last = split_into_chunks(self.card.in_words())
        for chunk in first:
            await say(interaction, chunk, ephemeral=self.ephemeral, allowed_mentions=_NOBODY)

        async def as_words():
            rows = self.rows()
            view = _AsWords(self, rows) if rows else None
            return view, await say(interaction, last, ephemeral=self.ephemeral, file=self.card.file(),
                                   allowed_mentions=_NOBODY, **({"view": view} if view else {}))
        self._has(interaction, *await discord_seals.sent(as_words))

    def _has(self, interaction, view, sent) -> None:
        self._view, self._edit = view, sent.edit if sent is not None else interaction.edit_original_response

    def pressed(self, interaction: discord.Interaction) -> None:
        """Its time begins anew with each press, and so does Discord's to change
        it: the one from before is over sooner than the view's."""
        self._edit = interaction.edit_original_response

    async def change(self, interaction: discord.Interaction, card: Card | None = None) -> None:
        """The card as it is after a press that was answered (Press): in its
        place, or in a new message where it went up in words, doesn't fit any
        more or is refused. What was up stays then, without its buttons."""
        self.card = card or self.card
        view = _as_card(self, self.rows()) if isinstance(self._view, _AsCard) else None
        if view is not None:
            try:
                await self._show(view)
            except discord.HTTPException as e:
                # What is there can still be pressed, and then shows this too.
                if e.status != 400:
                    raise
                logger.warning("Discord refused a card as it changed (%s): it goes up anew.", e.code)
                view = None
        if view is None:
            await self.lapse()
            await self.put_up(interaction)
            return
        # Only now: had it been refused, what was there would be dead by it.
        self._let_go()
        self._view = view

    async def _show(self, view: _AsCard) -> None:
        file = self.card.file()
        await self._edit(view=view, allowed_mentions=_NOBODY, attachments=[file] if file else [])

    def _let_go(self) -> None:
        """Of what was under it: it would be taken away once more as its time
        is up."""
        if self._view is not None:
            self._view.stop()

    async def lapse(self) -> None:
        """Nothing under it any more. The card stays: its view can't just be
        taken away, as the words are in it."""
        self._let_go()
        try:
            if isinstance(self._view, _AsCard):
                self.card, now = self._view.card, self.card
                try:
                    await self._show(_AsCard(self, []))
                finally:
                    self.card = now
            elif self._view is not None:
                await self._edit(view=None)
        except Exception as e:
            logger.info("could not take away what is under a card: %s", type(e).__name__)


def in_words(message) -> str:
    """What the cards in `message` say, for him to read (discord_reading):
    nothing for one with none."""
    said: list[str] = []

    def read(components) -> None:
        for one in components:
            if isinstance(one, discord.TextDisplay):
                said.append("\n".join(line.removeprefix("-# ").lstrip("#").strip() if line.startswith(("#", "-# ")) else line
                                      for line in one.content.splitlines()))
            elif isinstance(one, discord.MediaGalleryComponent):
                said.extend(f"[A picture: {item.description}]" for item in one.items if item.description)
            else:
                read(getattr(one, "children", ()))
    read(getattr(message, "components", None) or ())
    return "\n".join(filter(None, said))
