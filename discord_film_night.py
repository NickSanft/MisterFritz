"""Film nights on Discord (plan 29, C5): the evening, and the usher.

The evening. Somebody who may ask for films asks him for one, and he proposes
an event as he does any other (discord_events), with the film's poster on its
picture. When its time comes he puts the film's card up where it was asked
for, if the event still stands. He calls nobody then.

The usher, for friends who have only Discord. His owner says that they show
the film, in which voice channel, and whom to call: the card then says where,
with a button that leads there. Once they share their screen there he says so,
once, and calls those who aren't there yet; when they stop, the card says that
it is over. He joins no channel for it, and plays nothing. For those who have
Plex, he calls them to Plex's own Watch Together, which his owner begins there.

He calls people only where his owner pressed for it, and only those they
chose. film_nights keeps it all, so that an evening outlasts a restart of his.
It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import sqlite3
import time
from collections import defaultdict

import aiohttp
import discord

import discord_cards
import discord_events
import discord_here
import discord_plex
import discord_seals
import film_nights
import fritz_utils
import plex_client
import plex_guests
import relay_format
from bot_adapters import fritz_error, why_not
from discord_answers import say
from discord_seals import dressed
from film_nights import Night, Showing
from observability import METRICS

logger = logging.getLogger(__name__)

_NOBODY = discord.AllowedMentions.none()
# What there is where Discord says no, or isn't to be reached.
_UNDONE = (discord.HTTPException, aiohttp.ClientError, OSError)
# How late a card may still go up: he was off, or the PC asleep.
LATE_S = 60 * 60
# An event can be put off, or called off, on the calendar itself, and Discord
# doesn't tell him: he looks so often, and once more at its time.
_LOOKS_EVERY_S, _AGAIN_S = 60 * 60, 60.0
# A screen that is shared from another window stops for a moment.
PAUSE_S = 2 * 60.0
# How long he waits for one that nobody begins.
WAITS_S = 12 * 60 * 60
# Whom one menu holds, and how long Discord may take to say who is there.
_MOST_CALLED, _LOOKS_S = 25, 3.0

ITS_TIME = "🔔 It is time for the film night: {event}"
NO_CARD = "📚 It is time for **{name}**: {event}\nI can't put its card up: {why}"
NOT_MINE = "I don't find that film in the library any more."

TO_BE_SHOWN = "🔔 {host} shows it in {room}. Press **Join**; once it has begun, **Watch stream** is there."
IS_SHOWN = "🔔 It is on now, in {room}: press **Join**, and there **Watch stream**."
WAS_SHOWN = "It was shown in {room}, and is over."
BEGUN = "🔔 **{name}** has begun in {room}. Press **Join**, and there **Watch stream**."
ENDED = "**{name}** was shown in {room}, and is over."
IN_PLEX = ("🔔 **{name}** is about to begin in Plex. Open Plex: on its **Home**, in the row **Watch Together**, press **Join**.")

YOURS = ("**For you alone**\n"
         "- **I'll show it:** you share your screen in a voice channel, for those who have only Discord. The card then says where. "
         "Once you share it I say so there, and call those you chose who aren't there yet.\n"
         "- **Call them to Plex:** when you have begun it in Plex and asked them there. I call them now, with the way in.")
YOURS_ALREADY = "The card says already that you show it in {room}."
YOURS_NOW = "**For you alone:** the card says that you show it in {room}."
NO_WAYS = "How to show it to the others I can't offer just now: {why}"
NO_ROOM = "Choose the voice channel first."
NO_ONE = "Choose whom to call first."
VERY_WELL = "Very well: the card says that you show it in {room}."
NOT_ON_IT = "I expect it in {room}, though I couldn't have the card say so."
SHARE = " Share the player's window and not your whole screen, so that its sound alone goes out."
WHOM = " Once you share your screen there, I call those you chose who aren't there yet: {many}."
IT_IS_ON = "It is on: I have said so, and called those you chose who aren't in {room} yet."
IT_IS_ON_ALONE = "It is on, and I have said so."
CANT_SEE = "I can't see {room}, and so not when you begin: my role lacks View Channel there. Choose another, or give me that."
CALLED = "I have called them."
CALLED_ALREADY = "I have called them already."
NOT_SHOWN = "Very well: the card says nothing of it any more."
OVER_ALREADY = "That was over already."
I_LACK = "I can't write in this channel by myself: my role lacks {lacks} here."
WOULD_NOT = "Discord wouldn't have it: {why}"
NO_ANSWER = "it gave no answer"
BUSY = "I couldn't look up what I keep of it. Try again in a moment."


def _room(number: int) -> str:
    return f"<#{number}>"


def _way(guild: int, room: int) -> str:
    return f"https://discord.com/channels/{guild}/{room}"


def _links(**ways: str) -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    for label, url in ways.items():
        view.add_item(discord.ui.Button(label=label.replace("_", " "), url=url))
    view.stop()
    return view


def _them(people) -> dict:
    """What calls those, and nobody else."""
    return {"allowed_mentions": discord.AllowedMentions(everyone=False, roles=False, replied_user=False,
                                                        users=[discord.Object(who) for who in people])}


def _to(people, said: str) -> str:
    return "\n".join(filter(None, (" ".join(f"<@{who}>" for who in people), dressed(said))))


def _passing(e: BaseException) -> bool:
    """Whether the same may go well in a minute."""
    return not isinstance(e, discord.HTTPException) or e.status >= 500 or e.status == 429


class Evenings:
    """What is to come and what is on. On Discord's loop."""

    def __init__(self) -> None:
        self._client, self._keeping = None, None
        self._changed: asyncio.Event | None = None
        self._loaded, self._look_again = False, False
        # By server. film_nights has them too, for his next start.
        self._showings: dict[int, Showing] = {}
        self._one_at_a_time: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._stopping: dict[int, asyncio.Task] = {}
        # The film of each, so that its card can be changed while Plex is away.
        self._films: dict[int, tuple] = {}
        self._looked: dict[int, float] = {}
        # Those whose card went up, should fritz.db be busy just then.
        self._up: set[int] = set()
        # The servers fritz.db was too busy for: what it has of them isn't so.
        self._unwritten: set[int] = set()
        # Who was called to Plex's own from which card, since he started.
        self._to_plex: defaultdict[int, set[int]] = defaultdict(set)

    def keep(self, client) -> None:
        """From every login on. Waited for by nothing."""
        self._client = client
        if self._keeping is None or self._keeping.done():
            self._changed = asyncio.Event()
            self._keeping = asyncio.get_running_loop().create_task(self._keep(), name="His film nights")
        else:
            self._look_again = True     # what went on while he was cut off
            self._changed.set()

    async def _keep(self) -> None:
        while True:
            self._changed.clear()
            rest: float | None = _AGAIN_S
            try:
                if not self._loaded:
                    self._showings = {**{one.guild: one for one in await asyncio.to_thread(film_nights.showings)}, **self._showings}
                    self._loaded = self._look_again = True
                if self._look_again:
                    self._look_again = False
                    for guild in list(self._showings):
                        await self._see(guild)
                rest = await self._turn()
            except Exception:
                logger.warning("His film nights couldn't be looked after just now", exc_info=True)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), rest)

    async def _turn(self) -> float | None:
        """What is due. For how long there is nothing then, or None for good."""
        now, wakes = time.time(), []
        for night in await asyncio.to_thread(film_nights.expected):
            wakes.append(await self._see_to(night, now))
        for showing in list(self._showings.values()):
            if not showing.begun:
                if now >= showing.since + WAITS_S:
                    await self.off(showing.guild, showing.card)
                else:
                    wakes.append(showing.since + WAITS_S)
        for guild in list(self._unwritten):
            async with self._one_at_a_time[guild]:
                await self._write(guild)
        if self._unwritten:
            wakes.append(now + _AGAIN_S)
        wakes = [at for at in wakes if at is not None]
        return max(min(wakes) - time.time(), 0.05) if wakes else None

    # ── The evenings to come ────────────────────────────────────────────────

    async def poster(self, film: str) -> bytes | None:
        """For the picture on its event."""
        try:
            return (await asyncio.to_thread(discord_plex.looked_at, film))[2]
        except plex_client.PlexError as e:
            logger.info("a film night goes without its poster: %s", type(e).__name__)
            return None

    async def expect(self, event: discord.ScheduledEvent, channel: int, film: str, asker: int) -> None:
        """He made that event, asked for there."""
        await asyncio.to_thread(film_nights.expect, Night(event.id, event.guild_id, channel, film, int(event.start_time.timestamp()),
                                                          plex_guests.is_owner(fritz_utils.canonical_user_id("discord", asker))))
        if self._changed is not None:
            self._changed.set()

    async def _see_to(self, night: Night, now: float) -> float | None:
        """Put its card up if it is time, or see whether the event still
        stands. When to look again, or None for never."""
        due, looked = night.starts <= now, self._looked.get(night.event, 0.0)
        if not due and now < looked + _LOOKS_EVERY_S:
            return min(night.starts, looked + _LOOKS_EVERY_S)
        if night.event not in self._up and now <= night.starts + LATE_S:
            guild = self._client.get_guild(night.guild)
            if guild is None:           # he has left it, or Discord has trouble with it
                return now + (_AGAIN_S if due else _LOOKS_EVERY_S)
            try:
                event = await discord_events.there(guild, night.event)
                if event and (starts := int(event.start_time.timestamp())) != night.starts:
                    await asyncio.to_thread(film_nights.expect, night := night._replace(starts=starts))
                    due = starts <= now
                if event and not due:
                    self._looked[night.event] = now
                    return min(night.starts, now + _LOOKS_EVERY_S)
                # Not where his owner has ended it since (/plex stop).
                if event and (night.owners or await asyncio.to_thread(plex_guests.place, night.guild) != "off"):
                    await self._put_up(guild, event, night)
                    self._up.add(night.event)
            except _UNDONE as e:
                logger.warning("A film night: Discord gave no answer, or wouldn't have it (%s)", type(e).__name__)
                if _passing(e):
                    return now + _AGAIN_S
        await asyncio.to_thread(film_nights.done, night.event)
        self._looked.pop(night.event, None)
        self._up.discard(night.event)
        return None

    async def _put_up(self, guild: discord.Guild, event: discord.ScheduledEvent, night: Night) -> None:
        channel = guild.get_channel_or_thread(night.channel) or self._client.get_partial_messageable(night.channel, guild_id=guild.id)
        join = _way(guild.id, event.channel_id) if event.channel_id else None
        try:
            if not fritz_utils.PLEX_ENABLED:
                raise plex_client.NotFound(NOT_MINE)
            film = await asyncio.to_thread(discord_plex.looked_at, night.film)
        except plex_client.PlexError as e:
            why = NOT_MINE if isinstance(e, plex_client.NotFound) else str(e)
            await channel.send(dressed(NO_CARD.format(name=relay_format.inert(event.name), event=event.url, why=why)), allowed_mentions=_NOBODY,
                               nonce=night.event, **({"view": _links(Join=join)} if join else {}))
            return
        METRICS.increment("discord_film_night.evening")

        async def send(in_words: bool) -> None:
            how = self._as_message(guild, channel, film, ITS_TIME.format(event=event.url), join, in_words)
            # One whose answer was lost isn't put up twice: Discord knows it by its nonce.
            await channel.send(files=how.pop("attachments"), nonce=night.event, **how)
        for in_words in (False, True):
            try:
                await discord_seals.sent(lambda: send(in_words))
                return
            except discord.HTTPException as e:
                if in_words or e.status != 400:
                    raise
                logger.warning("Discord refused a film's card (%s): it goes up in words.", e.code)

    @staticmethod
    def _as_message(guild: discord.Guild, channel, film: tuple, now: str, join: str | None, in_words: bool) -> dict:
        """The film's card with a word of what is happening, as a message of
        his is changed to it: without its poster where he may put none up."""
        title, server, poster = film
        if not (isinstance(channel, (discord.abc.GuildChannel, discord.Thread)) and discord_here.may(guild.me, channel).attach_files):
            poster = None
        shown = discord_plex.card(title, poster, dressed(now) if now else "")
        file = shown.file()
        return {"view": discord_plex.under(None if in_words else shown, title, server, join), "attachments": [file] if file else [],
                "allowed_mentions": _NOBODY, **({"content": shown.in_words()} if in_words else {})}

    # ── Plex's own ──────────────────────────────────────────────────────────

    def to_plex(self, card: int, people) -> list[int]:
        """Those of them who weren't called to it from that card before; from
        now on they were."""
        new = [who for who in people if who not in self._to_plex[card]]
        self._to_plex[card].update(new)
        return new

    def not_to_plex(self, card: int, people) -> None:
        self._to_plex[card].difference_update(people)

    # ── The usher ───────────────────────────────────────────────────────────

    def shown(self, guild: int, card: int) -> Showing | None:
        """What is to be shown, or is, by that card."""
        showing = self._showings.get(guild)
        return showing if showing and showing.card == card else None

    async def show(self, showing: Showing, film: tuple) -> bool | None:
        """His owner shows it, in place of any other. Whether the card says so,
        or None if it is to be shown by that card already."""
        async with self._one_at_a_time[showing.guild]:
            if self.shown(showing.guild, showing.card):
                return None
            if before := self._showings.get(showing.guild):
                await self._end(before)
            self._films[showing.guild] = film
            self._showings[showing.guild] = showing
            await self._write(showing.guild)
            says = await self._redraw(showing, TO_BE_SHOWN.format(host=f"<@{showing.host}>", room=_room(showing.room)))
        METRICS.increment("discord_film_night.shown")
        if self._changed is not None:
            self._changed.set()
        await self._see(showing.guild)          # they may be sharing it already
        return says

    async def off(self, guild: int, card: int) -> bool:
        """It isn't shown after all, or no more. Whether it was to be."""
        async with self._one_at_a_time[guild]:
            showing = self.shown(guild, card)
            if showing:
                await self._end(showing)
            return showing is not None

    async def voice(self, member: discord.Member, before, after) -> None:
        """Somebody came, went, or shares their screen (on_voice_state_update)."""
        showing = self._showings.get(member.guild.id)
        if showing and member.id == showing.host:
            await self._see(member.guild.id)

    def _on(self, showing: Showing) -> bool:
        """Whether they share their screen where they said."""
        guild = self._client.get_guild(showing.guild)
        room = guild and guild.get_channel(showing.room)
        voice = room.voice_states.get(showing.host) if isinstance(room, discord.VoiceChannel) else None
        return voice is not None and bool(voice.self_stream)

    async def _see(self, guild: int) -> None:
        async with self._one_at_a_time[guild]:
            showing = self._showings.get(guild)
            if showing is None:
                return
            if self._on(showing):
                if stopping := self._stopping.pop(guild, None):
                    stopping.cancel()
                if not showing.begun:
                    await self._begin(showing)
            elif showing.begun and guild not in self._stopping:
                self._stopping[guild] = asyncio.get_running_loop().create_task(self._stops(guild), name="A film that may be over")

    async def _stops(self, guild: int) -> None:
        await asyncio.sleep(PAUSE_S)
        async with self._one_at_a_time[guild]:
            self._stopping.pop(guild, None)
            showing = self._showings.get(guild)
            if showing and showing.begun and not self._on(showing):
                await self._end(showing)

    async def _begin(self, showing: Showing) -> None:
        called = await self._to_call(showing)
        if called is None:
            await self._end(showing)
            return
        room = self._client.get_guild(showing.guild).get_channel(showing.room)
        absent = [who for who in called if who not in room.voice_states]
        showing = self._showings[showing.guild]
        try:
            post = await self._channel(showing).send(
                _to(absent, BEGUN.format(name=showing.name, room=_room(showing.room))), view=_links(Join=_way(showing.guild, showing.room)),
                **_them(absent))
            self._showings[showing.guild] = showing = showing._replace(post=post.id)
            await self._write(showing.guild, film_nights.said, showing.card, post.id)
        except _UNDONE as e:
            logger.warning("Nobody could be called to a film: %s", type(e).__name__)
        await self._redraw(showing, IS_SHOWN.format(room=_room(showing.room)))

    async def _to_call(self, showing: Showing) -> tuple[int, ...] | None:
        """It has begun: whom to call, without those who had themselves
        forgotten since. None if that was whoever shows it."""
        self._showings[showing.guild] = showing._replace(called=(), begun=True)
        called = showing.called
        # What fritz.db never had, nobody can have been forgotten in.
        if showing.guild not in self._unwritten:
            try:
                return await asyncio.to_thread(film_nights.begin, showing.guild, showing.card)
            except sqlite3.Error as e:
                logger.warning("Who is still to be called couldn't be looked up: %s", type(e).__name__)
        await self._write(showing.guild)
        return called

    async def _end(self, showing: Showing) -> None:
        """It is over, or nothing came of it."""
        self._showings.pop(showing.guild, None)
        if (stopping := self._stopping.pop(showing.guild, None)) and stopping is not asyncio.current_task():
            stopping.cancel()
        await self._write(showing.guild)
        where = _room(showing.room)
        await self._redraw(showing, WAS_SHOWN.format(room=where) if showing.begun else "", over=True)
        self._films.pop(showing.guild, None)
        if showing.post:
            try:
                await self._channel(showing).get_partial_message(showing.post).edit(
                    content=ENDED.format(name=showing.name, room=where), view=None, allowed_mentions=_NOBODY)
            except _UNDONE as e:
                logger.info("What he said of a film stays as it was: %s", type(e).__name__)

    async def _write(self, guild: int, how=None, *what) -> None:
        """What stands here, in fritz.db too: all of it, or `how` for a part.
        If that is busy, once more in a minute."""
        try:
            if guild in self._unwritten or how is None:
                showing = self._showings.get(guild)
                how, what = (film_nights.keep, [showing]) if showing else (film_nights.over, [guild])
            else:
                what = [guild, *what]
            await asyncio.to_thread(how, *what)
            self._unwritten.discard(guild)
        except sqlite3.Error as e:
            logger.warning("What is shown couldn't be kept: %s", type(e).__name__)
            if guild not in self._unwritten and self._changed is not None:
                self._changed.set()
            self._unwritten.add(guild)

    def _channel(self, showing: Showing) -> discord.PartialMessageable:
        return self._client.get_partial_messageable(showing.channel, guild_id=showing.guild)

    async def _redraw(self, showing: Showing, now: str, over: bool = False) -> bool:
        """The card, by his own right to change it, with what is happening.
        Whether it says so."""
        guild = self._client.get_guild(showing.guild)
        try:
            if showing.guild not in self._films:
                self._films[showing.guild] = await asyncio.to_thread(discord_plex.looked_at, showing.film)
            join = None if over else _way(showing.guild, showing.room)
            there = guild and guild.get_channel_or_thread(showing.channel)
            card = self._channel(showing).get_partial_message(showing.card)
            await discord_seals.sent(lambda: card.edit(
                **self._as_message(guild, there, self._films[showing.guild], now, join, showing.in_words)))
        except (*_UNDONE, plex_client.PlexError) as e:
            logger.warning("A film's card couldn't say how it stands: %s", type(e).__name__)
            return False
        return True


EVENINGS = Evenings()


# ── What his owner has to press ─────────────────────────────────────────────


async def _here_still(guild: discord.Guild, people: list[int]) -> list[int]:
    """Those of them who are in that server; all, where Discord doesn't say."""
    if not people:
        return []
    try:
        found = await asyncio.wait_for(guild.query_members(user_ids=people, limit=len(people), cache=False), _LOOKS_S)
    except (OSError, asyncio.TimeoutError, RuntimeError, discord.DiscordException) as e:      # RuntimeError: no connection just now
        logger.warning("who is in a server couldn't be asked: %s", type(e).__name__)
        return people
    there = {member.id for member in found if not member.bot}
    return [who for who in people if who in there]


async def ways(press: discord.Interaction, key: str) -> tuple[str, discord.ui.View | None]:
    """What his owner alone is told beneath a card, and has to press
    (discord_plex.for_his_owner)."""
    if showing := EVENINGS.shown(press.guild_id, press.message.id):
        return YOURS_NOW.format(room=_room(showing.room)), _Panel(press, None, showing)
    lacks = _lacks(press)
    if lacks:
        return NO_WAYS.format(why=I_LACK.format(lacks=lacks)), None
    try:
        film = await asyncio.to_thread(discord_plex.looked_at, key)
        listed = await asyncio.to_thread(plex_guests.named, press.guild_id)
    except plex_client.PlexError as e:
        return NO_WAYS.format(why=f"{e} {e.cure}".rstrip()), None
    except sqlite3.Error as e:
        logger.warning("What his owner has to press couldn't be looked up: %s", type(e).__name__)
        return NO_WAYS.format(why=BUSY), None
    named = [int(number) for platform, number in map(fritz_utils.split_user_id, listed) if platform == "discord" and number.isdigit()]
    people = await _here_still(press.guild, [who for who in named if who != press.user.id][:_MOST_CALLED])
    voice = getattr(press.user, "voice", None)
    room = voice.channel.id if voice and isinstance(voice.channel, discord.VoiceChannel) else 0
    return YOURS, _Panel(press, film, Showing(press.guild_id, press.channel_id, press.message.id, not press.message.flags.components_v2,
                                              key, discord_plex.name_of(film[0]), room, press.user.id, tuple(people), 0))


def _lacks(press: discord.Interaction) -> str:
    may = discord_here.may(press.guild.me, press.channel)
    writes = may.send_messages_in_threads if isinstance(press.channel, discord.Thread) else may.send_messages
    return " and ".join(name for name, has in (("View Channel", may.view_channel), ("Send Messages", writes)) if not has)


class _Panel(discord.ui.View):
    """For his owner alone, under the steps for Plex's own. `at` is what it
    comes to: as it was chosen so far, or as it is on already, where `film`
    is None."""

    def __init__(self, press: discord.Interaction, film: tuple | None, at: Showing) -> None:
        super().__init__(timeout=discord_cards.LASTS_S)
        self.press, self.film, self.at, self.said = press, film, at, False
        if film is None:
            self.remove_item(self.shows)
            self.remove_item(self.calls)
            return
        self.remove_item(self.stops)
        kinds = discord.SelectDefaultValueType
        # What is chosen is said again as this is changed: Discord would show
        # what it was at first.
        self.rooms = discord.ui.ChannelSelect(
            placeholder="In which voice channel?", channel_types=[discord.ChannelType.voice], row=0,
            default_values=self._chosen(kinds.channel, *([at.room] if at.room else [])))
        self.people = discord.ui.UserSelect(
            placeholder="Whom shall I call?", min_values=0, max_values=_MOST_CALLED, row=1,
            default_values=self._chosen(kinds.user, *at.called))
        self.rooms.callback, self.people.callback = self._room, self._people
        self.add_item(self.rooms)
        self.add_item(self.people)

    @staticmethod
    def _chosen(kind: discord.SelectDefaultValueType, *which: int) -> list[discord.SelectDefaultValue]:
        return [discord.SelectDefaultValue(id=one, type=kind) for one in which]

    async def _room(self, interaction: discord.Interaction) -> None:
        self.at = self.at._replace(room=self.rooms.values[0].id)
        self.rooms.default_values = self._chosen(discord.SelectDefaultValueType.channel, self.at.room)
        await interaction.response.defer()

    async def _people(self, interaction: discord.Interaction) -> None:
        self.at = self.at._replace(called=tuple(one.id for one in self.people.values if not one.bot and one.id != self.at.host))
        self.people.default_values = self._chosen(discord.SelectDefaultValueType.user, *self.at.called)
        await interaction.response.defer()

    @discord.ui.button(label="I'll show it", style=discord.ButtonStyle.success, row=2)
    async def shows(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        if not self.at.room:
            await say(interaction, NO_ROOM, ephemeral=True)
            return
        room, there = _room(self.at.room), interaction.guild.get_channel(self.at.room)
        # He may not be told who is in a channel that he can't see.
        if there is None or not discord_here.may(interaction.guild.me, there).view_channel:
            await say(interaction, CANT_SEE.format(room=room), ephemeral=True)
            return
        # A second press comes before the first is answered.
        first, self.said = not self.said, True
        await interaction.response.defer()
        if not first:
            return
        self.stop()
        says = await EVENINGS.show(self.at._replace(since=int(time.time())), self.film)
        many, now = len(self.at.called), EVENINGS.shown(self.at.guild, self.at.card)
        if says is None:
            said = YOURS_ALREADY.format(room=room)
        elif now and now.begun:
            said = (IT_IS_ON if many else IT_IS_ON_ALONE).format(room=room)
        else:
            whom = WHOM.format(many="one person" if many == 1 else f"{many} people") if many else ""
            said = (VERY_WELL if says else NOT_ON_IT).format(room=room) + whom + SHARE
        await interaction.edit_original_response(content=said, view=None)

    @discord.ui.button(label="Call them to Plex", row=2)
    async def calls(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        if not self.at.called:
            await say(interaction, NO_ONE, ephemeral=True)
            return
        # Once: a second press comes before the button is seen to be dead.
        if button.disabled:
            await interaction.response.defer()
            return
        # Nor from another of these beneath the same card.
        new = EVENINGS.to_plex(self.at.card, self.at.called)
        if not new:
            await say(interaction, CALLED_ALREADY, ephemeral=True)
            return
        button.disabled = True
        channel = interaction.client.get_partial_messageable(self.at.channel, guild_id=self.at.guild)
        # Pressed again after an answer that was lost, it is the same to Discord.
        nonce = hashlib.sha256(f"{self.at.card} {sorted(new)}".encode()).hexdigest()[:25]
        try:
            await interaction.response.edit_message(view=self)
            await channel.send(_to(new, IN_PLEX.format(name=self.at.name)), **_them(new), nonce=nonce,
                               view=_links(Plex_on_a_phone="https://watch.plex.tv/", Plex_on_a_computer="https://app.plex.tv/desktop/"))
        except _UNDONE as e:
            EVENINGS.not_to_plex(self.at.card, new)
            button.disabled = False
            with contextlib.suppress(*_UNDONE):
                await interaction.edit_original_response(view=self)
            await say(interaction, WOULD_NOT.format(why=getattr(e, "text", "") or NO_ANSWER), ephemeral=True)
            return
        METRICS.increment("discord_film_night.called")
        await say(interaction, CALLED, ephemeral=True)

    @discord.ui.button(label="I don't show it after all", row=2)
    async def stops(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await interaction.response.defer()
        self.stop()
        was = await EVENINGS.off(self.at.guild, self.at.card)
        await interaction.edit_original_response(content=NOT_SHOWN if was else OVER_ALREADY, view=None)

    async def on_timeout(self) -> None:
        with contextlib.suppress(discord.HTTPException):
            await self.press.edit_original_response(view=None)

    async def on_error(self, interaction: discord.Interaction, error: Exception, item) -> None:
        with contextlib.suppress(discord.HTTPException):
            await say(interaction, fritz_error("discord_film_night", error, note=why_not(error)), ephemeral=True)


def install(client) -> None:
    """Before he logs in."""
    discord_plex.for_his_owner, discord_events.films = ways, EVENINGS
    client.add_listener(EVENINGS.voice, "on_voice_state_update")
