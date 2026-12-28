"""The post he keeps in a server, where one of those who manage it asks for it
with /almanac here (plan 28, F34): the week ahead, on Mondays, or tonight in
Tyria, or both, daily. It is the one thing he says there that nobody asked for
just then.

There is ever only one, in one channel: each takes the last one's place, and
rings nowhere. Each has a button that ends it. After eight weeks it asks
whether it is to go on, and a week later it lapses unless somebody said so.

It is a table (discord_table), whose time is up when the next is due: so it
comes though he was started anew, and once, however long he was away. No model
has a word in it. It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timedelta, timezone

import discord

import almanac
import discord_banner
import discord_pictures
import discord_table
import fritz_utils
import relay_format
import tables
import tyria_board
from discord_answers import linked, say
from discord_cards import Card, Picture
from discord_table import Game, alone, layout, mentions, message_of, show, whose
from tables import Table

logger = logging.getLogger(__name__)

WEEK, TYRIA, BOTH = "week", "tyria", "both"
# After 00:00 UTC, as ArenaNet's lists of a day lag its beginning by some
# minutes (gw2_tools.DAILIES_SETTLE_S).
_AT = timedelta(minutes=12)
# And for so long after that he looks again, if they weren't to be had.
_WAITS = timedelta(minutes=15)
ASKS_AFTER = timedelta(weeks=8)
# A week, but for a little: what is due after it is the one a week later.
_ANSWERS_IN = timedelta(days=6, hours=23)
# For how long he goes on trying where he may not post any more.
_SHUT_OUT = timedelta(weeks=4)
_EVENTS, _NAME_CHARS, _NAMES = 6, 60, 25

NOT_THEIRS = "Only somebody who manages this server may do that."
NONE = "I keep no post in this server. `/almanac here` begins one."
STOPPED = "There will be no more of them. The last one stays where it is, unless you delete it."
SHALL_I = "I have kept this up for eight weeks. Shall I go on? Anybody here may say so, and if nobody does, it ends {when}."
I_LACK = "I can't post here: my role lacks {lacks} in this channel."


def _now() -> datetime:
    return datetime.fromtimestamp(time.time(), timezone.utc)


def next_time(what: str, now: datetime) -> datetime:
    """The next Monday's, or the next day's."""
    day = tyria_board.day_of(now) + _AT
    if what == WEEK:
        day += timedelta(days=-day.weekday() % 7)
    return day if day > now else day + timedelta(days=7 if what == WEEK else 1)


# --- What it says ---------------------------------------------------------------


def _full_after(now: datetime) -> datetime:
    at = almanac.full_moon(now)
    while at <= now:
        at = almanac.full_moon(at + timedelta(days=29.5))
    return at


def _sky(now: datetime) -> str:
    """Tonight's moon, and what the week has of the year's few days."""
    lines = [f"The moon tonight: {discord_banner.MOONS[discord_banner.tonight(now)]}. The next full moon is "
             f"<t:{int(_full_after(now).timestamp())}:D>."]
    lines += [f"The {name} is <t:{int(at.timestamp())}:F>." for year in (now.year, now.year + 1) for name, at in almanac.seasons(year)
              if now <= at < now + timedelta(days=7)]
    return "\n".join(lines)


async def _events(guild: discord.Guild, now: datetime) -> str:
    """What the server's own calendar has in seven days, asked for just now: he
    gets no word when it changes. What is in a channel that not everybody there
    may see is left out."""
    try:
        its = await guild.fetch_scheduled_events(with_counts=False)
    except discord.HTTPException as e:
        logger.info("A server's events couldn't be read: %s", type(e).__name__)
        return "What is on the server's calendar I couldn't read just now."
    soon = sorted((one for one in its if one.status in (discord.EventStatus.scheduled, discord.EventStatus.active)
                   and one.start_time < now + timedelta(days=7) and _for_all(guild, one)), key=lambda one: one.start_time)
    if not soon:
        return "Nothing is on the server's calendar for the next seven days."
    lines = [f"<t:{int(one.start_time.timestamp())}:F> [{_named(one.name)}]({one.url})" for one in soon[:_EVENTS]]
    return "\n".join([*lines, *([f"and {len(soon) - _EVENTS} more"] if len(soon) > _EVENTS else [])])


def _for_all(guild: discord.Guild, event: discord.ScheduledEvent) -> bool:
    if event.entity_type is discord.EntityType.external:
        return True
    channel = guild.get_channel(event.channel_id) if event.channel_id else None
    return channel is not None and channel.permissions_for(guild.default_role).view_channel


def _named(name: str) -> str:
    short = name if len(name) <= _NAME_CHARS else name[:_NAME_CHARS - 1] + "…"
    return relay_format.inert(short).replace("]", "\\]").replace("://", ":\u200b//")


async def _written(guild: discord.Guild, what: str, now: datetime) -> dict:
    """All of one but who is in tonight: what is kept of it, so that it can be
    shown again as it was."""
    parts = []
    if what in (WEEK, BOTH):
        parts += [_sky(now), await _events(guild, now)]
    if what in (TYRIA, BOTH):
        day = tyria_board.day_of(now)
        parts += [await asyncio.to_thread(tyria_board.dailies), tyria_board.bosses(day)]
    return {"what": what, "parts": parts, "eighth": discord_banner.tonight(now)}


def offered() -> list[tuple[str, str]]:
    """What /almanac here can be asked for."""
    week = [("The week ahead, on Mondays: the moon, and the server's events", WEEK)]
    return week + ([("Tonight in Tyria, daily: fractals, bounties, world bosses", TYRIA), ("Both, daily", BOTH)]
                   if fritz_utils.GW2_ENABLED else [])


def _lacks(may: discord.Permissions, channel) -> str:
    send = ("send_messages_in_threads", "Send Messages in Threads") if isinstance(channel, discord.Thread) else ("send_messages", "Send Messages")
    return " and ".join(name for right, name in (("view_channel", "View Channel"), send) if not getattr(may, right))


# --- The post -------------------------------------------------------------------


class Almanac(Game):
    KIND, LASTS = "almanac", True
    _HEADINGS = {WEEK: "The week ahead", TYRIA: "Tonight in Tyria", BOTH: "The almanac"}

    def theirs(self, interaction: discord.Interaction, table: Table) -> bool:
        user = interaction.user
        return (whose(user) == table.by or interaction.permissions.manage_guild
                or fritz_utils.is_admin(whose(user), display_name=user.name))

    def card(self, table: Table) -> Card:
        state, picture = table.state, None
        parts = list(state["parts"])
        if state["what"] != WEEK:
            come = list(table.of("in"))
            parts.append(f"**In tonight:** {mentions(come, _NAMES)}" if come else "Who is in tonight? Nobody has said yet.")
        if "lapses" in state:
            parts.append(SHALL_I.format(when=f"<t:{int(state['lapses'])}:R>"))
        if state["what"] != TYRIA:
            try:
                picture = Picture("tonight.png", discord_pictures.cover(state["eighth"]), f"His circle, and in it {discord_banner.MOONS[state['eighth']]}")
            except OSError as e:
                logger.warning("The almanac goes without its picture: %s", type(e).__name__)
        foot = "This was the last" if state.get("over") else f"The next takes its place <t:{int(table.ends)}:R>"
        return Card("diary", self._HEADINGS[state["what"]], tuple(parts), foot, picture)

    def rows(self, table: Table) -> list[list[discord_table.Press]]:
        row = [self.button(table, "go", "Go on", style=discord.ButtonStyle.success)] if "lapses" in table.state else []
        row += [self.button(table, "in", "Count me in", style=discord.ButtonStyle.primary)] if table.state["what"] != WEEK else []
        return [[*row, self.button(table, "stop", "Stop")]]

    async def here(self, interaction: discord.Interaction, what: str) -> None:
        """/almanac here."""
        channel = interaction.channel
        if not interaction.permissions.manage_guild:
            await say(interaction, NOT_THEIRS, ephemeral=True)
            return
        if lacking := _lacks(interaction.app_permissions, channel):
            await say(interaction, I_LACK.format(lacks=lacking), ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        guild, now = interaction.guild, _now()
        async with alone((self.KIND, guild.id)):
            old = await asyncio.to_thread(tables.there, self.KIND, guild.id)
            state = {**await _written(guild, what, now), "since": now.timestamp()}
            table = await asyncio.to_thread(tables.lay, self.KIND, guild.id, channel.id, whose(interaction.user), state,
                                            next_time(what, now).timestamp())
            try:
                table = await self._post(table)
            except discord.Forbidden:
                await asyncio.to_thread(tables.clear, table.id)
                await say(interaction, I_LACK.format(lacks="Send Messages"), ephemeral=True)
                return
            except BaseException:
                await asyncio.to_thread(tables.clear, table.id)
                raise
            if old is not None:
                async with alone(old.id):
                    # As it is by now: it may have come round meanwhile.
                    if old := await asyncio.to_thread(tables.look, old.id):
                        await asyncio.to_thread(tables.clear, old.id)
                        await self._take_down(old)
        discord_table.CLOCK.moved()
        await say(interaction, linked(f"It is up. The next takes its place <t:{int(table.ends)}:F>, without a sound. "
                                      "*Stop* beneath it ends it, as `/almanac stop` does."), ephemeral=True)

    async def stop(self, interaction: discord.Interaction) -> None:
        """/almanac stop."""
        if not interaction.permissions.manage_guild:
            await say(interaction, NOT_THEIRS, ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        table = await asyncio.to_thread(tables.there, self.KIND, interaction.guild_id)
        if table is None:
            await say(interaction, linked(NONE), ephemeral=True)
            return
        await self._end(table.id)
        await say(interaction, STOPPED, ephemeral=True)

    async def pressed(self, interaction, table, act, which) -> None:
        if act == "stop" and not self.theirs(interaction, table):
            await say(interaction, NOT_THEIRS, ephemeral=True)
            return
        await interaction.response.defer()
        if act == "stop":
            await self._end(table.id, interaction)
            await say(interaction, STOPPED, ephemeral=True)
            return
        async with alone(table.id):
            if (table := await asyncio.to_thread(tables.look, table.id)) is None:
                return
            if act == "go":
                state = {name: kept for name, kept in table.state.items() if name != "lapses"}
                table = await asyncio.to_thread(tables.change, table.id, state={**state, "since": time.time()})
            elif whose(interaction.user) in table.seats:
                table = await asyncio.to_thread(tables.rise, table.id, whose(interaction.user))
            else:
                table = await asyncio.to_thread(tables.sit, table.id, whose(interaction.user), **{"in": True})
            await show(table, press=interaction)

    async def _end(self, number: int, press: discord.Interaction | None = None) -> None:
        """No more of it. What is up stays, with nothing beneath it."""
        async with alone(number):
            if (table := await asyncio.to_thread(tables.look, number)) is None:
                return
            await self._last(table, press)

    async def _last(self, table: Table, press: discord.Interaction | None = None) -> None:
        await asyncio.to_thread(tables.clear, table.id)
        state = {name: kept for name, kept in table.state.items() if name != "lapses"}
        try:
            await show(table._replace(state={**state, "over": True}), rows=[], press=press)
        except discord_table.UNDONE as e:
            logger.info("An almanac has ended, and its post couldn't say so: %s", type(e).__name__)

    async def _post(self, table: Table) -> Table:
        """It goes up, and that is written down. A thread that was put away
        comes back with it."""
        card = discord_table.as_may_be(self.card(table), table)
        file, channel = card.file(), discord_table.CLOCK.client.get_partial_messageable(table.channel, guild_id=table.guild)
        sent = await channel.send(view=layout(card, self.rows(table)), silent=True, allowed_mentions=discord_table.NOBODY,
                                  **({"file": file} if file else {}))
        return await asyncio.to_thread(tables.change, table.id, message=sent.id, state=table.state, ends=table.ends, emptied=True) or table

    async def _take_down(self, table: Table) -> list[int]:
        """That one, and any before it that couldn't be: those that are still
        there, for the next time."""
        left = []
        for message in [*table.state.get("left", []), table.message]:
            try:
                await message_of(table._replace(message=message)).delete()
            except (discord.NotFound, discord.Forbidden) as e:
                logger.info("The last almanac couldn't be taken down: %s", type(e).__name__)
            except discord_table.UNDONE as e:
                logger.info("The last almanac couldn't be taken down yet: %s", type(e).__name__)
                left.append(message)
        return left

    async def time_is_up(self, table: Table) -> None:
        now, what = _now(), table.state["what"]
        guild, since = discord_table.CLOCK.client.get_guild(table.guild), table.state["since"]
        if guild is not None and guild.unavailable:
            raise ConnectionError("Discord has that server away just now")
        if what != WEEK and not fritz_utils.GW2_ENABLED:
            what = WEEK if what == BOTH else None
        shut = table.state.get("shut", now.timestamp())
        if (guild is None or what is None or now.timestamp() >= table.state.get("lapses", math.inf)
                or now.timestamp() - shut >= _SHUT_OUT.total_seconds()):
            logger.info("An almanac ends: he isn't there any more, it has nothing to say, or nobody said it was to go on")
            await self._last(table)
            return
        state = await _written(guild, what, now)
        if tyria_board.NOT_LISTED in state["parts"] and now < tyria_board.day_of(now) + _AT + _WAITS:
            raise ConnectionError("ArenaNet hasn't listed the day yet")
        state["since"], ends = since, next_time(what, now).timestamp()
        if "lapses" in table.state:
            state["lapses"] = table.state["lapses"]
        elif now.timestamp() - since >= ASKS_AFTER.total_seconds():
            state["lapses"] = next_time(what, now + _ANSWERS_IN).timestamp()
        try:
            new = await self._post(table._replace(state=state, ends=ends, seats={}))
        except discord.Forbidden:
            # Perhaps only for tonight. He tries once more when the next is due.
            logger.info("An almanac couldn't be posted: he may not write there")
            await asyncio.to_thread(tables.change, table.id, state={**table.state, "shut": shut}, ends=ends)
            return
        if left := await self._take_down(table):
            await asyncio.to_thread(tables.change, table.id, state={**new.state, "left": left[-5:]})


ALMANAC = Almanac()
