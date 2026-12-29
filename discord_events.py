"""The events he puts on a server's calendar, for whoever asks him for one
(plan 23, R34).

He only proposes: a message shows all there is to it, with a button that makes
it, for them alone to press. What is made is what that message shows, so
nothing of it is kept here, and the buttons work once he is started anew. An
event of his can be changed by those alone who may change everybody's, so
whoever asked has buttons for what is left to do with it: to call it off, and
to start one in a voice channel, which Discord doesn't do at its time.

Over it stands his circle with the moon as it is that night (plan 28, F37),
drawn anew when it is made, by the same moment: so it is the picture that was
shown. One that can't be drawn, or put up there, is done without.

A film night (plan 29, C5) is one of a film in his owner's library: its poster
is on the picture, and `films` has its card put up when the time comes.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
from datetime import datetime, timedelta, timezone

import discord

import discord_banner
import discord_here
import discord_pictures
import fritz_utils
import plex_client
import plex_guests
from discord_answers import say
from discord_colours import VIOLET
from discord_seals import dressed
from observability import METRICS
from scheduler import next_time, stamp

logger = logging.getLogger(__name__)

# What Discord takes (resources/guild-scheduled-event in its docs).
NAME_CHARS, ABOUT_CHARS, PLACE_CHARS = 100, 1000, 100
# One in no voice channel has to have a place and an end.
SOMEWHERE = "Here on Discord"
HOURS = 2
# What is sooner is past before they have read it and pressed.
SOONEST = timedelta(minutes=1)
# For a model that goes round in circles.
MOST_A_TURN = 3

# What his tool answers (agent_tools.propose_event).
NOT_PROPOSED = "Nothing was proposed."
PROPOSED = ("PROPOSED, not made: it is before them in this channel, with all there is to it. It starts {starts}. Say only that "
            "it is made once they press the button Make it beneath it, and that they can tell you what to change.")
ALREADY = "FAILED: you have proposed that one already. Say that they are to press the button beneath it."
ENOUGH = f"FAILED: {MOST_A_TURN} are proposed on this turn, and that is as many as I do at once. The others, once they ask again."
NO_NAME = f"FAILED: it has no name. {NOT_PROPOSED}"
TOO_LONG = "FAILED: {what} is {size} characters, and Discord takes {most} at most. " + NOT_PROPOSED + " Shorten it and try again."
NO_TIME = "FAILED: {why}. " + NOT_PROPOSED
TOO_SOON = 'it has to start some minutes from now, as they have to press the button before ("in 10 minutes")'
HE_MAY_NOT = ("FAILED: my role lacks {lacks} for that. " + NOT_PROPOSED + " Whoever runs the server can give it to me.")
THEY_MAY_NOT = ("FAILED: they may not make an event there themselves (they lack {lacks}), so I make none for them. " + NOT_PROPOSED)

# What stands in the message, and what a press is told.
SHALL_I = "📅 Shall I put this among the server's events?"
MADE = "📅 It is among the server's events, for everybody to mark: {url}"
ITS_CARD = "\nWhen its time comes I put the film's card up here."
START_IT = "\nOnce you are gathered there, press *Start it*: one in a voice channel doesn't begin by itself."
BEGUN = "📅 It has begun: {url}"
NEVER_MIND = "*Very well: no event.*"
CALLED_OFF = "*This event was called off.*"
OVER = "*This event is no longer among the server's.*"
NOT_YOURS = "Only whoever asked for that event may say."
NOT_THEIRS = "Only whoever asked for that event, somebody who may manage events here or one of my admins may do that."
SURE = "Shall I call it off? Whoever marked it loses it from their list."
IT_IS_OFF = "It is off the server's calendar."
GONE_ALREADY = "It isn't among the server's events any more."
BEGUN_ALREADY = "It has begun already."
I_LACK = "My role lacks {lacks} for that. Once whoever runs the server has given it to me, do press again."
YOU_LACK = "You may not make an event there yourself (you lack {lacks}), so I make none for you."
PASSED = "The time it was to start at has passed. Do ask me for it anew."
NO_CHANNEL = "The voice channel it was to be in is gone. Do ask me for it anew."
CANT_READ = "What it was to be isn't on this message any more. Do ask me for it anew."
WOULD_NOT = "Discord won't have it: {why}"
NO_ANSWER = "Discord gave me no answer, so I can't say whether that was done. Do look at the server's events before you press again."

COVER = "that-night.png"
FILM_NIGHT = "Film night: {film}"
# How long one is beyond the film itself, to gather and to talk of it.
BESIDE_MIN = 30
# Has the poster of a film, and puts its card up at the time of its event:
# discord_film_night's, once it is there.
films = None
_BAD_FORM = 50035               # what Discord calls a request with something in it that it won't take
_WHEN, _WHERE = "When", "Where"
_IN = re.compile(r"in (\d{1,9}) ?(minute|min|hour|hr|h|day)s?")
_UNITS = {"minute": "minutes", "min": "minutes", "hour": "hours", "hr": "hours", "h": "hours", "day": "days"}
# The proposals that were made into events, or are being: a second press comes
# before the button is gone.
_made: set[int] = set()


def _moment(start: str) -> datetime:
    """When `start` is. Raises ValueError, or OverflowError."""
    wait = _IN.fullmatch(" ".join(start.lower().split()))
    if wait is None:
        return next_time(start)
    return datetime.now(timezone.utc).replace(second=0, microsecond=0) + timedelta(**{_UNITS[wait[2]]: int(wait[1])})


async def _cover(starts: datetime, film: str = "") -> bytes | None:
    """What an event of that night has over it, unless it can't be drawn."""
    try:
        if poster := await films.poster(film) if film and films else None:
            try:
                return await asyncio.to_thread(lambda: discord_pictures.film_cover(discord_banner.tonight(starts), poster))
            except (OSError, ValueError) as e:
                logger.warning("A film night does without its poster: %s", type(e).__name__)
        return await asyncio.to_thread(lambda: discord_pictures.cover(discord_banner.tonight(starts)))
    except Exception as e:
        logger.warning("An event does without its cover: %s", type(e).__name__)
        return None


def _marked(text: str) -> str:
    """`text` as it is sent for all of it to be seen: in a message a mark
    can hide an address, or a word, that the calendar then has."""
    return re.sub(r"[\\*_~|`\[<>#]|:(?=//)", r"\\\g<0>", text)


def unmarked(shown: str) -> str:
    return re.sub(r"\\(.)", r"\1", shown)


def is_one(shown: discord.Embed) -> bool:
    """Whether it is an event he proposed, whose text is _marked."""
    names = [field.name for field in shown.fields]
    return names[:1] == [_WHEN] and names[-1:] == [_WHERE]


def _plain(name: str) -> str:
    """A channel's name without what is only for the eye."""
    return " ".join(re.findall(r"\w+", name.casefold()))


def _bare(name: str) -> str:
    """Nor what is only for the ear: "in the Bridge voice channel"."""
    return re.sub(r"^(in )?(the )?|( voice)?( channel)?$", "", _plain(name))


def _lacks(who, channel: discord.VoiceChannel | None) -> str:
    """What `who` hasn't of what Discord wants of whoever makes an event, in
    that channel or in none, by its settings' names."""
    if channel is None:
        needs = {"Create Events": isinstance(who, discord.Member) and who.guild_permissions.create_events}
    else:
        may = discord_here.may(who, channel)
        if not may.view_channel:
            return "View Channel"       # without which there is no more to be told of it
        needs = {"Create Events": may.create_events, "Connect": may.connect}
    return " and ".join(name for name, has in needs.items() if not has)


class Here(discord_here.Here):
    """What a turn may do about events of the server that `asked` was written
    in (ask_stuff's `events`)."""

    def __init__(self, asked, loop) -> None:
        super().__init__(asked, loop)
        self._proposed: set[tuple[str, datetime]] = set()

    def film_night(self, title: plex_client.Title, start: str, where: str) -> str:
        """An evening with that film: until some time after it ends. The words
        are his, and Plex's no further than its name."""
        hours = (((title.minutes + BESIDE_MIN + 29) // 30) / 2) if title.minutes and title.kind in ("film", "episode") else None
        name = " ".join(FILM_NIGHT.format(film=plex_guests.called(title)).split())
        return self.propose(name if len(name) <= NAME_CHARS else name[:NAME_CHARS - 1] + "…", start, where, hours,
                            " · ".join(plex_guests.facts(title)), film=title.key)

    def propose(self, name: str, start: str, where: str, hours: float | None, about: str, film: str = "") -> str:
        name, where, about = " ".join(name.split()), " ".join(where.split()), about.strip()
        if not name:
            return NO_NAME
        for what, text, most in (("its name", name, NAME_CHARS), ("where it is", where, PLACE_CHARS), ("what it is about", about, ABOUT_CHARS)):
            if len(text) > most:
                return TOO_LONG.format(what=what, size=len(text), most=most)
        try:
            starts = _moment(start)
            if starts - datetime.now(timezone.utc) < SOONEST:
                raise ValueError(TOO_SOON)
            if hours is not None and hours <= 0:
                raise ValueError("it has to last for some time")
            ends = None if hours is None else starts + timedelta(hours=hours)
        except OverflowError:
            return NO_TIME.format(why="that is too far off")
        except ValueError as e:
            return NO_TIME.format(why=e)
        this = (name.casefold(), starts)
        if this in self._proposed:
            return ALREADY
        if len(self._proposed) >= MOST_A_TURN:
            return ENOUGH
        self._proposed.add(this)
        said = self._wait_for(self._propose(name, starts, ends, where, about, film))
        if said.startswith("FAILED:") and said != discord_here.NO_WORD:
            self._proposed.discard(this)
        return said

    async def _propose(self, name: str, starts: datetime, ends: datetime | None, where: str, about: str, film: str) -> str:
        me, asker = self._asked.guild.me, self._asked.author
        channel, may = self._voice_channel(where), discord_here.may(me, self._channel)
        lacks = " and ".join(filter(None, [_lacks(me, channel), "" if may.embed_links else "Embed Links"]))
        if lacks:
            return HE_MAY_NOT.format(lacks=lacks)
        lacks = _lacks(asker, channel)
        if lacks:
            return THEY_MAY_NOT.format(lacks=lacks)     # he is no way round what the server lets them do
        if channel is None and ends is None:
            ends = starts + timedelta(hours=HOURS)
        shows = discord.Embed(title=_marked(name), description=_marked(about) or None, colour=VIOLET)
        shows.add_field(name=_WHEN, value=stamp(starts), inline=False)
        if ends:
            shows.add_field(name="Until", value=discord.utils.format_dt(ends, "F"), inline=False)
        shows.add_field(name=_WHERE, value=channel.mention if channel else _marked(where or SOMEWHERE), inline=False)
        in_reply = {"reference": self._asked.to_reference(fail_if_not_exists=False)} if may.read_message_history else {}
        cover = await _cover(starts, film) if may.attach_files else None
        if cover:
            shows.set_image(url=f"attachment://{COVER}")
            in_reply["file"] = discord.File(io.BytesIO(cover), COVER)
        await self._channel.send(dressed(SHALL_I), embed=shows, view=_under(
            MakeButton(asker.id, int(starts.timestamp()), int(ends.timestamp()) if ends else 0, channel.id if channel else 0, film),
            NeverMindButton(asker.id)), **in_reply)
        return PROPOSED.format(starts=stamp(starts))

    def _voice_channel(self, where: str) -> discord.VoiceChannel | None:
        """The voice channel that `where` names, of those they may see; the
        one whose chat they write in, where it names nothing."""
        if not where:
            return self._channel if isinstance(self._channel, discord.VoiceChannel) else None
        theirs = [channel for channel in self._asked.guild.voice_channels
                  if discord_here.may(self._asked.author, channel).view_channel]
        for channel in theirs:
            if channel.mention == where:
                return channel
        # As it is called before what it may be short for.
        for its, named in ((_plain, _plain), (_plain, _bare), (_bare, _bare)):
            for channel in theirs:
                if its(channel.name) == named(where) != "":
                    return channel
        return None


# ── the buttons ────────────────────────────────────────────────────────────

class _Button:
    """What they have in common. They are DynamicItems, as the relay's
    are and by the same rules (relay_router): each says in its id all it needs
    to know, and works on a message from before he was started anew."""

    async def callback(self, interaction: discord.Interaction) -> None:
        try:
            await self._pressed(interaction)
        except Exception as e:
            logger.warning("A press of an event's button wasn't answered: %s", type(e).__name__)


def _under(*buttons) -> discord.ui.View:
    # Stopped before it is sent, as the relay's (relay_router.relay_view says why).
    view = discord.ui.View(timeout=None)
    for button in buttons:
        view.add_item(button)
    view.stop()
    return view


class MakeButton(_Button, discord.ui.DynamicItem[discord.ui.Button],
                 template=r"fritz:event:make:(?P<asker>\d{1,20}):(?P<starts>\d{1,12}):(?P<ends>\d{1,12}):(?P<channel>\d{1,20})(?::(?P<film>\d{1,12}))?"):
    """[Make it], beneath an event he proposed."""

    def __init__(self, asker: int, starts: int, ends: int, channel: int, film: str = "") -> None:
        self.asker, self.starts, self.ends, self.channel, self.film = asker, starts, ends, channel, film     # 0 for no end, or no channel
        super().__init__(discord.ui.Button(label="Make it", style=discord.ButtonStyle.success, custom_id=":".join(
            ["fritz:event:make", *map(str, (asker, starts, ends, channel)), *([film] if film else [])])))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(*(int(match[name]) for name in ("asker", "starts", "ends", "channel")), match["film"] or "")

    async def _pressed(self, interaction) -> None:
        if interaction.user.id != self.asker:
            await say(interaction, NOT_YOURS, ephemeral=True)
            return
        await interaction.response.defer()
        proposal = interaction.message.id
        if proposal in _made:
            return
        _made.add(proposal)
        event = await self._make(interaction)
        if isinstance(event, str):
            _made.discard(proposal)
            await say(interaction, event, ephemeral=True)
            return
        METRICS.increment("discord_events")
        made = dressed(MADE.format(url=event.url)) + (START_IT if self.channel else "") + (ITS_CARD if await self._expected(event, interaction) else "")
        under = _under(*([StartButton(self.asker, event.id)] if self.channel else []), CallOffButton(self.asker, event.id))
        try:
            await interaction.edit_original_response(content=made, view=under)
        except Exception as e:
            logger.info("An event was made, and its message couldn't say so: %s", type(e).__name__)
            await say(interaction, made, ephemeral=True, view=under)

    async def _expected(self, event: discord.ScheduledEvent, interaction) -> bool:
        """Whether its film's card goes up in time."""
        if not (self.film and films):
            return False
        try:
            await films.expect(event, interaction.channel_id, self.film, self.asker)
        except Exception as e:
            logger.warning("A film night was made, and its card won't go up: %s", type(e).__name__)
            return False
        return True

    async def _make(self, interaction) -> discord.ScheduledEvent | str:
        """The event, or why there is none."""
        guild, shown = interaction.guild, next(iter(interaction.message.embeds), None)
        place = next((field.value for field in shown.fields if field.name == _WHERE), None) if shown else None
        if not (shown and shown.title and place):
            return CANT_READ            # a moderator can take away what is shown on a message
        starts = datetime.fromtimestamp(self.starts, timezone.utc)
        if starts <= datetime.now(timezone.utc):
            return PASSED
        channel = guild.get_channel(self.channel) if self.channel else None
        if self.channel and channel is None:
            return NO_CHANNEL
        for who, so in ((guild.me, I_LACK), (interaction.user, YOU_LACK)):
            lacks = _lacks(who, channel)
            if lacks:
                return so.format(lacks=lacks)
        # All named: the library leaves out the kind of one with only a place.
        what = {"name": unmarked(shown.title), "start_time": starts, "privacy_level": discord.PrivacyLevel.guild_only,
                "reason": f"Asked for by {interaction.user} ({interaction.user.id})"}
        if shown.description:
            what["description"] = unmarked(shown.description)
        if self.ends:
            what["end_time"] = datetime.fromtimestamp(self.ends, timezone.utc)
        if channel is None:
            what |= {"entity_type": discord.EntityType.external, "location": unmarked(place)}
        else:
            what |= {"entity_type": discord.EntityType.voice, "channel": channel}
        # One that they were shown.
        cover = await _cover(starts, self.film) if shown.image else None
        try:
            try:
                return await guild.create_scheduled_event(**what, **({"image": cover} if cover else {}))
            except discord.HTTPException as e:
                # Refused, so none was made; and the picture may be why.
                if not cover or e.code != _BAD_FORM:
                    raise
                logger.warning("Discord wouldn't have an event with its cover: once more, without.")
                return await guild.create_scheduled_event(**what)
        except Exception as e:
            return _why_not(e)


class NeverMindButton(_Button, discord.ui.DynamicItem[discord.ui.Button], template=r"fritz:event:never:(?P<asker>\d{1,20})"):
    """[Never mind], beside it."""

    def __init__(self, asker: int) -> None:
        self.asker = asker
        super().__init__(discord.ui.Button(label="Never mind", custom_id=f"fritz:event:never:{asker}"))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(int(match["asker"]))

    async def _pressed(self, interaction) -> None:
        if interaction.user.id != self.asker:
            await say(interaction, NOT_YOURS, ephemeral=True)
        elif interaction.message.id in _made:
            await interaction.response.defer()
        else:
            await interaction.response.edit_message(content=NEVER_MIND, embed=None, view=None, attachments=[])


class _OnOneMade(_Button):
    """Those beneath an event that was made."""

    def __init__(self, asker: int, event: int) -> None:
        self.asker, self.event = asker, event
        super().__init__(discord.ui.Button(label=self.LABEL, style=self.STYLE, custom_id=f"fritz:event:{self.KIND}:{asker}:{event}"))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(int(match["asker"]), int(match["event"]))

    async def _pressed(self, interaction) -> None:
        who = interaction.user
        if (who.id == self.asker or who.guild_permissions.manage_events
                or fritz_utils.is_admin(fritz_utils.canonical_user_id("discord", who.id), display_name=who.name)):
            await self._do(interaction)
        else:
            await say(interaction, NOT_THEIRS, ephemeral=True)


class StartButton(_OnOneMade, discord.ui.DynamicItem[discord.ui.Button],
                  template=r"fritz:event:start:(?P<asker>\d{1,20}):(?P<event>\d{1,20})"):
    """[Start it], beneath one in a voice channel."""

    KIND, LABEL, STYLE = "start", "Start it", discord.ButtonStyle.success

    async def _do(self, interaction) -> None:
        await interaction.response.defer()
        said = BEGUN_ALREADY
        try:
            event = await there(interaction.guild, self.event)
            if event and event.status is discord.EventStatus.scheduled:
                try:
                    event, said = await event.start(reason=f"Started by {interaction.user} ({interaction.user.id})"), None
                except discord.HTTPException:
                    # Somebody else's press was first; or this one, whose
                    # answer was lost: the library then asks once more.
                    event = await there(interaction.guild, self.event)
                    if event and event.status is discord.EventStatus.scheduled:
                        raise
        except Exception as e:
            await say(interaction, _why_not(e), ephemeral=True)
            return
        if event is None:
            await interaction.edit_original_response(content=OVER, view=None)
            said = GONE_ALREADY
        else:
            await interaction.edit_original_response(content=dressed(BEGUN.format(url=event.url)),
                                                          view=_under(CallOffButton(self.asker, self.event)))
        if said:
            await say(interaction, said, ephemeral=True)


class CallOffButton(_OnOneMade, discord.ui.DynamicItem[discord.ui.Button],
                    template=r"fritz:event:off:(?P<asker>\d{1,20}):(?P<event>\d{1,20})"):
    """[Call it off]."""

    KIND, LABEL, STYLE = "off", "Call it off", discord.ButtonStyle.secondary

    async def _do(self, interaction) -> None:
        await interaction.response.defer()
        await say(interaction, SURE, ephemeral=True, view=_Sure(self.event, interaction))


class _Sure(discord.ui.View):
    """Whether they mean it, for whoever pressed alone: the marks people gave
    the event don't come back. `press` is theirs of [Call it off], by which
    Discord has the message it is on edited for fifteen minutes, one that they
    alone see as well."""

    def __init__(self, event: int, press: discord.Interaction) -> None:
        super().__init__(timeout=600.0)
        self.event, self.press = event, press

    @discord.ui.button(label="Yes, call it off", style=discord.ButtonStyle.danger)
    async def yes(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await interaction.response.defer()
        now, said = OVER, GONE_ALREADY      # as well of one that took place
        try:
            event = await there(interaction.guild, self.event)
            if event:
                await event.delete(reason=f"Called off by {interaction.user} ({interaction.user.id})")
                now, said = CALLED_OFF, IT_IS_OFF
        except discord.NotFound:
            pass
        except Exception as e:
            await say(interaction, _why_not(e), ephemeral=True)
            return
        self.stop()
        try:
            await self.press.edit_original_response(content=now, view=None)
        except Exception as e:
            logger.info("An event is off, and its message couldn't say so: %s", type(e).__name__)
        await interaction.edit_original_response(content=said, view=None)


async def there(guild: discord.Guild, number: int) -> discord.ScheduledEvent | None:
    """The event, unless it is over or was taken away."""
    try:
        event = await guild.fetch_scheduled_event(number, with_counts=False)
    except discord.NotFound:
        return None
    return event if event.status in (discord.EventStatus.scheduled, discord.EventStatus.active) else None


def _why_not(e: Exception) -> str:
    """What whoever pressed is told of it."""
    if isinstance(e, discord.HTTPException) and e.status < 500:
        logger.warning("Discord wouldn't have it, about an event: %s %s", e.status, e.code)
        return WOULD_NOT.format(why=e.text or e.status)
    logger.warning("There was no word of an event: %s", type(e).__name__)
    return NO_ANSWER


def install(client) -> None:
    """Before he logs in: a button pressed before then finds nobody."""
    client.add_dynamic_items(MakeButton, NeverMindButton, StartButton, CallOffButton)
