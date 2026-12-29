"""
Persistent scheduled task manager.

Schedules are stored in SQLite so they survive restarts. When the bot starts,
all persisted schedules are re-registered with APScheduler.

Supported schedule expressions:
  Interval:  '30m', '2h', '1d'
  Cron:      '0 9 * * *'  (minute hour day month day_of_week)

A cron's days of the week are kept by name ('mon-fri'), read as every cron
does: 0 and 7 are Sunday. APScheduler counts from Monday, so a typed '1-5'
ran from Tuesday to Saturday; one made before this still runs on the days it
always has.

A cron's hours are in the zone the schedule was made in (plan 14 PR 14,
plan 13 Q1): SCHEDULE_TIMEZONE at the time, kept in its row, so a reminder
keeps meaning 9am there across a daylight-saving change or a move of the
host. One made before the column existed has none, and keeps the host's
zone, as it always had; one whose zone this host can't load keeps the
host's too, and says so. On the nights the clocks change, APScheduler fires
a cron in the hour they go back twice, and one in the hour they skip an hour
late.

Where a reminder goes (plan 14 PR 14): through each DeliverySink that can
take it, the Discord channel first (today's path, so nothing changes with no
desk connected), then every desktop app connected as the schedule's owner
(companion_api, a `reminder` frame), including one that connected while the
turn ran. A reminder with nowhere to go when it fires is not run.

On Discord it is a message of its own (plan 23, R4): an edit notifies
nobody, and it used to be edited into a line that said a task was running.
In a server a one-off reminder mentions who asked for it, and a schedule
whoever made it, if they said so. A DM notifies them as it is.

A one-off reminder is words Fritz wrote as he set it, and they are posted as
he wrote them, with no turn when it fires: put to him as a message of theirs,
"stretch your legs" was answered, not said. It is kept in a row of its own
until it is posted, or can't be: one that falls due while the brain is off,
the PC asleep, or Discord or the network away, comes once it can, and says
when it was for. On Discord it has buttons (discord_reminders): whom it is for
says there that it is done, or when it is to come again.

A reminder set at the desk (plan 22) is the same, shown on the owner's desks:
so it is on time whatever the model is doing. It needs no Discord. Its row
stays until a desk has shown it: it waits for one to connect, too, and comes
again if a desk was closed with before it could show it.
"""
import asyncio
import contextlib
import functools
import logging
import re
import secrets
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Optional, Protocol

import aiohttp
import discord
from apscheduler.events import EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

import bells
import cards
import daily_lock
import fritz_utils
from bot_adapters import fritz_error, split_into_chunks, why_not
from fritz_utils import MAX_SCHEDULES_PER_USER, SCHEDULE_DB, MessageSource, resolve_identity
import identity_store
import plex_desk
import tables
import traces
import uploads

logger = logging.getLogger(__name__)

_INTERVAL_RE = re.compile(r'^(\d+)([mhd])$')
LONGEST_MIN = 3650 * 24 * 60       # ten years; Windows' clock ends in the year 3000

# The channel of a reminder set at the desk, which has none: no Discord id is 0.
THE_DESK = 0
# The schedule of a one-off reminder, there or on Discord: this, then the
# moment it is for (ISO 8601, UTC).
_ONCE = "once "
# How often it looks for a desk it hasn't been sent to, until one has shown it.
DESK_LOOK_S = 15
# Shown this long after its moment, it says when that was.
LATE_AFTER = timedelta(minutes=2)
# What a schedule was to do while the PC slept is still done when it wakes,
# within this of its moment: the morning's news at noon is no news.
STILL_RUN_S = 3 * 60 * 60
# What can't be posted, as Discord or the network is away (a PC just woken has
# neither), is tried again this often, for this long.
POST_AGAIN_S = 20
POST_FOR_S = 10 * 60
# And a one-off reminder, which doesn't come again, this often from then on.
POST_LATER_S = 5 * 60
AWAY = (OSError, aiohttp.ClientError, discord.DiscordServerError)
# Nor are these the last word: a token he lost while he runs, one that took too
# long, and too many at once.
_NOT_NOW = (401, 408, 429)


def _is_away(e: Exception) -> bool:
    return isinstance(e, AWAY) or isinstance(e, discord.HTTPException) and e.status in _NOT_NOW


# How long the scheduler waits, at most, before it looks at the clock.
CLOCK_LOOK_S = 30


def is_cron(schedule_expr: str) -> bool:
    return len(schedule_expr.strip().split()) == 5


# As a cron counts them, and as APScheduler does.
_FROM_SUNDAY = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
_FROM_MONDAY = _FROM_SUNDAY[1:] + _FROM_SUNDAY[:1]
_WEEKDAYS_RE = re.compile(r"(?:(\*)|(0*[0-7]|[a-z]{3})(?:-(0*[0-7]|[a-z]{3}))?)(?:/(\d+))?")


def read_every(typed: str) -> str:
    """A schedule as it is kept, from what was typed: a cron's days of the
    week by name. Raises ValueError for days it can't read, which APScheduler
    might take and count from Monday."""
    fields = typed.split()
    if len(fields) == 5:
        fields[4] = _weekdays(fields[4].lower())
    return " ".join(fields)


def _weekdays(field: str) -> str:
    days = set()
    for part in field.split(","):
        try:
            every, first, last, step = _WEEKDAYS_RE.fullmatch(part).groups()
            start = 0 if every else _weekday(first)
            end = _weekday(last) if last else 6 if every or step else start
            if end < start:
                end += 7        # "fri-mon" goes round the week's end
            days.update(d % 7 for d in range(start, end + 1, int(step or 1)))
        except (AttributeError, ValueError):
            raise ValueError(f"I can't read '{field}' as days of the week. Use names or numbers, "
                             "like 'mon-fri', '1-5' or 'sat,sun'; 0 and 7 are Sunday.") from None
    if len(days) == 7:
        return "*"
    kept = [i for i, name in enumerate(_FROM_MONDAY) if _weekday(name) in days]
    if len(kept) > 2 and kept[-1] - kept[0] == len(kept) - 1:
        return f"{_FROM_MONDAY[kept[0]]}-{_FROM_MONDAY[kept[-1]]}"
    return ",".join(_FROM_MONDAY[i] for i in kept)


def _weekday(day: str) -> int:
    return int(day) if day.isdigit() else _FROM_SUNDAY.index(day)


def can_run(typed: str) -> bool:
    """Whether `typed` is a schedule that ScheduleManager.add_schedule takes."""
    try:
        ScheduleManager._parse_trigger(read_every(typed))
    except ValueError:
        return False
    return True


_HOSTS_ZONE = "the host's zone"


@functools.lru_cache(maxsize=64)
def zone_loads(zone: str) -> bool:
    """Whether this host knows `zone`."""
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(zone)
        return True
    except Exception:
        return False


def zone_of(schedule: dict) -> str | None:
    """The zone a cron's hours are in, as people read it: its own, or the
    host's (one made before zones were kept, or one whose zone this host
    doesn't know, which start() runs in the host's); None for an interval,
    which has none."""
    if not is_cron(schedule["schedule"]):
        return None
    zone = schedule.get("timezone")
    return zone if zone and zone_loads(zone) else _HOSTS_ZONE


def due(schedule_expr: str) -> datetime | None:
    """The moment a one-off reminder is for; None for a schedule that
    repeats, or one that can't be read."""
    if not schedule_expr.startswith(_ONCE):
        return None
    try:
        at = datetime.fromisoformat(schedule_expr[len(_ONCE):])
    except ValueError:
        return None
    return at if at.tzinfo else None


def moment(at: datetime, zone: str | None) -> str:
    """`at` as people read it: "Thursday 24 December at 09:00 (Europe/Paris)",
    with its year when that isn't this one."""
    known = zone if zone and zone_loads(zone) else None
    there = _there(at, known)
    year = "" if there.year == _there(datetime.now(timezone.utc), known).year else f" {there.year}"
    return f"{there:%A} {there.day} {there:%B}{year} at {there:%H:%M} ({known or _HOSTS_ZONE})"


def _there(at: datetime, zone: str | None) -> datetime:
    """`at` by the clocks of `zone`, or of the host if it isn't known."""
    from zoneinfo import ZoneInfo
    return at.astimezone(ZoneInfo(zone) if zone and zone_loads(zone) else None)


def stamp(at: datetime) -> str:
    """`at` for Discord alone, which shows each reader the day and the time
    where they are, and how long until then."""
    return f"{discord.utils.format_dt(at, 'F')} ({discord.utils.format_dt(at, 'R')})"


_STAMP_RE = re.compile(r"(```.*?```|`[^`\n]*`)|<t:(\d{1,11})(?::[a-zA-Z])?>(?: \(<t:\2:R>\))?", re.DOTALL)


def unstamped(text: str) -> str:
    """`text` with each of Discord's times (`stamp`) in words, by
    SCHEDULE_TIMEZONE, for where Discord isn't there to show them. One in
    code is to be copied, and stays."""
    return _STAMP_RE.sub(lambda m: m[1] or moment(datetime.fromtimestamp(0, timezone.utc) + timedelta(seconds=int(m[2])),
                                                  fritz_utils.SCHEDULE_TIMEZONE), text)


_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# No telling whether it is in the morning, but on a clock that has "03:00".
_EITHER_HALF = re.compile(r"[1-9]:\d\d?(?::\d\d?)?")
_CLOCKS = ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p")
_AT_RE = re.compile(r"(?:(?:on +)?(\d{4}-\d\d-\d\d|(?!at\b)[a-z]+)(?:t|,? +))?(?:at +)?(\d.*)")


def _made_at(created_at: str) -> datetime | None:
    try:
        at = datetime.fromisoformat(created_at)
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def next_time(at: str, now: datetime | None = None, zone: str | None = None) -> datetime:
    """The next time it is `at` in `zone`, or SCHEDULE_TIMEZONE: "15:00" or "3:00 PM",
    after a day if it isn't the next one ("tomorrow", "friday",
    "2026-12-24"). Worked out here, not by the model, which gets it wrong.
    "Tonight" is from five in the evening to five in the morning.

    One with an offset of its own ("2026-12-24T09:00+01:00") is by that.

    Raises ValueError for one that can't be read, or that has passed, or
    that doesn't say which half of the day it is in ("3:00")."""
    zone = zone or fritz_utils.SCHEDULE_TIMEZONE
    now = _there(now or datetime.now(timezone.utc), zone)
    try:
        exact = datetime.fromisoformat(at.strip())
    except ValueError:
        exact = None
    if exact is not None and exact.tzinfo is not None:
        if exact <= now:
            raise ValueError(f"{moment(exact, zone)} has passed")
        return exact.astimezone(timezone.utc)
    read = _AT_RE.fullmatch(at.strip().lower())
    day, clock = read.groups() if read else (None, "")
    if day != "tonight" and _EITHER_HALF.fullmatch(clock):
        raise ValueError(f"{clock} is in the morning and in the afternoon: \"{clock} AM\" or \"{clock} PM\", whichever they "
                         f"mean, and ask them if you can't tell. It is {now:%H:%M} now")
    half_said = clock.endswith("m")
    for shape in _CLOCKS:
        try:
            clock = datetime.strptime(clock, shape).time()
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"I can't read {at!r} as a time: \"15:00\", \"tomorrow 09:00\", \"friday 09:00\" or "
                         "\"2026-12-24 09:00\"")
    if day == "tonight" and not half_said and 5 <= clock.hour <= 12:
        clock = clock.replace(hour=(clock.hour + 12) % 24)
    today = now.date()
    if day in (None, "today", "tonight"):
        # Tonight's small hours are tomorrow's, unless they have begun.
        days = [today, today + timedelta(days=1)] if day is None or day == "tonight" and clock.hour < 5 else [today]
    elif day == "tomorrow":
        days = [today + timedelta(days=1)]
    elif day in _DAYS:
        first = today + timedelta(days=(_DAYS.index(day) - today.weekday()) % 7)
        days = [first, first + timedelta(days=7)]
    else:
        try:
            days = [date.fromisoformat(day)]
        except ValueError:
            raise ValueError(f"I don't know the day {day!r}: \"tomorrow\", a day of the week, or \"2026-12-24\"") from None
    for on in days:
        # Twice on the night the clocks go back: the second may be to come.
        for fold in (0, 1):
            found = datetime.combine(on, clock.replace(fold=fold), tzinfo=now.tzinfo).astimezone(timezone.utc)
            if found > now:
                return found
    raise ValueError(f"{moment(found, zone)} has passed")


def at_nine(now: datetime) -> datetime:
    """Nine tomorrow morning, in SCHEDULE_TIMEZONE. In the small hours that is
    the morning to come: whoever is still up hasn't had their tomorrow yet."""
    small_hours = _there(now, fritz_utils.SCHEDULE_TIMEZONE).hour < 5
    return next_time("09:00" if small_hours else "tomorrow 09:00", now)


def _was_for(at: datetime) -> str:
    """What a one-off reminder that comes late ends with, on Discord."""
    return f"\n\n(This was for {discord.utils.format_dt(at, 'F')}.)"


_WAS_FOR_RE = re.compile(r"\n\n\(This was for <t:\d+:F>\.\)\Z")


def words_of(posted: str, mention: int) -> str:
    """A one-off reminder's words, from the message they were `posted` as
    (_say, DiscordChannelSink): without whom it mentions, nor when it was for."""
    return _WAS_FOR_RE.sub("", posted.strip()).removeprefix(f"<@{mention}>").strip()


def as_kept(schedule: dict) -> str:
    """A schedule's own words for when it runs, as it was typed: or, for a
    one-off reminder, which was never typed, as `when` says it."""
    return schedule["schedule"] if due(schedule["schedule"]) is None else when(schedule)


def when(schedule: dict) -> str:
    """A schedule's "every …" as people read it: a cron with its zone (its
    hours mean nothing without one), an interval as it is. A one-off
    reminder is "once, …"."""
    at = due(schedule["schedule"])
    if at is not None:
        return f"once, {moment(at, schedule.get('timezone'))}"
    every = f"every `{schedule['schedule']}`"
    zone = zone_of(schedule)
    return every if zone is None else f"{every} ({zone})"


class TooManySchedules(ValueError):
    """Somebody has as many as they may. Says how to make room."""


class DeliverySink(Protocol):
    """Somewhere a reminder can go (plan 14 PR 14). `ready` says whether it
    can take this one now; `deliver` hands it the answer, and says whether it
    went. `private`, once ready, says whether only the schedule's owner reads
    it there. One with an `at_work` is in that context while the turn runs."""

    name: str
    private: bool

    async def ready(self, identity: str, schedule_id: str) -> bool: ...

    async def deliver(self, identity: str, text: str, *, schedule_id: str) -> bool: ...


def may_write_in(channel, may: discord.Permissions) -> bool:
    """Whether he may send messages in `channel`, by what he `may` there."""
    if not may.view_channel:
        return False
    if isinstance(channel, discord.Thread):
        return may.send_messages_in_threads and (not channel.locked or may.manage_threads)
    return may.send_messages


def may_write_there(interaction: discord.Interaction) -> bool:
    """Whether he may write where a command was used: an answer to it takes no
    leave of his, but a message does."""
    channel, may = interaction.channel, interaction.app_permissions
    if isinstance(channel, discord.Thread) and channel.is_private() and channel.me is None and not may.manage_threads:
        return False            # nobody has added him to it
    return may_write_in(channel, may)


class DiscordChannelSink:
    """The schedule's Discord channel: he is seen typing there while the turn
    runs, then the answer comes as a new message, in chunks Discord takes.
    `mention` is the Discord account it is for, which it mentions in a server.
    `answered`: it has buttons for them, where one message holds it all.
    A channel the cache has lost is fetched; one gone, or where he may no
    longer read or write, can't take it. A DM may be known to be shut to him
    only once he writes there."""

    name = "discord"

    def __init__(self, bot, channel_id: int, mention: int | None = None, answered: bool = False):
        self.bot, self.channel_id, self.mention, self.answered = bot, channel_id, mention, answered
        self.channel = None
        # What of its text is still to go, once some of it has gone.
        self._left: list[str] | None = None
        self._nonce = secrets.randbits(63)

    @property
    def private(self) -> bool:
        """A DM: only its owner reads it. A guild channel is everyone's."""
        return isinstance(self.channel, discord.DMChannel)

    async def ready(self, identity: str, schedule_id: str) -> bool:
        if self.bot is None:
            return False
        channel = self.bot.get_channel(self.channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(self.channel_id)
            except discord.NotFound:
                logger.warning("Channel %d not found for schedule %s", self.channel_id, schedule_id)
                return False
            except discord.Forbidden:
                logger.warning("No permission to access channel %d for schedule %s", self.channel_id, schedule_id)
                return False
        if not self._may_write(channel):
            # Asked before the turn, which would be for nothing.
            logger.warning("No permission to write in channel %d for schedule %s", self.channel_id, schedule_id)
            return False
        self.channel = channel
        return True

    @staticmethod
    def _may_write(channel) -> bool:
        me = getattr(getattr(channel, "guild", None), "me", None)
        if me is None:
            return True     # a DM, or a server he knows too little of to say
        try:
            return may_write_in(channel, channel.permissions_for(me))
        except discord.ClientException:
            return True     # a thread whose channel the cache doesn't have

    def at_work(self):
        return self.channel.typing()

    async def deliver(self, identity: str, text: str, *, schedule_id: str) -> bool:
        """Called again after it failed, it goes on from where it was: what
        is there already isn't said twice, nor anybody mentioned twice. A
        message whose answer was lost on the way may be there too: with the
        nonce it had, Discord knows it for the same."""
        # The owner's turn, with Google on, may have read their mail: no
        # link previews, which would have Discord fetch a URL it holds
        # (google_mcp.quiet_links). Nothing passed otherwise, as before.
        import google_mcp
        how = {"suppress_embeds": True} if google_mcp.quiet_links(identity) else {}
        pings = {}
        if self._left is None and self.mention is not None and not self.private:
            # On a line of its own over several: a list or a heading that
            # comes first is one only at a line's start.
            text = f"<@{self.mention}>" + ("\n" if "\n" in text else " ") + text
            # Them alone, whoever else the text names (main_discord.make_client).
            pings["allowed_mentions"] = discord.AllowedMentions(
                everyone=False, roles=False, replied_user=False, users=[discord.Object(self.mention)])
        left = split_into_chunks(text) if self._left is None else self._left
        if self.answered and self.mention is not None and self._left is None and len(left) == 1:
            # Its words are read off the message again, which has to have them all.
            import discord_reminders
            how["view"] = discord_reminders.under(self.mention)
        while left:
            await self.channel.send(left[0], nonce=self._nonce, **how, **pings)
            self._left = left = left[1:]
            self._nonce, pings = secrets.randbits(63), {}
        return True


class CompanionSink:
    """Every desktop app connected as the schedule's owner (companion_api):
    a `reminder` frame to each. None connected when it fires, it can't take
    it; but it is still asked to deliver (`late`), for a desk that connected
    while the turn ran, and finds the desks connected then."""

    name = "desk"
    late = True
    private = True

    async def ready(self, identity: str, schedule_id: str) -> bool:
        import companion_api
        return companion_api.desks_of(identity) > 0

    async def deliver(self, identity: str, text: str, *, schedule_id: str) -> bool:
        import companion_api
        return companion_api.deliver_reminder(identity, unstamped(text), schedule_id) > 0


class _Scheduler(AsyncIOScheduler):
    """APScheduler's, which looks at the clock every CLOCK_LOOK_S at least.
    It waits out the time to the next job in one go, and Windows doesn't
    count the time a PC sleeps in such a wait: a job due in an hour, on a PC
    that then slept for three, came three hours late."""

    def _start_timer(self, wait_seconds):
        super()._start_timer(None if wait_seconds is None else min(wait_seconds, CLOCK_LOOK_S))


class ScheduleManager:
    """Manages persistent scheduled tasks that invoke Fritz and post results
    to Discord, and the reminders set at the desk. `bot` is None without
    Discord (main_local)."""

    def __init__(self, bot: discord.Client | None):
        self.bot = bot
        self.scheduler = _Scheduler()
        self.scheduler.add_listener(self._passed_over, EVENT_JOB_MISSED | EVENT_JOB_MAX_INSTANCES)
        self._started = False
        # The one-off reminders for Discord set since: booked as they were.
        self._set_since: set[str] = set()
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(SCHEDULE_DB) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schedules (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    guild_id INTEGER,
                    prompt TEXT NOT NULL,
                    schedule_expr TEXT NOT NULL,
                    description TEXT,
                    created_at TEXT NOT NULL,
                    timezone TEXT,
                    ping INTEGER
                )
            """)
            # A table made before the zone was kept (plan 14 PR 14): its rows
            # have none, and keep the host's zone.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(schedules)")}
            if "timezone" not in columns:
                conn.execute("ALTER TABLE schedules ADD COLUMN timezone TEXT")
            # The Discord account each run mentions; none does unless asked
            # to, nor one made before it could be (plan 23, R4).
            if "ping" not in columns:
                conn.execute("ALTER TABLE schedules ADD COLUMN ping INTEGER")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_schedules_user_id ON schedules(user_id)"
            )
            conn.commit()

    @staticmethod
    def _parse_trigger(schedule_expr: str, zone: str | None = None, made: datetime | None = None):
        """Parse a schedule expression into an APScheduler trigger, a cron's
        hours in `zone` (None: the host's). An interval counts from when it
        was `made` (None: now), which a restart doesn't move: counted from
        his start, a daily one never ran on a PC started every day.

        Raises ValueError if the expression is not recognised.
        """
        m = _INTERVAL_RE.match(schedule_expr.strip())
        if m:
            minutes = int(m.group(1)) * {'m': 1, 'h': 60, 'd': 24 * 60}[m.group(2)]
            if not minutes:
                # APScheduler would run it every second.
                raise ValueError(f"'{schedule_expr.strip()}' is no time at all. The shortest interval is '1m'.")
            if minutes > LONGEST_MIN:
                raise ValueError(f"'{schedule_expr.strip()}' is too long an interval. The longest is '{LONGEST_MIN // 1440}d'.")
            return IntervalTrigger(minutes=minutes,
                                   start_date=(made or datetime.now(timezone.utc)) + timedelta(minutes=minutes))

        parts = schedule_expr.strip().split()
        if len(parts) == 5:
            minute, hour, day, month, day_of_week = parts
            return CronTrigger(
                minute=minute, hour=hour, day=day,
                month=month, day_of_week=day_of_week,
                timezone=zone,
            )

        raise ValueError(
            f"Invalid schedule '{schedule_expr}'. "
            "Use an interval like '30m', '2h', '1d', "
            "or a 5-part cron expression like '0 9 * * *'."
        )

    def _sinks(self, channel_id: int, mention: int | None = None, answered: bool = False) -> list[DeliverySink]:
        """Where a reminder may go, in order: its Discord channel first, so a
        reminder with no desk connected goes as it always did."""
        return [DiscordChannelSink(self.bot, channel_id, mention, answered), CompanionSink()]

    @staticmethod
    async def _post(schedule_id: str, sinks, one, until_posted: bool = False) -> None:
        """`one` of each of `sinks`, which says whether it went there: again
        where the network or Discord is away, and not where he is refused.
        For POST_FOR_S, or for as long as it takes (`until_posted`)."""
        loop, went = asyncio.get_running_loop(), []
        until = loop.time() + POST_FOR_S
        sinks = list(sinks)
        while sinks:
            left = []
            for sink in sinks:
                try:
                    if await one(sink):
                        went.append(sink.name)
                except Exception as e:
                    if _is_away(e) and (until_posted or loop.time() < until):
                        logger.warning("Schedule %s: the %s sink failed to deliver (%s); trying again",
                                       schedule_id, sink.name, type(e).__name__)
                        left.append(sink)
                    else:
                        logger.exception("Schedule %s: the %s sink failed to deliver", schedule_id, sink.name)
            sinks = left
            if sinks:
                await asyncio.sleep(POST_AGAIN_S if loop.time() < until else POST_LATER_S)
        logger.info("Schedule %s delivered to %s", schedule_id, ", ".join(went) or "nowhere")

    async def _say(self, schedule_id: str, user_id: str, channel_id: int, words: str,
                   mention: int | None, at: datetime) -> None:
        """A one-off reminder's `words`, posted as they are: until they are, or
        he is refused there, or it is cancelled or forgotten."""
        identity = resolve_identity(user_id)

        async def one(sink) -> bool:
            if not self._is_kept(schedule_id) or not await sink.ready(identity, schedule_id):
                return False
            late = datetime.now(timezone.utc) - at >= LATE_AFTER
            text = words + _was_for(at) if late else words
            return await sink.deliver(identity, text, schedule_id=schedule_id)

        await self._post(schedule_id, self._sinks(channel_id, mention, answered=True), one, until_posted=True)
        # After it is posted: ended in between, he posts it again rather than
        # never.
        while True:
            try:
                return self._let_go(schedule_id)
            except sqlite3.Error:
                logger.exception("Reminder %s is posted, and couldn't be let go; trying again", schedule_id)
                await asyncio.sleep(POST_AGAIN_S)

    def _is_kept(self, schedule_id: str) -> bool:
        try:
            with sqlite3.connect(SCHEDULE_DB) as conn:
                return conn.execute("SELECT 1 FROM schedules WHERE id = ?", (schedule_id,)).fetchone() is not None
        except sqlite3.Error as e:
            # Said once more than wanted, rather than not at all.
            logger.warning("Reminder %s: whether it is still wanted can't be read (%s)", schedule_id, e)
            return True

    def _let_go(self, schedule_id: str) -> None:
        """A one-off reminder has come, and is kept no longer."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute("DELETE FROM schedules WHERE id = ? AND schedule_expr LIKE ? "
                                "RETURNING user_id, prompt", (schedule_id, _ONCE + "%")).fetchall()
            conn.commit()
        self._set_since.discard(schedule_id)
        for user_id, words in rows:
            bells.rang(resolve_identity(user_id), bells.Bell(datetime.now(timezone.utc), words))

    def _passed_over(self, event) -> None:
        """A run that won't be: the PC slept through it, or the last one is
        still going. Its schedule's next is another by now."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            row = conn.execute("SELECT user_id FROM schedules WHERE id = ?", (event.job_id,)).fetchone()
        if row:
            bells.changed(resolve_identity(row[0]))

    async def _run_task(self, schedule_id: str, user_id: str, channel_id: int, prompt: str,
                        mention: int | None = None):
        """Execute a scheduled task and deliver the result through every sink
        that can take it: the Discord channel, then the owner's desks."""
        from mister_fritz import ask_stuff

        logger.info("Running scheduled task %s for %s", schedule_id, user_id)
        identity, began = resolve_identity(user_id), datetime.now(timezone.utc)
        bells.changed(identity)         # it has its next moment already
        sinks = self._sinks(channel_id, mention)
        ready, away = await self._who_can_take_it(schedule_id, identity, sinks)
        loop = asyncio.get_running_loop()
        async with contextlib.AsyncExitStack() as shown:
            for sink in list(ready):
                if hasattr(sink, "at_work"):
                    try:
                        await shown.enter_async_context(sink.at_work())
                    except discord.Forbidden:
                        # Nor would he be let write there, once the turn is done.
                        logger.warning("Schedule %s: he may not write in channel %d", schedule_id, channel_id)
                        ready.remove(sink)
                    except Exception as e:
                        logger.warning("Schedule %s: he couldn't be shown at work: %s", schedule_id, type(e).__name__)
            if not ready:
                logger.warning("Schedule %s has nowhere to go (channel %d unreachable, no desk of its owner "
                               "connected) — skipping", schedule_id, channel_id)
                return

            # Private only when everywhere it may go is: Guild Wars 2's gate
            # (gw2_tools.gate) goes by it. One still away isn't known to be:
            # its channel hasn't been found.
            goes = [s for s in sinks if s in ready or s in away or getattr(s, "late", False)]
            private = all(getattr(s, "private", False) is True for s in goes)
            try:
                # A cron job has no live user object, which is exactly why the
                # alias table exists: without it Fritz would greet the owner as
                # "discord-123456789" every morning.
                display = identity_store.display_name(user_id)
                response_data = await loop.run_in_executor(
                    None,
                    lambda: ask_stuff(
                        prompt, MessageSource.SCHEDULE, user_id,
                        display_name=display, channel_key=str(channel_id),
                        # Queue behind a live conversation on this thread rather
                        # than being turned away: the text that comes back is
                        # posted to the channel as the reminder, so a refusal
                        # would be delivered as the reminder and the real one
                        # lost. A schedule fires once per period, so this cannot
                        # pile up.
                        may_wait=True,
                        surface="scheduler", private=private,
                    ),
                )
                if response_data.get("interrupted"):
                    # He is told to stop, which nobody else can do to it.
                    logger.warning("Schedule %s: cut short as he is stopped, so nothing is posted this time", schedule_id)
                    return
                text = ((response_data.get("text") or "").strip()
                        or f"I find I have nothing to say this time for the task you scheduled, `{schedule_id}`.")
            except Exception as e:
                logger.error("Schedule %s: its turn failed", schedule_id)
                text = fritz_error("scheduled_task", e, note=" ".join(filter(None, (
                    f"The task you scheduled, `{schedule_id}`, did not go to plan, I'm afraid.", why_not(e)))))

        async def one(sink) -> bool:
            if sink in away and not await sink.ready(identity, schedule_id):
                return False
            return await sink.deliver(identity, text, schedule_id=schedule_id)

        # Those that were ready, and those that look again as they deliver.
        await self._post(schedule_id, goes, one)
        self._rang(schedule_id, identity, began, prompt)

    @staticmethod
    async def _who_can_take_it(schedule_id: str, identity: str, sinks) -> tuple[list, list]:
        """Those of `sinks` that can take it, and those that couldn't say, as
        the network or Discord is AWAY: a DM's channel is asked of Discord
        each time. While nothing else can take it, they are asked again, for
        as long as it would be posted again: his turn may want the network
        too. Something else ready, it isn't kept waiting for them."""
        loop, ready, away = asyncio.get_running_loop(), [], list(sinks)
        until = loop.time() + POST_FOR_S
        while True:
            asked, away = away, []
            for sink in asked:
                try:
                    if await sink.ready(identity, schedule_id):
                        ready.append(sink)
                except Exception as e:
                    if isinstance(e, AWAY):
                        logger.warning("Schedule %s: the %s sink is away (%s)", schedule_id, sink.name, type(e).__name__)
                        away.append(sink)
                    else:
                        logger.exception("Schedule %s: the %s sink failed to get ready", schedule_id, sink.name)
            if ready or not away or loop.time() >= until:
                return ready, away
            await asyncio.sleep(POST_AGAIN_S)

    def remind(self, user_id: str, at: datetime, words: str) -> str:
        """Keep `words` to show on `user_id`'s desks at `at`, as they are.
        Returns the reminder's id."""
        schedule_id = self._keep_once(user_id, THE_DESK, words, at)
        self._book_reminder(schedule_id, user_id, at, words)
        logger.info("Reminder %s for %s at the desk", schedule_id, user_id)
        bells.changed(resolve_identity(user_id))
        return schedule_id

    @staticmethod
    def _keep_once(user_id: str, channel_id: int, words: str, at: datetime, mention: int | None = None) -> str:
        """A one-off reminder's row. Returns its id."""
        schedule_id = str(uuid.uuid4())[:8]
        with sqlite3.connect(SCHEDULE_DB) as conn:
            conn.execute(
                "INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, "
                "description, created_at, timezone, ping) VALUES (?,?,?,NULL,?,?,NULL,?,?,?)",
                (schedule_id, user_id, channel_id, words,
                 _ONCE + at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                 datetime.now(timezone.utc).isoformat(), fritz_utils.SCHEDULE_TIMEZONE, mention),
            )
            conn.commit()
        return schedule_id

    def _book_reminder(self, schedule_id: str, user_id: str, at: datetime, words: str) -> None:
        """However late it is by when it can be run: a job is dropped a
        second past its moment otherwise."""
        self.scheduler.add_job(
            self._remind,
            trigger=DateTrigger(run_date=at),
            args=[schedule_id, user_id, THE_DESK, words],
            id=schedule_id,
            misfire_grace_time=None,
            replace_existing=True,
        )

    async def _remind(self, schedule_id: str, user_id: str, channel_id: int, words: str) -> None:
        """See that a reminder set at the desk is shown: send it to each desk
        there is, and to each that comes, until its row has gone. The desk
        that shows it takes that away (`shown`), as cancelling or forgetting
        it does; and this does, for a desk that never says."""
        import companion_api
        identity, waits, sent = resolve_identity(user_id), False, False
        while True:
            try:
                with sqlite3.connect(SCHEDULE_DB) as conn:
                    row = conn.execute("SELECT schedule_expr, timezone FROM schedules WHERE id = ?",
                                       (schedule_id,)).fetchone()
                if row is None:
                    return
                at, text = due(row[0]), unstamped(words)
                if at is not None and datetime.now(timezone.utc) - at >= LATE_AFTER:
                    text = f"{text}\n\n(This was for {moment(at, row[1])}.)"
                # Kept over a try that fails after it: sent is sent.
                sent = sent or companion_api.show_reminder(identity, text, schedule_id)
                if sent:
                    self.shown(schedule_id)
                    return
                if not waits and not companion_api.desks_of(identity):
                    logger.info("Reminder %s is due and no desk of %s is connected: it waits for one",
                                schedule_id, identity)
                    waits = True
            except Exception:
                logger.exception("Reminder %s could not be shown; trying again", schedule_id)
            await asyncio.sleep(DESK_LOOK_S)

    def shown(self, schedule_id: str) -> None:
        """A desk has shown a one-off reminder: it is kept no longer."""
        self._let_go(schedule_id)
        logger.info("Reminder %s shown at the desk", schedule_id)

    def add_schedule(
        self,
        user_id: str,
        channel_id: int,
        guild_id: Optional[int],
        prompt: str,
        schedule_expr: str,
        description: str = "",
        ping: int | None = None,
    ) -> str:
        """Register a new schedule. Returns the short schedule ID. `ping` is the
        Discord account each run mentions, in a server.

        Raises ValueError on bad schedule_expr or when the user is already at
        MAX_SCHEDULES_PER_USER.
        """
        zone = fritz_utils.SCHEDULE_TIMEZONE
        schedule_expr = read_every(schedule_expr)
        trigger = self._parse_trigger(schedule_expr, zone)  # raises ValueError on invalid

        with sqlite3.connect(SCHEDULE_DB) as conn:
            (existing,) = conn.execute(
                "SELECT COUNT(*) FROM schedules WHERE user_id = ? AND schedule_expr NOT LIKE ?", (user_id, _ONCE + "%"),
            ).fetchone()
            if existing >= MAX_SCHEDULES_PER_USER:
                raise TooManySchedules(
                    f"You already have {existing} schedules (max {MAX_SCHEDULES_PER_USER}). "
                    "Remove one with /schedule remove before adding another."
                )

            schedule_id = str(uuid.uuid4())[:8]
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO schedules (id, user_id, channel_id, guild_id, prompt, schedule_expr, "
                "description, created_at, timezone, ping) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (schedule_id, user_id, channel_id, guild_id, prompt,
                 schedule_expr, description or None, now, zone, ping),
            )
            conn.commit()

        self.scheduler.add_job(
            self._run_task,
            trigger=trigger,
            args=[schedule_id, user_id, channel_id, prompt, ping],
            id=schedule_id,
            misfire_grace_time=STILL_RUN_S,
        )
        logger.info("Added schedule %s for %s: %s (%s)", schedule_id, user_id, schedule_expr, zone)
        bells.changed(resolve_identity(user_id))
        return schedule_id

    def remove_schedule(self, schedule_id: str, user_id: str) -> bool:
        """Remove a schedule, or a reminder, by ID. Returns False if not found."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            row = conn.execute(
                "SELECT user_id FROM schedules WHERE id = ?", (schedule_id,)
            ).fetchone()
            if not row:
                return False
            if row[0] != user_id:
                raise PermissionError("You can only remove your own schedules.")
            conn.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))
            conn.commit()

        try:
            self.scheduler.remove_job(schedule_id)
        except Exception:
            pass
        logger.info("Removed schedule %s", schedule_id)
        bells.changed(resolve_identity(user_id))
        return True

    def next_run(self, schedule_id: str) -> datetime | None:
        """When a schedule next runs. None for one that won't: gone, or never
        restored; and until the scheduler has started."""
        return getattr(self.scheduler.get_job(schedule_id), "next_run_time", None)

    def next_bell(self, identity: str) -> bells.Bell | None:
        """What comes to a desk of `identity` next, for its card: of all that
        does (CompanionSink), whichever account of theirs it was set under. A
        one-off is until it has come, however late: it waits for a desk, for
        its owner or for Discord."""
        now, coming = datetime.now(timezone.utc), []
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute("SELECT id, user_id, prompt, description, schedule_expr FROM schedules").fetchall()
        for schedule_id, user_id, prompt, description, expr in rows:
            if resolve_identity(user_id) == identity:
                once = due(expr)
                at = once or self.next_run(schedule_id)
                if at is not None and (once is not None or at > now):
                    coming.append(bells.Bell(at, description or prompt, again=once is None))
        return min(coming, key=lambda bell: bell.at, default=None)

    @staticmethod
    def _rang(schedule_id: str, identity: str, began: datetime, prompt: str) -> None:
        """A schedule has run, for the desk's card, by what it is called: not
        one removed meanwhile, and never at the run's cost."""
        try:
            with sqlite3.connect(SCHEDULE_DB) as conn:
                row = conn.execute("SELECT description FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
        except sqlite3.Error as e:
            logger.warning("Schedule %s: what it is called can't be read, for the desk's card (%s)", schedule_id, e)
            return
        if row:
            bells.rang(identity, bells.Bell(began, row[0] or prompt, again=True))

    def list_schedules(self, user_id: str) -> list[dict]:
        """Return all schedules belonging to user_id."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute(
                "SELECT id, prompt, schedule_expr, created_at, description, timezone, ping, channel_id "
                "FROM schedules WHERE user_id = ? ORDER BY created_at",
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "prompt": r[1],
                "schedule": r[2],
                "created": r[3],
                "description": r[4] or "",
                "timezone": r[5],
                "ping": r[6] is not None,
                "at_the_desk": r[7] == THE_DESK,
            }
            for r in rows
        ]

    def remove_all_for_user(self, user_id: str) -> int:
        """Delete every schedule belonging to user_id. Returns the count removed.

        Used by /forget schedules. Also detaches the live APScheduler jobs.
        """
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute(
                "SELECT id FROM schedules WHERE user_id = ?", (user_id,),
            ).fetchall()
            ids = [r[0] for r in rows]
            if ids:
                placeholders = ",".join(["?"] * len(ids))
                conn.execute(
                    f"DELETE FROM schedules WHERE id IN ({placeholders})", ids,
                )
                conn.commit()

        for sid in ids:
            try:
                self.scheduler.remove_job(sid)
            except Exception as e:
                logger.debug("remove_job(%s) raised on bulk removal: %s", sid, e)

        bells.forget(resolve_identity(user_id))
        return len(ids)

    def list_all_schedules(self) -> list[dict]:
        """Return every schedule across all users. Admin / observability use."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute(
                "SELECT id, user_id, prompt, schedule_expr, created_at, description, timezone "
                "FROM schedules ORDER BY created_at"
            ).fetchall()
        return [
            {
                "id": r[0],
                "user_id": r[1],
                "prompt": r[2],
                "schedule": r[3],
                "created": r[4],
                "description": r[5] or "",
                "timezone": r[6],
            }
            for r in rows
        ]

    def schedule_once(
        self,
        channel_id: int,
        user_id: str,
        at: datetime,
        prompt: str,
        mention: int | None = None,
    ) -> str:
        """Have `prompt` posted once, as it is, `at` that moment, however late the PC's sleep or a
        restart makes it. `mention` is the Discord account that asked, which it mentions in a server."""
        schedule_id = self._keep_once(user_id, channel_id, prompt, at, mention)
        self._set_since.add(schedule_id)
        self._book_once(schedule_id, user_id, channel_id, prompt, mention, at)
        logger.info("One-shot task %s for %s at %s", schedule_id, user_id, at.isoformat(timespec="minutes"))
        bells.changed(resolve_identity(user_id))
        return schedule_id

    def _book_once(self, schedule_id: str, user_id: str, channel_id: int, words: str, mention: int | None,
                   at: datetime) -> None:
        self.scheduler.add_job(
            self._say,
            trigger=DateTrigger(run_date=at),
            args=[schedule_id, user_id, channel_id, words, mention, at],
            id=schedule_id,
            misfire_grace_time=None,
            replace_existing=True,
        )

    def start(self, desk_only: bool = False):
        """Start the scheduler and restore all persisted schedules from SQLite.

        `desk_only` restores the reminders set at the desk alone, which need
        no Discord: main_discord's, before it has logged in. Called again
        without it, the rest."""
        with sqlite3.connect(SCHEDULE_DB) as conn:
            rows = conn.execute(
                "SELECT id, user_id, channel_id, prompt, schedule_expr, timezone, ping, created_at FROM schedules"
            ).fetchall()

        restored = 0
        for schedule_id, user_id, channel_id, prompt, schedule_expr, zone, ping, created_at in rows:
            try:
                at = due(schedule_expr)
                # One whose moment has passed runs at once.
                if at is not None and (channel_id == THE_DESK or self.bot is None):
                    # Without Discord, one set there comes at the desk too.
                    if not self._started:
                        self._book_reminder(schedule_id, user_id, at, prompt)
                        restored += 1
                    continue
                if desk_only:
                    continue
                if at is not None:
                    # One set since he began may be on its way already.
                    if schedule_id not in self._set_since:
                        self._book_once(schedule_id, user_id, channel_id, prompt, ping, at)
                        restored += 1
                    continue
                # A cron made in a zone this host doesn't know (made on
                # another host, say) fires in the host's, rather than never
                # again. An interval has no zone to miss; a bad expression is
                # another matter, and goes to the warning below.
                unknown = zone is not None and is_cron(schedule_expr) and not zone_loads(zone)
                trigger = self._parse_trigger(schedule_expr, None if unknown else zone, _made_at(created_at))
                self.scheduler.add_job(
                    self._run_task,
                    trigger=trigger,
                    args=[schedule_id, user_id, channel_id, prompt, ping],
                    id=schedule_id,
                    misfire_grace_time=STILL_RUN_S,
                    replace_existing=True,
                )
                restored += 1
                if unknown:
                    logger.error("Schedule %s was made in %r, which this host doesn't know: it fires in the "
                                 "host's zone until it is made again", schedule_id, zone)
            except Exception as e:
                logger.warning("Could not restore schedule %s: %s", schedule_id, e)

        if self._started:
            logger.info("Scheduler: %d job(s) restored", restored)
            self._tell_all(rows)
            return

        # Internal daily job to keep the WAL file from growing unbounded.
        # Runs at 03:00 UTC. The job ID prefix `_internal_` is excluded from
        # any future user-facing schedule listings if we add filtering there.
        try:
            self.scheduler.add_job(
                self._nightly,
                trigger=CronTrigger(hour=3, minute=0),
                id="_internal_wal_checkpoint",
                # However late: a PC that slept through it does it on waking.
                misfire_grace_time=None,
                replace_existing=True,
            )
        except Exception as e:
            logger.warning("Could not register WAL checkpoint job: %s", e)

        self.scheduler.start()
        self._started = True
        logger.info("Scheduler started, %d job(s) restored", restored)
        self._tell_all(rows)

    @staticmethod
    def _tell_all(rows) -> None:
        for identity in {resolve_identity(row[1]) for row in rows}:
            bells.changed(identity)

    def _nightly(self) -> None:
        """What is done while nobody is about. Called daily by an internal
        APScheduler job."""
        cards.tidy()
        daily_lock.tidy()
        tables.tidy()
        self._wal_checkpoint()
        traces.tidy()
        uploads.sweep()
        try:
            plex_desk.nightly()
        except Exception as e:
            logger.warning("plex: the nightly look at it failed (%s)", type(e).__name__)

    def _wal_checkpoint(self) -> None:
        """Truncate the SQLite WAL file.

        Under WAL mode + heavy writes, the WAL file can grow into hundreds of
        MB before SQLite checkpoints on its own. `wal_checkpoint(TRUNCATE)`
        forces a checkpoint and shrinks the WAL back to zero bytes.
        """
        try:
            with sqlite3.connect(SCHEDULE_DB) as conn:
                cur = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                result = cur.fetchone()
            logger.info("WAL checkpoint on %s complete: %s", SCHEDULE_DB, result)
        except Exception as e:
            logger.warning("WAL checkpoint failed for %s: %s", SCHEDULE_DB, e)

    def stop(self):
        self.scheduler.shutdown(wait=False)
