"""The desk's widgets (plan 14 PR 14): what the brain feeds a desk that
subscribes, each made by plain Python, never the model.

- clock: the brain's time, to the millisecond, and zone (SCHEDULE_TIMEZONE),
  every CLOCK_EVERY_S. The desk keeps it between, turning the minutes itself.
- weather: Open-Meteo's now, today and week at WEATHER_LATITUDE and
  WEATHER_LONGITUDE (no key): one fetch every WEATHER_EVERY_S however many
  desks ask, or every RETRY_S while fetches fail, by one fetch they share (a
  desk going doesn't cut it off), offered again just after it is due.
  Nothing but the place, the units and what to report is sent. A failed
  fetch is logged once until one works again. Sent with the time it has left
  of its TTL_S, so a desk can tell an old one.
- desk: the last exchange at a desk of the identity since the brain started
  (record_exchange), his answer as plain text (plain: Markdown's marks taken
  off, as the desk's bubble takes them off), at subscribe and after each turn that ends whole (not
  cut short, something said); gone with the
  identity's conversation (forget, from privacy.forget_conversation), and a
  turn that was under way when it was forgotten leaves no exchange behind.
  The few before it are kept beside it, for the card opened, and go with it.
  Beside them, the one-line note he left himself there (leave_note, from the
  owner's desk_note tool), kept the same way: in memory only, gone with the
  conversation, never left by a turn under way when it was forgotten.
  Each change is told to every watcher (companion_api, which sends it on).
- agenda and inbox (PR 17): the rest of today on the owner's calendar, and
  their unread mail (how many, the newest subjects), and for the cards opened
  the days after it and who the newest mail is from: google_mcp's glances,
  read by its loaded tools themselves (never the model), a desk's look at
  most every five minutes and every two, and kept, so his whats_on_today
  reads the same (his own ask looks whenever none is fresh). Fed to the owner's desks alone (fed_to), with Google on; while
  Google can't be read (not loaded, not signed in, a failure), the last
  that came while it holds, then nothing.
- bells, omen and tyria (plan 28, F14), which a desk asks for only once its
  owner has switched them on: what he will remind the identity of next, and the
  last that came (scheduler.next_bell, bells), sent as either changes; its card
  of the day (oracle), sent anew at midnight; and its Guild Wars 2 day, with
  what legendaries it has (gw2_card), while he may look at the game at all.

companion_api runs the feed (next_in says when to offer a widget again);
this module only says what each widget holds (widget).
"""
from __future__ import annotations

import asyncio
import base64
import functools
import io
import logging
import re
import string
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

import bells
import fritz_utils
import google_mcp
import gw2_card
import oracle
from companion_protocol import (
    WIDGET_PAYLOADS,
    BellPayload,
    BellsPayload,
    ClockPayload,
    DeskExchange,
    DeskNote,
    DeskPayload,
    OmenPayload,
    WeatherDay,
    WeatherHour,
    WeatherPayload,
)

logger = logging.getLogger(__name__)

# Read at call time, so tests can shorten them.
CLOCK_EVERY_S = 60.0
WEATHER_EVERY_S = 900.0
RETRY_S = 120.0
# How long past a fetch's due time the feed asks: a timer may wake a clock
# tick early (Windows' monotonic clock is 15.6 ms coarse), and one that woke
# just before the fetch was due would find it not due, send the old weather
# again and wake once more.
SLACK_S = 1.0
WEATHER_TIMEOUT_S = 10.0
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
# How many hours of the forecast the card is sent, the first the one under
# way: twelve whole ones after now, with a fetch or two late.
WEATHER_HOURS = 14
# And how many of its days, from today, for the card opened.
WEATHER_DAYS = 7

# How long each widget's news holds, in seconds (0: until the next); the
# weather's and Google's are sent with what they have left of it, and the
# card's and the game's hold for their day.
TTL_S = {"clock": 120, "weather": 1800, "desk": 0, "bells": 0,
         "agenda": int(2 * google_mcp.AGENDA_EVERY_S), "inbox": int(2 * google_mcp.INBOX_EVERY_S)}
# Every widget the brain feeds (the protocol's list), those fed on a
# cadence; the others are fed on events.
WIDGETS = frozenset(WIDGET_PAYLOADS)
TIMED = ("clock", "weather", "agenda", "inbox", "omen", "tyria")
# The owner's alone (fed_to).
OWNERS = ("agenda", "inbox")

ASKED_MAX_CHARS = 200
ANSWERED_MAX_CHARS = 400
# The last answer on the card opened, and how many exchanges before it that
# has under it.
WHOLE_MAX_CHARS = 1000
EARLIER_KEPT = 3
# His note: a short line, which the card shows whole, on three lines at most.
NOTE_MAX_CHARS = 80
# A reminder's words, on two lines of its card.
BELL_MAX_CHARS = 100
# His card's picture there, in pixels: twice what the card draws it at.
OMEN_WIDTH = 224

# The WMO weather codes Open-Meteo reports, in words.
WMO = {
    0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Freezing fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Freezing drizzle", 57: "Heavy freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Showers", 82: "Heavy showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


def next_in(name: str, identity: str = "") -> float:
    """How long until a timed widget is offered again: the clock every
    minute, the weather every quarter hour, or sooner while fetches fail,
    Google's just after their next look is due (within seconds while
    Google's tools are being loaded), the day's card just after midnight,
    and the game's just after its next look."""
    if name in OWNERS:
        return google_mcp.GLANCES[name].next_in() + SLACK_S
    if name == "omen":
        return _to_midnight() + SLACK_S
    if name == "tyria":
        return gw2_card.next_in(identity) + SLACK_S
    return CLOCK_EVERY_S if name == "clock" else WEATHER.next_in()


def fed_to(name: str, identity: str) -> bool:
    """Whether widget `name` is fed to a desk of `identity` (resolved, as a
    desk's is): the agenda and the inbox to the owner's alone, with Google
    on; the weather while there is a place it is for, so that a desk lets go
    of what it had of one; the game's while he may look at it; the rest to
    every desk."""
    if name == "weather":
        return fritz_utils.weather_place() is not None
    if name == "tyria":
        return gw2_card.fed()
    return name not in OWNERS or google_mcp.for_identity(identity)


# ── clock ────────────────────────────────────────────────────────────────────

def clock_payload(now: datetime | None = None) -> ClockPayload:
    zone = fritz_utils.SCHEDULE_TIMEZONE
    at = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(zone))
    # To the millisecond: the desk turns its minute from this, and a time
    # cut to the second would turn it up to a second late.
    return ClockPayload(now=at.isoformat(timespec="milliseconds"), zone=zone)


# ── weather ──────────────────────────────────────────────────────────────────

def weather_params(place: tuple[float, float]) -> dict:
    """What is asked of Open-Meteo: the place, the units, and what to report."""
    fahrenheit = fritz_utils.WEATHER_UNIT == "fahrenheit"
    return {
        "latitude": f"{place[0]:.2f}",
        "longitude": f"{place[1]:.2f}",
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,is_day,cloud_cover",
        "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max",
        "hourly": "temperature_2m,precipitation_probability,weather_code",
        "forecast_hours": str(WEATHER_HOURS),
        "temperature_unit": "fahrenheit" if fahrenheit else "celsius",
        "wind_speed_unit": "mph" if fahrenheit else "kmh",
        "timezone": "auto",
        "forecast_days": str(WEATHER_DAYS),
    }


def parse_hours(data: dict, zone: timezone) -> list[WeatherHour] | None:
    """The forecast's next hours, those that can be read; None for none. A
    card without its drawing is worth more than none at all."""
    hourly = data.get("hourly")
    if not isinstance(hourly, dict):
        return None
    columns = [hourly.get(name) for name in ("time", "temperature_2m", "precipitation_probability", "weather_code")]
    if not all(isinstance(column, list) for column in columns):
        return None
    hours = []
    for at, temperature, chance, code in list(zip(*columns))[:WEATHER_HOURS]:
        try:
            hours.append(WeatherHour(
                at=datetime.fromisoformat(at).replace(tzinfo=zone).isoformat(timespec="minutes"),
                temperature=float(temperature),
                chance=None if chance is None else round(chance),
                code=int(code),
            ))
        except (TypeError, ValueError):
            continue
    return hours or None


def parse_days(daily: dict) -> list[WeatherDay] | None:
    """The forecast's next days, as its hours: those that can be read, or
    None."""
    columns = [daily.get(name) for name in
               ("time", "temperature_2m_max", "temperature_2m_min", "precipitation_probability_max", "weather_code")]
    if not all(isinstance(column, list) for column in columns):
        return None
    days = []
    for day, high, low, chance, code in list(zip(*columns))[:WEATHER_DAYS]:
        try:
            days.append(WeatherDay(day=date.fromisoformat(day).isoformat(), high=float(high), low=float(low),
                                   chance=None if chance is None else round(chance), code=int(code)))
        except (TypeError, ValueError):
            continue
    return days or None


def parse_weather(data: dict) -> WeatherPayload:
    """Open-Meteo's answer as the widget's payload. ValueError (or KeyError,
    TypeError) for one missing what the widget needs."""
    current, daily = data["current"], data["daily"]
    zone = timezone(timedelta(seconds=int(data.get("utc_offset_seconds", 0))))
    observed = datetime.fromisoformat(current["time"]).replace(tzinfo=zone)
    fahrenheit = fritz_utils.WEATHER_UNIT == "fahrenheit"
    code = int(current["weather_code"])
    place, cloud = fritz_utils.weather_place(), current.get("cloud_cover")
    return WeatherPayload(
        temperature=float(current["temperature_2m"]),
        feels_like=float(current["apparent_temperature"]),
        high=float(daily["temperature_2m_max"][0]),
        low=float(daily["temperature_2m_min"][0]),
        unit="F" if fahrenheit else "C",
        code=code,
        summary=WMO.get(code, "Unsettled"),
        wind=float(current["wind_speed_10m"]),
        wind_unit="mph" if fahrenheit else "km/h",
        is_day=bool(current["is_day"]),
        observed_at=observed.isoformat(timespec="minutes"),
        place=fritz_utils.weather_place_name(),
        latitude=round(place[0]) if place else None,
        longitude=round(place[1]) if place else None,
        cloud=round(cloud) if cloud is not None else None,
        hours=parse_hours(data, zone),
        days=parse_days(daily),
    )


async def fetch_weather(place: tuple[float, float]) -> dict:
    """One request to Open-Meteo, its JSON. Raises on any failure."""
    async with httpx.AsyncClient(timeout=WEATHER_TIMEOUT_S, headers={"User-Agent": "MisterFritz desk weather"}) as client:
        r = await client.get(OPEN_METEO, params=weather_params(place))
        r.raise_for_status()
        return r.json()


class _Weather:
    """The one weather all desks share: fetched at most every
    WEATHER_EVERY_S, by one fetch task its askers wait on (one of them
    cancelled leaves it running for the rest), a failure tried again after
    RETRY_S. The last that came is given while it holds (TTL_S)."""

    def __init__(self) -> None:
        self.payload: WeatherPayload | None = None
        self.fetched = float("-inf")
        self.failed = float("-inf")
        self.failing = False
        self.lock: asyncio.Lock | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.task: asyncio.Task | None = None

    def next_in(self) -> float:
        """How long a desk waits before asking again: until the next fetch is
        due (RETRY_S after a failure, WEATHER_EVERY_S after a success), and
        SLACK_S past it."""
        if self.failing:
            due = self.failed + RETRY_S
        elif self.payload is not None:
            due = self.fetched + WEATHER_EVERY_S
        else:
            return WEATHER_EVERY_S      # no place, or not asked yet
        return max(0.0, due - time.monotonic()) + SLACK_S

    def ttl_left(self) -> int:
        """The seconds the last weather has left to hold, at least one (and
        one for weather never fetched)."""
        left = TTL_S["weather"] - (time.monotonic() - self.fetched)
        return int(left) if left > 1 else 1

    def _held(self) -> WeatherPayload | None:
        fresh = time.monotonic() - self.fetched < TTL_S["weather"]
        return self.payload if self.payload is not None and fresh else None

    async def get(self) -> WeatherPayload | None:
        try:
            place = fritz_utils.weather_place()
        except ValueError:
            return None     # validate_config refused it at startup
        if place is None:
            return None
        loop = asyncio.get_running_loop()
        if self.loop is not loop:
            self.lock, self.loop, self.task = asyncio.Lock(), loop, None
        async with self.lock:
            now = time.monotonic()
            if self.payload is not None and now - self.fetched < WEATHER_EVERY_S:
                return self.payload
            if now - self.failed < RETRY_S:
                return self._held()
            if self.task is None or self.task.done():
                self.task = loop.create_task(self._refresh(place))
            fetched = await asyncio.shield(self.task)
            return self.payload if fetched else self._held()

    async def _refresh(self, place: tuple[float, float]) -> bool:
        """One fetch; whether it worked."""
        try:
            payload = parse_weather(await fetch_weather(place))
        except Exception as e:
            self.failed = time.monotonic()
            if not self.failing:
                logger.warning("weather: couldn't get it from Open-Meteo (%s); trying again in %ds",
                               type(e).__name__, int(RETRY_S))
            self.failing = True
            return False
        self.payload, self.fetched = payload, time.monotonic()
        if self.failing:
            logger.info("weather: Open-Meteo answers again")
        self.failing = False
        return True


WEATHER = _Weather()


# ── desk ─────────────────────────────────────────────────────────────────────

_LAST: dict[str, DeskExchange] = {}
# Its answer line by line, where that says more (_cut_lines).
_WHOLE: dict[str, str] = {}
# The EARLIER_KEPT before it, the newest first.
_EARLIER: dict[str, list[DeskExchange]] = {}
# The note he left himself on each identity's desk.
_NOTES: dict[str, DeskNote] = {}
# How many times each identity's desk has been forgotten: a turn notes it as
# it begins, and records nothing (no exchange, no note) if it has moved by
# the time it would.
_FORGOTTEN: dict[str, int] = {}
# Held over a record's (or a note's) check and its store, and over a
# forget, which come from different threads (the companion's loop, a tool's,
# a forget's caller): either the forget comes first and the record is
# dropped, or the record does and the forget takes it away. And over telling
# the watchers, so a desk hears them in that order too.
_DESK_LOCK = threading.Lock()
# Told the identity whenever its desk (its exchange or its note) changes.
_WATCHERS: list = []


def watch(callback) -> None:
    """`callback(identity)` whenever an identity's desk changes."""
    _WATCHERS.append(callback)


def _changed(identity: str) -> None:
    for callback in list(_WATCHERS):
        try:
            callback(identity)
        except Exception:
            logger.exception("widgets: a desk watcher failed")


# Markdown's marks, as the desktop app's bubble takes them off (bubble.ts
# plainText, rule for rule). A code fence (an opening line of three
# backticks or tildes or more and a language, nothing after, perhaps after
# a list item's marker, which stays; closed, as CommonMark closes one, only
# by its character alone, as many or more) loses its own lines, and what is
# between them is code, kept as written. An indented fence is a list
# item's, and ends with the item (a line indented less). A fence never
# closed is none: its line goes and what follows is read as text. Indented
# code (four spaces) isn't read as code here. On any other line, code (a run of
# backticks closed by a run of the same length, neither touching another
# backtick: "```ollama ps```" on a line of its own is code, a lone "```" in
# a sentence is neither) is set aside first, so what is in it keeps every
# character; then headings' hashes go, a link becomes its words and its
# host in brackets (_link), and bold and italic go; then the code is put
# back without its backticks (and one space of padding each side). What
# only looks like a mark ("2 * 3", snake_case, C#) stays.
_OPENER = re.compile(r"([ \t]*(?:(?:[-*+]|[0-9]+[.)])[ \t]+)?)(`{3,}|~{3,})([^\n]*)")
_CLOSER = re.compile(r"[ \t]*(`{3,}|~{3,})[ \t\r]*")
_BLANK = re.compile(r"[ \t\r]*")
_CODE = re.compile(r"(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)")
# JavaScript's white space (its \s, and what trim() takes off), which the
# bubble goes by: Python's \s takes U+001C-U+001F and U+0085 too, and not
# U+FEFF.
_SPACE = "".join(map(chr, (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0xA0, 0x1680, *range(0x2000, 0x200B),
                          0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF)))
_S = "[^" + re.escape(_SPACE) + "]"
_SPACES = re.compile("[" + re.escape(_SPACE) + "]+")
# An http or https address's start (perhaps in <>, after spaces), its user
# name and password passed over, and its host, which a backslash ends as
# a browser reads it ("evil.example\@weather.gov" is evil.example's). ASCII's case alone, as JavaScript's /i without /u
# ("ſ" is no "s" to it).
_HOST = re.compile(r"[ \t]*<?https?://(?:[^/?#@<> \t\n\r\f\v\\]*@)?([^/?#:<> \t\n\r\f\v\\]+)", re.IGNORECASE | re.ASCII)
_NAME = re.compile(r"[A-Za-z0-9.-]+")
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _names(words: str, host: str) -> bool:
    """Whether `words` name `host` whole (bubble.ts names, rule for rule):
    one of their runs of letters, digits, dots and hyphens is it, the run's
    last dots off, ASCII's case aside."""
    h = host.translate(_ASCII_LOWER)
    return any(run.rstrip(".").translate(_ASCII_LOWER) == h for run in _NAME.findall(words))


def _link(m: re.Match) -> str:
    """A link's words as the bubble shows them (bubble.ts linked, rule for
    rule): an image's words alone; a link's, then its host in brackets
    ("www." off), unless the words name it already; the host alone for a
    link with no words. An address that isn't http or https with a host
    leaves the words alone."""
    bang, words, address = m.group(1), m.group(2), m.group(3)
    host = _HOST.match(address)
    if bang or not host:
        return words
    shown = host.group(1)
    if shown.startswith("www.") and len(shown) > 4:
        shown = shown[4:]
    if words == "":
        return shown
    return words if _names(words, shown) or _names(words, host.group(1)) else f"{words} ({shown})"


_MARKS = (
    (re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+"), ""),
    # A link's words hold no "[", and its address one level of brackets
    # ("Mars_(planet)") and no more: each "[" and "(" is then tried once,
    # not to the line's end (a long line of them would take seconds on the
    # event loop).
    (re.compile(r"(!?)\[([^\[\]\n]*)\]\(((?:[^()\n]|\([^()\n]*\))*)\)"), _link),
    (re.compile(r"\*\*(?=" + _S + r")([^*\n]*?" + _S + r")\*\*"), r"\1"),
    (re.compile(r"__(?=" + _S + r")([^_\n]*?" + _S + r")__"), r"\1"),
    # JavaScript's \w is ASCII only.
    (re.compile(r"(^|[^*A-Za-z0-9_])\*(?=" + _S + r")([^*\n]*?" + _S + r")\*(?![*A-Za-z0-9_])"), r"\1\2"),
)
# Where a code span waits while the marks around it go: its number between
# two characters of Unicode's private use area, which no reply holds.
_OPEN, _CLOSE = chr(0xE000), chr(0xE001)
_KEPT = re.compile(_OPEN + r"([0-9]+)" + _CLOSE)


def _unmark(line: str) -> str:
    for pattern, replacement in _MARKS:
        line = pattern.sub(replacement, line)
    return line


def _code_of(code: str) -> str:
    """A code span's words, a space of padding taken off each end when both
    ends have one and it isn't all spaces (`` `x` ``)."""
    return code[1:-1] if len(code) >= 2 and code[0] == " " and code[-1] == " " and code.strip(" ") else code


def _plain_line(line: str) -> str:
    """A line outside a fence as text (a line holding the private
    characters itself, which none does, has its marks taken off around the
    code instead)."""
    if _OPEN in line or _CLOSE in line:
        return _CODE.sub(lambda code: _code_of(code.group(2)), _unmark(line))
    kept: list[str] = []

    def keep(code: re.Match) -> str:
        kept.append(_code_of(code.group(2)))
        return f"{_OPEN}{len(kept) - 1}{_CLOSE}"

    return _KEPT.sub(lambda at: kept[int(at.group(1))], _unmark(_CODE.sub(keep, line)))


def plain(text: str) -> str:
    """`text` as the desk's bubble shows it: Markdown's marks taken off,
    the words, emoji and line breaks kept, and code as it was written.
    Done before _cut runs the lines together, since a fence or a heading
    is known by its line."""
    lines = text.split("\n")
    # The most backticks, and the most tildes, of any closing line from each
    # line on: a fence opens only where a line will close it.
    ticks = [0] * (len(lines) + 1)
    tildes = [0] * (len(lines) + 1)
    for i in range(len(lines) - 1, -1, -1):
        close = _CLOSER.fullmatch(lines[i])
        run = close.group(1) if close else ""
        ticks[i] = max(ticks[i + 1], len(run) if run.startswith("`") else 0)
        tildes[i] = max(tildes[i + 1], len(run) if run.startswith("~") else 0)
    # The open fence: its character, its length, and the column it opened
    # at. Indented, it is a list item's, and a line indented less (the next
    # item) ends the item and the fence with it.
    fence: tuple[str, int, int] | None = None
    out: list[str] = []
    for i, line in enumerate(lines):
        if fence:
            mark, length, column = fence
            close = _CLOSER.fullmatch(line)
            if close and close.group(1)[0] == mark and len(close.group(1)) >= length:
                fence = None
                continue
            if column == 0 or _BLANK.fullmatch(line) or len(line) - len(line.lstrip(" \t")) >= column:
                out.append(line)
                continue
            fence = None
        opener = _OPENER.fullmatch(line)
        if opener and not (opener.group(2)[0] == "`" and "`" in opener.group(3)):
            run = opener.group(2)
            if (ticks if run[0] == "`" else tildes)[i + 1] >= len(run):
                fence = (run[0], len(run), len(opener.group(1)))
            # A list item's marker stays; the fence's line goes.
            marker = opener.group(1).rstrip(" \t")
            if marker.strip(" \t"):
                out.append(marker)
            continue
        out.append(_plain_line(line))
    return "\n".join(out)


def _cut(text: str, limit: int) -> str:
    # Run together on JavaScript's white space, as the bubble trims it, so
    # what is nothing there (a BOM alone) is nothing here.
    text = " ".join(part for part in _SPACES.split(text) if part)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _cut_lines(text: str, limit: int) -> str:
    """`text` cut as _cut does it, but line by line, its empty ones left
    out."""
    text = "\n".join(line for line in (_cut(line, limit) for line in text.split("\n")) if line)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def generation(identity: str) -> int:
    """The identity's forgettings so far, for record_exchange's and
    leave_note's `since`."""
    return _FORGOTTEN.get(identity, 0)


def record_exchange(identity: str, asked: str, answered: str, mood: str | None,
                    since: int | None = None) -> DeskExchange | None:
    """The identity's last desk exchange is now this one, the last until now
    the first of the few before it; or nothing when
    nothing of the answer is left as plain text (an empty fence, an image
    alone: the bubble said nothing either, and the last stands), or when it
    has been forgotten since `since` (its generation when the turn began):
    that conversation is gone, and so is this."""
    said = plain(answered)
    answered, whole = _cut(said, ANSWERED_MAX_CHARS), _cut_lines(said, WHOLE_MAX_CHARS)
    if not answered:
        return None
    exchange = DeskExchange(asked=_cut(asked, ASKED_MAX_CHARS), answered=answered,
                            mood=mood, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with _DESK_LOCK:
        if since is not None and since != generation(identity):
            return None
        before = _LAST.get(identity)
        if before is not None:
            _EARLIER[identity] = [before, *_EARLIER.get(identity, [])][:EARLIER_KEPT]
        _LAST[identity] = exchange
        if whole != answered:
            _WHOLE[identity] = whole
        else:
            _WHOLE.pop(identity, None)
        _changed(identity)
    return exchange


class Forgotten(Exception):
    """The identity's desk was forgotten while the turn leaving a note on
    it was under way: that conversation is gone, and the note goes with it."""


def note_line(text: str) -> str:
    """`text` as his note says it: plain text (Markdown's marks off, as the
    exchange's answer), on one line, cut to NOTE_MAX_CHARS."""
    return _cut(plain(text), NOTE_MAX_CHARS)


def leave_note(identity: str, text: str, since: int | None = None) -> DeskNote | None:
    """The note on the identity's desk is now `text` (as note_line says it),
    left now; or, when nothing of it is left (an empty note), there is none.
    Returns the note now there. Raises Forgotten, and leaves the desk as it
    is, when it has been forgotten since `since` (its generation when the
    turn began)."""
    line = note_line(text)
    note = DeskNote(text=line, at=datetime.now(timezone.utc).isoformat(timespec="seconds")) if line else None
    with _DESK_LOCK:
        if since is not None and since != generation(identity):
            raise Forgotten(identity)
        if note is not None:
            _NOTES[identity] = note
        elif _NOTES.pop(identity, None) is None:
            return None
        _changed(identity)
    return note


def note_of(identity: str) -> DeskNote | None:
    """The note on the identity's desk, if any."""
    return _NOTES.get(identity)


def desk_payload(identity: str) -> DeskPayload:
    return DeskPayload(last=_LAST.get(identity), note=_NOTES.get(identity), whole=_WHOLE.get(identity),
                       earlier=_EARLIER.get(identity))


def forget(identity: str) -> None:
    """The identity's desk exchanges and note gone (its conversation
    forgotten), and any turn under way for it leaves neither behind."""
    with _DESK_LOCK:
        _FORGOTTEN[identity] = generation(identity) + 1
        had_last = _LAST.pop(identity, None) is not None
        _WHOLE.pop(identity, None)
        _EARLIER.pop(identity, None)
        had_note = _NOTES.pop(identity, None) is not None
        if had_last or had_note:
            _changed(identity)


# ── his reminders, and the day's card ─────────────────────────────────────────

def _bell(bell: bells.Bell | None) -> BellPayload | None:
    if bell is None:
        return None
    from scheduler import unstamped         # apscheduler and discord at import
    return BellPayload(at=bell.at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                       words=_cut(plain(unstamped(bell.words)), BELL_MAX_CHARS) or "A reminder", again=bell.again)


def bells_payload(identity: str, schedules) -> BellsPayload:
    """What `schedules` (the brain's ScheduleManager) has for `identity`.
    Not for the event loop."""
    return BellsPayload(next=_bell(schedules.next_bell(identity)), last=_bell(bells.last(identity)))


def _to_midnight() -> float:
    return max(0.0, oracle.next_at(oracle.today()) - time.time())


@functools.lru_cache(maxsize=2)
def _picture(name: str) -> str:
    from PIL import Image
    with Image.open(Path(__file__).resolve().parent / "discord_art/oracle" / f"{name}.webp") as whole:
        small = whole.convert("RGB").resize((OMEN_WIDTH, round(whole.height * OMEN_WIDTH / whole.width)), Image.Resampling.LANCZOS)
    kept = io.BytesIO()
    small.save(kept, "WEBP", quality=82, method=6)
    return base64.b64encode(kept.getvalue()).decode("ascii")


def omen_payload(identity: str) -> OmenPayload:
    """Today's card of `identity`, which /oracle deals them too. Not for the
    event loop."""
    day = oracle.today()
    dealt = oracle.of_the_day(identity, day)
    return OmenPayload(day=day.isoformat(), number=dealt.card.number, name=dealt.card.name, reversed=dealt.reversed,
                       says=dealt.says, picture=_picture(dealt.card.file))


async def widget(name: str, identity: str, schedules=None):
    """Widget `name` for a desk of `identity` now, as (payload, ttl_s), or
    None when there is none to give (no weather to be had). `schedules` is
    the brain's ScheduleManager, once there is one."""
    if name == "clock":
        return clock_payload(), TTL_S["clock"]
    if name == "weather":
        weather = await WEATHER.get()
        return None if weather is None else (weather, WEATHER.ttl_left())
    if name == "desk":
        return desk_payload(identity), TTL_S["desk"]
    if name in OWNERS and fed_to(name, identity):
        glance = google_mcp.GLANCES[name]
        if not glance.loaded():
            return None
        # On a thread: a look waits on Google (and on any other call).
        payload = await asyncio.to_thread(glance.get)
        return None if payload is None else (payload, glance.ttl_left())
    if name == "bells" and schedules is not None:
        return await asyncio.to_thread(bells_payload, identity, schedules), TTL_S["bells"]
    if name == "omen":
        return await asyncio.to_thread(omen_payload, identity), max(1, int(_to_midnight()))
    if name == "tyria" and gw2_card.fed():
        payload = await asyncio.to_thread(gw2_card.get, identity)
        return None if payload is None else (payload, gw2_card.ttl_left(identity))
    return None
