"""The desktop companion's wire protocol: every frame /companion carries.

plans/14-desktop-companion-build.md § 2 specifies it, and this module is its
source of truth. companion_api speaks it, and the desktop app's TypeScript is
generated from it (scripts/gen_protocol_ts.py, held to it by
tests/test_gen_protocol_ts.py), so the two ends cannot drift apart unnoticed.

Text frames are UTF-8 JSON objects with a `type`. Binary frames carry audio
only (Phase 2) and are always followed by an `audio_end`. The version is
negotiated in hello/welcome.

Where this differs from the plan's sketch, and why:

- ping and pong go both ways. The server pings and the client mirrors it
  (§ 2.2), so each side must accept both; the sketch had ping only from the
  client and pong only from the server.
- A turn_id is 1 to 64 of [A-Za-z0-9_-], room for a UUID. Every frame of a
  turn echoes it back, so it is bounded here rather than echoed at any size.
- Say.text is stripped before its length is checked: whitespace is not a
  question.
- Done.images are data: URLs (see Done).
- mood (PR 11, the owner's Q3 call: inline tags) is a frame of its own, which
  the plan named only as "state-adjacent".
- Subscribe names at most WIDGETS_MAX widgets, and a name the server doesn't
  feed is let be rather than refused (a newer desk may ask for more). Each
  widget's payload has a model of its own (WIDGET_PAYLOADS), generated to
  TypeScript; the Widget frame carries it as an object. ttl_s 0 means it
  holds until the next (PR 14).
- Each subscribe is answered with fed (PR 17): the widgets of those asked
  for that the server feeds this client, so a desk lets go of any other it
  was fed before (the owner's agenda and inbox, once Google is off or the
  desk is someone else's). A client that doesn't know the frame ignores it.
- A progress may name the act its tool is (plan 18 M5), so the desk needn't
  read the notice to guess. There is no cap for it: an older desk refuses a
  welcome whose caps it doesn't know, but lets an unknown field be. A brain
  from before the fields sends neither, so TypeScript has them optional
  (gen_protocol_ts's ADDED); and an act is any string there, since a desk
  that refused a later brain's new one would lose the notice with it.
- gw2 and gw2_said (plan 15 G8) are Settings › About you's: register a
  key, see the one held, or forget it, answered under the same ask_id.
  They are not turns: nothing reaches the model, the history or a desk's
  card. A key is at most GW2_KEY_MAX characters (72, and white space a
  paste brings) and comes only with register; it is never logged, since
  a refusal's reason never quotes the input (_reason). A malformed gw2
  is refused under its ask_id (as a broken say is under its turn_id), so
  the desk can tell which request it was; a brain older than G8 refuses
  it with no id, and a desk takes that, or no answer, as "no Guild Wars 2
  form here".
- A reminder set at the desk is kept by the brain until it has been shown
  (plan 22), and a desk may hold one back for hours, so it says `shown` once
  one has been up. Each side tells the other it can by a field an older one
  lets be, not a cap, which it would refuse: a hello's tells_shown, and a
  reminder's once, without which a desk sends nothing.
- A say may ask to be answered aloud (`speak`, plan 22's R32), as a clip is
  without asking: a field too, which a brain from before it lets be, and
  answers in writing alone.
- An stt_failed says whether nothing was heard in the clip (`silent`, plan
  22's R32) or the transcriber failed: only the first may be the
  microphone's doing, and a desk that hardly heard the clip itself says so.
- A turn that was stopped says what it had done by then (`by_then`, plan
  27): it is in its text too, which a desk doesn't show after Never mind.

- afresh and afresh_said (plan 27) are Settings › About you's as well: the
  desk's conversation is deleted, and a new one begins. Asked and answered as
  a gw2 is, an older brain's refusal included.
- banner and banner_said (plan 28) are Settings › Discord's: his banner on
  Discord, seen, put up and taken down. Asked and answered the same way.
- plex and plex_said (plan 29) are Settings › Plex's, asked and answered the
  same way too: how the Plex server by the brain stands, his sign-in to it,
  the owner's libraries, and who may ask him for a film in which server. What
  each action takes is PLEX_NEEDS, and nothing more may come with it. An
  answer says how things stand after it, in the part it is about: the server,
  Discord, or the cinema.
- cinema (plan 29, C24) is the desk's word to the brain, answered by nothing:
  the cinema it runs on this PC, where that answers, the word they know each
  other by, and how its door stands; sent again as that changes. It goes only
  to a brain whose welcome says takes_cinema, a field an older desk lets be:
  the owner's own brain, on the same PC.

Most models are declared ahead of the server code that sends or reads them,
so the generated types are whole from the start. Which frames the server
handles today is companion_api's business, not this module's.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError, model_validator

PROTOCOL_VERSION = 1

# The codes the server closes a session with (§ 2.2), here so the desktop's
# TypeScript has them too: companion_api closes with them, and the client
# tells a refusal it must not retry (a wrong token, an unsupported version,
# a hello it can't read) from a reason to try again (full, gone quiet).
CLOSE_GONE_QUIET = 4000
CLOSE_BAD_FRAME = 4400
CLOSE_BAD_TOKEN = 4401
CLOSE_NO_HELLO = 4408
CLOSE_FULL = 4409
CLOSE_UNSUPPORTED = 4426

# The client's id becomes the canonical identity "desktop-<id>", so it is
# held to a charset canonical_user_id keeps intact.
ClientId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")]
TurnId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Cap = Literal["text", "audio-in", "audio-out", "speak-local", "vrm", "widgets"]
TurnState = Literal["listening", "transcribing", "thinking", "speaking", "idle"]
ErrorCode = Literal["busy", "bad_frame", "turn_failed", "stt_failed", "not_allowed", "internal"]
# His mood, as the model's leading [mood:…] tag names it (mood_tags.py).
MoodName = Literal["dry", "pleased", "alarmed", "weary"]
# What he does on the desk while a tool works (plan 18's table of acts): every
# act a Progress of this version's may name.
ToolAct = Literal["read", "write", "watch", "conjure", "snap", "place"]
# The most widgets one subscribe may name.
WIDGETS_MAX = 8
# What Settings › About you asks of the brain about Guild Wars 2 (G8).
Gw2Action = Literal["register", "status", "forget"]
# What is done with his banner on Discord (plan 28).
BannerAction = Literal["status", "put_up", "take_down"]
# What Settings › Plex asks (plan 29): the first eight are about the server and
# answered with a PlexState, the next about his servers on Discord and answered
# with PlexPlaces, and the last three about the cinema and answered with a
# PlexCinema.
PlexAction = Literal["status", "sign_in", "stop_sign_in", "sign_out", "add_library", "scan", "show", "hide",
                     "places", "place", "find", "allow", "remove", "cinema", "end_evening", "drop_film"]
PlexKind = Literal["films", "shows"]
# Whether the cinema's door is open.
CinemaDoor = Literal["shut", "opening", "open", "failed"]
# Who may ask in a server: nobody, those named, or everybody.
PlexWho = Literal["off", "named", "everyone"]
# A GW2 key is 72 characters; a paste may bring white space with it (as
# Discord's form allows).
GW2_KEY_MAX = 100


# ── client → server ──────────────────────────────────────────────────────────

class ClientInfo(BaseModel):
    id: ClientId
    name: str = Field(max_length=64)      # the machine's name, e.g. "Nick's PC"
    caps: list[Cap]


class Hello(BaseModel):
    type: Literal["hello"] = "hello"
    protocol: int = PROTOCOL_VERSION
    token: str
    client: ClientInfo
    tells_shown: bool = False             # it will answer a `once` reminder with `shown`


class Say(BaseModel):
    type: Literal["say"] = "say"
    turn_id: TurnId
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
    speak: bool = False                   # answered aloud as well, as a clip is


class AudioEnd(BaseModel):
    """Follows one or more binary frames of audio (Phase 2)."""
    type: Literal["audio_end"] = "audio_end"
    turn_id: TurnId
    sample_rate: int = 16000
    channels: int = 1
    format: Literal["pcm16"] = "pcm16"


class Cancel(BaseModel):
    type: Literal["cancel"] = "cancel"
    turn_id: TurnId


class Subscribe(BaseModel):
    """The widgets the client wants fed, replacing any it asked for before;
    none stops the feed. A name the server doesn't feed is let be."""
    type: Literal["subscribe"] = "subscribe"
    widgets: list[str] = Field(max_length=WIDGETS_MAX)


class Shown(BaseModel):
    """A `once` reminder has been up in his bubble long enough to be read
    (plan 22), so the brain need keep it no longer."""
    type: Literal["shown"] = "shown"
    schedule_id: str = Field(max_length=64)


class Gw2(BaseModel):
    """Settings › About you (G8): register `key` (register only, and
    then required), or see or forget the key held for this desk's
    identity. Answered by a gw2_said with the same ask_id."""
    type: Literal["gw2"] = "gw2"
    ask_id: TurnId
    action: Gw2Action
    key: str | None = Field(default=None, max_length=GW2_KEY_MAX)

    @model_validator(mode="after")
    def _key_with_register_only(self) -> "Gw2":
        if (self.action == "register") != (self.key is not None):
            raise ValueError("a key comes with register, and only with register")
        return self


class Afresh(BaseModel):
    """Settings › About you: delete this desk's conversation, so that the
    next turn begins a new one. What he is saying is stopped first. Answered
    by an afresh_said with the same ask_id."""
    type: Literal["afresh"] = "afresh"
    ask_id: TurnId


class BannerAsk(BaseModel):
    """Settings › Discord (F23): see his banner, him with tonight's moon, put
    it up on his Discord profile, or take it down again. Answered by a
    banner_said with the same ask_id."""
    type: Literal["banner"] = "banner"
    ask_id: TurnId
    action: BannerAction


# What each action comes with, and has to.
PLEX_NEEDS: dict[str, tuple[str, ...]] = {
    "add_library": ("kind", "folder"), "scan": ("library",), "show": ("library",), "hide": ("library",),
    "place": ("place", "who"), "find": ("place", "words"), "allow": ("place", "person"), "remove": ("place", "person"),
    "end_evening": ("evening",), "drop_film": ("evening",)}


class PlexAsk(BaseModel):
    """Settings › Plex (plan 29): how it stands, or something done about it,
    with what PLEX_NEEDS says. `folder` is one on the brain's own PC,
    `library` Plex's number for one, `place` a Discord server's, `person` an
    account there, `words` the beginning of somebody's name, and `evening` the
    cinema's own name for an evening or a film. Answered by a plex_said with
    the same ask_id."""
    type: Literal["plex"] = "plex"
    ask_id: TurnId
    action: PlexAction
    kind: PlexKind | None = None
    folder: str | None = Field(default=None, min_length=1, max_length=1000)
    library: str | None = Field(default=None, pattern=r"^[0-9]{1,18}$")
    place: str | None = Field(default=None, pattern=r"^[0-9]{1,20}$")
    who: PlexWho | None = None
    words: str | None = Field(default=None, min_length=1, max_length=100)
    person: str | None = Field(default=None, pattern=r"^discord-[0-9]{1,20}$")
    evening: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")

    @model_validator(mode="after")
    def _with_what_it_needs(self) -> "PlexAsk":
        given = {name for name in type(self).model_fields if getattr(self, name) is not None} - {"type", "ask_id", "action"}
        if given != set(PLEX_NEEDS.get(self.action, ())):
            raise ValueError("an action comes with what it needs, and nothing else")
        return self


class CinemaHere(BaseModel):
    """The cinema this desk runs, as it stands (plan 29, C24). It answers
    him at `port` of this PC's own address, and they know each other by
    `word`: 0 and "" while there is none. `address` is what its links begin
    with, "" while it has no name. `wants` is what has to be seen to before an
    evening can be opened, and `why` what keeps the door shut though one is on:
    each in words for the owner, "" for nothing. `line` is what the owner's
    line sends, in Mbps, and `disk` the most its films may take, in GB, where
    the owner has said so."""
    type: Literal["cinema"] = "cinema"
    port: int = Field(ge=0, le=65535)
    word: str = Field(pattern=r"^([0-9a-f]{64})?$", repr=False)
    address: str = Field(pattern=r"^(https://[a-z0-9.-]{1,253})?$")
    door: CinemaDoor
    wants: str = Field(max_length=300)
    why: str = Field(max_length=300)
    line: int | None = Field(default=None, ge=1, le=100_000)
    disk: int | None = Field(default=None, ge=1, le=100_000)


class Ping(BaseModel):
    """Either side; the other answers with a Pong carrying the same t."""
    type: Literal["ping"] = "ping"
    t: int


class Pong(BaseModel):
    type: Literal["pong"] = "pong"
    t: int


# ── server → client ──────────────────────────────────────────────────────────

class Welcome(BaseModel):
    type: Literal["welcome"] = "welcome"
    protocol: int
    identity: str
    display_name: str
    server_caps: list[Cap]
    thread_id: str
    takes_cinema: bool = False            # it wants to hear of the cinema this desk runs


class State(BaseModel):
    type: Literal["state"] = "state"
    turn_id: str
    state: TurnState


class Stt(BaseModel):
    """Phase 2: what was heard."""
    type: Literal["stt"] = "stt"
    turn_id: str
    text: str


class Token(BaseModel):
    type: Literal["token"] = "token"
    turn_id: str
    delta: str
    # A new answer segment begins (the model narrated, called a tool and began
    # again): the client clears what it has shown of this turn.
    restart: bool = False


class Mood(BaseModel):
    """His mood for the reply that follows, from the tag the model began it
    with (taken off the tokens, the speech and done's text). Sent before the
    first token of the part of the reply it heads; a reply in several parts
    (the model wrote, called a tool, wrote again) may name one per part, and
    the newest stands; a part that is only a tag tells its mood as the next
    part begins. Always before the turn's done or error. A reply that names
    none sends none."""
    type: Literal["mood"] = "mood"
    turn_id: str
    mood: MoodName


class Progress(BaseModel):
    """A tool's notice, in his words, sent as the turn first calls it, and not
    for its later calls; the call may yet refuse or fail. `act` is what he
    does meanwhile, from the tool itself (mister_fritz.TOOL_ACTS): a ToolAct,
    or null for a tool that has none. A desk takes one it doesn't know as
    none. `card` names the widget a `place` changes."""
    type: Literal["progress"] = "progress"
    turn_id: str
    text: str
    act: str | None = None
    card: str | None = None


class Speech(BaseModel):
    """Phase 2, brain-side TTS: one sentence of audio."""
    type: Literal["speech"] = "speech"
    turn_id: str
    seq: int
    mime: Literal["audio/wav"] = "audio/wav"
    b64: str
    final: bool


class Speak(BaseModel):
    """Phase 2, body-side TTS: one sentence for the client to synthesise."""
    type: Literal["speak"] = "speak"
    turn_id: str
    seq: int
    text: str
    final: bool


class Done(BaseModel):
    """A turn's end. `text` is the whole reply, which supersedes the tokens.

    `images` are data: URLs (data:image/png;base64,...), so the client needs
    nothing but this socket to show them, on this machine or another.

    `by_then`: of a turn that was stopped, what it had done that stands (a
    reminder set, say), in his words; "" for nothing.
    """
    type: Literal["done"] = "done"
    turn_id: str
    text: str
    images: list[str] = Field(default_factory=list)
    interrupted: bool = False
    by_then: str = ""


class Error(BaseModel):
    """`text` is Fritz's own words, fit to show; never a raw exception.
    `silent`: nothing was said in the clip, as far as the transcriber heard."""
    type: Literal["error"] = "error"
    turn_id: str | None = None
    code: ErrorCode
    text: str
    silent: bool = False


class Widget(BaseModel):
    """One widget's news: `payload` is its payload model's (WidgetPayloads
    in TypeScript), as an object. It holds for `ttl_s` more seconds (0:
    until the next), so a desk can tell a stale one."""
    type: Literal["widget"] = "widget"
    name: str
    payload: dict
    ttl_s: int


class Fed(BaseModel):
    """In answer to each subscribe, before any widget of it (PR 17): the
    widgets of those asked for that the server feeds this client, in the
    order asked. Any other it was fed before, it won't be: the owner's
    agenda and inbox to a desk not the owner's or with Google off, or a
    widget this server doesn't feed."""
    type: Literal["fed"] = "fed"
    widgets: list[str]


class Gw2Said(BaseModel):
    """The brain's answer to a gw2, in Fritz's words, fit to show: what it
    kept or refused, the key it holds (only its last four characters), or
    what it deleted. `enabled` is whether Guild Wars 2 is on there; `held`,
    whether it keeps a key for this identity now (null when it couldn't
    tell)."""
    type: Literal["gw2_said"] = "gw2_said"
    ask_id: str
    text: str
    enabled: bool
    held: bool | None


class AfreshSaid(BaseModel):
    """The brain's answer to an afresh, in words fit to show, and whether the
    conversation is gone."""
    type: Literal["afresh_said"] = "afresh_said"
    ask_id: str
    text: str
    done: bool


class BannerSaid(BaseModel):
    """The brain's answer to a banner: his words, fit to show; the picture
    itself, a PNG in base64; and whether it is up (null where there is
    nothing to be done about it from this desk)."""
    type: Literal["banner_said"] = "banner_said"
    ask_id: str
    text: str
    up: bool | None
    picture: str


class PlexLibrary(BaseModel):
    """One of the Plex server's libraries of films or shows. `titles` is how
    many it has (null when Plex wouldn't say), `unmatched` how many of those
    Plex couldn't tell what they are, `called` the first few of them, and
    `shown` whether he may show what is in it."""
    key: str
    name: str
    kind: PlexKind
    folders: list[str]
    titles: int | None
    unmatched: int
    called: list[str]
    scanning: bool
    shown: bool


class PlexState(BaseModel):
    """How the Plex server by the brain stands. With `enabled` false
    (PLEX_ENABLED) nothing is asked of it, and the rest says nothing.
    `beside`: the server is on the brain's own PC, and can be given a folder
    there. `server` is "away" when it doesn't answer and "unclaimed" while it has no
    owner; `why`, what is in the way, in his words, "" for nothing; `sign_in`,
    whether he is let in, or waits for his owner to do so at `page`, on Plex's
    site. The rest is known once he is in: whose the server is, whether that
    account has a Plex Pass, whether plex.tv says it can be reached from
    outside, a version newer than its own, and while there is one, how many
    are watching something (null when it doesn't say): putting it in breaks
    that off."""
    enabled: bool
    beside: bool
    server: Literal["up", "unclaimed", "away"]
    version: str
    why: str
    sign_in: Literal["out", "waiting", "in"]
    page: str
    account: str
    plex_pass: bool
    open_outside: bool
    newer: str
    watching: int | None
    libraries: list[PlexLibrary]


class PlexPerson(BaseModel):
    """An account on Discord, as `person` names it. `name` is what they are
    called in that server, "" when he can't find them there."""
    person: str
    name: str
    handle: str


class PlexPlace(BaseModel):
    """A Discord server he is in, who may ask for films there, and those
    named, whether or not it is by name just now."""
    place: str
    name: str
    who: PlexWho
    people: list[PlexPerson]


class CinemaEvening(BaseModel):
    """An evening that is on: what is shown, until when (in seconds since
    1970), how many have come in and how much was sent."""
    evening: str
    name: str
    until: int
    came: int
    served: int


class CinemaFilm(BaseModel):
    """A film that is cut, or being cut: how much of the disk it takes in
    bytes, how far it is from 0 to 1, and whether an evening shows it.
    `broken`: some of it couldn't be cut."""
    evening: str
    name: str
    size: int
    done: float
    broken: bool
    shown: bool


class CinemaLast(BaseModel):
    """The last evening there was: when it ended, how many came and how much
    was sent, null where the cinema was gone before it could say."""
    at: int
    came: int | None
    served: int | None


class PlexCinema(BaseModel):
    """The cinema as the brain finds it. `there`: it answers him. `back` is
    the address Discord sends people back to after its sign-in, "" while the
    links have no name, and `known` whether his application there has it: null
    where he couldn't tell."""
    there: bool
    evenings: list[CinemaEvening]
    films: list[CinemaFilm]
    last: CinemaLast | None
    back: str
    known: bool | None


class PlexSaid(BaseModel):
    """The brain's answer to a plex: his words on what was asked, "" for none,
    and whether it was done; then how things stand after it: `state`, `places`
    or `cinema` (null for the other parts, and where he couldn't tell); and to
    a find, the `people` it found."""
    type: Literal["plex_said"] = "plex_said"
    ask_id: str
    text: str
    done: bool
    state: PlexState | None
    places: list[PlexPlace] | None
    people: list[PlexPerson] | None
    cinema: PlexCinema | None = None


# ── widget payloads (PR 14) ──────────────────────────────────────────────────

class ClockPayload(BaseModel):
    """The brain's time: `now` in ISO 8601, to the millisecond, with its
    zone's offset, and the zone's IANA name (SCHEDULE_TIMEZONE). The desk
    keeps it between, turning the minutes itself."""
    now: str
    zone: str


class WeatherHour(BaseModel):
    """One hour of the forecast: `at`, ISO 8601 with the place's offset, the
    temperature then, and the WMO code and the `chance` of rain or snow, in
    percent (null when it isn't known), of the hour BEFORE it."""
    at: str
    temperature: float
    chance: int | None
    code: int


class WeatherDay(BaseModel):
    """One day of the forecast, the place's own: its date, how warm and how
    cold it gets, the worst WMO code of it, and the most the `chance` of rain
    or snow comes to, in percent (null when it isn't known)."""
    day: str
    high: float
    low: float
    chance: int | None
    code: int


class WeatherPayload(BaseModel):
    """Now and today at the brain's WEATHER_LATITUDE and WEATHER_LONGITUDE,
    from Open-Meteo. `code` is the WMO weather code and `summary` its words;
    `observed_at` is Open-Meteo's time for `now`, ISO 8601 with the place's
    offset. `place` is what the place is called, as WEATHER_PLACE names it
    ("Paris, Île-de-France, France") or "Murfreesboro, Tennessee" for the
    default place, null when it has no name; an older brain leaves it out.

    And for the study's own sky (plan 28, F2), which an older brain leaves
    out too: `latitude` and `longitude` to the nearest degree, enough for
    where the sun and moon stand, and `cloud`, how much of the sky it covers,
    in percent. Never when the sun rises or sets there: a few days of that,
    to the minute, place a town far nearer than a degree does. The desk works
    its own out from the degree.

    `hours` are the forecast's next ones (plan 28, F10), from the hour under
    way: null when Open-Meteo sent none that can be read, and an older brain
    leaves them out. `days` are its next ones, from today, for the card
    opened: null and left out as those are."""
    temperature: float
    feels_like: float
    high: float
    low: float
    unit: Literal["F", "C"]
    code: int
    summary: str
    wind: float
    wind_unit: Literal["mph", "km/h"]
    is_day: bool
    observed_at: str
    place: str | None = None
    latitude: int | None = None
    longitude: int | None = None
    cloud: int | None = None
    hours: list[WeatherHour] | None = None
    days: list[WeatherDay] | None = None


class DeskExchange(BaseModel):
    """One question and its answer (as plain text, Markdown's marks taken
    off), each cut to its first few hundred characters, his mood for it,
    and when it ended (ISO 8601, UTC)."""
    asked: str
    answered: str
    mood: MoodName | None
    at: str


class DeskNote(BaseModel):
    """A note he left himself on the desk (the owner's desk_note tool): one
    line of plain text, cut to its first eighty or so characters, and when
    he left it (ISO 8601, UTC)."""
    text: str
    at: str


class DeskPayload(BaseModel):
    """His desk: the last exchange at a desk of this identity since the
    brain started, or none yet; and the note he left himself there, or
    none. For the card opened, which an older brain leaves out: `whole` is the
    last answer line by line and to its first thousand or so characters, null
    where that says no more than `answered`; and `earlier` the few exchanges
    before the last, the newest first, null for none."""
    last: DeskExchange | None
    note: DeskNote | None
    whole: str | None = None
    earlier: list[DeskExchange] | None = None


class AgendaEvent(BaseModel):
    """One event on the owner's calendar: its title (cut to its first
    eighty or so characters), and its start and end, ISO 8601: a time with
    its offset, or a date for an all-day event (`all_day`), whose end is the
    day after its last."""
    title: str
    start: str
    end: str
    all_day: bool


class AgendaPayload(BaseModel):
    """The rest of today on the owner's primary calendar (PR 17): from the
    brain's now (an event under way too) to midnight in its zone, on `day`
    (YYYY-MM-DD there); the first few events in order, and whether there
    are `more` after them. `read_at` is when it was read (ISO 8601, UTC),
    which a look that fails sends again as it was; an older brain leaves it
    out. Fed to the owner's desks alone.

    For the card opened, which an older brain leaves out too: `coming` is what
    follows those events, in order, today's and then the next six days', and
    `coming_more` whether there are more in those days than it has."""
    day: str
    events: list[AgendaEvent]
    more: bool
    read_at: str | None = None
    coming: list[AgendaEvent] | None = None
    coming_more: bool | None = None


class InboxMail(BaseModel):
    """One unread mail: who it says it is from (a name, or the address where
    it gives none; empty when it couldn't be read), its subject, cut as the
    inbox's, and when it says it was sent (ISO 8601, UTC), null when that
    can't be read."""
    sender: str
    subject: str
    at: str | None


class InboxPayload(BaseModel):
    """The owner's unread mail in their inbox (PR 17): how many, counted to
    twenty-five (`more`: that many or more), and the newest few subjects,
    newest first, each cut to its first eighty or so characters. `read_at`
    is when it was read, as the agenda's. `mail` is the newest ten, those few
    among them, for the card opened; an older brain leaves it out. Fed to the
    owner's desks alone."""
    unread: int
    more: bool
    subjects: list[str]
    read_at: str | None = None
    mail: list[InboxMail] | None = None


class BellPayload(BaseModel):
    """A reminder: when it is for, or, of the last, when it came (UTC, to the
    second), its words, or what a schedule was called, on one short line, and
    whether it comes `again`."""
    at: str
    words: str
    again: bool


class BellsPayload(BaseModel):
    """What he will remind this desk's identity of `next`, wherever it is to
    come, and the `last` that came since the brain started, unless it was
    answered on Discord (plan 28, F14). Sent as either changes."""
    next: BellPayload | None
    last: BellPayload | None


class OmenPayload(BaseModel):
    """The identity's card of the `day` (the brain's own, a date), which is
    the one /oracle deals them on Discord: its `number` in Roman numerals (0
    for the Fool), its name, what it says as it lies, and its `picture` the
    right way up, a small WebP in base64 (plan 28, F14)."""
    day: str
    number: str
    name: str
    reversed: bool
    says: str
    picture: str


class TyriaObjective(BaseModel):
    """One of the Wizard's Vault's objectives, by the game's own name for it:
    `now` of the `of` it wants (both 0 where the game doesn't say), whether it
    is `claimed`, and its `track` ("PvE", "PvP", "WvW")."""
    title: str
    track: str | None
    now: int
    of: int
    claimed: bool


class TyriaWeek(BaseModel):
    """How far the week's vault is, as the day's in TyriaPayload, and when the
    week ends there (UTC). No objectives: they haven't logged in since it
    began, so the game doesn't say what they are."""
    done: int
    of: int
    claimed: bool
    resets_at: str
    objectives: list[TyriaObjective]


class TyriaPayload(BaseModel):
    """How far the identity's Guild Wars 2 day is (plan 28, F14): `done` of
    the `of` objectives the day's Wizard's Vault wants for its reward, and
    whether that is `claimed`; and when the day resets (UTC). `why`, where he
    can't look: there is no `key` he can use, it lacks the `permission`, or
    ArenaNet has `refused` it lately. `read_at` is when he looked. `gold` is
    what kind each legendary in the account's armory is ("greatsword", "ring"),
    for its mark in the study; None while he doesn't know. `daily` is the
    day's objectives, for the card opened (none, as a TyriaWeek's, until they
    log in), and `week` the week's vault; None where they couldn't be read."""
    done: int
    of: int
    claimed: bool
    why: Literal["key", "permission", "refused"] | None
    resets_at: str
    read_at: str
    gold: list[str] | None = None
    daily: list[TyriaObjective] | None = None
    week: TyriaWeek | None = None


WIDGET_PAYLOADS: dict[str, type[BaseModel]] = {
    "clock": ClockPayload,
    "weather": WeatherPayload,
    "desk": DeskPayload,
    "agenda": AgendaPayload,
    "inbox": InboxPayload,
    "bells": BellsPayload,
    "omen": OmenPayload,
    "tyria": TyriaPayload,
}


class Reminder(BaseModel):
    """A schedule of this desk's identity has fired (PR 14): its 8-character
    id (the one /schedule list shows, or the one Fritz gave for a one-shot
    reminder) and what Fritz said, also posted to its Discord channel when it
    has one. `once` is one set at the desk (plan 22), kept until the desk
    answers `shown`: until then it is sent again on each new connection."""
    type: Literal["reminder"] = "reminder"
    schedule_id: str
    text: str
    once: bool = False


ClientFrame = Annotated[Union[Hello, Say, AudioEnd, Cancel, Subscribe, Shown, Gw2, Afresh, BannerAsk, PlexAsk, CinemaHere, Ping, Pong],
                        Field(discriminator="type")]
ServerFrame = Annotated[Union[Welcome, State, Stt, Token, Mood, Progress, Speech, Speak, Done,
                              Error, Widget, Fed, Reminder, Gw2Said, AfreshSaid, BannerSaid, PlexSaid, Ping, Pong],
                        Field(discriminator="type")]

_CLIENT_FRAME: TypeAdapter = TypeAdapter(ClientFrame)
_SERVER_FRAME: TypeAdapter = TypeAdapter(ServerFrame)
_TURN_ID: TypeAdapter = TypeAdapter(TurnId)


class BadFrame(ValueError):
    """A text frame that is not a client frame.

    The message says briefly what was wrong, for the server's log. `turn_id`
    is the frame's own, when it named a well-formed one, so a broken `say` can
    still be answered under the turn the client is waiting on.
    """

    def __init__(self, reason: str, turn_id: str | None = None):
        super().__init__(reason)
        self.turn_id = turn_id


def parse_client_frame(
        raw: str | bytes) -> Hello | Say | AudioEnd | Cancel | Subscribe | Shown | Gw2 | Afresh | BannerAsk | PlexAsk | CinemaHere | Ping | Pong:
    """One client frame from its JSON, or BadFrame."""
    try:
        return _CLIENT_FRAME.validate_json(raw)
    except ValidationError as e:
        raise BadFrame(_reason(e), _turn_id_of(raw)) from None


def parse_server_frame(raw: str | bytes):
    """One server frame from its JSON. For tests and tools: the server builds
    its frames from the models and never parses them."""
    return _SERVER_FRAME.validate_json(raw)


def _reason(error: ValidationError) -> str:
    first = error.errors(include_input=False, include_url=False)[0]
    where = ".".join(str(part) for part in first.get("loc", ())) or "frame"
    more = f" (and {error.error_count() - 1} more)" if error.error_count() > 1 else ""
    return f"{where}: {first.get('msg', 'invalid')}{more}"[:300]


def _turn_id_of(raw: str | bytes) -> str | None:
    """The frame's own turn_id when well formed; the ask_id of a gw2, an
    afresh, a banner or a plex stands in for it."""
    try:
        obj = json.loads(raw)
        candidate = obj.get("ask_id") if obj.get("type") in ("gw2", "afresh", "banner", "plex") else obj.get("turn_id")
        return _TURN_ID.validate_python(candidate, strict=True)
    except (ValueError, TypeError, AttributeError, RecursionError, ValidationError):
        return None
