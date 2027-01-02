"""/companion: the WebSocket the desktop app talks to (plan 14, PR 1).

One connection is one session: a `hello` naming the client and carrying
COMPANION_TOKEN, then text turns streamed back as the model writes them. The
frames are companion_protocol's. The rules are
plans/14-desktop-companion-build.md § 2.2:

- The first frame is a hello, within HELLO_TIMEOUT_S, or the socket is
  closed: 4408 if nothing came, 4400 if something else did, 4401 for a wrong
  token, 4426 for a protocol version this server does not speak (even when
  its hello has fields this version cannot read), and 4409 when
  COMPANION_MAX_CLIENTS sessions are already open.
- One turn at a time per session. A `say` while one runs is answered `busy`
  under the new turn_id. Barge-in is a `cancel` and a new `say` in one go: a
  say that arrives once the running turn is cancelled waits for it to end,
  then starts (done and idle for the old turn, then thinking for the new).
  One say waits so; another is busy. A cancel naming the waiting say drops it.
- Every turn the server accepts ends in exactly one `done` or one `error`
  with its turn_id, after every token of it, and then `state idle`.
- The server pings every PING_EVERY_S and closes with 4000 once two pings go
  unanswered. A client's ping is answered with a pong.
- A text frame longer than MAX_TEXT_FRAME_CHARS is refused unread: 4400
  before the hello, bad_frame after it, under the turn it names if that is in
  its first or last KiB. uvicorn closes with 1009 on any frame over its
  ws_max_size (admin_panel.server_config).

The token is the only gate. The admin panel's Basic auth, CSP and same-origin
checks are HTTP middleware, which a WebSocket passes straight through
(tests/test_companion_api.py holds that premise), so nothing else stands in
front of this route.

Identity: the client's id becomes `desktop-<id>`, which IDENTITY_LINKS may link
one hop to another identity, the owner's Discord one say, whose memories,
profile and name then follow. No turn here is checked for an admin's rights,
but the owner's turns are offered the owner's tools (desk_note: see
mister_fritz._per_user_tools), and the id is the client's own claim, so
whoever holds the token can be any desk, and a desk linked to the owner is
the owner.
The desk keeps a thread of its own, `<identity>#desktop`, whatever
THREADS_PER_CHANNEL says (plan 14, Q7).

Threads: a turn runs on bot_adapters' bounded pool, as Discord's do. The
agent's callbacks fire on that pool thread and hand frames to the event loop,
and each session's one sender task writes every frame in the order it was
queued, so nothing is sent from two places at once.

Audio (PR 9): the welcome offers `audio-in` once faster-whisper is
installed (the [voice] extra); without it a clip could only ever come back
unheard, so the desk is told to type instead. A push-to-talk clip is binary
frames of 16 kHz mono PCM16, AUDIO_MAX_BYTES at most, then an `audio_end`
naming its turn. That turn is a turn as a say's is (busy, barge-in and cancel
alike): `state transcribing`, the clip written to a WAV and transcribed on
the pool (stt.transcribe), then `stt` with what was heard and the turn itself
as MessageSource.DESKTOP_VOICE. Nothing heard, or the transcriber failing,
ends it with `stt_failed`; a clip that is no clip (empty, half a sample, not
16 kHz mono, too long) with `bad_frame`. What was said is never logged at INFO
or above, only how long it was (stt.transcribe keeps the words to DEBUG).

Speech (PR 9): a spoken turn's reply is spoken back, a typed one's is not (the
owner's call) unless its say asks to be (`speak`: a setting of the desk's,
off at first; plan 22's R32). With COMPANION_TTS=local the welcome offers `speak-local`, and
a desk whose hello says `speak-local` (it voices text itself) is sent the
reply a sentence at a time as it streams: `state speaking`, then `speak`
frames in order, the last marked final, all before `done`
(companion_tts.SentenceChunker cuts them, and speakable leaves out Markdown's
marks, fences and item numbers, and a link's address). A cancel stops them at the next sentence, and an
interrupted reply ends without its tail; a sentence said before a tool call
can't be unsaid when the client clears it. COMPANION_TTS=xtts (the brain
speaking) is not built yet, and `off` sends no speech.

Mood (PR 11): a desk turn's context asks the model to begin its reply with a
mood tag (mood_tags), which ask_stuff takes off the tokens, the speech and
done's text, and which reaches the desk as a `mood` frame, before the tokens
of the part of the reply it heads. A reply without one sends none.

Widgets (PR 14): the welcome offers `widgets`, and a `subscribe` names the
ones a desk wants (widgets.py says what each holds), replacing any it named
before; none stops them. A name the brain doesn't feed is let be. Each named
widget is sent at once, the timed ones again on their cadence (clock every
minute, weather every quarter hour, or every two minutes while its fetch
fails), each by a task of its own, so the clock never waits on the weather,
all gone with the session; `desk` (the identity's last exchange at a desk,
and the note he left himself there) is sent at once and again to every desk
of the identity that wants it after each turn that ends whole, unless the
conversation was forgotten meanwhile, and whenever the note changes or is
forgotten, from whatever thread (widgets.watch). `agenda` and `inbox` (PR
17: the owner's Google, at a glance) are fed to the owner's desks alone,
with Google on, just after each look at Google is due (every five minutes
and every two); asked for by another desk, they are let be.

Reminders (PR 14): a schedule that fires is sent, after its Discord channel,
to every desk connected as its owner (scheduler.CompanionSink), as a
`reminder` frame with its id and what Fritz said; from the scheduler's loop
to each session's own. One can be set at the desk too (plan 22): a desk's
turn is handed the brain's ScheduleManager (the app's), whatever runs it, and
what is set there shows there, with no Discord. The desk may hold one back
(he is quiet, or the owner away) and be closed with it, so such a one is sent
as `once`, and is the brain's to send again to a new connection until the
desk says `shown`.

Settings › About you (plan 15 G8): a `gw2` registers a GW2 key, or sees or
forgets the one held, for the desk's own id as typed, as Discord's /gw2
register, status and forget hand the store theirs (so a desk linked by
IDENTITY_LINKS finds its primary's key). It is answered by a `gw2_said`, on
the pool and one at a time per desk, and is not a turn: nothing reaches
the model, the history or a desk's card. A key is taken only over a
private link, TLS or the brain's own machine (the desk checks its own
address first; this is the backstop), and is never logged; a failure is
said in Discord's fixed words and logged by its type alone. A malformed
gw2 is a bad_frame error under its ask_id.

There too, an `afresh` starts a new conversation at the desk (plan 27): what
he is saying is stopped, the desk's thread is deleted with its card, and an
`afresh_said` says so. The rest of what he has of its owner stays.

Settings › Discord (plan 28): a `banner` asks after the moon on his Discord
profile, puts it up or takes it down (discord_banner), for his owner's desks
alone, and is answered by a `banner_said` with the picture.

Settings › Plex (plan 29): a `plex` asks how the Plex server by the brain
stands and who may ask him for a film, or changes something of it (plex_desk),
for his owner's desks alone, one at a time per desk.

The cinema (plan 29): such a desk on this very PC says how the one it runs
stands, unanswered (`cinema`, for cinema_line), once the welcome has said that
he takes it.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import importlib.util
import ipaddress
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field

from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

import bells
import cinema_line
import companion_tts
import discord_banner
import fritz_utils
import gw2_client
import gw2_store
import identity_store
import plex_desk
import privacy
from bot_adapters import fritz_error, run_blocking, why_not
import widgets
from companion_protocol import (CLOSE_BAD_FRAME, CLOSE_BAD_TOKEN, CLOSE_FULL, CLOSE_GONE_QUIET,
                                CLOSE_NO_HELLO, CLOSE_UNSUPPORTED, PROTOCOL_VERSION, Afresh, AfreshSaid, AudioEnd, BadFrame,
                                BannerAsk, BannerSaid, Cancel, CinemaHere, Done, Error, Fed, Gw2, Gw2Said, Hello, Mood, Ping, PlexAsk, PlexSaid, Pong, Progress,
                                Say, Shown, Speak, Reminder, State, Stt, Subscribe, Token, Welcome, Widget,
                                parse_client_frame)
from fritz_utils import MessageSource, canonical_user_id, resolve_identity
from observability import audit_log

logger = logging.getLogger(__name__)

# Read at call time, so tests can shorten them.
HELLO_TIMEOUT_S = 5.0
PING_EVERY_S = 20.0
UNANSWERED_PINGS_ALLOWED = 2

# The close codes (CLOSE_*) are companion_protocol's, imported above.

# A push-to-talk clip: 16 kHz mono PCM16, 30 seconds at most, as the desktop
# sends it (desktop/src/shared/companion.ts, AUDIO_FORMAT and AUDIO_MAX_BYTES).
AUDIO_RATE = 16000
AUDIO_MAX_BYTES = 30 * AUDIO_RATE * 2


def server_caps() -> list[str]:
    """What this server does: text; audio-in once it can transcribe;
    speak-local with COMPANION_TTS=local, a reply to be spoken sent for the
    desk to voice itself; and widgets."""
    caps = ["text"]
    if _can_transcribe():
        caps.append("audio-in")
    if fritz_utils.COMPANION_TTS == "local":
        caps.append("speak-local")
    caps.append("widgets")
    return caps


def _can_transcribe() -> bool:
    """Whether faster-whisper is installed. Its model loads (or downloads) at
    the first clip, as stt.transcribe loads it for Discord."""
    return importlib.util.find_spec("faster_whisper") is not None

# Refused before it is parsed. A hello is well under 1 KiB, and the longest
# say (8000 characters, every one an astral emoji written as 😀)
# is about 96,000; parsing is synchronous on the event loop, so a frame
# nobody legitimate sends must not get that far.
MAX_TEXT_FRAME_CHARS = 128 * 1024

# An image larger than this is left out of `done` and logged; base64 makes it
# a third larger again on the wire.
IMAGE_MAX_BYTES = 8 * 1024 * 1024

_COPY_BAD_FRAME = ("I'm afraid I could not make sense of that, sir. The particulars "
                   "have been noted in the log.")
_COPY_BUSY = ("One moment, sir: I am still attending to your last request. Do stop "
              "me first if you would rather I turned to this one.")
_COPY_NO_EARS = "Forgive me, sir, but I cannot hear you at this desk as yet. Do type instead."
# The first after Discord's words for a voice note it could not make out
# (main_discord.py); the other two are the desk's own.
_COPY_NOT_HEARD = "I could not make out a word of that, sir. Do say it again, or type it."
_COPY_SILENCE = "I heard nothing at all, sir: hold the key while you speak."
_COPY_TOO_LONG = "That ran longer than I can listen to at once, sir: half a minute at most."


@dataclass(frozen=True)
class _Close:
    """Queued like a frame, so the close goes out after everything before it."""
    code: int


@dataclass
class _Turn:
    turn_id: str
    cancel: threading.Event = field(default_factory=threading.Event)
    started: float = field(default_factory=time.monotonic)
    # The newest mood his reply named (its mood frames), for the desk widget.
    mood: str | None = None
    # The identity's desk forgettings as the turn began (widgets.generation):
    # one since, and its exchange is not recorded.
    desk_since: int = 0
    # Its reply is to be spoken too (_speaks).
    aloud: bool = False
    # When it came from the desk: before it began, where it waited.
    sent_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class _Waiting:
    """A say, or a clip, that came after its running turn was cancelled:
    barge-in. A clip is transcribed once it starts."""
    turn_id: str
    text: str
    source: MessageSource
    pcm: bytes | None = None
    aloud: bool = False
    sent_at: float = field(default_factory=time.time)


def _connected_as(canonical_id: str, identity: str) -> str:
    """The connect line: which desk, and who it is to the brain.

    This is where an operator looks to see whether a link took, and the
    likeliest mistake there is cannot be seen at startup: IDENTITY_LINKS names
    a desk (an example's, or one misspelt) that is not the one connecting. So
    a desk that connects as itself is told which other desks are linked, and
    to it, which are linked to it. What IDENTITY_LINKS gave is said as
    fritz_utils says it at startup; the desk's own id is held to the
    protocol's pattern before it gets here.
    """
    said = fritz_utils.said_identity
    if identity != canonical_id:
        return f"{canonical_id} connected as {said(identity)} (linked by IDENTITY_LINKS)"
    links = fritz_utils.IDENTITY_LINKS
    desks = sorted(alias for alias in links
                   if alias != canonical_id and fritz_utils.split_user_id(alias)[0] == "desktop")
    here = [alias for alias in desks if links[alias] == canonical_id]
    elsewhere = [alias for alias in desks if links[alias] != canonical_id]
    line = f"{canonical_id} connected as itself"
    if here:
        line += f" ({', '.join(map(said, here))} {'is' if len(here) == 1 else 'are'} linked to it)"
    if elsewhere:
        line += f": IDENTITY_LINKS links {', '.join(map(said, elsewhere))}, not this desk"
    return line


class _Session:
    def __init__(self, ws: WebSocket, hello: Hello):
        self.ws = ws
        self.canonical_id = canonical_user_id("desktop", hello.client.id)
        self.identity = resolve_identity(self.canonical_id)
        self.thread_id = f"{self.identity}#desktop"
        self.display_name = ""
        self.caps = set(hello.client.caps)
        # Reminders set at the desk: whether it will say when one has been
        # shown, those this connection has been sent, and whether it has had
        # its welcome, before which a desk takes no frame.
        self.tells_shown = hello.tells_shown
        self.reminders: set[str] = set()
        self.welcomed = False
        self.out: asyncio.Queue = asyncio.Queue()
        self.active: _Turn | None = None
        self.waiting: _Waiting | None = None
        # The clip the next audio_end names, as its binary frames come, and
        # whether it outgrew AUDIO_MAX_BYTES (then it is dropped whole). Kept
        # only when the welcome offered audio-in.
        self.hears = False
        self.audio = bytearray()
        self.audio_over = False
        self.unanswered_pings = 0
        self.loop = asyncio.get_running_loop()
        # The widgets it asked for (`subscribe`), and the tasks feeding them.
        self.widgets: frozenset[str] = frozenset()
        self.feed: list[asyncio.Task] = []
        # Each is read and sent one at a time (_send_widget).
        self.reading: collections.defaultdict[str, asyncio.Lock] = collections.defaultdict(asyncio.Lock)
        # Settings › About you (G8): whether a key may come over this
        # connection, and whether a request of its is still being answered.
        self.private = _private_link(ws)
        self.near = _near(ws)
        self.gw2_busy = False
        self.afresh_busy = False        # the same of its `afresh`
        self.banner_busy = False        # and of its `banner`
        self.plex_busy = False          # and of its `plex`

    def send(self, frame) -> None:
        """Queue a frame for the sender task. On the event loop only."""
        self.out.put_nowait(frame)

    def send_from_thread(self, frame) -> None:
        """Queue a frame from the turn's pool thread."""
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, frame)
        except RuntimeError:
            # The loop has closed: the server is stopping and nobody is there
            # to read it. Raising here would fail the turn inside the agent.
            pass

    def close(self, code: int) -> None:
        self.out.put_nowait(_Close(code))


_SESSIONS: set[_Session] = set()
# A plain lock, never held across an await. The TestClient runs each
# connection on its own event loop in its own thread, so the set is shared
# between threads there, if not under uvicorn.
_SESSIONS_LOCK = threading.Lock()
# Turn tasks, held so they are not collected mid-turn; each removes itself.
_TURN_TASKS: set[asyncio.Task] = set()


def routes() -> list[WebSocketRoute]:
    return [WebSocketRoute("/companion", companion_endpoint, name="companion")]


async def companion_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = await _handshake(ws)
    if session is None:
        return
    tasks = [asyncio.create_task(_drain(session)), asyncio.create_task(_heartbeat(session))]
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            text = msg.get("text")
            if text is not None:
                _dispatch(session, text)
            elif msg.get("bytes") is not None:
                _hear(session, msg["bytes"])
    finally:
        _end_session(session)
        for task in tasks:
            task.cancel()


async def _handshake(ws: WebSocket) -> _Session | None:
    peer = ws.client.host if ws.client else None
    try:
        msg = await asyncio.wait_for(ws.receive(), HELLO_TIMEOUT_S)
    except TimeoutError:
        logger.info("companion: no hello from %s within %ss", peer, HELLO_TIMEOUT_S)
        await _close_now(ws, CLOSE_NO_HELLO)
        return None
    if msg["type"] == "websocket.disconnect":
        return None
    raw = msg.get("text")
    try:
        if raw is None:
            raise BadFrame("a binary frame before hello")
        if len(raw) > MAX_TEXT_FRAME_CHARS:
            raise BadFrame(f"a first frame of {len(raw)} characters")
        hello = parse_client_frame(raw)
        if not isinstance(hello, Hello):
            raise BadFrame(f"{hello.type} before hello")
    except BadFrame as e:
        # Never for an oversized frame: that would parse what the cap refused.
        skew = _newer_hello(raw) if raw is not None and len(raw) <= MAX_TEXT_FRAME_CHARS else None
        if skew is not None:
            logger.warning("companion: a hello for protocol %d, this server %d", skew, PROTOCOL_VERSION)
            audit_log("companion_connect", result="unsupported_protocol", protocol=skew, peer=peer)
            await _close_now(ws, CLOSE_UNSUPPORTED)
            return None
        # %r: the reason can quote the client's own `type`, newlines and all.
        logger.info("companion: closing %s, a bad first frame: %r", peer, str(e))
        await _close_now(ws, CLOSE_BAD_FRAME)
        return None

    if not _token_ok(hello.token):
        logger.warning("companion: wrong token from %s (client %r)", peer, hello.client.id)
        audit_log("companion_connect", result="bad_token", client=hello.client.id, peer=peer)
        await _close_now(ws, CLOSE_BAD_TOKEN)
        return None
    if hello.protocol != PROTOCOL_VERSION:
        logger.warning("companion: %r speaks protocol %d, this server %d",
                       hello.client.id, hello.protocol, PROTOCOL_VERSION)
        audit_log("companion_connect", result="unsupported_protocol", client=hello.client.id,
                  protocol=hello.protocol)
        await _close_now(ws, CLOSE_UNSUPPORTED)
        return None

    session = _Session(ws, hello)
    with _SESSIONS_LOCK:
        full = len(_SESSIONS) >= fritz_utils.COMPANION_MAX_CLIENTS
        if not full:
            _SESSIONS.add(session)
    if full:
        logger.warning("companion: refused %s, %d clients already connected",
                       session.canonical_id, fritz_utils.COMPANION_MAX_CLIENTS)
        audit_log("companion_connect", result="full", user_id=session.identity,
                  client=session.canonical_id)
        await _close_now(ws, CLOSE_FULL)
        return None

    # The client's name is the machine's ("Nick's PC"), so it is recorded
    # against the desk's own id, as the web chat records a web name, and never
    # against a linked identity, whose name is a person's. Not passed to
    # ask_stuff either, which would record it against the linked one.
    identity_store.record(session.canonical_id, hello.client.name, "desktop")
    session.display_name = identity_store.display_name(session.identity)
    caps = server_caps()
    session.hears = "audio-in" in caps
    session.send(Welcome(protocol=PROTOCOL_VERSION, identity=session.identity,
                         display_name=session.display_name, server_caps=caps,
                         thread_id=session.thread_id, takes_cinema=_takes_cinema(session)))
    session.welcomed = True
    logger.info("companion: %s", _connected_as(session.canonical_id, session.identity))
    audit_log("companion_connect", result="ok", user_id=session.identity,
              client=session.canonical_id, peer=peer)
    return session


def _token_ok(token: str) -> bool:
    expected = fritz_utils.COMPANION_TOKEN
    # As bytes: compare_digest refuses a str with anything outside ASCII.
    return bool(expected) and secrets.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))


def _newer_hello(raw: str | None) -> int | None:
    """The version a hello names when this server cannot read it, or None.

    A later protocol may add a cap or a field version 1's models refuse, and
    its client should still hear 4426, not "bad frame", so it can fall back.
    Only with the right token, so a stranger still learns nothing.
    """
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("type") != "hello":
        return None
    token, protocol = data.get("token"), data.get("protocol")
    if not isinstance(token, str) or type(protocol) is not int or protocol == PROTOCOL_VERSION:
        return None
    return protocol if _token_ok(token) else None


async def _close_now(ws: WebSocket, code: int) -> None:
    """Close before the sender task exists. The client may already be gone."""
    try:
        await ws.close(code)
    except Exception as e:
        logger.debug("companion: close %d not sent: %s", code, e)


def _end_session(session: _Session) -> None:
    """Synchronous on purpose: it must run whole even when the connection's
    task is being cancelled."""
    with _SESSIONS_LOCK:
        _SESSIONS.discard(session)
    # Nothing is dispatched after this, so a say waiting behind a cancel is
    # dropped for good: the turn ahead of it finds none to start.
    session.waiting = None
    session.audio.clear()
    session.widgets = frozenset()
    _stop_feed(session)
    if session.active is not None:
        # The client has gone; stop the model rather than finish for nobody.
        session.active.cancel.set()
    logger.info("companion: %s disconnected", session.canonical_id)


async def _drain(session: _Session) -> None:
    """The session's only writer: frames go out in the order they were queued."""
    try:
        while True:
            item = await session.out.get()
            if isinstance(item, _Close):
                await session.ws.close(item.code)
                return
            await session.ws.send_text(item.model_dump_json())
    except Exception as e:
        # The client went mid-send. The receive loop sees the disconnect and
        # ends the session; this task has nothing left to do.
        logger.debug("companion: sender for %s stopped: %s", session.canonical_id, e)


async def _heartbeat(session: _Session) -> None:
    while True:
        await asyncio.sleep(PING_EVERY_S)
        if session.unanswered_pings >= UNANSWERED_PINGS_ALLOWED:
            logger.info("companion: %s answered no ping in %d; closing",
                        session.canonical_id, session.unanswered_pings)
            session.close(CLOSE_GONE_QUIET)
            return
        session.unanswered_pings += 1
        session.send(Ping(t=int(time.time() * 1000)))


def _dispatch(session: _Session, raw: str) -> None:
    try:
        if len(raw) > MAX_TEXT_FRAME_CHARS:
            raise BadFrame(f"a frame of {len(raw)} characters", _turn_id_near_an_end(raw))
        frame = parse_client_frame(raw)
    except BadFrame as e:
        # %r: the reason can quote the client's own `type`, newlines and all.
        logger.warning("companion: bad frame from %s: %r", session.canonical_id, str(e))
        session.send(Error(turn_id=e.turn_id, code="bad_frame", text=_COPY_BAD_FRAME))
        return

    if isinstance(frame, Say):
        _start_turn(session, frame.turn_id, frame.text, MessageSource.DESKTOP_TEXT, aloud=frame.speak)
    elif isinstance(frame, Cancel):
        _stop(session, frame.turn_id)
    elif isinstance(frame, Ping):
        session.send(Pong(t=frame.t))
    elif isinstance(frame, Pong):
        session.unanswered_pings = 0
    elif isinstance(frame, AudioEnd):
        _end_clip(session, frame)
    elif isinstance(frame, Shown):
        _shown(session, frame)
    elif isinstance(frame, CinemaHere):
        # Asked of his owner's desk on this PC alone: anybody else's could
        # send him to a program of theirs with his owner's films.
        if _takes_cinema(session):
            cinema_line.told(cinema_line.Here(**frame.model_dump(exclude={"type"})))
        else:
            logger.warning("companion: %s spoke of a cinema, unasked", session.canonical_id)
    elif isinstance(frame, Subscribe):
        _subscribe(session, frame.widgets)
    elif isinstance(frame, Gw2):
        _gw2(session, frame)
    elif isinstance(frame, Afresh):
        if session.afresh_busy:         # each holds a thread of the pool while it waits
            session.send(AfreshSaid(ask_id=frame.ask_id, text=_COPY_AFRESH_BUSY, done=False))
            return
        session.afresh_busy = True
        for turn in (session.waiting, session.active):
            if turn is not None:
                _stop(session, turn.turn_id)
        task = asyncio.create_task(_begin_afresh(session, frame))
        _TURN_TASKS.add(task)
        task.add_done_callback(_TURN_TASKS.discard)
    elif isinstance(frame, (BannerAsk, PlexAsk)):
        task = asyncio.create_task(_banner(session, frame) if isinstance(frame, BannerAsk) else _plex(session, frame))
        _TURN_TASKS.add(task)
        task.add_done_callback(_TURN_TASKS.discard)
    else:   # a second hello
        logger.warning("companion: %s sent %s mid-session", session.canonical_id, frame.type)
        session.send(Error(code="bad_frame", text=_COPY_BAD_FRAME))


def _takes_cinema(session: _Session) -> bool:
    """Whether that desk's cinema is one he could use: his owner's, on this
    PC, as a film is handed to it from one program of Windows' to another."""
    return cinema_line.POSSIBLE and fritz_utils.PLEX_ENABLED and session.near and session.identity == fritz_utils.ROOT_USER


def _stop(session: _Session, turn_id: str) -> None:
    """Stop that turn, if it is running or waits to."""
    waiting = session.waiting
    if session.active is not None and session.active.turn_id == turn_id:
        session.active.cancel.set()
    elif waiting is not None and waiting.turn_id == turn_id:
        # Never started, so nothing ran: it ends as ask_stuff ends a turn
        # cancelled while queued, empty and interrupted.
        session.waiting = None
        session.send(Done(turn_id=waiting.turn_id, text="", interrupted=True))
        session.send(State(turn_id=waiting.turn_id, state="idle"))
    # Otherwise the turn is unknown or already over: nothing to stop.


async def _begin_afresh(session: _Session, frame: Afresh) -> None:
    """Delete the desk's conversation. On the pool: it waits for the turn just
    stopped, and for any another desk of the identity has on the thread."""
    try:
        removed = await run_blocking(privacy.forget_conversation, session.identity, session.thread_id)
    except Exception as e:
        logger.error("companion: the conversation of %s could not be deleted: %s", session.canonical_id, e)
        audit_log("companion_forget_conversation", user_id=session.identity, error=str(e))
        session.send(AfreshSaid(ask_id=frame.ask_id, text=_COPY_NOT_AFRESH, done=False))
        return
    finally:
        session.afresh_busy = False
    audit_log("companion_forget_conversation", user_id=session.identity, removed=removed)
    session.send(AfreshSaid(ask_id=frame.ask_id, text=_COPY_AFRESH, done=True))


async def _banner(session: _Session, frame: BannerAsk) -> None:
    """His banner on Discord. On the pool: he waits for Discord there."""
    def say(text: str, up: bool | None = None, picture: bytes = b"") -> None:
        session.send(BannerSaid(ask_id=frame.ask_id, text=text, up=up, picture=base64.b64encode(picture).decode("ascii")))

    if session.identity != fritz_utils.ROOT_USER:
        say(_COPY_BANNER_NOT_YOURS)
        return
    if session.banner_busy:
        say(_COPY_BANNER_BUSY)
        return
    session.banner_busy = True
    try:
        said, picture = await run_blocking(_banner_answer, frame.action)
    except Exception as e:
        logger.error("companion: his banner on Discord could not be seen to: %s", e)
        say(_COPY_BANNER_FAILED)
        return
    finally:
        session.banner_busy = False
    if frame.action != "status":
        audit_log("companion_banner", user_id=session.identity, action=frame.action, up=said.up)
    say(said.text, said.up, picture)


async def _plex(session: _Session, frame: PlexAsk) -> None:
    """His owner's films. On the pool: he waits for Plex and Discord there."""
    def no(text: str) -> None:
        session.send(PlexSaid(ask_id=frame.ask_id, text=text, done=False, state=None, places=None, people=None))

    if session.identity != fritz_utils.ROOT_USER:
        no(_COPY_PLEX_NOT_YOURS)
        return
    if session.plex_busy:
        no(_COPY_PLEX_BUSY)
        return
    session.plex_busy = True
    try:
        said = await run_blocking(plex_desk.answer, frame)
    except Exception as e:
        # By its type alone: what failed may name a folder of theirs.
        logger.error("companion: a Plex %s failed: %s", frame.action, type(e).__name__)
        no(_COPY_PLEX_FAILED)
        return
    finally:
        session.plex_busy = False
    if frame.action not in ("status", "places", "find", "cinema"):
        audit_log("companion_plex", user_id=session.identity, action=frame.action, done=said.done)
    session.send(said)


def _banner_answer(action: str) -> tuple[discord_banner.Said, bytes]:
    said = discord_banner.asked(action)
    return said, said.picture


_TURN_ID_FIELD = re.compile(r'"turn_id"\s*:\s*"([A-Za-z0-9_-]{1,64})"')
_TURN_ID_SCAN_CHARS = 1024


def _subscribe(session: _Session, names: list[str]) -> None:
    """The widgets `session` asked for, in place of any before: the feed is
    started again for them, or stopped for none. The desk is told first
    which of them it is fed (Fed), so it lets go of any other it had."""
    wanted = [n for n in dict.fromkeys(names) if n in widgets.WIDGETS]
    if len(wanted) < len(set(names)):
        logger.info("companion: %s asked for widgets this brain doesn't feed: %d let be",
                    session.canonical_id, len(set(names)) - len(wanted))
    session.widgets = frozenset(wanted)
    _stop_feed(session)
    # The owner's (the agenda, the inbox) to the owner's desks alone.
    fed = [n for n in wanted if widgets.fed_to(n, session.identity)]
    session.send(Fed(widgets=fed))
    for name in fed:
        feed = _tick(session, name) if name in widgets.TIMED else _send_widget(session, name)
        session.feed.append(asyncio.create_task(feed))


def _stop_feed(session: _Session) -> None:
    for task in session.feed:
        task.cancel()
    session.feed = []


async def _tick(session: _Session, name: str) -> None:
    """A timed widget: sent at once, and again on its cadence, until the
    session asks for others or goes."""
    while True:
        await _send_widget(session, name)
        await asyncio.sleep(widgets.next_in(name, session.identity))


async def _send_widget(session: _Session, name: str) -> None:
    """Widget `name`, read now. In turn: of two changes close together, the
    last is what the desk is left with."""
    async with session.reading[name]:
        try:
            got = await widgets.widget(name, session.identity, getattr(session.ws.app.state, "schedule_manager", None))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("companion: widget %s failed", name)
            return
        if got is not None and name in session.widgets:
            payload, ttl_s = got
            session.send(Widget(name=name, payload=payload.model_dump(mode="json"), ttl_s=ttl_s))


# ── Settings › About you: Guild Wars 2 (plan 15 G8) ──────────────────────────

# How a key is registered again, as the form's answers say it.
GW2_AGAIN = "Settings › About you"
_COPY_AFRESH = "A new conversation, then. What was said here before is deleted; what I remember of you stays."
_COPY_NOT_AFRESH = "I could not delete what was said, so the conversation goes on. My log says why."
_COPY_AFRESH_BUSY = "One moment: I am still putting the last one away."
_COPY_BANNER_NOT_YOURS = ("My banner on Discord is for my owner to choose, and I don't know this desk as theirs. "
                          "Whose it is stands in IDENTITY_LINKS, in my settings.")
_COPY_BANNER_BUSY = "One moment: I am still at it."
_COPY_BANNER_FAILED = "I could not see to my banner just now. My log says why."
_COPY_PLEX_NOT_YOURS = ("The films are my owner's to see to, and I don't know this desk as theirs. "
                        "Who it is to me is IDENTITY_LINKS, in my settings.")
_COPY_PLEX_BUSY = "One moment: I am still at it."
_COPY_PLEX_FAILED = "I could not see to that just now. My log says why."
_COPY_GW2_OFF = "Guild Wars 2 is off on my side (GW2_ENABLED), so I keep no key here."
_COPY_GW2_BUSY = "One moment: I am still at your last Guild Wars 2 request."
_COPY_GW2_NOT_PRIVATE = ("I take a key only over a private link: from a desk on the machine I run "
                         "on, or over wss://. This one came over an open network, so I sent it "
                         "nowhere and kept nothing. To be safe, delete it at "
                         "account.arena.net/applications and make a new one.")
# Discord's words for the same (bot_commands._GW2_FAILED).
_COPY_GW2_FAILED = "I could not do that just now. Try again shortly."


def _private_link(ws: WebSocket) -> bool:
    """Whether a GW2 key may come over this connection: TLS, or a desk on
    the brain's own machine (the loopback), where it crosses no network.

    A backstop: the desk checks its own address before it sends a key, since
    by the time the brain refuses one it has crossed the network. Anything
    that forwards a port to the brain's loopback (portproxy, ssh -L, a proxy
    without TLS) makes every peer look local here, so the desk's check is the
    one that counts there."""
    return ws.url.scheme == "wss" or _near(ws)


def _near(ws: WebSocket) -> bool:
    """Whether that desk looks to be on this PC."""
    host = ws.client.host if ws.client else None
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _gw2(session: _Session, frame: Gw2) -> None:
    """Settings › About you asks something: answered on the pool, one at a
    time per desk, since registering asks ArenaNet."""
    if session.gw2_busy:
        session.send(Gw2Said(ask_id=frame.ask_id, text=_COPY_GW2_BUSY,
                             enabled=fritz_utils.GW2_ENABLED, held=None))
        return
    session.gw2_busy = True
    task = asyncio.create_task(_run_gw2(session, frame))
    _TURN_TASKS.add(task)
    task.add_done_callback(_TURN_TASKS.discard)


async def _run_gw2(session: _Session, frame: Gw2) -> None:
    try:
        text, held = await run_blocking(_gw2_answer, session.canonical_id, frame.action, frame.key,
                                        session.private)
    except Exception as e:
        # By its type alone: what failed may have been handed the key.
        logger.warning("companion: a GW2 %s from %s failed: %s", frame.action, session.canonical_id,
                       type(e).__name__)
        text, held = _COPY_GW2_FAILED, None
    finally:
        session.gw2_busy = False
    session.send(Gw2Said(ask_id=frame.ask_id, text=text, enabled=fritz_utils.GW2_ENABLED, held=held))


def _gw2_answer(typed: str, action: str, key: str | None, private: bool) -> tuple[str, bool | None]:
    """What the form is told, and whether a key is held for `typed` after it.
    `typed` is the desk's own id, unresolved, as Discord hands the store its
    user's: the store resolves it once, and finds a key kept under either."""
    if not fritz_utils.GW2_ENABLED:
        return _COPY_GW2_OFF, None
    resolved = resolve_identity(typed)
    if action == "status":
        # A key ArenaNet refused for a day is put to it once more first.
        taken_back = gw2_store.ask_again(resolved)
        row = gw2_store.status_of(typed)
        said = gw2_store.describe_row(row, user_id=resolved, again=GW2_AGAIN)
        return (f"{gw2_store.TAKEN_BACK}\n{said}" if taken_back else said), row is not None
    if action == "forget":
        import gw2_tools   # LangChain at import: only when a key is forgotten
        done = gw2_store.forget(typed)
        gw2_tools.forget_characters(resolved)
        gw2_tools.forget_asked(resolved)
        return gw2_store.describe_forget(done), gw2_store.status_of(typed) is not None
    if not private:
        audit_log("gw2_register_refused", user_id=resolved, client=typed, result="NotPrivate")
        said = _COPY_GW2_NOT_PRIVATE
    else:
        try:
            done = gw2_store.register(typed, key or "")
        except gw2_client.GW2Error as e:
            said = str(e)
        else:
            return gw2_store.describe(done, again=GW2_AGAIN), True
    return said, gw2_store.status_of(typed) is not None


def _desk_changed(identity: str) -> None:
    """Every desk of `identity` that wants its desk widget is sent it anew,
    each on its own loop (the TestClient gives each connection one)."""
    frame = Widget(name="desk", payload=widgets.desk_payload(identity).model_dump(mode="json"),
                   ttl_s=widgets.TTL_S["desk"])
    with _SESSIONS_LOCK:
        targets = [s for s in _SESSIONS if s.identity == identity and "desk" in s.widgets]
    for s in targets:
        s.send_from_thread(frame)


widgets.watch(_desk_changed)


def _anew(name: str, identity: str) -> None:
    """Every desk of `identity` that wants widget `name` is sent it again,
    read anew: from any thread."""
    with _SESSIONS_LOCK:
        targets = [s for s in _SESSIONS if s.identity == identity and name in s.widgets]
    for s in targets:
        try:
            s.loop.call_soon_threadsafe(_begin_anew, s, name)
        except RuntimeError:
            pass        # its loop has closed, as in send_from_thread


def _begin_anew(session: _Session, name: str) -> None:
    task = asyncio.create_task(_send_widget(session, name))
    _TURN_TASKS.add(task)
    task.add_done_callback(_TURN_TASKS.discard)


bells.watch(lambda identity: _anew("bells", identity))
gw2_store.watch(lambda identity: _anew("tyria", identity))


def _desks(identity: str) -> list[_Session]:
    with _SESSIONS_LOCK:
        return [s for s in _SESSIONS if s.identity == identity]


def desks_of(identity: str) -> int:
    """How many desks are connected as `identity` (resolved, as a session's
    is)."""
    return len(_desks(identity))


def deliver_reminder(identity: str, text: str, schedule_id: str) -> int:
    """Schedule `schedule_id`'s reminder to every desk connected as
    `identity`, each on its own loop (the scheduler runs on another): how many
    it went to."""
    desks = _desks(identity)
    for s in desks:
        s.send_from_thread(Reminder(schedule_id=schedule_id, text=text))
    if desks:
        logger.info("companion: reminder %s sent to %d desk(s)", schedule_id, len(desks))
    return len(desks)


def show_reminder(identity: str, text: str, schedule_id: str) -> bool:
    """A reminder set at the desk (scheduler.ScheduleManager._remind), to
    every desk connected as `identity` that hasn't been sent it on this
    connection. True once there is no more to wait for: a desk was sent it
    that won't say when it has been shown (an older app). The others answer
    with a `shown`."""
    fresh = [s for s in _desks(identity) if s.welcomed and schedule_id not in s.reminders]
    for s in fresh:
        s.reminders.add(schedule_id)
        s.send_from_thread(Reminder(schedule_id=schedule_id, text=text, once=s.tells_shown))
    if fresh:
        logger.info("companion: reminder %s sent to %d desk(s)", schedule_id, len(fresh))
    return any(not s.tells_shown for s in fresh)


def _shown(session: _Session, frame: Shown) -> None:
    """Its reminder has been up: the brain keeps it no longer. Only one this
    connection was sent, so only one of its own identity's."""
    manager = getattr(session.ws.app.state, "schedule_manager", None)
    if frame.schedule_id not in session.reminders or manager is None:
        return
    task = asyncio.create_task(_let_go(session, manager, frame.schedule_id))
    _TURN_TASKS.add(task)
    task.add_done_callback(_TURN_TASKS.discard)


async def _let_go(session: _Session, manager, schedule_id: str) -> None:
    try:
        await run_blocking(manager.shown, schedule_id)
    except Exception:
        logger.exception("companion: reminder %s was shown and couldn't be let go", schedule_id)
        # Sent again at the next look, and the desk, which has shown it, says so again.
        session.reminders.discard(schedule_id)


def _turn_id_near_an_end(raw: str) -> str | None:
    """The turn an oversized frame names, found without parsing it.

    Only its first and last KiB are searched, where a client's serialiser
    puts `turn_id` (before `text` or after it), so the turn the client waits
    on can still be ended with bad_frame, and nothing reads the whole frame.
    """
    for part in (raw[:_TURN_ID_SCAN_CHARS], raw[-_TURN_ID_SCAN_CHARS:]):
        found = _TURN_ID_FIELD.search(part)
        if found:
            return found.group(1)
    return None


def _hear(session: _Session, data: bytes) -> None:
    """A binary frame: part of the clip its audio_end will name. A clip that
    outgrows AUDIO_MAX_BYTES is dropped whole, and its audio_end says so;
    without audio-in, every one is dropped unread."""
    if not session.hears or session.audio_over:
        return
    if len(session.audio) + len(data) > AUDIO_MAX_BYTES:
        logger.warning("companion: %s sent a clip of more than %d bytes; dropped",
                       session.canonical_id, AUDIO_MAX_BYTES)
        session.audio.clear()
        session.audio_over = True
        return
    session.audio.extend(data)


def _end_clip(session: _Session, frame: AudioEnd) -> None:
    """An audio_end: the clip so far is its turn's, and the next starts empty."""
    pcm, over = bytes(session.audio), session.audio_over
    session.audio.clear()
    session.audio_over = False
    if not session.hears:
        session.send(Error(turn_id=frame.turn_id, code="bad_frame", text=_COPY_NO_EARS))
        return
    if over:
        session.send(Error(turn_id=frame.turn_id, code="bad_frame", text=_COPY_TOO_LONG))
        return
    if frame.sample_rate != AUDIO_RATE or frame.channels != 1 or not pcm or len(pcm) % 2:
        logger.warning("companion: %s sent a clip that can't be one: %d bytes at %d Hz, %d channel(s)",
                       session.canonical_id, len(pcm), frame.sample_rate, frame.channels)
        session.send(Error(turn_id=frame.turn_id, code="bad_frame", text=_COPY_BAD_FRAME))
        return
    _start_turn(session, frame.turn_id, "", MessageSource.DESKTOP_VOICE, pcm=pcm, aloud=True)


def _start_turn(session: _Session, turn_id: str, text: str, source: MessageSource,
                pcm: bytes | None = None, aloud: bool = False, sent_at: float | None = None) -> None:
    """Start a turn: of `text`, or of what clip `pcm` says once transcribed.
    `aloud`: its reply is to be spoken as well (a clip's; a typed one's, if
    its say asked)."""
    active = session.active
    if active is not None:
        if active.cancel.is_set() and session.waiting is None:
            # Barge-in. The cancelled turn ends at the model's next token, or
            # when the tool in flight returns; this one starts then.
            session.waiting = _Waiting(turn_id, text, source, pcm, aloud)
            return
        session.send(Error(turn_id=turn_id, code="busy", text=_COPY_BUSY))
        return
    turn = _Turn(turn_id, desk_since=widgets.generation(session.identity), aloud=aloud, sent_at=sent_at or time.time())
    session.active = turn
    session.send(State(turn_id=turn_id, state="transcribing" if pcm is not None else "thinking"))
    task = asyncio.create_task(_run_turn(session, turn, text, source, pcm))
    _TURN_TASKS.add(task)
    task.add_done_callback(_TURN_TASKS.discard)


async def _run_turn(session: _Session, turn: _Turn, text: str, source: MessageSource,
                    pcm: bytes | None = None) -> None:
    try:
        if pcm is not None:
            heard = await _transcribe(session, turn, pcm)
            if heard is None:
                return      # ended already, with done or stt_failed
            text = heard
            session.send(State(turn_id=turn.turn_id, state="thinking"))
        reply, images, interrupted, by_then = await run_blocking(_ask, session, turn, text, source)
    except Exception as e:
        session.send(Error(turn_id=turn.turn_id, code="turn_failed",
                           text=fritz_error("companion_turn", e, note=why_not(e, owner=True))))
    else:
        # After every token: the pool thread queued those with
        # call_soon_threadsafe before it returned, so they are ahead of this.
        session.send(Done(turn_id=turn.turn_id, text=reply, images=images, interrupted=interrupted, by_then=by_then))
        # His desk's last exchange, for every desk of the identity that shows
        # it: only a turn that ended whole, with something said (whether
        # there is, record_exchange decides, by the bubble's own white space:
        # Python's strip() takes characters the bubble shows). Never one that
        # pasted a GW2 key: the card would show it on every desk.
        if not interrupted and reply and not fritz_utils.secret_shaped(text):
            widgets.record_exchange(session.identity, text, reply, turn.mood, since=turn.desk_since)
    finally:
        # Cleared in the same step as the frames are queued, so the client's
        # next say, which can only come after it has read them, finds no turn.
        if session.active is turn:
            session.active = None
        session.send(State(turn_id=turn.turn_id, state="idle"))
        waiting, session.waiting = session.waiting, None
        # Not while this task is itself being cancelled: that is the server
        # stopping, and a task started now would be left behind.
        task = asyncio.current_task()
        if waiting is not None and not (task and task.cancelling()):
            _start_turn(session, waiting.turn_id, waiting.text, waiting.source, waiting.pcm, waiting.aloud, waiting.sent_at)


async def _transcribe(session: _Session, turn: _Turn, pcm: bytes) -> str | None:
    """What clip `pcm` says, sent as `stt`; or None once the turn has ended:
    cancelled (done, interrupted), nothing heard or the transcriber failing
    (stt_failed). Only how long it was is audited, never what was said, and
    stt.transcribe logs the words at DEBUG alone."""
    started = time.monotonic()
    heard = await run_blocking(_transcribe_clip, pcm)
    said = (heard or "").strip()
    if turn.cancel.is_set():
        # Cancelled, or its desk gone, while it was heard: it ends as a turn
        # cancelled before it reached the model, empty and interrupted.
        result = "cancelled"
        session.send(Done(turn_id=turn.turn_id, text="", interrupted=True))
    elif heard is None:
        # stt.transcribe has logged and counted the failure ("whisper_stt").
        result = "failed"
        session.send(Error(turn_id=turn.turn_id, code="stt_failed",
                           text=fritz_error("companion_stt", note=_COPY_NOT_HEARD)))
    elif not said:
        result = "silent"
        session.send(Error(turn_id=turn.turn_id, code="stt_failed", text=_COPY_SILENCE, silent=True))
    else:
        result = "ok"
        session.send(Stt(turn_id=turn.turn_id, text=said))
    audit_log("companion_audio", user_id=session.identity, client=session.canonical_id,
              audio_seconds=round(len(pcm) / (2 * AUDIO_RATE), 2), chars=len(said), result=result,
              seconds=round(time.monotonic() - started, 2))
    return said if result == "ok" else None


def _speaks(session: _Session, turn: _Turn) -> bool:
    """Whether a turn's reply is spoken: a spoken turn's (a typed one is
    answered in the bubble alone, unless its say asked for more), with
    COMPANION_TTS=local, to a desk that voices text itself (its hello's
    speak-local)."""
    return turn.aloud and fritz_utils.COMPANION_TTS == "local" and "speak-local" in session.caps


class _Speaker:
    """A turn's reply as speak frames, a sentence at a time, from the
    turn's pool thread: `state speaking` before the first, and the last
    marked final, an empty one if the reply's end left nothing more to say.
    A cancel stops them at the next sentence; an interrupted reply ends with
    none of its tail and no final (its `done` says it was interrupted)."""

    def __init__(self, session: _Session, turn: _Turn):
        self.session, self.turn = session, turn
        self.chunker = companion_tts.SentenceChunker()
        self.seq = 0

    def heard(self, delta: str, restart: bool) -> None:
        if self.turn.cancel.is_set():
            return
        for sentence in self.chunker.feed(delta, restart):
            self._say(sentence, final=False)

    def ended(self, interrupted: bool) -> None:
        if interrupted or self.turn.cancel.is_set():
            return
        rest = self.chunker.flush()
        for i, sentence in enumerate(rest):
            self._say(sentence, final=i == len(rest) - 1)
        if not rest and self.seq:
            self._say("", final=True)

    def _say(self, text: str, final: bool) -> None:
        if self.seq == 0:
            self.session.send_from_thread(State(turn_id=self.turn.turn_id, state="speaking"))
        self.session.send_from_thread(Speak(turn_id=self.turn.turn_id, seq=self.seq, text=text, final=final))
        self.seq += 1


def _transcribe_clip(pcm: bytes) -> str | None:
    """On a pool thread: the clip written to a WAV of its own, transcribed,
    and the WAV gone. stt.transcribe answers "" when it heard no speech and
    None when it failed."""
    import stt   # pydub at import, and faster-whisper only at the first clip

    fd, path = tempfile.mkstemp(prefix="companion_", suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as f, wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(AUDIO_RATE)
            w.writeframes(pcm)
        return stt.transcribe(path)
    finally:
        try:
            os.remove(path)
        except OSError as e:
            logger.warning("companion: could not delete the clip's WAV %s: %s", path, e)


def _ask(session: _Session, turn: _Turn, text: str, source: MessageSource) -> tuple[str, list[str], bool, str]:
    """The turn itself, on a pool thread."""
    if turn.cancel.is_set():
        # Cancelled, or its desk gone, while it waited for a pool thread. It
        # never reaches the model or the transcript, as ask_stuff treats a turn
        # cancelled while queued for its conversation.
        audit_log("companion_turn", user_id=session.identity, client=session.canonical_id,
                  chars=len(text), result="cancelled_before_start")
        return "", [], True, ""

    from mister_fritz import ask_stuff   # heavy; and imported late, as the web chat does

    speaker = _Speaker(session, turn) if _speaks(session, turn) else None

    def streaming_callback(delta: str, accumulated: str, restart: bool = False) -> None:
        session.send_from_thread(Token(turn_id=turn.turn_id, delta=delta, restart=restart))
        if speaker is not None:
            speaker.heard(delta, restart)

    # What the tool about to give its notice has him do: named just before it,
    # on the same thread, and sent with it as one frame.
    doing: dict[str, str | None] = {}

    def act_callback(act: str, card: str | None) -> None:
        doing.update(act=act, card=card)

    def progress_callback(notice: str) -> None:
        session.send_from_thread(Progress(turn_id=turn.turn_id, text=notice, **doing))
        doing.clear()

    def mood_callback(mood: str) -> None:
        # From this thread, as the tokens are, so it is ahead of the part's.
        turn.mood = mood
        session.send_from_thread(Mood(turn_id=turn.turn_id, mood=mood))

    try:
        # The desk's own id, unresolved: ask_stuff follows IDENTITY_LINKS itself.
        result = ask_stuff(text, source, session.canonical_id,
                           progress_callback=progress_callback,
                           streaming_callback=streaming_callback,
                           schedule_manager=getattr(session.ws.app.state, "schedule_manager", None),
                           thread_id=session.thread_id,
                           cancel_event=turn.cancel,
                           mood_callback=mood_callback,
                           surface="desk", private=True,
                           sent_at=turn.sent_at,
                           act_callback=act_callback)
    except Exception as e:
        audit_log("companion_turn", user_id=session.identity, client=session.canonical_id,
                  chars=len(text), result="error", error=str(e))
        raise
    reply = result.get("text") or ""
    if not isinstance(reply, str):
        reply = str(reply)
    interrupted = bool(result.get("interrupted", False))
    if speaker is not None:
        # Before done: these are queued from this thread, as the tokens are.
        speaker.ended(interrupted)
    images = _data_urls(result.get("image_paths") or [])
    audit_log("companion_turn", user_id=session.identity, client=session.canonical_id,
              chars=len(text), result="interrupted" if interrupted else "ok",
              reply_chars=len(reply), images=len(images),
              seconds=round(time.monotonic() - turn.started, 2))
    return reply, images, interrupted, result.get("by_then") or ""


def _data_urls(paths: list[str]) -> list[str]:
    """The turn's images as data: URLs, from the web chat's asset roots only.

    The roots and types /chat/assets serves, so nothing outside them reaches
    the desk; an image anywhere else is left out and logged.
    """
    from admin_panel import _CHAT_ASSET_CONTENT_TYPES, _chat_asset_roots

    roots = _chat_asset_roots()
    urls = []
    for path in paths:
        full = os.path.abspath(path)
        kind = _CHAT_ASSET_CONTENT_TYPES.get(os.path.splitext(full)[1].lower())
        inside = any(full.startswith(root + os.sep) for root in roots)
        if kind is None or not inside:
            logger.warning("companion: not sending image %s (outside the asset roots, or not an image)", path)
            continue
        try:
            if os.path.getsize(full) > IMAGE_MAX_BYTES:
                logger.warning("companion: not sending image %s, larger than %d bytes", path, IMAGE_MAX_BYTES)
                continue
            with open(full, "rb") as f:
                data = f.read()
        except OSError as e:
            logger.warning("companion: could not read image %s: %s", path, e)
            continue
        urls.append(f"data:{kind};base64,{base64.b64encode(data).decode('ascii')}")
    return urls
