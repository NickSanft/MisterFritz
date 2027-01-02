"""
The desktop companion's /companion WebSocket (plan 14, PR 1): companion_api.

Most tests drive the route through Starlette's TestClient, with ask_stuff
replaced by FakeAskStuff. TestOverARealSocket serves the same app from
uvicorn, configured as the admin panel configures it, and talks to it with the
websockets client, because the TestClient never goes through uvicorn's
WebSocket protocol at all.

Also here, from P5's scaffold:

- FakeAskStuff is held to ask_stuff's real signature, so a test that passes
  against the fake cannot be calling ask_stuff in a way the real one refuses.
- The premise the design rests on: the admin panel's middleware stops HTTP
  requests only, so a WebSocket on the same app is reached with no Basic auth
  and no same-origin header. That is why COMPANION_TOKEN is the only gate.
"""
import asyncio
import base64
import contextlib
import inspect
import json
import os
import tempfile
import threading
import time
import unittest
import wave
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from unittest.mock import ANY, MagicMock, patch

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

import admin_panel
import bells
import companion_api
import discord_banner
import fritz_utils
import google_mcp
import gw2_card
import gw2_client
import gw2_store
import gw2_tools
import identity_store
import mister_fritz
import plex_desk
import stt
import widgets
from companion_protocol import BellPayload, BellsPayload, InboxPayload, PlexSaid, TyriaPayload, WeatherPayload
from fritz_utils import MessageSource
from ollama_recovery import ModelMissing, OllamaAway

# Before any test patches it.
REAL_ASK_STUFF = mister_fritz.ask_stuff

# The real one, kept before CompanionTest patches it.
CAN_TRANSCRIBE = companion_api._can_transcribe

PANEL_PASSWORD = "panel-pw"
TOKEN = "t0k-" + "x" * 40


class FakeAskStuff:
    """Stands in for mister_fritz.ask_stuff in the companion's tests.

    Streams `deltas` through streaming_callback (restart on the first, as
    _DeltaEmitter does at a new segment), reports each `progress` line, and
    stops between deltas once cancel_event is set, returning what the real one
    returns: the reply so far with INTERRUPTED_MARK, and interrupted=True.
    `gate`, if given, is waited on after `pause_after` deltas, so a test can
    act while a turn is in flight. `fail`, if given, is raised instead.
    `mood`, if given, is told to mood_callback before the first delta, as
    the real one tells a reply's leading tag.
    """

    def __init__(self, deltas=("Good evening", ", sir."), progress=(), images=(),
                 gate: threading.Event | None = None, pause_after: int = 1,
                 fail: BaseException | None = None, mood: str | None = None, by_then: str = ""):
        self.by_then = by_then
        self.deltas, self.progress, self.images = list(deltas), list(progress), list(images)
        self.gate, self.pause_after, self.fail, self.mood = gate, pause_after, fail, mood
        self.calls: list[dict] = []
        self.in_flight = threading.Event()

    def __call__(self, base_prompt, source, user_id, progress_callback=None, streaming_callback=None,
                 user_image_paths=None, workspace_root=None, channel_id=None, schedule_manager=None, *,
                 thread_id=None, display_name=None, channel_key=None, may_wait=False, cancel_event=None,
                 mood_callback=None, surface=None, private=False, act_callback=None,
                 relay=None, discord_id=None, about=None, quoted=None, answering=None, sent_at=None, earlier_images=0,
                 polls=None, events=None, plex=False):
        self.calls.append({k: v for k, v in locals().items() if k != "self"})
        # The mood first: a reply may name one and then fail.
        if self.mood is not None and mood_callback:
            mood_callback(self.mood)
        if self.fail is not None:
            raise self.fail
        for line in self.progress:
            line, *act = line if isinstance(line, tuple) else (line,)
            if act and act_callback:
                act_callback(*act)
            if progress_callback:
                progress_callback(line)
        said = ""
        for i, delta in enumerate(self.deltas):
            if cancel_event is not None and cancel_event.is_set():
                return self._result(said, interrupted=True)
            said += delta
            if streaming_callback:
                streaming_callback(delta, said, i == 0)
            if i + 1 == self.pause_after:
                self.in_flight.set()
                if self.gate is not None:
                    self.gate.wait(10)
        return self._result(said, interrupted=False)

    def _result(self, said, interrupted):
        text = f"{said.rstrip()}{mister_fritz.INTERRUPTED_MARK}".strip() if interrupted else said
        return {"text": text, "image_paths": list(self.images), "timestamp": "now", "by_then": self.by_then if interrupted else "",
                "interrupted": interrupted}


def companion_app(**knobs):
    """The admin panel's app with the companion knobs set as these tests need.

    Read at call time by companion_api and create_app, like is_admin reads its
    knobs, so patching fritz_utils is enough: no reload. A context manager
    yielding the app, so the patches end with the test.
    """
    values = {"COMPANION_ENABLED": True, "COMPANION_TOKEN": TOKEN, "COMPANION_MAX_CLIENTS": 2}
    values.update(knobs)
    stack = patch.multiple(fritz_utils, **values)

    class _Ctx:
        def __enter__(self):
            stack.start()
            return admin_panel.create_app(PANEL_PASSWORD, schedule_manager=None)

        def __exit__(self, *exc):
            stack.stop()

    return _Ctx()


def hello(**changes) -> dict:
    frame = {"type": "hello", "protocol": 1, "token": TOKEN,
             "client": {"id": "nick-pc", "name": "Nick's PC", "caps": ["text", "vrm"]}}
    frame.update(changes)
    return frame


def receive(ws, timeout: float = 10.0) -> dict:
    """ws.receive_json(), but a failure after `timeout` rather than a hang.

    A close from the server raises WebSocketDisconnect, as receive_json does.
    """
    box: dict = {}

    def run():
        try:
            box["frame"] = ws.receive_json()
        except BaseException as e:   # noqa: BLE001 - handed back to the test
            box["error"] = e

    reader = threading.Thread(target=run, daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        raise AssertionError(f"nothing from the server within {timeout}s")
    if "error" in box:
        raise box["error"]
    return box["frame"]


def wait_for(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


class CompanionTest(unittest.TestCase):
    """Builds the app, connects desks, and cleans up after itself."""

    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.audit = MagicMock()
        self.stack.enter_context(patch.object(companion_api, "audit_log", self.audit))
        # A store of names per test: identity_store caches names process-wide,
        # so otherwise a name an earlier test recorded could pass this one.
        names = self.stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        for name, value in (("SCHEDULE_DB", os.path.join(names, "names.db")),
                            ("_INITIALISED", False), ("_NAME_CACHE", {})):
            self.stack.enter_context(patch.object(identity_store, name, value))
        self.use(FakeAskStuff())
        # The brain can hear, and never through the real model.
        self.stack.enter_context(patch.object(companion_api, "_can_transcribe", lambda: True))
        self.hear(FakeTranscribe())

    def hear(self, fake: "FakeTranscribe") -> "FakeTranscribe":
        self.transcribe = fake
        self.stack.enter_context(patch.object(stt, "transcribe", fake))
        if fake.gate is not None:
            self.addCleanup(fake.gate.set)
        return fake

    def use(self, fake: FakeAskStuff) -> FakeAskStuff:
        self.fake = fake
        self.stack.enter_context(patch.object(mister_fritz, "ask_stuff", fake))
        if fake.gate is not None:
            # A gate left shut would hold a pool thread for its 10 s timeout.
            self.addCleanup(fake.gate.set)
        return fake

    def client(self, **knobs) -> TestClient:
        return TestClient(self.stack.enter_context(companion_app(**knobs)))

    def open(self, client: TestClient, **headers):
        return self.stack.enter_context(client.websocket_connect("/companion", headers=dict(headers)))

    def desk(self, via: TestClient | None = None, **hello_changes):
        """A connected desk past its welcome: (ws, welcome)."""
        ws = self.open(via or self.client())
        ws.send_json(hello(**hello_changes))
        welcome = receive(ws)
        self.assertEqual(welcome["type"], "welcome", welcome)
        return ws, welcome

    def closed_with(self, ws, timeout: float = 10.0) -> int:
        """The close code the server sends next; fails on any other frame."""
        with self.assertRaises(WebSocketDisconnect) as caught:
            frame = receive(ws, timeout)
            self.fail(f"expected a close, got {frame}")
        return caught.exception.code

    def turn(self, ws, turn_id="t1", text="good evening") -> list[dict]:
        """Says `text` and returns every frame up to its `state idle`."""
        ws.send_json({"type": "say", "turn_id": turn_id, "text": text})
        return self.until_idle(ws, turn_id)

    def until_idle(self, ws, turn_id, frames=()) -> list[dict]:
        """`frames`, then what comes, up to `turn_id` going idle."""
        frames = list(frames)
        while {"type": "state", "turn_id": turn_id, "state": "idle"} not in frames:
            frames.append(receive(ws))
        return frames

    def cancel(self, ws, turn_id) -> list[dict]:
        """Cancel `turn_id` and wait till the brain has read the cancel:
        frames are handled in order, so the pong to a ping sent after it
        means it was. Returns what came before the pong. A test that opens
        a turn's gate straight after sending a cancel can otherwise let
        the turn finish first, uninterrupted (CI, 13 December 2026)."""
        ws.send_json({"type": "cancel", "turn_id": turn_id})
        ws.send_json({"type": "ping", "t": 99})
        frames = []
        while (frame := receive(ws)) != {"type": "pong", "t": 99}:
            frames.append(frame)
        return frames


class TestTheFakeKeepsFaithWithAskStuff(unittest.TestCase):
    def test_it_takes_exactly_what_ask_stuff_takes(self):
        """Names, order, kinds and defaults. If ask_stuff changes, a fake that
        did not follow would let these tests call it in ways the real one
        would refuse, or miss a new keyword the route should pass."""
        def shape(fn):
            return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

        self.assertEqual(shape(FakeAskStuff.__call__)[1:], shape(mister_fritz.ask_stuff))

    def test_it_streams_deltas_with_restart_on_the_first(self):
        seen, notices = [], []
        fake = FakeAskStuff(deltas=("a", "b", "c"), progress=("Making enquiries",))
        result = fake("hi", MessageSource.DESKTOP_TEXT, "desktop-pc",
                      streaming_callback=lambda d, acc, r: seen.append((d, acc, r)),
                      progress_callback=notices.append)
        self.assertEqual(seen, [("a", "a", True), ("b", "ab", False), ("c", "abc", False)])
        self.assertEqual(notices, ["Making enquiries"])
        self.assertEqual(result, {"text": "abc", "image_paths": [], "timestamp": "now",
                                  "interrupted": False, "by_then": ""})

    def test_it_stops_between_deltas_when_cancelled(self):
        cancel, gate = threading.Event(), threading.Event()
        fake = FakeAskStuff(deltas=("one ", "two ", "three"), gate=gate, pause_after=1)
        box = {}
        t = threading.Thread(target=lambda: box.update(result=fake(
            "hi", MessageSource.DESKTOP_TEXT, "desktop-pc", cancel_event=cancel)))
        t.start()
        self.assertTrue(fake.in_flight.wait(5))
        cancel.set()
        gate.set()
        t.join(5)
        self.assertEqual(box["result"]["text"], "one" + mister_fritz.INTERRUPTED_MARK)
        self.assertIs(box["result"]["interrupted"], True)


class TestTheTokenWillBeTheOnlyGate(unittest.TestCase):
    """Basic auth, the CSP header and the same-origin check are all
    BaseHTTPMiddleware, which passes a non-HTTP scope straight through. So a
    WebSocket on the panel's app answers a client with no password and from
    any origin, and COMPANION_TOKEN is all that stands in front of
    /companion. If a middleware change ever stopped WebSockets here, the
    design would need revisiting, and this is where it would show."""

    def _probe(self, headers):
        async def echo(ws: WebSocket):
            await ws.accept()
            await ws.send_text("through")
            await ws.close()

        with companion_app() as app:
            app.router.routes.append(WebSocketRoute("/probe", echo))
            with TestClient(app).websocket_connect("/probe", headers=headers) as ws:
                return ws.receive_text()

    def test_no_password_and_no_origin_header(self):
        self.assertEqual(self._probe({}), "through")

    def test_a_cross_site_origin(self):
        """The HTTP side refuses this for a POST; a WebSocket never sees it."""
        self.assertEqual(self._probe({"sec-fetch-site": "cross-site", "origin": "https://evil.example"}),
                         "through")

    def test_while_the_same_app_still_guards_http(self):
        with companion_app() as app:
            client = TestClient(app)
            self.assertEqual(client.get("/").status_code, 401)
            self.assertEqual(client.get("/", auth=("anyone", PANEL_PASSWORD)).status_code, 200)


class TestTheRouteIsServedOnlyWhenSwitchedOn(CompanionTest):
    def test_off_or_without_a_token_there_is_no_route(self):
        for knobs in ({"COMPANION_ENABLED": False}, {"COMPANION_TOKEN": None}, {"COMPANION_TOKEN": ""}):
            with self.subTest(**knobs), companion_app(**knobs) as app:
                with self.assertRaises(WebSocketDisconnect):
                    with TestClient(app).websocket_connect("/companion"):
                        pass

    def test_on_with_a_token_it_is(self):
        ws, welcome = self.desk()
        self.assertEqual(welcome["protocol"], 1)


class TestHandshake(CompanionTest):
    def test_the_welcome_names_the_desk_and_its_own_thread(self):
        _ws, welcome = self.desk()
        self.assertEqual(welcome, {
            "type": "welcome", "protocol": 1, "identity": "desktop-nick-pc",
            "display_name": "Nick's PC", "server_caps": ["text", "audio-in", "speak-local", "widgets"],
            "thread_id": "desktop-nick-pc#desktop", "takes_cinema": False,
        })
        self.audit.assert_any_call("companion_connect", result="ok", user_id="desktop-nick-pc",
                                   client="desktop-nick-pc", peer=ANY)

    def test_a_linked_desk_is_the_linked_identity_and_keeps_its_name(self):
        """IDENTITY_LINKS is parsed at import, so the test patches the dict.
        The machine's name goes on the desk's own row, never on the person's."""
        identity_store.record("discord-1", "Nick", "discord")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}):
            ws, welcome = self.desk()
            self.assertEqual((welcome["identity"], welcome["display_name"], welcome["thread_id"]),
                             ("discord-1", "Nick", "discord-1#desktop"))
            self.turn(ws)
        self.assertEqual(identity_store.display_name("discord-1"), "Nick")
        self.assertEqual(identity_store.display_name("desktop-nick-pc"), "Nick's PC")
        call = self.fake.calls[0]
        # ask_stuff gets the unresolved id and follows the link itself, as it
        # does for every caller; the thread is the linked identity's desk.
        self.assertEqual((call["user_id"], call["thread_id"], call["display_name"]),
                         ("desktop-nick-pc", "discord-1#desktop", None))

    def test_the_connect_line_says_who_the_desk_is_and_why(self):
        """It is where an operator looks to see whether a link took."""
        for desk, identity, links, line in (
                ("desktop-nick-pc", "discord-1", {"desktop-nick-pc": "discord-1"},
                 "desktop-nick-pc connected as discord-1 (linked by IDENTITY_LINKS)"),
                ("desktop-venn", "desktop-venn", {}, "desktop-venn connected as itself"),
                # Links, but no desk's: nothing here could have been meant for it.
                ("desktop-venn", "desktop-venn", {"web-a": "discord-1"}, "desktop-venn connected as itself"),
                # Its own id linked to itself is not another desk.
                ("desktop-venn", "desktop-venn", {"desktop-venn": "desktop-venn"},
                 "desktop-venn connected as itself"),
                # An example copied with its desk's id, or this desk's misspelt.
                ("desktop-venn", "desktop-venn",
                 {"desktop-nick-pc": "discord-1", "web-a": "discord-1", "Desktop-Venn": "discord-1"},
                 "desktop-venn connected as itself: IDENTITY_LINKS links Desktop-Venn, desktop-nick-pc, "
                 "not this desk"),
                # Another desk linked TO this one: this is the desk the link names.
                ("desktop-a", "desktop-a", {"desktop-b": "desktop-a"},
                 "desktop-a connected as itself (desktop-b is linked to it)"),
                ("desktop-a", "desktop-a", {"desktop-c": "desktop-a", "desktop-b": "desktop-a"},
                 "desktop-a connected as itself (desktop-b, desktop-c are linked to it)"),
                ("desktop-a", "desktop-a", {"desktop-a b": "desktop-a"},
                 "desktop-a connected as itself ('desktop-a…' (2 more characters not shown) is linked to it)"),
                ("desktop-a", "desktop-a", {"desktop-b": "desktop-a", "desktop-c": "discord-1"},
                 "desktop-a connected as itself (desktop-b is linked to it): IDENTITY_LINKS links "
                 "desktop-c, not this desk"),
                # What IDENTITY_LINKS gave is said as startup says it.
                ("desktop-venn", "desktop-venn",
                 {"desktop-Nick PC": "discord-1", "desktop-a\nb": "discord-1", "desktop-" + "x" * 100: "discord-1",
                  "desktop-venn\u200b": "discord-1"},
                 "desktop-venn connected as itself: IDENTITY_LINKS links 'desktop-Nick…' (3 more characters "
                 "not shown), 'desktop-a…' (2 more characters not shown), 'desktop-venn\\u200b', "
                 "'desktop-" + "x" * 32 + "…' (68 more characters not shown), not this desk"),
                ("desktop-nick-pc", "discord-1\ndesktop-laptop=discord-1",
                 {"desktop-nick-pc": "discord-1\ndesktop-laptop=discord-1"},
                 "desktop-nick-pc connected as 'discord-1…' (25 more characters not shown) (linked by "
                 "IDENTITY_LINKS)")):
            with self.subTest(links=links), patch.object(fritz_utils, "IDENTITY_LINKS", links):
                self.assertEqual(companion_api._connected_as(desk, identity), line)

    def test_the_handshake_logs_the_connect_line(self):
        for links, line in (({"desktop-nick-pc": "discord-1"},
                             "desktop-nick-pc connected as discord-1 (linked by IDENTITY_LINKS)"),
                            ({"desktop-other": "discord-1"},
                             "desktop-nick-pc connected as itself: IDENTITY_LINKS links desktop-other, "
                             "not this desk")):
            with self.subTest(links=links), patch.dict(fritz_utils.IDENTITY_LINKS, links), \
                 self.assertLogs("companion_api", level="INFO") as logs:
                self.desk()
            self.assertIn(f"INFO:companion_api:companion: {line}", logs.output)

    def test_a_wrong_token_is_closed_4401(self):
        for token in ("wrong", TOKEN[:-1], TOKEN + "x", "", "tökén-ünïcode"):
            with self.subTest(token=token):
                ws = self.open(self.client())
                ws.send_json(hello(token=token))
                self.assertEqual(self.closed_with(ws), 4401)
        self.audit.assert_any_call("companion_connect", result="bad_token", client="nick-pc", peer=ANY)

    def test_no_hello_in_time_is_closed_4408(self):
        with patch.object(companion_api, "HELLO_TIMEOUT_S", 0.2):
            ws = self.open(self.client())
            started = time.monotonic()
            self.assertEqual(self.closed_with(ws), 4408)
            self.assertLess(time.monotonic() - started, 5)

    def test_anything_but_a_hello_first_is_closed_4400(self):
        firsts = ["not json", json.dumps({"type": "say", "turn_id": "t1", "text": "hi"}),
                  json.dumps({"type": "nope"}), json.dumps({k: v for k, v in hello().items() if k != "client"}),
                  json.dumps(hello(client={"id": "Nick PC!", "name": "x", "caps": []})), b"\x00\x01"]
        for first in firsts:
            with self.subTest(first=first):
                ws = self.open(self.client())
                ws.send_bytes(first) if isinstance(first, bytes) else ws.send_text(first)
                self.assertEqual(self.closed_with(ws), 4400)

    def test_a_protocol_this_server_does_not_speak_is_closed_4426(self):
        ws = self.open(self.client())
        ws.send_json(hello(protocol=2))
        self.assertEqual(self.closed_with(ws), 4426)

    def test_the_token_is_checked_before_the_protocol(self):
        """A stranger learns nothing about this server, not even its version."""
        ws = self.open(self.client())
        ws.send_json(hello(protocol=2, token="wrong"))
        self.assertEqual(self.closed_with(ws), 4401)

    def test_one_more_than_the_maximum_is_closed_4409(self):
        """At values other than the default too, so a hard-coded 2 fails."""
        for most in (1, 2, 3):
            with self.subTest(most=most), contextlib.ExitStack() as desks:
                client = self.client(COMPANION_MAX_CLIENTS=most)
                admitted = []
                for n in range(most):
                    ws = desks.enter_context(client.websocket_connect("/companion"))
                    ws.send_json(hello(client={"id": f"desk-{n}", "name": "Desk", "caps": ["text"]}))
                    self.assertEqual(receive(ws)["type"], "welcome")
                    admitted.append(ws)
                one_more = desks.enter_context(client.websocket_connect("/companion"))
                one_more.send_json(hello())
                self.assertEqual(self.closed_with(one_more), 4409)
                # A desk that leaves gives its place back.
                admitted[0].close(1000)
                self.assertTrue(wait_for(lambda: len(companion_api._SESSIONS) == most - 1))
                again = desks.enter_context(client.websocket_connect("/companion"))
                again.send_json(hello())
                self.assertEqual(receive(again)["type"], "welcome")
            self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))

    def test_a_newer_hello_this_version_cannot_read_is_still_4426(self):
        """A later protocol may add a cap v1's models refuse; its client
        should hear "not this version", not "bad frame"."""
        newer = hello(protocol=2, client={"id": "nick-pc", "name": "PC", "caps": ["text", "screen"]})
        ws = self.open(self.client())
        ws.send_json(newer)
        self.assertEqual(self.closed_with(ws), 4426)
        # Only with the right token, and only for another version.
        for frame in ({**newer, "token": "wrong"}, {**newer, "protocol": 1}, {**newer, "protocol": "2"}):
            with self.subTest(frame=frame):
                ws = self.open(self.client())
                ws.send_json(frame)
                self.assertEqual(self.closed_with(ws), 4400)

    def test_an_oversized_first_frame_is_refused_unread(self):
        """Not parsed as a frame, and not as JSON to look for a newer
        protocol either: the cap is there because parsing runs on the loop."""
        parse = MagicMock(side_effect=companion_api.parse_client_frame)
        skew = MagicMock(side_effect=companion_api._newer_hello)
        with patch.object(companion_api, "parse_client_frame", parse), \
             patch.object(companion_api, "_newer_hello", skew):
            for frame in (hello(), hello(protocol=2)):
                with self.subTest(protocol=frame["protocol"]):
                    ws = self.open(self.client())
                    ws.send_text(json.dumps(frame) + " " * companion_api.MAX_TEXT_FRAME_CHARS)
                    self.assertEqual(self.closed_with(ws), 4400)
        parse.assert_not_called()
        skew.assert_not_called()

    def test_a_bad_first_frame_cannot_write_lines_into_the_log(self):
        """pydantic quotes the client's `type` in its message."""
        forged = "x'\n2026-11-11 09:00:00,000 WARNING companion_api companion: discord-1 connected"
        with self.assertLogs("companion_api", level="INFO") as logs:
            ws = self.open(self.client())
            ws.send_json({"type": forged})
            self.assertEqual(self.closed_with(ws), 4400)
        self.assertTrue(logs.records)
        for record in logs.records:
            self.assertNotIn("\n", record.getMessage())

    def test_no_password_and_no_origin_needed(self):
        """The middleware premise, on /companion itself."""
        client = self.client()
        for headers in ({}, {"sec-fetch-site": "cross-site", "origin": "https://evil.example"}):
            with self.subTest(headers=headers):
                ws = self.open(client, **headers)
                ws.send_json(hello())
                self.assertEqual(receive(ws)["type"], "welcome")


class TestTurns(CompanionTest):
    def test_a_streamed_turn(self):
        self.use(FakeAskStuff(deltas=("Good evening", ", sir."), progress=("Making enquiries",)))
        ws, _ = self.desk()
        self.assertEqual(self.turn(ws, "7f3", "good evening"), [
            {"type": "state", "turn_id": "7f3", "state": "thinking"},
            {"type": "progress", "turn_id": "7f3", "text": "Making enquiries", "act": None, "card": None},
            {"type": "token", "turn_id": "7f3", "delta": "Good evening", "restart": True},
            {"type": "token", "turn_id": "7f3", "delta": ", sir.", "restart": False},
            {"type": "done", "turn_id": "7f3", "text": "Good evening, sir.", "images": [],
             "interrupted": False, "by_then": ""},
            {"type": "state", "turn_id": "7f3", "state": "idle"},
        ])
        call = self.fake.calls[0]
        self.assertEqual((call["base_prompt"], call["source"], call["user_id"], call["thread_id"]),
                         ("good evening", MessageSource.DESKTOP_TEXT, "desktop-nick-pc",
                          "desktop-nick-pc#desktop"))
        self.assertIsNone(call["display_name"])
        self.assertIsInstance(call["cancel_event"], threading.Event)
        # Only its owner reads a desk (plans/15-guild-wars-2.md, G5).
        self.assertEqual((call["surface"], call["private"]), ("desk", True))
        self.audit.assert_any_call("companion_turn", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                   chars=12, result="ok", reply_chars=18, images=0, seconds=ANY)

    def test_a_notice_names_what_he_does_meanwhile(self):
        """One frame for the two callbacks. An act is its own notice's: the
        next tool's, which has none, isn't given it."""
        self.use(FakeAskStuff(progress=(("Consulting the library", "read", None),
                                        ("Seeing to the note", "place", "desk"),
                                        "Something without an act")))
        ws, _ = self.desk()
        told = [f for f in self.turn(ws, "7f3", "good evening") if f["type"] == "progress"]
        self.assertEqual(told, [
            {"type": "progress", "turn_id": "7f3", "text": "Consulting the library", "act": "read", "card": None},
            {"type": "progress", "turn_id": "7f3", "text": "Seeing to the note", "act": "place", "card": "desk"},
            {"type": "progress", "turn_id": "7f3", "text": "Something without an act", "act": None, "card": None},
        ])

    def test_what_is_said_is_stripped(self):
        ws, _ = self.desk()
        self.turn(ws, text="  good evening \n")
        self.assertEqual(self.fake.calls[0]["base_prompt"], "good evening")

    def test_one_turn_after_another(self):
        ws, _ = self.desk()
        for turn_id in ("a", "b", "c"):
            self.assertEqual(self.turn(ws, turn_id)[-2]["type"], "done")
        self.assertEqual(len(self.fake.calls), 3)

    def test_a_say_while_a_turn_runs_is_busy(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "first", "text": "one"})
        self.assertEqual(receive(ws)["state"], "thinking")
        self.assertEqual(receive(ws)["delta"], "Good evening")
        ws.send_json({"type": "say", "turn_id": "second", "text": "two"})
        busy = receive(ws)
        self.assertEqual((busy["type"], busy["turn_id"], busy["code"]), ("error", "second", "busy"))
        gate.set()
        rest = self.until_idle(ws, "first")
        self.assertEqual([f["type"] for f in rest], ["token", "done", "state"])
        self.assertEqual(len(self.fake.calls), 1)

    def test_cancel_mid_stream(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("one ", "two ", "three"), gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "count"})
        self.assertEqual(receive(ws)["state"], "thinking")
        self.assertEqual(receive(ws)["delta"], "one ")
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        # Frames are handled in order: the pong means the cancel was too.
        ws.send_json({"type": "ping", "t": 1})
        self.assertEqual(receive(ws), {"type": "pong", "t": 1})
        self.assertTrue(self.fake.calls[0]["cancel_event"].is_set())
        gate.set()
        done, idle = self.until_idle(ws, "t1")
        self.assertEqual(done, {"type": "done", "turn_id": "t1", "text": "one" + mister_fritz.INTERRUPTED_MARK,
                                "images": [], "interrupted": True, "by_then": ""})
        self.assertEqual(idle["state"], "idle")
        self.audit.assert_any_call("companion_turn", user_id=ANY, client=ANY, chars=5,
                                   result="interrupted", reply_chars=ANY, images=0, seconds=ANY)

    def test_what_a_cancelled_turn_had_done_is_told_apart(self):
        """After Never mind the desk shows none of its text (plan 27, no. 35)."""
        gate = threading.Event()
        by_then = "By then I had already set a reminder for four."
        self.use(FakeAskStuff(gate=gate, by_then=by_then))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "remind me at four"})
        self.assertTrue(self.fake.in_flight.wait(10))
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        ws.send_json({"type": "ping", "t": 1})
        while receive(ws)["type"] != "pong":
            pass
        gate.set()
        self.assertEqual(self.until_idle(ws, "t1")[-2]["by_then"], by_then)

    def test_the_turn_after_a_cancelled_one_runs_whole(self):
        """Each turn has its own cancel; one shared per session would make
        every turn after the first barge-in come back interrupted."""
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "one"})
        receive(ws), receive(ws)
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        ws.send_json({"type": "ping", "t": 4})
        self.assertEqual(receive(ws)["type"], "pong")
        gate.set()
        self.assertTrue(self.until_idle(ws, "t1")[-2]["interrupted"])
        self.assertFalse(self.turn(ws, "t2")[-2]["interrupted"])
        first, second = (call["cancel_event"] for call in self.fake.calls)
        self.assertIsNot(first, second)
        self.assertFalse(second.is_set())

    def barge_in(self, ws, *frames):
        """Says t1, waits for its first token, then sends `frames` in one go."""
        ws.send_json({"type": "say", "turn_id": "t1", "text": "one"})
        self.assertEqual(receive(ws)["state"], "thinking")
        self.assertEqual(receive(ws)["delta"], "Good evening")
        for frame in frames:
            ws.send_json(frame)
        ws.send_json({"type": "ping", "t": 5})
        frames_before_pong = []
        while (frame := receive(ws))["type"] != "pong":
            frames_before_pong.append(frame)
        return frames_before_pong

    def test_barge_in_cancel_and_say_in_one_go(self):
        """§ 2.2: barge-in is cancel plus a new turn, sent together. The new
        say waits for the cancelled turn to end, then runs."""
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        self.assertEqual(self.barge_in(ws, {"type": "cancel", "turn_id": "t1"},
                                       {"type": "say", "turn_id": "t2", "text": "two"}), [])
        came = time.time()
        time.sleep(0.05)
        gate.set()
        frames = self.until_idle(ws, "t1") + self.until_idle(ws, "t2")
        self.assertEqual([(f["type"], f["turn_id"]) for f in frames], [
            ("done", "t1"), ("state", "t1"), ("state", "t2"), ("token", "t2"), ("token", "t2"),
            ("done", "t2"), ("state", "t2")])
        self.assertTrue(frames[0]["interrupted"])
        self.assertEqual(frames[2]["state"], "thinking")
        self.assertEqual((frames[5]["text"], frames[5]["interrupted"]), ("Good evening, sir.", False))
        self.assertEqual([c["base_prompt"] for c in self.fake.calls], ["one", "two"])
        self.assertLessEqual(self.fake.calls[1]["sent_at"], came, "when it was sent, and not when it began")

    def test_only_one_say_waits_behind_a_cancel(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        early = self.barge_in(ws, {"type": "cancel", "turn_id": "t1"},
                              {"type": "say", "turn_id": "t2", "text": "two"},
                              {"type": "say", "turn_id": "t3", "text": "three"})
        self.assertEqual([(f["type"], f["turn_id"], f["code"]) for f in early], [("error", "t3", "busy")])
        gate.set()
        self.until_idle(ws, "t1"), self.until_idle(ws, "t2")
        self.assertEqual([c["base_prompt"] for c in self.fake.calls], ["one", "two"])

    def test_a_say_waiting_behind_a_cancel_can_be_cancelled(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        early = self.barge_in(ws, {"type": "cancel", "turn_id": "t1"},
                              {"type": "say", "turn_id": "t2", "text": "two"},
                              {"type": "cancel", "turn_id": "t2"})
        self.assertEqual(early, [{"type": "done", "turn_id": "t2", "text": "", "images": [], "interrupted": True, "by_then": ""},
                                 {"type": "state", "turn_id": "t2", "state": "idle"}])
        gate.set()
        self.assertTrue(self.until_idle(ws, "t1")[-2]["interrupted"])
        ws.send_json({"type": "ping", "t": 6})
        self.assertEqual(receive(ws)["type"], "pong")
        self.assertEqual([c["base_prompt"] for c in self.fake.calls], ["one"])

    def test_a_say_without_a_cancel_before_it_is_still_busy(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        early = self.barge_in(ws, {"type": "say", "turn_id": "t2", "text": "two"},
                              {"type": "cancel", "turn_id": "t1"})
        self.assertEqual([(f["type"], f["turn_id"], f["code"]) for f in early], [("error", "t2", "busy")])
        gate.set()
        self.until_idle(ws, "t1")
        ws.send_json({"type": "ping", "t": 7})
        self.assertEqual(receive(ws)["type"], "pong")
        self.assertEqual(len(self.fake.calls), 1)

    def test_a_desk_that_goes_drops_the_say_waiting_behind_a_cancel(self):
        gate = threading.Event()
        fake = self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        self.barge_in(ws, {"type": "cancel", "turn_id": "t1"}, {"type": "say", "turn_id": "t2", "text": "two"})
        ws.close(1000)
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))
        gate.set()
        self.assertFalse(wait_for(lambda: len(fake.calls) > 1, timeout=1.0), "the waiting say ran for nobody")
        self.assertEqual([c["base_prompt"] for c in fake.calls], ["one"])

    def test_a_turn_cancelled_before_it_reaches_the_model_never_does(self):
        """Its pool thread came free only after the cancel, or after its desk
        left: it is not handed to ask_stuff, so nothing is recorded."""
        turn = companion_api._Turn("t1")
        turn.cancel.set()
        session = type("S", (), {"identity": "desktop-pc", "canonical_id": "desktop-pc",
                                 "thread_id": "desktop-pc#desktop", "send_from_thread": print})()
        self.assertEqual(companion_api._ask(session, turn, "hello", MessageSource.DESKTOP_TEXT), ("", [], True, ""))
        self.assertEqual(self.fake.calls, [])
        self.audit.assert_called_once_with("companion_turn", user_id="desktop-pc", client="desktop-pc",
                                           chars=5, result="cancelled_before_start")

    def test_a_cancel_for_another_turn_is_ignored(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "hello"})
        receive(ws), receive(ws)
        for other in ("t0", "t2"):
            ws.send_json({"type": "cancel", "turn_id": other})
        ws.send_json({"type": "ping", "t": 2})
        self.assertEqual(receive(ws)["type"], "pong")
        self.assertFalse(self.fake.calls[0]["cancel_event"].is_set())
        gate.set()
        self.assertFalse(self.until_idle(ws, "t1")[-2]["interrupted"])

    def test_a_cancel_after_the_turn_is_over_is_ignored(self):
        ws, _ = self.desk()
        self.turn(ws, "t1")
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        ws.send_json({"type": "ping", "t": 3})
        self.assertEqual(receive(ws), {"type": "pong", "t": 3})

    def test_a_turn_with_no_model_to_ask_says_what_to_do(self):
        """The likeliest failure of a new install, or of a day Ollama didn't
        start: the desk is its owner's, who can put it right."""
        for wrong, says in ((OllamaAway("refused"), "I can't reach Ollama"),
                            (ModelMissing("gemma4-fritz", "model 'gemma4-fritz' not found"), "`gemma4-fritz`")):
            with self.subTest(says):
                self.use(FakeAskStuff(fail=wrong))
                ws, _ = self.desk()
                with self.assertLogs("bot_adapters", level="ERROR"):
                    error = self.turn(ws, "t1")[1]
                self.assertEqual((error["type"], error["code"]), ("error", "turn_failed"))
                self.assertIn(says, error["text"])
                self.assertNotIn("go to plan", error["text"])
                self.assertRegex(error["text"], r"\(ref `\w+`\)$")

    def test_a_failed_turn_is_an_error_in_fritz_s_words(self):
        self.use(FakeAskStuff(fail=RuntimeError(r"secret detail at C:\private\path")))
        ws, _ = self.desk()
        with self.assertLogs("bot_adapters", level="ERROR"):
            frames = self.turn(ws, "t1")
        self.assertEqual([f["type"] for f in frames], ["state", "error", "state"])
        error = frames[1]
        self.assertEqual((error["turn_id"], error["code"]), ("t1", "turn_failed"))
        self.assertIn("ref", error["text"])
        self.assertNotIn("secret", error["text"])
        self.audit.assert_any_call("companion_turn", user_id=ANY, client=ANY, chars=12, result="error",
                                   error=r"secret detail at C:\private\path")
        # The session goes on.
        self.use(FakeAskStuff())
        self.assertEqual(self.turn(ws, "t2")[-2]["type"], "done")

    def test_a_desk_that_goes_stops_its_turn(self):
        gate = threading.Event()
        fake = self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "hello"})
        self.assertTrue(fake.in_flight.wait(5))
        ws.close(1000)
        self.assertTrue(wait_for(lambda: fake.calls[0]["cancel_event"].is_set()),
                        "the model was left generating for nobody")
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))

    def test_a_turn_s_images_arrive_as_data_urls(self):
        with tempfile.TemporaryDirectory() as parent, tempfile.TemporaryDirectory() as elsewhere:
            png = b"\x89PNG\r\n\x1a\n" + b"pixels"
            root = os.path.join(parent, "output")
            shown = os.path.join(root, "gen", "cat.png")
            # A sibling whose name starts with the root's: inside only by
            # string prefix, which the check must not mistake for inside.
            sibling = os.path.join(parent, "output_old", "cat.png")
            for path, data in ((shown, png), (os.path.join(root, "notes.txt"), b"text"),
                               (os.path.join(elsewhere, "secret.png"), png), (sibling, png)):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
            self.use(FakeAskStuff(images=(shown, os.path.join(root, "notes.txt"),
                                          os.path.join(elsewhere, "secret.png"), sibling,
                                          os.path.join(root, "gone.png"))))
            with patch.object(admin_panel, "_chat_asset_roots", lambda: [os.path.abspath(root)]), \
                 self.assertLogs("companion_api", level="WARNING") as logs:
                ws, _ = self.desk()
                done = self.turn(ws)[-2]
        self.assertEqual(done["images"], ["data:image/png;base64," + base64.b64encode(png).decode()])
        self.assertEqual(len(logs.output), 4, logs.output)

    def test_an_image_too_large_is_left_out(self):
        with tempfile.TemporaryDirectory() as root:
            big = os.path.join(root, "big.png")
            with open(big, "wb") as f:
                f.write(b"x" * 101)
            self.use(FakeAskStuff(images=(big,)))
            with patch.object(admin_panel, "_chat_asset_roots", lambda: [os.path.abspath(root)]), \
                 patch.object(companion_api, "IMAGE_MAX_BYTES", 100), \
                 self.assertLogs("companion_api", level="WARNING"):
                ws, _ = self.desk()
                self.assertEqual(self.turn(ws)[-2]["images"], [])


class TestFrames(CompanionTest):
    def test_a_ping_is_answered_with_its_own_t(self):
        ws, _ = self.desk()
        ws.send_json({"type": "ping", "t": 1731370000123})
        self.assertEqual(receive(ws), {"type": "pong", "t": 1731370000123})

    def test_two_unanswered_pings_close_the_session_4000(self):
        with patch.object(companion_api, "PING_EVERY_S", 0.05):
            ws, _ = self.desk()
            self.assertEqual(receive(ws)["type"], "ping")
            self.assertEqual(receive(ws)["type"], "ping")
            self.assertEqual(self.closed_with(ws), 4000)

    def test_answered_pings_keep_it_open(self):
        with patch.object(companion_api, "PING_EVERY_S", 0.2):
            ws, _ = self.desk()
            for _ in range(4):
                ping = receive(ws)
                self.assertEqual(ping["type"], "ping")
                self.assertIsInstance(ping["t"], int)
                ws.send_json({"type": "pong", "t": ping["t"]})
            self.assertEqual(receive(ws)["type"], "ping")
            self.assertEqual(receive(ws)["type"], "ping")
            self.assertEqual(self.closed_with(ws), 4000)

    def test_a_bad_frame_is_answered_and_the_session_goes_on(self):
        ws, _ = self.desk()
        with self.assertLogs("companion_api", level="WARNING"):
            for raw in ("not json", json.dumps({"type": "nope"}), json.dumps([1, 2])):
                ws.send_text(raw)
                error = receive(ws)
                self.assertEqual((error["type"], error["code"], error["turn_id"]), ("error", "bad_frame", None))
                self.assertNotIn("nope", error["text"])
            # A say that names its turn is answered under that turn, which
            # the client is waiting on, though the frame itself is refused.
            for bad in ({"text": ""}, {"text": "   "}, {"text": "x" * 8001}, {}):
                ws.send_json({"type": "say", "turn_id": "t9", **bad})
                error = receive(ws)
                self.assertEqual((error["code"], error["turn_id"]), ("bad_frame", "t9"))
            ws.send_json({"type": "say", "turn_id": "not a turn id!", "text": "hi"})
            self.assertIsNone(receive(ws)["turn_id"])
        self.assertEqual(self.turn(ws)[-2]["type"], "done")
        self.assertEqual(len(self.fake.calls), 1)

    def test_an_oversized_frame_is_refused_unread_and_the_session_goes_on(self):
        ws, _ = self.desk()
        parse = MagicMock(side_effect=companion_api.parse_client_frame)
        with patch.object(companion_api, "parse_client_frame", parse), \
             self.assertLogs("companion_api", level="WARNING"):
            ws.send_text(json.dumps({"type": "say", "turn_id": "t1", "text": "x"})
                         + " " * companion_api.MAX_TEXT_FRAME_CHARS)
            error = receive(ws)
        self.assertEqual((error["code"], error["turn_id"]), ("bad_frame", "t1"))
        parse.assert_not_called()
        # The turn it names is found near either end, never by reading it all.
        pad = " " * companion_api.MAX_TEXT_FRAME_CHARS
        with self.assertLogs("companion_api", level="WARNING"):
            for raw, named in (('{"text":"x"' + pad + ',"turn_id":"t2","type":"say"}', "t2"),
                               ('{"type":"say","text":"' + "x" * 2000 + '","turn_id":"t3"' + pad + "}", None),
                               ('{"type":"say","turn_id":"bad id!"' + pad + "}", None)):
                ws.send_text(raw)
                self.assertEqual(receive(ws)["turn_id"], named)
        # The longest say there is still fits, however its client escapes it.
        longest = json.dumps({"type": "say", "turn_id": "t" * 64, "text": "\U0001F600" * 8000}, ensure_ascii=True)
        self.assertLess(len(longest), companion_api.MAX_TEXT_FRAME_CHARS)
        self.assertEqual(self.turn(ws)[-2]["type"], "done")

    def test_a_bad_frame_mid_session_cannot_write_lines_into_the_log(self):
        ws, _ = self.desk()
        forged = "x'\n2026-11-11 09:00:00,000 WARNING companion_api companion: discord-1 connected"
        with self.assertLogs("companion_api", level="WARNING") as logs:
            ws.send_json({"type": forged})
            self.assertEqual(receive(ws)["code"], "bad_frame")
        for record in logs.records:
            self.assertNotIn("\n", record.getMessage())

    def test_a_second_hello_is_a_bad_frame(self):
        ws, _ = self.desk()
        with self.assertLogs("companion_api", level="WARNING"):
            ws.send_json(hello())
            self.assertEqual(receive(ws)["code"], "bad_frame")

    def test_a_subscribe_naming_too_many_is_a_bad_frame(self):
        ws, welcome = self.desk()
        self.assertIn("widgets", welcome["server_caps"])
        ws.send_json({"type": "subscribe", "widgets": ["clock"] * 9})
        error = receive(ws)
        self.assertEqual((error["code"], error["turn_id"]), ("bad_frame", None))


class FakeTranscribe:
    """Stands in for stt.transcribe in the companion's tests.

    Records each WAV it is given (rate, channels, sample width, frames) and
    its path, and answers `heard`: what it made out, "" for no speech, None
    for a failure, as the real one does. `gate`, if given, is waited on first,
    so a test can act while a clip is being heard.
    """

    def __init__(self, heard="what time is it", gate: threading.Event | None = None):
        self.heard, self.gate = heard, gate
        self.clips: list[tuple[int, int, int, bytes]] = []
        self.paths: list[str] = []
        self.in_flight = threading.Event()

    def __call__(self, audio_file_path):
        self.paths.append(audio_file_path)
        with wave.open(audio_file_path, "rb") as w:
            self.clips.append((w.getframerate(), w.getnchannels(), w.getsampwidth(),
                               w.readframes(w.getnframes())))
        self.in_flight.set()
        if self.gate is not None:
            self.gate.wait(10)
        return self.heard


SECOND = b"\x01\x00" * 16000     # a second of 16 kHz mono PCM16


class TestTheAudioTurn(CompanionTest):
    """A push-to-talk clip: binary frames, then audio_end naming its turn."""

    def speak(self, ws, turn_id="a1", pcm=SECOND, pieces=2, **end):
        step = max(2, (len(pcm) // pieces) // 2 * 2)
        for at in range(0, len(pcm), step):
            ws.send_bytes(pcm[at:at + step])
        ws.send_json({"type": "audio_end", "turn_id": turn_id, **end})

    def test_the_welcome_offers_audio_in_only_once_it_can_transcribe(self):
        _ws, welcome = self.desk()
        self.assertIn("audio-in", welcome["server_caps"])
        with patch.object(companion_api, "_can_transcribe", lambda: False):
            ws, welcome = self.desk()
            self.assertNotIn("audio-in", welcome["server_caps"])
            self.speak(ws)       # its binary frames dropped unread
            error = receive(ws)
        self.assertEqual((error["type"], error["code"], error["turn_id"], error["text"]),
                         ("error", "bad_frame", "a1", companion_api._COPY_NO_EARS))
        self.assertEqual(self.transcribe.clips, [])
        # The real test: whether faster-whisper is installed.
        import importlib.util
        with patch.object(importlib.util, "find_spec", lambda name: None if name == "faster_whisper" else object()):
            self.assertFalse(CAN_TRANSCRIBE())
        with patch.object(importlib.util, "find_spec", lambda name: object()):
            self.assertTrue(CAN_TRANSCRIBE())

    def test_a_clip_is_heard_then_answered_as_a_voice_turn(self):
        ws, _ = self.desk()
        self.speak(ws, pcm=SECOND, pieces=3)
        frames = self.until_idle(ws, "a1")
        self.assertEqual([(f["type"], f.get("state")) for f in frames],
                         [("state", "transcribing"), ("stt", None), ("state", "thinking"),
                          ("token", None), ("token", None), ("done", None), ("state", "idle")])
        self.assertEqual(frames[1], {"type": "stt", "turn_id": "a1", "text": "what time is it"})
        self.assertEqual(frames[5]["text"], "Good evening, sir.")
        (call,) = self.fake.calls
        self.assertEqual((call["base_prompt"], call["source"], call["user_id"], call["thread_id"]),
                         ("what time is it", MessageSource.DESKTOP_VOICE, "desktop-nick-pc",
                          "desktop-nick-pc#desktop"))
        # The clip, whole and as it came, in a WAV of its own, gone after.
        self.assertEqual(self.transcribe.clips, [(16000, 1, 2, SECOND)])
        self.assertFalse(os.path.exists(self.transcribe.paths[0]))
        self.audit.assert_any_call("companion_audio", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                   audio_seconds=1.0, chars=15, result="ok", seconds=ANY)
        self.assertNotIn("what time is it", repr(self.audit.call_args_list), "what was said is never logged")

    def held(self, ws) -> int:
        """How many bytes of clip the desk's session holds once every frame
        sent before now is read (a ping's pong comes after them)."""
        ws.send_json({"type": "ping", "t": 7})
        self.assertEqual(receive(ws), {"type": "pong", "t": 7})
        with companion_api._SESSIONS_LOCK:
            (session,) = companion_api._SESSIONS
        return len(session.audio)

    def test_no_clip_is_held_past_its_limit_or_unoffered(self):
        ws, _ = self.desk()
        ws.send_bytes(SECOND)
        self.assertEqual(self.held(ws), len(SECOND))
        with self.assertLogs("companion_api", level="WARNING"):
            ws.send_bytes(b"\x00\x00" * (companion_api.AUDIO_MAX_BYTES // 2))
            self.assertEqual(self.held(ws), 0, "dropped whole the moment it outgrew the limit")
        ws.send_bytes(SECOND)
        self.assertEqual(self.held(ws), 0, "nor any more of it until its audio_end")
        ws.close()
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))
        with patch.object(companion_api, "_can_transcribe", lambda: False):
            ws, _ = self.desk()
            ws.send_bytes(SECOND)
            self.assertEqual(self.held(ws), 0, "without audio-in, never held")

    def test_what_was_heard_is_said_and_asked_trimmed(self):
        self.hear(FakeTranscribe("  what time is it \n"))
        ws, _ = self.desk()
        self.speak(ws)
        frames = self.until_idle(ws, "a1")
        self.assertEqual(frames[1], {"type": "stt", "turn_id": "a1", "text": "what time is it"})
        self.assertEqual(self.fake.calls[0]["base_prompt"], "what time is it")

    def test_the_next_clip_starts_empty(self):
        ws, _ = self.desk()
        self.speak(ws, "a1", SECOND)
        self.until_idle(ws, "a1")
        self.speak(ws, "a2", SECOND[:3200], pieces=1)
        self.until_idle(ws, "a2")
        self.assertEqual([c[3] for c in self.transcribe.clips], [SECOND, SECOND[:3200]])

    def test_nothing_heard_or_a_failure_ends_it_stt_failed(self):
        ws, _ = self.desk()
        for turn_id, heard in (("s1", ""), ("s2", "   ")):
            self.hear(FakeTranscribe(heard))
            self.speak(ws, turn_id)
            frames = self.until_idle(ws, turn_id)
            self.assertEqual([f["type"] for f in frames], ["state", "error", "state"], heard)
            self.assertEqual((frames[1]["code"], frames[1]["text"], frames[1]["silent"]),
                             ("stt_failed", companion_api._COPY_SILENCE, True))
            self.audit.assert_any_call("companion_audio", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                       audio_seconds=1.0, chars=0, result="silent", seconds=ANY)
        self.hear(FakeTranscribe(None))
        with self.assertLogs(level="ERROR"):
            self.speak(ws, "a1")
            frames = self.until_idle(ws, "a1")
        self.assertEqual([f["type"] for f in frames], ["state", "error", "state"])
        self.assertEqual((frames[1]["code"], frames[1]["silent"]), ("stt_failed", False), "not the microphone's doing")
        self.assertTrue(frames[1]["text"].startswith(companion_api._COPY_NOT_HEARD), frames[1]["text"])
        self.assertIn("(ref `", frames[1]["text"])
        self.audit.assert_any_call("companion_audio", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                   audio_seconds=1.0, chars=0, result="failed", seconds=ANY)
        self.assertEqual(self.fake.calls, [], "nothing heard reaches the model")

    def test_a_clip_that_cannot_be_one_is_a_bad_frame(self):
        ws, _ = self.desk()
        for turn_id, pcm, end in (("e1", b"", {}), ("e2", b"\x01\x00\x02", {}),
                                  ("e3", SECOND, {"sample_rate": 44100}), ("e4", SECOND, {"channels": 2})):
            with self.assertLogs("companion_api", level="WARNING"):
                self.speak(ws, turn_id, pcm, pieces=1, **end)
                error = receive(ws)
            self.assertEqual((error["type"], error["code"], error["turn_id"], error["text"]),
                             ("error", "bad_frame", turn_id, companion_api._COPY_BAD_FRAME))
        self.assertEqual(self.transcribe.clips, [])

    def test_a_clip_too_long_is_dropped_whole_and_said(self):
        ws, _ = self.desk()
        whole = b"\x00\x00" * (companion_api.AUDIO_MAX_BYTES // 2)
        with self.assertLogs("companion_api", level="WARNING"):
            ws.send_bytes(whole)
            ws.send_bytes(b"\x00\x00")      # one sample too many
            ws.send_bytes(SECOND)             # and the rest, still dropped
            ws.send_json({"type": "audio_end", "turn_id": "l1"})
            error = receive(ws)
        self.assertEqual((error["code"], error["turn_id"], error["text"]),
                         ("bad_frame", "l1", companion_api._COPY_TOO_LONG))
        # Exactly the limit is heard, and the clip after starts afresh.
        self.speak(ws, "l2", whole, pieces=4)
        self.until_idle(ws, "l2")
        self.assertEqual(len(self.transcribe.clips[0][3]), companion_api.AUDIO_MAX_BYTES)

    def test_a_clip_while_a_turn_runs_is_busy_and_after_a_cancel_waits(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("Well", ", sir", "."), gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "good evening"})
        self.assertTrue(self.fake.in_flight.wait(10))
        self.speak(ws, "a2")
        frames = []
        while not any(f.get("turn_id") == "a2" for f in frames):
            frames.append(receive(ws))
        self.assertEqual((frames[-1]["type"], frames[-1]["code"]), ("error", "busy"))
        # Barge-in by voice: the desktop sends the cancel and the clip in one go.
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        self.speak(ws, "a3")
        gate.set()
        self.until_idle(ws, "t1")
        after = self.until_idle(ws, "a3")
        self.assertEqual([(f["type"], f.get("state")) for f in after][:3],
                         [("state", "transcribing"), ("stt", None), ("state", "thinking")])
        self.assertEqual(after[-2]["type"], "done")
        self.assertEqual([c["source"] for c in self.fake.calls],
                         [MessageSource.DESKTOP_TEXT, MessageSource.DESKTOP_VOICE])
        self.assertEqual(len(self.transcribe.clips), 1, "the busy clip was never heard")

    def test_a_waiting_clip_cancelled_is_never_heard(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("Well", ", sir", "."), gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "good evening"})
        self.assertTrue(self.fake.in_flight.wait(10))
        ws.send_json({"type": "cancel", "turn_id": "t1"})
        self.speak(ws, "a2")
        ws.send_json({"type": "cancel", "turn_id": "a2"})
        frames = self.until_idle(ws, "a2")
        self.assertIn({"type": "done", "turn_id": "a2", "text": "", "images": [], "interrupted": True, "by_then": ""}, frames)
        gate.set()
        self.until_idle(ws, "t1")
        self.assertEqual(self.transcribe.clips, [])

    def test_a_clip_cancelled_while_it_is_heard_ends_interrupted(self):
        gate = threading.Event()
        self.hear(FakeTranscribe(gate=gate))
        ws, _ = self.desk()
        self.speak(ws)
        self.assertEqual(receive(ws), {"type": "state", "turn_id": "a1", "state": "transcribing"})
        self.assertTrue(self.transcribe.in_flight.wait(10))
        ws.send_json({"type": "say", "turn_id": "t2", "text": "and another"})
        self.assertEqual((receive(ws)["code"]), "busy", "one turn at a time, heard or thought")
        early = self.cancel(ws, "a1")
        gate.set()
        frames = self.until_idle(ws, "a1", early)
        self.assertEqual(frames, [{"type": "done", "turn_id": "a1", "text": "", "images": [], "interrupted": True, "by_then": ""},
                                  {"type": "state", "turn_id": "a1", "state": "idle"}])
        self.assertEqual(self.fake.calls, [])
        self.audit.assert_any_call("companion_audio", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                   audio_seconds=1.0, chars=15, result="cancelled", seconds=ANY)

    def test_a_desk_gone_while_its_clip_is_heard_never_reaches_the_model(self):
        gate = threading.Event()
        self.hear(FakeTranscribe(gate=gate))
        ws = self.open(self.client())
        ws.send_json(hello())
        receive(ws)
        self.speak(ws)
        self.assertTrue(self.transcribe.in_flight.wait(10))
        ws.close()
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))
        gate.set()
        self.assertTrue(wait_for(lambda: any(c.args and c.args[0] == "companion_audio" for c in self.audit.call_args_list)))
        self.assertEqual(self.fake.calls, [])
        self.audit.assert_any_call("companion_audio", user_id="desktop-nick-pc", client="desktop-nick-pc",
                                   audio_seconds=1.0, chars=15, result="cancelled", seconds=ANY)


class ScriptedAskStuff(FakeAskStuff):
    """A FakeAskStuff whose stream is `script`, a list of (delta, restart),
    so a test can restart the reply where it likes."""

    def __init__(self, script, interrupted=False):
        super().__init__(deltas=[d for d, _ in script])
        self.script, self.interrupted = script, interrupted

    def __call__(self, base_prompt, source, user_id, progress_callback=None, streaming_callback=None,
                 user_image_paths=None, workspace_root=None, channel_id=None, schedule_manager=None, *,
                 thread_id=None, display_name=None, channel_key=None, may_wait=False, cancel_event=None,
                 mood_callback=None, surface=None, private=False, act_callback=None,
                 relay=None, discord_id=None, about=None, quoted=None, answering=None, sent_at=None, earlier_images=0,
                 polls=None, events=None, plex=False):
        self.calls.append({"base_prompt": base_prompt, "source": source})
        said = ""
        for delta, restart in self.script:
            said = delta if restart else said + delta
            streaming_callback(delta, said, restart)
        return self._result(said, interrupted=self.interrupted)


SPEAKS = {"id": "nick-pc", "name": "Nick's PC", "caps": ["text", "audio-in", "speak-local"]}


class TestSpokenReplies(CompanionTest):
    """A spoken turn's reply, sent a sentence at a time for a desk that
    voices text itself (COMPANION_TTS=local, its hello's speak-local)."""

    REPLY = ("Good evening, sir. ", "It is half ", "past nine. Shall I", " draw the curtains?")

    def speak(self, ws, turn_id="a1"):
        ws.send_bytes(SECOND)
        ws.send_json({"type": "audio_end", "turn_id": turn_id})
        return self.until_idle(ws, turn_id)

    @staticmethod
    def spoken(frames):
        return [(f["seq"], f["text"], f["final"]) for f in frames if f["type"] == "speak"]

    def test_the_welcome_offers_speak_local_only_with_local_tts(self):
        _ws, welcome = self.desk()
        self.assertEqual(welcome["server_caps"], ["text", "audio-in", "speak-local", "widgets"])
        for mode in ("off", "xtts"):
            with self.subTest(mode=mode), patch.object(fritz_utils, "COMPANION_TTS", mode):
                ws, welcome = self.desk()
                self.assertEqual(welcome["server_caps"], ["text", "audio-in", "widgets"])
                ws.close()
                self.assertTrue(wait_for(lambda: len(companion_api._SESSIONS) < 2))

    def test_a_spoken_turn_is_spoken_back_a_sentence_at_a_time(self):
        self.use(FakeAskStuff(deltas=self.REPLY))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.speak(ws)
        self.assertEqual(self.spoken(frames), [(0, "Good evening, sir.", False),
                                               (1, "It is half past nine.", False),
                                               (2, "Shall I draw the curtains?", True)])
        kinds = [(f["type"], f.get("state")) for f in frames]
        speaking = kinds.index(("state", "speaking"))
        first = kinds.index(("speak", None))
        self.assertEqual(kinds.count(("state", "speaking")), 1)
        self.assertLess(speaking, first, "speaking, then what is said")
        self.assertLess(max(i for i, k in enumerate(kinds) if k[0] == "speak"), kinds.index(("done", None)),
                        "every sentence before done")
        # The first is let go as soon as the next has begun, while the reply
        # is still being written: before the last token.
        last_token = max(i for i, k in enumerate(kinds) if k[0] == "token")
        self.assertLess(first, last_token)
        # The bubble's tokens and done are as ever.
        self.assertEqual(frames[kinds.index(("done", None))]["text"], "".join(self.REPLY))

    def test_a_typed_turn_is_not_spoken(self):
        self.use(FakeAskStuff(deltas=self.REPLY))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.turn(ws)
        self.assertEqual(self.spoken(frames), [])
        self.assertNotIn({"type": "state", "turn_id": "t1", "state": "speaking"}, frames)

    def ask_aloud(self, ws, turn_id="t1", **more):
        ws.send_json({"type": "say", "turn_id": turn_id, "text": "good evening", "speak": True, **more})
        return self.until_idle(ws, turn_id)

    def test_a_typed_turn_that_asks_to_be_is_spoken(self):
        """Plan 22's R32: Settings' Read typed answers aloud."""
        self.use(FakeAskStuff(deltas=self.REPLY))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.ask_aloud(ws)
        self.assertEqual(self.spoken(frames), [(0, "Good evening, sir.", False),
                                               (1, "It is half past nine.", False),
                                               (2, "Shall I draw the curtains?", True)])
        self.assertIn({"type": "state", "turn_id": "t1", "state": "speaking"}, frames)
        self.assertEqual(self.fake.calls[-1]["source"], MessageSource.DESKTOP_TEXT, "still typed")
        # One that asks for writing alone, after it.
        self.assertEqual(self.spoken(self.ask_aloud(ws, "t2", speak=False)), [])

    def test_a_typed_turn_is_spoken_only_where_speech_is_sent(self):
        self.use(FakeAskStuff(deltas=self.REPLY))
        ws, _ = self.desk()          # its caps: text and vrm
        self.assertEqual(self.spoken(self.ask_aloud(ws)), [])
        ws.close()
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))
        with patch.object(fritz_utils, "COMPANION_TTS", "off"):
            ws, _ = self.desk(client=SPEAKS)
            self.assertEqual(self.spoken(self.ask_aloud(ws)), [])

    def test_a_typed_turn_that_waited_is_spoken_as_it_asked(self):
        """A question typed over his answer waits for it to stop."""
        for speak in (True, False):
            with self.subTest(speak=speak):
                gate = threading.Event()
                self.use(FakeAskStuff(deltas=("Good evening, sir. ", "It is", " nine."), gate=gate, pause_after=2))
                ws, _ = self.desk(client=SPEAKS)
                ws.send_json({"type": "say", "turn_id": "t1", "text": "the first", "speak": not speak})
                self.assertTrue(self.fake.in_flight.wait(10))
                ws.send_json({"type": "cancel", "turn_id": "t1"})
                ws.send_json({"type": "say", "turn_id": "t2", "text": "the second", "speak": speak})
                self.assertTrue(wait_for(lambda: companion_api._SESSIONS
                                         and next(iter(companion_api._SESSIONS)).waiting is not None))
                gate.set()
                frames = self.until_idle(ws, "t2")
                second = [f for f in frames if f.get("turn_id") == "t2"]
                self.assertEqual(bool(self.spoken(second)), speak)
                ws.close()
                self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))

    def test_a_desk_that_does_not_voice_text_is_sent_no_speech(self):
        self.use(FakeAskStuff(deltas=self.REPLY))
        ws, _ = self.desk()          # its caps: text and vrm
        frames = self.speak(ws)
        self.assertEqual(self.spoken(frames), [])
        self.assertNotIn("speaking", [f.get("state") for f in frames])

    def test_off_and_xtts_speak_nothing(self):
        self.use(FakeAskStuff(deltas=self.REPLY))
        for mode in ("off", "xtts"):
            with self.subTest(mode=mode), patch.object(fritz_utils, "COMPANION_TTS", mode):
                ws, _ = self.desk(client=SPEAKS)
                frames = self.speak(ws, f"a-{mode}")
                self.assertEqual(self.spoken(frames), [])
                ws.close()
                self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))

    def test_a_cancelled_reply_stops_and_ends_without_its_tail(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("Good evening, sir. ", "It is", " nine. And more besides."),
                              gate=gate, pause_after=2))
        ws, _ = self.desk(client=SPEAKS)
        ws.send_bytes(SECOND)
        ws.send_json({"type": "audio_end", "turn_id": "a1"})
        self.assertTrue(self.fake.in_flight.wait(10))
        early = self.cancel(ws, "a1")
        gate.set()
        frames = self.until_idle(ws, "a1", early)
        self.assertEqual(self.spoken(frames), [(0, "Good evening, sir.", False)], "no tail, and no final")
        done = next(f for f in frames if f["type"] == "done")
        self.assertTrue(done["interrupted"])

    def test_nothing_more_is_said_once_cancelled_though_the_model_writes_on(self):
        """The model notices a cancel at its next token, or when a tool
        returns; what it writes until then is not spoken."""
        gate = threading.Event()

        class WritesOn(ScriptedAskStuff):
            def __call__(self, base_prompt, source, user_id, progress_callback=None, streaming_callback=None,
                         user_image_paths=None, workspace_root=None, channel_id=None, schedule_manager=None, *,
                         thread_id=None, display_name=None, channel_key=None, may_wait=False, cancel_event=None,
                         mood_callback=None, surface=None, private=False, act_callback=None,
                 relay=None, discord_id=None, about=None, quoted=None, answering=None, sent_at=None, earlier_images=0,
                 polls=None, events=None, plex=False):
                said = ""
                for i, (delta, restart) in enumerate(self.script):
                    said = delta if restart else said + delta
                    streaming_callback(delta, said, restart)
                    if i == 1:
                        self.in_flight.set()
                        gate.wait(10)
                return self._result(said, interrupted=cancel_event.is_set())

        self.use(WritesOn([("Good evening, sir. ", True), ("It is half past nine. ", False),
                           ("And a great deal more. ", False), ("Still more.", False)]))
        self.addCleanup(gate.set)
        ws, _ = self.desk(client=SPEAKS)
        ws.send_bytes(SECOND)
        ws.send_json({"type": "audio_end", "turn_id": "a1"})
        self.assertTrue(self.fake.in_flight.wait(10))
        ws.send_json({"type": "cancel", "turn_id": "a1"})
        self.assertTrue(wait_for(lambda: companion_api._SESSIONS and next(iter(companion_api._SESSIONS)).active
                                 and next(iter(companion_api._SESSIONS)).active.cancel.is_set()))
        gate.set()
        frames = self.until_idle(ws, "a1")
        self.assertEqual(self.spoken(frames), [(0, "Good evening, sir.", False)])

    def test_a_sentence_said_before_a_restart_stays_said_and_the_last_is_final(self):
        self.use(ScriptedAskStuff([("Let me look into it. ", True), ("Checking the", False),
                                   ("It is **nine** o'clock, sir.", True)]))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.speak(ws)
        self.assertEqual(self.spoken(frames), [(0, "Let me look into it.", False),
                                               (1, "It is nine o'clock, sir.", True)])

    def test_a_reply_whose_end_leaves_nothing_more_to_say_still_ends_final(self):
        self.use(ScriptedAskStuff([("Let me look into it. ", True), ("Checking the", False), ("", True)]))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.speak(ws)
        self.assertEqual(self.spoken(frames), [(0, "Let me look into it.", False), (1, "", True)])

    def test_a_reply_with_nothing_to_say_is_not_spoken(self):
        self.use(ScriptedAskStuff([("", True)]))
        ws, _ = self.desk(client=SPEAKS)
        frames = self.speak(ws)
        self.assertEqual(self.spoken(frames), [])
        self.assertNotIn("speaking", [f.get("state") for f in frames])


class _TaggedModel(BaseChatModel):
    """A model whose reply is `pieces`, as gpt-oss streams a tagged one."""

    pieces: list

    @property
    def _llm_type(self) -> str:
        return "tagged"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = ""
        for chunk in self._stream(messages, stop, run_manager, **kwargs):
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            text += chunk.text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for piece in self.pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class TestHisMood(CompanionTest):
    """PR 11: the reply's leading mood tag reaches the desk as a `mood`
    frame, ahead of the tokens, and never as words."""

    def test_the_mood_comes_before_the_reply(self):
        self.use(FakeAskStuff(deltas=("Very good", ", sir."), mood="pleased"))
        ws, _ = self.desk()
        self.assertEqual(self.turn(ws, "m1"), [
            {"type": "state", "turn_id": "m1", "state": "thinking"},
            {"type": "mood", "turn_id": "m1", "mood": "pleased"},
            {"type": "token", "turn_id": "m1", "delta": "Very good", "restart": True},
            {"type": "token", "turn_id": "m1", "delta": ", sir.", "restart": False},
            {"type": "done", "turn_id": "m1", "text": "Very good, sir.", "images": [],
             "interrupted": False, "by_then": ""},
            {"type": "state", "turn_id": "m1", "state": "idle"},
        ])

    def test_a_mood_told_before_a_failure_comes_before_its_error(self):
        self.use(FakeAskStuff(mood="alarmed", fail=RuntimeError("the model fell over")))
        ws, _ = self.desk()
        frames = self.turn(ws, "m2")
        self.assertEqual([(f["type"], f.get("mood") or f.get("code") or f.get("state")) for f in frames],
                         [("state", "thinking"), ("mood", "alarmed"), ("error", "turn_failed"), ("state", "idle")])

    def test_a_mood_comes_before_an_interrupted_done(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("one ", "two ", "three"), gate=gate, pause_after=1, mood="weary"))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "m3", "text": "go on"})
        self.assertTrue(self.fake.in_flight.wait(10))
        early = self.cancel(ws, "m3")
        gate.set()
        frames = self.until_idle(ws, "m3", early)
        kinds = [f["type"] for f in frames]
        self.assertTrue(frames[kinds.index("done")]["interrupted"])
        self.assertLess(kinds.index("mood"), kinds.index("token"))
        self.assertLess(kinds.index("mood"), kinds.index("done"))

    def test_a_reply_without_one_sends_none(self):
        ws, _ = self.desk()
        self.assertNotIn("mood", [f["type"] for f in self.turn(ws)])

    def test_every_desk_turn_listens_for_one(self):
        ws, _ = self.desk(client=SPEAKS)
        self.turn(ws, "typed")
        ws.send_bytes(SECOND)
        ws.send_json({"type": "audio_end", "turn_id": "spoken"})
        self.until_idle(ws, "spoken")
        self.assertEqual([c["source"] for c in self.fake.calls],
                         [MessageSource.DESKTOP_TEXT, MessageSource.DESKTOP_VOICE])
        for call in self.fake.calls:
            self.assertTrue(callable(call["mood_callback"]))

    def test_through_the_real_ask_stuff(self):
        """companion_api, ask_stuff and the executor as they are, over a real
        ReAct agent whose model writes a tag cut across its chunks: the desk
        hears the mood first, and no frame carries the tag, spoken or shown."""
        self.stack.enter_context(patch.object(mister_fritz, "ask_stuff", REAL_ASK_STUFF))
        for name, value in (("search_memories_internal", MagicMock(return_value="{}")),
                            ("get_user_profile", MagicMock(return_value={})),
                            ("extract_memories_background", MagicMock()),
                            ("STREAM_MIN_CHARS", 1)):
            self.stack.enter_context(patch.object(mister_fritz, name, value))
        model = _TaggedModel(pieces=["[mood:al", "armed]\n", "Smoke, sir. ", "Open a window."])
        agent = create_agent(model, tools=[], middleware=mister_fritz._agent_middleware())
        self.stack.enter_context(patch.object(mister_fritz, "_get_conversation_agent", return_value=agent))
        ws, _ = self.desk(client={**SPEAKS, "id": "mood-pc"})
        ws.send_bytes(SECOND)
        ws.send_json({"type": "audio_end", "turn_id": "e2e"})
        frames = self.until_idle(ws, "e2e")
        kinds = [f["type"] for f in frames]
        self.assertEqual(frames[kinds.index("mood")], {"type": "mood", "turn_id": "e2e", "mood": "alarmed"})
        self.assertEqual(kinds.count("mood"), 1)
        self.assertLess(kinds.index("mood"), kinds.index("token"))
        self.assertEqual("".join(f["delta"] for f in frames if f["type"] == "token"),
                         "Smoke, sir. Open a window.")
        self.assertEqual(" ".join(f["text"] for f in frames if f["type"] == "speak").strip(),
                         "Smoke, sir. Open a window.")
        self.assertEqual(frames[kinds.index("done")]["text"], "Smoke, sir. Open a window.")
        self.assertNotIn("[mood", json.dumps(frames))


WEATHER_ANSWER = {
    "utc_offset_seconds": -21600,
    "current": {"time": "2026-11-26T15:15", "temperature_2m": 51.3, "apparent_temperature": 47.9,
                "weather_code": 2, "wind_speed_10m": 7.4, "is_day": 1, "cloud_cover": 41},
    "daily": {"temperature_2m_max": [58.1], "temperature_2m_min": [39.2]},
}
WEATHER = {"temperature": 51.3, "feels_like": 47.9, "high": 58.1, "low": 39.2, "unit": "F", "code": 2,
           "summary": "Partly cloudy", "wind": 7.4, "wind_unit": "mph", "is_day": True,
           "observed_at": "2026-11-26T15:15-06:00", "place": "Murfreesboro, Tennessee", "latitude": 36, "longitude": -86,
           "cloud": 41, "hours": None, "days": None}


class TestWidgets(CompanionTest):
    """PR 14: a desk names the widgets it wants and is fed them: each at
    once, the timed ones again on their cadence, his desk after each turn
    that ends whole, to every desk of the identity that wants it."""

    def setUp(self):
        super().setUp()
        for d in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES, widgets._FORGOTTEN):
            self.stack.enter_context(patch.dict(d, clear=True))
        self.weather = MagicMock()

        async def get():
            self.weather()
            return WeatherPayload.model_validate(WEATHER)

        self.stack.enter_context(patch.object(widgets.WEATHER, "get", get))

    def subscribe(self, ws, *names):
        ws.send_json({"type": "subscribe", "widgets": list(names)})

    def widget(self, ws, name=None, timeout=10.0):
        """The next widget frame (of `name`, if given), skipping others."""
        end = time.monotonic() + timeout
        while True:
            f = receive(ws, max(0.1, end - time.monotonic()))
            if f["type"] == "widget" and (name is None or f["name"] == name):
                return f

    def fed(self, ws, timeout=10.0):
        """The next fed frame's widgets, and the frames before it."""
        end = time.monotonic() + timeout
        before = []
        while True:
            f = receive(ws, max(0.1, end - time.monotonic()))
            if f["type"] == "fed":
                return f["widgets"], before
            before.append(f)

    def test_each_named_widget_comes_at_once(self):
        ws, _ = self.desk()
        self.subscribe(ws, "desk", "clock", "weather")
        got = {}
        while len(got) < 3:
            f = self.widget(ws)
            got[f["name"]] = f
        self.assertEqual(got["desk"], {"type": "widget", "name": "desk", "ttl_s": 0,
                                       "payload": {"last": None, "note": None, "whole": None, "earlier": None}})
        clock = got["clock"]["payload"]
        self.assertEqual((clock["zone"], got["clock"]["ttl_s"]), ("UTC", 120))
        self.assertTrue(clock["now"].endswith("+00:00"))
        self.assertEqual(got["weather"]["payload"], WEATHER)
        self.assertGreater(got["weather"]["ttl_s"], 0)

    def test_and_the_timed_ones_again_on_their_cadence(self):
        ws, _ = self.desk()
        with patch.object(widgets, "CLOCK_EVERY_S", 0.05):
            self.subscribe(ws, "clock")
            times = [self.widget(ws, "clock") for _ in range(3)]
        self.assertEqual(len(times), 3)

    def test_each_ask_is_answered_first_with_what_it_is_fed(self):
        """PR 17: before any widget of it, the desk is told which it is
        fed, in the order asked, so it can let go of the rest."""
        ws, _ = self.desk()
        self.subscribe(ws, "desk", "nowplaying", "clock", "desk")
        fed, before = self.fed(ws)
        self.assertEqual(fed, ["desk", "clock"])
        self.assertNotIn("widget", [f["type"] for f in before])
        self.subscribe(ws)
        self.assertEqual(self.fed(ws)[0], [])

    def test_a_widget_it_doesnt_feed_is_let_be(self):
        ws, _ = self.desk()
        self.subscribe(ws, "nowplaying", "clock", "clock")
        self.assertEqual(self.widget(ws)["name"], "clock")
        session = next(iter(companion_api._SESSIONS))
        self.assertEqual(session.widgets, frozenset({"clock"}))

    def test_the_owners_glances_go_to_the_owners_desks_alone(self):
        """PR 17: the agenda and the inbox to a desk that is the owner's,
        with Google on; another desk asking is fed neither, nor read for."""
        for name, value in (("GOOGLE_MCP_ENABLED", True), ("ROOT_USER", "discord-1")):
            self.stack.enter_context(patch.object(fritz_utils, name, value))
        inbox = MagicMock()
        inbox.loaded.return_value = True
        inbox.get.return_value = InboxPayload(unread=3, more=False, subjects=["Tea"], read_at="2026-12-07T10:00:00+00:00")
        inbox.ttl_left.return_value = 200
        inbox.next_in.return_value = 0.0
        self.stack.enter_context(patch.dict(google_mcp.GLANCES, {"inbox": inbox}))
        other, _ = self.desk(client={"id": "other-pc", "name": "Other", "caps": ["text"]})
        self.subscribe(other, "inbox", "clock")
        self.assertEqual(self.fed(other)[0], ["clock"], "told it isn't fed the inbox")
        self.assertEqual(self.widget(other)["name"], "clock")
        session = next(s for s in companion_api._SESSIONS if s.identity == "desktop-other-pc")
        self.assertEqual(len(session.feed), 1, "no feed for the inbox")
        inbox.get.assert_not_called()
        self.stack.enter_context(patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}))
        ws, welcome = self.desk()
        self.assertEqual(welcome["identity"], "discord-1")
        self.subscribe(ws, "inbox")
        self.assertEqual(self.fed(ws)[0], ["inbox"])
        self.assertEqual(self.widget(ws, "inbox"), {"type": "widget", "name": "inbox", "ttl_s": 200, "payload": {
            "unread": 3, "more": False, "subjects": ["Tea"], "read_at": "2026-12-07T10:00:00+00:00", "mail": None}})
        # And again just after its next look is due (here at once, and
        # SLACK_S past it).
        self.assertEqual(self.widget(ws, "inbox")["name"], "inbox")

    def test_a_desk_come_before_googles_tools_is_fed_once_they_are(self):
        """PR 17: a desk connects as the brain starts, before Google's tools
        are loaded; its inbox comes within seconds of them, not a whole
        cadence (two minutes) on."""
        for name, value in (("GOOGLE_MCP_ENABLED", True), ("ROOT_USER", "discord-1")):
            self.stack.enter_context(patch.object(fritz_utils, name, value))
        self.stack.enter_context(patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}))
        fetched = []

        def fetch(config):
            fetched.append(True)
            return InboxPayload(unread=1, more=False, subjects=["Tea"])

        inbox = google_mcp._Glance("inbox", "search_gmail_messages", google_mcp.INBOX_EVERY_S, fetch)
        looked = []
        loaded = inbox.loaded

        def counted():
            looked.append(True)
            return loaded()

        inbox.loaded = counted
        self.stack.enter_context(patch.dict(google_mcp.GLANCES, {"inbox": inbox}))
        self.stack.enter_context(patch.dict(google_mcp._TOOLS, clear=True))
        self.stack.enter_context(patch.object(google_mcp, "_LOADING", True))
        self.stack.enter_context(patch.object(google_mcp, "LOADING_POLL_S", 0.05))
        ws, _ = self.desk()
        self.subscribe(ws, "inbox")
        self.assertEqual(self.fed(ws)[0], ["inbox"])
        self.assertTrue(wait_for(lambda: len(looked) >= 3), "looked again within seconds, while they load")
        self.assertEqual(fetched, [], "a look then is only whether they are: no call")
        google_mcp._TOOLS["search_gmail_messages"] = (MagicMock(), "Searches mail.")
        self.assertEqual(self.widget(ws, "inbox", timeout=5.0)["payload"],
                         {"unread": 1, "more": False, "subjects": ["Tea"], "read_at": ANY, "mail": None})
        self.assertEqual(len(fetched), 1)

    def test_no_weather_to_be_had_sends_none(self):
        async def none():
            return None
        ws, _ = self.desk()
        with patch.object(widgets.WEATHER, "get", none):
            self.subscribe(ws, "weather", "clock")
            self.assertEqual(self.widget(ws)["name"], "clock")

    def test_a_new_subscribe_replaces_the_last_and_none_stops_them(self):
        ws, _ = self.desk()
        with patch.object(widgets, "CLOCK_EVERY_S", 0.05):
            self.subscribe(ws, "clock")
            self.widget(ws, "clock")
            session = next(iter(companion_api._SESSIONS))
            clock = list(session.feed)
            self.subscribe(ws, "desk")
            self.widget(ws, "desk")
            self.assertTrue(wait_for(lambda: all(t.done() for t in clock)))
            self.assertTrue(all(t.cancelled() for t in clock), "the clock it replaced is stopped")
            self.assertEqual(session.widgets, frozenset({"desk"}))
            first = list(session.feed)
            self.subscribe(ws)
            self.assertTrue(wait_for(lambda: session.feed == [] and all(t.done() for t in first)))
            self.assertEqual(session.widgets, frozenset())

    def test_his_desk_after_a_turn_that_ends_whole(self):
        self.use(FakeAskStuff(deltas=("A quarter", " past nine, sir."), mood="dry"))
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.assertIsNone(self.widget(ws, "desk")["payload"]["last"])
        frames = self.turn(ws, "w1", "what time is it")
        # It may come just before the turn's idle, or just after.
        sent = [f for f in frames if f["type"] == "widget"]
        last = (sent[-1] if sent else self.widget(ws, "desk"))["payload"]["last"]
        self.assertEqual((last["asked"], last["answered"], last["mood"]),
                         ("what time is it", "A quarter past nine, sir.", "dry"))

    def test_not_after_one_cut_short_or_failed(self):
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        self.use(FakeAskStuff(fail=RuntimeError("the model fell over")))
        self.turn(ws, "w2")
        self.use(FakeAskStuff(deltas=("",)))
        self.turn(ws, "w3")
        self.assertEqual(widgets._LAST, {})

    def test_something_said_as_the_bubble_counts_it(self):
        # Whether a reply said something is the bubble's call, by its white
        # space, not Python's: NEL alone is something to it, spaces aren't.
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        self.use(FakeAskStuff(deltas=("   ",)))
        self.turn(ws, "w8")
        self.assertEqual(widgets._LAST, {})
        nel = chr(0x85)
        self.use(FakeAskStuff(deltas=(nel,)))
        self.turn(ws, "w9")
        self.assertTrue(wait_for(lambda: [e.answered for e in widgets._LAST.values()] == [nel]))

    def test_not_after_one_interrupted(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("one ", "two ", "three"), gate=gate, pause_after=1))
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        ws.send_json({"type": "say", "turn_id": "w6", "text": "go on"})
        self.assertTrue(self.fake.in_flight.wait(10))
        early = self.cancel(ws, "w6")
        gate.set()
        frames = self.until_idle(ws, "w6", early)
        self.assertTrue(next(f for f in frames if f["type"] == "done")["interrupted"])
        self.assertEqual(widgets._LAST, {})

    def test_never_one_that_pasted_a_key(self):
        # plans/15-guild-wars-2.md G1: the card is on every desk of the
        # identity, so a message holding a GW2 key is never on it, whatever
        # the turn answered.
        key = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        self.use(FakeAskStuff())
        frames = self.turn(ws, "w10", text=f"here it is: {key}")
        self.assertEqual(next(f for f in frames if f["type"] == "done")["text"], "Good evening, sir.")
        self.assertEqual(widgets._LAST, {})

    def test_the_clock_never_waits_on_the_weather(self):
        async def slow():
            await asyncio.sleep(5)
            return WeatherPayload.model_validate(WEATHER)
        ws, _ = self.desk()
        with patch.object(widgets.WEATHER, "get", slow):
            started = time.monotonic()
            self.subscribe(ws, "weather", "clock")
            self.assertEqual(self.widget(ws)["name"], "clock")
            self.assertLess(time.monotonic() - started, 2)

    def test_a_failed_fetch_is_tried_again_soon_not_at_the_quarter_hour(self):
        fresh = widgets._Weather()
        fetch = MagicMock(side_effect=[OSError("down"), WEATHER_ANSWER])

        async def fetch_weather(place):
            out = fetch(place)
            if isinstance(out, Exception):
                raise out
            return out

        ws, _ = self.desk()
        with patch.object(widgets, "WEATHER", fresh), patch.object(widgets, "fetch_weather", fetch_weather), \
                patch.object(widgets, "RETRY_S", 0.2), patch.object(widgets, "WEATHER_EVERY_S", 3600.0), \
                self.assertLogs(widgets.logger, "WARNING"):
            self.subscribe(ws, "weather")
            got = self.widget(ws, "weather", timeout=5)
        self.assertEqual(got["payload"]["temperature"], 51.3)
        self.assertEqual(fetch.call_count, 2)

    def test_weather_is_sent_with_the_time_it_has_left(self):
        ws, _ = self.desk()
        with patch.object(widgets.WEATHER, "ttl_left", lambda: 777):
            self.subscribe(ws, "weather")
            self.assertEqual(self.widget(ws, "weather")["ttl_s"], 777)

    def test_a_turn_under_way_when_the_desk_was_forgotten_leaves_nothing(self):
        gate = threading.Event()
        self.use(FakeAskStuff(deltas=("A secret", " answer."), gate=gate, pause_after=1))
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        # Forgotten once already, so the count it notes isn't the default.
        widgets.forget("desktop-nick-pc")
        ws.send_json({"type": "say", "turn_id": "w7", "text": "a secret question"})
        self.assertTrue(self.fake.in_flight.wait(10))
        widgets.forget("desktop-nick-pc")
        gate.set()
        self.until_idle(ws, "w7")
        time.sleep(0.2)
        self.assertEqual(widgets._LAST, {})
        # A turn begun after the forget is the desk's again.
        self.use(FakeAskStuff(deltas=("Quite.",)))
        self.turn(ws, "w8", "and now")
        self.assertTrue(wait_for(lambda: "desktop-nick-pc" in widgets._LAST))

    def test_his_reminders_come_anew_as_each_is_set_and_comes(self):
        """Plan 28, F14: no cadence. Read again at each change, for the desks
        of whoever it is for."""
        import scheduler
        self.stack.enter_context(patch.dict(bells._LAST, clear=True))
        folder = self.stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        self.stack.enter_context(patch.object(scheduler, "SCHEDULE_DB", os.path.join(folder, "fritz.db")))
        client = self.client()
        manager = client.app.state.schedule_manager = scheduler.ScheduleManager(None)
        manager.scheduler = MagicMock()
        ws, _ = self.desk(client)
        self.subscribe(ws, "bells")
        first = self.widget(ws)
        self.assertEqual((first["payload"], first["ttl_s"]), ({"next": None, "last": None}, 0))
        at = datetime.now(timezone.utc) + timedelta(hours=1)
        manager.remind("discord-2", at, "Somebody else's")
        sid = manager.remind("desktop-nick-pc", at, "The kettle")
        self.assertEqual(self.widget(ws)["payload"]["next"]["words"], "The kettle")
        manager.shown(sid)
        came = self.widget(ws)["payload"]
        self.assertEqual((came["next"], came["last"]["words"]), (None, "The kettle"))
        self.subscribe(ws)
        self.assertEqual(self.fed(ws)[0], [])
        manager.remind("desktop-nick-pc", at, "Nobody asks")
        ws.send_json({"type": "ping", "t": 1})
        self.assertEqual(receive(ws)["type"], "pong", "not once it is let go of")

    def test_of_two_changes_close_together_the_last_is_what_it_is_left_with(self):
        client = self.client()
        client.app.state.schedule_manager = object()
        ws, _ = self.desk(client)
        slow, reads = threading.Event(), []

        def read(identity, schedules):
            reads.append(len(reads))
            if len(reads) == 2:
                slow.wait(5)
            return BellsPayload(next=None, last=BellPayload(at="2026-12-28T09:00:00+00:00", words=str(reads[-1]), again=False))

        with patch.object(widgets, "bells_payload", read):
            self.subscribe(ws, "bells")
            self.widget(ws)
            bells.changed("desktop-nick-pc")
            self.assertTrue(wait_for(lambda: len(reads) == 2))
            bells.changed("desktop-nick-pc")
            time.sleep(0.05)
            self.assertEqual(len(reads), 2, "the next is read once this one is sent")
            slow.set()
            self.assertEqual([self.widget(ws)["payload"]["last"]["words"] for _ in range(2)], ["1", "2"])

    def test_one_let_go_of_while_it_is_read_is_not_sent(self):
        client = self.client()
        client.app.state.schedule_manager = object()
        ws, _ = self.desk(client)
        slow, reads = threading.Event(), []

        def read(identity, schedules):
            reads.append("begun")
            if len(reads) == 2:
                slow.wait(5)
                reads.append("done")
            return BellsPayload(next=None, last=None)

        with patch.object(widgets, "bells_payload", read):
            self.subscribe(ws, "bells")
            self.widget(ws)
            bells.changed("desktop-nick-pc")
            self.assertTrue(wait_for(lambda: len(reads) == 2))
            self.subscribe(ws)
            self.assertEqual(self.fed(ws)[0], [])
            slow.set()
            self.assertTrue(wait_for(lambda: len(reads) == 3))
            time.sleep(0.05)
            ws.send_json({"type": "ping", "t": 1})
            self.assertEqual(receive(ws)["type"], "pong")

    def test_the_games_card_is_read_again_when_their_key_changes(self):
        says = iter(("key", None))
        self.stack.enter_context(patch.object(fritz_utils, "GW2_ENABLED", True))
        self.stack.enter_context(patch.object(gw2_card, "get", lambda who: TyriaPayload(
            done=0, of=4, claimed=False, why=next(says), resets_at="2026-12-29T00:00:00+00:00", read_at="2026-12-28T09:00:00+00:00")))
        ws, _ = self.desk()
        self.subscribe(ws, "tyria")
        self.assertEqual(self.widget(ws)["payload"]["why"], "key")
        gw2_store._changed("discord-2")
        gw2_store._changed("desktop-nick-pc")
        self.assertIsNone(self.widget(ws)["payload"]["why"])

    def test_a_widget_that_fails_leaves_the_rest_fed(self):
        async def broken():
            raise RuntimeError("weather exploded")
        ws, _ = self.desk()
        with patch.object(widgets.WEATHER, "get", broken), patch.object(widgets, "CLOCK_EVERY_S", 0.05), \
                self.assertLogs(companion_api.logger, "ERROR") as logs:
            self.subscribe(ws, "weather", "clock")
            for _ in range(3):
                self.assertEqual(self.widget(ws)["name"], "clock")
        self.assertIn("widget weather failed", logs.output[0])

    def test_a_widget_that_failed_is_offered_again(self):
        calls = []

        async def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("weather exploded")
            return WeatherPayload.model_validate(WEATHER)

        ws, _ = self.desk()
        with patch.object(widgets.WEATHER, "get", flaky), patch.object(widgets.WEATHER, "next_in", lambda: 0.05), \
                self.assertLogs(companion_api.logger, "ERROR"):
            self.subscribe(ws, "weather")
            self.assertEqual(self.widget(ws, "weather")["payload"], WEATHER)
        self.assertGreaterEqual(len(calls), 2)

    def test_every_desk_of_the_identity_that_wants_it(self):
        self.use(FakeAskStuff(deltas=("Very good, sir.",)))
        client = self.client(COMPANION_MAX_CLIENTS=3)
        a, _ = self.desk(client)
        b, _ = self.desk(client)
        other, _ = self.desk(client, client={"id": "other-pc", "name": "Other", "caps": ["text"]})
        for ws in (a, b, other):
            self.subscribe(ws, "desk")
            self.widget(ws, "desk")
        self.turn(a, "w4", "good evening")
        self.assertEqual(self.widget(b, "desk")["payload"]["last"]["asked"], "good evening")
        self.subscribe(other, "clock")
        self.assertEqual(self.widget(other)["name"], "clock", "another identity's desk isn't told")

    def test_a_note_left_from_any_thread_reaches_every_desk_of_the_identity(self):
        """desk_note runs in a tool's thread, on any surface's turn (Discord,
        the web chat, a desk): the note is sent at once to every desk of the
        identity that wants his desk, and to no other."""
        client = self.client(COMPANION_MAX_CLIENTS=3)
        a, _ = self.desk(client)
        b, _ = self.desk(client)
        other, _ = self.desk(client, client={"id": "other-pc", "name": "Other", "caps": ["text"]})
        for ws in (a, b, other):
            self.subscribe(ws, "desk")
            self.widget(ws, "desk")
        t = threading.Thread(target=widgets.leave_note, args=("desktop-nick-pc", "Mind the kettle at four."))
        t.start()
        t.join()
        for ws in (a, b):
            note = self.widget(ws, "desk")["payload"]["note"]
            self.assertEqual(note["text"], "Mind the kettle at four.")
        self.subscribe(other, "clock")
        self.assertEqual(self.widget(other)["name"], "clock", "another identity's desk isn't told")
        # Forgotten with the conversation, and said so.
        widgets.forget("desktop-nick-pc")
        self.assertIsNone(self.widget(a, "desk")["payload"]["note"])

    def test_a_desk_gone_takes_its_feed_with_it(self):
        ws, _ = self.desk()
        self.subscribe(ws, "clock")
        self.widget(ws, "clock")
        session = next(iter(companion_api._SESSIONS))
        feed = list(session.feed)
        ws.close()
        self.assertTrue(wait_for(lambda: all(t.done() for t in feed)))
        self.assertTrue(all(t.cancelled() for t in feed))

    def test_forgetting_the_conversation_tells_the_desk(self):
        self.use(FakeAskStuff(deltas=("Quite.",)))
        ws, _ = self.desk()
        self.subscribe(ws, "desk")
        self.widget(ws, "desk")
        self.turn(ws, "w5", "hm")
        self.widget(ws, "desk")
        widgets.forget("desktop-nick-pc")
        self.assertIsNone(self.widget(ws, "desk")["payload"]["last"])


class TestReminders(CompanionTest):
    """PR 14: a schedule that fires reaches every desk connected as its owner,
    from the scheduler's thread, and no other."""

    def test_every_desk_of_the_owner_and_no_other(self):
        client = self.client(COMPANION_MAX_CLIENTS=3)
        a, _ = self.desk(client)
        b, _ = self.desk(client)
        other, _ = self.desk(client, client={"id": "other-pc", "name": "Other", "caps": ["text"]})
        self.assertEqual(companion_api.desks_of("desktop-nick-pc"), 2)
        self.assertEqual(companion_api.desks_of("desktop-nobody"), 0)
        sent, crossed = [], []
        real = companion_api._Session.send_from_thread

        def from_thread(session, frame):
            crossed.append(type(frame).__name__)
            return real(session, frame)

        # From the scheduler's thread: each frame crosses to its session's loop.
        with patch.object(companion_api._Session, "send_from_thread", from_thread):
            t = threading.Thread(target=lambda: sent.append(
                companion_api.deliver_reminder("desktop-nick-pc", "Time for tea, sir.", "3f9c2a1b")))
            t.start()
            t.join(5)
        self.assertEqual(sent, [2])
        self.assertEqual(crossed, ["Reminder", "Reminder"])
        for ws in (a, b):
            self.assertEqual(receive(ws), {"type": "reminder", "schedule_id": "3f9c2a1b", "text": "Time for tea, sir.",
                                           "once": False})
        other.send_json({"type": "ping", "t": 1})
        self.assertEqual(receive(other)["type"], "pong", "nothing came to another identity's desk first")

    def test_a_desk_linked_to_the_owner_is_the_owner(self):
        self.stack.enter_context(patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}))
        ws, welcome = self.desk()
        self.assertEqual(welcome["identity"], "discord-1")
        self.assertEqual(companion_api.desks_of("discord-1"), 1)
        self.assertEqual(companion_api.deliver_reminder("discord-1", "Tea, sir.", "3f9c2a1b"), 1)
        self.assertEqual(receive(ws), {"type": "reminder", "schedule_id": "3f9c2a1b", "text": "Tea, sir.", "once": False})
        self.assertEqual(companion_api.desks_of("desktop-nick-pc"), 0, "known by whom it is linked to")

    def test_one_set_at_the_desk_comes_to_it_with_no_discord(self):
        """Plan 22, whole: a turn at the desk is handed the brain's manager,
        its tool sets one, and it comes over the same socket, from the
        scheduler main_local runs. The desk closes before it could show it:
        the next connection is sent it again, and says it was shown, and
        nothing of it is left after."""
        import main_local
        import scheduler
        manager = scheduler.ScheduleManager(None)
        flag = main_local._StopFlag()
        self.stack.enter_context(patch.object(scheduler, "DESK_LOOK_S", 0.05))
        client = self.client()
        client.app.state.schedule_manager = manager

        class Sets(FakeAskStuff):
            def __call__(self, *args, schedule_manager=None, **kwargs):
                self.sid = schedule_manager.remind(
                    args[2], scheduler.datetime.now(scheduler.timezone.utc) + scheduler.timedelta(seconds=0.5),
                    "Stretch your legs, sir.")
                return super().__call__(*args, schedule_manager=schedule_manager, **kwargs)

        asked = self.use(Sets(deltas=("Very good, sir.",)))
        thread = main_local._start_schedules(flag, manager)
        self.addCleanup(thread.join, 5)
        self.addCleanup(setattr, flag, "requested", "the test is over")
        ws, _ = self.desk(client, tells_shown=True)
        ws.send_json({"type": "say", "turn_id": "r1", "text": "Remind me to stretch"})
        frames = []
        while not frames or frames[-1]["type"] != "reminder":
            frames.append(receive(ws))
        due = {"type": "reminder", "schedule_id": asked.sid, "text": "Stretch your legs, sir.", "once": True}
        self.assertEqual(frames[-1], due)
        ws.close()
        again, _ = self.desk(client, tells_shown=True)
        self.assertEqual(receive(again), due)
        time.sleep(0.3)   # looked at several times more: kept, and not sent twice
        self.assertEqual(len(manager.list_schedules("desktop-nick-pc")), 1)
        again.send_json({"type": "ping", "t": 1})
        self.assertEqual(receive(again)["type"], "pong")
        again.send_json({"type": "shown", "schedule_id": asked.sid})
        self.assertIs(asked.calls[0]["schedule_manager"], manager)
        self.assertIsNone(asked.calls[0]["channel_id"])
        self.assertTrue(wait_for(lambda: manager.list_schedules("desktop-nick-pc") == []))

    def test_one_of_the_desks_goes_once_to_each_connection(self):
        """To a desk that tells and to an older one, whose having been sent it
        is all there is to go by."""
        client = self.client(COMPANION_MAX_CLIENTS=3)
        tells, _ = self.desk(client, tells_shown=True)
        show = lambda: companion_api.show_reminder("desktop-nick-pc", "Tea.", "3f9c2a1b")   # noqa: E731
        self.assertIs(show(), False)
        self.assertIs(show(), False)
        older, _ = self.desk(client)
        other, _ = self.desk(client, client={"id": "other-pc", "name": "Other", "caps": ["text"]})
        self.assertIs(show(), True)
        for ws, once in ((tells, True), (older, False)):
            self.assertEqual(receive(ws), {"type": "reminder", "schedule_id": "3f9c2a1b", "text": "Tea.", "once": once})
        for ws in (tells, older, other):
            ws.send_json({"type": "ping", "t": 1})
            self.assertEqual(receive(ws)["type"], "pong", "one each, and none to another's desk")

    def test_none_is_sent_before_the_welcome(self):
        """A desk takes no frame before it, and would never be sent it again."""
        ws, _ = self.desk(tells_shown=True)
        session = next(iter(companion_api._SESSIONS))
        self.assertTrue(session.welcomed)
        session.welcomed = False
        self.assertIs(companion_api.show_reminder("desktop-nick-pc", "Tea.", "3f9c2a1b"), False)
        self.assertEqual(session.reminders, set())

    def test_shown_lets_go_of_its_own_alone_and_a_failure_is_asked_again(self):
        manager = MagicMock()
        client = self.client()
        client.app.state.schedule_manager = manager
        ws, _ = self.desk(client, tells_shown=True)
        ws.send_json({"type": "shown", "schedule_id": "another1"})
        companion_api.show_reminder("desktop-nick-pc", "Tea.", "3f9c2a1b")
        receive(ws)
        manager.shown.side_effect = RuntimeError("database is locked")
        with self.assertLogs(companion_api.logger, "ERROR"):
            ws.send_json({"type": "shown", "schedule_id": "3f9c2a1b"})
            session = next(iter(companion_api._SESSIONS))
            self.assertTrue(wait_for(lambda: not session.reminders))
        manager.shown.assert_called_once_with("3f9c2a1b")
        companion_api.show_reminder("desktop-nick-pc", "Tea.", "3f9c2a1b")
        self.assertEqual(receive(ws)["schedule_id"], "3f9c2a1b", "sent again, to be told again")

    def test_none_connected_none_sent(self):
        self.assertEqual(companion_api.deliver_reminder("desktop-nick-pc", "x", "3f9c2a1b"), 0)


class TestOverARealSocket(CompanionTest):
    """uvicorn, configured as start_admin_panel configures it, and a real
    WebSocket client. The TestClient never touches uvicorn's WebSocket
    protocol, so without this a broken one would pass every other test."""

    def serve(self, **knobs) -> str:
        import asyncio

        import uvicorn
        app = self.stack.enter_context(companion_app(**knobs))
        server = uvicorn.Server(admin_panel.server_config(app, 0))
        thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
        thread.start()

        def stop():
            server.should_exit = True
            thread.join(10)

        # On the stack, so the clients connected after this close first.
        self.stack.callback(stop)
        self.assertTrue(wait_for(lambda: server.started, 10))
        port = server.servers[0].sockets[0].getsockname()[1]
        return f"ws://127.0.0.1:{port}/companion"

    def connect(self, url):
        from websockets.sync.client import connect
        return self.stack.enter_context(connect(url, open_timeout=10, close_timeout=5))

    def test_a_whole_turn(self):
        socket = self.connect(self.serve())
        socket.send(json.dumps(hello()))
        self.assertEqual(json.loads(socket.recv(timeout=10))["identity"], "desktop-nick-pc")
        socket.send(json.dumps({"type": "say", "turn_id": "t1", "text": "good evening"}))
        frames = []
        while not frames or frames[-1].get("state") != "idle":
            frames.append(json.loads(socket.recv(timeout=10)))
        self.assertEqual([f["type"] for f in frames], ["state", "token", "token", "done", "state"])
        self.assertEqual(frames[3]["text"], "Good evening, sir.")

    def test_a_clip_over_the_real_socket(self):
        """Binary frames as uvicorn's sans-I/O protocol hands them over."""
        socket = self.connect(self.serve())
        socket.send(json.dumps(hello()))
        self.assertIn("audio-in", json.loads(socket.recv(timeout=10))["server_caps"])
        socket.send(SECOND)
        socket.send(json.dumps({"type": "audio_end", "turn_id": "a1"}))
        frames = []
        while not frames or frames[-1].get("state") != "idle":
            frames.append(json.loads(socket.recv(timeout=10)))
        self.assertEqual([f["type"] for f in frames], ["state", "stt", "state", "token", "token", "done", "state"])
        self.assertEqual(self.transcribe.clips, [(16000, 1, 2, SECOND)])

    def test_the_close_codes_reach_the_client(self):
        from websockets.exceptions import ConnectionClosedError
        url = self.serve()
        socket = self.connect(url)
        socket.send(json.dumps(hello(token="wrong")))
        with self.assertRaises(ConnectionClosedError) as caught:
            socket.recv(timeout=10)
        self.assertEqual(caught.exception.rcvd.code, 4401)

    def test_a_frame_over_the_limit_is_closed_1009_and_nothing_is_compressed(self):
        """uvicorn's own default is 16 MiB, read whole before the token is
        seen; with deflate on, 16 KiB on the wire became 16 MiB to parse."""
        from websockets.exceptions import ConnectionClosedError
        url = self.serve()
        socket = self.connect(url)
        self.assertEqual(socket.protocol.extensions, [], "permessage-deflate was negotiated")
        socket.send(b"\x00" * (admin_panel.WS_MAX_FRAME_BYTES + 1))
        with self.assertRaises(ConnectionClosedError) as caught:
            socket.recv(timeout=10)
        self.assertEqual(caught.exception.rcvd.code, 1009)
        # A 30-second clip of 16 kHz mono PCM16 fits in one frame (PR 9).
        self.assertGreaterEqual(admin_panel.WS_MAX_FRAME_BYTES, 30 * 16000 * 2)

    def test_a_client_that_never_answers_a_ping_is_closed(self):
        """The sans-I/O protocol sends no keepalive of its own, so this
        heartbeat is the only thing that notices a desk that has gone quiet."""
        from websockets.exceptions import ConnectionClosedError
        with patch.object(companion_api, "PING_EVERY_S", 0.1):
            socket = self.connect(self.serve())
            socket.send(json.dumps(hello()))
            socket.recv(timeout=10)
            with self.assertRaises(ConnectionClosedError) as caught:
                while True:
                    self.assertEqual(json.loads(socket.recv(timeout=10))["type"], "ping")
        self.assertEqual(caught.exception.rcvd.code, 4000)
        self.assertTrue(wait_for(lambda: not companion_api._SESSIONS))


class TestTheGw2Form(CompanionTest):
    """Settings › About you (plan 15 G8): a gw2 asks the store as
    Discord's /gw2 commands do, for the desk's own id; it is not a turn, a
    key comes only over a private link, and it is never logged."""

    KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
    DESK = "desktop-nick-pc"

    def setUp(self):
        super().setUp()
        self.store = MagicMock()
        self.store.TAKEN_BACK = gw2_store.TAKEN_BACK
        self.store.status_of.return_value = None
        self.store.ask_again.return_value = False
        self.store.describe_row.return_value = "status said"
        self.store.describe.return_value = "registered said"
        self.store.describe_forget.return_value = "forgot said"
        self.stack.enter_context(patch.object(companion_api, "gw2_store", self.store))
        self.forget_characters = self.stack.enter_context(patch.object(gw2_tools, "forget_characters"))
        self.forget_asked = self.stack.enter_context(patch.object(gw2_tools, "forget_asked"))
        self.stack.enter_context(patch.object(fritz_utils, "GW2_ENABLED", True))

    def local(self, **knobs) -> TestClient:
        """A client on the brain's own machine."""
        return TestClient(self.stack.enter_context(companion_app(**knobs)), client=("127.0.0.1", 50000))

    def ask(self, ws, action, key=None, ask_id="gw2-1") -> dict:
        frame = {"type": "gw2", "ask_id": ask_id, "action": action}
        if key is not None:
            frame["key"] = key
        ws.send_json(frame)
        return receive(ws)

    def said(self, text, held, ask_id="gw2-1", enabled=True) -> dict:
        return {"type": "gw2_said", "ask_id": ask_id, "text": text, "enabled": enabled, "held": held}

    def leaks(self, lines) -> list:
        """The lines holding any eight characters of the key: a part is a leak too."""
        return [line for line in map(str, lines)
                if any(self.KEY[i:i + 8] in line for i in range(len(self.KEY) - 7))]

    def test_status_for_the_desks_own_id(self):
        ws, _ = self.desk()
        self.assertEqual(self.ask(ws, "status"), self.said("status said", False))
        self.store.ask_again.assert_called_once_with(self.DESK)
        self.store.status_of.assert_called_once_with(self.DESK)
        self.store.describe_row.assert_called_once_with(None, user_id=self.DESK,
                                                        again=companion_api.GW2_AGAIN)

    def test_status_of_a_linked_desk(self):
        """Presented as typed, resolved once: the key may be the primary's."""
        row = object()
        self.store.status_of.return_value = row
        with patch.dict(fritz_utils.IDENTITY_LINKS, {self.DESK: "discord-1"}):
            ws, _ = self.desk()
            self.assertEqual(self.ask(ws, "status"), self.said("status said", True))
        self.store.ask_again.assert_called_once_with("discord-1")
        self.store.status_of.assert_called_once_with(self.DESK)
        self.store.describe_row.assert_called_once_with(row, user_id="discord-1",
                                                        again=companion_api.GW2_AGAIN)

    def test_a_key_taken_back_is_said_first(self):
        self.store.ask_again.return_value = True
        self.store.status_of.return_value = object()
        ws, _ = self.desk()
        self.assertEqual(self.ask(ws, "status"),
                         self.said(f"{gw2_store.TAKEN_BACK}\nstatus said", True))

    def test_register_on_the_brains_machine(self):
        ws, _ = self.desk(self.local())
        self.assertEqual(self.ask(ws, "register", self.KEY), self.said("registered said", True))
        self.store.register.assert_called_once_with(self.DESK, self.KEY)
        self.store.describe.assert_called_once_with(self.store.register.return_value,
                                                    again=companion_api.GW2_AGAIN)

    def test_a_linked_desk_registers_as_typed(self):
        """The store resolves the id itself, and files the key under the
        primary while it keeps the id it was given as typed."""
        with patch.dict(fritz_utils.IDENTITY_LINKS, {self.DESK: "discord-1"}):
            ws, _ = self.desk(self.local())
            self.assertEqual(self.ask(ws, "register", self.KEY), self.said("registered said", True))
        self.store.register.assert_called_once_with(self.DESK, self.KEY)

    def test_register_over_tls(self):
        client = TestClient(self.stack.enter_context(companion_app()))
        # A whole URL: the TestClient makes a relative one ws://.
        ws = self.stack.enter_context(client.websocket_connect("wss://testserver/companion"))
        ws.send_json(hello())
        self.assertEqual(receive(ws)["type"], "welcome")
        self.assertEqual(self.ask(ws, "register", self.KEY), self.said("registered said", True))
        self.store.register.assert_called_once_with(self.DESK, self.KEY)

    def test_a_key_over_a_plain_network_link_is_never_taken(self):
        ws, _ = self.desk()     # the TestClient's peer is "testclient", over ws://
        self.store.status_of.return_value = object()
        self.assertEqual(self.ask(ws, "register", self.KEY),
                         self.said(companion_api._COPY_GW2_NOT_PRIVATE, True))
        self.store.register.assert_not_called()
        self.audit.assert_any_call("gw2_register_refused", user_id=self.DESK, client=self.DESK,
                                   result="NotPrivate")
        self.assertEqual(self.leaks(self.audit.call_args_list), [])

    def test_arenanets_refusal_in_its_own_words(self):
        self.store.register.side_effect = gw2_client.NotAKey()
        ws, _ = self.desk(self.local())
        self.assertEqual(self.ask(ws, "register", self.KEY), self.said(str(gw2_client.NotAKey()), False))
        self.store.describe.assert_not_called()

    def test_forget(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {self.DESK: "discord-1"}):
            ws, _ = self.desk()
            self.assertEqual(self.ask(ws, "forget"), self.said("forgot said", False))
        self.store.forget.assert_called_once_with(self.DESK)
        self.store.describe_forget.assert_called_once_with(self.store.forget.return_value)
        self.forget_characters.assert_called_once_with("discord-1")
        self.forget_asked.assert_called_once_with("discord-1")       # the /gw2 command kept for chat
        self.store.status_of.assert_called_once_with(self.DESK)

    def test_with_guild_wars_off_nothing_is_asked(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            ws, _ = self.desk(self.local())
            for action, key in (("status", None), ("register", self.KEY), ("forget", None)):
                with self.subTest(action=action):
                    self.assertEqual(self.ask(ws, action, key),
                                     self.said(companion_api._COPY_GW2_OFF, None, enabled=False))
        self.assertEqual(self.store.method_calls, [])
        self.forget_characters.assert_not_called()
        self.forget_asked.assert_not_called()

    def test_one_at_a_time(self):
        gate, inside = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def slow(_typed):
            inside.set()
            gate.wait(10)
            return None
        self.store.status_of.side_effect = slow
        ws, _ = self.desk()
        ws.send_json({"type": "gw2", "ask_id": "gw2-1", "action": "status"})
        self.assertTrue(inside.wait(5))
        self.assertEqual(self.ask(ws, "forget", ask_id="gw2-2"),
                         self.said(companion_api._COPY_GW2_BUSY, None, ask_id="gw2-2"))
        self.store.forget.assert_not_called()
        gate.set()
        self.assertEqual(receive(ws), self.said("status said", False))
        self.store.status_of.side_effect = None
        self.assertEqual(self.ask(ws, "forget", ask_id="gw2-3"), self.said("forgot said", False, "gw2-3"))

    def test_a_failure_in_fixed_words_and_never_the_key_in_a_log(self):
        self.store.register.side_effect = RuntimeError(self.KEY)
        ws, _ = self.desk(self.local())
        with self.assertLogs(level="DEBUG") as logs:
            answer = self.ask(ws, "register", self.KEY)
        self.assertEqual(answer, self.said(companion_api._COPY_GW2_FAILED, None))
        self.assertTrue(any("RuntimeError" in line for line in logs.output), logs.output)
        self.assertEqual(self.leaks(logs.output), [], "the key reached a log")
        self.assertEqual(self.leaks(self.audit.call_args_list), [], "the key reached the audit")
        # The busy flag went with the failure.
        self.assertEqual(self.ask(ws, "status", ask_id="gw2-2"), self.said("status said", False, "gw2-2"))

    def test_a_broken_gw2_is_a_bad_frame_that_never_quotes_the_key(self):
        ws, _ = self.desk()
        with self.assertLogs(level="DEBUG") as logs:
            ws.send_json({"type": "gw2", "ask_id": "gw2-1", "action": "status", "key": self.KEY})
            error = receive(ws)
        self.assertEqual((error["type"], error["turn_id"], error["code"]), ("error", "gw2-1", "bad_frame"))
        self.assertEqual(self.leaks(logs.output), [], "the key reached a log")
        self.assertEqual(self.leaks([error]), [])
        self.assertEqual(self.store.method_calls, [])

    def test_it_is_not_a_turn(self):
        ws, _ = self.desk()
        with patch.object(widgets, "record_exchange") as record:
            self.assertEqual(self.ask(ws, "status"), self.said("status said", False))
            self.assertEqual(self.fake.calls, [])
            record.assert_not_called()
            # A turn after it goes as ever.
            frames = self.turn(ws)
        self.assertEqual(frames[-1], {"type": "state", "turn_id": "t1", "state": "idle"})
        self.assertNotIn("status said", json.dumps(record.call_args_list))


class TestANewConversation(CompanionTest):
    """Settings › About you (plan 27, no. 111): without Discord, one that had
    gone astray could be left only by having him forget everything."""

    ASKED = {"type": "afresh", "ask_id": "afresh-1"}
    BEGUN = {"type": "afresh_said", "ask_id": "afresh-1", "text": companion_api._COPY_AFRESH, "done": True}

    def setUp(self):
        super().setUp()
        self.forget = MagicMock(return_value=7)
        self.stack.enter_context(patch.object(companion_api.privacy, "forget_conversation", self.forget))

    def test_the_desks_own_is_deleted_and_nothing_else(self):
        ws, welcome = self.desk()
        ws.send_json(self.ASKED)
        self.assertEqual(receive(ws), self.BEGUN)
        self.forget.assert_called_once_with("desktop-nick-pc", "desktop-nick-pc#desktop")
        self.assertEqual(welcome["thread_id"], "desktop-nick-pc#desktop")
        self.audit.assert_any_call("companion_forget_conversation", user_id="desktop-nick-pc", removed=7)
        self.assertEqual(self.fake.calls, [], "it is no turn")

    def test_a_linked_desks_is_its_owners(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}):
            ws, _ = self.desk()
            ws.send_json(self.ASKED)
            self.assertEqual(receive(ws), self.BEGUN)
        self.forget.assert_called_once_with("discord-1", "discord-1#desktop")

    def test_what_he_is_saying_is_stopped_and_what_waits_with_it(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "a long tale"})
        self.assertTrue(self.fake.in_flight.wait(5))
        # A second waits behind the first, which was cancelled and goes on.
        before = self.cancel(ws, "t1")
        ws.send_json({"type": "say", "turn_id": "t2", "text": "and another"})
        ws.send_json(self.ASKED)
        gate.set()
        frames = list(before)
        while self.BEGUN not in frames or {"type": "state", "turn_id": "t1", "state": "idle"} not in frames:
            frames.append(receive(ws))
        done = {f["turn_id"]: f["interrupted"] for f in frames if f["type"] == "done"}
        self.assertEqual(done, {"t1": True, "t2": True})
        self.assertEqual(len(self.fake.calls), 1, "the second never began")

    def test_one_that_is_only_answering_is_stopped(self):
        gate = threading.Event()
        self.use(FakeAskStuff(gate=gate))
        ws, _ = self.desk()
        ws.send_json({"type": "say", "turn_id": "t1", "text": "a long tale"})
        self.assertTrue(self.fake.in_flight.wait(5))
        ws.send_json(self.ASKED)
        frames = []
        while self.BEGUN not in frames:
            frames.append(receive(ws))
        gate.set()
        frames = self.until_idle(ws, "t1", frames)
        self.assertTrue([f for f in frames if f["type"] == "done"][0]["interrupted"])

    def test_one_that_couldnt_be_deleted_is_never_said_to_be(self):
        self.forget.side_effect = companion_api.privacy.PrivacyOperationFailed("forget_conversation", RuntimeError("locked"))
        ws, _ = self.desk()
        with self.assertLogs(level="ERROR"):
            ws.send_json(self.ASKED)
            self.assertEqual(receive(ws), {**self.BEGUN, "text": companion_api._COPY_NOT_AFRESH, "done": False})
        self.assertNotIn("locked", companion_api._COPY_NOT_AFRESH)

    def test_one_at_a_time(self):
        """Each waits on the pool for the turn it stopped."""
        inside, gate = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def slow(*_):
            inside.set()
            gate.wait(10)
            return 1
        self.forget.side_effect = slow
        ws, _ = self.desk()
        ws.send_json(self.ASKED)
        self.assertTrue(inside.wait(5))
        ws.send_json({**self.ASKED, "ask_id": "afresh-2"})
        self.assertEqual(receive(ws), {**self.BEGUN, "ask_id": "afresh-2", "text": companion_api._COPY_AFRESH_BUSY, "done": False})
        gate.set()
        self.assertEqual(receive(ws), self.BEGUN)
        ws.send_json({**self.ASKED, "ask_id": "afresh-3"})
        self.assertEqual(receive(ws), {**self.BEGUN, "ask_id": "afresh-3"})
        self.assertEqual(self.forget.call_count, 2)

    def test_a_broken_one_is_refused_under_its_id(self):
        ws, _ = self.desk()
        ws.send_json({"type": "afresh", "ask_id": "not an id!"})
        self.assertEqual(receive(ws)["turn_id"], None)
        self.forget.assert_not_called()


class TestHisBanner(CompanionTest):
    """Settings › Discord (plan 28, F23)."""

    ASKED = {"type": "banner", "ask_id": "banner-1", "action": "put_up"}
    SAID = discord_banner.Said("It is up.", True, 4)

    def setUp(self):
        super().setUp()
        self.asked = MagicMock(return_value=self.SAID)
        self.stack.enter_context(patch.object(discord_banner, "asked", self.asked))
        self.stack.enter_context(patch.object(discord_banner, "_picture", lambda eighth: b"picture %d" % eighth))
        self.stack.enter_context(patch.object(fritz_utils, "ROOT_USER", "desktop-nick-pc"))

    def said(self, text="It is up.", up=True, picture=base64.b64encode(b"picture 4").decode(), ask_id="banner-1"):
        return {"type": "banner_said", "ask_id": ask_id, "text": text, "up": up, "picture": picture}

    def test_the_owner_puts_it_up(self):
        ws, _ = self.desk()
        ws.send_json(self.ASKED)
        self.assertEqual(receive(ws), self.said())
        self.asked.assert_called_once_with("put_up")
        self.audit.assert_any_call("companion_banner", user_id="desktop-nick-pc", action="put_up", up=True)
        self.assertEqual(self.fake.calls, [], "it is no turn")

    def test_to_look_is_no_matter_for_the_audit(self):
        ws, _ = self.desk()
        self.audit.reset_mock()
        ws.send_json({**self.ASKED, "action": "status"})
        self.assertEqual(receive(ws), self.said())
        self.audit.assert_not_called()

    def test_a_linked_desk_is_its_owners(self):
        with patch.object(fritz_utils, "ROOT_USER", "discord-1"), patch.dict(fritz_utils.IDENTITY_LINKS, {"desktop-nick-pc": "discord-1"}):
            ws, _ = self.desk()
            ws.send_json(self.ASKED)
            self.assertEqual(receive(ws), self.said())

    def test_anybody_elses_desk_may_not(self):
        for owner in ("discord-1", None):
            with self.subTest(owner), patch.object(fritz_utils, "ROOT_USER", owner):
                ws, _ = self.desk()
                for action in ("status", "put_up", "take_down"):
                    ws.send_json({**self.ASKED, "action": action})
                    self.assertEqual(receive(ws), self.said(companion_api._COPY_BANNER_NOT_YOURS, None, ""))
        self.asked.assert_not_called()

    def test_one_at_a_time_and_talk_goes_on(self):
        inside, gate = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def slow(_):
            inside.set()
            gate.wait(10)
            return self.SAID
        self.asked.side_effect = slow
        ws, _ = self.desk()
        ws.send_json(self.ASKED)
        self.assertTrue(inside.wait(5))
        ws.send_json({**self.ASKED, "ask_id": "banner-2"})
        self.assertEqual(receive(ws), self.said(companion_api._COPY_BANNER_BUSY, None, "", "banner-2"))
        ws.send_json({"type": "ping", "t": 5})
        self.assertEqual(receive(ws), {"type": "pong", "t": 5})
        gate.set()
        self.assertEqual(receive(ws), self.said())
        ws.send_json({**self.ASKED, "ask_id": "banner-3"})
        self.assertEqual(receive(ws), self.said(ask_id="banner-3"))

    def test_what_went_wrong_is_for_the_log(self):
        self.asked.side_effect = OSError("no such picture")
        ws, _ = self.desk()
        with self.assertLogs(level="ERROR"):
            ws.send_json(self.ASKED)
            self.assertEqual(receive(ws), self.said(companion_api._COPY_BANNER_FAILED, None, ""))
        self.asked.side_effect = None
        ws.send_json(self.ASKED)
        self.assertEqual(receive(ws), self.said())

    def test_a_broken_one_is_refused_under_its_id(self):
        ws, _ = self.desk()
        ws.send_json({**self.ASKED, "action": "burn"})
        refused = receive(ws)
        self.assertEqual((refused["type"], refused["code"], refused["turn_id"]), ("error", "bad_frame", "banner-1"))
        self.asked.assert_not_called()


class TestTheFilms(CompanionTest):
    """Settings › Plex (plan 29, C3)."""

    ASKED = {"type": "plex", "ask_id": "plex-1", "action": "allow", "place": "1088", "person": "discord-20"}

    def setUp(self):
        super().setUp()
        self.answer = MagicMock(side_effect=lambda asked: PlexSaid(ask_id=asked.ask_id, text="", done=True, state=None, places=[], people=None))
        self.stack.enter_context(patch.object(plex_desk, "answer", self.answer))
        self.stack.enter_context(patch.object(fritz_utils, "ROOT_USER", "desktop-nick-pc"))

    def said(self, text="", done=True, places=(), ask_id="plex-1"):
        return {"type": "plex_said", "ask_id": ask_id, "text": text, "done": done, "state": None,
                "places": None if places is None else list(places), "people": None, "cinema": None}

    def test_the_owner_asks_and_is_answered(self):
        ws, _ = self.desk()
        ws.send_json(self.ASKED)
        self.assertEqual(receive(ws), self.said())
        asked, = self.answer.call_args.args
        self.assertEqual((asked.action, asked.place, asked.person, asked.folder), ("allow", "1088", "discord-20", None))
        self.audit.assert_any_call("companion_plex", user_id="desktop-nick-pc", action="allow", done=True)
        self.assertEqual(self.fake.calls, [], "it is no turn")

    def test_to_look_is_no_matter_for_the_audit(self):
        ws, _ = self.desk()
        self.audit.reset_mock()
        for more in ({"action": "status"}, {"action": "places"},  {"action": "find", "place": "1088", "words": "zo"}, {"action": "cinema"}):
            ws.send_json({"type": "plex", "ask_id": "plex-1", **more})
            self.assertEqual(receive(ws), self.said())
        self.audit.assert_not_called()

    def test_anybody_elses_desk_may_not(self):
        for owner in ("discord-1", None):
            with self.subTest(owner), patch.object(fritz_utils, "ROOT_USER", owner):
                ws, _ = self.desk()
                for asked in (self.ASKED, {"type": "plex", "ask_id": "plex-1", "action": "status"}):
                    ws.send_json(asked)
                    self.assertEqual(receive(ws), self.said(companion_api._COPY_PLEX_NOT_YOURS, False, None))
        self.answer.assert_not_called()

    def test_one_at_a_time_and_talk_goes_on(self):
        inside, gate, answers = threading.Event(), threading.Event(), self.answer.side_effect
        self.addCleanup(gate.set)

        def slow(asked):
            inside.set()
            gate.wait(10)
            return answers(asked)
        self.answer.side_effect = slow
        ws, _ = self.desk()
        ws.send_json(self.ASKED)
        self.assertTrue(inside.wait(5))
        ws.send_json({**self.ASKED, "ask_id": "plex-2"})
        self.assertEqual(receive(ws), self.said(companion_api._COPY_PLEX_BUSY, False, None, "plex-2"))
        ws.send_json({"type": "ping", "t": 5})
        self.assertEqual(receive(ws), {"type": "pong", "t": 5})
        gate.set()
        self.assertEqual(receive(ws), self.said())
        ws.send_json({**self.ASKED, "ask_id": "plex-3"})
        self.assertEqual(receive(ws), self.said(ask_id="plex-3"))

    def test_what_went_wrong_is_for_the_log_and_names_no_folder(self):
        answers, self.answer.side_effect = self.answer.side_effect, OSError("D:\\Films")
        ws, _ = self.desk()
        with self.assertLogs(level="ERROR") as logged:
            ws.send_json(self.ASKED)
            self.assertEqual(receive(ws), self.said(companion_api._COPY_PLEX_FAILED, False, None))
        self.assertNotIn("Films", str(logged.output))
        self.answer.side_effect = answers
        ws.send_json(self.ASKED)
        self.assertEqual(receive(ws), self.said())

    def test_a_broken_one_is_refused_under_its_id(self):
        ws, _ = self.desk()
        for more in ({"action": "burn"}, {"person": None}, {"folder": "D:\\Films"}, {"action": "status"}, {"person": "discord-20 "},
                     {"place": "../1"}):
            with self.subTest(more):
                ws.send_json({**self.ASKED, **more})
                refused = receive(ws)
                self.assertEqual((refused["type"], refused["code"], refused["turn_id"]), ("error", "bad_frame", "plex-1"))
        self.answer.assert_not_called()


class TestTheCinema(CompanionTest):
    """The one the owner's desk runs, on this PC (plan 29, C24)."""

    HERE = {"type": "cinema", "port": 5000, "word": "0f" * 32, "address": "https://cinema.test", "door": "open", "wants": "", "why": "",
            "line": 460, "disk": None}

    def setUp(self):
        super().setUp()
        self.told = MagicMock()
        for owner, name, value in ((companion_api.cinema_line, "told", self.told), (companion_api.cinema_line, "POSSIBLE", True),
                                   (companion_api, "_near", lambda ws: True), (fritz_utils, "PLEX_ENABLED", True),
                                   (fritz_utils, "ROOT_USER", "desktop-nick-pc")):
            self.stack.enter_context(patch.object(owner, name, value))

    def says(self, **more) -> bool:
        """The desk says how it stands. Whether it was asked to."""
        ws, welcome = self.desk()
        ws.send_json({**self.HERE, **more})
        ws.send_json({"type": "ping", "t": 5})
        self.assertEqual(receive(ws), {"type": "pong", "t": 5}, "it is answered by nothing")
        ws.close()
        return welcome["takes_cinema"]

    def test_the_owners_on_this_pc_is_taken(self):
        self.assertTrue(self.says())
        self.told.assert_called_once_with(companion_api.cinema_line.Here(
            port=5000, word="0f" * 32, address="https://cinema.test", door="open", wants="", why="", line=460, disk=None))

    def test_nobody_elses_is(self):
        for owner, name, value in ((fritz_utils, "ROOT_USER", "discord-1"), (fritz_utils, "ROOT_USER", None), (fritz_utils, "PLEX_ENABLED", False),
                                   (companion_api, "_near", lambda ws: False), (companion_api.cinema_line, "POSSIBLE", False)):
            with self.subTest(name, value=str(value)), patch.object(owner, name, value), self.assertLogs("companion_api", "WARNING") as logs:
                self.assertFalse(self.says())
            self.assertNotIn("0f0f", str(logs.output))
        self.told.assert_not_called()

    def test_their_word_goes_nowhere_but_to_this_pc(self):
        """The frame has a port and no address: that is always this PC's."""
        ws, _ = self.desk()
        for more in ({"port": 70_000}, {"word": "short"}, {"address": "http://cinema.test"}, {"address": "https://a.test/x"}, {"door": "ajar"},
                     {"line": 0}):
            with self.subTest(more):
                ws.send_json({**self.HERE, **more})
                refused = receive(ws)
                self.assertEqual((refused["type"], refused["code"]), ("error", "bad_frame"))
        self.told.assert_not_called()


class TestAPrivateLink(unittest.TestCase):
    """A key may come over TLS, or from the brain's own machine."""

    def link(self, host, scheme="ws"):
        return companion_api._private_link(SimpleNamespace(
            url=SimpleNamespace(scheme=scheme), client=None if host is None else SimpleNamespace(host=host)))

    def test_the_loopback(self):
        for host in ("127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"):
            with self.subTest(host=host):
                self.assertTrue(self.link(host))

    def test_anything_else_over_ws(self):
        for host in ("192.168.1.20", "10.0.0.2", "::ffff:192.168.1.20", "fe80::1", "testclient", "", None,
                     "localhost"):
            with self.subTest(host=host):
                self.assertFalse(self.link(host))

    def test_tls_from_anywhere(self):
        for host in ("192.168.1.20", None):
            with self.subTest(host=host):
                self.assertTrue(self.link(host, scheme="wss"))


if __name__ == "__main__":
    unittest.main()
