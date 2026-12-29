"""Plan 17, PR 20: /companion alone on a second address (companion_bind).

The second address here is 127.0.0.2, loopback on Linux and Windows alike, so
none of this needs Tailscale. The panel's thread is run as start_admin_panel
runs it (admin_panel._serve_panel): its server and the second listener on one
loop, over real sockets.
"""
from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

import uvicorn

import admin_panel
import companion_api
import companion_bind
import fritz_utils
import widgets
from test_companion_api import TOKEN, WEATHER_ANSWER, CompanionTest, FakeAskStuff, companion_app, hello, wait_for

SECOND = "127.0.0.2"


def _second_address_works() -> bool:
    try:
        with socket.socket() as probe:
            probe.bind((SECOND, 0))
    except OSError:
        return False
    return True


BROKEN_OFF = '''
import os, socket, struct, sys, time
for _ in range(100):
    many = []
    for _ in range(20):
        many.append(one := socket.socket())
        one.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
        one.setblocking(False)
        one.connect_ex((sys.argv[1], int(sys.argv[2])))
    time.sleep(0.001)
    for one in many:
        one.close()
    time.sleep(0.01)
'''


def break_off(host: str, port: int) -> None:
    """Calls reset by the caller, most of them before they are let in: from a
    program of its own, as from this one they come too slowly for that."""
    subprocess.run([sys.executable, "-I", "-c", BROKEN_OFF, host, str(port)], check=True, timeout=60)


def _free_port() -> int:
    """A port free on both addresses: a race, as every such pick is."""
    for _ in range(20):
        with socket.socket() as first:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                with socket.socket() as second:
                    second.bind((SECOND, port))
            except OSError:
                continue
        return port
    raise unittest.SkipTest("no port free on both 127.0.0.1 and 127.0.0.2")


@unittest.skipUnless(_second_address_works(), "127.0.0.2 isn't an address here (macOS has 127.0.0.1 alone)")
class TestTheSecondListener(CompanionTest):

    def setUp(self):
        super().setUp()
        # Seconds, not tens of them.
        for name, value in (("RETRY_S", 0.05), ("PROBE_EVERY_S", 0.05), ("SHUTDOWN_S", 2.0)):
            self.stack.enter_context(patch.object(companion_bind, name, value))

    def serve(self, schedule_manager=None, **knobs) -> None:
        app = self.stack.enter_context(companion_app(**knobs))
        self.port = _free_port()
        self.stack.enter_context(patch.object(admin_panel, "ADMIN_PANEL_PORT", self.port))
        self.server = server = admin_panel.Server(admin_panel.server_config(app, self.port))
        self.thread = threading.Thread(
            target=lambda: asyncio.run(admin_panel._serve_panel(server, SECOND, schedule_manager)), daemon=True)
        self.thread.start()

        def stop():
            server.should_exit = True
            self.thread.join(15)

        # On the stack, so the clients connected after this close first.
        self.stack.callback(stop)
        self.assertTrue(wait_for(lambda: server.started, 10))

    def listening(self, host=SECOND) -> bool:
        try:
            socket.create_connection((host, self.port), timeout=1).close()
        except OSError:
            return False
        return True

    def url(self, host) -> str:
        return companion_bind.url(host, self.port)

    def connect(self, host, **kwargs):
        from websockets.sync.client import connect
        return self.stack.enter_context(connect(self.url(host), open_timeout=10, close_timeout=5, **kwargs))

    def desk(self, host, name="nick-pc", tells_shown=False, **kwargs):
        """A desk connected and welcomed over `host`."""
        sock = self.connect(host, **kwargs)
        more = {"tells_shown": True} if tells_shown else {}
        sock.send(json.dumps(hello(client={"id": name, "name": name, "caps": ["text"]}, **more)))
        welcome = json.loads(sock.recv(timeout=10))
        self.assertEqual(welcome["type"], "welcome", welcome)
        return sock

    def status(self, host, path) -> int:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://{host}:{self.port}{path}", timeout=10) as answer:
                return answer.status
        except urllib.error.HTTPError as e:
            return e.code

    def closed_with(self, sock) -> int:
        from websockets.exceptions import ConnectionClosed
        with self.assertRaises(ConnectionClosed) as caught:
            while True:
                sock.recv(timeout=10)
        return caught.exception.rcvd.code

    def test_companion_alone_is_served_there_and_the_panel_stays_on_loopback(self):
        self.serve()
        self.assertTrue(wait_for(self.listening, 10))
        sock = self.desk(SECOND)
        sock.send(json.dumps({"type": "say", "turn_id": "t1", "text": "good evening"}))
        frames = []
        while not frames or frames[-1].get("state") != "idle":
            frames.append(json.loads(sock.recv(timeout=10)))
        self.assertEqual(next(f for f in frames if f["type"] == "done")["text"], "Good evening, sir.")
        for path in ("/", "/chat", "/chat/login", "/static/README.md", "/health"):
            with self.subTest(path=path):
                self.assertEqual(self.status(SECOND, path), 404)
                self.assertNotEqual(self.status("127.0.0.1", path), 404)
        self.assertEqual(self.status("127.0.0.1", "/"), 401)

    def test_a_desk_on_each_address_counts_against_one_limit(self):
        self.serve(COMPANION_MAX_CLIENTS=1)
        self.assertTrue(wait_for(self.listening, 10))
        self.desk("127.0.0.1")
        late = self.connect(SECOND)
        late.send(json.dumps(hello()))
        self.assertEqual(self.closed_with(late), 4409)

    def test_both_desks_wait_on_one_weather_fetch(self):
        """The weather's shared fetch starts over when asked from another
        loop: one fetch for both proves one loop."""
        gate, calls = threading.Event(), []

        async def fetch_weather(place):
            calls.append(place)
            while not gate.is_set():
                await asyncio.sleep(0.02)
            return WEATHER_ANSWER

        self.addCleanup(gate.set)
        self.stack.enter_context(patch.object(widgets, "WEATHER", widgets._Weather()))
        self.stack.enter_context(patch.object(widgets, "fetch_weather", fetch_weather))
        self.serve()
        self.assertTrue(wait_for(self.listening, 10))
        here, there = self.desk("127.0.0.1", "nick-pc"), self.desk(SECOND, "laptop")
        here.send(json.dumps({"type": "subscribe", "widgets": ["weather"]}))
        self.assertTrue(wait_for(lambda: len(calls) == 1, 10))
        there.send(json.dumps({"type": "subscribe", "widgets": ["weather"]}))
        time.sleep(0.5)
        self.assertEqual(len(calls), 1, "a second fetch: the desks are on two loops")
        self.assertEqual(len({s.loop for s in companion_api._SESSIONS}), 1)
        gate.set()
        for sock in (here, there):
            while (frame := json.loads(sock.recv(timeout=10)))["type"] != "widget":
                pass
            self.assertEqual(frame["payload"]["temperature"], 51.3)
        self.assertEqual(len(calls), 1)

    def test_an_address_not_here_yet_is_tried_again_said_once_and_served_once_bound(self):
        real, tries = companion_bind._bind, []

        def bind(host, port):
            tries.append(host)
            if len(tries) <= 3:
                raise OSError(errno.EADDRNOTAVAIL, "The requested address is not valid in its context")
            return real(host, port)

        self.stack.enter_context(patch.object(companion_bind, "_bind", bind))
        with self.assertLogs(companion_bind.logger, "WARNING") as logs:
            self.serve()
            self.assertTrue(wait_for(self.listening, 10))
        self.assertEqual(len(tries), 4)
        self.assertEqual(sum("can't listen on" in line for line in logs.output), 1)
        self.assertIn(self.url(SECOND), logs.output[0])
        self.desk(SECOND)

    def test_an_address_that_goes_stops_serving_there_and_is_served_again_when_back(self):
        """Missing at start, there, gone, back: each absence is said once."""
        gone = threading.Event()
        gone.set()
        real = companion_bind._bind

        def bind(host, port):
            if gone.is_set():
                raise OSError(errno.EADDRNOTAVAIL, "gone")
            return real(host, port)

        self.stack.enter_context(patch.object(companion_bind, "_bind", bind))
        self.stack.enter_context(patch.object(companion_bind, "_here", lambda host: not gone.is_set()))
        with self.assertLogs(companion_bind.logger, "WARNING") as logs:
            self.serve()
            time.sleep(0.3)
            self.assertFalse(self.listening())
            gone.clear()
            self.assertTrue(wait_for(self.listening, 10))
            there = self.desk(SECOND)
            here = self.desk("127.0.0.1", "laptop")
            gone.set()
            self.assertEqual(self.closed_with(there), 1012)
            self.assertTrue(wait_for(lambda: not self.listening(), 10))
            here.send(json.dumps({"type": "ping", "t": 1}))   # loopback never noticed
            while json.loads(here.recv(timeout=10)) != {"type": "pong", "t": 1}:
                pass
            time.sleep(0.3)
            gone.clear()
            self.assertTrue(wait_for(self.listening, 10))
        self.assertIn(f"{SECOND} has gone from this PC", " ".join(logs.output))
        self.assertEqual(sum("can't listen on" in line for line in logs.output), 2)
        self.desk(SECOND, "laptop-again")

    def test_calls_broken_off_leave_neither_address_deaf(self):
        """On Windows a few of these close a listener for good
        (admin_panel.Server); elsewhere nothing comes of them."""
        self.serve(COMPANION_MAX_CLIENTS=4)
        self.assertTrue(wait_for(self.listening, 10))
        desks = {host: self.desk(host, name=f"desk-{i}") for i, host in enumerate(("127.0.0.1", SECOND))}
        for host in desks:
            with self.subTest(host):
                break_off(host, self.port)
                self.assertTrue(wait_for(lambda: self.listening(host), 10))
                self.desk(host, name="another").close()
                # Whoever was connected still is.
                desks[host].send(json.dumps({"type": "say", "turn_id": "t1", "text": "good evening"}))
                while json.loads(desks[host].recv(timeout=10)).get("type") != "done":
                    pass

    def test_it_tries_on_until_it_can_listen_again_and_says_so_once(self):
        self.serve()
        desk = self.desk("127.0.0.1")
        with patch.object(admin_panel.Server, "_said", -math.inf), self.assertLogs(admin_panel.logger, "WARNING") as logs:
            # Another program has the port in the moment between.
            with patch.object(self.server.config, "host", "192.0.2.1"):
                for socket_ in self.server.servers[0]._sockets:
                    socket_.close()
                self.assertTrue(wait_for(lambda: logs.output, 10))
                time.sleep(0.3)
                self.assertFalse(self.listening("127.0.0.1"))
            self.assertTrue(wait_for(lambda: self.listening("127.0.0.1"), 10))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("trying on", logs.output[0])
        desk.send(json.dumps({"type": "say", "turn_id": "t1", "text": "good evening"}))
        while json.loads(desk.recv(timeout=10)).get("type") != "done":
            pass

    def test_when_the_panels_loop_ends_the_address_is_let_go(self):
        """Cancelled mid-serve, uvicorn never shuts down: a panel started
        again (main_discord's on_ready) must be able to bind it."""
        self.serve()
        self.assertTrue(wait_for(self.listening, 10))
        self.stack.close()
        self.assertFalse(self.thread.is_alive())
        with socket.socket() as again:
            again.bind((SECOND, self.port))

    def test_a_failure_in_the_listener_leaves_the_panel_serving_and_is_tried_again(self):
        """uvicorn ends a failed start with SystemExit: on the panel's loop,
        uncaught, it would end the panel and the chat with it."""
        real_bind, real_serve, real_config = companion_bind._bind, companion_bind._serve, companion_bind._config
        bind_fails, serve_fails = iter([RuntimeError("bind exploded")]), iter([SystemExit(1)])
        config_fails = iter([RuntimeError("config exploded")])

        def config(host, port, schedule_manager):
            failure = next(config_fails, None)
            if failure is not None:
                raise failure
            return real_config(host, port, schedule_manager)

        def bind(host, port):
            failure = next(bind_fails, None)
            if failure is not None:
                raise failure
            return real_bind(host, port)

        async def serve(sock, host, port, schedule_manager):
            failure = next(serve_fails, None)
            if failure is not None:
                sock.close()
                raise failure
            await real_serve(sock, host, port, schedule_manager)

        self.stack.enter_context(patch.object(companion_bind, "_bind", bind))
        self.stack.enter_context(patch.object(companion_bind, "_serve", serve))
        # Fails with the socket bound: it must still be closed, though the
        # logged traceback (kept here by assertLogs) holds it.
        self.stack.enter_context(patch.object(companion_bind, "_config", config))
        with self.assertLogs(companion_bind.logger, "ERROR") as logs:
            self.serve()
            self.assertTrue(wait_for(lambda: sum("listener on" in line for line in logs.output) == 3, 10))
            self.assertTrue(wait_for(self.listening, 10))
        self.assertTrue(self.thread.is_alive())
        self.desk("127.0.0.1")
        self.desk(SECOND, "laptop")

    def test_a_desk_there_has_its_reminders(self):
        """Plan 27, no. 29: it was given no diary, so he had no way to set a
        reminder for that desk, and one it had shown was never let go: it
        came again at each start of the desk."""
        manager = MagicMock()
        self.serve(manager)
        self.assertTrue(wait_for(self.listening, 10))
        ask = self.use(FakeAskStuff())
        desk = self.desk(SECOND, tells_shown=True)
        desk.send(json.dumps({"type": "say", "turn_id": "t1", "text": "remind me at four"}))
        self.assertTrue(wait_for(lambda: ask.calls))
        self.assertIs(ask.calls[0]["schedule_manager"], manager)
        self.assertIs(companion_api.show_reminder("desktop-nick-pc", "Tea.", "3f9c2a1b"), False, "kept until it is shown")
        while json.loads(desk.recv(timeout=10))["type"] != "reminder":
            pass
        desk.send(json.dumps({"type": "shown", "schedule_id": "3f9c2a1b"}))
        self.assertTrue(wait_for(lambda: manager.shown.called))
        manager.shown.assert_called_once_with("3f9c2a1b")

    def test_a_forwarded_for_header_isnt_believed_there(self):
        """Nothing proxies to the second address, so a desk is the address it
        comes from. On loopback uvicorn believes 127.0.0.1's X-Forwarded-For,
        which is how a peer that isn't loopback is stood in for here: it
        isn't a private link, so a GW2 key isn't taken over it."""
        self.serve()
        self.assertTrue(wait_for(self.listening, 10))
        forged = {"additional_headers": {"X-Forwarded-For": "100.64.0.9"},
                  "source_address": ("127.0.0.1", 0)}
        self.desk("127.0.0.1", "nick-pc", **forged)
        self.desk(SECOND, "laptop", **forged)
        private = {s.canonical_id: s.private for s in companion_api._SESSIONS}
        self.assertEqual(private, {"desktop-nick-pc": False, "desktop-laptop": True})


class TestWhereTheSecondListenerGoes(unittest.TestCase):

    def address(self, **knobs):
        values = {"COMPANION_ENABLED": True, "COMPANION_TOKEN": TOKEN, "COMPANION_BIND": "100.64.0.7"}
        values.update(knobs)
        with patch.multiple(fritz_utils, **values):
            return companion_bind.address()

    def test_only_a_named_address_with_the_companion_on(self):
        self.assertEqual(self.address(), "100.64.0.7")
        self.assertEqual(self.address(COMPANION_BIND="fd7a:115c:a1e0::7"), "fd7a:115c:a1e0::7")
        # Held even without validate_config, since this binds it.
        for knobs in ({"COMPANION_BIND": "127.0.0.1"}, {"COMPANION_ENABLED": False},
                      {"COMPANION_TOKEN": None}, {"COMPANION_BIND": "fritz-pc"},
                      {"COMPANION_BIND": "0.0.0.0"}, {"COMPANION_BIND": "::"},
                      {"COMPANION_BIND": "::ffff:100.64.0.7"}, {"COMPANION_BIND": "fe80::1%12"}):
            with self.subTest(**knobs):
                self.assertIsNone(self.address(**knobs))

    def test_the_desks_address_for_it(self):
        self.assertEqual(companion_bind.url("100.64.0.7", 8001), "ws://100.64.0.7:8001/companion")
        self.assertEqual(companion_bind.url("fd7a:115c:a1e0::7", 8001), "ws://[fd7a:115c:a1e0::7]:8001/companion")

    def test_the_probe_finds_an_address_of_this_pc_and_not_one_elsewhere(self):
        self.assertTrue(companion_bind._here("127.0.0.1"))
        self.assertFalse(companion_bind._here("192.0.2.1"))     # TEST-NET-1: never a host's

    def test_its_server_has_the_panels_settings_on_its_own_address(self):
        config = companion_bind._config("100.64.0.7", 8001)
        panel = admin_panel.server_config(None, 8001)
        self.assertEqual(config.host, "100.64.0.7")
        for name in ("port", "ws", "ws_max_size", "ws_per_message_deflate", "log_level", "access_log"):
            with self.subTest(setting=name):
                self.assertEqual(getattr(config, name), getattr(panel, name))
        self.assertFalse(config.proxy_headers)
        self.assertTrue(panel.proxy_headers)
        self.assertEqual((config.lifespan, panel.lifespan), ("off", "auto"))
        self.assertEqual(config.timeout_graceful_shutdown, companion_bind.SHUTDOWN_S)
        self.assertEqual(panel.host, "127.0.0.1")

    def test_a_listener_on_an_address_still_here_is_left_alone(self):
        async def watch():
            task = asyncio.ensure_future(companion_bind._watch(MagicMock(), "127.0.0.1"))
            await asyncio.sleep(0.1)
            return task.done()

        with patch.object(companion_bind, "PROBE_EVERY_S", 0.01):
            self.assertFalse(asyncio.run(watch()))

    def test_its_app_has_companion_and_nothing_else(self):
        self.assertEqual([route.path for route in companion_bind.app().routes], ["/companion"])


class TestThePanelStartsIt(unittest.TestCase):
    """start_admin_panel hands its thread the address companion_bind.address
    gives, and the panel's coroutine starts a listener only for one."""

    def started_with(self, remote):
        targets = []

        class FakeThread:
            def __init__(self, target, **kwargs):
                targets.append(target)

            def start(self):
                pass

            def is_alive(self):
                return True

        ran = MagicMock()
        with patch.object(admin_panel, "_PANEL_THREAD", None), \
                patch.object(admin_panel, "ADMIN_PANEL_PASSWORD", "pw"), \
                patch.object(admin_panel, "CHAT_PASSWORD", "pw"), \
                patch.object(admin_panel.threading, "Thread", FakeThread), \
                patch.object(admin_panel, "create_app", MagicMock()), \
                patch.object(admin_panel, "uvicorn", MagicMock()), \
                patch.object(companion_bind, "address", lambda: remote), \
                patch.object(admin_panel, "_serve_panel", MagicMock(return_value="coroutine")) as serve, \
                patch.object(admin_panel.asyncio, "run", ran):
            admin_panel.start_admin_panel("the diary")
            targets[0]()
        ran.assert_called_once_with("coroutine")
        self.assertEqual(serve.call_args.args[2], "the diary")
        return serve.call_args.args[1]

    def test_the_address_reaches_the_panels_thread(self):
        self.assertEqual(self.started_with("100.64.0.7"), "100.64.0.7")
        self.assertIsNone(self.started_with(None))

    def test_no_address_no_listener(self):
        server = MagicMock()

        async def served():
            pass

        server.serve = served
        with patch.object(companion_bind, "supervise", MagicMock()) as supervise:
            asyncio.run(admin_panel._serve_panel(server, None))
        supervise.assert_not_called()

    def test_the_listener_ends_with_the_panels_server(self):
        """A panel whose server ended (a failed bind) takes the listener with
        it, then and there."""
        ended = []

        async def supervise(host, port, schedule_manager):
            try:
                await asyncio.sleep(3600)
            finally:
                ended.append(host)

        async def served():
            await asyncio.sleep(0.05)
            raise SystemExit(1)

        async def main():
            with self.assertRaises(SystemExit):
                await admin_panel._serve_panel(server, "100.64.0.7")
            await asyncio.sleep(0.05)
            return list(ended)

        server = MagicMock()
        server.serve = served
        with patch.object(companion_bind, "supervise", supervise):
            self.assertEqual(asyncio.run(main()), ["100.64.0.7"])

    def test_a_failure_waits_before_the_next_try(self):
        """Every way round the loop waits RETRY_S: a listener failing at
        once must not spin the panel's loop."""
        for failure in (OSError(errno.EADDRNOTAVAIL, "not here"), RuntimeError("exploded")):
            tries = []

            def bind(host, port, failure=failure):
                tries.append(host)
                if len(tries) > 20:
                    # Out, so a loop that never waits can't run away with memory.
                    raise asyncio.CancelledError
                raise failure

            async def main():
                task = asyncio.ensure_future(companion_bind.supervise("100.64.0.7", 8001))
                await asyncio.sleep(0.5)
                task.cancel()

            with self.subTest(failure=type(failure).__name__), patch.object(companion_bind, "_bind", bind), \
                    patch.object(companion_bind, "RETRY_S", 0.2), self.assertLogs(companion_bind.logger, "WARNING"):
                asyncio.run(main())
                self.assertIn(len(tries), (2, 3))

    def test_the_log_names_both_addresses(self):
        with patch.object(admin_panel, "_PANEL_THREAD", None), \
                patch.object(admin_panel, "ADMIN_PANEL_PASSWORD", "pw"), \
                patch.object(admin_panel, "CHAT_PASSWORD", "pw"), \
                patch.object(admin_panel.threading, "Thread", MagicMock()), \
                patch.object(admin_panel, "create_app", MagicMock()), \
                patch.object(admin_panel, "uvicorn", MagicMock()), \
                patch.multiple(fritz_utils, COMPANION_ENABLED=True, COMPANION_TOKEN=TOKEN,
                               COMPANION_BIND="100.64.0.7"), \
                self.assertLogs(admin_panel.logger, logging.INFO) as logs:
            admin_panel.start_admin_panel()
        said = " ".join(logs.output)
        self.assertIn(f"ws://127.0.0.1:{admin_panel.ADMIN_PANEL_PORT}/companion", said)
        self.assertIn(f"ws://100.64.0.7:{admin_panel.ADMIN_PANEL_PORT}/companion", said)


if __name__ == "__main__":
    unittest.main()
