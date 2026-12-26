"""main_discord's login and how it ends (plans/19-one-installer.md, I1).

client.run gave up when the first login failed for want of a network, and the
desk, served from on_ready, went with it. These log a real discord.Client in
to a Discord of the test's own on loopback: whether discord.py can be asked
twice is the question, and a mock would answer yes.
"""
import asyncio
import base64
import contextlib
import faulthandler
import gc
import hashlib
import http.server
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import discord.http
import yarl

import discord_turns
import main_discord
import mister_fritz

REPO = Path(__file__).resolve().parents[1]
TOKEN = "a-placeholder.that-is.no-token"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Api(http.server.BaseHTTPRequestHandler):
    """What discord.Client.login asks, answered 200 unless `server.statuses`
    says otherwise, one for each request."""

    def do_GET(self):
        self.server.asked.append((self.path, self.headers.get("Authorization")))
        status = self.server.statuses.pop(0) if self.server.statuses else 200
        me = {"id": "1", "username": "fritz", "discriminator": "0", "avatar": None, "global_name": None}
        app = {"id": "1", "name": "fritz", "icon": None, "description": "", "bot_public": True,
               "bot_require_code_grant": False, "verify_key": "", "flags": 0, "owner": me}
        body = json.dumps({"message": "no", "code": 0} if status != 200
                          else me if self.path.endswith("/users/@me") else app).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _Gateway(_Api):
    """And its gateway, on the same port. Each of `server.gateway` is what a
    try to connect there meets: an answer that lets nobody in, or the close
    code of a connection that is made."""

    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if "Upgrade" not in self.headers:
            super().do_GET()
            return
        what = self.server.gateway.pop(0)
        if what < 1000:
            self.send_error(what)
            return
        accept = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        self.send_response(101)
        for name, value in (("Upgrade", "websocket"), ("Connection", "Upgrade"),
                            ("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(accept.encode()).digest()).decode())):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(b"\x88\x02" + what.to_bytes(2, "big"))
        self.close_connection = True


@contextlib.contextmanager
def _discord_on(port: int, *statuses: int, gateway=()):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Gateway)
    server.gateway = list(gateway)
    server.asked, server.statuses = [], list(statuses)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class LoginCase(unittest.TestCase):
    def setUp(self):
        self.port = _free_port()
        self.waits: list[float] = []
        self.new_client()
        for module in (discord_turns, mister_fritz):        # told to stop here, not for the tests after
            p = patch.object(module, "_leaving", False)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(discord.http.Route, "BASE", f"http://127.0.0.1:{self.port}")
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(main_discord.relay_store, "purge_expired")
        self.purge = p.start()
        self.addCleanup(p.stop)

    def new_client(self) -> None:
        self.client = discord.Client(intents=discord.Intents.none())
        self.client.connect = AsyncMock()
        p = patch.object(main_discord, "client", self.client)
        p.start()
        self.addCleanup(p.stop)

    def run_discord(self, between=None, stop=None) -> int:
        """run_discord, its waits taken at once. `between(n)` is called in
        the nth of them."""
        real = asyncio.sleep

        async def sleep(seconds, *args):
            if seconds >= main_discord._LOGIN_RETRY_FIRST_S:
                self.waits.append(seconds)
                self.assertLess(len(self.waits), 20, "he would try for ever")
                if between:
                    between(len(self.waits))
                seconds = 0
            await real(seconds, *args)

        with patch.object(main_discord.asyncio, "sleep", sleep):
            return main_discord.run_discord(TOKEN, stop or main_discord._Stop())


class TestDiscordIsAway(LoginCase):
    def test_the_desks_reminders_run_meanwhile_on_his_loop(self):
        """Started before the first try, so they come however long it takes
        (plan 22); a scheduler keeps the loop it was started on."""
        manager, stop, loops = MagicMock(), main_discord._Stop(), []
        manager.start.side_effect = lambda **kwargs: loops.append((self.waits[:], asyncio.get_running_loop()))
        with patch.object(main_discord, "schedule_manager", manager), self.assertLogs("main_discord", "WARNING"):
            self.run_discord(lambda tries: loops.append(asyncio.get_running_loop()) or stop.ask(), stop)
        manager.start.assert_called_once_with(desk_only=True)
        self.assertEqual(loops, [([], loops[1]), loops[1]])

    def test_he_logs_in_once_it_is_back(self):
        """No network at first, then a server that is not up to it, then
        Discord."""
        up = []
        with contextlib.ExitStack() as stack:
            def between(tries):
                if tries == 2:
                    up.append(stack.enter_context(_discord_on(self.port, 503)))

            with self.assertLogs("main_discord", "WARNING") as said, self.assertNoLogs("asyncio", "ERROR"):
                with self.assertLogs("discord_servers", "WARNING") as warned:
                    self.assertEqual(self.run_discord(between), 0)
                gc.collect()            # an unclosed session is said as it is collected
            self.assertEqual(len(warned.output), 1, "that anyone can add him, once he is in")
        self.assertEqual(self.waits, [5, 10, 20])
        self.assertEqual(len(said.output), 3)
        for line in said.output:
            self.assertIn("Discord can't be reached", line)
            self.assertNotIn(TOKEN, line)
        self.client.connect.assert_awaited_once_with()
        self.assertEqual({auth for _, auth in up[0].asked}, {f"Bot {TOKEN}"})
        self.assertTrue(self.client.is_closed())

    def test_a_login_lost_half_way_is_begun_again(self):
        """/users/@me answered, and then nothing more."""
        with _discord_on(self.port, 200, 503) as api, self.assertLogs("main_discord", "WARNING"):
            self.assertEqual(self.run_discord(), 0)
        self.assertEqual(self.waits, [5])
        self.assertEqual(len([path for path, _ in api.asked if path.endswith("/users/@me")]), 2)
        self.client.connect.assert_awaited_once_with()

    def test_the_waits_grow_to_a_minute_and_stay(self):
        stop = main_discord._Stop()
        with _discord_on(self.port, *[503] * 7), self.assertLogs("main_discord", "WARNING"):
            self.run_discord(lambda tries: tries == 7 and stop.ask(), stop)
        self.assertEqual(self.waits, [5, 10, 20, 40, 60, 60, 60])


class TestItsGatewayIsAway(LoginCase):
    """R15 of plan 23: he is logged in, and then can't connect. The library
    makes each connection from the last, and the first has none."""

    def setUp(self):
        super().setUp()
        del self.client.connect             # discord.py's own, to the gateway of the test's
        for on, name, value in ((discord.gateway.DiscordWebSocket, "DEFAULT_GATEWAY", yarl.URL(f"ws://127.0.0.1:{self.port}/")),
                                (discord.client.ExponentialBackoff, "delay", lambda _: 0.0)):
            p = patch.object(on, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_he_connects_once_it_is_back(self):
        """Refused, then closed as he says hello; and then it is there, to say
        his token was reset, which ends it as ever."""
        with _discord_on(self.port, gateway=(503, 1001, 4004)) as api, \
                self.assertLogs("main_discord", "WARNING") as said, self.assertLogs("discord.client", "ERROR"):
            self.assertEqual(self.run_discord(), main_discord.EXIT_TOKEN_REFUSED)
        self.assertEqual((self.waits, api.gateway), ([5, 10], []))
        self.assertEqual([record.levelname for record in said.records], ["WARNING", "WARNING", "ERROR"])
        self.assertIn("(WSServerHandshakeError: 503", said.output[0])
        self.assertIn("(ReconnectWebSocket: ", said.output[1])
        for line in said.output[:2]:
            self.assertIn("let him log in and then not connect", line)
            self.assertNotIn(TOKEN, line)
        self.assertEqual(len([path for path, _ in api.asked if path.endswith("/users/@me")]), 1, "logged in once")
        self.purge.assert_called_once_with()        # RELAY_RETENTION_DAYS holds here too
        self.assertTrue(self.client.is_closed())

    def test_the_tries_go_on_until_he_is_stopped(self):
        stop = main_discord._Stop()
        with _discord_on(self.port, gateway=[503] * 7), self.assertLogs("main_discord", "WARNING"), \
                self.assertLogs("discord.client", "ERROR"):
            self.assertEqual(self.run_discord(lambda tries: tries == 7 and stop.ask(), stop), 0)
        self.assertEqual(self.waits, [5, 10, 20, 40, 60, 60, 60])

    def test_a_try_that_failed_is_let_go_of(self):
        """It holds its socket, by way of its traceback; and the next one can
        be the last for months."""
        class Lost(OSError):
            pass
        tries = []

        async def connect():
            if tries:
                self.assertIsNone(tries[0](), "still held")
                return
            try:
                lost = Lost("timed out")
                tries.append(weakref.ref(lost))
                raise lost
            except OSError:
                del lost
                raise AttributeError("sequence")
        self.client.connect = connect
        with _discord_on(self.port), self.assertLogs("main_discord", "WARNING") as said:
            self.assertEqual(self.run_discord(), 0)
        self.assertEqual((len(tries), self.waits), (1, [5]))
        self.assertIn("(Lost: timed out)", said.output[0])

    def test_after_a_connection_it_is_a_fault(self):
        """By then the library makes the next one itself, so this is not that."""
        async def connect():
            self.client.ws = MagicMock(open=False)
            try:
                raise OSError("connection reset")
            except OSError:
                raise AttributeError("sequence")
        self.client.connect = connect
        with _discord_on(self.port), self.assertRaises(AttributeError):
            self.run_discord()
        self.assertEqual(self.waits, [])


class TestRelaysWhileDiscordIsAway(LoginCase):
    """RELAY_RETENTION_DAYS is a promise. The purge that keeps it runs from
    on_ready (relay_housekeeping), which needs a login."""

    def away_for(self, tries: int) -> None:
        stop = main_discord._Stop()
        with _discord_on(self.port, *[503] * tries), self.assertLogs("main_discord", "WARNING"):
            self.run_discord(lambda n: n == tries and stop.ask(), stop)

    def test_old_ones_are_deleted_at_once_and_not_at_every_try(self):
        self.away_for(6)
        self.purge.assert_called_once_with()

    def test_and_again_each_hour(self):
        self.assertEqual(main_discord._RELAY_PURGE_EVERY_S, 3600)
        with patch.object(main_discord, "_RELAY_PURGE_EVERY_S", 0):
            self.away_for(3)
        self.assertEqual(self.purge.call_count, 3)

    def test_failing_it_does_not_end_the_tries(self):
        self.purge.side_effect = RuntimeError("the database is locked")
        self.away_for(3)
        self.assertEqual(len(self.waits), 3)

    def test_a_login_that_works_leaves_it_to_on_ready(self):
        with _discord_on(self.port):
            self.run_discord()
        self.purge.assert_not_called()


def _gateway_closed(code: int) -> discord.ConnectionClosed:
    return discord.ConnectionClosed(SimpleNamespace(close_code=code), shard_id=None, code=code)


class TestHowItEnds(LoginCase):
    def test_a_refused_token_is_said_and_never_tried_again(self):
        with _discord_on(self.port, 401) as api, self.assertLogs("main_discord", "ERROR") as said:
            self.assertEqual(self.run_discord(), main_discord.EXIT_TOKEN_REFUSED)
        self.assertEqual((len(api.asked), self.waits), (1, []))
        self.assertIn("Discord refused DISCORD_BOT_TOKEN", said.output[0])
        self.assertNotIn(TOKEN, said.output[0])
        self.assertTrue(self.client.is_closed())

    def test_a_token_reset_while_he_runs_is_said_too(self):
        """The gateway's refusal, when he next connects to it."""
        self.client.connect.side_effect = _gateway_closed(4004)
        with _discord_on(self.port), self.assertLogs("main_discord", "ERROR") as said:
            self.assertEqual(self.run_discord(), main_discord.EXIT_TOKEN_REFUSED)
        self.assertIn("Discord refused DISCORD_BOT_TOKEN", said.output[0])

    def test_the_status_is_told_apart(self):
        """1 is any crash, and 2 is Python's own for a command it can't read."""
        self.assertNotIn(main_discord.EXIT_TOKEN_REFUSED, (0, 1, 2))

    def test_ctrl_c_is_an_ordinary_end(self):
        self.client.connect.side_effect = KeyboardInterrupt
        with _discord_on(self.port):
            self.assertEqual(self.run_discord(), 0)

    def test_anything_else_is_not_swallowed(self):
        for error in (RuntimeError("a fault of his own"), AttributeError("another"), asyncio.CancelledError(),
                      _gateway_closed(4011)):
            with self.subTest(error=type(error).__name__):
                self.new_client()
                self.client.connect.side_effect = error
                with _discord_on(self.port), self.assertRaises(type(error)):
                    self.run_discord()

    def test_discords_loggers_get_no_handler_of_their_own(self):
        before = {name: list(logging.getLogger(name).handlers) for name in ("", "discord")}
        with _discord_on(self.port):
            self.run_discord()
        self.assertEqual({name: list(logging.getLogger(name).handlers) for name in before}, before)


class TestAskedToStop(LoginCase):
    def test_while_he_is_connected(self):
        stop, connected = main_discord._Stop(), threading.Event()

        async def connect():
            connected.set()
            await asyncio.wait_for(asyncio.Event().wait(), 20)

        self.client.connect.side_effect = connect
        threading.Thread(target=lambda: connected.wait(10) and stop.ask(), daemon=True).start()
        began = time.monotonic()
        with _discord_on(self.port):
            self.assertEqual(self.run_discord(stop=stop), 0)
        self.assertLess(time.monotonic() - began, 10, "heard only when the loop next woke by itself")
        self.assertTrue(self.client.is_closed())

    def test_what_he_is_at_ends_before_his_client_closes(self):
        """Nothing can be said on Discord after it."""
        stop, seen = main_discord._Stop(), []

        async def connect():
            stop.ask()
            await asyncio.wait_for(asyncio.Event().wait(), 20)

        async def leave_off():
            await asyncio.sleep(0.01)           # as it does: cancelled once, he may wait again
            seen.append(self.client.is_closed())
        self.client.connect.side_effect = connect
        with _discord_on(self.port), patch.object(main_discord, "_leave_off", leave_off):
            self.assertEqual(self.run_discord(stop=stop), 0)
        self.assertEqual((seen, self.client.is_closed()), ([False], True))

    def test_nor_is_that_done_where_nobody_told_him_to(self):
        with _discord_on(self.port), patch.object(main_discord, "_leave_off", AsyncMock()) as left:
            self.run_discord()
        left.assert_not_awaited()

    def test_before_he_began(self):
        stop = main_discord._Stop()
        stop.ask()
        with _discord_on(self.port):
            self.assertEqual(self.run_discord(stop=stop), 0)
        self.client.connect.assert_not_awaited()

    def test_after_he_ended_it_does_nothing(self):
        stop = main_discord._Stop()
        with _discord_on(self.port):
            self.run_discord(stop=stop)
        stop.ask()                      # the loop is closed: calling into it would raise
        self.assertTrue(stop.asked)

    def test_by_sigterm(self):
        """`docker compose stop`, systemd and kill: he leaves as on Ctrl+C,
        so that he closes Discord and lets go of his models."""
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        stop = main_discord._Stop()
        main_discord.stop_when_told(stop)

        async def connect():
            signal.raise_signal(signal.SIGTERM)
            await asyncio.wait_for(asyncio.Event().wait(), 20)

        self.client.connect.side_effect = connect
        with _discord_on(self.port):
            self.assertEqual(self.run_discord(stop=stop), 0)
        self.assertTrue(stop.asked)
        self.assertTrue(self.client.is_closed())

    def test_sigterm_as_the_stop_is_being_handed_over(self):
        """Its handler breaks into whatever the main thread does, which may
        hold the very lock that ask() waits for."""
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        stop, heard = main_discord._Stop(), threading.Event()
        main_discord.stop_when_told(stop)
        stop._cancel = heard.set
        faulthandler.dump_traceback_later(30, exit=True)    # a deadlock would never fail
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        with stop._lock:
            signal.raise_signal(signal.SIGTERM)
            self.assertFalse(stop.asked)
        self.assertTrue(heard.wait(10))


class TestTheRealProcess(unittest.TestCase):
    """main_discord.py itself, with a Discord of the test's own or none."""

    LIMIT = 120

    def setUp(self):
        self.home = os.path.realpath(tempfile.mkdtemp(prefix="fritz-discord-away-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.log = Path(self.home, "log.txt")

    def said(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")

    @contextlib.contextmanager
    def started(self, discords_port: int, panel: int):
        code = textwrap.dedent(f"""
            import runpy, sys
            import discord.http
            discord.http.Route.BASE = "http://127.0.0.1:{discords_port}"
            sys.argv = ["main_discord.py"]
            sys.path.insert(0, {str(REPO)!r})
            runpy.run_path({str(REPO / "main_discord.py")!r}, run_name="__main__")
        """)
        kept = {k: v for k, v in os.environ.items()
                if k not in ("DB_NAME", "CHAT_DB_NAME", "SCHEDULE_DB", "CHROMA_DB_PATH", "WORKSPACES_ROOT",
                             "DOC_FOLDER", "AUDIT_LOG_PATH", "CHAT_COOKIE_SECRET")}
        with open(self.log, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-c", code], cwd=REPO, stdin=subprocess.PIPE, stdout=log, stderr=log,
                env={**kept, "FRITZ_HOME": self.home, "FRITZ_STOP_WITH_STDIN": "true",
                     "DISCORD_BOT_TOKEN": TOKEN, "ROOT_USER": "discord-1", "ADMIN_PANEL_PASSWORD": "pw",
                     "ADMIN_PANEL_PORT": str(panel), "METRICS_PORT": str(_free_port()),
                     "OLLAMA_HOST": f"http://127.0.0.1:{_free_port()}", "AUTO_DOWNLOAD_NLTK": "false"})
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if not proc.stdin.closed:
                proc.stdin.close()
        self.assertNotIn("Traceback", self.said())
        self.assertNotIn(TOKEN, self.said())

    def test_the_panel_is_served_while_discord_is_away_and_his_input_stops_him(self):
        panel = _free_port()
        with self.started(_free_port(), panel) as proc:
            end = time.monotonic() + self.LIMIT
            while "Discord can't be reached" not in self.said() or self.status(panel) is None:
                self.assertIsNone(proc.poll(), self.said()[-3000:])
                self.assertLess(time.monotonic(), end, self.said()[-3000:])
                time.sleep(0.2)
            self.assertEqual(self.status(panel), 401, "the panel asks for its password")
            self.assertTrue(Path(self.home, "fritz.db").is_file())
            proc.stdin.close()
            self.assertEqual(proc.wait(30), 0, self.said()[-3000:])
        self.assertIn("Standard input was closed", self.said())

    def test_a_refused_token_is_his_exit_status(self):
        """What started him reads the process's status, not run_discord's."""
        port = _free_port()
        with _discord_on(port, 401), self.started(port, _free_port()) as proc:
            self.assertEqual(proc.wait(self.LIMIT), 3, self.said()[-3000:])
        self.assertIn("Discord refused DISCORD_BOT_TOKEN", self.said())

    @staticmethod
    def status(port: int) -> int | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as answer:
                return answer.status
        except urllib.error.HTTPError as e:
            return e.code
        except OSError:
            return None


if __name__ == "__main__":
    unittest.main()
