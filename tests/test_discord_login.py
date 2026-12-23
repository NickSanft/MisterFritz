"""main_discord's login and how it ends (plans/19-one-installer.md, I1).

client.run gave up when the first login failed for want of a network, and the
desk, served from on_ready, went with it. These log a real discord.Client in
to a Discord of the test's own on loopback: whether discord.py can be asked
twice is the question, and a mock would answer yes.
"""
import asyncio
import contextlib
import gc
import http.server
import json
import logging
import os
import shutil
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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import discord.http

import main_discord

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


@contextlib.contextmanager
def _discord_on(port: int, *statuses: int):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Api)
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

    def test_the_intent_being_off_is_said(self):
        self.client.connect.side_effect = discord.PrivilegedIntentsRequired(None)
        with _discord_on(self.port), self.assertLogs("main_discord", "ERROR") as said:
            self.assertEqual(self.run_discord(), main_discord.EXIT_INTENT_OFF)
        self.assertIn("Message Content Intent is off", said.output[0])

    def test_the_statuses_are_told_apart(self):
        """1 is any crash, and 2 is Python's own for a command it can't read."""
        self.assertEqual(len({0, 1, 2, main_discord.EXIT_TOKEN_REFUSED, main_discord.EXIT_INTENT_OFF}), 5)

    def test_ctrl_c_is_an_ordinary_end(self):
        self.client.connect.side_effect = KeyboardInterrupt
        with _discord_on(self.port):
            self.assertEqual(self.run_discord(), 0)

    def test_anything_else_is_not_swallowed(self):
        for error in (RuntimeError("a fault of his own"), asyncio.CancelledError(), _gateway_closed(4011)):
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
