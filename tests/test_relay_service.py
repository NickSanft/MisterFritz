"""relay_service: a send on the bot's loop, from a pool thread, with a hard time limit (plan 12, PR 8)."""
import asyncio
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import relay_service


class _BotLoop:
    """A loop running in a thread of its own, as the bot's does."""

    def __enter__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        while not self.loop.is_running():
            time.sleep(0.001)
        return self.loop

    def __exit__(self, *exc):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


class TestRelay(unittest.TestCase):
    """relay(): the relay tool's send (relay_agent.deliver, as main_discord
    installs it), through run() (plan 12, PR 9)."""

    def setUp(self):
        self.addCleanup(relay_service.uninstall)

    def test_the_request_reaches_the_send_on_the_loop(self):
        asked = []

        async def deliver(**request):
            asked.append(request)
            return "DELIVERED: yes"

        with _BotLoop() as loop:
            relay_service.install(loop, deliver)
            self.assertTrue(relay_service.can_carry())
            said = relay_service.relay(sender="discord-1", name="Sam", body="hi")
        self.assertEqual(said, "DELIVERED: yes")
        self.assertEqual(asked, [{"sender": "discord-1", "name": "Sam", "body": "hi"}])
        self.assertFalse(relay_service.can_carry())                # the loop has stopped

    def test_no_send_given_carries_nothing(self):
        with _BotLoop() as loop:
            relay_service.install(loop)
            self.assertTrue(relay_service.installed())
            self.assertFalse(relay_service.can_carry())
            self.assertEqual(relay_service.relay(name="Sam"), relay_service.NOT_RUNNING)

    def test_a_loop_given_again_keeps_the_send(self):
        async def deliver(**request):
            return "DELIVERED: yes"

        with _BotLoop() as first:
            relay_service.install(first, deliver)
        with _BotLoop() as second:                 # a reconnect's on_ready
            relay_service.install(second)
            self.assertEqual(relay_service.relay(), "DELIVERED: yes")
        relay_service.uninstall()
        self.assertFalse(relay_service.can_carry())


class TestRun(unittest.TestCase):

    def setUp(self):
        self.addCleanup(relay_service.uninstall)
        patcher = patch.object(relay_service.METRICS, "increment")
        self.counted = patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_coroutine_s_answer_from_the_bot_s_loop(self):
        where = []

        async def deliver():
            where.append(threading.current_thread())
            await asyncio.sleep(0)
            return "DELIVERED to Alice."
        with _BotLoop() as loop:
            relay_service.install(loop)
            self.assertTrue(relay_service.installed())
            self.assertEqual(relay_service.run(deliver), "DELIVERED to Alice.")
            self.assertIsNot(where[0], threading.current_thread())
        self.counted.assert_not_called()

    def test_a_hard_time_limit_and_the_send_cancelled(self):
        cancelled = threading.Event()

        async def stuck():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        with _BotLoop() as loop, self.assertLogs(relay_service.logger, "WARNING") as logs:
            relay_service.install(loop)
            t0 = time.monotonic()
            said = relay_service.run(stuck, timeout=0.2)
            self.assertLess(time.monotonic() - t0, 2)
            self.assertTrue(cancelled.wait(2))
        self.assertEqual(said, relay_service.TIMED_OUT.format(seconds=0.2))
        self.assertTrue(said.startswith("FAILED"))
        self.assertIn("0.2 seconds", said)
        self.assertIn("do not send it again", said)
        self.counted.assert_called_once_with("relay.tool_timeout")
        self.assertIn("took over 0.2 s; cancelled", logs.output[0])

    def test_a_pool_of_stuck_sends_frees_every_thread(self):
        """BLOCKING_POOL_SIZE (8) waits on a Discord that never answers each
        end at the limit, together, rather than parking the pool for good."""
        async def stuck():
            await asyncio.sleep(30)
        with _BotLoop() as loop, self.assertLogs(relay_service.logger, "WARNING"):
            relay_service.install(loop)
            t0 = time.monotonic()
            with ThreadPoolExecutor(8) as pool:
                said = list(pool.map(lambda _: relay_service.run(stuck, timeout=0.3), range(8)))
            self.assertLess(time.monotonic() - t0, 3)
        self.assertEqual(said, [relay_service.TIMED_OUT.format(seconds=0.3)] * 8)

    def test_the_default_limit(self):
        self.assertEqual(relay_service.TIMEOUT_SEC, 15.0)
        with _BotLoop() as loop:
            relay_service.install(loop)
            with patch.object(relay_service, "TIMEOUT_SEC", 0.1), \
                    self.assertLogs(relay_service.logger, "WARNING"):
                self.assertIn("0.1 seconds", relay_service.run(lambda: asyncio.sleep(30)))

    def test_not_running_makes_no_coroutine(self):
        made = []

        def make():
            made.append(1)
            return asyncio.sleep(0, result="DELIVERED")
        self.assertFalse(relay_service.installed())
        self.assertEqual(relay_service.run(make), relay_service.NOT_RUNNING)
        with _BotLoop() as loop:
            relay_service.install(loop)
        self.assertFalse(relay_service.installed())                    # stopped and closed
        self.assertEqual(relay_service.run(make), relay_service.NOT_RUNNING)
        idle = asyncio.new_event_loop()
        self.addCleanup(idle.close)
        relay_service.install(idle)                                    # never run
        self.assertEqual(relay_service.run(make), relay_service.NOT_RUNNING)
        self.assertEqual(made, [])
        self.assertTrue(relay_service.NOT_RUNNING.startswith("FAILED"))

    def test_an_error_is_ours_and_said_so(self):
        async def broken():
            raise RuntimeError("a bug")

        async def a_number():
            return 3

        def no_coroutine():
            raise KeyError("x")
        with _BotLoop() as loop:
            relay_service.install(loop)
            for make, logged in ((broken, "failed: RuntimeError"), (a_number, "answered int, not words"),
                                 (no_coroutine, "could not start: KeyError")):
                with self.subTest(logged=logged), self.assertLogs(relay_service.logger, "WARNING") as logs:
                    self.assertEqual(relay_service.run(make), relay_service.BROKE)
                self.assertIn(logged, logs.output[0])
        self.assertEqual([c.args[0] for c in self.counted.call_args_list], ["relay.tool_error"] * 3)
        self.assertIn("cannot say whether the message was sent", relay_service.BROKE)

    def test_never_waits_on_the_loop_it_needs(self):
        made = []

        async def misuse():
            return relay_service.run(lambda: made.append(1))
        with _BotLoop() as loop, self.assertLogs(relay_service.logger, "ERROR"):
            relay_service.install(loop)
            said = asyncio.run_coroutine_threadsafe(misuse(), loop).result(2)
        self.assertEqual(said, relay_service.ON_THE_LOOP)
        self.assertEqual(made, [])

    def test_neutral_ground(self):
        """Neither the brain nor the relay's router: either may use it."""
        import ast
        import inspect
        imported = set()
        for node in ast.walk(ast.parse(inspect.getsource(relay_service))):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(imported, {"asyncio", "concurrent", "logging", "typing", "observability"})


if __name__ == "__main__":
    unittest.main()
