"""
Tests for Discord-specific utilities in main_discord.py.

main_discord.py has module-level side-effects (bot creation).
We mock the heavy modules before importing so no Discord connection or TTS
model load is required.
"""
import asyncio
import pathlib
import threading
import time
import unittest

import discord
from unittest.mock import AsyncMock, MagicMock, patch

# tts (prevents a TTS model download), image_generator and document_engine are
# stubbed in tests/conftest.py before any test module is collected.

import admin_panel  # noqa: E402
import main_discord  # noqa: E402
import mister_fritz  # noqa: E402
import speech  # noqa: E402
from main_discord import split_into_chunks, StreamingMessageHandler  # noqa: E402
from tests.test_discord_voice import Call  # noqa: E402


# ---------------------------------------------------------------------------
# Tests for split_into_chunks
# ---------------------------------------------------------------------------

class TestSplitIntoChunks(unittest.TestCase):
    def test_short_string_not_split(self):
        result = split_into_chunks("hello", 2000)
        self.assertEqual(result, ["hello"])

    def test_exact_boundary_not_split(self):
        s = "x" * 2000
        result = split_into_chunks(s, 2000)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], s)

    def test_long_string_split_correctly(self):
        s = "a" * 5000
        result = split_into_chunks(s, 2000)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[0]), 2000)
        self.assertEqual(len(result[1]), 2000)
        self.assertEqual(len(result[2]), 1000)

    def test_chunks_reassemble_to_original(self):
        original = "hello world " * 300  # 3600 chars
        chunks = split_into_chunks(original, 2000)
        self.assertEqual("".join(chunks), original)

    def test_empty_string_returns_empty_list(self):
        result = split_into_chunks("", 2000)
        self.assertEqual(result, [])

    def test_custom_chunk_size(self):
        result = split_into_chunks("abcde", 2)
        self.assertEqual(result, ["ab", "cd", "e"])


# ---------------------------------------------------------------------------
# Tests for StreamingMessageHandler
# ---------------------------------------------------------------------------

class TestStreamingMessageHandler(unittest.IsolatedAsyncioTestCase):
    def _make_handler(self, min_interval: float = 0.0):
        mock_message = MagicMock()
        mock_message.edit = AsyncMock()
        mock_message.channel = MagicMock()
        mock_message.channel.send = AsyncMock()
        loop = asyncio.get_event_loop()
        return StreamingMessageHandler(mock_message, loop, min_update_interval=min_interval), mock_message

    async def test_update_text_calls_edit(self):
        handler, msg = self._make_handler()
        await handler.update_text("Hello!")
        msg.edit.assert_called()

    async def test_final_update_short_text(self):
        handler, msg = self._make_handler()
        await handler.final_update("Short response")
        msg.edit.assert_called_with(content="Short response", view=None)

    async def test_final_update_long_text_truncated_in_edit(self):
        handler, msg = self._make_handler()
        long_text = "x" * 2500
        await handler.final_update(long_text)
        call_args = msg.edit.call_args
        content = call_args[1].get("content") or (call_args[0][0] if call_args[0] else "")
        self.assertLessEqual(len(content), 2000)

    async def test_final_update_with_files_sends_separately(self):
        handler, msg = self._make_handler()
        await handler.final_update("Short", [("cat.png", b"a cat")])
        # Files should be sent as a separate channel.send when text is short
        msg.channel.send.assert_called()

    async def test_pending_text_tracks_latest(self):
        handler, msg = self._make_handler(min_interval=0.0)
        # Multiple quick updates — final state should reflect last update
        handler.pending_text = "first"
        handler.pending_text = "second"
        handler.pending_text = "third"
        await handler.update_text("third")
        self.assertEqual(handler.current_text, "third")

    async def test_rate_limiting_respected(self):
        handler, msg = self._make_handler(min_interval=0.05)
        handler.last_update_time = time.time()  # simulate a recent edit
        start = time.time()
        await handler.update_text("Rate limited text")
        elapsed = time.time() - start
        # Should have waited ~0.05s
        self.assertGreaterEqual(elapsed, 0.04)


class TestStatusLine(unittest.IsolatedAsyncioTestCase):
    """Progress renders inside the placeholder message. It used to be a
    separate permanent ctx.channel.send per tool notice, which could land
    below the very placeholder it was describing."""

    def _make_handler(self):
        msg = MagicMock()
        msg.edit = AsyncMock()
        msg.channel = MagicMock()
        msg.channel.send = AsyncMock()
        return StreamingMessageHandler(msg, asyncio.get_event_loop(),
                                       min_update_interval=0.0), msg

    async def test_status_before_the_first_token_is_shown(self):
        """The common case for a tool-using turn, and the one that was broken.

        A progress notice arriving before any token had pending_text == "",
        which is falsy — the old guard skipped the edit entirely, so the
        placeholder sat on "Mister Fritz is thinking..." and the notice only
        appeared once tokens started arriving, by which point it was stale.
        The existing test below hides this because it calls update_text first.
        """
        handler, msg = self._make_handler()
        await handler.set_status("🌐 Making enquiries further afield.")
        msg.edit.assert_awaited()
        self.assertIn("Making enquiries further afield.",
                      msg.edit.call_args.kwargs["content"])

    async def test_status_then_tokens_keeps_both(self):
        handler, msg = self._make_handler()
        await handler.set_status("📚 Consulting the library.")
        await handler.update_text("Here is what I found")
        content = msg.edit.call_args.kwargs["content"]
        self.assertTrue(content.startswith("📚 Consulting the library."))
        self.assertIn("Here is what I found", content)

    async def test_status_appears_above_the_body(self):
        handler, msg = self._make_handler()
        await handler.update_text("the reply so far")
        await handler.set_status("🔍 Searching the web…")
        content = msg.edit.call_args.kwargs["content"]
        self.assertTrue(content.startswith("🔍 Searching the web…"))
        self.assertIn("the reply so far", content)

    async def test_clearing_the_status_removes_it(self):
        handler, msg = self._make_handler()
        await handler.update_text("body")
        await handler.set_status("working…")
        await handler.set_status(None)
        self.assertEqual(msg.edit.call_args.kwargs["content"], "body")

    async def test_composed_output_never_exceeds_the_cap(self):
        handler, _msg = self._make_handler()
        handler.status_text = "a status line of some length"
        composed = handler._compose("x" * 5000)
        self.assertLessEqual(len(composed), 2000)

    async def test_long_body_keeps_the_TAIL_not_the_head(self):
        # The old [:2000] froze the visible text once a reply passed the cap —
        # the user watched a stationary prefix while tokens kept arriving.
        handler, _msg = self._make_handler()
        body = "START" + ("x" * 3000) + "NEWEST"
        composed = handler._compose(body)
        self.assertTrue(composed.endswith("NEWEST"))
        self.assertNotIn("START", composed)
        self.assertTrue(composed.startswith("…"))

    async def test_final_update_clears_the_status_line(self):
        handler, msg = self._make_handler()
        handler.status_text = "still working…"
        await handler.final_update("the finished reply")
        self.assertIsNone(handler.status_text)
        self.assertEqual(msg.edit.call_args.kwargs["content"], "the finished reply")


class TestFinalUpdateChunking(unittest.IsolatedAsyncioTestCase):
    """final_update owns chunking; on_message used to duplicate the logic."""

    def _make_handler(self):
        msg = MagicMock()
        msg.edit = AsyncMock()
        msg.channel = MagicMock()
        msg.channel.send = AsyncMock()
        return StreamingMessageHandler(msg, asyncio.get_event_loop(),
                                       min_update_interval=0.0), msg

    async def test_long_reply_is_chunked_across_messages(self):
        handler, msg = self._make_handler()
        await handler.final_update("word " * 900)      # ~4500 chars
        self.assertGreaterEqual(msg.channel.send.await_count, 1)
        first = msg.edit.call_args.kwargs["content"]
        self.assertLessEqual(len(first), 2000)

    async def test_every_chunk_fits_the_cap(self):
        handler, msg = self._make_handler()
        await handler.final_update("word " * 1500)
        sent = [msg.edit.call_args.kwargs["content"]]
        sent += [c.args[0] for c in msg.channel.send.await_args_list if c.args]
        for chunk in sent:
            with self.subTest(n=len(chunk)):
                self.assertLessEqual(len(chunk), 2000)

    async def test_no_text_is_lost_across_the_chunks(self):
        handler, msg = self._make_handler()
        marker = "UNIQUE_TAIL_MARKER"
        await handler.final_update(("word " * 900) + marker)
        sent = [msg.edit.call_args.kwargs["content"]]
        sent += [c.args[0] for c in msg.channel.send.await_args_list if c.args]
        self.assertIn(marker, "".join(sent))

    async def test_files_still_follow_the_text(self):
        handler, msg = self._make_handler()
        await handler.final_update("word " * 900, [("cat.png", b"a cat")])
        self.assertTrue(any(
            "files" in c.kwargs for c in msg.channel.send.await_args_list))


class TestIdentityRecordedOnlyForRealTurns(unittest.TestCase):
    """The bot used to record ITSELF as one of its own users.

    identity_store.record ran before the `ctx.author == client.user` guard, so
    every message Fritz sent upserted an alias row for the bot account — and it
    also fired for ambient guild chatter he was never addressed in, quietly
    building a roster of people who had not interacted with him at all.

    Source-level because on_message is a client event handler whose collaborators
    (a live gateway, a Message, a Channel) make a behavioural test far more
    scaffolding than the assertion is worth — and the bug is purely one of
    statement order, which is exactly what this checks.
    """

    def test_record_comes_after_the_early_returns(self):
        src = (pathlib.Path(__file__).resolve().parent.parent
               / "main_discord.py").read_text(encoding="utf-8")
        body = src.split("async def on_message(", 1)[1]
        self_guard = body.index("ctx.author == client.user")
        mention_guard = body.index("not _addressed(ctx)")
        record = body.index("identity_store.record(")
        self.assertGreater(record, self_guard,
                           "identity_store.record runs before the self-check — "
                           "the bot records itself as a user")
        self.assertGreater(record, mention_guard,
                           "identity_store.record runs before the mention "
                           "check — ambient chatter creates alias rows")




class TestStreamingCallbackFactory(unittest.IsolatedAsyncioTestCase):
    """The callback ask_stuff invokes from a worker thread.

    It was a closure inside on_message, so reaching it meant standing up a live
    gateway — and nothing covered its arity, its cross-thread rate limit, or
    the fact that a restart must bypass that limit. Extracting the factory is
    what made these three assertions possible at all.
    """

    def _handler(self):
        h = MagicMock()
        h.update_text = AsyncMock()
        return h

    async def test_rate_limit_drops_intermediate_hops(self):
        """At ~40 tokens/s an unthrottled callback queues 40 coroutines a
        second onto the gateway loop."""
        h = self._handler()
        cb = main_discord.make_streaming_callback(h, asyncio.get_event_loop(),
                                                  min_interval=60.0)
        cb("a", "a", True)      # first call always goes
        cb("b", "ab", False)    # dropped
        cb("c", "abc", False)   # dropped
        await asyncio.sleep(0.05)   # let run_coroutine_threadsafe drain
        self.assertEqual(h.update_text.await_count, 1)

    async def test_restart_is_never_dropped(self):
        """A restart marks a NEW answer segment. Skipping it would leave the
        previous segment's text on screen."""
        h = self._handler()
        cb = main_discord.make_streaming_callback(h, asyncio.get_event_loop(),
                                                  min_interval=60.0)
        cb("a", "a", False)
        cb("x", "x", True)      # must bypass the limit
        await asyncio.sleep(0.05)   # let run_coroutine_threadsafe drain
        self.assertEqual(h.update_text.await_count, 2)
        self.assertEqual(h.update_text.await_args.args[0], "x")

    async def test_it_sends_accumulated_not_the_delta(self):
        """A Discord edit replaces the whole body, so the delta alone would
        show only the newest token."""
        h = self._handler()
        cb = main_discord.make_streaming_callback(h, asyncio.get_event_loop(),
                                                  min_interval=0.0)
        cb("well", "Very well", False)
        await asyncio.sleep(0.05)   # let run_coroutine_threadsafe drain
        self.assertEqual(h.update_text.await_args.args[0], "Very well")

    def test_it_accepts_the_three_argument_contract(self):
        import inspect
        cb = main_discord.make_streaming_callback(self._handler(), MagicMock())
        params = list(inspect.signature(cb).parameters)
        self.assertEqual(params, ["delta", "accumulated", "restart"])

class OnReadyCase(unittest.IsolatedAsyncioTestCase):
    """Drives the real `on_ready` body with everything heavy patched out.

    Nothing executed `on_ready` before this class: it was read as source by
    test_packaging and test_relay_buttons, never run. But its whole job is to
    assemble the process - scheduler, relay housekeeping, admin panel,
    pre-warm, the command cog, the tree error hook - so the only question
    worth asking is whether it reaches the end, and only the real body can
    answer that.
    """

    def setUp(self):
        self.client = MagicMock()
        self.client.tree = MagicMock()
        self.client.tree.sync = AsyncMock(return_value=[])
        self.scheduler = MagicMock()
        self.cog = MagicMock()
        self.gw2_cog = MagicMock(name="gw2-cog")
        self.plex_cog = MagicMock(name="plex-cog")

        # A real registry rather than a bare mock: on_ready asks get_cog
        # whether it has already registered, so a client that always answers
        # "yes" (any MagicMock attribute is truthy) or always "no" would make
        # the idempotency tests below meaningless in opposite directions.
        self.cogs = {}

        async def _add_cog(cog, **kwargs):
            self.cogs["GW2Commands" if cog is self.gw2_cog else "PlexCommands" if cog is self.plex_cog else "FritzCommands"] = cog

        self.client.add_cog = AsyncMock(side_effect=_add_cog)
        self.client.get_cog = MagicMock(side_effect=lambda name: self.cogs.get(name))

        # Module-level once-only state, reset so test order cannot decide
        # whether a step is skipped.
        for module, name, value in (
            (main_discord, "_models_prewarmed", False),
            (main_discord, "_schedules_started", False),
            (main_discord, "_finding_his_voice", None),
            (main_discord, "_catching_up", None),
            (speech, "_voice", None),           # so his voice is looked for
            (admin_panel, "_PANEL_THREAD", None),
        ):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        replacements = {
            "client": self.client,
            "schedule_manager": None,
            "ScheduleManager": MagicMock(return_value=self.scheduler),
            "relay_housekeeping": AsyncMock(),
            "start_admin_panel": MagicMock(),
            "prewarm_models": MagicMock(),
            "FritzCommands": MagicMock(return_value=self.cog),
            "GW2Commands": MagicMock(return_value=self.gw2_cog),
            "PlexCommands": MagicMock(return_value=self.plex_cog),
        }
        for name, value in replacements.items():
            patcher = patch.object(main_discord, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        missed = patch.object(main_discord.relay_router, "catch_up", AsyncMock())
        self.caught_up = missed.start()
        self.addCleanup(missed.stop)
        installed = patch.object(main_discord.relay_router, "ensure_installed", MagicMock())
        installed.start()
        self.addCleanup(installed.stop)
        tidy = patch.object(main_discord.discord_turns, "tidy", AsyncMock())
        self.tidied = tidy.start()
        self.addCleanup(tidy.stop)
        look = patch.object(main_discord.discord_servers, "look", AsyncMock())
        self.looked = look.start()
        self.addCleanup(look.stop)
        seals = patch.object(main_discord.discord_seals, "put_up", MagicMock())
        self.put_up = seals.start()
        self.addCleanup(seals.stop)
        banner = patch.object(main_discord.discord_banner, "keep", MagicMock())
        self.banner_kept = banner.start()
        self.addCleanup(banner.stop)
        films = patch.object(main_discord.discord_plex, "keep", MagicMock())
        self.films_kept = films.start()
        self.addCleanup(films.stop)
        # His own asks the Ollama of whoever runs the tests.
        status = patch.object(main_discord.discord_status, "LINE", MagicMock())
        self.status = status.start()
        self.addCleanup(status.stop)

    async def ready(self):
        """on_ready, and the voice it has looked for behind it."""
        await main_discord.on_ready()
        await main_discord._finding_his_voice

    def _loading_tts(self, outcome):
        """What comes of XTTS, the slow voice he may have at start: Kokoro's
        files are never there in a test (conftest)."""
        return patch.object(speech, "Xtts", MagicMock(**outcome))

    def assert_the_bot_came_up(self):
        """The assertions that matter: a boot that stops early is silent."""
        self.assertTrue(main_discord.ScheduleManager.called, "no scheduler")
        self.scheduler.start.assert_called_once()
        main_discord.relay_housekeeping.assert_awaited_once()
        main_discord.start_admin_panel.assert_called_once()
        main_discord.prewarm_models.assert_called_once()
        self.client.add_cog.assert_awaited_once_with(self.cog)
        self.assertIs(self.client.tree.on_error, main_discord.handle_tree_error)
        self.client.tree.sync.assert_awaited_once()
        self.looked.assert_awaited_once_with(self.client)
        # The answers he was in the middle of as he was last stopped.
        self.tidied.assert_awaited_once_with(self.client)
        self.put_up.assert_called_once_with(self.client)
        self.banner_kept.assert_called_once_with(self.client)
        self.films_kept.assert_called_once_with(self.client)


class TestTheGuildWars2Cog(OnReadyCase):
    """plans/15-guild-wars-2.md, G4: /gw2 is there only while GW2_ENABLED is
    on, added once however many times the gateway reconnects, and never at
    the cost of the boot. Off, the assertions above (one add_cog) are the
    test of it."""

    async def test_on_it_is_added_once_across_reconnects(self):
        with patch.object(main_discord.fritz_utils, "GW2_ENABLED", True),                 self._loading_tts({"return_value": MagicMock()}):
            for _ in range(3):
                await self.ready()
        self.assertEqual([call.args[0] for call in self.client.add_cog.await_args_list],
                         [self.cog, self.gw2_cog])
        self.assertEqual((main_discord.FritzCommands.call_count, main_discord.GW2Commands.call_count), (1, 1))
        self.assertIs(main_discord.FritzCommands.call_args.args[2], main_discord._answer_command, "/ask's")
        main_discord.GW2Commands.assert_called_once_with(self.client)
        self.assertIs(self.cogs["GW2Commands"], self.gw2_cog)
        self.assertEqual(self.client.tree.sync.await_count, 3)

    async def test_so_is_plexs(self):
        with patch.object(main_discord.fritz_utils, "PLEX_ENABLED", True), self._loading_tts({"return_value": MagicMock()}):
            for _ in range(2):
                await self.ready()
        self.assertEqual([call.args[0] for call in self.client.add_cog.await_args_list], [self.cog, self.plex_cog])
        main_discord.PlexCommands.assert_called_once_with(self.client)

    async def test_nor_does_plexs_failing_cost_anything(self):
        async def _add_cog(cog, **kwargs):
            if cog is self.plex_cog:
                raise RuntimeError("no")
            self.cogs["FritzCommands"] = cog
        self.client.add_cog.side_effect = _add_cog
        with patch.object(main_discord.fritz_utils, "PLEX_ENABLED", True), self._loading_tts({"return_value": MagicMock()}), \
                self.assertLogs(main_discord.logger, "ERROR"):
            await self.ready()
        self.client.tree.sync.assert_awaited_once()

    async def test_what_discord_has_of_his_commands_is_kept(self):
        """Plan 23, R21. A sync that fails leaves what is known."""
        self.addCleanup(main_discord.discord_answers.learn, [])
        synced = [MagicMock(type=discord.AppCommandType.chat_input, options=[], mention="</voice:12>")]
        synced[0].name = synced[0].qualified_name = "voice"
        self.client.tree.sync = AsyncMock(side_effect=[synced, OSError("no network")])
        for _ in range(2):
            with self._loading_tts({"return_value": MagicMock()}):
                await self.ready()
            self.assertEqual(main_discord.discord_answers.linked("Try /voice."), "Try </voice:12>.")

    async def test_off_it_is_never_made(self):
        with self._loading_tts({"return_value": MagicMock()}):
            for _ in range(2):
                await self.ready()
        main_discord.GW2Commands.assert_not_called()
        self.client.add_cog.assert_awaited_once_with(self.cog)

    async def test_a_failure_to_add_it_costs_nothing_else(self):
        async def _add_cog(cog, **kwargs):
            if cog is self.gw2_cog:
                raise discord.ClientException("Cog named 'GW2Commands' already loaded")
            self.cogs["FritzCommands"] = cog

        self.client.add_cog.side_effect = _add_cog
        with patch.object(main_discord.fritz_utils, "GW2_ENABLED", True),                 self._loading_tts({"return_value": MagicMock()}),                 self.assertLogs("main_discord", "ERROR") as logs:
            await self.ready()
        self.assertIn("The /gw2 commands could not be added", logs.output[0])
        self.assertIs(self.client.tree.on_error, main_discord.handle_tree_error)
        self.client.tree.sync.assert_awaited_once()
        main_discord.start_admin_panel.assert_called_once()


class TestABrokenVoiceExtraDoesNotTakeTheBootWithIt(OnReadyCase):
    """TTSEngine logs and re-raises whatever the model load threw (tts.py:50),
    and none of those is an ImportError: a failed download of the ~2GB XTTS
    weights, a CUDA OOM, a corrupt cache, an unsupported device string.

    Before this, `except ImportError` let every one of them escape on_ready,
    which skipped the scheduler, the relay housekeeping, the admin panel, the
    pre-warm, `add_cog` and `tree.sync` - so the bot logged in with no slash
    commands at all and nothing in the log tying that to TTS.
    """

    async def test_the_commands_still_register(self):
        with self._loading_tts({"side_effect": RuntimeError("CUDA out of memory")}):
            with self.assertLogs("speech", level="ERROR"):
                await self.ready()
        self.assert_the_bot_came_up()
        self.assertIsNone(speech.voice(), "his voice is the only thing lost")

    async def test_an_absent_extra_keeps_its_own_wording(self):
        """README.md:157 promises an absent extra reports itself unavailable
        rather than crashing. That path is a warning about installing the
        extra; a present-but-broken one is an error. Keep them distinct."""
        with self._loading_tts({"side_effect": ImportError("No module named 'TTS'")}):
            # Of his voice's log alone: asyncio puts a warning in its own for
            # a step that took over 0.1 s, as one may on a busy machine.
            with self.assertLogs("speech", level="WARNING") as caught:
                await self.ready()
        # The level is the distinction, not the wording: both messages
        # mention the extra, so only "WARNING and nothing worse" says this
        # path is still the ordinary absent-extra one.
        self.assertEqual([r.levelname for r in caught.records], ["WARNING"])
        self.assertIn("the [voice] extra isn't installed", "; ".join(caught.output))
        self.assert_the_bot_came_up()

    async def test_his_status_doesnt_wait_for_it(self):
        kept = []

        def load():
            kept.append(self.status.keep.call_count)
            return MagicMock()
        with self._loading_tts({"side_effect": load}):
            await self.ready()
        self.assertEqual(kept, [1])
        client, warming = self.status.keep.call_args.args
        self.assertIs(client, self.client)
        # The thread prewarm_models gave: none, when there is nothing to warm.
        main_discord.prewarm_models.return_value.loading.return_value = False
        self.assertFalse(warming())
        main_discord.prewarm_models.return_value.loading.return_value = True
        self.assertTrue(warming())
        with patch.object(main_discord, "_warming", None):
            self.assertFalse(warming())
        # Discord forgets it with the connection.
        await self.ready()
        self.assertEqual(self.status.keep.call_count, 2)
        await main_discord.on_resumed()
        self.status.again.assert_called_once_with()

    async def test_it_is_said_to_be_coming_while_he_still_starts(self):
        """Discord may take its time over his commands, which are there from
        the last run: /voice told people to install what they had."""
        answered, said = threading.Event(), []
        self.addCleanup(answered.set)

        async def sync():
            while not xtts.called:
                await asyncio.sleep(0.01)
            said.append(speech.lacking())
            return []

        def load():
            answered.wait(20)
            return MagicMock()
        self.client.tree.sync = AsyncMock(side_effect=sync)
        with self._loading_tts({"side_effect": load}) as xtts:
            await asyncio.wait_for(main_discord.on_ready(), 10)
            answered.set()
            await main_discord._finding_his_voice
        self.assertIn("still being made ready", said[0])

    async def test_it_is_loaded_away_from_the_loop(self):
        """Its import alone takes 17 seconds, and Discord drops a bot whose
        heart stops for ten."""
        engine, where = MagicMock(name="Xtts"), []

        def load():
            where.append(threading.current_thread())
            return engine
        with self._loading_tts({"side_effect": load}), self.assertLogs(level="INFO") as log:
            await self.ready()
        self.assertIsNot(where[0], threading.main_thread())
        self.assertIs(speech.voice(), engine)
        self.assertNotIn("no speech engine", next(line for line in log.output if "Voice channels:" in line))
        self.assert_the_bot_came_up()

    async def test_nothing_waits_for_it(self):
        """XTTS's licence question was waited for by the slash commands and
        the schedules, for good: nobody reads a console full of a log."""
        answered = threading.Event()
        self.addCleanup(answered.set)

        def load():
            answered.wait(20)
            return MagicMock()
        with self._loading_tts({"side_effect": load}) as xtts:
            await asyncio.wait_for(main_discord.on_ready(), 10)
            self.assert_the_bot_came_up()
            finding = main_discord._finding_his_voice
            while not xtts.called:
                await asyncio.sleep(0.01)
            self.assertIn("still being made ready", speech.lacking())
            await main_discord.on_ready()
            self.assertIs(main_discord._finding_his_voice, finding, "one is enough, however often he connects")
            answered.set()
            await finding
        self.assertEqual(xtts.call_count, 1)
        self.assertIsNone(speech.lacking())


class TestWhatNeedsNoDiscord(OnReadyCase):
    """plans/19-one-installer.md, I1: the panel (with it the web chat and the
    desk) and the warm models start before Discord's login."""

    async def test_it_serves_the_panel_and_warms_the_models(self):
        main_discord.start_what_needs_no_discord()
        main_discord.start_admin_panel.assert_called_once_with(schedule_manager=self.scheduler)
        main_discord.prewarm_models.assert_called_once()

    async def test_it_starts_no_schedule(self):
        """A schedule due before the login has no channel to post to: its run
        would be lost, with nothing but a warning in the log."""
        main_discord.start_what_needs_no_discord()
        self.scheduler.start.assert_not_called()

    async def test_the_desks_reminders_start_with_no_login(self):
        """They need no channel, and a login that can't be had is waited for
        for as long as the network is down (plan 22)."""
        main_discord.start_the_desks_reminders()                # nothing built: nothing to start
        main_discord.start_what_needs_no_discord()
        main_discord.start_the_desks_reminders()
        self.scheduler.start.assert_called_once_with(desk_only=True)
        self.assertFalse(main_discord._schedules_started, "on_ready still starts the rest")
        self.scheduler.start.side_effect = RuntimeError("the database is locked")
        with self.assertLogs("main_discord", level="ERROR"):
            main_discord.start_the_desks_reminders()            # and he logs in all the same

    async def test_on_ready_then_starts_the_schedules_the_panel_already_holds(self):
        main_discord.start_what_needs_no_discord()
        with self._loading_tts({"return_value": MagicMock()}):
            for _ in range(3):
                await self.ready()
        main_discord.ScheduleManager.assert_called_once_with(self.client)
        self.scheduler.start.assert_called_once_with()
        main_discord.prewarm_models.assert_called_once()
        self.assertIs(main_discord.FritzCommands.call_args.args[1], self.scheduler)

    async def test_schedules_that_failed_to_start_are_tried_at_the_next_ready(self):
        self.scheduler.start.side_effect = [RuntimeError("the database is locked"), None]
        with self._loading_tts({"return_value": MagicMock()}):
            with self.assertRaises(RuntimeError):
                await self.ready()
            await self.ready()
        self.assertEqual(self.scheduler.start.call_count, 2)


class TestOnReadyIsIdempotent(OnReadyCase):
    """discord.py dispatches `ready` on every READY, not only the first, so a
    gateway reconnect — routine on a home connection — re-ran all of on_ready.

    It built a second ScheduleManager with its own AsyncIOScheduler and
    replayed every persisted row onto it, while the first was never stopped
    (ScheduleManager.stop had no caller anywhere). Every /schedule row then
    fired twice per period, each firing a channel post and a full ask_stuff
    turn, compounding to N+1 after N reconnects and recovering only on a
    process restart.
    """

    async def reconnect(self, times=2):
        for _ in range(times):
            await self.ready()

    async def test_the_replies_he_missed_are_looked_for_after_each_login(self):
        """A PC that slept logs in anew with the same process. One look at a
        time, and nothing waits for it."""
        may_end = asyncio.Event()

        async def look(client):
            await may_end.wait()

        self.caught_up.side_effect = look
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect(times=2)
            await asyncio.sleep(0)
            self.caught_up.assert_called_once_with(self.client)
            may_end.set()
            await main_discord._catching_up
            await self.reconnect(times=1)
            await main_discord._catching_up
        self.assertEqual(self.caught_up.call_count, 2)

    async def test_one_scheduler_however_many_reconnects(self):
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect(times=4)
        self.assertEqual(main_discord.ScheduleManager.call_count, 1)
        self.scheduler.start.assert_called_once()

    async def test_the_surviving_scheduler_is_the_one_everything_else_holds(self):
        """The subtler half of the bug: add_cog raised on the duplicate name,
        which aborted the rest of on_ready and left the live cog holding
        manager #1 while on_message read manager #2 out of the global."""
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect()
        built = main_discord.ScheduleManager.return_value
        self.assertIs(main_discord.schedule_manager, built)
        self.assertIs(main_discord.FritzCommands.call_args.args[1], built)
        for call in main_discord.relay_housekeeping.await_args_list:
            self.assertIs(call.args[0], built)

    async def test_the_cog_is_registered_once(self):
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect()
        self.client.add_cog.assert_awaited_once()
        self.assertEqual(main_discord.FritzCommands.call_count, 1)

    async def test_the_models_are_pre_warmed_once(self):
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect(times=3)
        main_discord.prewarm_models.assert_called_once()

    async def test_it_warms_the_shared_model_set(self):
        """The set main_local warms too (tests/test_main_local.py). One
        definition in prewarm.configured_models, so the two cannot drift."""
        import prewarm
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect()
        how = dict(main_discord.prewarm_models.call_args.kwargs)
        read_prompt = how.pop("read_prompt")
        self.assertEqual(how, prewarm.configured_models())
        # And his prompt, as it is where he is asked in most on any surface.
        with patch.object(mister_fritz, "_asked_in_most", side_effect=LookupError) as where, self.assertRaises(LookupError):
            read_prompt()
        where.assert_called_once_with(("discord", "desk", "web"))
        self.assertIs(read_prompt.args[0], main_discord.schedule_manager)

    async def test_the_admin_panel_is_started_once(self):
        """The call is made every time; the guard that matters is inside
        start_admin_panel, because the port belongs to the process. This
        asserts the call still happens, so the guard is reached."""
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect()
        self.assertEqual(main_discord.start_admin_panel.call_count, 2)

    async def test_housekeeping_still_runs_on_every_reconnect(self):
        """Deliberately not guarded: it closes reservations a previous process
        left open and purges expired rows, and its own docstring says it must
        tolerate re-running."""
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect(times=3)
        self.assertEqual(main_discord.relay_housekeeping.await_count, 3)

    async def test_the_commands_are_still_synced_on_a_reconnect(self):
        """The regression this bug hid: add_cog raised before the sync, so a
        reconnect never reached it. Left unguarded so a failed first sync can
        still be repaired."""
        with self._loading_tts({"return_value": MagicMock()}):
            await self.reconnect(times=3)
        self.assertEqual(self.client.tree.sync.await_count, 3)
        self.assertIs(self.client.tree.on_error, main_discord.handle_tree_error)

    async def test_a_voice_that_wouldnt_load_is_tried_again(self):
        engine = MagicMock(name="Xtts")
        with self._loading_tts({"side_effect": [RuntimeError("model download failed"), engine]}) as xtts:
            with self.assertLogs("speech", level="ERROR"):
                await self.ready()
            self.assertIsNone(speech.voice())
            await self.reconnect(times=3)
        self.assertIs(speech.voice(), engine)
        self.assertEqual(xtts.call_count, 2, "and once it is there, it is kept")


class TestTheAdminPanelBindsItsPortOnce(unittest.TestCase):
    """on_ready calls start_admin_panel on every reconnect, and two uvicorn
    servers cannot share a port: the second bind loses and leaves a dead
    thread, while the app it built holds a different schedule_manager than the
    live one."""

    def setUp(self):
        for name, value in (("_PANEL_THREAD", None),
                            ("ADMIN_PANEL_PASSWORD", "pw"),
                            ("CHAT_PASSWORD", "pw")):
            patcher = patch.object(admin_panel, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _start_twice(self):
        made = []

        class FakeThread:
            def __init__(self, **kwargs):
                made.append(self)
                self.alive = False

            def start(self):
                self.alive = True

            def is_alive(self):
                return self.alive

        with patch.object(admin_panel.threading, "Thread", FakeThread), \
                patch.object(admin_panel, "create_app", MagicMock()), \
                patch.object(admin_panel, "uvicorn", MagicMock()):
            first = admin_panel.start_admin_panel()
            second = admin_panel.start_admin_panel()
        return first, second, made

    def test_only_one_server_thread_is_created(self):
        first, second, made = self._start_twice()
        self.assertEqual(len(made), 1)

    def test_the_second_call_reports_the_port_that_is_serving(self):
        first, second, _made = self._start_twice()
        self.assertEqual(second, first)
        self.assertEqual(second, admin_panel.ADMIN_PANEL_PORT)

    def test_a_dead_thread_does_not_block_a_restart(self):
        """The guard asks whether the server is alive, not whether one was
        ever made, so a crashed panel can still be brought back."""
        _first, _second, made = self._start_twice()
        made[0].alive = False
        with patch.object(admin_panel.threading, "Thread", MagicMock()), \
                patch.object(admin_panel, "create_app", MagicMock()), \
                patch.object(admin_panel, "uvicorn", MagicMock()):
            self.assertEqual(admin_panel.start_admin_panel(),
                             admin_panel.ADMIN_PANEL_PORT)
            self.assertTrue(admin_panel.threading.Thread.called)

    def test_a_disabled_panel_never_marks_itself_started(self):
        with patch.object(admin_panel, "ADMIN_PANEL_PASSWORD", None):
            self.assertIsNone(admin_panel.start_admin_panel())
        self.assertIsNone(admin_panel._PANEL_THREAD)


if __name__ == "__main__":
    unittest.main()


class TestADeletedPlaceholderDoesNotWedgeTheTurn(unittest.IsolatedAsyncioTestCase):
    """_perform_update retried a failing edit with no limit, and never cleared
    pending_text, so the composed output still differed from what was on screen
    and the loop re-rendered it every two seconds. discord.NotFound and
    discord.Forbidden are both HTTPException subclasses, so a permanently-gone
    message was retried for the life of the process - and final_update waits on
    is_updating, which meant the turn never completed either: no reply, and a
    task looping forever.

    Every test here is wrapped in a timeout, because the failure mode under
    test is "this never returns".
    """

    def _handler(self, edit_raises=None):
        message = MagicMock()
        message.edit = AsyncMock(side_effect=edit_raises)
        message.channel = MagicMock()
        message.channel.send = AsyncMock()
        handler = StreamingMessageHandler(message, asyncio.get_event_loop(),
                                          min_update_interval=0.0)
        return handler, message

    @staticmethod
    def _instant_sleep():
        """Drop the two-second backoff but keep yielding to the loop.

        A bare AsyncMock never yields, so an unbounded-retry bug would spin
        without letting asyncio.wait_for's timeout fire: the test would HANG
        rather than fail, which is the one thing a test for "this never
        returns" must not do. (It did, under mutation.)
        """
        real_sleep = asyncio.sleep
        return patch("asyncio.sleep", lambda *_a, **_k: real_sleep(0))

    @staticmethod
    def _http(status: int, cls):
        """A real discord exception: the point is the class hierarchy."""
        response = MagicMock()
        response.status = status
        return cls(response, {"code": 0, "message": "gone"})

    async def test_a_deleted_message_stops_the_loop(self):
        handler, message = self._handler(
            edit_raises=self._http(404, discord.NotFound))
        await asyncio.wait_for(handler.update_text("hello"), timeout=5)
        self.assertFalse(handler.is_updating)
        self.assertTrue(handler.gave_up)
        self.assertEqual(message.edit.await_count, 1,
                         "a permanent failure was retried")

    async def test_a_forbidden_channel_stops_the_loop(self):
        handler, message = self._handler(
            edit_raises=self._http(403, discord.Forbidden))
        await asyncio.wait_for(handler.update_text("hello"), timeout=5)
        self.assertTrue(handler.gave_up)
        self.assertEqual(message.edit.await_count, 1)

    async def test_the_rest_of_the_stream_stops_attempting(self):
        """Without this every remaining token mounts another doomed edit."""
        handler, message = self._handler(
            edit_raises=self._http(404, discord.NotFound))
        await asyncio.wait_for(handler.update_text("one"), timeout=5)
        for token in ("two", "three", "four"):
            await asyncio.wait_for(handler.update_text(token), timeout=5)
        self.assertEqual(message.edit.await_count, 1)

    async def test_a_transient_failure_is_retried_but_bounded(self):
        handler, message = self._handler(
            edit_raises=self._http(500, discord.errors.HTTPException))
        with self._instant_sleep():
            await asyncio.wait_for(handler.update_text("hello"), timeout=5)
        self.assertEqual(message.edit.await_count, handler.MAX_EDIT_ATTEMPTS)
        self.assertFalse(handler.is_updating)
        # Not terminal: a 500 is not evidence the message is gone, so the
        # handler does not latch.
        self.assertFalse(handler.gave_up)

    async def test_final_update_is_not_blocked_by_a_dead_placeholder(self):
        """The wedge that mattered most: final_update spins on is_updating, so
        a stuck _perform_update meant the reply was never delivered at all."""
        handler, message = self._handler(
            edit_raises=self._http(404, discord.NotFound))
        await asyncio.wait_for(handler.update_text("partial"), timeout=5)
        await asyncio.wait_for(handler.final_update("the whole answer"), timeout=5)
        message.channel.send.assert_awaited()
        self.assertIn("the whole answer",
                      message.channel.send.await_args.args[0])

    async def test_the_reply_goes_to_the_channel_when_the_placeholder_is_gone(self):
        handler, message = self._handler(
            edit_raises=self._http(404, discord.NotFound))
        await asyncio.wait_for(handler.final_update("the whole answer"), timeout=5)
        [sent] = message.channel.send.await_args_list
        self.assertEqual(sent.args, ("the whole answer",))

    async def test_a_long_reply_still_sends_every_chunk_without_a_placeholder(self):
        handler, message = self._handler(
            edit_raises=self._http(404, discord.NotFound))
        await asyncio.wait_for(handler.final_update("y" * 2500), timeout=5)
        sent = "".join(call.args[0] for call in message.channel.send.await_args_list)
        self.assertEqual(sent, "y" * 2500)

    async def test_a_working_placeholder_is_still_edited_not_re_sent(self):
        handler, message = self._handler()
        await asyncio.wait_for(handler.final_update("short answer"), timeout=5)
        message.edit.assert_awaited_with(content="short answer", view=None)
        message.channel.send.assert_not_awaited()


class TestAVoiceNoteThatCouldNotBeReadSaysSo(unittest.IsolatedAsyncioTestCase):
    """stt.transcribe returned None both for a failure and for a clip with no
    speech in it, and on_message did `if not message_clean: message_clean =
    voice_text`. For a voice-note-only message that made the prompt None,
    which went to the agent as the thing to answer — so Fritz replied to
    nothing, with no hint that he had not heard anything.
    """

    def _message(self, content="", audio=True):
        ctx = MagicMock()
        ctx.clean_content = content
        # A real string: on_message slices ctx.content to look for the
        # command prefix, and a MagicMock slices into another MagicMock,
        # which then looks like a registered command.
        ctx.content = content
        ctx.author = MagicMock()
        ctx.author.id = 4242
        ctx.author.bot = False
        ctx.author.display_name = "Nick"
        ctx.channel = MagicMock()
        ctx.channel.id = 99
        ctx.channel.send = AsyncMock()
        ctx.channel.typing = MagicMock()
        ctx.guild = None
        ctx.mentions = [MagicMock(id=1)]
        ctx.type, ctx.poll = discord.MessageType.default, None
        attachment = MagicMock(size=9000, duration=5.4)
        attachment.content_type = "audio/ogg"
        attachment.filename = "voice.ogg"
        attachment.id = 7
        attachment.save = AsyncMock()
        ctx.attachments = [attachment] if audio else []
        return ctx

    @staticmethod
    def _client():
        """on_message needs a bot user, whom _message mentions: client.user
        is None outside a live gateway connection."""
        client = MagicMock()
        client.user = MagicMock(id=1)
        return client

    async def _on_message(self, ctx, heard):
        """Drive on_message far enough to see what it says about the clip."""
        with patch.object(main_discord, "client", self._client()), \
                patch.object(main_discord, "speech_to_text", AsyncMock(return_value=heard)), \
                patch.object(main_discord, "ask_stuff", MagicMock(
                    return_value={"text": "an answer", "image_paths": []})) as asked, \
                patch.object(main_discord, "_cleanup_temp_files", MagicMock()), \
                patch.object(main_discord.os, "makedirs", MagicMock()), \
                patch.object(main_discord.workspace_store, "get", MagicMock(return_value=None)), \
                patch.object(main_discord.identity_store, "record", MagicMock()):
            await main_discord.on_message(ctx)
        return asked

    async def test_a_failed_transcription_is_reported(self):
        ctx = self._message()
        asked = await self._on_message(ctx, heard=None)
        said = ctx.channel.send.await_args_list[0].args[0]
        self.assertIn("could not make out", said)
        asked.assert_not_called()

    async def test_a_silent_clip_is_reported_differently(self):
        """The distinction the None-for-both conflation made impossible."""
        ctx = self._message()
        asked = await self._on_message(ctx, heard="")
        said = ctx.channel.send.await_args_list[0].args[0]
        self.assertIn("no speech", said)
        asked.assert_not_called()

    async def test_nothing_unreadable_reaches_the_agent(self):
        for heard in (None, ""):
            with self.subTest(heard=heard):
                ctx = self._message()
                asked = await self._on_message(ctx, heard=heard)
                asked.assert_not_called()

    async def test_the_temporary_audio_is_still_cleaned_up(self):
        """The early return happens before the two existing cleanup calls."""
        ctx = self._message()
        with patch.object(main_discord, "client", self._client()), \
                patch.object(main_discord, "speech_to_text", AsyncMock(return_value=None)), \
                patch.object(main_discord, "_cleanup_temp_files", MagicMock()) as cleanup, \
                patch.object(main_discord.os, "makedirs", MagicMock()), \
                patch.object(main_discord.identity_store, "record", MagicMock()):
            await main_discord.on_message(ctx)
        cleanup.assert_called_once()

    async def test_a_clip_that_was_heard_becomes_the_prompt(self):
        ctx = self._message()
        asked = await self._on_message(ctx, heard="what is the time")
        asked.assert_called_once()
        self.assertEqual(asked.call_args.args[0], "what is the time")
        # The account itself, not who it is linked to: a reminder set on the
        # turn mentions it.
        self.assertEqual(asked.call_args.kwargs["discord_id"], 4242)

    async def test_a_clips_words_are_logged_only_at_debug(self):
        """How much was heard at INFO, as stt logs it: the words are the
        speaker's, and may ask for his mail."""
        ctx = self._message()
        with self.assertLogs("discord_reading", "DEBUG") as logs:
            await self._on_message(ctx, heard="read me the mail from the clinic")
        info = [r.getMessage() for r in logs.records if r.levelname == "INFO" and "Voice text" in r.getMessage()]
        self.assertEqual(info, ["Voice text: 32 characters"])
        self.assertNotIn("clinic", "\n".join(r.getMessage() for r in logs.records if r.levelno > 10))

    async def test_an_unreadable_clip_alongside_text_still_answers_the_text(self):
        """There is still a message to answer, and interrupting it to report
        the attachment would be worse than answering what was legible."""
        ctx = self._message(content="and what about this")
        asked = await self._on_message(ctx, heard=None)
        asked.assert_called_once()
        self.assertEqual(asked.call_args.args[0], "and what about this")


class TestAVoiceNoteIsAnsweredAloudToo(unittest.IsolatedAsyncioTestCase):
    """Plan 23, R38: in writing as ever, and then once more as a voice
    message."""

    def setUp(self):
        self.did = []
        self.speaker = MagicMock()
        self.samples = [0.5] * 480
        self.answer = {"text": "An hour ago, sir.\n\nPlan A", "own_words": "An hour ago, sir.", "image_paths": []}

    def _message(self, server=None, **kw):
        """In a DM, or in a server where his role may send them, or not."""
        ctx = TestAVoiceNoteThatCouldNotBeReadSaysSo()._message(**kw)
        ctx.channel.send.return_value = self.placeholder = MagicMock(
            channel=ctx.channel, edit=AsyncMock(side_effect=lambda content, **_: self.did.append(content)))
        typing = ctx.channel.typing.return_value
        typing.__aenter__.side_effect = lambda *_: self.did.append("typing")
        typing.__aexit__.side_effect = lambda *_: self.did.append("typed")
        if server is not None:
            ctx.guild = MagicMock()
            ctx.channel.permissions_for = MagicMock(return_value=discord.Permissions(send_voice_messages=server))
        return ctx

    async def _on_message(self, ctx, heard="when is dinner", aloud=None, sent=None, opus=True, listen=None):
        client = self.client = TestAVoiceNoteThatCouldNotBeReadSaysSo._client()
        self.aloud = client.get_cog.return_value.aloud = AsyncMock(
            side_effect=aloud or (lambda *_: self.did.append("made") or self.samples))
        with patch.object(main_discord, "client", client), \
                patch.object(main_discord, "speech_to_text", AsyncMock(return_value=heard, side_effect=listen)), \
                patch.object(main_discord, "ask_stuff", MagicMock(return_value=self.answer)) as asked, \
                patch.object(main_discord, "_cleanup_temp_files", lambda *_: self.did.append("tidied")), \
                patch.object(main_discord.os, "makedirs", MagicMock()), \
                patch.object(main_discord.workspace_store, "get", MagicMock(return_value=None)), \
                patch.object(main_discord.identity_store, "record", MagicMock()), \
                patch.object(main_discord.speech, "voice", MagicMock(return_value=self.speaker)), \
                patch.object(main_discord.voice_message, "possible", MagicMock(return_value=opus)), \
                patch.object(main_discord.voice_message, "ogg_opus", MagicMock(return_value=b"OggS")) as self.packed, \
                patch.object(main_discord.voice_message, "send", AsyncMock(
                    side_effect=sent or (lambda *_: self.did.append("sent")))) as self.sent:
            await main_discord.on_message(ctx)
        return asked.call_args.args[1] if asked.called else None

    async def test_in_writing_and_then_aloud(self):
        for server in (None, True):         # a DM; a server
            with self.subTest(server=server):
                self.did.clear()
                ctx = self._message(server=server)
                with patch.object(main_discord.speech, "for_a_channel", MagicMock(side_effect=AssertionError("he is in none"))):
                    source = await self._on_message(ctx)
                # Asked to keep it short, as what is said is.
                self.assertIs(source, main_discord.MessageSource.DISCORD_VOICE_NOTE)
                # The whole answer is there first, and the clip is gone before
                # the slow part, over which he is seen typing again.
                self.assertEqual(self.did, ["typing", "typed", self.answer["text"], "tidied",
                                            "typing", "made", "sent", "typed"])
                # What he said himself, without what was put beneath it.
                self.client.get_cog.assert_called_once_with("FritzCommands")
                self.aloud.assert_awaited_once_with(self.speaker, "An hour ago, sir.")
                self.packed.assert_called_once_with(self.samples)
                self.sent.assert_awaited_once_with(ctx.channel, b"OggS", self.samples, self.placeholder)
                if server:
                    ctx.channel.permissions_for.assert_called_with(ctx.guild.me)

    async def test_it_stands_under_the_answer_wherever_that_went(self):
        """Somebody deleted the placeholder, so the answer is a message of its
        own, and what is said aloud a reply to that one."""
        ctx = self._message(server=True)
        gone = discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Message")
        self.placeholder.edit.side_effect = gone
        own = MagicMock(channel=ctx.channel)
        ctx.channel.send.side_effect = [self.placeholder, own]
        await self._on_message(ctx)
        self.assertEqual(ctx.channel.send.await_args_list[1].args, (self.answer["text"],))
        self.assertIs(self.sent.await_args.args[3], own)

    async def test_and_what_he_says_when_he_has_no_answer(self):
        self.answer = None
        await self._on_message(self._message())
        self.assertIn("nothing whatsoever to say", self.aloud.await_args.args[1])
        self.answer = {"text": "Quite so.", "image_paths": []}      # from a stand-in for the agent
        await self._on_message(self._message())
        self.aloud.assert_awaited_once_with(self.speaker, "Quite so.")

    async def _only_written(self, ctx, source="DISCORD_TEXT", **how):
        self.did.clear()
        self.assertIs(await self._on_message(ctx, **how), main_discord.MessageSource[source])
        self.assertEqual(self.did[-2:], [self.answer["text"], "tidied"])
        self.aloud.assert_not_awaited()
        self.sent.assert_not_awaited()

    async def test_only_a_voice_note_by_itself(self):
        picture = MagicMock(content_type="image/png", filename="cat.png", id=8, size=9000, save=AsyncMock())
        with self.subTest("typed"):
            await self._only_written(self._message(content="when is dinner", audio=False))
        with self.subTest("a clip with typed words"):
            await self._only_written(self._message(content="what is she saying"))
        with self.subTest("a clip and a picture"):
            ctx = self._message()
            ctx.attachments.append(picture)
            await self._only_written(ctx, "DISCORD_TEXT_AND_IMAGE")

    async def test_and_only_where_he_can(self):
        with self.subTest("a server where he may not"):
            await self._only_written(self._message(server=False))
        with self.subTest("a thread whose channel he doesn't know"):
            ctx = self._message(server=True)
            ctx.channel.permissions_for.side_effect = discord.ClientException("Parent channel not found")
            await self._only_written(ctx)
        with self.subTest("the setting is off"), \
                patch.object(main_discord.fritz_utils, "DISCORD_VOICE_REPLIES", False):
            await self._only_written(self._message())
        with self.subTest("there is no Opus"):
            await self._only_written(self._message(), opus=False)
        with self.subTest("he has no voice"):
            self.speaker = None
            await self._only_written(self._message())

    def _in_its_chat(self, stays=True, **kw):
        """A message in the chat of the voice channel he is in."""
        ctx = self._message(server=False, **kw)
        ctx.channel = self.placeholder.channel = MagicMock(spec=discord.VoiceChannel, id=99, guild=ctx.guild, typing=ctx.channel.typing,
                                                           send=ctx.channel.send, permissions_for=ctx.channel.permissions_for)
        self.call = ctx.guild.voice_client = Call(ctx.channel)
        self.call.asked_to_stay = stays
        return ctx

    async def _is_said_there(self, ctx, source, **how):
        self.did.clear()
        with patch.object(main_discord.speech, "for_a_channel", MagicMock(return_value="the sound")) as made:
            self.assertIs(await self._on_message(ctx, **how), main_discord.MessageSource[source])
            made.assert_called_once_with(self.samples)
        self.assertEqual(self.did[-5:], [self.answer["text"], "tidied", "typing", "made", "typed"], "in writing first")
        self.aloud.assert_awaited_once_with(self.speaker, "An hour ago, sir.")
        self.assertEqual((self.call.given, self.call.stays), (["the sound"], 2), "and he stays on for it, from when he is asked")

    async def test_in_the_chat_of_the_voice_channel_he_stays_in(self):
        """Plan 23, R36: whatever is asked there, he says there, whether or
        not he may send voice messages."""
        picture = MagicMock(content_type="image/png", filename="cat.png", id=8, size=9000, save=AsyncMock())
        with patch.object(main_discord.fritz_utils, "DISCORD_VOICE_REPLIES", False):
            await self._is_said_there(self._in_its_chat(content="when is dinner", audio=False), "DISCORD_VOICE_CHAT")
            ctx = self._in_its_chat(content="what is this", audio=False)
            ctx.attachments.append(picture)
            await self._is_said_there(ctx, "DISCORD_VOICE_CHAT")
            await self._is_said_there(self._in_its_chat(), "DISCORD_VOICE_NOTE")
        self.sent.assert_not_awaited()
        # Though he may send them a voice message.
        ctx = self._in_its_chat()
        ctx.channel.permissions_for.return_value = discord.Permissions(send_voice_messages=True)
        await self._is_said_there(ctx, "DISCORD_VOICE_NOTE")
        self.sent.assert_not_awaited()

    async def test_and_in_no_other(self):
        await self._only_written(self._in_its_chat(content="when is dinner", audio=False, stays=False))
        self.assertEqual((self.call.given, self.call.stays), ([], 0))
        # Nor is it kept short where nothing would be heard: without an Opus
        # the library plays nothing, and is none the wiser as he comes in.
        for note in ({}, {"content": "when is dinner", "audio": False}):
            await self._only_written(self._in_its_chat(**note), opus=False)
            self.assertEqual(self.call.given, [])
        self.speaker = None
        await self._only_written(self._in_its_chat(content="when is dinner", audio=False))

    async def test_he_stays_as_he_listens(self):
        """To a long recording, say."""
        def listens(*_):
            self.assertEqual(self.call.stays, 1)
            return "when is dinner"
        ctx = self._in_its_chat()
        with patch.object(main_discord.speech, "for_a_channel", MagicMock()):
            await self._on_message(ctx, listen=listens)
        self.assertEqual(self.call.stays, 2)

    async def test_what_he_cant_say_there_any_more(self):
        """A voice note is answered with a voice message then, and what was
        typed is answered already."""
        def moves(*_):
            self.did.append("made")
            self.call.channel = MagicMock(id=100)
            return self.samples

        def moves_meanwhile(*_):
            self.call.channel = MagicMock(id=100)
            return "the sound"
        for note in (True, False):
            for how, given in (("by then", 0), ("as it is made", 0), ("before he began", 1)):
                with self.subTest(how, note=note):
                    self.did.clear()
                    ctx = self._in_its_chat(**({} if note else {"content": "when is dinner", "audio": False}))
                    ctx.channel.permissions_for.return_value = discord.Permissions(send_voice_messages=True)
                    self.call.begins = False
                    made = moves_meanwhile if how == "as it is made" else (lambda *_: "the sound")
                    with patch.object(main_discord.speech, "for_a_channel", made):
                        await self._on_message(ctx, aloud=moves if how == "by then" else None)
                    self.assertEqual(len(self.call.given), given)
                    self.assertEqual(self.sent.await_count, int(note))
                    if note:
                        self.sent.assert_awaited_once_with(ctx.channel, b"OggS", self.samples, self.placeholder)

    async def test_nor_with_a_voice_message_where_he_may_send_none(self):
        for setting, may in ((False, True), (True, False)):
            with self.subTest(setting=setting, may=may), \
                    patch.object(main_discord.fritz_utils, "DISCORD_VOICE_REPLIES", setting), \
                    patch.object(main_discord.speech, "for_a_channel", MagicMock()):
                ctx = self._in_its_chat()
                ctx.channel.permissions_for.return_value = discord.Permissions(send_voice_messages=may)
                self.call.begins = False
                await self._on_message(ctx)
                self.assertEqual(len(self.call.given), 1)
                self.sent.assert_not_awaited()

    async def test_he_isnt_seen_typing_as_it_waits_its_turn(self):
        ctx = self._in_its_chat()
        ctx.channel.permissions_for.return_value = discord.Permissions(send_voice_messages=True)
        begun = asyncio.get_running_loop().create_future()
        self.call.say = lambda sound: (1, begun)
        with patch.object(main_discord.speech, "for_a_channel", MagicMock()):
            turn = asyncio.create_task(self._on_message(ctx))
            async with asyncio.timeout(5):
                while self.did[-2:] != ["made", "typed"]:
                    await asyncio.sleep(0.005)
            self.assertFalse(turn.done())
            begun.set_result(True)
            await turn
        self.sent.assert_not_awaited()

    async def test_one_he_couldnt_make_out_is_answered_in_writing(self):
        for heard in (None, ""):
            with self.subTest(heard=heard):
                self.assertIsNone(await self._on_message(self._message(), heard=heard), "nothing was asked")
                self.aloud.assert_not_awaited()
                self.sent.assert_not_awaited()

    async def test_whatever_goes_wrong_with_it_the_answer_stands(self):
        fails = ConnectionResetError("gone")
        # What aloud() raises it has counted itself (the cog's own test).
        for how, says, count in (({"aloud": fails}, "wasn't said aloud", 0), ({"sent": fails}, "wasn't said aloud", 1),
                                 ({"aloud": lambda *_: None}, "no word in the answer", 0)):
            with self.subTest(says=says, how=list(how)):
                self.did.clear()
                with self.assertLogs(main_discord.logger, "INFO") as logs, \
                        patch.object(main_discord.METRICS, "record_error") as counted:
                    await self._on_message(self._message(), **how)
                self.assertEqual([c.args for c in counted.call_args_list], [("voice_reply", fails)] * count)
                self.assertEqual([d for d in self.did[2:] if d != "made"],
                                 [self.answer["text"], "tidied", "typing", "typed"])
                self.assertIn(says, "\n".join(logs.output))


class TestAGuildMessageHoldingAKey(unittest.IsolatedAsyncioTestCase):
    """plans/15-guild-wars-2.md G1. A key in a guild channel is in front of
    everyone until the message goes: Fritz deletes it when he may and it holds
    the key whole, says whether he did, and never runs the turn."""

    KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"

    def _message(self, content, *, guild=True, may_delete=True, delete_fails=None):
        ctx = MagicMock()
        ctx.content = ctx.clean_content = content
        ctx.type = discord.MessageType.default
        ctx.author = MagicMock()
        ctx.author.id = 4242
        ctx.author.display_name = "Nick"
        ctx.channel = MagicMock()
        ctx.channel.send = AsyncMock()
        ctx.channel.permissions_for = MagicMock(
            return_value=MagicMock(manage_messages=may_delete))
        ctx.guild = MagicMock() if guild else None
        ctx.mentions = [MagicMock(id=1)]
        ctx.delete = AsyncMock(side_effect=delete_fails)
        ctx.attachments = []
        return ctx

    async def _on_message(self, ctx):
        client = TestAVoiceNoteThatCouldNotBeReadSaysSo._client()
        with patch.object(main_discord, "client", client), \
                patch.object(main_discord, "run_blocking", AsyncMock()) as ran, \
                patch.object(main_discord.identity_store, "record", MagicMock()):
            await main_discord.on_message(ctx)
        ran.assert_not_awaited()            # no turn, no attachment, nothing
        ctx.channel.send.assert_awaited_once()
        return ctx.channel.send.await_args.args[0]

    async def test_deleted_when_he_may(self):
        ctx = self._message(f"<@1> my key is {self.KEY}")
        said = await self._on_message(ctx)
        ctx.delete.assert_awaited_once()
        self.assertEqual(said, f"{main_discord.PASTED_KEY_REPLY} {main_discord.KEY_MESSAGE_DELETED}")

    async def test_with_gw2_on_it_points_at_gw2_register_last(self):
        """G4. After what happened to the message, which matters more."""
        with patch.object(main_discord.fritz_utils, "GW2_ENABLED", True):
            said = await self._on_message(self._message(f"<@1> my key is {self.KEY}"))
        self.assertEqual(said, f"{main_discord.PASTED_KEY_REPLY} {main_discord.KEY_MESSAGE_DELETED} "
                               f"{main_discord.fritz_utils.GW2_REGISTER_POINTER}")

    async def test_kept_without_manage_messages_and_he_says_so(self):
        ctx = self._message(f"<@1> {self.KEY}", may_delete=False)
        said = await self._on_message(ctx)
        ctx.delete.assert_not_awaited()
        self.assertEqual(said, f"{main_discord.PASTED_KEY_REPLY} {main_discord.KEY_MESSAGE_KEPT}")

    async def test_a_failed_delete_says_so_and_logs_no_key(self):
        failure = discord.Forbidden(MagicMock(status=403, reason="Forbidden"), {"code": 50013, "message": self.KEY})
        ctx = self._message(f"<@1> {self.KEY}", delete_fails=failure)
        with self.assertLogs("main_discord", "WARNING") as logs:
            said = await self._on_message(ctx)
        self.assertTrue(said.endswith(main_discord.KEY_MESSAGE_KEPT))
        self.assertNotIn(self.KEY, " ".join(logs.output))
        # Its type alone, not a mask's leftovers: Discord's text is not ours.
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["Could not delete a message holding a GW2 key: Forbidden"])

    async def test_a_message_gone_already_is_said_so(self):
        gone = discord.NotFound(MagicMock(status=404, reason="Not Found"), {"code": 10008, "message": "Unknown"})
        said = await self._on_message(self._message(f"<@1> {self.KEY}", delete_fails=gone))
        self.assertEqual(said, f"{main_discord.PASTED_KEY_REPLY} {main_discord.KEY_MESSAGE_GONE}")

    async def test_the_network_failing_still_answers(self):
        for failure in (OSError("connection reset"), asyncio.TimeoutError()):
            with self.subTest(failure=type(failure).__name__):
                with self.assertLogs("main_discord", "WARNING") as logs:
                    said = await self._on_message(self._message(f"<@1> {self.KEY}", delete_fails=failure))
                self.assertTrue(said.endswith(main_discord.KEY_MESSAGE_KEPT))
                self.assertEqual([r.getMessage() for r in logs.records],
                                 [f"Could not delete a message holding a GW2 key: {type(failure).__name__}"])

    def test_no_help_command_to_say_a_key_back(self):
        self.assertIsNone(main_discord.client.help_command)
        self.assertIsNone(main_discord.client.get_command("help"))

    async def test_a_spaced_key_is_refused_but_not_deleted(self):
        ctx = self._message(f"<@1> {self.KEY.replace('-', ' - ')}")
        said = await self._on_message(ctx)
        ctx.delete.assert_not_awaited()
        self.assertTrue(said.endswith(main_discord.KEY_MESSAGE_KEPT))

    async def test_in_a_dm_only_the_refusal(self):
        ctx = self._message(self.KEY, guild=False)
        ctx.channel = MagicMock(spec=discord.DMChannel)
        ctx.channel.send = AsyncMock()
        with patch.object(main_discord.relay_router, "try_route_reply", AsyncMock(return_value=False)):
            said = await self._on_message(ctx)
        ctx.delete.assert_not_awaited()
        self.assertEqual(said, main_discord.PASTED_KEY_REPLY)
