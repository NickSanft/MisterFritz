"""
Tests for the conversation tools defined in mister_fritz.py.

The module has unavoidable side-effects at import time (creates SQLite DB,
chroma directory, and attempts to write a Mermaid PNG). The PNG write is
wrapped in a try/except in the source, so it won't fail. The DB and chroma
directory creation are lightweight and acceptable in a test environment.
"""
import json
import logging
import pathlib
import re
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch


# image_generator / document_engine (and ddgs) are stubbed in
# tests/conftest.py before any test module is collected, so unit tests do not
# require a live Ollama instance or the heavy optional stacks.
# (chroma_store, langchain_ollama, and langchain.agents are real packages in
# the venv; they don't connect to Ollama at import / __init__ time.)
import agent_tools  # noqa: E402
from agent_tools import (  # noqa: E402  (import after sys.modules setup)
    get_current_time_internal,
    scrape_web,
    search_web,
    roll_dice,
)
from mister_fritz import format_prompt, get_source_info  # noqa: E402
from fritz_utils import MessageSource  # noqa: E402


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGetCurrentTime(unittest.TestCase):
    def test_returns_rfc3339_string(self):
        result = get_current_time_internal()
        # RFC3339: YYYY-MM-DDTHH:MM:SS…±HH:MM or Z
        self.assertRegex(result, r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")

    def test_contains_timezone_offset(self):
        result = get_current_time_internal()
        # Central time offset present (+ or -)
        self.assertTrue("+" in result or "-" in result)

    def test_returns_string(self):
        self.assertIsInstance(get_current_time_internal(), str)

    def _asked(self, **given):
        """What the tool says at half past eleven at night, in Tennessee, on
        New Year's Eve, by a brain kept in Tokyo."""
        import datetime as dt

        import agent_tools

        class _Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return dt.datetime(2027, 1, 1, 5, 30, tzinfo=dt.timezone.utc).astimezone(tz)

        with unittest.mock.patch.object(agent_tools, "datetime", _Clock), \
                unittest.mock.patch.object(agent_tools.fritz_utils, "SCHEDULE_TIMEZONE", "Asia/Tokyo"):
            return agent_tools.get_current_time.invoke(given)

    def test_it_is_his_own_zones_time_and_says_the_day(self):
        self.assertEqual(self._asked(), "2027-01-01T14:30:00+09:00 (Friday, Asia/Tokyo)")

    def test_elsewhere_is_told_when_asked_for(self):
        self.assertEqual(self._asked(timezone_name="America/Chicago"),
                         "2026-12-31T23:30:00-06:00 (Thursday, America/Chicago)")
        self.assertIn("05:30:00+00:00", self._asked(timezone_name="europe/london"), "however it is spelled")

    def test_a_zone_nobody_knows_is_his_own_and_says_so(self):
        for unknown in ("Tennessee", "America", "../secrets", "CST6"):
            with self.subTest(unknown):
                self.assertEqual(self._asked(timezone_name=unknown), "2027-01-01T14:30:00+09:00 (Friday, Asia/Tokyo)")

    def test_the_tool_names_the_zone(self):
        import agent_tools
        self.assertIn(f"Left out, it is the time in {agent_tools.fritz_utils.SCHEDULE_TIMEZONE}.",
                      agent_tools.get_current_time.description)


class TestFormatPromptAndSource(unittest.TestCase):
    def test_format_prompt_contains_question(self):
        result = format_prompt("What is 2+2?", MessageSource.DISCORD_TEXT, "user1")
        self.assertIn("What is 2+2?", result)

    def test_format_prompt_contains_source_info(self):
        result = format_prompt("hello", MessageSource.DISCORD_TEXT, "user1")
        self.assertIn("user1", result)

    def test_get_source_info_discord_text(self):
        result = get_source_info(MessageSource.DISCORD_TEXT, "alice")
        self.assertIn("alice", result)
        self.assertIn("Discord", result)

    def test_get_source_info_discord_voice(self):
        for source in (MessageSource.DISCORD_VOICE, MessageSource.DISCORD_VOICE_NOTE):
            result = get_source_info(source, "bob")
            self.assertIn("speaking from Discord", result)
            self.assertIn("30 words", result)
        # What is typed in a voice channel's chat isn't spoken: the answer is.
        result = get_source_info(MessageSource.DISCORD_VOICE_CHAT, "bob", "discord-1")
        self.assertIn("texting from Discord (name: bob, User ID: discord-1)", result)
        self.assertIn("said aloud there too. Please answer in 30 words", result)

    def test_get_source_info_discord_image(self):
        result = get_source_info(MessageSource.DISCORD_TEXT_AND_IMAGE, "charlie")
        self.assertIn("image", result.lower())

    def test_get_source_info_local(self):
        result = get_source_info(MessageSource.LOCAL, "dave")
        self.assertIn("CLI", result)

    def test_get_source_info_desktop_text(self):
        result = get_source_info(MessageSource.DESKTOP_TEXT, "erin", "desktop-erin-pc")
        self.assertIn("at their desk", result)
        self.assertIn("name: erin", result)
        self.assertIn("User ID: desktop-erin-pc", result)
        # A reply typed at the desk appears in a bubble, not over a speaker:
        # it isn't framed as a spoken one is...
        self.assertNotIn("speaking", result)
        self.assertNotIn("30 words or less", result)
        # ... but a bubble of a few lines, which drops the oldest past that:
        # so it is asked for the answer first, short, with no standing offer
        # of more (plan 22, R2).
        from mister_fritz import DESK_BUBBLE
        self.assertIn(DESK_BUBBLE, result)
        self.assertIn("answer in your first sentence", DESK_BUBBLE)
        self.assertIn("under 30 words", DESK_BUBBLE)
        self.assertIn("otherwise add nothing", DESK_BUBBLE)

    def test_only_a_typed_desk_turn_is_told_of_the_bubble(self):
        """Only a typed desk turn's framing speaks of the bubble: a spoken one
        has its own 30 words, and no other source's turn is framed for it."""
        from mister_fritz import DESK_BUBBLE
        for source in MessageSource:
            with self.subTest(source=source.name):
                line = get_source_info(source, "x", "desktop-x")
                self.assertEqual(DESK_BUBBLE in line, source is MessageSource.DESKTOP_TEXT, line)

    def test_get_source_info_desktop_voice(self):
        result = get_source_info(MessageSource.DESKTOP_VOICE, "erin", "desktop-erin-pc")
        self.assertIn("at their desk", result)
        self.assertIn("speaking", result)
        self.assertIn("30 words", result)

    def test_only_local_is_described_as_the_cli(self):
        """get_source_info falls through to "via CLI", so a member nobody wrote
        a branch for is told to the model as a terminal session, silently."""
        for source in MessageSource:
            if source is not MessageSource.LOCAL:
                with self.subTest(source=source.name):
                    self.assertNotIn("CLI", get_source_info(source, "x"))

    def test_every_voice_source_asks_for_a_short_answer(self):
        """A spoken reply is synthesised sentence by sentence, so its length is
        how long the person waits."""
        for source in MessageSource:
            if source.name.endswith("_VOICE"):
                with self.subTest(source=source.name):
                    self.assertIn("30 words", get_source_info(source, "x"))


class TestScrapeWebTool(unittest.TestCase):
    """What web_page fetches and reads is in test_web_page."""

    def _page(self, html: str):
        return patch.object(agent_tools.web_page, "fetch", return_value=("text/html", html))

    def test_extracts_visible_text(self):
        html = "<html><body><p>Hello world</p></body></html>"
        with self._page(html):
            result = scrape_web.invoke({"url": "http://example.com"})
        self.assertIn("Hello world", result)

    def test_strips_script_tags(self):
        html = "<html><body><script>alert('xss')</script><p>Clean</p></body></html>"
        with self._page(html):
            result = scrape_web.invoke({"url": "http://example.com"})
        self.assertNotIn("alert", result)
        self.assertIn("Clean", result)

    def test_returns_error_string_on_exception(self):
        with patch.object(agent_tools.web_page, "fetch", side_effect=ConnectionError("failed")):
            result = scrape_web.invoke({"url": "http://bad-host.invalid"})
        self.assertIn("Error", result)

    def test_nothing_on_this_pc_is_read_for_anybody(self):
        for url in ("http://127.0.0.1:11434/api/tags", "http://localhost:8001/", "http://192.168.1.1/", "http://[::1]/"):
            with self.subTest(url=url), patch("socket.create_connection", side_effect=AssertionError("connected")):
                self.assertEqual(scrape_web.invoke({"url": url}), f"FAILED: {agent_tools.web_page.NOT_PUBLIC}")

    def test_what_he_wont_read_he_says_on_a_turn_with_a_strangers_words_too(self):
        """An error there is its kind alone, as a library's words may hold the
        address. These are his own."""
        config = {"metadata": {"turn_flags": types.SimpleNamespace(quoted="somebody's words")}}
        self.assertEqual(scrape_web.invoke({"url": "http://127.0.0.1/secret"}, config=config),
                         f"FAILED: {agent_tools.web_page.NOT_PUBLIC}")
        with patch.object(agent_tools.web_page, "fetch", side_effect=OSError("http://x.example/?q=secret")):
            self.assertEqual(scrape_web.invoke({"url": "http://x.example/?q=secret"}, config=config), "Error: OSError")

    def test_output_is_capped(self):
        # Uncapped, one long article lands whole in the executor's input and can
        # evict the conversation window from num_ctx. browser_tools.py had this
        # cap and the live scraper did not; the module is gone, the cap is not.
        html = "<html><body><p>" + ("word " * 20000) + "</p></body></html>"
        with self._page(html):
            result = scrape_web.invoke({"url": "http://example.com"})
        self.assertLessEqual(len(result), agent_tools.SCRAPE_MAX_CHARS)

    def test_short_pages_are_not_truncated(self):
        html = "<html><body><p>Short and sweet</p></body></html>"
        with self._page(html):
            result = scrape_web.invoke({"url": "http://example.com"})
        self.assertEqual(result, "Short and sweet")


class TestSearchWebTool(unittest.TestCase):
    def test_returns_list_of_results(self):
        fake_results = [{"title": "Test", "body": "Test body", "href": "http://test.com"}]
        with patch("agent_tools.DDGS") as mock_ddgs:
            mock_ddgs.return_value.text.return_value = fake_results
            result = search_web.invoke({"text_to_search": "python testing"})
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_returns_empty_list_on_no_results(self):
        with patch("agent_tools.DDGS") as mock_ddgs:
            mock_ddgs.return_value.text.return_value = []
            result = search_web.invoke({"text_to_search": "xyzzy_no_results"})
        self.assertEqual(result, [])


class TestRollDiceTool(unittest.TestCase):
    def _invoke(self, num_dice: int, num_sides: int):
        config = {"configurable": {}, "metadata": {"user_id": "testplayer"}}
        return roll_dice.invoke({"num_dice": num_dice, "num_sides": num_sides}, config=config)

    def test_result_is_string(self):
        self.assertIsInstance(self._invoke(1, 6), str)

    def test_contains_user_id(self):
        result = self._invoke(1, 6)
        self.assertIn("testplayer", result)

    def test_single_die_value_in_valid_range(self):
        result = self._invoke(1, 6)
        # Extract numbers from the list in the string e.g. "[4]"
        numbers = re.findall(r"\d+", result.split("[")[-1].replace("]", ""))
        for n in numbers:
            self.assertGreaterEqual(int(n), 1)
            self.assertLessEqual(int(n), 6)

    def test_no_more_than_anybody_rolls(self):
        """A million filled the context of whoever asked, and held up the rest."""
        self.assertEqual(len(re.findall(r"\d+", self._invoke(100, 1_000_000).split("[")[-1])), 100)
        for dice, sides in ((101, 6), (10**12, 6), (1, 1_000_001), (1, 10**30)):
            with self.subTest(dice=dice), patch.object(agent_tools.random, "randint") as rolled, \
                    self.assertRaisesRegex(ValueError, "at most 100 dice at once, of at most 1,000,000 sides"):
                self._invoke(dice, sides)
            rolled.assert_not_called()

    def test_multiple_dice_produces_multiple_values(self):
        result = self._invoke(3, 6)
        # The list portion should contain 3 numbers
        list_match = re.search(r"\[([^\]]+)\]", result)
        self.assertIsNotNone(list_match)
        values = [v.strip() for v in list_match.group(1).split(",")]
        self.assertEqual(len(values), 3)

    def test_zero_dice_raises(self):
        with self.assertRaises(Exception):
            self._invoke(0, 6)

    def test_zero_sides_raises(self):
        with self.assertRaises(Exception):
            self._invoke(2, 0)


class TestMemoryExtractionSkipGuard(unittest.TestCase):
    """Phase 10: trivial turns ("hi", "lol") shouldn't trigger an LLM call."""

    def test_short_user_message_skips_extraction(self):
        with patch("agent_tools._ollama_client") as mock_client:
            agent_tools._extract_and_store_memories(
                user_id="alice",
                user_message="hi",
                assistant_response="Hello there, how can I help you today?",
            )
        mock_client.Client.return_value.chat.assert_not_called()

    def test_short_reply_skips_extraction(self):
        with patch("agent_tools._ollama_client") as mock_client:
            agent_tools._extract_and_store_memories(
                user_id="alice",
                user_message="What is the meaning of life, the universe, and everything?",
                assistant_response="42.",
            )
        mock_client.Client.return_value.chat.assert_not_called()

    def test_substantial_turn_still_calls_llm(self):
        with patch("agent_tools._ollama_client") as mock_client:
            mock_resp = MagicMock()
            # The structured-output payload, not the pre-change "[]". With a
            # bare list here json.loads(...).get("facts") raises AttributeError,
            # the bare `except Exception` in _extract_and_store_memories
            # swallows it, and this test passes while proving only that chat()
            # was reached — never that the reply is parsed.
            mock_resp.message.content = '{"facts": []}'
            mock_client.Client.return_value.chat.return_value = mock_resp
            agent_tools._extract_and_store_memories(
                user_id="alice",
                user_message="I work as a backend engineer at a fintech startup in Berlin.",
                assistant_response=(
                    "Excellent. I shall make a note of your profession and location. "
                    "Berlin is a fine city for the trade."
                ),
            )
        mock_client.Client.return_value.chat.assert_called_once()
        # Native structured output, not a "respond ONLY with JSON" instruction.
        self.assertEqual(mock_client.Client.return_value.chat.call_args.kwargs["format"],
                         agent_tools._EXTRACTION_SCHEMA)


class TestMemorySearch(unittest.TestCase):
    """What a search gives him, of what the store found, nearest first."""

    def _search(self, *found, nearest=None):
        store = MagicMock()
        store.search.return_value = [(str(n), {"namespace": "discord-1", "original_key": str(n), **kept}) for n, kept in enumerate(found)]
        with patch.object(agent_tools, "_get_chroma_store", return_value=store):
            said = agent_tools.search_memories_internal({"metadata": {"user_id": "discord-1"}}, "tea", nearest=nearest)
        self.asked = store.search.call_args.kwargs["limit"]
        return json.loads(said)

    def test_two_that_begin_alike_are_both_told(self):
        """A memory's name is its first words: the farther of two took the
        nearer one's place, and nobody was told of either."""
        alike = "auto_they_are_allergic_to"
        found = self._search({alike: "They are allergic to nuts."}, {"tea": "Black."}, {alike: "They are allergic to cats."},
                             {alike: "They are allergic to dust."})
        self.assertEqual(list(found.values()), ["They are allergic to nuts.", "Black.", "They are allergic to cats.",
                                                "They are allergic to dust."])
        self.assertEqual(list(found), [alike, "tea", f"{alike}_2", f"{alike}_3"])

    def test_what_is_there_many_times_takes_one_place(self):
        """Kept so before the same words were kept once."""
        tea = [{f"auto_{n}": said} for n, said in enumerate(["They like tea."] * 12 + ["they like  tea", "They like TEA"])]
        others = [{f"m{n}": f"Thing {n}."} for n in range(9)]
        found = self._search(*tea, *others, nearest=8)
        self.assertEqual(list(found.values()), ["They like tea.", *(f"Thing {n}." for n in range(7))])
        self.assertGreaterEqual(self.asked, 24)
        self.assertEqual(len(self._search(*tea, *others)), 10, "his own search has them all")
        self.assertEqual(self.asked, 30)

    def test_nothing_of_how_it_is_kept(self):
        """Nor of a profile two were made one in: he was told whose, as a memory."""
        import merge_identity
        profile = {"profile_data": '{"interests": ["tea"]}', merge_identity.MERGED_FROM: "discord-9:0a1b2c3d4e5f6071"}
        self.assertEqual(self._search(profile, {"tea": "Black."}), {"profile_data": profile["profile_data"], "tea": "Black."})
        self.assertEqual(self._search(profile, {"tea": "Black."}, nearest=8), {"tea": "Black."})


class TestSavingAMemory(unittest.TestCase):

    def test_the_turn_is_marked_once_something_is_kept(self):
        """What is learnt of a turn after it (ask_stuff) would be the same."""
        flags = types.SimpleNamespace(remembered=False)
        config = {"metadata": {"user_id": "discord-1", "turn_flags": flags}}
        with patch.object(agent_tools, "add_memory", side_effect=agent_tools.storage.Forgotten("since")):
            self.assertEqual(agent_tools.save_memory.invoke({"fact": "They like tea."}, config=config), agent_tools.FORGOTTEN_NO_MEMORY)
        self.assertFalse(flags.remembered)
        with patch.object(agent_tools, "add_memory", return_value="Added"):
            self.assertEqual(agent_tools.save_memory.invoke({"fact": "They like tea."}, config=config), "Added")
            self.assertTrue(flags.remembered)
            self.assertEqual(agent_tools.save_memory.invoke({"fact": "They like tea."}, config={"metadata": {"user_id": "x"}}), "Added")


class TestMemoryExtractionStructuredOutput(unittest.TestCase):
    """What the extractor does with a well-formed reply. None of this was
    covered — the one test that reached the parse path fed it a payload that
    made the parse throw."""

    _LONG_USER = "I work as a backend engineer at a fintech startup in Berlin."
    _LONG_REPLY = ("Excellent. I shall make a note of your profession and "
                   "location. Berlin is a fine city for the trade.")

    def _run(self, facts):
        with patch("agent_tools._ollama_client") as mock_client, \
             patch.object(agent_tools, "add_memory") as add_memory:
            mock_resp = MagicMock()
            mock_resp.message.content = json.dumps({"facts": facts})
            mock_client.Client.return_value.chat.return_value = mock_resp
            agent_tools._extract_and_store_memories(
                user_id="alice",
                user_message=self._LONG_USER,
                assistant_response=self._LONG_REPLY,
            )
        return add_memory

    def test_each_fact_becomes_a_memory(self):
        add_memory = self._run(["Works as a backend engineer",
                                "Lives in Berlin"])
        self.assertEqual(add_memory.call_count, 2)
        stored = [c.args[2] for c in add_memory.call_args_list]
        self.assertIn("Lives in Berlin", stored)

    def test_facts_are_capped_at_five_per_turn(self):
        add_memory = self._run([f"Fact number {i} about the user" for i in range(8)])
        self.assertEqual(add_memory.call_count, 5)

    def test_trivially_short_facts_are_dropped(self):
        add_memory = self._run(["Berlin", "  ", "Works as a backend engineer"])
        self.assertEqual(add_memory.call_count, 1)

    def test_malformed_reply_is_swallowed_without_storing(self):
        add_memory = self._run_raw("not json at all")
        self.assertEqual(add_memory.call_count, 0)

    def _run_raw(self, content):
        with patch("agent_tools._ollama_client") as mock_client, \
             patch.object(agent_tools, "add_memory") as add_memory:
            mock_resp = MagicMock()
            mock_resp.message.content = content
            mock_client.Client.return_value.chat.return_value = mock_resp
            agent_tools._extract_and_store_memories(
                user_id="alice",
                user_message=self._LONG_USER,
                assistant_response=self._LONG_REPLY,
            )
        return add_memory


class TestWhatAProfileKeepsOfAList(unittest.TestCase):
    def test_the_order_it_was_last_learned_in(self):
        """Only the newest of a long list go with a message (plan 26, E2)."""
        kept = {}
        store = MagicMock()
        store.put.side_effect = lambda _space, _key, value: kept.update(json.loads(value["profile_data"]))
        with patch.object(agent_tools, "_get_chroma_store", return_value=store), \
                patch.object(agent_tools, "get_user_profile", side_effect=lambda _: dict(kept)):
            for learned in (["tea", "clocks", "", "gulls"], ["maps", "tea"], []):
                agent_tools.update_user_profile("discord-1", {"interests": learned})
        self.assertEqual(kept["interests"], ["clocks", "gulls", "maps", "tea"])


class TestProfileUpdateIsSerialised(unittest.TestCase):
    """update_user_profile is a read-modify-write against a shared store, and
    summarisation now runs on a daemon thread. Without a lock two overlapping
    calls each read the same interaction_count and both write count+1, losing
    an increment — silently, so relationship_level just stops progressing.

    The fake store below widens the window between read and write so the race
    is deterministic rather than a coin flip: without _PROFILE_LOCK this test
    fails every run, not one in fifty.
    """

    def test_concurrent_updates_do_not_lose_increments(self):
        import threading
        import time

        state = {"profile_data": json.dumps({"interaction_count": 0})}

        class _SlowStore:
            def mget(self, _keys):
                return [dict(state)]

            def get(self, _key):
                return dict(state)

            def put(self, _ns, _key, value):
                # Simulate a slow write; the unlocked version interleaves here.
                time.sleep(0.02)
                state.update(value)

        store = _SlowStore()
        with patch.object(agent_tools, "_get_chroma_store", return_value=store), \
             patch.object(agent_tools, "get_user_profile",
                          side_effect=lambda uid: json.loads(state["profile_data"])):
            threads = [threading.Thread(target=agent_tools.update_user_profile,
                                        args=("discord-1", {}))
                       for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        final = json.loads(state["profile_data"])["interaction_count"]
        self.assertEqual(final, 6,
                         f"lost {6 - final} increment(s) — update_user_profile "
                         "is not serialised")


class TestTheOneShotReminderBelongsToWhoeverAskedForIt(unittest.TestCase):
    """`schedule_message` books a job as its caller, and
    `ask_stuff` uses the id it carries verbatim as the Chroma memory namespace
    and as the LangGraph thread id (mister_fritz.py:850-851).

    It used to pass the literal string "scheduled". That put every user's
    reminders in one namespace and one shared thread - so one person's
    reminder was recalled into another person's turn - addressed Fritz to a
    person named "scheduled", and left the lot outside /forget and /export,
    which both resolve the caller's real id. The tool is not admin-gated:
    anyone saying "remind me in ten minutes" reaches it.
    """

    CALLER = "discord-123456789"

    def _tool(self, user_id=CALLER):
        self.manager = MagicMock()
        self.manager.schedule_once.return_value = "ab12cd34"
        return agent_tools.make_schedule_message_tool(user_id, 4242, self.manager)

    def test_the_caller_is_who_the_job_runs_as(self):
        reply = self._tool().invoke({"delay_minutes": 10, "message": "stand up"})
        due = datetime.now(timezone.utc) + timedelta(minutes=10)
        (where, who, at, words), kwargs = self.manager.schedule_once.call_args
        self.assertEqual((where, who, words, kwargs), (4242, self.CALLER, "stand up", {"mention": None}))
        self.assertTrue(timedelta(0) <= due - at < timedelta(seconds=20), at)
        self.assertIn("ab12cd34", reply)

    def test_at_a_clock_time_as_they_said_it(self):
        """With minutes alone the model did the sum, and "tomorrow at 9" came
        hours early while he said nine."""
        with patch.object(agent_tools.fritz_utils, "SCHEDULE_TIMEZONE", "Europe/Paris"):
            tool = self._tool()
            nine = datetime(2035, 12, 24, 8, 0, tzinfo=timezone.utc)
            # Some models give both, the one they don't mean as 0.
            for minutes in (None, 0):
                reply = tool.invoke({"at": "2035-12-24 9:00 AM", "delay_minutes": minutes, "message": "tea"})
                self.assertEqual(self.manager.schedule_once.call_args.args[2], nine)
                self.assertIn(f"for <t:{int(nine.timestamp())}:F>", reply)
            # By another place's clock, worked out here too: he left it out.
            tool.invoke({"at": "2035-12-24 9:00 AM", "timezone_name": "asia/tokyo", "message": "tea"})
            self.assertEqual(self.manager.schedule_once.call_args.args[2], datetime(2035, 12, 24, 0, 0, tzinfo=timezone.utc))
            self.manager.schedule_once.reset_mock()
            self.assertIn("I don't know the time zone 'Middle-earth'",
                          tool.invoke({"at": "2035-12-24 9:00 AM", "timezone_name": "Middle-earth", "message": "tea"}))
            self.manager.schedule_once.assert_not_called()
        said = " ".join(tool.description.split())
        self.assertIn("never work out the one from the other", said)
        self.assertIn("by the name they gave it", said, "told the date, he worked out Friday's and was a day out")
        self.assertIn("never work it out yourself", said)
        self.assertIn("is read in Europe/Paris", said)

    def test_with_nothing_to_say_there_is_none(self):
        """It would come as a bare mention, or not at all."""
        for nothing in ("", " \n"):
            self.assertIn("nothing in it to say", self._tool().invoke({"delay_minutes": 10, "message": nothing}))
            self.manager.schedule_once.assert_not_called()

    def test_he_is_told_that_it_comes_once_and_what_repeats(self):
        """"Every Monday" got one, and he said it was seen to (plan 27)."""
        said = " ".join(self._tool().description.split())
        for told in ("It comes once.", "they have the command /schedule add", "never say that you have set one",
                     'Never say you will remind them unless it has answered "Scheduled".'):
            self.assertIn(told, said)

    def test_he_is_told_that_his_words_are_posted_as_they_are(self):
        self.assertIn("nothing is looked up or worked out then", self._tool().description)

    def test_it_mentions_the_account_that_asked_on_this_turn(self):
        """Not the one it was made for: the tool is kept, and serves every
        account linked to the caller (plan 23, R4)."""
        tool = self._tool()
        for asker in (111, 222):
            tool.invoke({"delay_minutes": 10, "message": "stand up"}, config={"metadata": {"discord_id": asker}})
            self.assertEqual(self.manager.schedule_once.call_args.kwargs, {"mention": asker})

    def test_it_gives_the_time_for_discord_to_show(self):
        """Plan 23, R10: worked out here, and shown where each reader is."""
        due = datetime.now(timezone.utc) + timedelta(minutes=90)
        tool = self._tool()
        reply = tool.invoke({"delay_minutes": 90, "message": "stand up"})
        read = re.fullmatch(r"Scheduled \(ID: ab12cd34\) for <t:(\d+):F> \(<t:(\d+):R>\)\.", reply)
        self.assertIsNotNone(read, reply)
        self.assertEqual(read.group(1), read.group(2))
        self.assertAlmostEqual(int(read.group(1)), due.timestamp(), delta=20)
        self.assertIn("copied exactly", " ".join(tool.description.split()))
        # And not of what the turn hands it.
        self.assertEqual(set(tool.args), {"message", "delay_minutes", "at", "timezone_name"})

    def test_no_placeholder_identity_survives(self):
        """The specific regression: the value must be the caller's, and must
        not be the old literal under any circumstances."""
        self._tool().invoke({"delay_minutes": 1, "message": "x"})
        booked_as = self.manager.schedule_once.call_args.args[1]
        self.assertEqual(booked_as, self.CALLER)
        self.assertNotEqual(booked_as, "scheduled")

    def test_an_unidentified_caller_books_nothing(self):
        """Refusing beats writing a turn into an empty namespace. No surface
        reaches this tool without resolving an identity first, so an empty one
        is a wiring fault - say so rather than storing it somewhere nobody
        can reach with /forget."""
        reply = self._tool(user_id="").invoke({"delay_minutes": 5, "message": "x"})
        self.manager.schedule_once.assert_not_called()
        self.assertIn("don't know who is asking", reply)

    def test_what_cant_be_set_says_why_and_sets_nothing(self):
        tool = self._tool()
        for args, why in (({}, "it needs a time"), ({"delay_minutes": 0}, "of 1 or more"), ({"delay_minutes": -5}, "it needs a time"),
                          ({"at": " "}, "it needs a time"), ({"at": "15:00", "delay_minutes": 5}, "not both"),
                          ({"at": "3:00"}, "in the morning and in the afternoon"), ({"at": "teatime"}, "I can't read 'teatime'"),
                          ({"at": "2020-01-01 09:00"}, "has passed"), ({"delay_minutes": 10 ** 15}, "too far off")):
            with self.subTest(args=args):
                reply = tool.invoke({"message": "x", **args})
                self.assertTrue(reply.startswith("Failed to schedule: "), reply)
                self.assertIn(why, reply)
        self.manager.schedule_once.assert_not_called()

    def test_how_soon_and_how_far_off_it_may_be(self):
        """However it is asked for."""
        soon = datetime.now(agent_tools._zone("")) + timedelta(minutes=30)
        with patch.object(agent_tools, "SCHEDULE_MIN_DELAY_MIN", 60):
            for args, why in (({"delay_minutes": 59}, "of 60 or more"), ({"at": f"{soon:%Y-%m-%d %H:%M%z}"}, "too soon: 60 minutes")):
                with self.subTest(args=args):
                    self.assertIn(why, self._tool().invoke({"message": "x", **args}))
                    self.manager.schedule_once.assert_not_called()
            self.assertIn("Scheduled", self._tool().invoke({"message": "x", "at": f"{soon + timedelta(minutes=31):%Y-%m-%d %H:%M%z}"}))
        # With the least there is, a time of day in the very next minute.
        self.assertIn("Scheduled", self._tool().invoke(
            {"message": "x", "at": f"{datetime.now(timezone.utc) + timedelta(seconds=20):%Y-%m-%d %H:%M:%S%z}"}))
        for args in ({"at": "2999-01-01 09:00"}, {"delay_minutes": 11 * 366 * 24 * 60}):
            with self.subTest(args=args):
                self.assertIn("too far off", self._tool().invoke({"message": "x", **args}))
                self.manager.schedule_once.assert_not_called()

    def test_a_store_that_fails_is_reported_without_the_words(self):
        tool = self._tool()
        self.manager.schedule_once.side_effect = RuntimeError("no such row: stand up")
        with self.assertLogs(agent_tools.logger, "WARNING") as logs:
            reply = tool.invoke({"delay_minutes": 5, "message": "stand up"})
        self.assertTrue(reply.startswith("Failed to schedule: "), reply)
        self.assertNotIn("stand up", reply + " ".join(logs.output))

    def test_every_schedule_factory_takes_the_caller_first(self):
        """The three factories are wired on adjacent lines in
        mister_fritz.py's tool registry, and this one was the odd one out.
        Keeping the signatures uniform is what makes a miswire visible."""
        import inspect
        for factory in (agent_tools.make_list_schedules_tool,
                        agent_tools.make_cancel_reminder_tool,
                        agent_tools.make_schedule_message_tool):
            with self.subTest(factory=factory.__name__):
                first = list(inspect.signature(factory).parameters)[0]
                self.assertEqual(first, "user_id")

    def test_the_registry_passes_the_caller_it_resolved(self):
        """Read rather than run: building the tool registry means standing up
        an agent node. The one call site has to pass the id the node resolved
        from config metadata, and the agent cache key comment at
        mister_fritz.py:623-625 already claims all three tools are bound to
        it - which was only true of two of them."""
        import ast
        source = pathlib.Path(agent_tools.__file__).with_name("mister_fritz.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and getattr(node.func, "id", None) == "make_schedule_message_tool"]
        self.assertEqual(len(calls), 1, "expected exactly one call site")
        self.assertEqual([getattr(arg, "id", None) for arg in calls[0].args],
                         ["user_id", "channel_id", "schedule_manager"])


class TestAReminderSetAtTheDesk(unittest.TestCase):
    """Plan 22: words shown as written, at a time worked out in code."""

    ME = "desktop-nick-pc"

    def setUp(self):
        self.manager = MagicMock()
        self.manager.remind.return_value = "ab12cd34"
        p = patch.object(agent_tools.fritz_utils, "SCHEDULE_TIMEZONE", "Europe/Paris")
        p.start()
        self.addCleanup(p.stop)
        self.tool = agent_tools.make_desk_reminder_tool(self.ME, self.manager)

    def _set(self, **args):
        return self.tool.invoke({"message": "  Stretch your legs, sir. ", **args})

    def test_in_some_minutes(self):
        before = datetime.now(timezone.utc)
        said = self._set(delay_minutes=30)
        who, at, words = self.manager.remind.call_args.args
        self.assertEqual((who, words), (self.ME, "Stretch your legs, sir."))
        self.assertTrue(timedelta(0) <= at - before - timedelta(minutes=30) < timedelta(seconds=20))
        import scheduler
        self.assertTrue(said.startswith(f"Set (ID: ab12cd34) for {scheduler.moment(at, 'Europe/Paris')}."), said)

    def test_at_a_time(self):
        # Some models give both, the one they don't mean as 0.
        for minutes in (None, 0):
            self._set(at="2035-12-24 09:00", delay_minutes=minutes)
            self.assertEqual(self.manager.remind.call_args.args[1], datetime(2035, 12, 24, 8, 0, tzinfo=timezone.utc))
        self._set(at="2035-12-24 09:00", timezone_name="Asia/Tokyo")
        self.assertEqual(self.manager.remind.call_args.args[1], datetime(2035, 12, 24, 0, 0, tzinfo=timezone.utc))

    def test_what_cant_be_set_says_so_and_sets_nothing(self):
        for args, why in (({}, "it needs a time"), ({"delay_minutes": 0}, "it needs a time"),
                          ({"delay_minutes": -5}, "it needs a time"), ({"at": " "}, "it needs a time"),
                          ({"at": "15:00", "delay_minutes": 5}, "not both"), ({"at": "teatime"}, "I can't read 'teatime'"),
                          ({"at": "2020-01-01 09:00"}, "has passed"), ({"delay_minutes": 10 ** 15}, "too far off"),
                          ({"delay_minutes": 5, "message": " "}, "nothing in it to say"),
                          ({"delay_minutes": 5, "message": "x" * 301}, "300 characters at most")):
            with self.subTest(args=args):
                said = self._set(**args)
                self.assertTrue(said.startswith("FAILED, nothing is set: "), said)
                self.assertIn(why, said)
        self.manager.remind.assert_not_called()
        self.assertTrue(self._set(delay_minutes=5, message="x" * 300).startswith("Set"))

    def test_a_store_that_fails_says_so_without_the_words(self):
        self.manager.remind.side_effect = RuntimeError("no such row: Stretch your legs")
        with self.assertLogs(agent_tools.logger, "WARNING") as logs:
            said = self._set(delay_minutes=5)
        self.assertTrue(said.startswith("FAILED, nothing is set"))
        self.assertNotIn("Stretch", said + " ".join(logs.output))

    def test_nobody_books_nothing(self):
        said = agent_tools.make_desk_reminder_tool("", self.manager).invoke({"message": "x", "delay_minutes": 5})
        self.assertIn("don't know who is asking", said)
        self.manager.remind.assert_not_called()

    def test_he_is_told_what_it_is(self):
        """The model is told it goes to the desktop, comes once, and that
        nothing comes without it; and not of its own config."""
        self.assertEqual(self.tool.name, "schedule_message")
        for said in ("desktop", "It comes once", "never say you will remind them", "tomorrow 09:00",
                     "never work out the one from the other", "by the name they gave it", "never work it out yourself"):
            self.assertIn(said, " ".join(self.tool.description.split()))
        self.assertNotIn("Discord", self.tool.description)
        # Whose clock it is: the brain's, which may be in another zone.
        self.assertIn("is read in Europe/Paris", self.tool.description)
        self.assertEqual(set(self.tool.args), {"message", "delay_minutes", "at", "timezone_name"})

    def test_the_list_says_when_each_is(self):
        self.manager.list_schedules.return_value = [
            {"id": "ab12cd34", "prompt": "Tea.", "schedule": "once 2006-12-24T08:00:00+00:00", "description": "",
             "timezone": "Europe/Paris"}]
        self.assertEqual(agent_tools.make_list_schedules_tool(self.ME, self.manager).invoke({}),
                         "ID `ab12cd34`: once, Sunday 24 December 2006 at 09:00 (Europe/Paris) → Tea.")
        self.manager.list_schedules.return_value = []
        self.assertIn("no reminders still to come",
                      agent_tools.make_list_schedules_tool(self.ME, self.manager).invoke({}))


class TestHisDeskNote(unittest.TestCase):
    """PR 13: desk_note leaves his note on the caller's desk (the executor
    offers it to the owner alone), never one a forgotten conversation's turn
    would leave, and never logs its words."""

    OWNER = "discord-1"

    def setUp(self):
        import widgets
        self.widgets = widgets
        for d in (widgets._LAST, widgets._NOTES, widgets._FORGOTTEN):
            p = patch.dict(d, clear=True)
            p.start()
            self.addCleanup(p.stop)

    def _leave(self, note, user_id=OWNER, since=None):
        tool = agent_tools.make_desk_note_tool(user_id)
        return tool.invoke({"note": note}, config={"metadata": {"desk_since": since}})

    def test_it_leaves_the_note_on_the_callers_desk_and_says_what_it_left(self):
        reply = self._leave("**Mind** the kettle\nat four.")
        self.assertEqual(self.widgets.note_of(self.OWNER).text, "Mind the kettle at four.")
        self.assertEqual(reply, "Left on your desk: Mind the kettle at four.")
        self.assertIsNone(self.widgets.note_of("discord-2"))

    def test_an_empty_note_takes_it_away(self):
        self._leave("n")
        self.assertEqual(self._leave(""), "There is no note on your desk now.")
        self.assertIsNone(self.widgets.note_of(self.OWNER))

    def test_a_turn_under_way_when_it_was_forgotten_leaves_none(self):
        since = self.widgets.generation(self.OWNER)
        self.widgets.forget(self.OWNER)
        reply = self._leave("n", since=since)
        self.assertIn("forgotten", reply)
        self.assertIsNone(self.widgets.note_of(self.OWNER))
        # A turn begun since leaves one.
        self._leave("n", since=self.widgets.generation(self.OWNER))
        self.assertIsNotNone(self.widgets.note_of(self.OWNER))

    def test_an_unidentified_caller_leaves_nothing(self):
        reply = self._leave("n", user_id="")
        self.assertIn("don't know whose desk", reply)
        self.assertEqual(self.widgets._NOTES, {})

    def test_the_model_sees_the_note_alone_and_its_limit(self):
        tool = agent_tools.make_desk_note_tool(self.OWNER)
        self.assertEqual(set(tool.args), {"note"})
        self.assertIn(f"{self.widgets.NOTE_MAX_CHARS} characters", tool.description)

    def test_its_words_are_never_logged(self):
        with self.assertLogs(level="DEBUG") as logs:
            logging.getLogger("tests").debug("start")
            self._leave("a very private kettle")
            self._leave("a very private kettle", user_id="")
        self.assertNotIn("private kettle", "\n".join(logs.output))


class TestTheDocumentsAreNotReadOutForAStranger(unittest.TestCase):
    """Whoever wrote the page, or the message he replies to, could have him
    look in the owner's documents and say what is there, in a channel."""

    def _asked(self, *, shared=False, **flags):
        config = {"metadata": {"turn_flags": types.SimpleNamespace(**flags)}}
        with patch.object(agent_tools.fritz_utils, "DOCUMENTS_SHARED", shared), \
                patch.object(agent_tools.document_engine, "query_documents", return_value="900 a month") as looked:
            said = agent_tools.search_documents.invoke({"query": "the rent"}, config=config)
        self.assertEqual(looked.called, said == "900 a month")
        return said

    def test_not_on_a_turn_with_what_others_wrote(self):
        self.assertEqual(self._asked(read_the_web=True), agent_tools.google_mcp.NO_DOCUMENTS_THEN)
        self.assertIn(agent_tools.google_mcp.NO_DOCUMENTS_THEN, agent_tools.NOT_THIS_TURN, "nor is it asked for again")

    def test_on_any_other_and_once_they_are_everybodys(self):
        for turn in ({"read_the_web": False}, {}, {"read_the_web": True, "shared": True}):
            with self.subTest(**turn):
                self.assertEqual(self._asked(**turn), "900 a month")
        with patch.object(agent_tools.document_engine, "query_documents", return_value="900 a month"):
            self.assertEqual(agent_tools.search_documents.invoke({"query": "the rent"}), "900 a month")
        self.assertEqual(set(agent_tools.search_documents.args), {"query"}, "he isn't shown the rest")


if __name__ == "__main__":
    unittest.main()
