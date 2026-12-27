"""
Regression tests for the admin gating on schedule commands.

Originally added for the Phase 2 ROOT_USER gate; updated in Phase 7a to
exercise the new is_admin() abstraction (ROOT_USER + ADMIN_USERS).

Slash commands in discord.py are wrapped in an app_commands.Command descriptor,
so we exercise the underlying callback (the .callback attribute) directly with
a fake Interaction object. That sidesteps the need for a live Discord client.
"""
import asyncio
import contextlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

# bot_commands pulls in mister_fritz → agent_tools → ddgs, plus document_engine
# / image_generator / tts. All are stubbed in tests/conftest.py.

import discord  # noqa: E402
import file_tools  # noqa: E402
import fritz_utils  # noqa: E402
import gw2_client  # noqa: E402
import gw2_store  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
import ollama_recovery  # noqa: E402
import privacy  # noqa: E402  - for PrivacyOperationFailed
import bot_commands  # noqa: E402
from bot_commands import FritzCommands, _require_admin  # noqa: E402
from stand_ins import answers_as_discord, with_his_commands, written  # noqa: E402
from test_gw2_store import ArenaNetCase, _KEY, _account, _refused, _tokeninfo  # noqa: E402


ROOT_NAME = "root_test_user"
# As with the [image] extra, which few who run these have.
_paints = patch.object(bot_commands.image_guard, "lacking", lambda: None)
# Every fake interaction shares one snowflake unless a test says otherwise, so
# the canonical id a command stores is predictable.
FAKE_USER_ID = 424242
FAKE_IDENTITY = "discord-424242"
# Links two deep: a site that resolves twice reaches discord-10, which holds nothing.
_CHAIN = {FAKE_IDENTITY: "discord-9", "discord-9": "discord-10"}


def in_minutes(minutes: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(minutes=minutes)


def _fake_interaction(username: str, user_id: int = FAKE_USER_ID) -> MagicMock:
    """Build an Interaction-like object that records the response message."""
    interaction = MagicMock()
    interaction.user = MagicMock()
    interaction.user.name = username
    # Without an explicit int, `interaction.user.id` is an auto-created
    # MagicMock and canonical_user_id would stringify it into garbage — the
    # single most likely way for these tests to pass while asserting nonsense.
    interaction.user.id = user_id
    interaction.user.display_name = username
    interaction.channel_id = 12345
    interaction.guild_id = 67890
    answers_as_discord(interaction)
    interaction.channel = MagicMock()
    interaction.channel.send = AsyncMock()
    # Force the "not connected to a voice channel" branch of voice_slash.
    interaction.guild = None
    return interaction


def _make_cog(schedule_manager=None) -> FritzCommands:
    return FritzCommands(
        bot=MagicMock(),
        schedule_manager=schedule_manager,
    )


@contextlib.contextmanager
def _voice(says=None):
    """His voice, there, which says anything in a fiftieth of a second."""
    speaker = MagicMock()
    speaker.say.side_effect = says or (lambda text: np.full(480, 0.5, np.float32))
    with unittest.mock.patch("bot_commands.speech.voice", return_value=speaker):
        yield speaker


def _patch_admins(root: str | None = ROOT_NAME, extras: tuple[str, ...] = (),
                  legacy_names: bool = False):
    """Patch ROOT_USER, ADMIN_USERS and the legacy-name shim in fritz_utils.

    `legacy_names` has to be explicit: these tests are written against
    display names, so without pinning the flag they would pass through the
    compatibility path and silently stop testing the real gate.
    """
    return unittest.mock.patch.multiple(
        fritz_utils,
        ROOT_USER=root,
        ADMIN_USERS=frozenset(extras),
        ADMIN_LEGACY_NAME_MATCH=legacy_names,
    )


class TestRequireAdmin(unittest.IsolatedAsyncioTestCase):
    """The gate keys on the canonical id. The display-name path is reachable
    only via ADMIN_LEGACY_NAME_MATCH, which ships false (DECISIONS #6)."""

    async def test_root_user_by_canonical_id_allowed(self):
        with _patch_admins(root=FAKE_IDENTITY):
            interaction = _fake_interaction("anything-at-all")
            allowed = await _require_admin(interaction)
        self.assertTrue(allowed)
        interaction.response.send_message.assert_not_called()

    async def test_admin_user_from_list_by_canonical_id_allowed(self):
        with _patch_admins(root=None, extras=(FAKE_IDENTITY,)):
            interaction = _fake_interaction("alice")
            allowed = await _require_admin(interaction)
        self.assertTrue(allowed)
        interaction.response.send_message.assert_not_called()

    async def test_rename_does_not_revoke_admin(self):
        """The whole point: admin follows the snowflake, not the name."""
        with _patch_admins(root=FAKE_IDENTITY):
            renamed = _fake_interaction("brand_new_name")
            self.assertTrue(await _require_admin(renamed))

    async def test_legacy_name_rejected_when_flag_is_false(self):
        with _patch_admins(root=ROOT_NAME, legacy_names=False):
            interaction = _fake_interaction(ROOT_NAME)
            allowed = await _require_admin(interaction)
        self.assertFalse(allowed)

    async def test_legacy_name_allowed_when_flag_is_true(self):
        with _patch_admins(root=ROOT_NAME, legacy_names=True):
            interaction = _fake_interaction(ROOT_NAME)
            allowed = await _require_admin(interaction)
        self.assertTrue(allowed)

    async def test_canonical_root_is_not_matchable_by_name(self):
        """Once ROOT_USER is canonical, the legacy shim grants nothing — there
        is no display name that equals `discord-424242`. This is what makes
        migrating the config the thing that actually closes the rename hole,
        rather than flipping the flag."""
        with _patch_admins(root=FAKE_IDENTITY, legacy_names=True):
            impostor = _fake_interaction(ROOT_NAME, user_id=999)
            self.assertFalse(await _require_admin(impostor))

    async def test_non_admin_user_rejected_with_ephemeral(self):
        with _patch_admins():
            interaction = _fake_interaction("evil_user")
            allowed = await _require_admin(interaction)
        self.assertFalse(allowed)
        interaction.response.send_message.assert_called_once()
        _, kwargs = interaction.response.send_message.call_args
        self.assertTrue(kwargs.get("ephemeral"))


class TestScheduleAddOpenToAll(unittest.IsolatedAsyncioTestCase):
    """Phase 7c: any user can add their own schedules."""

    async def test_non_admin_can_schedule_add(self):
        manager = MagicMock()
        manager.add_schedule.return_value = "abc12345"
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_add.callback(
                cog, interaction, every="1h", prompt="hello", description=None
            )
        manager.add_schedule.assert_called_once()
        # Ownership is keyed by the caller's canonical identity, not by
        # their display name and not by ROOT.
        _, kwargs = manager.add_schedule.call_args
        self.assertEqual(kwargs.get("user_id"), FAKE_IDENTITY)

    async def test_value_error_surfaces_as_user_message(self):
        # Schedule cap exceeded, bad cron, etc. all raise ValueError.
        manager = MagicMock()
        manager.add_schedule.side_effect = ValueError("max 10 schedules")
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_add.callback(
                cog, interaction, every="1h", prompt="hello", description=None
            )
        interaction.response.send_message.assert_called_once()
        args, _ = interaction.response.send_message.call_args
        self.assertIn("max 10", args[0])


# Made up, in a Guild Wars 2 API key's shape (plans/15-guild-wars-2.md, G1).
_GW2_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"


class TestAPastedKeyIsRefused(unittest.IsolatedAsyncioTestCase):
    """G1: a schedule keeps its prompt and description, lists them back and
    replays the prompt every run; /voice says its text back to the channel.
    A GW2 key in either is refused, privately, before anything is kept."""

    def _only_said(self, interaction) -> str:
        interaction.response.send_message.assert_awaited_once()
        call = interaction.response.send_message.await_args
        self.assertIs(call.kwargs.get("ephemeral"), True)
        interaction.response.defer.assert_not_awaited()
        interaction.said.assert_not_awaited()
        interaction.channel.send.assert_not_awaited()
        return call.args[0]

    async def test_schedule_add_keeps_neither(self):
        for prompt, description in ((f"check {_GW2_KEY}", None), ("hello", _GW2_KEY.lower())):
            with self.subTest(prompt=prompt, description=description):
                manager = MagicMock()
                cog = _make_cog(schedule_manager=manager)
                interaction = _fake_interaction("someone")
                await cog.schedule_add.callback(cog, interaction, every="1h",
                                                prompt=prompt, description=description)
                said = self._only_said(interaction)
                self.assertTrue(said.startswith(fritz_utils.PASTED_KEY_REPLY))
                self.assertNotIn(_GW2_KEY.lower(), said.lower())
                manager.add_schedule.assert_not_called()

    async def test_voice_before_its_public_defer(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.ask_stuff") as ask, _voice() as speaker:
            await cog.voice_slash.callback(cog, interaction, message=f"read this: {_GW2_KEY}")
        self.assertEqual(self._only_said(interaction), fritz_utils.PASTED_KEY_REPLY)
        ask.assert_not_called()
        speaker.say.assert_not_called()

    async def test_with_gw2_on_each_points_at_gw2_register(self):
        """G4: the way to give Fritz a key that is not a chat message."""
        with patch.object(fritz_utils, "GW2_ENABLED", True):
            cog = _make_cog(schedule_manager=MagicMock())
            interaction = _fake_interaction("someone")
            await cog.voice_slash.callback(cog, interaction, message=_GW2_KEY)
            self.assertEqual(self._only_said(interaction),
                             f"{fritz_utils.PASTED_KEY_REPLY} {fritz_utils.GW2_REGISTER_POINTER}")
            interaction = _fake_interaction("someone")
            await cog.schedule_add.callback(cog, interaction, every="1h", prompt=_GW2_KEY, description=None)
            self.assertEqual(self._only_said(interaction), f"{fritz_utils.PASTED_KEY_REPLY} No schedule was "
                                                           f"made. {fritz_utils.GW2_REGISTER_POINTER}")
        self.assertIn("/gw2 register", fritz_utils.GW2_REGISTER_POINTER)


class TestWhatIsTypedArrivesWhole(unittest.IsolatedAsyncioTestCase):
    """Plan 23, R8. Discord's options take several lines since September 2026;
    and what they hold is said back in a message of at most 2,000."""

    LINES = "one\n\n  two\nthree"

    async def test_schedule_add(self):
        manager = MagicMock()
        manager.add_schedule.return_value = "abc12345"
        cog, interaction = _make_cog(schedule_manager=manager), _fake_interaction("someone")
        await cog.schedule_add.callback(cog, interaction, every="1h", prompt=self.LINES, description="a\nb")
        kept = manager.add_schedule.call_args.kwargs
        self.assertEqual((kept["prompt"], kept["description"]), (self.LINES, "a\nb"))
        self.assertIn(self.LINES, interaction.response.send_message.await_args.args[0])

    async def test_a_schedule_that_was_made_is_said_to_be(self):
        """Past the limit the confirmation failed, and he said that the
        schedule had."""
        manager = MagicMock()
        manager.add_schedule.return_value = "abc12345"
        cog, interaction = _make_cog(schedule_manager=manager), _fake_interaction("someone")
        await cog.schedule_add.callback(cog, interaction, every="1h" + " " * 98, prompt="x" * 4000)
        said = interaction.response.send_message.await_args.args[0]
        self.assertLessEqual(len(said), 2000)
        self.assertTrue(said.startswith("✅") and said.endswith("x…"))
        self.assertEqual(len(manager.add_schedule.call_args.kwargs["prompt"]), 4000, "only what is said back is cut")

    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    @_paints
    async def test_lore_and_gen(self):
        cog = _make_cog()
        with unittest.mock.patch("bot_commands.query_documents", return_value="found") as asked:
            await cog.lore_slash.callback(cog, _fake_interaction("someone"), query=self.LINES)
        asked.assert_called_once_with(self.LINES)
        with unittest.mock.patch("bot_commands._render_image", return_value=__file__) as drawn:
            await cog.gen_slash.callback(cog, _fake_interaction("someone"), prompt=self.LINES)
        drawn.assert_called_once_with(self.LINES)

    async def test_voice(self):
        cog, interaction = _make_cog(), _fake_interaction("someone")
        interaction.guild = MagicMock()          # in a voice channel there
        begun = asyncio.get_running_loop().create_future()
        begun.set_result(True)
        interaction.guild.voice_client.say.return_value = (0, begun)
        guild = interaction.guild
        for said, back in ((self.LINES, self.LINES), ("y" * 4000, "y" * 1499 + "…")):
            with unittest.mock.patch("bot_commands.ask_stuff", return_value={"text": "spoken"}) as asked, _voice(), \
                    unittest.mock.patch("bot_commands.discord_voice.come", AsyncMock()):
                interaction = _fake_interaction("someone")
                interaction.guild = guild
                await cog.voice_slash.callback(cog, interaction, message=said)
            self.assertEqual(asked.call_args.args[0], said)
            self.assertEqual(interaction.said.await_args.args[0], f"Playing voice for: '{back}'")


class TestScheduleRemoveOpenToAll(unittest.IsolatedAsyncioTestCase):
    """Phase 7c: any user can remove their own schedules. The scheduler
    enforces per-user ownership via remove_schedule's PermissionError."""

    async def test_non_admin_can_remove_own_schedule(self):
        manager = MagicMock()
        manager.remove_schedule.return_value = True
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_remove.callback(cog, interaction, schedule_id="abc12345")
        manager.remove_schedule.assert_called_once_with("abc12345", FAKE_IDENTITY)

    async def test_permission_error_surfaces_to_caller(self):
        # Attempting to remove another user's schedule.
        manager = MagicMock()
        manager.remove_schedule.side_effect = PermissionError("not your schedule")
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_remove.callback(cog, interaction, schedule_id="abc12345")
        interaction.response.send_message.assert_called_once()


class TestScheduleListOpenToAll(unittest.IsolatedAsyncioTestCase):
    async def test_non_admin_can_list_their_own_schedules(self):
        manager = MagicMock()
        manager.list_schedules.return_value = []
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_list.callback(cog, interaction)
        # list_schedules is read-only and per-user, so it's open by design.
        manager.list_schedules.assert_called_once_with(FAKE_IDENTITY)


class TestSchedulesOnDiscord(unittest.IsolatedAsyncioTestCase):
    """Plan 23, R4, R10 and R20, over a scheduler that is running."""

    NOW = 1_798_131_600         # 24 December 2026, 17:00 UTC

    async def asyncSetUp(self):
        import scheduler
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        for p in (patch.object(scheduler, "SCHEDULE_DB", os.path.join(folder.name, "s.db")),
                  patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago")):
            p.start()
            self.addCleanup(p.stop)
        self.manager = scheduler.ScheduleManager(None)
        self.manager.start()
        self.addCleanup(self.manager.stop)
        self.cog = _make_cog(schedule_manager=self.manager)

    async def add(self, every, prompt="the weather", description=None, who=FAKE_USER_ID, **how):
        interaction = _fake_interaction("someone", who)
        await self.cog.schedule_add.callback(self.cog, interaction, every=every, prompt=prompt, description=description, **how)
        call = interaction.response.send_message.await_args
        self.assertTrue(call.kwargs["ephemeral"])
        return call.args[0]

    async def rows(self):
        """What the list says of each: its first line, and the others."""
        interaction = _fake_interaction("someone")
        await self.cog.schedule_list.callback(self.cog, interaction)
        call = interaction.response.send_message.await_args
        self.assertTrue(call.kwargs["ephemeral"])
        title, *rows = written(call.kwargs["view"])
        self.assertEqual(title, "### Your scheduled tasks")
        return [tuple(row.split("\n", 1)) for row in rows]

    def mine(self):
        return self.manager.list_schedules(FAKE_IDENTITY)

    async def test_none_is_made_where_he_may_not_write(self):
        """It was made, with a ✅, and never heard of."""
        thread = MagicMock(spec=discord.Thread, me=None, locked=False)
        thread.is_private.return_value = True
        may = discord.Permissions(view_channel=True, send_messages=True, send_messages_in_threads=True)
        for channel, may, server, made in ((MagicMock(), discord.Permissions(view_channel=True), 67890, False),
                                           (thread, may, 67890, False), (MagicMock(), may, 67890, True),
                                           # A private message has none to ask for.
                                           (MagicMock(), discord.Permissions.none(), None, True)):
            interaction = _fake_interaction("someone")
            interaction.channel, interaction.app_permissions, interaction.guild_id = channel, may, server
            with self.subTest(made=made, server=server, private=channel is thread):
                before = len(self.mine())
                await self.cog.schedule_add.callback(self.cog, interaction, every="1h", prompt="the weather")
                call = interaction.response.send_message.await_args
                self.assertTrue(call.kwargs["ephemeral"])
                self.assertEqual((len(self.mine()) - before, call.args[0].startswith("✅")), (int(made), made))
                if not made:
                    self.assertIn("No schedule was made", call.args[0])

    async def test_when_it_next_runs_where_the_reader_is(self):
        said = await self.add("0 9 * * 1-5")
        [made] = self.mine()
        at = self.manager.next_run(made["id"])
        self.assertEqual((at.hour, made["schedule"]), (9, "0 9 * * mon-fri"))
        tags = f"Next: <t:{int(at.timestamp())}:F> (<t:{int(at.timestamp())}:R>)"
        self.assertEqual(said, f"✅ Schedule `{made['id']}` created.\n**When:** every `0 9 * * mon-fri` (America/Chicago)\n"
                               f"{tags}\n**Prompt:** the weather")
        self.assertEqual(await self.rows(), [
            (f"`{made['id']}` · every `0 9 * * mon-fri` (America/Chicago)", f"{tags}\nthe weather")])

    async def test_one_that_wont_run_again_says_no_time(self):
        await self.add("1h")
        self.manager.scheduler.remove_all_jobs()
        [(_, about)] = await self.rows()
        self.assertEqual(about, "the weather")

    async def test_a_reminder_at_the_desk_says_its_moment_or_that_it_waits(self):
        soon = datetime.fromtimestamp(self.NOW, timezone.utc) + timedelta(days=36500)
        self.manager.remind(FAKE_IDENTITY, soon, "Tea.")
        with patch.object(self.manager, "_book_reminder"):
            self.manager.remind(FAKE_IDENTITY, datetime.fromtimestamp(1_000_000_000, timezone.utc), "Cake.")
        self.assertEqual([about for _, about in await self.rows()], [
            f"Next: <t:{int(soon.timestamp())}:F> (<t:{int(soon.timestamp())}:R>)\nTea.",
            "It was for <t:1000000000:F> (<t:1000000000:R>), and waits for your desktop.\nCake."])

    async def test_a_reminder_he_set_for_them_as_they_talked(self):
        """Kept under whom their account is linked to, where /schedule add's are
        under the account itself: both are theirs to see and to remove."""
        await self.add("1h")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {FAKE_IDENTITY: "web-owner"}):
            once = self.manager.schedule_once(4242, "web-owner", in_minutes(5_000_000), "Tea.", mention=FAKE_USER_ID)
            self.manager.schedule_once(4242, "discord-5", in_minutes(5), "Not theirs.")
            (_, first), (name, about) = await self.rows()
            self.assertEqual((first.splitlines()[-1], about.splitlines()[-1]), ("the weather", "Tea."))
            self.assertIn(f"`{once}` · once, ", name)
            self.assertNotIn("each time", about)
            offered = await self.cog._schedule_remove_which(_fake_interaction("someone"), "tea")
            self.assertEqual([choice.value for choice in offered], [once])
            interaction = _fake_interaction("someone")
            await self.cog.schedule_remove.callback(self.cog, interaction, once)
            self.assertIn("removed", interaction.response.send_message.await_args.args[0])
        self.assertEqual(self.manager.list_schedules("web-owner"), [])

    async def test_it_mentions_whoever_asks_it_to(self):
        await self.add("1h", ping=True)
        await self.add("2h")
        self.assertEqual([j.args[4] for j in sorted(self.manager.scheduler.get_jobs(), key=lambda j: j.next_run_time)
                          if not j.id.startswith("_")], [FAKE_USER_ID, None])
        (_, first), (_, second) = await self.rows()
        self.assertIn("\nMentions you each time.\n", first)
        self.assertNotIn("Mentions", second)

    async def test_what_cant_be_kept_says_why(self):
        for every, why in (("teatime", "Invalid schedule 'teatime'"), ("0m", "The shortest interval is '1m'")):
            self.assertIn(why, await self.add(every))
        self.assertEqual(self.mine(), [])

    async def test_the_presets_are_offered_and_each_can_be_kept(self):
        offered = await self.cog._schedule_add_every(_fake_interaction("someone"), "")
        self.assertEqual([(c.name, c.value) for c in offered], [
            ("Every morning at 9:00 (America/Chicago)", "0 9 * * *"), ("Weekdays at 8:00 (America/Chicago)", "0 8 * * mon-fri"),
            ("Every hour", "1h"), ("Every 30 minutes", "30m"), ("Mondays at 9:00 (America/Chicago)", "0 9 * * mon")])
        for choice in offered:
            self.assertIn("created", await self.add(choice.value))
        self.assertEqual([s["schedule"] for s in self.mine()], [c.value for c in offered])

    async def test_what_is_typed_narrows_them_or_is_said_back(self):
        async def offered(typed):
            return [(c.name, c.value) for c in await self.cog._schedule_add_every(_fake_interaction("someone"), typed)]
        self.assertEqual([v for _, v in await offered(" MONDAY")], ["0 9 * * mon"])
        self.assertEqual(await offered("30m"), [("Every 30 minutes", "30m")])
        self.assertEqual([v for _, v in await offered("0 9")], ["0 9 * * *", "0 9 * * mon"])
        self.assertEqual(await offered("45m"), [("every 45m", "45m")])
        self.assertEqual(await offered("15 7 * * 0"), [("every 15 7 * * sun (America/Chicago)", "15 7 * * 0")])
        self.assertIn("every `15 7 * * sun` (America/Chicago)", await self.add("15 7 * * 0"))
        # One that another begins with isn't taken for it.
        self.assertEqual(await offered("0 8 * * mon"), [("every 0 8 * * mon (America/Chicago)", "0 8 * * mon"),
                                                        ("Weekdays at 8:00 (America/Chicago)", "0 8 * * mon-fri")])
        self.assertEqual(await offered("0 9 * * mon"), [("Mondays at 9:00 (America/Chicago)", "0 9 * * mon")])
        self.assertEqual([v for _, v in await offered("0 9 * * 1")], ["0 9 * * 1"])
        self.assertIn("I can't read 'mon#2' as days of the week", await self.add("0 9 * * mon#2"))
        for typed in ("teatime", "0m", "0 9 * 13 *", "0 9 * * mon#2"):
            self.assertEqual(await offered(typed), [], typed)

    async def test_ones_own_are_offered_to_remove(self):
        await self.add("1h", description="Morning  weather")
        await self.add("0 9 * * *", prompt="what is\non my `calendar` today " + "x" * 200)
        await self.add("1h", prompt="not theirs", who=999)
        self.manager.remind(FAKE_IDENTITY, datetime(2126, 12, 24, 15, tzinfo=timezone.utc), "Tea.")
        weather, calendar, tea = self.mine()

        async def offered(typed):
            return await self.cog._schedule_remove_which(_fake_interaction("someone"), typed)
        choices = await offered("")
        self.assertEqual([c.value for c in choices], [s["id"] for s in (weather, calendar, tea)])
        self.assertEqual(choices[0].name, f"Morning weather — every 1h · {weather['id']}")
        self.assertTrue(choices[1].name.startswith("what is on my `calendar` today xx"), choices[1].name)
        self.assertTrue(choices[1].name.endswith(f"… — every 0 9 * * * (America/Chicago) · {calendar['id']}"), choices[1].name)
        self.assertLessEqual(max(len(c.name) for c in choices), 100)
        self.assertEqual(choices[2].name, f"Tea. — once, Tuesday 24 December 2126 at 09:00 (America/Chicago) · {tea['id']}")
        for typed, found in (("WEATHER", [weather]), (calendar["id"][:5], [calendar]), ("once", [tea]), ("theirs", [])):
            self.assertEqual([c.value for c in await offered(typed)], [s["id"] for s in found], typed)
        interaction = _fake_interaction("someone")
        await self.cog.schedule_remove.callback(self.cog, interaction, schedule_id=choices[0].value)
        self.assertEqual(self.mine(), [calendar, tea])

    async def test_offering_records_nobody_and_waits_for_no_pool(self):
        await self.add("1h")
        with patch.object(bot_commands.identity_store, "record", side_effect=AssertionError("recorded")), \
                patch.object(bot_commands, "run_blocking", AsyncMock(side_effect=AssertionError("used the pool"))):
            self.assertEqual(len(await self.cog._schedule_remove_which(_fake_interaction("someone"), "")), 1)
        self.assertEqual(await _make_cog()._schedule_remove_which(_fake_interaction("someone"), ""), [])

    async def test_no_more_than_discord_takes_are_offered(self):
        manager = MagicMock()
        manager.list_schedules.return_value = [
            {"id": f"id{i:06}", "schedule": "*/5 " * 30, "description": "", "prompt": "p" * 300} for i in range(40)]
        choices = await _make_cog(schedule_manager=manager)._schedule_remove_which(_fake_interaction("someone"), "")
        self.assertEqual(len(choices), 25)
        self.assertLessEqual(max(len(c.name) for c in choices), 100)


class TestScheduleListAllAdminOnly(unittest.IsolatedAsyncioTestCase):
    """Phase 7c: /schedule list_all shows every user's schedules — admin only."""

    async def test_non_admin_blocked_from_list_all(self):
        manager = MagicMock()
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins():
            interaction = _fake_interaction("regular_user")
            await cog.schedule_list_all.callback(cog, interaction)
        interaction.response.send_message.assert_called_once()
        manager.list_all_schedules.assert_not_called()

    async def test_admin_can_view_all_schedules(self):
        manager = MagicMock()
        manager.list_all_schedules.return_value = [
            {"id": "id1", "user_id": "alice", "prompt": "p1", "schedule": "1h",
             "description": "", "created": "now"},
            {"id": "id2", "user_id": "bob", "prompt": "p2", "schedule": "2h",
             "description": "weather", "created": "now"},
        ]
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins(root=FAKE_IDENTITY):
            interaction = _fake_interaction(ROOT_NAME)
            await cog.schedule_list_all.callback(cog, interaction)
        manager.list_all_schedules.assert_called_once()
        interaction.response.send_message.assert_called_once()


class TestWorkspaceEnableOpenToAll(unittest.IsolatedAsyncioTestCase):
    """Phase 7b: any user can enable their own sandboxed workspace."""

    async def test_non_admin_can_enable_workspace(self):
        cog = _make_cog()
        with _patch_admins(), \
             unittest.mock.patch("bot_commands.workspace_store.enable_sandboxed",
                                 return_value="/tmp/workspaces/regular_user") as enable_mock:
            interaction = _fake_interaction("regular_user")
            await cog.workspace_enable.callback(cog, interaction)
        enable_mock.assert_called_once_with(FAKE_IDENTITY)
        interaction.response.send_message.assert_called_once()
        _, kwargs = interaction.response.send_message.call_args
        self.assertTrue(kwargs.get("ephemeral"))

    HOST = "C:\\Users\\somebody\\fritz\\workspaces\\discord-424242"

    async def said(self, command: str, **admins) -> str:
        cog, interaction = _make_cog(), _fake_interaction("someone")
        with _patch_admins(**admins), \
             unittest.mock.patch("bot_commands.workspace_store.enable_sandboxed", return_value=self.HOST), \
             unittest.mock.patch("bot_commands.workspace_store.get", return_value=self.HOST):
            await getattr(cog, command).callback(cog, interaction)
        [sent] = interaction.response.send_message.call_args_list
        self.assertTrue(sent.kwargs["ephemeral"])
        return sent.args[0]

    async def test_a_strangers_answer_holds_no_path_of_this_pc(self):
        """It has its owner's Windows name in it, and they can't go there."""
        for command in ("workspace_enable", "workspace_status"):
            said = await self.said(command)
            for secret in ("somebody", "C:\\", "workspaces"):
                self.assertNotIn(secret, said, command)
            self.assertIn("a folder of your own", said)
        said = await self.said("workspace_enable")
        self.assertIn("attach a short text file", said)
        self.assertNotIn("run programs", said)

    async def test_an_admins_does_and_so_does_one_linked_to_an_admin(self):
        for links, admins in (({}, {"root": FAKE_IDENTITY}), ({}, {"extras": (FAKE_IDENTITY,)}),
                              ({FAKE_IDENTITY: "web-owner"}, {"root": "web-owner"})):
            with self.subTest(admins=admins), patch.dict(fritz_utils.IDENTITY_LINKS, links):
                said = await self.said("workspace_enable", **admins)
                self.assertIn(f"`{self.HOST}`", said)
                self.assertIn("run programs", said)
                self.assertIn(f"`{self.HOST}`", await self.said("workspace_status", **admins))

    async def test_programs_are_named_only_where_they_may_be_run(self):
        """As file_tools has it, for whom his conversation is."""
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", False):
            self.assertIn("run programs", await self.said("workspace_enable"))
            with patch.object(file_tools, "EXEC_ALLOWED_COMMANDS", frozenset()):
                self.assertNotIn("run programs", await self.said("workspace_enable", root=FAKE_IDENTITY))
        # An admin by the account they type from alone, whose conversation is
        # another's, runs none; but /workspace set, which names paths, is theirs.
        with patch.dict(fritz_utils.IDENTITY_LINKS, {FAKE_IDENTITY: "web-somebody"}):
            said = await self.said("workspace_enable", root=FAKE_IDENTITY)
        self.assertNotIn("run programs", said)
        self.assertIn(self.HOST, said)

    async def test_anyone_can_disable_their_workspace(self):
        cog = _make_cog()
        with _patch_admins(), \
             unittest.mock.patch("bot_commands.workspace_store.remove", return_value=True):
            interaction = _fake_interaction("regular_user")
            await cog.workspace_disable.callback(cog, interaction)
        interaction.response.send_message.assert_called_once()

    async def test_status_shows_current_workspace(self):
        cog = _make_cog()
        with _patch_admins(), \
             unittest.mock.patch("bot_commands.workspace_store.get",
                                 return_value="/tmp/workspaces/alice"):
            interaction = _fake_interaction("alice")
            await cog.workspace_status.callback(cog, interaction)
        interaction.response.send_message.assert_called_once()


class TestWorkspaceSetAdminOnly(unittest.IsolatedAsyncioTestCase):
    """/workspace set <path> is admin-only — it registers an arbitrary host path."""

    async def test_non_admin_blocked_from_workspace_set(self):
        cog = _make_cog()
        with _patch_admins(), \
             unittest.mock.patch("bot_commands.workspace_store.set_path") as set_mock:
            interaction = _fake_interaction("not_root")
            await cog.workspace_set.callback(cog, interaction, path="/tmp/whatever")
        interaction.response.send_message.assert_called_once()
        set_mock.assert_not_called()


@_paints
class TestBlockingWorkIsOffloaded(unittest.IsolatedAsyncioTestCase):
    """The three commands that used to run multi-second work directly on the
    Discord event loop, freezing heartbeats and every other interaction."""

    async def test_gen_without_what_it_takes_tells_the_asker_alone(self):
        """No error, and no answer put off for the whole channel to see."""
        cog, interaction = _make_cog(), _fake_interaction("someone")
        with patch.object(bot_commands.image_guard, "lacking", return_value="I make none."), \
                patch.object(bot_commands, "_render_image") as render, \
                patch.object(bot_commands.METRICS, "record_error") as error:
            await cog.gen_slash.callback(cog, interaction, prompt="a cat")
        interaction.response.send_message.assert_awaited_once_with("I make none.", ephemeral=True)
        interaction.response.defer.assert_not_awaited()
        render.assert_not_called()
        error.assert_not_called()

    async def test_gen_runs_image_generation_off_the_loop(self):
        loop_thread = threading.get_ident()
        seen = {}

        def fake_generate(prompt):
            seen["thread"] = threading.get_ident()
            return __file__

        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("image_generator.generate_image", fake_generate):
            await cog.gen_slash.callback(cog, interaction, prompt="a cat")
        self.assertNotEqual(seen["thread"], loop_thread)
        [sent] = interaction.said.await_args_list
        self.assertEqual((sent.args, sent.kwargs["file"].filename), (("Here is your file!",), "test_bot_commands.py"))

    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    async def test_lore_runs_query_documents_off_the_loop(self):
        loop_thread = threading.get_ident()
        seen = {}

        def fake_query(q):
            seen["thread"] = threading.get_ident()
            return "the answer"

        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.query_documents", fake_query):
            await cog.lore_slash.callback(cog, interaction, query="what?")
        self.assertNotEqual(seen["thread"], loop_thread)
        interaction.said.assert_awaited_once_with("the answer", ephemeral=False)

    async def test_voice_runs_agent_and_tts_off_the_loop(self):
        loop_thread = threading.get_ident()
        seen = {}

        def fake_ask(*a, **k):
            seen["ask"] = threading.get_ident()
            return {"text": "spoken words"}

        def fake_speech(text):
            seen["tts"] = threading.get_ident()
            return np.ones(480, np.float32)

        def fake_opus(said):
            seen["opus"] = threading.get_ident()

        cog = _make_cog()
        interaction = _fake_interaction("someone")
        interaction.said.return_value = MagicMock(edit=AsyncMock())
        with unittest.mock.patch("bot_commands.ask_stuff", fake_ask), _voice(fake_speech), \
                unittest.mock.patch("bot_commands.voice_message.ogg_opus", fake_opus):
            await cog.voice_slash.callback(cog, interaction, message="say this")
        self.assertEqual(set(seen), {"ask", "tts", "opus"})
        self.assertNotIn(loop_thread, seen.values())

    async def test_voice_answers_the_deferred_interaction_on_failure(self):
        # Without the try/except a raised exception left the interaction
        # spinning until Discord timed it out.
        cog = _make_cog()
        interaction = _fake_interaction("someone")

        def boom(*a, **k):
            raise RuntimeError("ollama down")

        with unittest.mock.patch("bot_commands.ask_stuff", boom), _voice():
            await cog.voice_slash.callback(cog, interaction, message="say this")
        interaction.said.assert_awaited_once()
        sent = interaction.said.await_args.args[0]
        # Butler copy plus a log ref — the exception itself stays in the log.
        self.assertNotIn("ollama down", sent)
        self.assertIn("did not go to plan", sent)

    async def test_voice_says_that_he_cannot_think_and_no_more(self):
        # Asked by /voice as by a message, with nothing of the owner's PC.
        cog, interaction = _make_cog(), _fake_interaction("someone")
        away = ollama_recovery.OllamaAway("refused")
        with unittest.mock.patch("bot_commands.ask_stuff", side_effect=away), _voice():
            await cog.voice_slash.callback(cog, interaction, message="say this")
        [sent] = interaction.said.await_args.args
        self.assertIn("cannot think just now", sent)
        self.assertNotIn("Ollama", sent)


class TestVoice(unittest.IsolatedAsyncioTestCase):
    """/voice, plan 23's R40: in his own voice, with no FFmpeg and no file."""

    async def ask(self, interaction, reply="Good evening, sir.", says=None):
        cog = _make_cog()
        with unittest.mock.patch("bot_commands.ask_stuff", return_value={"text": reply}) as self.asked, \
                _voice(says) as self.speaker:
            await cog.voice_slash.callback(cog, interaction, message="say this")

    @contextlib.contextmanager
    def _sending(self, sound=b"OggS", takes=True):
        with unittest.mock.patch("bot_commands.voice_message.ogg_opus", return_value=sound) as made, \
                unittest.mock.patch("bot_commands.voice_message.send", AsyncMock(return_value=takes or None)) as sent:
            yield made, sent

    async def test_whoever_asks_waits_until_the_last_has_theirs(self):
        """/voice and a voice note's answer (main_discord, R38) in one line:
        TTS_MAX_CONCURRENCY is for the two together."""
        cog, now, most = _make_cog(), [], []

        def says(text):
            now.append(text)
            most.append(len(now))
            time.sleep(0.02)
            now.remove(text)
            return np.full(480, 0.5, np.float32)

        with _voice(says) as speaker, self._sending(), \
                unittest.mock.patch.object(bot_commands.METRICS, "record_latency") as timed, \
                unittest.mock.patch("bot_commands.ask_stuff", return_value={"text": "Three."}):
            *said, _ = await asyncio.gather(
                cog.aloud(speaker, "One."), cog.aloud(speaker, "Two."), cog.aloud(speaker, "<@42>"),
                cog.voice_slash.callback(cog, _fake_interaction("someone"), message="say three"))
        self.assertEqual([None if s is None else len(s) for s in said], [480, 480, None])
        self.assertEqual(most, [1, 1, 1])
        # The wait and the work, each by itself.
        names = [c.args[0] for c in timed.call_args_list]
        self.assertEqual([names.count(f"discord_commands.voice.tts{of}") for of in (".queue", "")], [4, 4])
        # A failure is counted once, here: whoever asked only says so.
        with unittest.mock.patch.object(bot_commands.METRICS, "record_error") as counted:
            speaker.say.side_effect = fails = OSError("no espeak-ng")
            with self.assertRaises(OSError):
                await cog.aloud(speaker, "Four.")
        counted.assert_called_once_with("discord_commands.voice.tts", fails)

    async def test_it_is_a_voice_message_when_he_is_in_no_channel(self):
        """In reply to his answer, so that it shows whose it is: two people
        may ask at once."""
        interaction = _fake_interaction("someone")
        answer = interaction.said.return_value = MagicMock(edit=AsyncMock())
        with self._sending() as (made, sent):
            await self.ask(interaction)
        self.speaker.say.assert_called_once_with("Good evening, sir.")
        (channel, sound, said, under), _ = sent.await_args
        self.assertIs(channel, interaction.channel)
        self.assertIs(under, answer)
        self.assertEqual((sound, len(said)), (b"OggS", 480))
        self.assertIs(made.call_args.args[0], said)
        interaction.said.assert_awaited_once_with("I am in no voice channel here, sir. I send it instead.",
                                                           ephemeral=False)
        answer.edit.assert_not_awaited()

    async def test_or_a_file_where_he_may_not_send_one(self):
        for how, name in (({"takes": False}, "fritz.ogg"), ({"channel": None}, "fritz.ogg"), ({"sound": None}, "fritz.wav")):
            with self.subTest(how):
                interaction = _fake_interaction("someone")
                interaction.channel = how.pop("channel", interaction.channel)
                answer = interaction.said.return_value = MagicMock(edit=AsyncMock())
                with self._sending(**how) as (_, sent):
                    await self.ask(interaction)
                interaction.said.assert_awaited_once()
                [file] = answer.edit.await_args.kwargs["attachments"]
                self.assertEqual(file.filename, name)
                self.assertEqual(sent.await_count, "takes" in how)
                sound = file.fp.read()
                if name == "fritz.ogg":
                    self.assertEqual(sound, b"OggS")
                else:
                    np.testing.assert_allclose(bot_commands.speech.read_wav(sound), np.full(480, 0.5), atol=1e-4)

    async def test_a_picture_he_made_is_shown(self):
        """He said it was there, and it was nowhere."""
        for reply in ("There you are, sir.", "\U0001f642"):
            interaction = _fake_interaction("someone")
            interaction.said.return_value = MagicMock(edit=AsyncMock())

            def says(text):
                if text == "\U0001f642":
                    raise bot_commands.speech.NothingToSay
                return np.full(480, 0.5, np.float32)
            with self.subTest(reply=reply), self._sending(), _voice(says), self.assertLogs("bot_commands", "WARNING"), \
                    unittest.mock.patch("bot_commands.ask_stuff", return_value={
                        "text": reply, "image_paths": [__file__, "C:/nowhere/gone.png", __file__]}):
                cog = _make_cog()
                await cog.voice_slash.callback(cog, interaction, message="paint a cat")
            shown = [c.kwargs["file"].filename for c in interaction.said.await_args_list if "file" in c.kwargs]
            self.assertEqual(shown, ["test_bot_commands.py"] * 2)

    async def test_he_is_told_what_takes_a_message(self):
        """As with /ask: he has no tool for a poll here, nor to carry one."""
        for relay in (False, True):
            with unittest.mock.patch.object(fritz_utils, "RELAY_AGENT_TOOL_ENABLED", relay), self._sending():
                await self.ask(_fake_interaction("someone"))
                self.assertEqual("you can't carry a message to anybody" in self.asked.call_args.kwargs["about"], relay)
                help_shown = _fake_interaction("someone")
                cog = _make_cog()
                await cog.help_slash.callback(cog, help_shown)
                shown = str(help_shown.response.send_message.await_args.kwargs["embed"].to_dict())
                self.assertEqual("as does my carrying one" in shown, relay)

    async def test_one_cut_short_as_he_is_stopped_says_so(self):
        """Nobody else can stop it. Half of it isn't said aloud, and Discord
        would have him thinking of it for a quarter of an hour."""
        interaction = _fake_interaction("someone")
        cog = _make_cog()
        with unittest.mock.patch("bot_commands.ask_stuff", return_value={"text": "Good eve", "interrupted": True}), \
                _voice(None) as speaker:
            await cog.voice_slash.callback(cog, interaction, message="say this")
        speaker.say.assert_not_called()
        interaction.said.assert_awaited_once_with(bot_commands.discord_turns.CALLED_AWAY, ephemeral=False)

    async def test_without_a_voice_he_says_so_to_them_alone_and_asks_nothing(self):
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.ask_stuff") as asked, \
                unittest.mock.patch("bot_commands.speech.voice", return_value=None):
            cog = _make_cog()
            await cog.voice_slash.callback(cog, interaction, message="say this")
            interaction.response.send_message.assert_awaited_once_with(bot_commands.speech.lacking(), ephemeral=True)
        asked.assert_not_called()
        interaction.response.defer.assert_not_awaited()

    async def test_what_has_no_words_in_it_is_written(self):
        for reply, shown in (("\U0001f642", ["\U0001f642"]), ("", ["I have nothing to say to that, sir."])):
            interaction = _fake_interaction("someone")

            def nothing(text):
                raise bot_commands.speech.NothingToSay
            await self.ask(interaction, reply, nothing)
            self.assertEqual([call.args[0] for call in interaction.said.await_args_list], shown)

    async def test_an_answer_discord_wont_take_is_said_to_have_failed(self):
        interaction = _fake_interaction("someone")
        interaction.said.side_effect = [discord.ClientException("no"), None]
        with self._sending(), self.assertLogs("bot_adapters", "ERROR"):
            await self.ask(interaction)
        self.assertIn("did not go to plan", interaction.said.await_args.args[0])


@_paints
class TestGpuSerialisation(unittest.IsolatedAsyncioTestCase):
    """SDXL and XTTS are serialised so newly-possible concurrency cannot
    thrash or OOM the GPU."""

    async def test_two_concurrent_gens_never_overlap(self):
        peak = {"now": 0, "max": 0}
        lock = threading.Lock()

        def fake_generate(prompt):
            with lock:
                peak["now"] += 1
                peak["max"] = max(peak["max"], peak["now"])
            time.sleep(0.05)
            with lock:
                peak["now"] -= 1
            return __file__

        cog = _make_cog()
        with unittest.mock.patch("image_generator.generate_image", fake_generate):
            await asyncio.gather(
                cog.gen_slash.callback(cog, _fake_interaction("a"), prompt="one"),
                cog.gen_slash.callback(cog, _fake_interaction("b"), prompt="two"),
            )
        self.assertEqual(peak["max"], 1)

    async def test_the_queued_notice_is_sent_when_busy(self):
        started = asyncio.Event()

        def slow_generate(prompt):
            time.sleep(0.1)
            return __file__

        cog = _make_cog()
        first = _fake_interaction("a")
        second = _fake_interaction("b")
        with unittest.mock.patch("image_generator.generate_image", slow_generate):
            task = asyncio.create_task(
                cog.gen_slash.callback(cog, first, prompt="one"))
            # Let the first take the semaphore before the second checks it.
            await asyncio.sleep(0.02)
            started.set()
            await cog.gen_slash.callback(cog, second, prompt="two")
            await task
        notices = [c.args[0] for c in second.said.await_args_list if c.args]
        self.assertTrue(any("Queued" in n for n in notices), notices)

    async def test_semaphores_live_on_the_cog_instance(self):
        # Module-level asyncio primitives bind to whichever loop first awaited
        # them — which would wedge /gen after a gateway reconnect built a new
        # loop, and make these tests order-dependent.
        a, b = _make_cog(), _make_cog()
        self.assertIsNot(a._image_semaphore, b._image_semaphore)
        self.assertIsNot(a._tts_semaphore, b._tts_semaphore)

    async def test_semaphores_are_sized_from_config(self):
        # bot_commands imports the values by name at import time, so assert
        # against the module's own binding rather than patching fritz_utils.
        cog = _make_cog()
        self.assertEqual(cog._image_semaphore._value,
                         bot_commands.IMAGE_GEN_MAX_CONCURRENCY)
        self.assertEqual(cog._tts_semaphore._value,
                         bot_commands.TTS_MAX_CONCURRENCY)


class TestAppCommandErrorHandler(unittest.IsolatedAsyncioTestCase):
    """Before this existed, an out-of-range argument or any uncaught exception
    left the user staring at a spinner until Discord timed the interaction out."""

    def _interaction(self, *, done=False):
        interaction = _fake_interaction("someone")
        interaction.response.is_done = MagicMock(return_value=done)
        if done:
            interaction.response.type = discord.InteractionResponseType.deferred_channel_message
        interaction.command = MagicMock()
        interaction.command.qualified_name = "gen"
        return interaction

    async def test_invoke_error_replies_without_leaking_the_exception(self):
        interaction = self._interaction()
        err = discord.app_commands.CommandInvokeError(
            interaction.command, RuntimeError("secret internal detail"))
        await bot_commands.handle_app_command_error(interaction, err)
        interaction.response.send_message.assert_awaited_once()
        sent = interaction.response.send_message.await_args.args[0]
        self.assertNotIn("secret internal detail", sent)
        self.assertIn("did not go to plan", sent)

    async def test_reply_is_ephemeral(self):
        interaction = self._interaction()
        err = discord.app_commands.CommandInvokeError(
            interaction.command, RuntimeError("x"))
        await bot_commands.handle_app_command_error(interaction, err)
        self.assertTrue(
            interaction.response.send_message.await_args.kwargs.get("ephemeral"))

    async def test_answers_in_the_message_that_waits_once_deferred(self):
        # Using response again would raise and compound the original failure.
        interaction = self._interaction(done=True)
        err = discord.app_commands.CommandInvokeError(
            interaction.command, RuntimeError("x"))
        await bot_commands.handle_app_command_error(interaction, err)
        interaction.said.assert_awaited_once()
        interaction.response.send_message.assert_not_awaited()

    async def test_check_failure_gets_its_own_copy(self):
        interaction = self._interaction()
        await bot_commands.handle_app_command_error(
            interaction, discord.app_commands.CheckFailure("nope"))
        sent = interaction.response.send_message.await_args.args[0]
        self.assertIn("not available to you", sent)

    async def test_cog_hook_delegates_to_the_shared_handler(self):
        cog = _make_cog()
        interaction = self._interaction()
        err = discord.app_commands.CommandInvokeError(
            interaction.command, RuntimeError("x"))
        await cog.cog_app_command_error(interaction, err)
        interaction.response.send_message.assert_awaited_once()


class TestErrorsAreAnsweredOnce(unittest.IsolatedAsyncioTestCase):
    """discord.py runs a command's own handlers AND THEN tree.on_error.

    main_discord installed handle_app_command_error straight onto the tree, so
    every failure in the cog was handled twice: two error replies, two refs,
    two METRICS errors. These drive the real cog through the library's own
    dispatch sequence rather than calling one handler in isolation, because
    the bug only exists in the composition.
    """

    async def _bot_with_real_cog(self):
        from discord.ext import commands
        bot = commands.Bot(command_prefix="$", intents=discord.Intents.default())
        await bot.add_cog(_make_cog())
        bot.tree.on_error = bot_commands.handle_tree_error   # as main_discord does
        return bot

    def _interaction(self, command):
        interaction = _fake_interaction("someone")
        interaction.command = command
        return interaction

    async def _dispatch_like_the_tree(self, bot, interaction, error):
        # app_commands/tree.py `_call`, verbatim in effect. Pinned against the
        # installed library by test_library_still_calls_both_in_this_order.
        command = interaction.command
        if command is not None:
            await command._invoke_error_handlers(interaction, error)
        await bot.tree.on_error(interaction, error)

    def replies(self, interaction):
        return (interaction.response.send_message.await_count
                + interaction.said.await_count)

    async def test_a_cog_command_failure_is_answered_once(self):
        bot = await self._bot_with_real_cog()
        for path in (("health",), ("forget", "memories")):
            with self.subTest(command=" ".join(path)):
                command = bot.tree.get_command(path[0])
                for part in path[1:]:
                    command = command.get_command(part)
                interaction = self._interaction(command)
                err = discord.app_commands.CommandInvokeError(command, RuntimeError("x"))
                with patch.object(bot_commands, "fritz_error", wraps=bot_commands.fritz_error) as fe:
                    await self._dispatch_like_the_tree(bot, interaction, err)
                self.assertEqual(self.replies(interaction), 1)
                self.assertEqual(fe.call_count, 1, "the error was recorded twice")

    async def test_a_failure_outside_any_command_still_gets_the_backstop(self):
        """The case the tree handler exists for: a stale sync, no command."""
        bot = await self._bot_with_real_cog()
        interaction = self._interaction(None)
        await self._dispatch_like_the_tree(
            bot, interaction, discord.app_commands.CommandNotFound("gone", []))
        self.assertEqual(self.replies(interaction), 1)

    async def test_a_command_with_no_handler_of_its_own_gets_the_backstop(self):
        bot = await self._bot_with_real_cog()

        @discord.app_commands.command(name="bare", description="d")
        async def bare(interaction: discord.Interaction):
            pass
        bot.tree.add_command(bare)
        interaction = self._interaction(bare)
        await self._dispatch_like_the_tree(
            bot, interaction, discord.app_commands.CommandInvokeError(bare, RuntimeError("x")))
        self.assertEqual(self.replies(interaction), 1)

    def test_library_still_calls_both_in_this_order(self):
        """If discord.py ever stops double-dispatching, the replay above is
        stale and this is the test that should say so."""
        import inspect
        from discord.app_commands import tree
        src = inspect.getsource(tree.CommandTree._call)
        first = src.index("await command._invoke_error_handlers(interaction, e)")
        second = src.index("await self.on_error(interaction, e)")
        self.assertLess(first, second)

    def test_main_discord_installs_the_guarded_backstop(self):
        import pathlib
        src = (pathlib.Path(__file__).resolve().parents[1] / "main_discord.py").read_text(encoding="utf-8")
        self.assertTrue("client.tree.on_error = handle_tree_error" in src,
                        "main_discord no longer installs the guarded backstop")
        self.assertFalse("client.tree.on_error = handle_app_command_error" in src,
                         "the unguarded handler is back on the tree")


class TestEmbedsAndBounds(unittest.IsolatedAsyncioTestCase):
    async def test_health_is_ephemeral_and_an_embed(self):
        # Was public: metrics went into channel history for everyone to read.
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        await cog.health_slash.callback(cog, interaction)
        kwargs = interaction.response.send_message.await_args.kwargs
        self.assertTrue(kwargs.get("ephemeral"))
        self.assertIsInstance(kwargs.get("embed"), discord.Embed)

    async def test_about_reports_a_real_uptime(self):
        # The key is "uptime_sec", not "uptime_seconds" — the .get default
        # swallowed the miss and /about always said "0s".
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch.object(
                bot_commands, "get_health_snapshot",
                return_value={"uptime_sec": 3725, "counters": {}, "errors": {},
                              "latencies": {}, "last_error": None}):
            await cog.about_slash.callback(cog, interaction)
        embed = interaction.response.send_message.await_args.kwargs["embed"]
        uptime = [f.value for f in embed.fields if f.name == "Uptime"][0]
        self.assertNotEqual(uptime, "0s")
        self.assertIn("1h", uptime)

    async def test_help_offers_pictures_only_where_he_makes_them(self):
        cog = (await with_his_commands()).get_cog("FritzCommands")
        for lacks in (None, "I make none."):
            interaction = _fake_interaction("someone")
            with patch.object(bot_commands.image_guard, "lacking", return_value=lacks):
                await cog.help_slash.callback(cog, interaction)
            embed = interaction.response.send_message.await_args.kwargs["embed"]
            told = "\n".join(field.value for field in embed.fields)
            self.assertEqual("Image generation" in told, not lacks)
            self.assertEqual("/gen`" in told, not lacks)
            self.assertEqual("A look at the pictures you send" in told, bool(lacks))

    async def test_help_is_an_embed(self):
        cog = (await with_his_commands()).get_cog("FritzCommands")
        interaction = _fake_interaction("someone")
        await cog.help_slash.callback(cog, interaction)
        self.assertIsInstance(
            interaction.response.send_message.await_args.kwargs.get("embed"),
            discord.Embed)

    async def test_schedule_add_and_list_say_a_crons_zone(self):
        """Plan 14 PR 14: a cron's hours mean nothing without the zone they
        were made in."""
        manager = MagicMock()
        manager.add_schedule.return_value = "abc12345"
        cog = _make_cog(schedule_manager=manager)
        interaction = _fake_interaction("someone")
        with patch.object(bot_commands.fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"):
            await cog.schedule_add.callback(cog, interaction, every="0 9 * * *", prompt="hello", description=None)
        said = interaction.response.send_message.call_args.args[0]
        self.assertIn("every `0 9 * * *` (America/Chicago)", said)
        manager.list_schedules.return_value = [
            {"id": "abc", "schedule": "0 9 * * *", "description": "", "prompt": "p", "timezone": "America/Chicago"},
            {"id": "def", "schedule": "1h", "description": "", "prompt": "p", "timezone": "America/Chicago"},
        ]
        interaction = _fake_interaction("someone")
        await cog.schedule_list.callback(cog, interaction)
        names = [row.split("\n")[0] for row in written(interaction.response.send_message.await_args.kwargs["view"])[1:]]
        self.assertEqual(names, ["`abc` · every `0 9 * * *` (America/Chicago)", "`def` · every `1h`"])

    async def test_a_long_label_leaves_room_for_when_it_runs(self):
        manager = MagicMock()
        manager.list_schedules.return_value = [
            {"id": "abc", "schedule": "0 9 * * *", "description": "d" * 300, "prompt": "p",
             "timezone": "America/Argentina/ComodRivadavia"}]
        cog = _make_cog(schedule_manager=manager)
        interaction = _fake_interaction("someone")
        await cog.schedule_list.callback(cog, interaction)
        name = written(interaction.response.send_message.await_args.kwargs["view"])[1].split("\n")[0]
        self.assertEqual(len(name), 256)
        self.assertTrue(name.startswith("`abc` · every `0 9 * * *` (America/Argentina/ComodRivadavia)"))

    async def test_list_all_says_a_crons_zone(self):
        manager = MagicMock()
        manager.list_all_schedules.return_value = [
            {"id": "abc", "user_id": "discord-1", "schedule": "0 9 * * *", "description": "", "prompt": "p",
             "timezone": "America/Chicago"}]
        cog = _make_cog(schedule_manager=manager)
        with _patch_admins(root=FAKE_IDENTITY):
            interaction = _fake_interaction(ROOT_NAME)
            await cog.schedule_list_all.callback(cog, interaction)
        said = interaction.response.send_message.call_args.args[0]
        self.assertIn("every `0 9 * * *` (America/Chicago)", said)

    async def test_draw_is_range_bounded(self):
        # /draw 500 previously raised an uncaught HTTPException and the user
        # saw nothing at all. Discord now rejects it before the command runs.
        import typing
        hints = typing.get_type_hints(
            bot_commands.FritzCommands.draw_slash.callback, include_extras=True)
        transformer = hints["num_cards"]
        self.assertEqual(type(transformer).__name__, "RangeTransformer")
        self.assertEqual(transformer.min_value, 1)
        self.assertEqual(transformer.max_value, 40)

    async def test_draw_chunks_its_output(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        long_output = "card line here\n" * 400          # ~6000 chars
        with unittest.mock.patch.object(
                bot_commands, "draw_cards", return_value=long_output):
            await cog.draw_slash.callback(cog, interaction, num_cards=40)
        self.assertGreater(interaction.said.await_count, 1)
        for call in interaction.said.await_args_list:
            with self.subTest():
                self.assertLessEqual(len(call.args[0]), 2000)

    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    async def test_lore_continuations_do_not_go_to_the_channel(self):
        # channel.send posts detached messages that interleave with other
        # traffic; a follow-up keeps them attached to the interaction.
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch(
                "bot_commands.query_documents", return_value="word " * 900):
            await cog.lore_slash.callback(cog, interaction, query="q")
        self.assertGreater(interaction.said.await_count, 1)
        interaction.channel.send.assert_not_awaited()

    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    async def test_lore_drops_the_over_2000_header(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch(
                "bot_commands.query_documents", return_value="word " * 900):
            await cog.lore_slash.callback(cog, interaction, query="q")
        first = interaction.said.await_args_list[0].args[0]
        self.assertNotIn("The answer was over", first)


class TestIdentityFromSnowflake(unittest.IsolatedAsyncioTestCase):
    """The cog's single conversion point. Every slash command used to key off
    `interaction.user.name`, so a Discord rename orphaned that person's
    memories, schedules and workspace — and a Telegram user with the same
    handle shared them."""

    def test_identity_is_derived_from_the_snowflake(self):
        interaction = _fake_interaction("Nick")
        self.assertEqual(bot_commands._identity(interaction), FAKE_IDENTITY)

    def test_renaming_does_not_change_the_identity(self):
        before = bot_commands._identity(_fake_interaction("Nick"))
        after = bot_commands._identity(_fake_interaction("Someone Else Entirely"))
        self.assertEqual(before, after)

    def test_two_users_get_two_identities(self):
        a = bot_commands._identity(_fake_interaction("same_name", user_id=1))
        b = bot_commands._identity(_fake_interaction("same_name", user_id=2))
        self.assertNotEqual(a, b)

    def test_display_name_is_kept_separately(self):
        interaction = _fake_interaction("Nick")
        self.assertEqual(bot_commands._display(interaction), "Nick")

    def test_identity_records_the_alias(self):
        # Nothing else knows the human's name once the id is a snowflake.
        with unittest.mock.patch.object(bot_commands.identity_store, "record") as rec:
            bot_commands._identity(_fake_interaction("Nick"))
        rec.assert_called_once_with(FAKE_IDENTITY, "Nick", "discord")

    async def test_forget_confirm_view_is_keyed_on_the_id(self):
        # A rename between opening the dialog and pressing Confirm used to
        # lock the requester out of their own confirmation.
        view = bot_commands._ForgetConfirmView(FAKE_IDENTITY, MagicMock())
        renamed = _fake_interaction("a_completely_new_name")
        self.assertTrue(await view.interaction_check(renamed))

    async def test_forget_confirm_view_rejects_a_different_user(self):
        view = bot_commands._ForgetConfirmView(FAKE_IDENTITY, MagicMock())
        other = _fake_interaction("someone", user_id=999)
        self.assertFalse(await view.interaction_check(other))

    def test_no_colon_reaches_a_filename(self):
        # DECISIONS #5: identities land in Windows paths in several places.
        self.assertNotIn(":", bot_commands._identity(_fake_interaction("Nick")))


class TestTheDocumentsAreTheOwners(unittest.IsolatedAsyncioTestCase):
    """What the owner keeps in input/ was searched for whoever asked, in any
    server he is in, and read out to the channel."""

    async def lore(self, *, owner, shared, dm=False):
        interaction = _fake_interaction("someone")
        if dm:
            interaction.guild_id = None
        with patch.object(fritz_utils, "ROOT_USER", FAKE_IDENTITY if owner else "discord-1"), \
                patch.object(fritz_utils, "DOCUMENTS_SHARED", shared), \
                patch("bot_commands.query_documents", return_value="the will") as asked:
            cog = _make_cog()
            await cog.lore_slash.callback(cog, interaction, query="q")
        return asked.called, interaction

    async def test_nobody_elses_question_reaches_them(self):
        asked, interaction = await self.lore(owner=False, shared=False)
        self.assertFalse(asked)
        interaction.response.defer.assert_not_awaited()
        [refused] = interaction.response.send_message.await_args_list
        self.assertTrue(refused.kwargs["ephemeral"])

    async def test_the_owners_is_answered_where_nobody_else_reads_it(self):
        for owner, shared, dm, alone in ((True, False, False, True), (True, False, True, False),
                                         (True, True, False, False), (False, True, False, False)):
            with self.subTest(owner=owner, shared=shared, dm=dm):
                asked, interaction = await self.lore(owner=owner, shared=shared, dm=dm)
                self.assertTrue(asked)
                interaction.response.defer.assert_awaited_once_with(thinking=True, ephemeral=alone)
                interaction.said.assert_awaited_once_with("the will", ephemeral=alone)


class TestDeferredCommandsAlwaysAnswer(unittest.IsolatedAsyncioTestCase):
    """A deferred interaction that is never answered leaves the user
    staring at "thinking…" until Discord expires it.

    split_into_chunks returns [] for empty input, so iterating it was a silent
    no-op on an empty result — and empty is a REAL outcome for /lore, whose
    corpus may simply hold nothing on the subject. Note the obvious fix of
    `... or [text]` does not work either: Discord takes no empty message.
    """

    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    async def test_lore_with_an_empty_result_still_sends_something(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.query_documents", lambda q: ""):
            await cog.lore_slash.callback(cog, interaction, query="anything")
        interaction.said.assert_awaited_once()
        sent = interaction.said.await_args.args[0]
        self.assertTrue(sent.strip(), "a deferred command sent empty content")

    async def test_draw_with_an_empty_result_still_sends_something(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.draw_cards", lambda *a, **k: ""):
            await cog.draw_slash.callback(cog, interaction, num_cards=1)
        interaction.said.assert_awaited_once()
        sent = interaction.said.await_args.args[0]
        self.assertTrue((sent or "").strip(), "a deferred command sent empty content")

    async def test_draw_records_a_metric_like_every_other_command(self):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch("bot_commands.draw_cards", lambda *a, **k: "AS"), \
             unittest.mock.patch.object(bot_commands.METRICS, "increment") as inc:
            await cog.draw_slash.callback(cog, interaction, num_cards=1)
        self.assertIn("discord_commands.draw",
                      [c.args[0] for c in inc.call_args_list])


class TestPrivacyWorkRunsOffTheLoop(unittest.IsolatedAsyncioTestCase):
    """privacy.* touches Chroma and SQLite. Left on the event loop it freezes
    every other user's streaming for the duration of a /forget."""

    async def test_forget_memories_is_offloaded(self):
        loop_thread = threading.get_ident()
        seen = {}

        def fake_forget(user_id):
            seen["thread"] = threading.get_ident()
            return 3

        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch.object(bot_commands.privacy, "forget_memories",
                                        fake_forget):
            await cog.forget_memories_slash.callback(cog, interaction)
        self.assertNotEqual(seen["thread"], loop_thread)



class TestGuildWars2Registration(ArenaNetCase, unittest.IsolatedAsyncioTestCase):
    """plans/15-guild-wars-2.md, G4: /gw2 register, status and forget, the key
    form, _require_gw2 and /help's field. A real store of the test's own, and
    ArenaNet behind httpx.MockTransport."""

    def gw2_cog(self):
        return bot_commands.GW2Commands(MagicMock())

    async def submit(self, typed: str) -> MagicMock:
        form = bot_commands._GW2KeyForm()
        interaction = _fake_interaction("someone")
        [asked] = form.to_dict()["components"]
        form._refresh(interaction, [{"type": 18, "id": 1, "component": {     # as Discord sends it
            "type": 4, "id": 2, "custom_id": asked["component"]["custom_id"], "value": typed}}], {})
        await form.on_submit(interaction)
        return interaction

    @staticmethod
    def sent(interaction) -> list[str]:
        return ([c.args[0] for c in interaction.response.send_message.await_args_list]
                + [c.args[0] for c in interaction.said.await_args_list])

    async def test_the_group_and_its_form(self):
        # async: discord.py builds a form only inside a running loop.
        cog = self.gw2_cog()
        self.assertEqual(cog.gw2.name, "gw2")
        self.assertIn("/gw2 register", cog.gw2.description)
        self.assertEqual({c.name for c in cog.gw2.commands},
                         {"register", "status", "forget", "account", "characters", "equip", "masteries", "vault",
                          "unlocks", "wallet", "find", "price", "exchange",     # the data commands: G7
                          "legendary", "goal",                                  # plans/16, L2 and L5
                          "achievements", "today",                              # plans/21, A2 and A3
                          "tradingpost"})                                       # plans/21, A5
        for command in (cog.gw2, *cog.gw2.commands):
            self.assertLessEqual(len(command.description), 100)
        form = bot_commands._GW2KeyForm()
        [asked] = form.to_dict()["components"]
        self.assertEqual((asked["type"], asked["component"]["type"]), (18, 4), "a text field in a Label")
        self.assertIsNone(asked["component"].get("label"))
        self.assertIn("only its last four characters", asked["description"])
        self.assertEqual((asked["component"]["min_length"], asked["component"]["max_length"]), (72, 100))
        self.assertLessEqual(len(asked["label"]), 45)
        self.assertLessEqual(len(asked["description"]), 100)
        self.assertLessEqual(len(form.title), 45)

    async def test_the_form_does_not_wait_forever(self):
        """discord.py keeps a form until it is sent, stopped or timed out:
        never, by default, for a form closed unsent or one whose submit
        failed, typed key and all."""
        form = bot_commands._GW2KeyForm()
        self.assertEqual(form.timeout, bot_commands._GW2_FORM_TIMEOUT_S)
        self.assertLessEqual(form.timeout, 15 * 60)
        interaction = _fake_interaction("someone")
        self.assertFalse(form.is_finished())
        with self.assertLogs("bot_commands", "WARNING") as logs:
            await form.on_error(interaction, OSError("C:\\fritz.db"))
        self.assertTrue(form.is_finished())
        self.assertEqual([r.getMessage() for r in logs.records], ["the GW2 key form failed: OSError"])
        self.assertEqual(self.sent(interaction), [bot_commands._GW2_FAILED])

    async def test_register_opens_the_form_as_its_first_response(self):
        cog = self.gw2_cog()
        interaction = _fake_interaction("someone")
        await cog.gw2_register.callback(cog, interaction)
        [call] = interaction.response.send_modal.await_args_list
        self.assertIsInstance(call.args[0], bot_commands._GW2KeyForm)
        interaction.response.defer.assert_not_awaited()
        interaction.response.send_message.assert_not_awaited()

    async def test_a_key_end_to_end(self):
        """Its white space dropped; a 400 asked again once; the missing
        permissions named; the account's name safe for markdown; and the key
        in nothing sent, nothing logged."""
        self.answer("/v2/tokeninfo", _refused(400, "invalid key"), _tokeninfo(("account", "wallet")))
        self.answer("/v2/account", _account(name="Zo_jja.1234"))
        records = []
        handler = logging.Handler(logging.DEBUG)
        handler.emit = records.append
        logging.getLogger().addHandler(handler)
        self.addCleanup(logging.getLogger().removeHandler, handler)
        interaction = await self.submit(f"  {_KEY.replace('-', ' -')} \n")
        interaction.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        [said] = self.sent(interaction)
        self.assertIs(interaction.said.await_args.kwargs["ephemeral"], True)
        self.assertIn("I have your key for Zo\\_jja.1234, ending in E8F9.", said)
        self.assertIn("It lacks characters (your characters), inventories", said)
        self.assertIn("register it with /gw2 register.", said)
        self.assertEqual(self.asked("/v2/tokeninfo"), 2)
        self.assertEqual(gw2_store.key_for(FAKE_IDENTITY), _KEY)
        for text in [said] + [r.getMessage() for r in records]:
            self.assertNotIn(_KEY[:36].lower(), text.lower())

    async def test_a_bad_key_asks_nobody_and_keeps_nothing(self):
        for typed in ("x" * 72, _KEY[:-1] + "G", f"{_KEY} {_KEY}"):
            with self.subTest(typed=typed):
                interaction = await self.submit(typed)
                interaction.response.send_message.assert_awaited_once_with(
                    bot_commands._GW2_NOT_A_KEY, ephemeral=True)
                interaction.response.defer.assert_not_awaited()
        self.assertEqual((self.requests, self.tables()), ([], set()))

    async def test_a_refusal_is_said_in_its_own_words(self):
        self.answer("/v2/tokeninfo", _tokeninfo(("wallet",)))
        interaction = await self.submit(_KEY)
        self.assertEqual(self.sent(interaction), [gw2_store.NoAccountPermission.words])
        self.assertEqual(self.tables(), set())

    async def test_anything_else_is_said_in_fixed_words(self):
        def broken(typed_id, key):
            raise OSError(f"C:\\fritz\\fritz.db {key}")
        with patch.object(gw2_store, "register", broken), \
                self.assertLogs("bot_commands", "WARNING") as logs:
            interaction = await self.submit(_KEY)
        self.assertEqual(self.sent(interaction), [bot_commands._GW2_FAILED])
        self.assertEqual([r.getMessage() for r in logs.records], ["a GW2 registration failed: OSError"])

    async def test_status_resolves_the_caller_once(self):
        cog = self.gw2_cog()
        interaction = _fake_interaction("someone")
        await cog.gw2_status.callback(cog, interaction)
        self.assertEqual(self.sent(interaction),
                         ["I hold no Guild Wars 2 key of yours. /gw2 register gives me one."])
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.save(typed=FAKE_IDENTITY)                   # kept for discord-9
            interaction = _fake_interaction("someone")
            await cog.gw2_status.callback(cog, interaction)
        interaction.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        [said] = self.sent(interaction)
        self.assertIn("Your key for Zojja.1234, ending in E8F9", said)
        self.assertNotIn("no longer", said)
        self.assertNotIn(_KEY[:36], said)

    async def test_status_shows_a_key_kept_under_another_id(self):
        self.save(typed=FAKE_IDENTITY)                       # before the link
        cog = self.gw2_cog()
        interaction = _fake_interaction("someone")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {FAKE_IDENTITY: "discord-9"}):
            await cog.gw2_status.callback(cog, interaction)
        [said] = self.sent(interaction)
        self.assertIn("ending in E8F9", said)
        self.assertIn("I can no longer use it.", said)

    async def test_status_puts_a_key_refused_for_a_day_to_arenanet_again(self):
        """G5: asked for its status, a key rejected after a day of
        ArenaNet's refusals is put to it once more, as the resolved id's."""
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.save(typed=FAKE_IDENTITY)                   # kept for discord-9
            conn = sqlite3.connect(self.db)
            conn.execute("UPDATE gw2_keys SET status = 'rejected', fail_count = 5, "
                         "first_fail_at = '2026-12-01T00:00:00+00:00'")
            conn.commit()
            conn.close()
            cog = self.gw2_cog()
            self.answer("/v2/tokeninfo", _refused(400, "invalid key"))
            interaction = _fake_interaction("someone")
            await cog.gw2_status.callback(cog, interaction)
            [said] = self.sent(interaction)
            self.assertIn("ArenaNet has refused it since 2026-12-01.", said)
            self.assertIn("I can no longer use it.", said)
            self.answer("/v2/tokeninfo", _tokeninfo())
            interaction = _fake_interaction("someone")
            await cog.gw2_status.callback(cog, interaction)
            [said] = self.sent(interaction)
            self.assertTrue(said.startswith(gw2_store.TAKEN_BACK + "\nYour key for Zojja.1234"), said)
            self.assertTrue(gw2_store.usable(gw2_store.status("discord-9")))
        self.assertEqual(self.asked("/v2/tokeninfo"), 2)
        self.assertNotIn(_KEY[:36], said)

    async def test_forget_passes_the_id_as_presented(self):
        self.save(typed="discord-9")
        asked = []
        real = gw2_store.forget
        cog = self.gw2_cog()
        interaction = _fake_interaction("someone")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {FAKE_IDENTITY: "discord-9"}), \
                patch.object(gw2_store, "forget", lambda typed: asked.append(typed) or real(typed)):
            await cog.gw2_forget.callback(cog, interaction)
        self.assertEqual(asked, [FAKE_IDENTITY])
        [said] = self.sent(interaction)
        self.assertTrue(said.startswith("I have deleted your Guild Wars 2 key."), said)
        self.assertIsNone(gw2_store.status("discord-9"))

    def require(self):
        """The gate, which sends nothing itself: (row, [why not])."""
        interaction = _fake_interaction("someone")
        row, why = bot_commands._gw2_gate(interaction)
        self.assertEqual(self.sent(interaction), [])
        return row, [why] if why else []

    def test_the_gate_through_a_link(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.save(typed=FAKE_IDENTITY)                   # kept for discord-9
            row, said = self.require()
        self.assertEqual((row.user_id, said), ("discord-9", []))
        # The link gone, the key is the id as typed's alone (status_of):
        # one it can no longer use, never "register first".
        row, said = self.require()
        self.assertIsNone(row)
        self.assertEqual(said, ["I can no longer use your key. Register it again, or a new one, "
                                "with /gw2 register."])
        gw2_store.forget(FAKE_IDENTITY)
        self.assertEqual(self.require(), (None, ["Register your key first with /gw2 register."]))

    def test_the_gate_refuses_a_key_it_cannot_use(self):
        self.save(typed=FAKE_IDENTITY)
        with patch.object(gw2_store.secret_box, "current_id", return_value="another"):
            row, said = self.require()
        self.assertIsNone(row)
        self.assertEqual(said, ["I can no longer use your key. Register it again, or a new one, "
                                "with /gw2 register."])
        with patch.object(gw2_store, "status", side_effect=sqlite3.OperationalError("locked")):
            row, said = self.require()
        self.assertEqual((row, said), (None, ["I could not look for your key just now. Try again shortly."]))

    async def help_fields(self) -> list[str]:
        cog = (await with_his_commands()).get_cog("FritzCommands")
        interaction = _fake_interaction("someone")
        await cog.help_slash.callback(cog, interaction)
        embed = interaction.response.send_message.await_args.kwargs["embed"]
        return [field.name for field in embed.fields]

    async def test_help_names_it_only_to_somebody_with_a_key(self):
        everybody = await self.help_fields()
        self.assertNotIn("Guild Wars 2", everybody)
        with patch.dict(fritz_utils.IDENTITY_LINKS, _CHAIN):
            self.save(typed=FAKE_IDENTITY)                   # kept for discord-9
            self.assertEqual(await self.help_fields(), everybody + ["Guild Wars 2"])
            asked = []
            with patch.object(fritz_utils, "GW2_ENABLED", False), \
                    patch.object(gw2_store, "held", lambda typed: asked.append(typed)):
                self.assertEqual(await self.help_fields(), everybody)
            self.assertEqual(asked, [])
        # The link gone, the key is still under the id as typed: theirs to
        # see with /gw2 status and delete with /gw2 forget.
        self.assertEqual(await self.help_fields(), everybody + ["Guild Wars 2"])

    async def test_help_does_not_wait_on_a_full_pool(self):
        self.save(typed=FAKE_IDENTITY)
        release = threading.Event()
        self.addCleanup(release.set)
        real = gw2_store.held

        def stuck(typed):
            release.wait(10)
            return real(typed)

        started = time.monotonic()
        with patch.object(gw2_store, "held", stuck), patch.object(bot_commands, "_GW2_HELD_WAIT_S", 0.05):
            fields = await self.help_fields()
        self.assertLess(time.monotonic() - started, 2)
        self.assertNotIn("Guild Wars 2", fields)


if __name__ == "__main__":
    unittest.main()


@_paints
class TestMetricsMeasureTheRightThing(unittest.IsolatedAsyncioTestCase):
    """These bugs produce plausible-but-wrong numbers, which is worse than no
    numbers: nothing fails, the dashboard just quietly lies."""

    async def test_gen_failure_is_recorded_once_not_twice(self):
        """METRICS.time_block records the exception and re-raises; the except
        block then routed it through fritz_error, which recorded it again."""
        cog = _make_cog()
        interaction = _fake_interaction("someone")

        def boom(prompt):
            raise RuntimeError("gpu on fire")

        with unittest.mock.patch("image_generator.generate_image", boom), \
             unittest.mock.patch.object(bot_commands.METRICS, "record_error") as rec:
            await cog.gen_slash.callback(cog, interaction, prompt="a cat")
        gen_errors = [c for c in rec.call_args_list
                      if c.args and c.args[0] == "discord_commands.gen"]
        self.assertEqual(len(gen_errors), 1,
                         f"recorded {len(gen_errors)} times, expected 1")

    async def test_gen_latency_excludes_time_spent_queuing(self):
        """With IMAGE_GEN_MAX_CONCURRENCY=1 a queued /gen used to report the
        other render's duration as its own."""
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        recorded = {}

        def fake_latency(name, seconds):
            recorded.setdefault(name, []).append(seconds)

        # Hold the semaphore so the command has to wait for it.
        await cog._image_semaphore.acquire()

        async def release_soon():
            await asyncio.sleep(0.15)
            cog._image_semaphore.release()

        with unittest.mock.patch("image_generator.generate_image", lambda p: __file__), \
             unittest.mock.patch.object(bot_commands.METRICS, "record_latency",
                                        fake_latency):
            await asyncio.gather(
                cog.gen_slash.callback(cog, interaction, prompt="a cat"),
                release_soon(),
            )

        work = recorded.get("discord_commands.gen", [None])[0]
        queue = recorded.get("discord_commands.gen.queue", [None])[0]
        self.assertIsNotNone(work, "work latency was not recorded")
        self.assertIsNotNone(queue, "queue latency was not recorded")
        # The wait was ~0.15s; the render is a no-op lambda.
        self.assertGreater(queue, 0.05, "queue time was not measured")
        self.assertLess(work, 0.05, "work latency still includes the queue wait")


class TestTheDestructiveCommandsAreAcknowledgedFirst(unittest.IsolatedAsyncioTestCase):
    """Each of these did its store work BEFORE making any response, so it could
    pass Discord's three-second deadline with the data already gone - and an
    expired token makes the reply fail, telling someone their deletion did not
    happen when it had. /voice, /gen and /lore already deferred.
    """

    SLASH = (
        ("forget_memories_slash", "forget_memories", ("user_id",)),
        ("forget_conversation_slash", "forget_conversation", ("user_id",)),
        ("forget_schedules_slash", "forget_schedules", ("user_id", "manager")),
    )

    async def _run(self, command: str, target: str, returns=3):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch.object(bot_commands.privacy, target,
                                        MagicMock(return_value=returns)) as store:
            with unittest.mock.patch.object(bot_commands, "audit_log"):
                await getattr(cog, command).callback(cog, interaction)
        return interaction, store

    async def test_the_interaction_is_deferred_before_the_store_is_touched(self):
        for command, target, _args in self.SLASH:
            with self.subTest(command=command):
                interaction, store = await self._run(command, target)
                interaction.response.defer.assert_awaited_once()
                self.assertTrue(store.called, "the store was never called")

    async def test_the_outcome_is_reported_in_the_message_that_waits(self):
        """response.send_message raises InteractionResponded once deferred."""
        for command, target, _args in self.SLASH:
            with self.subTest(command=command):
                interaction, _store = await self._run(command, target)
                interaction.said.assert_awaited_once()
                interaction.response.send_message.assert_not_awaited()
                said = interaction.said.await_args.args[0]
                self.assertIn("3", said)

    async def test_the_reply_stays_ephemeral(self):
        """It names what Fritz has stored about the person."""
        for command, target, _args in self.SLASH:
            with self.subTest(command=command):
                interaction, _store = await self._run(command, target)
                self.assertIs(interaction.response.defer.await_args.kwargs["ephemeral"], True)
                self.assertIs(interaction.said.await_args.kwargs["ephemeral"], True)


class TestForgetAllAndGuildWars2(unittest.IsolatedAsyncioTestCase):
    """plans/15-guild-wars-2.md, G3: /forget all names a Guild Wars 2 key only
    to somebody who registered one, and says deleting it is not revoking it."""

    RESULT = {"memories": 0, "conversation_rows": 0, "schedules": 0, "workspace_dropped": False,
              "alias_dropped": False, "relays": 0, "gw2_key_dropped": False, "failed": []}

    def test_the_report_names_it_only_when_it_went(self):
        for value in (False, None, "yes", 1):
            with self.subTest(value=value):
                self.assertNotIn("Guild Wars", bot_commands._forget_all_report(dict(self.RESULT, gw2_key_dropped=value)))
        without = dict(self.RESULT)
        del without["gw2_key_dropped"]
        self.assertNotIn("Guild Wars", bot_commands._forget_all_report(without))
        report = bot_commands._forget_all_report(dict(self.RESULT, gw2_key_dropped=True))
        self.assertIn("• your Guild Wars 2 key: forgotten. Only deleting it at "
                      "account.arena.net/applications revokes it.\n", report)
        self.assertTrue(report.startswith("✅ Removed:"))
        self.assertNotIn("journal", report)
        traced = bot_commands._forget_all_report(dict(self.RESULT, gw2_key_dropped=True, gw2_key_trace=True))
        self.assertIn("revokes it. A trace of it may stay in my database files for a while, until SQLite "
                      "next copies its journal back into them.\n", traced)

    def test_a_refusal_is_named_as_a_maybe(self):
        report = bot_commands._forget_all_report(dict(self.RESULT, failed=["forget_gw2"]))
        self.assertIn("• your Guild Wars 2 key, if I hold one: could NOT be removed\n", report)
        self.assertIn("Partly removed", report)
        self.assertNotIn("forgotten.", report)

    async def prompt(self, held):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with patch.object(bot_commands.gw2_store, "held", held):
            await cog.forget_all_slash.callback(cog, interaction)
        return interaction.response.send_message.await_args.args[0]

    async def test_the_warning_names_it_only_to_a_holder(self):
        asked = []
        with patch.dict(fritz_utils.IDENTITY_LINKS, {FAKE_IDENTITY: "discord-9"}):
            said = await self.prompt(lambda user_id: asked.append(user_id) or True)
        self.assertEqual(asked, [FAKE_IDENTITY])                      # as presented, unresolved
        self.assertIn(bot_commands._GW2_HELD, said)
        self.assertIn("account.arena.net/applications", said)
        self.assertLess(said.index("I cannot unsend it"), said.index("Guild Wars 2"))
        self.assertLess(said.index("Guild Wars 2"), said.index("Click **Confirm**"))
        self.assertNotIn("Guild Wars", await self.prompt(lambda user_id: False))

    async def test_all_of_it_fits_in_one_message(self):
        """At its longest: a key, copies of both kinds, and everything refused.
        Discord refuses one over 2000 characters, and nothing would be said."""
        both = bot_commands.traces.Copies([r"C:\x"], [r"C:\y"])
        # A command he names is longer once it can be pressed (</relay forget-blocks:id>).
        room = 60
        with patch.object(bot_commands.traces, "copies", return_value=both):
            said = await self.prompt(lambda user_id: 1 / 0)
            told = bot_commands._forget_all_report(dict(self.RESULT, gw2_key_dropped=True, gw2_key_trace=True, pictures=12345,
                                                        failed=[f"forget_{x}" for x in ("memories", "conversation", "schedules",
                                                                                        "workspace", "alias", "relay", "pictures", "deck")]))
        for text in (said, told):
            self.assertIn("for up to a day more", text)
            self.assertIn("Kept as well: the copies of my database", text)
            self.assertLess(len(text), 2000 - room)

    def test_a_deck_of_cards_is_named_to_whoever_had_one(self):
        self.assertNotIn("cards", bot_commands._forget_all_report(dict(self.RESULT, deck_dropped=False)))
        self.assertIn("• your deck of cards: thrown away\n", bot_commands._forget_all_report(dict(self.RESULT, deck_dropped=True)))
        self.assertIn("• your deck of cards, if you have one: could NOT be removed\n",
                      bot_commands._forget_all_report(dict(self.RESULT, failed=["forget_deck"])))

    async def test_a_warning_that_cannot_look_names_it_as_a_maybe(self):
        def broken(user_id):
            raise OSError("disk")
        said = await self.prompt(broken)
        self.assertIn(bot_commands._GW2_MAYBE, said)
        self.assertIn("if I hold one", said)

    async def test_a_full_pool_does_not_hold_up_the_first_response(self):
        """The prompt is the interaction's first response, due in three
        seconds, and the pool held() waits on can be full of model turns."""
        release = threading.Event()
        self.addCleanup(release.set)

        def stuck(user_id):
            release.wait(10)
            return True

        started = time.monotonic()
        with patch.object(bot_commands, "_GW2_HELD_WAIT_S", 0.05):
            said = await self.prompt(stuck)
        self.assertLess(time.monotonic() - started, 2)
        self.assertIn(bot_commands._GW2_MAYBE, said)
        self.assertLess(bot_commands._GW2_HELD_WAIT_S, 3)

    def test_the_description_fits_and_names_gw2_only_when_on(self):
        off, on = bot_commands._forget_all_description(False), bot_commands._forget_all_description(True)
        self.assertEqual(off, "Delete your memories, conversation, schedules, workspace and relays "
                              "(blocks are kept)")
        self.assertNotIn("GW2", off)
        self.assertIn("GW2 key", on)
        for text in (off, on):
            self.assertLessEqual(len(text), 100, text)
        command = next(c for c in FritzCommands.forget.commands if c.name == "all")
        self.assertEqual(command.description, bot_commands._forget_all_description(fritz_utils.GW2_ENABLED))
        self.assertEqual(command.description, off)                    # conftest pins GW2_ENABLED off


class TestForgetAllAnswersThePressItWasGiven(unittest.IsolatedAsyncioTestCase):
    """The longest of them: Chroma deletes, checkpoint rows, the workspace
    drop, the alias drop and the relay purge."""

    RESULT = {"memories": 3, "conversation_rows": 1, "schedules": 2,
              "workspace_dropped": True, "alias_dropped": True, "relays": 0,
              "relay_bodies_scrubbed": 0, "gw2_key_dropped": False}

    def _view(self):
        view = bot_commands._ForgetConfirmView(FAKE_IDENTITY, MagicMock())
        return view, _fake_interaction("someone")

    async def _press(self, result=None, raises=None):
        view, interaction = self._view()
        store = MagicMock(side_effect=raises) if raises else MagicMock(
            return_value=result or self.RESULT)
        with unittest.mock.patch.object(bot_commands.privacy, "forget_all", store):
            with unittest.mock.patch.object(bot_commands, "audit_log") as audit:
                await view.confirm.callback(interaction)
        return view, interaction, audit

    async def test_the_press_is_acknowledged_before_the_deletion(self):
        _view, interaction, _audit = await self._press()
        interaction.response.defer.assert_awaited_once()

    async def test_the_report_edits_the_original_message(self):
        _view, interaction, _audit = await self._press()
        interaction.edit_original_response.assert_awaited_once()
        kwargs = interaction.edit_original_response.await_args.kwargs
        self.assertIsNone(kwargs["view"], "the buttons were left on screen")
        self.assertIn("3", kwargs["content"])

    async def test_the_timeout_cannot_fire_mid_deletion(self):
        """on_timeout says "Nothing was deleted", which would be a lie while
        forget_all is running. stop() therefore happens before the work, not
        after - the opposite of the relay's unblock-all view, whose timeout
        copy stays true."""
        view, interaction = self._view()
        stopped_before = {}

        def slow_forget(*_args):
            stopped_before["value"] = view.is_finished()
            return self.RESULT

        with unittest.mock.patch.object(bot_commands.privacy, "forget_all", slow_forget):
            with unittest.mock.patch.object(bot_commands, "audit_log"):
                await view.confirm.callback(interaction)
        self.assertTrue(stopped_before.get("value"),
                        "the 30-second timeout was still live during the deletion")

    async def test_a_failure_says_so_and_withdraws_the_buttons(self):
        _view, interaction, audit = await self._press(raises=RuntimeError("chroma is down"))
        audit.assert_not_called()
        kwargs = interaction.edit_original_response.await_args.kwargs
        self.assertIsNone(kwargs["view"])
        self.assertIn("could not complete", kwargs["content"])

    async def test_a_failure_does_not_claim_what_was_removed(self):
        """Reporting partial counts after a failure would be a guess. The copy
        says it will not guess, and this is what holds it to that."""
        _view, interaction, _audit = await self._press(raises=RuntimeError("boom"))
        said = interaction.edit_original_response.await_args.kwargs["content"]
        for misleading in ("Removed", "Cleared", "Cancelled"):
            self.assertNotIn(misleading, said)

    async def test_an_unreportable_outcome_is_logged_not_raised(self):
        """The press is already answered by the defer; a failed edit must not
        turn into an unhandled exception in a button callback."""
        view, interaction = self._view()
        interaction.edit_original_response = AsyncMock(
            side_effect=RuntimeError("token expired"))
        with unittest.mock.patch.object(bot_commands.privacy, "forget_all",
                                        MagicMock(return_value=self.RESULT)):
            with unittest.mock.patch.object(bot_commands, "audit_log"):
                await view.confirm.callback(interaction)   # must not raise


class TestARefusedForgetIsNotRecordedAsADeletion(unittest.IsolatedAsyncioTestCase):
    """privacy.py raises now instead of returning 0, so these three have
    something to report. Two things must not happen: the success copy, and an
    audit line - the audit log is the record of what was deleted, and an entry
    for a deletion that never happened is worse than no entry."""

    SLASH = (
        ("forget_memories_slash", "forget_memories", "memories"),
        ("forget_conversation_slash", "forget_conversation", "conversation"),
        ("forget_schedules_slash", "forget_schedules", "schedules"),
    )

    async def _refuse(self, command: str, target: str):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        broken = MagicMock(side_effect=privacy.PrivacyOperationFailed(
            target, RuntimeError("store is down")))
        with unittest.mock.patch.object(bot_commands.privacy, target, broken):
            with unittest.mock.patch.object(bot_commands, "audit_log") as audit:
                await getattr(cog, command).callback(cog, interaction)
        return interaction, audit

    async def test_the_person_is_told_it_failed(self):
        for command, target, _scope in self.SLASH:
            with self.subTest(command=command):
                interaction, _audit = await self._refuse(command, target)
                said = interaction.said.await_args.args[0]
                self.assertIn("could not complete", said)
                for success in ("Removed", "Cleared", "Cancelled"):
                    self.assertNotIn(success, said)

    async def test_no_audit_line_claims_a_deletion(self):
        for command, target, _scope in self.SLASH:
            with self.subTest(command=command):
                _interaction, audit = await self._refuse(command, target)
                audit.assert_not_called()

    async def test_the_reply_is_still_ephemeral(self):
        for command, target, _scope in self.SLASH:
            with self.subTest(command=command):
                interaction, _audit = await self._refuse(command, target)
                self.assertIs(
                    interaction.said.await_args.kwargs["ephemeral"], True)

    async def test_a_successful_run_still_records_one(self):
        """The other side of it: the audit line must not have been lost."""
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch.object(bot_commands.privacy, "forget_memories",
                                        MagicMock(return_value=4)):
            with unittest.mock.patch.object(bot_commands, "audit_log") as audit:
                await cog.forget_memories_slash.callback(cog, interaction)
        audit.assert_called_once()
        self.assertEqual(audit.call_args.kwargs["removed"], 4)
        self.assertEqual(audit.call_args.kwargs["scope"], "memories")


class TestAnIncompleteExportSaysSo(unittest.IsolatedAsyncioTestCase):
    """An export that silently omits a section is worse than a partial one:
    somebody checking what is held about them reads the absence as the answer.
    """

    COMPLETE = {"user_id": "discord-1", "display_name": "Nick", "memories": [],
                "schedules": [], "conversation_checkpoint_count": 0,
                "workspace_path": None, "relays": {}, "failed": []}

    async def test_their_workspace_is_in_it_and_where_it_is_for_admins_alone(self):
        kept = dict(self.COMPLETE, workspace_path="C:\\Users\\somebody\\workspaces\\discord-424242")
        with _patch_admins():
            theirs = json.loads((await self._export(dict(kept))).kwargs["file"].fp.read())
        self.assertEqual(theirs, dict(kept, workspace_path="a folder of your own on the PC I run on"))
        with _patch_admins(root=FAKE_IDENTITY):
            self.assertEqual(json.loads((await self._export(dict(kept))).kwargs["file"].fp.read()), kept)
        with _patch_admins():
            none = json.loads((await self._export(dict(self.COMPLETE))).kwargs["file"].fp.read())
        self.assertIsNone(none["workspace_path"])

    async def _export(self, data):
        cog = _make_cog()
        interaction = _fake_interaction("someone")
        with unittest.mock.patch.object(bot_commands.privacy, "export_user_data",
                                        MagicMock(return_value=data)):
            with unittest.mock.patch.object(bot_commands, "audit_log"):
                await cog.export_slash.callback(cog, interaction)
        return interaction.said.await_args

    async def test_a_section_that_could_not_be_read_is_named(self):
        sent = await self._export(dict(self.COMPLETE, failed=["export_memories"]))
        note = sent.args[0]
        self.assertIn("Incomplete", note)
        self.assertIn("export_memories", note)
        self.assertIn("missing, not empty", note)

    async def test_every_failed_section_is_named(self):
        sent = await self._export(dict(self.COMPLETE,
                                       failed=["export_memories", "export_relay"]))
        for section in ("export_memories", "export_relay"):
            self.assertIn(section, sent.args[0])

    async def test_a_complete_export_says_nothing_about_failures(self):
        sent = await self._export(self.COMPLETE)
        self.assertNotIn("Incomplete", sent.args[0])
        self.assertIn("nothing was sent to a third party", sent.args[0])

    async def test_the_file_is_still_attached_either_way(self):
        """What was read is still worth having."""
        for failed in ([], ["export_memories"]):
            with self.subTest(failed=failed):
                sent = await self._export(dict(self.COMPLETE, failed=failed))
                self.assertIsNotNone(sent.kwargs.get("file"))
                self.assertIs(sent.kwargs["ephemeral"], True)
