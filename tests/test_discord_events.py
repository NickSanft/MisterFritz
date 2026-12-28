"""Tests for the events he proposes for a server's calendar (discord_events.py;
plan 23, R34): on discord.py's own server, channels, messages and buttons, down
to what Discord is sent, with Discord itself stood in for. And for his tool."""
import asyncio
import base64
import copy
import datetime
import io
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

import agent_tools
import discord_events
import discord_here
import discord_pictures
import discord_reading
import fritz_utils
import google_mcp
import main_discord
import mister_fritz
from tests.test_discord_client import CHANNEL, FRITZ, HIS_ROLE
from tests.test_discord_polls import ANN, BOB, MOD, MODERATORS, NOT_FOUND, STEWARD, PollCase, _Agent, _who
from tests.test_discord_replies import SERVER, Asked
from tests.test_mister_fritz import _ScriptedModel

BRIDGE, CABIN, PROPOSAL, EVENT = 6161, 6262, 7171, 8181
MAY = discord.Permissions(view_channel=True, send_messages=True, read_message_history=True, embed_links=True, connect=True,
                          create_events=True)
URL = f"https://discord.com/events/{SERVER}/{EVENT}"
REFUSES = discord.Forbidden(MagicMock(status=403, reason="Forbidden"), {"code": 50013, "message": "Missing Permissions"})
FULL = discord.HTTPException(MagicMock(status=400, reason="Bad Request"), {"code": 30038, "message": "Too many events"})
UNWELL = discord.DiscordServerError(MagicMock(status=503, reason="Unavailable"), None)
FRIDAY = datetime.datetime(2126, 12, 27, 2, 0, tzinfo=datetime.timezone.utc)        # 20:00 on the 26th in Chicago
AT = int(FRIDAY.timestamp())
WHEN = f"<t:{AT}:F> (<t:{AT}:R>)"


def _without(**what) -> discord.Permissions:
    may = discord.Permissions(MAY.value)
    may.update(**dict.fromkeys(what, False))
    return may


class EventCase(PollCase):
    """The server of the polls' tests, with two voice channels, of which Ann
    and Bob don't see the second. A message there is kept as Discord does."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.events, self.told, self.at_once, self.original = {}, [], [], {}
        for name in ("create_guild_scheduled_event", "get_scheduled_event", "edit_scheduled_event", "delete_scheduled_event"):
            setattr(self.http, name, AsyncMock(side_effect=getattr(self, name)))
        for where, value in (("discord.webhook.async_.AsyncWebhookAdapter.request", self.request), ("fritz_utils.SCHEDULE_TIMEZONE", "America/Chicago")):
            patched = patch(where, value)
            patched.start()
            self.addCleanup(patched.stop)
        discord_events.install(self.bot)
        discord_events._made.clear()

    def server(self, his=MAY, everyones=MAY, bridge=()) -> discord.TextChannel:
        channel = super().server(his, everyones)
        channel.guild.get_role(MODERATORS)._permissions |= discord.Permissions(manage_events=True).value
        hidden = [{"id": str(SERVER), "type": 0, "allow": "0", "deny": str(discord.Permissions(view_channel=True).value)}]
        for number, name, overwrites in ((BRIDGE, "🎮 The Bridge", list(bridge)), (CABIN, "Cabin", hidden)):
            channel.guild._add_channel(discord.VoiceChannel(state=self.bot._connection, guild=channel.guild, data={
                "id": str(number), "type": 2, "name": name, "position": 0, "permission_overwrites": overwrites, "bitrate": 64000,
                "user_limit": 0}))
        return channel

    # Discord's end.

    async def send_message(self, _, *, params):
        payload = params.payload or json.loads(params.multipart[0]["value"])        # the second, with a file
        self.did.append(("send", payload))
        self.carried = [file.fp.read() for file in params.files or ()]
        self.there[PROPOSAL] = {**self.his(PROPOSAL), **{name: copy.deepcopy(payload.get(name)) for name in ("content", "embeds", "components")}}
        return self.there[PROPOSAL]

    def his(self, number) -> dict:
        return {"id": str(number), "channel_id": str(CHANNEL), "content": "", "type": 0, "tts": False, "author": _who(FRITZ),
                "timestamp": "2026-12-22T12:00:00+00:00", "edited_timestamp": None, "mention_everyone": False, "mentions": [],
                "mention_roles": [], "attachments": [], "embeds": [], "components": [], "pinned": False}

    async def create_guild_scheduled_event(self, guild_id, *, reason, **payload):
        self.assertEqual(guild_id, SERVER)
        self.did.append(("create", payload, reason))
        self.events[EVENT] = {**payload, "id": str(EVENT), "guild_id": str(SERVER), "status": 1}
        return self.events[EVENT]

    async def get_scheduled_event(self, guild_id, number, with_user_count):
        if number not in self.events:
            raise NOT_FOUND
        return self.events[number]

    async def edit_scheduled_event(self, guild_id, number, *, reason=None, **payload):
        self.did.append(("edit", number, payload, reason))
        self.events[number].update(payload)
        return self.events[number]

    async def delete_scheduled_event(self, guild_id, number, *, reason=None):
        self.did.append(("delete", number, reason))
        del self.events[number]

    async def request(self, route, session, *, payload=None, multipart=None, **_):
        """What is said to a press: `told` has what whoever pressed alone
        sees. `original` has, by its token, what Discord means by @original:
        the message it was on, unless it was answered with another."""
        sent = payload or json.loads(multipart[0]["value"])
        path = route.url.split("?")[0].split("/")
        token = next(part for part in path if part in self.original)
        asked, on = f"{route.method} {path[-1]}", self.original[token]
        data = sent.get("data") or {}
        if asked == "POST callback":
            if sent["type"] == 4:
                self.assertTrue(data["flags"] & 64, "for them alone")
                self.told.append((data["content"], data.get("components") or None))
                self.original[token] = 99
            elif sent["type"] == 7:
                self.there[on].update(data)
            return {"interaction": {"id": "1", "type": 3, "response_message_loading": False, "response_message_ephemeral": False,
                                    "response_message_id": str(self.original[token])}}
        if self.at_once:
            raise self.at_once.pop()
        if asked == "PATCH @original" and on == PROPOSAL:
            self.there[PROPOSAL].update(sent)
        elif asked == "PATCH @original":
            self.told.append((sent["content"], sent["components"] or None))
        else:
            self.assertEqual((asked, sent["flags"] & 64), (f"POST {token}", 64))
            self.told.append((sent["content"], sent.get("components") or None))
        return self.his(99)

    # Theirs.

    def here(self, who=ANN, channel=None, webhook=False) -> discord_events.Here:
        return discord_events.Here(super().here(who, channel, webhook)._asked, asyncio.get_running_loop())

    async def propose(self, name="The raid", start="2126-12-26 20:00", where="", hours=None, about="", **by) -> str:
        return await asyncio.to_thread(self.here(**by).propose, name, start, where, hours, about)

    def buttons(self, components=None) -> dict[str, str]:
        rows = self.there[PROPOSAL]["components"] if components is None else components
        return {button["label"]: button["custom_id"] for row in rows or () for button in row["components"]}

    async def press(self, *labels, who=ANN, on=PROPOSAL, buttons=None, message=None):
        """Those buttons, one right after the other, on the message as it is, or as it was."""
        message = message or self.there.get(on) or self.his(on)
        buttons, before = buttons or self.buttons(message["components"]), asyncio.all_tasks()
        for label in labels:
            token = f"token{len(self.original)}"
            self.original[token] = on
            member = {"user": _who(who), "permissions": "0", **self.member(who)}
            self.bot._connection._view_store.dispatch_view(2, buttons[label], discord.Interaction(state=self.bot._connection, data={
                "id": "1", "application_id": "2", "type": 3, "token": token, "version": 1, "member": member, "guild_id": str(SERVER),
                "entitlements": [], "authorizing_integration_owners": {}, "context": 0, "app_permissions": "0", "attachment_size_limit": 1,
                "locale": "en-US", "channel": {"id": str(CHANNEL), "type": 0}, "channel_id": str(CHANNEL),
                "message": copy.deepcopy(message), "data": {"custom_id": buttons[label], "component_type": 2}}))
        ours = [task for task in asyncio.all_tasks() - before if "discord-ui" in task.get_name()]
        self.assertEqual(len(ours), len(labels), "a press nobody answers")
        await asyncio.wait_for(asyncio.gather(*ours), 5)

    def shown(self) -> dict:
        [embed] = self.there[PROPOSAL]["embeds"]
        return {"name": embed["title"], "about": embed.get("description"), **{field["name"]: field["value"] for field in embed["fields"]}}

    def made(self) -> list[dict]:
        """Without their covers, which TestItsCover sees to."""
        return [{name: value for name, value in what[1].items() if name != "image"} for what in self.did if what[0] == "create"]


class TestOneIsProposed(EventCase):
    async def test_what_is_shown(self):
        said = await self.propose("  The\nraid ", where=" The old  pier", hours=3, about="Bring a torch.\n\nDo. ")
        self.assertEqual(said, discord_events.PROPOSED.format(starts=WHEN))
        self.assertEqual(self.shown(), {"name": "The raid", "about": "Bring a torch.\n\nDo.", "When": WHEN,
                                        "Until": f"<t:{AT + 3 * 3600}:F>", "Where": "The old pier"})
        [(_, sent)] = self.did
        self.assertEqual((sent["content"], sent["allowed_mentions"]), (discord_events.SHALL_I, {"parse": []}))
        self.assertEqual((sent["message_reference"]["message_id"], sent["message_reference"]["fail_if_not_exists"]), (ANN, False))
        self.assertEqual(self.buttons(), {"Make it": f"fritz:event:make:{ANN}:{AT}:{AT + 3 * 3600}:0", "Never mind": f"fritz:event:never:{ANN}"})
        self.assertEqual(self.events, {}, "and nothing is made")

    async def test_no_mark_hides_a_thing(self):
        """What the message would show as a link, in bold or not at all."""
        name, about, where = "**Raid** #1 | <t:5>", "\\o/ ||at nine||, `not` _ten_\n> ~~so~~", "[Here on Discord](https://example.com/a_b)"
        await self.propose(name, where=where, about=about)
        shown = self.shown()
        self.assertEqual(shown["name"], r"\*\*Raid\*\* \#1 \| \<t:5\>")
        self.assertEqual(shown["Where"], r"\[Here on Discord](https\://example.com/a\_b)")
        self.assertEqual(shown["about"], r"\\o/ \|\|at nine\|\|, \`not\` \_ten\_" + "\n" + r"\> \~\~so\~\~")
        await self.press("Make it")
        [made] = self.made()
        self.assertEqual((made["name"], made["description"], made["entity_metadata"]["location"]), (name, about, where))
        await self.propose("*" * 100, where="_" * 100, about="|" * 1000)
        self.assertLessEqual(len(self.shown()["name"]), 256, "which Discord refuses")
        self.assertLessEqual(len(self.shown()["about"]), 4096)

    async def test_he_reads_it_as_it_is_meant(self):
        """On a reply to it: "make it nine"."""
        name, where = r"Raid #2 \o/", "https://example.com/a_b"
        await self.propose(name, where=where, about="**Do.**")
        message = discord.Message(state=self.bot._connection, channel=self.channel, data=self.there[PROPOSAL])
        read = discord_reading._written(message).splitlines()
        self.assertEqual((read[1:3], read[-1]), ([name, "**Do.**"], f"Where: {where}"))
        message.embeds = [discord.Embed(title=r"\d\.", description="another's").add_field(name="Where", value=r"\_")]
        self.assertEqual(discord_reading._written(message).splitlines()[1:], [r"\d\.", "another's", r"Where: \_"])

    async def test_where_they_didn_t_say(self):
        """Discord wants a place and an end of one that is in no voice channel."""
        await self.propose()
        self.assertEqual((self.shown()["Where"], self.shown()["Until"]), (discord_events.SOMEWHERE, f"<t:{AT + 2 * 3600}:F>"))
        await self.propose(channel=self.channel.guild.get_channel(BRIDGE))
        self.assertEqual(self.shown()["Where"], f"<#{BRIDGE}>", "asked for in its own chat")

    async def test_in_a_voice_channel(self):
        for where in ("The Bridge", "bridge", "the bridge voice channel", "in the Bridge", "#the-bridge", f"<#{BRIDGE}>", "Bridge channel"):
            with self.subTest(where=where):
                await self.propose(where=where)
                self.assertEqual(self.shown(), {"name": "The raid", "about": None, "When": WHEN, "Where": f"<#{BRIDGE}>"})
                self.assertEqual(self.buttons()["Make it"], f"fritz:event:make:{ANN}:{AT}:0:{BRIDGE}")
        for where in ("General", "Bridgetown", "Cabin", f"<#{CABIN}>"):
            with self.subTest(where=where):
                await self.propose(where=where)
                self.assertEqual(discord_events.unmarked(self.shown()["Where"]), where, "a place like any other: they see no channel of that name")

    async def test_in_the_one_of_two_that_is_called_just_that(self):
        self.channel.guild.get_channel(BRIDGE).name = "Harbour voice"
        self.channel.guild.get_channel(CABIN).name = "Harbour"
        self.channel.guild.get_channel(CABIN)._overwrites = []
        for where, channel in (("harbour", CABIN), ("Harbour voice", BRIDGE), ("the harbour", CABIN), ("in the Harbour voice channel", CABIN)):
            await self.propose(where=where)
            self.assertEqual(self.shown()["Where"], f"<#{channel}>", where)
        await self.propose(where="the voice channel")
        self.assertEqual(self.shown()["Where"], "the voice channel", "which is any")
        self.channel.guild.get_channel(BRIDGE).name = "🎮"
        await self.propose(where="🔥")
        self.assertEqual(self.shown()["Where"], "🔥")

    async def test_when(self):
        now = datetime.datetime.now(datetime.timezone.utc)
        for start, later in (("in 90 minutes", 90), ("In 2 hours", 120), ("in 1 day", 1440), ("in 3h", 180), ("in 45 min", 45), ("in 4 hrs", 240)):
            await self.propose(start=start)
            starts = int(self.buttons()["Make it"].split(":")[4])
            self.assertAlmostEqual(starts, now.timestamp() + later * 60, delta=90)
            self.assertEqual(starts % 60, 0)
        for start, says in (("soon", "FAILED: I can't read 'soon' as a time"), ("2020-01-01 09:00", "FAILED: Wednesday 1 January 2020 at 09:00"),
                            ("in 0 minutes", f"FAILED: {discord_events.TOO_SOON}."), ("in 1 minute", "FAILED: it has to start some minutes from now"),
                            ("in 999999999 days", "FAILED: that is too far off."), ("9999-12-31 23:00", "FAILED: that is too far off.")):
            with self.subTest(start=start):
                self.did.clear()
                said = await self.propose(start=start, hours=5000.0)
                self.assertTrue(said.startswith(says), said)
                self.assertIn(discord_events.NOT_PROPOSED, said)
                self.assertEqual(self.did, [])
        for hours in (0, -1, float("nan"), float("inf")):
            self.assertTrue((await self.propose(hours=hours)).startswith("FAILED: "), hours)
        self.assertIn("PROPOSED", await self.propose(start="in 2 minutes"))

    async def test_what_discord_doesn_t_take(self):
        for more, says in (({"name": " "}, discord_events.NO_NAME), ({"name": "x" * 101}, "FAILED: its name is 101 characters, and Discord takes 100"),
                           ({"where": "x" * 101}, "FAILED: where it is is 101 characters"), ({"about": "x" * 1001}, "FAILED: what it is about is 1001")):
            self.assertTrue((await self.propose(**more)).startswith(says), says)
        self.assertEqual(self.did, [])
        self.assertIn("PROPOSED", await self.propose("x" * 100, where="y" * 100, about="z" * 1000))

    async def test_who_may_not(self):
        nobody = [{"id": str(SERVER), "type": 0, "allow": "0", "deny": str(discord.Permissions(connect=True).value)}]
        his = [*nobody, {"id": str(HIS_ROLE), "type": 0, "allow": str(discord.Permissions(connect=True).value), "deny": "0"}]
        unseen = [{"id": str(HIS_ROLE), "type": 0, "allow": "0", "deny": str(discord.Permissions(view_channel=True).value)}]
        he, they = discord_events.HE_MAY_NOT, discord_events.THEY_MAY_NOT
        for server, asks, says in (
                ({"his": _without(create_events=1, embed_links=1), "everyones": _without(create_events=1, embed_links=1)}, {},
                 he.format(lacks="Create Events and Embed Links")),
                ({"his": _without(embed_links=1), "everyones": _without(embed_links=1)}, {}, he.format(lacks="Embed Links")),
                ({"everyones": _without(create_events=1)}, {}, they.format(lacks="Create Events")),
                ({"everyones": _without(create_events=1)}, {"where": "bridge"}, they.format(lacks="Create Events")),
                ({"bridge": nobody}, {"where": "bridge"}, he.format(lacks="Connect")),
                ({"bridge": unseen}, {"where": "bridge"}, he.format(lacks="View Channel")),
                ({"bridge": his}, {"where": "bridge"}, they.format(lacks="Connect")),
                ({}, {"webhook": True}, they.format(lacks="Create Events"))):
            with self.subTest(says=says):
                self.channel = self.server(**server)
                self.assertEqual(await self.propose(**asks), says)
        self.assertEqual(self.did, [])

    async def test_where_he_may_not_read_what_was_said(self):
        """Discord takes no reply from him there, but a message."""
        self.channel = self.server(_without(read_message_history=1), _without(read_message_history=1))
        self.assertIn("PROPOSED", await self.propose())
        self.assertIsNone(self.did[0][1].get("message_reference"))

    async def test_each_once_and_not_too_many(self):
        here = self.here()

        def propose(name, start="2126-12-26 20:00"):
            return asyncio.to_thread(here.propose, name, start, "", None, "")
        self.http.send_message.side_effect = REFUSES
        with self.assertLogs("discord_here", "WARNING"):
            self.assertEqual(await propose("The raid"), "FAILED: Discord wouldn't have it (Missing Permissions).")
        self.http.send_message.side_effect = self.send_message
        self.assertIn("PROPOSED", await propose("The raid"), "that one never was")
        self.assertEqual(await propose("the Raid"), discord_events.ALREADY)
        for name, start in (("The raid", "2126-12-27 20:00"), ("The feast", "2126-12-26 20:00")):
            self.assertIn("PROPOSED", await propose(name, start))
        self.assertEqual(await propose("A walk"), discord_events.ENOUGH)
        self.assertEqual(len(self.did), 3)
        self.assertIn("PROPOSED", await self.propose("The raid"), "on the next turn")

    async def test_not_again_where_discord_is_slow(self):
        async def slowly(*_, **__):
            await asyncio.sleep(0.5)
            return self.his(PROPOSAL)
        self.http.send_message.side_effect = slowly
        here = self.here()
        with patch.object(discord_here, "TIMEOUT_S", 0.05), self.assertLogs("discord_here", "WARNING"):
            self.assertEqual(await asyncio.to_thread(here.propose, "A walk", "tomorrow 09:00", "", None, ""), discord_here.NO_WORD)
        self.assertEqual(await asyncio.to_thread(here.propose, "A walk", "tomorrow 09:00", "", None, ""), discord_events.ALREADY)


class TestItIsMade(EventCase):
    async def test_as_it_was_shown(self):
        await self.propose(where="The old pier", hours=3, about="Bring a torch.")
        with patch.object(discord_events, "METRICS") as counted:
            await self.press("Make it")
        counted.increment.assert_called_once_with("discord_events")
        [(_, _, why)] = self.did[1:]
        self.assertEqual(self.made()[0], {
            "name": "The raid", "description": "Bring a torch.", "entity_type": 3, "privacy_level": 2, "entity_metadata": {"location": "The old pier"},
            "scheduled_start_time": FRIDAY.isoformat(), "scheduled_end_time": (FRIDAY + datetime.timedelta(hours=3)).isoformat()})
        self.assertEqual(why, f"Asked for by n{ANN} ({ANN})")
        self.assertEqual(self.there[PROPOSAL]["content"], discord_events.MADE.format(url=URL))
        self.assertEqual(self.shown()["Where"], "The old pier", "it still says what it is")
        self.assertEqual(self.buttons(), {"Call it off": f"fritz:event:off:{ANN}:{EVENT}"})
        self.assertEqual(self.told, [])

    async def test_in_a_voice_channel(self):
        await self.propose(where="bridge")
        await self.press("Make it")
        self.assertEqual(self.made(), [{"name": "The raid", "entity_type": 2, "privacy_level": 2, "channel_id": BRIDGE,
                                        "scheduled_start_time": FRIDAY.isoformat()}])
        self.assertEqual(self.there[PROPOSAL]["content"], discord_events.MADE.format(url=URL) + discord_events.START_IT)
        self.assertEqual(self.buttons(), {"Start it": f"fritz:event:start:{ANN}:{EVENT}", "Call it off": f"fritz:event:off:{ANN}:{EVENT}"})
        await self.propose(where="bridge", hours=1.5)
        discord_events._made.clear()        # the stand-in's messages have one number
        await self.press("Make it")
        self.assertEqual(self.made()[1]["scheduled_end_time"], (FRIDAY + datetime.timedelta(hours=1.5)).isoformat())

    async def test_once_he_is_started_anew(self):
        """Nothing is kept: the button and the message have it all."""
        store = self.bot._connection._view_store
        store._dynamic_items.clear()
        await self.propose()
        self.assertFalse(store._views or store._dynamic_items, "nor is it the library that remembers, which would only until then")
        discord_events.install(self.bot)
        buttons = self.buttons()
        await self.press("Make it")
        self.assertEqual(len(self.made()), 1)
        self.assertTrue(all(len(custom_id) <= 100 for custom_id in buttons.values()))
        most = discord_events.MakeButton(2 ** 64, 253402300799, 253402300799, 2 ** 64)
        self.assertLessEqual(len(most.custom_id), 100, "which Discord refuses")
        self.assertTrue(discord_events.MakeButton.__discord_ui_compiled_template__.fullmatch(most.custom_id))
        self.assertLessEqual({discord_events.MakeButton, discord_events.NeverMindButton, discord_events.StartButton,
                              discord_events.CallOffButton},
                             set(main_discord.client._connection._view_store._dynamic_items.values()))

    async def test_by_nobody_else(self):
        await self.propose()
        for label in ("Make it", "Never mind"):
            for who in (BOB, MOD, STEWARD):
                await self.press(label, who=who)
        self.assertEqual(self.told, [(discord_events.NOT_YOURS, None)] * 6)
        self.assertEqual((self.made(), self.there[PROPOSAL]["content"]), ([], discord_events.SHALL_I))

    async def test_pressed_twice(self):
        await self.propose()
        was, answers = copy.deepcopy(self.there[PROPOSAL]), asyncio.Event()

        async def once_it_answers(*args, **more):
            asyncio.get_running_loop().call_later(0.05, answers.set)
            await answers.wait()
            return await self.create_guild_scheduled_event(*args, **more)
        self.http.create_guild_scheduled_event.side_effect = once_it_answers
        await self.press("Make it", "Make it", "Never mind")
        self.assertEqual(self.shown()["name"], "The raid")
        await self.press("Make it", "Never mind", message=was)
        self.assertEqual(len(self.made()), 1)
        self.assertEqual((self.there[PROPOSAL]["content"], self.shown()["name"]), (discord_events.MADE.format(url=URL), "The raid"))

    async def test_never_mind(self):
        await self.propose()
        await self.press("Never mind")
        now = self.there[PROPOSAL]
        self.assertEqual((now["content"], now["embeds"], now["components"]), (discord_events.NEVER_MIND, [], []))
        self.assertEqual((self.made(), self.told), ([], []))

    async def test_what_is_in_the_way_by_then(self):
        await self.propose(where="bridge", start="in 5 minutes")
        guild = self.channel.guild
        for so, says in (
                (lambda: self.server(everyones=_without(create_events=1)), discord_events.YOU_LACK.format(lacks="Create Events")),
                (lambda: self.server(_without(connect=1), _without(connect=1)), discord_events.I_LACK.format(lacks="Connect")),
                (lambda: self.server().guild._remove_channel(guild.get_channel(BRIDGE)), discord_events.NO_CHANNEL)):
            with self.subTest(says=says):
                so()
                self.told.clear()
                await self.press("Make it")
                self.assertEqual(self.told, [(says, None)])
        self.server()
        self.told.clear()
        with patch.object(discord_events, "datetime", MagicMock(wraps=datetime.datetime, now=lambda zone: datetime.datetime.now(zone) + datetime.timedelta(hours=1))):
            await self.press("Make it")
        self.assertEqual((self.told, self.made()), ([(discord_events.PASSED, None)], []))
        await self.press("Make it")
        self.assertEqual(len(self.made()), 1, "the button works yet")

    async def test_what_it_was_to_be_was_taken_off_the_message(self):
        await self.propose()
        self.there[PROPOSAL]["embeds"] = []
        await self.press("Make it")
        self.assertEqual((self.told, self.made()), ([(discord_events.CANT_READ, None)], []))

    async def test_what_goes_wrong(self):
        await self.propose()
        for wrong, says in ((FULL, "Discord won't have it: Too many events"), (UNWELL, discord_events.NO_ANSWER),
                            (ConnectionError("The raid"), discord_events.NO_ANSWER)):
            self.http.create_guild_scheduled_event.side_effect = wrong
            self.told.clear()
            with self.subTest(says=says), self.assertLogs("discord_events", "WARNING") as logged:
                await self.press("Make it")
                self.assertEqual(self.told, [(says, None)])
                self.assertNotIn("The raid", "".join(logged.output))
        self.http.create_guild_scheduled_event.side_effect = self.create_guild_scheduled_event
        await self.press("Make it")
        self.assertEqual(len(self.made()), 1, "it can be pressed again")

    async def test_its_message_is_gone_by_then(self):
        """Whoever pressed has it all then, and its buttons."""
        for where, says, has in (("", "", ["Call it off"]), ("bridge", discord_events.START_IT, ["Start it", "Call it off"])):
            for wrong in (NOT_FOUND, ConnectionError()):
                await self.propose(where=where)
                discord_events._made.clear()
                self.told.clear()
                self.at_once.append(wrong)
                await self.press("Make it")
                [(told, under)] = self.told
                self.assertEqual((told, list(self.buttons(under))), (discord_events.MADE.format(url=URL) + says, has))
                self.assertEqual(self.there[PROPOSAL]["content"], discord_events.SHALL_I)


class TestItsCover(EventCase):
    """Plan 28, F37."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.carried = []
        with_files = discord.Permissions(MAY.value)
        with_files.update(attach_files=True)
        self.channel = self.server(with_files, with_files)

    def covers(self) -> list:
        return [what[1].get("image") for what in self.did if what[0] == "create"]

    async def test_the_picture_that_is_shown_is_the_one_it_gets(self):
        await self.propose()
        [picture] = self.carried
        [embed] = self.there[PROPOSAL]["embeds"]
        self.assertEqual(embed["image"]["url"], f"attachment://{discord_events.COVER}")
        self.assertEqual(Image.open(io.BytesIO(picture)).size, (1200, 480), "as Discord shows one, 5 by 2")
        await self.press("Make it")
        self.assertEqual(self.covers(), ["data:image/png;base64," + base64.b64encode(picture).decode()])

    async def test_it_has_that_nights_moon_and_not_tonights(self):
        new, full = "2026-01-18 14:00", "2026-01-03 04:00"
        for start, eighth in ((new, 0), (full, 4)):
            starts = datetime.datetime.fromisoformat(start).replace(tzinfo=datetime.timezone(datetime.timedelta(hours=-6)))
            self.assertEqual(await discord_events._cover(starts), discord_pictures.cover(eighth))
        self.assertNotEqual(discord_pictures.cover(0), discord_pictures.cover(4))

    async def test_where_he_may_put_up_no_files_it_is_shown_without(self):
        self.channel = self.server()
        await self.propose()
        self.assertEqual((self.carried, self.there[PROPOSAL]["embeds"][0].get("image")), ([], None))
        await self.press("Make it")
        self.assertEqual(self.covers(), [None], "nor has the event one that nobody was shown")

    async def test_one_that_can_t_be_drawn_is_done_without(self):
        with patch.object(discord_pictures, "cover", side_effect=OSError("The raid")), self.assertLogs("discord_events", "WARNING"):
            self.assertIn("PROPOSED", await self.propose())
            await self.press("Make it")
        self.assertEqual((self.carried, self.covers()), ([], [None]))

    async def test_one_that_discord_refuses_is_done_without(self):
        await self.propose()
        refused = discord.HTTPException(MagicMock(status=400, reason="Bad Request"), {"code": 50035, "message": "Invalid Form Body"})

        async def not_with_that(*args, **what):
            if "image" in what:
                raise refused
            return await self.create_guild_scheduled_event(*args, **what)
        self.http.create_guild_scheduled_event.side_effect = not_with_that
        with self.assertLogs("discord_events", "WARNING"):
            await self.press("Make it")
        tried = [bool(call.kwargs.get("image")) for call in self.http.create_guild_scheduled_event.await_args_list]
        self.assertEqual((tried, len(self.made()), self.told), ([True, False], 1, []))

    async def test_what_is_refused_for_something_else_is_asked_for_once(self):
        await self.propose()
        self.http.create_guild_scheduled_event.side_effect = FULL
        with self.assertLogs("discord_events", "WARNING"):
            await self.press("Make it")
        self.assertEqual(self.http.create_guild_scheduled_event.await_count, 1)

    async def test_it_goes_with_the_event_that_nobody_wants(self):
        await self.propose()
        await self.press("Never mind")
        self.assertEqual(self.there[PROPOSAL]["attachments"], [])


class TestOneInAVoiceChannelIsStarted(EventCase):
    """Discord starts any other at its time, and drops one that never began."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.propose(where="bridge")
        await self.press("Make it")
        self.did.clear()

    async def test_by_whom(self):
        await self.press("Start it", who=BOB)
        self.assertEqual((self.told, self.did), ([(discord_events.NOT_THEIRS, None)], []))
        self.told.clear()
        now = copy.deepcopy(self.there[PROPOSAL])
        for who in (ANN, MOD, STEWARD):
            self.events[EVENT]["status"] = 1
            self.there[PROPOSAL] = copy.deepcopy(now)
            self.did.clear()
            await self.press("Start it", who=who)
            self.assertEqual(self.did, [("edit", EVENT, {"status": 2}, f"Started by n{who} ({who})")])
            self.assertEqual(self.there[PROPOSAL]["content"], discord_events.BEGUN.format(url=URL))
            self.assertEqual(self.buttons(), {"Call it off": f"fritz:event:off:{ANN}:{EVENT}"})
        self.assertEqual(self.told, [])

    async def test_somebody_did_already(self):
        self.events[EVENT]["status"] = 2
        await self.press("Start it")
        self.assertEqual((self.told, self.did), ([(discord_events.BEGUN_ALREADY, None)], []))
        self.assertEqual(self.there[PROPOSAL]["content"], discord_events.BEGUN.format(url=URL))

    async def test_it_is_gone(self):
        """Taken away, over, or dropped by Discord as it never began."""
        now = copy.deepcopy(self.there[PROPOSAL])
        for status in (None, 3, 4):
            self.events[EVENT]["status"] = status
            if status is None:
                gone = self.events.pop(EVENT)
            self.there[PROPOSAL] = copy.deepcopy(now)
            self.told.clear()
            await self.press("Start it")
            self.assertEqual((self.told, self.buttons()), ([(discord_events.GONE_ALREADY, None)], {}), status)
            self.assertEqual(self.there[PROPOSAL]["content"], discord_events.OVER)
            self.events[EVENT] = gone
        self.assertEqual(self.did, [])

    async def test_what_goes_wrong(self):
        self.http.edit_scheduled_event.side_effect = REFUSES
        with self.assertLogs("discord_events", "WARNING"):
            await self.press("Start it")
        self.assertEqual(self.told, [("Discord won't have it: Missing Permissions", None)])
        self.assertIn("Start it", self.buttons(), "to be pressed again")

    async def test_somebody_else_was_first(self):
        """Or he was, and Discord's answer was lost."""
        now = copy.deepcopy(self.there[PROPOSAL])
        for status, content, says in ((2, discord_events.BEGUN.format(url=URL), discord_events.BEGUN_ALREADY),
                                      (4, discord_events.OVER, discord_events.GONE_ALREADY)):
            async def meanwhile(_, number, **__):
                self.events[number]["status"] = status
                raise FULL
            self.http.edit_scheduled_event.side_effect = meanwhile
            self.events[EVENT]["status"] = 1
            self.there[PROPOSAL] = copy.deepcopy(now)
            self.told.clear()
            await self.press("Start it")
            self.assertEqual((self.told, self.there[PROPOSAL]["content"]), ([(says, None)], content))


class TestItIsCalledOff(EventCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.propose()
        await self.press("Make it")
        self.did.clear()

    async def test_once_they_say_they_mean_it(self):
        for who in (ANN, MOD, STEWARD):
            with self.subTest(who=who):
                self.events[EVENT] = {**self.made_as(), "id": str(EVENT)}
                self.there[PROPOSAL].update(content="made", components=self.under())
                self.did.clear()
                self.told.clear()
                await self.press("Call it off", who=who)
                [(asks, buttons)] = self.told
                self.assertEqual((asks, self.did), (discord_events.SURE, []))
                await self.press("Yes, call it off", who=who, on=99, buttons=self.buttons(buttons))
                self.assertEqual(self.did, [("delete", EVENT, f"Called off by n{who} ({who})")])
                self.assertEqual(self.told[1:], [(discord_events.IT_IS_OFF, None)])
                self.assertEqual((self.there[PROPOSAL]["content"], self.there[PROPOSAL]["components"]), (discord_events.CALLED_OFF, []))
                self.assertEqual(self.shown()["name"], "The raid", "and which one it was")

    @staticmethod
    def made_as() -> dict:
        return {"name": "The raid", "guild_id": str(SERVER), "entity_type": 3, "status": 1, "privacy_level": 2, "scheduled_start_time": FRIDAY.isoformat(),
                "entity_metadata": {"location": "The old pier"}}

    @staticmethod
    def under() -> list:
        return [{"type": 1, "components": [{"type": 2, "style": 2, "label": "Call it off", "custom_id": f"fritz:event:off:{ANN}:{EVENT}"}]}]

    async def test_by_nobody_else(self):
        await self.press("Call it off", who=BOB)
        self.assertEqual(self.told, [(discord_events.NOT_THEIRS, None)])

    async def sure(self):
        await self.press("Call it off")
        await self.press("Yes, call it off", on=99, buttons=self.buttons(self.told.pop()[1]))

    async def test_there_is_none_any_more(self):
        """It may have taken place, so nobody is told that it was called off."""
        async def meanwhile(*_, **__):
            raise NOT_FOUND
        now = copy.deepcopy(self.there[PROPOSAL])
        for so in (lambda: self.events[EVENT].update(status=3), lambda: self.events[EVENT].update(status=4), self.events.clear,
                   lambda: (self.events.update({EVENT: {**self.made_as(), "id": str(EVENT)}}),
                            setattr(self.http.delete_scheduled_event, "side_effect", meanwhile))):
            so()
            self.there[PROPOSAL] = copy.deepcopy(now)
            self.told.clear()
            await self.sure()
            self.assertEqual(self.told, [(discord_events.GONE_ALREADY, None)])
            self.assertEqual((self.there[PROPOSAL]["content"], self.there[PROPOSAL]["components"]), (discord_events.OVER, []))
        self.assertEqual(self.did, [])

    async def test_one_that_has_begun(self):
        self.events[EVENT]["status"] = 2
        await self.sure()
        self.assertEqual((self.told, self.events), ([(discord_events.IT_IS_OFF, None)], {}))

    async def test_what_goes_wrong(self):
        for wrong, says in ((REFUSES, "Discord won't have it: Missing Permissions"), (ConnectionError(), discord_events.NO_ANSWER)):
            self.http.delete_scheduled_event.side_effect = wrong
            self.told.clear()
            with self.assertLogs("discord_events", "WARNING"):
                await self.sure()
            self.assertEqual(self.told, [(says, None)])
            self.assertIn(URL, self.there[PROPOSAL]["content"], "it is there as before")

    async def test_its_message_is_gone_by_then(self):
        for wrong in (NOT_FOUND, ConnectionError()):
            self.events[EVENT] = {**self.made_as(), "id": str(EVENT)}
            await self.press("Call it off")
            under = self.buttons(self.told.pop()[1])
            self.at_once.append(wrong)
            await self.press("Yes, call it off", on=99, buttons=under)
            self.assertEqual((self.told.pop(), self.events), ((discord_events.IT_IS_OFF, None), {}))

    async def test_on_what_they_alone_were_told(self):
        """As its message couldn't be edited (TestItIsMade)."""
        alone = {**self.his(98), "components": self.under()}
        await self.press("Call it off", on=98, message=alone)
        await self.press("Yes, call it off", on=99, buttons=self.buttons(self.told.pop()[1]))
        self.assertEqual((self.told, self.events), ([(discord_events.CALLED_OFF, None), (discord_events.IT_IS_OFF, None)], {}))


class TestWhichTurnsHaveThem(Asked):
    def ask_stuff(self, *how, **more):
        self.more = more
        return super().ask_stuff(*how, **more)

    async def test_in_a_server_alone(self):
        await self.ask("an event, please")
        events = self.more["events"]
        self.assertIsInstance(events, discord_events.Here)
        self.assertEqual((events._asked.author.id, events._loop), (4242, asyncio.get_running_loop()))
        await self.ask("an event, please", channel=self.dm())
        self.assertIsNone(self.more["events"])


class TestHisTool(unittest.TestCase):
    def setUp(self):
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        self.events = MagicMock(spec=discord_events.Here)
        self.events.propose.return_value = "PROPOSED: so"

    def offered(self, **metadata) -> list[bool]:
        """For each agent that was built for these turns, whether it is offered his tool."""
        built = []

        def create(model, tools=None, **_):
            built.append("propose_event" in {t.name for t in tools})
            return _Agent()
        with patch.object(mister_fritz, "create_agent", create), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            mister_fritz.executor({"messages": [HumanMessage(content="hi", id="h1")], "image_paths": [], "user_image_paths": []},
                                  config={"metadata": {"user_id": "discord-1", "channel_id": 100, "surface": "discord",
                                                       "schedule_manager": self.manager, **metadata}})
        return built

    manager = MagicMock()

    def test_offered_where_there_are_events(self):
        self.assertEqual((self.offered(), self.offered(events=self.events)), ([False], [True]))
        self.assertEqual(self.offered() + self.offered(events=self.events), [], "each is kept")

    def test_through_a_real_agent(self):
        """With what the model says of one, on the turn's own events."""
        told = []
        model = _ScriptedModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "propose_event", "id": "c1", "args": {
                "name": "The raid", "start": "friday 20:00", "where": "bridge", "hours": "3"}}]),
            AIMessage(content="Do press the button, sir.")]))
        with patch.object(mister_fritz, "ollama_instance", model), \
                patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                patch.object(mister_fritz, "get_user_profile", return_value={}):
            mister_fritz.ask_stuff("an event, please", mister_fritz.MessageSource.DISCORD_TEXT, "discord-1", told.append, surface="discord",
                                   thread_id="events-real-agent", events=self.events, quoted="Shall we raid on Friday at eight?")
        self.events.propose.assert_called_once_with("The raid", "friday 20:00", "bridge", 3, "")
        self.assertEqual(told, [mister_fritz.TOOL_NOTICES["propose_event"]])

    def propose(self, **flags) -> str:
        turn = mister_fritz._TurnFlags()
        for name, value in flags.items():
            setattr(turn, name, value)
        return agent_tools.propose_event.invoke({"name": "The raid", "start": "friday 20:00"},
                                                config={"metadata": {"events": self.events, "turn_flags": turn}})

    def test_not_after_the_owner_s_mail(self):
        self.assertEqual(self.propose(untrusted=True), f"FAILED: {google_mcp.NOT_AFTER_READING}")
        self.events.propose.assert_not_called()
        self.assertEqual(self.propose(looked_up=True, read_the_web=True), "PROPOSED: so", "they read it before it is made")
        self.events.propose.assert_called_once_with("The raid", "friday 20:00", "", None, "")

    def test_what_he_is_told_of_it(self):
        said = agent_tools.propose_event.description
        for told in (f"at most {discord_events.NAME_CHARS} characters", f"a place in at most {discord_events.PLACE_CHARS} characters",
                     f"at most {discord_events.ABOUT_CHARS} characters", f"read in {fritz_utils.SCHEDULE_TIMEZONE}:"):
            self.assertIn(told, said)
        for name in ("ALREADY", "ENOUGH", "NO_NAME", "TOO_LONG", "NO_TIME", "HE_MAY_NOT", "THEY_MAY_NOT"):
            self.assertTrue(getattr(discord_events, name).startswith("FAILED: "), name)
        self.assertTrue(discord_events.PROPOSED.startswith("PROPOSED"))
        self.assertIn("propose_event", mister_fritz.TOOL_NOTICES)


if __name__ == "__main__":
    unittest.main()
