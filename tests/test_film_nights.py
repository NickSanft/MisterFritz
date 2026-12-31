"""Film nights (plan 29, C5): what is kept of them (film_nights.py), the
evening and the usher (discord_film_night.py), the tool he proposes one with,
and a YouTube link in /watch. On discord.py itself, down to its requests and
what it makes of a voice state; nothing here reaches Discord or Plex."""
import asyncio
import datetime
import io
import sqlite3
import unittest
from unittest.mock import AsyncMock, patch

import discord
from PIL import Image

import agent_tools
import bot_commands
import discord_events
import discord_film_night
import discord_here
import discord_pictures
import discord_plex
import film_nights
import fritz_utils
import google_mcp
import mister_fritz
import plex_client
import plex_guests
import privacy
from table_case import ALL, ANN, BOB, CHANNEL, CY, FRITZ, RIGHTS, SERVER, _person, no
from test_discord_answers import _within
from test_discord_plex import OWNER, FilmCase, _episode, _film, _show
from test_plex_client import SERVER_ID

SALON, STUDY, EVENT = 7001, 7002, 8181
WAY = f"https://discord.com/channels/{SERVER}/{SALON}"
MAY = discord.Permissions(ALL.value | discord.Permissions(create_events=True, embed_links=True, connect=True).value)
POSTER = f"-# {discord_plex.FOR_WHOM}"
OUT = discord.DiscordServerError(no().response, None)
OUT.status = 503


def _jpeg(colour="#7a3b1d") -> bytes:
    kept = io.BytesIO()
    Image.new("RGB", (400, 600), colour).save(kept, "JPEG")
    return kept.getvalue()


class NightCase(FilmCase):
    """Two voice channels, and Ann, Bob and his owner in the server."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.called = []            # whom each message of his called
        self.nonces, self.lost = {}, []     # the message each was for, and the answers that don't come
        self.events = {}
        self.members = [ANN, BOB, OWNER]
        self.evenings = discord_film_night.Evenings()
        for target, name, value in (
                (discord_film_night, "EVENINGS", self.evenings), (discord_film_night, "PAUSE_S", 0.02), (discord_plex, "for_his_owner", None),
                (discord_plex, "at_the_cinema", None),
                (discord_events, "films", None), (discord.Guild, "query_members", AsyncMock(side_effect=self._members)),
                (fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago")):
            patched = patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        for name in ("create_guild_scheduled_event", "get_scheduled_event"):
            setattr(self.http, name, AsyncMock(side_effect=getattr(self, f"_{name}")))
        discord_events.install(self.bot)
        discord_events._made.clear()
        discord_film_night.install(self.bot)
        self.evenings._client = self.bot
        await self.bot._async_setup_hook()          # so that events are dispatched
        self.may = MAY
        rights = patch.dict(RIGHTS, {ANN: MAY})
        rights.start()
        self.addCleanup(rights.stop)
        self.channel = self.server(MAY, MAY)
        self.house.poster = _jpeg()
        plex_guests.name(SERVER, f"discord-{BOB}")

    def server(self, his=ALL, everybody=ALL) -> discord.TextChannel:
        channel = super().server(his, everybody)
        for number, name in ((SALON, "The Salon"), (STUDY, "Study")):
            self.guild._add_channel(discord.VoiceChannel(state=self.bot._connection, guild=self.guild, data={
                "id": str(number), "type": 2, "name": name, "position": 0, "permission_overwrites": [], "bitrate": 64000, "user_limit": 0}))
        return channel

    async def asyncTearDown(self):
        for task in (*self.evenings._stopping.values(), *filter(None, [self.evenings._keeping])):
            task.cancel()
        await super().asyncTearDown()

    # Discord's end.

    async def _send_message(self, channel_id, *, params):
        sent, _ = self._of(params)
        if sent.get("enforce_nonce") and sent["nonce"] in self.nonces:
            return self._message(self.nonces[sent["nonce"]])
        said = await super()._send_message(channel_id, params=params)
        self.nonces[sent["nonce"]] = int(said["id"])
        if self.lost:
            raise self.lost.pop()
        return said

    async def _members(self, query=None, *, user_ids, limit, cache):
        return [discord.Member(data={"user": _person(who), "roles": [], "joined_at": None, "deaf": False, "mute": False, "flags": 0},
                               guild=self.guild, state=self.bot._connection) for who in user_ids if who in self.members]

    def _keep(self, number, sent, files):
        mentions = sent.get("allowed_mentions")
        if mentions is not None:
            self.assertEqual(mentions["parse"], [], "nobody but those who were chosen")
            if mentions.get("users"):
                self.called.append([int(who) for who in mentions["users"]])
            sent = {**sent, "allowed_mentions": {"parse": []}}
        said = super()._keep(number, sent, files)
        if "embeds" in sent:
            self.there[number]["embeds"] = sent["embeds"]
        return said

    def _message(self, number):
        return {**super()._message(number), "embeds": self.there.get(number, {}).get("embeds", [])}

    async def _create_guild_scheduled_event(self, guild_id, *, reason, **payload):
        self.events[EVENT] = {**payload, "id": str(EVENT), "guild_id": str(SERVER), "status": 1}
        return self.events[EVENT]

    async def _get_scheduled_event(self, guild_id, number, with_user_count):
        self._once()
        if number not in self.events:
            raise no()
        return self.events[number]

    def voice(self, who: int, room: int | None, shares: bool = False) -> None:
        """They are in that channel now, or in none."""
        self.bot._connection.parse_voice_state_update({
            "guild_id": str(SERVER), "channel_id": room and str(room), "user_id": str(who), "session_id": "s", "deaf": False, "mute": False,
            "self_deaf": False, "self_mute": False, "self_stream": shares, "self_video": False, "suppress": False,
            "request_to_speak_timestamp": None,
            "member": {"user": _person(who), "roles": [], "joined_at": None, "deaf": False, "mute": False, "flags": 0}})

    async def settled(self) -> None:
        """What a change of a voice state set going is done, but for a pause."""
        for _ in range(3):
            await asyncio.sleep(0)
        ours = [task for task in asyncio.all_tasks() if "on_voice_state_update" in task.get_name() or "discord.py: on_voice" in task.get_name()]
        await asyncio.wait_for(asyncio.gather(*ours), 10)

    async def paused(self) -> None:
        if stopping := self.evenings._stopping.get(SERVER):
            await asyncio.wait_for(asyncio.wait({stopping}), 10)
        async with self.evenings._one_at_a_time[SERVER]:
            pass

    def words(self, number: int | None = None) -> str:
        """The first thing under a card's heading."""
        return self.says(number)[1]

    def links_of(self, number: int) -> dict[str, str]:
        return {one["label"]: one["url"] for one in _within(self.there[number].get("components") or []) if "url" in one}

    # His owner's.

    async def panel(self, who: int = OWNER, on: int | None = None) -> dict[str, dict]:
        """What is there to press for them alone, by its label."""
        self.menu = None
        await self.press("Watch together", who, on=on)
        return self.parts()

    def parts(self) -> dict[str, dict]:
        return {one.get("label") or one.get("placeholder"): one for one in _within(self.menu[1] if self.menu else []) if "custom_id" in one}

    async def push(self, part: dict, *values: int, bots=(), times=1) -> None:
        """Press it, so many times at once, or choose those in it."""
        kind, press = part["type"], self.menu[0]
        data = {"custom_id": part["custom_id"], "component_type": kind}
        if kind == 5:
            data |= {"values": [str(who) for who in values], "resolved": {
                "users": {str(who): {**_person(who), "bot": who in bots} for who in values}, "members": {}}}
        elif kind == 8:
            data |= {"values": [str(room) for room in values], "resolved": {"channels": {
                str(room): {"id": str(room), "name": "x", "type": 2, "permissions": "0"} for room in values}}}
        pressed = [self.interaction(3, press["who"], data, press["on"]) for _ in range(times)]
        for interaction in pressed:
            self.on[interaction.token]["alone"] = True
        await self._through(*pressed)

    async def showing(self, room: int = SALON) -> int:
        """Sintel's card, and his owner is to show it there."""
        await self.watch()
        card = self.up
        parts = await self.panel()
        await self.push(parts["In which voice channel?"], room)
        await self.push(parts["I'll show it"])
        return card


class TestWhatHisOwnerIsOffered(NightCase):
    async def test_nobody_else_hears_of_it(self):
        await self.watch()
        self.assertEqual(await self.panel(ANN), {})
        self.assertEqual(self.told[-1], (ANN, discord_plex.TOGETHER.format(whom=f"<@{OWNER}>")))

    async def test_the_channel_they_are_in_and_those_they_named(self):
        self.members = [ANN, OWNER]         # Bob has left
        self.voice(OWNER, SALON)
        await self.watch()
        parts = await self.panel()
        self.assertEqual(list(parts), ["In which voice channel?", "Whom shall I call?", "I'll show it", "Call them to Plex"])
        self.assertEqual(parts["In which voice channel?"]["default_values"], [{"id": SALON, "type": "channel"}])
        self.assertEqual(parts["In which voice channel?"]["channel_types"], [2])
        self.assertEqual(parts["Whom shall I call?"]["default_values"], [{"id": ANN, "type": "user"}])
        [_, said] = self.told[-1]
        self.assertTrue(said.startswith(discord_plex.TOGETHER[:40]) and said.endswith(discord_film_night.YOURS))
        self.assertLess(len(said), 2000)

    async def test_all_who_are_named_where_discord_doesn_t_say(self):
        await self.watch()
        with patch.object(discord.Guild, "query_members", AsyncMock(side_effect=RuntimeError("no connection"))), \
                self.assertLogs("discord_film_night", "WARNING"):
            parts = await self.panel()
        self.assertEqual([one["id"] for one in parts["Whom shall I call?"]["default_values"]], [ANN, BOB])
        self.assertEqual(parts["In which voice channel?"].get("default_values", []), [])

    async def test_not_where_he_can_t_write_or_plex_is_away(self):
        await self.watch()
        self.server(discord.Permissions(view_channel=True), MAY)
        self.channel.guild.get_role(SERVER)._permissions = discord.Permissions(view_channel=True).value
        self.guild.get_role(SERVER)._permissions = discord.Permissions(view_channel=True).value
        self.assertEqual(await self.panel(), {})
        self.assertTrue(self.told[-1][1].endswith(discord_film_night.I_LACK.format(lacks="Send Messages")))
        self.server(MAY, MAY)
        self.house.up = False
        self.assertEqual(await self.panel(), {})
        self.assertIn("isn't answering. It may be off or asleep. Wake that PC", self.told[-1][1])

    async def test_plex_s_own_steps_while_fritz_db_is_busy(self):
        await self.watch()
        with patch.object(plex_guests, "named", side_effect=sqlite3.OperationalError("locked")), self.assertLogs("discord_film_night", "WARNING"):
            self.assertEqual(await self.panel(), {})
        said = self.told[-1][1]
        self.assertTrue(said.startswith(discord_plex.TOGETHER[:40]) and said.endswith(discord_film_night.BUSY), said)

    async def test_nothing_is_done_before_there_is_a_channel_or_somebody(self):
        plex_guests.strike(SERVER, f"discord-{ANN}")
        plex_guests.strike(SERVER, f"discord-{BOB}")
        await self.watch(who=OWNER)
        parts, before = await self.panel(), len(self.there)
        await self.push(parts["I'll show it"])
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.NO_ROOM))
        await self.push(parts["Call them to Plex"])
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.NO_ONE))
        self.assertEqual((len(self.there), self.called, film_nights.showings()), (before, [], []))


class TestTheUsher(NightCase):
    async def test_from_the_word_to_the_end(self):
        card = await self.showing()
        self.assertEqual(self.words(card), f"🔔 <@{OWNER}> shows it in <#{SALON}>. Press **Join**; once it has begun, **Watch stream** is there.")
        self.assertEqual(self.says(card)[2:], ["A film · 15 min · PG", "A wandering warrior finds a friend.", POSTER])
        self.assertEqual(self.there[card]["files"], {"poster.jpg": self.house.poster})
        self.assertEqual(list(self.links_of(card).items())[0], ("Join", WAY))
        self.assertEqual(self.told[-1][1], discord_film_night.VERY_WELL.format(room=f"<#{SALON}>")
                         + discord_film_night.WHOM.format(many="2 people") + discord_film_night.SHARE)
        self.assertEqual((self.called, len(self.there)), ([], 1), "nobody is called for that")

        self.voice(ANN, SALON)
        self.voice(OWNER, SALON)
        await self.settled()
        self.assertEqual(len(self.there), 1, "they only came")
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual(self.called, [[BOB]], "Ann is there")
        post = self.up
        self.assertEqual(self.there[post]["content"], f"<@{BOB}>\n" + discord_film_night.BEGUN.format(name="Sintel (2010)", room=f"<#{SALON}>"))
        self.assertEqual((self.links_of(post), self.words(card)), ({"Join": WAY}, discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>")))

        self.voice(OWNER, SALON)            # from one window to another
        await self.settled()
        stopping = self.evenings._stopping[SERVER]
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual((self.evenings._stopping, stopping.cancelled()), ({}, True), "the next pause is counted from its own start")
        await asyncio.sleep(0.05)
        self.assertEqual((len(self.called), len(self.there), self.words(card)), (1, 2, discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>")))

        self.voice(OWNER, None)
        await self.settled()
        self.assertEqual(self.words(card), discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>"), "it may go on")
        await self.paused()
        self.assertEqual(self.words(card), f"It was shown in <#{SALON}>, and is over.")
        self.assertNotIn("Join", self.links_of(card))
        self.assertEqual((self.there[post]["content"], self.there[post]["components"]),
                         (f"**Sintel (2010)** was shown in <#{SALON}>, and is over.", []))
        self.assertEqual((film_nights.showings(), self.evenings._showings, self.called), ([], {}, [[BOB]]))
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual(len(self.there), 2, "that is another film")

    async def test_sharing_already_as_they_say_so(self):
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        await self.watch()
        card, parts = self.up, await self.panel()
        await self.push(parts["I'll show it"])
        self.assertEqual((self.called, self.words(card)), ([[ANN, BOB]], discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>")))
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.IT_IS_ON.format(room=f"<#{SALON}>")))

    async def test_pressed_twice_or_from_two_of_them(self):
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        await self.watch()
        card, parts = self.up, await self.panel()
        first = self.menu
        other, second = await self.panel(), self.menu
        self.menu = first
        await self.push(parts["I'll show it"], times=2)
        self.assertEqual((self.called, len(self.there)), ([[ANN, BOB]], 2))
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.IT_IS_ON.format(room=f"<#{SALON}>")))
        self.assertNotIn((OWNER, discord_film_night.YOURS_ALREADY.format(room=f"<#{SALON}>")), self.told)
        self.menu = second
        await self.push(other["I'll show it"])
        self.assertEqual((self.called, len(self.there)), ([[ANN, BOB]], 2))
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.YOURS_ALREADY.format(room=f"<#{SALON}>")))
        self.assertTrue(self.evenings.shown(SERVER, card).begun)

    async def test_not_in_a_channel_he_can_t_see(self):
        await self.watch()
        parts = await self.panel()
        shut = discord.PermissionOverwrite(view_channel=False)
        self.guild.get_channel(SALON)._overwrites = [discord.abc._Overwrites({
            "id": str(SERVER), "type": 0, "allow": "0", "deny": str(shut.pair()[1].value)})]
        await self.push(parts["In which voice channel?"], SALON)
        await self.push(parts["I'll show it"])
        self.assertEqual((self.told[-1], film_nights.showings()), ((OWNER, discord_film_night.CANT_SEE.format(room=f"<#{SALON}>")), []))
        await self.push(parts["In which voice channel?"], STUDY)
        await self.push(parts["I'll show it"])
        self.assertEqual(film_nights.showings()[0].room, STUDY)

    async def test_only_theirs_and_only_there(self):
        await self.showing()
        self.voice(ANN, SALON, shares=True)
        self.voice(OWNER, STUDY, shares=True)
        await self.settled()
        self.assertEqual((self.called, len(self.there)), ([], 1))

    async def test_whom_they_choose(self):
        await self.watch()
        parts = await self.panel()
        await self.push(parts["In which voice channel?"], STUDY)
        await self.push(parts["Whom shall I call?"], CY, OWNER, FRITZ, bots=(FRITZ,))
        await self.push(parts["I'll show it"])
        self.assertIn("aren't there yet: one person.", self.told[-1][1])
        [kept] = film_nights.showings()
        self.assertEqual((kept.room, kept.called, kept.host, kept.film, kept.in_words), (STUDY, (CY,), OWNER, "1", False))
        self.voice(OWNER, STUDY, shares=True)
        await self.settled()
        self.assertEqual(self.called, [[CY]])

    async def test_nobody_to_call(self):
        await self.watch()
        parts = await self.panel()
        await self.push(parts["In which voice channel?"], SALON)
        await self.push(parts["Whom shall I call?"])
        await self.push(parts["I'll show it"])
        self.assertNotIn("I call those", self.told[-1][1])
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual((self.called, self.there[self.up]["content"]),
                         ([], discord_film_night.BEGUN.format(name="Sintel (2010)", room=f"<#{SALON}>")))

    async def test_not_after_all(self):
        card = await self.showing()
        parts = await self.panel(on=card)
        self.assertEqual(list(parts), ["I don't show it after all"])
        self.assertTrue(self.told[-1][1].endswith(discord_film_night.YOURS_NOW.format(room=f"<#{SALON}>")))
        await self.push(parts["I don't show it after all"])
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.NOT_SHOWN))
        self.assertEqual((self.words(card), film_nights.showings()), ("A film · 15 min · PG", []))
        self.assertNotIn("Join", self.links_of(card))
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual((self.called, len(self.there)), ([], 1))

    async def test_over_by_the_time_they_say_so(self):
        card = await self.showing()
        parts = await self.panel(on=card)
        await self.evenings.off(SERVER, card)
        await self.push(parts["I don't show it after all"])
        self.assertEqual(self.told[-1], (OWNER, discord_film_night.OVER_ALREADY))

    async def test_another_film_in_its_place(self):
        first = await self.showing()
        await self.watch("plex:2")
        second = self.up
        parts = await self.panel(on=second)
        await self.push(parts["In which voice channel?"], STUDY)
        await self.push(parts["I'll show it"])
        self.assertEqual(self.words(first), "A film · 15 min · PG")
        self.assertIn(f"<#{STUDY}>", self.words(second))
        self.assertEqual([(one.card, one.name) for one in film_nights.showings()], [(second, "Sin City (2005)")])

    async def test_nobody_begins_it(self):
        card = await self.showing()
        self.clock[0] += discord_film_night.WAITS_S - 60
        self.assertAlmostEqual(await self.evenings._turn(), 60, delta=1)
        self.clock[0] += 61
        self.assertIsNone(await self.evenings._turn())
        self.assertEqual((self.words(card), film_nights.showings()), ("A film · 15 min · PG", []))

    async def test_an_evening_outlasts_a_restart_of_his(self):
        card = await self.showing()
        self.anew()
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual(self.called, [], "he has yet to log in")
        await self.logged_in()
        self.assertEqual((self.called, self.words(card)), ([[ANN, BOB]], discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>")))
        post = self.up
        self.anew()
        self.voice(OWNER, SALON)
        await self.logged_in()
        await self.paused()
        self.assertEqual((len(self.called), film_nights.showings()), (1, []))
        self.assertIn("is over", self.words(card))
        self.assertIn("is over", self.there[post]["content"])

    def anew(self) -> None:
        if self.evenings._keeping:
            self.evenings._keeping.cancel()
        self.bot.remove_listener(self.evenings.voice, "on_voice_state_update")
        self.evenings = discord_film_night.EVENINGS = discord_film_night.Evenings()
        discord_film_night.install(self.bot)

    async def logged_in(self) -> None:
        self.evenings.keep(self.bot)
        for _ in range(200):
            await asyncio.sleep(0.01)
            if self.evenings._loaded and not self.evenings._changed.is_set():
                break
        async with self.evenings._one_at_a_time[SERVER]:
            pass
        await asyncio.sleep(0.05)

    async def test_what_went_on_while_he_was_cut_off(self):
        await self.showing()
        await self.logged_in()
        self.bot._connection.parse_voice_state_update({
            "guild_id": str(SERVER), "channel_id": str(SALON), "user_id": str(OWNER), "session_id": "s", "deaf": False, "mute": False,
            "self_deaf": False, "self_mute": False, "self_stream": True, "self_video": False, "suppress": False})      # which is told nobody
        await self.settled()
        self.assertEqual(self.called, [])
        await self.logged_in()
        self.assertEqual(self.called, [[ANN, BOB]])

    async def test_the_card_says_so_while_plex_is_away(self):
        card = await self.showing()
        self.house.up = False
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual(self.words(card), discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>"))
        self.evenings._films.clear()
        self.voice(OWNER, None)
        await self.settled()
        with self.assertLogs("discord_film_night", "WARNING"):
            await self.paused()
        self.assertIn("is over", self.there[self.up]["content"], "what needs nothing of Plex is said")

    async def test_the_card_was_taken_away(self):
        await self.watch()
        card, parts = self.up, await self.panel()
        await self.push(parts["In which voice channel?"], SALON)
        del self.there[card]
        with self.assertLogs("discord_film_night", "WARNING"):
            await self.push(parts["I'll show it"])
        self.assertTrue(self.told[-1][1].startswith(discord_film_night.NOT_ON_IT.format(room=f"<#{SALON}>")))
        with self.assertLogs("discord_film_night", "WARNING"):
            self.voice(OWNER, SALON, shares=True)
            await self.settled()
        self.assertEqual(self.called, [[ANN, BOB]])

    async def test_he_couldn_t_say_that_it_has_begun(self):
        card = await self.showing()
        self.refuses[:] = [OUT]
        with self.assertLogs("discord_film_night", "WARNING"):
            self.voice(OWNER, SALON, shares=True)
            await self.settled()
        self.assertEqual((self.called, self.words(card)), ([], discord_film_night.IS_SHOWN.format(room=f"<#{SALON}>")))
        self.voice(OWNER, None)
        await self.settled()
        await self.paused()
        self.assertEqual((film_nights.showings(), self.there.keys()), ([], {card}))

    async def test_without_its_poster_where_he_may_put_none_up(self):
        may = discord.Permissions(view_channel=True, send_messages=True)
        self.server(may, may)
        card = await self.showing()
        self.assertEqual((self.there[card]["files"], [one for one in _within(self.there[card]["components"]) if one["type"] == 12]), ({}, []))

    async def test_a_card_that_was_put_up_in_words(self):
        await self.watch()
        card = self.up
        self.there[card] = {"content": "**📚 Sintel (2010)**", "components": self.there[card]["components"][0]["components"][-1:], "flags": 0,
                            "allowed_mentions": {"parse": []}, "files": {}}
        parts = await self.panel()
        await self.push(parts["In which voice channel?"], SALON)
        await self.push(parts["I'll show it"])
        self.assertTrue(film_nights.showings()[0].in_words)
        self.assertIn(f"\n\n🔔 <@{OWNER}> shows it in <#{SALON}>.", self.there[card]["content"])
        self.assertEqual(self.links_of(card)["Join"], WAY)

    async def test_somebody_who_was_forgotten_isn_t_called(self):
        await self.showing()
        self.assertTrue(privacy.forget_films(f"discord-{ANN}"))
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual(self.called, [[BOB]])

    async def test_whoever_shows_it_was_forgotten(self):
        card = await self.showing()
        self.assertTrue(privacy.forget_films(f"discord-{OWNER}"))
        self.voice(OWNER, SALON, shares=True)
        await self.settled()
        self.assertEqual((self.called, film_nights.showings(), self.evenings._showings, len(self.there)), ([], [], {}, 1))
        self.assertEqual(self.words(card), "A film · 15 min · PG")

    async def test_forgotten_just_as_it_begins(self):
        """What was read before that is not put back."""
        await self.showing()
        send = discord.abc.Messageable.send

        async def slow(*how, **more):
            for who in (ANN, OWNER):
                privacy.forget_films(f"discord-{who}")
            return await send(*how, **more)
        with patch.object(discord.abc.Messageable, "send", slow):
            self.voice(OWNER, SALON, shares=True)
            await self.settled()
        self.assertEqual((film_nights.showings(), len(self.called)), ([], 1))

    async def test_taken_back_while_fritz_db_is_busy(self):
        card = await self.showing()
        await self.logged_in()
        parts = await self.panel(on=card)
        with patch.object(film_nights, "over", side_effect=sqlite3.OperationalError("database is locked")), \
                self.assertLogs("discord_film_night", "WARNING"):
            await self.push(parts["I don't show it after all"])
            self.assertEqual(len(film_nights.showings()), 1)
            await self.logged_in()
            self.voice(OWNER, SALON, shares=True)
            await self.settled()
            self.assertEqual((self.called, len(self.there)), ([], 1), "it is he who knows, and not the file")
        self.assertIsNone(await self.evenings._turn())
        self.assertEqual((film_nights.showings(), self.evenings._unwritten), ([], set()), "and at his next start, either")

    async def test_fritz_db_was_busy_as_they_said_so(self):
        busy = sqlite3.OperationalError("database is locked")
        with patch.object(film_nights, "keep", side_effect=busy), self.assertLogs("discord_film_night", "WARNING"):
            await self.showing()
            self.assertLessEqual(await self.evenings._turn(), discord_film_night._AGAIN_S)
        self.assertEqual(film_nights.showings(), [])
        await self.evenings._turn()
        self.assertEqual([one.called for one in film_nights.showings()], [(ANN, BOB)])

    async def test_fritz_db_is_busy(self):
        busy = sqlite3.OperationalError("database is locked")
        with patch.object(film_nights, "keep", side_effect=busy), patch.object(film_nights, "showings", side_effect=busy), \
                patch.object(film_nights, "over", side_effect=busy), patch.object(film_nights, "begin", side_effect=busy), self.assertLogs("discord_film_night", "WARNING"):
            card = await self.showing()
            self.voice(OWNER, SALON, shares=True)
            await self.settled()
            self.assertEqual(self.called, [[ANN, BOB]])
            self.voice(OWNER, None)
            await self.settled()
            await self.paused()
        self.assertIn("is over", self.words(card))


class TestCalledToPlex(NightCase):
    async def test_those_chosen_once(self):
        await self.watch()
        card, parts = self.up, await self.panel()
        await self.push(parts["Whom shall I call?"], BOB, CY)
        await self.push(parts["Call them to Plex"])
        said = self.up
        self.assertEqual(self.there[said]["content"], f"<@{BOB}> <@{CY}>\n" + discord_film_night.IN_PLEX.format(name="Sintel (2010)"))
        self.assertEqual(self.links_of(said), {"Plex on a phone": "https://watch.plex.tv/", "Plex on a computer": "https://app.plex.tv/desktop/"})
        self.assertEqual((self.called, self.told[-1]), ([[BOB, CY]], (OWNER, discord_film_night.CALLED)))
        now = self.parts()
        self.assertTrue(now["Call them to Plex"]["disabled"])
        self.assertEqual([one["id"] for one in now["Whom shall I call?"]["default_values"]], [BOB, CY], "it shows whom they chose")
        await self.push(parts["Call them to Plex"])
        self.assertEqual(len(self.called), 1)
        self.assertEqual(film_nights.showings(), [])
        parts = await self.panel(on=card)       # and another beneath the same card
        await self.push(parts["Whom shall I call?"], CY)
        await self.push(parts["Call them to Plex"])
        self.assertEqual((self.told[-1], len(self.called)), ((OWNER, discord_film_night.CALLED_ALREADY), 1))
        await self.push(parts["Whom shall I call?"], CY, ANN)
        await self.push(parts["Call them to Plex"])
        self.assertEqual(self.called[1:], [[ANN]], "whoever wasn't yet")

    async def test_discord_won_t_have_it(self):
        await self.watch()
        parts = await self.panel()
        self.refuses[:] = [no(discord.Forbidden, 403, 50001)]
        await self.push(parts["Call them to Plex"])
        self.assertEqual((self.told[-1], self.called), ((OWNER, discord_film_night.WOULD_NOT.format(why="no")), []))
        for refusal in (OUT, OSError("no way there")):
            self.assertFalse(self.parts()["Call them to Plex"].get("disabled"), "it is there to press again")
            self.refuses[:] = [refusal]
            await self.push(self.parts()["Call them to Plex"])
            self.assertEqual(self.told[-1], (OWNER, discord_film_night.WOULD_NOT.format(why=discord_film_night.NO_ANSWER)))
        self.lost.append(OUT)               # it went up, and he doesn't hear of it
        await self.push(self.parts()["Call them to Plex"])
        await self.push(self.parts()["Call them to Plex"])
        self.assertEqual((self.called, self.told[-1]), ([[ANN, BOB]], (OWNER, discord_film_night.CALLED)))


class EveningCase(NightCase):
    def asked(self, who: int = ANN) -> discord_events.Here:
        author = {**_person(who)}
        message = discord.Message(state=self.bot._connection, channel=self.channel, data={
            **self._message(4000), "author": author,
            "member": {"roles": [], "joined_at": None, "deaf": False, "mute": False, "flags": 0}})
        return discord_events.Here(message, asyncio.get_running_loop())

    async def propose(self, film="sintel", start="in 2 hours", where="", **turn) -> str:
        here = self.asked()
        with patch.object(discord_events, "datetime", wraps=datetime.datetime) as clock:
            clock.now.side_effect = lambda zone=None: datetime.datetime.fromtimestamp(self.clock[0], zone)
            clock.fromtimestamp = datetime.datetime.fromtimestamp
            return await asyncio.to_thread(agent_tools.propose_film_night.invoke, {"film": film, "start": start, "where": where},
                                           {"metadata": {"events": here, **turn}})

    async def make(self) -> int:
        with patch.object(discord_events, "datetime", wraps=datetime.datetime) as clock:
            clock.now.side_effect = lambda zone=None: datetime.datetime.fromtimestamp(self.clock[0], zone)
            clock.fromtimestamp = datetime.datetime.fromtimestamp
            await self.press("Make it", ANN)
        return self.up

    async def evening(self, **asked) -> film_nights.Night:
        """One that is made, two hours from now."""
        self.nonces.clear()                 # each is another event
        self.assertIn("PROPOSED", await self.propose(**asked))
        await self.make()
        [night] = film_nights.expected()
        return night

    async def at(self, moment: float) -> float | None:
        self.clock[0] = moment
        return await self.evenings._turn()


class TestTheEvening(EveningCase):
    async def test_from_the_word_to_the_card(self):
        said = await self.propose()
        self.assertTrue(said.startswith("PROPOSED, not made"), said)
        proposal = self.up
        [shown] = self.there[proposal]["embeds"]
        self.assertEqual((shown["title"], shown["description"]), ("Film night: Sintel (2010)", "A film · 15 min · PG"))
        self.assertEqual(film_nights.expected(), [])
        await self.make()
        event = self.events[EVENT]
        self.assertEqual((event["name"], event["entity_type"]), ("Film night: Sintel (2010)", 3))
        self.assertTrue(event["image"].startswith("data:image/png;base64,"))
        self.assertIn(discord_events.ITS_CARD, self.there[proposal]["content"])
        [night] = film_nights.expected()
        self.assertEqual(night[:4], (EVENT, SERVER, CHANNEL, "1"))
        self.assertEqual(night.starts % 60, 0)

        self.assertAlmostEqual(await self.evenings._turn(), discord_film_night._LOOKS_EVERY_S, delta=1)
        self.assertAlmostEqual(await self.at(self.clock[0] + 60), discord_film_night._LOOKS_EVERY_S - 60, delta=1)
        self.http.get_scheduled_event.assert_awaited_once()
        self.assertLessEqual(await self.at(night.starts - 30), 31)
        self.assertEqual(len(self.there), 1)
        self.assertIsNone(await self.at(night.starts + 1))
        self.assertEqual(self.says()[:3], ["## 📚 Sintel (2010)", f"🔔 It is time for the film night: https://discord.com/events/{SERVER}/{EVENT}",
                                           "A film · 15 min · PG"])
        self.assertEqual((self.there[self.up]["files"], self.buttons()), ({"poster.jpg": self.house.poster}, {"Watch together": "fritz:plex:together:1"}))
        self.assertEqual((self.called, film_nights.expected(), len(self.there)), ([], [], 2))
        await self.at(night.starts + 90)
        self.assertEqual(len(self.there), 2)

    async def test_in_a_voice_channel_it_leads_there(self):
        night = await self.evening(where="The Salon")
        self.assertIn(discord_events.START_IT, self.there[self.up]["content"])
        await self.at(night.starts)
        self.assertEqual(self.links_of(self.up)["Join"], WAY)

    async def test_it_was_called_off(self):
        night = await self.evening()
        self.events.clear()
        self.assertIsNone(await self.at(night.starts))
        self.assertEqual((len(self.there), film_nights.expected()), (1, []))
        night = await self.evening()
        self.events[EVENT]["status"] = 4
        self.assertIsNone(await self.evenings._turn())
        self.assertEqual(film_nights.expected(), [])

    def move(self, starts: int) -> None:
        self.events[EVENT]["scheduled_start_time"] = datetime.datetime.fromtimestamp(starts, datetime.timezone.utc).isoformat()

    async def test_it_was_put_off_or_brought_forward(self):
        night = await self.evening()
        self.move(night.starts + 7200)
        self.assertEqual(await self.at(night.starts), discord_film_night._LOOKS_EVERY_S)
        self.assertEqual((len(self.there), film_nights.expected()[0].starts), (1, night.starts + 7200))
        self.move(night.starts + 3600)
        self.assertIsNone(await self.at(night.starts + 3601))
        self.assertEqual((len(self.there), film_nights.expected()), (2, []))

    async def test_he_was_off_at_its_time(self):
        night = await self.evening()
        self.assertIsNone(await self.at(night.starts + discord_film_night.LATE_S))
        self.assertEqual(len(self.there), 2)
        night = await self.evening()
        self.assertIsNone(await self.at(night.starts + discord_film_night.LATE_S + 1))
        self.assertEqual((len(self.there), film_nights.expected()), (3, []))

    async def test_discord_is_away_or_won_t_have_it(self):
        night = await self.evening()
        self.refuses[:] = [None, OUT]
        with self.assertLogs("discord_film_night", "WARNING"):
            self.assertEqual(await self.at(night.starts), discord_film_night._AGAIN_S)
        self.assertEqual(len(self.there), 1)
        self.assertIsNone(await self.at(night.starts + 60))
        self.assertEqual(len(self.there), 2)
        night = await self.evening()
        self.refuses[:] = [None, no(discord.Forbidden, 403, 50001)]
        with self.assertLogs("discord_film_night", "WARNING"):
            self.assertIsNone(await self.at(night.starts))
        self.assertEqual(film_nights.expected(), [])

    async def test_an_answer_that_was_lost(self):
        night = await self.evening()
        self.lost.append(OUT)
        with self.assertLogs("discord_film_night", "WARNING"):
            self.assertEqual(await self.at(night.starts), discord_film_night._AGAIN_S)
        self.assertIsNone(await self.at(night.starts + 60))
        self.assertEqual((len(self.there), film_nights.expected()), (2, []))

    async def test_not_where_it_was_ended_since(self):
        night = await self.evening()
        self.assertFalse(night.owners)
        plex_guests.switch_off(SERVER)
        self.assertIsNone(await self.at(night.starts))
        self.assertEqual((len(self.there), film_nights.expected()), (1, []))
        event = discord.ScheduledEvent(state=self.bot._connection, data=self.events[EVENT])
        await self.evenings.expect(event, CHANNEL, "1", OWNER)
        self.assertTrue(film_nights.expected()[0].owners)
        await self.evenings._turn()
        self.assertEqual(len(self.there), 2, "his owner may ask anywhere")

    async def test_discord_refuses_the_card(self):
        night = await self.evening()
        self.refuses[:] = [None, no(discord.HTTPException, 400, 50035)]
        with self.assertLogs("discord_film_night", "WARNING"):
            await self.at(night.starts)
        self.assertTrue(self.there[self.up]["content"].startswith("**📚 Sintel (2010)**\n\n🔔 It is time"))
        self.assertEqual(self.there[self.up]["files"], {"poster.jpg": self.house.poster})

    async def test_the_evening_is_called_without_plex(self):
        night = await self.evening(where="The Salon")
        self.house.up = False
        await self.at(night.starts)
        said = self.there[self.up]["content"]
        self.assertIn(f"It is time for **Film night: Sintel (2010)**: https://discord.com/events/{SERVER}/{EVENT}", said)
        self.assertIn("It may be off or asleep.", said)
        self.assertNotIn("Wake that PC", said)
        self.assertEqual(self.links_of(self.up), {"Join": WAY})
        for how in ((fritz_utils, "PLEX_ENABLED", False), (plex_guests, "look", lambda key: (_ for _ in ()).throw(plex_client.NotFound()))):
            self.house.up = True
            night = await self.evening()
            with patch.object(*how):
                await self.at(night.starts)
            self.assertTrue(self.there[self.up]["content"].endswith(discord_film_night.NOT_MINE), how)

    async def test_fritz_db_is_busy_once_it_is_up(self):
        night = await self.evening()
        with patch.object(film_nights, "done", side_effect=sqlite3.OperationalError("locked")), self.assertRaises(sqlite3.Error):
            await self.at(night.starts)
        self.assertEqual(len(self.there), 2)
        self.assertIsNone(await self.at(night.starts + 60))
        self.assertEqual((len(self.there), film_nights.expected()), (2, []))

    async def test_a_server_that_is_out_of_reach(self):
        night = await self.evening()
        with patch.object(self.bot, "get_guild", return_value=None):
            self.assertEqual(await self.evenings._turn(), discord_film_night._LOOKS_EVERY_S)
            self.assertEqual(await self.at(night.starts), discord_film_night._AGAIN_S)
            self.assertIsNone(await self.at(night.starts + discord_film_night.LATE_S + 1))
        self.assertEqual(film_nights.expected(), [])

    async def test_he_keeps_the_time_himself(self):
        """From his login on, and again as one is made."""
        self.evenings.keep(self.bot)
        await asyncio.sleep(0.05)
        night = await self.evening()
        await asyncio.sleep(0.05)
        self.http.get_scheduled_event.assert_awaited()
        self.clock[0] = night.starts + 1
        self.evenings._changed.set()
        for _ in range(100):
            await asyncio.sleep(0.01)
            if len(self.there) > 1:
                break
        self.assertEqual(len(self.there), 2)
        self.assertFalse(self.evenings._keeping.done())

    async def test_one_that_can_t_be_kept_says_nothing_of_a_card(self):
        await self.propose()
        with patch.object(film_nights, "expect", side_effect=sqlite3.OperationalError("locked")), self.assertLogs("discord_events", "WARNING"):
            await self.make()
        self.assertNotIn(discord_events.ITS_CARD, self.there[self.up]["content"])
        self.assertIn(EVENT, self.events)

    async def test_an_event_that_is_no_film_night_is_as_it_was(self):
        with patch.object(discord_events, "datetime", wraps=datetime.datetime) as clock:
            clock.now.side_effect = lambda zone=None: datetime.datetime.fromtimestamp(self.clock[0], zone)
            clock.fromtimestamp = datetime.datetime.fromtimestamp
            await asyncio.to_thread(self.asked().propose, "The raid", "in 2 hours", "", None, "")
        self.assertRegex(self.buttons()["Make it"], r"^fritz:event:make:\d+:\d+:\d+:0$")
        await self.make()
        self.assertNotIn(discord_events.ITS_CARD, self.there[self.up]["content"])
        self.assertEqual(film_nights.expected(), [])

    async def test_a_poster_that_is_no_picture(self):
        self.house.poster = b"\xff\xd8JPEG"
        with self.assertLogs("discord_events", "WARNING"):
            await self.propose()
        [picture] = self.there[self.up]["files"].values()
        self.assertEqual(Image.open(io.BytesIO(picture)).size, (1200, 480))


class TestHisTool(EveningCase):
    async def test_which_film(self):
        self.house.films += [_film("8", "Dune", year=1984), _film("9", "Dune", year=2021)]
        said = await self.propose("dune")
        self.assertTrue(said.startswith("FAILED: more than one answers to that") and '"Dune": film, 1984' in said and '"Dune": film, 2021' in said, said)
        self.assertTrue((await self.propose("Heidi")).startswith("FAILED: nothing in the library answers to that"))
        self.assertTrue((await self.propose("since we moved")).startswith("FAILED: nothing"), "one of theirs from home")
        self.assertEqual(self.there, {})
        said = await self.propose("dune (2021)")
        self.assertTrue(said.startswith("PROPOSED") and said.endswith('\nThe film it is of: - "Dune": film, 2021, 15 minutes'), said)
        self.assertTrue(self.buttons()["Make it"].endswith(":9"))
        self.house.up = False
        said = await self.propose()
        self.assertIn("Wake that PC, or start Plex Media Server on it. Tell them that, and don't try again now.", said)

    async def test_for_how_long(self):
        for title, hours in ((_film(), 1.0), (_film(duration=124 * 60_000), 3.0), (_film(duration=90 * 60_000), 2.0),
                             (_episode("4", "The Sinking"), 1.5), (_show("3", "The Long Way"), None), (_film(duration=None), None)):
            here = self.asked()
            with patch.object(here, "propose") as proposed:
                here.film_night(plex_client._title(title), "friday 20:00", "")
            self.assertEqual(proposed.call_args.args[3], hours, title)

    async def test_a_name_that_is_too_long(self):
        here = self.asked()
        with patch.object(here, "propose") as proposed:
            here.film_night(plex_client._title(_film(name="A very long title " * 9)), "friday 20:00", "")
        self.assertEqual((len(proposed.call_args.args[0]), proposed.call_args.args[0][-1]), (discord_events.NAME_CHARS, "…"))

    async def test_not_after_the_owner_s_mail(self):
        with patch.object(google_mcp, "read_this_turn", return_value=True):
            self.assertEqual(await self.propose(), f"FAILED: {google_mcp.NOT_AFTER_READING}")
        self.assertEqual(self.house.to("here", "/hubs/search"), [])

    def test_who_is_offered_it(self):
        def offered(who, **more) -> bool:
            offer = mister_fritz._offered_to({"user_id": who, "surface": "discord", **more})
            keys.setdefault(offer.key, set()).add(here := "propose_film_night" in offer.tools)
            return here
        keys = {}
        there = object()
        self.assertEqual([offered("discord-1", events=there), offered(f"discord-{BOB}", events=there, plex=True)], [True, True])
        self.assertEqual([offered("discord-1"), offered(f"discord-{BOB}", events=there), offered(f"discord-{BOB}", plex=True)], [False] * 3)
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            self.assertFalse(offered("discord-1", events=there))
        self.assertTrue(all(len(said) == 1 for said in keys.values()), "or a tool set is served that was another's")
        for known in (mister_fritz.TOOL_NOTICES, mister_fritz.TOOL_ACTS, mister_fritz._WORDS_TOOLS):
            self.assertIn("propose_film_night", known)
        self.assertIn("The time you give as start is read in", agent_tools.propose_film_night.description)


class TestTheWordsForATitle(FilmCase):
    def test_a_year_after_it(self):
        self.house.films = [_film("8", "Dune", year=1984), _film("9", "Dune", year=2021), _film("10", "Dunes of Mars", year=2021)]

        def keys(words) -> list[str]:
            return [one.key for one in plex_guests.meant(words, 9)]
        self.assertEqual((keys("dune"), keys("Dune (2021)"), keys("dune  (1984)")), (["8", "9", "10"], ["9"], ["8"]))
        self.assertEqual((keys("Dunes of Mars"), keys("dune (1999)")), (["10"], ["8", "9", "10"]), "he shows what there is")
        self.house.films = [*(_film(str(20 + n), f"Dune, part {n}", year=2000 + n) for n in range(12)), *self.house.films]
        self.assertEqual((keys("Dune (2021)"), len(keys("dune"))), (["9"], 9), "however far down the list it is")

    async def test_in_watch_too(self):
        self.house.films = [_film("8", "Dune", year=1984), _film("9", "Dune", year=2021)]
        await self.watch("Dune (2021)")
        self.assertEqual(self.says()[0], "## 📚 Dune (2021)")


class TestAVideoOfYoutubes(FilmCase):
    async def test_every_address_a_video_has(self):
        for link in ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ?si=who-shared-it&t=42", "http://youtube.com/watch?v=dQw4w9WgXcQ&t=1",
                     "https://m.youtube.com/watch?app=desktop&v=dQw4w9WgXcQ", "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
                     "https://youtube.com/live/dQw4w9WgXcQ", "  https://music.youtube.com/watch?v=dQw4w9WgXcQ&list=RD",
                     "youtu.be/dQw4w9WgXcQ", "www.youtube.com/watch?v=dQw4w9WgXcQ"):
            await self.watch(link, who=BOB)
            said = self.there[self.up]["content"]
            self.assertEqual(said.count("https://www.youtube.com/watch?v=dQw4w9WgXcQ"), 2, link)
            self.assertNotIn("who-shared-it", said)
            self.assertEqual(self.links(), {"Watch Together": discord_plex.WATCH_TOGETHER})
        self.assertEqual((self.told, self.house.asked), ([], []), "nothing of his owner's is in it, so it is anybody's")

    async def test_any_other_link(self):
        for link in ("https://www.youtube.com/@somebody", "https://youtu.be/", "https://youtube.com.example.org/watch?v=dQw4w9WgXcQ",
                     "https://example.org/?u=https://youtu.be/dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQtoolong"):
            await self.watch(link)
            self.assertEqual(self.told[-1], (ANN, discord_plex.NO_LINKS), link)
        self.assertEqual(self.there, {})


class TestWhatIsKept(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        patched = patch.object(fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db"))
        patched.start()
        self.addCleanup(patched.stop)

    def test_one_showing_a_server(self):
        one = film_nights.Showing(1, 2, 3, True, "4", "Sintel", 5, 6, (7, 8), 9)
        film_nights.keep(one._replace(card=33))
        film_nights.keep(one)
        film_nights.keep(other := one._replace(guild=11, called=(), begun=True, post=12))
        self.assertEqual(film_nights.showings(), [one, other])
        film_nights.over(1)
        self.assertEqual(film_nights.showings(), [other])

    def test_who_is_forgotten(self):
        one = film_nights.Showing(1, 2, 3, False, "4", "Sintel", 5, 6, (7, 8), 9)
        film_nights.keep(one)
        self.assertEqual([film_nights.export(who) for who in ("discord-6", "discord-7", "discord-9", "web-7")], [[1], [1], [], []])
        for nobody in ("discord-9", "web-7", "7", ""):
            self.assertFalse(film_nights.forget(nobody), nobody)
        self.assertTrue(film_nights.forget("discord-7"))
        self.assertEqual(film_nights.showings(), [one._replace(called=(8,))])
        self.assertTrue(film_nights.forget("discord-6"))
        self.assertEqual(film_nights.showings(), [])

    def test_whoever_may_ask_no_more_comes_to_no_evening_there(self):
        import time
        there = film_nights.Evening(SERVER, 1, 2, False, "1", "Sintel", "ab" * 8, int(time.time()) + 99, ANN, (ANN, BOB, CY))
        for one in (there, elsewhere := there._replace(guild=SERVER + 1, room="cd" * 8, card=3)):
            film_nights.on(one)
        told = []
        with patch.object(film_nights, "struck", told.append):
            self.assertTrue(film_nights.uninvite(SERVER, f"discord-{BOB}"))
            for nobody in (f"discord-{BOB}", "discord-77", f"web-{CY}", str(CY), ""):
                self.assertFalse(film_nights.uninvite(SERVER, nobody), nobody)
            self.assertFalse(film_nights.uninvite(5, f"discord-{CY}"), "no evening is on there")
        self.assertEqual(told, [BOB])
        self.assertEqual(film_nights.evenings(), [there._replace(people=(ANN, CY)), elsewhere])

    def test_what_has_begun(self):
        one = film_nights.Showing(1, 2, 3, False, "4", "Sintel", 5, 6, (7, 8), 9)
        film_nights.keep(one)
        self.assertIsNone(film_nights.begin(1, 33), "another card's")
        self.assertEqual(film_nights.begin(1, 3), (7, 8))
        film_nights.said(1, 3, 77)
        self.assertFalse(film_nights.forget("discord-7"), "whom to call is kept no longer")
        self.assertEqual(film_nights.showings(), [one._replace(called=(), begun=True, post=77)])
        film_nights.over(1)
        film_nights.said(1, 3, 78)
        self.assertEqual((film_nights.begin(1, 3), film_nights.showings()), (None, []), "it doesn't come back")


class TestItsPicture(unittest.TestCase):
    def test_the_poster_is_on_the_night_s_cover(self):
        plain, with_it = (Image.open(io.BytesIO(one)).convert("RGB") for one in
                          (discord_pictures.cover(3), discord_pictures.film_cover(3, _jpeg("#00ff00"))))
        self.assertEqual(plain.size, with_it.size)
        middle = with_it.getpixel((204, 240))
        self.assertTrue(middle[1] > 240 and max(middle[0], middle[2]) < 20, middle)
        self.assertEqual([plain.getpixel(at) for at in ((600, 252), (1100, 60), (400, 240))],
                         [with_it.getpixel(at) for at in ((600, 252), (1100, 60), (400, 240))], "the rest is as it was")

    def test_what_is_no_poster(self):
        kept = io.BytesIO()
        Image.new("L", (2500, 2000)).save(kept, "PNG")
        for bad in (b"", b"\xff\xd8JPEG", kept.getvalue()):
            self.assertRaises((ValueError, OSError), discord_pictures.film_cover, 3, bad)
