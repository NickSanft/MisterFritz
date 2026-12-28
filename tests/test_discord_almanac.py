"""Tests for the post he keeps in a server (plan 28, F34): discord_almanac.py
and tyria_board.py, down to what Discord is sent."""
import re
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import aiohttp
import discord
import httpx

import almanac
import bot_commands
import discord_almanac
import discord_table
import fritz_utils
import gw2_client
import gw2_tools
import privacy
import tables
import tyria_board
from discord_almanac import ALMANAC, next_time
from stand_ins import with_his_commands
from table_case import ANN, BOB, CABIN, CHANNEL, KEEPER, MOD, SERVER, TableCase, no

DAY, WEEK = 86400, 7 * 86400
LISTED = ["Daily Fractals, today: Daily Recommended Fractal—Scale 32; Daily Recommended Fractal—Scale 5; Daily Tier 4 Chaos; "
          "Daily Tier 1 Chaos; Daily Tier 4 Deepstone",
          "Daily End of Dragons, today: Daily Echovald Wilds Forager; Wandering Cantha",
          "Daily Raid Bounties, today: Raid Bounty: Xera", "Daily Fractals, tomorrow: Daily Tier 4 Nightmare"]


def at(*when) -> datetime:
    return datetime(*when, tzinfo=timezone.utc)


class AlmanacCase(TableCase):
    """It is Friday 15 January 2027, 08:00 UTC."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.events, self.lists = [], list(LISTED)
        self.http.get_scheduled_events = AsyncMock(side_effect=lambda *_: self.events)
        patched = patch.object(gw2_tools, "_category_dailies", side_effect=lambda: self.lists)
        self.dailies = patched.start()
        self.addCleanup(patched.stop)

    def event(self, name: str, days: float, channel=None, status=1) -> dict:
        number = next(self.numbers)
        starts = datetime.fromtimestamp(self.clock[0], timezone.utc) + timedelta(days=days)
        return {"id": str(number), "guild_id": str(SERVER), "channel_id": channel and str(channel), "name": name, "description": "",
                "scheduled_start_time": starts.isoformat(), "scheduled_end_time": (starts + timedelta(hours=1)).isoformat(),
                "privacy_level": 2, "status": status, "entity_type": 2 if channel else 3, "entity_id": None,
                "entity_metadata": None if channel else {"location": "here"}, "image": None}

    async def here(self, what="week", who=KEEPER, channel=CHANNEL) -> int:
        await self.run_command("almanac_here", who, channel, what=what)
        return self.up

    @property
    def kept(self) -> tables.Table | None:
        return tables.there("almanac", SERVER)


class TestTheWeekAhead(AlmanacCase):
    async def test_it_goes_up_and_the_next_takes_its_place(self):
        first = await self.here()
        self.assertEqual(self.there[first]["flags"] & 4096, 4096, "it makes no sound")
        self.assertEqual(self.told[-1][0], KEEPER)
        self.assertIn(f"<t:{int(at(2027, 1, 18, 0, 12).timestamp())}:F>", self.told[-1][1])
        self.assertEqual(list(self.there[first]["files"]), ["tonight.png"])
        await self.later(at(2027, 1, 18, 0, 11).timestamp() - self.clock[0])
        self.assertEqual(self.up, first)
        await self.later(60)
        self.assertEqual((first in self.there, self.up > first), (False, True))
        self.assertEqual([did for did, _ in self.did], ["send", "send", "delete"], "the new one before the old one goes")
        self.assertEqual((self.kept.message, self.kept.ends), (self.up, at(2027, 1, 25, 0, 12).timestamp()))

    async def test_what_is_in_it(self):
        self.events = [self.event("Too late", 8), self.event("Raid [night](https://evil.example) @everyone", 2),
                       self.event("Sooner", 1, CHANNEL), self.event("In the cabin", 1, CABIN), self.event("Called off", 1, status=4)]
        await self.here()
        said = self.says()
        self.assertTrue(said[0].endswith("The week ahead"))
        full = re.search(r"next full moon is <t:(\d+):D>", said[1])
        self.assertEqual(datetime.fromtimestamp(int(full[1]), timezone.utc).date(), at(2027, 1, 22).date())
        self.assertIn("The moon tonight: the first quarter.", said[1])
        its = said[2].split("\n")
        self.assertEqual(len(its), 2, its)
        self.assertRegex(its[0], rf"^<t:\d+:F> \[Sooner\]\(https://discord.com/events/{SERVER}/\d+\)$")
        self.assertNotRegex(its[1], r"[^\\]\](?!\(https://discord)|https://evil|@everyone")

    async def test_the_calendar_is_empty_or_not_to_be_had(self):
        await self.here()
        self.assertEqual(self.says()[2], "Nothing is on the server's calendar for the next seven days.")
        self.http.get_scheduled_events.side_effect = no(discord.Forbidden, 403, 50001)
        await self.here()
        self.assertEqual(self.says()[2], "What is on the server's calendar I couldn't read just now.")

    async def test_a_full_calendar_fits(self):
        self.events = [self.event("[]*_" * 25, n / 10) for n in range(1, 30)]
        await self.here("both")
        for who in range(2000, 2040):
            tables.sit(self.kept.id, f"discord-{who}", **{"in": True})
        await self.press("Count me in")
        self.assertIn("and 23 more", self.says()[2])
        self.assertIn("and 16 more", self.says()[5])
        self.assertLess(sum(map(len, self.says())), 4000)

    def test_the_year_s_days_are_told_a_week_before(self):
        [solstice] = [when for name, when in almanac.seasons(2027) if when.month == 12]
        for before, told in ((timedelta(days=6, hours=23), True), (timedelta(days=7, hours=1), False), (timedelta(hours=-1), False)):
            self.assertEqual("solstice" in discord_almanac._sky(solstice - before), told, before)

    def test_when_the_next_is_due(self):
        for what, now, due in (("week", at(2027, 1, 18, 0, 11), at(2027, 1, 18, 0, 12)), ("week", at(2027, 1, 18, 0, 12), at(2027, 1, 25, 0, 12)),
                               ("week", at(2027, 1, 24, 23, 59), at(2027, 1, 25, 0, 12)), ("tyria", at(2027, 1, 18, 0, 11), at(2027, 1, 18, 0, 12)),
                               ("both", at(2027, 1, 18, 0, 12), at(2027, 1, 19, 0, 12))):
            self.assertEqual(next_time(what, now), due, (what, now))

    async def test_where_it_may_attach_no_picture_it_has_none(self):
        self.server(*[discord.Permissions(view_channel=True, send_messages=True)] * 2)
        await self.here()
        self.assertNotIn("files", self.there[self.up])
        await self.run_command("almanac_stop", KEEPER)
        self.assertEqual((self.buttons(), "This was the last" in self.says()[-1]), ({}, True))


class TestTonightInTyria(AlmanacCase):
    async def test_what_is_in_it(self):
        await self.here("tyria")
        said = self.says()
        self.assertEqual(said[1], "**Fractals** Chaos · Deepstone\n**Recommended fractals** scales 5, 32\n**Raid bounties** Xera\n"
                                  "**Dailies** Echovald Wilds Forager · Wandering Cantha")
        self.assertIn(f"**Tequatl the Sunless** <t:{int(at(2027, 1, 15).timestamp())}:t>", said[2])
        self.assertNotIn("files", self.there[self.up])
        self.assertEqual(self.kept.ends, at(2027, 1, 16, 0, 12).timestamp())

    def test_each_boss_comes_when_the_game_has_it(self):
        """The core ones by turns, one every quarter of an hour, as the wiki has it."""
        minutes = sorted(int(first[:2]) * 60 + int(first[3:]) + again * every * 60 for _, first, every in tyria_board._OTHERS
                         for again in range(24 // every))
        self.assertEqual(len(minutes), len(set(minutes)), "two at once")
        self.assertEqual(minutes[:12], list(range(0, 180, 15)))
        self.assertTrue(all(len(hours) == 6 for _, hours in tyria_board._BIG))
        told = {datetime.fromtimestamp(int(when), timezone.utc).date() for when in re.findall(r"<t:(\d+):t>", tyria_board.bosses(at(2027, 1, 15)))}
        self.assertEqual(told, {at(2027, 1, 15).date()})

    def test_the_day_can_t_be_listed(self):
        for wrong in (gw2_client.Unavailable("x"), httpx.ReadTimeout("x"), None):
            with patch.object(gw2_tools, "_category_dailies", side_effect=wrong, return_value=[]):
                self.assertEqual(tyria_board.dailies(), tyria_board.NOT_LISTED)

    async def test_not_listed_yet_he_looks_again_for_a_while(self):
        first = await self.here("tyria")
        self.lists = []
        self.clock[0] = at(2027, 1, 16, 0, 12).timestamp()
        with self.assertLogs("discord_table", "WARNING"):
            await self.later(0)
            await self.later(60)
        self.assertEqual(self.up, first)
        self.lists = list(LISTED)
        await self.later(120)
        self.assertGreater(self.up, first)
        self.assertIn("Chaos", self.says()[1])

    async def test_and_then_goes_without(self):
        first = await self.here("tyria")
        self.lists = []
        self.clock[0] = at(2027, 1, 16, 0, 27).timestamp()
        await self.later(0)
        self.assertGreater(self.up, first)
        self.assertEqual(self.says()[1], tyria_board.NOT_LISTED)

    async def test_who_is_in_tonight(self):
        await self.here("both")
        asked = self.http.get_scheduled_events.await_count, self.dailies.call_count
        for who in (ANN, BOB):          # one after the other: they are named as they came
            await self.press("Count me in", who)
        self.assertEqual(self.says()[5], f"**In tonight:** <@{ANN}>, <@{BOB}>")
        await self.press("Count me in", ANN)
        self.assertEqual(self.says()[5], f"**In tonight:** <@{BOB}>")
        self.assertEqual((self.http.get_scheduled_events.await_count, self.dailies.call_count), asked, "nothing is asked for again")
        self.assertEqual(privacy.export_games(f"discord-{BOB}")["tables"][0]["said"], {"in": True})
        await self.later(DAY)
        self.assertEqual(self.says()[5], "Who is in tonight? Nobody has said yet.")
        self.assertEqual(self.kept.seats, {})

    async def test_switched_off_here_only_the_week_is_left_of_it(self):
        await self.here("both")
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            await self.later(DAY)
        self.assertEqual((self.kept.state["what"], list(self.buttons())), ("week", ["Stop"]))
        self.assertEqual(self.kept.ends, at(2027, 1, 18, 0, 12).timestamp())
        last = await self.here("tyria")
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            await self.later(DAY)
        self.assertEqual((self.kept, self.up, self.buttons()), (None, last, {}))

    def test_what_can_be_asked_for(self):
        self.assertEqual([value for _, value in discord_almanac.offered()], ["week", "tyria", "both"])
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            self.assertEqual([value for _, value in discord_almanac.offered()], ["week"])


class TestOnlyWhereItIsAskedFor(AlmanacCase):
    async def test_only_who_manages_the_server(self):
        for who in (ANN, MOD, 1):
            await self.run_command("almanac_here", who)
            self.assertEqual(self.told.pop(), (who, discord_almanac.NOT_THEIRS))
            await self.run_command("almanac_stop", who)
            self.assertEqual(self.told.pop(), (who, discord_almanac.NOT_THEIRS))
        self.assertEqual((self.there, self.kept), ({}, None))

    async def test_there_is_one_in_a_server(self):
        first = await self.here()
        second = await self.here("tyria", channel=CABIN)
        self.assertEqual(list(self.there), [second])
        self.assertNotEqual(first, second)
        self.assertEqual((self.kept.channel, self.kept.state["what"]), (CABIN, "tyria"))
        await self.later(DAY)
        self.assertEqual(len(self.there), 1)

    async def test_what_he_lacks_is_said(self):
        self.may = discord.Permissions(send_messages=True)
        await self.here_and_told("View Channel")
        self.may = discord.Permissions.none()
        await self.here_and_told("View Channel and Send Messages")
        self.may = discord.Permissions(view_channel=True, send_messages=True)
        self.refuses = [no(discord.Forbidden, 403, 50001)]
        await self.here_and_told("Send Messages")

    async def here_and_told(self, lacks: str) -> None:
        await self.run_command("almanac_here", KEEPER)
        self.assertEqual(self.told[-1], (KEEPER, discord_almanac.I_LACK.format(lacks=lacks)))
        self.assertEqual((self.there, self.kept), ({}, None))

    async def test_a_new_one_that_can_t_go_up_leaves_the_old(self):
        first = await self.here()
        self.refuses = [no(discord.DiscordServerError, 503, 0)]
        with self.assertRaises(discord.DiscordServerError):
            await self.run_command("almanac_here", KEEPER)
        self.assertEqual((list(self.there), self.kept.message), ([first], first))

    async def test_stop(self):
        first = await self.here("both")
        await self.press("Stop", BOB)
        self.assertEqual(self.told[-1], (BOB, discord_almanac.NOT_THEIRS))
        await self.press("Stop", KEEPER)
        self.assertEqual((self.told[-1], self.kept, self.buttons(first)), ((KEEPER, discord_almanac.STOPPED), None, {}))
        self.assertIn("This was the last", self.says(first)[-1])
        await self.later(WEEK)
        self.assertEqual(list(self.there), [first])
        await self.run_command("almanac_stop", KEEPER)
        self.assertEqual(self.told[-1], (KEEPER, discord_almanac.NONE))
        second = await self.here()
        await self.run_command("almanac_stop", KEEPER)
        self.assertEqual((self.told[-1][1], self.kept, self.buttons(second)), (discord_almanac.STOPPED, None, {}))

    async def test_whoever_set_it_up_may_stop_it_though_they_manage_it_no_longer(self):
        await self.here()
        with patch.dict("table_case.RIGHTS", {KEEPER: discord.Permissions.none()}):
            await self.press("Stop", KEEPER)
        self.assertIsNone(self.kept)

    async def test_it_can_be_stopped_though_its_post_is_gone(self):
        self.there.pop(await self.here())
        await self.run_command("almanac_stop", KEEPER)
        self.assertEqual((self.told[-1][1], self.kept), (discord_almanac.STOPPED, None))

    async def test_only_those_who_manage_a_server_are_offered_it(self):
        bot = await with_his_commands()
        asked = {command.name: command.to_dict(bot.tree) for command in bot.tree.get_commands()}
        self.assertEqual(asked["almanac"]["default_member_permissions"], discord.Permissions(manage_guild=True).value)
        for name in ("almanac", "whoisfritz", "whereintyria", "initiative"):
            self.assertEqual(asked[name]["contexts"], [0], "in a server alone")

    def test_every_word_of_it_is_left_to_who_asked(self):
        self.assertEqual(bot_commands.discord_almanac.ALMANAC, ALMANAC)
        self.assertIs(discord_table.GAMES["almanac"], ALMANAC)


class TestHowLongItGoesOn(AlmanacCase):
    async def weeks(self, many: int) -> None:
        for _ in range(many):
            await self.later(self.kept.ends - self.clock[0])

    async def test_after_eight_weeks_it_asks_and_a_week_later_it_lapses(self):
        await self.here()
        await self.weeks(8)
        self.assertEqual(list(self.buttons()), ["Stop"])
        await self.weeks(1)
        self.assertEqual(list(self.buttons()), ["Go on", "Stop"])
        lapses = re.search(r"it ends <t:(\d+):R>", self.says()[3])
        self.assertEqual(int(lapses[1]), int(self.kept.ends))
        last = self.up
        await self.weeks(1)
        self.assertEqual((self.kept, self.up, self.buttons(last)), (None, last, {}))
        self.assertIn("This was the last", self.says(last)[-1])

    async def test_a_daily_one_asks_for_a_week_and_no_longer(self):
        await self.here("tyria")
        await self.later(56 * DAY)
        lapses, days = self.kept.state["lapses"], 0
        while self.kept and days < 30:
            self.assertIn(f"it ends <t:{int(lapses)}:R>", self.says()[4])
            await self.weeks(1)         # until the next, which is tomorrow's
            days += 1
        self.assertEqual((days, self.clock[0]), (8, lapses))

    async def test_he_was_off_when_it_was_to_ask(self):
        await self.here()
        await self.later(10 * WEEK)
        self.assertEqual(list(self.buttons()), ["Go on", "Stop"], "nobody had been asked")
        await self.weeks(1)
        self.assertEqual(list(self.buttons()), ["Go on", "Stop"], "that was three days ago")
        asks = self.up
        await self.weeks(1)
        self.assertEqual((self.kept, self.up), (None, asks))

    async def test_the_house_is_without_internet_for_two_days(self):
        first = await self.here("tyria")
        self.refuses = [aiohttp.ServerDisconnectedError()] * 1000
        self.clock[0] = self.kept.ends
        with self.assertLogs("discord_table", "WARNING"):
            for _ in range(60):
                await self.later(3600)
        self.assertEqual((self.up, self.kept.message), (first, first))
        self.refuses = []
        await self.later(3600)
        self.assertGreater(self.up, first)

    async def test_he_may_not_write_there_for_a_while(self):
        first = await self.here()
        self.refuses = [no(discord.Forbidden, 403, 50013)]
        await self.weeks(1)
        self.assertEqual((self.up, self.kept.message, list(self.buttons())), (first, first, ["Stop"]))
        await self.weeks(1)
        self.assertGreater(self.up, first)
        self.assertNotIn("shut", self.kept.state)
        self.refuses = [no(discord.Forbidden, 403, 50013)] * 4
        await self.weeks(4)
        self.assertIsNotNone(self.kept)
        await self.weeks(1)
        self.assertIsNone(self.kept, "after four weeks of it he leaves it")

    async def test_anybody_may_say_that_it_is_to_go_on(self):
        await self.here("tyria")
        await self.later(57 * DAY)
        await self.press("Go on", BOB)
        self.assertEqual(list(self.buttons()), ["Count me in", "Stop"])
        await self.later(55 * DAY)
        self.assertNotIn("Go on", self.buttons())
        await self.later(2 * DAY)
        self.assertIn("Go on", self.buttons(), "and eight weeks after that it asks again")

    async def test_he_was_away_for_days(self):
        first = await self.here("tyria")
        self.started_anew()
        await self.later(3 * DAY + 5000)
        self.assertEqual((len(self.there), self.up > first), (1, True))
        self.assertEqual([did for did, _ in self.did].count("send"), 2, "one post, and not three")
        await self.press("Count me in")
        self.assertIn(str(ANN), self.says()[3])

    async def test_its_channel_is_gone(self):
        await self.here()
        self.refuses = [no()]
        await self.later(WEEK)
        self.assertIsNone(self.kept)

    async def test_he_is_in_the_server_no_more(self):
        await self.here()
        self.bot._connection._remove_guild(self.guild)
        self.there.clear()
        await self.later(WEEK)
        self.assertIsNone(self.kept)

    async def test_the_server_is_away_just_now(self):
        first = await self.here()
        self.guild.unavailable = True
        with self.assertLogs("discord_table", "WARNING"):
            await self.later(WEEK)
        self.assertEqual((self.up, self.kept.message), (first, first))
        self.guild.unavailable = False
        await self.later(60)
        self.assertGreater(self.up, first)

    async def test_an_old_one_that_can_t_be_taken_down(self):
        first = await self.here()
        self.refuses = [None, no(discord.Forbidden, 403, 50001)]
        await self.later(WEEK)
        self.assertEqual((len(self.there), self.kept.message > first), (2, True))

    async def test_an_old_one_that_can_t_be_taken_down_just_then(self):
        first = await self.here()
        self.refuses = [None, aiohttp.ServerDisconnectedError()]
        await self.weeks(1)
        self.assertEqual(sorted(self.there), [first, self.kept.message])
        await self.weeks(1)
        self.assertEqual(list(self.there), [self.kept.message], "both went as the next came")
        self.assertNotIn("left", self.kept.state)

    async def test_in_a_thread_that_was_put_away(self):
        """It isn't among the channels he knows of, and Discord brings it back
        for what is said in it."""
        await self.here()
        with patch.object(discord.Guild, "get_channel_or_thread", return_value=None):
            await self.later(WEEK)
        self.assertEqual((len(self.there), "files" in self.there[self.up]), (1, False))


if __name__ == "__main__":
    unittest.main()
