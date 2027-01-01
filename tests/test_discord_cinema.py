"""An evening at the cinema, from Discord (discord_cinema.py; plan 29, C24):
from the press beneath a film's card to its end. On discord.py itself, down to
its requests; nothing here reaches Discord, Plex or a cinema."""
import asyncio
import sqlite3
import time
import unittest
from unittest.mock import AsyncMock, patch

import discord

import cinema_films
import cinema_line
import discord_cinema
import discord_film_night
import discord_plex
import discord_sign_in
import film_nights
import plex_client
from cinema.rooms import IDLE
from cinema_line import Away, No, Over, Room
from film_nights import Evening, Last
from table_case import ANN, BOB, CHANNEL, CY, FRITZ, SERVER, no
from test_cinema_films import FILM, ROOM, CinemaCase, here
from test_discord_plex import OWNER
from test_film_nights import MAY, NightCase

THREAD = 7700
MAY_ALL = discord.Permissions(MAY.value | discord.Permissions(create_private_threads=True, send_messages_in_threads=True).value)
MANAGES = discord.Permissions(MAY_ALL.value | discord.Permissions(manage_threads=True).value)
LINK = f"https://cinema.test/{'w' * 43}/"
OPEN, READY, ALL_HOLD, ONE_HOLDS, END = ("Open the cinema", "Make it ready", "Everybody may pause", "I alone may pause", "End the evening")
WHOM = "Whom shall I ask?"


def barred():
    return no(discord.Forbidden, 403, 50001)


class EveningCase(CinemaCase, NightCase):
    """The door is open, and Discord knows it."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.beside(here(door="open", line=460))
        self.nights = discord_cinema.Evenings()
        self.threads, self.added, self.removed = {}, [], []
        self.back = ["https://cinema.test/back"]
        for target, name, value in ((discord_cinema, "EVENINGS", self.nights), (discord_cinema, "DOOR_S", 0.2), (discord_sign_in, "_back", set()),
                                    (cinema_line, "_SETTLES_S", 0.0), (film_nights, "struck", None), (cinema_line, "on_discord", lambda app: None)):
            patched = patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        for name in ("start_thread_without_message", "add_user_to_thread", "remove_user_from_thread", "edit_channel", "delete_channel", "get_channel",
                     "application_info"):
            setattr(self.http, name, AsyncMock(side_effect=getattr(self, f"_{name}")))
        discord_cinema.install(self.bot)
        self.nights._client, self.nights._loop = self.bot, asyncio.get_running_loop()
        cinema_line.heard = lambda over: self.nights._soon(self.nights.over, over)
        self.channel = self.server(MANAGES, MAY)

    # Discord's end.

    async def _application_info(self):
        return {} if self.back is None else {"redirect_uris": self.back}

    async def _start_thread_without_message(self, channel_id, *, name, auto_archive_duration, type, invitable, rate_limit_per_user=None, reason=None):
        self._once()
        self.threads[THREAD] = {"name": name, "type": type, "invitable": invitable, "in": channel_id}
        return self._thread()

    def _thread(self):
        kept = self.threads[THREAD]
        return {"id": str(THREAD), "guild_id": str(SERVER), "parent_id": str(kept["in"]), "owner_id": str(FRITZ), "name": kept["name"], "type": 12,
                "message_count": 0, "member_count": 1, "rate_limit_per_user": 0, "thread_metadata": {
                    "archived": kept.get("archived", False), "auto_archive_duration": 1440, "archive_timestamp": "2026-12-28T12:00:00+00:00",
                    "locked": kept.get("locked", False), "invitable": kept["invitable"]}}

    async def _get_channel(self, number):
        if number not in self.threads:
            raise no()
        return self._thread()

    async def _add_user_to_thread(self, thread, who):
        if who not in self.members:
            raise barred()
        self.added.append(who)

    async def _remove_user_from_thread(self, thread, who):
        self.removed.append(who)

    async def _edit_channel(self, thread, *, reason=None, **more):
        self.threads[thread].update(more)
        return self._thread()

    async def _delete_channel(self, thread, *, reason=None):
        del self.threads[thread]

    # His owner's.

    async def seen_to(self) -> None:
        """What the cinema had to say is dealt with."""
        await asyncio.sleep(0)
        while self.nights._seen_to:
            await asyncio.wait_for(asyncio.gather(*self.nights._seen_to), 10)
            await asyncio.sleep(0)              # a wait for what is done already lets nobody else at it

    async def cinema_panel(self) -> dict[str, dict]:
        await self.watch()
        self.card = self.up
        return await self.panel()

    async def evening(self) -> Evening:
        """One that is on, from Sintel's card."""
        await self.push((await self.cinema_panel())[OPEN])
        [evening] = film_nights.evenings()
        return evening


class TestWhatIsOffered(EveningCase):
    async def test_in_a_message_of_its_own(self):
        parts = await self.cinema_panel()
        self.assertEqual(list(parts), [WHOM, OPEN, READY])
        self.assertEqual([one["id"] for one in parts[WHOM]["default_values"]], [ANN, BOB])
        (_, first), (who, second) = self.told[-2:]
        self.assertTrue(first.startswith(discord_plex.TOGETHER[:40]))
        self.assertNotIn("cinema", first)
        self.assertEqual((who, second), (OWNER, discord_cinema.YOURS.format(film=" ".join((
            cinema_films.described(self.offered), "Your line carries the film's own picture to 36 at once.")))))
        self.assertLess(max(len(first), len(second)), 2000)

    async def test_how_far_a_film_is_that_it_has(self):
        self.cinema.cut("1", "x", {})
        await self.cinema_panel()
        self.assertTrue(self.told[-1][1].endswith("It has the film already: the film's own picture at 25 %, the sound is ready, 720p at 10 %."))

    async def test_nobody_else_hears_of_it(self):
        await self.watch()
        self.assertEqual(await self.panel(ANN), {})
        self.assertNotIn("cinema", self.told[-1][1])

    async def test_a_line_that_says_why_not_and_the_shared_screen_goes(self):
        for said, why in ((here(wants="It has no name yet."), "It has no name yet."), (None, cinema_films.NOT_TOLD)):
            self.beside(said)
            parts = await self.cinema_panel()
            self.assertIn("I'll show it", parts)
            self.assertNotIn(OPEN, parts)
            self.assertTrue(self.told[-1][1].endswith(discord_cinema.CLOSED.format(why=why)), self.told[-1])
            self.assertLess(len(self.told[-1][1]), 2000)

    async def test_nothing_where_there_could_never_be_one(self):
        with patch.object(cinema_line, "POSSIBLE", False):
            await self.cinema_panel()
        self.assertNotIn("cinema", self.told[-1][1])

    async def test_not_without_what_its_thread_needs(self):
        self.server(MAY, MAY)
        await self.cinema_panel()
        self.assertIn("my role lacks Create Private Threads and Send Messages in Threads in <#901>", self.told[-1][1])

    async def test_not_where_there_are_no_private_threads(self):
        self.guild.get_channel(CHANNEL)._type = 5
        await self.cinema_panel()
        self.assertIn(discord_cinema.NO_PLACE, self.told[-1][1])

    async def test_not_of_a_film_the_cinema_can_t_show(self):
        from film_offer import NotOffered
        with patch("film_offer.offer", side_effect=NotOffered("It lies in several files.")):
            await self.cinema_panel()
        self.assertIn("It lies in several files.", self.told[-1][1])


class TestMakingItReady(EveningCase):
    async def test_and_again_to_see_how_far_it_is(self):
        parts = await self.cinema_panel()
        await self.push(parts[READY])
        self.assertEqual(self.told[-1][1], discord_cinema.READY.format(far="the film's own picture at 25 %, the sound is ready, 720p at 10 %"))
        self.assertEqual(list(self.parts()), [WHOM, OPEN, READY], "it can be opened from there")
        self.cinema.done = dict.fromkeys(self.cinema.done, 1.0)
        self.cinema.films.clear()
        await self.push(self.parts()[READY])
        self.assertEqual(self.told[-1][1], discord_cinema.READY_NOW)
        self.assertEqual((film_nights.evenings(), self.cinema.rooms, self.threads), ([], {}, {}))

    async def test_what_goes_wrong_is_said_and_can_be_tried_again(self):
        parts = await self.cinema_panel()
        self.cinema.free = 1
        await self.push(parts[READY])
        self.assertIn("**That didn't go.** The film wants 1.6 GB of the disk", self.told[-1][1])
        self.assertIn(READY, self.parts())


class TestAnEvening(EveningCase):
    async def test_from_the_press_to_the_end(self):
        parts = await self.cinema_panel()
        await self.push(parts[WHOM], ANN, CY, FRITZ, bots=(FRITZ,))
        self.members.append(CY)
        await self.push(parts[OPEN])
        [evening] = film_nights.evenings()
        self.assertEqual((evening.guild, evening.channel, evening.card, evening.film, evening.name, evening.room, evening.host, evening.people,
                          evening.everybody, evening.thread), (SERVER, CHANNEL, self.card, "1", "Sintel (2010)", ROOM, OWNER, (ANN, CY), False, THREAD))
        self.assertEqual([one for one in self.cinema.asked if one[0] == "open"],
                         [("open", "Sintel (2010)", [OWNER, ANN, CY], [OWNER], FILM, self.house.poster)])
        self.assertEqual(self.threads[THREAD], {"name": "🎬 Sintel (2010)", "type": 12, "invitable": False, "in": CHANNEL})
        self.assertEqual((self.added, self.called), ([OWNER, ANN, CY], [[OWNER, ANN, CY]]), "each once")
        post, until = self.there[evening.post], f"<t:{evening.until}:t>"
        self.assertEqual(post["content"], f"<@{OWNER}> <@{ANN}> <@{CY}>\n" + discord_cinema.IN_THE_THREAD.format(name="Sintel (2010)", until=until))
        self.assertEqual((post["channel"], self.links_of(evening.post)), (THREAD, {"To the cinema": LINK}))
        self.assertEqual(self.words(self.card), discord_cinema.ON_THE_CARD.format(until=until))
        for number, kept in self.there.items():
            if number != evening.post:
                self.assertNotIn("w" * 43, str(kept), "the way in is nowhere else")
        self.assertNotIn("w" * 43, str(self.told))
        self.assertEqual([said for _, said in self.told[-3:]],
                         [discord_cinema.FINDING, discord_cinema.OPENING, discord_cinema.OPENED.format(thread=f"<#{THREAD}>")])
        self.assertEqual(list(self.parts()), [WHOM, ALL_HOLD, END])

        self.cinema.rooms[ROOM] = Room(ROOM, "/x/", evening.until, 2, 99, FILM)
        await self.push(self.parts()[END])
        await self.seen_to()
        self.assertEqual(self.told[-1][1], "**The evening is over.** 2 have come in.")
        self.assertEqual((film_nights.evenings(), film_nights.last()), ([], Last(int(time.time()), 2, 99)))
        self.assertEqual(self.words(self.card), discord_cinema.WAS_ON_THE_CARD)
        self.assertEqual((self.there[evening.post]["content"], self.links_of(evening.post)),
                         (discord_cinema.WAS_IN_THE_THREAD.format(name="Sintel (2010)"), {}))
        self.assertEqual((self.threads[THREAD]["archived"], self.threads[THREAD]["locked"]), (True, True))
        self.assertEqual(self.nights._films, {})

    async def test_it_ends_by_itself(self):
        evening = await self.evening()
        self.cinema.rooms.clear()
        await asyncio.to_thread(cinema_line.heard, Over(ROOM, "time", 3, 100))
        await self.seen_to()
        self.assertEqual((film_nights.evenings(), film_nights.last()[1:], self.links_of(evening.post)), ([], (3, 100), {}))
        edits = len(self.did)
        await asyncio.to_thread(cinema_line.heard, Over(ROOM, "time", 3, 100))
        await self.seen_to()
        self.assertEqual(len(self.did), edits, "nothing is closed twice")

    async def test_where_he_may_not_manage_threads(self):
        self.server(MAY_ALL, MAY)
        await self.evening()
        self.assertTrue(self.threads[THREAD]["invitable"], "or he couldn't add anybody himself")
        await self.push(self.parts()[END])
        await self.seen_to()
        self.assertEqual((self.threads[THREAD]["archived"], "locked" in self.threads[THREAD]), (True, False))

    async def test_whom_discord_wouldn_t_have_there(self):
        parts = await self.cinema_panel()
        self.members.remove(BOB)
        await self.push(parts[OPEN])
        self.assertEqual((self.added, self.called), ([OWNER, ANN], [[OWNER, ANN]]))
        self.assertTrue(self.told[-1][1].endswith(discord_cinema.NOT_ADDED.format(who=f"<@{BOB}>")))
        self.assertEqual(film_nights.evenings()[0].people, (ANN, BOB), "they may come all the same")

    async def test_pressed_twice(self):
        parts = await self.cinema_panel()
        await self.push(parts[OPEN], times=2)
        self.assertEqual(len([one for one in self.cinema.asked if one[0] == "open"]), 1)
        self.assertEqual(self.called, [[OWNER, ANN, BOB]])

    async def test_from_two_of_them_at_once(self):
        parts = await self.cinema_panel()
        first = self.menu
        other = await self.panel()
        self.nights._opening.add(SERVER)
        await self.push(other[OPEN])
        self.assertIn(discord_cinema.BEING_OPENED, self.told[-1][1])
        self.assertIn(discord_cinema.BEING_OPENED, [await self.panel(), self.told[-1][1]][1])
        self.nights._opening.clear()
        self.menu = first
        await self.push(parts[OPEN])
        self.assertEqual(len(film_nights.evenings()), 1)

    async def test_from_an_old_panel_while_one_is_on(self):
        parts = await self.cinema_panel()
        old = self.menu
        await self.push((await self.panel())[OPEN])
        evening = film_nights.evenings()
        self.menu = old
        await self.push(parts[OPEN])
        self.assertIn(discord_cinema.ONE_IS_ON.format(name="Sintel (2010)", thread=f"<#{THREAD}>"), self.told[-1][1])
        self.assertEqual((film_nights.evenings(), list(self.cinema.rooms)), (evening, [ROOM]))
        self.assertEqual(len([one for one in self.cinema.asked if one[0] == "open"]), 1)

    async def test_one_at_a_time_in_a_server(self):
        await self.evening()
        self.assertEqual(list(await self.panel(on=self.card)), [WHOM, ALL_HOLD, END], "from its own card it can be seen to")
        self.assertIn(discord_cinema.YOURS_NOW.split("{")[0], self.told[-1][1])
        self.assertIn("Nobody has come in yet.", self.told[-1][1])
        self.assertIn("Once the film has run, it ends by itself half an hour after everybody has left", self.told[-1][1])
        self.assertEqual(IDLE, 30 * 60, "what he says of it")
        for one in (discord_cinema.YOURS_NOW, discord_cinema.ON_THE_CARD, discord_cinema.IN_THE_THREAD):
            self.assertIn("until {until} at the latest", one)
        await self.watch("plex:2")
        parts = await self.panel()
        self.assertEqual(list(parts), [WHOM, ALL_HOLD, END], "from any other as well: its own may be gone")
        self.assertIn(discord_cinema.OTHER.format(name="Sintel (2010)", thread=f"<#{THREAD}>"), self.told[-1][1])
        await self.push(parts[END])
        await self.seen_to()
        self.assertEqual((self.cinema.rooms, self.words(self.card)), ({}, discord_cinema.WAS_ON_THE_CARD))

    async def test_an_old_panel_says_where_to_press(self):
        await self.evening()
        view = next(one for one in self.bot._connection._view_store._synced_message_views.values() if isinstance(one, discord_cinema._On))
        await view.on_timeout()
        self.assertEqual(self.told[-1][1], discord_cinema.MORE_LATER)


class TestWhereItDoesntGo(EveningCase):
    async def fails(self, says: str) -> None:
        """Nothing is left open, the film stays, and it can be tried again."""
        parts = await self.cinema_panel()
        await self.push(parts[OPEN])
        await self.seen_to()
        self.assertIn("**That didn't go.** ", self.told[-1][1])
        self.assertIn(says, self.told[-1][1])
        self.assertEqual(list(self.parts()), [WHOM, OPEN, READY])
        self.assertEqual((film_nights.evenings(), film_nights.last(), self.cinema.rooms, self.called), ([], None, {}, []))
        self.assertEqual(self.says(self.card)[1], "A film · 15 min · PG", "the card never said it was on")
        self.assertEqual((self.nights._opening, self.nights._films), (set(), {}))

    async def test_discord_doesn_t_know_the_door(self):
        for self.back in ([], ["https://cinema.test/"]):
            await self.fails("switch *Public Client* on and add `https://cinema.test/back` to the *Redirects*")
        self.assertEqual([one for one in self.cinema.asked if one[0] in ("cut", "open")], [])

    async def test_where_discord_doesn_t_say_it_is_tried(self):
        self.back = None
        await self.evening()

    async def test_the_door_stays_shut(self):
        there = self.cinema
        self.beside(here(door="opening", why="The router lets nobody through."), there)
        await self.fails(discord_cinema.NO_DOOR.format(why="The router lets nobody through."))
        self.assertEqual(there.asked[-1], ("end", ROOM, True))
        self.assertEqual((len(there.films), self.threads), (1, {}), "the film is kept")

    async def test_no_thread(self):
        self.http.start_thread_without_message.side_effect = barred()
        await self.fails(discord_cinema.NO_THREAD.format(why="no"))

    async def test_a_thread_in_which_he_can_t_write(self):
        parts = await self.cinema_panel()
        self.refuses = [None, barred()]
        self.http.send_message.side_effect = barred()
        await self.push(parts[OPEN])
        self.assertIn("I couldn't make its thread", self.told[-1][1])
        self.assertEqual((self.threads, film_nights.evenings(), self.cinema.rooms), ({}, [], {}))

    async def test_fritz_db_is_busy(self):
        with patch.object(film_nights, "on", side_effect=sqlite3.OperationalError("locked")):
            await self.fails(discord_cinema.BUSY)

    async def test_the_cinema_goes_meanwhile(self):
        with patch.object(cinema_line, "opens", side_effect=Away("gone")):
            await self.fails(discord_cinema.GONE)

    def once_he_waits(self, then) -> None:
        """`then`, once he has found the evening on and waits for its door. By
        the clock it may be too soon, with no evening there to end yet."""
        loop, has = asyncio.get_running_loop(), self.cinema.has

        def looked(room):
            on = has(room)
            if on:
                self.cinema.has = has
                loop.call_soon_threadsafe(then)
            return on
        self.cinema.has = looked

    async def test_it_is_ended_while_the_door_opens(self):
        """From Settings, say."""
        self.beside(here(door="opening"), self.cinema)
        self.once_he_waits(self.cinema.rooms.clear)
        with patch.object(discord_cinema, "DOOR_S", 60), patch.object(cinema_line, "_LOOKS_S", 0.02):
            await asyncio.wait_for(self.fails(discord_cinema.ENDED_MEANWHILE), 20)
        self.assertEqual(self.threads, {})

    async def test_the_card_never_said_so_of_one_that_was_ended_first(self):
        self.beside(here(door="opening"), self.cinema)

        def ended():
            self.cinema.rooms.clear()
            cinema_line.heard(Over(ROOM, "ended", 0, 0))
        self.once_he_waits(ended)
        with patch.object(discord_cinema, "DOOR_S", 60), patch.object(cinema_line, "_LOOKS_S", 0.02):
            parts = await self.cinema_panel()
            await asyncio.wait_for(self.push(parts[OPEN]), 20)
        await self.seen_to()
        self.assertIn(discord_cinema.ENDED_MEANWHILE, self.told[-1][1])
        self.assertEqual(self.says(self.card)[1], "A film · 15 min · PG")

    async def test_nor_can_it_be_undone(self):
        """fritz.db is busy for so long that he can't even strike it out. It
        isn't in the way of the next one."""
        busy = sqlite3.OperationalError("locked")
        with patch.object(film_nights, "posted", side_effect=busy), patch.object(film_nights, "off", side_effect=busy):
            parts = await self.cinema_panel()
            await self.push(parts[OPEN])
        self.assertIn(discord_cinema.BUSY, self.told[-1][1])
        self.assertEqual((len(film_nights.evenings()), self.cinema.rooms, self.threads), (1, {}, {}))
        await self.push(self.parts()[OPEN])
        self.assertEqual((len(film_nights.evenings()), len(self.called)), (1, 1))
        self.assertTrue(film_nights.evenings()[0].post)

    async def test_he_goes_while_the_door_opens(self):
        """He waits for his threads as he does, though the cinema doesn't
        answer him any more."""
        self.beside(here(door="opening"), self.cinema)
        self.cinema.fails["end"] = Away("x")
        at_it = asyncio.Event()

        async def step(what):
            if what == discord_cinema.OPENING:
                at_it.set()
        with patch.object(discord_cinema, "DOOR_S", 60), patch.object(cinema_line, "_LOOKS_S", 0.02):
            opens = asyncio.create_task(self.nights.open(
                Evening(SERVER, CHANNEL, 1, False, "1", "Sintel", "", 0, OWNER, (ANN,)), self.guild.get_channel(CHANNEL), step))
            await asyncio.wait_for(at_it.wait(), 10)
            opens.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await opens
            await asyncio.wait_for(asyncio.get_running_loop().shutdown_default_executor(), 10)
        self.assertEqual((film_nights.evenings(), self.threads, self.cinema.asked[-1]), ([], {}, ("end", ROOM, True)))

    async def test_it_is_ended_meanwhile(self):
        def ended(room, seconds, wanted):
            self.cinema.rooms.clear()
            return film_nights.off(ROOM) is not None
        with patch.object(cinema_line, "opens", ended):
            parts = await self.cinema_panel()
            await self.push(parts[OPEN])
        self.assertIn(discord_cinema.ENDED_MEANWHILE, self.told[-1][1])
        self.assertEqual(self.threads, {})


class TestWhileItIsOn(EveningCase):
    async def test_others_are_asked_and_somebody_no_more(self):
        evening = await self.evening()
        self.members.append(CY)
        self.added.clear()
        await self.push(self.parts()[WHOM], BOB, CY)
        self.assertEqual(self.cinema.asked[-2], ("name", ROOM, [OWNER, BOB, CY], [OWNER]))
        self.assertEqual((self.added, self.removed, self.called[1:]), ([CY], [ANN], [[CY]]), "who was called before isn't again")
        self.assertIn(f"https://discord.com/channels/{SERVER}/{THREAD}/{evening.post}", self.there[self.up]["content"])
        self.assertEqual(film_nights.evenings(), [evening._replace(people=(BOB, CY))])
        self.assertTrue(self.told[-1][1].startswith(discord_cinema.NOW_ASKED))
        self.assertEqual([one["id"] for one in self.parts()[WHOM]["default_values"]], [BOB, CY])

    async def test_chosen_twice_at_once(self):
        await self.evening()
        self.members.append(CY)
        self.added.clear()
        await self.push(self.parts()[WHOM], ANN, BOB, CY, times=2)
        self.assertEqual((self.added, self.called[1:]), ([CY], [[CY]]))

    async def test_who_may_pause(self):
        await self.evening()
        await self.push(self.parts()[ALL_HOLD])
        self.assertEqual(self.cinema.asked[-2], ("name", ROOM, [OWNER, ANN, BOB], [OWNER, ANN, BOB]))
        self.assertTrue(film_nights.evenings()[0].everybody)
        self.assertTrue(self.told[-1][1].startswith(discord_cinema.WHO_HOLDS[1]))
        await self.push(self.parts()[ONE_HOLDS])
        self.assertEqual(self.cinema.asked[-2], ("name", ROOM, [OWNER, ANN, BOB], [OWNER]))
        self.assertIn(ALL_HOLD, self.parts())
        self.assertEqual((len(self.called), self.removed), (1, []))

    async def test_where_the_cinema_won_t(self):
        evening = await self.evening()
        self.cinema.fails["name"] = No("x")
        with self.assertLogs("cinema_films", "WARNING"):
            await self.push(self.parts()[WHOM], CY)
        self.assertIn(cinema_films.WONT, self.told[-1][1])
        self.assertEqual((film_nights.evenings(), self.added), ([evening], [OWNER, ANN, BOB]))

    async def test_where_the_cinema_doesn_t_hear_of_it(self):
        """It stands, and is told again: nobody comes back by themself."""
        await self.evening()
        self.cinema.fails["name"] = Away("x")
        await self.push(self.parts()[WHOM], BOB)
        self.assertIn(discord_cinema.NOW_ASKED + discord_cinema.LIST_UNHEARD, self.told[-1][1])
        await self.push(self.parts()[ALL_HOLD])
        self.assertIn(discord_cinema.WHO_HOLDS[1] + discord_cinema.LIST_UNHEARD, self.told[-1][1])
        self.assertEqual((film_nights.evenings()[0].people, self.removed), ((BOB,), [ANN]))
        self.cinema.fails.clear()
        await self.nights.look()
        self.assertEqual(self.cinema.asked[-1], ("name", ROOM, [OWNER, BOB], [OWNER, BOB]))

    async def test_one_that_was_over_already(self):
        await self.evening()
        parts, menu = self.parts(), self.menu
        await self.nights.end(film_nights.evenings()[0])
        await self.seen_to()
        for part in (ALL_HOLD, END):
            self.menu = menu
            await self.push(parts[part])
            self.assertEqual(self.told[-1][1], discord_cinema.OVER_ALREADY)
            if part == ALL_HOLD:
                break

    async def test_an_old_panel_brings_nobody_back(self):
        evening = await self.evening()
        self.members.append(CY)
        old, menu = self.parts(), self.menu
        await self.push((await self.panel(on=self.card))[WHOM], BOB)
        for part, chosen in ((WHOM, (ANN, BOB, CY)), (ALL_HOLD, ())):
            self.menu = menu
            await self.push(old[part], *chosen)
            self.assertEqual(film_nights.evenings()[0].people, (BOB, CY), part)
        self.assertEqual(self.cinema.asked[-2], ("name", ROOM, [OWNER, BOB, CY], [OWNER, BOB, CY]))
        self.assertEqual((self.removed, evening.people), ([ANN], (ANN, BOB)))

    async def test_two_changes_at_once(self):
        await self.evening()
        panel, told = film_nights.evenings()[0], []
        name = self.cinema.name

        def slowly(room, people, hosts):
            told.append(tuple(people))
            time.sleep(0.05)
            return name(room, people, hosts)
        with patch.object(self.cinema, "name", slowly):
            await asyncio.gather(self.nights.ask(panel, (BOB,), None), self.nights.ask(panel, (ANN, BOB), True))
        [evening] = film_nights.evenings()
        self.assertEqual((evening.people, evening.everybody, told[-1]), ((BOB,), True, (OWNER, BOB)))

    async def test_what_isn_t_written_down_isn_t_told_either(self):
        evening = await self.evening()
        with patch.object(film_nights, "changed", side_effect=sqlite3.OperationalError("locked")):
            await self.push(self.parts()[WHOM], BOB)
        self.assertIn(discord_cinema.BUSY, self.told[-1][1])
        self.assertEqual((film_nights.evenings(), [one for one in self.cinema.asked if one[0] == "name"]), ([evening], []))

    async def test_its_thread_was_deleted_by_hand(self):
        await self.evening()
        self.members.append(CY)
        self.threads.clear()
        self.guild._remove_thread(discord.Object(THREAD))
        with self.assertLogs("discord_cinema", "WARNING"):
            await self.push(self.parts()[WHOM], ANN, BOB, CY)
        self.assertTrue(self.told[-1][1].startswith(discord_cinema.NOW_ASKED + discord_cinema.NO_THREAD_NOW))
        self.assertEqual(film_nights.evenings()[0].people, (ANN, BOB, CY))

    async def test_its_film_is_shown_on_a_screen_by_now(self):
        await self.evening()
        said = self.words(self.card)
        with patch.object(discord_film_night, "EVENINGS") as shown:
            shown.shown.side_effect = lambda guild, card: (guild, card) == (SERVER, self.card)
            await self.push(self.parts()[END])
            await self.seen_to()
        self.assertEqual((self.words(self.card), film_nights.evenings(), film_nights.still_unsaid()), (said, [], []))

    async def test_ended_before_the_desktop_app_told_him_of_a_cinema(self):
        for said, words in ((None, discord_cinema.UNHEARD), (here(port=0), "**The evening is over.**")):
            await self.evening()
            parts = self.parts()
            self.beside(said)
            await self.push(parts[END])
            self.assertEqual(self.told[-1][1], words)
            await self.seen_to()
            self.beside(here(door="open"))

    async def test_ended_though_the_cinema_is_gone(self):
        await self.evening()
        self.cinema.fails["end"] = Away("x")
        await self.push(self.parts()[END])
        self.assertEqual(self.told[-1][1], discord_cinema.UNHEARD)
        self.assertEqual((film_nights.evenings(), film_nights.last()[1:]), ([], (None, None)))
        # It answers again, and still had it open.
        self.cinema.fails.clear()
        with self.assertLogs("discord_cinema", "INFO"):
            await self.nights.look()
        self.assertEqual(self.cinema.rooms, {})

    async def test_from_an_old_panel_the_pause_stays_as_it_is(self):
        await self.evening()
        old, menu = self.parts(), self.menu
        await self.push((await self.panel(on=self.card))[ALL_HOLD])
        self.menu = menu
        await self.push(old[WHOM], CY)
        [evening] = film_nights.evenings()
        self.assertEqual((evening.everybody, evening.people), (True, (CY,)))
        self.assertEqual(self.cinema.asked[-2], ("name", ROOM, [OWNER, CY], [OWNER, CY]))

    async def struck(self, how, *whom):
        film_nights.struck = lambda them: self.nights._soon(self.nights._struck, them)
        self.assertTrue(await asyncio.to_thread(how, *whom))
        await self.seen_to()

    async def forgets(self, who):
        await self.struck(film_nights.forget, f"discord-{who}")

    async def test_a_guest_who_is_off_the_server_s_list(self):
        await self.evening()
        film_nights.on(film_nights.evenings()[0]._replace(guild=5, room="ef" * 8, thread=6600))
        self.cinema.open("Another", [OWNER, ANN], [OWNER], 99.0)
        await self.struck(film_nights.uninvite, SERVER, f"discord-{ANN}")
        self.assertEqual([one for one in self.cinema.asked if one[0] == "name"], [("name", ROOM, [OWNER, BOB], [OWNER])])
        self.assertEqual([(one.guild, one.people) for one in film_nights.evenings()], [(SERVER, (BOB,)), (5, (ANN, BOB))][::-1])
        self.assertEqual(self.removed, [ANN], "from the one thread")
        self.assertFalse(film_nights.uninvite(SERVER, f"discord-{ANN}"))

    async def test_a_guest_who_had_themselves_forgotten(self):
        await self.evening()
        await self.forgets(ANN)
        self.assertEqual(self.cinema.asked[-1], ("name", ROOM, [OWNER, BOB], [OWNER]))
        self.assertEqual((self.removed, len(film_nights.evenings())), ([ANN], 1))

    async def test_whoever_opened_it_had_themselves_forgotten(self):
        evening = await self.evening()
        await self.forgets(OWNER)
        await self.seen_to()
        self.assertEqual((self.cinema.rooms, film_nights.evenings(), self.links_of(evening.post)), ({}, [], {}))


class TestAfterARestart(EveningCase):
    async def test_what_the_cinema_doesn_t_know_is_over(self):
        evening = await self.evening()
        self.cinema.rooms.clear()
        await self.nights.look()
        self.assertEqual((film_nights.evenings(), self.links_of(evening.post)), ([], {}))

    async def test_one_he_was_stopped_in_the_middle_of(self):
        """Those he had called already are left with no way in that leads
        nowhere."""
        for looks in (True, False):
            evening = await self.evening()
            film_nights.posted(evening._replace(post=0))
            if looks:
                with self.assertLogs("discord_cinema", "INFO"):
                    await self.nights.look()
            self.assertIn(OPEN, await self.panel(on=self.card))
            await self.seen_to()
            self.assertEqual((self.cinema.rooms, film_nights.evenings(), self.threads), ({}, [], {}), looks)

    async def test_its_thread_is_known_before_anybody_is_called(self):
        posted, kept = film_nights.posted, []

        def seen(evening):
            kept.append((evening.thread, bool(evening.post), list(self.added)))
            return posted(evening)
        with patch.object(film_nights, "posted", seen):
            await self.evening()
        self.assertEqual(kept, [(THREAD, False, []), (THREAD, True, [OWNER, ANN, BOB])])

    async def test_the_cinema_is_told_again_who_may_come(self):
        """It was away as somebody had themselves forgotten."""
        await self.evening()
        self.cinema.fails["name"] = Away("x")
        film_nights.struck = lambda them: self.nights._soon(self.nights._struck, them)
        await asyncio.to_thread(film_nights.forget, f"discord-{ANN}")
        await self.seen_to()
        for self.cinema.fails["name"] in (Away("x"), No("x")):
            await self.nights.look()
        self.cinema.fails.clear()
        await self.nights.look()
        self.assertEqual(self.cinema.asked[-1], ("name", ROOM, [OWNER, BOB], [OWNER]))

    async def test_nothing_is_over_because_the_cinema_doesn_t_answer(self):
        await self.evening()
        for self.cinema.fails["how"] in (Away("x"), No("x")):
            await self.nights.look()
        self.beside(None)
        await self.nights.look()
        self.assertEqual(len(film_nights.evenings()), 1)

    async def test_what_he_doesn_t_know_is_ended(self):
        self.cinema.open("A film", [1], [1], 99.0)
        with self.assertLogs("discord_cinema", "INFO"):
            await self.nights.look()
        self.assertEqual(self.cinema.rooms, {})

    async def test_not_while_one_is_being_opened(self):
        self.cinema.open("A film", [1], [1], 99.0)
        self.nights._opening.add(SERVER)
        await self.nights.look()
        self.assertEqual((len(self.cinema.rooms), self.nights._put_off), (1, True), "he looks once that is through")
        self.nights._opening.clear()
        parts = await self.cinema_panel()
        self.cinema.fails["open"] = No("too many")
        with self.assertLogs(level="INFO"):
            await self.push(parts[OPEN])
            await self.seen_to()
        self.assertEqual((self.cinema.rooms, self.nights._put_off), ({}, False))

    async def test_one_past_its_hour_is_over_though_nobody_said_so(self):
        await self.evening()
        self.cinema.rooms.clear()
        self.clock[0] += 7 * 60 * 60
        self.assertIsNone(await self.nights.at(SERVER))
        self.assertEqual(film_nights.evenings(), [])

    async def test_at_his_login_he_looks(self):
        evening = await self.evening()
        self.cinema.rooms.clear()
        with patch.object(type(self.bot), "application_id", 4711):
            self.nights.keep(self.bot)
        await self.seen_to()
        self.assertEqual((film_nights.evenings(), self.links_of(evening.post)), ([], {}))
        self.assertIsNotNone(cinema_line.looked)

    async def test_what_fails_there_is_in_his_log(self):
        with patch.object(film_nights, "off", side_effect=sqlite3.OperationalError("locked")), self.assertLogs("discord_cinema", "WARNING"):
            await asyncio.to_thread(cinema_line.heard, Over(ROOM, "time", 0, 0))
            await self.seen_to()

    async def test_the_card_and_the_thread_may_be_gone(self):
        await self.evening()
        self.threads.clear()
        self.there.clear()
        with patch.object(discord_plex, "looked_at", side_effect=plex_client.NotRunning()), self.assertLogs("discord_cinema", "INFO"):
            self.cinema.rooms.clear()
            await self.nights.look()
        self.assertEqual(film_nights.evenings(), [])

    async def test_a_card_that_can_t_say_it_is_over_says_it_later(self):
        await self.evening()
        with patch.object(discord_plex, "redraw", side_effect=OSError()), self.assertLogs("discord_cinema", "WARNING"):
            await self.push(self.parts()[END])
            await self.seen_to()
        self.assertNotEqual(self.words(self.card), discord_cinema.WAS_ON_THE_CARD)
        self.assertEqual(len(film_nights.still_unsaid()), 1)
        self.assertIsNotNone(self.nights._later)
        # Meanwhile another was opened from it, and that is what it says.
        [over] = film_nights.still_unsaid()
        film_nights.on(over._replace(room="ef" * 8))
        await self.nights._say_it_again()
        self.assertNotEqual(self.words(self.card), discord_cinema.WAS_ON_THE_CARD)
        film_nights.off("ef" * 8)
        film_nights.unsaid(over)
        await self.nights._say_it_again()
        self.assertEqual((self.words(self.card), film_nights.still_unsaid()), (discord_cinema.WAS_ON_THE_CARD, []))

    async def test_and_not_for_ever(self):
        await self.evening()
        with patch.object(discord_plex, "redraw", side_effect=OSError()), self.assertLogs("discord_cinema", "WARNING"):
            await self.push(self.parts()[END])
            await self.seen_to()
            await self.nights._say_it_again()
            self.assertEqual(len(film_nights.still_unsaid()), 1)
            self.clock[0] += 31 * 60 * 60
            await self.nights._say_it_again()
        self.assertEqual(film_nights.still_unsaid(), [])

    async def test_one_that_is_gone_isn_t_tried_again(self):
        await self.evening()
        with patch.object(discord_plex, "redraw", side_effect=no()), self.assertLogs("discord_cinema", "WARNING"):
            await self.push(self.parts()[END])
            await self.seen_to()
        self.assertEqual((film_nights.still_unsaid(), self.nights._later), ([], None))


class TestWhatDiscordKnows(unittest.IsolatedAsyncioTestCase):
    async def test_it_is_asked_until_it_does(self):
        said = AsyncMock(side_effect=[{}, {"redirect_uris": None}, OSError(), {"redirect_uris": []}, {"redirect_uris": ["https://a.test/back"]}])
        client = type("Client", (), {"http": type("Http", (), {"application_info": said})})
        with patch.object(discord_sign_in, "_back", set()):
            self.assertEqual([await discord_sign_in.knows(client, "https://a.test") for _ in range(6)], [None, None, None, False, True, True])
        self.assertEqual(said.await_count, 5)


if __name__ == "__main__":
    unittest.main()
