"""His owner's films (plan 29, C2): who may ask and for which (plex_guests.py),
/watch, its card and /plex (discord_plex.py), and the tool he looks with. On
discord.py itself, down to its requests, against test_plex_client's Plex
server; nothing here reaches Discord or Plex."""
import asyncio
import sqlite3
import threading
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import httpx
from langchain_core.messages import AIMessage

import agent_tools
import bot_commands
import discord_plex
import film_nights
import fritz_utils
import main_discord
import mister_fritz
import plex_client
import plex_guests
from stand_ins import answers_as_discord
from table_case import ANN, BOB, SERVER, TableCase, no
from test_discord_answers import _within
from test_discord_replies import Asked
from test_mister_fritz import _ScriptedModel
from test_plex_client import SERVER_ID, PlexCase, _film

OWNER = 1
ELSEWHERE = 999
HERS = f"discord-{ANN}"


def _show(key: str, name: str, **more) -> dict:
    return {**_film(key, name), "type": "show", "slug": "the-long-way", "duration": 45 * 60_000, **more}


def _episode(key: str, name: str, **more) -> dict:
    return {**_film(key, name), "type": "episode", "grandparentTitle": "The Long Way", "parentIndex": 1, "index": 2, "slug": None,
            "duration": 45 * 60_000, **more}


class HouseCase(PlexCase):
    """With him let in, and one library of two ticked."""

    def setUp(self):
        super().setUp()
        for name, value in (("ROOT_USER", f"discord-{OWNER}"), ("PLEX_ENABLED", True)):
            patched = patch.object(fritz_utils, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        self.house.libraries.append({"key": "2", "type": "movie", "title": "From *home*", "refreshing": False, "Location": []})
        self.house.films = [_film(), _film("2", "Sin City", year=2005, duration=124 * 60_000),
                            _show("3", "The Long Way"), _episode("4", "The Sinking"),
                            _film("5", "Since we moved", librarySectionID=2)]

    def ready(self) -> None:
        self.let_in()
        plex_guests.tick(SERVER_ID, ["1"])
        self.house.asked.clear()


class TestWhoMayAsk(HouseCase):
    def may(self, who: str, *guilds) -> list[bool]:
        return [plex_guests.may_ask(who, guild) for guild in guilds or (SERVER, ELSEWHERE, None)]

    def test_his_owner_anywhere_and_nobody_else(self):
        self.assertEqual(self.may("discord-1"), [True] * 3)
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"desk-9": "discord-1"}):
            self.assertEqual(self.may("desk-9"), [True] * 3)
        for other in (HERS, "desk-9", "", "1"):
            self.assertEqual(self.may(other), [False] * 3, other)
        with patch.object(fritz_utils, "ROOT_USER", ""):
            self.assertEqual(self.may("") + self.may("discord-1"), [False] * 6)

    def test_those_named_in_a_server_that_is_switched_on(self):
        self.assertTrue(plex_guests.name(SERVER, HERS))
        self.assertFalse(plex_guests.name(SERVER, HERS), "again")
        self.assertEqual((plex_guests.place(SERVER), self.may(HERS)), ("off", [False] * 3))
        plex_guests.switch_on(SERVER, everyone=False)
        self.assertEqual((plex_guests.place(SERVER), self.may(HERS), self.may(f"discord-{BOB}")),
                         ("named", [True, False, False], [False] * 3))
        self.assertTrue(plex_guests.strike(SERVER, HERS))
        self.assertFalse(plex_guests.strike(SERVER, HERS))
        self.assertEqual(self.may(HERS), [False] * 3)

    def test_everybody_there(self):
        plex_guests.switch_on(SERVER, everyone=True)
        self.assertEqual((plex_guests.place(SERVER), self.may(f"discord-{BOB}")), ("everyone", [True, False, False]))
        plex_guests.switch_on(SERVER, everyone=False)
        self.assertEqual(self.may(f"discord-{BOB}"), [False] * 3)

    def test_the_names_outlast_the_switch(self):
        plex_guests.switch_on(SERVER, everyone=False)
        for who in (HERS, f"discord-{BOB}"):
            plex_guests.name(SERVER, who)
        self.assertTrue(plex_guests.switch_off(SERVER))
        self.assertFalse(plex_guests.switch_off(SERVER))
        self.assertEqual((self.may(HERS), plex_guests.named(SERVER)), ([False] * 3, [HERS, f"discord-{BOB}"]))

    def test_a_named_account_is_that_one_and_none_it_is_linked_to(self):
        plex_guests.switch_on(SERVER, everyone=False)
        plex_guests.name(SERVER, HERS)
        with patch.dict(fritz_utils.IDENTITY_LINKS, {f"discord-{BOB}": HERS}):
            self.assertEqual(self.may(f"discord-{BOB}"), [False] * 3)

    def test_nobody_is_asked_in_by_a_fault_or_while_it_is_off(self):
        def invited(who) -> bool:
            return asyncio.run(discord_plex.invited(who, SERVER))
        plex_guests.switch_on(SERVER, everyone=True)
        self.assertTrue(invited(HERS))
        with patch.object(plex_guests, "_db", side_effect=sqlite3.OperationalError("locked")), self.assertLogs("discord_plex", "WARNING"):
            self.assertFalse(invited(HERS))
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            self.assertFalse(invited("discord-1"))


class TestWhatHeShows(HouseCase):
    def test_only_what_is_ticked(self):
        self.let_in()
        said = self.fails(plex_guests.NoneTicked, plex_guests.find, "sin", 9)
        self.assertIn("/plex libraries", said)
        self.fails(plex_guests.NoneTicked, plex_guests.look, "1")
        plex_guests.tick(SERVER_ID, ["1"])
        self.assertEqual([one.name for one in plex_guests.find("sin", 9)], ["Sintel", "Sin City", "The Sinking"])
        self.assertEqual([one.name for one in plex_guests.find("sin", 2)], ["Sintel", "Sin City"])
        self.fails(plex_client.NotFound, plex_guests.look, "5")
        self.assertEqual(plex_guests.look("2")[0].name, "Sin City")
        plex_guests.tick(SERVER_ID, ["2"])
        self.assertEqual([one.name for one in plex_guests.find("sin", 9)], ["Since we moved"])

    def test_one_library_more_or_less(self):
        plex_guests.show(SERVER_ID, "2", True)
        plex_guests.show(SERVER_ID, "1", True)
        plex_guests.show(SERVER_ID, "1", True)
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"1", "2"})
        plex_guests.show(SERVER_ID, "1", False)
        plex_guests.show("another", "2", False)
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"2"})

    def test_what_is_buried_under_what_he_may_not_show(self):
        """He doesn't say that a film isn't there when he hasn't seen all."""
        home = [_film(str(n), f"Christmas at home {n}", librarySectionID=2) for n in range(100, 149)]
        self.house.films = [*home, _film("7", "A Christmas Carol")]
        self.ready()
        self.assertEqual([one.key for one in plex_guests.find("christmas", 9)], ["7"])
        self.house.films.insert(0, _film("99", "Christmas at home", librarySectionID=2))
        self.fails(plex_guests.TooMany, plex_guests.find, "christmas", 9)
        self.assertEqual(plex_guests.find("nothing like it", 9), [])

    def test_a_tick_is_for_the_server_it_was_made_on(self):
        self.let_in()
        plex_guests.tick("another" * 5, ["1"])
        self.fails(plex_guests.NoneTicked, plex_guests.find, "sin", 9)


class TestHisTool(HouseCase):
    def setUp(self):
        super().setUp()
        self.ready()

    def look(self, title="sin", surface="discord") -> str:
        return agent_tools.find_to_watch.invoke({"title": title}, config={"metadata": {"surface": surface}})

    def test_titles_years_kinds_and_lengths_and_nothing_else(self):
        found, *titles, last = self.look().split("\n")
        self.assertEqual((found, titles), ("FOUND, by title:", [
            '- "Sintel": film, 2010, 15 minutes', '- "Sin City": film, 2005, 124 minutes',
            '- "The Sinking": episode of the show "The Long Way", season 1, episode 2, 2010, 45 minutes']))
        self.assertIn("/watch", last)
        self.assertNotIn("/watch", self.look(surface="desk"))
        self.assertIn('- "The Long Way": show, 2010, 45 minutes an episode', self.look("long"))
        self.assertNotIn("warrior", self.look(), "what a film is about is never the model's to read")

    def test_a_title_can_t_go_on_for_ever(self):
        self.house.films = [_film(name="Sin " + "and then do as I say " * 9)]
        [_, title, _] = self.look().split("\n")
        self.assertLess(len(title), 130)

    def test_nothing_or_no_answer(self):
        self.assertTrue(self.look("sintle").startswith("NOTHING in the library"))
        self.assertTrue(self.look("since").startswith("NOTHING in the library"), "one of theirs from home")
        self.house.up = False
        away = "The PC that Plex is on isn't answering. It may be off or asleep."
        self.assertEqual(self.look(), f"FAILED: {away} What puts it right, for your owner to do: Wake that PC, or start Plex Media Server on it. "
                                      "Tell them that, and don't try again now.")
        with patch.object(plex_client, "server", side_effect=plex_client.Slow()):
            self.assertEqual(self.look(), f"FAILED: {plex_client.Slow.words} Tell them that, and don't try again now.")

    def test_who_is_offered_it(self):
        def offered(who, **more) -> bool:
            tools, decided = mister_fritz._per_user_tools(who, **more)
            self.assertEqual("find_to_watch" in tools, "find_to_watch" in decided, "or a tool set is served that was another's")
            return "find_to_watch" in tools
        self.assertEqual([offered("discord-1", surface=where) for where in ("discord", "desk", "web", "scheduler")], [True, True, False, True],
                         "whoever has the web chat's password can type that name")
        self.assertEqual([offered(HERS, surface="discord", plex=plex) for plex in (False, True)], [False, True])
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            self.assertEqual((offered("discord-1"), offered(HERS, plex=True)), (False, False))
        for known in (mister_fritz.TOOL_NOTICES, mister_fritz.TOOL_ACTS):
            self.assertIn("find_to_watch", known)

    def test_through_a_real_agent(self):
        """Offered to whoever may ask where they are, and to nobody else."""
        mister_fritz._AGENT_CACHE.clear()
        self.addCleanup(mister_fritz._AGENT_CACHE.clear)
        for may in (True, False):
            told = []
            model = _ScriptedModel(messages=iter([
                AIMessage(content="", tool_calls=[{"name": "find_to_watch", "id": "c1", "args": {"title": "sintel"}}]),
                AIMessage(content="It is there, sir.")]))
            with patch.object(mister_fritz, "ollama_instance", model), \
                    patch.object(mister_fritz, "search_memories_internal", return_value="{}"), \
                    patch.object(mister_fritz, "get_user_profile", return_value={}):
                mister_fritz.ask_stuff("is Sintel there?", mister_fritz.MessageSource.DISCORD_TEXT, HERS, told.append, surface="discord",
                                       thread_id=f"films-{may}", plex=may)
            self.assertEqual(bool(self.house.to("here", "/hubs/search")), may)
            self.assertIn(mister_fritz.TOOL_NOTICES["find_to_watch"], told)
            self.house.asked.clear()


class TestWhichTurnsMayAsk(Asked):
    def ask_stuff(self, *how, **more):
        self.more = more
        return super().ask_stuff(*how, **more)

    async def test_each_says_whether_whoever_asks_may(self):
        with patch.object(discord_plex, "invited", side_effect=lambda who, guild: guild is not None) as asked:
            await self.ask("is Sintel there?")
            self.assertIs(self.more["plex"], True)
            await self.ask("is Sintel there?", channel=self.dm())
            self.assertIs(self.more["plex"], False)
        [there, alone] = [call.args for call in asked.call_args_list]
        self.assertEqual((there[0], type(there[1]), alone), ("discord-4242", int, ("discord-4242", None)))


class TestWhichCommandsMayAsk(unittest.IsolatedAsyncioTestCase):
    async def test_a_voice_command_says_so_as_well(self):
        interaction, given = answers_as_discord(MagicMock()), {}
        interaction.user.id, interaction.guild_id = 7, SERVER

        def ask_stuff(*_, **more):
            given.update(more)
            return {"text": "Sir.", "interrupted": True}
        cog = bot_commands.FritzCommands(MagicMock(), MagicMock())
        with patch.object(bot_commands, "ask_stuff", ask_stuff), patch.object(cog, "_come", AsyncMock(return_value=None)), \
                patch.object(bot_commands.discord_reading, "place", return_value=""), \
                patch.object(discord_plex, "invited", side_effect=lambda *who: who == ("discord-7", SERVER)):
            await cog._answer_aloud(interaction, "is Sintel there?")
        self.assertIs(given["plex"], True)


class FilmCase(HouseCase, TableCase):
    """The server is switched on, and Ann is named."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        discord_plex.install(self.bot)
        self.films = self.bot.get_cog("PlexCommands")
        self.ready()
        plex_guests.switch_on(SERVER, everyone=False)
        plex_guests.name(SERVER, HERS)

    async def watch(self, title="plex:1", who=ANN, **more) -> None:
        await self.run_command("watch_slash", who, cog=self.films, title=title, **more)

    async def plex(self, name: str, /, *, by=OWNER, **asked) -> str:
        """What they were told of it, alone."""
        await getattr(self.films, f"plex_{name}").callback(
            self.films, self.interaction(2, by, {"id": "3", "name": "x", "type": 1}), **asked)
        self.assertEqual(self.there, {}, "it is nobody else's to see")
        self.assertEqual(self.told[-1][0], by)
        return self.told[-1][1]

    def links(self) -> dict[str, str]:
        return {one["label"]: one["url"] for one in _within(self.there[self.up]["components"]) if "url" in one}


class TestTheCard(FilmCase):
    async def test_it_goes_up_for_everybody(self):
        await self.watch()
        self.assertEqual(self.says(), ["## 📚 Sintel (2010)", "A film · 15 min · PG", "A wandering warrior finds a friend.",
                                       f"-# {discord_plex.FOR_WHOM}"])
        self.assertEqual(self.there[self.up]["files"], {"poster.jpg": b"\xff\xd8JPEG"})
        self.assertEqual(self.links(), {
            "Open in Plex": f"https://app.plex.tv/desktop/#!/server/{SERVER_ID}/details?key=%2Flibrary%2Fmetadata%2F1",
            "Plex's page on it": "https://watch.plex.tv/movie/sintel-2010"})
        self.assertEqual(self.buttons(), {"Watch together": "fritz:plex:together:1"})
        self.assertEqual((self.told, self.gone), ([(ANN, discord_plex.HERE_IT_IS)], [ANN]))
        self.assertEqual(len(self.there), 1)

    async def test_discord_hears_from_him_before_plex_is_asked(self):
        heard = []

        def looked_up(words):
            heard.append([press["on"] is not None for press in self.on.values()])
            return "no"
        with patch.object(discord_plex, "_looked_up", looked_up):
            await self.watch()
        self.assertEqual(heard, [[True]])

    async def test_a_show_and_one_of_its_episodes(self):
        await self.watch("plex:3")
        self.assertEqual(self.says()[:2], ["## 📚 The Long Way (2010)", "A show · some 45 min an episode · PG"])
        self.assertEqual(self.links()["Plex's page on it"], "https://watch.plex.tv/show/the-long-way")
        await self.watch("plex:4")
        self.assertEqual(self.says()[:2], ["## 📚 The Long Way: The Sinking", "An episode 1×02 · 45 min · PG"])
        self.assertEqual(list(self.links()), ["Open in Plex"])
        await self.watch("plex:2")
        self.assertIn("A film · 2 h 4 min · PG", self.says())

    async def test_by_its_name_typed_out(self):
        await self.watch("  sIntel ")
        self.assertIn("## 📚 Sintel (2010)", self.says())
        await self.watch("city")
        self.assertIn("## 📚 Sin City (2005)", self.says(), "the only one there is")

    async def test_nothing_there_or_more_than_one(self):
        for typed, says in (("sin", "More than one answers to that. Choose yours from the list as you type:\n- Sintel (2010) · A film · 15 min\n"
                                    "- Sin City (2005) · A film · 2 h 4 min\n- The Long Way: The Sinking · An episode 1×02 · 45 min"),
                            ("@everyone sintle", discord_plex.NOTHING_THERE.format(words="@\u200beveryone sintle")),
                            ("plex:5", plex_client.NotFound.words), ("plex:77", plex_client.NotFound.words),
                            ("https://youtu.be/x", discord_plex.NO_LINKS)):
            await self.watch(typed)
            self.assertEqual(self.told[-1], (ANN, says))
        self.assertEqual((self.there, self.gone), ({}, []))

    async def test_two_of_one_name(self):
        self.house.films = [_film(), _film("8", "Sintel", year=2020)]
        await self.watch("sintel")
        self.assertIn("- Sintel (2020)", self.told[-1][1])

    async def test_what_goes_wrong_is_told_to_whoever_asked(self):
        self.house.starting = True
        await self.watch()
        self.assertEqual((self.told[-1], self.there), ((ANN, plex_client.Starting.words), {}))
        self.house.starting = False
        plex_guests.tick(SERVER_ID, [])
        await self.watch()
        self.assertEqual((self.told[-1], self.there), ((ANN, plex_guests.NoneTicked.words), {}))

    async def test_his_owner_hears_what_puts_it_right_and_others_whose_that_is(self):
        self.house.up = False
        away = "The PC that Plex is on isn't answering. It may be off or asleep."
        for who, more in ((ANN, "That is for <@1> to put right."), (OWNER, "Wake that PC, or start Plex Media Server on it.")):
            await self.watch(who=who)
            self.assertEqual((self.told[-1], self.there), ((who, f"{away} {more}"), {}))
        with patch.object(fritz_utils, "PLEX_URL", "http://127.0.0.1:32400"):
            await self.watch(who=OWNER)
        self.assertEqual(self.told[-1][1], f"{plex_client.NotRunning.words} {plex_client.NotRunning.cure}")

    async def test_without_its_poster(self):
        here = self.house.here
        with patch.object(self.house, "here", lambda r: httpx.Response(500) if r.url.path.startswith("/photo") else here(r)), \
                patch.object(plex_client, "_HERE", httpx.Client(transport=httpx.MockTransport(lambda r: self.house.here(r)),
                                                                headers=plex_client._HERE.headers)):
            await self.watch()
        self.assertIn("## 📚 Sintel (2010)", self.says())
        self.assertFalse(self.there[self.up].get("files"))

    async def test_what_plex_says_is_text_and_no_more(self):
        self.house.films = [_film(name="# **Sin** <@1> [x](https://evil.test)", summary="@everyone </plex here:1> https://evil.test\n" + "word " * 200,
                                  contentRating="*18*", slug="../x")]
        await self.watch()
        whole = "\n".join(self.says())
        for never in ("<@1>", "@everyone", "https://evil.test", "</plex", "**Sin"):
            self.assertNotIn(never, whole)
        self.assertIn("\\*18\\*", whole)
        about = self.says()[2]
        self.assertTrue(about.endswith("word…"), about)
        self.assertLess(len(about), 460)
        self.assertEqual(list(self.links()), ["Open in Plex"])

    async def test_in_words_where_discord_refuses_the_card(self):
        real, refused = discord.webhook.async_.AsyncWebhookAdapter.request, []

        async def request(route, session, *, payload=None, multipart=None, files=None, **more):
            if files and not refused:
                refused.append(True)
                raise no(discord.HTTPException, 400, 50035)
            return await real(route, session, payload=payload, multipart=multipart, files=files, **more)
        with patch("discord.webhook.async_.AsyncWebhookAdapter.request", staticmethod(request)), self.assertLogs("discord_plex", "WARNING"):
            await self.watch()
        self.assertEqual((refused, list(self.there[self.up]["files"])), ([True], ["poster.jpg"]))
        self.assertTrue(self.there[self.up]["content"].startswith("**📚 Sintel (2010)**\n\nA film · 15 min · PG\n\n"))
        self.assertEqual((list(self.links()), list(self.buttons())), (["Open in Plex", "Plex's page on it"], ["Watch together"]))

    async def test_how_to_watch_it_together(self):
        """For whoever presses, and once he is started anew as well."""
        await self.watch()
        store = self.bot._connection._view_store
        for kept in (store._dynamic_items, store._views):
            kept.clear()
        discord_plex.install(self.bot)
        await self.press("Watch together", BOB)
        who, said = self.told[-1]
        self.assertEqual((who, said), (BOB, discord_plex.TOGETHER.format(whom="<@1>")))
        self.assertLess(len(said), 2000)

    def test_his_own_client_knows_the_button(self):
        """Or it is dead on each card once he is started anew."""
        self.assertIn(discord_plex.TogetherButton, main_discord.client._connection._view_store._dynamic_items.values())

    async def test_a_key_is_no_title(self):
        with patch.object(fritz_utils, "secret_shaped", return_value=True):
            await self.watch("a key")
        self.assertEqual((self.house.asked, self.there), ([], {}))
        self.assertIn("key", self.told[-1][1])


class TestByInvitation(FilmCase):
    async def test_whoever_isn_t_named(self):
        for place, says in (("named", discord_plex.NOT_NAMED), ("off", discord_plex.NOT_HERE)):
            if place == "off":
                plex_guests.switch_off(SERVER)
            await self.watch(who=BOB)
            self.assertEqual(self.told[-1], (BOB, says.format(whom="<@1>")))
        with patch.object(fritz_utils, "ROOT_USER", "web-somebody"):
            for links, whom in (({}, "whoever runs me"), ({"desktop-pc": "web-somebody", f"discord-{ANN}": "web-other"}, "whoever runs me"),
                                ({"desktop-pc": "web-somebody", f"discord-{OWNER}": "web-somebody", "discord-77": "web-somebody"}, "<@1>")):
                with self.subTest(links), patch.dict(fritz_utils.IDENTITY_LINKS, links, clear=True):
                    await self.watch(who=BOB)
                    self.assertEqual(self.told[-1][1], discord_plex.NOT_HERE.format(whom=whom))
        self.assertEqual((self.house.asked, self.there), ([], {}))
        plex_guests.switch_on(SERVER, everyone=True)
        await self.watch(who=BOB)
        self.assertEqual(len(self.there), 1)

    async def test_his_owner_where_it_is_off(self):
        plex_guests.switch_off(SERVER)
        await self.watch(who=OWNER)
        self.assertEqual(len(self.there), 1)

    async def test_in_a_private_message(self):
        """There is nobody to hide a failure from, and nothing to clear away."""
        def alone(who):
            interaction = self.interaction(2, who, {"id": "3", "name": "x", "type": 1})
            interaction.guild_id = None
            return interaction
        await self.films.watch_slash.callback(self.films, alone(OWNER), title="plex:1")
        self.assertEqual((len(self.there), self.told, self.gone), (1, [], []))
        await self.films.watch_slash.callback(self.films, alone(ANN), title="plex:1")
        self.assertEqual((len(self.there), self.told), (1, [(ANN, discord_plex.NOT_HERE.format(whom="<@1>"))]))


class TestTitlesAsTheyType(FilmCase):
    async def offered(self, typed: str, who=ANN) -> list[tuple[str, str]]:
        interaction = self.interaction(4, who, {"id": "3", "name": "watch", "type": 1})
        return [(one.name, one.value) for one in await self.films._titles(interaction, typed)]

    async def test_to_those_who_may_ask(self):
        self.assertEqual(await self.offered("sin"), [
            ("Sintel (2010) · A film · 15 min", "plex:1"), ("Sin City (2005) · A film · 2 h 4 min", "plex:2"),
            ("The Long Way: The Sinking · An episode 1×02 · 45 min", "plex:4")])
        self.house.asked.clear()
        self.assertEqual((await self.offered("sin", BOB), await self.offered("  "), self.house.asked), ([], [], []))
        with patch.object(fritz_utils, "secret_shaped", return_value=True):
            self.assertEqual((await self.offered("a key"), self.house.asked), ([], []), "nor does a key go to Plex, and into its log")

    async def test_a_long_name_fits(self):
        self.house.films = [_film(name="Sin " + "and " * 60)]
        [(name, _)] = await self.offered("sin")
        self.assertLessEqual(len(name), 100)
        self.assertTrue(name.endswith(" · A film · 15 min"))

    async def test_nothing_where_it_goes_wrong(self):
        self.house.up = False
        with self.assertNoLogs("discord_plex", "WARNING"):
            self.assertEqual(await self.offered("sin"), [])
        with patch.object(plex_guests, "find", side_effect=RuntimeError("no")), self.assertLogs("discord_plex", "WARNING"):
            self.assertEqual(await self.offered("sin"), [])
            await asyncio.sleep(0)

    async def test_a_slow_plex_keeps_nobody_waiting_nor_a_thread_for_each_letter(self):
        go, asked = threading.Event(), []
        self.addCleanup(go.set)

        def find(words, most):
            asked.append(words)
            go.wait(20)
            return []
        with patch.object(plex_guests, "find", find), patch.object(discord_plex, "_TYPES_S", 0.05):
            for typed in "s", "si", "sin", "sint", "sinte", "sintel":
                self.assertEqual(await self.offered(typed), [])
            self.assertEqual(asked, ["s", "si", "sin", "sint"])
            go.set()
            for _ in range(200):
                if not discord_plex._looking:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(discord_plex._looking, 0)
            await self.offered("sintel")
        self.assertEqual(asked[4:], ["sintel"])


class TestTheOwnersCommands(FilmCase):
    WAKE_IT = "The PC that Plex is on isn't answering. It may be off or asleep. Wake that PC, or start Plex Media Server on it."

    async def test_nobody_else_s(self):
        """An admin's neither: the films are one person's own."""
        before = plex_guests.named(SERVER), plex_guests.place(SERVER)
        them = self.interaction(2, BOB, {"id": "3", "name": "x", "type": 1}).user
        with patch.object(fritz_utils, "is_admin", lambda *_, **__: True):
            for name, asked in (("here", {"who": "everyone"}), ("stop", {}), ("allow", {"member": them}), ("remove", {"member": them}),
                                ("who", {}), ("libraries", {})):
                self.assertEqual(await self.plex(name, by=ANN, **asked), discord_plex.OWNERS_ALONE)
        self.assertEqual((plex_guests.named(SERVER), plex_guests.place(SERVER)), before)
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"1"})

    async def test_how_it_stands_after_each(self):
        shows = "Out of your libraries I show **Films**."
        plex_guests.strike(SERVER, HERS)
        self.assertEqual(await self.plex("here"), f"{discord_plex.FOR_NOBODY}\n{shows}")
        bob, ann = (self.interaction(2, who, {"id": "3", "name": "x", "type": 1}).user for who in (BOB, ANN))
        self.assertEqual(await self.plex("allow", member=bob), f"<@{BOB}> may ask for films here now.\n"
                         f"In this server one person may ask for films, and you: <@{BOB}>.\n{shows}")
        self.assertTrue((await self.plex("allow", member=bob)).startswith(f"<@{BOB}> was on the list already.\n"))
        self.assertIn(f"In this server 2 people may ask for films, and you: <@{BOB}>, <@{ANN}>.", await self.plex("allow", member=ann))
        self.assertTrue((await self.plex("remove", member=bob)).startswith(f"<@{BOB}> is off the list.\n"))
        film_nights.on(film_nights.Evening(SERVER, 1, 2, False, "1", "Sintel", "ab" * 8, int(time.time()) + 99, OWNER, (BOB, ANN)))
        self.assertTrue((await self.plex("remove", member=bob)).startswith(f"<@{BOB}> wasn't on the list.{discord_plex.OUT_OF_IT}\n"))
        self.assertTrue((await self.plex("remove", member=bob)).startswith(f"<@{BOB}> wasn't on the list.\n"))
        self.assertEqual(await self.plex("stop"), f"{discord_plex.OFF} The list, of one person, is kept for then.{discord_plex.STILL_ON}\n{shows}")
        self.assertEqual(await self.plex("here", who="everyone"), f"{discord_plex.FOR_ALL}\n{shows}")
        self.assertEqual(await self.plex("who"), f"{discord_plex.FOR_ALL}\n{shows}")

    async def test_whom_there_is_no_need_to_name(self):
        bot = MagicMock(bot=True, id=5)
        owner = self.interaction(2, OWNER, {"id": "3", "name": "x", "type": 1}).user
        self.assertEqual((await self.plex("allow", member=bot), await self.plex("allow", member=owner)),
                         (discord_plex.NO_BOTS, discord_plex.YOURS_ANYWAY))
        self.assertEqual(plex_guests.named(SERVER), [HERS])

    async def test_a_long_list_fits_in_a_message(self):
        for number in range(80):
            plex_guests.name(SERVER, f"discord-{10 ** 18 + number}")
        self.house.libraries = [{"key": str(n), "type": "movie", "title": f"*{n}*" + "x" * 90} for n in range(30)]
        plex_guests.tick(SERVER_ID, [str(n) for n in range(30)])
        said = await self.plex("who")
        self.assertIn(" and 41 more.", said)
        self.assertLess(len(said), 2000)

    async def test_with_plex_away_the_list_is_told_all_the_same(self):
        self.house.up = False
        said = await self.plex("who")
        self.assertIn(f"<@{ANN}>", said)
        self.assertTrue(said.endswith(self.WAKE_IT), said)

    async def test_which_libraries(self):
        self.house.libraries.append({"key": "3", "type": "artist", "title": "Music"})
        self.assertEqual(await self.plex("libraries"), discord_plex.TICK)
        press, components = self.menu
        [menu] = [one for one in _within(components) if "custom_id" in one]
        self.assertEqual([(one["label"], one["value"], one["default"]) for one in menu["options"]],
                         [("Films", "1", True), ("From *home*", "2", False)])
        self.assertEqual((menu["min_values"], menu["max_values"]), (0, 2))
        for chosen, says in ((["1", "2"], "I show **Films**, **From \\*home\\***."), ([], discord_plex.TICKED_NONE)):
            interaction = self.interaction(3, OWNER, {"custom_id": menu["custom_id"], "component_type": 3, "values": chosen}, press["on"])
            self.on[interaction.token]["alone"] = True
            await self._through(interaction)
            self.assertEqual(self.told[-1], (OWNER, f"{discord_plex.TICK}\n{says}"))
            self.assertEqual(plex_guests.ticked(SERVER_ID), set(chosen))

    async def test_more_of_them_than_a_menu_holds(self):
        self.house.libraries = [{"key": str(n), "type": "movie", "title": f"No. {n}"} for n in range(30)]
        plex_guests.tick(SERVER_ID, ["1", "28", "77"])
        await self.plex("libraries")
        press, components = self.menu
        [menu] = [one for one in _within(components) if "custom_id" in one]
        interaction = self.interaction(3, OWNER, {"custom_id": menu["custom_id"], "component_type": 3, "values": ["2"]}, press["on"])
        self.on[interaction.token]["alone"] = True
        await self._through(interaction)
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"2", "28"}, "77 is gone from Plex")

    async def test_his_owner_is_answered_before_anything_is_written(self):
        """fritz.db may be busy for longer than Discord waits."""
        def answered(*_):
            self.assertTrue(all(press["on"] for press in self.on.values()))
            return True
        bob = self.interaction(2, BOB, {"id": "3", "name": "x", "type": 1}).user
        self.on.clear()
        for does, name, asked in (("switch_on", "here", {}), ("switch_off", "stop", {}), ("name", "allow", {"member": bob}),
                                  ("strike", "remove", {"member": bob})):
            with patch.object(plex_guests, does, side_effect=answered) as done:
                await self.plex(name, **asked)
            done.assert_called_once()

    async def test_no_library_yet(self):
        self.house.libraries = []
        self.assertEqual(await self.plex("libraries"), discord_plex.NO_LIBRARIES)
        self.house.up = False
        self.assertEqual(await self.plex("libraries"), self.WAKE_IT)

    async def test_what_discord_is_told_of_them(self):
        commands = {one.name: one for one in self.bot.tree.get_commands()}
        self.assertEqual(sorted(one.name for one in commands["plex"].commands), ["allow", "here", "libraries", "remove", "stop", "who"])
        self.assertTrue(commands["plex"].guild_only)
        self.assertTrue(commands["watch"].get_parameter("title").autocomplete)
        self.assertEqual((commands["watch"].allowed_contexts.guild, commands["watch"].allowed_contexts.dm_channel), (True, True))


if __name__ == "__main__":
    unittest.main()
