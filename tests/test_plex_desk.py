"""Settings › Plex (plan 29, C3): what the desk asks of the brain (plex_desk.py),
and what Discord is asked for it (discord_plex.Servers). Against
test_plex_client's Plex server; nothing here reaches Discord or Plex."""
import asyncio
import os
import sqlite3
import threading
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import cinema_line
import discord_plex
import film_nights
import fritz_utils
import plex_client
import plex_desk
import plex_guests
import plex_keys
import widgets
from companion_protocol import CinemaEvening, CinemaLast, PlexAsk, PlexCinema, PlexPerson, PlexPlace, PlexSaid
from test_cinema_films import FILM, ROOM, CinemaCase, here
from test_plex_client import SERVER_ID, PlexCase, _film

HERE, THERE = 1088, 999
ZOJJA, FAOLAIN = "discord-20", "discord-21"


class InAServer:
    """His servers, as plex_desk asks after them."""

    def __init__(self):
        self.guilds = {HERE: "Rata Sum", THERE: "The Grove"}
        self.there = {(HERE, ZOJJA): ("Zojja", "zojja"), (HERE, "discord-1"): ("The owner", "owner")}
        self.looked_for: list = []

    def names(self):
        return list(self.guilds.items())

    def people(self, accounts):
        self.looked_for.append(accounts)
        return {(guild, one): self.there[guild, one] for guild, those in accounts.items() for one in those if (guild, one) in self.there}

    def find(self, guild_id, words):
        return None if words == "nobody says" else [(who, *names) for (guild, who), names in self.there.items()
                                                    if guild == guild_id and names[0].lower().startswith(words.lower())]


class DeskCase(PlexCase):
    def setUp(self):
        super().setUp()
        self.his = InAServer()
        for owner, name, value in ((fritz_utils, "ROOT_USER", "discord-1"), (fritz_utils, "PLEX_ENABLED", True),
                                   (fritz_utils, "PLEX_URL", "http://127.0.0.1:32400"), (plex_desk, "servers", self.his),
                                   (plex_desk, "_begun", None), (plex_desk, "_nothing", ""), (plex_desk, "_told", ""),
                                   (widgets, "_NOTES", {})):
            patched = patch.object(owner, name, value)
            patched.start()
            self.addCleanup(patched.stop)

    def ask(self, action: str, **more) -> PlexSaid:
        said = plex_desk.answer(PlexAsk(ask_id="plex-1", action=action, **more))
        self.assertEqual(said.ask_id, "plex-1")
        return said


class TestHowItStands(DeskCase):
    def test_switched_off_nothing_is_asked_of_plex(self):
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            for action, more in (("status", {}), ("sign_in", {}), ("places", {}), ("scan", {"library": "1"})):
                said = self.ask(action, **more)
                self.assertEqual((said.text, said.done, said.state.enabled, said.places), (plex_desk.OFF, action == "status", False, None), action)
        self.assertEqual(self.house.asked, [])

    def test_a_server_that_is_away_or_nobodys(self):
        self.house.up = False
        said = self.ask("status")
        self.assertEqual((said.done, said.text, said.places, said.people), (True, "", None, None))
        self.assertEqual((said.state.server, said.state.why, said.state.sign_in), ("away", plex_client.NotRunning.words, "out"))
        self.house.up, self.house.claimed = True, False
        state = self.ask("status").state
        self.assertEqual((state.server, state.version, state.why), ("unclaimed", "1.43.6.11212", plex_client.NoOwner.words))

    def test_before_he_is_let_in(self):
        state = self.ask("status").state
        self.assertEqual((state.server, state.sign_in, state.why, state.page, state.account, state.libraries), ("up", "out", "", "", "", []))
        self.assertEqual([r.url.path for r in self.house.to("here")], ["/identity"])

    def test_once_he_is_in(self):
        self.let_in()
        self.house.releases = [{"key": "a", "version": "1.44.0.1-abc", "state": "available"}]
        self.house.films.append(_film("2", "Gopr0042", guid="local://2", Media=[{"Part": [{"file": "C:\\Films\\GOPR0042.mkv"}]}]))
        self.house.libraries.append({"key": "7", "type": "artist", "title": "Music"})
        plex_guests.show(SERVER_ID, "1", True)
        state = self.ask("status").state
        self.assertEqual((state.server, state.sign_in, state.why, state.account, state.plex_pass, state.open_outside, state.newer, state.watching),
                         ("up", "in", "", "Zojja", False, False, "1.44.0.1", 0))
        self.assertEqual([one.model_dump() for one in state.libraries], [
            {"key": "1", "name": "Films", "kind": "films", "folders": ["C:\\Films"], "titles": 2, "unmatched": 1, "called": ["GOPR0042.mkv"],
             "scanning": False, "shown": True}])
        self.assertEqual(self.house.to("here", "/updater/check"), [], "the server looks by itself")

    def test_a_library_plex_wont_count(self):
        self.let_in()
        self.house.libraries = [{"key": str(n), "type": "movie", "title": f"Films {n}", "Location": []} for n in (1, 2, 3)]
        for failed, asked in ((plex_client.Failing, 3), (plex_client.Slow, 1), (plex_client.NotRunning, 1)):
            with self.subTest(failed.__name__), patch.object(plex_client, "holds", side_effect=failed()) as holds:
                state = self.ask("status").state
                self.assertEqual([(one.titles, one.unmatched, one.called, one.shown) for one in state.libraries], [(None, 0, [], False)] * 3)
                self.assertEqual((holds.call_count, state.why, state.account), (asked, "", "Zojja"), "each would be waited for as long")

    def test_a_side_question_that_fails_keeps_nothing_else_back(self):
        self.let_in()
        with patch.object(plex_client, "update", side_effect=plex_client.Slow()):
            state = self.ask("status").state
        self.assertEqual((state.sign_in, state.why, state.account, state.newer, len(state.libraries)), ("in", "", "Zojja", "", 1))
        with patch.object(plex_client, "account", side_effect=plex_client.Slow()):
            state = self.ask("status").state
        self.assertEqual((state.sign_in, state.why, state.account, len(state.libraries)), ("in", plex_client.Slow.words, "", 1))

    def test_turned_out_he_is_out(self):
        self.let_in()
        self.house.tv_tokens.clear()
        self.house.refuses_all, self.house.expired = True, 401
        self.house.tv_status["/api/v2/auth/token"] = (422, "JWK not found")
        state = self.ask("status").state
        self.assertEqual((state.server, state.sign_in, state.why), ("up", "out", plex_client.TurnedOut.words))

    def test_whether_the_server_is_beside_him(self):
        for url, container, beside in (("http://127.0.0.1:32400", "", True), ("http://localhost:32400", "", True), ("http://[::1]:32400", "", True),
                                       ("https://192-0-2-7.abc.plex.direct:32400", "", False), ("http://192.0.2.7:32400", "", False),
                                       ("http://127.0.0.1:32400", "host.docker.internal", False), ("http://[broken", "", False)):
            with self.subTest(url, container=container), patch.object(fritz_utils, "PLEX_URL", url), \
                    patch.dict(os.environ, {"FRITZ_DOCKER_HOST": container}):
                self.assertIs(fritz_utils.plex_is_here(), beside)
                self.house.up = False
                self.assertIs(self.ask("status").state.beside, beside)


class TestANewerVersion(DeskCase):
    NEW = [{"key": "a", "version": "1.44.0.1-abc", "state": "available"}]

    def note(self) -> str | None:
        there = widgets.note_of("discord-1")
        return there and there.text

    def test_he_looks_at_night_and_leaves_a_note_once(self):
        self.let_in()
        plex_desk.nightly()
        self.assertEqual(self.house.to("here", "/updater/check")[0].url.params["download"], "0")
        self.assertIsNone(self.note())
        self.house.releases = self.NEW
        plex_desk.nightly()
        self.assertEqual(self.note(), "Plex has a newer version, 1.44.0.1: see Settings › Plex.")
        old = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
        widgets._NOTES["discord-1"] = widgets.DeskNote(text="Bread, and oil.", at=old)
        plex_desk.nightly()
        self.assertEqual(self.note(), "Bread, and oil.", "they have been told")
        self.house.releases = [{**self.NEW[0], "version": "1.45.0.1-abc"}]
        with patch.object(plex_desk, "_HIS_NOTE_STAYS", timedelta(0)):
            plex_desk.nightly()
        self.assertIn("1.45.0.1", self.note())
        self.assertEqual(self.house.to("here", "/updater/apply"), [], "that restarts the server")

    def test_a_note_of_his_own_is_left_for_a_day(self):
        self.let_in()
        self.house.releases = self.NEW
        widgets.leave_note("discord-1", "Bread, and oil.")
        plex_desk.nightly()
        self.assertEqual(self.note(), "Bread, and oil.")
        old = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
        widgets._NOTES["discord-1"] = widgets.DeskNote(text="Bread, and oil.", at=old)
        plex_desk.nightly()
        self.assertIn("1.44.0.1", self.note())

    def test_the_note_goes_once_it_is_in(self):
        self.let_in()
        for sees in (lambda: self.ask("status"), plex_desk.nightly):
            self.house.releases = self.NEW
            plex_desk.nightly()
            self.assertIn("1.44.0.1", self.note())
            self.house.releases = []
            sees()
            self.assertIsNone(self.note())
        self.house.releases = self.NEW
        plex_desk.nightly()
        widgets.leave_note("discord-1", "Bread, and oil.")
        self.house.releases = []
        self.ask("status")
        self.assertEqual(self.note(), "Bread, and oil.", "not one of his own")

    def test_nothing_is_asked_that_he_has_no_way_into(self):
        plex_desk.nightly()
        self.let_in()
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            plex_desk.nightly()
        self.assertEqual(self.house.to("here", "/updater/check"), [])
        self.house.releases = self.NEW
        plex_desk.nightly()
        self.house.up = False
        with self.assertLogs("plex_desk", "INFO") as caught:
            plex_desk.nightly()
        self.assertIn("can't be told tonight (NotRunning)", caught.output[0])
        self.assertIn("1.44.0.1", self.note(), "no answer isn't no newer one")

    def test_who_an_update_would_break_off(self):
        self.let_in()
        self.house.watching = [_film(User={"id": "1", "title": "Zojja"}, Player={"product": "Plex Web", "state": "playing"})]
        self.assertEqual(self.ask("status").state.watching, 0, "only where there is a newer one")
        self.assertEqual(self.house.to("here", "/status/sessions"), [])
        self.house.releases = self.NEW
        self.assertEqual(self.ask("status").state.watching, 1)
        with patch.object(plex_client, "playing", side_effect=plex_client.Slow()):
            state = self.ask("status").state
        self.assertEqual((state.newer, state.watching), ("1.44.0.1", None), "not that nobody is")


class TestLettingHimInFromTheDesk(DeskCase):
    def setUp(self):
        super().setUp()
        self.waited, self.goes_on = threading.Event(), threading.Event()
        self.addCleanup(self.goes_on.set)
        stands_in = plex_client._wait

        def wait(seconds: float) -> None:
            self.waited.set()
            self.assertTrue(self.goes_on.wait(10))
            stands_in(seconds)
        patched = patch.object(plex_client, "_wait", wait)
        patched.start()
        self.addCleanup(patched.stop)

    def ended(self) -> None:
        self.goes_on.set()
        for thread in threading.enumerate():
            if thread.name == "plex-sign-in":
                thread.join(10)
                self.assertFalse(thread.is_alive())

    def test_from_the_page_to_being_in(self):
        said = self.ask("sign_in")
        self.assertEqual((said.text, said.done, said.state.sign_in), ("", True, "waiting"))
        self.assertTrue(said.state.page.startswith("https://app.plex.tv/auth#?clientID="))
        self.assertTrue(self.waited.wait(10))
        # Another desk's press, or a second one, is for the same page.
        self.assertEqual(self.ask("sign_in").state.page, said.state.page)
        self.assertEqual(len(self.house.to("tv", "/api/v2/pins")), 1)
        self.house.approved = True
        self.ended()
        state = self.ask("status").state
        self.assertEqual((state.sign_in, state.page, state.why, state.account), ("in", "", "", "Zojja"))

    def test_stopped_it_is_nobodys(self):
        self.ask("sign_in")
        self.assertTrue(self.waited.wait(10))
        self.house.approved = True
        state = self.ask("stop_sign_in").state
        self.assertEqual((state.sign_in, state.page, state.why), ("out", "", ""))
        self.ended()
        self.assertEqual(self.ask("status").state.sign_in, "out")
        self.assertEqual(self.ask("stop_sign_in").done, True, "with none to stop")

    def test_one_stopped_says_nothing_of_the_next(self):
        self.ask("sign_in")
        self.assertTrue(self.waited.wait(10))
        self.ask("stop_sign_in")
        with patch.object(plex_client.SignIn, "wait", lambda begun: self.goes_on.wait(10) and False):
            second = self.ask("sign_in").state
        plex_desk._wait_for(MagicMock(wait=lambda: False))
        self.assertEqual(self.ask("status").state.page, second.page)
        self.ended()
        self.assertEqual(self.ask("status").state.why, plex_desk.NOBODY_CAME)

    def test_stopped_as_he_is_being_let_in(self):
        """plex.tv has been asked and its answer is on its way."""
        for action in ("stop_sign_in", "sign_out"):
            with self.subTest(action):
                asked, answers, ask_tv = threading.Event(), threading.Event(), plex_client._tv
                self.addCleanup(answers.set)

                def held(method, path, **more):
                    said = ask_tv(method, path, **more)
                    if path.startswith("/api/v2/pins/"):
                        asked.set()
                        self.assertTrue(answers.wait(10))
                    return said
                self.house.approved = True
                self.goes_on.set()
                with patch.object(plex_client, "_tv", held):
                    self.ask("sign_in")
                    self.assertTrue(asked.wait(10))
                    self.assertEqual(self.ask(action).state.sign_in, "out")
                    answers.set()
                    self.ended()
                self.assertIsNone(plex_keys.load())
                self.assertEqual(self.ask("status").state.why, "")

    def test_a_reason_is_over_once_he_is_in(self):
        with patch.object(plex_desk, "_nothing", plex_desk.NOBODY_CAME):
            self.assertEqual(self.ask("status").state.why, plex_desk.NOBODY_CAME)
            self.let_in()       # by the host command
            self.assertEqual(self.ask("status").state.why, "")

    def test_why_it_came_to_nothing(self):
        for failed, words in ((None, plex_desk.NOBODY_CAME), (plex_client.WrongClock(), plex_client.WrongClock.words),
                              (sqlite3.OperationalError("locked"), plex_desk.SIGN_IN_FAILED)):
            with self.subTest(words), patch.object(plex_client.SignIn, "wait", side_effect=failed, return_value=False):
                with (self.assertLogs("plex_desk", "ERROR") if words == plex_desk.SIGN_IN_FAILED else self.assertNoLogs("plex_desk", "ERROR")):
                    self.ask("sign_in")
                    self.ended()
                state = self.ask("status").state
                self.assertEqual((state.sign_in, state.why), ("out", words))
        # The next has nothing of it, however it goes.
        self.assertEqual(self.ask("sign_in").state.why, "")

    def test_one_that_cant_be_begun(self):
        self.house.tv_status["/api/v2/pins"] = 503
        said = self.ask("sign_in")
        self.assertEqual((said.done, said.text, said.state.sign_in), (False, plex_client.PlexTvAway.words, "out"))
        with patch.object(plex_keys, "can_keep", return_value=False):
            self.assertEqual(self.ask("sign_in").text, plex_desk.NOWHERE_SAFE)

    def test_signed_out(self):
        self.let_in()
        said = self.ask("sign_out")
        self.assertEqual((said.done, said.text, said.state.sign_in), (True, plex_desk.SIGNED_OUT, "out"))
        self.assertIsNone(plex_keys.load())
        self.assertEqual(self.ask("sign_out").text, plex_desk.NOT_IN)

    def test_signing_out_ends_one_under_way(self):
        self.ask("sign_in")
        self.assertTrue(self.waited.wait(10))
        self.house.approved = True
        self.assertEqual(self.ask("sign_out").state.sign_in, "out")
        self.ended()
        self.assertIsNone(plex_keys.load())


class TestHisOwnersFilms(DeskCase):
    def setUp(self):
        super().setUp()
        self.let_in()
        self.folder = os.path.join(os.path.dirname(self.db), "Holidays")
        os.mkdir(self.folder)

    def test_a_folder_becomes_a_library_he_may_show(self):
        said = self.ask("add_library", kind="shows", folder=f" {self.folder} ")
        self.assertEqual((said.done, said.text), (True, plex_desk.MADE.format(name="Shows")))
        self.assertEqual([(one["name"], one["type"], one["location"]) for one in self.house.made], [("Shows", "2", self.folder)])
        self.assertEqual([(one.name, one.shown, one.scanning) for one in said.state.libraries], [("Films", False, False), ("Shows", True, True)])

    def test_a_second_one_is_called_as_its_folder(self):
        self.assertEqual(self.ask("add_library", kind="films", folder=self.folder + os.sep).text, plex_desk.MADE.format(name="Holidays"))

    def test_one_plex_has_already_isnt_made_twice(self):
        self.house.libraries.append({"key": "4", "type": "movie", "title": "Ours", "Location": [{"path": self.folder}]})
        written = os.path.join(self.folder, ".", "").upper() if os.name == "nt" else os.path.join(self.folder, ".")
        said = self.ask("add_library", kind="films", folder=written)
        self.assertEqual((said.done, said.text, self.house.made), (True, plex_desk.HAD.format(name="Ours"), []))
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"4"})
        # Of shows it has none there.
        self.assertEqual(self.ask("add_library", kind="shows", folder=self.folder).text, plex_desk.MADE.format(name="Shows"))

    def test_no_such_folder_or_one_that_isnt_plexs(self):
        for folder in (os.path.join(self.folder, "gone"), ".", self.db):
            self.assertEqual(self.ask("add_library", kind="films", folder=folder).text, plex_desk.NO_FOLDER, folder)
        with patch.object(fritz_utils, "PLEX_URL", "http://192.0.2.7:32400"):
            said = self.ask("add_library", kind="films", folder=self.folder)
        self.assertEqual((said.done, said.text, self.house.made), (False, plex_desk.NOT_BESIDE, []))

    def test_what_he_may_show(self):
        self.assertTrue(self.ask("show", library="1").state.libraries[0].shown)
        self.assertEqual(plex_guests.ticked(SERVER_ID), {"1"})
        self.assertFalse(self.ask("hide", library="1").state.libraries[0].shown)

    def test_looked_through_again(self):
        self.assertTrue(self.ask("scan", library="1").done)
        self.assertEqual([r.method for r in self.house.to("here", "/library/sections/1/refresh")], ["POST"])

    def test_when_plex_fails_he_says_so_and_how_it_stands(self):
        self.house.up = False
        said = self.ask("show", library="1")
        self.assertEqual((said.done, said.text, said.state.server), (False, plex_client.NotRunning.words, "away"))


class TestWhoMayAskFromTheDesk(DeskCase):
    def test_his_servers_and_those_named(self):
        plex_guests.switch_on(HERE, everyone=False)
        for who in (ZOJJA, FAOLAIN):
            plex_guests.name(HERE, who)
        said = self.ask("places")
        self.assertEqual((said.done, said.text, said.state), (True, "", None))
        self.assertEqual(said.places, [
            PlexPlace(place="1088", name="Rata Sum", who="named", people=[PlexPerson(person=ZOJJA, name="Zojja", handle="zojja"),
                                                                       PlexPerson(person=FAOLAIN, name="", handle="")]),
            PlexPlace(place="999", name="The Grove", who="off", people=[])])
        self.assertEqual(self.his.looked_for, [{HERE: [ZOJJA, FAOLAIN]}], "and nobody's name of a server with nobody named")
        self.assertEqual(self.house.asked, [], "it is no question to Plex")

    def test_switched(self):
        for who in ("named", "everyone", "off"):
            said = self.ask("place", place="1088", who=who)
            self.assertEqual((said.done, said.places[0].who, plex_guests.place(HERE)), (True, who, who))

    def test_named_and_struck(self):
        self.assertEqual([one.person for one in self.ask("allow", place="1088", person=ZOJJA).places[0].people], [ZOJJA])
        self.assertEqual(self.ask("allow", place="1088", person="discord-1").places[0].people[1:], [], "his owner needs no naming")
        with patch("film_nights.uninvite") as out:
            self.assertEqual(self.ask("remove", place="1088", person=ZOJJA).places[0].people, [])
        out.assert_called_once_with(1088, ZOJJA)            # of its evening, too

    def test_found_by_name(self):
        said = self.ask("find", place="1088", words="zo")
        self.assertEqual((said.people, said.places, said.done), ([PlexPerson(person=ZOJJA, name="Zojja", handle="zojja")], None, True))
        self.assertEqual(self.ask("find", place="1088", words="the").people, [], "not his owner")
        self.assertEqual(self.ask("find", place="1088", words="q").people, [])
        said = self.ask("find", place="1088", words="nobody says")
        self.assertEqual((said.people, said.done, said.text), (None, False, plex_desk.NOT_LOOKED_UP))

    def test_a_server_he_is_no_longer_in(self):
        for action, more in (("place", {"who": "everyone"}), ("allow", {"person": ZOJJA}), ("remove", {"person": ZOJJA}), ("find", {"words": "zo"})):
            said = self.ask(action, place="5", **more)
            self.assertEqual((said.done, said.text, said.places is None), (False, plex_desk.NOT_THERE, action == "find"), action)
        self.assertEqual((plex_guests.place(5), plex_guests.named(5)), ("off", []))

    def test_done_though_discord_says_nothing_after(self):
        plex_guests.name(HERE, ZOJJA)
        with patch.object(self.his, "people", side_effect=TimeoutError()), self.assertLogs("plex_desk", "WARNING"):
            said = self.ask("place", place=str(HERE), who="everyone")
            self.assertEqual((said.done, said.text, said.places), (True, "", None))
            self.assertEqual(plex_guests.place(HERE), "everyone")
            said = self.ask("places")
            self.assertEqual((said.done, said.text, said.places), (False, plex_desk.NOT_LOOKED_UP, None))

    def test_not_on_discord(self):
        with patch.object(plex_desk, "servers", None):
            for action, more in (("places", {}), ("place", {"place": "1088", "who": "named"}), ("find", {"place": "1088", "words": "zo"})):
                said = self.ask(action, **more)
                self.assertEqual((said.done, said.text, said.places), (False, plex_desk.NOT_ON_DISCORD, None), action)


class TestTheCinema(CinemaCase):
    """Settings › Plex › The cinema (C24)."""

    def setUp(self):
        super().setUp()
        self.ready()
        self.servers = SimpleNamespace(knows=MagicMock(return_value=True))
        patched = patch.multiple(plex_desk, servers=self.servers, _door=("", None, 0.0))
        patched.start()
        self.addCleanup(patched.stop)

    def ask(self, action, **more):
        return plex_desk.answer(PlexAsk(ask_id="plex-1", action=action, **more))

    def an_evening(self):
        self.cinema.cut("1", "x", {})
        self.cinema.films["2"] = replace(self.cinema.films["1"], id="ef" * 8, key="2", broken=frozenset({"made"}))
        self.cinema.open("Sintel", [1], [1], 9_000.5, FILM)
        film_nights.on(film_nights.Evening(9, 8, 7, False, "1", "Sintel (2010)", ROOM, 9000, 1, ()))

    def test_what_there_is(self):
        said = self.ask("cinema")
        self.assertEqual((said.done, said.state, said.places), (True, None, None))
        self.assertEqual(said.cinema, PlexCinema(there=True, evenings=[], films=[], last=None, back="https://cinema.test/back", known=True))
        self.servers.knows.assert_called_with("https://cinema.test")
        self.an_evening()
        film_nights.off("ff" * 8, film_nights.Last(5, 1, 1))
        said = self.ask("cinema").cinema
        self.assertEqual(said.evenings, [CinemaEvening(evening=ROOM, name="Sintel (2010)", until=9000, came=0, served=0)])
        self.assertEqual([(one.evening, one.name, one.done, one.broken, one.shown) for one in said.films],
                         [(FILM, "Sintel (2010)", 0.1, False, True), ("ef" * 8, "Sin City (2005)", 0.1, True, False)])
        self.assertIsNone(said.last, "that was none of his")

    def test_an_evening_is_ended(self):
        self.an_evening()
        said = self.ask("end_evening", evening=ROOM)
        self.assertEqual((said.done, said.text, said.cinema.evenings), (True, plex_desk.ENDED, []))
        said = self.ask("end_evening", evening=ROOM)
        self.assertEqual((said.done, said.text), (False, plex_desk.NOT_ON))
        film_nights.off(ROOM, film_nights.Last(5, 7, None))
        self.assertEqual(self.ask("cinema").cinema.last, CinemaLast(at=5, came=7, served=None))

    def test_a_film_is_deleted(self):
        self.an_evening()
        said = self.ask("drop_film", evening="ef" * 8)
        self.assertEqual((said.done, said.text, len(said.cinema.films)), (True, plex_desk.DELETED, 1))
        self.cinema.fails["drop"] = cinema_line.No("it is shown")
        said = self.ask("drop_film", evening=FILM)
        self.assertEqual((said.done, said.text), (False, plex_desk.SHOWS_IT))

    def test_while_there_is_none(self):
        for fails, said in (({"how": cinema_line.Away("x"), "end": cinema_line.Away("x"), "drop": cinema_line.Away("x")}, here()), ({}, None)):
            self.beside(said)
            if self.cinema:
                self.cinema.fails = fails
            self.assertEqual(self.ask("cinema").cinema.there, False)
            for action in ("end_evening", "drop_film"):
                got = self.ask(action, evening=ROOM)
                self.assertEqual((got.done, got.text), (False, plex_desk.NO_CINEMA))
        self.assertEqual((self.ask("cinema").cinema.back, self.ask("cinema").cinema.known), ("", None))

    def test_whether_discord_knows_its_door(self):
        self.servers.knows.side_effect = TimeoutError()
        self.assertIsNone(self.ask("cinema").cinema.known)
        with patch.object(plex_desk, "servers", None):
            self.assertIsNone(self.ask("cinema").cinema.known)

    def test_a_newer_plex_is_another_matter(self):
        """Settings asks how the server does before it asks this, and he told
        his owner of a newer one: neither forgets what the other knows."""
        with patch.object(widgets, "leave_note") as left:
            for newer in ("1.50.0", "1.50.0", "", ""):
                plex_desk._note(newer)
                self.assertIs(self.ask("cinema").cinema.known, True)
        left.assert_called_once()
        self.servers.knows.assert_called_once()

    def test_discord_isnt_asked_as_often_as_he_is(self):
        now = [100.0]
        self.servers.knows.return_value = False
        with patch.object(plex_desk.time, "monotonic", lambda: now[0]):
            for _ in range(3):
                self.assertIs(self.ask("cinema").cinema.known, False)
            self.assertEqual(self.servers.knows.call_count, 1)
            now[0] += plex_desk.TOLD_S
            self.servers.knows.return_value = True
            self.assertIs(self.ask("cinema").cinema.known, True)
            self.beside(here(address="https://other.test"))
            self.ask("cinema")
        self.servers.knows.assert_called_with("https://other.test")
        self.assertEqual(self.servers.knows.call_count, 3)

    def test_switched_off(self):
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            said = self.ask("cinema")
        self.assertEqual((said.done, said.text, said.cinema, self.cinema.asked), (False, plex_desk.OFF, None, []))


class TestWhatDiscordIsAsked(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.guilds = {number: MagicMock(spec=discord.Guild, id=number, query_members=AsyncMock(return_value=[])) for number in (HERE, THERE)}
        self.guilds[HERE].name, self.guilds[THERE].name = "the \u202egrove\n", "Rata Sum"
        self.client = SimpleNamespace(guilds=list(self.guilds.values()), get_guild=self.guilds.get)
        patched = patch.object(plex_desk, "servers", None)
        patched.start()
        self.addCleanup(patched.stop)

    @staticmethod
    def member(number: int, name: str, bot: bool = False):
        return SimpleNamespace(id=number, display_name=name, name=name.lower(), bot=bot)

    async def his(self) -> discord_plex.Servers:
        discord_plex.keep(self.client)
        his = plex_desk.servers
        discord_plex.keep(self.client)
        self.assertIs(plex_desk.servers, his, "at another login")
        return his

    async def test_his_servers_by_name(self):
        his = await self.his()
        self.assertEqual(await asyncio.to_thread(his.names), [(THERE, "Rata Sum"), (HERE, "the grove")])

    async def test_those_named_are_asked_for_by_number(self):
        his = await self.his()
        self.guilds[HERE].query_members.return_value = [self.member(20, "Zojja")]
        self.guilds[THERE].query_members.side_effect = asyncio.TimeoutError()
        with self.assertLogs("discord_plex", "WARNING"):
            found = await asyncio.to_thread(his.people, {HERE: [ZOJJA, FAOLAIN], THERE: [ZOJJA], 5: [ZOJJA]})
        self.assertEqual(found, {(HERE, ZOJJA): ("Zojja", "zojja")})
        self.guilds[HERE].query_members.assert_awaited_once_with(cache=False, user_ids=[20, 21], limit=100)

    async def test_somebody_is_found_by_the_beginning_of_their_name(self):
        his = await self.his()
        self.guilds[HERE].query_members.return_value = [self.member(20, "Zojja"), self.member(30, "Zoetrope", bot=True)]
        self.assertEqual(await asyncio.to_thread(his.find, HERE, "zo"), [(ZOJJA, "Zojja", "zojja")])
        self.guilds[HERE].query_members.assert_awaited_once_with(cache=False, query="zo", limit=discord_plex._MOST_FOUND)
        self.guilds[HERE].query_members.return_value = []
        self.assertEqual(await asyncio.to_thread(his.find, HERE, "q"), [])
        self.guilds[HERE].query_members.side_effect = discord.ClientException("closed")
        with self.assertLogs("discord_plex", "WARNING") as logged:
            self.assertIsNone(await asyncio.to_thread(his.find, HERE, "zo"))
        self.assertNotIn("zo", logged.output[0].split(":", 2)[2])

    async def test_discord_is_waited_for_only_so_long(self):
        his = await self.his()

        async def slow(**_):
            await asyncio.sleep(30)
        self.guilds[HERE].query_members.side_effect = slow
        with patch.object(discord_plex, "_LOOKS_S", 0.02), self.assertLogs("discord_plex", "WARNING"):
            self.assertIsNone(await asyncio.to_thread(his.find, HERE, "zo"))
        self.guilds[HERE].query_members.side_effect = RuntimeError("Websocket is not available")
        with self.assertLogs("discord_plex", "WARNING"):
            self.assertIsNone(await asyncio.to_thread(his.find, HERE, "zo"))
            self.assertEqual(await asyncio.to_thread(his.people, {HERE: [ZOJJA]}), {})


if __name__ == "__main__":
    unittest.main()
