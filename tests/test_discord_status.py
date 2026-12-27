"""His status on Discord (plan 23, R14). Neither Discord nor Ollama is here."""
import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import ollama

import almanac
import discord_status
import fritz_utils
from library import Found
from discord_status import BUSY, GAP_SEC, LOOK_UNWELL_SEC, LOOK_WELL_SEC, ON_ITS_DAY, READY, UNWELL, WAKING
from tests.test_bot_commands import _fake_interaction, _make_cog, _voice


class StatusCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now, self.warming = 1000.0, False
        self.today = None
        self.line = discord_status.StatusLine(clock=lambda: self.now, today=lambda: self.today)
        self.line._warming = lambda: self.warming
        self.line._client = self.client = MagicMock(change_presence=AsyncMock())
        self.line._models = self.models = MagicMock(ps=AsyncMock())

    def told(self) -> list:
        """What Discord was told, as the lines of the module."""
        calls = [c.kwargs for c in self.client.change_presence.await_args_list]
        self.client.change_presence.reset_mock()
        return [(c["status"], c["activity"].name) for c in calls]

    async def later(self, seconds) -> list:
        """All he told Discord by then."""
        until = self.now + seconds
        while True:
            wait = await self.line._see_to_it()
            if self.now + wait > until:
                self.now = until
                return self.told()
            self.now += wait


class TestWhatItSays(StatusCase):
    async def test_he_is_there(self):
        self.assertEqual(await self.later(0), [READY])
        self.assertIsInstance(READY[0], discord.Status)
        with self.assertNoLogs("discord_status"):
            self.assertEqual(await self.later(600), [], "once is enough")

    async def test_he_wakes(self):
        self.warming = True
        self.assertEqual(await self.later(30), [WAKING])
        # Nothing says when they are loaded: he looks.
        self.assertEqual(await self.line._see_to_it(), discord_status.WARMING_LOOK_SEC)
        self.warming = False
        self.assertEqual(await self.later(0), [READY])

    async def test_a_model_that_never_answers(self):
        self.warming = True
        self.assertEqual(await self.later(599), [WAKING])
        self.assertEqual(await self.later(1), [READY])
        self.assertEqual(await self.later(600), [])
        self.assertGreater(await self.line._see_to_it(), discord_status.WARMING_LOOK_SEC, "nor is it looked for")

    async def test_he_wakes_again_when_ollama_has_been_away(self):
        """However long he has run by then, or it was away."""
        self.warming = True
        await self.later(30)
        self.warming = False
        self.assertEqual(await self.later(3600), [READY])
        self.models.ps.side_effect, self.warming = ConnectionError, True
        with self.assertLogs("discord_status", "INFO"):
            self.assertEqual(await self.later(discord_status.WARM_LOOK_SEC), [UNWELL], "not that he wakes")
            self.assertEqual(await self.later(3600), [])
            self.assertGreater(await self.line._see_to_it(), discord_status.WARMING_LOOK_SEC, "not every second")
            self.models.ps.side_effect = None
            self.assertEqual(await self.later(LOOK_UNWELL_SEC), [WAKING])
            self.assertEqual(await self.later(500), [])
        self.warming = False
        self.assertEqual(await self.later(1), [READY])

    async def test_he_wakes_though_nobody_saw_it_go(self):
        """It was away, and is back, between two of his own looks."""
        await self.later(62)
        self.warming = True
        self.assertEqual(await self.later(25), [WAKING])
        self.warming = False
        self.assertEqual(await self.later(GAP_SEC), [READY])

    async def test_somebody_has_asked_him_something(self):
        await self.later(60)
        with self.line.attending():
            self.assertEqual(await self.later(0), [BUSY])
            with self.line.attending():
                self.assertEqual(await self.later(GAP_SEC), [])
            self.assertEqual(await self.later(GAP_SEC), [], "there is still the first")
        self.assertEqual(await self.later(0), [READY])

    async def test_a_turn_that_fails_is_over_too(self):
        with self.assertRaises(ZeroDivisionError), self.line.attending():
            raise ZeroDivisionError
        self.assertEqual(self.line.says(), READY)

    async def test_which_comes_first(self):
        self.warming = True
        with self.line.attending():
            self.assertEqual(self.line.says(), BUSY)
            self.line._unwell = True
            self.assertEqual(self.line.says(), UNWELL)

    def test_it_fits_discord(self):
        for _, words in (READY, BUSY, WAKING, UNWELL, *ON_ITS_DAY.values()):
            self.assertLessEqual(len(words), 128)


class TestOnItsDay(StatusCase):
    async def test_it_comes_and_goes_with_the_day(self):
        self.assertEqual(await self.later(60), [READY])
        for day in (almanac.FULL_MOON, almanac.SOLSTICE, almanac.EQUINOX):
            with self.subTest(day):
                self.today = day
                self.assertEqual(await self.later(discord_status.WARM_LOOK_SEC), [ON_ITS_DAY[day]])
                self.assertEqual(await self.later(3600), [], "once is enough")
                self.today = None
                self.assertEqual(await self.later(discord_status.WARM_LOOK_SEC), [READY])

    def test_he_is_there_all_the_same(self):
        self.assertEqual(len({words for _, words in ON_ITS_DAY.values()}), 3)
        for status, words in ON_ITS_DAY.values():
            self.assertIs(status, READY[0])
            self.assertTrue(words.startswith("At your service"))

    def test_only_in_place_of_being_at_their_service(self):
        self.today = almanac.FULL_MOON
        with self.line.attending():
            self.assertEqual(self.line.says(), BUSY)
        self.warming = True
        self.assertEqual(self.line.says(), WAKING)
        self.line._unwell = True
        self.assertEqual(self.line.says(), UNWELL)

    def test_which_day_it_is(self):
        """The one he uses goes by the almanac, and by no time zone."""
        with patch.object(discord_status.almanac, "occasion", return_value=almanac.EQUINOX) as asked:
            self.assertEqual(discord_status.StatusLine().says(), ON_ITS_DAY[almanac.EQUINOX])
        [(now,)] = [call.args for call in asked.call_args_list]
        self.assertEqual(now.utcoffset().total_seconds(), 0)


class TestHowOften(StatusCase):
    async def test_not_at_every_question(self):
        """Discord lets a connection make five changes in twenty seconds."""
        await self.later(60)
        for _ in range(20):
            with self.line.attending():
                await self.line._see_to_it()
            await self.line._see_to_it()
            self.now += 1
        self.assertLessEqual(len(self.told()), 3)
        await self.later(GAP_SEC)
        self.assertEqual(self.line._shown, READY, "and it is right in the end")

    async def test_he_does_nothing_meanwhile(self):
        """How long he sleeps, that is, unless something happens."""
        await self.later(0)
        self.assertEqual(await self.line._see_to_it(), discord_status.WARM_LOOK_SEC)
        with self.line.attending():
            self.assertEqual(await self.line._see_to_it(), discord_status.WARM_LOOK_SEC)
        self.assertEqual(self.models.ps.await_count, 1, "and Ollama is asked no more often for that")

    async def test_discord_isnt_told_while_it_is_away(self):
        self.client.change_presence.side_effect = [ConnectionResetError("closing transport"), AttributeError("ws"), None]
        self.assertEqual(await self.later(GAP_SEC * 2), [READY] * 3)
        self.assertEqual(await self.later(600), [])

    async def test_a_new_connection_has_none(self):
        await self.later(60)
        self.line.again()
        self.assertEqual(await self.later(0), [READY])


class TestWhetherOllamaIsThere(StatusCase):
    async def test_it_goes_and_comes_back(self):
        await self.later(0)
        for gone in (ConnectionError("refused"), ollama._types.RequestError("?"), TimeoutError()):
            with self.subTest(type(gone).__name__):
                self.models.ps.side_effect = gone
                with self.assertLogs("discord_status", "INFO") as logs:
                    self.assertEqual(await self.later(LOOK_WELL_SEC), [UNWELL])
                    self.assertEqual(await self.later(LOOK_UNWELL_SEC * 3), [])
                    self.models.ps.side_effect = None
                    self.assertEqual(await self.later(LOOK_UNWELL_SEC), [READY])
                self.assertEqual([r.levelname for r in logs.records], ["WARNING", "INFO"], "once each")

    async def test_an_error_of_its_own_is_an_answer(self):
        self.models.ps.side_effect = ollama.ResponseError("not found", 404)
        self.assertEqual(await self.later(LOOK_WELL_SEC), [READY])

    async def test_but_not_one_of_what_stands_in_front_of_it(self):
        for code in (500, 502, 503, 530):
            with self.subTest(code), self.assertLogs("discord_status", "WARNING"):
                self.line._unwell, self.line._shown = False, None
                self.models.ps.side_effect = ollama.ResponseError("Bad Gateway", code)
                self.assertEqual((await self.later(LOOK_WELL_SEC))[-1], UNWELL)

    async def test_how_often_he_looks(self):
        await self.later(LOOK_WELL_SEC * 3 - 1)
        self.assertEqual(self.models.ps.await_count, 3)
        self.models.ps.side_effect = ConnectionError
        with self.assertLogs("discord_status", "WARNING"):
            await self.later(1)
        before = self.models.ps.await_count
        await self.later(LOOK_UNWELL_SEC * 4 - 1)
        self.assertEqual(self.models.ps.await_count - before, 3)

    async def test_at_once_when_an_answer_failed(self):
        await self.later(20)
        self.models.ps.side_effect = ConnectionError
        self.line.doubt()
        with self.assertLogs("discord_status", "WARNING"):
            self.assertEqual(await self.later(0), [UNWELL])

    async def test_which_ollama(self):
        self.line._models = None
        with patch.object(discord_status.fritz_utils, "OLLAMA_HOST", "http://box.test:1"), \
                patch.object(discord_status.ollama, "AsyncClient", MagicMock(return_value=self.models)) as made:
            await self.later(LOOK_WELL_SEC)
        made.assert_called_once_with(host="http://box.test:1", timeout=discord_status.LOOK_TIMEOUT_SEC)


class TestWhoHeAttendsTo(StatusCase):
    @patch.object(fritz_utils, "DOCUMENTS_SHARED", True)
    async def test_the_commands_he_takes_his_time_over(self):
        cog, seen = _make_cog(), []

        def slowly(gives):
            return lambda *_, **__: seen.append(self.line.says()) or gives
        with patch.object(discord_status, "LINE", self.line), _voice(), \
                patch("bot_commands.ask_stuff", slowly({"text": "Good evening, sir."})), \
                patch("bot_commands.voice_message.ogg_opus", return_value=None), \
                patch("bot_commands.document_engine.look_up", slowly(Found("found"))), \
                patch("bot_commands.image_guard.lacking", return_value=None), patch("bot_commands._render_image", slowly(__file__)):
            for command, asked in ((cog.voice_slash, {"message": "say this"}), (cog.lore_slash, {"query": "what"}),
                                   (cog.gen_slash, {"prompt": "a cat"})):
                interaction = _fake_interaction("someone")
                interaction.guild = None
                await command.callback(cog, interaction, **asked)
                self.assertEqual(self.line.says(), READY)
        self.assertEqual(seen, [BUSY] * 3)

    async def test_a_voice_that_fails_has_him_look(self):
        interaction = _fake_interaction("someone")
        interaction.guild, cog = None, _make_cog()
        with patch.object(discord_status.LINE, "doubt") as doubt, _voice(), self.assertLogs("bot_adapters", "ERROR"), \
                patch("bot_commands.ask_stuff", side_effect=ConnectionError("no model")):
            await cog.voice_slash.callback(cog, interaction, message="say this")
        doubt.assert_called_once_with()


class TestItIsKept(StatusCase):
    async def shows(self, line):
        """Told by now, and asleep: whatever comes next has to wake him."""
        async with asyncio.timeout(5):
            while self.line._shown != line:
                await asyncio.sleep(0.005)
        await asyncio.sleep(0.03)
        self.now += GAP_SEC

    async def test_from_then_on(self):
        self.line._client = None
        self.line.keep(self.client, lambda: self.warming)
        self.addCleanup(lambda: self.line._task.cancel())
        await self.shows(READY)
        with self.line.attending():
            await self.shows(BUSY)
        await self.shows(READY)
        self.models.ps.side_effect = ConnectionError
        with self.assertLogs("discord_status", "WARNING"):
            self.line.doubt()
            await self.shows(UNWELL)
        self.assertEqual(self.told(), [READY, BUSY, READY, UNWELL])
        self.line.again()
        await self.shows(UNWELL)
        self.assertEqual(self.told(), [UNWELL])

    async def test_once_however_often_he_connects(self):
        self.line.keep(self.client, lambda: False)
        self.addCleanup(lambda: self.line._task.cancel())
        await self.shows(READY)
        first, newer = self.line._task, MagicMock(change_presence=AsyncMock())
        self.line.keep(newer, lambda: False)
        self.assertIs(self.line._task, first)
        await self.shows(READY)
        newer.change_presence.assert_awaited_once()     # the same, on a connection that has none
        self.line.keep(newer, lambda: True)
        await self.shows(WAKING)
        self.assertEqual(self.told(), [READY], "the first connection's")


if __name__ == "__main__":
    unittest.main()
