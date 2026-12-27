"""His banner on Discord (plan 28, F23): up when his owner says so and not
before, changed as the moon is, and never in place of one that is theirs."""
import asyncio
import contextlib
import hashlib
import io
import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import discord
from PIL import Image

import discord_banner
import fritz_utils
from discord_banner import (DOWN, GONE, MOONS, NONE_UP, NOT_COPIED, NOT_ON_DISCORD, NOT_REACHED, NO_WORD, OTHER, PUT_BACK, PUT_UP,
                            TAKEN_DOWN, UP, WAITS_S)

BOT = 1300000000000000001
REPO = Path(__file__).resolve().parent.parent
FULL = datetime(2026, 12, 24, 1, 28, tzinfo=timezone.utc)
AN_EIGHTH = timedelta(days=29.53 / 8)


def _painted(colour, size=(680, 240)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, "PNG")
    return out.getvalue()


THEIRS, ANOTHER = _painted("teal"), _painted("orange")


def _no(status=400, says="You are changing it too fast. Try again later."):
    return discord.HTTPException(MagicMock(status=status, reason="no"), {"code": 50035, "message": says})


class There:
    """A banner that is up, as discord.Asset has one."""

    def __init__(self, profile, picture):
        self.profile, self.picture, self.key, self.size = profile, picture, hashlib.md5(picture).hexdigest(), 512

    def with_size(self, size):
        one = There(self.profile, self.picture)
        one.size = size
        return one

    def with_format(self, kind):
        assert kind == "png"
        return self

    async def read(self):
        if self.profile.unread:
            raise discord.HTTPException(MagicMock(status=503, reason="away"), "")
        if self.size == 4096:
            return self.picture
        # Smaller, and squeezed on the way.
        out = io.BytesIO()
        with Image.open(io.BytesIO(self.picture)) as whole:
            whole.convert("RGB").resize((512, 181)).save(out, "JPEG", quality=80)
        return out.getvalue()


class Profile:
    """His account on Discord, and the client that is logged in with it."""

    def __init__(self, picture=None):
        self.id, self.picture, self.put = BOT, picture, []
        self.looked, self.under_way, self.most_at_once = 0, 0, 0
        self.fails, self.anyway, self.unread, self.nameless, self.gate = None, False, False, False, None
        self.user = self

    @property
    def banner(self):
        return None if self.picture is None or self.nameless else There(self, self.picture)

    async def fetch_user(self, number):
        assert number == BOT
        self.looked += 1
        found = MagicMock()
        found.banner = There(self, self.picture) if self.picture is not None else None
        return found

    async def edit(self, *, banner):
        self.under_way += 1
        self.most_at_once = max(self.most_at_once, self.under_way)
        if self.gate is not None:
            await self.gate.wait()
        self.under_way -= 1
        if self.fails is None or self.anyway:
            self.picture = banner
        if self.fails is not None:
            raise self.fails
        self.put.append(banner)
        return self


class BannerCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.db = str(Path(folder.name) / "fritz.db")
        for name, value in ((fritz_utils, "SCHEDULE_DB"), (discord_banner, "_his")):
            there = patch.object(name, value, self.db if value == "SCHEDULE_DB" else None)
            there.start()
            self.addCleanup(there.stop)
        self.night(FULL)

    def night(self, now):
        fixed = patch.object(discord_banner, "datetime", MagicMock(now=lambda zone: now.astimezone(zone)))
        fixed.start()
        self.addCleanup(fixed.stop)

    def profile(self, picture=None):
        """Him, logged in there."""
        profile = Profile(picture)
        discord_banner.keep(profile)
        return profile

    async def ask(self, action):
        said = await asyncio.to_thread(discord_banner.asked, action)
        return said.text, said.up

    def seen(self, *pictures):
        """Which each is, by name: two pictures' bytes take minutes to be told
        apart in a failure's words."""
        known = {(discord_banner.PICTURES / f"{n}.png").read_bytes(): n for n in range(8)} | {THEIRS: "theirs", ANOTHER: "another", None: None}
        return [known.get(one, "?") for one in pictures]

    def words(self, text, n=4):
        return text.replace("{moon}", MOONS[n])

    async def settled(self, tries=2000):
        """Until his own task has done what it was woken for."""
        for _ in range(tries):
            await asyncio.sleep(0.005)
            if self.slept or discord_banner._his._keeping.done():
                return
        self.fail("it never came to rest")

    def rests(self):
        """How long he rests between two looks, each ended at once by next()."""
        self.slept, self.wake = [], asyncio.Event()
        real = asyncio.sleep

        async def sleep(seconds):
            if seconds < 60:
                return await real(seconds)
            self.slept.append(seconds)
            await self.wake.wait()
            self.wake.clear()
        there = patch.object(discord_banner.asyncio, "sleep", sleep)
        there.start()
        self.addCleanup(there.stop)

    async def next(self):
        self.slept.clear()
        self.wake.set()
        await self.settled()


class TestAsked(BannerCase):
    async def test_nothing_goes_up_unasked(self):
        self.rests()
        profile = self.profile(THEIRS)
        await self.settled()
        self.assertTrue(discord_banner._his._keeping.done())
        self.assertEqual(profile.looked, 0, "nor is Discord asked anything")
        self.assertEqual(await self.ask("status"), (self.words(DOWN), False))
        self.assertEqual(await self.ask("take_down"), (NONE_UP, False))
        self.assertEqual((profile.put, self.seen(profile.picture)), ([], ["theirs"]))

    async def test_up_and_theirs_back_again(self):
        self.rests()
        profile = self.profile(THEIRS)
        self.assertEqual(await self.ask("put_up"), (self.words(PUT_UP), True))
        self.assertEqual(self.seen(*profile.put), [4])
        self.assertEqual(await self.ask("status"), (self.words(UP), True))
        self.assertEqual(await self.ask("put_up"), (self.words(PUT_UP), True))
        self.assertEqual(len(profile.put), 1, "it was up")
        self.assertEqual(await self.ask("take_down"), (PUT_BACK, False))
        self.assertEqual(self.seen(profile.picture), ["theirs"])
        self.assertEqual(await self.ask("status"), (self.words(DOWN), False))

    async def test_there_was_none_before(self):
        self.rests()
        profile = self.profile()
        await self.ask("put_up")
        self.assertEqual(await self.ask("take_down"), (TAKEN_DOWN, False))
        self.assertIsNone(profile.picture)

    async def test_which_picture_it_shows(self):
        self.rests()
        profile = self.profile()
        said = await asyncio.to_thread(discord_banner.asked, "put_up")
        self.assertEqual(self.seen(said.picture), [4])
        await self.settled()                # else he may change it at once
        self.night(FULL + AN_EIGHTH)
        said = await asyncio.to_thread(discord_banner.asked, "status")
        self.assertEqual((said.text, self.seen(said.picture, profile.picture)), (self.words(UP), [4, 4]), "the one that is up, until it is changed")
        said = await asyncio.to_thread(discord_banner.asked, "take_down")
        self.assertEqual(self.seen(said.picture), [5], "tonight's")

    async def test_one_put_up_since_is_theirs(self):
        for since, says in ((ANOTHER, OTHER), (None, GONE)):
            for action in ("status", "take_down"):
                with self.subTest(says=says, action=action):
                    discord_banner._his = None
                    self.rests()
                    profile = self.profile(THEIRS)
                    await self.ask("put_up")
                    profile.picture = since
                    self.assertEqual(await self.ask(action), (says, False))
                    self.assertEqual(self.seen(profile.picture), self.seen(since))
                    self.assertEqual(await self.ask("status"), (self.words(DOWN), False), "said once")

    async def test_asked_again_he_keeps_the_newer_one(self):
        self.rests()
        profile = self.profile(THEIRS)
        await self.ask("put_up")
        profile.picture = ANOTHER
        self.assertEqual(await self.ask("put_up"), (self.words(PUT_UP), True))
        await self.ask("take_down")
        self.assertEqual(self.seen(profile.picture), ["another"])

    async def test_one_he_cant_copy_stays(self):
        self.rests()
        profile = self.profile(THEIRS)
        profile.unread = True
        with self.assertLogs(discord_banner.logger, "WARNING"):
            self.assertEqual(await self.ask("put_up"), (NOT_COPIED, False))
        self.assertEqual((profile.put, self.seen(profile.picture)), ([], ["theirs"]))


class TestDiscordSaysNo(BannerCase):
    """Or nothing at all. What is up then is looked at, not guessed."""

    async def fails(self, action, profile, fault, arrived=False):
        profile.fails, profile.anyway = fault, arrived
        with self.assertLogs(discord_banner.logger, "WARNING"):
            said = await self.ask(action)
        profile.fails, profile.anyway = None, False
        return said

    async def test_to_the_first(self):
        self.rests()
        profile = self.profile(THEIRS)
        text, up = await self.fails("put_up", profile, _no(says="Invalid Form Body\nIn banner: You are changing\n  it too fast."))
        self.assertIn("(You are changing it too fast)", text)
        self.assertIsNone(up)
        self.assertEqual(await self.ask("status"), (self.words(DOWN), False))
        await self.settled()
        self.assertEqual((profile.put, self.seen(profile.picture)), ([], ["theirs"]))

    async def test_to_taking_it_down(self):
        self.rests()
        profile = self.profile(THEIRS)
        await self.ask("put_up")
        self.assertIsNone((await self.fails("take_down", profile, _no()))[1])
        self.assertEqual(await self.ask("status"), (self.words(UP), True))
        self.assertEqual(await self.ask("take_down"), (PUT_BACK, False))
        self.assertEqual(self.seen(profile.picture), ["theirs"])

    async def test_it_may_have_been_taken_all_the_same(self):
        """The line went, or the try after a 502 was the one refused: either way
        theirs isn't lost, and his goes on as the moon does."""
        for fault in (OSError("the line went"), _no(503), _no()):
            for arrived in (True, False):
                with self.subTest(fault=fault, arrived=arrived):
                    discord_banner._his = None
                    self.night(FULL)
                    self.rests()
                    profile = self.profile(THEIRS)
                    text, up = await self.fails("put_up", profile, fault, arrived)
                    self.assertEqual((text == NOT_REACHED, up), (getattr(fault, "status", 0) != 400, None))
                    self.assertEqual(await self.ask("status"), (self.words(UP), True) if arrived else (self.words(DOWN), False))
                    await self.settled()
                    self.night(FULL + AN_EIGHTH)
                    if arrived:
                        await self.next()
                    self.assertEqual(self.seen(profile.picture), [5] if arrived else ["theirs"])
                    await self.ask("put_up")
                    self.assertEqual(await self.ask("take_down"), (PUT_BACK, False))
                    self.assertEqual(self.seen(profile.picture), ["theirs"])

    async def test_nor_is_it_known_whether_it_is_down(self):
        """Nobody else is said to have changed what he did himself."""
        for before in (THEIRS, None):
            for arrived in (True, False):
                with self.subTest(before=before and "theirs", arrived=arrived):
                    discord_banner._his = None
                    self.rests()
                    profile = self.profile(before)
                    await self.ask("put_up")
                    self.assertEqual(await self.fails("take_down", profile, _no(503), arrived), (NOT_REACHED, None))
                    self.assertEqual(await self.ask("take_down"),
                                     (NONE_UP, False) if arrived else (PUT_BACK if before else TAKEN_DOWN, False))
                    self.assertEqual(self.seen(profile.picture), self.seen(before))

    async def test_he_cant_even_look(self):
        """What stands before Discord answers with a page of its own, and
        nothing was being changed."""
        self.rests()
        profile = self.profile(THEIRS)
        page = discord.HTTPException(MagicMock(status=429, reason="no"), "<!doctype html><title>Slow down</title>")
        with patch.object(profile, "fetch_user", side_effect=page), self.assertLogs(discord_banner.logger, "WARNING"):
            self.assertEqual(await self.ask("status"), (NOT_REACHED, None))
        self.assertIn("(429)", (await self.fails("put_up", profile, page))[0])

    async def test_his_own_without_his_knowing(self):
        """fritz.db is a new one: his is no copy of what was there before."""
        self.rests()
        profile = self.profile((discord_banner.PICTURES / "2.png").read_bytes())
        self.assertEqual(await self.ask("put_up"), (self.words(PUT_UP), True))
        self.assertEqual(self.seen(profile.picture), [4])
        self.assertEqual(await self.ask("take_down"), (TAKEN_DOWN, False))
        self.assertIsNone(profile.picture)

    async def test_one_too_large_to_be_taken_back(self):
        """Discord hands a photograph out as a PNG, larger than it came."""
        self.rests()
        profile = self.profile(THEIRS)
        with patch.object(discord_banner, "TAKES_BYTES", len(THEIRS) - 1):
            await self.ask("put_up")
        await self.ask("take_down")
        with Image.open(io.BytesIO(profile.picture)) as back:
            self.assertEqual(back.size, (512, 181), "a smaller one, then")

    async def test_a_profile_that_gives_no_name(self):
        """Discord's answer needn't say what it calls it: that is no reason to
        put it up again."""
        self.rests()
        profile = self.profile(THEIRS)
        profile.nameless = True
        await self.ask("put_up")
        await self.settled()
        await self.next()
        self.assertEqual(len(profile.put), 1)
        self.assertEqual(await self.ask("status"), (self.words(UP), True))
        profile.picture = ANOTHER
        self.assertEqual(await self.ask("status"), (OTHER, False), "he knew it by then")


class TestAsTheMoonDoes(BannerCase):
    async def up(self, picture=THEIRS):
        self.rests()
        profile = self.profile(picture)
        await self.ask("put_up")
        await self.settled()
        return profile

    async def test_each_eighth_once(self):
        profile = await self.up()
        for n in range(1, 10):
            self.night(FULL + n * AN_EIGHTH)
            await self.next()
            await self.next()
            self.assertEqual(self.seen(*profile.put[1:]), [(4 + k) % 8 for k in range(1, n + 1)])
        await self.ask("take_down")
        self.assertEqual(self.seen(profile.picture), ["theirs"])
        await self.next()
        self.assertTrue(discord_banner._his._keeping.done())

    async def test_on_his_next_run(self):
        profile = await self.up()
        self.night(FULL + AN_EIGHTH)
        discord_banner._his = None
        discord_banner.keep(profile)
        self.slept.clear()
        await self.settled()
        self.assertEqual(self.seen(*profile.put[1:]), [5])

    async def test_one_thing_at_a_time(self):
        """Taken down as he was changing it: it is down after that, and stays so."""
        profile = await self.up()
        self.night(FULL + AN_EIGHTH)
        profile.gate = asyncio.Event()
        self.wake.set()
        while not profile.under_way:
            await asyncio.sleep(0.005)
        down = asyncio.create_task(self.ask("take_down"))
        await asyncio.sleep(0.2)
        profile.gate.set()
        self.assertEqual(await down, (PUT_BACK, False))
        self.assertEqual(profile.most_at_once, 1)
        self.slept.clear()
        await self.next()
        self.assertEqual(self.seen(profile.picture), ["theirs"])

    async def test_another_login_is_no_second_one(self):
        profile = await self.up()
        his = discord_banner._his._keeping
        discord_banner.keep(profile)
        self.assertIs(discord_banner._his._keeping, his)

    async def test_theirs_is_left_be(self):
        profile = await self.up()
        profile.picture = ANOTHER
        self.night(FULL + AN_EIGHTH)
        await self.next()
        self.assertEqual((self.seen(profile.picture), len(profile.put)), (["another"], 1))
        self.assertTrue(discord_banner._his._keeping.done())

    async def test_a_no_to_what_was_taken(self):
        """The first try was, before the one that was refused: it isn't put up
        twice, nor theirs forgotten."""
        profile = await self.up()
        self.night(FULL + AN_EIGHTH)
        profile.fails, profile.anyway = _no(), True
        with self.assertLogs(discord_banner.logger, "WARNING"):
            await self.next()
        profile.fails = None
        await self.next()
        self.assertEqual((self.seen(profile.picture), len(profile.put)), ([5], 1))
        self.assertEqual(await self.ask("status"), (self.words(UP, 5), True))
        await self.ask("take_down")
        self.assertEqual(self.seen(profile.picture), ["theirs"])

    async def test_a_no_is_taken_for_a_day(self):
        profile = await self.up()
        self.night(FULL + AN_EIGHTH)
        profile.fails = _no()
        with self.assertLogs(discord_banner.logger, "WARNING"):
            await self.next()
        self.assertEqual(self.slept, [WAITS_S])
        profile.fails = None
        await self.next()
        self.assertEqual(self.seen(profile.picture), [5])
        self.assertLess(self.slept[0], WAITS_S)

    async def test_a_line_that_is_down_is_not(self):
        profile = await self.up()
        self.night(FULL + AN_EIGHTH)
        profile.fails = OSError("no network")
        with self.assertLogs(discord_banner.logger, "WARNING"):
            await self.next()
        self.assertLess(self.slept[0], WAITS_S)
        profile.fails = None
        await self.next()
        self.assertEqual(self.seen(profile.picture), [5])
        await self.ask("take_down")
        self.assertEqual(self.seen(profile.picture), ["theirs"])


class TestTheDesksSide(BannerCase):
    async def test_he_isnt_on_discord(self):
        said = await asyncio.to_thread(discord_banner.asked, "status")
        self.assertEqual((said.text, said.up, self.seen(said.picture)), (NOT_ON_DISCORD, None, [4]))

    async def test_discord_takes_its_time(self):
        """The desk hears so, and what it asked for goes on."""
        self.rests()
        profile = self.profile(THEIRS)
        profile.gate = asyncio.Event()
        with patch.object(discord_banner, "ANSWERS_IN_S", 0.05), self.assertLogs(discord_banner.logger, "WARNING"):
            self.assertEqual(await asyncio.wait_for(self.ask("put_up"), 3), (NO_WORD, None))
        profile.gate.set()
        self.assertEqual(await self.ask("status"), (self.words(UP), True))
        self.assertEqual(self.seen(*profile.put), [4])

    def test_without_discords_library(self):
        """A brain that isn't on Discord has it for the desk all the same."""
        self.assertNotIn("import discord\n", (REPO / "discord_banner.py").read_text(encoding="utf-8"))


class TestThePictures(unittest.TestCase):
    def test_one_to_each_eighth(self):
        self.assertEqual({int(one.stem) for one in discord_banner.PICTURES.iterdir()}, set(range(len(MOONS))))

    def test_which_night_has_which(self):
        for n in range(-4, 5):
            for hours in (-20, 0, 20):          # it runs faster and slower by turns
                with self.subTest(n=n, hours=hours):
                    self.assertEqual(discord_banner.tonight(FULL + n * AN_EIGHTH + timedelta(hours=hours)), (4 + n) % 8)

    def test_his_own_look(self):
        for n in range(len(MOONS)):
            his = (discord_banner.PICTURES / f"{n}.png").read_bytes()
            self.assertEqual(discord_banner._which(his), n)
            for how in (Image.Resampling.NEAREST, Image.Resampling.LANCZOS):
                out = io.BytesIO()
                with Image.open(io.BytesIO(his)) as whole:
                    whole.convert("RGB").resize((512, 181), how).save(out, "WEBP", quality=60)
                self.assertEqual(discord_banner._which(out.getvalue()), n, "as Discord may squeeze it")
        self.assertIsNone(discord_banner._which(THEIRS))
        self.assertIsNone(discord_banner._which(_painted("#140c2c")))


if __name__ == "__main__":
    unittest.main()
