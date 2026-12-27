"""His banner on Discord (plan 28, F23): him, holding up the moon as it is that
night.

It is the profile of his owner's own bot, so nothing goes up until they ask for
it, at the desk (Settings › Discord, companion_api). From then on he puts up
another whenever the moon has moved on an eighth of its way, about every four
days, on this run and the next, until they ask for it down again.

What was there before is kept in fritz.db, and goes back up then. One that
somebody has put there since is theirs, and he leaves it be: before each change
he looks whether what is there is his own still.

It imports nothing of discord.py: the desk's side has it on a brain that isn't
on Discord too.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import almanac
import fritz_utils

logger = logging.getLogger(__name__)

PICTURES = Path(__file__).resolve().parent / "discord_art" / "banners"
# What each shows, from the new moon on (art/banner.py draws them).
MOONS = ("the new moon", "a waxing crescent", "the first quarter", "a waxing gibbous moon", "the full moon",
         "a waning gibbous moon", "the last quarter", "a waning crescent")

LOOKS_EVERY_S = 60 * 60
# Discord lets a profile be changed only so often, and says neither how often
# nor for how long it then won't.
WAITS_S = 24 * 60 * 60
# The most of a banner that is sure to be taken when it is put back.
TAKES_BYTES = 8_000_000
# How long the desk waits for it. What it asked for goes on without it.
ANSWERS_IN_S = 40.0

DOWN = "Tonight it would show {moon}. Once it is up, I change it as the moon does, about every four days."
UP = "It is up, with {moon}. I change it as the moon does, about every four days."
OTHER = ("Another banner has been put up in place of mine, so I leave that one be. "
         "If you put mine up again, I keep a copy of it first.")
GONE = "Mine has been taken down on Discord since, so I leave it so."
PUT_UP = "There: it is up, with {moon}. I change it as the moon does, about every four days."
PUT_BACK = "Mine is down, and the one that was there before it is up again."
TAKEN_DOWN = "Mine is down. I had kept none from before it."
NONE_UP = "Mine isn't up, so there is nothing to take down."
NOT_COPIED = "I couldn't get a copy of the banner that is there now, so I left it alone. Try again shortly."
REFUSED = "Discord wouldn't have it ({why}). It lets a profile be changed only so often, so try again tomorrow."
NOT_REACHED = "I couldn't reach Discord just now. Try again shortly."
NO_WORD = "Discord hasn't answered yet, and I go on waiting for it. Look at my profile in a minute."
NOT_ON_DISCORD = "I am not on Discord just now, so I have no profile to put it on."


@dataclass(frozen=True)
class Said:
    """An answer to the desk: his words, whether one of his is up (None where
    he can't tell), and which picture to show."""
    text: str
    up: bool | None
    eighth: int

    @property
    def picture(self) -> bytes:
        return _picture(self.eighth)


@dataclass(frozen=True)
class _Kept:
    before: bytes | None        # what was there when his first went up
    called: str | None          # Discord's name for his that is up; None while that is unsettled (see Banner)
    eighth: int | None


def tonight(now: datetime | None = None) -> int:
    """The eighth of its way that the moon is nearest to, from 0, the new moon."""
    return round(almanac.moon(now or datetime.now(timezone.utc)) * len(MOONS)) % len(MOONS)


def _picture(eighth: int) -> bytes:
    return (PICTURES / f"{eighth}.png").read_bytes()


@contextlib.contextmanager
def _banners():
    """Where it is kept. Not for the event loop: it waits for whatever else
    writes to fritz.db."""
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS banners (bot INTEGER PRIMARY KEY, before BLOB, called TEXT, eighth INTEGER)")
        yield conn


def _kept(bot: int) -> _Kept | None:
    with _banners() as conn:
        row = conn.execute("SELECT before, called, eighth FROM banners WHERE bot = ?", (bot,)).fetchone()
    return row and _Kept(*row)


def _keep(bot: int, kept: _Kept | None) -> None:
    with _banners() as conn:
        if kept is None:
            conn.execute("DELETE FROM banners WHERE bot = ?", (bot,))
        else:
            conn.execute("INSERT OR REPLACE INTO banners VALUES (?, ?, ?, ?)", (bot, kept.before, kept.called, kept.eighth))


def _which(picture: bytes) -> int | None:
    """Which of the eight it is, as Discord hands it out again, or None for a
    banner of somebody else's. Even squeezed they come nowhere near 40 off, and
    the two most alike are 127 apart."""
    from PIL import Image

    def small(one: bytes) -> bytes:
        with Image.open(io.BytesIO(one)) as opened:
            return opened.convert("RGB").resize((68, 24), Image.Resampling.BOX).tobytes()

    seen = small(picture)
    return next((n for n in range(len(MOONS)) if max(abs(a - b) for a, b in zip(seen, small(_picture(n)))) <= 40), None)


class _Refused(Exception):
    """Discord's own no to a change, and what it said."""

    def __init__(self, e) -> None:
        said = " ".join(e.text.split()).rpartition("In banner: ")[2].rstrip(".")
        # A page of HTML comes from what stands before Discord.
        super().__init__(said if said and "<" not in said and len(said) <= 200 else str(e.status))


class Banner:
    """His, on the account he is logged in with. On Discord's loop, one thing
    at a time.

    No failure says what is up now, not even Discord's no: discord.py asks again
    by itself after a 502, so the first try may have been taken and the second
    refused. So each change is written down as unsettled (`called` None) before
    it is made, and what is there is looked at before anything is let go of."""

    def __init__(self, client) -> None:
        self._client, self.loop = client, asyncio.get_running_loop()
        self._one_at_a_time = asyncio.Lock()
        self._keeping: asyncio.Task | None = None

    @property
    def _bot(self) -> int:
        return self._client.user.id

    def keep(self) -> None:
        """Change it as the moon does, if he was asked to. Waited for by
        nothing; it ends at once if he wasn't."""
        if self._keeping is None or self._keeping.done():
            self._keeping = self.loop.create_task(self._keep_up(), name="His banner")

    async def _keep_up(self) -> None:
        while True:
            rest = LOOKS_EVERY_S
            try:
                async with self._one_at_a_time:
                    kept = await asyncio.to_thread(_kept, self._bot)
                    if kept is not None and kept.eighth != tonight():
                        kept = (await self._look())[0]
                        if kept is not None:
                            await self._put_up(kept)
                    if kept is None:
                        return
            except Exception as e:
                rest = WAITS_S if isinstance(e, _Refused) else LOOKS_EVERY_S
                logger.warning("His banner on Discord couldn't be changed (%s): he tries again in %d hours.", _why(e), rest // 3600)
            await asyncio.sleep(rest)

    async def _look(self):
        """What is kept of his that is up, what is there, and what he says if he
        finds that somebody has put another in its place: he lets go of his."""
        there = (await self._client.fetch_user(self._bot)).banner
        kept = await asyncio.to_thread(_kept, self._bot)
        if kept is None or (there is not None and there.key == kept.called):
            return kept, there, None
        if there is not None:
            eighth = await asyncio.to_thread(_which, await there.with_format("png").with_size(512).read())
            if eighth is not None:
                kept = replace(kept, called=there.key, eighth=eighth)
                await asyncio.to_thread(_keep, self._bot, kept)
                return kept, there, None
        await asyncio.to_thread(_keep, self._bot, None)
        logger.info("The banner on his Discord profile isn't his (any more): he leaves it be.")
        # An unsettled one was his own doing: it never went up, or it came down.
        return None, there, None if kept.called is None else GONE if there is None else OTHER

    async def _change(self, kept: _Kept, banner: bytes | None):
        """Discord's name for what is there after it."""
        await asyncio.to_thread(_keep, self._bot, replace(kept, called=None))
        try:
            now = (await self._client.user.edit(banner=banner)).banner
        except Exception as e:
            if 400 <= getattr(e, "status", 0) < 500:
                raise _Refused(e) from e
            raise
        return now and now.key

    async def _put_up(self, kept: _Kept) -> None:
        """Tonight's, unless that is up."""
        eighth = tonight()
        if kept.eighth == eighth:
            return
        called = await self._change(kept, await asyncio.to_thread(_picture, eighth))
        await asyncio.to_thread(_keep, self._bot, _Kept(kept.before, called, eighth))
        logger.info("His banner on Discord shows %s.", MOONS[eighth])

    async def _asked(self, action: str) -> str:
        """Do it, and what he says of it."""
        kept, there, since = await self._look()
        if action == "put_up":
            if kept is None:
                try:
                    kept = _Kept(await _copy(there) if there is not None else None, None, None)
                except Exception as e:
                    logger.warning("The banner on his Discord profile couldn't be copied: %s", _why(e))
                    return NOT_COPIED
            await self._put_up(kept)
            return PUT_UP
        if kept is None:
            return since or (NONE_UP if action == "take_down" else DOWN)
        if action == "take_down":
            await self._change(kept, kept.before)
            await asyncio.to_thread(_keep, self._bot, None)
            logger.info("His banner on Discord is down again.")
            return TAKEN_DOWN if kept.before is None else PUT_BACK
        return UP

    async def answer(self, action: str) -> Said:
        async with self._one_at_a_time:
            known = True
            try:
                text = await self._asked(action)
            except Exception as e:
                logger.warning("His banner on Discord couldn't be seen to: %s", _why(e))
                text, known = REFUSED.replace("{why}", str(e)) if isinstance(e, _Refused) else NOT_REACHED, False
            kept = await asyncio.to_thread(_kept, self._bot)
        if kept is not None:
            self.keep()
        eighth = tonight() if kept is None or kept.eighth is None else kept.eighth
        return Said(text.replace("{moon}", MOONS[eighth]), kept is not None if known else None, eighth)


async def _copy(there) -> bytes | None:
    """All of a banner, as large as Discord has it and takes it back; None for
    one of his own, which is up without his knowing where fritz.db is a new one."""
    for size in (4096, 2048, 1024):
        picture = await there.with_size(size).read()
        if len(picture) <= TAKES_BYTES:
            break
    return None if await asyncio.to_thread(_which, picture) is not None else picture


def _why(e: Exception) -> str:
    return str(e) if isinstance(e, _Refused) else f"{type(e).__name__} {getattr(e, 'status', '')}".strip()


_his: Banner | None = None


def keep(client) -> None:
    """He has logged in (main_discord). Again at each login."""
    global _his
    if _his is None:
        _his = Banner(client)
    _his.keep()


def asked(action: str) -> Said:
    """`action`, a BannerAction (companion_protocol), for the desk. Not for a
    loop's own thread: it waits for him."""
    his = _his
    if his is None or not his.loop.is_running():
        return Said(NOT_ON_DISCORD, None, tonight())
    try:
        return asyncio.run_coroutine_threadsafe(his.answer(action), his.loop).result(ANSWERS_IN_S)
    except TimeoutError:
        # It isn't cancelled: Discord may have it by then.
        logger.warning("Discord hasn't answered about his banner in %g s", ANSWERS_IN_S)
        return Said(NO_WORD, None, tonight())
