"""His status on Discord: whether he can answer, and how soon (plan 23, R14).

Everybody in every server he is in sees the same one, so it never says who is
asking, or what. What he does at the desk or in the web chat isn't Discord's
to know, and doesn't show.

On a few days of the year he has other words for being at their service (plan
28, F25), and those are the same days everywhere (almanac). By his owner's
sunset or their clock, it would tell every server roughly where they live.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import datetime, timezone

import discord
import ollama

import almanac
import fritz_utils

logger = logging.getLogger(__name__)

READY = (discord.Status.online, "At your service.")
# In its place, on one of the almanac's days. A solstice says nothing of
# summer or winter, which is the other one for half the world.
ON_ITS_DAY = {
    almanac.FULL_MOON: (discord.Status.online, "At your service, by the light of a full moon."),
    almanac.SOLSTICE: (discord.Status.online, "At your service, while the sun stands still."),
    almanac.EQUINOX: (discord.Status.online, "At your service, with day and night in equal measure."),
}
BUSY = (discord.Status.dnd, "Attending to a request.")
WAKING = (discord.Status.idle, "Waking up. First replies will be slow.")
UNWELL = (discord.Status.idle, "Indisposed. I cannot answer just now.")

# Between two changes of it: Discord lets a connection make five in twenty
# seconds, whatever they say.
GAP_SEC = 15.0
# How often he asks whether Ollama is there, while it is and while it isn't,
# and how long it has to answer.
LOOK_WELL_SEC = 60.0
LOOK_UNWELL_SEC = 15.0
LOOK_TIMEOUT_SEC = 5.0
# While the models are being loaded: nothing says when they are. Nor when he
# begins to load them again, once Ollama has been away.
WARMING_LOOK_SEC = 1.0
WARM_LOOK_SEC = 10.0
# And no longer than this at a time: one of them may never answer.
WARMING_AT_MOST_SEC = 600.0


def _today() -> str | None:
    return almanac.occasion(datetime.now(timezone.utc))


class StatusLine:
    def __init__(self, clock=time.monotonic, today=_today) -> None:
        self._clock, self._today = clock, today
        self._attending = 0
        self._unwell = False
        self._warming = lambda: False
        self._client = self._models = self._task = None
        self._shown = None              # what Discord was last told, on this connection
        self._look_at = self._change_at = clock()
        self._waking = None             # since when his models are being loaded
        self._stirred = asyncio.Event()

    @contextlib.contextmanager
    def attending(self):
        """Meanwhile he is at somebody's request."""
        self._attending += 1
        self._stirred.set()
        try:
            yield
        finally:
            self._attending -= 1
            self._stirred.set()

    def busy(self) -> bool:
        return self._attending > 0

    async def mind(self) -> str:
        """Whether there is anything he can think with, looked for now: "well",
        "waking" or "away"."""
        await self._look()
        self._stirred.set()             # it may be other than what he shows
        return "away" if self._unwell else "waking" if self._wakes() else "well"

    def doubt(self) -> None:
        """Something went wrong with an answer: is Ollama still there?"""
        self._look_at = self._clock()
        self._stirred.set()

    def says(self) -> tuple[discord.Status, str]:
        if self._unwell:
            return UNWELL
        if self._attending:
            return BUSY
        return WAKING if self._wakes() else ON_ITS_DAY.get(self._today(), READY)

    def _wakes(self) -> bool:
        if self._unwell or not self._warming():
            self._waking = None         # it begins once Ollama is there
            return False
        if self._waking is None:
            self._waking = self._clock()
        return self._clock() - self._waking < WARMING_AT_MOST_SEC

    def keep(self, client, warming) -> None:
        """Keep it true from now on. Again on every new connection, which
        begins with none. `warming`: whether the models are being loaded."""
        self._client, self._warming = client, warming
        self.again()
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._keep(), name="His status")

    def again(self) -> None:
        """Discord may have forgotten it."""
        self._shown = None
        self._stirred.set()

    async def _keep(self) -> None:
        while True:
            self._stirred.clear()
            wait = await self._see_to_it()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stirred.wait(), wait)

    async def _see_to_it(self) -> float:
        """Look, and say what has changed; how long until there may be more."""
        # They are loaded again because Ollama was away: is it back?
        begins = not self._unwell and self._waking is None and self._warming()
        if begins or self._clock() >= self._look_at:
            await self._look()
        now, line = self._clock(), self.says()
        wait = self._look_at - now
        if line != self._shown:
            if now >= self._change_at:
                self._change_at = now + GAP_SEC
                await self._say(line)
                return 0.0              # it may be another by now
            wait = min(wait, self._change_at - now)
        return max(min(wait, WARMING_LOOK_SEC if self._wakes() else WARM_LOOK_SEC), 0.0)

    async def _look(self) -> None:
        was, why = self._unwell, None
        try:
            if self._models is None:
                self._models = ollama.AsyncClient(host=fritz_utils.OLLAMA_HOST, timeout=LOOK_TIMEOUT_SEC)
            await self._models.ps()
        except ollama.ResponseError as e:
            # It is there, unless that was whatever stands in front of it.
            why = e if e.status_code >= 500 else None
        except Exception as e:
            why = e
        self._unwell = why is not None
        self._look_at = self._clock() + (LOOK_UNWELL_SEC if why else LOOK_WELL_SEC)
        if why and not was:
            logger.warning("Ollama can't be reached (%s), and his status on Discord says he is indisposed.",
                           type(why).__name__)
        elif was and not why:
            logger.info("Ollama is there again, and his status on Discord says so.")

    async def _say(self, line) -> None:
        status, words = line
        try:
            await self._client.change_presence(status=status, activity=discord.CustomActivity(words))
            self._shown = line
        except Exception as e:          # between two connections, say: tried again
            logger.debug("His status couldn't be changed: %s", type(e).__name__)


# There is one of him on Discord.
LINE = StatusLine()
