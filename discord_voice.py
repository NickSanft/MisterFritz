"""Into a server's voice channel, out of it again, and whether he would be
heard there (plan 23, R1).

Since 1 March 2026 Discord takes only voice calls that are encrypted from end
to end (its DAVE protocol). discord.py does that from 2.7 on, with davey; the
pins in requirements.txt say which davey. A call Discord refuses, the library
tries again and again by itself, and why goes to the log: whoever asked is
told after JOIN_TIMEOUT_SEC all the same.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shutil
import weakref
from importlib import metadata

import discord
import discord.voice_state

from fritz_utils import FFMPEG_PATH

logger = logging.getLogger(__name__)

# How long Discord has to put him through: the library's own is a minute.
JOIN_TIMEOUT_SEC = 20.0
# And to say that he has left, before he takes it as read. The library's own
# is as long as the joining was given; the desktop app gives his brain ten
# seconds to stop, and stopping ends his calls.
LEAVE_TIMEOUT_SEC = 2.0
# How often to look whether a call the library began again is through.
LOOK_EVERY_SEC = 0.25
# The first davey that discord.py 2.7.1 can't use: he joins, and all he plays
# is silence, with no error anywhere.
DAVEY_BELOW = (0, 2)

NO_VOICE = ("I have no voice on this instance, so I should only be sitting there. "
            "Install the optional speech dependencies with `pip install \".[voice]\"` and restart me.")
NOT_THERE = "You are not in a voice channel, sir. I cannot join you somewhere you are not."

# What he needs in a channel, by discord.py's name and Discord's. Each is
# there only with those before it.
_NEEDS = (("view_channel", "View Channel"), ("connect", "Connect"), ("speak", "Speak"))

# One at a time through each server's door: two who ask at once would each
# find him not there yet. Weak, so a server's goes once nobody holds it.
_doors: weakref.WeakValueDictionary[int, asyncio.Lock] = weakref.WeakValueDictionary()


class CannotJoin(Exception):
    """Why he isn't in the channel, in words for whoever asked."""


class Call(discord.VoiceClient):
    """The library's call, but one that ends when it is told to."""

    async def disconnect(self, *, force: bool = False) -> None:
        """Leave, and stop connecting. The library's own leaves what it has
        under way to go on: a call still being made, or being made again,
        takes him back in, and later ends whatever call he has by then. It is
        the library that calls this when a call takes too long, and as he
        stops."""
        ours = self._connection     # with names of its own, which a newer one may change
        for under_way in (ours._connector, ours._runner):
            if under_way:
                under_way.cancel()
        ours.timeout = LEAVE_TIMEOUT_SEC        # to hear that he has left
        # And as long to say so.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(LEAVE_TIMEOUT_SEC):
                await super().disconnect(force=force)


def refusal(channel, me, speaks: bool) -> str | None:
    """Why he won't try `channel`, as far as can be told without asking
    Discord; None when he will."""
    if channel is None:
        return NOT_THERE
    if not speaks:
        return NO_VOICE
    if isinstance(channel, discord.StageChannel):
        return "That is a stage, sir, and nobody hears its audience. An ordinary voice channel, if you please."
    allowed = channel.permissions_for(me)
    for name, theirs in _NEEDS:
        if not getattr(allowed, name):
            return (f"I am not let into {channel.name}: my role lacks *{theirs}* there. "
                    "Somebody who runs this server can grant it.")
    if (channel.user_limit and len(channel.members) >= channel.user_limit
            and me not in channel.members and not allowed.move_members):
        return f"{channel.name} is full, sir."
    return None


async def join(channel) -> str:
    """Be in `channel`, from wherever in its server he is; what to say of it.
    Raises CannotJoin with why he isn't."""
    guild, clock = channel.guild, asyncio.get_running_loop().time
    door = _doors.setdefault(guild.id, asyncio.Lock())
    async with door:
        until = clock() + JOIN_TIMEOUT_SEC
        here, was = guild.voice_client, None
        try:
            if here is not None and here.is_connected():
                was = here.channel.id
                if was == channel.id:
                    return f"I am already in {channel.name}, sir."
                await here.move_to(channel, timeout=JOIN_TIMEOUT_SEC)
                if _in(here, channel):
                    # A move undoes it.
                    await guild.change_voice_state(channel=channel, self_deaf=True)
            else:
                if here is not None:
                    # One that lost its call: the library lets nobody in while
                    # it is there.
                    await here.disconnect(force=True)
                # Deaf: he hears nobody, and his name in the channel says so.
                here = await channel.connect(cls=Call, timeout=JOIN_TIMEOUT_SEC, self_deaf=True)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise                   # whoever asked is gone
            # Not us: the call being made was stopped, by /leave, or by the
            # library, to begin it again (somebody moved him meanwhile, or
            # Discord gave him another server).
            while (here := guild.voice_client) and not here.is_connected() and clock() < until:
                await asyncio.sleep(LOOK_EVERY_SEC)
            # The library's own time is up with ours, or a moment before it, as
            # timers go: that is no answer, not an end.
            if here is None and until - clock() > LOOK_EVERY_SEC:
                raise CannotJoin(f"The call to {channel.name} was ended before I was through, sir.") from None
            if here is None or not here.is_connected():
                if here is not None:
                    await here.disconnect(force=True)
                raise CannotJoin(_unanswered(channel)) from None
        except asyncio.TimeoutError as e:
            raise CannotJoin(_unanswered(channel)) from e
        except RuntimeError as e:
            # The library's, for PyNaCl or davey that isn't installed.
            raise CannotJoin("Voice channels need a part I was installed without. My log says which: "
                             "`pip install -r requirements.txt`, or `pip install .`, puts it in.") from e
        except discord.DiscordException as e:
            raise CannotJoin(f"Discord would not have me in {channel.name}. My log has what it said.") from e
        if _in(here, channel):
            return f"Joined {channel.name}!"
        if here.is_connected() and here.channel and here.channel.id != was:
            raise CannotJoin(f"Somebody has put me in {here.channel.name} instead, sir.")
        # A move it gave up on raises nothing.
        raise CannotJoin(_unanswered(channel))


def _in(call, channel) -> bool:
    return call.is_connected() and getattr(call.channel, "id", None) == channel.id


def _unanswered(channel) -> str:
    return (f"Discord did not put me through to {channel.name} within {JOIN_TIMEOUT_SEC:.0f} seconds. "
            "My log has what it said, if it said anything.")


async def leave(guild) -> bool:
    """Leave the server's voice channel; False when he was in none."""
    here = guild.voice_client if guild else None
    if here is None:
        return False
    # Forced: otherwise one that isn't through yet is left as it is.
    await here.disconnect(force=True)
    return True


def readiness(speaks: bool) -> str:
    """Whether he would be heard in a voice channel, and what is missing."""
    missing = []
    for name, there in (("davey", discord.voice_state.has_dave), ("PyNaCl", discord.voice_client.has_nacl)):
        if _version(name) is None:
            missing.append(f"{name} isn't installed")
        elif not there:
            missing.append(f"{name} couldn't be loaded")
        elif name == "davey" and tuple(int(n) for n in re.findall(r"\d+", _version(name))[:2]) >= DAVEY_BELOW:
            missing.append("discord.py can't use this davey yet, and he would be silent")
    try:
        discord.opus.Encoder.get_opus_version()
    except Exception:
        missing.append("Opus wasn't found")
    if shutil.which(FFMPEG_PATH) is None:
        missing.append("FFmpeg wasn't found")
    if not speaks:
        missing.append("he has no speech engine")
    parts = f"discord.py {discord.__version__}, davey {_version('davey') or 'none'}"
    return f"not ready: {', '.join(missing)} ({parts})" if missing else f"ready ({parts})"


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
