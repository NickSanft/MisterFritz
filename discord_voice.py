"""Into a server's voice channel, what he says there, out of it again, and
whether he would be heard (plan 23, R1, R26 and R36).

Since 1 March 2026 Discord takes only voice calls that are encrypted from end
to end (its DAVE protocol). discord.py does that from 2.7 on, with davey; the
pins in requirements.txt say which davey. A call Discord refuses, the library
tries again and again by itself, and why goes to the log: whoever asked is
told after JOIN_TIMEOUT_SEC all the same.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import re
import weakref
from importlib import metadata

import discord
import discord.voice_state

logger = logging.getLogger(__name__)

# How long Discord has to put him through: the library's own is a minute.
JOIN_TIMEOUT_SEC = 20.0
# And to say that he has left, before he takes it as read. The library's own
# is as long as the joining was given; the desktop app gives his brain ten
# seconds to stop, and stopping ends his calls.
LEAVE_TIMEOUT_SEC = 2.0
# How often to look how a call is doing.
LOOK_EVERY_SEC = 0.25
# How long his call has to have been through, its keys agreed, before he says
# anything. What was said a fifth of a second after he came in, nobody heard,
# though all went out as it should; after five seconds they did. How much less
# would do wasn't tried.
SETTLE_SEC = 5.0
# How long he stays with nothing to say where /join had him come,
IDLE_SEC = 300.0
# and where he came for /voice alone, once he has said it. Coming back takes
# no longer than it takes him to think of the next.
LINGER_SEC = 10.0
# The first davey that discord.py 2.7.1 can't use: he joins, and all he plays
# is silence, with no error anywhere.
DAVEY_BELOW = (0, 2)

# /join's, besides what it did.
IN_ITS_CHAT = "Mention me in that channel's own chat, or answer me there with a voice message, and I say my answer in the channel too."
NOT_THERE = "You are not in a voice channel, sir. I cannot join you somewhere you are not."

# What he needs in a channel, by discord.py's name and Discord's. Each is
# there only with those before it.
_NEEDS = (("view_channel", "View Channel"), ("connect", "Connect"), ("speak", "Speak"))

# One at a time through each server's door: two who ask at once would each
# find him not there yet. Weak, so a server's goes once nobody holds it.
_doors: weakref.WeakValueDictionary[int, asyncio.Lock] = weakref.WeakValueDictionary()
# Each server's last call. The library's own list forgets them all when
# Discord has it begin anew, and ends none of them.
_calls: weakref.WeakValueDictionary[int, "Call"] = weakref.WeakValueDictionary()
# How many are having him think of something to say in each server.
_wanted: collections.Counter[int] = collections.Counter()


class CannotJoin(Exception):
    """Why he isn't in the channel, in words for whoever asked."""


class NotNow(CannotJoin):
    """And he hasn't tried: it may be otherwise in a moment."""


def _door(guild) -> asyncio.Lock:
    return _doors.setdefault(guild.id, asyncio.Lock())


class Call(discord.VoiceClient):
    """The library's call, but one that ends when it is told to, that says
    what it is given one after another, and that ends by itself once there has
    been nothing to say for a while."""

    def __init__(self, client, channel):
        self._first = channel       # that he was called to
        super().__init__(client, channel)
        self.over = False           # it has ended, or is ending
        self.asked_to_stay = False  # by /join
        # What he is to say, the one he is saying first, and for each a future:
        # whether he began it.
        self._line: collections.deque[tuple[discord.AudioSource, asyncio.Future[bool]]] = collections.deque()
        self._last = self.loop.time()       # when he was last wanted here
        _calls[channel.guild.id] = self
        self._talk = self.loop.create_task(self._speak(), name="His voice")

    @property
    def guild(self):
        """The library's own asks the channel for it, and there is none once
        Discord has put him in one the library doesn't know."""
        return self._first.guild

    @property
    def busy(self) -> bool:
        return bool(self._line)

    def stay(self) -> None:
        """Somebody wants him here: his while with nothing to say begins anew."""
        self._last = self.loop.time()

    def _done_here(self) -> bool:
        if self._line:
            return False
        stays = IDLE_SEC if self.asked_to_stay or _wanted[self.guild.id] else LINGER_SEC
        return self.loop.time() - self._last >= stays

    def say(self, sound: discord.AudioSource) -> tuple[int, asyncio.Future[bool]]:
        """Say `sound`, after whatever he was given before it. How many those
        are, and what will be True once he begins it, or False if he won't:
        his call is over first, or he wouldn't be heard, or it can't be played."""
        before, begun = len(self._line), self.loop.create_future()
        if self.over:
            begun.set_result(False)
        else:
            self._line.append((sound, begun))
        return before, begun

    async def _speak(self) -> None:
        """For as long as the call lasts: say what is in line, or leave."""
        guild, where, since, due = self.guild, None, self.loop.time(), None
        while True:
            # A call made again, even as he spoke, has another socket.
            now, at = self.loop.time(), (getattr(self.channel, "id", None), self.ws)
            if not (self.is_connected() and self._connection.can_encrypt and at == where):
                where, since = at, now      # not through, or somewhere else
            if self._line:
                due = due or now
                if now - since >= SETTLE_SEC:
                    await self._say(*self._line[0])
                    self._line.popleft()
                    due = None
                    self.stay()
                elif now - due >= JOIN_TIMEOUT_SEC:
                    # Without its keys the library would play it to nobody.
                    logger.warning("He couldn't be heard in %s for %.0f seconds, so he didn't say it.",
                                   self.channel, JOIN_TIMEOUT_SEC)
                    _tell(self._line.popleft()[1], False)
                    due = None
                    async with _door(guild):
                        if not self.is_connected():
                            # The library doesn't always make a lost call
                            # again, and the next can't be made with it there.
                            await self.disconnect(force=True)
                            return
            elif self._done_here():
                async with _door(guild):        # not while somebody has him stay
                    if self._done_here():
                        logger.info("Nothing more to say in %s, so he leaves.", self.channel)
                        await self.disconnect(force=True)
                        return
            await asyncio.sleep(LOOK_EVERY_SEC)

    async def _say(self, sound: discord.AudioSource, begun: asyncio.Future[bool]) -> None:
        ended = self.loop.create_future()
        try:
            # If the call was lost in the middle of the last one, the library
            # still takes that one to be playing.
            self.stop()
            # What is given as `after` is called from the library's own thread.
            self.play(sound, after=lambda error: self.loop.call_soon_threadsafe(_tell, ended, error))
        except Exception:
            logger.exception("He couldn't say it in %s", self.channel)
            _tell(begun, False)
            return
        _tell(begun, True)
        if error := await ended:
            logger.warning("What he said in %s broke off", self.channel, exc_info=error)

    def _end(self) -> None:
        """Nothing more is said here, and whoever waits for it is told."""
        # Not twice: it may be ending the call itself, and has the server's door
        # until it has.
        if not self.over and self._talk is not asyncio.current_task():
            self._talk.cancel()
        self.over = True
        while self._line:
            _tell(self._line.popleft()[1], False)

    def cleanup(self) -> None:
        # However it ended: somebody may have shown him out.
        self._end()
        if self.guild.voice_client is self:     # the library's takes out whichever is there
            self.client._connection._remove_voice_client(self.guild.id)

    async def disconnect(self, *, force: bool = False) -> None:
        """Leave, and stop connecting. The library's own leaves what it has
        under way to go on: a call still being made, or being made again,
        takes him back in, and later ends whatever call he has by then. It is
        the library that calls this when a call takes too long, and as he
        stops."""
        self._end()
        self.channel = self.channel or self._first      # it is asked for the server, to leave
        ours = self._connection     # with names of its own, which a newer one may change
        for under_way in (ours._connector, ours._runner):
            if under_way:
                under_way.cancel()
        ours.timeout = LEAVE_TIMEOUT_SEC        # to hear that he has left
        # And as long to say so.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(LEAVE_TIMEOUT_SEC):
                await super().disconnect(force=force)


def _tell(whoever: asyncio.Future, what) -> None:
    if not whoever.done():
        whoever.set_result(what)


def refusal(channel, me, no_voice: str | None) -> str | None:
    """Why he won't try `channel`, as far as can be told without asking
    Discord; None when he will. `no_voice`: why he has none, when he hasn't."""
    if channel is None:
        return NOT_THERE
    if no_voice:
        return no_voice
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
    """Be in `channel`, from wherever in its server he is, and stay; what to
    say of it. Raises CannotJoin with why he isn't."""
    async with _door(channel.guild):
        return await _join(channel, stays=True)


async def _join(channel, *, stays: bool) -> str:
    """That, by whoever has the server's door. `stays`: as /join has him do."""
    guild, clock = channel.guild, asyncio.get_running_loop().time
    until = clock() + JOIN_TIMEOUT_SEC
    here, was = guild.voice_client, None
    try:
        if here is not None and here.is_connected():
            was = here.channel.id
            here.stay()
            if was == channel.id:
                here.asked_to_stay = here.asked_to_stay or stays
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
            lost = _calls.get(guild.id)
            if lost is not None and not lost.over:
                # One the library has lost: once it had nothing to say, it
                # would take him out of the call he has by then.
                stays = stays or (lost.asked_to_stay and getattr(lost.channel, "id", None) == channel.id)
                await lost.disconnect(force=True)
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
    # Of the call he has made, whichever the library knows of by now.
    elsewhere = here.is_connected() and here.channel and here.channel.id != was
    if elsewhere:
        here.asked_to_stay = stays
    if _in(here, channel):
        return f"Joined {channel.name}!"
    if elsewhere:
        raise CannotJoin(f"Somebody has put me in {here.channel.name} instead, sir.")
    # A move it gave up on raises nothing.
    raise CannotJoin(_unanswered(channel))


def _in(call, channel) -> bool:
    return call.is_connected() and getattr(call.channel, "id", None) == channel.id


def _unanswered(channel) -> str:
    return (f"Discord did not put me through to {channel.name} within {JOIN_TIMEOUT_SEC:.0f} seconds. "
            "My log has what it said, if it said anything.")


async def come(guild, channel) -> None:
    """Be in the server's `channel`, or with None in whichever he is in, to
    say something there. Raises CannotJoin with why he isn't. What he is given
    before anything else is waited for, he says there."""
    async with _door(guild):        # not while somebody else has him come or go
        here = guild.voice_client
        if here is not None and not here.over:
            if channel is None or getattr(here.channel, "id", None) == channel.id:
                # Or being called again: what he is given waits for that.
                here.stay()
                return
            if here.busy:
                raise NotNow(f"I am speaking in {here.channel.name} just now, sir.")
        if channel is None:
            raise NotNow("I am in no voice channel here, sir.")
        if why := refusal(channel, guild.me, None):
            raise NotNow(why)
        await _join(channel, stays=False)       # though /join had him in the other


@contextlib.contextmanager
def wanted(guild):
    """Meanwhile he is thinking of something to say in the server's channel,
    and has as long before he leaves it as if /join had him there."""
    if guild is None:
        yield
        return
    _wanted[guild.id] += 1
    try:
        yield
    finally:
        _wanted[guild.id] -= 1
        if not _wanted[guild.id]:
            del _wanted[guild.id]


def staying_in(channel) -> Call | None:
    """His call, if `channel` is the voice channel that /join has him in.
    What is asked of him in its own chat he answers there aloud (R36): not
    where he came for /voice alone, as nobody asked for more of him then."""
    here = channel.guild.voice_client if isinstance(channel, discord.VoiceChannel) else None
    if here is None or here.over or not here.asked_to_stay or getattr(here.channel, "id", None) != channel.id:
        return None
    return here


async def leave_if_alone(guild) -> None:
    """Leave the server's voice channel if nobody else is in it but bots."""
    async with _door(guild):        # not while he is on his way in
        here = guild.voice_client
        if here is None or here.channel is None:
            return
        there = [guild.get_member(i) for i in here.channel.voice_states]
        # Somebody he doesn't know is taken for a person. With himself not
        # there either, he is leaving already.
        if guild.me in there and all(member and member.bot for member in there):
            logger.info("Nobody is left in %s, so he leaves.", here.channel)
            await here.disconnect(force=True)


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
    if not speaks:
        missing.append("he has no speech engine")
    parts = f"discord.py {discord.__version__}, davey {_version('davey') or 'none'}"
    return f"not ready: {', '.join(missing)} ({parts})" if missing else f"ready ({parts})"


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
