"""The polls he puts up in a server when he is asked for one (plan 23, R29).

They are Discord's own: it takes the votes, closes each at its time and says
there how it went. A channel has one of his open at a time, as nothing in one
can be changed and only he can close it.

What is kept is where it is and when it closes, in fritz.db, so that he knows
of it once he is started anew. Not who asked: it is a reply to their message,
which Discord says.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import discord

import fritz_utils
from observability import METRICS
from scheduler import stamp

logger = logging.getLogger(__name__)

# What Discord takes (resources/poll in its docs).
QUESTION_CHARS, ANSWER_CHARS = 300, 55
FEWEST_ANSWERS, MOST_ANSWERS = 2, 10
FEWEST_HOURS, MOST_HOURS = 1, 32 * 24
# How long after one has closed he can still be asked how it went.
ASKED_ABOUT_S = 7 * 24 * 3600
# How long a tool waits for Discord. What it asked for goes on without it.
TIMEOUT_S = 15.0

# What his tools answer (agent_tools.create_poll, channel_poll).
NOT_UP = "Nothing was put up."
POSTED = ("POSTED: the poll is up in this channel. It closes {closes}.{bound} Everyone there sees its question and answers: "
          "say only that it is up, and when it closes.")
SHORTEST, LONGEST = " That is the shortest Discord has.", " That is the longest Discord has."
NO_QUESTION = f"FAILED: it has no question. {NOT_UP}"
TOO_LONG = "FAILED: {what} is {size} characters, and Discord takes {most} at most. " + NOT_UP + " Shorten it and try again."
HOW_MANY = (f"FAILED: it has {{count}} different answers, and a poll takes {FEWEST_ANSWERS} to {MOST_ANSWERS}. {NOT_UP}")
HE_MAY_NOT = ("FAILED: my role lacks {lacks} in this channel. " + NOT_UP + " Whoever runs the server can give it to me.")
THEY_MAY_NOT = ("FAILED: they may not put up a poll in this channel themselves (Discord's Create Polls), so I put up none "
                f"for them. {NOT_UP}")
ONE_IS_OPEN = ("FAILED: a poll of mine is open in this channel until {closes}, and I keep to one at a time. " + NOT_UP
               + " Ask them whether that one is to be closed first.")
GOING_UP = ("FAILED: another poll is being put up in this channel just now, and I keep to one at a time. " + NOT_UP
            + " Tell them to look at the channel.")
NONE_HERE = "FAILED: no poll of mine is in this channel. It may have been taken away."
NOT_THEIRS = ("FAILED: only whoever asked for that poll, somebody who may manage messages here or one of my admins may have "
              "it closed or taken away. It is as it was.")
NOT_ON_A_REPLY = ("FAILED: not on a reply to somebody else's message, as those words could be what asks for it, and the votes "
                  "would be gone for good. The poll is as it was. Tell them to ask in a message of its own, or to reply to the poll.")
CLOSED = "CLOSED, and Discord says in the channel how it went. How it stood: "
CLOSED_BEFORE = "It was closed already. "
REMOVED = "REMOVED: the poll is gone, with its votes."
NO_VOTES = "Discord gives no votes for it."
REFUSED = "FAILED: Discord wouldn't have it ({why})."
NO_WORD = ("FAILED: Discord hasn't answered yet, so I can't say whether it is done. Tell them to look at the channel, and "
           "don't try again.")
BROKE = "FAILED: something went wrong on my side, so I can't say whether it is done. Tell them to look at the channel."


@contextlib.contextmanager
def _db():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS polls "
                     "(channel_id INTEGER PRIMARY KEY, message_id INTEGER NOT NULL, closes_at REAL NOT NULL)")
        yield conn


def _kept(channel_id: int) -> tuple[int, float] | None:
    """The last poll he put up in a channel, and when it closes or did, while
    he can be asked about it."""
    with _db() as conn:
        return conn.execute("SELECT message_id, closes_at FROM polls WHERE channel_id = ? AND closes_at > ?",
                            (channel_id, time.time() - ASKED_ABOUT_S)).fetchone()


def _keep(channel_id: int, message_id: int, closes_at: float) -> None:
    with _db() as conn:
        conn.execute("INSERT OR REPLACE INTO polls VALUES (?, ?, ?)", (channel_id, message_id, closes_at))


def _forget(message_id: int) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM polls WHERE message_id = ?", (message_id,))


def _closed(message_id: int) -> None:
    """Keep that one as closed: by its own number, as Discord's word of it may
    come once the channel has the next."""
    with _db() as conn:
        conn.execute("UPDATE polls SET closes_at = ? WHERE message_id = ?", (time.time(), message_id))


def in_words(poll: discord.Poll) -> str:
    """A poll as he is given it to read. Its votes only where there are any:
    Discord may leave them out, which isn't to say that there are none."""
    return "\n".join(["[A poll:]", poll.question,
                      *(f"- {answer.text}{f' ({_votes(answer.vote_count)})' if poll.total_votes else ''}" for answer in poll.answers)])


def _votes(count: int) -> str:
    return "1 vote" if count == 1 else f"{count} votes"


# Discord's code for one that can't be closed, as it is.
_EXPIRED = 520001
# The channels one is being put up in now.
_going_up: set[int] = set()


class Here:
    """What a turn may do with polls in the server channel that `asked`, a
    message to him, was written in (ask_stuff's `polls`). Its public methods
    are for the thread the turn runs on: they wait for `loop`, his own."""

    def __init__(self, asked: discord.Message, loop: asyncio.AbstractEventLoop) -> None:
        self._asked, self._channel, self._loop = asked, asked.channel, loop

    def one(self) -> bool:
        """Whether there is one here that he can be asked about."""
        try:
            return _kept(self._channel.id) is not None
        except sqlite3.Error as e:
            logger.warning("It can't be told whether a poll is here: %s", type(e).__name__)
            return False

    def put_up(self, question: str, answers: list[str], hours: float, multiple: bool) -> str:
        question = " ".join(question.split())
        once: dict[str, str] = {}
        for answer in (" ".join(answer.split()) for answer in answers):
            if answer:
                once.setdefault(answer.casefold(), answer)
        answers = list(once.values())
        if not question:
            return NO_QUESTION
        if not FEWEST_ANSWERS <= len(answers) <= MOST_ANSWERS:
            return HOW_MANY.format(count=len(answers))
        for what, text, most in (("the question", question, QUESTION_CHARS), *((f'"{a}"', a, ANSWER_CHARS) for a in answers)):
            if len(text) > most:
                return TOO_LONG.format(what=what, size=len(text), most=most)
        # Whole hours are all Discord takes.
        poll = discord.Poll(question, timedelta(hours=math.ceil(min(max(hours, FEWEST_HOURS), MOST_HOURS))), multiple=multiple)
        for answer in answers:
            poll.add_answer(text=answer)
        bound = SHORTEST if hours < FEWEST_HOURS else LONGEST if hours > MOST_HOURS else ""
        return self._wait_for(self._put_up(poll, bound))

    def see_to(self, do: str, quoting: bool = False) -> str:
        """How the poll here stands; or, as `do` says, "close" it or "remove"
        it. `quoting`: whether he read another message with theirs."""
        return self._wait_for(self._see_to(do, quoting))

    def _wait_for(self, doing) -> str:
        try:
            return asyncio.run_coroutine_threadsafe(doing, self._loop).result(TIMEOUT_S)
        except TimeoutError:
            # It isn't cancelled: one that comes up late is kept like any other.
            logger.warning("Discord hasn't answered about a poll in %g s", TIMEOUT_S)
            return NO_WORD
        except discord.HTTPException as e:
            logger.warning("Discord wouldn't have it, about a poll: %s %s", e.status, e.code)
            return REFUSED.format(why=e.text or e.status)
        except Exception as e:
            logger.warning("A poll wasn't seen to: %s", type(e).__name__)
            return BROKE

    def _may(self, who) -> discord.Permissions:
        """What a member may do here: nothing, for all he knows, in a thread
        whose channel he doesn't. A webhook, which can write to him, is none."""
        try:
            return self._channel.permissions_for(who) if isinstance(who, discord.Member) else discord.Permissions.none()
        except discord.ClientException:
            return discord.Permissions.none()

    async def _put_up(self, poll: discord.Poll, bound: str) -> str:
        his = self._may(self._asked.guild.me)
        # The second to find it by later: to count, to close, to take away.
        lacks = [name for name, may in (("Create Polls", his.send_polls), ("Read Message History", his.read_message_history)) if not may]
        if lacks:
            return HE_MAY_NOT.format(lacks=" and ".join(lacks))
        if not self._may(self._asked.author).send_polls:
            return THEY_MAY_NOT         # he is no way round what the server lets them do
        channel_id = self._channel.id
        if channel_id in _going_up:
            return GOING_UP
        _going_up.add(channel_id)
        try:
            kept = _kept(channel_id)
            if kept and kept[1] > time.time():
                _, open_yet = await self._fetched(*kept)
                if open_yet:
                    return ONE_IS_OPEN.format(closes=_at(kept[1]))
            message = await self._channel.send(poll=poll, reference=self._asked.to_reference(fail_if_not_exists=False))
            closes_at = (message.created_at + poll.duration).timestamp()
            _keep(channel_id, message.id, closes_at)
        finally:
            _going_up.discard(channel_id)
        METRICS.increment("discord_polls")
        return POSTED.format(closes=_at(closes_at), bound=bound)

    async def _fetched(self, message_id: int, closes_at: float) -> tuple[discord.Message | None, bool]:
        """The poll's message, as it is now, and whether it is open. None if
        somebody took it away, and it is kept no more."""
        try:
            message = await self._channel.fetch_message(message_id)
        except discord.NotFound:
            _forget(message_id)
            return None, False
        if closes_at > time.time() and message.poll.is_finalised():
            # He closed it, and Discord's word that it was done never came.
            _closed(message_id)
            return message, False
        return message, closes_at > time.time()

    async def _see_to(self, do: str, quoting: bool) -> str:
        kept = _kept(self._channel.id)
        message, open_yet = await self._fetched(*kept) if kept else (None, False)
        if message is None:
            return NONE_HERE
        if do == "look":
            return _stands(message.poll, kept[1] if open_yet else None)
        if not self._theirs(message):
            return NOT_THEIRS
        if do == "remove":
            if quoting and self._replies_to_another():
                return NOT_ON_A_REPLY
            # Gone already is as good: the library tries again by itself
            # where the answer to its first try was lost.
            with contextlib.suppress(discord.NotFound):
                await message.delete()
            _forget(message.id)
            return REMOVED
        if not open_yet:
            return CLOSED_BEFORE + _stands(message.poll, None)
        try:
            await message.end_poll()
        except discord.HTTPException as e:
            if e.code != _EXPIRED:      # closed already, likewise
                raise
        _closed(message.id)
        return CLOSED + _stands(message.poll, None)

    def _theirs(self, message: discord.Message) -> bool:
        """Whether whoever asks now may have it closed: they asked for it, as
        it is a reply to them, or may delete it themself."""
        who = self._asked.author
        for_whom = getattr(getattr(message.reference, "resolved", None), "author", None)
        return (for_whom is not None and for_whom.id == who.id or self._may(who).manage_messages
                or fritz_utils.is_admin(fritz_utils.canonical_user_id("discord", who.id), display_name=who.name))

    def _replies_to_another(self) -> bool:
        """Whether whoever asks now replied to a message neither theirs nor
        his. Whoever wrote that one may not be somebody who may have the poll
        taken away."""
        to = getattr(self._asked.reference, "resolved", None)
        return isinstance(to, discord.Message) and to.author.id not in (self._asked.author.id, getattr(self._asked.guild.me, "id", None))


def _at(when: float) -> str:
    return stamp(datetime.fromtimestamp(when, timezone.utc))


def _stands(poll: discord.Poll, closes_at: float | None) -> str:
    """How one stands, for the model: `closes_at` is None once it has closed,
    which may have been before he heard of it. Discord may leave the votes
    out, which isn't to say that there are none: no answer is said to have 0
    by that."""
    counted = "\n".join([f"- {answer.text}: {_votes(answer.vote_count)}" for answer in poll.answers] if poll.total_votes else
                        [*(f"- {answer.text}" for answer in poll.answers), NO_VOTES])
    several = " Each of them may choose more than one." if poll.multiple else ""
    return f'"{poll.question}"\n{counted}\nIt {f"closes {_at(closes_at)}" if closes_at else "has closed"}.{several}'
