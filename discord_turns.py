"""The messages he is answering on Discord, and how one is stopped (plan 23,
R7): by the button on the answer he is writing, or by taking back the message
that asked for it.

A stop reaches the model at its next token (mister_fritz.ask_stuff's
cancel_event). One still being loaded, or a tool under way, isn't stopped
before that is done.

Nor does he go himself, told to stop or killed, without a word: until then
each answer he was writing went on saying that he was thinking, for good.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3
import threading
import time

import discord

import discord_seals
import fritz_utils
from bot_adapters import FENCE, only_spoken_of
from observability import METRICS

logger = logging.getLogger(__name__)

STOPPING = "✋ *Very well. Stopping.*"
NOT_THEIRS = "Only whoever asked for that, or one of my admins, may stop it."
# He was started again while he wrote it, or was done as they pressed.
NOTHING_TO_STOP = "There is nothing left to stop. If that answer looks unfinished, do ask again."
# Beneath what he had written, or in its place.
CALLED_AWAY = "*I was called away before I could finish this. Do ask me again.*"
_MOST = 2000            # characters in a message
# How far he is, at the end of a tool's notice (google_docs).
_HOW_FAR = re.compile(r" \(part \d+ of \d+\)$")
# He is told to stop, and calls away whoever asks him something from now on.
_leaving = False


class Turn:
    """One message he is answering, or one use of /ask."""

    def __init__(self, asked: int, asker: int) -> None:
        self.asked, self.asker = {asked}, asker     # the messages it answers, and the account they are from
        self.began = time.monotonic()
        self.cancel = threading.Event()             # ask_stuff's cancel_event
        self.withdrawn = False                      # they took their message back
        self.answered = False                       # his answer is whole, and stays
        self.called_away = _leaving                 # he is told to stop himself, before it was
        self.shown = None                           # where he writes it (main_discord.StreamingMessageHandler)
        self._noted = None                          # that message, in the notes of those he hasn't finished

    def shows(self, shown, channel_id: int | None = None) -> None:
        """`channel_id`: where it is, if he can come back to it. One that only
        they see is Discord's to them, and he can't."""
        self.shown = shown
        _turns[shown.message.id] = self
        if channel_id is not None and _note(shown.message.id, channel_id):
            self._noted = shown.message.id

    def over(self) -> None:
        """Nothing in it says any more that he is at it. Where his answer went
        out beside it, and it couldn't be taken away, it still does: that is
        for when he next connects."""
        if self._noted is None:
            return
        if self.shown.settled:
            _done_with(self._noted)
        elif self.shown.sent:
            answered(self._noted, self.asker)
            _note(self._noted, None)

    def takes_up(self, earlier: Turn) -> None:
        """This one answers what `earlier` was to answer as well: a message
        forwarded to him, and then a word about it (discord_reading.forwarded)."""
        for asked in earlier.asked:
            self.asked.add(asked)
            _turns[asked] = self


# By the messages that asked, and by the one he answers in.
_turns: dict[int, Turn] = {}

# Whom his last answers were for, by message. In a channel nothing on a
# message of his says so. Kept until he is started anew.
_ANSWERS_KEPT = 1000
_answers: dict[int, int] = {}


def answered(message_id: int, asker: int) -> None:
    _answers[message_id] = asker
    if len(_answers) > _ANSWERS_KEPT:
        del _answers[next(iter(_answers))]


def answered_whom(message_id: int) -> int | None:
    return _answers.get(message_id)


@contextlib.contextmanager
def taking(asked: int, asker: int):
    turn = _turns[asked] = Turn(asked, asker)
    try:
        yield turn
    finally:
        for message_id in [i for i, theirs in _turns.items() if theirs is turn]:
            del _turns[message_id]
        turn.over()


# ── Those he never finished ──────────────────────────────────────────────────
# The messages he is writing in, by their numbers alone and only while he is:
# what is there as he starts, he was stopped or killed in the middle of. One
# whose answer went out beside it is `to_go`.

@contextlib.contextmanager
def _notes():
    with contextlib.closing(sqlite3.connect(fritz_utils.SCHEDULE_DB, timeout=1)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS unfinished_answers "
                     "(message_id INTEGER PRIMARY KEY, channel_id INTEGER NOT NULL, "
                     "to_go INTEGER NOT NULL DEFAULT 0)")
        yield conn


def _note(message_id: int, channel_id: int | None) -> bool:
    """With no `channel_id`, one that is noted already is to go."""
    try:
        with _notes() as conn:
            if channel_id is None:
                conn.execute("UPDATE unfinished_answers SET to_go = 1 WHERE message_id = ?", (message_id,))
            else:
                conn.execute("INSERT OR REPLACE INTO unfinished_answers VALUES (?, ?, 0)", (message_id, channel_id))
        return True
    except sqlite3.Error as e:
        logger.warning("If he is stopped now, an answer of his will go on saying that he is thinking (%s)", e)
        return False


def _done_with(message_id: int) -> None:
    try:
        with _notes() as conn:
            conn.execute("DELETE FROM unfinished_answers WHERE message_id = ?", (message_id,))
    except sqlite3.Error as e:
        logger.warning("A finished answer is still noted as one that isn't (%s)", e)


def beneath(said: str, why: str) -> str:
    """`why` he goes no further, beneath what he had `said`: outside a block
    of code he was in the middle of."""
    closed = f"{said}\n{FENCE}" if said.count(FENCE) % 2 and only_spoken_of(said) is None else said
    return f"{closed}\n\n{why}" if said else why


def _says_what_he_does(line: str) -> bool:
    """Whether a line is one of those that stand above an answer while he
    writes it (main_discord.THINKING, mister_fritz.TOOL_NOTICES), with his
    seal or with the stock emoji in its place."""
    import google_mcp
    from mister_fritz import TOOL_NOTICES
    seal, said = discord_seals.split(line)
    if seal == "fritz":
        return said.startswith("*")
    notices = STOPPING, *TOOL_NOTICES.values(), *(notice for _, notice, _ in google_mcp.NOTICES), google_mcp.ANY_NOTICE[0]
    return (seal, _HOW_FAR.sub("", said)) in map(discord_seals.split, notices)


def left_at(content: str) -> str:
    """What stands in a message he never finished, and that he was called
    away, without the line that says what he is doing."""
    lines = content.split("\n")
    # The first, or the second beneath what /ask was asked.
    for at in range(min(2, len(lines))):
        if _says_what_he_does(lines[at]):
            del lines[at]
            break
    left = "\n".join(lines).strip()
    room = _MOST - len(CALLED_AWAY) - len(FENCE) - 3
    if len(left) > room:
        left = left[:room - 1] + "…"
    if left.startswith("> ") and "\n" not in left:
        return f"{left}\n{CALLED_AWAY}"         # what they asked, and nothing yet
    return beneath(left, CALLED_AWAY)


async def tidy(client) -> None:
    """Say so in each message he was writing in as he was last stopped or
    killed, or that Discord wouldn't take the end of. Never raises: one that
    can't be reached now is for the next time he connects."""
    try:
        with _notes() as conn:
            left = conn.execute("SELECT message_id, channel_id, to_go FROM unfinished_answers").fetchall()
    except sqlite3.Error as e:
        logger.warning("Which answers he never finished can't be read (%s)", e)
        return
    for message_id, channel_id, to_go in left:
        if message_id in _turns:        # begun since he started
            continue
        try:
            channel = client.get_partial_messageable(channel_id)
            if to_go:
                await channel.get_partial_message(message_id).delete()
            elif await _say_he_was_called_away(channel, message_id):
                logger.info("An answer he never finished says so now.")
        except (discord.NotFound, discord.Forbidden):
            pass                        # it has gone, or is no longer his to change
        except Exception as e:
            logger.warning("An answer he never finished still says that he is thinking (%s): once more when he "
                           "next connects", type(e).__name__)
            continue
        _done_with(message_id)


async def _say_he_was_called_away(channel, message_id: int) -> bool:
    try:
        message = await channel.fetch_message(message_id)
    except discord.Forbidden:
        # To read back there, which he needn't be able to. He may have been
        # killed in the moment between the last of his answer and its note
        # going, and this goes over it then; but far likelier in the minutes
        # before, and it would say for good that he is thinking.
        await channel.get_partial_message(message_id).edit(content=CALLED_AWAY, view=None)
        return True
    if not message.components:          # no button: that was the end of it
        return False
    await message.edit(content=left_at(message.content), view=None)
    return True


def call_away() -> None:
    """He is told to stop: what comes to those he is answering says so,
    unless they had stopped him themselves."""
    global _leaving
    _leaving = True
    for turn in _under_way():
        turn.called_away = not turn.cancel.is_set()


def _under_way() -> list[Turn]:
    return list({id(turn): turn for turn in _turns.values()}.values())


async def last_words() -> None:
    """The last of the answers that haven't ended by themselves: a model
    being loaded or a tool isn't stopped before it is done, and he can't
    wait. Nor for the rest of a long answer, where Discord is away."""
    await asyncio.gather(*(turn.shown.leave_off(CALLED_AWAY) for turn in _under_way()
                           if turn.shown is not None and turn.called_away and (not turn.answered or turn.shown.more_to_come)),
                         return_exceptions=True)


async def withdrawn(message_id: int) -> None:
    """A message is gone. If he is answering it, he stops, and what he had
    written goes with it."""
    turn = _turns.get(message_id)
    if turn is None or message_id not in turn.asked or turn.answered:
        return
    turn.withdrawn = True
    turn.cancel.set()
    METRICS.increment("discord_turn_withdrawn")
    logger.info("The message he was answering is gone, so he stops.")
    if turn.shown is not None:
        await turn.shown.withdraw()


class StopButton(discord.ui.DynamicItem[discord.ui.Button], template=r"fritz:stop:(?P<asker>[0-9]{1,20})"):
    """[Stop], on the message he is writing his answer in.

    A DynamicItem, as the relay's buttons are and by the same rules
    (relay_router): so one left on an answer he never finished, as he was
    started again, says so.
    """

    def __init__(self, asker: int) -> None:
        self.asker = asker
        super().__init__(discord.ui.Button(
            label="Stop", emoji=discord_seals.on_button("halt", "⏹️"), custom_id=f"fritz:stop:{asker}"))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(int(match["asker"]))

    async def callback(self, interaction) -> None:
        try:
            await self._pressed(interaction)
        except Exception:
            logger.warning("A press of Stop wasn't answered", exc_info=True)

    async def _pressed(self, interaction) -> None:
        who = interaction.user
        if who.id != self.asker and not fritz_utils.is_admin(
                fritz_utils.canonical_user_id("discord", who.id), display_name=who.name):
            await interaction.response.send_message(NOT_THEIRS, ephemeral=True)
            return
        message = interaction.message
        turn = _turns.get(message.id)
        if turn is None:
            if answered_whom(message.id) is not None:           # done as they pressed
                await interaction.response.edit_message(view=None)
            else:
                await interaction.response.edit_message(content=left_at(message.content), view=None)
                _done_with(message.id)
            await interaction.followup.send(NOTHING_TO_STOP, ephemeral=True)
            return
        # Before Discord is answered, which may take its time.
        turn.cancel.set()
        METRICS.increment("discord_turn_stopped")
        await interaction.response.defer()
        await turn.shown.set_status(STOPPING)


def stop_button(turn: Turn) -> discord.ui.View:
    # Stopped before it is sent, and with no time of its own, as the relay's
    # (relay_router.relay_view says why).
    view = discord.ui.View(timeout=None)
    view.add_item(StopButton(turn.asker))
    view.stop()
    return view


def install(client) -> None:
    """Before he logs in: a button pressed before then finds nobody."""
    client.add_dynamic_items(StopButton)
