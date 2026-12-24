"""The messages he is answering on Discord, and how one is stopped (plan 23,
R7): by the button on the answer he is writing, or by taking back the message
that asked for it.

A stop reaches the model at its next token (mister_fritz.ask_stuff's
cancel_event). One still being loaded, or a tool under way, isn't stopped
before that is done.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time

import discord

import fritz_utils
from observability import METRICS

logger = logging.getLogger(__name__)

STOPPING = "✋ *Very well. Stopping.*"
NOT_THEIRS = "Only whoever asked for that, or one of my admins, may stop it."
# He was started again while he wrote it, or was done as they pressed.
NOTHING_TO_STOP = "There is nothing left to stop. If that answer looks unfinished, do ask again."


class Turn:
    """One message he is answering, or one use of /ask."""

    def __init__(self, asked: int, asker: int) -> None:
        self.asked, self.asker = {asked}, asker     # the messages it answers, and the account they are from
        self.began = time.monotonic()
        self.cancel = threading.Event()             # ask_stuff's cancel_event
        self.withdrawn = False                      # they took their message back
        self.answered = False                       # his answer is whole, and stays
        self.shown = None                           # where he writes it (main_discord.StreamingMessageHandler)

    def shows(self, shown) -> None:
        self.shown = shown
        _turns[shown.message.id] = self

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
        super().__init__(discord.ui.Button(label="Stop", emoji="⏹️", custom_id=f"fritz:stop:{asker}"))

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
        turn = _turns.get(interaction.message.id)
        if turn is None:
            await interaction.response.edit_message(view=None)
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
