"""The buttons beneath a one-off reminder on Discord (plan 28, F27): it is done
with, or comes again later.

A press leaves one small line where the reminder was. For later, its words are
read off the message and set anew as they are (scheduler.schedule_once), with
no turn of the model's: so it comes wherever a reminder of theirs comes, on
their desk too, and is listed and cancelled as any other.

A desk that showed the same reminder isn't told of a press here.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

import discord

import bells
import fritz_utils
import scheduler
from bot_adapters import run_blocking
from discord_answers import say
from discord_seals import mark
from observability import METRICS

logger = logging.getLogger(__name__)

NOT_YOURS = "That reminder is somebody else's to answer."
NOT_KEPT = "I couldn't put that off just now, I'm afraid. It is as it was: do try again."
# With a seal each: the reminder itself has none, since a phone's notification
# has only the name of one (":bell:").
DONE = "-# {seal} Done: {words}"
PUT_OFF = "-# {seal} Put off until {when}: {words}"
# Of its words, in that line.
_MOST_SHOWN = 200

# What each is called, and when it has the reminder come again.
_ANSWERS = {
    "done": ("Done", None),
    "10m": ("In 10 minutes", lambda now: now + timedelta(minutes=10)),
    "1h": ("In an hour", lambda now: now + timedelta(hours=1)),
    "9am": ("Tomorrow at 9", lambda now: scheduler.at_nine(now)),
}
# By message, what its first press came to: the work that ends in the line it is
# to be left with, and None once the line is there. They may press twice before
# the buttons are gone, or the line may not have got through.
_answered: dict[int, asyncio.Future | None] = {}
_MOST_ANSWERED = 1000
# What keeps the reminders, once there is one (install).
_keeper = None


class ReminderButton(discord.ui.DynamicItem[discord.ui.Button],
                     template=r"fritz:remind:(?P<answer>done|10m|1h|9am):(?P<asker>[0-9]{1,20})"):
    """One of them. A DynamicItem, as the relay's are and by the same rules
    (relay_router): it works on a reminder from before he was started anew."""

    def __init__(self, answer: str, asker: int) -> None:
        self.answer, self.asker = answer, asker
        label, again = _ANSWERS[answer]
        super().__init__(discord.ui.Button(
            label=label, style=discord.ButtonStyle.secondary if again else discord.ButtonStyle.success,
            custom_id=f"fritz:remind:{answer}:{asker}"))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(match["answer"], int(match["asker"]))

    async def callback(self, interaction: discord.Interaction) -> None:
        try:
            await self._pressed(interaction)
        except Exception as e:
            logger.warning("A press on a reminder wasn't answered: %s", type(e).__name__)

    async def _pressed(self, interaction) -> None:
        if interaction.user.id != self.asker:
            await say(interaction, NOT_YOURS, ephemeral=True)
            return
        # Before anything is done: a press that comes too late for Discord
        # fails here, and they are told so there. Else it would be put off
        # though it says it isn't.
        await interaction.response.defer()
        message = interaction.message
        if message.id not in _answered:
            _answered[message.id] = asyncio.ensure_future(run_blocking(self._answer, message.content, interaction.channel_id))
            if len(_answered) > _MOST_ANSWERED:
                del _answered[next(iter(_answered))]
        line = _answered[message.id]
        if line is None:
            return
        try:
            said = await asyncio.shield(line)
        except Exception as e:
            # Its name alone: the words are theirs.
            logger.warning("A reminder couldn't be put off: %s", type(e).__name__)
            if _answered.get(message.id) is line:
                del _answered[message.id]
            await say(interaction, NOT_KEPT, ephemeral=True)
            return
        await interaction.edit_original_response(content=said, view=None)
        if _answered.get(message.id) is line:
            _answered[message.id] = None        # nor are their words kept

    def _answer(self, posted: str, channel_id: int) -> str:
        """Do what the button says, to the reminder `posted` there. The line
        that is left. On a thread: fritz.db may be busy."""
        words = scheduler.words_of(posted, self.asker)
        line = " ".join(words.split())
        if len(line) > _MOST_SHOWN:
            line = line[:_MOST_SHOWN - 1].rstrip() + "…"
        again = _ANSWERS[self.answer][1]
        METRICS.increment(f"discord_reminders.{self.answer}")
        who = fritz_utils.resolve_identity(fritz_utils.canonical_user_id("discord", self.asker))
        bells.answered(who, words)
        if again is None:
            return DONE.format(seal=mark("done"), words=line)
        at = again(datetime.now(timezone.utc))
        # As his tool keeps one: under whom they are linked to.
        _keeper().schedule_once(channel_id, who, at, words, mention=self.asker)
        return PUT_OFF.format(seal=mark("bell"), when=discord.utils.format_dt(at, "f"), words=line)


def under(asker: int) -> discord.ui.View:
    """The buttons of a reminder that is for that account."""
    # Stopped before it is sent, as the relay's (relay_router.relay_view says why).
    view = discord.ui.View(timeout=None)
    for answer in _ANSWERS:
        view.add_item(ReminderButton(answer, asker))
    view.stop()
    return view


def install(client, keeper) -> None:
    """Before he logs in: a button pressed before then finds nobody. `keeper`
    gives the ScheduleManager, which is made later."""
    global _keeper
    _keeper = keeper
    client.add_dynamic_items(ReminderButton)
