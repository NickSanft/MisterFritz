"""What his tools do in the server channel that a message to him was written
in (discord_polls, discord_events): they run on the thread of its turn, and
Discord is spoken to on his own loop.
"""
from __future__ import annotations

import asyncio
import logging

import discord

logger = logging.getLogger(__name__)

# How long a tool waits for Discord. What it asked for goes on without it.
TIMEOUT_S = 15.0

REFUSED = "FAILED: Discord wouldn't have it ({why})."
NO_WORD = ("FAILED: Discord hasn't answered yet, so I can't say whether it is done. Tell them to look at the channel, and "
           "don't try again.")
BROKE = "FAILED: something went wrong on my side, so I can't say whether it is done. Tell them to look at the channel."


def may(who, there: discord.abc.GuildChannel | discord.Thread) -> discord.Permissions:
    """What `who` may do `there`: nothing, for all he knows, in a thread whose
    channel he doesn't. A webhook, which can write to him, is no member."""
    try:
        return there.permissions_for(who) if isinstance(who, discord.Member) else discord.Permissions.none()
    except discord.ClientException:
        return discord.Permissions.none()


class Here:
    """Where `asked`, a message to him, was written. What a subclass has for
    his tools is for the thread the turn runs on: it waits for `loop`, his
    own."""

    def __init__(self, asked: discord.Message, loop: asyncio.AbstractEventLoop) -> None:
        self._asked, self._channel, self._loop = asked, asked.channel, loop

    def _wait_for(self, doing) -> str:
        try:
            return asyncio.run_coroutine_threadsafe(doing, self._loop).result(TIMEOUT_S)
        except TimeoutError:
            # It isn't cancelled: Discord may have it by then.
            logger.warning("Discord hasn't answered a tool of his in %g s", TIMEOUT_S)
            return NO_WORD
        except discord.HTTPException as e:
            logger.warning("Discord wouldn't have what a tool of his asked: %s %s", e.status, e.code)
            return REFUSED.format(why=e.text or e.status)
        except Exception as e:
            logger.warning("A tool of his failed on Discord: %s", type(e).__name__)
            return BROKE
