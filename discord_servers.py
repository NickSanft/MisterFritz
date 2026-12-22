"""Which servers he is in, and who can add him to one (plan 23, R6).

Anyone with a bot's id can add it to a server they manage while its *Public
Bot* setting is on, and there he answers whoever mentions him, on the owner's
own graphics card. So the log says when that setting is on, his owner is told
of a server he is added to, and with DISCORD_ALLOWED_GUILDS he leaves any
server that isn't in it.
"""

import asyncio
import logging

import aiohttp
import discord

import fritz_utils

logger = logging.getLogger(__name__)

PUBLIC = ("Anyone can add this bot to a server of theirs, and use him there: its Public Bot setting is on. "
          "It is under Bot, on the bot's page at https://discord.com/developers/applications.")
ADDED = "I have been added to a server, sir: **{name}**, {size}."
IF_NOT_YOU = (" If that wasn't your doing: anyone can add me while *Public Bot* is on, under *Bot* on my page at "
              "discord.com/developers/applications. With the numbers of your own servers in "
              "`DISCORD_ALLOWED_GUILDS`, in my settings, I leave any other.")
FOUND = ("I am in a server that isn't among those you allow me (`DISCORD_ALLOWED_GUILDS`), sir: **{name}**, {size}. "
         "I am leaving it.")
NONE_LISTED = ("None of the servers I am in is among those you allow me (`DISCORD_ALLOWED_GUILDS`), sir, so I take the list "
               "for a mistake and have left none. My log has their numbers.")
LEAVING = " It isn't among those you allow me (`DISCORD_ALLOWED_GUILDS`), so I am leaving it."

# What a message, or a goodbye, fails with when it is Discord's doing or the
# network's.
_AWAY = (OSError, aiohttp.ClientError, asyncio.TimeoutError, discord.DiscordException)

# The servers his owner was told of since he started: someone who adds him,
# takes him out and adds him again has him say it once. None is for the list.
_told: set[int | None] = set()


def is_public(client) -> bool:
    """Whether anyone can add him, as Discord said at his login."""
    return bool(client.application is not None and client.application.bot_public)


def warn_if_public(client) -> None:
    if is_public(client):
        logger.warning(PUBLIC)


def allowed(guild_id: int) -> bool:
    """With no list, any server is."""
    return not fritz_utils.DISCORD_ALLOWED_GUILDS or guild_id in fritz_utils.DISCORD_ALLOWED_GUILDS


async def joined(client, guild) -> None:
    """He was added to `guild`: his owner is told, and he leaves it if it is
    none of theirs."""
    logger.info("Added to the server %r (%s), of %s members", guild.name, guild.id, guild.member_count)
    stays = allowed(guild.id)
    text = ADDED
    if not stays:
        text += LEAVING
    elif is_public(client):
        text += IF_NOT_YOU
    await _tell_owner(client, guild.id, _of(guild, text))
    if not stays:
        await _leave(guild)


async def look(client) -> None:
    """The servers he is in, once he has logged in: named in the log, with
    the numbers the list takes, and those that aren't on it left. That is how
    he leaves one he was added to while he was off. A list with none of them
    on it is taken for a wrong one: he would be out of every server, and each
    would have to invite him again."""
    logger.info("In %d server(s): %s", len(client.guilds),
                ", ".join(f"{g.name!r} ({g.id})" for g in client.guilds) or "none")
    unlisted = [g for g in client.guilds if not allowed(g.id)]
    if unlisted and len(unlisted) == len(client.guilds):
        logger.error("No server he is in is in DISCORD_ALLOWED_GUILDS, so he leaves none: is a number in it wrong?")
        await _tell_owner(client, None, NONE_LISTED)
        return
    for guild in unlisted:
        await _tell_owner(client, guild.id, _of(guild, FOUND))
        await _leave(guild)


def _of(guild, text: str) -> str:
    """`text`, of this server. Its name is whatever its owner made it."""
    n = guild.member_count
    size = "of a size Discord doesn't say" if n is None else f"{n} member{'' if n == 1 else 's'}"
    return text.format(name=discord.utils.escape_markdown(guild.name or "one with no name"), size=size)


async def _tell_owner(client, about: int | None, text: str) -> None:
    """In a private message, once `about` each server. It never stops what
    comes after it: his owner may take none, and need not be on Discord."""
    if about in _told:
        return
    _told.add(about)
    platform, number = fritz_utils.split_user_id(fritz_utils.ROOT_USER)
    if platform != "discord" or not number.isdigit():
        logger.warning("ROOT_USER is no Discord account, so nobody is told of his servers")
        return
    try:
        owner = client.get_user(int(number)) or await client.fetch_user(int(number))
        await owner.send(text, suppress_embeds=True, allowed_mentions=discord.AllowedMentions.none())
    except _AWAY as e:
        logger.warning("His owner couldn't be told of the server %s: %s", about or "list", type(e).__name__)


async def _leave(guild) -> None:
    try:
        await guild.leave()
        logger.warning("Left the server %r (%s): it isn't in DISCORD_ALLOWED_GUILDS", guild.name, guild.id)
    except _AWAY as e:
        logger.error("Could not leave the server %s: %s", guild.id, type(e).__name__)
