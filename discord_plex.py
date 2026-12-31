"""His owner's films on Discord (plan 29, C2): /watch and its card, and /plex,
with which his owner says who may ask, and for what (plex_guests).

A card is for everybody in the channel and for good: what is under it is two
links, and one button that works once he is started anew. What Plex says of a
film goes on it as text alone, and nowhere near the model. That button tells
his owner of more than the others: how to show the film to them, and to call
them to it (discord_film_night).

A YouTube link in /watch is for anybody: nothing of his owner's is in it
(plan 28, F40).

Settings › Plex at the desk does most of the same: it asks here who is in his
servers (Servers, plex_desk).

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3

import discord

import discord_cards
import discord_here
import film_nights
import discord_seals
import discord_sign_in
import fritz_utils
import plex_client
import plex_desk
import plex_guests
import relay_format
from bot_adapters import fritz_error, why_not
from discord_answers import linked, say
from discord_cards import Card, Picture
from discord_seals import dressed
from observability import METRICS

logger = logging.getLogger(__name__)

_NOBODY = discord.AllowedMentions.none()
# How much of what a film is about goes on its card.
_ABOUT_CHARS = 420
# Of those named, and of the libraries, how many are written out.
_NAMES, _LIBRARIES = 40, 12
# How long somebody who types is kept waiting for titles, of Discord's three
# seconds, and how many may be looked for at once: one goes on in its thread
# after nobody waits for it any more.
_TYPES_S, _AT_ONCE, _MOST_OFFERED = 2.0, 4, 20
# What a title that was chosen from those is sent as. Nobody types it.
_CHOSEN = re.compile(r"plex:([0-9]{1,18})")
_LINK = re.compile(r"\s*https?://", re.IGNORECASE)
# A video's own number in any address of YouTube's that has one.
_YOUTUBE = re.compile(r"\s*(?:https?://)?(?:(?:(?:www|m|music)\.)?youtube\.com/(?:watch/?\?(?:[^#\s]*&)?v=|shorts/|live/|embed/)|youtu\.be/)"
                      r"([a-z0-9_-]{11})(?![a-z0-9_-])", re.IGNORECASE)
# Discord's own Watch Together, which plays YouTube's: a link to it needs no
# permission, never runs out, and lets nobody into a server.
WATCH_TOGETHER = "https://discord.com/activities/880218394199220334"

NOT_NAMED = "The films here are by invitation, and you aren't on the list for this server. Ask {whom}."
NOT_HERE = "The films I know of are my owner's, and I haven't been told to show them here. Ask {whom}."
NO_LINKS = "Of links I know what to do with a YouTube video's alone. Give me that, or a title, and I look for it in the Plex library here."
FROM_YOUTUBE = ("📺 {url}\nTo watch it together, sit in a voice channel, press *Watch Together* and paste the link in there:\n```\n{url}\n```")
NOTHING_THERE = ("Nothing in the library here answers to “{words}”. The beginning of a word finds it, and a misspelling doesn't.")
WHICH = "More than one answers to that. Choose yours from the list as you type:\n{titles}"
HERE_IT_IS = "Here it is."
FOR_WHOM = "Open in Plex is for those my owner shares the library with"

PUT_RIGHT = "That is for {whom} to put right."

OWNERS_ALONE = "That is for my owner alone."
NO_BOTS = "That one is a bot, and watches nothing."
YOURS_ANYWAY = "You may ask anywhere: you need no naming."
NOW_NAMED = "{who} may ask for films here now."
NAMED_ALREADY = "{who} was on the list already."
STRUCK = "{who} is off the list."
NOT_ON_IT = "{who} wasn't on the list."
OUT_OF_IT = " The evening at the cinema is shut to them as well."
STILL_ON = " The evening at the cinema goes on, for those who were asked to it: its card ends it."
OFF = "Films are switched off in this server: nobody but you can ask for one. `/plex here` switches them on."
KEPT = " The list, of {many}, is kept for then."
FOR_ALL = "Everybody in this server may ask for films."
FOR_THOSE = "In this server {many} may ask for films, and you: {who}."
FOR_NOBODY = "Films are switched on in this server, and nobody but you is named yet. `/plex allow` names somebody."
SHOWS = "Out of your libraries I show {names}."
SHOWS_NONE = "I show none of your libraries yet. `/plex libraries` is where you tick them."
CANT_TELL = "Which libraries I show I can't tell just now: {why}"
TICK = ("Which of your libraries may I show? Whoever may ask sees what is in those, and each card is there for everybody in its "
        "channel.")
NO_LIBRARIES = "Plex has no library of films or shows here yet. Add one in Plex, and use this again."
TICKED = "I show {names}."
TICKED_NONE = "I show none of them."

# How it goes in Plex itself, for whoever presses. By Plex's own page on it.
TOGETHER = (
    "**Watching it together, in Plex itself**\n"
    "1. Everybody needs a Plex account, which is free, and has to have this library shared with them. {whom} does that in "
    "Plex, by the name or address of the account.\n"
    "2. Whoever begins has to be friends with all the others in Plex. They open the title there, and in its **⋯** menu choose "
    "**Watch Together**, and then who is to come.\n"
    "3. The others find it on Plex's **Home**, in the row **Watch Together**, and press **Join**. On a phone Plex tells them.\n"
    "4. Begin once all are there: Plex lets nobody in after that. Then a pause of anybody's is everybody's.")


def _owner() -> str:
    """His owner, as a message names them: it calls nobody. ROOT_USER may be
    their name on the web or at a desk: then it is the first Discord account
    that IDENTITY_LINKS has as them."""
    theirs = [one for one, whose in fritz_utils.IDENTITY_LINKS.items() if whose == fritz_utils.ROOT_USER]
    for account in (fritz_utils.ROOT_USER, *theirs):
        platform, number = fritz_utils.split_user_id(account)
        if platform == "discord" and number.isdigit():
            return f"<@{number}>"
    return "whoever runs me"


def _account(user) -> str:
    return fritz_utils.canonical_user_id("discord", user.id)


def _why(e: plex_client.PlexError, user) -> str:
    """What is wrong with Plex, for whoever asked: his owner hears what to do
    about it, anybody else who can."""
    cure = e.cure if plex_guests.is_owner(_account(user)) else PUT_RIGHT.format(whom=_owner()) if e.cure else ""
    return f"{e} {cure}".rstrip()


async def invited(user_id: str, guild_id: int | None) -> bool:
    """Whether that account may ask for films where it is. One small read of
    fritz.db, off the loop as that may be busy, and never an error: nobody is
    asked in by a fault."""
    if not fritz_utils.PLEX_ENABLED:
        return False
    try:
        return await asyncio.to_thread(plex_guests.may_ask, user_id, guild_id)
    except (OSError, sqlite3.Error) as e:
        logger.warning("who may ask for films can't be told: %s", type(e).__name__)
        return False


# What his owner is told beside that, and given to press: discord_film_night's,
# and in a message of its own discord_cinema's, or a word with nothing to
# press. Each has the press, put off, and the film's key.
for_his_owner = at_the_cinema = None


# --- What Plex says, made fit for a message -------------------------------------


def _said(text: str, most: int) -> str:
    """Somebody else's text, cut at a word: in one line, no mention in it, no
    link and no markdown."""
    if len(text) > most:
        text = text[:most].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"
    return relay_format.inert(text).replace("://", ":\u200b//")


def in_a_message(name: str) -> str:
    """A title's name, as his messages have it."""
    return _said(name, 200)


def name_of(title: plex_client.Title) -> str:
    """Its name in full, so."""
    return in_a_message(plex_guests.called(title))


def card(title: plex_client.Title, poster: bytes | None, now: str = "") -> Card:
    """Its card, with a word first of what is happening `now` with it."""
    parts = [*filter(None, [now]), " · ".join(relay_format.inert(one) for one in plex_guests.facts(title))]
    if title.about:
        parts.append(_said(title.about, _ABOUT_CHARS))
    return Card("library", name_of(title), tuple(parts), FOR_WHOM,
                Picture("poster.jpg", poster, f"The poster of {title.name}") if poster else None)


def in_plex(title: plex_client.Title, server: str) -> str:
    """Where Plex's own page opens it, for an account that has the library."""
    return f"https://app.plex.tv/desktop/#!/server/{server}/details?key=%2Flibrary%2Fmetadata%2F{title.key}"


def on_its_page(title: plex_client.Title) -> str | None:
    """Its page in Plex's catalogue, which anybody can open."""
    kind = {"film": "movie", "show": "show"}.get(title.kind)
    return f"https://watch.plex.tv/{kind}/{title.page}" if kind and re.fullmatch(r"[a-z0-9-]{1,120}", title.page) else None


# --- The card -------------------------------------------------------------------


class TogetherButton(discord.ui.DynamicItem[discord.ui.Button], template=r"fritz:plex:together:(?P<key>\d{1,18})"):
    """[Watch together]: how that is done, for whoever pressed alone."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(discord.ui.Button(label="Watch together", custom_id=f"fritz:plex:together:{key}"))

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(match["key"])

    async def callback(self, interaction: discord.Interaction) -> None:
        METRICS.increment("discord_plex.together")
        said = TOGETHER.format(whom=_owner())
        if for_his_owner is None or interaction.guild is None or not plex_guests.is_owner(_account(interaction.user)):
            await interaction.response.send_message(said, ephemeral=True, allowed_mentions=_NOBODY)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        more, view = await for_his_owner(interaction, self.key)
        cinema, its = await at_the_cinema(interaction, self.key) if at_the_cinema else ("", None)
        more = "\n\n".join(filter(None, (said, more, "" if its else cinema)))
        await say(interaction, more, ephemeral=True, allowed_mentions=_NOBODY, **({"view": view} if view else {}))
        if its:
            its.message = await say(interaction, cinema, ephemeral=True, allowed_mentions=_NOBODY, view=its)


def _under(title: plex_client.Title, server: str, join: str | None) -> list[discord.ui.Item]:
    page = on_its_page(title)
    return [*([discord.ui.Button(label="Join", url=join)] if join else []),
            discord.ui.Button(label="Open in Plex", url=in_plex(title, server)),
            *([discord.ui.Button(label="Plex's page on it", url=page)] if page else []), TogetherButton(title.key)]


def under(shown: Card | None, title: plex_client.Title, server: str, join: str | None = None) -> discord.ui.LayoutView | discord.ui.View:
    """The card with what is under it, or that alone, for its words. `join` is
    the voice channel it is shown in."""
    view = discord.ui.LayoutView(timeout=None) if shown else discord.ui.View(timeout=None)
    if shown:
        box = shown.box()
        box.add_item(discord.ui.ActionRow(*_under(title, server, join)))
        view.add_item(box)
    else:
        for item in _under(title, server, join):
            view.add_item(item)
    # Before it is sent, as the relay's (relay_router.relay_view says why).
    view.stop()
    return view


def as_message(guild: discord.Guild, channel, film: tuple, now: str, join: str | None, in_words: bool) -> dict:
    """A film's card with a word of what is happening, as a message of his is
    changed to it: without its poster where he may put none up."""
    title, server, poster = film
    if not (isinstance(channel, (discord.abc.GuildChannel, discord.Thread)) and discord_here.may(guild.me, channel).attach_files):
        poster = None
    shown = card(title, poster, dressed(now) if now else "")
    file = shown.file()
    return {"view": under(None if in_words else shown, title, server, join), "attachments": [file] if file else [],
            "allowed_mentions": _NOBODY, **({"content": shown.in_words()} if in_words else {})}


async def redraw(client, at, film: tuple, now: str, join: str | None = None) -> None:
    """The card of a Showing or an Evening, by his own right to change it, with
    what is happening."""
    guild = client.get_guild(at.guild)
    there = guild and guild.get_channel_or_thread(at.channel)
    message = client.get_partial_messageable(at.channel, guild_id=at.guild).get_partial_message(at.card)
    await discord_seals.sent(lambda: message.edit(**as_message(guild, there, film, now, join, at.in_words)))


async def _put_up(interaction: discord.Interaction, title: plex_client.Title, server: str, poster: bytes | None) -> None:
    """For everybody there, as a card, or in words where Discord refuses it."""
    shown = card(title, poster)
    try:
        await discord_seals.sent(lambda: say(interaction, None, view=under(shown, title, server), ephemeral=False,
                                             file=shown.file(), allowed_mentions=_NOBODY))
    except discord.HTTPException as e:
        if e.status != 400:
            raise
        logger.warning("Discord refused a film's card (%s): it goes up in words.", e.code)
        await discord_seals.sent(lambda: say(interaction, shown.in_words(), view=under(None, title, server),
                                             ephemeral=False, file=shown.file(), allowed_mentions=_NOBODY))


# --- /watch ---------------------------------------------------------------------


_looking = 0


async def offered(user_id: str, guild_id: int | None, words: str) -> list[discord.app_commands.Choice[str]]:
    """Titles for what has been typed so far, for those who may ask: nothing
    at all where that takes too long, or goes wrong. A key that was pasted
    goes no further, as in the command itself."""
    global _looking
    if not words.strip() or fritz_utils.secret_shaped(words) or not await invited(user_id, guild_id) or _looking >= _AT_ONCE:
        return []
    _looking += 1
    task = asyncio.ensure_future(asyncio.to_thread(plex_guests.find, words, _MOST_OFFERED))

    def done(one: asyncio.Future) -> None:
        global _looking
        _looking -= 1
        if not one.cancelled() and (e := one.exception()) and not isinstance(e, plex_client.PlexError):
            logger.warning("titles couldn't be offered: %s", type(e).__name__)
    task.add_done_callback(done)
    if not (await asyncio.wait({task}, timeout=_TYPES_S))[0] or task.exception():
        return []
    return [discord.app_commands.Choice(name=_in_a_list(one), value=f"plex:{one.key}") for one in task.result()]


def _in_a_list(title: plex_client.Title) -> str:
    facts = " · ".join(["", *plex_guests.facts(title)[:2]])
    return relay_format.plain(plex_guests.called(title))[:100 - len(facts)] + facts


def _looked_up(words: str) -> tuple[plex_client.Title, str, bytes | None] | str:
    """The title meant, its server and its poster; or why there is none."""
    if chosen := _CHOSEN.fullmatch(words.strip()):
        key = chosen[1]
    else:
        meant = plex_guests.meant(words, _MOST_OFFERED)
        if not meant:
            return NOTHING_THERE.format(words=_said(words, 100))
        if len(meant) > 1:
            return WHICH.format(titles="\n".join(f"- {_said(_in_a_list(one), 100)}" for one in meant[:8]))
        key = meant[0].key
    return looked_at(key)


def looked_at(key: str) -> tuple[plex_client.Title, str, bytes | None]:
    """That title, its server and its poster, if there is one. It blocks."""
    title, server = plex_guests.look(key)
    try:
        poster = plex_client.poster(title)
    except plex_client.PlexError as e:
        logger.info("a film's card goes without its poster: %s", type(e).__name__)
        poster = None
    return title, server, poster


async def _from_youtube(interaction: discord.Interaction, video: str) -> None:
    """Its link, with a button that opens where it can be pasted. Discord shows
    the video under it. Its own address, without what the one given had to say
    of who shared it."""
    METRICS.increment("discord_plex.youtube")
    view = discord.ui.View(timeout=None)
    view.add_item(discord.ui.Button(label="Watch Together", url=WATCH_TOGETHER))
    view.stop()
    await interaction.response.send_message(FROM_YOUTUBE.format(url=f"https://www.youtube.com/watch?v={video}"), view=view)


async def watch(interaction: discord.Interaction, words: str) -> None:
    if video := _YOUTUBE.match(words):
        await _from_youtube(interaction, video[1])
        return
    if _LINK.match(words):
        await interaction.response.send_message(NO_LINKS, ephemeral=True)
        return
    in_a_room = interaction.guild_id is not None
    if not await invited(_account(interaction.user), interaction.guild_id):
        there = in_a_room and await asyncio.to_thread(plex_guests.place, interaction.guild_id) != "off"
        await interaction.response.send_message((NOT_NAMED if there else NOT_HERE).format(whom=_owner()), ephemeral=True,
                                                allowed_mentions=_NOBODY)
        return
    # For them alone until there is something to show: what isn't there is
    # nobody else's to read.
    await interaction.response.defer(ephemeral=in_a_room, thinking=True)
    try:
        found = await asyncio.to_thread(_looked_up, words)
    except plex_client.PlexError as e:
        found = linked(_why(e, interaction.user))
    if isinstance(found, str):
        await say(interaction, found, ephemeral=in_a_room, allowed_mentions=_NOBODY)
        return
    if in_a_room:
        # It has to be answered there, or the card would be.
        await say(interaction, HERE_IT_IS, ephemeral=True)
    await _put_up(interaction, *found)
    if in_a_room:
        with contextlib.suppress(discord.HTTPException):
            await interaction.delete_original_response()


# --- /plex ----------------------------------------------------------------------


async def owners(interaction: discord.Interaction) -> bool:
    """Whether his owner asks, who is then answered in a moment, alone: what
    changes is written after that, as fritz.db may be busy for longer than
    Discord waits. Anybody else is told that it isn't theirs."""
    if plex_guests.is_owner(_account(interaction.user)):
        await interaction.response.defer(ephemeral=True, thinking=True)
        return True
    await interaction.response.send_message(OWNERS_ALONE, ephemeral=True)
    return False


def _many(count: int) -> str:
    return "one person" if count == 1 else f"{count} people"


def _who_may(guild_id: int) -> str:
    place, named = plex_guests.place(guild_id), plex_guests.named(guild_id)
    if place == "off":
        on = any(one.guild == guild_id for one in film_nights.evenings())
        return OFF + (KEPT.format(many=_many(len(named))) if named else "") + (STILL_ON if on else "")
    if place == "everyone":
        return FOR_ALL
    if not named:
        return FOR_NOBODY
    return FOR_THOSE.format(many=_many(len(named)), who=_these([f"<@{one.removeprefix('discord-')}>" for one in named], _NAMES))


def _these(all_of_them: list[str], most: int) -> str:
    return ", ".join(all_of_them[:most]) + (f" and {len(all_of_them) - most} more" if len(all_of_them) > most else "")


def _shown(libraries: list[plex_client.Library]) -> str:
    return _these([f"**{_said(one.name, 60)}**" for one in libraries], _LIBRARIES)


def _what_there_is() -> tuple[str, list[plex_client.Library], set[str]]:
    """The Plex server's number, its libraries of films and shows, and which
    of them are ticked."""
    server = plex_client.server().id
    return server, [one for one in plex_client.libraries() if one.kind in ("films", "shows")], plex_guests.ticked(server)


def _which() -> str:
    try:
        _, libraries, ticked = _what_there_is()
    except plex_client.PlexError as e:
        return CANT_TELL.format(why=f"{e} {e.cure}".rstrip())
    shown = [one for one in libraries if one.key in ticked]
    return SHOWS.format(names=_shown(shown)) if shown else SHOWS_NONE


async def stands(interaction: discord.Interaction, first: str = "") -> None:
    """How it is here now, for his owner alone: after a word of what changed."""
    who, which = await asyncio.to_thread(lambda: (_who_may(interaction.guild_id), _which()))
    await say(interaction, "\n".join(filter(None, (first, linked(who), linked(which)))), ephemeral=True, allowed_mentions=_NOBODY)


async def allow(interaction: discord.Interaction, member: discord.Member) -> None:
    if member.bot or plex_guests.is_owner(_account(member)):
        await say(interaction, NO_BOTS if member.bot else YOURS_ANYWAY, ephemeral=True)
        return
    new = await asyncio.to_thread(plex_guests.name, interaction.guild_id, _account(member))
    await stands(interaction, (NOW_NAMED if new else NAMED_ALREADY).format(who=member.mention))


async def remove(interaction: discord.Interaction, user: discord.User) -> None:
    gone = await asyncio.to_thread(plex_guests.strike, interaction.guild_id, _account(user))
    out = await asyncio.to_thread(film_nights.uninvite, interaction.guild_id, _account(user))
    await stands(interaction, (STRUCK if gone else NOT_ON_IT).format(who=user.mention) + (OUT_OF_IT if out else ""))


class _Libraries(discord.ui.View):
    """Which of them he may show, for his owner to tick."""

    def __init__(self, server: str, libraries: list[plex_client.Library], ticked: set[str]) -> None:
        super().__init__(timeout=discord_cards.LASTS_S)
        # A menu holds so many. What is ticked of any others stays so.
        self.server, self.libraries, others = server, libraries[:25], libraries[25:]
        self.kept = {one.key for one in others if one.key in ticked}
        self.choose = discord.ui.Select(
            placeholder="None of them", min_values=0, max_values=len(self.libraries),
            options=[discord.SelectOption(label=one.name[:100] or one.key, value=one.key, description=one.kind, default=one.key in ticked)
                     for one in self.libraries])
        self.choose.callback = self.chosen
        self.add_item(self.choose)

    async def chosen(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        now = set(self.choose.values)
        await asyncio.to_thread(plex_guests.tick, self.server, now | self.kept)
        shown = [one for one in self.libraries if one.key in now]
        for option in self.choose.options:
            option.default = option.value in now
        said = TICKED.format(names=_shown(shown)) if shown else TICKED_NONE
        await interaction.edit_original_response(content=f"{TICK}\n{said}", view=self)

    async def on_error(self, interaction: discord.Interaction, error: Exception, item) -> None:
        with contextlib.suppress(discord.HTTPException):
            await say(interaction, fritz_error("discord_commands.plex", error, note=why_not(error)), ephemeral=True)


async def libraries(interaction: discord.Interaction) -> None:
    try:
        server, there, ticked = await asyncio.to_thread(_what_there_is)
    except plex_client.PlexError as e:
        await say(interaction, _why(e, interaction.user), ephemeral=True)
        return
    if not there:
        await say(interaction, NO_LIBRARIES, ephemeral=True)
        return
    await say(interaction, TICK, ephemeral=True, view=_Libraries(server, there, ticked))


# --- Settings › Plex ------------------------------------------------------------

# How long Discord may take to say who is there, and how many of those whose name
# begins so are offered.
_LOOKS_S, _MOST_FOUND = 8.0, 10


def _plain(name: str) -> str:
    """Somebody's own name for themselves, for a page: in one line, and nothing
    in it that turns the line round."""
    return " ".join("".join(c if c.isprintable() else " " for c in name).split())[:80]


class Servers:
    """His servers and who is in them, for plex_desk, which asks from a thread
    of its own. He isn't told who is in a server by himself (the intent for that
    is one he goes without): Discord is asked for those named, or for those whose
    name begins so."""

    def __init__(self, client) -> None:
        self._client, self._loop = client, asyncio.get_running_loop()

    def _said(self, asked):
        return asyncio.run_coroutine_threadsafe(asked, self._loop).result(_LOOKS_S + 2)

    def names(self) -> list[tuple[int, str]]:
        async def all_of_them() -> list[tuple[int, str]]:
            return sorted(((guild.id, _plain(guild.name)) for guild in self._client.guilds), key=lambda one: one[1].casefold())
        return self._said(all_of_them())

    async def _members(self, guild_id: int, **asked) -> list[discord.Member] | None:
        guild = self._client.get_guild(guild_id)
        try:
            return None if guild is None else await asyncio.wait_for(guild.query_members(cache=False, **asked), _LOOKS_S)
        except (OSError, asyncio.TimeoutError, RuntimeError, discord.DiscordException) as e:      # RuntimeError: no connection just now
            logger.warning("who is in a server couldn't be asked: %s", type(e).__name__)
            return None

    def people(self, accounts: dict[int, list[str]]) -> dict[tuple[int, str], tuple[str, str]]:
        async def all_of_them() -> dict[tuple[int, str], tuple[str, str]]:
            # A hundred at most are answered at a time, and no list here is near that.
            found = await asyncio.gather(*(
                self._members(guild_id, user_ids=[int(fritz_utils.split_user_id(one)[1]) for one in those][:100], limit=100)
                for guild_id, those in accounts.items()))
            return {(guild_id, _account(member)): (_plain(member.display_name), member.name)
                    for guild_id, members in zip(accounts, found) for member in members or []}
        return self._said(all_of_them())

    def find(self, guild_id: int, words: str) -> list[tuple[str, str, str]] | None:
        found = self._said(self._members(guild_id, query=words, limit=_MOST_FOUND))
        return found and [(_account(member), _plain(member.display_name), member.name) for member in found if not member.bot]

    def knows(self, address: str) -> bool | None:
        return self._said(discord_sign_in.knows(self._client, address))


def keep(client) -> None:
    """He has logged in (main_discord). Again at each login."""
    plex_desk.servers = plex_desk.servers or Servers(client)


def install(client) -> None:
    """Before he logs in: a button pressed before then finds nobody."""
    client.add_dynamic_items(TogetherButton)
