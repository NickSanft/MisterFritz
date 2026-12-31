"""An evening at the cinema, from Discord (plans/29-plex-watch-together.md, C24).

His owner presses *Watch together* on a film's card, and beside the other ways
finds this one: whom to ask, **Make it ready**, and **Open the cinema**. He has
the film cut and the door opened, makes a private thread for those who are
asked, and puts the way in there. The card says that it is on, and by
invitation: the way itself is nowhere but in that thread. While it is on, his
owner finds there who is asked, who may pause the film, and **End the
evening**; it ends by itself after its hour, or half an hour after the last of
them has left the film.

What goes on is the cinema's to know (cinema_line), and film_nights keeps
where he said so. After a restart of either, he goes by what the cinema has: an
evening it doesn't know is over, and one that he doesn't is ended.

He calls people only where his owner pressed for it, only those they chose, and
each of them once. It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import threading
import time
from typing import Awaitable, Callable, Iterable

import discord

import cinema_films
import cinema_line
import discord_cards
import discord_film_night
import discord_here
import discord_plex
import discord_sign_in
import film_nights
import plex_client
import relay_format
from bot_adapters import fritz_error, why_not
from cinema_films import NotNow
from cinema_line import Away, No, Over, Shut
from discord_answers import say
from discord_film_night import them, to
from film_nights import Evening, Last
from observability import METRICS

logger = logging.getLogger(__name__)

# What there is where Discord says no, or isn't to be reached.
_UNDONE = discord_film_night._UNDONE
# How long the door may take: the first time a certificate is fetched for it.
DOOR_S = 150.0
# What is gone, or not his to change, won't be another time either.
_NEVER = (discord.NotFound, discord.Forbidden)
# How long until he says again what he couldn't.
AGAIN_S = 5 * 60.0

CLOSED = "**The cinema** isn't to be had now. {why} *I'll show it* goes without it."
ONE_IS_ON = "**{name}** is on there for this server, in {thread}. End that evening first."
OTHER = f"**The cinema, for you alone:** {ONE_IS_ON}"
YOURS = ("**The cinema, for you alone:** they watch in their browser, everybody's film in step, and need nothing but Discord. I open a "
         "private thread here for those you choose, with the way in. Discord's sign-in says who comes, and nobody else gets past the "
         "door.\n{film}")
HAS_IT = " It has the film already: {far}."
YOURS_NOW = ("**The cinema, for you alone:** it is on until {until} at the latest, in {thread}. Once the film has run, it ends by "
             "itself half an hour after everybody has left, or after the film's end. {came}")
CAME = ("Nobody has come in yet.", "One has come in.", "{many} have come in.")
READY = ("**It is being made ready:** {far}. It stays until it was shown, for three days at most, and only while the desktop app runs. "
         "Press again to see how far it is.")
READY_NOW = "**It is ready,** and stays so until it was shown: for three days at most, and only while the desktop app runs."
FINDING = "Looking the film up, and handing it to the cinema…"
OPENING = "The door is being opened. The first time, that takes a minute or two…"
NOT_YET = "**That didn't go.** {why}"
OPENED = "**It is on.** The way in is in {thread}, and I have called those you chose there."
OPENED_ALONE = "**It is on.** The way in is in {thread}. You are the only one asked so far: choose the others here."
NOT_ADDED = " Discord wouldn't have me add {who} there: they may not see this channel."
NOW_ASKED = "Those are asked now."
NO_THREAD_NOW = " Its thread is gone, though, and the way in with it: whoever hasn't come in yet can't. End it, and open it anew."
LIST_UNHEARD = " The cinema doesn't answer just now, though: it hears of this as soon as it does, and goes by the old list until then."
MORE_LATER = "*The evening at the cinema: to end it, or to ask others, press Watch together again under a film's card.*"
WHO_HOLDS = ("Now you alone can pause it, or go to another place in it.", "Now all of them can pause it, or go to another place in it.")
OVER_NOW = "**The evening is over.** {came}"
OVER_ALREADY = "That evening was over already."
UNHEARD = ("**The cinema doesn't answer,** so it may go on there. I have taken the way in away, and end it as soon as it answers. To end it "
           "at once, switch the cinema off in the desktop app, under Settings › Plex.")

ON_THE_CARD = "🎬 It is on at the cinema until {until} at the latest, by invitation: whoever is asked has the way in, in a thread of their own."
WAS_ON_THE_CARD = "🎬 It was on at the cinema, and is over."
IN_THE_THREAD = ("🎬 **{name}** is on at the cinema, until {until} at the latest. It plays in your browser, on a computer or a phone, and everybody's film "
                 "is in step. The door is open to those I have asked here and to nobody else, so Discord asks who you are first.")
ASKED_TOO = "🎬 You are asked to **{name}**, too. The way in is here: {post}"
WAS_IN_THE_THREAD = "🎬 **{name}** was on at the cinema, and is over."
WAY_IN = "To the cinema"

BEING_OPENED = "An evening is being opened in this server already."
NO_PLACE = "Its thread has to be a private one, which there is in an ordinary text channel: use /watch in one."
I_LACK = "For its private thread my role lacks {lacks} in {place}."
NO_WAY_BACK = ("Discord doesn't know its door yet. On my application's page at discord.com/developers/applications, under OAuth2, switch "
               "*Public Client* on and add {address} to the *Redirects*. Save it there, and press again.")
NO_DOOR = "Its door doesn't open. {why}"
NO_WHY = "The desktop app says why, under Settings › Plex."
GONE = "The cinema went while I was opening it. Try again in a minute."
NO_THREAD = "I couldn't make its thread: {why}"
ENDED_MEANWHILE = "The evening was ended before it began."
BUSY = "I couldn't write down what I keep of it. Try again in a moment."


def _hour(at: float) -> str:
    return f"<t:{int(at)}:t>"


def _came(many: int | None) -> str:
    return "" if many is None else CAME[min(many, 2)].format(many=many)


def _place(channel) -> discord.TextChannel | None:
    """Where there can be a private thread for a card in that channel."""
    channel = channel.parent if isinstance(channel, discord.Thread) else channel
    return channel if isinstance(channel, discord.TextChannel) and not channel.is_news() else None


def _lacks(guild: discord.Guild, place: discord.TextChannel) -> str:
    may = discord_here.may(guild.me, place)
    return " and ".join(name for name, has in (
        ("View Channel", may.view_channel), ("Create Private Threads", may.create_private_threads),
        ("Send Messages in Threads", may.send_messages_in_threads)) if not has)


class Evenings:
    """Those that are on, a server's one at a time. On Discord's loop."""

    def __init__(self) -> None:
        self._client, self._loop = None, None
        self._opening: set[int] = set()         # the servers for which one is being opened
        # The film of each, by its room, so that its card can be changed while
        # Plex is away.
        self._films: dict[str, tuple] = {}
        self._seen_to: set[asyncio.Future] = set()
        # Who may come is read, written down and told to the cinema by one at a
        # time: the last word there is the last that was written.
        self._listing = asyncio.Lock()
        # He looks what is open; and was asked to while he did, or while one
        # was being opened.
        self._looking = self._again = self._put_off = False
        self._later: asyncio.TimerHandle | None = None      # when what couldn't be said is said again

    def keep(self, client) -> None:
        """From every login on. Waited for by nothing."""
        self._client, self._loop = client, asyncio.get_running_loop()
        cinema_line.heard = lambda over: self._soon(self.over, over)
        cinema_line.looked = lambda: self._soon(self.look)
        film_nights.struck = lambda who: self._soon(self._struck, who)
        cinema_line.on_discord(str(client.application_id))
        self._soon(self.look)
        self._soon(self._say_it_again)

    def _soon(self, do: Callable[..., Awaitable[None]], *what) -> None:
        """From any thread."""
        async def done() -> None:
            try:
                await do(*what)
            except Exception:
                logger.warning("An evening at the cinema couldn't be seen to", exc_info=True)

        def begun() -> None:
            task = self._loop.create_task(done(), name="The cinema's evenings")
            self._seen_to.add(task)
            task.add_done_callback(self._seen_to.discard)
        with contextlib.suppress(RuntimeError):     # he is going, and his loop has closed
            self._loop.call_soon_threadsafe(begun)

    # ── What is on ──────────────────────────────────────────────────────────

    async def at(self, guild: int) -> Evening | None:
        """The one that is on in that server. One past its hour is over,
        whether or not the cinema was there to say so."""
        for evening in await asyncio.to_thread(film_nights.evenings):
            if evening.guild == guild:
                if evening.until <= time.time():
                    await self.over(Over(evening.room, "lost"))
                elif evening.post or guild in self._opening:
                    return evening
                else:                           # it never came to be, and couldn't be undone then
                    await self.end(evening)
        return None

    def opening(self, guild: int) -> bool:
        return guild in self._opening

    async def look(self) -> None:
        """At his login, and whenever he has a new line to the cinema: what is
        open there, by its own word, and what he keeps come to the same."""
        # Asking may take a new line, of which he hears here again.
        self._again = True
        if self._looking:
            return
        self._looking = True
        try:
            for _ in range(2):
                if not self._again:
                    break
                self._again = False
                await self._compare()
        finally:
            self._looking = False

    async def _compare(self) -> None:
        there = cinema_line.cinema()
        if there is None:
            return                              # the desktop app tells him of it, and then he looks
        # What is opened or ended while he asks is neither lost nor unknown.
        before = {evening.room for evening in await asyncio.to_thread(film_nights.evenings)}
        try:
            open_there = {room.id for room in (await asyncio.to_thread(there.how)).rooms}
        except (Away, No):
            return
        opening = set(self._opening)
        his = await asyncio.to_thread(film_nights.evenings)
        opening |= self._opening
        for evening in his:
            if evening.guild in opening:
                continue
            if evening.room not in open_there and evening.room in before:
                await self.over(Over(evening.room, "lost"))
            elif evening.room in open_there and not evening.post:
                logger.info("An evening at the cinema was never quite opened: it is ended.")
                await self.end(evening)
            elif evening.room in open_there:
                with contextlib.suppress(Away, No):
                    await self._told_again(there, evening.room)
        if opening:
            self._put_off = True                # one of them may be that one
            return
        for room in open_there - {evening.room for evening in his}:
            logger.info("The cinema has an evening open that he knows nothing of: it is ended.")
            with contextlib.suppress(Away, No):
                await asyncio.to_thread(there.end, room)

    async def _told_again(self, there: cinema_line.Cinema, room: str) -> None:
        """The cinema has the list that is written down: it may have been away
        when that changed."""
        async with self._listing:
            for evening in await asyncio.to_thread(film_nights.evenings):
                if evening.room == room:
                    await asyncio.to_thread(there.name, room, self._people(evening), self._hosts(evening))

    async def _struck(self, who: int) -> None:
        """Somebody had themselves forgotten, or is off a server's list. They
        may come to no evening there any more, and one that they opened is
        over."""
        while self._opening:                    # with a list from before
            await asyncio.sleep(1)
        for evening in await asyncio.to_thread(film_nights.evenings):
            if not evening.host:
                await self.end(evening)
                continue
            if who in self._people(evening):    # another server's
                continue
            if there := cinema_line.cinema():
                with contextlib.suppress(Away, No):
                    await self._told_again(there, evening.room)
            with contextlib.suppress(*_UNDONE):
                if thread := await self._thread_of(evening):
                    await thread.remove_user(discord.Object(who))

    async def over(self, over: Over) -> None:
        """An evening has ended, whoever ended it."""
        evening = await asyncio.to_thread(film_nights.off, over.room, Last(int(time.time()), over.came, over.served))
        if evening is not None and not await self._says_it_is_over(evening):
            await asyncio.to_thread(film_nights.unsaid, evening)
            self._say_it_later()

    async def _says_it_is_over(self, evening: Evening) -> bool:
        """Its card and its thread. Whether that is done with."""
        # Another may have been opened from the same card by now, or its film
        # is shown on a screen; and one that never quite opened isn't on it.
        others = {(one.channel, one.card) for one in await asyncio.to_thread(film_nights.evenings)}
        others |= {(evening.channel, evening.card)} if discord_film_night.EVENINGS.shown(evening.guild, evening.card) else set()
        drawn = not evening.post or (evening.channel, evening.card) in others or await self._draw(evening, WAS_ON_THE_CARD)
        done = (not evening.thread or await self._close(evening)) and drawn
        if done:
            self._films.pop(evening.room, None)
        return done

    def _say_it_later(self) -> None:
        if self._later is not None:
            self._later.cancel()
        self._later = self._loop.call_later(AGAIN_S, lambda: self._soon(self._say_it_again))

    async def _say_it_again(self) -> None:
        """Of those that are over, and whose card or thread couldn't say so:
        Discord or Plex was away. For a day."""
        left = False
        for evening in await asyncio.to_thread(film_nights.still_unsaid):
            if evening.until + 24 * 60 * 60 < time.time() or await self._says_it_is_over(evening):
                await asyncio.to_thread(film_nights.now_said, evening.room)
            else:
                left = True
        if left:
            self._say_it_later()

    async def _draw(self, evening: Evening, now: str) -> bool:
        """The card, with what is happening. Whether that is done with: it says
        so, or never can."""
        try:
            film = self._films.get(evening.room) or await asyncio.to_thread(discord_plex.looked_at, evening.film)
            await discord_plex.redraw(self._client, evening, film, now)
        except (*_UNDONE, plex_client.PlexError) as e:
            logger.warning("A film's card couldn't say how it stands at the cinema: %s", type(e).__name__)
            return isinstance(e, _NEVER)
        return True

    async def _thread_of(self, evening: Evening) -> discord.Thread | None:
        guild = self._client.get_guild(evening.guild)
        if guild is None:
            return None
        thread = guild.get_thread(evening.thread) or await guild.fetch_channel(evening.thread)
        return thread if isinstance(thread, discord.Thread) else None

    async def _close(self, evening: Evening) -> bool:
        """Its thread: the way in is taken away, and it is put by. Whether that
        is done with."""
        try:
            thread = await self._thread_of(evening)
            if thread is None:
                return True
            if evening.post:
                await thread.get_partial_message(evening.post).edit(
                    content=WAS_IN_THE_THREAD.format(name=discord_plex.in_a_message(evening.name)), view=None,
                    allowed_mentions=discord.AllowedMentions.none())
            his = discord_here.may(thread.guild.me, thread).manage_threads
            if his and not evening.post:        # what he said there, if he did, says that it is on
                await thread.delete()
                return True
            await thread.edit(archived=True, **({"locked": True} if his else {}))
        except _UNDONE as e:
            logger.info("The thread of an evening stays as it was: %s", type(e).__name__)
            return isinstance(e, _NEVER)
        return True

    # ── Opening one ─────────────────────────────────────────────────────────

    async def open(self, at: Evening, place: discord.TextChannel, step: Callable[[str], Awaitable[None]]) -> tuple[Evening, list[int]]:
        """The evening `at` comes to, and whom Discord wouldn't have in its
        thread. `step` hears what he is at. NotNow, and nothing is left open,
        where it doesn't go."""
        if at.guild in self._opening:
            raise NotNow(BEING_OPENED)
        try:
            # Its panel may be an old one.
            other = await self.at(at.guild)
        except sqlite3.Error as e:
            raise NotNow(BUSY) from e
        if at.guild in self._opening:
            raise NotNow(BEING_OPENED)
        if other:
            raise NotNow(ONE_IS_ON.format(name=discord_plex.in_a_message(other.name), thread=f"<#{other.thread}>"))
        self._opening.add(at.guild)
        try:
            return await self._opened(at, place, step)
        except sqlite3.Error as e:
            raise NotNow(BUSY) from e
        finally:
            self._opening.discard(at.guild)
            if self._put_off:
                self._put_off = False
                self._soon(self.look)

    async def _opened(self, at, place, step) -> tuple[Evening, list[int]]:
        here = cinema_line.here()
        if here and here.address and await discord_sign_in.knows(self._client, here.address) is False:
            raise NotNow(NO_WAY_BACK.format(address=f"`{here.address}{discord_sign_in.BACK}`"))
        await step(FINDING)
        try:
            film = await asyncio.to_thread(discord_plex.looked_at, at.film)
        except plex_client.PlexError as e:
            raise NotNow(f"{e} {e.cure}".rstrip()) from e
        room, link = await asyncio.to_thread(cinema_films.opened, at.film, self._people(at), self._hosts(at), film[2])
        at, thread = at._replace(room=room.id, until=int(room.until)), None
        self._films[at.room] = film
        given_up = threading.Event()
        try:
            await asyncio.to_thread(film_nights.on, at)
            await step(OPENING)
            if not await asyncio.to_thread(cinema_line.opens, at.room, DOOR_S, lambda: not given_up.is_set()):
                raise NotNow(ENDED_MEANWHILE)
            thread = await place.create_thread(
                name=f"🎬 {relay_format.plain(at.name)}"[:100], type=discord.ChannelType.private_thread, auto_archive_duration=1440,
                # Whoever is let in by another guest finds the door shut: it
                # goes by the list. Where he may, he spares them that.
                invitable=not discord_here.may(place.guild.me, place).manage_threads)
            at = at._replace(thread=thread.id)
            if not await asyncio.to_thread(film_nights.posted, at):
                raise NotNow(ENDED_MEANWHILE)
            missing = await self._add(thread, self._people(at))
            called = [who for who in self._people(at) if who not in missing]
            view = discord.ui.View(timeout=None)
            view.add_item(discord.ui.Button(label=WAY_IN, url=link))
            view.stop()
            post = await thread.send(to(called, IN_THE_THREAD.format(name=discord_plex.in_a_message(at.name), until=_hour(at.until))),
                                     view=view, **them(called))
            at = at._replace(post=post.id)
            if not await asyncio.to_thread(film_nights.posted, at):
                raise NotNow(ENDED_MEANWHILE)
        except BaseException as e:
            given_up.set()                      # he may be going, and waits for his threads
            await self._not_after_all(at, thread)
            if isinstance(e, Shut):
                raise NotNow(NO_DOOR.format(why=str(e) or NO_WHY)) from e
            if isinstance(e, Away):
                raise NotNow(GONE) from e
            if isinstance(e, sqlite3.Error):
                raise NotNow(BUSY) from e
            if thread is not None and isinstance(e, discord.NotFound):
                raise NotNow(ENDED_MEANWHILE) from e        # and its thread went with it
            if isinstance(e, _UNDONE):
                raise NotNow(NO_THREAD.format(why=getattr(e, "text", "") or discord_film_night.NO_ANSWER)) from e
            raise
        METRICS.increment("discord_cinema.opened")
        await self._draw(at, ON_THE_CARD.format(until=_hour(at.until)))
        return at, missing

    async def _not_after_all(self, at: Evening, thread: discord.Thread | None) -> None:
        """Nothing came of it. The film stays: it is likely wanted in a
        minute."""
        self._films.pop(at.room, None)
        with contextlib.suppress(sqlite3.Error):
            await asyncio.to_thread(film_nights.off, at.room)
        if there := cinema_line.cinema():
            with contextlib.suppress(Away, No):
                await asyncio.to_thread(there.end, at.room, True)
        if thread is not None:
            with contextlib.suppress(*_UNDONE):
                if discord_here.may(thread.guild.me, thread).manage_threads:
                    await thread.delete()
                else:
                    await thread.edit(archived=True)

    @staticmethod
    def _people(at: Evening) -> list[int]:
        return [who for who in (at.host, *at.people) if who]

    def _hosts(self, at: Evening) -> list[int]:
        return self._people(at) if at.everybody else [at.host] if at.host else []

    @staticmethod
    async def _add(thread: discord.Thread, people: Iterable[int]) -> list[int]:
        """Whom Discord wouldn't have there: somebody who can't see the
        channel, or has left."""
        missing = []
        for who in people:
            try:
                await thread.add_user(discord.Object(who))
            except (discord.Forbidden, discord.NotFound) as e:
                logger.info("Somebody couldn't be added to the cinema's thread: %s", e.code)
                missing.append(who)
        return missing

    # ── While it is on ──────────────────────────────────────────────────────

    async def ask(self, panel: Evening, people: tuple[int, ...], everybody: bool | None) -> tuple[Evening | None, str]:
        """Others than the panel shows, or others who hold it; None: as it is.
        Whoever isn't asked any more is out at once. The evening as it is then,
        None where it is over, and what else there is to say. NotNow, where the
        cinema won't have it so."""
        unheard = ""
        async with self._listing:
            was = await self.at(panel.guild)
            if was is None or was.room != panel.room:
                return None, ""
            there = cinema_line.cinema()
            if there is None:
                raise NotNow(cinema_films.why_not() or cinema_films.NO_ANSWER)
            # As it is by now: another panel may have changed it, or somebody
            # had themselves forgotten.
            new, gone = [who for who in people if who not in (*panel.people, *was.people)], [who for who in panel.people if who not in people]
            now = was._replace(people=(*(who for who in was.people if who not in gone), *new),
                               everybody=was.everybody if everybody is None else everybody)
            await asyncio.to_thread(film_nights.changed, now)
            try:
                with cinema_films.in_words():
                    await asyncio.to_thread(there.name, now.room, self._people(now), self._hosts(now))
            except NotNow as e:
                # Not heard isn't refused. So it stands, and `look` tells the
                # cinema again once it answers: nobody comes back by themself.
                if not isinstance(e.__cause__, Away):
                    await asyncio.to_thread(film_nights.changed, was)
                    raise
                unheard = LIST_UNHEARD
        if not (new or gone):
            return now, unheard
        missing = new
        try:
            if (thread := await self._thread_of(now)) is not None:
                missing = await self._add(thread, new)
                for who in gone:
                    with contextlib.suppress(discord.Forbidden, discord.NotFound):
                        await thread.remove_user(discord.Object(who))
                if called := [who for who in new if who not in missing]:
                    post = thread.get_partial_message(now.post).jump_url
                    await thread.send(to(called, ASKED_TOO.format(name=discord_plex.in_a_message(now.name), post=post)), **them(called))
        except _UNDONE as e:
            logger.warning("The cinema's thread couldn't be changed: %s", type(e).__name__)
            if isinstance(e, discord.NotFound):
                return now, NO_THREAD_NOW + unheard
        return now, (NOT_ADDED.format(who=_names(missing)) if missing else "") + unheard

    async def end(self, evening: Evening) -> Over | None:
        """End it. What came of it; None where it was over already. Where the
        cinema doesn't answer, its `why` is "unheard": cinema_line calls until
        it does, and what is open there then is ended by `look`."""
        there = cinema_line.cinema()
        # Not told of any since he started, he can't say that it is over.
        over = Over(evening.room, "lost" if there or cinema_line.here() else "unheard")
        known = any(one.room == evening.room for one in await asyncio.to_thread(film_nights.evenings))
        if there is not None:
            try:
                over = await asyncio.to_thread(there.end, evening.room)
            except Away:
                over = Over(evening.room, "unheard")
            except No:                          # it is over there
                pass
        # He hears of it from the cinema as well: the first of the two sees to it.
        await self.over(over)
        return over if known or over.came is not None else None


EVENINGS = Evenings()


# ── What his owner has to press ─────────────────────────────────────────────


def _names(people: Iterable[int]) -> str:
    return ", ".join(f"<@{who}>" for who in people)


async def _how_it_is(evening: Evening) -> str:
    came, there = None, cinema_line.cinema()
    if there is not None:
        with contextlib.suppress(Away, No):
            came = next((room.came for room in (await asyncio.to_thread(there.how)).rooms if room.id == evening.room), None)
    return YOURS_NOW.format(until=_hour(evening.until), thread=f"<#{evening.thread}>", came=_came(came)).rstrip()


def _offered(found: cinema_films.Ready) -> str:
    here = cinema_line.here()
    said = [cinema_films.described(found.offer), cinema_films.carries(found.offer, here and here.line)]
    if found.film:
        said.append(HAS_IT.format(far=cinema_films.far(found.film, found.offer)).strip())
    return " ".join(filter(None, said))


async def ways(press: discord.Interaction, key: str) -> tuple[str, "_Panel | None"]:
    """What his owner alone is told of the cinema beneath a card, and has to
    press (discord_plex.at_the_cinema). Where nothing can be opened, a line
    that says why; nothing where there could never be one."""
    if not cinema_line.POSSIBLE:
        return "", None
    try:
        evening = await EVENINGS.at(press.guild_id)
        if evening and evening.post:
            # From any film's card: its own may be gone.
            other = "" if evening.card == press.message.id else OTHER.format(name=discord_plex.in_a_message(evening.name), thread=f"<#{evening.thread}>")
            return other or await _how_it_is(evening), _On(evening)
        if evening or EVENINGS.opening(press.guild_id):
            raise NotNow(BEING_OPENED)
        if why := cinema_films.why_not():
            raise NotNow(why)
        place = _place(press.channel)
        if place is None:
            raise NotNow(NO_PLACE)
        if lacks := _lacks(press.guild, place):
            raise NotNow(I_LACK.format(lacks=lacks, place=place.mention))
        found = await asyncio.to_thread(cinema_films.looked, key)
        people = await discord_film_night.named_here(press)
    except NotNow as e:
        return CLOSED.format(why=e), None
    except sqlite3.Error as e:
        logger.warning("The cinema's evenings couldn't be looked up: %s", type(e).__name__)
        return CLOSED.format(why=discord_film_night.BUSY), None
    at = Evening(press.guild_id, press.channel_id, press.message.id, not press.message.flags.components_v2, key,
                 cinema_films.name(key), "", 0, press.user.id, tuple(people))
    return YOURS.format(film=_offered(found)), _Before(at, place)


class _Panel(discord.ui.View):
    """For his owner alone, in a message of its own. `at` is what the evening
    comes to: as it was chosen so far, or as it is."""

    LAST = None                 # what it says once Discord lets nothing in it be pressed

    def __init__(self, at: Evening) -> None:
        super().__init__(timeout=discord_cards.LASTS_S)
        self.at = at
        self.message: discord.WebhookMessage | None = None      # as it was said first
        self.press: discord.Interaction | None = None           # the last, which may change it from then on
        self._busy = False
        self.people = discord.ui.UserSelect(placeholder="Whom shall I ask?", min_values=0, max_values=discord_film_night.MOST_CALLED, row=0)
        self.people.callback = self._chosen
        self._shown()
        self.add_item(self.people)

    def _shown(self) -> None:
        # What is chosen is said again as this is changed: Discord would show
        # what it was at first.
        self.people.default_values = [discord.SelectDefaultValue(id=one, type=discord.SelectDefaultValueType.user) for one in self.at.people]

    def _those(self) -> tuple[int, ...]:
        return tuple(one.id for one in self.people.values if not one.bot and one.id != self.at.host)

    async def _chosen(self, interaction: discord.Interaction) -> None:
        raise NotImplementedError

    async def _now(self, said: str, view: discord.ui.View | None) -> None:
        await self.press.edit_original_response(content=said, view=view, allowed_mentions=discord.AllowedMentions.none())

    @contextlib.asynccontextmanager
    async def _one_at_a_time(self, interaction: discord.Interaction):
        """A second press comes before the first is answered: False for it."""
        await interaction.response.defer()
        if self._busy:
            yield False
            return
        self._busy, self.press = True, interaction
        try:
            yield True
        finally:
            self._busy = False

    async def on_timeout(self) -> None:
        said = {"content": self.LAST} if self.LAST else {}
        with contextlib.suppress(discord.HTTPException):
            if self.press is not None:
                await self.press.edit_original_response(view=None, **said)
            elif self.message is not None:
                await self.message.edit(view=None, **said)

    async def on_error(self, interaction: discord.Interaction, error: Exception, item) -> None:
        with contextlib.suppress(discord.HTTPException):
            await say(interaction, fritz_error("discord_cinema", error, note=why_not(error)), ephemeral=True)


class _Before(_Panel):
    def __init__(self, at: Evening, place: discord.TextChannel) -> None:
        super().__init__(at)
        self.place = place

    async def _chosen(self, interaction: discord.Interaction) -> None:
        self.at = self.at._replace(people=self._those())
        self._shown()
        await interaction.response.defer()

    @discord.ui.button(label="Open the cinema", style=discord.ButtonStyle.success, row=1)
    async def opens(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        async with self._one_at_a_time(interaction) as first:
            if not first:
                return
            try:
                at, missing = await EVENINGS.open(self.at, self.place, lambda said: self._now(said, None))
            except NotNow as e:
                await self._now(NOT_YET.format(why=e), self)
                return
            self.stop()
            said = (OPENED if at.people else OPENED_ALONE).format(thread=f"<#{at.thread}>")
            its = _On(at)
            its.press = interaction
            await self._now(said + (NOT_ADDED.format(who=_names(missing)) if missing else ""), its)

    @discord.ui.button(label="Make it ready", row=1)
    async def readies(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        async with self._one_at_a_time(interaction) as first:
            if not first:
                return
            try:
                found = await asyncio.to_thread(cinema_films.ready, self.at.film)
            except NotNow as e:
                await self._now(NOT_YET.format(why=e), self)
                return
            METRICS.increment("discord_cinema.made_ready")
            done = cinema_films.how_far(found.film) >= 1 and not found.film.broken
            await self._now(READY_NOW if done else READY.format(far=cinema_films.far(found.film, found.offer)), self)


class _On(_Panel):
    LAST = MORE_LATER

    def __init__(self, at: Evening) -> None:
        super().__init__(at)
        self._says_who_holds()

    def _says_who_holds(self) -> None:
        self.holds.label = "I alone may pause" if self.at.everybody else "Everybody may pause"

    async def _change(self, interaction: discord.Interaction, people: Callable[[], tuple[int, ...]], everybody: bool | None, said: str) -> None:
        async with self._one_at_a_time(interaction) as first:
            if not first:
                return
            try:
                evening, more = await EVENINGS.ask(self.at, people(), everybody)
                if evening is None:
                    self.stop()
                    await self._now(OVER_ALREADY, None)
                    return
                self.at, said = evening, said + more
            except (NotNow, sqlite3.Error) as e:
                said = NOT_YET.format(why=e if isinstance(e, NotNow) else BUSY)
            self._shown()
            self._says_who_holds()
            await self._now(f"{said}\n{await _how_it_is(self.at)}", self)

    async def _chosen(self, interaction: discord.Interaction) -> None:
        await self._change(interaction, self._those, None, NOW_ASKED)

    @discord.ui.button(label="Everybody may pause", row=1)
    async def holds(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        everybody = not self.at.everybody
        await self._change(interaction, lambda: self.at.people, everybody, WHO_HOLDS[everybody])

    @discord.ui.button(label="End the evening", style=discord.ButtonStyle.danger, row=1)
    async def ends(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        async with self._one_at_a_time(interaction) as first:
            if not first:
                return
            try:
                over = await EVENINGS.end(self.at)
            except sqlite3.Error:
                await self._now(NOT_YET.format(why=BUSY), self)
                return
            self.stop()
            await self._now(OVER_ALREADY if over is None else UNHEARD if over.why == "unheard"
                            else OVER_NOW.format(came=_came(over.came)).rstrip(), None)


def install(client) -> None:
    """Before he logs in."""
    discord_plex.at_the_cinema = ways
