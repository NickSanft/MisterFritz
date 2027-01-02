import os

# Before anything loads numpy, whose OpenBLAS sets aside some 30 MB for each
# of the PC's threads as it loads, 780 MB on one with 24, and he does no sums
# large enough to share out. What reads his documents starts with it too.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import asyncio
import contextlib
import io
import logging
import secrets
import signal
import sys
import threading
import time
import uuid
from functools import partial

import aiohttp
import discord
from apscheduler.triggers.cron import CronTrigger
from discord.ext import commands

from admin_panel import start_admin_panel
from bot_adapters import fritz_error, run_blocking, split_into_chunks, why_not  # noqa: F401 — split_into_chunks re-exported for tests
import bot_commands
from bot_commands import FritzCommands, GW2Commands, PlexCommands, handle_tree_error
import brain_lock
import discord_almanac
import discord_answers
import discord_banner
import discord_events
import discord_cinema
import discord_film_night
import discord_parlour
import discord_plex
import discord_polls
import discord_reading
import discord_reminders
import discord_seals
import discord_servers
import discord_status
import discord_table
import discord_turns
import discord_voice
import fritz_utils
import google_mcp
import gw2_achievements
import gw2_items
import lifeline
from fritz_utils import (
    CHROMA_DB_PATH,
    DISCORD_BOT_TOKEN,
    DISCORD_STREAM_MIN_INTERVAL,
    PASTED_KEY_REPLY,
    MessageSource,
    with_gw2_pointer,
    canonical_user_id,
    secret_shaped,
    validate_config,
)
import identity_store
import plex_client
from mister_fritz import INTERRUPTED_MARK, ask_stuff, read_his_prompt, relay_tool_on, stop_turns
from observability import METRICS, init_logging, start_metrics_server
from prewarm import configured_models, let_go_at_the_end, prewarm_models
import relay_agent
import relay_format
import relay_router
import relay_service
import relay_store
from scheduler import ScheduleManager, may_write_there
import speech
# stt is safe at module level: it imports pydub (core) and defers the Whisper
# model itself. tts is NOT — see speech.Xtts, which imports it.
from stt import transcribe as _whisper_transcribe
import traces
import uploads
import voice_message
import workspace_store

init_logging()
logger = logging.getLogger(__name__)


async def _again(what: str, do, waits):
    """What `do()` awaits to, asked again after each of `waits`, in seconds,
    where Discord wasn't there for it. Its no is one. An error of its own
    isn't, and discord.py tries again after only some of those (no 503)."""
    for wait_s in waits:
        try:
            return await do()
        except _DISCORD_AWAY as e:
            if isinstance(e, discord.HTTPException) and not isinstance(e, discord.DiscordServerError):
                raise
            logger.warning("%s didn't get through (%s): again in %d s", what, type(e).__name__, wait_s)
        await asyncio.sleep(wait_s)
    return await do()


async def _twice(what: str, do):
    return await _again(what, do, (2,))


# His answer itself is worth more: a connection that was lost is back within
# the minute, mostly.
_ANSWER_AGAIN_S = (2, 5, 15, 30)
# After what there is of it, where the rest wasn't to be had there; and where
# Discord wouldn't have it: his role may not attach files there, say.
NOT_ALL_OF_IT = "*The rest of this never reached Discord, sir. Do ask me for it again.*"
NOT_HERE = "*There was more to this, sir, but Discord won't have me send it here.*"


class _Late(Exception):
    """The command can't be answered any more (_CommandAnswer)."""


class _JustLate(ConnectionError):
    """As it was to be: so this goes to them another way, made anew (_again)."""


# What says that a message can't be written in, now or later.
_BEYOND_EDITING = (discord.NotFound, discord.Forbidden, _Late)


class StreamingMessageHandler:
    """Manages incremental Discord message updates with rate limiting."""

    def __init__(self, message: discord.Message, loop: asyncio.AbstractEventLoop,
                 min_update_interval: float = DISCORD_STREAM_MIN_INTERVAL, quiet_links: bool = False,
                 in_reply: dict | None = None, head: str = ""):
        self.message = message
        # What stands above his words from first to last: the question, where
        # it isn't there to be seen (_answer_command).
        self.head = head
        # What makes a send a reply to whoever asked (_in_reply_to).
        self.in_reply = in_reply or {}
        # Sent and edited without link previews (google_mcp.quiet_links): a
        # preview is Discord fetching a URL the reply holds. Nothing passed
        # otherwise, as before.
        self.quiet_edit = {"suppress": True} if quiet_links else {}
        self.quiet_send = {"suppress_embeds": True} if quiet_links else {}
        self.loop = loop
        self.min_update_interval = min_update_interval
        self.current_text = ""
        # What was last actually sent to Discord, i.e. status + body. Tracked
        # separately from current_text because the status can change while the
        # body does not, and the dedup guard below must notice that.
        self.current_rendered = ""
        self.last_update_time = 0
        self.update_task = None
        self.is_updating = False
        self.pending_text = None
        # Tool/plan progress, rendered inside this same placeholder message
        # rather than as separate permanent sends.
        self.status_text: str | None = None
        # Set once the placeholder is beyond saving, so a long stream stops
        # re-attempting an edit that cannot work. See _perform_update.
        self.gave_up = False
        # His answer is whole, or isn't wanted any more: nothing under way is
        # shown after that.
        self.closed = False
        # The messages his whole answer is in.
        self.sent: list[int] = []
        # Whether the message he was thinking in says so no more: it has the
        # end of his answer, or is gone.
        self.settled = False
        # It is still there, with his answer in another beneath it.
        self._left_behind = False
        # Some of his answer is there, and the rest is on its way.
        self.more_to_come = False
        self._channel = None        # where that goes

    def _compose(self, body: str) -> str:
        """Render the status line plus the streamed body, tail-windowed to fit.

        The old `[:2000]` head-truncation froze the visible text the moment a
        reply passed the cap — the user watched a stationary prefix while
        tokens kept arriving. A tail window keeps the newest text on screen;
        the complete reply is delivered by final_update's chunking.
        """
        head = self.head + (f"{self.status_text}\n\n" if self.status_text else "")
        room = 2000 - len(head)
        if len(body) > room:
            body = "…" + body[-(room - 1):]
        return head + body

    async def set_status(self, status: str | None):
        """Show or clear the progress line inside the placeholder message."""
        self.status_text = status and discord_seals.dressed(status)
        await self.update_text(self.pending_text or self.current_text)

    async def update_text(self, new_text: str):
        """Update the message with new text, respecting rate limits."""
        if self.gave_up or self.closed:
            # The placeholder is gone or unreachable. Without this, every
            # token in the rest of the stream would mount another attempt.
            return
        self.pending_text = new_text
        if not self.is_updating:
            self.is_updating = True
            try:
                await self._perform_update()
            finally:
                # However it ended: final_update waits for it.
                self.is_updating = False

    # How many times a failing edit is retried before live updating stops.
    # There was no bound: a 404 was retried every two seconds for the life of
    # the process. The reply is not lost by stopping — final_update delivers
    # the whole thing, and it was this loop that kept it from running.
    MAX_EDIT_ATTEMPTS = 3

    # The counter is per call, and that is enough: a clean edit clears
    # pending_text, so the next pass finds nothing changed and the loop
    # ends. One _perform_update therefore lands at most one successful
    # edit, and a blip cannot accumulate across the stream — each token's
    # update_text starts a fresh call with a fresh count. (A reset on
    # success was written here first and then removed: nothing could
    # reach it.)

    async def _perform_update(self):
        """Perform the actual message edit with rate limiting."""
        attempts = 0
        while self.is_updating:
            # Compare the COMPOSED output, not just the body: a new status line
            # over unchanged text is still a change the user needs to see, and
            # comparing bodies alone would silently swallow it.
            #
            # `is not None`, NOT truthiness. A status arriving before the first
            # token — the common case for a tool-using turn, where the notice
            # is the whole point — has pending_text == "", which is falsy. The
            # old guard skipped the edit entirely, so the placeholder sat on
            # "Mister Fritz is thinking..." and the user never saw "Searching
            # the web..." until tokens started arriving, by which point it was
            # stale. A status alone is reason enough to render.
            body = self.pending_text if self.pending_text is not None else self.current_text
            rendered = self._compose(body) if (self.pending_text is not None or self.status_text) else None
            if rendered is not None and rendered != self.current_rendered:
                time_since_last = time.time() - self.last_update_time
                if time_since_last < self.min_update_interval:
                    await asyncio.sleep(self.min_update_interval - time_since_last)
                if self.closed:
                    self.is_updating = False
                    return
                try:
                    await self.message.edit(content=rendered, **self.quiet_edit)
                    self.current_text = body
                    self.current_rendered = rendered
                    self.last_update_time = time.time()
                    self.pending_text = None
                except _BEYOND_EDITING as e:
                    # Discord's are HTTPException subclasses, so the handler below
                    # used to retry them — forever. The message has been
                    # deleted, or this channel is no longer writable: no number
                    # of attempts changes either, and pending_text was never
                    # cleared, so the loop re-rendered the same edit every two
                    # seconds for the life of the process. final_update waits
                    # on is_updating, so the turn never completed at all.
                    if not self.closed:
                        logger.warning("Placeholder is beyond editing (%s): %s",
                                       type(e).__name__, e)
                    self.gave_up = True
                    self.is_updating = False
                    return
                except _DISCORD_AWAY as e:
                    # A connection lost part-way is not discord.py's to tell:
                    # it comes as aiohttp's error, or the system's.
                    attempts += 1
                    logger.warning("Error editing message (attempt %d of %d): %s: %s",
                                   attempts, self.MAX_EDIT_ATTEMPTS, type(e).__name__, e)
                    if attempts >= self.MAX_EDIT_ATTEMPTS:
                        # Still transient as far as we can tell, but the stream
                        # has to end: the reply itself is delivered by
                        # final_update, which this was blocking.
                        logger.warning("Giving up on live updates after %d attempts",
                                       attempts)
                        self.is_updating = False
                        return
                    await asyncio.sleep(2)
            else:
                self.is_updating = False

    async def final_update(self, final_text: str, pictures: list[tuple[str, bytes]] = (), ping: bool = False):
        """Deliver the complete reply: the placeholder gets chunk 1, the rest
        follow in their order, and then `pictures`, by their names. One that
        doesn't get through ends it, and they are told: none is left out
        between two others. To `ping` whoever asked, where he replies to them,
        chunk 1 is a reply of its own and the placeholder goes: Discord tells
        nobody of an edit.

        Chunking lives here rather than in on_message, which used to re-chunk
        the same text a second time with its own copy of the logic.
        """
        self.closed = True
        while self.is_updating:
            await asyncio.sleep(0.1)
        # The progress line disappears along with the reply it described.
        self.status_text = None
        chunks = split_into_chunks(self.head + final_text) or [final_text]
        channel = self._channel = self.message.channel
        try:
            try:
                if not (ping and self.in_reply and await self._send_anew(chunks[0])):
                    await self._last_edit(chunks[0])
            except _BEYOND_EDITING as e:
                # The placeholder is gone — usually because somebody deleted
                # it mid-reply. The answer still exists and the channel is
                # usually still writable, so send it rather than dropping the
                # reply along with the message that was announcing it.
                logger.warning("Placeholder unusable (%s); sending the reply "
                               "to the channel instead", type(e).__name__)
                self.gave_up = True
                self.message = await self._send(channel, chunks[0], **self.in_reply, **self.quiet_send)
            self.settled = not self._left_behind
            self.sent.append(self.message.id)
            self.more_to_come = True
            for chunk in chunks[1:]:
                self.sent.append((await self._send(channel, chunk, **self.quiet_send)).id)
            if pictures:
                self.sent.append((await self._send(channel, pictures=pictures)).id)
            self.more_to_come = False
        except _DISCORD_AWAY as e:
            logger.warning("Error in final update: %s: %s", type(e).__name__, e)
            refused = isinstance(e, discord.HTTPException) and not isinstance(e, discord.DiscordServerError)
            await self._ends_here(NOT_HERE if refused else NOT_ALL_OF_IT)

    async def _ends_here(self, why: str) -> None:
        """The rest of it isn't coming: they are told, once."""
        if not self.more_to_come:
            return
        self.more_to_come = False
        try:
            self.sent.append((await self._channel.send(why)).id)
        except _DISCORD_AWAY as e:
            logger.warning("Nor could they be told that it isn't all there: %s", type(e).__name__)

    @staticmethod
    async def _send(channel, *text, pictures=(), **how):
        """A message of his answer. By its nonce Discord knows one it has had,
        where only its answer to it was lost: it is there once."""
        nonce = secrets.randbits(63)

        def send():
            # Anew each time: discord.py is done with a file it has tried to send.
            files = {"files": [discord.File(io.BytesIO(data), name) for name, data in pictures]} if pictures else {}
            return channel.send(*text, nonce=nonce, **files, **how)
        return await _again("A message of his answer", send, _ANSWER_AGAIN_S)

    async def _send_anew(self, text: str) -> bool:
        """Whether `text` is a reply of its own now, which pings, in the place
        of the placeholder, which goes only then."""
        thinking = self.message
        nonce = secrets.randbits(63)            # as _send's
        try:
            self.message = await _twice("A new reply", lambda: thinking.channel.send(
                text, nonce=nonce, mention_author=True, **self.in_reply, **self.quiet_send))
        except _DISCORD_AWAY as e:
            logger.warning("No new reply, so the answer goes where he was thinking: %s: %s", type(e).__name__, e)
            return False
        try:
            await _twice("Taking away where he was thinking", thinking.delete)
        except discord.NotFound:
            pass
        except _DISCORD_AWAY as e:
            self._left_behind = True
            logger.warning("Where he was thinking couldn't be taken away: %s: %s", type(e).__name__, e)
        return True

    async def _last_edit(self, text: str):
        # Without the button that stops him: he is done.
        await _again("The last edit", lambda: self.message.edit(content=text, view=None, **self.quiet_edit), _ANSWER_AGAIN_S)

    async def withdraw(self):
        """Take the placeholder away, with whatever is in it."""
        self.closed = True
        try:
            await self.message.delete()
            self.settled = True
        except discord.NotFound:
            self.settled = True
        except _DISCORD_AWAY as e:
            logger.warning("The answer to a message that is gone couldn't be taken away: %s", type(e).__name__)

    async def leave_off(self, why: str) -> None:
        """He can't finish it: `why` goes beneath what there is."""
        if self.more_to_come:
            await self._ends_here(NOT_ALL_OF_IT)
        elif not self.closed:
            await self.final_update(discord_turns.beneath(self.pending_text or self.current_text, why))


def _relay_turn(ctx, user_id: str) -> dict:
    """The relay tool's part of this turn (ask_stuff's `relay`): who wrote
    it, in which server, the words they typed (relay_agent.typed_words:
    without Discord's markup or Fritz's names), and the members they
    mentioned by typing them (raw_mentions: not a reply's ping), with what
    those answer to. The tool sends only to a name in those
    (agent_tools.named_in), so on a turn with neither to nobody: a voice
    note alone, whose transcript is no one's typing, or a picture. It is
    offered there all the same, as a tool that came and went would have his
    whole prompt read anew (mister_fritz.KNOWN_NOTE)."""
    me = client.user
    my_id = getattr(me, "id", None)
    raw = set(ctx.raw_mentions)
    typed = [m for m in ctx.mentions if m.id in raw and m.id != my_id][:relay_agent.MAX_MENTIONS]
    guild = ctx.guild
    text = relay_agent.typed_words(
        ctx.content, relay_agent.own_names(me, guild.me if guild is not None else None))
    return {"sender": user_id, "guild_id": guild.id if guild is not None else None, "text": text,
            "mentions": tuple(m.id for m in typed),
            "mentioned": tuple(sorted(set().union(*(relay_agent.names_of(m) for m in typed))))}


def _cleanup_temp_files(paths: list[str], request_id: str) -> None:
    """Remove temporary files created during message processing."""
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
                logger.info("Cleaned up %s for %s", path, request_id)
        except Exception as e:
            METRICS.record_error("cleanup_error", e)
            logger.warning("Error cleaning up %s: %s", path, e)


# Said after PASTED_KEY_REPLY in a guild channel, where the key is in front of
# everyone until the message goes.
KEY_MESSAGE_DELETED = "I have removed your message from the channel."
KEY_MESSAGE_GONE = "Your message is gone from the channel already."
KEY_MESSAGE_KEPT = "Do delete your message from the channel as well."


async def _refuse_pasted_key(ctx, held: str | None = None) -> None:
    """Answer a message holding a GW2 key (secret_shaped) instead of the turn:
    in its own words, or in `held`, a text file or a message forwarded with it.

    In a guild channel the message is deleted when Fritz may (Manage Messages)
    and it holds the key whole, with no white space in it: a key broken across
    lines is likelier something else. The answer says whether it went. A DM
    is the sender's own, and Discord lets no bot delete it.
    """
    METRICS.increment("pasted_key_refused")
    reply = PASTED_KEY_REPLY
    if ctx.guild is not None:
        said = KEY_MESSAGE_KEPT
        if secret_shaped(held or ctx.content, whole=True):
            me = ctx.guild.me
            if me is not None and ctx.channel.permissions_for(me).manage_messages:
                try:
                    await ctx.delete()
                    said = KEY_MESSAGE_DELETED
                except discord.NotFound:
                    # Deleted already: by its sender, or by another bot that
                    # scrubs keys, as many on GW2 servers do.
                    said = KEY_MESSAGE_GONE
                except (discord.HTTPException, OSError, asyncio.TimeoutError) as e:
                    # Forbidden (an override on the channel), or the network:
                    # either way the person is still told. Only the type: the
                    # message is the key.
                    logger.warning("Could not delete a message holding a GW2 key: %s", type(e).__name__)
        reply += " " + said
    # channel.send, not reply: a reply to a deleted message is refused.
    await ctx.channel.send(discord_answers.linked(with_gw2_pointer(reply)))


def make_client() -> commands.Bot:
    """The bot, with what holds for all he says and every command he has
    (plan 23, D2)."""
    return commands.Bot(
        # He has no prefix commands. The library wants a prefix all the same,
        # and warns of one that would need the words of every message.
        command_prefix=commands.when_mentioned,
        # The events he uses, and no others. One that is missing fails without
        # a word, so a feature that needs another adds it here, and to
        # tests/test_discord_client.py, which says what each is for. None of
        # them is privileged. Without message_content Discord sends him the
        # words of a DM and of what mentions him in a server, and of nothing
        # else said there, not even of what mentions his role alone (NAME_ME):
        # nothing here may count on those. A message somebody asks him about
        # comes with the menu's press, whatever stands here.
        intents=discord.Intents(guilds=True, guild_messages=True, dm_messages=True, voice_states=True),
        # He looks nothing up in the last thousand messages of every channel
        # he can read, so they aren't kept in memory.
        max_messages=None,
        # No help command: there are no prefix commands for it to list, and
        # its "No command called ..." said back whatever followed $help, a key
        # included.
        help_command=None,
        # Discord pings whoever a message names. His hold what a model wrote,
        # which may be what a web page or the person asking had it write; so
        # none of them pings anyone, unless the send itself says whom.
        allowed_mentions=discord.AllowedMentions.none(),
        # His commands are there in a server he was added to and in a DM with
        # him. A command that says neither follows an account he was installed
        # to into any server, if the bot's page allows that. What a command
        # says of its own is laid over these, so one for a DM alone has to
        # say that it isn't for servers.
        allowed_installs=discord.app_commands.AppInstallationType(guild=True, user=False),
        allowed_contexts=discord.app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=False),
    )


client = make_client()

# The relayed DM's buttons. Registered HERE, at import, and not beside add_cog
# in on_ready as plan 12 first said. on_ready comes once he is logged in and
# has his servers, and does more before add_cog: every press until then would
# have matched nothing and been dropped without a word; on a reconnect, add_cog
# raises before any line after it runs. Registration needs no event loop and
# survives every READY. A missed one is invisible until the next restart and
# then breaks every relayed DM ever sent — so on_ready checks it, and
# tests/test_relay_buttons.py imports this module and checks it too. Also adds
# the listener that handles [Reply] form submissions.
relay_router.install(client)
# The one for *Tell through Fritz*'s form, the one that stops him, those
# beneath an event and the one on a film's card, for the same reason.
bot_commands.install(client)
discord_turns.install(client)
discord_events.install(client)
discord_plex.install(client)
discord_film_night.install(client)
discord_cinema.install(client)
# Those at a table: his games, and the post he keeps in a server.
discord_table.install(client, discord_parlour.WHO, discord_parlour.WHERE, discord_parlour.TURNS, discord_almanac.ALMANAC)
# And those beneath a reminder.
discord_reminders.install(client, lambda: schedule_manager)

schedule_manager = None
_schedules_started = False
_models_prewarmed = False
_warming = None         # the thread that loads the models
_finding_his_voice = None       # the task that does
_catching_up = None             # the task that carries the replies he missed


def start_what_needs_no_discord() -> None:
    """The admin panel, with the web chat and the desk's /companion, and the
    models warmed. Started before Discord's login, so a Discord that can't be
    reached (a PC signed in before its Wi-Fi is up) costs only Discord.

    on_ready calls it again on every READY. Each step runs once: the panel's
    guard is in start_admin_panel, because the port belongs to the process
    rather than to its caller.
    """
    global schedule_manager, _models_prewarmed, _warming
    if schedule_manager is None:
        # Built for its store, which the panel's Forget, export and
        # /schedules read, as under main_local. on_ready starts it, but for
        # the desk's reminders (start_the_desks_reminders).
        schedule_manager = ScheduleManager(client)
    # No-op if ADMIN_PANEL_PASSWORD is unset.
    start_admin_panel(schedule_manager=schedule_manager)
    if not _models_prewarmed:
        # Pre-warm Ollama in a daemon thread so the first message doesn't pay
        # model-load lag. Begun once per process: a reconnect to Discord does
        # not cool the models, and re-warming them costs real GPU time. An
        # Ollama that was away does, and the thread sees to that.
        _warming = prewarm_models(**configured_models(), read_prompt=partial(
            read_his_prompt, schedule_manager, ("discord", "desk", "web")))
        _models_prewarmed = True


async def _find_his_voice() -> None:
    """In a worker thread, the import of it too: XTTS's takes some 17 seconds,
    and this loop is Discord's heartbeat, which may not wait for ten."""
    await run_blocking(speech.load)
    logger.info("Voice channels: %s", discord_voice.readiness(speech.voice() is not None))


@client.event
async def on_ready():
    global _schedules_started, _finding_his_voice, _catching_up
    relay_router.ensure_installed(client)
    # The relay tool's way onto this loop (relay_service), whether or not it
    # is switched on: mister_fritz offers it only then.
    relay_service.install(asyncio.get_running_loop(), partial(relay_agent.deliver, client))
    # Before all that follows, which can take its time.
    discord_status.LINE.keep(client, lambda: _warming is not None and _warming.loading())
    # Waited for by nothing: XTTS may be fetching its 2 GB. The schedules and
    # the slash commands once waited for it, and for good where it asked about
    # its licence. Begun before them, so that /voice can say it is coming.
    if _finding_his_voice is None or _finding_his_voice.done():
        _finding_his_voice = asyncio.create_task(_find_his_voice())
    # No `loop` binding needed here any more — run_blocking gets its own.
    # on_message still binds one, for run_coroutine_threadsafe in the
    # streaming/progress callbacks; do not remove that one.

    # discord.py dispatches `ready` on every READY, not only the first, so
    # everything below here runs again on each gateway reconnect — routine on a
    # home connection. It is all process-wide, and each step is guarded on its
    # own evidence rather than on one "have we booted" flag, so a step that
    # failed last time is retried while the ones that succeeded are not
    # repeated.
    #
    # Unguarded, this built a SECOND ScheduleManager with its own
    # AsyncIOScheduler and replayed every persisted row onto it. The first was
    # never stopped (ScheduleManager.stop had no caller at all), so each
    # /schedule row then fired twice per period — a channel post and a whole
    # ask_stuff turn each time — compounding to N+1 after N reconnects and
    # recovering only on restart. add_cog then raised ClientException on the
    # duplicate name, which aborted the rest of on_ready and left the live cog
    # holding manager #1 while on_message handed manager #2 to ask_stuff: one
    # scheduler took /schedule add, the other took the agent's reminders.
    start_what_needs_no_discord()
    if not _schedules_started:
        # Only now: a schedule that fell due before the login would have no
        # channel to post to, and its run would be lost.
        schedule_manager.start()
        _schedules_started = True
    # Re-entrant by design, and it registers its hourly purge on whichever
    # scheduler it is handed — which is now always the surviving one.
    await relay_housekeeping(schedule_manager)
    # After every login, as a PC that slept logs in anew. Waited for by nothing.
    if _catching_up is None or _catching_up.done():
        _catching_up = asyncio.create_task(relay_router.catch_up(client))
    discord_seals.put_up(client)
    discord_banner.keep(client)
    discord_plex.keep(client)
    discord_film_night.EVENINGS.keep(client)
    discord_cinema.EVENINGS.keep(client)
    discord_table.CLOCK.keep(client)
    if client.get_cog("FritzCommands") is None:
        await client.add_cog(FritzCommands(client, schedule_manager, _answer_command))
    if fritz_utils.GW2_ENABLED and client.get_cog("GW2Commands") is None:
        # /gw2 (plan 15, G4) is there only while Guild Wars 2 is on, and the
        # sync below takes it away again once it is off. Guarded like the cog
        # above, and never at the cost of the boot: without it, the rest of
        # Fritz is whole.
        try:
            await client.add_cog(GW2Commands(client))
        except Exception:
            logger.exception("The /gw2 commands could not be added; everything else starts normally.")
    if fritz_utils.PLEX_ENABLED and client.get_cog("PlexCommands") is None:
        # /watch and /plex, likewise.
        try:
            await client.add_cog(PlexCommands(client))
        except Exception:
            logger.exception("The /watch and /plex commands could not be added; everything else starts normally.")
    # Backstop for app-command failures raised OUTSIDE the cog (e.g. a stale
    # sync producing CommandNotFound), which the cog hook never sees. It
    # must skip commands that have their own handler - discord.py calls both.
    client.tree.on_error = handle_tree_error
    logger.info("Logged in as %s", client.user)
    await discord_turns.tidy(client)
    await discord_servers.look(client)
    # Deliberately NOT guarded to once per process. The command set does not
    # change across reconnects, so this is usually redundant work, but it is
    # also the only step that repairs a first sync which failed — and before
    # the guards above, add_cog raised first and so this never ran on a
    # reconnect at all. If a flapping connection ever starts burning Discord's
    # daily command-write allowance, this is the line to put behind a flag.
    try:
        synced = await client.tree.sync()
        print(f"Synced {len(synced)} command(s)")
        discord_answers.learn(synced)
    except Exception as e:
        print(f"Failed to sync commands: {e}")


@client.event
async def on_resumed():
    discord_status.LINE.again()


@client.event
async def on_raw_message_delete(gone):
    await discord_turns.withdrawn(gone.message_id)


@client.event
async def on_raw_bulk_message_delete(gone):
    for message_id in gone.message_ids:
        await discord_turns.withdrawn(message_id)


@client.event
async def on_guild_join(guild):
    await discord_servers.joined(client, guild)


async def relay_housekeeping(schedule_manager) -> None:
    """Upkeep for the relay. Runs from on_ready, right after the scheduler
    starts — and so again on every reconnect, which each step must tolerate.

    1. Close what a previous process left open. A relay is reserved, sent,
       then settled; dying between those steps leaves a row that will never
       route a reply and never tell its sender anything. Only reservations
       older than THIS process are touched (see reconcile_pending): on a
       reconnect, the ones younger than it are live sends.
    2. Purge now. A bot that restarts more often than the job fires would
       otherwise never purge at all.
    3. Register the purge hourly on the scheduler that already exists, as
       _internal_wal_checkpoint is — not a second scheduler to start, stop
       and reason about for one DELETE. Hourly, because forgotten rows are
       kept only while they still count against a cap, and a nightly purge
       left them for up to a day. misfire_grace_time=None: APScheduler's
       default grace is ONE second, so a purge due while the loop was busy
       was silently skipped. coalesce folds any backlog into one run. It
       lives in APScheduler only, so list_all_schedules (which reads the
       schedules table) never shows it to anyone.

    None may stop the bot from coming up: each failure is logged and the
    rest still run.
    """
    try:
        await run_blocking(relay_store.reconcile_pending)
    except Exception as e:
        logger.error("relay: could not reconcile open reservations: %s", e)
    try:
        await run_blocking(relay_store.purge_expired)
    except Exception as e:
        logger.error("relay: could not purge expired messages: %s", e)
    try:
        schedule_manager.scheduler.add_job(
            relay_store.purge_expired,
            trigger=CronTrigger(minute=30),
            id="_internal_relay_retention",
            misfire_grace_time=None,
            coalesce=True,
            replace_existing=True,
        )
    except Exception as e:
        logger.warning("relay: could not register the retention purge: %s", e)


def make_streaming_callback(handler, loop, min_interval=None):
    """Build the streaming callback ask_stuff invokes from a worker thread.

    A module-level factory rather than a closure inside on_message purely so it
    can be tested: the arity, the cross-thread rate limit, and the fact that a
    restart bypasses that limit are all easy to break and were covered by
    nothing, because reaching them meant standing up a live gateway.

    A Discord edit replaces the entire message body, so this sends
    `accumulated` (which resets by itself when `restart` fires), not the delta.

    Called once per TOKEN. At ~40 tokens/s that would queue 40 coroutines/s
    onto the gateway loop, so the cross-thread hop itself is rate-limited — the
    handler's own throttle only paces the edits, not the scheduling.
    final_update() always writes the complete text, so a dropped hop loses
    nothing. A restart is never dropped: it marks a NEW answer segment, and
    skipping it would leave the previous segment's text on screen.
    """
    if min_interval is None:
        min_interval = DISCORD_STREAM_MIN_INTERVAL
    state = {"last": 0.0}

    def streaming_callback(delta: str, accumulated: str, restart: bool = False):
        now = time.monotonic()
        if not restart and now - state["last"] < min_interval:
            return
        state["last"] = now
        asyncio.run_coroutine_threadsafe(handler.update_text(accumulated), loop)

    return streaming_callback


# To somebody who mentioned his role alone: of that Discord tells him, but not
# what it says nor what came with it (tried 2026-12-23; its docs don't say).
NAME_ME = "Discord keeps your words from me, sir, when it is my role you mention. Do say it again to {him}."


def _named(ctx) -> bool:
    """Whether a message mentions him by his own name."""
    return any(user.id == client.user.id for user in ctx.mentions)


def _addressed(ctx) -> bool:
    """Whether a message in a server is to him: it mentions him (a reply that
    pings him does), or the role Discord gave him there, which it offers
    beside his name. Not discord.py's mentioned_in, which says so of every
    @everyone and @here as well: each announcement was then a turn, and its
    author in the identity roster."""
    if _named(ctx):
        return True
    his = ctx.guild.self_role if ctx.guild is not None else None
    return his is not None and any(role.id == his.id for role in ctx.role_mentions)


@contextlib.asynccontextmanager
async def _typing(channel):
    """He is seen typing in `channel` meanwhile. Where Discord won't have it,
    what he does goes on without."""
    async with contextlib.AsyncExitStack() as shown:
        try:
            await shown.enter_async_context(channel.typing())
        except _DISCORD_AWAY as e:
            logger.warning("He couldn't be shown typing: %s", type(e).__name__)
        yield


def _may(ctx, what: str) -> bool:
    """Whether his role lets him do `what`, by the library's name for it,
    where `ctx` was said in a server. Not where Discord hasn't told him."""
    me = ctx.guild.me
    try:
        return me is not None and getattr(ctx.channel.permissions_for(me), what)
    except discord.ClientException:
        return False            # a thread whose channel he doesn't know


def _in_reply_to(ctx) -> dict:
    """What makes a send his reply to `ctx` in a server, where several may be
    asking him at once (plan 23, R18). It pings nobody, as nothing of his does
    (make_client). Nothing for a DM, nor where he may not read what was said
    before: Discord takes no reply from him there."""
    if ctx.guild is None or not _may(ctx, "read_message_history"):
        return {}
    return {"reference": ctx.to_reference(fail_if_not_exists=False)}


# After this, whoever asked may have looked away.
_LOOKED_AWAY_S = 30.0


def _speaker_for(ctx) -> speech.Voice | None:
    """Who says his answer to a voice note once more, as a voice message
    (plan 23, R38): his voice, or None where he only writes. In a server his
    role needs Send Voice Messages for one, and there has to be an Opus to
    make it with."""
    if not fritz_utils.DISCORD_VOICE_REPLIES:
        return None
    if ctx.guild is not None and not _may(ctx, "send_voice_messages"):
        return None
    speaker = speech.voice()
    return speaker if speaker and voice_message.possible() else None


async def _say_it_too(speaker: speech.Voice, text: str, under: discord.Message, note: bool) -> None:
    """`text`, which `under` has in writing, once more aloud: in the voice
    channel he stays in, where `under` is in its chat (plan 23, R36), or else,
    in answer to a voice `note`, as a voice message in reply to it. The
    written answer is there by then and stays, so whatever goes wrong with
    this one is for the log alone."""
    try:
        begun = None
        async with _typing(under.channel):
            # aloud() counts its own failures. One that Discord won't have is
            # only in the log, as it is of /voice (voice_message.send).
            said = await client.get_cog("FritzCommands").aloud(speaker, text)
            if said is None:
                logger.info("Nothing said aloud: there is no word in the answer.")
                return
            with METRICS.time_block("voice_reply"):
                if discord_voice.staying_in(under.channel):
                    sound = await run_blocking(speech.for_a_channel, said)
                    # He may be somewhere else by now, with others to hear it.
                    if call := discord_voice.staying_in(under.channel):
                        begun = call.say(sound)[1]
                if begun is None and note:
                    await _send_voice_message(said, under)
        # It waits for what he was given before it.
        if begun is not None and not await begun and note:
            await _send_voice_message(said, under)
    except Exception:
        logger.warning("An answer wasn't said aloud", exc_info=True)


async def _send_voice_message(said, under: discord.Message) -> None:
    sound = await run_blocking(voice_message.ogg_opus, said)
    await voice_message.send(under.channel, sound, said, under)


@client.event
async def on_message(ctx):
    # THE IDENTITY BOUNDARY. Everything downstream keys off `user_id`, which is
    # the immutable snowflake — not the display name, which Discord lets people
    # change at will and which collides across platforms. `author` survives only
    # for the prompt and for filenames.
    user_id = canonical_user_id("discord", ctx.author.id)
    author = ctx.author.display_name or ctx.author.name
    channel = ctx.channel
    if ctx.author == client.user:
        return
    if ctx.type not in (discord.MessageType.default, discord.MessageType.reply):
        # Discord's own line, from whoever it is about: a message pinned, a
        # poll ended. Nobody said anything to him.
        return

    # A reply to a message Fritz carried for someone goes back to them, and
    # never becomes a conversation turn. This sits where it does deliberately:
    # AFTER the self-check, so Fritz's own relay DM cannot route itself, but
    # BEFORE the guard below, which is the collision. Because the DM case
    # short-circuits that guard, every DM otherwise falls through to a full
    # agent turn, and that turn binds the file tools whenever the user has a
    # workspace. Relayed text is someone else's words; it must never become
    # input to a tool-using agent with read/write/exec on this user's disk.
    #
    # Returning here is what keeps a routed reply out of the identity roster,
    # the message counter, the thinking placeholder and the agent. The order
    # is pinned by a source-level test, because every one of those still
    # "works" when it is wrong.
    if isinstance(channel, discord.DMChannel):
        if await relay_router.try_route_reply(client, ctx):
            METRICS.increment("relay.replies_routed")
            return
    elif not _addressed(ctx):
        return
    elif not ctx.content and not _named(ctx):
        # By his role, whose mention would be among the words, had he any.
        await channel.send(NAME_ME.format(him=client.user.mention), **_in_reply_to(ctx))
        return

    # Recorded AFTER the early returns, not before. Above the self-check this
    # ran for every message Fritz himself sent, so the bot account had an alias
    # row in user_aliases — it was recorded as one of its own users. It also
    # fired for ambient guild chatter the bot was never addressed in, quietly
    # building a roster of people who had not interacted with it at all.
    identity_store.record(user_id, author, "discord")

    # A GW2 key is answered here and goes no further: not to the agent (which
    # refuses it too), and not through the attachments below.
    if secret_shaped(ctx.content):
        await _refuse_pasted_key(ctx)
        return

    METRICS.increment("discord_messages")
    with discord_turns.taking(ctx.id, ctx.author.id) as turn, discord_status.LINE.attending():
        await _answer(ctx, turn, user_id, author)


# Said where he was stopped: beneath what he had written, or in its place.
STOPPED = "*I stopped there, as asked.*"
STOPPED_UNSAID = "*Very well. I shall say no more of it.*"


async def _answer(ctx, turn: discord_turns.Turn, user_id: str, author: str) -> None:
    """on_message's answer to a message that is for the agent, for as long as
    `turn` isn't stopped and its message is there."""
    forwarded = await discord_reading.forwarded(ctx, turn)
    if forwarded is None:
        return                  # answered with what they said of it, which came just after
    request_id = str(uuid.uuid4())[:8]
    logger.info("Incoming message %s from %s", request_id, author)

    # He would leave for want of anything to say, as he listens to a recording.
    if call := discord_voice.staying_in(ctx.channel):
        call.stay()
    read = discord_reading.Reading()
    try:
        replied = discord_reading.replied_to(ctx)
        if ctx.attachments or forwarded or getattr(replied, "attachments", None):
            logger.info("Processing %d attachment(s) and %d forwarded message(s) for %s",
                        len(ctx.attachments), len(forwarded), request_id)
            # Fetched and listened to before anything is said: a long voice
            # note was met with silence until then.
            async with _typing(ctx.channel):
                await discord_reading.read(read, ctx, forwarded, client.user, user_id, speech_to_text)
        else:
            await discord_reading.read(read, ctx, forwarded, client.user, user_id, speech_to_text)
        aloud = await _answer_to(read, ctx, turn, user_id, author, request_id)
    finally:
        # However it went, Discord gone or he himself stopped: what somebody
        # else sent them isn't to stay here. And before the voice, which takes
        # a while.
        _cleanup_temp_files(read.fetched, request_id)
    if aloud:
        await _say_it_too(*aloud)


async def _answer_to(read: discord_reading.Reading, ctx, turn: discord_turns.Turn, user_id: str, author: str,
                     request_id: str) -> tuple | None:
    """The answer to what was `read`, written. What _say_it_too is to say
    aloud besides, if he is to."""
    if turn.withdrawn:
        return None
    channel = ctx.channel
    loop = asyncio.get_running_loop()

    # A key in a text file, or in what was forwarded, as one they typed
    # (on_message): it goes no further.
    held = read.held or next((text for text in (read.words, read.quoted) if secret_shaped(text)), None)
    if held or read.refusal:
        if held:
            await _refuse_pasted_key(ctx, held)
        else:
            METRICS.increment("discord_nothing_to_read")
            await ctx.channel.send(read.refusal, **_in_reply_to(ctx))
        return None

    # Spoken to, he answers aloud as well: a voice note alone, not one that
    # came with typed words or a picture, nor one of somebody else's. And
    # whatever is asked in the chat of the voice channel he stays in.
    source = MessageSource.DISCORD_TEXT_AND_IMAGE if len(read.images) > read.earlier else MessageSource.DISCORD_TEXT
    note = _speaker_for(ctx) if read.spoken else None
    call = discord_voice.staying_in(channel)
    speaker = note or (speech.voice() if call and voice_message.possible() else None)
    if speaker:
        source = MessageSource.DISCORD_VOICE_NOTE if read.spoken else MessageSource.DISCORD_VOICE_CHAT
    if call:
        call.stay()

    thinking = f"✍️ *Analyzing {len(read.images)} image(s)...*" if read.images else THINKING
    in_reply = _in_reply_to(ctx)
    status_msg = await discord_seals.sent(lambda: ctx.channel.send(
        discord_seals.dressed(thinking), view=discord_turns.stop_button(turn), **in_reply))

    streaming_handler = StreamingMessageHandler(status_msg, loop, quiet_links=google_mcp.quiet_links(user_id),
                                                in_reply=in_reply)
    turn.shows(streaming_handler, channel.id)
    if turn.withdrawn:          # as that was being sent
        await streaming_handler.withdraw()
        return None
    own_words = await _write(
        streaming_handler, read, turn, user_id, author, request_id,
        source=source, channel_id=channel.id, channel_key=str(channel.id),
        # Only the person asking reads a DM's reply; everyone in the
        # channel reads a guild one's (gw2_tools.gate).
        private=isinstance(channel, discord.DMChannel),
        about=[discord_reading.place(channel, ctx.guild)],
        sent_at=ctx.created_at.timestamp(),
        relay=_relay_turn(ctx, user_id),
        polls=discord_polls.Here(ctx, loop) if ctx.guild is not None else None,
        events=discord_events.Here(ctx, loop) if ctx.guild is not None else None,
        plex=await discord_plex.invited(fritz_utils.canonical_user_id("discord", ctx.author.id), ctx.guild and ctx.guild.id),
    )
    return (speaker, own_words, streaming_handler.message, note is not None) if speaker and own_words is not None else None


async def _write(streaming_handler: StreamingMessageHandler, read: discord_reading.Reading, turn: discord_turns.Turn,
                 user_id: str, author: str, request_id: str, *, source: MessageSource, channel_id: int | None,
                 channel_key: str, private: bool, about: list[str], sent_at: float | None = None, relay: dict | None = None,
                 polls: discord_polls.Here | None = None, events: discord_events.Here | None = None, plex: bool = False) -> str | None:
    """His answer to what was `read`, written where `streaming_handler` has
    him thinking. His own words in it, for _say_it_too, or None where there is
    nothing to say aloud: he was stopped, or it went wrong."""
    loop = asyncio.get_running_loop()
    streaming_callback = make_streaming_callback(streaming_handler, loop)
    aloud = True

    def progress_callback(message: str):
        # Was ctx.channel.send: a permanent, un-deleteable message per tool
        # notice — and because these are scheduled onto the loop from a worker
        # thread, they could land BELOW the placeholder they were describing.
        # Now they render inside it and vanish with the reply.
        if not turn.cancel.is_set():        # it says that he is stopping
            asyncio.run_coroutine_threadsafe(streaming_handler.set_status(message), loop)

    try:
        start_time = time.time()
        response_data = await run_blocking(
            ask_stuff,
            read.words, source, user_id,
            progress_callback, streaming_callback,
            read.images,
            workspace_store.get(user_id),
            channel_id,
            schedule_manager,
            display_name=author,
            channel_key=channel_key,
            surface="discord",
            private=private,
            relay=relay,
            polls=polls,
            events=events,
            plex=plex,
            discord_id=turn.asker,
            cancel_event=turn.cancel,
            about="\n".join([*about, *read.about()]),
            quoted=read.quoted,
            answering=read.answering,
            sent_at=sent_at,
            earlier_images=read.earlier,
        )
        METRICS.record_latency("ask_stuff", time.time() - start_time)
    except Exception as e:
        discord_status.LINE.doubt()
        response_data = {"text": fritz_error("ask_stuff", e, note=why_not(e))}
        aloud = False

    logger.debug("Response data for %s: %s", request_id, response_data)

    if turn.withdrawn:
        # Again, in case Discord wasn't there as the message went.
        await streaming_handler.withdraw()
        return None
    turn.answered = True

    # One he was told to stop, by whoever may, is no news to call anyone for.
    ping = time.monotonic() - turn.began > _LOOKED_AWAY_S and not turn.cancel.is_set()

    if response_data and response_data.get("interrupted"):
        said = response_data["text"].removesuffix(INTERRUPTED_MARK.strip()).rstrip()
        why, alone = (discord_turns.CALLED_AWAY,) * 2 if turn.called_away else (STOPPED, STOPPED_UNSAID)
        original_response = discord_turns.beneath(said, why) if said else alone
        own_words, image_paths, aloud = original_response, [], False
    elif not response_data or not response_data.get("text"):
        original_response = (
            "I find I have nothing whatsoever to say on the matter. "
            "A rare occurrence, and not one I intend to dwell upon. Do try again."
        )
        own_words = original_response
        image_paths = []
    else:
        original_response = response_data["text"]
        own_words = response_data.get("own_words", original_response)
        image_paths = response_data.get("image_paths", [])
    if original_response not in (STOPPED_UNSAID, discord_turns.CALLED_AWAY):
        # What he couldn't read of it, in small print: not for him to forget
        # to mention, nor to be read out.
        original_response += read.beneath()

    pictures = []
    for image_path in image_paths:
        try:
            with open(image_path, "rb") as made:
                pictures.append((os.path.basename(image_path), made.read()))
        except Exception as e:
            METRICS.record_error("image_load", e)
            logger.warning("Error loading image file %s: %s", image_path, e)

    # final_update owns chunking now; this used to duplicate that logic.
    await streaming_handler.final_update(original_response, pictures, ping)
    for message_id in streaming_handler.sent:
        discord_turns.answered(message_id, turn.asker)
    return own_words if aloud else None


THINKING = "✍️ *Mister Fritz is thinking...*"
# Discord takes answers to a command for fifteen minutes from its use. The
# last of them is to say where the answer will come instead.
_COMMAND_OPEN_S = 14 * 60.0
TOO_SLOW = ("✍️ *This is taking longer than Discord gives me to answer a command, sir. "
            "The answer will come to you as a direct message.*")
# How much of what they asked stands above the answer.
_ASKED_CHARS = 200


class _CommandAnswer:
    """The message a command is answered in, for StreamingMessageHandler to
    write in as in any other. What he sends after it, "in its channel", those
    see who see it: whoever used the command alone, where it is `ephemeral`.

    Discord doesn't take a change of either for ever, so an answer that isn't
    there by then goes to them as a direct message (runs_out)."""

    def __init__(self, interaction: discord.Interaction, message_id: int | None, ephemeral: bool) -> None:
        self.id, self.channel = message_id, self
        self._interaction, self._ephemeral = interaction, ephemeral
        self.late = False

    async def edit(self, *, suppress: bool = False, **what) -> None:
        """`suppress` is a message's own: the library has none for this. It is
        sent without link previews to begin with, and stays so."""
        if not self.late:
            try:
                await self._interaction.edit_original_response(**what)
                return
            except discord.HTTPException as e:
                self._sees_if_late(e)
        raise _Late

    async def send(self, *text, nonce: int | None = None, **what):
        """`nonce` is a message's own, as `suppress` is an edit's. So a piece
        here may be there twice, where only Discord's answer to it was lost."""
        if self.late:
            return await self._interaction.user.send(*text, nonce=nonce, **what)
        try:
            return await self._interaction.followup.send(*text, ephemeral=self._ephemeral, wait=True, **what)
        except discord.HTTPException as e:
            self._sees_if_late(e)
        raise _JustLate

    def _sees_if_late(self, e: discord.HTTPException) -> None:
        """Raises `e` again, but where it says that the time is up: his answer
        was there in time, and Discord wasn't. "Unknown Webhook", "Invalid
        Webhook Token"."""
        if e.code not in (10015, 50027):
            raise e
        self.late = True

    async def runs_out(self, handler: StreamingMessageHandler) -> None:
        """While he writes: say so before it is too late to. The button that
        stops him goes, since it couldn't be taken away later."""
        await asyncio.sleep(_COMMAND_OPEN_S)
        if handler.closed:
            return              # the answer is on its way
        self.late = True
        while handler.is_updating:
            await asyncio.sleep(0.1)
        try:
            await self._interaction.edit_original_response(content=handler.head + discord_seals.dressed(TOO_SLOW), view=None)
        except _DISCORD_AWAY as e:
            logger.warning("It couldn't be said that an answer comes later: %s: %s", type(e).__name__, e)


async def _answer_command(interaction: discord.Interaction, words: str, alone: bool,
                          file: discord.Attachment | None, user_id: str, author: str, *,
                          chosen: discord.Message | None = None) -> None:
    """The answer to /ask (plan 23, R24): a turn like that of a message to
    him, but seen by whoever asked alone if that is how they asked (`alone`).
    What they asked stands above it: Discord says only that they used /ask.
    Or to *Ask Fritz about this* (R23), on the message they have `chosen`."""
    in_a_dm = isinstance(interaction.channel, discord.DMChannel)
    # What one person sees goes when they next start Discord. In a DM nobody
    # else is there to see it, and it can stay with the rest.
    ephemeral = alone and not in_a_dm
    quiet = google_mcp.quiet_links(user_id)
    asked = relay_format.inert(words[:_ASKED_CHARS]) + ("…" if len(words) > _ASKED_CHARS else "")
    if chosen is not None:
        asked = f"[About this message]({chosen.jump_url})" + (f": {asked}" if asked else "")
    head = f"> {asked}\n"
    request_id = str(uuid.uuid4())[:8]
    logger.info("Incoming %s %s from %s", "/ask" if chosen is None else "question about a message", request_id, author)
    with discord_turns.taking(interaction.id, interaction.user.id) as turn, discord_status.LINE.attending():
        # At once, and not put off: it has the button that stops him, and what
        # is sent now without link previews stays without.
        shown = await discord_seals.sent(lambda: interaction.response.send_message(
            head + discord_seals.dressed(THINKING), view=discord_turns.stop_button(turn), ephemeral=ephemeral,
            suppress_embeds=quiet))
        answer = _CommandAnswer(interaction, shown.message_id, ephemeral)
        handler = StreamingMessageHandler(answer, asyncio.get_running_loop(), quiet_links=quiet, head=head)
        turn.shows(handler, None if ephemeral else interaction.channel_id)
        running_out = asyncio.create_task(answer.runs_out(handler))
        read = discord_reading.Reading()
        try:
            if chosen is None:
                await discord_reading.read_command(read, words, [file] if file else [], user_id, speech_to_text)
            else:
                await discord_reading.read_chosen(
                    read, chosen, words, discord_reading.whose(chosen, client.user, interaction.user), user_id, speech_to_text)
            if read.held or secret_shaped(read.words) or secret_shaped(read.quoted):
                METRICS.increment("pasted_key_refused")
                said = with_gw2_pointer(PASTED_KEY_REPLY) if chosen is None else discord_reading.refuses_key(chosen, interaction.user)
                await handler.final_update(discord_answers.linked(said))
            elif read.refusal:
                await handler.final_update(read.refusal)
            else:
                about = [discord_reading.place(interaction.channel, interaction.guild, alone=ephemeral)]
                channel_id, channel_key = interaction.channel_id, str(interaction.channel_id)
                if ephemeral:
                    # Where each channel has its own conversation, that of what
                    # he says to all there isn't this one.
                    channel_key += "-private"
                if ephemeral or not (in_a_dm or may_write_there(interaction)):
                    # A reminder he sets is posted in the turn's channel: not
                    # where all would see it, nor where he can only answer.
                    channel_id = await _dm_of(interaction.user)
                    about += [discord_reading.REMINDS_BY_DM] if channel_id else []
                if cannot := discord_reading.not_from_a_command(not in_a_dm, relay_tool_on()):
                    about.append(cannot)
                # A picture in the message they chose isn't one they sent.
                sent = bool(read.images) and chosen is None
                await _write(handler, read, turn, user_id, author, request_id,
                             source=MessageSource.DISCORD_TEXT_AND_IMAGE if sent else MessageSource.DISCORD_TEXT,
                             channel_id=channel_id, channel_key=channel_key, private=ephemeral or in_a_dm, about=about,
                             sent_at=interaction.created_at.timestamp(),
                             plex=await discord_plex.invited(fritz_utils.canonical_user_id("discord", interaction.user.id), interaction.guild_id))
            # A refusal is an answer too: to a press of Stop as it comes.
            for message_id in handler.sent:
                discord_turns.answered(message_id, turn.asker)
        finally:
            _cleanup_temp_files(read.fetched, request_id)
            if answer.late:
                await running_out
            else:
                running_out.cancel()


async def _dm_of(user) -> int | None:
    """The direct messages with `user`, by number, or None if Discord won't
    say: he can set no reminder then."""
    try:
        return (await user.create_dm()).id
    except _DISCORD_AWAY as e:
        logger.warning("Their direct messages couldn't be had: %s: %s", type(e).__name__, e)
        return None


async def speech_to_text(file_path: str) -> str | None:
    """Thin async wrapper around the Whisper STT module."""
    return await run_blocking(_whisper_transcribe, file_path)


# An exit status of its own, so that whatever started him can tell a setting
# that must be changed from a crash worth trying again.
EXIT_TOKEN_REFUSED = 3

# The waits between his tries while Discord can't be reached: doubled from
# the first to the longest.
_LOGIN_RETRY_FIRST_S = 5.0
_LOGIN_RETRY_LONGEST_S = 60.0

# What the login raises for want of Discord: no network or no DNS (OSError,
# which aiohttp's connection errors mostly are), a connection lost part-way,
# a timeout, or an answer other than the one hoped for, which is Discord's or
# a proxy's. Not LoginFailure, which is Discord refusing the token.
_DISCORD_AWAY = (OSError, aiohttp.ClientError, asyncio.TimeoutError, discord.HTTPException)

# relay_housekeeping's hour, kept by _Waits until he is there.
_RELAY_PURGE_EVERY_S = 3600.0

# The gateway's close code for a token it doesn't know (any more).
_GATEWAY_TOKEN_REFUSED = 4004


class _Waits:
    """The waits between his tries to reach Discord. Relayed messages past
    their days are deleted in them, at once and hourly: relay_housekeeping
    does both only once he is there."""

    def __init__(self) -> None:
        self.next_s, self._purged = _LOGIN_RETRY_FIRST_S, None

    async def next(self) -> None:
        if self._purged is None or time.monotonic() - self._purged >= _RELAY_PURGE_EVERY_S:
            self._purged = time.monotonic()
            try:
                await run_blocking(relay_store.purge_expired)
            except Exception as e:
                logger.error("relay: could not purge expired messages: %s", e)
        await asyncio.sleep(self.next_s)
        self.next_s = min(self.next_s * 2, _LOGIN_RETRY_LONGEST_S)


async def _log_in(token: str) -> None:
    """client.login, tried until Discord answers it.

    client.run gives up at the first failure here, though once connected it
    reconnects for ever. The desk and the web chat are served meanwhile.
    """
    waits = _Waits()
    while True:
        try:
            await client.login(token)
            discord_servers.warn_if_public(client)
            return
        except _DISCORD_AWAY as e:
            logger.warning("Discord can't be reached (%s: %s). Everything else is up; trying again in %d s.",
                           type(e).__name__, str(e)[:200], waits.next_s)
        # login opens a session each time and leaves the last one open.
        # Closing it closes the connector they share, so that is made anew.
        await client.http.close()
        client.http.connector = discord.utils.MISSING
        await waits.next()


async def _connect() -> None:
    """client.connect, begun again until he has had a connection (plan 23,
    R15). After that it makes every next one itself, for ever; but it makes
    each from the last, so where the first fails, as with Discord's gateway
    down just after the login, it ends in an AttributeError of its own
    (discord.py's issue 10520).
    """
    waits = _Waits()
    while True:
        try:
            return await client.connect()
        except AttributeError as e:
            lost = e.__context__        # what it was dealing with
            if client.ws is not None or lost is None:
                raise
            why = f"{type(lost).__name__}: {str(lost)[:200]}"
            del lost                    # it holds on to that try's socket
        logger.warning("Discord let him log in and then not connect (%s). Everything else is up; trying again in %d s.",
                       why, waits.next_s)
        await waits.next()


class _Stop:
    """A stop asked for from another thread, perhaps before there is anything
    running to stop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel = None
        self.asked = False

    def ask(self) -> None:
        with self._lock:
            self.asked = True
            if self._cancel is not None:
                self._cancel()

    def reaches(self, cancel) -> None:
        """What ask() calls from now on; at once, if it was asked already.
        None once there is nothing left to stop."""
        with self._lock:
            self._cancel = cancel
            if self.asked and cancel is not None:
                cancel()


def stop_when_told(stop: _Stop) -> None:
    """Stop on SIGTERM (`docker compose stop`, systemd, kill) as on Ctrl+C.
    Left as it was, it ended him on the spot, or in a container did nothing
    until Docker killed him ten seconds later: either way he left Discord
    without a word, and his models pinned (prewarm.let_go).

    On a thread, as ask() takes a lock that what the signal broke into may be
    holding."""
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=stop.ask, name="stop", daemon=True).start())


def start_the_desks_reminders() -> None:
    """The reminders set at the desk need no Discord (plan 22): one is due
    whether or not he can log in, which with no network is not for a while.
    On his loop, which the scheduler keeps; on_ready adds the schedules."""
    if schedule_manager is None:
        return
    try:
        schedule_manager.start(desk_only=True)
    except Exception:
        logger.exception("The desk's reminders could not start before the login; they do once he is logged in")


# Of the ten seconds the desktop app and Docker give him to stop: for the
# answers under way to end by themselves, and for the last words of the rest.
# His models are let go of in what is left (prewarm.let_go).
LEAVE_OFF_S = 3.0
LAST_WORDS_S = 2.0


async def _leave_off() -> None:
    """He is told to stop: every turn under way is, and each answer he was
    writing on Discord says so. Finished first, one would hold him up beyond
    those ten seconds: he was killed, with his models left pinned and "is
    thinking..." there for good."""
    loop = asyncio.get_running_loop()
    try:
        discord_turns.call_away()
        if under_way := stop_turns():
            logger.info("Told to stop, so %d turn(s) under way stop as well.", under_way)
        until = loop.time() + LEAVE_OFF_S
        while discord_status.LINE.busy() and loop.time() < until:
            await asyncio.sleep(0.05)
        async with asyncio.timeout(LAST_WORDS_S):
            await discord_turns.last_words()
    except Exception as e:              # a TimeoutError among them
        logger.warning("Not every answer under way could say that he was called away: %s", type(e).__name__)


def run_discord(token: str, stop: _Stop) -> int:
    """client.run, but for how it begins (_log_in, _connect) and how it ends:
    an exit status, and words rather than a traceback for what Discord refuses.

    No log handler is set up for discord.py, as client.run would by default:
    its loggers would then write each record a second time, in their own
    format and never as JSON. Its records go only through root's handler,
    masked as they are made (init_logging's record factory), at the level
    init_logging's QUIET_LOGGERS holds.
    """
    async def _run() -> None:
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        stop.reaches(lambda: loop.call_soon_threadsafe(task.cancel))
        try:
            async with client:
                try:
                    start_the_desks_reminders()
                    await _log_in(token)
                    await _connect()
                except asyncio.CancelledError:
                    # Before the client closes, and nothing more can be said.
                    await _leave_off()
                    raise
        finally:
            stop.reaches(None)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass                            # Ctrl+C: the client is closed by now
    except asyncio.CancelledError:
        if not stop.asked:
            raise
    except (discord.LoginFailure, discord.ConnectionClosed) as e:
        # A token reset while he runs is refused by the gateway instead, when
        # he next connects to it.
        if isinstance(e, discord.ConnectionClosed) and e.code != _GATEWAY_TOKEN_REFUSED:
            raise
        logger.error("Discord refused DISCORD_BOT_TOKEN. Copy it again from your application's Bot page in the "
                     "Developer Portal (Reset Token makes a new one), and start him again.")
        return EXIT_TOKEN_REFUSED
    return 0


if __name__ == '__main__':
    # Arguments used to vanish here. The release smoke test ran
    # `docker run <image> python local-sim/mock_fritz.py`, and an exec-form
    # ENTRYPOINT APPENDS what docker run is given rather than replacing it —
    # so the real command was `python main_discord.py python
    # local-sim/mock_fritz.py` and this block read none of it. The container
    # booted the actual bot, failed the Discord login on a placeholder token
    # and died, while the step that asked for a mock server looked reasonable.
    # Unknown arguments are an error now, so that mistake cannot be silent.
    args = sys.argv[1:]
    if args == ["--preflight"]:
        # Prove this image boots: everything the entrypoint does except
        # connecting to Discord. See preflight.py for what and why.
        import preflight
        sys.exit(preflight.main())
    if args:
        sys.exit(f"main_discord.py takes --preflight or nothing, not {args}")
    validate_config()
    # One brain per memory store, taken before anything listens or logs in:
    # main_local and main_telegram take the same lock, so whichever starts
    # second refuses and names the first. --preflight does not take it: it
    # checks the image and never runs the brain.
    try:
        brain_lock.hold("main_discord.py", CHROMA_DB_PATH)
    except brain_lock.BrainBusy as e:
        logger.error("%s", e)
        sys.exit(1)
    traces.tidy()
    uploads.sweep()
    # Before anything starts a child of its own (lifeline.py says why).
    stopping = _Stop()
    lifeline.watch(stopping.ask)
    stop_when_told(stopping)
    # The owner's Google (read-only), loaded on a thread of its own: nothing
    # unless GOOGLE_MCP_ENABLED.
    google_mcp.start()
    # Guild Wars 2's item and achievement indexes, each built or brought up
    # to date on a thread of its own: nothing unless GW2_ENABLED and somebody
    # has a key.
    gw2_items.start()
    gw2_achievements.start()
    # How the Plex server on this PC stands, said in the log: nothing unless
    # PLEX_ENABLED.
    plex_client.start()
    start_metrics_server()
    # The models he pins are pinned while he runs, and no longer. Not sooner:
    # a brain that could not start has pinned none.
    let_go_at_the_end()
    start_what_needs_no_discord()
    sys.exit(run_discord(DISCORD_BOT_TOKEN, stopping))
