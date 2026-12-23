import asyncio
import contextlib
import logging
import os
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
from bot_adapters import fritz_error, run_blocking, split_into_chunks  # noqa: F401 — split_into_chunks re-exported for tests
from bot_commands import FritzCommands, GW2Commands, handle_tree_error
import brain_lock
import discord_servers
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
    safe_user_token,
    secret_shaped,
    validate_config,
)
import identity_store
from mister_fritz import ask_stuff
from observability import METRICS, init_logging, start_metrics_server
from prewarm import configured_models, prewarm_models
import relay_agent
import relay_router
import relay_service
import relay_store
from scheduler import ScheduleManager
# stt is safe at module level: it imports pydub (core) and defers the Whisper
# model itself. tts is NOT — see the deferred import in on_ready.
from stt import transcribe as _whisper_transcribe
import workspace_store

init_logging()
logger = logging.getLogger(__name__)


class StreamingMessageHandler:
    """Manages incremental Discord message updates with rate limiting."""

    def __init__(self, message: discord.Message, loop: asyncio.AbstractEventLoop,
                 min_update_interval: float = DISCORD_STREAM_MIN_INTERVAL, quiet_links: bool = False):
        self.message = message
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

    def _compose(self, body: str) -> str:
        """Render the status line plus the streamed body, tail-windowed to fit.

        The old `[:2000]` head-truncation froze the visible text the moment a
        reply passed the cap — the user watched a stationary prefix while
        tokens kept arriving. A tail window keeps the newest text on screen;
        the complete reply is delivered by final_update's chunking.
        """
        head = f"{self.status_text}\n\n" if self.status_text else ""
        room = 2000 - len(head)
        if len(body) > room:
            body = "…" + body[-(room - 1):]
        return head + body

    async def set_status(self, status: str | None):
        """Show or clear the progress line inside the placeholder message."""
        self.status_text = status
        await self.update_text(self.pending_text or self.current_text)

    async def update_text(self, new_text: str):
        """Update the message with new text, respecting rate limits."""
        if self.gave_up:
            # The placeholder is gone or unreachable. Without this, every
            # token in the rest of the stream would mount another attempt.
            return
        self.pending_text = new_text
        if not self.is_updating:
            self.is_updating = True
            await self._perform_update()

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
                try:
                    await self.message.edit(content=rendered, **self.quiet_edit)
                    self.current_text = body
                    self.current_rendered = rendered
                    self.last_update_time = time.time()
                    self.pending_text = None
                except (discord.NotFound, discord.Forbidden) as e:
                    # Both are HTTPException subclasses, so the handler below
                    # used to retry them — forever. The message has been
                    # deleted, or this channel is no longer writable: no number
                    # of attempts changes either, and pending_text was never
                    # cleared, so the loop re-rendered the same edit every two
                    # seconds for the life of the process. final_update waits
                    # on is_updating, so the turn never completed at all.
                    logger.warning("Placeholder is beyond editing (%s): %s",
                                   type(e).__name__, e)
                    self.gave_up = True
                    self.is_updating = False
                    return
                except discord.errors.HTTPException as e:
                    attempts += 1
                    logger.warning("Error editing message (attempt %d of %d): %s",
                                   attempts, self.MAX_EDIT_ATTEMPTS, e)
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

    async def final_update(self, final_text: str, files: list = None):
        """Deliver the complete reply: the placeholder gets chunk 1, the rest follow.

        Chunking lives here rather than in on_message, which used to re-chunk
        the same text a second time with its own copy of the logic.
        """
        while self.is_updating:
            await asyncio.sleep(0.1)
        # The progress line disappears along with the reply it described.
        self.status_text = None
        chunks = split_into_chunks(final_text) or [final_text]
        try:
            try:
                await self.message.edit(content=chunks[0], **self.quiet_edit)
            except (discord.NotFound, discord.Forbidden) as e:
                # The placeholder is gone — usually because somebody deleted
                # it mid-reply. The answer still exists and the channel is
                # usually still writable, so send it rather than dropping the
                # reply along with the message that was announcing it.
                logger.warning("Placeholder unusable (%s); sending the reply "
                               "to the channel instead", type(e).__name__)
                self.gave_up = True
                await self.message.channel.send(chunks[0], **self.quiet_send)
            for chunk in chunks[1:]:
                await self.message.channel.send(chunk, **self.quiet_send)
            if files:
                await self.message.channel.send(files=files)
        except discord.errors.HTTPException as e:
            logger.warning("Error in final update: %s", e)


def _relay_turn(ctx, user_id: str) -> dict | None:
    """The relay tool's part of this turn (ask_stuff's `relay`): who wrote
    it, in which server, the words they typed (relay_agent.typed_words:
    without Discord's markup or Fritz's names), and the members they
    mentioned by typing them (raw_mentions: not a reply's ping), with what
    those answer to. The tool sends only to a name in those
    (agent_tools.named_in). None for a turn with neither, a voice note
    alone: its transcript is no one's typing, so the tool is not offered."""
    me = client.user
    my_id = getattr(me, "id", None)
    raw = set(ctx.raw_mentions)
    typed = [m for m in ctx.mentions if m.id in raw and m.id != my_id][:relay_agent.MAX_MENTIONS]
    guild = ctx.guild
    text = relay_agent.typed_words(
        ctx.content, relay_agent.own_names(me, guild.me if guild is not None else None))
    if not text and not typed:
        return None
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


async def _refuse_pasted_key(ctx) -> None:
    """Answer a message holding a GW2 key (secret_shaped) instead of the turn.

    In a guild channel the message is deleted when Fritz may (Manage Messages)
    and it holds the key whole, with no white space in it: a key broken across
    lines is likelier something else. The answer says whether it went. A DM
    is the sender's own, and Discord lets no bot delete it.
    """
    METRICS.increment("pasted_key_refused")
    reply = PASTED_KEY_REPLY
    if ctx.guild is not None:
        said = KEY_MESSAGE_KEPT
        if secret_shaped(ctx.content, whole=True):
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
    await ctx.channel.send(with_gw2_pointer(reply))


command_prefix = "$"


def make_client() -> commands.Bot:
    """The bot, with what holds for all he says and every command he has
    (plan 23, D2)."""
    return commands.Bot(
        command_prefix=command_prefix,
        # The events he uses, and no others. One that is missing fails without
        # a word, so a feature that needs another adds it here, and to
        # tests/test_discord_client.py, which says what each is for.
        intents=discord.Intents(guilds=True, guild_messages=True, dm_messages=True, message_content=True,
                                voice_states=True),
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
# in on_ready as plan 12 first said. on_ready loads TTS (~17 s) before add_cog,
# and every press in that window would have matched nothing and been dropped
# without a word; on a reconnect, add_cog raises before any line after it
# runs. Registration needs no event loop and survives every READY. A missed
# one is invisible until the next restart and then breaks every relayed DM
# ever sent — so on_ready checks it, and tests/test_relay_buttons.py imports
# this module and checks it too. Also adds the listener that handles [Reply]
# form submissions.
relay_router.install(client)

sayer = None
schedule_manager = None
_schedules_started = False
_models_prewarmed = False


def start_what_needs_no_discord() -> None:
    """The admin panel, with the web chat and the desk's /companion, and the
    models warmed. Started before Discord's login, so a Discord that can't be
    reached (a PC signed in before its Wi-Fi is up) costs only Discord.

    on_ready calls it again on every READY. Each step runs once: the panel's
    guard is in start_admin_panel, because the port belongs to the process
    rather than to its caller.
    """
    global schedule_manager, _models_prewarmed
    if schedule_manager is None:
        # Built for its store, which the panel's Forget, export and
        # /schedules read, as under main_local. on_ready starts it, but for
        # the desk's reminders (start_the_desks_reminders).
        schedule_manager = ScheduleManager(client)
    # No-op if ADMIN_PANEL_PASSWORD is unset.
    start_admin_panel(schedule_manager=schedule_manager)
    if not _models_prewarmed:
        # Pre-warm Ollama in a daemon thread so the first message doesn't pay
        # model-load lag. Once per process: a reconnect does not cool the
        # models, and re-warming three of them costs real GPU time.
        prewarm_models(**configured_models())
        _models_prewarmed = True


@client.event
async def on_ready():
    global sayer, _schedules_started
    relay_router.ensure_installed(client)
    # The relay tool's way onto this loop (relay_service), whether or not it
    # is switched on: mister_fritz offers it only then.
    relay_service.install(asyncio.get_running_loop(), partial(relay_agent.deliver, client))
    # No `loop` binding needed here any more — run_blocking gets its own.
    # on_message still binds one, for run_coroutine_threadsafe in the
    # streaming/progress callbacks; do not remove that one.
    if sayer is None:
        # Both the import AND the construction go into the worker thread.
        #
        # Deferring the import off module scope keeps the [voice] extra
        # optional, but running it here would still execute tts's module body —
        # torch plus TTS.api, ~17s measured — on the event loop. That is long
        # enough to trip discord.py's "heartbeat blocked for more than 10
        # seconds" warning on every boot with [voice] installed. Absent the
        # extra, /voice reports itself unavailable and everything else works.
        def _load_tts():
            from tts import TTSEngine
            return TTSEngine()

        logger.info("Loading TTS engine...")
        try:
            sayer = await run_blocking(_load_tts)
        except ImportError as e:
            logger.warning(
                "TTS unavailable (%s). /voice is disabled; install the [voice] "
                "extra to enable it.", e,
            )
        except Exception:
            # The extra is installed but the engine will not come up: a failed
            # download of the ~2GB XTTS weights, a CUDA OOM, a corrupt model
            # cache, a device string this build does not support. TTSEngine
            # logs and re-raises every one of those, and none is an ImportError.
            #
            # Letting it escape costs the whole boot, not just /voice. Every
            # line below this block would be skipped: no scheduler, no relay
            # housekeeping, no admin panel, no pre-warm, and - the one that
            # looks like a different bug entirely - no add_cog, so the bot
            # logs in and sits there with no slash commands and nothing in the
            # log to connect the two. /voice reporting itself unavailable is
            # the better failure, and the one README.md:157 promises.
            logger.exception(
                "TTS failed to load, so /voice is disabled. Everything else "
                "starts normally; reinstall or reconfigure the [voice] extra "
                "to re-enable it."
            )
        else:
            logger.info("TTS engine ready")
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
    cog = client.get_cog("FritzCommands")
    if cog is None:
        await client.add_cog(FritzCommands(client, sayer, schedule_manager))
        logger.info("Voice channels: %s", discord_voice.readiness(sayer is not None))
    elif cog.sayer is None and sayer is not None:
        # The TTS block above retries while it has not succeeded, and the cog
        # registered on an earlier pass is still holding the None it was given
        # then. Without this the retry could never take effect: /voice would
        # report itself unavailable for the life of the process even after the
        # engine finally came up.
        cog.sayer = sayer
        logger.info("TTS engine attached to the command cog that was already registered")
    if fritz_utils.GW2_ENABLED and client.get_cog("GW2Commands") is None:
        # /gw2 (plan 15, G4) is there only while Guild Wars 2 is on, and the
        # sync below takes it away again once it is off. Guarded like the cog
        # above, and never at the cost of the boot: without it, the rest of
        # Fritz is whole.
        try:
            await client.add_cog(GW2Commands(client))
        except Exception:
            logger.exception("The /gw2 commands could not be added; everything else starts normally.")
    # Backstop for app-command failures raised OUTSIDE the cog (e.g. a stale
    # sync producing CommandNotFound), which the cog hook never sees. It
    # must skip commands that have their own handler - discord.py calls both.
    client.tree.on_error = handle_tree_error
    logger.info("Logged in as %s", client.user)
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
    except Exception as e:
        print(f"Failed to sync commands: {e}")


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


def _addressed(ctx) -> bool:
    """Whether a message in a server is to him: it mentions him (a reply that
    pings him does), or the role Discord gave him there, which it offers
    beside his name. Not discord.py's mentioned_in, which says so of every
    @everyone and @here as well: each announcement was then a turn, and its
    author in the identity roster."""
    if any(user.id == client.user.id for user in ctx.mentions):
        return True
    his = ctx.guild.self_role if ctx.guild is not None else None
    # Its words as well: whether Discord counts it as mentioned, for someone
    # who may not ping that role, its docs don't say.
    return his is not None and (any(role.id == his.id for role in ctx.role_mentions)
                                or his.id in ctx.raw_role_mentions)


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


@client.event
async def on_message(ctx):
    # THE IDENTITY BOUNDARY. Everything downstream keys off `user_id`, which is
    # the immutable snowflake — not the display name, which Discord lets people
    # change at will and which collides across platforms. `author` survives only
    # for the prompt and for filenames.
    user_id = canonical_user_id("discord", ctx.author.id)
    author = ctx.author.display_name or ctx.author.name
    channel = ctx.channel
    message_clean = ctx.clean_content
    if ctx.author == client.user:
        return
    if ctx.content.startswith(command_prefix):
        # Only when it really is one. process_commands swallowed anything
        # starting with "$" — and this bot registers no prefix commands at
        # all, so `$20 plus tip` was dispatched to nothing, logged as
        # CommandNotFound, and dropped. As a reply to a relayed DM that meant
        # the answer was never carried, never given to the agent, and never
        # mentioned to anyone: the one path where someone could be left
        # believing they had answered.
        invoked = ctx.content[len(command_prefix):].split(" ", 1)[0]
        if client.get_command(invoked):
            if secret_shaped(ctx.content):
                # Before any command runs: one could say its text back.
                await _refuse_pasted_key(ctx)
                return
            await client.process_commands(ctx)
            return

    # A reply to a message Fritz carried for someone goes back to them, and
    # never becomes a conversation turn. This sits where it does deliberately:
    # AFTER the self-check, so Fritz's own relay DM cannot route itself, and
    # after the $ prefix check, so a command in a DM stays a command — but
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
    request_id = str(uuid.uuid4())[:8]
    logger.info("Incoming message %s from %s", request_id, author)

    loop = asyncio.get_running_loop()

    user_image_paths = []
    temp_audio_paths = []          # tracked so they can be cleaned up
    # Three separate facts about the audio attachments, because one value
    # cannot carry them: whether there were any, the best transcript obtained,
    # and whether any clip failed outright. transcribe returns "" for a clip
    # with no speech and None only for a failure.
    had_audio = False
    voice_text = ""
    voice_failed = False
    source = MessageSource.DISCORD_TEXT
    if ctx.attachments:
        logger.info("Processing %d attachment(s) for %s", len(ctx.attachments), request_id)
        # Fetched and listened to before anything is said: a long voice note
        # was met with silence until then.
        async with _typing(ctx.channel):
            for attachment in ctx.attachments:
                if attachment.content_type and attachment.content_type.startswith('image/'):
                    source = MessageSource.DISCORD_TEXT_AND_IMAGE
                    try:
                        os.makedirs("temp_images", exist_ok=True)
                        file_path = os.path.join("temp_images", f"{safe_user_token(user_id)}_{attachment.id}_{attachment.filename}")
                        await attachment.save(file_path)
                        user_image_paths.append(file_path)
                        logger.info("Saved image %s for %s", file_path, request_id)
                    except Exception as e:
                        METRICS.record_error("attachment_save", e)
                        logger.warning("Error saving image attachment: %s", e)
                elif attachment.content_type and attachment.content_type.startswith('audio/'):
                    # The image branch above already had this try/except; without
                    # it a save or transcription failure escaped on_message
                    # entirely and the user got no reply at all.
                    try:
                        os.makedirs("temp_audio", exist_ok=True)
                        file_path = os.path.join("temp_audio", f"{safe_user_token(user_id)}_{attachment.id}_{attachment.filename}")
                        await attachment.save(file_path)
                        temp_audio_paths.append(file_path)
                        logger.info("Saved audio %s for %s", file_path, request_id)
                        had_audio = True
                        heard = await speech_to_text(file_path)
                        if heard is None:
                            voice_failed = True
                        elif heard:
                            # Keep the first clip that actually said something, so
                            # one unreadable attachment cannot mask a good one.
                            voice_text = voice_text or heard
                        if voice_text and not message_clean:
                            message_clean = voice_text
                        # How much at INFO, the words only at DEBUG (as stt's
                        # own): they are the speaker's, and may ask for his mail.
                        logger.info("Voice text: %s", "unreadable" if heard is None else f"{len(heard)} characters")
                        logger.debug("Voice text: %r", heard)
                    except Exception as e:
                        METRICS.record_error("attachment_audio", e)
                        logger.warning("Error handling audio attachment: %s", e)

    # A voice note that IS the message, and could not be read, is the only
    # thing there is to answer. message_clean was left as None or "" here and
    # went to the agent as the prompt, so Fritz replied to nothing at all with
    # no hint that he had not heard anything.
    #
    # A clip that arrives alongside text is different: there is still a message
    # to answer, and interrupting it to report the attachment would be worse
    # than answering what was legible. That case keeps its log line.
    if had_audio and not message_clean:
        await ctx.channel.send(
            "I could not make out a word of that, sir. Do send it again, or "
            "put it in writing."
            if voice_failed else
            "There is no speech in that recording, sir. Silence has its place, "
            "but I cannot answer it."
        )
        _cleanup_temp_files(user_image_paths + temp_audio_paths, request_id)
        return

    if user_image_paths:
        status_msg = await ctx.channel.send(f"✍️ *Analyzing {len(user_image_paths)} image(s)...*")
    else:
        status_msg = await ctx.channel.send("✍️ *Mister Fritz is thinking...*")

    streaming_handler = StreamingMessageHandler(status_msg, loop, quiet_links=google_mcp.quiet_links(user_id))
    streaming_callback = make_streaming_callback(streaming_handler, loop)

    def progress_callback(message: str):
        # Was ctx.channel.send: a permanent, un-deleteable message per tool
        # notice — and because these are scheduled onto the loop from a worker
        # thread, they could land BELOW the placeholder they were describing.
        # Now they render inside it and vanish with the reply.
        asyncio.run_coroutine_threadsafe(streaming_handler.set_status(message), loop)

    try:
        start_time = time.time()
        response_data = await run_blocking(
            ask_stuff,
            message_clean, source, user_id,
            progress_callback, streaming_callback,
            user_image_paths,
            workspace_store.get(user_id),
            ctx.channel.id,
            schedule_manager,
            display_name=author,
            channel_key=str(ctx.channel.id),
            # Only the person asking reads a DM's reply; everyone in the
            # channel reads a guild one's (gw2_tools.gate).
            surface="discord",
            private=isinstance(channel, discord.DMChannel),
            relay=_relay_turn(ctx, user_id),
            discord_id=ctx.author.id,
        )
        METRICS.record_latency("ask_stuff", time.time() - start_time)
    except Exception as e:
        await status_msg.edit(content=fritz_error("ask_stuff", e))
        _cleanup_temp_files(user_image_paths + temp_audio_paths, request_id)
        return

    logger.debug("Response data for %s: %s", request_id, response_data)

    if not response_data or not response_data.get("text"):
        original_response = (
            "I find I have nothing whatsoever to say on the matter. "
            "A rare occurrence, and not one I intend to dwell upon. Do try again."
        )
        image_paths = []
    else:
        original_response = response_data["text"]
        image_paths = response_data.get("image_paths", [])

    files = []
    for image_path in image_paths:
        try:
            files.append(discord.File(image_path))
        except Exception as e:
            METRICS.record_error("image_load", e)
            logger.warning("Error loading image file %s: %s", image_path, e)

    # final_update owns chunking now; this used to duplicate that logic.
    await streaming_handler.final_update(original_response, files)

    _cleanup_temp_files(user_image_paths + temp_audio_paths, request_id)


async def speech_to_text(file_path: str) -> str | None:
    """Thin async wrapper around the Whisper STT module."""
    return await run_blocking(_whisper_transcribe, file_path)


# Exit statuses of their own, so that whatever started him can tell a setting
# that must be changed from a crash worth trying again.
EXIT_TOKEN_REFUSED = 3
EXIT_INTENT_OFF = 4

# The waits between tries to log in while Discord can't be reached: doubled
# from the first to the longest.
_LOGIN_RETRY_FIRST_S = 5.0
_LOGIN_RETRY_LONGEST_S = 60.0

# What the login raises for want of Discord: no network or no DNS (OSError,
# which aiohttp's connection errors mostly are), a connection lost part-way,
# a timeout, or an answer other than the one hoped for, which is Discord's or
# a proxy's. Not LoginFailure, which is Discord refusing the token.
_DISCORD_AWAY = (OSError, aiohttp.ClientError, asyncio.TimeoutError, discord.HTTPException)

# relay_housekeeping's hour, kept by _log_in while there is no login.
_RELAY_PURGE_EVERY_S = 3600.0

# The gateway's close code for a token it doesn't know (any more).
_GATEWAY_TOKEN_REFUSED = 4004


async def _log_in(token: str) -> None:
    """client.login, tried until Discord answers it.

    client.run gives up at the first failure here, though once logged in it
    reconnects for ever. The desk and the web chat are served meanwhile, and
    relayed messages past their days are deleted, at once and hourly:
    relay_housekeeping does both only once he is logged in.
    """
    wait, purged = _LOGIN_RETRY_FIRST_S, None
    while True:
        try:
            await client.login(token)
            discord_servers.warn_if_public(client)
            return
        except _DISCORD_AWAY as e:
            logger.warning("Discord can't be reached (%s: %s). Everything else is up; trying again in %d s.",
                           type(e).__name__, str(e)[:200], wait)
        # login opens a session each time and leaves the last one open.
        # Closing it closes the connector they share, so that is made anew.
        await client.http.close()
        client.http.connector = discord.utils.MISSING
        if purged is None or time.monotonic() - purged >= _RELAY_PURGE_EVERY_S:
            purged = time.monotonic()
            try:
                await run_blocking(relay_store.purge_expired)
            except Exception as e:
                logger.error("relay: could not purge expired messages: %s", e)
        await asyncio.sleep(wait)
        wait = min(wait * 2, _LOGIN_RETRY_LONGEST_S)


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


def run_discord(token: str, stop: _Stop) -> int:
    """client.run, but for its first login (_log_in) and how it ends: an exit
    status, and words rather than a traceback for what Discord refuses.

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
                start_the_desks_reminders()
                await _log_in(token)
                await client.connect()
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
    except discord.PrivilegedIntentsRequired:
        logger.error("Discord refused the connection: the bot's Message Content Intent is off. Turn it on on your "
                     "application's Bot page in the Developer Portal, and start him again.")
        return EXIT_INTENT_OFF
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
    # Before anything starts a child of its own (lifeline.py says why).
    stopping = _Stop()
    lifeline.watch(stopping.ask)
    # The owner's Google (read-only), loaded on a thread of its own: nothing
    # unless GOOGLE_MCP_ENABLED.
    google_mcp.start()
    # Guild Wars 2's item and achievement indexes, each built or brought up
    # to date on a thread of its own: nothing unless GW2_ENABLED and somebody
    # has a key.
    gw2_items.start()
    gw2_achievements.start()
    start_metrics_server()
    start_what_needs_no_discord()
    sys.exit(run_discord(DISCORD_BOT_TOKEN, stopping))
