import asyncio
import contextlib
import dataclasses
import hashlib
import hmac
import io
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from functools import partial
from typing import Optional

import discord
import httpx
from discord import app_commands
from discord.ext import commands

from bot_adapters import fritz_error, run_blocking, split_into_chunks, why_not
import cards
import daily_lock
import dice
import document_engine
import discord_almanac
import discord_answers
import discord_cards
import discord_games
import discord_ledgers
import discord_parlour
import discord_plex
import discord_reading
import discord_status
import discord_turns
import discord_voice
from discord_answers import linked, say
from discord_colours import VIOLET
from discord_seals import mark
import file_tools
import front_desk
import fritz_utils
from fritz_utils import (
    FAST_OLLAMA_MODEL,
    IMAGE_GEN_MAX_CONCURRENCY,
    MessageSource,
    THINKING_OLLAMA_MODEL,
    TTS_MAX_CONCURRENCY,
    __version__,
    canonical_user_id,
)
import identity_store
# NOTE: `image_generator` and `tts` are deliberately NOT imported here. Both
# pull torch/diffusers/xformers at module level, and bot_commands sits on the
# import path of main_discord — so importing them here makes the entire
# multi-GB GPU stack a hard requirement just to START the bot, even for someone
# who never runs /gen or /voice. They are deferred to the point of use; see
# gen_slash below and speech.load. This mirrors what
# agent_tools.generate_image already does.
from mister_fritz import aside, ask_stuff, relay_tool_on
from observability import METRICS, audit_log, get_health_snapshot
import gw2_client
import gw2_ledgers
import gw2_store
import gw2_tools
import image_guard
import oracle
import plex_guests
import privacy
import scheduler
from scheduler import when as schedule_when
import relay_format
import relay_router
import relay_store
import speech
import traces
import voice_message
import workspace_store

logger = logging.getLogger(__name__)


def _identity(interaction: discord.Interaction) -> str:
    """Canonical id for the invoking user, recording their display name on the
    way past.

    Every slash command used `interaction.user.name` as the storage key, which
    meant a Discord rename orphaned that person's memories, schedules and
    workspace — and a Telegram user with the same handle shared them. This is
    the single conversion point for the whole cog.
    """
    user_id = canonical_user_id("discord", interaction.user.id)
    identity_store.record(
        user_id,
        getattr(interaction.user, "display_name", None) or interaction.user.name,
        "discord",
    )
    return user_id


def _display(interaction: discord.Interaction) -> str:
    """Human-readable name, for prose and card decks — never a storage key."""
    return getattr(interaction.user, "display_name", None) or interaction.user.name


async def _reply_error(interaction: discord.Interaction, operation: str,
                       exc: BaseException | None = None, *,
                       note: str | None = None, record: bool = True) -> None:
    """Send butler-voiced failure copy, whichever response stage the
    interaction is in: to the person alone, unless the command had put off an
    answer for everybody (discord_answers.say)."""
    text = fritz_error(operation, exc, note=note, record=record)
    try:
        await say(interaction, text, ephemeral=True)
    except Exception as e:
        # Exception, not just HTTPException: a transport error here (aiohttp,
        # a timeout) escaped to the cog error handler, which then answered a
        # SECOND time. Not BaseException — cancellation must still propagate.
        logger.warning("Could not deliver error reply for %s: %s",
                       operation, type(e).__name__)


async def handle_app_command_error(interaction: discord.Interaction,
                                   error: app_commands.AppCommandError) -> None:
    """Single entry point for cog_app_command_error and tree.on_error.

    Without this, an out-of-range argument or any uncaught exception left the
    user staring at a spinner until Discord timed the interaction out.
    """
    original = getattr(error, "original", error)
    name = interaction.command.qualified_name if interaction.command else "unknown"
    if isinstance(error, app_commands.CheckFailure):
        await _reply_error(interaction, f"app_command.{name}", None,
                           note="That command is not available to you. One does have standards.")
        return
    if (isinstance(error, app_commands.TransformerError)
            and name.split(" ")[0] == "tell"
            and error.type is discord.AppCommandOptionType.user):
        # The Member annotation on /tell's recipient is what enforces "anyone in
        # a shared server": Discord only resolves a Member for someone who is
        # in this guild, and the library refuses anything else. The generic
        # "permitted range" copy below is meaningless for that.
        await _reply_error(interaction, f"app_command.{name}", None, note=NOT_A_MEMBER)
        return
    if isinstance(error, app_commands.TransformerError):
        await _reply_error(interaction, f"app_command.{name}", None,
                           note="That value is outside the permitted range. Do try one I can work with.")
        return
    if isinstance(original, discord.HTTPException):
        await _reply_error(interaction, f"app_command.{name}", original,
                           note="Discord declined to carry that message. It was, I suspect, too long.")
        return
    await _reply_error(interaction, f"app_command.{name}", original)


async def handle_tree_error(interaction: discord.Interaction,
                            error: app_commands.AppCommandError) -> None:
    """tree.on_error backstop: only for failures no command handler owns.

    discord.py runs a command's own error handlers and THEN tree.on_error,
    unconditionally (app_commands/tree.py, `_call`: `_invoke_error_handlers`
    followed by `self.on_error`). The library's default on_error copes by
    returning early when the command has handlers of its own. Installing
    handle_app_command_error directly as tree.on_error dropped that check, so
    every failure in this cog was handled twice: two error replies to the
    user, two refs in the log, and every error counted twice in METRICS.

    Same test the default uses. `_has_any_error_handlers` is private, but it
    is precisely the predicate the library's own on_error relies on, and a
    public stand-in (`command.binding is not None`) would silently swallow
    errors from any future cog that forgets to define cog_app_command_error.
    """
    command = interaction.command
    if command is not None and command._has_any_error_handlers():
        return
    await handle_app_command_error(interaction, error)


def _format_uptime(seconds: int) -> str:
    """Render a seconds count as e.g. '2d 3h 17m' or '4m 12s'."""
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {sec}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h {minutes}m"


def _render_image(prompt: str) -> str:
    """Import image_generator and render, both inside the worker thread.

    Exists so the import cannot be run on the event loop by accident. It has to
    stay a function-level import: tests/test_packaging.py asserts the core
    install is torch-free, and a module-level `from image_generator import ...`
    here would make the [image] extra mandatory just to start the bot.
    """
    from image_generator import generate_image
    return generate_image(prompt)


# DECISIONS #22: /forget all does not clear the relay blocks you placed — a
# privacy command must not quietly re-arm a harasser — so it no longer forgets
# literally everything, and says so in both the prompt and the result, naming
# the one command that does drop them.
_BLOCKS_KEPT = ("Kept on purpose: the relay blocks you have placed, so nobody "
                "you blocked can reach you again by accident. To remove "
                "those too, use **/relay forget-blocks**.")


# What the relay keeps through /forget all, none of it the words anyone
# wrote: the audit log's text-free line per message, which exists for abuse
# handling; and, for each message you sent, what its recipient needs to block
# you from it, until it expires (see relay_store.forget_relay).
_RELAY_KEPT = ("Also kept: the audit log's line for each relayed message, which "
               "holds no words and exists for handling abuse, and \u2014 until "
               f"they expire after {fritz_utils.RELAY_RETENTION_DAYS} days \u2014 "
               "enough of each message you sent for its recipient to block you "
               "from it.")


# What was deleted is gone from what he reads at once, and from the files
# themselves a little later (traces.py).
_TRACES = ("What I delete may be read in my database files for up to a day more, by somebody who has them: "
           "then I write them afresh.")


def _copies_kept() -> str:
    """The copies of his files that a forget doesn't reach, when there are
    any. Not where: that is a path on somebody's PC, and the admin panel
    tells the owner."""
    copies = traces.copies()
    lines = []
    if copies.updates:
        lines.append(f"the copies of my database made before an update, until I next start after {traces.COPIES_DAYS} days")
    if copies.moves:
        lines.append("the copy of all I knew made before I was moved or linked to a desk, until my owner deletes it")
    return f"Kept as well: {'; and '.join(lines)}.\n" if lines else ""


class _ForgetConfirmView(discord.ui.View):
    """30-second confirmation view for /forget all.

    Only the user who triggered the command can press Confirm — other users
    clicking the buttons get an ephemeral rejection. When the time runs out
    the buttons are withdrawn and the message says nothing was deleted; they
    used to simply stop working, with nothing on screen to say so.
    """

    def __init__(self, requester: str, schedule_manager, origin=None):
        super().__init__(timeout=30.0)
        self.requester = requester
        self.schedule_manager = schedule_manager
        self.origin = origin

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        # Compare canonical ids, not names: a rename between opening the
        # confirmation and pressing Confirm used to lock the requester out of
        # their own dialog.
        if canonical_user_id("discord", interaction.user.id) != self.requester:
            await interaction.response.send_message(
                "This confirmation isn't for you.", ephemeral=True,
            )
            return False
        return True

    @discord.ui.button(label="Confirm", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction: discord.Interaction, button: discord.ui.Button):
        # The longest of these by far: Chroma deletes, the checkpoint rows, the
        # workspace drop, the alias drop and the relay purge. It outlasting the
        # three-second deadline is the ordinary case, not the unlucky one, and
        # editing an expired token raises — which left the data deleted, the
        # buttons on screen and nothing said.
        await interaction.response.defer()
        # stop() before the work, deliberately, and unlike the relay's
        # unblock-all view below. The 30-second timeout would otherwise fire
        # mid-deletion and edit this message to say "Nothing was deleted",
        # which is the one piece of copy here that must never be wrong.
        self.stop()
        try:
            result = await run_blocking(
                privacy.forget_all, self.requester, self.schedule_manager)
        except Exception as e:
            logger.error("/forget all failed for %s: %s", self.requester, e)
            text = ("I could not complete that just now, and I will not guess at "
                    "what went and what stayed. Do try again, and if it fails "
                    "once more the log will say why.")
        else:
            audit_log("forget", user_id=self.requester, scope="all", result=result)
            text = _forget_all_report(result)
        try:
            await interaction.edit_original_response(content=text, view=None)
        except Exception as e:
            # The buttons are already dead (stop()), so the worst case is a
            # stale message rather than a control that looks live.
            logger.info("could not report /forget all outcome: %s", type(e).__name__)

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.stop()
        await interaction.response.edit_message(content="Aborted. Nothing was deleted.", view=None)

    async def on_timeout(self) -> None:
        if self.origin is None:
            return
        try:
            await self.origin.edit_original_response(
                content="That confirmation has lapsed. Nothing was deleted.", view=None)
        except Exception as e:
            logger.info("could not withdraw /forget all buttons: %s", type(e).__name__)


# Each line of /forget all's report, tied to the operation that produces it, so
# a store that refused renders as a refusal rather than as the neutral zero
# forget_all keeps beside it. A table rather than one f-string is what makes
# that possible per line.
_FORGET_ALL_LINES = (
    ("memories", "forget_memories", "memories", str),
    ("conversation_rows", "forget_conversation", "conversation rows", str),
    ("schedules", "forget_schedules", "schedules", str),
    ("workspace_dropped", "forget_workspace", "workspace dropped", str),
    # The display-name alias is personal data too, and it was deleted on every
    # /forget all and reported to nobody.
    ("alias_dropped", "forget_alias", "the name I knew you by",
     lambda value: "forgotten" if value else "none held"),
    ("relays", "forget_relay", "relayed messages, sent and received", str),
)

# Deleting a Guild Wars 2 key here never revokes it: a backup and the secret
# still recover it. Every line that says it goes says this too.
_GW2_REVOKE = "Only deleting it at account.arena.net/applications revokes it."
_GW2_HELD = f"• your Guild Wars 2 API key. {_GW2_REVOKE}\n"
_GW2_MAYBE = f"• your Guild Wars 2 API key, if I hold one. {_GW2_REVOKE}\n"
# How long /forget all's prompt waits to learn whether there is a key, of the
# three seconds Discord gives a first response.
_GW2_HELD_WAIT_S = 1.5
# How long /gw2 register's form waits to be sent: the relay's form's span.
_GW2_FORM_TIMEOUT_S = 15 * 60


def _forget_all_description(gw2: bool) -> str:
    """/forget all's description. Global and fixed when commands sync, so it
    names Guild Wars 2 only where GW2 is on. Discord refuses one over 100
    characters, and discord.py does not check."""
    if gw2:
        return ("Delete your memories, conversation, schedules, workspace, relays and "
                "GW2 key (blocks are kept)")
    return "Delete your memories, conversation, schedules, workspace and relays (blocks are kept)"


_FORGET_FAILED = (
    "I could not complete that just now — the store refused, and I will not "
    "report a deletion I did not make. Nothing has been lost; do try again, and "
    "the log will say why if it fails once more."
)


def _forget_all_report(result: dict) -> str:
    """What /forget all removed — every key forget_all returns.

    alias_dropped was deleted on every /forget all and reported to nobody, the
    under-report a single assertEqual over the whole dict now guards against.

    A store that refused used to arrive here as 0, False or [], which is
    exactly what "there was nothing there" looks like: somebody whose memories
    were all still present was told "memories: 0" under a green tick.
    forget_all names refusals in `failed` now, and these lines render them.
    """
    refused = set(result.get("failed") or ())
    lines = []
    for key, operation, label, render in _FORGET_ALL_LINES:
        value = ("could NOT be removed" if operation in refused
                 else render(result[key]))
        lines.append(f"\u2022 {label}: {value}\n")
    # Named only to somebody who uses the web chat, where they are sent.
    if "forget_pictures" in refused:
        lines.append("\u2022 pictures sent in the web chat: could NOT be removed\n")
    elif result.get("pictures"):
        lines.append(f"\u2022 pictures sent in the web chat: {result['pictures']}\n")
    # Named only to somebody who had any.
    if "forget_games" in refused:
        lines.append("\u2022 your deck of cards, your tries at the lock and what you said in a game, if there are any: could NOT be removed\n")
    elif result.get("games_dropped"):
        lines.append("\u2022 your deck of cards, your tries at the lock and what you said in a game that is still on: thrown away\n")
    # Named only to somebody who was on one.
    if "forget_films" in refused:
        lines.append("\u2022 your name on the lists of who may ask for films, if it is on any: could NOT be removed\n")
    elif result.get("films_dropped"):
        lines.append("\u2022 your name on the lists of who may ask for films: taken off\n")
    # Named only to somebody who registered a key, or when its store refused
    # and Fritz cannot say whether they had one. Nobody else hears of it.
    if "forget_gw2" in refused:
        lines.append("\u2022 your Guild Wars 2 key, if I hold one: could NOT be removed\n")
    elif result.get("gw2_key_dropped") is True:
        lines.append(f"\u2022 your Guild Wars 2 key: forgotten. {_GW2_REVOKE}"
                     + (" A trace of it may stay in my database files for a while, until SQLite next "
                        "copies its journal back into them." if result.get("gw2_key_trace") else "") + "\n")
    header = ("\u2705 Removed:\n" if not refused else
              "\u26a0\ufe0f Partly removed. One or more stores refused, and I "
              "will not pretend otherwise:\n")
    return (header + "".join(lines) + "\n" + linked(_BLOCKS_KEPT) + "\n" + _RELAY_KEPT + "\n"
            + _copies_kept() + _TRACES)


_EXPORT_MAX_BYTES = 8 * 1024 * 1024


# What trims each part of an export. It used to say /forget memories whatever
# was large, which cannot help someone whose export is mostly relayed messages.
def _export_trim(section: str) -> str:
    if section == "memories":
        return "`/forget memories` clears those, then try again."
    if section == "schedules":
        return "`/forget schedules` clears those, then try again."
    if section == "relays":
        return (f"Relayed messages are removed after {fritz_utils.RELAY_RETENTION_DAYS} "
                "days, or at once with `/forget all`.")
    return "Please trim with `/forget`, then try again."


def _export_too_large(data: dict, size: int) -> str:
    """The refusal for an oversized export, naming what made it so."""
    def weight(value) -> int:
        return len(json.dumps(value, default=str, ensure_ascii=False).encode("utf-8"))
    # `failed` is bookkeeping, not a section somebody can trim.
    largest = max((k for k in data if k != "failed"), key=lambda k: weight(data[k]))
    return (f"\u274c Export is too large ({size / 1024 / 1024:.1f} MB), mostly your "
            f"{largest}. " + _export_trim(largest))


async def _require_admin(interaction: discord.Interaction) -> bool:
    """Reject the interaction with an ephemeral message if the caller isn't an admin.

    An admin is ROOT_USER or anyone listed in ADMIN_USERS. Returns True if the
    caller is authorised, False otherwise. The caller should short-circuit on
    False.
    """
    if fritz_utils.is_admin(
        canonical_user_id("discord", interaction.user.id),
        display_name=interaction.user.name,
    ):
        return True
    await interaction.response.send_message(
        "You do not have permission to use this command.", ephemeral=True
    )
    return False


# A workspace, to those who aren't told where on this PC it is.
_SOMEWHERE_HERE = "a folder of your own on the PC I run on"


def _shown_paths(interaction: discord.Interaction) -> bool:
    """Whether they may see where something is on this PC: his admins, by the
    account they type from or by whom it is linked to. A path has the name of
    the owner's Windows account in it."""
    typed = canonical_user_id("discord", interaction.user.id)
    return (fritz_utils.is_admin(typed, display_name=interaction.user.name)
            or fritz_utils.is_admin(fritz_utils.resolve_identity(typed)))


# ── Guild Wars 2 (plans/15-guild-wars-2.md, G4) ───────────────────────────────

_GW2_REGISTER = "/gw2 register"         # to be linked() where it is said
_GW2_NOT_A_KEY = ("That is not a Guild Wars 2 API key. Make one at account.arena.net/applications "
                  "and paste it whole.")
_GW2_FAILED = "I could not do that just now. Try again shortly."
_GW2_SLOW = "ArenaNet did not answer just now. Try again shortly."
_GW2_SHARE = "Show the answer to everyone here, not only to you"
# How long /gw2 equip's autocomplete waits for character names it has to ask
# for: Discord drops an answer after three seconds.
_GW2_NAMES_WAIT_S = 2.0
_GW2_ONE_AT_A_TIME = "Your last Guild Wars 2 command is still running. Ask again once it has answered."
_GW2_ANSWERED_ALONE = "I could not tell which character you meant, so I have answered you alone."
_GW2_NOT_SHOWN = "I could not show them that, or not all of it. Run the command again with `share`."
# How long what stands under an answer works: less than the fifteen minutes
# for which Discord lets him change the message.
_GW2_UNDER_S = 10 * 60
# The most names Discord takes in a menu, and how long an answer that is ready
# waits for them.
_GW2_MENU_NAMES = 25
_GW2_MENU_WAIT_S = 5.0
# /gw2 data commands running at once, everybody's: each holds a pool thread
# through many ArenaNet requests, and the same pool runs every model turn.
_GW2_DATA_AT_ONCE = max(1, fritz_utils.BLOCKING_POOL_SIZE // 4)
# An armor set's weights, for /gw2 legendary and /gw2 goal set.
_GW2_WEIGHTS = [app_commands.Choice(name=w, value=w.lower()) for w in ("Light", "Medium", "Heavy")]


def _gw2_legendary_choices(current: str) -> list[app_commands.Choice[str]]:
    """/gw2 legendary's and /gw2 goal set's autocomplete. The names come from
    the recipe data on disk (gw2_forge, read again only when the file
    changes): no key, and nobody asked anything."""
    try:
        names = gw2_tools.legendary_names(current)
    except Exception as e:
        logger.info("could not list legendaries to offer: %s", type(e).__name__)
        return []
    return [app_commands.Choice(name=name, value=name) for name in names[:25]]


async def _gw2_say(interaction: discord.Interaction, text: str) -> None:
    """An ephemeral answer at whichever stage the interaction is in, never
    letting a failure to send it escape."""
    try:
        await say(interaction, text, ephemeral=True)
    except Exception as e:
        logger.warning("could not deliver a /gw2 answer: %s", type(e).__name__)


def _gw2_made_safe(text: str) -> str:
    """A /gw2 answer fit to send: it can say back what the person typed, and
    shared, a typed [link](...) would be Fritz's. So its markdown is escaped
    and every '[' with it: escape_markdown escapes a link's first '[' only,
    with one greedy match a line, which left a second or nested link live.
    Control and format characters go too (relay's plain), line by line."""
    return "\n".join("\\[".join(discord.utils.escape_markdown(part) for part in _plain(line).split("["))
                     for line in text.split("\n"))


class _GW2Under(discord.ui.View):
    """What stands under a /gw2 answer that only its caller sees, for them to
    press. It is taken away _GW2_UNDER_S after it was put there, or last
    pressed."""

    def __init__(self, caller: int):
        super().__init__(timeout=_GW2_UNDER_S)
        self.caller = caller
        # How the message it is under is changed: from its sending, and then
        # from the last press he answered, whose fifteen minutes are newer.
        self.edit = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.caller:
            return True
        await interaction.response.send_message("Only the person whose answer it is can use that.", ephemeral=True)
        return False

    async def put(self, view: discord.ui.View | None) -> None:
        """Have `view` under the message, or nothing."""
        try:
            await self.edit(view=view)
        except Exception as e:
            logger.info("could not change what is under a /gw2 answer: %s", type(e).__name__)

    async def answer(self, interaction: discord.Interaction, view: discord.ui.View | None) -> bool:
        """Answer a press by having `view` under the message, or nothing:
        whether Discord took it. If not, what is there is taken away at once:
        the press put its end off, to when the message can't be changed."""
        try:
            await interaction.response.edit_message(view=view)
        except Exception as e:
            logger.warning("could not answer a press under a /gw2 answer: %s", type(e).__name__)
            self.stop()
            await self.put(None)
            return False
        self.edit = interaction.edit_original_response
        return True

    async def on_timeout(self) -> None:
        await self.put(None)


class _GW2Show(_GW2Under):
    """*Show everyone* (plan 23, R31): `to_show`, the answer as it would have
    been shared, for the whole channel, once, and whose it is."""

    def __init__(self, caller: int, called: str, to_show: str):
        super().__init__(caller)
        self.called, self.to_show = called, to_show

    @discord.ui.button(label="Show everyone", style=discord.ButtonStyle.secondary)
    async def show(self, interaction: discord.Interaction, button: discord.ui.Button):
        if self.is_finished():          # pressed twice at once: it is shown once
            await interaction.response.defer()
            return
        METRICS.increment("discord_commands.gw2.shown")
        self.stop()
        if not await self.answer(interaction, None):
            return
        whose = f"**{relay_format.inert(interaction.user.display_name)}** shows this, from {linked(f'`{self.called}`')}:\n"
        if not await _gw2_send(interaction, self.to_show, True, head=whose):
            await _gw2_say(interaction, _GW2_NOT_SHOWN)


class _GW2Card(discord_cards.Up):
    """A /gw2 answer as a card (plan 28, F28), `said` its words. A `long` one
    has *The whole plan* beneath it, and one for the person alone in a server
    *Show everyone*."""
    CALLED = "discord_commands.gw2.card"

    def __init__(self, card: discord_cards.Card, interaction: discord.Interaction, called: str, said: str, *,
                 share: bool, long: bool):
        super().__init__(card, None if share else interaction.user.id, ephemeral=not share)
        self.called, self.said, self.long = called, said, long
        self.to_show = not share and interaction.guild_id is not None

    def rows(self) -> list[list[discord.ui.Item]]:
        row = [discord_cards.Press("The whole plan", self.whole)] if self.long else []
        if self.to_show:
            row.append(discord_cards.Press("Show everyone", self.show))
        return [row] if row else []

    async def whole(self, interaction: discord.Interaction) -> None:
        await _gw2_send(interaction, self.said, False)

    async def show(self, interaction: discord.Interaction) -> None:
        if not self.to_show:            # pressed twice at once: it is shown once
            return
        self.to_show = False
        METRICS.increment("discord_commands.gw2.shown")
        await self.change(interaction)
        whose = f"**{relay_format.inert(interaction.user.display_name)}** shows this, from {linked(f'`{self.called}`')}."
        try:
            await discord_cards.Up(dataclasses.replace(self.card, parts=(whose, *self.card.parts))).put_up(interaction)
        except Exception as e:
            logger.warning("could not show a /gw2 card: %s", type(e).__name__)
            await _gw2_say(interaction, _GW2_NOT_SHOWN)


def _gw2_ledger(ask):
    """What _data runs for an answer with a card: `ask`, which fills the ledger
    it is given beside its words."""
    def run(user: str):
        ledger = gw2_ledgers.Ledger()
        said = ask(user, ledger)
        try:
            return said, said, discord_ledgers.card(ledger, _card_safe) if ledger.title else None
        except Exception as e:
            logger.warning("could not make a /gw2 card, so its words go up: %s", type(e).__name__)
            return said, said, None
    return run


def _card_safe(text: str) -> str:
    """As _gw2_made_safe, and no mention, command or time in it is one, and no
    address: a card that goes up in words would have its preview shown."""
    return discord.utils.escape_mentions(_gw2_made_safe(text)).replace("<", "<\u200b").replace("://", ":\u200b//")


class _GW2Pick(_GW2Under):
    """One of the caller's characters to look at (plan 23, R30): `look`, with
    the press, by then answered, and the name."""

    def __init__(self, caller: int, names: tuple[str, ...], look):
        super().__init__(caller)
        self.look = look
        self.asks = "What one of them wears" + (
            f" ({_GW2_MENU_NAMES} of your {len(names)}: type another's name)" if len(names) > _GW2_MENU_NAMES else "")
        self.menu = discord.ui.Select(placeholder=self.asks, options=[
            discord.SelectOption(label=name) for name in names[:_GW2_MENU_NAMES]])
        self.menu.callback = self.picked
        self.add_item(self.menu)

    async def picked(self, interaction: discord.Interaction) -> None:
        name = self.menu.values[0]
        self.menu.disabled, self.menu.placeholder = True, f"Looking at {name}…"
        if not await self.answer(interaction, self):
            return
        try:
            await self.look(interaction, name)
        finally:
            # With none chosen, so that the same one can be again.
            self.menu.disabled, self.menu.placeholder = False, self.asks
            await self.put(None if self.is_finished() else self)


async def _gw2_send(interaction: discord.Interaction, text: str, share: bool, under: _GW2Under | None = None,
                    head: str = "") -> bool:
    """A /gw2 data command's answer, made safe, in pieces Discord takes, to
    the person alone unless they chose to share it, never letting a failure
    to send it escape: whether all of it was sent. `under` goes beneath the
    last piece, and `head`, his own words, before the first. No mentions, and
    no previews of a typed address: for those it is a follow-up from the
    first, and not say()'s edit, for which the library has no such thing."""
    pieces = split_into_chunks(head + _gw2_made_safe(text)) or [_GW2_FAILED]
    try:
        for i, piece in enumerate(pieces, start=1):
            last = under if i == len(pieces) else None
            sent = await interaction.followup.send(piece, ephemeral=not share, suppress_embeds=True,
                                                   allowed_mentions=discord.AllowedMentions.none(),
                                                   **({"view": last} if last else {}))
            if last:
                last.edit = sent.edit
    except Exception as e:
        logger.warning("could not deliver a /gw2 answer: %s", type(e).__name__)
        return False
    return True


async def _gw2_learn_characters(user_id: str) -> None:
    """For /gw2 equip's autocomplete: the caller's character names, asked
    for on the pool, for a later keystroke to offer."""
    try:
        await run_blocking(gw2_tools.learn_characters, user_id)
    except Exception as e:
        logger.info("could not list GW2 characters: %s", type(e).__name__)


def _gw2_gate(interaction: discord.Interaction) -> tuple:
    """The gate on /gw2's data subcommands, modelled on _require_admin:
    (the caller's row, None) while its key is usable, else (None, why not).
    Not a CheckFailure, whose copy says the command is not theirs.

    Read on the event loop before the command's defer, as the equip
    autocomplete reads it (one row of a local WAL database, which no writer
    blocks), not on the pool, which model turns can keep busy past Discord's
    three seconds. So a refusal goes to the person alone, `share` or not: a
    public defer would have made it the channel's.
    """
    typed = _identity(interaction)
    user_id = fritz_utils.resolve_identity(typed)
    try:
        row = gw2_store.status(user_id)
        if gw2_store.usable(row):
            return row, None
        # A key kept under the id as typed (registered before a link) is
        # one /help and /gw2 status name: never "register first" for it.
        held = row is not None or gw2_store.status_of(typed) is not None
    except Exception as e:
        logger.warning("could not look for a GW2 key: %s", type(e).__name__)
        return None, "I could not look for your key just now. Try again shortly."
    return None, linked(f"I can no longer use your key. Register it again, or a new one, with {_GW2_REGISTER}."
                        if held else f"Register your key first with {_GW2_REGISTER}.")


async def _gw2_registered(interaction: discord.Interaction) -> bool:
    """Whether /help should show its Guild Wars 2 commands: only to somebody with
    a key, and only while that can be read in time, /help being the first
    response. Not knowing shows /help as everybody else sees it."""
    if not fritz_utils.GW2_ENABLED:
        return False
    # As presented: held() resolves it once and also finds a key kept under
    # the id as typed, which /gw2 status and forget reach too.
    typed = canonical_user_id("discord", interaction.user.id)
    try:
        return bool(await asyncio.wait_for(run_blocking(gw2_store.held, typed), _GW2_HELD_WAIT_S))
    except Exception as e:
        logger.info("could not look for a GW2 key for /help: %s", type(e).__name__)
        return False


class _GW2KeyForm(discord.ui.Modal, title="Your Guild Wars 2 API key"):
    """The one place on Discord a key is typed: a form only its sender sees.
    Never said back, never logged: on submit it is checked and kept, or not."""

    key = discord.ui.Label(
        text="API key, from account.arena.net/applications",
        # Here and not in the field, where it goes at the first key pressed.
        description="Paste it whole. I show only its last four characters, and only to you.",
        # A key is 72 characters; a paste can bring a space with it.
        component=discord.ui.TextInput(min_length=72, max_length=100))

    def __init__(self) -> None:
        # Not discord.py's default of never: a form closed unsent would stay
        # in its store for good. A form sent after this, or after a restart,
        # gets Discord's own "Something went wrong" and nothing is kept.
        super().__init__(timeout=_GW2_FORM_TIMEOUT_S)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        key = "".join(self.key.component.value.split())
        if not fritz_utils.GW2_KEY_WHOLE.fullmatch(key):
            await interaction.response.send_message(_GW2_NOT_A_KEY, ephemeral=True)
            return
        # ArenaNet is asked twice, three times on a retry: past three seconds.
        await interaction.response.defer(ephemeral=True, thinking=True)
        typed = _identity(interaction)
        try:
            done = await run_blocking(gw2_store.register, typed, key)
        except gw2_client.GW2Error as e:
            said = str(e)
        except Exception as e:
            logger.warning("a GW2 registration failed: %s", type(e).__name__)
            said = _GW2_FAILED
        else:
            said = gw2_store.describe(done, again=linked(_GW2_REGISTER), shown=discord.utils.escape_markdown)
        await _gw2_say(interaction, said)

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        # Not discord.py's own, which logs the whole traceback. Stopped, as a
        # submit that returns is: otherwise the form, typed key and all,
        # would wait in discord.py's store until its timeout.
        self.stop()
        logger.warning("the GW2 key form failed: %s", type(error).__name__)
        await _gw2_say(interaction, _GW2_FAILED)


# ── Direct-message relay helpers ──────────────────────────────────────────────

# Shared with relay_router through relay_format, which exists so the router
# can build the same embed, keep the same refusal schedule and write the same
# audit line WITHOUT importing this module — bot_commands imports mister_fritz,
# and the router must never be able to reach the agent. These aliases keep the
# /tell call sites (and the tests that patch them) reading as they did.
_EMBED_DESCRIPTION_MAX = relay_format.EMBED_DESCRIPTION_MAX
_tell_max_chars = relay_format.max_body_chars
TELL_MAX_CHARS = relay_format.max_body_chars(fritz_utils.RELAY_MAX_BODY_CHARS)
_NOTHING_SENT = relay_format.NOTHING_SENT
_refusal_deadline = relay_format.refusal_deadline
_sleep_until = relay_format.sleep_until
_plain = relay_format.plain
_relay_author_line = relay_format.author_line
_audit_digest = relay_format.audit_digest
_refusal_audit = relay_format.refusal_audit
_settle = relay_format.settle


async def _answer(interaction: discord.Interaction, text: str | None, **kwargs) -> None:
    """Send a /tell reply, and never let a failure to send it escape.

    Once the relay's outcome is decided, a failure to REPORT it must not reach
    the cog error handler. Its copy ("Discord declined to carry that message")
    would tell a sender whose message WAS delivered that it was not, and a
    sender who believes that sends it again. Exception, not BaseException:
    cancellation still propagates.
    """
    try:
        await say(interaction, text, ephemeral=True, **kwargs)
    except Exception as e:
        logger.warning("could not deliver a /tell reply: %s", type(e).__name__)


_OUTSIDE_A_SERVER = ("I carry messages between members of a server I have been "
                     "invited to. Do ask me from inside one. " + _NOTHING_SENT)
NOT_A_MEMBER = ("I can only carry word to members of this server, and that person is not one. " + _NOTHING_SENT)
# The form *Tell through Fritz* opens. Whom to tell is in its id, which is all
# that is left of it once he has been started anew: like the relay's [Reply],
# what comes back is read from what Discord sends (on_interaction).
_TELL_FORM = "fritz:tell:"
_TELL_FORM_RE = re.compile(re.escape(_TELL_FORM) + r"(\d{1,20})")


def _tell_form(person: discord.Member) -> discord.ui.Modal:
    form = discord.ui.Modal(title="Tell through Fritz", custom_id=f"{_TELL_FORM}{person.id}",
                            timeout=relay_router.FORM_TIMEOUT_SEC)
    form.add_item(discord.ui.TextDisplay(f"To **{relay_format.inert(_relay_author_line(person))}**, as a direct message from me."))
    form.add_item(relay_router.words_field("It goes under your name, and they can answer or refuse you."))
    return form


# ── Relay opt-out helpers ─────────────────────────────────────────────────────
#
# One rule runs through all of these: a person is only ever shown what they
# typed or what they were shown. Blocks are stored as supplied and named by a
# label; relays remember the author line the recipient saw. Nothing here names
# anyone from identity_store, and nothing sends a resolved id to a client —
# an IDENTITY_LINKS link (web or Telegram to Discord, or an alt to a main) is
# the operator's to know, and every place that echoed a resolved id disclosed
# one. Autocomplete therefore hands the client opaque tokens: a relay id, or
# a block's entry key.

_MENTION_RE = relay_format.MENTION_RE
_SNOWFLAKE_RE = re.compile(r"[0-9]{15,25}")
_DISCORD_ID_RE = re.compile(r"discord-([0-9]{15,25})")
_RELAY_TOKEN_RE = re.compile(r"[0-9a-f]{8}")          # str(uuid4())[:8]
_ENTRY_TOKEN_RE = re.compile(r"b:[0-9a-f]{16}")


def _typed_discord_id(text: str) -> str | None:
    """A pasted mention, bare snowflake or exact discord-<snowflake>, canonical.

    Only Discord ids. Accepting any canonical-looking string ("web-alice",
    "telegram-99") let /relay block probe IDENTITY_LINKS: block the guess,
    see which Discord account the status then named. A case variant such as
    "Discord-123…" is refused rather than stored as a block that never binds.
    """
    for pattern in (_MENTION_RE, _DISCORD_ID_RE):
        m = pattern.fullmatch(text)
        if m:
            return canonical_user_id("discord", m.group(1))
    if _SNOWFLAKE_RE.fullmatch(text):
        return canonical_user_id("discord", text)
    return None


# Shared with the relayed DM's Block button, which relay_router handles.
_mention_label = relay_format.mention_label
_say = relay_format.block_label


def _choice_name(label: str | None, blocked_id: str | None = None) -> str:
    """A label, fit for an autocomplete choice: plain text, <=100 characters,
    nothing that can reorder or hide itself. Mentions do not render there."""
    source = label or (_mention_label(blocked_id) if blocked_id else "")
    m = _MENTION_RE.fullmatch(source)
    text = f"User ID {m.group(1)}" if m else (source or "someone")
    return _plain(text)[:100]


def _block_token(me: str, blocked_id: str) -> str:
    """The unblock autocomplete's value for one block: a keyed hash of
    (owner, blocked id).

    Not the row's rowid. SQLite hands those out from one global sequence, so
    the gap between two of your own told you someone else had placed a block
    in between — and a rowid is reused after a delete, so a stale token could
    remove a different, newer block. A keyed hash has no order, means nothing
    without the host's secret, and always names the same block.
    """
    key = hmac.new(fritz_utils.CHAT_COOKIE_SECRET.encode("utf-8"),
                   b"relay-unblock-token-v1", hashlib.sha256).digest()
    mac = hmac.new(key, f"{me}\x00{blocked_id}".encode("utf-8"), hashlib.sha256)
    return "b:" + mac.hexdigest()[:16]


def _block_target(text: str, me: str) -> tuple[str, str] | None:
    """(blocked_id, label) for a /relay block `who`, or None if it names no one.

    Autocomplete only suggests; Discord submits whatever was typed, so this
    parses and never trusts. A relay token counts only if that relay was
    delivered to `me` — anything else reads exactly like gibberish.

    Not a scrubbed row: it has no account left on it, and _relay_sender would
    fall back to the resolved sender_id — naming the main behind an alt, and
    under chained links storing a block that never binds. A row whose sender
    forgot it is fine; it kept the account for exactly this.
    """
    text = (text or "").strip()
    if _RELAY_TOKEN_RE.fullmatch(text):
        row = relay_store.get(text)
        if (row and row["status"] == relay_store.STATUS_DELIVERED
                and row["forgotten"] != relay_store.FORGOTTEN_SCRUBBED
                and relay_router.delivered_to(row, me)):
            return _relay_sender(row), row["shown_as"] or "the sender of that message"
        return None
    typed = _typed_discord_id(text)
    return (typed, _mention_label(typed)) if typed else None


# The relayed DM's Block button blocks exactly what these do, and says so in
# the same words; relay_router holds the one copy, since it cannot import this.
_relay_sender = relay_router.relay_sender
_BLOCK_GONE = relay_router.BLOCK_GONE

_RELAY_HELP = ("/relay block \u00b7 /relay block-everyone \u00b7 /relay unblock \u00b7 "
               "/relay status \u00b7 /relay forget-blocks")

_EVERYONE_LIFTED = "Your block on everyone is lifted. Anyone you blocked by name is still blocked."


async def _unblock(me: str, blocked_id: str) -> bool:
    removed = await run_blocking(relay_store.unblock, me, blocked_id)
    audit_log("relay_unblock", user_id=me, kind="everyone" if blocked_id == relay_store.BLOCK_EVERYONE else "person")
    return removed


class _ForgetBlocksView(discord.ui.View):
    """Confirmation for /relay forget-blocks.

    Removing every block re-arms anyone who was being kept out, so it is never
    one keystroke. Unlike _ForgetConfirmView this implements on_timeout: after
    a minute the buttons are withdrawn and the message says nothing was
    removed, rather than leaving buttons that silently stop working.
    """

    def __init__(self, requester: str, origin: discord.Interaction):
        super().__init__(timeout=60.0)
        self.requester = requester
        self.origin = origin

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if canonical_user_id("discord", interaction.user.id) != self.requester:
            await interaction.response.send_message(
                "This confirmation isn't for you.", ephemeral=True)
            return False
        return True

    @discord.ui.button(label="Remove all my blocks", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction: discord.Interaction, button: discord.ui.Button):
        # Acknowledged first — the store call goes through the shared pool,
        # which long model turns can fill — and the view is stopped only once
        # the outcome is known, so the press is always answered and the
        # buttons always withdrawn, whether or not the removal worked.
        await interaction.response.defer()
        try:
            removed = await run_blocking(relay_store.forget_blocks, self.requester)
        except Exception as e:
            logger.error("relay forget-blocks failed: %s", e)
            text = ("I could not remove your blocks just now. They are exactly as "
                    "they were; do try again.")
        else:
            audit_log("relay_forget_blocks", user_id=self.requester, removed=removed)
            text = (f"Removed {removed} block{'s' if removed != 1 else ''}. Anyone who "
                    "shares a server with us may send you messages through me again. "
                    "Nobody has been told.")
        self.stop()
        try:
            await interaction.edit_original_response(content=text, view=None)
        except Exception as e:
            logger.info("could not report forget-blocks outcome: %s", type(e).__name__)

    @discord.ui.button(label="Keep them", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.stop()
        await interaction.response.edit_message(
            content="Your blocks are exactly as they were.", view=None)

    async def on_timeout(self) -> None:
        try:
            await self.origin.edit_original_response(
                content="That confirmation has lapsed. Your blocks are exactly as they were.",
                view=None)
        except Exception as e:
            logger.info("could not withdraw forget-blocks buttons: %s", type(e).__name__)


# What a list with a button beside each row can hold. Discord takes 40 components
# in a message: a row is three (itself, its words, its button), and around them
# there are four (_Rows). And 4,000 characters in all, of which the rows and
# what is said under them have the most.
_ROWS = 12
_ROWS_CHARS = 3600
_REST_CHARS = 700


def _the_rest(names: list[str], find: str) -> str:
    """Those past _ROWS, named as far as there is room; `find` is the command
    that offers them all."""
    if not names:
        return ""
    named = []
    for name in names:
        if len(", ".join([*named, name])) > _REST_CHARS:
            break
        named.append(name)
    return (linked(f"And {len(names)} more, which have no button here; start typing in {find} to find them: ")
            + ", ".join(named) + (" …" if len(named) < len(names) else ""))


class _Rows(discord.ui.LayoutView):
    """A list that only its asker sees, with a button beside each row (plan
    23, R33). `rows` has for each what it stands for, its words, and its words
    once the button was pressed. `act` is given what it stands for, and does
    it; that it was done already, elsewhere, is no failure.

    A row that was pressed keeps its place. If the others moved up, a second
    press would land on the next one's button. What a row stands for isn't in
    its button, whose id Discord sees: see _block_token.
    """

    def __init__(self, origin: discord.Interaction, operation: str, heading: str, rows: list[tuple[str, str, str]],
                 foot: str, label: str, done: str, act):
        # Discord lets him change it for fifteen minutes after each press.
        super().__init__(timeout=600.0)
        self.requester, self.origin = canonical_user_id("discord", origin.user.id), origin
        self.operation, self.done, self.act = operation, done, act
        self.buttons, self._one_by_one = [], asyncio.Lock()
        self.box = discord.ui.Container(discord.ui.TextDisplay(heading), accent_colour=VIOLET)
        for key, says, then in rows:
            words, button = discord.ui.TextDisplay(says), discord.ui.Button(label=label)
            button.callback = partial(self._pressed, button, words, key, then)
            self.buttons.append(button)
            self.box.add_item(discord.ui.Section(words, accessory=button))
        if foot:
            self.box.add_item(discord.ui.TextDisplay(foot))
        self.add_item(self.box)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if canonical_user_id("discord", interaction.user.id) != self.requester:
            await interaction.response.send_message("This list isn't yours.", ephemeral=True)
            return False
        return True

    async def _pressed(self, button: discord.ui.Button, words: discord.ui.TextDisplay, key: str, then: str,
                       interaction: discord.Interaction) -> None:
        # First: what it does can wait on a full pool for longer than Discord does.
        await interaction.response.defer()
        self.origin = interaction
        async with self._one_by_one:
            if not button.disabled:
                try:
                    await self.act(key)
                except Exception as e:
                    await _reply_error(interaction, self.operation, e)
                    return
                button.disabled, button.label, words.content = True, self.done, then
            # Where that isn't shown, the button is still there to be pressed.
            if await self._show() and all(one.disabled for one in self.buttons):
                self.stop()

    async def on_timeout(self) -> None:
        for button in self.buttons:
            button.disabled = True
        self.box.add_item(discord.ui.TextDisplay("The buttons have stopped working. Ask for the list again to have them back."))
        await self._show()

    async def _show(self) -> bool:
        try:
            await self.origin.edit_original_response(view=self)
            return True
        except Exception as e:
            logger.info("could not change a list: %s", type(e).__name__)
            return False


def _echo(text: str, most: int = 1500) -> str:
    """What someone typed, said back in a message that has to fit Discord's
    2,000 characters. The options' own limits (app_commands.Range) keep it
    short already, and Discord is what holds to them."""
    return text if len(text) <= most else text[:most - 1] + "…"


# What /schedule add offers for `every`. Anything else can be typed.
_PRESETS = (
    ("Every morning at 9:00", "0 9 * * *"),
    ("Weekdays at 8:00", "0 8 * * mon-fri"),
    ("Every hour", "1h"),
    ("Every 30 minutes", "30m"),
    ("Mondays at 9:00", "0 9 * * mon"),
)


_NOT_HERE = ("{seal} I may not write in this channel, sir, so nothing I was to say here would arrive. No schedule was made. "
             "Use `/schedule add` in a channel I may write in, or in a private message to me.")


def _next_line(manager, schedule: dict) -> str | None:
    """When a schedule next runs, as each reader's Discord shows a moment."""
    due = scheduler.due(schedule["schedule"])
    if due is not None and due <= datetime.now(timezone.utc):
        waits = "waits for your desktop" if schedule["at_the_desk"] else "comes as soon as it can"
        return f"It was for {scheduler.stamp(due)}, and {waits}."
    at = manager.next_run(schedule["id"])
    return None if at is None else f"Next: {scheduler.stamp(at)}"


def _schedules_of(manager, me: str) -> list[tuple[str, dict]]:
    """What `me` has set, each with whom it is kept under: for /schedule add
    that is their Discord account, and for a reminder he set as they talked,
    whom that is linked to."""
    return [(who, s) for who in dict.fromkeys((me, fritz_utils.resolve_identity(me))) for s in manager.list_schedules(who)]


async def _refuse_key(interaction: discord.Interaction, said: str | None = None) -> None:
    """What was asked holds a Guild Wars 2 key: said to them alone, before
    anything is shown, which may be to everybody."""
    METRICS.increment("pasted_key_refused")
    await interaction.response.send_message(
        linked(said or fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY)), ephemeral=True)


# How long the form can still be sent, and is kept, with the message in it, if
# somebody closes it.
_CHOSEN_FORM_TIMEOUT_S = 15 * 60


class _ChosenForm(discord.ui.Modal, title="Ask Fritz about this"):
    """What *Ask Fritz about this* opens (plan 23, R23): how the message begins,
    which the form covers, and room for a question. Like the key's form, one
    that is sent after that time, or after he was started anew, gets Discord's
    own "Something went wrong"."""

    def __init__(self, message: discord.Message, begins: str, answer) -> None:
        super().__init__(timeout=_CHOSEN_FORM_TIMEOUT_S)
        self._message, self._answer = message, answer
        self.question = discord.ui.Label(
            text="Your question",
            description="Leave it empty, and I shall say what the message is. Only you see the answer.",
            component=discord.ui.TextInput(style=discord.TextStyle.paragraph, required=False, max_length=2000))
        self.add_item(discord.ui.TextDisplay(begins))
        self.add_item(self.question)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        self.stop()             # now, and not once he has answered
        question = self.question.component.value.strip()
        if fritz_utils.secret_shaped(question):
            await _refuse_key(interaction)
            return
        await self._answer(interaction, question, True, None, _identity(interaction), _display(interaction),
                           chosen=self._message)

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        await _reply_error(interaction, "discord_commands.ask_about", error)


# How long he may take to see what kind of question the old cards are asked: for
# an answer at once, as Discord waits three seconds for one, and then until they
# are dealt without that.
_SORTS_AT_ONCE_S, _SORTS_S = 1.5, 10


class _OracleForm(discord.ui.Modal, title="Ask the cards"):
    """Where /oracle's question is typed. Not in the command: that stands above
    his answer, and in a channel the answer is everybody's."""

    question = discord.ui.Label(
        text="Your question",
        description="Or leave it empty. I show it to nobody and keep nothing of it, though my reading may touch on it.",
        component=discord.ui.TextInput(style=discord.TextStyle.paragraph, required=False, max_length=300))

    def __init__(self, deal) -> None:
        super().__init__(timeout=_CHOSEN_FORM_TIMEOUT_S)
        self._deal = deal

    async def on_submit(self, interaction: discord.Interaction) -> None:
        self.stop()
        await self._deal(interaction, " ".join(self.question.component.value.split()))

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        await _reply_error(interaction, discord_games.Oracle.CALLED, error, note=why_not(error))


async def on_interaction(interaction: discord.Interaction) -> None:
    """For *Tell through Fritz*'s form alone (see _TELL_FORM)."""
    if interaction.type is not discord.InteractionType.modal_submit:
        return
    data = interaction.data or {}
    form = _TELL_FORM_RE.fullmatch(data.get("custom_id") or "")
    if form is None:
        return
    # Until his commands are there, which is some time after he is, one of its
    # own does: /tell keeps nothing in them.
    commands_ = interaction.client.get_cog("FritzCommands") or FritzCommands(interaction.client)
    await commands_.tell_form_sent(interaction, int(form[1]), relay_router.submitted_words(data))


def install(client: commands.Bot) -> None:
    """As relay_router.install, and beside it: with his commands (on_ready)
    it would come seconds after Discord sends him what was pressed, and a form
    sent then would be answered by nobody."""
    if on_interaction not in client.extra_events.get("on_interaction", []):
        client.add_listener(on_interaction, "on_interaction")


class FritzCommands(commands.Cog):
    """All MisterFritz slash commands."""

    def __init__(self, bot: commands.Bot, schedule_manager=None, answer=None):
        self.bot = bot
        self.schedule_manager = schedule_manager
        # /ask's turn, and that of a message they ask about
        # (main_discord._answer_command): it is that of a message to him, and
        # main_discord imports this module.
        self._answer = answer
        # Admission control for the slow commands. Waiters park on the
        # event loop, NOT on a pool thread, so a queue of /gen requests can
        # never starve the shared blocking pool of workers.
        #
        # Instance-level, not module-level, on purpose: asyncio primitives bind
        # to the first loop that awaits them. A module-level semaphore would
        # attach to whichever test's loop ran first, and in production would
        # wedge /gen permanently after a gateway reconnect built a new loop.
        self._image_semaphore = asyncio.Semaphore(IMAGE_GEN_MAX_CONCURRENCY)
        self._tts_semaphore = asyncio.Semaphore(TTS_MAX_CONCURRENCY)
        # A message context menu cannot be declared in a cog's class body the
        # way slash commands are, so it is built here and put on the tree in
        # cog_load. DMs with the bot only: relayed messages never appear
        # anywhere else, and in a server it would clutter every message.
        self._block_sender_menu = app_commands.ContextMenu(
            name="Block this sender",
            callback=self.block_sender_from_message,
            # Laid over the bot's own (main_discord.make_client), so what it
            # isn't for is said too.
            allowed_contexts=app_commands.AppCommandContext(guild=False, dm_channel=True),
            allowed_installs=app_commands.AppInstallationType(guild=True),
        )
        # On any message, wherever his commands are. Discord gives him the one
        # they chose, words and all, where it sends him no others.
        self._ask_menu = app_commands.ContextMenu(name="Ask Fritz about this", callback=self.ask_about_message)
        # On a person, where /tell is.
        self._tell_menu = app_commands.ContextMenu(
            name="Tell through Fritz",
            callback=self.tell_person,
            allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=False),
            allowed_installs=app_commands.AppInstallationType(guild=True),
        )
        self._menus = (self._ask_menu, self._block_sender_menu, self._tell_menu)

    async def cog_load(self) -> None:
        for menu in self._menus:
            self.bot.tree.add_command(menu)

    async def cog_unload(self) -> None:
        for menu in self._menus:
            self.bot.tree.remove_command(menu.name, type=menu.type)

    async def cog_app_command_error(self, interaction: discord.Interaction,
                                    error: app_commands.AppCommandError) -> None:
        """discord.py dispatches every failure from a command in this cog here."""
        await handle_app_command_error(interaction, error)

    # ── Scheduled tasks ───────────────────────────────────────────────────────

    schedule = app_commands.Group(name="schedule", description="Manage scheduled Fritz tasks")

    @schedule.command(name="add", description="Schedule a recurring Fritz prompt in this channel")
    @app_commands.describe(
        every="When to run: choose one, or type an interval ('30m', '2h', '1d') or a cron ('0 9 * * *')",
        prompt="What to ask Fritz each time",
        description="Optional label to help identify this schedule",
        ping="Mention you each time, so that you are notified (a private message always notifies you)",
    )
    async def schedule_add(
        self,
        interaction: discord.Interaction,
        every: app_commands.Range[str, 1, 100],
        prompt: app_commands.Range[str, 1, 1500],
        description: Optional[app_commands.Range[str, 1, 100]] = None,
        ping: bool = False,
    ):
        METRICS.increment("discord_commands.schedule_add")
        if fritz_utils.secret_shaped(prompt) or fritz_utils.secret_shaped(description):
            # A schedule keeps both, lists them back and replays the prompt
            # to Fritz on every run.
            METRICS.increment("pasted_key_refused")
            await interaction.response.send_message(
                linked(fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY + " No schedule was made.")),
                ephemeral=True)
            return
        if self.schedule_manager is None:
            await interaction.response.send_message(
                "Scheduler is not available.", ephemeral=True
            )
            return
        if interaction.guild_id is not None and not scheduler.may_write_there(interaction):
            # Each would be written here, as a message like any other.
            await interaction.response.send_message(_NOT_HERE.format(seal=mark("refused")), ephemeral=True)
            return
        try:
            schedule_id = self.schedule_manager.add_schedule(
                user_id=_identity(interaction),
                channel_id=interaction.channel_id,
                guild_id=interaction.guild_id,
                prompt=prompt,
                schedule_expr=every,
                description=description or "",
                ping=interaction.user.id if ping else None,
            )
            made = {"id": schedule_id, "schedule": scheduler.read_every(every), "timezone": fritz_utils.SCHEDULE_TIMEZONE}
            coming = _next_line(self.schedule_manager, made)
            await interaction.response.send_message(
                f"{mark('done')} Schedule `{schedule_id}` created.\n"
                f"**When:** {schedule_when(made)}\n"
                + (f"{coming}\n" if coming else "")
                + f"**Prompt:** {_echo(prompt)}",
                ephemeral=True,
            )
        except scheduler.TooManySchedules as e:
            await interaction.response.send_message(f"{mark('refused')} {linked(str(e))}", ephemeral=True)
        except ValueError as e:             # says back what they typed
            await interaction.response.send_message(f"{mark('refused')} {e}", ephemeral=True)
        except Exception as e:
            await _reply_error(interaction, "discord_commands.schedule_add", e)

    @schedule_add.autocomplete("every")
    async def _schedule_add_every(self, interaction: discord.Interaction,
                                  current: str) -> list[app_commands.Choice[str]]:
        needle = current.casefold().strip()
        zone = f" ({fritz_utils.SCHEDULE_TIMEZONE})"
        out = [app_commands.Choice(name=name + (zone if scheduler.is_cron(every) else ""), value=every)
               for name, every in _PRESETS if needle in name.casefold() or every.startswith(needle)]
        if scheduler.can_run(current):
            # Theirs, said back, and first: "0 8 * * mon" also begins the
            # weekdays', and with nothing to choose Discord would say that
            # nothing matched.
            typed = scheduler.read_every(current)
            if typed not in [choice.value for choice in out]:
                said = schedule_when({"schedule": typed, "timezone": fritz_utils.SCHEDULE_TIMEZONE})
                out.insert(0, app_commands.Choice(name=_plain(said.replace("`", ""))[:100], value=current.strip()[:100]))
        return out

    @schedule.command(name="list", description="List your active scheduled tasks")
    async def schedule_list(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.schedule_list")
        if self.schedule_manager is None:
            await interaction.response.send_message("Scheduler is not available.", ephemeral=True)
            return
        found = _schedules_of(self.schedule_manager, _identity(interaction))
        kept_under, schedules = {s["id"]: who for who, s in found}, [s for _who, s in found]
        if not schedules:
            await interaction.response.send_message(
                linked("You have no scheduled tasks. Use `/schedule add` to create one."), ephemeral=True
            )
            return
        names = [f"`{s['id']}` · {schedule_when(s)}" + (f" — {s['description']}" if s["description"] else "") for s in schedules]
        # Of those with no row, one without a label is told by how it begins.
        foot = _the_rest([_echo(name if s["description"] else f"{name} — {' '.join(s['prompt'].split())}", 100)
                          for s, name in zip(schedules[_ROWS:], names[_ROWS:])], "/schedule remove")
        # A few long prompts pass what Discord takes. The label goes first.
        most = (_ROWS_CHARS - len(foot)) // min(len(schedules), _ROWS)
        rows = []
        for s, name in zip(schedules[:_ROWS], names):
            name = _echo(name, min(256, most // 2))
            about = ["Mentions you each time."] * (bool(s.get("ping")) and scheduler.due(s["schedule"]) is None) + [s["prompt"]]
            says = [name, *filter(None, [_next_line(self.schedule_manager, s)]), *about]
            # What it was, so that one pressed by mistake can be set again, but
            # for the end of a long prompt.
            rows.append((s["id"], _echo("\n".join(says), most), _echo("\n".join([f"Removed: {name}", *about]), most)))

        async def remove(schedule_id: str) -> None:
            self.schedule_manager.remove_schedule(schedule_id, kept_under[schedule_id])

        await interaction.response.send_message(
            view=_Rows(interaction, "discord_commands.schedule_remove", "### Your scheduled tasks", rows, foot, "Remove", "Removed", remove),
            ephemeral=True)

    @schedule.command(name="remove", description="Remove a scheduled task by its ID")
    @app_commands.describe(schedule_id="Choose one, or give the ID /schedule list shows")
    async def schedule_remove(self, interaction: discord.Interaction,
                              schedule_id: app_commands.Range[str, 1, 32]):
        METRICS.increment("discord_commands.schedule_remove")
        if self.schedule_manager is None:
            await interaction.response.send_message("Scheduler is not available.", ephemeral=True)
            return
        try:
            me = _identity(interaction)
            whose = {s["id"]: who for who, s in _schedules_of(self.schedule_manager, me)}
            removed = self.schedule_manager.remove_schedule(schedule_id, whose.get(schedule_id, me))
            if removed:
                await interaction.response.send_message(
                    f"{mark('done')} Schedule `{schedule_id}` removed.", ephemeral=True
                )
            else:
                await interaction.response.send_message(
                    f"{mark('refused')} No schedule found with ID `{schedule_id}`.", ephemeral=True
                )
        except PermissionError as e:
            await interaction.response.send_message(f"{mark('refused')} {e}", ephemeral=True)
        except Exception as e:
            await _reply_error(interaction, "discord_commands.schedule_remove", e)

    @schedule_remove.autocomplete("schedule_id")
    async def _schedule_remove_which(self, interaction: discord.Interaction,
                                     current: str) -> list[app_commands.Choice[str]]:
        # Read on the event loop, and the id not recorded: see _relay_block_who.
        if self.schedule_manager is None:
            return []
        me = canonical_user_id("discord", interaction.user.id)
        needle = current.casefold().strip()
        out = []
        for _who, s in _schedules_of(self.schedule_manager, me):
            which = f" — {schedule_when(s)} · {s['id']}".replace("`", "")
            about = _echo(_plain(" ".join((s["description"] or s["prompt"]).split())), max(20, 100 - len(which)))
            name = (about + which)[:100]
            if needle in name.casefold():
                out.append(app_commands.Choice(name=name, value=s["id"]))
        return out[:25]

    @schedule.command(name="list_all", description="(Admin) List scheduled tasks across all users")
    async def schedule_list_all(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.schedule_list_all")
        if not await _require_admin(interaction):
            return
        if self.schedule_manager is None:
            await interaction.response.send_message("Scheduler is not available.", ephemeral=True)
            return
        schedules = self.schedule_manager.list_all_schedules()
        if not schedules:
            await interaction.response.send_message("No schedules registered.", ephemeral=True)
            return
        lines = [f"**All scheduled tasks ({len(schedules)}):**"]
        for s in schedules:
            label = f" — {s['description']}" if s["description"] else ""
            lines.append(
                f"`{s['id']}` (@{s['user_id']}) {schedule_when(s)}{label}\n  _{s['prompt']}_"
            )
        body = "\n".join(lines)
        # Long lists chunk into multiple ephemeral replies to respect the 2000-char limit.
        chunks = split_into_chunks(body)
        await interaction.response.send_message(chunks[0], ephemeral=True)
        for chunk in chunks[1:]:
            await interaction.followup.send(chunk, ephemeral=True)

    # ── Privacy: /forget and /export ─────────────────────────────────────────

    forget = app_commands.Group(name="forget", description="Delete data Fritz has stored about you")

    async def _forget_one(self, interaction: discord.Interaction, scope: str,
                          operation, *args, report) -> None:
        """Run one /forget operation and say truthfully what happened.

        Acknowledged BEFORE the store work, like /voice, /gen and /lore. These
        deletes go through the shared blocking pool, which a long model turn can
        fill, so the work can outlast Discord's three-second deadline — and
        once the token has expired the reply fails, telling someone their
        deletion did not happen when it already has. The error path copes
        either way (_reply_error).

        One body rather than three, because the three used to differ only in
        the wording and that is precisely where "a failure reads as a success"
        would come back.
        """
        user_id = _identity(interaction)
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            count = await run_blocking(operation, user_id, *args)
        except privacy.PrivacyOperationFailed as e:
            # No audit line: there is no outcome to record, and writing one
            # would put a deletion in the log that never happened.
            logger.error("/forget %s failed for %s: %s", scope, user_id, e)
            await say(interaction, _FORGET_FAILED, ephemeral=True)
            return
        audit_log("forget", user_id=user_id, scope=scope, removed=count)
        await say(interaction, report(count), ephemeral=True)

    @forget.command(name="memories", description="Delete every memory and profile entry Fritz has saved about you")
    async def forget_memories_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.forget.memories")
        await self._forget_one(
            interaction, "memories", privacy.forget_memories,
            report=lambda count: f"{mark('done')} Removed {count} memory entry(ies).",
        )

    @forget.command(name="conversation", description="Reset your conversation thread — next message starts fresh")
    async def forget_conversation_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.forget.conversation")
        await self._forget_one(
            interaction, "conversation", privacy.forget_conversation,
            report=lambda count: (
                f"{mark('done')} Cleared {count} checkpoint row(s). Your next message "
                "starts a fresh thread."),
        )

    @forget.command(name="schedules", description="Cancel every scheduled task you have")
    async def forget_schedules_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.forget.schedules")
        await self._forget_one(
            interaction, "schedules", privacy.forget_schedules,
            self.schedule_manager,
            report=lambda count: f"{mark('done')} Cancelled {count} schedule(s).",
        )

    @forget.command(
        name="all",
        description=_forget_all_description(fritz_utils.GW2_ENABLED),
    )
    async def forget_all_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.forget.all")
        user_id = _identity(interaction)
        # Guild Wars 2 is named only to somebody who registered a key. When
        # that cannot be read in time it is named as a maybe: a line too many
        # costs nothing, and a key deleted unannounced is what must not happen.
        # In time, because this is the interaction's first response, due in
        # three seconds, and the pool it waits on can be full of model turns.
        try:
            held = await asyncio.wait_for(run_blocking(gw2_store.held, user_id), _GW2_HELD_WAIT_S)
            gw2 = _GW2_HELD if held else ""
        except Exception as e:
            logger.info("could not look for a GW2 key before /forget all: %s", type(e).__name__)
            gw2 = _GW2_MAYBE
        # Two-step confirmation: present a confirm/cancel view to the user.
        view = _ForgetConfirmView(user_id, self.schedule_manager, origin=interaction)
        await interaction.response.send_message(
            "\u26a0\ufe0f This will permanently delete:\n"
            "\u2022 all stored memories and your profile\n"
            "\u2022 your conversation history checkpoint\n"
            "\u2022 every scheduled task you have\n"
            "\u2022 your workspace registration (files on disk are kept)\n"
            "\u2022 the name I know you by, and your deck of cards, tries at the lock, part in a game that is still on "
            "and place on the lists of who may ask for films, if there are any\n"
            "\u2022 every message relayed to or from you, as I hold it. What was "
            "delivered stays in the Discord DMs it went to: I cannot unsend it\n"
            + gw2 +
            "\n" + _RELAY_KEPT + "\n"
            "\n" + linked(_BLOCKS_KEPT) + "\n"
            "\n" + _copies_kept() + _TRACES + "\n"
            "\nClick **Confirm** within 30 seconds to proceed.",
            view=view, ephemeral=True,
        )

    @app_commands.command(
        name="export",
        description="Download a JSON snapshot of all data Fritz has stored about you",
    )
    async def export_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.export")
        user_id = _identity(interaction)
        await interaction.response.defer(ephemeral=True, thinking=True)
        data = await run_blocking(privacy.export_user_data, user_id, self.schedule_manager)
        if data.get("workspace_path") and not _shown_paths(interaction):
            data["workspace_path"] = _SOMEWHERE_HERE
        # ensure_ascii=False: relayed bodies are whatever people typed, and an
        # emoji escaped as \ud83d\ude00 is three times its UTF-8 size.
        payload = json.dumps(data, indent=2, default=str, ensure_ascii=False).encode("utf-8")
        # Discord's free-tier per-message attachment cap is 25 MB; we cap at 8 MB
        # as a comfortable safety margin since exports should be tiny.
        if len(payload) > _EXPORT_MAX_BYTES:
            await say(interaction, linked(_export_too_large(data, len(payload))), ephemeral=True)
            return
        audit_log("export", user_id=user_id, bytes=len(payload))
        attachment = discord.File(
            io.BytesIO(payload), filename=f"misterfritz_export_{user_id}.json",
        )
        note = ("Here's your data. Stored locally on this server — nothing was "
                "sent to a third party.")
        if data.get("failed"):
            # An export that silently omits a section is worse than a partial
            # one: somebody checking what is held about them would read the
            # absence as an answer.
            note += (f"\n\n{mark('caution')} Incomplete: I could not read "
                     f"{', '.join(sorted(data['failed']))}. What is there is "
                     "complete; that part is missing, not empty.")
        await say(interaction, note, file=attachment, ephemeral=True)

    # ── Dice and cards ────────────────────────────────────────────────────────

    @app_commands.command(name="roll", description="Roll dice: every one of them is shown")
    @app_commands.rename(what="dice")
    @app_commands.describe(what="For example 1d20+7 adv, 4d6kh3, 6d10>=8, or 2d6+3 fire; 1d4 cold. One d20, if you leave it out")
    async def roll_slash(self, interaction: discord.Interaction, what: app_commands.Range[str, 1, 200] = "1d20"):
        METRICS.increment("discord_commands.roll")
        if fritz_utils.secret_shaped(what):
            await _refuse_key(interaction)
            return
        try:
            rolls = await asyncio.to_thread(discord_games.Rolls, what, interaction.user.id, _display(interaction))
        except dice.Unreadable as e:
            await interaction.response.send_message(str(e), ephemeral=True)
            return
        await rolls.put_up(interaction)

    @app_commands.command(name="draw", description="Draw cards from a deck of your own")
    @app_commands.describe(num_cards="How many cards to draw (1-40)")
    async def draw_slash(self, interaction: discord.Interaction,
                         num_cards: app_commands.Range[int, 1, 40]):
        METRICS.increment("discord_commands.draw")
        await interaction.response.defer(thinking=True)
        drawn = await run_blocking(cards.draw, num_cards, _identity(interaction))
        hand = await asyncio.to_thread(discord_games.Hand, drawn, _identity(interaction), interaction.user.id,
                                       _display(interaction))
        await hand.put_up(interaction)

    @app_commands.command(name="cards_remaining", description="Check cards remaining in the deck")
    async def cards_remaining_slash(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        await say(interaction, await run_blocking(cards.get_remaining_card_number, _identity(interaction), _display(interaction)),
                  ephemeral=False)

    @app_commands.command(name="reload_deck", description="Reloads the deck (use if you goof up)")
    async def reload_deck_slash(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        await say(interaction, await run_blocking(cards.reload_deck, _identity(interaction), _display(interaction)), ephemeral=False)

    @app_commands.command(name="lock", description="The day's puzzle, the same for everybody: open it in seven tries")
    async def lock_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.lock")
        await interaction.response.defer(ephemeral=True, thinking=True)
        who = _identity(interaction)
        lock = discord_games.Lock(await run_blocking(daily_lock.look, who), who, interaction.user.id, _display(interaction),
                                  in_a_room=interaction.guild_id is not None)
        await lock.put_up(interaction)

    @app_commands.command(name="oracle", description="My 22 old cards: one for your day, three for a question, or five laid as a table")
    @app_commands.rename(many="cards")
    @app_commands.describe(
        many="How many I deal: one for today, unless you say. With more, a form lets you ask them something",
        private="Whether only you see them. Off, unless you turn it on")
    @app_commands.choices(many=[app_commands.Choice(name=name, value=n) for n, name in (
        (1, "One, for today"), (3, "Three, for a question"), (5, "Five, laid as a table"))])
    async def oracle_slash(self, interaction: discord.Interaction, many: int = 1, private: bool = False):
        METRICS.increment("discord_commands.oracle")
        if many == 1:
            await self._deal(interaction, "", many, private)
        else:
            await interaction.response.send_modal(_OracleForm(partial(self._deal, many=many, private=private)))

    async def _deal(self, interaction: discord.Interaction, question: str, many: int, private: bool) -> None:
        """/oracle's cards; or, for what is no question for cards, what he says
        in their place, which only whoever asked sees."""
        if fritz_utils.secret_shaped(question):
            await _refuse_key(interaction)
            return
        if oracle.in_danger(question):
            await interaction.response.send_message(oracle.INSTEAD[oracle.DANGER], ephemeral=True)
            return
        in_a_room = interaction.guild_id is not None
        alone, ephemeral = private or not in_a_room, private and in_a_room
        ask, kind = partial(self._ask_apart, alone), oracle.FOR_CARDS
        if question:
            kind = await self._kind_of(interaction, question, ask)
            if kind in oracle.INSTEAD:
                await say(interaction, oracle.INSTEAD[kind], ephemeral=in_a_room)
                return
        word = None
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=ephemeral, thinking=True)
        elif in_a_room and not private:
            # Put off for them alone until that was known. It has to be answered
            # there, or the cards would be: what comes after is for everybody.
            word = await say(interaction, "I lay them out.", ephemeral=True)
        day = oracle.today() if many == 1 else None
        # Under whom they are linked to, as a desk of theirs shows it (widgets).
        who = fritz_utils.resolve_identity(_identity(interaction))
        dealt = (await run_blocking(oracle.of_the_day, who, day),) if day else oracle.laid(many)
        table = await asyncio.to_thread(partial(
            discord_games.Oracle, dealt, interaction.user.id, _display(interaction), question=question, kind=kind, day=day,
            alone=alone, ephemeral=ephemeral, ask=ask, tell=self._tell_cards))
        await table.put_up(interaction)
        if word:
            with contextlib.suppress(discord.HTTPException):
                await interaction.delete_original_response()

    async def _kind_of(self, interaction: discord.Interaction, question: str, ask) -> str:
        """What kind of question it is (oracle.sort_of). Nothing anybody else
        sees comes of it before that is known: he answers at once or, where it
        takes him longer, has it put off for whoever asked alone."""
        no_longer = threading.Event()
        asking = asyncio.ensure_future(ask(interaction, oracle.to_sort(question), no_longer))
        asking.add_done_callback(lambda one: one.cancelled() or one.exception())
        said = ""
        for wait_s in (_SORTS_AT_ONCE_S, _SORTS_S):
            if (await asyncio.wait({asking}, timeout=wait_s))[0]:
                if e := asking.exception():
                    logger.info("/oracle's question wasn't sorted: %s", type(e).__name__)
                else:
                    said = asking.result()
                break
            if not interaction.response.is_done():
                await interaction.response.defer(ephemeral=interaction.guild_id is not None, thinking=True)
        else:
            no_longer.set()
            logger.info("/oracle's question wasn't sorted in time")
        return oracle.sort_of(question, said)

    # ── At the table (discord_parlour) ────────────────────────────────────────

    @app_commands.command(name="whoisfritz", description="A game: each answers one question in private, I do too, and you find mine")
    @app_commands.allowed_contexts(guilds=True, dms=False)
    @app_commands.describe(minutes="How long there is to answer, and then to guess. Five, if you leave it out")
    async def whoisfritz_slash(self, interaction: discord.Interaction,
                               minutes: app_commands.Range[int, 1, discord_parlour.WHO.MOST_MINUTES] = discord_parlour.WHO.MINUTES):
        METRICS.increment("discord_commands.whoisfritz")
        await discord_parlour.WHO.begin(interaction, minutes, self.ask_for_a_game)

    async def ask_for_a_game(self, interaction: discord.Interaction, asked: str) -> str:
        """What he says to that, or nothing where he can't think: a game that
        needs him then doesn't begin."""
        try:
            return await self._ask_apart(False, interaction, asked, called="whoisfritz")
        except Exception as e:
            fritz_error("discord_commands.whoisfritz", e)
            return ""

    @app_commands.command(name="initiative", description="Keep the order of turns in a fight: join, and I say who is next")
    @app_commands.allowed_contexts(guilds=True, dms=False)
    async def initiative_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.initiative")
        await discord_parlour.TURNS.begin(interaction)

    almanac = app_commands.Group(
        name="almanac", description="For who manages a server: one post I keep there, the week ahead or tonight in Tyria", guild_only=True,
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=False),
        default_permissions=discord.Permissions(manage_guild=True))

    @almanac.command(name="here", description="Keep it in this channel, each in place of the last; for who manages the server")
    @app_commands.describe(what="What is in it. The week ahead, if you leave it out")
    @app_commands.choices(what=[app_commands.Choice(name=name, value=value) for name, value in discord_almanac.offered()])
    async def almanac_here(self, interaction: discord.Interaction, what: str = discord_almanac.WEEK):
        METRICS.increment("discord_commands.almanac.here")
        await discord_almanac.ALMANAC.here(interaction, what)

    @almanac.command(name="stop", description="No more of it; for who manages the server")
    async def almanac_stop(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.almanac.stop")
        await discord_almanac.ALMANAC.stop(interaction)

    async def _ask_apart(self, alone: bool, interaction: discord.Interaction, asked: str,
                         cancel_event: threading.Event | None = None, *, called: str = "oracle") -> str:
        """What he makes of /oracle's cards, or of a question for them; or his
        answer in a game. It is no part of any conversation with them, and
        nothing of it is kept (mister_fritz.aside)."""
        user_id = _identity(interaction)
        try:
            with discord_status.LINE.attending():
                began = time.perf_counter()
                said = await run_blocking(
                    aside, asked, user_id, private=alone, channel_id=interaction.channel_id, schedule_manager=self.schedule_manager,
                    workspace_root=workspace_store.get(user_id), relay={"sender": user_id, "guild_id": interaction.guild_id},
                    plex=await discord_plex.invited(user_id, interaction.guild_id),
                    cancel_event=cancel_event)
                METRICS.record_latency(f"discord_commands.{called}.asked", time.perf_counter() - began)
                return said
        except Exception:               # counted where it is told (Up.failed)
            discord_status.LINE.doubt()
            raise

    async def _tell_cards(self, interaction: discord.Interaction, said: str) -> None:
        """The same aloud, where whoever had them read sits in a voice channel.
        It is there in writing, so whatever goes wrong is for the log."""
        speaker, voice = speech.voice(), getattr(interaction.user, "voice", None)
        if interaction.guild is None or not (speaker and voice and voice.channel):
            return
        try:
            with discord_voice.wanted(interaction.guild):
                coming = asyncio.create_task(self._come(interaction))
                samples = await self.aloud(speaker, said)
                if await coming is not None or samples is None:
                    return
                sound = await run_blocking(speech.for_a_channel, samples)
                # They, or he, may be somewhere else by now: it is for them, and
                # not for those they left.
                now = interaction.user.voice
                if now and now.channel and await self._come(interaction) is None:
                    interaction.guild.voice_client.say(sound)
        except Exception:
            logger.warning("A reading of /oracle's wasn't said aloud", exc_info=True)

    # ── General ───────────────────────────────────────────────────────────────

    @app_commands.command(name="hello", description="Say hello to the bot")
    async def hello_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.hello")
        await interaction.response.send_message(f"At your service, {_display(interaction)}.")

    @app_commands.command(name="health", description="Ask how he is: his mind, his voice, your reminders")
    async def health_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.health")
        # Theirs alone to see: it was the one answer that put figures into a
        # channel's history. Ollama is asked, which may take seconds not to answer.
        await interaction.response.defer(ephemeral=True, thinking=True)
        snap = get_health_snapshot()
        up_for = _format_uptime(int(snap["uptime_sec"]))
        manager = self.schedule_manager
        kept = manager is not None and manager.scheduler.running
        waiting = 0
        if kept:
            try:
                # Not on the pool, which is full of model turns when somebody
                # wants to know what ails him.
                waiting = len(await asyncio.wait_for(asyncio.to_thread(_schedules_of, manager, _identity(interaction)), 2))
            except Exception as e:
                logger.warning("/health could not count reminders: %s", type(e).__name__)
        plain = front_desk.health(await discord_status.LINE.mind(), (kept, waiting), up_for)
        await front_desk.Health(plain, front_desk.figures(snap, up_for), interaction.user.id).put_up(interaction)

    @app_commands.command(name="help", description="Show what Mister Fritz can do")
    async def help_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.help")
        admin = fritz_utils.is_admin(canonical_user_id("discord", interaction.user.id),
                                     display_name=interaction.user.name)
        topics = front_desk.topics(self.bot.tree, admin=admin, in_dm=interaction.guild_id is None,
                                   documents=fritz_utils.may_search_documents(_identity(interaction)),
                                   carries=relay_tool_on(), gw2=await _gw2_registered(interaction),
                                   films=await discord_plex.invited(_identity(interaction), interaction.guild_id),
                                   owner=plex_guests.is_owner(_identity(interaction)))
        await front_desk.Help(topics, interaction.user.id).put_up(interaction)

    @app_commands.command(name="about", description="Who he is: his version, his models, and where what he knows is kept")
    async def about_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.about")
        card = await asyncio.to_thread(front_desk.about, __version__, THINKING_OLLAMA_MODEL, FAST_OLLAMA_MODEL,
                                       _format_uptime(int(get_health_snapshot()["uptime_sec"])), gw2=fritz_utils.GW2_ENABLED)
        await discord_cards.Up(card, ephemeral=True).put_up(interaction)

    # ── AI / content ──────────────────────────────────────────────────────────

    @app_commands.command(name="ask", description="Ask me anything: only you see the answer, unless you say otherwise")
    @app_commands.describe(
        prompt="What you ask me",
        private="Whether only you see the answer. On, unless you turn it off",
        file="A picture, a recording or a small text file to go with it")
    async def ask_slash(self, interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 2000],
                        private: bool = True, file: Optional[discord.Attachment] = None):
        METRICS.increment("discord_commands.ask")
        if fritz_utils.secret_shaped(prompt) or (file and fritz_utils.secret_shaped(file.filename)):
            await _refuse_key(interaction)
            return
        await self._answer(interaction, prompt, private, file, _identity(interaction), _display(interaction))

    async def ask_about_message(self, interaction: discord.Interaction, message: discord.Message):
        """Apps -> "Ask Fritz about this" (plan 23, R23), on any message."""
        METRICS.increment("discord_commands.ask_about")
        seen = discord_reading.glance(message)
        if fritz_utils.secret_shaped(seen):
            await _refuse_key(interaction, discord_reading.refuses_key(message, interaction.user))
        elif not seen:
            await interaction.response.send_message(f"{discord_reading.NOTHING_THERE} {discord_reading.WHAT_HE_READS}", ephemeral=True)
        else:
            begins = discord_reading.begins(message, self.bot.user, interaction.user)
            await interaction.response.send_modal(_ChosenForm(message, begins, self._answer))

    async def aloud(self, speaker: speech.Voice, text: str):
        """`text` as `speaker` says it (speech.say: samples, or None when
        there is no word in it), once whoever asked before has theirs: /voice,
        the voice notes and what is asked in the chat of the voice channel he
        stays in (main_discord) wait in one line."""
        # The wait is timed apart: a /voice that waits on another user's
        # synthesis should not report that wait as its own work. See the note
        # in gen_slash.
        queued_at = time.perf_counter()
        async with self._tts_semaphore:
            METRICS.record_latency("discord_commands.voice.tts.queue",
                                   time.perf_counter() - queued_at)
            with METRICS.time_block("discord_commands.voice.tts"):
                return await run_blocking(speech.say, speaker, text)

    @app_commands.command(name="voice", description="Say something to me, and hear my answer")
    @app_commands.describe(message="What you say to me")
    async def voice_slash(self, interaction: discord.Interaction,
                          message: app_commands.Range[str, 1, 1500]):
        if fritz_utils.secret_shaped(message):
            # Before the defer, which is public, so this answer can be
            # private: /voice says its text back to the channel.
            METRICS.increment("pasted_key_refused")
            await interaction.response.send_message(
                linked(fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY)), ephemeral=True)
            return
        if why := speech.lacking():
            # Before it too, for the same reason.
            await interaction.response.send_message(why, ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        with discord_voice.wanted(interaction.guild), discord_status.LINE.attending():
            await self._answer_aloud(interaction, message)

    async def _answer_aloud(self, interaction: discord.Interaction, message: str) -> None:
        # While he thinks of it, as he isn't heard the moment he comes in.
        coming = asyncio.create_task(self._come(interaction))
        try:
            with METRICS.time_block("discord_commands.voice"):
                response_data = await run_blocking(
                    ask_stuff, message, MessageSource.DISCORD_VOICE, _identity(interaction),
                    display_name=_display(interaction),
                    channel_key=str(interaction.channel_id) if interaction.channel_id else None,
                    # Never private: the reply is spoken, or posted to the
                    # channel (gw2_tools.gate).
                    surface="discord", private=False,
                    plex=await discord_plex.invited(_identity(interaction), interaction.guild_id),
                    about="\n".join(filter(None, (
                        discord_reading.place(interaction.channel, interaction.guild),
                        discord_reading.not_from_a_command(interaction.guild is not None, relay_tool_on())))),
                )
                original_response = response_data["text"]
            if response_data.get("interrupted"):
                # He is told to stop, which nobody else can do to this one.
                await say(interaction, discord_turns.CALLED_AWAY, ephemeral=False)
                await coming
                return
            # Outside the agent timer: aloud() has its own.
            said = await self.aloud(speech.voice(), original_response)
        except Exception as e:
            # Previously absent: a failure in either call raised out of the
            # handler, leaving the deferred interaction hanging with a spinner
            # until Discord timed it out.
            # record=False — see the note in gen_slash.
            discord_status.LINE.doubt()
            await _reply_error(interaction, "discord_commands.voice", e, note=why_not(e), record=False)
            await coming
            return
        try:
            if said is None:
                # No word in it: an emoji, a rule of dashes.
                for chunk in split_into_chunks(original_response) or ["I have nothing to say to that, sir."]:
                    await say(interaction, chunk, ephemeral=False)
                await coming
            else:
                await self._say_there(interaction, message, said, coming)
        except discord.DiscordException as e:
            # No record= here: this block is OUTSIDE the time_block above, so
            # nothing has recorded this failure yet.
            await _reply_error(interaction, "discord_commands.voice", e)
        # A picture he made can't be heard.
        for made in response_data.get("image_paths") or ():
            try:
                await say(interaction, None, ephemeral=False, file=discord.File(made))
            except (discord.DiscordException, *scheduler.AWAY) as e:
                logger.warning("A picture made for /voice didn't get through: %s: %s", type(e).__name__, e)

    async def _say_there(self, interaction: discord.Interaction, message: str, said, coming) -> None:
        """`said`, aloud: in the voice channel, or sent where he can't."""
        kept_out = await coming
        if kept_out is None or isinstance(kept_out, discord_voice.NotNow):
            sound = await run_blocking(speech.for_a_channel, said)
            # They, or he, may be somewhere else by now.
            kept_out = await self._come(interaction)
        if kept_out is None:
            before, begun = interaction.guild.voice_client.say(sound)
            in_turn = f", after the {'one' if before == 1 else before} before it" if before else ""
            answer = await say(interaction, f"Playing voice for: '{_echo(message)}'{in_turn}", ephemeral=False)
            if await begun:
                return
            with contextlib.suppress(discord.HTTPException):
                await answer.edit(content="I could not say it in the channel after all, so I send it instead, sir.")
        else:
            answer = await say(interaction, f"{kept_out} I send it instead.", ephemeral=False)
        sound = await run_blocking(voice_message.ogg_opus, said)
        # In reply to that, and not as it: this command was put off.
        if not (sound and interaction.channel
                and await voice_message.send(interaction.channel, sound, said, answer)):
            file = discord.File(io.BytesIO(sound or speech.as_wav(said)), "fritz.ogg" if sound else "fritz.wav")
            await answer.edit(attachments=[file])

    async def _come(self, interaction: discord.Interaction) -> discord_voice.CannotJoin | None:
        """Be where whoever asked can hear him: in the voice channel they are
        in or, with them in none, the one he is in. None, or why he isn't."""
        if interaction.guild is None:
            return discord_voice.CannotJoin("I am in no voice channel here, sir.")
        voice = interaction.user.voice
        try:
            await discord_voice.come(interaction.guild, voice and voice.channel)
            return None
        except discord_voice.CannotJoin as e:
            why, failed = e, e.__cause__
        except Exception as e:
            why, failed = discord_voice.CannotJoin("The channel declined my company. It happens."), e
        if failed:
            METRICS.record_error("discord_commands.voice.join", failed)
            logger.warning("He couldn't come to say it", exc_info=failed)
        return why

    @app_commands.command(name="gen", description="Generate an image based on a prompt")
    @app_commands.describe(prompt="The image description")
    async def gen_slash(self, interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 1000]):
        if why := image_guard.lacking():
            # As /voice: before the defer, which is public.
            await interaction.response.send_message(why, ephemeral=True)
            return
        try:
            # generate_image asks as well. Here it is before the defer, which
            # is public, so that the refusal is between him and who asked.
            image_guard.check(prompt)
        except image_guard.Refused as e:
            await interaction.response.send_message(str(e), ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        logger.info("Image generation request: %s", prompt)
        try:
            if self._image_semaphore.locked():
                await discord_answers.meanwhile(interaction, "\U0001f5bc️ Queued — another image is rendering.")
            # The semaphore is acquired OUTSIDE the timer. Enclosing it meant
            # a queued /gen reported another user's render as its own latency:
            # with IMAGE_GEN_MAX_CONCURRENCY=1 the recorded time was mostly
            # queue wait, which made the histogram unusable for answering "is
            # generation slow?". Queue time is still measured — separately,
            # where it answers a different and equally useful question.
            queued_at = time.perf_counter()
            async with self._image_semaphore:
                METRICS.record_latency("discord_commands.gen.queue",
                                       time.perf_counter() - queued_at)
                with discord_status.LINE.attending(), METRICS.time_block("discord_commands.gen"):
                    # The import goes INSIDE the offloaded callable, not beside
                    # it. Deferring it off module scope keeps [image] optional,
                    # but executing it here would still run image_generator's
                    # module body — diffusers, torch, xformers and a
                    # torch.cuda.is_available() probe, ~10s measured — on the
                    # event loop, which is the freeze this offload exists to
                    # remove. Only the first /gen per process pays it; after
                    # that it is a sys.modules hit inside the worker thread.
                    output_file = await run_blocking(_render_image, prompt)
            with open(output_file, "rb") as made:
                picture = discord.File(io.BytesIO(made.read()), os.path.basename(output_file))
            await say(interaction, "I have it here, as you described it.", file=picture, ephemeral=False)
        except Exception as e:
            # record=False: time_block already recorded this failure and
            # re-raised it, so recording again double-counts the error.
            await _reply_error(interaction, "discord_commands.gen", e, record=False)

    @app_commands.command(name="lore", description="Search the documents kept on this host")
    @app_commands.describe(query="What to look for in them")
    async def lore_slash(self, interaction: discord.Interaction, query: app_commands.Range[str, 1, 1000]):
        if not fritz_utils.may_search_documents(_identity(interaction)):
            await interaction.response.send_message(
                "Those are my owner's own papers, and I open them for nobody else.", ephemeral=True)
            return
        # It heads the answer, for whoever may read that.
        if fritz_utils.secret_shaped(query):
            await _refuse_key(interaction)
            return
        # Theirs alone to ask about, and to read: not a whole channel's.
        private = not fritz_utils.DOCUMENTS_SHARED and interaction.guild_id is not None
        await interaction.response.defer(thinking=True, ephemeral=private)
        logger.info("Lore request: %s", query)
        # The first call also triggers document_engine.initialize_vectorstore(),
        # which walks DOC_FOLDER and ingests the whole corpus — unbounded
        # first-call latency, previously on the event loop.
        with discord_status.LINE.attending(), METRICS.time_block("discord_commands.lore"):
            found = await run_blocking(document_engine.look_up, query)
        if found.sources:
            # Where they are for everybody, so is the passage; else for whom
            # they are, who alone may ask.
            await front_desk.Lore(query, found, _card_safe, None if fritz_utils.DOCUMENTS_SHARED else interaction.user.id,
                                  private=private).put_up(interaction)
            return
        # Continuations go through say(), not channel.send: the latter posts
        # detached messages that can interleave with other traffic. The old
        # "The answer was over 2000 …" header announced an implementation
        # detail nobody asked about.
        # Empty is a real outcome here — the corpus may hold nothing on the
        # subject — and split_into_chunks returns [] for it, so without a
        # fallback the deferred interaction is never answered and the user
        # watches "thinking…" until it expires.
        for chunk in split_into_chunks(found.said) or ["The library holds nothing on that."]:
            await say(interaction, chunk, ephemeral=private)

    # ── Voice channel ─────────────────────────────────────────────────────────

    # In a server alone: there is no voice channel in a DM to join or leave.
    @app_commands.command(name="join", description="Join the voice channel you are currently in")
    @app_commands.allowed_contexts(guilds=True, dms=False)
    async def join_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.join")
        # In a DM it is a User, who is never in one.
        voice = getattr(interaction.user, "voice", None)
        channel = voice.channel if voice else None
        try:
            why = discord_voice.refusal(channel, interaction.guild and interaction.guild.me,
                                        speech.lacking())
            if why:
                await interaction.response.send_message(why, ephemeral=True)
                return
            # Before the call, which takes longer than the three seconds
            # Discord waits for an answer.
            await interaction.response.defer(thinking=True)
            await say(interaction, f"{await discord_voice.join(channel)} {discord_voice.IN_ITS_CHAT}", ephemeral=False)
        except discord_voice.CannotJoin as e:
            await _reply_error(interaction, "discord_commands.join", e.__cause__ or e, note=str(e))
        except Exception as e:
            await _reply_error(interaction, "discord_commands.join", e,
                               note="The channel declined my company. It happens.")

    @app_commands.command(name="leave", description="Leave the current voice channel")
    @app_commands.allowed_contexts(guilds=True, dms=False)
    async def leave_slash(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.leave")
        try:
            if not (interaction.guild and interaction.guild.voice_client):
                await interaction.response.send_message(
                    "I am not in a voice channel. One cannot leave a room one "
                    "was never in.", ephemeral=True
                )
                return
            # He waits for Discord to say he has gone.
            await interaction.response.defer(thinking=True)
            await discord_voice.leave(interaction.guild)
            await say(interaction, "Disconnected.", ephemeral=False)
        except Exception as e:
            await _reply_error(interaction, "discord_commands.leave", e,
                               note="I appear to be stuck. How undignified.")

    @commands.Cog.listener()
    async def on_voice_state_update(self, member, before, after):
        """Somebody came into a voice channel, or left one."""
        if before.channel != after.channel:
            await discord_voice.leave_if_alone(member.guild)

    # ── File workspace ────────────────────────────────────────────────────────

    workspace = app_commands.Group(name="workspace", description="Manage the file-tools workspace")

    @workspace.command(name="status", description="Show your current workspace, if any")
    async def workspace_status(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.workspace.status")
        author = _identity(interaction)
        current = workspace_store.get(author)
        if current:
            await interaction.response.send_message(
                f"Your workspace: `{current}`" if _shown_paths(interaction) else
                f"You have a workspace, {_SOMEWHERE_HERE}. Ask me what is in it.", ephemeral=True
            )
        else:
            await interaction.response.send_message(
                linked("You have no workspace. Run `/workspace enable` to create a sandboxed one."),
                ephemeral=True,
            )

    @workspace.command(
        name="enable",
        description="Create a sandboxed workspace for yourself and enable file tools",
    )
    async def workspace_enable(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.workspace.enable")
        author = _identity(interaction)
        try:
            path = workspace_store.enable_sandboxed(author)
        except Exception as e:
            await _reply_error(interaction, "discord_commands.workspace_enable", e)
            return
        runs = file_tools.may_run_programs(fritz_utils.resolve_identity(author))
        can = ("In your conversations I can now list, read, write, change and search files there"
               f"{', and run programs' if runs else ''}. ")
        if _shown_paths(interaction):
            said = f"{mark('done')} Workspace ready at `{path}`, on the PC I run on. {can}What you put in that folder, I can reach."
        else:
            said = (f"{mark('done')} Your workspace is ready: {_SOMEWHERE_HERE}. {can}To put one there, ask me to write it, "
                    "or attach a short text file and ask me to keep it there.")
        await interaction.response.send_message(said, ephemeral=True)

    @workspace.command(name="disable", description="Forget your workspace (files on disk are kept)")
    async def workspace_disable(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.workspace.disable")
        author = _identity(interaction)
        removed = workspace_store.remove(author)
        if removed:
            await interaction.response.send_message(
                f"{mark('done')} Workspace disabled. Your files were not deleted — re-enable any time.",
                ephemeral=True,
            )
        else:
            await interaction.response.send_message(
                "You don't have a workspace to disable.", ephemeral=True
            )

    @workspace.command(
        name="set",
        description="(Admin) Register an existing directory as your workspace",
    )
    @app_commands.describe(path="Absolute or ~ path to a directory on the bot host")
    async def workspace_set(self, interaction: discord.Interaction, path: app_commands.Range[str, 1, 260]):
        METRICS.increment("discord_commands.workspace.set")
        if not await _require_admin(interaction):
            return
        author = _identity(interaction)
        expanded = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(expanded):
            await interaction.response.send_message(
                f"Directory does not exist: `{expanded}`", ephemeral=True
            )
            return
        workspace_store.set_path(author, expanded)
        await interaction.response.send_message(
            f"{mark('done')} Workspace set to `{expanded}`. File tools active in conversations.",
            ephemeral=True,
        )

    # ── Direct-message relay ──────────────────────────────────────────────────
    # plans/12-direct-message-relay.md. The admission rules — caps, blocks, and
    # the order that keeps a block unprobeable — live in relay_store, not here,
    # so the phase-2 agent tool cannot route around them.

    # guild_only alone serialises only the deprecated dm_permission field;
    # allowed_contexts sends the current one. allowed_installs pins HOW Fritz
    # is present: without it, a copy of Fritz user-installed into someone's
    # account can run /tell from a server Fritz was never invited to, and DM
    # its members. All three on the Group, because on a subcommand they are
    # silently dropped; and all three are enforced by Discord, not by the
    # library, so tell_message checks both conditions itself as well.
    tell = app_commands.Group(
        name="tell",
        description="Carry a message to someone in this server, by DM",
        guild_only=True,
        # Laid over the bot's own (main_discord.make_client), which has DMs.
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=False),
        allowed_installs=app_commands.AppInstallationType(guild=True),
    )

    @tell.command(name="message",
                  description="Deliver your exact words to someone in this server, by DM")
    @app_commands.describe(
        recipient="Who to tell. They must be a member of this server.",
        message="Your words. They are delivered exactly as written, under your name.",
    )
    async def tell_message(self, interaction: discord.Interaction,
                           recipient: discord.Member,
                           message: app_commands.Range[str, 1, TELL_MAX_CHARS]):
        # `recipient: discord.Member`, not User: Discord resolves a Member only
        # for someone actually in this guild, with no member cache and no HTTP
        # call, and the library rejects anything else before this runs. That IS
        # the "anyone in a shared server" rule. User.mutual_guilds would be the
        # obvious alternative and is a trap: it scans the member cache, and the
        # members intent is off, so it would silently say no.
        METRICS.increment("discord_commands.tell.message")
        # First, always. Opening the DM and sending is two round trips against
        # a three-second acknowledgement deadline, and either can sleep on a 429.
        await interaction.response.defer(ephemeral=True, thinking=True)
        # Drawn now, before anything is decided, so that a block and a 403 are
        # measured from the same start. See _REFUSAL_WINDOW_SEC.
        deadline = _refusal_deadline()
        if not await self._nothing_to_carry(interaction, message):
            await self._tell(interaction, recipient, message, deadline)

    async def tell_person(self, interaction: discord.Interaction, person: discord.Member):
        """Apps -> "Tell through Fritz", on a person (plan 23, R32): /tell
        message with a form for the words. What anyone can see is in the way is
        said before they write a word. That they are blocked is not, nor that it
        might be: /tell's answer is the first they have of either."""
        METRICS.increment("discord_commands.tell.menu")
        fritz = getattr(self.bot, "user", None)
        # Before the rest: outside a server there are no members.
        if not interaction.is_guild_integration():
            said = _OUTSIDE_A_SERVER
        # Discord offers it on whoever has written there, and gives him one who
        # has left as a User: nothing in the library compares the two.
        elif not isinstance(person, discord.Member):
            said = NOT_A_MEMBER
        else:
            denial = relay_store.denied_at_sight(
                _identity(interaction), canonical_user_id("discord", person.id), recipient_is_bot=bool(person.bot),
                recipient_is_fritz=fritz is not None and person.id == fritz.id)
            said = denial and denial.message
        if said:
            await interaction.response.send_message(said, ephemeral=True)
        else:
            await interaction.response.send_modal(_tell_form(person))

    async def tell_form_sent(self, interaction: discord.Interaction, person_id: int, message: str) -> None:
        """That form came back. From here on it is a /tell message."""
        METRICS.increment("discord_commands.tell.form")
        try:
            await interaction.response.defer(ephemeral=True, thinking=True)
            if await self._nothing_to_carry(interaction, message):
                return
            # The id comes back from their client, which can put any in: a
            # member of this server is who Discord says is one, now.
            try:
                recipient = await interaction.guild.fetch_member(person_id)
            except discord.NotFound:
                await _answer(interaction, NOT_A_MEMBER)
                return
            except Exception as e:
                await _reply_error(interaction, "discord_commands.tell_form", e,
                                   note="I could not find out who that is. " + _NOTHING_SENT)
                return
            # Drawn after that wait, which would show in one refusal and not in
            # the other if it were counted in (_refuse).
            await self._tell(interaction, recipient, message, _refusal_deadline())
        except Exception as e:
            await _reply_error(interaction, "discord_commands.tell_form", e)

    async def _nothing_to_carry(self, interaction: discord.Interaction, message: str) -> bool:
        """Whether `message` can't be carried, whomever it is for. They are told."""
        if fritz_utils.secret_shaped(message):
            # Before anything is reserved or sent: a key is never carried.
            METRICS.increment("pasted_key_refused")
            await _answer(interaction, linked(fritz_utils.with_gw2_pointer(
                fritz_utils.PASTED_KEY_REPLY + " " + _NOTHING_SENT)))
            return True
        if interaction.guild_id is None or not interaction.is_guild_integration():
            await _answer(interaction, _OUTSIDE_A_SERVER)
            return True
        if not message.strip():
            # An embed with a blank description does not error; it simply
            # arrives empty. Discord's min_length does not stop whitespace.
            await _answer(interaction, "There is nothing there to carry. " + _NOTHING_SENT)
            return True
        return False

    async def _tell(self, interaction: discord.Interaction, recipient: discord.Member, message: str, deadline: float) -> None:
        sender_id = _identity(interaction)
        recipient_id = canonical_user_id("discord", recipient.id)
        fritz = getattr(self.bot, "user", None)
        try:
            outcome = await run_blocking(
                relay_store.reserve_send, sender_id, recipient_id, message,
                guild_id=interaction.guild_id,
                recipient_is_bot=bool(recipient.bot),
                recipient_is_fritz=fritz is not None and recipient.id == fritz.id,
            )
        except Exception as e:
            await _reply_error(interaction, "relay.reserve", e,
                               note="I could not arrange that. " + _NOTHING_SENT)
            return

        if not outcome.ok:
            METRICS.increment(f"relay.denied.{outcome.reason}")
            if outcome.relay_id is not None:
                # A block. It left a reservation open, exactly as a send
                # heading for a 403 does, and is settled — and logged — the
                # same way. "relay_denied reason=blocked_sender" was a durable
                # record of who blocked whom, outliving /relay forget-blocks.
                audit_log("relay_refused", **_refusal_audit(
                    sender_id, recipient_id, outcome.relay_id, interaction.guild_id, message))
                await self._refuse(interaction, outcome.relay_id, deadline)
                return
            audit_log("relay_denied", sender=sender_id, recipient=recipient_id,
                      guild_id=interaction.guild_id, reason=outcome.reason,
                      chars=len(message), body_digest=_audit_digest(message))
            await _answer(interaction, outcome.message)
            return

        await self._deliver_relay(interaction, outcome, recipient, message, deadline)

    async def _refuse(self, interaction: discord.Interaction, relay_id: str,
                      deadline: float) -> None:
        """Settle and answer a recipient-side refusal, on the shared schedule.

        Both kinds come through here — a block, and Discord's 403 — so that
        they match in what the sender reads (REFUSED), in the row left behind
        (refused, charged to the sender), in when the answer arrives, and in
        when the reservation stops counting toward the recipient's inbox.
        Review found each of those, in turn, telling them apart.
        """
        await _sleep_until(deadline)
        await _settle(relay_store.mark_refused, relay_id)
        METRICS.increment("relay.refused")
        await _answer(interaction, relay_store.REFUSED)

    async def _deliver_relay(self, interaction: discord.Interaction,
                             reservation: "relay_store.Reservation",
                             recipient: discord.Member, message: str,
                             deadline: float) -> None:
        guild = interaction.guild
        where = _plain(guild.name) if guild is not None and guild.name else ""
        where = where or "a server you share"
        shown_as = _relay_author_line(interaction.user)
        # The way out is named in the message itself: whoever this is from,
        # the recipient never asked for it, and should not have to go looking.
        embed = relay_format.relay_embed(
            message, shown_as=shown_as,
            icon_url=interaction.user.display_avatar.url,
            footer=(f"{relay_format.FOOTER_RELAYED} {where}. "
                    "The words are theirs; I merely carry them.\n"
                    "Not welcome? Apps \u2192 Block this sender, on this "
                    "message \u2014 or /relay block."))

        # One try covers both round trips: Member.send opens the DM channel
        # itself, and either request can be the one that fails. Forbidden and
        # NotFound are HTTPException subclasses, so they come first; RateLimited
        # is NOT one, so it must precede the HTTPException clause or it would
        # fall through to the generic handler.
        audit = dict(sender=reservation.sender_id, recipient=reservation.recipient_id,
                     relay_id=reservation.id, guild_id=interaction.guild_id,
                     chars=len(message), body_digest=_audit_digest(message))
        try:
            # [Reply] [Not now] [Block sender], bound to this relay's id. See
            # relay_router: they work across restarts because main_discord
            # registers their classes, and relay_view is built fresh per DM.
            sent = await recipient.send(embed=embed, view=relay_router.relay_view(reservation.id),
                                        allowed_mentions=discord.AllowedMentions.none())
        except discord.Forbidden as e:
            # The recipient's side refused: DMs closed, or Fritz blocked.
            # Terminal — never retried, because repeated 403s to a closed inbox
            # are what Discord's anti-spam reads as abuse, and enforcement
            # lands on the bot's token.
            # The Discord code goes to the ordinary log, never the audit line:
            # there, it would be the one field telling a 403 from a block.
            logger.info("relay %s refused by Discord: status=%s code=%s",
                        reservation.id, e.status, e.code)
            audit_log("relay_refused", **_refusal_audit(
                reservation.sender_id, reservation.recipient_id, reservation.id,
                interaction.guild_id, message))
            await self._refuse(interaction, reservation.id, deadline)
            return
        except discord.NotFound as e:
            await self._relay_failed(interaction, reservation, audit, e,
                                     "Discord could not find that account. " + _NOTHING_SENT)
            return
        except discord.RateLimited as e:
            await self._relay_failed(
                interaction, reservation, audit, e,
                f"Discord has asked me to wait {e.retry_after:.0f} seconds before "
                f"sending more. {_NOTHING_SENT} Do try again shortly.")
            return
        except discord.DiscordServerError as e:
            await self._relay_failed(
                interaction, reservation, audit, e,
                f"Discord is having difficulties of its own. {_NOTHING_SENT} "
                "Do try again shortly.")
            return
        except discord.HTTPException as e:
            if e.status == 400:
                # The content itself: Discord's harmful-link filter, or a body
                # it will not accept. The sender's doing, so the sender's
                # charge — see relay_store.STATUS_REJECTED.
                await self._relay_failed(
                    interaction, reservation, audit, e,
                    f"Discord declined the message as written. {_NOTHING_SENT}",
                    mark=relay_store.mark_rejected)
                return
            if e.status == 429:
                note = f"Discord is rate-limiting me. {_NOTHING_SENT} Try again in a minute."
            else:
                note = f"Discord would not take that message. {_NOTHING_SENT}"
            await self._relay_failed(interaction, reservation, audit, e, note)
            return
        except Exception as e:
            await self._relay_failed(interaction, reservation, audit, e,
                                     f"Something went wrong on my side. {_NOTHING_SENT}")
            return

        recorded = True
        try:
            await run_blocking(relay_store.mark_sent, reservation.id,
                               sent.id, sent.channel.id, shown_as)
        except Exception as e:
            # Delivered, and it cannot be un-delivered. Say so, rather than
            # reporting a failure that did not happen.
            recorded = False
            logger.error("relay %s delivered but not recorded: %s", reservation.id, e)
        METRICS.increment("relay.delivered")
        audit_log("relay_sent", **audit)

        receipt = await self._relay_receipt(interaction, recipient, message, where)
        confirm = f"Delivered to {recipient.mention}."
        if not receipt:
            confirm += (" I could not leave you a copy in your own DMs; if you "
                        "have them closed, you will have no record of what you sent.")
        if not recorded:
            confirm += " I failed to note it down, however, so I cannot vouch for what happens next."
        await _answer(interaction, confirm,
                      allowed_mentions=discord.AllowedMentions.none())

    async def _relay_failed(self, interaction: discord.Interaction,
                            reservation: "relay_store.Reservation", audit: dict,
                            exc: BaseException, note: str, *,
                            mark=None) -> None:
        """The send failed. Always answered, with a ref for the log.

        mark_failed (the default) is free to the sender: an outage, a 429,
        a bug of ours. mark_rejected is charged: Discord refused the content.
        """
        # Resolved here, not in the signature: a default argument binds at
        # definition time, so patching relay_store.mark_failed in a test had
        # no effect and the bookkeeping assertions passed vacuously.
        mark = mark or relay_store.mark_failed
        status = getattr(exc, "status", None)
        reason = type(exc).__name__ + (f" {status}" if status else "")
        await _settle(mark, reservation.id, reason)
        METRICS.increment("relay.failed")
        audit_log("relay_failed", error=reason, **audit)
        await _reply_error(interaction, "relay.send", exc, note=note)

    async def _relay_receipt(self, interaction: discord.Interaction,
                             recipient: discord.Member, message: str,
                             where: str) -> bool:
        """Leave the sender a copy of what went, in their own DMs.

        Only ever called after a delivery. Best-effort: the relay already
        stands. Mentions are suppressed on this leg too.
        """
        embed = relay_format.relay_embed(
            message, shown_as=f"To {_relay_author_line(recipient)}",
            icon_url=recipient.display_avatar.url,
            footer=(f"{relay_format.FOOTER_RECEIPT} {where}, as delivered. "
                    "Their answer, if they send one, arrives here as a new message."))
        try:
            await interaction.user.send(embed=embed,
                                        allowed_mentions=discord.AllowedMentions.none())
        except Exception as e:
            logger.info("relay receipt not delivered to sender: %s", type(e).__name__)
            return False
        return True

    # ── Relay opt-outs: /relay and "Block this sender" ────────────────────────
    # The recipient's side of /tell, and the ship blocker for it: without a
    # way to refuse, /tell lets anyone in a shared server DM anyone.
    #
    # Deliberately NOT guild_only. The recipient is standing in a DM with the
    # bot when they want to block someone, and making them walk back into the
    # server that caused the problem is exactly the wrong shape. Blocks work
    # whether or not RELAY_ENABLED is on, so people can refuse in advance.
    #
    # No command here takes a user-picker option. In a DM with the bot,
    # Discord's picker can only reach the DM's own participants — you and
    # Fritz — so `who` is text with autocomplete over the relays you have
    # actually received, and the context menu on a relayed message needs no
    # naming at all.
    #
    # Every command defers first. The store calls go through the shared pool,
    # which long model turns can fill for minutes, and an answer later than
    # three seconds is "This interaction failed" with nothing done.
    relay = app_commands.Group(
        name="relay",
        description="Choose who may send you messages through me",
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True),
        allowed_installs=app_commands.AppInstallationType(guild=True),
    )

    async def _block(self, interaction: discord.Interaction, me: str,
                     target: str, label: str) -> None:
        """Place one block and say so. Shared by /relay block and the menu,
        and — through relay_router.place_block — with the relayed DM's own
        Block button, so all three answer in the same words."""
        await _answer(interaction, await relay_router.place_block(me, target, label),
                      allowed_mentions=discord.AllowedMentions.none())

    @relay.command(name="block", description="Refuse messages relayed to you by one particular person")
    @app_commands.describe(who="Someone who has sent you a message through me, or their user ID")
    async def relay_block(self, interaction: discord.Interaction, who: app_commands.Range[str, 1, 100]):
        METRICS.increment("discord_commands.relay.block")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        target = await run_blocking(_block_target, who, me)
        if target is None:
            await _answer(interaction, linked(
                          "I could not tell who that is. Choose someone from the list, or "
                          "paste their user ID. To refuse everyone, use /relay block-everyone."))
            return
        await self._block(interaction, me, *target)

    @relay_block.autocomplete("who")
    async def _relay_block_who(self, interaction: discord.Interaction,
                               current: str) -> list[app_commands.Choice[str]]:
        # Read on the event loop, not the pool, and deliberately: autocomplete
        # cannot defer and has three seconds, and the pool can be full of
        # model turns for minutes. It is one indexed read of a small table.
        # canonical_user_id, not _identity: this fires on every keystroke, and
        # _identity writes to the alias table.
        me = canonical_user_id("discord", interaction.user.id)
        needle = (current or "").casefold()
        out = []
        # Filtered BEFORE the 25-choice cut, so an older sender can still be
        # found by typing — a brigade of recent ones must not bury them.
        for relay in relay_store.recent_senders(me, limit=500):
            name = _choice_name(relay["shown_as"] or "someone who relayed to you")
            if needle in name.casefold():
                out.append(app_commands.Choice(name=name, value=relay["relay_id"]))
                if len(out) == 25:
                    break
        return out

    @relay.command(name="block-everyone", description="Refuse every message anyone tries to relay to you")
    async def relay_block_everyone(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.relay.block_everyone")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        await run_blocking(relay_store.block, me, relay_store.BLOCK_EVERYONE)
        audit_log("relay_block", user_id=me, kind="everyone")
        await _answer(interaction, linked("Done. I shall carry nothing to you from anyone. "
                                          "Nobody will be told. /relay unblock lifts it."))

    @relay.command(name="unblock", description="Let someone send you messages through me again")
    @app_commands.describe(who="One of the people you have blocked, or Everyone")
    async def relay_unblock(self, interaction: discord.Interaction, who: app_commands.Range[str, 1, 100]):
        METRICS.increment("discord_commands.relay.unblock")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        text = (who or "").strip()

        if text == relay_store.BLOCK_EVERYONE:
            removed = await _unblock(me, relay_store.BLOCK_EVERYONE)
            await _answer(interaction, _EVERYONE_LIFTED if removed else "You were not blocking everyone.")
            return

        if _ENTRY_TOKEN_RE.fullmatch(text):
            entries = await run_blocking(relay_store.list_block_entries, me)
            match = next((e for e in entries if _block_token(me, e["blocked_id"]) == text), None)
            if match is None:
                target = None
            else:
                target, label = match["blocked_id"], match["label"]
        else:
            target = _typed_discord_id(text)
            if target is not None:
                label = _mention_label(target)
        if target is None:
            await _answer(interaction, linked(
                          "I could not tell who that is. Choose from the list of people you "
                          "have blocked; /relay status shows it."))
            return
        removed = await _unblock(me, target)
        await _answer(interaction,
                      (f"{_say(label, target)} may send you messages through me again."
                       if removed else f"You had no block on {_say(label, target)}."),
                      allowed_mentions=discord.AllowedMentions.none())

    @relay_unblock.autocomplete("who")
    async def _relay_unblock_who(self, interaction: discord.Interaction,
                                 current: str) -> list[app_commands.Choice[str]]:
        me = canonical_user_id("discord", interaction.user.id)    # see _relay_block_who
        needle = (current or "").casefold()
        out = []
        for entry in relay_store.list_block_entries(me):
            if entry["blocked_id"] == relay_store.BLOCK_EVERYONE:
                name, value = "Everyone (your block on all relayed messages)", relay_store.BLOCK_EVERYONE
            else:
                name, value = (_choice_name(entry["label"], entry["blocked_id"]),
                               _block_token(me, entry["blocked_id"]))
            if needle in name.casefold():
                out.append(app_commands.Choice(name=name, value=value))
                if len(out) == 25:
                    break
        return out

    @relay.command(name="status", description="See whom you are refusing messages from")
    async def relay_status(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.relay.status")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        entries = await run_blocking(relay_store.list_block_entries, me)

        lines = []
        if not fritz_utils.RELAY_ENABLED:
            lines.append("The relay is switched off here at present, so nobody can send "
                         "you anything through me. Your blocks are kept for when it is "
                         "switched on.")
        if not entries:
            lines.append("You are not blocking anyone. Anyone who shares a server with "
                         "you and me can send you a message through me.")
            await _answer(interaction, "\n".join([*lines, linked(_RELAY_HELP)]))
            return
        rows = []
        for e in sorted(entries, key=lambda e: e["blocked_id"] != relay_store.BLOCK_EVERYONE):
            who = _say(e["label"], e["blocked_id"])
            rows.append((e["blocked_id"], who, f"{who} may send you messages through me again.")
                        if e["blocked_id"] != relay_store.BLOCK_EVERYONE else
                        (e["blocked_id"], "**Everyone**, whether by name or not", _EVERYONE_LIFTED))
        lines.append("You are refusing messages from:")
        foot = filter(None, [_the_rest([who for _, who, _ in rows[_ROWS:]], "/relay unblock"), linked(_RELAY_HELP)])
        await _answer(interaction, None, allowed_mentions=discord.AllowedMentions.none(), view=_Rows(
            interaction, "discord_commands.relay.unblock", "\n".join(lines), rows[:_ROWS], "\n".join(foot),
            "Unblock", "Unblocked", partial(_unblock, me)))

    @relay.command(name="forget-blocks", description="Remove every block you have placed")
    async def relay_forget_blocks(self, interaction: discord.Interaction):
        # DECISIONS #22: /forget all keeps your blocks, because a privacy
        # command must not silently re-arm a harasser. This is the explicit,
        # separately invoked way to drop them.
        METRICS.increment("discord_commands.relay.forget_blocks")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        count = len(await run_blocking(relay_store.list_blocks, me))
        if not count:
            await _answer(interaction, "You have no blocks to remove.")
            return
        await _answer(interaction,
                      (f"This removes all {count} of your block{'s' if count != 1 else ''}, "
                       "including on anyone who was bothering you. They will be able to "
                       "send you messages through me again. Are you sure?"),
                      view=_ForgetBlocksView(me, interaction))

    async def block_sender_from_message(self, interaction: discord.Interaction,
                                        message: discord.Message):
        """Apps -> "Block this sender", on a relayed DM.

        Anchored on the message, not on "whoever last relayed to you": a
        recipient holding relays from two people must never block the wrong
        one. Only the recipient of that relay can act on it, and the sender
        is named exactly as that message named them.
        """
        METRICS.increment("discord_commands.relay.block_from_message")
        await interaction.response.defer(ephemeral=True, thinking=True)
        me = _identity(interaction)
        row = await run_blocking(relay_store.get_by_dm_message, message.id)
        # The row holds the recipient already resolved; resolving it again is a
        # second hop through IDENTITY_LINKS, which locked a linked recipient
        # out of their own relay under a chained config.
        if row is None and relay_format.relay_kind(message, self.bot.user) == "relay":
            # One of ours whose row has gone: past retention, or forgotten by
            # this recipient. "Not a message I carried" would be untrue.
            await _answer(interaction, linked(_BLOCK_GONE))
            return
        if row is None or not relay_router.delivered_to(row, me):
            await _answer(interaction, linked(
                          "That is not a message I carried to you, so there is no one to "
                          "block from it. /relay block works from anywhere."))
            return
        await self._block(interaction, me, _relay_sender(row),
                          row["shown_as"] or "the sender of that message")


class PlexCommands(commands.Cog):
    """/watch and /plex: the films in his owner's Plex library (plan 29, C2;
    discord_plex). main_discord adds it only while PLEX_ENABLED is on.

    Discord can't show a command to one person alone, so everybody sees both.
    /watch tells whoever isn't invited whom to ask, and /plex is his owner's.
    """

    def __init__(self, bot: commands.Bot):
        self.bot = bot

    async def cog_app_command_error(self, interaction: discord.Interaction,
                                    error: app_commands.AppCommandError) -> None:
        await handle_app_command_error(interaction, error)

    @app_commands.command(name="watch", description="Put up the card of a film in the Plex library here, or a YouTube link to watch together")
    @app_commands.allowed_contexts(guilds=True, dms=True)
    @app_commands.describe(title="What it is called, or a YouTube link. Titles are offered as you type, if you are invited")
    async def watch_slash(self, interaction: discord.Interaction, title: app_commands.Range[str, 1, 300]):
        METRICS.increment("discord_commands.watch")
        if fritz_utils.secret_shaped(title):
            await _refuse_key(interaction)
            return
        await discord_plex.watch(interaction, title)

    @watch_slash.autocomplete("title")
    async def _titles(self, interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        return await discord_plex.offered(canonical_user_id("discord", interaction.user.id), interaction.guild_id, current)

    plex = app_commands.Group(
        name="plex", description="For my owner: who may ask me for films in this server, and for which", guild_only=True,
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=False))

    @plex.command(name="here", description="Let people here ask me for films: those you name, or everybody")
    @app_commands.describe(who="Who may ask. Those you name, if you leave it out")
    @app_commands.choices(who=[app_commands.Choice(name="Those I name", value="named"),
                               app_commands.Choice(name="Everyone here", value="everyone")])
    async def plex_here(self, interaction: discord.Interaction, who: str = "named"):
        METRICS.increment("discord_commands.plex.here")
        if await discord_plex.owners(interaction):
            await asyncio.to_thread(plex_guests.switch_on, interaction.guild_id, who == "everyone")
            await discord_plex.stands(interaction)

    @plex.command(name="stop", description="No more films in this server, but for you. Those you named stay on the list")
    async def plex_stop(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.plex.stop")
        if await discord_plex.owners(interaction):
            await asyncio.to_thread(plex_guests.switch_off, interaction.guild_id)
            await discord_plex.stands(interaction)

    @plex.command(name="allow", description="Name somebody who may ask me for films in this server")
    @app_commands.describe(member="Who it is")
    async def plex_allow(self, interaction: discord.Interaction, member: discord.Member):
        METRICS.increment("discord_commands.plex.allow")
        if await discord_plex.owners(interaction):
            await discord_plex.allow(interaction, member)

    @plex.command(name="remove", description="Take somebody off the list for this server")
    @app_commands.describe(member="Who it is")
    async def plex_remove(self, interaction: discord.Interaction, member: discord.User):
        METRICS.increment("discord_commands.plex.remove")
        if await discord_plex.owners(interaction):
            await discord_plex.remove(interaction, member)

    @plex.command(name="who", description="Who may ask for films in this server, and out of which libraries")
    async def plex_who(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.plex.who")
        if await discord_plex.owners(interaction):
            await discord_plex.stands(interaction)

    @plex.command(name="libraries", description="Tick which of your Plex libraries I may show, in every server")
    async def plex_libraries(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.plex.libraries")
        if await discord_plex.owners(interaction):
            await discord_plex.libraries(interaction)


class GW2Commands(commands.Cog):
    """/gw2: Guild Wars 2, for those who register their own API key (plans/
    15-guild-wars-2.md). main_discord adds it only while GW2_ENABLED is on.

    Discord cannot hide a command from one user, so everybody sees /gw2; its
    description is how somebody finds out how to opt in. register, status and
    forget work for anyone; the data commands (G7) only for somebody with a
    usable key. Every answer is ephemeral, but a data command's when its
    caller chooses `share` or then presses *Show everyone*, and none says the
    key: only its last four characters.
    """

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        # Autocomplete's asks for character names, by resolved id, held till
        # they finish: a keystroke while one is under way waits on it.
        self._learning: dict[str, asyncio.Task] = {}
        # The data commands: one at a time a person (by resolved id), and
        # _GW2_DATA_AT_ONCE in all, so nobody's can fill the pool.
        self._gw2_running: set[str] = set()
        self._gw2_slots = asyncio.Semaphore(_GW2_DATA_AT_ONCE)

    async def cog_app_command_error(self, interaction: discord.Interaction,
                                    error: app_commands.AppCommandError) -> None:
        await handle_app_command_error(interaction, error)

    gw2 = app_commands.Group(
        name="gw2",
        description="Guild Wars 2 \u2014 opt in with /gw2 register",
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True),
        allowed_installs=app_commands.AppInstallationType(guild=True),
    )

    @app_commands.command(name="whereintyria", description="A game: a piece of the painted map of Tyria, and four zones it may be in")
    @app_commands.allowed_contexts(guilds=True, dms=False)
    @app_commands.describe(minutes="How long there is to guess. Three, if you leave it out")
    async def whereintyria_slash(self, interaction: discord.Interaction,
                                 minutes: app_commands.Range[int, 1, discord_parlour.WHERE.MOST_MINUTES] = discord_parlour.WHERE.MINUTES):
        """For anybody: it needs no key, and asks nothing of anybody's account."""
        METRICS.increment("discord_commands.whereintyria")
        await discord_parlour.WHERE.begin(interaction, minutes)

    @gw2.command(name="register", description="Give me your Guild Wars 2 API key, in a form only you see")
    async def gw2_register(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.gw2.register")
        # The form must be the first response: Discord refuses one after a defer.
        await interaction.response.send_modal(_GW2KeyForm())

    @gw2.command(name="status", description="See the Guild Wars 2 key I hold for you")
    async def gw2_status(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.gw2.status")
        await interaction.response.defer(ephemeral=True, thinking=True)
        # As presented to the store, which resolves it once and also finds a
        # key kept under the id as typed; resolved once here to tell whether
        # the row is the one a turn would use.
        typed = _identity(interaction)
        resolved = fritz_utils.resolve_identity(typed)
        try:
            # A key ArenaNet refused for a day is put to it once more first.
            taken_back = await run_blocking(gw2_store.ask_again, resolved)
            row = await run_blocking(gw2_store.status_of, typed)
        except Exception as e:
            logger.warning("/gw2 status could not read the store: %s", type(e).__name__)
            await _gw2_say(interaction, _GW2_FAILED)
            return
        said = gw2_store.describe_row(row, user_id=resolved, again=linked(_GW2_REGISTER),
                                      shown=discord.utils.escape_markdown)
        await _gw2_say(interaction, f"{gw2_store.TAKEN_BACK}\n{said}" if taken_back else said)

    @gw2.command(name="forget", description="Delete the Guild Wars 2 key, and any goal, I hold for you")
    async def gw2_forget(self, interaction: discord.Interaction):
        METRICS.increment("discord_commands.gw2.forget")
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            # As presented, unresolved: the store resolves it once, and also
            # matches the id as typed, as /forget all does.
            typed = _identity(interaction)
            done = await run_blocking(gw2_store.forget, typed)
        except Exception as e:
            logger.warning("/gw2 forget could not reach the store: %s", type(e).__name__)
            await _gw2_say(interaction, _GW2_FAILED)
            return
        gw2_tools.forget_characters(fritz_utils.resolve_identity(typed))
        gw2_tools.forget_asked(fritz_utils.resolve_identity(typed))
        await _gw2_say(interaction, linked(gw2_store.describe_forget(done)))

    # ── The data commands (G7): what the GW2 tools tell the model ───────────

    async def _data(self, interaction: discord.Interaction, share: bool, called: str, run, *typed: str,
                    about: str | None = None, weight: str | None = None, goal: bool = False,
                    look=None) -> None:
        """One data command: what was `typed` refused if it holds a key (the
        answer can say it back, and shared, to the channel); the key checked
        (_gw2_gate); then deferred, to the person alone unless `share`, and
        `run(user_id)` on the pool, the summary a GW2 tool gives the model
        (gw2_tools), sent as it is. A refusal ArenaNet gives is said in its
        fixed words. What they ran is kept for their next chat turn
        (gw2_tools.note_asked), with the legendary or item it was `about`
        and a set's `weight`, or their saved `goal`: the answer never
        enters the conversation.

        An answer for the person alone has *Show everyone* beneath it in a
        server, where there is something to show: all of it, or the second
        of the two `run` returns. Where there isn't, `look` puts their
        characters there, to look at one: the press for that is answered
        before it comes here, so nothing is deferred for it. A third that it
        returns is the card to show it on (_gw2_ledger)."""
        METRICS.increment(f"discord_commands.gw2.{called}")
        if any(fritz_utils.secret_shaped(text) for text in typed if text):
            await _gw2_say(interaction, linked(fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY)))
            return
        row, refusal = _gw2_gate(interaction)
        if row is None:
            await _gw2_say(interaction, refusal)
            return
        if row.user_id in self._gw2_running:
            await _gw2_say(interaction, _GW2_ONE_AT_A_TIME)
            return
        self._gw2_running.add(row.user_id)
        gw2_tools.note_asked(row.user_id, f"/gw2 {called.replace('_', ' ')}", about, weight, goal=goal)
        try:
            if not interaction.response.is_done():
                await interaction.response.defer(ephemeral=not share, thinking=True)
            to_show, card = "", None
            async with self._gw2_slots:      # waits on the event loop, not on a pool thread
                try:
                    said = await run_blocking(run, row.user_id)
                    said, to_show, *card = said if isinstance(said, tuple) else (said, said)
                    card = card[0] if card else None
                    if gw2_tools.no_answer(said):
                        to_show, look = "", None
                except gw2_tools.PrivateAnswer as e:
                    # The defer made the first answer the channel's, whatever
                    # that asks for: unless one was sent, this would be it.
                    if share and not await _gw2_send(interaction, _GW2_ANSWERED_ALONE, True):
                        said = _GW2_FAILED
                    else:
                        said, share = str(e), False
                except gw2_client.GW2Error as e:
                    said, look = str(e), None
                except httpx.HTTPError:
                    said, look = _GW2_SLOW, None
                except Exception as e:
                    logger.warning("/gw2 %s failed: %s", called, type(e).__name__)
                    said, look = _GW2_FAILED, None
            under = None
            if card is not None:
                try:
                    await _GW2Card(card, interaction, f"/gw2 {called}", said, share=share,
                                   long=called == "legendary").put_up(interaction)
                except Exception as e:
                    logger.warning("could not deliver a /gw2 card: %s", type(e).__name__)
                return
            if to_show and not share and interaction.guild_id is not None:
                under = _GW2Show(interaction.user.id, f"/gw2 {called}", to_show)
            elif look is not None and not to_show and not share:
                names = await self._character_names(row.user_id, row.rev, _GW2_MENU_WAIT_S)
                under = _GW2Pick(interaction.user.id, names, look) if names else None
            await _gw2_send(interaction, said, share, under)
        finally:
            self._gw2_running.discard(row.user_id)

    async def _character_names(self, user_id: str, rev: int, wait: float) -> tuple[str, ...]:
        """The names kept of their characters, for their key at `rev`. With
        none kept, they are asked for on the pool and waited for up to `wait`
        seconds. None came: ()."""
        names = gw2_tools.known_characters(user_id, rev)
        if names is None:
            task = self._learning.get(user_id)
            if task is None:
                task = asyncio.get_running_loop().create_task(_gw2_learn_characters(user_id))
                self._learning[user_id] = task
                task.add_done_callback(lambda done: self._learning.pop(user_id, None))
            try:
                # Shielded: whoever stops waiting leaves the ask be.
                await asyncio.wait_for(asyncio.shield(task), wait)
            except asyncio.TimeoutError:
                return ()
            names = gw2_tools.known_characters(user_id, rev) or ()    # None: the ask failed
        return names

    @gw2.command(name="account", description="Your Guild Wars 2 account: expansions, hours played, fractals, WvW, daily AP")
    @app_commands.describe(share=_GW2_SHARE)
    async def gw2_account(self, interaction: discord.Interaction, share: bool = False):
        await self._data(interaction, share, "account",
                         lambda user: gw2_tools.account(user, None, "summary", called="/gw2 account"))

    @gw2.command(name="characters", description="Your Guild Wars 2 characters, their crafting and hero points")
    @app_commands.describe(character="One character, with its Super Adventure Box progress; leave it out for all",
                           share=_GW2_SHARE)
    async def gw2_characters(self, interaction: discord.Interaction,
                             character: Optional[app_commands.Range[str, 1, 40]] = None, share: bool = False):
        def run(user):
            to_show: list[str] = []
            return gw2_tools.account(user, None, "characters", character or "", called="/gw2 characters",
                                     shared=share, to_show=to_show), "".join(to_show)
        await self._data(interaction, share, "characters", run, *([character] if character else []))

    @gw2_characters.autocomplete("character")
    async def _gw2_characters_character(self, interaction: discord.Interaction,
                                        current: str) -> list[app_commands.Choice[str]]:
        return await self._gw2_equip_character(interaction, current)

    @gw2.command(name="equip", description="What a Guild Wars 2 character wears, or every one's equipment templates")
    @app_commands.describe(character="The character's name; leave it out for every character's templates",
                           share=_GW2_SHARE)
    async def gw2_equip(self, interaction: discord.Interaction,
                        character: Optional[app_commands.Range[str, 1, 40]] = None, share: bool = False):
        await self._equip(interaction, character or "", share=share)

    async def _equip(self, interaction: discord.Interaction, character: str, *, share: bool = False):
        """/gw2 equip, and one picked from the menu under its answer."""
        def run(user):
            to_show: list[str] = []
            return gw2_tools.account(user, None, "equipment", character, called="/gw2 equip", shared=share,
                                     to_show=to_show), "".join(to_show)
        await self._data(interaction, share, "equip", run, *([character] if character else []), look=self._equip)

    @gw2_equip.autocomplete("character")
    async def _gw2_equip_character(self, interaction: discord.Interaction,
                                   current: str) -> list[app_commands.Choice[str]]:
        # Kept names, read on the event loop as relay's are: autocomplete
        # cannot defer and has three seconds, and the pool can be full of
        # model turns for minutes. With none kept, they are waited for up to
        # _GW2_NAMES_WAIT_S: Discord asks once as the option is reached, and
        # a list empty then stayed empty until the person typed (the owner's
        # check). Slower, a later keystroke has them. canonical_user_id, not
        # _identity, which writes to the alias table.
        user_id = fritz_utils.resolve_identity(canonical_user_id("discord", interaction.user.id))
        try:
            row = gw2_store.status(user_id)
            ready = gw2_store.usable(row)
        except Exception as e:
            logger.info("could not look for a GW2 key to offer characters: %s", type(e).__name__)
            return []
        if not ready:
            gw2_tools.known_characters(user_id, None)       # drops what was kept
            return []
        names = await self._character_names(user_id, row.rev, _GW2_NAMES_WAIT_S)
        needle = (current or "").casefold()
        return [app_commands.Choice(name=name, value=name) for name in names if needle in name.casefold()][:25]

    @gw2.command(name="masteries", description="Your Guild Wars 2 mastery points, and the tracks under way")
    @app_commands.describe(share=_GW2_SHARE)
    async def gw2_masteries(self, interaction: discord.Interaction, share: bool = False):
        await self._data(interaction, share, "masteries",
                         lambda user: gw2_tools.account(user, None, "progress", called="/gw2 masteries"))

    @gw2.command(name="vault", description="Your Wizard's Vault, and the daily fractals, End of Dragons dailies and bounties")
    @app_commands.describe(share=_GW2_SHARE)
    async def gw2_vault(self, interaction: discord.Interaction, share: bool = False):
        await self._data(interaction, share, "vault",
                         _gw2_ledger(lambda user, ledger: gw2_tools.account(user, None, "vault", called="/gw2 vault",
                                                                            ledger=ledger)))

    @gw2.command(name="today",
                 description="What you have done today and this week: world bosses, chests, crafts, raids, the shop")
    @app_commands.describe(share=_GW2_SHARE)
    async def gw2_today(self, interaction: discord.Interaction, share: bool = False):
        await self._data(interaction, share, "today",
                         _gw2_ledger(lambda user, ledger: gw2_tools.account(user, None, "today", called="/gw2 today",
                                                                            ledger=ledger)))

    @gw2.command(name="unlocks", description="How much of a Guild Wars 2 collection you have unlocked")
    @app_commands.describe(kind="The collection; leave it out for every one", share=_GW2_SHARE)
    @app_commands.choices(kind=[app_commands.Choice(name=called, value=kind)
                                for kind, (_, _, _, called) in gw2_tools.UNLOCKS.items()])
    async def gw2_unlocks(self, interaction: discord.Interaction, kind: Optional[app_commands.Choice[str]] = None,
                          share: bool = False):
        chosen = kind.value if kind is not None else None
        await self._data(interaction, share, "unlocks",
                         lambda user: gw2_tools.account(user, None, "unlocks", kind=chosen, called="/gw2 unlocks"))

    @gw2.command(name="wallet", description="What is in your Guild Wars 2 wallet")
    @app_commands.describe(currency="A currency, or several, such as \"karma, laurels\"; leave it out for the main ones",
                           share=_GW2_SHARE)
    async def gw2_wallet(self, interaction: discord.Interaction,
                         currency: Optional[app_commands.Range[str, 1, 200]] = None, share: bool = False):
        await self._data(interaction, share, "wallet",
                         _gw2_ledger(lambda user, ledger: gw2_tools.wallet(user, None, currency or "", called="/gw2 wallet",
                                                                           ledger=ledger)), currency)

    @gw2.command(name="tradingpost", description="Your trading post: open orders, what you bought or sold, deliveries")
    @app_commands.describe(what="What to show", days="For bought or sold: only the last this many days (90 at most)",
                           share="Your trading post is shown only to you, even with this")
    @app_commands.choices(what=[app_commands.Choice(name=called, value=part) for part, called in (
        ("buying", "Buy orders"), ("selling", "Sell listings"), ("bought", "Bought, last 90 days"),
        ("sold", "Sold, last 90 days"), ("delivery", "Delivery box"))])
    async def gw2_tradingpost(self, interaction: discord.Interaction, what: app_commands.Choice[str],
                              days: Optional[app_commands.Range[int, 1, 90]] = None, share: bool = False):
        def run(user: str) -> tuple[str, str]:
            said = gw2_tools.trading_post(user, None, what.value, days, called="/gw2 tradingpost")
            return f"{gw2_tools.SHOWN_ALONE}\n{said}" if share else said, ""
        # Spending is private (plans/21, A5): never deferred to the channel,
        # and the answer says so when share was ticked.
        await self._data(interaction, False, "tradingpost", run)

    @gw2.command(name="find", description="Where your Guild Wars 2 items are, and how many")
    @app_commands.describe(item="The item's name, such as \"Mystic Coin\"", share=_GW2_SHARE)
    async def gw2_find(self, interaction: discord.Interaction, item: app_commands.Range[str, 1, 100],
                       share: bool = False):
        await self._data(interaction, share, "find",
                         lambda user: gw2_tools.find_item(user, None, item, called="/gw2 find"), item, about=item)

    @gw2.command(name="price", description="An item's Guild Wars 2 Trading Post prices")
    @app_commands.describe(item="The item's name, such as \"Mystic Coin\"", share=_GW2_SHARE)
    async def gw2_price(self, interaction: discord.Interaction, item: app_commands.Range[str, 1, 100],
                        share: bool = False):
        await self._data(interaction, share, "price",
                         lambda user: gw2_tools.prices(user, None, item, called="/gw2 price"), item, about=item)

    @gw2.command(name="exchange", description="What gold or gems exchange for now")
    @app_commands.describe(gold="Gold to change into gems", gems="Gems to change into gold", share=_GW2_SHARE)
    async def gw2_exchange(self, interaction: discord.Interaction,
                           gold: Optional[app_commands.Range[int, 1, gw2_tools.EXCHANGE_MAX]] = None,
                           gems: Optional[app_commands.Range[int, 1, gw2_tools.EXCHANGE_MAX]] = None,
                           share: bool = False):
        def run(user):
            if not gold and not gems:
                return "Give an amount of gold, or of gems, to exchange.", ""
            return gw2_tools.prices(user, None, "", gold or 0, gems or 0, called="/gw2 exchange")
        await self._data(interaction, share, "exchange", run)

    @gw2.command(name="legendary",
                 description="How far you are from a Guild Wars 2 legendary, or your goal, and what is still short")
    @app_commands.describe(item="The legendary's name, such as \"Twilight\", or an armor set's; none for your goal",
                           weight="An armor set's weight", share=_GW2_SHARE)
    @app_commands.choices(weight=_GW2_WEIGHTS)
    async def gw2_legendary(self, interaction: discord.Interaction,
                            item: Optional[app_commands.Range[str, 1, 100]] = None,
                            weight: Optional[app_commands.Choice[str]] = None, share: bool = False):
        chosen = weight.value if weight is not None else None
        await self._data(interaction, share, "legendary",
                         _gw2_ledger(lambda user, ledger: gw2_tools.legendary(user, None, item, chosen,
                                                                              called="/gw2 legendary", ledger=ledger)),
                         item, about=item, weight=chosen, goal=not item)

    @gw2.command(name="achievements",
                 description="Your Guild Wars 2 achievements: one, a category, the nearest to done, or your points")
    @app_commands.describe(name="An achievement's name; leave everything out for your points",
                           category="A category or group, such as \"Heart of Thorns\"",
                           nearest="The achievements nearest to done", share=_GW2_SHARE)
    async def gw2_achievements(self, interaction: discord.Interaction,
                               name: Optional[app_commands.Range[str, 1, 100]] = None,
                               category: Optional[app_commands.Range[str, 1, 100]] = None,
                               nearest: bool = False, share: bool = False):
        await self._data(interaction, share, "achievements",
                         lambda user: gw2_tools.achievements(user, None, name or "", category or "", nearest,
                                                             called="/gw2 achievements"),
                         name, category, about=name or category)

    @gw2_legendary.autocomplete("item")
    async def _gw2_legendary_item(self, interaction: discord.Interaction,
                                  current: str) -> list[app_commands.Choice[str]]:
        return _gw2_legendary_choices(current)

    # ── The saved goal (plans/16, L5) ────────────────────────────────────

    goal = app_commands.Group(name="goal", parent=gw2,
                              description="The legendary I keep in mind for you, for /gw2 legendary with no name")

    @goal.command(name="set", description="Keep a Guild Wars 2 legendary, or armor set, in mind as your goal")
    @app_commands.describe(item="The legendary's name, such as \"Twilight\", or an armor set's",
                           weight="An armor set's weight")
    @app_commands.choices(weight=_GW2_WEIGHTS)
    async def gw2_goal_set(self, interaction: discord.Interaction, item: app_commands.Range[str, 1, 100],
                           weight: Optional[app_commands.Choice[str]] = None):
        chosen = weight.value if weight is not None else None
        await self._data(interaction, False, "goal_set",
                         lambda user: (gw2_tools.goal(user, None, item, chosen, called="/gw2 goal set"), ""), item,
                         about=item, weight=chosen)

    @gw2_goal_set.autocomplete("item")
    async def _gw2_goal_item(self, interaction: discord.Interaction,
                             current: str) -> list[app_commands.Choice[str]]:
        return _gw2_legendary_choices(current)

    @goal.command(name="clear", description="Delete the Guild Wars 2 goal I keep for you")
    async def gw2_goal_clear(self, interaction: discord.Interaction):
        # For anyone, a key or none, as /gw2 forget is.
        METRICS.increment("discord_commands.gw2.goal_clear")
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            # As presented: the store resolves it, and matches it as typed.
            dropped = await run_blocking(gw2_store.clear_goal, _identity(interaction))
        except Exception as e:
            logger.warning("/gw2 goal clear could not reach the store: %s", type(e).__name__)
            await _gw2_say(interaction, _GW2_FAILED)
            return
        # A goal set just before is not to be set again from its note.
        gw2_tools.forget_asked(fritz_utils.resolve_identity(_identity(interaction)))
        await _gw2_say(interaction, gw2_tools.GOAL_CLEARED if dropped else gw2_tools.NO_GOAL_SAVED)
