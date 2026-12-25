"""main_telegram.py — Telegram adapter for MisterFritz."""

import os

# Before anything loads numpy, whose OpenBLAS sets aside some 30 MB for each
# of the PC's threads as it loads, 780 MB on one with 24, and he does no sums
# large enough to share out. What reads his documents starts with it too.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import asyncio
import logging
import sys
import tempfile

from telegram import Update
from telegram.ext import Application, MessageHandler, filters

try:
    from telegram import LinkPreviewOptions
except ImportError:  # python-telegram-bot before 20.8
    LinkPreviewOptions = None

import brain_lock
from bot_adapters import split_into_chunks
import google_mcp
import gw2_achievements
import gw2_items
from fritz_utils import (
    CHROMA_DB_PATH,
    TELEGRAM_BOT_TOKEN,
    MessageSource,
    canonical_user_id,
    validate_config,
)
import identity_store
from mister_fritz import ask_stuff
from observability import init_logging, start_metrics_server
from prewarm import let_go_at_the_end
from stt import transcribe
import traces
import uploads

init_logging()
logger = logging.getLogger(__name__)

# The most sent in one message. Telegram takes 4,096, but counts an emoji as
# two.
TELEGRAM_MAX = 4000


def _identity(update: Update) -> tuple[str, str]:
    """(canonical id, display name) for the sender.

    Telegram already keyed off the numeric id — but bare, so a Telegram user
    whose id happened to equal a Discord snowflake would have shared that
    person's memories. The namespace is what makes cross-platform collision
    impossible.
    """
    user = update.effective_user
    user_id = canonical_user_id("telegram", user.id)
    name = user.full_name or user.username or str(user.id)
    identity_store.record(user_id, name, "telegram")
    return user_id, name


def _reply_options(user_id: str) -> dict:
    """No link preview on the owner's turns while Google is on, loaded yet
    or not (google_mcp.quiet_links): a preview is Telegram fetching a URL the
    reply holds."""
    if not google_mcp.quiet_links(user_id):
        return {}
    if LinkPreviewOptions is not None:
        return {"link_preview_options": LinkPreviewOptions(is_disabled=True)}
    return {"disable_web_page_preview": True}


def _private(update: Update) -> bool:
    """Whether only the person asking reads the reply: a private chat, not a
    group (gw2_tools.gate)."""
    chat = getattr(update, "effective_chat", None)
    return getattr(chat, "type", None) == "private"


def _chat_key(update: Update) -> str | None:
    chat = getattr(update, "effective_chat", None)
    return str(chat.id) if chat is not None and chat.id is not None else None


async def _reply(update: Update, reply: str, user_id: str) -> None:
    """All of `reply`, in as many messages as it takes: a legendary's plan,
    or every character's gear, is longer than Telegram's one."""
    for piece in split_into_chunks(reply, TELEGRAM_MAX):
        await update.message.reply_text(piece, **_reply_options(user_id))


async def handle_text(update: Update, context) -> None:
    user_id, display = _identity(update)
    channel_key = _chat_key(update)
    text = update.message.text or ""
    await update.message.reply_text("✍️ *Mister Fritz is thinking...*", parse_mode="Markdown")

    loop = asyncio.get_running_loop()
    response_data = await loop.run_in_executor(
        None,
        lambda: ask_stuff(
            text, MessageSource.TELEGRAM_TEXT, user_id,
            display_name=display, channel_key=channel_key,
            surface="telegram", private=_private(update),
        ),
    )
    reply = response_data.get("text") or "I appear to have misplaced my thoughts."
    await _reply(update, reply, user_id)


async def handle_voice(update: Update, context) -> None:
    user_id, display = _identity(update)
    channel_key = _chat_key(update)
    voice = update.message.voice
    tg_file = await context.bot.get_file(voice.file_id)

    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        ogg_path = tmp.name
    try:
        await tg_file.download_to_drive(ogg_path)
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, transcribe, ogg_path)
        if not text:
            await update.message.reply_text(
                "I'm afraid I couldn't make heads or tails of that audio."
            )
            return

        response_data = await loop.run_in_executor(
            None,
            lambda: ask_stuff(
                text, MessageSource.TELEGRAM_VOICE, user_id,
                display_name=display, channel_key=channel_key,
                surface="telegram", private=_private(update),
            ),
        )
        reply = response_data.get("text") or "Most peculiar — I have no response."
        await _reply(update, reply, user_id)
    finally:
        if os.path.exists(ogg_path):
            os.remove(ogg_path)


def main():
    validate_config()
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Add it to your .env file or environment."
        )
    # One brain per memory store, before anything listens or polls: the same
    # lock main_discord and main_local take (brain_lock).
    try:
        brain_lock.hold("main_telegram.py", CHROMA_DB_PATH)
    except brain_lock.BrainBusy as e:
        logger.error("%s", e)
        sys.exit(1)
    traces.tidy()
    uploads.sweep()
    # The owner's Google (read-only), loaded on a thread of its own: nothing
    # unless GOOGLE_MCP_ENABLED.
    google_mcp.start()
    # Guild Wars 2's item and achievement indexes, each built or brought up
    # to date on a thread of its own: nothing unless GW2_ENABLED and somebody
    # has a key.
    gw2_items.start()
    gw2_achievements.start()
    start_metrics_server()
    # He warms no model here, but his turns pin the ones they use.
    let_go_at_the_end()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    # New messages only: from v20 these filters also match an edit and a
    # channel post, which carry no update.message (nor, a post, any user),
    # and the handlers crashed on both.
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.VOICE, handle_voice))
    logger.info("Telegram bot starting")
    app.run_polling()


if __name__ == "__main__":
    main()
