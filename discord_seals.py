"""His own seals in place of stock emoji, on Discord (plan 28, F24): a dark
disc with one of his marks, seen on Discord's light grounds as on its dark
ones.

An app keeps up to 2,000 emoji of its own, and no server has to allow them.
After he connects he asks once which are there and puts up those that aren't
(`put_up`), with nothing waiting for it. Until one is there, or where that
fails, the stock emoji it replaces stands. A seal drawn anew has a new name
(discord_art/seals.json), and the old one stays: messages already sent have it.

What the web chat, Telegram and the desk show too is written with a stock
emoji, and `dressed` as it goes to Discord. It reaches nothing that reaches
the agent, which never sees a seal nor writes one.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

import discord

logger = logging.getLogger(__name__)

_ART = Path(__file__).resolve().parent / "discord_art"

# Each seal, and the stock emoji it replaces: the first is what stands where
# it isn't there. art/build.py draws them.
STOCK = {
    "fritz": "✍️",
    "halt": "✋",
    "done": "✅",
    "refused": "❌",
    "caution": "⚠️",
    "library": "📚 📖",
    "abroad": "🌐 📄",
    "memory": "🗝️",
    "quill": "🖋️ ✒️ 📝",
    "eye": "🔍 🔎",
    "conjure": "🎨",
    "watch": "⏳",
    "bell": "🔔",
    "diary": "📅 📔 ✂️",
    "note": "📌",
    "letter": "✉️ 📬",
    "vote": "🗳️",
    "papers": "🗂️ 📇",
    "errand": "⚙️",
    "compass": "🗺️",
    "scales": "⚖️ 💰 📜",
    "trunk": "🧳",
    "blade": "🗡️ 🛡️",
    "laurel": "🏆 🎯",
    "open": "▫️",
    "dice": "🎲",
    "cards": "🃏",
}
_ANY_WIDTH = "\ufe0f"           # says that an emoji is one, and is left out as often as not
_SEAL_OF = {one.rstrip(_ANY_WIDTH): seal for seal, stock in STOCK.items() for one in stock.split()}
_LED = re.compile(rf"(?:(?P<stock>{'|'.join(_SEAL_OF)}){_ANY_WIDTH}?|<:(?P<seal>{'|'.join(STOCK)})(?:_\d+)?:\d+>) (?P<said>.*)",
                  re.DOTALL)
_EMOJI = re.compile(r"<a?:(\w+):\d+>")

# Those that are there, as they are written in a message.
_there: dict[str, str] = {}
_putting_up: asyncio.Task | None = None


def mark(seal: str) -> str:
    """The seal, or its stock emoji, to stand in a message."""
    return _there.get(seal) or STOCK[seal].split()[0]


def on_button(seal: str, stock: str) -> discord.PartialEmoji | str:
    return discord.PartialEmoji.from_str(_there[seal]) if seal in _there else stock


def split(text: str) -> tuple[str | None, str]:
    """The seal that `text` begins with, as itself or as a stock emoji of its,
    and what follows it. None, and all of it, where it begins with none."""
    led = _LED.match(text)
    return (led["seal"] or _SEAL_OF[led["stock"]], led["said"]) if led else (None, text)


def dressed(text: str) -> str:
    """`text` with the stock emoji it begins with as a seal, if that is there."""
    seal, said = split(text)
    return f"{_there[seal]} {said}" if seal in _there else text


def named(text: str) -> str:
    """`text` with each emoji of an app or a server by its name alone, as
    Discord shows it where it can't draw it: what the model is given."""
    return _EMOJI.sub(r":\1:", text)


async def sent(send):
    """What `send` returns: it makes a message with a seal on a button, and is
    called again for one without where Discord refuses that. It does if the
    seal was deleted in its portal, and the whole message with it; in the
    words it would only stand by its name."""
    worn = bool(_there)         # as it was begun: another's refusal may take them off meanwhile
    try:
        return await send()
    except discord.HTTPException as e:
        if not (worn and e.status == 400 and "emoji" in e.text.lower()):
            raise
        logger.warning("Discord doesn't know one of his seals any more: stock emoji stand in until he next connects.")
        _there.clear()
    return await send()


def _wanted() -> dict[str, tuple[str, Path]]:
    """What each seal is called on Discord, and where its picture is."""
    numbers = json.loads((_ART / "seals.json").read_text(encoding="utf-8"))
    return {seal: (seal if number == 1 else f"{seal}_{number}", _ART / "seals" / f"{seal}.png")
            for seal, number in numbers.items() if seal in STOCK}


async def _put_up(client) -> None:
    try:
        wanted = _wanted()
        found = {emoji.name: emoji for emoji in await client.fetch_application_emojis()}
        # Those first: each can be worn at once.
        for seal, (name, _) in wanted.items():
            if name in found:
                _there[seal] = str(found[name])
        new = [seal for seal in wanted if seal not in _there]
        for seal in new:
            name, picture = wanted[seal]
            _there[seal] = str(await client.create_application_emoji(name=name, image=picture.read_bytes()))
        if new:
            logger.info("%d of his seals are new on Discord.", len(new))
    except Exception as e:
        logger.warning("Not all of his seals are on Discord (%s): stock emoji stand in, and he tries again when he "
                       "next connects.", type(e).__name__)


def put_up(client) -> None:
    """See that his seals are there. Waited for by nothing, and again at each
    login until all of them are."""
    global _putting_up
    if len(_there) < len(STOCK) and (_putting_up is None or _putting_up.done()):
        _putting_up = asyncio.get_running_loop().create_task(_put_up(client), name="His seals")
