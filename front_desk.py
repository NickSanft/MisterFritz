"""What he says of himself on Discord: /help, /health and /about, and an
answer out of the library with where it is from (plan 28, F29 and F30).
bot_commands runs them; here are their cards.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import functools
import io
import re
from typing import NamedTuple

import discord
from discord import app_commands
from PIL import Image

import discord_cards
import discord_pictures
import discord_voice
import fritz_utils
import image_guard
import speech
from discord_answers import linked
from discord_cards import Card, Picture
from discord_seals import mark
from library import from_these

# --- /help ---------------------------------------------------------------------


def runs(command) -> list[app_commands.Command]:
    """What can be run of it: itself, or a group's, however deep."""
    if not isinstance(command, app_commands.Group):
        return [command]
    return [one for one in command.walk_commands() if isinstance(one, app_commands.Command)]


def _line(names, what: str) -> str:
    return "• " + " · ".join(linked(f"`/{name}`") for name in names) + f" — {what}"


# What /help tells of Guild Wars 2, to somebody who has registered a key and to
# nobody else: what these commands are for, and what every other of its is.
_GW2 = (
    (("goal set", "goal clear"), "the legendary I keep in mind for you, which `/gw2 legendary` answers for when you "
                                 "name none"),
    (("status",), "the key I hold for you, and what it allows"),
    (("register",), "replace it, with one that allows more"),
    (("forget",), "delete it, and your goal"),
)
GW2_DATA = ("your account and achievements, the Trading Post and how far you are from a legendary, shown only to "
            "you unless you `share`, or press *Show everyone* beneath (your own trading post never is)")


def gw2_lines(group: app_commands.Group) -> list[str]:
    told = [name for names, _ in _GW2 for name in names]
    data = [one.qualified_name for one in runs(group) if one.qualified_name.removeprefix("gw2 ") not in told]
    return [_line(data, GW2_DATA)] + [_line([f"gw2 {name}" for name in names], linked(what)) for names, what in _GW2]


class Topic(NamedTuple):
    name: str
    seal: str
    says: tuple[str, ...]


_TALKING, _REST = "Talking to me", "And besides"
# Each topic of /help, its seal, and which of his commands are told of there.
# One that is in none is under the last.
_TOPICS = (
    (_TALKING, "fritz", ("ask", "voice", "join", "leave")),
    ("Reminders", "bell", ("schedule",)),
    ("Pictures and papers", "library", ("gen", "lore")),
    ("Carrying a message", "letter", ("tell", "relay")),
    ("Films", "library", ("watch", "plex")),
    ("At the table", "cards", ("roll", "draw", "cards_remaining", "reload_deck", "lock", "oracle", "whoisfritz", "whereintyria",
                                 "initiative")),
    ("Files on this PC", "trunk", ("workspace",)),
    ("What I keep of you", "memory", ("forget", "export")),
    (_REST, "compass", ()),
)


def _talking(*, carries: bool, documents: bool) -> tuple[str, str]:
    """What he can be asked without a command. `carries`: whether he can carry
    a message for whoever asks him to."""
    ways = "\n".join(filter(None, (
        "Send me a message, or `@mention` me in a channel, and ask as you would anybody.",
        linked("`/ask` is much the same, and in a channel only you see it. A poll or a server event takes a message")
        + (", as does my carrying one." if carries else "."),
        "**Apps → Ask Fritz about this**, on any message: I read it, and only you see what I say.",
        "**Apps → Tell through Fritz**, on a person in a server: I carry them your exact words."
        if fritz_utils.RELAY_ENABLED else "",
        "A voice message I listen to.",
    )))
    return ways, (
        "I search the web and read its pages, tell the time and keep reminders, roll dice, remember what you tell me"
        + (", look through the documents kept on this host" if documents else "")
        + (", and look at the pictures you send." if image_guard.lacking() else ", look at the pictures you send, and paint new ones."))


def topics(tree: app_commands.CommandTree, *, admin: bool, in_dm: bool, documents: bool, carries: bool,
           gw2: bool, films: bool = False, owner: bool = False) -> list[Topic]:
    """All of /help, made from the commands he has, so that none is missing:
    but the documents' for whom they aren't, /gen where he can't, Guild
    Wars 2's but to those with a key (`gw2`), /watch but to those who may ask
    for `films` there, and /plex but to his `owner`."""
    left_out = ({"help", "gw2"} | (set() if fritz_utils.RELAY_ENABLED else {"tell"}) | (set() if documents else {"lore"})
                | ({"gen"} if image_guard.lacking() else set()) | (set() if films else {"watch"}) | (set() if owner else {"plex"}))
    his = {c.name: c for c in tree.get_commands(type=discord.AppCommandType.chat_input) if c.name not in left_out}
    named = {name for _, _, names in _TOPICS for name in names}
    out = []
    for topic, seal, names in _TOPICS:
        lines = []
        for name in names if topic != _REST else [name for name in his if name not in named]:
            if (command := his.get(name)) is None:
                continue
            can = [one.qualified_name for one in runs(command) if admin or not one.description.startswith("(Admin)")]
            elsewhere = in_dm and command.allowed_contexts is not None and not command.allowed_contexts.dm_channel
            if can:
                lines.append(_line(can, command.description + (" (not in a private message)" if elsewhere else "")))
        said = _talking(carries=carries, documents=documents) if topic == _TALKING else ()
        if lines:
            said += ("\n".join(lines),)
        if said:
            out.append(Topic(topic, seal, said))
    if gw2 and (group := tree.get_command("gw2")) is not None:
        out.insert(-1, Topic("Guild Wars 2", "laurel", ("\n".join(gw2_lines(group)),)))
    return out


class Help(discord_cards.Up):
    CALLED = "discord_commands.help"

    def __init__(self, topics_: list[Topic], who: int) -> None:
        self.topics, self.at = {topic.name: topic for topic in topics_}, None
        super().__init__(self._page(), who, ephemeral=True)

    def _page(self) -> Card:
        if topic := self.topics.get(self.at):
            return Card(topic.seal, topic.name, topic.says)
        return Card("fritz", "At your service", (
            linked("Send me a message, or `@mention` me in a channel. `/ask` does it with nobody looking on."),
            "**What people ask of me**\n"
            "“Remind me tomorrow at nine to ring the dentist.”\n"
            "“What does this say?”, with a picture, or in reply to a message\n"
            "“Look up how long an egg wants to be soft.”",
        ), "All else I do is under a topic below.")

    def rows(self) -> list[list[discord.ui.Item]]:
        return [[discord_cards.Choose("Tell me of…", [
            discord.SelectOption(label=topic.name, emoji=discord_cards.on_it(topic.seal), default=topic.name == self.at)
            for topic in self.topics.values()], self.turn)]]

    async def turn(self, interaction: discord.Interaction, name: str) -> None:
        self.at = name
        await self.change(interaction, self._page())


# --- /health -------------------------------------------------------------------

_MIND = {
    "well": ("I am quite well", "done", "is about me: Ollama, which thinks for me, answers."),
    "waking": ("I am still waking", "watch", "is being loaded. What you ask me now takes a while."),
    "away": ("I am indisposed", "caution", "is away: Ollama, which thinks for me, doesn't answer."),
}


def health(mind: str, reminders: tuple[bool, int], up_for: str) -> Card:
    """How he is, in plain words. `mind` as discord_status has it; `reminders`:
    whether they are being kept, and how many of theirs wait."""
    heading, seal, says = _MIND[mind]
    kept, waiting = reminders
    if not kept and mind == "well":
        heading = "I am not quite myself"
    lacks = speech.lacking()
    heard = discord_voice.readiness(True).startswith("ready")
    voice = lacks or ("is ready, in a voice channel too." if heard else "is ready, though not in a voice channel: the figures say why.")
    return Card("fritz", heading, ("\n".join((
        f"{mark(seal)} **My mind** {says}",
        f"{mark('open' if lacks else 'done')} **My voice**{':' if lacks else ''} {voice}",
        f"{mark('open' if image_guard.lacking() else 'done')} **Pictures**: "
        + ("I look at those you send, and paint none here." if image_guard.lacking() else "I look at those you send, and paint."),
        f"{mark('done' if kept else 'caution')} **Reminders**: "
        + (("each comes at its hour" + (f", and {waiting} of yours {'waits' if waiting == 1 else 'wait'}." if waiting else "."))
           if kept else "I can keep none just now."),
    )),), f"Up for {up_for}")


def figures(snap: dict, up_for: str) -> Card:
    """The same in numbers. Of the last error its name alone: its message can
    have a path or a token in it."""
    lines = [f"**{sum(snap['errors'].values()) if snap['errors'] else 0}** errors"
             + (f", the last in `{snap['last_error'][0]}`" if snap["last_error"] else ""),
             f"**{snap['counters'].get('discord_messages', 0)}** messages",
             f"**Voice channels** {discord_voice.readiness(speech.voice() is not None)}"]
    slow = "\n".join(f"{name}: {s['avg_sec']:.2f} s (n={s['count']})" for name, s in snap["latencies"].items())
    return Card("compass", "The figures", ("\n".join(lines), *([f"**How long things take**\n{slow[:3000]}"] if slow else [])),
                f"Up for {up_for}")


class Health(discord_cards.Up):
    CALLED = "discord_commands.health"

    def __init__(self, plain: Card, numbers: Card, who: int) -> None:
        super().__init__(plain, who, ephemeral=True)
        self.plain, self.numbers = plain, numbers

    def rows(self) -> list[list[discord.ui.Item]]:
        plain = self.card is self.plain
        return [[discord_cards.Press("The figures" if plain else "In plain words", self.turn)]]

    async def turn(self, interaction: discord.Interaction) -> None:
        await self.change(interaction, self.numbers if self.card is self.plain else self.plain)


# --- /about --------------------------------------------------------------------

HOME = "https://github.com/NickSanft/MisterFritz"
# As ArenaNet's terms have it (scripts/build_gw2_forge.py).
ARENANET = ("Guild Wars Games © ArenaNet LLC. All rights reserved. NCSOFT, ArenaNet, Guild Wars, Guild Wars 2 and all "
            "associated logos and designs are trademarks or registered trademarks of NCSOFT Corporation.")


@functools.cache
def _him() -> bytes:
    """His picture, no larger than it is shown."""
    out = io.BytesIO()
    with Image.open(discord_pictures.ART / "avatar.png") as whole:
        whole.resize((256, 256), Image.LANCZOS).save(out, "PNG", optimize=True)
    return out.getvalue()


def about(version: str, thinks: str, quick: str, up_for: str, *, gw2: bool) -> Card:
    """`gw2`: whether he shows anything of ArenaNet's. Not on the event loop: his picture is made smaller."""
    return Card("fritz", f"Mister Fritz {version}", tuple(filter(None, (
        f"_An AI butler of impeccable bearing and barely-concealed weariness._\n[His code]({HOME})",
        f"**Thinks with** `{thinks}`\n**Does quick things with** `{quick}`\n**Up for** {up_for}",
        "What was said, what I remember of you and your reminders live on this host and nowhere else. "
        "So do the documents I am given.",
        f"-# {ARENANET}" if gw2 else ""))),
        picture=Picture("fritz.png", _him(), "His ringed bow tie, with his six marks round it", beside=True))


# --- /lore ---------------------------------------------------------------------

_ASKED = 200            # characters of a question that head its answer
_NO_GAPS = re.compile(r"\s*\n\s*")


class Lore(discord_cards.Up):
    """An answer out of the library, and what it is from."""
    CALLED = "discord_commands.lore"

    def __init__(self, asked: str, found, safe, who: int | None, *, private: bool) -> None:
        self.found, self.safe = found, safe
        asked = " ".join(asked.split())
        super().__init__(Card("library", safe(asked if len(asked) <= _ASKED else asked[:_ASKED - 1].rstrip() + "…"),
                              (found.said,), safe(from_these(found.sources, " · "))), who, ephemeral=private)

    def rows(self) -> list[list[discord.ui.Item]]:
        return [[discord_cards.Press("Show the passage" if len(self.found.sources) == 1 else "Show the passages", self.passage)]]

    async def passage(self, interaction: discord.Interaction) -> None:
        """For whoever presses, alone."""
        parts = tuple(f"**{self.safe(str(source))}**\n{self.safe(_NO_GAPS.sub(chr(10), source.passage))}"
                      for source in self.found.sources)
        await discord_cards.Up(Card("library", "What it says there", parts), ephemeral=True).put_up(interaction)
