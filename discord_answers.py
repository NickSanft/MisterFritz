"""How a command, a press or a form is answered on Discord, and how his words
name a command there (plan 23, R19 and R21).

Like relay_format it reaches nothing that reaches the agent: relay_router,
which may not, answers through it.
"""
from __future__ import annotations

import re

import discord
from discord import app_commands

# In an interaction's own `extras`: that the message Discord put up when he
# asked for time has his answer in it.
_ANSWERED = "fritz_answered"


async def say(interaction, text: str | None, *, ephemeral: bool, file: discord.File | None = None, **more):
    """Say `text` to whoever used a command, a button or a form, at whichever
    stage that is. The message, or None where it was Discord's first answer.

    Once he has asked for time (defer, thinking=True) his first words take the
    place of "is thinking…". Discord has that done by an edit, and only still
    puts up with a follow-up for it. Who sees them was settled by that defer:
    `ephemeral` is for an answer that wasn't put off, and for what comes
    after. So a failure is told to everybody where the answer was to be
    everybody's.

    `text` is None where the words are in a `view`: Discord takes no others
    beside a layout's, not even those that are there already (meanwhile's). `file` is one over bytes in memory: it can be needed
    twice.
    """
    words = () if text is None else (text,)
    if not interaction.response.is_done():
        await interaction.response.send_message(*words, ephemeral=ephemeral, **({"file": file} if file else {}), **more)
        return None
    if (interaction.response.type is discord.InteractionResponseType.deferred_channel_message
            and not interaction.extras.get(_ANSWERED)):
        try:
            sent = await interaction.edit_original_response(
                content=text, **({"attachments": [file]} if file else {}), **more)
        except discord.NotFound:
            sent = None                 # deleted while he worked: he says it in a new one
            if file:
                file.reset()
        interaction.extras[_ANSWERED] = True
        if sent is not None:
            return sent
    return await interaction.followup.send(*words, ephemeral=ephemeral, **({"file": file} if file else {}), **more)


async def meanwhile(interaction, text: str) -> None:
    """`text` in place of "is thinking…", until say() has his answer there."""
    await interaction.edit_original_response(content=text)


# Each command Discord has of his, by what is typed for it ("relay unblock"),
# as its messages take one that can be pressed; and what finds them in a text.
# Both empty until the commands were synced.
_mentions: dict[str, str] = {}
_named: re.Pattern | None = None


def _runnable(command):
    """`command`, or those in it where it is a group, which can't be run."""
    within = [option for option in command.options if isinstance(option, app_commands.AppCommandGroup)]
    if not within:
        yield command
    for one in within:
        yield from _runnable(one)


def learn(synced) -> None:
    """His commands as Discord has them (what CommandTree.sync returns): the
    number it gives each is what a mention of it needs."""
    global _named
    _mentions.clear()
    for command in synced:
        if command.type is discord.AppCommandType.chat_input:
            _mentions.update((getattr(one, "qualified_name", one.name), one.mention) for one in _runnable(command))
    _named = re.compile(r"(?<![\w/<`])(?P<tick>`?)/(?P<name>" + "|".join(map(re.escape, _mentions))
                        + r")(?P=tick)(?![\w-])") if _mentions else None


def linked(text: str) -> str:
    """`text`, with every command it names ("/relay unblock", in backticks or
    not) as one that is put in the message box when pressed. As it is before
    the first sync, and where Discord has no such command.

    For his own words alone, before anybody else's go in them. It shows in a
    message and in an embed's description and fields; not in an embed's
    footer, a form's title or a choice."""
    return _named.sub(lambda found: _mentions[found["name"]], text) if _named else text
