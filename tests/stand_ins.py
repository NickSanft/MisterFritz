"""What Discord does with an answer, for the tests whose interaction is a mock."""
import inspect
from unittest.mock import AsyncMock, MagicMock

import discord

_EDIT = inspect.signature(discord.Interaction.edit_original_response)


def answers_as_discord(interaction: MagicMock) -> MagicMock:
    """`interaction`, a mock, made to keep the rules of discord.py's: a first
    response and no second, and after a defer(thinking=True) one message that
    waits for his words, which only those see that the defer was for.

    What he says after the first response is in `interaction.said`, whichever
    way he said it, with who sees it as `ephemeral`. His first words after
    such a defer are to be an edit (discord_answers.say), but where they show
    no previews: the library's edit can't be told that, nor can this one."""
    response, kinds = interaction.response, discord.InteractionResponseType
    response.type, waiting = None, []
    interaction.extras = {}
    said = interaction.said = AsyncMock(return_value=MagicMock(edit=AsyncMock()))

    def first(kind):
        async def respond(*_, ephemeral=False, thinking=False, **__):
            if response.type is not None:
                raise discord.InteractionResponded(interaction)
            response.type = kind or (kinds.deferred_channel_message if thinking else kinds.deferred_message_update)
            if response.type is kinds.deferred_channel_message:
                waiting.append(ephemeral)
        return AsyncMock(side_effect=respond)

    response.defer = first(None)
    response.send_message = first(kinds.channel_message)
    response.edit_message = first(kinds.message_update)
    response.send_modal = first(kinds.modal)
    response.is_done = MagicMock(side_effect=lambda: response.type is not None)

    async def edit_original_response(*, content=None, attachments=(), **more):
        _EDIT.bind(interaction, content=content, attachments=attachments, **more)
        if (content is None) != isinstance(more.get("view"), discord.ui.LayoutView):
            raise AssertionError("words, or a layout that has them, and not both")
        if waiting:
            more["ephemeral"] = waiting[0]
        return await said(content, **({"file": attachments[0]} if attachments else {}), **more)

    async def follow_up(content=None, *, ephemeral=False, **more):
        if content is None and not more.keys() & {"file", "view"}:
            raise AssertionError("nothing is in it")
        alone = ephemeral
        if waiting and not said.await_count:
            if "suppress_embeds" not in more:
                raise AssertionError("his first words go in the message that waits: say()")
            alone = waiting[0]      # it still goes in that message, and is seen by whom that is for
        return await said(content, ephemeral=alone, **more)

    interaction.edit_original_response = AsyncMock(side_effect=edit_original_response)
    interaction.followup.send = AsyncMock(side_effect=follow_up)
    return interaction


def written(components) -> list[str]:
    """Each piece of text in a layout, as sent (LayoutView.to_components) or
    as one of discord.py's, from the top."""
    out = []
    for one in components if isinstance(components, list) else components.to_components():
        out += [one["content"]] if "content" in one else written(one.get("components", []))
    return out


async def with_his_commands():
    """His own bot, with all he has on Discord, that is connected to nothing."""
    import bot_commands
    import main_discord
    bot = main_discord.make_client()
    await bot.add_cog(bot_commands.FritzCommands(bot))
    await bot.add_cog(bot_commands.GW2Commands(bot))
    await bot.add_cog(bot_commands.PlexCommands(bot))
    return bot


def as_synced(bot, first_id: int = 10 ** 19) -> list[discord.app_commands.AppCommand]:
    """What bot.tree.sync() returns, with numbers as long as they get."""
    kinds = (discord.AppCommandType.chat_input, discord.AppCommandType.message, discord.AppCommandType.user)
    his = [command for kind in kinds for command in bot.tree.get_commands(type=kind)]
    return [discord.app_commands.AppCommand(state=bot._connection, data={
        "description": "", **command.to_dict(bot.tree), "id": str(first_id + i), "application_id": "1", "version": "1",
        "default_member_permissions": None}) for i, command in enumerate(his)]
