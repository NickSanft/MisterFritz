"""The colour of his cards on Discord (plan 28, F22)."""
import unittest
from unittest.mock import AsyncMock, patch

import discord

import discord_status
import relay_format
from discord_colours import VIOLET
from tests.test_bot_commands import _fake_interaction, _make_cog
from tests.test_discord_events import EventCase

# What a card stands on in Discord's own looks: dark, ash and onyx, each with
# the lighter ground of a card, then light.
GROUNDS = (0x313338, 0x2B2D31, 0x323339, 0x393A41, 0x1A1A1E, 0x070709, 0xFFFFFF, 0xF2F3F5)


def _luminance(colour: int) -> float:
    parts = [channel / 255 for channel in discord.Colour(colour).to_rgb()]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(one: int, other: int) -> float:
    dark, light = sorted((_luminance(one), _luminance(other)))
    return (light + 0.05) / (dark + 0.05)


class TestItIsSeen(unittest.TestCase):
    def test_on_every_ground(self):
        """Three to one is what a mark that isn't text needs (WCAG 1.4.11).
        The brown it was had 1.2 on one and 1.3 on two."""
        for ground in GROUNDS:
            with self.subTest(ground=f"#{ground:06x}"):
                self.assertGreaterEqual(_contrast(VIOLET.value, ground), 3)


class TestEveryCardHasIt(EventCase):
    async def test_the_commands(self):
        cog = _make_cog()
        for name in ("health", "help", "about"):
            with self.subTest(name):
                interaction = _fake_interaction("someone")
                command = getattr(cog, f"{name}_slash")
                with patch.object(discord_status.LINE, "mind", AsyncMock(return_value="well")):
                    await command.callback(cog, interaction)
                sent = interaction.said.await_args or interaction.response.send_message.await_args
                self.assertEqual([box.accent_colour for box in sent.kwargs["view"].children], [VIOLET])

    def test_what_he_carries(self):
        card = relay_format.relay_embed("hello", shown_as="@ann", icon_url=None, footer="f")
        self.assertEqual(card.colour, VIOLET)

    async def test_an_event_he_proposes(self):
        self.server()
        await self.propose(where="the pier")
        [(_, sent)] = self.did
        self.assertEqual([embed["color"] for embed in sent["embeds"]], [VIOLET.value])
