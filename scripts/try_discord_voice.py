#!/usr/bin/env python3
"""Is he heard in a Discord voice channel? Joins one, plays some notes, leaves.
Or sends the notes to a channel's chat, as a voice message.

    python scripts/try_discord_voice.py                         # the voice channels he could try
    python scripts/try_discord_voice.py CHANNEL_ID              # be in it, and listen
    python scripts/try_discord_voice.py --message CHANNEL_ID    # any channel he can write in

It is him, with his own token (DISCORD_BOT_TOKEN, from the environment or
.env) and /join's own code (discord_voice.py), so it needs no speech
engine. He may be running meanwhile, but not in a voice channel of that
server: he has one place in each, and this would take it. It hears no messages
and answers none. It says whether what he played was encrypted from end to
end, which Discord has asked of every voice call since 1 March 2026; whether
it was heard, only someone in the channel can. The keys are agreed with who is
there, so somebody must be. Run it after a change of discord.py or davey: with
a davey the library doesn't know how to use he joins, and there is silence.

A voice message is sent as /voice sends one, in reply to a line of words and
with its own code (voice_message.py), which adds to what discord.py sends: it
says whether Discord took it for one. Run that after a change of discord.py
too.

Exits with 0 when the notes were played in an encrypted call, or were sent and
are a voice message, else 1.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import contextlib
import io
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discord  # noqa: E402
import numpy as np  # noqa: E402

import discord_voice  # noqa: E402
import fritz_utils  # noqa: E402
import voice_message  # noqa: E402
from kokoro_voice import SAMPLE_RATE  # noqa: E402

RATE = 48_000                       # what Discord plays, in two channels
NOTES = (392.0, 523.25, 659.25, 784.0)
NOTE_SEC = 0.45
TIMES = 3
LOUD = 0.5
# How long to be in the channel before the first note. The one time these were
# played as he came in, once and at 0.2, nobody heard them, though all was
# well by what follows here; after five seconds, at 0.5, they were heard.
SETTLE_SEC = 5.0
# How long he may take to log in, and then to have played it.
LOGIN_SEC = 30.0
PLAY_SEC = 15.0


def notes() -> bytes:
    """The notes, as the 16-bit samples Discord plays: each faded in and out,
    so none clicks."""
    samples = array.array("h")
    n = int(RATE * NOTE_SEC)
    for pitch in NOTES * TIMES:
        for i in range(n):
            loud = LOUD * math.sin(math.pi * i / n)
            samples.extend([int(32_767 * loud * math.sin(2 * math.pi * pitch * i / RATE))] * 2)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def in_the_way(channel) -> str | None:
    me = channel.guild.me
    if me.voice and me.voice.channel:
        return f"He is in {me.voice.channel.name} already, and this would take him out of it: /leave first."
    if not channel.voice_states:
        return f"Nobody is in {channel.name}. Join it yourself first, to agree the keys and to listen."
    return discord_voice.refusal(channel, me, None)


async def play(channel) -> bool:
    """Play the notes in `channel`; whether they went out encrypted."""
    print(await discord_voice.join(channel))
    call = channel.guild.voice_client
    try:
        # The keys are agreed just after he is let in.
        for _ in range(50):
            if call._connection.can_encrypt:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(SETTLE_SEC)
        over: asyncio.Future = asyncio.get_running_loop().create_future()
        loop = asyncio.get_running_loop()
        call.play(discord.PCMAudio(io.BytesIO(notes())),
                  after=lambda error: loop.call_soon_threadsafe(over.set_result, error))
        error = await asyncio.wait_for(over, PLAY_SEC)
        if error:
            print(f"It couldn't be played: {error!r}")
            return False
        if not call.is_connected():
            print("The call was lost before the end.")
            return False
        # What was done to the sound itself: without its keys, the library
        # sends it as it is, says nothing, and Discord drops it.
        session = call._connection.dave_session
        done = session.get_encryption_stats() if session else None
        if not (done and done.successes and not done.failures):
            how = f"{done.successes} encrypted, {done.failures} not" if done else "no keys"
            print(f"The notes were sent, but NOT encrypted: nobody can have heard them. ({how})")
            return False
        print(f"Four notes were played, {TIMES} times, encrypted from end to end. Did you hear them?")
        return True
    finally:
        await discord_voice.leave(channel.guild)


async def message(channel) -> bool:
    """Send the notes to `channel`; whether Discord has them as a voice message."""
    # One channel of the two, at his voice's own rate.
    samples = np.frombuffer(notes(), "<i2")[::2 * RATE // SAMPLE_RATE] / np.float32(32_768)
    sound = voice_message.ogg_opus(samples)
    if sound is None:
        print("Opus wasn't found, so there is no sound to send.")
        return False
    try:
        line = await channel.send("A few notes, to see whether a voice message arrives:")
    except discord.HTTPException as e:
        print(f"He can't write there: {e}")
        return False
    sent = await voice_message.send(channel, sound, samples, line)
    if sent is None:
        print("Discord wouldn't have it: see above for why. His role needs Send Voice Messages there.")
        return False
    if not (sent.flags.voice and sent.attachments and sent.attachments[0].is_voice_message()):
        print(f"It was sent, but NOT as a voice message: {sent.jump_url}")
        return False
    print(f"The notes were sent as a voice message of {sent.attachments[0].duration:.1f} seconds: {sent.jump_url}\n"
          "Does it play, on a phone as well?")
    return True


async def main(channel_id: int | None, as_message: bool = False) -> int:
    if not fritz_utils.DISCORD_BOT_TOKEN:
        print("DISCORD_BOT_TOKEN isn't set, in the environment or in .env.")
        return 1
    # Nothing that needs a switch in Discord's portal.
    client = discord.Client(intents=discord.Intents(guilds=True, voice_states=True))
    print("Voice:", discord_voice.readiness(True))
    async with client:
        await client.login(fritz_utils.DISCORD_BOT_TOKEN)
        gateway = asyncio.create_task(client.connect())
        ready = asyncio.create_task(client.wait_until_ready())
        await asyncio.wait({gateway, ready}, timeout=LOGIN_SEC, return_when=asyncio.FIRST_COMPLETED)
        if gateway.done():
            ready.cancel()
            gateway.result()        # says why
        if not ready.done():
            ready.cancel()
            print(f"Discord didn't let him log in within {LOGIN_SEC:.0f} seconds.")
            return 1
        if channel_id is None:
            for guild in client.guilds:
                for channel in guild.voice_channels:
                    print(f"{channel.id}  {guild.name} > {channel.name}  "
                          f"{discord_voice.refusal(channel, guild.me, None) or 'he can join it'}")
            return 0
        channel = client.get_channel(channel_id)
        if as_message:
            if channel is None:
                # A direct message or an archived thread, which he isn't told of.
                with contextlib.suppress(discord.HTTPException, discord.InvalidData):
                    channel = await client.fetch_channel(channel_id)
            if not isinstance(channel, discord.abc.Messageable):
                print("He sees no channel of that number to write in.")
                return 1
            return 0 if await message(channel) else 1
        if not isinstance(channel, discord.VoiceChannel):
            print("He is in no server with a voice channel of that number.")
            return 1
        if why := in_the_way(channel):
            print(why)
            return 1
        try:
            return 0 if await play(channel) else 1
        except discord_voice.CannotJoin as e:
            print(f"{e}\n  {type(e.__cause__).__name__}: {e.__cause__}" if e.__cause__ else str(e))
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play some notes in a Discord voice channel, as Fritz.")
    parser.add_argument("channel", nargs="?", type=int, help="the channel's id (none: list the voice channels)")
    parser.add_argument("--message", action="store_true", help="send the notes to its chat instead, as a voice message")
    parser.add_argument("--verbose", action="store_true", help="what discord.py says of the call")
    args = parser.parse_args()
    if args.message and args.channel is None:
        parser.error("--message needs the channel's id")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    logging.getLogger("voice_message").setLevel(logging.INFO)       # why Discord wouldn't have it
    sys.exit(asyncio.run(main(args.channel, args.message)))
