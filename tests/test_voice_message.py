"""What he says as a voice message (voice_message.py, plan 23, R27). Nothing is
sent: the request is the library's own, up to the network."""
import asyncio
import base64
import io
import json
import struct
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord
import numpy as np
from discord.http import HTTPClient
from discord.oggparse import OggStream

import speech
import voice_message as vm

RATE = 24_000


def tone(seconds, loud=0.5, pitch=300):
    n = round(seconds * RATE)
    return (loud * np.sin(np.arange(n) * 2 * np.pi * pitch / RATE)).astype(np.float32)


def has_opus() -> bool:
    try:
        discord.opus.Encoder.get_opus_version()
    except discord.opus.OpusNotLoaded:
        return False
    return True


class Encoder:
    """Packets of every size there is, one after another, and what was put
    in them."""
    SIZES = (1, 80, 254, 255, 256, 509, 510, 511, 765, 960)

    def __init__(self, **how):
        self.how, self.pcm, self.packets = how, [], []

    def encode(self, pcm, frame):
        assert len(pcm) == 2 * frame
        n = len(self.packets)
        self.pcm.append(pcm)
        self.packets.append(bytes([n % 256]) * self.SIZES[n % len(self.SIZES)])
        return self.packets[-1]


class TestTheFile(unittest.TestCase):
    def make(self, samples):
        made = []
        with patch.object(vm, "_Encoder", lambda **how: made.append(Encoder(**how)) or made[0]):
            sound = vm.ogg_opus(samples)
        self.encoder = made[0]
        self.pages = list(OggStream(io.BytesIO(sound))._iter_pages())
        return sound

    def test_its_checksum_is_oggs(self):
        """The value every CRC catalogue gives for these nine digits, for this
        polynomial with nothing before or after."""
        self.assertEqual(vm._crc(b"123456789"), 0x89A1897F)
        sound = self.make(tone(2.5))
        starts = [i for i in range(len(sound)) if sound.startswith(b"OggS\0", i)]
        self.assertEqual(len(starts), len(self.pages))
        for start, end, page in zip(starts, [*starts[1:], len(sound)], self.pages):
            blank = sound[start:start + 22] + bytes(4) + sound[start + 26:end]
            self.assertEqual(page.crc, vm._crc(blank))

    def test_every_packet_comes_out_as_it_went_in(self):
        """Those that fill their last place to the brim too."""
        sound = self.make(tone(2.5))
        head, tags, *packets = OggStream(io.BytesIO(sound)).iter_packets()
        self.assertEqual(packets, self.encoder.packets)
        self.assertEqual(struct.unpack("<8sBBHIhB", head), (b"OpusHead", 1, 1, 312, RATE, 0, 0))
        self.assertEqual(tags, b"OpusTags" + struct.pack("<I", 5) + b"Fritz" + bytes(4))

    def test_its_pages_are_in_order_and_say_how_far_it_is(self):
        self.make(tone(2.5))
        self.assertEqual([p.pagenum for p in self.pages], [0, 1, 2, 3, 4])
        self.assertEqual([p.flag for p in self.pages], [2, 0, 0, 0, 4], "the first and the last are marked")
        self.assertEqual([p.gran_pos for p in self.pages], [0, 0, 48_000, 96_000, 312 + 120_000])
        self.assertEqual({p.serial for p in self.pages}, {1})

    def test_all_of_it_is_there_to_the_last_sample(self):
        """The encoder keeps 6.5 ms back, so a packet more is needed when the
        sound ends near the end of one."""
        for samples, packets in ((1, 1), (324, 1), (325, 2), (480, 2), (RATE, 51)):
            with self.subTest(samples):
                self.make(np.full(samples, 0.5, np.float32))
                self.assertEqual(len(self.encoder.packets), packets)
                pcm = np.frombuffer(b"".join(self.encoder.pcm), "<i2")
                self.assertEqual((pcm[:samples].min(), pcm[:samples].max()), (16_383, 16_383))
                self.assertFalse(pcm[samples:].any())
                self.assertEqual(self.pages[-1].gran_pos, 312 + 2 * samples)
                self.assertEqual(self.pages[-1].flag, 4)

    def test_a_sound_that_is_too_loud_is_cut_and_not_turned_over(self):
        self.make(np.array([2, -2], np.float32))
        self.assertEqual(list(np.frombuffer(self.encoder.pcm[0], "<i2")[:2]), [32_767, -32_767])

    def test_it_is_made_for_a_voice_at_what_discords_own_are(self):
        self.make(tone(0.1))
        self.assertEqual(self.encoder.how, {"bitrate": 32, "fec": False, "signal_type": "voice"})
        self.assertEqual((vm._Encoder.SAMPLING_RATE, vm._Encoder.CHANNELS), (RATE, 1))

    def test_without_opus_there_is_none(self):
        with patch.object(vm, "_Encoder", side_effect=discord.opus.OpusNotLoaded()):
            self.assertIsNone(vm.ogg_opus(tone(0.1)))

    @unittest.skipUnless(has_opus(), "Opus isn't on this machine")
    def test_the_real_opus_gives_the_sound_back(self):
        """Decoded with the library's decoder, which plays 48,000 a second in
        two channels: the same sound, and none of it late."""
        samples = tone(0.5) * np.linspace(0, 1, RATE // 2, dtype=np.float32)
        sound = vm.ogg_opus(samples)
        self.assertLess(len(sound), 4_000)
        decoder = discord.opus.Decoder()
        _, _, *packets = OggStream(io.BytesIO(sound)).iter_packets()
        heard = np.frombuffer(b"".join(decoder.decode(p, fec=False) for p in packets), "<i2")[::2] / 32_768
        heard, wanted = heard[312:312 + RATE], speech.doubled(samples)
        self.assertEqual(len(heard), len(wanted))
        # A tenth or so is Opus' own; six samples late would be a quarter.
        self.assertLess(np.sqrt(np.mean((heard - wanted) ** 2)), 0.2 * np.sqrt(np.mean(wanted ** 2)))


class TestWhetherHeCan(unittest.TestCase):

    def test_only_with_an_opus(self):
        with patch.object(discord.opus.Encoder, "get_opus_version", return_value="libopus 1.4"):
            self.assertTrue(vm.possible())
        with patch.object(discord.opus.Encoder, "get_opus_version", side_effect=discord.opus.OpusNotLoaded):
            self.assertFalse(vm.possible())


class TestHowLoudItIs(unittest.TestCase):
    def drawn(self, samples):
        return list(base64.b64decode(vm.waveform(samples)))

    def test_a_point_for_each_tenth_of_a_second_the_loudest_255(self):
        loud = np.concatenate([tone(0.1, 0.1), tone(0.1, 0.4), tone(0.1, 0.2), np.zeros(2_400, np.float32)])
        self.assertEqual(self.drawn(loud), [64, 255, 128, 0])

    def test_no_more_than_discord_draws_and_never_none(self):
        self.assertEqual(len(self.drawn(tone(25.6))), 256)
        minute = self.drawn(tone(60))
        self.assertEqual((len(minute), max(minute)), (256, 255))
        self.assertGreater(min(minute), 250, "a point stands for more than a tenth of a second, then")
        self.assertEqual(len(self.drawn(tone(0.11))), 2)
        self.assertEqual(self.drawn(np.array([0.5], np.float32)), [255])

    def test_silence_is_drawn_flat(self):
        with np.errstate(all="raise"):
            self.assertEqual(self.drawn(np.zeros(4_800, np.float32)), [0, 0])

    def test_a_click_is_not_a_loud_tenth_of_a_second(self):
        click = np.zeros(2_400, np.float32)
        click[7] = 1
        self.assertLess(self.drawn(np.concatenate([click, tone(0.1)]))[0], 20)


class TestSending(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.samples = tone(1.234)

    async def send(self, **answer):
        http = HTTPClient(asyncio.get_running_loop())
        self.request = AsyncMock(**(answer or {"return_value": {"id": "9"}}))
        self.channel = types.SimpleNamespace(id=5, _state=MagicMock(http=http))
        there = discord.PartialMessageable(MagicMock(**{"_get_guild.return_value.id": 7}), id=5, guild_id=7)
        under = discord.PartialMessage(channel=there, id=8)
        with patch.object(http, "request", self.request):
            return await vm.send(self.channel, b"OggS and the rest", self.samples, under)

    async def test_discord_is_told_what_makes_it_a_voice_message(self):
        sent = await self.send()
        (route,), how = self.request.await_args
        self.assertEqual((route.method, route.path, route.channel_id), ("POST", "/channels/{channel_id}/messages", 5))
        said, file = how["form"]
        payload = json.loads(said["value"])
        self.assertEqual(said["name"], "payload_json")
        self.assertEqual(payload["flags"], 1 << 13)
        self.assertEqual(payload["attachments"], [{
            "id": 0, "filename": "voice-message.ogg", "duration_secs": 1.23, "waveform": vm.waveform(self.samples)}])
        # Words, a card or buttons, and Discord refuses it.
        self.assertEqual(set(payload), {"flags", "attachments", "tts", "nonce", "enforce_nonce", "message_reference",
                                        "allowed_mentions"})
        # Under what it answers, though that be gone by then; and nobody's
        # phone rings for it.
        self.assertEqual(payload["message_reference"],
                         {"type": 0, "message_id": 8, "channel_id": 5, "guild_id": 7, "fail_if_not_exists": False})
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        self.assertTrue(payload["enforce_nonce"])
        self.assertEqual({k: v for k, v in file.items() if k != "value"},
                         {"name": "files[0]", "filename": "voice-message.ogg", "content_type": "audio/ogg"})
        create = self.channel._state.create_message
        create.assert_called_once_with(channel=self.channel, data={"id": "9"})
        self.assertIs(sent, create.return_value)

    async def test_and_it_goes_out_so(self):
        """As the library puts it on the wire: it is the part's own type that
        Discord reads."""
        out = bytearray()

        async def request(route, *, files, form):
            data = aiohttp.FormData(quote_fields=False)
            for part in form:
                data.add_field(**part)

            async def write(chunk):
                out.extend(chunk)
            await data().write(MagicMock(write=write))
            return {"id": "9"}
        await self.send(side_effect=request)
        part = bytes(out).split(b"files[0]")[0].rsplit(b"--", 1)[1]
        self.assertIn(b"Content-Type: audio/ogg\r\n", part)
        self.assertIn(b"OggS and the rest", out)

    async def test_each_is_told_from_the_one_before(self):
        nonces = set()
        for _ in range(3):
            await self.send()
            nonces.add(json.loads(self.request.await_args.kwargs["form"][0]["value"])["nonce"])
        self.assertEqual(len(nonces), 3)

    async def test_one_discord_wont_have_is_none_and_in_the_log(self):
        response = types.SimpleNamespace(status=403, reason="Forbidden")
        with self.assertLogs("voice_message", "INFO") as log:
            sent = await self.send(side_effect=discord.Forbidden(response, {
                "code": 50173, "message": "You cannot send voice messages in this channel"}))
        self.assertIsNone(sent)
        self.assertIn("channel 5: 403 Forbidden (error code: 50173)", log.output[0])
        self.channel._state.create_message.assert_not_called()

    async def test_the_library_still_cant_send_one_itself(self):
        """When this fails, discord.py has learned to: send() can go."""
        self.assertNotIn("voice", discord.abc.Messageable.send.__annotations__)
        self.assertFalse([name for name in discord.File.__slots__ if name in ("duration", "waveform", "voice")])


if __name__ == "__main__":
    unittest.main()
