"""Tests for front_desk.py (plan 28, F29 and F30): /help, /health, /about and
/lore's answer, on discord.py itself."""
import io
import re
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from PIL import Image

import bot_commands
import discord_answers
import discord_cards
import discord_status
import fritz_utils
import front_desk
from library import Found, Source
from stand_ins import as_synced
from test_discord_answers import _paints
from test_discord_cards import CardCase

KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"


class TestHelp(CardCase):
    """It has a line for each of his commands, made from them."""

    async def help(self, *, admin=False, dm=False, key=False) -> dict[str, str]:
        """What each of its topics says."""
        with patch.object(fritz_utils, "ROOT_USER", "discord-7" if admin else "discord-8"), \
                patch.object(bot_commands, "_gw2_registered", AsyncMock(return_value=key)):
            await self.cog.help_slash.callback(self.cog, self.interaction(server=not dm))
        self.assertIs(self.screen[-1]["alone"], True)
        [*_, view] = self.bot._connection._view_store._synced_message_views.values()
        return {topic.name: "\n".join(topic.says) for topic in view.up.topics.values()}

    def names(self, topics) -> list[str]:
        return re.findall(r"[`<]/([^`:]+)", "\n".join(line for says in topics.values() for line in says.split("\n")
                                                      if line.startswith("•")))

    def his(self) -> set[str]:
        return {one.qualified_name for command in self.bot.tree.get_commands(type=discord.AppCommandType.chat_input)
                for one in front_desk.runs(command)}

    @_paints
    async def test_none_is_missing(self):
        """It named /workspace <path>, which was gone, and not /tell, /relay,
        /forget or /export."""
        with patch.object(fritz_utils, "PLEX_ENABLED", True):
            topics = await self.help(admin=True, key=True)
        names = self.names(topics)
        self.assertEqual(set(names), self.his() - {"help"})
        names.remove("gw2 legendary")            # in the goal's line as well
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[:4], ["ask", "voice", "join", "leave"])

    async def test_a_new_one_is_there_by_itself(self):
        @discord.app_commands.command(name="sing", description="Hear him sing")
        async def sing(interaction):
            pass

        @discord.app_commands.command(name="dungeons", description="d")
        async def dungeons(interaction):
            pass
        self.bot.tree.add_command(sing)
        self.bot.tree.get_command("gw2").add_command(dungeons)
        topics = await self.help(key=True)
        self.assertIn("• `/sing` — Hear him sing", topics["And besides"])
        [line] = [line for line in topics["Guild Wars 2"].split("\n") if "/gw2 dungeons" in line]
        self.assertIn(front_desk.GW2_DATA, line)

    async def test_an_admins_commands_are_told_to_admins(self):
        self.assertEqual(set(self.names(await self.help(admin=True))) - set(self.names(await self.help())),
                         {"schedule list_all", "workspace set", "lore", *(f"plex {one}" for one in (
                             "here", "stop", "allow", "remove", "who", "libraries"))}, "the documents and Plex are the owner's")

    async def test_films_to_those_who_may_ask_for_them(self):
        for invited in (False, True):
            with patch.object(bot_commands.discord_plex, "invited", return_value=invited) as asked:
                names = self.names(await self.help())
            self.assertEqual(("watch" in names, "plex here" in names), (invited, False))
            self.assertEqual(asked.call_args.args[0], "discord-7")

    async def test_the_documents_are_told_of_to_whom_they_are_for(self):
        for shared in (False, True):
            with patch.object(fritz_utils, "DOCUMENTS_SHARED", shared):
                topics = await self.help()
            self.assertEqual("lore" in self.names(topics), shared)
            self.assertEqual("documents" in "".join(topics.values()), shared)
            self.assertNotIn("input/", "".join(topics.values()))

    async def test_guild_wars_2_to_those_with_a_key(self):
        """The owner's decision (plan 15): nobody else hears of it."""
        without, with_one = await self.help(), await self.help(key=True)
        self.assertNotIn("uild", "".join([*without, *without.values()]))
        self.assertIn("Guild Wars 2", with_one)
        self.bot.tree.remove_command("gw2")
        self.assertEqual(await self.help(key=True), without)

    async def test_tell_is_not_offered_while_it_is_off(self):
        with patch.object(fritz_utils, "RELAY_ENABLED", True):
            self.assertIn("tell message", self.names(await self.help()))
        with patch.object(fritz_utils, "RELAY_ENABLED", False):
            names = self.names(await self.help())
        self.assertNotIn("tell message", names)
        self.assertIn("relay block", names)

    async def test_what_a_private_message_has_not(self):
        def marked(topics):
            return [line for says in topics.values() for line in says.split("\n") if "(not in a private message)" in line]
        with patch.object(fritz_utils, "RELAY_ENABLED", True):
            self.assertEqual({re.search("/([a-z]+)", line)[1] for line in marked(await self.help(dm=True))},
                             {"tell", "join", "leave", "whoisfritz", "whereintyria", "initiative", "almanac"})
            self.assertEqual(marked(await self.help()), [])

    async def test_pictures_only_where_he_makes_them(self):
        for lacks in (None, "I make none."):
            with patch.object(front_desk.image_guard, "lacking", return_value=lacks):
                topics = await self.help()
            self.assertEqual(("gen" in self.names(topics), "paint new ones" in topics["Talking to me"]), (not lacks, not lacks))
            self.assertIn("look at the pictures you send", topics["Talking to me"])

    async def test_each_topic_is_a_card_with_every_command_one_that_can_be_pressed(self):
        discord_answers.learn(as_synced(self.bot))
        topics = await self.help(admin=True, dm=True, key=True)
        [menu] = self.to_press()
        self.assertEqual([one["label"] for one in menu["options"]], list(topics))
        self.assertRegex(self.says()[1], r"</ask:\d+>")
        for name, says in topics.items():
            with self.subTest(name):
                self.assertNotIn("`/", says)
                await self.press(menu, name, server=False)
                self.assertEqual(self.requests[-2:], ["POST callback", "PATCH @original"])
                self.assertTrue(self.says()[0].endswith(name))
                self.assertEqual("\n".join(self.says()[1:]), says)
                [menu] = self.to_press()
                self.assertEqual([one["label"] for one in menu["options"] if one.get("default")], [name])


class TestHealth(CardCase):
    async def health(self, mind="well", manager=None, voice=None, **snap):
        self.cog.schedule_manager = manager
        with patch.object(discord_status.LINE, "mind", AsyncMock(return_value=mind)), \
                patch.object(front_desk.speech, "lacking", return_value=voice), \
                patch.object(front_desk.discord_voice, "readiness", return_value="ready (davey 0.1.7)"), \
                patch.object(bot_commands, "get_health_snapshot", return_value={
                    "uptime_sec": 3725, "counters": {"discord_messages": 12}, "errors": {"a.b": 2}, "last_error": None,
                    "latencies": {"ask": {"avg_sec": 1.5, "count": 3}}, **snap}):
            await self.cog.health_slash.callback(self.cog, self.interaction())
        return self.says()

    @staticmethod
    def keeper(count=2, running=True):
        return MagicMock(**{"scheduler.running": running, "list_schedules.return_value": [{}] * count})

    @_paints
    async def test_well(self):
        heading, says, foot = await self.health(manager=self.keeper())
        self.assertTrue(heading.endswith("I am quite well"))
        self.assertEqual(says.count("✅"), 4)
        self.assertIn("and 2 of yours wait.", says)
        self.assertEqual((foot, self.screen[0]["alone"]), ("-# Up for 1h 2m", True))

    async def test_what_is_amiss_is_said_as_it_is(self):
        for more, heading, seal, words in (
            ({"mind": "away"}, "I am indisposed", "⚠️", "Ollama, which thinks for me, doesn't answer."),
            ({"mind": "waking"}, "I am still waking", "⏳", "is being loaded"),
            ({"manager": None}, "I am not quite myself", "⚠️", "I can keep none just now."),
            ({"manager": self.keeper(running=False)}, "I am not quite myself", "⚠️", "I can keep none just now."),
            ({"voice": "I have no voice on this instance yet."}, "I am quite well", "▫️", "**My voice**: I have no voice"),
        ):
            with self.subTest(words):
                said, says, _ = await self.health(**{"manager": self.keeper(), **more})
                self.assertTrue(said.endswith(heading), said)
                [line] = [line for line in says.split("\n") if words in line]
                self.assertTrue(line.startswith(seal), line)

    async def test_those_he_set_as_they_talked_are_counted(self):
        """They are under whom the account is linked to, as /schedule list has it."""
        manager = self.keeper()
        manager.list_schedules.side_effect = {"discord-7": [{}], "desktop-pc": [{}, {}]}.get
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-7": "desktop-pc"}):
            _, says, _ = await self.health(manager=manager)
        self.assertIn("and 3 of yours wait.", says)

    async def test_it_waits_for_nobodys_turn(self):
        """The pool full of model turns is when somebody asks how he is."""
        manager = self.keeper()
        with patch.object(bot_commands, "run_blocking", side_effect=AssertionError("the pool")):
            _, says, _ = await self.health(manager=manager)
        self.assertIn("and 2 of yours wait.", says)

    async def test_reminders_that_can_t_be_counted(self):
        manager = self.keeper()
        manager.list_schedules.side_effect = OSError("locked")
        with self.assertLogs("bot_commands", "WARNING"):
            _, says, _ = await self.health(manager=manager)
        self.assertIn("each comes at its hour.", says)

    async def test_the_figures(self):
        plain = await self.health(manager=self.keeper(), last_error=("doc.query", 1.0, "C:\\secret\\path"))
        [button] = self.to_press()
        self.assertEqual(button["label"], "The figures")
        await self.press(button, server=False)
        shown = "\n".join(self.says())
        for words in ("**2** errors, the last in `doc.query`", "**12** messages", "ready (davey 0.1.7)", "ask: 1.50 s (n=3)"):
            self.assertIn(words, shown)
        self.assertNotIn("secret", shown)
        [button] = self.to_press()
        await self.press(button, server=False)
        self.assertEqual(self.says(), plain)

    async def test_his_mind_is_looked_for_now(self):
        line = discord_status.StatusLine()
        line._models = MagicMock(ps=AsyncMock(side_effect=ConnectionError))
        with self.assertLogs("discord_status", "WARNING"):
            self.assertEqual(await line.mind(), "away")
        line._models.ps.side_effect = None
        self.assertEqual(await line.mind(), "well")
        line._warming = lambda: True
        self.assertEqual(await line.mind(), "waking")


class TestAbout(CardCase):
    async def about(self, gw2):
        with patch.object(fritz_utils, "GW2_ENABLED", gw2):
            await self.cog.about_slash.callback(self.cog, self.interaction())

    async def test_who_he_is(self):
        await self.about(True)
        heading, who, models, kept, notice = self.says()
        self.assertTrue(heading.endswith(f"Mister Fritz {fritz_utils.__version__}"))
        self.assertIn(front_desk.HOME, who)
        self.assertRegex(models, r"\*\*Up for\*\* \d")
        self.assertIn("NCSOFT Corporation", notice)
        [box] = self.under[-1]
        self.assertEqual(box["components"][0]["accessory"]["media"]["url"], "attachment://fritz.png")
        self.assertEqual(Image.open(io.BytesIO(self.carried[0])).size, (256, 256))
        self.assertEqual(self.screen, [self.shown(None, alone=True, files=["fritz.png"])])

    async def test_arenanets_notice_is_for_where_he_shows_its_game(self):
        await self.about(False)
        self.assertNotIn("ArenaNet", "".join(self.says()))


class TestLore(CardCase):
    FOUND = Found("It is **green**.", (Source("Boiler [x].pdf", "page 14", "The gate\n\n\n is *green*."), Source("a.txt", "", "Green.")))

    async def lore(self, query="What *colour*?", found=FOUND, shared=True, server=True):
        for patcher in (patch.object(fritz_utils, "DOCUMENTS_SHARED", shared), patch.object(fritz_utils, "ROOT_USER", "discord-7"),
                        patch("bot_commands.document_engine.look_up", return_value=found)):
            patcher.start()
            self.addCleanup(patcher.stop)
        await self.cog.lore_slash.callback(self.cog, self.interaction(server=server), query=query)

    async def test_it_says_what_it_is_from(self):
        await self.lore()
        self.assertEqual(self.says(), ["## 📚 What \\*colour\\*?", "It is **green**.", "-# From Boiler \\[x].pdf, page 14 · a.txt"])
        self.assertFalse(self.screen[0]["alone"])

    async def test_the_passage_to_whoever_presses(self):
        await self.lore()
        [button] = self.to_press()
        self.assertEqual(button["label"], "Show the passages")
        await self.press(button, who="8")
        self.assertEqual(self.requests[-2:], ["POST callback", "POST t"])
        self.assertTrue(self.screen[-1]["alone"])
        self.assertEqual(self.says()[1:], ["**Boiler \\[x].pdf, page 14**\nThe gate\nis \\*green\\*.", "**a.txt**\nGreen."])

    async def test_the_owners_own_to_the_owner(self):
        await self.lore(shared=False)
        self.assertTrue(self.screen[0]["alone"])
        await self.press(self.to_press()[0], who="8")
        self.assertEqual(self.screen[-1], self.shown(discord_cards.Up.NOT_YOURS, alone=True))

    async def test_nothing_typed_is_live_in_the_heading(self):
        await self.lore(query="<@123456789012345678> <@&99> </relay send:42> <t:0:F> @everyone")
        said = self.says()[0]
        for live in ("<@", "</", "<t", "@everyone"):
            self.assertNotIn(live, said)

    async def test_no_link_and_no_novel_for_a_heading(self):
        await self.lore(query="[free](https://evil.example) " + "word " * 180)
        self.assertNotIn("://", self.says()[0])
        self.assertLess(len(self.says()[0]), 230)
        self.assertTrue(self.says()[0].endswith("…"))

    async def test_a_key_is_not_put_up_as_one(self):
        await self.lore(query=KEY)
        self.assertNotIn(KEY[:8], str(self.screen))
        self.assertTrue(self.screen[0]["alone"])

    async def test_a_long_answer_is_whole(self):
        await self.lore(found=Found("word " * 900, self.FOUND.sources[1:]))
        self.assertGreater(len(self.screen), 2)
        self.assertEqual("".join(one["says"] for one in self.screen).count("word"), 900)
        self.assertEqual([one["label"] for one in self.to_press()], ["Show the passage"])


if __name__ == "__main__":
    unittest.main()
