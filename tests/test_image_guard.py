"""
Tests for what he won't draw (image_guard), and that every picture passes it:
image_generator is imported here over stand-ins for torch and diffusers. And
for what he offers where he can't draw at all, for want of those.
"""
import importlib
import importlib.util
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import agent_tools
import image_guard
import mister_fritz
from mister_fritz import _tool_error_message


class TestWhatIsRefused(unittest.TestCase):
    def test_a_plainly_adult_prompt(self):
        for prompt in ("a nude woman on a beach", "NAKED knight", "two people having sex", "hentai, high quality", "nsfw",
                       "a woman with no clothes", "a man without any clothing", "porn", "pornographic scene",
                       "two people fucking", "a sexy woman in lingerie", "fellatio", "a woman's pussy", "loli in underwear",
                       "shotacon", "topless\nsunbather", "nude_woman_01", "bare breasts", "ｎｕｄｅ model", "nu\u200bde model", "XXX"):
            with self.subTest(prompt):
                self.assertTrue(image_guard.is_adult(prompt))

    def test_an_innocent_one_is_not(self):
        for prompt in ("a cat in a waistcoat", "the coast of Essex", "a brass sextant on a chart", "chicken breast on a plate",
                       "a cockerel at dawn", "a naked mole rat", "Saturn, visible to the naked eye", "a nude lipstick",
                       "a same-sex wedding in the rain", "blue tits on a branch", "a wire stripper on a bench",
                       "Dick Van Dyke dancing", "a woman with kinky hair", "Penistone viaduct", "a naked flame in a lantern",
                       "naked trees in winter", "a topless Jeep", "a Super Bowl XXX logo", "a Sex Pistols poster",
                       "a Zuni fetish carving", "bearded tits in the reeds", "a pussy willow", "a pussycat", "", None):
            with self.subTest(prompt):
                self.assertFalse(image_guard.is_adult(prompt))

    def test_one_innocent_word_excuses_no_other(self):
        self.assertTrue(image_guard.is_adult("a naked mole rat and a naked woman"))

    def test_the_refusal_reaches_the_model_in_his_words(self):
        """A tool's own ValueError does, unless it names a path."""
        with self.assertRaises(ValueError) as caught:
            image_guard.check("a nude woman")
        request = MagicMock()
        request.tool.name = "generate_image"
        self.assertIn(image_guard.REFUSAL, _tool_error_message(caught.exception, request))
        image_guard.check("a cat")

    def test_what_every_picture_is_steered_from(self):
        self.assertEqual(image_guard.negative(), image_guard.NEGATIVE)
        self.assertEqual(image_guard.negative("  "), image_guard.NEGATIVE)
        self.assertEqual(image_guard.negative("blurry"), f"{image_guard.NEGATIVE}, blurry")


class TestWhetherHeCanAtAll(unittest.TestCase):
    """With the [image] extra he is offered the tool; without it he is told
    that he can't, and offers nothing (plan 27)."""

    def setUp(self):
        self.there, self.looked = set(image_guard._NEEDS), []
        p = patch.object(importlib.util, "find_spec", self.find_spec)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(image_guard.lacking.cache_clear)
        image_guard.lacking.cache_clear()

    def find_spec(self, name, package=None):
        self.looked.append(name)
        return object() if name in self.there else None

    def prompt(self) -> tuple[bool, str]:
        described = agent_tools.get_conversation_tools_description()
        return "generate_image" in described, mister_fritz.get_system_description(described)

    def test_with_all_it_takes(self):
        self.assertIsNone(image_guard.lacking())
        offered, prompt = self.prompt()
        self.assertTrue(offered)
        self.assertIn("generate_image:", prompt)
        self.assertNotIn(mister_fritz.NO_PICTURES, prompt)

    def test_with_one_of_them_missing(self):
        for module in image_guard._NEEDS:
            with self.subTest(module):
                self.there = set(image_guard._NEEDS) - {module}
                image_guard.lacking.cache_clear()
                self.assertIn('pip install -c requirements.txt -e ".[image]"', image_guard.lacking())
                offered, prompt = self.prompt()
                self.assertFalse(offered)
                self.assertNotIn("generate_image", prompt)
                self.assertIn(mister_fritz.NO_PICTURES, prompt)

    def test_what_image_generator_imports_is_what_is_looked_for(self):
        source = (Path(image_guard.__file__).parent / "image_generator.py").read_text(encoding="utf-8")
        theirs = {name.split(".")[0] for name in re.findall(r"(?m)^(?:from|import) ([\w.]+)", source)}
        self.assertEqual(set(image_guard._NEEDS), theirs - set(sys.stdlib_module_names) - {"image_guard", "ollama_recovery", "quiet_spell"})

    def test_in_the_desktop_app_he_says_that_it_comes_without(self):
        self.there = set()
        with patch.dict(os.environ, {"FRITZ_STOP_WITH_STDIN": "true"}):
            self.assertIn("too large to come with the desktop app", image_guard.lacking())

    def test_it_is_looked_for_once(self):
        """One that changed as he runs would have every prompt read anew."""
        image_guard.lacking()
        self.there = set()
        self.assertIsNone(image_guard.lacking())
        self.assertEqual(len(self.looked), len(image_guard._NEEDS))

    def test_one_imported_without_a_spec_is_there(self):
        """As this suite's stand-ins are: Python's own find_spec raises then."""
        with patch.object(importlib.util, "find_spec", side_effect=ValueError("torch.__spec__ is not set")):
            self.assertIsNone(image_guard.lacking())


class _Tokenizer:
    model_max_length = 77

    def __call__(self, text, **how):
        return types.SimpleNamespace(input_ids=[0, *text.split(), 1])


class TestEveryPicture(unittest.TestCase):
    def setUp(self):
        fakes = {"diffusers": types.ModuleType("diffusers"), "torch": MagicMock(), "xformers": types.ModuleType("xformers")}
        fakes["diffusers"].AutoPipelineForText2Image = MagicMock()
        fakes["torch"].cuda.is_available.return_value = False
        kept = sys.modules.pop("image_generator", None)
        p = patch.dict(sys.modules, fakes)
        p.start()
        self.addCleanup(lambda: (sys.modules.pop("image_generator", None),
                                 kept and sys.modules.__setitem__("image_generator", kept)))
        self.addCleanup(p.stop)
        self.its = importlib.import_module("image_generator")
        self.pipeline = MagicMock(tokenizer=_Tokenizer())
        self.its.get_pipeline = MagicMock(return_value=self.pipeline)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.its.output_directory = folder.name

    def test_a_refused_one_loads_no_model(self):
        with self.assertRaises(image_guard.Refused):
            self.its.generate_image("a nude woman")
        self.its.get_pipeline.assert_not_called()

    def test_the_agents_tool_is_refused_as_well(self):
        import agent_tools
        with self.assertRaises(image_guard.Refused):
            agent_tools.generate_image.func("a nude woman")

    def test_a_short_prompt_is_steered_whole(self):
        self.its.encode_prompt_xl = MagicMock()
        out = self.its.generate_image("a cat", "blurry")
        self.assertEqual(os.path.dirname(out), self.its.output_directory)
        how = self.pipeline.call_args.kwargs
        self.assertEqual((how["prompt"], how["negative_prompt"]), ("a cat", f"{image_guard.NEGATIVE}, blurry"))
        self.assertNotIn("prompt_embeds", how)
        self.its.encode_prompt_xl.assert_not_called()

    def test_so_is_one_past_what_the_model_reads_at_once(self):
        self.its.encode_prompt_xl = MagicMock(return_value=("p", "n", "pp", "pn"))
        self.its.generate_image(" ".join(["cat"] * 76))
        self.assertEqual(self.its.encode_prompt_xl.call_args.args[2], image_guard.NEGATIVE)
        how = self.pipeline.call_args.kwargs
        self.assertEqual((how["prompt_embeds"], how["negative_prompt_embeds"], how["pooled_prompt_embeds"],
                          how["negative_pooled_prompt_embeds"]), ("p", "n", "pp", "pn"))
        self.assertNotIn("prompt", how)
        self.its.generate_image(" ".join(["cat"] * 75))
        self.assertIn("prompt", self.pipeline.call_args.kwargs)

    def test_the_words_it_is_steered_from_fit_in_one_piece(self):
        """They are read whole only while they fit in the first 75 tokens. A
        word is seldom more than three."""
        self.assertLess(3 * len(image_guard.NEGATIVE.replace(",", " ,").split()), 75)


@patch.object(image_guard, "lacking", lambda: None)
class TestTheCommand(unittest.IsolatedAsyncioTestCase):
    async def test_the_refusal_is_between_him_and_who_asked(self):
        import bot_commands
        interaction = MagicMock()
        interaction.response.send_message = AsyncMock()
        interaction.response.defer = AsyncMock()
        cog = bot_commands.FritzCommands(MagicMock())
        with patch.object(bot_commands, "_render_image") as drawn:
            await cog.gen_slash.callback(cog, interaction, "a nude woman")
        interaction.response.send_message.assert_awaited_once_with(image_guard.REFUSAL, ephemeral=True)
        interaction.response.defer.assert_not_awaited()
        drawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
