"""image_generator's own work: how it cuts a long prompt up, and when the
picture model is on the graphics card.

torch and diffusers are of the [image] extra, so they are stand-ins here:
torch's tensors are numpy's, and an encoder writes down what it is given.
"""
import contextlib
import importlib
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy

import image_guard

START, END = 900, 901


class _Torch(types.ModuleType):
    """As much of torch as is asked for."""

    float16 = "float16"

    def __init__(self, free=16 * 2**30):
        super().__init__("torch")
        self.keeping = True         # what a pass keeps to learn from
        self.cuda = MagicMock()
        self.cuda.is_available.return_value = True
        self.cuda.mem_get_info.side_effect = lambda: (free, 16 * 2**30)

    @staticmethod
    def tensor(rows, device=None):
        return numpy.array(rows)

    @staticmethod
    def cat(parts, dim):
        return numpy.concatenate(parts, axis=dim)

    @contextlib.contextmanager
    def no_grad(self):
        self.keeping = False
        try:
            yield
        finally:
            self.keeping = True


class _Tokenizer:
    """A word is a token: w7 is 7."""

    model_max_length = 77
    bos_token_id, eos_token_id = START, END

    def __init__(self, fill):
        self.pad_token_id = fill

    def __call__(self, words, truncation=True, add_special_tokens=True):
        assert not truncation
        ids = [int(word.strip("w,")) for word in words.split()]
        return types.SimpleNamespace(input_ids=[START, *ids, END] if add_special_tokens else ids)


class _Encoder:
    """Its last layer but one says each token it was given, `width` times."""

    def __init__(self, torch, width):
        self.torch, self.width, self.read, self.kept = torch, width, [], 0

    def __call__(self, ids, output_hidden_states=False):
        assert output_hidden_states and ids.shape == (1, 77)
        self.read.append(ids[0].tolist())
        self.kept += self.torch.keeping
        layer = numpy.repeat(ids[:, :, None], self.width, axis=2)
        return types.SimpleNamespace(hidden_states=["first", layer, "last"], text_embeds=f"whole {len(self.read)}")


def words(n, first=1):
    return " ".join(f"w{i}" for i in range(first, first + n))


class _Loaded(unittest.TestCase):
    free = 16 * 2**30

    def setUp(self):
        self.torch = _Torch(self.free)
        fakes = {"torch": self.torch, "xformers": types.ModuleType("xformers"),
                 "diffusers": types.ModuleType("diffusers")}
        self.first, self.second = _Encoder(self.torch, 3), _Encoder(self.torch, 5)
        self.pipeline = MagicMock(device="cuda", tokenizer=_Tokenizer(END), tokenizer_2=_Tokenizer(0),
                                  text_encoder=self.first, text_encoder_2=self.second)
        self.reads = fakes["diffusers"].AutoPipelineForText2Image = MagicMock()
        self.reads.from_pretrained.return_value = self.pipeline
        kept = sys.modules.pop("image_generator", None)
        p = patch.dict(sys.modules, fakes)
        p.start()
        self.addCleanup(lambda: (sys.modules.pop("image_generator", None),
                                 kept and sys.modules.__setitem__("image_generator", kept)))
        self.addCleanup(p.stop)
        with patch("builtins.print"):
            self.its = importlib.import_module("image_generator")
        p = patch("builtins.print")
        p.start()
        self.addCleanup(p.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.its.output_directory = folder.name
        self.room, self.split = MagicMock(), MagicMock()
        p = patch.multiple(self.its.ollama_recovery, make_room=self.room, unload_the_split=self.split)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(lambda: self.its._quiet._timer and self.its._quiet._timer.cancel())


class ALongPrompt(_Loaded):
    def test_each_piece_is_begun_ended_and_filled_as_a_whole_one_is(self):
        self.its.encode_prompt_xl(self.pipeline, words(100), "w500 w501")
        for encoder, fill in ((self.first, END), (self.second, 0)):
            self.assertEqual(encoder.read[0], [START, *range(1, 76), END])
            self.assertEqual(encoder.read[1], [START, *range(76, 101), END, *[fill] * 50])
            self.assertEqual(encoder.read[2], [START, 500, 501, END, *[fill] * 73])
            self.assertEqual(encoder.read[3], [START, END, *[fill] * 75], "of one length with the prompt")
            self.assertEqual(len(encoder.read), 4)

    def test_no_pass_keeps_what_it_would_learn_from(self):
        self.its.encode_prompt_xl(self.pipeline, words(200), "w500")
        self.assertEqual((self.first.kept, self.second.kept), (0, 0))
        self.assertEqual(len(self.second.read), 6, "three pieces of each: there were some 200 passes")

    def test_what_comes_of_it(self):
        said, against, whole, whole_against = self.its.encode_prompt_xl(self.pipeline, words(80), "w500")
        self.assertEqual(said.shape, (1, 2 * 77, 3 + 5), "both encoders', one beside the other")
        self.assertEqual(against.shape, said.shape)
        self.assertEqual(said[0, 78].tolist(), [76] * 8, "the second piece after the first")
        self.assertEqual(against[0, 1].tolist(), [500] * 8)
        # Of each prompt's first piece, and the second encoder's.
        self.assertEqual((whole, whole_against), ("whole 1", "whole 3"))

    def test_the_longer_of_the_two_says_how_many(self):
        said, against, *_ = self.its.encode_prompt_xl(self.pipeline, "w1", words(80))
        self.assertEqual((said.shape, against.shape), ((1, 154, 8), (1, 154, 8)))
        self.assertEqual(against[0, 78].tolist(), [76] * 8)

    def test_one_that_just_fits_is_one_piece(self):
        tokenizer = self.pipeline.tokenizer
        self.assertEqual([len(self.its._pieces(tokenizer, words(n))) for n in (0, 1, 75, 76, 150, 151)],
                         [1, 1, 1, 2, 2, 3])
        self.assertEqual({len(piece) for piece in self.its._pieces(tokenizer, words(151), 5)}, {77})
        self.assertEqual(len(self.its._pieces(tokenizer, words(151), 5)), 5)
        tokenizer.pad_token_id = None
        self.assertEqual(self.its._pieces(tokenizer, "")[0], [START, *[END] * 76])

    def test_a_long_one_to_be_steered_from_is_read_whole_too(self):
        with patch.object(image_guard, "NEGATIVE", "w1"):
            self.its.generate_image("w7", words(80))
        how = self.pipeline.call_args.kwargs
        self.assertEqual(how["negative_prompt_embeds"].shape, (1, 154, 8))
        self.assertNotIn("prompt", how)


@patch.object(image_guard, "NEGATIVE", "w1")
class TheCard(_Loaded):
    def moves(self):
        return [c.args[0] for c in self.pipeline.to.call_args_list]

    def test_it_is_there_for_the_picture_alone(self):
        self.pipeline.side_effect = lambda **how: (self.assertEqual(self.moves()[-1], "cuda"), MagicMock())[1]
        self.its.generate_image("w7")
        self.assertEqual(self.moves(), ["cuda", "cpu"])
        self.torch.cuda.empty_cache.assert_called_once_with()
        self.its.generate_image("w7")
        self.assertEqual(self.moves(), ["cuda", "cpu"] * 2)
        self.reads.from_pretrained.assert_called_once()

    def test_one_that_fails_leaves_the_card_too(self):
        self.pipeline.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaises(RuntimeError):
            self.its.generate_image("w7")
        self.assertEqual(self.moves(), ["cuda", "cpu"])

    def test_one_that_fails_has_the_next_read_it_anew(self):
        """diffusers paints in another precision than the rest is worked out
        in, and puts it back only where the painting went well."""
        self.pipeline.side_effect = [RuntimeError("CUDA out of memory"), MagicMock()]
        with self.assertRaises(RuntimeError):
            self.its.generate_image("w7")
        self.its.generate_image("w7")
        self.assertEqual(self.reads.from_pretrained.call_count, 2)

    def test_what_he_was_asked_meanwhile_doesnt_leave_him_slow(self):
        """His model was loaded then beside a card that was full."""
        self.split.side_effect = lambda: self.assertEqual(self.moves(), ["cuda", "cpu"], "once there is room")
        self.its.generate_image("w7")
        self.split.assert_called_once_with()
        self.split.side_effect = ConnectionError("refused")
        with self.assertLogs(self.its.logger, "WARNING"):
            self.assertTrue(self.its.generate_image("w7"))

    def test_with_room_on_the_card_his_models_stay(self):
        self.its.generate_image("w7")
        self.room.assert_not_called()

    def test_without_a_card_nothing_is_moved(self):
        with patch.object(self.its, "cuda_available", False), patch.object(self.its, "method", "cpu"):
            self.its.generate_image("w7")
        self.assertEqual(self.moves(), [])
        self.torch.cuda.mem_get_info.assert_not_called()
        self.split.assert_not_called()

    def test_after_a_quiet_spell_it_is_let_go_and_read_again(self):
        self.its.generate_image("w7")
        self.assertIs(self.its._pipeline, self.pipeline)
        timer = self.its._quiet._timer
        self.assertEqual((timer.interval, timer.daemon), (600.0, True))
        with patch.object(self.its._quiet, "_quiet_s", 0.0), self.assertLogs(self.its.logger, "INFO"):
            self.its._quiet._look()
        self.assertIsNone(self.its._pipeline)
        self.its.generate_image("w7")
        self.assertEqual(self.reads.from_pretrained.call_count, 2)

    def test_not_while_a_picture_is_made(self):
        looked = threading.Event()

        def draw(**how):
            threading.Thread(target=lambda: (self.its._quiet._look(), looked.set()), daemon=True).start()
            self.assertFalse(looked.wait(0.2), "it waits for the picture")
            return MagicMock()

        self.pipeline.side_effect = draw
        self.its.generate_image("w7")
        self.assertTrue(looked.wait(5))
        self.assertIsNotNone(self.its._pipeline, "just used")


@patch.object(image_guard, "NEGATIVE", "w1")
class AFullCard(_Loaded):
    free = 6 * 2**30

    def test_ollama_lets_go_of_all_it_has_first(self):
        self.room.side_effect = lambda keep: self.pipeline.to.assert_not_called()
        self.its.generate_image("w7")
        self.room.assert_called_once_with("")

    def test_where_ollama_cant_he_tries_all_the_same(self):
        self.room.side_effect = ConnectionError("refused")
        with self.assertLogs(self.its.logger, "WARNING"):
            self.its.generate_image("w7")
        self.pipeline.assert_called_once()


if __name__ == "__main__":
    unittest.main()
