import gc
import logging
import os
import threading
from datetime import datetime

from diffusers import AutoPipelineForText2Image
import torch
import xformers  # noqa: F401  — registers optimised attention kernels in PyTorch on import

import image_guard
import ollama_recovery
from quiet_spell import QuietSpell

logger = logging.getLogger(__name__)

output_directory = "output"
method = "cpu"
dtype = torch.float16

cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    method = "cuda"
# Global pipeline instance - loaded once and reused, until a quiet spell
_pipeline = None
# Guards both the lazy load and the generation itself.
#
# The lazy load is the sharper edge: two threads reaching `if _pipeline is None`
# together would each pull ~7 GB of SDXL weights. That race is reachable TODAY,
# before /gen was ever offloaded — generate_image is also an agent tool, and the
# agent already runs in a worker thread, so two concurrent DMs can hit it.
#
# NOT re-entrant: get_pipeline() releases before generate_image re-takes. Do not
# nest them.
_PIPELINE_LOCK = threading.Lock()
# What must be free of the card before a picture, or Ollama is asked to let go
# of its models first: SDXL takes about 8 GB, and Gemma 4 9.5 of what may be 16.
ROOM_BYTES = 9 * 2**30


def _let_go():
    """The pipeline, some 7 GB of RAM, after a quiet spell."""
    global _pipeline
    if _pipeline is not None:
        _pipeline = None
        gc.collect()
        logger.info("The picture model is let go, after a quiet spell")


_quiet = QuietSpell(_PIPELINE_LOCK, _let_go)


def _onto_the_card(pipeline):
    """Move it there for one picture, with room made for it: beside the model
    he thinks with, neither fits on a card of 12 or 16 GB."""
    if torch.cuda.mem_get_info()[0] < ROOM_BYTES:
        try:
            ollama_recovery.make_room("")
        except Exception as e:      # Ollama away, or elsewhere: it may fit yet
            logger.warning("Couldn't have Ollama make room for a picture: %s", type(e).__name__)
    pipeline.to(method)


def _off_the_card(pipeline):
    """And back, once the picture is made or has failed: what he says next
    needs the room. Left there, his model was loaded partly beside the card,
    and each answer took several times as long until he was restarted. So it
    was with one that he was asked something of meanwhile."""
    pipeline.to("cpu", silence_dtype_warnings=True)
    torch.cuda.empty_cache()
    try:
        ollama_recovery.unload_the_split()
    except Exception as e:
        logger.warning("Couldn't look how Ollama has its models after a picture: %s", type(e).__name__)


def get_pipeline():
    """Lazy load and return the global pipeline instance, not on the card yet."""
    global _pipeline
    with _PIPELINE_LOCK:
        if _pipeline is None:
            print("Loading SDXL pipeline (first time only)...")
            _pipeline = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                torch_dtype=dtype,
                variant="fp16",
                use_safetensors=True
            )

            # Enable VAE slicing for better memory efficiency
            _pipeline.enable_vae_slicing()

            # Enable xformers if available for faster attention
            try:
                _pipeline.enable_xformers_memory_efficient_attention()
                print("xformers enabled for faster attention")
            except Exception:
                print("xformers not available, using default attention")

            # Compile UNet for faster inference (PyTorch 2.0+)
            # Note: torch.compile requires triton which doesn't work on Windows
            # Skipping compilation to avoid runtime errors
            # On Linux/Mac with triton installed, you can uncomment this block for 20-30% speedup
            # try:
            #     if hasattr(torch, 'compile') and method == "cuda":
            #         print("Attempting to compile UNet model (one-time cost)...")
            #         _pipeline.unet = torch.compile(_pipeline.unet, mode="default")
            #         print("UNet compiled successfully")
            # except Exception as e:
            #     print(f"torch.compile failed: {type(e).__name__}")

        return _pipeline

def _pieces(tokenizer, words: str, at_least: int = 1) -> list[list[int]]:
    """`words` as the tokens an encoder reads at once, in as many pieces as they
    take: each begun, ended and filled up as the pipeline does with the only
    one it has. With empty ones after them, up to `at_least`."""
    room = tokenizer.model_max_length - 2
    ids = list(tokenizer(words, truncation=False, add_special_tokens=False).input_ids)
    # Of the second tokenizer it is 0.
    fill = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    cut = [ids[i:i + room] for i in range(0, len(ids), room)]
    cut += [[]] * (max(1, at_least) - len(cut))
    return [[tokenizer.bos_token_id, *piece, tokenizer.eos_token_id, *[fill] * (room - len(piece))] for piece in cut]


def encode_prompt_xl(pipeline, prompt, negative_prompt=""):
    """Both prompts as the model takes them (prompt_embeds,
    negative_prompt_embeds and the pooled one of each), read piece by piece
    where one is longer than the 77 tokens read at once. Each has as many
    pieces as the longer one, as the model wants them of one length.

    The pipeline has no part in this, so it is here that nothing is kept to
    learn from: each pass kept some 100 MB on the card otherwise."""
    readers = ((pipeline.tokenizer, pipeline.text_encoder), (pipeline.tokenizer_2, pipeline.text_encoder_2))
    longest = max(len(_pieces(tokenizer, words)) for tokenizer, _ in readers for words in (prompt, negative_prompt))

    def read(words):
        both = []
        for tokenizer, encoder in readers:
            seen = [encoder(torch.tensor([piece], device=pipeline.device), output_hidden_states=True)
                    for piece in _pieces(tokenizer, words, longest)]
            both.append(torch.cat([piece.hidden_states[-2] for piece in seen], dim=1))
        # The whole prompt in one, which only the second encoder makes: of the
        # first piece, where what the picture is of is mostly said.
        return torch.cat(both, dim=-1), seen[0].text_embeds

    with torch.no_grad():
        (said, whole), (against, whole_against) = read(prompt), read(negative_prompt)
    return said, against, whole, whole_against


def fits(pipeline, prompt):
    """Whether the model reads the whole prompt at once, in 77 tokens."""
    tokenizer = pipeline.tokenizer
    return len(tokenizer(prompt, truncation=False).input_ids) <= tokenizer.model_max_length


def generate_image(prompt, negative_prompt="", num_inference_steps=25, guidance_scale=12):
    """
    Generate an image from a text prompt using SDXL.

    Every picture is made through here, /gen's and the agent's: so it is here
    that a plainly adult prompt is refused (image_guard.Refused), before the
    model is loaded for it.

    Args:
        prompt: Text description of the image to generate
        negative_prompt: Things to avoid in the generation, besides what
            image_guard always steers it from (default: "")
        num_inference_steps: Number of denoising steps (default: 25, range: 20-50)
        guidance_scale: How closely to follow the prompt (default: 7.5, range: 5-15)

    Returns:
        Path to the saved image file
    """
    global _pipeline
    image_guard.check(prompt)
    negative_prompt = image_guard.negative(negative_prompt)

    # Get the cached pipeline instance. Takes and RELEASES the lock — the
    # lock is not re-entrant, so it must not still be held below.
    pipeline = get_pipeline()

    # Re-take for the inference itself: two concurrent CUDA graphs on one
    # device thrash VRAM (or OOM) rather than finishing sooner. The cog's
    # asyncio semaphore covers /gen; this also covers the agent-tool path,
    # which has no semaphore.
    with _PIPELINE_LOCK:
        try:
            if cuda_available:
                _onto_the_card(pipeline)
            said = {}
            if fits(pipeline, prompt) and fits(pipeline, negative_prompt):
                # The pipeline's own encoding, of 77 tokens each.
                said = {"prompt": prompt, "negative_prompt": negative_prompt}
            else:
                # Encode the prompt to bypass 77 token limit
                (said["prompt_embeds"], said["negative_prompt_embeds"], said["pooled_prompt_embeds"],
                 said["negative_pooled_prompt_embeds"]) = encode_prompt_xl(pipeline, prompt, negative_prompt)

            image = pipeline(
                **said,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale
            ).images[0]
        except Exception:
            # Read anew for the next: one that failed as it was painted from
            # what it had worked out has a part left in another precision,
            # with which every later one fails.
            _pipeline = None
            raise
        finally:
            _quiet.used()
            if cuda_available:
                _off_the_card(pipeline)
    print("Image generation completed!")
    # Save or display the image
    os.makedirs(output_directory, exist_ok=True)

    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")

    output_file = os.path.join(output_directory, f"generated_image-{timestamp}.png")
    image.save(output_file)
    print(f"Image saved as {output_file}")
    return output_file
