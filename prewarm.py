"""Pre-warm Ollama models so the first user request doesn't pay the cold-load tax,
and let go of the ones he pinned as he stops (let_go).

Asks each model a message needs for one token in a background thread: the one
left loaded over his own prompt, which the first message then finds read
(mister_fritz.read_his_prompt), or else over a long one that says nothing
(WARM_CHAT), and the embedder over a few sentences, so that its runner has
done its first large batch too. A model that only looks at pictures isn't
loaded: the first picture does that.
Silent on failure — if Ollama is unreachable we'll find out at first real
request, no need to alarm anyone at startup — but for a model Ollama hasn't
got, which is said, with how to make it.
"""
from __future__ import annotations

import atexit
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, Optional, Union

logger = logging.getLogger(__name__)

# What a warm-up is asked over. A runner takes long over its first batch of
# many tokens, once: Gemma 4 on an RTX 5080 Laptop GPU took 16.8 s over its
# first 1,024 tokens, then 0.3 s over each 1,024 after (Ollama's llama-server,
# 19 December 2026). A warm-up of one word never ran a batch that large, so
# the first turn after a restart paid it, and the first memory search paid
# it in the embedder (21 tokens in 6.8 s, then about 1 s). The chat text is
# over one whole batch (about 1,500 tokens); the embedder's is well under
# its 512.
_SENTENCE = "The study is quiet, the fire is low, and the clock keeps its own time. "
WARM_CHAT = _SENTENCE * 100
WARM_EMBED = _SENTENCE * 10

# How much longer Ollama keeps a model he pinned, once he has stopped: long
# enough that a restart finds it loaded.
KEPT_AFTER_HIM = "5m"
# For each thing asked of Ollama as he stops, and for all of them: the desktop
# app ends his brain ten seconds after it asked it to stop.
LET_GO_EACH_S = 2.0
LET_GO_ALL_S = 5.0
# Pinned, to Ollama, is "gone in 292 years"; nobody keeps a model a whole year
# by asking for it.
_PINNED = timedelta(days=365)


def _prewarm_one(client, model: str, keep_alive: Union[str, int], prompt: str = ".") -> bool:
    """Ask for one token over `prompt`, which loads the model into
    Ollama's resident set, once more if Ollama's runner crashes loading
    it (ollama_recovery). Whether that went well."""
    try:
        from ollama_recovery import call_with_recovery
        call_with_recovery(
            model,
            client.chat,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 1},
            keep_alive=keep_alive,
        )
        logger.info("Pre-warmed Ollama model: %s", model)
        return True
    except Exception as e:
        if not _said_missing(model, e):
            # Don't alarm on startup — the first real request will surface the issue.
            logger.debug("Pre-warm of %s failed (non-fatal): %s", model, e)
        return False


def _said_missing(model: str, e: Exception) -> bool:
    """Whether `e` is Ollama's that it hasn't got `model`, which is then said.
    Named but never made: since Gemma 4 became his default (plan 18, M9),
    settings that name no models ask for gemma4-fritz."""
    if getattr(e, "status_code", None) != 404:
        return False
    logger.warning("Ollama has no model %r: make it, as README > Prerequisites says, or name one it "
                   "has (THINKING_OLLAMA_MODEL, FAST_OLLAMA_MODEL, VISION_MODEL)", model)
    return True


def _look_for(client, model: str) -> None:
    """Ask Ollama about `model`, which loads nothing, to say so at the start
    if it hasn't got it, and not only once somebody sends a picture."""
    try:
        client.show(model)
    except Exception as e:
        if not _said_missing(model, e):
            logger.debug("Could not ask after %s (non-fatal): %s", model, e)


def _prewarm_embedding(model: str, keep_alive: Union[str, int]) -> None:
    """Embed WARM_EMBED through /api/embed, the endpoint memory searches
    use (langchain_ollama's OllamaEmbeddings)."""
    try:
        import ollama
        ollama.embed(model=model, input=WARM_EMBED, keep_alive=keep_alive)
        logger.info("Pre-warmed Ollama embedding model: %s", model)
    except Exception as e:
        logger.debug("Pre-warm of embedding %s failed (non-fatal): %s", model, e)


def configured_models() -> dict:
    """His models, as every entry point has them warmed: keyword arguments for
    prewarm_models. let_go goes by them too, so each of his is among them.

    What a message needs is loaded: the thinking model and the fast one (one
    alone where Gemma 4 does it all, as it does by default) and the embedder.
    The vision model, where it is another, is only looked for: the first
    picture loads it (llava, in some four seconds). Loaded at every start, it
    took 8 GB of the graphics card from the others for a picture that might
    never come, or was thrown out again by the thinking model at once
    (plan 26, E4). One definition, so that main_discord and main_local cannot
    drift apart. fritz_utils is imported here, not at module scope, to keep
    this module cheap to import.

    The thinking model is warmed LAST of the chat models. On a GPU too small
    for both, each load evicts the one before, so the last one warmed is the
    one left loaded, and that should be the model every turn needs. The
    embedder comes after it: it is small and loads beside it.
    """
    import fritz_utils
    return {
        "chat_models": (fritz_utils.FAST_OLLAMA_MODEL, fritz_utils.THINKING_OLLAMA_MODEL),
        "embedding_models": (fritz_utils.EMBEDDING_MODEL,),
        "as_needed": (fritz_utils.VISION_MODEL,),
        "keep_alive": fritz_utils.OLLAMA_KEEP_ALIVE,
    }


def _once_each(models: Iterable[Optional[str]]) -> list[str]:
    """The named models in order, each once: the same model in two roles
    (FAST_OLLAMA_MODEL=gpt-oss, say) is warmed once, at its LAST place, so
    the order's meaning (last warmed, left loaded) holds."""
    named = [m for m in models if m]
    return [m for i, m in enumerate(named) if m not in named[i + 1:]]


def prewarm_models(
    chat_models: Iterable[str],
    embedding_models: Iterable[str] = (),
    keep_alive: Union[str, int, None] = None,
    read_prompt: Optional[Callable[[], object]] = None,
    as_needed: Iterable[Optional[str]] = (),
) -> threading.Thread:
    """Pre-warm a set of Ollama models in a background daemon thread, in the
    order given. Those `as_needed` are not loaded, only looked for, and not
    one that is warmed as well.

    `read_prompt` has the last chat model, the one left loaded, read his own
    prompt (mister_fritz.read_his_prompt). It comes after the embedder, as it
    may wait for a tool of his to load. Without it, or should it fail, that
    model is asked over WARM_CHAT.

    Returns the thread so callers can join() in tests; production paths
    should just fire-and-forget.
    """
    chat_models = _once_each(chat_models)
    embedding_models = _once_each(embedding_models)
    as_needed = [m for m in _once_each(as_needed) if m not in chat_models]
    # Not `keep_alive or "5m"`: 0 (unload at once) is a setting, not a gap.
    ka = "5m" if keep_alive is None else keep_alive

    def _run() -> None:
        try:
            import ollama
            client = ollama
            # The last is the one left loaded (configured_models), and the
            # one asked over a long prompt: the others give way to it.
            left = chat_models[-1] if chat_models else None
            ready = False
            for m in chat_models:
                ready = _prewarm_one(client, m, ka, WARM_CHAT if m == left and read_prompt is None else ".")
            for m in embedding_models:
                _prewarm_embedding(m, ka)
            for m in as_needed:
                _look_for(client, m)
            if ready and read_prompt is not None:
                try:
                    read_prompt()
                except Exception as e:
                    logger.info("His prompt could not be read ahead (%s): the first message has it read.", type(e).__name__)
                    _prewarm_one(client, left, ka, WARM_CHAT)
        except Exception as e:
            logger.debug("Pre-warm thread aborted (non-fatal): %s", e)

    t = threading.Thread(target=_run, name="ollama-prewarm", daemon=True)
    t.start()
    return t


def _pins(keep_alive: Union[str, int]) -> bool:
    """Whether OLLAMA_KEEP_ALIVE keeps a model for good: to Ollama, any
    length of time below nothing does (-1, "-1m")."""
    return keep_alive < 0 if isinstance(keep_alive, int) else keep_alive.startswith("-")


def let_go(client=None) -> list[str]:
    """Have Ollama keep the models he pinned KEPT_AFTER_HIM longer and no
    more, and return their names. Pinned means "while he runs": they are 10 GB
    of a graphics card and more of the PC's RAM, which stayed taken until
    Ollama itself was quit.

    Only his own (configured_models), only where he pins them, and only one
    that is loaded and still pinned: asking for one that isn't would load it,
    and one that somebody else has given a time keeps it. Another program
    that uses the same model pins it again as it next asks for something.
    Never raises, and gives up on an Ollama that is slow to answer.
    """
    his = configured_models()
    if not _pins(his["keep_alive"]):
        return []
    from ollama_recovery import _base_name
    embedders = {_base_name(m) for m in his["embedding_models"]}
    names = embedders | {_base_name(m) for m in (*his["chat_models"], *his["as_needed"])}
    gone: list[str] = []
    until = time.monotonic() + LET_GO_ALL_S

    def failed(what: str, e: Exception) -> None:
        logger.info("Ollama could not be asked to let go of %s (%s): it keeps what he pinned until it is quit.",
                    what, type(e).__name__)

    try:
        if client is None:
            import fritz_utils
            import ollama
            client = ollama.Client(host=fritz_utils.OLLAMA_HOST, timeout=LET_GO_EACH_S)
        pinned = [(m.model, _base_name(m.model)) for m in client.ps().models
                  if m.model and m.expires_at and m.expires_at - datetime.now(timezone.utc) >= _PINNED]
    except Exception as e:
        failed("his models", e)
        return gone
    for model, name in pinned:
        if name not in names:
            continue
        if time.monotonic() > until:
            break
        try:
            # Neither has anything to read, so neither model does any work.
            if name in embedders:
                client.embed(model=model, input="", keep_alive=KEPT_AFTER_HIM)
            else:
                client.generate(model=model, keep_alive=KEPT_AFTER_HIM)
        except Exception as e:
            # One he is still loading answers once it is loaded, which is too
            # late here. The others don't wait for it.
            failed(name, e)
            continue
        gone.append(name)
    if gone:
        logger.info("Ollama lets go of %s in %s, unless something asks for it first.", ", ".join(gone), KEPT_AFTER_HIM)
    return gone


def let_go_at_the_end() -> None:
    """Have let_go run as the process ends, however it stops but for being
    killed. As it ends, and not as it is asked to: by then a turn that was
    under way has finished (Python waits for its worker threads first), and
    would otherwise have pinned the model again."""
    atexit.register(let_go)
