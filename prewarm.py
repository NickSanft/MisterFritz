"""Pre-warm Ollama models so the first user request doesn't pay the cold-load tax,
and let go of the ones he pinned as he stops (let_go).

Asks each model a message needs for one token in a background thread: the one
left loaded over his own prompt and nothing before it, which the first message
then finds read (mister_fritz.read_his_prompt), or else over a long one that
says nothing (WARM_CHAT), and the embedder over a few sentences, so that its
runner has done its first large batch too. A model that only looks at pictures
isn't loaded: the first picture does that.
An Ollama that isn't there is waited for, and models he pins are loaded again
once it has been away (Warming): it often updates itself as the PC starts, and
comes back with none.
What Ollama itself says against loading one is said in his log, and of a model
it hasn't got, how to make it. Any other failure is silent, as the first real
request will meet it too.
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

# How often he looks whether Ollama is there: while he waits for it, and once
# his models are loaded. An absence that falls between two looks isn't
# noticed; an update of Ollama's took 80 s (25 December 2026).
AWAY_LOOK_S = 10.0
LOOK_S = 30.0
LOOK_TIMEOUT_S = 5.0
# How long a load may take, on a PC without a graphics card too. An Ollama on
# another one can be gone without a word, and would be waited for for good.
LOAD_TIMEOUT_S = 600.0
# How many times running Ollama may go away while he loads them, before he
# leaves it alone: one of them may be what ends it.
TRIES = 3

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
# What he thinks with, where Ollama loaded it for less at once than he counts
# on (_mind_its_context), and for how many tokens. The admin panel says it too.
small: dict[str, int] = {}
# Set as his process ends: what is loaded after that, nobody lets go of.
_ending = threading.Event()


def _is_away(error: Optional[Exception]) -> bool:
    """Whether `error` is of an Ollama that isn't there, or went away while
    it was being asked. One that is only slow is there."""
    import httpx
    return isinstance(error, (httpx.NetworkError, httpx.ConnectTimeout, httpx.RemoteProtocolError, ConnectionError))


def _prewarm_one(client, model: str, keep_alive: Union[str, int], prompt: Optional[str] = ".") -> Optional[Exception]:
    """Ask for one token over `prompt`, which loads the model into
    Ollama's resident set, once more if Ollama's runner for it crashes
    (ollama_recovery). Without a prompt it is loaded, or kept if it is, and
    asked nothing. What went wrong, if anything did."""
    try:
        from ollama_recovery import call_with_recovery
        if prompt is None:
            # A generate with no prompt is Ollama's load; or its unload, where
            # nothing is to be kept (0): what it is asked first loads it then.
            did = call_with_recovery(model, client.generate, model=model, keep_alive=keep_alive)
            if getattr(did, "done_reason", None) == "unload":
                return None
        else:
            call_with_recovery(
                model,
                client.chat,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"num_predict": 1},
                keep_alive=keep_alive,
            )
        logger.info("Pre-warmed Ollama model: %s", model)
        return None
    except Exception as e:
        if not _said_missing(model, e):
            _say_not_loaded(model, e)
        return e


def _mind_its_context(client, model: str) -> None:
    """Have his log say it if `model`, what he thinks with, was loaded just
    now for less at once than he counts on (MODEL_CONTEXT). One without num_ctx
    set on it gets what Ollama likes, 4,096 tokens on most graphics cards: his
    character and tools are more than that, and Ollama drops what doesn't fit
    without a word. What is quick is only given small jobs."""
    import fritz_utils
    from ollama_recovery import _base_name
    small.pop(model, None)
    try:
        holds = next((getattr(m, "context_length", None) for m in client.ps().models
                      if _base_name(m.model) == _base_name(model)), None)
    except Exception as e:
        logger.debug("Could not ask what %s was loaded for (non-fatal): %s", model, e)
        return
    if not isinstance(holds, int) or not 0 < holds < fritz_utils.MODEL_CONTEXT:
        return
    small[model] = holds
    logger.warning("%s was loaded for %s tokens at once, and he counts on %s: what doesn't fit is dropped, somebody's "
                   "question with it. README > Troubleshooting says how to set num_ctx on the model.",
                   model, f"{holds:,}", f"{fritz_utils.MODEL_CONTEXT:,}")


def _crashes() -> int:
    """How often a runner of Ollama's has crashed since he started."""
    from observability import METRICS
    return METRICS.snapshot()["counters"].get("ollama_runner_crash", 0)


def _say_not_loaded(model: str, e: Exception) -> None:
    """Have his log say it, if Ollama itself said why `model` couldn't be
    loaded. Of an Ollama that went away or never answered, the thread says so
    (Warming), and loads them again."""
    import ollama_recovery
    if getattr(e, "status_code", None) is None:
        logger.debug("Pre-warm of %s failed (non-fatal): %s", model, e)
        return
    logger.warning("Ollama could not load %s ahead (%s): it is loaded once it is needed.", model,
                   ollama_recovery.what_it_said(e))


def _said_missing(model: str, e: Exception) -> bool:
    """Whether `e` is Ollama's that it hasn't got `model`, which is then said.
    Named but never made: since Gemma 4 became his default (plan 18, M9),
    settings that name no models ask for gemma4-fritz."""
    if getattr(e, "status_code", None) != 404:
        return False
    logger.warning("Ollama has no model %r: make it, as README > Prerequisites says, or name one it "
                   "has (THINKING_OLLAMA_MODEL, FAST_OLLAMA_MODEL, VISION_MODEL, EMBEDDING_MODEL)", model)
    return True


def _look_for(client, model: str) -> None:
    """Ask Ollama about `model`, which loads nothing, to say so at the start
    if it hasn't got it, and not only once somebody sends a picture."""
    try:
        client.show(model)
    except Exception as e:
        if not _said_missing(model, e):
            logger.debug("Could not ask after %s (non-fatal): %s", model, e)


def _prewarm_embedding(client, model: str, keep_alive: Union[str, int]) -> Optional[Exception]:
    """Embed WARM_EMBED through /api/embed, the endpoint memory searches
    use (langchain_ollama's OllamaEmbeddings). What went wrong, if anything
    did."""
    try:
        client.embed(model=model, input=WARM_EMBED, keep_alive=keep_alive)
        logger.info("Pre-warmed Ollama embedding model: %s", model)
        return None
    except Exception as e:
        if not _said_missing(model, e):
            _say_not_loaded(model, e)
        return e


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


class Warming(threading.Thread):
    """Loads his models (prewarm_models has what is what): at his start, or
    once Ollama is there, and again whenever it has been away, if he pins
    them. Where he doesn't, they are only loaded once: they may well not have
    been loaded as it went."""

    def __init__(self, chat_models: list[str], embedding_models: list[str], as_needed: list[str],
                 keep_alive: Union[str, int], read_prompt: Optional[Callable[[], object]]) -> None:
        super().__init__(name="ollama-prewarm", daemon=True)
        self._chat_models, self._embedding_models, self._as_needed = chat_models, embedding_models, as_needed
        # The last is the one left loaded (configured_models), and the one
        # asked over a long prompt: the others give way to it.
        self._left = chat_models[-1] if chat_models else None
        self._keep_alive, self._read_prompt = keep_alive, read_prompt
        self._client = None
        self._cold = True

    def loading(self) -> bool:
        """Whether they are still to be loaded, or being loaded: a message is
        answered slowly, if at all."""
        return self._cold and self.is_alive()

    def run(self) -> None:
        try:
            self._keep_them_loaded()
        except Exception as e:
            logger.debug("Pre-warm thread aborted (non-fatal): %s", e)

    def _keep_them_loaded(self) -> None:
        from ollama_recovery import _base_name
        once = said = False
        tries = 0
        while True:
            loaded = self._loaded()
            if loaded is None:
                self._cold = True
                if not said:
                    logger.info("Ollama can't be reached: his models are loaded once it is there.")
                    said = True
            elif self._cold:
                # Still there after all, it was only slow to say so; or
                # somebody's message was sooner.
                if (once and _base_name(self._left) in loaded) or self._load():
                    self._cold = said = False
                    once, tries = True, 0
                else:
                    tries += 1
                    if tries == TRIES:
                        logger.warning("Ollama went away, or never answered, %d times while it loaded his models: the next message loads them.", TRIES)
                        return
            if not self._cold and not _pins(self._keep_alive):
                return
            if _ending.wait(AWAY_LOOK_S if self._cold else LOOK_S):
                return

    def _loaded(self) -> Optional[set[str]]:
        """What Ollama has loaded, or None where it isn't there."""
        try:
            from ollama_recovery import _base_name
            if self._client is None:
                import fritz_utils
                import ollama
                self._client = ollama.Client(host=fritz_utils.OLLAMA_HOST, timeout=LOOK_TIMEOUT_S)
            return {_base_name(m.model) for m in self._client.ps().models}
        except Exception as e:
            # An error of its own is an answer, but not one of whatever
            # stands in front of it (as discord_status has it).
            return set() if getattr(e, "status_code", 500) < 500 else None

    def _load(self) -> bool:
        """Load them. False if Ollama went away meanwhile, never answered, or he
        ends; anything else that goes wrong would again."""
        import fritz_utils
        import httpx
        import ollama
        client = ollama.Client(host=fritz_utils.OLLAMA_HOST, timeout=httpx.Timeout(LOAD_TIMEOUT_S, connect=LOOK_TIMEOUT_S))
        wrong: dict[str, Optional[Exception]] = {}

        def goes_on(ask: Callable[..., Optional[Exception]], model: str, *more: Optional[str]) -> bool:
            """Ask it, and whether there is any use in asking for the next."""
            if _ending.is_set():
                return False
            wrong[model] = ask(client, model, self._keep_alive, *more)
            # One that took LOAD_TIMEOUT_S may have gone without a word.
            return not (_is_away(wrong[model]) or isinstance(wrong[model], httpx.ReadTimeout))

        # The one that reads his prompt is asked nothing before it. After a
        # restart it often has that very prompt read still, and a question
        # unlike it has Ollama put it by first: 500 MB off the graphics card,
        # over which the driver failed nine times, after a long standby each
        # time (ollama_recovery).
        first = WARM_CHAT if self._read_prompt is None else None
        for m in self._chat_models:
            if not goes_on(_prewarm_one, m, first if m == self._left else "."):
                return False
            if wrong[m] is None and m == self._left:
                _mind_its_context(client, m)
        for m in self._embedding_models:
            if not goes_on(_prewarm_embedding, m):
                return False
        for m in self._as_needed:
            _look_for(client, m)
        if self._read_prompt is not None and self._left and wrong[self._left] is None:
            if _ending.is_set():
                return False
            crashed = _crashes()
            try:
                self._read_prompt()
            except Exception as e:
                if _is_away(e):
                    return False
                logger.info("His prompt could not be read ahead (%s): the first message has it read.", type(e).__name__)
                if not goes_on(_prewarm_one, self._left, WARM_CHAT):
                    return False
            # A crash over it has the others unloaded, by Ollama or to make
            # room (ollama_recovery).
            for m in self._embedding_models if _crashes() != crashed else ():
                if wrong[m] is None and not goes_on(_prewarm_embedding, m):
                    return False
        # As it stops, it may still say that a model couldn't be loaded.
        return all(e is None for e in wrong.values()) or self._loaded() is not None


def prewarm_models(
    chat_models: Iterable[str],
    embedding_models: Iterable[str] = (),
    keep_alive: Union[str, int, None] = None,
    read_prompt: Optional[Callable[[], object]] = None,
    as_needed: Iterable[Optional[str]] = (),
) -> Warming:
    """Pre-warm a set of Ollama models in a background daemon thread, in the
    order given, and keep them so (Warming). Those `as_needed` are not loaded,
    only looked for, and not one that is warmed as well.

    `read_prompt` has the last chat model, the one left loaded, read his own
    prompt (mister_fritz.read_his_prompt). It comes after the embedder, as it
    may wait for a tool of his to load. Without it, or should it fail, that
    model is asked over WARM_CHAT.

    Returns the thread, which says whether it is at it (loading).
    """
    chat_models = _once_each(chat_models)
    # Not `keep_alive or "5m"`: 0 (unload at once) is a setting, not a gap.
    t = Warming(chat_models, _once_each(embedding_models), [m for m in _once_each(as_needed) if m not in chat_models],
                "5m" if keep_alive is None else keep_alive, read_prompt)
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
    atexit.register(_at_the_end)


def _at_the_end() -> None:
    _ending.set()
    let_go()
