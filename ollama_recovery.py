"""Recovering when Ollama's model runner crashes: as it loads a model, or, with
one loaded already, as it is asked.

As it loads: seen with Ollama 0.40.16 (its CUDA 13 runner) on an RTX 5080 Laptop GPU,
driver 621.14: loading gpt-oss while any other model's runner is alive kills
the new runner before it answers. Ollama returns HTTP 500 "llama-server process
has terminated: exit status 0xc0000409", and its server.log says "CUDA error:
shared object initialization failed". Measured by loading gpt-oss from cold
ten times in each case:

- nothing else loaded: 10 of 10 loads worked;
- the embedder loaded beside it: 5 of 10;
- a CPU-only model loaded beside it: 3 of 10 (its runner still holds the GPU);
- Ollama's CUDA 12 runner instead: 1 of 15, even alone.

Every other model loaded fine every time. Before this module, each such crash
was a turn that failed ("I'm afraid that did not go to plan"), and it happened
on most reloads of the thinking model: the fast model or the vision model
evicting it on a 16 GB GPU, or every model unloading after OLLAMA_KEEP_ALIVE.

The crash comes before the first token, so the request can safely be made
again. What makes the second try work is the finding above: unload every other
model first, so the one asked for loads alone. One retry only: if it fails
again, the error is the caller's, as before.

As it is asked: seen nine times on 26 and 27 December 2026, with Ollama 0.40.26
on the same card (driver 621.47), at restarts of the brain's, each after 34
minutes or more of the PC's standby: HTTP 500 "model runner has unexpectedly
stopped ... CUDA error: out of memory". It wasn't memory. The warm-up asked the
loaded gemma4-fritz over one word, for which llama-server first copied what it
had read before (some 500 MB) off the card, and Windows logged an error of the
graphics driver's (nvlddmkm, 153) a second or so before each. Why it began
that day isn't known. The warm-up asks no such word before his prompt any more
(prewarm). That copy is still made for a question unlike the one before it, his
prompt after a very long conversation among them. Ollama drops the dead runner
by itself and loads the model anew for the second try. The others are unloaded
first where it says that it was memory. Whoever waited for the same runner is
told in other words that it is gone, and asks again too. Only before the first word has reached the caller, here as well: of a
streamed answer that has begun, the error is a line of it, and no 500.

And saying why he can't think at all (CannotThink): Ollama isn't there, or it
hasn't the model.
"""
from __future__ import annotations

import contextlib
import logging
import re
import time
from typing import Any, Callable, TypeVar

import httpx
import ollama
from langchain_ollama import ChatOllama, OllamaEmbeddings

import fritz_utils
import lifeline
from observability import METRICS

logger = logging.getLogger(__name__)

T = TypeVar("T")

# What Ollama says when the runner it started for a model died as it loaded.
RUNNER_CRASH = "llama-server process has terminated"
# ...and when one that was loaded died as it was asked: before it answered at
# all, and once it had begun to, of which an answer not streamed, or whose
# first words Ollama still held back, is a 500 as well (llm/llama_server.go).
RUNNER_STOPPED = ("model runner has unexpectedly stopped", "an error was encountered while running the model")
# ...and to one that waited for it meanwhile, as Ollama has a runner answer one
# at a time, and first looks whether it is alive (getServerStatus): its process
# gone, or nobody at its port, in Windows' words and in the others'. Nothing
# was asked of the model yet.
RUNNER_GONE = ("llama-server process no longer running", "health resp: ", "connection refused")
# What the first goes on with, before anything of this crash.
_LOOK_IN_THE_LOG = (", this may be due to resource limitations or an internal error, check ollama server logs for "
                    "details")
# ...and, after it, what llama.cpp's loader says when the model itself can't be
# loaded (an unknown architecture, a corrupt file): that fails every time, and
# unloading the other models for it would only make them load again.
LOADER_FAILED = "error loading model"
# In what the runner said last, whichever crash it was.
OUT_OF_MEMORY = "out of memory"
# How long make_room waits for the models it unloaded to leave, and how long
# any one of its requests to Ollama may take.
UNLOAD_WAIT_S = 15.0
REQUEST_TIMEOUT_S = 10.0


def is_runner_crash(error: BaseException) -> bool:
    """Whether `error` is Ollama reporting that a model's runner died, as it
    loaded or as it was asked, before any word of the answer came, for a
    reason another try might not meet."""
    if not (isinstance(error, ollama.ResponseError) and error.status_code == 500):
        return False
    text = str(error.error)
    crashes = (RUNNER_CRASH, *RUNNER_STOPPED, *RUNNER_GONE)
    return any(said in text for said in crashes) and LOADER_FAILED not in text.lower()


def what_it_said(error: BaseException) -> str:
    """Of an error of Ollama's, for the log: its beginning, without the
    sentence it puts before what happened."""
    return str(getattr(error, "error", error)).replace(_LOOK_IN_THE_LOG, "")[:160]


def _base_name(model: str | None) -> str:
    """"gpt-oss" for "gpt-oss:latest": Ollama names a model with its tag."""
    name = (model or "").strip()
    return name[: -len(":latest")] if name.endswith(":latest") else name


def _client() -> ollama.Client:
    # A timeout of its own: recovery must not hold a turn longer than it
    # saves, as OLLAMA_TIMEOUT would let it.
    return ollama.Client(host=fritz_utils.OLLAMA_HOST, timeout=REQUEST_TIMEOUT_S)


def make_room(model: str, client: Any = None, wait_s: float = UNLOAD_WAIT_S) -> list[str]:
    """Unload every loaded model but `model`, and wait until they have gone
    (the wait bounded by `wait_s`, each request by REQUEST_TIMEOUT_S).
    Returns the names unloaded."""
    client = client or _client()
    keep = _base_name(model)
    others = [m.model for m in client.ps().models if m.model and _base_name(m.model) != keep]
    for name in others:
        try:
            # A generate with no prompt and keep_alive 0 is Ollama's unload.
            client.generate(model=name, keep_alive=0)
        except Exception as e:  # noqa: BLE001 - recovery is best effort
            logger.warning("Couldn't unload %s to make room for %s: %s", name, model, e)
    deadline = time.monotonic() + wait_s
    while others and time.monotonic() < deadline:
        loaded = {m.model for m in client.ps().models}
        if not loaded.intersection(others):
            break
        time.sleep(0.25)
    return others


def unload_the_split(client: Any = None) -> list[str]:
    """Unload each model that was loaded, whole or in part, beside a card that
    was full then: Ollama never moves one there later, and it answers several
    times as slowly. One that is answering goes once it has. The names."""
    client = client or _client()
    split = [m.model for m in client.ps().models if m.model and (m.size_vram or 0) < (m.size or 0)]
    for name in split:
        client.generate(model=name, keep_alive=0)
    return split


def recover(model: str, error: BaseException, client: Any = None) -> None:
    """Log the crash and, where the other models may be why, make room for
    `model`, before the one retry."""
    METRICS.increment("ollama_runner_crash")
    text = str(getattr(error, "error", error))
    loading = RUNNER_CRASH in text
    unloaded: list[str] = []
    if loading or OUT_OF_MEMORY in text.lower():
        try:
            unloaded = make_room(model, client)
        except Exception as e:  # noqa: BLE001 - the retry may still work
            logger.warning("Couldn't list Ollama's models to make room for %s: %s", model, e)
    logger.warning(
        "Ollama's runner for %s crashed as it %s (%s). Unloaded %s and asking again%s.",
        model, "loaded" if loading else "was asked", what_it_said(error), ", ".join(unloaded) or "nothing",
        ": on some GPUs Ollama can't load gpt-oss beside another model" if loading else "",
    )


def call_with_recovery(model: str, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """`fn(*args, **kwargs)`, made once more, after recover(model), if
    Ollama's runner for `model` crashed. For calls that return whole
    (not streamed) replies. `model` and `fn` are positional-only, so `fn`
    can be given its own `model=`, as Ollama's chat is."""
    try:
        return fn(*args, **kwargs)
    except ollama.ResponseError as e:
        if not is_runner_crash(e):
            raise
        recover(model, e)
    return fn(*args, **kwargs)


# What Ollama says when it can't read a tool call the model wrote, the call
# as written in it ("error parsing tool call: raw='{...}', err=..."): its
# arguments, which are the person's words (a desk note, a memory), and which
# every surface would log and audit with the error.
TOOL_CALL_UNREAD = "error parsing tool call"
# ...and of a Gemma 4's (Ollama's model/parsers/gemma4.go), or where it leaves
# the call to llama-server.
CALL_UNREAD_TOO = ("invalid arguments in call to tool", "expected '{' in tool call", "expected 'call:' prefix",
                   "llama-server returned invalid tool call arguments")
# Those have the tool's name in quotes, which for a Gemma 4 is all it wrote
# before the first brace. A name is kept.
_NAMED = re.compile(r'(call to tool |arguments for )"((?:[^"\\]|\\.)*)"')
_NAME = re.compile(r"[\w.-]{1,64}")
_RAW = "raw="
_ERR = ", err="


class CannotThink:
    """His model wasn't asked at all, and would not be a second time either.
    What there is to say of it (bot_adapters.why_not): `to_owner`, how to put
    it right; `to_anyone`, for where whoever asks may be anybody, no more than
    that he can't."""

    to_owner: str
    to_anyone = "I'm afraid I cannot think just now. Do ask me again in a while."


class OllamaAway(CannotThink, httpx.ConnectError):
    """Nothing answers where Ollama should be."""

    to_owner = "I can't reach Ollama, sir, which runs my models. See that it is running, then ask me again."


# The models to think with that the desk's Settings fetches (its setup.rs).
THE_DESKS = ("gemma4-fritz", "gpt-oss", "llama3.2")


class ModelMissing(CannotThink, ollama.ResponseError):
    """Ollama hasn't got the model."""

    def __init__(self, model: str, said: str) -> None:
        super().__init__(said, 404)
        if not lifeline.asked():
            where = "Make it, or name one it has: the README says how, under Prerequisites."
        # Where the desk runs him, it fetches his models as well, but not one
        # that the owner named by hand.
        elif _base_name(model) in THE_DESKS:
            where = "If it is still on its way, ask me again once it's here. If not, Settings \u203a Brain fetches it."
        else:
            where = "Have Ollama fetch it, or choose another for me in Settings \u203a Brain."
        self.to_owner = f"Ollama hasn't the model I think with, sir: `{model}`. {where}"


# Ollama where a request is longer than the model's context, with nothing left
# in it to leave out (its llm/llama_server.go), and llama.cpp's own words.
TOO_LONG = ("longer than the context length", "exceeds the available context size")


class TooLong(CannotThink, ollama.ResponseError):
    """What they sent is more than the model can be asked at once. The one of
    these that asking again won't mend."""

    to_owner = to_anyone = ("I'm afraid that is more than I can keep in mind at once. Do send me less of it, or a part at "
                            "a time.")


# Ollama not there. A streamed request's error is httpx's own; of a whole
# one's, the ollama client makes Python's.
_NOT_THERE = (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError)


@contextlib.contextmanager
def _saying_why(model: str):
    """Around a request to `model`: what kept it from being asked is raised as
    a CannotThink, which is still an error of httpx's or of Ollama's."""
    try:
        yield
    except _NOT_THERE as e:
        raise OllamaAway(str(e) or type(e).__name__) from e
    except ollama.ResponseError as e:
        if e.status_code == 400 and any(said in str(e.error) for said in TOO_LONG):
            raise TooLong(str(e.error), 400) from e
        # A 404 that names no model is of something else that answers there.
        if e.status_code != 404 or "model" not in str(e.error).lower():
            raise
        raise ModelMissing(model, str(e.error)) from e


class CutToolCall(ollama.ResponseError):
    """An answer reached its limit inside a tool call. The call isn't to be
    run: of a Gemma 4's, Ollama closes the string and the brace left open and
    hands on what there is as a whole one (gemma4.go's repairs), so half a
    file would have been written over a whole one."""


def is_unread_tool_call(error: BaseException) -> bool:
    """Whether `error` is Ollama saying it couldn't read a tool call the
    model wrote: the model's slip (gpt-oss wrote arguments that weren't
    JSON), which another try may well not repeat. A CutToolCall is one."""
    if isinstance(error, CutToolCall):
        return True
    text = str(getattr(error, "error", "") or "")
    return isinstance(error, ollama.ResponseError) and any(said in text for said in (TOOL_CALL_UNREAD, *CALL_UNREAD_TOO))


def without_the_call(error: ollama.ResponseError) -> ollama.ResponseError:
    """`error` with the tool call Ollama couldn't read taken out of it (its
    length kept), or `error` itself when it holds none."""
    text = str(getattr(error, "error", "") or "")
    if any(said in text for said in CALL_UNREAD_TOO):
        kept = _NAMED.sub(lambda m: m[0] if _NAME.fullmatch(m[2]) else f"{m[1]}<{len(m[2])} characters, not kept>", text)
        return error if kept == text else ollama.ResponseError(kept, getattr(error, "status_code", -1))
    if TOOL_CALL_UNREAD not in text or _RAW not in text:
        return error
    start = text.index(_RAW) + len(_RAW)
    end = text.rfind(_ERR)
    if end < start:
        end = len(text)
    kept = f"{text[:start]}<{end - start} characters, not kept>{text[end:]}"
    return ollama.ResponseError(kept, getattr(error, "status_code", -1))


def _raise_without_the_call(error: ollama.ResponseError):
    """Raise `error` (being handled), without the call it may hold: a new
    error then, not chained to the one with the call in it."""
    quiet = without_the_call(error)
    if quiet is error:
        raise error
    raise quiet from None


class RecoveringChatOllama(ChatOllama):
    """ChatOllama that asks once more when Ollama's runner for the model
    crashes.

    Every ChatOllama request, streamed or not, structured output and tool
    calls included, goes through _create_chat_stream (or its async twin). The
    retry is made only if the crash came before the first chunk: a stream that
    had started would have given its caller words it can't take back.

    An answer that ended at its limit (num_predict) is logged, and raises
    CutToolCall where that was inside a tool call. Where it was among his
    words, the reply's response_metadata has the done_reason "length".
    """

    def _looked_at(self, part):
        """`part` of an answer, unless it ends one inside a tool call."""
        if isinstance(part, str) or part.get("done_reason") != "length":
            return part
        if self.num_predict != 1:       # one token is a model warmed up, or shown a prompt
            METRICS.increment("ollama_answer_cut")
            logger.warning("An answer of %s's ended at its limit, %s tokens", self.model, part.get("eval_count"))
        # A call Ollama had whole came in a part before this one.
        if (part.get("message") or {}).get("tool_calls"):
            raise CutToolCall("the answer reached its limit inside a tool call")
        return part

    def _create_chat_stream(self, messages, stop=None, **kwargs):
        with _saying_why(self.model):
            yield from self._asked(messages, stop, **kwargs)

    async def _acreate_chat_stream(self, messages, stop=None, **kwargs):
        with _saying_why(self.model):
            async for part in self._aasked(messages, stop, **kwargs):
                yield part

    def _asked(self, messages, stop, **kwargs):
        started = False
        try:
            for part in super()._create_chat_stream(messages, stop, **kwargs):
                started = True
                yield self._looked_at(part)
            return
        except ollama.ResponseError as e:
            if started or not is_runner_crash(e):
                _raise_without_the_call(e)
            recover(self.model, e)
        # The one retry: its error is the caller's, without the call too.
        try:
            for part in super()._create_chat_stream(messages, stop, **kwargs):
                yield self._looked_at(part)
        except ollama.ResponseError as e:
            _raise_without_the_call(e)

    async def _aasked(self, messages, stop, **kwargs):
        import asyncio

        started = False
        try:
            async for part in super()._acreate_chat_stream(messages, stop, **kwargs):
                started = True
                yield self._looked_at(part)
            return
        except ollama.ResponseError as e:
            if started or not is_runner_crash(e):
                _raise_without_the_call(e)
            await asyncio.to_thread(recover, self.model, e)
        try:
            async for part in super()._acreate_chat_stream(messages, stop, **kwargs):
                yield self._looked_at(part)
        except ollama.ResponseError as e:
            _raise_without_the_call(e)


def chat_model(model: str, **more) -> RecoveringChatOllama:
    """The brain's chat model `model`, as every one is made: RecoveringChatOllama
    with Ollama's keep-alive, the request timeout, the thinking and the most
    an answer may hold set (fritz_utils.OLLAMA_KEEP_ALIVE, OLLAMA_TIMEOUT,
    think_for, ANSWER_MAX_TOKENS), and `more` (temperature, say, or another
    num_predict)."""
    most = {"num_predict": fritz_utils.ANSWER_MAX_TOKENS if fritz_utils.ANSWER_MAX_TOKENS > 0 else None}
    return RecoveringChatOllama(model=model, keep_alive=fritz_utils.OLLAMA_KEEP_ALIVE,
                                reasoning=fritz_utils.think_for(model),
                                client_kwargs={"timeout": fritz_utils.OLLAMA_TIMEOUT}, **{**most, **more})


class _Embedder(OllamaEmbeddings):
    # langchain-ollama has it a number of seconds alone, but only hands it on,
    # and "5m" is one of Ollama's own.
    keep_alive: int | str | None = None
    # The one that is asked where something is looked for.
    looks: OllamaEmbeddings | None = None

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(text) if self.looks is None else self.looks.embed_query(text)


def embedder(within: float | None = None) -> OllamaEmbeddings:
    """The brain's embedder, as every one is made: fritz_utils.EMBEDDING_MODEL
    with Ollama's keep-alive. Without it, one a picture had put out of the
    graphics card came back for Ollama's own five minutes, whatever was set.

    Ollama has `within` seconds for each request. Without it, only what is
    looked for (embed_query) has a limit, OLLAMA_TIMEOUT, as a turn waits on
    it: with none, which is the library's own way, an Ollama that hung on it
    held every turn for good. Hundreds of a document's pieces go in one
    request, of which nothing is heard until they are done."""
    def one(seconds: float | None, **more) -> _Embedder:
        return _Embedder(model=fritz_utils.EMBEDDING_MODEL, keep_alive=fritz_utils.OLLAMA_KEEP_ALIVE,
                         client_kwargs={"timeout": seconds}, **more)

    return one(None, looks=one(fritz_utils.OLLAMA_TIMEOUT)) if within is None else one(within)
