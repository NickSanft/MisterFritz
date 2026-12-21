"""The relay, reached from the agent's tool: a send on the bot's loop, from a pool thread.

Plan 12, PR 8. The agent runs on a bot_adapters pool thread (run_blocking ->
ask_stuff), so a tool it calls cannot await; every Discord call, though, is a
coroutine on the bot's event loop. This module holds that loop and makes the
hop: run() hands a coroutine to the loop and waits for its answer, with a hard
time limit. Without the limit, a Discord API that never answers parks the pool
thread for good, and BLOCKING_POOL_SIZE (8) such waits stop every DM, every
/voice and every /gen at once. On expiry the coroutine is cancelled and run()
says FAILED, never that nothing was sent: the DM may already be on its way.

Every answer is a plain string led by one word the model can branch on
(DELIVERED, AMBIGUOUS, FAILED); those of this module are all FAILED. The
coroutine run() is given answers in the same shape, and catches its own
errors: one that escapes is a fault of ours, and said as such.

Neutral ground: it imports neither the brain (mister_fritz) nor the relay's
router, so either side may use it without reaching the other. The send itself
(relay_agent.deliver, bound to the client) is given to install() by
main_discord, and reached through relay() (plan 12, PR 9).
"""
import asyncio
import concurrent.futures
import logging
from typing import Any, Awaitable, Callable, Optional

from observability import METRICS

logger = logging.getLogger(__name__)

# How long a tool's send may take: opening the DM channel and sending into it
# are two round trips, either of which may wait out a short 429.
TIMEOUT_SEC = 15.0

NOT_RUNNING = "FAILED: I cannot carry messages just now: the relay is not running. Nothing was sent."
TIMED_OUT = ("FAILED: Discord did not answer within {seconds:g} seconds. The message may or may not have "
             "reached them: say that you could not confirm it, and do not send it again.")
BROKE = ("FAILED: something went wrong on my side, and I cannot say whether the message was sent. "
         "Do not send it again.")
ON_THE_LOOP = "FAILED: the relay was asked from the bot's own loop, where it cannot wait. Nothing was sent."

_loop: Optional[asyncio.AbstractEventLoop] = None
_deliver: Optional[Callable[..., Awaitable[str]]] = None


def install(loop: asyncio.AbstractEventLoop,
            deliver: Optional[Callable[..., Awaitable[str]]] = None) -> None:
    """The bot's loop, once it runs (main_discord), for run() to send on, and
    `deliver`, the relay tool's send there (relay_agent.deliver bound to the
    client), for relay(). A loop given alone keeps the send there was."""
    global _loop, _deliver
    _loop = loop
    if deliver is not None:
        _deliver = deliver


def uninstall() -> None:
    global _loop, _deliver
    _loop = None
    _deliver = None


def installed() -> bool:
    """Whether run() can send now: a loop given, and running."""
    loop = _loop
    return loop is not None and loop.is_running() and not loop.is_closed()


def can_carry() -> bool:
    """Whether relay() can send now: the loop runs, and the send was given.
    The relay tool is offered only then (mister_fritz)."""
    return installed() and _deliver is not None


def relay(**request: Any) -> str:
    """The relay tool's send (`deliver(**request)`'s answer), run on the bot's
    loop within TIMEOUT_SEC."""
    deliver = _deliver
    if deliver is None:
        return NOT_RUNNING
    return run(lambda: deliver(**request))


def run(make: Callable[[], Awaitable[str]], *, timeout: Optional[float] = None) -> str:
    """`make()`'s coroutine run on the bot's loop, its answer waited for at
    most `timeout` seconds (TIMEOUT_SEC), from a thread that is not the
    loop's. `make` is called only once the loop is known to be there, so no
    coroutine is made that nothing runs."""
    loop = _loop
    if loop is None or not loop.is_running() or loop.is_closed():
        return NOT_RUNNING
    try:
        on_it = asyncio.get_running_loop() is loop
    except RuntimeError:                 # no loop runs on this thread: as it should be
        on_it = False
    if on_it:
        # Waiting here would block the loop the coroutine needs, until the
        # time ran out, and the whole bot with it.
        logger.error("relay_service.run was called on the bot's own loop")
        return ON_THE_LOOP
    seconds = TIMEOUT_SEC if timeout is None else timeout
    coroutine = None
    try:
        coroutine = make()
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
    except Exception as e:               # make() failed, or the loop closed just now
        if asyncio.iscoroutine(coroutine):
            coroutine.close()
        if isinstance(e, RuntimeError) and (loop.is_closed() or not loop.is_running()):
            return NOT_RUNNING
        METRICS.increment("relay.tool_error")
        logger.warning("the relay's send could not start: %s", type(e).__name__)
        return BROKE
    try:
        said = future.result(seconds)
    except concurrent.futures.TimeoutError:
        future.cancel()                  # the task on the loop is cancelled with it
        METRICS.increment("relay.tool_timeout")
        logger.warning("the relay's send took over %g s; cancelled", seconds)
        return TIMED_OUT.format(seconds=seconds)
    except concurrent.futures.CancelledError:
        METRICS.increment("relay.tool_error")
        logger.warning("the relay's send was cancelled on the loop")
        return BROKE
    except Exception as e:
        METRICS.increment("relay.tool_error")
        logger.warning("the relay's send failed: %s", type(e).__name__)
        return BROKE
    if not isinstance(said, str):
        METRICS.increment("relay.tool_error")
        logger.warning("the relay's send answered %s, not words", type(said).__name__)
        return BROKE
    return said
