"""Run the brain's web surfaces without Discord or Telegram.

    python main_local.py

Serves the admin panel and the web chat on 127.0.0.1:ADMIN_PANEL_PORT. It is
the same Starlette app main_discord starts before it logs in. With
COMPANION_ENABLED, the same server also serves the desktop companion's
/companion WebSocket (companion_api).

Run this INSTEAD of main_discord.py, never beside it: the two share ports, the
SQLite checkpointer and the Chroma store. Each takes brain_lock's lock on the
memory store before it starts anything, so whichever starts second refuses and
names the one already running. This one also refuses while anything else is
listening on ADMIN_PANEL_PORT.

Needs ADMIN_PANEL_PASSWORD (without it there is nothing to serve), ROOT_USER,
and CHAT_PASSWORD for the web chat's sign-in. DISCORD_BOT_TOKEN is not needed.

What runs, compared with main_discord:

- The brain is loaded at startup, as main_discord loads it at import, so a
  configuration it cannot start with fails here and not on the first message.
- The scheduler runs (plan 22; it didn't before, plan 14's Q8), on a loop of
  its own, as there is no bot's to run it on. A reminder set at the desk
  shows there. A schedule made on Discord, on a brain that has since been run
  without it, goes to the desks connected as its owner, and to nobody when
  there is none: there is no channel to post it in.
- The relay's retention purge does run, at startup and hourly. The relay is a
  Discord feature, but its retention is a privacy promise about message bodies
  stored in plaintext, and it must not lapse because Discord is not running.
- TTS does not load. With COMPANION_TTS=local the brain sends a spoken turn's
  sentences to a desk that voices text itself, which the desktop app does
  once its voice is fetched (Kokoro, in the app). The brain's speaking for
  the desk (xtts) is not built.

Stopping: the first Ctrl+C or SIGTERM asks it to stop, and it exits once
nothing is left running. A turn caught in the middle of a model call finishes
that call first, which can take up to OLLAMA_TIMEOUT. A second Ctrl+C, or
Ctrl+Break, ends it at once and abandons that turn. How much of a turn is
worth draining on shutdown is plan 13's open stop-path question. With
FRITZ_STOP_WITH_STDIN, its standard input closing asks it too (lifeline.py).
"""
from __future__ import annotations

import os

# Before anything loads numpy, whose OpenBLAS sets aside some 30 MB for each
# of the PC's threads as it loads, 780 MB on one with 24, and he does no sums
# large enough to share out. What reads his documents starts with it too.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import logging
import signal
import sys
import threading
import time
from typing import Callable

# Named, not __name__: run as a script this module is "__main__", and the log
# line should say which entry point wrote it.
logger = logging.getLogger("main_local")

# How often the main thread wakes to check whether it has been asked to stop.
# It must not block untimed: on Windows, a bare threading.Event.wait() is not
# interrupted by Ctrl+C, so the handler would never run. Measured on Python
# 3.12: a bare wait() was still blocked 8 s after SIGINT, while this loop
# stopped within one poll of it.
_STOP_POLL_S = 0.5

# relay_store.purge_expired's cadence, as main_discord schedules it.
_RELAY_PURGE_EVERY_S = 3600

# Ctrl+Break (SIGBREAK) is deliberately left alone: its Windows default is to
# end the process at once, which is what someone pressing it wants.
_STOP_SIGNALS = ("SIGINT", "SIGTERM")


class _StopFlag:
    """Set from a signal handler, so setting it must take no lock.

    threading.Event.set() acquires the Event's condition lock, and the handler
    runs on the main thread, which may hold that very lock inside Event.wait()
    at that instant. The handler would then wait on itself forever. Assigning
    an attribute takes no lock.
    """

    def __init__(self) -> None:
        self.requested: int | str | None = None   # what asked, once asked: a signal's number, or words


def _serve_until_stopped(flag: _StopFlag, still_serving: Callable[[], bool],
                         sleep: Callable[[float], None] = time.sleep) -> int:
    """Block until a stop is requested (0), or until the web server dies (1).

    The second case is a bind failure: the port already in use, by another
    program or by a brain on another memory store (one on this store is
    refused earlier, by brain_lock). uvicorn logs the
    error and its thread ends, after start_admin_panel has already returned.
    Without this check the process would sit there, apparently up, serving
    nothing.
    """
    while flag.requested is None:
        if not still_serving():
            logger.error(
                "The web server stopped. If uvicorn logged a bind error above, "
                "the port is already in use: by another program, or by a "
                "main_discord.py or main_local.py running on another memory store."
            )
            return 1
        sleep(_STOP_POLL_S)
    logger.info(
        "Stopping (%s). A turn under way ends at its next word, or once the "
        "model it waits for is loaded; press Ctrl+C again to stop at once.",
        flag.requested if isinstance(flag.requested, str) else f"signal {flag.requested}",
    )
    return 0


def _install_stop_handlers(flag: _StopFlag) -> None:
    """The first SIGINT or SIGTERM asks politely; the defaults then come back.

    A stop does not end the process by itself: interpreter shutdown still
    waits for a model call in flight on LangGraph's worker pool. If the
    handlers stayed installed, every later Ctrl+C would land on them and do
    nothing, and the only way out would be to kill the process. Restoring the
    defaults makes the second Ctrl+C the hard stop people expect.
    """
    sigs = [s for s in (getattr(signal, n, None) for n in _STOP_SIGNALS) if s is not None]

    def _handler(signum, _frame):
        # No logging here: the logging module takes a lock too.
        flag.requested = signum
        for sig in sigs:
            signal.signal(sig, signal.SIG_DFL)

    for sig in sigs:
        signal.signal(sig, _handler)


def _start_relay_retention(flag: _StopFlag) -> threading.Thread:
    """relay_store.purge_expired at startup and hourly, until asked to stop.

    main_discord runs the same purge from relay_housekeeping on its scheduler,
    which is not started here. The rest of that housekeeping (reconciling
    half-sent relays) needs Discord and stays there.
    """
    import relay_store

    def _run() -> None:
        while flag.requested is None:
            try:
                relay_store.purge_expired()
            except Exception as e:
                logger.error("relay: could not purge expired messages: %s", e)
            time.sleep(_RELAY_PURGE_EVERY_S)

    t = threading.Thread(target=_run, name="relay-retention", daemon=True)
    t.start()
    return t


def _start_schedules(flag: _StopFlag, schedules) -> threading.Thread:
    """Run `schedules` (a ScheduleManager) until asked to stop: APScheduler
    needs an event loop, which main_discord's is the bot's. A daemon: what is
    due as he stops is kept, and comes when he is started again."""
    import asyncio

    async def _run() -> None:
        schedules.start()
        while flag.requested is None:
            await asyncio.sleep(_STOP_POLL_S)
        schedules.stop()

    def _thread() -> None:
        try:
            asyncio.run(_run())
        except Exception:
            logger.exception("The scheduler stopped: no reminder comes until this is started again")

    t = threading.Thread(target=_thread, name="schedules", daemon=True)
    t.start()
    return t


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        # Same rule as main_discord: an argument that is silently ignored is how
        # the release smoke test once ran the real bot instead of a mock.
        print(f"main_local.py takes no arguments, not {args}", file=sys.stderr)
        return 2

    # Everything heavy is imported here rather than at module scope, so that
    # importing this module (as the tests do) starts nothing and loads nothing.
    import fritz_utils
    from observability import init_logging, start_metrics_server
    from prewarm import configured_models, let_go_at_the_end, prewarm_models

    init_logging()

    if not fritz_utils.ADMIN_PANEL_PASSWORD:
        logger.error(
            "ADMIN_PANEL_PASSWORD is not set, so there is nothing to serve: the "
            "admin panel, the web chat and the desktop companion all run in the "
            "one web server it guards. Set it in .env and start again."
        )
        return 2

    # Raises on a missing ROOT_USER or a CHROMA_API_IMPL pointing at a remote
    # server, exactly as main_discord's call does.
    fritz_utils.validate_config(require_discord=False)

    # One brain per memory store, before anything listens: main_discord takes
    # the same lock. Imported here, as everything else is, so that importing
    # this module loads nothing.
    import brain_lock
    try:
        brain_lock.hold("main_local.py", fritz_utils.CHROMA_DB_PATH)
    except brain_lock.BrainBusy as e:
        logger.error("%s", e)
        return 1
    import traces
    import uploads
    traces.tidy()
    uploads.sweep()

    # Before anything starts a child of its own, and before the slow imports:
    # a parent gone meanwhile is noticed as soon as they are done.
    import lifeline
    flag = _StopFlag()
    lifeline.watch(lambda: setattr(flag, "requested", "standard input closed"))

    try:
        start_metrics_server()
    except OSError as e:
        # Both entry points listen on METRICS_PORT, so a brain on ANOTHER store
        # (which the lock above does not see) still collides here. It binds
        # synchronously before the web server, so on Linux that is caught here.
        # Not on Windows: HTTPServer sets SO_REUSEADDR, which there lets a
        # second process bind a port that is still in use (seen live), so the
        # check in _serve_until_stopped is what catches it instead.
        logger.error(
            "Could not start the metrics server (%s). Is another program, or a "
            "main_discord.py or main_local.py on another memory store, already "
            "running on METRICS_PORT?", e,
        )
        return 1

    # The brain, loaded now as main_discord loads it at import. Left to the
    # first chat message, a configuration it cannot start with (an unopenable
    # CHAT_DB_NAME, say) would fail inside a request thread: this process would
    # say it was serving while every message hung.
    import mister_fritz

    # The owner's Google (read-only), loaded on a thread of its own: nothing
    # unless GOOGLE_MCP_ENABLED.
    import google_mcp
    google_mcp.start()

    # Guild Wars 2's item and achievement indexes, each built or brought up
    # to date on a thread of its own: nothing unless GW2_ENABLED and somebody
    # has a key.
    import gw2_achievements
    import gw2_items
    gw2_items.start()
    gw2_achievements.start()
    # How the Plex server on this PC stands: nothing unless PLEX_ENABLED.
    import plex_client
    plex_client.start()
    # The cinema the desktop app runs beside him: nothing without one.
    import cinema_line
    cinema_line.start()

    # The panel reads its store, and a desk sets its reminders in it. Started
    # once the panel is up: one already due looks for a desk.
    from scheduler import ScheduleManager
    schedules = ScheduleManager(None)

    import admin_panel
    port = admin_panel.start_admin_panel(schedule_manager=schedules)
    if port is None:
        return 2

    # The models he pins are pinned while he runs, and no longer. Not sooner:
    # a brain that could not start has pinned none, and those it found pinned
    # are another's.
    let_go_at_the_end()
    prewarm_models(**configured_models(), read_prompt=lambda: mister_fritz.read_his_prompt(schedules, ("desk", "web")))

    _install_stop_handlers(flag)
    _start_relay_retention(flag)
    _start_schedules(flag, schedules)
    logger.info("Serving http://127.0.0.1:%d/ without Discord. Ctrl+C to stop.", port)
    ended = _serve_until_stopped(flag, admin_panel.panel_is_serving)
    # Finished first, a turn would hold him up beyond the ten seconds the
    # desktop app gives him to stop, and his models would stay pinned.
    mister_fritz.stop_turns()
    return ended


if __name__ == "__main__":
    raise SystemExit(main())
