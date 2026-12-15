"""Stop when the program that started Fritz lets go of him.

The desktop app can run the brain as its own hidden child (plan 19). On
Windows such a child has no console, so no Ctrl+C can be sent to it, and
ending it from outside gives it no chance to finish anything. Instead the
parent gives him a pipe as his standard input and holds the other end. When
that end closes, because the parent is done with him or because it died,
main_discord and main_local stop as they do for Ctrl+C.

Only when asked, with FRITZ_STOP_WITH_STDIN=true in the environment: a brain
started by hand, by a service or in a container has a standard input that is
often closed from the start, and must run all the same.

Standard input is taken away from the rest of the process as the watch
begins: descriptor 0 becomes the null device, and the pipe moves to a
descriptor of its own that no child inherits. Otherwise a child (ffmpeg, a
command he runs) would be handed the pipe. On Windows, asking anything of a
pipe while another thread is reading it waits for that read, and a program
asks about its standard input as it starts: it would hang until Fritz stopped.

On Windows that parent must run python.exe, hidden with CREATE_NO_WINDOW, and
not pythonw.exe: in a program without a console the change to descriptor 0
doesn't reach the handle Windows gives its children, and starting one fails.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable

logger = logging.getLogger(__name__)


def asked() -> bool:
    """Whether FRITZ_STOP_WITH_STDIN is on."""
    return os.environ.get("FRITZ_STOP_WITH_STDIN", "false").strip().lower() in ("1", "true", "yes")


def _take_stdin() -> int:
    """Standard input, on a descriptor no child inherits; 0 is left as the
    null device."""
    pipe = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(null, 0)
    finally:
        os.close(null)
    return pipe


def _wait(pipe: int, on_close: Callable[[], None]) -> None:
    # os.read, never sys.stdin: a thread blocked inside Python's own buffered
    # reader is a fatal error as the interpreter shuts down.
    try:
        while os.read(pipe, 4096):
            pass                        # nothing is said over it; only its end means anything
    except OSError as e:
        logger.warning("Standard input failed (%s), which is taken as closed.", e)
    logger.info("Standard input was closed by the program that started this one: stopping.")
    on_close()


def watch(on_close: Callable[[], None]) -> threading.Thread | None:
    """Call `on_close` once, from a thread of its own, when standard input
    closes. None, and nothing is touched, unless it was asked for."""
    if not asked():
        return None
    try:
        pipe = _take_stdin()
    except OSError as e:
        logger.warning("FRITZ_STOP_WITH_STDIN is on, but there is no standard input to watch (%s).", e)
        return None
    thread = threading.Thread(target=_wait, args=(pipe, on_close), name="lifeline", daemon=True)
    thread.start()
    return thread
