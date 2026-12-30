"""The page's side door (plan 29, C21): what comes from outside comes in here.

The web server at the forwarded port (Caddy) runs in a box of its own, and a
box on Windows can't call a port of this PC. A socket with a file for its
address it can, where it may write to that file: the desk app opens one that
those two alone share, and hands it in here as it does the other doors. So
nothing but that web server comes in by it, and it is served as the page's own
door is, with the same limits on both together.

Python knows no such address on Windows. It takes the socket all the same, but
can't let anybody in at it: Windows is asked to directly.
"""
from __future__ import annotations

import asyncio
import ctypes
import logging
import socket
import sys

import uvicorn

logger = logging.getLogger(__name__)

AT_ONCE = 50        # let in before anything else has its turn
if sys.platform == "win32":
    _accept = ctypes.WinDLL("ws2_32").accept
    _accept.argtypes, _accept.restype = (ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p), ctypes.c_size_t


class _Line(socket.socket):
    """One who has come in. Whose line it is Windows says in a way uvicorn
    stumbles over, and it is always the same one's."""

    def getpeername(self) -> tuple[str, int]:
        return "", 0

    getsockname = getpeername


def _let_in(door: socket.socket) -> socket.socket | None:
    """Whoever is next at `door`, which doesn't wait; None for nobody."""
    if sys.platform != "win32":
        try:
            return _Line(fileno=door.accept()[0].detach())
        except OSError:
            return None
    line = _accept(door.fileno(), None, None)
    # Somebody who hung up meanwhile is nobody, too.
    return None if line == ctypes.c_size_t(-1).value else _Line(fileno=line)


class SideDoor:
    """`web`, which has started, served at `door` too, until it is closed."""

    def __init__(self, web: uvicorn.Server, door: socket.socket) -> None:
        self._web, self._door = web, door
        self._loop = asyncio.get_running_loop()
        self._coming: set[asyncio.Task] = set()
        door.setblocking(False)
        self._loop.add_reader(door, self._somebody)

    def _somebody(self) -> None:
        for _ in range(AT_ONCE):
            line = _let_in(self._door)
            if line is None:
                return
            line.setblocking(False)
            task = self._loop.create_task(self._serve(line))
            self._coming.add(task)
            task.add_done_callback(self._coming.discard)

    async def _serve(self, line: socket.socket) -> None:
        web = self._web
        try:
            await self._loop.connect_accepted_socket(
                lambda: web.config.http_protocol_class(config=web.config, server_state=web.server_state, app_state=web.lifespan.state), line)
        except OSError:
            line.close()
            logger.debug("Somebody was gone before they were in.", exc_info=True)

    def close(self) -> None:
        self._loop.remove_reader(self._door)
        self._door.close()
