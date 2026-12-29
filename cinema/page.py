"""The page's side: where the people Fritz named will come.

Every request has to carry the word of an evening that is on, as the first
part of its path. Whatever comes without it is hung up on: no page, no error,
not a byte. The web server that will stand in front (plan 29, C21) does the
same before it, and this doesn't trust it to.

Nobody is let in yet: who somebody is comes with C20, and the film with C19
and C23. Until then the word opens one page that says so.
"""
from __future__ import annotations

import asyncio
import socket

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol

from .rooms import Rooms

_NOT_YET = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>The cinema</title>
<p>The doors of this cinema aren't open yet.
"""

# Nothing of a page is kept, shown inside another site, or tells another site
# where somebody came from: the word is in the address.
_HEADERS = [
    (b"cache-control", b"no-store"),
    (b"content-security-policy", b"default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-robots-tag", b"noindex, nofollow"),
]


MOST_LINES = 200        # at once, everybody's together
PATIENCE = 10.0         # for a whole request, or for the next


class _Quiet(H11Protocol):
    """uvicorn's own, but the app can hang up without an answer, and so does
    it itself: on what isn't HTTP, on whoever asks for nothing, and on one
    line too many."""

    _looking: asyncio.TimerHandle | None = None
    _seen: object = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        if len(self.connections) >= MOST_LINES:
            transport.abort()
            return
        self.app_state = {**self.app_state, "hang_up": transport.abort}
        super().connection_made(transport)
        self._looking = self.loop.call_later(PATIENCE, self._look)

    def connection_lost(self, exc: Exception | None) -> None:
        if self._looking is None:       # one too many: uvicorn never had it
            return
        self._looking.cancel()
        super().connection_lost(exc)

    def _look(self) -> None:
        """uvicorn waits for ever for a request's end. Here the line goes when
        none was under way, nor came to its end, since the last look."""
        under_way = self.cycle is not None and not self.cycle.response_complete
        if not under_way and self.cycle is self._seen:
            self.transport.abort()
            return
        self._seen = self.cycle
        self._looking = self.loop.call_later(PATIENCE, self._look)

    def send_400_response(self, msg: str) -> None:
        self.transport.abort()


class Page:
    """The ASGI app."""

    def __init__(self, rooms: Rooms) -> None:
        self._rooms = rooms

    async def __call__(self, scope, receive, send) -> None:
        # As a browser asks: anything but a path from the root has no word.
        root, _, asked = scope["path"].partition("/")
        word = asked.partition("/")[0]
        if root or self._rooms.behind(word) is None:
            scope["state"]["hang_up"]()
            # To return at once would have uvicorn say something for us.
            while (await receive())["type"] != "http.disconnect":
                pass
            return
        status, kind, body = 404, b"text/plain; charset=utf-8", b"There is nothing here."
        if scope["path"] == f"/{word}/" and scope["method"] in ("GET", "HEAD"):
            status, kind, body = 200, b"text/html; charset=utf-8", _NOT_YET.encode("utf-8")
        headers = [*_HEADERS, (b"content-type", kind), (b"content-length", str(len(body)).encode("ascii"))]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def server(rooms: Rooms) -> uvicorn.Server:
    """To be given its door: `await server(rooms).serve(sockets=[door])`."""
    return uvicorn.Server(uvicorn.Config(
        Page(rooms), http=_Quiet, ws="none", lifespan="off", log_config=None, access_log=False,
        server_header=False, date_header=False, proxy_headers=False, timeout_graceful_shutdown=2))


async def serve(page: uvicorn.Server, door: socket.socket) -> asyncio.Task:
    """Start it, and come back once it listens."""
    task = asyncio.create_task(page.serve(sockets=[door]))
    while not page.started:
        if task.done():
            task.result()
            raise RuntimeError("the page's side stopped as it started")
        await asyncio.sleep(0.01)
    return task
