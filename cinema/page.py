"""The page's side: where the people Fritz named will come.

Every request has to carry the word of an evening that is on, as the first
part of its path. Whatever comes without it is hung up on: no page, no error,
not a byte. The web server that will stand in front (plan 29, C21) does the
same before it, and this doesn't trust it to.

Behind the word lie the evening's film, for a player to fetch piece by piece
(`lists.py`), and one page that says the doors aren't open yet. Who may come in
is asked from C20 on, and the page itself is C23's.
"""
from __future__ import annotations

import asyncio
import re
import socket
from typing import Callable, Hashable, TypeVar

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol

from . import lists
from .film import Film, Piece
from .rooms import Room, Rooms

T = TypeVar("T")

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
YET_S = 8.0             # a piece that isn't cut yet is waited for so long
STALLED_S = 30.0        # for the next of a piece to be taken: a phone may sleep
_LOOK_S = 0.05
_AT_ONCE = 256 * 1024   # of a piece, read and sent
_TEXT, _HTML = b"text/plain; charset=utf-8", b"text/html; charset=utf-8"
_LIST, _VTT = b"application/vnd.apple.mpegurl", b"text/vtt; charset=utf-8"
_PIECE = re.compile(r"([a-z]+(?:-[0-9]{1,3})?)/(head\.mp4|(0|[1-9][0-9]{0,4})\.m4s)")
_RUNG_LIST = re.compile(r"([a-z]+(?:-[0-9]{1,3})?)\.m3u8")
_WORDS = re.compile(r"words-([0-9]{1,3})\.(m3u8|vtt)")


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
        self.app_state = {**self.app_state, "line": transport}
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
        word, _, what = asked.partition("/")
        room = None if root else self._rooms.behind(word)
        if room is None:
            scope["state"]["line"].abort()
            # To return at once would have uvicorn say something for us.
            while (await receive())["type"] != "http.disconnect":
                pass
            return
        status, kind, body = 404, _TEXT, b"There is nothing here."
        if scope["method"] in ("GET", "HEAD"):
            if scope["path"] == f"/{word}/":
                status, kind, body = 200, _HTML, _NOT_YET.encode("utf-8")
            elif what.startswith("film/") and room.film is not None:
                try:
                    kind, body = await self._of_the_film(room.film, what[5:], scope["state"]["line"])
                    status = 200
                except KeyError:
                    pass
                except TimeoutError:
                    status, body = 503, b"That isn't cut yet."
        size = body.size if isinstance(body, Piece) else len(body)
        headers = [*_HEADERS, (b"content-type", kind), (b"content-length", str(size).encode("ascii"))]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        if isinstance(body, Piece) and scope["method"] == "GET":
            await self._send_piece(room, body, send, scope["state"]["line"])
        else:
            await send({"type": "http.response.body", "body": b"" if isinstance(body, Piece) else body})

    # ── The film ───────────────────────────────────────────────────────────

    async def _once_there(self, film: Film, look: Callable[[], T | None]) -> T:
        """What `look` finds, waited for a little: it may just be being cut."""
        until = asyncio.get_running_loop().time() + YET_S
        while (found := look()) is None:
            if film.over:
                raise KeyError
            if asyncio.get_running_loop().time() >= until:
                raise TimeoutError
            await asyncio.sleep(_LOOK_S)
        return found

    async def _of_the_film(self, film: Film, what: str, who: Hashable) -> tuple[bytes, bytes | Piece]:
        """A list, a piece or subtitles, as what a player takes it for.
        KeyError for what there isn't, TimeoutError for what isn't yet."""
        if what == "master.m3u8":
            return _LIST, (await self._once_there(film, lambda: lists.master(film))).encode("utf-8")
        if asked := _WORDS.fullmatch(what):
            track = int(asked[1])
            there = await self._once_there(film, lambda: film.words(track))
            if asked[2] == "m3u8":
                return _LIST, lists.words(film, track).encode("utf-8")
            return _VTT, lists.on_our_clock(await asyncio.to_thread(there.read_bytes))
        if asked := _RUNG_LIST.fullmatch(what):
            return _LIST, (await self._once_there(film, lambda: lists.pieces(film, asked[1]))).encode("utf-8")
        if not (asked := _PIECE.fullmatch(what)):
            raise KeyError(what)
        lane, rung = film.rung(asked[1])
        kind = b"audio/mp4" if lane.lane == "sound" else b"video/mp4"
        k = None if asked[3] is None else int(asked[3])

        def look() -> bytes | Piece | None:
            # Asked first: it may come to its end between the two.
            never = lane.finished if k is None else lane.never(k)
            there = rung.head if k is None else rung.pieces.get(k)
            if there is None:
                if never:
                    raise KeyError(what)
                if k is not None:
                    lane.want(k, who)
            return there
        return kind, await self._once_there(film, look)

    async def _send_piece(self, room: Room, piece: Piece, send, line: asyncio.Transport) -> None:
        """An evening that ends takes its film with it, in the middle of a
        piece too: its lines are cut (`Rooms.end`), and nothing here holds the
        file any longer."""
        room.lines.add(line)
        left = piece.size
        try:
            with await asyncio.to_thread(open, piece.file, "rb", 0) as file:
                file.seek(piece.at)
                while left and not line.is_closing():
                    # Off the loop: the disk may be busy, and others wait on it.
                    some = await asyncio.to_thread(file.read, min(left, _AT_ONCE))
                    if not some or self._rooms.behind(room.word) is not room:
                        break
                    left -= len(some)
                    room.served += len(some)
                    async with asyncio.timeout(STALLED_S):
                        await send({"type": "http.response.body", "body": some, "more_body": left > 0})
        except TimeoutError:
            left = piece.size                       # the last of it may be what wasn't taken
        except OSError:                             # its film is gone
            pass
        finally:
            room.lines.discard(line)
        if left:
            line.abort()
            await asyncio.sleep(0)                  # and uvicorn knows it has, or calls it a mistake of ours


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
