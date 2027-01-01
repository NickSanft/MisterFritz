"""The page's side: where the people Fritz named will come.

Every request has to carry the word of an evening that is on, as the first
part of its path; at the one address Discord sends people back to, it is in
what Discord hands back. Whatever comes without it is hung up on: no page, no
error, not a byte. The web server that will stand in front (plan 29, C21) does
the same before it, and this doesn't trust it to.

Behind the word is the door (`guests.py`): somebody without a pass is sent to
Discord to say who they are, and is told nothing of the evening. The film is
behind the pass, for a player to fetch piece by piece (`lists.py`), and so is
the socket that keeps the pages in step (`in_step.py`). The page that plays it
is TypeScript, built ahead of time into `site/` (desktop/src/cinema,
desktop/vite.cinema.config.ts); the HTML around it is here, and the door's.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Hashable, TypeVar
from urllib.parse import parse_qsl

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.protocols.websockets.websockets_sansio_impl import WebSocketsSansIOProtocol

from . import guests, in_step, lists
from .film import Film, Piece
from .rooms import Room, Rooms
from .talk import Later

logger = logging.getLogger(__name__)
# uvicorn's word of a socket has the evening's link in it, unless it is of a
# fault; and websockets', a fault for whatever a stranger sends.
_FAULTS, _NOTHING = logging.getLogger("uvicorn.error.socket"), logging.getLogger("uvicorn.error.handshake")
_FAULTS.setLevel(logging.ERROR)
_NOTHING.setLevel(logging.CRITICAL + 1)

T = TypeVar("T")
# Who came back with that code, and what proves the sign-in to be ours.
Who = Callable[[Room, str, str], Awaitable[str | None]]

SITE = Path(__file__).resolve().parent / "site"
_THE_PAGE = "watch.js"
_POSTER = "poster.jpg"
_KINDS = {".css": b"text/css; charset=utf-8", ".js": b"text/javascript; charset=utf-8", ".svg": b"image/svg+xml",
          ".txt": b"text/plain; charset=utf-8", ".woff2": b"font/woff2"}
_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{title}</title>
<link rel="icon" href="{path}site/mark.svg">
<link rel="stylesheet" href="{path}site/look.css">
{body}
"""
_FILM = """<body>
<div id="root" data-title="{title}"{poster}></div>
<noscript>This page plays the film with JavaScript, which is switched off in this browser.</noscript>
<script type="module" src="{path}site/watch.js"></script>"""
# With the marks in its corners as desktop/src/shared/Plate.tsx draws them.
_DOOR = """<body class="door">
<main class="card plate">
<svg class="plate-marks" aria-hidden="true">{marks}</svg>
<img class="mark" src="{path}site/mark.svg" alt="">
<p>{text}</p>
{link}</main>"""
_MARKS = "".join(f'<svg x="{x}" y="{y}" overflow="visible"><path d="M0 -3 L3 0 L0 3 L-3 0 Z"/></svg>'
                 for x in ("0", "100%") for y in ("0", "100%"))
_LINK = '<a class="join" href="{}">{}</a>\n'
_WHO_ARE_YOU = ("This is a private film evening. Discord says who you are, and the evening's list whether you may come in. "
                "No e-mail address is asked for, and nothing of yours is kept once the evening is over.")
_ELSEWHERE = "This sign-in was begun in another browser, or too long ago. It has to begin and end in the same one."
_UNSAID = "Discord didn't say who you are."
_LATER = "Nobody can ask Discord who you are just now. Give it a minute, then try again."
_NOT_NAMED = "You aren't on this evening's list. If you have another account on Discord, sign in with that one."
# Why somebody who came back from Discord isn't in, by the end of the address
# that says so: its status and its words, and where they may go from there.
_NO = {
    "elsewhere": (400, _ELSEWHERE, "", "Begin again"),
    "unsaid": (403, _UNSAID, "in", "Try again"),
    "later": (503, _LATER, "in", "Try again"),
    "not-named": (403, _NOT_NAMED, "in?again", "Another account"),
}

# Nothing of a page is kept, shown inside another site, or tells another site
# where somebody came from: the word is in the address. And each line is for one
# question: a server in front of this keeps those that are left open for the
# next, and somebody who only has the link could have it keep them all.
_HEADERS = [
    (b"cache-control", b"no-store"),
    (b"connection", b"close"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-robots-tag", b"noindex, nofollow"),
]
# What a page may do: nothing, or have its look from here, or be the film's:
# that runs what we wrote, and fetches from this address and no other. Its
# player makes the film's address up (blob:) and an empty one for subtitles.
_NOTHING_AT_ALL = "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
_ITS_LOOK = f"{_NOTHING_AT_ALL}; style-src 'self'; font-src 'self'; img-src 'self'"
_THE_FILM = f"{_ITS_LOOK}; script-src 'self'; media-src 'self' blob: data:; connect-src 'self' "

MOST_LINES = 200        # at once, everybody's together
PATIENCE = 10.0         # for a whole request, or for the next
YET_S = 8.0             # a piece that isn't cut yet is waited for so long
STALLED_S = 30.0        # for the next of a piece to be taken: a phone may sleep
SAID_BYTES = 1024       # by a page that keeps in step, at once
_FLOOD = 8 * SAID_BYTES # in one go: what a page says is some thirty bytes
_LOOK_S = 0.05
_SAYS, _HANGS_UP = 1, 8     # what a frame of a socket's is, by RFC 6455
_AT_ONCE = 256 * 1024   # of a piece, read and sent
_TEXT, _HTML = b"text/plain; charset=utf-8", b"text/html; charset=utf-8"
_LIST, _VTT = b"application/vnd.apple.mpegurl", b"text/vtt; charset=utf-8"
_PIECE = re.compile(r"([a-z]+(?:-[0-9]{1,3})?)/(head\.mp4|(0|[1-9][0-9]{0,4})\.m4s)")
_RUNG_LIST = re.compile(r"([a-z]+(?:-[0-9]{1,3})?)\.m3u8")
_WORDS = re.compile(r"words-([0-9]{1,3})\.(m3u8|vtt)")
_CODE = re.compile(r"[A-Za-z0-9._~-]{1,512}")
_ASKED_BYTES = 4096     # after the ? of an address


@dataclass
class _Answer:
    status: int
    kind: bytes
    body: bytes | Piece
    more: list[tuple[bytes, bytes]] = field(default_factory=list)
    may: str = _NOTHING_AT_ALL


def _said(status: int, text: str) -> _Answer:
    return _Answer(status, _TEXT, text.encode("utf-8"))


def _door(room: Room, status: int, text: str, link: str = "", name: str = "") -> _Answer:
    """One thing said, and where to go from there. Nothing of the evening is
    in it: whoever has the link sees it."""
    there = _LINK.format(html.escape(room.path + link), html.escape(name)) if name else ""
    body = _DOOR.format(path=room.path, marks=_MARKS, text=html.escape(text), link=there)
    return _Answer(status, _HTML, _PAGE.format(path=room.path, title="The cinema", body=body).encode("utf-8"), may=_ITS_LOOK)


def _film(room: Room) -> _Answer:
    """The page to watch it on."""
    title = html.escape(room.title)
    poster = f' data-poster="{room.path}{_POSTER}"' if room.poster else ""
    page = _PAGE.format(path=room.path, title=title, body=_FILM.format(path=room.path, title=title, poster=poster))
    # A socket is of another kind of address, and to some browsers another.
    return _Answer(200, _HTML, page.encode("utf-8"), may=_THE_FILM + re.sub("^http", "ws", room.address))


def site() -> dict[str, _Answer]:
    """What `pnpm build` made of the page, by the names it is asked for. Read
    once, as nothing changes it while the cinema runs."""
    try:
        found = {file.name: _Answer(200, _KINDS[file.suffix], file.read_bytes()) for file in SITE.iterdir() if file.suffix in _KINDS}
    except OSError:
        found = {}
    if _THE_PAGE not in found:
        logger.warning("The page to watch a film on isn't built. In desktop/: pnpm build:cinema")
    return found


def _on_to(address: str, *cookies: bytes) -> _Answer:
    return _Answer(303, _TEXT, b"", [(b"location", address.encode("ascii")), *cookies])


def _keeps(name: str, value: str, seconds: float) -> tuple[bytes, bytes]:
    """A cookie that no script reads, no other site's page sends along, and,
    by the beginning of its name, no neighbour of this address can have set.
    It comes along when somebody follows a link here, from Discord too."""
    return b"set-cookie", f"{name}={value}; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age={max(0, int(seconds))}".encode("ascii")


def _cookie(scope, name: str) -> str:
    for header, value in scope["headers"]:
        if header == b"cookie":
            for one in value.split(b";"):
                # These two and no more: a name with some other blank before
                # it is another to the browser, which lets a neighbour set it.
                its, _, what = one.strip(b" \t").partition(b"=")
                if its == name.encode("ascii"):
                    return what.decode("latin-1")
    return ""


def _query(scope) -> dict[str, str]:
    """What comes after the ?, unless something is in it twice."""
    said = scope["query_string"]
    if len(said) > _ASKED_BYTES:
        return {}
    pairs = parse_qsl(said.decode("latin-1"), keep_blank_values=True)
    there = dict(pairs)
    return there if len(there) == len(pairs) else {}


def _is_text(said: bytes) -> bool:
    try:
        said.decode()
    except UnicodeDecodeError:
        return False
    return True


class _Socket(WebSocketsSansIOProtocol):
    """uvicorn's own as well. But it says nothing by itself to whoever comes
    with something else than a browser's handshake, or sends what no browser
    does; it waits for those who don't take what they are sent; and nothing of
    all that is logged, nor the evening's link."""

    def __init__(self, *its, **more) -> None:
        super().__init__(*its, **more)
        self.logger, self.conn.logger = _FAULTS, _NOTHING

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        transport.set_write_buffer_limits(high=16 * 1024)
        self._looking = self.loop.call_later(PATIENCE, self._look)

    def _look(self) -> None:
        """No handshake by now, or its refusal isn't taken."""
        if not self.handshake_complete or self.transport.is_closing():
            self.transport.abort()

    def connection_lost(self, exc: Exception | None) -> None:
        self._looking.cancel()
        super().connection_lost(exc)

    def data_received(self, data: bytes) -> None:
        if self.handshake_complete and len(data) > _FLOOD:
            # websockets takes all of it apart before any of it is counted,
            # and everybody waits for that.
            logger.info("A page that said far too much at once was hung up on.")
            self.transport.abort()
            return
        try:
            super().data_received(data)
        except Exception:
            # There are bytes websockets stumbles over. Let out of here, that
            # would have uvicorn count this line for ever.
            logger.debug("A socket's line said what can't be read.", exc_info=True)
            self.transport.abort()

    def handle_events(self) -> None:
        for event in self.conn.events_received():
            if (kind := getattr(event, "opcode", None)) is None:
                self.handle_connect(event)
            elif kind == _HANGS_UP:
                self.handle_close(event)
            elif kind == _SAYS and _is_text(event.data):
                self.handle_text(event)
            else:
                # Pings, pongs, bytes, pieces: no page can send one, or has
                # to, and they would get past what limits a page.
                self.transport.abort()
                return

    def pause_writing(self) -> None:
        self.writable.clear()

    def resume_writing(self) -> None:
        self.writable.set()

    def handle_connect(self, event) -> None:
        # A browser has taken the answer before, if there was one.
        if self.transport.get_write_buffer_size() or self.conn.accept(event).status_code != 101:
            self.transport.abort()
        else:
            super().handle_connect(event)

    def handle_parser_exception(self) -> None:
        self.transport.abort()

    def handle_handshake_exception(self) -> None:
        """A handshake that can't be read, or is far too long. Later uvicorns
        have an answer for it; 0.38 doesn't ask."""
        self.transport.abort()

    def shutdown(self) -> None:
        """The cinema closes. A page has been told so by then, but that may
        still be on its way."""
        if self.handshake_complete and not self.transport.get_write_buffer_size():
            self.loop.call_later(in_step.BYE_S, self.transport.abort)
        else:
            self.transport.abort()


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

    def handle_websocket_upgrade(self, event) -> None:
        self._looking.cancel()                  # the line is `_Socket`'s from now on
        super().handle_websocket_upgrade(event)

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

    def __init__(self, rooms: Rooms, who: Who, site: dict[str, _Answer]) -> None:
        self._rooms, self._who, self._site = rooms, who, site

    async def __call__(self, scope, receive, send) -> None:
        # As a browser asks: anything but a path from the root has no word.
        root, _, asked = scope["path"].partition("/")
        word, _, what = asked.partition("/")
        if scope["type"] == "websocket":
            await self._in_step(None if root else self._rooms.behind(word), what, scope, receive, send)
            return
        query = _query(scope)
        if back := scope["path"] == guests.BACK:
            word, _, _ = query.get("state", "").partition(".")
        room = None if root else self._rooms.behind(word)
        if room is None:
            await self._hang_up(scope, receive)
            return
        there = room.guests.shown(_cookie(scope, _pass(room)))
        asks, person = room.guests.asks, there and there[1]
        if asks[person] >= (guests.MOST_ASKS if person else guests.MOST_STRANGERS):
            if person:                                  # a player tries a 503 again, and nothing in the four hundreds
                await self._send(_said(503, "You are asking for too much at once."), scope, send)
            else:
                await self._hang_up(scope, receive)
            return
        asks[person] += 1
        try:
            await self._answered(room, there, back, what, asked, query, scope, send)
        finally:
            asks[person] -= 1

    async def _answered(self, room: Room, there: tuple[bytes, str] | None, back: bool, what: str, asked: str, query: dict[str, str],
                        scope, send) -> None:
        answer, word = _said(404, "There is nothing here."), room.word
        if scope["method"] == "GET" and back:
            answer = await self._back(room, scope, query)
            if self._rooms.behind(word) is not room:    # it ended meanwhile
                scope["state"]["line"].abort()
                await asyncio.sleep(0)                  # and uvicorn knows it has, or calls it a mistake of ours
                return
        elif scope["method"] not in ("GET", "HEAD") or back:
            pass
        elif not what and asked.endswith("/"):
            if there is None:
                answer = _door(room, 200, _WHO_ARE_YOU, "in", "On to Discord")
            elif _THE_PAGE in self._site:
                answer = _film(room)
            else:
                answer = _door(room, 503, "You are in, but this cinema was put together without the page a film is watched on.")
        elif what == "in":
            seed, address = room.guests.begin(room.app, room.address, room.word, "again" in query)
            answer = _on_to(address, _keeps(_sign_in(room), seed, guests.SIGN_IN_S))
        elif what.startswith("no/") and (why := _NO.get(what[3:])):
            status, text, link, name = why
            answer = _door(room, status, text, link, name)
        elif what.startswith("site/") and (file := self._site.get(what[5:])):
            # Its look is the door's, too. The page itself asks for this again
            # to learn whether its person is still let in.
            answer = file if there or what[5:] != _THE_PAGE else _said(403, "Nobody without a pass has the page.")
        elif what == _POSTER and there and room.poster:
            answer = _Answer(200, b"image/jpeg", room.poster)
        elif what.startswith("film/"):
            if there is None:
                answer = _said(403, "Nobody without a pass has any of the film.")
            elif room.film is not None:
                await self._film(room, room.film, *there, what[5:], scope, send)
                return
        await self._send(answer, scope, send)

    @staticmethod
    async def _hang_up(scope, receive) -> None:
        scope["state"]["line"].abort()
        # To return at once would have uvicorn say something for us.
        while not (await receive())["type"].endswith(".disconnect"):
            pass

    @staticmethod
    async def _send(answer: _Answer, scope, send) -> bool:
        """All of it, unless it is a piece: then it is still to be sent.
        Whether they took it; else they are hung up on."""
        body = answer.body
        size = body.size if isinstance(body, Piece) else len(body)
        headers = [*_HEADERS, (b"content-security-policy", answer.may.encode("ascii")), (b"content-type", answer.kind),
                   (b"content-length", str(size).encode("ascii")), *answer.more]
        try:
            async with asyncio.timeout(STALLED_S):
                await send({"type": "http.response.start", "status": answer.status, "headers": headers})
                if not isinstance(body, Piece) or scope["method"] == "HEAD":
                    await send({"type": "http.response.body", "body": b"" if isinstance(body, Piece) else body})
        except TimeoutError:
            scope["state"]["line"].abort()
            await asyncio.sleep(0)                  # and uvicorn knows it has, or calls it a mistake of ours
            return False
        return True

    # ── The door ───────────────────────────────────────────────────────────

    async def _back(self, room: Room, scope, query: dict[str, str]) -> _Answer:
        """Somebody comes back from Discord. They are sent on whatever comes
        of it: no address with a code that still opens something stays where
        they may be asked for it."""
        def no(why: str, *cookies: tuple[bytes, bytes]) -> _Answer:
            return _on_to(f"{room.path}no/{why}", *cookies)

        secret = room.guests.secret(_cookie(scope, _sign_in(room)), query["state"].partition(".")[2])
        if secret is None or query.get("iss", guests.DISCORD) != guests.DISCORD:
            return no("elsewhere")
        # Its last use, whatever comes of it.
        used = _keeps(_sign_in(room), "", 0)
        if not _CODE.fullmatch(code := query.get("code", "")):      # they said no there
            return no("unsaid", used)
        try:
            person = await self._who(room, code, secret)
        except Later:
            return no("later", used)
        if person is None:
            return no("unsaid", used)
        if (token := room.guests.let_in(person)) is None:
            logger.info("Somebody who isn't named was turned away.")
            return no("not-named", used)
        room.clock.comes()
        room.clock.wake()           # it may have taken the place of another of theirs
        logger.info("Somebody came in: %d have.", len(room.guests.came))
        return _on_to(room.path, used, _keeps(_pass(room), token, self._rooms.lasts(room)))

    # ── The clock ──────────────────────────────────────────────────────────

    async def _in_step(self, room: Room | None, what: str, scope, receive, send) -> None:
        """A page's socket: it hears where the film is, and says how it gets
        on (`in_step.py`). For somebody with a pass, and only from our own page:
        another site's could open one from their browser."""
        if room is None:
            await self._hang_up(scope, receive)
            return
        await receive()
        there = room.guests.shown(_cookie(scope, _pass(room)))
        theirs = [value for header, value in scope["headers"] if header == b"origin"]
        if what != "clock" or there is None or theirs != [room.address.encode("ascii")]:
            await send({"type": "websocket.close"})     # a 403, as it wasn't taken up
            return
        await send({"type": "websocket.accept"})
        await in_step.follow(self._rooms, room, *there, scope["state"]["line"], receive, send)

    # ── The film ───────────────────────────────────────────────────────────

    async def _film(self, room: Room, film: Film, there: bytes, person: str, what: str, scope, send) -> None:
        """Some of it, for somebody with a pass, and no more at once or
        altogether than one person watches."""
        held, line = room.guests, scope["state"]["line"]
        if held.taken[person] >= guests.ENOUGH * max(film.order.needs, film.order.size):
            await self._send(_said(403, "You have had all of this film, and more than once."), scope, send)
            return
        try:
            answer = _Answer(200, *await self._of_the_film(room, film, what, person, line))
        except TimeoutError:                            # which is an OSError, too
            answer = _said(503, "That isn't cut yet.")
        except (KeyError, OSError):                     # or its film is gone
            answer = _said(404, "There is nothing here.")
        if not held.good(there):                        # it was waited for, and they are off the list
            line.abort()
            await asyncio.sleep(0)
            return
        if await self._send(answer, scope, send) and isinstance(answer.body, Piece) and scope["method"] == "GET":
            await self._send_piece(room, there, person, answer.body, send, line)

    async def _once_there(self, film: Film, line: asyncio.Transport, look: Callable[[], T | None]) -> T:
        """What `look` finds, waited for a little: it may just be being cut."""
        until = asyncio.get_running_loop().time() + YET_S
        while (found := look()) is None:
            if film.over or line.is_closing():
                raise KeyError
            if asyncio.get_running_loop().time() >= until:
                raise TimeoutError
            await asyncio.sleep(_LOOK_S)
        return found

    async def _of_the_film(self, room: Room, film: Film, what: str, person: str, line: asyncio.Transport) -> tuple[bytes, bytes | Piece]:
        """A list, a piece or subtitles, as what a player takes it for.
        KeyError for what there isn't, TimeoutError for what isn't yet."""
        if what == "master.m3u8":
            return _LIST, (await self._once_there(film, line, lambda: lists.master(film))).encode("utf-8")
        if asked := _WORDS.fullmatch(what):
            track = int(asked[1])
            there = await self._once_there(film, line, lambda: film.words(track))
            if asked[2] == "m3u8":
                return _LIST, lists.words(film, track).encode("utf-8")
            return _VTT, lists.on_our_clock(await asyncio.to_thread(there.read_bytes))
        if asked := _RUNG_LIST.fullmatch(what):
            return _LIST, (await self._once_there(film, line, lambda: lists.pieces(film, asked[1]))).encode("utf-8")
        if not (asked := _PIECE.fullmatch(what)):
            raise KeyError(what)
        lane, rung = film.rung(asked[1])
        kind = b"audio/mp4" if lane.lane == "sound" else b"video/mp4"
        k = None if asked[3] is None else int(asked[3])
        # Whoever jumps about waits for what they asked for last. They are one
        # of those who wait, however many devices they have.
        newest, mine = room.guests.newest, None
        waits: Hashable = room.id, person

        def look() -> bytes | Piece | None:
            nonlocal mine
            # Asked first: it may come to its end between the two.
            never = lane.finished if k is None else lane.never(k)
            there = rung.head if k is None else rung.pieces.get(k)
            if there is None:
                if never:
                    raise KeyError(what)
                if k is not None:
                    if mine is None:
                        newest[person, lane.lane] = mine = object()
                    if newest[person, lane.lane] is mine:
                        lane.want(k, waits)
            return there
        return kind, await self._once_there(film, line, look)

    async def _send_piece(self, room: Room, there: bytes, person: str, piece: Piece, send, line: asyncio.Transport) -> None:
        """An evening that ends takes its film with it, in the middle of a
        piece too, and so does a pass: the lines are cut (`Guests`), and
        nothing here holds the file any longer."""
        held = room.guests
        held.lines[line] = there
        left = piece.size
        try:
            with await asyncio.to_thread(open, piece.file, "rb", 0) as file:
                file.seek(piece.at)
                while left and not line.is_closing():
                    # Off the loop: the disk may be busy, and others wait on it.
                    some = await asyncio.to_thread(file.read, min(left, _AT_ONCE))
                    if not some or self._rooms.behind(room.word) is not room or not held.good(there):
                        break
                    left -= len(some)
                    room.served += len(some)
                    held.taken[person] += len(some)
                    async with asyncio.timeout(STALLED_S):
                        await send({"type": "http.response.body", "body": some, "more_body": left > 0})
        except TimeoutError:
            left = piece.size                       # the last of it may be what wasn't taken
        except OSError:                             # its film is gone
            pass
        finally:
            held.lines.pop(line, None)
        if left:
            line.abort()
            await asyncio.sleep(0)                  # and uvicorn knows it has, or calls it a mistake of ours


def _pass(room: Room) -> str:
    """Their cookies' names: two evenings may be on at once."""
    return f"__Host-pass-{room.id}"


def _sign_in(room: Room) -> str:
    return f"__Host-in-{room.id}"


def server(rooms: Rooms, who: Who) -> uvicorn.Server:
    """To be given its door: `await server(…).serve(sockets=[door])`."""
    return uvicorn.Server(uvicorn.Config(
        Page(rooms, who, site()), http=_Quiet, ws=_Socket, ws_max_size=SAID_BYTES, ws_per_message_deflate=False,
        # A page answers a ping, and is hung up on for it (`handle_events`).
        # Later uvicorns send one every twenty seconds unless told not to.
        ws_ping_interval=None,
        lifespan="off", log_config=None, access_log=False,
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
