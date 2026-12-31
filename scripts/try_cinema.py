"""Try the cinema the desktop app runs, from Fritz's side (plan 29, C18 to C20, C22 and C23; for the
clock with many guests there is try_cinema_clock.py).

    cargo test --features custom-protocol --lib -- --ignored --nocapture the_real_cinema

in desktop/src-tauri, with FRITZ_BRAIN_PACK at a pack with the cinema in it,
runs it in its box and this beside it, in Fritz's place: with
the port it talks to Fritz at and their word in FRITZ_TRY_CINEMA and
FRITZ_TRY_WORD, and the port of the page's door on the command line. A pack
with the cinema alone has too little for this one: name a Python of Fritz's in
FRITZ_TRY_PYTHON then. It opens an evening, asks for its page with and
without the evening's link, signs somebody in who is named and somebody who
isn't (this is Discord, too), opens the clock's socket and fetches the page to
watch on as each of them, and lets it end by its hour.

`the_real_door` in its place, with FRITZ_TRY_CADDY at a caddy.exe besides, has
the guests come in by the cinema's door (C21), whose port is then the second on
the command line: over TLS, with a certificate Caddy made for itself. Beside
them somebody begins a request that never ends, and somebody asks for what only
a certificate's signer does; and one guest's clock is listened to until its
evening's goodbye.

With FRITZ_TRY_FILM at a film (its picture H.264, its first track, and its
sound the second), FRITZ_TRY_LASTS (its seconds) and FRITZ_TRY_FFMPEG at an
ffmpeg.exe, it has that cut as well, and fetches some of every rung as a player
does.

    python scripts/try_cinema.py sign-in <his application's number> <yours on Discord>

tries the door with the real Discord, in your own browser: the cinema runs in
this process, on this PC alone, for ten minutes. The application needs
http://127.0.0.1:8377/back among its redirects (Developer Portal, OAuth2) for
as long. Leave your number out to see how somebody is turned away who isn't on
the list. Fritz needn't run, and nothing of his is read.
"""
from __future__ import annotations

import asyncio
import contextlib
import http.client
import os
import secrets
import socket
import ssl
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cinema_line  # noqa: E402

PORT = 8377
NAME = "door.example.test"
POSTER = b"\xff\xd8\xff\xe0" + bytes(60_000)      # as large as one is, and no picture
HERE = cinema_line.Door("4711", f"https://{NAME}")
CLOCK = {"Connection": "Upgrade", "Upgrade": "websocket", "Origin": HERE.address, "Sec-WebSocket-Version": "13",
         "Sec-WebSocket-Key": "AAAAAAAAAAAAAAAAAAAAAA=="}


class Browser:
    """One that keeps its cookies; `door` where it comes in by that."""

    def __init__(self, port: int, door: bool = False) -> None:
        self._port, self._door, self._kept = port, door, {}

    def _line(self) -> http.client.HTTPConnection:
        there = http.client.HTTPConnection("127.0.0.1", self._port, timeout=30)
        if self._door:
            # Nobody vouches for the certificate of a trial.
            tls = ssl.create_default_context()
            tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
            there.sock = tls.wrap_socket(socket.create_connection(("127.0.0.1", self._port), 30), server_hostname=NAME)
        return there

    def fetched(self, path: str, **headers: str) -> tuple[int, bytes]:
        """0 where it is hung up on."""
        there = None
        try:
            there = self._line()
            there.request("GET", path, headers={"Host": NAME, "Cookie": "; ".join(f"{name}={value}" for name, value in self._kept.items()), **headers})
            answer = there.getresponse()
            for cookie in answer.headers.get_all("set-cookie", []):
                name, _, value = cookie.partition(";")[0].partition("=")
                self._kept[name] = value
            self.sent_to = answer.headers.get("location", "")
            return answer.status, answer.read()
        except (http.client.RemoteDisconnected, ConnectionError, ssl.SSLError):
            return 0, b""
        finally:
            if there:
                there.close()

    def asked(self, path: str) -> str:
        status, body = self.fetched(path)
        return f"{status}, {len(body)} bytes" if status else "hung up"

    def in_step(self, room: cinema_line.Room) -> int:
        """Whether its socket would be opened, which is a 101."""
        return self.fetched(room.path + "clock", **CLOCK)[0]

    def kept(self, asks: str, path: str, **headers: str) -> tuple[float, bytes]:
        """How long its line is kept once it has said so much and says no
        more, and what it heard."""
        line, began, heard = self._line().sock, time.monotonic(), b""
        cookies = "; ".join(f"{name}={value}" for name, value in self._kept.items())
        said = {"Host": NAME, "Cookie": cookies, **headers}
        line.sendall("".join([f"{asks} {path} HTTP/1.1\r\n", *(f"{name}: {value}\r\n" for name, value in said.items()), "\r\n"]).encode())
        with contextlib.suppress(OSError), line:
            while more := line.recv(65536):
                heard += more
        return time.monotonic() - began, heard

    def signed_in(self, room: cinema_line.Room, who: str) -> int:
        """Discord's question answered as `who`, whose number is the code."""
        self.fetched(room.path + "in")
        state = parse_qs(urlsplit(self.sent_to).query)["state"][0]
        status, _ = self.fetched("/back?" + urlencode({"code": who, "state": state}))
        return status if self.sent_to == room.path else self.fetched(self.sent_to)[0]


def a_signers_question(port: int) -> bool:
    """Whether somebody gets in as only the one who signs its certificate
    does, while that is being fetched."""
    tls = ssl.create_default_context()
    tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
    tls.set_alpn_protocols(["acme-tls/1"])
    try:
        with tls.wrap_socket(socket.create_connection(("127.0.0.1", port), 30), server_hostname=NAME):
            return True
    except OSError:
        return False


def an_evening(there: cinema_line.Cinema, port: int, ended: threading.Event, door: bool) -> bool:
    began = time.monotonic()
    print("there already:", there.how())
    room = there.open("A film", [1, 2], [1], time.time() + (20 if door else 3), poster=POSTER)
    print(f"opened after {time.monotonic() - began:.2f} s:", room)
    guest, stranger = Browser(port, door), Browser(port, door)
    while door and not guest.fetched(room.path)[0] and time.monotonic() - began < 10:
        time.sleep(0.05)
    print(f"its link answers after {time.monotonic() - began:.2f} s")
    came = {"with its link": guest.asked(room.path), "without": guest.asked("/"), "with another's": guest.asked(f"/{'x' * 43}/")}
    signed_in = guest.signed_in(room, "2"), stranger.signed_in(room, "3"), stranger.signed_in(room, "nobody")
    print("signed in, somebody named, somebody else, and with a code that is nobody's:", signed_in)
    clock = guest.in_step(room), stranger.in_step(room)
    print("the clock's socket, for one and for the other:", clock)
    pages = ["watch.js" in browser.fetched(room.path)[1].decode() for browser in (guest, stranger)]
    pages += [browser.fetched(room.path + "site/watch.js")[0] for browser in (guest, stranger)]
    print("the page to watch on, and what runs in it:", pages)
    posters = [browser.fetched(room.path + "poster.jpg") for browser in (guest, stranger)]
    print("the film's poster, for one and for the other:", [(status, len(body)) for status, body in posters])
    others = True
    if door:
        with ThreadPoolExecutor() as beside:
            stays = beside.submit(guest.kept, "GET", room.path + "clock", **CLOCK)
            stalls = beside.submit(stranger.kept, "POST", "/", **{"Content-Length": "5", "Expect": "100-continue"})
            signer = a_signers_question(port)
        (long, heard), (short, answer) = stays.result(), stalls.result()
        print(f"a guest's clock went on for {long:.1f} s, and said goodbye: {b'"bye"' in heard}")
        print(f"a request that never ends was kept for {short:.1f} s, and heard {len(answer)} bytes; its signer's question was let in: {signer}")
        others = long > 12 and b'"bye"' in heard and short < 12 and not answer and not signer
    ended.wait(20)
    if door:
        time.sleep(3)       # the desk closes the port once it has heard, and the goodbyes are through
    came["after its hour"] = guest.asked(room.path)
    print(came)
    return came.pop("with its link").startswith("200") and set(came.values()) == {"hung up"} and signed_in == (303, 403, 403) and clock == (101, 403) \
        and pages == [True, False, 200, 403] and posters[0] == (200, POSTER) and posters[1][0] != 200 and ended.is_set() and others


def a_film(there: cinema_line.Cinema, port: int, path: str, lasts: float, door: bool) -> bool:
    began = time.monotonic()

    def said(*what: object) -> None:
        print(f"{time.monotonic() - began:6.2f} s", *what)

    what = {"size": os.path.getsize(path), "lasts": lasts, "needs": 3 * os.path.getsize(path),
            "picture": {"track": 0, "codec": "h264", "original": True, "bright": "", "plain": True},
            "made": [{"name": "small", "width": 1280, "height": 720, "kbps": 3000}],
            "sounds": [{"track": 1, "channels": 6, "name": "Its sound", "language": ""}], "words": []}
    said("room for", there.space() // 10**9, "GB more")
    film = there.cut("1", path, what)
    said(film)
    room = there.open("A film", [1], [1], time.time() + 600, film.id)
    at, guest = room.path + "film/", Browser(port, door)
    while door and not guest.fetched(room.path)[0] and time.monotonic() - began < 60:
        time.sleep(0.05)
    said("without a pass:", guest.fetched(at + "master.m3u8")[0], "and signed in:", guest.signed_in(room, "1"))
    # The first pictures may take longer than it lets anybody wait.
    while (answer := guest.fetched(at + "master.m3u8"))[0] == 503 and time.monotonic() - began < 60:
        said("not yet")
    status, master = answer
    said("its list:", status)
    print(master.decode())
    good = status == 200
    for name in ("original", "small", "wide-1", "two-1"):
        for k in ("head.mp4", "0.m4s", "9.m4s"):
            status, body = guest.fetched(f"{at}{name}/{k}")
            said(name, k, status, len(body), "bytes")
            good = good and status == 200 and len(body) > 100
    while set((now := there.how().films[0]).done.values()) != {1.0} and time.monotonic() - began < 240:
        time.sleep(1)
    said("all cut:", now)
    there.end(room.id)
    said("after its evening:", there.how())
    return good and not now.broken and there.how().films == []


def the_door(app: str, person: str | None) -> int:
    """The real sign-in, on this PC alone."""
    from cinema import films
    from cinema.__main__ import LOOP, run
    word, up = secrets.token_hex(32), threading.Event()
    doors = socket.create_server(("127.0.0.1", 0)), socket.create_server(("127.0.0.1", PORT))
    address = doors[0].getsockname()

    def beside() -> None:
        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(word, *doors, films.Films(Path(folder), ("none",)), asyncio.Event(), up.set), loop_factory=LOOP)

    threading.Thread(target=beside, daemon=True).start()
    if not up.wait(10):
        return 1
    ended = threading.Event()
    there = cinema_line.Cinema(address, word, lambda over: (print(f"It is over: {over.came} came in."), ended.set()))
    there.door = cinema_line.Door(app, f"http://127.0.0.1:{PORT}")
    room = there.open("A trial of the door", [person or 1], [], time.time() + 600)
    print(f"For ten minutes, on this PC:\n\n    http://127.0.0.1:{PORT}{room.path}\n\nCtrl+C ends it.")
    try:
        while not ended.wait(0.5):
            pass
    except KeyboardInterrupt:
        there.end(room.id)
    return 0


def main(port: int, door: bool = False) -> int:
    ended = threading.Event()
    there = cinema_line.Cinema(
        ("127.0.0.1", int(os.environ["FRITZ_TRY_CINEMA"])), os.environ["FRITZ_TRY_WORD"],
        lambda over: (print("he is told:", over), ended.set()), lambda door, code, secret: code if code.isdigit() else None)
    there.door = HERE
    good = an_evening(there, port, ended, door)
    if path := os.environ.get("FRITZ_TRY_FILM"):
        good = a_film(there, port, path, float(os.environ["FRITZ_TRY_LASTS"]), door) and good
    print("as it should be" if good else "NOT as it should be")
    return 0 if good else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["sign-in"]:
        sys.exit(the_door(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    # The page's own door, or the one people come by.
    sys.exit(main(int(sys.argv[-1]), len(sys.argv) > 2))
