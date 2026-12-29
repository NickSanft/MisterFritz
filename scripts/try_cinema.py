"""Try the cinema the desktop app runs, from Fritz's side (plan 29, C18, C19).

    cargo test --features custom-protocol --lib -- --ignored --nocapture the_real_cinema

in desktop/src-tauri, with FRITZ_BRAIN_PACK at a pack with the cinema in it,
runs it in its box and this beside it, as the desktop app runs Fritz: with
CINEMA_ADDRESS and CINEMA_WORD in its environment, and the port of the page's
door on the command line. It opens an evening, asks for its page with and
without the evening's link, and lets it end by its hour.

With FRITZ_TRY_FILM at a film (its picture H.264, its first track, and its
sound the second), FRITZ_TRY_LASTS (its seconds) and FRITZ_TRY_FFMPEG at an
ffmpeg.exe, it has that cut as well, and fetches some of every rung as a player
does.
"""
from __future__ import annotations

import http.client
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cinema_line  # noqa: E402


def fetched(port: int, path: str) -> tuple[int, bytes]:
    """0 where it is hung up on."""
    there = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        there.request("GET", path)
        answer = there.getresponse()
        return answer.status, answer.read()
    except (http.client.RemoteDisconnected, ConnectionError):
        return 0, b""
    finally:
        there.close()


def asked(port: int, path: str) -> str:
    status, body = fetched(port, path)
    return f"{status}, {len(body)} bytes" if status else "hung up"


def an_evening(there: cinema_line.Cinema, port: int, ended: threading.Event) -> bool:
    began = time.monotonic()
    print("there already:", there.how())
    room = there.open("A film", [1, 2], [1], time.time() + 2)
    print(f"opened after {time.monotonic() - began:.2f} s:", room)
    came = {"with its link": asked(port, room.path), "without": asked(port, "/"), "with another's": asked(port, f"/{'x' * 43}/")}
    ended.wait(10)
    came["after its hour"] = asked(port, room.path)
    print(came)
    return came.pop("with its link").startswith("200") and set(came.values()) == {"hung up"} and ended.is_set()


def a_film(there: cinema_line.Cinema, port: int, path: str, lasts: float) -> bool:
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
    at = room.path + "film/"
    # The first pictures may take longer than it lets anybody wait.
    while (answer := fetched(port, at + "master.m3u8"))[0] == 503 and time.monotonic() - began < 60:
        said("not yet")
    status, master = answer
    said("its list:", status)
    print(master.decode())
    good = status == 200
    for name in ("original", "small", "wide-1", "two-1"):
        for k in ("head.mp4", "0.m4s", "9.m4s"):
            status, body = fetched(port, f"{at}{name}/{k}")
            said(name, k, status, len(body), "bytes")
            good = good and status == 200 and len(body) > 100
    while set((now := there.how().films[0]).done.values()) != {1.0} and time.monotonic() - began < 240:
        time.sleep(1)
    said("all cut:", now)
    there.end(room.id)
    said("after its evening:", there.how())
    return good and not now.broken and there.how().films == []


def main(port: int) -> int:
    ended = threading.Event()
    there = cinema_line.cinema()
    if there is None:
        print("CINEMA_ADDRESS and CINEMA_WORD aren't set.")
        return 2
    there._tell = lambda over: (print("he is told:", over), ended.set())
    good = an_evening(there, port, ended)
    if path := os.environ.get("FRITZ_TRY_FILM"):
        good = a_film(there, port, path, float(os.environ["FRITZ_TRY_LASTS"])) and good
    print("as it should be" if good else "NOT as it should be")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
