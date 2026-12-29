"""Try the cinema the desktop app runs, from Fritz's side (plan 29, C18).

    cargo test --features custom-protocol -- --ignored --nocapture the_real_cinema

in desktop/src-tauri, with FRITZ_BRAIN_PACK at a pack with the cinema in it,
runs it in its box and this beside it, as the desktop app runs Fritz: with
CINEMA_ADDRESS and CINEMA_WORD in its environment, and the port of the page's
door on the command line. It opens an evening, asks for its page with and
without the evening's link, and lets it end by its hour.
"""
from __future__ import annotations

import http.client
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cinema_line  # noqa: E402


def asked(port: int, path: str) -> str:
    there = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        there.request("GET", path)
        answer = there.getresponse()
        return f"{answer.status}, {len(answer.read())} bytes"
    except (http.client.RemoteDisconnected, ConnectionError):
        return "hung up"
    finally:
        there.close()


def main(port: int) -> int:
    ended = threading.Event()
    there = cinema_line.cinema()
    if there is None:
        print("CINEMA_ADDRESS and CINEMA_WORD aren't set.")
        return 2
    there._tell = lambda over: (print("he is told:", over), ended.set())
    began = time.monotonic()
    print("open already:", there.how())
    room = there.open("A film", [1, 2], [1], time.time() + 2)
    print(f"opened after {time.monotonic() - began:.2f} s:", room)
    came = {"with its link": asked(port, room.path), "without": asked(port, "/"), "with another's": asked(port, f"/{'x' * 43}/")}
    ended.wait(10)
    came["after its hour"] = asked(port, room.path)
    print(came)
    good = came.pop("with its link").startswith("200") and set(came.values()) == {"hung up"} and ended.is_set()
    print("as it should be" if good else "NOT as it should be")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
