"""Try the cinema's clock with many guests at once (plan 29, C22).

    python scripts/try_cinema_clock.py [guests]

Fifty of them, unless told otherwise: the page's own half of the clock
(desktop/src/cinema/inStep.ts) with pretend players, in one Node (22.18 or
later), and the cinema's real server here. Each has a line of its own between
the two that is slow and uneven, some worse than others; three of those break
now and then, and one guest never takes a thing it is sent. Somebody plays,
jumps, pauses and has everyone waited for. It takes a minute, prints how far
apart they are at each step, and wants nothing of Fritz's or Plex's, and
nobody outside this PC.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cinema import page as pages  # noqa: E402
from cinema.__main__ import LOOP  # noqa: E402
from cinema.rooms import Rooms  # noqa: E402

ADDRESS = "https://cinema.example"
SECONDS = 62.0
BREAK = 3               # lines
SPREAD_S = 0.15         # as far apart as nine in ten may be from the middle


class Way:
    """One way of a line: so long at the least, mostly a little longer, and
    at times much longer; what it carries stays in its order."""

    def __init__(self, least: float, more: float) -> None:
        self._least, self._more, self._last = least, more, 0.0

    async def carry(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        on_its_way: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()

        async def arrives() -> None:
            while True:
                when, some = await on_its_way.get()
                await asyncio.sleep(max(0.0, when - time.perf_counter()))
                writer.write(some)
                await writer.drain()

        arriving = asyncio.create_task(arrives())
        try:
            while some := await reader.read(4096):
                late = random.uniform(0.3, 2.0) if random.random() < 0.03 else 0.0
                self._last = max(self._last, time.perf_counter() + self._least + random.expovariate(1 / self._more) + late)
                on_its_way.put_nowait((self._last, some))
        finally:
            arriving.cancel()


async def a_line(to: int, up: Way, down: Way, breaks: bool) -> int:
    """The port of a line to that one."""
    async def met(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        there, theirs = await asyncio.open_connection("127.0.0.1", to)
        ways = [asyncio.create_task(up.carry(reader, theirs)), asyncio.create_task(down.carry(there, writer))]
        await asyncio.wait(ways, timeout=random.uniform(8, 20) if breaks else None, return_when=asyncio.FIRST_COMPLETED)
        for one in ways:
            one.cancel()
        await asyncio.gather(*ways, return_exceptions=True)
        for one in (writer, theirs):
            one.transport.abort()

    line = await asyncio.start_server(met, "127.0.0.1", 0)
    return line.sockets[0].getsockname()[1]


async def main(many: int) -> int:
    rooms = Rooms()

    async def nobody(*_: object) -> None:
        return None

    door = socket.create_server(("127.0.0.1", 0))
    server = pages.server(rooms, nobody)
    serving = await pages.serve(server, door)
    people = [str(n + 1) for n in range(many)]
    room = rooms.open("A trial of the clock", people, people[:1], time.time() + 600, "4711", ADDRESS)
    room.clock.lasts = 7200.0
    port, path = door.getsockname()[1], f"{room.path}clock"

    def headers(person: str) -> dict[str, str]:
        return {"cookie": f"{pages._pass(room)}={room.guests.let_in(person)}", "origin": ADDRESS}

    guests = []
    for n, person in enumerate(people):
        least = random.uniform(0.005, 0.12)
        up, down = (Way(least * random.uniform(0.7, 1.4), random.uniform(0.002, 0.05)) for _ in range(2))
        through = await a_line(port, up, down, breaks=0 < n <= BREAK)
        starts, slowest = random.uniform(0.02, 0.15), random.uniform(0.2, 1.5)
        guests.append({"url": f"ws://127.0.0.1:{through}{path}", "headers": headers(person), "ahead": random.uniform(0, 1e6),
                       "slow": random.uniform(-5e-5, 5e-5), "starts": starts, "jumps": [0.1, slowest], "drift": random.uniform(-1e-4, 1e-4)})
    # One who takes nothing: it shakes hands, and never reads again.
    deaf = socket.create_connection(("127.0.0.1", port))
    shakes = {"host": "cinema.example", "upgrade": "websocket", "connection": "Upgrade", "sec-websocket-version": "13",
              "sec-websocket-key": "AAAAAAAAAAAAAAAAAAAAAA==", **headers(people[-1])}
    deaf.sendall((f"GET {path} HTTP/1.1\r\n" + "".join(f"{name}: {value}\r\n" for name, value in shakes.items()) + "\r\n").encode())

    def host(after: float, what: str, **do: object) -> dict:
        return {"after": after, "what": what, "guest": 0, "say": do}

    def look(after: float, what: str) -> dict:
        return {"after": after, "what": what, "look": True}

    last = many - 1
    happens = [look(5, "all here"), host(5.1, "play", do="play"), look(6.6, "a second and a half on"), look(12, "seven on"),
               host(14, "a jump to 50 minutes", do="seek", at=3000), look(14.6, "meanwhile"), look(19, "five seconds on"), look(27, "thirteen on"),
               {"after": 28, "guest": last, "stall": 6}, look(31, "while one stalls"),
               host(36, "pause", do="pause"), look(38, "standing"), host(38.1, "play", do="play"), look(39.6, "a second and a half on"), look(43, "five on"),
               host(43.1, "wait for everyone", do="wait", on=True), {"after": 45, "guest": last - 1, "stall": 4}, look(47, "while they are waited for"),
               look(53, "four seconds after it is back"), look(60, "at the end")]
    node = await asyncio.create_subprocess_exec(shutil.which("node") or "node", "--no-warnings", str(REPO / "desktop/scripts/cinema-guests.mjs"),
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE) if LOOP is not asyncio.SelectorEventLoop else None
    if node is None:            # the loop the cinema runs on starts no program, on Windows
        run = subprocess.Popen([shutil.which("node") or "node", "--no-warnings", str(REPO / "desktop/scripts/cinema-guests.mjs")],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, "NODE_NO_WARNINGS": "1"})
        said, _ = await asyncio.to_thread(run.communicate, json.dumps({"guests": guests, "happens": happens, "seconds": SECONDS}).encode())
    good, waited = bool(said), 0
    for line in said.decode().splitlines():
        one = json.loads(line)
        if one["what"] == "the end":
            again = [n for n in one["opened"][1:1 + BREAK]]
            print(f"\nLines that broke were opened {again} times, the others {sorted(set(one['opened'][1 + BREAK:]))}. Out: {one['out']}. "
                  f"Jumps of each player: {min(one['jumped'])} to {max(one['jumped'])}. Goodbyes: {sorted(filter(None, one['byes'])) or 'none'}.")
            good = good and one["out"] == 0 and not any(one["byes"])
        elif "most" in one:
            waited = max(waited, one["waits"])
            print(f"{one['at']:5.1f} s  {one['what']:<32} {one['moving']:3} of {many} run, {one['guests']} counted: nine in ten within "
                  f"{one['nine_in_ten'] * 1000:4.0f} ms of the middle, {one['most'] * 1000:5.0f} ms from first to last; at {one['where']:.1f} s"
                  + (f", waiting for {one['waits']}" if one["waits"] else ""))
            if one["what"] in ("seven on", "thirteen on", "five on", "at the end"):
                good = good and one["nine_in_ten"] < SPREAD_S and one["moving"] >= many - 1
            if one["what"] == "while they are waited for":      # one may not have heard yet
                good = good and one["waits"] > 0 and one["moving"] <= 1
        else:
            print(f"{one['at']:5.1f} s  * {one['what']}")
    there = len(room.clock.followers)
    print(f"A start waited for {waited} at the most. The one who takes nothing is {'there, and nobody waits for them' if there else 'gone'}.")
    deaf.close()
    server.should_exit = True
    await serving
    print("as it should be" if good and math.isfinite(room.clock.at) else "NOT as it should be")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 50), loop_factory=LOOP))
