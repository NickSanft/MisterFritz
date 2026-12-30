"""Run the cinema: the desk app does, with nothing on the command line.

    python <the folder cinema/ is in>/cinema/__main__.py

It is given all it has over its standard input, as one line of JSON: the word
it shares with Fritz, its doors, which Windows makes listening sockets of
again (`socket.fromshare`), and where ffmpeg is or will be. Nothing of that is
in a file, the command line or its environment. It prints `READY` once they are
listened at, and stops when its standard input closes: the desk app is done
with it, or gone.

It also prints the words of the evenings that are on, whenever that changes,
after `ROOMS`. The desk app keeps that line out of the log: it has the web
server at the forwarded port ask for one of them (cinema_door.rs).
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path
from typing import Collection

if not __package__:
    # Run by its file, from a box that can't look into the folder above it:
    # the package is found by its own folder alone, and whatever lies beside
    # that isn't.
    _here = Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location("cinema", _here / "__init__.py", submodule_search_locations=[str(_here)])
    _package = importlib.util.module_from_spec(_spec)
    sys.modules["cinema"] = _package
    _spec.loader.exec_module(_package)
    __package__ = "cinema"

from . import page as pages  # noqa: E402  (the package has to be there first)
from .films import Films  # noqa: E402
from .rooms import Rooms  # noqa: E402
from .side_door import SideDoor  # noqa: E402
from .talk import Talk  # noqa: E402

READY = "The cinema is ready."
ROOMS = "rooms "
# Not Windows' usual loop: that one closes a door for good when somebody hangs
# up before he is let in, and goes on as if nothing had happened. This one
# holds 511 lines at most, which `page.MOST_LINES` and `talk.MOST_STRANGERS`
# are well under. It can start no program: ffmpeg is started from the threads
# that wait for it (film.py).
LOOP = asyncio.SelectorEventLoop
_FIRST_LINE = 16 * 1024

logger = logging.getLogger("cinema")


def _first_line(stdin: int) -> bytes:
    said = b""
    while not said.endswith(b"\n"):
        piece = os.read(stdin, _FIRST_LINE)
        said += piece
        if not piece or len(said) > _FIRST_LINE:
            raise SystemExit("The cinema wasn't told its word and its doors: the desk app starts it, and nobody else.")
    return said


def given(line: bytes) -> tuple[str, list[socket.socket | None], str]:
    """The word; Fritz's door, the page's, and its side door, if there is one;
    and where ffmpeg would be."""
    said = json.loads(line)
    doors = [said["doors"][whose] for whose in ("fritz", "page", "side")]
    return said["word"], [socket.fromshare(bytes.fromhex(door)) if door else None for door in doors], said["converter"]


def tell(words: Collection[str]) -> None:
    """In one piece, so that nothing of the log comes in between."""
    os.write(sys.stdout.fileno(), f"{ROOMS}{json.dumps(list(words))}\n".encode("ascii"))


async def run(word: str, fritz: socket.socket, page: socket.socket, films: Films, stop: asyncio.Event,
              ready=lambda: None, side: socket.socket | None = None, words=lambda words: None) -> None:
    """Both sides, until `stop`."""
    rooms = Rooms(words=words)
    talk = Talk(word, rooms, films)
    listening = await talk.listen(fritz)
    web = pages.server(rooms, talk.who)
    serving = await pages.serve(web, page)
    beside = SideDoor(web, side) if side else None
    keeping = asyncio.create_task(talk.keep_time())
    ready()
    asked = asyncio.create_task(stop.wait())
    # Neither of them ends by itself: one that does has failed, and what it
    # failed of is raised here, for the desk app to start another.
    await asyncio.wait({asked, serving, keeping}, return_when=asyncio.FIRST_COMPLETED)
    listening.close()
    if beside:
        beside.close()
    await talk.close()
    web.should_exit = True
    keeping.cancel()
    asked.cancel()
    await asyncio.to_thread(films.close)
    for ended in await asyncio.gather(serving, keeping, asked, return_exceptions=True):
        if isinstance(ended, Exception):
            raise ended


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("uvicorn").setLevel(logging.ERROR)
    stdin = sys.stdin.fileno()
    word, (fritz, page, side), converter = given(_first_line(stdin))
    # The box's own folder for what comes and goes, and all it may write to.
    films = Films(Path(tempfile.gettempdir()), (converter,))
    films.clear_left()

    async def until_let_go() -> None:
        stop, loop = asyncio.Event(), asyncio.get_running_loop()

        def wait() -> None:
            try:
                while os.read(stdin, 4096):
                    pass
            except OSError:
                pass
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:                    # it has stopped already
                pass

        threading.Thread(target=wait, name="lifeline", daemon=True).start()
        await run(word, fritz, page, films, stop, lambda: print(READY, flush=True), side, tell)

    asyncio.run(until_let_go(), loop_factory=LOOP)
    logger.info("The cinema is closed.")


if __name__ == "__main__":
    main()
