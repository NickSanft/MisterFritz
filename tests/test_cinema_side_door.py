"""cinema/side_door.py: plans/29-plex-watch-together.md, C21. What comes from
outside comes in by a socket with a file for its address, and is served there
as at the page's own door."""
import asyncio
import contextlib
import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from cinema import __main__ as program
from cinema import page
from test_cinema import DOOR, REPO, WORD, _get, _rooms_of, _Running, _the_one_that_runs, hello, pass_for


class _Address(ctypes.Structure):
    _fields_ = [("family", ctypes.c_ushort), ("path", ctypes.c_char * 108)]


def _made(path, listens):
    """As the desk app opens one, and the web server calls it. Windows has
    them, and its Python doesn't."""
    if os.name != "nt":
        made = socket.socket(socket.AF_UNIX)
        if listens:
            made.bind(str(path))
            made.listen(50)
        else:
            made.connect(str(path))
        return made
    socket.socket().close()             # Winsock is awake only once something was asked of it
    winsock = ctypes.WinDLL("ws2_32")
    winsock.socket.restype = ctypes.c_size_t
    one, there = ctypes.c_size_t(winsock.socket(1, 1, 0)), _Address(1, str(path).encode())
    for what, *args in ([("bind", ctypes.byref(there), ctypes.sizeof(there)), ("listen", 50)] if listens
                        else [("connect", ctypes.byref(there), ctypes.sizeof(there))]):
        if getattr(winsock, what)(one, *args):
            why = winsock.WSAGetLastError()
            winsock.closesocket(one)
            raise ConnectionError(f"{what}: {why}")
    return socket.socket(fileno=one.value)


def _says(path, said, most=None):
    """All it answers to `said`, or its first so many bytes; None if it hangs
    up without one."""
    with _made(path, False) as line:
        line.settimeout(10)
        got = b""
        with contextlib.suppress(ConnectionError):
            line.sendall(said)
            while (most is None or len(got) < most) and (piece := line.recv(65536)):
                got += piece
    return got or None


class TestTheSideDoor(_Running):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.way = self.folder / "in.sock"
        self.said = []
        web = next(o for o in _servers(self.run_))
        self.side = program.SideDoor(web, _made(self.way, True))
        self.addCleanup(lambda: self.side._door.fileno() < 0 or self.side.close())

    async def _says(self, *what, **how):
        return await asyncio.to_thread(_says, self.way, *what, **how)

    async def test_the_same_page_is_there_and_nobody_without_the_word_is_answered(self):
        reader, writer, _ = await self._line()
        room = await self._open(reader, writer)
        for path in ("/", "/x", room["path"][:-2] + "/", "/back", "/back?state=x.y&code=1"):
            self.assertIsNone(await self._says(_get(path)), path)
        self.assertIsNone(await self._says(b"\x16\x03\x01 rubbish\r\n\r\n"))
        self.assertTrue((await self._says(_get(room["path"], "Connection: close"))).startswith(b"HTTP/1.1 200"))
        there = _rooms_of(self.run_).of(room["room"])
        got = await self._says(_get(room["path"] + "site/watch.js", "Connection: close", pass_for(there)))
        self.assertTrue(got.endswith(b"/* watch.js */"), got)

    async def test_many_at_once_and_its_lines_count_with_the_pages_own(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]
        got = await asyncio.gather(*(self._says(_get(path, "Connection: close")) for _ in range(20)))
        self.assertTrue(all(one.startswith(b"HTTP/1.1 200") for one in got))
        with patch.object(page, "MOST_LINES", 1), patch.object(page, "PATIENCE", 30):
            line = await asyncio.to_thread(_made, self.way, False)
            await asyncio.sleep(0.2)
            self.assertIsNone(await self._raw(self.page, _get(path, "Connection: close")), "one too many")
            line.close()

    async def test_somebody_who_goes_at_once_is_in_nobodys_way(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]

        def come_and_go():
            for _ in range(200):
                _made(self.way, False).close()

        await asyncio.to_thread(come_and_go)
        self.assertTrue((await self._says(_get(path, "Connection: close"))).startswith(b"HTTP/1.1 200"))

    async def test_the_clocks_socket_opens_there(self):
        reader, writer, _ = await self._line()
        room = await self._open(reader, writer)
        there = _rooms_of(self.run_).of(room["room"])
        got = await self._says(_get(room["path"] + "clock", "Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13",
                                    "Sec-WebSocket-Key: " + "A" * 22 + "==", f"Origin: {DOOR['address']}", pass_for(there)), most=20)
        self.assertTrue(got.startswith(b"HTTP/1.1 101"), got)

    async def test_closed_nobody_comes_in(self):
        reader, writer, _ = await self._line()
        path = (await self._open(reader, writer))["path"]
        self.side.close()
        with self.assertRaises(OSError):
            await self._says(_get(path))


def _servers(running):
    yield running.get_coro().cr_frame.f_locals["web"]


@unittest.skipUnless(os.name == "nt", "a socket is handed on so by Windows alone")
class TestTheProgram(unittest.TestCase):
    def test_it_is_handed_in_and_the_words_are_told(self):
        """All as the desk app does it."""
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        way = Path(folder.name) / "in.sock"
        doors = {"fritz": socket.create_server(("127.0.0.1", 0)), "page": socket.create_server(("127.0.0.1", 0)), "side": _made(way, True)}
        port = doors["fritz"].getsockname()[1]
        p = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-X", "utf8", str(REPO / "cinema" / "__main__.py")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join(one for one in sys.path if one.endswith("site-packages"))})
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.kill)
        shared = {whose: door.share(p.pid).hex() for whose, door in doors.items()}
        p.stdin.write(json.dumps({"word": WORD, "doors": shared, "converter": "Z:\\none.exe"}).encode() + b"\n")
        p.stdin.flush()
        said = b""

        def until(start):
            nonlocal said
            while True:
                line = p.stdout.readline()
                self.assertTrue(line, said)
                if line.startswith(start):
                    return line
                said += line

        until(program.READY.encode())
        for door in doors.values():
            door.close()
        with socket.create_connection(("127.0.0.1", port), 10) as line, line.makefile("rwb") as f:
            def say(what):
                f.write(json.dumps(what).encode() + b"\n")
                f.flush()
                return json.loads(f.readline())
            say(hello())
            ask = {"n": 1, "ask": "open", "title": "Sintel", "people": ["1"], "hosts": [], "until": time.time() + 60, **DOOR}
            one, two = (say(ask)["yes"] for _ in range(2))
            told = [json.loads(until(program.ROOMS.encode())[len(program.ROOMS):]) for _ in range(2)]
            words = [room["path"].strip("/") for room in (one, two)]
            self.assertEqual(told, [words[:1], words])
            self.assertTrue(_says(way, _get(one["path"], "Connection: close")).startswith(b"HTTP/1.1 200"))
            self.assertIsNone(_says(way, _get("/")))
            say({"n": 2, "ask": "end", "room": one["room"]})
            self.assertEqual(json.loads(until(program.ROOMS.encode())[len(program.ROOMS):]), words[1:])
        p.stdin.close()
        self.assertEqual(json.loads(until(program.ROOMS.encode())[len(program.ROOMS):]), [], "its end closes the door, too")
        said += p.stdout.read()
        self.assertEqual(p.wait(30), 0, said)
        for word in words:
            self.assertNotIn(word.encode(), said, "it is in that line alone")


if __name__ == "__main__":
    unittest.main()
