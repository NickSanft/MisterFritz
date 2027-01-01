#!/usr/bin/env python3
"""Try Google's parts in a brain pack, as the desktop app has them (plan 25,
W5).

    python scripts/try_google_parts.py PACK [--parts DIR]

PACK is a brain pack (scripts/build_brain_pack.py). Each wheel that
desktop/google-assets.json pins is fetched from PyPI, checked by its size and
SHA-256, and unpacked into a folder of its own as the desktop app unpacks it
(google_parts.rs): what a package's pins leave out stays out, and the whole
comes to the size pinned. Then the pack's own Python, its ._pth and all, runs
the brain's google_mcp.load(), which starts workspace-mcp from that folder by
its launcher and lists its tools, as the brain does when it starts: no
sign-in, and no call to Google. They are to be the tools he offers, by name.
And the launcher's sys.path is to find mcp, pydantic and workspace-mcp's main
in that folder, never among the pack's own packages.

For GitHub's machine, where the installer is tried
(.github/workflows/installer.yml). --parts keeps the wheels for the next try.

Standard library only, Python 3.12 or later.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import build_brain_pack as pack

PINS = pack.REPO / "desktop" / "google-assets.json"
# What he offers of workspace-mcp 2.8.0 for Gmail, Drive and Calendar,
# read-only: its 18 tools there, less the three google_mcp withholds.
OFFERED = frozenset({
    "check_drive_file_public_access", "get_drive_file_content", "get_drive_file_permissions",
    "get_drive_shareable_link", "get_events", "get_gmail_message_content", "get_gmail_messages_content_batch",
    "get_gmail_thread_content", "get_gmail_threads_content_batch", "list_calendars", "list_drive_items",
    "list_gmail_labels", "query_freebusy", "search_drive_files", "search_gmail_messages",
})
# What is to come from his folder, never the pack: the MCP and pydantic it
# speaks with, and workspace-mcp itself.
FROM_THE_FOLDER = ("mcp", "pydantic", "main")
# How the launcher ends (google_mcp.LAUNCHER): the probe ends otherwise.
LAUNCHED = "from main import main;sys.exit(main())"
PROBE = "import mcp,pydantic,main;print(json.dumps({m.__name__:m.__file__ for m in (mcp,pydantic,main)}))"
# Placeholders: listing needs a client set, and calls none of it.
SETTINGS = {"GOOGLE_MCP_ENABLED": "true", "GOOGLE_USER_EMAIL": "owner@example.com",
            "GOOGLE_OAUTH_CLIENT_ID": "1-trial.apps.googleusercontent.com",
            "GOOGLE_OAUTH_CLIENT_SECRET": "GOCSPX-trial"}
# What the pack's Python runs: the brain's own load, then what it loaded and
# the launcher it started workspace-mcp by.
LISTING = ("import json,google_docs,google_mcp;"
           "n=google_mcp.load();"
           "print(json.dumps({'count':n,'names':sorted(google_mcp.tools()),'launcher':google_mcp.LAUNCHER,"
           "'his_own':[google_mcp.GLANCE_TOOL,google_docs.TOOL]}))")
# Starting workspace-mcp, and its 90 or so packages read for the first time.
LONG = 300


class Failed(Exception):
    """Google's parts don't run in the pack as the desktop app runs them."""


def place(name: str, leave_out: list[str]) -> list[str] | None:
    """An entry's path in the folder, as google_parts.rs places it: None
    when its top folder is left out (in any case, and as Windows names it,
    without trailing dots and spaces). An absolute path, a drive or stream,
    or a climb is refused."""
    whole = name.replace("\\", "/")
    parts = [p for p in whole.split("/") if p not in ("", ".")]
    if whole.startswith("/") or ":" in whole or ".." in parts:
        raise Failed(f"an entry goes outside its folder: {name!r}")
    if parts and any(left.lower() == parts[0].rstrip(". ").lower() for left in leave_out):
        return None
    return parts


def desk_reads(z: zipfile.ZipFile) -> None:
    """Refused as voice_fetch.rs's entries and read_entry refuse a zip: a
    zip64, a name that isn't UTF-8, or an entry encrypted, or packed other
    than stored or deflated."""
    if len(z.infolist()) >= 0xFFFF or z.start_dir >= 0xFFFF_FFFF:
        raise Failed("it is a zip64, which the desk doesn't read")
    for info in z.infolist():
        name = info.orig_filename
        if not info.flag_bits & 0x800:
            try:
                name.encode("cp437").decode("utf-8")
            except UnicodeError:
                raise Failed(f"an entry's name isn't UTF-8: {name!r}") from None
        if info.flag_bits & 1:
            raise Failed(f"{name} is encrypted")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise Failed(f"{name} is packed in a way the desk doesn't read ({info.compress_type})")
        if max(info.file_size, info.compress_size, info.header_offset) >= 0xFFFF_FFFF:
            raise Failed(f"{name} needs a zip64, which the desk doesn't read")


def unpack(wheel: Path, into: Path, leave_out: list[str]) -> None:
    """The wheel, in `into`, where place has each entry; every entry is
    checked before anything is written."""
    with zipfile.ZipFile(wheel) as z:
        desk_reads(z)
        entries = [(info, place(info.filename, leave_out)) for info in z.infolist()]
        for info, parts in entries:
            if parts is None:
                continue
            target = into.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not parts:
                raise Failed(f"{wheel.name} has a file where its folder should be")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))


def held(folder: Path) -> int:
    """Its files' bytes, without what Python keeps of them as it runs
    (__pycache__), as voice_fetch.rs's held counts them."""
    total = 0
    for at, folders, files in os.walk(folder):
        folders[:] = [f for f in folders if f != "__pycache__"]
        total += sum(os.path.getsize(os.path.join(at, f)) for f in files)
    return total


def long_form(path: Path) -> Path:
    """The path as Windows takes one longer than 260 characters."""
    whole = str(path.resolve())
    return Path("\\\\?\\" + whole) if sys.platform == "win32" and not whole.startswith("\\\\?\\") else path


def fetch_and_unpack(pins: dict, parts: Path, lib: Path) -> int:
    """Every pinned wheel, fetched and checked, unpacked into lib: how many
    bytes that came to, which is to be what was pinned."""
    for p in pins["packages"]:
        wheel = pack.fetch(pack.Part(p["name"], p["size"], p["sha256"], p["url"]), parts)
        unpack(wheel, long_form(lib), p["leave_out"])
    got = held(long_form(lib))
    if got != pins["unpacked"]:
        raise Failed(f"they came to {got} bytes unpacked, not the {pins['unpacked']} pinned")
    return got


def probe_of(launcher: str) -> str:
    """The launcher, ending with the probe in place of workspace-mcp's own
    start: so its sys.path, and nothing else, decides where they come from."""
    if not launcher.endswith(LAUNCHED):
        raise Failed("google_mcp's launcher doesn't end by starting workspace-mcp's main")
    return launcher[: -len(LAUNCHED)] + PROBE


def check_listed(listed: dict) -> None:
    """The tools he loaded are those he offers, by name; the two that are
    his own, his glance at the day and his review of a doc, are beside them."""
    names = set(listed["names"]) - set(listed["his_own"])
    if missing := OFFERED - names:
        raise Failed(f"workspace-mcp didn't list {', '.join(sorted(missing))}")
    if more := names - OFFERED:
        raise Failed(f"he would offer {', '.join(sorted(more))} too")
    lost = sorted(set(listed["his_own"]) - set(listed["names"]))
    if listed["count"] != len(OFFERED) or lost:
        raise Failed(f"he loaded {listed['count']} of Google's tools, {'without ' + ' and '.join(lost) if lost else 'and his own'}")


def _within(path: str, folder: str) -> bool:
    """Whether path is in folder, both by their long names (a short one,
    RUNNER~1, is another spelling of the same) and in any case."""
    path, folder = (os.path.normcase(os.path.realpath(p)) for p in (path, folder))
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:  # another drive
        return False


def check_origins(origins: dict, lib: Path) -> None:
    """Each module the launcher imported is his folder's, not the pack's
    (nor anywhere else)."""
    for name in FROM_THE_FOLDER:
        where = origins.get(name)
        if not where or not _within(where, str(lib)):
            raise Failed(f"{name} came from {where}, not his folder")


def _run(python: Path, args: list[str], env: dict[str, str], cwd: Path) -> tuple[dict, str]:
    """What the pack's Python printed last, as JSON, and what it said on
    stderr (the brain's log among it)."""
    done = subprocess.run([python, *args], cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=LONG)
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        raise Failed(f"the pack's Python ended with {done.returncode}: {done.stderr.strip()[-2000:]}")
    return json.loads(lines[-1]), done.stderr


def trial(python: Path, app: Path, parts: Path | None = None) -> None:
    """Google's parts, fetched and unpacked as the desktop app would, run
    by the pack's Python at `python`, with his code in `app`."""
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="google-trial-", ignore_cleanup_errors=True) as t:
        # Its long name: GitHub's machine's TEMP is a short one (RUNNER~1).
        tmp = Path(t).resolve()
        google, home, tokens = tmp / "google", tmp / "home", tmp / "tokens"
        home.mkdir()
        got = fetch_and_unpack(pins, parts or tmp / "wheels", google / "lib")
        print(f"  unpacked {len(pins['packages'])} packages: {got / 1e6:.0f} MB, as pinned")
        # PYTHONPATH reaches his code where the Python has no ._pth (a venv
        # standing in for the pack); the pack's ._pth ignores it.
        env = pack._environment(tmp, FRITZ_HOME=str(home), FRITZ_GOOGLE=str(google),
                                GOOGLE_MCP_CREDENTIALS_DIR=str(tokens), PYTHONPATH=str(app), **SETTINGS)
        said = ""
        try:
            listed, said = _run(python, ["-X", "utf8", "-c", LISTING], env, tmp)
            check_listed(listed)
        except Failed:
            # load() keeps why it failed to the brain's log, which is this.
            print(said[-4000:], file=sys.stderr)
            log = tokens / "workspace-mcp.log"
            if log.is_file():
                print(log.read_text(encoding="utf-8", errors="replace")[-4000:], file=sys.stderr)
            raise
        print(f"  he loaded {listed['count']} of Google's tools from his folder, by its launcher")
        origins, _ = _run(python, ["-I", "-S", "-c", probe_of(listed["launcher"]), str(google / "lib")], env, tmp)
        check_origins(origins, google / "lib")
        print(f"  {', '.join(FROM_THE_FOLDER)}: his folder's, not the pack's")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pack", type=Path, help="a brain pack, as build_brain_pack.py makes one")
    parser.add_argument("--parts", type=Path, help="where the wheels are kept, for the next try")
    args = parser.parse_args(argv)
    python = args.pack / "python" / "python.exe"
    if not python.is_file():
        print(f"{args.pack} isn't a brain pack: it has no python\\python.exe", file=sys.stderr)
        return 2
    print("Google's parts, as the desktop app has them:")
    try:
        trial(python, args.pack / "app", args.parts)
    except (Failed, pack.PackError, subprocess.TimeoutExpired, OSError, ValueError) as e:
        print(f"Google's parts don't run in the pack: {e}", file=sys.stderr)
        return 1
    print("Google's parts run in the pack.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
