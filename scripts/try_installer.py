#!/usr/bin/env python3
"""Try an installer as the person who downloads it will (plan 19, I6).

    python scripts/try_installer.py INSTALLER PACK [PUBLISHED]

INSTALLER is the .exe, and PACK the brain pack it was built with. For GitHub's
machine, which is thrown away afterwards (.github/workflows/installer.yml): it
installs Fritz for whoever runs it, runs him, installs him again while he
runs, then as he updates himself, and uninstalls him. Given PUBLISHED too, the
installer people have, it puts the new one over that instead, in each way they
do. It won't start on a PC he is installed on, or has ever kept anything on,
and takes away what he kept there when it is done.

Standard library only, Python 3.12 or later, Windows only.
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import build_brain_pack as pack

EXE = "mister-fritz-desktop.exe"
# What is in his folder beside his brain, and nothing else.
BESIDE = {EXE, "uninstall.exe", "LICENSE.txt", "LICENSES.txt", "brain"}
# What he tells the installer when he updates himself (updates.rs): to show
# only how far it is, that this is an update, and to start him after.
AS_HE_UPDATES = "/P /UPDATE /R"
# What NSIS calls the copy of itself an uninstaller runs from.
UNINSTALLER = "Un.exe"
# 32,000 small files, with a virus scanner reading each.
LONG = 900
# What somebody who lives with him has chosen, none of it the default.
CHOSEN = {"brain": {"hosted": True}, "hotkeys": {"park": "Ctrl+Alt+J"}, "wallpaper": {"on": False}}
# And what he keeps for them, in tables he has had from the first.
REMEMBERED = ("trial", "kept", '{"said": "as it was"}')
REMINDER = ("trial001", "desk-trial", 0, "water the plants", "0 9 1 1 *", "2026-01-01T09:00:00+00:00")


class Failed(Exception):
    """The installer isn't fit to publish."""


class Places:
    """Where he is installed and keeps things, for whoever runs this."""

    def __init__(self, env: dict[str, str]):
        local, roaming = Path(env["LOCALAPPDATA"]), Path(env["APPDATA"])
        self.local, self.person = local, Path(env["USERPROFILE"])
        self.program = local / "Mister Fritz"
        self.settings = roaming / "com.divora.fritz"
        self.kept = local / "com.divora.fritz"
        self.shortcuts = [roaming / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Mister Fritz.lnk",
                          self.person / "Desktop" / "Mister Fritz.lnk"]

    def lived_in(self) -> list[Path]:
        return [p for p in (self.program, self.settings, self.kept) if p.exists()]


def until(what: str, done: Callable[[], bool], seconds: float) -> None:
    ends = time.monotonic() + seconds
    while not done():
        if time.monotonic() > ends:
            raise Failed(f"{what}: not after {seconds:.0f} s.")
        time.sleep(0.5)


def files_in(folder: Path) -> dict[str, int]:
    """Every file in a folder, with its size."""
    return {str(f.relative_to(folder)): f.stat().st_size for f in folder.rglob("*") if f.is_file()}


def install(installer: Path, built: Path, at: Places, switches: str = "/S") -> None:
    """Install him, and hold what is there to what the installer was made of."""
    began = time.monotonic()
    status = subprocess.run(f'"{installer}" {switches}', timeout=LONG).returncode
    if status:
        raise Failed(f"the installer failed (status {status}).")
    print(f"  installed in {time.monotonic() - began:.0f} s")
    if (there := {f.name for f in at.program.iterdir()}) != BESIDE:
        raise Failed(f"his folder has {sorted(there)}, not {sorted(BESIDE)}.")
    if missing := [s for s in at.shortcuts if not s.exists()]:
        raise Failed(f"he has no shortcut at {missing}")
    if (his := files_in(at.program / "brain")) != (made := files_in(built)):
        wrong = sorted(set(his.items()) ^ set(made.items()))
        raise Failed(f"his brain isn't the one that was built: {len(wrong)} differences, such as {wrong[:5]}")


def needs_no_visual_c(at: Places) -> None:
    """A PC with nothing but Windows hasn't Visual C++'s files, and this one
    has, so only his exe itself can say that he doesn't ask for them."""
    asked = {name for name in pack.imports(at.program / EXE) if name.startswith(("vcruntime", "msvcp"))}
    if asked:
        raise Failed(f"{EXE} needs {sorted(asked)}, which a PC may not have.")


def carries_his_voices_visual_c(at: Places) -> None:
    """His voice is fetched later, and needs them too: he has it use those
    beside his brain's Python (kokoro_tts.rs, kokoro_voice.py)."""
    needs = json.loads((pack.REPO / "desktop" / "src-tauri" / "voice-cases.json").read_text(encoding="utf-8"))["visualC"]
    if missing := [name for name in needs if not (at.program / "brain" / "python" / name).is_file()]:
        raise Failed(f"his brain's Python has no {missing} beside it, which his voice needs on a PC without them.")


def reads_only_his_own_settings(at: Places, tmp: Path) -> None:
    """Each .env above his code is somebody else's, though python-dotenv left
    to itself would take the nearest. With one everywhere but in his own
    folder, he has no token, and doesn't start."""
    home = tmp / "elsewhere"
    home.mkdir()
    env = pack._environment(tmp, FRITZ_HOME=str(home), METRICS_PORT="0", NLTK_DATA=str(at.program / "brain" / "nltk_data"),
                            AUTO_DOWNLOAD_NLTK="false")
    command = [at.program / "brain" / "python" / "python.exe", "-X", "utf8", at.program / "brain" / "app" / "main_discord.py",
               "--preflight"]
    strays = [folder / ".env" for folder in (at.program / "brain", at.program, at.local, at.person)]
    if found := [s for s in strays if s.exists()]:
        raise Failed(f"there is a settings file here already: {found[0]}")
    try:
        for stray in strays:
            stray.write_text("DISCORD_BOT_TOKEN=somebody-elses\nROOT_USER=discord-0\n", encoding="utf-8")
        done = subprocess.run(command, cwd=home, env=env, capture_output=True, text=True, encoding="utf-8", timeout=LONG)
    finally:
        for stray in strays:
            stray.unlink(missing_ok=True)
    said = done.stdout + done.stderr
    if not done.returncode or "DISCORD_BOT_TOKEN" not in said:
        raise Failed(f"he started with somebody else's settings (status {done.returncode}):\n{said[-2000:]}")


def log_of(at: Places) -> Path:
    return at.settings / "logs" / "fritz.log"


def start(at: Places) -> None:
    """Start the desk with its brain to run, and wait for it to answer."""
    log_of(at).unlink(missing_ok=True)
    subprocess.Popen([at.program / EXE], cwd=at.program)
    is_up(at)


def update(installer: Path, built: Path, at: Places) -> None:
    """Install him as he does it himself: where he is, and he comes back by
    himself. The installer starts him through the person's own shell, so as
    an administrator, as GitHub's machine is, it needs one to be there."""
    running = log_of(at).rename(log_of(at).with_name("before-the-update.log"))
    install(installer, built, at, f"{AS_HE_UPDATES} /D={at.program}")
    if ctypes.windll.user32.GetShellWindow():
        is_up(at)
    else:
        print("  nobody's shell runs here, so that he comes back by himself ISN'T TRIED")
        start(at)
    running.unlink()


def is_up(at: Places) -> None:
    log = log_of(at)
    try:
        until("his brain answers the desk", lambda: log.exists() and "his brain state=Running" in read(log), 240)
    except Failed:
        for file in (log, at.settings / "startup.log", at.kept / "brain" / "logs" / "brain.log"):
            print(f"--- {file}\n{read(file)[-6000:] if file.exists() else '(none)'}")
        raise


def read(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace")


def uninstalling() -> bool:
    return UNINSTALLER in subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {UNINSTALLER}", "/FO", "CSV", "/NH"],
                                         capture_output=True, text=True, check=True).stdout


def uninstall(at: Places) -> None:
    """The uninstaller copies itself elsewhere, and answers as the copy
    begins. Whether it took too much shows only once the copy has ended:
    what he keeps is the last thing it would delete."""
    subprocess.run([at.program / "uninstall.exe", "/S"], timeout=LONG, check=True)
    until("the uninstaller has begun", uninstalling, 30)
    until("the uninstaller has ended", lambda: not uninstalling(), LONG)
    if at.program.exists():
        raise Failed(f"uninstalled, he left {list(files_in(at.program))[:20]} in {at.program}")
    if left := [s for s in at.shortcuts if s.exists()]:
        raise Failed(f"uninstalled, he left {left}")
    if not (at.kept / "brain" / "fritz.db").exists():
        raise Failed("uninstalling took what he keeps, which nobody asked for.")


def clear(at: Places) -> None:
    """Take away what he kept, which uninstalling leaves. All of it was made
    here: main() starts on no PC that has any. Windows lets go of the last
    of it a moment after he has ended."""
    for folder in (at.settings, at.kept):
        def gone(folder: Path = folder) -> bool:
            shutil.rmtree(folder, ignore_errors=True)
            return not folder.exists()
        until(f"{folder} can be deleted", gone, 60)


def held_in(database: Path) -> tuple[list, list]:
    """What live_in() had him keep, as it is in one of his databases."""
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=30)) as db:
            return (db.execute("SELECT namespace, key, value FROM store WHERE namespace = ?", REMEMBERED[:1]).fetchall(),
                    db.execute("SELECT id, user_id, channel_id, prompt, schedule_expr, created_at FROM schedules WHERE id = ?",
                               REMINDER[:1]).fetchall())
    except sqlite3.Error as e:
        raise Failed(f"{database} can't be read: {e}") from e


def live_in(published: Path, at: Places) -> str:
    """Install the version people have, and have him make his settings and
    his databases himself, with something in them. Says which one he is."""
    if status := subprocess.run(f'"{published}" /S', timeout=LONG).returncode:
        raise Failed(f"the published installer failed (status {status}).")
    at.settings.mkdir()
    (at.settings / "settings.json").write_text(json.dumps({"version": 2, **CHOSEN}), encoding="utf-8")
    start(at)
    with contextlib.closing(sqlite3.connect(at.kept / "brain" / "fritz.db", timeout=30)) as db, db:
        db.execute("INSERT INTO store (namespace, key, value) VALUES (?, ?, ?)", REMEMBERED)
        db.execute("INSERT INTO schedules (id, user_id, channel_id, prompt, schedule_expr, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?)", REMINDER)
    return version(at)


def version(at: Places) -> str:
    """The one that ran last, by his own note of it (brain_host.rs)."""
    return (at.kept / "brain" / "version.txt").read_text(encoding="utf-8").strip()


def replace(installer: Path, built: Path, at: Places) -> None:
    """What somebody does who runs a newer installer and presses Next: it runs
    the uninstaller that is there, the old version's own, where it lies (that
    is what `_?=` says, last and bare), and then puts the new one in."""
    if status := subprocess.run(f'"{at.program / "uninstall.exe"}" /S _?={at.program}', timeout=LONG).returncode:
        raise Failed(f"the published version's uninstaller failed (status {status}).")
    if (at.program / EXE).exists():
        raise Failed("the published version's uninstaller left him there.")
    install(installer, built, at)
    start(at)


def kept_everything(at: Places, was: str) -> None:
    """What was chosen and what was kept is as it was, in the new version."""
    now = json.loads((at.settings / "settings.json").read_text(encoding="utf-8"))
    for part, chosen in CHOSEN.items():
        if lost := {name: now.get(part, {}).get(name) for name, value in chosen.items() if now.get(part, {}).get(name) != value}:
            raise Failed(f"upgraded, his settings have {part} {lost}, not {chosen}.")
    everything = ([REMEMBERED], [REMINDER])
    if (held := held_in(at.kept / "brain" / "fritz.db")) != everything:
        raise Failed(f"upgraded, he keeps {held}, not {everything}.")
    if (runs := version(at)) == was:
        print(f"  both are {was}, so that he copies his database first ISN'T TRIED")
        return
    copy = at.kept / "brain" / "backups" / f"fritz-{was}.db"
    if not copy.is_file() or held_in(copy) != everything:
        raise Failed(f"{runs} opened the database of {was} without a whole copy of it at {copy}.")


def try_upgrades(published: Path, installer: Path, built: Path, at: Places) -> None:
    """From the version people have, in each way they get the next one."""
    for how, upgrade in (("as he does it himself", update), ("as somebody does who runs the new installer", replace)):
        print(f"Living in {published.name}")
        was = live_in(published, at)
        print(f"Upgrading him from {was}, {how}")
        upgrade(installer, built, at)
        kept_everything(at, was)
        print("Uninstalling him")
        uninstall(at)
        clear(at)
    print("He upgrades from the version people have, and keeps what he had.")


def try_it(installer: Path, built: Path, at: Places) -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        print("Installing him")
        install(installer, built, at)
        needs_no_visual_c(at)
        carries_his_voices_visual_c(at)
        print("Trying his brain where it is installed")
        pack.preflight(at.program / "brain", tmp)
        reads_only_his_own_settings(at, tmp)
        print("Starting him")
        at.settings.mkdir()
        (at.settings / "settings.json").write_text(json.dumps({"version": 2, "brain": {"hosted": True}}), encoding="utf-8")
        start(at)
        print("Installing him again while he runs")
        (at.program / "brain" / "app" / "of_an_old_version.py").touch()
        install(installer, built, at)
        start(at)
        print("Updating him as he does it himself")
        (at.program / "brain" / "app" / "of_an_old_version.py").touch()
        update(installer, built, at)
        print("Uninstalling him while he runs")
        uninstall(at)
        clear(at)
    print("He installs, runs, upgrades, updates and goes.")


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3) or not all(argv):
        sys.exit("give the installer, the brain pack it was built with and, to try upgrading to it, the installer people have")
    if sys.platform != "win32":
        sys.exit("the installer is for Windows")
    at = Places(dict(os.environ))
    if lived_in := at.lived_in():
        sys.exit(f"Fritz has lived on this PC ({lived_in[0]}), and this would uninstall him. It is for one that is thrown away.")
    try:
        installer, built, *published = (Path(a).resolve() for a in argv)
        if published:
            try_upgrades(published[0], installer, built, at)
        else:
            try_it(installer, built, at)
    except Failed as e:
        print(f"Not fit to publish: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
