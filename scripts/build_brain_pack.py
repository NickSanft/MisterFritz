#!/usr/bin/env python3
"""The brain pack: the brain as the installer carries it (plan 19, I2).

    python scripts/build_brain_pack.py OUT      # build it into OUT, a new folder
    python scripts/build_brain_pack.py --lock   # work out desktop/brain/lock.txt again
    python scripts/build_brain_pack.py --cinema OUT   # the cinema alone

A pack runs on a Windows PC with no Python of its own:

    OUT/python/        Python, with the packages he needs
    OUT/app/           his modules, templates, skills and gw2_data
    OUT/nltk_data/     what Word and Excel files are read with
    OUT/LICENSES.txt   the licence of everything above that isn't his

What is his comes from the last commit: an edit that isn't committed isn't in
the pack. The page a film is watched on is the one thing that is built for it
first (`pnpm build:cinema`, in desktop/). Everything fetched is checked
against a SHA-256 before it is used, the packages against the lock and the
rest against the pins below. About 150 MB is fetched the first time; --parts
says where it is kept for the next. Then the pack's own Python runs his
--preflight, with nothing of this PC in its environment. A pack that fails
anywhere is taken away again.

The cinema alone (plan 29, C24) is for a desktop app that is built without the
installer, beside a brain that is run by hand: as a folder `cinema` beside its
program, it is run from there (cinema_host.rs). It is Python, the few packages
below and app/cinema, by the same rules.

Run --lock after a change to pyproject.toml's dependencies or to
requirements.txt, whose versions it keeps to, and read what it changed.

Windows on x64 only, with Visual Studio's C++ build tools, which the desktop
app is built with too: a few of Microsoft's own files come from there.
Standard library only, Python 3.12 or later.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
LOCK = REPO / "desktop" / "brain" / "lock.txt"
# The licence texts some packages leave out, each from its project's own
# repository.
LICENCE_TEXTS = REPO / "desktop" / "brain" / "licences"


class Part(NamedTuple):
    name: str
    size: int
    sha256: str
    url: str


# python-build-standalone's Python, as python.org has built no 3.12 for
# Windows since 3.12.10. Its digest is the one GitHub lists for the file.
PYTHON = Part(
    "cpython-3.12.16+20261211-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
    22405108, "7e10570ab4d0c7b21560f86ddf8b2214f4192a9ec4428c57b8250adab68755cd",
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261211/"
    "cpython-3.12.16%2B20261211-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")

# The licences of what is built into Python (OpenSSL, expat, libffi and the
# rest): its own LICENSE.txt has only some of them.
PYTHON_LICENCES = Part(
    "python-3.12.16-license.rst", 54130, "341832873fd316a37927e79385093fbbfd40a467428480835fe435a80cadf4e5",
    "https://raw.githubusercontent.com/python/cpython/v3.12.16/Doc/license.rst")

# What tells a verb from a noun, for unstructured: one of the two corpora the
# Docker image bakes (see the Dockerfile).
TAGGER = Part(
    "averaged_perceptron_tagger_eng.zip", 1539115,
    "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
    "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
    "/packages/taggers/averaged_perceptron_tagger_eng.zip")

# The other, punkt_tab, finds where a sentence ends. Nobody knows its licence,
# and NLTK says not to take it that it may be passed on, so this is the
# pack's own: the short forms whose full stop ends nothing. unstructured only
# counts sentences, to tell a paragraph from a heading.
PUNKT = {
    "abbrev_types.txt": "\n".join((
        "a.m", "apr", "aug", "ave", "capt", "co", "col", "corp", "dec", "dept", "dr", "e.g", "etc", "feb", "fig", "gen",
        "gov", "i.e", "inc", "jan", "jr", "lt", "ltd", "mr", "mrs", "ms", "mt", "nov", "oct", "p.m", "ph.d",
        "prof", "rev", "sen", "sept", "sgt", "sr", "st", "u.k", "u.s", "vol", "vs")),
    "collocations.tab": "", "ortho_context.tab": "", "sent_starters.txt": "",
}

# Two packages (langdetect, pypika) have no wheel, and are built with this
# each time. pip would fetch its own choice, unchecked; it isn't in the pack.
SETUPTOOLS = ("setuptools==80.9.0 "
              "--hash=sha256:062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922")

# What he reads beside his code, and the cinema, which the desktop app runs
# beside him.
FOLDERS = ("admin_static", "admin_templates", "cinema", "discord_art", "gw2_data", "skills")

# The page friends watch a film on, which is built (`pnpm build:cinema` in
# desktop/) and not committed. The cinema serves these kinds of file and no
# other, and these are the ones it can't do without.
PAGE = Path("cinema", "site")
PAGE_KINDS = (".js", ".css", ".woff2", ".svg", ".txt")
PAGE_NEEDS = ("watch.js", "look.css", "licences.txt")

# What the cinema has of the lock: a web server, and what that asks for.
CINEMA_PACKAGES = ("click", "colorama", "h11", "uvicorn", "websockets")

# What is no use to him: what builds and installs packages, the programs pip
# writes (they name the folder they were built in), windows drawn with Tk,
# Python's own tests, and of pywin32 all but its core: its editor, what it
# has for other programs, and adodbapi, which is under the LGPL.
NOT_NEEDED = (
    "Scripts", "include", "libs", "tcl",
    "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "DLLs/zlib1.dll",
    "DLLs/_ctypes_test.pyd", "DLLs/_test*.pyd",
    "Lib/ensurepip", "Lib/idlelib", "Lib/tkinter", "Lib/turtle.py", "Lib/turtledemo",
    "Lib/site-packages/pip", "Lib/site-packages/pip-*.dist-info", "Lib/site-packages/README.txt",
    "Lib/site-packages/adodbapi", "Lib/site-packages/isapi", "Lib/site-packages/pythonwin",
    "Lib/site-packages/win32comext",
    "**/__pycache__",
)

# Beside python312.dll, this is the whole of where Python looks for code,
# whatever PYTHONPATH says. It has no `import site`, which would put the
# packages the person has installed for a Python of their own before these;
# so pywin32's folders, which site would have added, are named here.
PTH = r"""Lib
DLLs
Lib\site-packages
Lib\site-packages\win32
Lib\site-packages\win32\lib
..\app
"""

# Packages that mention the GPL or the LGPL, or are partly under them, and
# what a look at that version found. One that isn't here stops the build.
# davey's and orjson's are here for what their parts ask: to say where their
# source is.
_NAMED = "Its licence text only names the GPL: no part of it is under it."
LOOKED_AT = {
    "aiohappyeyeballs==2.6.1": _NAMED,
    "davey==0.1.7": ("Its build has hpke-rs 0.6.1 in it, with hpke-rs-crypto, hpke-rs-libcrux and hpke-rs-rust-crypto, "
              "unchanged and under the Mozilla Public License 2.0 (https://mozilla.org/MPL/2.0/). "
              "The source is at https://crates.io/crates/hpke-rs/0.6.1."),
    "et-xmlfile==2.0.0": _NAMED,
    "grpcio==1.76.0": _NAMED,
    "lxml==6.1.3": ("Its build for Windows has GNU libiconv 1.17 in it, which is under the LGPL 2.1 or later "
             "(the text is below, under pywin32). The sources are at https://ftp.gnu.org/gnu/libiconv/ "
             "and https://github.com/lxml/lxml. The GPL test.py it speaks of isn't here."),
    "numpy==2.3.5": ("Its OpenBLAS has parts of GCC's runtime in it, which are under the GPL with the exception "
              "that lets any program carry them."),
    "onnxruntime==1.23.2": _NAMED,
    "orjson==3.11.9": ("Part of it is under the Mozilla Public License 2.0, whose text only names the GPL. It is "
                       "unchanged, and its source is at https://github.com/ijl/orjson/tree/3.11.9."),
    "pillow==13.0.0": ("FreeType, which is in it, is used under the FreeType licence and not the GPL. Of XZ Utils "
               "it has only liblzma, which isn't under the GPL."),
    "pywin32==312": "adodbapi, its one part under the LGPL, isn't here.",
    "typing-extensions==4.15.0": _NAMED,
}


# The longest path a file may have in the pack. NSIS opens none past Windows'
# 259 characters, and %LOCALAPPDATA%\Mister Fritz\brain\ is 63 of them for
# the longest name an account of Windows' own can have.
LONGEST = 190


class PackError(Exception):
    """The pack can't be built, or isn't fit to ship."""


# ── What is fetched ────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(part: Part, parts: Path) -> Path:
    """The part, in `parts`: fetched unless it is there already and right."""
    kept = parts / part.name
    if kept.is_file() and _sha256(kept) == part.sha256:
        return kept
    print(f"  fetching {part.name} ({part.size / 1e6:.1f} MB)")
    parts.mkdir(parents=True, exist_ok=True)
    new = kept.with_name(kept.name + ".part")
    request = urllib.request.Request(part.url, headers={"User-Agent": "fritz-brain-pack/1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer, new.open("wb") as f:
            shutil.copyfileobj(answer, f)
    except OSError as e:
        raise PackError(f"{part.name} couldn't be fetched: {e}") from e
    if new.stat().st_size != part.size or _sha256(new) != part.sha256:
        new.unlink()
        raise PackError(f"{part.name} isn't the file that was pinned. It isn't used.")
    new.replace(kept)
    return kept


# ── Python and the packages ────────────────────────────────────────────────

def _environment(tmp: Path, **more: str) -> dict[str, str]:
    """Windows' own variables and nothing else of this PC's: no PATH to its
    programs, no PYTHON* or PIP_* setting, no profile, no token."""
    windows = os.environ["SystemRoot"]
    return {"SystemRoot": windows, "PATH": rf"{windows}\System32",
            "TEMP": str(tmp), "TMP": str(tmp), "USERPROFILE": str(tmp), **more}


def unpack_python(parts: Path, where: Path) -> Path:
    """Python, unpacked to where/python. Its python.exe."""
    with tarfile.open(fetch(PYTHON, parts)) as tar:
        tar.extractall(where, filter="data")
    return where / "python" / "python.exe"


def pip(python: Path, tmp: Path, parts: Path, *args: object, **more: str) -> None:
    """The pack's own pip. It runs in an empty folder, with no settings."""
    empty = tmp / "empty"
    empty.mkdir(exist_ok=True)
    env = _environment(tmp, PIP_CONFIG_FILE=os.devnull, PIP_CACHE_DIR=str(parts / "pip"),
                       PIP_INDEX_URL="https://pypi.org/simple", PIP_DISABLE_PIP_VERSION_CHECK="1",
                       PIP_NO_INPUT="1", PIP_QUIET="1", **more)
    done = subprocess.run([python, "-m", "pip", *map(str, args)], cwd=empty, env=env)
    if done.returncode:
        raise PackError(f"pip {args[0]} failed (status {done.returncode}).")


def install(python: Path, tmp: Path, parts: Path, only: tuple[str, ...] = ()) -> None:
    """The lock's packages, each checked against its hash, and no others: all
    of them, or `only` those."""
    lock = LOCK
    if only:
        lock = tmp / "lock.txt"
        lock.write_text(locked(LOCK.read_text(encoding="utf-8"), only), encoding="utf-8")
    # What pip built from source before is kept there, and used without a check.
    shutil.rmtree(parts / "pip" / "wheels", ignore_errors=True)
    tools = tmp / "tools"
    only_setuptools = tmp / "tools.txt"
    only_setuptools.write_text(SETUPTOOLS, encoding="utf-8")
    checked = ("install", "--require-hashes", "--no-deps", "--no-compile", "--no-warn-script-location")
    pip(python, tmp, parts, *checked, "--target", tools, "-r", only_setuptools)
    pip(python, tmp, parts, *checked, "--no-build-isolation", "-r", lock, PYTHONPATH=str(tools))
    # --no-deps installs a lock with a package missing without a word.
    pip(python, tmp, parts, "check")


def locked(lock: str, only: tuple[str, ...]) -> str:
    """The lines of the lock that are for those."""
    lines = {name: whole for whole, name in re.findall(r"^(([a-z0-9-]+)==\S+ \\\n +--hash=\S+\n)", lock, re.M)}
    if missing := [name for name in only if name not in lines]:
        raise PackError(f"the lock has no {', '.join(missing)}.")
    return "".join(lines[name] for name in only)


def trim(python: Path) -> None:
    for pattern in NOT_NEEDED:
        for path in list(python.parent.glob(pattern)):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def compile_code(out: Path, tmp: Path, *folders: Path) -> None:
    """Compile what he may run, so that no start of his writes a compiled file
    into the program's folder, and the first is as quick as the rest.

    A start can't be told to keep them elsewhere: the processes he reads
    files in aren't told of it. The packages' own tests are left out, and
    olefile2, which is for Python 2. The long form of the path gets past
    Windows' 260 characters, and is taken off what is written down."""
    long = "\\\\?\\"
    done = subprocess.run([out / "python" / "python.exe", "-B", "-m", "compileall", "-q", "-j", "0",
                           "--invalidation-mode", "unchecked-hash", "-x", r"[\\/]tests?[\\/]|olefile2\.py$",
                           "-s", f"{long}{out}", *(f"{long}{folder}" for folder in folders)],
                          cwd=tmp, env=_environment(tmp))
    if done.returncode:
        raise PackError("some of the code couldn't be compiled.")


# ── Native files ───────────────────────────────────────────────────────────

# The DLLs that are Windows' own, of the ones the packages ask for. This PC's
# System32 can't say: programs put theirs there too, Visual C++'s above all.
WINDOWS = frozenset("""
    advapi32 bcrypt bcryptprimitives cabinet combase comctl32 comdlg32 credui crypt32 dbghelp dxgi gdi32 iphlpapi
    kernel32 ktmw32 loadperf lz32 mpr msi msimg32 msvcrt mswsock netapi32 ntdll ntdsapi odbc32 ole32 oleacc oleaut32
    pdh powrprof propsys psapi rasapi32 rpcrt4 secur32 setupapi sfc shell32 shlwapi urlmon user32 userenv uxtheme
    version wevtapi winhttp wininet winmm winspool ws2_32 wtsapi32
""".split())


def imports(file: Path) -> set[str]:
    """The DLLs a native file asks Windows for, in lower case."""
    data = file.read_bytes()
    pe, = struct.unpack_from("<I", data, 0x3C)
    sections, = struct.unpack_from("<H", data, pe + 6)
    optional, = struct.unpack_from("<H", data, pe + 20)
    directories = pe + 24 + (112 if data[pe + 24:pe + 26] == b"\x0b\x02" else 96)
    spans = [struct.unpack_from("<4I", data, pe + 24 + optional + 40 * i + 8) for i in range(sections)]

    def at(address: int) -> int:
        return next(address - start + raw for size, start, stored, raw in spans
                    if start <= address < start + max(size, stored))

    names = set()
    # The import table, and the one of DLLs loaded only once they are needed.
    for directory, entry, name in ((1, 20, 12), (13, 32, 4)):
        table, = struct.unpack_from("<I", data, directories + 8 * directory)
        row = at(table) if table else None
        while row and (address := struct.unpack_from("<I", data, row + name)[0]):
            begins = at(address)
            names.add(data[begins:data.index(0, begins)].decode("ascii").lower())
            row += entry
    return names


def wanting(home: Path) -> dict[str, Path]:
    """The DLLs a PC with nothing but Windows on it wouldn't find, each with
    a file that asks for it. One is found beside python.exe, beside the file
    that asks, or in a package's own .libs folder, which it opens itself."""
    native = [f for f in home.rglob("*") if f.suffix.lower() in (".dll", ".exe", ".pyd")]
    anywhere = {f.name.lower() for f in native if f.parent == home or f.parent.suffix == ".libs"}
    missing = {}
    for file in native:
        for name in imports(file) - anywhere:
            known = name.startswith(("api-ms-win-", "ext-ms-")) or name.rpartition(".")[0] in WINDOWS
            if not known and not (file.parent / name).exists():
                missing[name] = file
    return missing


def visual_c() -> Path:
    """The folder of Visual C++'s files that Microsoft has for programs to
    carry, from the newest build tools on this PC. Not -latest: the newest
    Visual Studio may be one without C++."""
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    found = []
    if vswhere.exists():
        found = subprocess.run([vswhere, "-products", "*", "-utf8", "-find",
                                r"VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT\msvcp140.dll"],
                               check=True, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
    if not found:
        raise PackError("Visual Studio's C++ build tools aren't on this PC.")
    return max(map(Path, found), key=lambda dll: [int(n) for n in dll.parts[-4].split(".")]).parent


def complete(python: Path) -> None:
    """Put what is wanting beside python.exe, where every file finds it."""
    home = python.parent
    ours = [*visual_c().glob("*.dll"), *home.glob("Lib/site-packages/pywin32_system32/*.dll")]
    spare = {f.name.lower(): f for f in ours}
    while missing := wanting(home):
        for name, file in missing.items():
            if name not in spare:
                raise PackError(f"{file.relative_to(home)} needs {name}, which a PC may not have.")
            shutil.copyfile(spare[name], home / name)


# ── What is his ────────────────────────────────────────────────────────────

def _git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True)
    if done.returncode:
        raise PackError(f"git {args[0]}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def copy_app(repo: Path, app: Path) -> None:
    """His modules, as pyproject.toml names them, and FOLDERS, all as the last
    commit has them. Never the tree: on a PC he runs on it holds his .env, his
    database and his logs."""
    project = tomllib.loads(_git(repo, "show", "HEAD:pyproject.toml").decode("utf-8"))
    modules = [f"{name}.py" for name in project["tool"]["setuptools"]["py-modules"]]
    committed = _git(repo, "archive", "--format=tar", "HEAD", "--", *modules, *FOLDERS)
    with tarfile.open(fileobj=io.BytesIO(committed)) as tar:
        tar.extractall(app, filter="data")


def copy_cinema(repo: Path, app: Path) -> None:
    """The cinema alone, as the last commit has it."""
    with tarfile.open(fileobj=io.BytesIO(_git(repo, "archive", "--format=tar", "HEAD", "--", "cinema"))) as tar:
        tar.extractall(app, filter="data")


def copy_page(repo: Path, app: Path) -> None:
    """The one thing of his that isn't as the last commit has it, but as it
    was built from the tree."""
    if wanting := [name for name in PAGE_NEEDS if not (repo / PAGE / name).is_file()]:
        raise PackError(f"The cinema's page isn't built ({', '.join(wanting)}). In desktop/: pnpm build:cinema")
    built = (repo / PAGE / PAGE_NEEDS[0]).stat().st_mtime
    if newer := [file.name for file in (repo / "desktop/src/cinema").rglob("*") if file.stat().st_mtime > built]:
        raise PackError(f"The cinema's page is older than what it is built from ({', '.join(newer)}). In desktop/: pnpm build:cinema")
    (app / PAGE).mkdir()
    for file in (repo / PAGE).iterdir():
        if file.suffix in PAGE_KINDS:
            shutil.copyfile(file, app / PAGE / file.name)


def add_corpora(parts: Path, nltk_data: Path) -> None:
    with zipfile.ZipFile(fetch(TAGGER, parts)) as z:
        z.extractall(nltk_data / "taggers")
    english = nltk_data / "tokenizers" / "punkt_tab" / "english"
    english.mkdir(parents=True)
    for name, text in PUNKT.items():
        (english / name).write_text(text, encoding="utf-8", newline="\n")  # NLTK keeps a \r


# ── Licences ───────────────────────────────────────────────────────────────

_LICENCE_FILE = re.compile(r"\.dist-info/licenses/|(licen[cs]e|copying|copyright|notice)[^/]*$", re.I)
_GPL = re.compile(r"GPL|GNU\s+((Affero|Lesser|Library)\s+)?General", re.I)


def _name(said: str) -> str:
    """A package's name as the lock has it."""
    return re.sub(r"[-_.]+", "-", said).lower()


def declared(package: importlib.metadata.Distribution) -> str:
    """The licence a package says it has, or "" if it says none."""
    said = package.metadata
    classes = [c.split(" :: ")[-1] for c in said.get_all("Classifier") or [] if c.startswith("License ::")]
    return (said.get("License-Expression") or "; ".join(c for c in classes if c != "OSI Approved")
            or said.get("License") or "").strip()


def licences(site: Path) -> str:
    """Every package's licence, as one text. One that mentions the GPL or the
    LGPL, which ask more of whoever ships it, that declares no licence, or
    whose text is nowhere, stops the build until somebody has looked at it."""
    text, stopped = [], []
    packages = importlib.metadata.distributions(path=[str(site)])
    for package in sorted(packages, key=lambda p: _name(p.metadata["Name"])):
        name, says = f"{package.metadata['Name']} {package.version}", declared(package)
        files = [f for f in package.files or [] if _LICENCE_FILE.search(f.as_posix()) and f.suffix not in (".py", ".pyi")]
        texts = [(f, f.locate().read_text(encoding="utf-8", errors="replace")) for f in files]
        ours = LICENCE_TEXTS / f"{_name(package.metadata['Name'])}.txt"
        if not texts and ours.exists():
            texts = [(ours.name, ours.read_text(encoding="utf-8"))]
        looked = LOOKED_AT.get(f"{_name(package.metadata['Name'])}=={package.version}")
        if not says:
            stopped.append(f"{name} declares no licence")
        elif not texts:
            stopped.append(f"{name} carries no licence text, and {LICENCE_TEXTS.name} has none for it")
        elif not looked and any(map(_GPL.search, [says, package.metadata.get("License") or "", *dict(texts).values()])):
            stopped.append(f"{name} mentions the GPL")
        text.append(f"{'=' * 78}\n{name}\nLicence: {says}\n" + (f"{looked}\n" if looked else ""))
        text += [f"--- {file}\n\n{words}\n" for file, words in texts]
    if stopped:
        raise PackError("These need a look before they are shipped:\n  " + "\n  ".join(stopped))
    return "\n".join(text)


# ── The pack ───────────────────────────────────────────────────────────────

def preflight(out: Path, tmp: Path) -> None:
    """His own --preflight, run by the pack's Python as the desktop app will
    run him: in a home of his own, and writing nothing into the pack."""
    home = tmp / "home"
    home.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = _environment(tmp, FRITZ_HOME=str(home), METRICS_PORT=str(port),
                       NLTK_DATA=str(out / "nltk_data"), AUTO_DOWNLOAD_NLTK="false",
                       DISCORD_BOT_TOKEN="brain-pack-placeholder", ROOT_USER="discord-0")
    before = set(out.rglob("*"))
    done = subprocess.run([out / "python" / "python.exe", "-X", "utf8", out / "app" / "main_discord.py", "--preflight"],
                          cwd=tmp, env=env)
    if done.returncode:
        raise PackError(f"the pack's own --preflight failed (status {done.returncode}).")
    if new := set(out.rglob("*")) - before:
        raise PackError(f"running him wrote into the pack: {sorted(map(str, new))[:5]}")


def try_cinema(out: Path, tmp: Path) -> None:
    """Run by the pack's Python and told nothing, the cinema has all it needs
    if it says that it was told nothing."""
    done = subprocess.run([out / "python" / "python.exe", "-X", "utf8", out / "app" / "cinema" / "__main__.py"],
                          cwd=tmp, env=_environment(tmp), stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8")
    if "The cinema wasn't told" not in done.stderr:
        raise PackError(f"the cinema doesn't start: {done.stderr.strip()[-400:]}")


def measure(out: Path) -> tuple[int, int]:
    """How many files it has, and their size in bytes: in the long form of
    the path, as a plain one too long for Windows isn't a file to Python."""
    long = f"\\\\?\\{out}" if sys.platform == "win32" else str(out)
    files = [Path(folder, name) for folder, _, names in os.walk(long) for name in names]
    if over := [str(f)[len(long) + 1:] for f in files if len(str(f)) - len(long) - 1 > LONGEST]:
        raise PackError(f"too long a path to be installed: {over[0]}")
    return len(files), sum(f.stat().st_size for f in files)


def build(out: Path, parts: Path, cinema: bool = False) -> None:
    if out.exists() and any(out.iterdir()):
        raise PackError(f"{out} has something in it. Name a new folder.")
    out.mkdir(parents=True, exist_ok=True)
    try:
        (_build_cinema if cinema else _build)(out, parts)
    except BaseException:
        # Half a pack looks like a whole one.
        shutil.rmtree(out, ignore_errors=True)
        raise


def _build(out: Path, parts: Path) -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # First, as a page that isn't built is found out at once.
        print("His own files")
        copy_app(REPO, out / "app")
        copy_page(REPO, out / "app")
        print("Python and the packages")
        python = unpack_python(parts, out)
        install(python, tmp, parts)
        trim(python)
        (python.parent / "python312._pth").write_text(PTH, encoding="utf-8")
        complete(python)
        compile_code(out, tmp, python.parent / "Lib", out / "app")
        add_corpora(parts, out / "nltk_data")
        print("Licences")
        (out / "LICENSES.txt").write_text("\n".join([
            (python.parent / "LICENSE.txt").read_text(encoding="utf-8"),
            fetch(PYTHON_LICENCES, parts).read_text(encoding="utf-8"),
            f"{'=' * 78}\n{TAGGER.name}\n", (LICENCE_TEXTS / "averaged-perceptron-tagger.txt").read_text(encoding="utf-8"),
            licences(python.parent / "Lib" / "site-packages")]), encoding="utf-8")
        print("Trying it")
        preflight(out, tmp)
    _built(out)


def _build_cinema(out: Path, parts: Path) -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        copy_cinema(REPO, out / "app")
        copy_page(REPO, out / "app")
        print("Python and the packages")
        python = unpack_python(parts, out)
        install(python, tmp, parts, CINEMA_PACKAGES)
        trim(python)
        (python.parent / "python312._pth").write_text(PTH, encoding="utf-8")
        complete(python)
        compile_code(out, tmp, python.parent / "Lib", out / "app")
        (out / "LICENSES.txt").write_text("\n".join([
            (python.parent / "LICENSE.txt").read_text(encoding="utf-8"),
            fetch(PYTHON_LICENCES, parts).read_text(encoding="utf-8"),
            licences(python.parent / "Lib" / "site-packages")]), encoding="utf-8")
        print("Trying it")
        try_cinema(out, tmp)
    _built(out)


def _built(out: Path) -> None:
    count, size = measure(out)
    print(f"Built: {count} files, {size / 1e6:.0f} MB, in {out}")


# ── The lock ───────────────────────────────────────────────────────────────

LOCK_SAYS = """\
# The brain pack's packages, for Windows on x64 and Python 3.12, each with the
# SHA-256 of the one file that may be installed (plan 19, I2).
#
# Written by `python scripts/build_brain_pack.py --lock`: don't edit it. The
# versions are requirements.txt's wherever that has one.
"""


def lock_text(report: dict) -> str:
    """The lock, from pip's report of what it would install."""
    lines = []
    for item in report["install"]:
        sha256 = item["download_info"]["archive_info"]["hashes"]["sha256"]
        lines.append(f"{_name(item['metadata']['name'])}=={item['metadata']['version']} \\\n    --hash=sha256:{sha256}\n")
    return LOCK_SAYS + "".join(sorted(lines))


def lock(parts: Path) -> None:
    core = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "core.txt").write_text("\n".join(core), encoding="utf-8")
        pip(unpack_python(parts, tmp), tmp, parts, "install", "--dry-run", "--ignore-installed",
            "--report", tmp / "report.json", "-r", tmp / "core.txt", "-c", REPO / "requirements.txt")
        text = lock_text(json.loads((tmp / "report.json").read_text(encoding="utf-8")))
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(text, encoding="utf-8")
    print(f"{text.count('==')} packages in {LOCK}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build the brain pack the installer carries.")
    parser.add_argument("out", nargs="?", type=Path, help="a new folder for the pack")
    parser.add_argument("--lock", action="store_true", help="work out the lock again, and build nothing")
    parser.add_argument("--cinema", action="store_true", help="the pack has the cinema in it and nothing else")
    parser.add_argument("--parts", type=Path, default=Path(tempfile.gettempdir()) / "fritz-brain-parts",
                        help="where what is fetched is kept (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.lock == bool(args.out):
        parser.error("give a folder for the pack, or --lock")
    if sys.platform != "win32":
        parser.error("the pack is built on Windows, as its packages are for it")
    parts = args.parts.resolve()
    try:
        if args.lock:
            lock(parts)
        else:
            build(args.out.resolve(), parts, args.cinema)
    except PackError as e:
        print(f"Not built: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
