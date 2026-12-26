"""A search of a workspace's files, in a process of its own.

The pattern is the model's, so anybody's who talks to him, and one of a few
characters can take longer than anyone has over a single line, or over being
got ready. Python can't stop either once begun, and nothing else in the same
process gets a turn meanwhile: not Discord, nor the desk. `regex`, which has a
time limit, is held up the same way by getting some patterns ready, and reads
others otherwise ("/users/{id}"). So file_tools.search_files runs this file as
a program, and ends it when its time is up (run, below).

It is given what to search for as one piece of JSON on its standard input, and
says what it finds a line at a time, so what it had found by then is kept:
a file it is searching (true), a match in it ([path, line number, line]), a
pattern that is none ("why"), and that it is done (null).

It imports nothing but Python's own library, to start quickly. How a text file
is read is here for that reason (written), and file_tools has it from here.
"""
from __future__ import annotations

import codecs
import faulthandler
import fnmatch
import io
import json
import locale
import os
import re
import subprocess
import sys
import warnings
from typing import NamedTuple

# File extensions to include in search by default
TEXT_EXTENSIONS = {
    '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.c', '.cpp', '.h', '.hpp',
    '.cs', '.go', '.rs', '.rb', '.php', '.swift', '.kt', '.scala', '.sh',
    '.bash', '.zsh', '.ps1', '.bat', '.cmd',
    '.html', '.css', '.scss', '.sass', '.less',
    '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.conf',
    '.xml', '.csv', '.sql', '.graphql',
    '.md', '.txt', '.rst', '.log',
    '.env', '.gitignore', '.dockerignore',
    '.dockerfile', '.makefile',
}
# Folders passed by, as are hidden ones.
SKIPPED_FOLDERS = frozenset({
    'node_modules', '__pycache__', '.git', 'venv', '.venv', 'env',
    'dist', 'build', '.idea', '.vscode'
})


# What a text file may begin with to say how it is written.
# The most of a line with a match in it that is shown, in characters.
LONGEST_LINE = 300
_MARKS = ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"))


class Written(NamedTuple):
    """A text file's text, its line ends as they are, and how it is written."""
    text: str
    encoding: str
    mark: bytes

    def coded(self, text: str) -> bytes:
        """`text` written as the file is. UnicodeEncodeError if that has no
        letter for some of it."""
        return self.mark + text.encode(self.encoding)


def written(raw: bytes) -> Written | None:
    """A text file's bytes, read so that writing them back gives the same
    ones; or None, for what can't be. Most are UTF-8, and nothing else reads
    as that by chance. An older file, or a table Excel saved as CSV, is in the
    code page of the PC it is from: this one's, or the West's."""
    ways = [(encoding, mark) for mark, encoding in _MARKS if raw.startswith(mark)]
    for encoding, mark in ways or [("utf-8", b""), (locale.getencoding(), b""), ("cp1252", b"")]:
        try:
            read = Written(raw[len(mark):].decode(encoding), encoding, mark)
            if "\0" not in read.text and read.coded(read.text) == raw:
                return read
        except (UnicodeError, LookupError):
            continue
    return None


def lines(raw: bytes) -> list[str]:
    """A file's lines to be looked at, whatever ends them, each with a \\n.
    What can't be read in it shows as a replacement mark, so these are never
    what is written back."""
    read = written(raw)
    text = read.text if read else raw.decode("utf-8", errors="replace")
    return io.StringIO(text, newline=None).readlines()


def _real(path: str) -> str:
    """`path` with each link in it followed, symlinks and Windows junctions
    alike, as far as it exists (os.path.realpath), in the case the file
    system compares names in."""
    try:
        return os.path.normcase(os.path.realpath(path))
    except (OSError, ValueError):
        return os.path.normcase(os.path.normpath(path))


def _within(root_real: str, path: str) -> bool:
    """Whether `path`, each link in it followed, is `root_real` (a path as
    _real gives it) or within it."""
    real = _real(path)
    return real == root_real or real.startswith(root_real.rstrip(os.sep) + os.sep)


def _is_link(path: str) -> bool:
    """A symlink, or a Windows junction: os.path.islink is not true of one,
    and os.walk goes into it."""
    return os.path.islink(path) or os.path.isjunction(path)


def _is_text_file(file_path: str) -> bool:
    """Check if a file is likely a text file based on extension."""
    _, ext = os.path.splitext(file_path)
    if ext.lower() in TEXT_EXTENSIONS:
        return True
    # Files without extensions (Makefile, Dockerfile, etc.)
    basename = os.path.basename(file_path).lower()
    return basename in {'makefile', 'dockerfile', 'vagrantfile', 'gemfile', 'rakefile', 'procfile'}


def _glob_parts(glob: str) -> list[str]:
    """A glob, piece by piece between its slashes (either kind), without
    empty pieces or '.', and a run of '**' as one."""
    parts: list[str] = []
    for piece in re.split(r"[\\/]+", glob):
        if piece in ("", ".") or (piece == "**" and parts and parts[-1] == "**"):
            continue
        parts.append(piece)
    return parts


def _path_matches(parts: list[str], pat: list[str]) -> bool:
    """A file's path, folder by folder, against a glob's pieces: '**' is any
    number of folders, none included; any other piece matches one name, as
    fnmatch matches it, never across a folder. In one pass, keeping every
    place in the glob it may have come to: trying each way in turn took
    longer the more '**' there were, without end."""
    def on(places: set[int]) -> set[int]:
        for place in sorted(places):
            while place < len(pat) and pat[place] == "**":    # no folder at all
                place += 1
                places.add(place)
        return places

    places = on({0})
    for part in parts:
        places = on({place if pat[place] == "**" else place + 1 for place in places
                     if place < len(pat) and (pat[place] == "**" or fnmatch.fnmatch(part, pat[place]))})
    return len(pat) in places


def _glob_matches(file_glob: str, full_path: str, target: str, workspace: str) -> bool:
    """Whether search_files looks in the file at full_path.

    A glob with no slash ("*.py") is matched against the file's own name, at
    any depth. One with a slash ("**/*.py", "src/*.ts") is matched against
    its path, from the folder searched or from the workspace's root, either.
    Matched against the bare name, as it once was, such a glob could never
    match; told "0 files", gpt-oss took the files for missing (plan 18, M9's
    coding bench).
    """
    if not re.search(r"[\\/]", file_glob):
        return fnmatch.fnmatch(os.path.basename(full_path), file_glob)
    pat = _glob_parts(file_glob)
    return any(_path_matches(re.split(r"[\\/]+", os.path.relpath(full_path, base)), pat)
               for base in (target, workspace))


def _files(target: str, workspace: str, file_glob: str, max_file_size: int):
    """The files to be looked in, one after another."""
    # Every file, so only those that read as text, as for "*".
    everything = file_glob == "*" or _glob_parts(file_glob) in (["**"], ["**", "*"])
    # Nor a link that leads outside the workspace, to a folder (os.walk goes
    # into a Windows junction) or to a file.
    root_real = _real(workspace)

    def away(path: str) -> bool:
        return _is_link(path) and not _within(root_real, path)

    for root, dirs, names in os.walk(target):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in SKIPPED_FOLDERS and not away(os.path.join(root, d))]
        for name in names:
            path = os.path.join(root, name)
            if away(path) or not _glob_matches(file_glob, path, target, workspace):
                continue
            if everything and not _is_text_file(path):
                continue
            try:
                if os.path.getsize(path) > max_file_size:
                    continue
            except OSError:    # gone meanwhile
                continue
            yield path


def _search(wanted: dict, say) -> None:
    """Search for `wanted`, `say`ing each thing found as this file's docstring has it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compiled = re.compile(wanted["pattern"], re.IGNORECASE)
    except (re.error, OverflowError, RecursionError) as e:
        return say(str(e))
    found = 0
    for path in _files(wanted["target"], wanted["workspace"], wanted["file_glob"], wanted["max_file_size"]):
        say(True)
        try:
            with open(path, 'rb') as f:
                raw = f.read()
        except OSError:
            continue
        for number, line in enumerate(lines(raw), 1):
            if match := compiled.search(line):
                say([os.path.relpath(path, wanted["workspace"]), number, _round(match, line.rstrip())])
                found += 1
                if found >= wanted["max_matches"]:
                    return say(None)
    say(None)


def _round(match: re.Match, line: str) -> str:
    """`line`, or of one longer than LONGEST_LINE what stands round the
    match: a program made small is one line of a hundred thousand letters."""
    start = max(0, min(match.start() - LONGEST_LINE // 4, len(line) - LONGEST_LINE))
    end = start + LONGEST_LINE
    return ("\u2026" if start else "") + line[start:end] + ("\u2026" if end < len(line) else "")


def run(seconds: float, **wanted) -> tuple[list, bool]:
    """Search in a process of its own, ended after `seconds`. What it said
    (this file's docstring), and whether it was ended before it was done."""
    child = subprocess.Popen(
        [sys.executable, "-I", "-S", os.path.abspath(__file__), str(seconds + 5)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stopped = False
    with child:
        try:
            said, _ = child.communicate(json.dumps(wanted).encode("ascii"), timeout=seconds)
        except subprocess.TimeoutExpired:
            stopped = True
            child.kill()
            said, _ = child.communicate()
        except BaseException:
            child.kill()
            raise
    # Whole lines alone: it may have been ended in the middle of one.
    return [json.loads(line) for line in said.split(b"\n")[:-1]], stopped


if __name__ == "__main__":
    # Should Fritz be gone before it is done, it ends by itself. By a clock
    # that a pattern can't hold up either.
    faulthandler.dump_traceback_later(float(sys.argv[1]), exit=True, file=open(os.devnull, "w"))

    def _say(thing) -> None:
        sys.stdout.buffer.write(json.dumps(thing).encode("ascii") + b"\n")
        sys.stdout.buffer.flush()

    _search(json.load(sys.stdin.buffer), _say)
