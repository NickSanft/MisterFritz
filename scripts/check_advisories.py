#!/usr/bin/env python3
"""Ask whether anything he ships has a published security advisory.

    python scripts/check_advisories.py            which, and what mends each
    python scripts/check_advisories.py --count    how many, and no names

Everything he ships is pinned, and nothing unpins itself: an advisory against
one of those versions is news to nobody until somebody asks. This asks OSV
(https://osv.dev), which gathers PyPI's, crates.io's, npm's and GitHub's, and
is told the name and version of each package, all of them public here.

.github/workflows/ci.yml runs it each night, with --count, as anybody can read
its log: run it without to see what there is. It ends with 1 for one nobody
has looked at, and with 2 when it couldn't find out, which isn't none.

Standard library only, Python 3.12 or later.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OSV = "https://api.osv.dev/v1"
# The most OSV takes in one question.
AT_ONCE = 1000

# Looked at, and not ours: the advisory's CVE number, or its own where it has
# none, and why. For what can't happen here. What can is mended, not listed.
LOOKED_AT = {
    # The note at the chromadb pin in requirements.txt.
    "CVE-2026-45829": "chromadb: its server, which he doesn't run",
    "CVE-2026-45830": "chromadb: its server, which he doesn't run",
    "CVE-2026-45831": "chromadb: its server, which he doesn't run",
    "CVE-2026-45833": "chromadb: its server, which he doesn't run",
    # The notes at unstructured in pyproject.toml.
    "CVE-2026-71428": "unstructured: its url= argument, which nothing here gives it",
    "CVE-2026-104250": "unstructured: the HTML it makes of web pages, and he has it read Word and Excel files alone",
    # In every release there is (the note at orjson in requirements.txt). What
    # reads and writes with it here is discord.py. Langsmith would, if its
    # tracing were on.
    "CVE-2026-111182": "orjson: a name in JSON taken for another, and the names he reads with it are Discord's own",
    "CVE-2026-111189": "orjson: a memoryview already let go of, which nothing here hands it",
    "CVE-2026-120506": "orjson: arrays some thirty deep in what is written, and what goes to Discord has a few",
    "CVE-2026-137940": "pillow: ImageMath, which nothing here uses",
    # Only the full install has the rest of these. PyTorch and Transformers are
    # mended in 2.13 and 5.25, which want another CUDA, another xformers and a
    # look at his pictures and a listen to XTTS on a graphics card: take them
    # together. Until then he loads no model but those his own code names.
    "CVE-2025-3000": "torch: torch.jit.script, which nothing here gives anybody else's code",
    "CVE-2025-3001": "torch: lstm_cell called with sizes that don't fit, which takes code of the attacker's",
    "CVE-2026-24747": "torch: a hostile model file, and the models he loads are named in his code",
    "CVE-2026-4538": "torch: .pt2 files, and none of his models is one",
    "CVE-2025-14929": "transformers: its script that converts X-CLIP models, which nobody runs here",
    "CVE-2026-145808": "transformers: its server, which he doesn't run",
    "CVE-2026-1839": "transformers: its Trainer, and nothing is trained here",
    "CVE-2026-4372": "transformers: a hostile model's settings, and the models he loads are named in his code",
    "CVE-2026-5241": "transformers: LightGlue models, and none of his is one",
    "CVE-2026-80047": "transformers: a hostile model's own code, and the models he loads are named in his code",
    "CVE-2026-9856": "transformers: saving a hostile model, and he saves none",
    "CVE-2026-59890": "setuptools: packing up source on a Mac, which isn't done with this one",
    "GHSA-xmj3-9gf7-h52w": "setuptools: unpacking a wheel as an egg, which pip doesn't",
    # In Cargo.lock, which is for every system. `cargo tree --target
    # x86_64-pc-windows-msvc -i glib` says what is built for his.
    "GHSA-wrw7-89jp-8q8g": "glib: not built for Windows, which is all the desktop app is for",
    "GHSA-jh2m-fhpj-3vr7": "rustix: not built for Windows, which is all the desktop app is for",
    "RUSTSEC-2026-0717": "tao: its X11 half, which isn't built for Windows",
    # In pnpm-lock.yaml, for what builds and tests the pages: none of it ships.
    "CVE-2026-133245": "parse5: reads only his own pages, as they are built and tested",
}


class CantTell(Exception):
    """Whether there is an advisory isn't known."""


@dataclasses.dataclass(frozen=True, order=True)
class Pin:
    ecosystem: str
    name: str
    version: str


@dataclasses.dataclass
class Advisory:
    """One, by every name it goes by: OSV has GitHub's and PyPI's apart."""
    names: set[str]
    summary: str
    severity: str
    mended: str | None
    # Rust's list holds packages nobody looks after any more, too. That is
    # worth knowing, and no hole. What it calls unsound may be one.
    only_a_notice: bool

    @property
    def known_as(self) -> str:
        return min(self.names, key=lambda n: (not n.startswith("CVE-"), not n.startswith("GHSA-"), n))


# ── What he ships ─────────────────────────────────────────────────────────

def _python(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements(text: str) -> set[Pin]:
    """Its pins. A range has no version to ask about: the newest is what is
    installed (tests/test_packaging.py says which may be one)."""
    pins = set()
    for line in text.splitlines():
        line = line.partition("#")[0].strip()
        if not line or line.startswith("--hash=") or re.fullmatch(r"[\w.-]+(?:\[[^\]]*\])?\s*[<>~!][^\\]*", line):
            continue
        if not (m := re.fullmatch(r"([\w.-]+)(?:\[[^\]]*\])?==([^\s;\\]+)\s*(?:;[^\\]*)?\\?", line)):
            raise CantTell(f"no pin that can be read: {line}")
        pins.add(Pin("PyPI", _python(m[1]), m[2]))
    return pins


def crates(text: str) -> set[Pin]:
    return {Pin("crates.io", p["name"], p["version"]) for p in tomllib.loads(text)["package"] if "source" in p}


def pages(text: str) -> set[Pin]:
    """pnpm-lock.yaml, of which only the names are needed: each `packages:`
    names its own at one depth, as name@version."""
    pins, inside = set(), False
    for line in text.splitlines():
        if line and not line.startswith(" "):
            inside = line == "packages:"
        elif inside and re.match(r"  \S", line):
            if not (m := re.fullmatch(r"  '?(@?[^@']+)@([^@'(]+)'?:", line)):
                raise CantTell(f"no package that can be read: {line.strip()}")
            pins.add(Pin("npm", m[1], m[2]))
    return pins


def wheels(text: str) -> set[Pin]:
    """The Python packages among what the desktop app fetches for him."""
    return {Pin("PyPI", _python(m[1]), m[2]) for m in re.finditer(r'([\w.]+)-([\w.!+]+)(?:-\d\w*)?-[\w.]+-[\w.]+-[\w.]+\.whl"', text)}


READS = {
    "desktop/brain/lock.txt": requirements,
    "requirements.txt": requirements,
    "desktop/google-assets.json": wheels,
    "desktop/hearing-assets.json": wheels,
    "desktop/voice-assets.json": wheels,
    "desktop/src-tauri/Cargo.lock": crates,
    "desktop/pnpm-lock.yaml": pages,
}


def shipped(repo: Path = REPO) -> dict[str, set[Pin]]:
    pins = {name: read((repo / name).read_text(encoding="utf-8")) for name, read in READS.items()}
    if empty := [name for name, found in pins.items() if not found]:
        raise CantTell(f"nothing is pinned in {empty}, or it isn't written as it was")
    return pins


# ── What OSV has ──────────────────────────────────────────────────────────

def _osv(path: str, question: dict | None = None) -> dict:
    body = None if question is None else json.dumps(question).encode()
    request = urllib.request.Request(f"{OSV}/{path}", body, {"Content-Type": "application/json"})
    for wait in (2, 8, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return json.load(answer)
        except (OSError, ValueError) as e:
            if wait is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                raise CantTell(f"OSV didn't answer: {e}") from e
            time.sleep(wait)
    raise AssertionError("not reached")


def advised(pins: Iterable[Pin]) -> dict[Pin, set[str]]:
    """The advisories against each, by their ids."""
    found: dict[Pin, set[str]] = {}
    asking = [(pin, None) for pin in sorted(pins)]
    while asking:
        now, asking = asking[:AT_ONCE], asking[AT_ONCE:]
        queries = [{"package": {"ecosystem": p.ecosystem, "name": p.name}, "version": p.version, **({"page_token": page} if page else {})}
                   for p, page in now]
        results = _osv("querybatch", {"queries": queries})["results"]
        if len(results) != len(now):
            raise CantTell(f"OSV answered {len(results)} questions of {len(now)}")
        for (pin, _), result in zip(now, results):
            if ids := {v["id"] for v in result.get("vulns", [])}:
                found.setdefault(pin, set()).update(ids)
            if page := result.get("next_page_token"):
                asking.append((pin, page))
    return found


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


def _of(record: dict, pin: Pin) -> list[dict]:
    """What it says of this package: one may be of several, npm's of the same
    name among them, each mended in a version of its own."""
    def is_it(package: dict) -> bool:
        name = package.get("name", "")
        return package.get("ecosystem") == pin.ecosystem and (_python(name) if pin.ecosystem == "PyPI" else name) == pin.name
    return [affected for affected in record.get("affected", []) if is_it(affected.get("package", {}))]


def _mended(record: dict, pin: Pin) -> str | None:
    """The first version after ours without it."""
    after = {event["fixed"] for affected in _of(record, pin) for spans in affected.get("ranges", []) if spans["type"] != "GIT"
             for event in spans["events"] if "fixed" in event}
    return min((v for v in after if _numbers(v) > _numbers(pin.version)), key=_numbers, default=None)


def _read(record: dict, pin: Pin) -> Advisory:
    said = record.get("summary") or record.get("details") or ""
    return Advisory(
        names={record["id"], *record.get("aliases", [])}, summary=" ".join(said.split())[:100],
        severity=record.get("database_specific", {}).get("severity", ""), mended=_mended(record, pin),
        only_a_notice=any((a.get("database_specific") or {}).get("informational") in ("unmaintained", "notice") for a in _of(record, pin)))


def against(pin: Pin, records: Iterable[dict]) -> list[Advisory]:
    """Those against one package, each once whatever it is called."""
    each: list[Advisory] = []
    for record in records:
        if record.get("withdrawn"):
            continue
        new = _read(record, pin)
        for old in [a for a in each if a.names & new.names]:
            each.remove(old)
            new = Advisory(old.names | new.names, old.summary or new.summary, old.severity or new.severity,
                           max(filter(None, (old.mended, new.mended)), key=_numbers, default=None),
                           old.only_a_notice and new.only_a_notice)
        each.append(new)
    return sorted(each, key=lambda a: a.known_as)


# ── What is said of it ────────────────────────────────────────────────────

def show(pin: Pin, files: list[str], open_ones: list[Advisory]) -> None:
    mended = [a.mended for a in open_ones]
    by = f"mended in {max(filter(None, mended), key=_numbers)}" if all(mended) else "not all of it mended yet"
    print(f"\n{pin.name} {pin.version} ({', '.join(files)}): {by}")
    for a in open_ones:
        print(f"  {a.known_as:<20} {a.severity:<9} {a.summary}")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--count"]):
        sys.exit("give nothing, or --count")
    try:
        files = shipped()
        found = advised(set().union(*files.values()))
        ids = sorted(set().union(*found.values()))
        with concurrent.futures.ThreadPoolExecutor(8) as several:
            records = dict(zip(ids, several.map(lambda i: _osv(f"vulns/{i}"), ids)))
    except CantTell as e:
        print(f"It isn't known whether there is any: {e}", file=sys.stderr)
        return 2
    each = {pin: against(pin, (records[i] for i in sorted(those))) for pin, those in sorted(found.items())}
    still, notices, unseen = {}, 0, {}
    for pin, those in each.items():
        for a in those:
            if reasons := a.names & LOOKED_AT.keys():
                still.update(dict.fromkeys(reasons))
            elif a.only_a_notice:
                notices += 1
                if not argv:
                    print(f"{pin.name} {pin.version}, no hole: {a.summary}")
            else:
                unseen.setdefault(pin, []).append(a)
    if not argv:
        for pin, open_ones in unseen.items():
            show(pin, [name for name, pins in files.items() if pin in pins], open_ones)
        print()
    for name in sorted(LOOKED_AT.keys() - still.keys()):
        print(f"{name} is against nothing here any more: take it off the list in scripts/check_advisories.py.")
    for name, pins in files.items():
        print(f"{name}: {len(pins & unseen.keys())} of {len(pins)} packages have an advisory nobody has looked at")
    print(f"{len(still)} looked at before, and {notices} notices that aren't of a hole.")
    if unseen and argv:
        print("Which they are isn't said here: run `python scripts/check_advisories.py`.")
    return 1 if unseen else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
