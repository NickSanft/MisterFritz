"""The Google parts the desktop app fetches for the brain it runs (plan 25,
W2): every wheel of workspace-mcp's tree, for Windows on x64 and the brain
pack's Python, pinned in desktop/google-assets.json.

    python scripts/pin_google_parts.py --venv <a venv workspace-mcp runs in> [--sizes]

The versions are the venv's (the set the owner has run since plan 14's
PR 15), of what google_mcp.PACKAGE needs there and nothing else of it. Each
wheel is the one pip would choose for the pack's Python, found on PyPI with
its size and SHA-256. --sizes says how many and how much, and fetches
nothing. Without it each wheel is fetched (into --parts), checked against
PyPI's word, and looked into: what it needs, its licence, any *.data folder
and its size unpacked. Then what the wheels need is worked out again, and
must be what the venv said. tests/test_google_assets.py holds the result.
"""
from __future__ import annotations

import argparse
import email
import http.client
import importlib.metadata
import json
import re
import shutil
import sys
import tempfile
import types
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_brain_pack as pack  # noqa: E402

REPO = pack.REPO
PINS = REPO / "desktop" / "google-assets.json"
PYPI = "https://pypi.org/pypi/{name}/{version}/json"
FILES = "https://files.pythonhosted.org/"
# Says nothing of whose it is.
USER_AGENT = "wheel-pins/1"

# The pack's Python, which runs workspace-mcp (google_mcp.LAUNCHER).
_FULL = re.match(r"cpython-(\d+\.\d+\.\d+)", pack.PYTHON.name)[1]
PYTHON = tuple(int(n) for n in _FULL.split(".")[:2])
PLATFORM = "win_amd64"
# Its markers, as Windows on x64 has them.
MARKERS = {
    "implementation_name": "cpython", "implementation_version": _FULL, "os_name": "nt",
    "platform_machine": "AMD64", "platform_python_implementation": "CPython", "platform_release": "",
    "platform_system": "Windows", "platform_version": "", "python_full_version": _FULL,
    "python_version": "%d.%d" % PYTHON, "sys_platform": "win32",
}
# The tags of a wheel it can take, most wanted first, as pip orders them.
_RANK: dict[str, int] = {}
for _tag in [*cpython_tags(PYTHON, platforms=[PLATFORM]),
             *compatible_tags(PYTHON, interpreter="cp%d%d" % PYTHON, platforms=[PLATFORM])]:
    _RANK.setdefault(str(_tag), len(_RANK))

# Folders of a wheel that are left out when it is unpacked (its leave_out in
# the pins, which the shell honours), as the pack leaves them out of itself.
LEAVE_OUT: dict[str, tuple[str, ...]] = {"pywin32==312": ("adodbapi",)}

# Packages whose licence texts mention the GPL or the LGPL, and what a look at
# that version, as it is unpacked, found. One that isn't here stops it. Not
# the pack's LOOKED_AT: what it says is of the pack as it is built.
LOOKED_AT: dict[str, str] = {
    "cryptography==51.0.0": ("Its SBOM's self_cell 1.3.0 is under Apache-2.0 OR GPL-2.0-only: Apache-2.0 is "
                             "the choice."),
    "pydantic-core==2.50.5": ("Its SBOM's r-efi 5.2.0 is under MIT OR Apache-2.0 OR LGPL-2.1-or-later: MIT or "
                              "Apache-2.0 is the choice."),
    "pywin32==312": ("adodbapi, its one part under the LGPL, is left out when it is unpacked. The rest only names "
                     "the GPL: IDLE's licence, in pythonwin, is Python's."),
    "rich-rst==2.2.0": ("Its copy of Docutils is in the public domain or under the BSD 2-Clause licence. Docutils' "
                        "one GPL file, an Emacs mode (rst.el), isn't in it: it has only Python and text files."),
    "typing-extensions==4.16.0": pack._NAMED,
}

ABOUT = ("What the brain Fritz runs reads Google with: workspace-mcp and all it needs, for Windows on x64 and "
         "the brain pack's Python. Each wheel's URL, size and SHA-256, then what it needs, its licence, its "
         "*.data folders, the folders left out when it is unpacked, and its size unpacked without them. "
         "Fetched by the shell into a folder of their own, never the pack's (plan 25). Written by `python scripts/pin_google_parts.py`: don't edit it "
         "(tests/test_google_assets.py holds it).")


class PinError(Exception):
    """The pins can't be written, or aren't fit to fetch."""


def root() -> Requirement:
    """google_mcp.PACKAGE, read from its source, as importing the brain
    would read its settings."""
    said = re.search(r'^PACKAGE = "([^"]+)"$', (REPO / "google_mcp.py").read_text(encoding="utf-8"), re.M)
    return Requirement(said[1])


def installed(venv: Path) -> dict[str, tuple[str, list[str]]]:
    """Each package in a venv (its folder, or its site-packages), by its
    name as PyPI has it: its version, and what it needs. Two of one name
    (an install left half undone) stop it."""
    site = venv / "Lib" / "site-packages"
    site = site if site.is_dir() else venv
    found: dict[str, tuple[str, list[str]]] = {}
    for dist in importlib.metadata.distributions(path=[str(site)]):
        name = canonicalize_name(dist.metadata["Name"])
        if name in found:
            raise PinError(f"{site} has {name} twice: {found[name][0]} and {dist.version}.")
        found[name] = dist.version, dist.metadata.get_all("Requires-Dist") or []
    if not found:
        raise PinError(f"There are no packages in {site}.")
    return found


def closure(top: Requirement, pins: dict[str, tuple[str, list[str]]]) -> set[str]:
    """What `top` needs on the pack's Python, all the way down, by name: each
    requirement whose markers hold there, for the extras asked of it, met by
    the version in `pins`. One that isn't stops it."""
    reached: dict[str, set[str]] = {}
    wanted, unmet = [(top, "It")], []
    while wanted:
        need, by = wanted.pop()
        name = canonicalize_name(need.name)
        if name not in pins:
            unmet.append(f"{by} needs {need}, which isn't there")
            continue
        version, requires = pins[name]
        if need.url:
            unmet.append(f"{by} needs {need}, from an address of its own and not PyPI")
            continue
        if not need.specifier.contains(version, prereleases=True):
            unmet.append(f"{by} needs {need}, and {name} is {version}")
            continue
        asked = {"", *(canonicalize_name(extra) for extra in need.extras)}
        new = asked - reached.get(name, set())
        if not new:
            continue
        reached.setdefault(name, set()).update(new)
        for said in requires:
            requirement = Requirement(said)
            if any(extra == "" if requirement.marker is None
                   else requirement.marker.evaluate({**MARKERS, "extra": extra}) for extra in new):
                wanted.append((requirement, f"{name} {version}"))
    if unmet:
        raise PinError("What it needs isn't all there:\n  " + "\n  ".join(sorted(set(unmet))))
    return set(reached)


def fits(wheel: str) -> int | None:
    """How much the pack's Python wants a wheel (0 the most), by its name;
    None if it can't take it."""
    ranks = [_RANK[str(tag)] for tag in parse_wheel_filename(wheel)[3] if str(tag) in _RANK]
    return min(ranks) if ranks else None


def choose(name: str, version: str, files: list[dict]) -> pack.Part:
    """Of a release's files on PyPI, the wheel pip would take for the pack's
    Python."""
    best, yanked = None, False
    for file in files:
        if file.get("packagetype") != "bdist_wheel":
            continue
        rank = fits(file["filename"])
        if rank is None:
            continue
        if file.get("yanked"):
            yanked = True
            continue
        # Of two as wanted, the later build, as pip takes; none is before any.
        build = parse_wheel_filename(file["filename"])[2]
        key = rank, -(build[0] if build else -1)
        if best is None or key < best[0]:
            best = key, file
    if best is None:
        raise PinError(f"{name} {version} " + ("has been yanked from PyPI." if yanked else
                                              f"has no wheel for Windows on x64 and Python {_FULL}."))
    file = best[1]
    named, at, _, _ = parse_wheel_filename(file["filename"])
    if (named, at) != (canonicalize_name(name), Version(version)):
        raise PinError(f"PyPI's {file['filename']} isn't {name} {version}.")
    if not (file["url"].startswith(FILES) and file["url"].endswith("/" + file["filename"])):
        raise PinError(f"{file['filename']} isn't on {FILES}: {file['url']}")
    return pack.Part(file["filename"], file["size"], file["digests"]["sha256"], file["url"])


def _pypi(name: str, version: str) -> list[dict]:
    """A release's files, as PyPI's JSON lists them."""
    url = PYPI.format(name=urllib.parse.quote(name), version=urllib.parse.quote(version))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return json.load(answer)["urls"]
    except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
        raise PinError(f"PyPI didn't say what {name} {version} is: {e}") from e


def fetch(part: pack.Part, parts: Path) -> Path:
    """A wheel, in `parts`: fetched unless it is there already and right,
    and kept only if it is the size and SHA-256 PyPI gave."""
    kept = parts / part.name
    if kept.is_file() and kept.stat().st_size == part.size and pack._sha256(kept) == part.sha256:
        return kept
    parts.mkdir(parents=True, exist_ok=True)
    new = kept.with_name(kept.name + ".part")
    request = urllib.request.Request(part.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer, new.open("wb") as f:
            shutil.copyfileobj(answer, f)
    except (OSError, http.client.HTTPException) as e:
        new.unlink(missing_ok=True)
        raise PinError(f"{part.name} couldn't be fetched: {e}") from e
    if new.stat().st_size != part.size or pack._sha256(new) != part.sha256:
        new.unlink()
        raise PinError(f"{part.name} isn't the file PyPI described. It isn't kept.")
    new.replace(kept)
    return kept


def look_into(wheel: Path, name: str, version: str) -> dict:
    """What a fetched wheel needs, the licence it declares, its *.data
    folders (by what is in them), what is left out of it (LEAVE_OUT) and its
    size unpacked without that. Stopped if it isn't the package it is said
    to be, won't run on the pack's Python, hasn't a folder it is to be left
    without, or its licence wants a look first: pack.licences' rules, on the
    wheel, and on the parts built into it as its SBOMs list them."""
    with zipfile.ZipFile(wheel) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        info = [i.filename for i in files if re.fullmatch(r"[^/]+\.dist-info/METADATA", i.filename)]
        if len(info) != 1:
            raise PinError(f"{wheel.name} has {len(info)} METADATA files.")
        # As importlib.metadata reads it: a header of bytes past ASCII stays text.
        metadata = email.message_from_string(z.read(info[0]).decode("utf-8", errors="replace"))
        texts = [z.read(i).decode("utf-8", errors="replace") for i in files
                 if (pack._LICENCE_FILE.search(i.filename) or re.search(r"\.dist-info/sboms/", i.filename))
                 and Path(i.filename).suffix not in (".py", ".pyi")]
    if (canonicalize_name(metadata["Name"] or ""), Version(metadata["Version"] or "0")) != (name, Version(version)):
        raise PinError(f"{wheel.name} says it is {metadata['Name']} {metadata['Version']}.")
    try:
        python = SpecifierSet(metadata["Requires-Python"] or "")
    except InvalidSpecifier:
        raise PinError(f"{name} {version} says it needs Python {metadata['Requires-Python']}, which can't be read.")
    if not python.contains(_FULL, prereleases=True):
        raise PinError(f"{name} {version} needs Python {python}, and the pack's is {_FULL}")
    key = f"{name}=={Version(version)}"
    says = pack.declared(types.SimpleNamespace(metadata=metadata))
    looked = LOOKED_AT.get(key)
    if not says:
        raise PinError(f"{name} {version} declares no licence")
    if not looked and any(map(pack._GPL.search, [says, metadata.get("License") or "", *texts])):
        raise PinError(f"{name} {version} mentions the GPL")
    parts = [f.filename.split("/") for f in files]
    leave_out = list(LEAVE_OUT.get(key, ()))
    if missing := set(leave_out) - {p[0] for p in parts if len(p) > 1}:
        raise PinError(f"{name} {version} has no {', '.join(sorted(missing))} to leave out")
    return {"requires": metadata.get_all("Requires-Dist") or [], "licence": says,
            "data": sorted({p[1] for p in parts if p[0].endswith(".data") and len(p) > 2}), "leave_out": leave_out,
            "unpacked": sum(f.file_size for f, p in zip(files, parts) if p[0] not in leave_out)}


def pins_text(top: Requirement, pinned: dict[str, tuple[pack.Part, dict]]) -> str:
    """desktop/google-assets.json, of each package's wheel and what was found
    in it."""
    packages = [{"name": part.name, "url": part.url, "size": part.size, "sha256": part.sha256, **found}
                for part, found in (pinned[name] for name in sorted(pinned))]
    return json.dumps({"about": ABOUT, "for": str(top), "unpacked": sum(p["unpacked"] for p in packages),
                       "packages": packages}, indent=2) + "\n"


def pin(venv: Path, parts: Path, sizes_only: bool = False, say=print) -> None:
    top = root()
    have = installed(venv)
    names = sorted(closure(top, have))
    chosen = {name: choose(name, have[name][0], _pypi(name, have[name][0])) for name in names}
    said = f"{len(chosen)} wheels, {sum(p.size for p in chosen.values()) / 1e6:.1f} MB to fetch"
    # What of the venv it doesn't need, to be looked over: pip, and seldom more.
    say(said + f"; not needed from the venv: {', '.join(sorted(set(have) - set(names))) or 'nothing'}")
    if sizes_only:
        return
    pinned, stopped = {}, []
    for name, part in chosen.items():
        wheel = fetch(part, parts)
        try:
            pinned[name] = part, look_into(wheel, name, have[name][0])
        except PinError as e:
            stopped.append(str(e))
    if stopped:
        raise PinError("These need a look before they are fetched:\n  " + "\n  ".join(stopped))
    # The wheels' own word on what they need, which is what is fetched.
    again = closure(top, {name: (have[name][0], found["requires"]) for name, (_, found) in pinned.items()})
    if again != set(names):
        raise PinError(f"The wheels don't need what the venv's packages said: {sorted(again ^ set(names))}")
    PINS.write_bytes(pins_text(top, pinned).encode("utf-8"))
    say(f"Pinned in {PINS}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Pin the Google parts the desktop app fetches.")
    parser.add_argument("--venv", type=Path, required=True, help="a venv workspace-mcp runs in")
    parser.add_argument("--sizes", action="store_true", help="say how many and how much, and fetch nothing")
    parser.add_argument("--parts", type=Path, default=Path(tempfile.gettempdir()) / "fritz-google-parts",
                        help="where what is fetched is kept (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        pin(args.venv.resolve(), args.parts.resolve(), args.sizes)
    except PinError as e:
        print(f"Not pinned: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
