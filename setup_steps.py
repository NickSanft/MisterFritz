"""What setting Fritz up takes, as steps: find Ollama, get his models ready,
check a Discord bot's token, find the town his weather is for.

Standard library only, and nothing of Fritz's own, ever: fritz_utils, beneath
every other module, takes from it what he sees with (eyes_for) and where
Ollama is called (to_call). For setting him up, two things use it: the
terminal wizard (scripts/setup.py), run before anything is installed, which
calls the functions; and the desktop app's setup (plan 19), which runs

    python setup_steps.py <step>

with the Python it carries. A step reads one JSON object from standard input,
up to its end, and prints JSON, one object to a line: any number of

    {"event": "progress", ...}

and then exactly one of

    {"event": "done", ...}                              exit status 0
    {"event": "failed", "why": "<a word>", "say": "<a sentence>"}        1

`why` is for a program, `say` for a person. The steps:

    ollama   {"host"?}            done: version, models (name, ready, download),
                                  here (it is this PC's own)
    models   {"host"?, "models"}  progress: model, doing, done?, total?
                                  done: models
    discord  {"token"}            done: bot, application_id, owner (id, name),
                                  public
    place    {"name"}             done: places (name, latitude, longitude)

A token comes in on standard input, never as an argument (those are in every
process list), and is in nothing that comes out, a failure's words included.
Ending the process stops a step. The next `models` goes on from what Ollama
has downloaded, unless it has restarted since: it then clears what was left
half done.
"""
from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import re
import shutil
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

OLLAMA_HOST = "http://127.0.0.1:11434"
# Two settings of Ollama's own server that keep down the RAM it holds for old
# prompts: at most this many checkpoints of each (32 without it), and this many
# MiB of prompts put by (8192). They cover all that Ollama runs, so they are
# offered and never set unasked: scripts/setup.py prints them, the desktop
# app has a tick for them (its ollama_memory.rs holds the same two), and the
# README says what they do.
OLLAMA_MEMORY = {"LLAMA_ARG_CTX_CHECKPOINTS": "8", "LLAMA_ARG_CACHE_RAM": "4096"}
# His whole context: the persona, the tools and the memories are past what
# Ollama gives a model by default, and what doesn't fit it drops unasked.
CONTEXT = 32768


class Model(NamedTuple):
    """One of his models: made from `base`, with `context` set on it.
    `bytes` is about what downloading the base takes."""
    name: str
    base: str
    context: int | None
    bytes: int


# The same as modelfiles/ (a test holds the two together), as Ollama's API
# takes them: no `ollama` command and no file needed.
MODELS = {m.name: m for m in (
    Model("gemma4-fritz", "gemma4:12b", CONTEXT, 8_022_000_000),
    Model("gpt-oss", "gpt-oss:20b", CONTEXT, 13_793_000_000),
    Model("llama3.2", "llama3.2", CONTEXT, 2_019_000_000),
    Model("llava", "llava", CONTEXT, 4_733_000_000),
    Model("mxbai-embed-large", "mxbai-embed-large", None, 670_000_000),
)}

# What looks at his pictures where what he thinks with can't.
EYES = "llava"


def is_gemma4(model: str) -> bool:
    """Whether `model` is a Gemma 4, by its name: gemma4... as his own
    gemma4-fritz is. One can look at a picture, and stop its thinking."""
    return model.rsplit("/", 1)[-1].casefold().startswith("gemma4")


def eyes_for(thinking: str) -> str:
    """What looks at the pictures he is sent, where VISION_MODEL names
    nothing: `thinking`, what he thinks with, if that is a Gemma 4, and
    llava if not. Of 26 questions about nine pictures, Gemma 4 12B had 26
    right and llava 5; and a picture turn takes some ten seconds with it,
    not a minute, as nothing has to make room for it on the card."""
    return thinking if is_gemma4(thinking) else EYES


def to_call(host: str, this_pc: str = "") -> str:
    """`host`, an OLLAMA_HOST as people write it, as an address to call.

    Ollama reads the same name for where it listens. Every address of this PC
    (0.0.0.0) is one to listen at, so that others can reach it, and Windows
    lets nobody call it: this PC's own is meant. `this_pc` is what the PC is
    called from where he runs, if that is a container on it: there, this PC's
    own address is the container's, which has no Ollama."""
    host = host.strip()
    named = re.match(r"(\w+://)?(0\.0\.0\.0|\[::\]|127\.0\.0\.1|localhost|\[::1\])(?=[:/]|$)", host, re.I)
    if not named or not (this_pc or named[2] in ("0.0.0.0", "[::]")):
        return host
    return f"{named[1] or ''}{this_pc or '127.0.0.1'}{host[named.end():]}"


# Ollama says nothing while it checks a large file it has downloaded.
_OLLAMA_QUIET_S = 600
_TIMEOUT_S = 15

_AGAIN = "Try again: it goes on from what it has, unless Ollama has restarted since."
# Left free besides what a download takes: a full drive stops the rest of a PC.
_SPARE_BYTES = 1_000_000_000

Say = Callable[[dict], None]


class Failed(Exception):
    """A step that can't be done: `why` for a program, `say` for a person."""

    def __init__(self, why: str, say: str) -> None:
        super().__init__(say)
        self.why, self.say = why, say


# ── Ollama ─────────────────────────────────────────────────────────────────

def _base_url(host: str | None) -> str:
    """OLLAMA_HOST as people write it, read as the brain's own client reads
    it: without http://, the port is Ollama's unless it is given."""
    url = to_call(host or "") or OLLAMA_HOST
    bare = "://" not in url
    try:
        parts = urllib.parse.urlsplit("http://" + url if bare else url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError
        if bare and parts.port is None:
            parts = parts._replace(netloc=f"{parts.netloc}:11434")
    except ValueError:
        raise Failed("bad_input", "That isn't an address for Ollama: it looks like http://127.0.0.1:11434.") from None
    return parts.geturl().rstrip("/")


def on_this_pc(host: str | None) -> bool:
    """Whether the Ollama at `host`, as people write it, is this PC's own."""
    host = urllib.parse.urlsplit(_base_url(host)).hostname or ""
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def address(host: str | None) -> str:
    """Where that is, however it is written: http://localhost:11434 and
    127.0.0.1 are one place."""
    return to_call(_base_url(host).casefold(), "127.0.0.1")


def _ollama(url: str, path: str, body: dict | None = None, timeout: float = _TIMEOUT_S) -> http.client.HTTPResponse:
    data = None if body is None else json.dumps(body).encode()
    try:
        request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
        # An office's proxy knows nothing of this PC's own Ollama, and Windows'
        # list of exceptions needn't have 127.0.0.1.
        direct = [urllib.request.ProxyHandler({})] if on_this_pc(url) else []
        return urllib.request.build_opener(*direct).open(request, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Failed("no_ollama", f"Ollama isn't answering at {url} ({_reason(e)}).") from e


def _reason(error: Exception) -> str:
    """What went wrong, in the system's words."""
    inner = getattr(error, "reason", None) or error
    return str(getattr(inner, "strerror", None) or inner or type(inner).__name__)[:200]


def _ollama_json(url: str, path: str, body: dict | None = None) -> dict:
    try:
        with _ollama(url, path, body) as answer:
            said = json.loads(answer.read())
    except urllib.error.HTTPError as e:
        raise Failed("no_ollama", f"What answers at {url} isn't Ollama, or is a broken one (HTTP {e.code}).") from e
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Failed("no_ollama", f"What answers at {url} isn't Ollama, or is a broken one ({_reason(e)}).") from e
    if not isinstance(said, dict):
        raise Failed("no_ollama", f"What answers at {url} isn't Ollama.")
    return said


def _tagged(name: str) -> str:
    """A model's full name: Ollama lists `llama3.2` as `llama3.2:latest`."""
    return name if ":" in name else f"{name}:latest"


def _listed(url: str) -> set[str]:
    """The models Ollama has whole. One half downloaded isn't listed."""
    models = _ollama_json(url, "/api/tags").get("models") or []
    return {_tagged(str(m.get("name", ""))) for m in models if isinstance(m, dict)}


def _context(url: str, name: str) -> int | None:
    """The context set on a model Ollama has, if one is."""
    parameters = str(_ollama_json(url, "/api/show", {"model": name}).get("parameters") or "")
    found = re.search(r"^num_ctx\s+(\d+)", parameters, re.M)
    return int(found[1]) if found else None


def _state(url: str, model: Model, listed: set[str]) -> str:
    """`ready`: there, and with a context set on it, his own number or one
    the owner chose. `bare`: there without one, as a model pulled by hand is,
    and Ollama's own can be too small to hold him. `broken`: listed, but
    Ollama can't read it. `absent`."""
    if _tagged(model.name) not in listed:
        return "absent"
    if model.context is None:
        return "ready"
    try:
        return "bare" if _context(url, model.name) is None else "ready"
    except Failed as e:
        if isinstance(e.__cause__, urllib.error.HTTPError):
            return "broken"
        raise


def _to_download(model: Model, state: str, listed: set[str]) -> bool:
    return state == "broken" or (state == "absent" and _tagged(model.base) not in listed)


def ollama(host: str | None = None) -> dict:
    """Ollama's version, whether it is this PC's own, and each of his models:
    is it ready, and about how many bytes there are to download for it."""
    url = _base_url(host)
    version = str(_ollama_json(url, "/api/version").get("version", "?"))
    listed = _listed(url)
    states = [(m, _state(url, m, listed)) for m in MODELS.values()]
    return {"version": version, "here": on_this_pc(url),
            "models": [{"name": m.name, "ready": state == "ready",
                        "download": m.bytes if _to_download(m, state, listed) else 0} for m, state in states]}


def _stream(url: str, path: str, body: dict) -> Iterator[dict]:
    """Ollama's answer to a long request, object by object. An error can come
    as a status or, once it has begun, as one more object."""
    doing = f"{body['model']}: "
    try:
        with _ollama(url, path, body, timeout=_OLLAMA_QUIET_S) as answer:
            for line in answer:
                if not line.strip():
                    continue
                said = json.loads(line)
                if said.get("error"):
                    raise Failed("ollama_refused", doing + str(said["error"])[:300])
                yield said
                if said.get("status") == "success":
                    return
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read())["error"]
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            why = f"HTTP {e.code}"
        raise Failed("ollama_refused", doing + str(why)[:300]) from e
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Failed("cut_off", f"{doing}Ollama stopped answering ({_reason(e)}). {_AGAIN}") from e
    raise Failed("cut_off", f"{doing}Ollama stopped before it was done. {_AGAIN}")


def _kept_in(url: str, listed: set[str]) -> Path | None:
    """The folder Ollama keeps its models in, as one it has says where it is.
    Its own settings can name another than OLLAMA_MODELS or its usual one, so
    it isn't guessed. None where it has none yet, or its folder isn't on this
    PC's drives: it is another's, or in a container of its own."""
    for name in sorted(listed) if on_this_pc(url) else ():
        try:
            modelfile = str(_ollama_json(url, "/api/show", {"model": name}).get("modelfile") or "")
            found = re.search(r"^FROM (.+)[\\/]sha256-", modelfile, re.M)
            if found and Path(found[1]).is_dir():
                return Path(found[1])
        except (Failed, OSError):
            continue
    return None


def _see_to_room(folder: Path | None, needs: int) -> None:
    """Fail unless `needs` bytes more fit in `folder`, with some to spare."""
    try:
        free = shutil.disk_usage(folder).free if folder else None
    except OSError:
        return
    if free is not None and free < needs + _SPARE_BYTES:
        where = folder.drive or folder
        raise Failed("no_room", f"His models need {(needs + _SPARE_BYTES) / 1e9:.1f} GB free on {where}, where Ollama "
                                f"keeps them, and there is {free / 1e9:.1f} GB. Make room there, then try again.")


def _takes_its_room(folder: Path, digest: str, size: int) -> bool:
    """Whether what Ollama has of a file takes the whole file's room. It makes
    one as long as it will be, with holes for what is still to come; a drive
    that can't hold those (exFAT) has the room gone from the start."""
    try:
        half = (folder / f"{digest.replace(':', '-')}-partial").stat()
    except OSError:
        return False
    if hasattr(half, "st_file_attributes"):
        holes = bool(half.st_file_attributes & stat.FILE_ATTRIBUTE_SPARSE_FILE)
    else:
        holes = half.st_blocks * 512 < half.st_size
    return half.st_size >= size and not holes


def _download(url: str, model: Model, say: Say, folder: Path | None = None, more: int = 0) -> None:
    """Pull the base. Ollama reports each of a model's files by itself: they
    are added up here, and said once for each percent. It says how much of
    each it has as it comes to it. At the first it hasn't got whole, `folder`
    is looked at for room for the rest of the model, and for the `more` bytes
    to be got after it: once, for by the last of it there may be little left."""
    files: dict[str, tuple[int, int]] = {}
    looked = folder is None
    last = None
    # Closed as it is left: Ollama goes on for as long as somebody listens.
    with contextlib.closing(_stream(url, "/api/pull", {"model": model.base, "stream": True})) as pull:
        for said in pull:
            if said.get("digest") and said.get("total"):
                has, size = int(said.get("completed") or 0), int(said["total"])
                files[said["digest"]] = has, size
                done, total = (sum(n) for n in zip(*files.values()))
                if not looked and has < size:
                    looked = True
                    rest = size - has
                    after = max(model.bytes - done - rest, 0) + more
                    _see_to_room(folder, after + (0 if _takes_its_room(folder, said["digest"], size) else rest))
                now = {"doing": "downloading", "done": done, "total": total}
                mark = (total, done * 100 // total)
            else:
                # Nothing to count: finding the files, then checking them.
                now = {"doing": "checking" if files else "starting"}
                mark = now["doing"]
            if mark != last:
                say({"model": model.name, **now})
                last = mark


def models(names: list[str], host: str | None = None, say: Say = lambda progress: None, later: int = 0) -> dict:
    """Get these of his models ready, in the order given: download what isn't
    there, and set his context on what has none. One that is ready already is
    left as it is, and one that is there under his model's name is kept: what
    its owner made of it, with only the context added. `later` is the bytes
    their caller will have it download after these, which need room too."""
    url = _base_url(host)
    wrong = [n for n in names if not isinstance(n, str) or n not in MODELS]
    if wrong or not names:
        raise Failed("bad_input", f"Name his models, from {', '.join(MODELS)}.")
    wanted = [MODELS[n] for n in dict.fromkeys(names)]
    for i, model in enumerate(wanted):
        listed = _listed(url)
        state = _state(url, model, listed)
        if _to_download(model, state, listed):
            more = sum(m.bytes for m in wanted[i + 1:] if _to_download(m, _state(url, m, listed), listed))
            _download(url, model, say, _kept_in(url, listed), more + later)
        if state != "ready" and model.context is not None:
            say({"model": model.name, "doing": "making"})
            source = model.name if state == "bare" else model.base
            for _ in _stream(url, "/api/create", {"model": model.name, "from": source, "stream": True,
                                                  "parameters": {"num_ctx": model.context}}):
                pass
        say({"model": model.name, "doing": "ready"})
    return {"models": [m.name for m in wanted]}


def context(name: str, host: str | None = None) -> int | None:
    """The context set on a model of the owner's own, if one is. Without one,
    Ollama's own can be too small to hold him (_state's `bare`)."""
    url = _base_url(host)
    if _tagged(name) not in _listed(url):
        raise Failed("no_model", f"Ollama hasn't got {name}: `ollama pull {name}` fetches it, if that is its name there.")
    return _context(url, name)


def set_context(name: str, host: str | None = None) -> None:
    """Set his context on a model of the owner's own, as on a `bare` one."""
    for _ in _stream(_base_url(host), "/api/create", {"model": name, "from": name, "stream": True,
                                                      "parameters": {"num_ctx": CONTEXT}}):
        pass


# ── Discord ────────────────────────────────────────────────────────────────

DISCORD_APPLICATION_URL = "https://discord.com/api/v10/applications/@me"


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would be followed with the token in hand."""

    def redirect_request(self, *args, **kwargs):
        return None


def _owner(application: dict) -> dict | None:
    """The person who owns the bot. A team's application has the team as its
    owner, and the team has the person."""
    team = application.get("team")
    if not team:
        person = application.get("owner") or {}
    else:
        person = next((m["user"] for m in team.get("members") or []
                       if m.get("user", {}).get("id") == team.get("owner_user_id")), {})
    if not str(person.get("id") or "").isdigit():
        return None
    return {"id": str(person["id"]), "name": str(person.get("global_name") or person.get("username") or "")}


def discord(token: str) -> dict:
    """Ask Discord whose token this is: the bot, the person who owns it, and
    whether anyone can add the bot to a server (its Public Bot setting)."""
    token = token.strip() if isinstance(token, str) else ""
    # Nothing else may reach a header: Python's refusal would quote it.
    if not re.fullmatch(r"[\w.=-]+", token, re.ASCII):
        raise Failed("not_a_token", "That isn't a bot token: those are one run of letters, digits, dots and dashes.")
    request = urllib.request.Request(DISCORD_APPLICATION_URL, headers={
        "Authorization": f"Bot {token}", "User-Agent": "MisterFritz-Setup/0.1"})
    try:
        with urllib.request.build_opener(_NoRedirects).open(request, timeout=_TIMEOUT_S) as answer:
            said = json.loads(answer.read())
        return {"bot": str((said.get("bot") or {}).get("username") or said["name"]),
                "application_id": str(said["id"]),
                "owner": _owner(said),
                "public": said.get("bot_public") is True}
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise Failed("refused", "Discord refused the token. Copy it again from the Bot page: "
                                    "Reset Token makes a new one.") from None
        raise Failed("no_discord", f"Discord couldn't check the token (HTTP {e.code}). Try again.") from None
    except (OSError, http.client.HTTPException) as e:
        raise Failed("no_discord", f"Discord can't be reached ({_reason(e)}).") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Failed("no_discord", "What answered wasn't Discord. Is there a sign-in page on this network?") from None


# ── Where his weather is for ───────────────────────────────────────────────

# Open-Meteo's, whom the brain has the weather from (widgets.py): no key. The
# places are GeoNames'.
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
_PLACES = 8


def _called(found: dict, *parts: str) -> str:
    """A place by these of its names, none of them twice."""
    names = ["".join(c for c in str(found.get(part) or "") if c.isprintable()).strip()[:60] for part in parts]
    return ", ".join(dict.fromkeys(filter(None, names)))


def place(name: str) -> dict:
    """The places called `name`, each by a name no other of them has, and
    where it is to about a kilometre, which is near enough for weather."""
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not 2 <= len(name) <= 100:
        raise Failed("bad_input", "Type the name of a town.")
    query = urllib.parse.urlencode({"name": name, "count": _PLACES, "language": "en", "format": "json"})
    request = urllib.request.Request(f"{GEOCODING_URL}?{query}", headers={"User-Agent": "MisterFritz-Setup/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as answer:
            found = json.loads(answer.read()).get("results") or []
        short = [_called(f, "name", "admin1", "country") for f in found]
        places: dict[str, dict] = {}
        for f, called in zip(found, short):
            if short.count(called) > 1:
                called = _called(f, "name", "admin2", "admin1", "country")
            at = {"latitude": round(float(f["latitude"]), 2), "longitude": round(float(f["longitude"]), 2)}
            # The first of two nobody could tell apart: the better known comes first.
            if called:
                places.setdefault(called, {"name": called, **at})
        return {"places": list(places.values())}
    except urllib.error.HTTPError as e:
        raise Failed("no_places", f"Open-Meteo couldn't look for it (HTTP {e.code}). Try again.") from None
    except (OSError, http.client.HTTPException) as e:
        raise Failed("no_places", f"Open-Meteo can't be reached ({_reason(e)}).") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Failed("no_places", "What answered wasn't Open-Meteo. Is there a sign-in page on this network?") from None


# ── As a program ───────────────────────────────────────────────────────────

STEPS: dict[str, Callable[[dict, Say], dict]] = {
    "ollama": lambda asked, say: ollama(asked.get("host")),
    "models": lambda asked, say: models(asked.get("models") or [], asked.get("host"), say),
    "discord": lambda asked, say: discord(asked.get("token")),
    "place": lambda asked, say: place(asked.get("name")),
}


def _print(event: str, fields: dict) -> None:
    # ASCII (json's default), so that no console's encoding matters; at once,
    # as somebody is watching.
    print(json.dumps({"event": event, **fields}), flush=True)


def main(argv: list[str], steps: dict[str, Callable[[dict, Say], dict]] = STEPS) -> int:
    """One of `steps`, for the program that has them (this one, or bring_over.py)."""
    if len(argv) != 1 or argv[0] not in steps:
        program = os.path.basename(sys.argv[0])
        print(f"usage: python {program} {'|'.join(steps)}   (its JSON on standard input)", file=sys.stderr)
        return 2
    try:
        try:
            asked = json.loads(sys.stdin.buffer.read())
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            raise Failed("bad_input", "Standard input wasn't one JSON object.")
        done = steps[argv[0]](asked, lambda progress: _print("progress", progress))
    except Failed as e:
        _print("failed", {"why": e.why, "say": e.say})
        return 1
    except Exception as e:
        # The kind alone: an error's words may quote what came in.
        _print("failed", {"why": "broken", "say": f"This step of the setup has a fault ({type(e).__name__})."})
        return 1
    _print("done", done)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
