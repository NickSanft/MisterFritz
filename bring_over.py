"""Bring over what a brain run from a folder knows, for the one the desktop
app runs (plan 19, I7).

Two steps, which the app runs with the brain's own Python as it does
setup_steps.py's, and which speak as those do (one JSON object in, JSON lines
out):

    look    what is in the folder the owner chose, and whether a brain is
            running from it;
    bring   a copy of it all in a new folder, by the names the app's brain
            has for each, and a settings file made for it there.

Nothing in the folder is changed but the note in its lock, which is held for
as long as the copy takes, so that nobody starts that brain meanwhile. The
app puts the copy in its brain's place (bring.rs), between two starts, with
what was there before set aside.

What isn't brought: what the app sets for its brain itself, what runs no
surface it has, and what fits the programs of the other one (LEFT_BEHIND). The
Discord token is the app's to read and to seal, and never passes through here.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import IO, Callable, NamedTuple

import brain_lock
import setup_steps
from setup_steps import Failed, Say

# ── His settings ───────────────────────────────────────────────────────────

# Those that go over as they are. A test has every setting the code reads in
# this list, in HIS_PLACES or in LEFT_BEHIND, so that a new one is decided on.
BROUGHT = frozenset({
    "ADMIN_LEGACY_NAME_MATCH", "ADMIN_USERS", "AGENT_RECURSION_LIMIT", "ANONYMIZED_TELEMETRY", "ANSWER_MAX_TOKENS",
    "AUDIT_LOG_BACKUPS", "AUDIT_LOG_MAX_BYTES", "BLOCKING_POOL_SIZE", "CHAT_ALLOWED_USERS", "CHAT_CODE_HIGHLIGHT", "CHAT_COOKIE_SECURE",
    "CHAT_DOC_UPLOAD_MAX_BYTES", "CHAT_IMAGE_UPLOAD_MAX_BYTES", "CHAT_PASSWORD", "CHROMA_COLLECTION_NAME",
    "COMPANION_MAX_CLIENTS", "COMPANION_TTS", "DISCORD_ALLOWED_GUILDS", "DISCORD_ERROR_DETAIL", "DISCORD_FILE_MAX_MB",
    "DISCORD_RECORDING_MAX_MIN", "DISCORD_STREAM_MIN_INTERVAL", "DISCORD_VOICE_REPLIES", "DOC_MAX_FILE_MB",
    "DOC_STORAGE_DESCRIPTION", "DOCUMENTS_SHARED", "EMBEDDING_MODEL", "EXEC_AFTER_THE_WEB", "EXEC_ALLOWED_COMMANDS", "EXEC_ENV_PASSTHROUGH",
    "EXEC_OUTPUT_TRUNCATE", "EXEC_REQUIRE_ADMIN", "EXEC_TIMEOUT_MAX", "FAST_OLLAMA_MODEL", "GOOGLE_MCP_COMMAND",
    "GOOGLE_MCP_CREDENTIALS_DIR", "GOOGLE_MCP_ENABLED", "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET",
    "GOOGLE_USER_EMAIL", "GOOGLE_WEB_ENABLED", "GW2_ENABLED", "GW2_IN_PUBLIC", "GW2_KEY_SECRET", "GW2_WEB_ENABLED", "HISTORY_TOKEN_BUDGET",
    "IDENTITY_LINKS",
    "IMAGE_GEN_MAX_CONCURRENCY", "KOKORO_VOICE", "LOG_FORMAT", "LOG_LEVEL", "MAX_FILE_SIZE_BYTES", "MAX_READ_LINES",
    "MAX_SCHEDULES_PER_USER", "MEMORY_EXTRACT_MIN_REPLY_CHARS", "MEMORY_EXTRACT_MIN_USER_CHARS",
    "MEMORY_INJECT_MAX_CHARS", "MODEL_CONTEXT", "OLLAMA_HOST", "OLLAMA_KEEP_ALIVE", "OLLAMA_THINK", "OLLAMA_TIMEOUT", "PLEX_ENABLED", "PLEX_URL",
    "RELAY_AGENT_TOOL_ENABLED",
    "RELAY_ENABLED", "RELAY_MAX_BODY_CHARS", "RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR",
    "RELAY_MAX_PER_SENDER_PER_HOUR", "RELAY_REPLY_WINDOW_MIN", "RELAY_RETENTION_DAYS", "ROOT_USER",
    "SCHEDULE_MIN_DELAY_MIN", "SCHEDULE_TIMEZONE", "SCRAPE_MAX_CHARS", "STREAM_MIN_CHARS", "SUMMARIZE_ASYNC",
    "SUMMARIZE_THRESHOLD", "THINKING_OLLAMA_MODEL", "THREADS_PER_CHANNEL", "TTS_MAX_CONCURRENCY", "VISION_MODEL",
    "WEATHER_LATITUDE", "WEATHER_LONGITUDE", "WEATHER_PLACE", "WEATHER_UNIT", "WHISPER_BEAM_SIZE",
    "WHISPER_INITIAL_PROMPT", "WHISPER_LANGUAGE", "WHISPER_VAD_FILTER",
})
# Where his things are: worked out below, as the app's brain has places of
# its own for them.
HIS_PLACES = frozenset({
    "AUDIT_LOG_PATH", "CHAT_DB_NAME", "CHROMA_DB_PATH", "DB_NAME", "DOC_FOLDER", "SCHEDULE_DB", "WORKSPACES_ROOT",
})
# Left as well, and said to the owner when they are set, as he does without
# them from then on: a surface the app's brain hasn't, and what fits the
# programs the other was run with.
MISSED = {
    "COMPANION_BIND": "He answers this PC alone.",
    "FFMPEG_PATH": "He looks for ffmpeg himself.",
    "FFPROBE_PATH": "He looks for ffmpeg himself.",
    "KOKORO_DIR": "He speaks with the voice Settings › Voice fetches.",
    "TELEGRAM_BOT_TOKEN": "He isn't on Telegram.",
    "VOICE_ENGINE": "He speaks with the voice Settings › Voice fetches.",
    "WHISPER_COMPUTE_TYPE": "He hears with the processor.",
    "WHISPER_DEVICE": "He hears with the processor.",
    "WHISPER_MODEL": "He hears with Whisper's small model.",
}
# What some of them say where he does that anyway.
AS_HE_DOES = {"COMPANION_BIND": "127.0.0.1", "VOICE_ENGINE": "kokoro", "WHISPER_COMPUTE_TYPE": "int8", "WHISPER_DEVICE": "cpu",
              "WHISPER_MODEL": "small"}
# Those the app sets itself, or that mean nothing to its brain.
LEFT_BEHIND = frozenset({
    *MISSED, "ADMIN_PANEL_PASSWORD", "ADMIN_PANEL_PORT", "AUTO_DOWNLOAD_NLTK", "CHAT_COOKIE_SECRET", "CHROMA_PATH",
    "CINEMA_ADDRESS", "CINEMA_WORD",
    "COMPANION_ENABLED", "COMPANION_TOKEN", "DISCORD_BOT_TOKEN", "FRITZ_GOOGLE", "FRITZ_GOOGLE_TOKENS", "FRITZ_HEARING",
    "FRITZ_DOCKER_HOST", "FRITZ_HOME", "FRITZ_STOP_WITH_STDIN",
    "FRITZ_WRITE_DIAGRAMS", "METRICS_HOST", "METRICS_PORT",
})
# What he thought with when his settings didn't say, before Gemma 4 was his
# default (plan 18, M9): for a brain whose own code isn't in its folder.
THINKS_WITH = {"THINKING_OLLAMA_MODEL": "gpt-oss", "FAST_OLLAMA_MODEL": "llama3.2"}
_DEFAULT = re.compile(r'^(THINKING_OLLAMA_MODEL|FAST_OLLAMA_MODEL) = os\.environ\.get\("\1", "([^"\n]+)"\)', re.M)
# The older config.json's names for some (fritz_utils._env_or_json).
IN_JSON = {"ROOT_USER": "root_user", "DOC_STORAGE_DESCRIPTION": "doc_storage_description",
           "TELEGRAM_BOT_TOKEN": "telegram_bot_token"}


class Brain(NamedTuple):
    """A brain's folder, as it finds its own things from there."""

    folder: Path
    settings: dict[str, str]
    database: Path
    chats: Path
    schedules: Path
    memories: Path
    workspaces: Path
    documents: Path
    audit: Path


def _settings(folder: Path) -> dict[str, str]:
    from dotenv import dotenv_values
    try:
        said = dotenv_values(folder / ".env") if (folder / ".env").is_file() else {}
    except (OSError, UnicodeDecodeError):
        raise Failed("unreadable", "His settings file there (.env) can't be read.") from None
    # As os.environ has them: on Windows, in capitals.
    settings = {name.upper(): value for name, value in said.items() if value is not None}
    try:
        older = json.loads((folder / "config.json").read_bytes())
    except (OSError, ValueError):
        older = {}
    for name, its in IN_JSON.items():
        if not settings.get(name) and isinstance(older, dict) and isinstance(older.get(its), str):
            settings[name] = older[its]
    return settings


def _brain(folder: str | None, home: str | None) -> Brain:
    """The one run from `folder`, or why there is none to bring."""
    if not folder or not os.path.isabs(folder) or not os.path.isdir(folder):
        raise Failed("not_his", "That isn't a folder on this PC.")
    at = Path(os.path.realpath(folder))
    if home and (at == (its := Path(os.path.realpath(home))) or its in at.parents):
        raise Failed("himself", "That is the folder he has now. Choose the one you ran him from before.")
    settings = _settings(at)

    def place(name: str, default: str) -> Path:
        # A relative one is from his folder, as he moves there first; a blank
        # one is one left out, as he has it.
        return Path(os.path.normpath(at / (settings.get(name, "").strip() or default)))

    database = place("DB_NAME", "fritz.db")
    found = Brain(at, settings, database, place("CHAT_DB_NAME", str(database)), place("SCHEDULE_DB", str(database)),
                  place("CHROMA_DB_PATH", "chroma_store"), place("WORKSPACES_ROOT", "workspaces"),
                  place("DOC_FOLDER", "input"), place("AUDIT_LOG_PATH", "audit.log"))
    if not any(_tables(db) & {"checkpoints", "schedules"} for db in {found.database, found.chats, found.schedules}):
        raise Failed("not_his", "He has kept nothing in that folder. It is the one with his fritz.db in it, "
                                "where you started him from.")
    if not found.memories.is_dir():
        raise Failed("not_whole", "His database is in that folder, but his memories (chroma_store) aren't. Choose the "
                                  "one you started him from, with his settings (.env) in it.")
    return found


# ── His databases ──────────────────────────────────────────────────────────

def _read_only(db: Path) -> sqlite3.Connection:
    # With no log beside it, nothing is being written: opened as a file that
    # never changes, it has SQLite leave no files of its own there.
    still = "" if db.with_name(db.name + "-wal").exists() else "&immutable=1"
    return sqlite3.connect(f"{db.as_uri()}?mode=ro{still}", uri=True)


def _asked(db: Path, query: str, *values: object) -> list[tuple]:
    """What `query` finds there; nothing where there is no such table, or no
    database."""
    if not db.is_file():
        return []
    conn = None
    try:
        conn = _read_only(db)
        return conn.execute(query, values).fetchall()
    except sqlite3.Error:
        return []
    finally:
        if conn:
            conn.close()


def _tables(db: Path) -> set[str]:
    return {name for (name,) in _asked(db, "SELECT name FROM sqlite_master WHERE type = 'table'")}


def _conversations(brain: Brain, desk: str | None = None) -> int:
    """How many there are, or of one desk's alone."""
    threads = {thread for (thread,) in _asked(brain.chats, "SELECT DISTINCT thread_id FROM checkpoints")}
    return len(threads if desk is None else [t for t in threads if t == desk or str(t).startswith(desk + "#")])


# ── What goes where ────────────────────────────────────────────────────────

class Item(NamedTuple):
    """One file to copy: from where, and to what name in the new folder."""

    source: Path
    name: str
    size: int


def _long(path: Path) -> str:
    """A path Windows takes however long it is."""
    said = os.path.abspath(path)
    if os.name != "nt" or said.startswith("\\\\"):
        return said
    return "\\\\?\\" + said


def _tree(folder: Path, name: str, but: frozenset[str]) -> tuple[list[Item], list[str]]:
    """The files under `folder`, and its folders, by their names under
    `name`, without those called as `but` has it. What is a link to somewhere else is left: it isn't in there."""
    files: list[Item] = []
    folders: list[str] = []
    if not folder.is_dir():
        return files, folders

    def refuse(e: OSError) -> None:
        raise e

    root = _long(folder)
    for at, inside, names in os.walk(root, onerror=refuse):
        here = os.path.join(name, os.path.relpath(at, root)) if at != root else name
        folders.append(here)
        inside[:] = [d for d in inside if not (os.path.islink(p := os.path.join(at, d)) or os.path.isjunction(p))]
        for file in names:
            path = os.path.join(at, file)
            if file in but or os.path.islink(path):
                continue
            files.append(Item(Path(path), os.path.join(here, file), os.path.getsize(path)))
    return files, folders


def _documents(brain: Brain) -> tuple[str | None, str | None]:
    """Where his documents go, and how his settings say where: those in his
    folder are brought, and those elsewhere stay where they are."""
    said = brain.settings.get("DOC_FOLDER", "")
    try:
        there = brain.documents.relative_to(brain.folder)
    except ValueError:
        return None, str(brain.documents)
    if there == Path("."):
        # His whole folder is his documents': it stays the one he reads.
        return None, str(brain.documents)
    # His index has each by the path as the settings say it: the same words
    # keep it good, where they name the same place.
    return "input", said if said and os.path.normpath(said) == "input" else None


def _items(brain: Brain) -> tuple[list[Item], list[str]]:
    """Everything there is to copy. His databases come as one file each."""
    files: list[Item] = []
    folders: list[str] = []
    for db, name in _databases(brain).items():
        if db.is_file():
            files.append(Item(db, name, sum(os.path.getsize(part) for part, _ in _with_its_logs(db))))
    its, _ = _documents(brain)
    index = frozenset({INDEX, *(INDEX + ending for ending in ("-wal", "-shm", "-journal"))})
    for folder, name, but in ((brain.memories, "chroma_store", index | {brain_lock.LOCK_FILE_NAME}),
                              (brain.workspaces, "workspaces", frozenset()),
                              *([(brain.documents, its, frozenset())] if its else [])):
        more, inside = _tree(folder, name, but)
        files += more
        folders += inside
    for log in sorted(brain.audit.parent.glob(brain.audit.name + "*")) if brain.audit.parent.is_dir() else []:
        kept = log.name.removeprefix(brain.audit.name)
        if log.is_file() and re.fullmatch(r"(\.\d+)?", kept):
            files.append(Item(log, "audit.log" + kept, log.stat().st_size))
    return files, folders


# The database of his memories, in their folder: Chroma's own.
INDEX = "chroma.sqlite3"


def _with_its_logs(db: Path) -> list[tuple[Path, str]]:
    """A database's file, and those a brain that was killed left beside it:
    what it had written last is in them, or what it hadn't done writing."""
    parts = [(db.with_name(db.name + ending), ending) for ending in ("", "-wal", "-journal")]
    return [(part, ending) for part, ending in parts if part.is_file()]


def _databases(brain: Brain) -> dict[Path, str]:
    """Each of his databases, once, and what it is called here."""
    names = {brain.database: "fritz.db", brain.memories / INDEX: os.path.join("chroma_store", INDEX)}
    names.setdefault(brain.chats, "chat.db")
    names.setdefault(brain.schedules, "schedules.db")
    return names


# ── The steps ──────────────────────────────────────────────────────────────

def _running(brain: Brain) -> str | None:
    """Who runs on his memories now. Nobody: then nobody can until this
    process ends, as it has their lock."""
    try:
        brain_lock.hold("bringing him over", str(brain.memories))
    except brain_lock.BrainBusy as e:
        return e.holder
    return None


def look(asked: dict) -> dict:
    brain = _brain(asked.get("folder"), asked.get("home"))
    files, _ = _read(brain)
    return {
        "folder": str(brain.folder),
        "running": _running(brain) is not None,
        "conversations": _conversations(brain),
        "documents": sum(1 for f in files if Path(f.name).parts[0] == "input"),
        "bytes": sum(f.size for f in files),
        "used": int(max(f.source.stat().st_mtime for f in files if f.source in _databases(brain))),
        "missed": _missed(brain, asked.get("pc", [])),
    }


def _missed(brain: Brain, pc: list[str]) -> list[str]:
    """What he does otherwise here. `pc` is the names this PC's environment
    sets: he was told those there, and here only where Ollama is."""
    said = {name: brain.settings.get(name, "").strip().lower() for name in MISSED}
    missed = sorted({MISSED[name] for name, value in said.items() if value not in ("", AS_HE_DOES.get(name))})
    if untold := sorted((BROUGHT | {"DISCORD_BOT_TOKEN"}) - {"OLLAMA_HOST"} & {name.upper() for name in pc}):
        missed.append(f"He isn't told what is set in Windows itself: {', '.join(untold)}.")
    return missed


def _read(brain: Brain) -> tuple[list[Item], list[str]]:
    try:
        return _items(brain)
    except OSError as e:
        raise Failed("unreadable", f"{e.filename or 'His folder'} can't be read: {e.strerror}.") from None


# What is left free where it goes: he, and Windows, need some.
SPARE = 200 * 1024 * 1024
_PIECE = 4 * 1024 * 1024


def _couldnt(what: object, why: object) -> Failed:
    return Failed("copy", f"{str(what).removeprefix(_LONG)} couldn't be copied: {why}. Nothing has changed here.")


def bring(asked: dict, say: Say = lambda progress: None) -> dict:
    """Copy it all into `into`, a new folder, for the brain whose folder is
    `home`; whether this desk, `desk`, is to be linked to its owner."""
    brain, into, home = _brain(asked.get("folder"), asked.get("home")), Path(asked["into"]), Path(asked["home"])
    desk = asked["desk"]
    if _running(brain):
        raise Failed("running", "He is running from that folder now. Stop him there, then try again.")
    files, folders = _read(brain)
    total = sum(f.size for f in files)
    free = shutil.disk_usage(into.parent).free
    if free < total + SPARE:
        needs = (total + SPARE) / 1e9
        raise Failed("no_room", f"It needs {needs:.1f} GB free on that drive, and there is {free / 1e9:.1f} GB.")
    told = -1

    def got(so_far: int) -> None:
        nonlocal told
        if (share := so_far * 100 // max(total, 1)) != told:
            told = share
            say({"done": min(so_far, total), "total": total})

    try:
        into.mkdir()
        for name in folders:
            os.makedirs(_long(into / name), exist_ok=True)
        databases, done = _databases(brain), 0
        got(0)
        for file in files:
            if file.source in databases:
                _copy_database(file, into / file.name, lambda n, so_far=done: got(so_far + n))
            else:
                _copy(file, into / file.name, lambda n, so_far=done: got(so_far + n))
            done += file.size
            got(done)
        _his_workspaces(brain, into, home)
        with open(into / ".env", "x", encoding="utf-8", newline="") as env:
            env.write(_his_settings(brain, desk))
            _kept(env)
    except OSError as e:
        raise _couldnt(e.filename or "One of his files", e.strerror or e) from None
    return {"link_desk": _link(brain, desk)}


# fritz_utils.KNOWN_PLATFORMS, duplicated as that is slow to import; a test
# holds the two together.
PLATFORMS = ("discord", "telegram", "web", "local", "desktop")


def _link(brain: Brain, desk: str) -> bool:
    """Whether his owner is somebody this desk could be, and he hasn't known
    the desk as somebody of its own: then it is left as it was."""
    owner = brain.settings.get("ROOT_USER", "")
    platform, _, who = owner.partition("-")
    return platform.lower() in PLATFORMS and who != "" and owner != desk and not _conversations(brain, desk)


_LONG = "\\\\?\\"


def _kept(file: IO) -> None:
    """Have it on the disk: once this step is done the copy counts as whole,
    and is to be that after a power cut too."""
    file.flush()
    os.fsync(file.fileno())


def _copy(file: Item, to: Path, got: Callable[[int], None]) -> None:
    # Beside its content, when it was written: his index tells by that
    # whether a document has changed.
    with open(_long(file.source), "rb") as source, open(_long(to), "xb") as target:
        so_far = 0
        while piece := source.read(_PIECE):
            target.write(piece)
            so_far += len(piece)
            got(so_far)
        _kept(target)
    shutil.copystat(_long(file.source), _long(to))


def _copy_database(file: Item, to: Path, got: Callable[[int], None]) -> None:
    """With its logs, which SQLite makes one of again here, where its brain
    doesn't keep it; and looked through, so that a damaged one isn't his."""
    so_far = 0
    for part, ending in _with_its_logs(file.source):
        _copy(Item(part, "", 0), to.with_name(to.name + ending), lambda n, before=so_far: got(before + n))
        so_far += os.path.getsize(part)
    conn = sqlite3.connect(to)
    try:
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise _couldnt(file.source, "it is damaged")
    except sqlite3.Error as e:
        raise _couldnt(file.source, e) from None
    finally:
        conn.close()


def _his_workspaces(brain: Brain, into: Path, home: Path) -> None:
    """Each is registered by its whole path: those brought are at `home`'s."""
    db = into / _databases(brain)[brain.schedules]
    if "workspaces" not in _tables(db):
        return
    conn = sqlite3.connect(db)
    try:
        with conn:
            for user, path in conn.execute("SELECT user_id, path FROM workspaces").fetchall():
                try:
                    inside = Path(os.path.realpath(path)).relative_to(os.path.realpath(brain.workspaces))
                except ValueError:
                    continue        # one of their own, somewhere else
                conn.execute("UPDATE workspaces SET path = ? WHERE user_id = ?", (str(home / "workspaces" / inside), user))
    finally:
        conn.close()


# ── The settings file ──────────────────────────────────────────────────────

def _line(name: str, value: str) -> str | None:
    """How the file says it, so that it is read back as it is; None for one
    no way of writing it does that for."""
    from dotenv import dotenv_values
    double = value.replace("\\", "\\\\").replace('"', '\\"')
    single = value.replace("\\", "\\\\").replace("'", "\\'")
    for said in (value, f"'{single}'", f'"{double}"'):
        line = f"{name}={said}"
        if dotenv_values(stream=io.StringIO(line + "\nAFTER=1\n")) == {name: value, "AFTER": "1"}:
            return line
    return None


def _from_there(brain: Brain, path: str) -> str:
    """A path as google_mcp.py reads it (%VAR%, $VAR and ~ in it), which was
    from his folder there if it wasn't whole."""
    whole = os.path.expanduser(os.path.expandvars(path))
    return path if os.path.isabs(whole) else str(brain.folder / whole)


def _tokens_there() -> str:
    """Where a brain whose settings name no token folder keeps Google's
    tokens, as fritz_utils.py has it, whatever his folder."""
    return os.path.join(os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config"),
                        "com.divora.fritz", "google")


def _thinks_with(brain: Brain) -> dict[str, str]:
    """What he thinks with where his settings don't say: as his own
    fritz_utils.py has it, where that is in his folder, and as an older one
    did where not. Written down, so that the app's pages can show it."""
    try:
        source = (brain.folder / "fritz_utils.py").read_text(encoding="utf-8")
    except (OSError, ValueError):
        source = ""
    return {**THINKS_WITH, **dict(_DEFAULT.findall(source))}


def _his_settings(brain: Brain, desk: str) -> str:
    _, documents = _documents(brain)
    databases = _databases(brain)
    its = {name: value for name, value in brain.settings.items() if name in BROUGHT}
    # Setup long wrote llava down for everybody, unasked, and one chosen can't
    # be told from that: he has it by himself where he needs it
    # (setup_steps.eyes_for), and Gemma 4 sees without.
    if its.get("VISION_MODEL") == setup_steps.EYES:
        del its["VISION_MODEL"]
    its |= {name: value for name, value in {**_thinks_with(brain), "ROOT_USER": desk}.items() if not its.get(name)}
    if folder := its.get("GOOGLE_MCP_CREDENTIALS_DIR"):
        its["GOOGLE_MCP_CREDENTIALS_DIR"] = _from_there(brain, folder)
    elif its.get("GOOGLE_OAUTH_CLIENT_ID"):
        # His sign-in comes with his client: named, as the desk tells a brain
        # whose settings name none of a token folder of its own. One a desk
        # ran there kept its own.
        desks = brain.folder / "google-tokens"
        its["GOOGLE_MCP_CREDENTIALS_DIR"] = str(desks) if desks.is_dir() else _tokens_there()
    # One by its name alone is looked for on this PC.
    if re.search(r"[\\/]", program := its.get("GOOGLE_MCP_COMMAND", "")):
        its["GOOGLE_MCP_COMMAND"] = _from_there(brain, program)
    for name, db in (("CHAT_DB_NAME", brain.chats), ("SCHEDULE_DB", brain.schedules)):
        if databases[db] != "fritz.db":
            its[name] = databases[db]
    if documents:
        its["DOC_FOLDER"] = documents
    lines = ["# Mister Fritz's settings, by the names in the README's table, brought over",
             "# from the folder he was run from before.",
             "# He reads them as he starts: Settings > Brain > Restart, after a change.",
             ""]
    lines += [line for name in sorted(its) if (line := _line(name, its[name]))]
    return "\r\n".join(lines) + "\r\n"


# ── As a program ───────────────────────────────────────────────────────────

STEPS: dict[str, Callable[[dict, Say], dict]] = {"look": lambda asked, say: look(asked), "bring": bring}


if __name__ == "__main__":
    sys.exit(setup_steps.main(sys.argv[1:], STEPS))
