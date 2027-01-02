import base64
import functools
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import sys
import unicodedata
import urllib.parse
import urllib.request
from enum import Enum

from dotenv import dotenv_values, load_dotenv

from setup_steps import eyes_for, is_gemma4, to_call

_CODE_FOLDER = os.path.dirname(os.path.abspath(__file__))


def _go_home() -> str | None:
    """Move to FRITZ_HOME, when it is set, and return it.

    Everything Fritz keeps is named relative to the folder he is started in
    (fritz.db, chroma_store, input, output, audit.log, .chat_cookie_secret),
    and chromadb reads a .env there too. So with a home, the process moves
    into it before anything is read or made: wherever he is started from,
    and whatever his code is in, his things are in one place. An installed
    brain needs that, as its code is replaced by each version (plan 19).

    A home that isn't there is refused, never made: a mistyped one would
    otherwise start a new, empty Fritz without a word.
    """
    home = os.environ.get("FRITZ_HOME", "").strip()
    if not home:
        return None
    if not os.path.isabs(home):
        raise RuntimeError(f"FRITZ_HOME is {home!r}: give the folder's whole path.")
    try:
        os.chdir(home)
    except OSError as e:
        raise RuntimeError(
            f"FRITZ_HOME is {home!r}, which can't be opened as a folder ({e.strerror}). "
            "Make it, or unset FRITZ_HOME to keep his things in the folder he is started in.") from e
    return os.getcwd()


# Read from the environment alone, as it says where .env is.
FRITZ_HOME: str | None = _go_home()
# The folder his things are in, for what must find them from anywhere (the
# host commands in gw2_store.py and merge_identity.py).
BRAIN_FOLDER: str = FRITZ_HOME or _CODE_FOLDER

# Load .env file if present (silently ignored when absent). With a home, the
# one there and no other: left to look for itself, load_dotenv tries this
# file's folder and then every folder above it.
if FRITZ_HOME:
    load_dotenv(os.path.join(FRITZ_HOME, ".env"))
else:
    load_dotenv()


def _reach_this_pc_directly() -> None:
    """Keep a proxy from between him and what runs on this PC.

    Ollama is asked through httpx, which finds its proxy where Python does:
    in the environment or, on Windows, in the system's settings, and those
    settings' list of exceptions it never sees. On an office PC he would ask
    the proxy for 127.0.0.1 and be told there is nothing there. NO_PROXY is
    what httpx does heed, but with any of these names in the environment
    Python stops asking Windows, so the proxy found there is put beside it.
    """
    found = urllib.request.getproxies()
    proxies = {scheme: url for scheme, url in found.items() if scheme in ("http", "https", "all")}
    if not proxies:
        return
    for scheme, url in proxies.items():
        if not {f"{scheme}_proxy", f"{scheme.upper()}_PROXY"} & set(os.environ):
            os.environ[f"{scheme.upper()}_PROXY"] = url
    direct = [host.strip() for host in found.get("no", "").split(",") if host.strip()]
    if "*" in direct:
        return
    # The lower-case name wins where both are set.
    name = "no_proxy" if "no_proxy" in os.environ else "NO_PROXY"
    os.environ[name] = ",".join(dict.fromkeys([*direct, "localhost", "127.0.0.1", "::1",
                                                *filter(None, [os.environ.get("FRITZ_DOCKER_HOST", "").strip()])]))


_reach_this_pc_directly()

__version__ = "1.1.0"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load_config_json() -> dict:
    """Parse config.json once and cache the result.

    Legacy fallback path — modern config comes from env vars. The cache is
    safe because the bot doesn't reload config.json mid-run; values are
    consumed at import time only.
    """
    try:
        with open("config.json", "r") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, Exception):
        return {}


def _get_key_from_json_config_file(key_name: str) -> str | None:
    """Read a key from config.json (legacy fallback — prefer env vars)."""
    return _load_config_json().get(key_name)


# Keep the public name so existing callers (e.g. main_discord.py) don't break
# during the transition period.
def get_key_from_json_config_file(key_name: str) -> str | None:
    return _get_key_from_json_config_file(key_name)


def _env_or_json(env_key: str, json_key: str, default: str | None = None) -> str | None:
    """Return env var if set, else fall back to config.json, else default."""
    return os.environ.get(env_key) or _get_key_from_json_config_file(json_key) or default


def _find_binary(name: str, fallback: str) -> str:
    """Return the system binary path if found, otherwise the bundled fallback."""
    system = shutil.which(name)
    return system if system else fallback


# ---------------------------------------------------------------------------
# Paths & storage
# ---------------------------------------------------------------------------

# One left blank is one left out, here and among the models below: `DB_NAME=`
# is easily left in a .env, and SQLite takes "" for a database that is thrown
# away as it is closed, with every conversation in it.
DOC_FOLDER = os.environ.get("DOC_FOLDER", "").strip() or "./input"
# Whether everybody who can talk to him may have those documents searched, or
# ROOT_USER alone (may_search_documents): put there by them, read out to
# whoever asked in a server.
DOCUMENTS_SHARED: bool = os.environ.get("DOCUMENTS_SHARED", "false").lower() in ("1", "true", "yes")
CHROMA_DB_PATH = os.environ.get("CHROMA_DB_PATH", "").strip() or "./chroma_store"
# Parent directory for per-user sandboxed workspaces created via /workspace enable.
# Each enabled user gets their own subdirectory WORKSPACES_ROOT/<user_id>/.
WORKSPACES_ROOT = os.environ.get("WORKSPACES_ROOT", "").strip() or "./workspaces"
CHROMA_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "").strip() or "word_docs_rag"
DB_NAME      = os.environ.get("DB_NAME", "").strip() or "fritz.db"
CHAT_DB_NAME = os.environ.get("CHAT_DB_NAME", "").strip() or DB_NAME
SCHEDULE_DB  = os.environ.get("SCHEDULE_DB", "").strip() or DB_NAME
INDEXED_FILES_PATH = os.path.join(CHROMA_DB_PATH, "indexed_files.txt")

# ---------------------------------------------------------------------------
# Ollama / model config
# ---------------------------------------------------------------------------

# Somebody who has Ollama serve their network has OLLAMA_HOST=0.0.0.0 in
# Windows' own environment, which goes before .env. docker-compose.yml says
# what the PC is called from inside his container.
OLLAMA_HOST = to_call(os.environ.get("OLLAMA_HOST", "").strip() or "http://127.0.0.1:11434",
                      os.environ.get("FRITZ_DOCKER_HOST", "").strip())
# The ollama package reads it by itself, for every client that isn't told.
os.environ["OLLAMA_HOST"] = OLLAMA_HOST
# Gemma 4 12B at his context (modelfiles/gemma4-12b-modelfile.txt), for his
# thinking and for what is quick, with its thinking off (think_for): it
# chose the right tool more often than gpt-oss did, and answered in 1.4 s a
# turn rather than 2.3 (plan 18, M9's deeper comparison). gpt-oss is the
# other choice: both set to gpt-oss, as setup does when it is chosen.
# The default is in the call too: the app that brings him over from here reads
# it out of this file (bring_over._DEFAULT), and an older app does.
THINKING_OLLAMA_MODEL = os.environ.get("THINKING_OLLAMA_MODEL", "gemma4-fritz").strip() or "gemma4-fritz"
FAST_OLLAMA_MODEL = os.environ.get("FAST_OLLAMA_MODEL", "gemma4-fritz").strip() or "gemma4-fritz"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "mxbai-embed-large").strip() or "mxbai-embed-large"
# Unset or blank, what he thinks with if that is a Gemma 4, else llava.
VISION_MODEL = os.environ.get("VISION_MODEL", "").strip() or eyes_for(THINKING_OLLAMA_MODEL)
# The longest Ollama may be silent, in seconds, while he waits on a request.
# Prevents a hung model from wedging the bot. An answer that comes as it is
# written starts it anew at each piece; ANSWER_MAX_TOKENS ends one of those.
OLLAMA_TIMEOUT: float = float(os.environ.get("OLLAMA_TIMEOUT", "120").strip() or "120")

def parse_keep_alive(raw: str | None) -> str | int:
    """OLLAMA_KEEP_ALIVE as Ollama takes it.

    A duration with a unit ("30s", "5m", "1h", "-1m") is passed on as written.
    A bare whole number is a number of seconds and is passed on as a NUMBER:
    Ollama parses a string with Go's time.ParseDuration, which accepts a bare
    "0" but refuses any other number without a unit ("time: missing unit in
    duration"), so the "-1" (pin forever) this file and the README recommended
    made every request fail with HTTP 400. As numbers, Ollama takes them all:
    any negative pins, 0 unloads, N keeps the model N seconds. Unset or blank
    is Ollama's own default, "5m".
    """
    text = (raw or "").strip()
    if not text:
        return "5m"
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    return text


# The most one answer of a chat model may hold, in tokens (Ollama's
# num_predict), its thinking and any tool call it writes included. Nothing
# else ends a model that can't stop, short of a full context, minutes away.
# Four of some 2,600 answers in the owner's logs did so, inside a tool call,
# 13,150 to 15,961 tokens on a card at its usual speed, until OLLAMA_TIMEOUT.
# The longest true one was of some 1,300, a page of code; with its thinking on,
# which it no longer is, Gemma 4 wrote up to 8,235. 0 is no limit.
ANSWER_MAX_TOKENS: int = int(os.environ.get("ANSWER_MAX_TOKENS", "4096").strip() or "4096")

# How long Ollama keeps a model resident in memory after the last request.
# Conservative default matches Ollama's own ("5m"). Set to -1 to pin models
# forever — fastest, but VRAM stays consumed — or 0 to unload after each
# request. Accepts a duration Ollama parses ("30s", "5m", "1h", "-1m") or a
# whole number of seconds ("-1", "0", "300"); see parse_keep_alive.
OLLAMA_KEEP_ALIVE: str | int = parse_keep_alive(os.environ.get("OLLAMA_KEEP_ALIVE"))

_THINK_OFF = ("false", "off", "no", "0")


def parse_think(raw: str | None) -> bool | None:
    """OLLAMA_THINK as Ollama's `think` takes it. Unset or blank is None:
    each model is sent what think_for gives it. "false", "off", "no" or
    "0", in any case, is False: a model that can answers without
    thinking first. Nothing turns thinking
    on, nor sets a level: langchain-ollama would keep the model's thoughts
    with each reply then, in the conversation saved, and send them back on
    every turn. Anything else is a ValueError at start, as a mistyped
    number is."""
    text = (raw or "").strip()
    if not text:
        return None
    if text.casefold() in _THINK_OFF:
        return False
    raise ValueError(f"OLLAMA_THINK={text!r}: set it to false, to turn the models' thinking off, or leave it blank")


# Whether the thinking, fast and vision models think before they answer
# (Ollama's `think`), on every call they make.
# false turns it off for all; blank leaves it to think_for. Set it only
# with models that can stop: gpt-oss takes a level instead.
OLLAMA_THINK: bool | None = parse_think(os.environ.get("OLLAMA_THINK"))


def think_for(model: str) -> bool | None:
    """The `think` the chat model `model` is sent: OLLAMA_THINK where it is
    set. Where it isn't, off for a Gemma 4, named gemma4... as his own
    gemma4-fritz is: with its thinking off, Gemma 4 12B took 2.4 s a turn
    rather than 7.8 s, with the right tool and his mood tag every time
    (plan 18, M9's second round). None for any other, which thinks or not
    as it does by default: gpt-oss thinks."""
    if OLLAMA_THINK is not None:
        return OLLAMA_THINK
    return False if is_gemma4(model) else None

# ---------------------------------------------------------------------------
# Tunables (formerly magic numbers in module bodies)
# ---------------------------------------------------------------------------

# Number of conversation messages before the agent triggers a summarisation pass.
#
# Raised from 15 now that summarisation runs off the critical path
# (SUMMARIZE_ASYNC): 15 was aggressive because each pass blocked the reply
# behind three LLM calls, so the cost of summarising often had to be paid
# sooner than the conversation warranted. In the background the trade flips —
# a higher threshold buys longer in-thread memory. The newest dozen messages
# stay (mister_fritz.KEPT_AT_A_TRIM; half of this, where that is fewer), and
# the summary is of the others.
SUMMARIZE_THRESHOLD: int = int(os.environ.get("SUMMARIZE_THRESHOLD", "30").strip() or "30")

# Token budget for the slice of conversation history handed to the executor's
# ReAct sub-agent each turn. The sub-agent is compiled WITHOUT a checkpointer,
# so this window is the only short-term memory the model gets; Chroma memory
# injection covers long-range recall. Sized against MODEL_CONTEXT: his
# character and tools are up to ~11,000 of it (the owner's, with Google and
# Guild Wars 2), what goes with the turn ~1000, this 4096, and the answer
# ANSWER_MAX_TOKENS. That leaves ~12,000 for what his tools say in a turn:
# five pages of prose, or not two of figures. What is past it is left out,
# the oldest first (mister_fritz._TheQuestionStays).
# Counted at four characters to a token, which figures and Chinese are not.
# Set to 0 to disable the window entirely and restore pre-window behaviour.
HISTORY_TOKEN_BUDGET: int = int(os.environ.get("HISTORY_TOKEN_BUDGET", "4096").strip() or "4096")

# The context of his thinking model, in tokens: the num_ctx that modelfiles/
# and scripts/setup.py give it (setup_steps.CONTEXT). Ollama drops what
# doesn't fit from the front and says nothing, the person's question before
# what his tools said after it, so a turn's requests are kept within this.
# 0 leaves that to Ollama.
MODEL_CONTEXT: int = int(os.environ.get("MODEL_CONTEXT", "32768").strip() or "32768")

# Hard cap (characters) on the memories that go with a person's message
# unasked (mister_fritz._memories). All that goes with it is read anew each
# turn, and so is everything before it once it is more than about 1,000
# tokens: a local model can only go back so far (plans/26-efficiency.md, E2).
# So 1500, a third of that room. He can always look for more himself.
MEMORY_INJECT_MAX_CHARS: int = int(os.environ.get("MEMORY_INJECT_MAX_CHARS", "1500").strip() or "1500")

# Hard cap (characters) on what scrape_web returns to the agent. Same reasoning
# as the memory blob above: one long article, returned whole, lands in the
# executor's input and can push the conversation window out of num_ctx. The
# deleted browser_tools.py had this cap; the live scraper never did.
SCRAPE_MAX_CHARS: int = int(os.environ.get("SCRAPE_MAX_CHARS", "8000").strip() or "8000")

# Characters buffered before the streaming pipeline fires streaming_callback.
# 1 emits every token; raising it coalesces deltas (fewer SSE frames / Discord
# hops) at the cost of choppier streaming.
STREAM_MIN_CHARS: int = max(1, int(os.environ.get("STREAM_MIN_CHARS", "1").strip() or "1"))

# Minimum seconds between Discord message edits and between worker-thread →
# event-loop streaming hops. Keeps a ~40 token/s model from queueing 40
# coroutines/s onto the gateway loop.
DISCORD_STREAM_MIN_INTERVAL: float = float(os.environ.get("DISCORD_STREAM_MIN_INTERVAL", "1.5").strip() or "1.5")

# When true, conversation summarisation runs on a background thread instead of
# blocking the reply that crossed SUMMARIZE_THRESHOLD. Set false to restore
# the old synchronous ordering (rollback / deterministic debugging).
SUMMARIZE_ASYNC: bool = os.environ.get("SUMMARIZE_ASYNC", "true").lower() in ("1", "true", "yes")

# Max number of lines returned by the file_tools.read_file tool.
MAX_READ_LINES: int = int(os.environ.get("MAX_READ_LINES", "500").strip() or "500")

# Max file size (bytes) the file_tools will read or search through. 1 MiB default.
MAX_FILE_SIZE_BYTES: int = int(os.environ.get("MAX_FILE_SIZE_BYTES", str(1_048_576)).strip() or str(1_048_576))

# Truncation length for execute_command stdout/stderr returned to the LLM.
EXEC_OUTPUT_TRUNCATE: int = int(os.environ.get("EXEC_OUTPUT_TRUNCATE", "10000").strip() or "10000")

# Minimum delay (minutes) for one-shot scheduled tasks. Prevents accidental
# "schedule in 0 minutes" foot-guns.
SCHEDULE_MIN_DELAY_MIN: int = int(os.environ.get("SCHEDULE_MIN_DELAY_MIN", "1").strip() or "1")

# Max recurring schedules any single user may have at once. Abuse cap.
MAX_SCHEDULES_PER_USER: int = int(os.environ.get("MAX_SCHEDULES_PER_USER", "10").strip() or "10")

# Memory-extraction skip thresholds. Conversation turns shorter than these
# (e.g. "hi", "lol") trigger a wasted LLM call + N embedding writes for
# zero useful signal. Lower these if you're losing valid short facts.
MEMORY_EXTRACT_MIN_USER_CHARS: int = int(os.environ.get("MEMORY_EXTRACT_MIN_USER_CHARS", "20").strip() or "20")
MEMORY_EXTRACT_MIN_REPLY_CHARS: int = int(os.environ.get("MEMORY_EXTRACT_MIN_REPLY_CHARS", "40").strip() or "40")

# Concurrency knobs that must never be < 1. asyncio.Semaphore(0) is perfectly
# legal and simply never releases, so IMAGE_GEN_MAX_CONCURRENCY=0 did not fail
# — it made /gen hang on `async with` until Discord expired the interaction 15
# minutes later, every time, with nothing in the log to explain it.
#
# Clamped at import so the bot cannot deadlock, and remembered so
# validate_config() can say so out loud once logging is actually configured
# (a warning emitted at import time may have nowhere to go yet).
_CLAMPED_KNOBS: list[tuple[str, str]] = []


def _at_least_one(name: str, default: str) -> int:
    """Read an int env var, clamping to a minimum of 1 and recording if we did.

    The raw string is what gets recorded, so the warning can quote back exactly
    what was set — including a non-numeric value, which is a different mistake
    from setting 0 and deserves to read that way.
    """
    raw = os.environ.get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        _CLAMPED_KNOBS.append((name, repr(raw)))
        return 1
    if value < 1:
        _CLAMPED_KNOBS.append((name, str(value)))
        return 1
    return value


# How many super-steps one ReAct turn may take. A tool call costs two — the
# model that asks for it, then the tools node — so this allows roughly
# (N - 1) / 2 tool calls in a turn: 19 at the default of 40.
#
# Set EXPLICITLY because LangGraph's own default moved underneath us: 25 up to
# langgraph 1.0.5, 10000 from 1.0.6, 10007 since 1.2.0. At 10007 there is no
# bound worth the name — a model that has started looping ("search_web,
# search_web, search_web...") runs until someone notices, and every lap is a
# local-model round trip holding one of the eight worker-pool threads with the
# Discord placeholder still ticking.
#
# 40 rather than the old 25: 25 is what the bot ran on until langgraph 1.0.6
# raised it, but it allows only 12 tool calls, and a workspace turn that reads,
# edits and re-reads a few files can legitimately want more. A turn that does
# hit this ends in words, not a traceback — see mister_fritz._until_the_bound.
AGENT_RECURSION_LIMIT: int = _at_least_one("AGENT_RECURSION_LIMIT", "40")

# Worker count for the shared bounded thread pool (bot_adapters.run_blocking)
# that keeps ask_stuff / STT / TTS work off the Discord event loop.
BLOCKING_POOL_SIZE: int = _at_least_one("BLOCKING_POOL_SIZE", "8")

# Largest file (megabytes) the watched folder will hand to a document parser.
#
# The parsers are the one place this app reads a file format it did not write,
# and pypdf's advisory history is almost entirely malformed-input denial of
# service: infinite loops on unterminated inline images, unbounded allocation on
# crafted cross-reference tables. The pinned version fixes every known one;
# this bounds the next one.
#
# Be clear about what it does and does not do. It bounds the input, so it
# covers the allocation class — a 2GB "PDF" cannot be read into memory and
# OCR'd page by page. It does NOT stop a small crafted file from sending a
# parser into a loop; the thing that would is a timeout on the ingestion pool,
# which does not have one.
#
# Generous on purpose: a scanned document really can run to tens of megabytes,
# and a cap that rejects somebody's actual paperwork would be removed rather
# than tuned. An over-sized file is skipped and logged, NOT recorded in the
# manifest, so shrinking it is enough to have it picked up.
DOC_MAX_FILE_MB: int = _at_least_one("DOC_MAX_FILE_MB", "100")

# Concurrent SDXL renders permitted by the /gen semaphore. The pipeline is
# GPU-bound — leave at 1 unless you have VRAM to burn.
IMAGE_GEN_MAX_CONCURRENCY: int = _at_least_one("IMAGE_GEN_MAX_CONCURRENCY", "1")

# Lines spoken at once for Discord (/voice).
TTS_MAX_CONCURRENCY: int = _at_least_one("TTS_MAX_CONCURRENCY", "1")

# ── Direct-message relay ────────────────────────────────────────────────────
# /tell carries an attributed message from one guild member to another by DM;
# the recipient's reply routes back. See plans/12-direct-message-relay.md.
#
# Counts go through _at_least_one, never a bare int(). "Off" is RELAY_ENABLED
# =false, never a 0 count — see the note above IMAGE_GEN_MAX_CONCURRENCY for
# what a legal-but-unusable 0 cost last time.
#
# Shipped FALSE while Phase 1 was being built: every PR lands straight on
# master, and /tell alone - before /relay block existed - let anyone in a shared
# server DM anyone else with no way for the recipient to refuse. Phase 1 has
# landed, and the default is now TRUE (aecfe90). RELAY_ENABLED=false turns the
# whole feature off for a server that does not want it.
RELAY_ENABLED: bool = os.environ.get("RELAY_ENABLED", "true").lower() in ("1", "true", "yes")
# The relay tool (plan 12, phase 2): "tell Alice I'll be late", with the
# model choosing the wording, carried as /tell is, and only to a name the
# person wrote in that message (agent_tools.make_relay_tool). Off unless set:
# it lets a model DM somebody, so turning it on is the operator's decision.
# Needs RELAY_ENABLED as well; validate_config warns when it is set without.
RELAY_AGENT_TOOL_ENABLED: bool = os.environ.get("RELAY_AGENT_TOOL_ENABLED", "false").lower() in ("1", "true", "yes")
RELAY_MAX_BODY_CHARS: int = _at_least_one("RELAY_MAX_BODY_CHARS", "1000")
RELAY_MAX_PER_SENDER_PER_HOUR: int = _at_least_one("RELAY_MAX_PER_SENDER_PER_HOUR", "10")
# The only limit that constrains a brigade — many senders, one recipient.
RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR: int = _at_least_one("RELAY_MAX_INBOUND_PER_RECIPIENT_PER_HOUR", "10")
# How long a delivered message stays answerable (DECISIONS #24).
RELAY_REPLY_WINDOW_MIN: int = _at_least_one("RELAY_REPLY_WINDOW_MIN", "1440")
RELAY_RETENTION_DAYS: int = _at_least_one("RELAY_RETENTION_DAYS", "30")

# Admin panel: shared password gate + local-only port. If ADMIN_PANEL_PASSWORD
# is unset the panel won't start at all.
ADMIN_PANEL_PASSWORD: str | None = os.environ.get("ADMIN_PANEL_PASSWORD") or None
ADMIN_PANEL_PORT: int = int(os.environ.get("ADMIN_PANEL_PORT", "8001").strip() or "8001")

# Shared secret required to obtain a /chat identity cookie.
#
# Deliberately does NOT fall back to ADMIN_PANEL_PASSWORD: handing someone chat
# access must never hand them the admin panel. If this is unset the chat
# surface refuses every login rather than minting free identities — that
# failure is intentional and loud, and start_admin_panel logs why.
CHAT_PASSWORD: str | None = os.environ.get("CHAT_PASSWORD") or None

# Optional allowlist of usernames that may be claimed at /chat/login. Empty
# (default) = any sanitised name, once the password checks out. The password is
# the perimeter; the username is only namespacing, so without this allowlist
# anyone holding the password can claim anyone else's name and read their
# conversation.
CHAT_ALLOWED_USERS: frozenset[str] = frozenset(
    u.strip() for u in os.environ.get("CHAT_ALLOWED_USERS", "").split(",") if u.strip()
)

# Mark the chat cookie Secure. Off by default: the panel is normally reached
# over plain http through an SSH tunnel, where Secure would silently break login.
CHAT_COOKIE_SECURE: bool = os.environ.get("CHAT_COOKIE_SECURE", "").lower() in ("1", "true", "yes")

# CHAT_SHARE_DISCORD_THREAD and CHAT_THREAD_PREFIX are RETIRED. The `web-`
# namespace now lives inside the identity itself (canonical_user_id), so the
# prefix has nothing left to do, and IDENTITY_LINKS replaces the sharing flag —
# it links the whole identity rather than only the thread, so memories,
# schedules and workspace follow the conversation instead of being left behind.
# See the [Unreleased] CHANGELOG entry for the upgrade note.

# ── Desktop companion and Google (plan 14) ─────────────────────────────────
# P4 of plans/14-desktop-companion-build.md declared these in one batch, ahead
# of the code that reads them, so each PR after it is reviewed for behaviour
# rather than plumbing. COMPANION_ENABLED, COMPANION_TOKEN and
# COMPANION_MAX_CLIENTS are live since PR 1, COMPANION_TTS since PR 9, and
# COMPANION_BIND since plan 17's PR 20: companion_api, admin_panel and
# companion_bind read them at call time. COMPANION_TTS's "xtts" is not built,
# and validate_config says so when it is chosen: believing a capability is
# live is the failure mode. The checks that are about safety rather than
# capability run whatever is built: see validate_config.
COMPANION_ENABLED: bool = os.environ.get("COMPANION_ENABLED", "false").lower() in ("1", "true", "yes")
# The ONLY gate on /companion. The admin panel's Basic auth, CSP and
# same-origin checks are HTTP middleware, and a WebSocket passes straight
# through them. Its own secret, deliberately separate from CHAT_PASSWORD and
# ADMIN_PANEL_PASSWORD (plan 14, decision 32), for the reason CHAT_PASSWORD is
# separate from the admin password: handing the desk a token must not hand
# over the chat or the panel.
COMPANION_TOKEN: str | None = os.environ.get("COMPANION_TOKEN") or None
# A second address /companion listens on, alone, for another PC (plan 17,
# PR 20): one IP address of this PC, its Tailscale address say. The panel and
# the chat stay on 127.0.0.1, and /companion stays there too; at 127.0.0.1
# nothing more listens. Never a wildcard or a host name: validate_config
# refuses both.
COMPANION_BIND: str = os.environ.get("COMPANION_BIND", "127.0.0.1").strip()
COMPANION_MAX_CLIENTS: int = _at_least_one("COMPANION_MAX_CLIENTS", "2")
# Who speaks the desk's replies to what it said aloud: "local" (the desktop
# app voices the sentences companion_api sends it), "xtts" (the brain
# itself: not built yet) or "off" (nothing spoken).
COMPANION_TTS: str = os.environ.get("COMPANION_TTS", "local").strip().lower()
# Read-only Gmail, Drive and Calendar for ROOT_USER alone (plan 14, PR 15:
# google_mcp.py), through workspace-mcp, an MCP server the brain starts as it
# starts. Read at call time by google_mcp, so tests can set them.
GOOGLE_MCP_ENABLED: bool = os.environ.get("GOOGLE_MCP_ENABLED", "false").lower() in ("1", "true", "yes")
# The program that runs workspace-mcp: uvx (which fetches the pinned version
# itself), or the path of a workspace-mcp installed with pip. Left at its
# default, FRITZ_GOOGLE's folder stands in for it where there is one.
GOOGLE_MCP_DEFAULT = "uvx"
GOOGLE_MCP_COMMAND: str = os.environ.get("GOOGLE_MCP_COMMAND", "").strip() or GOOGLE_MCP_DEFAULT
# The owner's Google address. workspace-mcp asks for it on every call;
# google_mcp gives it, so the model is never told it.
GOOGLE_USER_EMAIL: str | None = os.environ.get("GOOGLE_USER_EMAIL", "").strip() or None
# Whether a web chat linked to the owner is offered those tools: its name is
# typed, not proven (as GW2_WEB_ENABLED).
GOOGLE_WEB_ENABLED: bool = os.environ.get("GOOGLE_WEB_ENABLED", "false").lower() in ("1", "true", "yes")
# Whether he may put suggestions on the owner's Google Docs when they ask
# (plan 30): with a Google account of his own (google_docs_key) that they share
# a doc with.
GOOGLE_DOCS_SUGGEST: bool = os.environ.get("GOOGLE_DOCS_SUGGEST", "false").lower() in ("1", "true", "yes")
# The OAuth client the owner makes for workspace-mcp in Google Cloud (PR 16),
# handed to the server, and to Google by google_docs_key.
GOOGLE_OAUTH_CLIENT_ID: str | None = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip() or None
GOOGLE_OAUTH_CLIENT_SECRET: str | None = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip() or None
# Where workspace-mcp keeps the tokens it is given at sign-in, and its log:
# beside the desktop app's own settings (%APPDATA%\com.divora.fritz\google)
# unless set. Never inside the repository. The brain the desktop app runs is
# told of a folder of its own (FRITZ_GOOGLE_TOKENS, google.rs), which his
# settings win over: else the two would share one sign-in, each its own
# client's.
FRITZ_GOOGLE_TOKENS: str = os.environ.get("FRITZ_GOOGLE_TOKENS", "").strip()
GOOGLE_MCP_CREDENTIALS_DIR: str = (
    os.environ.get("GOOGLE_MCP_CREDENTIALS_DIR", "").strip()
    or FRITZ_GOOGLE_TOKENS
    or os.path.join(os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config"),
                    "com.divora.fritz", "google"))
# workspace-mcp's packages, when the desktop app has fetched them for the
# brain it runs (plan 25) and says where: a folder whose `lib` holds them.
# google_mcp runs workspace-mcp from there with this brain's own Python,
# unless GOOGLE_MCP_COMMAND names a program of the owner's own.
FRITZ_GOOGLE: str = os.environ.get("FRITZ_GOOGLE", "").strip()

# ── Guild Wars 2 (plan 15) ─────────────────────────────────────────────────
# Declared in one batch by G2, ahead of the code that reads them, like plan
# 14's; all four are live:
#   GW2_ENABLED, GW2_KEY_SECRET      G4, registration
#   GW2_IN_PUBLIC, GW2_WEB_ENABLED   G5, the gate (gw2_tools.gate)
# Guild Wars 2 for those who give Fritz their own API key, and no one else:
# /gw2 on Discord and the host command register one (G4). Off, the store keeps
# no key and /gw2 is not there.
GW2_ENABLED: bool = os.environ.get("GW2_ENABLED", "false").lower() in ("1", "true", "yes")
# The secret that seals those keys at rest (secret_box), for containers. Unset,
# Windows keeps a random one of its own, DPAPI-protected, in %LOCALAPPDATA%.
# Never in a .env: that sits beside fritz.db, which it protects, often in a
# synced folder. Empty counts as unset.
GW2_KEY_SECRET: str | None = os.environ.get("GW2_KEY_SECRET", "").strip() or None
# Whether GW2 tools may answer where others can read it (a guild channel,
# /voice, a Telegram group, a scheduled post to a channel), and GW2 answers be
# shown to the model there.
GW2_IN_PUBLIC: bool = os.environ.get("GW2_IN_PUBLIC", "false").lower() in ("1", "true", "yes")
# Whether the web chat may use a linked key: its name is typed, not proven.
GW2_WEB_ENABLED: bool = os.environ.get("GW2_WEB_ENABLED", "false").lower() in ("1", "true", "yes")

# ── Plex (plan 29) ─────────────────────────────────────────────────────────
# Fritz and the Plex server on this PC (plex_client.py). With this on he finds
# films there, for his owner and those they name (plex_guests.py), and says in
# the log how it stands as he starts. Off, he asks nothing of it.
PLEX_ENABLED: bool = os.environ.get("PLEX_ENABLED", "false").lower() in ("1", "true", "yes")
# Where the server answers. The key to it goes there with every call.
PLEX_URL: str = os.environ.get("PLEX_URL", "").strip().rstrip("/") or "http://127.0.0.1:32400"


def _plex_url_problem(url: str) -> str | None:
    """What is wrong with PLEX_URL, if anything: never quoting it."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        whole = f"{parts.scheme}://{parts.netloc}" == url and "@" not in parts.netloc and (parts.port or 1) > 0
    except ValueError:
        host, whole = None, False
    if not host or not whole or parts.scheme not in ("http", "https"):
        return "is no address of a server: one looks like http://127.0.0.1:32400"
    if parts.scheme == "http" and host != "localhost" and host != os.environ.get("FRITZ_DOCKER_HOST", "").strip():
        try:
            here = ipaddress.ip_address(host).is_loopback
        except ValueError:
            here = False
        if not here:
            return ("is on another PC, over http: the key to your Plex server crosses the network as it is, "
                    "for anyone on it to read. Use the https address Plex gives it, which ends in plex.direct")
    return None


def plex_is_here() -> bool:
    """Whether that server is on the PC he runs on himself, so that a folder of
    his is one of its. From a container, whose own PC that is, it never is."""
    try:
        host = urllib.parse.urlsplit(PLEX_URL).hostname or ""
        return not os.environ.get("FRITZ_DOCKER_HOST") and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


# Under this, GW2_KEY_SECRET is warned about: a password-length secret is
# guessable from a copy of the database.
_GW2_KEY_SECRET_MIN_CHARS = 32
# Where load_dotenv finds .env: his home, or beside this module.
_DOTENV_DIR = BRAIN_FOLDER


def _dotenvs_setting(name: str) -> list[str]:
    """The .env beside this module, and setup.py's .env.bak* copies of it,
    that give `name` a value: by file name, never with the value."""
    try:
        files = sorted(f for f in os.listdir(_DOTENV_DIR) if f == ".env" or f.startswith(".env.bak"))
    except OSError:
        return []
    found = []
    for file in files:
        try:
            value = dotenv_values(os.path.join(_DOTENV_DIR, file)).get(name)
        except Exception:
            continue
        if value and value.strip():
            found.append(file)
    return found


_COMPANION_TTS_MODES = frozenset({"local", "xtts", "off"})
# Comfortably out of reach of guessing; secrets.token_urlsafe(32) gives 43.
_COMPANION_TOKEN_MIN_CHARS = 32
# Tailscale's address ranges: a COMPANION_BIND outside them is warned about.
# (100.64.0.0/10 is carrier-grade NAT's too, so this can't prove Tailscale.)
_TAILSCALE_NETS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def _host_zone() -> str:
    """The host's time zone as an IANA name (tzlocal reads Windows' from the
    registry), or UTC when it can't be told. A Linux /etc/localtime linked
    into zoneinfo's posix/ or right/ trees names the zone with that prefix,
    which isn't its name."""
    try:
        from tzlocal import get_localzone_name
        name = get_localzone_name() or "UTC"
    except Exception:
        return "UTC"
    for tree in ("posix/", "right/"):
        if name.startswith(tree):
            name = name[len(tree):]
    return name


# The zone Fritz keeps time in (plan 14 PR 14, plan 13 Q1): the desk's clock
# widget, and the zone a schedule is made in (scheduler keeps it in the row).
# An IANA name, the host's by default. validate_config refuses one it can't
# load.
SCHEDULE_TIMEZONE: str = (os.environ.get("SCHEDULE_TIMEZONE") or "").strip() or _host_zone()
# Where the desk's weather widget is for (PR 14): sent to Open-Meteo, which
# needs no key, every 15 minutes while a desk asks for weather (every 2 while
# its fetch fails), with nothing but the units and what to report. Murfreesboro, Tennessee by default, the owner's call;
# both set empty, there is no weather. Degrees, read by weather_place().
WEATHER_LATITUDE: str = os.environ.get("WEATHER_LATITUDE", "35.85").strip()
WEATHER_LONGITUDE: str = os.environ.get("WEATHER_LONGITUDE", "-86.39").strip()
# What it is called, after where it is (`48.85,2.35 Paris, Île-de-France,
# France`), for the desk's weather card (plan 22, R5): the desktop app
# writes it as the owner chooses a town (setup.rs). The name holds only
# while its numbers are those above, as written there: moved by hand, the
# place isn't called that any more.
WEATHER_PLACE: str = os.environ.get("WEATHER_PLACE", "").strip()
# The default place's name, while its numbers are the default's.
_WEATHER_DEFAULT = (("35.85", "-86.39"), "Murfreesboro, Tennessee")
# The longest name sent, as the desktop app keeps it.
WEATHER_NAME_MAX_CHARS = 200
# fahrenheit (with wind in mph) or celsius (km/h).
WEATHER_UNIT: str = os.environ.get("WEATHER_UNIT", "fahrenheit").strip().lower()
_WEATHER_UNITS = frozenset({"fahrenheit", "celsius"})


def weather_place() -> tuple[float, float] | None:
    """WEATHER_LATITUDE and WEATHER_LONGITUDE as degrees, or None when both
    are empty (no weather). ValueError for one without the other, a number
    that isn't one, or one off the globe."""
    lat, lon = WEATHER_LATITUDE, WEATHER_LONGITUDE
    if not lat and not lon:
        return None
    if not lat or not lon:
        raise ValueError("WEATHER_LATITUDE and WEATHER_LONGITUDE are set together, or both left empty.")
    try:
        place = (float(lat), float(lon))
    except ValueError:
        raise ValueError(f"WEATHER_LATITUDE={lat!r} and WEATHER_LONGITUDE={lon!r} must be numbers (degrees).") from None
    if not (-90 <= place[0] <= 90 and -180 <= place[1] <= 180):
        raise ValueError(f"WEATHER_LATITUDE={lat} or WEATHER_LONGITUDE={lon} is off the globe.")
    return place


def weather_place_name() -> str | None:
    """What the weather's place is called: WEATHER_PLACE's name while its
    numbers are WEATHER_LATITUDE's and WEATHER_LONGITUDE's, as the desktop
    app reads it, or the default place's while those are the default's;
    otherwise None. Cut to WEATHER_NAME_MAX_CHARS, control characters
    (Unicode's Cc, Rust's char::is_control) taken out."""
    if not WEATHER_LATITUDE or not WEATHER_LONGITUDE:
        return None     # no weather
    at = f"{WEATHER_LATITUDE},{WEATHER_LONGITUDE} "
    name = WEATHER_PLACE[len(at):] if WEATHER_PLACE.startswith(at) else ""
    name = "".join(c for c in name if unicodedata.category(c) != "Cc").strip()[:WEATHER_NAME_MAX_CHARS].strip()
    if not name and (WEATHER_LATITUDE, WEATHER_LONGITUDE) == _WEATHER_DEFAULT[0]:
        name = _WEATHER_DEFAULT[1]
    return name or None


def plain_ip_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """`host` as one plain IP address, or None: a host name, a bracketed or
    ported form, an IPv6 zone (fe80::1%12: Python's bind drops it, so the
    bind fails every time), or the ::ffff: form of an IPv4 address (write
    the IPv4 form; ::ffff:0.0.0.0 isn't even unspecified to ipaddress)."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if getattr(ip, "scope_id", None) or getattr(ip, "ipv4_mapped", None):
        return None
    return ip


def _is_wildcard_bind(host: str) -> bool:
    """True if binding `host` would listen on every interface.

    Decided by the address, not the spelling. uvicorn hands the host to
    asyncio's create_server, which resolves it with getaddrinfo, and many
    spellings resolve to the unspecified address: "::0", "0:0:0:0:0:0:0:0" and
    "::0.0.0.0" all become "::", and glibc (the Docker image) reads "0", "0x0"
    and "000.000.000.000" as 0.0.0.0. An empty value counts too.
    """
    h = host.strip().strip("[]")       # ipaddress understands an IPv6 zone itself
    if not h:
        return True
    try:
        return ipaddress.ip_address(h).is_unspecified
    except ValueError:
        pass
    try:
        return socket.inet_aton(h) == b"\0\0\0\0"
    except OSError:
        return False                               # a hostname



# Secret used to HMAC-sign the chat identity cookie. If unset, we auto-generate
# one and persist it to .chat_cookie_secret on first boot so cookies survive
# restarts. The file is gitignored.
def _load_or_make_chat_cookie_secret() -> str:
    env_value = os.environ.get("CHAT_COOKIE_SECRET")
    if env_value:
        return env_value
    secret_path = ".chat_cookie_secret"
    try:
        with open(secret_path, "r", encoding="utf-8") as f:
            existing = f.read().strip()
            if existing:
                return existing
    except FileNotFoundError:
        pass
    import secrets as _secrets
    new_secret = _secrets.token_hex(32)
    try:
        with open(secret_path, "w", encoding="utf-8") as f:
            f.write(new_secret)
    except OSError:
        # Read-only filesystem — fall back to an in-process ephemeral secret.
        pass
    return new_secret


CHAT_COOKIE_SECRET: str = _load_or_make_chat_cookie_secret()

# Hard caps on chat-uploaded files (Phase web-chat-4). Images are 10 MB each
# by default — enough for high-res photos, low enough that someone can't
# accidentally fill the disk dragging a video in. Documents share the same
# default; admins can bump for large PDFs.
CHAT_IMAGE_UPLOAD_MAX_BYTES: int = int(
    os.environ.get("CHAT_IMAGE_UPLOAD_MAX_BYTES", str(10 * 1024 * 1024))
)
CHAT_DOC_UPLOAD_MAX_BYTES: int = int(
    os.environ.get("CHAT_DOC_UPLOAD_MAX_BYTES", str(10 * 1024 * 1024))
)
# Image formats accepted on chat upload, keyed by the format name Pillow
# reports after actually decoding the header. The value is the canonical
# (extension, mime) we store under and serve back — the Content-Type the
# *client* declares is advisory only, since anything can claim image/png over
# an HTML or SVG body. No SVG entry: Pillow won't decode one, which is exactly
# the property we want.
CHAT_ALLOWED_IMAGE_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "WEBP": ("webp", "image/webp"),
    "GIF": ("gif", "image/gif"),
}
# Derived so the two lists cannot drift apart. Still used as the cheap
# first-pass check on the declared Content-Type before anything is read.
CHAT_ALLOWED_IMAGE_TYPES: frozenset[str] = frozenset(
    mime for _ext, mime in CHAT_ALLOWED_IMAGE_FORMATS.values()
)

# Syntax-highlight fenced code blocks in web-chat replies (Pygments via the
# markdown codehilite extension). Escape hatch: set false if highlighting
# misbehaves — code still renders as plain <pre> blocks.
CHAT_CODE_HIGHLIGHT: bool = os.environ.get("CHAT_CODE_HIGHLIGHT", "true").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# File-tool sandbox
# ---------------------------------------------------------------------------

# Allowlist for the `execute_command` file tool. Only argv[0] values listed here
# are permitted. Override with EXEC_ALLOWED_COMMANDS as a comma-separated list.
#
# NOT ROOT_USER-gated since Phase 7b: any user who runs `/workspace enable`
# reaches this tool. Every entry here that can evaluate caller-supplied code —
# python/node (-c/-e), pip/npm (install scripts), make (user Makefile),
# git (-c, ! aliases), find (-exec) — is arbitrary code execution for that
# user. That capability is deliberately kept and contained by EXEC_REQUIRE_ADMIN
# below plus the environment scrub in file_tools._build_exec_env.
_DEFAULT_EXEC_ALLOWED = (
    "ls,dir,pwd,echo,cat,type,head,tail,wc,"
    "python,python3,pip,pytest,"
    "node,npm,npx,"
    "git,"
    "go,cargo,"
    "make,"
    "grep,find,where"
)
EXEC_ALLOWED_COMMANDS: frozenset[str] = frozenset(
    cmd.strip().lower()
    for cmd in os.environ.get("EXEC_ALLOWED_COMMANDS", _DEFAULT_EXEC_ALLOWED).split(",")
    if cmd.strip()
)

# execute_command only. The other five file tools stay open to any workspace
# holder (Phase 7b) — they are confined by _resolve_safe_path. Running programs
# is not confined by anything the bot controls, so it needs an identity check.
# Falsy values: 0/false/no/off. Left empty it is on, as when it isn't there: a
# line with its value rubbed out was once the way to give everybody the PC.
# validate_config says so while it is off.
EXEC_REQUIRE_ADMIN: bool = (
    os.environ.get("EXEC_REQUIRE_ADMIN", "").strip().lower() or "true"
) not in ("0", "false", "no", "off")

# Whether it still runs in a turn that has read the web, whose pages could have
# chosen the command. Off, he writes it out and the person asks for it in their
# next message.
EXEC_AFTER_THE_WEB: bool = os.environ.get(
    "EXEC_AFTER_THE_WEB", "false"
).strip().lower() not in ("0", "false", "no", "off", "")

# Environment variables handed to execute_command children. Everything else is
# dropped, so DISCORD_BOT_TOKEN / ADMIN_PANEL_PASSWORD / CHAT_COOKIE_SECRET /
# OLLAMA_HOST never reach a subprocess. Names are matched case-insensitively
# (os.environ upper-cases keys on Windows).
_DEFAULT_EXEC_ENV_PASSTHROUGH_NT = (
    "PATH,PATHEXT,SYSTEMROOT,WINDIR,COMSPEC,SYSTEMDRIVE,"
    "TEMP,TMP,USERPROFILE,HOMEDRIVE,HOMEPATH,APPDATA,LOCALAPPDATA,"
    "NUMBER_OF_PROCESSORS,PROCESSOR_ARCHITECTURE,OS"
)
_DEFAULT_EXEC_ENV_PASSTHROUGH_POSIX = "PATH,HOME,TMPDIR,LANG,LC_ALL,TZ,TERM,USER,LOGNAME"
EXEC_ENV_PASSTHROUGH: frozenset[str] = frozenset(
    name.strip().upper()
    for name in os.environ.get(
        "EXEC_ENV_PASSTHROUGH",
        _DEFAULT_EXEC_ENV_PASSTHROUGH_NT if os.name == "nt"
        else _DEFAULT_EXEC_ENV_PASSTHROUGH_POSIX,
    ).split(",")
    if name.strip()
)

# Hard ceiling on the execute_command timeout (seconds). Was a bare constant in
# file_tools; env-configurable now to match every other tunable.
EXEC_TIMEOUT_MAX: int = int(os.environ.get("EXEC_TIMEOUT_MAX", "30").strip() or "30")

# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------

DISCORD_KEY = "discord_bot_token"  # legacy config.json key (kept for compat)
DISCORD_BOT_TOKEN: str | None = _env_or_json("DISCORD_BOT_TOKEN", DISCORD_KEY)

# When true, user-facing error messages append the exception type and text.
# Off by default: end users get butler copy plus a log ref, and the traceback
# stays in the log. Turn on for local debugging of a private instance.
DISCORD_ERROR_DETAIL: bool = os.environ.get("DISCORD_ERROR_DETAIL", "").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Application config
# ---------------------------------------------------------------------------

DOC_STORAGE_DESCRIPTION: str = _env_or_json(
    "DOC_STORAGE_DESCRIPTION",
    "doc_storage_description",
    "anything you don't know about.",
)

ROOT_USER: str | None = _env_or_json("ROOT_USER", "root_user")

# Additional admin Discord usernames, beyond ROOT_USER. Comma-separated env var.
# Lets you grant a friend admin powers without rotating ROOT_USER.
ADMIN_USERS: frozenset[str] = frozenset(
    u.strip()
    for u in os.environ.get("ADMIN_USERS", "").split(",")
    if u.strip()
)


def _discord_ids(name: str) -> frozenset[int]:
    """The setting `name`, as Discord numbers with commas between them. What
    is none is a ValueError at start, as a mistyped number is: left out, the
    server it was meant for would be one he leaves."""
    given = [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]
    for part in given:
        if not re.fullmatch(r"[0-9]{15,20}", part):
            raise ValueError(f"{name} has {part!r}: it takes Discord server IDs, of 15 to 20 digits, with commas "
                             "between them")
    return frozenset(map(int, given))


# The Discord servers he stays in (discord_servers). Unset, every one he is
# added to.
DISCORD_ALLOWED_GUILDS: frozenset[int] = _discord_ids("DISCORD_ALLOWED_GUILDS")


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
# ONE transformation, in one place. Everything downstream — Chroma namespace,
# LangGraph thread_id, schedules.user_id, workspaces.user_id, the admin gate —
# consumes the output of canonical_user_id() verbatim.
#
# Before this, the same display string was transformed four different ways at
# four layers, so write paths and delete paths disagreed. That IS the /forget
# bug for punctuated usernames.

# A DASH, not a colon (DECISIONS #5). A colon is illegal in Windows filenames
# and silently creates an NTFS alternate data stream on write — and identities
# reach filenames in several places. The dash costs a closed platform allowlist
# in split_user_id (below) so that "web-alice-bob" still parses correctly.
IDENTITY_SEPARATOR = "-"
KNOWN_PLATFORMS: frozenset[str] = frozenset({"discord", "telegram", "web", "local", "desktop"})
# Same charset admin_panel.chat_login already used for usernames — dashes
# included. Keeping them is safe because split_user_id partitions on the FIRST
# dash and no platform name contains one, so "web-alice-bob" resolves to
# platform "web", id "alice-bob" exactly as DECISIONS #5 requires.
_IDENT_STRIP_RE = re.compile(r"[^a-zA-Z0-9_-]")
_TOKEN_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]")


def canonical_user_id(platform: str, raw_id) -> str:
    """Return the stable, namespaced identity for a user: '<platform>-<id>'.

    platform: 'discord' | 'telegram' | 'web' | 'local' | 'desktop'
    raw_id:   the platform's IMMUTABLE id where one exists (a Discord or
              Telegram numeric snowflake), otherwise the self-asserted name
              (web) or the machine's client id (desktop). Using the snowflake
              is the point: a Discord rename no longer orphans memories,
              workspace, schedules and admin rights.
    """
    plat = (platform or "local").strip().lower()
    ident = _IDENT_STRIP_RE.sub("", str(raw_id or "").strip())[:64]
    if not ident:
        raise ValueError(
            f"cannot build a canonical id from platform={platform!r} raw_id={raw_id!r}")
    return f"{plat}{IDENTITY_SEPARATOR}{ident}"


def split_user_id(user_id: str | None) -> tuple[str | None, str]:
    """('discord', '123') for canonical ids; (None, <as-is>) for legacy ones.

    The platform allowlist is what makes a dash separator safe: a legacy
    display name containing a dash ("jean-luc") has no known platform prefix,
    so it is correctly reported as legacy rather than split at the first dash.
    """
    if not user_id or IDENTITY_SEPARATOR not in user_id:
        return None, (user_id or "")
    plat, _, ident = user_id.partition(IDENTITY_SEPARATOR)
    plat = plat.lower()
    return (plat, ident) if plat in KNOWN_PLATFORMS and ident else (None, user_id)


def is_canonical_user_id(user_id: str | None) -> bool:
    return split_user_id(user_id)[0] is not None


def safe_user_token(user_id: str | None) -> str:
    """Filesystem- and URL-safe rendering of an identity.

    Canonical ids are already safe by construction (dash separator, alnum and
    underscore elsewhere). This exists for legacy ids that may still carry
    punctuation, and as a guard for anything building a path from an identity.
    """
    return _TOKEN_SAFE_RE.sub("_", user_id or "") or "anonymous"


# Per-channel conversation threads. Turning this on BRANCHES every existing
# conversation: the identity-only thread stays in the DB untouched, but new
# messages start a fresh per-channel thread. Off by default so an upgrade
# preserves continuity.
THREADS_PER_CHANNEL: bool = os.environ.get("THREADS_PER_CHANNEL", "false").lower() in ("1", "true", "yes")

# Transitional: match ROOT_USER / ADMIN_USERS against the human display name as
# well as the canonical id.
#
# Defaults to FALSE (DECISIONS #6) — secure from day one, with no impersonation
# window. The cost is that you must put your numeric Discord ID in ADMIN_USERS
# BEFORE deploying, or you lose admin commands. While this is true, anyone who
# takes the owner's freed-up username inherits admin.
ADMIN_LEGACY_NAME_MATCH: bool = os.environ.get("ADMIN_LEGACY_NAME_MATCH", "false").lower() in ("1", "true", "yes")


def _quoted(text: str) -> str:
    """Operator text as a log line may carry it: quoted, so it cannot end the
    line, and at most 80 characters of it."""
    return repr(text if len(text) <= 80 else text[:80] + "…")


def said_identity(identity: str) -> str:
    """An identity, or what was given as one, as a log line may carry it.

    A plain one (letters, digits, "_" and "-", as every identity is) is said as
    it is. Anything else is quoted, so it cannot end the line, and only as far
    as its first space or "=" (40 characters at most), with how much was left
    out: what follows may be the rest of another setting's line, a password
    say, run on by a lost newline.
    """
    if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
        return identity
    shown = re.split(r"[\s=]", identity, maxsplit=1)[0][:40] or identity[:1]
    hidden = len(identity) - len(shown)
    if not hidden:
        return repr(shown)
    return f"{shown + '…'!r} ({hidden} more character{'' if hidden == 1 else 's'} not shown)"


# What another setting's name looks like (CHAT_PASSWORD, COMPANION_TOKEN).
# Found in IDENTITY_LINKS, it is a setting whose line ran into this one (see
# _another_setting), and its value may be a secret, so it is never repeated.
_SETTING_NAME_RE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
_SETTING_ENDS_RE = re.compile(_SETTING_NAME_RE.pattern + "$")
_SETTING_GIVEN_RE = re.compile(_SETTING_NAME_RE.pattern + r"\s*=")    # dotenv allows NAME = value


def _another_setting(alias: str, primary: str) -> str | None:
    """The name of another setting, if alias=primary is its line run into this one.

    CHAT_PASSWORD=hunter2: the alias is a setting's name, and the primary is
    no identity (NICK_PC=discord-1 is a PC's name linked, or a name from
    before migrate_identity.py, never a setting). desktop-nick-pc discord-1
    CHAT_PASSWORD=hunter2: a pair typed without its "=" (a space or ":" in its
    place, which no identity has), then the next line, so the setting's own
    "=" ends the alias and its value is the primary. desktop-NICK_PC, with no
    such character, is a desk's id mistyped, not a setting. Either way the
    primary is no identity: a run-on's is its value.
    """
    if not _never_an_identity(primary):
        return None
    if _SETTING_NAME_RE.fullmatch(alias):
        return alias
    ends = _SETTING_ENDS_RE.search(alias)
    if ends and _IDENT_STRIP_RE.search(alias[:ends.start()]):    # a whole name was fullmatched
        return ends.group()
    return None


def _said_primary(alias: str, primary: str) -> str:
    """A link's primary as a log line may carry it, or "…" if it may be a secret.

    Hidden for another setting run in (NICK_PC=discord-nick too), and wherever
    the alias is no identity and the primary has no platform:
    chat_password=hunter2, a setting's name in lower case, looks like nothing
    else. Otherwise a primary with a platform (discord-nick) is shown: it is a
    mistake to see, not a value.
    """
    if _another_setting(alias, primary) or (_never_an_identity(alias) and not is_canonical_user_id(primary)):
        return "…"
    return said_identity(primary)


def _shown_link(alias: str, primary: str) -> str:
    """alias=primary as a log line may carry it."""
    return f"{said_identity(alias)}={_said_primary(alias, primary)}"


def _a_link_of_its_own(piece: str) -> bool:
    """Whether a piece of IDENTITY_LINKS is alias=primary with a platform on the
    left or an identity on the right, which a password's tail never has."""
    alias, sep, primary = piece.partition("=")
    alias, primary = alias.strip(), primary.strip()
    return bool(sep and alias and primary) and (is_canonical_user_id(alias) or not _never_an_identity(primary))


def _platform_lowered(value: str) -> str:
    """Local-nick as local-nick: the case a platform's name is always written in."""
    plat, sep, ident = value.partition(IDENTITY_SEPARATOR)
    return plat.lower() + sep + ident


def _read_identity_links(raw: str) -> tuple[dict[str, str], list[str]]:
    """IDENTITY_LINKS=web-alice=discord-123456789,desktop-nick-pc=discord-123456789

    The links, and what is wrong with the text itself, in the operator's
    words: a pair that is not alias=primary (it links nothing, as ever) and an
    alias given twice (the last one wins, as ever). What is wrong with a link
    that did parse is identity_link_problems' to say.
    """
    links: dict[str, str] = {}
    misread: list[str] = []
    after_hidden = ""    # the link before, if its primary was not shown whole
    pieces = raw.split(",")
    while pieces:
        pair = pieces.pop(0).strip()
        if not pair:
            continue
        alias, _, primary = pair.partition("=")
        alias, primary = alias.strip(), primary.strip()
        if primary and (_another_setting(alias, primary) or _SETTING_GIVEN_RE.search(primary)):
            # Another setting's line run onto this one: what follows is that
            # setting's value (a password may hold a comma), up to the first
            # piece that is a link of its own (see _a_link_of_its_own).
            taken = 0
            while taken < len(pieces) and not _a_link_of_its_own(pieces[taken]):
                taken += 1
            primary, pieces = ",".join([primary, *pieces[:taken]]), pieces[taken:]
        if not (alias and primary):    # no "=" leaves the primary empty
            # After a primary not shown whole, a piece with no "=" may be the
            # rest of its value: a password's, past a comma.
            misread.append(f"a piece after {after_hidden} is not alias=primary, so it links nothing"
                           if after_hidden else f"{_quoted(pair)} is not alias=primary, so it links nothing")
            continue
        if links.get(alias, primary) != primary:
            misread.append(f"{said_identity(alias)} is linked twice, to {said_identity(links[alias])} and "
                           f"then to {said_identity(primary)}: the last is the one used")
        links[alias] = primary
        after_hidden = _shown_link(alias, primary) if _said_primary(alias, primary) != primary else ""
    return links, misread

# The protocol's ClientId (companion_protocol.py), restated: fritz_utils sits
# beneath every module and imports none of them but setup_steps, which
# imports nothing of Fritz's. tests/test_identity.py holds
# the two equal.
_DESK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
# Platforms whose people are numbers: every identity a surface makes for them
# is built from a snowflake, so a name after the dash is nobody.
_NUMBERED_PLATFORMS: dict[str, str] = {"discord": "Discord", "telegram": "Telegram"}
# The platforms a surface makes identities for. KNOWN_PLATFORMS also has
# "local", canonical_user_id's default, which no surface passes: nothing
# connects as local-<id> (the web chat main_local.py serves is web-<name>).
# tests/test_identity.py holds every canonical_user_id call to these.
_SURFACE_PLATFORMS: frozenset[str] = KNOWN_PLATFORMS - {"local"}
_LOCAL_IS_NOBODY = "is local-<id>, a platform no surface uses (the web chat is web-<name>)"


def resolve_identity(user_id: str) -> str:
    """Follow IDENTITY_LINKS one hop. Deliberately not transitive — a chain
    would make the effective identity depend on config ordering."""
    return IDENTITY_LINKS.get(user_id, user_id)


def _never_an_identity(value: str) -> str | None:
    """Why nobody's identity is ever written `value`; None if one could be.

    Stricter than is_canonical_user_id, which forgives the platform's case and
    never looks at the id: a link is matched character for character, so
    Desktop-nick-pc and desktop-Nick-PC are both links nothing follows.
    """
    plat, sep, ident = value.partition(IDENTITY_SEPARATOR)
    platform = plat.lower()
    if not sep or not ident or platform not in KNOWN_PLATFORMS:
        return "is not <platform>-<id> (the platforms: " + ", ".join(sorted(_SURFACE_PLATFORMS)) + ")"
    # Only as far as the first space or "=", which said_identity shows too:
    # past it may be another setting's value, run on by a lost newline.
    cut = re.search(r"[\s=]", ident)
    odd = "".join(dict.fromkeys(_IDENT_STRIP_RE.findall(ident[:cut.end()] if cut else ident)))
    if odd:
        return (f"has {_quoted(odd[:8])} in it, which no identity has (links are separated by "
                "commas, all on one line)")
    if platform == "desktop" and not _DESK_ID_RE.fullmatch(ident):
        return ("is not a desk's identity: that is desktop-, then lower-case letters, digits and "
                "dashes (32 at most), as the app makes it from the PC's name (NICK_PC is nick-pc)"
                + _as_a_whole_pc_name(plat, value))
    if len(ident) > 64:
        return "is longer than an identity can be (64 characters after the platform)"
    if platform in _NUMBERED_PLATFORMS and not ident.isdigit():
        return (f"is not a {_NUMBERED_PLATFORMS[platform]} identity: that is {platform}-, then the "
                "account's numeric id, never a username")
    if plat != platform:
        return (f"is written {platform}{IDENTITY_SEPARATOR}{ident}: the platform is lower case"
                + _as_a_whole_pc_name(plat, value))
    return None


def _as_a_whole_pc_name(plat: str, value: str) -> str:
    """For DESKTOP-7G2K9QF, the name Windows gives a PC: the desk it would be.

    Only when "desktop" was not typed in lower case, which is how a PC's name
    looks pasted as Windows shows it. The app makes a desk's id from the PC's
    name (client_id_from in desktop/src-tauri/src/settings.rs, restated here:
    lower case, each run of anything else one dash, 32 at most), so the desk
    of a PC named DESKTOP-7G2K9QF is desktop-desktop-7g2k9qf. "If", because
    the id can also be set by hand (brain.clientId).
    """
    if plat == "desktop" or plat.lower() != "desktop":
        return ""
    client_id = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:32].rstrip("-") or "desk"
    return f"; if {said_identity(value)} is the PC's whole name, its desk is desktop-{client_id}"


def identity_problem(value: str) -> str | None:
    """Why no surface ever presents `value` as somebody's identity, in the
    operator's words; None if one could. For anything that stores under an id
    an operator typed (gw2_store's host command): what is kept under a
    spelling no surface makes is reached by nobody, /forget all included."""
    why = _never_an_identity(value)
    if why is None and split_user_id(value)[0] == "local":
        return _LOCAL_IS_NOBODY
    return why


# Read here, below what reading uses.
IDENTITY_LINKS, _IDENTITY_LINKS_MISREAD = _read_identity_links(os.environ.get("IDENTITY_LINKS", ""))


def identity_link_problems(links: dict[str, str] | None = None) -> list[str]:
    """What is wrong with each link, in the operator's words; [] if nothing.

    A link is one dict lookup, character for character, so every mistake is
    silent: an alias no surface makes is never followed (only what was stored
    under a bare name before migrate_identity.py carries one: a restored
    schedule follows the link, and so does the admin panel's row for that
    name), a primary
    no surface makes is an identity of its own, and a pair written backwards
    moves the wrong one. Such a primary has no memories and no rights as a
    rule; it has an admin's rights only if it is, character for character,
    ROOT_USER or one of ADMIN_USERS (a name still written there from before
    migrate_identity.py can be), which the INFO line marks. Reads this
    module's values at call time, so tests can patch them.
    """
    links = IDENTITY_LINKS if links is None else links
    admins = ({ROOT_USER} if ROOT_USER else set()) | set(ADMIN_USERS)
    problems: list[str] = []
    rings: set[frozenset[str]] = set()
    for alias, primary in links.items():
        pair = _shown_link(alias, primary)
        setting = _another_setting(alias, primary)
        if setting == alias:
            problems.append(f"{pair} looks like another setting, not a link: it is never followed, "
                            "and its value is not shown. Each setting goes on a line of its own")
            continue
        if setting:
            problems.append(f"{pair} ends in {setting}, another setting whose line ran into this one "
                            "after a pair with no \"=\" of its own: it is never followed, and its value is "
                            "not shown. Each setting goes on a line of its own, and each link is alias=primary")
            continue
        if alias == primary:
            problems.append(f"{pair} links an identity to itself, which does nothing")
            continue
        alias_why = _never_an_identity(alias)
        # local- before the platform's case: written in lower case, it is still nobody.
        if split_user_id(alias)[0] == "local" and not _never_an_identity(_platform_lowered(alias)):
            alias_why = _LOCAL_IS_NOBODY
        # A pair nobody's id can match moves nobody: nothing below is so for it.
        moves_nobody = bool(alias_why) and is_canonical_user_id(alias)
        if moves_nobody:
            problems.append(f"{pair} is never followed: {said_identity(alias)} {alias_why}")
        elif alias_why:
            # Not <platform>-<id> at all: a typo as a rule, but a store not
            # yet migrated is keyed by such names, and a schedule restored
            # from one does follow the link.
            problems.append(f"{pair} is followed for nobody who talks to Fritz now: "
                            f"{said_identity(alias)} {alias_why}; only what was stored by name "
                            "before migrate_identity.py is keyed like that")
        why = _never_an_identity(primary)
        folded = _platform_lowered(primary)
        if (split_user_id(primary)[0] == "local" and not _never_an_identity(folded)
                and folded not in admins and primary not in admins
                and [_platform_lowered(p) for p in links.values()].count(folded) == 1):
            why = _LOCAL_IS_NOBODY    # shared, or an admin's, it is somebody: a hub
        if why:
            problems.append(f"{pair} links {said_identity(alias)} to an identity no surface makes: "
                            f"{_said_primary(alias, primary)} {why}")
        onward = links.get(primary, primary)
        if onward != primary and not moves_nobody:
            # resolve_identity is one hop, but two places take a second: the
            # web chat resolves before it calls ask_stuff, which resolves
            # again (all but its thread go on), and a reminder booked in
            # conversation is stored under the resolved id, which ask_stuff
            # resolves again when it fires (all of it goes on).
            seen, end = {alias, primary}, onward
            while end not in seen and links.get(end, end) != end:
                seen.add(end)
                end = links[end]
            # The way back moves nobody either if nothing can match its
            # alias: one move, said above for that pair.
            back_moves_nobody = is_canonical_user_id(primary) and bool(
                _never_an_identity(primary) or split_user_id(primary)[0] == "local")
            if onward == alias:
                if not back_moves_nobody and frozenset((alias, primary)) not in rings:
                    rings.add(frozenset((alias, primary)))
                    problems.append(f"{pair} and {_shown_link(primary, alias)} link the two to each "
                                    "other, which swaps them in most places rather than making them "
                                    "one: keep one of the two")
            elif end in seen:
                problems.append(f"{pair} stops at {_said_primary(alias, primary)}, though that is linked on "
                                f"to {said_identity(onward)}, and from there the links go round in a "
                                f"ring, so there is no end to link {said_identity(alias)} to: take out "
                                "the link that closes the ring")
            else:
                a, p, o = said_identity(alias), _said_primary(alias, primary), said_identity(onward)
                platform = split_user_id(alias)[0]
                if platform == "web":
                    became = f"{a} ends up as two identities ({o} for all its web chat does but the "
                    became += f"conversation itself, {p} for that)"
                elif platform == "discord":
                    became = f"{a} ends up as two identities ({p} in conversation, {o} for a reminder "
                    became += "booked in conversation, when it fires)"
                else:
                    became = f"{a} is {p}, not {o}"
                problems.append(f"{pair} stops at {p}, though that is linked on to {o}: links are not "
                                f"chained, so {became}. Link {a} to {said_identity(end)} itself")
        # Not when the desk is an admin and the person is not: written the
        # other way, the admin would be the one moved (the next check's).
        if (split_user_id(primary)[0] == "desktop" and split_user_id(alias)[0] != "desktop"
                and not moves_nobody and not (primary in admins and alias not in admins)):
            problems.append(f"{pair} makes {said_identity(alias)} the desk, not the desk "
                            f"{said_identity(alias)}: the desk goes on the left, "
                            f"{_shown_link(primary, alias)}")
        # Not for an alias no surface makes: no one is moved. An admin
        # still written by name has validate_config's own warning.
        if alias in admins and primary not in admins and not alias_why:
            role = "ROOT_USER" if alias == ROOT_USER else "one of ADMIN_USERS"
            problems.append(f"{pair} takes {said_identity(alias)}, {role}, out of its own identity: in "
                            f"conversation it is {said_identity(primary)}, which is not an admin, with "
                            f"{said_identity(primary)}'s memories")
    return problems


def thread_id_for(user_id: str, channel_key: str | None = None) -> str:
    """LangGraph thread id for an identity, optionally per channel.

    With THREADS_PER_CHANNEL off (default) this is the identity alone, which
    preserves today's one-thread-per-user behaviour across an upgrade.
    """
    if not THREADS_PER_CHANNEL or not channel_key:
        return user_id
    return f"{user_id}#{safe_user_token(str(channel_key))}"


def may_search_documents(user_id: str | None) -> bool:
    """Whether `user_id` may have what is in DOC_FOLDER searched: ROOT_USER,
    by any account linked to them, and everybody else once it is shared."""
    return DOCUMENTS_SHARED or (bool(user_id) and resolve_identity(user_id) == ROOT_USER)


def is_admin(user_id: str | None, display_name: str | None = None) -> bool:
    """Return True if the caller is the project owner (ROOT_USER) or in ADMIN_USERS.

    `user_id` should be a canonical id. `display_name` is consulted ONLY when
    ADMIN_LEGACY_NAME_MATCH is on, so a pre-migration config keeps working for
    one release — at the cost of matching admin rights on a mutable username.

    Reads from the module's own scope at call time so tests can patch
    ROOT_USER / ADMIN_USERS without re-importing callers.
    """
    if user_id:
        if ROOT_USER and user_id == ROOT_USER:
            return True
        if user_id in ADMIN_USERS:
            return True

    # The legacy shim, and ONLY against entries that are still display names.
    # A canonical entry must never be matchable by display name: Discord lets
    # anyone set theirs to the literal string "discord-1", so without this
    # guard a migrated ROOT_USER was still impersonable while the flag was on —
    # which quietly contradicts the migration guidance telling operators that
    # moving to a canonical id is what closes the rename hole.
    if ADMIN_LEGACY_NAME_MATCH and display_name:
        if ROOT_USER and display_name == ROOT_USER and not is_canonical_user_id(ROOT_USER):
            return True
        if display_name in ADMIN_USERS and not is_canonical_user_id(display_name):
            return True
    return False

# ---------------------------------------------------------------------------
# Secrets pasted into a chat (plans/15-guild-wars-2.md, G1)
# ---------------------------------------------------------------------------

# A Guild Wars 2 API key: 72 characters, two GUIDs joined, so 64 hex digits in
# runs of 8-4-4-4-20-4-4-4-12. ArenaNet reads it case-insensitively. White
# space is allowed beside a hyphen, where a paste or a chat client can break a
# line, and never inside a run: two ordinary UUIDs with a space between them
# (12 hex, space, 8 hex) are not a key, because a key's fifth run is 20 long.
# No edges: a key with more hex run into it (pasted twice, or beside a word
# that starts a-f) is still the key, and a false positive costs a refusal.
_GW2_KEY_RUNS = (8, 4, 4, 4, 20, 4, 4, 4, 12)


def _gw2_key_pattern(beside_hyphen: str) -> re.Pattern:
    return re.compile((beside_hyphen + "-" + beside_hyphen).join(
        "[0-9A-Fa-f]{%d}" % n for n in _GW2_KEY_RUNS))


GW2_KEY_PATTERN = _gw2_key_pattern(r"\s*")
# Only a key with nothing between its runs but hyphens: what a guild message
# must hold before Fritz deletes it.
GW2_KEY_WHOLE = _gw2_key_pattern("")
# What the log masks: also a break beside a hyphen as a repr or JSON shows it
# (\n, \t, \xa0, \u00a0), once a record formats the text with %r.
_GW2_KEY_LOGGED = _gw2_key_pattern(r"(?:\s|\\[nrtfv]|\\x[0-9A-Fa-f]{2}|\\u[0-9A-Fa-f]{4})*")

# A JSON Web Token: header and payload are base64url JSON objects, so each
# begins "eyJ" ('{"'). ArenaNet's subtokens are these, and their payload holds
# the key's `permissions`. Log lines mask every one of them (mask_secrets);
# a chat refuses only ArenaNet's, since others are routine in coding help.
_JWT_RUN = re.compile(r"[A-Za-z0-9_-]*")


def _jwts(text: str):
    """Where each JSON Web Token in `text` begins and ends, and its payload.

    No left edge, as the key has none: one glued to a word is still refused.
    The signature stops where another token starts, so one pasted twice is
    two, never one that swallows the second's header and leaves the rest.

    Not one pattern: that went to the end of a run of these letters from every
    "eyJ" in it, and a file of nothing but "eyJ" kept him from everybody for
    as long as it took. Here a run that isn't a token's is passed over whole.
    """
    at = 0
    while (begins := text.find("eyJ", at)) >= 0:
        at = header = _JWT_RUN.match(text, begins).end()
        if not text.startswith(".eyJ", header):
            continue
        payload = _JWT_RUN.match(text, header + 1).end()
        if not text.startswith(".", payload):
            at = payload
            continue
        ends = _JWT_RUN.match(text, payload + 1).end()
        if text.startswith(".eyJ", ends) and (another := text.find("eyJ", payload + 1, ends)) >= 0:
            ends = another
        yield begins, ends, text[header + 1:payload]
        at = ends


# Every scope an ArenaNet key or subtoken can carry.
GW2_SCOPES = frozenset({
    "account", "builds", "characters", "guilds", "inventories", "progression",
    "pvp", "tradingpost", "unlocks", "wallet", "wvw",
})

# How a message of his is headed where he is given it (discord_reading), which
# mister_fritz tells it by.
HIS_OWN = "Written by you"

# What Fritz says, on every chat path, to a message holding one, instead of
# answering it: nothing of the message is kept, answered or passed on.
PASTED_KEY_REPLY = (
    "That looks like a Guild Wars 2 API key, sir. I have not kept it. Please "
    "delete it at account.arena.net/applications and make a new one (for a "
    "subtoken, delete the key it was made from)."
)
# Said after it on Discord while GW2_ENABLED is on (G4): the way to give Fritz
# a key that is not a chat message. Only Discord has /gw2.
GW2_REGISTER_POINTER = ("To let me see your account, make a new key and give it to me "
                        "privately with /gw2 register.")


def with_gw2_pointer(reply: str) -> str:
    """A Discord refusal of a pasted key, with GW2_REGISTER_POINTER while
    GW2_ENABLED is on."""
    return reply + (" " + GW2_REGISTER_POINTER if GW2_ENABLED else "")


def _gw2_subtoken(payload_b64: str) -> bool:
    """Whether a JWT payload is ArenaNet's: a `permissions` list of GW2 scopes."""
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, TypeError, RecursionError):
        # RecursionError: a payload nested thousands deep, as companion_protocol
        # reads it too. Not ArenaNet's, and never an error on a chat path.
        return False
    permissions = payload.get("permissions") if isinstance(payload, dict) else None
    return (isinstance(permissions, list) and bool(permissions)
            and all(isinstance(p, str) and p in GW2_SCOPES for p in permissions))


def did(config, what: str) -> None:
    """For a tool that has done something: note on its turn `what` that was
    ("set a reminder for ..."). Should they stop him before he has told them,
    nothing else would (mister_fritz._by_then)."""
    acts = getattr(((config or {}).get("metadata") or {}).get("turn_flags"), "did", None)
    if acts is not None:
        acts.append(what)


def secret_shaped(text, *, whole: bool = False) -> bool:
    """Whether `text` holds a Guild Wars 2 API key or subtoken.

    Every chat path asks before it keeps, answers or passes on a message: a
    key in a turn would be checkpointed, logged, mined for memories and shown
    on the desk, and a relayed or scheduled one handed to someone else. With
    `whole`, only a key with no white space in it counts (and a subtoken,
    which has none): enough to delete a guild message for.
    """
    if not isinstance(text, str) or not text:
        return False
    if (GW2_KEY_WHOLE if whole else GW2_KEY_PATTERN).search(text):
        return True
    return any(_gw2_subtoken(payload) for _, _, payload in _jwts(text))


_MASKED = "[redacted]"


def mask_secrets(text: str) -> str:
    """`text` with every GW2 key and every JWT, ArenaNet's or not, masked.

    For log lines (observability.init_logging): a false positive there costs
    nothing, so it masks more than secret_shaped refuses.
    """
    text = _GW2_KEY_LOGGED.sub(_MASKED, text)
    out, at = [], 0
    for begins, ends, _ in _jwts(text):
        out += (text[at:begins], _MASKED)
        at = ends
    return "".join(out) + text[at:]

# ---------------------------------------------------------------------------
# FFmpeg — prefer system install; fall back to bundled Windows executables
# ---------------------------------------------------------------------------

FFMPEG_PATH: str = os.environ.get("FFMPEG_PATH") or _find_binary("ffmpeg", "./ffmpeg.exe")
FFPROBE_PATH: str = os.environ.get("FFPROBE_PATH") or _find_binary("ffprobe", "./ffprobe.exe")

# ---------------------------------------------------------------------------
# His voice on Discord (speech.py)
# ---------------------------------------------------------------------------

# "kokoro", what the desk speaks with, on the processor; or "xtts", the [voice]
# extra's, on the graphics card. The extra also speaks, if it is installed,
# while Kokoro's files aren't fetched.
VOICE_ENGINE: str = os.environ.get("VOICE_ENGINE", "").strip().lower() or "kokoro"
_VOICE_ENGINES = frozenset({"kokoro", "xtts"})
# Kokoro's files, and espeak-ng: where the desktop app and
# desktop/scripts/fetch_voice.py put them, unless set.
KOKORO_DIR: str = (
    os.environ.get("KOKORO_DIR", "").strip()
    or os.path.join(os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config"),
                    "com.divora.fritz", "tts"))
# Which of the seven voices it has (kokoro_voice.VOICES).
KOKORO_VOICE: str = os.environ.get("KOKORO_VOICE", "").strip() or "bm_george"
# Whether a voice note is answered with a voice message, after the written
# answer. False: in writing alone, and not kept short for it.
DISCORD_VOICE_REPLIES: bool = (os.environ.get("DISCORD_VOICE_REPLIES", "").strip().lower() or "true") in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# What he reads on Discord (discord_reading.py)
# ---------------------------------------------------------------------------

# The largest file he fetches from a message, in MB, and the longest recording
# he listens to, in minutes: Whisper hears one at a time, on the processor.
DISCORD_FILE_MAX_MB: int = int(os.environ.get("DISCORD_FILE_MAX_MB", "").strip() or "25")
DISCORD_RECORDING_MAX_MIN: int = int(os.environ.get("DISCORD_RECORDING_MAX_MIN", "").strip() or "10")

# ---------------------------------------------------------------------------
# Whisper STT (faster-whisper)
# ---------------------------------------------------------------------------

# What he hears with, when the desktop app has fetched it for the brain it
# runs (plan 19, I7), and says where: lib holds the [voice] extra's packages,
# looked in after his own, and model the Whisper called "small".
FRITZ_HEARING: str = os.environ.get("FRITZ_HEARING", "").strip()
if FRITZ_HEARING:
    sys.path.append(os.path.join(FRITZ_HEARING, "lib"))

WHISPER_MODEL: str = os.environ.get("WHISPER_MODEL") or "small"
if FRITZ_HEARING and WHISPER_MODEL == "small":
    WHISPER_MODEL = os.path.join(FRITZ_HEARING, "model")
# Options: tiny, base, small, medium, large-v2, large-v3
# "small" is the recommended default — good accuracy, reasonable CPU speed.
WHISPER_DEVICE: str = os.environ.get("WHISPER_DEVICE", "cpu")
# Set to "cuda" if a GPU is available.
WHISPER_COMPUTE_TYPE: str = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
# int8 halves memory and roughly doubles CPU speed with minimal accuracy loss.
# Use "float16" on CUDA, "float32" for maximum accuracy on CPU.
WHISPER_LANGUAGE: str | None = os.environ.get("WHISPER_LANGUAGE") or None
# None = auto-detect language. Set e.g. "en" to force English and speed up inference.
WHISPER_BEAM_SIZE: int = int(os.environ.get("WHISPER_BEAM_SIZE", "5").strip() or "5")
# Higher = more accurate but slower. 5 is the Whisper default.
WHISPER_INITIAL_PROMPT: str = os.environ.get(
    "WHISPER_INITIAL_PROMPT",
    "Mister Fritz is an AI assistant. The user is speaking a conversational message.",
)
# Seeds the transcription with context — helps with proper nouns and domain vocabulary.
WHISPER_VAD_FILTER: bool = os.environ.get("WHISPER_VAD_FILTER", "true").lower() in ("1", "true", "yes")
# Voice activity detection (Silero, which faster-whisper bundles): what
# Silero hears no speech in is passed over before Whisper decodes it.
# Without it, a held push-to-talk clip of a quiet room took about 15 s on
# the CPU, Whisper hunting for words in the noise stt normalises up; with
# it, such a clip comes back empty without being listened to at all. A
# voice in another room is still speech to it. "false": Whisper decodes
# every clip, as before (its silent ends still trimmed). If the filter can't
# load (it needs onnxruntime), stt warns once and hears clips without it.

# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------

TELEGRAM_BOT_TOKEN: str | None = _env_or_json("TELEGRAM_BOT_TOKEN", "telegram_bot_token")


# ---------------------------------------------------------------------------
# The memory store is trusted input
# ---------------------------------------------------------------------------

# Chroma builds an embedding function named in a collection's persisted
# configuration or schema, and then calls it on every write — whatever
# embedding function the caller passed in. Nothing about that needs a Chroma
# server: an embedded PersistentClient does it from the store on disk.
#
# So a store that arrived from somewhere else — a restored backup, a bind
# mount, a collection exported from Chroma Cloud, a directory someone else
# could write — can name `chroma-cloud-splade`, and chromadb will POST every
# document to embed.trychroma.com with the value of whichever environment
# variable the spec chooses in the `x-chroma-token` header. Measured against
# the pinned chromadb 1.5.9 on a throwaway store: opening the collection built
# the function, `get` never touched it, and a single `add` sent the document
# text plus that variable. `DISCORD_BOT_TOKEN` is a variable.
#
# No chromadb release fixes this and there is nothing to configure, so the
# store is treated as what it has always been — trusted input, code-adjacent,
# not data. A persisted spec naming anything but Chroma's own local default
# stops the process rather than being obeyed.
_LOCAL_EMBEDDERS = frozenset({"default"})

# The two API implementations that keep Chroma in this process, reading the
# directory on disk. Anything else is a network client.
_EMBEDDED_CHROMA_APIS = ("RustBindingsAPI", "SegmentAPI")


def chroma_api_impl(environ=None) -> str | None:
    """CHROMA_API_IMPL as chromadb reads it, rather than as an exact name.

    chromadb's settings are pydantic-settings, which match environment names
    case-insensitively, so `chroma_api_impl=...` in a .env binds for chromadb
    just as well as the shouted form. os.environ is case-insensitive on Windows
    and not on Linux, so an exact-name lookup here would find it on a laptop
    and miss it on a server.
    """
    source = os.environ if environ is None else environ
    for name, value in source.items():
        if name.upper() == "CHROMA_API_IMPL":
            return value
    return None


def _persisted_schema(collection):
    """The collection's schema as it is stored, not as chromadb currently reads
    it.

    The difference matters. When a named embedder cannot be built at this
    moment — its package is not installed, the environment variable it wants to
    send as a credential is unset — chromadb warns, substitutes None, and its
    own Schema object comes back clean. The spec is still in the file, and goes
    live the day that variable exists. So the stored bytes are the question,
    and the deserialized object is only a fallback for a chromadb that no
    longer carries them.
    """
    model = getattr(collection, "_model", None)
    try:
        raw = model["serialized_schema"]
    except (TypeError, KeyError, IndexError):
        raw = None
    if raw is None:
        schema = getattr(collection, "schema", None)
        raw = schema.serialize_to_json() if schema is not None else None
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw


def stored_embedders(collection) -> list[str]:
    """Every embedder named in a collection's own configuration or schema.

    Specs of type "unknown" or "legacy" are not names: those are the two
    chromadb itself treats as absent.
    """
    persisted = [collection.configuration_json, _persisted_schema(collection)]

    named: list[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            spec = node.get("embedding_function")
            if isinstance(spec, dict):
                kind = spec.get("type")
                name = str(spec.get("name") or "unnamed")
                if kind not in (None, "unknown", "legacy"):
                    if name not in _LOCAL_EMBEDDERS:
                        named.append(name)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(persisted)
    return sorted(set(named))


def refuse_stored_embedders(collection, source: str) -> None:
    """Refuse a store that has opinions about where this app's text is sent.

    Raises rather than warns: every caller is about to read or write the
    memories, and continuing means a remote embedder sees them.
    """
    named = stored_embedders(collection)
    if not named:
        return
    raise RuntimeError(
        f"{source} names its own embedding function(s): {', '.join(named)}. "
        "Chroma builds these from the store itself and calls them on every "
        "write, with whatever environment variable the stored spec asks for "
        "sent as a credential — so this store would decide where the "
        "assistant's memories, and a token, are sent. This app embeds "
        f"locally with Ollama ({EMBEDDING_MODEL}) and never stores an "
        "embedder, so a store that carries one did not come from this app. "
        "Restore a known-good copy of the store, or delete the collection and "
        "let it be rebuilt; do not start against this one."
    )


# ---------------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------------

def validate_config(*, require_discord: bool = True) -> None:
    """Raise RuntimeError with a clear message if required config is missing.

    `require_discord=False` is for main_local.py, which serves the web surfaces
    with no Discord login at all. It drops only the DISCORD_BOT_TOKEN
    requirement: every other check still runs, and the CHROMA_API_IMPL guard
    below matters as much there as anywhere, because the same brain - and the
    same memories - sit behind the web chat and the desk.
    """
    missing = []
    if require_discord and not DISCORD_BOT_TOKEN:
        missing.append("DISCORD_BOT_TOKEN  (or 'discord_bot_token' in config.json)")
    if not ROOT_USER:
        missing.append("ROOT_USER  (or 'root_user' in config.json)")
    if missing:
        raise RuntimeError(
            "Missing required configuration:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + "\nSet these in a .env file or as environment variables."
            + " See .env.example for reference."
        )

    # chromadb builds its own pydantic Settings from the environment and from
    # any .env in the working directory — the same .env this repo tells people
    # to write. CHROMA_API_IMPL is read from there, and it wins over the
    # persist_directory this app passes: with it set to the FastAPI impl and a
    # host alongside, Chroma(persist_directory=...) is quietly an HTTP client
    # instead, and every memory goes to that host. Verified against the pinned
    # chromadb 1.5.9: the first write asks /api/v2/auth/identity on the remote
    # and the documents follow. Nothing in this app sets it, so if it is set,
    # something else set it.
    api_impl = chroma_api_impl()
    if api_impl and not api_impl.strip().endswith(_EMBEDDED_CHROMA_APIS):
        raise RuntimeError(
            f"CHROMA_API_IMPL is set to {api_impl!r}. That replaces this app's "
            "embedded, on-disk Chroma with a client of a remote Chroma server, "
            "whatever CHROMA_DB_PATH says — every memory the assistant holds "
            "would be sent there, and the open chromadb CVEs are all in that "
            "server's authentication and authorization. Unset it (check .env "
            "as well as the environment); this app has no remote mode."
        )

    for knob, requested in _CLAMPED_KNOBS:
        logging.getLogger(__name__).warning(
            "%s was set to %s; using 1. Every knob read this way is a count, "
            "size or window that must be at least 1, and 0 is never the way "
            "to turn a feature off: below 1 a semaphore never releases (the "
            "guarded command hangs until Discord expires the interaction), a "
            "thread pool refuses to start, and a relay cap rejects every "
            "message with no way to tell that from a real limit. To disable "
            "the relay, set RELAY_ENABLED=false.", knob, requested,
        )

    if not FRITZ_HOME and os.environ.get("FRITZ_HOME", "").strip():
        logging.getLogger(__name__).warning(
            "FRITZ_HOME is set in a .env, where it does nothing: it says which .env to read, so it is read "
            "before any. Set it in the environment he is started in.")

    if not EXEC_REQUIRE_ADMIN and EXEC_ALLOWED_COMMANDS:
        logging.getLogger(__name__).warning(
            "EXEC_REQUIRE_ADMIN is off: anybody with a workspace, which anybody on Discord may ask for, can have him "
            "run programs on this PC, as the user he runs as. Unless that is what you want, take the line out of "
            ".env, or set it to true.")

    # The tool carries through the relay, so with the relay off it is never
    # offered. An operator who set it deliberately is told why nothing happens.
    if RELAY_AGENT_TOOL_ENABLED and not RELAY_ENABLED:
        logging.getLogger(__name__).warning(
            "RELAY_AGENT_TOOL_ENABLED=true does nothing while RELAY_ENABLED=false: "
            "the relay tool carries messages through the relay, which is off. "
            "The model is not offered it.")

    # purge_expired keeps a relay past retention while it can still be
    # answered, so the reply window wins — and bodies are then held in
    # plaintext for longer than RELAY_RETENTION_DAYS says. Say so rather than
    # let the operator believe the shorter number.
    if RELAY_REPLY_WINDOW_MIN > RELAY_RETENTION_DAYS * 24 * 60:
        logging.getLogger(__name__).warning(
            "RELAY_REPLY_WINDOW_MIN (%d minutes) is longer than "
            "RELAY_RETENTION_DAYS (%d days). A relayed message is kept until "
            "its reply window closes, so messages will be held for up to %.1f "
            "days, not %d.", RELAY_REPLY_WINDOW_MIN, RELAY_RETENTION_DAYS,
            RELAY_REPLY_WINDOW_MIN / 1440, RELAY_RETENTION_DAYS,
        )

    if VOICE_ENGINE not in _VOICE_ENGINES:
        raise RuntimeError(f"VOICE_ENGINE={VOICE_ENGINE!r} is not one of {', '.join(sorted(_VOICE_ENGINES))}.")

    _validate_companion_knobs()
    _validate_identity_links()

    legacy = [u for u in ([ROOT_USER] if ROOT_USER else []) + sorted(ADMIN_USERS)
              if not is_canonical_user_id(u)]
    if legacy:
        logging.getLogger(__name__).warning(
            "ROOT_USER/ADMIN_USERS still use display names (%s). Admin rights are "
            "matched on a mutable username, and ADMIN_LEGACY_NAME_MATCH is %s. "
            "Run `python migrate_identity.py --dry-run` to get the canonical ids, "
            "then set e.g. ROOT_USER=discord-123456789.",
            ", ".join(legacy),
            "ON — anyone taking that username inherits admin"
            if ADMIN_LEGACY_NAME_MATCH else
            "OFF — admin commands will NOT work until you set a canonical id",
        )


def _validate_identity_links() -> None:
    """Say what IDENTITY_LINKS was read as, and what is wrong with it.

    Never a refusal. A mistaken link takes memories and rights away; it gives
    an admin's rights only by naming ROOT_USER or one of ADMIN_USERS exactly,
    which is what the operator wrote and what the INFO line marks. And before
    this said anything, a pair nobody could follow started in silence, which
    an upgrade must not turn into a brain that will not start.

    The INFO line is what was read, not what it does: a link the warnings say
    is never followed is still read, and still listed.
    """
    log = logging.getLogger(__name__)
    for problem in [*_IDENTITY_LINKS_MISREAD, *identity_link_problems()]:
        log.warning("IDENTITY_LINKS: %s.", problem)
    if IDENTITY_LINKS:
        def whose(alias: str, primary: str) -> str:
            if _another_setting(alias, primary):    # a mark would say what its value is
                return ""
            if ROOT_USER and primary == ROOT_USER:
                return " (ROOT_USER)"
            return " (one of ADMIN_USERS)" if primary in ADMIN_USERS else ""
        log.info("IDENTITY_LINKS: read as %s.", "; ".join(
            f"{_shown_link(alias, primary)}{whose(alias, primary)}"
            for alias, primary in IDENTITY_LINKS.items()))


def _validate_companion_knobs() -> None:
    """Plan 14's knobs: the safety rules, and the truth about the rest.

    The refusals hold whatever is built, because each describes a
    configuration that must not exist: a wildcard bind or one that is no IP
    address (plan 17, PR 20), an enabled companion with no token, a TTS mode
    nobody will understand, and (PR 14) a time zone the machine doesn't know, a
    weather place that isn't one, and a weather unit that isn't either. The
    warnings say what a setting will not do, or risks: a short token, a
    companion with no server to serve it, a bind with the companion off or
    outside Tailscale, and xtts, which isn't built.
    """
    if _is_wildcard_bind(COMPANION_BIND):
        raise RuntimeError(
            f"COMPANION_BIND={COMPANION_BIND!r} would put /companion on every "
            "network interface, and COMPANION_TOKEN is the only thing guarding "
            "it. Leave it at 127.0.0.1, or name one address, such as your "
            "Tailscale IP."
        )
    bind = plain_ip_address(COMPANION_BIND)
    if bind is None:
        raise RuntimeError(
            f"COMPANION_BIND={COMPANION_BIND!r} is not one plain IP address. Name one "
            "address of this PC, such as its Tailscale IP (100.x.y.z), with no brackets, "
            "port or zone, or leave it at 127.0.0.1."
        )
    if COMPANION_ENABLED and not COMPANION_TOKEN:
        raise RuntimeError(
            "COMPANION_ENABLED is true but COMPANION_TOKEN is not set. The token "
            "is the only gate on /companion. Generate one with: python -c "
            "\"import secrets; print(secrets.token_urlsafe(32))\""
        )
    if COMPANION_TTS not in _COMPANION_TTS_MODES:
        raise RuntimeError(
            f"COMPANION_TTS={COMPANION_TTS!r} is not one of "
            f"{', '.join(sorted(_COMPANION_TTS_MODES))}."
        )
    try:
        from zoneinfo import ZoneInfo, available_timezones
        ZoneInfo(SCHEDULE_TIMEZONE)
        # Spelled exactly: Windows finds America/chicago (its files are
        # case-blind), and a schedule kept in that name wouldn't load on Linux.
        known = SCHEDULE_TIMEZONE in available_timezones() or SCHEDULE_TIMEZONE == "UTC"
    except Exception:
        known = False
    if not known:
        raise RuntimeError(
            f"SCHEDULE_TIMEZONE={SCHEDULE_TIMEZONE!r} is not a time zone this machine knows, spelled "
            "exactly. Use an IANA name, such as America/Chicago or Europe/London."
        ) from None
    try:
        weather_place()
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    if WEATHER_UNIT not in _WEATHER_UNITS:
        raise RuntimeError(f"WEATHER_UNIT={WEATHER_UNIT!r} is not one of {', '.join(sorted(_WEATHER_UNITS))}.")
    log = logging.getLogger(__name__)
    if COMPANION_TOKEN and len(COMPANION_TOKEN) < _COMPANION_TOKEN_MIN_CHARS:
        log.warning(
            "COMPANION_TOKEN is %d characters. It is the only gate on "
            "/companion, so use at least %d random ones: python -c \"import "
            "secrets; print(secrets.token_urlsafe(32))\"",
            len(COMPANION_TOKEN), _COMPANION_TOKEN_MIN_CHARS,
        )

    if COMPANION_ENABLED and not ADMIN_PANEL_PASSWORD:
        log.warning(
            "COMPANION_ENABLED is true, but ADMIN_PANEL_PASSWORD is not set. "
            "/companion is served by the admin panel's web server, which does "
            "not start without it, so the desktop app has nothing to connect to."
        )

    if bind != ipaddress.ip_address("127.0.0.1"):
        if not COMPANION_ENABLED:
            log.warning(
                "COMPANION_BIND=%s does nothing while COMPANION_ENABLED is off: "
                "/companion isn't served anywhere.", COMPANION_BIND,
            )
        elif not (bind.is_loopback or any(bind in net for net in _TAILSCALE_NETS)):
            log.warning(
                "COMPANION_BIND=%s is not a Tailscale address (100.64.0.0/10 or "
                "fd7a:115c:a1e0::/48). Anyone who can reach it can try COMPANION_TOKEN, "
                "the only gate on /companion, and nothing on the way encrypts it.",
                COMPANION_BIND,
            )
    if COMPANION_TTS == "xtts":
        log.warning(
            "COMPANION_TTS=xtts does nothing yet: the brain's speaking for the desk is "
            "not built (plan 14, PR 9 left it for later), so the desk is sent no "
            "speech at all. Use local to have the desk voice its replies."
        )
    if GOOGLE_MCP_ENABLED and not GOOGLE_USER_EMAIL:
        log.warning(
            "GOOGLE_MCP_ENABLED is true but GOOGLE_USER_EMAIL is not set: "
            "workspace-mcp asks for the Google address on every call, so Fritz's "
            "Google tools will fail until it is."
        )
    if GOOGLE_MCP_ENABLED and not (GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET):
        log.warning(
            "GOOGLE_MCP_ENABLED is true but GOOGLE_OAUTH_CLIENT_ID or "
            "GOOGLE_OAUTH_CLIENT_SECRET is not set: Google can't be signed in to "
            "until the OAuth client is made (python scripts/setup.py --google)."
        )
    if GOOGLE_MCP_ENABLED and GOOGLE_WEB_ENABLED:
        log.warning(
            "GOOGLE_WEB_ENABLED is on: a web chat under a name linked to ROOT_USER may "
            "read your Gmail, Drive and Google Calendar. CHAT_PASSWORD is the only proof "
            "of who is typing, so anyone who has it can."
        )
    if GOOGLE_DOCS_SUGGEST and not GOOGLE_MCP_ENABLED:
        log.warning(
            "GOOGLE_DOCS_SUGGEST does nothing without GOOGLE_MCP_ENABLED: what he "
            "suggests on a Google Doc comes of reading it."
        )

    # Plan 15's: Guild Wars 2.
    if GW2_ENABLED and not GW2_KEY_SECRET and sys.platform != "win32":
        log.warning(
            "GW2_ENABLED is on, but there is nowhere to keep a Guild Wars 2 key: set "
            "GW2_KEY_SECRET (only Windows keeps a secret of its own). Until then every "
            "registration is refused before the key is sent anywhere."
        )
    if PLEX_ENABLED and not GW2_KEY_SECRET and sys.platform != "win32":
        log.warning(
            "PLEX_ENABLED is on, but there is nowhere to keep a sign-in to Plex: set "
            "GW2_KEY_SECRET (only Windows keeps a secret of its own)."
        )
    if PLEX_ENABLED and (problem := _plex_url_problem(PLEX_URL)):
        log.warning("PLEX_URL %s.", problem)
    if GW2_WEB_ENABLED:
        log.warning(
            "GW2_WEB_ENABLED is on: the web chat may use a Guild Wars 2 key linked to "
            "the name typed there. CHAT_PASSWORD is the only proof of who is typing, so "
            "anyone who has it can read the account of every name linked to a key."
        )
    if GW2_KEY_SECRET and len(GW2_KEY_SECRET) < _GW2_KEY_SECRET_MIN_CHARS:
        log.warning(
            "GW2_KEY_SECRET is %d characters long. Under %d, it can be guessed from a "
            "copy of the database, which is all it protects against; "
            "python -c \"import secrets; print(secrets.token_urlsafe(32))\" makes one.",
            len(GW2_KEY_SECRET), _GW2_KEY_SECRET_MIN_CHARS,
        )
    if GW2_KEY_SECRET:
        holders = _dotenvs_setting("GW2_KEY_SECRET")
        if holders:
            log.warning(
                "GW2_KEY_SECRET is set in %s, beside the database it protects, and "
                "often in a synced folder: a copy of one is then a copy of both. Set "
                "it in the container's or the host's environment instead.",
                " and ".join(holders),
            )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class MessageSource(Enum):
    DISCORD_TEXT = 0,
    DISCORD_TEXT_AND_IMAGE = 1,
    DISCORD_VOICE = 2,
    LOCAL = 3,
    TELEGRAM_TEXT = 4,
    TELEGRAM_VOICE = 5,
    DESKTOP_TEXT = 6,
    DESKTOP_VOICE = 7,
    # Answered in writing, and aloud after it; DISCORD_VOICE is /voice's.
    DISCORD_VOICE_NOTE = 8,
    # So is one typed in the chat of the voice channel he is in.
    DISCORD_VOICE_CHAT = 9,
    # What somebody had him do every so often (scheduler).
    SCHEDULE = 10,
