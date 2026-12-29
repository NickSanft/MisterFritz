"""Shared test-environment setup.

pytest imports this file before collecting any test module, which is the only
moment early enough to matter here: the test modules import mister_fritz /
document_engine / fritz_utils at module scope (i.e. during collection, long
before any fixture body runs), and those imports have CWD-relative side
effects — fritz_utils reads its env-var config and writes .chat_cookie_secret,
mister_fritz opens SQLite databases and spawns a thread that writes
mister_fritz_diagram.png, document_engine writes its own diagram PNG and roots
a Chroma store at CHROMA_DB_PATH.

Hence everything below is a TOP-LEVEL STATEMENT, not a fixture. A fixture
would run far too late and the artifacts would land in the working tree.
"""
import atexit
import gc
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# 0. Refuse to run under a discord.py older than the one the project declares.
#
#    This machine's global Python has discord.py 2.4.0 AND pytest, so
#    `python -m pytest` from the wrong shell runs the whole suite against a
#    library that lacks MessageReferenceType — and mostly passes, because the
#    tests mock Discord. A green run that exercised the wrong library is worse
#    than a red one. The floor is read from pyproject.toml so the two cannot
#    drift apart.
# ---------------------------------------------------------------------------


def _declared_discord_floor() -> tuple[int, int]:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    for dep in deps:
        m = re.fullmatch(r"\s*discord\.py\s*>=\s*(\d+)\.(\d+).*", dep)
        if m:
            return int(m.group(1)), int(m.group(2))
    raise RuntimeError("pyproject.toml no longer declares discord.py>=X.Y; update conftest.py")


def pytest_configure(config):
    # A hook rather than a top-level statement purely for the message: an
    # exit raised while conftest is importing is reported as "ImportError
    # while loading conftest", which sends people looking for a missing module.
    # It still runs before collection, i.e. before any test module is imported.
    import discord

    floor = _declared_discord_floor()
    if tuple(discord.version_info[:2]) < floor:
        pytest.exit(
            f"discord.py {discord.__version__} is older than the {floor[0]}.{floor[1]} "
            f"that pyproject.toml requires. This interpreter is {sys.executable}; "
            f"run the suite with the project venv instead: "
            f".venv/Scripts/python.exe -m pytest",
            returncode=4,
        )


# ---------------------------------------------------------------------------
# 1. Point every CWD-relative artifact at a per-session temp directory.
#    setdefault (not assignment) so an outer environment / CI can still
#    override deliberately; individual test modules that need their own paths
#    (e.g. test_admin_panel.py) keep patching on top of these as before.
# ---------------------------------------------------------------------------

_RUNS = "fritz-tests-"
_SANDBOX = tempfile.mkdtemp(prefix=_RUNS)


def _tidy_runs_that_ended(temp: str, ours: str, unheld_s: float = 600) -> None:
    """Takes away the sandboxes in `temp` of runs that have ended: one whose
    `running` file can be removed, so no run holds it open, or that has none
    and is older than `unheld_s`. Only on Windows, where an open file can't
    be removed; elsewhere one can, and CI's machines are thrown away."""
    if os.name != "nt":
        return
    try:
        entries = list(os.scandir(temp))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(_RUNS) or entry.name == os.path.basename(ours) \
                or not entry.is_dir(follow_symlinks=False):
            continue
        try:
            os.remove(os.path.join(entry.path, "running"))
        except FileNotFoundError:
            try:
                if time.time() - entry.stat().st_mtime < unheld_s:
                    continue  # made a moment ago: about to hold its own
            except OSError:
                continue
        except OSError:
            continue  # held: a run that's on
        shutil.rmtree(entry.path, ignore_errors=True)


def _end_of_run() -> None:
    _RUNNING.close()
    gc.collect()  # closes the databases nothing holds any more
    shutil.rmtree(_SANDBOX, ignore_errors=True)


# Every folder a test makes goes in the run's sandbox, which goes with the
# run: tests' own folders, left behind by the hundred each run, once put
# some 135,000 in %TEMP%. A database still open when the run ends keeps its
# file there, so each run first takes away the sandboxes of runs that have
# ended.
_RUNNING = open(os.path.join(_SANDBOX, "running"), "w")
_tidy_runs_that_ended(tempfile.gettempdir(), _SANDBOX)
tempfile.tempdir = _SANDBOX
atexit.register(_end_of_run)

os.environ.setdefault("DB_NAME", os.path.join(_SANDBOX, "fritz.db"))
os.environ.setdefault("CHAT_DB_NAME", os.path.join(_SANDBOX, "chat_history.db"))
os.environ.setdefault("SCHEDULE_DB", os.path.join(_SANDBOX, "schedule.db"))
os.environ.setdefault("CHROMA_DB_PATH", os.path.join(_SANDBOX, "chroma_store"))
os.environ.setdefault("WORKSPACES_ROOT", os.path.join(_SANDBOX, "workspaces"))
os.environ.setdefault("DOC_FOLDER", os.path.join(_SANDBOX, "input"))
# observability reads this at import and appends to it from /forget, /export,
# the file tools and the chat login path. Unset, every test run wrote into the
# REAL ./audit.log — which is how that file reached 600 KB of "_test_root_user_"
# exec events and test logins, and why its size said nothing about real use.
os.environ.setdefault("AUDIT_LOG_PATH", os.path.join(_SANDBOX, "audit.log"))
# Stops fritz_utils writing .chat_cookie_secret into the CWD at import time.
os.environ.setdefault("CHAT_COOKIE_SECRET", "conftest-test-cookie-secret")
# mister_fritz and document_engine write graph-diagram PNGs to the CWD at
# import time; both honour this switch. Without it every test run dirties the
# two tracked *_diagram.png files at the repo root.
os.environ.setdefault("FRITZ_WRITE_DIAGRAMS", "0")
# Plan 14's reserved knobs, pinned to their defaults by ASSIGNMENT. Set to
# anything else, validate_config warns or refuses, and the tests asserting it
# says nothing would fail for a reason that has nothing to do with them. The
# plans tell a developer to put COMPANION_ENABLED=true and friends in .env,
# which fritz_utils loads at import, so neither that nor the shell may decide.
# COMPANION_TOKEN gets "", which it reads as unset: removing it instead would let
# load_dotenv, which only fills names that are missing, supply one from .env.
for _name, _default in (("COMPANION_ENABLED", "false"), ("COMPANION_TOKEN", ""),
                        # Never the voice this PC may have fetched, which a
                        # test would load and speak with.
                        ("VOICE_ENGINE", "kokoro"), ("KOKORO_DIR", os.path.join(_SANDBOX, "no-voice")),
                        ("KOKORO_VOICE", "bm_george"), ("DISCORD_VOICE_REPLIES", "true"),
                        ("DISCORD_FILE_MAX_MB", "25"), ("DISCORD_RECORDING_MAX_MIN", "10"),
                        ("COMPANION_BIND", "127.0.0.1"), ("COMPANION_MAX_CLIENTS", "2"),
                        ("COMPANION_TTS", "local"), ("GOOGLE_MCP_ENABLED", "false"), ("GOOGLE_WEB_ENABLED", "false"),
                        # PR 14's: the zone fixed rather than the host's, and
                        # the weather at its default place (never fetched in
                        # a test: widgets' fetch is replaced wherever it runs).
                        ("SCHEDULE_TIMEZONE", "UTC"), ("WEATHER_LATITUDE", "35.85"),
                        ("WEATHER_LONGITUDE", "-86.39"), ("WEATHER_UNIT", "fahrenheit"),
                        # Plan 15's. GW2_KEY_SECRET gets "", read as unset,
                        # for COMPANION_TOKEN's reason.
                        ("GW2_ENABLED", "false"), ("GW2_KEY_SECRET", ""),
                        ("GW2_IN_PUBLIC", "false"), ("GW2_WEB_ENABLED", "false"),
                        # Plan 29's: an address nobody answers at, so that a
                        # test never finds a real server on this PC.
                        ("PLEX_ENABLED", "false"), ("PLEX_URL", "http://127.0.0.1:9"),
                        ("CINEMA_ADDRESS", ""), ("CINEMA_WORD", "")):
    os.environ[_name] = _default
# Read as fritz_utils is imported, and it moves the whole process: a developer
# who has one set would run the suite in their own Fritz's folder. Removed,
# as .env can't supply it. The other would stop what a test starts.
os.environ.pop("FRITZ_HOME", None)
os.environ["FRITZ_STOP_WITH_STDIN"] = "false"
# IDENTITY_LINKS likewise, and for a second reason: a link is not only words
# validate_config may warn about. The owner's real one (their desk linked to
# themselves, say) would make every test's desk somebody else.
os.environ["IDENTITY_LINKS"] = ""

# ---------------------------------------------------------------------------
# 2. Heavy-module stubs, hoisted from the per-file preambles that used to be
#    duplicated across six test modules. They must exist before any test
#    module imports mister_fritz / agent_tools / bot_commands / main_discord.
#
#    ddgs performs network-capable init; image_generator imports the
#    torch/diffusers stack; tts imports torch + Coqui; document_engine drags
#    in the whole langchain document pipeline. A test that needs the real
#    module (tests/test_document_engine.py) evicts the MagicMock stub before
#    importing — see the isinstance check there.
# ---------------------------------------------------------------------------


def _ensure_mock(name: str) -> MagicMock:
    """Place a MagicMock in sys.modules unless the module is already present."""
    if name not in sys.modules:
        sys.modules[name] = MagicMock()
    return sys.modules[name]


_ensure_mock("ddgs")
_ensure_mock("image_generator")
_ensure_mock("tts")

# document_engine's stub needs one real attribute. admin_panel does
#     try: from document_engine import SUPPORTED_EXTENSIONS
#     except Exception: SUPPORTED_EXTENSIONS = (...)
# and that import SUCCEEDS against a MagicMock — it just yields another
# MagicMock, whose __contains__ is False for everything. The fallback never
# fires and every document upload 415s. Mirror the real value (defined at
# document_engine.py:47) so the stub is faithful for the attributes callers
# actually read.
_document_engine = _ensure_mock("document_engine")
if isinstance(_document_engine, MagicMock):
    _document_engine.SUPPORTED_EXTENSIONS = (".docx", ".pdf", ".xlsx", ".csv", ".txt", ".md")


# ---------------------------------------------------------------------------
# The Guild Wars 2 secret (secret_box) is kept in %LOCALAPPDATA%, not under a
# setting, so no environment variable above can move it. Pointed into the
# sandbox before any test runs (after collection, so importing secret_box here
# imports nothing a test module has not already), and the suite never reads or
# makes the real one.
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="session")
def _gw2_secret_in_the_sandbox():
    import secret_box
    secret_box.SECRET_PATH = os.path.join(_SANDBOX, "gw2", "gw2-secret.bin")
    yield
