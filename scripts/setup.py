"""
Interactive setup wizard for Mister Fritz.

Run from the repo root:

    python scripts/setup.py

Stdlib-only — safe to run before `pip install`.
Idempotent: re-running skips work that's already done. The questions are
here; Ollama, the models and Discord are asked by setup_steps.py, which the
desktop app's setup runs too.

What it does:
  1. Verifies Python >= 3.12.
  2. Checks Ollama is reachable; prints install instructions if not.
  3. Asks what he thinks with, Gemma 4 or gpt-oss, and gets that ready
     with his memory's model, and llava to look at pictures with where he
     can't do that with what he thinks with (skips ones that are already).
  4. Prompts for a Discord bot token, and has Discord check it.
  5. Asks whether the bot's owner is you, or for your Discord user ID.
  6. Writes a complete .env file (backing up any existing one).
  7. Prints how to keep down the RAM Ollama holds, which is yours to do.

    python scripts/setup.py --google

does instead the owner's Google, read-only (plan 14 PR 16): the steps in
Google Cloud, its settings in .env, and the first sign-in (it needs the
brain's requirements installed).

    python scripts/setup.py --google-docs

after it, lets him put suggestions on your Google Docs when you ask (plan 30):
the sign-in of a Google account of his own, and its setting; or, once he may,
takes that away again.

    python scripts/setup.py --plex

does instead your films (plan 29): Plex Media Server fetched from Plex and
installed, if there is none, then claimed on Plex's page; him let into it;
and a library made of your folders. It needs the brain's requirements, and
his database, which his first start makes.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_EXAMPLE = REPO_ROOT / ".env.example"
# Where the brain reads it: in its home, when it has one (fritz_utils._go_home).
ENV_PATH = Path(os.environ.get("FRITZ_HOME", "").strip() or REPO_ROOT) / ".env"

MIN_PYTHON = (3, 12)
TOO_NEW = (3, 14)          # as pyproject's requires-python has it, and why

sys.path.insert(0, str(REPO_ROOT))
import setup_steps  # noqa: E402  (beside the code, not beside this script)

# ── ANSI colour helpers (no-op on Windows pre-VT or NO_COLOR) ────────────────

_NO_COLOR = bool(os.environ.get("NO_COLOR")) or not sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return text if _NO_COLOR else f"\033[{code}m{text}\033[0m"


def info(msg: str) -> None:
    print(f"{_c('36', '•')} {msg}")


def success(msg: str) -> None:
    print(f"{_c('32', '✓')} {msg}")


def warn(msg: str) -> None:
    print(f"{_c('33', '!')} {msg}")


def err(msg: str) -> None:
    print(f"{_c('31', '✗')} {msg}", file=sys.stderr)


def section(title: str) -> None:
    print()
    print(_c("1;35", f"── {title} " + "─" * max(0, 60 - len(title) - 4)))


def prompt(question: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    while True:
        try:
            raw = input(f"{_c('34', '?')} {question}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            err("Aborted.")
            sys.exit(1)
        if raw:
            return raw
        if default is not None:
            return default
        err("A value is required.")


def confirm(question: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        try:
            raw = input(f"{_c('34', '?')} {question} {suffix}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            err("Aborted.")
            sys.exit(1)
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False


# ── Step 1: Python version ───────────────────────────────────────────────────

def check_python() -> None:
    section("Checking Python version")
    actual = sys.version_info[:2]
    if actual < MIN_PYTHON:
        err(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required, "
            f"you have {actual[0]}.{actual[1]}. "
            f"Install {MIN_PYTHON[0]}.{MIN_PYTHON[1]}, or one after it but before {TOO_NEW[0]}.{TOO_NEW[1]}, "
            "from https://www.python.org/downloads/ (not its first button, which gives a newer one)."
        )
        sys.exit(1)
    if actual >= TOO_NEW:
        # This needs nothing of what is pinned, and serves the Docker image
        # too, which has a Python of its own.
        warn(f"Python {actual[0]}.{actual[1]} runs this, but not him yet: some of the packages he is pinned to have "
             f"nothing for {TOO_NEW[0]}.{TOO_NEW[1]} or later. Make his environment with 3.12 or 3.13.")
        return
    success(f"Python {actual[0]}.{actual[1]} OK")


# ── Step 2: Ollama health ────────────────────────────────────────────────────

OLLAMA_INSTALL_HINTS = {
    "Windows": "Download from https://ollama.com/download/windows",
    "Darwin":  "brew install ollama  (or https://ollama.com/download/mac)",
    "Linux":   "curl -fsSL https://ollama.com/install.sh | sh",
}


def check_ollama(host: str) -> list[dict]:
    """His models, as setup_steps.ollama has them."""
    section("Checking Ollama")
    try:
        found = setup_steps.ollama(host)
        success(f"Ollama {found['version']} is reachable")
        return found["models"]
    except setup_steps.Failed as e:
        err(e.say)

    hint = OLLAMA_INSTALL_HINTS.get(platform.system(), "https://ollama.com/download")
    print()
    print(f"  Install Ollama: {_c('1', hint)}")
    print("  Then start the service (usually auto-starts on macOS/Windows;")
    print("  on Linux run `ollama serve`) and re-run this script.")
    sys.exit(1)


def mind_the_environment(host: str) -> None:
    """Say so where this PC's own OLLAMA_HOST isn't the one that is written:
    he goes by that one, and it is set for Ollama more often than for him."""
    said = os.environ.get("OLLAMA_HOST", "").strip()
    try:
        if not said or setup_steps.address(said) == setup_steps.address(host):
            return
    except setup_steps.Failed:
        pass
    warn(f"OLLAMA_HOST is {said} in this PC's environment, which goes before .env: "
         f"he will look for Ollama there, not at {host}, until it is taken out.")


# ── Step 3: model setup ──────────────────────────────────────────────────────

def _show_download(progress: dict) -> None:
    """A download, counted on one line of a terminal; nothing in a log."""
    if progress["doing"] == "downloading" and sys.stdout.isatty():
        done, total = progress["done"], progress["total"]
        print(f"\r  {done / 1e9:.1f} of {total / 1e9:.1f} GB ({done * 100 // total}%)   ", end="", flush=True)
    elif progress["doing"] == "checking" and sys.stdout.isatty():
        print("\n  checking what was downloaded …")


def _hearing_ctrl_c(step, *args) -> None:
    """Run a long step on a thread of its own. On Windows, Ctrl+C doesn't
    interrupt a wait for the network, and Ollama can say nothing for minutes
    while it checks a large file."""
    failed = []

    def run() -> None:
        try:
            step(*args)
        except Exception as e:
            failed.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.2)
    if failed:
        raise failed[0]


THINKING, FAST, VISION = "THINKING_OLLAMA_MODEL", "FAST_OLLAMA_MODEL", "VISION_MODEL"
GEMMA, GPT_OSS = "gemma4-fritz", "gpt-oss"
# What his memories are found by: he needs it whatever he thinks with.
MEMORY = "mxbai-embed-large"


def _to_fetch(models: list[dict], name: str) -> str:
    size = next((m["download"] for m in models if m["name"] == name), 0)
    return f"{size / 1e9:.0f} GB to download" if size else "here already"


def _named(existing: dict[str, str], setting: str) -> str:
    """The model .env has for `setting`, by its plain name: people write it
    as `ollama list` does, with :latest."""
    return value_of(existing, setting).removesuffix(":latest")


def choose_models(existing: dict[str, str], models: list[dict]) -> tuple[str, str]:
    """What he thinks with, and is quick with: Gemma 4 for both, or
    gpt-oss for both if they would rather. A choice .env has already is
    kept as it is, a fast model of its own with it."""
    section("What he thinks with")
    thinking, fast = _named(existing, THINKING), _named(existing, FAST)
    if thinking not in ("", GEMMA, GPT_OSS) and confirm(f"Keep thinking with {thinking}, as .env says?"):
        return thinking, fast or thinking
    info(f"He thinks with Gemma 4 ({_to_fetch(models, GEMMA)}): it answered sooner than gpt-oss, "
         "and chose the right tool more often, when the two were compared.")
    chosen = GPT_OSS if confirm(f"Use gpt-oss instead ({_to_fetch(models, GPT_OSS)})?",
                                default=(thinking or fast) == GPT_OSS) else GEMMA
    return (chosen, fast) if chosen == thinking and fast else (chosen, chosen)


def choose_eyes(existing: dict[str, str], thinking: str) -> str:
    """VISION_MODEL: what .env has, or blank, for what goes with what he
    thinks with (setup_steps.eyes_for). The llava this wrote down for
    everybody before Gemma 4 did it is asked about, where Gemma 4 can."""
    named = _named(existing, VISION)
    if named == setup_steps.EYES and setup_steps.is_gemma4(thinking) and confirm(
            "Look at pictures with Gemma 4 too, not llava? It read far more of them right when the two were compared."):
        return ""
    return named


def mind_their_own(host: str, thinking: str, fast: str) -> None:
    """See to the models .env names that are none of setup's: whether they
    are there, and whether what he thinks with has his context, which one
    pulled by hand hasn't. What is quick gets small jobs, and needs none."""
    for name in dict.fromkeys((thinking, fast)):
        if name in setup_steps.MODELS:
            continue
        try:
            if setup_steps.context(name, host) is not None or name != thinking:
                continue
            warn(f"{name} has no context set on it, and Ollama gives one of those as little as 4,096 tokens: "
                 "less than his instructions and tools alone.")
            if confirm(f"Set his {setup_steps.CONTEXT:,} on it? It takes more of the graphics card then, "
                       "whatever uses it."):
                setup_steps.set_context(name, host)
                success(f"{name} has his context")
        except setup_steps.Failed as e:
            warn(e.say)


def ensure_models(host: str, models: list[dict]) -> None:
    section("Setting up models")
    for i, model in enumerate(models):
        name, size = model["name"], model["download"]
        if model["ready"]:
            success(f"{name} is ready already")
            continue
        info(f"Getting {name} ready" + (f": {size / 1e9:.1f} GB to download (this takes a while) …" if size else " …"))
        try:
            _hearing_ctrl_c(setup_steps.models, [name], host, _show_download, sum(m["download"] for m in models[i + 1:]))
            success(f"{name} is ready")
        except KeyboardInterrupt:
            print()
            err("Stopped. Run this again to go on from here, before Ollama restarts if you can.")
            sys.exit(1)
        except setup_steps.Failed as e:
            err(e.say)
            if not confirm("Continue with the rest of the setup anyway?", default=False):
                sys.exit(1)
            if e.why == "no_room":      # which was looked for for them all
                return


# ── Step 4: the Discord bot ──────────────────────────────────────────────────

def gather_discord(existing: str | None) -> tuple[str, dict | None]:
    """The bot's token, and what Discord says of the bot: None for a token
    kept without Discord having been reached."""
    section("Discord bot token")
    print("  Create a bot at https://discord.com/developers/applications")
    print("  Bot → Reset Token → copy.")
    print()

    token = None
    if existing and confirm("Existing DISCORD_BOT_TOKEN found in .env. Keep it?", default=True):
        token = existing
    while True:
        token = token or prompt("Paste your Discord bot token")
        info("Asking Discord …")
        try:
            bot = setup_steps.discord(token)
            success(f"The token is good: the bot is {bot['bot']}")
            if bot.get("public"):
                warn("Anyone can add this bot to a server of theirs, and use him there: its Public Bot is on.")
                print("  To keep that to yourself, turn it off on the bot's page: Bot > Public Bot, then Save.")
            return token, bot
        except setup_steps.Failed as e:
            err(e.say)
            # Only Discord itself can say a token is wrong: one that couldn't
            # be checked may be kept, above all one that worked until now.
            if e.why == "no_discord" and confirm("Keep this token without a check?", default=token == existing):
                return token, None
            token = None


# ── Step 5: ROOT_USER ────────────────────────────────────────────────────────

def gather_root_user(existing: str | None, owner: dict | None = None) -> str:
    """`owner` is whose bot Discord says it is."""
    section("Bot owner (ROOT_USER)")
    if not existing and owner and confirm(f"Discord says the bot is {owner['name']}'s. Is that you?", default=True):
        return f"discord-{owner['id']}"
    print("  This is your numeric Discord user ID, not your username.")
    print("  Enable Developer Mode in Discord, then right-click your name")
    print("  and choose 'Copy User ID'.")
    print("  What only you may do goes by it: /workspace set, your documents, Google.")
    print()
    print("  A username works too, but only while ADMIN_LEGACY_NAME_MATCH=true —")
    print("  and then anyone who takes your username takes your admin rights.")
    if existing:
        if confirm(f"Keep existing ROOT_USER='{existing}'?", default=True):
            return existing
    raw = prompt("Your Discord user ID")
    # Offer the canonical form rather than silently rewriting what they typed:
    # a username may be exactly what they meant on a pre-migration install.
    if raw.isdigit():
        return f"discord-{raw}"
    return raw


# ── Step 6: write .env ───────────────────────────────────────────────────────

def parse_env(path: Path) -> dict[str, str]:
    """Minimal .env parser — KEY=VALUE per line, ignores comments and blanks.
    Each value as it is written there, to be written back so: value_of has
    what it says."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # As a shell would have it, and the brain takes it too.
        out[re.sub(r"^export\s+", "", key.strip())] = value.strip()
    return out


def value_of(existing: dict[str, str], setting: str) -> str:
    """What .env has `setting` be, as the brain reads it (python-dotenv):
    without its quotes, or a comment after it."""
    value = existing.get(setting, "")
    quoted = re.match(r"""(["'])(.*?)\1\s*(#.*)?$""", value)
    return quoted[2] if quoted else re.sub(r"(^|\s+)#.*", "", value).rstrip()


def as_written(value: str) -> str:
    """`value` as .env is to have it, so that it is read back whole: a # in it
    would begin a comment, and quotes around it would go."""
    if not re.search(r"""(^|\s)#|^["']""", value):
        return value
    mark = '"' if "'" in value else "'"
    return f"{mark}{value}{mark}"


def write_env(values: dict[str, str]) -> None:
    section("Writing .env")
    if not ENV_EXAMPLE.exists():
        err(f"Cannot find {ENV_EXAMPLE}. Are you running from the repo root?")
        sys.exit(1)

    if ENV_PATH.exists():
        backup = ENV_PATH.with_name(f".env.bak.{int(time.time())}")
        info(f"Backing up existing .env to {backup.name}")
        shutil.copy2(ENV_PATH, backup)

    # Start from .env.example, then overwrite the keys we collected.
    template = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    written_keys: set[str] = set()
    out_lines: list[str] = []
    for line in template:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0]
            if key in values:
                out_lines.append(f"{key}={values[key]}")
                written_keys.add(key)
                continue
        out_lines.append(line)

    # Append any values that weren't in the template (defensive — shouldn't happen).
    extras = [(k, v) for k, v in values.items() if k not in written_keys]
    if extras:
        out_lines.append("")
        out_lines.append("# ----- Added by setup.py -----")
        for k, v in extras:
            out_lines.append(f"{k}={v}")

    ENV_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    success(f"Wrote {ENV_PATH}")


# ── Step 7: CUDA hint (informational only) ───────────────────────────────────

def cuda_hint() -> None:
    section("GPU detection")
    try:
        import torch  # type: ignore
    except ImportError:
        # Expected on a core install: torch lives in the [image] and [voice]
        # extras, not the core set. Not a problem unless you want those.
        info("PyTorch is not installed — the core set is deliberately torch-free.")
        info('Only needed for /gen, and for /voice with XTTS: pip install -c requirements.txt -e ".[image,voice]"')
        return
    if torch.cuda.is_available():
        success(f"CUDA available — device: {torch.cuda.get_device_name(0)}")
    else:
        warn("CUDA not available. Image generation and TTS will fall back to CPU (slow).")


# ── Step 8: Ollama's memory (informational only) ─────────────────────────────

def memory_hint(host: str) -> None:
    """The two settings that cap the RAM Ollama holds for old prompts, as this
    system takes them. Not set here: they are for all that Ollama runs."""
    if not setup_steps.on_this_pc(host):
        return  # What is set here wouldn't reach it.
    section("Ollama's memory (optional)")
    system = platform.system()
    # Only on Windows does this script see what Ollama is given: elsewhere it
    # is in the service's own settings, or launchd's.
    wanted = {name: value for name, value in setup_steps.OLLAMA_MEMORY.items()
              if system != "Windows" or not os.environ.get(name)}
    if not wanted:
        success("The two settings that keep it down are there already.")
        return
    info("Ollama keeps old prompts in the PC's RAM. Over the same ten messages Gemma 4 held")
    print("  up to 9.2 GiB of it, and 5.6 with these set, and was as quick. They are for")
    print("  everything you run with Ollama, not only Fritz:")
    print()
    if system == "Linux":
        print("    sudo systemctl edit ollama       and in it, under [Service]:")
        for name, value in wanted.items():
            print(f'      Environment="{name}={value}"')
        print("    sudo systemctl restart ollama")
        return
    for name, value in wanted.items():
        print(f"    setx {name} {value}" if system == "Windows" else f"    launchctl setenv {name} {value}")
    print()
    print("  Then quit Ollama, by its icon near the clock, and start it again.")
    if system == "Darwin":
        print("  A Mac forgets them as it restarts.")


# ── Main flow ────────────────────────────────────────────────────────────────

# ── --google: the owner's Google, read-only (plan 14 PR 16) ─────────────────

GOOGLE_STEPS = (
    "In Google Cloud (https://console.cloud.google.com), in a project of your own:",
    "  1. APIs & Services > Library: enable the Gmail, Google Calendar and Google Drive APIs,",
    "     and the Google Docs API if he is to go through your docs.",
    "  2. OAuth consent screen: External, with the scopes gmail.readonly, calendar.readonly",
    "     and drive.readonly.",
    "  3. Its Publishing status: In production. Left in Testing, Google's sign-in lasts",
    "     7 days and Fritz's Google stops each week. (An unverified-app warning at sign-in",
    "     is expected for an app of your own.)",
    "  4. Credentials > Create credentials > OAuth client ID, of type Desktop app.",
)
# The settings the sign-in needs, and what each is asked as.
GOOGLE_SETTINGS = (
    ("GOOGLE_USER_EMAIL", "Your Google address"),
    ("GOOGLE_OAUTH_CLIENT_ID", "The Desktop app client's ID"),
    ("GOOGLE_OAUTH_CLIENT_SECRET", "The Desktop app client's secret"),
)


def gather_google_settings(existing: dict[str, str]) -> dict[str, str]:
    """GOOGLE_SETTINGS, each kept from .env or asked for (none echoed back)."""
    values = {}
    for name, question in GOOGLE_SETTINGS:
        if (kept := value_of(existing, name)) and confirm(f"{name} is in .env. Keep it?", default=True):
            values[name] = kept
        else:
            values[name] = prompt(question)
    return values


def google_setup() -> None:
    """The steps in Google Cloud, the settings in .env, and the first
    sign-in, at this computer's browser (google_mcp.sign_in)."""
    section("Google, read-only")
    for line in GOOGLE_STEPS:
        print(line)
    print()
    if not confirm("Is its publishing status In production?", default=False):
        warn("Left in Testing, the sign-in lasts 7 days. Set it to In production, then run this again.")
        if not confirm("Sign in anyway?", default=False):
            return
    existing = parse_env(ENV_PATH)
    values = gather_google_settings(existing)
    on = confirm("Turn Fritz's Google on (GOOGLE_MCP_ENABLED)?", default=True)
    write_env({**existing, **values, "GOOGLE_MCP_ENABLED": "true" if on else "false"})
    # The brain's settings are read from the environment before .env.
    os.environ.update(values)
    import google_mcp

    section("Signing in")
    info("A browser opens on Google's consent page (or open the link below). Sign in, tick every box")
    info("it shows (Gmail, Drive, Calendar: what isn't ticked, he can't read), allow it, and come back:")
    info(f"this waits {google_mcp.SIGN_IN_WAIT_S / 60:.0f} minutes for it.")
    if google_mcp.sign_in(say=print):
        success(f"Signed in. Fritz's tokens are in {google_mcp.credentials_dir()}.")
        if left_out := google_mcp.left_out():
            warn(f"You didn't allow him: {', '.join(left_out)}. To change that, run this again and tick every box.")
        if on:
            info("Restart the brain for his Google tools.")
        info("To have him put suggestions on your Google Docs as well: python scripts/setup.py --google-docs")
    else:
        err("Not signed in: no new tokens were kept (the settings above are in .env). "
            "Run `python scripts/setup.py --google` again.")


# ── --google-docs: suggestions on the owner's docs (plan 30) ─────────────────

def google_docs_setup() -> None:
    """Whether he may put suggestions on their docs: a sign-in to a Google
    account of his own (google_docs_key.sign_in) and GOOGLE_DOCS_SUGGEST, or
    both gone again."""
    section("Suggestions on your Google Docs")
    import google_docs_key
    import google_mcp

    def set_to(value: str) -> None:
        # Read now: it may have been changed while Google's page was open.
        write_env({**parse_env(ENV_PATH), "GOOGLE_DOCS_SUGGEST": value})

    if (key := google_mcp.docs_key()) or google_docs_key.there():
        on = value_of(parse_env(ENV_PATH), "GOOGLE_DOCS_SUGGEST").lower() in ("1", "true", "yes")
        info(f"He may put suggestions on the docs you share with {key['account']} already." if key and on else
             f"There is a key to {key['account'] if key else 'a Google account'} here, which he isn't using.")
        if confirm("Take that away again?", default=False):
            set_to("false")
            try:
                _, taken_back = google_docs_key.forget()
            except OSError:
                err(f"His key couldn't be deleted: {google_mcp.docs_key_file()}")
                info("He won't use it once the brain is restarted. Run this again to delete it.")
                return
            success("His key is deleted here, and Google has taken it back. Restart the brain." if taken_back else
                    "His key is deleted here. Restart the brain.")
            if not taken_back:
                info("Google didn't say that it has taken it back. It can be done in his account, at myaccount.google.com/connections.")
            info("What he has put on your docs stays there: you can delete it in each doc.")
            return
        if not confirm("Sign him in anew?", default=False):
            return
    info("When you ask, he puts what he would change on the doc as suggestions, each with its reason, and")
    info("remarks as comments. Nothing of the doc changes until you accept one.")
    info("They stand there under the name of a Google account of his own, so that they can be told from yours:")
    info("  1. Make him one, at accounts.google.com/signup, with the name you want on his suggestions. You keep")
    info("     its password: he never has it.")
    info("  2. Sign in to it here, on the page this opens: choose Use another account there, and not your own.")
    info("     Google may warn that it hasn't verified the app, which is your own: Advanced, then Go to it.")
    info("  3. Share with its address each doc, or folder, that he may write on: Share, and then Editor.")
    info("Google has no permission for suggestions alone: its page will say that he may see, edit, create and")
    info("delete all Google Docs of that account, which are the ones you share with it. That he makes suggestions")
    info("and comments and nothing else is his own code's doing.")
    if not confirm("Is his account made? Then this opens Google's page", default=True):
        return
    info(f"This waits {google_mcp.SIGN_IN_WAIT_S / 60:.0f} minutes for you. Ctrl+C stops it.")
    signed_in: list[bool] = []
    try:
        _hearing_ctrl_c(lambda: signed_in.append(google_docs_key.sign_in(say=print)))
    except KeyboardInterrupt:
        print()
        err("Stopped. Run this again to sign him in.")
        return
    if signed_in == [True]:
        set_to("true")
        success(f"Signed in as {google_mcp.docs_key()['account']}. Restart the brain.")
        info("Share a doc with that address as an Editor, and tell him: \"put your suggestions on\", with its link.")
    elif google_mcp.docs_key():
        err("Nothing was changed.")
    else:
        err("He may not write on your docs yet.")


# ── --plex: the owner's films (plan 29, C3) ──────────────────────────────────

PLEX_HERE = "http://127.0.0.1:32400"
PLEX_LISTING = "https://plex.tv/api/downloads/5.json"
PLEX_PAGE = "https://www.plex.tv/media-server-downloads/"
PLEX_KEY = r"Software\Plex, Inc.\Plex Media Server"
PLEX_COMES = (
    "With it come a start with Windows, a service that updates it, and firewall rules that",
    "let the other devices of any network you are on reach it. Its remote access is switched",
    "off here, so that nobody reaches it from outside, unless you had Plex on this PC before:",
    "then that stays as you had it. Removing Fritz leaves Plex; Windows' list of installed apps",
    "takes it away.",
)
PLEX_WAIT_S = 3
# How long it is waited for: to answer, and then for its owner on Plex's page.
PLEX_STARTS_S, PLEX_CLAIM_S = 150, 15 * 60


def _plex_get(url: str, timeout: float = 30):
    return urllib.request.urlopen(urllib.request.Request(  # noqa: S310 (https, or the owner's own server)
        url, headers={"Accept": "application/json", "User-Agent": "plex-fetch/1"}), timeout=timeout)


def plex_claimed(url: str) -> bool | None:
    """Whether the Plex server at `url` has an owner; None while there is no
    answer, as while it starts."""
    try:
        with _plex_get(f"{url}/identity", timeout=4) as answer:
            said = json.loads(answer.read(20_000))["MediaContainer"]
            return said["claimed"] in (True, 1, "1") if said["machineIdentifier"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _plex_until(url: str, claimed: bool, most: float) -> bool:
    """Wait until it answers, or until it has an owner."""
    until = time.monotonic() + most
    while time.monotonic() < until:
        now = plex_claimed(url)
        if now or (now is False and not claimed):
            return True
        time.sleep(PLEX_WAIT_S)
    return False


def plex_newest() -> tuple[str, str, str]:
    """The version Plex lists for this PC, where it is, and its SHA-1."""
    with _plex_get(PLEX_LISTING) as answer:
        listed = json.loads(answer.read(2_000_000))["computer"]["Windows"]
    one = next(r for r in listed["releases"] if r["build"] == "windows-x86_64")
    if not re.match(r"https://[a-z0-9.-]+\.plex\.tv/", one["url"]) or not re.fullmatch(r"[0-9a-f]{40}", one["checksum"].lower()):
        raise ValueError("the listing names no installer of Plex's")
    return listed["version"].split("-")[0], one["url"], one["checksum"].lower()


def _plex_program() -> Path | None:
    """The server's program, if it is installed on this PC."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, PLEX_KEY) as key:
            program = Path(winreg.QueryValueEx(key, "InstallFolder")[0]) / "Plex Media Server.exe"
    except OSError:
        return None
    return program if program.is_file() else None


def _keep_plex_in() -> None:
    """Its remote access and Plex's relay off, before it first starts: unless
    it has had an owner, or somebody chose already."""
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, PLEX_KEY) as key:
        def is_there(name: str) -> bool:
            try:
                winreg.QueryValueEx(key, name)
                return True
            except OSError:
                return False
        if is_there("PlexOnlineToken"):
            return
        for name in ("PublishServerOnPlexOnlineKey", "RelayEnabled"):
            if not is_there(name):
                winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, 0)


def signed_by_plex(file: Path) -> bool:
    """Whether Windows finds `file` whole and signed by Plex. Plex lists only
    a SHA-1 for it, which is weak."""
    windows = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    # A newer PowerShell's modules, which this one would trip over, left out.
    env = {name: value for name, value in os.environ.items() if name.upper() != "PSMODULEPATH"}
    said = subprocess.run(
        [str(windows), "-NoProfile", "-NonInteractive", "-Command",
         "$s = Get-AuthenticodeSignature -LiteralPath $env:FRITZ_SIGNED; if ($s.Status -eq 'Valid') { $s.SignerCertificate.Subject }"],
        env={**env, "FRITZ_SIGNED": str(file)}, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    return re.search(r'(^|, )O="Plex, Inc\."(,|$)', said.stdout.strip()) is not None


@contextlib.contextmanager
def held(file: Path):
    """`file` as it is: until this ends nobody can write to it, or put
    another in its place."""
    import ctypes
    from ctypes import wintypes
    windows = ctypes.WinDLL("kernel32", use_last_error=True)
    windows.CreateFileW.restype = wintypes.HANDLE
    windows.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    windows.CloseHandle.argtypes = (wintypes.HANDLE,)
    # GENERIC_READ, FILE_SHARE_READ alone, OPEN_EXISTING.
    handle = windows.CreateFileW(str(file), 0x80000000, 1, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        windows.CloseHandle(handle)


def is_plexs(file: Path, sha1: str) -> bool:
    """Whether it is what Plex lists, and signed by Plex."""
    with file.open("rb") as whole:
        hashed = hashlib.file_digest(whole, lambda: hashlib.sha1(usedforsecurity=False)).hexdigest()
    return hashed == sha1 and signed_by_plex(file)


def _fetch_plex(url: str, to: Path) -> None:
    got = 0
    with _plex_get(url, timeout=60) as answer, to.open("wb") as out:
        size = int(answer.headers.get("Content-Length") or 0)
        while piece := answer.read(1 << 20):
            got += len(piece)
            out.write(piece)
            print(f"\r  {got / 1e6:.0f}{f' of {size / 1e6:.0f}' if size else ''} MB", end="", flush=True)
    print()


def install_plex() -> bool:
    """Plex Media Server on this PC, started: whether it is there to wait for."""
    if program := _plex_program():
        info("Plex Media Server is installed, and doesn't answer: starting it.")
        _keep_plex_in()
        subprocess.Popen([str(program)], cwd=program.parent)
        return True
    try:
        version, url, sha1 = plex_newest()
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        err(f"Plex didn't say what it has. Its page: {PLEX_PAGE}")
        return False
    print(f"There is no Plex Media Server here. Plex has version {version}, free, about 100 MB.")
    for line in PLEX_COMES:
        print(line)
    if not confirm("Fetch it from Plex and install it?", default=True):
        return False
    with tempfile.TemporaryDirectory(prefix="fritz-plex-") as folder:
        setup = Path(folder, "plex-setup.exe")
        try:
            _fetch_plex(url, setup)
            with held(setup):
                if not is_plexs(setup, sha1):
                    err("What came isn't what Plex lists, or isn't signed by Plex, so it wasn't run.")
                    return False
                _keep_plex_in()
                info("Windows asks whether it may change this PC: say yes there.")
                ended = subprocess.run([str(setup), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]).returncode
        except (OSError, subprocess.TimeoutExpired) as e:
            err(f"It couldn't be fetched and run ({type(e).__name__}). Run this again, or have it from {PLEX_PAGE}")
            return False
    if ended:
        # Inno Setup's 2 is "cancelled before it began", as no to Windows is.
        err("Windows wasn't told yes, so nothing was installed." if ended == 2 else
            f"Its installer ended with {ended}. To run it by hand: {PLEX_PAGE}")
        return False
    return True


def plex_setup() -> None:
    """The server, claimed; the setting in .env; him let in; the libraries."""
    section("Plex: your films and shows")
    existing = parse_env(ENV_PATH)
    url = value_of(existing, "PLEX_URL").rstrip("/") or PLEX_HERE
    if plex_claimed(url) is None:
        if url != PLEX_HERE or sys.platform != "win32":
            err(f"No Plex server answers at {url}. Start it there, or have it from {PLEX_PAGE}, and run this again.")
            return
        if not install_plex():
            return
        info("Waiting for it to answer.")
        if not _plex_until(url, claimed=False, most=PLEX_STARTS_S):
            err("It is installed, but hasn't answered yet. Give it a minute, and run this again.")
            return
    success("Plex Media Server answers.")
    if not plex_claimed(url):
        info("It belongs to nobody yet. Its page has opened in your browser: sign in there, and claim it.")
        info(f"(It opens that whenever it starts. Or open {url}/web on its own PC.) Waiting for you.")
        if not _plex_until(url, claimed=True, most=PLEX_CLAIM_S):
            err("Nobody claimed it yet. Run this again when you have.")
            return
        success("It is yours.")
    write_env({**existing, "PLEX_ENABLED": "true"})
    # The brain's settings are read from the environment before .env.
    os.environ["PLEX_ENABLED"] = "true"
    import plex_client
    import plex_desk
    import plex_keys
    from companion_protocol import PlexAsk

    section("Letting him in")
    if plex_keys.load() is None and plex_client.main(["sign-in"]) != 0:
        return
    for kind in ("films", "shows"):
        while confirm(f"Add a folder of {kind}?", default=False):
            said = plex_desk.answer(PlexAsk(ask_id="setup", action="add_library", kind=kind, folder=prompt("Its whole path")))
            (success if said.done else err)(said.text)
    print()
    info("Who may ask him, on Discord: /plex there, or Settings › Plex at your desk.")
    info("Restart the brain, and ask him for a film: /watch.")


def main() -> None:
    if not (ENV_PATH.is_absolute() and ENV_PATH.parent.is_dir()):
        err(f"FRITZ_HOME is {os.environ.get('FRITZ_HOME', '').strip()!r}: make that folder first, "
            "and give its whole path.")
        sys.exit(1)
    if "--google-docs" in sys.argv[1:]:
        google_docs_setup()
        return
    if "--google" in sys.argv[1:]:
        google_setup()
        return
    if "--plex" in sys.argv[1:]:
        plex_setup()
        return
    print(_c("1", "Mister Fritz — setup wizard"))
    print("Press Ctrl+C at any time to abort.")

    existing = parse_env(ENV_PATH)
    host = value_of(existing, "OLLAMA_HOST") or setup_steps.OLLAMA_HOST

    check_python()
    models = check_ollama(host)
    mind_the_environment(host)
    thinking, fast = choose_models(existing, models)
    eyes = choose_eyes(existing, thinking)
    needed = {thinking, fast, MEMORY, eyes or setup_steps.eyes_for(thinking)}
    mind_their_own(host, thinking, fast)
    # The smallest first: once Ollama has a model, there is a folder to look
    # for room in (setup_steps._kept_in).
    ensure_models(host, sorted((m for m in models if m["name"] in needed), key=lambda m: m["download"]))

    token, bot = gather_discord(value_of(existing, "DISCORD_BOT_TOKEN") or None)
    root_user = gather_root_user(value_of(existing, "ROOT_USER") or None, bot and bot["owner"])

    cuda_hint()
    memory_hint(host)

    write_env({
        **existing,
        **{setting: as_written(value) for setting, value in (
            ("DISCORD_BOT_TOKEN", token), ("ROOT_USER", root_user), ("OLLAMA_HOST", host),
            (THINKING, thinking), (FAST, fast), (VISION, eyes))},
    })

    section("All set")
    success("Setup complete.")
    print()
    print("  Next steps:")
    print("    1. pip install -c requirements.txt -e .   (if you haven't already)")
    print('       optional features:  the same with ".[voice]", ".[image]" or ".[ocr]" for the "."')
    print("    2. python main_discord.py")
    print()
    print("  Run /help in Discord once the bot is online to see what it can do.")


if __name__ == "__main__":
    main()
