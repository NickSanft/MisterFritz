"""Import every core module and report which ones fail.

The point is to catch a dependency that was dropped from the core set but is
still needed at import time. `pytest` alone will not catch it: the suite stubs
the heavy optional modules in tests/conftest.py, so a module can import fine
under test and still explode on a real boot.

Modules that legitimately require an optional extra are listed in OPTIONAL and
reported separately — a failure there is information, not an error.

    python scripts/check_imports.py

Exit codes:
    0  — every core module imported
    1  — at least one core module failed
"""
from __future__ import annotations

import importlib
import os
import sys
import traceback

# Import-time config validation and network/model probes are not the point of
# this check, so give the modules the minimum they need to load.
os.environ.setdefault("DISCORD_BOT_TOKEN", "check-imports-placeholder")
os.environ.setdefault("ROOT_USER", "discord-0")
os.environ.setdefault("CHAT_COOKIE_SECRET", "check-imports-placeholder")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CORE = [
    "admin_panel",
    "agent_tools",
    "bot_adapters",
    "bot_commands",
    "brain_lock",
    "bring_over",
    "cards",
    "chat_auth",
    "chroma_file",
    "cinema_line",
    "companion_api",
    "companion_bind",
    "companion_protocol",
    "companion_tts",
    "discord_almanac",
    "discord_events",
    "discord_here",
    "discord_parlour",
    "discord_plex",
    "discord_polls",
    "discord_reading",
    "discord_status",
    "discord_table",
    "discord_answers",
    "discord_turns",
    "document_engine",
    "file_tools",
    "fritz_utils",
    "google_docs",
    "gw2_achievements",
    "gw2_forge",
    "gw2_items",
    "gw2_legendary",
    "gw2_stats",
    "gw2_store",
    "gw2_tools",
    "identity_store",
    "kokoro_voice",
    "lifeline",
    "main_discord",
    "migrate_db",
    "migrate_identity",
    "mister_fritz",
    "observability",
    "ollama_recovery",
    "preflight",
    "prewarm",
    "privacy",
    "quiet_spell",
    "scheduler",
    "secret_box",
    "setup_steps",
    "speech",
    "voice_message",
    "web_page",
    "traces",
    "uploads",
    "programs",
    "workspace_search",
    "storage",
    "tokens",
    "workspace_store",
]

# module -> the extra that provides it
OPTIONAL = {
    "image_generator": "image",
    "tts": "voice",
    "stt": "voice",
    "main_telegram": "telegram",
}


def _try(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, ""
    except Exception:
        return False, traceback.format_exc(limit=3).strip().splitlines()[-1]


def main() -> int:
    failures = []
    print(f"Core modules ({len(CORE)}):")
    for name in CORE:
        ok, err = _try(name)
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + ("" if ok else f"  -- {err}"))
        if not ok:
            failures.append((name, err))

    print(f"\nOptional modules ({len(OPTIONAL)}) - a failure here is expected in a core-only install:")
    for name, extra in sorted(OPTIONAL.items()):
        ok, err = _try(name)
        status = "ok  " if ok else f"n/a  (needs [{extra}])"
        print(f"  {status}  {name}" + ("" if ok else f"  -- {err}"))

    if failures:
        print(f"\n{len(failures)} core module(s) failed to import.")
        return 1
    print(f"\nAll {len(CORE)} core modules imported cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
