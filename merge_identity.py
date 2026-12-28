"""
One-time move: what Fritz keeps under an alias, into the identity it is linked to.

IDENTITY_LINKS makes one identity another's alias (alias=primary). From the
next start every surface the alias speaks on reads and writes as the primary,
and what Fritz kept under the alias before the link stays where it was: read
by no surface. /export from that surface still shows only what it matches
by the id as typed (the relay's messages, a Guild Wars 2 key), not the
memories, the profile or the conversation, which are filed under the
primary from then on. A /forget all run from a linked Discord account
removes those too (privacy._reached_by); a desk or a web login has no
/forget of its own. This moves it, for an identity that was used before it
was linked (a Discord account linked to the identity a desk already uses,
say).

Add the link first, stop Fritz, then:

    # 1. What there is, and what would happen. Nothing of yours is changed
    #    (opening the memory store may tidy its own files).
    python merge_identity.py discord-123456789

    # 2. Do it, after copying fritz.db and the memory store into a new folder
    #    (outside Fritz's folder and any synced one).
    python merge_identity.py discord-123456789 --apply --backup <new folder>

What moves, and how:

    memories      Chroma: each memory's namespace, in place, so nothing is
                  embedded again and Ollama need not run. The profile is
                  renamed, or merged into the primary's when it has one.
    conversations The alias's threads (alias, alias#<channel>) take the
                  primary's name with the same suffix. A thread never lands on
                  one that holds a conversation: the alias's is kept beside it,
                  at <primary>#was-<alias>, which /forget and /export reach and
                  no surface reads. --alias-conversation-live does the
                  opposite: the primary's goes aside, to
                  <thread>#before-<alias>, and the alias's carries on.
    relay blocks  The blocks the alias placed. Blocks others placed on the
                  alias stay: the relay resolves both ends.
    relayed       The relay's resolved sender and recipient columns, every row.
                  The account columns (what was typed and shown) stay; a row
                  older than them is given the alias as its account, which is
                  what it was.
    GW2 key       gw2_store.move: opened for the alias, sealed for the
                  primary. When both have a key, --gw2-keep says which stays.
                  One no secret here opens is left, and said; with no secret
                  loading at all, the run is refused. The goal saved beside
                  it goes with it (the kept key's, when both have one).
    reminders     The one-off ones still to come, set at a desk or on Discord:
                  they'd come all the same, but he could neither list nor
                  cancel them.
    store         The unused key-value table, as migrate_identity does.

Left as they are: schedules made with /schedule add and the Discord
workspace (keyed by the Discord id on purpose: those commands use it as
typed; both are said), a deck of cards, the tries at the day's lock,
what was said in a game that is still on and a place on the lists of who
may ask for films (which use it too),
display names (written again on every message), and audit.log, which gets a
line of its own for the key.

Every step is idempotent, so a run that stopped part way is finished by
running it again. Exit codes: 0 done or nothing to do, 1 an error, 2 refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field

# Where the command was run from: a relative --backup is a folder there.
_STARTED_IN = os.getcwd()
_HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    # Before fritz_utils, as gw2_store's host command: fritz.db, the memory
    # store and audit.log are relative to the brain's folder. With FRITZ_HOME
    # set, fritz_utils then moves there.
    os.chdir(_HERE)

import fritz_utils  # noqa: E402
from fritz_utils import is_canonical_user_id, refuse_stored_embedders, resolve_identity  # noqa: E402

CHROMA_COLLECTION = "langchain_store"
PARKED = "#was-"        # <primary>#was-<alias>: the alias's thread, kept aside
SET_ASIDE = "#before-"  # <thread>#before-<alias>: the primary's, with --alias-conversation-live
# agent_tools._RELATIONSHIP_LEVELS, duplicated so this tool needs no agent to
# run; a test holds the two together.
_RELATIONSHIP_LEVELS = ((25, "trusted"), (10, "familiar"), (3, "acquaintance"), (0, "stranger"))
_THREAD_TABLES = ("checkpoints", "writes")
_ONE_OFF = "schedule_expr LIKE 'once %'"      # a reminder that comes once (scheduler._ONCE)
# Ids in one chromadb call: each is an SQLite variable inside it, and
# get_max_batch_size can be above SQLite's limit of 32,766.
_CHROMA_BATCH = 1000
MERGED_FROM = "merged_from"   # on a profile: which of an alias's it holds (_merged_token)


class Refused(RuntimeError):
    """Nothing was written: the reason is the message."""


class PartWay(Refused):
    """Stopped after some of it moved: the message says what did, and that
    running again finishes it."""


@dataclass
class Plan:
    """What a run would do, in counts. Nothing in it is a memory, a message
    or a key."""

    alias: str
    primary: str
    threads: list[tuple[str, str, int]] = field(default_factory=list)     # (from, to, rows)
    set_aside: list[tuple[str, str, int]] = field(default_factory=list)   # the primary's, moved aside
    blocks: int = 0
    blocks_held: int = 0                # the primary has the same block already
    self_blocks: int = 0
    relayed: int = 0
    relayed_left: int = 0
    store: int = 0
    memories: int = 0
    profile: str = "none"               # none | rename | merge | finish
    gw2_alias: str = "none"             # none | usable | rejected | unopenable
    gw2_primary: str = "none"
    gw2_same_account: bool | None = None
    reminders: int = 0
    schedules_left: int = 0
    workspace_left: bool = False


# ---------------------------------------------------------------------------
# Who
# ---------------------------------------------------------------------------

def linked(alias: str) -> str:
    """The identity IDENTITY_LINKS links `alias` to, or Refused."""
    problem = fritz_utils.identity_problem(alias) if is_canonical_user_id(alias) else "is not an identity"
    if problem:
        raise Refused(f"{alias!r} {problem}. Name the alias as Fritz knows it: discord-<id>, "
                      "telegram-<id>, web-<name> or desktop-<name>.")
    primary = resolve_identity(alias)
    if primary == alias:
        raise Refused(f"IDENTITY_LINKS does not link {alias}. Add {alias}=<the identity it is> to "
                      "IDENTITY_LINKS, on its one line, then run this again.")
    if not is_canonical_user_id(primary) or fritz_utils.identity_problem(primary):
        # Not said back: a line run on into the next can hold anything.
        raise Refused(f"IDENTITY_LINKS links {alias} to something that is not an identity: fix that "
                      "entry, then run this again.")
    if resolve_identity(primary) != primary:
        raise Refused(f"{alias} is linked to {primary}, which is linked on itself: link the alias "
                      "straight to its final identity.")
    onto = sorted(other for other, to in fritz_utils.IDENTITY_LINKS.items() if to == alias and other != alias)
    if onto:
        # They resolve to the alias, one hop: what they read would move away.
        raise Refused(f"{', '.join(onto)} {'is' if len(onto) == 1 else 'are'} linked to {alias}: link "
                      f"{'it' if len(onto) == 1 else 'them'} to {primary} first.")
    return primary


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

def _connect(path: str) -> sqlite3.Connection:
    """An existing database only (mode=rw), with the writes this tool says."""
    if not os.path.exists(path):
        raise Refused(f"There is no database at {os.path.abspath(path)}.")
    # as_uri() escapes it: a '#', '?' or '%' in the path would otherwise end
    # it there, and SQLite open (or make) another file.
    uri = pathlib.Path(os.path.abspath(path)).as_uri() + "?mode=rw"
    return sqlite3.connect(uri, uri=True, isolation_level=None)


def _has(conn: sqlite3.Connection, table: str, column: str | None = None) -> bool:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (table,)).fetchone() is None:
        return False
    return column is None or any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _thread_rows(conn: sqlite3.Connection, thread_id: str) -> int:
    return sum(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE thread_id = ?",  # noqa: S608
                            (thread_id,)).fetchone()[0]
               for table in _THREAD_TABLES if _has(conn, table, "thread_id"))


def _alias_threads(conn: sqlite3.Connection, alias: str) -> list[str]:
    """The alias's thread and every per-channel one under it: an exact
    prefix, as privacy's sweep, never LIKE (which folds case and reads _)."""
    found: set[str] = set()
    prefix = alias + "#"
    for table in _THREAD_TABLES:
        if _has(conn, table, "thread_id"):
            found.update(row[0] for row in conn.execute(
                f"SELECT DISTINCT thread_id FROM {table} "  # noqa: S608
                "WHERE thread_id = ? OR substr(thread_id, 1, ?) = ?", (alias, len(prefix), prefix)))
    return sorted(found)


def _plan_threads(conn: sqlite3.Connection, plan: Plan, alias_live: bool) -> None:
    for source in _alias_threads(conn, plan.alias):
        rows = _thread_rows(conn, source)
        target = plan.primary + source[len(plan.alias):]
        if _thread_rows(conn, target):
            if alias_live:
                aside = target + SET_ASIDE + plan.alias
                if _thread_rows(conn, aside):
                    raise Refused(f"{target} and {aside} both hold a conversation already; "
                                  "nothing was moved.")
                plan.set_aside.append((target, aside, _thread_rows(conn, target)))
            else:
                target = plan.primary + PARKED + plan.alias + source[len(plan.alias):]
                if _thread_rows(conn, target):
                    raise Refused(f"{target} holds a conversation already; nothing was moved.")
        plan.threads.append((source, target, rows))
    targets = [target for _, target, _ in plan.threads] + [aside for _, aside, _ in plan.set_aside]
    if len(set(targets)) != len(targets):
        raise Refused("Two of the alias's conversations would land on one; nothing was moved.")


def _rename_thread(conn: sqlite3.Connection, source: str, target: str) -> None:
    for table in _THREAD_TABLES:
        if _has(conn, table, "thread_id"):
            conn.execute(f"UPDATE {table} SET thread_id = ? WHERE thread_id = ?",  # noqa: S608
                         (target, source))


def _plan_relay(conn: sqlite3.Connection, plan: Plan) -> None:
    if _has(conn, "relay_optouts", "user_id"):
        mine = {blocked for (blocked,) in conn.execute("SELECT blocked_id FROM relay_optouts WHERE user_id = ?",
                                                        (plan.primary,))}
        for (blocked,) in conn.execute("SELECT blocked_id FROM relay_optouts WHERE user_id = ?",
                                       (plan.alias,)):
            if _blocks_self(blocked, plan):
                plan.self_blocks += 1
            elif blocked in mine:
                plan.blocks_held += 1
            else:
                plan.blocks += 1
    if _has(conn, "relay_messages", "sender_account"):
        plan.relayed = conn.execute("SELECT COUNT(*) FROM relay_messages WHERE sender_id = ? OR recipient_id = ?",
                                    (plan.alias, plan.alias)).fetchone()[0]
    elif _has(conn, "relay_messages", "sender_id"):
        plan.relayed_left += conn.execute(
            "SELECT COUNT(*) FROM relay_messages WHERE sender_id = ? OR recipient_id = ?",
            (plan.alias, plan.alias)).fetchone()[0]


def _blocks_self(blocked: str, plan: Plan) -> bool:
    """A block the alias placed on the primary (or itself), which the link
    makes a block of oneself: relay_store refuses those, so it goes."""
    return blocked in (plan.alias, plan.primary) or resolve_identity(blocked) == plan.primary


def _move_relay(conn: sqlite3.Connection, plan: Plan) -> None:
    if _has(conn, "relay_optouts", "user_id"):
        # Every column the table has (a label came later), the owner's aside.
        others = [row[1] for row in conn.execute("PRAGMA table_info(relay_optouts)") if row[1] != "user_id"]
        rows = conn.execute(f"SELECT {', '.join(others)} FROM relay_optouts WHERE user_id = ?",  # noqa: S608
                            (plan.alias,)).fetchall()
        for row in rows:
            values = dict(zip(others, row))
            if not _blocks_self(values["blocked_id"], plan):
                conn.execute(
                    f"INSERT OR IGNORE INTO relay_optouts (user_id, {', '.join(others)}) "  # noqa: S608
                    f"VALUES (?, {', '.join('?' for _ in others)})",
                    (plan.primary, *(values[c] for c in others)))
        conn.execute("DELETE FROM relay_optouts WHERE user_id = ?", (plan.alias,))
    if _has(conn, "relay_messages", "sender_account"):
        from relay_store import FORGOTTEN_SCRUBBED
        tracked = _has(conn, "relay_messages", "forgotten")
        # Which rows /forget left an account on: a block anchor keeps its
        # sender's (what its recipient is shown and blocks by), and no row
        # it touched keeps a recipient's.
        live = {"sender": f" AND forgotten != {FORGOTTEN_SCRUBBED:d}" if tracked else "",
                "recipient": " AND forgotten = 0" if tracked else ""}
        for column in ("sender", "recipient"):
            # The account columns stay what they are: they route a reply to
            # the account it came from, and a web- one has nowhere to go. A
            # row older than them is given the alias, which is the account it
            # was (it resolved to itself then), so the primary is never shown
            # in its place; never one /forget emptied.
            conn.execute(f"UPDATE relay_messages SET {column}_account = ? "  # noqa: S608
                         f"WHERE {column}_id = ? AND {column}_account IS NULL{live[column]}",
                         (plan.alias, plan.alias))
            # Every row: one left under the alias is matched by no lookup the
            # link makes (relay_store resolves the caller), so neither
            # blocked from nor forgotten.
            conn.execute(f"UPDATE relay_messages SET {column}_id = ? WHERE {column}_id = ?",  # noqa: S608
                         (plan.primary, plan.alias))


def _plan_rest(conn: sqlite3.Connection, plan: Plan) -> None:
    if _has(conn, "store", "namespace"):
        # Only the keys the primary lacks: _move_store leaves the rest.
        plan.store = conn.execute(
            "SELECT COUNT(*) FROM store AS a WHERE a.namespace = ? AND NOT EXISTS "
            "(SELECT 1 FROM store AS b WHERE b.namespace = ? AND b.key = a.key)",
            (plan.alias, plan.primary)).fetchone()[0]
    if _has(conn, "schedules", "user_id"):
        plan.reminders, plan.schedules_left = conn.execute(
            f"SELECT COALESCE(SUM({_ONE_OFF}), 0), COALESCE(SUM(NOT {_ONE_OFF}), 0) "
            "FROM schedules WHERE user_id = ?", (plan.alias,)).fetchone()
    if _has(conn, "workspaces", "user_id"):
        plan.workspace_left = conn.execute("SELECT 1 FROM workspaces WHERE user_id = ?",
                                           (plan.alias,)).fetchone() is not None


def _move_store(conn: sqlite3.Connection, plan: Plan) -> int:
    """The unused key-value table. A key the primary has too stays the alias's."""
    if not _has(conn, "store", "namespace"):
        return 0
    return conn.execute("UPDATE OR IGNORE store SET namespace = ? WHERE namespace = ?",
                        (plan.primary, plan.alias)).rowcount


def _move_reminders(conn: sqlite3.Connection, plan: Plan) -> int:
    """The one-off ones, which he keeps under whom somebody is linked to."""
    if not _has(conn, "schedules", "user_id"):
        return 0
    return conn.execute(f"UPDATE schedules SET user_id = ? WHERE user_id = ? AND {_ONE_OFF}",
                        (plan.primary, plan.alias)).rowcount


# ---------------------------------------------------------------------------
# Guild Wars 2
# ---------------------------------------------------------------------------

def _plan_gw2(plan: Plan) -> None:
    import gw2_store
    try:
        plan.gw2_alias, plan.gw2_primary, plan.gw2_same_account = gw2_store.plan_move(plan.alias, plan.primary)
    except gw2_store.NoSecret:
        raise Refused(f"{plan.alias} has a Guild Wars 2 key, and no Guild Wars 2 secret loads here, so "
                      "whether it opens cannot be told. Run this as Fritz runs: the same Windows "
                      "account, and the same Guild Wars 2 secret in his .env if he sets one. Nothing was moved.") from None


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------

def _collection(chroma_path: str):
    """The memory collection, or None when there is no store. Opened raw, so
    no embedder runs: every write below passes metadata, or a vector."""
    if not os.path.isdir(chroma_path):
        return None
    import chromadb
    client = chromadb.PersistentClient(path=chroma_path)
    try:
        collection = client.get_collection(CHROMA_COLLECTION)
    except Exception as e:   # noqa: BLE001 - chromadb's not-found type varies by version
        # Only a store without the collection is "no memories": anything
        # else, said, rather than every memory left under the alias.
        if type(e).__name__ in ("NotFoundError", "InvalidCollectionException") or "does not exist" in str(e):
            return None
        raise Refused(f"The memory store at {chroma_path} would not open ({type(e).__name__}).") from None
    refuse_stored_embedders(collection, f"the memory store at {chroma_path}")
    return collection, max(1, min(_CHROMA_BATCH, client.get_max_batch_size()))


def _plan_chroma(found, plan: Plan) -> None:
    if found is None:
        return
    collection, _ = found
    ids = collection.get(where={"namespace": plan.alias}, include=[])["ids"]
    plan.memories = len([i for i in ids if i != f"profile_{plan.alias}"])
    if f"profile_{plan.alias}" in ids:
        theirs = collection.get(ids=[f"profile_{plan.alias}"], include=["metadatas"])["metadatas"][0]
        mine = collection.get(ids=[f"profile_{plan.primary}"], include=["metadatas"])
        if not mine["ids"]:
            plan.profile = "rename"
        elif (mine["metadatas"][0] or {}).get(MERGED_FROM) == _merged_token(plan.alias, theirs):
            plan.profile = "finish"
        else:
            plan.profile = "merge"


def _merged_token(alias: str, metadata: dict | None) -> str:
    """Which profile of the alias's the primary's already holds: kept on it,
    so a run stopped between writing it and deleting the alias's never adds
    the same interactions twice when it is run again."""
    data = (metadata or {}).get("profile_data") or ""
    return f"{alias}:{hashlib.sha256(data.encode('utf-8')).hexdigest()[:16]}"


def merge_profiles(primary: dict, alias: dict) -> dict:
    """Two profiles as one: lists joined, as update_user_profile joins them;
    the primary's word kept where both have one (the bot would take the
    newer, which two profiles of one person cannot say); the interactions
    added up and the relationship level found again from them."""
    merged = dict(primary)
    for key, value in alias.items():
        if isinstance(value, list):
            mine = merged.get(key)
            joined = (mine if isinstance(mine, list) else []) + value
            merged[key] = list(dict.fromkeys(item for item in joined
                                             if item and isinstance(item, (str, int, float))))
        elif value and not merged.get(key):
            merged[key] = value
    count = sum(int(p.get("interaction_count") or 0) for p in (primary, alias)
                if isinstance(p.get("interaction_count") or 0, int))
    merged["interaction_count"] = count
    merged["relationship_level"] = next(level for floor, level in _RELATIONSHIP_LEVELS if count >= floor)
    return merged


def _profile_of(metadata: dict) -> dict:
    try:
        found = json.loads((metadata or {}).get("profile_data") or "{}")
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def _move_chroma(found, plan: Plan) -> int:
    if found is None:
        return 0
    collection, batch = found
    theirs, mine = f"profile_{plan.alias}", f"profile_{plan.primary}"
    got = collection.get(where={"namespace": plan.alias}, include=["metadatas"])
    pairs = [(i, m) for i, m in zip(got["ids"], got["metadatas"]) if i != theirs]
    for start in range(0, len(pairs), batch):
        chunk = pairs[start:start + batch]
        # The whole metadata, not a patch: whether chromadb merges or
        # replaces it is inside its compiled bindings.
        collection.update(ids=[i for i, _ in chunk],
                          metadatas=[{**(m or {}), "namespace": plan.primary} for _, m in chunk])
    profile = collection.get(ids=[theirs], include=["metadatas", "documents", "embeddings"])
    if profile["ids"]:
        meta = profile["metadatas"][0] or {}
        token = _merged_token(plan.alias, meta)
        existing = collection.get(ids=[mine], include=["metadatas"])
        if existing["ids"]:
            ours = existing["metadatas"][0] or {}
            if ours.get(MERGED_FROM) != token:
                # Metadata only: the profile is read by id from its metadata,
                # and a document change would need embedding again.
                merged = merge_profiles(_profile_of(ours), _profile_of(meta))
                collection.update(ids=[mine], metadatas=[
                    {**ours, "profile_data": json.dumps(merged), MERGED_FROM: token}])
        else:
            embeddings = profile.get("embeddings")
            if embeddings is None or len(embeddings) == 0 or embeddings[0] is None:
                raise Refused("The alias's profile has no vector to carry; it was left as it is.")
            collection.add(ids=[mine], documents=[profile["documents"][0]],
                           metadatas=[{**meta, "namespace": plan.primary, "original_key": mine,
                                       MERGED_FROM: token}],
                           embeddings=[embeddings[0]])
        collection.delete(ids=[theirs])
    return len(pairs)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def survey(alias: str, db_path: str, chat_db_path: str, chroma_path: str, *,
           alias_live: bool = False) -> Plan:
    plan = Plan(alias=alias, primary=linked(alias))
    conn = _connect(db_path)
    try:
        _plan_relay(conn, plan)
        _plan_rest(conn, plan)
    finally:
        conn.close()
    chat = _connect(chat_db_path)
    try:
        _plan_threads(chat, plan, alias_live)
    finally:
        chat.close()
    _plan_gw2(plan)
    try:
        found = _collection(chroma_path)
    except Refused as e:
        raise Refused(f"{e} Nothing was moved.") from None
    _plan_chroma(found, plan)
    return plan


def back_up(folder: str, db_paths: list[str], chroma_path: str) -> None:
    """Each database through SQLite's own backup, so the copy is whole, and
    the memory store's folder, into `folder`, which must be new."""
    if os.path.exists(folder):
        raise Refused(f"{folder} is there already: name a new folder for the backup.")
    os.makedirs(folder)
    named: set[str] = set()
    files: dict[str, str] = {}
    for given in db_paths:
        files.setdefault(_same_file(given), os.path.abspath(given))     # one copy of one file
    for path in files.values():
        # By its own name, and a number beside it when two share one (fritz.db
        # and a chat database of that name in another folder).
        stem, ext = os.path.splitext(os.path.basename(path))
        name, n = stem + ext, 2
        while name.lower() in named:
            name, n = f"{stem}-{n}{ext}", n + 1
        named.add(name.lower())
        source = _connect(path)
        target = sqlite3.connect(os.path.join(folder, name))
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
    if os.path.isdir(chroma_path):
        shutil.copytree(chroma_path, os.path.join(folder, os.path.basename(os.path.normpath(chroma_path))),
                        ignore=shutil.ignore_patterns("brain.lock"))


def apply(plan: Plan, db_path: str, chat_db_path: str, chroma_path: str, *,
          gw2_keep: str | None = None) -> dict:
    """Do what `plan` says. The SQLite stores first, each database in one
    transaction; then the key; then the memories."""
    import gw2_store
    done: dict = {}
    same = _same_file(db_path) == _same_file(chat_db_path)
    conn = _connect(db_path)
    chat = conn if same else _connect(chat_db_path)
    try:
        for c in dict.fromkeys((conn, chat)):
            c.execute("BEGIN IMMEDIATE")
        try:
            for thread, aside, _ in plan.set_aside:
                _rename_thread(chat, thread, aside)
            for source, target, _ in plan.threads:
                _rename_thread(chat, source, target)
            _move_relay(conn, plan)
            done["store"] = _move_store(conn, plan)
            done["reminders"] = _move_reminders(conn, plan)
        except BaseException:
            for c in dict.fromkeys((conn, chat)):
                c.execute("ROLLBACK")
            raise
        for c in dict.fromkeys((conn, chat)):
            c.execute("COMMIT")
    finally:
        conn.close()
        if not same:
            chat.close()
    # From here on, a stop is part way: the SQLite stores moved.
    try:
        if plan.gw2_alias in ("none", gw2_store.MOVE_NOT_THEIRS):
            # Asked of nothing: none, or another person's, which stays.
            done["gw2"] = gw2_store.Moved(plan.gw2_alias if plan.gw2_alias != "none"
                                          else gw2_store.MOVE_NOTHING, True)
        else:
            # One nobody here can open, move() leaves where it is and says so.
            done["gw2"] = gw2_store.move(plan.alias, plan.primary, keep=gw2_keep)
        done["memories"] = _move_chroma(_collection(chroma_path), plan)
    except gw2_store.NoSecret:
        raise PartWay(_part_way("The Guild Wars 2 secret stopped loading part way (did something take "
                                "it back?).", done)) from None
    except Refused as e:
        raise PartWay(_part_way(str(e), done)) from None
    return done


def _part_way(why: str, done: dict) -> str:
    return (f"{why} The conversations, the relay and the key-value store moved"
            + (", and the Guild Wars 2 key; the memories" if "gw2" in done else "; the key and the memories")
            + " did not all. Run this again once that is fixed: it finishes what is left.")


def _same_file(path: str) -> str:
    """One name for one file: Windows folds case, and a link is its target."""
    return os.path.normcase(os.path.realpath(path))


def _report(plan: Plan) -> None:
    print(f"{plan.alias} is linked to {plan.primary} (IDENTITY_LINKS).\n")
    print(f"Memories: {plan.memories} move; the profile: "
          + {"none": "there is none", "rename": "it moves",
             "merge": "it is merged into the primary's",
             "finish": "it was merged already, and the alias's copy goes"}[plan.profile] + ".")
    if not plan.threads:
        print("Conversations: none.")
    for source, target, rows in plan.threads:
        kind = "kept aside, beside the primary's" if (PARKED + plan.alias) in target else "carries on"
        print(f"Conversation {source} ({rows} rows) -> {target}: {kind}.")
    for thread, aside, rows in plan.set_aside:
        print(f"Conversation {thread} ({rows} rows) -> {aside}: set aside for the alias's.")
    print(f"Relay blocks the alias placed: {plan.blocks} move"
          + (f", {plan.blocks_held} the primary has already go" if plan.blocks_held else "")
          + (f", {plan.self_blocks} on the primary itself go" if plan.self_blocks else "") + ".")
    print(f"Relayed messages: {plan.relayed} rows move"
          + (f", {plan.relayed_left} from before the relay kept accounts stay (Fritz's next start "
             "brings them up to date; run this again then)" if plan.relayed_left else "") + ".")
    if plan.store:
        print(f"Key-value store: {plan.store} rows move.")
    if plan.reminders:
        print(f"Reminders still to come: {plan.reminders} move.")
    gw2 = {"none": "none", "usable": "one in use", "rejected": "one ArenaNet refused",
           "unopenable": "one sealed under another secret, which nothing here opens",
           "unknown": "one I cannot check here",
           "not_theirs": "one filed there through a link that no longer holds (another person's, which "
                         "stays)"}
    print(f"Guild Wars 2: the alias has {gw2[plan.gw2_alias]}; the primary has {gw2[plan.gw2_primary]}"
          + ("" if plan.gw2_same_account is None else
             f"; the same account: {'yes' if plan.gw2_same_account else 'no'}") + ".")
    if plan.schedules_left:
        print(f"Left: {plan.schedules_left} schedule(s) made with /schedule add, which keeps them under "
              "the Discord id; /schedule list and remove still reach them.")
    if plan.workspace_left:
        print("Left: the alias's workspace, which /workspace keeps under the Discord id.")


def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(path), os.path.normcase(folder)]) == os.path.normcase(folder)
    except ValueError:      # another drive
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python merge_identity.py",
        description="Move what Fritz keeps under an alias into the identity IDENTITY_LINKS links it to.",
        epilog="Reports only, unless --apply. Stop Fritz first.")
    parser.add_argument("alias", help="the alias, as Fritz knows it: discord-<id>, web-<name>, ...")
    parser.add_argument("--apply", action="store_true", help="move it (needs --backup)")
    parser.add_argument("--backup", metavar="FOLDER",
                        help="a new folder, outside any synced one, for a copy of fritz.db and the memory store")
    parser.add_argument("--gw2-keep", choices=("primary", "alias"),
                        help="when both hold a Guild Wars 2 key, the one that stays")
    parser.add_argument("--alias-conversation-live", action="store_true",
                        help="when both have a conversation, carry on the alias's and set the primary's aside")
    args = parser.parse_args(argv)
    backup = os.path.abspath(os.path.join(_STARTED_IN, args.backup)) if args.backup else None

    import brain_lock
    db_path, chat_db_path = fritz_utils.SCHEDULE_DB, fritz_utils.CHAT_DB_NAME
    chroma_path = fritz_utils.CHROMA_DB_PATH
    try:
        # The lock every brain takes: none can start while this runs, and
        # this cannot run beside one. The memory store has one writer.
        brain_lock.hold("merge_identity.py", chroma_path)
        if args.apply:
            if not backup:
                raise Refused("--apply needs --backup <new folder>: a copy first.")
            if _inside(backup, _HERE) or _inside(backup, fritz_utils.BRAIN_FOLDER):
                raise Refused(f"{backup} is inside Fritz's folder, where git and any sync see it: name a "
                              "new folder elsewhere for the backup.")
            # Before the memory store is opened at all: the copy is as it was.
            back_up(backup, [db_path, chat_db_path], chroma_path)
            print(f"Backed up to {backup}.\n")
        plan = survey(args.alias, db_path, chat_db_path, chroma_path,
                      alias_live=args.alias_conversation_live)
        _report(plan)
        if not args.apply:
            print("\nNothing was changed. Run again with --apply --backup <new folder>.")
            return 0
        if plan.gw2_alias in ("usable", "rejected") and plan.gw2_primary == "not_theirs":
            raise Refused(f"The Guild Wars 2 key filed under {plan.primary} was registered through a link "
                          "that no longer holds: another person's, which moving the alias's would delete. "
                          "Whoever registered it can /gw2 forget it, or registering a key as "
                          f"{plan.primary} replaces it. Nothing was moved; the backup in {backup} can go.")
        if plan.gw2_alias in ("usable", "rejected") and plan.gw2_primary != "none" and not args.gw2_keep:
            raise Refused("Both hold a Guild Wars 2 key: say which stays with --gw2-keep primary|alias. "
                          f"Nothing was moved; the backup in {backup} can go.")
        done = apply(plan, db_path, chat_db_path, chroma_path, gw2_keep=args.gw2_keep)
    except brain_lock.BrainBusy as e:
        print(e)
        return 2
    except PartWay as e:
        print(f"{e}\nThe backup made before it is in {backup}.")
        return 1
    except Refused as e:
        print(e)
        return 2
    key = {"nothing": "none to move", "moved": "moved", "replaced": "moved, and the primary's deleted",
           "kept_primary": "the primary's kept, the alias's deleted",
           "not_theirs": "another person's, filed under the alias through a link since gone, left where "
                         "it is",
           "unopenable": "left under the alias, as no secret here opens it; no turn uses it, and "
                         "registering it again as the primary makes it usable"}
    print(f"Done: {len(plan.threads)} conversation(s), {plan.blocks} relay block(s), {done['memories']} "
          f"memories moved; the Guild Wars 2 key: {key[done['gw2'].outcome]}"
          + ("" if done["gw2"].wal_clean else
             " (a trace of the old one may stay in the database files until SQLite next copies its "
             "journal back into them)")
          + ". Start Fritz.")
    if done["gw2"].outcome in ("replaced", "kept_primary"):
        print("The key that was let go is deleted here, not revoked: delete it at "
              "account.arena.net/applications if it is no longer wanted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
