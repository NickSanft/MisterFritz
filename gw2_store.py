"""Guild Wars 2 keys at rest (plans/15-guild-wars-2.md, G3).

One row per person in fritz.db's `gw2_keys`, holding the key sealed by
secret_box and never in the clear, and a one-row `gw2_meta` counter that
gives every change its `rev`.

- **Nothing is created until a key is.** Only save() creates the tables, and it
  refuses while GW2_ENABLED is off. Every reader, forget() included, touches
  nothing when they do not exist: /forget all and /export run for everyone.
- **Who is who.** save(), forget(), export() and held() take the id as the
  person presented it and resolve it once, here, through IDENTITY_LINKS, as
  privacy's other entry points do. forget(), export() and held() also match
  the id as typed (`typed_id`), the way relay_store's _mine does, so a row
  still belongs to whoever registered it after a link is added. status() and
  key_for() take an id that is already resolved: the executor's.
- **`rev` only grows.** It comes from gw2_meta, bumped in the same transaction
  as every change, and stays bumped after a forget. A per-row counter would
  start again at 1 after forget-then-register and match a stale cached agent.
  The host command (G4) is another process, so it cannot live in memory.
- **Deleted means gone from the file.** Every connection sets secure_delete,
  which zeroes a deleted cell and every freed page, but never the unused space
  of a page still in use, where a B-tree rebalance leaves old copies of cells.
  So a forget or a replacing save() rebuilds the table (_rebuild), freeing
  every page that ever held the old row, then checkpoints the WAL with
  TRUNCATE, so the old ciphertext lingers neither in fritz.db nor in
  fritz.db-wal. A reader holding an old snapshot can stop the checkpoint:
  forget() then says so, never claims the files are clean, and counts
  gw2.forget.wal_busy.
- **A Row never holds the ciphertext,** so one can be logged or shown. Only
  key_for() reads it, and only it opens it.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import fritz_utils
import secret_box
from fritz_utils import resolve_identity
from observability import METRICS, audit_log

logger = logging.getLogger(__name__)

ACTIVE = "active"
REJECTED = "rejected"

# How a checkpoint waits for readers: a few short tries, not sqlite3's default
# five seconds a try. A reply waits on it.
_CHECKPOINT_TRIES = 3
_CHECKPOINT_BUSY_MS = 200
_CHECKPOINT_PAUSE_S = 0.1



def _keys_table(name: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS {name} (
        user_id       TEXT PRIMARY KEY,
        typed_id      TEXT NOT NULL,
        ciphertext    TEXT NOT NULL,
        secret_id     TEXT NOT NULL,
        key_hint      TEXT NOT NULL,
        account_guid  TEXT NOT NULL,
        account_name  TEXT NOT NULL,
        permissions   TEXT NOT NULL,
        status        TEXT NOT NULL CHECK (status IN ('active', 'rejected')),
        rev           INTEGER NOT NULL,
        fail_count    INTEGER NOT NULL DEFAULT 0,
        first_fail_at TEXT,
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        checked_at    TEXT NOT NULL
    )"""


_TYPED_INDEX = "CREATE INDEX IF NOT EXISTS idx_gw2_keys_typed ON gw2_keys(typed_id)"
_SCHEMA = (
    _keys_table("gw2_keys"),
    _TYPED_INDEX,
    """CREATE TABLE IF NOT EXISTS gw2_meta (
        id       INTEGER PRIMARY KEY CHECK (id = 1),
        next_rev INTEGER NOT NULL
    )""",
    "INSERT OR IGNORE INTO gw2_meta (id, next_rev) VALUES (1, 1)",
)

# Everything but the ciphertext.
_COLUMNS = ("user_id, typed_id, secret_id, key_hint, account_guid, account_name, permissions, "
            "status, rev, fail_count, first_fail_at, created_at, updated_at, checked_at")
_ALL_COLUMNS = "ciphertext, " + _COLUMNS


@dataclass(frozen=True)
class Row:
    """A person's key, as far as anyone but key_for() may see it."""

    user_id: str
    typed_id: str
    secret_id: str
    key_hint: str
    account_guid: str
    account_name: str
    permissions: tuple[str, ...]
    status: str
    rev: int
    fail_count: int
    first_fail_at: str | None
    created_at: str
    updated_at: str
    checked_at: str

    def usable(self, secret_id: str | None) -> bool:
        """Active, and sealed under the secret that loads. Fails closed: no
        secret, or another one, means no key."""
        return self.status == ACTIVE and secret_id is not None and self.secret_id == secret_id


@dataclass(frozen=True)
class Forgot:
    """What forget() did. `wal_clean` is False when a reader kept the WAL from
    being checkpointed and truncated: until the next checkpoint, the old
    ciphertext may still be in fritz.db or fritz.db-wal."""

    dropped: bool
    wal_clean: bool


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row(values: tuple) -> Row:
    fields = list(values)
    fields[6] = tuple(json.loads(fields[6]))
    return Row(*fields)


@contextlib.contextmanager
def _connect():
    """Every connection this module makes, closed after use, secure_delete on.

    Autocommit (isolation_level=None): the writes below say BEGIN IMMEDIATE
    themselves, so the read that decides and the write it decides are one.
    """
    conn = sqlite3.connect(fritz_utils.SCHEDULE_DB, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete=ON")
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def _existing():
    """A connection when fritz.db holds the GW2 tables; None otherwise.

    Creates neither the file nor the tables, which is what lets /forget all and
    /export ask everybody without GW2 appearing for anybody.
    """
    if not os.path.exists(fritz_utils.SCHEDULE_DB):
        yield None
        return
    with _connect() as conn:
        found = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'gw2_keys'"
        ).fetchone()[0]
        yield conn if found else None


@contextlib.contextmanager
def _immediate(conn: sqlite3.Connection):
    """One write transaction, taken before the first read."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _take_rev(conn: sqlite3.Connection) -> int:
    """The next rev, inside the caller's transaction."""
    rev = conn.execute("SELECT next_rev FROM gw2_meta WHERE id = 1").fetchone()[0]
    conn.execute("UPDATE gw2_meta SET next_rev = ? WHERE id = 1", (rev + 1,))
    return rev


def _checkpoint(conn: sqlite3.Connection) -> bool:
    """Copy the WAL into fritz.db and truncate it. False when a reader keeps it
    from finishing: its `busy` column, as scheduler's nightly one reads it."""
    conn.execute(f"PRAGMA busy_timeout = {_CHECKPOINT_BUSY_MS}")
    for attempt in range(_CHECKPOINT_TRIES):
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if not busy:
            return True
        if attempt + 1 < _CHECKPOINT_TRIES:
            time.sleep(_CHECKPOINT_PAUSE_S)
    return False


def _rebuild(conn: sqlite3.Connection) -> None:
    """Lay the live rows out on new pages and free every old one.

    secure_delete zeroes a deleted cell and a freed page, never the unused
    space inside a page still in use. When SQLite rebalances the tree it
    re-lays cells out and leaves the old bytes there, so once gw2_keys spans a
    few pages, a forgotten or replaced key's ciphertext (and its account name
    and GUID) could outlive its row in a live page. Copying what is live into
    a new table and dropping the old one frees, and so zeroes, every page that
    ever held it. Inside the caller's transaction; the table is small.
    """
    conn.execute("DROP TABLE IF EXISTS gw2_keys_rebuilt")
    conn.execute(_keys_table("gw2_keys_rebuilt"))
    conn.execute(f"INSERT INTO gw2_keys_rebuilt ({_ALL_COLUMNS}) SELECT {_ALL_COLUMNS} FROM gw2_keys")
    conn.execute("DROP TABLE gw2_keys")
    conn.execute("ALTER TABLE gw2_keys_rebuilt RENAME TO gw2_keys")
    conn.execute(_TYPED_INDEX)


def _reject_all_but(conn: sqlite3.Connection, secret_id: str, now: str) -> int:
    """The lost-secret rule (secret_box.mint's `before`): a new secret is made
    only in the transaction that marks every row sealed under another one
    rejected. Nothing can open those rows again; marked, they stop looking
    usable, and their owners are told to register again."""
    rev = _take_rev(conn)
    cur = conn.execute(
        "UPDATE gw2_keys SET status = ?, rev = ?, updated_at = ? "
        "WHERE secret_id != ? AND status = ?",
        (REJECTED, rev, now, secret_id, ACTIVE))
    return cur.rowcount


def save(typed_id: str, key: str, *, account_guid: str, account_name: str,
         permissions) -> Row:
    """Seal and keep a validated key (G4 validates), replacing this person's.

    `typed_id` is the id as presented, resolved once here. The caller has
    checked the key with ArenaNet; this checks only its shape, so the store
    never seals anything else. Raises RuntimeError while GW2_ENABLED is off,
    and secret_box.NoSecret when there is no secret and none can be made.
    """
    if not fritz_utils.GW2_ENABLED:
        raise RuntimeError("Guild Wars 2 is off (GW2_ENABLED)")
    if not typed_id:
        raise ValueError("an identity is required")
    if not isinstance(key, str) or not fritz_utils.GW2_KEY_WHOLE.fullmatch(key):
        raise ValueError("that is not a Guild Wars 2 API key")
    scopes = sorted(frozenset(permissions))
    if not all(scope in fritz_utils.GW2_SCOPES for scope in scopes):
        raise ValueError("permissions must be Guild Wars 2 scope names")
    user_id = resolve_identity(typed_id)
    now = _now()
    replaced = []
    with _connect() as conn:
        # Outside the transaction: SQLite cannot change the journal there.
        conn.execute("PRAGMA journal_mode=WAL")
        with _immediate(conn):
            for statement in _SCHEMA:
                conn.execute(statement)
            box = secret_box.current()
            if box is None:
                box = secret_box.mint(
                    lambda new_id: replaced.append((new_id, _reject_all_but(conn, new_id, now))))
            rev = _take_rev(conn)
            replacing = conn.execute("SELECT 1 FROM gw2_keys WHERE user_id = ?",
                                     (user_id,)).fetchone() is not None
            # This person's row under an id they no longer resolve to: the key
            # it holds is the one being replaced.
            replacing |= conn.execute("DELETE FROM gw2_keys WHERE typed_id = ? AND user_id != ?",
                                      (typed_id, user_id)).rowcount > 0
            conn.execute(
                """INSERT INTO gw2_keys (user_id, typed_id, ciphertext, secret_id, key_hint,
                       account_guid, account_name, permissions, status, rev, fail_count,
                       first_fail_at, created_at, updated_at, checked_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                   ON CONFLICT(user_id) DO UPDATE SET
                       typed_id = excluded.typed_id, ciphertext = excluded.ciphertext,
                       secret_id = excluded.secret_id, key_hint = excluded.key_hint,
                       account_guid = excluded.account_guid,
                       account_name = excluded.account_name,
                       permissions = excluded.permissions, status = excluded.status,
                       rev = excluded.rev, fail_count = 0, first_fail_at = NULL,
                       created_at = excluded.created_at, updated_at = excluded.updated_at,
                       checked_at = excluded.checked_at""",
                (user_id, typed_id, box.seal(user_id, key), box.id, key[-4:], account_guid,
                 account_name, json.dumps(scopes), ACTIVE, rev, now, now, now))
            if replacing:
                _rebuild(conn)
            row = conn.execute(f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                               (user_id,)).fetchone()
        if not _checkpoint(conn):
            METRICS.increment("gw2.save.wal_busy")
    # After the commit, so the line never records a marking that rolled back.
    for secret_id, rejected in replaced:
        audit_log("gw2_secret_replaced", secret_id=secret_id, rejected=rejected)
    return _row(row)


def status(user_id: str) -> Row | None:
    """This resolved id's row, or None. Opens nothing."""
    if not user_id:
        return None
    with _existing() as conn:
        if conn is None:
            return None
        found = conn.execute(f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                             (user_id,)).fetchone()
    return _row(found) if found else None


def key_for(user_id: str) -> str | None:
    """The key itself, for one request, or None unless its row is usable.

    Called inside a tool's body, never when the tool is built: a cached agent
    outlives a forget. The key goes in a request header and nowhere else.
    """
    if not user_id:
        return None
    box = secret_box.current()
    if box is None:
        return None
    with _existing() as conn:
        if conn is None:
            return None
        found = conn.execute(
            "SELECT ciphertext, secret_id, status FROM gw2_keys WHERE user_id = ?",
            (user_id,)).fetchone()
    if not found:
        return None
    ciphertext, secret_id, state = found
    if state != ACTIVE or secret_id != box.id:
        return None
    return box.open(ciphertext, user_id)


def _theirs(typed_id: str) -> tuple[str, tuple]:
    """Rows of the person presenting `typed_id`: resolved once, or as typed."""
    return "(user_id = ? OR typed_id = ?)", (resolve_identity(typed_id), typed_id)


def held(typed_id: str) -> bool:
    """Whether this person has a key here, for copy that names it only then."""
    if not typed_id:
        return False
    where, params = _theirs(typed_id)
    with _existing() as conn:
        if conn is None:
            return False
        return conn.execute(f"SELECT 1 FROM gw2_keys WHERE {where} LIMIT 1",
                            params).fetchone() is not None


def forget(typed_id: str) -> Forgot:
    """Delete this person's key, then truncate the WAL that held it.

    Deleting here does not revoke the key: a backup and the secret still
    recover it. Only account.arena.net/applications does, and the reply says so.
    """
    if not typed_id:
        return Forgot(False, True)
    where, params = _theirs(typed_id)
    with _existing() as conn:
        if conn is None:
            return Forgot(False, True)
        with _immediate(conn):
            dropped = conn.execute(f"DELETE FROM gw2_keys WHERE {where}", params).rowcount > 0
            if dropped:
                _take_rev(conn)
                _rebuild(conn)
        clean = _checkpoint(conn)
    if not clean:
        METRICS.increment("gw2.forget.wal_busy")
        logger.warning("gw2: a reader kept the WAL from being truncated after a forget; "
                       "the nightly checkpoint will finish it")
    return Forgot(dropped, clean)


def export(typed_id: str) -> dict:
    """What /export shows: everything held but the key, its ciphertext and
    the half of it tokeninfo calls `id`, which is never kept at all."""
    empty = {"registered": False, "keys": []}
    if not typed_id:
        return empty
    where, params = _theirs(typed_id)
    with _existing() as conn:
        if conn is None:
            return empty
        rows = [_row(found) for found in conn.execute(
            f"SELECT {_COLUMNS} FROM gw2_keys WHERE {where} ORDER BY created_at", params)]
    return {
        "registered": bool(rows),
        "keys": [{"key_ends_in": row.key_hint, "permissions": list(row.permissions),
                  "status": row.status, "account_name": row.account_name,
                  "account_guid": row.account_guid, "registered_at": row.created_at,
                  "updated_at": row.updated_at, "checked_at": row.checked_at,
                  "failures": row.fail_count, "failing_since": row.first_fail_at}
                 for row in rows],
    }


if __name__ == "__main__":
    sys.exit("gw2_store's host commands (register, status, forget, probe) arrive with "
             "plan 15's G4.")
