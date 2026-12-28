"""Guild Wars 2 keys at rest, and registering one (plans/15-guild-wars-2.md, G3, G4),
and the goal saved beside one (plans/16-gw2-legendary-planner.md, L5).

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
- **A Row never holds the ciphertext,** and its repr leaves out the account
  name and GUID, which must not reach a log either. Only key_for() reads the
  ciphertext, and only it opens it.
- **Registering (G4)** is the same wherever it starts, Discord's form or the
  host command below: register() checks the key's shape, asks ArenaNet whose
  it is (tokeninfo, then account), and keeps it. Of tokeninfo it keeps only
  the permissions: never its `id`, which is half the key, nor its `name`.
- **A saved goal (L5)** is a row of `gw2_goals`: the legendary, or armor set
  and its weight, that somebody asked Fritz to keep in mind, by its whole
  name. Not a secret, but kept under the key's rules: set_goal() files it
  only beside a key of theirs, under that key's user_id and typed_id, and
  save() files it again with the key (_refile_goal), so goal() reads it as
  status() reads the key, forget() and export() reach it as they reach the
  key, and move() takes it along. Dropped or replaced, it
  is rebuilt away as a key is (_rebuild_goals); only forget() also
  truncates the WAL. The first set_goal() makes the table, so a database
  from before L5 has none, and every reader does without it.

Run as a script, this is the host command, for a setup with no Discord and
for the owner: `python gw2_store.py register|status|forget|probe <identity>`.
It reads a key with getpass, so it is never echoed or kept in a shell's
history, opens fritz.db only if it is there (mode=rw), and imports nothing
past this module, fritz_utils, secret_box, gw2_client and observability.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import sqlite3
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

if __name__ == "__main__":
    # Before fritz_utils: importing it reads config.json and may write
    # .chat_cookie_secret, both in the working directory, which must be the
    # brain's (where fritz.db is) and not wherever the command was typed.
    # With FRITZ_HOME set, fritz_utils then moves there.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

import fritz_utils  # noqa: E402
import gw2_client  # noqa: E402
import secret_box  # noqa: E402
from fritz_utils import resolve_identity  # noqa: E402
from observability import METRICS, audit_log  # noqa: E402

logger = logging.getLogger(__name__)

ACTIVE = "active"
REJECTED = "rejected"

# How a checkpoint waits for readers: a few short tries, not sqlite3's default
# five seconds a try. A reply waits on it.
_CHECKPOINT_TRIES = 3
_CHECKPOINT_BUSY_MS = 200
_CHECKPOINT_PAUSE_S = 0.1
# Set by the host command: fritz.db must already be there. The brain's own
# connections may make it, as every other store's do.
_MUST_EXIST = False
_WATCHERS: list = []


def watch(callback) -> None:
    """`callback(user_id)` whenever a resolved id's key is saved, forgotten,
    moved, given up or taken back: from any thread."""
    _WATCHERS.append(callback)


def _changed(*user_ids: str) -> None:
    for callback in list(_WATCHERS):
        for user_id in user_ids:
            try:
                callback(user_id)
            except Exception as e:
                logger.error("gw2: a watcher of the keys failed: %s", type(e).__name__)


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
    account_guid: str = field(repr=False)
    account_name: str = field(repr=False)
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
    """What forget() did. `dropped`: a key was deleted. `wal_clean` is False
    when a reader kept the WAL from being checkpointed and truncated: until
    the next checkpoint, the old ciphertext may still be in fritz.db or
    fritz.db-wal."""

    dropped: bool
    wal_clean: bool
    goal: bool = False      # a saved goal was deleted too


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
    if _MUST_EXIST:
        # mode=rw: SQLite opens the file only if it is there, and never makes
        # an empty one beside whatever the brain uses.
        uri = pathlib.Path(os.path.abspath(fritz_utils.SCHEDULE_DB)).as_uri() + "?mode=rw"
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    else:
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
def _immediate(conn: sqlite3.Connection, on_rollback=None):
    """One write transaction, taken before the first read. `on_rollback`
    runs when it does not commit, before the ROLLBACK, so while the write
    lock still keeps every other writer out."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        _undo(conn, on_rollback)
        raise
    try:
        conn.execute("COMMIT")
    except BaseException:
        _undo(conn, on_rollback)
        raise


def _undo(conn: sqlite3.Connection, on_rollback) -> None:
    try:
        if on_rollback is not None:
            on_rollback()
    finally:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass        # rolled back already: a failed COMMIT can do that itself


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


# For plex_keys, which seals under the same secret, in the same database.
writing, checkpoint = _immediate, _checkpoint


def sealed_under_another(conn: sqlite3.Connection, secret_id: str) -> int:
    """The lost-secret rule for somebody else who has to make the secret
    (plex_keys): how many keys it marked, none where no key was ever kept."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'gw2_keys'").fetchone():
        return 0
    return _reject_all_but(conn, secret_id, _now())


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
        # A secret mint() makes for this save is taken back if it does not
        # commit (secret_box.unmint), before the ROLLBACK: no other writer can
        # seal under it in between.
        with _immediate(conn, on_rollback=lambda: [secret_box.unmint(made) for made, _ in replaced]):
            for statement in _SCHEMA:
                conn.execute(statement)
            # Checked against the file again, inside the transaction: another
            # process may have taken back the secret this one read.
            box = secret_box.current(fresh=True)
            if box is None:
                box = secret_box.mint(
                    lambda new_id: replaced.append((new_id, _reject_all_but(conn, new_id, now))))
            rev = _take_rev(conn)
            there = conn.execute("SELECT typed_id FROM gw2_keys WHERE user_id = ?", (user_id,)).fetchone()
            replacing = there is not None
            # Filed here through a link that no longer holds: another
            # person's (status_of shows it to them, unusable). Replaced, and
            # the audit log says so.
            unlinked = there[0] if there and there[0] != typed_id and resolve_identity(there[0]) != user_id else None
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
            _refile_goal(conn, user_id, typed_id)
            if replacing:
                _rebuild(conn)
            row = conn.execute(f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                               (user_id,)).fetchone()
        if not _checkpoint(conn):
            METRICS.increment("gw2.save.wal_busy")
            if replacing:
                logger.warning("gw2: a reader kept the WAL from being truncated after a key was "
                               "replaced; a later checkpoint will finish it")
    # After the commit, so the line never records a marking that rolled back.
    for secret_id, rejected in replaced:
        audit_log("gw2_secret_replaced", secret_id=secret_id, rejected=rejected)
    if unlinked:
        logger.warning("gw2: a key registered through a link that no longer holds was replaced")
        audit_log("gw2_unlinked_key_replaced", user_id=user_id, typed_id=unlinked)
    _changed(user_id)
    return _row(row)


def status(user_id: str) -> Row | None:
    """This resolved id's row, or None. Opens nothing.

    Only while the link that filed it still holds: a row registered as A
    through a link A->B is B's only while A resolves to B. Changed or taken
    away, the link leaves it A's alone (_their_ids: status_of, held, forget,
    export), and B has no key."""
    if not user_id:
        return None
    with _existing() as conn:
        if conn is None:
            return None
        found = conn.execute(f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                             (user_id,)).fetchone()
    if not found:
        return None
    row = _row(found)
    return row if resolve_identity(row.typed_id) == row.user_id else None


def status_of(typed_id: str) -> Row | None:
    """The row /gw2 status describes to the person presenting `typed_id`:
    their resolved id's, or else one kept under an id they no longer resolve
    to (a link changed after they registered). forget() and /export reach
    that one too, so a status that hid it would say no key is held while one
    is. Only status() and key_for() decide what a turn may use."""
    if not typed_id:
        return None
    with _existing() as conn:
        if conn is None:
            return None
        ids = _their_ids(conn, typed_id)
        found = conn.execute(f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                             (ids[0],)).fetchone() if ids else None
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
            "SELECT ciphertext, secret_id, status, typed_id FROM gw2_keys WHERE user_id = ?",
            (user_id,)).fetchone()
    if not found:
        return None
    ciphertext, secret_id, state, typed_id = found
    # As status(): only while the link that filed it still holds.
    if state != ACTIVE or secret_id != box.id or resolve_identity(typed_id) != user_id:
        return None
    return box.open(ciphertext, user_id)


def usable(row: Row | None) -> bool:
    """Whether key_for() would open `row`'s key now."""
    return row is not None and row.usable(secret_box.current_id())


def any_usable() -> bool:
    """Whether anyone's key could be opened now: the item index's job runs
    only then (gw2_items.start). Creates nothing."""
    current = secret_box.current_id()
    if current is None:
        return False
    with _existing() as conn:
        if conn is None:
            return False
        return conn.execute("SELECT 1 FROM gw2_keys WHERE status = ? AND secret_id = ? LIMIT 1",
                            (ACTIVE, current)).fetchone() is not None


# ── When ArenaNet stops taking a key (G5) ──────────────────────────────────
# ArenaNet says "invalid key" of valid keys at random, and asks that a key be
# tried again later rather than given up on [A4]. So a refusal only counts: a
# refused key is tried again after a minute, ten minutes, an hour, then every
# six hours (as often as it is asked for, and no more). It is marked rejected,
# with a new rev so no turn is offered its tools after, only by a run of
# refusals: at least REJECT_AFTER_TRIES of them, spanning a day, with no day
# between two. Its ciphertext stays: asked for its status, Fritz puts it to
# ArenaNet again (ask_again).
RETRY_AFTER_S = (60, 10 * 60, 60 * 60, 6 * 60 * 60)
REJECT_AFTER_S = 24 * 60 * 60
# Once through the backoff, and one more.
REJECT_AFTER_TRIES = len(RETRY_AFTER_S) + 1


def _seconds_between(earlier: str, later: str) -> float:
    return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds()


def may_try(row: Row, *, now: str | None = None) -> bool:
    """Whether a call may use `row`'s key now: always, unless ArenaNet has been
    refusing it and its next try is not due."""
    if not row.fail_count:
        return True
    wait = RETRY_AFTER_S[min(row.fail_count, len(RETRY_AFTER_S)) - 1]
    elapsed = _seconds_between(row.checked_at, now or _now())
    # A last try in the future is a clock set back since: due, not hours off.
    return elapsed < 0 or elapsed >= wait


def take_try(row: Row) -> bool:
    """may_try, for a call about to send the key. While ArenaNet refuses it,
    the try that is due is also claimed, by moving checked_at on under the
    fail_count and checked_at the call read: of calls made together (a model
    may call two tools at once), one sends it and the rest are told it is
    not taken."""
    if not row.fail_count:
        return True
    now = _now()
    if not may_try(row, now=now):
        return False
    with _existing() as conn:
        if conn is None:
            return False
        claimed = conn.execute(
            "UPDATE gw2_keys SET checked_at = ? WHERE user_id = ? AND rev = ? AND status = ? "
            "AND fail_count = ? AND checked_at = ?",
            (now, row.user_id, row.rev, ACTIVE, row.fail_count, row.checked_at))
        return claimed.rowcount == 1


def refused(user_id: str, row: Row) -> str | None:
    """Count ArenaNet's refusal of the key a call used (KeyNotAccepted), read
    as `row`.

    REJECTED when it ends a run of refusals (see above): the row is marked,
    with a new rev. ACTIVE while the key is still tried. None when the row is
    no longer as the call read it (forgotten, replaced, marked, or a refusal
    of a call made at the same time already counted): nothing changes.
    """
    now = _now()
    with _existing() as conn:
        if conn is None:
            return None
        with _immediate(conn):
            found = conn.execute(
                "SELECT first_fail_at FROM gw2_keys WHERE user_id = ? AND rev = ? AND status = ? "
                "AND fail_count = ?", (user_id, row.rev, ACTIVE, row.fail_count)).fetchone()
            if found is None:
                return None
            first, tries = found[0], row.fail_count + 1
            # A day without a try ends a run: this refusal starts another.
            if first is None or _seconds_between(row.checked_at, now) >= REJECT_AFTER_S:
                first, tries = now, 1
            if tries >= REJECT_AFTER_TRIES and _seconds_between(first, now) >= REJECT_AFTER_S:
                conn.execute("UPDATE gw2_keys SET status = ?, rev = ?, fail_count = ?, first_fail_at = ?, "
                             "checked_at = ?, updated_at = ? WHERE user_id = ?",
                             (REJECTED, _take_rev(conn), tries, first, now, now, user_id))
                state = REJECTED
            else:
                conn.execute("UPDATE gw2_keys SET fail_count = ?, first_fail_at = ?, checked_at = ? "
                             "WHERE user_id = ?", (tries, first, now, user_id))
                state = ACTIVE
    METRICS.increment("gw2.key.refused")
    if state == REJECTED:
        METRICS.increment("gw2.key.rejected")
        audit_log("gw2_key_rejected", user_id=user_id, result="refused_for_a_day")
        _changed(user_id)
    return state


def accepted(user_id: str, rev: int) -> None:
    """A call went through: any refusals of the key at `rev` are forgotten,
    those of a call made at the same time among them."""
    with _existing() as conn:
        if conn is not None:
            conn.execute("UPDATE gw2_keys SET fail_count = 0, first_fail_at = NULL, checked_at = ? "
                         "WHERE user_id = ? AND rev = ? AND fail_count > 0", (_now(), user_id, rev))


def ask_again(user_id: str) -> bool:
    """For a status: a key rejected after a day of refusals is put to ArenaNet
    once more (tokeninfo), and used again, with a new rev, if it is taken.
    Only such a key, under the secret that loads: one whose secret was lost
    opens for nobody. True when it was taken back."""
    row = status(user_id)
    box = secret_box.current()
    if (row is None or row.status != REJECTED or row.first_fail_at is None
            or box is None or row.secret_id != box.id):
        return False
    with _existing() as conn:
        found = conn.execute("SELECT ciphertext FROM gw2_keys WHERE user_id = ? AND rev = ?",
                             (user_id, row.rev)).fetchone() if conn is not None else None
    key = box.open(found[0], user_id) if found else None
    if key is None:
        return False
    try:
        gw2_client.get("/v2/tokeninfo", key=key)
    except (gw2_client.GW2Error, httpx.HTTPError):
        return False
    now = _now()
    with _existing() as conn:
        if conn is None:
            return False
        with _immediate(conn):
            if conn.execute("SELECT 1 FROM gw2_keys WHERE user_id = ? AND rev = ? AND status = ?",
                            (user_id, row.rev, REJECTED)).fetchone() is None:
                return False
            conn.execute("UPDATE gw2_keys SET status = ?, rev = ?, fail_count = 0, first_fail_at = NULL, "
                         "checked_at = ?, updated_at = ? WHERE user_id = ?",
                         (ACTIVE, _take_rev(conn), now, now, user_id))
    audit_log("gw2_key_taken_back", user_id=user_id, result="ok")
    _changed(user_id)
    return True


def _theirs(typed_id: str) -> tuple[str, tuple]:
    """Where a row of the person presenting `typed_id` may be: under their
    resolved id, or typed by them. _their_ids says which are."""
    return "(user_id = ? OR typed_id = ?)", (resolve_identity(typed_id), typed_id)


def _their_ids(conn: sqlite3.Connection, typed_id: str, table: str = "gw2_keys") -> list[str]:
    """The user_ids of this person's rows in `table` (gw2_keys or
    gw2_goals), theirs first: one they typed, or one filed under them while
    the link that filed it still holds (status()'s rule). A row filed under
    them through a link since taken away or changed is the one who typed
    it's: its account is not theirs to see or forget."""
    if table not in ("gw2_keys", _GOALS):
        raise ValueError(f"not a table of this store: {table}")
    where, params = _theirs(typed_id)
    resolved = params[0]
    ids = [user_id for user_id, typed in conn.execute(f"SELECT user_id, typed_id FROM {table} WHERE {where}",
                                                      params)
           if typed == typed_id or resolve_identity(typed) == user_id]
    return sorted(ids, key=lambda user_id: user_id != resolved)


def held(typed_id: str) -> bool:
    """Whether this person has a key here, for copy that names it only then."""
    if not typed_id:
        return False
    with _existing() as conn:
        if conn is None:
            return False
        return bool(_their_ids(conn, typed_id))


def forget(typed_id: str) -> Forgot:
    """Delete this person's key, and the goal saved beside it, then truncate
    the WAL that held them.

    Deleting here does not revoke the key: a backup and the secret still
    recover it. Only account.arena.net/applications does, and the reply says so.
    """
    if not typed_id:
        return Forgot(False, True)
    with _existing() as conn:
        if conn is None:
            return Forgot(False, True)
        with _immediate(conn):
            ids = _their_ids(conn, typed_id)
            dropped = bool(ids) and conn.execute(
                f"DELETE FROM gw2_keys WHERE user_id IN ({', '.join('?' for _ in ids)})", ids).rowcount > 0
            if dropped:
                _take_rev(conn)
                _rebuild(conn)
            goal = _drop_goals(conn, typed_id)
        # Only after something went: a busy reader is no news otherwise.
        clean = _checkpoint(conn) if dropped or goal else True
    if dropped:
        audit_log("gw2_key_forgotten", user_id=resolve_identity(typed_id), result="dropped")
        _changed(*ids)
    if not clean:
        METRICS.increment("gw2.forget.wal_busy")
        logger.warning("gw2: a reader kept the WAL from being truncated after a forget; "
                       "a later checkpoint will finish it")
    return Forgot(dropped, clean, goal)


# What move() did with the key under an alias.
MOVE_NOTHING = "nothing"            # no key under the alias
MOVE_MOVED = "moved"                # the alias's key is the primary's now
MOVE_REPLACED = "replaced"          # ...and the primary's own was deleted for it
MOVE_KEPT_PRIMARY = "kept_primary"  # the primary's kept, the alias's deleted
MOVE_BOTH = "both"                  # each has one and nobody said which: nothing changed
MOVE_UNOPENABLE = "unopenable"      # sealed under another secret: left as it is
MOVE_NOT_THEIRS = "not_theirs"      # filed under the alias through a link since gone: left
MOVE_KEEP = ("primary", "alias")


@dataclass(frozen=True)
class Moved:
    """What move() did: one of the MOVE_ outcomes, and whether the WAL that
    held the old ciphertext was truncated (as Forgot's `wal_clean`)."""

    outcome: str
    wal_clean: bool


MOVE_UNKNOWN = "unknown"            # plan_move: a key, and no secret here to tell whether it opens
# Raised by plan_move and move, for merge_identity, which calls nothing of
# secret_box's itself: only this store does.
NoSecret = secret_box.NoSecret


def plan_move(alias: str, primary: str) -> tuple[str, str, bool | None]:
    """What move() would find, for merge_identity's report: the key filed
    under each id ("none", "usable", "rejected", "unopenable", MOVE_UNKNOWN
    for the primary's when no secret loads, or MOVE_NOT_THEIRS: filed there
    through a link that no longer holds, so another person's), and, when
    both hold their own, whether it is the same account. Opens nothing.
    Raises secret_box.NoSecret when the alias holds its own key and no
    secret loads: whether it opens cannot be told, and a key that does
    would be called one nothing can open."""
    with _existing() as conn:
        if conn is None:
            return "none", "none", None
        found = [conn.execute("SELECT secret_id, status, account_guid, typed_id FROM gw2_keys WHERE user_id = ?",
                              (user_id,)).fetchone() for user_id in (alias, primary)]
    # status()'s rule, as it will stand once the alias's is the primary's.
    own = [row is not None and resolve_identity(row[3]) == primary for row in found]
    current = secret_box.current_id()
    if own[0] and current is None:
        raise secret_box.NoSecret("no Guild Wars 2 secret loads here, so no key can be opened")

    def state(row, theirs: bool) -> str:
        if row is None:
            return "none"
        if not theirs:
            return MOVE_NOT_THEIRS
        if current is None:
            return MOVE_UNKNOWN
        if row[0] != current:
            return MOVE_UNOPENABLE
        return "usable" if row[1] == ACTIVE else "rejected"

    same = found[0][2] == found[1][2] if all(own) else None
    return state(found[0], own[0]), state(found[1], own[1]), same


def move(alias: str, primary: str, *, keep: str | None = None) -> Moved:
    """The key kept under `alias`, made `primary`'s: for an identity linked
    to another after it registered (merge_identity.py). A row under the
    alias is read by nobody once IDENTITY_LINKS sends it to the primary.

    Not an UPDATE of user_id: a key is sealed for its owner, and opens for
    nobody else. It is opened for the alias and sealed again for the
    primary, under the secret that loads; never a new secret, which would
    mark every other key rejected. Its state goes with it (status, refusals
    counted, when it was registered, typed_id, so the alias's own /gw2 forget
    still reaches it), under a new rev. When both hold a key, `keep` says
    which stays ("primary" or "alias"); without it nothing changes. One
    sealed under another secret is left: nobody can open it, and its owner
    can forget it. So is one filed under the alias through a link since
    gone (MOVE_NOT_THEIRS): it is whoever typed it's. A primary's place
    held by such a key is never cleared for the alias's: ValueError. A goal
    saved beside a key goes where the key does (_move_goal).

    Only while `alias` resolves to `primary` here, so the key never lands
    where no surface looks. Raises ValueError otherwise, and
    secret_box.NoSecret when no secret loads.
    """
    if not alias or not primary or alias == primary:
        raise ValueError("an alias and the identity it is linked to are required")
    if resolve_identity(alias) != primary or resolve_identity(primary) != primary:
        raise ValueError("IDENTITY_LINKS does not link the alias straight to that identity")
    if keep is not None and keep not in MOVE_KEEP:
        raise ValueError("keep is 'primary' or 'alias'")
    with _existing() as conn:
        if conn is None:
            return Moved(MOVE_NOTHING, True)
        with _immediate(conn):
            # Read from the file again inside the transaction, as save() does.
            box = secret_box.current(fresh=True)
            if box is None:
                raise secret_box.NoSecret("no Guild Wars 2 secret loads here, so no key can be opened")
            theirs = conn.execute(f"SELECT {_ALL_COLUMNS} FROM gw2_keys WHERE user_id = ?",
                                  (alias,)).fetchone()
            mine = conn.execute("SELECT typed_id FROM gw2_keys WHERE user_id = ?", (primary,)).fetchone()
            # plan_move's rule: a row moves, or counts, only while its link holds.
            not_theirs = theirs is not None and resolve_identity(theirs[2]) != primary
            if not not_theirs and theirs is not None and mine is not None \
                    and resolve_identity(mine[0]) != primary:
                raise ValueError("the primary's place holds a key registered through a link that no "
                                 "longer holds: another person's")
            key = None if theirs is None or not_theirs else box.open(theirs[0], alias)
            if not_theirs:
                outcome = MOVE_NOT_THEIRS
            elif theirs is None:
                outcome = MOVE_NOTHING
            elif key is None:
                outcome = MOVE_UNOPENABLE
            elif mine is not None and keep is None:
                outcome = MOVE_BOTH
            elif mine is not None and keep == "primary":
                conn.execute("DELETE FROM gw2_keys WHERE user_id = ?", (alias,))
                _rebuild(conn)
                _move_goal(conn, alias, primary, kept=primary)
                outcome = MOVE_KEPT_PRIMARY
            else:
                sealed = box.seal(primary, key)
                if box.open(sealed, primary) != key:      # never write what will not open
                    raise RuntimeError("the key did not open again once sealed")
                row = _row(theirs[1:])
                conn.execute("DELETE FROM gw2_keys WHERE user_id IN (?, ?)", (alias, primary))
                conn.execute(
                    f"INSERT INTO gw2_keys ({_ALL_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (sealed, primary, row.typed_id, box.id, row.key_hint, row.account_guid,
                     row.account_name, json.dumps(list(row.permissions)), row.status, _take_rev(conn),
                     row.fail_count, row.first_fail_at, row.created_at, _now(), row.checked_at))
                _rebuild(conn)
                _move_goal(conn, alias, primary, kept=alias)
                outcome = MOVE_REPLACED if mine is not None else MOVE_MOVED
            key = None
        clean = _checkpoint(conn) if outcome in (MOVE_MOVED, MOVE_REPLACED, MOVE_KEPT_PRIMARY) else True
    # After the commit, as save()'s: never a line for a move that rolled back.
    if outcome != MOVE_NOTHING:
        audit_log("gw2_key_moved", user_id=primary, from_user_id=alias, result=outcome)
        _changed(alias, primary)
    if not clean:
        METRICS.increment("gw2.move.wal_busy")
    return Moved(outcome, clean)


def export(typed_id: str) -> dict:
    """What /export shows: everything held but the key, its ciphertext and
    the half of it tokeninfo calls `id`, which is never kept at all; and the
    goal saved beside it."""
    empty = {"registered": False, "keys": [], "goals": []}
    if not typed_id:
        return empty
    with _existing() as conn:
        if conn is None:
            return empty
        ids = _their_ids(conn, typed_id)
        rows = [_row(found) for found in conn.execute(
            f"SELECT {_COLUMNS} FROM gw2_keys WHERE user_id IN ({', '.join('?' for _ in ids)}) "
            "ORDER BY created_at", ids)] if ids else []
        goal_ids = _their_ids(conn, typed_id, _GOALS) if _goals_exist(conn) else []
        goals = conn.execute(
            f"SELECT name, weight, set_at FROM {_GOALS} WHERE user_id IN ({', '.join('?' for _ in goal_ids)}) "
            "ORDER BY set_at", goal_ids).fetchall() if goal_ids else []
    return {
        "registered": bool(rows),
        "keys": [{"key_ends_in": row.key_hint, "permissions": list(row.permissions),
                  "status": row.status, "account_name": row.account_name,
                  "account_guid": row.account_guid, "registered_at": row.created_at,
                  "updated_at": row.updated_at, "checked_at": row.checked_at,
                  "failures": row.fail_count, "failing_since": row.first_fail_at}
                 for row in rows],
        "goals": [{"name": name, "weight": weight, "set_at": set_at} for name, weight, set_at in goals],
    }


# ── The saved goal (plans/16, L5) ──────────────────────────────────────────

GOAL_NAME_MAX = 100
GOAL_WEIGHTS = ("light", "medium", "heavy")
_GOALS = "gw2_goals"
_GOAL_COLUMNS = "user_id, typed_id, name, weight, set_at"
_GOALS_TYPED_INDEX = f"CREATE INDEX IF NOT EXISTS idx_gw2_goals_typed ON {_GOALS}(typed_id)"


def _goals_table(name: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS {name} (
        user_id  TEXT PRIMARY KEY,
        typed_id TEXT NOT NULL,
        name     TEXT NOT NULL,
        weight   TEXT CHECK (weight IN ('light', 'medium', 'heavy')),
        set_at   TEXT NOT NULL
    )"""


@dataclass(frozen=True)
class Goal:
    """A saved goal: a legendary's whole name, or an armor set's and its
    weight (lower case; None for anything else), and when it was set."""

    name: str
    weight: str | None
    set_at: str


def _goals_exist(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?",
                             (_GOALS,)).fetchone()[0])


def _rebuild_goals(conn: sqlite3.Connection) -> None:
    """_rebuild's, for gw2_goals."""
    conn.execute(f"DROP TABLE IF EXISTS {_GOALS}_rebuilt")
    conn.execute(_goals_table(f"{_GOALS}_rebuilt"))
    conn.execute(f"INSERT INTO {_GOALS}_rebuilt ({_GOAL_COLUMNS}) SELECT {_GOAL_COLUMNS} FROM {_GOALS}")
    conn.execute(f"DROP TABLE {_GOALS}")
    conn.execute(f"ALTER TABLE {_GOALS}_rebuilt RENAME TO {_GOALS}")
    conn.execute(_GOALS_TYPED_INDEX)


def _drop_goals(conn: sqlite3.Connection, typed_id: str) -> bool:
    """Delete the goals of the person presenting `typed_id` (_their_ids),
    inside the caller's transaction. Whether there were any."""
    ids = _their_ids(conn, typed_id, _GOALS) if _goals_exist(conn) else []
    if not ids:
        return False
    conn.execute(f"DELETE FROM {_GOALS} WHERE user_id IN ({', '.join('?' for _ in ids)})", ids)
    _rebuild_goals(conn)
    return True


def _move_goal(conn: sqlite3.Connection, alias: str, primary: str, *, kept: str) -> None:
    """In move()'s transaction, once the key under `kept` (the alias or the
    primary) is the one that stays: the goal under the alias made the
    primary's, unless `kept` is the primary and it has a goal of its own,
    which then stays and the alias's goes. Only a goal theirs by status()'s
    rule, as it stands once the move is done, counts. One under the primary
    filed through a link since gone is another person's: then nothing
    moves, and the alias's own forget() still reaches what it holds."""
    if not _goals_exist(conn):
        return
    found = {who: conn.execute(f"SELECT typed_id, name, weight, set_at FROM {_GOALS} WHERE user_id = ?",
                               (who,)).fetchone() for who in (alias, primary)}
    theirs = {who: row for who, row in found.items() if row is not None and resolve_identity(row[0]) == primary}
    if alias not in theirs or (found[primary] is not None and primary not in theirs):
        return
    winner = theirs.get(kept) or theirs[alias]
    conn.execute(f"DELETE FROM {_GOALS} WHERE user_id IN ({', '.join('?' for _ in theirs)})", list(theirs))
    conn.execute(f"INSERT INTO {_GOALS} ({_GOAL_COLUMNS}) VALUES (?, ?, ?, ?, ?)", (primary, *winner))
    if len(theirs) > 1:
        _rebuild_goals(conn)


def _refile_goal(conn: sqlite3.Connection, user_id: str, typed_id: str) -> None:
    """In save()'s transaction, once the key under `user_id` is `typed_id`'s:
    the goal beside it filed with `typed_id` too, as set_goal() would file
    it now, so it goes on following the key when a link changes later. A
    goal of theirs left under another id, beside a key save() just dropped
    (typed by them, the link since changed), comes along when none of
    theirs is here, and is dropped otherwise. One here filed through a link
    since gone is another person's, and is left as it is."""
    if not _goals_exist(conn):
        return
    here = conn.execute(f"SELECT typed_id FROM {_GOALS} WHERE user_id = ?", (user_id,)).fetchone()
    if here is not None and here[0] != typed_id and resolve_identity(here[0]) != user_id:
        return
    away = [found for (found,) in conn.execute(
        f"SELECT user_id FROM {_GOALS} WHERE typed_id = ? AND user_id != ? ORDER BY set_at DESC",
        (typed_id, user_id))]
    if here is None and away:
        conn.execute(f"UPDATE {_GOALS} SET user_id = ? WHERE user_id = ?", (user_id, away.pop(0)))
    if away:
        conn.execute(f"DELETE FROM {_GOALS} WHERE user_id IN ({', '.join('?' for _ in away)})", away)
        _rebuild_goals(conn)
    conn.execute(f"UPDATE {_GOALS} SET typed_id = ? WHERE user_id = ?", (typed_id, user_id))


def set_goal(user_id: str, name: str, weight: str | None = None) -> Goal | None:
    """Keep `name`, and an armor set's `weight`, as this resolved id's goal,
    replacing theirs: None when they hold no key here (status()'s rule),
    whose typed_id the goal is filed with. One filed here through a link
    since gone, another person's, is replaced too, and the log says so, as
    save() does of a key. The caller checks the name
    (gw2_tools saves one it can plan, by its whole name). Raises
    RuntimeError while GW2_ENABLED is off, ValueError for an empty id, or
    a name or weight out of shape."""
    if not fritz_utils.GW2_ENABLED:
        raise RuntimeError("Guild Wars 2 is off (GW2_ENABLED)")
    if not user_id:
        raise ValueError("an identity is required")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > GOAL_NAME_MAX:
        raise ValueError("a goal is a legendary's name")
    if weight is not None and weight not in GOAL_WEIGHTS:
        raise ValueError("a weight is light, medium or heavy")
    name, now = name.strip(), _now()
    with _existing() as conn:
        if conn is None:
            return None
        with _immediate(conn):
            key = conn.execute("SELECT typed_id FROM gw2_keys WHERE user_id = ?", (user_id,)).fetchone()
            if key is None or resolve_identity(key[0]) != user_id:
                return None
            conn.execute(_goals_table(_GOALS))
            conn.execute(_GOALS_TYPED_INDEX)
            there = conn.execute(f"SELECT typed_id FROM {_GOALS} WHERE user_id = ?", (user_id,)).fetchone()
            unlinked = there is not None and resolve_identity(there[0]) != user_id
            conn.execute(f"DELETE FROM {_GOALS} WHERE user_id = ?", (user_id,))
            conn.execute(f"INSERT INTO {_GOALS} ({_GOAL_COLUMNS}) VALUES (?, ?, ?, ?, ?)",
                         (user_id, key[0], name, weight, now))
            if there is not None:
                _rebuild_goals(conn)
    if unlinked:
        logger.warning("gw2: a goal saved through a link that no longer holds was replaced")
    return Goal(name, weight, now)


def goal(user_id: str) -> Goal | None:
    """This resolved id's goal, by status()'s rule: only while the link that
    filed it still holds. Creates nothing."""
    if not user_id:
        return None
    with _existing() as conn:
        if conn is None or not _goals_exist(conn):
            return None
        found = conn.execute(f"SELECT typed_id, name, weight, set_at FROM {_GOALS} WHERE user_id = ?",
                             (user_id,)).fetchone()
    if found is None or resolve_identity(found[0]) != user_id:
        return None
    return Goal(*found[1:])


def clear_goal_of(user_id: str) -> bool:
    """This resolved id's goal deleted, by goal()'s rule, for a caller that
    holds the id resolved already (gw2_tools): clear_goal() would resolve
    it a second time. Whether there was one."""
    if not user_id:
        return False
    with _existing() as conn:
        if conn is None or not _goals_exist(conn):
            return False
        with _immediate(conn):
            found = conn.execute(f"SELECT typed_id FROM {_GOALS} WHERE user_id = ?", (user_id,)).fetchone()
            if found is None or resolve_identity(found[0]) != user_id:
                return False
            conn.execute(f"DELETE FROM {_GOALS} WHERE user_id = ?", (user_id,))
            _rebuild_goals(conn)
    return True


def clear_goal(typed_id: str) -> bool:
    """Delete the goal of the person presenting `typed_id`, found as forget()
    finds a key; with or without a key. Whether there was one."""
    if not typed_id:
        return False
    with _existing() as conn:
        if conn is None:
            return False
        with _immediate(conn):
            return _drop_goals(conn, typed_id)


# ── Registering a key (G4) ─────────────────────────────────────────────────

# What Fritz's tools will use, each named by what it shows. `account` is not
# here: no key without it is taken.
RECOMMENDED = {
    "characters": "your characters",
    "inventories": "your bank, materials and bags",
    "builds": "what your characters wear",
    "progression": "achievements, masteries and the Wizard's Vault",
    "unlocks": "skins, dyes and the rest of your unlocks",
    "wallet": "your wallet",
    "tradingpost": "your Trading Post orders and sales",
}
# Granted by some keys, used by nothing of Fritz's.
UNUSED = ("guilds", "pvp", "wvw")
# Before the one retry of a tokeninfo that says "invalid key": ArenaNet says
# it of valid keys at random.
INVALID_KEY_RETRY_S = 2.0
_wait = time.sleep
# What /v2/account's answer must look like before it is kept and shown.
_GUID = re.compile(r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")


def _account_name_ok(name) -> bool:
    """1-64 characters with no control or format character: C0, DEL, C1, a
    bidi override and the like would reach the host's terminal raw."""
    return (isinstance(name, str) and 1 <= len(name) <= 64
            and not any(unicodedata.category(c)[0] == "C" for c in name))


class NotAnAPIKey(gw2_client.GW2Error):
    words = ("That is not an API key. I take only an API key, made at "
             "account.arena.net/applications.")


class NoAccountPermission(gw2_client.GW2Error):
    words = ("That key lacks the account permission, which I need to know whose key it is. "
             "Make one with it at account.arena.net/applications.")


class NowhereSafe(gw2_client.GW2Error):
    words = ("I have nowhere safe to keep a key on this host: whoever runs me must set "
             "GW2_KEY_SECRET first.")


class NotWhereFritzRuns(gw2_client.GW2Error):
    words = ("The secret Fritz keeps keys under does not load here, though keys are kept "
             "under it. Run this as Fritz runs (the same Windows account, and his "
             "GW2_KEY_SECRET if he has one), or register on Discord. A new secret made "
             "here would make every kept key unusable.")


def _any_active() -> bool:
    with _existing() as conn:
        return conn is not None and conn.execute(
            "SELECT 1 FROM gw2_keys WHERE status = ? LIMIT 1", (ACTIVE,)).fetchone() is not None


def out_of_place() -> bool:
    """For a host command, plex_client's too: whether this is a process the
    brain's secret does not load in (another Windows account, or
    GW2_KEY_SECRET unset here), though keys are kept under it. Minting here
    would mark every key the brain still opens rejected."""
    return secret_box.current() is None and _any_active()


@dataclass(frozen=True)
class Registered:
    """What register() kept, and what to tell its owner about it."""

    row: Row
    missing: tuple[str, ...]     # recommended permissions the key lacks
    unused: tuple[str, ...]      # permissions it has that nothing here uses


def _plain(key) -> str:
    """The key without white space: a paste may carry some, a key has none."""
    return "".join(key.split()) if isinstance(key, str) else ""


def validate(key: str) -> tuple[str, str, tuple[str, ...]]:
    """(account GUID, account name, permissions) for a key ArenaNet accepts.

    Raises a gw2_client.GW2Error, in words fit to show, for anything else.
    Only an API key with the account permission is taken.
    """
    key = _plain(key)
    if not fritz_utils.GW2_KEY_WHOLE.fullmatch(key):
        raise gw2_client.NotAKey()
    for attempt in (1, 2):
        try:
            info = gw2_client.get("/v2/tokeninfo", key=key).data
            break
        except gw2_client.KeyNotAccepted as e:
            if attempt == 2 or e.status != 400:
                raise
            _wait(INVALID_KEY_RETRY_S)
    # Of tokeninfo, only these two: its id is half the key, and its name is
    # whatever its owner typed.
    if not isinstance(info, dict) or info.get("type") != "APIKey":
        raise NotAnAPIKey()
    granted = info.get("permissions")
    if not isinstance(granted, list):
        raise gw2_client.Unavailable()
    scopes = tuple(sorted({p for p in granted if isinstance(p, str) and p in fritz_utils.GW2_SCOPES}))
    if "account" not in scopes:
        raise NoAccountPermission()
    account = gw2_client.get("/v2/account", key=key).data
    guid = account.get("id") if isinstance(account, dict) else None
    name = account.get("name") if isinstance(account, dict) else None
    if not (isinstance(guid, str) and _GUID.fullmatch(guid)
            and _account_name_ok(name)):
        raise gw2_client.Unavailable()
    return guid, name, scopes


def register(typed_id: str, key: str) -> Registered:
    """Check `key` with ArenaNet and keep it for the person presenting
    `typed_id`, replacing any they had. Raises a gw2_client.GW2Error, in
    words fit to show, when it is not kept; RuntimeError while GW2_ENABLED
    is off."""
    if not fritz_utils.GW2_ENABLED:
        raise RuntimeError("Guild Wars 2 is off (GW2_ENABLED)")
    if not typed_id or fritz_utils.identity_problem(typed_id):
        # Kept under a spelling no surface makes, a key would be nobody's:
        # not even /forget all would reach it.
        raise ValueError("an identity a surface presents is required")
    try:
        # Before ArenaNet is asked: a key that cannot be kept is not checked.
        if not secret_box.can_keep():
            raise NowhereSafe()
        if _MUST_EXIST and out_of_place():
            raise NotWhereFritzRuns()
        try:
            guid, name, scopes = validate(key)
        except httpx.HTTPError:
            # A timeout or a dropped connection, never with its URL.
            raise gw2_client.Unavailable() from None
        try:
            row = save(typed_id, _plain(key), account_guid=guid, account_name=name,
                       permissions=scopes)
        except secret_box.NoSecret:
            raise NowhereSafe() from None
    except gw2_client.GW2Error as e:
        METRICS.increment("gw2.register.refused")
        audit_log("gw2_register_refused", user_id=resolve_identity(typed_id),
                  result=type(e).__name__)
        raise
    METRICS.increment("gw2.register.ok")
    audit_log("gw2_registered", user_id=row.user_id, scopes=len(scopes), result="ok")
    return Registered(row, tuple(s for s in RECOMMENDED if s not in scopes),
                      tuple(s for s in UNUSED if s in scopes))


def _listed(words) -> str:
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


_REVOKE = "Only deleting it at account.arena.net/applications revokes it."
# Said ahead of a status when ask_again() took a key back.
TAKEN_BACK = "ArenaNet takes your key again, so I am using it again."


def describe(done: Registered, *, again: str, shown=str) -> str:
    """What register() did, for the person who asked: never the key, only its
    last four characters. `again` is how they register (a command), `shown`
    makes the account's name safe where it is shown (Discord's markdown)."""
    row = done.row
    lines = [f"I have your key for {shown(row.account_name)}, ending in {row.key_hint}. "
             f"It allows {_listed(row.permissions)}."]
    if done.missing:
        lines.append("It lacks " + _listed(f"{s} ({RECOMMENDED[s]})" for s in done.missing)
                     + ". Permissions are fixed when a key is made: to add one, make a new key "
                     f"and register it with {again}.")
    if done.unused:
        lines.append(f"It also allows {_listed(done.unused)}, which I never use. A key made "
                     "just for me, with only what I need, is the safer thing to give me.")
    lines.append(_REVOKE)
    return "\n".join(lines)


def describe_row(row: Row | None, *, user_id: str, again: str, shown=str) -> str:
    """A person's key as /gw2 status and the host's status show it: `row`
    from status_of(), `user_id` the caller resolved. A row kept under another
    id is one no turn uses, said like a key whose secret is gone."""
    if row is None:
        return f"I hold no Guild Wars 2 key of yours. {again} gives me one."
    lines = [f"Your key for {shown(row.account_name)}, ending in {row.key_hint}, "
             f"registered {row.created_at[:10]}. It allows {_listed(row.permissions)}."]
    if usable(row) and row.user_id == user_id and resolve_identity(row.typed_id) == row.user_id:
        missing = [s for s in RECOMMENDED if s not in row.permissions]
        if missing:
            lines.append(f"It lacks {_listed(missing)}.")
        if row.fail_count and row.first_fail_at:
            lines.append(f"ArenaNet has refused it since {row.first_fail_at[:10]}. I try it again "
                         "now and then, and stop using it after a day of that.")
    else:
        if row.status == REJECTED and row.first_fail_at and row.secret_id == secret_box.current_id():
            # Not when its secret is gone: that, not ArenaNet, is why.
            lines.append(f"ArenaNet has refused it since {row.first_fail_at[:10]}.")
        lines.append(f"I can no longer use it. Register it again, or a new one, with {again}.")
    lines.append(_REVOKE)
    return "\n".join(lines)


def describe_forget(done: Forgot) -> str:
    """What forget() did, for the person who asked."""
    if not done.dropped:
        return "I hold no Guild Wars 2 key of yours." + (" I have deleted the goal you saved." if done.goal else "")
    said = (f"I have deleted your Guild Wars 2 key{' and the goal you saved' if done.goal else ''}. {_REVOKE} "
            "What I told you from it before stays in our conversation until that is forgotten too "
            "(/forget conversation on Discord).")
    if not done.wal_clean:
        said += (" A trace of it may stay in my database files for a while, until SQLite next "
                 "copies its journal back into them.")
    return said


# ── The host command (G4) ──────────────────────────────────────────────────


def _host_register(identity: str) -> str:
    return f"python gw2_store.py register {identity}"
# What the probe asks for by name: collections whose size "1,234 of 10,689"
# would come from X-Result-Total, and the parts of an account G5 will read.
_PROBE_COLLECTIONS = ("skins", "colors", "minis", "gliders", "mailcarriers", "finishers",
                      "outfits", "recipes", "titles", "home/nodes", "home/cats")
_PROBE_SHAPES = (("tokeninfo", "/v2/tokeninfo", None),
                 ("account", "/v2/account", None),
                 ("characters (ids=all)", "/v2/characters", {"ids": "all"}),
                 ("wallet", "/v2/account/wallet", None),
                 ("vault: daily", "/v2/account/wizardsvault/daily", None),
                 ("vault: weekly", "/v2/account/wizardsvault/weekly", None),
                 ("vault: special", "/v2/account/wizardsvault/special", None),
                 ("legendary armory", "/v2/account/legendaryarmory", None))
# A request for each permission a key may lack, for the 403 it gets.
_PROBE_SCOPED = (("pvp", "/v2/pvp/stats"), ("tradingpost", "/v2/commerce/transactions/current/buys"),
                 ("wallet", "/v2/account/wallet"), ("unlocks", "/v2/account/skins"),
                 ("progression", "/v2/account/achievements"), ("inventories", "/v2/account/bank"),
                 ("characters", "/v2/characters"))
_FIELD = re.compile(r"[a-z_][a-z0-9_]{0,40}")


def _shape(value, depth: int = 0) -> str:
    """What `value` is made of, field names and types, and never a value: a
    key that is not plainly a field name is shown as <key>. The elements of a
    list are merged into one shape, so forty bags read as one bag."""
    if depth > 8:
        return "..."
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return type(value).__name__
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "[" + _union(value, depth + 1) + "]" if value else "[]"
    if isinstance(value, dict):
        return _merged([value], depth)
    return type(value).__name__


def _union(values: list, depth: int) -> str:
    """One shape for many values: objects merged field by field, lists'
    elements pooled, anything else by type."""
    dicts = [v for v in values if isinstance(v, dict)]
    pooled = [x for v in values if isinstance(v, list) for x in v]
    kinds = [_merged(dicts, depth)] if dicts else []
    if any(isinstance(v, list) for v in values):
        kinds.append("[" + _union(pooled, depth + 1) + "]" if pooled else "[]")
    kinds += [_shape(v, depth) for v in values if not isinstance(v, (dict, list))]
    return " | ".join(dict.fromkeys(kinds))


def _merged(dicts: list, depth: int) -> str:
    fields: dict = {}
    for d in dicts:
        for k, v in d.items():
            name = k if isinstance(k, str) and _FIELD.fullmatch(k) else "<key>"
            fields.setdefault(name, []).append(v)
    return "{" + ", ".join(f"{name}: {_union(fields[name], depth + 1)}" for name in sorted(fields)) + "}"


def probe(key: str, out=print) -> None:
    """The plan's experiments (§ Experiments), with a real key: shapes at the
    pinned schema, collection sizes against X-Result-Total, and the 403 for a
    missing permission. Says field names, types, counts of public collections
    and how G2's client reads that 403 (the permissions it names, or the
    error's class), never ArenaNet's own words nor a value of the account's."""
    scopes = ()
    for label, path, params in _PROBE_SHAPES:
        try:
            data = gw2_client.get(path, key=key, params=params).data
        except gw2_client.GW2Error as e:
            out(f"{label}: {type(e).__name__}: {e}")
            continue
        except httpx.HTTPError as e:
            out(f"{label}: {type(e).__name__}")
            continue
        if path == "/v2/tokeninfo" and isinstance(data, dict):
            scopes = tuple(p for p in data.get("permissions") or () if p in fritz_utils.GW2_SCOPES)
            out(f"permissions: {', '.join(sorted(scopes))}")
        if path == "/v2/characters" and isinstance(data, list):
            out(f"characters carry bags: {any(isinstance(c, dict) and 'bags' in c for c in data)}")
        out(f"{label}: {_shape(data)}")
    for name in _PROBE_COLLECTIONS:
        path = f"/v2/{name}"
        try:
            ids = gw2_client.get(path).data
            total = gw2_client.total(path)
        except (gw2_client.GW2Error, httpx.HTTPError) as e:
            out(f"{name}: {type(e).__name__}")
            continue
        out(f"{name}: {len(ids) if isinstance(ids, list) else '?'} ids, X-Result-Total {total}")
    lacking = [(scope, path) for scope, path in _PROBE_SCOPED if scope not in scopes]
    if not lacking:
        out("403: the key has every permission asked about, so there is none to see")
    for scope, path in lacking[:1]:
        try:
            gw2_client.get(path, key=key)
            out(f"403 for {scope}: none; the request was answered")
        except gw2_client.ScopeMissing as e:
            out(f"403 for {scope}: read as missing {', '.join(e.scopes) or 'nothing named'}")
        except (gw2_client.GW2Error, httpx.HTTPError) as e:
            out(f"403 for {scope}: {type(e).__name__}")


def _main(argv: list[str]) -> int:
    import argparse
    import getpass

    parser = argparse.ArgumentParser(
        prog="python gw2_store.py",
        description="Guild Wars 2 keys, on this host. Run it beside the brain; it uses the "
                    "same fritz.db and never makes one.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, what in (("register", "check a key with ArenaNet and keep it (asked for, never shown)"),
                       ("status", "show the key kept for someone, without the key"),
                       ("forget", "delete the key kept for someone"),
                       ("probe", "the plan's experiments with someone's kept key: shapes only")):
        commands.add_parser(name, help=what).add_argument(
            "identity", help="who, as Fritz knows them: discord-<id>, telegram-<id>, desktop-<name>")
    args = parser.parse_args(argv)

    global _MUST_EXIST
    _MUST_EXIST = True
    # DB_NAME is relative to the working directory, and the brain's is this
    # one: the same fritz.db, wherever this is started from. Run as a
    # script, this already happened before fritz_utils was imported.
    os.chdir(fritz_utils.BRAIN_FOLDER)
    db = os.path.abspath(fritz_utils.SCHEDULE_DB)
    why = fritz_utils.identity_problem(args.identity)
    if why:
        # Stricter than <platform>-<id>: a key kept for Discord-1 or
        # desktop-NICK-PC is one no surface reaches, /forget all included.
        print(f"{fritz_utils.said_identity(args.identity)} {why}. It is not an identity of Fritz's: "
              "they look like discord-<id>, telegram-<id> or desktop-<name>.")
        return 2
    if not os.path.exists(db):
        print(f"There is no database at {db}. Start Fritz once, or set DB_NAME as he has it.")
        return 1
    print(f"Database: {db}")
    resolved = resolve_identity(args.identity)
    if resolved != args.identity:
        print(f"{args.identity} is linked to {resolved} (IDENTITY_LINKS): the key is {resolved}'s.")

    if args.command == "register":
        if not fritz_utils.GW2_ENABLED:
            print("GW2_ENABLED is off, so no key is kept. Turn it on where Fritz reads his settings.")
            return 1
        key = getpass.getpass("Guild Wars 2 API key (it is not shown): ")
        try:
            done = register(args.identity, key)
        except gw2_client.GW2Error as e:
            print(e)
            return 1
        print(describe(done, again=_host_register(args.identity)))
        return 0
    if args.command == "status":
        if ask_again(resolved):
            print(TAKEN_BACK)
        print(describe_row(status_of(args.identity), user_id=resolved, again=_host_register(args.identity)))
        return 0
    if args.command == "forget":
        print(describe_forget(forget(args.identity)))
        return 0
    key = key_for(resolved)
    if key is None:
        print(f"There is no usable key for {resolved}. Register one first: {_host_register(args.identity)}.")
        return 1
    probe(key)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
