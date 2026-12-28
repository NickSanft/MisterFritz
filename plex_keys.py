"""Fritz's sign-in to Plex, at rest (plans/29-plex-watch-together.md, C1).

One row in fritz.db's `plex_sign_in`: the owner's, and there is one of it, as
there is one Plex server. It holds, sealed by secret_box in one piece:

- the private key he signs with. Whoever has it can ask plex.tv for a token
  for as long as the owner leaves Fritz among their devices, so it is the
  most worth of the three;
- the account's token, for plex.tv: seven days, renewed with that key;
- the server's own key, for the server alone.

In the clear beside them: the identifier Plex knows him by, made once and kept
through every sign-in, so that he is one device in the owner's list and not
one for each; and the `kid`, the name of the key pair, which tells one sign-in
from the next.

- **Nothing is made until he is let in.** Only save() makes the table.
- **A sign-out holds.** What is renewed is kept with keep(), which writes only
  while the row is still the same sign-in's: a renewal that was under way in
  another thread, or in the host command's process, can't bring back what was
  dropped meanwhile.
- **One secret for all he seals.** It is Guild Wars 2's (secret_box), made
  here if there is none yet, under its rule: the keys sealed under another are
  marked rejected in the same transaction. A row whose secret is gone opens
  for nobody, and reads as no sign-in at all.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import fritz_utils
import gw2_store
import secret_box
from observability import audit_log

logger = logging.getLogger(__name__)

# Whom the row is sealed for: a sealed Guild Wars 2 key put in its place, or
# this one in that one's, doesn't open.
_OWNER = "plex"
_TABLE = """CREATE TABLE IF NOT EXISTS plex_sign_in (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    client_id  TEXT NOT NULL,
    kid        TEXT,
    sealed     TEXT,
    updated_at TEXT NOT NULL
)"""

NoSecret, can_keep = secret_box.NoSecret, secret_box.can_keep


@dataclass(frozen=True, repr=False)
class Keys:
    """What he is let in with. None of it is ever shown, its repr included."""

    client: str         # the identifier Plex knows him by
    kid: str            # the key pair's name
    seed: str           # its private half, in hex
    account: str = ""   # the token for plex.tv
    server: str = ""    # the server's own key

    def __repr__(self) -> str:
        return "<plex_keys.Keys>"


@contextlib.contextmanager
def _connect():
    """Closed after use, secure_delete on: what is dropped or replaced is
    zeroed in the file. Autocommit, so that each write below is a transaction
    it says itself."""
    conn = sqlite3.connect(fritz_utils.SCHEDULE_DB, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete=ON")
        yield conn
    finally:
        conn.close()


def _row() -> tuple | None:
    """(client_id, kid, sealed), or None: makes neither the file nor the table."""
    if not os.path.exists(fritz_utils.SCHEDULE_DB):
        return None
    with _connect() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'plex_sign_in'").fetchone():
            return None
        return conn.execute("SELECT client_id, kid, sealed FROM plex_sign_in WHERE id = 1").fetchone()


def client_id() -> str:
    """The identifier Plex knows him by: the one kept, or a new one, which is
    kept with the first sign-in."""
    row = _row()
    return row[0] if row else str(uuid.uuid4())


def load() -> Keys | None:
    """The sign-in, or None: there is none, or its secret is gone."""
    row = _row()
    if row is None or not row[2]:
        return None
    # Read again if it doesn't open: the host command may have made a new
    # secret for it since the brain read the old one.
    for fresh in (False, True):
        box = secret_box.current(fresh=fresh)
        opened = box.open(row[2], _OWNER) if box is not None else None
        if opened is not None:
            break
    try:
        return Keys(**json.loads(opened)) if opened is not None else None
    except (ValueError, TypeError):     # another version's, which kept something else
        return None


def out_of_place() -> bool:
    """Whether there is a sign-in that doesn't open here: its secret is lost,
    or this isn't where Fritz runs."""
    row = _row()
    return bool(row and row[2]) and load() is None


def _sealed(box: secret_box.Box, keys: Keys) -> str:
    return box.seal(_OWNER, json.dumps(asdict(keys)))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(keys: Keys) -> None:
    """Keep a new sign-in in place of any other. Raises NoSecret where there
    is nothing to seal it with and nothing can be made."""
    made: list[tuple[str, int]] = []
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        # A secret made for this is taken back if it isn't kept, while the
        # write lock still keeps everybody else from sealing under it.
        with gw2_store.writing(conn, on_rollback=lambda: [secret_box.unmint(new) for new, _ in made]):
            conn.execute(_TABLE)
            box = secret_box.current(fresh=True) or secret_box.mint(
                lambda new: made.append((new, gw2_store.sealed_under_another(conn, new))))
            conn.execute(
                """INSERT INTO plex_sign_in (id, client_id, kid, sealed, updated_at) VALUES (1, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET client_id = excluded.client_id, kid = excluded.kid,
                       sealed = excluded.sealed, updated_at = excluded.updated_at""",
                (keys.client, keys.kid, _sealed(box, keys), _now()))
        gw2_store.checkpoint(conn)
    for secret_id, rejected in made:
        audit_log("gw2_secret_replaced", secret_id=secret_id, rejected=rejected)
    audit_log("plex_signed_in")


def keep(keys: Keys) -> bool:
    """Keep what was renewed of the sign-in `keys` is of. False, and nothing
    written, if that one was dropped or replaced meanwhile, or the database is
    busy for longer than a write waits: what was renewed is as good unkept,
    and is asked for again the next time."""
    box = secret_box.current()
    if box is None or _row() is None:
        return False
    try:
        with _connect() as conn:
            return conn.execute("UPDATE plex_sign_in SET sealed = ?, updated_at = ? "
                                "WHERE id = 1 AND kid = ? AND sealed IS NOT NULL",
                                (_sealed(box, keys), _now(), keys.kid)).rowcount > 0
    except sqlite3.Error as e:
        logger.warning("plex: what was renewed could not be kept (%s)", type(e).__name__)
        return False


@dataclass(frozen=True)
class Dropped:
    was_in: bool
    # False when a reader kept the journal from being emptied: what was sealed
    # may stay in it until SQLite next copies it back.
    wiped: bool = True


def drop() -> Dropped:
    """Sign him out here: every key goes, the identifier stays. The owner's
    list of devices at Plex still names him until they take him off it, but
    nothing here can use that any more."""
    if _row() is None:
        return Dropped(False)
    with _connect() as conn:
        was_in = conn.execute("UPDATE plex_sign_in SET kid = NULL, sealed = NULL, updated_at = ? "
                              "WHERE id = 1 AND sealed IS NOT NULL", (_now(),)).rowcount > 0
        done = Dropped(was_in, gw2_store.checkpoint(conn))
    if was_in:
        audit_log("plex_signed_out")
    return done
