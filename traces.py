"""
Deleted means gone from the files as well.

SQLite gives the room of a deleted row back and leaves its words standing in
it, there for anybody who opens the file (a backup, a synced folder, another
account on the PC) until something else needs the room. And Chroma keeps
whatever was added in a queue of its own, as whole rows, until about a
thousand more have come.

So a forget marks each database it deletes from, and a marked one is written
afresh, without what is gone (VACUUM): each night, and as he starts. Not at
once, because it holds up everybody who writes to it meanwhile. Guild Wars 2
keys don't wait for that (gw2_store).

Nor does a forget reach the copies the desktop app has made of his files,
which are somebody's way back: `copies` says which there are, so that whoever
is forgotten can be told.
"""
import contextlib
import glob
import logging
import os
import sqlite3
import threading
import uuid
from typing import NamedTuple

import fritz_utils

logger = logging.getLogger(__name__)

_CHROMA = "chroma.sqlite3"
_BUSY_S = 10
# How long the desktop app keeps the copies it makes before an update
# (BACKUPS_MOST in brain_host.rs), as people are told.
COPIES_DAYS = 30

_lock = threading.Lock()


def _mark(database: str) -> str:
    return database + ".untidy"


def _leave_mark(database: str) -> None:
    if not os.path.isfile(database):
        return
    try:
        # Another each time, so that tidy() knows one left while it worked.
        with _lock, open(_mark(database), "w", encoding="ascii") as f:
            f.write(uuid.uuid4().hex)
    except OSError as e:
        logger.warning("What was forgotten may stay readable in %s: it couldn't be marked (%s)", database, e)


@contextlib.contextmanager
def left_in(database: str):
    """Around a forget that deletes from `database`. Marked before it too, in
    case he is ended in the middle."""
    _leave_mark(database)
    try:
        yield
    finally:
        _leave_mark(database)


def left_in_chroma(folder: str):
    return left_in(os.path.join(folder, _CHROMA))


# Take out of Chroma's queue each entry that a later one deletes (operation 3),
# and nothing else.
#
# Never by age: until Chroma writes its index to the disk, the queue is the only
# copy of everybody's vectors. And never the last of the queue, nor that
# something was deleted. Chroma numbers the next entry after the last one there
# is, and reads none whose number it has had: with the last ones gone it passes
# over whatever comes next, a memory or a delete. One added again since is a
# later entry, and stays.
_DROP_CANCELLED = """
    DELETE FROM embeddings_queue WHERE seq_id IN (
        SELECT entry.seq_id FROM embeddings_queue AS entry
        JOIN (SELECT topic, id, MAX(seq_id) AS last FROM embeddings_queue WHERE operation = 3 GROUP BY topic, id) AS deleted
        ON deleted.topic = entry.topic AND deleted.id = entry.id
        WHERE entry.operation != 3 AND entry.seq_id < deleted.last)
"""
# Chroma lists every field its entries ever had, by name, and a memory's is
# made of its first words (agent_tools.add_memory). The names no entry has any
# more go; its own ("#document") stay. One it misses it takes for ordinary.
_DROP_NAMES = """
    UPDATE collections SET schema_str = json_set(schema_str, '$.keys', json((
        SELECT json_group_object(field.key, json(field.value)) FROM json_each(collections.schema_str, '$.keys') AS field
        WHERE field.key LIKE '#%' OR field.key IN (SELECT key FROM embedding_metadata))))
    WHERE json_type(schema_str, '$.keys') = 'object'
"""
# Its word index keeps the words of deleted rows until its parts are merged.
_MERGE_WORDS = "INSERT INTO embedding_fulltext_search(embedding_fulltext_search) VALUES ('optimize')"


def _run_alone(conn: sqlite3.Connection, statement: str) -> None:
    """One statement, by itself, on a connection without transactions.

    The only way to write to Chroma's file from here. Chroma waits for its
    lock holding Python's own (the GIL), and for as long as it takes: a
    transaction of several statements, or a SELECT read a row at a time, needs
    Python in between to come to its end and let the lock go, and he would
    stand still for good. One statement comes to its end inside SQLite.
    """
    try:
        conn.execute(statement)
    except sqlite3.OperationalError as e:
        # A Chroma that keeps its things otherwise.
        if not str(e).startswith(("no such table", "no such column")):
            raise


def drop_queued(folder: str) -> None:
    """Take out of the queue of the Chroma store in `folder` what has been
    deleted from it. At once, if the store has a moment: else it is left to
    tidy(), which does it as well."""
    database = os.path.join(folder, _CHROMA)
    if not os.path.isfile(database):
        return
    try:
        with contextlib.closing(_open(database)) as conn:
            _run_alone(conn, _DROP_CANCELLED)
    except sqlite3.Error as e:
        logger.warning("What was forgotten stays in Chroma's queue until it is tidied: %s", e)


def _open(database: str) -> sqlite3.Connection:
    conn = sqlite3.connect(database, timeout=_BUSY_S, isolation_level=None)
    conn.execute("PRAGMA secure_delete = ON").fetchall()
    return conn


def tidy() -> None:
    """Write each marked database afresh. One that is busy keeps its mark, and
    is tried again the next time."""
    databases = {os.path.abspath(path) for path in (
        fritz_utils.CHAT_DB_NAME, fritz_utils.SCHEDULE_DB, os.path.join(fritz_utils.CHROMA_DB_PATH, _CHROMA))}
    for database in sorted(databases):
        mark = _mark(database)
        try:
            if not os.path.isfile(mark) or not os.path.isfile(database):
                continue
            with open(mark, encoding="ascii") as f:
                left = f.read()
            if not _write_afresh(database):
                logger.info("%s still holds traces of what was forgotten: it was being read", database)
                continue
            with _lock:
                with open(mark, encoding="ascii") as f:
                    again = f.read() != left
                if not again:
                    os.remove(mark)
            logger.info("Written afresh, without what was forgotten: %s", database)
        except (OSError, sqlite3.Error) as e:
            logger.warning("%s still holds traces of what was forgotten: %s", database, e)


def _write_afresh(database: str) -> bool:
    """Whether nothing deleted is left in it, nor in its log."""
    with contextlib.closing(_open(database)) as conn:
        if os.path.basename(database) == _CHROMA:
            for statement in (_DROP_CANCELLED, _DROP_NAMES, _MERGE_WORDS):
                _run_alone(conn, statement)
        _run_alone(conn, "VACUUM")
        return not conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()[0][0]


class Copies(NamedTuple):
    """The folders with copies of his files the desktop app has made."""
    # Before an update: his database, deleted after COPIES_DAYS.
    updates: list[str]
    # Before another's brain was brought over, and before what he kept for the
    # desk became its owner's: that, and his memories. The owner's to delete.
    moves: list[str]


def copies() -> Copies:
    """Those there are now. Only the desktop app makes any."""
    if not fritz_utils.FRITZ_HOME:
        return Copies([], [])
    home = os.path.abspath(fritz_utils.FRITZ_HOME)
    kept = os.path.join(glob.escape(home), "backups")
    return Copies(
        [os.path.join(home, "backups")] if glob.glob(os.path.join(kept, "*.db")) else [],
        sorted(glob.glob(os.path.join(kept, "before-bringing-*"))
               + glob.glob(os.path.join(glob.escape(os.path.dirname(home)), "before-link-*"))))
