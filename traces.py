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

import chroma_file
import fritz_utils

logger = logging.getLogger(__name__)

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
    return left_in(os.path.join(folder, chroma_file.NAME))


def drop_queued(folder: str) -> None:
    """Take out of the queue of the Chroma store in `folder` what has been
    deleted from it. At once, if the store has a moment: else it is left to
    tidy(), which does it as well."""
    database = os.path.join(folder, chroma_file.NAME)
    if not os.path.isfile(database):
        return
    try:
        chroma_file.run("drop", database, _BUSY_S)
    except chroma_file.Refused as e:
        logger.warning("What was forgotten stays in Chroma's queue until it is tidied: %s", e)


def tidy() -> None:
    """Write each marked database afresh. One that is busy keeps its mark, and
    is tried again the next time."""
    databases = {os.path.abspath(path) for path in (
        fritz_utils.CHAT_DB_NAME, fritz_utils.SCHEDULE_DB, os.path.join(fritz_utils.CHROMA_DB_PATH, chroma_file.NAME))}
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
        except (OSError, sqlite3.Error, chroma_file.Refused) as e:
            logger.warning("%s still holds traces of what was forgotten: %s", database, e)


def _write_afresh(database: str) -> bool:
    """Whether nothing deleted is left in it, nor in its log."""
    if os.path.basename(database) == chroma_file.NAME:
        chroma_file.run("afresh", database, _BUSY_S)
        return True
    with contextlib.closing(sqlite3.connect(database, timeout=_BUSY_S, isolation_level=None)) as conn:
        conn.execute("PRAGMA secure_delete = ON").fetchall()
        conn.execute("VACUUM main")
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
