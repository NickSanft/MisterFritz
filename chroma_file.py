"""Work on Chroma's files, in a process of its own.

Chroma brings an SQLite of its own, and Python has another. On Linux and macOS
two of them in one process don't see each other's locks, and either one closing
the database lets go of the other's: both write at once, and the file is spoilt
(sqlite.org/howtocorrupt.html, 2.2.1). Between two processes the locks hold. So
while he runs nothing in Fritz's own process opens this file but Chroma, and
traces.py has this file run as a program (run, below). On Windows they would
hold in one process too; it is done the same way everywhere, to be tried
everywhere.

It imports nothing but Python's own library, to start quickly.
"""
from __future__ import annotations

import contextlib
import glob
import os
import sqlite3
import struct
import subprocess
import sys
import time

NAME = "chroma.sqlite3"
# The longest one may take. Ended in the middle, the next to open the file puts
# it back as it was.
_MOST_S = 600

# Take out of Chroma's queue each entry that a later one deletes (operation 3),
# and nothing else.
#
# Never by age: until Chroma writes its index to the disk, the queue is the only
# copy of everybody's vectors. And never the last of the queue, nor that
# something was deleted. Chroma numbers the next entry after the last one there
# is, and reads none whose number it has had: with the last ones gone it passes
# over whatever comes next, a memory or a delete. One added again since is a
# later entry, and stays.
DROP_CANCELLED = """
    DELETE FROM embeddings_queue WHERE seq_id IN (
        SELECT entry.seq_id FROM embeddings_queue AS entry
        JOIN (SELECT topic, id, MAX(seq_id) AS last FROM embeddings_queue WHERE operation = 3 GROUP BY topic, id) AS deleted
        ON deleted.topic = entry.topic AND deleted.id = entry.id
        WHERE entry.operation != 3 AND entry.seq_id < deleted.last)
"""
# Chroma lists every field its entries ever had, by name, and a memory's is
# made of its first words (agent_tools.add_memory). The names no entry has any
# more go; its own ("#document") stay. One it misses it takes for ordinary.
DROP_NAMES = """
    UPDATE collections SET schema_str = json_set(schema_str, '$.keys', json((
        SELECT json_group_object(field.key, json(field.value)) FROM json_each(collections.schema_str, '$.keys') AS field
        WHERE field.key LIKE '#%' OR field.key IN (SELECT key FROM embedding_metadata))))
    WHERE json_type(schema_str, '$.keys') = 'object'
"""
# Its word index keeps the words of deleted rows until its parts are merged.
MERGE_WORDS = "INSERT INTO embedding_fulltext_search(embedding_fulltext_search) VALUES ('optimize')"

JOBS = {"drop": (DROP_CANCELLED,), "afresh": (DROP_CANCELLED, DROP_NAMES, MERGE_WORDS, "VACUUM")}


# The files of an index of vectors, in a folder of its own beside the database.
# Chroma makes them with room for a hundred, and writes that room as it finds it
# in Fritz's memory: whatever words were there before. Until some thousand
# entries have come it counts none in them, and reads nothing there.
_INDEX_FILES = ("data_level0.bin", "length.bin")
# Its header (hnswlib's): a version, two sizes, how many it counts, and the rest.
_HEADER = struct.Struct("<i3Q72x")
# What was added a moment ago is in its index by then, and that is on the disk
# if it was due: Chroma lets go of the database before it does either. It takes
# a tenth of a second for some thousands.
_SETTLED_S = 0.5


class Refused(Exception):
    """It wasn't done. Says why."""


def work(job: str, database: str, wait_s: float) -> None:
    """Do `job` to `database`, waiting `wait_s` at most for whoever has it.

    A statement at a time, none in a transaction with another: Chroma waits for
    the file with the whole of Fritz held (it keeps Python's lock, the GIL),
    and so gets its turn in between."""
    with contextlib.closing(sqlite3.connect(database, timeout=wait_s, isolation_level=None)) as conn:
        conn.execute("PRAGMA secure_delete = ON").fetchall()
        for statement in JOBS[job]:
            try:
                conn.execute(statement)
            except sqlite3.OperationalError as e:
                # A Chroma that keeps its things otherwise.
                if not str(e).startswith(("no such table", "no such column")):
                    raise
        if job == "afresh":
            _clear_unwritten(conn, os.path.dirname(os.path.abspath(database)))
        if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()[0][0]:
            raise sqlite3.OperationalError("it was being read")


def _unwritten(folder: str) -> dict[str, int]:
    """The files that no vector is counted in yet, and are not empty for all
    that: each with when it was last written."""
    found = {}
    for header in glob.glob(os.path.join(glob.escape(folder), "*", "header.bin")):
        with open(header, "rb") as f:
            head = f.read()
        if len(head) != _HEADER.size:
            continue
        version, _, _, count = _HEADER.unpack(head)
        if version != 1 or count:
            continue
        for path in (os.path.join(os.path.dirname(header), name) for name in _INDEX_FILES):
            with contextlib.suppress(FileNotFoundError), open(path, "rb") as f:
                if f.read().strip(b"\0"):
                    found[path] = os.stat(path).st_mtime_ns
    return found


def _clear_unwritten(conn: sqlite3.Connection, folder: str) -> None:
    """Clear them, while nobody can add what would have Chroma write them."""
    if not _unwritten(folder):
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        before = _unwritten(folder)
        time.sleep(_SETTLED_S)
        if _unwritten(folder) != before:
            raise sqlite3.OperationalError("its index was being written")
        for path in before:
            with open(path, "r+b") as f:
                f.write(bytes(os.path.getsize(path)))
    finally:
        conn.execute("ROLLBACK")


def run(job: str, database: str, wait_s: float) -> None:
    """`work`, in a process of its own. Raises Refused."""
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-S", os.path.abspath(__file__), job, database, str(wait_s)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=_MOST_S,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise Refused(f"no program could do it ({type(e).__name__})") from e
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise Refused(said[-1] if said else f"exit code {done.returncode}")


if __name__ == "__main__":
    try:
        work(sys.argv[1], sys.argv[2], float(sys.argv[3]))
    except (sqlite3.Error, OSError) as why:
        sys.exit(str(why))
