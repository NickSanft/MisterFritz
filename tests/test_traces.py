"""
Deleted means gone from the files as well: searched for, byte by byte, in what
is on the disk. /forget all left a person's memories as whole rows in Chroma's
queue, and their conversation in the room SQLite had given back.
"""
import contextlib
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chromadb

import bot_commands
import chroma_file
import fritz_utils
import identity_store
import privacy
import relay_store
import storage
import traces
import workspace_store

SECRET = "penicillin-zanzibar"
REPO = Path(traces.__file__).parent


def _vector(seed):
    dice = random.Random(seed)
    return [dice.random() for _ in range(32)]


class _Vectorstore:
    """The part of langchain's Chroma that delete_namespace uses, on a real
    collection, with vectors nobody had to ask a model for."""

    def __init__(self, folder):
        self.collection = chromadb.PersistentClient(path=folder).get_or_create_collection("langchain_store")

    def get(self, **kwargs):
        return self.collection.get(**kwargs)

    def delete(self, ids):
        self.collection.delete(ids=ids)


class _Files(unittest.TestCase):
    def setUp(self):
        # Chroma keeps its files open for as long as the process lasts.
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.db, self.chroma = os.path.join(self.folder, "fritz.db"), os.path.join(self.folder, "chroma")
        for module, name, value in ((fritz_utils, "CHAT_DB_NAME", self.db), (fritz_utils, "SCHEDULE_DB", self.db),
                                    (fritz_utils, "CHROMA_DB_PATH", self.chroma), (privacy, "CHAT_DB_NAME", self.db)):
            stub = patch.object(module, name, value)
            stub.start()
            self.addCleanup(stub.stop)

    def found(self, words=SECRET):
        """How often they are in each file."""
        counts = {}
        for path in Path(self.folder).rglob("*"):
            if path.is_file() and (n := path.read_bytes().count(words.encode())):
                counts[path.name] = n
        return counts

    def marks(self):
        return sorted(path.name for path in Path(self.folder).rglob("*.untidy"))


class TestTheConversation(_Files):
    def setUp(self):
        super().setUp()
        # As his checkpointer has it: open for as long as he runs, with a log.
        self.brain = sqlite3.connect(self.db)
        self.addCleanup(self.brain.close)
        self.brain.execute("PRAGMA journal_mode = WAL")
        for table in ("checkpoints", "writes"):
            self.brain.execute(f"CREATE TABLE {table} (thread_id TEXT, n INTEGER, words TEXT, PRIMARY KEY (thread_id, n))")
            for n in range(60):
                self.brain.execute(f"INSERT INTO {table} VALUES ('discord-1', ?, ?)", (n, f"{SECRET} {n} " + "x" * (90 * n)))
                self.brain.execute(f"INSERT INTO {table} VALUES ('discord-2', ?, ?)", (n, f"kept-words {n} " + "y" * 200))
        self.brain.commit()

    def test_nothing_is_left_of_it_once_the_files_are_tidied(self):
        self.assertGreater(sum(self.found().values()), 100)
        self.assertEqual(privacy.forget_conversation("discord-1"), 120)
        self.assertEqual(self.marks(), ["fritz.db.untidy"])
        traces.tidy()
        self.assertEqual((self.found(), self.marks()), ({}, []))
        self.assertEqual(self.brain.execute("SELECT COUNT(*) FROM checkpoints").fetchone(), (60,))
        self.assertEqual(self.brain.execute("PRAGMA integrity_check").fetchone(), ("ok",))

    def test_a_reader_in_the_way_leaves_it_marked(self):
        privacy.forget_conversation("discord-1")
        with contextlib.closing(sqlite3.connect(self.db)) as reader, patch.object(traces, "_BUSY_S", 0.2):
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM writes").fetchone()
            traces.tidy()
            self.assertEqual(self.marks(), ["fritz.db.untidy"])
        traces.tidy()
        self.assertEqual((self.found(), self.marks()), ({}, []))

    def test_a_writer_in_the_way_too(self):
        privacy.forget_conversation("discord-1")
        with contextlib.closing(sqlite3.connect(self.db)) as writer, patch.object(traces, "_BUSY_S", 0.2), \
                self.assertLogs("traces", level="WARNING"):
            writer.execute("BEGIN IMMEDIATE")
            traces.tidy()
        self.assertEqual(self.marks(), ["fritz.db.untidy"])

    def test_one_forgotten_while_it_is_tidied_is_for_the_next_time(self):
        privacy.forget_conversation("discord-1")
        real = traces._write_afresh

        def meanwhile(database):
            done = real(database)
            privacy.forget_conversation("discord-2")
            return done

        with patch.object(traces, "_write_afresh", side_effect=meanwhile):
            traces.tidy()
        self.assertEqual(self.marks(), ["fritz.db.untidy"])
        traces.tidy()
        self.assertEqual((self.found("kept-words"), self.marks()), ({}, []))

    def test_a_turn_waits_while_his_database_is_written_afresh(self):
        """Some seconds, when it is large, and SQLite gives up after five."""
        import mister_fritz
        (waits,) = mister_fritz.checkpointer.conn.execute("PRAGMA busy_timeout").fetchone()
        self.assertGreaterEqual(waits, 60_000)

    def test_nothing_forgotten_nothing_written(self):
        with patch.object(traces, "_write_afresh") as afresh:
            traces.tidy()
        afresh.assert_not_called()

    def test_a_mark_that_cant_be_left_stops_no_forget(self):
        with patch.object(traces, "_mark", return_value=os.path.join(self.folder, "no", "such", "folder")), \
                self.assertLogs("traces", level="WARNING"):
            self.assertEqual(privacy.forget_conversation("discord-1"), 120)


class TestWhatElseIsInHisDatabase(_Files):
    def test_every_forget_from_it_marks_it(self):
        sqlite3.connect(self.db).close()
        Path(self.db).write_bytes(b"")
        for operation, module, name in (("forget_workspace", workspace_store, "remove"), ("forget_alias", identity_store, "forget"),
                                        ("forget_relay", relay_store, "forget_relay"), ("forget_schedules", None, None)):
            with self.subTest(operation=operation):
                if module is None:
                    privacy.forget_schedules("discord-1", MagicMock(remove_all_for_user=MagicMock(return_value=1)))
                else:
                    with patch.object(module, name, return_value=1):
                        getattr(privacy, operation)("discord-1")
                self.assertEqual(self.marks(), ["fritz.db.untidy"])
                os.remove(self.db + ".untidy")


class TestTheMemories(_Files):
    COUNT = 24

    def setUp(self):
        super().setUp()
        self.vectorstore = _Vectorstore(self.chroma)
        store = storage.ChromaStore.__new__(storage.ChromaStore)
        store.vectorstore, store.persist_directory = self.vectorstore, self.chroma
        self.store = store
        stub = patch.object(storage, "get_default_chroma_store", lambda: store)
        stub.start()
        self.addCleanup(stub.stop)
        for n in range(self.COUNT):
            self.add(f"kept{n}", n, "discord-2", f"likes tea {n}")
        for n in range(4):
            self.add(f"gone{n}", 900 + n, "discord-1", f"{SECRET} {n}")

    def add(self, key, seed, who, words):
        # As add_memory names them, after the first words.
        field = f"auto_{words[:50].replace(' ', '_')}"
        self.vectorstore.collection.upsert(ids=[key], embeddings=[_vector(seed)], documents=[words],
                                           metadatas=[{"namespace": who, field: words}])

    def queued(self):
        with contextlib.closing(sqlite3.connect(os.path.join(self.chroma, "chroma.sqlite3"))) as conn:
            return dict(conn.execute("SELECT operation, COUNT(*) FROM embeddings_queue WHERE id LIKE 'gone%' GROUP BY 1"))

    def test_nothing_is_left_and_everybody_elses_are_found(self):
        self.assertEqual(self.queued(), {2: 4})
        self.assertEqual(privacy.forget_memories("discord-1"), 4)
        # That they were deleted stays: an index on the disk learns it there.
        self.assertEqual((self.queued(), self.marks()), ({3: 4}, ["chroma.sqlite3.untidy"]))
        traces.tidy()
        self.assertEqual((self.found(), self.marks()), ({}, []))
        # Its index of words has them in threes.
        self.assertEqual(self.found("zan"), {})
        self.assert_all_there(self.vectorstore.collection)
        # And by the next brain, which makes its index from the queue.
        proc = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
            import sys
            sys.path[:0] = [{str(REPO / "tests")!r}, {str(REPO)!r}]
            import chromadb, test_traces
            collection = chromadb.PersistentClient(path={self.chroma!r}).get_collection("langchain_store")
            test_traces.TestTheMemories().assert_all_there(collection)
            print("all there")
        """)], capture_output=True, text=True, timeout=90, cwd=self.folder)
        self.assertEqual(proc.stdout.strip().splitlines()[-1:], ["all there"], proc.stderr[-2000:])

    def assert_all_there(self, collection):
        self.assertEqual(collection.count(), self.COUNT)
        for n in range(self.COUNT):
            self.assertIn(f"kept{n}", collection.query(query_embeddings=[_vector(n)], n_results=3)["ids"][0])
        self.assertEqual(len(collection.get(where_document={"$contains": "likes tea"})["ids"]), self.COUNT)
        self.assertEqual(len(collection.get(where={"namespace": "discord-2"})["ids"]), self.COUNT)
        self.assertEqual(collection.get(where={"auto_likes_tea_3": "likes tea 3"})["ids"], ["kept3"])
        self.assertNotIn("gone", str(collection.query(query_embeddings=[_vector(901)], n_results=self.COUNT)["ids"]))

    def test_the_last_thing_learned_is_forgotten_and_the_next_is_kept(self):
        """Chroma numbers an entry after the last one in its queue, and skips
        one whose number it has had. With the newest dropped, it passed over
        the delete itself, and would have the next memories."""
        for round_ in range(3):
            self.assertEqual(privacy.forget_memories("discord-1"), 4 if round_ == 0 else 1)
            traces.tidy()
            self.assertEqual(self.vectorstore.collection.count(), self.COUNT)
            # The same id again, as their profile's is.
            self.add("gone0", 900, "discord-1", f"{SECRET} again {round_}")
            self.assertEqual(self.vectorstore.collection.count(), self.COUNT + 1)
        # What was learned since the forget is nobody's trace.
        privacy.forget_memories("discord-3")
        traces.drop_queued(self.chroma)
        self.assertEqual(self.queued(), {2: 1, 3: 6})
        self.assertEqual(self.vectorstore.collection.query(query_embeddings=[_vector(900)], n_results=1)["ids"], [["gone0"]])

    def test_the_documents_are_none_of_its_concern(self):
        """They are in the same file, and one may have the id of a memory."""
        documents = chromadb.PersistentClient(path=self.chroma).get_or_create_collection("documents")
        documents.upsert(ids=["gone0"], embeddings=[_vector(1)], documents=["a page"], metadatas=[{"page": 3}])
        self.vectorstore.collection.upsert(ids=["last"], embeddings=[_vector(2)], documents=["x"], metadatas=[{"namespace": "discord-1"}])
        privacy.forget_memories("discord-1")
        traces.tidy()
        with contextlib.closing(sqlite3.connect(os.path.join(self.chroma, "chroma.sqlite3"))) as conn:
            (left,) = conn.execute("SELECT COUNT(*) FROM embeddings_queue WHERE id = 'gone0' AND operation != 3").fetchone()
        self.assertEqual(left, 1, "the page's own entry")
        self.assertEqual(documents.get(where={"page": 3})["ids"], ["gone0"])
        self.assertEqual(documents.query(query_embeddings=[_vector(1)], n_results=1)["ids"], [["gone0"]])

    def test_a_long_queue_takes_no_time(self):
        """Chroma stands still, and he with it, for as long as this takes."""
        queue = os.path.join(self.folder, "queue.db")
        with contextlib.closing(sqlite3.connect(queue)) as conn, conn:
            conn.execute("CREATE TABLE embeddings_queue (seq_id INTEGER PRIMARY KEY, topic TEXT, id TEXT, operation INTEGER)")
            conn.executemany("INSERT INTO embeddings_queue (topic, id, operation) VALUES ('t', ?, ?)",
                             [(str(n), operation) for operation in (2, 3) for n in range(20_000)])
        t0 = time.monotonic()
        chroma_file.work("drop", queue, 1)
        self.assertLess(time.monotonic() - t0, 5)
        with contextlib.closing(sqlite3.connect(queue)) as conn:
            self.assertEqual(conn.execute("SELECT operation, COUNT(*) FROM embeddings_queue GROUP BY 1").fetchall(), [(3, 20_000)])

    def index_files(self):
        return sorted(Path(self.chroma).glob("*/data_level0.bin")) + sorted(Path(self.chroma).glob("*/length.bin"))

    def test_the_room_an_index_was_made_with_is_cleared(self):
        """Chroma writes that as it finds it in the memory of the process, and
        nothing reads it: words he was to forget may be in it."""
        level0, lengths = self.index_files()
        for path in (level0, lengths):
            self.assertGreater(path.stat().st_size, 300)
            with open(path, "r+b") as f:
                f.seek(100)
                f.write(SECRET.encode())
        sizes = [path.stat().st_size for path in (level0, lengths)]
        privacy.forget_memories("discord-1")
        self.assertLessEqual({"data_level0.bin", "length.bin"}, set(self.found()))
        traces.tidy()
        self.assertEqual((self.found(), self.marks()), ({}, []))
        self.assertEqual([path.read_bytes() for path in (level0, lengths)], [bytes(size) for size in sizes])
        self.assert_all_there(self.vectorstore.collection)

    def test_one_with_vectors_in_it_is_left_as_it_is(self):
        many = range(1000, 2010)
        self.vectorstore.collection.upsert(ids=[f"more{n}" for n in many], embeddings=[_vector(n) for n in many],
                                           documents=["x"] * len(many), metadatas=[{"namespace": "discord-3"}] * len(many))
        level0, lengths = self.index_files()
        before = [path.read_bytes() for path in (level0, lengths)]
        self.assertGreater(len(before[0]), 1000 * 32 * 4)
        privacy.forget_memories("discord-1")
        traces.tidy()
        self.assertEqual((self.marks(), [path.read_bytes() for path in (level0, lengths)]), ([], before))

    def test_one_being_written_is_left_to_the_next_time(self):
        level0, _ = self.index_files()
        level0.write_bytes(b"\1" * 900)
        with patch.object(chroma_file.time, "sleep", lambda _s: level0.write_bytes(b"\2" * 900)), \
                self.assertRaisesRegex(sqlite3.OperationalError, "its index was being written"):
            chroma_file.work("afresh", os.path.join(self.chroma, "chroma.sqlite3"), 1)
        self.assertEqual(level0.read_bytes(), b"\2" * 900)
        # And whoever waits to add something has its turn.
        self.add("next", 3, "discord-2", "likes cake")
        chroma_file.work("afresh", os.path.join(self.chroma, "chroma.sqlite3"), 1)
        self.assertEqual(level0.read_bytes(), bytes(900))

    def test_a_queue_that_is_busy_is_left_to_the_night(self):
        real = self.vectorstore.collection.delete
        with contextlib.closing(sqlite3.connect(os.path.join(self.chroma, "chroma.sqlite3"))) as other, \
                patch.object(traces, "_BUSY_S", 0.2), self.assertLogs("traces", level="WARNING"):
            def then_busy(**kwargs):
                real(**kwargs)
                other.execute("BEGIN IMMEDIATE")

            with patch.object(self.vectorstore.collection, "delete", then_busy):
                self.assertEqual(privacy.forget_memories("discord-1"), 4)
        self.assertEqual(self.queued(), {2: 4, 3: 4})
        traces.tidy()
        self.assertEqual((self.queued(), self.found()), ({3: 4}, {}))

    def test_a_chroma_that_keeps_no_such_queue(self):
        other = os.path.join(self.folder, "other.sqlite3")
        with contextlib.closing(sqlite3.connect(other)) as conn, conn:
            conn.execute("CREATE TABLE collections (id TEXT)")
            conn.execute("INSERT INTO collections VALUES (?)", (SECRET,))
            conn.execute("DELETE FROM collections")
        for job in chroma_file.JOBS:
            chroma_file.run(job, other, 1)
        self.assertEqual(self.found().get("other.sqlite3"), None)

    def test_nothing_but_chroma_opens_its_file_in_his_process(self):
        """Chroma's SQLite isn't Python's: on Linux the two don't see each
        other's locks in one process, and spoil the file."""
        real, opened = sqlite3.connect, []

        def connect(database, *args, **kwargs):
            opened.append(os.path.basename(str(database)))
            return real(database, *args, **kwargs)

        with patch.object(sqlite3, "connect", connect):
            privacy.forget_all("discord-1")
            traces.tidy()
        self.assertEqual((self.marks(), self.found()), ([], {}))
        self.assertIn("fritz.db", opened)
        self.assertNotIn(chroma_file.NAME, opened)

    def test_a_program_that_wont_run_is_left_to_the_next_time(self):
        for how in (patch.object(sys, "executable", os.path.join(self.folder, "no-python")),
                    patch.object(chroma_file, "_MOST_S", 0.001),
                    patch.object(chroma_file, "__file__", os.path.join(self.folder, "no-program.py"))):
            with how, self.assertLogs("traces", level="WARNING") as told:
                privacy.forget_memories("discord-1")
                traces.tidy()
            self.assertIn("still holds traces", told.output[-1])
            self.assertEqual(self.marks(), ["chroma.sqlite3.untidy"])
        traces.tidy()
        self.assertEqual((self.marks(), self.found()), ([], {}))

    def test_he_never_stands_still_for_it(self):
        """Chroma waits for its file with the whole of Python held. In a
        process of its own, as a test that stood still couldn't say so: it is
        stopped then. Three times over, however slow the machine."""
        proc = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
            import sys, threading, time
            sys.path.insert(0, {str(REPO)!r})
            import chromadb, traces
            folder = {self.chroma!r}
            traces.fritz_utils.CHROMA_DB_PATH = folder
            traces.fritz_utils.CHAT_DB_NAME = traces.fritz_utils.SCHEDULE_DB = "none.db"
            collection = chromadb.PersistentClient(path=folder).get_collection("langchain_store")
            until, done = time.monotonic() + 30, []

            def tidy():
                while len(done) < 3 and time.monotonic() < until:
                    with traces.left_in_chroma(folder):
                        traces.drop_queued(folder)
                    traces.tidy()
                    done.append(1)
                    time.sleep(0.02)

            tidying = threading.Thread(target=tidy)
            tidying.start()
            n = 0
            while tidying.is_alive():
                key = f"busy{{n % 7}}"
                collection.upsert(ids=[key], embeddings=[[n % 5 / 5] * 32], documents=[f"words {{n}}"])
                if n % 3 == 0:
                    collection.delete(ids=[key])
                n += 1
            tidying.join()
            print(n, len(done))
        """)], capture_output=True, text=True, timeout=50, cwd=self.folder)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        writes, tidied = map(int, proc.stdout.split()[-2:])
        self.assertGreater(min(writes, tidied), 1, (writes, tidied, proc.stderr[-2000:]))


class TestTheCopies(_Files):
    def test_only_an_installed_brain_has_any(self):
        os.makedirs(os.path.join(self.folder, "backups"))
        Path(self.folder, "backups", "fritz-0.10.0.db").write_bytes(b"x")
        with patch.object(fritz_utils, "FRITZ_HOME", None):
            self.assertEqual(traces.copies(), ([], []))
            self.assertEqual(bot_commands._copies_kept(), "")

    def test_those_there_are_are_told_of_without_a_path(self):
        home = Path(self.folder, "brain [1]")
        (home / "backups").mkdir(parents=True)
        with patch.object(fritz_utils, "FRITZ_HOME", str(home)):
            self.assertEqual(traces.copies(), ([], []))
            (home / "backups" / "fritz-0.10.0.db").write_bytes(b"x")
            self.assertEqual(traces.copies(), ([str(home / "backups")], []))
            self.assertIn("after 30 days", bot_commands._copies_kept())
            self.assertNotIn("my owner", bot_commands._copies_kept())
            (home / "backups" / "before-bringing-1").mkdir()
            Path(self.folder, "before-link-1").mkdir()
            self.assertEqual(traces.copies().moves,
                             sorted([str(home / "backups" / "before-bringing-1"), os.path.join(self.folder, "before-link-1")]))
            told = bot_commands._copies_kept()
        self.assertIn("until my owner deletes it", told)
        self.assertNotIn(self.folder, told)

    def test_the_desktop_app_keeps_them_as_long_as_he_says(self):
        source = (REPO / "desktop" / "src-tauri" / "src" / "brain_host.rs").read_text(encoding="utf-8")
        self.assertIn(f"const BACKUPS_MOST: Duration = Duration::from_secs({traces.COPIES_DAYS} * 24 * 60 * 60);", source)


class TestTidyingIsQuick(_Files):
    def test_a_household_of_talk_in_a_moment(self):
        """It holds up whoever writes meanwhile, so it had better be."""
        with contextlib.closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("CREATE TABLE checkpoints (thread_id TEXT, words TEXT)")
            conn.executemany("INSERT INTO checkpoints VALUES (?, ?)", ((f"discord-{n % 3}", "x" * 20_000) for n in range(1000)))
        privacy.forget_conversation("discord-1")
        t0 = time.monotonic()
        traces.tidy()
        self.assertEqual(self.marks(), [])
        self.assertLess(time.monotonic() - t0, 8)


if __name__ == "__main__":
    unittest.main()
