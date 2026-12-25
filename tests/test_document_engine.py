"""
Tests for the Phase 1 thread-safety work in document_engine.py:

  - VECTORSTORE_LOCK is held when reading/writing GLOBAL_VECTORSTORE
  - ingestion_worker exits cleanly on the _SHUTDOWN_SENTINEL
  - shutdown() is idempotent and safe to call when nothing started

document_engine has a heavy import chain (chroma, langchain, easyocr,
PyMuPDF, watchdog). We stub the few that aren't installable in this
environment so the import itself succeeds.
"""
import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
import time
import types
import unittest
import pathlib
import tempfile
import unittest.mock
from unittest.mock import MagicMock, patch


def _real_module_stub(name: str):
    """Insert a real (importable) stub module — needed when downstream code
    calls importlib.util.find_spec(name) which rejects MagicMock-based stubs.

    An INSTALLED package is left alone, because these stubs are module-scope
    and never removed: an empty module named `transformers` leaked into every
    later test module in the session, and made the real diffusers import in
    test_packaging's [image] check fail with "cannot import name
    'AutoImageProcessor' from 'transformers' (unknown location)" — hundreds of
    tests after this file was collected. It only stayed hidden while something
    earlier in the suite happened to import transformers first.
    """
    if name in sys.modules:
        return sys.modules[name]
    try:
        if importlib.util.find_spec(name) is not None:
            return None                   # the real one is installed and imports fine
    except Exception:
        # An absent parent package — or one that is installed and explodes on
        # import, which is the numpy ABI mismatch these stubs exist for, since
        # find_spec on a dotted name imports the parent to resolve it.
        pass                              # stub it below
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__path__ = []  # mark as a package so submodule imports succeed
    sys.modules[name] = mod
    return mod


def _ensure_mock(name: str) -> MagicMock:
    if name not in sys.modules:
        sys.modules[name] = MagicMock()
    return sys.modules[name]


# msoffcrypto + the OCR stack are optional in this codebase; the source code
# guards them with try/except at import time, so stubs only need to exist if
# something downstream imports them eagerly.
_ensure_mock("easyocr")
# PyMuPDF (fitz) — guarded by try/except in the source.
_ensure_mock("fitz")
# spacy / thinc get pulled in by langchain_text_splitters and transformers on
# some installs and can crash with numpy ABI mismatches in dev environments.
# We never use them directly, so real-module stubs are safe.
_real_module_stub("spacy")
_real_module_stub("thinc")
_real_module_stub("thinc.api")
_real_module_stub("transformers")

# If a prior test (e.g. test_bot_commands.py) stubbed document_engine in
# sys.modules, evict the stub so we import the real module — we actually
# need real shutdown(), real ingestion_worker, real VECTORSTORE_LOCK.
if "document_engine" in sys.modules and isinstance(sys.modules["document_engine"], MagicMock):
    del sys.modules["document_engine"]

import document_engine  # noqa: E402


class TestVectorStoreLockHeldDuringIngest(unittest.TestCase):
    """Verify the worker reads GLOBAL_VECTORSTORE under VECTORSTORE_LOCK.

    Strategy: replace the lock with a tracker that records every acquire,
    push one item through the queue, and confirm the worker took the lock
    before touching the vectorstore.
    """

    def test_worker_acquires_vectorstore_lock_before_use(self):
        acquired = threading.Event()

        class TrackingLock:
            def __init__(self, real):
                self._real = real
                self.acquired = False

            def __enter__(self):
                self._real.__enter__()
                self.acquired = True
                acquired.set()
                return self

            def __exit__(self, *exc):
                return self._real.__exit__(*exc)

        fake_vs = MagicMock()
        fake_vs.add_documents = MagicMock()
        fake_vs.delete = MagicMock()

        # Swap state with our tracker for the duration of the test.
        original_lock = document_engine.VECTORSTORE_LOCK
        tracker = TrackingLock(threading.RLock())

        with patch.object(document_engine, "VECTORSTORE_LOCK", tracker), \
             patch.object(document_engine, "GLOBAL_VECTORSTORE", fake_vs), \
             patch.object(document_engine, "load_document_by_extension", return_value=[]):

            worker = threading.Thread(
                target=document_engine.ingestion_worker, daemon=True
            )
            worker.start()
            try:
                # Push a delete (cheapest path — no doc loading needed).
                document_engine.INGESTION_QUEUE.put(("delete", "/tmp/whatever.txt"))
                acquired_in_time = acquired.wait(timeout=5.0)
                self.assertTrue(acquired_in_time, "Worker never acquired lock")
            finally:
                document_engine.INGESTION_QUEUE.put(document_engine._SHUTDOWN_SENTINEL)
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive(), "Worker did not exit on sentinel")

        # Restore original lock so other tests don't see the patch.
        document_engine.VECTORSTORE_LOCK = original_lock


class TestShutdownSentinelStopsWorker(unittest.TestCase):
    def test_worker_exits_cleanly_on_sentinel(self):
        worker = threading.Thread(target=document_engine.ingestion_worker, daemon=True)
        worker.start()
        document_engine.INGESTION_QUEUE.put(document_engine._SHUTDOWN_SENTINEL)
        worker.join(timeout=5.0)
        self.assertFalse(worker.is_alive())


class TestShutdownIdempotent(unittest.TestCase):
    def test_shutdown_safe_when_nothing_started(self):
        # No initialize_vectorstore() means _OBSERVER and _WORKER_THREAD are
        # both None. shutdown() must not raise.
        with patch.object(document_engine, "_OBSERVER", None), \
             patch.object(document_engine, "_WORKER_THREAD", None):
            document_engine.shutdown()  # should be a no-op

    def test_shutdown_calls_observer_stop_and_join(self):
        fake_observer = MagicMock()
        fake_observer.stop = MagicMock()
        fake_observer.join = MagicMock()

        # Use a real thread that is_alive() returns False for — a never-started
        # thread has is_alive() == False, so the sentinel push branch is skipped.
        idle_thread = threading.Thread(target=lambda: None)

        with patch.object(document_engine, "_OBSERVER", fake_observer), \
             patch.object(document_engine, "_WORKER_THREAD", idle_thread):
            document_engine.shutdown(timeout=0.1)

        fake_observer.stop.assert_called_once()
        fake_observer.join.assert_called_once()

    def test_shutdown_pushes_sentinel_to_live_worker(self):
        # Spin up a real worker, then call shutdown — it should push the
        # sentinel and the worker should exit.
        worker = threading.Thread(target=document_engine.ingestion_worker, daemon=True)
        worker.start()
        # Give the worker a moment to actually block on queue.get().
        time.sleep(0.1)

        with patch.object(document_engine, "_OBSERVER", None), \
             patch.object(document_engine, "_WORKER_THREAD", worker):
            document_engine.shutdown(timeout=5.0)

        self.assertFalse(worker.is_alive())


class TestProcessOneIngestion(unittest.TestCase):
    """Phase 14: per-event processing was extracted into _process_one_ingestion
    so the worker's coalescing loop stays small."""

    def setUp(self):
        # text_splitter is the only real dependency; everything else is mocked.
        self.text_splitter = MagicMock()
        self.text_splitter.split_documents.return_value = []

    def test_delete_action_calls_vectorstore_delete(self):
        vs = MagicMock()
        with patch.object(document_engine, "_update_manifest"):
            document_engine._process_one_ingestion(vs, "delete", "/x/foo.txt", self.text_splitter)
        vs.delete.assert_called_once_with(where={"source": "/x/foo.txt"})

    def test_update_action_puts_the_new_in_and_then_takes_the_old_out(self):
        vs = MagicMock()
        vs.get.return_value = {"ids": ["old-1", "old-2"]}
        # Force load_document_by_extension to return one Document so add fires.
        from langchain_core.documents import Document
        fake_doc = Document(page_content="hi", metadata={"source": "/x/foo.txt"})
        self.text_splitter.split_documents.return_value = [fake_doc]
        with patch.object(document_engine, "load_document_by_extension", return_value=[fake_doc]), \
             patch.object(document_engine, "filter_complex_metadata", side_effect=lambda x: x), \
             patch.object(document_engine, "_get_file_signature", return_value={"mtime": 1, "size": 2}), \
             patch.object(document_engine, "_update_manifest"):
            document_engine._process_one_ingestion(vs, "update", "/x/foo.txt", self.text_splitter)
        self.assertEqual([c[0] for c in vs.method_calls], ["get", "add_documents", "delete"])
        vs.delete.assert_called_once_with(ids=["old-1", "old-2"])

    def test_what_cant_be_read_leaves_what_was_stored(self):
        for action in ("add", "update"):
            vs = MagicMock()
            with patch.object(document_engine, "load_document_by_extension", return_value=None), \
                 patch.object(document_engine, "_get_file_signature", return_value={"mtime": 1, "size": 2}), \
                 patch.object(document_engine, "_update_manifest") as written:
                document_engine._process_one_ingestion(vs, action, "/x/foo.txt", self.text_splitter)
            vs.delete.assert_not_called()
            written.assert_not_called()


class TestAFolderOfAnySizeIsStored(unittest.TestCase):
    """On a real Chroma, which takes so many pieces in one go and no more. A
    folder that came to more was refused whole, at each start."""

    def setUp(self):
        from chromadb.api.shared_system_client import SharedSystemClient
        from langchain_core.embeddings import DeterministicFakeEmbedding
        SharedSystemClient.clear_system_cache()
        self.addCleanup(SharedSystemClient.clear_system_cache)
        self.tmp = tempfile.mkdtemp()
        self.store = document_engine.Chroma(persist_directory=self.tmp, collection_name="docs",
                                            embedding_function=DeterministicFakeEmbedding(size=4))
        patcher = patch.object(document_engine, "INDEXED_FILES_PATH", os.path.join(self.tmp, "indexed_files.txt"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.path = os.path.join(self.tmp, "book.txt")
        with open(self.path, "w") as f:
            f.write("x")

    SEEN = {"mtime": 1.0, "size": 1}

    def _keep(self, pieces, words="old"):
        docs = [document_engine.Document(page_content=f"{words} {n}", metadata={"source": self.path}) for n in range(pieces)]
        return document_engine._keep(self.store, self.path, docs, document_engine._text_splitter(), self.SEEN)

    def _stored(self):
        return self.store.get(include=["documents"])["documents"]

    def test_more_pieces_than_chroma_takes_at_once(self):
        most = self.store._client.get_max_batch_size()
        self.assertLess(document_engine.PIECES_AT_ONCE, most)
        self.assertEqual(self._keep(most + 200), most + 200)
        self.assertEqual(self.store._collection.count(), most + 200)
        self.assertEqual(document_engine._load_index_manifest(), {self.path: self.SEEN},
                         "as it was before it was read: changed meanwhile, it is read again")

    def test_a_changed_one_takes_the_place_of_what_was_there(self):
        self._keep(3)
        self._keep(2, "new")
        self.assertEqual(sorted(self._stored()), ["new 0", "new 1"])
        # Emptied, it is no longer found by what it said.
        emptied = [document_engine.Document(page_content="", metadata={"source": self.path})]
        self.assertEqual(document_engine._keep(self.store, self.path, emptied, document_engine._text_splitter(), self.SEEN), 0)
        self.assertEqual(self._stored(), [])

    def test_one_emptied_is_forgotten_and_one_that_cant_be_read_is_not(self):
        """A sheet with its rows deleted gives its reader nothing at all, as
        one that can't be read did: it was answered from for good."""
        sheet = os.path.join(self.tmp, "rent.csv")

        def saved(words):
            with open(sheet, "w") as f:
                f.write(words)
            document_engine._process_one_ingestion(self.store, "update", sheet, document_engine._text_splitter())

        saved("what,much\nrent,900\n")
        self.assertIn("900", "".join(self._stored()))
        with patch.object(document_engine, "CSVLoader", side_effect=PermissionError("open in Excel")), \
                self.assertLogs("document_engine", "WARNING"):
            saved("what,much\nrent,950\n")
        self.assertIn("900", "".join(self._stored()))
        saved("what,much\n")
        self.assertEqual(self._stored(), [])
        self.assertIn(sheet, document_engine._load_index_manifest(), "read, with nothing in it")
        # Nor from one grown past what he reads, which he looks at again.
        saved("what,much\nrent,900\n")
        document_engine._update_manifest("delete", sheet)
        with patch.object(document_engine, "DOC_MAX_FILE_MB", 0), self.assertLogs("document_engine", "WARNING"):
            saved("what,much\nrent,900\nfood,300\n")
        self.assertEqual((self._stored(), document_engine._load_index_manifest()), ([], {}))

    def test_one_that_fails_halfway_keeps_the_old_and_is_read_again(self):
        self._keep(3)
        os.unlink(document_engine.INDEXED_FILES_PATH)
        add = self.store.add_documents

        def once(docs):
            if "new 0" not in self._stored():
                return add(docs)
            raise RuntimeError("Ollama is away")

        with patch.object(document_engine, "PIECES_AT_ONCE", 2), \
                patch.object(document_engine.Chroma, "add_documents", side_effect=once):
            with self.assertRaises(RuntimeError):
                self._keep(4, "new")
        self.assertEqual(sorted(self._stored()), ["new 0", "new 1", "old 0", "old 1", "old 2"])
        # Known of, though not as read: deleted before the next start, its
        # pieces are taken out then.
        self.assertEqual(document_engine._load_index_manifest(), {self.path: {}})
        self._keep(4, "new")
        self.assertEqual(sorted(self._stored()), ["new 0", "new 1", "new 2", "new 3"])


class TestBurstCoalescing(unittest.TestCase):
    """Phase 14: 10 events for 2 paths should produce 2 ingest invocations,
    not 10."""

    def test_burst_for_same_path_is_collapsed_to_one_processing(self):
        process_calls = []

        def fake_process(vs, action, file_path, _splitter):
            process_calls.append((action, file_path))

        worker = threading.Thread(target=document_engine.ingestion_worker, daemon=True)
        with patch.object(document_engine, "_process_one_ingestion", side_effect=fake_process), \
             patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            worker.start()
            try:
                # Five rapid events for one file (typical LibreOffice save burst).
                for _ in range(5):
                    document_engine.INGESTION_QUEUE.put(("update", "/x/burst.txt"))
                # Two events for a different file.
                document_engine.INGESTION_QUEUE.put(("add", "/x/other.txt"))
                document_engine.INGESTION_QUEUE.put(("update", "/x/other.txt"))
                # Wait long enough for the 1s debounce + drain to land.
                time.sleep(2.5)
            finally:
                document_engine.INGESTION_QUEUE.put(document_engine._SHUTDOWN_SENTINEL)
                worker.join(timeout=5.0)

        # 5 events for /x/burst.txt → 1 processing. 2 events for /x/other.txt → 1.
        paths_processed = {p for _, p in process_calls}
        self.assertEqual(paths_processed, {"/x/burst.txt", "/x/other.txt"})
        self.assertEqual(len(process_calls), 2)


if __name__ == "__main__":
    unittest.main()


class TestTheParsersAreNotHandedUnboundedInput(unittest.TestCase):
    """load_document_by_extension is the single dispatch point both ingestion
    paths go through — the watcher's inline call and the start-up process
    pool — so the cap lives there.

    pypdf's advisory history against the version this repo used to pin is
    almost entirely malformed-input denial of service, and this folder holds
    whatever somebody dropped in it.

    Every loader is stubbed: these tests are about what reaches a parser, not
    about what a parser does with it. (Without the stubs, the mutation that
    removes the cap handed the real loaders 1.5MB of junk and the run hung —
    the behaviour the cap exists to bound.)
    """

    LOADERS = ("UnstructuredWordDocumentLoader", "UnstructuredExcelLoader",
               "CSVLoader", "TextLoader")

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.pdf = unittest.mock.MagicMock(return_value=["a pdf page"])
        patcher = unittest.mock.patch.object(
            document_engine, "load_pdf_with_ocr_fallback", self.pdf)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in self.LOADERS:
            instance = unittest.mock.MagicMock()
            instance.load.return_value = ["a document"]
            patcher = unittest.mock.patch.object(
                document_engine, name, unittest.mock.MagicMock(return_value=instance))
            patcher.start()
            self.addCleanup(patcher.stop)

    def _file(self, name: str, megabytes: float) -> str:
        path = self.tmp / name
        path.write_bytes(b"%PDF-1.7" + b"0" * int(megabytes * 1024 * 1024))
        return str(path)

    def test_an_oversized_file_is_skipped_before_any_parser_sees_it(self):
        big = self._file("huge.pdf", 1.5)
        with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
            self.assertEqual(document_engine.load_document_by_extension(big), [])
        self.pdf.assert_not_called()

    def test_the_log_names_the_knob_and_the_size(self):
        """Somebody whose legitimate scan is being skipped has to be able to
        find out why, and what to change."""
        big = self._file("huge.pdf", 1.5)
        with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
            with self.assertLogs("document_engine", level="WARNING") as caught:
                document_engine.load_document_by_extension(big)
        said = "; ".join(caught.output)
        self.assertIn("DOC_MAX_FILE_MB", said)
        self.assertIn("huge.pdf", said)

    def test_a_file_within_the_cap_is_parsed_as_before(self):
        small = self._file("fine.pdf", 0.1)
        with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
            self.assertEqual(document_engine.load_document_by_extension(small),
                             ["a pdf page"])
        self.pdf.assert_called_once()

    def test_the_cap_applies_to_every_format_not_only_pdf(self):
        """A crafted xlsx or docx reaches a parser just as readily."""
        for name in ("huge.docx", "huge.xlsx", "huge.csv", "huge.txt"):
            with self.subTest(name=name):
                big = self._file(name, 1.5)
                with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
                    self.assertEqual(
                        document_engine.load_document_by_extension(big), [])
        for name in self.LOADERS:
            getattr(document_engine, name).assert_not_called()

    def test_every_format_within_the_cap_still_loads(self):
        """The other direction, so the cap cannot be satisfied by refusing
        everything."""
        for name in ("small.docx", "small.xlsx", "small.csv", "small.txt"):
            with self.subTest(name=name):
                small = self._file(name, 0.01)
                with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
                    self.assertEqual(
                        document_engine.load_document_by_extension(small),
                        ["a document"])

    def test_a_skipped_file_is_not_recorded_as_indexed(self):
        """So shrinking it, or raising the limit, is enough to have it picked
        up at the next start."""
        big = self._file("huge.pdf", 1.5)
        vectorstore = unittest.mock.MagicMock()
        with unittest.mock.patch.object(document_engine, "DOC_MAX_FILE_MB", 1):
            with unittest.mock.patch.object(document_engine,
                                            "_update_manifest") as manifest:
                document_engine._process_one_ingestion(
                    vectorstore, "add", big, unittest.mock.MagicMock())
        manifest.assert_not_called()
        vectorstore.add_documents.assert_not_called()

    def test_a_vanished_file_is_still_handled_before_the_size_check(self):
        gone = str(self.tmp / "never-existed.pdf")
        self.assertIsNone(document_engine.load_document_by_extension(gone))

    def test_the_default_is_generous_enough_for_real_paperwork(self):
        """A cap that rejected somebody's actual scanned documents would be
        removed rather than tuned, which would leave nothing."""
        import fritz_utils
        self.assertGreaterEqual(fritz_utils.DOC_MAX_FILE_MB, 50)


class TestAFileThatWasntReadIsTriedAgain(unittest.TestCase):
    """At the start, all of input/ is read in one batch. One file that loaded
    had the whole batch written down as read, so a spreadsheet skipped for a
    missing package stayed skipped after the package came."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        (self.tmp / "input").mkdir()
        self.manifest = self.tmp / "indexed_files.txt"
        self.store = MagicMock()
        stubs = {
            "DOC_FOLDER": str(self.tmp / "input"), "INDEXED_FILES_PATH": str(self.manifest),
            "CHROMA_DB_PATH": str(self.tmp / "store"), "Chroma": MagicMock(return_value=self.store),
            "embedder": MagicMock(), "refuse_stored_embedders": MagicMock(), "Observer": MagicMock(),
            "ingestion_worker": lambda: None, "GLOBAL_VECTORSTORE": None, "_OBSERVER": None, "_WORKER_THREAD": None,
            "load_document_by_extension": self.load,
        }
        for name, stub in stubs.items():
            patcher = patch.object(document_engine, name, stub)
            patcher.start()
            self.addCleanup(patcher.stop)
        # In this process, where the stubs are.
        patcher = patch.object(document_engine.concurrent.futures, "ProcessPoolExecutor",
                               side_effect=document_engine.concurrent.futures.ThreadPoolExecutor)
        self.readers = patcher.start()
        self.addCleanup(patcher.stop)
        self.unreadable = {"sums.xlsx": None}

    def load(self, path):
        answer = self.unreadable.get(os.path.basename(path),
                                     [document_engine.Document(page_content="words", metadata={"source": path})])
        if isinstance(answer, Exception):
            raise answer
        return answer

    def start(self, *names):
        for name in names:
            (self.tmp / "input" / name).write_text("x")
        document_engine.initialize_vectorstore()
        if not self.manifest.exists():
            return set()
        return {os.path.basename(path) for path in json.loads(self.manifest.read_text())}

    def added(self):
        return {os.path.basename(doc.metadata["source"])
                for call in self.store.add_documents.call_args_list for doc in call.args[0]}

    def test_a_few_are_read_at_once_however_many_there_are(self):
        self.start(*(f"{n}.txt" for n in range(9)))
        self.readers.assert_called_once_with(max_workers=document_engine.READERS_AT_ONCE)
        self.assertIn(document_engine.READERS_AT_ONCE, range(1, 5))

    def test_one_that_failed_is_read_at_a_later_start(self):
        self.assertEqual(self.start("notes.txt", "sums.xlsx"), {"notes.txt"})
        self.unreadable.clear()
        self.store.add_documents.reset_mock()
        self.assertEqual(self.start(), {"notes.txt", "sums.xlsx"})
        self.assertEqual(self.added(), {"sums.xlsx"})

    def test_one_that_cant_be_stored_leaves_the_others_and_the_watch(self):
        def add(docs):
            if any(d.metadata["source"].endswith("sums.xlsx") for d in docs):
                raise RuntimeError("Ollama is away")
        self.unreadable.clear()
        self.store.add_documents.side_effect = add
        self.assertEqual(self.start("a.txt", "notes.txt", "sums.xlsx"), {"a.txt", "notes.txt"})
        document_engine.Observer.return_value.start.assert_called_once()

    def test_nor_do_readers_that_wont_start_keep_it_from_watching(self):
        self.readers.side_effect = OSError("no more processes")
        self.assertEqual(self.start("notes.txt"), set())
        document_engine.Observer.return_value.start.assert_called_once()

    def test_so_is_one_whose_reader_died(self):
        self.unreadable["sums.xlsx"] = RuntimeError("the process was ended")
        self.assertEqual(self.start("notes.txt", "sums.xlsx"), {"notes.txt"})

    def test_one_with_nothing_in_it_is_not(self):
        self.unreadable["sums.xlsx"] = []
        self.assertEqual(self.start("sums.xlsx"), {"sums.xlsx"})

    def test_one_changed_while_it_is_read_is_read_again(self):
        self.unreadable.clear()

        def load(path):
            pathlib.Path(path).write_text("changed as he read it")
            return self.load(path)

        with patch.object(document_engine, "load_document_by_extension", load):
            self.start("notes.txt")
        self.store.add_documents.reset_mock()
        self.start()
        self.assertEqual(self.added(), {"notes.txt"})

    def test_one_deleted_while_it_is_read_is_taken_out_at_the_next_start(self):
        def load(path):
            pathlib.Path(path).unlink()
            return self.load(path)

        with patch.object(document_engine, "load_document_by_extension", load):
            self.assertEqual(self.start("notes.txt"), {"notes.txt"})
        self.store.delete.reset_mock()
        self.assertEqual(self.start(), set())
        self.store.delete.assert_called_once_with(where={"source": str(self.tmp / "input" / "notes.txt")})

    def test_one_changed_into_something_unreadable_is_tried_again_too(self):
        self.unreadable.clear()
        self.start("notes.txt", "sums.xlsx")
        self.unreadable["sums.xlsx"] = None
        (self.tmp / "input" / "sums.xlsx").write_text("changed, and longer")
        self.start("more.txt")
        self.unreadable.clear()
        self.store.add_documents.reset_mock()
        self.start()
        self.assertEqual(self.added(), {"sums.xlsx"})


@unittest.skipUnless(sys.platform == "win32", "python-magic is used as it is elsewhere")
class TestNoLibmagicFromElsewhere(unittest.TestCase):
    def test_python_magic_is_taken_for_missing(self):
        """Importing it loads the libmagic PATH has, and Git for Windows' own
        freezes the process. unstructured and langchain ask with an import,
        and go on without it when that fails."""
        with self.assertRaises(ImportError):
            importlib.import_module("magic")


class TestTheRagWordsStayOffTheConsole(unittest.TestCase):
    """A search's question and its answer may be built from what a turn read
    of the owner's mail (google_mcp): printed to the console at every log
    level they were not; now only the brain's DEBUG lines hold them."""

    def test_the_answer_and_the_rewritten_question_are_not_printed(self):
        import contextlib
        import io
        doc = types.SimpleNamespace(metadata={"source": "a.txt"}, page_content="context")
        chain = MagicMock()
        chain.stream.return_value = iter(["Dr Patel ", "writes."])
        rewriter = MagicMock()
        rewriter.invoke.return_value = "what did Dr Patel write"
        out = io.StringIO()
        with patch.object(document_engine, "rag_chain", chain), \
                patch.object(document_engine, "rewriter_chain", rewriter), \
                contextlib.redirect_stdout(out), \
                self.assertLogs(document_engine.logger, "DEBUG") as logs:
            said = document_engine.generate_rag({"question": "mail", "documents": [doc]})
            asked = document_engine.transform_query({"question": "mail", "documents": []})
        self.assertEqual(said["generation"], "Dr Patel writes.")
        self.assertEqual(asked["question"], "what did Dr Patel write")
        self.assertNotIn("Patel", out.getvalue())
        # In the log, at DEBUG alone.
        logged = [r for r in logs.records if "Patel" in r.getMessage()]
        self.assertEqual(len(logged), 2)
        self.assertEqual({r.levelname for r in logged}, {"DEBUG"})
