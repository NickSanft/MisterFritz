"""
Tests for the Phase 1 thread-safety work in document_engine.py:

  - VECTORSTORE_LOCK is held when reading/writing GLOBAL_VECTORSTORE
  - ingestion_worker exits cleanly on the _SHUTDOWN_SENTINEL
  - shutdown() is idempotent and safe to call when nothing started

document_engine has a heavy import chain (chroma, langchain, easyocr,
PyMuPDF, watchdog). We stub the few that aren't installable in this
environment so the import itself succeeds.
"""
import codecs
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
import shutil
import tempfile
import unittest.mock
from unittest.mock import MagicMock, patch

import pypdf

from library import Found, Source


def _threads_for_readers(max_workers, mp_context):
    """In place of ProcessPoolExecutor: in this process, where the stubs are."""
    return document_engine.concurrent.futures.ThreadPoolExecutor(max_workers)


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


    def test_it_leaves_what_it_hasnt_begun(self):
        """A folder of scans would keep him for an hour. The next start sees them."""
        at, go_on, done = threading.Event(), threading.Event(), []

        def process(_store, _action, path, _splitter):
            done.append(path)
            at.set()
            go_on.wait(timeout=10)

        worker = threading.Thread(target=document_engine.ingestion_worker, daemon=True)
        with patch.object(document_engine, "_process_one_ingestion", process), \
                patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()), \
                patch.object(document_engine, "SETTLES_IN", 0.1), \
                patch.object(document_engine, "_OBSERVER", None), \
                patch.object(document_engine, "_WORKER_THREAD", worker):
            for name in ("one.pdf", "two.pdf", "three.pdf"):
                document_engine.INGESTION_QUEUE.put(("add", name))
            worker.start()
            self.assertTrue(at.wait(timeout=10))
            document_engine.shutdown(timeout=0.1)
            self.assertIs(document_engine._WORKER_THREAD, worker, "it is still at the first")
            go_on.set()
            document_engine.shutdown(timeout=10)
            self.assertIsNone(document_engine._WORKER_THREAD)
        self.assertEqual(done, ["one.pdf"])
        while not document_engine.INGESTION_QUEUE.empty():      # the second sentinel
            document_engine.INGESTION_QUEUE.get_nowait()
            document_engine.INGESTION_QUEUE.task_done()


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
        self.assertEqual(document_engine._load_index_manifest(), {self.path: {**self.SEEN, "pieces": most + 200}},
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
        with patch.object(document_engine, "_read_table", side_effect=PermissionError("open in Excel")), \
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

    LOADERS = ("UnstructuredWordDocumentLoader", "UnstructuredExcelLoader")
    READERS = ("_read_table", "_read_text")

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
        for name in self.READERS:
            patcher = unittest.mock.patch.object(document_engine, name, return_value=["a document"])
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
        for name in self.LOADERS + self.READERS:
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
        manifest.assert_called_once_with("delete", big)
        vectorstore.add_documents.assert_not_called()

    def test_a_vanished_file_is_still_handled_before_the_size_check(self):
        gone = str(self.tmp / "never-existed.pdf")
        self.assertIsNone(document_engine.load_document_by_extension(gone))

    def test_the_default_is_generous_enough_for_real_paperwork(self):
        """A cap that rejected somebody's actual scanned documents would be
        removed rather than tuned, which would leave nothing."""
        import fritz_utils
        self.assertGreaterEqual(fritz_utils.DOC_MAX_FILE_MB, 50)


class TestAPageWithTooMuchInIt(unittest.TestCase):
    """pypdf 7 reads two million numbers and commands of a page and no more,
    which a detailed map has, and PyPDFLoader then gives nothing of the PDF."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        limit = pypdf.apply_configuration(stream_parsing_work_maximum_count=500)
        limit.__enter__()
        self.addCleanup(limit.__exit__, None, None, None)

    def _pdf(self, *pages: str) -> str:
        """A PDF with these words on its pages: "map" has a thousand lines
        drawn there too. (pypdf passes over a page without a word on it.)"""
        objects = ["<</Type/Catalog/Pages 2 0 R>>",
                   f"<</Type/Pages/Count {len(pages)}/Kids[{' '.join(f'{4 + 2 * n} 0 R' for n in range(len(pages)))}]>>",
                   "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
        for n, words in enumerate(pages):
            drawn = f"BT /F1 12 Tf 72 720 Td ({words}) Tj ET" + " 0 0 m 9 9 l S" * 1000 * (words == "map")
            objects += [f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {5 + 2 * n} 0 R/Resources<</Font<</F1 3 0 R>>>>>>",
                        f"<</Length {len(drawn)}>>stream\n{drawn}\nendstream"]
        out, places = "%PDF-1.7\n", []
        for number, body in enumerate(objects, 1):
            places.append(len(out))
            out += f"{number} 0 obj{body}endobj\n"
        table = "".join(f"{place:010} 00000 n \n" for place in places)
        out += (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
                f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{len(out)}\n%%EOF")
        path = self.tmp / "atlas.pdf"
        path.write_bytes(out.encode("latin-1"))
        return str(path)

    FIRST, LAST = "The butler keeps the keys to the cellar.", "The spoons are counted on Fridays."

    def test_the_others_are_read(self):
        path = self._pdf(self.FIRST, "map", self.LAST)
        with self.assertRaises(pypdf.errors.LimitReachedError):
            document_engine.PyPDFLoader(path).load()
        with self.assertLogs("document_engine", "WARNING") as said:
            docs = document_engine.load_document_by_extension(path)
        self.assertEqual([(d.page_content, d.metadata["page"], d.metadata["source"]) for d in docs],
                         [(self.FIRST, 0, path), ("", 1, path), (self.LAST, 2, path)])
        [line] = said.output
        self.assertIn("Page 2 of atlas.pdf is left out", line)

    def test_one_without_such_a_page_is_read_as_ever(self):
        path = self._pdf(self.FIRST, self.LAST)
        with patch.object(document_engine, "_all_but_the_crowded", side_effect=AssertionError):
            docs = document_engine.load_document_by_extension(path)
        self.assertEqual([(d.page_content, d.metadata["page"]) for d in docs], [(self.FIRST, 0), (self.LAST, 1)])

    def test_one_that_is_no_pdf_still_couldnt_be_read(self):
        path = self.tmp / "junk.pdf"
        path.write_bytes(b"%PDF-1.7 and nothing more")
        with self.assertLogs("document_engine", "WARNING"):
            self.assertIsNone(document_engine.load_document_by_extension(str(path)))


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
        patcher = patch.object(document_engine.concurrent.futures, "ProcessPoolExecutor",
                               side_effect=_threads_for_readers)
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
        self.readers.assert_called_once()
        self.assertEqual(self.readers.call_args.kwargs["max_workers"], document_engine.READERS_AT_ONCE)
        # Not a copy of a Python with many threads, which is Linux's own way.
        self.assertEqual(self.readers.call_args.kwargs["mp_context"].get_start_method(), "spawn")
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

class TestATextFileOfAnyEncoding(unittest.TestCase):
    """What Windows' older editors write, and Excel as CSV, was left out: the
    way it was to be told took a package that is nowhere in the list."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _read(self, name, raw):
        path = self.tmp / name
        path.write_bytes(raw)
        docs = document_engine.load_document_by_extension(str(path))
        return docs and "\n".join(d.page_content for d in docs)

    def test_it_is_read(self):
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
            with self.subTest(encoding):
                self.assertEqual(self._read("a.txt", "Le café, 20 €".encode(encoding)), "Le café, 20 €")
                self.assertEqual(self._read("a.md", "# Café".encode(encoding)), "# Café")
                self.assertEqual(self._read("a.csv", "what,much\ncafé,20 €\n".encode(encoding)), "what: café\nmuch: 20 €")
        self.assertEqual(self._read("b.csv", "who,where\nŁukasz,Łódź\n".encode()), "who: Łukasz\nwhere: Łódź")
        self.assertEqual(self._read("c.txt", "a \ufffd in it".encode()), "a \ufffd in it")
        for name in ("a.txt", "a.csv"):
            self.assertFalse(self._read(name, b""))

    def test_it_is_as_langchain_had_it(self):
        """What is in the library already is read the same way."""
        from langchain_community.document_loaders import CSVLoader, TextLoader
        for name, loader, words in (("a.txt", TextLoader, "one\r\ntwo\rthree\n\nfour"),
                                    ("a.csv", CSVLoader, ' what ,much,\r\n" rent, all ",900\n,\r\na,b,c,d , e\n\n"two\r\nlines",1,2\n')):
            with self.subTest(name):
                path = self.tmp / name
                path.write_bytes(words.encode())
                self.assertEqual(document_engine.load_document_by_extension(str(path)), loader(str(path), encoding="utf-8").load())

    def test_of_one_with_some_damage_the_rest_is_read(self):
        """Not all of it in the wrong letters for one that is bad."""
        words = "what,where\nКлючи,в подвале\n"
        self.assertEqual(self._read("a.txt", words.encode()[:-2]), words[:-2] + "\ufffd")
        self.assertEqual(self._read("a.csv", words.encode() + b"\xff,\n"), "what: Ключи\nwhere: в подвале\nwhat: \ufffd\nwhere: ")
        self.assertEqual(self._read("a.txt", codecs.BOM_UTF8 + words.encode() + b"\xff"), words + "\ufffd")
        for words in (words, "plain words"):
            self.assertEqual(self._read("a.txt", words.encode("utf-16") + b"!"), words + "\ufffd")
        self.assertEqual(self._read("a.txt", "Le café, à 20 €".encode("cp1252") + b"\x81"), "Le café, à 20 €\ufffd")

    def test_what_is_no_text_is_not(self):
        for name in ("a.txt", "a.csv"):
            with self.subTest(name), self.assertLogs("document_engine", "WARNING") as said:
                self.assertIsNone(self._read(name, b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"))
                self.assertIn("it isn't text", said.output[0])


class _RealFolder(unittest.TestCase):
    """A folder that is really watched, named as it is by default, and a real
    Chroma. The readers are threads, and what takes a minute takes a moment."""

    def setUp(self):
        from chromadb.api.shared_system_client import SharedSystemClient
        from langchain_core.embeddings import DeterministicFakeEmbedding
        SharedSystemClient.clear_system_cache()
        self.addCleanup(SharedSystemClient.clear_system_cache)
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.input = self.tmp / "input"
        self.input.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        self.away = False
        case = self

        class Embedder(DeterministicFakeEmbedding):
            """Ollama, which may be away."""

            def embed_documents(self, texts):
                if case.away:
                    raise ConnectionError("Ollama is away")
                return super().embed_documents(texts)

            def embed_query(self, text):
                if case.away:
                    raise ConnectionError("Ollama is away")
                return super().embed_query(text)

        while not document_engine.INGESTION_QUEUE.empty():
            document_engine.INGESTION_QUEUE.get_nowait()
            document_engine.INGESTION_QUEUE.task_done()
        for name, stub in {
            "DOC_FOLDER": "./input", "INDEXED_FILES_PATH": str(self.tmp / "indexed_files.txt"),
            "CHROMA_DB_PATH": str(self.tmp / "store"), "embedder": lambda: Embedder(size=4),
            "GLOBAL_VECTORSTORE": None, "_OBSERVER": None, "_WORKER_THREAD": None, "_OWED": {}, "_GIVEN_UP": {}, "_WATCHED": (None, None),
            "SETTLES_IN": 0.2, "TRY_AGAIN_AFTER": 0.3,
        }.items():
            patcher = patch.object(document_engine, name, stub)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(document_engine.concurrent.futures, "ProcessPoolExecutor",
                               side_effect=_threads_for_readers)
        self.readers = patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(document_engine.shutdown)

    def write(self, name, words):
        path = self.input / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(words, encoding="utf-8")
        return path

    def stored(self):
        return sorted(document_engine._opened().get(include=["documents"])["documents"])

    @staticmethod
    def named(*parts):
        """As the folder's walk names it, and as it is stored."""
        return os.path.join("./input", *parts)

    def until(self, true):
        ends = time.monotonic() + 15
        while not true() and time.monotonic() < ends:
            time.sleep(0.02)
        self.assertTrue(true())

    def soon(self, files):
        """He knows these and nothing else, before long: {name: words}."""
        names, words = sorted(files), sorted(files.values())
        ends = time.monotonic() + 15
        while time.monotonic() < ends:
            if self.stored() == words and sorted(document_engine._load_index_manifest()) == names and not document_engine._OWED:
                return
            time.sleep(0.05)
        self.assertEqual((self.stored(), sorted(document_engine._load_index_manifest()), document_engine._OWED),
                         (words, names, {}))


class TestWhatIsTakenAwayIsForgotten(_RealFolder):
    def test_a_folder_moved_out(self):
        """One event for the folder, and none for what was in it: he answered
        from it until the next start, to whoever may ask."""
        self.write("taxes/2025.txt", "my salary is 100")
        self.write("taxes/older/2024.txt", "my salary was 90")
        self.write("recipe.txt", "flour and water")
        self.assertEqual(len(self.stored()), 3)
        os.rename(self.input / "taxes", self.tmp / "elsewhere")
        self.soon({self.named("recipe.txt"): "flour and water"})

    def test_a_folder_named_like_a_document(self):
        self.write("letters.txt/one.txt", "Dear Sir")
        self.assertEqual(self.stored(), ["Dear Sir"])
        os.rename(self.input / "letters.txt", self.tmp / "elsewhere")
        self.soon({})

    def test_a_folder_renamed_is_known_by_its_new_name(self):
        self.write("old/notes.txt", "the gate code")
        self.assertEqual(self.stored(), ["the gate code"])
        os.rename(self.input / "old", self.input / "new")
        self.soon({self.named("new", "notes.txt"): "the gate code"})

    def test_the_whole_folder_and_a_new_one_in_its_place(self):
        """Its watch goes with it, into the Recycle Bin too, of which nothing
        is said at all: what was put into the new one was not noticed."""
        for number, away in enumerate((lambda: os.rename(self.input, self.tmp / "recycled"),
                                       lambda: shutil.rmtree(self.input))):
            old, new = f"the old ones {number}", f"the new ones {number}"
            self.write("old/notes.txt", old)
            self.soon({self.named("old", "notes.txt"): old})
            worker, watch = document_engine._WORKER_THREAD, document_engine._OBSERVER
            away()
            self.assertEqual(self.stored(), [])
            self.assertTrue(self.input.is_dir())
            for thread in (worker, watch):
                thread.join(timeout=15)
                self.assertFalse(thread.is_alive(), "two more threads for each folder deleted")
            self.write("notes.txt", new)
            self.soon({self.named("notes.txt"): new})
            (self.input / "notes.txt").unlink()
            self.soon({})

    def test_a_drive_that_is_away_takes_nothing_with_it(self):
        """Windows says of it that the folder was deleted. Hours of reading
        scans went with it, for a cable that came loose."""
        (self.tmp / "drive").mkdir()
        os.rename(self.input, self.tmp / "drive" / "input")
        self.input = self.tmp / "drive" / "input"
        with patch.object(document_engine, "DOC_FOLDER", os.path.join(".", "drive", "input")):
            self.write("a.txt", "a long scan")
            self.assertEqual(self.stored(), ["a long scan"])
            document_engine._OBSERVER.stop()
            document_engine._OBSERVER.join()
            os.rename(self.tmp / "drive", self.tmp / "loose")
            document_engine.INGESTION_QUEUE.put(("gone", document_engine.DOC_FOLDER))
            document_engine.INGESTION_QUEUE.join()
            self.assertEqual(self.stored(), ["a long scan"])
            os.rename(self.tmp / "loose", self.tmp / "drive")
            with patch.object(document_engine, "load_document_by_extension") as read:
                self.assertEqual(self.stored(), ["a long scan"])
                read.assert_not_called()
            self.write("b.txt", "and another")
            self.until(lambda: self.stored() == ["a long scan", "and another"])
            # Away and back between two questions: its watch has ended all the same.
            document_engine.INGESTION_QUEUE.join()
            before = document_engine._OBSERVER
            document_engine.INGESTION_QUEUE.put(("gone", document_engine.DOC_FOLDER))
            document_engine.INGESTION_QUEUE.join()
            self.assertEqual(self.stored(), ["a long scan", "and another"])
            self.assertIsNot(document_engine._OBSERVER, before)

    def test_nor_where_an_empty_place_is_left_of_it(self):
        """Linux has a drive in a folder of another, which is there without it."""
        self.write("a.txt", "a long scan")
        self.assertEqual(self.stored(), ["a long scan"])
        here, number = document_engine._WATCHED
        for gone, there in ((lambda: os.rename(self.input, self.tmp / "loose"), None),      # and its parent stands
                            (self.input.mkdir, self.input.rmdir)):                          # or it is one itself
            gone()
            with patch.object(document_engine, "_WATCHED", (here + 1, number)):             # on another drive, then
                self.assertEqual(self.stored(), ["a long scan"])
                self.assertEqual(document_engine._WATCHED, (here + 1, None), "watched anew once it is back")
            if there:
                there()
        os.rename(self.tmp / "loose", self.input)
        # Another drive's, with something in it, is another folder.
        with patch.object(document_engine, "_WATCHED", (here + 1, number)):
            before = document_engine._OBSERVER
            self.assertEqual(self.stored(), ["a long scan"])
            self.assertIsNot(document_engine._OBSERVER, before)

    def test_what_he_is_at_as_the_folder_goes_isnt_stored_after(self):
        """A scan takes minutes. The one who read it stored it in the new index,
        or took the new documents of the same names out of it."""
        self.write("a.txt", "words")
        self.assertEqual(self.stored(), ["words"])
        reading, go_on, real = threading.Event(), threading.Event(), document_engine.load_document_by_extension

        def load(path):
            docs = real(path)
            if path.endswith("scan.txt"):
                reading.set()
                go_on.wait(timeout=30)
            return docs

        first, stop = document_engine._WORKER_THREAD, document_engine.shutdown
        with patch.object(document_engine, "load_document_by_extension", load), \
                patch.object(document_engine, "shutdown", lambda: stop(timeout=0.1)):
            self.write("scan.txt", "my salary is 100")
            self.assertTrue(reading.wait(timeout=15))
            # Of the old folder, and not to be taken for the new one's.
            document_engine.INGESTION_QUEUE.put(("delete", self.named("a.txt")))
            os.rename(self.input, self.tmp / "elsewhere")
            self.input.mkdir()
            self.write("a.txt", "new words")
            try:
                for _ in range(2):
                    self.assertEqual(document_engine.query_documents("My salary?"), document_engine.STILL_READING)
                self.assertIs(document_engine._WORKER_THREAD, first)
            finally:
                go_on.set()
            first.join(timeout=15)
            self.soon({self.named("a.txt"): "new words"})
            self.assertTrue(document_engine._WORKER_THREAD.is_alive())
            self.write("b.txt", "and more")
            self.soon({self.named("a.txt"): "new words", self.named("b.txt"): "and more"})


class TestAnEmptyLibrary(_RealFolder):
    """He is new, or his owner has put nothing there: each question was
    searched for four times over, and four times put to a model."""

    def test_it_is_said_at_once(self):
        with patch.object(document_engine, "app") as app:
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.NO_DOCUMENTS)
            self.assertEqual(document_engine.look_up("The gate?"),
                             (document_engine.NO_DOCUMENTS, ()))
            app.stream.assert_not_called()
            app.stream.return_value = [{"generate_rag": {"generation": "It is green.", "documents": []}}]
            self.write("gate.txt", "the gate is green")
            self.soon({self.named("gate.txt"): "the gate is green"})
            self.assertEqual(document_engine.query_documents("The gate?"), "It is green.")

    def test_not_while_the_first_one_is_being_read(self):
        reading, go_on, real = threading.Event(), threading.Event(), document_engine.load_document_by_extension
        self.addCleanup(go_on.set)

        def load(path):
            reading.set()
            go_on.wait(timeout=15)
            return real(path)
        with patch.object(document_engine, "load_document_by_extension", load), patch.object(document_engine, "app"):
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.NO_DOCUMENTS)
            self.write("gate.txt", "the gate is green")
            self.assertTrue(reading.wait(timeout=15))
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.STILL_READING)
            go_on.set()
            self.soon({self.named("gate.txt"): "the gate is green"})

    def test_nor_where_the_first_one_couldnt_be_read_yet(self):
        with patch.object(document_engine, "app"), self.assertLogs("document_engine", "WARNING"):
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.NO_DOCUMENTS)
            self.away = True
            self.write("gate.txt", "the gate is green")
            self.until(lambda: self.named("gate.txt") in document_engine._OWED)
            self.until(lambda: not document_engine.INGESTION_QUEUE.unfinished_tasks)
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.NONE_READ_YET)
            self.away = False
            self.soon({self.named("gate.txt"): "the gate is green"})

    def test_one_stored_as_he_looks_is_there(self):
        """What is read is asked for before what there is."""
        store = MagicMock()

        def count():
            waiting.unfinished_tasks = 0
            return 0
        store._collection.count.side_effect = count
        with patch.object(document_engine, "INGESTION_QUEUE") as waiting:
            waiting.unfinished_tasks = 1
            self.assertEqual(document_engine._nothing_there(store), document_engine.STILL_READING)

    def test_a_worker_that_fails_doesnt_leave_him_reading_for_good(self):
        document_engine._opened()
        with patch.object(document_engine, "_process_one_ingestion", side_effect=RuntimeError("no")), \
                self.assertLogs("document_engine", "WARNING"):
            document_engine.INGESTION_QUEUE.put(("add", self.named("a.txt")))
            self.until(lambda: not document_engine.INGESTION_QUEUE.unfinished_tasks)
        self.assertEqual(document_engine.query_documents("The gate?"), document_engine.NO_DOCUMENTS)


class TestWhereNothingIsToThePoint(unittest.TestCase):
    def ask(self, relevant):
        doc = types.SimpleNamespace(metadata={"source": "a.txt"}, page_content="the gate is green")
        self.rewriter, self.rag = MagicMock(), MagicMock()
        self.rewriter.invoke.return_value = "another way"
        self.rag.stream.return_value = iter(["It is green."])
        grader = MagicMock()
        grader.batch.side_effect = lambda asked: [types.SimpleNamespace(binary_score=relevant) for _ in asked]
        retriever = MagicMock()
        retriever.return_value.invoke.return_value = [doc]
        with patch.multiple(document_engine, _opened=MagicMock(), get_retriever=retriever, grader_chain=grader,
                            rewriter_chain=self.rewriter, rag_chain=self.rag):
            return document_engine.look_up("The gate?")

    def test_no_model_is_asked_to_answer_from_nothing(self):
        self.assertEqual(self.ask("no"), (document_engine.NOTHING_ON_THAT, ()))
        self.assertEqual(self.rewriter.invoke.call_count, 3)
        self.rag.stream.assert_not_called()

    def test_what_is_to_the_point_is_answered_from(self):
        said = self.ask("yes")
        self.assertEqual(said, ("It is green.", (("a.txt", "", "the gate is green"),)))
        self.rewriter.invoke.assert_not_called()

    def test_his_model_has_what_it_is_from_as_a_last_line(self):
        with patch.object(document_engine, "look_up", return_value=Found("It is green.", (
                Source("a.txt", "", "x"), Source("b.pdf", "page 3", "y"), Source("b.pdf", "page 3", "z")))):
            self.assertEqual(document_engine.query_documents("The gate?"), "It is green.\n\nFrom a.txt; b.pdf, page 3.")


class TestWhereItIsFrom(unittest.TestCase):
    """Plan 28, F29: the sources stand beneath an answer, and not in it."""

    def ask(self, says, *metadata) -> Found:
        docs = [types.SimpleNamespace(metadata=one, page_content=" the gate is green\n") for one in metadata]
        with patch.multiple(document_engine, _opened=MagicMock(), app=MagicMock(**{
                "stream.return_value": [{"generate_rag": {"generation": says, "documents": docs}}]})):
            return document_engine.look_up("The gate?")

    def test_a_page_a_row_and_neither(self):
        found = self.ask("Green.", {"source": "C:/in/Boiler manual.pdf", "page": 13, "start_index": 800},
                         {"source": "gates.csv", "row": 0}, {"source": "a.txt", "start_index": 0})
        self.assertEqual([str(one) for one in found.sources], ["Boiler manual.pdf, page 14", "gates.csv, row 2", "a.txt"])
        self.assertEqual(found.sources[0].passage, "the gate is green")

    def test_what_the_model_cites_all_the_same_is_taken_out(self):
        source = {"source": "Boiler (old).pdf", "page": 13}
        for says in ("It is green [Source: Boiler (old).pdf | Location: Page 14].", "It is green (Boiler (old).pdf, Page 14).",
                     "It is green [Boiler (old).pdf, Page 14]."):
            self.assertEqual(self.ask(says, source).said, "It is green.")
        self.assertEqual(self.ask("Green [a.txt, page 1; b.csv, row 3].", {"source": "a.txt"}, {"source": "b.csv", "row": 1}).said, "Green.")
        for kept in ("Boiler (old).pdf says that it is green.", "Green [see a.txt] (or so)."):
            self.assertEqual(self.ask(kept, source).said, kept)

    def test_a_bracket_that_says_more_is_his_answers(self):
        for says in ("Stop him (delete the lock line from config.txt first).", "It is told of twice (page 14) and well.", "Port 8080 (it is `port=` in config.txt, and needs a restart).",
                     "Open it (config.txt", "Open it (" + "config.txt, " * 60 + "then" + "." * 60):
            self.assertEqual(self.ask(says, {"source": "config.txt"}).said, says)

    def test_none_for_what_they_dont_say(self):
        for says in ("I don't know.", "I don’t know what colour it is.", "**I do not know.**"):
            self.assertEqual(self.ask(says, {"source": "a.txt"}), (says, ()))
        for says in ("Nobody knows: I don't know that he wrote it.", "I don't know the exact figure, but the manual gives 2 bar."):
            self.assertTrue(self.ask(says, {"source": "a.txt"}).sources, says)


class TestWhyItFailedIsForTheLog(unittest.TestCase):
    def test_whoever_asked_is_shown_no_path_of_this_pc(self):
        """Ollama may name the model's file, in its owner's folder."""
        why = "unable to load model: C:\\Users\\somebody\\.ollama\\models\\blobs\\sha256-1"
        for opened, streamed in ((document_engine._CantEmbed(why), None), (None, RuntimeError(why))):
            with self.subTest(opened=opened), patch.object(document_engine, "_opened", side_effect=opened), \
                    patch.object(document_engine, "app") as app, self.assertLogs("document_engine", "WARNING") as logged:
                app.stream.side_effect = streamed
                self.assertEqual(document_engine.query_documents("The gate?"), document_engine.COULD_NOT_LOOK)
            self.assertIn("somebody", logged.output[0])


class TestADocumentThatFailedHasAnotherTry(_RealFolder):
    def test_with_ollama_away_at_the_first_search_the_next_one_finds_it(self):
        self.write("will.txt", "the house goes to Ann")
        self.away = True
        with self.assertLogs("document_engine", "WARNING"):
            self.assertEqual(document_engine.query_documents("Who has the house?"), document_engine.COULD_NOT_LOOK)
            self.assertEqual(document_engine.look_up("Who has the house?"),
                             (document_engine.COULD_NOT_LOOK, ()))
        self.readers.assert_not_called()           # nothing is read for it
        self.assertIsNone(document_engine._OBSERVER, "a watcher for every search that failed")
        self.away = False
        self.assertEqual(self.stored(), ["the house goes to Ann"])
        self.write("more.txt", "and the car to Ben")
        self.soon({self.named("will.txt"): "the house goes to Ann", self.named("more.txt"): "and the car to Ben"})

    def test_a_store_that_is_refused_still_says_so_aloud(self):
        """An answer would carry the PC's own paths to whoever asked."""
        with patch.object(document_engine, "refuse_stored_embedders", side_effect=RuntimeError("not ours")), \
                self.assertRaises(RuntimeError):
            document_engine.query_documents("Who has the house?")

    def test_one_saved_with_ollama_away_is_stored_once_it_is_back(self):
        path = self.write("price.txt", "it costs 20")
        self.assertEqual(self.stored(), ["it costs 20"])
        self.away = True
        with self.assertLogs("document_engine", "WARNING"):
            path.write_text("it costs 30, from May", encoding="utf-8")
            self.until(lambda: self.named("price.txt") in document_engine._OWED)
        time.sleep(1)                                      # several of its turns
        self.assertEqual(document_engine._OWED[self.named("price.txt")][0], 1, "Ollama's absence isn't its failure")
        self.assertEqual(self.stored(), ["it costs 20"])
        self.away = False
        self.soon({self.named("price.txt"): "it costs 30, from May"})

    def test_one_held_shut_as_it_was_saved_is_read_when_it_is_let_go(self):
        path = self.write("rent.csv", "what,much\nrent,900\n")
        self.assertIn("900", "".join(self.stored()))
        real = document_engine._read_table
        with patch.object(document_engine, "_read_table", side_effect=PermissionError("open in Excel")), \
                self.assertLogs("document_engine", "WARNING"):
            path.write_text("what,much\nrent,950 now\n", encoding="utf-8")
            self.until(lambda: document_engine._OWED.get(self.named("rent.csv"), (0,))[0] >= 2)
            self.assertIn("900", "".join(self.stored()))
        self.assertIs(document_engine._read_table, real)
        self.soon({self.named("rent.csv"): "what: rent\nmuch: 950 now"})

    def test_one_that_failed_as_the_index_was_built_too(self):
        self.write("a.csv", "what,much\nrent,900\n")
        self.write("b.txt", "words")
        with patch.object(document_engine, "_read_table", side_effect=PermissionError("open in Excel")), \
                self.assertLogs("document_engine", "WARNING"):
            self.assertEqual(self.stored(), ["words"])
        self.soon({self.named("a.csv"): "what: rent\nmuch: 900", self.named("b.txt"): "words"})

    def test_nor_do_readers_that_wont_start_leave_it_for_a_restart(self):
        self.write("a.txt", "words")
        self.readers.side_effect = OSError("no more processes")
        with self.assertLogs("document_engine", "WARNING"):
            document_engine._opened()
        self.readers.side_effect = _threads_for_readers
        self.soon({self.named("a.txt"): "words"})

    def test_one_that_is_too_large_by_then_is_owed_nothing(self):
        """It isn't written down as read, so it was tried again at once, and
        again, with no end."""
        self.write("a.txt", "words")
        store = document_engine._opened()
        path = self.named("b.txt")
        with patch.object(document_engine, "DOC_MAX_FILE_MB", 0), self.assertLogs("document_engine", "WARNING"):
            document_engine._OWED[path] = (1, time.monotonic() + 1000)
            self.write("b.txt", "too many words")
            document_engine._process_one_ingestion(store, "update", path, document_engine._text_splitter())
            self.assertNotIn(path, document_engine._OWED)

    def test_one_saved_again_begins_its_tries_anew(self):
        """Given up on, or down to a try an hour, it is another document now."""
        path = self.write("rent.csv", "what,much\nrent,900\n")
        self.stored()
        with patch.object(document_engine, "_read_table", side_effect=PermissionError("open in Excel")), \
                self.assertLogs("document_engine", "WARNING"):
            document_engine._OWED[self.named("rent.csv")] = (9, time.monotonic() + 1000)
            path.write_text("what,much\nrent,950 now\n", encoding="utf-8")
            self.until(lambda: document_engine._OWED.get(self.named("rent.csv"), (9,))[0] < 9)


class TestHowOftenItIsTried(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(document_engine, "_OWED", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        with tempfile.NamedTemporaryFile(delete=False) as f:
            self.path = f.name

    def test_less_and_less_and_then_no_more(self):
        waits = []
        with patch.object(document_engine.time, "monotonic", return_value=1000.0):
            for _ in range(document_engine.MOST_TRIES):
                document_engine._owe(self.path)
                waits.append(document_engine._until_the_next_try() / 60)
            self.assertEqual(waits[:8], [1, 2, 4, 8, 16, 32, 60, 60])
            self.assertTrue(20 < sum(waits) / 60 < 30, "about a day")
            with self.assertLogs("document_engine", "WARNING") as told:
                document_engine._owe(self.path)
        self.assertIn("Given up on", told.output[0])
        self.assertIsNone(document_engine._until_the_next_try())

    def test_one_that_is_gone_is_owed_nothing(self):
        document_engine._owe(self.path)
        os.unlink(self.path)
        document_engine._owe(self.path)
        self.assertEqual(document_engine._OWED, {})

    def test_with_ollama_away_they_all_wait(self):
        away = MagicMock()
        away.embeddings.embed_query.side_effect = ConnectionError("away")
        document_engine._OWED.update({"soon": (3, 0.0), "later": (5, 1e12)})
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", away), \
                patch.object(document_engine, "_get_file_signature", return_value={"size": 1}), \
                patch.object(document_engine, "_ingest") as tried:
            document_engine._try_one_again()
            tried.assert_not_called()
            self.assertEqual(document_engine._OWED["later"], (5, 1e12))
            self.assertEqual(document_engine._OWED["soon"][0], 3)
            self.assertGreater(document_engine._until_the_next_try(), 50)
            away.embeddings.embed_query.side_effect = None
            document_engine._try_one_again()
            tried.assert_called_once_with(away, {"soon": {"size": 1}})

    def test_one_that_went_while_it_waited_is_dropped(self):
        """Its turn would never pass, and the worker would do nothing else."""
        document_engine._OWED["nowhere.txt"] = (2, 0.0)
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            document_engine._try_one_again()
        self.assertEqual(document_engine._OWED, {})

    def test_one_that_takes_its_reader_down_is_left_alone(self):
        """Which one it was isn't known until each is read by itself. That it
        has a reader of its own then keeps the rest of him standing."""
        broken = document_engine.BrokenProcessPool("the process was ended")
        with patch.object(document_engine.concurrent.futures, "ProcessPoolExecutor", _threads_for_readers), \
                patch.object(document_engine, "load_document_by_extension", side_effect=broken), \
                self.assertLogs("document_engine", "WARNING"):
            document_engine._ingest(MagicMock(), {self.path: {}, __file__: {}})
            self.assertEqual(set(document_engine._OWED), {self.path, __file__})
            document_engine._ingest(MagicMock(), {self.path: document_engine._get_file_signature(self.path)})
        self.assertEqual(set(document_engine._OWED), {__file__})
        with patch.object(document_engine, "_load_index_manifest", return_value={}), \
                patch.object(document_engine, "_is_document", return_value=True):
            self.assertEqual(document_engine.how_it_stands([self.path]), {self.path: "failed"})


class TestHowItStandsWithEach(_RealFolder):
    """The panel listed every file in the folder as though he had it: a scan
    without a word he can read, one too large, a kind he doesn't read."""

    def stands(self):
        return {os.path.basename(path): how for path, how in
                document_engine.how_it_stands([self.named(name) for name in sorted(os.listdir(self.input))]).items()}

    def test_from_the_folder_as_it_is_found_to_what_he_made_of_it(self):
        self.write("tea.txt", "Earl Grey.")
        self.write("scan.txt", "  \n ")
        self.write("deck.pptx", "slides")
        self.write("huge.csv", "a,b")
        too_large = patch.object(document_engine, "DOC_MAX_FILE_MB", 1)
        too_large.start()
        self.addCleanup(too_large.stop)
        (self.input / "huge.csv").write_bytes(b"x" * (1024 * 1024 + 1))
        self.assertEqual(self.stands(), {"tea.txt": "new", "scan.txt": "new", "deck.pptx": "kind", "huge.csv": "too large"})
        with self.assertLogs(document_engine.logger, "WARNING") as logs:
            self.assertEqual(self.stored(), ["Earl Grey."])
        self.assertTrue(any("Nothing in scan.txt can be read" in line for line in logs.output), logs.output)
        self.assertEqual(self.stands(), {"tea.txt": "read", "scan.txt": "no text", "deck.pptx": "kind", "huge.csv": "too large"})
        # Its words came: read. And one more is his to look at, by himself.
        self.write("scan.txt", "Sugar, two.")
        self.write("milk.txt", "None.")
        self.assertIn(self.stands()["scan.txt"], ("waiting", "read"))
        self.until(lambda: self.stands() == {"tea.txt": "read", "scan.txt": "read", "milk.txt": "read", "deck.pptx": "kind", "huge.csv": "too large"})

    def test_one_he_couldnt_store_is_owed_and_then_given_up(self):
        self.write("tea.txt", "Earl Grey.")
        self.assertEqual(self.stored(), ["Earl Grey."])
        self.away = True
        self.write("milk.txt", "None.")
        self.until(lambda: self.stands()["milk.txt"] == "owed")
        document_engine.shutdown()
        with patch.object(document_engine, "MOST_TRIES", 0):
            document_engine._owe(self.named("milk.txt"))
        self.assertEqual(self.stands(), {"tea.txt": "read", "milk.txt": "failed"})
        self.write("milk.txt", "A little.")
        self.assertEqual(self.stands()["milk.txt"], "new", "changed since")

    def test_one_sent_to_the_panel_is_read_whole_and_so_is_the_next(self):
        """It comes by a rename, and the watcher is told of no other name."""
        import admin_panel
        self.stored()
        self.assertEqual(admin_panel._put_down(str(self.input), "tea.txt", b"Earl Grey.", False), ("tea.txt", None))
        self.soon({self.named("tea.txt"): "Earl Grey."})
        self.assertEqual(admin_panel._put_down(str(self.input), "tea.txt", b"Assam, now.", True), ("tea.txt", None))
        self.soon({self.named("tea.txt"): "Assam, now."})
        self.assertEqual(admin_panel._put_down(str(self.input), "tea.txt", b"Mint.", False), ("tea (2).txt", "tea.txt"))
        self.soon({self.named("tea.txt"): "Assam, now.", self.named("tea (2).txt"): "Mint."})
        self.assertEqual(sorted(os.listdir(self.input)), ["tea (2).txt", "tea.txt"])

    def test_a_scan_from_before_that_was_written_down(self):
        """It stood in the manifest as read like any other. Nothing is read
        again for it."""
        self.write("tea.txt", "Earl Grey.")
        self.write("scan.txt", " ")
        document_engine._opened()
        document_engine.shutdown()
        manifest = document_engine._load_index_manifest()
        for as_read in manifest.values():
            del as_read["pieces"]
        document_engine._write_index_manifest(manifest)
        self.assertEqual(self.stands(), {"tea.txt": "read", "scan.txt": "read"})
        document_engine.GLOBAL_VECTORSTORE = None
        with patch.object(document_engine, "_ingest") as ingest:
            document_engine._opened()
        ingest.assert_not_called()
        self.assertEqual(self.stands(), {"tea.txt": "read", "scan.txt": "no text"})


class TestTwoFirstSearchesAtOnce(_RealFolder):
    def test_build_one_index_between_them(self):
        self.write("notes.txt", "the gate code")
        started, real = [], document_engine.initialize_vectorstore

        def slowly():
            started.append(1)
            time.sleep(0.3)
            return real()

        with patch.object(document_engine, "initialize_vectorstore", slowly):
            with document_engine.concurrent.futures.ThreadPoolExecutor(4) as people:
                found = [f.result() for f in [people.submit(self.stored) for _ in range(4)]]
        self.assertEqual((len(started), found), (1, [["the gate code"]] * 4))

    def test_the_second_is_told_where_that_takes_long(self):
        """A reader that hangs, or a thousand documents: each search that waits
        has a thread, and there are eight for all of Discord."""
        self.write("notes.txt", "the gate code")
        reading, go_on = threading.Event(), threading.Event()
        real = document_engine._keep

        def keep(*args):
            reading.set()
            go_on.wait(timeout=30)
            return real(*args)

        with patch.object(document_engine, "_keep", keep), patch.object(document_engine, "WAITS_FOR_IT", 0.1):
            first = threading.Thread(target=self.stored)
            first.start()
            try:
                self.assertTrue(reading.wait(timeout=15))
                self.assertEqual(document_engine.query_documents("The gate?"), document_engine.STILL_READING)
                self.assertEqual(document_engine.look_up("The gate?"),
                                 (document_engine.STILL_READING, ()))
            finally:
                go_on.set()
                first.join(timeout=15)
            self.assertEqual(self.stored(), ["the gate code"])

    def test_one_told_so_as_he_looks_hears_it_as_it_is(self):
        with patch.object(document_engine, "_opened"), \
                patch.object(document_engine.app, "stream", side_effect=document_engine._StillReading):
            self.assertEqual(document_engine.query_documents("The gate?"), document_engine.STILL_READING)
            self.assertEqual(document_engine.look_up("The gate?"),
                             (document_engine.STILL_READING, ()))

    def test_the_panels_button_before_the_first_search_is_kept(self):
        self.write("a.txt", "words")
        for item in (("delete", self.named("a.txt")), ("reindex", self.named("a.txt")), document_engine._SHUTDOWN_SENTINEL):
            document_engine.INGESTION_QUEUE.put(item)
        with patch.object(document_engine, "_process_one_ingestion") as done:
            document_engine._opened()
            document_engine.INGESTION_QUEUE.join()
        self.assertEqual([call.args[1:3] for call in done.call_args_list], [("reindex", self.named("a.txt"))])
        document_engine._WORKER_THREAD.join(timeout=0.5)
        self.assertTrue(document_engine._WORKER_THREAD.is_alive(), "ended by what was meant for another")

    def test_a_worker_that_wont_start_isnt_taken_for_one(self):
        self.write("notes.txt", "the gate code")
        real = threading.Thread

        def thread(*args, **more):
            made = real(*args, **more)
            if more.get("name") == "ingestion-worker":
                made.start = MagicMock(side_effect=RuntimeError("can't start new thread"))
            return made

        with patch.object(document_engine.threading, "Thread", thread), self.assertRaises(RuntimeError):
            document_engine._opened()
        self.assertEqual(self.stored(), ["the gate code"])
        self.assertTrue(document_engine._WORKER_THREAD.is_alive())

    def test_one_that_is_built_is_not_searched_before_it_is_whole(self):
        self.write("notes.txt", "the gate code")
        seen, real = [], document_engine._keep

        def keep(*args):
            seen.append(document_engine.GLOBAL_VECTORSTORE)
            return real(*args)

        with patch.object(document_engine, "_keep", keep):
            document_engine._opened()
        self.assertEqual(seen, [None])


class TestWhatChangesIsReadOnce(_RealFolder):
    def test_one_replaced_by_a_new_file_keeps_nothing_of_the_old(self):
        path = self.write("price.txt", "it costs 20")
        self.assertEqual(self.stored(), ["it costs 20"])
        new = self.write("price.tmp", "it costs 30, from May")
        os.replace(new, path)
        self.soon({self.named("price.txt"): "it costs 30, from May"})

    def test_one_that_came_while_the_others_were_read(self):
        self.write("a.txt", "the first")
        real = document_engine._keep

        def keep(*args):
            if not (self.input / "b.txt").exists():
                self.write("b.txt", "the second")
                time.sleep(0.5)
            return real(*args)

        with patch.object(document_engine, "_keep", keep):
            document_engine._opened()
        self.soon({self.named("a.txt"): "the first", self.named("b.txt"): "the second"})

    def test_one_that_goes_as_the_folder_is_listed(self):
        self.write("a.txt", "words")
        self.write("b.txt", "gone in a moment")
        real = document_engine._get_file_signature

        def looked_at(path):
            if path.endswith("b.txt") and os.path.exists(path):
                os.unlink(path)
            return real(path)

        with patch.object(document_engine, "_get_file_signature", looked_at):
            self.assertEqual(self.stored(), ["words"])

    def test_one_out_of_reach_keeps_its_words_and_stops_nobody(self):
        self.write("a.txt", "words")
        self.write("b.txt", "more words")
        self.stored()
        document_engine.shutdown()
        self.write("c.txt", "never seen")
        real = document_engine._get_file_signature

        def looked_at(path):
            if not path.endswith("a.txt"):
                raise PermissionError("not yours")
            return real(path)

        with patch.object(document_engine, "GLOBAL_VECTORSTORE", None), \
                patch.object(document_engine, "_get_file_signature", looked_at), \
                self.assertLogs("document_engine", "WARNING"):
            self.assertEqual(self.stored(), ["more words", "words"])

    def test_offices_note_beside_an_open_document_is_none(self):
        self.write("a.txt", "words")
        self.stored()
        with patch.object(document_engine, "load_document_by_extension",
                          side_effect=document_engine.load_document_by_extension) as read:
            self.write("~$rent.txt", "Nick has it open")
            self.write("b.txt", "more words")
            self.soon({self.named("a.txt"): "words", self.named("b.txt"): "more words"})
        self.assertEqual({call.args[0] for call in read.call_args_list}, {self.named("b.txt")})

    def test_one_too_large_and_then_as_it_was(self):
        """Put back from a backup, with the time it had: it was taken for stored."""
        path = self.write("a.txt", "words")
        was = path.stat().st_mtime
        self.assertEqual(self.stored(), ["words"])
        with patch.object(document_engine, "DOC_MAX_FILE_MB", 0), self.assertLogs("document_engine", "WARNING"):
            path.write_text("far too many words", encoding="utf-8")
            self.soon({})
        self.write("a.tmp", "words")
        os.utime(self.input / "a.tmp", (was, was))
        os.replace(self.input / "a.tmp", path)
        self.soon({self.named("a.txt"): "words"})

    def test_the_panels_button_stands(self):
        """With Ollama away, and with the file's own events beside it."""
        self.write("a.txt", "words")
        self.stored()
        path = self.named("a.txt")
        with patch.object(document_engine, "load_document_by_extension",
                          side_effect=document_engine.load_document_by_extension) as read:
            for action in ("reindex", "update"):
                document_engine.INGESTION_QUEUE.put((action, path))
            document_engine.INGESTION_QUEUE.join()
            self.assertEqual(read.call_count, 1)
            self.away = True
            with self.assertLogs("document_engine", "WARNING"):
                document_engine.INGESTION_QUEUE.put(("reindex", path))
                document_engine.INGESTION_QUEUE.join()
            self.assertEqual((read.call_count, list(document_engine._OWED)), (2, [path]))
            self.away = False
            self.until(lambda: read.call_count == 3)
            self.soon({path: "words"})

    def test_one_stored_as_it_is_isnt_read_again_unless_told(self):
        self.write("a.txt", "words")
        path = self.named("a.txt")
        self.stored()
        with patch.object(document_engine, "load_document_by_extension",
                          side_effect=document_engine.load_document_by_extension) as read:
            for action, times in (("update", 0), ("add", 0), ("reindex", 1)):
                document_engine._process_one_ingestion(document_engine._opened(), action, path,
                                                       document_engine._text_splitter())
                self.assertEqual(read.call_count, times, action)
        self.assertEqual(self.stored(), ["words"])

    def test_a_folder_that_cant_be_watched_is_searched(self):
        self.write("a.txt", "words")
        with patch.object(document_engine, "Observer", side_effect=OSError("inotify watch limit reached")), \
                self.assertLogs("document_engine", "WARNING"):
            self.assertEqual(self.stored(), ["words"])

    def test_the_panels_button_reads_it_again_and_adds_no_second(self):
        import admin_panel
        self.write("sub/a.txt", "words")
        self.assertEqual(self.stored(), ["words"])
        with patch.object(admin_panel, "DOC_FOLDER", "./input"), patch.object(admin_panel, "audit_log"):
            app = admin_panel.create_app(password="test-pw", chat_password=None)
            from starlette.testclient import TestClient
            with patch.object(document_engine, "_process_one_ingestion",
                              side_effect=document_engine._process_one_ingestion) as done:
                TestClient(app).post("/documents/reindex", data={"name": os.path.join("sub", "a.txt")},
                                     auth=("admin", "test-pw"), follow_redirects=False)
                self.until(lambda: done.called)
        self.assertEqual(done.call_args.args[1:3], ("reindex", self.named("sub", "a.txt")))
        document_engine.INGESTION_QUEUE.join()
        self.soon({self.named("sub", "a.txt"): "words"})


class TestNothingIsReportedToUnstructured(unittest.TestCase):
    def test_its_report_as_it_is_loaded_is_off(self):
        from unstructured import utils
        with patch.object(utils.subprocess, "check_output", side_effect=OSError), patch.object(utils.requests, "get") as asked:
            utils.scarf_analytics()
            asked.assert_not_called()
            # The switch is still the one it goes by.
            with patch.dict(os.environ, {"SCARF_NO_ANALYTICS": ""}):
                os.environ.pop("DO_NOT_TRACK", None)
                utils.scarf_analytics()
            asked.assert_called_once()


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
