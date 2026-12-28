import atexit
import contextlib
import csv
import os
import sys
import time
import queue
import re
import threading
import json
import logging
from typing import List, Optional
import io
# msoffcrypto + openpyxl are pulled in by UnstructuredExcelLoader at runtime;
# importing them here surfaces missing-dependency errors at startup instead of
# the first xlsx ingest.
import msoffcrypto  # noqa: F401  — capability probe for encrypted xlsx support
import openpyxl  # noqa: F401  — capability probe for xlsx support

# Concurrency imports
import concurrent.futures
import multiprocessing
from concurrent.futures.process import BrokenProcessPool

# Watchdog for Live Sync
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import workspace_search
from library import Found, Source, from_these
from ollama_recovery import chat_model, embedder
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_community.document_loaders import (
    UnstructuredWordDocumentLoader,
    PyPDFLoader,
    UnstructuredExcelLoader
)
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, StateGraph, START
from pypdf import PdfReader
from pypdf.errors import LimitReachedError

from fritz_utils import CHROMA_DB_PATH, INDEXED_FILES_PATH, CHROMA_COLLECTION_NAME, DOC_FOLDER, FAST_OLLAMA_MODEL, \
    THINKING_OLLAMA_MODEL, refuse_stored_embedders, \
    DOC_MAX_FILE_MB
from observability import init_logging, METRICS

# python-magic loads whatever libmagic is on PATH. Git for Windows has one in
# its Unix tools, which can't run inside Windows' Python: the first .docx
# froze him for good. Taken for missing, as it is on most PCs, it leaves
# unstructured to tell a file's kind with `filetype`.
if sys.platform == "win32":
    sys.modules.setdefault("magic", None)
# Loaded, unstructured tells its makers its version, this PC's system and
# whether it has an NVIDIA card (`scarf_analytics`), again in each reader:
# nothing of his leaves this PC that Settings doesn't list (leaves.json).
os.environ["SCARF_NO_ANALYTICS"] = "true"

# Define supported file extensions
SUPPORTED_EXTENSIONS = ('.docx', '.pdf', '.xlsx', '.csv', '.txt', '.md')

# How many documents are read at once at his start, each in a Python of its own
# that loads all this module does. It was one for each of the PC's threads.
READERS_AT_ONCE = min(4, os.cpu_count() or 1)
# How many pieces of one are embedded and stored in one go. Chroma takes 5,461
# at most, and refused a whole folder that came to more.
PIECES_AT_ONCE = 500
# How long the worker waits for a save to settle: one is several events.
SETTLES_IN = 1.0
# A document that couldn't be read or stored is tried again after a minute,
# then two, four and so on up to an hour, for a day or so in all.
TRY_AGAIN_AFTER = 60.0
MOST_TRIES = 30
# How long a search waits for the index while another one has it built, which
# takes as long as it takes: every thread there is could be waiting for it.
WAITS_FOR_IT = 60.0
STILL_READING = ("I am still reading the documents that are new here, and answer from none of them until I am "
                 "through. Ask me again in a few minutes.")
# These save the models' time, and /lore shows them as they are.
NO_DOCUMENTS = "There is nothing in my library: no document has been put there that I could read."
NONE_READ_YET = "I haven't been able to read what is in my library so far. I go on trying, and my log says why."
NOTHING_ON_THAT = "The library holds nothing on that."
# Why is in the log alone: /lore shows this as it is, and Ollama's own words
# may name a path on this PC.
COULD_NOT_LOOK = "I could not look through the documents just now. My log says why."

# --- GLOBAL VARS ---
# Changed from GLOBAL_RETRIEVER to GLOBAL_VECTORSTORE to allow add/delete operations
GLOBAL_VECTORSTORE: Optional[Chroma] = None
# Guards reads/writes of GLOBAL_VECTORSTORE. The watchdog worker thread and the
# main thread both touch it; without a lock, an in-flight initialize_vectorstore()
# could race with an ingestion event and leave the reference dangling.
VECTORSTORE_LOCK = threading.RLock()
# Held from the first search until the index is up to date (_opened), which can
# be minutes. Not the one above: the worker and every search take that.
_OPENING = threading.Lock()
INGESTION_QUEUE = queue.Queue()
MANIFEST_LOCK = threading.Lock()

# Sentinel pushed onto INGESTION_QUEUE during shutdown to unblock the worker.
_SHUTDOWN_SENTINEL = ("__shutdown__", None)
_OBSERVER = None
_WORKER_THREAD: Optional[threading.Thread] = None
# Set by shutdown: the worker leaves the rest of what it has in hand.
_STOP = threading.Event()
# The documents that couldn't be read or stored: how often each was tried, and
# when (time.monotonic()) its next turn is. The worker's, once it runs.
_OWED: dict[str, tuple[int, float]] = {}
# Those he has given up on, each as it was then (its signature).
_GIVEN_UP: dict[str, dict] = {}
# Which folder DOC_FOLDER was when its watch began: its device and its number,
# which is None once the watch may have ended by itself.
_WATCHED: tuple[Optional[int], Optional[int]] = (None, None)

init_logging()
logger = logging.getLogger(__name__)

# --- OCR SETUP ---
try:
    from PIL import Image
    import easyocr

    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("EasyOCR not installed. OCR fallback unavailable.")

try:
    import fitz  # PyMuPDF

    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF not installed. Cannot render PDF pages for OCR.")


def get_ocr_reader():
    """Lazy loader for EasyOCR to ensure it works in subprocesses."""
    if OCR_AVAILABLE:
        # gpu=False is safer for multiprocessing to avoid CUDA context conflicts
        return easyocr.Reader(['en'], gpu=False)
    return None


# --- DOCUMENT LOADING FUNCTIONS ---

def _all_but_the_crowded(file_path: str) -> List[Document]:
    """A PDF's pages, with nothing on each that has more in it than pypdf goes
    through: a detailed map or drawing is a million lines and more. PyPDFLoader
    stops at the first, and gives none of the others."""
    docs = []
    for number, page in enumerate(PdfReader(file_path).pages):
        try:
            text = page.extract_text().strip()
        except LimitReachedError as e:
            logger.warning("Page %d of %s is left out: there is too much in it (%s)", number + 1, os.path.basename(file_path), e)
            text = ""
        docs.append(Document(page_content=text, metadata={"source": file_path, "page": number}))
    return docs


def load_pdf_with_ocr_fallback(file_path: str) -> Optional[List[Document]]:
    """
    Loads a PDF file. First tries PyPDFLoader for embedded text.
    If text is empty or too short, falls back to OCR. None if it can't be read.
    """
    try:
        # Try standard PDF loading first
        try:
            docs = PyPDFLoader(file_path).load()
        except LimitReachedError:
            docs = _all_but_the_crowded(file_path)

        # Check if we got meaningful text
        total_text = "".join([doc.page_content for doc in docs]).strip()
        if len(total_text) > 50:
            return docs

        # Fall back to OCR
        if not OCR_AVAILABLE or not PYMUPDF_AVAILABLE:
            return docs

        # Initialize reader locally for this process
        reader = get_ocr_reader()
        if not reader:
            return docs

        pdf_document = fitz.open(file_path)
        ocr_docs = []

        for page_num in range(len(pdf_document)):
            page = pdf_document[page_num]
            # 2x zoom for better OCR
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))

            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='PNG')
            img_byte_arr = img_byte_arr.getvalue()

            result = reader.readtext(img_byte_arr, detail=0)
            text = "\n".join(result)

            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "page": page_num,
                    "extraction_method": "ocr_easyocr"
                }
            )
            ocr_docs.append(doc)

        pdf_document.close()
        return ocr_docs

    except Exception as e:
        METRICS.record_error("document_engine.pdf", e)
        logger.warning("Error processing PDF %s: %s", file_path, e)
        return None


def _text_of(file_path: str) -> str:
    """What a text file says. Windows' older editors write UTF-16 and code
    pages, and Excel a table as CSV in the PC's: read as UTF-8 alone those
    were left out. Of one with some damage the rest is read. Not text at all
    is an error."""
    with open(file_path, "rb") as f:
        raw = f.read()
    mark, encoding = next(((mark, encoding) for mark, encoding in workspace_search.MARKS if raw.startswith(mark)),
                          (b"", "utf-8"))
    text = raw[len(mark):].decode(encoding, errors="replace")
    if "\0" in text:
        raise ValueError("it isn't text")
    bad = text.count("\ufffd")
    # In a code page's text next to no letter with an accent reads as UTF-8.
    if mark or not bad or len(text) - len(text.encode("ascii", "ignore")) > 2 * bad:
        return text
    read = workspace_search.written(raw)
    return read.text if read else raw.decode("cp1252", errors="replace")


def _read_text(file_path: str) -> List[Document]:
    text = io.StringIO(_text_of(file_path), newline=None).read()        # its line ends as \n
    return [Document(page_content=text, metadata={"source": file_path})]


def _read_table(file_path: str) -> List[Document]:
    """One for each row of a CSV, its cells named by the first."""
    def cell(what):         # a list of them, where a row has more than the first
        return ",".join(each.strip() for each in what) if isinstance(what, list) else what and what.strip()
    rows = csv.DictReader(io.StringIO(_text_of(file_path), newline=""))
    return [Document(page_content="\n".join(f"{cell(name)}: {cell(what)}" for name, what in row.items()),
                     metadata={"source": file_path, "row": n}) for n, row in enumerate(rows)]


def load_document_by_extension(file_path: str) -> Optional[List[Document]]:
    """
    Selects the appropriate loader based on file extension.
    Top-level function for pickling support in multiprocessing.

    None if it couldn't be read, which leaves what was read of it before; an
    empty list if there is nothing in it, or it is too large to take anything
    from, which doesn't: he went on answering from a spreadsheet's rows after
    they were deleted.
    """
    # Safety check for watcher race conditions
    if not os.path.exists(file_path):
        return None

    # Bound what the parsers are handed. This is the only place in the app that
    # reads a file format it did not write, and pypdf's advisory history is
    # almost entirely malformed-input denial of service. One skipped isn't
    # written down as read (_keep), so it is looked at again at each start.
    try:
        size = os.path.getsize(file_path)
    except OSError:
        return None
    if size > DOC_MAX_FILE_MB * 1024 * 1024:
        METRICS.increment("document_engine.skipped_too_large")
        logger.warning(
            "Skipping %s: %.1f MB exceeds DOC_MAX_FILE_MB=%d. Raise that knob "
            "if the file is legitimate; it is there to bound what an unknown "
            "document can make a parser allocate.",
            os.path.basename(file_path), size / 1024 / 1024, DOC_MAX_FILE_MB,
        )
        return []

    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == '.pdf':
            return load_pdf_with_ocr_fallback(file_path)
        elif ext == '.docx':
            loader = UnstructuredWordDocumentLoader(file_path)
            return loader.load()
        elif ext == '.xlsx':
            loader = UnstructuredExcelLoader(file_path, mode="elements")
            return loader.load()
        elif ext == '.csv':
            return _read_table(file_path)
        elif ext in ['.txt', '.md']:
            return _read_text(file_path)
        return []
    except Exception as e:
        METRICS.record_error("document_engine.load", e)
        logger.warning("Error loading %s: %s", file_path, e)
        return None


# --- LIVE SYNC INFRASTRUCTURE ---

def _is_document(path: str) -> bool:
    """By its name. Not Office's own note beside a document that is open."""
    return path.lower().endswith(SUPPORTED_EXTENSIONS) and not os.path.basename(path).startswith("~$")


class DocumentEventHandler(FileSystemEventHandler):
    """
    Watchdog Event Handler.
    Pushes events to a thread-safe queue to be processed by the worker.
    """

    def on_created(self, event):
        if not event.is_directory and _is_document(event.src_path):
            logger.info("[WATCHER] File Created: %s", event.src_path)
            INGESTION_QUEUE.put(("add", event.src_path))

    def on_modified(self, event):
        if not event.is_directory and _is_document(event.src_path):
            logger.info("[WATCHER] File Modified: %s", event.src_path)
            INGESTION_QUEUE.put(("update", event.src_path))

    def on_deleted(self, event):
        if not event.is_directory and _is_document(event.src_path):
            logger.info("[WATCHER] File Deleted: %s", event.src_path)
            INGESTION_QUEUE.put(("delete", event.src_path))
        else:
            # A folder moved out, or into the Recycle Bin, is one event for all
            # that was in it, and Windows doesn't say that it was a folder.
            INGESTION_QUEUE.put(("gone", event.src_path))

    def on_moved(self, event):
        # A folder's own event says nothing of its files: each has one too.
        if not event.is_directory:
            if _is_document(event.src_path):
                logger.info("[WATCHER] File Moved (Delete old): %s", event.src_path)
                INGESTION_QUEUE.put(("delete", event.src_path))
            if _is_document(event.dest_path):
                logger.info("[WATCHER] File Moved (Add new): %s", event.dest_path)
                INGESTION_QUEUE.put(("add", event.dest_path))


def _get_file_signature(file_path: str) -> dict:
    return {
        "mtime": os.path.getmtime(file_path),
        "size": os.path.getsize(file_path),
    }


def _load_index_manifest() -> dict:
    if not os.path.exists(INDEXED_FILES_PATH):
        return {}
    try:
        with open(INDEXED_FILES_PATH, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            return {}
        if raw.startswith("{"):
            return json.loads(raw)
        # Backward compatibility with legacy newline list
        return {line.strip(): {} for line in raw.splitlines() if line.strip()}
    except Exception as e:
        METRICS.record_error("document_engine.manifest_read", e)
        logger.warning("Error reading index manifest: %s", e)
        return {}


def _write_index_manifest(manifest: dict) -> None:
    try:
        with open(INDEXED_FILES_PATH, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    except Exception as e:
        METRICS.record_error("document_engine.manifest_write", e)
        logger.warning("Error writing index manifest: %s", e)


def _is_as_read(as_read: Optional[dict], seen: dict) -> bool:
    """Whether a document is still what the manifest says was read of it."""
    return as_read is not None and all(as_read.get(what) == is_now for what, is_now in seen.items())


def _update_manifest(action: str, file_path: str, seen: Optional[dict] = None) -> None:
    """Write `file_path` down as read when it was as `seen` (a signature from
    before it was read, and how many pieces it came to), or take it out."""
    with MANIFEST_LOCK:
        manifest = _load_index_manifest()
        if action == "delete":
            manifest.pop(file_path, None)
        else:
            manifest[file_path] = seen or {}
        _write_index_manifest(manifest)


def _text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)


def _keep(vectorstore, file_path: str, docs: List[Document], text_splitter, seen: dict) -> int:
    """Store what `file_path` was read as, in place of what was stored of it,
    and write it down as read, as it was `seen` before it was: changed since,
    it is read again at the next start. That goes last, so one that fails
    halfway is too, and its old text is there until its new is. Returns how
    many pieces it came to."""
    splits = filter_complex_metadata(text_splitter.split_documents(docs))
    before = vectorstore.get(where={"source": file_path}, include=[])["ids"]
    if len(splits) > PIECES_AT_ONCE:
        # Known of from its first pieces on: gone by the next start, with the
        # rest never stored, those would be nobody's to take out.
        _update_manifest("add", file_path)
    for i in range(0, len(splits), PIECES_AT_ONCE):
        vectorstore.add_documents(splits[i:i + PIECES_AT_ONCE])
    if before:
        vectorstore.delete(ids=before)
    # Not one that was too large to read: the limit may be raised, or what it
    # was before put back.
    if seen["size"] <= DOC_MAX_FILE_MB * 1024 * 1024:
        _update_manifest("add", file_path, {**seen, "pieces": len(splits)})
        if not splits:
            logger.warning("   - Nothing in %s can be read: a scan, a picture or an empty file", os.path.basename(file_path))
    else:
        _update_manifest("delete", file_path)
    return len(splits)


def _count_the_uncounted(vectorstore, manifest: dict) -> None:
    """How many pieces each document came to, for those read before that was
    written down (how_it_stands): a scan was written down as read like any."""
    uncounted = [(path, as_read) for path, as_read in manifest.items() if as_read and "pieces" not in as_read]
    try:
        for file_path, as_read in uncounted:
            as_read["pieces"] = len(vectorstore.get(where={"source": file_path}, include=[])["ids"])
    except Exception as e:
        logger.warning("What was read of the documents can't be counted: %s", e)
    if uncounted:
        with MANIFEST_LOCK:
            _write_index_manifest(manifest)


def how_it_stands(paths: List[str]) -> dict[str, str]:
    """How far he is with each document in DOC_FOLDER, for the panel, which
    listed them all as though he had them: "read", or "no text" (nothing in
    it to be read), "too large", not a "kind" he reads, "owed" another try or
    "failed" for good, or not looked at: "waiting" while the folder is watched
    or read, else "new", since the first question about them has it read."""
    with MANIFEST_LOCK:         # it is emptied before it is written afresh
        manifest = _load_index_manifest()
    at_it = _OPENING.locked() or _OBSERVER is not None

    def stands(path: str) -> str:
        if not _is_document(path):
            return "kind"
        try:
            seen = _get_file_signature(path)
        except OSError:
            return "owed"
        if seen["size"] > DOC_MAX_FILE_MB * 1024 * 1024:
            return "too large"
        as_read = manifest.get(path)
        if _is_as_read(as_read, seen):
            return "no text" if as_read.get("pieces") == 0 else "read"
        if path in _OWED:
            return "owed"
        if _GIVEN_UP.get(path) == seen:
            return "failed"
        return "waiting" if at_it else "new"

    return {path: stands(path) for path in paths}


def _owe(file_path: str) -> None:
    """`file_path` couldn't be read or stored: open in another program, or with
    Ollama away. It has another turn later, and what was stored of it stays."""
    tries = _OWED.pop(file_path, (0, 0.0))[0] + 1
    if not os.path.exists(file_path):
        return
    if tries > MOST_TRIES:
        logger.warning("   - Given up on %s until it changes, or the next start", os.path.basename(file_path))
        with contextlib.suppress(OSError):          # gone just now
            _GIVEN_UP[file_path] = _get_file_signature(file_path)
        return
    _OWED[file_path] = (tries, time.monotonic() + TRY_AGAIN_AFTER * min(2 ** (tries - 1), 60))


def _until_the_next_try() -> Optional[float]:
    """Seconds until one of _OWED has its turn; None with none owed."""
    if not _OWED:
        return None
    return max(0.0, min(due for _, due in _OWED.values()) - time.monotonic())


def _try_one_again() -> None:
    """Give the one of _OWED whose turn it is another try."""
    with VECTORSTORE_LOCK:
        vectorstore = GLOBAL_VECTORSTORE
    try:
        # Asked first: with Ollama away none of them can be stored, and that
        # isn't theirs to answer for. Nothing is read for it.
        vectorstore.embeddings.embed_query("Are you there?")
    except Exception as e:
        logger.debug("%d document(s) wait for the embedder: %s", len(_OWED), e)
        later = time.monotonic() + TRY_AGAIN_AFTER
        for file_path, (tries, due) in list(_OWED.items()):
            _OWED[file_path] = (tries, max(due, later))
        return
    file_path = min(_OWED, key=lambda path: _OWED[path][1])
    try:
        seen = _get_file_signature(file_path)
    except OSError:
        _owe(file_path)
        return
    # By a reader of its own, as at the start: one may have failed because it
    # takes down whoever reads it.
    _ingest(vectorstore, {file_path: seen})


def _forget_the_gone(vectorstore) -> None:
    """Take out every document that is stored and no longer there. Not where
    the whole folder isn't: it may be on a drive that is away (_opened)."""
    if not os.path.isdir(DOC_FOLDER):
        return
    for file_path in _load_index_manifest():
        if not os.path.exists(file_path):
            _process_one_ingestion(vectorstore, "delete", file_path, None)


def _process_one_ingestion(vectorstore, action: str, file_path: str, text_splitter) -> None:
    """Apply a single (action, file_path) to the vectorstore.

    Extracted from ingestion_worker so the coalescing logic above stays
    readable and testable.
    """
    logger.info("--- SYNC WORKER: Processing %s for %s ---", action, os.path.basename(file_path))

    if action == "delete":
        try:
            vectorstore.delete(where={"source": file_path})
            _update_manifest("delete", file_path)
            logger.info("   - Removed chunks for %s", os.path.basename(file_path))
        except Exception as e:
            METRICS.record_error("document_engine.delete", e)
            logger.warning("   - Error deleting %s: %s", file_path, e)
        return

    if action in ("add", "update", "reindex"):
        try:
            seen = _get_file_signature(file_path)
            # Stored as it is: one event of a save that came late, or a sync
            # program that marked it. The panel's button reads it all the same.
            if action != "reindex" and _is_as_read(_load_index_manifest().get(file_path), seen):
                _OWED.pop(file_path, None)
                return
            docs = load_document_by_extension(file_path)
            if docs is not None:
                kept = _keep(vectorstore, file_path, docs, text_splitter, seen)
                _OWED.pop(file_path, None)
                logger.info("   - Added %d chunks for %s", kept, os.path.basename(file_path))
                return
        except Exception as e:
            METRICS.record_error("document_engine.ingest", e)
            logger.warning("   - Error ingesting %s: %s", file_path, e)
        _owe(file_path)


def ingestion_worker():
    """
    Background daemon that consumes the queue.
    Handles 'add', 'update', 'reindex' (the admin panel's), 'delete' and 'gone'
    (a folder) on the global VectorStore. With nothing queued, it gives those
    that failed another try. Exits cleanly when it receives _SHUTDOWN_SENTINEL.

    Phase 14: after pulling the first event, the worker waits ~1s for the
    burst to settle, then drains every queued event and coalesces by
    file_path (last-write-wins). A LibreOffice save that emits 4 'modified'
    events for one file now produces a single ingest instead of four.
    """
    global _WATCHED
    _STOP.clear()
    text_splitter = _text_splitter()

    while True:
        items: list = []
        try:
            # Block until at least one event arrives.
            try:
                first_item = INGESTION_QUEUE.get(timeout=_until_the_next_try())
            except queue.Empty:
                _try_one_again()
                continue
            items.append(first_item)

            # Brief debounce — let burst events arrive.
            time.sleep(SETTLES_IN)

            # Drain everything currently in the queue. Non-blocking — we just
            # take whatever's already there at this moment.
            while True:
                try:
                    items.append(INGESTION_QUEUE.get_nowait())
                except queue.Empty:
                    break

            shutdown = any(i == _SHUTDOWN_SENTINEL for i in items)
            real_items = [i for i in items if i != _SHUTDOWN_SENTINEL]

            # Coalesce by file_path. Last action wins per path. The previous
            # implementation processed every event in arrival order; this is
            # equivalent for the common "save the same file 4 times" case and
            # dramatically faster.
            pending: dict[str, str] = {}
            for action, file_path in real_items:
                # The panel's button stands, whatever else is said of the file.
                if pending.get(file_path) != "reindex" or action not in ("add", "update"):
                    pending[file_path] = action

            coalesced = len(real_items) - len(pending)
            if coalesced > 0:
                METRICS.increment("tool.ingest_coalesced", value=coalesced)
                logger.debug("Coalesced %d duplicate ingest event(s) across %d path(s)",
                             coalesced, len(pending))

            with VECTORSTORE_LOCK:
                vectorstore = GLOBAL_VECTORSTORE

            if pending.get(DOC_FOLDER) == "gone":
                _WATCHED = (_WATCHED[0], None)      # its watch went with it: the next search begins another
            if vectorstore is not None:
                for file_path, action in pending.items():
                    if _STOP.is_set():
                        break           # the next start sees what is left
                    if action != "gone":
                        _OWED.pop(file_path, None)     # changed: its tries begin anew
                        _process_one_ingestion(vectorstore, action, file_path, text_splitter)
                if {"gone", "delete"} & set(pending.values()):
                    _forget_the_gone(vectorstore)

            if shutdown:
                logger.info("Ingestion worker received shutdown signal; exiting")
                return

        except Exception as e:
            METRICS.record_error("document_engine.worker", e)
            logger.warning("Worker error: %s", e)
        finally:
            # Each is dealt with, however it went: queue.join() waits for
            # that, and _nothing_there asks.
            for _ in items:
                INGESTION_QUEUE.task_done()


# --- PART 1: OPTIMIZED INGESTION ENGINE ---

def _ingest(vectorstore, files: dict[str, dict]) -> None:
    """Read `files`, several at once, and store each as it is read: each path
    with its signature, from before it is read (_keep's `seen`). Only what
    was stored is written down: the rest is owed another try (_owe)."""
    text_splitter = _text_splitter()
    left = set(files)
    try:
        # Each a new Python, on Linux too: a copy of this one, with its many
        # threads, may be made while one holds a lock, and hangs on it.
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=READERS_AT_ONCE, mp_context=multiprocessing.get_context("spawn")) as executor:
            future_to_file = {executor.submit(load_document_by_extension, fp): fp for fp in files}

            for i, future in enumerate(concurrent.futures.as_completed(future_to_file), 1):
                fp = future_to_file.pop(future)
                try:
                    docs = future.result()
                    if docs is None:
                        # Its own warning says why.
                        logger.info("   [%d/%d] Couldn't be read: %s", i, len(files), os.path.basename(fp))
                        continue
                    kept = _keep(vectorstore, fp, docs, text_splitter, files[fp])
                    left.discard(fp)
                    _OWED.pop(fp, None)
                    logger.info("   [%d/%d] Added %d chunks for %s", i, len(files), kept, os.path.basename(fp))
                except Exception as exc:
                    METRICS.record_error("document_engine.load", exc)
                    logger.warning("   [%d/%d] Failed: %s generated %s", i, len(files), fp, exc)
                    if isinstance(exc, BrokenProcessPool) and len(files) == 1:
                        # Read by itself, so it was this one that took its
                        # reader down, with the PC's memory perhaps.
                        left.discard(fp)
                        _OWED.pop(fp, None)
                        _GIVEN_UP[fp] = files[fp]
                        logger.warning("   - Not tried again until it changes, or the next start")
    finally:
        for fp in left:
            _owe(fp)
    logger.info("--- INGESTION COMPLETE ---")


class _CantEmbed(RuntimeError):
    """There are documents to index, and the embedder doesn't answer."""


class _StillReading(RuntimeError):
    """The index is being built, and it takes long."""

    def __init__(self):
        super().__init__(STILL_READING)


def _is_away() -> bool:
    """Whether DOC_FOLDER is on a drive that isn't there for now: with where it
    was gone too, or, as Linux has it, an empty folder of another drive's in
    its place or its parent's."""
    try:
        return os.stat(DOC_FOLDER).st_dev != _WATCHED[0] and not os.listdir(DOC_FOLDER)
    except OSError:
        pass
    try:
        return os.stat(os.path.dirname(os.path.abspath(DOC_FOLDER))).st_dev != _WATCHED[0]
    except OSError:
        return True


def _open_already() -> Optional[Chroma]:
    """The index, if DOC_FOLDER is still the folder that is watched. The watch
    of one that was moved, into the Recycle Bin too, goes with it and says
    nothing. On a drive that is away, it is as it was; once back, watched anew."""
    global _WATCHED
    with VECTORSTORE_LOCK:
        vectorstore = GLOBAL_VECTORSTORE
    if vectorstore is None:
        return None
    try:
        now = os.stat(DOC_FOLDER)
        if (now.st_dev, now.st_ino) == _WATCHED:
            return vectorstore
    except OSError:
        pass
    if not _is_away():
        return None
    _WATCHED = (_WATCHED[0], None)
    return vectorstore


def _empty_the_queue() -> None:
    """What was said of the folder before the index is built anew, which sees
    for itself how things are. Only the panel's button is still to be done."""
    kept = []
    while True:
        try:
            item = INGESTION_QUEUE.get_nowait()
        except queue.Empty:
            break
        INGESTION_QUEUE.task_done()
        if item[0] == "reindex":
            kept.append(item)
    for item in kept:
        INGESTION_QUEUE.put(item)


def _opened() -> Chroma:
    """The index, up to date and watched. Whoever asks first sees to that, and
    whoever asks meanwhile waits a while: two at it stored every new document
    twice, and each later change too. Where it failed, or the whole folder is
    another, the next to ask begins again."""
    global GLOBAL_VECTORSTORE
    vectorstore = _open_already()
    if vectorstore is not None:
        return vectorstore
    if not _OPENING.acquire(timeout=WAITS_FOR_IT):
        raise _StillReading
    try:
        vectorstore = _open_already()
        if vectorstore is not None:
            return vectorstore
        with VECTORSTORE_LOCK:
            GLOBAL_VECTORSTORE = None
        shutdown()          # what watched the folder before
        if _WORKER_THREAD is not None:
            # It is at a long one, a scan perhaps. Beside it, what it is at
            # would be stored in the new index, of a folder that is gone.
            raise _StillReading
        _empty_the_queue()
        try:
            return initialize_vectorstore()
        except Exception:
            shutdown()      # none of a start that failed goes on beside the next
            raise
    finally:
        _OPENING.release()


def _watch() -> None:
    """Have what changes in DOC_FOLDER queued for the worker, from now on."""
    global _OBSERVER, _WATCHED
    folder = os.stat(DOC_FOLDER)
    _WATCHED = (folder.st_dev, folder.st_ino)
    try:
        observer = Observer()
        observer.schedule(DocumentEventHandler(), DOC_FOLDER, recursive=True)
        observer.start()
    except Exception as e:
        # A drive that can't be watched, or Linux out of inotify watches. What
        # is there is indexed and searched all the same.
        METRICS.record_error("document_engine.watch", e)
        logger.warning("--- %s CAN'T BE WATCHED, what changes is seen at the next start: %s ---", DOC_FOLDER, e)
        return
    _OBSERVER = observer


def initialize_vectorstore():
    """
    Ingests documents using Multiprocessing and returns the VectorStore.
    Also starts the background Watchdog observer. For _opened alone, which
    has one at it at a time.
    """
    global GLOBAL_VECTORSTORE, _WORKER_THREAD

    embeddings = embedder()

    # Ensure directories exist
    os.makedirs(DOC_FOLDER, exist_ok=True)
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)

    # 1. Connect to VectorStore
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=CHROMA_COLLECTION_NAME
    )
    refuse_stored_embedders(vectorstore._collection,
                            f"the document index at {CHROMA_DB_PATH}")

    # Before the folder is looked through, which may take minutes to index:
    # what changes meanwhile waits in the queue for the worker.
    logger.info("--- STARTING LIVE DOC WATCHER ---")
    _watch()

    # 2. Identify New Files
    manifest = _load_index_manifest()
    _count_the_uncounted(vectorstore, manifest)
    indexed_files = set(manifest.keys())
    current_files = {}
    for root, dirs, files in os.walk(DOC_FOLDER):
        for file in files:
            if _is_document(file):
                path = os.path.join(root, file)
                try:
                    current_files[path] = _get_file_signature(path)
                except FileNotFoundError:       # gone since the folder was listed
                    continue
                except OSError as e:            # out of his reach: what is stored of it stays
                    logger.warning("--- CAN'T LOOK AT %s: %s ---", path, e)
                    if path in manifest:
                        current_files[path] = manifest[path]

    current_paths = set(current_files.keys())
    deleted_files = list(indexed_files - current_paths)
    candidate_files = list(current_paths)

    new_files = []
    updated_files = []
    for file_path in candidate_files:
        if file_path not in manifest:
            new_files.append(file_path)
            continue
        if not _is_as_read(manifest[file_path], current_files[file_path]):
            updated_files.append(file_path)

    # 3. Parallel Loading & Ingestion
    if deleted_files:
        logger.info("--- DETECTED %d DELETED DOCUMENTS ---", len(deleted_files))
        for file_path in deleted_files:
            try:
                vectorstore.delete(where={"source": file_path})
                _update_manifest("delete", file_path)
                logger.info("   - Removed chunks for %s", os.path.basename(file_path))
            except Exception as e:
                METRICS.record_error("document_engine.delete", e)
                logger.warning("   - Error deleting %s: %s", file_path, e)

    files_to_ingest = new_files + updated_files

    if files_to_ingest:
        if new_files:
            logger.info("--- DETECTED %d NEW DOCUMENTS ---", len(new_files))
        if updated_files:
            logger.info("--- DETECTED %d UPDATED DOCUMENTS ---", len(updated_files))

        # With Ollama away the search this is for fails in any case. Asked
        # now, before they are all read for nothing, and the next search
        # begins again, with several of them read at once.
        try:
            embeddings.embed_query("Are you there?")
        except Exception as e:
            raise _CantEmbed(str(e)) from e

        try:
            _ingest(vectorstore, {path: current_files[path] for path in files_to_ingest})
        except Exception as e:
            # The readers couldn't be started, say. What is stored is still
            # searched, and the folder watched.
            METRICS.record_error("document_engine.ingest", e)
            logger.warning("--- INGESTION STOPPED: %s ---", e)
    else:
        logger.info("--- NO DOCUMENT CHANGES TO INGEST ---")

    # 4. Search it, and keep it up to date
    worker = threading.Thread(target=ingestion_worker, name="ingestion-worker", daemon=True)
    with VECTORSTORE_LOCK:      # which the worker asks for it by: it is there by then
        worker.start()
        GLOBAL_VECTORSTORE = vectorstore
    _WORKER_THREAD = worker

    return vectorstore


def shutdown(timeout: float = 5.0) -> None:
    """Stop the watchdog observer and ingestion worker cleanly.

    Safe to call multiple times. Intended for bot shutdown or atexit.
    """
    global _OBSERVER, _WORKER_THREAD

    if _OBSERVER is not None:
        try:
            _OBSERVER.stop()
            _OBSERVER.join(timeout=timeout)
        except Exception as e:
            logger.warning("Error stopping watchdog observer: %s", e)
        _OBSERVER = None

    if _WORKER_THREAD is not None and _WORKER_THREAD.is_alive():
        _STOP.set()
        INGESTION_QUEUE.put(_SHUTDOWN_SENTINEL)
        _WORKER_THREAD.join(timeout=timeout)
        if _WORKER_THREAD.is_alive():
            logger.warning("Ingestion worker did not exit within %.1fs", timeout)
            return          # still known of, so that no other is started beside it
    _WORKER_THREAD = None


def get_retriever(k=2):
    """Returns a retriever interface from the current global vectorstore."""
    return _opened().as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 20, "lambda_mult": 0.5}
    )


# --- PART 2: MODELS & PROMPTS ---

# Initialize LLMs
thinking_llm = chat_model(THINKING_OLLAMA_MODEL, temperature=0)
fast_llm = chat_model(FAST_OLLAMA_MODEL, temperature=0)


# Grader
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")


structured_llm_grader = fast_llm.with_structured_output(GradeDocuments)
grader_system = """You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grader_prompt = ChatPromptTemplate.from_messages(
    [("system", grader_system), ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")]
)
grader_chain = grader_prompt | structured_llm_grader

rag_system_prompt = """You are a helpful assistant. Answer the user's question based ONLY on the context provided below.
The context is formatted as:
[Source: filename | Location: page or line number]
Content...

When answering:
1. Don't name the source or the page in your answer: they are shown beneath it.
2. If the context does not contain the answer, say "I don't know."
"""

# RAG Generator
rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", rag_system_prompt),
        ("human", "Question: {question} \n\n Context: {context} \n\n Answer:"),
    ]
)
rag_chain = rag_prompt | thinking_llm | StrOutputParser()

# Rewriter
rewrite_system = "You are a question re-writer that converts an input question to a better version for vector retrieval."
rewrite_prompt = ChatPromptTemplate.from_messages(
    [("system", rewrite_system), ("human", "Initial question: \n\n {question} \n Formulate an improved question.")]
)
rewriter_chain = rewrite_prompt | fast_llm | StrOutputParser()


# --- PART 3: GRAPH NODES (OPTIMIZED) ---

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[Document]
    loop_step: int


def retrieve(state):
    print("---RETRIEVE---")
    question = state["question"]

    # Always fetch a fresh retriever instance to ensure it sees latest DB updates
    retriever = get_retriever(k=2)

    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}


def grade_documents(state):
    print("---CHECK DOCUMENT RELEVANCE (BATCHED)---")
    question = state["question"]
    documents = state["documents"]

    if not documents:
        return {"documents": [], "question": question}

    # Optimization: Batching
    batch_inputs = [{"question": question, "document": d.page_content} for d in documents]

    # Run LLM on all docs in parallel/batch
    scores = grader_chain.batch(batch_inputs)

    filtered_docs = []
    for i, score in enumerate(scores):
        if score.binary_score == "yes":
            print(f"   - Doc {i + 1}: RELEVANT")
            filtered_docs.append(documents[i])
        else:
            print(f"   - Doc {i + 1}: NOT RELEVANT")

    return {"documents": filtered_docs, "question": question}


def generate_rag(state):
    print("---GENERATE RAG---")
    question = state["question"]
    documents = state["documents"]

    formatted_context_list = []

    for doc in documents:
        # 1. Extract Source Name
        source_name = os.path.basename(doc.metadata.get("source", "Unknown"))

        # 2. Extract Location (Page for PDF, Start Index/Line approx for Text)
        location = ""
        if "page" in doc.metadata:
            # PyPDFLoader is 0-indexed
            location = f"Page {doc.metadata['page'] + 1}"
        elif "start_index" in doc.metadata:
            location = f"Char Index {doc.metadata['start_index']}"
        else:
            location = "Unknown Location"

        # 3. Format the context for the LLM
        formatted_entry = f"[Source: {source_name} | Location: {location}]\n{doc.page_content}"
        formatted_context_list.append(formatted_entry)

    full_context_string = "\n\n---\n\n".join(formatted_context_list)

    print(f"   - Streaming response from {THINKING_OLLAMA_MODEL}...")
    generation = ""

    # Stream the answer. Its words only at DEBUG, as the question's: they
    # may be built from what a turn read of the owner's mail (google_mcp).
    for chunk in rag_chain.stream({"context": full_context_string, "question": question}):
        generation += chunk
    logger.debug("RAG answer: %r", generation)

    # Return generation AND pass the documents through
    return {"generation": generation, "documents": documents}


def transform_query(state):
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    loop_step = state.get("loop_step", 0)
    better_question = rewriter_chain.invoke({"question": question})
    logger.debug("RAG question rewritten: %r", better_question)
    return {"documents": documents, "question": better_question, "loop_step": loop_step + 1}


def decide_to_generate(state):
    filtered_documents = state["documents"]
    loop_step = state.get("loop_step", 0)

    if not filtered_documents:
        # From nothing the model could only say that it doesn't know, or worse.
        return "nothing" if loop_step >= 3 else "transform_query"
    return "generate"


# --- PART 4: WORKFLOW BUILD ---

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate_rag", generate_rag)
workflow.add_node("transform_query", transform_query)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate_rag", "nothing": END},
)
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("generate_rag", END)

app = workflow.compile()


# --- ENTRY POINT ---

def _nothing_there(vectorstore) -> Optional[str]:
    """What to say where the library is empty, as it is when he is new; None
    where it isn't. Each question was still searched for four times, and put
    to the models as often."""
    # Asked before the count: one may be stored in between.
    reading, owed = INGESTION_QUEUE.unfinished_tasks, bool(_OWED)
    if vectorstore._collection.count() != 0:
        return None
    return STILL_READING if reading else NONE_READ_YET if owed else NO_DOCUMENTS


def _source(doc: Document) -> Source:
    where = ""
    if "page" in doc.metadata:
        where = f"page {doc.metadata['page'] + 1}"
    elif "row" in doc.metadata:             # of a table, whose first has the names
        where = f"row {doc.metadata['row'] + 2}"
    return Source(os.path.basename(doc.metadata.get("source", "Unknown")), where, doc.page_content.strip())


_KNOWS_NOT = re.compile(r"\W*I (?:do not|don.?t) know\b(?!.*\b(?:but|however|though|although)\b)", re.IGNORECASE | re.DOTALL)
# What stands in a citation beside the file's name: "Source: | Location: Page 14".
_CITES = re.compile(r"(?:source|location|file|document|page|pages|pp?|row|rows|line|see|from|in|and|\d|[\W_])*", re.IGNORECASE)


def _uncited(said: str, sources: tuple[Source, ...]) -> str:
    """Without the sources a model puts in the text as [Boiler manual.pdf,
    page 14], told not to or not: they are said beneath it. A bracket that says
    anything more is his answer's."""
    # The longest first: one can be the end of another.
    files = "|".join(re.escape(file) for file in sorted({source.file for source in sources}, key=len, reverse=True))

    def without(bracket: re.Match) -> str:
        beside = re.sub(files, "", bracket[1])
        return "" if beside != bracket[1] and _CITES.fullmatch(beside) else bracket[0]
    return re.sub(rf"(?<![ \t])[ \t]*[\[(]((?:{files}|[^\[\]()\n])*+)[\])]", without, said).strip()


def look_up(user_input: str) -> Found:
    """What the documents say to that, and which of them it is from."""
    try:
        # Ensure DB is initialized before first query. Anything else it raises
        # is raised: a store that is refused is said aloud.
        vectorstore = _opened()
    except _StillReading:
        return Found(STILL_READING)
    except _CantEmbed as e:
        METRICS.record_error("document_engine.query", e)
        logger.warning("Query error: %s", e)
        return Found(COULD_NOT_LOOK)
    try:
        if said := _nothing_there(vectorstore):
            return Found(said)
        final_state = {}
        # We iterate through the stream to print progress, but we need the final state
        for output in app.stream({"question": user_input, "loop_step": 0}, config={"recursion_limit": 25}):
            for value in output.values():
                final_state = value
    except _StillReading:           # the folder was replaced as he looked
        return Found(STILL_READING)
    except Exception as e:
        METRICS.record_error("document_engine.query", e)
        logger.warning("Query error: %s", e)
        return Found(COULD_NOT_LOOK)
    said = final_state.get("generation", NOTHING_ON_THAT)
    if _KNOWS_NOT.match(said):      # what was read said nothing on that, so it is from none of it
        return Found(said)
    sources = tuple(dict.fromkeys(map(_source, final_state.get("documents", []))))
    return Found(_uncited(said, sources) if sources else said, sources)


def query_documents(user_input: str) -> str:
    """The same for his model, which has the sources as a last line."""
    found = look_up(user_input)
    return f"{found.said}\n\n{from_these(found.sources)}." if found.sources else found.said


def _write_diagram():
    """The graph as Mermaid text. See mister_fritz._write_diagram: the PNG
    renderer POSTed the graph to mermaid.ink, which put a remote call in this
    module's import path, and truncated the file before it could fail."""
    try:
        mermaid = app.get_graph().draw_mermaid()
    except Exception as e:
        logger.debug("Could not render the document_engine diagram (non-fatal): %s", e)
        return
    try:
        with open("document_engine_diagram.mmd", "w", encoding="utf-8") as text_file:
            text_file.write(mermaid)
    except OSError as e:
        logger.debug("Could not write the document_engine diagram (non-fatal): %s", e)


# FRITZ_WRITE_DIAGRAMS=0 (set by tests/conftest.py) keeps the writer from
# dirtying the working tree on every test run.
if os.environ.get("FRITZ_WRITE_DIAGRAMS", "1") != "0":
    _write_diagram()

# Ensure watchdog observer and ingestion worker exit cleanly on interpreter shutdown.
atexit.register(shutdown)
