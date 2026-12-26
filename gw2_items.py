"""Every Guild Wars 2 item's name, kept in fritz.db (plans/15-guild-wars-2.md,
§ HTTP client, rate limit, caches; G6).

The tools that name items (G6: prices, and where an item is) need an id from
a name, which ArenaNet's API cannot search. So the brain keeps the list:
`gw2_items(id, name, folded, tradeable, fetched_at)`, about 75,000 rows and a
few MB, all of it public.

- **The brain owns the job.** start() runs it on a thread of its own at the
  brain's start (main_discord, main_telegram, main_local), when GW2_ENABLED
  is on and somebody has a usable key. kick() runs it from the tools that
  name items (gw2_prices, gw2_find_item) when it is due. Never from
  registering a key, which may happen in the host command, a process that
  lives for seconds.
- **What a run asks.** /v2/build. When that says the index is current, that
  is all. Otherwise: ArenaNet's list of item ids; the items the index lacks,
  and those it fetched NAMES_AFTER_S ago or more (ArenaNet renames an item
  now and then), MAX_IDS at a time; and the trading post's list of ids, for
  `tradeable`. The first time is about 375 requests, a few minutes on the
  client's slower lane, which leaves everyone's own calls a reserve.
- **When it is current.** When /v2/build's id is the one the index was last
  completed for, and that was under REFRESH_AFTER_S ago, which covers a
  build id ArenaNet stopped updating. kick() starts a run while the index is
  incomplete, once a day, and to ask /v2/build at most every BUILD_CHECK_S:
  so a running brain finds a game update within the hour, at one request.
- **What goes wrong.** A run that stops part way keeps what it wrote: the
  next one asks only for the rest. An item listed that no answer had is
  asked for once more. A batch ArenaNet does not give (a 5xx, or one of its
  404s at random, even after the client's one retry, or an answer that is
  not JSON) is halved, down to the one item behind it. At the end of the run,
  each such item is asked for alone once more: one a passing outage caught is
  kept then. When one still fails, items ArenaNet gave are asked for at once,
  up to WITNESSES: if ArenaNet gives one, the one that failed is remembered
  (gw2_items_skipped), kept out of the batches after that, and asked for
  alone at each listing; if not, ArenaNet is down, and the run stops. So
  does a run past FAILED_MAX failed batches. What a run that stops found
  is remembered first, so the next run gets further. An item held already
  keeps its last name meanwhile.
- **Searching** is by name, ignoring case and accents: exactly, then the
  start of a name, then anywhere in one; as asked, and in the singular
  ("mystic coins" finds Mystic Coin first); tradeable items first, then the
  shortest. Where that finds nothing, by its words alone, in any order and
  without apostrophes, hyphens or small words: "scholar rune", "zojjas
  claymore" (loosely).
- **An id it lacks** (new since the last listing) is asked of ArenaNet by
  names(), and not kept: only a listing knows whether it trades.

The listing and the fetching (_relist, _fetch) take the index they work on
(_Index), so the achievement index (gw2_achievements, plan 21's A1) fills its
table the same way.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

import fritz_utils
import gw2_client
import gw2_store

logger = logging.getLogger(__name__)

# How old a complete index may be before a run asks ArenaNet's lists again,
# whatever /v2/build says.
REFRESH_AFTER_S = 24 * 60 * 60
# How old an item's name may be before a listing asks for it again.
NAMES_AFTER_S = 7 * 24 * 60 * 60
# How often kick() asks /v2/build, at most.
BUILD_CHECK_S = 60 * 60
# After a run that failed (ArenaNet or the network down), how long kick()
# waits before another.
RETRY_AFTER_S = 10 * 60
# Batches ArenaNet could not give in one run, before the run stops: one item
# it cannot give costs about nine as its batch is halved down to it.
FAILED_MAX = 24
# Items ArenaNet gave, asked for after one fails alone, to tell an item it
# cannot give from ArenaNet down: any one given will do.
WITNESSES = 3
# The longest name kept: ArenaNet's, and it reaches the model.
NAME_MAX = 100
# The most items search() gives.
FOUND_MAX = 10
# Items a listing may drop at once before it is taken for one cut short:
# this many, or a twentieth of the index if more.
GONE_MAX = 200
# Ids asked of the index in one statement: under SQLite's bound-parameter limit.
_IN_MAX = 500

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS gw2_items (
        id         INTEGER PRIMARY KEY,
        name       TEXT NOT NULL,
        folded     TEXT NOT NULL,
        tradeable  INTEGER NOT NULL DEFAULT 0,
        fetched_at REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS gw2_items_meta (
        id           INTEGER PRIMARY KEY CHECK (id = 1),
        build        INTEGER,
        completed_at TEXT
    )""",
    "INSERT OR IGNORE INTO gw2_items_meta (id, build, completed_at) VALUES (1, NULL, NULL)",
    # Items ArenaNet lists but would not give even alone: asked for alone at
    # each listing, never in a batch that they would fail.
    "CREATE TABLE IF NOT EXISTS gw2_items_skipped (id INTEGER PRIMARY KEY)",
)

_LOCK = threading.Lock()
_RUNNING = False
_FAILED_AT: float | None = None
# The last listing taken for one cut short (_believed), by what it lists: the
# same one again is believed.
_DOUBTED: dict[str, tuple] = {}
_CHECKED_AT: float | None = None


@dataclass(frozen=True)
class _Index:
    """What the listing and the fetching need of an index: its table, the
    table of ids ArenaNet would not give, the endpoint that lists them and
    gives them, how a batch's answer is kept (the ids kept), and how the log
    names it and them."""

    rows: str
    skipped: str
    path: str
    keep: Callable[[sqlite3.Connection, object], set[int]]
    label: str
    noun: str


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    tradeable: bool


@dataclass(frozen=True)
class Refreshed:
    """What one run did. `listed` is False when /v2/build and the index's
    age said it was current, and ArenaNet's lists were not asked for.
    `renewed` were held and fetched again; `skipped` ArenaNet could not give,
    even alone."""

    listed: bool
    added: int = 0
    renewed: int = 0
    removed: int = 0
    skipped: int = 0
    tradeable: int | None = None
    held: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _age_s(when: str | None) -> float:
    """Seconds since `when`; endless for never, or a time that cannot be read."""
    if when is None:
        return float("inf")
    try:
        then = datetime.fromisoformat(when)
    except ValueError:
        return float("inf")
    return (datetime.now(timezone.utc) - then).total_seconds()


def fold(text: str) -> str:
    """`text` as it is searched: one line, in lower case, with no accents."""
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    bare = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(bare.casefold().split())


def _tidy(name) -> str:
    return " ".join(name.split())[:NAME_MAX] if isinstance(name, str) else ""


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _whole_ids(data) -> list[int]:
    """The whole numbers in an id list from ArenaNet; anything else left out."""
    return [i for i in data if _whole(i)] if isinstance(data, list) else []


@contextlib.contextmanager
def _connect():
    conn = sqlite3.connect(fritz_utils.SCHEDULE_DB, isolation_level=None)
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def _existing():
    """A connection when fritz.db holds the index; None otherwise. Makes
    neither the file nor the tables."""
    if not os.path.exists(fritz_utils.SCHEDULE_DB):
        yield None
        return
    with _connect() as conn:
        found = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
                             "AND name IN ('gw2_items', 'gw2_items_meta')").fetchone()[0]
        yield conn if found == 2 else None


@contextlib.contextmanager
def _transaction(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _named(entries) -> dict[int, str]:
    """ArenaNet's item objects, as id -> tidied name; junk and blanks left out."""
    named: dict[int, str] = {}
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, dict) and _whole(entry.get("id")):
            name = _tidy(entry.get("name"))
            if name:
                named[entry["id"]] = name
    return named


def _keep(conn: sqlite3.Connection, entries) -> set[int]:
    """ArenaNet's item objects, kept by id (a new name for one held, too):
    the ids kept."""
    named = _named(entries)
    if named:
        fetched_at = time.time()
        with _transaction(conn):
            conn.executemany("INSERT INTO gw2_items (id, name, folded, fetched_at) VALUES (?, ?, ?, ?) "
                             "ON CONFLICT(id) DO UPDATE SET name = excluded.name, folded = excluded.folded, "
                             "fetched_at = excluded.fetched_at",
                             [(i, name, fold(name), fetched_at) for i, name in named.items()])
    return set(named)


ITEMS = _Index("gw2_items", "gw2_items_skipped", "/v2/items", _keep, "gw2 items", "items")


def _remember(conn: sqlite3.Connection, skipped, *, only: bool, index: _Index = ITEMS) -> None:
    """`skipped` in the index's table of them (gw2_items_skipped): as the
    whole of it when `only`."""
    with _transaction(conn):
        if only:
            conn.execute(f"DELETE FROM {index.skipped}")
        conn.executemany(f"INSERT OR IGNORE INTO {index.skipped} (id) VALUES (?)", [(i,) for i in skipped])


def _witnesses(conn: sqlite3.Connection, doubtful: set[int], index: _Index = ITEMS) -> list[int]:
    """Up to WITNESSES items ArenaNet gave (held, this run's too) and not in
    doubt."""
    found: list[int] = []
    for (item_id,) in conn.execute(f"SELECT id FROM {index.rows} ORDER BY id"):
        if item_id not in doubtful:
            found.append(item_id)
            if len(found) == WITNESSES:
                break
    return found


def _still_up(witnesses: list[int], index: _Index = ITEMS) -> None:
    """Returns once ArenaNet gives one of `witnesses`; raises Unavailable when
    it gives none, or there are none to ask."""
    for item_id in witnesses:
        try:
            gw2_client.get_many(index.path, [item_id], background=True)
        except gw2_client.Busy:
            raise
        except gw2_client.Unavailable:
            continue
        return
    raise gw2_client.Unavailable()


def _fetch(conn: sqlite3.Connection, wanted: list[int], alone: list[int],
           index: _Index = ITEMS) -> tuple[set[int], list[int]]:
    """`wanted`'s items, asked for MAX_IDS at a time and kept batch by batch,
    then `alone`'s, one at a time: the ids kept, and those ArenaNet would not
    give even alone while it gave another, which become gw2_items_skipped. A
    batch it does not give is halved; past FAILED_MAX of those, or when no
    witness is given either, the Unavailable is raised, and the items found
    by then are remembered."""
    kept: set[int] = set()
    suspects: list[int] = []
    failed = 0
    size = gw2_client.MAX_IDS
    stack = [wanted[start:start + size] for start in range(0, len(wanted), size)][::-1]
    try:
        while stack:
            batch = stack.pop()
            try:
                entries = gw2_client.get_many(index.path, batch, background=True)
            except gw2_client.Busy:
                # Rate limited: no batch is to blame, so none is halved and
                # no item skipped. The run stops and is tried again later.
                raise
            except gw2_client.Unavailable:
                failed += 1
                if failed > FAILED_MAX:
                    raise
                if len(batch) == 1:
                    suspects.append(batch[0])
                else:
                    half = len(batch) // 2
                    stack += [batch[half:], batch[:half]]
                continue
            kept |= index.keep(conn, entries)
        # Each alone, once more: a passing outage may have passed. One that
        # fails again is only skipped while ArenaNet still gives an item it
        # gave before; else ArenaNet is down, and the Unavailable stands.
        skipped: list[int] = []
        doubtful = set(suspects) | set(alone)
        for item_id in sorted(doubtful):
            try:
                entries = gw2_client.get_many(index.path, [item_id], background=True)
            except gw2_client.Busy:
                raise
            except gw2_client.Unavailable:
                _still_up(_witnesses(conn, doubtful, index), index)
                skipped.append(item_id)
                continue
            kept |= index.keep(conn, entries)
    except BaseException:
        _remember(conn, suspects, only=False, index=index)
        raise
    _remember(conn, skipped, only=True, index=index)
    return kept, skipped


def _believed(what: str, have: set, listed: set, build, label: str, noun: str, gone_max: int = GONE_MAX) -> None:
    """Returns when `listed`, ArenaNet's list of `what`, may be believed;
    raises Unavailable when it is taken for one cut short: one that leaves out
    more than `gone_max` of `have`, or a twentieth if more. The same list
    again at the next run is believed then, so a game that did drop them
    never sticks."""
    if len(have - listed) > max(gone_max, len(have) // 20):
        seen = (build, len(listed), hash(frozenset(listed)))
        if seen != _DOUBTED.get(what):
            _DOUBTED[what] = seen
            logger.warning("%s: ArenaNet's list leaves out %d %s the index holds; taken for one cut short unless "
                           "the next run gets the same", label, len(have - listed), noun)
            raise gw2_client.Unavailable()
    _DOUBTED.pop(what, None)


def _relist(conn: sqlite3.Connection, index: _Index, build, stale_after: float = NAMES_AFTER_S
            ) -> tuple[set[int], list[int], set[int], list[int]]:
    """The index brought up to ArenaNet's list: what it lacks, and what it
    fetched `stale_after` ago or more, fetched (_fetch), and what was left
    out of the answers asked for once more; what the list no longer has,
    dropped. The ids kept, those skipped, those new, and those dropped.
    Raises Unavailable for an empty list, or one taken for one cut short
    (_believed): the index is left as it is, never emptied by it."""
    listed = set(_whole_ids(gw2_client.get(index.path, background=True).data))
    if not listed:
        # An answer gone wrong, not a game without any: never a complete
        # index of nothing.
        raise gw2_client.Unavailable()
    have = {item_id for (item_id,) in conn.execute(f"SELECT id FROM {index.rows}")}
    _believed(index.rows, have, listed, build, index.label, index.noun)
    stale = {item_id for (item_id,) in conn.execute(f"SELECT id FROM {index.rows} WHERE fetched_at < ?",
                                                    (time.time() - stale_after,))}
    new = listed - have
    alone = {item_id for (item_id,) in conn.execute(f"SELECT id FROM {index.skipped}")} & listed
    kept, skipped = _fetch(conn, sorted((new | (stale & listed)) - alone), sorted(alone), index)
    # Listed, and in no answer. One still in none has no name, or is one
    # ArenaNet lists and doesn't know.
    missing = sorted(new - kept - set(skipped))
    if missing:
        kept |= index.keep(conn, gw2_client.get_many(index.path, missing, background=True))
    gone = sorted(have - listed)
    if gone:
        with _transaction(conn):
            conn.executemany(f"DELETE FROM {index.rows} WHERE id = ?", [(i,) for i in gone])
    return kept, skipped, new, gone


def _build() -> int | None:
    """/v2/build's id, or None when it gives none."""
    try:
        data = gw2_client.get("/v2/build", background=True).data
    except gw2_client.GW2Error:
        return None
    found = data.get("id") if isinstance(data, dict) else None
    return found if _whole(found) else None


def refresh() -> Refreshed:
    """One run of the job, here and now: see the module's docstring. Raises
    what ArenaNet's client raises; what it kept stays kept."""
    build = _build()
    with _connect() as conn:
        with _transaction(conn):
            for statement in _SCHEMA:
                conn.execute(statement)
        known_build, completed_at = conn.execute(
            "SELECT build, completed_at FROM gw2_items_meta WHERE id = 1").fetchone()
        if build is not None and build == known_build and _age_s(completed_at) < REFRESH_AFTER_S:
            return Refreshed(listed=False, held=conn.execute("SELECT COUNT(*) FROM gw2_items").fetchone()[0])

        kept, skipped, new, gone = _relist(conn, ITEMS, build)

        tradeable = _whole_ids(gw2_client.get("/v2/commerce/prices", background=True).data)
        with _transaction(conn):
            # An empty list leaves the flags as they were: no trading post
            # is an answer gone wrong too.
            if tradeable:
                conn.execute("CREATE TEMP TABLE IF NOT EXISTS gw2_tradeable (id INTEGER PRIMARY KEY)")
                conn.execute("DELETE FROM gw2_tradeable")
                conn.executemany("INSERT OR IGNORE INTO gw2_tradeable (id) VALUES (?)", [(i,) for i in tradeable])
                conn.execute("UPDATE gw2_items SET tradeable = id IN (SELECT id FROM gw2_tradeable)")
                conn.execute("DELETE FROM gw2_tradeable")
            held = conn.execute("SELECT COUNT(*) FROM gw2_items").fetchone()[0]
            if not held:
                # Every batch left out: never a complete index of nothing.
                raise gw2_client.Unavailable()
            conn.execute("UPDATE gw2_items_meta SET build = ?, completed_at = ? WHERE id = 1", (build, _now()))
    return Refreshed(listed=True, added=len(kept & new), renewed=len(kept - new), removed=len(gone),
                     skipped=len(skipped), tradeable=len(tradeable), held=held)


def _run() -> None:
    """The job, on its thread: a run, logged. A failure is a line in the log
    and the time kick() waits from."""
    global _RUNNING, _FAILED_AT, _CHECKED_AT
    try:
        done = refresh()
        if done.listed:
            logger.info("gw2 items: the index holds %d items (%d new, %d renewed, %d gone, %d tradeable)",
                        done.held, done.added, done.renewed, done.removed, done.tradeable or 0)
        if done.skipped:
            logger.warning("gw2 items: ArenaNet would not give %d items, even alone; asked again at the next listing",
                           done.skipped)
        with _LOCK:
            _FAILED_AT = None
            _CHECKED_AT = time.monotonic()
    except Exception as e:  # noqa: BLE001 - odd data too (a lone surrogate, an id past 64 bits)
        # The error's type alone: nothing of a request belongs in the log.
        logger.warning("gw2 items: the index job stopped (%s); it will run again later", type(e).__name__)
        with _LOCK:
            _FAILED_AT = time.monotonic()
    finally:
        with _LOCK:
            _RUNNING = False


def _launch(target) -> bool:
    """`target` on the job's thread, unless a run is going: whether it went."""
    global _RUNNING
    with _LOCK:
        if _RUNNING:
            return False
        _RUNNING = True
    try:
        threading.Thread(target=target, name="gw2-items", daemon=True).start()
    except BaseException:
        with _LOCK:
            _RUNNING = False
        raise
    return True


def _at_start() -> None:
    """start's thread: a run, if somebody has a usable key."""
    global _RUNNING
    try:
        wanted = gw2_store.any_usable()
    except Exception as e:  # noqa: BLE001 - a store or secret that cannot be read: no run
        logger.warning("gw2 items: could not tell whether anyone has a key (%s)", type(e).__name__)
        wanted = False
    if wanted:
        _run()
    else:
        with _LOCK:
            _RUNNING = False


def start() -> bool:
    """At the brain's start: the job on a thread of its own, when GW2_ENABLED
    is on and somebody has a usable key (checked on that thread). Whether a
    thread went."""
    if not fritz_utils.GW2_ENABLED:
        return False
    return _launch(_at_start)


def ready() -> bool:
    """Whether the index has been completed at least once."""
    with _existing() as conn:
        if conn is None:
            return False
        return conn.execute("SELECT completed_at FROM gw2_items_meta WHERE id = 1").fetchone()[0] is not None


def _due() -> bool:
    with _existing() as conn:
        if conn is None:
            return True
        completed_at = conn.execute("SELECT completed_at FROM gw2_items_meta WHERE id = 1").fetchone()[0]
    return _age_s(completed_at) >= REFRESH_AFTER_S


def kick() -> bool:
    """From a tool: the job on its thread when /v2/build was last asked
    BUILD_CHECK_S ago or more (or never, here), or the index is incomplete
    or REFRESH_AFTER_S old; unless a run is going, or one failed in the last
    RETRY_AFTER_S. Whether a thread went."""
    if not fritz_utils.GW2_ENABLED:
        return False
    with _LOCK:
        now = time.monotonic()
        if _FAILED_AT is not None and now - _FAILED_AT < RETRY_AFTER_S:
            return False
        checked = _CHECKED_AT is not None and now - _CHECKED_AT < BUILD_CHECK_S
    if checked:
        try:
            if not _due():
                return False
        except sqlite3.Error:
            return False
    return _launch(_run)


def _singular(text: str) -> list[str]:
    """`text`, then without a final s on the whole and on every word of four
    letters or more: "mystic coins", "gifts of battle"."""
    forms = [text]
    for form in (text[:-1] if text.endswith("s") and len(text) > 3 else text,
                 " ".join(w[:-1] if w.endswith("s") and len(w) > 3 else w for w in text.split(" "))):
        if form not in forms:
            forms.append(form)
    return forms


# Said of a name and in few of them where it matters: "rune of scholar".
_SMALL = frozenset({"of", "the", "a", "an", "and"})
# Apostrophes dropped and hyphens made spaces, of a `folded` column, with a
# space before its first word.
_LOOSE = "' ' || replace(replace({}, char(39), ''), '-', ' ')"


def loose(text: str) -> str:
    """`text` as loosely() matches it: folded, its apostrophes dropped and
    its hyphens made spaces, as _LOOSE does a column."""
    return " ".join(fold(text).replace("'", "").replace("-", " ").split())


def _starts(asked: str) -> list[tuple[str, ...]]:
    """For each word of `asked` a name has to hold, how a word of the name
    may start: "runes" with "rune", "berries" with "berry" too. Punctuation
    around a word is none of it, but for the + of "+9" and the % of
    "100%"."""
    words = [w for w in (word.strip(",.;:!?\"()[]") for word in loose(asked).split()) if w]
    telling = [w for w in words if w not in _SMALL] or words
    return [tuple(dict.fromkeys((w[:-1] if w.endswith("s") and len(w) > 3 else w,
                                 *((w[:-3] + "y",) if w.endswith("ies") and len(w) > 4 else ()))))
            for w in dict.fromkeys(telling)]


def loosely(asked: str, column: str) -> tuple[str, list[str]] | None:
    """An SQL condition, and its values, on names whose `column` (as fold()
    leaves them) hold every telling word of `asked`, each at the start of a
    word, in any order; None when it has none."""
    starts = _starts(asked)
    if not starts:
        return None
    name = _LOOSE.format(column)
    return (" AND ".join("(" + " OR ".join([f"{name} LIKE ? ESCAPE '\\'"] * len(forms)) + ")" for forms in starts),
            [f"% {_like(form)}%" for forms in starts for form in forms])


def holds_words(asked: str, name: str) -> bool:
    """Whether `name` holds every telling word of `asked`, as loosely()'s
    condition has it."""
    starts, held = _starts(asked), f" {loose(name)}"
    return bool(starts) and all(any(f" {form}" in held for form in forms) for forms in starts)


def _like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def search(name: str, limit: int | None = None) -> list[Item]:
    """Items named `name`: exactly, then by the start of their name, then
    anywhere in it; in each, as asked before in the singular, then tradeable
    first, then the shortest. With none, those holding its words (loosely):
    named so but for the marks first, then as before. Asks ArenaNet
    nothing."""
    asked = fold(name) if isinstance(name, str) else ""
    if not asked:
        return []
    # FOUND_MAX unless asked for more, and never more than one past it: how a
    # caller tells "these are all" from "more match".
    limit = FOUND_MAX if limit is None else max(1, min(FOUND_MAX + 1, limit))
    best: dict[int, tuple] = {}
    with _existing() as conn:
        if conn is None:
            return []
        for rank, form in enumerate(_singular(asked)):
            pattern = _like(form)
            # Each form's best `limit`, merged: the best `limit` of them all.
            for item_id, item_name, tradeable, tier in conn.execute(
                    """SELECT id, name, tradeable,
                              CASE WHEN folded = ? THEN 0 WHEN folded LIKE ? ESCAPE '\\' THEN 1 ELSE 2 END AS tier
                       FROM gw2_items WHERE folded LIKE ? ESCAPE '\\'
                       ORDER BY tier, tradeable DESC, length(name), name, id
                       LIMIT ?""",
                    (form, f"{pattern}%", f"%{pattern}%", limit)):
                order = (tier, rank, -tradeable, len(item_name), item_name, item_id)
                if item_id not in best or order < best[item_id][0]:
                    best[item_id] = (order, Item(item_id, item_name, bool(tradeable)))
        words = None if best else loosely(asked, "folded")
        if words is not None:
            holding, values = words
            return [Item(item_id, item_name, bool(tradeable)) for item_id, item_name, tradeable in conn.execute(
                f"""SELECT id, name, tradeable FROM gw2_items WHERE {holding}
                    ORDER BY {_LOOSE.format("folded")} <> ?, tradeable DESC, length(name), name, id LIMIT ?""",
                (*values, f" {loose(asked)}", limit))]
    return [item for _, item in sorted(best.values(), key=lambda pair: pair[0])[:limit]]


def names(ids) -> dict[int, str]:
    """Each of `ids`' names: from the index, and any it lacks asked of
    ArenaNet (items?ids=, public: no key), not kept. An id ArenaNet does not
    know is left out. So are those it can't be asked about just now, where
    the index had others: only with none at all is that raised."""
    wanted = sorted({i for i in ids if _whole(i)})
    if not wanted:
        return {}
    found: dict[int, str] = {}
    with _existing() as conn:
        if conn is not None:
            for start in range(0, len(wanted), _IN_MAX):
                chunk = wanted[start:start + _IN_MAX]
                marks = ",".join("?" * len(chunk))
                found.update(conn.execute(f"SELECT id, name FROM gw2_items WHERE id IN ({marks})", chunk))
    missing = {i for i in wanted if i not in found}
    if missing:
        try:
            fetched = _named(gw2_client.get_many("/v2/items", sorted(missing)))
        except (gw2_client.GW2Error, httpx.HTTPError):
            if not found:
                raise
            return found
        found.update((i, name) for i, name in fetched.items() if i in missing)
    return found
