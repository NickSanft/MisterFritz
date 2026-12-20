"""Every Guild Wars 2 achievement, kept in fritz.db (plans/21-gw2-achievements.md,
A1).

Achievements, like items, are named by the person, and their categories and
collections are read again and again (the legendary planner's collections,
plan 16's L3). So the brain keeps them, all public:

- `gw2_achievements(id, name, folded, data, fetched_at)`: each achievement,
  with what is read of it (KEPT: its words, tiers, bits, rewards, flags ...)
  as ArenaNet gave it, in `data`;
- `gw2_achievement_categories(id, name, folded, place, group_id,
  achievements)`: the game's achievement panel, each category with its
  achievements in order (`place` is ArenaNet's `order`), and the group it
  sits in;
- `gw2_achievement_groups(id, name, folded, place)`.

Its job works as the item index's does (gw2_items, whose listing and
fetching it shares): a thread of its own at the brain's start, when
GW2_ENABLED is on and somebody has a usable key; kick() from the tools that
read achievements; /v2/build deciding whether it is current; ids in batches
of MAX_IDS on the client's slower lane, a failed batch halved, one ArenaNet
would not give even alone remembered (gw2_achievements_skipped). There are
thousands of achievements rather than 75,000 items, so a run is a few dozen
requests: each listing after a game update fetches every achievement again,
since a build can change an achievement's steps and rewards, and one a day
old or more is fetched again at the daily listing.

The categories and groups are asked afresh at each listing. One no longer
listed is dropped, unless the list is taken for one cut short (more than
PLACES_GONE_MAX of them gone, or a twentieth). An achievement or category
listed but left out of its answer (a batch ArenaNet answers 404 at random)
is asked for once more; one still left out is missing until the next
listing, and a category held before keeps what it held. in_categories says
whether what it gives is all of them, and the legendary planner asks
ArenaNet as well when it is not.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass

import fritz_utils
import gw2_client
import gw2_items
import gw2_store

logger = logging.getLogger(__name__)

# How old a complete index may be before a run asks ArenaNet's lists again,
# whatever /v2/build says; how often kick() asks /v2/build, at most; and how
# long it waits after a run that failed. As the item index's.
REFRESH_AFTER_S = gw2_items.REFRESH_AFTER_S
BUILD_CHECK_S = gw2_items.BUILD_CHECK_S
RETRY_AFTER_S = gw2_items.RETRY_AFTER_S
# What is kept of an achievement: what the tools read of it.
KEPT = ("name", "description", "requirement", "locked_text", "type", "flags", "tiers", "bits", "rewards",
        "prerequisites", "point_cap")
# The longest of an achievement's own words kept (its description,
# requirement and locked text): ArenaNet's, and they reach the model.
TEXT_MAX = 1000
# More categories or groups than this gone from a listing at once (or a
# twentieth, if more) and the list is taken for one cut short: there are a
# few hundred categories and about a dozen groups, so the items' GONE_MAX
# would never doubt one.
PLACES_GONE_MAX = 3
# Ids asked of the index in one statement: under SQLite's bound-parameter limit.
_IN_MAX = 500
_CATEGORIES = "/v2/achievements/categories"
_GROUPS = "/v2/achievements/groups"

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS gw2_achievements (
        id         INTEGER PRIMARY KEY,
        name       TEXT NOT NULL,
        folded     TEXT NOT NULL,
        data       TEXT NOT NULL,
        fetched_at REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS gw2_achievements_meta (
        id           INTEGER PRIMARY KEY CHECK (id = 1),
        build        INTEGER,
        completed_at TEXT
    )""",
    "INSERT OR IGNORE INTO gw2_achievements_meta (id, build, completed_at) VALUES (1, NULL, NULL)",
    # Achievements ArenaNet lists but would not give even alone.
    "CREATE TABLE IF NOT EXISTS gw2_achievements_skipped (id INTEGER PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS gw2_achievement_categories (
        id           INTEGER PRIMARY KEY,
        name         TEXT NOT NULL,
        folded       TEXT NOT NULL,
        place        INTEGER NOT NULL,
        group_id     TEXT,
        achievements TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS gw2_achievement_groups (
        id     TEXT PRIMARY KEY,
        name   TEXT NOT NULL,
        folded TEXT NOT NULL,
        place  INTEGER NOT NULL
    )""",
)
_TABLES = ("gw2_achievements", "gw2_achievements_meta", "gw2_achievement_categories")

_LOCK = threading.Lock()
_RUNNING = False
_FAILED_AT: float | None = None
_CHECKED_AT: float | None = None


@dataclass(frozen=True)
class Refreshed:
    """What one run did. `listed` is False when /v2/build and the index's
    age said it was current, and ArenaNet's lists were not asked for."""

    listed: bool
    added: int = 0
    renewed: int = 0
    removed: int = 0
    skipped: int = 0
    held: int = 0
    categories: int = 0
    groups: int = 0


def _trimmed(entry: dict) -> dict:
    """What is kept of an achievement: KEPT's fields, its own words cut at
    TEXT_MAX."""
    return {k: v[:TEXT_MAX] if isinstance(v, str) and k != "name" else v for k, v in entry.items() if k in KEPT}


def _keep(conn: sqlite3.Connection, entries) -> set[int]:
    """ArenaNet's achievement objects, kept by id (afresh for one held): the
    ids kept. One with no name is left out, as the item index leaves one."""
    rows: dict[int, tuple[str, str]] = {}
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, dict) and gw2_items._whole(entry.get("id")):
            name = gw2_items._tidy(entry.get("name"))
            if name:
                rows[entry["id"]] = (name, json.dumps({**_trimmed(entry), "name": name}))
    if rows:
        fetched_at = time.time()
        with gw2_items._transaction(conn):
            conn.executemany("INSERT INTO gw2_achievements (id, name, folded, data, fetched_at) VALUES (?, ?, ?, ?, ?) "
                             "ON CONFLICT(id) DO UPDATE SET name = excluded.name, folded = excluded.folded, "
                             "data = excluded.data, fetched_at = excluded.fetched_at",
                             [(i, name, gw2_items.fold(name), data, fetched_at) for i, (name, data) in rows.items()])
    return set(rows)


INDEX = gw2_items._Index("gw2_achievements", "gw2_achievements_skipped", "/v2/achievements", _keep,
                         "gw2 achievements", "achievements")


def _listed_ids(listed) -> list[int]:
    """A category's achievements as ids, in order, once each: ArenaNet gives
    each as an id, or (in newer schemas) as an object with one."""
    ids: list[int] = []
    for a in listed if isinstance(listed, list) else ():
        i = a.get("id") if isinstance(a, dict) else a
        if gw2_items._whole(i) and i not in ids:
            ids.append(i)
    return ids


def _place(value) -> int:
    return value if gw2_items._whole(value) else 0


def _given(path: str, ids: set, whole) -> dict:
    """The objects of `ids` ArenaNet gives at `path`, by id; those it left
    out asked for once more (a batch it answered 404 at random). `whole`
    says whether an id is of the right kind."""
    found: dict = {}
    for attempt in (sorted(ids), None):
        wanted = attempt if attempt is not None else sorted(ids - set(found))
        if not wanted:
            break
        for entry in gw2_client.get_many(path, wanted, background=True):
            if isinstance(entry, dict) and whole(entry.get("id")) and entry["id"] in ids:
                found[entry["id"]] = entry
    return found


def _places(conn: sqlite3.Connection, build) -> tuple[int, int]:
    """The categories and groups, asked afresh: each given kept in place of
    what was held, each no longer listed dropped; one left out even when
    asked again keeps what it held. How many are held of each. Raises
    Unavailable for an empty list, one taken for one cut short, or none
    held of either once what was given is kept."""
    category_ids = set(gw2_items._whole_ids(gw2_client.get(_CATEGORIES, background=True).data))
    data = gw2_client.get(_GROUPS, background=True).data
    group_ids = {g for g in data if isinstance(g, str) and g} if isinstance(data, list) else set()
    if not category_ids or not group_ids:
        raise gw2_client.Unavailable()
    held_categories = {i for (i,) in conn.execute("SELECT id FROM gw2_achievement_categories")}
    held_groups = {i for (i,) in conn.execute("SELECT id FROM gw2_achievement_groups")}
    gw2_items._believed("gw2_achievement_categories", held_categories, category_ids, build,
                        INDEX.label, "categories", PLACES_GONE_MAX)
    gw2_items._believed("gw2_achievement_groups", held_groups, group_ids, build, INDEX.label, "groups",
                        PLACES_GONE_MAX)
    categories = _given(_CATEGORIES, category_ids, gw2_items._whole)
    groups = _given(_GROUPS, group_ids, lambda g: isinstance(g, str))
    group_of = {c: gid for gid, g in groups.items() for c in _listed_ids(g.get("categories"))}
    with gw2_items._transaction(conn):
        conn.executemany("DELETE FROM gw2_achievement_categories WHERE id = ?",
                         [(i,) for i in held_categories - category_ids])
        conn.executemany("DELETE FROM gw2_achievement_groups WHERE id = ?", [(i,) for i in held_groups - group_ids])
        conn.executemany(
            "INSERT INTO gw2_achievement_categories (id, name, folded, place, group_id, achievements) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET name = excluded.name, "
            "folded = excluded.folded, place = excluded.place, group_id = excluded.group_id, "
            "achievements = excluded.achievements",
            [(i, name, gw2_items.fold(name), _place(c.get("order")), group_of.get(i),
              json.dumps(_listed_ids(c.get("achievements"))))
             for i, c in categories.items() for name in (gw2_items._tidy(c.get("name")),)])
        conn.executemany(
            "INSERT INTO gw2_achievement_groups (id, name, folded, place) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET name = excluded.name, folded = excluded.folded, place = excluded.place",
            [(i, name, gw2_items.fold(name), _place(g.get("order")))
             for i, g in groups.items() for name in (gw2_items._tidy(g.get("name")),)])
        held = ({i for (i,) in conn.execute("SELECT id FROM gw2_achievement_categories")},
                {i for (i,) in conn.execute("SELECT id FROM gw2_achievement_groups")})
    if not held[0] or not held[1]:
        # Every batch left out: never a complete index of nothing.
        raise gw2_client.Unavailable()
    return len(held[0]), len(held[1])


def refresh() -> Refreshed:
    """One run of the job, here and now: see the module's docstring. Raises
    what ArenaNet's client raises; what it kept stays kept."""
    build = gw2_items._build()
    with gw2_items._connect() as conn:
        with gw2_items._transaction(conn):
            for statement in _SCHEMA:
                conn.execute(statement)
        known_build, completed_at = conn.execute(
            "SELECT build, completed_at FROM gw2_achievements_meta WHERE id = 1").fetchone()
        if build is not None and build == known_build and gw2_items._age_s(completed_at) < REFRESH_AFTER_S:
            return Refreshed(listed=False,
                             held=conn.execute("SELECT COUNT(*) FROM gw2_achievements").fetchone()[0])
        # After a game update, every achievement afresh: a build can change
        # one's steps and rewards.
        kept, skipped, new, gone, listed = gw2_items._relist(
            conn, INDEX, build, REFRESH_AFTER_S if build == known_build else 0)
        held_ids = {i for (i,) in conn.execute("SELECT id FROM gw2_achievements")}
        missing = sorted(listed - held_ids - set(skipped))
        if missing:
            # Left out of their answers (a batch ArenaNet answered 404 at
            # random): asked for once more.
            kept |= _keep(conn, gw2_client.get_many(INDEX.path, missing, background=True))
        categories, groups = _places(conn, build)
        with gw2_items._transaction(conn):
            held = conn.execute("SELECT COUNT(*) FROM gw2_achievements").fetchone()[0]
            if not held:
                # Every batch left out: never a complete index of nothing.
                raise gw2_client.Unavailable()
            conn.execute("UPDATE gw2_achievements_meta SET build = ?, completed_at = ? WHERE id = 1",
                         (build, gw2_items._now()))
    return Refreshed(listed=True, added=len(kept & new), renewed=len(kept - new), removed=len(gone),
                     skipped=len(skipped), held=held, categories=categories, groups=groups)


def _run() -> None:
    """The job, on its thread: a run, logged. A failure is a line in the log
    and the time kick() waits from."""
    global _RUNNING, _FAILED_AT, _CHECKED_AT
    try:
        done = refresh()
        if done.listed:
            logger.info("gw2 achievements: the index holds %d achievements (%d new, %d renewed, %d gone) "
                        "in %d categories", done.held, done.added, done.renewed, done.removed, done.categories)
        if done.skipped:
            logger.warning("gw2 achievements: ArenaNet would not give %d achievements, even alone; asked again "
                           "at the next listing", done.skipped)
        with _LOCK:
            _FAILED_AT = None
            _CHECKED_AT = time.monotonic()
    except Exception as e:  # noqa: BLE001 - odd data too (a lone surrogate, an id past 64 bits)
        # The error's type alone: nothing of a request belongs in the log.
        logger.warning("gw2 achievements: the index job stopped (%s); it will run again later", type(e).__name__)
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
        threading.Thread(target=target, name="gw2-achievements", daemon=True).start()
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
        logger.warning("gw2 achievements: could not tell whether anyone has a key (%s)", type(e).__name__)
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


@contextlib.contextmanager
def _existing():
    """A connection when fritz.db holds the index; None otherwise. Makes
    neither the file nor the tables."""
    if not os.path.exists(fritz_utils.SCHEDULE_DB):
        yield None
        return
    with gw2_items._connect() as conn:
        marks = ",".join("?" * len(_TABLES))
        found = conn.execute(f"SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ({marks})",
                             _TABLES).fetchone()[0]
        yield conn if found == len(_TABLES) else None


def _completed_at(conn: sqlite3.Connection) -> str | None:
    return conn.execute("SELECT completed_at FROM gw2_achievements_meta WHERE id = 1").fetchone()[0]


def ready() -> bool:
    """Whether the index has been completed at least once."""
    with _existing() as conn:
        return conn is not None and _completed_at(conn) is not None


def _due() -> bool:
    with _existing() as conn:
        if conn is None:
            return True
        completed_at = _completed_at(conn)
    return gw2_items._age_s(completed_at) >= REFRESH_AFTER_S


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


def _entries(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
    """The achievements of `ids` the index holds, each as ArenaNet gave it
    (KEPT's fields) with its id. One whose data can't be read is left out."""
    found: dict[int, dict] = {}
    for start in range(0, len(ids), _IN_MAX):
        chunk = ids[start:start + _IN_MAX]
        marks = ",".join("?" * len(chunk))
        for i, data in conn.execute(f"SELECT id, data FROM gw2_achievements WHERE id IN ({marks})", chunk):
            try:
                entry = json.loads(data)
            except ValueError:
                continue
            if isinstance(entry, dict):
                found[i] = {**entry, "id": i}
    return found


@contextlib.contextmanager
def _snapshot(conn: sqlite3.Connection | None):
    """`conn`'s reads as one snapshot (fritz.db runs in WAL mode, so the job
    may write meanwhile, and none of it is seen)."""
    if conn is None:
        yield
        return
    conn.execute("BEGIN")
    try:
        yield
    finally:
        conn.execute("COMMIT")


def in_categories(category_ids) -> tuple[list[dict], bool] | None:
    """The achievements of the categories `category_ids`: in the order asked,
    then each category's own, once each; each as ArenaNet gave it (KEPT's
    fields) with its id. And whether that is all of them: every category
    held, and every achievement they list. None while the index has never
    been completed: the caller asks ArenaNet. Asks ArenaNet nothing."""
    wanted = [c for c in dict.fromkeys(category_ids) if gw2_items._whole(c)]
    with _existing() as conn, _snapshot(conn):
        if conn is None or _completed_at(conn) is None:
            return None
        listed: dict[int, list[int]] = {}
        for start in range(0, len(wanted), _IN_MAX):
            chunk = wanted[start:start + _IN_MAX]
            marks = ",".join("?" * len(chunk))
            for i, achievements in conn.execute(
                    f"SELECT id, achievements FROM gw2_achievement_categories WHERE id IN ({marks})", chunk):
                try:
                    listed[i] = _listed_ids(json.loads(achievements))
                except ValueError:
                    continue
        ids = list(dict.fromkeys(a for c in wanted for a in listed.get(c, ())))
        found = _entries(conn, ids)
    return [found[i] for i in ids if i in found], set(wanted) <= set(listed) and set(ids) <= set(found)
