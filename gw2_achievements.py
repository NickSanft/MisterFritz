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
listed but left out of its answer is asked for once more; one still left out
is missing until the next listing, and a category held before keeps what it
held. in_categories says whether what it gives is all of them, and the
legendary planner asks ArenaNet as well when it is not.

Reading it (plan 21, A2) asks ArenaNet nothing: search() matches an
achievement's name as the item index matches an item's (exactly, then by
its start, then anywhere, each as asked and in the singular), within a
category or group if given; places() matches a category's or group's name
the same way; entries() and categories_of() give what is kept.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, replace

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
    out asked for once more. `whole` says whether an id is of the right
    kind."""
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
        kept, skipped, new, gone = gw2_items._relist(conn, INDEX, build,
                                                     REFRESH_AFTER_S if build == known_build else 0)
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


# ── Reading it (plan 21, A2) ─────────────────────────────────────────────────

# The most names search() and places() give unless asked for more, and never
# more than one past it: how a caller tells "these are all" from "more match".
FOUND_MAX = 5
NAME_MAX = gw2_items.NAME_MAX


@dataclass(frozen=True)
class Found:
    """An achievement a name matched: its id and name, the first category
    of the panel that holds it ("" for none), and whether the name was
    matched whole."""

    id: int
    name: str
    category: str
    exact: bool


@dataclass(frozen=True)
class Place:
    """A category or group of the achievement panel a name matched. Its
    achievements, in the panel's order; a group's categories (each name with
    its achievements), and a category's group ("" for none)."""

    kind: str       # "category" or "group"
    name: str
    achievements: tuple[int, ...]
    parts: tuple[tuple[str, tuple[int, ...]], ...] = ()
    group: str = ""
    exact: bool = False


def _listed(text) -> list[int]:
    try:
        return _listed_ids(json.loads(text))
    except (TypeError, ValueError):
        return []


def _categories(conn: sqlite3.Connection) -> list[tuple[int, str, str | None, list[int]]]:
    """Every category: id, name, group, achievements; in the panel's order."""
    return [(i, name, group, _listed(listed)) for i, name, group, listed in conn.execute(
        "SELECT id, name, group_id, achievements FROM gw2_achievement_categories ORDER BY place, id")]


def _first_category(conn: sqlite3.Connection, ids) -> dict[int, str]:
    wanted = set(ids)
    found: dict[int, str] = {}
    for _, name, _, listed in _categories(conn):
        for i in listed:
            if i in wanted and i not in found:
                found[i] = name
    return found


def _ready(conn) -> bool:
    return conn is not None and _completed_at(conn) is not None


def search(name: str, *, within=None, limit: int | None = None) -> list[Found]:
    """Achievements named `name`, among `within` (ids) if given: exactly,
    then by the start of their name, then anywhere in it; in each, as asked
    before in the singular, then the shortest. With none, those holding its
    words (gw2_items.loosely): named so but for the marks first, then the
    shortest. Exact are those named in whole as asked, or if none is, in the
    singular, or but for the marks. None while the index has never been
    completed. Asks ArenaNet nothing."""
    asked = gw2_items.fold(name) if isinstance(name, str) else ""
    if not asked:
        return []
    limit = FOUND_MAX if limit is None else max(1, min(FOUND_MAX + 1, limit))
    among = None if within is None else set(within)
    best: dict[int, tuple] = {}
    with _existing() as conn, _snapshot(conn):
        if not _ready(conn):
            return []
        for rank, form in enumerate(gw2_items._singular(asked)):
            pattern = gw2_items._like(form)
            for i, achievement, tier in conn.execute(
                    """SELECT id, name,
                              CASE WHEN folded = ? THEN 0 WHEN folded LIKE ? ESCAPE '\\' THEN 1 ELSE 2 END AS tier
                       FROM gw2_achievements WHERE folded LIKE ? ESCAPE '\\'
                       ORDER BY tier, length(name), name, id""",
                    (form, f"{pattern}%", f"%{pattern}%")):
                if among is not None and i not in among:
                    continue
                order = (tier, rank, len(achievement), achievement, i)
                if i not in best or order < best[i][0]:
                    best[i] = (order, achievement)
        words = None if best else gw2_items.loosely(asked, "folded")
        if words is not None:
            holding, values = words
            plain = gw2_items.loose(asked)
            for i, achievement, folded in conn.execute(
                    f"SELECT id, name, folded FROM gw2_achievements WHERE {holding}", values):
                if among is None or i in among:
                    best[i] = ((0 if gw2_items.loose(folded) == plain else 3, 0, len(achievement), achievement, i),
                               achievement)
        chosen = sorted(best.items(), key=lambda pair: pair[1][0])[:limit]
        categories = _first_category(conn, [i for i, _ in chosen])
    top = _top_rank(order for order, _ in best.values())
    return [Found(i, achievement, categories.get(i, ""), order[:2] == (0, top))
            for i, (order, achievement) in chosen]


def _top_rank(orders) -> int | None:
    """The form (as asked, or in the singular) of the whole-name matches
    among `orders`: an achievement named as asked is the one meant, rather
    than one named in the singular as well."""
    return min((order[1] for order in orders if order[0] == 0), default=None)


def places(name: str, limit: int | None = None) -> list[Place]:
    """The categories and groups named `name`, as search() matches (a
    group first, of two matched as well), by its words too where that finds
    none. None while the index has never been completed. Asks ArenaNet
    nothing."""
    asked = gw2_items.fold(name) if isinstance(name, str) else ""
    if not asked:
        return []
    limit = FOUND_MAX if limit is None else max(1, min(FOUND_MAX + 1, limit))
    forms = gw2_items._singular(asked)
    with _existing() as conn, _snapshot(conn):
        if not _ready(conn):
            return []
        categories = _categories(conn)
        groups = list(conn.execute("SELECT id, name, folded FROM gw2_achievement_groups ORDER BY place, id"))
        folded = dict(conn.execute("SELECT id, folded FROM gw2_achievement_categories"))
    group_names = {g: n for g, n, _ in groups}
    best: list[tuple[tuple, Place]] = []

    def by_name(text: str):
        orders = [(0 if text == form else 1 if text.startswith(form) else 2, rank)
                  for rank, form in enumerate(forms) if form in text]
        return min(orders) if orders else None

    def by_words(text: str):
        return (0 if gw2_items.loose(text) == gw2_items.loose(asked) else 3, 0) \
            if gw2_items.holds_words(asked, text) else None

    for matched in (by_name, by_words):
        for g, group_name, group_folded in groups:
            order = matched(group_folded)
            if order is not None:
                parts = tuple((n, tuple(listed)) for _, n, of, listed in categories if of == g)
                ids = tuple(dict.fromkeys(i for _, listed in parts for i in listed))
                best.append(((*order, 0, len(group_name), group_name),
                             Place("group", group_name, ids, parts, exact=order[0] == 0)))
        for c, category_name, of, listed in categories:
            order = matched(folded.get(c, ""))
            if order is not None:
                best.append(((*order, 1, len(category_name), category_name),
                             Place("category", category_name, tuple(listed), group=group_names.get(of, ""),
                                   exact=order[0] == 0)))
        if best:
            break
    best.sort(key=lambda pair: pair[0])
    top = _top_rank(order for order, _ in best)
    return [replace(place, exact=order[:2] == (0, top)) for order, place in best[:limit]]


def entries(ids) -> dict[int, dict]:
    """The achievements of `ids` the index holds, each as ArenaNet gave it
    (KEPT's fields) with its id. Empty while the index has never been
    completed. Asks ArenaNet nothing."""
    wanted = list(dict.fromkeys(i for i in ids if gw2_items._whole(i)))
    with _existing() as conn, _snapshot(conn):
        if not _ready(conn):
            return {}
        return _entries(conn, wanted)


def categories_of(ids) -> dict[int, str]:
    """The first category of the panel (in its order) that holds each of
    `ids`; one in none is left out. Asks ArenaNet nothing."""
    with _existing() as conn, _snapshot(conn):
        if conn is None:
            return {}
        return _first_category(conn, ids)
