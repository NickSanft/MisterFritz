"""User-data deletion and export helpers for the /forget and /export commands.

Centralises every place per-user state lives so the slash-command handlers
can stay thin and the future web admin panel can call the same operations.

Every operation here RAISES PrivacyOperationFailed when a store refuses, and
returns a count only when it actually ran. It used to catch and return 0, [] or
False - which is exactly what "nothing stored" looks like, so a total failure
rendered as a clean success: "Removed 0 memory entry(ies)." for someone whose
memories were all still there.

The aggregates (forget_all, export_user_data) stay best-effort: one store
refusing does not abort the others, and they name what refused in `failed` so
the caller can say so instead of reporting zeros.
"""
from __future__ import annotations

import contextlib
import logging
import sqlite3
from contextlib import ExitStack
from typing import Any, Optional

import fritz_utils
import traces
from fritz_utils import CHAT_DB_NAME, resolve_identity, thread_id_for

logger = logging.getLogger(__name__)


class PrivacyOperationFailed(RuntimeError):
    """A store refused to delete or export.

    Raised rather than swallowed because the neutral values these functions
    used to return — 0, [] and False — are indistinguishable from the ordinary
    "there was nothing there", and /forget is the one place in the app where
    that difference is the whole point.
    """

    def __init__(self, operation: str, cause: BaseException):
        super().__init__(f"{operation} failed: {cause}")
        self.operation = operation
        self.cause = cause


def _failed(operation: str, user_id: str, cause: BaseException) -> PrivacyOperationFailed:
    """Log in the wording these failures have always had, and build the raise."""
    logger.warning("%s failed for %s: %s", operation, user_id, cause)
    return PrivacyOperationFailed(operation, cause)


def _reached_by(user_id: str) -> list[str]:
    """Whose data a forget asked for as `user_id` removes: the identity
    IDENTITY_LINKS treats it as, and then the account itself.

    Resolving alone missed what is stored under the account as given.
    Discord's /schedule add and /workspace enable store under the id that ran
    them, and so does the name _identity records, all before anything
    resolves; and whatever an account said before it was linked stays under
    its own id. A /forget from a linked alt removed its main account's
    schedules, reported success, and left the alt's own running.
    relay_store._mine matches both for the same reason.

    Not the ids of the identities linked TO `user_id`. The link says the alt
    is the main account, not the other way round: the main account is never
    shown what the alt made (/schedule list and /workspace status read the
    id that ran them), and the link is the operator's configuration, which
    can be wrong, while a forget cannot be undone. What the brain keeps for
    an identity linked to this one is kept under this one's id, though, so
    it goes with it: in a chain (c=b, b=a) a forget from b removes the
    memories and conversation c has made since the link, and in a ring
    (a=b, b=a) a forget from a removes b's. The startup check warns about
    both.
    """
    if not user_id:
        return []
    resolved = resolve_identity(user_id)
    return [resolved] if resolved == user_id else [resolved, user_id]


def _sanitise_thread_id(user_id: str) -> str:
    """Thread id for an identity.

    Was the second of four divergent copies of the id-stripping regex; it now
    delegates to the one in fritz_utils. ask_stuff no longer transforms the id
    at all, so neither may this — matching its old alnum-only stripping would
    now MISS the thread it is trying to delete.
    """
    return thread_id_for(user_id) if user_id else ""


# ── Memories + profile (Chroma KV store) ─────────────────────────────────────

def forget_memories(user_id: str) -> int:
    """Drop every memory and profile entry for user_id from the Chroma store.

    THE /forget BUG. This deleted the namespace for the RAW id while
    agent_tools.add_memory wrote to the STRIPPED one (ask_stuff used to strip
    the id before putting it in metadata). For any username containing
    punctuation the two never matched, so /forget memories reported success and
    deleted nothing. The fix was to stop transforming the id at all — both
    sides now use the identity verbatim.

    Waits for no turn, but what one under way would still have remembered is
    dropped (storage.forgetting).
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind. The account as
    # given is forgotten too: see _reached_by.
    identities = _reached_by(user_id)
    if not identities:
        return 0
    # Lazy import: ChromaStore boots embeddings on first construction, and
    # we go through the singleton so the cost is paid once per process.
    from storage import forgetting, get_default_chroma_store
    try:
        store = get_default_chroma_store()
        removed = 0
        for identity in identities:
            with forgetting(str(identity)):
                removed += store.delete_namespace((str(identity),))
        return removed
    except Exception as e:
        raise _failed("forget_memories", ", ".join(identities), e) from e


def export_memories(user_id: str) -> list[dict]:
    """Return every memory + profile entry for user_id, ready to JSON-serialise.

    Had the same raw/stripped mismatch as forget_memories, which is why the
    admin panel's per-user memory counts read 0 for punctuated names.
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    user_id = resolve_identity(user_id) if user_id else user_id
    if not user_id:
        return []
    from storage import get_default_chroma_store
    try:
        return get_default_chroma_store().export_namespace((str(user_id),))
    except Exception as e:
        raise _failed("export_memories", user_id, e) from e


# ── Conversation checkpoints (LangGraph SqliteSaver) ─────────────────────────

def _sweep_where(thread_id: str) -> tuple[str, tuple]:
    """SQL matching a thread and every per-channel thread under it.

    A literal prefix comparison, not LIKE. LIKE needed its `_` and `%`
    escaped, since identities contain `_`, and even escaped it was
    case-insensitive: SQLite's LIKE folds ASCII case. Web identities keep
    theirs, so `web-alice` and `web-Alice` are different people, and with
    THREADS_PER_CHANNEL on, forgetting one swept the other's conversation too.
    `substr(...) = ?` compares exactly, under SQLite's default BINARY collation.
    """
    prefix = thread_id + "#"
    return ("thread_id = ? OR substr(thread_id, 1, ?) = ?",
            (thread_id, len(prefix), prefix))


@contextlib.contextmanager
def _chat_db():
    """The database the conversations are in, for one piece of work: kept
    whole if it goes well, undone if not, and closed."""
    with contextlib.closing(sqlite3.connect(CHAT_DB_NAME)) as conn, conn:
        yield conn


def _tables(conn: sqlite3.Connection) -> list[str]:
    """Those of the checkpointer's tables there are: none on a fresh
    deployment, where "nothing stored" is the honest answer. Asked for, and
    not told from an error: SQLite's OperationalError is a missing table, and
    also a locked file, a full disk and one that can't be written, and each of
    those was reported as a conversation cleared."""
    return [name for (name,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('checkpoints', 'writes')")]


def forget_conversation(user_id: str, thread_id: str | None = None) -> int:
    """Drop the LangGraph SqliteSaver state for a thread.

    Defaults to the thread derived from user_id. With THREADS_PER_CHANNEL on,
    one identity owns several threads — `<identity>` plus `<identity>#<channel>`
    for every channel they have spoken in — so the identity form clears the
    whole set. Pass thread_id explicitly to target exactly one, which is what
    /chat's "New conversation" does so it cannot clear the Discord history
    instead of the one the user is looking at.

    The `#` in the suffix is what makes the sweep safe: the prefix `discord-1#`
    cannot match `discord-10#general`, because the character after `discord-1`
    must be `#`. See _sweep_where for why the match is exact and
    case-sensitive.

    Returns the total number of rows removed across the checkpoints + writes
    tables. Next message starts a fresh conversation.

    Waits for any turn in flight on those threads first. A turn loads the
    whole conversation when it starts and commits all of it back when it
    ends, so a delete that landed in between was undone a moment later: the
    forget reported success and the conversation returned. Every caller gets
    this, because every caller comes through here: Discord's /forget
    conversation and /forget all, the admin panel's forget-user, and the web
    chat's "Burn the correspondence". A turn someone cancelled ends within a
    token. One nobody cancelled, such as a Discord reply still being written,
    is waited for, and the forget answers when it has finished.
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind. Swept for the
    # account as given too: see _reached_by.
    identities = _reached_by(user_id)
    user_id = identities[0] if identities else user_id
    if not user_id and not thread_id:
        return 0
    if thread_id:
        # Used verbatim. It used to be re-stripped here, which was a fourth
        # place an id could be quietly altered — and a strip that removes one
        # character turns "delete this thread" into "delete nothing", or worse
        # "delete a different thread". The SQL is parameterised, so passing it
        # through is safe; a malformed thread id now matches zero rows, which
        # is visible, rather than silently retargeting.
        targets = [(thread_id, False, "thread_id = ?", (thread_id,))]
    else:
        targets = [(t, True, *_sweep_where(t))
                   for t in map(_sanitise_thread_id, identities) if t]
    if not targets:
        return 0
    # The desk widget's copy of the last desk exchange goes too (plan 14 PR
    # 14): with each identity's whole conversation, or with its desk thread.
    if thread_id:
        desks = [thread_id[: -len("#desktop")]] if thread_id.endswith("#desktop") else []
    else:
        desks = identities
    try:
        # Every gate at once, in one sorted list, so two forgets whose lists
        # overlap still take them in the same order (see _no_turn_in_flight).
        threads = sorted({t for target in targets for t in _threads_to_forget(*target)})
        with _no_turn_in_flight(threads):
            if desks:
                import widgets
                for desk in desks:
                    widgets.forget(desk)
            if not thread_id:
                # The /gw2 command kept for their next chat turn goes with
                # the whole conversation (gw2_tools.note_asked).
                import gw2_tools
                for identity in identities:
                    gw2_tools.forget_asked(identity)
            # And what he made of the owner's docs, a day at most: all of it,
            # or what he told of in the one conversation.
            import google_docs
            for identity in identities or [""]:
                google_docs.forget(identity, thread_id)
            with traces.left_in(CHAT_DB_NAME), _chat_db() as conn:
                conn.execute("PRAGMA secure_delete = ON")
                removed = 0
                for table in _tables(conn):
                    for _thread, _sweep, where, params in targets:
                        removed += conn.execute(f"DELETE FROM {table} WHERE {where}", params).rowcount
                return removed
    except Exception as e:
        raise _failed("forget_conversation", ", ".join(identities) or user_id, e) from e


def _threads_to_forget(thread_id: str, sweep_channels: bool, where: str, params: tuple) -> list[str]:
    """Every thread the delete will touch, plus any with a turn running on it.

    The second half matters for a thread with no checkpoint yet, whose turn
    began before the forget: it would commit the conversation's first
    exchange after the delete. The match is the same as the SQL's: the thread
    itself, and with a sweep anything under "<thread>#".
    """
    threads = {thread_id}
    if sweep_channels:
        with _chat_db() as conn:
            for table in _tables(conn):
                threads.update(row[0] for row in conn.execute(
                    f"SELECT DISTINCT thread_id FROM {table} WHERE {where}", params))
        threads.update(t for t in _brain_threads_in_flight() if t.startswith(thread_id + "#"))
    return sorted(threads)


def _brain_threads_in_flight() -> list[str]:
    import mister_fritz        # imported at call time: it is the whole brain
    return mister_fritz.threads_in_flight()


def _no_turn_in_flight(threads: list[str]) -> ExitStack:
    """Hold the turn gate of every one of `threads` until the delete is done.

    Taken in sorted order, so two forgets over overlapping threads cannot each
    hold a gate the other is waiting for. A turn holds only its own gate, so
    it cannot be part of a cycle either.
    """
    import mister_fritz
    stack = ExitStack()
    try:
        for t in threads:
            stack.enter_context(mister_fritz.one_turn_at_a_time(t, may_wait=True))
    except BaseException:
        stack.close()
        raise
    return stack


def count_conversation_checkpoints(user_id: str) -> int:
    """Return the number of checkpoint rows for user_id. Used by /export."""
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    user_id = resolve_identity(user_id) if user_id else user_id
    if not user_id:
        return 0
    thread_id = _sanitise_thread_id(user_id)
    if not thread_id:
        return 0
    try:
        with _chat_db() as conn:
            # The same sweep as forget_conversation, so /export's count
            # matches what /forget conversation would actually remove, for
            # the identity this resolves to. For a linked account /forget
            # also sweeps the account's own threads (_reached_by), and this
            # does not count those.
            where, params = _sweep_where(thread_id)
            if "checkpoints" not in _tables(conn):
                return 0
            (count,) = conn.execute(
                f"SELECT COUNT(*) FROM checkpoints WHERE {where}", params,
            ).fetchone()
            return count
    except Exception as e:
        raise _failed("count_conversation_checkpoints", user_id, e) from e


# ── Schedules (APScheduler-backed) ───────────────────────────────────────────

def forget_schedules(user_id: str, schedule_manager: Any) -> int:
    """Bulk-delete every schedule belonging to user_id.

    Including those kept under the account as given, which is where
    Discord's /schedule add puts them: see _reached_by.
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    identities = _reached_by(user_id)
    if not identities or schedule_manager is None:
        return 0
    try:
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return sum(schedule_manager.remove_all_for_user(identity) for identity in identities)
    except Exception as e:
        raise _failed("forget_schedules", ", ".join(identities), e) from e


def export_schedules(user_id: str, schedule_manager: Any) -> list[dict]:
    """Return user's schedules in a JSON-friendly shape."""
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    user_id = resolve_identity(user_id) if user_id else user_id
    if not user_id or schedule_manager is None:
        return []
    try:
        return schedule_manager.list_schedules(user_id)
    except Exception as e:
        raise _failed("export_schedules", user_id, e) from e


# ── Workspace registration ──────────────────────────────────────────────────

def forget_workspace(user_id: str) -> bool:
    """Drop the user's workspace registration. Files on disk are kept.

    Including the one kept under the account as given, which is where
    Discord's /workspace enable puts it: see _reached_by.
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    identities = _reached_by(user_id)
    if not identities:
        return False
    import workspace_store
    try:
        # A list, not any() over a generator: every one is removed, not
        # only those up to the first that had a row.
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return any([workspace_store.remove(identity) for identity in identities])
    except Exception as e:
        raise _failed("forget_workspace", ", ".join(identities), e) from e


def forget_pictures(user_id: str) -> int:
    """Delete the pictures this person sent him in the web chat: each goes
    once its turn is over (uploads), so what there is waits for a message.

    The folder is named after the account as it signed in: see _reached_by.
    """
    import uploads
    try:
        return sum(uploads.forget(identity) for identity in _reached_by(user_id))
    except Exception as e:
        raise _failed("forget_pictures", user_id, e) from e


def forget_games(user_id: str) -> bool:
    """Throw away their deck of cards (cards.py), what they tried at the day's
    lock (daily_lock.py) and what they said at a table that is still laid
    (tables.py): those of the account given, too. See _reached_by."""
    identities = _reached_by(user_id)
    if not identities:
        return False
    import cards
    import daily_lock
    import tables
    try:
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return any([game.forget(identity) for game in (cards, daily_lock, tables) for identity in identities])
    except Exception as e:
        raise _failed("forget_games", ", ".join(identities), e) from e


def export_games(user_id: str) -> dict:
    """What forget_games would throw away."""
    import cards
    import daily_lock
    import tables
    try:
        identities = _reached_by(user_id)
        return {"decks": [deck for deck in map(cards.export, identities) if deck],
                "locks": [lock for identity in identities for lock in daily_lock.export(identity)],
                "tables": [table for identity in identities for table in tables.export(identity)]}
    except Exception as e:
        raise _failed("export_games", user_id, e) from e


def forget_films(user_id: str) -> bool:
    """Take them off every server's list of who may ask for films
    (plex_guests), and off that of whom he calls to one (film_nights). An
    account is named itself: see _reached_by."""
    identities = _reached_by(user_id)
    if not identities:
        return False
    import film_nights
    import plex_guests
    try:
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return any([forget(identity) for identity in identities for forget in (plex_guests.forget, film_nights.forget)])
    except Exception as e:
        raise _failed("forget_films", ", ".join(identities), e) from e


def export_films(user_id: str) -> dict:
    """The servers in which they are on that list, and those with a film they
    show or are to be called to."""
    import film_nights
    import plex_guests
    try:
        return {name: sorted({guild for identity in _reached_by(user_id) for guild in of(identity)})
                for name, of in (("may_ask_in_servers", plex_guests.export), ("film_night_in_servers", film_nights.export))}
    except Exception as e:
        raise _failed("export_films", user_id, e) from e


def get_workspace_for_export(user_id: str) -> Optional[str]:
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    user_id = resolve_identity(user_id) if user_id else user_id
    if not user_id:
        return None
    import workspace_store
    try:
        return workspace_store.get(user_id)
    except Exception as e:
        raise _failed("get_workspace_for_export", user_id, e) from e


# ── Aggregates ───────────────────────────────────────────────────────────────

def forget_relay(user_id: str) -> int:
    """Forget every relayed message this person sent or received.

    Messages still inside the rate window are scrubbed rather than deleted,
    so forgetting cannot reset a cap; see relay_store.forget_relay. Blocks are
    left alone in both directions (DECISIONS #22): those placed
    against this person are other people's, and those they placed are dropped
    only by /relay forget-blocks, so /forget all never re-arms a harasser.
    """
    # NOT resolved here, unlike its siblings: relay_store resolves exactly
    # once, as it did when the rows were written, and also matches the
    # account as given. Resolving here as well followed a second hop under
    # chained IDENTITY_LINKS (A->B, B->C) and acted on C's relays instead of
    # B's — A's own messages untouched and someone else's gone.
    if not user_id:
        return 0
    import relay_store
    try:
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return relay_store.forget_relay(user_id)
    except Exception as e:
        raise _failed("forget_relay", user_id, e) from e


def export_relay(user_id: str) -> dict:
    """This person's relayed messages, both ways, and the blocks they placed."""
    # NOT resolved here: relay_store resolves once; see forget_relay.
    empty = {"sent": [], "received": [], "blocks": []}
    if not user_id:
        return empty
    import relay_store
    try:
        return relay_store.export_relay(user_id)
    except Exception as e:
        raise _failed("export_relay", user_id, e) from e
        return empty


def forget_gw2(user_id: str, report: dict | None = None) -> bool:
    """Forget this person's Guild Wars 2 key, if Fritz holds one, and the goal
    saved beside it (plans/16, L5). True only when a key went.

    Touches nothing, the tables included, when GW2 has never been used. It
    does not revoke the key: only account.arena.net/applications does. A
    `report` gets gw2_key_trace=True when a reader kept a trace of the key in
    the database files for now, which the person is then told, as /gw2
    forget tells them.
    """
    # NOT resolved here: gw2_store resolves exactly once and also matches the
    # id as typed, as relay_store does; see forget_relay.
    if not user_id:
        return False
    import gw2_store
    try:
        done = gw2_store.forget(user_id)
    except Exception as e:
        raise _failed("forget_gw2", user_id, e) from e
    if report is not None and done.dropped and not done.wal_clean:
        report["gw2_key_trace"] = True
    return done.dropped


def export_gw2(user_id: str) -> dict:
    """What Fritz holds about this person's Guild Wars 2 key, never the key,
    and the goal saved beside it."""
    # NOT resolved here: gw2_store resolves once; see forget_gw2.
    empty = {"registered": False, "keys": [], "goals": []}
    if not user_id:
        return empty
    import gw2_store
    try:
        return gw2_store.export(user_id)
    except Exception as e:
        raise _failed("export_gw2", user_id, e) from e


def forget_all(user_id: str, schedule_manager: Any = None) -> dict:
    """Run every forget_* op and report counts back.

    Still best-effort — one store refusing does not abort the others — but a
    refusal is now named in `failed` instead of being counted as zero. The
    neutral value is kept beside it so the report stays renderable; what stops
    that zero being read as "there was nothing there" is `failed`.
    """
    # NOT resolved here. Every operation below resolves at its own entry
    # point, so resolving here as well was a second hop through
    # IDENTITY_LINKS: under chained links (A->B, B->C), /forget all from A
    # deleted C's memories, conversation, schedules and workspace.
    operations = (
        # Before the conversation, which waits for a turn under way: another
        # that began in between would be given them, and its answer stands in
        # the new conversation. And after it: that turn still had the old
        # conversation, and what it would remember of it goes as well.
        ("memories", 0, lambda: forget_memories(user_id)),
        ("conversation_rows", 0, lambda: forget_conversation(user_id)),
        ("memories", 0, lambda: result["memories"] + forget_memories(user_id)),
        ("schedules", 0, lambda: forget_schedules(user_id, schedule_manager)),
        ("workspace_dropped", False, lambda: forget_workspace(user_id)),
        # The display-name alias is personal data too — leaving it behind would
        # mean "forget me" still knows what you are called.
        ("alias_dropped", False, lambda: forget_alias(user_id)),
        # Messages this person sent or received through the relay. NOT their
        # relay blocks: see forget_relay.
        ("relays", 0, lambda: forget_relay(user_id)),
        ("pictures", 0, lambda: forget_pictures(user_id)),
        ("games_dropped", False, lambda: forget_games(user_id)),
        ("films_dropped", False, lambda: forget_films(user_id)),
        # True only when a key was deleted: the report and the warning name
        # Guild Wars 2 only to somebody who registered a key.
        ("gw2_key_dropped", False, lambda: forget_gw2(user_id, result)),
    )
    result: dict = {}
    failed: dict[str, str] = {}
    for key, neutral, operation in operations:
        try:
            result[key] = operation()
            failed.pop(key, None)       # it did, the second time
        except PrivacyOperationFailed as e:
            result.setdefault(key, neutral)
            failed[key] = e.operation
    result["failed"] = list(failed.values())
    return result


def forget_alias(user_id: str) -> bool:
    """Drop the identity → display-name mapping.

    Including the name recorded under the account as given, which is where
    every Discord slash command records it: see _reached_by.
    """
    # Resolved HERE, at the entry point. It used to happen inside two of
    # these functions and nowhere else, so an IDENTITY_LINKS alias was
    # honoured when forgetting memories but ignored when forgetting the
    # conversation, schedules or workspace — a /forget that reported
    # success while leaving most of the person behind.
    identities = _reached_by(user_id)
    if not identities:
        return False
    import identity_store
    try:
        # A list, as in forget_workspace: every name goes.
        with traces.left_in(fritz_utils.SCHEDULE_DB):
            return any([identity_store.forget(identity) for identity in identities])
    except Exception as e:
        raise _failed("forget_alias", ", ".join(identities), e) from e


def export_user_data(user_id: str, schedule_manager: Any = None) -> dict:
    """Return a JSON-serialisable snapshot of everything we have on this user.

    `failed` lists any section that could not be read. It is empty on a
    complete export, and a caller that ignores it is telling somebody that a
    section they hold is absent.
    """
    # NOT resolved here. Every operation below resolves at its own entry
    # point, so resolving here as well was a second hop through
    # IDENTITY_LINKS: under chained links (A->B, B->C), /forget all from A
    # deleted C's memories, conversation, schedules and workspace.
    resolved = resolve_identity(user_id) if user_id else user_id
    import identity_store
    sections = (
        ("memories", [], lambda: export_memories(user_id)),
        ("schedules", [], lambda: export_schedules(user_id, schedule_manager)),
        ("conversation_checkpoint_count", 0,
         lambda: count_conversation_checkpoints(user_id)),
        ("workspace_path", None, lambda: get_workspace_for_export(user_id)),
        ("relays", {}, lambda: export_relay(user_id)),
        ("games", {}, lambda: export_games(user_id)),
        ("films", {}, lambda: export_films(user_id)),
        ("gw2", {"registered": False, "keys": [], "goals": []}, lambda: export_gw2(user_id)),
    )
    data: dict = {
        "user_id": resolved,
        "display_name": identity_store.display_name(resolved, default=""),
    }
    failed: list[str] = []
    for key, neutral, section in sections:
        try:
            data[key] = section()
        except PrivacyOperationFailed as e:
            # An export that quietly omits a section is worse than a partial
            # one that says which section is missing: somebody checking what
            # is held about them would conclude it is not held.
            data[key] = neutral
            failed.append(e.operation)
    data["failed"] = failed
    return data
