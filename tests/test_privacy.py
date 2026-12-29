"""
Tests for the /forget and /export deletion + export helpers in privacy.py.

We exercise each forget_* function with mocked back-end stores so the tests
don't require a live Chroma or an APScheduler instance.
"""
import contextlib
import importlib
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import fritz_utils

# ddgs (kept out of the import chain so privacy → fritz_utils stays fast) is
# stubbed in tests/conftest.py before any test module is collected.


class TestSanitiseThreadId(unittest.TestCase):
    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_canonical_ids_pass_through_untouched(self):
        # It used to strip to alphanumerics, matching what ask_stuff did. Now
        # ask_stuff does nothing to the id, so stripping here would MISS the
        # thread this is trying to delete — the same class of write/delete
        # divergence that broke /forget memories.
        self.assertEqual(self.privacy._sanitise_thread_id("discord-1234"), "discord-1234")
        self.assertEqual(self.privacy._sanitise_thread_id("web-alice_smith"), "web-alice_smith")

    def test_empty_input_returns_empty(self):
        self.assertEqual(self.privacy._sanitise_thread_id(""), "")
        self.assertEqual(self.privacy._sanitise_thread_id(None), "")


class TestForgetMemories(unittest.TestCase):
    def setUp(self):
        import privacy
        import storage
        importlib.reload(privacy)
        # Phase 13: the Chroma client is a process-wide singleton — reset
        # between tests so each one gets a clean ChromaStore() call.
        storage.reset_default_chroma_store_for_tests()
        self.privacy = privacy
        self.storage = storage

    def tearDown(self):
        self.storage.reset_default_chroma_store_for_tests()

    def test_delegates_to_chroma_store(self):
        fake_store = MagicMock()
        fake_store.delete_namespace.return_value = 7
        with patch("storage.ChromaStore", return_value=fake_store):
            result = self.privacy.forget_memories("alice")
        self.assertEqual(result, 7)
        fake_store.delete_namespace.assert_called_once_with(("alice",))

    def test_empty_user_returns_zero_without_touching_store(self):
        with patch("storage.ChromaStore") as ctor:
            result = self.privacy.forget_memories("")
        self.assertEqual(result, 0)
        ctor.assert_not_called()

    def test_a_store_failure_raises_rather_than_counting_zero(self):
        """It used to return 0, which is what an empty store returns too — so
        /forget memories answered "Removed 0 memory entry(ies)." to somebody
        whose memories were all still there."""
        with patch("storage.ChromaStore", side_effect=RuntimeError("boom")):
            with self.assertRaises(self.privacy.PrivacyOperationFailed) as caught:
                self.privacy.forget_memories("alice")
        self.assertEqual(caught.exception.operation, "forget_memories")
        self.assertIn("boom", str(caught.exception))


class TestForgetMemoriesPunctuatedId(unittest.TestCase):
    """THE /forget BUG, pinned.

    forget_memories deleted the namespace for the RAW id while
    agent_tools.add_memory wrote to a STRIPPED one, because ask_stuff stripped
    the id before putting it in metadata. For any id containing punctuation the
    two never matched: /forget memories reported success and deleted nothing.
    """

    def setUp(self):
        import privacy
        import storage
        importlib.reload(privacy)
        storage.reset_default_chroma_store_for_tests()
        self.privacy = privacy
        self.storage = storage

    def tearDown(self):
        self.storage.reset_default_chroma_store_for_tests()

    def _namespace_used_by(self, fn, user_id):
        # The store is a process-wide singleton, so a second call in the same
        # test would reuse the first fake and record nothing.
        self.storage.reset_default_chroma_store_for_tests()
        fake_store = MagicMock()
        fake_store.delete_namespace.return_value = 1
        fake_store.export_namespace.return_value = []
        with patch("storage.ChromaStore", return_value=fake_store):
            fn(user_id)
        call = (fake_store.delete_namespace.call_args
                or fake_store.export_namespace.call_args)
        self.assertIsNotNone(call, "neither namespace method was called")
        return call.args[0]

    def test_delete_uses_the_id_verbatim(self):
        # Byte-identical to what agent_tools.add_memory would have written,
        # which is `(str(user_id),)` with the id straight out of metadata.
        uid = "web-alice_smith"
        self.assertEqual(
            self._namespace_used_by(self.privacy.forget_memories, uid), (uid,))

    def test_export_uses_the_same_namespace_as_delete(self):
        # The read path had the identical mismatch, which is why the admin
        # panel's per-user memory counts read 0 for punctuated names.
        uid = "web-alice_smith"
        self.assertEqual(
            self._namespace_used_by(self.privacy.export_memories, uid),
            self._namespace_used_by(self.privacy.forget_memories, uid),
        )

    def test_write_and_delete_use_byte_identical_namespaces(self):
        """The invariant the bug violated, asserted directly.

        agent_tools.add_memory is the write path; privacy.forget_memories is
        the delete path. If these two tuples are not identical, /forget reports
        a cheerful success and removes nothing.
        """
        import agent_tools
        uid = "web-alice_smith-42"

        write_store = MagicMock()
        with patch.object(agent_tools, "_get_chroma_store", return_value=write_store):
            agent_tools.add_memory(uid, "likes_pie", "Alice likes pie")
        written_ns = write_store.put.call_args.args[0]

        deleted_ns = self._namespace_used_by(self.privacy.forget_memories, uid)
        self.assertEqual(written_ns, deleted_ns)

    def test_a_linked_identity_is_resolved_before_deleting(self):
        # IDENTITY_LINKS folds web-alice into discord-1, so her memories live
        # under discord-1 and that is what must be deleted — first. Then
        # web-alice's own, which holds whatever she said before the link
        # (TestAForgetReachesTheAccountThatAsked).
        import fritz_utils
        self.storage.reset_default_chroma_store_for_tests()
        store = MagicMock()
        store.delete_namespace.return_value = 1
        with patch.object(fritz_utils, "IDENTITY_LINKS", {"web-alice": "discord-1"}), \
             patch("storage.ChromaStore", return_value=store):
            self.privacy.forget_memories("web-alice")
        self.assertEqual([c.args[0] for c in store.delete_namespace.call_args_list],
                         [("discord-1",), ("web-alice",)])


class TestForgetConversation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "chat.db"
        # Build the minimal SqliteSaver schema by hand.
        with sqlite3.connect(self.db_path) as c:
            c.execute("CREATE TABLE checkpoints (thread_id TEXT, blob TEXT)")
            c.execute("CREATE TABLE writes (thread_id TEXT, blob TEXT)")
            c.executemany(
                "INSERT INTO checkpoints VALUES (?, ?)",
                [("alice", "a"), ("alice", "b"), ("bob", "c")],
            )
            c.executemany(
                "INSERT INTO writes VALUES (?, ?)",
                [("alice", "w1"), ("bob", "w2")],
            )
            c.commit()

        import fritz_utils
        self._patcher = patch.object(fritz_utils, "CHAT_DB_NAME", str(self.db_path))
        self._patcher.start()
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def tearDown(self):
        self._patcher.stop()

    def test_deletes_users_checkpoints_and_writes(self):
        count = self.privacy.forget_conversation("alice")
        # 2 checkpoint rows + 1 writes row = 3 total
        self.assertEqual(count, 3)
        with sqlite3.connect(self.db_path) as c:
            alice_remaining = c.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = 'alice'"
            ).fetchone()[0]
            bob_remaining = c.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = 'bob'"
            ).fetchone()[0]
        self.assertEqual(alice_remaining, 0)
        self.assertEqual(bob_remaining, 1)  # Other users untouched.

    def test_the_desk_widgets_last_exchange_and_note_go_with_it(self):
        """Plan 14 PR 14 and PR 13: with the identity's whole conversation, or
        its desk thread; not with another thread of it."""
        import widgets
        for kept in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES):
            self.addCleanup(kept.clear)
        for forget, gone in ((lambda: self.privacy.forget_conversation("alice"), True),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="alice#desktop"), True),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="alice#web"), False)):
            for who in ("alice", "bob"):
                for answer in ("before", "a\nline by line"):
                    widgets.record_exchange(who, "q", answer, None)
                widgets.leave_note(who, "n")
            forget()
            alices = widgets.desk_payload("alice")
            self.assertEqual([not said for said in (alices.last, alices.whole, alices.earlier)], [gone] * 3)
            self.assertEqual(widgets.desk_payload("alice").note is None, gone)
            bobs = widgets.desk_payload("bob")
            self.assertTrue(bobs.last and bobs.whole and bobs.earlier, "another's is kept")
            self.assertIsNotNone(widgets.desk_payload("bob").note, "another's is kept")

    def test_the_gw2_command_kept_for_their_chat_goes_with_it(self):
        """gw2_tools.note_asked: with the identity's whole conversation, not
        with one thread of it (a desk or web thread starting afresh)."""
        import gw2_tools
        self.addCleanup(gw2_tools._LAST_ASKED.clear)
        for forget, gone in ((lambda: self.privacy.forget_conversation("alice"), True),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="alice#desktop"), False),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="web-alice"), False)):
            for who in ("alice", "bob"):
                gw2_tools.note_asked(who, "/gw2 legendary", "Twilight")
            forget()
            self.assertEqual(gw2_tools.take_asked("alice") is None, gone)
            self.assertIsNotNone(gw2_tools.take_asked("bob"), "another's is kept")

    def test_returns_zero_when_no_rows_match(self):
        count = self.privacy.forget_conversation("nobody")
        self.assertEqual(count, 0)

    def test_explicit_thread_id_targets_that_thread_only(self):
        # The web chat lives on "web-alice"; clearing it must not touch the
        # Discord thread "alice".
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO checkpoints VALUES ('web-alice', 'x')")
            c.execute("INSERT INTO writes VALUES ('web-alice', 'wx')")
            c.commit()

        count = self.privacy.forget_conversation("alice", thread_id="web-alice")
        self.assertEqual(count, 2)
        with sqlite3.connect(self.db_path) as c:
            web_left = c.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = 'web-alice'"
            ).fetchone()[0]
            discord_left = c.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = 'alice'"
            ).fetchone()[0]
        self.assertEqual(web_left, 0)
        self.assertEqual(discord_left, 2)  # Discord thread untouched.

    def test_explicit_thread_id_keeps_dash_and_underscore(self):
        # _sanitise_thread_id strips these; an explicit thread id must not be
        # put through it, or "web-alice" would collapse to "webalice".
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO checkpoints VALUES ('web-a_b', 'y')")
            c.commit()
        self.assertEqual(self.privacy.forget_conversation("a_b", thread_id="web-a_b"), 1)

    def test_thread_id_alone_is_enough(self):
        self.assertEqual(
            self.privacy.forget_conversation("", thread_id="alice"), 3,
        )

    def test_count_conversation_checkpoints(self):
        self.assertEqual(self.privacy.count_conversation_checkpoints("alice"), 2)
        self.assertEqual(self.privacy.count_conversation_checkpoints("bob"), 1)
        self.assertEqual(self.privacy.count_conversation_checkpoints("nobody"), 0)

    def test_missing_tables_handled_gracefully(self):
        # Drop the tables and confirm we get 0 instead of an exception.
        with sqlite3.connect(self.db_path) as c:
            c.execute("DROP TABLE checkpoints")
            c.execute("DROP TABLE writes")
            c.commit()
        self.assertEqual(self.privacy.forget_conversation("alice"), 0)


class TestForgetConversationPerChannel(unittest.TestCase):
    """With THREADS_PER_CHANNEL on, one identity owns several threads. Clearing
    the identity must sweep all of them — and only them."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "chat.db"
        with sqlite3.connect(self.db_path) as c:
            c.execute("CREATE TABLE checkpoints (thread_id TEXT, blob TEXT)")
            c.execute("CREATE TABLE writes (thread_id TEXT, blob TEXT)")
            c.executemany(
                "INSERT INTO checkpoints VALUES (?, ?)",
                [
                    ("discord-1", "identity-thread"),
                    ("discord-1#111", "general"),
                    ("discord-1#222", "dms"),
                    # The trap: a sibling whose id has `discord-1` as a string
                    # prefix. A naive LIKE 'discord-1%' would swallow it.
                    ("discord-10", "someone-else"),
                    ("discord-10#111", "someone-else-in-general"),
                ],
            )
            c.execute("INSERT INTO writes VALUES (?, ?)", ("discord-1#111", "w"))
            c.commit()

        import fritz_utils
        self._patcher = patch.object(fritz_utils, "CHAT_DB_NAME", str(self.db_path))
        self._patcher.start()
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def tearDown(self):
        self._patcher.stop()

    def _remaining(self):
        with sqlite3.connect(self.db_path) as c:
            return sorted(r[0] for r in c.execute("SELECT thread_id FROM checkpoints"))

    def test_sweeps_every_channel_thread_for_the_identity(self):
        removed = self.privacy.forget_conversation("discord-1")
        self.assertEqual(removed, 4)      # 3 checkpoints + 1 writes row
        self.assertEqual(self._remaining(), ["discord-10", "discord-10#111"])

    def test_does_not_touch_a_prefix_sharing_sibling(self):
        self.privacy.forget_conversation("discord-1")
        self.assertIn("discord-10", self._remaining())

    def test_an_explicit_thread_id_targets_exactly_one(self):
        # What /chat's "New conversation" does — it must not clear the user's
        # other surfaces.
        removed = self.privacy.forget_conversation("discord-1", thread_id="discord-1#111")
        self.assertEqual(removed, 2)      # 1 checkpoint + 1 writes row
        self.assertEqual(
            self._remaining(),
            ["discord-1", "discord-1#222", "discord-10", "discord-10#111"],
        )

    def test_like_wildcards_in_an_identity_are_escaped(self):
        # `_` is legal in an identity and means "any character" to LIKE.
        with sqlite3.connect(self.db_path) as c:
            c.executemany(
                "INSERT INTO checkpoints VALUES (?, ?)",
                [("web-a_b#1", "mine"), ("web-aXb#1", "not mine")],
            )
            c.commit()
        self.privacy.forget_conversation("web-a_b")
        self.assertIn("web-aXb#1", self._remaining())

    def test_the_sweep_is_case_sensitive(self):
        """Web identities keep their case, so these are two people. SQLite's
        LIKE folds ASCII case, and the old sweep deleted both."""
        with sqlite3.connect(self.db_path) as c:
            c.executemany(
                "INSERT INTO checkpoints VALUES (?, ?)",
                [("web-alice#web", "mine"), ("web-Alice#web", "someone else's")],
            )
            c.commit()
        self.assertEqual(self.privacy.count_conversation_checkpoints("web-alice"), 1)
        self.assertEqual(self.privacy.forget_conversation("web-alice"), 1)
        self.assertIn("web-Alice#web", self._remaining())
        self.assertNotIn("web-alice#web", self._remaining())

    def test_count_matches_what_forget_would_remove(self):
        # /export reported a count from a narrower predicate than /forget used,
        # so the two disagreed about how much history existed.
        count = self.privacy.count_conversation_checkpoints("discord-1")
        self.assertEqual(count, 3)


class TestForgetSchedules(unittest.TestCase):
    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_delegates_to_schedule_manager(self):
        manager = MagicMock()
        manager.remove_all_for_user.return_value = 4
        result = self.privacy.forget_schedules("alice", manager)
        self.assertEqual(result, 4)
        manager.remove_all_for_user.assert_called_once_with("alice")

    def test_no_manager_returns_zero(self):
        self.assertEqual(self.privacy.forget_schedules("alice", None), 0)


class TestForgetWorkspace(unittest.TestCase):
    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_delegates_to_workspace_store(self):
        with patch("workspace_store.remove", return_value=True) as remove_mock:
            result = self.privacy.forget_workspace("alice")
        self.assertTrue(result)
        remove_mock.assert_called_once_with("alice")


class TestForgetAll(unittest.TestCase):
    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_runs_every_sub_op_and_returns_counts(self):
        manager = MagicMock()
        manager.remove_all_for_user.return_value = 3

        with patch.object(self.privacy, "forget_memories", side_effect=[7, 3]), \
             patch.object(self.privacy, "forget_conversation", return_value=5), \
             patch.object(self.privacy, "forget_workspace", return_value=True), \
             patch.object(self.privacy, "forget_alias", return_value=True), \
             patch.object(self.privacy, "forget_relay", return_value=4), \
             patch.object(self.privacy, "forget_games", return_value=True), \
             patch.object(self.privacy, "forget_films", return_value=True), \
             patch.object(self.privacy, "forget_gw2", return_value=True):
            result = self.privacy.forget_all("alice", manager)

        self.assertEqual(result, {
            "memories": 10,
            "conversation_rows": 5,
            "schedules": 3,
            "workspace_dropped": True,
            # Empty because every store answered. A refusal lands here by
            # operation name instead of being counted as zero.
            "failed": [],
            # The display name is personal data too — "forget me" that leaves
            # behind what you are called has not forgotten you.
            "alias_dropped": True,
            # Relayed messages, both directions. The whole dict is asserted on
            # purpose: a new store that forget_all forgets to report is the
            # exact under-report alias_dropped already was.
            "relays": 4,
            # The web chat's, which wait for a message: none here.
            "pictures": 0,
            "games_dropped": True,
            "films_dropped": True,
            # A Guild Wars 2 key: True only when one was deleted, so the
            # report names GW2 to nobody who never registered one.
            "gw2_key_dropped": True,
        })


class TestExportUserData(unittest.TestCase):
    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_aggregates_everything_into_one_dict(self):
        manager = MagicMock()
        manager.list_schedules.return_value = [{"id": "s1"}]

        with patch.object(self.privacy, "export_memories",
                          return_value=[{"id": "m1"}]), \
             patch.object(self.privacy, "count_conversation_checkpoints",
                          return_value=12), \
             patch.object(self.privacy, "get_workspace_for_export",
                          return_value="/tmp/workspaces/alice"):
            result = self.privacy.export_user_data("alice", manager)

        self.assertEqual(result["user_id"], "alice")
        self.assertEqual(result["memories"], [{"id": "m1"}])
        self.assertEqual(result["schedules"], [{"id": "s1"}])
        self.assertEqual(result["conversation_checkpoint_count"], 12)
        self.assertEqual(result["workspace_path"], "/tmp/workspaces/alice")


class TestAuditLog(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.log_path = self.tmp / "audit.log"
        import observability
        self._patcher = patch.object(observability, "AUDIT_LOG_PATH", str(self.log_path))
        self._patcher.start()
        self.observability = observability

    def tearDown(self):
        self._patcher.stop()

    def test_appends_json_line_per_event(self):
        self.observability.audit_log("forget", user_id="alice", scope="memories", removed=3)
        self.observability.audit_log("export", user_id="alice", bytes=512)
        lines = self.log_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        import json
        first = json.loads(lines[0])
        self.assertEqual(first["event"], "forget")
        self.assertEqual(first["user_id"], "alice")
        self.assertEqual(first["scope"], "memories")
        self.assertEqual(first["removed"], 3)
        self.assertIn("ts", first)

    def test_does_not_raise_on_unwritable_path(self):
        # Should swallow OSError silently — we don't want audit failures to
        # abort the user's deletion.
        with patch.object(self.observability, "AUDIT_LOG_PATH", "/nonexistent_dir/audit.log"):
            self.observability.audit_log("forget", user_id="alice")  # must not raise


class TestIdentityIsResolvedEverywhere(unittest.TestCase):
    """IDENTITY_LINKS was honoured in two of seven operations.

    So a linked alias had its memories forgotten while its conversation,
    schedules and workspace were looked up under the un-resolved id — a
    /forget that reported success and left most of the person behind.
    """

    LINKS = {"web-nick": "discord-1"}

    def setUp(self):
        import privacy
        importlib.reload(privacy)
        self.privacy = privacy

    def test_forget_workspace_resolves_the_alias(self):
        seen = {}
        with patch.dict(fritz_utils.IDENTITY_LINKS, self.LINKS, clear=False):
            import workspace_store
            with patch.object(workspace_store, "remove",
                              side_effect=lambda uid: seen.setdefault("id", uid)):
                self.privacy.forget_workspace("web-nick")
        self.assertEqual(seen["id"], "discord-1")

    def test_forget_schedules_resolves_the_alias(self):
        manager = MagicMock()
        manager.remove_all_for_user.return_value = 0
        with patch.dict(fritz_utils.IDENTITY_LINKS, self.LINKS, clear=False):
            self.privacy.forget_schedules("web-nick", manager)
        # The resolved id, and then the account itself, where Discord's
        # /schedule add stores (TestAForgetReachesTheAccountThatAsked).
        self.assertEqual(manager.remove_all_for_user.call_args_list,
                         [call("discord-1"), call("web-nick")])

    def test_an_unlinked_identity_is_unchanged(self):
        manager = MagicMock()
        manager.remove_all_for_user.return_value = 0
        with patch.dict(fritz_utils.IDENTITY_LINKS, self.LINKS, clear=False):
            self.privacy.forget_schedules("discord-99", manager)
        manager.remove_all_for_user.assert_called_once_with("discord-99")


class PrivacyCase(unittest.TestCase):
    """The reload-per-class pattern the rest of this file uses: privacy.py
    reads CHAT_DB_NAME at import, and conftest sandboxes it. And the one store
    of memories there is in a process may be another test's."""

    def setUp(self):
        import privacy
        import storage
        importlib.reload(privacy)
        storage.reset_default_chroma_store_for_tests()
        self.addCleanup(storage.reset_default_chroma_store_for_tests)
        self.privacy = privacy


class TestNothingStoredIsNotTheSameAsTheStoreFailing(PrivacyCase):
    """Every operation here used to catch Exception and return 0, [] or False.
    Those are precisely the values an empty store returns, so a total failure
    rendered as a clean success — "Removed 0 memory entry(ies)." to somebody
    whose memories were all still there, and an /export that showed a section
    as absent when it could not be read.

    Each one raises now; the aggregates stay best-effort by naming what
    refused.
    """

    OPERATIONS = (
        ("forget_memories", "storage.ChromaStore"),
        ("export_memories", "storage.ChromaStore"),
        ("forget_workspace", "workspace_store.remove"),
        ("get_workspace_for_export", "workspace_store.get"),
        ("forget_alias", "identity_store.forget"),
        ("forget_gw2", "gw2_store.forget"),
        ("export_gw2", "gw2_store.export"),
        ("forget_games", "cards.forget"),
        ("forget_games", "daily_lock.forget"),
        ("export_games", "cards.export"),
        ("export_games", "daily_lock.export"),
        ("forget_films", "plex_guests.forget"),
        ("export_films", "plex_guests.export"),
    )

    def test_each_operation_raises_rather_than_returning_a_neutral_value(self):
        for operation, collaborator in self.OPERATIONS:
            with self.subTest(operation=operation):
                with patch(collaborator, side_effect=RuntimeError("store is down")):
                    with self.assertRaises(self.privacy.PrivacyOperationFailed) as caught:
                        getattr(self.privacy, operation)("discord-1")
                self.assertEqual(caught.exception.operation, operation)

    def test_the_failure_carries_its_cause(self):
        """So a log line or an audit entry can say why, not merely that
        something went wrong."""
        with patch("storage.ChromaStore", side_effect=RuntimeError("chroma is locked")):
            with self.assertRaises(self.privacy.PrivacyOperationFailed) as caught:
                self.privacy.forget_memories("discord-1")
        self.assertIsInstance(caught.exception.cause, RuntimeError)
        self.assertIn("chroma is locked", str(caught.exception))

    def test_an_absent_checkpoint_table_is_still_a_legitimate_zero(self):
        """The one case that must NOT become a failure: a fresh deployment has
        no checkpoint tables, and "nothing stored" is the honest answer."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.privacy, "CHAT_DB_NAME", os.path.join(tmp, "new.db")):
            self.assertEqual(self.privacy.forget_conversation("discord-1"), 0)
            self.assertEqual(self.privacy.count_conversation_checkpoints("discord-1"), 0)
            # One alone of the two: what there is goes.
            with contextlib.closing(sqlite3.connect(self.privacy.CHAT_DB_NAME)) as conn, conn:
                conn.execute("CREATE TABLE writes (thread_id TEXT)")
                conn.execute("INSERT INTO writes VALUES ('discord-1')")
            self.assertEqual(self.privacy.forget_conversation("discord-1"), 1)

    def test_a_broken_checkpoint_database_is_not_a_zero(self):
        for broken in (sqlite3.OperationalError("unable to open database file"), sqlite3.DatabaseError("malformed"),
                       RuntimeError("disk I/O error")):
            with patch.object(self.privacy.sqlite3, "connect", side_effect=broken):
                for operation in ("forget_conversation", "count_conversation_checkpoints"):
                    with self.subTest(operation=operation, broken=broken):
                        with self.assertRaises(self.privacy.PrivacyOperationFailed):
                            getattr(self.privacy, operation)("discord-1")

    def test_a_locked_or_read_only_database_is_not_a_zero(self):
        """Both are sqlite3.OperationalError, as a missing table is, and were
        reported as a conversation cleared."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "chat.db")
            with contextlib.closing(sqlite3.connect(path)) as conn, conn:
                for table in ("checkpoints", "writes"):
                    conn.execute(f"CREATE TABLE {table} (thread_id TEXT)")
                    conn.execute(f"INSERT INTO {table} VALUES ('discord-1')")
            real = sqlite3.connect
            for state in ("locked", "read-only"):
                with self.subTest(state=state), contextlib.closing(real(path)) as other, \
                        patch.object(self.privacy, "CHAT_DB_NAME", path):
                    if state == "locked":
                        other.execute("BEGIN IMMEDIATE")

                    def connect(name):
                        if state == "locked":
                            return real(name, timeout=0.1)
                        return real(f"file:{Path(name).as_posix()}?mode=ro", uri=True)

                    with patch.object(self.privacy.sqlite3, "connect", side_effect=connect), \
                            self.assertRaises(self.privacy.PrivacyOperationFailed):
                        self.privacy.forget_conversation("discord-1")
                    other.rollback()
                    self.assertEqual(other.execute("SELECT COUNT(*) FROM checkpoints").fetchone(), (1,))

    def test_a_name_that_couldnt_be_forgotten_is_said(self):
        import identity_store
        with patch.object(identity_store, "_init_db"), \
                patch.object(identity_store.sqlite3, "connect", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(self.privacy.PrivacyOperationFailed):
                self.privacy.forget_alias("discord-1")

    def test_an_empty_store_still_answers_zero(self):
        """The other half of the contract: 0 must still mean 0, or this has
        only moved the lie."""
        store = MagicMock()
        store.delete_namespace.return_value = 0
        store.export_namespace.return_value = []
        with patch("storage.get_default_chroma_store", return_value=store):
            self.assertEqual(self.privacy.forget_memories("discord-1"), 0)
            self.assertEqual(self.privacy.export_memories("discord-1"), [])


class TestTheAggregatesStayBestEffort(PrivacyCase):
    """One store refusing must not abort the others — somebody asking to be
    forgotten should have everything removable removed — but what stayed has to
    be named."""

    def _raises(self, operation):
        def raise_it(*_args, **_kwargs):
            raise self.privacy.PrivacyOperationFailed(operation, RuntimeError("down"))
        return raise_it

    def test_forget_all_runs_every_store_and_names_the_refusal(self):
        with patch.multiple(self.privacy,
                            forget_memories=self._raises("forget_memories"),
                            forget_conversation=MagicMock(return_value=7),
                            forget_schedules=MagicMock(return_value=2),
                            forget_workspace=MagicMock(return_value=True),
                            forget_alias=MagicMock(return_value=True),
                            forget_relay=MagicMock(return_value=1)):
            result = self.privacy.forget_all("discord-1", MagicMock())
        self.assertEqual(result["failed"], ["forget_memories"])
        self.assertEqual(result["memories"], 0)           # neutral, but labelled
        self.assertEqual(result["conversation_rows"], 7)  # the rest still ran
        self.assertEqual(result["relays"], 1)

    def test_the_memories_go_before_the_conversation_and_after_it(self):
        """Before: a turn that begins once the conversation is gone would be
        given them, and its answer stands in the new one. After: a turn that
        began before still had the old conversation to remember things of."""
        kept, order = {"tea"}, []

        def memories(_user):
            order.append("memories")
            gone = len(kept)
            kept.clear()
            return gone

        def conversation(_user):
            order.append("conversation")
            self.assertEqual(kept, set(), "a turn now would be given them")
            kept.add("what the last turn saved")
            return 7

        others = {name: MagicMock(return_value=0) for name in
                  ("forget_schedules", "forget_workspace", "forget_alias", "forget_relay", "forget_pictures", "forget_gw2")}
        with patch.multiple(self.privacy, forget_memories=memories, forget_conversation=conversation, **others):
            result = self.privacy.forget_all("discord-1", MagicMock())
        self.assertEqual((order, kept), (["memories", "conversation", "memories"], set()))
        self.assertEqual((result["memories"], result["conversation_rows"], result["failed"]), (2, 7, []))

    def test_a_refusal_the_second_try_made_good_is_none(self):
        """And one the second time is, whatever the first removed."""
        refused = self.privacy.PrivacyOperationFailed("forget_memories", RuntimeError("locked"))
        for answers, told in (([refused, 5], (5, [])), ([5, refused], (5, ["forget_memories"])),
                              ([refused, refused], (0, ["forget_memories"]))):
            with self.subTest(answers=answers), patch.object(self.privacy, "forget_memories", side_effect=answers), \
                    patch.object(self.privacy, "forget_conversation", return_value=0):
                result = self.privacy.forget_all("discord-1")
            self.assertEqual((result["memories"], result["failed"]), told)

    def test_every_refusal_is_named_not_only_the_first(self):
        with patch.multiple(self.privacy,
                            forget_memories=self._raises("forget_memories"),
                            forget_conversation=MagicMock(return_value=0),
                            forget_schedules=MagicMock(return_value=0),
                            forget_workspace=MagicMock(return_value=False),
                            forget_alias=self._raises("forget_alias"),
                            forget_relay=MagicMock(return_value=0)):
            result = self.privacy.forget_all("discord-1", None)
        self.assertEqual(result["failed"], ["forget_memories", "forget_alias"])

    def test_export_user_data_names_the_section_it_could_not_read(self):
        with patch.multiple(self.privacy,
                            export_memories=self._raises("export_memories"),
                            export_schedules=MagicMock(return_value=[]),
                            count_conversation_checkpoints=MagicMock(return_value=4),
                            get_workspace_for_export=MagicMock(return_value=None),
                            export_relay=MagicMock(return_value={})):
            data = self.privacy.export_user_data("discord-1", None)
        self.assertEqual(data["failed"], ["export_memories"])
        self.assertEqual(data["memories"], [])
        self.assertEqual(data["conversation_checkpoint_count"], 4)

    def test_a_complete_run_says_nothing_failed(self):
        with patch.multiple(self.privacy,
                            export_memories=MagicMock(return_value=[]),
                            export_schedules=MagicMock(return_value=[]),
                            count_conversation_checkpoints=MagicMock(return_value=0),
                            get_workspace_for_export=MagicMock(return_value=None),
                            export_relay=MagicMock(return_value={})):
            self.assertEqual(self.privacy.export_user_data("discord-1", None)["failed"], [])


class TestGuildWars2(PrivacyCase):
    """plans/15-guild-wars-2.md, G3: forget_gw2 and export_gw2, through the
    real store in a database of the test's own."""

    def setUp(self):
        super().setUp()
        from test_gw2_store import StoreCase
        self.store = StoreCase("save")
        self.store.setUp()
        self.addCleanup(self.store.doCleanups)
        self.others = patch.multiple(
            self.privacy, forget_memories=MagicMock(return_value=0),
            forget_conversation=MagicMock(return_value=0), forget_workspace=MagicMock(return_value=False),
            forget_alias=MagicMock(return_value=False), forget_relay=MagicMock(return_value=0),
            export_memories=MagicMock(return_value=[]), export_schedules=MagicMock(return_value=[]),
            count_conversation_checkpoints=MagicMock(return_value=0),
            get_workspace_for_export=MagicMock(return_value=None), export_relay=MagicMock(return_value={}))
        self.others.start()
        self.addCleanup(self.others.stop)

    def forget_all(self, user_id="discord-1"):
        return self.privacy.forget_all(user_id, MagicMock(remove_all_for_user=MagicMock(return_value=0)))

    def files(self) -> bytes:
        held = b""
        for path in (self.store.db, self.store.db + "-wal"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    held += f.read()
        return held

    def test_forget_all_drops_the_key_from_the_file_and_the_wal(self):
        from test_gw2_store import _ACCOUNT
        self.store.save(account_name="SentinelAccount.9876")
        ciphertext = self.store.column("SELECT ciphertext FROM gw2_keys")[0]
        self.store.hold_the_database_open()                       # as the brain does
        self.assertIn(ciphertext.encode(), self.files())          # it was there to find
        result = self.forget_all()
        self.assertIs(result["gw2_key_dropped"], True)
        self.assertEqual(result["failed"], [])
        held = self.files()
        for gone in (ciphertext, "SentinelAccount.9876", _ACCOUNT["account_guid"]):
            self.assertNotIn(gone.encode(), held)

    def test_a_trace_a_reader_kept_is_reported(self):
        import gw2_store
        self.store.save()
        with patch.object(gw2_store, "_checkpoint", return_value=False):
            result = self.forget_all()
        self.assertIs(result["gw2_key_dropped"], True)
        self.assertIs(result["gw2_key_trace"], True)
        self.store.save()
        self.assertNotIn("gw2_key_trace", self.forget_all())
        self.assertNotIn("gw2_key_trace", self.forget_all())          # nothing to forget, nothing traced

    def test_nobody_without_a_key_is_told_of_one(self):
        self.assertIs(self.forget_all()["gw2_key_dropped"], False)
        self.store.save(typed="discord-2")
        self.assertIs(self.forget_all()["gw2_key_dropped"], False)
        self.assertTrue(self.store.column("SELECT user_id FROM gw2_keys"))

    def test_the_alias_forgets_the_key_its_link_registered(self):
        """/forget all from A, where A->B and the key was registered as B."""
        self.store.save(typed="discord-2")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-2"}):
            self.assertIs(self.forget_all("discord-1")["gw2_key_dropped"], True)
        self.assertEqual(self.store.column("SELECT COUNT(*) FROM gw2_keys"), [0])

    def test_a_chain_is_followed_one_hop(self):
        """A->B, B->C: A's key was filed under B, C's under C. Resolving twice
        would reach C's instead, and leave A's behind."""
        from test_gw2_store import _KEY2
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-2", "discord-2": "discord-3"}):
            self.store.save(typed="discord-1")
            self.store.save(typed="discord-3", key=_KEY2)
            self.assertEqual([k["key_ends_in"] for k in self.privacy.export_gw2("discord-1")["keys"]], ["E8F9"])
            self.assertIs(self.forget_all("discord-1")["gw2_key_dropped"], True)
        self.assertEqual(self.store.column("SELECT user_id FROM gw2_keys"), ["discord-3"])

    def test_the_export_masks_the_key_and_names_the_account(self):
        from test_gw2_store import _ACCOUNT, _KEY
        self.store.save()
        data = self.privacy.export_user_data("discord-1", None)
        self.assertEqual(data["failed"], [])
        (entry,) = data["gw2"]["keys"]
        self.assertTrue(data["gw2"]["registered"])
        self.assertEqual((entry["account_name"], entry["account_guid"], entry["key_ends_in"]),
                         (_ACCOUNT["account_name"], _ACCOUNT["account_guid"], "E8F9"))
        import json
        written = json.dumps(data, default=str).lower()
        for never in (_KEY, _KEY[:36], self.store.column("SELECT ciphertext FROM gw2_keys")[0]):
            self.assertNotIn(never.lower(), written)

    def test_an_export_without_a_key_says_so(self):
        self.assertEqual(self.privacy.export_user_data("discord-1", None)["gw2"],
                         {"registered": False, "keys": [], "goals": []})
        # Nobody: the store is not asked.
        self.assertEqual(self.privacy.export_gw2(""), {"registered": False, "keys": [], "goals": []})

    def test_a_refusal_is_named_not_counted_as_nothing(self):
        self.store.save()
        with patch("gw2_store.forget", side_effect=sqlite3.OperationalError("database is locked")):
            result = self.forget_all()
        self.assertEqual(result["failed"], ["forget_gw2"])
        self.assertIs(result["gw2_key_dropped"], False)
        with patch("gw2_store.export", side_effect=sqlite3.OperationalError("database is locked")):
            data = self.privacy.export_user_data("discord-1", None)
        self.assertEqual(data["failed"], ["export_gw2"])
        self.assertEqual(data["gw2"], {"registered": False, "keys": [], "goals": []})

    def test_no_tables_are_made_by_asking(self):
        self.forget_all()
        self.privacy.export_user_data("discord-1", None)
        self.assertFalse({"gw2_keys", "gw2_meta"} & self.store.tables())

class TestAForgetReachesTheAccountThatAsked(PrivacyCase):
    """IDENTITY_LINKS=discord-2=discord-1: an alt, linked to a main account.

    Discord's /schedule add and /workspace enable store under the account that
    ran them, and _identity records that account's name under it too, all
    before anything is resolved. Each forget resolved first and looked only
    under discord-1, so a /forget run from discord-2 reported success and left
    what discord-2 had made, and its schedules went on firing. So did anything
    stored under discord-2 before the link was made.

    The real stores, on one throwaway fritz.db, so what is asserted is what a
    later /schedule list or /workspace status would find.
    """

    ALT, MAIN = "discord-2", "discord-1"

    def setUp(self):
        super().setUp()
        import identity_store
        import scheduler
        import workspace_store
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.tmp = stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        db = os.path.join(self.tmp, "fritz.db")
        for module in (fritz_utils, scheduler, workspace_store, identity_store):
            stack.enter_context(patch.object(module, "SCHEDULE_DB", db))
        for module in (workspace_store, identity_store):
            stack.enter_context(patch.object(module, "_INITIALISED", False))
        stack.enter_context(patch.object(identity_store, "_NAME_CACHE", {}))
        stack.enter_context(patch.object(self.privacy, "CHAT_DB_NAME",
                                         os.path.join(self.tmp, "chat.db")))
        stack.enter_context(patch.dict(fritz_utils.IDENTITY_LINKS, {self.ALT: self.MAIN}))
        self.manager = scheduler.ScheduleManager(MagicMock())
        self.manager.scheduler = MagicMock()   # no APScheduler thread
        self.identity_store = identity_store
        self.workspace_store = workspace_store

    def schedule(self, user_id):
        """What /schedule add does, with the id _identity gives it."""
        return self.manager.add_schedule(user_id=user_id, channel_id=1, guild_id=None,
                                         prompt=f"remind {user_id}", schedule_expr="1d")

    def workspace(self, user_id):
        path = os.path.join(self.tmp, user_id)
        os.makedirs(path)
        self.workspace_store.set_path(user_id, path)

    def name(self, user_id):
        """The name recorded under user_id itself, or "" if there is none.
        Not display_name, which falls back to the id's bare part."""
        names = {a["user_id"]: a["display_name"] for a in self.identity_store.list_all()}
        return names.get(user_id, "")

    def test_forget_schedules_from_the_alt_cancels_the_alts_own(self):
        self.schedule(self.ALT)
        self.schedule(self.MAIN)
        self.assertEqual(self.privacy.forget_schedules(self.ALT, self.manager), 2)
        self.assertEqual(self.manager.list_schedules(self.ALT), [])
        self.assertEqual(self.manager.list_schedules(self.MAIN), [])

    def test_forget_workspace_from_the_alt_drops_the_alts_own(self):
        self.workspace(self.ALT)
        self.assertTrue(self.privacy.forget_workspace(self.ALT))
        self.assertIsNone(self.workspace_store.get(self.ALT))

    def test_forget_alias_from_the_alt_drops_the_name_it_recorded(self):
        self.identity_store.record(self.ALT, "Alt", "discord")
        self.assertTrue(self.privacy.forget_alias(self.ALT))
        self.assertEqual(self.name(self.ALT), "")

    def test_forget_memories_from_the_alt_deletes_both_namespaces(self):
        store = MagicMock()
        store.delete_namespace.return_value = 1
        with patch("storage.get_default_chroma_store", return_value=store):
            self.assertEqual(self.privacy.forget_memories(self.ALT), 2)
        self.assertEqual([c.args[0] for c in store.delete_namespace.call_args_list],
                         [(self.MAIN,), (self.ALT,)])

    def test_forget_conversation_from_the_alt_sweeps_both_threads(self):
        with sqlite3.connect(self.privacy.CHAT_DB_NAME) as c:
            c.execute("CREATE TABLE checkpoints (thread_id TEXT, blob TEXT)")
            c.execute("CREATE TABLE writes (thread_id TEXT, blob TEXT)")
            c.executemany("INSERT INTO checkpoints VALUES (?, 'x')",
                          [(self.MAIN,), (self.ALT,), (f"{self.ALT}#111",), ("discord-20",)])
        self.assertEqual(self.privacy.forget_conversation(self.ALT), 3)
        with sqlite3.connect(self.privacy.CHAT_DB_NAME) as c:
            left = [r[0] for r in c.execute("SELECT thread_id FROM checkpoints")]
        self.assertEqual(left, ["discord-20"])

    def test_a_forget_from_the_alt_waits_on_both_accounts_threads_in_order(self):
        """A turn in flight on either account's threads would write its
        conversation back after the delete, so every gate is taken, in
        one sorted list (see _no_turn_in_flight)."""
        held = []

        def gates(threads):
            held.append(list(threads))
            return contextlib.nullcontext()

        in_flight = [f"{self.ALT}#9", f"{self.MAIN}#7", "discord-3"]
        with patch.object(self.privacy, "_no_turn_in_flight", gates), \
             patch.object(self.privacy, "_brain_threads_in_flight", return_value=in_flight):
            self.privacy.forget_conversation(self.ALT)
        self.assertEqual(held, [[self.MAIN, f"{self.MAIN}#7", self.ALT, f"{self.ALT}#9"]])

    def test_a_refusal_names_every_id_the_forget_acted_on(self):
        store = MagicMock()
        store.delete_namespace.side_effect = RuntimeError("refused")
        with patch("storage.get_default_chroma_store", return_value=store), \
             self.assertLogs(self.privacy.logger, "WARNING") as logs, \
             self.assertRaises(self.privacy.PrivacyOperationFailed):
            self.privacy.forget_memories(self.ALT)
        self.assertIn(f"forget_memories failed for {self.MAIN}, {self.ALT}:", logs.output[0])

    def test_forget_alias_from_the_alt_drops_both_names(self):
        """Each goes, not only those up to the first that was there."""
        self.identity_store.record(self.MAIN, "Main", "discord")
        self.identity_store.record(self.ALT, "Alt", "discord")
        self.assertTrue(self.privacy.forget_alias(self.ALT))
        self.assertEqual((self.name(self.MAIN), self.name(self.ALT)), ("", ""))

    def test_the_desk_widget_goes_for_both_from_the_alt_and_for_one_from_the_main(self):
        """The desk's last exchange and note go with each conversation the
        forget sweeps (plan 14 PR 14), so with both from the alt; from the
        main account, only its own. A desk keeps them under the identity it
        resolves to, so one is under the alt only in a chain: a desk linked
        to the alt (a link is one hop)."""
        import widgets
        for kept in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES):
            self.addCleanup(kept.clear)
        desk = "desktop-pc"
        with patch.dict(fritz_utils.IDENTITY_LINKS, {desk: self.ALT}):
            self.assertEqual(fritz_utils.resolve_identity(desk), self.ALT)
        for asked, gone in ((self.MAIN, {self.MAIN}), (self.ALT, {self.MAIN, self.ALT})):
            for who in (self.MAIN, self.ALT, "discord-3"):
                widgets.record_exchange(who, "q", "a", None)
                widgets.leave_note(who, "n")
            self.privacy.forget_conversation(asked)
            for who in (self.MAIN, self.ALT, "discord-3"):
                payload = widgets.desk_payload(who)
                self.assertEqual((payload.last is None, payload.note is None),
                                 (who in gone, who in gone), (asked, who))

    def test_the_alts_games_are_told_of_and_go(self):
        """/draw, /lock and the games at a table keep them under the account
        that plays."""
        import cards
        import daily_lock
        import tables
        one, other = ("bell", "eye", "quill", "watch"), ("eye", "bell", "quill", "watch")
        day = daily_lock.look(self.MAIN).day
        for who, drawn, tried in ((self.MAIN, 1, one), (self.ALT, 4, other)):
            cards.draw(drawn, who)
            daily_lock.attempt(who, day, tried)

        def told(games):
            return [deck["cards_left"] for deck in games["decks"]], [lock["tries"] for lock in games["locks"]]
        self.assertEqual(told(self.privacy.export_games(self.MAIN)), ([53], [[list(one)]]))
        self.assertEqual(told(self.privacy.export_user_data(self.ALT, self.manager)["games"]), ([53, 50], [[list(one)], [list(other)]]))
        self.assertIs(self.privacy.forget_games(self.ALT), True)
        self.assertEqual(self.privacy.export_games(self.ALT), {"decks": [], "locks": [], "tables": []})
        self.assertIs(self.privacy.forget_games(self.ALT), False)
        table = tables.lay("who", 1, 2, "discord-777", {}, 0)
        tables.sit(table.id, self.ALT, answer="mine")
        self.assertEqual([one["said"] for one in self.privacy.export_games(self.ALT)["tables"]], [{"answer": "mine"}])
        self.assertIs(self.privacy.forget_games(self.ALT), True)
        self.assertEqual(tables.look(table.id).seats, {})
        daily_lock.attempt(self.MAIN, day, one)
        self.assertIs(self.privacy.forget_games(self.MAIN), True, "with no deck of cards")

    def test_the_alts_name_goes_off_the_lists_for_films(self):
        """An account is named itself, and both go."""
        import plex_guests
        for guild, who in ((9, self.MAIN), (7, self.ALT), (9, self.ALT), (7, "discord-3")):
            plex_guests.name(guild, who)
        self.assertEqual(self.privacy.export_films(self.MAIN), {"may_ask_in_servers": [9], "film_night_in_servers": []})
        self.assertEqual(self.privacy.export_user_data(self.ALT, self.manager)["films"], {"may_ask_in_servers": [7, 9], "film_night_in_servers": []})
        self.assertIs(self.privacy.forget_films(self.ALT), True)
        self.assertEqual((plex_guests.named(7), plex_guests.named(9)), (["discord-3"], []))
        self.assertEqual(self.privacy.export_films(self.ALT), {"may_ask_in_servers": [], "film_night_in_servers": []})
        self.assertIs(self.privacy.forget_films(self.ALT), False)

    def test_forget_all_from_the_alt_leaves_nothing_under_the_alts_own_id(self):
        import cards
        import plex_guests
        plex_guests.name(7, self.ALT)
        cards.draw(1, self.ALT)
        self.schedule(self.ALT)
        self.workspace(self.ALT)
        self.identity_store.record(self.ALT, "Alt", "discord")
        with patch("storage.get_default_chroma_store", return_value=MagicMock()), \
             patch.object(self.privacy, "forget_relay", return_value=0):
            result = self.privacy.forget_all(self.ALT, self.manager)
        self.assertEqual((result["failed"], result["schedules"], result["games_dropped"], result["films_dropped"]), ([], 1, True, True))
        self.assertIsNone(cards.export(self.ALT))
        self.assertEqual(self.manager.list_schedules(self.ALT), [])
        self.assertIsNone(self.workspace_store.get(self.ALT))
        self.assertEqual(self.name(self.ALT), "")

    def test_a_forget_from_the_main_account_does_not_reach_the_alt(self):
        """The link says discord-2 is discord-1, not the other way round. The
        main account is never shown what the alt made (its /schedule list and
        /workspace status read its own id), and the link is the operator's
        configuration, so a forget from discord-1 cannot be what removes it."""
        self.schedule(self.ALT)
        self.workspace(self.ALT)
        self.identity_store.record(self.ALT, "Alt", "discord")
        with patch("storage.get_default_chroma_store", return_value=MagicMock()), \
             patch.object(self.privacy, "forget_relay", return_value=0):
            self.privacy.forget_all(self.MAIN, self.manager)
        self.assertEqual(len(self.manager.list_schedules(self.ALT)), 1)
        self.assertIsNotNone(self.workspace_store.get(self.ALT))
        self.assertEqual(self.name(self.ALT), "Alt")

    def test_a_chained_link_reaches_one_hop_and_no_further(self):
        """discord-3=discord-2, discord-2=discord-1: discord-3 is treated as
        discord-2, so its forget reaches discord-2 and itself, never
        discord-1, which is the second hop resolve_identity does not take."""
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-3": self.ALT}):
            for user_id in ("discord-3", self.ALT, self.MAIN):
                self.schedule(user_id)
            self.assertEqual(self.privacy.forget_schedules("discord-3", self.manager), 2)
        self.assertEqual(len(self.manager.list_schedules(self.MAIN)), 1)
        self.assertEqual(self.manager.list_schedules(self.ALT), [])
        self.assertEqual(self.manager.list_schedules("discord-3"), [])

    def test_from_the_middle_of_a_chain_it_takes_what_is_kept_under_its_id(self):
        """discord-3=discord-2, discord-2=discord-1, forgotten from discord-2.
        What the brain kept for discord-3 since the link is under discord-2
        (discord-3 resolves there), so it goes with discord-2's own; what
        discord-3's /schedule add stored under discord-3 does not."""
        store = MagicMock()
        store.delete_namespace.return_value = 1
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-3": self.ALT}):
            for user_id in ("discord-3", self.ALT, self.MAIN):
                self.schedule(user_id)
            self.assertEqual(self.privacy.forget_schedules(self.ALT, self.manager), 2)
            with patch("storage.get_default_chroma_store", return_value=store):
                self.privacy.forget_memories(self.ALT)
        self.assertEqual(len(self.manager.list_schedules("discord-3")), 1)
        self.assertEqual([c.args[0] for c in store.delete_namespace.call_args_list],
                         [(self.MAIN,), (self.ALT,)])


if __name__ == "__main__":
    unittest.main()
