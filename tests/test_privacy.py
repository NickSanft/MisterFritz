"""
Tests for the /forget and /export deletion + export helpers in privacy.py.

We exercise each forget_* function with mocked back-end stores so the tests
don't require a live Chroma or an APScheduler instance.
"""
import importlib
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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
        # under discord-1 and that is what must be deleted.
        import fritz_utils
        with patch.object(fritz_utils, "IDENTITY_LINKS", {"web-alice": "discord-1"}):
            self.assertEqual(
                self._namespace_used_by(self.privacy.forget_memories, "web-alice"),
                ("discord-1",),
            )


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
        self.addCleanup(widgets._LAST.clear)
        self.addCleanup(widgets._NOTES.clear)
        for forget, gone in ((lambda: self.privacy.forget_conversation("alice"), True),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="alice#desktop"), True),
                             (lambda: self.privacy.forget_conversation("alice", thread_id="alice#web"), False)):
            for who in ("alice", "bob"):
                widgets.record_exchange(who, "q", "a", None)
                widgets.leave_note(who, "n")
            forget()
            self.assertEqual(widgets.desk_payload("alice").last is None, gone)
            self.assertEqual(widgets.desk_payload("alice").note is None, gone)
            self.assertIsNotNone(widgets.desk_payload("bob").last, "another's is kept")
            self.assertIsNotNone(widgets.desk_payload("bob").note, "another's is kept")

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

        with patch.object(self.privacy, "forget_memories", return_value=10), \
             patch.object(self.privacy, "forget_conversation", return_value=5), \
             patch.object(self.privacy, "forget_workspace", return_value=True), \
             patch.object(self.privacy, "forget_alias", return_value=True), \
             patch.object(self.privacy, "forget_relay", return_value=4), \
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
        manager.remove_all_for_user.assert_called_once_with("discord-1")

    def test_an_unlinked_identity_is_unchanged(self):
        manager = MagicMock()
        manager.remove_all_for_user.return_value = 0
        with patch.dict(fritz_utils.IDENTITY_LINKS, self.LINKS, clear=False):
            self.privacy.forget_schedules("discord-99", manager)
        manager.remove_all_for_user.assert_called_once_with("discord-99")


class PrivacyCase(unittest.TestCase):
    """The reload-per-class pattern the rest of this file uses: privacy.py
    reads CHAT_DB_NAME at import, and conftest sandboxes it."""

    def setUp(self):
        import privacy
        importlib.reload(privacy)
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
        with patch.object(self.privacy.sqlite3, "connect",
                          side_effect=sqlite3.OperationalError("no such table: checkpoints")):
            self.assertEqual(self.privacy.forget_conversation("discord-1"), 0)
            self.assertEqual(self.privacy.count_conversation_checkpoints("discord-1"), 0)

    def test_a_broken_checkpoint_database_is_not_a_zero(self):
        with patch.object(self.privacy.sqlite3, "connect",
                          side_effect=RuntimeError("disk I/O error")):
            for operation in ("forget_conversation", "count_conversation_checkpoints"):
                with self.subTest(operation=operation):
                    with self.assertRaises(self.privacy.PrivacyOperationFailed):
                        getattr(self.privacy, operation)("discord-1")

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


if __name__ == "__main__":
    unittest.main()
