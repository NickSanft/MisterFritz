"""Tests for the one-time identity migration.

This script runs once, against the owner's live data, with no undo other than
--reverse. So the tests care most about the things that would be unrecoverable:
mutating during a dry run, writing the mapping file after the mutation instead
of before, and half-migrating on an unmapped key.
"""
import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import migrate_identity


def _build_db(path, *, with_workspaces=False):
    """A fritz.db shaped like the real one — which notably has NO workspaces
    table, because workspace_store._init_db only runs on first /workspace use.
    """
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE schedules (id TEXT PRIMARY KEY, user_id TEXT, prompt TEXT)")
        c.execute("CREATE TABLE checkpoints (thread_id TEXT, blob TEXT)")
        c.execute("CREATE TABLE writes (thread_id TEXT, blob TEXT)")
        c.execute("CREATE TABLE store (namespace TEXT, key TEXT)")
        if with_workspaces:
            c.execute("CREATE TABLE workspaces (user_id TEXT PRIMARY KEY, path TEXT)")
            c.execute("INSERT INTO workspaces VALUES ('divora', '/tmp/ws')")
        c.executemany("INSERT INTO schedules VALUES (?,?,?)",
                      [("s1", "divora", "p1"), ("s2", "someone_else", "p2")])
        c.executemany("INSERT INTO checkpoints VALUES (?,?)",
                      [("divora", "a"), ("divora#999", "b"), ("someone_else", "c")])
        c.execute("INSERT INTO writes VALUES ('divora', 'w')")
        c.execute("INSERT INTO store VALUES ('divora', 'k')")
        c.commit()


class _MigrationTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db = str(self.tmp / "fritz.db")
        _build_db(self.db)
        self.cwd = os.getcwd()
        os.chdir(self.tmp)          # mapping files land here, not in the repo

    def tearDown(self):
        os.chdir(self.cwd)

    def _run(self, *argv):
        return migrate_identity.main([*argv, "--db", self.db, "--skip-chroma"])

    def _keys(self, table, column):
        with sqlite3.connect(self.db) as c:
            return sorted(r[0] for r in c.execute(f"SELECT {column} FROM {table}"))


class TestDryRun(_MigrationTestCase):
    def test_reports_and_mutates_nothing(self):
        before = self._keys("schedules", "user_id")
        rc = self._run("--dry-run", "--map", "divora=discord-1")
        self.assertEqual(rc, 0)
        self.assertEqual(self._keys("schedules", "user_id"), before)

    def test_dry_run_is_the_default(self):
        # No --apply and no --dry-run must still be safe.
        rc = self._run("--map", "divora=discord-1")
        self.assertEqual(rc, 0)
        self.assertIn("divora", self._keys("schedules", "user_id"))

    def test_dry_run_writes_no_mapping_file(self):
        self._run("--dry-run", "--map", "divora=discord-1")
        self.assertEqual(list(self.tmp.glob("identity_migration_*.json")), [])

    def test_dry_run_tolerates_an_unmapped_key(self):
        # Reporting is the whole point of a dry run; it must not refuse.
        self.assertEqual(self._run("--dry-run"), 0)

    def test_missing_workspaces_table_is_not_an_error(self):
        # The live fritz.db genuinely has no workspaces table.
        with sqlite3.connect(self.db) as c:
            self.assertIsNone(c.execute(
                "SELECT 1 FROM sqlite_master WHERE name='workspaces'").fetchone())
        self.assertEqual(self._run("--dry-run", "--map", "divora=discord-1"), 0)

    def test_survey_collapses_channel_suffixes(self):
        # The operator maps identities, not one entry per channel.
        found = migrate_identity.survey(self.db)
        self.assertIn("divora", found["checkpoints.thread_id"])
        self.assertNotIn("divora#999", found["checkpoints.thread_id"])


class TestApply(_MigrationTestCase):
    MAP = ("--map", "divora=discord-1", "--map", "someone_else=discord-2")

    def test_rewrites_every_store(self):
        rc = self._run("--apply", *self.MAP)
        self.assertEqual(rc, 0)
        self.assertEqual(self._keys("schedules", "user_id"), ["discord-1", "discord-2"])
        self.assertEqual(self._keys("store", "namespace"), ["discord-1"])
        self.assertEqual(self._keys("writes", "thread_id"), ["discord-1"])

    def test_channel_suffix_survives_the_rewrite(self):
        self._run("--apply", *self.MAP)
        self.assertEqual(
            self._keys("checkpoints", "thread_id"),
            ["discord-1", "discord-1#999", "discord-2"],
        )

    def test_is_idempotent(self):
        self._run("--apply", *self.MAP)
        after_first = self._keys("checkpoints", "thread_id")
        self._run("--apply", *self.MAP)
        self.assertEqual(self._keys("checkpoints", "thread_id"), after_first)

    def test_workspaces_table_is_migrated_when_present(self):
        self.db = str(self.tmp / "with_ws.db")
        _build_db(self.db, with_workspaces=True)
        self._run("--apply", *self.MAP)
        self.assertEqual(self._keys("workspaces", "user_id"), ["discord-1"])

    def test_mapping_file_is_written(self):
        self._run("--apply", *self.MAP)
        files = list(self.tmp.glob("identity_migration_*.json"))
        self.assertEqual(len(files), 1)
        saved = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(saved["mapping"]["divora"], "discord-1")

    def test_mapping_file_is_written_before_mutating(self):
        # If the run dies partway through, --reverse must still be possible.
        # Proven by making the rewrite blow up and checking the file survives.
        original = migrate_identity.rewrite_sqlite
        migrate_identity.rewrite_sqlite = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("died partway"))
        try:
            with self.assertRaises(RuntimeError):
                self._run("--apply", *self.MAP)
        finally:
            migrate_identity.rewrite_sqlite = original
        self.assertEqual(len(list(self.tmp.glob("identity_migration_*.json"))), 1)

    def test_unmapped_key_refuses_to_half_migrate(self):
        rc = self._run("--apply", "--map", "divora=discord-1")   # someone_else unmapped
        self.assertEqual(rc, 2)
        self.assertIn("divora", self._keys("schedules", "user_id"))   # untouched

    def test_identity_mapping_is_a_no_op(self):
        rc = self._run("--apply", "--map", "divora=divora",
                       "--map", "someone_else=someone_else")
        self.assertEqual(rc, 0)
        self.assertEqual(self._keys("schedules", "user_id"), ["divora", "someone_else"])

    def test_map_file_is_accepted(self):
        path = self.tmp / "m.json"
        path.write_text(json.dumps({"divora": "discord-1",
                                    "someone_else": "discord-2"}), encoding="utf-8")
        self.assertEqual(self._run("--apply", "--map-file", str(path)), 0)
        self.assertEqual(self._keys("store", "namespace"), ["discord-1"])


class TestReverse(_MigrationTestCase):
    MAP = ("--map", "divora=discord-1", "--map", "someone_else=discord-2")

    def test_restores_the_original_state_exactly(self):
        before = {t: self._keys(t, c) for t, c in
                  (("schedules", "user_id"), ("checkpoints", "thread_id"),
                   ("writes", "thread_id"), ("store", "namespace"))}
        self._run("--apply", *self.MAP)
        mapping_file = str(next(self.tmp.glob("identity_migration_*.json")))
        rc = self._run("--apply", "--reverse", mapping_file)
        self.assertEqual(rc, 0)
        after = {t: self._keys(t, c) for t, c in
                 (("schedules", "user_id"), ("checkpoints", "thread_id"),
                  ("writes", "thread_id"), ("store", "namespace"))}
        self.assertEqual(after, before)

    def test_reverse_does_not_write_a_new_mapping_file(self):
        self._run("--apply", *self.MAP)
        mapping_file = str(next(self.tmp.glob("identity_migration_*.json")))
        self._run("--apply", "--reverse", mapping_file)
        self.assertEqual(len(list(self.tmp.glob("identity_migration_*.json"))), 1)


class TestArgumentValidation(_MigrationTestCase):
    def test_malformed_map_is_rejected(self):
        self.assertEqual(self._run("--apply", "--map", "no-equals-sign"), 2)

    def test_missing_database_is_rejected(self):
        rc = migrate_identity.main(
            ["--dry-run", "--db", str(self.tmp / "nope.db"), "--skip-chroma"])
        self.assertEqual(rc, 2)


class TestChroma(unittest.TestCase):
    """Metadata is rewritten in place; nothing is re-embedded. That is what
    lets the migration run with Ollama stopped."""

    def setUp(self):
        try:
            import chromadb                        # noqa: F401
        except ImportError:
            self.skipTest("chromadb not installed")
        self.tmp = Path(tempfile.mkdtemp())

    def _collection(self):
        import chromadb
        client = chromadb.PersistentClient(path=str(self.tmp))
        return client, client.get_or_create_collection(
            migrate_identity.CHROMA_COLLECTION)

    def test_namespace_is_rewritten_and_the_vector_is_untouched(self):
        client, col = self._collection()
        col.add(ids=["mem1"], embeddings=[[0.1, 0.2, 0.3]],
                documents=["a memory"], metadatas=[{"namespace": "divora"}])
        before = col.get(ids=["mem1"], include=["embeddings"])["embeddings"][0]

        n = migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"})
        self.assertEqual(n, 1)

        _client, col = self._collection()
        got = col.get(ids=["mem1"], include=["metadatas", "embeddings"])
        self.assertEqual(got["metadatas"][0]["namespace"], "discord-1")
        self.assertEqual(list(got["embeddings"][0]), list(before))

    def test_profile_document_id_is_renamed_carrying_its_embedding(self):
        # The only identity-derived document id in the store.
        _client, col = self._collection()
        col.add(ids=["profile_divora"], embeddings=[[0.4, 0.5, 0.6]],
                documents=["profile blob"], metadatas=[{"namespace": "divora"}])

        migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"})

        _client, col = self._collection()
        got = col.get(ids=["profile_discord-1"], include=["metadatas", "embeddings"])
        self.assertEqual(got["ids"], ["profile_discord-1"])
        self.assertEqual(got["metadatas"][0]["namespace"], "discord-1")
        self.assertEqual([round(v, 4) for v in got["embeddings"][0]], [0.4, 0.5, 0.6])
        self.assertEqual(col.get(ids=["profile_divora"])["ids"], [])

    def _profile(self, col, name, **what):
        col.add(ids=[f"profile_{name}"], embeddings=[[0.4, 0.5, 0.6]], documents=["profile blob"],
                metadatas=[{"namespace": name, "original_key": f"profile_{name}", "profile_data": json.dumps(what)}])

    def _kept(self):
        _client, col = self._collection()
        got = col.get(include=["metadatas"])
        return {i: json.loads(m["profile_data"]) for i, m in zip(got["ids"], got["metadatas"])}

    def test_one_that_is_there_already_is_added_to(self):
        """He was started on this version before the migration: chromadb's
        add() left the new profile as it was and said nothing, and the old
        one was then deleted, with years in it."""
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea", "clocks"], notes="Works nights.", interaction_count=40)
        self._profile(col, "discord-1", interests=["ships", "tea"], notes="", interaction_count=2)
        mapping = {"divora": "discord-1"}
        self.assertEqual(migrate_identity.profiles_to_merge(str(self.tmp), mapping), {"discord-1": ["discord-1", "divora"]})
        self.assertEqual(migrate_identity.rewrite_chroma(str(self.tmp), mapping), 1)
        whole = {"interests": ["ships", "tea", "clocks"], "notes": "Works nights.", "interaction_count": 42, "relationship_level": "trusted"}
        self.assertEqual(self._kept(), {"profile_discord-1": whole})
        self.assertEqual(migrate_identity.rewrite_chroma(str(self.tmp), mapping), 0)
        self.assertEqual(self._kept(), {"profile_discord-1": whole})

    def test_two_old_names_of_one_person(self):
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea"], interaction_count=3)
        self._profile(col, "Divora", interests=["clocks"], interaction_count=4)
        mapping = {"divora": "discord-1", "Divora": "discord-1", "gone": "discord-1", "other": "discord-2"}
        self.assertEqual(migrate_identity.profiles_to_merge(str(self.tmp), mapping), {"discord-1": ["Divora", "divora"]})
        self.assertEqual(migrate_identity.rewrite_chroma(str(self.tmp), mapping), 2)
        [(name, both)] = self._kept().items()
        self.assertEqual((name, sorted(both["interests"]), both["interaction_count"]), ("profile_discord-1", ["clocks", "tea"], 7))

    def test_cut_short_and_run_again_it_adds_nothing_twice(self):
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea"], interaction_count=3)
        self._profile(col, "discord-1", interests=["ships"], interaction_count=4)
        with patch("chromadb.api.models.Collection.Collection.delete", side_effect=RuntimeError("the power went")), \
                self.assertRaises(RuntimeError):
            migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"})
        self.assertEqual(len(self._kept()), 2)
        migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"})
        self.assertEqual([p["interaction_count"] for p in self._kept().values()], [7])

    def test_one_that_wasnt_written_is_not_deleted(self):
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea"])
        with patch("chromadb.api.models.Collection.Collection.add"), self.assertRaisesRegex(RuntimeError, "left as it is"):
            migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"})
        self.assertEqual(self._kept(), {"profile_divora": {"interests": ["tea"]}})

    def test_whoever_runs_it_is_told_first(self):
        """--reverse gives the old name all that the merged one holds."""
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea"])
        self._profile(col, "discord-1", interests=["ships"])
        database = str(self.tmp / "fritz.db")
        with contextlib.closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("CREATE TABLE schedules (user_id TEXT)")
        for mapping, told in (("divora=discord-1", True), ("divora=discord-2", False)):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(migrate_identity.main(["--dry-run", "--db", database, "--chroma", str(self.tmp), "--map", mapping]), 0)
            self.assertEqual("'discord-1' <- 'discord-1', 'divora'" in said.getvalue(), told)
            self.assertEqual(f"copy {self.tmp} somewhere before --apply" in said.getvalue(), told)
        self.assertEqual(len(self._kept()), 2)

    def test_nothing_to_merge(self):
        _client, col = self._collection()
        self._profile(col, "divora", interests=["tea"])
        for mapping in ({"divora": "discord-1"}, {"divora": "divora"}, {}):
            self.assertEqual(migrate_identity.profiles_to_merge(str(self.tmp), mapping), {})

    def test_unmapped_namespace_is_left_alone(self):
        _client, col = self._collection()
        col.add(ids=["mem1"], embeddings=[[0.1, 0.2, 0.3]],
                documents=["x"], metadatas=[{"namespace": "stranger"}])
        self.assertEqual(
            migrate_identity.rewrite_chroma(str(self.tmp), {"divora": "discord-1"}), 0)
        _client, col = self._collection()
        self.assertEqual(
            col.get(ids=["mem1"], include=["metadatas"])["metadatas"][0]["namespace"],
            "stranger")

    def test_missing_store_is_not_an_error(self):
        self.assertEqual(
            migrate_identity.rewrite_chroma(str(self.tmp / "nope"), {"a": "b"}), 0)
        self.assertEqual(migrate_identity.survey_chroma(str(self.tmp / "nope")), {})


class TestANameThatIsRenamedAndRenamedTo(_MigrationTestCase):
    """Each is renamed once, in no order: with divora=ann and ann=discord-1,
    some of divora's was then Ann's and some of it discord-1's."""

    def test_it_is_refused_before_anything_is_written(self):
        before = Path(self.db).read_bytes()
        for maps in (("divora=ann", "ann=discord-1"), ("divora=ann", "ann=divora")):
            with self.subTest(maps=maps), contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(self._run("--apply", *(a for m in maps for a in ("--map", m))), 2)
            self.assertIn("'ann'", said.getvalue())
            self.assertIn("is to be renamed, and another name is to become it", said.getvalue())
        self.assertEqual(Path(self.db).read_bytes(), before)

    def test_two_that_become_one_are_not(self):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self._run("--map", "divora=discord-1", "--map", "ann=discord-1", "--map", "discord-1=discord-1")
        self.assertNotIn("error", said.getvalue())


class TestCanonicalKeysNeedNoMapping(_MigrationTestCase):
    """Any database the bot has been started against post-cutover contains
    canonical keys alongside legacy ones. Demanding a --map entry for those
    made the documented runbook abort, and the identity entries the operator
    had to invent were what broke --reverse."""

    def setUp(self):
        super().setUp()
        with sqlite3.connect(self.db) as c:
            c.execute("INSERT INTO schedules VALUES ('s3', 'discord-999', 'p3')")
            c.execute("INSERT INTO checkpoints VALUES ('discord-999', 'd')")
            c.commit()

    def test_apply_succeeds_without_an_identity_entry(self):
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        # The legacy keys moved; the canonical one was left exactly alone.
        self.assertIn("discord-999", self._keys("schedules", "user_id"))
        self.assertIn("discord-1", self._keys("schedules", "user_id"))
        self.assertNotIn("divora", self._keys("schedules", "user_id"))

    def test_survey_marks_canonical_keys_as_needing_nothing(self):
        arrow, needs = migrate_identity._survey_arrow("discord-999", {})
        self.assertFalse(needs)
        self.assertIn("already canonical", arrow)
        arrow, needs = migrate_identity._survey_arrow("divora", {})
        self.assertTrue(needs)


class TestReverseIsHonest(_MigrationTestCase):
    """--reverse used to derive its mapping by inverting a dict, which silently
    keeps only the last source for a duplicated target. With identity entries
    present, {"divora": X, X: X} inverted to {X: X} — the reverse reported
    success and restored nothing."""

    def _write_mapping(self, mapping):
        path = str(self.tmp / "m.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"db": self.db, "chroma": "", "mapping": mapping}, f)
        return path

    def test_round_trip_restores_the_original_keys(self):
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        record = next(p for p in os.listdir(self.tmp)
                      if p.startswith("identity_migration_"))
        rc = self._run("--apply", "--reverse", str(self.tmp / record))
        self.assertEqual(rc, 0)
        keys = self._keys("schedules", "user_id")
        self.assertIn("divora", keys)
        self.assertIn("someone_else", keys)
        self.assertNotIn("discord-1", keys)

    def test_ambiguous_mapping_is_refused_not_silently_collapsed(self):
        path = self._write_mapping({"divora": "discord-1", "dvora": "discord-1"})
        rc = self._run("--apply", "--reverse", path)
        self.assertEqual(rc, 2)
        # And nothing was touched.
        self.assertIn("divora", self._keys("schedules", "user_id"))

    def test_identity_only_mapping_reverses_to_a_no_op(self):
        path = self._write_mapping({"discord-1": "discord-1"})
        rc = self._run("--apply", "--reverse", path)
        self.assertEqual(rc, 0)


class TestRelayTables(_MigrationTestCase):
    """relay_messages has TWO identity columns, and relay_optouts stores a
    sentinel in one of its identity columns. Both broke assumptions the tool
    had never had to make."""

    def setUp(self):
        super().setUp()
        with sqlite3.connect(self.db) as c:
            c.execute("CREATE TABLE relay_messages (id TEXT PRIMARY KEY, "
                      "sender_id TEXT, recipient_id TEXT)")
            c.execute("CREATE TABLE relay_optouts (user_id TEXT, blocked_id TEXT, "
                      "PRIMARY KEY (user_id, blocked_id))")
            c.commit()

    def _insert(self, sql, *rows):
        with sqlite3.connect(self.db) as c:
            c.executemany(sql, rows)
            c.commit()

    def test_survey_reports_both_identity_columns_of_one_table(self):
        """Keyed on the table alone, the second column replaced the first."""
        self._insert("INSERT INTO relay_messages VALUES (?,?,?)",
                     ("r1", "divora", "discord-2"))
        found = migrate_identity.survey(self.db)
        self.assertIn("divora", found["relay_messages.sender_id"])
        self.assertIn("discord-2", found["relay_messages.recipient_id"])

    def test_apply_refuses_when_only_a_sender_id_is_unmapped(self):
        """The half-migrated outcome the tool's own error text exists to prevent:
        the legacy key hid behind the recipient column, --apply went ahead,
        rewrote nothing, and reported success."""
        self._insert("INSERT INTO relay_messages VALUES (?,?,?)",
                     ("r1", "stranger", "discord-2"))
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 2)
        self.assertEqual(self._keys("relay_messages", "sender_id"), ["stranger"])

    def test_both_columns_are_rewritten(self):
        self._insert("INSERT INTO relay_messages VALUES (?,?,?)",
                     ("r1", "divora", "someone_else"),
                     ("r2", "someone_else", "divora"))
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        self.assertEqual(self._keys("relay_messages", "sender_id"), ["discord-1", "discord-2"])
        self.assertEqual(self._keys("relay_messages", "recipient_id"), ["discord-1", "discord-2"])

    def test_a_blanket_block_does_not_block_the_migration(self):
        """"*" is not canonical. Treated as an identity, it made every --apply
        refuse for as long as anyone had a blanket block in place."""
        self._insert("INSERT INTO relay_optouts VALUES (?,?)",
                     ("divora", "*"), ("discord-5", "divora"))
        found = migrate_identity.survey(self.db)
        self.assertNotIn("*", found["relay_optouts.blocked_id"])
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        with sqlite3.connect(self.db) as c:
            rows = sorted(c.execute("SELECT user_id, blocked_id FROM relay_optouts"))
        self.assertEqual(rows, [("discord-1", "*"), ("discord-5", "discord-1")])

    def test_the_sentinel_is_never_rewritten_even_if_mapped(self):
        self._insert("INSERT INTO relay_optouts VALUES (?,?)", ("discord-5", "*"))
        with sqlite3.connect(self.db) as c:
            migrate_identity._rewrite_column(c, "relay_optouts", "blocked_id",
                                             {"*": "discord-9"})
            c.commit()
        self.assertEqual(self._keys("relay_optouts", "blocked_id"), ["*"])

    def test_sentinel_matches_the_store(self):
        import relay_store
        self.assertIn(relay_store.BLOCK_EVERYONE,
                      migrate_identity._NOT_IDENTITIES[("relay_optouts", "blocked_id")])

    def test_a_registered_column_the_table_lacks_is_skipped_not_fatal(self):
        """relay_messages gained sender_account after it first shipped. An
        older table without it made the survey raise "no such column"."""
        self._insert("INSERT INTO relay_messages VALUES (?,?,?)", ("r1", "divora", "discord-2"))
        found = migrate_identity.survey(self.db)
        self.assertNotIn("relay_messages.sender_account", found)
        rc = self._run("--apply", "--map", "divora=discord-1", "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)

    def test_the_sending_account_is_rewritten_when_present(self):
        with sqlite3.connect(self.db) as c:
            c.execute("ALTER TABLE relay_messages ADD COLUMN sender_account TEXT")
            c.execute("INSERT INTO relay_messages VALUES ('r1', 'discord-1', 'discord-2', 'divora')")
            c.commit()
        rc = self._run("--apply", "--map", "divora=discord-1", "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        self.assertEqual(self._keys("relay_messages", "sender_account"), ["discord-1"])

    def test_every_relay_identity_column_is_registered(self):
        targets = set(migrate_identity._SQLITE_TARGETS)
        for column in (("relay_messages", "sender_id"), ("relay_messages", "recipient_id"),
                       ("relay_messages", "sender_account"),
                       ("relay_optouts", "user_id"), ("relay_optouts", "blocked_id")):
            self.assertIn(column, targets)


if __name__ == "__main__":
    unittest.main()


class TestRefusesToRunAgainstALiveDatabase(_MigrationTestCase):
    """A non-empty -wal means something has the database open with uncommitted
    pages — in practice, the bot. SQLite will happily let the migration and a
    live SqliteSaver interleave, and a checkpoint written mid-rewrite lands
    under the OLD key with no error anywhere."""

    def _make_wal(self, size: int = 32):
        with open(self.db + "-wal", "wb") as f:
            f.write(b"x" * size)

    def test_apply_refuses_when_the_wal_is_non_empty(self):
        self._make_wal()
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 2)
        # And nothing was touched.
        self.assertIn("divora", self._keys("schedules", "user_id"))

    def test_ignore_wal_overrides_it(self):
        self._make_wal()
        rc = self._run("--apply", "--ignore-wal", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)
        self.assertIn("discord-1", self._keys("schedules", "user_id"))

    def test_an_empty_wal_is_not_treated_as_live(self):
        """A zero-byte -wal is the normal resting state after a clean
        checkpoint; refusing on its mere existence would block every run."""
        self._make_wal(size=0)
        rc = self._run("--apply", "--map", "divora=discord-1",
                       "--map", "someone_else=discord-2")
        self.assertEqual(rc, 0)

    def test_dry_run_is_never_blocked(self):
        """Surveying a live database is harmless and is exactly what an
        operator does first."""
        self._make_wal()
        self.assertEqual(self._run("--dry-run", "--map", "divora=discord-1"), 0)
