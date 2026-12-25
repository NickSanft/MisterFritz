"""merge_identity: what Fritz keeps under an alias, moved into the identity
IDENTITY_LINKS links it to.

It runs once, on the owner's own data, so the tests care most about what
could not be undone: a write on a report-only run, a conversation landing on
another, a block that stops binding, a key that would not open again, and
anybody else's rows touched. Made-up ids throughout.
"""
import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import brain_lock
import fritz_utils
import gw2_store
import merge_identity
import secret_box
import test_gw2_store  # noqa: E402  (its store set-up; a class imported would run twice)

ALIAS, PRIMARY = "discord-1", "web-alice"


@contextlib.contextmanager
def _writing(path):
    """A connection that commits and is closed: Windows will not delete a
    file one holds open."""
    with contextlib.closing(sqlite3.connect(path)) as c, c:
        yield c


def _build_db(path):
    """fritz.db's identity-keyed tables, as their modules make them, with
    rows for the alias, the primary and somebody else."""
    with _writing(path) as c:
        c.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, blob TEXT)")
        c.execute("CREATE TABLE writes (thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, value TEXT)")
        c.execute("CREATE TABLE relay_optouts (user_id TEXT NOT NULL, blocked_id TEXT NOT NULL, "
                  "created_at TEXT NOT NULL, label TEXT, PRIMARY KEY (user_id, blocked_id))")
        c.execute("CREATE TABLE relay_messages (id TEXT PRIMARY KEY, sender_id TEXT NOT NULL, "
                  "recipient_id TEXT NOT NULL, sender_account TEXT, recipient_account TEXT, body TEXT)")
        c.execute("CREATE TABLE store (namespace TEXT, key TEXT, value TEXT, PRIMARY KEY (namespace, key))")
        c.execute("CREATE TABLE schedules (id TEXT PRIMARY KEY, user_id TEXT, channel_id INTEGER NOT NULL, prompt TEXT, "
                  "schedule_expr TEXT NOT NULL)")
        c.execute("CREATE TABLE workspaces (user_id TEXT PRIMARY KEY, path TEXT)")
        c.executemany("INSERT INTO checkpoints VALUES (?, '', ?, 'x')",
                      [(ALIAS, "c1"), (ALIAS, "c2"), (ALIAS + "#55", "c3"),
                       ("discord-10", "c4"), ("discord-1x", "c5"), (PRIMARY + "#desktop", "c6")])
        c.executemany("INSERT INTO writes VALUES (?, '', ?, 'w')",
                      [(ALIAS, "c2"), ("discord-10", "c4")])
        c.executemany("INSERT INTO relay_optouts VALUES (?, ?, '2026-12-01', ?)",
                      [(ALIAS, "discord-7", "Seven"), (ALIAS, "*", None), (ALIAS, PRIMARY, "me"),
                       (PRIMARY, "discord-7", "Seven, earlier"), ("discord-9", ALIAS, "One")])
        c.executemany("INSERT INTO relay_messages VALUES (?, ?, ?, ?, ?, 'hi')",
                      [("m1", ALIAS, "discord-7", ALIAS, "discord-7"),
                       ("m2", "discord-7", ALIAS, "discord-7", ALIAS),
                       ("m3", ALIAS, "discord-7", None, None),
                       ("m4", "discord-8", "discord-7", "discord-8", "discord-7")])
        c.executemany("INSERT INTO store VALUES (?, ?, 'v')", [(ALIAS, "a"), (ALIAS, "b"), (ALIAS, "c"), (PRIMARY, "b")])
        once = "once 2026-12-24T15:00:00+00:00"
        c.executemany("INSERT INTO schedules VALUES (?, ?, ?, 'p', ?)",
                      [("s1", ALIAS, 55, "30m"), ("s2", "discord-7", 55, once), ("s3", ALIAS, 0, once),
                       ("s4", "discord-7", 0, once), ("s5", ALIAS, 55, once)])
        c.execute("INSERT INTO workspaces VALUES (?, '/tmp/ws')", (ALIAS,))


class MergeCase(test_gw2_store.StoreCase):
    """fritz.db with every identity-keyed table, a memory store, the secret
    the store tests use, and the alias linked to the primary."""

    def setUp(self):
        super().setUp()
        _build_db(self.db)
        self.chroma = os.path.join(self.folder, "chroma_store")
        self.link(**{ALIAS: PRIMARY})

    def link(self, **links):
        patcher = patch.dict(fritz_utils.IDENTITY_LINKS, links)
        patcher.start()
        self.addCleanup(patcher.stop)

    def writing(self):
        return _writing(self.db)

    def registered_before_the_link(self, typed=ALIAS, key=test_gw2_store._KEY):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {}, clear=True):
            return self.save(typed=typed, key=key)

    def dump(self):
        conn = sqlite3.connect(self.db)
        try:
            return list(conn.iterdump())
        finally:
            conn.close()

    def collection(self):
        import chromadb
        return chromadb.PersistentClient(path=self.chroma).get_or_create_collection(
            merge_identity.CHROMA_COLLECTION)

    def remember(self, namespace, text, vector=(0.1, 0.2, 0.3), doc_id=None):
        doc_id = doc_id or f"{namespace}-{text}"
        self.collection().add(ids=[doc_id], embeddings=[list(vector)], documents=[text],
                              metadatas=[{"namespace": namespace, "original_key": doc_id, "fact": text}])

    def profile(self, namespace, data, vector=(0.4, 0.5, 0.6)):
        self.collection().add(ids=[f"profile_{namespace}"], embeddings=[list(vector)],
                              documents=[json.dumps({"profile_data": json.dumps(data)})],
                              metadatas=[{"namespace": namespace, "original_key": f"profile_{namespace}",
                                          "profile_data": json.dumps(data)}])

    def survey(self, **kwargs):
        return merge_identity.survey(ALIAS, self.db, self.db, self.chroma, **kwargs)

    def merge(self, gw2_keep=None, **kwargs):
        plan = self.survey(**kwargs)
        return plan, merge_identity.apply(plan, self.db, self.db, self.chroma, gw2_keep=gw2_keep)

    def rows(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            return sorted(conn.execute(sql, params).fetchall())
        finally:
            conn.close()

    def threads(self):
        return self.rows("SELECT thread_id, checkpoint_id FROM checkpoints")

    def main(self, *argv):
        out = io.StringIO()
        with patch.object(fritz_utils, "CHAT_DB_NAME", self.db), \
                patch.object(fritz_utils, "CHROMA_DB_PATH", self.chroma), contextlib.redirect_stdout(out):
            self.addCleanup(brain_lock.release_for_tests, self.chroma)
            code = merge_identity.main([ALIAS, *argv])
        return code, out.getvalue()


class TestWho(MergeCase):

    def test_only_an_alias_the_link_names(self):
        for alias, why in (("discord-2", "does not link"), ("Discord-1", "Fritz knows"),
                           ("divora", "Fritz knows")):
            with self.subTest(alias=alias), self.assertRaises(merge_identity.Refused) as caught:
                merge_identity.linked(alias)
            self.assertIn(why, str(caught.exception))
        self.assertEqual(merge_identity.linked(ALIAS), PRIMARY)

    def test_not_through_a_chain(self):
        self.link(**{PRIMARY: "discord-3"})
        with self.assertRaises(merge_identity.Refused):
            merge_identity.linked(ALIAS)

    def test_not_while_another_is_linked_to_the_alias(self):
        """It reads as the alias, one hop: what it reads would move away."""
        self.link(**{"telegram-5": ALIAS})
        with self.assertRaises(merge_identity.Refused) as caught:
            merge_identity.linked(ALIAS)
        self.assertIn(f"telegram-5 is linked to {ALIAS}: link it to {PRIMARY} first", str(caught.exception))

    def test_a_link_to_no_identity_is_never_said_back(self):
        self.link(**{ALIAS: "web-alice PASSWORD=hunter2hunter2"})
        with self.assertRaises(merge_identity.Refused) as caught:
            merge_identity.linked(ALIAS)
        self.assertNotIn("hunter2", str(caught.exception))
        self.assertIn("not an identity", str(caught.exception))


class TestReportOnly(MergeCase):

    def test_the_counts(self):
        self.remember(ALIAS, "likes tea")
        self.remember(ALIAS, "has a cat")
        self.remember("discord-10", "someone else's")
        self.profile(ALIAS, {"interests": ["tea"]})
        self.registered_before_the_link()
        plan = self.survey()
        self.assertEqual(plan.primary, PRIMARY)
        self.assertEqual(plan.threads, [(ALIAS, PRIMARY, 3), (ALIAS + "#55", PRIMARY + "#55", 1)])
        # One of the alias's blocks the primary holds already; every relayed row moves.
        self.assertEqual((plan.blocks, plan.blocks_held, plan.self_blocks, plan.relayed, plan.relayed_left),
                         (1, 1, 1, 3, 0))
        # The key the primary has too stays: two rows of three move.
        self.assertEqual((plan.store, plan.memories, plan.profile), (2, 2, "rename"))
        self.assertEqual((plan.gw2_alias, plan.gw2_primary, plan.gw2_same_account), ("usable", "none", None))
        self.assertEqual((plan.reminders, plan.schedules_left, plan.workspace_left), (2, 1, True))

    def test_without_apply_nothing_is_written(self):
        self.remember(ALIAS, "likes tea")
        self.registered_before_the_link()
        before = self.dump(), self.collection().get(include=["metadatas"])
        code, said = self.main()
        self.assertEqual(code, 0)
        self.assertIn("Nothing was changed", said)
        self.assertEqual((self.dump(), self.collection().get(include=["metadatas"])), before)

    def test_apply_needs_a_new_folder_for_a_backup(self):
        before = self.threads()
        code, said = self.main("--apply")
        self.assertEqual((code, self.threads()), (2, before))
        self.assertIn("--backup", said)
        taken = os.path.join(self.folder, "taken")
        os.makedirs(taken)
        code, said = self.main("--apply", "--backup", taken)
        self.assertEqual((code, self.threads()), (2, before))
        self.assertIn("already", said)

    def test_no_database_is_said(self):
        os.remove(self.db)
        code, said = self.main()
        self.assertEqual(code, 2)
        self.assertIn("There is no database", said)
        self.assertFalse(os.path.exists(self.db))

    def test_not_beside_a_running_brain(self):
        before = self.threads()
        with patch.object(brain_lock, "hold", side_effect=brain_lock.BrainBusy(self.chroma, "main_discord.py")):
            code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"))
        self.assertEqual((code, self.threads()), (2, before))
        self.assertIn("Another copy of the brain", said)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "b")))


class TestConversations(MergeCase):

    def test_each_thread_takes_the_primarys_name(self):
        self.merge()
        self.assertEqual(self.threads(), [("discord-10", "c4"), ("discord-1x", "c5"), (PRIMARY, "c1"),
                                          (PRIMARY, "c2"), (PRIMARY + "#55", "c3"), (PRIMARY + "#desktop", "c6")])
        self.assertEqual(self.rows("SELECT thread_id FROM writes"), [("discord-10",), (PRIMARY,)])

    def test_never_onto_a_conversation(self):
        """The web chat's thread is the primary's own: the alias's is kept
        beside it, where /forget reaches it, never mixed into it."""
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
        self.merge()
        self.assertEqual([r for r in self.threads() if r[0].startswith(PRIMARY)],
                         [(PRIMARY, "w1"), (PRIMARY + "#55", "c3"), (PRIMARY + "#desktop", "c6"),
                          (PRIMARY + "#was-" + ALIAS, "c1"), (PRIMARY + "#was-" + ALIAS, "c2")])

    def test_or_the_alias_carries_on_and_the_primarys_goes_aside(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
        self.merge(alias_live=True)
        self.assertEqual([r for r in self.threads() if r[0].startswith(PRIMARY)],
                         [(PRIMARY, "c1"), (PRIMARY, "c2"), (PRIMARY + "#55", "c3"),
                          (PRIMARY + "#before-" + ALIAS, "w1"), (PRIMARY + "#desktop", "c6")])

    def test_a_kept_aside_thread_in_the_way_refuses_everything(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w2', 'x')", (PRIMARY + "#was-" + ALIAS,))
        before = self.threads()
        with self.assertRaises(merge_identity.Refused):
            self.survey()
        self.assertEqual(self.threads(), before)

    def test_a_channel_thread_kept_aside_keeps_its_channel(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY + "#55",))
        self.merge()
        self.assertEqual([r for r in self.threads() if r[0].startswith(PRIMARY)],
                         [(PRIMARY, "c1"), (PRIMARY, "c2"), (PRIMARY + "#55", "w1"), (PRIMARY + "#desktop", "c6"),
                          (PRIMARY + "#was-" + ALIAS + "#55", "c3")])

    def test_a_set_aside_thread_in_the_way_refuses_everything(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w2', 'x')", (PRIMARY + "#before-" + ALIAS,))
        before = self.threads()
        with self.assertRaises(merge_identity.Refused):
            self.survey(alias_live=True)
        self.assertEqual(self.threads(), before)

    def test_reachable_by_forget_afterwards(self):
        import privacy
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
        self.merge()
        where, params = privacy._sweep_where(PRIMARY)
        self.assertEqual(len(self.rows(f"SELECT 1 FROM checkpoints WHERE {where}", *params)), 5)


class TestRelay(MergeCase):

    def test_the_aliass_blocks_bind_as_the_primarys(self):
        self.merge()
        self.assertEqual(self.rows("SELECT user_id, blocked_id, label FROM relay_optouts"),
                         [("discord-9", ALIAS, "One"),                 # placed on the alias: left
                          (PRIMARY, "*", None),
                          (PRIMARY, "discord-7", "Seven, earlier")])   # the primary's own kept

    def test_every_row_s_resolved_columns_and_an_old_one_given_its_account(self):
        self.merge()
        self.assertEqual(self.rows("SELECT * FROM relay_messages"),
                         [("m1", PRIMARY, "discord-7", ALIAS, "discord-7", "hi"),
                          ("m2", "discord-7", PRIMARY, "discord-7", ALIAS, "hi"),
                          ("m3", PRIMARY, "discord-7", ALIAS, None, "hi"),    # older than the accounts
                          ("m4", "discord-8", "discord-7", "discord-8", "discord-7", "hi")])

    def test_what_forget_left_on_a_row_and_nothing_more(self):
        """A block anchor (2) keeps its sender's account for its recipient:
        given the alias, so the primary is never shown in its place. A
        scrubbed row (1) keeps none, and no forgotten row a recipient's."""
        with self.writing() as c:
            c.execute("ALTER TABLE relay_messages ADD COLUMN forgotten INTEGER NOT NULL DEFAULT 0")
            c.executemany("INSERT INTO relay_messages VALUES (?, ?, ?, NULL, NULL, '', ?)",
                          [("m5", ALIAS, "discord-7", 2), ("m6", ALIAS, "discord-7", 1),
                           ("m7", "discord-7", ALIAS, 2)])
        self.merge()
        self.assertEqual(self.rows("SELECT id, sender_id, sender_account, recipient_id, recipient_account "
                                   "FROM relay_messages WHERE id IN ('m3', 'm5', 'm6', 'm7')"),
                         [("m3", PRIMARY, ALIAS, "discord-7", None), ("m5", PRIMARY, ALIAS, "discord-7", None),
                          ("m6", PRIMARY, None, "discord-7", None), ("m7", "discord-7", None, PRIMARY, None)])


class TestTheRest(MergeCase):

    def test_the_store_and_what_is_left(self):
        self.merge()
        self.assertEqual(self.rows("SELECT namespace, key FROM store"),
                         [(ALIAS, "b"), (PRIMARY, "a"), (PRIMARY, "b"), (PRIMARY, "c")])
        # The one-off reminders go with them, set at a desk or on Discord; what /schedule add made stays.
        self.assertEqual(self.rows("SELECT id, user_id FROM schedules ORDER BY id"),
                         [("s1", ALIAS), ("s2", "discord-7"), ("s3", PRIMARY), ("s4", "discord-7"), ("s5", PRIMARY)])
        self.assertEqual(self.rows("SELECT user_id FROM workspaces"), [(ALIAS,)])

    def test_a_run_stopped_after_the_databases_says_so_and_again_finishes_it(self):
        self.remember(ALIAS, "likes tea")
        self.registered_before_the_link()
        with patch.object(merge_identity, "_move_chroma",
                          side_effect=merge_identity.Refused("The memory store went away.")), \
                self.assertRaisesRegex(merge_identity.PartWay,
                                       "went away. The conversations, the relay and the key-value store "
                                       "moved, and the Guild Wars 2 key; the memories did not all. Run "
                                       "this again"):
            self.merge()
        self.assertIn((PRIMARY, "c1"), self.threads())
        self.assertEqual(gw2_store.key_for(PRIMARY), test_gw2_store._KEY)
        _, done = self.merge()
        self.assertEqual((done["memories"], done["gw2"].outcome), (1, gw2_store.MOVE_NOTHING))
        self.assertEqual(self.collection().get(where={"namespace": ALIAS})["ids"], [])

    def test_a_part_way_stop_is_an_error_and_names_the_backup(self):
        self.registered_before_the_link()
        backup = os.path.join(self.folder, "copy")
        with patch.object(merge_identity, "_move_chroma", side_effect=merge_identity.Refused("Gone.")):
            code, out = self.main("--apply", "--backup", backup)
        self.assertEqual(code, 1)
        self.assertIn("Gone. The conversations", out)
        self.assertIn(f"The backup made before it is in {backup}.", out)

    def test_two_databases(self):
        chat = os.path.join(self.folder, "chat.db")
        _build_db(chat)
        with self.writing() as c:
            c.execute("DELETE FROM checkpoints")
        plan = merge_identity.survey(ALIAS, self.db, chat, self.chroma)
        merge_identity.apply(plan, self.db, chat, self.chroma)
        conn = sqlite3.connect(chat)
        try:
            moved = sorted(conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall())
            relayed = conn.execute("SELECT COUNT(*) FROM relay_messages WHERE sender_id = ?", (ALIAS,)).fetchone()
        finally:
            conn.close()
        self.assertNotIn((ALIAS,), moved)
        self.assertIn((PRIMARY,), moved)
        self.assertEqual(relayed, (2,))           # the chat database's own relay table: not this tool's
        self.assertEqual(self.rows("SELECT COUNT(*) FROM relay_messages WHERE sender_id = ?", ALIAS), [(0,)])

    def test_one_database_by_two_names_is_one(self):
        """Windows folds case: two connections to one file would wait on
        each other's lock until it timed out."""
        plan = self.survey()
        upper = os.path.join(os.path.dirname(self.db), os.path.basename(self.db).upper())
        if not os.path.exists(upper):
            self.skipTest("this file system tells case apart")
        merge_identity.apply(plan, self.db, upper, self.chroma)
        self.assertNotIn(ALIAS, [t for t, _ in self.threads()])
        backup = os.path.join(self.folder, "copy")
        merge_identity.back_up(backup, [self.db, upper], self.chroma)
        self.assertEqual(sorted(os.listdir(backup)), ["fritz.db"])

    def test_again_is_nothing(self):
        self.remember(ALIAS, "likes tea")
        self.registered_before_the_link()
        self.merge()
        before = self.threads(), self.rows("SELECT * FROM relay_optouts")
        plan, done = self.merge()
        self.assertEqual((plan.threads, plan.blocks, plan.memories, plan.gw2_alias), ([], 0, 0, "none"))
        self.assertEqual((done["memories"], done["gw2"].outcome), (0, gw2_store.MOVE_NOTHING))
        self.assertEqual((self.threads(), self.rows("SELECT * FROM relay_optouts")), before)


class TestMemories(MergeCase):

    def test_in_place_and_the_vectors_untouched(self):
        self.remember(ALIAS, "likes tea", vector=(0.7, 0.1, 0.2))
        self.remember("discord-10", "someone else's")
        before = self.collection().get(ids=[f"{ALIAS}-likes tea"], include=["embeddings", "documents"])
        self.merge()
        got = self.collection().get(ids=[f"{ALIAS}-likes tea"], include=["metadatas", "embeddings", "documents"])
        self.assertEqual(got["metadatas"][0], {"namespace": PRIMARY, "original_key": f"{ALIAS}-likes tea",
                                               "fact": "likes tea"})
        self.assertEqual([round(v, 4) for v in got["embeddings"][0]], [round(v, 4) for v in before["embeddings"][0]])
        self.assertEqual(got["documents"], before["documents"])
        other = self.collection().get(ids=["discord-10-someone else's"], include=["metadatas"])
        self.assertEqual(other["metadatas"][0]["namespace"], "discord-10")

    def test_more_than_a_batch(self):
        for i in range(7):
            self.remember(ALIAS, f"fact {i}")
        collection, sizes = self.collection(), []
        real_update = collection.update

        def update(ids, metadatas):
            sizes.append(len(ids))
            # The whole metadata each time, so a store that replaces it on
            # update loses nothing.
            self.assertTrue(all(m.keys() == {"namespace", "original_key", "fact"} for m in metadatas))
            return real_update(ids=ids, metadatas=metadatas)

        collection.update = update
        with patch.object(merge_identity, "_collection",
                          lambda path: (collection, 3) if os.path.isdir(path) else None):
            _, done = self.merge()
        self.assertEqual(done["memories"], 7)
        self.assertEqual(sizes, [3, 3, 1])
        self.assertEqual(self.collection().get(where={"namespace": ALIAS})["ids"], [])

    def test_a_batch_is_no_more_than_chroma_or_sqlite_takes(self):
        """SQLite takes 32,766 variables to a statement; chromadb says its own."""
        self.remember(ALIAS, "likes tea")
        self.assertEqual(merge_identity._collection(self.chroma)[1], merge_identity._CHROMA_BATCH)
        with patch.object(merge_identity, "_CHROMA_BATCH", 2):
            self.assertEqual(merge_identity._collection(self.chroma)[1], 2)
        with patch("chromadb.api.client.Client.get_max_batch_size", return_value=1):
            self.assertEqual(merge_identity._collection(self.chroma)[1], 1)

    def test_the_profile_renamed_with_its_vector(self):
        self.profile(ALIAS, {"interests": ["tea"], "interaction_count": 4})
        _, done = self.merge()
        self.assertEqual(done["memories"], 0)          # a profile is not a memory
        got = self.collection().get(ids=[f"profile_{PRIMARY}"], include=["metadatas", "embeddings"])
        self.assertEqual(got["metadatas"][0]["namespace"], PRIMARY)
        self.assertEqual(got["metadatas"][0]["original_key"], f"profile_{PRIMARY}")
        self.assertEqual([round(v, 4) for v in got["embeddings"][0]], [0.4, 0.5, 0.6])
        self.assertEqual(self.collection().get(ids=[f"profile_{ALIAS}"])["ids"], [])

    def test_the_profile_merged_into_the_primarys(self):
        self.profile(PRIMARY, {"interests": ["chess", "tea"], "communication_style": "brief",
                               "interaction_count": 20, "relationship_level": "familiar"}, vector=(0.9, 0.9, 0.9))
        self.profile(ALIAS, {"interests": ["tea", "raids"], "communication_style": "chatty",
                             "notes": "plays Guardian", "interaction_count": 9, "relationship_level": "acquaintance"})
        self.merge()
        got = self.collection().get(ids=[f"profile_{PRIMARY}"], include=["metadatas", "embeddings"])
        self.assertEqual(json.loads(got["metadatas"][0]["profile_data"]),
                         {"interests": ["chess", "tea", "raids"], "communication_style": "brief",
                          "notes": "plays Guardian", "interaction_count": 29, "relationship_level": "trusted"})
        self.assertEqual([round(v, 4) for v in got["embeddings"][0]], [0.9, 0.9, 0.9])
        self.assertEqual(self.collection().get(ids=[f"profile_{ALIAS}"])["ids"], [])

    def test_stopped_between_the_merge_and_the_delete(self):
        """Run again, it finishes: the interactions are not added twice."""
        self.profile(PRIMARY, {"interests": ["chess"], "interaction_count": 20})
        self.profile(ALIAS, {"interests": ["raids"], "interaction_count": 9})
        plan = self.survey()
        collection = self.collection()
        with patch.object(type(collection), "delete", side_effect=RuntimeError("stopped")), \
                self.assertRaises(RuntimeError):
            merge_identity._move_chroma((collection, 100), plan)
        self.assertEqual(self.survey().profile, "finish")
        self.merge()
        got = self.collection().get(ids=[f"profile_{PRIMARY}"], include=["metadatas"])
        self.assertEqual(json.loads(got["metadatas"][0]["profile_data"]),
                         {"interests": ["chess", "raids"], "interaction_count": 29,
                          "relationship_level": "trusted"})
        self.assertEqual(self.collection().get(ids=[f"profile_{ALIAS}"])["ids"], [])

    def test_stopped_between_the_copy_and_the_delete(self):
        self.profile(ALIAS, {"interests": ["raids"], "interaction_count": 9})
        plan = self.survey()
        collection = self.collection()
        with patch.object(type(collection), "delete", side_effect=RuntimeError("stopped")), \
                self.assertRaises(RuntimeError):
            merge_identity._move_chroma((collection, 100), plan)
        self.merge()
        got = self.collection().get(ids=[f"profile_{PRIMARY}"], include=["metadatas"])
        self.assertEqual(json.loads(got["metadatas"][0]["profile_data"]),
                         {"interests": ["raids"], "interaction_count": 9})

    def test_a_new_profile_of_the_aliass_is_merged_again(self):
        """After the link was taken away and put back: a profile the primary
        does not hold yet is merged, not taken for the one it holds."""
        self.profile(ALIAS, {"interests": ["raids"], "interaction_count": 9})
        self.merge()
        self.profile(ALIAS, {"interests": ["fishing"], "interaction_count": 2})
        self.assertEqual(self.survey().profile, "merge")
        self.merge()
        got = self.collection().get(ids=[f"profile_{PRIMARY}"], include=["metadatas"])
        self.assertEqual(json.loads(got["metadatas"][0]["profile_data"])["interaction_count"], 11)

    def test_the_levels_are_agent_tools(self):
        import agent_tools
        self.assertEqual(tuple(agent_tools._RELATIONSHIP_LEVELS), merge_identity._RELATIONSHIP_LEVELS)
        for one, other, level in ((20, 5, "trusted"), (20, 4, "familiar"), (0, 0, "stranger")):
            merged = merge_identity.merge_profiles({"interaction_count": one}, {"interaction_count": other})
            self.assertEqual(merged["relationship_level"], level)

    def test_no_memory_store_is_nothing(self):
        self.assertFalse(os.path.exists(self.chroma))
        _, done = self.merge()
        self.assertEqual(done["memories"], 0)


class TestTheKey(MergeCase):

    def test_it_opens_as_the_primarys(self):
        self.registered_before_the_link()
        _, done = self.merge()
        self.assertEqual(done["gw2"].outcome, gw2_store.MOVE_MOVED)
        self.assertEqual(gw2_store.key_for(PRIMARY), test_gw2_store._KEY)
        self.assertIsNone(gw2_store.status(ALIAS))

    def test_both_held_refuses_before_anything_moves(self):
        self.registered_before_the_link()
        self.registered_before_the_link(PRIMARY, test_gw2_store._KEY2)
        before = self.threads()
        code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"))
        self.assertEqual((code, self.threads()), (2, before))
        self.assertIn("--gw2-keep", said)
        # The copy is made before anything is opened, so it is there; said.
        self.assertIn(f"the backup in {os.path.join(self.folder, 'b')} can go", said)

    def test_both_held_and_the_alias_kept(self):
        self.registered_before_the_link()
        self.registered_before_the_link(PRIMARY, test_gw2_store._KEY2)
        code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"), "--gw2-keep", "alias")
        self.assertEqual(code, 0, said)
        self.assertEqual(gw2_store.key_for(PRIMARY), test_gw2_store._KEY)
        self.assertIn("not revoked", said)


    def test_a_refused_one_moves_refused(self):
        self.registered_before_the_link()
        with self.writing() as c:
            c.execute("UPDATE gw2_keys SET status = 'rejected'")
        self.assertEqual(self.survey().gw2_alias, "rejected")
        _, done = self.merge()
        self.assertEqual(done["gw2"].outcome, gw2_store.MOVE_MOVED)
        self.assertEqual(gw2_store.status(PRIMARY).status, "rejected")

    def test_one_nothing_opens_is_left_and_the_rest_moves(self):
        with patch.object(fritz_utils, "GW2_KEY_SECRET", "t" * 40), patch.object(secret_box, "_BOX", None):
            self.registered_before_the_link()
        self.assertEqual(self.survey().gw2_alias, "unopenable")
        code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"))
        self.assertEqual(code, 0, said)
        self.assertIn("as no secret here opens it", said)
        self.assertNotIn("/gw2 forget", said)
        self.assertEqual(self.rows("SELECT user_id FROM gw2_keys"), [(ALIAS,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", PRIMARY), [(2,)])

    def test_with_no_secret_at_all(self):
        """No key to move needs no secret; a key with none loading is
        refused, as whether it opens cannot be told (another Windows account,
        or GW2_KEY_SECRET unset here)."""
        self.registered_before_the_link(PRIMARY, test_gw2_store._KEY2)
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None):
            self.assertEqual(self.survey().gw2_primary, gw2_store.MOVE_UNKNOWN)
        self.registered_before_the_link()
        before = self.threads()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None):
            code, said = self.main("--apply", "--backup", os.path.join(self.folder, "c"))
        self.assertEqual(code, 2, said)
        self.assertIn("no Guild Wars 2 secret loads here", said)
        self.assertEqual((self.threads(), self.rows("SELECT user_id FROM gw2_keys")), (before, [(ALIAS,), (PRIMARY,)]))

    def test_nobody_else_s_key_is_touched(self):
        other = self.registered_before_the_link("discord-10", test_gw2_store._KEY2)
        self.registered_before_the_link()
        _, done = self.merge()
        self.assertEqual(done["gw2"].outcome, gw2_store.MOVE_MOVED)
        self.assertEqual(gw2_store.key_for("discord-10"), test_gw2_store._KEY2)
        self.assertEqual(gw2_store.status("discord-10"), other)


class TestAKeyAnotherLinkFiled(MergeCase):
    """A row filed through a link that no longer holds is the person's who
    typed it (gw2_store's rule): never moved, never deleted to make room."""

    def test_under_the_alias_it_stays(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-55": ALIAS}, clear=True):
            self.save(typed="discord-55")
        plan, done = self.merge()
        self.assertEqual(plan.gw2_alias, gw2_store.MOVE_NOT_THEIRS)
        self.assertEqual(done["gw2"].outcome, gw2_store.MOVE_NOT_THEIRS)
        self.assertEqual(self.rows("SELECT user_id, typed_id FROM gw2_keys"), [(ALIAS, "discord-55")])
        self.assertIsNone(gw2_store.key_for(PRIMARY))
        # The store's own guard, asked directly: left, whatever is kept.
        for keep in (None, "alias", "primary"):
            self.assertEqual(gw2_store.move(ALIAS, PRIMARY, keep=keep).outcome, gw2_store.MOVE_NOT_THEIRS)
        self.assertEqual(self.rows("SELECT user_id, typed_id FROM gw2_keys"), [(ALIAS, "discord-55")])

    def test_one_needs_no_secret(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-55": ALIAS}, clear=True):
            self.save(typed="discord-55")
        with patch.object(gw2_store.secret_box, "current_id", return_value=None), \
                patch.object(gw2_store.secret_box, "current", return_value=None):
            plan, done = self.merge()
        self.assertEqual(done["gw2"].outcome, gw2_store.MOVE_NOT_THEIRS)

    def test_under_the_primary_it_is_not_cleared_for_the_alias_s(self):
        self.registered_before_the_link()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-55": PRIMARY}, clear=True):
            self.save(typed="discord-55", key=test_gw2_store._KEY2)
        plan = self.survey()
        self.assertEqual((plan.gw2_alias, plan.gw2_primary, plan.gw2_same_account),
                         ("usable", gw2_store.MOVE_NOT_THEIRS, None))
        before = self.dump()
        code, out = self.main("--apply", "--backup", os.path.join(self.folder, "copy"), "--gw2-keep", "alias")
        self.assertEqual(code, 2)
        self.assertIn("another person's, which moving the alias's would delete", out)
        self.assertEqual(self.dump(), before)
        with self.assertRaises(ValueError):
            gw2_store.move(ALIAS, PRIMARY, keep="alias")

    def test_said_in_the_report(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-55": ALIAS}, clear=True):
            self.save(typed="discord-55")
        code, out = self.main()
        self.assertEqual(code, 0)
        self.assertIn("the alias has one filed there through a link that no longer holds", out)


class TestTheKeyUnderASecretFile(MergeCase):

    secret = None

    def test_never_under_a_secret_another_process_took_back(self):
        """Read from the file again inside the move: a box this process
        still holds may name a secret whose file is gone, and a key sealed
        under it would open for nobody after the next start."""
        self.registered_before_the_link()
        plan = self.survey()
        os.remove(self.secret_path)
        with self.assertRaisesRegex(merge_identity.PartWay, "stopped loading part way .* the key and the "
                                    "memories did not all. Run this again"):
            merge_identity.apply(plan, self.db, self.db, self.chroma)
        self.assertEqual(self.rows("SELECT user_id FROM gw2_keys"), [(ALIAS,)])


class TestAllOrNothing(MergeCase):

    def test_conversations_never_meet(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w2', 'x')", (ALIAS + "#was-" + ALIAS,))
        before = self.threads()
        with self.assertRaises(merge_identity.Refused):
            self.survey()
        self.assertEqual(self.threads(), before)

    def test_a_failure_part_way_moves_nothing_in_fritz_db(self):
        before = self.dump()
        plan = self.survey()
        with patch.object(merge_identity, "_move_store", side_effect=sqlite3.OperationalError("disk")), \
                self.assertRaises(sqlite3.OperationalError):
            merge_identity.apply(plan, self.db, self.db, self.chroma)
        self.assertEqual(self.dump(), before)


class TestTheWholeRun(MergeCase):

    def test_backed_up_then_moved(self):
        self.remember(ALIAS, "likes tea")
        self.registered_before_the_link()
        backup = os.path.join(self.folder, "backup")
        code, said = self.main("--apply", "--backup", backup)
        self.assertEqual(code, 0, said)
        self.assertIn("Start Fritz", said)
        copy = sqlite3.connect(os.path.join(backup, "fritz.db"))
        try:
            self.assertEqual(copy.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
                                          (ALIAS,)).fetchone()[0], 2)
            self.assertEqual(copy.execute("SELECT user_id FROM gw2_keys").fetchall(), [(ALIAS,)])
        finally:
            copy.close()
        self.assertTrue(os.path.isdir(os.path.join(backup, "chroma_store")))
        self.assertFalse(os.path.exists(os.path.join(backup, "chroma_store", "brain.lock")))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", ALIAS), [(0,)])
        self.assertEqual(gw2_store.key_for(PRIMARY), test_gw2_store._KEY)
        self.assertEqual(self.collection().get(where={"namespace": PRIMARY})["ids"], [f"{ALIAS}-likes tea"])

    def test_says_counts_not_contents(self):
        self.remember(ALIAS, "a private fact")
        self.registered_before_the_link()
        _, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"))
        for private in ("a private fact", test_gw2_store._KEY, test_gw2_store._KEY[:36], "Zojja", "E8F9"):
            self.assertNotIn(private, said)



class TestWhereThingsAre(MergeCase):

    def test_a_folder_with_a_hash_in_its_name(self):
        """'#' ends a URI: unescaped, SQLite would open (and make) another file."""
        folder = os.path.join(self.folder, "a#b%c")   # no "?": Windows refuses it in a name
        os.makedirs(folder)
        db = os.path.join(folder, "fritz.db")
        _build_db(db)
        plan = merge_identity.survey(ALIAS, db, db, self.chroma)
        self.assertEqual(len(plan.threads), 2)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "a")), "a file made where the URI was cut")

    def test_two_databases_of_one_name_are_both_backed_up(self):
        elsewhere = os.path.join(self.folder, "chat")
        os.makedirs(elsewhere)
        chat = os.path.join(elsewhere, "fritz.db")
        _build_db(chat)
        self.remember(ALIAS, "likes tea")
        backup = os.path.join(self.folder, "b")
        merge_identity.back_up(backup, [self.db, chat, self.db], self.chroma)
        self.assertEqual(sorted(n for n in os.listdir(backup) if n.endswith(".db")), ["fritz-2.db", "fritz.db"])
        copied = os.path.join(backup, "chroma_store")
        self.assertTrue(any(files for _, _, files in os.walk(copied)), "the memory store's files were copied")

    def test_a_relative_backup_is_where_the_command_was_run(self):
        with patch.object(merge_identity, "_STARTED_IN", self.folder):
            code, said = self.main("--apply", "--backup", "relative-backup")
        self.assertEqual(code, 0, said)
        self.assertTrue(os.path.isdir(os.path.join(self.folder, "relative-backup")))

    def test_never_inside_fritz_s_folder(self):
        with patch.object(merge_identity, "_HERE", self.folder):
            code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"))
        self.assertEqual(code, 2, said)
        self.assertIn("inside Fritz's folder", said)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "b")))

    def test_a_memory_store_that_will_not_open_is_refused(self):
        self.remember(ALIAS, "likes tea")
        with patch("chromadb.PersistentClient") as client:
            client.return_value.get_collection.side_effect = RuntimeError("database disk image is malformed")
            with self.assertRaises(merge_identity.Refused) as caught:
                self.survey()
        self.assertIn("would not open (RuntimeError). Nothing was moved.", str(caught.exception))

    def test_the_alias_s_conversation_carried_on_from_the_command(self):
        with self.writing() as c:
            c.execute("INSERT INTO checkpoints VALUES (?, '', 'w1', 'x')", (PRIMARY,))
        code, said = self.main("--apply", "--backup", os.path.join(self.folder, "b"), "--alias-conversation-live")
        self.assertEqual(code, 0, said)
        self.assertIn(f"Conversation {PRIMARY} (1 rows) -> {PRIMARY}#before-{ALIAS}: set aside", said)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", PRIMARY), [(2,)])


if __name__ == "__main__":
    unittest.main()
