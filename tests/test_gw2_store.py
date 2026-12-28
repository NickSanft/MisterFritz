"""gw2_store: plans/15-guild-wars-2.md, G3 and G4.

A database of each test's own. The secret is the environment's unless a test
is about the file one, which runs with secret_box's DPAPI stood in for by the
same reversible fake test_secret_box uses.
"""
import contextlib
import dataclasses
import io
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import MagicMock, patch

import httpx

import fritz_utils
import gw2_client
import gw2_store
import secret_box
from observability import METRICS

# Made up, in a Guild Wars 2 API key's shape: 8-4-4-4-20-4-4-4-12 hex.
_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"
_KEY2 = "1111AAAA-2222-3333-4444-5555666677778888BBBB-9999-AAAA-BBBB-CCCCDDDDEE01"
_SCOPES = ("wallet", "account", "characters")
_ACCOUNT = {"account_guid": "00000000-1111-2222-3333-444444444444", "account_name": "Zojja.1234"}
_SECRET = "s" * 40


def _fake_protect(raw: bytes) -> bytes:
    return b"FAKE" + bytes(b ^ 0x5A for b in raw)


def _fake_unprotect(blob: bytes) -> bytes | None:
    if not blob.startswith(b"FAKE"):
        return None
    return bytes(b ^ 0x5A for b in blob[4:])


def churn(case, seed, *, forget, replace, people=40, rounds=4):
    """Forty people saving and forgetting keys in a random order. Returns the
    dead ciphertexts found in fritz.db or fritz.db-wal after any step."""
    import random
    rng = random.Random(seed)
    folder = tempfile.mkdtemp(prefix="fritz-gw2-churn-")
    case.addCleanup(shutil.rmtree, folder, True)
    db = os.path.join(folder, "fritz.db")
    scopes = sorted(fritz_utils.GW2_SCOPES)

    def key():
        return "-".join("".join(rng.choice("0123456789ABCDEF") for _ in range(n))
                        for n in (8, 4, 4, 4, 20, 4, 4, 4, 12))

    def files() -> bytes:
        held = b""
        for path in (db, db + "-wal"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    held += f.read()
        return held

    with patch.object(fritz_utils, "SCHEDULE_DB", db):
        names = [f"discord-{i:04d}" + "x" * rng.randint(0, 40) for i in range(people)]
        live, dead = {}, []
        for _ in range(rounds):
            for user in rng.sample(names, len(names)):
                if user in live and rng.random() < forget:
                    case.assertTrue(gw2_store.forget(user).dropped)
                    dead.append(live.pop(user))
                elif user in live and not replace:
                    continue
                else:
                    permissions = rng.sample(scopes, rng.randint(1, len(scopes)))
                    gw2_store.save(user, key(), account_guid="g" * rng.randint(1, 36),
                                   account_name="n" * rng.randint(3, 30), permissions=permissions)
                    conn = sqlite3.connect(db)
                    try:
                        ciphertext = conn.execute("SELECT ciphertext FROM gw2_keys WHERE user_id = ?",
                                                  (user,)).fetchone()[0]
                    finally:
                        conn.close()
                    if user in live:
                        dead.append(live[user])
                    live[user] = ciphertext
                held = files()
                leaked = [gone for gone in dead if gone.encode() in held]
                if leaked:
                    return leaked
        conn = sqlite3.connect(db)
        try:
            case.assertEqual(sorted(r[0] for r in conn.execute("SELECT ciphertext FROM gw2_keys")),
                             sorted(live.values()))
        finally:
            conn.close()
    return []


class StoreCase(unittest.TestCase):
    """A fresh fritz.db, GW2 on, no links, and a secret from the environment."""

    secret = _SECRET

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="fritz-gw2-")
        # First, so it goes last: after whatever has its files open.
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.db = os.path.join(self.folder, "fritz.db")
        self.secret_path = os.path.join(self.folder, "secret", "gw2-secret.bin")
        for target, attr, value in (
                (fritz_utils, "SCHEDULE_DB", self.db), (fritz_utils, "GW2_ENABLED", True),
                (fritz_utils, "GW2_KEY_SECRET", self.secret),
                (secret_box, "SECRET_PATH", self.secret_path), (secret_box, "_BOX", None),
                (secret_box, "_WINDOWS", True), (secret_box, "_protect", _fake_protect),
                (secret_box, "_unprotect", _fake_unprotect),
                (gw2_store, "_CHECKPOINT_PAUSE_S", 0)):
            patcher = patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        links = patch.dict(fritz_utils.IDENTITY_LINKS, {}, clear=True)
        links.start()
        self.addCleanup(links.stop)

    def save(self, typed="discord-1", key=_KEY, permissions=_SCOPES, **account):
        return gw2_store.save(typed, key, permissions=permissions, **{**_ACCOUNT, **account})

    def tables(self) -> set[str]:
        if not os.path.exists(self.db):
            return set()
        with sqlite3.connect(self.db) as conn:
            return {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def column(self, sql, *params):
        conn = sqlite3.connect(self.db)
        try:
            return [row[0] for row in conn.execute(sql, params)]
        finally:
            conn.close()

    def hold_the_database_open(self):
        """An idle connection that has read once, like the brain's own: while
        it is open, closing the store's does not checkpoint the WAL away."""
        idle = sqlite3.connect(self.db)
        idle.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        self.addCleanup(idle.close)
        return idle

    def files(self) -> bytes:
        held = b""
        for path in (self.db, self.db + "-wal"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    held += f.read()
        return held

    def lose_the_secret(self):
        """A new Windows profile: the file gone, and a fresh process."""
        os.remove(self.secret_path)
        patcher = patch.object(secret_box, "_BOX", None)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestNothingUntilAKey(StoreCase):
    """/forget all and /export ask everybody, so the readers must never make
    GW2 appear: neither fritz.db nor its tables."""

    def readers_find_nothing(self):
        self.assertIsNone(gw2_store.status("discord-1"))
        self.assertIsNone(gw2_store.key_for("discord-1"))
        self.assertFalse(gw2_store.held("discord-1"))
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(False, True))
        self.assertEqual(gw2_store.export("discord-1"), {"registered": False, "keys": [], "goals": []})

    def test_with_no_database(self):
        self.readers_find_nothing()
        self.assertFalse(os.path.exists(self.db))

    def test_with_a_database_but_no_tables(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE workspaces (user_id TEXT)")
        self.readers_find_nothing()
        self.assertEqual(self.tables(), {"workspaces"})

    def test_saving_is_refused_while_the_flag_is_off(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False), self.assertRaises(RuntimeError):
            self.save()
        self.assertFalse(os.path.exists(self.db))

    def test_the_first_key_makes_them(self):
        self.save()
        self.assertLessEqual({"gw2_keys", "gw2_meta"}, self.tables())

    def test_an_empty_id_is_nobody(self):
        self.save()
        self.assertIsNone(gw2_store.status(""))
        self.assertIsNone(gw2_store.key_for(""))
        self.assertFalse(gw2_store.held(""))
        self.assertEqual(gw2_store.forget(""), gw2_store.Forgot(False, True))
        self.assertEqual(gw2_store.export(""), {"registered": False, "keys": [], "goals": []})
        self.assertEqual(len(self.column("SELECT user_id FROM gw2_keys")), 1)


class TestSaving(StoreCase):

    def test_what_is_kept(self):
        row = self.save()
        self.assertEqual((row.user_id, row.typed_id, row.key_hint, row.status, row.fail_count,
                          row.first_fail_at), ("discord-1", "discord-1", "E8F9", "active", 0, None))
        self.assertEqual(row.permissions, ("account", "characters", "wallet"))
        self.assertEqual((row.account_guid, row.account_name), (_ACCOUNT["account_guid"], "Zojja.1234"))
        self.assertEqual(row.secret_id, secret_box.current_id())
        self.assertEqual(row.created_at, row.updated_at)
        self.assertEqual(gw2_store.status("discord-1"), row)

    def test_the_key_is_sealed_and_only_key_for_opens_it(self):
        row = self.save()
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY)
        self.assertNotIn("ciphertext", gw2_store.Row.__dataclass_fields__)
        self.assertNotIn(_KEY, repr(row))
        stored = self.column("SELECT ciphertext FROM gw2_keys")[0]
        self.assertNotIn(_KEY.lower(), stored.lower())
        self.assertEqual(secret_box.current().open(stored, "discord-1"), _KEY)
        for path in (self.db, self.db + "-wal"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    self.assertNotIn(_KEY[:36].encode(), f.read().upper())

    def test_only_a_key_is_sealed(self):
        for junk in (" " + _KEY, _KEY + "\n", _KEY[:-1], _KEY.replace("-", " - ", 1), "hunter2", None):
            with self.subTest(junk=junk), self.assertRaises(ValueError) as caught:
                self.save(key=junk)
            self.assertNotIn("0A1B2C3D", str(caught.exception))
        with self.assertRaises(ValueError):
            self.save(permissions=("account", "Zojja"))
        with self.assertRaises(ValueError):
            self.save(typed="")
        self.assertIsNone(gw2_store.status("discord-1"))

    def test_a_lower_case_key_is_a_key(self):
        self.save(key=_KEY.lower())
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY.lower())

    def test_saving_again_replaces_it(self):
        first = self.save()
        second = self.save(key=_KEY2, permissions=("account",), account_name="Zojja.5678")
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["discord-1"])
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY2)
        self.assertEqual((second.key_hint, second.permissions, second.account_name),
                         ("EE01", ("account",), "Zojja.5678"))
        self.assertGreater(second.rev, first.rev)

    def test_a_replaced_key_is_checkpointed_out_of_the_wal(self):
        """With another connection open, as the brain always has one: the
        last connection to close checkpoints by itself, which hid this."""
        self.save()
        old = self.column("SELECT ciphertext FROM gw2_keys")[0]
        self.hold_the_database_open()
        self.save(key=_KEY2)
        self.assertEqual(os.path.getsize(self.db + "-wal"), 0)
        self.assertNotIn(old.encode(), self.files())

    def test_a_failing_row_saved_again_is_cleared(self):
        self.save()
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE gw2_keys SET status = 'rejected', fail_count = 3, first_fail_at = 'then'")
        row = self.save()
        self.assertEqual((row.status, row.fail_count, row.first_fail_at), ("active", 0, None))


class TestRevOnlyGrows(StoreCase):

    def test_across_forget_and_register_again(self):
        revs = [self.save().rev, self.save(key=_KEY2).rev]
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        revs.append(self.save().rev)
        revs.append(self.save(typed="discord-2").rev)
        self.assertEqual(revs, sorted(set(revs)), revs)
        self.assertGreater(self.column("SELECT next_rev FROM gw2_meta")[0], revs[-1])

    def test_a_forget_takes_one(self):
        before = self.save().rev
        gw2_store.forget("discord-1")
        self.assertEqual(self.column("SELECT next_rev FROM gw2_meta")[0], before + 2)
        gw2_store.forget("discord-1")                     # nothing to delete: nothing taken
        self.assertEqual(self.column("SELECT next_rev FROM gw2_meta")[0], before + 2)


class TestUsable(StoreCase):

    def test_active_under_the_secret_that_loads(self):
        row = self.save()
        self.assertTrue(row.usable(row.secret_id))
        self.assertFalse(row.usable(None))
        self.assertFalse(row.usable("0" * 8))
        self.assertFalse(gw2_store.Row(**{**row.__dict__, "status": "rejected"}).usable(row.secret_id))

    def test_key_for_fails_closed(self):
        self.save()
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE gw2_keys SET status = 'rejected'")
        self.assertIsNone(gw2_store.key_for("discord-1"))

    def test_another_secret_opens_nothing(self):
        self.save()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", "t" * 40), patch.object(secret_box, "_BOX", None):
            self.assertIsNone(gw2_store.key_for("discord-1"))
            self.assertFalse(gw2_store.status("discord-1").usable(secret_box.current_id()))
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None), \
                patch.object(secret_box, "_WINDOWS", False):
            self.assertIsNone(gw2_store.key_for("discord-1"))

    def test_a_row_moved_to_another_owner_opens_nothing(self):
        """The seal names its owner: a row copied under another id is junk."""
        self.save()
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE gw2_keys SET user_id = 'discord-2'")
        self.assertIsNone(gw2_store.key_for("discord-2"))


class TestSecureDeleteOnEveryConnection(StoreCase):

    def test_every_operation(self):
        real = sqlite3.connect
        opened = []

        def connect(*args, **kwargs):
            conn = real(*args, **kwargs)
            said = []
            conn.set_trace_callback(said.append)
            opened.append(said)
            return conn

        self.save(typed="discord-9")
        for name, call in (("save", self.save), ("status", lambda: gw2_store.status("discord-1")),
                           ("key_for", lambda: gw2_store.key_for("discord-1")),
                           ("held", lambda: gw2_store.held("discord-1")),
                           ("export", lambda: gw2_store.export("discord-1")),
                           ("forget", lambda: gw2_store.forget("discord-1"))):
            opened.clear()
            with self.subTest(name=name), patch.object(gw2_store.sqlite3, "connect", connect):
                call()
                self.assertTrue(opened)
                for said in opened:
                    self.assertEqual(said[0], "PRAGMA secure_delete=ON")


class TestForget(StoreCase):

    def test_it_goes(self):
        self.save()
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(True, True))
        self.assertIsNone(gw2_store.status("discord-1"))
        self.assertFalse(gw2_store.held("discord-1"))
        self.assertEqual(self.column("SELECT COUNT(*) FROM gw2_keys"), [0])

    def test_it_goes_from_the_file_and_the_wal(self):
        self.save(account_name="SentinelAccount.9876")
        ciphertext = self.column("SELECT ciphertext FROM gw2_keys")[0]
        self.hold_the_database_open()
        self.assertIn(ciphertext.encode(), self.files())
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(True, True))
        self.assertEqual(os.path.getsize(self.db + "-wal"), 0)
        held = self.files()
        for gone in (ciphertext, "SentinelAccount.9876", _ACCOUNT["account_guid"]):
            self.assertNotIn(gone.encode(), held)

    # Seeds found by turning _rebuild off and searching: each leaves a dead
    # ciphertext in a live page without it. Forgets alone and replacements
    # alone, so neither path's rebuild can stand in for the other's.
    FORGET_SEEDS = (6, 9)
    REPLACE_SEEDS = (4, 28)

    def test_nothing_forgotten_outlives_it_in_a_live_page(self):
        """secure_delete zeroes a deleted cell and a freed page, never the
        unused space inside a page still in use. Once the table spans a few
        pages, rebalancing re-lays cells out and leaves the old bytes there:
        a forgotten key's ciphertext, account name and GUID, still in
        fritz.db. Found by review at about 40 people."""
        for seed in self.FORGET_SEEDS:
            with self.subTest(seed=seed):
                self.assertEqual(churn(self, seed, forget=0.5, replace=False), [])

    def test_nothing_replaced_outlives_it_in_a_live_page(self):
        for seed in self.REPLACE_SEEDS:
            with self.subTest(seed=seed):
                self.assertEqual(churn(self, seed, forget=0.0, replace=True), [])

    def test_nobody_elses_goes(self):
        self.save()
        self.save(typed="discord-2")
        self.assertEqual(gw2_store.forget("discord-2"), gw2_store.Forgot(True, True))
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY)

    def test_a_reader_holding_the_wal_is_reported_not_hidden(self):
        self.save()
        reader = sqlite3.connect(self.db)
        self.addCleanup(reader.close)
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM gw2_keys").fetchone()
        busy = METRICS.snapshot()["counters"].get("gw2.forget.wal_busy", 0)
        with self.assertLogs("gw2_store", "WARNING") as logs:
            self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(True, False))
        self.assertEqual(METRICS.snapshot()["counters"]["gw2.forget.wal_busy"], busy + 1)
        self.assertNotIn("discord-1", " ".join(logs.output))
        reader.rollback()
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(False, True))


class TestWhoIsWho(StoreCase):
    """One hop through IDENTITY_LINKS at each entry, and the id as typed."""

    def link(self, **links):
        patcher = patch.dict(fritz_utils.IDENTITY_LINKS, {k.replace("_", "-"): v for k, v in links.items()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_chain_is_followed_one_hop(self):
        self.link(discord_1="discord-2", discord_2="discord-3")
        row = self.save(typed="discord-1")
        self.assertEqual((row.user_id, row.typed_id), ("discord-2", "discord-1"))
        self.assertEqual(gw2_store.status("discord-2"), row)          # resolved ids are not resolved again
        self.assertIsNone(gw2_store.status("discord-3"))
        self.assertEqual(gw2_store.key_for("discord-2"), _KEY)
        self.save(typed="discord-3", key=_KEY2)                         # discord-3's own
        self.assertEqual([k["key_ends_in"] for k in gw2_store.export("discord-1")["keys"]], ["E8F9"])
        self.assertTrue(gw2_store.held("discord-1"))
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["discord-3"])
        self.assertEqual(gw2_store.key_for("discord-3"), _KEY2)

    def test_the_alias_forgets_the_row_its_link_registered(self):
        self.link(discord_1="discord-2")
        self.save(typed="discord-2")
        self.assertTrue(gw2_store.held("discord-1"))
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        self.assertIsNone(gw2_store.status("discord-2"))

    def test_a_row_made_before_a_link_is_still_its_accounts(self):
        self.save(typed="discord-1")
        self.link(discord_1="discord-2")
        self.assertTrue(gw2_store.export("discord-1")["registered"])
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        self.assertEqual(self.column("SELECT COUNT(*) FROM gw2_keys"), [0])

    def test_a_row_whose_link_changed_is_still_its_accounts(self):
        """Filed under B through A->B; the link is now A->C. Only the id as
        typed still finds it, and it is A's."""
        self.link(discord_1="discord-2")
        self.save(typed="discord-1")
        self.link(discord_1="discord-3")
        self.assertTrue(gw2_store.held("discord-1"))
        self.assertEqual([k["key_ends_in"] for k in gw2_store.export("discord-1")["keys"]], ["E8F9"])
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        self.assertEqual(self.column("SELECT COUNT(*) FROM gw2_keys"), [0])

    def test_registering_again_through_a_link_replaces_the_old_row(self):
        self.save(typed="discord-1")
        self.link(discord_1="discord-2")
        self.save(typed="discord-1", key=_KEY2)
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["discord-2"])
        self.assertEqual(gw2_store.key_for("discord-2"), _KEY2)


class TestExport(StoreCase):

    def test_everything_held_but_the_key(self):
        self.save()
        exported = gw2_store.export("discord-1")
        self.assertTrue(exported["registered"])
        (entry,) = exported["keys"]
        self.assertEqual(set(entry), {"key_ends_in", "permissions", "status", "account_name", "account_guid",
                                      "registered_at", "updated_at", "checked_at", "failures", "failing_since"})
        self.assertEqual((entry["key_ends_in"], entry["account_name"], entry["account_guid"], entry["status"]),
                         ("E8F9", "Zojja.1234", _ACCOUNT["account_guid"], "active"))
        self.assertEqual(entry["permissions"], ["account", "characters", "wallet"])
        written = json.dumps(exported)
        ciphertext = self.column("SELECT ciphertext FROM gw2_keys")[0]
        for never in (_KEY, _KEY[:36], ciphertext):
            self.assertNotIn(never.lower(), written.lower())


class TestALostSecret(StoreCase):
    """Windows, no GW2_KEY_SECRET: the secret is a file, and a lost one is
    replaced only together with marking the rows it sealed."""

    secret = None

    def audit(self):
        patcher = patch.object(gw2_store, "audit_log")
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_the_first_key_makes_one(self):
        audit = self.audit()
        row = self.save()
        self.assertTrue(os.path.exists(self.secret_path))
        self.assertEqual(row.secret_id, secret_box.current_id())
        audit.assert_called_once_with("gw2_secret_replaced", secret_id=row.secret_id, rejected=0)

    def test_its_rows_are_marked_as_the_new_one_is_made(self):
        old = self.save()
        self.save(typed="discord-3")
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE gw2_keys SET status = 'rejected' WHERE user_id = 'discord-3'")
        already = gw2_store.status("discord-3")
        self.lose_the_secret()
        audit = self.audit()
        new = self.save(typed="discord-2", key=_KEY2)
        self.assertNotEqual(new.secret_id, old.secret_id)
        marked = gw2_store.status("discord-1")
        self.assertEqual(marked.status, "rejected")
        self.assertGreater(marked.rev, old.rev)
        self.assertLess(marked.rev, new.rev)
        self.assertEqual(new.status, "active")
        self.assertEqual(gw2_store.status("discord-3"), already)       # rejected already: untouched
        audit.assert_called_once_with("gw2_secret_replaced", secret_id=new.secret_id, rejected=1)

    def test_nothing_is_marked_when_none_can_be_made(self):
        self.save()
        self.lose_the_secret()
        audit = self.audit()
        with patch.object(secret_box, "_protect", lambda raw: None), self.assertRaises(secret_box.NoSecret):
            self.save(typed="discord-2", key=_KEY2)
        self.assertEqual(gw2_store.status("discord-1").status, "active")
        self.assertIsNone(gw2_store.status("discord-2"))
        self.assertFalse(os.path.exists(self.secret_path))
        audit.assert_not_called()

    def test_a_secret_that_loads_marks_nothing(self):
        """A rotated GW2_KEY_SECRET leaves the old rows unusable, not marked:
        the rule is "never otherwise"."""
        old = self.save()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", "t" * 40), patch.object(secret_box, "_BOX", None):
            self.save(typed="discord-2", key=_KEY2)
            self.assertEqual(gw2_store.status("discord-1"), old)

    def test_off_windows_nothing_is_written(self):
        with patch.object(secret_box, "_WINDOWS", False), self.assertRaises(secret_box.NoSecret):
            self.save()
        self.assertFalse({"gw2_keys", "gw2_meta"} & self.tables())


class TestMoving(StoreCase):
    """move(): a key registered under an alias before its link, made the
    identity's it is linked to (merge_identity.py)."""

    def setUp(self):
        super().setUp()
        self.audited: list[tuple] = []
        patcher = patch.object(gw2_store, "audit_log",
                               lambda event, **fields: self.audited.append((event, fields)))
        patcher.start()
        self.addCleanup(patcher.stop)

    def link(self):
        patcher = patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_along_a_link(self):
        self.save()
        for alias, primary in (("discord-1", "web-alice"), ("discord-1", "discord-1"), ("", "web-alice")):
            with self.subTest(alias=alias, primary=primary), self.assertRaises(ValueError):
                gw2_store.move(alias, primary)
        self.link()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"web-alice": "discord-3"}), self.assertRaises(ValueError):
            gw2_store.move("discord-1", "web-alice")
        with self.assertRaises(ValueError):
            gw2_store.move("discord-1", "web-alice", keep="both")
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["discord-1"])
        self.assertEqual(self.audited, [])

    def test_nothing_there(self):
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice"), gw2_store.Moved(gw2_store.MOVE_NOTHING, True))
        self.assertFalse(os.path.exists(self.db))
        self.save(typed="discord-2")
        self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_NOTHING)
        self.assertEqual(self.audited, [])

    def test_it_opens_for_the_primary_alone(self):
        old = self.save()
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice"), gw2_store.Moved(gw2_store.MOVE_MOVED, True))
        self.assertEqual(gw2_store.key_for("web-alice"), _KEY)
        self.assertIsNone(gw2_store.status("discord-1"))
        stored = self.column("SELECT ciphertext FROM gw2_keys")[0]
        self.assertIsNone(secret_box.current().open(stored, "discord-1"))
        moved = gw2_store.status("web-alice")
        self.assertEqual(moved.secret_id, secret_box.current_id())
        self.assertGreater(moved.rev, old.rev)
        self.assertEqual(self.audited, [("gw2_key_moved", {"user_id": "web-alice", "from_user_id": "discord-1",
                                                           "result": gw2_store.MOVE_MOVED})])

    def test_everything_but_the_owner_and_the_rev_goes_with_it(self):
        self.save()
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE gw2_keys SET status = 'rejected', fail_count = 2, "
                         "first_fail_at = '2026-12-01T00:00:00+00:00', checked_at = '2026-12-02T00:00:00+00:00', "
                         "created_at = '2026-11-01T00:00:00+00:00'")
        old = gw2_store.status("discord-1")
        self.link()
        gw2_store.move("discord-1", "web-alice")
        moved = gw2_store.status("web-alice")
        kept = ("typed_id", "secret_id", "key_hint", "account_guid", "account_name", "permissions", "status",
                "fail_count", "first_fail_at", "created_at", "checked_at")
        self.assertEqual({f: getattr(moved, f) for f in kept}, {f: getattr(old, f) for f in kept})
        self.assertGreater(moved.updated_at, old.updated_at)

    def test_the_alias_still_forgets_it(self):
        self.save()
        self.link()
        gw2_store.move("discord-1", "web-alice")
        self.assertTrue(gw2_store.held("discord-1"))
        self.assertTrue(gw2_store.forget("discord-1").dropped)
        self.assertEqual(self.column("SELECT COUNT(*) FROM gw2_keys"), [0])

    def test_the_old_ciphertext_leaves_the_file_and_the_wal(self):
        self.save()
        old = self.column("SELECT ciphertext FROM gw2_keys")[0]
        self.hold_the_database_open()
        self.link()
        self.assertTrue(gw2_store.move("discord-1", "web-alice").wal_clean)
        self.assertEqual(os.path.getsize(self.db + "-wal"), 0)
        self.assertNotIn(old.encode(), self.files())

    def test_a_reader_holding_the_wal_is_reported(self):
        self.save()
        reader = sqlite3.connect(self.db)
        self.addCleanup(reader.close)
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM gw2_keys").fetchone()
        busy = METRICS.snapshot()["counters"].get("gw2.move.wal_busy", 0)
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice"), gw2_store.Moved(gw2_store.MOVE_MOVED, False))
        self.assertEqual(METRICS.snapshot()["counters"]["gw2.move.wal_busy"], busy + 1)

    def test_both_held_and_nobody_said(self):
        self.save()
        self.save(typed="web-alice", key=_KEY2)
        before = self.column("SELECT ciphertext || user_id || rev FROM gw2_keys ORDER BY user_id")
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_BOTH)
        self.assertEqual(self.column("SELECT ciphertext || user_id || rev FROM gw2_keys ORDER BY user_id"), before)

    def test_both_held_and_the_primarys_kept(self):
        self.save()
        mine = self.save(typed="web-alice", key=_KEY2)
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice", keep="primary"),
                         gw2_store.Moved(gw2_store.MOVE_KEPT_PRIMARY, True))
        self.assertEqual(gw2_store.key_for("web-alice"), _KEY2)
        self.assertEqual(gw2_store.status("web-alice"), mine)
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["web-alice"])

    def test_both_held_and_the_aliass_kept(self):
        self.save()
        self.save(typed="web-alice", key=_KEY2)
        old = self.column("SELECT ciphertext FROM gw2_keys WHERE user_id = 'web-alice'")[0]
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice", keep="alias").outcome, gw2_store.MOVE_REPLACED)
        self.assertEqual(gw2_store.key_for("web-alice"), _KEY)
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["web-alice"])
        self.assertNotIn(old.encode(), self.files())

    def test_one_sealed_under_another_secret_is_left(self):
        with patch.object(fritz_utils, "GW2_KEY_SECRET", "t" * 40), patch.object(secret_box, "_BOX", None):
            self.save()
        before = self.column("SELECT ciphertext || user_id || rev FROM gw2_keys")
        self.link()
        self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_UNOPENABLE)
        self.assertEqual(self.column("SELECT ciphertext || user_id || rev FROM gw2_keys"), before)

    def test_never_a_new_secret(self):
        self.save()
        self.link()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None), \
                patch.object(secret_box, "mint", side_effect=AssertionError("minted")), \
                self.assertRaises(secret_box.NoSecret):
            gw2_store.move("discord-1", "web-alice")
        self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["discord-1"])
        self.assertFalse(os.path.exists(self.secret_path))


_GUID = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
# What tokeninfo calls the key's id (its first half) and name: neither is kept.
_TOKEN_NAME = "TOKENNAMEsentinel"


def _tokeninfo(permissions=("account", "characters", "wallet", "pvp"), kind="APIKey", key=_KEY):
    return httpx.Response(200, json={"id": key[:36], "name": _TOKEN_NAME,
                                     "permissions": list(permissions), "type": kind})


def _account(**override):
    body = {"id": _GUID, "name": "Zojja.1234", "age": 1, "world": 1001, "guilds": [],
            "created": "2012-08-28T00:00:00Z", "access": ["GuildWars2"], **override}
    return httpx.Response(200, json=body)


def _refused(status, text):
    return httpx.Response(status, json={"text": text})


class ArenaNetCase(StoreCase):
    """A store, and ArenaNet behind httpx.MockTransport: each path answers
    from its own queue, the last answer repeating; one may be a function of
    the request."""

    def setUp(self):
        super().setUp()
        self.requests: list[httpx.Request] = []
        self.routes: dict[str, list] = {}
        self.waits: list[float] = []
        self.audited: list[tuple] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            queue = self.routes.get(request.url.path)
            if not queue:
                return httpx.Response(404, json={"text": "no such endpoint"})
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(answer, Exception):
                raise answer
            return answer(request) if callable(answer) else answer

        client = httpx.Client(base_url=gw2_client.BASE_URL, transport=httpx.MockTransport(handler),
                              follow_redirects=False)
        self.addCleanup(client.close)
        for target, name, value in (
                (gw2_client, "_CLIENT", client), (gw2_client, "_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                (gw2_client, "_wait", self.waits.append), (gw2_store, "_wait", self.waits.append),
                (gw2_store, "audit_log", lambda event, **fields: self.audited.append((event, fields)))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, path, *answers):
        self.routes[path] = list(answers)

    def asked(self, path) -> int:
        return sum(1 for r in self.requests if r.url.path == path)

    def arenanet_knows(self, permissions=("account", "characters", "wallet", "pvp"), **account):
        self.answer("/v2/tokeninfo", _tokeninfo(permissions))
        self.answer("/v2/account", _account(**account))


class TestRegistering(ArenaNetCase):
    """G4's validation: the same for Discord's form and the host command."""

    def test_tradingpost_is_used(self):
        """Since plans/21, A5: a key with it is not told it is never used."""
        self.arenanet_knows(permissions=("account", "tradingpost", "wvw"))
        done = gw2_store.register("discord-1", _KEY)
        self.assertEqual(done.unused, ("wvw",))
        self.assertNotIn("tradingpost", done.missing)
        self.assertIn("It also allows wvw, which I never use.", gw2_store.describe(done, again="/gw2 register"))

    def test_a_good_key_is_kept_and_described(self):
        self.arenanet_knows()
        done = gw2_store.register("discord-1", f"  {_KEY}\n")
        self.assertEqual(done.row.permissions, ("account", "characters", "pvp", "wallet"))
        self.assertEqual((done.row.account_guid, done.row.account_name, done.row.key_hint),
                         (_GUID, "Zojja.1234", "E8F9"))
        self.assertEqual(done.missing, ("inventories", "builds", "progression", "unlocks", "tradingpost"))
        self.assertEqual(done.unused, ("pvp",))
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY)
        said = gw2_store.describe(done, again="/gw2 register")
        for line in ("I have your key for Zojja.1234, ending in E8F9. It allows account, "
                     "characters, pvp and wallet.",
                     "It lacks inventories (your bank, materials and bags), builds (what your "
                     "characters wear), progression (achievements, masteries and the Wizard's "
                     "Vault), unlocks (skins, dyes and the rest of your unlocks) and tradingpost (your "
                     "Trading Post orders and sales). Permissions "
                     "are fixed when a key is made: to add one, make a new key and register it "
                     "with /gw2 register.",
                     "It also allows pvp, which I never use. A key made just for me, with only "
                     "what I need, is the safer thing to give me.",
                     "Only deleting it at account.arena.net/applications revokes it."):
            self.assertIn(line, said.split("\n"))
        self.assertNotIn(_KEY[:36], said)

    def test_tokeninfos_id_and_name_are_never_kept(self):
        self.arenanet_knows()
        idle = self.hold_the_database_open()
        gw2_store.register("discord-1", _KEY)
        held = self.files()
        for never in (_KEY[:36], _KEY[:36].lower(), _TOKEN_NAME, _KEY):
            self.assertNotIn(never.encode(), held)
        idle.close()

    def test_white_space_anywhere_is_dropped(self):
        self.arenanet_knows()
        gw2_store.register("discord-1", _KEY.replace("-", " -\n"))
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY)

    def test_a_key_only_ever_in_a_header(self):
        self.arenanet_knows()
        gw2_store.register("discord-1", _KEY)
        self.assertEqual([r.url.path for r in self.requests], ["/v2/tokeninfo", "/v2/account"])
        for request in self.requests:
            self.assertEqual(request.headers["Authorization"], f"Bearer {_KEY}")
            self.assertNotIn(_KEY[:8], str(request.url))

    def test_not_a_key_asks_nobody_and_keeps_nothing(self):
        for bad in ("", "nope", _KEY[:-1], _KEY + "0", _KEY.replace("A", "G"), None, 42):
            with self.subTest(bad=bad), self.assertRaises(gw2_client.NotAKey):
                gw2_store.register("discord-1", bad)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.tables(), set())

    def test_invalid_key_is_asked_again_once_after_two_seconds(self):
        """ArenaNet says it of valid keys at random."""
        self.answer("/v2/tokeninfo", _refused(400, "Invalid key"), _tokeninfo())
        self.answer("/v2/account", _account())
        gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.waits, [gw2_store.INVALID_KEY_RETRY_S])
        self.assertEqual(gw2_store.INVALID_KEY_RETRY_S, 2.0)
        self.assertEqual(self.asked("/v2/tokeninfo"), 2)

    def test_invalid_twice_is_refused_and_keeps_nothing(self):
        self.answer("/v2/tokeninfo", _refused(400, "invalid key"))
        before = METRICS.snapshot()["counters"].get("gw2.register.refused", 0)
        with self.assertRaises(gw2_client.KeyNotAccepted):
            gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.asked("/v2/tokeninfo"), 2)
        self.assertEqual(self.asked("/v2/account"), 0)
        self.assertEqual(self.tables(), set())
        self.assertEqual(METRICS.snapshot()["counters"]["gw2.register.refused"], before + 1)
        self.assertEqual(self.audited, [("gw2_register_refused",
                                         {"user_id": "discord-1", "result": "KeyNotAccepted"})])

    def test_a_401_is_not_asked_again(self):
        self.answer("/v2/tokeninfo", _refused(401, "whatever"))
        with self.assertRaises(gw2_client.KeyNotAccepted):
            gw2_store.register("discord-1", _KEY)
        self.assertEqual((self.asked("/v2/tokeninfo"), self.waits), (1, []))

    def test_only_an_api_key(self):
        self.answer("/v2/tokeninfo", _tokeninfo(kind="Subtoken"))
        with self.assertRaises(gw2_store.NotAnAPIKey):
            gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.asked("/v2/account"), 0)

    def test_without_the_account_permission(self):
        self.answer("/v2/tokeninfo", _tokeninfo(("wallet", "characters")))
        with self.assertRaises(gw2_store.NoAccountPermission) as caught:
            gw2_store.register("discord-1", _KEY)
        self.assertIn("account permission", str(caught.exception))
        self.assertEqual(self.asked("/v2/account"), 0)
        self.assertEqual(self.tables(), set())

    def test_an_odd_answer_is_not_kept(self):
        for tokeninfo, account in (
                (httpx.Response(200, json=[]), _account()),
                (httpx.Response(200, json={"type": "APIKey", "permissions": "account"}), _account()),
                (_tokeninfo(), _account(id=None)),
                (_tokeninfo(), _account(id="not-a-guid")),
                (_tokeninfo(), _account(name="")),
                (_tokeninfo(), _account(name="Zojja\n.1234")),
                (_tokeninfo(), _account(name="Z" * 65)),
                (_tokeninfo(), httpx.Response(200, json=["Zojja.1234"]))):
            with self.subTest(tokeninfo=tokeninfo.content, account=account.content):
                self.answer("/v2/tokeninfo", tokeninfo)
                self.answer("/v2/account", account)
                with self.assertRaises(gw2_client.GW2Error):
                    gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.tables(), set())

    def test_a_new_scope_name_is_left_out(self):
        self.arenanet_knows(("account", "wallet", "newscope"))
        self.assertEqual(gw2_store.register("discord-1", _KEY).row.permissions, ("account", "wallet"))

    def test_a_timeout_is_unavailable_in_fixed_words(self):
        self.answer("/v2/tokeninfo", httpx.ConnectTimeout("timed out reaching https://api.guildwars2.com/v2/tokeninfo"))
        with self.assertRaises(gw2_client.Unavailable) as caught:
            gw2_store.register("discord-1", _KEY)
        self.assertNotIn("http", str(caught.exception))
        # from None: a traceback shows no URL either.
        self.assertTrue(caught.exception.__suppress_context__)

    def test_off_refuses_before_anything(self):
        with patch.object(fritz_utils, "GW2_ENABLED", False), self.assertRaises(RuntimeError):
            gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.requests, [])

    def test_an_id_no_surface_presents_is_refused_before_anything(self):
        """Kept under such a spelling, a key would be nobody's: /gw2 status,
        forget and /forget all match ids character for character."""
        for odd in ("", "Discord-1", "desktop-NICK-PC", "local-1", "discord-zojja"):
            with self.subTest(odd=odd), self.assertRaises(ValueError):
                gw2_store.register(odd, _KEY)
        self.assertEqual((self.requests, self.tables()), ([], set()))

    def test_with_nowhere_safe_to_keep_it_nobody_is_asked(self):
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_WINDOWS", False), \
                self.assertRaises(gw2_store.NowhereSafe) as caught:
            gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.requests, [])
        self.assertIn("GW2_KEY_SECRET", str(caught.exception))
        self.assertEqual(self.tables(), set())

    def test_windows_refusing_a_new_secret_is_nowhere_safe(self):
        self.arenanet_knows()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), \
                patch.object(secret_box, "_protect", lambda raw: None), \
                self.assertRaises(gw2_store.NowhereSafe):
            gw2_store.register("discord-1", _KEY)

    def test_registering_again_replaces_it(self):
        self.arenanet_knows()
        first = gw2_store.register("discord-1", _KEY).row
        self.answer("/v2/tokeninfo", _tokeninfo(("account", "wallet"), key=_KEY2))
        second = gw2_store.register("discord-1", _KEY2).row
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY2)
        self.assertGreater(second.rev, first.rev)
        self.assertEqual(second.permissions, ("account", "wallet"))

    def test_it_resolves_once_and_keeps_the_id_as_typed(self):
        self.arenanet_knows()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9", "discord-9": "discord-7"}):
            row = gw2_store.register("discord-1", _KEY).row
        self.assertEqual((row.user_id, row.typed_id), ("discord-9", "discord-1"))
        self.assertEqual(self.audited, [("gw2_registered",
                                         {"user_id": "discord-9", "scopes": 4, "result": "ok"})])
        self.answer("/v2/tokeninfo", _refused(401, "nope"))
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}),                 self.assertRaises(gw2_client.KeyNotAccepted):
            gw2_store.register("discord-1", _KEY)
        self.assertEqual(self.audited[-1], ("gw2_register_refused",
                                            {"user_id": "discord-9", "result": "KeyNotAccepted"}))

    def test_forgetting_is_audited_only_when_a_key_goes(self):
        self.arenanet_knows()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            gw2_store.register("discord-1", _KEY)
            self.audited.clear()
            gw2_store.forget("discord-1")
            gw2_store.forget("discord-1")
        self.assertEqual(self.audited, [("gw2_key_forgotten", {"user_id": "discord-9", "result": "dropped"})])

    def test_audit_and_metrics_say_no_key(self):
        self.arenanet_knows()
        before = METRICS.snapshot()["counters"].get("gw2.register.ok", 0)
        gw2_store.register("discord-1", _KEY)
        self.assertEqual(METRICS.snapshot()["counters"]["gw2.register.ok"], before + 1)
        self.assertNotIn(_KEY[:8], json.dumps(self.audited))


class TestDescribing(StoreCase):

    def test_a_shown_name_goes_through_shown(self):
        row = self.save(account_name="Zo_jja.1234")
        done = gw2_store.Registered(row, (), ())
        said = gw2_store.describe(done, again="x", shown=lambda name: f"<{name}>")
        self.assertIn("I have your key for <Zo_jja.1234>, ending in E8F9.", said)
        self.assertNotIn("It lacks", said)
        self.assertNotIn("never use", said)
        self.assertIn("<Zo_jja.1234>", gw2_store.describe_row(row, user_id="discord-1", again="x",
                                                             shown=lambda n: f"<{n}>"))

    def test_status(self):
        self.assertEqual(gw2_store.describe_row(None, user_id="discord-1", again="/gw2 register"),
                         "I hold no Guild Wars 2 key of yours. /gw2 register gives me one.")
        row = self.save(permissions=("account", "wallet"))
        said = gw2_store.describe_row(gw2_store.status("discord-1"), user_id="discord-1", again="/gw2 register")
        self.assertTrue(said.startswith(f"Your key for Zojja.1234, ending in E8F9, registered {row.created_at[:10]}. "
                                        "It allows account and wallet."), said)
        self.assertIn("It lacks characters, inventories, builds, progression, unlocks and tradingpost.", said)
        self.assertIn("account.arena.net/applications", said)
        self.assertNotIn("no longer", said)
        self.assertNotIn(_KEY[:36], said)

    def test_status_of_a_key_it_can_no_longer_use(self):
        self.save(permissions=sorted(fritz_utils.GW2_SCOPES))
        with patch.object(secret_box, "current_id", return_value="another"):
            said = gw2_store.describe_row(gw2_store.status("discord-1"), user_id="discord-1",
                                          again="/gw2 register")
        self.assertIn("I can no longer use it. Register it again, or a new one, with /gw2 register.", said)
        self.assertNotIn("It lacks", said)

    def test_status_of_a_key_kept_under_another_id(self):
        """Registered before a link was added: forget() and /export reach
        that row, so status shows it too, as a key no turn uses."""
        self.assertIsNone(gw2_store.status_of("discord-1"))       # no table yet
        self.save(typed="discord-1", permissions=sorted(fritz_utils.GW2_SCOPES))
        self.assertIsNone(gw2_store.status_of(""))
        self.assertIsNone(gw2_store.status_of("discord-5"))
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            self.assertIsNone(gw2_store.status("discord-9"))
            row = gw2_store.status_of("discord-1")
            self.assertEqual(row.user_id, "discord-1")
            said = gw2_store.describe_row(row, user_id="discord-9", again="/gw2 register")
            self.assertIn("ending in E8F9", said)
            self.assertIn("I can no longer use it. Register it again, or a new one, with /gw2 register.", said)
            # The caller's own row, once there is one, is the one shown.
            self.save(typed="discord-9", key=_KEY2)
            self.assertEqual(gw2_store.status_of("discord-1").user_id, "discord-9")

    def test_forgetting(self):
        self.assertEqual(gw2_store.describe_forget(gw2_store.Forgot(False, True)),
                         "I hold no Guild Wars 2 key of yours.")
        gone = gw2_store.describe_forget(gw2_store.Forgot(True, True))
        self.assertEqual(gone, "I have deleted your Guild Wars 2 key. Only deleting it at "
                               "account.arena.net/applications revokes it. What I told you from it "
                               "before stays in our conversation until that is forgotten too "
                               "(/forget conversation on Discord).")
        traced = gw2_store.describe_forget(gw2_store.Forgot(True, False))
        self.assertEqual(traced, gone + " A trace of it may stay in my database files for a while, until "
                                        "SQLite next copies its journal back into them.")
        self.assertNotIn("journal", gone)

    def test_usable(self):
        self.assertFalse(gw2_store.usable(None))
        row = self.save()
        self.assertTrue(gw2_store.usable(row))
        with patch.object(secret_box, "current_id", return_value=None):
            self.assertFalse(gw2_store.usable(row))


class TestTheHostCommand(ArenaNetCase):
    """`python gw2_store.py register|status|forget|probe <identity>`, run beside
    the brain: the same fritz.db, never a new one, and never the key on screen."""

    def setUp(self):
        super().setUp()
        # Each run's own folder to start in is in this, which goes after
        # the test is back where it started: a folder in use stays.
        self.away = tempfile.mkdtemp(prefix="fritz-elsewhere-")
        self.addCleanup(shutil.rmtree, self.away, True)
        self.addCleanup(os.chdir, os.getcwd())
        for module, name, value in ((fritz_utils, "BRAIN_FOLDER", self.folder), (gw2_store, "_MUST_EXIST", False)):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Relative, as DB_NAME is: the host command must find it from its own
        # folder, wherever it was started from.
        relative = patch.object(fritz_utils, "SCHEDULE_DB", "fritz.db")
        relative.start()
        self.addCleanup(relative.stop)
        self.typed: list[str] = []

    def make_the_database(self):
        conn = sqlite3.connect(self.db)
        conn.execute("CREATE TABLE schedules (id TEXT)")
        conn.close()

    def run_it(self, *argv, typed=_KEY):
        out = io.StringIO()
        prompt = MagicMock(side_effect=lambda text: self.typed.append(text) or typed)
        self.elsewhere = tempfile.mkdtemp(dir=self.away)
        os.chdir(self.elsewhere)
        with patch("getpass.getpass", prompt), contextlib.redirect_stdout(out):
            code = gw2_store._main(list(argv))
        return code, out.getvalue()

    def test_register_keeps_a_key_it_never_shows(self):
        self.make_the_database()
        self.arenanet_knows()
        code, said = self.run_it("register", "discord-1")
        self.assertEqual(code, 0, said)
        self.assertEqual(self.typed, ["Guild Wars 2 API key (it is not shown): "])
        self.assertIn(f"Database: {self.db}\n", said)
        self.assertIn("I have your key for Zojja.1234, ending in E8F9.", said)
        self.assertIn("python gw2_store.py register discord-1", said)
        self.assertNotIn(_KEY[:36], said)
        self.assertEqual(gw2_store.key_for("discord-1"), _KEY)
        self.assertEqual(os.listdir(self.elsewhere), [])
        self.assertTrue(gw2_store._MUST_EXIST)          # mode=rw, for every connection after

    def test_register_makes_no_secret_where_fritz_s_does_not_load(self):
        self.make_the_database()
        self.arenanet_knows()
        self.assertEqual(self.run_it("register", "discord-1")[0], 0)
        # Another Windows account, or GW2_KEY_SECRET unset here.
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None):
            sent = len(self.requests)
            code, said = self.run_it("register", "discord-2")
            self.assertFalse(os.path.exists(self.secret_path))
        self.assertEqual(code, 1, said)
        self.assertIn("does not load here", said)
        self.assertEqual(len(self.requests), sent)                     # the key was never sent
        self.assertEqual(gw2_store.status("discord-1").status, "active")

    def test_it_never_makes_a_database(self):
        self.arenanet_knows()
        for command in ("register", "status", "forget", "probe"):
            with self.subTest(command=command):
                code, said = self.run_it(command, "discord-1")
                self.assertEqual(code, 1)
                self.assertIn("There is no database at", said)
                self.assertFalse(os.path.exists(self.db))
        self.assertEqual((self.typed, self.requests), ([], []))

    def test_the_store_opens_fritz_db_only_if_it_is_there(self):
        with patch.object(gw2_store, "_MUST_EXIST", True), patch.object(fritz_utils, "SCHEDULE_DB", self.db), \
                self.assertRaises(sqlite3.OperationalError):
            self.save()
        self.assertFalse(os.path.exists(self.db))

    def test_beside_a_brain_whose_secret_box_holds_none_yet(self):
        """The host makes the secret; the brain, which looked and found none,
        sees it on its next turn."""
        self.make_the_database()
        self.arenanet_knows()
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None):
            self.assertIsNone(secret_box.current())             # the brain, before
            code, said = self.run_it("register", "discord-1")
            self.assertEqual(code, 0, said)
            with patch.object(secret_box, "_BOX", None):         # the brain, after
                row = gw2_store.status("discord-1")
                self.assertTrue(gw2_store.usable(row))
                self.assertEqual(gw2_store.key_for("discord-1"), _KEY)

    def test_a_refusal_is_said_in_fixed_words(self):
        self.make_the_database()
        self.answer("/v2/tokeninfo", _refused(400, "invalid key"))
        code, said = self.run_it("register", "discord-1")
        self.assertEqual(code, 1)
        self.assertIn(gw2_client.KeyNotAccepted.words, said)
        self.assertEqual(gw2_store.status("discord-1"), None)

    def test_off_it_asks_for_no_key(self):
        self.make_the_database()
        with patch.object(fritz_utils, "GW2_ENABLED", False):
            code, said = self.run_it("register", "discord-1")
        self.assertEqual(code, 1)
        self.assertIn("GW2_ENABLED is off", said)
        self.assertEqual((self.typed, self.requests), ([], []))

    def test_not_an_identity(self):
        self.make_the_database()
        for odd in ("nobody", "discord-", "-1", "Discord-1", "desktop-NICK-PC", "local-1"):
            for command in ("register", "status", "forget", "probe"):
                with self.subTest(odd=odd, command=command):
                    code, said = self.run_it(command, odd)
                    self.assertEqual(code, 2)
                    self.assertIn("is not an identity of Fritz's", said)
        self.assertIn("is not a desk's identity", self.run_it("status", "desktop-NICK-PC")[1])
        self.assertIn("the platform is lower case", self.run_it("status", "Discord-1")[1])
        self.assertIn("a platform no surface uses", self.run_it("status", "local-1")[1])
        self.assertEqual((self.typed, self.requests), ([], []))

    def test_status_shows_a_key_kept_under_another_id(self):
        self.make_the_database()
        self.arenanet_knows()
        self.assertEqual(self.run_it("register", "discord-1")[0], 0)
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            code, said = self.run_it("status", "discord-1")
        self.assertEqual(code, 0, said)
        self.assertIn("ending in E8F9", said)
        self.assertIn("I can no longer use it.", said)

    def test_status_puts_a_key_refused_for_a_day_to_arenanet_again(self):
        """G5: a key rejected after a day of ArenaNet's refusals is asked
        about once more, and used again if it is taken."""
        self.make_the_database()
        self.arenanet_knows()
        self.assertEqual(self.run_it("register", "discord-1")[0], 0)
        conn = sqlite3.connect(self.db)
        conn.execute("UPDATE gw2_keys SET status = 'rejected', fail_count = 5, "
                     "first_fail_at = '2026-12-01T00:00:00+00:00'")
        conn.commit()
        conn.close()
        self.answer("/v2/tokeninfo", _refused(400, "invalid key"))
        code, said = self.run_it("status", "discord-1")
        self.assertEqual(code, 0, said)
        self.assertNotIn(gw2_store.TAKEN_BACK, said)
        self.assertIn("ArenaNet has refused it since 2026-12-01.", said)
        self.assertIn("I can no longer use it.", said)
        self.answer("/v2/tokeninfo", _tokeninfo())
        code, said = self.run_it("status", "discord-1")
        self.assertIn(gw2_store.TAKEN_BACK + "\nYour key for Zojja.1234", said)
        self.assertNotIn("no longer", said)
        self.assertNotIn(_KEY[:36], said)
        self.assertTrue(gw2_store.usable(gw2_store.status("discord-1")))

    def test_a_link_is_named_and_followed(self):
        self.make_the_database()
        self.arenanet_knows()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            code, said = self.run_it("register", "discord-1")
            self.assertIn("discord-1 is linked to discord-9 (IDENTITY_LINKS): the key is discord-9's.", said)
            self.assertIsNotNone(gw2_store.status("discord-9"))
            self.assertIn("ending in E8F9", self.run_it("status", "discord-1")[1])
            code, said = self.run_it("probe", "discord-1")
            self.assertEqual(code, 0, said)
            self.assertIn("permissions: account, characters, pvp, wallet", said)

    def test_status_and_forget(self):
        self.make_the_database()
        self.arenanet_knows()
        self.run_it("register", "discord-1")
        code, said = self.run_it("status", "discord-1")
        self.assertEqual(code, 0)
        self.assertIn("Your key for Zojja.1234, ending in E8F9", said)
        forgotten = []
        real = gw2_store.forget
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}), \
                patch.object(gw2_store, "forget", lambda typed: forgotten.append(typed) or real(typed)):
            code, said = self.run_it("forget", "discord-1")
        self.assertEqual(forgotten, ["discord-1"])                   # as typed, unresolved
        self.assertIn("I have deleted your Guild Wars 2 key.", said)
        self.assertIsNone(gw2_store.status("discord-1"))
        self.assertIn("I hold no Guild Wars 2 key of yours.", self.run_it("status", "discord-1")[1])
        self.assertEqual(self.typed, ["Guild Wars 2 API key (it is not shown): "])

    def test_probe_says_shapes_never_values(self):
        self.make_the_database()
        self.arenanet_knows(("account", "characters", "inventories", "wallet"))
        self.run_it("register", "discord-1")
        self.answer("/v2/tokeninfo", _tokeninfo(("account", "characters", "inventories", "wallet")))
        self.answer("/v2/account", _account(name="ACCOUNTsentinel.1234"))
        self.answer("/v2/characters", httpx.Response(200, json=[
            {"name": "CHARsentinel", "level": 80, "bags": [{"id": 8932, "size": 20, "inventory": [None, {"id": 1, "count": 2}]}],
             "equipment": [{"id": 3, "slot": "Helm"}], "Odd Key Sentinel": "x"}]))
        self.answer("/v2/account/wallet", httpx.Response(200, json=[{"id": 1, "value": 987654}]))
        self.answer("/v2/skins", httpx.Response(200, json=[1, 2, 3], headers={"X-Result-Total": "3"}))
        self.answer("/v2/pvp/stats", _refused(403, "requires scope pvp"))
        code, said = self.run_it("probe", "discord-1")
        self.assertEqual(code, 0, said)
        for never in ("CHARsentinel", "ACCOUNTsentinel", _TOKEN_NAME, "987654", "Helm", "Odd Key", _KEY[:8]):
            self.assertNotIn(never, said)
        self.assertIn("permissions: account, characters, inventories, wallet", said)
        self.assertIn("characters carry bags: True", said)
        self.assertIn("characters (ids=all): [{<key>: str, bags: [{id: int, inventory: [{count: int, id: int} | null], "
                      "size: int}], equipment: [{id: int, slot: str}], level: int, name: str}]", said)
        self.assertIn("skins: 3 ids, X-Result-Total 3", said)
        self.assertIn("403 for pvp: read as missing pvp", said)
        self.assertIn("vault: daily: NotFound", said)

    def test_probe_wants_a_registered_key(self):
        self.make_the_database()
        code, said = self.run_it("probe", "discord-1")
        self.assertEqual(code, 1)
        self.assertIn("There is no usable key for discord-1", said)
        self.assertEqual(self.requests, [])

    def test_it_imports_nothing_heavy(self):
        """It runs beside the brain, so nothing that opens Chroma, a model or
        Discord, and nothing of the brain's own."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        code = textwrap.dedent("""
            import runpy, sys
            sys.argv = ["gw2_store.py", "--help"]
            try:
                runpy.run_path("gw2_store.py", run_name="__main__")
            except SystemExit:
                pass
            heavy = ("chromadb", "langchain", "langchain_core", "langgraph", "mister_fritz",
                     "document_engine", "storage", "discord", "torch", "agent_tools", "scheduler",
                     "privacy", "bot_commands")
            print(sorted({m.split(".")[0] for m in sys.modules} & set(heavy)))
        """)
        proc = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True,
                              text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        lines = proc.stdout.strip().splitlines()
        self.assertIn("register", proc.stdout)
        self.assertEqual(lines[-1], "[]")

    def test_it_is_in_its_own_folder_before_fritz_utils_is_imported(self):
        """Importing fritz_utils reads config.json and may write
        .chat_cookie_secret in the working directory: the brain's, not the
        folder the command was typed in."""
        repo = pathlib.Path(__file__).resolve().parents[1]
        started_in = tempfile.mkdtemp(prefix="fritz-typed-here-")
        self.addCleanup(shutil.rmtree, started_in, True)
        code = textwrap.dedent(f"""
            import importlib.abc, json, os, runpy, sys
            sys.path.insert(0, {str(repo)!r})       # as `python gw2_store.py` puts it
            seen = []

            class Watch(importlib.abc.MetaPathFinder):
                def find_spec(self, name, path, target=None):
                    if name == "fritz_utils" and not seen:
                        seen.append(os.getcwd())
                    return None

            sys.meta_path.insert(0, Watch())
            sys.argv = ["gw2_store.py", "--help"]
            try:
                runpy.run_path({str(repo / "gw2_store.py")!r}, run_name="__main__")
            except SystemExit:
                pass
            print(json.dumps(seen))
        """)
        proc = subprocess.run([sys.executable, "-c", code], cwd=started_in, capture_output=True,
                              text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        [where] = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(os.path.samefile(where, repo), where)
        self.assertEqual(os.listdir(started_in), [])


if __name__ == "__main__":
    unittest.main()


class TestALinkThatNoLongerHolds(StoreCase):
    """A key registered through a link is the primary's only while the link
    still holds; changed or taken away, it is the id as typed's alone."""

    def test_the_primary_uses_it_only_while_the_link_holds(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            self.save(typed="discord-1")
            self.assertEqual(gw2_store.status("discord-9").typed_id, "discord-1")
            self.assertEqual(gw2_store.key_for("discord-9"), _KEY)
        for links in ({"discord-1": "discord-8"}, {}):
            with self.subTest(links=links), patch.dict(fritz_utils.IDENTITY_LINKS, links, clear=True):
                self.assertIsNone(gw2_store.status("discord-9"))
                self.assertIsNone(gw2_store.key_for("discord-9"))
        # Not the primary's to see, export or forget either: the account is
        # the one who typed it's.
        self.assertIsNone(gw2_store.status_of("discord-9"))
        self.assertFalse(gw2_store.held("discord-9"))
        self.assertEqual(gw2_store.export("discord-9"), {"registered": False, "keys": [], "goals": []})
        self.assertFalse(gw2_store.forget("discord-9").dropped)
        # Still the id as typed's to see, export and delete, and said to be unusable.
        row = gw2_store.status_of("discord-1")
        self.assertEqual(row.user_id, "discord-9")
        self.assertTrue(gw2_store.held("discord-1"))
        self.assertEqual(len(gw2_store.export("discord-1")["keys"]), 1)
        self.assertIn("I can no longer use it.", gw2_store.describe_row(row, user_id="discord-9", again="x"))
        self.assertTrue(gw2_store.forget("discord-1").dropped)

    def test_the_primary_registering_replaces_it_and_says_so(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "discord-9"}):
            self.save(typed="discord-1")
        with patch.object(gw2_store, "audit_log") as audit, self.assertLogs("gw2_store", "WARNING"):
            self.save(typed="discord-9", key=_KEY2)
        audit.assert_any_call("gw2_unlinked_key_replaced", user_id="discord-9", typed_id="discord-1")
        self.assertEqual(gw2_store.key_for("discord-9"), _KEY2)
        with patch.object(gw2_store, "audit_log") as audit:
            self.save(typed="discord-9")                       # its own: nothing to say
        self.assertNotIn("gw2_unlinked_key_replaced", [c.args[0] for c in audit.call_args_list])


class TestTheFullReviewsStoreFixes(ArenaNetCase):

    def test_forgetting_nothing_never_checkpoints(self):
        self.save()
        with patch.object(gw2_store, "_checkpoint", side_effect=AssertionError("checkpointed")):
            self.assertEqual(gw2_store.forget("discord-2"), gw2_store.Forgot(False, True))

    def test_a_row_s_repr_leaves_out_the_account(self):
        row = self.save(account_name="NAMEsentinel.1234", account_guid=_GUID)
        self.assertNotIn("NAMEsentinel", repr(row))
        self.assertNotIn(_GUID, repr(row))
        self.assertIn("discord-1", repr(row))

    def test_a_clock_set_back_makes_a_try_due(self):
        row = dataclasses.replace(self.save(), fail_count=1, checked_at="2026-12-10T12:00:00+00:00")
        self.assertTrue(gw2_store.may_try(row, now="2026-12-10T11:00:00+00:00"))       # an hour back
        self.assertFalse(gw2_store.may_try(row, now="2026-12-10T12:00:01+00:00"))      # a second after
        self.assertTrue(gw2_store.may_try(row, now="2026-12-11T12:00:00+00:00"))

    def test_arenanet_is_blamed_only_under_the_secret_it_refused(self):
        row = dataclasses.replace(self.save(), status="rejected", fail_count=5,
                                  first_fail_at="2026-12-01T00:00:00+00:00")
        said = gw2_store.describe_row(row, user_id="discord-1", again="/gw2 register")
        self.assertIn("ArenaNet has refused it since 2026-12-01.", said)
        with patch.object(secret_box, "current_id", return_value="another"):
            said = gw2_store.describe_row(row, user_id="discord-1", again="/gw2 register")
        self.assertNotIn("ArenaNet", said)
        self.assertIn("I can no longer use it.", said)

    def test_an_account_name_with_a_control_or_format_character_is_refused(self):
        for name in ("Zojja\x1b[2J.1234", "Zojja\u202e.1234", "Zojja\x85.1234", "Zojja\u200b.1234",
                     "", "z" * 65):
            with self.subTest(name=name):
                self.arenanet_knows(name=name)
                with self.assertRaises(gw2_client.Unavailable):
                    gw2_store.validate(_KEY)
        self.arenanet_knows(name="Zöjja Ünicode.1234")
        self.assertEqual(gw2_store.validate(_KEY)[1], "Zöjja Ünicode.1234")

    def test_a_busy_reader_after_a_replacement_is_logged(self):
        self.save()
        with patch.object(gw2_store, "_checkpoint", return_value=False), \
                self.assertLogs("gw2_store", "WARNING") as logs:
            self.save(key=_KEY2)
        self.assertIn("after a key was replaced", "\n".join(logs.output))
        self.assertNotIn(_KEY2[:8], "\n".join(logs.output))


class TestASecretMadeForASaveThatRolledBack(StoreCase):

    secret = None

    def test_is_taken_back_before_the_lock_is_let_go(self):
        """Taken back inside the transaction: no writer waiting on the lock
        can seal under it in the gap."""
        self.save()
        self.lose_the_secret()
        order = []
        real_unmint, real_execute, real_connect = secret_box.unmint, sqlite3.Connection.execute, sqlite3.connect

        class Tracing(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql == "ROLLBACK":
                    order.append("rollback")
                return real_execute(self, sql, *args)

        with patch.object(secret_box, "unmint", lambda made: order.append("unmint") or real_unmint(made)), \
                patch.object(gw2_store, "_rebuild", side_effect=sqlite3.OperationalError("disk I/O error")), \
                patch.object(gw2_store.sqlite3, "connect",
                             lambda *a, **k: real_connect(*a, factory=Tracing, **k)), \
                self.assertRaises(sqlite3.OperationalError), self.assertLogs("secret_box", "WARNING"):
            self.save(key=_KEY2)
        self.assertEqual(order, ["unmint", "rollback"])

    def test_one_another_process_took_back_is_never_sealed_under(self):
        made = self.save()
        os.remove(self.secret_path)                            # its unmint, in another process
        self.assertEqual(secret_box.current_id(), made.secret_id)      # still what this one holds
        new = self.save(typed="discord-2", key=_KEY2)
        self.assertNotEqual(new.secret_id, made.secret_id)
        self.assertTrue(os.path.exists(self.secret_path))

    def test_is_taken_back_and_its_marks_with_it(self):
        old = self.save()
        self.lose_the_secret()
        with patch.object(gw2_store, "_rebuild", side_effect=sqlite3.OperationalError("disk I/O error")), \
                self.assertRaises(sqlite3.OperationalError), self.assertLogs("secret_box", "WARNING"):
            self.save(key=_KEY2)
        self.assertFalse(os.path.exists(self.secret_path))
        self.assertIsNone(secret_box.current())
        self.assertEqual(gw2_store.status("discord-1"), old)          # unmarked, as the rollback left it
        # The next save makes one and marks the old row then.
        new = self.save(typed="discord-2", key=_KEY2)
        self.assertEqual(gw2_store.status("discord-1").status, "rejected")
        self.assertEqual(new.secret_id, secret_box.current_id())


class TestTheGoal(StoreCase):
    """plans/16, L5: the goal saved beside a key, under the key's rules."""

    def goals(self) -> list[tuple]:
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute("SELECT user_id, typed_id, name, weight FROM gw2_goals ORDER BY user_id").fetchall()
        finally:
            conn.close()

    def test_nothing_until_a_key(self):
        self.assertIsNone(gw2_store.set_goal("discord-1", "Twilight"))
        self.assertFalse(os.path.exists(self.db))
        self.save(typed="discord-2")
        self.assertIsNone(gw2_store.set_goal("discord-1", "Twilight"))
        # Readers make nothing, and do without a table from before L5.
        self.assertIsNone(gw2_store.goal("discord-2"))
        self.assertFalse(gw2_store.clear_goal("discord-2"))
        self.assertEqual(gw2_store.forget("discord-3"), gw2_store.Forgot(False, True))
        self.assertEqual(gw2_store.export("discord-2")["goals"], [])
        self.assertNotIn("gw2_goals", self.tables())
        self.link_and_move_with_no_goals()

    def link_and_move_with_no_goals(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-2": "web-alice"}):
            self.assertEqual(gw2_store.move("discord-2", "web-alice").outcome, gw2_store.MOVE_MOVED)
        self.assertNotIn("gw2_goals", self.tables())

    def test_kept_beside_a_key_of_theirs(self):
        self.save()
        kept = gw2_store.set_goal("discord-1", "  Twilight ")
        self.assertEqual((kept.name, kept.weight), ("Twilight", None))
        self.assertEqual(gw2_store.goal("discord-1"), kept)
        self.assertIsNone(gw2_store.goal("discord-2"))
        self.assertIsNone(gw2_store.goal(""))
        self.assertEqual(self.goals(), [("discord-1", "discord-1", "Twilight", None)])
        again = gw2_store.set_goal("discord-1", "Obsidian", "heavy")
        self.assertEqual(gw2_store.goal("discord-1"), again)
        self.assertEqual(self.goals(), [("discord-1", "discord-1", "Obsidian", "heavy")])
        self.assertIsNone(gw2_store.set_goal("discord-2", "Twilight"))

    def test_out_of_shape(self):
        self.save()
        with patch.object(fritz_utils, "GW2_ENABLED", False), self.assertRaises(RuntimeError):
            gw2_store.set_goal("discord-1", "Twilight")
        for user, name, weight in (("", "Twilight", None), ("discord-1", "", None), ("discord-1", "   ", None),
                                   ("discord-1", None, None), ("discord-1", "x" * 101, None),
                                   ("discord-1", "Obsidian", "Heavy"), ("discord-1", "Obsidian", "")):
            with self.subTest(user=user, name=name, weight=weight), self.assertRaises(ValueError):
                gw2_store.set_goal(user, name, weight)
        self.assertEqual(gw2_store.set_goal("discord-1", " " + "x" * 100 + " ").name, "x" * 100)
        with self.assertRaises(ValueError):
            gw2_store._their_ids(None, "discord-1", "gw2_keys_rebuilt")

    def test_under_the_key_s_link(self):
        links = patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"})
        links.start()
        self.save()
        self.assertIsNone(gw2_store.set_goal("discord-1", "Twilight"))       # the resolved id's, not the typed
        gw2_store.set_goal("web-alice", "Twilight")
        self.assertEqual(self.goals(), [("web-alice", "discord-1", "Twilight", None)])
        self.assertEqual(gw2_store.goal("web-alice").name, "Twilight")
        links.stop()
        # The link gone: the one who typed it holds it, as the key.
        self.assertIsNone(gw2_store.goal("web-alice"))
        self.assertIsNone(gw2_store.set_goal("web-alice", "Sunrise"))
        self.assertEqual(gw2_store.export("web-alice")["goals"], [])
        self.assertEqual([g["name"] for g in gw2_store.export("discord-1")["goals"]], ["Twilight"])
        self.assertFalse(gw2_store.clear_goal("web-alice"))
        self.assertTrue(gw2_store.clear_goal("discord-1"))
        self.assertEqual(self.goals(), [])

    def test_cleared_by_resolved_or_typed_id(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.save()
            for who in ("web-alice", "discord-1"):
                with self.subTest(who=who):
                    gw2_store.set_goal("web-alice", "Twilight")
                    self.assertTrue(gw2_store.clear_goal(who))
                    self.assertFalse(gw2_store.clear_goal(who))
                    self.assertIsNone(gw2_store.goal("web-alice"))
        self.assertFalse(gw2_store.clear_goal(""))
        self.assertIsNotNone(gw2_store.status_of("discord-1"))      # the key stays

    def test_forget_takes_it_from_the_files(self):
        self.save()
        self.save(typed="discord-2", key=_KEY2)
        gw2_store.set_goal("discord-2", "Sunrise")
        gw2_store.set_goal("discord-1", "Zzyzx Unforgettable Blade")
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(True, True, True))
        self.assertNotIn(b"Zzyzx Unforgettable Blade", self.files())
        self.assertEqual(self.goals(), [("discord-2", "discord-2", "Sunrise", None)])
        self.assertEqual(gw2_store.forget("discord-1"), gw2_store.Forgot(False, True))

    def test_a_goal_with_no_key_is_forgotten_too(self):
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("DELETE FROM gw2_keys")
            conn.commit()
        finally:
            conn.close()
        idle = self.hold_the_database_open()
        idle.execute("BEGIN")
        idle.execute("SELECT COUNT(*) FROM gw2_goals").fetchone()
        done = gw2_store.forget("discord-1")
        idle.execute("COMMIT")
        self.assertEqual((done.dropped, done.goal), (False, True))
        self.assertFalse(done.wal_clean)        # checkpointed after a goal alone too
        self.assertEqual(gw2_store.describe_forget(done),
                         "I hold no Guild Wars 2 key of yours. I have deleted the goal you saved.")

    def test_said_when_forgotten(self):
        self.assertIn("I have deleted your Guild Wars 2 key and the goal you saved. ",
                      gw2_store.describe_forget(gw2_store.Forgot(True, True, True)))
        self.assertIn("I have deleted your Guild Wars 2 key. ", gw2_store.describe_forget(gw2_store.Forgot(True, True)))
        self.assertEqual(gw2_store.describe_forget(gw2_store.Forgot(False, True)), "I hold no Guild Wars 2 key of yours.")

    def test_replaced_or_cleared_it_is_rebuilt_away(self):
        self.save()
        rebuilt = []
        real = gw2_store._rebuild_goals
        with patch.object(gw2_store, "_rebuild_goals", lambda conn: rebuilt.append(1) or real(conn)):
            gw2_store.set_goal("discord-1", "Twilight")
            self.assertEqual(rebuilt, [])
            gw2_store.set_goal("discord-1", "Sunrise")
            self.assertEqual(rebuilt, [1])
            gw2_store.clear_goal("discord-1")
            self.assertEqual(rebuilt, [1, 1])
        self.assertEqual(self.goals(), [])
        self.assertIn("idx_gw2_goals_typed",
                      self.column("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'gw2_goals'"))
        self.assertNotIn("gw2_goals_rebuilt", self.tables())

    def test_a_key_registered_again_takes_its_goal_along(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.save()
            gw2_store.set_goal("web-alice", "Twilight")
            self.save(typed="web-alice", key=_KEY2)
            self.assertEqual(self.goals(), [("web-alice", "web-alice", "Twilight", None)])
        # The link gone, the goal is still the key's.
        self.assertEqual(gw2_store.goal("web-alice").name, "Twilight")
        self.assertEqual([g["name"] for g in gw2_store.export("web-alice")["goals"]], ["Twilight"])
        self.assertTrue(gw2_store.clear_goal("web-alice"))

    def test_a_goal_left_behind_comes_with_the_key(self):
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.save(key=_KEY2)            # registered again, now linked: the old key goes
            self.assertEqual(self.column("SELECT user_id FROM gw2_keys"), ["web-alice"])
            self.assertEqual(self.goals(), [("web-alice", "discord-1", "Twilight", None)])
            self.assertEqual(gw2_store.goal("web-alice").name, "Twilight")
            self.assertEqual(len(gw2_store.export("discord-1")["goals"]), 1)

    def test_the_primary_s_own_goal_wins_over_one_left_behind(self):
        self.save(typed="web-alice", key=_KEY2)
        gw2_store.set_goal("web-alice", "Sunrise")
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        rebuilt = []
        real = gw2_store._rebuild_goals
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}), \
                patch.object(gw2_store, "_rebuild_goals", lambda conn: rebuilt.append(1) or real(conn)):
            self.save()
            self.assertEqual(self.goals(), [("web-alice", "discord-1", "Sunrise", None)])
            self.assertEqual(gw2_store.goal("web-alice").name, "Sunrise")
        self.assertEqual(rebuilt, [1])

    def test_of_two_left_behind_the_newest_comes(self):
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("INSERT INTO gw2_goals VALUES ('discord-8', 'discord-1', 'Sunrise', NULL, '2000-01-01')")
            conn.commit()
        finally:
            conn.close()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.save(key=_KEY2)
            self.assertEqual(self.goals(), [("web-alice", "discord-1", "Twilight", None)])

    def test_another_person_s_goal_stays_when_a_key_is_registered(self):
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.save()
            gw2_store.set_goal("web-alice", "Twilight")
        self.save(typed="web-alice", key=_KEY2)     # through no link: the old key was another's
        self.assertEqual(self.goals(), [("web-alice", "discord-1", "Twilight", None)])
        self.assertIsNone(gw2_store.goal("web-alice"))
        self.assertEqual([g["name"] for g in gw2_store.export("discord-1")["goals"]], ["Twilight"])
        with self.assertLogs("gw2_store", "WARNING") as logs:
            gw2_store.set_goal("web-alice", "Sunrise")
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["gw2: a goal saved through a link that no longer holds was replaced"])
        self.assertEqual(self.goals(), [("web-alice", "web-alice", "Sunrise", None)])
        with self.assertNoLogs("gw2_store", "WARNING"):
            gw2_store.set_goal("web-alice", "Twilight")

    def test_cleared_by_a_resolved_id_once(self):
        self.assertFalse(gw2_store.clear_goal_of("web-alice"))
        self.save(typed="discord-3", key=_KEY2)
        self.assertFalse(gw2_store.clear_goal_of("discord-3"))       # no table yet
        gw2_store.set_goal("discord-3", "Sunrise")
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("INSERT INTO gw2_goals VALUES ('web-alice', 'discord-1', 'Twilight', NULL, 'then')")
            conn.commit()
        finally:
            conn.close()
        # A chain, A -> B -> C: A's turn runs as B, and only B's goal goes.
        rebuilt = []
        real = gw2_store._rebuild_goals
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice", "web-alice": "discord-3"}), \
                patch.object(gw2_store, "_rebuild_goals", lambda conn: rebuilt.append(1) or real(conn)):
            self.assertTrue(gw2_store.clear_goal_of("web-alice"))
            self.assertFalse(gw2_store.clear_goal_of("web-alice"))
        self.assertEqual(rebuilt, [1])
        self.assertEqual(self.goals(), [("discord-3", "discord-3", "Sunrise", None)])
        # Only by goal()'s rule: one filed through a link since gone is not theirs.
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("INSERT INTO gw2_goals VALUES ('web-alice', 'discord-1', 'Twilight', NULL, 'then')")
            conn.commit()
        finally:
            conn.close()
        self.assertFalse(gw2_store.clear_goal_of("web-alice"))
        self.assertFalse(gw2_store.clear_goal_of(""))
        self.assertEqual(len(self.goals()), 2)

    def test_exported(self):
        self.save()
        kept = gw2_store.set_goal("discord-1", "Obsidian", "light")
        self.assertEqual(gw2_store.export("discord-1")["goals"],
                         [{"name": "Obsidian", "weight": "light", "set_at": kept.set_at}])
        self.assertEqual(gw2_store.export("discord-2")["goals"], [])


class TestMovingTheGoal(StoreCase):
    """move() takes the goal where the key goes."""

    def setUp(self):
        super().setUp()
        patcher = patch.object(gw2_store, "audit_log", lambda event, **fields: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def goals(self) -> dict:
        conn = sqlite3.connect(self.db)
        try:
            return {user: (typed, name) for user, typed, name in
                    conn.execute("SELECT user_id, typed_id, name FROM gw2_goals")}
        finally:
            conn.close()

    def both(self, alias_goal="Twilight", primary_goal="Sunrise"):
        self.save()
        self.save(typed="web-alice", key=_KEY2)
        if primary_goal:
            gw2_store.set_goal("web-alice", primary_goal)
        if alias_goal:
            gw2_store.set_goal("discord-1", alias_goal)
        patcher = patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_with_the_key(self):
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_MOVED)
            self.assertEqual(gw2_store.goal("web-alice").name, "Twilight")
            self.assertIsNone(gw2_store.goal("discord-1"))
        self.assertEqual(self.goals(), {"web-alice": ("discord-1", "Twilight")})

    def test_the_kept_key_s_goal(self):
        for keep, outcome, left in (("alias", gw2_store.MOVE_REPLACED, "Twilight"),
                                    ("primary", gw2_store.MOVE_KEPT_PRIMARY, "Sunrise")):
            with self.subTest(keep=keep):
                self.setUp()
                self.both()
                rebuilt = []
                real = gw2_store._rebuild_goals
                with patch.object(gw2_store, "_rebuild_goals", lambda conn: rebuilt.append(1) or real(conn)):
                    self.assertEqual(gw2_store.move("discord-1", "web-alice", keep=keep).outcome, outcome)
                self.assertEqual(rebuilt, [1])      # two goals made one: the other's rebuilt away
                self.assertEqual(gw2_store.goal("web-alice").name, left)
                self.assertEqual(len(self.goals()), 1)
                self.assertNotIn(b"Sunrise" if left == "Twilight" else b"Twilight", self.files())

    def test_else_the_other_s(self):
        for keep, alias_goal, primary_goal, left in (("primary", "Twilight", None, ("discord-1", "Twilight")),
                                                     ("alias", None, "Sunrise", ("web-alice", "Sunrise"))):
            with self.subTest(keep=keep):
                self.setUp()
                self.both(alias_goal, primary_goal)
                gw2_store.move("discord-1", "web-alice", keep=keep)
                self.assertEqual(self.goals(), {"web-alice": left})

    def test_none_moves_when_the_key_does_not(self):
        self.both()
        self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_BOTH)
        self.assertEqual(self.goals(), {"discord-1": ("discord-1", "Twilight"), "web-alice": ("web-alice", "Sunrise")})

    def test_another_person_s_is_never_cleared(self):
        self.save()
        gw2_store.set_goal("discord-1", "Twilight")
        conn = sqlite3.connect(self.db)
        try:
            # Under the primary, filed through a link since gone: another person's.
            conn.execute("INSERT INTO gw2_goals (user_id, typed_id, name, weight, set_at) "
                         "VALUES ('web-alice', 'discord-9', 'Sunrise', NULL, 'then')")
            # And one under the alias that is not the alias's own.
            conn.commit()
        finally:
            conn.close()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            self.assertEqual(gw2_store.move("discord-1", "web-alice").outcome, gw2_store.MOVE_MOVED)
        self.assertEqual(self.goals(), {"discord-1": ("discord-1", "Twilight"),
                                        "web-alice": ("discord-9", "Sunrise")})

    def test_a_goal_under_the_alias_not_its_own_stays(self):
        self.save()
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("CREATE TABLE gw2_goals (user_id TEXT PRIMARY KEY, typed_id TEXT NOT NULL, "
                         "name TEXT NOT NULL, weight TEXT, set_at TEXT NOT NULL)")
            conn.execute("INSERT INTO gw2_goals VALUES ('discord-1', 'discord-9', 'Sunrise', NULL, 'then')")
            conn.commit()
        finally:
            conn.close()
        with patch.dict(fritz_utils.IDENTITY_LINKS, {"discord-1": "web-alice"}):
            gw2_store.move("discord-1", "web-alice")
        self.assertEqual(self.goals(), {"discord-1": ("discord-9", "Sunrise")})
