"""gw2_store: plans/15-guild-wars-2.md, G3.

A database of each test's own. The secret is the environment's unless a test
is about the file one, which runs with secret_box's DPAPI stood in for by the
same reversible fake test_secret_box uses.
"""
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import fritz_utils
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
        self.assertEqual(gw2_store.export("discord-1"), {"registered": False, "keys": []})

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
        self.assertEqual(gw2_store.export(""), {"registered": False, "keys": []})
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


class TestTheHostCommandWaitsForG4(unittest.TestCase):
    def test_it_says_so(self):
        with open(gw2_store.__file__, encoding="utf-8") as f:
            source = f.read()
        self.assertIn('if __name__ == "__main__":', source)
        self.assertIn("plan 15's G4", source.split('if __name__ == "__main__":', 1)[1])


if __name__ == "__main__":
    unittest.main()
