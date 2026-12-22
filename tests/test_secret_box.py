"""secret_box: plans/15-guild-wars-2.md, G2.

Off Windows, DPAPI is stood in for by a reversible fake, so the file's rules
(made once, never cached as missing, a lost one replaced only together with
its rows) run on CI; the real DPAPI round trip runs where Windows is.
"""
import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import secret_box

_OWNER = "discord-111"
_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"


def _fake_protect(raw: bytes) -> bytes:
    return b"FAKE" + bytes(b ^ 0x5A for b in raw)


def _fake_unprotect(blob: bytes) -> bytes | None:
    if not blob.startswith(b"FAKE"):
        return None
    return bytes(b ^ 0x5A for b in blob[4:])


class BoxTestCase(unittest.TestCase):
    """A fresh process's box: nothing loaded, a file path of its own, and no
    secret in the environment."""

    windows = True

    def setUp(self):
        folder = tempfile.mkdtemp(prefix="fritz-secret-")
        self.addCleanup(shutil.rmtree, folder, True)
        self.path = os.path.join(folder, "com.divora.fritz", "gw2-secret.bin")
        for target, value in (("SECRET_PATH", self.path), ("_BOX", None), ("_WINDOWS", self.windows),
                              ("_protect", _fake_protect), ("_unprotect", _fake_unprotect)):
            patcher = patch.object(secret_box, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(secret_box.fritz_utils, "GW2_KEY_SECRET", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def another_process_writes(self, raw: bytes = b"\x07" * 32) -> secret_box.Box:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(_fake_protect(raw))
        return secret_box.Box(raw)


class TestTheBox(unittest.TestCase):

    def test_a_round_trip(self):
        box = secret_box.Box(b"s" * 32)
        token = box.seal(_OWNER, _KEY)
        self.assertNotIn(_KEY, token)
        self.assertNotIn(_OWNER, token)
        self.assertEqual(box.open(token, _OWNER), _KEY)

    def test_another_secret_or_owner_opens_nothing(self):
        token = secret_box.Box(b"s" * 32).seal(_OWNER, _KEY)
        self.assertIsNone(secret_box.Box(b"t" * 32).open(token, _OWNER))
        self.assertIsNone(secret_box.Box(b"s" * 32).open(token, "discord-222"))
        for junk in ("", "not a token", "gAAAAA" + "x" * 80, None, 42):
            with self.subTest(junk=junk):
                self.assertIsNone(secret_box.Box(b"s" * 32).open(junk, _OWNER))

    def test_its_id_says_nothing_of_its_key(self):
        secret = b"s" * 32
        box = secret_box.Box(secret)
        self.assertRegex(box.id, r"^[0-9a-f]{8}$")
        self.assertNotEqual(box.id, hashlib.sha256(secret).hexdigest()[:8])
        self.assertNotEqual(box.id, hashlib.sha256(secret_box._KEY_LABEL + secret).hexdigest()[:8])
        self.assertEqual(box.id, secret_box.Box(secret).id)
        self.assertNotEqual(box.id, secret_box.Box(b"t" * 32).id)
        self.assertEqual(repr(box), f"<secret_box.Box {box.id}>")


class TestWhereTheSecretComesFrom(BoxTestCase):

    def test_the_environment_first(self):
        self.another_process_writes()
        with patch.object(secret_box.fritz_utils, "GW2_KEY_SECRET", "c" * 40):
            self.assertEqual(secret_box.current_id(), secret_box.Box(b"c" * 40).id)

    def test_then_the_file(self):
        written = self.another_process_writes()
        self.assertEqual(secret_box.current_id(), written.id)

    def test_none_off_windows_without_the_environment(self):
        self.another_process_writes()
        with patch.object(secret_box, "_WINDOWS", False):
            self.assertIsNone(secret_box.current())
            with self.assertRaises(secret_box.NoSecret):
                secret_box.mint(lambda new_id: self.fail("nothing to mark"))
        self.assertTrue(os.path.exists(self.path))

    def test_a_box_that_started_empty_sees_a_file_made_since(self):
        self.assertIsNone(secret_box.current())          # never cached as missing
        written = self.another_process_writes()
        self.assertEqual(secret_box.current_id(), written.id)

    def test_one_that_loaded_is_kept(self):
        written = self.another_process_writes()
        self.assertEqual(secret_box.current_id(), written.id)
        os.remove(self.path)
        self.assertEqual(secret_box.current_id(), written.id)

    def test_a_file_that_does_not_open_is_no_secret(self):
        os.makedirs(os.path.dirname(self.path))
        for blob in (b"another profile's", _fake_protect(b"short")):
            with self.subTest(blob=blob):
                with open(self.path, "wb") as f:
                    f.write(blob)
                with self.assertLogs("secret_box", "WARNING"):
                    self.assertIsNone(secret_box.current())

    def test_the_real_one_is_in_local_app_data(self):
        local = os.path.join(tempfile.gettempdir(), "AppData", "Local")
        with patch.dict(os.environ, {"LOCALAPPDATA": local}):
            self.assertEqual(secret_box.default_path(),
                             os.path.join(local, "com.divora.fritz", "gw2-secret.bin"))


class TestWhetherAKeyCouldBeKept(BoxTestCase):
    """can_keep(): asked before a key is sent to ArenaNet (G4)."""

    def test_windows_can_always_make_one(self):
        self.assertTrue(secret_box.can_keep())
        self.assertFalse(os.path.exists(self.path))         # asking makes nothing

    def test_elsewhere_only_with_the_environment(self):
        with patch.object(secret_box, "_WINDOWS", False):
            self.assertFalse(secret_box.can_keep())
            with patch.object(secret_box.fritz_utils, "GW2_KEY_SECRET", "c" * 40):
                self.assertTrue(secret_box.can_keep())

    def test_a_secret_that_loads_is_enough(self):
        self.another_process_writes()
        with patch.object(secret_box, "_WINDOWS", False):
            # current() reads the file only on Windows; a box already held counts.
            self.assertFalse(secret_box.can_keep())
        self.assertTrue(secret_box.can_keep())
        with patch.object(secret_box, "_WINDOWS", False):
            self.assertTrue(secret_box.can_keep())


class TestTheSuiteIsSandboxed(unittest.TestCase):

    def test_conftest_moved_the_secret(self):
        self.assertIn("fritz-tests-", secret_box.SECRET_PATH)
        self.assertNotEqual(secret_box.SECRET_PATH, secret_box.default_path())


class TestMintingOne(BoxTestCase):

    def test_made_once_and_after_its_rows_are_marked(self):
        order = []

        def before(new_id):
            order.append(("marked", new_id, os.path.exists(self.path)))

        box = secret_box.mint(before)
        self.assertEqual(order, [("marked", box.id, False)])      # before the file exists
        self.assertTrue(os.path.exists(self.path))
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(secret_box.current_id(), box.id)     # what a fresh process reads
        self.assertIs(secret_box.mint(lambda new_id: self.fail("one loads")), box)

    def test_nothing_is_made_when_its_rows_could_not_be_marked(self):
        def before(new_id):
            raise RuntimeError("the store's transaction failed")

        with self.assertRaises(RuntimeError):
            secret_box.mint(before)
        self.assertFalse(os.path.exists(self.path))
        self.assertIsNone(secret_box.current())

    def test_one_that_loads_is_used_not_replaced(self):
        written = self.another_process_writes()
        self.assertEqual(secret_box.mint(lambda new_id: self.fail("one loads")).id, written.id)

    def test_one_made_meanwhile_by_another_process_is_never_overwritten(self):
        written = []

        def before(new_id):
            written.append(self.another_process_writes(b"\x09" * 32))

        with self.assertRaises(FileExistsError):
            secret_box.mint(before)
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(secret_box.current_id(), written[0].id)

    def test_a_race_to_make_it_is_lost_not_won_by_overwriting(self):
        """Made between the look and the write: O_EXCL refuses to create
        over it, whatever the look said."""
        written = []

        def before(new_id):
            written.append(self.another_process_writes(b"\x0b" * 32))
            looked = patch.object(secret_box.os.path, "exists", lambda path: False)
            looked.start()
            self.addCleanup(looked.stop)

        with self.assertRaises(FileExistsError):
            secret_box.mint(before)
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), _fake_protect(b"\x0b" * 32))

    def test_one_that_does_not_open_is_moved_aside(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "wb") as f:
            f.write(b"another profile's")
        with self.assertLogs("secret_box", "WARNING"):
            box = secret_box.mint(lambda new_id: None)
        with open(self.path + ".unreadable", "rb") as f:
            self.assertEqual(f.read(), b"another profile's")
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(secret_box.current_id(), box.id)

    def test_one_moved_aside_never_replaces_an_earlier_one(self):
        os.makedirs(os.path.dirname(self.path))
        for name, held in ((".unreadable", b"the first profile's"), ("", b"the second profile's")):
            with open(self.path + name, "wb") as f:
                f.write(held)
        with self.assertLogs("secret_box", "WARNING"):
            secret_box.mint(lambda new_id: None)
        for name, held in ((".unreadable", b"the first profile's"), (".unreadable.1", b"the second profile's")):
            with open(self.path + name, "rb") as f:
                self.assertEqual(f.read(), held)

    def test_on_disk_before_the_rows_relying_on_it_are_committed(self):
        flushed = []
        real_fsync = os.fsync

        def fsync(fd):
            flushed.append(fd)
            real_fsync(fd)

        with patch.object(secret_box.os, "fsync", fsync):
            secret_box.mint(lambda new_id: None)
        self.assertEqual(len(flushed), 1)

    def test_a_short_write_leaves_nothing_behind(self):
        with patch.object(secret_box.os, "write", lambda fd, data: 1), self.assertRaises(OSError):
            secret_box.mint(lambda new_id: None)
        self.assertFalse(os.path.exists(self.path))
        self.assertIsNone(secret_box.current())

    def test_windows_refusing_makes_nothing(self):
        with patch.object(secret_box, "_protect", lambda raw: None), self.assertRaises(secret_box.NoSecret):
            secret_box.mint(lambda new_id: self.fail("nothing is made"))
        self.assertFalse(os.path.exists(self.path))


@unittest.skipUnless(sys.platform == "win32", "DPAPI is Windows'")
class TestDpapi(unittest.TestCase):

    def test_a_round_trip_for_this_user(self):
        raw = os.urandom(32)
        blob = secret_box._dpapi(raw, True)
        self.assertNotIn(raw, blob)
        self.assertEqual(secret_box._dpapi(blob, False), raw)

    def test_another_programs_blob_does_not_open(self):
        self.assertIsNone(secret_box._dpapi(b"not a dpapi blob", False))

    def test_a_secret_made_and_read_back_through_it(self):
        """mint and a fresh process's load, with the real DPAPI, in a folder
        of the test's own."""
        folder = tempfile.mkdtemp(prefix="fritz-dpapi-")
        self.addCleanup(shutil.rmtree, folder, True)
        path = os.path.join(folder, "gw2-secret.bin")
        with patch.object(secret_box, "SECRET_PATH", path), patch.object(secret_box, "_BOX", None), \
                patch.object(secret_box.fritz_utils, "GW2_KEY_SECRET", None):
            made = secret_box.mint(lambda new_id: None)
            with open(path, "rb") as f:
                self.assertNotIn(b"FAKE", f.read())
            with patch.object(secret_box, "_BOX", None):
                self.assertEqual(secret_box.current_id(), made.id)
                token = made.seal(_OWNER, _KEY)
                self.assertEqual(secret_box.current().open(token, _OWNER), _KEY)


if __name__ == "__main__":
    unittest.main()


class TestTakingOneBack(BoxTestCase):

    def test_the_one_just_made(self):
        box = secret_box.mint(lambda new_id: None)
        with self.assertLogs("secret_box", "WARNING"):
            secret_box.unmint(box.id)
        self.assertFalse(os.path.exists(self.path))
        self.assertIsNone(secret_box.current())

    def test_never_another(self):
        box = secret_box.mint(lambda new_id: None)
        with self.assertNoLogs("secret_box", "WARNING"):
            secret_box.unmint("another")
        self.assertIs(secret_box._BOX, box)
        self.assertEqual(secret_box.current_id(), box.id)
        self.assertTrue(os.path.exists(self.path))
        # Nor a file another process wrote since, whatever this one holds.
        written = self.another_process_writes(b"\x0d" * 32)
        with self.assertLogs("secret_box", "WARNING"):
            secret_box.unmint(box.id)
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(secret_box.current_id(), written.id)


class TestReadAgainBeforeAWrite(BoxTestCase):

    def test_a_secret_another_process_took_back_is_not_used(self):
        box = secret_box.mint(lambda new_id: None)
        os.remove(self.path)                                   # unmint, in another process
        self.assertIs(secret_box.current(), box)               # what a reader keeps
        self.assertIsNone(secret_box.current(fresh=True))
        written = self.another_process_writes(b"\x0e" * 32)
        self.assertEqual(secret_box.current(fresh=True).id, written.id)

    def test_the_environment_s_is_never_read_again(self):
        with patch.object(secret_box.fritz_utils, "GW2_KEY_SECRET", "e" * 40), \
                patch.object(secret_box, "_load", side_effect=AssertionError("read again")):
            patcher = patch.object(secret_box, "_BOX", secret_box.Box(b"e" * 40))
            patcher.start()
            self.addCleanup(patcher.stop)
            self.assertIsNotNone(secret_box.current(fresh=True))
