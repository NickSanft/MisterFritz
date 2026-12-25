"""
The web chat's pictures: on the disk for as long as the turn that looks at
them, and only the one the page shows goes with a message. Every upload used
to be kept for good, and one taken off the page again was still sent.
"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import test_admin_panel as panel
from test_admin_panel import ALICE_ID, _TINY_PNG, _build_client, _login, admin_panel, privacy, uploads


class _InAFolderOfItsOwn(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        for stub in (patch.dict(uploads._waiting, clear=True), patch.object(admin_panel, "audit_log")):
            stub.start()
            self.addCleanup(stub.stop)

    def files(self):
        return sorted(name for _, _, names in os.walk("temp_images") for name in names)

    def old(self, path, days=2):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x")
        then = time.time() - days * 24 * 60 * 60
        os.utime(path, (then, then))
        return os.path.abspath(path)


class TestAPictureGoesWithItsTurn(_InAFolderOfItsOwn):
    def setUp(self):
        super().setUp()
        self.client = _build_client()
        _login(self.client)
        self.seen, self.answer = [], lambda: {"text": "A cat.", "image_paths": []}

        def ask_stuff(*_args, user_image_paths=None, **_kwargs):
            # As his eyes find them: there, while the turn lasts.
            self.seen.append([open(path, "rb").read() == _TINY_PNG for path in user_image_paths or []])
            return self.answer()

        stub = patch.dict(sys.modules, {"mister_fritz": MagicMock(ask_stuff=ask_stuff)})
        stub.start()
        self.addCleanup(stub.stop)

    def attach(self, name="cat.png"):
        r = self.client.post("/chat/upload/image", files={"file": (name, _TINY_PNG, "image/png")})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["url"].rsplit("/", 1)[1]

    def say(self, **form):
        return self.client.post("/chat/stream", data={"message": "What is it?", **form})

    def test_it_is_deleted_once_he_has_answered(self):
        picture = self.attach()
        self.assertEqual(self.files(), [picture])
        self.assertIn("A cat.", self.say(picture=picture).text)
        self.assertEqual((self.seen, self.files()), ([[True]], []))

    def test_and_when_the_turn_fails(self):
        def fail():
            raise RuntimeError("no model")

        self.answer = fail
        with self.assertLogs("admin_panel", level="ERROR"):
            self.assertIn("event: error", self.say(picture=self.attach()).text)
        self.assertEqual((self.seen, self.files()), ([[True]], []))

    def test_one_taken_off_the_page_isnt_sent(self):
        self.attach()
        self.say(picture="")
        self.assertEqual(self.seen, [[]])

    def test_only_the_one_that_is_shown_goes(self):
        """The page shows one: the last attached, in the place of the one before."""
        first, second = self.attach("first.png"), self.attach("second.png")
        self.say(picture=second)
        self.assertEqual((self.seen, self.files()), ([[True]], [first]))

    def test_a_page_from_before_says_nothing_of_it(self):
        self.attach()
        self.say()
        self.assertEqual((self.seen, self.files()), ([[True]], []))

    def test_one_that_is_gone_is_said_to_be(self):
        """He was started again since, or it was a day old."""
        picture = self.attach()
        uploads._waiting.clear()
        r = self.say(picture=picture)
        self.assertEqual((r.status_code, self.seen), (409, []))
        self.assertIn("attach it again", r.text)

    def test_the_rest_goes_when_one_of_them_is_gone(self):
        """They are asked to attach it again: nothing is left of the first try."""
        here = self.attach()
        self.assertEqual(self.say(picture=[here, "1_gone.png"]).status_code, 409)
        self.assertEqual((self.seen, self.files(), uploads._waiting), ([], [], {}))

    def test_the_log_doesnt_keep_its_name(self):
        self.attach("biopsy-results.png")
        self.assertNotIn("biopsy", str(admin_panel.audit_log.call_args_list))

    def test_anothers_picture_cannot_be_named(self):
        picture = self.attach()
        other = _build_client()
        _login(other, "bob")
        self.assertEqual(other.post("/chat/stream", data={"message": "Mine?", "picture": picture}).status_code, 409)
        self.assertEqual((self.seen, self.files()), ([], [picture]))

    def test_the_page_names_what_it_shows(self):
        code = self.client.get("/chat").text
        sending = code[code.index('form.addEventListener("submit"'):]
        # Read before the chip is cleared, which forgets it.
        self.assertLess(sending.index("const picture = pendingMeta ?"), sending.index("clearPending();"))
        self.assertIn('fd.append("picture", picture);', sending)


class TestForgottenWithThem(_InAFolderOfItsOwn):
    def waiting(self, identity, name="1_cat.png"):
        path = os.path.join(uploads.folder(identity), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(_TINY_PNG)
        uploads.wait(identity, path)
        return path

    def test_what_still_waits_goes_and_nobody_elses(self):
        self.waiting(ALICE_ID)
        self.waiting(ALICE_ID, "2_dog.png")
        # An underscore may be in a name, and web-Alice is another person:
        # nobody's folder is part of another's, or the same to Windows.
        others = {who: [self.waiting(who)] for who in (ALICE_ID + "_2", ALICE_ID.replace("a", "A"))}
        self.assertEqual(privacy.forget_pictures(ALICE_ID), 2)
        self.assertEqual(uploads._waiting, others)
        self.assertEqual({path for (path,) in others.values()},
                         {os.path.abspath(p) for p in Path("temp_images").rglob("*.png")})
        self.assertEqual(len(os.listdir("temp_images")), 2, "their folder has their name")
        self.assertEqual(privacy.forget_pictures(ALICE_ID), 0)

    def test_the_folder_is_the_accounts_own_when_it_is_linked(self):
        self.waiting(ALICE_ID)
        with patch.object(panel.fritz_utils, "IDENTITY_LINKS", {ALICE_ID: "discord-1"}):
            self.assertEqual(privacy.forget_pictures(ALICE_ID), 1)
        self.assertEqual(self.files(), [])

    def test_forget_all_counts_them_and_names_a_refusal(self):
        self.waiting(ALICE_ID)
        others = {name: MagicMock(return_value=0) for name in admin_panel._KEPT if name != "forget_pictures"}
        with patch.multiple(privacy, **others):
            result = privacy.forget_all(ALICE_ID)
            self.assertEqual((result["pictures"], result["failed"]), (1, []))
            self.waiting(ALICE_ID)
            with patch.object(uploads.os, "remove", side_effect=PermissionError("in use")), \
                    self.assertLogs("privacy", level="WARNING"):
                self.assertEqual(privacy.forget_all(ALICE_ID)["failed"], ["forget_pictures"])


class TestSweptUp(_InAFolderOfItsOwn):
    def test_what_no_turn_came_for_in_a_day(self):
        gone = [self.old("temp_images/web-alice/1_old.png"), self.old("temp_images/discord-1_1.png"),
                self.old("temp_audio/discord-1_1.ogg")]
        new = self.old("temp_images/web-alice/2_new.png", days=0.5)
        uploads.wait(ALICE_ID, gone[0])
        uploads.wait(ALICE_ID, new)
        uploads.sweep()
        self.assertEqual([os.path.exists(path) for path in (*gone, new)], [False, False, False, True])
        self.assertEqual(uploads._waiting, {ALICE_ID: [new]})
        # Nor is a folder left with somebody's name.
        self.old("temp_images/web-bob/1_old.png")
        uploads.sweep()
        self.assertEqual(os.listdir("temp_images"), ["web-alice"])

    def test_at_every_start_once_the_store_is_his(self):
        """And each night: tests/test_scheduler.py."""
        for main in ("main_discord", "main_local", "main_telegram"):
            source = (Path(admin_panel.__file__).parent / f"{main}.py").read_text(encoding="utf-8")
            with self.subTest(main=main):
                for what in ("traces.tidy()", "uploads.sweep()"):
                    self.assertEqual(source.count(what), 1)
                    self.assertLess(source.index("brain_lock.hold("), source.index(what))

    def test_nothing_there_yet(self):
        uploads.sweep()
        self.assertEqual(os.listdir(), [])

    def test_one_that_cant_be_deleted_is_left_for_the_next(self):
        path = self.old("temp_images/web-alice/1_old.png")
        with patch.object(uploads.os, "remove", side_effect=PermissionError("in use")), \
                self.assertLogs("uploads", level="WARNING"):
            uploads.sweep()
        self.assertTrue(os.path.exists(path))
        uploads.sweep()
        self.assertFalse(os.path.exists(path))

    def test_two_at_once(self):
        """The night's and somebody's forget: neither trips over the other."""
        for i in range(40):
            self.old(f"temp_images/web-alice/{i}.png")
        failed = []

        def run(what):
            try:
                what()
            except Exception as e:
                failed.append(e)

        threads = [threading.Thread(target=run, args=(what,)) for what in (uploads.sweep, lambda: uploads.forget(ALICE_ID))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(15)
        self.assertEqual((failed, self.files()), ([], []))


if __name__ == "__main__":
    unittest.main()
