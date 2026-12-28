"""What scripts/try_installer.py holds an installer to (plan 19, I6).

It installs and uninstalls Fritz for real, so only GitHub's machine runs the
whole of it. Here is what must be right before it does: that it keeps off a PC
he lives on, and that it would notice.
"""
import contextlib
import gc
import importlib.util
import io
import json
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Run as a program, it finds the pack's script beside it.
with patch.dict(sys.modules, {"build_brain_pack": _script("build_brain_pack")}):
    trying = _script("try_installer")


class OnAPc(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = pathlib.Path(folder.name)
        self.env = {"USERPROFILE": str(self.tmp), "LOCALAPPDATA": str(self.tmp / "Local"), "APPDATA": str(self.tmp / "Roaming")}
        self.at = trying.Places(self.env)
        self.built = self.tmp / "built"
        self.write(self.built / "python" / "python.exe", "a python")
        self.write(self.built / "app" / "main_local.py", "him")
        quiet = contextlib.redirect_stdout(io.StringIO())
        self.said = quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    @staticmethod
    def write(file, text=""):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")

    def installed(self, *_, **__):
        """What the installer does, done here."""
        for name in trying.BESIDE - {"brain"}:
            self.write(self.at.program / name)
        for file, _ in trying.files_in(self.built).items():
            self.write(self.at.program / "brain" / file, (self.built / file).read_text(encoding="utf-8"))
        for shortcut in self.at.shortcuts:
            self.write(shortcut)
        return subprocess.CompletedProcess([], 0)


class TestTheTrial(OnAPc):
    def test_he_is_tried_in_every_way_he_is_put_in_and_goes_last(self):
        did = []
        old = self.at.program / "brain" / "app" / "of_an_old_version.py"

        def step(name):
            def done(*_):
                did.append(name + " over an old one" * old.exists())
                old.unlink(missing_ok=True)
            return done
        with contextlib.ExitStack() as patched:
            for name in ("install", "needs_no_visual_c", "carries_his_voices_visual_c", "reads_only_his_own_settings", "start", "update", "uninstall",
                         "clear"):
                patched.enter_context(patch.object(trying, name, step(name)))
            patched.enter_context(patch.object(trying.pack, "preflight"))
            old.parent.mkdir(parents=True)
            self.at.settings.parent.mkdir()
            trying.try_it(pathlib.Path("installer.exe"), self.built, self.at)
        self.assertEqual(did, ["install", "needs_no_visual_c", "carries_his_voices_visual_c", "reads_only_his_own_settings", "start",
                               "install over an old one", "start", "update over an old one", "uninstall", "clear"])


class TestUpgradingFromTheVersionPeopleHave(OnAPc):
    """With the table his own code makes as he starts, and no other: what is
    marked in it is what he has."""
    def setUp(self):
        super().setUp()
        self.did, self.runs, self.now = [], None, "0.12.0"
        self.home = self.at.kept / "brain"
        self.at.settings.parent.mkdir(parents=True)
        self.goes_wrong = lambda: None
        for patcher in (patch.object(trying.subprocess, "run", self.command), patch.object(trying, "start", self.desk),
                        patch.object(trying, "is_up", self.desk), patch.object(trying.time, "sleep"),
                        patch.object(trying.ctypes, "windll", unittest.mock.MagicMock(), create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def command(self, command, **_):
        """The installers, and the uninstaller where it lies or as it is run
        from Installed apps."""
        if isinstance(command, list) and command[0] == "tasklist":
            stdout = "Un.exe" if self.did[-1] == "goes" else ""
            self.did[-1:] = ["gone"]
            return subprocess.CompletedProcess(command, 0, stdout=stdout)
        uninstaller = str(self.at.program / "uninstall.exe")
        if uninstaller in str(command[0] if isinstance(command, list) else command):
            in_place = isinstance(command, str)
            if in_place:
                self.assertEqual(command, f'"{uninstaller}" /S _?={self.at.program}')
            self.did.append("taken out by its own" if in_place else "goes")
            shutil.rmtree(self.at.program)
            for shortcut in self.at.shortcuts:
                shortcut.unlink()
            return subprocess.CompletedProcess(command, 0)
        self.runs = "0.11.0" if "published.exe" in command else self.now
        self.did.append(f"{self.runs} {command.split('" ')[1].split(' /D')[0]}")
        return self.installed()

    def desk(self, *_):
        """The desk and its brain, as far as they touch what is kept."""
        import scheduler
        marker, database = self.home / "version.txt", self.home / "fritz.db"
        was = marker.read_text() if marker.exists() else self.runs
        if was != self.runs:
            self.write(self.home / "backups" / "x")
            for end in ("db", "db-wal"):
                if (kept := self.home / f"fritz.{end}").exists():
                    shutil.copy(kept, self.home / "backups" / f"fritz-{was}.{end}")
        self.write(marker, self.runs)
        self.write(self.at.settings / "logs" / "fritz.log", "his brain state=Running")
        with patch.object(scheduler, "SCHEDULE_DB", str(database)):
            scheduler.ScheduleManager(None)
        # He has ended by the time his files are deleted.
        gc.collect()
        if self.runs == self.now:
            self.goes_wrong()

    def try_them(self):
        trying.try_upgrades(pathlib.Path("published.exe"), pathlib.Path("new.exe"), self.built, self.at)

    def test_each_way_starts_from_one_lived_in_and_leaves_nothing(self):
        self.try_them()
        self.assertEqual(self.did, ["0.11.0 /S", "0.12.0 /P /UPDATE /R", "gone",
                                    "0.11.0 /S", "taken out by its own", "0.12.0 /S", "gone"])
        self.assertEqual(self.at.lived_in(), [])
        self.assertNotIn("ISN'T TRIED", self.said.getvalue())

    def sql(self, statement, at="fritz.db"):
        with contextlib.closing(sqlite3.connect(self.home / at)) as db, db:
            db.execute(statement)

    def test_what_is_lost_on_the_way_is_noticed(self):
        settings = self.at.settings / "settings.json"
        copy = "backups/fritz-0.11.0.db"
        for lost, how in (("settings have hotkeys", lambda: self.write(settings, json.dumps({**trying.CHOSEN, "hotkeys": {"park": "Ctrl+Alt+H"}}))),
                          ("settings have wallpaper", lambda: self.write(settings, json.dumps({**trying.CHOSEN, "wallpaper": {}}))),
                          ("he keeps", lambda: self.sql("DELETE FROM schedules")),
                          ("he keeps", lambda: self.sql("UPDATE schedules SET prompt = ''")),
                          ("can't be read: no such table", lambda: self.sql("DROP TABLE schedules")),
                          ("without a whole copy", lambda: (self.home / copy).unlink()),
                          ("without a whole copy", lambda: self.sql("DELETE FROM schedules", copy))):
            self.goes_wrong = how
            with self.subTest(lost=lost), self.assertRaisesRegex(trying.Failed, lost):
                self.try_them()
            for folder in self.at.lived_in():
                shutil.rmtree(folder)
            self.did.clear()

    def test_the_same_version_over_itself_says_what_that_leaves_out(self):
        """Built by hand between two versions, he has the number of the last."""
        self.now = "0.11.0"
        self.try_them()
        self.assertIn("copies his database first ISN'T TRIED", self.said.getvalue())

    def test_an_installer_or_uninstaller_that_fails_is_the_published_ones(self):
        with patch.object(trying.subprocess, "run", return_value=subprocess.CompletedProcess([], 2)):
            with self.assertRaisesRegex(trying.Failed, "published installer failed"):
                trying.live_in(pathlib.Path("published.exe"), self.at)
            with self.assertRaisesRegex(trying.Failed, "uninstaller failed"):
                trying.replace(pathlib.Path("new.exe"), self.built, self.at)
        self.installed()
        with patch.object(trying.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(trying.Failed, "left him there"):
                trying.replace(pathlib.Path("new.exe"), self.built, self.at)

    def test_the_reminder_has_a_table_by_the_time_he_answers_the_desk(self):
        """The first try on GitHub marked a table that only older code made,
        and this file's made with it. A start makes no other than this one,
        before the panel is up, which is what the desk connects to."""
        start = (REPO / "main_local.py").read_text(encoding="utf-8")
        self.assertLess(start.index("schedules = ScheduleManager(None)"), start.index("admin_panel.start_admin_panel("))
        self.home.mkdir(parents=True)
        self.installed()
        with patch.object(trying, "start"), self.assertRaisesRegex(trying.Failed, "takes no reminder.*no such table: schedules"):
            trying.live_in(pathlib.Path("published.exe"), self.at)

    def test_none_of_what_was_chosen_is_what_he_has_anyway(self):
        """Or it would be there though it was lost."""
        settings = (REPO / "desktop/src-tauri/src/settings.rs").read_text(encoding="utf-8")
        self.assertIn('park: "Ctrl+Alt+H".to_owned()', settings)
        self.assertIn("Self { on: true, scene: SCENES[0].to_owned(), offer: false }", settings)
        self.assertEqual(trying.CHOSEN, {"brain": {"hosted": True}, "hotkeys": {"park": "Ctrl+Alt+J"}, "wallpaper": {"on": False}})


class TestItKeepsOffAPcHeLivesOn(OnAPc):
    def run_main(self, argv=None):
        with (patch.object(trying.sys, "platform", "win32"), patch.dict(trying.os.environ, self.env),
              patch.object(trying, "try_upgrades") as self.upgraded, patch.object(trying, "try_it") as tried):
            try:
                return trying.main(argv or ["installer.exe", "pack"]), tried
            except SystemExit as e:
                return e.code, tried

    def test_anything_of_his_stops_it_before_it_starts(self):
        for his in ("program", "settings", "kept"):
            with self.subTest(his=his):
                folder = getattr(self.at, his)
                folder.mkdir(parents=True)
                said, tried = self.run_main()
                self.assertIn("has lived on this PC", said)
                tried.assert_not_called()
                said, _ = self.run_main(["installer.exe", "pack", "published.exe"])
                self.assertIn("has lived on this PC", said)
                self.upgraded.assert_not_called()
                folder.rmdir()

    def test_a_pc_without_him_is_tried(self):
        said, tried = self.run_main()
        self.assertEqual(said, 0)
        tried.assert_called_once()
        self.upgraded.assert_not_called()

    def test_given_the_one_people_have_it_tries_the_upgrades_alone(self):
        said, tried = self.run_main(["installer.exe", "pack", "published.exe"])
        self.assertEqual(said, 0)
        tried.assert_not_called()
        self.upgraded.assert_called_once()
        self.assertEqual([p.name for p in self.upgraded.call_args.args[:3]], ["published.exe", "installer.exe", "pack"])
        # An empty name is a workflow that found none, not a try of nothing.
        for argv in (["installer.exe"], ["installer.exe", "pack", ""], ["a", "b", "c", "d"]):
            with self.subTest(argv=argv):
                said, _ = self.run_main(argv)
                self.assertIn("give the installer", said)

    def test_the_folders_are_the_ones_the_installer_and_he_use(self):
        self.assertEqual(self.at.program, self.tmp / "Local" / "Mister Fritz")
        self.assertEqual(self.at.settings, self.tmp / "Roaming" / "com.divora.fritz")
        self.assertEqual(self.at.kept, self.tmp / "Local" / "com.divora.fritz")


class TestWhatItWouldNotice(OnAPc):
    def install(self):
        with patch.object(trying.subprocess, "run", self.installed):
            trying.install(pathlib.Path("installer.exe"), self.built, self.at)

    def test_one_that_is_whole_passes(self):
        self.install()
        self.assertIn("installed in", self.said.getvalue())

    def test_a_file_missing_changed_or_left_from_before_fails_it(self):
        python = pathlib.Path("brain", "python", "python.exe")
        for wrong, do in (("python.exe", lambda: (self.at.program / python).unlink()),
                          ("python.exe", lambda: self.write(self.at.program / python, "cut sh")),
                          ("old.py", lambda: self.write(self.at.program / "brain" / "app" / "old.py"))):
            real = self.installed

            def then(*a, **k):
                done = real()
                do()
                return done
            with self.subTest(wrong=wrong), patch.object(trying.subprocess, "run", then):
                with self.assertRaisesRegex(trying.Failed, f"isn't the one that was built.*{wrong}"):
                    trying.install(pathlib.Path("installer.exe"), self.built, self.at)
            (self.at.program / "brain" / "app" / "old.py").unlink(missing_ok=True)

    def test_so_does_anything_else_in_his_folder_or_a_failed_install(self):
        self.write(self.at.program / "left-over.dll")
        with self.assertRaisesRegex(trying.Failed, "left-over.dll"):
            self.install()
        with patch.object(trying.subprocess, "run", return_value=subprocess.CompletedProcess([], 2)):
            with self.assertRaisesRegex(trying.Failed, "status 2"):
                trying.install(pathlib.Path("installer.exe"), self.built, self.at)

    def test_and_one_without_its_shortcuts(self):
        for missing in self.at.shortcuts:
            def then(*_, missing=missing, **__):
                done = self.installed()
                missing.unlink()
                return done
            with self.subTest(missing=missing.parent.name), patch.object(trying.subprocess, "run", then):
                with self.assertRaisesRegex(trying.Failed, "no shortcut"):
                    trying.install(pathlib.Path("installer.exe"), self.built, self.at)

    def test_visual_cs_files_are_asked_after(self):
        with patch.object(trying.pack, "imports", return_value={"kernel32.dll", "user32.dll"}):
            trying.needs_no_visual_c(self.at)
        with patch.object(trying.pack, "imports", return_value={"kernel32.dll", "vcruntime140.dll"}):
            with self.assertRaisesRegex(trying.Failed, "vcruntime140.dll"):
                trying.needs_no_visual_c(self.at)

    def test_his_voices_share_of_visual_c_is_beside_his_python(self):
        python = self.at.program / "brain" / "python"
        python.mkdir(parents=True, exist_ok=True)
        for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"):
            (python / name).touch()
        with self.assertRaisesRegex(trying.Failed, r"no \['vcruntime140_1\.dll'\]"):
            trying.carries_his_voices_visual_c(self.at)
        (python / "vcruntime140_1.dll").touch()
        trying.carries_his_voices_visual_c(self.at)

    def test_somebody_elses_settings_are_laid_in_his_way_and_taken_up_again(self):
        self.installed()
        seen = []

        def starts(status, said):
            def run(*_, **kwargs):
                self.assertEqual(kwargs["env"]["FRITZ_HOME"], str(kwargs["cwd"]))
                self.assertNotIn("DISCORD_BOT_TOKEN", kwargs["env"])
                seen.append({f.parent for f in self.tmp.rglob(".env")})
                return subprocess.CompletedProcess([], status, stdout=said, stderr="")
            return patch.object(trying.subprocess, "run", run)

        everywhere = {self.at.program / "brain", self.at.program, self.at.local, self.at.person}
        refuses = "Missing required configuration: DISCORD_BOT_TOKEN"
        for n, (status, said, fine) in enumerate(((1, refuses, True), (0, "preflight passed", False), (1, "a fault", False),
                                                  (0, refuses + ", it said once", False))):
            where = self.tmp / f"t{n}"
            where.mkdir()
            with self.subTest(said=said), starts(status, said), patch.dict(trying.os.environ, {"SystemRoot": "C:"}):
                if fine:
                    trying.reads_only_his_own_settings(self.at, where)
                else:
                    with self.assertRaises(trying.Failed):
                        trying.reads_only_his_own_settings(self.at, where)
        self.assertEqual(seen, [everywhere] * 4)
        self.assertEqual(list(self.tmp.rglob(".env")), [])

    def test_he_is_up_once_his_brain_has_answered_the_desk(self):
        """In the words the desk logs it in (brain_host.rs, init)."""
        log = self.at.settings / "logs" / "fritz.log"
        self.write(log, "his brain state=Running, of the run before")

        def desk(*_, **__):
            self.assertFalse(log.exists(), "the log of the run before would do for this one")
            self.write(log, "INFO fritz_desktop_lib::brain_host: his brain state=Running\n")
        with patch.object(trying.subprocess, "Popen", desk):
            trying.start(self.at)
        rust = (REPO / "desktop/src-tauri/src/brain_host.rs").read_text(encoding="utf-8")
        self.assertIn('None => tracing::info!(state = ?s.state, "his brain"),', rust)
        for said in (None, "his brain state=Starting"):
            with (patch.object(trying.subprocess, "Popen", lambda *_, said=said, **__: said and self.write(log, said)),
                  patch.object(trying.time, "monotonic", side_effect=range(0, 9000, 200)), patch.object(trying.time, "sleep", lambda _: None),
                  self.assertRaisesRegex(trying.Failed, "his brain answers the desk")):
                trying.start(self.at)

    def updated(self, *, shell, comes_back=True):
        """He updates himself while he runs, his log still open."""
        log = self.at.settings / "logs" / "fritz.log"
        self.installed()
        self.write(log, "his brain state=Running, of the one that goes")
        commands, started = [], []

        def run(command, **_):
            commands.append(command)
            self.assertFalse(log.exists(), "the log of the one that goes would do for the one that comes")
            if comes_back and shell:
                self.write(log, "his brain state=Running")
            return self.installed()

        def desk(*_, **__):
            started.append(True)
            self.write(log, "his brain state=Running")
        window = unittest.mock.Mock()
        window.user32.GetShellWindow.return_value = shell
        with (patch.object(trying.subprocess, "run", run), patch.object(trying.subprocess, "Popen", desk),
              patch.object(trying.ctypes, "windll", window, create=True), patch.object(trying.time, "sleep", lambda _: None),
              patch.object(trying.time, "monotonic", side_effect=range(0, 9000, 100))):
            trying.update(pathlib.Path("out/installer.exe"), self.built, self.at)
        self.assertEqual([f.name for f in log.parent.iterdir()], ["fritz.log"])
        return commands, started

    def test_he_updates_himself_where_he_is_and_comes_back(self):
        """Told as he tells it (updates.rs): where he is last, and bare."""
        commands, started = self.updated(shell=0x10010)
        self.assertEqual(commands, [f'"{pathlib.Path("out/installer.exe")}" /P /UPDATE /R /D={self.at.program}'])
        self.assertEqual(started, [], "nobody else started him")
        self.assertNotIn("ISN'T TRIED", self.said.getvalue())
        with self.assertRaisesRegex(trying.Failed, "his brain answers the desk"):
            self.updated(shell=0x10010, comes_back=False)

    def test_where_no_shell_could_start_him_it_says_that_wasnt_tried(self):
        _, started = self.updated(shell=0)
        self.assertEqual(started, [True])
        self.assertIn("ISN'T TRIED", self.said.getvalue())

    def uninstalled(self, *leaves, takes=None):
        """An uninstaller as NSIS's is: gone as its copy begins, which does
        one thing after another, what he keeps the last."""
        self.installed()
        self.write(self.at.kept / "brain" / "fritz.db")
        steps = [p for p in (self.at.program, *self.at.shortcuts, takes) if p and p not in leaves]

        def run(command, **_):
            if command[0] != "tasklist":
                self.assertEqual(command, [self.at.program / "uninstall.exe", "/S"])
                return subprocess.CompletedProcess(command, 0)
            if not steps:
                return subprocess.CompletedProcess(command, 0, stdout="INFO: No tasks are running which match.\n")
            step = steps.pop(0)
            shutil.rmtree(step) if step.is_dir() else step.unlink()
            return subprocess.CompletedProcess(command, 0, stdout='"Un.exe","4711","Console","1","9,100 K"\n')
        with patch.object(trying.subprocess, "run", run), patch.object(trying.time, "sleep", lambda _: None):
            trying.uninstall(self.at)
        self.assertEqual(steps, [])

    def test_uninstalled_all_of_him_goes_and_what_he_keeps_stays(self):
        self.uninstalled()
        for leaves in (self.at.program, *self.at.shortcuts):
            with self.subTest(leaves=leaves.name), self.assertRaisesRegex(trying.Failed, "he left"):
                self.uninstalled(leaves)
        with self.assertRaisesRegex(trying.Failed, "took what he keeps"):
            self.uninstalled(takes=self.at.kept)


if __name__ == "__main__":                    # pragma: no cover
    unittest.main()
