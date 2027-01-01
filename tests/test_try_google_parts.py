"""scripts/try_google_parts.py: Google's parts tried in a brain pack as the
desktop app has them (plan 25, W5). The fetch and the pack's Python are
GitHub's machine's; here, what it unpacks and how it judges what it saw."""
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import try_google_parts as trial  # noqa: E402
import google_docs  # noqa: E402
import google_mcp  # noqa: E402


def _zip(path: Path, entries: dict[str, bytes | None]) -> Path:
    """A wheel of these entries (None: a folder)."""
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            if data is None:
                z.writestr(zipfile.ZipInfo(name), b"")
            else:
                z.writestr(name, data)
    return path


class Placing(unittest.TestCase):
    """As google_parts.rs's place and voice_fetch.rs's parts_of."""

    def test_an_entry_goes_where_its_path_says(self):
        self.assertEqual(trial.place("mcp/client/stdio.py", []), ["mcp", "client", "stdio.py"])
        self.assertEqual(trial.place("./a\\b//c.py", []), ["a", "b", "c.py"])
        self.assertEqual(trial.place("a/", []), ["a"])

    def test_what_is_left_out_stays_out_in_any_case_and_as_windows_names_it(self):
        for name in ("tests/x.py", "Tests/x.py", "tests./x.py", "tests /x.py", "tests"):
            self.assertIsNone(trial.place(name, ["tests"]), name)
        self.assertEqual(trial.place("tests2/x.py", ["tests"]), ["tests2", "x.py"])
        self.assertEqual(trial.place("a/tests/x.py", ["tests"]), ["a", "tests", "x.py"])

    def test_nothing_goes_outside_its_folder(self):
        for name in ("../x", "a/../../x", "a\\..\\x", "/x", "\\x", "C:/x", "c:x", "a/b:stream"):
            with self.assertRaises(trial.Failed, msg=name):
                trial.place(name, [])


class Unpacking(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.lib = self.dir / "lib"

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_it_unpacks_what_isnt_left_out_and_counts_it_as_the_desk_does(self):
        wheel = _zip(self.dir / "a.whl", {"a/": None, "a/__init__.py": b"12345", "a/__pycache__/x.pyc": b"pyc",
                                          "a-1.dist-info/METADATA": b"123", "bin/tool.exe": b"x" * 50})
        trial.unpack(wheel, self.lib, ["bin"])
        self.assertEqual((self.lib / "a" / "__init__.py").read_bytes(), b"12345")
        self.assertFalse((self.lib / "bin").exists())
        # What Python keeps as it runs isn't counted: as voice_fetch.rs's held.
        self.assertEqual(trial.held(self.lib), 8)

    def test_what_the_desk_cant_read_is_refused_before_anything_is_written(self):
        for method in (zipfile.ZIP_LZMA, zipfile.ZIP_BZIP2):
            packed = self.dir / f"packed{method}.whl"
            with zipfile.ZipFile(packed, "w", method) as z:
                z.writestr("a.py", b"x")
            with self.assertRaisesRegex(trial.Failed, f"packed in a way the desk doesn't read \\({method}\\)"):
                trial.unpack(packed, self.lib, [])
            self.assertFalse(self.lib.exists())
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            packed = self.dir / f"fine{method}.whl"
            with zipfile.ZipFile(packed, "w", method) as z:
                z.writestr("a.py", b"x")
            trial.unpack(packed, self.lib, [])

    def test_a_zip64_a_name_not_utf8_or_an_encrypted_entry_is_refused(self):
        def zip_of(*infos, start_dir=0):
            return types.SimpleNamespace(infolist=lambda: list(infos), start_dir=start_dir)

        def entry(name):
            info = zipfile.ZipInfo(name)
            info.header_offset = 0  # as a zip that is read has it
            return info

        fine = entry("a.py")
        trial.desk_reads(zip_of(fine))
        with self.assertRaisesRegex(trial.Failed, "zip64"):
            trial.desk_reads(zip_of(fine, start_dir=0xFFFF_FFFF))
        with self.assertRaisesRegex(trial.Failed, "zip64"):
            trial.desk_reads(zip_of(*[fine] * 0xFFFF))
        for field in ("file_size", "compress_size", "header_offset"):
            big = entry("big.py")
            setattr(big, field, 0xFFFF_FFFF)
            with self.assertRaisesRegex(trial.Failed, "big.py needs a zip64", msg=field):
                trial.desk_reads(zip_of(big))
        locked = entry("locked.py")
        locked.flag_bits |= 1
        with self.assertRaisesRegex(trial.Failed, "locked.py is encrypted"):
            trial.desk_reads(zip_of(locked))
        # A name read as cp437 that isn't UTF-8's bytes; as UTF-8, it is.
        odd = entry("odd.py")
        odd.orig_filename = "caf\u00e9.py"
        with self.assertRaisesRegex(trial.Failed, "name isn't UTF-8"):
            trial.desk_reads(zip_of(odd))
        odd.flag_bits |= 0x800
        trial.desk_reads(zip_of(odd))

    def test_a_wheel_with_an_entry_outside_writes_nothing(self):
        wheel = _zip(self.dir / "bad.whl", {"a/fine.py": b"x", "../outside.py": b"y"})
        with self.assertRaises(trial.Failed):
            trial.unpack(wheel, self.lib, [])
        self.assertFalse(self.lib.exists())
        self.assertFalse((self.dir / "outside.py").exists())

    def test_every_pinned_wheel_is_fetched_by_its_pins_and_comes_to_the_size_pinned(self):
        a = _zip(self.dir / "a-1-py3-none-any.whl", {"a.py": b"aaaa", "tests/t.py": b"left out"})
        b = _zip(self.dir / "b-1-py3-none-any.whl", {"b.py": b"bb"})
        pins = {"unpacked": 6, "packages": [
            {"name": a.name, "url": "https://files.pythonhosted.org/a", "size": 1, "sha256": "a" * 64,
             "leave_out": ["tests"]},
            {"name": b.name, "url": "https://files.pythonhosted.org/b", "size": 2, "sha256": "b" * 64,
             "leave_out": []}]}
        asked = []

        def fetched(part, parts):
            asked.append((part, parts))
            return self.dir / part.name

        with patch.object(trial.pack, "fetch", fetched):
            self.assertEqual(trial.fetch_and_unpack(pins, self.dir / "wheels", self.lib), 6)
            self.assertEqual([p.name for p, _ in asked], [a.name, b.name])
            self.assertEqual(asked[0][0], trial.pack.Part(a.name, 1, "a" * 64, "https://files.pythonhosted.org/a"))
            self.assertEqual({w for _, w in asked}, {self.dir / "wheels"})
            pins["unpacked"] = 7
            with self.assertRaisesRegex(trial.Failed, "came to 6 bytes unpacked, not the 7 pinned"):
                trial.fetch_and_unpack(pins, self.dir / "wheels", self.dir / "again")


class Judging(unittest.TestCase):
    HIS_OWN = (google_mcp.GLANCE_TOOL, google_docs.TOOL)

    def listed(self, names=None, count=None, his_own=HIS_OWN) -> dict:
        names = set(trial.OFFERED if names is None else names)
        return {"names": sorted({*names, *his_own}),
                "count": len(names) if count is None else count, "his_own": list(self.HIS_OWN)}

    def test_the_tools_he_offers_are_fifteen_none_of_them_withheld(self):
        self.assertEqual(len(trial.OFFERED), 15)
        self.assertFalse(trial.OFFERED & set(google_mcp.WITHHELD))
        # Each is of one service, which the owner may not have allowed him.
        of = {name: google_mcp._service(name) for name in trial.OFFERED}
        self.assertEqual(set(of.values()), set(google_mcp.SERVICES), of)
        self.assertEqual({name for name in of if of[name] == "calendar"},
                         {"get_events", "list_calendars", "query_freebusy"})
        self.assertFalse(trial.OFFERED & set(self.HIS_OWN))

    def test_he_loaded_the_tools_he_offers_by_name_with_his_own_two_beside_them(self):
        trial.check_listed(self.listed())
        one = sorted(trial.OFFERED)[0]
        with self.assertRaisesRegex(trial.Failed, f"didn't list {one}"):
            trial.check_listed(self.listed(trial.OFFERED - {one}))
        with self.assertRaisesRegex(trial.Failed, "would offer start_google_auth too"):
            trial.check_listed(self.listed(trial.OFFERED | {"start_google_auth"}))
        with self.assertRaisesRegex(trial.Failed, "loaded 14 of Google's tools"):
            trial.check_listed(self.listed(count=14))
        for lost, kept in (self.HIS_OWN, self.HIS_OWN[::-1]):
            with self.assertRaisesRegex(trial.Failed, f"without {lost}$"):
                trial.check_listed(self.listed(his_own=(kept,)))

    @unittest.skipUnless(sys.platform == "win32", "short names are Windows'")
    def test_a_short_name_for_his_folder_is_his_folder(self):
        """GitHub's machine's TEMP is C:\\Users\\RUNNER~1\\..., a short name."""
        import ctypes

        with tempfile.TemporaryDirectory() as d:
            lib = Path(d).resolve() / "a folder of his own"
            for name in trial.FROM_THE_FOLDER:
                (lib / name).mkdir(parents=True)
                (lib / name / "__init__.py").write_text("", encoding="utf-8")
            buffer = ctypes.create_unicode_buffer(1024)
            if not ctypes.windll.kernel32.GetShortPathNameW(str(lib), buffer, 1024) or buffer.value == str(lib):
                self.skipTest("this drive keeps no short names")
            short = Path(buffer.value)
            trial.check_origins({n: str(short / n / "__init__.py") for n in trial.FROM_THE_FOLDER}, lib)
            trial.check_origins({n: str(lib / n / "__init__.py") for n in trial.FROM_THE_FOLDER}, short)

    def test_each_module_is_his_folders(self):
        with tempfile.TemporaryDirectory() as d:
            lib, near = Path(d) / "lib", Path(d) / "lib2"
            ok = {name: str(lib / name / "__init__.py") for name in trial.FROM_THE_FOLDER}
            trial.check_origins(ok, lib)
            for name in trial.FROM_THE_FOLDER:
                for where in (str(near / name / "__init__.py"), r"C:\pack\python\Lib\site-packages\x.py",
                              r"Z:\elsewhere\x.py", None):
                    with self.assertRaisesRegex(trial.Failed, f"{name} came from"):
                        trial.check_origins({**ok, name: where}, lib)


class TheProbe(unittest.TestCase):
    """The launcher as the brain has it, ending with a look at where its
    sys.path found them. A decoy put first on sys.path stands in for what a
    pack's ._pth puts there, which -I and -S don't take out."""

    def test_it_is_the_brains_launcher_with_the_probe_in_mains_place(self):
        probe = trial.probe_of(google_mcp.LAUNCHER)
        self.assertEqual(probe, google_mcp.LAUNCHER[: -len(trial.LAUNCHED)] + trial.PROBE)
        self.assertNotIn("main()", probe)
        with self.assertRaises(trial.Failed):
            trial.probe_of(google_mcp.LAUNCHER + ";print(1)")

    def test_it_finds_them_in_the_folder_and_nowhere_else(self):
        """The decoy's are never found: without the folder's pydantic, the
        probe fails."""
        with tempfile.TemporaryDirectory() as d:
            lib, decoy = Path(d) / "lib", Path(d) / "decoy"
            for folder in (lib, decoy):
                for module in ("mcp", "pydantic"):
                    (folder / module).mkdir(parents=True)
                    (folder / module / "__init__.py").write_text("", encoding="utf-8")
                (folder / "main.py").write_text("", encoding="utf-8")
            first = f"import sys;sys.path.insert(0,{str(decoy)!r});"
            run = [sys.executable, "-I", "-S", "-c", first + trial.probe_of(google_mcp.LAUNCHER), str(lib)]
            done = subprocess.run(run, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            trial.check_origins(json.loads(done.stdout.splitlines()[-1]), lib)
            shutil.rmtree(lib / "pydantic")
            done = subprocess.run(run, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("No module named 'pydantic'", done.stderr)


class Running(unittest.TestCase):
    def test_a_folder_that_isnt_a_pack_is_said_to_be(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(trial.main([d]), 2)

    def test_what_the_packs_python_printed_last_is_read_and_its_failure_said(self):
        with tempfile.TemporaryDirectory() as d:
            said = trial._run(Path(sys.executable), ["-c", "import sys;print('noise');sys.stderr.write('why');"
                                                     "print('{\"a\": 1}')"], None, Path(d))
            self.assertEqual(said, ({"a": 1}, "why"))
            with self.assertRaisesRegex(trial.Failed, "ended with 3: it broke"):
                trial._run(Path(sys.executable), ["-c", "import sys;print('{}');sys.stderr.write('it broke');sys.exit(3)"],
                           None, Path(d))


if __name__ == "__main__":
    unittest.main()
