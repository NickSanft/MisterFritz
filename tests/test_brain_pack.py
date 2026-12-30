"""The brain pack: its lock, and scripts/build_brain_pack.py (plan 19, I2).

Building a pack for real fetches about 150 MB and runs only on Windows, so it
isn't done here: the script ends every build by running the pack it made. What
is here is what a build can't notice, or would notice too late.
"""
import ast
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
import zipfile
from unittest.mock import DEFAULT, patch

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import conftest

REPO = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_brain_pack", REPO / "scripts" / "build_brain_pack.py")
pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pack)

LOCK = pack.LOCK.read_text(encoding="utf-8")
LOCKED = dict(re.findall(r"^([a-z0-9-]+)==(\S+) \\\n    --hash=sha256:[0-9a-f]{64}$", LOCK, re.M))
PINS = {canonicalize_name(name): version for name, version in re.findall(
    r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;]+)", (REPO / "requirements.txt").read_text(encoding="utf-8"), re.M)}
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
AGAIN = "run `python scripts/build_brain_pack.py --lock` on Windows"


class InAFolder(unittest.TestCase):
    def setUp(self):
        # Its paths come close to Windows' 259 characters, so it is in %TEMP%
        # itself, not in the run's sandbox (conftest.py), 21 longer; it
        # takes itself away.
        folder = tempfile.TemporaryDirectory(dir=os.path.dirname(conftest._SANDBOX))
        self.addCleanup(folder.cleanup)
        self.tmp = pathlib.Path(folder.name)

    def write(self, name, content=""):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return path


class TestTheLock(unittest.TestCase):
    def test_every_line_is_a_package_and_its_hash(self):
        """So nothing is in it that the checks below don't see."""
        lines = [line for line in LOCK.splitlines() if line and not line.startswith("#")]
        self.assertEqual(len(lines), 2 * len(LOCKED))
        self.assertGreater(len(LOCKED), 150)

    def test_the_versions_are_the_ones_the_image_ships(self):
        self.assertEqual({n: v for n, v in LOCKED.items() if PINS.get(n, v) != v}, {}, AGAIN)

    def test_everything_core_is_in_it(self):
        for said in PROJECT["project"]["dependencies"]:
            asked = Requirement(said)
            with self.subTest(asked.name):
                locked = LOCKED.get(canonicalize_name(asked.name))
                self.assertIsNotNone(locked, AGAIN)
                self.assertIn(locked, asked.specifier, AGAIN)

    def test_nothing_of_the_extras_is(self):
        """torch is several GB, and av, which hearing needs, carries GPL code."""
        for name in ("torch", "coqui-tts", "faster-whisper", "ctranslate2", "av", "easyocr", "pymupdf",
                     "diffusers", "python-telegram-bot", "pytest", "pip", "setuptools"):
            self.assertNotIn(name, LOCKED)

    def test_what_builds_the_two_without_a_wheel_is_the_pinned_one(self):
        said = re.fullmatch(r"setuptools==(\S+) --hash=sha256:[0-9a-f]{64}", pack.SETUPTOOLS)
        self.assertEqual(said[1], PINS["setuptools"])

    def test_it_is_written_from_pips_report(self):
        def item(name, sha256):
            return {"metadata": {"name": name, "version": "1.2"},
                    "download_info": {"archive_info": {"hashes": {"sha256": sha256}}}}
        self.assertEqual(
            pack.lock_text({"install": [item("Zed_x.y", "b" * 64), item("abc", "a" * 64)]}),
            pack.LOCK_SAYS + f"abc==1.2 \\\n    --hash=sha256:{'a' * 64}\n"
                             f"zed-x-y==1.2 \\\n    --hash=sha256:{'b' * 64}\n")

    def test_only_what_the_lock_names_is_installed(self):
        runs = []
        with tempfile.TemporaryDirectory() as t:
            tmp = pathlib.Path(t)
            built, fetched = tmp / "parts/pip/wheels/a.whl", tmp / "parts/pip/http-v2/b"
            for file in (built, fetched):
                file.parent.mkdir(parents=True)
                file.write_text("kept")

            def pip(*a, **more):
                # pip checks what it fetched before, and not what it built.
                self.assertEqual((built.exists(), fetched.exists()), (False, True))
                runs.append((a[3:], more))
            with patch.object(pack, "pip", pip):
                pack.install(pathlib.Path("python.exe"), tmp, tmp / "parts")
            tools, packages, check = runs
            self.assertEqual((tmp / "tools.txt").read_text(), pack.SETUPTOOLS)
        for args, _ in (tools, packages):
            self.assertIn("--require-hashes", args)
            self.assertIn("--no-deps", args)
        self.assertEqual(packages[0][-2:], ("-r", pack.LOCK))
        self.assertIn("--no-build-isolation", packages[0])
        self.assertEqual(check[0], ("check",))


class TestFetching(InAFolder):
    def part(self, content=b"a wheel", **changed):
        url = self.write("elsewhere/part.bin", content).as_uri()
        return pack.Part("part.bin", len(content), hashlib.sha256(content).hexdigest(), url)._replace(**changed)

    def fetch(self, part):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            return pack.fetch(part, self.tmp / "parts"), said.getvalue()

    def test_a_part_is_fetched_once(self):
        kept, said = self.fetch(self.part())
        self.assertEqual(kept.read_bytes(), b"a wheel")
        self.assertIn("fetching", said)
        self.assertEqual(self.fetch(self.part(url="file:///nowhere")), (kept, ""))

    def test_one_that_isnt_what_was_pinned_is_refused_and_not_kept(self):
        for wrong in ({"sha256": "0" * 64}, {"size": 3}):
            with self.subTest(wrong), self.assertRaisesRegex(pack.PackError, "isn't the file that was pinned"):
                self.fetch(self.part(**wrong))
            self.assertEqual(list((self.tmp / "parts").iterdir()), [])

    def test_one_damaged_since_is_fetched_again(self):
        self.write("parts/part.bin", b"a whee")
        self.assertEqual(self.fetch(self.part())[0].read_bytes(), b"a wheel")

    def test_no_answer_is_the_builds_failure_and_not_a_fault(self):
        with self.assertRaisesRegex(pack.PackError, "part.bin couldn't be fetched"):
            self.fetch(self.part(url=(self.tmp / "nowhere").as_uri()))

    def test_every_part_is_pinned_to_one_file(self):
        for part in (pack.PYTHON, pack.PYTHON_LICENCES, pack.TAGGER):
            with self.subTest(part.name):
                self.assertRegex(part.sha256, r"^[0-9a-f]{64}$")
                self.assertRegex(part.url, r"^https://.*(/v?\d+\.\d+\.\d+/|/[0-9a-f]{40}/|/\d{8}/)")


class TestWhatIsInIt(InAFolder):
    def repo(self):
        """A repository he is run from: what is committed, and what isn't."""
        self.write("pyproject.toml", '[tool.setuptools]\npy-modules = ["mister_fritz", "cards"]\n')
        for folder in pack.FOLDERS:
            self.write(f"{folder}/kept.txt", folder)
        self.write("skills/deeper/more.py", "more")
        for module in ("mister_fritz", "cards", "conftest"):
            self.write(f"{module}.py", module)
        for command in (["init", "-q"], ["add", "."],
                        ["-c", "user.name=a", "-c", "user.email=a@example.com", "commit", "-q", "-m", "a"]):
            subprocess.run(["git", *command], cwd=self.tmp, check=True, capture_output=True)
        for own in (".env", "fritz.db", "audit.log", "skills/.env", "skills/mine.py", "gw2_data/key.txt"):
            self.write(own, "private")
        subprocess.run(["git", "add", "skills/mine.py"], cwd=self.tmp, check=True, capture_output=True)
        self.write("cards.py", "cards, and a token pasted in to try something")
        return self.tmp

    def test_only_the_named_modules_and_the_folders_as_committed(self):
        app = self.repo() / "out"
        pack.copy_app(self.tmp, app)
        self.assertEqual({p.relative_to(app).as_posix() for p in app.rglob("*") if p.is_file()},
                         {"mister_fritz.py", "cards.py", "skills/deeper/more.py",
                          *(f"{folder}/kept.txt" for folder in pack.FOLDERS)})
        self.assertEqual((app / "cards.py").read_text(), "cards")

    def test_the_films_page_is_as_it_was_built(self):
        app = self.repo() / "out"
        pack.copy_app(self.tmp, app)
        for name in ("watch.js", "look.css"):
            self.write(f"cinema/site/{name}", name)
        with self.assertRaisesRegex(pack.PackError, r"licences\.txt.*pnpm build:cinema"):
            pack.copy_page(self.tmp, app)
        for name in ("licences.txt", "letters.woff2", "mark.svg", "watch.js.map", ".env"):
            self.write(f"cinema/site/{name}", name)
        pack.copy_page(self.tmp, app)
        self.assertEqual({p.name for p in (app / "cinema/site").iterdir()}, {"watch.js", "look.css", "licences.txt", "letters.woff2", "mark.svg"})
        self.write("desktop/src/cinema/Page.tsx", "built from")
        os.utime(self.tmp / "desktop/src/cinema/Page.tsx", (time.time() + 60,) * 2)
        with self.assertRaisesRegex(pack.PackError, r"older.*Page\.tsx.*pnpm build:cinema"):
            pack.copy_page(self.tmp, self.tmp / "other")

    def test_it_carries_what_the_cinema_serves(self):
        from cinema import page
        self.assertEqual(set(pack.PAGE_KINDS), set(page._KINDS))
        self.assertEqual(REPO / pack.PAGE, page.SITE)
        self.assertIn(page._THE_PAGE, pack.PAGE_NEEDS)

    def test_the_cinema_alone_is_as_committed_too(self):
        app = self.repo() / "out"
        self.write("cinema/kept.txt", "changed since")
        self.write("cinema/mine.py", "mine")
        pack.copy_cinema(self.tmp, app)
        self.assertEqual({p.relative_to(app).as_posix(): p.read_text() for p in app.rglob("*") if p.is_file()}, {"cinema/kept.txt": "cinema"})

    def test_the_cinema_has_of_the_lock_what_its_web_server_asks_for(self):
        only = pack.locked(LOCK, pack.CINEMA_PACKAGES)
        self.assertEqual(re.findall(r"^([a-z0-9-]+)==", only, re.M), list(pack.CINEMA_PACKAGES))
        self.assertEqual((only.count("--hash=sha256:"), only.count("\n")), (5, 10))
        with self.assertRaisesRegex(pack.PackError, "no nonesuch"):
            pack.locked(LOCK, ("h11", "nonesuch"))
        asked = [Requirement(one) for one in importlib.metadata.requires("uvicorn")]
        here = {"platform_system": "Windows", "python_version": "3.12", "extra": ""}
        self.assertLessEqual({canonicalize_name(one.name) for one in asked if not one.marker or one.marker.evaluate(here)}, set(pack.CINEMA_PACKAGES))
        # And nothing beyond them and Python's own is asked for by its code.
        asks = set()
        for file in (REPO / "cinema").glob("*.py"):
            for line in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(line, ast.Import):
                    asks |= {one.name.split(".")[0] for one in line.names}
                elif isinstance(line, ast.ImportFrom) and not line.level:
                    asks.add(line.module.split(".")[0])
        asks -= set(sys.stdlib_module_names)
        self.assertIn("uvicorn", asks)
        self.assertLessEqual(asks, set(pack.CINEMA_PACKAGES))

    def test_a_module_that_isnt_committed_stops_it(self):
        self.repo()
        self.write("pyproject.toml", '[tool.setuptools]\npy-modules = ["cards", "conftest", "newer"]\n')
        for command in (["add", "pyproject.toml"],
                        ["-c", "user.name=a", "-c", "user.email=a@example.com", "commit", "-q", "-m", "b"]):
            subprocess.run(["git", *command], cwd=self.tmp, check=True, capture_output=True)
        self.write("newer.py", "newer")
        with self.assertRaisesRegex(pack.PackError, r"newer\.py"):
            pack.copy_app(self.tmp, self.tmp / "out")

    def test_every_folder_his_code_reads_beside_itself_is_one_of_them(self):
        read = set()
        for module in PROJECT["tool"]["setuptools"]["py-modules"]:
            source = (REPO / f"{module}.py").read_text(encoding="utf-8")
            read.update(re.findall(r'__file__[()."\w\s]*[,/]\s*"(\w+)"', source))
        # The cinema is run by the desktop app, and he has nothing of it.
        self.assertEqual(read | set(PROJECT["tool"]["setuptools"]["packages"]), set(pack.FOLDERS))
        self.assertNotIn("cinema", read)

    def test_the_corpora_are_the_ones_unstructured_wants(self):
        import unstructured.nlp.tokenize as tokenize
        source = pathlib.Path(tokenize.__file__).read_text(encoding="utf-8")
        wanted = set(re.findall(r'nltk\.download\(\s*"([^"]+)"', source))
        self.assertEqual(wanted, {pathlib.Path(pack.TAGGER.name).stem, "punkt_tab"})

    def test_sentences_are_split_with_the_packs_own_list(self):
        """As NLTK reads it. Its own isn't in the pack, nobody being sure that
        it may be."""
        from nltk.data import find
        from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
        with zipfile.ZipFile(self.write("parts/tagger.zip", b""), "w") as z:
            z.writestr("averaged_perceptron_tagger_eng/a.json", "{}")
        with patch.object(pack, "fetch", lambda part, parts: parts / "tagger.zip"):
            pack.add_corpora(self.tmp / "parts", self.tmp / "nltk_data")
        self.assertTrue((self.tmp / "nltk_data/taggers/averaged_perceptron_tagger_eng/a.json").exists())
        splitter = PunktSentenceTokenizer()
        # Named as the pack names it: NLTK opens nothing outside the folders
        # it was told of.
        with patch.dict(os.environ, {"NLTK_DATA": str(self.tmp / "nltk_data")}):
            splitter._params = load_punkt_params(find("tokenizers/punkt_tab/english/", [str(self.tmp / "nltk_data")]))
        self.assertEqual(splitter.tokenize("Mr. Fritz answered at 9 a.m. sharp. Did he? No. He did not elaborate."),
                         ["Mr. Fritz answered at 9 a.m. sharp.", "Did he?", "No.", "He did not elaborate."])

    def test_python_looks_for_code_in_the_pack_alone(self):
        """`import site` would add the folder of packages the person has for a
        Python of their own, and before the pack's."""
        lines = pack.PTH.splitlines()
        self.assertNotIn("import site", lines)
        self.assertEqual(lines[:3], ["Lib", "DLLs", r"Lib\site-packages"])
        self.assertIn(r"..\app", lines)

    def test_what_is_no_use_to_him_goes_and_the_rest_stays(self):
        stays = ("python/python.exe", "python/Lib/os.py", "python/DLLs/_ssl.pyd",
                 "python/Lib/site-packages/pipeline/a.py", "python/Lib/site-packages/win32/win32api.pyd")
        goes = ("python/Scripts/uvicorn.exe", "python/Lib/site-packages/pip/a.py",
                "python/Lib/site-packages/pip-26.3.1.dist-info/METADATA", "python/DLLs/_testcapi.pyd",
                "python/Lib/site-packages/adodbapi/a.py", "python/Lib/json/__pycache__/a.pyc", "python/tcl/a.tcl")
        for name in stays + goes:
            self.write(name)
        pack.trim(self.tmp / "python" / "python.exe")
        self.assertEqual({p.relative_to(self.tmp).as_posix() for p in self.tmp.rglob("*") if p.is_file()}, set(stays))

    def test_a_folder_with_something_in_it_is_refused(self):
        self.write("out/mine.txt", "mine")
        with self.assertRaisesRegex(pack.PackError, "has something in it"):
            pack.build(self.tmp / "out", self.tmp / "parts")
        self.assertEqual([p.name for p in (self.tmp / "out").iterdir()], ["mine.txt"])

    def test_half_a_pack_is_taken_away(self):
        """Stopped by hand or by a failure, it looks like a whole one."""
        for stop in (pack.PackError("no"), KeyboardInterrupt()):
            def python(parts, out, stop=stop):
                (out / "python").mkdir()
                raise stop
            with self.subTest(stop), patch.multiple(pack, unpack_python=python, copy_app=DEFAULT, copy_page=DEFAULT), \
                 contextlib.redirect_stdout(io.StringIO()), self.assertRaises(type(stop)):
                pack.build(self.tmp / "out", self.tmp / "parts")
            self.assertFalse((self.tmp / "out").exists())

    def test_the_installer_takes_out_what_the_pack_is_made_of_and_no_more(self):
        """windows/hooks.nsh, at an upgrade: what it missed would stay beside
        the new one's, and the folder may be one the person chose."""
        hooks = (REPO / "desktop/src-tauri/windows/hooks.nsh").read_text(encoding="ascii")
        self.assertEqual(re.findall(r'^ *((?:RMDir|Delete).*)$', hooks.split("!macro FRITZ_DELETE_PARTS AT\n")[1].split("!macroend")[0], re.M), [
            r'RMDir /r "${AT}\python"', r'RMDir /r "${AT}\app"', r'RMDir /r "${AT}\nltk_data"',
            r'Delete "${AT}\LICENSES.txt"', 'RMDir "${AT}"'])
        made = re.findall(r'\bout / "([^"]+)"', inspect.getsource(pack._build))
        self.assertEqual(made, ["app", "app", "app", "nltk_data", "LICENSES.txt"], "and python, which unpack_python makes")

    def test_the_installer_deletes_none_of_an_old_one_before_it_can_have_all(self):
        """Half a brain starts nothing, and the installer says that nothing
        has been changed. Windows was asked what it refuses, by hand."""
        hooks = (REPO / "desktop/src-tauri/windows/hooks.nsh").read_text(encoding="ascii")
        takes = hooks.split("!macro FRITZ_TAKE_BRAIN_OUT\n")[1].split("!macroend")[0]
        self.assertEqual(re.findall(r"^ *((?:FileOpen|Rename|RMDir|Delete|!insertmacro FRITZ|Abort) ?.*)$", takes, re.M), [
            r'!insertmacro FRITZ_DELETE_PARTS "$INSTDIR\brain-old"', r'FileOpen $R8 "$INSTDIR\brain\python\python.exe" a',
            r'Rename "$INSTDIR\brain" "$INSTDIR\brain-old"', 'Abort "His brain\'s files are in use."',
            r'!insertmacro FRITZ_DELETE_PARTS "$INSTDIR\brain-old"', r'Rename "$INSTDIR\brain-old" "$INSTDIR\brain"'])

    def test_a_path_too_long_to_install_stops_it(self):
        """The installer is built in a short folder, and would go in without a
        word there: it is at somebody else's that Windows would refuse."""
        self.write("out/app/a.py", "12345")
        self.write("out/python/" + "/".join(["d" * 50] * 3) + "/" + "f" * (pack.LONGEST - 160), "123")
        self.assertEqual(pack.measure(self.tmp / "out"), (2, 8))
        self.write("out/python/" + "/".join(["d" * 50] * 3) + "/" + "g" * (pack.LONGEST - 159), "1")
        with self.assertRaisesRegex(pack.PackError, "too long a path .*python.*ggg"):
            pack.measure(self.tmp / "out")
        # The longest account name, and Windows' 259 characters.
        self.assertLess(len(r"C:\Users\\AppData\Local\Mister Fritz\brain\\") + 20 + pack.LONGEST, 260)

    def test_nothing_of_this_pc_is_in_the_environment_it_is_tried_in(self):
        mine = {"SystemRoot": r"C:\Windows", "PATH": r"C:\Mine", "PYTHONPATH": r"C:\Mine", "APPDATA": r"C:\Mine",
                "DISCORD_BOT_TOKEN": "mine"}
        with patch.dict(os.environ, mine, clear=True):
            env = pack._environment(self.tmp, FRITZ_HOME="there")
        self.assertEqual(env, {"SystemRoot": r"C:\Windows", "PATH": r"C:\Windows\System32", "TEMP": str(self.tmp),
                               "TMP": str(self.tmp), "USERPROFILE": str(self.tmp), "FRITZ_HOME": "there"})


def native(*needs, later=(), wide=True):
    """A Windows program with nothing in it but the DLLs it asks for: `later`
    are the ones it loads only once they are needed."""
    start, raw = 0x1000, 0x400
    tables = 20 * (len(needs) + 1) + 32 * (len(later) + 1)
    names, at = b"", []
    for name in (*needs, *later):
        at.append(start + tables + len(names))
        names += name.encode("ascii") + b"\0"
    first = b"".join(struct.pack("<5I", 1, 0, 0, a, 1) for a in at[:len(needs)]) + bytes(20)
    second = b"".join(struct.pack("<8I", 1, a, 1, 1, 1, 1, 1, 1) for a in at[len(needs):]) + bytes(32)
    body = first + second + names
    directories = [(0, 0)] * 16
    if needs:
        directories[1] = (start, len(first))
    if later:
        directories[13] = (start + len(first), len(second))
    optional = struct.pack("<H", 0x20B if wide else 0x10B).ljust(112 if wide else 96, b"\0")
    optional += b"".join(struct.pack("<2I", *d) for d in directories)
    header = b"MZ".ljust(0x3C, b"\0") + struct.pack("<I", 0x80)
    header = header.ljust(0x80, b"\0") + b"PE\0\0" + struct.pack("<2H3I2H", 0x8664, 1, 0, 0, 0, len(optional), 0)
    section = b".rdata\0\0" + struct.pack("<4I", len(body), start, len(body), raw) + bytes(16)
    return (header + optional + section).ljust(raw, b"\0") + body


class TestTheNativeFiles(InAFolder):
    """A pack that leans on a DLL this PC happens to have runs here, and on the
    machine that builds the installer, and not on the PC it is for."""

    def setUp(self):
        super().setUp()
        # This PC, with what other programs have put on it.
        for name in ("msvcp140.dll", "vccorlib140.dll", "vulkan-1.dll"):
            self.write(f"Windows/System32/{name}")
        patched = patch.dict(os.environ, {"SystemRoot": str(self.tmp / "Windows")})
        patched.start()
        self.addCleanup(patched.stop)
        self.home = self.tmp / "python"
        self.write("python/python.exe", native("KERNEL32.dll", "VCRUNTIME140.dll"))
        self.write("python/vcruntime140.dll", native("api-ms-win-crt-heap-l1-1-0.dll"))

    def test_what_a_file_asks_for_is_read(self):
        for wide in (True, False):
            with self.subTest(wide=wide):
                path = self.write("a.pyd", native("KERNEL32.dll", "b.DLL", later=("c.dll",), wide=wide))
                self.assertEqual(pack.imports(path), {"kernel32.dll", "b.dll", "c.dll"})
        self.assertEqual(pack.imports(self.write("a.dll", native())), set())

    def test_one_this_pc_has_and_windows_doesnt_is_wanted(self):
        asks = self.write("python/Lib/site-packages/a/a.pyd",
                          native("KERNEL32.dll", "WINSPOOL.DRV", "MSVCP140.dll", "vccorlib140.dll", later=("vulkan-1.dll",)))
        self.assertEqual(pack.wanting(self.home), dict.fromkeys(("msvcp140.dll", "vccorlib140.dll", "vulkan-1.dll"), asks))

    def test_where_one_is_found(self):
        site = "python/Lib/site-packages"
        for name in (f"{site}/a/friend.dll", f"{site}/a.libs/msvcp140-0123.dll", "python/beside.dll"):
            self.write(name, native())
        self.write(f"{site}/a/a.pyd", native("friend.dll", "msvcp140-0123.dll", "beside.dll"))
        self.assertEqual(pack.wanting(self.home), {})
        # The friend is beside a.pyd alone: nobody else finds it there.
        asks = self.write(f"{site}/b/b.pyd", native("friend.dll"))
        self.assertEqual(pack.wanting(self.home), {"friend.dll": asks})

    def test_what_is_wanting_is_put_beside_python(self):
        """And what that asks for in its turn, and pywin32's own from its
        folder, which only its set-up step would have made known."""
        self.write("crt/msvcp140.dll", native("msvcp140_1.dll"))
        self.write("crt/msvcp140_1.dll", native("VCRUNTIME140.dll"))
        self.write("crt/concrt140.dll", native())
        self.write("python/Lib/site-packages/pywin32_system32/pywintypes312.dll", native("KERNEL32.dll"))
        self.write("python/Lib/site-packages/win32/win32api.pyd", native("pywintypes312.dll", "MSVCP140.dll"))
        with patch.object(pack, "visual_c", lambda: self.tmp / "crt"):
            pack.complete(self.home / "python.exe")
            self.assertEqual({p.name for p in self.home.iterdir() if p.is_file()},
                             {"python.exe", "vcruntime140.dll", "msvcp140.dll", "msvcp140_1.dll", "pywintypes312.dll"})
            self.write("python/Lib/site-packages/a/a.pyd", native("odd.dll"))
            with self.assertRaisesRegex(pack.PackError, r"a\.pyd needs odd\.dll, which a PC may not have"):
                pack.complete(self.home / "python.exe")

    def test_the_newest_visual_c_of_any_visual_studio_is_used(self):
        self.write("Microsoft Visual Studio/Installer/vswhere.exe")
        folder = r"C:\VS\{}\VC\Redist\MSVC\{}\x64\Microsoft.VC143.CRT"
        found = [folder.format(*v) for v in (("2022", "14.9.100"), ("2026", "14.51.36231"), ("Old", "14.44.35112"))]
        answer = subprocess.CompletedProcess([], 0, "".join(f"{f}\\msvcp140.dll\n" for f in found))
        with patch.dict(os.environ, {"ProgramFiles(x86)": str(self.tmp)}), patch.object(pack, "Path", pathlib.PureWindowsPath), \
             patch.object(pathlib.PureWindowsPath, "exists", lambda p: True, create=True), \
             patch.object(pack.subprocess, "run", return_value=answer) as run:
            self.assertEqual(str(pack.visual_c()), found[1])
        self.assertNotIn("-latest", run.call_args.args[0])

    def test_without_the_build_tools_it_says_so(self):
        with patch.dict(os.environ, {"ProgramFiles(x86)": str(self.tmp)}):
            with self.assertRaisesRegex(pack.PackError, "build tools aren't on this PC"):
                pack.visual_c()


class TestLicences(InAFolder):
    def package(self, name, metadata, files=None):
        files = {"LICENSE": "Some terms"} if files is None else files
        info = f"{name}-1.0.dist-info"
        self.write(f"{info}/METADATA", f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n{metadata}\n")
        for file, text in files.items():
            self.write(f"{info}/{file}", text)
        self.write(f"{info}/RECORD", "".join(f"{info}/{file},,\n" for file in ("METADATA", *files)) + "gone/LICENSE,,\n")

    def test_each_is_named_with_its_text(self):
        self.package("Beta", "License-Expression: MIT", {"LICENSE": "Beta's terms"})
        self.package("alpha", "Classifier: License :: OSI Approved :: BSD License",
                     {"COPYING": "Alpha's terms", "licenses/parts/zlib.txt": "Alpha's notice"})
        self.package("gamma", "License: Apache 2.0")
        text = pack.licences(self.tmp)
        for said in ("alpha 1.0\nLicence: BSD License", "Alpha's terms", "Alpha's notice",
                     "Beta 1.0\nLicence: MIT", "Beta's terms", "gamma 1.0\nLicence: Apache 2.0"):
            self.assertIn(said, text)
        self.assertLess(text.index("alpha 1.0"), text.index("Beta 1.0"))

    def test_the_gpl_stops_it_wherever_it_is_said(self):
        """In what the package declares, or only in a licence file of a part
        of it, as pywin32's adodbapi was."""
        for metadata, files in (
                ("License-Expression: LGPL-2.1-or-later", None),
                ("Classifier: License :: OSI Approved :: GNU General Public License v3 (GPLv3)", None),
                ("License-Expression: MIT\nLicense: MIT, and parts under the GPL", None),
                ("License-Expression: MIT", {"LICENSE": "GNU Lesser\n   General Public License"}),
                ("License-Expression: MIT", {"LICENSE": "MIT", "licenses/LICENSES/LGPL-3.0.txt": "GNU General"}),
                ("License-Expression: MIT", {"COPYRIGHT": "GPL"})):
            with self.subTest(metadata, files=files):
                self.package("odd", metadata, files)
                with self.assertRaisesRegex(pack.PackError, "odd 1.0 mentions the GPL"):
                    pack.licences(self.tmp)

    def test_so_does_no_licence_at_all(self):
        for metadata in ("", "Classifier: License :: OSI Approved", "License: "):
            with self.subTest(metadata):
                self.package("odd", metadata)
                with self.assertRaisesRegex(pack.PackError, "odd 1.0 declares no licence"):
                    pack.licences(self.tmp)

    def test_so_does_a_text_that_is_nowhere(self):
        """MIT, BSD and Apache ask for their text to go with every copy."""
        self.package("odd_one", "License-Expression: MIT", {})
        with patch.object(pack, "LICENCE_TEXTS", self.tmp / "licences"):
            with self.assertRaisesRegex(pack.PackError, "odd_one 1.0 carries no licence text"):
                pack.licences(self.tmp)
            self.write("licences/odd-one.txt", "Its terms, from its project")
            self.assertIn("Its terms, from its project", pack.licences(self.tmp))

    def test_one_that_was_looked_at_passes_with_what_was_found(self):
        self.package("odd_one", "License-Expression: MIT", {"LICENSE": "GPL"})
        with patch.dict(pack.LOOKED_AT, {"odd-one==1.0": "It was looked at."}):
            self.assertIn("It was looked at.", pack.licences(self.tmp))
        with patch.dict(pack.LOOKED_AT, {"odd-one==0.9": "Another was."}), self.assertRaises(pack.PackError):
            pack.licences(self.tmp)

    def test_every_look_was_at_the_version_in_the_pack(self):
        """A new version needs a new look, and its line here."""
        self.assertEqual(set(pack.LOOKED_AT) - {f"{n}=={v}" for n, v in LOCKED.items()}, set())

    def test_every_text_of_ours_is_for_something_in_the_pack(self):
        texts = {path.stem for path in pack.LICENCE_TEXTS.iterdir()}
        self.assertEqual(texts - set(LOCKED), {"averaged-perceptron-tagger"})


class TestTheReportPipWrites(InAFolder):
    def test_the_lock_is_worked_out_from_core_and_the_pins(self):
        asked = {}

        def pip(python, tmp, parts, *args):
            asked["args"] = args
            asked["core"] = args[args.index("-r") + 1].read_text(encoding="utf-8").splitlines()
            args[args.index("--report") + 1].write_text(json.dumps({"install": []}), encoding="utf-8")
        with patch.object(pack, "pip", pip), patch.object(pack, "unpack_python"), \
             patch.object(pack, "LOCK", self.tmp / "new" / "lock.txt"), contextlib.redirect_stdout(io.StringIO()):
            pack.lock(self.tmp)
        self.assertEqual(asked["core"], PROJECT["project"]["dependencies"])
        self.assertEqual(asked["args"][-2:], ("-c", REPO / "requirements.txt"))
        self.assertIn("--dry-run", asked["args"])
        self.assertEqual((self.tmp / "new" / "lock.txt").read_text(encoding="utf-8"), pack.LOCK_SAYS)


if __name__ == "__main__":
    unittest.main()
