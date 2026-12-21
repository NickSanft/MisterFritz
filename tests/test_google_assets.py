"""desktop/google-assets.json: the Google parts the desktop app fetches for
the brain it runs (plan 25, W2), and scripts/pin_google_parts.py, which
writes it."""
import hashlib
import http.client
import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_brain_pack as pack  # noqa: E402
import pin_google_parts as pins  # noqa: E402


def _wheel(where: Path, name: str, version: str, requires=(), licence="License-Expression: MIT",
           files=None, metadata_name=None, more="") -> Path:
    """A wheel of `name` at `version`, with these Requires-Dist and files."""
    stem = f"{name.replace('-', '_')}-{version}"
    path = where / f"{stem}-py3-none-any.whl"
    meta = "\n".join([f"Name: {metadata_name or name}", f"Version: {version}", licence, *more.splitlines(),
                      *(f"Requires-Dist: {r}" for r in requires)]) + "\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}.dist-info/METADATA", meta.encode("utf-8"))
        z.writestr(f"{stem}.dist-info/WHEEL", "Tag: py3-none-any\n")
        for file, text in (files if files is not None else {f"{stem}.dist-info/licenses/LICENSE": "Terms"}).items():
            z.writestr(file, text)
    return path


def _file(filename: str, url=None, size=1, sha256="0" * 64, packagetype="bdist_wheel", **more) -> dict:
    """One of a release's files, as PyPI's JSON lists it."""
    return {"filename": filename, "url": url or f"{pins.FILES}packages/ab/cd/{filename}", "size": size,
            "digests": {"sha256": sha256}, "packagetype": packagetype, **more}


class Choosing(unittest.TestCase):
    """The wheel pip would take for the pack's Python: Windows on x64,
    CPython 3.12."""

    def test_most_wanted_first(self):
        cp312, abi3, pure, sdist = (_file("cryptography-51.0.0-cp312-cp312-win_amd64.whl"),
                                    _file("cryptography-51.0.0-cp37-abi3-win_amd64.whl"),
                                    _file("cryptography-51.0.0-py3-none-any.whl"),
                                    _file("cryptography-51.0.0.tar.gz", packagetype="sdist"))
        for release, chosen in (([sdist, pure, abi3, cp312], cp312), ([pure, abi3, sdist], abi3), ([sdist, pure], pure)):
            with self.subTest(chosen["filename"]):
                self.assertEqual(pins.choose("cryptography", "51.0.0", release).name, chosen["filename"])

    def test_none_it_cant_take(self):
        for wheel in ("pydantic_core-2.41.5-cp313-cp313-win_amd64.whl", "pydantic_core-2.41.5-cp312-cp312-win32.whl",
                      "pydantic_core-2.41.5-cp312-cp312-manylinux_2_17_x86_64.whl",
                      "pydantic_core-2.41.5-cp312-cp312-macosx_11_0_arm64.whl",
                      "pydantic_core-2.41.5-cp312-abi3-win_arm64.whl", "pydantic_core-2.41.5-pp310-pypy310_pp73-win_amd64.whl",
                      "pydantic_core-2.41.5-cp313-abi3-win_amd64.whl"):
            with self.subTest(wheel):
                self.assertIsNone(pins.fits(wheel))
        self.assertEqual(pins.fits("x-1-cp312-cp312-win_amd64.whl"), 0)
        self.assertLess(pins.fits("x-1-cp311-abi3-win_amd64.whl"), pins.fits("x-1-py3-none-win_amd64.whl"))
        self.assertLess(pins.fits("x-1-py3-none-win_amd64.whl"), pins.fits("x-1-py3-none-any.whl"))
        self.assertIsNotNone(pins.fits("x-1-py2.py3-none-any.whl"))
        # A wheel of several tags is as wanted as the most wanted of them.
        self.assertEqual(pins.fits("x-1-cp312.py3-none-any.whl"), pins.fits("x-1-cp312-none-any.whl"))
        self.assertLess(pins.fits("x-1-cp312.py3-none-any.whl"), pins.fits("x-1-py3-none-any.whl"))

    def test_only_an_sdist_or_a_wheel_for_elsewhere_stops_it(self):
        for release in ([_file("pywin32-312.tar.gz", packagetype="sdist")],
                        [_file("pywin32-312-cp312-cp312-linux_x86_64.whl", yanked=True)],
                        [_file("pywin32-312-cp312-cp312-linux_x86_64.whl")], []):
            with self.subTest(release), self.assertRaisesRegex(pins.PinError, "no wheel for Windows on x64"):
                pins.choose("pywin32", "312", release)

    def test_of_two_as_wanted_the_later_build(self):
        plain, one, two = (_file("x-1-py3-none-any.whl"), _file("x-1-1-py3-none-any.whl"), _file("x-1-2-py3-none-any.whl"))
        for release, chosen in (([plain, one], one), ([one, plain], one), ([two, one, plain], two), ([one, two], two)):
            with self.subTest(chosen["filename"]):
                self.assertEqual(pins.choose("x", "1", release).name, chosen["filename"])
        # A better tag still wins over a later build.
        self.assertEqual(pins.choose("x", "1", [two, _file("x-1-cp312-cp312-win_amd64.whl")]).name,
                         "x-1-cp312-cp312-win_amd64.whl")

    def test_a_yanked_release_is_said_to_be(self):
        with self.assertRaisesRegex(pins.PinError, "has been yanked"):
            pins.choose("x", "1", [_file("x-1-py3-none-any.whl", yanked=True)])
        self.assertEqual(pins.choose("x", "1", [_file("x-1-py3-none-any.whl", yanked=True),
                                                _file("x-1-py2.py3-none-any.whl")]).name, "x-1-py2.py3-none-any.whl")

    def test_pypi_not_answering_as_http_is_a_pin_error(self):
        for raised in (http.client.BadStatusLine("garbage"), OSError("refused"), ValueError("not JSON")):
            with self.subTest(raised), patch("urllib.request.urlopen", side_effect=raised), self.assertRaisesRegex(
                    pins.PinError, "PyPI didn't say what x 1 is"):
                pins._pypi("x", "1")

    def test_its_size_digest_and_address_are_pypis(self):
        part = pins.choose("httpx", "0.28.1", [_file("httpx-0.28.1-py3-none-any.whl", size=73517, sha256="a" * 64)])
        self.assertEqual(part, pack.Part("httpx-0.28.1-py3-none-any.whl", 73517, "a" * 64,
                                         f"{pins.FILES}packages/ab/cd/httpx-0.28.1-py3-none-any.whl"))

    def test_another_package_or_place_stops_it(self):
        for release, why in (([_file("httpx-0.28.2-py3-none-any.whl")], "isn't httpx 0.28.1"),
                             ([_file("httpcore-0.28.1-py3-none-any.whl")], "isn't httpx 0.28.1"),
                             ([_file("httpx-0.28.1-py3-none-any.whl", url="https://example.com/httpx-0.28.1-py3-none-any.whl")],
                              "isn't on"),
                             ([_file("httpx-0.28.1-py3-none-any.whl", url=f"{pins.FILES}packages/other.whl")], "isn't on")):
            with self.subTest(why), self.assertRaisesRegex(pins.PinError, why):
                pins.choose("httpx", "0.28.1", release)

    def test_the_pack_and_the_python_agree(self):
        self.assertEqual(pins.PYTHON, (3, 12))
        self.assertIn(f"cpython-{pins._FULL}+", pack.PYTHON.name)
        self.assertEqual((pins.MARKERS["python_version"], pins.MARKERS["sys_platform"]), ("3.12", "win32"))


class TheTree(unittest.TestCase):
    """closure: what the root needs on the pack's Python, all the way down."""

    def tree(self, **packages):
        return {name.replace("_", "-"): at for name, at in packages.items()}

    def test_each_requirement_that_holds_on_windows_and_312(self):
        have = self.tree(
            top=("1.0", ["a>=1", "b; sys_platform != 'win32'", "c; python_version < '3.11'",
                         "d; platform_system == 'Windows'", "e; extra == 'cli'", "f[socks]"]),
            a=("1.5", ["top"]), b=("1", []), c=("1", []), d=("2", []), e=("1", []),
            f=("3", ["g; extra == 'socks'", "h; extra == 'other'"]), g=("1", []), h=("1", []), stray=("1", []))
        self.assertEqual(pins.closure(Requirement("top==1.0"), have), {"top", "a", "d", "f", "g"})
        self.assertEqual(pins.closure(Requirement("top[cli]==1.0"), have), {"top", "a", "d", "e", "f", "g"})

    def test_an_extra_asked_later_is_followed_too(self):
        have = self.tree(top=("1", ["a", "b"]), a=("1", ["c"]), b=("1", ["c[more]"]), c=("1", ["d; extra == 'more'"]),
                         d=("1", []))
        self.assertEqual(pins.closure(Requirement("top"), have), {"top", "a", "b", "c", "d"})

    def test_what_isnt_there_or_isnt_the_version_stops_it_and_says_all(self):
        have = self.tree(top=("1", ["a>=2", "missing", "b<1; os_name == 'nt'"]), a=("1.9", []), b=("1.0", []))
        with self.assertRaises(pins.PinError) as stopped:
            pins.closure(Requirement("top"), have)
        for said in ("top 1 needs a>=2, and a is 1.9", "top 1 needs missing, which isn't there",
                     "needs b<1", "and b is 1.0"):
            self.assertIn(said, str(stopped.exception))
        with self.assertRaisesRegex(pins.PinError, "It needs top==2, and top is 1"):
            pins.closure(Requirement("top==2"), have)

    def test_one_from_an_address_of_its_own_stops_it(self):
        have = self.tree(top=("1", ["a @ https://example.com/a-1-py3-none-any.whl"]), a=("1", []))
        with self.assertRaisesRegex(pins.PinError, "from an address of its own and not PyPI"):
            pins.closure(Requirement("top"), have)

    def test_names_as_pypi_has_them(self):
        have = self.tree(top=("1", ["Typing_Extensions>=4", "zope.interface"]), typing_extensions=("4.15.0", []),
                         **{"zope-interface": ("8", [])})
        self.assertEqual(pins.closure(Requirement("top"), have), {"top", "typing-extensions", "zope-interface"})


class TheVenv(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def dist(self, site, name, version, *requires):
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text("\n".join([f"Name: {name}", f"Version: {version}",
                                                  *(f"Requires-Dist: {r}" for r in requires)]) + "\n")

    def test_its_packages_by_name_with_what_they_need(self):
        site = self.tmp / "Lib" / "site-packages"
        self.dist(site, "Workspace_MCP", "2.8.0", "fastmcp>=2", "pip; extra == 'x'")
        self.dist(site, "pip", "25.0.1")
        for given in (self.tmp, site):
            with self.subTest(given=given):
                self.assertEqual(pins.installed(given), {"workspace-mcp": ("2.8.0", ["fastmcp>=2", "pip; extra == 'x'"]),
                                                         "pip": ("25.0.1", [])})

    def test_none_there_stops_it(self):
        with self.assertRaisesRegex(pins.PinError, "no packages"):
            pins.installed(self.tmp)

    def test_one_there_twice_stops_it(self):
        self.dist(self.tmp, "httpx", "0.28.1")
        self.dist(self.tmp, "HTTPX", "0.27.0")
        with self.assertRaisesRegex(pins.PinError, "has httpx twice"):
            pins.installed(self.tmp)

    def test_the_root_is_the_brains(self):
        said = re.search(r'^PACKAGE = "([^"]+)"$', (REPO / "google_mcp.py").read_text(encoding="utf-8"), re.M)[1]
        self.assertEqual(str(pins.root()), said)
        self.assertRegex(said, r"^workspace-mcp==\d+\.\d+\.\d+$")


class LookingIntoAWheel(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def test_what_it_needs_its_licence_data_and_size(self):
        files = {"pkg/__init__.py": "x" * 10000, "pkg-1.0.data/scripts/run.py": "y" * 10,
                 "pkg-1.0.data/purelib/extra.py": "z", "pkg-1.0.dist-info/licenses/LICENSE": "Terms"}
        wheel = _wheel(self.tmp, "pkg", "1.0", ["a>=1", "b; extra == 'x'"], files=files)
        found = pins.look_into(wheel, "pkg", "1.0")
        with zipfile.ZipFile(wheel) as z:
            size, zipped = (sum(getattr(i, n) for i in z.infolist()) for n in ("file_size", "compress_size"))
        self.assertEqual(found, {"requires": ["a>=1", "b; extra == 'x'"], "licence": "MIT",
                                 "data": ["purelib", "scripts"], "leave_out": [], "unpacked": size})
        self.assertGreater(size, zipped * 10, "unpacked, not as it is zipped")
        self.assertEqual(pins.look_into(_wheel(self.tmp, "bare", "2"), "bare", "2")["data"], [])

    def test_the_licence_as_the_pack_reads_it(self):
        wheel = _wheel(self.tmp, "pkg", "1.0", licence="Classifier: License :: OSI Approved :: BSD License")
        self.assertEqual(pins.look_into(wheel, "pkg", "1.0")["licence"], "BSD License")
        # Bytes past ASCII in a header are read as text, as importlib.metadata reads them.
        wheel = _wheel(self.tmp, "old", "1", licence="License: MIT © Jörg")
        self.assertEqual(pins.look_into(wheel, "old", "1")["licence"], "MIT © Jörg")

    def test_one_that_wont_run_on_the_packs_python_stops_it(self):
        for needs, why in ((">=3.13", "needs Python >=3.13, and the pack's is 3.12"), ("<3.12", "needs Python <3.12"),
                           ("pythonic", "which can't be read")):
            with self.subTest(needs), self.assertRaisesRegex(pins.PinError, why):
                pins.look_into(_wheel(self.tmp, "pkg", "1.0", more=f"Requires-Python: {needs}"), "pkg", "1.0")
        for needs in (">=3.9", ">=3.12,<4", "~=3.12.0", ""):
            with self.subTest(needs):
                wheel = _wheel(self.tmp, "pkg", "1.0", more=f"Requires-Python: {needs}" if needs else "")
                self.assertEqual(pins.look_into(wheel, "pkg", "1.0")["licence"], "MIT")

    def test_what_its_sbom_says_is_built_in_counts(self):
        sbom = '{"components": [{"name": "part", "licenses": [{"expression": "GPL-3.0-only"}]}]}'
        wheel = _wheel(self.tmp, "pkg", "1.0", files={"pkg-1.0.dist-info/sboms/pkg.cyclonedx.json": sbom,
                                                      "pkg-1.0.dist-info/licenses/LICENSE": "MIT terms"})
        with self.assertRaisesRegex(pins.PinError, "mentions the GPL"):
            pins.look_into(wheel, "pkg", "1.0")

    def test_a_look_is_of_the_version_however_it_is_written(self):
        wheel = _wheel(self.tmp, "pkg", "2026.06", files={"pkg-2026.06.dist-info/licenses/LICENSE": "Names the GPL"})
        with patch.dict(pins.LOOKED_AT, {"pkg==2026.6": "Only names it."}):
            self.assertEqual(pins.look_into(wheel, "pkg", "2026.06")["licence"], "MIT")

    def test_the_gpl_anywhere_or_no_licence_stops_it(self):
        for licence, files, why in (
                ("License-Expression: LGPL-2.1-or-later", None, "mentions the GPL"),
                ("License-Expression: MIT\nLicense: MIT, parts GPL", None, "mentions the GPL"),
                ("License-Expression: MIT", {"pkg-1.0.dist-info/licenses/COPYING": "GNU General\n Public License"},
                 "mentions the GPL"),
                ("License-Expression: MIT", {"pkg/vendored/NOTICE.txt": "under the GPL v3"}, "mentions the GPL"),
                ("Summary: no licence", None, "declares no licence")):
            with self.subTest(licence=licence, files=files), self.assertRaisesRegex(pins.PinError, why):
                pins.look_into(_wheel(self.tmp, "pkg", "1.0", licence=licence, files=files), "pkg", "1.0")
        # Code that names the GPL isn't a licence text, whatever it is called.
        clean = _wheel(self.tmp, "code", "1", files={"code/licenses.py": "KNOWN = ['GPL-3.0', 'MIT']",
                                                     "code/notice.pyi": "GPL: str", "code/LICENSE": "MIT terms"})
        self.assertEqual(pins.look_into(clean, "code", "1")["licence"], "MIT")

    def test_one_looked_at_goes_through(self):
        wheel = _wheel(self.tmp, "pkg", "1.0", files={"pkg-1.0.dist-info/licenses/LICENSE": "It names the GPL"})
        with patch.dict(pins.LOOKED_AT, {"pkg==1.0": "Only names it."}):
            self.assertEqual(pins.look_into(wheel, "pkg", "1.0")["licence"], "MIT")
        # The pack's looks are of the pack as it is built (pywin32's, without
        # adodbapi), not of a wheel as it comes; another version is another.
        for looked in ({"pkg==1.0": "In the pack."}, {}), ({}, {"pkg==1.1": "Another version."}):
            with self.subTest(looked), patch.dict(pack.LOOKED_AT, looked[0]), patch.dict(pins.LOOKED_AT, looked[1]):
                with self.assertRaisesRegex(pins.PinError, "mentions the GPL"):
                    pins.look_into(wheel, "pkg", "1.0")

    def test_what_is_left_out_isnt_counted_and_must_be_there(self):
        files = {"pkg/__init__.py": "x" * 10, "adodbapi/a.py": "y" * 5000, "adodbapi/license.txt": "LGPL",
                 "pkg-1.0.dist-info/licenses/LICENSE": "MIT terms"}
        wheel = _wheel(self.tmp, "pkg", "1.0", files=files)
        with patch.dict(pins.LEAVE_OUT, {"pkg==1.0": ("adodbapi",)}), patch.dict(pins.LOOKED_AT, {"pkg==1.0": "Left out."}):
            found = pins.look_into(wheel, "pkg", "1.0")
        with zipfile.ZipFile(wheel) as z:
            kept = sum(i.file_size for i in z.infolist() if not i.filename.startswith("adodbapi/"))
        self.assertEqual((found["leave_out"], found["unpacked"]), (["adodbapi"], kept))
        with patch.dict(pins.LEAVE_OUT, {"pkg==1.0": ("adodbapi", "isapi")}), patch.dict(
                pins.LOOKED_AT, {"pkg==1.0": "Left out."}), self.assertRaisesRegex(pins.PinError, "has no isapi to leave out"):
            pins.look_into(wheel, "pkg", "1.0")

    def test_one_that_isnt_what_it_is_said_to_be_stops_it(self):
        with self.assertRaisesRegex(pins.PinError, "says it is other 1.0"):
            pins.look_into(_wheel(self.tmp, "pkg", "1.0", metadata_name="other"), "pkg", "1.0")
        with self.assertRaisesRegex(pins.PinError, "says it is pkg 1.0"):
            pins.look_into(_wheel(self.tmp, "pkg", "1.0"), "pkg", "1.1")
        two = _wheel(self.tmp, "pkg", "1.0", files={"pkg-2.dist-info/METADATA": "Name: pkg\nVersion: 2\n"})
        with self.assertRaisesRegex(pins.PinError, "2 METADATA"):
            pins.look_into(two, "pkg", "1.0")


class Fetching(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.source = self.tmp / "pypi" / "w-1-py3-none-any.whl"
        self.source.parent.mkdir()
        self.source.write_bytes(b"wheel bytes")
        self.part = pack.Part(self.source.name, 11, hashlib.sha256(b"wheel bytes").hexdigest(), self.source.as_uri())

    def test_kept_once_it_is_the_size_and_digest_pypi_gave(self):
        kept = pins.fetch(self.part, self.tmp / "parts")
        self.assertEqual(kept.read_bytes(), b"wheel bytes")
        self.source.unlink()
        self.assertEqual(pins.fetch(self.part, self.tmp / "parts"), kept, "not fetched again")

    def test_another_file_isnt_kept(self):
        for part in (self.part._replace(size=12), self.part._replace(sha256="0" * 64)):
            with self.subTest(part), self.assertRaisesRegex(pins.PinError, "isn't the file PyPI described"):
                pins.fetch(part, self.tmp / "parts")
            self.assertEqual(list((self.tmp / "parts").iterdir()), [])

    def test_a_kept_one_thats_wrong_is_fetched_again(self):
        (self.tmp / "parts").mkdir()
        (self.tmp / "parts" / self.part.name).write_bytes(b"wheel bytez")
        self.assertEqual(pins.fetch(self.part, self.tmp / "parts").read_bytes(), b"wheel bytes")

    def test_nothing_there(self):
        with self.assertRaisesRegex(pins.PinError, "couldn't be fetched"):
            pins.fetch(self.part._replace(url=(self.tmp / "gone.whl").as_uri()), self.tmp / "parts")

    def test_one_cut_short_leaves_nothing_behind(self):
        answer = MagicMock()
        answer.__enter__.return_value.read.side_effect = [b"wheel", http.client.IncompleteRead(b"")]
        with patch("urllib.request.urlopen", return_value=answer), self.assertRaisesRegex(pins.PinError, "couldn't be fetched"):
            pins.fetch(self.part, self.tmp / "parts")
        self.assertEqual(list((self.tmp / "parts").iterdir()), [])

    def test_it_says_nothing_of_whose_it_is(self):
        self.assertNotRegex(pins.USER_AGENT.lower(), "fritz|divora|nick")


class Pinning(unittest.TestCase):
    """pin(), end to end, with a venv and a PyPI of its own."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.pypi = self.tmp / "pypi"
        self.pypi.mkdir()
        self.site = self.tmp / "venv" / "Lib" / "site-packages"
        self.out = self.tmp / "google-assets.json"
        for p in (patch.object(pins, "PINS", self.out), patch.object(pins, "FILES", self.pypi.as_uri() + "/"),
                  patch.object(pins, "_pypi", self.release), patch.object(pins, "root", lambda: Requirement("top==1.0"))):
            p.start()
            self.addCleanup(p.stop)
        self.asked = []

    def package(self, name, version, requires=(), installed=None, **wheel):
        """`name` in the venv (with `installed`'s Requires-Dist, or its
        wheel's) and on PyPI (as a wheel with `requires`)."""
        info = self.site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text("\n".join([f"Name: {name}", f"Version: {version}", *(
            f"Requires-Dist: {r}" for r in (requires if installed is None else installed))]) + "\n")
        return _wheel(self.pypi, name, version, requires, **wheel)

    def release(self, name, version):
        self.asked.append(name)
        wheels = [w for w in self.pypi.glob(f"{name.replace('-', '_')}-{version}-*.whl")]
        return [_file(w.name, url=w.as_uri(), size=w.stat().st_size,
                      sha256=hashlib.sha256(w.read_bytes()).hexdigest()) for w in wheels]

    def test_the_tree_pinned_with_what_was_found(self):
        top = self.package("top", "1.0", ["dep>=1"])
        dep = self.package("dep", "1.2", [], files={"dep/x.py": "1", "dep-1.2.dist-info/LICENSE": "MIT terms"})
        self.package("pip", "25.0.1")
        said = []
        pins.pin(self.tmp / "venv", self.tmp / "parts", say=said.append)
        written = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(written["for"], "top==1.0")
        self.assertEqual([p["name"] for p in written["packages"]], [dep.name, top.name], "sorted, and no pip")
        first = written["packages"][0]
        self.assertEqual({k: first[k] for k in ("url", "size", "sha256", "requires", "licence", "data")},
                         {"url": dep.as_uri(), "size": dep.stat().st_size,
                          "sha256": hashlib.sha256(dep.read_bytes()).hexdigest(), "requires": [], "licence": "MIT",
                          "data": []})
        self.assertEqual(written["unpacked"], sum(p["unpacked"] for p in written["packages"]))
        self.assertEqual(said[0], "2 wheels, 0.0 MB to fetch; not needed from the venv: pip")
        self.assertNotIn("pip", self.asked, "only what it needs is looked up")
        self.assertTrue(self.out.read_bytes().endswith(b"}\n") and b"\r" not in self.out.read_bytes())

    def test_sizes_alone_fetch_and_write_nothing(self):
        self.package("top", "1.0")
        pins.pin(self.tmp / "venv", self.tmp / "parts", sizes_only=True, say=lambda said: None)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.tmp / "parts").exists())

    def test_every_licence_that_wants_a_look_is_said_and_nothing_written(self):
        self.package("top", "1.0", ["a", "b"])
        self.package("a", "1", licence="License-Expression: GPL-3.0-only")
        self.package("b", "1", licence="Summary: none")
        with self.assertRaises(pins.PinError) as stopped:
            pins.pin(self.tmp / "venv", self.tmp / "parts", say=lambda said: None)
        self.assertIn("a 1 mentions the GPL", str(stopped.exception))
        self.assertIn("b 1 declares no licence", str(stopped.exception))
        self.assertFalse(self.out.exists())

    def test_wheels_that_need_less_than_the_venv_said_stop_it(self):
        self.package("top", "1.0", ["a"], installed=["a", "b"])
        self.package("a", "1")
        self.package("b", "1")
        with self.assertRaisesRegex(pins.PinError, r"don't need what the venv's packages said: \['b'\]"):
            pins.pin(self.tmp / "venv", self.tmp / "parts", say=lambda said: None)
        self.assertFalse(self.out.exists())

    def test_a_wheel_needing_what_isnt_there_stops_it(self):
        self.package("top", "1.0", ["a", "gone"], installed=["a"])
        self.package("a", "1")
        with self.assertRaisesRegex(pins.PinError, "needs gone, which isn't there"):
            pins.pin(self.tmp / "venv", self.tmp / "parts", say=lambda said: None)

    def test_the_command_says_why_not(self):
        err = io.StringIO()
        with patch.object(sys, "stderr", err):
            self.assertEqual(pins.main(["--venv", str(self.tmp / "nowhere"), "--sizes"]), 1)
        self.assertIn("Not pinned: There are no packages", err.getvalue())


class ThePins(unittest.TestCase):
    """desktop/google-assets.json as written."""

    @classmethod
    def setUpClass(cls):
        cls.pins = json.loads(pins.PINS.read_text(encoding="utf-8"))
        cls.packages = cls.pins["packages"]

    def test_for_the_brains_workspace_mcp(self):
        top = pins.root()
        self.assertEqual(self.pins["for"], str(top))
        version = next(iter(top.specifier)).version
        self.assertIn(f"{top.name.replace('-', '_')}-{version}-", " ".join(p["name"] for p in self.packages))

    def test_it_is_what_the_script_writes(self):
        """Not edited by hand: the file is what pins_text makes of what it
        says, so its order, its sum and its words are the script's."""
        pinned = {pins.canonicalize_name(pins.parse_wheel_filename(p["name"])[0]):
                  (pack.Part(p["name"], p["size"], p["sha256"], p["url"]),
                   {k: v for k, v in p.items() if k not in ("name", "url", "size", "sha256")}) for p in self.packages}
        self.assertEqual(pins.PINS.read_bytes().replace(b"\r\n", b"\n"),
                         pins.pins_text(pins.root(), pinned).encode("utf-8"))

    def test_one_wheel_each_for_the_packs_python_on_pypi(self):
        names = [pins.parse_wheel_filename(p["name"])[0] for p in self.packages]
        self.assertEqual(len(names), len(set(names)))
        for package in self.packages:
            with self.subTest(package["name"]):
                self.assertIsNotNone(pins.fits(package["name"]))
                self.assertTrue(package["url"].startswith(pins.FILES) and package["url"].endswith("/" + package["name"]))
                self.assertRegex(package["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(package["size"], 0)
                self.assertGreater(package["unpacked"], 0)

    def test_closed_with_nothing_over(self):
        """Every requirement of the tree that holds on the pack's Python is
        met within it, and nothing is fetched that isn't needed."""
        have = {pins.canonicalize_name(name): (str(version), package["requires"]) for package in self.packages
                for name, version, _, _ in [pins.parse_wheel_filename(package["name"])]}
        self.assertEqual(pins.closure(pins.root(), have), set(have))

    def test_no_licence_that_wants_a_look(self):
        for package in self.packages:
            name, version, _, _ = pins.parse_wheel_filename(package["name"])
            with self.subTest(package["name"]):
                self.assertTrue(package["licence"])
                self.assertTrue(f"{name}=={version}" in pins.LOOKED_AT or not pack._GPL.search(package["licence"]))

    def test_what_is_left_out_is_what_the_script_says(self):
        """And every look and leave_out is of a version pinned, so none
        outlives what it was of."""
        pinned = {f"{name}=={version}": package for package in self.packages
                  for name, version, _, _ in [pins.parse_wheel_filename(package["name"])]}
        for key, package in pinned.items():
            with self.subTest(key):
                self.assertEqual(package["leave_out"], list(pins.LEAVE_OUT.get(key, ())))
        self.assertLessEqual(set(pins.LEAVE_OUT) | set(pins.LOOKED_AT), set(pinned))
        self.assertIn("adodbapi", pinned["pywin32==312"]["leave_out"], "under the LGPL")

    def test_nothing_unpacking_would_leave_in_the_wrong_place(self):
        """pip places *.data's purelib, platlib, headers and data elsewhere;
        unpacked whole they'd stay where nothing looks. Scripts are no loss."""
        for package in self.packages:
            with self.subTest(package["name"]):
                self.assertLessEqual(set(package["data"]), {"scripts"})

    def test_its_size_unpacked_is_the_sum(self):
        self.assertEqual(self.pins["unpacked"], sum(p["unpacked"] for p in self.packages))


if __name__ == "__main__":
    unittest.main()
