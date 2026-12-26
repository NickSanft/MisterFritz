"""What scripts/check_advisories.py asks, and what it makes of the answer
(plan 27). Nothing here asks OSV: the answers are made up, in its shape.
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import unittest
import urllib.error
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_advisories", REPO / "scripts" / "check_advisories.py")
checking = importlib.util.module_from_spec(_spec)
# Its dataclasses look their module up as they are made.
sys.modules["check_advisories"] = checking
_spec.loader.exec_module(checking)
Pin = checking.Pin


def record(name, *aliases, mended="2.0", package="pkg", severity=None, informational=None, ecosystem="PyPI", **more):
    """An advisory as OSV tells one."""
    return {"id": name, "aliases": list(aliases), "summary": f"what {name} is",
            "affected": [{"package": {"name": package, "ecosystem": ecosystem}, "database_specific": {"informational": informational} if informational else {},
                          "ranges": [{"type": "GIT", "events": [{"introduced": "0"}, {"fixed": "99c0ffee"}]},
                                     {"type": "ECOSYSTEM", "events": [{"introduced": "0"}, *([{"fixed": mended}] if mended else [])]}]}],
            "database_specific": {"severity": severity} if severity else {}, **more}


class TestWhatIsAskedAbout(unittest.TestCase):
    def test_everything_he_ships_is(self):
        """With as many as each file has by another way of counting."""
        shipped = checking.shipped()
        text = {name: (REPO / name).read_text(encoding="utf-8") for name in checking.READS}
        self.assertEqual(len(shipped["desktop/brain/lock.txt"]), text["desktop/brain/lock.txt"].count("--hash="))
        self.assertEqual(len(shipped["requirements.txt"]), sum("==" in line.partition("#")[0] for line in text["requirements.txt"].splitlines()))
        self.assertEqual(len(shipped["desktop/src-tauri/Cargo.lock"]), text["desktop/src-tauri/Cargo.lock"].count('\nsource = "'))
        self.assertEqual(len(shipped["desktop/pnpm-lock.yaml"]), text["desktop/pnpm-lock.yaml"].count("resolution: {"))
        for name in ("desktop/google-assets.json", "desktop/hearing-assets.json", "desktop/voice-assets.json"):
            files = set(json.dumps(json.loads(text[name])).split('"'))
            self.assertEqual(len(shipped[name]), len({f.rpartition("/")[2] for f in files if f.endswith(".whl")}), name)

    def test_no_other_list_of_his_is_forgotten(self):
        """One with packages of its own, which this would pass over."""
        for file in (*REPO.glob("desktop/*-assets.json"), *REPO.glob("requirements*.txt"), *REPO.glob("desktop/**/lock.txt")):
            if "node_modules" not in file.parts and "target" not in file.parts:
                self.assertIn(file.relative_to(REPO).as_posix(), checking.READS)

    def test_a_pin_is_read_however_it_is_written(self):
        self.assertEqual(checking.requirements("""
# a==0
Py_Yaml.x==6.0.3 \\
    --hash=sha256:00
uvicorn[standard]==0.38.0      # why
pywin32==311 ; sys_platform == "win32"
nh3>=0.3,<0.4
"""), {Pin("PyPI", "py-yaml-x", "6.0.3"), Pin("PyPI", "uvicorn", "0.38.0"), Pin("PyPI", "pywin32", "311")})
        self.assertEqual(checking.wheels('"https://f/x/google_auth-2.40.1-py3-none-any.whl", "ruamel.yaml-0.18-1-cp312-cp312-win_amd64.whl", "voices.bin"'),
                         {Pin("PyPI", "google-auth", "2.40.1"), Pin("PyPI", "ruamel-yaml", "0.18")})
        self.assertEqual(checking.pages("importers:\n\n  .:\n    a: b\n\npackages:\n\n  '@a/b@1.2.3':\n    cpu: [x64]\n\n  c@4.0.0(d@1):\n"
                                        .replace("(d@1)", "") + "\nsnapshots:\n\n  c@4.0.0(d@1): {}\n"),
                         {Pin("npm", "@a/b", "1.2.3"), Pin("npm", "c", "4.0.0")})
        self.assertEqual(checking.crates('[[package]]\nname = "him"\nversion = "1.0.0"\n[[package]]\nname = "url"\nversion = "2.0.0"\nsource = "r"\n'),
                         {Pin("crates.io", "url", "2.0.0")})

    def test_what_cant_be_read_is_not_passed_over(self):
        for read, text in ((checking.requirements, "a @ https://f/a.whl"), (checking.requirements, "-r other.txt"),
                           (checking.pages, "packages:\n\n  something else:\n")):
            with self.subTest(text=text), self.assertRaises(checking.CantTell):
                read(text)
        with patch.dict(checking.READS, {"README.md": checking.wheels}), self.assertRaisesRegex(checking.CantTell, "README.md"):
            checking.shipped()


class TestWhatIsMadeOfIt(unittest.TestCase):
    PIN = Pin("PyPI", "pkg", "1.10")

    def test_one_advisory_by_two_names_is_one(self):
        """GitHub's and PyPI's, of which only the first says how bad it is."""
        [one] = checking.against(self.PIN, [record("PYSEC-1", "CVE-1", mended="1.11"), record("GHSA-1", "CVE-1", severity="HIGH"),
                                            record("GHSA-9", withdrawn="2026-01-01")])
        self.assertEqual((one.known_as, one.severity, one.mended, one.names), ("CVE-1", "HIGH", "2.0", {"PYSEC-1", "GHSA-1", "CVE-1"}))

    def test_what_mends_it_is_the_first_version_after_ours(self):
        spans = [{"type": "ECOSYSTEM", "events": [{"introduced": a}, {"fixed": b}]} for a, b in (("0", "1.9"), ("1.10", "1.12"), ("2", "2.1"))]
        npms = {"package": {"name": "pkg", "ecosystem": "npm"}, "ranges": [{"type": "SEMVER", "events": [{"fixed": "1.11"}]}]}
        [one] = checking.against(self.PIN, [{"id": "GHSA-1", "affected": [npms, {"package": {"name": "Pkg", "ecosystem": "PyPI"}, "ranges": spans}]}])
        self.assertEqual(one.mended, "1.12")
        [none] = checking.against(self.PIN, [record("GHSA-1", mended=None)])
        self.assertIsNone(none.mended)

    def test_a_notice_is_told_from_a_hole(self):
        [notice] = checking.against(self.PIN, [record("RUSTSEC-1", informational="unmaintained")])
        self.assertTrue(notice.only_a_notice)
        # Memory that can be written where it shouldn't is one, whatever
        # Rust's list calls it; and so is one that GitHub thinks more of.
        for records in ([record("RUSTSEC-1", informational="unsound")],
                        [record("RUSTSEC-1", informational="unmaintained"), record("GHSA-1", "RUSTSEC-1")]):
            [hole] = checking.against(self.PIN, records)
            self.assertFalse(hole.only_a_notice)

    def test_every_exception_has_a_reason_and_is_of_something_he_ships(self):
        names = {pin.name for pins in checking.shipped().values() for pin in pins}
        for known_as, why in checking.LOOKED_AT.items():
            package, _, reason = why.partition(": ")
            self.assertRegex(known_as, r"^(CVE-\d{4}-\d+|GHSA(-\w{4}){3}|RUSTSEC-\d{4}-\d{4})$")
            self.assertIn(package, names)
            self.assertGreater(len(reason), 10)


class Osv(unittest.TestCase):
    def setUp(self):
        self.records, self.asked = {}, []
        self.pins = {"lock.txt": {Pin("PyPI", "bad", "1.0"), Pin("PyPI", "fine", "1.0")}, "Cargo.lock": {Pin("crates.io", "old", "1.0")}}
        for patcher in (patch.object(checking, "_osv", self.osv), patch.object(checking, "shipped", lambda: self.pins),
                        patch.object(checking, "LOOKED_AT", {"CVE-7": "bad: a part he hasn't"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def osv(self, path, question=None):
        self.asked.append(path)
        if question is None:
            return self.records[path.removeprefix("vulns/")]
        return {"results": [{"vulns": [{"id": i} for i, r in self.records.items() if r["affected"][0]["package"]["name"] == q["package"]["name"]]}
                            for q in question["queries"]]}

    def run_it(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            status = checking.main(list(argv))
        return status, out.getvalue() + err.getvalue()


class TestWhatItSays(Osv):
    def test_nothing_against_any_of_it_is_fine(self):
        status, said = self.run_it("--count")
        self.assertEqual(status, 0)
        self.assertIn("lock.txt: 0 of 2 packages", said)

    def test_one_nobody_has_looked_at_isnt(self):
        self.records = {"GHSA-1": record("GHSA-1", "CVE-1", package="bad", severity="HIGH")}
        status, said = self.run_it()
        self.assertEqual(status, 1)
        self.assertIn("bad 1.0 (lock.txt): mended in 2.0\n  CVE-1                HIGH      what GHSA-1 is", said)
        self.assertIn("lock.txt: 1 of 2 packages", said)

    def test_where_anybody_reads_it_it_names_none(self):
        """The nightly job's log is public, and until one is mended it is a
        list of where to begin."""
        self.records = {"GHSA-1": record("GHSA-1", "CVE-1", package="bad"),
                        "RUSTSEC-1": record("RUSTSEC-1", package="old", ecosystem="crates.io", informational="unmaintained")}
        status, said = self.run_it("--count")
        self.assertEqual(status, 1)
        self.assertIn("lock.txt: 1 of 2 packages", said)
        for name in ("bad", "old", "CVE-1", "GHSA-1", "RUSTSEC-1", "what "):
            self.assertNotIn(name, said)

    def test_what_was_looked_at_and_what_is_no_hole_dont_fail_it(self):
        self.records = {"GHSA-7": record("GHSA-7", "CVE-7", package="bad"),
                        "RUSTSEC-1": record("RUSTSEC-1", package="old", ecosystem="crates.io", informational="unmaintained")}
        status, said = self.run_it()
        self.assertEqual(status, 0)
        self.assertIn("old 1.0, no hole: what RUSTSEC-1 is", said)
        self.assertIn("1 looked at before, and 1 notices", said)
        self.assertNotIn("take it off", said)
        self.records = {}
        for argv in ((), ("--count",)):
            self.assertIn("CVE-7 is against nothing here any more", self.run_it(*argv)[1])

    def test_not_knowing_isnt_none(self):
        with patch.object(checking, "_osv", side_effect=checking.CantTell("OSV didn't answer")):
            status, said = self.run_it("--count")
        self.assertEqual(status, 2)
        self.assertIn("It isn't known", said)

    def test_an_answer_that_goes_on_is_read_to_its_end(self):
        pages = [{"results": [{"vulns": [{"id": "A"}], "next_page_token": "more"}, {}]}, {"results": [{"vulns": [{"id": "B"}]}]}]
        asked = []

        def osv(_, question):
            asked.append(question["queries"])
            return pages[len(asked) - 1]
        with patch.object(checking, "_osv", osv):
            self.assertEqual(checking.advised(self.pins["lock.txt"]), {Pin("PyPI", "bad", "1.0"): {"A", "B"}})
        self.assertEqual(asked[1], [{"package": {"ecosystem": "PyPI", "name": "bad"}, "version": "1.0", "page_token": "more"}])
        with patch.object(checking, "_osv", return_value={"results": [{}]}), self.assertRaisesRegex(checking.CantTell, "1 questions of 2"):
            checking.advised(self.pins["lock.txt"])


class TestAsking(unittest.TestCase):
    def ask(self, *answers):
        with (patch.object(checking.urllib.request, "urlopen", side_effect=answers) as opened, patch.object(checking.time, "sleep"),
              self.assertRaises(checking.CantTell)):
            checking._osv("querybatch", {"queries": []})
        return opened.call_count

    def test_it_is_asked_again_but_not_what_it_wont_answer(self):
        def refused(status):
            return urllib.error.HTTPError("https://api.osv.dev", status, "", {}, None)
        self.assertEqual(self.ask(refused(400)), 1)
        self.assertEqual(self.ask(refused(503), TimeoutError(), refused(429)), 3)
        self.assertEqual(self.ask(*(io.BytesIO(b"<html>") for _ in range(3))), 3)
        with (patch.object(checking.urllib.request, "urlopen", side_effect=[TimeoutError(), io.BytesIO(b'{"a": 1}')]),
              patch.object(checking.time, "sleep")):
            self.assertEqual(checking._osv("vulns/A"), {"a": 1})


if __name__ == "__main__":                    # pragma: no cover
    unittest.main()
