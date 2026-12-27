"""FRITZ_HOME: one folder for all Fritz keeps (plans/19-one-installer.md, I1).

Every test runs a fresh interpreter: the move happens as fritz_utils is
imported, once for a process. fritz_utils is copied into a folder of the
test's own, so that a .env can be put beside it, which the repository's own
folder must never have from a test. What each test asks is a script, never
`python -c`: there load_dotenv looks in the folder it is run from instead.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

ASK = """
import json, os, fritz_utils as f
print(json.dumps({"home": f.FRITZ_HOME, "folder": f.BRAIN_FOLDER, "cwd": os.getcwd(),
                  "unit": os.environ.get("WEATHER_UNIT"), "database": os.path.abspath(f.DB_NAME),
                  "store": os.path.abspath(f.CHROMA_DB_PATH), "legacy": f.get_key_from_json_config_file("x"),
                  "gw2": f._dotenvs_setting("GW2_KEY_SECRET")}))
"""


HEARING = """
import json, sys, fritz_utils as f
def whose(name):
    try: return __import__(name).whose
    except ImportError: return None
print(json.dumps({"model": f.WHISPER_MODEL, "ears": whose("only_in_hearing"), "both": whose("in_both")}))
"""


class HomeCase(unittest.TestCase):
    def setUp(self):
        # Resolved: some temp folders are reached by a link or a short name,
        # and os.getcwd() gives the real one.
        self.tmp = Path(os.path.realpath(tempfile.mkdtemp(prefix="fritz-home-")))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.code, self.home, self.elsewhere = (self.tmp / n for n in ("above/code", "home", "elsewhere"))
        for folder in (self.code, self.home, self.elsewhere):
            folder.mkdir(parents=True)
        for name in ("fritz_utils.py", "setup_steps.py"):
            shutil.copy(REPO / name, self.code)

    def run_python(self, *args, home=None, **env) -> subprocess.CompletedProcess:
        keep = {k: v for k, v in os.environ.items()
                if k not in ("FRITZ_HOME", "WEATHER_UNIT", "DB_NAME", "CHAT_DB_NAME", "SCHEDULE_DB",
                             "CHROMA_DB_PATH", "CHAT_COOKIE_SECRET", "GW2_KEY_SECRET")}
        if home is not None:
            keep["FRITZ_HOME"] = str(home)
        return subprocess.run([sys.executable, *map(str, args)], cwd=self.elsewhere,
                              env={**keep, "ROOT_USER": "discord-1", "PYTHONPATH": str(self.code), **env},
                              capture_output=True, text=True, timeout=120)

    def run_code(self, code: str, **how) -> subprocess.CompletedProcess:
        script = self.tmp / "script.py"
        script.write_text(code, encoding="utf-8")
        return self.run_python(script, **how)

    def ask(self, **how) -> dict:
        proc = self.run_code(ASK, **how)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return json.loads(proc.stdout.strip().splitlines()[-1])


PATHS = """
import json, os, fritz_utils as f, ollama
print(json.dumps({name: getattr(f, name) for name in (
    "DB_NAME", "CHAT_DB_NAME", "SCHEDULE_DB", "CHROMA_DB_PATH", "DOC_FOLDER", "WORKSPACES_ROOT", "CHROMA_COLLECTION_NAME",
    "THINKING_OLLAMA_MODEL", "FAST_OLLAMA_MODEL", "EMBEDDING_MODEL", "OLLAMA_HOST")}
    | {"ollama": str(ollama.Client()._client.base_url)}))
"""


class TestWhatIsLeftBlank(HomeCase):
    """`DB_NAME=` is one uncommented example away, and SQLite takes "" for a
    database it throws away at each close: every conversation went."""

    def paths(self, **env) -> dict:
        proc = self.run_code(PATHS, **env)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_it_is_what_it_is_when_it_is_left_out(self):
        unsaid = {"DB_NAME": "fritz.db", "CHAT_DB_NAME": "fritz.db", "SCHEDULE_DB": "fritz.db", "CHROMA_DB_PATH": "./chroma_store",
                  "DOC_FOLDER": "./input", "WORKSPACES_ROOT": "./workspaces", "CHROMA_COLLECTION_NAME": "word_docs_rag",
                  "THINKING_OLLAMA_MODEL": "gemma4-fritz", "FAST_OLLAMA_MODEL": "gemma4-fritz",
                  "EMBEDDING_MODEL": "mxbai-embed-large", "OLLAMA_HOST": "http://127.0.0.1:11434"}
        for blank in ("", "  "):
            with self.subTest(blank=blank):
                said = self.paths(**dict.fromkeys(unsaid, blank))
                self.assertEqual({name: said[name] for name in unsaid}, unsaid)
    def test_a_number_too(self):
        """It stopped him as he started, with "invalid literal for int()"."""
        numbers = re.findall(r'^([A-Z_]+): (?:int|float) = .*os\.environ\.get\("\1"', (REPO / "fritz_utils.py").read_text(encoding="utf-8"), re.M)
        self.assertGreater(len(numbers), 15)
        code = f"import json, fritz_utils as f\nprint(json.dumps({{n: getattr(f, n) for n in {numbers}}}))"
        said = []
        for blank in (None, "", " "):
            proc = self.run_code(code, **({} if blank is None else dict.fromkeys(numbers, blank)))
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            said.append(json.loads(proc.stdout.strip().splitlines()[-1]))
        self.assertEqual(said[1:], said[:1] * 2)

    def test_the_others_go_by_the_one_that_is_named(self):
        unsaid = ("CHAT_DB_NAME", "SCHEDULE_DB")
        said = self.paths(**{**dict.fromkeys(unsaid, ""), "DB_NAME": "his.db"})
        self.assertEqual((said["CHAT_DB_NAME"], said["SCHEDULE_DB"]), ("his.db", "his.db"))

    def test_ollama_is_called_where_it_can_be(self):
        """By the ollama package's own clients too, which read the name for
        themselves. The first is Windows' own for Ollama; the rest are what
        docker-compose.yml hands him, with .env's or without."""
        for host, pc, called in (("0.0.0.0", "", "http://127.0.0.1:11434"),
                                 ("http://127.0.0.1:11434", "host.docker.internal", "http://host.docker.internal:11434"),
                                 ("http://a-pc:8080", "host.docker.internal", "http://a-pc:8080")):
            with self.subTest(host=host, pc=pc):
                said = self.paths(OLLAMA_HOST=host, FRITZ_DOCKER_HOST=pc)
                self.assertEqual(said["ollama"], called)
                self.assertIn(called.removeprefix("http://").split(":")[0], said["OLLAMA_HOST"])


class TestAHome(HomeCase):
    def test_everything_he_keeps_is_in_it_wherever_he_is_started(self):
        (self.home / "config.json").write_text('{"x": "from home"}', encoding="utf-8")
        (self.elsewhere / "config.json").write_text('{"x": "from elsewhere"}', encoding="utf-8")
        said = self.ask(home=self.home)
        self.assertEqual((said["home"], said["folder"], said["cwd"]), (str(self.home),) * 3)
        self.assertEqual(said["database"], str(self.home / "fritz.db"))
        self.assertEqual(said["store"], str(self.home / "chroma_store"))
        self.assertEqual(said["legacy"], "from home")
        self.assertTrue((self.home / ".chat_cookie_secret").is_file())
        self.assertEqual([p.name for p in self.elsewhere.iterdir()], ["config.json"])

    def test_its_dotenv_is_read(self):
        (self.home / ".env").write_text("WEATHER_UNIT=celsius\nGW2_KEY_SECRET=x\n", encoding="utf-8")
        (self.code / ".env").write_text("WEATHER_UNIT=fahrenheit\n", encoding="utf-8")
        said = self.ask(home=self.home)
        self.assertEqual(said["unit"], "celsius")
        self.assertEqual(said["gw2"], [".env"], "the secret's warning looks where the settings are")

    def test_no_other_dotenv_is(self):
        """Left to look for itself, load_dotenv tries the code's folder and
        then each one above: in a person's home folder, somebody else's."""
        for folder in (self.code, self.code.parent, self.elsewhere):
            (folder / ".env").write_text("WEATHER_UNIT=celsius\n", encoding="utf-8")
        self.assertIsNone(self.ask(home=self.home)["unit"])

    def test_the_environment_wins_over_its_dotenv(self):
        (self.home / ".env").write_text("WEATHER_UNIT=celsius\n", encoding="utf-8")
        self.assertEqual(self.ask(home=self.home, WEATHER_UNIT="fahrenheit")["unit"], "fahrenheit")

    def test_one_that_isnt_there_is_refused_and_not_made(self):
        proc = self.run_code(ASK, home=self.tmp / "hmoe")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("can't be opened as a folder", proc.stderr)
        self.assertFalse((self.tmp / "hmoe").exists())
        self.assertEqual(list(self.elsewhere.iterdir()), [], "and nothing was started in its place")

    def test_a_file_is_refused(self):
        (self.tmp / "file").write_text("", encoding="utf-8")
        proc = self.run_code(ASK, home=self.tmp / "file")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("can't be opened as a folder", proc.stderr)

    def test_half_a_path_is_refused(self):
        """It would mean another folder wherever he is started from."""
        (self.elsewhere / "here").mkdir()
        proc = self.run_code(ASK, home="here")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("give the folder's whole path", proc.stderr)


class TestNoHome(HomeCase):
    """What every install so far has: nothing moves, and .env is found where
    it always was."""

    def test_he_stays_where_he_was_started(self):
        for blank in (None, "", "  "):
            with self.subTest(home=blank):
                said = self.ask(home=blank)
                self.assertIsNone(said["home"])
                self.assertEqual(said["cwd"], str(self.elsewhere))
                self.assertEqual(said["folder"], str(self.code))
                self.assertEqual(said["database"], str(self.elsewhere / "fritz.db"))

    def test_the_dotenv_beside_his_code_is_read(self):
        (self.code / ".env").write_text("WEATHER_UNIT=celsius\nGW2_KEY_SECRET=x\n", encoding="utf-8")
        said = self.ask()
        self.assertEqual((said["unit"], said["gw2"]), ("celsius", [".env"]))

    def test_a_home_in_a_dotenv_moves_nothing_and_is_said(self):
        (self.code / ".env").write_text(f"FRITZ_HOME={self.home.as_posix()}\n", encoding="utf-8")
        self.assertEqual(self.ask()["cwd"], str(self.elsewhere))
        check = "import logging, fritz_utils\nlogging.basicConfig()\nfritz_utils.validate_config(require_discord=False)"
        proc = self.run_code(check)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("FRITZ_HOME is set in a .env, where it does nothing", proc.stderr)
        proc = self.run_code(check, home=self.home)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertNotIn("FRITZ_HOME", proc.stderr)


class TestTheHostCommands(HomeCase):
    """Run in a terminal, from anywhere, they must reach the brain's own
    files: in its home, when it has one."""

    def run_command(self, script: str, *args, **how) -> subprocess.CompletedProcess:
        return self.run_python(REPO / script, *args, PYTHONPATH=str(REPO), **how)

    def test_gw2_store_looks_for_the_database_at_home(self):
        proc = self.run_command("gw2_store.py", "status", "discord-1", home=self.home)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(f"There is no database at {self.home / 'fritz.db'}", proc.stdout)

    def wizard(self, home) -> subprocess.CompletedProcess:
        """The setup wizard, as far as where it writes."""
        return self.run_code(f"""
import runpy, sys
wizard = runpy.run_path({str(REPO / "scripts/setup.py")!r})
print(wizard["ENV_PATH"])
sys.argv = ["setup.py"]
wizard["main"].__globals__["check_python"] = lambda: sys.exit("asked the first question")
wizard["main"]()
""", home=home)

    def test_the_setup_wizard_writes_the_dotenv_he_reads(self):
        for home, folder in ((self.home, self.home), (None, REPO), ("  ", REPO)):
            with self.subTest(home=home):
                proc = self.wizard(home)
                self.assertEqual(proc.stdout.splitlines()[0], str(folder / ".env"), proc.stderr[-2000:])
                self.assertIn("asked the first question", proc.stderr)

    def test_the_setup_wizard_refuses_a_home_he_would(self):
        """Before it asks for anything: the write comes last."""
        (self.elsewhere / "here").mkdir()
        for home in (self.tmp / "hmoe", "here"):
            with self.subTest(home=home):
                proc = self.wizard(home)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn("make that folder first", proc.stdout + proc.stderr)
                self.assertNotIn("asked the first question", proc.stderr)

    def test_merge_identity_keeps_its_backup_out_of_home(self):
        inside = self.home / "copy"
        proc = self.run_command("merge_identity.py", "desktop-a", "--apply", "--backup", inside, home=self.home)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("is inside Fritz's folder", proc.stdout + proc.stderr)
        self.assertFalse(inside.exists())


class TestHearing(HomeCase):
    """FRITZ_HEARING: where the desktop app has put what he hears with."""

    def hears(self, **env) -> dict:
        proc = self.run_code(HEARING, home=self.home, **{"WHISPER_MODEL": "", "FRITZ_HEARING": "", **env})
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_its_packages_come_after_his_own_and_its_model_is_small(self):
        hearing = self.home / "hearing"
        for folder, name in ((hearing / "lib", "only_in_hearing"), (hearing / "lib", "in_both"), (self.code, "in_both")):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.py").write_text(f"whose = {folder.name!r}", encoding="utf-8")
        model = str(hearing / "model")
        self.assertEqual(self.hears(), {"model": "small", "ears": None, "both": "code"})
        self.assertEqual(self.hears(FRITZ_HEARING=str(hearing)), {"model": model, "ears": "lib", "both": "code"})
        # Named by the settings he brought along, small is the one that is here.
        self.assertEqual(self.hears(FRITZ_HEARING=str(hearing), WHISPER_MODEL="small")["model"], model)
        self.assertEqual(self.hears(FRITZ_HEARING=str(hearing), WHISPER_MODEL="medium")["model"], "medium")


if __name__ == "__main__":
    unittest.main()
