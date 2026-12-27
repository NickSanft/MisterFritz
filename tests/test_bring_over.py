"""bring_over.py: what a brain run from a folder knows, copied for the one the
desktop app runs (plan 19, I7)."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dotenv import dotenv_values

import bring_over
import setup_steps
from setup_steps import Failed

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from test_docs_match_the_code import _settings_the_code_reads  # noqa: E402

# What makes Windows take a path however long.
LONG = "\\\\?\\" if os.name == "nt" else ""
DESK, OWNER = "desktop-ab12", "discord-100000000000000001"


def _database(path: Path, *script: str) -> None:
    conn = sqlite3.connect(path)
    with conn:
        for statement in script:
            conn.execute(statement)
    conn.close()


def _rows(path: Path, query: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(query).fetchall()
    finally:
        conn.close()


class BrainCase(unittest.TestCase):
    """A folder a brain was run from, and the app's own beside it."""

    def setUp(self):
        self.tmp = Path(os.path.realpath(tempfile.mkdtemp(prefix="bring-")))
        self.addCleanup(shutil.rmtree, LONG + str(self.tmp), ignore_errors=True)
        self.folder, self.home = self.tmp / "MisterFritz", self.tmp / "app" / "brain"
        self.into = self.home / "bring.new"
        self.folder.mkdir()
        self.home.mkdir(parents=True)

    def settings(self, *lines: str) -> None:
        (self.folder / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def furnish(self, *threads: str, env: tuple[str, ...] = (f"ROOT_USER={OWNER}",)) -> None:
        """All he keeps, where he keeps it by himself."""
        for of_before in ("fritz.db", "chroma_store/chroma.sqlite3"):
            (self.folder / of_before).unlink(missing_ok=True)
        self.settings(*env)
        _database(self.folder / "fritz.db", "CREATE TABLE checkpoints (thread_id TEXT, n INT)",
                  *(f"INSERT INTO checkpoints VALUES ('{t}', {n})" for t in threads or (OWNER,) for n in (1, 2)),
                  "CREATE TABLE workspaces (user_id TEXT PRIMARY KEY, path TEXT)",
                  f"INSERT INTO workspaces VALUES ('a', '{self.folder / 'workspaces' / 'a'}')",
                  f"INSERT INTO workspaces VALUES ('b', '{self.tmp / 'elsewhere'}')")
        for name, holds in {"chroma_store/one-segment/data.bin": b"vectors", "chroma_store/brain.lock": b"",
                            "chroma_store/indexed_files.txt": b"{}", "input/deep/paper.txt": b"a paper",
                            "input/letter.txt": b"a letter", "workspaces/a/notes.md": b"notes", "audit.log": b"new",
                            "audit.log.1": b"old", "audit.log.bak": b"not his", "output/picture.png": b"png",
                            "mister_fritz.py": b"code", "chat.db": b"not a database of his"}.items():
            (self.folder / name).parent.mkdir(parents=True, exist_ok=True)
            (self.folder / name).write_bytes(holds)
        _database(self.folder / "chroma_store" / "chroma.sqlite3", "CREATE TABLE embeddings (id)",
                  "INSERT INTO embeddings VALUES (7)")
        os.utime(self.folder / "input" / "letter.txt", (1_700_000_000, 1_700_000_000))

    def look(self) -> dict:
        return bring_over.look({"folder": str(self.folder), "home": str(self.home)})

    def bring(self, say=lambda progress: None, **more) -> dict:
        return bring_over.bring({"folder": str(self.folder), "home": str(self.home), "into": str(self.into),
                                 "desk": DESK, **more}, say)

    def refused(self, act, why: str) -> str:
        with self.assertRaises(Failed) as caught:
            act()
        self.assertEqual(caught.exception.why, why, caught.exception.say)
        return caught.exception.say

    def brought(self) -> dict[str, bytes]:
        return {p.relative_to(self.into).as_posix(): p.read_bytes() for p in self.into.rglob("*") if p.is_file()}

    def env(self) -> dict:
        return dict(dotenv_values(self.into / ".env"))

    def tearDown(self):
        for at in (self.folder, self.tmp / "away"):
            bring_over.brain_lock.release_for_tests(str(at / "chroma_store"))


class TestWhatIsThere(BrainCase):
    def test_a_look_says_what_there_is(self):
        self.furnish(OWNER, OWNER + "#42", "web-guest",
                     env=("WHISPER_DEVICE=cuda", "WHISPER_COMPUTE_TYPE=float16", "COMPANION_BIND=127.0.0.1", "VOICE_ENGINE=Kokoro", "FFMPEG_PATH=",
                          "WHISPER_MODEL=Small",
                          "TELEGRAM_BOT_TOKEN=1:x"))
        found = self.look()
        files = [p for p in self.folder.rglob("*") if p.name not in
                 ("brain.lock", "audit.log.bak", "picture.png", "mister_fritz.py", "chat.db", ".env")]
        self.assertEqual(found.pop("bytes"), sum(p.stat().st_size for p in files if p.is_file()))
        self.assertAlmostEqual(found.pop("used"), (self.folder / "fritz.db").stat().st_mtime, delta=1)
        self.assertEqual(found, {"folder": str(self.folder), "running": False, "conversations": 3, "documents": 2,
                                 "missed": ["He hears with the processor.", "He isn't on Telegram."]})

    def test_a_folder_that_isnt_his(self):
        for folder in (None, "", ".", str(self.tmp / "nowhere")):
            with self.subTest(folder):
                self.assertEqual(self.refused(lambda f=folder: bring_over.look({"folder": f}), "not_his"),
                                 "That isn't a folder on this PC.")
        # Somebody else's settings, and somebody else's database.
        self.settings("SECRET=x")
        self.assertIn("fritz.db", self.refused(self.look, "not_his"))
        _database(self.folder / "fritz.db", "CREATE TABLE t (x)")
        self.refused(self.look, "not_his")
        (self.folder / "fritz.db").write_bytes(b"not a database at all")
        self.refused(self.look, "not_his")

    def test_a_folder_with_his_database_alone(self):
        """As docker-compose's data folder: the rest of him is elsewhere."""
        self.furnish()
        shutil.rmtree(self.folder / "chroma_store")
        self.assertIn("chroma_store", self.refused(self.look, "not_whole"))

    def test_what_is_set_in_windows_is_said_by_name(self):
        self.furnish()
        given = {"folder": str(self.folder), "pc": ["Path", "Gw2_Key_Secret", "OLLAMA_HOST", "DISCORD_BOT_TOKEN", "DB_NAME"]}
        self.assertEqual(bring_over.look(given)["missed"],
                         ["He isn't told what is set in Windows itself: DISCORD_BOT_TOKEN, GW2_KEY_SECRET."])

    def test_the_folder_he_has_now_is_no_other(self):
        self.folder = self.home
        self.furnish()
        self.refused(self.look, "himself")
        self.folder = self.home / "backups"
        self.folder.mkdir()
        self.furnish()
        self.refused(self.look, "himself")

    def test_his_conversations_or_schedules_alone_are_his_too(self):
        for name, table in (("CHAT_DB_NAME", "checkpoints"), ("SCHEDULE_DB", "schedules")):
            with self.subTest(name):
                self.settings(f"{name}=its.db")
                (self.folder / "chroma_store").mkdir(exist_ok=True)
                (self.folder / "its.db").unlink(missing_ok=True)
                _database(self.folder / "its.db", f"CREATE TABLE {table} (thread_id TEXT)")
                self.assertEqual(self.look()["conversations"], 0)

    def test_settings_that_cant_be_read(self):
        self.furnish()
        (self.folder / ".env").write_bytes(b"ROOT_USER=\xff\xfe\n")
        self.refused(self.look, "unreadable")


class TestBringing(BrainCase):
    def test_all_he_keeps_is_copied_and_nothing_there_is_changed(self):
        self.furnish()
        (self.folder / "input" / "deep" / "old.sqlite3").write_bytes(b"not one at all")
        before = {p: p.read_bytes() for p in self.folder.rglob("*") if p.is_file() and p.name != "brain.lock"}
        told: list[dict] = []
        with patch.object(bring_over, "_PIECE", 64), patch.object(bring_over.os, "fsync", wraps=os.fsync) as synced:
            self.assertEqual(self.bring(told.append), {"link_desk": True})
        self.assertEqual(synced.call_count, len(self.brought()), "each on the disk before it counts")
        got = self.brought()
        # What only looks like a database, in his documents, is a document.
        self.assertEqual(got["input/deep/old.sqlite3"], b"not one at all")
        self.assertEqual(sorted(got), [".env", "audit.log", "audit.log.1", "chroma_store/chroma.sqlite3",
                                       "chroma_store/indexed_files.txt", "chroma_store/one-segment/data.bin", "fritz.db",
                                       "input/deep/old.sqlite3", "input/deep/paper.txt", "input/letter.txt", "workspaces/a/notes.md"])
        for name in ("audit.log", "audit.log.1", "chroma_store/one-segment/data.bin", "input/deep/paper.txt"):
            self.assertEqual(got[name], (self.folder / name).read_bytes())
        self.assertEqual(_rows(self.into / "fritz.db", "SELECT COUNT(*) FROM checkpoints"), [(2,)])
        self.assertEqual(_rows(self.into / "chroma_store" / "chroma.sqlite3", "SELECT id FROM embeddings"), [(7,)])
        # By its time his index tells whether a document has changed.
        self.assertEqual((self.into / "input" / "letter.txt").stat().st_mtime, 1_700_000_000)
        self.assertEqual({p: p.read_bytes() for p in self.folder.rglob("*") if p.is_file() and p.name != "brain.lock"},
                         before)
        total = self.look()["bytes"]
        self.assertEqual(told[0], {"done": 0, "total": total})
        self.assertEqual(told[-1], {"done": total, "total": total})
        self.assertEqual([t["done"] for t in told], sorted(t["done"] for t in told))
        self.assertEqual(len(told), 101, "each hundredth once")

    def test_a_workspace_is_registered_where_it_is_now(self):
        self.furnish()
        self.bring()
        self.assertEqual(_rows(self.into / "fritz.db", "SELECT user_id, path FROM workspaces ORDER BY user_id"),
                         [("a", str(self.home / "workspaces" / "a")), ("b", str(self.tmp / "elsewhere"))])

    def test_what_a_killed_brain_left_in_the_log_comes_too(self):
        """Of his database, and of his memories'."""
        self.furnish()
        _database(self.folder / "chroma_store" / "chroma.sqlite3", "CREATE TABLE checkpoints (thread_id, n)")
        code = ("import os, sqlite3, sys; c = sqlite3.connect(sys.argv[1]); c.execute('pragma journal_mode=wal'); "
                "c.execute('pragma wal_autocheckpoint=0'); c.execute(\"insert into checkpoints values ('late', 1)\"); "
                "c.commit(); os._exit(0)")
        for db in ("fritz.db", "chroma_store/chroma.sqlite3"):
            subprocess.run([sys.executable, "-c", code, str(self.folder / db)], check=True)
        log = self.folder / "fritz.db-wal"
        self.assertGreater(log.stat().st_size, 0)
        kept = log.read_bytes()
        self.assertEqual(self.look()["conversations"], 2)
        told: list[int] = []
        with patch.object(bring_over, "_PIECE", 64):
            self.bring(lambda progress: told.append(progress["done"]))
        self.assertEqual(told, sorted(told))
        self.assertEqual(sorted(p.name for p in self.into.rglob("*") if ".db" in p.name or ".sqlite3" in p.name),
                         ["chroma.sqlite3", "fritz.db"])
        self.assertEqual(_rows(self.into / "chroma_store" / "chroma.sqlite3", "SELECT * FROM checkpoints"), [("late", 1)])
        self.assertEqual(_rows(self.into / "fritz.db", "SELECT COUNT(*) FROM checkpoints"), [(3,)])
        self.assertEqual(log.read_bytes(), kept)

    def test_what_a_killed_brain_hadnt_done_writing_is_undone(self):
        self.furnish()
        db = self.folder / "fritz.db"
        _database(db, *(f"INSERT INTO checkpoints VALUES ('{n:03000}', 1)" for n in range(100)))
        query = "SELECT COUNT(*), MAX(n) FROM checkpoints"
        before = _rows(db, query)
        code = ("import os, sqlite3, sys; c = sqlite3.connect(sys.argv[1], isolation_level=None); c.execute('pragma cache_size=1'); "
                "c.execute('begin'); c.execute('update checkpoints set n = 99'); os._exit(0)")
        subprocess.run([sys.executable, "-c", code, str(db)], check=True)
        shutil.copy(db, self.tmp / "alone.db")
        self.assertNotEqual(_rows(self.tmp / "alone.db", query), before, "half of it is in the file")
        self.bring()
        self.assertEqual(_rows(self.into / "fritz.db", query), before)

    def test_not_while_he_runs_from_there(self):
        """The lock is another process's, as a brain's is; and once it is
        ours, no brain starts there until the step is over."""
        self.furnish()
        store = str(self.folder / "chroma_store")
        code = "import sys, brain_lock; brain_lock.hold('main_discord.py', sys.argv[1]); print('on', flush=True); sys.stdin.read()"
        env = {**os.environ, "PYTHONPATH": str(REPO)}
        with subprocess.Popen([sys.executable, "-c", code, store], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as brain:
            self.assertEqual(brain.stdout.readline().strip(), b"on")
            self.assertTrue(self.look()["running"])
            self.refused(self.bring, "running")
            self.assertFalse(self.into.exists())
        self.bring()
        second = subprocess.run([sys.executable, "-c", code, store], stdin=subprocess.DEVNULL, capture_output=True, env=env)
        self.assertIn(b"BrainBusy", second.stderr)

    def test_his_things_elsewhere_come_too_and_his_documents_there_stay(self):
        self.furnish()
        away = self.tmp / "away"
        (away / "papers").mkdir(parents=True)
        (away / "papers" / "one.txt").write_text("x")
        for name in ("fritz.db", "chroma_store", "workspaces", "audit.log"):
            (self.folder / name).rename(away / name)
        _database(away / "talk.sqlite", "CREATE TABLE checkpoints (thread_id TEXT)", "INSERT INTO checkpoints VALUES ('x')")
        _database(away / "when.db", "CREATE TABLE schedules (id)", "INSERT INTO schedules VALUES (5)")
        self.settings(f"DB_NAME={away / 'fritz.db'}", "CHAT_DB_NAME=../away/talk.sqlite", f"SCHEDULE_DB={away / 'when.db'}",
                      "CHROMA_DB_PATH=../away/chroma_store", f"WORKSPACES_ROOT={away / 'workspaces'}",
                      "AUDIT_LOG_PATH=../away/audit.log", f"DOC_FOLDER={away / 'papers'}")
        self.assertEqual((self.look()["conversations"], self.look()["documents"]), (1, 0))
        self.bring()
        self.assertEqual(sorted(self.brought()), [".env", "audit.log", "chat.db", "chroma_store/chroma.sqlite3",
                                                  "chroma_store/indexed_files.txt", "chroma_store/one-segment/data.bin",
                                                  "fritz.db", "schedules.db", "workspaces/a/notes.md"])
        self.assertEqual(_rows(self.into / "chat.db", "SELECT * FROM checkpoints"), [("x",)])
        self.assertEqual(_rows(self.into / "schedules.db", "SELECT * FROM schedules"), [(5,)])
        env = self.env()
        self.assertEqual((env["CHAT_DB_NAME"], env["SCHEDULE_DB"], env["DOC_FOLDER"]),
                         ("chat.db", "schedules.db", str(away / "papers")))
        self.assertFalse({"DB_NAME", "CHROMA_DB_PATH", "WORKSPACES_ROOT", "AUDIT_LOG_PATH"} & set(env))

    def test_one_database_by_another_name_holds_it_all(self):
        # Blank is left out, as he has it himself (fritz_utils).
        self.furnish(env=("DB_NAME=his.db", "CHAT_DB_NAME=", "SCHEDULE_DB=' '", "CHROMA_DB_PATH=", "DOC_FOLDER"))
        (self.folder / "fritz.db").rename(self.folder / "his.db")
        self.assertEqual(self.look()["conversations"], 1)
        self.bring()
        self.assertEqual(_rows(self.into / "fritz.db", "SELECT COUNT(*) FROM checkpoints"), [(2,)])
        self.assertFalse({"chat.db", "schedules.db", "his.db"} & set(self.brought()))
        self.assertFalse({"DB_NAME", "CHAT_DB_NAME", "SCHEDULE_DB", "DOC_FOLDER"} & set(self.env()))

    def test_where_his_documents_are_said_to_be(self):
        """His index has each by the path as his settings say it: the same
        words keep it good."""
        self.furnish()
        for said, kept, documents in (("./input", "./input", 2), ("input", "input", 2), (None, None, 2),
                                      (str(self.folder / "input"), None, 2), ("input/deep", None, 1),
                                      (".", str(self.folder), 0), ("../papers", str(self.tmp / "papers"), 0)):
            with self.subTest(said):
                self.settings(*([f"DOC_FOLDER={said}"] if said else []))
                self.assertEqual(self.look()["documents"], documents)
                self.bring()
                self.assertEqual(self.env().get("DOC_FOLDER"), kept)
                self.assertEqual(sum(1 for name in self.brought() if name.startswith("input/")), documents)
                shutil.rmtree(self.into)

    @unittest.skipUnless(os.name == "nt", "junctions are Windows'")
    def test_a_link_to_somewhere_else_is_left_and_a_long_path_isnt(self):
        self.furnish()
        (self.tmp / "elsewhere").mkdir()
        (self.tmp / "elsewhere" / "theirs.txt").write_text("x")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(self.folder / "input" / "link"), str(self.tmp / "elsewhere")],
                       check=True, capture_output=True)
        deep = LONG + str(self.folder / "workspaces" / "a" / ("d" * 120) / ("e" * 120))
        os.makedirs(deep)
        Path(deep, "far.txt").write_text("far")
        self.bring()
        self.assertFalse((self.into / "input" / "link").exists())
        there = LONG + str(self.into / "workspaces" / "a" / ("d" * 120) / ("e" * 120) / "far.txt")
        self.assertEqual(Path(there).read_text(), "far")

    def test_there_has_to_be_room(self):
        self.furnish()
        needs = self.look()["bytes"] + bring_over.SPARE
        usage = type("Usage", (), {"free": needs - 1})
        with patch.object(bring_over.shutil, "disk_usage", return_value=usage) as asked:
            self.assertIn("0.2 GB free", self.refused(self.bring, "no_room"))
            asked.assert_called_once_with(self.home)
            self.assertFalse(self.into.exists())
            usage.free = needs
            self.bring()

    def test_a_file_that_cant_be_copied_is_named(self):
        self.furnish()
        with patch.object(bring_over.shutil, "copystat", side_effect=PermissionError(13, "Permission denied", "letter.txt")):
            self.assertEqual(self.refused(self.bring, "copy"),
                             "letter.txt couldn't be copied: Permission denied. Nothing has changed here.")

    def test_a_damaged_database_is_not_brought(self):
        self.furnish()
        store = self.folder / "chroma_store" / "chroma.sqlite3"
        _database(store, "CREATE TABLE more (x)", "CREATE INDEX i ON more (x)",
                  *(f"INSERT INTO more VALUES ('{n:0500}')" for n in range(100)))
        holds = bytearray(store.read_bytes())
        for at in range(len(holds) // 4096 // 2, len(holds) // 4096):
            holds[at * 4096:at * 4096 + 100] = b"\xff" * 100
        store.write_bytes(holds)
        said = self.refused(self.bring, "copy")
        self.assertIn(f"{store} couldn't be copied: ", said)


class TestHisSettings(BrainCase):
    def test_every_setting_the_code_reads_is_decided_on(self):
        kinds = (bring_over.BROUGHT, bring_over.HIS_PLACES, bring_over.LEFT_BEHIND)
        # AUTO_DOWNLOAD_NLTK and ANONYMIZED_TELEMETRY are read by what he
        # uses.
        read = set(_settings_the_code_reads()) | {"AUTO_DOWNLOAD_NLTK", "ANONYMIZED_TELEMETRY"}
        self.assertEqual(set().union(*kinds), read)
        self.assertEqual(sum(map(len, kinds)), len(read), "each in one")

    def test_they_go_over_by_name_and_are_read_back_as_they_were(self):
        odd = {"DOC_STORAGE_DESCRIPTION": "the house's # papers, \"old\" and 'new'", "ADMIN_USERS": " a , b ",
               "WEATHER_PLACE": r"C:\tools\new", "WHISPER_INITIAL_PROMPT": "one\ntwo", "WEATHER_LATITUDE": "",
               "WEATHER_UNIT": "celsius", "CHAT_PASSWORD": "p@ss w'ord"}
        double = {name: value.replace("\\", "\\\\").replace('"', '\\"') for name, value in odd.items()}
        self.furnish(env=("# DISCORD_BOT_TOKEN=an-old-one", "export ROOT_USER=web-owner", "DISCORD_BOT_TOKEN=the-token",
                          "COMPANION_TOKEN=theirs", "ADMIN_PANEL_PASSWORD=theirs", "PYTHONPATH=x", "LANGSMITH_API_KEY=x",
                          "FRITZ_HOME=x", *(f'{name}="{value}"' for name, value in double.items())))
        self.bring()
        self.assertEqual(self.env(), {**odd, "ROOT_USER": "web-owner", "THINKING_OLLAMA_MODEL": "gpt-oss",
                                      "FAST_OLLAMA_MODEL": "llama3.2"})
        text = (self.into / ".env").read_bytes().decode()
        for secret in ("the-token", "an-old-one", "theirs"):
            self.assertNotIn(secret, text)
        # As plainly as it can be: the app's pages read some of it too.
        self.assertIn("\r\nWEATHER_UNIT=celsius\r\n", text)
        self.assertIn("\r\nWEATHER_PLACE=C:\\tools\\new\r\n", text)
        self.assertNotIn("\n", text.replace("\r\n", "").replace("one\ntwo", ""))

    def test_one_that_cant_be_written_is_left(self):
        self.assertIsNone(bring_over._line("CHAT_PASSWORD", "a${HOME}b"))

    def test_what_he_thinks_with_is_said_as_his_own_code_has_it(self):
        """Where his settings don't say: as the fritz_utils.py in his folder
        does. Since plan 18's M9, that is Gemma 4."""
        shutil.copy(REPO / "fritz_utils.py", self.folder / "fritz_utils.py")
        self.furnish()
        self.bring()
        self.assertEqual((self.env()["THINKING_OLLAMA_MODEL"], self.env()["FAST_OLLAMA_MODEL"]),
                         ("gemma4-fritz", "gemma4-fritz"))

    def test_without_his_code_it_is_as_an_older_brain_had_it(self):
        """gpt-oss and llama3.2, as fritz_utils.py had them before Gemma 4."""
        (self.folder / "fritz_utils.py").write_bytes(b"\xff not his")
        self.furnish(env=("THINKING_OLLAMA_MODEL=llama3.2",))
        self.bring()
        self.assertEqual((self.env()["THINKING_OLLAMA_MODEL"], self.env()["FAST_OLLAMA_MODEL"]), ("llama3.2", "llama3.2"))

    def test_the_llava_setup_wrote_down_stays_behind_and_another_doesnt(self):
        """Named, it would be asked in place of a Gemma 4 that sees."""
        for named, came in (("llava", None), ("qwen3-vl", "qwen3-vl"), ("gemma4-fritz", "gemma4-fritz")):
            with self.subTest(named=named):
                shutil.rmtree(self.into, ignore_errors=True)
                self.furnish(env=(f"VISION_MODEL={named}",))
                self.bring()
                self.assertEqual(self.env().get("VISION_MODEL"), came)

    def test_the_older_config_file_is_read_where_the_settings_dont_say(self):
        self.furnish(env=("DOC_STORAGE_DESCRIPTION=mine",))
        older = {"root_user": OWNER, "doc_storage_description": "older", "discord_bot_token": "the-token",
                 "telegram_bot_token": "the-token"}
        (self.folder / "config.json").write_text(json.dumps(older))
        self.assertEqual(self.look()["missed"], ["He isn't on Telegram."])
        self.assertEqual(self.bring(), {"link_desk": True})
        self.assertEqual((self.env()["ROOT_USER"], self.env()["DOC_STORAGE_DESCRIPTION"]), (OWNER, "mine"))
        self.assertNotIn(b"the-token", b"".join(self.brought().values()))
        for broken in ("[1", "[1]", '{"root_user": 5}'):
            (self.folder / "config.json").write_text(broken)
            shutil.rmtree(self.into)
            self.bring()
            self.assertEqual(self.env()["ROOT_USER"], DESK)

    def test_what_he_reaches_google_with_is_still_found(self):
        """Read as google_mcp.py reads both."""
        self.furnish()
        away = str(self.tmp / "google")
        with patch.dict(os.environ, {"AWAY": away}):
            for given, want in (("keys", self.folder / "keys"), ("../keys", self.folder / ".." / "keys"), (away, away),
                                ("$AWAY/keys", "$AWAY/keys"), ("~/keys", "~/keys")):
                with self.subTest(given):
                    self.settings(f"GOOGLE_MCP_CREDENTIALS_DIR={given}", f"GOOGLE_MCP_COMMAND={given}")
                    self.bring()
                    self.assertEqual(self.env()["GOOGLE_MCP_CREDENTIALS_DIR"], str(want))
                    self.assertEqual(self.env()["GOOGLE_MCP_COMMAND"], "keys" if given == "keys" else str(want))
                    shutil.rmtree(self.into)

    def test_his_sign_in_comes_with_his_client(self):
        """Settings naming no token folder: the one he kept them in there,
        named, as the desk gives a brain without one a folder of its own."""
        self.furnish()
        appdata = str(self.tmp / "roaming")
        with patch.dict(os.environ, {"APPDATA": appdata}):
            for lines, want in (
                ((f"ROOT_USER={OWNER}",), None),
                (("GOOGLE_MCP_ENABLED=true", "GOOGLE_USER_EMAIL=owner@example.com"), None),
                (("GOOGLE_OAUTH_CLIENT_ID=",), None),
                (("GOOGLE_OAUTH_CLIENT_ID=1-x.apps.googleusercontent.com",),
                 os.path.join(appdata, "com.divora.fritz", "google")),
            ):
                with self.subTest(lines):
                    self.settings(*lines)
                    self.bring()
                    self.assertEqual(self.env().get("GOOGLE_MCP_CREDENTIALS_DIR"), want)
                    shutil.rmtree(self.into)
            # From a folder a desk ran: its own.
            (self.folder / "google-tokens").mkdir()
            self.settings("GOOGLE_OAUTH_CLIENT_ID=1-x.apps.googleusercontent.com")
            self.bring()
            self.assertEqual(self.env().get("GOOGLE_MCP_CREDENTIALS_DIR"), str(self.folder / "google-tokens"))

    def test_the_token_folder_there_is_his_own_default(self):
        """As fritz_utils.py has it, for a brain whose settings name none."""
        home = self.tmp / "no-settings"
        home.mkdir()
        for appdata in (str(self.tmp / "roaming"), ""):
            with self.subTest(appdata=appdata):
                env = {k: v for k, v in os.environ.items()
                       if k.upper() not in ("GOOGLE_MCP_CREDENTIALS_DIR", "FRITZ_GOOGLE_TOKENS", "APPDATA")}
                env |= {"FRITZ_HOME": str(home), **({"APPDATA": appdata} if appdata else {})}
                said = subprocess.run(
                    [sys.executable, "-c", "import fritz_utils; print(fritz_utils.GOOGLE_MCP_CREDENTIALS_DIR)"],
                    cwd=Path(bring_over.__file__).parent, env=env, capture_output=True, text=True, timeout=120,
                    check=True).stdout.strip()
                with patch.dict(os.environ, env, clear=True):
                    self.assertEqual(bring_over._tokens_there(), said)

    def test_whose_this_desk_is(self):
        """Linked to his owner, unless he knew it by itself, or there is no
        owner it could be."""
        import fritz_utils
        self.assertEqual(set(bring_over.PLATFORMS), fritz_utils.KNOWN_PLATFORMS)
        for owner, threads, linked in (
            (OWNER, [OWNER], True), ("web-owner", [OWNER], True), ("", [OWNER], False), ("Nick", [OWNER], False),
            ("nobody-x", [OWNER], False), (DESK, [OWNER], False), (OWNER, [DESK], False), (OWNER, [DESK + "#7"], False),
            (OWNER, [DESK + "9"], True),
        ):
            with self.subTest(owner=owner, threads=threads):
                self.furnish(*threads, env=(f"ROOT_USER={owner}",))
                self.assertEqual(self.bring(), {"link_desk": linked})
                self.assertEqual(self.env()["ROOT_USER"], owner or DESK)
                shutil.rmtree(self.into)


class TestAsAProgram(BrainCase):
    """As the app runs it: its JSON in, JSON lines out."""

    def run_step(self, step: str, given: dict) -> list[dict]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("FRITZ")}
        done = subprocess.run([sys.executable, str(REPO / "bring_over.py"), step], input=json.dumps(given).encode(),
                              capture_output=True, env=env, cwd=self.tmp, timeout=60)
        self.assertEqual(done.stderr, b"")
        said = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(done.returncode, 0 if said[-1]["event"] == "done" else 1)
        return said

    def test_both_steps_and_a_refusal(self):
        self.furnish()
        given = {"folder": str(self.folder), "home": str(self.home), "into": str(self.into), "desk": DESK}
        [found] = self.run_step("look", given)
        self.assertEqual((found["event"], found["conversations"]), ("done", 1))
        *on_the_way, end = self.run_step("bring", given)
        self.assertEqual({s["event"] for s in on_the_way}, {"progress"})
        self.assertEqual(end, {"event": "done", "link_desk": True})
        [no] = self.run_step("look", {"folder": str(self.tmp / "app")})
        self.assertEqual((no["event"], no["why"]), ("failed", "not_his"))

    def test_no_such_step(self):
        done = subprocess.run([sys.executable, str(REPO / "bring_over.py"), "ollama"], capture_output=True)
        self.assertEqual((done.returncode, done.stdout), (2, b""))
        self.assertIn(b"usage: python bring_over.py look|bring ", done.stderr)


if __name__ == "__main__":
    unittest.main()
