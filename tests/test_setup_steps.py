"""setup_steps.py: what setting Fritz up takes (plans/19-one-installer.md, I2).

Against an Ollama and a Discord of the test's own on loopback, answering as
the real ones do: the module is little but what it sends and how it reads what
comes back. The last class runs it as the desktop app will, a process.
"""
import contextlib
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import setup_steps

REPO = Path(__file__).resolve().parents[1]
TOKEN = "a-placeholder.that-is.no-token"


BROKEN = "broken"        # a model Ollama lists and can't read
QUITS = "quits"          # one it is asked about as it quits


class _Handler(http.server.BaseHTTPRequestHandler):
    def _read(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")

    def _send(self, status, body, **headers):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", "Content-Length": str(len(raw)), **headers}.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class _Ollama(_Handler):
    """Ollama's API, as 0.40 has it. `models` maps a full name to its
    parameters; `pulls` gives a base's stream, a list of objects or one
    (status, body)."""

    def do_GET(self):
        self.server.asked.append((self.path, None))
        if self.server.instead:
            self._send(*self.server.instead)
        elif self.path == "/api/version":
            self._send(200, {"version": "0.40.22"})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": n, "model": n, "size": 1} for n in self.server.models]})
        else:
            self._send(404, b"404 page not found")

    def do_POST(self):
        asked = self._read()
        self.server.asked.append((self.path, asked))
        name = setup_steps._tagged(asked["model"])
        models = self.server.models
        if self.path == "/api/show":
            if models.get(name) == QUITS:
                self.close_connection = True
            elif models.get(name) == BROKEN:
                self._send(500, {"error": "open C:\\models\\blobs: The system cannot find the file specified."})
            elif name in models:
                self._send(200, {"parameters": models[name], "details": {}, "modelfile":
                                 "# To build a new Modelfile based on this, replace FROM with:\n"
                                 f"# FROM {name}\n\nFROM {self.server.folder}{os.sep}sha256-{'a' * 64}\nTEMPLATE x\n"})
            else:
                self._send(404, {"error": f"model '{name}' not found"})
        elif self.path == "/api/pull":
            script = self.server.pulls.get(asked["model"], [{"status": "pulling manifest"}, {"status": "success"}])
            if isinstance(script, tuple):
                return self._send(*script)
            # Listed before it is said: the next request may come at once.
            if script[-1] == {"status": "success"} and (name not in models or models[name] == BROKEN):
                models[name] = 'stop                           "<|eot_id|>"'
            self._stream(script)
        elif self.path == "/api/create":
            if models.get(setup_steps._tagged(asked["from"]), BROKEN) == BROKEN:
                return self._send(404, {"error": "model not found"})
            context = asked["parameters"]["num_ctx"]
            models[name] = f'num_ctx                        {context}\nstop                           "<|eot_id|>"'
            self._stream([{"status": "using existing layer sha256:a"}, {"status": "success"}])

    def _stream(self, script):
        """Newline-ended JSON with no length: its end is the connection's."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for said in script:
            if callable(said):
                said()
                continue
            self.wfile.write(json.dumps(said).encode() + b"\n")
            self.wfile.flush()


@contextlib.contextmanager
def _serving(handler, **state):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.asked = []
    for name, value in state.items():
        setattr(server, name, value)
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    # It looks this often whether it is to stop: twice a second, unless it is
    # told, which was most of what this file took.
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _ollama(models=None, pulls=None, instead=None, folder="/no/such/models/blobs"):
    """`folder`: where it says it keeps its models."""
    return _serving(_Ollama, models=dict(models or {}), pulls=dict(pulls or {}), instead=instead, folder=folder)


def _nobody() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


OURS = "num_ctx                        32768"
ALL_READY = {"gemma4:12b": "", "gemma4-fritz:latest": OURS, "gpt-oss:20b": "", "gpt-oss:latest": OURS, "llama3.2:latest": OURS, "llava:latest": OURS,
             "mxbai-embed-large:latest": "num_ctx                        512"}


class StepCase(unittest.TestCase):
    def fails(self, why: str, step, *args, **kwargs) -> str:
        """The sentence it fails with."""
        with self.assertRaises(setup_steps.Failed) as failed:
            step(*args, **kwargs)
        self.assertEqual(failed.exception.why, why, failed.exception.say)
        self.assertTrue(failed.exception.say)
        return failed.exception.say


class TestHisModels(unittest.TestCase):
    def test_they_are_the_modelfiles(self):
        """README's way by hand and this one make the same models."""
        for name, file in (("gemma4-fritz", "gemma4-12b"), ("gpt-oss", "gpt-oss-20b"), ("llama3.2", "llama3.2"),
                           ("llava", "llava")):
            text = (REPO / "modelfiles" / f"{file}-modelfile.txt").read_text(encoding="utf-8")
            said = dict(line.split(None, 1) for line in text.splitlines() if line and not line.startswith("#"))
            model = setup_steps.MODELS[name]
            self.assertEqual(said, {"FROM": model.base, "PARAMETER": f"num_ctx {model.context}"})

    # What each of them is where the settings name none.
    UNSAID = re.compile(r'^\w+_MODEL = os\.environ\.get\("\w+_MODEL", "([^"]+)"\)\.strip\(\) or "\1"', re.M)

    def test_they_are_the_ones_he_uses_unless_told_otherwise(self):
        source = (REPO / "fritz_utils.py").read_text(encoding="utf-8")
        self.assertEqual(self.UNSAID.findall(source), ["gemma4-fritz", "gemma4-fritz", "mxbai-embed-large"])

    def test_each_is_one_he_can_be_given(self):
        """By default, or by a choice in the desktop app's setup (setup.rs's
        Mind, as the fixture holds it), or as his eyes."""
        used = self.UNSAID.findall((REPO / "fritz_utils.py").read_text(encoding="utf-8"))
        fixture = json.loads((REPO / "desktop/src/avatar/wire.fixture.json").read_text(encoding="utf-8"))
        chosen = {name for names in fixture["setupNeeds"].values() for name in names}
        self.assertEqual({*used, *chosen, setup_steps.EYES}, set(setup_steps.MODELS))

    def test_he_sees_with_what_he_thinks_with_where_that_can(self):
        for thinking, eyes in (("gemma4-fritz", "gemma4-fritz"), ("gemma4:12b", "gemma4:12b"),
                               ("someone/Gemma4-coder:latest", "someone/Gemma4-coder:latest"),
                               ("gpt-oss", "llava"), ("llama3.2", "llava"), ("gemma3:12b", "llava"),
                               ("gemma4/other", "llava"), ("not-gemma4", "llava"), ("", "llava")):
            with self.subTest(thinking=thinking):
                self.assertEqual(setup_steps.eyes_for(thinking), eyes)

    def test_the_desktop_app_has_the_same_ones_see(self):
        """setup.rs's Mind::sees and setup.ts's MIND_SEES, as the fixture
        holds them. The last a choice takes is what he thinks with."""
        fixture = json.loads((REPO / "desktop/src/avatar/wire.fixture.json").read_text(encoding="utf-8"))
        see = [mind for mind, names in fixture["setupNeeds"].items() if setup_steps.eyes_for(names[-1]) == names[-1]]
        self.assertEqual(see, fixture["setupSees"])
        self.assertEqual(fixture["setupEyes"], setup_steps.EYES)


class TestLookingForOllama(StepCase):
    def test_what_is_ready_and_what_is_to_download(self):
        with _ollama({"gpt-oss:20b": "", "llama3.2:latest": OURS, "mxbai-embed-large:latest": ""}) as server:
            said = setup_steps.ollama(server.url)
            with patch.object(setup_steps, "on_this_pc", return_value=False):
                self.assertIs(setup_steps.ollama(server.url)["here"], False)
        self.assertEqual((said["version"], said["here"]), ("0.40.22", True))
        models = {m["name"]: (m["ready"], m["download"]) for m in said["models"]}
        self.assertEqual(models["gpt-oss"], (False, 0), "its base is there: only his context is to set")
        self.assertEqual(models["llama3.2"], (True, 0))
        self.assertEqual(models["mxbai-embed-large"], (True, 0))
        self.assertEqual(models["llava"], (False, setup_steps.MODELS["llava"].bytes))

    def test_one_pulled_by_hand_has_no_context_and_is_not_ready(self):
        """Ollama's own default can be 4096, and what doesn't fit is dropped
        unasked: the persona first."""
        for parameters, ready in (("", False), ("stop    \"num_ctx\"", False), ("num_ctx   16384", True), (OURS, True)):
            with self.subTest(parameters=parameters), _ollama({"llama3.2:latest": parameters}) as server:
                models = {m["name"]: m["ready"] for m in setup_steps.ollama(server.url)["models"]}
                self.assertEqual(models["llama3.2"], ready)

    def test_one_it_cannot_read_is_to_be_downloaded_and_is_not_ollama_missing(self):
        with _ollama({**ALL_READY, "llama3.2:latest": BROKEN}) as server:
            models = {m["name"]: (m["ready"], m["download"]) for m in setup_steps.ollama(server.url)["models"]}
        self.assertEqual(models["llama3.2"], (False, setup_steps.MODELS["llama3.2"].bytes))
        self.assertEqual(models["gpt-oss"], (True, 0))

    def test_ollama_quitting_meanwhile_is_no_broken_model(self):
        """Taken for one, it would be downloaded again."""
        with _ollama({**ALL_READY, "llama3.2:latest": QUITS}) as server:
            self.fails("no_ollama", setup_steps.ollama, server.url)
            self.fails("no_ollama", setup_steps.models, ["llama3.2"], server.url)

    def test_another_tag_is_another_model(self):
        with _ollama({"llama3.2:1b": OURS, "someone/llava:latest": OURS}) as server:
            self.assertFalse(any(m["ready"] for m in setup_steps.ollama(server.url)["models"]))

    def test_the_address_as_people_write_it(self):
        with _ollama() as server:
            for host in (server.url, server.url + "/", f"  {server.url} ", server.url.removeprefix("http://")):
                with self.subTest(host=host):
                    self.assertEqual(setup_steps.ollama(host)["version"], "0.40.22")
        for nothing in (None, "", "  "):
            self.assertEqual(setup_steps._base_url(nothing), "http://127.0.0.1:11434")

    def test_the_address_is_the_one_the_brain_would_use(self):
        """The same setting, read by the ollama package in fritz_utils'
        clients: setup mustn't call wrong what works, or the reverse."""
        from ollama._client import _parse_host
        for host in ("127.0.0.1", "localhost", "a-pc", "a-pc:8080", "http://a-pc", "https://a-pc", "http://a-pc:11434",
                     "[::1]", "[::1]:8080", "a-pc/ollama"):
            with self.subTest(host=host):
                ours = setup_steps._base_url(host)
                self.assertEqual(_parse_host(ours), _parse_host(host))

    def test_everywhere_is_where_it_listens_and_here_is_where_it_is_called(self):
        """Set in Windows for Ollama to serve the network by, the same name
        reaches him too, and Windows lets nobody call 0.0.0.0. As the desktop
        app's `callable` has it (brain_host.rs)."""
        for host, called in (("0.0.0.0", "127.0.0.1"), ("0.0.0.0:11434", "127.0.0.1:11434"), ("[::]:8080", "127.0.0.1:8080"),
                             ("http://0.0.0.0:11434", "http://127.0.0.1:11434"), (" HTTPS://0.0.0.0/x ", "HTTPS://127.0.0.1/x"),
                             ("0.0.0.0.example", "0.0.0.0.example"), ("http://a-pc:11434", "http://a-pc:11434"),
                             ("localhost:1", "localhost:1"), ("10.0.0.0", "10.0.0.0"), ("", "")):
            with self.subTest(host=host):
                self.assertEqual(setup_steps.to_call(host), called)
        with _ollama() as server:
            self.assertEqual(setup_steps.ollama(f"0.0.0.0:{server.server_address[1]}")["here"], True)

    def test_from_inside_a_container_here_is_the_pc_it_is_on(self):
        for host, called in (("http://127.0.0.1:11434", "http://a.pc:11434"), ("LOCALHOST", "a.pc"), ("[::1]:8080", "a.pc:8080"),
                             ("0.0.0.0:11434", "a.pc:11434"), ("http://172.17.0.1:11434", "http://172.17.0.1:11434"),
                             ("http://localhost.example", "http://localhost.example")):
            with self.subTest(host=host):
                self.assertEqual(setup_steps.to_call(host, "a.pc"), called)

    def test_one_place_by_any_of_its_names(self):
        here = setup_steps.address("http://127.0.0.1:11434")
        for host in ("localhost", "0.0.0.0:11434", "HTTP://LocalHost:11434/", "", None):
            self.assertEqual(setup_steps.address(host), here, host)
        self.assertNotEqual(setup_steps.address("a-pc"), here)

    def test_this_pcs_ollama_is_asked_past_any_proxy(self):
        with _ollama() as server, _ollama(instead=(502, b"<html>a proxy")) as proxy, \
                patch.dict("os.environ", {"HTTP_PROXY": proxy.url, "http_proxy": proxy.url, "NO_PROXY": "",
                                          "no_proxy": ""}):
            self.assertEqual(setup_steps.ollama(server.url)["version"], "0.40.22")
            self.assertEqual(proxy.asked, [])
            # One elsewhere may only be reached through it.
            self.fails("no_ollama", setup_steps.ollama, "http://ollama.example:11434")
            self.assertEqual(len(proxy.asked), 1)

    def test_which_addresses_are_this_pc(self):
        for host, here in (("http://127.0.0.1:1", True), ("http://localhost", True), ("http://[::1]:1", True),
                           ("http://127.0.0.2", True), ("http://10.0.0.1", False), ("http://a-pc", False),
                           (None, True), ("localhost", True), ("a-pc:11434", False)):
            with self.subTest(host=host):
                self.assertIs(setup_steps.on_this_pc(host), here)

    def test_an_address_that_is_no_web_address(self):
        for host in ("file:///C:/Windows/win.ini", "ftp://127.0.0.1", "http://", "a-pc:port", "http://[::1"):
            with self.subTest(host=host):
                self.fails("bad_input", setup_steps.ollama, host)

    def test_nobody_there(self):
        self.assertIn("isn't answering", self.fails("no_ollama", setup_steps.ollama, _nobody()))

    def test_something_else_there(self):
        for instead in ((404, b"no such page"), (200, b"<html>a router</html>"), (200, ["a", "list"]), (500, {})):
            with self.subTest(instead=instead), _ollama(instead=instead) as server:
                self.assertIn("isn't Ollama", self.fails("no_ollama", setup_steps.ollama, server.url))


class TestGettingModelsReady(StepCase):
    def get(self, server, *names) -> list[dict]:
        said = []
        self.assertEqual(setup_steps.models(list(names), server.url, said.append), {"models": list(names)})
        return said

    @staticmethod
    def changes(server) -> list:
        return [(path, body) for path, body in server.asked if path in ("/api/pull", "/api/create")]

    def test_from_nothing(self):
        with _ollama() as server:
            self.get(server, "gpt-oss", "mxbai-embed-large")
            self.assertEqual(self.changes(server), [
                ("/api/pull", {"model": "gpt-oss:20b", "stream": True}),
                ("/api/create", {"model": "gpt-oss", "from": "gpt-oss:20b", "stream": True,
                                 "parameters": {"num_ctx": 32768}}),
                ("/api/pull", {"model": "mxbai-embed-large", "stream": True}),
            ])
            self.assertTrue(all(m["ready"] for m in setup_steps.ollama(server.url)["models"]
                                if m["name"] in ("gpt-oss", "mxbai-embed-large")))

    def test_what_is_ready_is_left_alone(self):
        with _ollama(ALL_READY) as server:
            said = self.get(server, *setup_steps.MODELS)
            self.assertEqual(self.changes(server), [])
        self.assertEqual(said, [{"model": name, "doing": "ready"} for name in setup_steps.MODELS])

    def test_what_is_there_is_not_downloaded_again(self):
        with _ollama({"llama3.2:latest": "", "gpt-oss:20b": ""}) as server:
            self.get(server, "llama3.2", "gpt-oss")
            self.assertEqual([path for path, _ in self.changes(server)], ["/api/create"] * 2)

    def test_what_somebody_made_under_his_models_name_is_kept(self):
        """Their own gpt-oss, from another base or with a prompt of theirs.
        Made from gpt-oss:20b, it would be lost, after 14 GB that `ollama`
        had said weren't needed."""
        with _ollama({"gpt-oss:latest": 'system    "mine"'}) as server:
            listed = setup_steps.ollama(server.url)["models"]
            self.assertIn({"name": "gpt-oss", "ready": False, "download": 0}, listed)
            self.get(server, "gpt-oss")
            self.assertEqual(self.changes(server), [
                ("/api/create", {"model": "gpt-oss", "from": "gpt-oss", "stream": True,
                                 "parameters": {"num_ctx": 32768}})])

    def test_one_it_cannot_read_is_downloaded_again(self):
        with _ollama({"llama3.2:latest": BROKEN, "gpt-oss:latest": BROKEN, "gpt-oss:20b": BROKEN}) as server:
            self.get(server, "llama3.2", "gpt-oss")
            self.assertEqual([(path, body.get("from")) for path, body in self.changes(server)],
                             [("/api/pull", None), ("/api/create", "llama3.2"),
                              ("/api/pull", None), ("/api/create", "gpt-oss:20b")])

    def test_ollama_may_say_nothing_for_minutes_while_it_checks(self):
        self.assertGreaterEqual(setup_steps._OLLAMA_QUIET_S, 600)
        quiet = {"llava": [{"status": "verifying sha256 digest"}, lambda: time.sleep(1), {"status": "success"}]}
        with _ollama(pulls=quiet) as server, patch.object(setup_steps, "_TIMEOUT_S", 0.4):
            self.get(server, "llava")
        with _ollama(pulls=quiet) as server, patch.object(setup_steps, "_OLLAMA_QUIET_S", 0.4):
            self.fails("cut_off", setup_steps.models, ["llava"], server.url)

    def test_the_download_is_counted_over_all_its_files(self):
        big, small = {"digest": "sha256:a", "total": 900}, {"digest": "sha256:b", "total": 100}
        pulls = {"llava": [{"status": "pulling manifest"},
                           {"status": "pulling a", **big},
                           *({"status": "pulling a", **big, "completed": n} for n in (1, 2, 3, 450, 900)),
                           {"status": "pulling b", **small, "completed": 100},
                           {"status": "verifying sha256 digest"}, {"status": "writing manifest"},
                           {"status": "success"}]}
        with _ollama(pulls=pulls) as server:
            said = self.get(server, "llava")
        self.assertEqual([{k: v for k, v in p.items() if k != "model"} for p in said], [
            {"doing": "starting"},
            {"doing": "downloading", "done": 0, "total": 900},      # and not again at 1, 2 and 3
            {"doing": "downloading", "done": 450, "total": 900},
            {"doing": "downloading", "done": 900, "total": 900},
            {"doing": "downloading", "done": 1000, "total": 1000},
            {"doing": "checking"},
            {"doing": "making"},
            {"doing": "ready"},
        ])

    # What Ollama says of a file as it comes to it, `done` of which it has from
    # a download that was stopped.
    @staticmethod
    def pull(total, done=0) -> list:
        return TestGettingModelsReady.files((total, done))

    @staticmethod
    def files(*each) -> list:
        """The same of a model's files, each (its size, what it has of it)."""
        return [{"status": "pulling manifest"}, *(
            {"status": f"pulling {i}", "digest": f"sha256:{i}", "total": total, "completed": has}
            for i, (total, done) in enumerate(each) for has in (done, total)), {"status": "success"}]

    def room(self, free):
        return patch.object(setup_steps.shutil, "disk_usage", return_value=SimpleNamespace(free=free))

    def test_a_drive_that_is_too_full_is_said_before_it_is_filled(self):
        """An hour of downloading ended with a full system drive, which stops
        the rest of a PC as well."""
        folder = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, folder)
        pulls = {"gpt-oss:20b": self.pull(setup_steps.MODELS["gpt-oss"].bytes)}
        with _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server:
            with self.room(14_700_000_000) as looked:
                said = []
                with self.assertRaises(setup_steps.Failed) as failed:
                    setup_steps.models(["mxbai-embed-large", "gpt-oss"], server.url, said.append)
            looked.assert_called_once_with(Path(folder))
            self.assertEqual(failed.exception.why, "no_room")
            self.assertIn("need 14.8 GB free on ", failed.exception.say)
            self.assertIn("there is 14.7 GB", failed.exception.say)
            self.assertNotIn("downloading", [p["doing"] for p in said])
            self.assertEqual([path for path, _ in self.changes(server)], ["/api/pull"], "nothing is made of it")
        with _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server, self.room(14_800_000_000) as looked:
            self.get(server, "gpt-oss")
        looked.assert_called_once()

    # Gemma 4 as Ollama has it: what it sees with, what it thinks with, what
    # guesses ahead for it, and small ones.
    GEMMA = ((175_115_584, 0), (7_381_382_048, 0), (465_318_432, 0), (12_000, 0), (483, 0))

    def test_room_is_looked_for_once_and_for_all_of_a_model(self):
        """At each of its files, with some to spare, the last small ones were
        refused with 7.6 GB of 8 fetched; and at the first, for that alone,
        175 MB came before anybody was told."""
        folder = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, folder)
        pulls = {"gemma4:12b": self.files(*self.GEMMA)}
        with _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server, self.room(9_100_000_000) as looked:
            looked.side_effect = [looked.return_value, SimpleNamespace(free=100_000_000)]
            self.get(server, "gemma4-fritz")
            looked.assert_called_once()
        with _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server, self.room(5_000_000_000):
            said = []
            with self.assertRaises(setup_steps.Failed) as failed:
                setup_steps.models(["gemma4-fritz"], server.url, said.append)
            self.assertIn("need 9.0 GB", failed.exception.say)
            self.assertNotIn("downloading", [p["doing"] for p in said])

    def test_of_a_model_half_here_only_the_rest_needs_room(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, folder)
        (eyes, _), (mind, _), *others = self.GEMMA
        pulls = {"gemma4:12b": self.files((eyes, eyes), (mind, mind - 1_000_000_000), *others)}
        for free, enough in ((2_470_000_000, True), (2_460_000_000, False)):
            with self.subTest(enough=enough), self.room(free), \
                    _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server:
                if enough:
                    self.get(server, "gemma4-fritz")
                else:
                    self.fails("no_room", setup_steps.models, ["gemma4-fritz"], server.url)

    def test_a_drive_that_holds_no_holes_has_the_room_gone_already(self):
        """Ollama makes a file as long as it will be. On exFAT that takes its
        room at once: looked for again, 14 GB more were wanted."""
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        half, size = folder / "sha256-0-partial", setup_steps.MODELS["gpt-oss"].bytes
        half.touch()
        made = half.stat()

        def stat_of(holes, long=size):
            if hasattr(made, "st_file_attributes"):
                return SimpleNamespace(st_size=long, st_file_attributes=0x220 if holes else 0x20)
            return SimpleNamespace(st_size=long, st_blocks=8 if holes else long // 512 + 1)
        real = Path.stat
        for says, stat, enough in (("no holes", stat_of(False), True), ("holes", stat_of(True), False),
                                   ("it couldn't be made that long", stat_of(False, 4096), False)):
            def its(path, *args, stat=stat, **more):
                return stat if path.name == half.name else real(path, *args, **more)
            with self.subTest(says), patch.object(Path, "stat", its), self.room(6_200_000_000), \
                    _ollama({"mxbai-embed-large:latest": ""}, dict.fromkeys(("gpt-oss:20b", "llava"), self.pull(size, 1_000_000)),
                            folder=folder) as server:
                if enough:
                    self.get(server, "gpt-oss")
                    self.fails("no_room", setup_steps.models, ["llava"], server.url, later=6_000_000_000)
                else:
                    self.fails("no_room", setup_steps.models, ["gpt-oss"], server.url)

    def test_ollama_is_told_to_stop_where_there_is_no_room(self):
        """By the connection's end, though the failure is still being looked
        at: the wizard asks a question over it."""
        folder = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, folder)
        hung_up, first = threading.Event(), self.pull(13_000_000_000)[:2]

        def until_it_hangs_up():
            for _ in range(500):
                try:
                    handler.wfile.write(b"\n")
                except OSError:
                    return hung_up.set()
                time.sleep(0.01)
        with _ollama({"mxbai-embed-large:latest": ""}, {"gpt-oss:20b": [*first, until_it_hangs_up]}, folder=folder) as server, \
                self.room(0):
            make = server.RequestHandlerClass

            class Kept(make):
                def _stream(self, script):
                    nonlocal handler
                    handler = self
                    super()._stream(script)
            handler, server.RequestHandlerClass = None, Kept
            # By hand: assertRaises lets go of what failed, as the wizard doesn't.
            try:
                setup_steps.models(["gpt-oss"], server.url)
                self.fail("it went on")
            except setup_steps.Failed as e:
                self.assertEqual(e.why, "no_room")
                self.assertTrue(hung_up.wait(5))

    def test_what_it_has_of_a_file_needs_no_room_and_what_comes_after_does(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, folder)
        llava, large = (setup_steps.MODELS[name].bytes for name in ("llava", "gpt-oss"))
        pulls = {"gpt-oss:20b": self.pull(large, done=large - 1_000_000_000), "llava": self.pull(llava)}
        for free, enough in ((2_000_000_000 + llava, True), (1_999_999_999 + llava, False)):
            with self.subTest(enough=enough), _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server, \
                    self.room(free):
                if enough:
                    self.get(server, "gpt-oss", "llava")
                else:
                    self.fails("no_room", setup_steps.models, ["gpt-oss", "llava"], server.url)
        with _ollama({"mxbai-embed-large:latest": ""}, pulls, folder=folder) as server, self.room(1_999_999_999 + llava):
            self.fails("no_room", setup_steps.models, ["gpt-oss"], server.url, later=llava)
        with _ollama({"llava:latest": OURS}, pulls, folder=folder) as server, self.room(2_000_000_000):
            self.get(server, "gpt-oss", "llava")

    def test_where_its_folder_cant_be_told_nothing_is_refused(self):
        pulls = {"llava": self.pull(4_700_000_000)}
        here = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, here)
        for says, models, folder in (("none there yet", {}, here), ("not on this PC", {"mine:latest": ""}, "/no/such/models/blobs"),
                                     ("it can't be read", {"mine:latest": BROKEN}, here)):
            with self.subTest(says), _ollama(models, pulls, folder=folder) as server, self.room(0) as looked:
                self.get(server, "llava")
                looked.assert_not_called()
        with _ollama({"mine:latest": ""}, pulls, folder=here) as server, \
                patch.object(setup_steps, "on_this_pc", return_value=False), self.room(0) as looked:
            self.get(server, "llava")
            looked.assert_not_called()
        with _ollama({"mine:latest": ""}, pulls, folder=here) as server, \
                patch.object(setup_steps.shutil, "disk_usage", side_effect=PermissionError):
            self.get(server, "llava")

    def test_a_model_of_their_own_is_given_his_context(self):
        with _ollama({"qwen3:8b": 'stop    "x"', "mine:latest": "num_ctx    8192"}) as server:
            self.assertIsNone(setup_steps.context("qwen3:8b", server.url))
            self.assertEqual(setup_steps.context("mine", server.url), 8192)
            setup_steps.set_context("qwen3:8b", server.url)
            self.assertEqual(self.changes(server), [("/api/create", {"model": "qwen3:8b", "from": "qwen3:8b", "stream": True,
                                                                     "parameters": {"num_ctx": 32768}})])
            self.assertEqual(setup_steps.context("qwen3:8b", server.url), 32768)
            self.assertIn("`ollama pull qwen3`", self.fails("no_model", setup_steps.context, "qwen3", server.url))

    def test_ollamas_own_words_for_what_it_refuses(self):
        begun = [{"status": "pulling manifest"}, {"error": "write: there is not enough space on the disk"}]
        for pull in (begun, (500, {"error": "write: there is not enough space on the disk"})):
            with self.subTest(pull=pull), _ollama(pulls={"llava": pull}) as server:
                say = self.fails("ollama_refused", setup_steps.models, ["llava", "gpt-oss"], server.url)
                self.assertIn("llava: write: there is not enough space", say)
                self.assertEqual(len(self.changes(server)), 1, "it went on to the next")

    def test_a_refusal_with_no_words(self):
        with _ollama(pulls={"llava": (502, b"<html>")}) as server:
            self.assertIn("HTTP 502", self.fails("ollama_refused", setup_steps.models, ["llava"], server.url))

    def test_ollama_gone_half_way(self):
        """Quit, or updating itself. An answer that merely ends is no success."""
        half = [{"status": "pulling a", "digest": "sha256:a", "total": 100, "completed": 50}]
        with _ollama(pulls={"llava": half}) as server:
            self.assertIn("Try again", self.fails("cut_off", setup_steps.models, ["llava"], server.url))
            self.assertEqual([path for path, _ in self.changes(server)], ["/api/pull"], "made from half a model")

    def test_only_his_models_and_at_least_one(self):
        with _ollama() as server:
            for names in ([], ["gpt-oss", "deepseek"], [["gpt-oss"]], [None], "llava"):
                with self.subTest(names=names):
                    self.fails("bad_input", setup_steps.models, names, server.url)
            self.assertEqual(server.asked, [])

    def test_one_named_twice_is_got_once(self):
        with _ollama() as server:
            self.assertEqual(setup_steps.models(["llava", "llava"], server.url), {"models": ["llava"]})
            self.assertEqual(len(self.changes(server)), 2)


PERSON = {"id": "42", "username": "someone", "global_name": "Some One"}
APPLICATION = {"id": "7", "name": "Fritz the app", "flags": 1 << 19, "owner": PERSON, "team": None,
               "bot": {"id": "7", "username": "fritz"}}


class _Discord(_Handler):
    def do_GET(self):
        self.server.asked.append((self.path, self.headers.get("Authorization")))
        self._send(*self.server.answer[:2], **(self.server.answer[2] if len(self.server.answer) > 2 else {}))


class TestAskingDiscord(StepCase):
    @contextlib.contextmanager
    def answering(self, *answer):
        with _serving(_Discord, answer=answer) as server, \
                patch.object(setup_steps, "DISCORD_APPLICATION_URL", server.url + "/api/v10/applications/@me"):
            yield server

    def ask(self, **changed) -> dict:
        with self.answering(200, {**APPLICATION, **changed}):
            return setup_steps.discord(TOKEN)

    def test_whose_bot_it_is(self):
        with self.answering(200, APPLICATION) as server:
            said = setup_steps.discord(f"  {TOKEN}\r\n")
        self.assertEqual(said, {"bot": "fritz", "application_id": "7", "public": False,
                                "owner": {"id": "42", "name": "Some One"}})
        self.assertEqual(server.asked, [("/api/v10/applications/@me", f"Bot {TOKEN}")])

    def test_whether_anyone_can_add_it(self):
        for said, public in ((True, True), (False, False), (None, False)):
            with self.subTest(said=said):
                self.assertIs(self.ask(bot_public=said)["public"], public)

    def test_a_teams_bot_is_its_owners(self):
        """Its `owner` is the team itself, whose id is nobody's."""
        team = {"id": "9", "owner_user_id": "42", "members": [{"user": {"id": "41", "username": "other"}},
                                                             {"user": PERSON}]}
        asked = {"owner": {"id": "9", "username": "team9"}, "team": team}
        self.assertEqual(self.ask(**asked)["owner"]["id"], "42")
        self.assertIsNone(self.ask(**{**asked, "team": {**team, "members": []}})["owner"])

    def test_an_owner_without_a_display_name(self):
        self.assertEqual(self.ask(owner={"id": "42", "username": "someone", "global_name": None})["owner"]["name"],
                         "someone")

    def test_a_refused_token(self):
        with self.answering(401, {"message": "401: Unauthorized", "code": 0}):
            self.assertIn("refused the token", self.fails("refused", setup_steps.discord, TOKEN))

    def test_discord_not_itself(self):
        for status in (403, 429, 500):
            with self.subTest(status=status), self.answering(status, {"message": "no"}):
                self.assertIn(str(status), self.fails("no_discord", setup_steps.discord, TOKEN))
        for body in (b"<html>Sign in to this Wi-Fi</html>", [], {}, {"name": "no id"}):
            with self.subTest(body=body), self.answering(200, body):
                self.assertIn("wasn't Discord", self.fails("no_discord", setup_steps.discord, TOKEN))

    def test_nobody_there(self):
        with patch.object(setup_steps, "DISCORD_APPLICATION_URL", _nobody()):
            self.assertIn("can't be reached", self.fails("no_discord", setup_steps.discord, TOKEN))

    def test_a_redirect_is_never_followed_with_the_token(self):
        with _serving(_Discord, answer=(200, APPLICATION)) as elsewhere, \
                self.answering(302, b"", {"Location": elsewhere.url + "/"}):
            self.fails("no_discord", setup_steps.discord, TOKEN)
            self.assertEqual(elsewhere.asked, [])

    def test_what_is_no_token_is_not_sent(self):
        with self.answering(200, APPLICATION) as server:
            for pasted in ("", "  ", None, 7, f"Bot {TOKEN}", f"{TOKEN}\nX-Header: x", "pässword.x", "https://x/y"):
                with self.subTest(pasted=pasted):
                    say = self.fails("not_a_token", setup_steps.discord, pasted)
                    self.assertNotIn(TOKEN, say)
            self.assertEqual(server.asked, [])


def _found(name, latitude=48.85341, longitude=2.3488, **more) -> dict:
    return {"id": 1, "name": name, "latitude": latitude, "longitude": longitude, "elevation": 42.0, **more}


class TestFindingATown(StepCase):
    """As Open-Meteo answers: a field with nothing in it isn't there at all."""

    @contextlib.contextmanager
    def answering(self, *answer):
        with _serving(_Discord, answer=answer) as server, \
                patch.object(setup_steps, "GEOCODING_URL", server.url + "/v1/search"):
            yield server

    def names(self, *found) -> list[str]:
        with self.answering(200, {"results": list(found)}):
            return [p["name"] for p in setup_steps.place("x y")["places"]]

    def test_where_it_is_and_what_it_is_called(self):
        paris = _found("Paris", admin1="Île-de-France", admin2="Département de Paris", country="France", country_code="FR")
        with self.answering(200, {"results": [paris], "generationtime_ms": 0.5}) as server:
            said = setup_steps.place("  Saint\tDenis &count=9 ")
        self.assertEqual(said, {"places": [{"name": "Paris, Île-de-France, France", "latitude": 48.85, "longitude": 2.35}]})
        path, query = server.asked[0][0].split("?")
        self.assertEqual(path, "/v1/search")
        self.assertEqual(urllib.parse.parse_qs(query), {"name": ["Saint Denis &count=9"], "count": ["8"],
                                                        "language": ["en"], "format": ["json"]})

    def test_nobody_is_asked_to_choose_between_two_of_one_name(self):
        ohio = {"admin1": "Ohio", "country": "United States"}
        self.assertEqual(
            self.names(_found("Oakland", admin2="Butler", **ohio), _found("Oakland", admin2="Clinton", **ohio),
                       _found("Oakland", admin2="Clinton", latitude=1, **ohio), _found("Oakland", country="Canada")),
            ["Oakland, Butler, Ohio, United States", "Oakland, Clinton, Ohio, United States", "Oakland, Canada"])

    def test_of_two_nobody_could_tell_apart_the_better_known_is_there(self):
        with self.answering(200, {"results": [_found("Oakland"), _found("Oakland", latitude=1.0), _found("")]}):
            self.assertEqual(setup_steps.place("oakland"), {"places": [{"name": "Oakland", "latitude": 48.85, "longitude": 2.35}]})

    def test_it_is_a_step_he_is_run_for(self):
        said = []
        with self.answering(200, {"results": [_found("Paris")]}), \
                patch.object(setup_steps, "_print", lambda event, fields: said.append((event, fields))), \
                patch.object(setup_steps.sys, "stdin") as stdin:
            stdin.buffer.read.return_value = b'{"name": "Paris"}'
            self.assertEqual(setup_steps.main(["place"]), 0)
        self.assertEqual(said, [("done", {"places": [{"name": "Paris", "latitude": 48.85, "longitude": 2.35}]})])

    def test_a_name_is_said_once_and_is_fit_to_show(self):
        self.assertEqual(self.names(_found("Singapore", admin1="Singapore", country="Singapore")), ["Singapore"])
        self.assertEqual(self.names(_found("A\x07\nB\u202e", admin1="c" * 99, country=None)), ["AB, " + "c" * 60])

    def test_there_is_none(self):
        for nothing in ({"generationtime_ms": 0.5}, {"results": []}, {"results": None}):
            with self.subTest(nothing=nothing), self.answering(200, nothing):
                self.assertEqual(setup_steps.place("nowhere"), {"places": []})

    def test_what_is_no_name_is_not_sent(self):
        with self.answering(200, {}) as server:
            for typed in ("", " a ", None, 7, "a" * 101):
                with self.subTest(typed=typed):
                    self.fails("bad_input", setup_steps.place, typed)
            self.assertEqual(server.asked, [])

    def test_it_cant_be_asked(self):
        with self.answering(400, {"error": True, "reason": "x"}):
            self.assertIn("HTTP 400", self.fails("no_places", setup_steps.place, "Paris"))
        with patch.object(setup_steps, "GEOCODING_URL", _nobody()):
            self.assertIn("can't be reached", self.fails("no_places", setup_steps.place, "Paris"))
        for other in (b"<html>", [], {"results": [{"name": "Paris"}]}, {"results": [7]}):
            with self.subTest(other=other), self.answering(200, other):
                self.assertIn("sign-in page", self.fails("no_places", setup_steps.place, "Paris"))

    def test_the_weather_is_theirs_too(self):
        import widgets
        for url in (setup_steps.GEOCODING_URL, widgets.OPEN_METEO):
            self.assertRegex(url, r"^https://[a-z-]+\.open-meteo\.com/v1/")


class TestThePages(unittest.TestCase):
    def test_the_permissions_they_name_are_those_he_uses(self):
        import gw2_store
        wire = json.loads((REPO / "desktop/src/avatar/wire.fixture.json").read_text(encoding="utf-8"))
        self.assertEqual(wire["gw2Permissions"], ["account", *gw2_store.RECOMMENDED])


class TestAsAProgram(StepCase):
    """As the desktop app runs it: -I, so with nothing of Fritz's and nothing
    installed to import, and only the standard library found."""

    LIMIT = 60

    def start(self, *args, discord: str | None = None) -> subprocess.Popen:
        code = textwrap.dedent(f"""
            import runpy, sys
            sys.path[:] = [p for p in sys.path if "site-packages" not in p]
            sys.argv = ["setup_steps.py", *{list(args)!r}]
            found = runpy.run_path({str(REPO / "setup_steps.py")!r})
            found["main"].__globals__["DISCORD_APPLICATION_URL"] = {discord!r}
            sys.exit(found["main"](sys.argv[1:]))
        """)
        proc = subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def run_step(self, step: str, given: object, discord: str | None = None) -> tuple[list[dict], str]:
        """What it said, and what it wrote to standard error."""
        raw = given if isinstance(given, bytes) else json.dumps(given).encode()
        proc = self.start(step, discord=discord)
        out, err = proc.communicate(raw, timeout=self.LIMIT)
        self.everything = (out + err).decode("ascii")       # so no console's encoding matters
        said = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(proc.returncode, 0 if said[-1]["event"] == "done" else 1)
        return said, err.decode()

    def test_the_file_itself_runs(self):
        with _ollama(ALL_READY) as server:
            proc = subprocess.run([sys.executable, "-I", str(REPO / "setup_steps.py"), "ollama"],
                                  input=json.dumps({"host": server.url}).encode(), capture_output=True,
                                  timeout=self.LIMIT)
        self.assertEqual((proc.returncode, proc.stderr), (0, b""))
        said = json.loads(proc.stdout)
        self.assertEqual((said["event"], said["version"]), ("done", "0.40.22"))
        self.assertTrue(all(m["ready"] for m in said["models"]))

    def test_progress_comes_as_it_happens(self):
        """Not when the pipe's buffer is full, or at the end: somebody is
        watching 14 GB arrive."""
        seen = threading.Event()
        pull = [{"status": "pulling a", "digest": "sha256:a", "total": 100, "completed": 50},
                lambda: seen.wait(self.LIMIT), {"status": "success"}]
        with _ollama(pulls={"mxbai-embed-large": pull}) as server:
            proc = self.start("models")
            proc.stdin.write(json.dumps({"host": server.url, "models": ["mxbai-embed-large"]}).encode())
            proc.stdin.close()
            began = time.monotonic()
            first = json.loads(proc.stdout.readline())
            self.assertFalse(seen.is_set())
            self.assertLess(time.monotonic() - began, self.LIMIT / 2)
            seen.set()
            rest = [json.loads(line) for line in proc.stdout]
            self.assertEqual(proc.wait(self.LIMIT), 0)
        self.assertEqual(first, {"event": "progress", "model": "mxbai-embed-large", "doing": "downloading",
                                 "done": 50, "total": 100})
        self.assertEqual([said.get("doing") for said in rest], ["checking", "ready", None])
        self.assertEqual(rest[-1], {"event": "done", "models": ["mxbai-embed-large"]})

    def test_a_failure_is_one_line_and_a_status(self):
        with _serving(_Discord, answer=(401, {})) as server:
            said, err = self.run_step("discord", given={"token": TOKEN}, discord=server.url)
        self.assertEqual([(s["event"], s["why"]) for s in said], [("failed", "refused")])
        self.assertEqual(err, "")

    def test_the_token_never_comes_back_out(self):
        for answer in ((200, APPLICATION), (401, {}), (500, {}), (200, b"<html>"), (302, b"", {"Location": "/x"})):
            with self.subTest(answer=answer), _serving(_Discord, answer=answer) as server:
                self.run_step("discord", given={"token": TOKEN}, discord=server.url)
                self.assertNotIn(TOKEN, self.everything)
        said, _ = self.run_step("discord", given={"token": TOKEN}, discord=_nobody())
        self.assertEqual(said[-1]["why"], "no_discord")
        self.assertNotIn(TOKEN, self.everything)
        for pasted in (f"{TOKEN}\n{TOKEN}", [TOKEN], {"a": TOKEN}):
            with self.subTest(pasted=pasted):
                said, _ = self.run_step("discord", given={"token": pasted}, discord=_nobody())
                self.assertEqual(said[-1]["why"], "not_a_token")
                self.assertNotIn(TOKEN, self.everything)

    def test_a_name_in_any_letters_comes_out_as_plain_ascii(self):
        answer = {**APPLICATION, "owner": {"id": "42", "username": "x", "global_name": "Zoë 冬"}}
        with _serving(_Discord, answer=(200, answer)) as server:
            said, _ = self.run_step("discord", given={"token": TOKEN}, discord=server.url)
        self.assertEqual(said[-1]["owner"]["name"], "Zoë 冬")

    def test_what_isnt_json_is_said_without_quoting_it(self):
        for given in (b"", TOKEN.encode(), b"\xff\xfe", f'["{TOKEN}"]'.encode()):
            with self.subTest(given=given):
                said, err = self.run_step("discord", given=given)
                self.assertEqual([(s["event"], s["why"]) for s in said], [("failed", "bad_input")])
                self.assertEqual(err, "")
                self.assertNotIn(TOKEN, self.everything)

    def test_a_fault_is_named_by_its_kind_alone(self):
        def broken(asked, say):
            raise RuntimeError(f"could not use {asked['token']}")

        said = []
        with patch.dict(setup_steps.STEPS, {"discord": broken}), \
                patch.object(setup_steps, "_print", lambda event, fields: said.append((event, fields))), \
                patch.object(setup_steps.sys, "stdin") as stdin:
            stdin.buffer.read.return_value = json.dumps({"token": TOKEN}).encode()
            self.assertEqual(setup_steps.main(["discord"]), 1)
        [(event, fields)] = said
        self.assertEqual((event, fields["why"]), ("failed", "broken"))
        self.assertIn("RuntimeError", fields["say"])
        self.assertNotIn(TOKEN, fields["say"])

    def test_no_such_step(self):
        for args in ((), ("token",), ("discord", TOKEN)):
            with self.subTest(args=args):
                proc = self.start(*args)
                out, err = proc.communicate(b"{}", timeout=self.LIMIT)
                self.assertEqual((proc.returncode, out), (2, b""))
                self.assertIn(b"usage: python setup_steps.py ollama|models|discord", err)
                self.assertNotIn(TOKEN.encode(), err)


if __name__ == "__main__":
    unittest.main()
