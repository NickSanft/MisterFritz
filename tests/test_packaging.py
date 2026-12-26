"""Guards on the dependency declaration itself.

These are cheap and they protect changes that are otherwise invisible until
something breaks in production: a security-critical package silently dropped
from the lock, or the `fitz` pin coming back.
"""
import importlib.metadata as md
import ast
import pathlib
import re
import tomllib
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent


def _requirements_names() -> set[str]:
    """Normalised distribution names pinned in requirements.txt."""
    names = set()
    for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip the version spec, environment marker and extras.
        name = line.split(";")[0].split("[")[0]
        for sep in ("===", "==", ">=", "<=", "~=", "!=", ">", "<"):
            name = name.split(sep)[0]
        name = name.strip()
        if name:
            names.add(name.lower().replace("_", "-").replace(".", "-"))
    return names


def _pyproject() -> dict:
    with open(REPO / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


class TestFitzHazard(unittest.TestCase):
    """`import fitz` must come from PyMuPDF and nothing else.

    The package published on PyPI as `fitz` is unrelated 2016 neuroimaging
    software (`Fitz: Workflow Management for neuroimaging data`, Python 2.7)
    that installs into the SAME fitz/ directory PyMuPDF uses. Both RECORDs
    claim fitz/__init__.py, so whichever wheel lands last wins.

    If the neuroimaging one wins, `import fitz` SUCCEEDS — so
    document_engine's `except ImportError` guard never fires and
    PYMUPDF_AVAILABLE stays True — and `fitz.open()` then raises AttributeError
    deep inside PDF ingestion. Silent, guard-defeating breakage.
    """

    def test_no_fitz_pin_in_requirements(self):
        self.assertNotIn(
            "fitz", _requirements_names(),
            "requirements.txt pins `fitz`. That is the neuroimaging package, not "
            "PyMuPDF. Remove the pin; PyMuPDF provides `import fitz`.",
        )

    def test_no_fitz_in_any_pyproject_dependency_group(self):
        proj = _pyproject()["project"]
        groups = {"core": proj["dependencies"]}
        groups.update(proj["optional-dependencies"])
        for group, reqs in groups.items():
            for raw in reqs:
                name = raw.split(";")[0].split("[")[0]
                for sep in ("===", "==", ">=", "<=", "~=", "!=", ">", "<"):
                    name = name.split(sep)[0]
                self.assertNotEqual(
                    name.strip().lower(), "fitz",
                    f"pyproject group [{group}] declares `fitz`",
                )

    def test_pymupdf_is_declared_in_the_ocr_extra(self):
        ocr = _pyproject()["project"]["optional-dependencies"]["ocr"]
        self.assertTrue(
            any(r.lower().startswith("pymupdf") for r in ocr),
            "PyMuPDF must stay in the [ocr] extra — it is what provides `import fitz`",
        )

    def test_no_fitz_distribution_is_installed(self):
        """The acceptance signal. Fails on the pre-change environment.

        Note this asserts on the *distribution*, not on whether `import fitz`
        works: PyMuPDF installs the fitz/ package without registering a
        distribution called `fitz`.
        """
        try:
            version = md.version("fitz")
        except md.PackageNotFoundError:
            return
        self.fail(
            f"A distribution named `fitz` ({version}) is installed. It is the "
            "neuroimaging package and it fights PyMuPDF for the fitz/ directory. "
            "Uninstalling it is itself a trap: its RECORD lists fitz/__init__.py, "
            "so `pip uninstall fitz` deletes PyMuPDF's shim. Run "
            "`pip uninstall -y fitz && pip install --force-reinstall PyMuPDF`."
        )


class TestSecurityCriticalDependencies(unittest.TestCase):
    """Two packages whose absence silently un-fixes a security control.

    Neither is obvious from a call graph: nh3 is used in one helper, and
    Pygments is never imported by this codebase at all — markdown's codehilite
    imports it. A regeneration of the lock that "cleans up unused packages"
    would take both.
    """

    def test_nh3_is_pinned_and_declared(self):
        self.assertIn("nh3", _requirements_names())
        self.assertTrue(
            any(r.lower().startswith("nh3")
                for r in _pyproject()["project"]["dependencies"]),
            "nh3 sanitises rendered chat markdown; python-markdown passes raw "
            "HTML through and the template renders it with |safe. Dropping it "
            "reopens stored XSS.",
        )

    def test_pygments_is_pinned_and_declared(self):
        self.assertIn("pygments", _requirements_names())
        self.assertTrue(
            any(r.lower().startswith("pygments")
                for r in _pyproject()["project"]["dependencies"]),
            "Pygments backs markdown's codehilite; without it the extension "
            "raises at render time and every chat reply 500s.",
        )

    def test_nh3_actually_strips_a_script_tag(self):
        # Belt and braces: the pin existing is not the same as it working.
        import nh3
        self.assertNotIn("<script", nh3.clean("<script>alert(1)</script><p>ok</p>"))


class TestTheServerCanSpeakWebSocket(unittest.TestCase):
    """The desktop companion talks to the brain over a WebSocket (plan 14).

    uvicorn ships no WebSocket implementation of its own. Without websockets
    or wsproto it logs "Unsupported upgrade request" at warning level and
    serves the handshake as plain HTTP, which never reaches a WebSocketRoute.
    Every test would stay green, because Starlette's TestClient never goes
    through uvicorn. websockets used to be in the closure only because
    langgraph-sdk depends on it, so a lock regeneration after that dependency
    moved would have taken the desk offline in silence.
    """

    def test_websockets_is_pinned_and_declared(self):
        self.assertIn("websockets", _requirements_names())
        declared = {re.split(r"[<>=!~\[;\s]", r)[0].lower()
                    for r in _pyproject()["project"]["dependencies"]}
        self.assertIn(
            "websockets", declared,
            "uvicorn serves /companion only if a WebSocket library is "
            "importable; declare websockets in core, not just in the lock.",
        )

    def test_uvicorn_finds_the_websocket_implementation_the_panel_asks_for(self):
        # The pin existing is not the same as uvicorn picking it up. The panel
        # names websockets' sans-I/O protocol rather than "auto", which in
        # uvicorn 0.38 picks the deprecated websockets.legacy one.
        import admin_panel
        from uvicorn.config import WS_PROTOCOLS
        from uvicorn.importer import import_from_string
        config = admin_panel.server_config(app=None, port=0)
        self.assertEqual(config.ws, "websockets-sansio")
        protocol = import_from_string(WS_PROTOCOLS[config.ws])
        self.assertEqual(
            protocol.__name__, "WebSocketsSansIOProtocol",
            "uvicorn found no WebSocket library, so it would answer the "
            "desktop companion's upgrade request as plain HTTP.",
        )


class TestCoreIsTorchFree(unittest.TestCase):
    """Core must not pull the multi-GB GPU stack.

    agent_tools, bot_commands and main_discord all defer their
    image_generator / tts imports precisely so this stays true.
    """

    HEAVY = ("torch", "diffusers", "xformers", "coqui-tts", "easyocr",
             "nvidia-", "triton", "faster-whisper", "transformers")

    def test_no_heavy_package_in_core_dependencies(self):
        for raw in _pyproject()["project"]["dependencies"]:
            name = raw.split(";")[0].split("[")[0].strip().lower()
            for heavy in self.HEAVY:
                self.assertFalse(
                    name.startswith(heavy),
                    f"core dependency {raw!r} pulls the GPU stack; move it to an extra",
                )

    def test_heavy_modules_are_not_imported_at_module_level(self):
        """bot_commands and main_discord are on the bot's boot path."""
        for module in ("bot_commands.py", "main_discord.py", "agent_tools.py"):
            src = (REPO / module).read_text(encoding="utf-8")
            for line in src.splitlines():
                stripped = line.strip()
                if line.startswith(("import ", "from ")):     # column 0 == module level
                    self.assertNotIn("image_generator", stripped, f"{module}: {stripped}")
                    self.assertFalse(
                        stripped.startswith(("import tts", "from tts ")),
                        f"{module}: {stripped}",
                    )


class TestDependencyDeclaration(unittest.TestCase):
    def test_expected_extras_exist(self):
        extras = _pyproject()["project"]["optional-dependencies"]
        for name in ("voice", "image", "ocr", "telegram", "dev", "all"):
            self.assertIn(name, extras)

    def test_no_browser_extra(self):
        # DECISIONS #7: browser_tools.py is deleted rather than wired up, so
        # playwright never enters the dependency set.
        self.assertNotIn("browser",
                         _pyproject()["project"]["optional-dependencies"])
        self.assertNotIn("playwright", _requirements_names())

    def test_browser_tools_module_is_gone(self):
        self.assertFalse((REPO / "browser_tools.py").exists())

    def test_py_modules_lists_every_top_level_module(self):
        declared = set(_pyproject()["tool"]["setuptools"]["py-modules"])
        on_disk = {p.stem for p in REPO.glob("*.py")}
        self.assertEqual(
            on_disk - declared, set(),
            "a top-level module is missing from [tool.setuptools] py-modules",
        )
        self.assertEqual(
            declared - on_disk, set(),
            "py-modules lists a module that no longer exists",
        )

    def test_requirements_has_no_duplicate_pins(self):
        seen, dupes = set(), []
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = line.split(";")[0].split("[")[0]
            for sep in ("===", "==", ">=", "<=", "~=", "!=", ">", "<"):
                name = name.split(sep)[0]
            name = name.strip().lower().replace("_", "-").replace(".", "-")
            if name in seen:
                dupes.append(name)
            seen.add(name)
        self.assertEqual(dupes, [], f"duplicate pins in requirements.txt: {dupes}")

    def test_no_neuroimaging_leftovers(self):
        # The fitz -> nipype chain, purged. Listed explicitly so a future
        # `pip freeze > requirements.txt` cannot quietly restore them.
        purged = {"nipype", "nibabel", "pyxnat", "traits", "prov", "rdflib",
                  "simplejson", "acres", "ci-info", "etelemetry", "looseversion",
                  "puremagic", "pydot", "configobj", "configparser", "httplib2",
                  "pathlib", "pygame", "pyttsx3", "pdf2image", "pytesseract",
                  "langchain-google-community"}
        present = purged & _requirements_names()
        self.assertEqual(
            present, set(),
            f"purged packages are back in requirements.txt: {sorted(present)}. "
            "That is what `pip freeze > requirements.txt` does — regenerate by "
            "hand from pyproject.toml instead (DECISIONS #9).",
        )


class TestDeclaredCoreDepsAreInstalled(unittest.TestCase):
    """Catches a core dependency silently dropped from the lock.

    Not hypothetical: prometheus-client is declared core but was missing from
    the working venv, and observability.py guards its import with try/except —
    so metrics degraded silently instead of failing loudly. A declared core dep
    that is not installed means requirements.txt and pyproject.toml have
    drifted apart.
    """

    @staticmethod
    def _normalise(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).strip().lower()

    def test_every_declared_core_dep_is_importable_as_a_distribution(self):
        declared = set()
        for raw in _pyproject()["project"]["dependencies"]:
            spec = raw.split(";")[0]           # drop environment markers
            name = re.split(r"[<>=!\[~]", spec)[0]
            declared.add(self._normalise(name))
        installed = {self._normalise(d.metadata["Name"])
                     for d in md.distributions() if d.metadata["Name"]}
        missing = sorted(declared - installed)
        self.assertEqual(
            missing, [],
            f"declared as core in pyproject.toml but not installed: {missing}. "
            "Either install them (pip install -e '.[dev]') or stop declaring "
            "them core — a guarded import means this degrades silently.",
        )


class TestWhatTheDocumentLoadersNeedIsDeclared(unittest.TestCase):
    """unstructured leaves what each kind of file needs to an extra of its own,
    and imports it when the first such file is read. Core doesn't ask for the
    extras, so each of their packages is declared here by name."""

    # extra -> what of it isn't needed, and why
    KINDS = {"docx": set(), "xlsx": {"xlrd"}}       # xlrd reads .xls, which he doesn't take

    def test_every_package_the_extras_name_is_core(self):
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
        wanted = [Requirement(r) for r in md.requires("unstructured")]
        core = {canonicalize_name(Requirement(d).name) for d in _pyproject()["project"]["dependencies"]}
        for kind, spared in self.KINDS.items():
            named = {r.name for r in wanted if r.marker and r.marker.evaluate({"extra": kind})
                     and not r.marker.evaluate({"extra": ""})}
            self.assertTrue(named, f"unstructured has no extra {kind} now")
            self.assertEqual({n for n in named - spared if canonicalize_name(n) not in core}, set(), kind)


class TestHeavyImportsRunOffTheEventLoop(unittest.TestCase):
    """A deferred import is only half the fix.

    Moving `import image_generator` / `import tts` off module scope keeps the
    extras optional, but executing the statement inside an `async def` still
    runs the module body — torch, diffusers, TTS.api — on the event loop.
    Measured: ~10s for image_generator, ~17s for tts, the latter past
    discord.py's "heartbeat blocked for more than 10 seconds" threshold. Both
    imports therefore have to sit inside the callable handed to the worker
    pool, not beside it.

    This is a source check because the failure is a latency regression with no
    functional symptom — nothing raises, the bot just freezes for everyone.
    """

    def _source(self, name):
        return (REPO / name).read_text(encoding="utf-8")

    def test_gen_command_imports_inside_the_offloaded_callable(self):
        src = self._source("bot_commands.py")
        # The helper exists and carries the import...
        self.assertIn("def _render_image(", src)
        helper = src.split("def _render_image(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("from image_generator import generate_image", helper)
        # ...and gen_slash offloads it rather than importing inline.
        gen = src.split("async def gen_slash(", 1)[1].split("\n    @", 1)[0]
        self.assertIn("run_blocking(_render_image", gen)
        self.assertNotIn("from image_generator import", gen)

    def test_tts_load_imports_inside_the_offloaded_callable(self):
        """speech.Xtts imports it as it is made, speech.load makes it, and
        on_ready has a worker do that."""
        src = self._source("speech.py")
        self.assertEqual(src.count("from tts import"), 1)
        made = src.split("class Xtts", 1)[1].split("def say(", 1)[0]
        self.assertIn("\n        from tts import TTSEngine\n", made)
        self.assertEqual(src.count("Xtts()"), 1)
        self.assertIn("Xtts()", src.split("def load(", 1)[1].split("\ndef ", 1)[0])
        self.assertIn("await run_blocking(speech.load)", self._source("main_discord.py"))
        for name in ("main_discord.py", "bot_commands.py"):
            self.assertNotIn("import tts", self._source(name))
            self.assertNotIn("from tts", self._source(name))




class TestSdxlPipelineIsGuarded(unittest.TestCase):
    """The ~7 GB SDXL pipeline must load exactly once.

    Two concurrent /gen calls that both found _pipeline is None would each
    build one, and the second would OOM the GPU or silently double VRAM.
    conftest.py installs a MagicMock for image_generator before any test module
    imports, so this is the one place that has to reach the REAL module — and
    it is why the guard had no coverage at all.
    """

    def _real_source(self):
        return (REPO / "image_generator.py").read_text(encoding="utf-8")

    def test_get_pipeline_holds_the_lock(self):
        """Source-level: importing the real module needs torch + diffusers,
        which core installs deliberately do not have."""
        src = self._real_source()
        self.assertIn("_PIPELINE_LOCK = threading.Lock()", src)
        body = src.split("def get_pipeline(", 1)[1].split(chr(10) + "def ", 1)[0]
        self.assertIn("with _PIPELINE_LOCK:", body)
        # The None-check must be INSIDE the lock, or two callers can both pass
        # it before either assigns.
        lock_at = body.index("with _PIPELINE_LOCK:")
        check_at = body.index("if _pipeline is None:")
        self.assertLess(lock_at, check_at,
                        "the _pipeline is None check sits OUTSIDE the lock, so "
                        "two concurrent callers can both enter and build one")

    def test_generation_also_serialises_on_the_lock(self):
        """The render itself is single-GPU work; two at once thrash VRAM."""
        src = self._real_source()
        self.assertGreaterEqual(src.count("with _PIPELINE_LOCK:"), 2)

    def test_the_real_module_is_importable_when_the_extra_is_present(self):
        """Belt and braces: if [image] IS installed, prove the lock object is
        real rather than trusting the source read. Skipped on a core install,
        which is the normal case for CI."""
        import importlib
        import sys
        diffusers = importlib.util.find_spec("diffusers")
        if diffusers is None:
            self.skipTest("[image] extra not installed — source check covers it")
        stub = sys.modules.pop("image_generator", None)
        try:
            real = importlib.import_module("image_generator")
            import threading
            self.assertIsInstance(real._PIPELINE_LOCK, type(threading.Lock()))
        finally:
            if stub is not None:
                sys.modules["image_generator"] = stub



class TestEveryLockLineIsInstallable(unittest.TestCase):
    """requirements.txt is hand-edited on purpose (DECISIONS #9), so a stray
    line is a real possibility — and pip rejects the WHOLE file for one bad
    line, which is the kind of failure that only shows up on a fresh deploy.
    Found the hard way: a shell command substitution once pasted three lines
    of `distro` output into the header.
    """

    def test_no_line_is_anything_but_a_comment_or_a_requirement(self):
        from packaging.requirements import InvalidRequirement, Requirement
        for number, raw in enumerate(
                (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith(("#", "-")):
                continue
            with self.subTest(line=number):
                try:
                    Requirement(line.split("#")[0].strip())
                except InvalidRequirement as e:
                    self.fail(f"requirements.txt:{number} is not installable: {raw!r} ({e})")


class TestChromaCannotPhoneHome(unittest.TestCase):
    """Up to chromadb 1.5.2, Chroma's product telemetry imported posthog and
    POSTed to a hardcoded project key on collection operations, on by default.
    It carried counts, flags and collection UUIDs — never anything anyone
    wrote — but it was outbound traffic from an app whose premise is that
    everything runs locally. 1.5.3 reduced that client to a `pass` and dropped
    the dependency; the floor is 1.5.4 because 1.5.3 is yanked on PyPI and its
    settings raise ValidationError on import against this repo's own .env.

    Version numbers alone cannot carry that property, so the last test here
    looks at the client itself. If a future chromadb revives telemetry under a
    new transport, that is the test that fails.
    """

    LAST_SENDER = (1, 5, 2)
    FIRST_INSTALLABLE_INERT = (1, 5, 4)

    @staticmethod
    def _parts(spec: str) -> tuple:
        return tuple(int(p) for p in re.findall(r"\d+", spec)[:3])

    @staticmethod
    def _pinned(name: str) -> str:
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{name}=="):
                return line.split("==", 1)[1].split("#")[0].split(";")[0].strip()
        raise AssertionError(f"{name} is not pinned in requirements.txt")

    @staticmethod
    def _declared() -> str:
        [declared] = [d for d in _pyproject()["project"]["dependencies"]
                      if d.split(">")[0].strip().lower() == "chromadb"]
        return declared

    def test_the_lock_pins_a_chromadb_that_cannot_send(self):
        pinned = self._pinned("chromadb")
        self.assertGreaterEqual(self._parts(pinned), self.FIRST_INSTALLABLE_INERT, pinned)

    def test_the_floor_excludes_every_release_that_could_send(self):
        floor = self._parts(self._declared().split(">=", 1)[1])
        self.assertGreaterEqual(floor, self.FIRST_INSTALLABLE_INERT, floor)
        self.assertGreater(floor, self.LAST_SENDER, floor)

    def test_and_the_range_is_closed(self):
        """A bare `>=` asserts nothing about a version that does not exist yet:
        a 1.6 that revived telemetry would satisfy it. The claim is checked
        against the 1.5 line, so the dependency says so."""
        self.assertIn("<", self._declared().split(">=", 1)[1])

    def test_posthog_is_not_pinned_anywhere(self):
        """It only ever arrived as a chromadb dependency, and chromadb dropped
        it. A regenerated freeze must not quietly bring it back."""
        self.assertNotIn("posthog", _requirements_names())

    def test_the_installed_chromadb_does_not_require_posthog(self):
        """The pin states the intent; this is the environment matching it."""
        import importlib.metadata as md
        requires = md.requires("chromadb") or []
        self.assertEqual([r for r in requires if r.lower().startswith("posthog")], [])

    def test_the_installed_telemetry_client_sends_nothing(self):
        """The one assertion here about behaviour rather than version strings.

        chromadb still names this class as its product-telemetry client
        (config.py: chroma_product_telemetry_impl), so it is what would carry
        any revival. Its body being `pass` is the property every version
        assertion above is only a proxy for.
        """
        import ast
        import inspect
        import textwrap

        from chromadb.config import Settings
        from chromadb.telemetry.product.posthog import Posthog

        self.assertEqual(Settings().chroma_product_telemetry_impl,
                         "chromadb.telemetry.product.posthog.Posthog")
        [function] = ast.parse(textwrap.dedent(inspect.getsource(Posthog.capture))).body
        statements = [node for node in function.body
                      if not (isinstance(node, ast.Expr)
                              and isinstance(node.value, ast.Constant)
                              and isinstance(node.value.value, str))]   # the docstring
        self.assertEqual([type(node).__name__ for node in statements], ["Pass"],
                         "Chroma's telemetry client does something again; read what "
                         "it does and decide whether this app still wants it")


if __name__ == "__main__":
    unittest.main()


class TestNoEmbedderCanLoadAModelWhenAStoreIsOpened(unittest.TestCase):
    """Chroma builds an embedding function named in a collection's persisted
    schema while it deserializes that schema — which happens as the collection
    is opened, before any check this app makes gets a turn.

    fritz_utils.refuse_stored_embedders then refuses the store, so nothing is
    ever called with anyone's text. What keeps the build itself harmless is
    narrower: of the embedders chromadb can name, the only ones constructible
    in this environment talk to a remote API over httpx and send nothing from
    __init__. The ones that would load a model at that moment need a package
    that is not installed, so they warn and deserialize to None.

    That is a dependency property, so it is asserted here. Adding any of these
    — directly or as somebody's extra — turns a line in a store on disk into
    model loading at open time, which is the one chromadb CVE class that would
    then have an embedded path.
    """

    FORBIDDEN = ("fastembed", "sentence-transformers", "instructorembedding",
                 "open-clip-torch", "text2vec")

    IMPORTS = ("fastembed", "sentence_transformers", "InstructorEmbedding",
               "open_clip", "text2vec")

    def test_none_are_pinned_in_the_lock(self):
        pinned = _requirements_names()
        for name in self.FORBIDDEN:
            with self.subTest(package=name):
                self.assertNotIn(name, pinned, self.__doc__)

    def test_none_are_declared_anywhere_in_pyproject(self):
        """Extras included: an extra nobody installs today is still a line that
        says this is allowed, and the GPU extra is installed on the host that
        actually runs the bot."""
        project = _pyproject()["project"]
        declared = list(project.get("dependencies", []))
        for extra, deps in (project.get("optional-dependencies") or {}).items():
            declared.extend(f"{dep}   (extra: {extra})" for dep in deps)
        for raw in declared:
            name = raw.split(";")[0].split("[")[0].strip().lower()
            for forbidden in self.FORBIDDEN:
                with self.subTest(dependency=raw):
                    self.assertFalse(name.startswith(forbidden),
                                     f"{raw!r} lets a stored schema load a model")

    def test_none_can_be_imported_here(self):
        """The declaration is the intent; this is the environment matching it.

        A transitive dependency, or a stray `pip install`, counts just as much
        as a line in pyproject — chromadb only asks whether the import works.
        """
        import importlib.util
        for module in self.IMPORTS:
            with self.subTest(module=module):
                try:
                    spec = importlib.util.find_spec(module)
                except Exception:                      # pragma: no cover
                    spec = None
                self.assertIsNone(
                    spec,
                    f"{module} is importable, so a collection schema naming its "
                    "embedder would load a model while the store is being "
                    "opened — see requirements.txt at the chromadb pin")


class TestTheParsersAreNotTheVulnerableReleases(unittest.TestCase):
    """Three pins carry advisory content rather than currency.

    The counts below were derived by walking OSV's introduced/fixed events
    against the pinned version and deduplicating by CVE, because OSV's own
    version filter returns every advisory for a package whatever version you
    ask about, and it lists the same CVE under both GHSA and PYSEC ids. One
    consequence is recorded at the nltk pin: CVE-2026-33236 reads as unfixed in
    its GHSA record and fixed=3.9.4 in the PYSEC record for the same CVE.
    """

    # package -> (lowest release clearing every CVE that applied to the old
    #             pin, how many unique CVEs that was)
    CLEARED = {
        "pypdf": ((7, 2, 0), 45 + 19),
        "nltk": ((3, 10, 4), 43 + 33),
        "PyNaCl": ((1, 6, 2), 1),
    }

    @staticmethod
    def _parts(version: str) -> tuple:
        return tuple(int(p) for p in re.findall(r"\d+", version)[:3])

    def test_the_lock_is_at_or_past_every_fix(self):
        for package, (floor, count) in self.CLEARED.items():
            with self.subTest(package=package, cves=count):
                [line] = [ln for ln in (REPO / "requirements.txt")
                          .read_text(encoding="utf-8").splitlines()
                          if ln.lower().startswith(package.lower() + "==")]
                pinned = self._parts(line.split("==", 1)[1])
                self.assertGreaterEqual(
                    pinned, floor,
                    f"{package} is pinned below the release that clears "
                    f"{count} CVEs")

    def test_the_installed_versions_match_the_lock(self):
        """The pin is the intent; this is the environment matching it."""
        import importlib.metadata as md
        for package, (floor, _count) in self.CLEARED.items():
            with self.subTest(package=package):
                self.assertGreaterEqual(self._parts(md.version(package)), floor)

    def test_the_declared_floors_exclude_the_vulnerable_releases(self):
        """A lock pin protects this checkout; the floor protects anyone
        installing the package."""
        declared = {d.split(">")[0].strip().lower(): d
                    for d in _pyproject()["project"]["dependencies"]}
        for package in ("pypdf", "PyNaCl"):
            with self.subTest(package=package):
                spec = declared[package.lower()]
                self.assertIn(">=", spec)
                self.assertGreaterEqual(self._parts(spec.split(">=", 1)[1]),
                                        self.CLEARED[package][0][:2])

    def test_nltk_arrives_with_what_its_fix_needs(self):
        """defusedxml is new with nltk 3.10.3 and is part of how the Downloader
        traversal was closed, so the lock has to carry it."""
        self.assertIn("defusedxml", _requirements_names())

    def test_nltk_is_nobody_in_this_repo_importing_it(self):
        """It arrives under `unstructured`. If a module here starts importing
        nltk directly, the corpora question (AUTO_DOWNLOAD_NLTK) becomes this
        repo's own problem rather than a dependency's."""
        offenders = []
        for path in sorted(REPO.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            for line in source.splitlines():
                stripped = line.strip()
                if stripped.startswith(("import nltk", "from nltk")):
                    offenders.append(f"{path.name}: {stripped}")
        self.assertEqual(offenders, [])


class TestThePyNaClCeilingIsRecordedWhileItIsCrossed(unittest.TestCase):
    """discord.py's voice extra declares `PyNaCl<1.6`, and this repo pins above
    it on purpose: CVE-2025-69277 is introduced=0, so no release under the
    ceiling avoids it.

    pip never evaluates that constraint, because the lock asks for PyNaCl
    directly rather than for discord.py[voice] — which is exactly why it needs
    saying somewhere a reader will find it.
    """

    @staticmethod
    def _declared_voice_ceiling():
        import importlib.metadata as md
        for requirement in md.requires("discord.py") or []:
            if requirement.lower().startswith("pynacl"):
                return requirement
        return None

    def test_the_pin_is_still_above_what_discord_py_declares(self):
        from packaging.requirements import Requirement
        declared = self._declared_voice_ceiling()
        self.assertIsNotNone(declared, "discord.py no longer declares PyNaCl")
        spec = Requirement(declared.split(";")[0]).specifier
        import importlib.metadata as md
        pinned = md.version("PyNaCl")
        if pinned in spec:
            self.fail(
                f"discord.py now admits PyNaCl {pinned} ({declared}). The "
                "explanation above the pin in requirements.txt is stale — "
                "remove it, and this test with it.")

    def test_the_crossing_is_explained_where_the_pin_lives(self):
        note = (REPO / "requirements.txt").read_text(encoding="utf-8")
        head = note[:note.index("PyNaCl==")]
        self.assertIn("discord.py", head.rsplit("# ---", 1)[-1][-1600:])
        self.assertIn("CVE-2025-69277", head[-1600:])

    def test_the_three_symbols_discord_py_actually_uses_exist(self):
        """The ceiling is only safe to cross while this holds. These are every
        nacl name discord.py's voice code touches."""
        import nacl.secret
        import nacl.utils
        self.assertTrue(hasattr(nacl.secret, "Aead"))
        self.assertTrue(hasattr(nacl.secret, "SecretBox"))
        self.assertTrue(hasattr(nacl.utils, "random"))


class TestDaveyIsOneDiscordPyCanUse(unittest.TestCase):
    """davey encrypts his voice calls (plan 23, R1). discord.py 2.7.1 asks for
    any davey from 0.1.0, and with 0.2 he joins and plays silence, with no
    error anywhere: so nothing but a pin, and somebody listening, keeps it."""

    def test_it_is_held_below_0_2_wherever_it_is_named(self):
        from packaging.requirements import Requirement
        asked = {r.name: r.specifier for r in map(Requirement, _pyproject()["project"]["dependencies"])}
        self.assertNotIn("0.2.0", asked["davey"])
        self.assertIn("0.1.7", asked["davey"])
        self.assertNotIn("2.6.4", asked["discord.py"], "it knows no encrypted calls")
        pinned = (REPO / "requirements.txt").read_text(encoding="utf-8")
        locked = (REPO / "desktop" / "brain" / "lock.txt").read_text(encoding="utf-8")
        for name, theirs in (("davey", "davey"), ("discord.py", "discord-py")):
            with self.subTest(name):
                version = re.search(rf"^{re.escape(name)}==(\S+)$", pinned, re.M)[1]
                self.assertIn(version, asked[name])
                self.assertIn(f"\n{theirs}=={version} ", locked, "the installer's brain has the same")

    def test_the_reason_stands_at_the_pin(self):
        head = (REPO / "requirements.txt").read_text(encoding="utf-8").split("\ndavey==")[0][-900:]
        self.assertIn("silence", head)
        self.assertIn("#10548", head)


class TestTheImageDoesNotFetchCorporaAtImport(unittest.TestCase):
    """`unstructured` downloads two nltk corpora at IMPORT time unless told
    otherwise, so ingesting one .docx reaches the network from an application
    whose premise is that the models run locally — and it does it through the
    nltk Downloader, which is where CVE-2026-33236's path traversal was.

    Every assertion here is tied to the installed `unstructured`, not to a
    string this repo invented: if upstream renames the switch or changes which
    corpora it wants, these fail rather than leaving an image that silently
    starts downloading again.
    """

    @staticmethod
    def _tokenize_source() -> str:
        import unstructured.nlp.tokenize as tokenize
        return pathlib.Path(tokenize.__file__).read_text(encoding="utf-8")

    @staticmethod
    def _dockerfile() -> str:
        return (REPO / "Dockerfile").read_text(encoding="utf-8")

    def test_the_switch_is_the_one_unstructured_reads(self):
        source = self._tokenize_source()
        self.assertIn('os.getenv("AUTO_DOWNLOAD_NLTK"', source,
                      "unstructured no longer reads AUTO_DOWNLOAD_NLTK; the "
                      "Dockerfile is setting a variable nothing consults")
        self.assertIn("download_nltk_packages()", source)

    def test_the_download_still_happens_at_module_scope(self):
        """The reason this cannot be fixed by a guard at a call site: it runs on
        import, inside a module-level `if` on the environment variable, before
        any code of ours gets a turn."""
        import unstructured.nlp.tokenize as tokenize
        tree = ast.parse(pathlib.Path(tokenize.__file__).read_text(encoding="utf-8"))
        guarded = []
        for node in tree.body:                      # module scope only
            if not isinstance(node, ast.If):
                continue
            calls = [c for c in ast.walk(node) if isinstance(c, ast.Call)
                     and getattr(c.func, "id", None) == "download_nltk_packages"]
            names = [n.value for n in ast.walk(node)
                     if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            if calls and "AUTO_DOWNLOAD_NLTK" in names:
                guarded.append(node)
        self.assertTrue(
            guarded,
            "unstructured no longer downloads at import under an "
            "AUTO_DOWNLOAD_NLTK check; re-read whether the Dockerfile's "
            "bake-and-disable is still the right shape")

    def test_the_image_switches_it_off(self):
        self.assertIn("ENV AUTO_DOWNLOAD_NLTK=false", self._dockerfile())

    def test_the_image_bakes_exactly_what_unstructured_asks_for(self):
        """Whatever corpora unstructured downloads must be the ones baked, or
        the image has the switch off and the files missing — which is a
        LookupError from inside a loader on the first .docx."""
        source = self._tokenize_source()
        wanted = set(re.findall(r'nltk\.download\(\s*"([^"]+)"', source))
        self.assertTrue(wanted, "could not read which corpora unstructured wants")
        dockerfile = self._dockerfile()
        for corpus in sorted(wanted):
            with self.subTest(corpus=corpus):
                self.assertIn(corpus, dockerfile)

    def test_the_bake_is_not_allowed_to_fail_quietly(self):
        """Unlike the Whisper model above it, which degrades to no
        transcription. A missing corpus with the switch off is a crash in a
        loader, so the build has to fail where somebody is watching."""
        dockerfile = self._dockerfile()
        bake = dockerfile[dockerfile.index("ENV NLTK_DATA"):
                          dockerfile.index("ENV AUTO_DOWNLOAD_NLTK")]
        self.assertIn("nltk.download", bake)
        self.assertNotIn("|| true", bake)

    def test_the_baked_location_is_one_nltk_will_look_in(self):
        """unstructured's own check appends "nltk_data" to any path that does
        not already end in it, so the download_dir and NLTK_DATA have to agree
        with that."""
        dockerfile = self._dockerfile()
        [declared] = re.findall(r"ENV NLTK_DATA=(\S+)", dockerfile)
        self.assertTrue(declared.endswith("nltk_data"), declared)
        self.assertIn(f"download_dir='{declared}'", dockerfile)

    def test_the_knob_is_documented_where_the_others_are(self):
        """CONTRIBUTING asks for a README row per knob, and this one needs its
        caveat recorded: setting it false without the corpora breaks ingestion."""
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        row = [line for line in readme.splitlines()
               if line.startswith("| `AUTO_DOWNLOAD_NLTK`")]
        self.assertTrue(row, "AUTO_DOWNLOAD_NLTK has no README row")
        self.assertIn("LookupError", row[0])


class TestTheTwoDeclarationsDescribeTheSameSoftware(unittest.TestCase):
    """pyproject declares floors; requirements.txt pins the closure of them.

    CI now installs the floors UNDER the pins (`pip install -c
    requirements.txt -e ".[dev]"`), which only has a solution while every
    declaration admits its own pin. A floor raised above its pin, or a pin
    moved below its floor, would turn that into a ResolutionImpossible that
    reads like a registry problem rather than like the edit that caused it.

    This checks it from the two files, with no network and no install.
    """

    @staticmethod
    def _pins() -> dict:
        pins = {}
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line or "==" not in line:
                continue
            name, _, rest = line.partition("==")
            key = name.strip().lower().replace("_", "-").replace(".", "-")
            pins[key] = rest.split(";")[0].strip()
        return pins

    @staticmethod
    def _declarations():
        proj = _pyproject()["project"]
        groups = {"core": proj["dependencies"]}
        groups.update({name: reqs for name, reqs
                       in proj["optional-dependencies"].items() if name != "all"})
        for group, reqs in groups.items():
            for raw in reqs:
                if raw.startswith("misterfritz["):     # the [all] aggregate
                    continue
                yield group, raw

    def test_the_declarations_are_found(self):
        """So a restructure of pyproject cannot make the rest vacuous."""
        found = list(self._declarations())
        self.assertGreater(len(found), 40, found)
        self.assertGreater(len(self._pins()), 200)

    def test_every_declaration_admits_its_own_pin(self):
        from packaging.requirements import Requirement
        from packaging.version import Version
        pins = self._pins()
        for group, raw in self._declarations():
            requirement = Requirement(raw)
            key = requirement.name.lower().replace("_", "-").replace(".", "-")
            if key not in pins:
                continue                 # covered by the next test
            with self.subTest(group=group, declared=raw):
                self.assertIn(
                    Version(pins[key]), requirement.specifier,
                    f"pyproject's [{group}] asks for {raw!r} and the lock pins "
                    f"{key}=={pins[key]}. CI installs the first constrained by "
                    "the second, so these two cannot disagree.")

    def test_only_the_dev_tooling_floats_under_the_constraint(self):
        """Everything else must be pinned, or the constrained install is not
        actually installing the shipped closure. nh3 is a deliberate bounded
        range in both files and python-telegram-bot is the one dependency with
        no resolved version to pin (see the note at the end of the lock)."""
        unpinned = sorted(
            raw for _group, raw in self._declarations()
            if raw.split(";")[0].split("[")[0].strip().lower()
            .replace("_", "-").replace(".", "-")
            .split(">")[0].split("<")[0].split("=")[0].split("!")[0].split("~")[0]
            not in self._pins())
        self.assertEqual(
            unpinned,
            ["nh3>=0.3,<0.4", "pytest-asyncio>=0.24", "pytest-cov>=5.0",
             "pytest>=8.0", "python-telegram-bot>=20.0", "ruff>=0.6"],
            "something declared in pyproject has no pin in the lock, so a "
            "constrained install resolves it freely. Pin it, or add it here "
            "with a reason.")


class TestTheUnstructuredCeilingIsAChoiceWithACost(unittest.TestCase):
    """`unstructured>=0.18` was a bare floor, and bare floors resolve.

    It resolved to 0.27.25 while the lock pins 0.18.21, and the two are
    different software: 0.21.0 replaced nltk with spaCy, and from 0.21.2 the
    tokenizer downloads a spaCy model wheel from github.com into site-packages
    on first use, with no switch to stop it. That is what made four tests red.

    The ceiling that fixes it is not free, and this class is the record of the
    price. CVE-2026-71428 — an unauthenticated full-read SSRF through the
    `url=` argument of partition(), partition_html() and partition_md() — is
    fixed only in 0.24.0, so staying under 0.19 forecloses the fix. The reason
    that is acceptable is reachability, and reachability is a property of THIS
    code, not of the dependency. So it is asserted here rather than asserted
    once in a comment and trusted forever.
    """

    # The one part of unstructured this repo may touch directly, and why it
    # does not weaken the argument above: nlp.tokenize is punkt_tab and a POS
    # tagger over a string already in memory. It takes no URL and opens no
    # socket. preflight.py imports it to prove the Dockerfile's corpora bake
    # worked, which is the one thing only an in-image run can establish.
    MAY_IMPORT = {"unstructured.nlp.tokenize"}

    @staticmethod
    def _declaration() -> str:
        [spec] = [d for d in _pyproject()["project"]["dependencies"]
                  if d.lower().startswith("unstructured")]
        return spec

    @staticmethod
    def _imported_modules(node):
        """Every module an Import / ImportFrom node names, dotted."""
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            return [node.module]
        return []

    def test_the_declaration_is_bounded(self):
        from packaging.requirements import Requirement
        from packaging.version import Version
        specifier = Requirement(self._declaration()).specifier
        self.assertIn(Version("0.18.21"), specifier, "the lock's pin must be admitted")
        for excluded, why in (
                ("0.18.15", "below the CVE-2025-64712 file-write fix in 0.18.18"),
                ("0.21.0", "the spaCy rewrite"),
                ("0.27.25", "what the bare floor was resolving"),
        ):
            with self.subTest(version=excluded, why=why):
                self.assertNotIn(Version(excluded), specifier)

    def test_the_price_of_the_ceiling_is_written_beside_it(self):
        """A reader looking at a dependency report will find a 9.x SSRF behind
        a ceiling this project installed on purpose. The comment is where they
        find out that was known."""
        text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        note = text[:text.index('"unstructured>=')]
        tail = note[-2600:]
        # Each advisory WITH the release that fixes it: the id alone does not
        # tell a reader whether the bound is the reason they still have it.
        # Found by mutating the floor's sentence away and watching this hold.
        for claim in ("CVE-2026-71428", "0.24.0", "CVE-2025-64712", "0.18.18"):
            with self.subTest(claim=claim):
                self.assertIn(claim, tail)

    def test_nothing_in_this_repo_partitions_a_url(self):
        """The condition the ceiling rests on. unstructured's SSRF needs a URL
        to fetch, and every call here hands it a path from the watched folder.
        If URL partitioning ever lands, this fails and the ceiling has to go
        — which is the point: the exposure would be new, not the test."""
        offenders = []
        for path in sorted(REPO.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    # ast.Name only: a bare `partition(...)`, which is how
                    # unstructured's entry points are used. `x.partition(":")`
                    # is str.partition and appears all over identity parsing.
                    name = getattr(node.func, "id", None)
                    if name in ("partition", "partition_html", "partition_md"):
                        offenders.append(f"{path.name}:{node.lineno} {name}()")
                    continue
                for module in self._imported_modules(node):
                    if module.split(".")[0] != "unstructured":
                        continue
                    if module in self.MAY_IMPORT:
                        continue
                    offenders.append(f"{path.name}:{node.lineno} imports {module}")
        self.assertEqual(
            offenders, [],
            "something here now reaches unstructured's partitioning API. "
            "Re-read the ceiling on it in pyproject: CVE-2026-71428 is fixed "
            "only in 0.24.0, and the argument for not having that fix was that "
            "no code here can reach it. Add the module to MAY_IMPORT with a "
            "reason if it has no network path.")

    def test_the_loaders_are_still_called_with_a_path(self):
        """The other half of the same claim, about the two call sites that do
        reach unstructured, through langchain_community."""
        source = (REPO / "document_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and str(getattr(node.func, "id", "")).startswith("Unstructured")]
        self.assertEqual(len(calls), 2, "expected exactly the Word and Excel loaders")
        for call in calls:
            with self.subTest(line=call.lineno):
                self.assertTrue(call.args, "called with no positional argument")
                self.assertEqual(getattr(call.args[0], "id", None), "file_path")
                self.assertEqual([k.arg for k in call.keywords if k.arg == "url"], [])


class TestTheLockActuallyLocks(unittest.TestCase):
    """The file's stated job is "the pinned closure of those roots".

    A root whose own dependencies are missing is not a closure — pip resolves
    them at build time, so two builds of the same commit can differ. This
    caught faster-whisper's `av` and `ctranslate2`, which nothing else pulls in.
    """

    def test_faster_whisper_transitives_are_pinned(self):
        pinned = _requirements_names()
        self.assertIn("faster-whisper", pinned)
        for dep in ("av", "ctranslate2"):
            self.assertIn(
                dep, pinned,
                f"faster-whisper requires {dep} and nothing else pulls it in, "
                "so leaving it out means the lock does not lock.",
            )

    def test_no_unbounded_floors(self):
        """An UNBOUNDED floor lets two builds of the same commit resolve
        differently. A bounded range (nh3>=0.3,<0.4) is a deliberate choice —
        patch updates for a security package, no major bump — so it passes.
        Only `>=` with nothing above it is the oversight worth catching."""
        unbounded = []
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line or "==" in line:
                continue
            if any(op in line for op in (">=", ">", "~=")) and "<" not in line:
                unbounded.append(line)
        self.assertEqual(
            sorted(unbounded), ["python-telegram-bot>=20.0"],
            "a new unbounded floor appeared in the lock; pin it to the resolved "
            "version, give it an upper bound, or document why it cannot be pinned",
        )
    def test_zstandard_is_present_for_its_real_reason(self):
        """It is langsmith's, not faster-whisper's — an earlier header claimed
        the latter, which sent someone looking in the wrong place."""
        self.assertIn("zstandard", _requirements_names())
