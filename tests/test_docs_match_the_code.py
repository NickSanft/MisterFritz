"""Every knob the code reads, and every command it registers, is documented.

CONTRIBUTING asks for a README row per setting, and the README had drifted
badly: 49 of the 77 environment variables the code reads had no row, `.env.example`
was itself missing four, and the whole direct-message relay — six PRs, seven
knobs, a slash-command group and a context-menu entry — appeared nowhere. A
feature nobody can discover is close to one that does not exist.

Documentation rots quietly, so this checks it rather than asking anybody to
remember. The discovery rule is deliberately blunt: any SCREAMING_CASE string
literal in a call's first argument position, anywhere in a top-level module.
That catches `os.getenv`, `os.environ[...]` and every private helper that wraps
them — `_env_or_json`, `_at_least_one`, `_positive_int_env` — without this file
having to know their names, which is exactly how an earlier audit of mine
missed two.

The cost is a handful of false positives, listed in NOT_SETTINGS with reasons.
"""
import ast
import importlib.metadata
import re
import tomllib
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SCREAMING = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")

# SCREAMING_CASE first arguments that are not settings.
NOT_SETTINGS = {
    "BEGIN": "a SQL statement passed to sqlite3: gw2_achievements reads its index as one snapshot",
    "COMMIT": "likewise",
    "ROLLBACK": "likewise",
    "OPENBLAS_NUM_THREADS": "numpy's, set to 1 as he starts, unless the PC has it already",
    "OMP_NUM_THREADS": "OpenMP's: where the PC has it, his hearing's threads are as it says",
    "PATH": "the OS variable the exec scrub always forces through, not a knob",
    "APPDATA": "Windows' own folder for programs' settings: GOOGLE_MCP_CREDENTIALS_DIR's default is in it",
    "LOCALAPPDATA": "the OS per-user folder, not a knob: secret_box keeps the Guild Wars 2 secret in it",
    "RGB": "a PIL image mode",
    "RGBA": "likewise",
    "NFC": "a Unicode normalisation form: admin_panel keeps a document's name in it",
    "NFKC": "a Unicode normalisation form: image_guard reads a prompt in it",
    "NFKD": "a Unicode normalisation form: gw2_items folds item names with it",
    "DELIVERED": "how relay_message's answer begins",
    "GET": "an HTTP method: plex_client's, and the two after it",
    "POST": "likewise",
    "PUT": "likewise",
    "POSTED": "how create_poll's answer begins",
}

# Documented, but read by a dependency rather than by this code. Both are real
# settings an operator may need to set, so they get a README row anyway.
READ_BY_DEPENDENCIES = {
    "ANONYMIZED_TELEMETRY": "chromadb reads it from the environment itself",
    "AUTO_DOWNLOAD_NLTK": "unstructured reads it at import",
    "COQUI_TOS_AGREED": "coqui-tts reads it before it fetches XTTS",
}


def _settings_the_code_reads() -> dict:
    found: dict[str, set] = {}
    for path in sorted(REPO.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Call) and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    name = first.value
            # One he sets himself for what he uses is no setting of the owner's.
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str) \
                    and "environ" in ast.unparse(node.value):
                name = node.slice.value
            if name and SCREAMING.match(name) and name not in NOT_SETTINGS:
                found.setdefault(name, set()).add(path.name)
    return found


def _prose(text: str) -> str:
    """Markdown prose with its line wrapping collapsed.

    An assertion on a sentence must not depend on where the paragraph happened
    to wrap: "does not build or run the real image" was split across a newline
    and the test read as a missing claim rather than a formatting detail.
    """
    return " ".join(text.split())


def _documented_in_readme() -> set:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    return set(re.findall(r"^\|\s*`([A-Z][A-Z0-9_]*)`", readme, re.MULTILINE))


def _in_env_example() -> set:
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    return set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]*)=", text, re.MULTILINE))


class TestEverySettingIsDocumented(unittest.TestCase):
    def test_the_discovery_rule_still_finds_things(self):
        """So a refactor that moves every read behind something this rule
        cannot see fails here rather than silently passing."""
        found = _settings_the_code_reads()
        self.assertGreater(len(found), 50, sorted(found))
        for expected in ("DISCORD_BOT_TOKEN", "OLLAMA_HOST", "RELAY_ENABLED",
                         "AUDIT_LOG_MAX_BYTES", "LOG_LEVEL"):
            with self.subTest(setting=expected):
                self.assertIn(expected, found)

    def test_every_setting_has_a_readme_row(self):
        documented = _documented_in_readme()
        for name, modules in sorted(_settings_the_code_reads().items()):
            with self.subTest(setting=name, read_in=",".join(sorted(modules))):
                self.assertIn(
                    name, documented,
                    f"{name} is read by {sorted(modules)} and has no README row. "
                    "CONTRIBUTING asks for one per setting; if it is not a "
                    "setting, add it to NOT_SETTINGS with the reason.")

    def test_every_setting_is_in_env_example(self):
        """The file people copy to .env. A knob documented only in the README
        is one nobody discovers while editing their config."""
        in_example = _in_env_example()
        for name, modules in sorted(_settings_the_code_reads().items()):
            with self.subTest(setting=name):
                self.assertIn(name, in_example,
                              f"{name} is read by {sorted(modules)} and is not in "
                              ".env.example")

    def test_the_readme_documents_nothing_imaginary(self):
        """The other direction: a row for a setting nothing reads is worse than
        no row, because somebody will set it and expect an effect."""
        read = set(_settings_the_code_reads())
        for name in sorted(_documented_in_readme()):
            with self.subTest(setting=name):
                self.assertTrue(
                    name in read or name in READ_BY_DEPENDENCIES,
                    f"{name} has a README row but nothing reads it. If a "
                    "dependency does, say so in READ_BY_DEPENDENCIES.")


class TestEveryCommandIsDocumented(unittest.TestCase):
    """`/tell`, the whole `/relay` group and all of `/schedule` were missing
    from the command table. `/schedule` at least appeared in prose; the relay
    appeared nowhere at all."""

    @staticmethod
    def _registered() -> set:
        """Top-level command and group names, read from the decorators."""
        source = (REPO / "bot_commands.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = set()
        for node in ast.walk(tree):
            # app_commands.Group(name="relay", ...) at class scope; not a
            # subgroup (parent=gw2), whose name is no top-level command
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "Group" and not any(k.arg == "parent" for k in node.keywords):
                for keyword in node.keywords:
                    if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                        names.add(keyword.value.value)
            # @app_commands.command(name="tell", ...) on a method
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    if not isinstance(decorator, ast.Call):
                        continue
                    attribute = getattr(decorator.func, "attr", None)
                    if attribute != "command":
                        continue
                    owner = getattr(decorator.func.value, "id", None)
                    if owner not in (None, "app_commands"):
                        continue        # a subcommand of a group
                    for keyword in decorator.keywords:
                        if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                            names.add(keyword.value.value)
        return names

    def test_the_reader_finds_the_commands(self):
        registered = self._registered()
        self.assertGreater(len(registered), 10, sorted(registered))
        for expected in ("tell", "relay", "schedule", "forget", "workspace"):
            with self.subTest(command=expected):
                self.assertIn(expected, registered)

    # A command's name may hold a digit (/gw2): without one in the class,
    # /gw2 read as /gw, and was never found.
    def test_each_one_appears_in_the_readme(self):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        mentioned = set(re.findall(r"`/([a-z0-9_-]+)", readme))
        for name in sorted(self._registered()):
            with self.subTest(command=name):
                self.assertIn(name, mentioned,
                              f"/{name} is registered and never mentioned in the "
                              "README")

    def test_the_command_table_lists_them_rather_than_only_the_prose(self):
        """/schedule was in the troubleshooting text and the ROOT_USER row, but
        not in the table somebody reads to find out what the bot does."""
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        table = readme[readme.index("## Discord Slash Commands"):
                       readme.index("## System Requirements")]
        listed = set(re.findall(r"`/([a-z0-9_-]+)", table))
        for name in sorted(self._registered()):
            with self.subTest(command=name):
                self.assertIn(name, listed)


class TestTheRelayIsDiscoverable(unittest.TestCase):
    """Six PRs shipped it and the README did not contain the word. The point of
    these is not word-counting: each names something an operator cannot work
    out from the code without reading all of it."""

    @classmethod
    def setUpClass(cls):
        cls.readme = (REPO / "README.md").read_text(encoding="utf-8")

    def _section(self) -> str:
        """The feature section, sliced on WHOLE headings.

        Not `index("## Direct-message relay")`: that also matches inside the
        `### Relay settings` sub-heading of the configuration table, which made
        the slice start there and run through Identity. Three assertions below
        then passed against configuration rows rather than the section they
        were about — found by mutating the section away and watching them hold.
        """
        start = re.search(r"^## Direct-message relay$", self.readme, re.MULTILINE)
        self.assertIsNotNone(start, "the relay section heading is gone")
        rest = self.readme[start.end():]
        end = re.search(r"^## ", rest, re.MULTILINE)
        self.assertIsNotNone(end, "no heading follows the relay section")
        return rest[:end.start()]

    def test_it_has_a_section_of_its_own(self):
        self.assertRegex(self.readme, r"(?m)^## Direct-message relay$")

    def test_the_features_table_points_at_it(self):
        features = self.readme[self.readme.index("## Features"):
                               self.readme.index("## Discord Slash Commands")]
        self.assertIn("/tell", features)
        self.assertIn("#direct-message-relay", features)

    def test_it_says_that_it_is_on_by_default_and_how_to_turn_it_off(self):
        """The default flipped in aecfe90 while this still asserted "off by
        default", so it went on passing against a README that had stopped
        being true. It now asserts the switch an operator actually needs."""
        section = self._section()
        self.assertIn("on by default", section.lower())
        self.assertIn("RELAY_ENABLED=false", section)

    def test_it_explains_the_recipients_side(self):
        """The half a sender cannot discover: blocks, and that they outlast
        /forget all."""
        section = self._section()
        for claim in ("/relay block", "/forget all", "forget-blocks",
                      # Each of these is a specific promise the code makes and
                      # a sender cannot infer: that a block is resolved before
                      # anything is sent, that /tell answers identically either
                      # way so it cannot probe for one, and that deleting your
                      # own data does not re-arm somebody you refused.
                      "before anything is sent", "cannot be used to detect",
                      "does not re-arm"):
            with self.subTest(claim=claim):
                self.assertIn(claim, section)

    def test_it_names_the_retention_trap(self):
        """Retention shorter than the reply window leaves a message answerable
        after its body is gone, which validate_config warns about."""
        section = self._section()
        self.assertIn("RELAY_RETENTION_DAYS", section)
        self.assertIn("RELAY_REPLY_WINDOW_MIN", section)
        # Naming both is not enough: the trap is the RELATIONSHIP between them,
        # and that validate_config says so when they are inverted.
        self.assertIn("longer than the window", section)
        self.assertIn("validate_config", section)

    def test_the_master_switch_no_longer_claims_the_feature_is_unfinished(self):
        """.env.example said reply routing and /relay block "have not landed
        yet". Both shipped."""
        env = (REPO / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("have not landed yet", env)


# What the README's jobs table calls each event `on:` can declare. A new
# event raises KeyError in the test below, so whoever adds it names it here.
_EVENT_WORDS = {"push": "pushes", "pull_request": "pull requests",
                "schedule": "nightly", "workflow_dispatch": "manual"}
_EVENT_CLAUSE = re.compile(r"github\.event_name == '(\w+)'")


class TestTheReadmeDescribesThePipelineThatExists(unittest.TestCase):
    """It described one that has never run.

    "The CI workflow (.github/workflows/release.yml) builds the image on tag
    push, runs a smoke test, and triggers a canary rollout with a manual
    approval gate." All three clauses were false: four tags, four failures,
    every one in the build step, with jobs 2 and 3 skipped every time. "CI runs
    on every push" was false too — ci.yml restricts pushes to master. And
    local-sim was called a full canary pipeline simulation while building a
    thirteen-line mock image.

    Prose rots, so these tie the claims to the files. Not word-counting: each
    one is something a reader would act on and get wrong.
    """

    @classmethod
    def setUpClass(cls):
        cls.readme = (REPO / "README.md").read_text(encoding="utf-8")
        cls.ci = yaml.safe_load(
            (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))

    def test_the_triggers_it_names_are_the_triggers_ci_declares(self):
        """`on:` is the whole claim. Saying "every push" when pushes are
        filtered to one branch sends somebody looking for a run that was never
        going to happen."""
        # yaml parses a bare `on` key as the boolean True.
        triggers = self.ci.get("on") or self.ci.get(True)
        for branch in triggers["push"]["branches"]:
            with self.subTest(branch=branch):
                self.assertIn(f"`{branch}`", self.readme)
        # Derived from the keys rather than a list written here, which is what
        # let a mutation add `issue_comment:` with the README none the wiser.
        for event in triggers:
            with self.subTest(event=event):
                self.assertTrue(
                    event in _prose(self.readme)
                    or event.replace("_", " ") in _prose(self.readme),
                    f"ci.yml runs on `{event}` and the README does not say so")

    def test_every_job_in_ci_is_named_in_the_readme(self):
        """Including the nightly image build, which is the only thing in this
        repository that builds the Dockerfile at all."""
        for job in self.ci["jobs"].values():
            with self.subTest(job=job["name"]):
                self.assertIn(job["name"], self.readme)

    def test_each_jobs_runs_on_cell_is_the_events_it_runs_on(self):
        """core + dev's row said "pushes, pull requests" while the job, with
        no `if:`, also ran nightly and on every manual run, and nothing here
        noticed. A job with no `if:` runs on every `on:` event; one with an
        `if:` runs on the events its `github.event_name == '...'` clauses
        name. Any other condition is refused rather than guessed at."""
        lines = self.readme.splitlines()
        start = lines.index("| Job | Installs | Runs on |") + 2
        rows = {}
        for line in lines[start:]:
            if not line.startswith("|"):
                break
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0].strip("`")] = cells[-1]
        triggers = self.ci.get("on") or self.ci.get(True)
        for job in self.ci["jobs"].values():
            with self.subTest(job=job["name"]):
                self.assertIn(job["name"], rows, "no row in the jobs table")
                condition = job.get("if")
                if condition is None:
                    events = list(triggers)
                else:
                    clauses = [clause.strip() for clause in condition.split("||")]
                    events = [match.group(1) for clause in clauses
                              for match in [_EVENT_CLAUSE.fullmatch(clause)] if match]
                    self.assertEqual(len(events), len(clauses),
                                     f"cannot read this `if:`: {condition!r}")
                    self.assertLessEqual(set(events), set(triggers), condition)
                said = {part.strip() for part in rows[job["name"]].split(",")}
                self.assertEqual(said, {_EVENT_WORDS[event] for event in events})

    def test_it_says_which_dependency_set_each_job_installs(self):
        """The distinction that cost four days of red: one job resolves the
        floors, the other is constrained to the lock, and which is which is the
        only thing that makes a failure in either interpretable."""
        self.assertIn("-c requirements.txt", self.readme)
        self.assertIn("UNCONSTRAINED", self.readme)

    def test_the_boot_check_is_documented_because_it_is_runnable_by_hand(self):
        main = (REPO / "main_discord.py").read_text(encoding="utf-8")
        self.assertIn('"--preflight"', main, "the flag has gone")
        self.assertIn("--preflight", self.readme,
                      "an operator can run this against any build and nothing "
                      "tells them so")
        # A runnable invocation, not just the word. Prose about a flag nobody
        # can copy is how `/schedule` ended up documented everywhere except
        # where somebody would look for it.
        blocks = re.findall(r"```bash\n(.*?)```", self.readme, re.DOTALL)
        self.assertTrue(
            any("--preflight" in block and "docker run" in block
                for block in blocks),
            "the README mentions --preflight but shows no command that runs it")

    def test_it_does_not_claim_the_release_pipeline_has_worked(self):
        """It has not, once, and somebody debugging a failed tag push needs to
        know that before they start bisecting their own change."""
        section = self.readme[self.readme.index("release.yml`"):]
        section = section[:section.index("## Troubleshooting")]
        self.assertIn("never completed a run", _prose(section))

    def test_the_local_simulation_says_what_it_builds(self):
        """It builds local-sim/Dockerfile.mock. Read as a simulation of the
        deployment, that is honest; read as de-risking the release of this
        bot, it is not, and the name invited the second reading."""
        section = self.readme[self.readme.index("## Local DevOps Simulation"):]
        section = section[:section.index("### Production Kubernetes")]
        self.assertIn("Dockerfile.mock", section)
        self.assertIn("does not build or run the real image", _prose(section))
        self.assertNotIn("Full canary pipeline simulation", _prose(self.readme))


# What the walkthrough puts in italics that is not the desk's own words.
NOT_THE_DESKS = {
    "Unattended mode": "Tailscale's setting, on Tailscale's own menu",
}


class TestTheAnotherPCWalkthroughIsTheDesks(unittest.TestCase):
    """A walkthrough is followed word for word, on a PC with no repo to read,
    so a label it names that the desk no longer shows strands whoever follows
    it. Each *label* in it is a string the desk's page has, each Settings ›
    section one the desk lists and shows by that name, and the log line it
    quotes the brain's."""

    @classmethod
    def setUpClass(cls):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        start = re.search(r"^### Another PC, step by step$", readme, re.MULTILINE)
        assert start, "the walkthrough's heading is gone"
        rest = readme[start.end():]
        cls.section = rest[:re.search(r"^#", rest, re.MULTILINE).start()]
        cls.desk = "\n".join(
            f.read_text(encoding="utf-8")
            for f in sorted((REPO / "desktop" / "src").rglob("*"))
            if f.suffix in {".ts", ".tsx"} and ".test." not in f.name)

    def test_its_labels_are_the_desks(self):
        labels = set(re.findall(r"(?<!\*)\*([^*\n]+)\*(?!\*)", self.section))
        self.assertLessEqual(
            {"Connect his brain", "Where his brain is", "Connect",
             "Fetch his voice", "Who he is to it"}, labels,
            "the steps no longer name the desk's labels this reads")
        # A screen reader's label isn't the one on the screen.
        shown = re.sub(r'aria-?[Ll]abel="[^"]*"', "", self.desk)
        for label in sorted(labels - set(NOT_THE_DESKS)):
            with self.subTest(label=label):
                self.assertIn(f'"{label}"', shown,
                              f"the walkthrough names *{label}*, which the "
                              "desk doesn't show")

    def test_its_settings_sections_are_the_desks(self):
        api = (REPO / "desktop/src/control/api.ts").read_text(encoding="utf-8")
        listed = re.search(r"export const SECTIONS = \[([^\]]*)\]", api)
        self.assertIsNotNone(listed, "api.ts no longer lists SECTIONS")
        shown = set(re.findall(r'"(\w+)"', listed.group(1)))
        named = set(re.findall(r"Settings › (\w+)", self.section))
        self.assertLessEqual({"Brain", "Voice"}, named)
        for name in sorted(named):
            with self.subTest(section=name):
                self.assertIn(name.lower(), shown)
                # The name the window shows, which needn't be the id (data's
                # is "Documents & data").
                self.assertIn(f'{name.lower()}: {{ name: "{name}"', self.desk)

    def test_the_log_line_it_quotes_is_the_brains(self):
        said = re.search(r"`Desktop companion also at (\S+) \(COMPANION_BIND\)`",
                         self.section)
        self.assertIsNotNone(said, "the walkthrough no longer quotes the log")
        self.assertRegex(said.group(1), r"^ws://[\d.]+:8001/companion$")
        brain = (REPO / "companion_bind.py").read_text(encoding="utf-8")
        self.assertIn('"Desktop companion also at %s (COMPANION_BIND)"', brain)
        self.assertIn('return f"ws://', brain, "url() no longer gives a ws:// address")


class TestWhoGetsTheWordsOfASearch(unittest.TestCase):
    """The README said DuckDuckGo, which had one search in seven. Read from
    the package as text: imported, it looks for the network. It says who the
    pinned ddgs asks, which is what he ships with and what the README's
    commands install; a newer one (CI's job with every extra) may ask others,
    and the README is held to those once the pin moves."""

    def engines(self):
        try:
            files = importlib.metadata.files("ddgs") or []
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("ddgs isn't installed here")
        [pinned] = re.findall(r"(?m)^ddgs==(\S+)", (REPO / "requirements.txt").read_text(encoding="utf-8"))
        if importlib.metadata.version("ddgs") != pinned:
            self.skipTest(f"the README is about ddgs {pinned}, the pinned one")
        for file in files:
            if file.parent.name != "engines" or file.suffix != ".py":
                continue
            source = file.locate().read_text(encoding="utf-8")
            of_text = re.search(r'(?m)^    category = "text"', source)
            if of_text and not re.search(r"(?m)^    disabled = True", source):
                priority = re.search(r"(?m)^    priority = ([\d.]+)", source)
                yield re.search(r'(?m)^    name = "(\w+)"', source)[1], float(priority[1]) if priority else 1.0

    def test_the_readme_names_all_that_ddgs_may_ask(self):
        engines = dict(self.engines())
        self.assertGreater(len(engines), 5)
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        said = readme.split("\n## Web search\n", 1)[1].split("\n---\n", 1)[0]
        each_time, some = said.split("Each search goes to", 1)[1].split("They get the words", 1)[0].split("to one or more of")
        self.assertEqual({name for name in engines if name in each_time.lower()},
                         {name for name, priority in engines.items() if priority > 1})
        self.assertEqual(set(re.findall(r"[a-z]+", some.lower())) & set(engines),
                         {name for name, priority in engines.items() if priority == 1})

    def test_and_he_names_none_himself(self):
        source = (REPO / "agent_tools.py").read_text(encoding="utf-8")
        self.assertIn("DDGS().text(text_to_search, max_results=5)", source, "with a backend the README is wrong")


class TestTheInstallCommandsWork(unittest.TestCase):
    """The README's own steps failed on the Python its link gives, put a torch
    without CUDA in the place of the one it had just had installed, and called
    the whole lock, GPU stack and all, a core without torch (plan 27)."""

    # Wherever somebody is told what to type.
    TOLD = ("README.md", "CONTRIBUTING.md", "scripts/setup.py", "speech.py", "image_guard.py", "discord_voice.py")
    HIM = re.compile(r"""pip install ((?:-\S+ (?:requirements\.txt )?)*)\\?["']?\.(?=[\s`"'\\\[]|$)""", re.M)

    def setUp(self):
        self.text = {name: (REPO / name).read_text(encoding="utf-8") for name in self.TOLD}
        with open(REPO / "pyproject.toml", "rb") as f:
            self.project = tomllib.load(f)["project"]

    def test_he_is_installed_at_the_versions_he_ships_with(self):
        """Without the lock, `.[image]` takes the newest xformers, and with it
        another torch."""
        for name, text in self.text.items():
            with self.subTest(name):
                found = [match[1] for match in self.HIM.finditer(text)]
                self.assertTrue(found, "it tells nobody how, so it needn't be in TOLD")
                self.assertEqual(set(found), {"-c requirements.txt -e "})

    def test_the_core_isnt_the_whole_lock(self):
        """`-r requirements.txt` is, torch and all: 8.5 GiB of it on Linux."""
        option_a = self.text["README.md"].split("### Option A")[1].split("### Option B")[0]
        first = option_a.split("```bash")[1].split("```")[0]
        self.assertEqual(re.findall(r"pip install .*", first), ["pip install -c requirements.txt -e ."])

    def test_the_torch_it_names_is_where_it_says(self):
        """Each of PyTorch's indexes stops at some version: cu121, which this
        gave, at 2.5.1. When the pin moves, look that these two have the new
        one, for each Python he can be installed on, and only then change it."""
        self.assertEqual(set(re.findall(r"download\.pytorch\.org/whl/(\w+)", self.text["README.md"])), {"cu128", "cpu"})
        self.assertRegex((REPO / "requirements.txt").read_text(encoding="utf-8"), r"(?m)^torch==2\.9\.1\b")

    def test_the_torch_it_names_is_the_one_he_is_pinned_to(self):
        lock = dict(re.findall(r"(?m)^(torch(?:vision|audio)?)==(\S+)", (REPO / "requirements.txt").read_text(encoding="utf-8")))
        self.assertEqual(len(lock), 3)
        commands = re.findall(r"pip install [^`\n]*download\.pytorch\.org\S*", self.text["README.md"])
        self.assertGreater(len(commands), 2)
        for command in commands:
            with self.subTest(command):
                self.assertEqual(dict(re.findall(r"(torch\w*)==(\S+)", command)), lock)

    def test_the_pythons_it_names_are_the_ones_he_can_be_installed_on(self):
        allowed = re.fullmatch(r">=3\.(\d+),<3\.(\d+)", self.project["requires-python"])
        first, after = map(int, allowed.groups())
        every = [f"3.{minor}" for minor in range(first, after)]
        self.assertIn(f"### 1. Python {' or '.join(every)}\n", self.text["README.md"])
        self.assertIn(f"Not 3.{after} or later yet", self.text["README.md"])
        for name in ("README.md", "CONTRIBUTING.md"):
            made = re.findall(r"(\S+(?: -\S+)?) -m venv", self.text[name])
            with self.subTest(name):
                self.assertTrue(made)
                self.assertLessEqual(set(made), {f"{how}{one}" for one in every for how in ("py -", "python")},
                                     "a bare `python` is whichever comes first, and python.org's button gives one too new")
        self.assertIn(f"MIN_PYTHON = (3, {first})\nTOO_NEW = (3, {after})", self.text["scripts/setup.py"])


if __name__ == "__main__":                    # pragma: no cover
    unittest.main()
