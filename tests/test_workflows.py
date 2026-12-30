"""What the CI and release workflows are allowed to do, and what they run.

Neither question had an answer in the files. `ci.yml` declared no permissions at
all, so its token was whatever the repository settings happened to say — and it
runs code from the pull request head: `pip install -e` executes the PR's build
backend and pytest imports its conftest. In `release.yml` only the build job
declared any, so the smoke test and the canary deploy inherited the default,
and the canary job is the one holding cluster credentials.

Every action was also on a moving tag. `v4` is a pointer: whoever controls the
action's repository can re-point it, and the next run would execute whatever it
pointed at — with the token, and in the release workflow alongside a kubeconfig.
"""
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO / ".github/workflows").glob("*.yml"))

# A commit, not a tag or a branch.
PINNED = re.compile(r"^[0-9a-f]{40}$")

# What has to be writable, and the one job of each workflow that needs it:
# pushing the image to GHCR, and drafting the installer's release with its
# attestation.
EXPECTED_WRITERS = {
    ("release.yml", "build"): {"packages"},
    ("installer.yml", "release"): {"contents", "id-token", "attestations"},
}


def _parsed(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _jobs(path: Path) -> dict:
    return _parsed(path).get("jobs") or {}


class TestEveryWorkflowSaysWhatItMayDo(unittest.TestCase):
    def test_there_are_workflows_to_check(self):
        """So a rename cannot make this file vacuously pass."""
        self.assertTrue(WORKFLOWS)
        self.assertIn("ci.yml", [p.name for p in WORKFLOWS])
        self.assertIn("release.yml", [p.name for p in WORKFLOWS])
        self.assertIn("installer.yml", [p.name for p in WORKFLOWS])

    def test_no_job_inherits_the_repository_default(self):
        """Declared at workflow level or on the job itself; `{}` counts, absent
        does not."""
        for path in WORKFLOWS:
            workflow = _parsed(path)
            at_workflow_level = "permissions" in workflow
            for name, job in (workflow.get("jobs") or {}).items():
                with self.subTest(workflow=path.name, job=name):
                    self.assertTrue(
                        at_workflow_level or "permissions" in job,
                        f"{path.name}:{name} runs with whatever the repository "
                        "default is")

    def test_only_what_publishes_may_write_anything(self):
        for path in WORKFLOWS:
            workflow = _parsed(path)
            scopes = {}
            if isinstance(workflow.get("permissions"), dict):
                scopes[(path.name, "<workflow>")] = workflow["permissions"]
            for name, job in (workflow.get("jobs") or {}).items():
                if isinstance(job.get("permissions"), dict):
                    scopes[(path.name, name)] = job["permissions"]
            for where, declared in scopes.items():
                writable = {scope for scope, level in declared.items()
                            if level == "write"}
                with self.subTest(where=where):
                    self.assertEqual(writable, EXPECTED_WRITERS.get(where, set()),
                                     f"{where} may write {sorted(writable)}")

    def test_the_credential_holding_job_may_do_nothing_here(self):
        """canary-deploy has no checkout and no action: it talks to the cluster
        with KUBECONFIG_B64. The job holding credentials should be the one able
        to do least with the repository."""
        job = _jobs(REPO / ".github/workflows/release.yml")["canary-deploy"]
        self.assertEqual(job.get("permissions"), {})

    def test_the_pull_request_workflow_is_read_only(self):
        """It runs PR-head code, which is the one place an escalation would be
        somebody else's to trigger."""
        workflow = _parsed(REPO / ".github/workflows/ci.yml")
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})


class TestEveryActionIsPinnedToACommit(unittest.TestCase):
    @staticmethod
    def _uses(path: Path):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip().lstrip("- ")
            if stripped.startswith("uses:"):
                yield number, stripped[len("uses:"):].strip()

    def test_nothing_runs_from_a_moving_tag(self):
        found = 0
        for path in WORKFLOWS:
            for number, spec in self._uses(path):
                found += 1
                reference = spec.split("#")[0].strip().split("@")[-1]
                with self.subTest(workflow=path.name, line=number, uses=spec):
                    self.assertTrue(
                        PINNED.match(reference),
                        f"{path.name}:{number} runs {reference!r}, which whoever "
                        "owns that action can re-point")
        self.assertGreater(found, 0, "no `uses:` lines found at all")

    # vMAJOR.MINOR at least. `# v4` was what every pin here carried, and it
    # cannot answer the only question a reader has — is this current? —
    # because the major has not moved in two years while the actions behind it
    # went from Node 20 to Node 24.
    EXACT = re.compile(r"^v\d+\.\d+(\.\d+)?$")

    def test_each_pin_says_exactly_which_version_it_is(self):
        """A bare 40-character hash tells a reader nothing about whether it is
        current, and `# v4` tells them almost nothing: it is a moving major,
        so it stays true while the pin rots underneath it. The comment is the
        only thing that makes these reviewable."""
        for path in WORKFLOWS:
            for number, spec in self._uses(path):
                with self.subTest(workflow=path.name, line=number, uses=spec):
                    self.assertIn("#", spec,
                                  "pinned with no version comment beside it")
                    comment = spec.split("#", 1)[1].strip()
                    self.assertRegex(
                        comment, self.EXACT,
                        f"{path.name}:{number} says {comment!r}. Give the exact "
                        "release the SHA came from, so the next reader can tell "
                        "whether it has moved.")

    def test_the_convention_is_explained_once_per_workflow(self):
        """Otherwise the next person to add a step copies a tag, and the pins
        rot into a mixed set that looks deliberate."""
        for path in WORKFLOWS:
            with self.subTest(workflow=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertIn("moving pointer", text)

class TestTheTestedEnvironmentIsTheShippedOne(unittest.TestCase):
    """CI installed pyproject's floors; the Dockerfile installs the lock. For
    four days that difference made the suite red on a commit that touched
    neither file.

    `unstructured>=0.18` resolved to 0.27.25, and unstructured 0.21.0 replaced
    nltk with spaCy. Three tests that read the INSTALLED tokenizer's source to
    check the Dockerfile's corpora bake were therefore reading a module that no
    longer mentions nltk, and a fourth asked importlib for the version of a
    package the floors no longer install at all. The assertions were right. The
    environment was not the one they were written about, and nothing said so.

    These are about the pipeline, not about the packages: that the job which
    gates a push installs the pinned closure, and that the nightly job does
    NOT, because resolving the floors freely is how drift like this surfaces.
    """

    CI = REPO / ".github/workflows/ci.yml"

    @classmethod
    def setUpClass(cls):
        cls.jobs = _jobs(cls.CI)

    @staticmethod
    def _install_step(job) -> dict:
        [step] = [s for s in job["steps"]
                  if "pip install" in str(s.get("run", ""))]
        return step

    def test_the_push_path_installs_under_the_lock(self):
        step = self._install_step(self.jobs["test"])
        self.assertIn(
            "-c requirements.txt", step["run"],
            "the job that gates every push resolves pyproject's floors, so it "
            "tests whatever PyPI offers today rather than what the Dockerfile "
            "installs. Constrain it to the lock.")

    def test_the_nightly_job_is_left_unconstrained_on_purpose(self):
        """The other half. Constraining both would make the floors
        unobserved, and an unobserved floor is how this happened."""
        step = self._install_step(self.jobs["full-deps"])
        self.assertNotIn("-c requirements.txt", step["run"])
        self.assertIn('-e ".[all]"', step["run"])

    def test_the_nightly_job_is_not_on_the_push_path(self):
        """Because it is the one allowed to go red on somebody else's release.
        If it ever gates a push, drift stops being information and starts
        being a blocked merge."""
        condition = self.jobs["full-deps"]["if"]
        self.assertIn("schedule", condition)
        self.assertIn("workflow_dispatch", condition)

    def test_the_pip_cache_key_notices_a_lock_change(self):
        """It was keyed on pyproject alone, so editing requirements.txt
        reused a cache built from different pins."""
        [setup] = [s for s in self.jobs["test"]["steps"]
                   if "setup-python" in str(s.get("uses", ""))]
        key = setup["with"]["cache-dependency-path"]
        for name in ("pyproject.toml", "requirements.txt"):
            with self.subTest(file=name):
                self.assertIn(name, key)

    def test_the_corpora_download_is_off_in_the_nightly_job_too(self):
        """It resolves the floors, and the floors are now bounded to the nltk
        era (see the note at the declaration in pyproject), so it lands on an
        unstructured that downloads at import just like the pinned one."""
        [step] = [s for s in self.jobs["full-deps"]["steps"]
                  if "pytest" in str(s.get("run", ""))]
        self.assertEqual(step["env"].get("AUTO_DOWNLOAD_NLTK"), "false")

    def test_the_corpora_download_is_off_where_the_lock_is_installed(self):
        """unstructured 0.18.21 calls nltk.download() at module scope unless
        AUTO_DOWNLOAD_NLTK is false, and tests/test_packaging.py imports that
        module. Under the constraint CI gets that unstructured, so without this
        every run reaches the network inside a `quiet=True` call that says
        nothing when it fails. The image sets the same variable."""
        [step] = [s for s in self.jobs["test"]["steps"]
                  if "pytest" in str(s.get("run", ""))]
        self.assertEqual(step["env"].get("AUTO_DOWNLOAD_NLTK"), "false")


    def test_the_brain_is_tested_on_windows_as_it_is_on_linux(self):
        """Every installed Fritz runs there, and no job did: ten tests were
        skipped on GitHub, and what he does another way on Windows was tried
        by whoever had one (plan 27)."""
        linux, windows = self.jobs["test"], self.jobs["brain-on-windows"]
        self.assertEqual(windows["runs-on"], "windows-latest")
        self.assertEqual(self._install_step(windows), self._install_step(linux))
        [there], [here] = ([s for s in job["steps"] if "pytest" in str(s.get("run", ""))] for job in (windows, linux))
        self.assertIn("pytest tests/", there["run"])
        self.assertEqual(there["env"], here["env"])
        steps = [str(s.get("run") or s.get("uses")) for s in windows["steps"]]
        self.assertEqual(steps[0], "git config --global core.autocrlf false")
        self.assertIn("actions/checkout@", steps[1])
        self.assertEqual(windows["if"], self.jobs["full-deps"]["if"])


    def test_the_public_log_doesnt_say_which_advisories_are_open(self):
        [ask] = [s["run"] for s in self.jobs["advisories"]["steps"] if "run" in s]
        self.assertEqual(ask, "python scripts/check_advisories.py --count")
        self.assertEqual(self.jobs["advisories"]["if"], self.jobs["full-deps"]["if"])


class TestABuildThatExportsACacheCanExportACache(unittest.TestCase):
    """Four tagged releases, four failures, no image ever pushed — and the
    cause was two lines of cache configuration with no builder behind them.

    buildx's default driver on a GitHub runner is `docker`, the BuildKit inside
    dockerd, which reports CacheExport=false unless the containerd image store
    is on. buildx validates `cache-to` against the driver's features while it
    assembles the solve options, before it ever reads the Dockerfile, so the
    build died in one to three seconds with a single line of stderr. The step
    list of all four runs contains no "Set up Docker Buildx".

    The assertion is conditional on exporting a cache, so the last test here
    keeps it from passing because nothing does.
    """

    @staticmethod
    def _steps(job) -> list:
        return job.get("steps") or []

    def _exporting_jobs(self):
        for path in WORKFLOWS:
            for name, job in _jobs(path).items():
                steps = self._steps(job)
                exporters = [index for index, step in enumerate(steps)
                             if "cache-to" in str(step.get("with") or {})]
                if exporters:
                    yield path.name, name, steps, exporters

    def test_every_cache_exporting_job_sets_up_a_builder(self):
        for workflow, job, steps, _at in self._exporting_jobs():
            with self.subTest(workflow=workflow, job=job):
                self.assertTrue(
                    any("setup-buildx-action" in str(step.get("uses") or "")
                        for step in steps),
                    f"{workflow}:{job} passes cache-to with no "
                    "docker/setup-buildx-action step, so buildx runs on the "
                    "docker driver and rejects the export before building "
                    "anything")

    def test_the_builder_is_set_up_before_the_build_that_needs_it(self):
        """Steps run in order; a builder created afterwards is not the one the
        build used."""
        for workflow, job, steps, exporters in self._exporting_jobs():
            builder = [index for index, step in enumerate(steps)
                       if "setup-buildx-action" in str(step.get("uses") or "")]
            with self.subTest(workflow=workflow, job=job):
                self.assertTrue(builder)
                self.assertLess(min(builder), min(exporters))

    def test_something_actually_exports_a_cache(self):
        """Otherwise the two tests above hold over an empty set, which is how a
        conditional guard quietly stops guarding."""
        found = [(workflow, job) for workflow, job, _s, _a in self._exporting_jobs()]
        self.assertEqual(found, [("release.yml", "build")], found)


class TestTheSmokeTestCouldEverHavePassed(unittest.TestCase):
    """It could not, for three independent reasons, and it has never run —
    the build job has failed on every tagged release, so job 2 was skipped
    every time.

    1. It asked for `ghcr.io/NickSanft/MisterFritz`, built by hand from
       `IMAGE_NAME: ${{ github.repository }}`. metadata-action lowercases the
       names it pushes, so the registry holds `nicksanft/misterfritz`; and an
       OCI repository name may not contain uppercase at all, so docker rejects
       that string before contacting the registry.
    2. It asked for tag `sha-<40 characters>`, while `type=sha` produces the
       SHORT sha. That tag has never existed.
    3. It passed `python local-sim/mock_fritz.py` to an image whose exec-form
       ENTRYPOINT APPENDS arguments rather than replacing them, so the command
       was `python main_discord.py python local-sim/mock_fritz.py` and
       main_discord read none of it. It booted the real bot, failed the Discord
       login on a placeholder token, and was gone before the curl.
    """

    RELEASE = REPO / ".github/workflows/release.yml"

    @classmethod
    def setUpClass(cls):
        cls.jobs = _jobs(cls.RELEASE)
        cls.smoke = cls.jobs["test-image"]
        cls.runs = [step for step in cls.smoke["steps"] if "run" in step]

    def test_the_build_publishes_a_reference_rather_than_a_list_of_tags(self):
        """`steps.meta.outputs.tags` is newline-separated — four tags for a
        semver push — so it could never be interpolated into a shell
        command. Nothing read it, which is the only reason that was not a
        fourth bug."""
        image = self.jobs["build"]["outputs"]["image"]
        self.assertNotIn("meta.outputs.tags", image)
        self.assertIn("steps.reference.outputs.image", image)

    def test_the_reference_is_lowercased_and_pinned_to_a_digest(self):
        [step] = [s for s in self.jobs["build"]["steps"]
                  if s.get("id") == "reference"]
        self.assertIn("tr '[:upper:]'", step["run"],
                      "github.repository is mixed case and a repository name "
                      "may not be")
        self.assertIn("steps.push.outputs.digest", str(step["env"]),
                      "pin the digest, so the job that boots the image and the "
                      "job that deploys it get the same bytes")

    def test_the_build_step_is_identified_so_its_digest_can_be_read(self):
        [build] = [s for s in self.jobs["build"]["steps"]
                   if "build-push-action" in str(s.get("uses", ""))]
        self.assertEqual(build.get("id"), "push")

    def test_the_smoke_test_boots_the_image_through_its_own_entrypoint(self):
        """The step that SUPPLIES configuration, specifically: asserting over
        every run script joined together let the real boot be changed while the
        no-configuration check kept the word `--preflight` in the file."""
        [boot] = [step for step in self.runs
                  if "-e DISCORD_BOT_TOKEN" in step["run"]]
        self.assertIn("--preflight", boot["run"])
        commands = " ".join(step["run"] for step in self.runs)
        self.assertNotIn("--entrypoint", commands,
                         "overriding the entrypoint tests a program the image "
                         "does not start with")
        self.assertNotIn("mock_fritz", commands,
                         "the mock shares nothing with the application except "
                         "metric names, so it can pass against a broken image")

    def test_it_names_the_image_the_build_job_published(self):
        for step in self.runs:
            with self.subTest(step=step.get("name")):
                self.assertIn("needs.build.outputs.image", str(step.get("env") or {}))
                self.assertNotIn("IMAGE_NAME", step["run"])
                self.assertNotIn("github.sha", step["run"])

    def test_the_reference_reaches_the_shell_through_the_environment(self):
        """Not interpolated into the script. A value with a newline in it
        would otherwise become additional shell commands."""
        for step in self.runs:
            with self.subTest(step=step.get("name")):
                self.assertIn('"$IMAGE"', step["run"])

    def test_it_proves_the_image_carries_no_configuration_of_its_own(self):
        """.dockerignore excludes .env and config.json, so with neither
        variable set validate_config must refuse to boot. A pass there means
        somebody baked a config.json in, and every container is carrying a
        token."""
        [negative] = [step for step in self.runs
                      if "exit 1" in step["run"] and "if docker run" in step["run"]]
        self.assertNotIn("-e DISCORD_BOT_TOKEN", negative["run"],
                         "the point is that it runs with NO configuration")
        self.assertIn("dockerignore", negative["run"].lower())

    def test_it_is_allowed_to_pull_what_the_build_job_pushed(self):
        """An explicit permissions block sets every scope it does not name to
        none, and a newly published GHCR package is private by default."""
        self.assertEqual(self.smoke["permissions"], {"packages": "read"})
        self.assertTrue(any("login-action" in str(step.get("uses", ""))
                            for step in self.smoke["steps"]),
                        "nothing logs in, so a private package cannot be pulled")

    def test_there_is_no_waiting_on_a_sleep(self):
        """`sleep 5` was shorter than the image's own import time, so even a
        working container might not have been listening yet. preflight probes
        in-process and needs no window at all."""
        for step in self.runs:
            with self.subTest(step=step.get("name")):
                self.assertNotIn("sleep", step["run"])


class TestNothingBuildsAnImageReferenceByHand(unittest.TestCase):
    """`IMAGE_NAME: ${{ github.repository }}` is `NickSanft/MisterFritz`, and
    an OCI repository name is lowercase-only — `path-component` is
    `alpha-numeric [separator alpha-numeric]*` where `alpha-numeric` is
    `[a-z0-9]+`, and the reference parser returns "repository name must be
    lowercase" rather than looking anything up.

    metadata-action lowercases the names it pushes, so the registry is right
    and every hand-built reference was wrong. Two jobs did it: the smoke test,
    which has never run, and the canary, which hands the result to `kubectl
    argo rollouts set image`. The second is the one that would have reached a
    cluster.

    The rule is about the shape, because the next reference somebody writes by
    hand will have the same defect: a script that mentions IMAGE_NAME must
    lowercase it.
    """

    @staticmethod
    def _run_steps():
        for path in WORKFLOWS:
            for job, definition in _jobs(path).items():
                for step in definition.get("steps") or []:
                    if "run" in step:
                        yield path.name, job, step

    def test_the_rule_has_something_to_check(self):
        self.assertGreater(len(list(self._run_steps())), 5)

    def test_a_script_that_names_the_repository_lowercases_it(self):
        for workflow, job, step in self._run_steps():
            script = step["run"]
            mentioned = "IMAGE_NAME" in script or "IMAGE_NAME" in str(step.get("env") or {})
            if not mentioned:
                continue
            with self.subTest(workflow=workflow, job=job, step=step.get("name")):
                self.assertIn(
                    "tr '[:upper:]'", script,
                    f"{workflow}:{job} builds a registry reference from "
                    "github.repository without lowercasing it, which is not a "
                    "parseable reference at all")

    def test_no_script_asks_for_a_tag_named_after_the_full_commit_sha(self):
        """`type=sha` publishes the SHORT sha. `sha-${{ github.sha }}` names a
        tag that has never existed and cannot."""
        for workflow, job, step in self._run_steps():
            with self.subTest(workflow=workflow, job=job):
                self.assertNotIn("sha-${{ github.sha }}", step["run"])

    def test_the_canary_deploys_what_the_smoke_test_booted(self):
        """Not the same version tag — the same digest. Otherwise the two
        jobs can disagree about which bytes they mean, and the one that
        reaches the cluster is the one nobody tested."""
        canary = _jobs(REPO / ".github/workflows/release.yml")["canary-deploy"]
        [deploy] = [step for step in canary["steps"]
                    if "kubectl" in str(step.get("run", ""))]
        self.assertIn("needs.build.outputs.image", str(deploy["env"]))
        self.assertIn('misterfritz="$IMAGE"', deploy["run"])


class TestTheImageIsBuiltAndBootedSomewhere(unittest.TestCase):
    """Batch F's actual finding: `ENTRYPOINT ["python", "main_discord.py"]` was
    never executed by any automation at all.

    ci.yml had no docker step, so the image was first built on a `v*` tag —
    where the build has failed every time, four for four. The local-sim canary
    the README calls a full pipeline simulation builds local-sim/Dockerfile.mock,
    thirteen lines with one dependency. Nothing ever ran the thing that ships.
    """

    CI = REPO / ".github/workflows/ci.yml"

    @classmethod
    def setUpClass(cls):
        cls.job = _jobs(cls.CI)["build-image"]

    def test_the_real_dockerfile_is_what_gets_built(self):
        [build] = [step for step in self.job["steps"]
                   if "build-push-action" in str(step.get("uses", ""))]
        self.assertEqual(build["with"]["context"], ".")
        self.assertNotIn("file", build["with"],
                         "a `file:` here would point at something other than "
                         "the Dockerfile the release builds")
        self.assertIs(build["with"]["push"], False)

    def test_it_boots_the_image_through_the_entrypoint(self):
        """The step that SUPPLIES configuration, specifically. Asserting over
        every run script joined together let the real boot be gutted while the
        no-configuration check below kept the word `--preflight` in the file —
        found by mutating this step's argument to `--version`."""
        [boot] = [step for step in self.job["steps"]
                  if "-e DISCORD_BOT_TOKEN" in str(step.get("run", ""))]
        self.assertIn("--preflight", boot["run"])
        self.assertNotIn("--entrypoint", boot["run"])

    def test_it_proves_the_image_carries_no_configuration(self):
        [negative] = [step for step in self.job["steps"]
                      if "if docker run" in str(step.get("run", ""))]
        self.assertNotIn("-e DISCORD_BOT_TOKEN", negative["run"])
        self.assertIn("exit 1", negative["run"])

    def test_it_is_not_on_the_push_path(self):
        """Measured, not assumed: the lock pulls CUDA wheels from PyPI, about
        4.5 GiB down and 8.5 GiB installed, plus a 464 MiB Whisper model. That
        is 15-30 minutes, which would dominate every push for a signal the
        constrained install in `test` gives in three minutes."""
        condition = self.job["if"]
        self.assertIn("schedule", condition)
        self.assertIn("workflow_dispatch", condition)

    def test_the_dockerfile_still_has_the_entrypoint_this_all_assumes(self):
        dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('ENTRYPOINT ["python", "main_discord.py"]', dockerfile)


# Node ranges as package.json and pnpm-lock.yaml write them: `>=` and `^`
# clauses (`>= 0.4`, `>=v12.22.7` too) joined by `||`, which is every form the
# desktop lock holds. Anything else is refused rather than guessed at.
_CLAUSE = re.compile(r"(\^|>=)v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def _version(text: str) -> tuple:
    return tuple(int(part) for part in (text.split(".") + ["0", "0"])[:3])


def _branches(spec: str) -> list:
    return [re.sub(r"(>=|\^)\s+", r"\1", branch.strip()) for branch in spec.split("||")]


def _floor(clause: str) -> tuple:
    match = _CLAUSE.fullmatch(clause)
    if not match:
        raise AssertionError(f"cannot read the Node range clause {clause!r}")
    return match.group(1), tuple(int(part or 0) for part in match.groups()[1:])


def _admits(spec: str, version: tuple) -> bool:
    for branch in _branches(spec):
        op, floor = _floor(branch)
        if version >= floor and (op == ">=" or version[0] == floor[0]):
            return True
    return False


def _edges(spec: str) -> set:
    """Where a range's stretches of Node begin (its floors) and where its `^`
    branches stop (the next major)."""
    edges = set()
    for branch in _branches(spec):
        op, floor = _floor(branch)
        edges.add(floor)
        if op == "^":
            edges.add((floor[0] + 1, 0, 0))
    return edges


def _promised_beyond(engines: str, locked: set) -> list:
    """Every (Node, locked range) where `engines` admits a Node the range does
    not. Each range is a union of stretches that begin at a floor and end at a
    `^` branch's next major, so the first Node of any gap is one of these
    edges: checking them checks every version."""
    edges = _edges(engines).union(*(_edges(spec) for spec in locked))
    return [(edge, spec) for edge in sorted(edges) if _admits(engines, edge)
            for spec in sorted(locked) if not _admits(spec, edge)]


def _locked_node_ranges(lock: Path) -> set:
    """pnpm writes each engines map on one line with its keys sorted, so bun,
    deno or iojs can come before node: node is read wherever it falls. The
    field is read at pnpm's package-field indent, four spaces; dependency
    names sit at six, so a package called `check-engines` is not one."""
    text = lock.read_text(encoding="utf-8")
    entries = re.findall(r"^    engines:", text, re.M)
    one_line = re.findall(r"^    engines: \{.*\}$", text, re.M)
    if len(entries) != len(one_line):
        raise AssertionError("an engines entry in the lock is not on one line")
    return set(re.findall(r"^    engines: \{(?:[^}]*?, )?node: '?([^',}]+?)'?[,}]",
                          text, re.M))


class TestTheDesktopJobBuildsWhatTheReadmeSays(unittest.TestCase):
    """desktop/README.md says how the shell is built and tested, and its
    Cargo.toml which Rust it builds with. The job is only worth its minutes if
    it does those things, so the parts that could drift apart are held
    together here: the toolchain against rust-version, every compiled build
    against custom-protocol (without which the shell is a dev build that loads
    a dev server), and the pages built before the Rust that embeds them.
    """

    CI = REPO / ".github/workflows/ci.yml"
    DESKTOP = REPO / "desktop"

    @classmethod
    def setUpClass(cls):
        cls.job = _jobs(cls.CI)["desktop"]
        cls.steps = cls.job["steps"]
        cls.runs = [str(step.get("run", "")) for step in cls.steps]

    def _first(self, needle: str) -> int:
        found = [index for index, run in enumerate(self.runs) if needle in run]
        self.assertTrue(found, f"no step runs {needle!r}")
        return found[0]

    def test_it_runs_on_windows_from_the_app_folder(self):
        self.assertTrue(self.job["runs-on"].startswith("windows-"))
        self.assertEqual(self.job["defaults"]["run"]["working-directory"], "desktop")

    def test_it_builds_with_the_rust_the_crate_declares(self):
        manifest = (self.DESKTOP / "src-tauri/Cargo.toml").read_text(encoding="utf-8")
        [declared] = re.findall(r'^rust-version\s*=\s*"([^"]+)"', manifest, re.M)
        self.assertEqual(self.job["env"]["RUSTUP_TOOLCHAIN"], declared,
                         "the job builds with another Rust than Cargo.toml's "
                         "rust-version, so the MSRV it promises goes untested")
        install = self.runs[self._first("rustup toolchain install")]
        self.assertIn("RUSTUP_TOOLCHAIN", install)

    def test_pnpm_is_the_version_the_app_pins(self):
        """Read from packageManager rather than restated, so the two cannot
        disagree."""
        [setup] = [step for step in self.steps
                   if "pnpm/action-setup" in str(step.get("uses", ""))]
        self.assertNotIn("version", setup.get("with") or {})
        self.assertEqual(setup["with"]["package_json_file"], "desktop/package.json")
        package = json.loads((self.DESKTOP / "package.json").read_text(encoding="utf-8"))
        self.assertTrue(package["packageManager"].startswith("pnpm@"))

    def test_node_is_one_every_locked_package_runs_on(self):
        """Against the lockfile, not only the app's own `engines`: that said
        >=20.19 while the vitest it locks runs on ^22.12 || ^24 || >=26, so a
        job on Node 20 would have held to it and run vitest on a Node it
        excludes. node-version "26" is read as 26.0.0, the lowest it can
        resolve to."""
        [setup] = [step for step in self.steps
                   if "actions/setup-node" in str(step.get("uses", ""))]
        wanted = str(setup["with"]["node-version"])
        self.assertRegex(wanted, r"^\d+(\.\d+){0,2}$")
        lowest = _version(wanted)
        locked = _locked_node_ranges(self.DESKTOP / "pnpm-lock.yaml")
        self.assertIn("^22.12.0 || ^24.0.0 || >=26.0.0", locked,
                      "vitest 5's range is gone from the lock: is the parse right?")
        engines = json.loads((self.DESKTOP / "package.json")
                             .read_text(encoding="utf-8"))["engines"]["node"]
        for spec in sorted(locked | {engines}):
            with self.subTest(range=spec):
                self.assertTrue(_admits(spec, lowest),
                                f"Node {wanted} is outside {spec}")

    def test_the_apps_engines_promise_only_what_the_lock_runs_on(self):
        """desktop/README.md repeats `engines`, so any Node it admits that a
        locked package excludes (a floor too low, or 23 and 25 inside
        `>=22.12`) is a promise the app cannot keep. Every Node it admits is
        checked, not only its floors."""
        engines = json.loads((self.DESKTOP / "package.json")
                             .read_text(encoding="utf-8"))["engines"]["node"]
        locked = _locked_node_ranges(self.DESKTOP / "pnpm-lock.yaml")
        self.assertEqual(_promised_beyond(engines, locked), [],
                         f"engines {engines!r} admits a Node a locked package excludes")

    def test_the_range_reader_reads_ranges(self):
        """So the two tests above cannot pass on a reader that admits
        everything."""
        self.assertTrue(_admits("^22.12.0 || ^24.0.0 || >=26.0.0", (24, 1, 0)))
        self.assertTrue(_admits(">= 0.4", (26, 0, 0)))
        self.assertTrue(_admits(">=v12.22.7", (12, 22, 7)))
        for outside in ((20, 19, 0), (22, 11, 9), (23, 0, 0), (25, 9, 0)):
            with self.subTest(version=outside):
                self.assertFalse(_admits("^22.12.0 || ^24.0.0 || >=26.0.0", outside))
        with self.assertRaises(AssertionError):
            _admits("<26", (24, 0, 0))
        vitest = {"^22.12.0 || ^24.0.0 || >=26.0.0"}
        self.assertEqual(_promised_beyond("^22.12.0 || ^24.0.0 || >=26.0.0", vitest), [])
        for over in (">=22.12.0", "^22.12.0 || >=24.0.0", ">=20.19"):
            with self.subTest(engines=over):
                self.assertTrue(_promised_beyond(over, vitest))

    def test_the_lock_reader_finds_node_wherever_pnpm_sorts_it(self):
        lock = "\n".join([
            "  a@1:",
            "    engines: {bun: '>=1', node: '>=18'}",
            "  b@1:",
            "    engines: {node: ^20.19.0 || >=22.12.0}",
            "  c@1:",
            "    engines: {node: '>=14', npm: '>=6', yarn: '>=1'}",
            "  d@1:",
            "    engines: {bun: '>=1'}",
            "    dependencies:",
            "      check-engines: 1.0.0",
        ])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pnpm-lock.yaml"
            path.write_text(lock, encoding="utf-8")
            self.assertEqual(_locked_node_ranges(path),
                             {">=18", "^20.19.0 || >=22.12.0", ">=14"})
            path.write_text(lock + "\n    engines:\n      node: '>=8'\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                _locked_node_ranges(path)

    def test_the_lockfile_is_installed_as_it_is(self):
        self._first("pnpm install --frozen-lockfile")

    def test_every_cargo_run_keeps_to_the_lock(self):
        cargo = [run for run in self.runs if "cargo " in run]
        self.assertTrue(cargo)
        for run in cargo:
            with self.subTest(run=run):
                self.assertIn("--locked", run)

    def test_every_compiled_build_is_the_shipped_one(self):
        """`cargo check` only type-checks, and the README calls it safe without
        the feature; anything that compiles does not."""
        compiled = [run for run in self.runs
                    if re.search(r"\bcargo (build|test|run)\b", run)]
        self.assertTrue(compiled, "nothing compiles or tests the shell")
        for run in compiled:
            with self.subTest(run=run):
                self.assertIn("--features custom-protocol", run)

    def test_the_pages_are_tested_and_built_before_the_shell_embeds_them(self):
        tested = self._first("pnpm test:run")
        built = self._first("pnpm build")
        shell = self._first("cargo test")
        self.assertLess(tested, shell)
        self.assertLess(built, shell,
                        "the custom-protocol build embeds dist/, so the pages "
                        "must be built first")

    def test_it_checks_out_the_files_as_committed(self):
        """Windows images default to core.autocrlf=true, which would test CRLF
        copies of files committed, and tested, as LF."""
        autocrlf = self._first("core.autocrlf false")
        [checkout] = [index for index, step in enumerate(self.steps)
                      if "actions/checkout" in str(step.get("uses", ""))]
        self.assertLess(autocrlf, checkout)


class TestTheVersionIsOne(unittest.TestCase):
    """The installer and Settings' About line take the version from
    tauri.conf.json, the shell's log from Cargo.toml, and package.json says
    it too; desktop/README.md names the installer. Starting with Windows comes
    back after an upgrade only when the version changed, so the three move
    together, and the README with them. The brain, which one installer brings
    with the desk, says it on Discord and in the panel (since 1.0.0)."""

    DESKTOP = REPO / "desktop"

    def test_the_versions_agree_and_the_readme_names_the_installer(self):
        conf = json.loads((self.DESKTOP / "src-tauri/tauri.conf.json").read_text(encoding="utf-8"))
        package = json.loads((self.DESKTOP / "package.json").read_text(encoding="utf-8"))
        manifest = (self.DESKTOP / "src-tauri/Cargo.toml").read_text(encoding="utf-8")
        [crate] = re.findall(r'^\[package\][^\[]*?^version\s*=\s*"([^"]+)"', manifest, re.M | re.S)
        lock = (self.DESKTOP / "src-tauri/Cargo.lock").read_text(encoding="utf-8")
        [locked] = re.findall(r'^name = "mister-fritz-desktop"\r?\nversion = "([^"]+)"', lock, re.M)
        version = conf["version"]
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        self.assertEqual({package["version"], crate, locked}, {version})
        [brain] = re.findall(r'^__version__ = "([^"]+)"', (REPO / "fritz_utils.py").read_text(encoding="utf-8"), re.M)
        self.assertEqual(brain, version, "the brain says another version than the desk")
        readme = (self.DESKTOP / "README.md").read_text(encoding="utf-8")
        named = set(re.findall(r"Mister Fritz_([0-9.]+)_x64-setup\.exe", readme))
        self.assertEqual(named, {version}, "the README names the installer by another version")
        self.assertEqual(conf["productName"], "Mister Fritz")


class TestTheInstallerIsBuiltTriedAndOnlyThenDrafted(unittest.TestCase):
    """installer.yml (plan 19, I6) puts a program on other people's PCs, so
    what reaches its release job is what was built and tried, and nothing is
    public until the owner presses Publish."""

    PATH = REPO / ".github/workflows/installer.yml"
    DESKTOP = REPO / "desktop"
    NEW = DESKTOP / "src/shared/whats-new.json"

    @classmethod
    def setUpClass(cls):
        cls.workflow = _parsed(cls.PATH)
        # YAML 1.1 reads the key `on` as true.
        cls.on = cls.workflow[True]
        cls.build, cls.release = cls.workflow["jobs"]["build"], cls.workflow["jobs"]["release"]

    def _index(self, job, what: str) -> int:
        [index] = [i for i, step in enumerate(job["steps"]) if what in str(step.get("run", "")) + str(step.get("uses", ""))]
        return index

    def trials(self) -> list[int]:
        """Where the installer is tried, and then upgraded to."""
        trials = [i for i, step in enumerate(self.build["steps"]) if "scripts/try_installer.py" in str(step.get("run", ""))]
        self.assertEqual(len(trials), 2)
        return trials

    def test_it_runs_on_a_tag_of_its_own_and_by_hand_alone(self):
        """Never for a pull request, whose code it would build; and no tag
        of one workflow starts the other."""
        self.assertEqual(self.on, {"push": {"tags": ["desktop-v*"]}, "workflow_dispatch": None})
        [image] = _parsed(REPO / ".github/workflows/release.yml")[True]["push"]["tags"]
        self.assertEqual(image, "v*")
        self.assertFalse(fnmatch.fnmatchcase("desktop-v0.6.0", image))
        self.assertFalse(fnmatch.fnmatchcase("v0.6.0", "desktop-v*"))

    def test_a_run_by_hand_drafts_nothing(self):
        """Not even one started by hand on a tag."""
        self.assertEqual(self.release["if"], "github.event_name == 'push'")
        self.assertEqual(self.release["needs"], "build")

    def test_what_is_published_is_a_draft_and_was_tried(self):
        tried, upgraded = self.trials()
        self.assertLess(self._index(self.build, "tauri build"), tried)
        self.assertLess(upgraded, self._index(self.build, "actions/upload-artifact"))
        for step in self.build["steps"]:
            self.assertNotIn("continue-on-error", step)
            self.assertNotIn("always()", str(step.get("if", "")))
        create = self.release["steps"][self._index(self.release, "gh release create")]["run"]
        self.assertIn("--draft", create)
        self.assertIn("--verify-tag", create)
        self.assertIn("SHA256SUMS.txt", create)
        self.assertNotIn("gh release edit", self.PATH.read_text(encoding="utf-8"))
        self.assertLess(self._index(self.release, "actions/attest"), self._index(self.release, "gh release create"))

    def test_each_release_says_what_is_new_to_those_who_have_him(self):
        """update.json, which an installed Fritz reads once a day
        (desktop/src-tauri/src/updates.rs). Without it in the latest release,
        nobody is told of that one, or of any after it until one has it."""
        word = self._index(self.release, "tee update.json")
        self.assertLess(self._index(self.release, "mv -- built/*.exe ."), word)
        self.assertLess(word, self._index(self.release, "gh release create"))
        create = self.release["steps"][self._index(self.release, "gh release create")]["run"]
        self.assertRegex(create, r'-- "\$file" SHA256SUMS\.txt update\.json\s*$')
        self.assertNotIn("--prerelease", create)
        self.assertNotIn("--latest=false", create)
        # No other workflow makes a release, which could be the latest.
        for path in WORKFLOWS:
            if path != self.PATH:
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"gh release|action-gh-release|create-release")

    # On Windows `bash` may be WSL's, which sees other folders.
    @unittest.skipUnless(shutil.which("bash") and (os.name == "posix" or "MSYSTEM" in os.environ), "needs a POSIX shell")
    def test_what_it_says_is_of_the_file_it_publishes(self):
        step = self.release["steps"][self._index(self.release, "tee update.json")]
        with tempfile.TemporaryDirectory() as folder:
            installer = Path(folder) / "Mister-Fritz_0.8.0_x64-setup.exe"
            installer.write_bytes(b"his installer")
            (Path(folder) / "built").mkdir()
            shutil.copy(self.NEW, Path(folder) / "built")
            subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=folder, check=True, capture_output=True,
                           env={**os.environ, "GITHUB_REF_NAME": "desktop-v0.8.0"})
            word = (Path(folder) / "update.json").read_bytes()
        said = json.loads(word)
        new = json.loads(self.NEW.read_text(encoding="utf-8"))
        self.assertEqual(said, {"version": "0.8.0", "size": 13, "sha256": hashlib.sha256(b"his installer").hexdigest(), "new": new})
        self.assertEqual(new["version"], json.loads((self.DESKTOP / "src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"])
        # Copies of him that are out there read no more than this.
        self.assertLess(len(word), 4096)

    def test_what_is_new_goes_with_the_installer_to_the_release(self):
        """And only the installer is tried, named and published."""
        put = self._index(self.build, "whats-new.json out/")
        self.assertEqual(self.build["steps"][put]["run"], "cp desktop/src/shared/whats-new.json out/")
        self.assertTrue(self.NEW.is_file())
        self.assertLess(self._index(self.build, "nsis/*-setup.exe out/"), put)
        self.assertLess(put, self._index(self.build, "actions/upload-artifact"))

    def test_the_job_that_may_write_runs_nothing_of_the_repositorys(self):
        uses = [str(step["uses"]).split("@")[0] for step in self.release["steps"] if "uses" in step]
        self.assertEqual(uses, ["actions/download-artifact", "actions/attest"])

    def test_the_brain_it_builds_is_the_one_it_carries_and_tries(self):
        packed = self.build["steps"][self._index(self.build, "build_brain_pack.py")]["run"]
        self.assertIn(r'"$env:RUNNER_TEMP\brain"', packed)
        carried = self.build["steps"][self._index(self.build, "tauri build")]
        self.assertEqual(carried["env"], {"FRITZ_BRAIN_PACK": r"${{ runner.temp }}\brain"})
        self.assertIn("-- --locked", carried["run"])
        # Where pnpm is a .ps1, PowerShell takes the -- for its own.
        self.assertEqual(carried["shell"], "bash")
        tried, upgraded = (self.build["steps"][i]["run"] for i in self.trials())
        self.assertTrue(tried.endswith(r'"out\$env:INSTALLER" "$env:RUNNER_TEMP\brain"'), tried)
        self.assertEqual(upgraded, tried + r' "$env:RUNNER_TEMP\published\$env:PUBLISHED"')
        hooks = (self.DESKTOP / "src-tauri/windows/hooks.nsh").read_text(encoding="ascii")
        self.assertIn(r'File /r "$%FRITZ_BRAIN_PACK%\*.*"', hooks)

    def test_the_films_page_is_built_before_the_brain_that_carries_it(self):
        there = [self._index(self.build, what) for what in ("pnpm install --frozen-lockfile", "pnpm build:cinema", "build_brain_pack.py")]
        self.assertEqual(there, sorted(there))
        self.assertIn("build:cinema", json.loads((self.DESKTOP / "package.json").read_text(encoding="utf-8"))["scripts"])

    def test_googles_parts_are_tried_in_the_brain_it_carries(self):
        """Plan 25, W5: wherever the installer is tried, and once it has
        been, as running Python in the pack may write its caches there."""
        tried = self._index(self.build, "scripts/try_google_parts.py")
        self.assertLess(self.trials()[-1], tried)
        self.assertLess(tried, self._index(self.build, "actions/upload-artifact"))
        step = self.build["steps"][tried]
        self.assertNotIn("if", step)
        self.assertTrue(step["run"].endswith(r'"$env:RUNNER_TEMP\brain"'), step["run"])

    # On Windows `bash` may be WSL's, which sees other folders.
    @unittest.skipUnless(shutil.which("bash") and (os.name == "posix" or "MSYSTEM" in os.environ), "needs a POSIX shell")
    def test_it_is_put_over_the_version_people_have(self):
        """Only that nobody has one yet is a reason not to; and what is run
        is what was published, by its own list."""
        [fetch] = [s for s in self.build["steps"] if s.get("id") == "published"]
        upgrade = self.build["steps"][self.trials()[-1]]
        self.assertEqual(upgrade["if"], "steps.published.outputs.name != ''")
        self.assertEqual(upgrade["env"]["PUBLISHED"], "${{ steps.published.outputs.name }}")
        name, his = "Mister-Fritz_0.11.0_x64-setup.exe", b"his installer"
        right = hashlib.sha256(his).hexdigest()
        for case, answers, listed, fine, found in (
                ("published", "echo desktop-v0.11.0", right, True, name),
                ("none is", "echo 'gh: Not Found (HTTP 404)' >&2; exit 1", right, True, None),
                ("not answered", "echo 'gh: Bad Gateway (HTTP 502)' >&2; exit 1", right, False, None),
                ("another file", "echo desktop-v0.11.0", "0" * 64, False, None)):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                tmp = Path(folder)
                (tmp / "installer").write_bytes(his)
                gh = tmp / "bin" / "gh"
                gh.parent.mkdir()
                gh.write_bytes(f"""#!/usr/bin/env bash
if [ "$1" = api ]; then {answers}; exit; fi
[ "$1 $2 $3 $4 $5" = "release download desktop-v0.11.0 --repo a/b" ] || exit 9
cp ../installer {name}; echo "{listed}  {name}" > SHA256SUMS.txt
""".encode())
                gh.chmod(0o755)
                ran = subprocess.run(["bash", "-eo", "pipefail", "-c", 'export PATH="$PWD/bin:$PATH" RUNNER_TEMP="$PWD"\n' + fetch["run"]],
                                     cwd=tmp, capture_output=True, text=True, timeout=60,
                                     env={**os.environ, "GITHUB_REPOSITORY": "a/b", "GITHUB_OUTPUT": "../output"})
                self.assertEqual(ran.returncode == 0, fine, ran.stdout + ran.stderr)
                output = tmp / "output"
                self.assertEqual(output.read_text() if output.exists() else None, found and f"name={found}\n")
                self.assertEqual("::warning::" in ran.stdout, case == "none is")

    def test_the_tag_must_be_the_version_it_builds(self):
        step = self.build["steps"][self._index(self.build, "desktop-v$version")]
        self.assertEqual(step["if"], "github.ref_type == 'tag'")
        self.assertIn("desktop/src-tauri/tauri.conf.json", step["run"])
        self.assertLess(self._index(self.build, "desktop-v$version"), self._index(self.build, "build_brain_pack.py"))

    def test_nothing_it_builds_with_comes_from_a_cache(self):
        """Anything that ran on this branch could have put it there."""
        for step in self.build["steps"]:
            self.assertNotIn("cache@", str(step.get("uses", "")))
            self.assertNotIn("rust-cache", str(step.get("uses", "")))
            self.assertFalse((step.get("with") or {}).get("cache"), step)

    def test_it_builds_with_what_ci_tests_with(self):
        ci = _jobs(REPO / ".github/workflows/ci.yml")["desktop"]
        self.assertEqual(self.build["env"]["RUSTUP_TOOLCHAIN"], ci["env"]["RUSTUP_TOOLCHAIN"])
        for action in ("actions/checkout", "actions/setup-node", "pnpm/action-setup"):
            [mine], [theirs] = ([s for s in job["steps"] if str(s.get("uses", "")).startswith(action)]
                                for job in (self.build, ci))
            self.assertEqual(mine["uses"], theirs["uses"])
            self.assertEqual((mine.get("with") or {}).get("node-version"), (theirs.get("with") or {}).get("node-version"))
        self.assertLess(self._index(self.build, "core.autocrlf false"), self._index(self.build, "actions/checkout"))

    def test_ci_looks_at_the_licences_before_a_release_needs_them(self):
        ci = _jobs(REPO / ".github/workflows/ci.yml")["desktop"]
        self._index(ci, "node scripts/licences.mjs")
        conf = json.loads((self.DESKTOP / "src-tauri/tauri.conf.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["build"]["beforeBundleCommand"], "node scripts/licences.mjs")
        self.assertTrue((self.DESKTOP / "src-tauri" / conf["bundle"]["licenseFile"]).resolve().samefile(REPO / "LICENSE.txt"))


if __name__ == "__main__":                    # pragma: no cover
    unittest.main()
