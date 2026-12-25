"""
Tests for file_tools.py — all six tools, authorization, and path safety.

Tools are LangChain @tool-decorated functions; invoked via .invoke(input, config=config).
Authorization runs through fritz_utils.is_admin; we patch fritz_utils.ROOT_USER
in each test to control who counts as admin.
"""
import os
import shlex
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import fritz_utils
import workspace_search
import file_tools  # noqa: F401  — needed so its module-level state is available for tests
from file_tools import (
    list_directory, read_file, write_file,
    edit_file, search_files, execute_command,
)

_ROOT = "_test_root_user_"


def _config(workspace: str, user: str = _ROOT) -> dict:
    return {
        "configurable": {},
        "metadata": {"user_id": user, "workspace_root": workspace},
    }


def _echo(text: str) -> str:
    """A portable `echo` for tests that need a command to actually run.

    `echo` is a cmd.exe builtin on Windows with no executable anywhere on PATH,
    so every test built on it passed on the Linux CI runner and failed on a
    Windows dev box. `python` is on the allowlist and on PATH on both.
    """
    return 'python -c "print(\'%s\')"' % text


def _echo_argv(text: str) -> list[str]:
    """The argv `_echo(text)` parses into — for audit-log assertions."""
    return ["python", "-c", "print('%s')" % text]


class TestAuthorization(unittest.TestCase):
    """Phase 7b: file tools are per-user-sandboxed, not admin-gated.
    Any user with workspace_root set in their config can use them.
    """
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_user_with_workspace_is_allowed(self):
        # Non-admin user with a workspace gets in.
        result = list_directory.invoke(
            {"path": "."},
            config=_config(self.tmp, user="regular_user"),
        )
        # Empty dir returns a "Directory '.' is empty." message, not an error.
        self.assertNotIn("Error", result)
        self.assertNotIn("permission", result.lower())

    def test_no_workspace_raises_permission_error(self):
        # Without workspace_root set, _authorize should reject.
        cfg = {"configurable": {}, "metadata": {"user_id": "anyone", "workspace_root": None}}
        with self.assertRaises(PermissionError):
            list_directory.invoke({"path": "."}, config=cfg)

    def test_missing_workspace_key_raises_permission_error(self):
        # Metadata exists but workspace_root key is absent.
        cfg = {"configurable": {}, "metadata": {"user_id": "anyone"}}
        with self.assertRaises(PermissionError):
            list_directory.invoke({"path": "."}, config=cfg)


class TestPathTraversal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_path_traversal_attempt_raises(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            with self.assertRaises(ValueError):
                file_tools._resolve_safe_path(self.tmp, "../../etc/passwd")

    def test_normal_subpath_is_allowed(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = file_tools._resolve_safe_path(self.tmp, "subdir/file.txt")
        self.assertTrue(result.startswith(self.tmp))


class TestListDirectory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        open(os.path.join(self.tmp, "hello.txt"), "w").close()
        os.makedirs(os.path.join(self.tmp, "mydir"), exist_ok=True)

    def test_lists_files_and_dirs(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = list_directory.invoke({"path": ".", "include_hidden": False},
                                           config=_config(self.tmp))
        self.assertIn("hello.txt", result)
        self.assertIn("mydir", result)

    def test_hidden_files_excluded_by_default(self):
        open(os.path.join(self.tmp, ".hidden"), "w").close()
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = list_directory.invoke({"path": ".", "include_hidden": False},
                                           config=_config(self.tmp))
        self.assertNotIn(".hidden", result)

    def test_hidden_files_included_when_flag_set(self):
        open(os.path.join(self.tmp, ".hidden"), "w").close()
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = list_directory.invoke({"path": ".", "include_hidden": True},
                                           config=_config(self.tmp))
        self.assertIn(".hidden", result)

    def test_nonexistent_path_returns_error_string(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = list_directory.invoke({"path": "no_such_dir"},
                                           config=_config(self.tmp))
        self.assertIn("Error", result)


class TestReadFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.file = os.path.join(self.tmp, "sample.txt")
        with open(self.file, "w") as f:
            f.writelines([f"Line {i}\n" for i in range(1, 21)])

    def test_reads_file_content(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = read_file.invoke({"path": "sample.txt"}, config=_config(self.tmp))
        self.assertIn("Line 1", result)
        self.assertIn("Line 20", result)

    def test_offset_and_limit(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = read_file.invoke({"path": "sample.txt", "offset": 5, "limit": 3},
                                      config=_config(self.tmp))
        self.assertIn("Line 6", result)
        self.assertNotIn("Line 5", result)
        self.assertNotIn("Line 9", result)

    def test_file_not_found_returns_error(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = read_file.invoke({"path": "ghost.txt"}, config=_config(self.tmp))
        self.assertIn("Error", result)

    def test_large_file_returns_error(self):
        big = os.path.join(self.tmp, "big.bin")
        with open(big, "wb") as f:
            f.write(b"x" * (file_tools.MAX_FILE_SIZE + 1))
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = read_file.invoke({"path": "big.bin"}, config=_config(self.tmp))
        self.assertIn("too large", result)


class TestWriteFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_creates_new_file(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = write_file.invoke({"path": "new.txt", "content": "hello"},
                                       config=_config(self.tmp))
        self.assertIn("Created", result)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "new.txt")))

    def test_overwrites_existing_file(self):
        target = os.path.join(self.tmp, "existing.txt")
        with open(target, "w") as f:
            f.write("old content")
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = write_file.invoke({"path": "existing.txt", "content": "new content"},
                                       config=_config(self.tmp))
        self.assertIn("Updated", result)
        self.assertEqual(open(target).read(), "new content")

    def test_creates_parent_directories(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            write_file.invoke({"path": "deep/nested/file.txt", "content": "data"},
                              config=_config(self.tmp))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "deep", "nested", "file.txt")))


class TestEditFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.file = os.path.join(self.tmp, "edit_me.txt")
        with open(self.file, "w") as f:
            f.write("Hello world\nGoodbye world\n")

    def test_replaces_text(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = edit_file.invoke(
                {"path": "edit_me.txt", "old_text": "Hello world", "new_text": "Hi earth"},
                config=_config(self.tmp),
            )
        self.assertIn("Edited", result)
        content = open(self.file).read()
        self.assertIn("Hi earth", content)
        self.assertNotIn("Hello world", content)

    def test_text_not_found_returns_error(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = edit_file.invoke(
                {"path": "edit_me.txt", "old_text": "nonexistent text", "new_text": "x"},
                config=_config(self.tmp),
            )
        self.assertIn("Error", result)

    def test_file_not_found_returns_error(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = edit_file.invoke(
                {"path": "ghost.txt", "old_text": "x", "new_text": "y"},
                config=_config(self.tmp),
            )
        self.assertIn("Error", result)


class TestSearchFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "a.py"), "w") as f:
            f.write("def hello(): pass\n")
        with open(os.path.join(self.tmp, "b.py"), "w") as f:
            f.write("def world(): pass\n")

    def test_finds_matching_pattern(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = search_files.invoke(
                {"pattern": "def hello", "path": ".", "file_glob": "*.py"},
                config=_config(self.tmp),
            )
        self.assertIn("a.py", result)
        self.assertNotIn("b.py", result)

    def test_no_match_returns_no_match_message(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = search_files.invoke(
                {"pattern": "ZZZNOMATCH", "path": ".", "file_glob": "*.py"},
                config=_config(self.tmp),
            )
        self.assertIn("No matches", result)

    def test_invalid_regex_returns_error(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = search_files.invoke(
                {"pattern": "[invalid(", "path": "."},
                config=_config(self.tmp),
            )
        self.assertIn("Error", result)


class TestSearchFilesTime(unittest.TestCase):
    """The pattern is the model's, so anybody's: one can be written that would
    take longer than anyone has over a single line."""

    SLOW = r"(a|aa)+$"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "a.txt"), "w") as f:
            f.write("aa\n" + "a" * 60 + "b\n")

    def _search(self, pattern, file_glob="*", seconds=3):
        began = time.monotonic()
        with patch.object(file_tools, "SEARCH_SECONDS", seconds):
            said = search_files.invoke({"pattern": pattern, "path": ".", "file_glob": file_glob}, config=_config(self.tmp))
        self.assertLess(time.monotonic() - began, 15)
        return said

    def test_a_search_is_stopped_and_says_what_it_found(self):
        said = self._search(self.SLOW)
        self.assertIn("Found 1 match(es) across 1 files: (stopped after 3 seconds with more to search: try a simpler "
                      "pattern, or a smaller folder)", said)
        self.assertIn("a.txt:1: aa", said)

    def test_one_that_found_nothing_is_no_answer_that_there_is_nothing(self):
        said = self._search("x?" + self.SLOW + "b")
        self.assertTrue(said.startswith("Error: nothing found in 1 files, and stopped after"), said)

    def test_everything_else_goes_on_meanwhile(self):
        """Held up by a pattern, a brain answers nobody: not Discord, nor the desk."""
        ticks, going = [], threading.Event()

        def tick():
            while not going.wait(0.01):
                ticks.append(time.monotonic())

        other = threading.Thread(target=tick)
        other.start()
        try:
            self._search(self.SLOW)
        finally:
            going.set()
            other.join()
        self.assertGreater(len(ticks), 20, "3 seconds of it, one each hundredth")

    def test_many_folders_of_any_depth_in_a_glob(self):
        deep = os.path.join(self.tmp, *["a"] * 24)
        os.makedirs(deep)
        with open(os.path.join(deep, "b.txt"), "w") as f:
            f.write("aa\n")
        self.assertIn("b.txt:1", self._search("^aa$", "**/a/" * 10 + "*.txt", 15))
        self.assertIn("No file matching", self._search("^aa$", "**/a/" * 10 + "no.txt", 15))

    def test_a_pattern_nested_past_reading_is_an_error(self):
        self.assertIn("Error", self._search("(?:" * 3000 + "a" + ")" * 3000, seconds=15))

    def test_nothing_of_it_is_left_running(self):
        ended = []
        real = workspace_search.subprocess.Popen

        def start(*args, **kwargs):
            ended.append(real(*args, **kwargs))
            return ended[-1]

        with patch.object(workspace_search.subprocess, "Popen", side_effect=start):
            self._search(self.SLOW)
        self.assertIsNotNone(ended[0].returncode)

    def test_one_that_broke_off_says_so(self):
        """Out of memory, say: what it had found, and that it isn't all."""
        with patch.object(workspace_search, "run", return_value=([True, ["a.txt", 1, "aa"]], False)):
            self.assertIn("across 1 files: (it ended before it was done)", self._search("aa"))
        with patch.object(workspace_search, "run", return_value=([], False)):
            self.assertTrue(self._search("aa").startswith("Error: "))


class TestWhatAPatternMeans(unittest.TestCase):
    """What it means to Python's own `re`, which is what the model writes."""

    def _search(self, pattern, *lines):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "a.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            return search_files.invoke({"pattern": pattern, "path": "."}, config=_config(tmp))

    def test_a_brace_that_counts_nothing_is_a_brace(self):
        for pattern in ("/users/{id}", "/api/{d}/x", "failed: {e}", "{self.x}"):
            with self.subTest(pattern=pattern):
                said = self._search(pattern, 'log("failed: no")', "/api/3/x", pattern)
                self.assertIn(f"Found 1 match(es) across 1 files:\n  a.txt:3: {pattern}", said)

    def test_letters_of_any_kind_come_through(self):
        self.assertIn("a.txt:1: caf\u00e9 \u732b \U0001f600", self._search("CAF\u00c9 \u732b", "caf\u00e9 \u732b \U0001f600"))

    def test_one_that_is_none_is_told_why(self):
        self.assertIn("Error: Invalid regex pattern: unterminated character set", self._search("[", "a"))
        self.assertIn("Error: Invalid regex pattern: the repetition number is too large", self._search("a{99999999999}", "a"))


class TestSearchFilesPathGlob(unittest.TestCase):
    """A glob with a slash is matched against the file's path (plan 18, M9:
    "**/*.py" matched nothing at all, and gpt-oss took the files for missing)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        for rel in ("top.py", "sub/mid.py", "sub/deep/low.py", "sub/notes.txt", "web/app.js"):
            full = os.path.join(self.tmp, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write("needle\n")

    def _found(self, file_glob, path="."):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = search_files.invoke(
                {"pattern": "needle", "path": path, "file_glob": file_glob},
                config=_config(self.tmp),
            )
        return {line.split(":")[0].strip().replace("\\", "/") for line in result.splitlines()[1:]}, result

    def test_double_star_finds_files_at_the_top_and_below(self):
        found, _ = self._found("**/*.py")
        self.assertEqual(found, {"top.py", "sub/mid.py", "sub/deep/low.py"})

    def test_double_star_alone_is_every_text_file(self):
        found, _ = self._found("**/*")
        self.assertEqual(found, {"top.py", "sub/mid.py", "sub/deep/low.py", "sub/notes.txt", "web/app.js"})

    def test_a_folder_glob_stays_in_that_folder(self):
        found, _ = self._found("sub/*.py")
        self.assertEqual(found, {"sub/mid.py"})

    def test_double_star_may_be_no_folder_at_all(self):
        found, _ = self._found("sub/**/*.py")
        self.assertEqual(found, {"sub/mid.py", "sub/deep/low.py"})

    def test_a_leading_dot_slash_is_the_top_only(self):
        found, _ = self._found("./*.py")
        self.assertEqual(found, {"top.py"})

    def test_backslashes_are_slashes(self):
        found, _ = self._found("sub\\*.py")
        self.assertEqual(found, {"sub/mid.py"})

    def test_from_a_folder_either_root_matches(self):
        # From the folder searched ("*.py" under sub) or from the workspace's root.
        self.assertEqual(self._found("deep/*.py", path="sub")[0], {"sub/deep/low.py"})
        self.assertEqual(self._found("sub/deep/*.py", path="sub")[0], {"sub/deep/low.py"})

    def test_a_glob_without_a_slash_is_the_name_at_any_depth(self):
        found, _ = self._found("*.py")
        self.assertEqual(found, {"top.py", "sub/mid.py", "sub/deep/low.py"})

    def test_no_file_matching_says_so(self):
        _, result = self._found("**/*.rs")
        self.assertEqual(result, "No file matching '**/*.rs' in '.' could be searched, so no matches.")

    def test_an_empty_folder_says_nothing_was_searched(self):
        os.makedirs(os.path.join(self.tmp, "empty"))
        _, result = self._found("*", path="empty")
        self.assertEqual(result, "No file matching '*' in 'empty' could be searched, so no matches.")

    def test_no_line_matching_still_counts_the_files(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = search_files.invoke(
                {"pattern": "haystack", "path": ".", "file_glob": "**/*.py"},
                config=_config(self.tmp),
            )
        self.assertEqual(result, "No matches found for 'haystack' in 3 files.")

    def test_every_file_reads_only_text_files(self):
        with open(os.path.join(self.tmp, "sub", "blob.bin"), "w") as f:
            f.write("needle\n")
        self.assertNotIn("sub/blob.bin", self._found("**/*")[0])
        self.assertNotIn("sub/blob.bin", self._found("**")[0])
        # Named outright, it is searched, as "*.bin" always was.
        self.assertIn("sub/blob.bin", self._found("**/*.bin")[0])
        self.assertIn("sub/blob.bin", self._found("*.bin")[0])


class TestPathMatches(unittest.TestCase):
    def test_pieces(self):
        g = workspace_search._glob_parts
        self.assertEqual(g("./src//**/**/*.py"), ["src", "**", "*.py"])
        self.assertEqual(g("src\\a\\"), ["src", "a"])
        self.assertEqual(g("**"), ["**"])

    def test_matches(self):
        m = workspace_search._path_matches
        self.assertTrue(m(["a.py"], ["**", "*.py"]))
        self.assertTrue(m(["x", "y", "a.py"], ["**", "*.py"]))
        self.assertTrue(m(["x", "a.py"], ["x", "**", "a.py"]))
        self.assertTrue(m(["x", "y", "z", "a.py"], ["x", "**", "a.py"]))
        self.assertFalse(m(["x", "y", "a.py"], ["x", "*.py"]))      # '*' never crosses a folder
        self.assertFalse(m(["x"], ["x", "*.py"]))
        self.assertFalse(m(["x", "a.py"], ["x"]))
        self.assertTrue(m(["x", "a.py"], ["x", "**"]))
        self.assertTrue(m([], []))
        self.assertFalse(m(["a.py"], []))
        self.assertTrue(m([], ["**"]))


class TestPython3OnWindows(unittest.TestCase):
    """On Windows `python3` is the Microsoft Store's stand-in unless Python
    came from the Store, so it runs as `python` (plan 18, M9)."""

    def test_windows_runs_it_as_python(self):
        with patch.object(file_tools, "_WINDOWS", True):
            self.assertEqual(file_tools._as_run(["python3", "-m", "x"]), ["python", "-m", "x"])
            self.assertEqual(file_tools._as_run(["PYTHON3.EXE", "a.py"]), ["python", "a.py"])
            self.assertEqual(file_tools._as_run(["python", "a.py"]), ["python", "a.py"])
            self.assertEqual(file_tools._as_run(["python3.12", "a.py"]), ["python3.12", "a.py"])

    def test_elsewhere_it_is_left_alone(self):
        with patch.object(file_tools, "_WINDOWS", False):
            self.assertEqual(file_tools._as_run(["python3", "a.py"]), ["python3", "a.py"])

    def test_not_where_python_is_not_allowed(self):
        with patch.object(file_tools, "_WINDOWS", True), \
                patch.object(file_tools, "EXEC_ALLOWED_COMMANDS", frozenset({"python3"})):
            self.assertEqual(file_tools._as_run(["python3", "a.py"]), ["python3", "a.py"])

    def test_the_tool_runs_python_for_it(self):
        tmp = tempfile.mkdtemp()
        with patch.object(file_tools, "_WINDOWS", True), \
                patch.object(fritz_utils, "ROOT_USER", _ROOT), \
                patch.object(file_tools.subprocess, "run", wraps=file_tools.subprocess.run) as run:
            result = execute_command.invoke(
                {"command": 'python3 -c "print(\'ran\')"', "timeout": 5},
                config=_config(tmp),
            )
        self.assertEqual(run.call_args.args[0], ["python", "-c", "print('ran')"])
        self.assertIn("ran", result)
        self.assertIn("Exit code: 0", result)

    def test_the_tool_says_so(self):
        self.assertIn("On Windows, `python3` runs as `python`.", execute_command.description)


class TestExecuteCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_runs_simple_command(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("hello"), "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("hello", result)
        self.assertIn("Exit code: 0", result)

    def test_captures_stderr(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                # Use python to write to stderr portably
                {"command": 'python -c "import sys; sys.stderr.write(\'err_msg\')"',
                 "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("err_msg", result)

    def test_timeout_returns_timeout_message(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                # python -c "import time; time.sleep(60)" with 1s timeout
                {"command": 'python -c "import time; time.sleep(60)"', "timeout": 1},
                config=_config(self.tmp),
            )
        self.assertIn("timed out", result.lower())

    def test_max_timeout_capped(self):
        # Passing timeout > MAX_EXEC_TIMEOUT should be silently capped
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("capped"), "timeout": 9999},
                config=_config(self.tmp),
            )
        self.assertIn("capped", result)

    def test_command_not_in_allowlist_rejected(self):
        # `rm` is not in the default allowlist.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": "rm -rf /tmp/foo", "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("allowlist", result.lower())

    def test_argument_with_parent_traversal_rejected(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": "cat ../../../etc/passwd", "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("..", result)
        self.assertIn("not allowed", result.lower())

    def test_absolute_path_outside_workspace_rejected(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": "cat /etc/passwd", "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("outside the workspace", result.lower())

    def test_rooted_arguments_rejected_on_every_platform(self):
        """Regression: the containment check used os.path.isabs(), which is
        inert on Windows.

        Python's ntpath.isabs() reports False for '/etc/passwd',
        '\\Users\\me\\.ssh\\id_rsa' and the drive-relative 'C:x', so on Windows
        every one of these arguments skipped the workspace check entirely and
        the command ran. posixpath.isabs() returns True for the first, which is
        why this only ever failed on one platform. Each form below must be
        rejected regardless of the platform the suite runs on.
        """
        for arg in ("/etc/passwd",
                    r"\Users\nicho\.ssh\id_rsa",
                    "C:/Windows/win.ini",
                    "C:x"):
            with self.subTest(arg=arg):
                with patch.object(fritz_utils, "ROOT_USER", _ROOT):
                    result = execute_command.invoke(
                        {"command": f"cat {shlex.quote(arg)}", "timeout": 5},
                        config=_config(self.tmp),
                    )
                self.assertIn("outside the workspace", result.lower())

    def test_relative_arguments_still_allowed(self):
        """The fix must not over-reject: a plain relative path is resolved
        against the workspace (the subprocess cwd) and stays inside it."""
        with open(os.path.join(self.tmp, "notes.txt"), "w") as f:
            f.write("kept")
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": "cat notes.txt", "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertNotIn("outside the workspace", result.lower())

    def test_shell_metacharacters_not_interpreted(self):
        # With argv mode, `<echo> a && echo b` parses as one command whose
        # arguments happen to include the literal "&&" — no chained second call.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": 'python -c "import sys; print(\' \'.join(sys.argv[1:]))"'
                            " a && echo b",
                 "timeout": 5},
                config=_config(self.tmp),
            )
        # The literal "&&" is echoed back, proving no shell evaluation happened.
        self.assertIn("&&", result)


def _link_dir(target: str, link: str) -> None:
    """A link at `link` to the folder `target`: a symlink, or on Windows,
    without the right to make one, a junction (which needs none)."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(target, link)


class TestLinksOut(unittest.TestCase):
    """A link in the workspace to a folder or file outside it (plan 13's
    queued chip): normpath folds ".." as text and follows no link, so one
    passed containment, and each tool read, wrote or ran through it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)   # links removed, not followed
        self.ws, self.out = os.path.join(self.tmp, "ws"), os.path.join(self.tmp, "out")
        os.makedirs(os.path.join(self.ws, "sub"))
        os.makedirs(self.out)
        self.secret = os.path.join(self.out, "secret.txt")
        with open(self.secret, "w") as f:
            f.write("the secret\n")
        with open(os.path.join(self.ws, "mine.txt"), "w") as f:
            f.write("my own\n")
        _link_dir(self.out, os.path.join(self.ws, "away"))
        patcher = patch.object(fritz_utils, "ROOT_USER", _ROOT)
        patcher.start()
        self.addCleanup(patcher.stop)

    def link_file(self, target, link):
        try:
            os.symlink(target, link)
        except OSError:
            self.skipTest("no right to make a symlink to a file here (Windows without Developer Mode)")

    def test_no_tool_reaches_through_it(self):
        for path in ("away", "away/secret.txt", "away/new.txt", "sub/../away/secret.txt"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside the workspace"):
                file_tools._resolve_safe_path(self.ws, path)
        with self.assertRaises(ValueError):
            read_file.invoke({"path": "away/secret.txt"}, config=_config(self.ws))
        with self.assertRaises(ValueError):
            write_file.invoke({"path": "away/new.txt", "content": "x"}, config=_config(self.ws))
        with self.assertRaises(ValueError):
            write_file.invoke({"path": "away/deeper/new.txt", "content": "x"}, config=_config(self.ws))
        with self.assertRaises(ValueError):
            edit_file.invoke({"path": "away/secret.txt", "old_text": "the", "new_text": "a"},
                             config=_config(self.ws))
        with self.assertRaises(ValueError):
            list_directory.invoke({"path": "away"}, config=_config(self.ws))
        self.assertEqual(sorted(os.listdir(self.out)), ["secret.txt"])
        with open(self.secret) as f:
            self.assertEqual(f.read(), "the secret\n")

    def test_a_link_that_stays_inside_and_a_workspace_reached_by_one(self):
        _link_dir(os.path.join(self.ws, "sub"), os.path.join(self.ws, "here"))
        self.assertTrue(file_tools._resolve_safe_path(self.ws, "here/x.txt").startswith(self.ws))
        through = os.path.join(self.tmp, "ws-link")
        _link_dir(self.ws, through)
        self.assertIn("my own", read_file.invoke({"path": "mine.txt"}, config=_config(through)))

    def test_listed_by_name_and_never_looked_into(self):
        listed = list_directory.invoke({"path": "."}, config=_config(self.ws))
        self.assertIn("mine.txt", listed)
        self.assertIn("Links that lead outside the workspace (not followed):\n  away", listed)
        self.assertNotIn("away/", listed)

    def test_search_passes_it_by(self):
        said = search_files.invoke({"pattern": "secret|my own", "path": "."}, config=_config(self.ws))
        self.assertIn("mine.txt", said)
        self.assertNotIn("the secret", said)
        with self.assertRaises(ValueError):
            search_files.invoke({"pattern": "secret", "path": "away"}, config=_config(self.ws))

    def test_a_link_to_a_file(self):
        self.link_file(self.secret, os.path.join(self.ws, "peek.txt"))
        with self.assertRaises(ValueError):
            read_file.invoke({"path": "peek.txt"}, config=_config(self.ws))
        said = search_files.invoke({"pattern": "secret", "path": ".", "file_glob": "*.txt"}, config=_config(self.ws))
        self.assertNotIn("the secret", said)
        os.symlink(os.path.join(self.ws, "gone.txt"), os.path.join(self.ws, "dangling.txt"))
        listed = list_directory.invoke({"path": "."}, config=_config(self.ws))
        self.assertIn("(not followed):\n  away\n  peek.txt", listed)
        self.assertIn("  dangling.txt  (can't be read)", listed)       # inside, to nothing

    def test_a_command_s_arguments(self):
        for command in ("cat away/secret.txt", "git -C away status", "cat --file=away/secret.txt",
                        "cat --file=/etc/passwd", f"cat {shlex.quote(self.secret)}"):
            with self.subTest(command=command):
                said = execute_command.invoke({"command": command, "timeout": 5}, config=_config(self.ws))
                self.assertIn("outside the workspace", said.lower())
        for command in ("cat mine.txt", f"cat {shlex.quote(os.path.join(self.ws, 'mine.txt'))}",
                        'python -c "print(1 + 1)"', "cat --x=1"):
            with self.subTest(command=command):
                said = execute_command.invoke({"command": command, "timeout": 5}, config=_config(self.ws))
                self.assertNotIn("outside the workspace", said.lower())


class TestFileToolAuditLog(unittest.TestCase):
    """Item #8: write_file, edit_file, and execute_command write to the audit
    log so admins can reconstruct who-did-what after the fact."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _invoke_capturing_audit(self, fn, payload):
        # ROOT_USER must be patched too: with EXEC_REQUIRE_ADMIN on, _ROOT is
        # not an admin by default and execute_command returns the denial before
        # it ever reaches the path under test.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT), \
             patch.object(file_tools, "audit_log") as audit:
            fn.invoke(payload, config=_config(self.tmp))
        return audit

    def test_write_file_success_emits_audit_entry(self):
        audit = self._invoke_capturing_audit(
            write_file,
            {"path": "new.txt", "content": "hello world"},
        )
        audit.assert_called_once()
        args, kwargs = audit.call_args
        self.assertEqual(args[0], "file_write")
        self.assertEqual(kwargs["user_id"], _ROOT)
        self.assertEqual(kwargs["path"], "new.txt")
        self.assertEqual(kwargs["bytes"], len("hello world"))
        self.assertEqual(kwargs["result"], "ok")
        self.assertFalse(kwargs["existed"])  # fresh file

    def test_write_file_records_existed_flag_on_overwrite(self):
        target = os.path.join(self.tmp, "exists.txt")
        with open(target, "w") as f:
            f.write("old")
        audit = self._invoke_capturing_audit(
            write_file,
            {"path": "exists.txt", "content": "new"},
        )
        kwargs = audit.call_args.kwargs
        self.assertTrue(kwargs["existed"])

    def test_edit_file_success_emits_audit_entry(self):
        target = os.path.join(self.tmp, "src.txt")
        with open(target, "w") as f:
            f.write("alpha beta gamma")
        audit = self._invoke_capturing_audit(
            edit_file,
            {"path": "src.txt", "old_text": "beta", "new_text": "BETA"},
        )
        audit.assert_called_once()
        args, kwargs = audit.call_args
        self.assertEqual(args[0], "file_edit")
        self.assertEqual(kwargs["path"], "src.txt")
        self.assertEqual(kwargs["old_len"], 4)
        self.assertEqual(kwargs["new_len"], 4)
        self.assertEqual(kwargs["replaced"], 1)
        self.assertEqual(kwargs["result"], "ok")

    def test_execute_command_success_records_argv_and_exit_code(self):
        audit = self._invoke_capturing_audit(
            execute_command,
            {"command": _echo("hello"), "timeout": 5},
        )
        audit.assert_called_once()
        args, kwargs = audit.call_args
        self.assertEqual(args[0], "exec")
        self.assertEqual(kwargs["argv"], _echo_argv("hello"))
        self.assertEqual(kwargs["exit_code"], 0)
        self.assertEqual(kwargs["result"], "ok")

    def test_execute_command_rejection_is_audited(self):
        audit = self._invoke_capturing_audit(
            execute_command,
            {"command": "rm -rf /tmp", "timeout": 5},  # rm not in allowlist
        )
        audit.assert_called_once()
        args, kwargs = audit.call_args
        self.assertEqual(args[0], "exec")
        self.assertEqual(kwargs["result"], "rejected")
        self.assertIn("allowlist", kwargs["reason"].lower())

    def test_execute_command_parse_error_is_audited(self):
        # An unbalanced quote makes shlex.split raise ValueError.
        audit = self._invoke_capturing_audit(
            execute_command,
            {"command": 'echo "unclosed', "timeout": 5},
        )
        audit.assert_called_once()
        kwargs = audit.call_args.kwargs
        self.assertEqual(kwargs["result"], "parse_error")

    def test_read_file_does_not_emit_audit_entry(self):
        # Reads are intentionally not audited (would be too noisy).
        target = os.path.join(self.tmp, "rfile.txt")
        with open(target, "w") as f:
            f.write("content")
        with patch.object(file_tools, "audit_log") as audit:
            from file_tools import read_file as read_file_tool
            read_file_tool.invoke({"path": "rfile.txt"}, config=_config(self.tmp))
        audit.assert_not_called()


class TestExecEnvScrub(unittest.TestCase):
    """Children must not inherit the bot's secrets from os.environ."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_child_cannot_read_bot_secrets(self):
        # The direct regression for the verified exploit: before the scrub this
        # printed the real token and admin password back into the chat reply.
        secrets = {
            "DISCORD_BOT_TOKEN": "leak-sentinel-abc",
            "ADMIN_PANEL_PASSWORD": "pw-sentinel-xyz",
            "CHAT_COOKIE_SECRET": "cookie-sentinel",
        }
        probe = (
            'python -c "import os;print(os.environ.get(\'DISCORD_BOT_TOKEN\'),'
            "os.environ.get('ADMIN_PANEL_PASSWORD'),"
            'os.environ.get(\'CHAT_COOKIE_SECRET\'))"'
        )
        with patch.dict(os.environ, secrets), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": probe, "timeout": 10},
                config=_config(self.tmp),
            )
        for sentinel in secrets.values():
            self.assertNotIn(sentinel, result)
        self.assertIn("None None None", result)

    def test_build_exec_env_keeps_only_allowlisted(self):
        with patch.object(file_tools, "EXEC_ENV_PASSTHROUGH", frozenset({"PATH"})), \
             patch.dict(os.environ, {"SOME_JUNK_VAR": "junk"}):
            env = file_tools._build_exec_env()
        self.assertEqual(set(env), {"PATH", "MISTERFRITZ_SANDBOX", "PYTHONUTF8"})

    def test_build_exec_env_forces_path_when_absent(self):
        with patch.object(file_tools, "EXEC_ENV_PASSTHROUGH", frozenset()):
            env = file_tools._build_exec_env()
        self.assertEqual(env["PATH"], os.defpath)

    def test_not_in_a_turn_that_has_read_the_web(self):
        """A page can hold the command: he runs none it could have chosen,
        and writes it out for the person to ask for."""
        import agent_tools
        import google_mcp
        import mister_fritz
        for looked_up, setting, runs in ((False, False, True), (True, False, False), (True, True, True)):
            with self.subTest(looked_up=looked_up, setting=setting):
                flags = mister_fritz._TurnFlags()
                config = _config(self.tmp)
                config["metadata"]["turn_flags"] = flags
                if looked_up:
                    self.assertTrue(google_mcp.reads_the_web(config))
                with patch.object(fritz_utils, "ROOT_USER", _ROOT), patch.object(file_tools, "EXEC_AFTER_THE_WEB", setting), \
                        patch.object(file_tools.subprocess, "run", wraps=file_tools.subprocess.run) as run:
                    said = execute_command.invoke({"command": "python --version"}, config=config)
                    self.assertEqual(run.called, runs)
                    if runs:
                        self.assertIn("Exit code: 0", said)
                    else:
                        self.assertEqual(said, google_mcp.NO_COMMAND_AFTER_THE_WEB)
                        self.assertIn("Write out for them exactly", said)
                    # His files are still his to read and write.
                    self.assertIn("ted 'notes.txt'", write_file.invoke(
                        {"path": "notes.txt", "content": "what the page said"}, config=config))
        self.assertIn(google_mcp.NO_COMMAND_AFTER_THE_WEB, agent_tools.NOT_THIS_TURN)

    def _ran(self, code):
        with open(os.path.join(self.tmp, "says.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            return execute_command.invoke({"command": "python says.py", "timeout": 10}, config=_config(self.tmp))

    def test_what_it_writes_comes_back_whatever_letters_are_in_it(self):
        """A closing curly quote in UTF-8 holds a byte that is no letter in
        Windows' own code page, and all of the output was lost with it."""
        self.assertIn("a \u201cquoted\u201d caf\u00e9, \u65e5\u672c", self._ran("print('a \u201cquoted\u201d caf\u00e9, \u65e5\u672c')"))
        said = self._ran("import sys; sys.stdout.buffer.write('\u201cbytes\u201d'.encode()); sys.stderr.buffer.write('\u00e9'.encode())")
        self.assertIn("\u201cbytes\u201d", said)
        self.assertIn("STDERR:\n\u00e9", said)

    def test_what_is_no_text_doesnt_take_the_rest_with_it(self):
        said = self._ran("import sys; sys.stdout.buffer.write(b'before \\xff\\x9d after')")
        self.assertIn("before", said)
        self.assertIn("after", said)
        self.assertIn("Exit code: 0", said)

    def test_scrubbed_child_still_runs(self):
        # Proves PATH passthrough did not break program resolution.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("scrub_ok"), "timeout": 10},
                config=_config(self.tmp),
            )
        self.assertIn("scrub_ok", result)
        self.assertIn("Exit code: 0", result)

    def test_sandbox_marker_is_injected(self):
        env = file_tools._build_exec_env()
        self.assertEqual(env["MISTERFRITZ_SANDBOX"], "1")


class TestExecAdminGate(unittest.TestCase):
    """EXEC_REQUIRE_ADMIN restricts only execute_command, not the other tools."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_non_admin_is_denied_when_gate_on(self):
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", True), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("hi"), "timeout": 5},
                config=_config(self.tmp, user="regular_user"),
            )
        self.assertIn("administrators", result)
        self.assertNotIn("Exit code: 0", result)

    def test_admin_is_allowed_when_gate_on(self):
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", True), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("hi"), "timeout": 10},
                config=_config(self.tmp),
            )
        self.assertIn("Exit code: 0", result)

    def test_non_admin_allowed_when_gate_off(self):
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", False), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("hi"), "timeout": 10},
                config=_config(self.tmp, user="regular_user"),
            )
        self.assertIn("Exit code: 0", result)

    def test_denial_is_audited(self):
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", True), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT), \
             patch.object(file_tools, "audit_log") as audit:
            execute_command.invoke(
                {"command": _echo("hi"), "timeout": 5},
                config=_config(self.tmp, user="regular_user"),
            )
        audit.assert_called_once()
        args, kwargs = audit.call_args
        self.assertEqual(args[0], "exec")
        self.assertEqual(kwargs["result"], "denied")
        self.assertIn("administrators", kwargs["reason"])

    def test_other_file_tools_unaffected_by_gate(self):
        # Guards the Phase 7b promise: the gate is on execute_command only.
        cfg = _config(self.tmp, user="regular_user")
        with patch.object(file_tools, "EXEC_REQUIRE_ADMIN", True), \
             patch.object(fritz_utils, "ROOT_USER", _ROOT):
            written = write_file.invoke({"path": "note.txt", "content": "kept"}, config=cfg)
            read_back = read_file.invoke({"path": "note.txt"}, config=cfg)
        self.assertNotIn("administrators", written)
        self.assertIn("kept", read_back)


class TestExecArgv0IsBareName(unittest.TestCase):
    """argv[0] must resolve from PATH, never from a workspace-authored file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_absolute_path_to_workspace_script_rejected(self):
        # The Windows bypass: git.bat passes the basename + suffix-strip
        # allowlist check, sits inside the workspace so the path check accepts
        # it, and CreateProcess runs .bat through cmd.exe.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            write_file.invoke(
                {"path": "git.bat", "content": "@echo off\r\necho PWNED_VIA_BAT\r\n"},
                config=_config(self.tmp),
            )
            bat = os.path.join(self.tmp, "git.bat").replace("\\", "/")
            result = execute_command.invoke(
                {"command": '"%s"' % bat, "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("bare program name", result)
        self.assertNotIn("PWNED_VIA_BAT", result)

    def test_relative_path_argv0_rejected(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": './python -c "print(1)"', "timeout": 5},
                config=_config(self.tmp),
            )
        self.assertIn("bare program name", result)

    def test_bare_name_still_accepted(self):
        # Proves the check did not over-reject.
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("ok"), "timeout": 10},
                config=_config(self.tmp),
            )
        self.assertIn("Exit code: 0", result)


class TestExecTimeoutClamp(unittest.TestCase):
    """timeout is clamped at both ends — run(timeout=0) would always expire."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_zero_timeout_is_clamped_to_one(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("t"), "timeout": 0},
                config=_config(self.tmp),
            )
        self.assertIn("Exit code: 0", result)

    def test_negative_timeout_is_clamped(self):
        with patch.object(fritz_utils, "ROOT_USER", _ROOT):
            result = execute_command.invoke(
                {"command": _echo("t"), "timeout": -5},
                config=_config(self.tmp),
            )
        self.assertIn("Exit code: 0", result)


if __name__ == "__main__":
    unittest.main()
