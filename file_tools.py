import contextlib
import ctypes
import functools
import logging
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import programs
import tokens
import workspace_search
from fritz_utils import (
    EXEC_AFTER_THE_WEB,
    EXEC_ALLOWED_COMMANDS,
    EXEC_ENV_PASSTHROUGH,
    EXEC_OUTPUT_TRUNCATE,
    EXEC_REQUIRE_ADMIN,
    EXEC_TIMEOUT_MAX,
    MAX_FILE_SIZE_BYTES,
    MAX_READ_LINES,
    did,
    is_admin,
)
from observability import METRICS, audit_log, time_tool
from workspace_search import _is_link, _real, _within, written

logger = logging.getLogger(__name__)

# Backwards-compatible aliases — the test suite and other modules may still
# import these names. The values are now sourced from fritz_utils.
#
# NOTE for tests: these are from-imports, so they are patched as
# file_tools.EXEC_ALLOWED_COMMANDS / file_tools.EXEC_REQUIRE_ADMIN, NOT as
# fritz_utils.<name>. (fritz_utils.ROOT_USER is different — is_admin reads it
# from its own module globals at call time, so patching fritz_utils works there.)
MAX_FILE_SIZE = MAX_FILE_SIZE_BYTES
# The most of a file read_file gives at once, in tokens (tokens.about), besides
# MAX_READ_LINES: some 500 lines of code. Lines alone are no bound: three files
# of 500 long ones took up his whole context, and the question with it. And
# the most of a folder list_directory names: 2,500 pictures were 65,000.
READ_MAX_TOKENS = 8000
MAX_EXEC_TIMEOUT = EXEC_TIMEOUT_MAX


def _timed(name: str):
    """Decorator: wrap the function in time_tool so counter + latency are
    both recorded. Stack BEFORE @tool so LangChain wraps an already-timed fn.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with time_tool(name):
                return fn(*args, **kwargs)
        return wrapper
    return deco


def _audit_identity(config: RunnableConfig) -> tuple[str, str]:
    """Pull user_id + workspace_root out of the agent config for audit logging.
    Defaults are safe placeholders so a malformed config doesn't crash the audit
    write — the helper is best-effort and never raises."""
    metadata = (config or {}).get("metadata", {}) or {}
    return (
        str(metadata.get("user_id") or "(unknown)"),
        str(metadata.get("workspace_root") or "(no-workspace)"),
    )


def _authorize(config: RunnableConfig) -> None:
    """Verify the request has a workspace_root set.

    Per-user workspaces (Phase 7b) mean any user can use file tools — they're
    sandboxed to their own dir. The actual authorisation happens at /workspace
    enable time and is enforced by _resolve_safe_path keeping operations
    inside the workspace.
    """
    metadata = config.get("metadata", {})
    if not metadata.get("workspace_root"):
        raise PermissionError(
            "You do not have a workspace. Run /workspace enable to create one."
        )


def _get_workspace(config: RunnableConfig) -> str:
    """Extract and validate the workspace root from config metadata, with authorization."""
    _authorize(config)
    metadata = config.get("metadata", {})
    workspace = metadata.get("workspace_root")
    if not workspace:
        raise ValueError(
            "No workspace directory is set. The user must first use the /workspace command "
            "to set a directory before file operations can be used."
        )
    workspace = os.path.abspath(workspace)
    if not os.path.isdir(workspace):
        raise ValueError(f"Workspace directory does not exist: {workspace}")
    return workspace


def _resolve_safe_path(workspace: str, relative_path: str) -> str:
    """Resolve a relative path within the workspace, preventing traversal attacks."""
    # Normalize and join
    joined = os.path.normpath(os.path.join(workspace, relative_path))
    # Ensure the resolved path is within the workspace
    if not joined.startswith(os.path.normpath(workspace) + os.sep) and joined != os.path.normpath(workspace):
        raise ValueError(f"Path '{relative_path}' resolves outside the workspace. Access denied.")
    # normpath folds ".." as text, following no link: a link in the workspace
    # to a folder or file outside it (one a cloned repository brings, say)
    # passed that, so where the path leads is checked too, the workspace's
    # own links followed alike. A link swapped between this and the open is
    # not caught: nothing here makes links, but a program run may.
    if not _within(_real(workspace), joined):
        raise ValueError(f"Path '{relative_path}' leads outside the workspace through a link. Access denied.")
    return joined


# LangChain runs the tools of one turn side by side. Two edits of a file both
# read the old one then, and the later put the earlier's work out again while
# each was said to be done: so one is made at a time, from its reading on.
_WRITING = threading.Lock()


def _one_at_a_time(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _WRITING:
            return fn(*args, **kwargs)
    return wrapper


# Whether this is Windows: a name of the module's own, so a test can say so
# (os.name itself is read all over the standard library).
_WINDOWS = os.name == "nt"


def _plain(text: str) -> str:
    """`text` with every line ended by \\n, as the model writes them."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _ended_as(new: str, path: str, text: str) -> str:
    """`new` with the line ends that `text`, what the file at `path` holds,
    has most of. With none in it yet, `new` as it is given; but in a batch
    file, Windows' command line loses its place without its own."""
    theirs, both = _plain(text).count("\n"), text.count("\r\n")
    alone = text.count("\n") - both
    if theirs:
        end = max((alone, "\n"), (both, "\r\n"), (theirs - both - alone, "\r"), key=lambda one: one[0])[1]
    elif path.lower().endswith((".bat", ".cmd")):
        end = "\r\n"
    else:
        return new
    return _plain(new).replace("\n", end)


def _put(target: str, data: bytes) -> None:
    """Have the file at `target` hold `data`, or stay as it is: `data` is
    written beside it first, and takes its place once all of it is on the
    disk. So a full disk, or his being stopped half way, costs nobody their
    file. OSError if it can't be done, and then nothing has changed."""
    target = os.path.realpath(target)           # a link to it stays one
    was = os.stat(target) if os.path.exists(target) else None
    # Putting another file in its place would get round this, but on Windows.
    if was and not os.access(target, os.W_OK):
        raise PermissionError(f"{target} is read-only")
    # A short name: a path on Windows has 260 characters, all told.
    part = os.path.join(os.path.dirname(target), f".fritz~{uuid.uuid4().hex[:6]}")
    try:
        with open(part, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if was and not _WINDOWS:                # still its owner's, or its group's
            for owner in (was.st_uid, -1):
                with contextlib.suppress(OSError):
                    os.chown(part, owner, was.st_gid)
                    break
            # Some mounts have one mode for everything, and refuse to be told.
            if os.stat(part).st_mode != was.st_mode:
                os.chmod(part, was.st_mode & 0o7777)
        for wait in (0.02, 0.04, 0.08, 0.16, None):
            try:
                return _swap(part, target)
            except PermissionError:             # a virus scanner has it for a moment, say
                if wait is None:
                    raise
                time.sleep(wait)
    except BaseException:
        if not was or os.path.exists(target):   # never the only one there is
            with contextlib.suppress(OSError):
                os.remove(part)
        raise


def _swap(part: str, target: str) -> None:
    """`part` in the place of `target`. If that is a file there already,
    Windows has a call that leaves it what isn't in its contents: who may
    read it, that it is hidden, that it came from the web."""
    if not _WINDOWS or not os.path.exists(target):
        return os.replace(part, target)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if kernel32.ReplaceFileW(ctypes.c_wchar_p(target), ctypes.c_wchar_p(part), None, 0, None, None):
        return
    why = ctypes.get_last_error()
    if not os.path.exists(target):              # it may be gone, and `part` not yet there
        return os.replace(part, target)
    raise ctypes.WinError(why)


def _not_put(path: str, e: OSError) -> tuple[str, str]:
    """What the audit log and the model are told of a file _put couldn't write."""
    if isinstance(e, PermissionError):
        return "permission_denied", (
            f"Error: Permission denied writing to '{path}'. It may be read-only, or open in another program. "
            "No file was changed.")
    return "error", f"Error: '{path}' could not be written: {e.strerror or type(e).__name__}. No file was changed."


def _no_letter(e: UnicodeEncodeError) -> str:
    """The first character that couldn't be written, to be named."""
    one = e.object[e.start]
    return one if one.isprintable() else ascii(one).strip("'")


@tool(parse_docstring=True)
@_timed("list_directory")
def list_directory(config: RunnableConfig, path: str = ".", include_hidden: bool = False) -> str:
    """Lists files and directories at the given path within the workspace.

    Args:
        config: The RunnableConfig containing workspace_root in metadata.
        path: Relative path within the workspace to list. Defaults to workspace root.
        include_hidden: Whether to include hidden files/directories (starting with .).

    Returns:
        A formatted listing of directory contents with type indicators.
    """
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)

    if not os.path.isdir(target):
        return f"Error: '{path}' is not a directory."

    try:
        entries = sorted(os.listdir(target))
    except PermissionError:
        return f"Error: Permission denied reading '{path}'."

    if not include_hidden:
        entries = [e for e in entries if not e.startswith('.')]

    if not entries:
        return f"Directory '{path}' is empty."

    lines = []
    dirs = []
    files = []
    away = []
    root_real = _real(workspace)
    for entry in entries:
        full = os.path.join(target, entry)
        if _is_link(full) and not _within(root_real, full):
            away.append(f"  {entry}")          # named, never looked into
        elif os.path.isdir(full):
            dirs.append(f"  {entry}/")
        else:
            try:
                files.append(f"  {entry}  ({_format_size(os.path.getsize(full))})")
            except OSError:                    # a link to nothing, say
                files.append(f"  {entry}  (can't be read)")

    if dirs:
        lines.append("Directories:")
        lines.extend(dirs)
    if files:
        lines.append("Files:")
        lines.extend(files)
    if away:
        lines.append("Links that lead outside the workspace (not followed):")
        lines.extend(away)

    rel = os.path.relpath(target, workspace)
    header = f"Contents of '{rel}':" if rel != '.' else "Contents of workspace root:"
    left = READ_MAX_TOKENS
    for shown, line in enumerate(lines):
        left -= tokens.about(line) + 1
        if left < 0:
            more = sum(line.startswith("  ") for line in lines[shown:])
            return "\n".join([header, *lines[:shown], f"... and {more} more, of {len(entries)} in all, which there is no room for here"])
    return header + "\n" + "\n".join(lines)


@tool(parse_docstring=True)
@_timed("read_file")
def read_file(config: RunnableConfig, path: str, offset: int = 0, limit: Optional[int] = None) -> str:
    """Reads the contents of a file within the workspace.

    Args:
        config: The RunnableConfig containing workspace_root in metadata.
        path: Relative path to the file within the workspace.
        offset: Line number to start reading from (0-indexed). Defaults to 0.
        limit: Maximum number of lines to read. Defaults to 500.

    Returns:
        The file contents with line numbers.
    """
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)

    if not os.path.isfile(target):
        return f"Error: '{path}' is not a file or does not exist."

    file_size = os.path.getsize(target)
    if file_size > MAX_FILE_SIZE:
        return f"Error: File is too large ({_format_size(file_size)}). Maximum is {_format_size(MAX_FILE_SIZE)}."

    if limit is None:
        limit = MAX_READ_LINES

    try:
        with open(target, 'rb') as f:
            raw = f.read()
    except PermissionError:
        return f"Error: Permission denied reading '{path}'."
    all_lines = workspace_search.lines(raw)

    total_lines = len(all_lines)
    selected = all_lines[offset:offset + limit]

    if not selected:
        return f"No content at offset {offset}. File has {total_lines} lines."

    # Format with line numbers, as many as there is room for
    numbered, left = [], READ_MAX_TOKENS
    for i, line in enumerate(selected, start=offset + 1):
        row = f"{i:>5} | {line.rstrip()}"
        left -= tokens.about(row) + 1
        if left < 0:
            if not numbered:             # one line alone is past it: a page of a program made small, say
                numbered.append(f"{row[:READ_MAX_TOKENS]}… [the rest of this line is too long to be shown]")
            break
        numbered.append(row)

    shown = offset + len(numbered)
    header = f"File: {path} ({total_lines} lines total)"
    if len(numbered) < len(selected):
        header += f" [showing lines {offset + 1}-{shown}: no more fits at once, so read on from offset {shown}]"
    elif offset > 0 or shown < total_lines:
        header += f" [showing lines {offset + 1}-{shown}]"
    if written(raw) is None:
        header += " [not all of it reads as text, so it can't be edited]"

    return header + "\n" + "\n".join(numbered)


def _after_reading(config: RunnableConfig) -> str:
    """Why no file may be changed on this turn, or "": it has read the owner's
    Google, and what an email had him write a later turn would read back,
    with the web and commands to hand."""
    import google_mcp
    return google_mcp.not_kept(config, google_mcp.NO_FILE_AFTER_READING)


@tool(parse_docstring=True)
@_timed("write_file")
@_one_at_a_time
def write_file(config: RunnableConfig, path: str, content: str) -> str:
    """Writes content to a file within the workspace. Creates the file if it doesn't exist,
    or overwrites it if it does. Creates parent directories as needed.

    Args:
        config: The RunnableConfig containing workspace_root in metadata.
        path: Relative path to the file within the workspace.
        content: The full content to write to the file.

    Returns:
        A confirmation message.
    """
    if refused := _after_reading(config):
        return refused
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)

    if os.path.isdir(target):
        return f"Error: '{path}' is a directory."
    existed = os.path.isfile(target)
    user_id, workspace_root = _audit_identity(config)
    # One that is there already keeps its line ends, and is written as it was
    # where that has every letter of the new text. But for a script that names
    # what runs it: with Windows' line ends, nothing on Linux finds that.
    was = None
    with contextlib.suppress(OSError):
        if existed and os.path.getsize(target) <= MAX_FILE_SIZE:
            with open(target, 'rb') as f:
                was = written(f.read())
    if existed and was is None and "\N{REPLACEMENT CHARACTER}" in content:
        # As read_file showed it: what those stand for would be gone.
        return (f"Error: Not all of '{path}' reads as text, and what doesn't would be lost. "
                "It was not changed. Save the new text under another name.")
    text = _plain(content) if content.startswith("#!") else _ended_as(content, target, was.text if was else "")
    kept = []
    try:
        try:
            data = was.coded(text) if was else text.encode('utf-8')
            if was and was.encoding != "utf-8":
                kept.append(f"saved as {was.encoding}, as it was")
        except UnicodeEncodeError:
            data = text.encode('utf-8')
            kept.append(f"now saved as UTF-8, as {was.encoding} hasn't all of its letters")
    except UnicodeEncodeError as e:
        return f"Error: '{_no_letter(e)}' is no character that can be written. No file was changed."
    bytes_written = len(data)
    try:
        # Create parent directories if needed
        os.makedirs(os.path.dirname(target), exist_ok=True)
        _put(target, data)
    except OSError as e:
        result, why = _not_put(path, e)
        audit_log(
            "file_write", user_id=user_id, workspace=workspace_root,
            path=path, bytes=bytes_written, existed=existed, result=result,
        )
        return why

    audit_log(
        "file_write", user_id=user_id, workspace=workspace_root,
        path=path, bytes=bytes_written, existed=existed, result="ok",
    )
    line_count = content.count('\n') + (1 if content and not content.endswith('\n') else 0)
    if "\r\n" in text and "\r\n" not in content:
        kept.append("with Windows line ends" + (", as it had" if existed else ""))
    did(config, f"{'changed' if existed else 'written'} '{path}'")
    action = "Updated" if existed else "Created"
    return "; ".join([f"{action} '{path}' ({line_count} lines, {_format_size(bytes_written)})", *kept])


@tool(parse_docstring=True)
@_timed("edit_file")
@_one_at_a_time
def edit_file(config: RunnableConfig, path: str, old_text: str, new_text: str) -> str:
    """Performs a targeted text replacement in a file within the workspace.
    Replaces the first occurrence of old_text with new_text.

    Args:
        config: The RunnableConfig containing workspace_root in metadata.
        path: Relative path to the file within the workspace.
        old_text: The exact text to find and replace. Must match exactly.
        new_text: The text to replace it with.

    Returns:
        A confirmation message showing the edit was applied.
    """
    if refused := _after_reading(config):
        return refused
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)
    user_id, workspace_root = _audit_identity(config)

    if not os.path.isfile(target):
        return f"Error: '{path}' does not exist."
    file_size = os.path.getsize(target)
    if file_size > MAX_FILE_SIZE:
        return f"Error: File is too large ({_format_size(file_size)}). Maximum is {_format_size(MAX_FILE_SIZE)}."

    try:
        with open(target, 'rb') as f:
            was = written(f.read())
    except PermissionError:
        return f"Error: Permission denied reading '{path}'."
    if was is None:
        return (f"Error: Not all of '{path}' reads as text, so it can't be edited without losing some of it. "
                "It was not changed. Don't write it over either: tell them.")

    # Looked for with every line end the same, as the model saw the file, and
    # changed where that is in the file: the rest of it stays as it is.
    # (A pattern that takes any line end there can take ages to look for.)
    content, sought = _plain(was.text), _plain(old_text)
    first = content.find(sought)
    if first < 0:
        return f"Error: The specified text was not found in '{path}'. Make sure the text matches exactly, including whitespace and indentation."
    occurrences = content.count(sought)
    ends = [len(end) for end in re.findall("\r\n|\r|\n", was.text)]

    def there(at: int) -> int:
        """That place in the file's own text, where a line end may be two."""
        before = ends[:content.count("\n", 0, at)]
        return at + sum(before) - len(before)

    rest = was.text[there(first + len(sought)):]
    try:
        data = was.coded(was.text[:there(first)] + _ended_as(new_text, target, was.text) + rest)
    except UnicodeEncodeError as e:
        return f"Error: '{path}' is saved as {was.encoding}, which has no '{_no_letter(e)}'. It was not changed."
    try:
        _put(target, data)
    except OSError as e:
        result, why = _not_put(path, e)
        audit_log(
            "file_edit", user_id=user_id, workspace=workspace_root,
            path=path, old_len=len(old_text), new_len=len(new_text), result=result,
        )
        return why

    audit_log(
        "file_edit", user_id=user_id, workspace=workspace_root,
        path=path, old_len=len(old_text), new_len=len(new_text),
        replaced=1, remaining_occurrences=max(0, occurrences - 1), result="ok",
    )
    did(config, f"changed '{path}'")
    info = f"Edited '{path}': replaced 1 occurrence"
    if occurrences > 1:
        info += f" ({occurrences - 1} additional occurrence(s) remain)"
    return info


# How long one search of the workspace may take: see workspace_search.
SEARCH_SECONDS = 15.0


@tool(parse_docstring=True)
@_timed("search_files")
def search_files(config: RunnableConfig, pattern: str, path: str = ".", file_glob: str = "*") -> str:
    """Searches for a text pattern across files in the workspace, similar to grep.

    Args:
        config: The RunnableConfig containing workspace_root in metadata.
        pattern: The regex pattern to search for in file contents.
        path: Relative directory path to search in. Defaults to workspace root.
        file_glob: Glob pattern to filter files (e.g. "*.py" at any depth, "**/*.js", "src/*.ts"). Defaults to all files.

    Returns:
        Matching lines with file paths and line numbers.
    """
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)

    if not os.path.isdir(target):
        return f"Error: '{path}' is not a directory."

    max_matches = 100
    said, ended = workspace_search.run(
        SEARCH_SECONDS, pattern=pattern, target=target, workspace=workspace, file_glob=file_glob,
        max_file_size=MAX_FILE_SIZE, max_matches=max_matches,
    )
    for why in said:
        if isinstance(why, str):
            return f"Error: Invalid regex pattern: {why}"
    files_searched = said.count(True)
    matches = [f"  {match[0]}:{match[1]}: {match[2]}" for match in said if isinstance(match, list)]
    stopped = ""
    if ended:
        stopped = (f"stopped after {SEARCH_SECONDS:.0f} seconds with more to search: "
                   "try a simpler pattern, or a smaller folder")
    elif None not in said:
        logger.warning("A search ended before it was done, having said %d things", len(said))
        stopped = "it ended before it was done"

    if stopped and not matches:
        return f"Error: nothing found in {files_searched} files, and {stopped}."
    if not matches:
        if not files_searched:
            return f"No file matching '{file_glob}' in '{path}' could be searched, so no matches."
        return f"No matches found for '{pattern}' in {files_searched} files."

    header = f"Found {len(matches)} match(es) across {files_searched} files:"
    if len(matches) >= max_matches:
        header += f" (results truncated at {max_matches})"
    elif stopped:
        header += f" ({stopped})"
    return header + "\n" + "\n".join(matches)


def _build_exec_env() -> dict[str, str]:
    """Explicit environment for execute_command children.

    subprocess inherits os.environ by default, which hands every child the
    bot's secrets — DISCORD_BOT_TOKEN, ADMIN_PANEL_PASSWORD, CHAT_COOKIE_SECRET,
    OLLAMA_HOST. Pass an allowlist instead (EXEC_ENV_PASSTHROUGH).
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in EXEC_ENV_PASSTHROUGH
    }
    # POSIX resolves argv[0] via os.get_exec_path(env); with no PATH in the
    # child env nothing is findable at all. On Windows CreateProcess searches
    # the *parent's* PATH, but children that spawn their own tools still need it.
    if not env.get("PATH"):
        env["PATH"] = os.defpath
    # What it writes is read as UTF-8 (execute_command), and Python on Windows
    # writes its own code page to a pipe unless told.
    env["PYTHONUTF8"] = "1"
    # Lets a workspace script tell it is running under the bot sandbox.
    env["MISTERFRITZ_SANDBOX"] = "1"
    return env


def _exec_denied_reason(user_id: str) -> Optional[str]:
    """Return a refusal message if this user may not run programs, else None.

    Returns a string rather than raising (unlike _authorize) so the refusal
    reaches the LLM as a normal tool result and lands in the audit log.

    DELIBERATELY calls is_admin WITHOUT display_name, unlike the slash-command
    gate in bot_commands. That means ADMIN_LEGACY_NAME_MATCH cannot open this
    door even when it is switched on: arbitrary code execution as the bot's OS
    user is a strictly larger privilege than any slash command, and it should
    never be granted on a name Discord lets people change at will. The two
    gates agree while the flag is off (its shipped default); when it is on,
    exec stays closed and that is the intended asymmetry, not an oversight.
    """
    if not EXEC_REQUIRE_ADMIN:
        return None
    if is_admin(user_id):
        return None
    return (
        "Error: Running commands is restricted to administrators. "
        "The other file tools (read, write, edit, search, list) are still "
        "available in your workspace."
    )


def may_run_programs(user_id: str) -> bool:
    """Whether execute_command would run any for `user_id`, a turn's own."""
    return bool(EXEC_ALLOWED_COMMANDS) and _exec_denied_reason(user_id) is None


def _is_rooted(path: str) -> bool:
    """True if `path` is anchored somewhere other than the current directory.

    Cross-platform stand-in for os.path.isabs(), which cannot be used for
    containment checks: on Windows, ntpath.isabs() reports False for paths that
    are absolutely rooted in every sense that matters here —

        ntpath.isabs('/etc/passwd')              -> False
        ntpath.isabs('\\\\Users\\\\me\\\\.ssh\\\\id_rsa')  -> False
        ntpath.isabs('C:x')                      -> False   (drive-relative)

    while posixpath.isabs('/etc/passwd') is True. A guard written on isabs()
    therefore silently does nothing on Windows.

    Anything that is not rooted is interpreted relative to the workspace (which
    is the subprocess cwd) and is safe by construction, modulo the '..' check.
    """
    if not path:
        return False
    if path[0] in ("/", "\\"):
        return True
    # Drive-qualified: "C:\x", "C:/x" and the drive-relative "C:x" alike.
    return bool(re.match(r"^[A-Za-z]:", path))


def _validate_command_argv(argv: list[str], workspace: str) -> Optional[str]:
    """Validate a parsed argv list. Returns an error message if rejected, else None.

    Enforces:
      - argv[0] must be a bare program name, resolved from PATH.
      - argv[0] (lowercased, suffix-stripped) must be in EXEC_ALLOWED_COMMANDS.
      - No argument may contain '..' as a path component or be an absolute path
        that escapes the workspace, nor lead outside it through a link; nor
        may the value of one written --name=value.
    """
    if not argv:
        return "Error: Empty command."

    # argv[0] must be a bare program name resolved from PATH. Without this, an
    # absolute path to a workspace file the user just wrote with write_file
    # (e.g. <workspace>/git.bat) passes the basename + suffix-strip check below
    # and executes — CreateProcess runs .bat/.cmd through cmd.exe.
    if _is_rooted(argv[0]) or re.search(r"[\\/]", argv[0]):
        return (
            f"Error: '{argv[0]}' must be a bare program name, not a path. "
            "Commands are resolved from PATH only."
        )

    program = os.path.basename(argv[0]).lower()
    # Strip Windows .exe / .cmd / .bat suffixes for the allowlist check.
    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        if program.endswith(suffix):
            program = program[: -len(suffix)]
            break

    if program not in EXEC_ALLOWED_COMMANDS:
        return (
            f"Error: Command '{program}' is not in the allowlist. "
            f"Allowed: {', '.join(sorted(EXEC_ALLOWED_COMMANDS))}."
        )

    root_real = _real(workspace)
    for arg in argv[1:]:
        # Reject explicit parent traversal as a path segment.
        # Split on both separators so we catch ../ and ..\ on either platform.
        segments = re.split(r"[\\/]+", arg)
        if ".." in segments:
            return f"Error: Argument '{arg}' contains '..' which is not allowed."

        # If the arg is rooted anywhere but the workspace, reject it.
        #
        # Deliberately NOT `os.path.isabs`. On Windows, ntpath.isabs() returns
        # False for a single-separator-rooted path — isabs('/etc/passwd'),
        # isabs('\\Users\\me\\.ssh\\id_rsa') and isabs('C:x') are all False —
        # so guarding on it made this check inert on Windows and let arguments
        # rooted outside the workspace straight through. _is_rooted() treats
        # anything with a leading separator or a drive prefix as rooted on
        # every platform, which is the property this check actually needs.
        #
        # Each link followed (_real): a relative argument runs from the
        # workspace (the subprocess cwd), so one through a link in it to a
        # folder outside ("cat away/secret", "git -C away") leads out too.
        # As does the value of --name=value. A string that is no path stays
        # inside, as no link leads anywhere from it.
        for each in (arg, *([arg.split("=", 1)[1]] if "=" in arg else [])):
            if _is_rooted(each):
                if not _within(root_real, each):
                    return f"Error: Argument '{arg}' resolves outside the workspace."
            elif each and not _within(root_real, os.path.join(workspace, each)):
                return f"Error: Argument '{arg}' leads outside the workspace through a link."

    return None


def _as_run(argv: list[str]) -> list[str]:
    """The argv as it is run.

    On Windows `python3` is, unless Python came from the Microsoft Store
    (which brings `python` as well), the Store's stand-in: an app alias that
    says Python was not found. Models used to Linux reach for it first, and
    gpt-oss once took Python for missing (plan 18, M9's coding bench), so
    there it is run as `python`, where that is allowed.

    And npm and npx are batch files there, which Windows runs only by their
    whole name: he told people who had npm that they hadn't. A program's own
    .exe goes first, as Windows would find it.
    """
    if not _WINDOWS:
        return argv
    if argv[0].lower() in ("python3", "python3.exe") and "python" in EXEC_ALLOWED_COMMANDS:
        return ["python", *argv[1:]]
    whole = _is_batch(argv[0])
    if (whole or not os.path.splitext(argv[0])[1]) and (found := _batch_file(argv[0])):
        if whole or not _has_exe(argv[0]):
            return [found, *argv[1:]]
    return argv


def _is_batch(program: str) -> bool:
    return program.lower().endswith((".bat", ".cmd"))


def _batch_file(name: str) -> Optional[str]:
    """The batch file that `name` is on PATH, by its whole path. By its name
    alone, cmd.exe ran one of that name in the workspace instead; and
    shutil.which left to itself looks in the folder this runs in first."""
    for folder in os.get_exec_path():
        if os.path.isabs(folder) and (found := shutil.which(os.path.join(folder, name))):
            return found if _is_batch(found) else None
    return None


def _has_exe(name: str) -> bool:
    """Whether Windows finds a `name`.exe to run, where it looks for one."""
    return bool(ctypes.windll.kernel32.SearchPathW(None, name, ".exe", 0, None, None))


# What has a meaning of its own to Windows' command line.
_CMDS_OWN = re.compile(r'[&|<>^%"\r\n]')


def _not_for_cmd(argv: list[str]) -> Optional[str]:
    """Why an argv as it is run can't be, if it can't: Windows gives a batch
    file to cmd.exe, which reads the arguments anew. `npm.cmd run x&whoami`
    ran whoami, which isn't in the allowlist."""
    if not (_WINDOWS and _is_batch(argv[0])):
        return None
    if not os.path.isabs(argv[0]):
        return f"Error: Program '{argv[0]}' not found in PATH."
    for arg in argv[1:]:
        if own := _CMDS_OWN.search(arg):
            name = os.path.splitext(os.path.basename(argv[0]))[0]
            return (f"Error: Argument {arg!r} can't be given to {name}: it is a batch file on Windows, whose command "
                    f"line takes {own[0]!r} for something of its own.")
    return None


def _written_out(argv: list[str]) -> list[str] | str:
    """An argv for Popen. A batch file's is written here, with quotes around
    all but plain words: Popen has them only where there is a space, and an
    argument that was one bracket ended a block of the batch file's own."""
    if not (_WINDOWS and _is_batch(argv[0])):
        return argv
    # A backslash before the closing quote would make it one of the argument's.
    return " ".join(part if re.fullmatch(r"[\w./\\:=@+~-]+", part) else re.sub(r"(\\*)\Z", r'\1\1"', '"' + part, count=1)
                    for part in argv)


def _shortened(text: str, most: int) -> str:
    """`text`, without its middle if it is longer than `most`."""
    if len(text) <= most:
        return text
    head = most * 3 // 8
    return (f"{text[:head]}\n... ({len(text) - most:,} characters are left out here) ...\n"
            f"{text[len(text) - (most - head):]}")


def _told(result: subprocess.CompletedProcess) -> str:
    """How a command went, in some EXEC_OUTPUT_TRUNCATE characters. How it
    ended comes first, and of long output its end is kept as well as its
    start: tests and builds say there what failed. With the start alone, a
    failure read as passing tests."""
    most = max(EXEC_OUTPUT_TRUNCATE, 0)
    for_err = min(len(result.stderr), max(most - len(result.stdout), most * 3 // 8))
    out, err = _shortened(result.stdout, most - for_err), _shortened(result.stderr, for_err)
    return "\n".join([f"Exit code: {result.returncode}", *([out] if out else []), *([f"STDERR:\n{err}"] if err else [])])


# What does the same where there is no such program. Windows has dir and type
# only within its command line.
_DOES_THAT = {"dir": "list_directory", "ls": "list_directory", "type": "read_file", "cat": "read_file",
              "head": "read_file", "tail": "read_file", "grep": "search_files"}


@tool(parse_docstring=True)
@_timed("execute_command")
def execute_command(config: RunnableConfig, command: str, timeout: int = 30) -> str:
    """Executes a command in the workspace directory and returns the output.
    The command runs with the workspace as the current working directory.

    Only commands whose program name is in the allowlist (see EXEC_ALLOWED_COMMANDS
    env var) are permitted, and the program name must be bare — no paths. Shell
    metacharacters are not interpreted — this runs via argv, not a shell.
    Arguments with '..' or absolute paths outside the workspace are rejected.
    The command runs with a scrubbed environment: only PATH and a small set of
    platform basics are passed through, so the bot's secrets are not visible.
    Depending on configuration this tool may be restricted to administrators.
    On Windows, `python3` runs as `python`.

    Args:
        config: The RunnableConfig containing workspace_root and user_id in metadata.
        command: The command to execute (parsed with shlex; no shell interpretation).
        timeout: Maximum seconds to wait for the command to finish. Defaults to 30, max 30.

    Returns:
        The command's exit code, then its stdout and stderr output.
    """
    # A command can send anything anywhere: not after the owner's mail was
    # read this turn.
    import google_mcp
    if google_mcp.read_this_turn(config):
        return google_mcp.NOT_AFTER_READING
    # Nor after the web: "to finish, run python -c …" is a line on a page.
    if google_mcp.looked_up_this_turn(config) and not EXEC_AFTER_THE_WEB:
        return google_mcp.NO_COMMAND_AFTER_THE_WEB
    workspace = _get_workspace(config)
    user_id, workspace_root = _audit_identity(config)

    # Clamped at both ends: with no time at all it is ended as it starts, so
    # an unclamped 0 or negative request could never succeed.
    timeout = max(1, min(timeout, MAX_EXEC_TIMEOUT))

    try:
        # posix=True works on Windows too for our purposes; we don't want cmd.exe semantics.
        argv = shlex.split(command, posix=True)
    except ValueError as e:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            command=command, result="parse_error",
        )
        return f"Error: Could not parse command: {e}"

    # Placed AFTER the parse and BEFORE _validate_command_argv on purpose:
    # parsing is side-effect-free, and keeping it first preserves the existing
    # parse_error audit path.
    denial = _exec_denied_reason(user_id)
    if denial is not None:
        logger.warning("Denied exec for non-admin %s in %s", user_id, workspace)
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="denied", reason=denial,
        )
        return denial

    rejection = _validate_command_argv(argv, workspace)
    program = shlex.join(argv[:1])       # as he wrote it: below it may be a whole path, with somebody's name in it
    if rejection is None:
        argv = _as_run(argv)
        rejection = _not_for_cmd(argv)
    if rejection is not None:
        logger.warning("Rejected command in %s: %s (%s)", workspace, command, rejection)
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="rejected", reason=rejection,
        )
        return rejection

    logger.info("Executing command in %s: %s", workspace, argv)
    try:
        result = programs.run(
            _written_out(argv),
            within=timeout,
            # The turn's, which its person may stop as this runs.
            stopped=(config.get("metadata") or {}).get("cancel_event"),
            cwd=workspace,
            # Not this PC's code page, text=True's own choice: a byte that has
            # no letter in it (one of a curly quote's, in Windows') ends the
            # thread that reads, and all of the output is lost without a word.
            encoding="utf-8",
            errors="replace",
            env=_build_exec_env(),
        )

        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, exit_code=result.returncode, result="ok",
        )
        did(config, f"run `{program}`")
        return _told(result)

    except FileNotFoundError:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="not_found",
        )
        instead = _DOES_THAT.get(argv[0].lower())
        return f"Error: Program '{argv[0]}' not found in PATH." + (f" The tool {instead} does the same." if instead else "")
    except subprocess.TimeoutExpired:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, timeout=timeout, result="timeout",
        )
        did(config, f"begun `{program}`, which ran out of time part way")
        return f"Error: Command timed out after {timeout} seconds. It was ended, and everything it had started with it."
    except programs.Stopped:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="stopped",
        )
        did(config, f"begun `{program}`, which was ended part way")
        return "Error: Command stopped before it was done, as this turn was."
    except Exception as e:
        METRICS.record_error("execute_command", e)
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="error", error=str(e),
        )
        return f"Error executing command: {e}"


def _format_size(size_bytes: int) -> str:
    """Format a file size in human-readable form."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def get_file_tools():
    """Returns the list of file operation tools."""
    return [list_directory, read_file, write_file, edit_file, search_files, execute_command]


def get_file_tools_description():
    """Returns a dictionary of file tools and their descriptions for the system prompt."""
    return {
        "list_directory": (list_directory, "List files and directories in the workspace. Provide a relative path."),
        "read_file": (read_file, "Read the contents of a file in the workspace. Supports offset and line limits."),
        "write_file": (write_file, "Write or create a file in the workspace. Provide relative path and full content."),
        "edit_file": (edit_file, "Edit a file by replacing a specific text string with new text. Targeted and safe."),
        "search_files": (search_files, "Search for a regex pattern across files in the workspace, like grep."),
        "execute_command": (execute_command, "Execute a shell command in the workspace directory and return the output. Use for running code, tests, builds, git commands, etc."),
    }
