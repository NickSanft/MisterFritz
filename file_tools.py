import functools
import logging
import os
import re
import shlex
import subprocess
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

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
    is_admin,
)
from observability import METRICS, audit_log, time_tool
from workspace_search import _is_link, _real, _within

logger = logging.getLogger(__name__)

# Backwards-compatible aliases — the test suite and other modules may still
# import these names. The values are now sourced from fritz_utils.
#
# NOTE for tests: these are from-imports, so they are patched as
# file_tools.EXEC_ALLOWED_COMMANDS / file_tools.EXEC_REQUIRE_ADMIN, NOT as
# fritz_utils.<name>. (fritz_utils.ROOT_USER is different — is_admin reads it
# from its own module globals at call time, so patching fritz_utils works there.)
MAX_FILE_SIZE = MAX_FILE_SIZE_BYTES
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
        with open(target, 'r', encoding='utf-8', errors='replace') as f:
            all_lines = f.readlines()
    except PermissionError:
        return f"Error: Permission denied reading '{path}'."

    total_lines = len(all_lines)
    selected = all_lines[offset:offset + limit]

    if not selected:
        return f"No content at offset {offset}. File has {total_lines} lines."

    # Format with line numbers
    numbered = []
    for i, line in enumerate(selected, start=offset + 1):
        numbered.append(f"{i:>5} | {line.rstrip()}")

    header = f"File: {path} ({total_lines} lines total)"
    if offset > 0 or offset + limit < total_lines:
        header += f" [showing lines {offset + 1}-{min(offset + limit, total_lines)}]"

    return header + "\n" + "\n".join(numbered)


@tool(parse_docstring=True)
@_timed("write_file")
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
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)

    # Create parent directories if needed
    parent = os.path.dirname(target)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)

    existed = os.path.isfile(target)
    user_id, workspace_root = _audit_identity(config)
    bytes_written = len(content.encode('utf-8'))
    try:
        with open(target, 'w', encoding='utf-8') as f:
            f.write(content)
    except PermissionError:
        audit_log(
            "file_write", user_id=user_id, workspace=workspace_root,
            path=path, bytes=bytes_written, existed=existed, result="permission_denied",
        )
        return f"Error: Permission denied writing to '{path}'."

    audit_log(
        "file_write", user_id=user_id, workspace=workspace_root,
        path=path, bytes=bytes_written, existed=existed, result="ok",
    )
    line_count = content.count('\n') + (1 if content and not content.endswith('\n') else 0)
    action = "Updated" if existed else "Created"
    return f"{action} '{path}' ({line_count} lines, {_format_size(bytes_written)})"


@tool(parse_docstring=True)
@_timed("edit_file")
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
    workspace = _get_workspace(config)
    target = _resolve_safe_path(workspace, path)
    user_id, workspace_root = _audit_identity(config)

    if not os.path.isfile(target):
        return f"Error: '{path}' does not exist."

    try:
        with open(target, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
    except PermissionError:
        return f"Error: Permission denied reading '{path}'."

    if old_text not in content:
        return f"Error: The specified text was not found in '{path}'. Make sure the text matches exactly, including whitespace and indentation."

    occurrences = content.count(old_text)
    new_content = content.replace(old_text, new_text, 1)

    try:
        with open(target, 'w', encoding='utf-8') as f:
            f.write(new_content)
    except PermissionError:
        audit_log(
            "file_edit", user_id=user_id, workspace=workspace_root,
            path=path, old_len=len(old_text), new_len=len(new_text), result="permission_denied",
        )
        return f"Error: Permission denied writing to '{path}'."

    audit_log(
        "file_edit", user_id=user_id, workspace=workspace_root,
        path=path, old_len=len(old_text), new_len=len(new_text),
        replaced=1, remaining_occurrences=max(0, occurrences - 1), result="ok",
    )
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


# Whether this is Windows, for _as_run: a name of the module's own, so a
# test can say so (os.name itself is read all over the standard library).
_WINDOWS = os.name == "nt"


def _as_run(argv: list[str]) -> list[str]:
    """The argv as it is run.

    On Windows `python3` is, unless Python came from the Microsoft Store
    (which brings `python` as well), the Store's stand-in: an app alias that
    says Python was not found. Models used to Linux reach for it first, and
    gpt-oss once took Python for missing (plan 18, M9's coding bench), so
    there it is run as `python`, where that is allowed.
    """
    if _WINDOWS and argv[0].lower() in ("python3", "python3.exe") and "python" in EXEC_ALLOWED_COMMANDS:
        return ["python", *argv[1:]]
    return argv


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
        The combined stdout and stderr output from the command.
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

    # Clamped at both ends: subprocess.run(timeout=0) raises TimeoutExpired
    # immediately, so an unclamped 0 or negative request could never succeed.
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
    if rejection is not None:
        logger.warning("Rejected command in %s: %s (%s)", workspace, command, rejection)
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="rejected", reason=rejection,
        )
        return rejection

    argv = _as_run(argv)
    logger.info("Executing command in %s: %s", workspace, argv)
    try:
        result = subprocess.run(
            argv,
            shell=False,
            cwd=workspace,
            capture_output=True,
            # Not this PC's code page, text=True's own choice: a byte that has
            # no letter in it (one of a curly quote's, in Windows') ends the
            # thread that reads, and all of the output is lost without a word.
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=_build_exec_env(),
        )

        output_parts = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.append(f"STDERR:\n{result.stderr}")
        output_parts.append(f"Exit code: {result.returncode}")

        output = "\n".join(output_parts)

        # Truncate if too long for the LLM context
        if len(output) > EXEC_OUTPUT_TRUNCATE:
            output = output[:EXEC_OUTPUT_TRUNCATE] + "\n... (output truncated)"

        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, exit_code=result.returncode, result="ok",
        )
        return output

    except FileNotFoundError:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, result="not_found",
        )
        return f"Error: Program '{argv[0]}' not found in PATH."
    except subprocess.TimeoutExpired:
        audit_log(
            "exec", user_id=user_id, workspace=workspace_root,
            argv=argv, timeout=timeout, result="timeout",
        )
        return f"Error: Command timed out after {timeout} seconds."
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
