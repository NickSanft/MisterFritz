"""Google, read-only, for the owner alone (plan 14, PR 15).

workspace-mcp (taylorwilsdon's, MIT; PyPI `workspace-mcp`) is an MCP server
this module starts over stdio (the `mcp` package's client), for each call,
read-only (`--read-only --tools gmail drive calendar`, Google's read-only
scopes and no tool that writes), for one user, in its own folder
(GOOGLE_MCP_CREDENTIALS_DIR: its sign-in tokens, its log, anything it would
save). Its tools are listed once, as the brain starts (start), kept here
wrapped (tools), and mister_fritz._per_user_tools offers them on the owner's
turns alone: the resolved identity is ROOT_USER, so a desk or a web chat
linked to the owner is the owner, and nobody else, from any surface, is
offered one.

What the wrapping does:
- it gives the owner's address (GOOGLE_USER_EMAIL), which workspace-mcp asks
  for on every call, and takes it out of what comes back (in any form that
  reaches their mailbox, written plainly, URL-quoted, quoted-printable, as
  HTML or JSON write it, as a bounce address holds it, or in a run of
  base64, as a Calendar event's link holds it; whatever it runs into), so
  the model is never told it;
- it takes the model's arguments as workspace-mcp would (calendarId as
  calendar_id: _named), refuses one the tool doesn't take, and never passes
  one it isn't shown (the address, the full export's: HIDDEN);
- as a call is made (not when none is), it marks the turn as having read
  the owner's own mail, files or diary (turn_flags.untrusted), after which
  the tools that send anything out of this machine (the web's, a Discord
  reminder, a command) refuse for the rest of the turn, and a failed tool's
  arguments are no longer logged: what an email says can be written to
  steer Fritz, and the first thing it would steer him to do is send what he
  read somewhere. His replies to the owner on Discord (scheduled ones too)
  and Telegram are sent without link previews while Google is on
  (quiet_links), as a preview is the platform fetching a URL he wrote;
- it makes no call on a turn that has read the web (reads_the_web: a page
  can be written to steer him to read the owner's own and repeat it), and
  such a turn books the owner no reminder (agent_tools' schedule_message:
  its turn would run later as them, with Google);
- it makes no call before the owner has signed in (signed_in), and, after
  Google has asked for a sign-in again (_asks_for_sign_in: not a file that
  can't be read), none for SIGN_IN_PAUSE_S or until the tokens change: each
  would have workspace-mcp open a browser on this computer for a sign-in
  that can't finish (its process ends with the call).
  One call at a time, so a model step asking for several starts one;
- it says Google's own errors to the model as a ValueError's (the address
  and any link taken out), and caps what comes back, as scrape_web caps a
  page, with no reading on past it (READ_ON).

Withheld from the model: start_google_auth (signing in is the owner's, at
their keyboard: sign_in, from scripts/setup.py --google), the two tools that save a mail's attachment or a
Drive file to disk, get_gmail_message_content's full export (`full`,
which saves the whole message), which is always off, and a mail's raw
source, refused (body_format "raw", REFUSED; a saved mail read from Drive
with its parts still encoded, _ENCODED_MAIL), which can hold the owner's
address in ways past counting: its text can be read instead.

workspace-mcp is handed only what a process needs to run and its own
settings, never the brain's secrets, and what it writes to stderr goes to
its own log in its folder, never into the brain's. Off (GOOGLE_MCP_ENABLED
false), nothing is started; a server that can't be started is logged, and
Fritz runs without Google.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import logging
import os
import re
import threading
import time
from urllib.parse import unquote

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

import fritz_utils
from observability import METRICS

logger = logging.getLogger(__name__)

# What uvx runs: the version this was built against (its flags and tool
# names were read from it).
PACKAGE = "workspace-mcp==2.8.0"
SERVICES = ("gmail", "drive", "calendar")
WITHHELD = ("start_google_auth", "get_gmail_attachment_content", "get_drive_file_download_url")
EMAIL_ARG = "user_google_email"
# Arguments the model is never shown, nor passed on: the address, the full
# export's, and reading on past an answer's first part (a mail's page_offset,
# a file's offset and full_content): what comes back is cut at
# RESULT_MAX_CHARS, where their read-on offsets never reach it, and a page's
# edge can split the address in two. Nor is anything the model sends that
# isn't shown (a camelCase name workspace-mcp would take for one of these).
READ_ON = ("page_offset", "offset", "full_content")
HIDDEN = (EMAIL_ARG, "full", "expected_sha256", *READ_ON)
# And a tool's own, never shown: a mail's page_size (its page's, with
# page_offset; any other than its default fails without one).
HIDDEN_IN = {"get_gmail_message_content": ("page_size",)}
# The tools whose answer may be a saved mail's raw source (a file).
SAVED_MAIL_TOOLS = ("get_drive_file_content",)
# What a tool is always called with, whatever the model asks.
FORCED = {"get_gmail_message_content": {"full": False}}
# What an argument is refused (no call made), and left out of its choices
# and its description: a mail's raw source (Gmail's body_format "raw"), its
# every header and each part encoded its own way, which can hold the owner's
# address in ways past counting.
REFUSED = {"body_format": ("raw",)}
# Starting the server and listing its tools, and one call (which starts it
# too), at most.
LOAD_TIMEOUT_S = 120.0
CALL_TIMEOUT_S = 90.0
# One answer, as scrape_web's page: past this it would crowd the
# conversation, and Fritz himself, out of the model's context.
RESULT_MAX_CHARS = 8000
# What of an answer the address is looked for in at most (the rest is past
# the cut anyway): a stranger's mail can be a megabyte, and the scrub holds
# the brain's one interpreter while it looks.
SCRUB_MAX_CHARS = 25 * RESULT_MAX_CHARS
# workspace-mcp's stderr, in its folder, and the debug log it keeps there
# itself (the same lines, which it never trims); each begun afresh once past
# this.
SERVER_LOG = "workspace-mcp.log"
SERVER_DEBUG_LOG = "mcp_server_debug.log"
SERVER_LOG_MAX_BYTES = 1_000_000
# workspace-mcp's sign-in callback (sign_in): never its default 8000, which
# is the brain's metrics. Google lets a Desktop app client answer to any
# port on localhost.
SIGN_IN_PORT = 8765
# How long a sign-in waits for the owner to finish it in the browser, and
# how often it looks.
SIGN_IN_WAIT_S = 300.0
SIGN_IN_POLL_S = 1.0
# After Google asks for a sign-in again, how long no call is made unless the
# owner signs in (a passing failure to refresh the tokens says the same).
SIGN_IN_PAUSE_S = 1800.0
# What workspace-mcp says when a sign-in is wanted, its own words: no tokens
# it can use (it has begun a sign-in), Google refusing to refresh them, or a
# refresh that failed otherwise.
SIGN_IN_WANTED = ("ACTION REQUIRED: Google", "Token Expired/Revoked", "Authentication error occurred for")
# All the server is given of the brain's environment: what a process needs
# to run on Windows or elsewhere.
PASSED_ENV = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME",
              "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "LANG", "LC_ALL")

NOT_SIGNED_IN = ("Google isn't signed in for the owner's address (GOOGLE_USER_EMAIL) yet: the owner "
                 "signs in on the brain's computer first (python scripts/setup.py --google). Nothing was read.")
SIGN_IN_AGAIN = ("Google wants the owner to sign in again, on the brain's computer. Nothing was read, "
                 "and nothing more will be asked of Google for half an hour, or until then.")
NOT_RAW = ("A mail's raw source isn't read: it can hold the owner's address in ways past counting. Nothing "
           "was read. Its text (body_format text, with its headers' summary) can be.")
NO_READING_ON = (f"Only the first {RESULT_MAX_CHARS:,} characters of a mail or a file are read: there's no "
                 "reading on past them. Nothing was read.")
NO_SUCH_ARGUMENT = "{tool} takes no {unknown}: what it takes is {offered}. Nothing was read."
# Where workspace-mcp splits a camelCase name to make it snake_case.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# What a Google tool says on a turn that has read the web (read_the_web):
# a page can be written to steer him to read the owner's own and repeat it.
NOT_AFTER_THE_WEB = ("Not in the same turn as reading the web: what a page says could be steering me to read "
                     "your mail, files or diary and repeat them. Nothing was read. Ask me again in a message of "
                     "its own.")
# And what a reminder says: its turn runs later as the owner, with Google.
NO_REMINDER_AFTER_THE_WEB = ("Not in the same turn as reading the web: a reminder runs later as you, with your "
                             "mail, files and diary, and what a page says could be steering it. Ask me again in "
                             "a message of its own.")
NOT_A_SAVED_MAIL = ("That is a mail's raw source, saved as a file, its parts still encoded: it isn't read, as it "
                    "can hold the owner's address in ways past counting. Open the mail in Gmail instead.")
# What a tool that would send something out of this machine says, on a turn
# that has read the owner's own mail, files or diary (read_this_turn).
NOT_AFTER_READING = ("Not in the same turn as reading your mail, files or diary: what they say could be "
                     "steering me to send it elsewhere. Ask me again in a message of its own.")

# Progress notices, in Fritz's voice (mister_fritz.TOOL_NOTICES's), by the
# service a tool's name is of.
NOTICES = (
    ("gmail", "📬 Looking through your post."),
    ("drive", "🗂️ Going through your papers."),
    ("calendar", "📅 Consulting your diary."),
    ("event", "📅 Consulting your diary."),
    ("freebusy", "📅 Consulting your diary."),
)

_TOOLS: dict[str, tuple[BaseTool, str]] = {}
_LOCK = threading.Lock()
_LOOP: asyncio.AbstractEventLoop | None = None
_STARTED = False
# When Google last asked for a sign-in, and the tokens' modification time
# then: no call is made for SIGN_IN_PAUSE_S, or until they change.
_SIGN_IN_WANTED: tuple[float, float | None] | None = None
# One call at a time.
_CALLING = threading.Lock()
# A turn's two flags (untrusted, read_the_web), looked at and set together.
_FLAGS_LOCK = threading.Lock()


def credentials_dir() -> str:
    """workspace-mcp's folder, absolute (%VAR%, $VAR and ~ expanded), so it
    and the brain mean the same."""
    return os.path.abspath(os.path.expanduser(os.path.expandvars(fritz_utils.GOOGLE_MCP_CREDENTIALS_DIR)))


def server_command(signing_in: bool = False) -> tuple[str, list[str]]:
    """The program that runs workspace-mcp (%VAR%, $VAR and ~ expanded, as
    .env.example writes a venv's), and its arguments; signing in (sign_in),
    with start_google_auth not withheld."""
    program = os.path.expanduser(os.path.expandvars(fritz_utils.GOOGLE_MCP_COMMAND))
    withheld = [t for t in WITHHELD if not (signing_in and t == "start_google_auth")]
    args = ["--single-user", "--transport", "stdio", "--read-only", "--tools", *SERVICES,
            "--disabled-tools", *withheld]
    # Its name, by either separator (a Windows path read on any system).
    if os.path.splitext(re.split(r"[\\/]", program)[-1])[0].lower() == "uvx":
        args = [PACKAGE, *args]
    return program, args


def server_env() -> dict[str, str]:
    """The server's whole environment: PASSED_ENV's names from the brain's,
    and its own settings."""
    env = {name: os.environ[name] for name in PASSED_ENV if os.environ.get(name)}
    where = credentials_dir()
    env["WORKSPACE_MCP_CREDENTIALS_DIR"] = where
    env["WORKSPACE_MCP_LOG_DIR"] = where
    # Anything it would save (an export, an attachment) stays in its folder.
    env["WORKSPACE_ATTACHMENT_DIR"] = os.path.join(where, "attachments")
    # Its sign-in's callback, never on its default 8000, the brain's metrics.
    env["WORKSPACE_MCP_PORT"] = str(SIGN_IN_PORT)
    env["MCP_SINGLE_USER_MODE"] = "1"
    for name, value in (("GOOGLE_OAUTH_CLIENT_ID", fritz_utils.GOOGLE_OAUTH_CLIENT_ID),
                        ("GOOGLE_OAUTH_CLIENT_SECRET", fritz_utils.GOOGLE_OAUTH_CLIENT_SECRET),
                        ("USER_GOOGLE_EMAIL", fritz_utils.GOOGLE_USER_EMAIL)):
        if value:
            env[name] = value
    return env


def credentials_file() -> str | None:
    """The owner's tokens once signed in: workspace-mcp names them for the
    address, URL-quoted, and finds them whatever its case. None with no
    address, or none there."""
    address = fritz_utils.GOOGLE_USER_EMAIL
    if not address:
        return None
    where = credentials_dir()
    try:
        names = os.listdir(where)
    except OSError:
        return None
    for name in names:
        if name.lower().endswith(".json") and unquote(name[:-5]).lower() == address.lower():
            return os.path.join(where, name)
    return None


def _tokens_changed_at() -> float | None:
    path = credentials_file()
    try:
        return os.path.getmtime(path) if path else None
    except OSError:
        return None


def signed_in() -> bool:
    """Whether there are tokens to call Google with, and Google hasn't asked
    for a sign-in since they were written (in the last SIGN_IN_PAUSE_S)."""
    at = _tokens_changed_at()
    if at is None:
        return False
    if _SIGN_IN_WANTED is None:
        return True
    asked, tokens_then = _SIGN_IN_WANTED
    return at != tokens_then or time.monotonic() - asked >= SIGN_IN_PAUSE_S


def _loop() -> asyncio.AbstractEventLoop:
    global _LOOP
    with _LOCK:
        if _LOOP is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="google-mcp", daemon=True).start()
            _LOOP = loop
        return _LOOP


def _on_the_loop(coro, timeout: float):
    future = asyncio.run_coroutine_threadsafe(coro, _loop())
    try:
        return future.result(timeout)
    except concurrent.futures.TimeoutError:
        # Cancelling the call ends its session, which ends the server.
        future.cancel()
        raise TimeoutError(f"Google didn't answer within {timeout:.0f} s") from None


def _too_long(path: str) -> bool:
    try:
        return os.path.getsize(path) > SERVER_LOG_MAX_BYTES
    except OSError:
        return False


def _server_log():
    """The server's log, in its folder, opened for its stderr: its owner's
    alone, as workspace-mcp makes its folder (on POSIX; Windows keeps a
    user's folder theirs already), added to, and begun afresh once past
    SERVER_LOG_MAX_BYTES; its own debug log so too, before it starts."""
    where = credentials_dir()
    os.makedirs(where, mode=0o700, exist_ok=True)
    debug_log = os.path.join(where, SERVER_DEBUG_LOG)
    if _too_long(debug_log):
        os.close(os.open(debug_log, os.O_WRONLY | os.O_TRUNC))
    log = os.path.join(where, SERVER_LOG)
    fresh = _too_long(log)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if fresh else os.O_APPEND), 0o600)
    # At its end for the server too: on Windows O_APPEND is the C runtime's
    # alone, and the handle the server is given would write from its start.
    os.lseek(fd, 0, os.SEEK_END)
    return open(fd, "w", encoding="utf-8", errors="replace")


@contextlib.asynccontextmanager
async def _session(signing_in: bool = False):
    """A session with a workspace-mcp of its own, ended (and the server with
    it) as the block is left; the server's stderr to its own log."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    program, args = server_command(signing_in)
    where = credentials_dir()
    with _server_log() as errlog:
        params = StdioServerParameters(command=program, args=args, env=server_env(), cwd=where)
        async with stdio_client(params, errlog=errlog) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def _list_tools() -> list:
    """workspace-mcp's tools as it lists them (each a name, a description
    and an input schema)."""
    async with _session() as session:
        listed, cursor = [], None
        while True:
            page = await session.list_tools(cursor)
            listed.extend(page.tools)
            cursor = page.nextCursor
            if not cursor:
                return listed


async def _call(name: str, args: dict):
    async with _session() as session:
        return await session.call_tool(name, args)


def sign_in(say=print, wait_s: float = SIGN_IN_WAIT_S) -> bool:
    """The owner's first sign-in (scripts/setup.py --google, at the owner's
    keyboard): a workspace-mcp of its own, with start_google_auth, which
    opens Google's consent page in a browser (`say` is given its words and
    the link, for one it couldn't open) and waits on SIGN_IN_PORT for
    Google's answer; kept running until the owner's tokens are written, or
    `wait_s`. Whether they were."""
    if not (fritz_utils.GOOGLE_USER_EMAIL and fritz_utils.GOOGLE_OAUTH_CLIENT_ID
            and fritz_utils.GOOGLE_OAUTH_CLIENT_SECRET):
        say("Google's sign-in needs GOOGLE_USER_EMAIL, GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET.")
        return False
    try:
        return _on_the_loop(_sign_in(say, _tokens_changed_at(), wait_s), wait_s + LOAD_TIMEOUT_S)
    except Exception as e:
        # The owner's own console: what went wrong, said whole (workspace-mcp
        # not found, never answering).
        say(f"workspace-mcp couldn't be run for the sign-in: {type(e).__name__}: {e}")
        return False


async def _sign_in(say, before: float | None, wait_s: float) -> bool:
    async with _session(signing_in=True) as session:
        started = await session.call_tool("start_google_auth", {"service_name": "Google",
                                                                EMAIL_ARG: fritz_utils.GOOGLE_USER_EMAIL})
        said = _text(started.content)
        say(said)
        # Its sign-in begun is its "ACTION REQUIRED" (an error it gives as
        # words: "**Error:** ...", a port already taken among them).
        if started.isError or SIGN_IN_WANTED[0] not in said:
            return False
        waited = 0.0
        while waited < wait_s:
            written = _tokens_changed_at()
            if written is not None and written != before:
                return True
            await asyncio.sleep(SIGN_IN_POLL_S)
            waited += SIGN_IN_POLL_S
    return False


def _text(content) -> str:
    """An answer's content as text: its text blocks joined, anything else
    named."""
    parts = []
    for block in content or ():
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text")
        parts.append(text if isinstance(text, str) else f"[{getattr(block, 'type', 'content')}]")
    return "\n".join(part for part in parts if part)


# A character of the owner's address as an answer may write it, besides
# itself in either case: by name in HTML, or as a look-alike.
_NAMED = {"@": ("&commat;", "\N{FULLWIDTH COMMERCIAL AT}"),
          "'": ("&apos;", "&rsquo;", "\N{RIGHT SINGLE QUOTATION MARK}"),
          "+": ("&plus;",), ".": ("&period;",)}
# What can sit unseen between two of its characters: a line break (a
# quoted-printable one, an iCalendar fold, a PDF's wrapped line), an
# invisible character (a soft hyphen, a zero-width space or joiner: what a
# mail's template puts in to keep an address from becoming a link), as
# itself or as HTML writes it, or an HTML tag.
_UNSEEN = (r"(?:=\r?\n|\r?\n[ \t]{0,16}"
           r"|[\N{SOFT HYPHEN}\N{ZERO WIDTH SPACE}-\N{ZERO WIDTH JOINER}\N{WORD JOINER}"
           r"\N{ZERO WIDTH NO-BREAK SPACE}]"
           r"|&(?:shy|zwnj|zwj|ZeroWidthSpace|NoBreak);|&#0*(?:173|8203|8204|8205|8288|65279);"
           r"|&#x0*(?:ad|200b|200c|200d|2060|feff);|<[^<>]{0,64}>"
           # And as JSON writes them (an answer that is a dict, as
           # get_gmail_thread_content's with include_analysis, comes as JSON).
           r"|=?(?:\\r)?\\n(?:[ \t]|\\t){0,16}|\\u(?:00ad|200[b-d]|2060|feff))")
# A few at most (as an indent's spaces are few): with
# no bound, a stranger's mail of nothing but these, read for an owner whose
# address begins with a letter one ends in (\n's n), took minutes to look
# through.
_BREAK = _UNSEEN + "{0,4}"
# A run that may be base64 (either alphabet), long enough to hold one.
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{8,}={0,2}")
# A mail's raw source with its parts still encoded (a saved mail read from
# Drive): REFUSED's reason holds for it too.
_ENCODED_MAIL = re.compile(r"^content-transfer-encoding:[ \t]*(?:quoted-printable|base64)[ \t]*\r?$",
                           re.IGNORECASE | re.MULTILINE)


def _char(c: str) -> str:
    """One character of the owner's address, as a pattern: itself, URL-quoted
    once or more, quoted-printable, as HTML, JSON or Python escape it, or by
    its _NAMED forms."""
    data = c.encode("utf-8")
    forms = [re.escape(c), *(re.escape(form) for form in _NAMED.get(c, ())),
             "".join(f"%(?:25)*{byte:02x}" for byte in data), "".join(f"={byte:02x}" for byte in data)]
    if len(data) == 1:
        forms += [f"&#0*{ord(c)};", f"&#x0*{ord(c):x};", f"\\\\u00{ord(c):02x}", f"\\\\x{ord(c):02x}"]
    return "(?:" + "|".join(forms) + ")"


@functools.lru_cache(maxsize=8)
def _address_forms(address: str) -> tuple[re.Pattern, re.Pattern]:
    """The owner's address in an answer, in any form that reaches their
    mailbox (any case, a +tag, a Gmail address's dots or googlemail.com),
    written as _char writes each character, with what can sit unseen
    between them (_UNSEEN), or as a bounce address holds it ("=" for "@":
    owner=example.com@bounces.example), wherever it is, whatever it runs
    into (workspace-mcp's text of an HTML mail runs a table's cells
    together: "Emailowner@example.comPhone"); and, for what a run of base64
    holds, its mailbox before any domain (a Calendar link's eid is its event
    and its calendar, the primary's being the address, Gmail's domain cut to
    "m")."""
    local, at, domain = address.strip().lower().rpartition("@")
    if not at:
        itself = re.compile(re.escape(address.strip()), re.IGNORECASE)
        return itself, itself
    local = local.split("+", 1)[0]
    if domain in ("gmail.com", "googlemail.com"):
        # Its dots, each with as much unseen on either side as any other
        # character has.
        between = _BREAK + "(?:" + _char(".") + _BREAK + "){0,4}"
        mailbox = between.join(_char(c) for c in local.replace(".", ""))
        domains = ("gmail.com", "googlemail.com")
    else:
        mailbox = _BREAK.join(_char(c) for c in local)
        domains = (domain,)
    tag = "(?:" + _char("+") + r"[^\s@<>\"'(),;:\[\]\\]{0,64}?)?"
    at_sign = _BREAK + _char("@") + _BREAK
    domain_forms = "(?:" + "|".join(_BREAK.join(_char(c) for c in d) for d in domains) + ")"
    whole = mailbox + tag + "(?:" + at_sign + "|=)" + domain_forms
    return re.compile(whole, re.IGNORECASE), re.compile(mailbox + tag + at_sign, re.IGNORECASE)


def _decoded(run: str) -> list[str]:
    """What a run of base64 may say, read from each of its first four
    characters (it may begin with something else's), and its last
    characters read too (padded, as they may not be)."""
    bare = run.rstrip("=").replace("+", "-").replace("/", "_")
    said = []
    for skip in range(4):
        part = bare[skip:]
        # A last character alone says nothing.
        part = part[:-1] if len(part) % 4 == 1 else part
        if len(part) < 4:
            break
        try:
            said.append(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)).decode("utf-8", "ignore"))
        except ValueError:
            continue
    return said


def _holds(text: str, mailbox: re.Pattern, depth: int = 1) -> bool:
    """Whether decoded `text` holds the owner's mailbox, itself or in a run
    of base64 again."""
    return bool(mailbox.search(text)) or (depth > 0 and any(
        _holds(said, mailbox, depth - 1) for run in _BASE64.findall(text) for said in _decoded(run)))


def _without_the_address(text: str) -> str:
    """`text` with the owner's address taken out in every form
    _address_forms knows, and any run of base64 that holds it. A stranger's
    address that holds theirs whole (deanna.lee@… for anna.lee@…, or theirs
    run on: …@example.community) is marked as theirs too, the part that is
    theirs: better that than theirs missed."""
    address = fritz_utils.GOOGLE_USER_EMAIL
    if not address:
        return text
    whole, mailbox = _address_forms(address)
    text = whole.sub("[your address]", text)
    return _BASE64.sub(lambda m: "[your address]" if any(
        _holds(said, mailbox) for said in _decoded(m.group(0))) else m.group(0), text)


def _without_links(text: str) -> str:
    """`text` with its links named, not given: Google's errors quote the
    request's URL, which mister_fritz would read as a path and say nothing."""
    return re.sub(r"https?://\S+", "[a link]", text)


def _capped(text: str) -> str:
    if len(text) <= RESULT_MAX_CHARS:
        return text
    return text[:RESULT_MAX_CHARS] + "\n[… cut short]"


# Google's own HTTP errors, as workspace-mcp quotes them (its status, and the
# reason Google returned).
_HTTP_ERROR = re.compile(r"\b(?:HttpError|HTTP) (\d{3})\b")
_SCOPES_WANTED = re.compile(r"returned \"Request had insufficient authentication scopes", re.IGNORECASE)
# What workspace-mcp adds to every 401 and 403 that isn't a quota's: no sign
# that a sign-in is wanted, and a tool (start_google_auth) the model hasn't.
_SIGN_IN_HINT = re.compile(r"\s*You might need to re-authenticate for user .*")


def _asks_for_sign_in(text: str) -> bool:
    """Whether Google wants the owner to sign in again. One of Google's HTTP
    errors by its status alone: a 401, or a 403 for the tokens' scopes (most
    403s are a file that can't be read: a folder, a Form, one whose owner
    turned downloads off), never by its words, which quote the request. Else
    by SIGN_IN_WANTED."""
    status = _HTTP_ERROR.search(text)
    if status:
        return status.group(1) == "401" or (status.group(1) == "403" and bool(_SCOPES_WANTED.search(text)))
    return any(words in text for words in SIGN_IN_WANTED)


class _GoogleTool(BaseTool):
    """One of workspace-mcp's tools as Fritz is offered it (the module
    docstring says what the wrapping does)."""

    # Every argument workspace-mcp's tool takes, shown or not.
    declared: tuple[str, ...] = ()

    def _run(self, config: RunnableConfig, run_manager=None, **kwargs) -> str:
        global _SIGN_IN_WANTED
        flags = ((config or {}).get("metadata") or {}).get("turn_flags")
        offered = (self.args_schema or {}).get("properties") or {}
        named = _named(kwargs, self.declared)
        # Asked for anyway (the model may know them), refused as such, not
        # dropped: it is told there's no reading on.
        if any(named.get(arg) for arg in READ_ON):
            raise ValueError(NO_READING_ON)
        # Nor is an argument it doesn't take dropped: the call would run
        # without it and answer something else (workspace-mcp refuses one).
        unknown = [k for k in named if k not in self.declared]
        if unknown:
            raise ValueError(NO_SUCH_ARGUMENT.format(tool=self.name, unknown=", ".join(unknown),
                                                     offered=", ".join(offered) or "nothing"))
        # A declared one it isn't shown (the address, the full export's) is.
        args = {k: v for k, v in named.items() if k in offered}
        for arg, refused in REFUSED.items():
            if args.get(arg) in refused:
                raise ValueError(NOT_RAW)
        args.update(FORCED.get(self.name, {}))
        args[EMAIL_ARG] = fritz_utils.GOOGLE_USER_EMAIL
        with _CALLING:
            # Checked as the call's turn comes: one before it may have found
            # that Google wants a sign-in. Nothing is read without a call.
            if _tokens_changed_at() is None:
                raise ValueError(NOT_SIGNED_IN)
            if not signed_in():
                raise ValueError(SIGN_IN_AGAIN)
            # Before the call (one that fails may have read something too),
            # and with the web's flag looked at under the same lock: one
            # model step can call this and scrape_web at once.
            if not _reads_the_owners(flags):
                raise ValueError(NOT_AFTER_THE_WEB)
            started = time.monotonic()
            try:
                result = _on_the_loop(_call(self.name, args), CALL_TIMEOUT_S)
            finally:
                # To the brain's log, not its metrics: /health shows those
                # to anyone on Discord.
                logger.info("google_mcp: %s ran in %.1f s", self.name, time.monotonic() - started)
            text = _without_the_address(_text(result.content)[:SCRUB_MAX_CHARS])
            if result.isError and _asks_for_sign_in(text):
                _SIGN_IN_WANTED = (time.monotonic(), _tokens_changed_at())
                logger.warning("google_mcp: Google asked for a sign-in again; no call is made for %.0f "
                               "minutes, or until the owner signs in", SIGN_IN_PAUSE_S / 60)
                raise ValueError(SIGN_IN_AGAIN)
        if result.isError:
            # Logged by its name alone (mister_fritz._words_tool), and counted
            # as Google's, by no name of its own.
            raise ValueError(_capped(_without_links(_SIGN_IN_HINT.sub("", text)))
                             or "Google said no, and didn't say why.")
        if self.name in SAVED_MAIL_TOOLS and _ENCODED_MAIL.search(text):
            raise ValueError(NOT_A_SAVED_MAIL)
        return _capped(text)


def _named(given: dict, declared: tuple[str, ...]) -> dict:
    """The arguments the model gave, named as workspace-mcp would take them
    (core/camel_case_middleware.py): one it doesn't declare, camelCase or
    SHOUTED (calendarId, timeMin, BODY_FORMAT), renamed to the declared one
    it stands for, unless that is given too, or another stands for it too."""
    renames = {}
    for key in given:
        if key in declared:
            continue
        snake = _CAMEL_BOUNDARY.sub("_", key).lower()
        if snake != key and snake in declared and snake not in given:
            renames[key] = snake
    targets = list(renames.values())
    renames = {key: snake for key, snake in renames.items() if targets.count(snake) == 1}
    return {renames.get(key, key): value for key, value in given.items()}


def _offered(name: str, spec, told: re.Pattern):
    """An argument's schema as the model is shown it: REFUSED's values left
    out of its choices (in an enum, or one of its anyOf's), and each sentence
    of its description that tells of what the tool is never given (told,
    _told_of: include_headers' tells of full=True and body_format='raw')."""
    if not isinstance(spec, dict):
        return spec
    spec = dict(spec)
    left_out = REFUSED.get(name, ())
    if left_out and isinstance(spec.get("enum"), list):
        spec["enum"] = [v for v in spec["enum"] if v not in left_out]
    if isinstance(spec.get("anyOf"), list):
        spec["anyOf"] = [_offered(name, option, told) for option in spec["anyOf"]]
    if isinstance(spec.get("description"), str):
        sentences = re.split(r"(?<=\.)\s+", spec["description"])
        spec["description"] = " ".join(s for s in sentences if not told.search(s))
    return spec


def _told_of(hidden: tuple[str, ...]) -> re.Pattern:
    """What in a tool's description tells of something it is never given: a
    hidden argument by name (a common word, full or offset, only as full=
    or full (…): "full" quoted is format's value), a REFUSED value quoted,
    or the reading on they serve."""
    names = [rf"\b{re.escape(n)}\b" if "_" in n else rf"\b{re.escape(n)}(?:=|\s*\()" for n in hidden]
    values = [rf"[`'\"]{re.escape(v)}[`'\"]" for refused in REFUSED.values() for v in refused]
    return re.compile("|".join([*names, *values, r"\bnext_offset\b", r"\bbody_sha256\b"]))


def _described(text: str, hidden: tuple[str, ...]) -> str:
    """A tool's description as the model is shown it: without the
    paragraphs, nor the Args entries and their lines, that tell of what it
    is never given (_told_of), so it isn't told how to ask for them."""
    told = _told_of(hidden)
    # A REFUSED value in a list of choices (Literal["text", "html", "raw"]).
    choices = [re.escape(v) for refused in REFUSED.values() for v in refused]
    in_choices = re.compile(rf",\s*[`'\"](?:{'|'.join(choices)})[`'\"]|[`'\"](?:{'|'.join(choices)})[`'\"],\s*")
    kept = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        lines = paragraph.split("\n")
        if lines[0].strip().lower() not in ("args:", "arguments:", "parameters:"):
            if not told.search(paragraph):
                kept.append(paragraph)
            continue
        entries, entry_indent, dropped = [lines[0]], None, False
        for line in lines[1:]:
            indent = len(line) - len(line.lstrip())
            if entry_indent is None or indent <= entry_indent:
                entry_indent = indent
                name = re.match(r"\s*(\w+)", line)
                dropped = bool(name) and name.group(1) in hidden
            if not dropped and not (indent > entry_indent and told.search(line)):
                entries.append(in_choices.sub("", line))
        kept.append("\n".join(entries))
    return "\n\n".join(kept)


def _wrap(listed) -> BaseTool:
    schema = dict(listed.inputSchema or {"type": "object", "properties": {}})
    hidden = (*HIDDEN, *HIDDEN_IN.get(listed.name, ()))
    told = _told_of(hidden)
    shown = {**schema,
             "properties": {k: _offered(k, v, told) for k, v in (schema.get("properties") or {}).items()
                            if k not in hidden},
             "required": [k for k in (schema.get("required") or []) if k not in hidden]}
    return _GoogleTool(name=listed.name, description=_described(listed.description or listed.name, hidden),
                       args_schema=shown, declared=tuple(schema.get("properties") or {}))


def _line(listed) -> str:
    """Its line in the system prompt: its description's first."""
    first = (listed.description or listed.name).strip().splitlines()[0].strip()
    return f"{first} (the owner's Google, read-only)"


def load() -> int:
    """Start workspace-mcp, keep its tools for the owner's turns, and say how
    many. Off, nothing is started; a failure is logged and leaves none."""
    if not fritz_utils.GOOGLE_MCP_ENABLED:
        return 0
    try:
        listed = _on_the_loop(_list_tools(), LOAD_TIMEOUT_S)
    except Exception as e:
        METRICS.increment("google_mcp.load_failed")
        logger.warning("google_mcp: Google's tools could not be loaded (%s); Fritz runs without them",
                       type(e).__name__)
        return 0
    wrapped = {t.name: (_wrap(t), _line(t)) for t in listed if t.name not in WITHHELD}
    with _LOCK:
        _TOOLS.clear()
        _TOOLS.update(wrapped)
    logger.info("google_mcp: %d read-only Google tools, for ROOT_USER alone%s", len(wrapped),
                "" if signed_in() else " (not signed in yet)")
    return len(wrapped)


def start() -> None:
    """Load Google's tools on a thread of their own, once, so the brain
    starts without waiting for them; nothing when GOOGLE_MCP_ENABLED is off."""
    global _STARTED
    if not fritz_utils.GOOGLE_MCP_ENABLED:
        return
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    threading.Thread(target=load, name="google-mcp-load", daemon=True).start()


def tools() -> dict[str, tuple[BaseTool, str]]:
    """The owner's Google tools, as (tool, its prompt line) by name: none
    until they are loaded."""
    with _LOCK:
        return dict(_TOOLS)


def is_tool(name: str) -> bool:
    """Whether `name` is one of the loaded Google tools."""
    with _LOCK:
        return name in _TOOLS


def read_this_turn(config) -> bool:
    """Whether the turn `config` is of has read the owner's Google (a Google
    tool marked its turn_flags): the web's tools, a Discord reminder and a
    command then refuse, with NOT_AFTER_READING."""
    flags = ((config or {}).get("metadata") or {}).get("turn_flags")
    return getattr(flags, "untrusted", False) is True


def reads_the_web(config) -> bool:
    """Mark the turn of `config` as having read the web (scrape_web and
    search_web, as they start): its Google tools then refuse for the rest
    of it, with NOT_AFTER_THE_WEB, as a page can be written to steer him to
    read the owner's own and repeat it where others read. False, and
    nothing marked, on a turn that has read the owner's own (the caller
    refuses, with NOT_AFTER_READING): looked at and marked under one lock,
    so of a Google call and a fetch in one model step, one keeps the other
    out."""
    flags = ((config or {}).get("metadata") or {}).get("turn_flags")
    if flags is None:
        return True
    with _FLAGS_LOCK:
        if getattr(flags, "untrusted", False) is True:
            return False
        flags.read_the_web = True
        return True


def _reads_the_owners(flags) -> bool:
    """reads_the_web's other half: mark the turn as having read the owner's
    own (untrusted), unless it has read the web (False, nothing marked)."""
    if flags is None:
        return True
    with _FLAGS_LOCK:
        if getattr(flags, "read_the_web", False) is True:
            return False
        flags.untrusted = True
        return True


def on_for(user_id: str) -> bool:
    """Whether Google is on and `user_id` is the owner (whether or not its
    tools have loaded yet: a turn begun before they did may still be given
    them)."""
    return (fritz_utils.GOOGLE_MCP_ENABLED and bool(user_id)
            and fritz_utils.resolve_identity(user_id) == fritz_utils.ROOT_USER)


def read_the_web_this_turn(config) -> bool:
    """Whether the turn of `config` has read the web (reads_the_web)."""
    flags = ((config or {}).get("metadata") or {}).get("turn_flags")
    return getattr(flags, "read_the_web", False) is True


def quiet_links(user_id: str) -> bool:
    """Whether a reply to `user_id` is sent without link previews: on_for,
    so a URL an email steered him to write is never fetched by the platform
    to show it."""
    return on_for(user_id)


def notice(name: str) -> str | None:
    """The progress notice for Google tool `name`, or None for another."""
    if not is_tool(name):
        return None
    for word, said in NOTICES:
        if word in name:
            return said
    return "📇 Consulting your Google."
