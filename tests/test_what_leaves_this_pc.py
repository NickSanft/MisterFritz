"""*What leaves this PC* (the desktop app's About, and its first run's last
page) is all of it, or it is worth nothing.

The list is `desktop/src/control/leaves.json`. Nobody remembers to look at it
while adding a tool, so this does: every tool the brain has is in it once,
under what it sends or as one that sends nothing (`stays`); every outside
address in the brain, the shell and its pages is under something; and every
library the brain uses is either there or known here as one that asks nobody.
A failure here is a question: what of the owner's does the new thing send, and
to whom? Say it in the list, in words they would understand.

It reads the source as text, so it needs none of the packages.
"""
import ast
import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIST = json.loads((REPO / "desktop/src/control/leaves.json").read_text(encoding="utf-8"))
LEAVES = {one["id"]: one for one in LIST["leaves"]}

# Libraries of the brain's that reach nothing outside by themselves.
ASK_NOBODY = {
    "PIL": "pictures, on this PC",
    "apscheduler": "a clock",
    "av": "sound files",
    "chromadb": "his memories' store, on disk; its telemetry is a no-op in the version pinned",
    "cryptography": "sealing a key",
    "docx": "a Word file, made by preflight to try",
    "dotenv": "the .env file",
    "fitz": "PDF files",
    "langchain": "the agent, whose tools are counted here one by one",
    "langchain_chroma": "chromadb's",
    "langchain_community": "document loaders, given files on this PC",
    "langchain_core": "the tools' own shapes",
    "langchain_text_splitters": "cutting a text",
    "langgraph": "the agent's state, in his database",
    "markdown": "the web chat's text",
    "msoffcrypto": "a locked Office file",
    "nh3": "cleaning HTML",
    "numpy": "sums",
    "onnxruntime": "runs his voice from files on this PC",
    "openpyxl": "Excel files",
    "prometheus_client": "counts he shows when asked; he sends them nowhere",
    "pydantic": "checking shapes",
    "pydub": "sound",
    "pypdf": "PDF files",
    "starlette": "his own pages, served and not fetched",
    "torch": "sums; what it paints with is fetched by diffusers",
    "typing_extensions": "types",
    "tzlocal": "this PC's time zone",
    "uvicorn": "serves his own pages",
    "watchdog": "watches his documents' folder",
    "xformers": "sums",
}

# What of Python's own can ask somebody outside, and the files that do.
STDLIB = {"urllib.request", "http.client", "socket", "ssl", "smtplib", "ftplib", "imaplib", "poplib", "telnetlib", "xmlrpc.client",
          "webbrowser"}


def _brain():
    return [*sorted(REPO.glob("*.py")), *sorted((REPO / "skills").glob("*.py"))]


def _docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                yield id(first.value)


HOST = re.compile(r"(?:https?|wss?)://((?:[a-z0-9-]+\\?\.)+[a-z]{2,})(?![\w.-]*@)", re.I)
# Names nobody has: examples, and this PC's own.
NOBODYS = re.compile(r"(^|\.)(test|invalid|localhost|example|example\.(com|org|net))$")


def _hosts_in(text):
    return {h.replace("\\", "").lower() for h in HOST.findall(text) if not NOBODYS.search(h.replace("\\", "").lower())}


def _python_hosts():
    found = {}
    for path in _brain():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        told = set(_docstrings(tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in told:
                for host in _hosts_in(node.value):
                    found.setdefault(host, set()).add(f"{path.name}:{node.lineno}")
    return found


def _code_of(path):
    """A Rust or TypeScript file without its comments, and a Rust one without
    its tests, which end it."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        text = re.split(r"(?m)^#\[cfg\(test\)\]\r?\n(?:#\[[^\n]*\r?\n)*(?:pub(?:\(crate\))? )?mod \w+ \{", text, maxsplit=1)[0]
    text = re.sub(r"(?s)/\*.*?\*/", "", text)
    return re.sub(r"(?m)(^|\s)//.*$", "", text)


def _desktop_hosts():
    desktop = REPO / "desktop"
    files = [
        *(desktop / "src-tauri/src").rglob("*.rs"),
        *(p for kind in ("*.ts", "*.tsx") for p in (desktop / "src").rglob(kind) if ".test." not in p.name),
        *(desktop / "src").rglob("*.css"), *desktop.glob("*.html"), *desktop.glob("*-assets.json"),
    ]
    found = {}
    for path in files:
        for host in _hosts_in(path.read_text(encoding="utf-8") if path.suffix in {".json", ".html"} else _code_of(path)):
            found.setdefault(host, set()).add(path.name)
    return found


def _tools():
    """Each tool the brain's code makes, by the name the model knows it by."""
    names = {}
    for path in _brain():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        given = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                 for t in n.targets if isinstance(t, ast.Name)}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for mark in node.decorator_list:
                call = mark if isinstance(mark, ast.Call) else None
                if getattr(call.func if call else mark, "id", None) != "tool":
                    continue
                name = node.name
                if call and call.args:
                    first = call.args[0]
                    name = first.value if isinstance(first, ast.Constant) else given[first.id]
                names[name] = path.name
    return names


def _imports():
    """What the brain's files import: a package by its name, Python's own by
    its whole one."""
    own = {p.stem for p in REPO.glob("*.py")} | {"skills"}
    found = {}
    for path in _brain():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top not in own:
                    found.setdefault(name if top in sys.stdlib_module_names else top, set()).add(path.name)
    return found


class TestWhatLeavesThisPc(unittest.TestCase):
    maxDiff = None

    def test_every_tool_he_has_is_in_it_once(self):
        listed = [name for one in LIST["leaves"] for name in one["tools"]] + LIST["stays"]
        self.assertEqual(sorted(listed), sorted(set(listed)), "in it twice")
        tools = _tools()
        self.assertGreater(len(tools), 30, "the tools weren't found")
        self.assertEqual(sorted(set(tools) - set(listed)), [], "new tools: say in leaves.json what each sends, or that it stays")
        self.assertEqual(sorted(set(listed) - set(tools)), [], "tools he hasn't any more")

    def test_every_address_in_his_code_is_in_it(self):
        listed = {host for one in LIST["leaves"] for host in one["hosts"]}
        found = _python_hosts()
        for host, where in _desktop_hosts().items():
            found.setdefault(host, set()).update(where)
        # Names in his files that are no address he asks: findahelpline.com he
        # only names, to somebody who may need it (oracle.INSTEAD), and
        # YouTube's is in a link he puts up on Discord (discord_plex).
        for name in ("www.w3.org", "findahelpline.com", "www.youtube.com"):
            found.pop(name, None)
        self.assertIn("api.guildwars2.com", found)
        self.assertIn("huggingface.co", found)
        self.assertEqual({h: sorted(w) for h, w in found.items() if h not in listed}, {}, "new addresses: say in leaves.json who is asked")
        self.assertEqual(sorted(listed - set(found)), [], "addresses that are nowhere any more")

    def test_every_library_that_can_ask_somebody_is_in_it(self):
        listed = {name for one in LIST["leaves"] for name in one["libraries"]}
        self.assertEqual(sorted(listed & set(ASK_NOBODY)), [])
        used = {name for name in _imports() if name.split(".")[0] not in sys.stdlib_module_names}
        self.assertIn("ddgs", used)
        self.assertEqual(sorted(used - listed - set(ASK_NOBODY)), [],
                         "new libraries: does it ask anybody outside? Say so in leaves.json, or why not in ASK_NOBODY")
        self.assertEqual(sorted(set(ASK_NOBODY) - used), [], "libraries he doesn't use any more")
        self.assertEqual(sorted(listed - used), [], "libraries he doesn't use any more")

    def test_nothing_new_asks_with_pythons_own_means(self):
        # Each looked at: what it asks is in the list under this.
        known = {
            "cinema_line.py": None,         # the cinema beside him, at this PC's own address alone
            "companion_bind.py": None,      # which of this PC's addresses to answer at
            "fritz_utils.py": None,         # this PC's proxy settings, and which address is no address
            "google_docs.py": "google",     # a whole doc, at docs.googleapis.com, and a title, at www.googleapis.com
            "google_docs_key.py": "google",     # the sign-in for suggestions, at accounts.google.com and oauth2.googleapis.com
            "google_docs_write.py": "google",   # suggestions on a doc, at docs.googleapis.com
            "google_mcp.py": "google",      # signing out, at oauth2.googleapis.com
            "plex_client.py": "plex",       # opens Plex's page to sign in
            "preflight.py": None,           # his own pages, as he is packed
            "setup_steps.py": "discord",    # the bot's name, and a town (weather)
            "web_page.py": "pages",
        }
        self.assertLessEqual({one for one in known.values() if one}, set(LEAVES))
        asks = {}
        for name, where in _imports().items():
            if name in STDLIB:
                for path in where:
                    asks.setdefault(path, set()).add(name)
        self.assertEqual({p: sorted(n) for p, n in asks.items() if p not in known}, {},
                         "say in leaves.json what it asks and whom, and here which entry says it")
        self.assertEqual(sorted(set(known) - set(asks)), [], "files that ask nobody any more")

    def test_the_search_engines_are_those_the_readme_names(self):
        """Which it holds to the package itself (test_docs_match_the_code)."""
        readme = (REPO / "README.md").read_text(encoding="utf-8").split("Each search goes to", 1)[1].split("They get the words", 1)[0]
        names = set(re.findall(r"\b[A-Z][A-Za-z]+\b", readme)) - {"AI"}
        self.assertLessEqual({"Wikipedia", "DuckDuckGo", "Yandex"}, names)
        for name in names - {"xAI"}:
            self.assertIn(name, LEAVES["search"]["text"])

    def test_each_says_something_and_is_named_in_the_line(self):
        self.assertEqual(len(LEAVES), len(LIST["leaves"]))
        for one in LIST["leaves"]:
            with self.subTest(one["id"]):
                self.assertEqual(set(one), {"id", "title", "short", "text", "tools", "hosts", "libraries"})
                self.assertTrue(one["title"] and one["short"])
                self.assertRegex(one["text"], r"^[A-Z].*\.$")


if __name__ == "__main__":
    unittest.main()
