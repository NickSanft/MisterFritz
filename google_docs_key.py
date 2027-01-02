"""The key Fritz puts suggestions on the owner's Google Docs with (plan 30,
R2): a sign-in of its own, off until they turn it on (GOOGLE_DOCS_SUGGEST).

His other sign-in reads, and is workspace-mcp's as well as his. This one may
write, so it is neither: it has a file of its own (google_mcp.docs_key_file),
in a folder workspace-mcp doesn't look into, and nothing is given it but
Google. It uses the client the owner has made already, and asks for
- SCOPE: "See, edit, create, and delete all your Google Docs documents", in
  Google's words. There is none for suggestions alone; that he makes nothing
  else is his own code's doing;
- their address, so that a sign-in to another account than the one whose docs
  he reads is seen, and not kept.
He needs no other, so no drive.file with it, which Google's picker would want.

The owner signs in at this PC: Google's page sends its answer to an address on
it (OAuth's for a desktop app: a free port of 127.0.0.1, `state` and PKCE).

Forgetting it here deletes the file and takes nothing back from Google, as
Google takes back all an account gave the client at once, and his reading with
it. google_mcp's forget does take both back.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import http.server
import json
import os
import secrets
import threading
import urllib.error
import urllib.request
import webbrowser
from urllib.parse import parse_qsl, urlencode, urlparse

import fritz_utils
import google_mcp
import setup_steps

SCOPE = google_mcp.SCOPES + "documents"
ASKED_FOR = f"openid email {SCOPE}"
PAGE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
TIMEOUT_S = 30.0
# What a token's answer is at most; an ID token is a kilobyte or so.
MOST_BYTES = 1_000_000
CALLBACK = "/oauth2callback"
COME_BACK = "That's all. You can close this page."
NOT_GIVEN = "Google gave no access. You can close this page."

# How a sign-in ended: google_mcp.SIGNED_IN, or one of these.
BECAUSE = {
    "settings": "Signing in needs your Google address and the client's ID and secret: python scripts/setup.py --google",
    "timeout": "Nothing came back from Google in time, so there is no key.",
    "refused": "Google gave no access, so there is no key.",
    "away": "Google couldn't be reached, or had trouble, so there is no key. It may work in a minute.",
    "another": ("You signed in to another Google account than {asked}, whose docs he reads, so nothing of it was kept. Sign in "
                "again and choose {asked}."),
    "nothing": "You signed in, but didn't allow him your docs, so nothing of it was kept. Sign in again, and tick that box.",
    "folder": "The key couldn't be kept: his token folder couldn't be written to.",
}


def sign_in(say=print, wait_s: float = google_mcp.SIGN_IN_WAIT_S) -> bool:
    """The owner's sign-in for suggestions, at this PC's browser: whether
    there is a key now. If not, `say` hears why, and one there was stays."""
    how = _signed_in_how(say, wait_s)
    if how != google_mcp.SIGNED_IN:
        say(BECAUSE[how].format(asked=fritz_utils.GOOGLE_USER_EMAIL))
    return how == google_mcp.SIGNED_IN


def _signed_in_how(say, wait_s: float) -> str:
    if not (fritz_utils.GOOGLE_USER_EMAIL and fritz_utils.GOOGLE_OAUTH_CLIENT_ID and fritz_utils.GOOGLE_OAUTH_CLIENT_SECRET):
        return "settings"
    state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)
    with _waiting(state) as (back, answer):
        link = f"{PAGE_URL}?" + urlencode({
            "client_id": fritz_utils.GOOGLE_OAUTH_CLIENT_ID, "redirect_uri": back, "response_type": "code", "scope": ASKED_FOR,
            "state": state, "code_challenge": _unpadded(hashlib.sha256(verifier.encode("ascii")).digest()),
            # Offline, or there is no key but the hour's; consent, or Google
            # gives a lasting one the first time alone.
            "code_challenge_method": "S256", "access_type": "offline", "prompt": "select_account consent"})
        say(f"Google's page, should it not open by itself:\n{link}")
        with contextlib.suppress(Exception):
            webbrowser.open(link)
        said = answer(wait_s)
    if said is None:
        return "timeout"
    if "code" not in said:
        return "refused"
    given = _asked({"grant_type": "authorization_code", "code": said["code"], "code_verifier": verifier, "redirect_uri": back,
                    "client_id": fritz_utils.GOOGLE_OAUTH_CLIENT_ID, "client_secret": fritz_utils.GOOGLE_OAUTH_CLIENT_SECRET})
    if given is None or not isinstance(given.get("refresh_token"), str):
        return "away"
    account = google_mcp._mailbox(_address_in(given.get("id_token")))
    if account != google_mcp._mailbox(fritz_utils.GOOGLE_USER_EMAIL):
        return "another"
    if SCOPE not in str(given.get("scope") or "").split():
        return "nothing"
    return _kept({"refresh_token": given["refresh_token"], "client_id": fritz_utils.GOOGLE_OAUTH_CLIENT_ID, "account": account})


@contextlib.contextmanager
def _waiting(state: str):
    """An address of this PC's that Google's page comes back to, and a
    function that waits there for what it says; only an answer with `state` is
    one, as any page in the browser can ask for it."""
    said: dict[str, str] = {}
    there = threading.Event()

    class Back(http.server.BaseHTTPRequestHandler):
        timeout = 10                    # a browser opens connections it says nothing on

        def do_GET(self) -> None:
            page = urlparse(self.path)
            given = dict(parse_qsl(page.query))
            if page.path != CALLBACK or there.is_set() or not secrets.compare_digest(given.get("state", "").encode(), state.encode()):
                self.send_error(404)
                return
            said.update(given)
            words = (COME_BACK if "code" in given else NOT_GIVEN).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(words)))
            self.end_headers()
            self.wfile.write(words)
            there.set()

        def log_message(self, *args) -> None:
            pass                        # the code is in the address

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Back)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="google-docs-sign-in", daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}{CALLBACK}", lambda wait_s: said if there.wait(wait_s) else None
    finally:
        server.shutdown()
        server.server_close()


def _unpadded(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _asked(form: dict) -> dict | None:
    """What Google's token address answers `form` with; None where it gives
    nothing. No redirect is followed, as the client's secret goes with it."""
    request = urllib.request.Request(TOKEN_URL, data=urlencode(form).encode("ascii"), method="POST",
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.build_opener(setup_steps._NoRedirects).open(request, timeout=TIMEOUT_S) as answer:
            found = json.loads(answer.read(MOST_BYTES))
    except (OSError, ValueError, http.client.HTTPException):
        return None                     # an HTTPError is an OSError
    return found if isinstance(found, dict) else None


def _address_in(id_token) -> str:
    """The address an ID token is for; "" where it names none that Google has
    seen to be theirs. It came from Google itself, over TLS, so its signature
    isn't looked at (as OpenID Connect allows)."""
    try:
        held = str(id_token).split(".")[1]
        found = json.loads(base64.urlsafe_b64decode(held + "=" * (-len(held) % 4)))
    except (IndexError, ValueError):
        return ""
    return str(found.get("email") or "") if isinstance(found, dict) and found.get("email_verified") is True else ""


def _kept(key: dict) -> str:
    path = google_mcp.docs_key_file()
    beside = f"{path}.{secrets.token_hex(4)}"
    try:
        os.makedirs(os.path.dirname(path), mode=0o777 if os.name == "nt" else 0o700, exist_ok=True)
        with open(os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            json.dump(key, f)
        os.replace(beside, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(beside)
        return "folder"
    return google_mcp.SIGNED_IN


def marks_file() -> str:
    """Which suggestions and comments on which docs are his, by Google's IDs
    (google_docs_write): beside the key, and gone with it."""
    return os.path.join(os.path.dirname(google_mcp.docs_key_file()), "marks.json")


def forget_marks() -> None:
    with contextlib.suppress(OSError):
        os.remove(marks_file())


def forget() -> bool:
    """Delete the key: whether there was one. Google isn't asked to take it
    back (see above)."""
    forget_marks()
    try:
        os.remove(google_mcp.docs_key_file())
    except FileNotFoundError:
        return False
    return True
