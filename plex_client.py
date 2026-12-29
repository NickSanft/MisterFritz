"""A small client for the Plex server on this PC (plans/29-plex-watch-together.md, C1).

Over Plex's published API alone (developer.plex.tv), and tried against a real
server first (C0). Nothing here is a tool of the model's.

- **Two doors, two keys** (plex_keys). plex.tv takes the account's token, which
  lasts seven days and is renewed with a key of Fritz's own; the server takes
  its own key, which plex.tv hands out. When the server refuses the one he has,
  he asks for it once more, and only then says he has been turned out.
- **A key goes only in a request's header:** never in an address, which is what
  httpx logs and what an error quotes. What Plex wants in the address of a
  sign-in is a proof, signed for five minutes, and good for that sign-in alone.
- **Every answer that is no result becomes one of Fritz's own errors,** in
  fixed words: never an address, a body or a key. A server that isn't running,
  one that is still starting and one that turned him out are told apart, as
  each wants something else done about it.
- **What Plex says of a film is somebody else's text.** It is handed on as
  data, cut to a length. The description (Title.about) is for a card that code
  lays out, never for the model.
- Every call blocks: from an event loop, through bot_adapters.run_blocking.

Run as a script, this is the host command, for whoever has no desk to do it at
(plex_desk.py):
`python plex_client.py sign-in|status|find <words>|sign-out`.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import platform
import re
import sqlite3
import ssl
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from urllib.parse import urlencode

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

if __name__ == "__main__":
    # Before fritz_utils, as gw2_store's host command: fritz.db is in the
    # brain's folder and not wherever the command was typed.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

import fritz_utils  # noqa: E402
import gw2_store  # noqa: E402
import plex_keys  # noqa: E402

logger = logging.getLogger(__name__)

# The version of the server's API this was written for, said with every call.
API_VERSION = "1.2.5"
PRODUCT = "Mister Fritz"
TV = "https://clients.plex.tv"
APPROVE = "https://app.plex.tv/auth#?"

# A token is renewed a day before it ends, so that none ends in mid-call.
RENEW_BEFORE_S = 24 * 3600
# How long a proof he signs holds.
PROOF_S = 300
# How often plex.tv is asked whether he was let in. Asked every two seconds it
# refuses every other question after a while (C0).
ASK_EVERY_S = 5.0
# After plex.tv gave him no key for the server, how long he takes that for the
# answer: a search is asked as somebody types.
SULK_S = 60.0
MAX_POSTER = 5 * 1024 * 1024

_HEADERS = {"Accept": "application/json", "User-Agent": "MisterFritz/1.0 (+plex)"}
# A redirect is followed nowhere: it would take a key somewhere else.
_HERE = httpx.Client(timeout=httpx.Timeout(connect=3.0, read=15.0, write=10.0, pool=5.0),
                     follow_redirects=False, headers=_HEADERS)
_THERE = httpx.Client(base_url=TV, timeout=httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0),
                      follow_redirects=False, headers=_HEADERS)
_now = time.time
_wait = time.sleep


class PlexError(ValueError):
    """What went wrong with Plex, in Fritz's own fixed words; and what his
    owner does about it, "" where there is only trying again."""

    words = "Plex could not answer that."
    cure = ""

    def __init__(self, words: str | None = None):
        super().__init__(words or self.words)


class NotRunning(PlexError):
    """No answer at its address: this PC's, or another's that is asleep."""

    words = "Plex isn't answering here. It may not be running."
    cure = "Start Plex Media Server from the Start menu, or in Settings › Plex at your desk."

    def __init__(self) -> None:
        super().__init__()
        if not fritz_utils.plex_is_here():
            self.args = ("The PC that Plex is on isn't answering. It may be off or asleep.",)
            self.cure = "Wake that PC, or start Plex Media Server on it."


class Starting(PlexError):
    """503: what the server says to everything until it is up."""

    words = "Plex is still starting. Try again in a minute."


class Slow(PlexError):
    words = "Plex took too long to answer. Try again shortly."


class Failing(PlexError):
    words = "Plex failed at that. Try again shortly."


class NotFound(PlexError):
    words = "Plex has nothing there."


class Refused(PlexError):
    """A request Fritz should not have made."""

    words = "Plex refused that request."


class NoOwner(PlexError):
    words = "The Plex server here belongs to nobody yet."
    cure = "Claim it for your Plex account, in Settings › Plex at your desk or on the page it opens as it starts."


class SignedOut(PlexError):
    words = "I'm not signed in to Plex."
    cure = "Let me in, in Settings › Plex at your desk."


class TurnedOut(SignedOut):
    """He was let in, and no longer is: taken off the owner's devices, say."""

    words = "Plex no longer lets me in."
    cure = "Let me in again, in Settings › Plex at your desk."


class NotTheirs(PlexError):
    words = "The Plex account I'm signed in to has no way into the server here."
    cure = "Sign me out in Settings › Plex at your desk, and let me in with the account the server is on."


class PlexTvAway(PlexError):
    words = "plex.tv isn't answering just now. Try again shortly."


class WrongClock(PlexError):
    """What he signs holds for minutes, by this PC's clock."""

    words = "plex.tv finds what I sign out of date. This PC's clock may be wrong."
    cure = "Set the clock right: in Windows' settings, under Date & time."


class NotItsName(PlexError):
    words = "The Plex server's certificate isn't for the address in PLEX_URL. Its own https address ends in plex.direct."


class NotWhereHeRuns(PlexError):
    """The host command, in a process his secret doesn't load in."""

    words = ("The secret Fritz keeps keys under doesn't load here, though keys are kept under it. Run this as "
             "Fritz runs: the same Windows account, and his GW2_KEY_SECRET if he has one.")


# ── What he is told ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Server:
    id: str
    version: str
    claimed: bool


@dataclass(frozen=True)
class Track:
    """The picture, a sound track or a subtitle of a file."""

    kind: str                   # "picture", "sound" or "subtitle"
    codec: str
    language: str = ""
    label: str = ""             # as Plex shows it: "English (AC3 5.1)"
    width: int | None = None
    height: int | None = None
    depth: int | None = None    # bits a colour
    channels: int | None = None
    chosen: bool = False
    index: int | None = None    # its number in the file; None for one beside it
    tag: str = ""               # its language as a browser has it: "en"
    kbps: int | None = None
    bright: str = ""            # HDR's kind: "pq" or "hlg"
    dolby_only: bool = False    # Dolby Vision with no ordinary HDR beneath it
    interlaced: bool = False
    stretched: bool = False     # its points aren't square, as on a DVD
    chroma: str = ""            # "4:2:0"
    forced: bool = False


@dataclass(frozen=True)
class File:
    path: str = field(repr=False)       # on the server's own disk
    container: str = ""
    size: int | None = None
    kbps: int | None = None
    tracks: tuple[Track, ...] = ()
    seconds: float | None = None
    parts: int = 1              # how many files this version of it lies in


@dataclass(frozen=True)
class Title:
    key: str                    # what the server calls it
    kind: str                   # "film", "show", "season" or "episode"
    name: str
    year: int | None = None
    minutes: int | None = None
    show: str = ""              # a season's and an episode's
    season: int | None = None
    episode: int | None = None
    rated: str = ""             # "PG"
    library: str = ""           # its library's key
    page: str = ""              # its short name in Plex's own catalogue
    poster: str = field(default="", repr=False)
    about: str = field(default="", repr=False)      # never for the model
    files: tuple[File, ...] = ()


@dataclass(frozen=True)
class Library:
    key: str
    name: str
    kind: str                   # "films", "shows", or Plex's own word for another
    folders: tuple[str, ...] = field(default=(), repr=False)
    scanning: bool = False


@dataclass(frozen=True)
class Holds:
    """What a library comes to, and what of it Plex couldn't match: those have
    no year and no story, and are called as their file is."""

    titles: int
    unmatched: int
    called: tuple[str, ...] = field(default=(), repr=False)     # the first few: a film's file, a show's name


@dataclass(frozen=True)
class Playing:
    """Somebody watching. Never where from: Plex would say their address."""

    title: Title
    who: str = field(repr=False)
    on: str = ""                # the player: "Chrome"
    paused: bool = False
    at_s: int = 0
    at_home: bool = True


@dataclass(frozen=True)
class Account:
    name: str = field(repr=False)
    signed_in: bool = False
    plex_pass: bool = False
    # Whether plex.tv says the server can be reached from outside the home.
    open_outside: bool = False


@dataclass(frozen=True)
class Update:
    now: str
    newer: str | None = None
    can_install: bool = False


# ── Asking ─────────────────────────────────────────────────────────────────


def _headers(client: str | None, token: str | None = None) -> dict[str, str]:
    """How he names himself, as Plex asks, and `token` if there is one."""
    named = {"X-Plex-Product": PRODUCT, "X-Plex-Device-Name": PRODUCT, "X-Plex-Version": fritz_utils.__version__,
             "X-Plex-Platform": platform.system() or "Unknown", "X-Plex-Pms-Api-Version": API_VERSION}
    if client:
        named["X-Plex-Client-Identifier"] = client
    if token:
        named["X-Plex-Token"] = token
    return named


def _json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        logger.warning("plex: an answer wasn't what Plex describes (%d)", response.status_code)
        raise Failing()
    return body


def _of_certificate(e: BaseException | None) -> bool:
    while e is not None and not isinstance(e, ssl.SSLCertVerificationError):
        e = e.__cause__ or e.__context__
    return e is not None


def _send(method: str, path: str, *, token: str | None = None, client: str | None = None,
          params: dict | None = None) -> httpx.Response:
    """One request to the server. What is no answer is an error of ours."""
    try:
        return _HERE.request(method, fritz_utils.PLEX_URL + path, params=params, headers=_headers(client, token))
    except httpx.TimeoutException as e:
        raise (NotRunning if isinstance(e, httpx.ConnectTimeout) else Slow)() from None
    except httpx.DecodingError:
        raise Failing() from None
    except (httpx.RequestError, httpx.InvalidURL, UnicodeError) as e:
        logger.debug("plex: the server gave no answer (%s)", type(e).__name__)
        raise (NotItsName if _of_certificate(e) else NotRunning)() from None


def _checked(response: httpx.Response, path: str) -> httpx.Response:
    """`response`, if it is a result. The 401 is the caller's to mind."""
    status = response.status_code
    if status in (200, 201):
        return response
    if status == 503:
        raise Starting()
    if status == 404:
        raise NotFound()
    # The address up to its second part: what somebody looked for is after it.
    logger.warning("plex: %s answered %d", "/".join(path.split("/")[:3]), status)
    raise (Failing if status >= 500 else Refused)()


def ask(method: str, path: str, params: dict | None = None) -> httpx.Response:
    """`path` of the server, with its key: asked of plex.tv first if he has
    none, and once more if the server refuses the one he has."""
    keys = plex_keys.load()
    if keys is None:
        raise SignedOut()
    keys = keys if keys.server else _let_into_server(keys)
    response = _send(method, path, token=keys.server, client=keys.client, params=params)
    if response.status_code == 401:
        keys = _let_into_server(keys)
        response = _send(method, path, token=keys.server, client=keys.client, params=params)
        if response.status_code == 401:
            raise TurnedOut()
    return _checked(response, path)


def _get(path: str, params: dict | None = None) -> dict:
    """What `path` holds: Plex's MediaContainer."""
    held = _json(ask("GET", path, params)).get("MediaContainer")
    return held if isinstance(held, dict) else {}


# ── plex.tv, and the way in ────────────────────────────────────────────────

_LOCK = threading.Lock()
# When plex.tv last had no key for him, for which sign-in, and why.
_sulking: tuple[float, str, type[PlexError]] | None = None


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _proof(client: str, kid: str, key: Ed25519PrivateKey, **more: str) -> str:
    """A token he signs himself, as Plex describes it: that it is he who asks."""
    now = int(_now())
    head = {"kid": kid, "alg": "EdDSA", "typ": "JWT"}
    body = {"aud": "plex.tv", "iss": client, "iat": now, "exp": now + PROOF_S, **more}
    signed = ".".join(_b64(json.dumps(part, separators=(",", ":")).encode()) for part in (head, body))
    return f"{signed}.{_b64(key.sign(signed.encode()))}"


def _ends(token: str) -> float:
    """When `token` ends, by its own word; 0 for one that doesn't say."""
    try:
        body = token.split(".")[1]
        return float(json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))["exp"])
    except (IndexError, ValueError, KeyError, TypeError):
        return 0.0


def _tv(method: str, path: str, *, client: str, token: str | None = None, params: dict | None = None,
        body: dict | None = None) -> httpx.Response:
    """One request to plex.tv. Its refusals are the caller's to read."""
    try:
        response = _THERE.request(method, path, params=params, json=body, headers=_headers(client, token))
    except httpx.RequestError as e:
        logger.info("plex: plex.tv gave no answer (%s)", type(e).__name__)
        raise PlexTvAway() from None
    if response.status_code == 429 or response.status_code >= 500:
        logger.info("plex: plex.tv answered %d", response.status_code)
        raise PlexTvAway()
    return response


def _refusal(response: httpx.Response) -> PlexError:
    """What it means that plex.tv refused him. It answers 422 to every proof
    it won't take and says in words why (tried 28 December 2026): "Signature
    has expired", "Invalid nonce", or that it doesn't know the key, which is
    what a device the owner took off their list should be to it."""
    try:
        why = " ".join(str(one["message"]) for one in response.json()["errors"]).lower()
    except (ValueError, KeyError, TypeError):
        why = ""
    logger.warning("plex: plex.tv refused him (%d)", response.status_code)
    if response.status_code == 498 or "expired" in why:
        return WrongClock()
    return TurnedOut() if response.status_code in (401, 403, 422) and "nonce" not in why else PlexTvAway()


def _kept(keys: plex_keys.Keys) -> plex_keys.Keys:
    """`keys`, kept. Unless he was signed out meanwhile: then they are nobody's."""
    if not plex_keys.keep(keys):
        held = plex_keys.load()
        if held is None or held.kid != keys.kid:
            raise SignedOut()
    return keys


def _renewed(keys: plex_keys.Keys) -> plex_keys.Keys:
    """`keys` with a new token for plex.tv: his signature under a word it gives
    him. The old token isn't asked for, so one that ended long ago is no matter."""
    # Asked with no key at all: whatever is said to it is not of him.
    response = _tv("GET", "/api/v2/auth/nonce", client=keys.client)
    nonce = _json(response).get("nonce") if response.status_code == 200 else None
    if not isinstance(nonce, str) or not nonce:
        raise PlexTvAway()
    proof = _proof(keys.client, keys.kid, Ed25519PrivateKey.from_private_bytes(bytes.fromhex(keys.seed)),
                   nonce=nonce, scope="username")
    response = _tv("POST", "/api/v2/auth/token", client=keys.client, body={"jwt": proof})
    if response.status_code not in (200, 201):
        raise _refusal(response)
    token = _json(response).get("auth_token")
    if not isinstance(token, str) or not token:
        raise PlexTvAway()
    return _kept(replace(keys, account=token))


def _let_into_server(had: plex_keys.Keys) -> plex_keys.Keys:
    """The sign-in with a key the server hasn't refused: plex.tv is asked for
    it, unless another thread has asked meanwhile. What came of it, if nothing,
    stands for SULK_S."""
    global _sulking
    with _LOCK:
        keys = plex_keys.load()
        if keys is None:
            raise SignedOut()
        if keys.server and keys.server != had.server:
            return keys
        if _sulking is not None and _sulking[1] == keys.kid and 0 <= _now() - _sulking[0] < SULK_S:
            raise _sulking[2]()
        try:
            return _asked_for_server(keys)
        except (TurnedOut, NotTheirs, PlexTvAway, WrongClock) as e:
            _sulking = (_now(), keys.kid, type(e))
            raise


def _asked_for_server(keys: plex_keys.Keys) -> plex_keys.Keys:
    here = server()
    if not here.claimed:
        raise NoOwner()
    if _ends(keys.account) - _now() < RENEW_BEFORE_S:
        keys = _renewed(keys)
    response = _tv("GET", "/api/v2/resources", client=keys.client, token=keys.account, params={"includeHttps": 1})
    if response.status_code in (401, 498):
        keys = _renewed(keys)
        response = _tv("GET", "/api/v2/resources", client=keys.client, token=keys.account, params={"includeHttps": 1})
    if response.status_code != 200:
        raise _refusal(response)
    try:
        devices = response.json()
    except ValueError:
        devices = None
    for device in devices if isinstance(devices, list) else []:
        if isinstance(device, dict) and device.get("clientIdentifier") == here.id:
            key = device.get("accessToken")
            if isinstance(key, str) and key and key != keys.server:
                return _kept(replace(keys, server=key))
            # The very key the server has just refused.
            raise TurnedOut()
    raise NotTheirs()


class SignIn:
    """A sign-in under way: the owner approves it at `url`, in their browser,
    and `check()` or `wait()` sees it and keeps what comes of it."""

    def __init__(self):
        # Before plex.tv is asked: a sign-in that couldn't be kept isn't begun.
        if not plex_keys.can_keep():
            raise plex_keys.NoSecret()
        self._key = Ed25519PrivateKey.generate()
        self._client, self._kid = plex_keys.client_id(), uuid.uuid4().hex
        self._keys: plex_keys.Keys | None = None        # once he is let in
        self.stopped = False
        self._ending = threading.Lock()     # stopped or kept, whichever came first
        jwk = {"kty": "OKP", "crv": "Ed25519", "x": _b64(self._key.public_key().public_bytes_raw()),
               "kid": self._kid, "use": "sig", "alg": "EdDSA"}
        response = _tv("POST", "/api/v2/pins", client=self._client, body={"jwk": jwk, "strong": True})
        if response.status_code not in (200, 201):
            logger.warning("plex: plex.tv began no sign-in (%d)", response.status_code)
            raise Refused()
        pin = _json(response)
        try:
            self._pin, code, lasts = int(pin["id"]), str(pin["code"]), float(pin["expiresIn"])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise Failing() from None
        self.until = _now() + lasts
        self.url = APPROVE + urlencode({"clientID": self._client, "code": code, "context[device][product]": PRODUCT})

    def _keep(self) -> bool:
        with self._ending:
            if not self.stopped:
                plex_keys.save(self._keys)
            return not self.stopped

    def check(self) -> bool:
        """Whether the owner has let him in: asked of plex.tv once, and kept
        if so, unless it was stopped meanwhile. PlexTvAway when it was asked too often, or isn't there. If it
        couldn't be kept (sqlite3.Error), the next call only tries that again:
        plex.tv hands the token out once."""
        if self._keys is not None:
            return self._keep()
        response = _tv("GET", f"/api/v2/pins/{self._pin}", client=self._client,
                       params={"deviceJWT": _proof(self._client, self._kid, self._key)})
        if response.status_code == 404:
            self.until = 0.0        # it ran out
            return False
        if response.status_code != 200:
            raise _refusal(response)
        token = _json(response).get("authToken")
        if not isinstance(token, str) or not token:
            return False
        self._keys = plex_keys.Keys(client=self._client, kid=self._kid, account=token,
                                    seed=self._key.private_bytes_raw().hex())
        return self._keep()

    def stop(self) -> None:
        """Nobody waits for it any more: wait() ends, from another thread, and
        doesn't ask again. Once this is back nothing more is kept of it."""
        with self._ending:
            self.stopped = True

    def wait(self) -> bool:
        """check() until he is let in or the sign-in has run out: every
        ASK_EVERY_S, and less often each time that comes to nothing, be it
        that plex.tv finds it too much, an odd answer or a busy database."""
        every = ASK_EVERY_S
        while _now() < self.until:
            _wait(every)
            if self.stopped:
                break
            try:
                if self.check():
                    return True
            except WrongClock:
                raise           # no waiting mends that
            except (PlexError, sqlite3.Error) as e:
                logger.info("plex: a sign-in is asked after again (%s)", type(e).__name__)
                every = min(every * 1.5, 30.0)
        return False


# ── What he asks the server ────────────────────────────────────────────────


def _str(said: dict, name: str, most: int = 200) -> str:
    value = said.get(name)
    return " ".join(str(value).split())[:most] if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def _int(said: dict, name: str) -> int | None:
    try:
        value = int(said[name])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return value if abs(value) < 2 ** 63 else None


def _yes(said: dict, name: str) -> bool:
    return said.get(name) in (True, 1, "1")


def _list(said: dict, name: str) -> list[dict]:
    value = said.get(name)
    return [one for one in value if isinstance(one, dict)] if isinstance(value, list) else []


def _dict(said: dict, name: str) -> dict:
    value = said.get(name)
    return value if isinstance(value, dict) else {}


# Plex's words for what he looks for, and his own.
_KINDS = {"movie": "film", "show": "show", "season": "season", "episode": "episode"}
_TRACKS = {1: "picture", 2: "sound", 3: "subtitle"}
_LIBRARIES = {"movie": "films", "show": "shows"}
# How each kind of library is made: Plex's number for it, who describes its
# titles, and what looks through its folders.
_MAKES = {"films": (1, "tv.plex.agents.movie", "Plex Movie"), "shows": (2, "tv.plex.agents.series", "Plex TV Series")}
_KEY = re.compile(r"[0-9]{1,18}")
_BRIGHT = {"smpte2084": "pq", "arib-std-b67": "hlg"}


def _key(key: str) -> str:
    """`key` for an address: a number, as every one Plex gives. It may come
    back to him from a button on Discord."""
    if not _KEY.fullmatch(key):
        raise NotFound()
    return key


def _track(said: dict) -> Track:
    return Track(kind=_TRACKS[_int(said, "streamType")], codec=_str(said, "codec", 20), language=_str(said, "language", 40),
                 label=_str(said, "displayTitle", 80), width=_int(said, "width"), height=_int(said, "height"),
                 depth=_int(said, "bitDepth"), channels=_int(said, "channels"), chosen=bool(said.get("selected")),
                 index=_int(said, "index"), tag=_str(said, "languageTag", 20), kbps=_int(said, "bitrate"),
                 bright=_BRIGHT.get(_str(said, "colorTrc", 20), ""),
                 # What lies beneath, by Dolby's number for it: 0 is nothing.
                 dolby_only=_yes(said, "DOVIPresent") and not _int(said, "DOVIBLCompatID"),
                 interlaced=_str(said, "scanType", 20) == "interlaced", stretched=_yes(said, "anamorphic"),
                 chroma=_str(said, "chromaSubsampling", 10), forced=_yes(said, "forced"))


def _files(said: dict) -> tuple[File, ...]:
    return tuple(
        File(path=str(part.get("file") or ""), container=_str(part, "container", 20), size=_int(part, "size"),
             kbps=_int(media, "bitrate"), seconds=(_int(part, "duration") or 0) / 1000 or None,
             parts=len(_list(media, "Part")),
             tracks=tuple(_track(one) for one in _list(part, "Stream") if _int(one, "streamType") in _TRACKS))
        for media in _list(said, "Media") for part in _list(media, "Part"))


def _kind(said: dict) -> str:
    return _KINDS.get(_str(said, "type", 20), "")


def _title(said: dict) -> Title:
    kind = _kind(said)
    length = _int(said, "duration")
    above = {"episode": "grandparentTitle", "season": "parentTitle"}.get(kind, "")
    return Title(
        key=_str(said, "ratingKey", 20), kind=kind, name=_str(said, "title"), year=_int(said, "year"),
        minutes=max(1, round(length / 60_000)) if length else None, show=_str(said, above) if above else "",
        season=_int(said, "parentIndex" if kind == "episode" else "index") if above else None,
        episode=_int(said, "index") if kind == "episode" else None,
        rated=_str(said, "contentRating", 20), library=_str(said, "librarySectionID", 20), page=_str(said, "slug", 120),
        poster=_str(said, "thumb", 300), about=_str(said, "summary", 2000), files=_files(said))


def server() -> Server:
    """Which server answers here. It says so to anybody, with no key."""
    path = "/identity"
    said = _dict(_json(_checked(_send("GET", path), path)), "MediaContainer")
    return Server(id=_str(said, "machineIdentifier", 80), version=_str(said, "version", 60),
                  claimed=_yes(said, "claimed"))


# Why Plex has a title in what it found, where it is for its name: other
# reasons are somebody who plays in it, or whoever made it.
_FOR_ITS_NAME = (None, "", "section", "originalTitle")


def search(words: str, most: int = 5) -> list[Title]:
    """Films, shows and episodes called something like `words`, the best
    first: at most `most` of each kind, and of 50."""
    words = " ".join(words.split())[:100]
    if not words:
        return []
    found = [_title(one) for hub in _list(_get("/hubs/search", {"query": words, "limit": max(1, min(most, 50))}), "Hub")
             if _kind(hub) for one in _list(hub, "Metadata") if _kind(one) and one.get("reason") in _FOR_ITS_NAME]
    return [one for one in found if one.key and one.name]


def title(key: str) -> Title:
    """One title in full, with the files it is."""
    for said in _list(_get(f"/library/metadata/{_key(key)}"), "Metadata"):
        if _kind(said):
            return _title(said)
    raise NotFound()


def poster(of: Title, width: int = 400, height: int = 600) -> bytes:
    """Its poster, a JPEG no larger than that. The server makes it from one it
    holds: a path that leads anywhere else isn't handed to it."""
    if not re.fullmatch(r"/library/metadata/[0-9]+/[a-zA-Z]+(/[0-9]+)?", of.poster):
        raise NotFound()
    response = ask("GET", "/photo/:/transcode", {"url": of.poster, "width": width, "height": height, "format": "jpg"})
    if not response.content.startswith(b"\xff\xd8") or len(response.content) > MAX_POSTER:
        logger.warning("plex: a poster was no picture, or too large")
        raise Failing()
    return response.content


def libraries() -> list[Library]:
    return [Library(key=_str(one, "key", 20), name=_str(one, "title"),
                    kind=_LIBRARIES.get(_str(one, "type", 20), _str(one, "type", 20)),
                    folders=tuple(str(place["path"]) for place in _list(one, "Location") if place.get("path")),
                    scanning=bool(one.get("refreshing")))
            for one in _list(_get("/library/sections/all"), "Directory")]


def make_library(name: str, kind: str, folder: str) -> Library:
    """A library of "films" or "shows" for `folder`, which Plex looks through
    at once. The call Plex describes (/library/sections/all) answers 404; this
    is the one its own apps make (C0)."""
    number, agent, scanner = _MAKES[kind]
    name = " ".join(name.split())[:200]         # as it is read back
    ask("POST", "/library/sections", {"name": name, "type": number, "agent": agent, "scanner": scanner,
                                      "language": "en-US", "location": folder})
    # The newest of that name: Plex allows two.
    made = [one for one in libraries() if one.name == name and one.kind == kind]
    if not made:
        raise Failing()
    return max(made, key=lambda one: int(one.key) if one.key.isdigit() else 0)


def holds(library: Library, most: int = 5) -> Holds:
    """How many titles that library of films or shows has, and what of it Plex
    couldn't match, the first `most` by name. Just after a scan that is
    whatever it hasn't come to yet."""
    path, kind = f"/library/sections/{_key(library.key)}/all", {"type": _MAKES[library.kind][0], "X-Plex-Container-Start": 0}
    every = _get(path, {**kind, "X-Plex-Container-Size": 0})
    without = _get(path, {**kind, "unmatched": 1, "X-Plex-Container-Size": most})
    called = []
    for one in _list(without, "Metadata"):
        file = next((file.path for file in _files(one)), "")
        called.append(re.split(r"[\\/]", file)[-1][:200] or _str(one, "title"))
    return Holds(titles=_int(every, "totalSize") or 0, unmatched=_int(without, "totalSize") or 0, called=tuple(called))


def scan(key: str) -> None:
    """Have Plex look through a library's folders again. It begins, and this
    doesn't wait: Library.scanning says while it runs."""
    ask("POST", f"/library/sections/{_key(key)}/refresh")


def playing() -> list[Playing]:
    """Who is watching what. The server hears it from the players, so one that
    vanished stays for a while."""
    return [Playing(title=_title(one), who=_str(_dict(one, "User"), "title", 80), on=_str(_dict(one, "Player"), "product", 60),
                    paused=_dict(one, "Player").get("state") == "paused", at_s=(_int(one, "viewOffset") or 0) // 1000,
                    at_home=bool(_dict(one, "Player").get("local", True)))
            for one in _list(_get("/status/sessions"), "Metadata") if _kind(one)]


def account() -> Account:
    """Whose the server is, and whether it can be reached from outside."""
    said = _json(ask("GET", "/myplex/account"))
    said = _dict(said, "MyPlex") or said
    return Account(name=_str(said, "username", 80), signed_in=said.get("signInState") == "ok",
                   plex_pass=said.get("subscriptionActive") in (True, 1, "1"),
                   open_outside=said.get("mappingState") == "mapped" and not said.get("mappingError"))


def _numbers(version: str) -> tuple[int, ...]:
    """A version of the server's, "1.43.6.11212-fa660d0cd", to be compared."""
    return tuple(int(one) for one in re.findall(r"[0-9]+", version.split("-")[0]))


def update(look: bool = True) -> Update:
    """Whether Plex has a newer version. `look` has the server ask now, and
    fetch nothing."""
    if look:
        ask("PUT", "/updater/check", {"download": 0})
    said = _get("/updater/status")
    now = server().version
    # It may go on naming one that has been put in since, or an older one.
    newer = next((version for one in _list(said, "Release")
                  if one.get("state") != "skipped" and _numbers(version := _str(one, "version", 60)) > _numbers(now)), None)
    return Update(now=now, newer=newer, can_install=said.get("canInstall") in (True, 1, "1"))


# ── How it stands ──────────────────────────────────────────────────────────


def how_it_stands() -> str:
    """One line for the log and the host command: nobody's name, no folder."""
    here = server()
    held = libraries()
    return (f"Plex {here.version.split('-')[0]} answers, and he is signed in: "
            f"{len(held)} librar{'y' if len(held) == 1 else 'ies'}"
            + (f" ({', '.join(one.kind for one in held)})." if held else "."))


def _say_how_it_stands() -> None:
    try:
        logger.info("plex: %s", how_it_stands())
    except PlexError as e:
        logger.warning("plex: %s", e)
    except Exception as e:
        logger.error("plex: it could not be looked at (%s)", type(e).__name__)


def start() -> bool:
    """At the brain's start: how Plex stands, looked at on a thread of its own
    and said in the log, when PLEX_ENABLED is on. Whether a thread went."""
    if not fritz_utils.PLEX_ENABLED:
        return False
    threading.Thread(target=_say_how_it_stands, name="plex-look", daemon=True).start()
    return True


# ── The host command ───────────────────────────────────────────────────────


def main(argv: list[str]) -> int:
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(prog="python plex_client.py",
                                     description="Fritz's way into the Plex server on this PC.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, what in (("sign-in", "let him in: approved on Plex's page, in your browser"),
                       ("status", "how the server stands, and what it holds"),
                       ("sign-out", "forget the sign-in here")):
        commands.add_parser(name, help=what)
    commands.add_parser("find", help="look for a title").add_argument("words", nargs="+")
    args = parser.parse_args(argv)
    # The brain's folder, and so its fritz.db, wherever this was started from.
    os.chdir(fritz_utils.BRAIN_FOLDER)
    if not os.path.exists(fritz_utils.SCHEDULE_DB):
        print(f"There is no database at {os.path.abspath(fritz_utils.SCHEDULE_DB)}. Start Fritz once, or set DB_NAME as he has it.")
        return 1
    try:
        if args.command == "sign-out":
            done = plex_keys.drop()
            print("Signed out here. Take Mister Fritz off your devices at app.plex.tv too, under Settings, Authorized Devices."
                  if done.was_in else "He wasn't signed in.")
            if not done.wiped:
                print("A trace of what was kept may stay in the database files for a while, until SQLite next copies its "
                      "journal back into them.")
        elif plex_keys.out_of_place():
            print(NotWhereHeRuns.words, "If that secret is lost for good, run sign-out first, then sign-in.")
            return 1
        elif args.command == "sign-in" and gw2_store.out_of_place():
            # A new secret made here would make every kept key unusable.
            raise NotWhereHeRuns()
        elif args.command == "sign-in":
            begun = SignIn()
            print(f"Allow {PRODUCT} on Plex's page. If your browser doesn't open it:\n{begun.url}")
            webbrowser.open(begun.url)
            if not begun.wait():
                print("Nobody allowed it in time. Start again when you like.")
                return 1
            print("He is let in.")
            try:
                print(how_it_stands())
            except PlexError as e:      # the server's, and the sign-in is kept
                print(e)
        elif args.command == "status":
            print(how_it_stands())
            for one in libraries():
                print(f"  {one.name} ({one.kind}): {', '.join(one.folders)}")
            whose = account()
            print(f"  The server is {whose.name}'s, {'with' if whose.plex_pass else 'without'} a Plex Pass, and "
                  f"{'can' if whose.open_outside else 'cannot'} be reached from outside your home.")
            newer = update().newer
            print(f"  Plex has a newer version: {newer}." if newer else "  It is the newest version.")
        else:
            for one in search(" ".join(args.words)):
                print(f"  {one.kind}: {one.name}" + (f" ({one.year})" if one.year else "") + (f", {one.minutes} min" if one.minutes else ""))
    except (PlexError, plex_keys.NoSecret) as e:
        print(e if isinstance(e, PlexError) else "There is nowhere safe to keep a sign-in here: set GW2_KEY_SECRET.")
        return 1
    return 0


if __name__ == "__main__":
    # A film's name may have letters the output's code page lacks, once it is
    # piped or read by another program.
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main(sys.argv[1:]))
