"""A small client for the Guild Wars 2 API (plans/15-guild-wars-2.md, § HTTP).

- The key goes only in each request's Authorization header: never in a URL,
  never as a client default. A URL is what httpx logs and what an error
  quotes, so neither ever holds the key.
- Every answer that is not a result becomes one of Fritz's own errors, in
  fixed words: what reaches the model, the logs, /health and the admin
  overview is a sentence, never a URL, a body or the key. They are
  ValueErrors, so a tool that raises one gives the model its sentence, and
  none has a path in it. A timeout or a dropped connection is left as it is,
  for ToolRetryMiddleware to try again; the index jobs, which nothing tries
  again for, try it again themselves (SLOW_TRIES) before it is raised.
- One token bucket for the whole process, under ArenaNet's limit, which is per
  IP: every user and the item index share it. The index's job (gw2_items)
  takes a slower lane, and leaves a reserve in the shared bucket for
  everyone else's calls.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx

import fritz_utils

logger = logging.getLogger(__name__)

BASE_URL = "https://api.guildwars2.com"
# The schema every call asks for, as a query parameter: the X-Schema-Version
# header has an open CDN caching bug.
SCHEMA = "2025-08-29T01:00:00.000Z"
# The most ids one call may ask for, and the largest page.
MAX_IDS = 200
# ArenaNet allows a burst of 300 per IP, refilled at 5 a second; Fritz stays
# under it.
BURST = 250
RATE = 4.0
# The item index's job (gw2_items) goes slower, and second: at most JOB_RATE
# a second, and only while the shared bucket still holds JOB_RESERVE for
# everyone's own calls, which never wait on it.
JOB_RATE = 2.0
JOB_RESERVE = 100
# Before the one retry of a busy answer (429, 502, 504, a 503 that is not a
# part of the API turned off, and a 404 that says nothing of what it lacks).
RETRY_AFTER_S = 1.0
# On the index jobs' lane, a timeout or a dropped connection is tried again
# this many times, SLOW_WAIT_S apart and then twice that, before it is raised
# and the run stops: one slow answer among thousands is not ArenaNet down.
SLOW_TRIES = 2
SLOW_WAIT_S = 5.0
# What is tried again: a request that took too long or lost its connection,
# never one that was answered.
_PASSING = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)

_CLIENT = httpx.Client(
    base_url=BASE_URL,
    timeout=httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0),
    # A redirect is not an answer ArenaNet gives, and following one would
    # send the request, and the key with it, somewhere else.
    follow_redirects=False,
    headers={"User-Agent": "MisterFritz/1.0 (+gw2)"},
)
_wait = time.sleep

# What a key or subtoken is made of: nothing that could end a header line.
_TOKEN_CHARS = re.compile(r"[A-Za-z0-9._-]+")


class GW2Error(ValueError):
    """ArenaNet's answer, in Fritz's own fixed words."""

    words = "ArenaNet's API could not answer that."

    def __init__(self, words: str | None = None):
        super().__init__(words or self.words)


class NotAKey(GW2Error):
    words = "That is not a Guild Wars 2 key."


class KeyNotAccepted(GW2Error):
    """400 "invalid key" (a key ArenaNet does not know), or any 401 (one it
    cannot read). Valid keys get the first at random too, so neither is final
    on its own: the store decides."""

    words = "ArenaNet isn't accepting your key just now."

    def __init__(self, status: int):
        super().__init__()
        self.status = status


class AccountFailing(GW2Error):
    """400 ErrBadData: some accounts get it on every key."""

    words = "ArenaNet's API is failing for this account just now. A new key may help later."


# How ScopeMissing ends, whichever permission it is.
NEEDS_NEW_KEY = "Permissions are fixed when a key is made, so this needs a new key."


class ScopeMissing(GW2Error):
    """403 "requires scope ...": the key was made without a permission this
    needs. Permissions are fixed when a key is made."""

    def __init__(self, scopes: tuple[str, ...]):
        self.scopes = scopes
        if scopes:
            named = " and ".join(scopes)
            words = f"Your key does not have the {named} permission{'s' if len(scopes) > 1 else ''}. {NEEDS_NEW_KEY}"
        else:
            words = f"Your key lacks a permission this needs. {NEEDS_NEW_KEY}"
        super().__init__(words)


class TooFew(GW2Error):
    words = "That is too small an amount to exchange."


class BadAmount(GW2Error):
    words = "That amount cannot be exchanged."


class NotFound(GW2Error):
    """A 404 in ArenaNet's own words ("no such id", "all ids provided are
    invalid"). One without them says nothing of the kind (Astray)."""

    words = "ArenaNet has nothing by that name or id."


class Disabled(GW2Error):
    """503 "API not active": ArenaNet has turned the endpoint off. Never
    retried."""

    words = "ArenaNet has turned that part of its API off for now."


class Unavailable(GW2Error):
    words = "ArenaNet's API isn't answering just now. Try again shortly."


class Busy(Unavailable):
    """A 429 still there after the one retry: ArenaNet asking for less, not a
    broken answer. Said the same; the item index stops for it rather than
    taking an item for broken."""


class Astray(Unavailable):
    """A 404 in none of ArenaNet's own words, still there after the one
    retry: one of those it gives at random to what it has (gw2-api issue 141,
    since September 2025), or a path there is none of."""


class Refused(GW2Error):
    """Any other 400 or 403: a request Fritz should not have made."""

    words = "ArenaNet refused that request."


class PageOutOfRange(Refused):
    """400 "page out of range": a page past a collection's end, which an
    empty collection's page 0 is (plans/21, A5)."""


@dataclass(frozen=True)
class Answer:
    data: object
    partial: bool = False       # 206: some of the ids asked for are unknown
    total: int | None = None    # X-Result-Total: the whole collection's size


class TokenBucket:
    """`burst` calls at once, then `rate` a second. Thread-safe: take()
    blocks until a call may go."""

    def __init__(self, burst: int, rate: float, *, clock=time.monotonic, sleep=time.sleep):
        self.burst, self.rate = burst, rate
        self._clock, self._sleep = clock, sleep
        self._tokens = float(burst)
        self._at = clock()
        self._lock = threading.Lock()

    def take(self, reserve: int = 0) -> None:
        """One call's token, once one is left over and above `reserve`."""
        while True:
            with self._lock:
                now = self._clock()
                self._tokens = min(float(self.burst), self._tokens + (now - self._at) * self.rate)
                self._at = now
                if self._tokens >= 1 + reserve:
                    self._tokens -= 1
                    return
                wait = (1 + reserve - self._tokens) / self.rate
            self._sleep(wait)


_BUCKET = TokenBucket(BURST, RATE)
_JOB_BUCKET = TokenBucket(1, JOB_RATE)


def quote_segment(name: str) -> str:
    """A character name, say, as one segment of a path."""
    return quote(name, safe="")


def _endpoint(path: str) -> str:
    """What a log line may say of `path`: its first two segments
    (/v2/characters), never a character's name."""
    return "/".join(path.split("/")[:3])


def _text(response: httpx.Response) -> str:
    """An error body's text, as ArenaNet writes it ({"text": ...}), lowered;
    "" for any other body."""
    try:
        body = response.json()
    except ValueError:
        return ""
    text = body.get("text") if isinstance(body, dict) else None
    return text.strip().lower() if isinstance(text, str) else ""


def _busy(status: int, text: str) -> bool:
    """Whether to ask once more. A 404 that means it says so in its "text";
    one ArenaNet gives at random (Astray) is {"error": "not found"}."""
    return (status in (429, 502, 504) or (status == 503 and text != "api not active")
            or (status == 404 and not text))


def _error(status: int, text: str, path: str) -> GW2Error:
    """The error a non-result answer becomes."""
    if status == 401:
        return KeyNotAccepted(401)
    if status == 400:
        if text == "invalid key":
            return KeyNotAccepted(400)
        if text.startswith("errbaddata"):
            return AccountFailing()
        if text in ("too few gems", "too few coins"):
            return TooFew()
        if text.startswith("errbadparam") and path.startswith("/v2/commerce/exchange"):
            return BadAmount()
        if text.startswith("page out of range"):
            return PageOutOfRange()
    if status == 403 and "scope" in text:
        return ScopeMissing(tuple(word for word in re.findall(r"[a-z]+", text)
                                  if word in fritz_utils.GW2_SCOPES))
    if status in (400, 403):
        logger.warning("gw2: %s refused a request (%d)", _endpoint(path), status)
        return Refused()
    if status == 404:
        return NotFound() if text else Astray()
    if status == 503 and text == "api not active":
        return Disabled()
    if status == 429:
        return Busy()
    if status < 500:
        logger.warning("gw2: %s answered %d", _endpoint(path), status)
    return Unavailable()


def _total(response: httpx.Response) -> int | None:
    try:
        return int(response.headers["X-Result-Total"])
    except (KeyError, ValueError):
        return None


def _take(background: bool) -> None:
    if background:
        _JOB_BUCKET.take()
        _BUCKET.take(JOB_RESERVE)
    else:
        _BUCKET.take()


def _send(path: str, query: dict, headers, background: bool) -> httpx.Response:
    """One request, taken from the bucket. In the background a timeout or a
    dropped connection is tried again SLOW_TRIES times, waiting longer each
    time, before httpx's own error is raised; anyone else's is raised at
    once, for the tool middleware."""
    for retry in range(SLOW_TRIES + 1):
        _take(background)
        try:
            return _CLIENT.get(path, params=query, headers=headers)
        except _PASSING as e:
            if not background or retry == SLOW_TRIES:
                raise
            # The kind alone: nothing of the request belongs in the log.
            logger.info("gw2: %s gave no answer (%s); asking again", _endpoint(path), type(e).__name__)
            _wait(SLOW_WAIT_S * (retry + 1))
    raise AssertionError("unreachable")


def get(path: str, *, key: str | None = None, params: dict | None = None, background: bool = False) -> Answer:
    """GET `path` (/v2/account), with `key` in the Authorization header when
    given, at the pinned schema. Raises a GW2Error for any answer but a
    result; a timeout or a dropped connection propagates as httpx's own.
    `background` is the index jobs': the slower lane, second, and patient
    with a slow answer (_send)."""
    query = dict(params or {})
    if "access_token" in query:
        raise TypeError("a key never goes in a URL")
    query["v"] = SCHEMA
    headers = None
    if key is not None:
        if not _TOKEN_CHARS.fullmatch(key):
            raise NotAKey()
        headers = {"Authorization": f"Bearer {key}"}
    for attempt in (1, 2):
        started = time.monotonic()
        response = _send(path, query, headers, background)
        status = response.status_code
        logger.debug("gw2: %s answered %d in %.0f ms", _endpoint(path), status,
                     (time.monotonic() - started) * 1000)
        if status in (200, 206):
            try:
                data = response.json()
            except ValueError:
                raise Unavailable() from None
            return Answer(data, partial=status == 206, total=_total(response))
        text = _text(response)
        if attempt == 1 and _busy(status, text):
            _wait(RETRY_AFTER_S)
            continue
        raise _error(status, text, path)
    raise AssertionError("unreachable")


def get_many(path: str, ids, *, key: str | None = None, background: bool = False) -> list:
    """Every object among `ids` that ArenaNet knows, asked for MAX_IDS at a
    time. One it does not know is left out (206), as is a whole batch of them
    (404, in its own words; one at random is raised, Astray)."""
    wanted = list(dict.fromkeys(str(i) for i in ids))
    found: list = []
    for start in range(0, len(wanted), MAX_IDS):
        try:
            answer = get(path, key=key, params={"ids": ",".join(wanted[start:start + MAX_IDS])},
                         background=background)
        except NotFound:
            continue
        if isinstance(answer.data, list):
            found.extend(answer.data)
    return found


def page(path: str, number: int, size: int = MAX_IDS, *, key: str | None = None) -> Answer:
    """Page `number` (from 0) of a collection, `size` (1 to MAX_IDS) a page."""
    size = max(1, min(MAX_IDS, size))
    return get(path, key=key, params={"page": number, "page_size": size})


def total(path: str, *, key: str | None = None) -> int | None:
    """How many a collection holds, from X-Result-Total on its smallest page."""
    return page(path, 0, 1, key=key).total
