"""Who comes in at an evening's door, and how much of it is theirs.

The evening's link leads to Discord's question and no further. A guest's
browser goes there with a challenge, comes back with a code, and Fritz has
Discord exchange that for who they are: the cinema itself reaches nobody
outside. Whoever is on the evening's list then gets a pass, a cookie for that
browser and that evening, and their every request is held against it.

- **Of a sign-in under way nothing is kept here.** The browser has a random
  seed, and what has to match it is worked out from that and a key of the
  evening's own. So whoever has the link can begin as many as they like, and a
  sign-in ends in the browser it began in. Somebody who is sent back to another
  one is sent on at once (`page.py`): whoever began it, and has them say what
  stood in their address bar, would else come in as them.
- **A pass is kept as its digest,** with whose it is. Once its person is taken
  off the list it is none, in the middle of a piece too.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import Counter
from typing import TYPE_CHECKING, Callable
from urllib.parse import urlencode

if TYPE_CHECKING:
    import asyncio

# Of one person's, at once: browsers with a pass, and requests that are being
# answered or waited with. A player has three or four of those, and a page that
# is being opened seven, on a phone and a computer at the same time.
MOST_DEVICES = 4
MOST_ASKS = 24
# And of all those without one, together: there are the door and its look for
# them, and whoever only has the link keeps no guest from the film.
MOST_STRANGERS = 40
# What one person may fetch, in times all there is of the film.
ENOUGH = 5
SIGN_IN_S = 10 * 60         # for Discord's question
DISCORD = "https://discord.com"
# Where Discord sends them all back to, whatever the evening: it takes only
# addresses that were written down with it.
BACK = "/back"


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).digest()


def _b64(what: bytes) -> str:
    return base64.urlsafe_b64encode(what).rstrip(b"=").decode("ascii")


class Guests:
    """One evening's."""

    def __init__(self, people: frozenset[str], hosts: frozenset[str], clock: Callable[[], float] = time.time) -> None:
        self.people, self.hosts = people, hosts         # by Discord's own number
        self.came: set[str] = set()
        self.asks: Counter[str | None] = Counter()      # that are under way, by person; None for all without a pass
        self.taken: Counter[str] = Counter()            # bytes of the film, by person
        self.newest: dict[tuple[str, str], object] = {}  # what each asked of a lane last
        # Over which some of the film goes just now, and by which pass.
        self.lines: dict[asyncio.Transport, bytes] = {}
        self._passes: dict[bytes, str] = {}             # whose each is, the oldest first
        self._key = secrets.token_bytes(32)
        self._clock = clock

    # ── The sign-in ────────────────────────────────────────────────────────

    def _made(self, what: str, seed: str) -> str:
        """43 characters, as Discord wants a proof to have at the least."""
        return _b64(hmac.new(self._key, f"{what}|{seed}".encode("utf-8", "surrogatepass"), hashlib.sha256).digest())

    def begin(self, app: str, address: str, word: str, again: bool) -> tuple[str, str]:
        """A sign-in of one browser's: the seed it keeps, and where it goes.
        `again` has Discord ask even one it knows, who may be another by then."""
        seed = f"{int(self._clock())}.{_b64(secrets.token_bytes(32))}"
        challenge = _b64(hashlib.sha256(self._made("secret", seed).encode("ascii")).digest())
        return seed, f"{DISCORD}/oauth2/authorize?" + urlencode({
            "client_id": app, "response_type": "code", "scope": "identify", "redirect_uri": address + BACK,
            "state": f"{word}.{self._made('state', seed)}", "code_challenge": challenge, "code_challenge_method": "S256",
            "prompt": "consent" if again else "none"})

    def secret(self, seed: str, state: str) -> str | None:
        """What proves to Discord that this sign-in is ours, if `state` came
        back to the browser that has `seed`, and in time."""
        if not hmac.compare_digest(_digest(state), _digest(self._made("state", seed))):
            return None
        # It is one of ours, then, and so is its time.
        if not 0 <= self._clock() - int(seed.partition(".")[0]) <= SIGN_IN_S:
            return None
        return self._made("secret", seed)

    # ── The passes ─────────────────────────────────────────────────────────

    def let_in(self, person: str) -> str | None:
        """A pass for one more browser of theirs, in the place of their oldest
        where they have enough. None for somebody who isn't named."""
        if person not in self.people:
            return None
        theirs = [one for one, whose in self._passes.items() if whose == person]
        self._end(theirs[:max(0, len(theirs) - MOST_DEVICES + 1)])
        token = _b64(secrets.token_bytes(32))
        self._passes[_digest(token)] = person
        self.came.add(person)
        return token

    def shown(self, token: str) -> tuple[bytes, str] | None:
        """The pass that is, and whose."""
        there = _digest(token)
        person = self._passes.get(there)
        return None if person is None else (there, person)

    def good(self, there: bytes) -> bool:
        return there in self._passes

    def name(self, people: frozenset[str], hosts: frozenset[str]) -> None:
        """Another list from now on. Whoever isn't on it is out."""
        self.people, self.hosts = people, hosts
        self._end([one for one, whose in self._passes.items() if whose not in people])

    def _end(self, passes: list[bytes]) -> None:
        for one in passes:
            del self._passes[one]
        for line in [line for line, by in self.lines.items() if by in passes]:
            line.abort()

    def send_home(self) -> None:
        """The evening is over."""
        self._passes.clear()
        for line in list(self.lines):
            line.abort()
