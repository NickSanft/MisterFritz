"""Who somebody is, asked of Discord for the cinema's door
(plans/29-plex-watch-together.md, C20).

A guest's browser comes back from Discord's question with a code. The cinema
can't ask Discord whose it is, as its box reaches nobody outside. So Fritz
does, and says no more than the number Discord knows them by.

- **It takes no secret of the application's.** What proves the sign-in to be
  ours is the cinema's, made for that one (PKCE), and goes along with the code.
- **He asks for who they are and nothing else:** the scope is `identify`, so
  there is no e-mail address in it. The token Discord gives for it is used
  once, written nowhere and forgotten. It isn't revoked: that would end all
  that person ever allowed his application, on their other devices too.
- **A code is a stranger's word.** Whoever has an evening's link can send as
  many as they like, and Discord shuts out an address that keeps asking for
  nothing. So there is a limit to how many he takes there (`MOST`).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

_API = "https://discord.com/api/v10"
_HEADERS = {"Accept": "application/json", "User-Agent": "MisterFritz/1.0 (+cinema)"}
_PATIENCE = httpx.Timeout(5.0)
BACK = "/back"              # the cinema's own guests.BACK
MOST, WITHIN_S = 100, 600.0
_NUMBER = re.compile(r"[0-9]{1,20}")
_REASON = re.compile(r"[a-z_]{1,40}")


class Later(Exception):
    """Discord can't be asked just now, or won't answer him."""


@dataclass(frozen=True)
class Door:
    """Where the cinema's guests are, and whose question Discord asks them."""
    app: str                    # the application's public number
    address: str                # https://…, up to the first /; Discord has it written down with BACK behind it


_asked: deque[float] = deque()
_full = False               # and it has been said
_counting = threading.Lock()


def _one_more() -> None:
    global _full
    now = time.monotonic()
    with _counting:
        while _asked and now - _asked[0] > WITHIN_S:
            _asked.popleft()
        if len(_asked) >= MOST:
            if not _full:
                logger.warning("%d have come to the cinema's door in ten minutes. Until there are fewer, Discord isn't asked who comes.", MOST)
            _full = True
            raise Later("too many have come")
        _full = False
        _asked.append(now)


_back: set[str] = set()     # the addresses Discord was found to know


async def knows(client, address: str) -> bool | None:
    """Whether Discord would send anybody back to that door: it does to an
    address that is on his application's page alone. None where it doesn't
    say."""
    if address in _back:
        return True
    try:
        # As it is said: discord.py has none and not told for the same.
        there = (await client.http.application_info()).get("redirect_uris")
    except Exception as e:
        logger.info("Discord doesn't say where it sends people back to: %s", type(e).__name__)
        return None
    if not isinstance(there, list):
        return None
    if address + BACK in there:
        _back.add(address)
        return True
    return False


def _json(answer: httpx.Response) -> dict:
    try:
        said = answer.json()
    except ValueError:
        said = None
    return said if isinstance(said, dict) else {}


def who(door: Door, code: str, secret: str) -> str | None:
    """Discord's number for whoever has just signed in; None where the code is
    nobody's: made up, used before, or from another sign-in than the secret."""
    _one_more()
    try:
        with httpx.Client(base_url=_API, headers=_HEADERS, timeout=_PATIENCE, trust_env=False) as discord:
            answer = discord.post("/oauth2/token", data={
                "client_id": door.app, "grant_type": "authorization_code", "code": code,
                "redirect_uri": door.address + BACK, "code_verifier": secret})
            said = _json(answer)
            if answer.status_code == 400 and said.get("error") == "invalid_grant":
                return None
            token = said.get("access_token")
            if answer.status_code != 200 or not isinstance(token, str):
                # A word such as invalid_client is what the owner can look up.
                reason = said.get("error")
                named = isinstance(reason, str) and _REASON.fullmatch(reason)
                logger.warning("Discord won't say who came to the cinema: %d%s.", answer.status_code, f", {reason}" if named else "")
                raise Later("Discord won't say")
            answer = discord.get("/users/@me", headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as e:
        logger.warning("Discord can't be asked who came to the cinema: %s.", type(e).__name__)
        raise Later("Discord doesn't answer") from None
    person = _json(answer).get("id")
    if answer.status_code != 200 or not isinstance(person, str) or not _NUMBER.fullmatch(person):
        logger.warning("Discord doesn't say who came to the cinema: %d.", answer.status_code)
        raise Later("Discord doesn't say")
    return person
