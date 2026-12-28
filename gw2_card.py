"""What his Guild Wars 2 card on the desk holds (plan 28, F14): how far along
the day's Wizard's Vault is, and when the day resets.

He looks at the account by himself for it, which nothing else of his does, so
only while a desk shows the card, and it says so where it is switched on. A
look is two requests with the key, in the slower lane, at most every EVERY_S an
account; none once the day's reward is claimed, until the reset.

Kept in memory only, with the row of the key it was read by: a key replaced or
forgotten takes what it read with it.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

import httpx

import fritz_utils
import gw2_client
import gw2_store
from companion_protocol import TyriaPayload

logger = logging.getLogger(__name__)

EVERY_S = 900.0
# What says how far the day is, of a key's permissions.
NEEDS = ("progression",)


class _Look(NamedTuple):
    rev: int                    # of the key's row
    day: str                    # the UTC day it is of
    tried: float                # time.monotonic(), as the next
    read: float = 0.0           # when `payload` came
    payload: TyriaPayload | None = None         # None: ArenaNet has had no answer


_LOOKS: dict[str, _Look] = {}
_FAILING: set[str] = set()
# One look at a time. Whoever asks meanwhile is given what it found.
_LOCK = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _reset(now: datetime) -> datetime:
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def _says(now: datetime, done: int = 0, of: int = 0, claimed: bool = False, why: str | None = None) -> TyriaPayload:
    return TyriaPayload(done=done, of=of, claimed=claimed, why=why, resets_at=_reset(now).isoformat(),
                        read_at=now.isoformat(timespec="seconds"))


def get(identity: str) -> TyriaPayload | None:
    """The card for a desk of `identity` (resolved), or None while ArenaNet
    has no answer. Not for the event loop."""
    with _LOCK:
        now, row = _now(), gw2_store.status(identity)
        if not gw2_store.usable(row):
            _LOOKS.pop(identity, None)
            return _says(now, why="key")
        last, today = _LOOKS.get(identity), now.date().isoformat()
        if last is None or (last.rev, last.day) != (row.rev, today):
            last = _Look(row.rev, today, float("-inf"))
        elif _due_in(last, now) > 0:
            return last.payload if _left(last, now) > 0 else None
        # Tried, whatever comes of it: he is at the next no sooner.
        last = _LOOKS[identity] = last._replace(tried=time.monotonic())
        try:
            payload = _look(identity, now)
        except (gw2_client.GW2Error, httpx.HTTPError) as e:
            # By its type alone: what it says may name the account.
            if identity not in _FAILING:
                logger.warning("gw2_card: the day's Wizard's Vault couldn't be read (%s)", type(e).__name__)
            _FAILING.add(identity)
            return last.payload if _left(last, now) > 0 else None
        _FAILING.discard(identity)
        _LOOKS[identity] = _Look(row.rev, today, time.monotonic(), time.monotonic(), payload)
        return payload


def _look(identity: str, now: datetime) -> TyriaPayload:
    import gw2_tools        # LangChain at import
    found: list[TyriaPayload] = []

    def work(key: str, taken, _granted) -> str:
        # The game's lists of the day are those of the last day played, until
        # they log in: then nothing of today's is done.
        saved = gw2_tools._last_save(key, taken, background=True)
        if saved is None:
            raise gw2_client.Unavailable()
        data = gw2_client.get("/v2/account/wizardsvault/daily", key=key, background=True).data
        taken()
        part = data if isinstance(data, dict) else {}
        counted, of = (gw2_tools._whole(part.get(f"meta_progress_{which}")) for which in ("current", "complete"))
        if counted is None or not of or of < 0:
            raise gw2_client.Unavailable()
        if gw2_tools._not_since(now, saved)[0]:
            found.append(_says(now, 0, of))
        else:
            found.append(_says(now, max(0, min(counted, of)), of, part.get("meta_reward_claimed") is True))
        return ""

    said = gw2_tools._answer(identity, None, "the card", NEEDS, work)
    if found:
        return found[0]
    return _says(now, why={gw2_tools.NO_KEY: "key", gw2_tools.NOT_TAKEN: "refused",
                           gw2_tools.REJECTED_NOW: "key"}.get(said, "permission"))


def _to_reset(now: datetime) -> float:
    return (_reset(now) - now).total_seconds()


def _due_in(look: _Look, now: datetime) -> float:
    if look.payload is not None and look.payload.claimed:
        return _to_reset(now)
    return min(look.tried + EVERY_S - time.monotonic(), _to_reset(now))


def _left(look: _Look, now: datetime) -> float:
    if look.payload is None:
        return 0.0
    if look.payload.claimed:
        return _to_reset(now)
    return min(look.read + 2 * EVERY_S - time.monotonic(), _to_reset(now))


def next_in(identity: str) -> float:
    """How long until the card is to be read again: until another look is due,
    and no longer than EVERY_S, as it may be another key's by then."""
    last = _LOOKS.get(identity)
    return min(EVERY_S, _to_reset(_now()) if last is None else max(0.0, _due_in(last, _now())))


def ttl_left(identity: str) -> int:
    """The seconds the last look has left to hold, at least one: to the reset
    at most, as what is done of a day is of that day."""
    last = _LOOKS.get(identity)
    return max(1, int(_to_reset(_now()) if last is None else _left(last, _now())))


def fed() -> bool:
    """Whether a desk is fed the card at all: without a key, it says so."""
    return fritz_utils.GW2_ENABLED
