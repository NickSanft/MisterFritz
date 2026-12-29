"""What his Guild Wars 2 card on the desk holds (plan 28, F14): how far along
the day's Wizard's Vault is and the week's, each with its objectives, for the
card opened, and when each resets. With it goes what kind
each legendary in the account's armory is, for its gold mark on a shelf of his
study there.

He looks at the account by himself for it, which nothing else of his does, so
only while a desk shows the card, and it says so where it is switched on. A
look is three requests with the key, in the slower lane, at most every EVERY_S
an account; none once there is nothing left to claim of the day or the week, until
the next reset. The armory is
another, every GOLD_EVERY_S, and what kind an item is one more without the key,
the first time it is met.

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
from companion_protocol import TyriaObjective, TyriaPayload, TyriaWeek

logger = logging.getLogger(__name__)

EVERY_S = 900.0
# What says how far the day is, of a key's permissions.
NEEDS = ("progression",)
# The armory: a legendary is finished once in a long while.
GOLD_EVERY_S = 3600.0
GOLD_NEEDS = ("inventories", "unlocks")
# An objective's name, in characters: the longest seen is 87.
TITLE_MAX = 100
# The kind of an item ArenaNet can't say the kind of.
PLAIN = "legendary"


class _Look(NamedTuple):
    rev: int                    # of the key's row
    ends: datetime              # the reset it is over at: the day's, or the week's if that is sooner
    tried: float                # time.monotonic(), as the next
    read: float = 0.0           # when `payload` came
    payload: TyriaPayload | None = None         # None: ArenaNet has had no answer


class _Gold(NamedTuple):
    rev: int                    # of the key's row
    due: float = float("-inf")  # time.monotonic(): when the armory is next asked
    kinds: tuple[str, ...] | None = None        # None: it has had no answer


_LOOKS: dict[str, _Look] = {}
_GOLD: dict[str, _Gold] = {}
# What kind each legendary met so far is, by its item's id: they don't change.
_KINDS: dict[int, str] = {}
_FAILING: set[str] = set()
# One look at a time. Whoever asks meanwhile is given what it found.
_LOCK = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _reset(now: datetime) -> datetime:
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def _says(now: datetime, done: int = 0, of: int = 0, claimed: bool = False, why: str | None = None,
          daily: list[TyriaObjective] | None = None, week: TyriaWeek | None = None) -> TyriaPayload:
    return TyriaPayload(done=done, of=of, claimed=claimed, why=why, resets_at=_reset(now).isoformat(),
                        read_at=now.isoformat(timespec="seconds"), daily=daily, week=week)


def get(identity: str) -> TyriaPayload | None:
    """The card for a desk of `identity` (resolved), or None while ArenaNet
    has no answer. Not for the event loop."""
    with _LOCK:
        payload = _day(identity)
        return payload and payload.model_copy(update={"gold": _gold(identity, asks=payload.why != "refused")})


def _day(identity: str) -> TyriaPayload | None:
    now, row = _now(), gw2_store.status(identity)
    if not gw2_store.usable(row):
        _LOOKS.pop(identity, None)
        return _says(now, why="key")
    last = _LOOKS.get(identity)
    if last is None or last.rev != row.rev or now >= last.ends:
        last = _Look(row.rev, _reset(now), float("-inf"))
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
    ends = _reset(now) if payload.week is None else min(_reset(now), datetime.fromisoformat(payload.week.resets_at))
    _LOOKS[identity] = _Look(row.rev, ends, time.monotonic(), time.monotonic(), payload)
    return payload


def _gold(identity: str, *, asks: bool) -> list[str] | None:
    """What kind each legendary of theirs is, or None while he doesn't know.
    Asked of ArenaNet when it is due, if he `asks` at all. What he knows
    stands while it has no answer: a legendary isn't lost again."""
    row = gw2_store.status(identity)
    if not gw2_store.usable(row):
        _GOLD.pop(identity, None)
        return None
    last = _GOLD.get(identity)
    if last is None or last.rev != row.rev:
        last = _Gold(row.rev)
    if asks and last.due <= time.monotonic():
        last = _GOLD[identity] = last._replace(due=time.monotonic() + EVERY_S)
        try:
            kinds = _armory(identity)
        except (gw2_client.GW2Error, httpx.HTTPError) as e:
            logger.info("gw2_card: the legendary armory couldn't be read (%s)", type(e).__name__)
        else:
            if kinds is not None:
                last = _GOLD[identity] = _Gold(row.rev, time.monotonic() + GOLD_EVERY_S, kinds)
    return None if last.kinds is None else list(last.kinds)


def _armory(identity: str) -> tuple[str, ...] | None:
    """What kind each legendary in the account's armory is, one of each
    however many it holds, by the items' ids; None where the key may not say."""
    import gw2_tools        # LangChain at import
    held: list[set[int]] = []

    def work(key: str, taken, _granted) -> str:
        data = gw2_client.get("/v2/account/legendaryarmory", key=key, background=True).data
        taken()
        if not isinstance(data, list):
            raise gw2_client.Unavailable()
        held.append({e["id"] for e in data if isinstance(e, dict) and gw2_tools._positive(e.get("id"))
                     and gw2_tools._positive(e.get("count"))})
        return ""

    gw2_tools._answer(identity, None, "the gold marks", GOLD_NEEDS, work)
    if not held:
        return None
    ids = sorted(held[0])
    for item in gw2_client.get_many("/v2/items", [i for i in ids if i not in _KINDS], background=True):
        if isinstance(item, dict) and gw2_tools._positive(item.get("id")):
            _KINDS[item["id"]] = _kind(item)
    return tuple(_KINDS.get(i, PLAIN) for i in ids)


def _kind(item: dict) -> str:
    """"greatsword", "ring", "helm", or for what has no other kind "back"."""
    details = item.get("details")
    for of in (details.get("type") if isinstance(details, dict) else None, item.get("type")):
        if isinstance(of, str) and of.isascii() and of.isalpha() and len(of) <= 20:
            return of.lower()
    return PLAIN


class _Vault(NamedTuple):
    """A day's or a week's vault: how many of its objectives are done, of how
    many its reward wants, whether that is claimed, and the objectives."""
    done: int
    of: int
    claimed: bool
    objectives: list[TyriaObjective]


def _vault(period: str, key: str, taken, old: bool) -> _Vault:
    """The vault of the `period` ("daily", "weekly"). `old`: they haven't been
    in since it began, and ArenaNet's list is the last one played: nothing of
    this one's is done, and what its objectives are isn't known."""
    import gw2_tools        # LangChain at import
    data = gw2_client.get(f"/v2/account/wizardsvault/{period}", key=key, background=True).data
    taken()
    part = data if isinstance(data, dict) else {}
    counted, of = (gw2_tools._whole(part.get(f"meta_progress_{which}")) for which in ("current", "complete"))
    if counted is None or not of or of < 0:
        raise gw2_client.Unavailable()
    if old:
        return _Vault(0, of, False, [])
    listed = part.get("objectives")
    return _Vault(max(0, min(counted, of)), of, part.get("meta_reward_claimed") is True,
                  [o for o in map(_objective, listed if isinstance(listed, list) else ()) if o][:gw2_tools.VAULT_LISTED])


def _objective(said) -> TyriaObjective | None:
    """One as ArenaNet says it, or None for one without a name."""
    import gw2_tools        # LangChain at import
    title = gw2_tools._tidy(said.get("title"), TITLE_MAX) if isinstance(said, dict) else ""
    if not title:
        return None
    now, of = (max(0, gw2_tools._whole(said.get(f"progress_{which}")) or 0) for which in ("current", "complete"))
    return TyriaObjective(title=title, track=gw2_tools._word(said.get("track")) or None, now=min(now, of), of=of,
                          claimed=said.get("claimed") is True)


def _week(key: str, taken, now: datetime, old: bool) -> TyriaWeek | None:
    """The week's, or None when ArenaNet can't say just now: the day's stands
    without it. So it does when it refuses the key here: it has taken it twice
    in this look, and refuses good ones at random (gw2_client.py)."""
    import gw2_tools        # LangChain at import
    try:
        vault = _vault("weekly", key, taken, old)
    except (gw2_client.Unavailable, gw2_client.Disabled, gw2_client.NotFound, gw2_client.Refused, gw2_client.KeyNotAccepted, httpx.HTTPError) as e:
        logger.info("gw2_card: the week's Wizard's Vault couldn't be read (%s)", type(e).__name__)
        return None
    return TyriaWeek(**vault._asdict(), resets_at=gw2_tools._next_weekly(now).isoformat())


def _look(identity: str, now: datetime) -> TyriaPayload:
    import gw2_tools        # LangChain at import
    found: list[TyriaPayload] = []

    def work(key: str, taken, _granted) -> str:
        # The game's lists of the day are those of the last day played, until
        # they log in, and so the week's.
        saved = gw2_tools._last_save(key, taken, background=True)
        if saved is None:
            raise gw2_client.Unavailable()
        old_day, old_week = gw2_tools._not_since(now, saved)
        day = _vault("daily", key, taken, old_day)
        found.append(_says(now, day.done, day.of, day.claimed, daily=day.objectives, week=_week(key, taken, now, old_week)))
        return ""

    said = gw2_tools._answer(identity, None, "the card", NEEDS, work)
    if found:
        return found[0]
    return _says(now, why={gw2_tools.NO_KEY: "key", gw2_tools.NOT_TAKEN: "refused",
                           gw2_tools.REJECTED_NOW: "key"}.get(said, "permission"))


def _to_reset(now: datetime, look: _Look | None = None) -> float:
    return ((_reset(now) if look is None else look.ends) - now).total_seconds()


def _all_claimed(payload: TyriaPayload | None) -> bool:
    """Whether there is nothing more to it until the next reset: both rewards
    are claimed, and each objective, of which the game lists more than a
    reward wants. The card says how far each of them is."""
    return payload is not None and payload.week is not None and all(
        vault.claimed and all(o.claimed for o in objectives)
        for vault, objectives in ((payload, payload.daily or ()), (payload.week, payload.week.objectives)))


def _due_in(look: _Look, now: datetime) -> float:
    if _all_claimed(look.payload):
        return _to_reset(now, look)
    return min(look.tried + EVERY_S - time.monotonic(), _to_reset(now, look))


def _left(look: _Look, now: datetime) -> float:
    if look.payload is None:
        return 0.0
    if _all_claimed(look.payload):
        return _to_reset(now, look)
    return min(look.read + 2 * EVERY_S - time.monotonic(), _to_reset(now, look))


def next_in(identity: str) -> float:
    """How long until the card is to be read again: until another look is due,
    and no longer than EVERY_S, as it may be another key's by then."""
    last = _LOOKS.get(identity)
    return min(EVERY_S, _to_reset(_now()) if last is None else max(0.0, _due_in(last, _now())))


def ttl_left(identity: str) -> int:
    """The seconds the last look has left to hold, at least one: to the next
    reset at most, as what is done of a day is of that day, and so a week's."""
    last = _LOOKS.get(identity)
    return max(1, int(_to_reset(_now()) if last is None else _left(last, _now())))


def fed() -> bool:
    """Whether a desk is fed the card at all: without a key, it says so."""
    return fritz_utils.GW2_ENABLED
