"""Guild Wars 2's tools, and who is offered them (plans/15-guild-wars-2.md, G5).

- **The gate.** gate(surface, private) is the half that goes by where a turn
  came from. mister_fritz._per_user_tools adds the other half: a usable key of
  the person's own (gw2_store.status). Discord, Telegram, the desk and the
  scheduler know who is asking. The web chat, whose name is typed, counts only
  with GW2_WEB_ENABLED, and any other surface never does. Then only in
  private (a DM, a private chat, the desk, the web chat, or a scheduled job
  that goes only to a DM or a desk), unless GW2_IN_PUBLIC.
- **Every call looks again.** A cached agent outlives a forget and a key
  ArenaNet stops taking, so each call reads the row, checks the permissions
  it needs, and only then opens the key (gw2_store.key_for), which goes in
  one request's header and nowhere else. No tool takes a key, a token or a
  user id: `user_id` is bound when the tool is made.
- **The turn is marked.** Each call sets turn_flags.gw2_ran before it asks
  ArenaNet anything. The executor then marks the reply, which keeps it out of
  every turn the gate is closed to, out of the summaries, and out of the
  memories extracted from the turn.
- **What the model is told** is a summary made here, at most MAX_CHARS.
  ArenaNet's refusals are in fixed words (gw2_client), with a missing
  permission named. How long a call took goes to the log, never to METRICS'
  tool latencies, which /health shows anyone on Discord.
"""
from __future__ import annotations

import logging
import threading
import time

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

import fritz_utils
import gw2_client
import gw2_store

logger = logging.getLogger(__name__)

# Surfaces that know who is asking, as ask_stuff's callers name them.
SURFACES = frozenset({"discord", "telegram", "desk", "scheduler"})
# The web chat, whose name is typed: only with GW2_WEB_ENABLED.
WEB = "web"

# Every tool this module makes.
NAMES = frozenset({"gw2_wallet"})

# The most a tool tells the model, in characters.
MAX_CHARS = 3000
_CUT = "\n…and more, cut short."

# Said when a call finds no key it may use: forgotten, replaced or rejected
# since the agent was built.
NO_KEY = "There is no usable Guild Wars 2 key of yours here now. /gw2 status says why."
# Said while ArenaNet refuses the key, between tries.
NOT_TAKEN = ("ArenaNet isn't accepting your key just now. I shall try it again later; if you "
             "deleted it, register a new one.")
# Said once, by the call whose refusal makes a day of them.
REJECTED_NOW = ("ArenaNet has refused your key for a day now, so I have stopped using it. Asking "
                "for its status (/gw2 status on Discord, or python gw2_store.py status on my "
                "host) puts it to ArenaNet again; or make a new key at "
                "account.arena.net/applications and register that.")


def gate(surface: str | None, private: bool) -> bool:
    """Whether a turn from `surface`, private or not, may be offered Guild
    Wars 2 at all. Fails closed: an unknown surface, or none, never is."""
    if surface == WEB:
        allowed = fritz_utils.GW2_WEB_ENABLED
    else:
        allowed = surface in SURFACES
    return allowed and (private is True or fritz_utils.GW2_IN_PUBLIC)


def is_tool(name: str) -> bool:
    return name in NAMES


def _flags(config):
    return ((config or {}).get("metadata") or {}).get("turn_flags")


def in_this_turn(config) -> bool:
    """Whether Guild Wars 2 is in this turn: a tool of it ran, or the model
    was shown an answer of one (turn_flags.gw2_ran, gw2_in_view). desk_note
    and schedule_message refuse then: a note is shown, and a reminder runs,
    on turns the gate is closed to."""
    flags = _flags(config)
    return getattr(flags, "gw2_ran", False) is True or getattr(flags, "gw2_in_view", False) is True


def _capped(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS - len(_CUT)].rstrip() + _CUT


def _answer(user_id: str, config, name: str, needs: tuple[str, ...], work) -> str:
    """One call of a tool: the turn marked, the row read again, the
    permissions `needs` checked, then `work(key, taken)`, whose summary is
    returned. `work` calls taken() once ArenaNet answers a keyed request.

    ArenaNet's refusal of the key is counted (gw2_store.refused), and between
    tries the key is not sent at all: of calls made together while it is
    refused, only the one that claims the try does (gw2_store.take_try). A
    success forgets the refusals. A missing permission is a sentence.
    Any other GW2Error is raised, for the model to be told its words; a
    timeout or a dropped connection too, for ToolRetryMiddleware.
    """
    flags = _flags(config)
    if flags is not None:
        flags.gw2_ran = True
    row = gw2_store.status(user_id)
    if not gw2_store.usable(row):
        return NO_KEY
    missing = tuple(scope for scope in needs if scope not in row.permissions)
    if missing:
        return str(gw2_client.ScopeMissing(missing))
    if not gw2_store.take_try(row):
        return NOT_TAKEN
    key = gw2_store.key_for(user_id)
    if key is None:
        return NO_KEY
    forgiven: list[bool] = []

    def taken() -> None:
        """ArenaNet took the key: its refusals are forgotten, whatever fails
        after (the public names, say)."""
        if not forgiven:
            forgiven.append(True)
            gw2_store.accepted(user_id, row.rev)

    started = time.monotonic()
    try:
        said = work(key, taken)
    except gw2_client.KeyNotAccepted:
        return REJECTED_NOW if gw2_store.refused(user_id, row) == gw2_store.REJECTED else NOT_TAKEN
    except gw2_client.ScopeMissing as e:
        return str(e)
    finally:
        # To the log, not METRICS: /health lists every tool latency.
        logger.info("gw2: %s ran in %.1f s", name, time.monotonic() - started)
    taken()
    return _capped(said)


# ── Names ArenaNet gives things, kept for a day ──────────────────────────────

_NAMES_TTL_S = 24 * 60 * 60
_CURRENCIES: tuple[float, dict] | None = None
_CURRENCIES_LOCK = threading.Lock()
# Past this, a name is cut: it is ArenaNet's, and ends up in the model's input.
_NAME_MAX = 60


def _currencies() -> dict[int, tuple[str, int]]:
    """Every currency's (name, order in the game's wallet), by id: public,
    and asked for at most once a day."""
    global _CURRENCIES
    with _CURRENCIES_LOCK:
        if _CURRENCIES is not None and time.monotonic() - _CURRENCIES[0] < _NAMES_TTL_S:
            return _CURRENCIES[1]
    data = gw2_client.get("/v2/currencies", params={"ids": "all"}).data
    found = {}
    for entry in data if isinstance(data, list) else ():
        if not isinstance(entry, dict):
            continue
        cid, name, order = entry.get("id"), entry.get("name"), entry.get("order")
        if isinstance(cid, int) and isinstance(name, str) and name.strip():
            found[cid] = (" ".join(name.split())[:_NAME_MAX], order if isinstance(order, int) else 1 << 20)
    if not found:
        raise gw2_client.Unavailable()
    with _CURRENCIES_LOCK:
        _CURRENCIES = (time.monotonic(), found)
    return found


# ── gw2_wallet ───────────────────────────────────────────────────────────────

COIN = 1            # the currency id of gold, silver and copper
WALLET_SHOWN = 10   # currencies listed when none is asked about


def coins(copper: int) -> str:
    """Copper as the game shows it: 12g 34s 56c."""
    gold, rest = divmod(copper, 10000)
    silver, copper = divmod(rest, 100)
    if gold:
        return f"{gold:,}g {silver}s {copper}c"
    return f"{silver}s {copper}c" if silver else f"{copper}c"


def _named(asked: str, names: dict) -> list[int]:
    """The currencies `asked` names: by their whole name, else a few whose
    name holds it."""
    want = " ".join(asked.split()).casefold()
    exact = [cid for cid, (name, _) in names.items() if name.casefold() == want]
    if exact:
        return exact
    return sorted((cid for cid, (name, _) in names.items() if want in name.casefold()),
                  key=lambda cid: names[cid][1])[:3]


def _wallet(key: str, currency: str, taken=lambda: None) -> str:
    held = gw2_client.get("/v2/account/wallet", key=key).data
    taken()
    names = _currencies()
    amounts: dict[int, int] = {}
    for entry in held if isinstance(held, list) else ():
        if (isinstance(entry, dict) and isinstance(entry.get("id"), int)
                and isinstance(entry.get("value"), int) and not isinstance(entry.get("value"), bool)):
            amounts[entry["id"]] = entry["value"]

    def line(cid: int) -> str:
        name = names.get(cid, (f"Currency {cid}", 0))[0]
        value = amounts.get(cid, 0)
        return f"{name}: {coins(value) if cid == COIN else f'{value:,}'}"

    lines: list[str] = []
    asked = " ".join(currency.split())[:_NAME_MAX] if isinstance(currency, str) else ""
    named = _named(asked, names) if asked else []
    if asked and not named:
        lines.append(f"Guild Wars 2 has no currency called {asked!r}.")
    lines += [line(cid) for cid in named]
    held_ids = sorted((cid for cid, value in amounts.items() if value and cid not in named),
                      key=lambda cid: (names.get(cid, ("", 1 << 20))[1], cid))
    if not held_ids and not named:
        return "Your wallet is empty."
    if held_ids:
        lines.append("Also in your wallet:" if named else "Your wallet, in the game's order:")
        lines += [line(cid) for cid in held_ids[:WALLET_SHOWN]]
        if len(held_ids) > WALLET_SHOWN:
            lines.append(f"…and {len(held_ids) - WALLET_SHOWN} more.")
    return "\n".join(lines)


def _make_wallet(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_wallet(config: RunnableConfig, currency: str = "") -> str:
        """What is in the person's own Guild Wars 2 wallet: coin, karma, laurels and the rest.

        Args:
            config: The RunnableConfig.
            currency: One currency to ask about by name, such as "Karma"; leave it empty for the main ones.
        """
        return _answer(user_id, config, "gw2_wallet", ("wallet",), lambda key, taken: _wallet(key, currency, taken))

    return gw2_wallet


WALLET_LINE = "The person's own Guild Wars 2 wallet: coin, karma, laurels and other currencies."


def make_gw2_tools(user_id: str, permissions) -> dict[str, tuple[BaseTool, str]]:
    """The tools a person with a usable key is offered, each only with the
    permissions it needs. `user_id` is resolved, as the executor's is."""
    granted = frozenset(permissions)
    tools: dict[str, tuple[BaseTool, str]] = {}
    if "wallet" in granted:
        tools["gw2_wallet"] = (_make_wallet(user_id), WALLET_LINE)
    return tools
