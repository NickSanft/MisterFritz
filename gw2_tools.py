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

import dataclasses
import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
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
NAMES = frozenset({"gw2_account", "gw2_wallet"})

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
    was shown an answer of one (turn_flags.gw2_ran, gw2_in_view). desk_note,
    schedule_message and save_memory refuse then: a note is shown, a reminder
    runs, and a memory is searched, on turns the gate is closed to."""
    flags = _flags(config)
    return getattr(flags, "gw2_ran", False) is True or getattr(flags, "gw2_in_view", False) is True


def _capped(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS - len(_CUT)].rstrip() + _CUT


def _answer(user_id: str, config, name: str, needs: tuple[str, ...], work, *, public=None) -> str:
    """One call of a tool: the turn marked, the row read again, the
    permissions `needs` checked, then `work(key, taken, granted)`, whose
    summary is returned. `work` calls taken() once ArenaNet answers a keyed
    request; `granted` is the key's permissions. With `needs` missing, a
    `public()` part, if any, follows the sentence naming them, and the key
    is not sent.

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
        said = str(gw2_client.ScopeMissing(missing))
        return said if public is None else _capped(f"{said}\n{public()}")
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
        said = work(key, taken, frozenset(row.permissions))
    except gw2_client.KeyNotAccepted:
        # Counted from where this call left the row: a part ArenaNet answered
        # before it refused has forgotten the refusals already.
        read = dataclasses.replace(row, fail_count=0) if forgiven else row
        return REJECTED_NOW if gw2_store.refused(user_id, read) == gw2_store.REJECTED else NOT_TAKEN
    except gw2_client.ScopeMissing as e:
        return str(e)
    finally:
        # To the log, not METRICS: /health lists every tool latency.
        logger.info("gw2: %s ran in %.1f s", name, time.monotonic() - started)
    # Again at the end, whatever taken() did: a part may send the key many
    # times, and ArenaNet took each, so a refusal another call counted
    # meanwhile is forgotten too.
    gw2_store.accepted(user_id, row.rev)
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
WALLET_ASKED = 6    # names one call may ask about together
# What one call may ask about, in characters: several names, each then cut
# to _NAME_MAX.
_ASKED_MAX = 200
# Between names asked about together: "laurels, badges of honor", "karma and
# laurels". The live re-run (G5) asked for two in one question.
_BETWEEN = re.compile(r"\s*(?:[,;&]|\band\b)\s*", re.IGNORECASE)
# After the first WALLET_SHOWN, said so that one missing from the list is
# not taken for none: the live re-run was told "no badges of honor" that way.
_MORE = "…and {} more, not shown: one missing here may still be held, so ask for it by name."


def coins(copper: int) -> str:
    """Copper as the game shows it: 12g 34s 56c."""
    gold, rest = divmod(copper, 10000)
    silver, copper = divmod(rest, 100)
    if gold:
        return f"{gold:,}g {silver}s {copper}c"
    return f"{silver}s {copper}c" if silver else f"{copper}c"


# What people call coin, which no currency is named: gold, silver and copper
# are its denominations. The live session (G5) asked for "gold", and was told
# the game had none. In the singular: plurals are made singular first.
COIN_WORDS = frozenset({"gold", "silver", "copper", "money", "gold coin", "silver coin", "copper coin",
                        "gold piece"})


def _unplural(word: str) -> str:
    """Without a final s, but never from three letters or fewer."""
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _forms(asked: str) -> list[str]:
    """`asked` as asked, then in the singular: the whole name without its
    final s ("trader's keys"), then every word without its own ("badges of
    honor")."""
    want = " ".join(asked.split()).casefold()
    forms = [want]
    for form in (_unplural(want), " ".join(_unplural(w) for w in want.split(" "))):
        if form not in forms:
            forms.append(form)
    return forms


def _exactly(asked: str, names: dict) -> list[int]:
    """The currencies `asked` names by their whole name or as coin, as asked
    or in the singular."""
    for form in _forms(asked):
        exact = [cid for cid, (name, _) in names.items() if name.casefold() == form]
        if exact:
            return exact
        if form in COIN_WORDS:
            return [COIN]
    return []


def _named(asked: str, names: dict) -> list[int]:
    """The currencies `asked` names: by their whole name or as coin, then
    so in the singular ("laurels", "trader's keys", then "badges of honor",
    "gold coins"), else a few whose name holds one of those."""
    exact = _exactly(asked, names)
    if exact:
        return exact
    for form in _forms(asked):
        held = sorted((cid for cid, (name, _) in names.items() if form in name.casefold()),
                      key=lambda cid: names[cid][1])[:3]
        if held:
            return held
    return []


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
    asked = " ".join(currency.split())[:_ASKED_MAX] if isinstance(currency, str) else ""
    # One name, or several together, unless the whole is one name.
    parts = [asked] if _exactly(asked, names) else [part[:_NAME_MAX] for part in _BETWEEN.split(asked) if part]
    named: list[int] = []
    for part in parts[:WALLET_ASKED]:
        found = _named(part, names)
        if not found:
            lines.append(f"Guild Wars 2 has no currency called {part!r}.")
        named += [cid for cid in found if cid not in named]
    if len(parts) > WALLET_ASKED:
        lines.append(f"Only the first {WALLET_ASKED} names asked about were looked up: ask again for the rest.")
    lines += [line(cid) for cid in named]
    held_ids = sorted((cid for cid, value in amounts.items() if value and cid not in named),
                      key=lambda cid: (names.get(cid, ("", 1 << 20))[1], cid))
    if not held_ids and not named:
        return "Your wallet is empty."
    if held_ids:
        lines.append("Also in your wallet:" if named else "Your wallet, in the game's order:")
        lines += [line(cid) for cid in held_ids[:WALLET_SHOWN]]
        if len(held_ids) > WALLET_SHOWN:
            lines.append(_MORE.format(len(held_ids) - WALLET_SHOWN))
    return "\n".join(lines)


def _make_wallet(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_wallet(config: RunnableConfig, currency: str = "") -> str:
        """What is in the person's own Guild Wars 2 wallet: coin, karma, laurels and the rest.

        Args:
            config: The RunnableConfig.
            currency: The currency or currencies asked about, by name, such as "Karma" or "laurels, badges of honor"; leave it empty for the main ones.
        """
        return _answer(user_id, config, "gw2_wallet", ("wallet",), lambda key, taken, _: _wallet(key, currency, taken))

    return gw2_wallet


WALLET_LINE = "The person's own Guild Wars 2 wallet: coin, karma, laurels and other currencies."


# ── gw2_account ──────────────────────────────────────────────────────────────

def _tidy(text, limit: int = _NAME_MAX) -> str:
    """ArenaNet's (or the account's) words, on one line and cut to `limit`:
    they end up in the model's input."""
    return " ".join(text.split())[:limit] if isinstance(text, str) else ""


def _whole(value) -> int | None:
    """`value` if it is a whole number (not a bool), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _hours(seconds) -> str:
    seconds = _whole(seconds)
    if seconds is None or seconds < 0:
        return ""
    hours = seconds // 3600
    return f"{hours:,} hour{'' if hours == 1 else 's'}"


def _word(token) -> str:
    """An enum of ArenaNet's (Necromancer, PvE): letters and digits only, so
    nothing else of theirs reaches the model."""
    return re.sub(r"[^A-Za-z0-9]", "", token)[:40] if isinstance(token, str) else ""


def _spaced(token) -> str:
    """One run together (HeartOfThorns, WeaponA1), as words."""
    return re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", _word(token))


# The cap on achievement points from dailies, and from the monthlies before
# they were retired, together (wiki: Daily (achievements)).
AP_CAP = 15000

_ACCESS = {"GuildWars2": "the core game", "PlayForFree": "the free game",
           "HeartOfThorns": "Heart of Thorns", "PathOfFire": "Path of Fire",
           "EndOfDragons": "End of Dragons", "SecretsOfTheObscure": "Secrets of the Obscure",
           "JanthirWilds": "Janthir Wilds", "VisionsOfEternity": "Visions of Eternity"}
_WVW_REGIONS = {"1": "North America", "2": "Europe"}


def _matchup(team: int) -> str:
    """The colour `team` fights as in this week's WvW matchup. Public, and
    extra: if ArenaNet cannot say, the line is left out."""
    try:
        match = gw2_client.get("/v2/wvw/matches/overview", params={"world": team}).data
    except gw2_client.NotFound:
        return "WvW: your team is not in a match just now."
    except (gw2_client.GW2Error, httpx.HTTPError):
        return ""
    if not isinstance(match, dict):
        return ""
    worlds = match.get("worlds") if isinstance(match.get("worlds"), dict) else {}
    every = match.get("all_worlds") if isinstance(match.get("all_worlds"), dict) else {}
    colour = next((c for c in ("red", "green", "blue")
                   if worlds.get(c) == team or (isinstance(every.get(c), list) and team in every[c])), None)
    if colour is None:
        return ""
    where = re.fullmatch(r"([12])-(\d{1,2})", match.get("id") if isinstance(match.get("id"), str) else "")
    tier = f" in {_WVW_REGIONS[where[1]]} tier {where[2]}" if where else ""
    return f"WvW: your team is {colour.capitalize()}{tier} this week."


def _summary(key: str, taken) -> str:
    data = gw2_client.get("/v2/account", key=key).data
    taken()
    account = data if isinstance(data, dict) else {}
    lines = []
    if _tidy(account.get("name")):
        lines.append(f"Account: {_tidy(account.get('name'), 64)}")
    made = account.get("created") if isinstance(account.get("created"), str) else ""
    age = [bit for bit in (f"made {made[:10]}" if re.match(r"\d{4}-\d\d-\d\d", made) else "",
                           f"{_hours(account.get('age'))} played" if _hours(account.get("age")) else "") if bit]
    if age:
        lines.append("Age: " + ", ".join(age))
    access = account.get("access") if isinstance(account.get("access"), list) else []
    owned = [_ACCESS.get(a) or _spaced(a) for a in access if isinstance(a, str)]
    if any(owned):
        lines.append("Has: " + ", ".join(o for o in owned if o))
    if isinstance(account.get("commander"), bool):
        lines.append(f"Commander tag: {'yes' if account['commander'] else 'no'}")
    if isinstance(account.get("guilds"), list):
        lines.append(f"Guilds: {len(account['guilds'])}")
    wvw = account.get("wvw") if isinstance(account.get("wvw"), dict) else {}
    if "daily_ap" not in account:
        lines.append("Fractal level, WvW rank and daily achievement points need the progression permission, "
                     "which your key lacks.")
    else:
        if _whole(account.get("fractal_level")) is not None:
            lines.append(f"Fractal level: {account['fractal_level']}")
        if _whole(wvw.get("rank")) is not None:
            lines.append(f"WvW rank: {wvw['rank']:,}")
        earned = [_whole(account.get(k)) for k in ("daily_ap", "monthly_ap")]
        if earned[0] is not None:
            total = earned[0] + (earned[1] or 0)
            left = max(0, AP_CAP - total)
            lines.append(f"Daily achievement points: {total:,} of the {AP_CAP:,} cap earned, "
                         + (f"{left:,} left." if left else "so dailies give no more."))
    team = _whole(wvw.get("team_id"))
    if team is not None:
        lines.append(_matchup(team) if team > 0 else "WvW: no team just now.")
    return "\n".join(line for line in lines if line) or "ArenaNet sent nothing about your account."


CHARACTERS_SHOWN = 20


def _characters(key: str, taken) -> str:
    data = gw2_client.get("/v2/characters", key=key, params={"ids": "all"}).data
    taken()
    found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
    if not found:
        return "You have no characters."
    found.sort(key=lambda c: -(_whole(c.get("age")) or 0))
    lines = [f"Your {len(found)} character{'s' if len(found) != 1 else ''}, most played first:"]
    for c in found[:CHARACTERS_SHOWN]:
        level = _whole(c.get("level"))
        # Given, so the model need not guess a pronoun (it did, live).
        gender = c.get("gender").lower() if c.get("gender") in ("Male", "Female") else ""
        what = " ".join(bit for bit in (f"level {level}" if level is not None else "", gender,
                                         _word(c.get("race")), _word(c.get("profession"))) if bit)
        played = _hours(c.get("age"))
        lines.append(f"- {_tidy(c['name'], 40)}: {what or 'a character'}" + (f", {played} played" if played else ""))
    if len(found) > CHARACTERS_SHOWN:
        lines.append(f"…and {len(found) - CHARACTERS_SHOWN} more.")
    return "\n".join(lines)


# What a character wears now, as against what waits in another equipment tab.
_WORN = frozenset({"Equipped", "EquippedFromLegendaryArmory"})
_SLOTS = {"WeaponA1": "Weapon set 1, main hand", "WeaponA2": "Weapon set 1, off hand",
          "WeaponB1": "Weapon set 2, main hand", "WeaponB2": "Weapon set 2, off hand",
          "Helm": "Head", "Shoulders": "Shoulders", "Coat": "Chest", "Gloves": "Hands",
          "Leggings": "Legs", "Boots": "Feet", "Backpack": "Back", "Accessory1": "Accessory 1",
          "Accessory2": "Accessory 2", "Amulet": "Amulet", "Ring1": "Ring 1", "Ring2": "Ring 2",
          "Relic": "Relic", "HelmAquatic": "Aquatic head", "WeaponAquaticA": "Underwater weapon 1",
          "WeaponAquaticB": "Underwater weapon 2", "Sickle": "Harvesting sickle", "Axe": "Logging axe",
          "Pick": "Mining pick", "FishingRod": "Fishing rod", "FishingBait": "Fishing bait",
          "FishingLure": "Fishing lure", "PowerCore": "Jade bot core", "SensoryArray": "Jade bot sensory array",
          "ServiceChip": "Jade bot service chip"}
_SLOT_ORDER = {slot: i for i, slot in enumerate(_SLOTS)}


def _which_character(key: str, asked: str, taken) -> tuple[str | None, str]:
    """(the name of the character `asked` means, "") or (None, what to say)."""
    data = gw2_client.get("/v2/characters", key=key).data
    taken()
    names = [n for n in data if _tidy(n)] if isinstance(data, list) else []
    if not names:
        return None, "You have no characters."
    yours = "Yours are: " + ", ".join(_tidy(n, 40) for n in names[:CHARACTERS_SHOWN]) + (
        f", and {len(names) - CHARACTERS_SHOWN} more." if len(names) > CHARACTERS_SHOWN else ".")
    if not asked:
        return None, f"Which character? {yours}"
    want = asked.casefold()
    found = [n for n in names if _tidy(n).casefold() == want] or [n for n in names if want in _tidy(n).casefold()]
    if len(found) == 1:
        return found[0], ""
    if found:
        return None, "Which of these? " + ", ".join(_tidy(n, 40) for n in found[:CHARACTERS_SHOWN]) + "."
    return None, f"You have no character called {asked!r}. {yours}"


def _names_of(path: str, ids) -> dict[int, str]:
    """The public names of `ids` at `path` (/v2/items, /v2/itemstats)."""
    found = {}
    for entry in gw2_client.get_many(path, sorted(ids)) if ids else ():
        if isinstance(entry, dict) and _whole(entry.get("id")) is not None and _tidy(entry.get("name")):
            found[entry["id"]] = _tidy(entry["name"])
    return found


def _equipment(key: str, character: str, taken) -> str:
    name, said = _which_character(key, _tidy(character, 40), taken)
    if name is None:
        return said
    data = gw2_client.get(f"/v2/characters/{gw2_client.quote_segment(name)}/equipment", key=key).data
    entries = data.get("equipment") if isinstance(data, dict) else None
    worn = [e for e in entries if isinstance(e, dict) and e.get("location") in _WORN
            and isinstance(e.get("slot"), str) and _whole(e.get("id")) is not None] if isinstance(entries, list) else []
    shown = _tidy(name, 40)
    if not worn:
        return f"{shown} wears nothing ArenaNet lists."

    def upgrades(entry) -> list[int]:
        return [u for u in entry.get("upgrades") or () if _whole(u) is not None] \
            if isinstance(entry.get("upgrades"), list) else []

    def stat(entry) -> int | None:
        return _whole(entry["stats"].get("id")) if isinstance(entry.get("stats"), dict) else None

    items = _names_of("/v2/items", {e["id"] for e in worn} | {u for e in worn for u in upgrades(e)})
    stats = _names_of("/v2/itemstats", {stat(e) for e in worn} - {None})
    worn.sort(key=lambda e: (_SLOT_ORDER.get(e["slot"], len(_SLOT_ORDER)), e["slot"]))
    lines = [f"What {shown} wears now:"]
    for e in worn:
        line = f"{_SLOTS.get(e['slot']) or _spaced(e['slot'])}: {items.get(e['id'], 'an item ArenaNet does not name')}"
        if stats.get(stat(e)):
            line += f" ({stats[stat(e)]})"
        named = [items[u] for u in upgrades(e) if u in items]
        if named:
            line += " with " + ", ".join(named)
        infusions = len(e["infusions"]) if isinstance(e.get("infusions"), list) else 0
        if infusions:
            line += f", {infusions} infusion{'s' if infusions != 1 else ''}"
        lines.append(line)
    return "\n".join(lines)


# Categories of dailies that are still public, today's and tomorrow's
# (plans/15, § API facts). Festival ones are listed all year, so only these.
DAILY_CATEGORIES = (88, 321, 475)
# (the UTC day, kept until (monotonic) or None for the whole day, the lines)
_DAILIES: tuple[str, float | None, list[str]] | None = None
_DAILIES_LOCK = threading.Lock()
# An answer is kept the whole UTC day only when it names every daily, and
# not in the first minutes after ArenaNet's reset at 00:00 UTC (a clock a
# little ahead, or an answer that lags it); any other, a few minutes.
DAILIES_SETTLE_S = 600
DAILIES_RETRY_S = 300
VAULT_LISTED = 12   # objectives listed in a daily or weekly part


def _utc_now() -> datetime:
    """Now in UTC: ArenaNet's dailies change at 00:00."""
    return datetime.now(timezone.utc)


def _category_dailies() -> list[str]:
    """Today's and tomorrow's dailies of DAILY_CATEGORIES: public, and asked
    for once a UTC day when the answer is whole."""
    global _DAILIES
    now = _utc_now()
    today = now.date().isoformat()
    with _DAILIES_LOCK:
        if _DAILIES is not None and _DAILIES[0] == today and (_DAILIES[1] is None or time.monotonic() < _DAILIES[1]):
            return _DAILIES[2]
    data = gw2_client.get("/v2/achievements/categories",
                          params={"ids": ",".join(map(str, DAILY_CATEGORIES))}).data
    by_id = {c["id"]: c for c in data if isinstance(c, dict) and _whole(c.get("id")) in DAILY_CATEGORIES} \
        if isinstance(data, list) else {}

    def ids(listed) -> list[int]:
        return [a.get("id") if isinstance(a, dict) else a for a in listed or ()
                if _whole(a.get("id") if isinstance(a, dict) else a) is not None] if isinstance(listed, list) else []

    wanted = {i for c in by_id.values() for day in ("achievements", "tomorrow") for i in ids(c.get(day))}
    names = _names_of("/v2/achievements", wanted)
    lines = []
    for day, when in (("achievements", "today"), ("tomorrow", "tomorrow")):
        for cid in DAILY_CATEGORIES:
            c = by_id.get(cid)
            listed = [names[i] for i in ids(c.get(day)) if i in names] if c else []
            if listed:
                lines.append(f"{_tidy(c.get('name')) or 'Dailies'}, {when}: " + "; ".join(listed))
    settled = now - now.replace(hour=0, minute=0, second=0, microsecond=0) >= timedelta(seconds=DAILIES_SETTLE_S)
    whole_day = bool(lines) and wanted <= names.keys() and settled
    with _DAILIES_LOCK:
        _DAILIES = (today, None if whole_day else time.monotonic() + DAILIES_RETRY_S, lines)
    return lines


def _public_dailies() -> str:
    """The public dailies, an extra: if ArenaNet cannot list them, a line
    says so and the rest of the answer stands."""
    try:
        lines = _category_dailies()
    except (gw2_client.GW2Error, httpx.HTTPError):
        return "ArenaNet could not list the public dailies just now."
    return "\n".join(["Today's and tomorrow's public dailies:", *lines]) if lines \
        else "ArenaNet lists no public dailies just now."


def _done(objective: dict) -> bool:
    now, needed = _whole(objective.get("progress_current")), _whole(objective.get("progress_complete"))
    return now is not None and needed is not None and now >= needed


def _vault(key: str, taken) -> str:
    lines = ["The Wizard's Vault, as of your last login (up to an hour old):"]
    for period in ("daily", "weekly", "special"):
        data = gw2_client.get(f"/v2/account/wizardsvault/{period}", key=key).data
        taken()
        part = data if isinstance(data, dict) else {}
        objectives = [o for o in part.get("objectives") or () if isinstance(o, dict) and _tidy(o.get("title"))] \
            if isinstance(part.get("objectives"), list) else []
        finished = sum(1 for o in objectives if _done(o))
        if period == "special":
            claimed = sum(1 for o in objectives if o.get("claimed") is True)
            lines.append(f"Special: {finished} of {len(objectives)} done, {claimed} claimed.")
            continue
        now, needed = _whole(part.get("meta_progress_current")), _whole(part.get("meta_progress_complete"))
        head = f"{period.capitalize()}: {finished} of {len(objectives)} done"
        if now is not None and needed is not None:
            # Read live as "reward slots" when it said "N of M toward its
            # reward": the reward is one, and M objectives earn it. "Counted",
            # not "done": whether ArenaNet counts an objective when it is done
            # or when it is claimed is unknown, and the two counts may differ.
            reward = "claimed" if part.get("meta_reward_claimed") is True else "not claimed yet"
            head += f". The {period} reward needs {needed} objectives, {min(now, needed)} counted so far: {reward}"
        lines.append(head + ".")
        for o in objectives[:VAULT_LISTED]:
            track = _word(o.get("track"))
            state = "claimed" if o.get("claimed") is True else "done" if _done(o) else \
                f"{_whole(o.get('progress_current')) or 0:,} of {_whole(o.get('progress_complete')) or 0:,}"
            lines.append(f"- {_tidy(o['title'], 80)}" + (f" ({track})" if track else "") + f": {state}")
    return "\n".join([*lines, _public_dailies()])


_MASTERIES: tuple[float, dict] | None = None
_MASTERIES_LOCK = threading.Lock()
TRACKS_LISTED = 12


def _masteries() -> dict[int, tuple[str, int, int]]:
    """Every mastery track's (name, levels, order), by id: public, and asked
    for at most once a day."""
    global _MASTERIES
    with _MASTERIES_LOCK:
        if _MASTERIES is not None and time.monotonic() - _MASTERIES[0] < _NAMES_TTL_S:
            return _MASTERIES[1]
    data = gw2_client.get("/v2/masteries", params={"ids": "all"}).data
    found = {}
    for m in data if isinstance(data, list) else ():
        if isinstance(m, dict) and _whole(m.get("id")) is not None and _tidy(m.get("name")) \
                and isinstance(m.get("levels"), list) and m["levels"]:
            found[m["id"]] = (_tidy(m["name"]), len(m["levels"]), _whole(m.get("order")) or 0)
    if not found:
        raise gw2_client.Unavailable()
    with _MASTERIES_LOCK:
        _MASTERIES = (time.monotonic(), found)
    return found


def _progress(key: str, taken) -> str:
    points = gw2_client.get("/v2/account/mastery/points", key=key).data
    taken()
    held = gw2_client.get("/v2/account/masteries", key=key).data
    tracks = _masteries()
    lines = ["Mastery points, by region:"]
    totals = points.get("totals") if isinstance(points, dict) else None
    for t in totals if isinstance(totals, list) else ():
        earned, spent = (_whole(t.get(k)) for k in ("earned", "spent")) if isinstance(t, dict) else (None, None)
        if earned is None or spent is None or not _tidy(t.get("region")):
            continue
        lines.append(f"- {_tidy(t['region'])}: {earned:,} earned, {spent:,} spent"
                     + (f", {earned - spent:,} to spend" if earned > spent else ""))
    if len(lines) == 1:
        lines = ["ArenaNet lists no mastery points for you."]
    # ArenaNet's level is the last one trained, counted from 0.
    trained = {h["id"]: h["level"] + 1 for h in held if isinstance(h, dict) and h.get("id") in tracks
               and _whole(h.get("level")) is not None and h["level"] >= 0} if isinstance(held, list) else {}
    complete = [t for t, n in trained.items() if n >= tracks[t][1]]
    under_way = sorted((t for t, n in trained.items() if n < tracks[t][1]), key=lambda t: (tracks[t][2], t))
    lines.append(f"Mastery tracks: {len(complete)} complete, {len(under_way)} under way, "
                 f"{len(tracks) - len(trained)} not started.")
    lines += [f"- {tracks[t][0]}: {trained[t]} of {tracks[t][1]} levels" for t in under_way[:TRACKS_LISTED]]
    if len(under_way) > TRACKS_LISTED:
        lines.append(f"…and {len(under_way) - TRACKS_LISTED} more under way.")
    return "\n".join(lines)


# kind: (the account's list, the game's whole list, permissions besides
# unlocks, what they are called)
UNLOCKS = {
    "dyes": ("/v2/account/dyes", "/v2/colors", (), "Dyes"),
    "skins": ("/v2/account/skins", "/v2/skins", (), "Skins"),
    "minis": ("/v2/account/minis", "/v2/minis", (), "Miniatures"),
    "gliders": ("/v2/account/gliders", "/v2/gliders", (), "Glider skins"),
    "mailcarriers": ("/v2/account/mailcarriers", "/v2/mailcarriers", (), "Mail carriers"),
    "finishers": ("/v2/account/finishers", "/v2/finishers", (), "Finishers"),
    "outfits": ("/v2/account/outfits", "/v2/outfits", (), "Outfits"),
    "recipes": ("/v2/account/recipes", "/v2/recipes", (), "Recipes"),
    "titles": ("/v2/account/titles", "/v2/titles", (), "Titles"),
    "nodes": ("/v2/account/home/nodes", "/v2/home/nodes", ("progression",), "Home instance nodes"),
    "cats": ("/v2/account/home/cats", "/v2/home/cats", ("progression",), "Home instance cats"),
}
_TOTALS: dict[str, tuple[float, int]] = {}
_TOTALS_LOCK = threading.Lock()


def _total(path: str) -> int | None:
    """How many the game has at `path`, from X-Result-Total: public, and
    asked for at most once a day. An extra: if ArenaNet cannot say, None
    (the count is shown alone), and it is asked again next time."""
    with _TOTALS_LOCK:
        kept = _TOTALS.get(path)
        if kept is not None and time.monotonic() - kept[0] < _NAMES_TTL_S:
            return kept[1]
    try:
        total = gw2_client.total(path)
    except (gw2_client.GW2Error, httpx.HTTPError):
        return None
    if total is not None:
        with _TOTALS_LOCK:
            _TOTALS[path] = (time.monotonic(), total)
    return total


def _unlocks(key: str, kind: str | None, granted: frozenset, taken) -> str:
    kinds = [kind] if kind in UNLOCKS else list(UNLOCKS)
    lines, lacking = [], []
    for k in kinds:
        mine, everyone, besides, called = UNLOCKS[k]
        if any(scope not in granted for scope in besides):
            lacking.append(called.lower())
            continue
        held = gw2_client.get(mine, key=key).data
        taken()
        have = len(held) if isinstance(held, list) else 0
        total = _total(everyone)
        lines.append(f"{called}: {have:,}" + (f" of {total:,}" if total else ""))
    if lacking:
        lines.append(f"{' and '.join(lacking).capitalize()} need the progression permission, which your key lacks.")
    return "\n".join(lines)


_SECTIONS = {  # what: the permissions it needs
    "summary": ("account",),
    "characters": ("characters",),
    "equipment": ("builds", "characters", "inventories"),
    "vault": ("progression",),
    "progress": ("progression",),
    "unlocks": ("unlocks",),
}
_KINDS = Literal["dyes", "skins", "minis", "gliders", "mailcarriers", "finishers", "outfits", "recipes", "titles",
                 "nodes", "cats"]


def _make_account(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_account(config: RunnableConfig,
                    what: Literal["summary", "characters", "equipment", "vault", "progress", "unlocks"],
                    character: str = "", kind: _KINDS | None = None) -> str:
        """The person's own Guild Wars 2 account, one part at a time.

        Args:
            config: The RunnableConfig.
            what: "summary" (expansions, hours, fractal level, WvW, daily achievement points), "characters", "equipment" (what one character wears), "vault" (the Wizard's Vault, and today's and tomorrow's daily fractals, End of Dragons dailies and raid bounties, from ArenaNet itself: ask this, not the web, for them), "progress" (masteries) or "unlocks" (how much of a collection).
            character: For "equipment": the character's name.
            kind: For "unlocks": the collection asked about, such as "skins" for skins; leave it out only to count every collection.
        """
        needs = _SECTIONS[what]
        if what == "unlocks" and kind in UNLOCKS:
            needs = needs + UNLOCKS[kind][2]

        def work(key, taken, granted):
            if what == "summary":
                return _summary(key, taken)
            if what == "characters":
                return _characters(key, taken)
            if what == "equipment":
                return _equipment(key, character, taken)
            if what == "vault":
                return _vault(key, taken)
            if what == "progress":
                return _progress(key, taken)
            return _unlocks(key, kind, granted, taken)

        return _answer(user_id, config, "gw2_account", needs, work,
                       public=_public_dailies if what == "vault" else None)

    return gw2_account


ACCOUNT_LINE = ("The person's own Guild Wars 2 account: a summary, characters and what one wears, the "
                "Wizard's Vault and the daily fractals, End of Dragons dailies and raid bounties, masteries, "
                "and unlocked collections.")


def make_gw2_tools(user_id: str, permissions) -> dict[str, tuple[BaseTool, str]]:
    """The tools a person with a usable key is offered, each only with the
    permissions it needs. `user_id` is resolved, as the executor's is."""
    granted = frozenset(permissions)
    # Every usable key has account (gw2_store.register); each part of
    # gw2_account names any other permission it lacks when asked.
    tools: dict[str, tuple[BaseTool, str]] = {"gw2_account": (_make_account(user_id), ACCOUNT_LINE)}
    if "wallet" in granted:
        tools["gw2_wallet"] = (_make_wallet(user_id), WALLET_LINE)
    return tools
