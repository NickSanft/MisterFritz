"""Guild Wars 2's tools, and who is offered them (plans/15-guild-wars-2.md, G5
and G6; plans/16, L2 to L5).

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
- **What the model is told** is a summary made here, at most MAX_CHARS
  (a legendary's plan, LEGENDARY_MAX_CHARS).
  ArenaNet's refusals are in fixed words (gw2_client), with a missing
  permission named. How long a call took goes to the log, never to METRICS'
  tool latencies, which /health shows anyone on Discord.
- **Items by name** (G6) come from gw2_items' index, which a call starts
  building when it is due. gw2_prices sends no key, so it neither claims
  nor opens one (_public). gw2_find_item asks each place only with the
  permissions it needs and names the others; a name the index lacks sends
  nothing.
- **Legendaries** (plans/16-gw2-legendary-planner.md, L2 to L4): gw2_legendary
  finds the name in the recipe data (gw2_forge) and builds its tree
  (gw2_legendary) before the key is claimed, so a name it can't plan sends
  no key (a name of six pieces or more may ask ArenaNet's public item
  details, for the armor sets). Then what the account holds (_holdings,
  gw2_find_item's places), its wallet, and the recipes it knows when one
  has to be learned, are netted against the tree. A legendary armory copy
  is never an ingredient.
  The legendary collections (public, kept a day) that lead to a part still
  short are listed with the account's progress (the progression
  permission): done is never held. An armor set, a name and a weight, is
  found from ArenaNet's item details (public, kept a day): its six pieces
  make one tree, so a material counts once. What is still to get is priced
  at the trading post's lowest listings, as an estimate that names what
  it doesn't sell.
- **A saved goal** (L5): gw2_goal keeps a legendary or set gw2_legendary
  can plan, by its whole name (gw2_store.set_goal), for somebody
  gw2_legendary serves; gw2_legendary with no name answers for it. Neither
  sends a key for it.
- **Achievements** (plans/21-gw2-achievements.md, A2): gw2_achievements
  finds a name, a category or a group in the achievement index
  (gw2_achievements) before the key is claimed, so a name it lacks sends
  nothing, and asks the account's progress as one whole list. One
  achievement's progress and a collection's steps still to do; a
  category's or group's done, started and points; the nearest to done; or
  the points in all, as the API counts them.
- **Today and this week** (A3): gw2_account's `today` part reads what the
  account has done since the daily reset (world bosses, hero's choice
  chests, time-gated crafts, dungeon paths) and the weekly one (raid
  bosses), and what it bought from the Wizard's Vault shop this season,
  each place apart, beside the public lists of what there is (asked once a
  day), and says when each reset comes in local time.
- **The trading post** (A5): gw2_trading_post reads the open buy orders
  and sell listings, what was bought and sold in the last 90 days (ArenaNet
  keeps no more), read page by page up to a cap that is said, and the
  delivery box. It needs the key's tradingpost permission, and is never
  shared: spending is private.
"""
from __future__ import annotations

import bisect
import collections
import dataclasses
import itertools
import logging
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal, NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BeforeValidator
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

import fritz_utils
import gw2_achievements
import gw2_client
import gw2_forge
import gw2_items
import gw2_legendary
import gw2_stats
import gw2_store
from gw2_ledgers import Ledger, Part, Step

logger = logging.getLogger(__name__)

# Surfaces that know who is asking, as ask_stuff's callers name them.
SURFACES = frozenset({"discord", "telegram", "desk", "scheduler"})
# The web chat, whose name is typed: only with GW2_WEB_ENABLED.
WEB = "web"

# Every tool this module makes.
NAMES = frozenset({"gw2_account", "gw2_wallet", "gw2_prices", "gw2_find_item", "gw2_legendary", "gw2_goal",
                   "gw2_achievements", "gw2_trading_post", "gw2_stats"})

# The most a tool tells the model, in characters.
MAX_CHARS = 3000
# A legendary's plan, for the model and /gw2 legendary alike (Discord takes it
# in several messages): planned from nothing, 35 of the data's 198 ran past
# MAX_CHARS, the longest to about 5,300 before its prices and collections.
# As much as a mail or a page gives the model (google_mcp, SCRAPE_MAX_CHARS).
LEGENDARY_MAX_CHARS = 8000
_CUT = "\n…and more, cut short."

# Said when a call finds no key it may use: forgotten, replaced or rejected
# since the agent was built.
NO_KEY = ("There is no usable Guild Wars 2 key of yours here now. /gw2 status on Discord, or "
          "python gw2_store.py status <your identity> on my host, says why.")
# Said while ArenaNet refuses the key, between tries.
NOT_TAKEN = ("ArenaNet isn't accepting your key just now. I shall try it again later; if you "
             "deleted it, register a new one.")
# Said once, by the call whose refusal makes a day of them.
REJECTED_NOW = ("ArenaNet has refused your key for a day now, so I have stopped using it. Asking "
                "for its status (/gw2 status on Discord, or python gw2_store.py status <your "
                "identity> on my host) puts it to ArenaNet again; or make a new key at "
                "account.arena.net/applications and register that.")


def no_answer(said: str) -> bool:
    """Whether all `said` tells is why there is none: the key can't be used,
    a list it needs isn't there, or no legendary was named."""
    return (not said or said.endswith(gw2_client.NEEDS_NEW_KEY)
            or said in (NO_KEY, NOT_TAKEN, REJECTED_NOW, NO_GOAL, INDEX_BUILDING, FORGE_BROKEN, ACHIEVEMENTS_BUILDING,
                        ACHIEVEMENTS_UNREAD))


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


def perhaps_in_this_turn(config) -> bool:
    """Whether what this turn is a reply to may be an answer of one, for all
    that can be told (turn_flags.gw2_perhaps). Nothing is remembered of it
    then, nor noted. The other tools are as ever: most such messages aren't."""
    return getattr(_flags(config), "gw2_perhaps", False) is True


def _capped(text: str, most: int | None = None) -> str:
    """`text` in `most` characters (MAX_CHARS): cut, when too long, after its
    last whole line or "; "-joined part that fits, never part way through
    one, which could show a name or a number cut short as if whole (as
    _fitted)."""
    most = MAX_CHARS if most is None else most
    if len(text) <= most:
        return text
    keep = most - len(_CUT)
    at = max(text.rfind("\n", 0, keep + 1), text.rfind("; ", 0, keep + 1))
    return (text[:at] if at > 0 else text[:keep]).rstrip() + _CUT


def _answer(user_id: str, config, name: str, needs: tuple[str, ...], work, *, public=None, first=None,
            most: int | None = None) -> str:
    """One call of a tool: the turn marked, the row read again, the
    permissions `needs` checked, then `work(key, taken, granted)`, whose
    summary is returned. `work` calls taken() once ArenaNet answers a keyed
    request; `granted` is the key's permissions. With `needs` missing, a
    `public()` part, if any, follows the sentence naming them, and the key
    is not sent. `first()`, if any, runs before the key is claimed: what it
    returns, unless None, is the answer, and the key is not sent (an item
    nobody has heard of, say). What it says is cut to `most` characters
    (MAX_CHARS).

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
        return said if public is None else _capped(f"{said}\n{public()}", most)
    if first is not None:
        said = first()
        if said is not None:
            return _capped(said, most)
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
    return _capped(said, most)


def _public(user_id: str, config, name: str, work) -> str:
    """One call of a tool that sends no key (gw2_prices): the turn marked
    and the row read again, as for any, then `work()`. The key is neither
    claimed nor opened, so ArenaNet's refusals of it play no part."""
    flags = _flags(config)
    if flags is not None:
        flags.gw2_ran = True
    if not gw2_store.usable(gw2_store.status(user_id)):
        return NO_KEY
    started = time.monotonic()
    try:
        said = work()
    finally:
        logger.info("gw2: %s ran in %.1f s", name, time.monotonic() - started)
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
    """Copper in words: 12 gold, 34 silver, 56 copper, with no part that is
    none. Not as the game shows it, 12g 34s 56c: Gemma 4 read "about 6,683g
    90s 93c" as 66,839,093 gold (plan 18, M9's live trial)."""
    gold, rest = divmod(copper, 10000)
    silver, copper = divmod(rest, 100)
    parts = [f"{n:,} {word}" for n, word in ((gold, "gold"), (silver, "silver"), (copper, "copper")) if n]
    return ", ".join(parts) or "0 copper"


# A sum of coin as coins() and the model write it: "4 gold, 10 silver",
# "12 gold and 34 silver", "4.1 gold", its coins largest first; and, in
# what a person says, as players write it: "35s", "4g 10s", "1.5k gold".
# Not an item named for its metal ("250 Gold Ore", "5 Silver Doubloons",
# "Copper-Fed", "Tier 3 Gold"), nor the 2 of Guild Wars 2 before "gold". An
# item's name is on the sum's own line: "90 copper" ends the wallet's line
# "Coin: 456 gold, 78 silver, 90 copper", whose next is "Karma: ..."
_COIN_VALUE = {"gold": 10000, "silver": 100, "copper": 1, "g": 10000, "s": 100, "c": 1}
_NOT_AN_ITEM = r"(?!-|(?-i:[^\S\n]+[A-Z][a-z])|[^\S\n]+(?:ore|ingots?|doubloons?|nuggets?|bars?|leaf|dust|plated)\b)"
# None begins inside a number, or a long row of them would be read again
# from each of its digits.
_A_NUMBER = r"(?<!tier )(?<!\d)(?<!\d,)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*"
_COIN_SUM = re.compile(_A_NUMBER + r"()(gold|silver|copper)s?\b" + _NOT_AN_ITEM, re.IGNORECASE)
_COIN_SHORT = re.compile(_A_NUMBER + r"(k\s*)?(gold|silver|copper|g|s|c)s?\b" + _NOT_AN_ITEM, re.IGNORECASE)
# No figure of the game's has more digits than this. A pasted number can: of
# thousands, Python reads none, and the turn failed.
_DIGITS_MOST = 15
_COIN_JOIN = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)?", re.IGNORECASE)
_THE_GAME_2 = re.compile(r"\bguild ?wars ?2\b|\bgw ?2\b", re.IGNORECASE)
# Words that make a sum a rough one: "about 2,300 gold" is to the hundred
# gold, either way, and "under 5 gold" to the gold.
_ROUGHLY = re.compile(r"\b(?:about|around|roughly|nearly|almost|approximately|over|under|above|below|less than|"
                      r"more than|close to|some|upwards of)\s+$", re.IGNORECASE)
# What the trading post leaves of a price: less its listing fee (5%), its
# exchange fee (10%), or both; worked out by a reply that speaks of them.
_AFTER_FEES = (0.95, 0.9, 0.85)
_FEES_SAID = re.compile(r"\b(?:fees?|tax(?:es)?|cut|keep|after)\b", re.IGNORECASE)


def coin_sums(text: str, shorthand: bool = False) -> list[tuple[str, int, float, bool]]:
    """The sums of coin in `text`: (as written, in copper, to how near,
    whether rough). "4 gold, 10 silver" is one, of 41,000 copper to the
    silver (100); "12 gold" one to the gold, "4.1 gold" to 10 silver;
    "10 silver, 4 gold" is two. With `shorthand`, players' too."""
    text = re.sub(r"[*_`]+", "", _THE_GAME_2.sub(" ", text or ""))
    runs: list[dict] = []
    for m in (_COIN_SHORT if shorthand else _COIN_SUM).finditer(text):
        unit = _COIN_VALUE[m.group(4).lower()]
        number = m.group(1).replace(",", "")
        if len(number) > _DIGITS_MOST or len(m.group(2) or "") > _DIGITS_MOST:
            continue
        near = unit / 10 ** (len(m.group(2) or ".") - 1)
        if m.group(3):
            unit, near = unit * 1000, near * 1000
        copper = round(float(number + (m.group(2) or "")) * unit)
        last = runs[-1] if runs else None
        if last and unit < last["unit"] and _COIN_JOIN.fullmatch(text, last["end"], m.start()):
            last.update(end=m.end(), copper=last["copper"] + copper, unit=unit, near=near, number=number,
                        places=m.group(2))
        else:
            runs.append({"start": m.start(), "end": m.end(), "copper": copper, "unit": unit, "near": near,
                         "number": number, "places": m.group(2),
                         "rough": bool(_ROUGHLY.search(text, max(0, m.start() - 40), m.start()))})
    for r in runs:
        if r["rough"] and not r["places"]:
            r["near"] *= 10 ** (len(r["number"]) - len(r["number"].rstrip("0")))
    return [(" ".join(text[r["start"]:r["end"]].split()), r["copper"], r["near"], r["rough"]) for r in runs]


# A figure: 1,234,567 or 4.5, not the 5 of "12,5" nor of "v.5".
_FIGURE = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _figures(text: str) -> list[float]:
    """The figures in `text`, in order, but for those too long to be one of
    the game's."""
    return [float(f.replace(",", "")) for f in _FIGURE.findall(text or "") if len(f) <= _DIGITS_MOST + 5]


# How people say a number, when they ask "what would a stack cost?".
_NUMBER_WORDS = {word: n for n, word in enumerate(("two", "three", "four", "five", "six", "seven", "eight", "nine",
                                                   "ten", "eleven", "twelve"), 2)}
_NUMBER_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100, "thousand": 1000,
                      "dozen": 12, "stack": 250, "stacks": 250})
_A_NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(_NUMBER_WORDS)})\b", re.IGNORECASE)
_IN_THOUSANDS = re.compile(r"\s?k\b", re.IGNORECASE)
ASKED_FIGURES = 3           # of the person's own, worked with: more, and any figure at all comes of them
_ASKED_READ = 500           # characters of their message read for them: what follows can be a file's
_LINE_FIGURES = 40          # on a line with more, none are worked with one another: a pasted row, not an answer


def _numbers_said(text: str) -> list[float]:
    """The numbers of 2 or more somebody writes, in order, "a stack", "five"
    and "50k" as well, but for those of a sum of coin."""
    text = _COIN_SHORT.sub(" ", _THE_GAME_2.sub(" ", text or ""))
    found = [(m.start(), n * (1000 if _IN_THOUSANDS.match(text, m.end()) else 1))
             for m in _FIGURE.finditer(text) for n in _figures(m.group(0))]
    found += [(m.start(), float(_NUMBER_WORDS[m.group(0).lower()])) for m in _A_NUMBER_WORD.finditer(text)]
    return [n for _, n in sorted(found) if n >= 2]


def _begun(asked: str) -> str:
    """The first _ASKED_READ characters of their message, to a whole word
    that isn't a number's ("63 go" of 63 gold)."""
    asked = asked or ""
    return asked if len(asked) <= _ASKED_READ else re.sub(r"(?:\d[\d,.]*\s*)?\S*\Z", "", asked[:_ASKED_READ])


def _asked_figures(asked: str) -> list[float]:
    """The first few numbers of the person's own words: "how far am I from
    fractal level 100?", "five at 300 gold"."""
    return _numbers_said(_begun(asked))[:ASKED_FIGURES]


def unshown(said: str, sources, asked: str = "") -> list[str]:
    """What `said` gives that none of `sources` does: each sum of coin
    unsourced_coin finds, then each other figure none of theirs is (its
    commas aside), in order, once each. The 2 of Guild Wars 2 is none."""
    made_up = unsourced_coin(said, sources, asked)
    theirs = {f.replace(",", "") for source in sources for f in _FIGURE.findall(source or "")}
    rest = _COIN_SUM.sub(" ", re.sub(r"[*_`]+", "", _THE_GAME_2.sub(" ", said or "")))
    for figure in _FIGURE.findall(rest):
        if figure.replace(",", "") not in theirs and figure not in made_up:
            made_up.append(figure)
    return made_up


# A count no tool gave (unsourced_counts) is one of at least this: a smaller
# one is as often his own count of what he was shown (the characters named,
# the lines of an answer).
COUNT_LEAST = 10
_A_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")
_A_SHARE = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:%|per ?cent\b)", re.IGNORECASE)


def unsourced_counts(said: str, sources, asked: str = "", answers=()) -> list[str]:
    """The counts `said` gives that none of `sources` does, in order, once
    each: figures of COUNT_LEAST or more, outside a sum of coin
    (unsourced_coin has those), a share ("15%") and a time of day, that no
    source gives (commas aside) nor is worked out:
      - on one of its lines, two of the line's figures added or one taken
        from another ("25 more" of "77 needed; 52 held");
      - from a figure of theirs, in what they `asked`, and one of the turn's
        tool `answers`: added, taken away or that many times ("13 to go", of
        "how far am I from fractal level 100?" and "Fractal level: 87");
      - as the sum of others `said` itself gives and a source has, two or
        a few one after the other ("71 in all: 39 in Tyria and 32 in Cantha").
    Never one line's figure less another's. The 2 of Guild Wars 2 is none.
    Told of 52 Mystic Clovers held of the 77 Wages of Stars takes, Gemma 4
    said 197 were still needed, "the difference between the 250 required
    and the 52 you currently hold" (the owner's checks, 20 December)."""
    theirs: set[float] = set()
    for source in sources:
        for line in (source or "").splitlines():
            figures = _figures(line)
            theirs.update(figures)
            if len(figures) <= _LINE_FIGURES:
                for a, b in itertools.combinations(figures, 2):
                    theirs.update((a + b, abs(a - b)))
    own = _asked_figures(asked)
    if own:
        wanted = {*own, *(a * b for a, b in itertools.combinations(own, 2))}
        theirs |= wanted
        for figure in {f for answer in answers for f in _figures(answer)}:
            theirs.update(figure * a for a in own)
            for a in wanted:
                theirs.update((a + figure, abs(a - figure)))
    rest = re.sub(r"[*_`]+", "", _THE_GAME_2.sub(" ", said or ""))
    rest = _A_TIME.sub(" ", _A_SHARE.sub(" ", _COIN_SUM.sub(" ", rest)))
    parts = [f for f in _figures(rest) if f in theirs][:_PARTS_MOST]
    in_all = {a + b for a, b in itertools.combinations(parts, 2)}
    in_all.update(sum(parts[i:j]) for i in range(len(parts)) for j in range(i + 3, len(parts) + 1))
    made_up: list[str] = []
    for figure in _FIGURE.findall(rest):
        if figure not in made_up and any(n >= COUNT_LEAST and n not in theirs and n not in in_all
                                         for n in _figures(figure)):
            made_up.append(figure)
    return made_up


# Figures of a reply that may be added up to another of it (unsourced_counts).
_PARTS_MOST = 12
# Sums of coin worked with (unsourced_coin), the latest shown first, and how
# few there are where any two may be: of twenty prices, some two make any sum.
_SUMS_MOST = 300
_SUMS_FEW = 4
_A_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


# What a line of a tool's answer is of: "- Glob of Ectoplasm: 1,480 in all".
_LINE_OF = re.compile(r"[\s*-]*([^\s:*-][^:\n]{1,80}):")


def _counts_of(line: str) -> list[int]:
    """The whole numbers from 2 to 100,000 of a line, but for a date's, a
    time's and those of its sums of coin; none of one with too many."""
    counts = _figures(_A_TIME.sub(" ", _A_DATE.sub(" ", _COIN_SHORT.sub(" ", line))))
    return [int(n) for n in counts if 2 <= n <= 100_000 and n == int(n)] if len(counts) <= _LINE_FIGURES else []


def _coin_by_line(sources) -> list[tuple[str, list[int], list[int]]]:
    """Each line of `sources` that has a sum of coin, the latest first: what
    it is of, its sums in copper, and the counts beside them (_counts_of),
    or on a line of the same thing with none ("Mystic Coin: 187 in all");
    no line after _SUMS_MOST sums."""
    lines, held = [], 0
    alike: dict[str, list[int]] = {}
    for source in sources:
        for line in (source or "").splitlines():
            of = _LINE_OF.match(line)
            if of and not _COIN_SHORT.search(line):
                alike.setdefault(of.group(1).casefold(), []).extend(_counts_of(line)[:_LINE_FIGURES])
    for source in reversed(list(sources)):
        for line in reversed((source or "").splitlines()):
            sums = [copper for _, copper, _, _ in coin_sums(line, shorthand=True)]
            if not sums:
                continue
            of = _LINE_OF.match(line)
            name = of.group(1).casefold() if of else ""
            lines.append((name, sums, [*_counts_of(line), *alike.get(name, ())[:_LINE_FIGURES]]))
            held += len(sums)
            if held >= _SUMS_MOST:
                return lines
    return lines


def unsourced_coin(said: str, sources, asked: str = "") -> list[str]:
    """The sums of coin `said` gives that none of `sources` does, nor is
    worked out from them, in order, once each. Worked out:
      - so many of one, by a count on its own line or another of the same
        item, in what they `asked`, or that `said` names and a source gives;
        or its share of one, by a count on its own line ("27 silver apiece",
        of "250 for 67 gold, 50 silver");
      - two added, or one taken from another: on one line, or where `said`
        or `asked` names one of them, or it is what their wallet holds, or
        there are few in all (_SUMS_FEW);
        and one `said` or `asked` names, taken from so many, by a count they
        `asked` ("266 gold short", of five at 300);
      - where `said` speaks of fees, any of those less the trading post's.
    By any count with any price, and any two prices, three made-up sums in
    four passed beside twenty listings. One rounded to its own last coin is
    given ("12 gold" for 12 gold, 34 silver; "13 gold" for 12 gold, 60
    silver), a rough one to its own roughness ("about 2,300 gold"), and
    the rest of the sum before it ("456 gold, along with 78 silver and 90
    copper"); "10 silver" for 4 gold, 10 silver is not (plans/21, the
    probe of Gemma 4)."""
    sums = coin_sums(said)
    if not sums:
        return []
    lines = _coin_by_line(sources)
    known = collections.Counter(copper for _, on_line, _ in lines for copper in on_line)
    purse = {copper for name, on_line, _ in lines if name == "coin" for copper in on_line}
    own = [int(n) for n in _asked_figures(asked) if n == int(n)]
    own += [a * b for a, b in itertools.combinations(own, 2)]          # "two stacks"
    shown = {n for source in sources for n in _numbers_said(source)}
    named = {int(n) for n in _numbers_said(said)[:_LINE_FIGURES] if n <= 100_000 and n == int(n) and n in shown}
    so_many = {k * n for k in known for n in own}
    worked: set[float] = {*known, *so_many, *(k * n for k in known for n in named)}
    for _, on_line, counts in lines:
        on_line = on_line[:_LINE_FIGURES]
        worked.update(k * n for k in on_line for n in counts)
        worked.update(k / n for k in on_line for n in counts)
        for a, b in itertools.combinations(on_line, 2):
            worked.update((a + b, abs(a - b)))

    def is_given(among: list, copper: int, near: float, rough: bool) -> bool:
        first = bisect.bisect_right(among, copper - (near if rough else near / 2))
        return first < len(among) and among[first] < copper + near

    spoken = [*sums, *coin_sums(_begun(asked), shorthand=True)]
    ones = list(known) if len(known) <= _SUMS_FEW else [
        k for k in known if k in purse or any(is_given([k], copper, near, rough) for _, copper, near, rough in spoken)]
    for a in ones:
        for b in known:
            if a != b or known[a] > 1:
                worked.update((a + b, abs(a - b)))
        worked.update(abs(total - a) for total in so_many)
    if _FEES_SAID.search(said or ""):
        worked |= {round(k * fee) for k in worked for fee in _AFTER_FEES}
    in_order = sorted(worked)

    def given(copper: int, near: float, rough: bool) -> bool:
        return is_given(in_order, copper, near, rough)
    made_up: list[str] = []
    for i, (written, copper, near, rough) in enumerate(sums):
        if (written not in made_up and not given(copper, near, rough)
                and not (i and given(sums[i - 1][1] + copper, near, rough))):
            made_up.append(written)
    return made_up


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
    "gold coins"), else a few whose name holds one of those, or else its
    words in any order ("skirmish tickets", "pristine relics")."""
    exact = _exactly(asked, names)
    if exact:
        return exact
    def first(holds) -> list[int]:
        return sorted((cid for cid, (name, _) in names.items() if holds(name)), key=lambda cid: names[cid][1])[:3]

    for form in _forms(asked):
        held = first(lambda name, form=form: form in name.casefold())
        if held:
            return held
    return first(lambda name: gw2_items.holds_words(asked, name))


def _wallet(key: str, currency: str, taken=lambda: None, ledger: Ledger | None = None) -> str:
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
            lines.append(f"I know of no Guild Wars 2 currency called {part!r}.")
        named += [cid for cid in found if cid not in named]
    if len(parts) > WALLET_ASKED:
        lines.append(f"Only the first {WALLET_ASKED} names asked about were looked up: ask again for the rest.")
    lines += [line(cid) for cid in named]
    held_ids = sorted((cid for cid, value in amounts.items() if value and cid not in named),
                      key=lambda cid: (names.get(cid, ("", 1 << 20))[1], cid))
    if not held_ids and not named:
        return "Your wallet is empty."
    if ledger is not None:
        ledger.title, ledger.seal, ledger.notes = "Wallet", "scales", lines[:len(lines) - len(named)]

        def rows(cids) -> tuple[tuple[str, str], ...]:
            return tuple((said, name) for name, said in (line(cid).rsplit(": ", 1) for cid in cids))
        ledger.parts += [Part("", lines=rows(named))] if named else []
        coin = [cid for cid in held_ids if cid == COIN]
        ledger.parts += [Part("", lines=(*rows(coin),))] if coin else []
        rest = [cid for cid in held_ids[:WALLET_SHOWN] if cid != COIN]
        more = len(held_ids) - WALLET_SHOWN
        if rest:
            ledger.parts.append(Part("", lines=(*rows(rest), *((("", _MORE.format(more)),) if more > 0 else ()))))
    if held_ids:
        lines.append("Also in your wallet:" if named else "Your wallet, in the game's order:")
        lines += [line(cid) for cid in held_ids[:WALLET_SHOWN]]
        if len(held_ids) > WALLET_SHOWN:
            lines.append(_MORE.format(len(held_ids) - WALLET_SHOWN))
    return "\n".join(lines)


def wallet(user_id: str, config, currency: str = "", *, called: str = "gw2_wallet",
           ledger: Ledger | None = None) -> str:
    """The wallet, for gw2_wallet and /gw2 wallet, whose card `ledger` is for."""
    return _answer(user_id, config, called, ("wallet",), lambda key, taken, _: _wallet(key, currency, taken, ledger))


def _make_wallet(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_wallet(config: RunnableConfig, currency: str = "") -> str:
        """What is in the person's own Guild Wars 2 wallet: coin, karma, laurels and the rest.

        Args:
            config: The RunnableConfig.
            currency: The currency or currencies asked about, by name, such as "Karma" or "laurels, badges of honor"; leave it empty for the main ones.
        """
        return wallet(user_id, config, currency)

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
# The luck consumed for the most magic find luck gives, LUCK_MF_MAX percent
# (wiki: Luck, and API:2/account/luck, which gives the luck consumed, not the
# magic find it comes to).
LUCK_CAP = 4_295_450
LUCK_MF_MAX = 300


def _luck(key: str) -> str:
    """The luck consumed (/v2/account/luck), against LUCK_CAP. An extra of
    the summary's: if ArenaNet can't show it, that is said, and the rest
    stands."""
    try:
        data = gw2_client.get("/v2/account/luck", key=key).data
    except (gw2_client.GW2Error, httpx.HTTPError):
        return "ArenaNet couldn't show your luck just now."
    if not isinstance(data, list):
        return "ArenaNet couldn't show your luck just now."
    luck = next((_whole(e.get("value")) for e in data if isinstance(e, dict) and e.get("id") == "luck"
                 and _whole(e.get("value")) is not None), 0)
    if luck <= 0:
        return "Luck: none consumed yet."
    if luck >= LUCK_CAP:
        return f"Luck: {luck:,} consumed, enough for the most magic find luck gives ({LUCK_MF_MAX}%)."
    return (f"Luck: {luck:,} consumed, of the {LUCK_CAP:,} for the most magic find luck gives "
            f"({LUCK_MF_MAX}%): {LUCK_CAP - luck:,} to go.")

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


def _summary(key: str, taken, granted: frozenset) -> str:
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
    if "progression" not in granted:
        lines.append("Fractal level, WvW rank, daily achievement points and luck need the progression "
                     "permission, which your key lacks.")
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
        lines.append(_luck(key) if "unlocks" in granted
                     else "Luck needs the unlocks permission as well, which your key lacks.")
    team = _whole(wvw.get("team_id"))
    if team is not None:
        lines.append(_matchup(team) if team > 0 else "WvW: no team just now.")
    return "\n".join(line for line in lines if line) or "ArenaNet sent nothing about your account."


CHARACTERS_SHOWN = 20
# Super Adventure Box's modes, easiest first.
_SAB_MODES = ("infantile", "normal", "tribulation")


def _who(c: dict) -> str:
    """A character's level, gender, race and profession, and hours played."""
    level = _whole(c.get("level"))
    # Given, so the model need not guess a pronoun (it did, live).
    gender = c.get("gender").lower() if c.get("gender") in ("Male", "Female") else ""
    what = " ".join(bit for bit in (f"level {level}" if level is not None else "", gender,
                                     _word(c.get("race")), _word(c.get("profession"))) if bit)
    played = _hours(c.get("age"))
    return (what or "a character") + (f", {played} played" if played else "")


def _crafts(c: dict) -> str | None:
    """A character's crafting disciplines and levels, the active ones first
    ("Artificer 500, Chef 400 (inactive)"); "" for none learned, None when
    ArenaNet gave no list."""
    entries = c.get("crafting")
    if not isinstance(entries, list):
        return None
    known = [(e.get("active") is True, e["rating"], e["discipline"]) for e in entries
             if isinstance(e, dict) and isinstance(e.get("discipline"), str)
             and re.fullmatch(r"[A-Z][a-z]{2,19}", e["discipline"]) and (_whole(e.get("rating")) or 0) > 0]
    known.sort(key=lambda k: (not k[0], -k[1], k[2]))
    return ", ".join(f"{name} {rating}" + ("" if active else " (inactive)") for active, rating, name in known)


def _hero_points(c: dict) -> int | None:
    """The hero points a character has spent, over its training (given
    with the builds permission); None when ArenaNet gave none."""
    trees = c.get("training")
    if not isinstance(trees, list):
        return None
    return sum(_whole(t.get("spent")) or 0 for t in trees if isinstance(t, dict))


def _sab_lines(key: str, name: str) -> list[str]:
    """One character's Super Adventure Box: the zones done, world by world
    and mode by mode, what it has unlocked and the songs it knows. If
    ArenaNet can't show it, that is said, and the rest stands."""
    try:
        data = gw2_client.get(f"/v2/characters/{gw2_client.quote_segment(name)}/sab", key=key).data
    except (gw2_client.GW2Error, httpx.HTTPError):
        return ["ArenaNet couldn't show its Super Adventure Box progress just now."]
    data = data if isinstance(data, dict) else {}
    done: dict[int, dict[str, set[int]]] = {}
    for z in data.get("zones") if isinstance(data.get("zones"), list) else ():
        if isinstance(z, dict) and z.get("mode") in _SAB_MODES and (_whole(z.get("world")) or 0) > 0 \
                and (_whole(z.get("zone")) or 0) > 0:
            done.setdefault(z["world"], {}).setdefault(z["mode"], set()).add(z["zone"])
    worlds = [f"World {w}: " + ", ".join(f"{_and([str(n) for n in sorted(done[w][m])])} on {m}"
                                         for m in _SAB_MODES if m in done[w]) for w in sorted(done)]
    found = {part: [_id_name(e["name"]) for e in data.get(part) if isinstance(e, dict)
                    and isinstance(e.get("name"), str) and _id_name(e["name"])]
             if isinstance(data.get(part), list) else [] for part in ("unlocks", "songs")}
    if not worlds and not found["unlocks"] and not found["songs"]:
        return ["Super Adventure Box: nothing done yet."]
    lines = ["Super Adventure Box, zones done: " + ("; ".join(worlds) if worlds else "none") + "."]
    if found["unlocks"]:
        lines.append("Unlocked there: " + ", ".join(found["unlocks"]) + ".")
    if found["songs"]:
        lines.append("Songs: " + ", ".join(found["songs"]) + ".")
    return lines


def _characters(key: str, taken, granted: frozenset = frozenset(), character: str = "",
                shared: bool = False, to_show: list[str] | None = None) -> str:
    """Every character, most played first, with its crafting and the hero
    points it has spent; with `character`, that one, and its Super
    Adventure Box progress. `shared`: a name that matches not one character
    is answered to the person alone (PrivateAnswer), as equip's is.
    `to_show`: see account()."""
    data = gw2_client.get("/v2/characters", key=key, params={"ids": "all"}).data
    taken()
    found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
    if not found:
        return "You have no characters."
    found.sort(key=lambda c: -(_whole(c.get("age")) or 0))
    asked = _tidy(character, 40)
    if asked:
        name, said = _pick([c["name"] for c in found], asked)
        if name is None:
            if shared:
                raise PrivateAnswer(said)
            return said
        c = next(c for c in found if c["name"] == name)
        crafts, points = _crafts(c), _hero_points(c)
        lines = [f"{_tidy(name, 40)}: {_who(c)}."]
        if crafts is not None:
            lines.append(f"Crafting: {crafts or 'none learned'}.")
        if points is not None:
            lines.append(f"Hero points spent: {points:,}.")
        lines += (_sab_lines(key, name) if "progression" in granted else
                  ["Super Adventure Box progress needs the progression permission, which your key lacks."])
    else:
        lines = [f"Your {len(found)} character{'s' if len(found) != 1 else ''}, most played first:"]
        for c in found[:CHARACTERS_SHOWN]:
            crafts, points = _crafts(c), _hero_points(c)
            lines.append(f"- {_tidy(c['name'], 40)}: {_who(c)}" + (f"; {points:,} hero points spent" if points
                                                                   is not None else "")
                         + (f"; crafts {crafts}" if crafts else ""))
        if len(found) > CHARACTERS_SHOWN:
            lines.append(f"…and {len(found) - CHARACTERS_SHOWN} more.")
    if "builds" not in granted:
        lines.append("Hero points spent need the builds permission, which your key lacks.")
    said = "\n".join(lines)
    if to_show is not None:
        to_show.append(said)
    return said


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
# The slots by kind, for one kind across every character in one call. Asked
# which gathering tools each character has, Fritz read each character's
# whole equipment in turn, four calls in, then said nothing at all.
SLOT_GROUPS = {"weapons": ("WeaponA1", "WeaponA2", "WeaponB1", "WeaponB2"),
               "armor": ("Helm", "Shoulders", "Coat", "Gloves", "Leggings", "Boots"),
               "trinkets": ("Backpack", "Accessory1", "Accessory2", "Amulet", "Ring1", "Ring2"),
               "relic": ("Relic",),
               "aquatic": ("HelmAquatic", "WeaponAquaticA", "WeaponAquaticB"),
               "gathering": ("Sickle", "Axe", "Pick"),
               "fishing": ("FishingRod", "FishingBait", "FishingLure"),
               "jade bot": ("PowerCore", "SensoryArray", "ServiceChip")}
# Other words for slots, to a group, one slot or a few: a model's, not
# ArenaNet's. (The accessories are the two of that name, not every trinket.)
_SLOT_ALSO = {"gathering tools": "gathering", "harvesting tools": "gathering", "tools": "gathering",
              "armour": "armor", "jewelry": "trinkets", "underwater": "aquatic", "jadebot": "jade bot",
              "jade": "jade bot", "fish": "fishing", "sickle": "Sickle", "axe": "Axe", "pick": "Pick",
              "pickaxe": "Pick", "fishing rod": "FishingRod", "rod": "FishingRod", "helmet": "Helm",
              "accessory": ("Accessory1", "Accessory2"), "accessories": ("Accessory1", "Accessory2"),
              "ring": ("Ring1", "Ring2")}


def _fold_slot(word) -> str:
    return "" if word is None else " ".join(re.sub(r"[_\-]+", " ", str(word)).casefold().split())


def _slot_words() -> dict[str, tuple[str, ...]]:
    words: dict[str, tuple[str, ...]] = {}
    for group, slots in SLOT_GROUPS.items():
        words[_fold_slot(group)] = slots
    for slot, said in _SLOTS.items():
        words[_fold_slot(slot)] = words[_fold_slot(said)] = (slot,)
    for word, meant in _SLOT_ALSO.items():
        words[_fold_slot(word)] = meant if isinstance(meant, tuple) else SLOT_GROUPS.get(meant) or (meant,)
    return words


_SLOT_WORDS = _slot_words()


def _said_back(word) -> str:
    """A model's word, said back to it in a ValueError: short, and with no
    slash that would make it look like a path (_tool_error_message hides
    those), so the model hears what it may say instead."""
    return _tidy(re.sub(r"[\\/]+", " ", str(word)), 40)


def _slots_asked(asked) -> tuple[str, tuple[str, ...]] | None:
    """The slots a model asked for (gw2_account's slots), and what to call
    them: a group by any case, either number, "_" or "-" for spaces; a
    slot by ArenaNet's name or ours ("mining pick"); a few other words; or
    several of those, in a list or with commas, "/", ";", "&" or "and".
    Live, gpt-oss was refused four times by a list of names, then wrote a
    call that wasn't JSON. Called by its groups where they are whole
    ("weapons and head"). None for none (every slot). A word it can't read
    is a ValueError, for the model."""
    said = [asked] if isinstance(asked, str) else list(asked) if isinstance(asked, (list, tuple)) else \
        [] if asked is None else [asked]
    if not [s for s in said if _fold_slot(s)]:
        return None
    found: list[str] = []
    for one in said:
        for word in [one] if _slot_word(one) else re.split(r",|/|;|&|\band\b", _fold_slot(one)):
            if not _fold_slot(word):
                continue
            slots = _slot_word(word)
            if slots is None:
                raise ValueError(f"slots: {_said_back(word)!r} is no kind of equipment slot. Give one of "
                                 f"{', '.join(SLOT_GROUPS)}, or a slot's name, such as \"mining pick\".")
            found += [s for s in slots if s not in found]
    found.sort(key=_SLOT_ORDER.__getitem__)
    called, rest = [], set(found)
    for group, slots in SLOT_GROUPS.items():
        if set(slots) <= rest:
            called.append((_SLOT_ORDER[slots[0]], group))
            rest -= set(slots)
    called += [(_SLOT_ORDER[s], _SLOTS[s].lower()) for s in rest]
    return _and([name for _, name in sorted(called)]), tuple(found)


def _slot_word(word) -> tuple[str, ...] | None:
    folded = _fold_slot(word)
    return _SLOT_WORDS.get(folded) or _SLOT_WORDS.get(folded.removesuffix("s")) or _SLOT_WORDS.get(folded + "s")


# What every character wears of one kind may run past MAX_CHARS.
EVERY_CHARACTER_MAX_CHARS = 6000


def _which_character(key: str, asked: str, taken) -> tuple[str | None, str]:
    """(the name of the character `asked` means, "") or (None, what to say)."""
    data = gw2_client.get("/v2/characters", key=key).data
    taken()
    return _pick(data if isinstance(data, list) else [], asked)


def _pick(listed: list, asked: str) -> tuple[str | None, str]:
    """(the name of `listed` that `asked` means, "") or (None, what to say):
    the one it names whole, or else the one it is part of."""
    names = [n for n in listed if _tidy(n)]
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


def _gear(ids, kinds: dict[int, str] | None = None) -> dict[int, tuple[str, str, int | None]]:
    """Each of `ids` at /v2/items, no key sent: its name, its rarity, and
    the stats it always has (None: they are chosen, so its wearer's entry
    says them, or it has none). `kinds`, if given, gets each one's type."""
    found = {}
    for entry in gw2_client.get_many("/v2/items", sorted(ids)) if ids else ():
        if isinstance(entry, dict) and _whole(entry.get("id")) is not None and _tidy(entry.get("name")):
            if kinds is not None:
                kinds[entry["id"]] = _tidy(entry.get("type"), 20)
            details = entry.get("details")
            infix = details.get("infix_upgrade") if isinstance(details, dict) else None
            found[entry["id"]] = (_tidy(entry["name"]), _tidy(entry.get("rarity"), 20),
                                  _whole(infix.get("id")) if isinstance(infix, dict) else None)
    return found


def _worn(key: str, name: str, group: tuple[str, ...] | None) -> list[dict]:
    """What `name` wears now, of `group`'s slots or all (_worn_of)."""
    data = gw2_client.get(f"/v2/characters/{gw2_client.quote_segment(name)}/equipment", key=key).data
    return _worn_of(data.get("equipment") if isinstance(data, dict) else None, group)


def _worn_of(entries, group: tuple[str, ...] | None) -> list[dict]:
    """Of a character's equipment `entries`, what it wears now (not what
    waits in another equipment tab), of `group`'s slots or all, in the
    game's order."""
    worn = [e for e in entries if isinstance(e, dict) and e.get("location") in _WORN
            and isinstance(e.get("slot"), str) and _whole(e.get("id")) is not None
            and (group is None or e["slot"] in group)] if isinstance(entries, list) else []
    return sorted(worn, key=lambda e: (_SLOT_ORDER.get(e["slot"], len(_SLOT_ORDER)), e["slot"]))


def _upgrades(entry) -> list[int]:
    return [u for u in entry.get("upgrades") or () if _whole(u) is not None] \
        if isinstance(entry.get("upgrades"), list) else []


def _stat(entry) -> int | None:
    return _whole(entry["stats"].get("id")) if isinstance(entry.get("stats"), dict) else None


def _made_of(entry, gear) -> tuple[str, int | None]:
    """The rarity and the stats' id of a piece worn: the stats chosen for
    it, or else those its item always has. ArenaNet gives most pieces' with
    the item alone, so a line said nothing of them (205 of 228 on the
    owner's account)."""
    _, rarity, always = gear.get(entry["id"], ("", "", None))
    chosen = _stat(entry)
    return rarity, always if chosen is None else chosen


def _wearing(worn: list[dict]) -> list[str]:
    """Each of `worn`, a line: its slot, item, rarity, stats, upgrades and
    infusions, by the public names (no key sent)."""
    gear = _gear({e["id"] for e in worn} | {u for e in worn for u in _upgrades(e)})
    items = {i: name for i, (name, _, _) in gear.items()}
    stats = _names_of("/v2/itemstats", {_made_of(e, gear)[1] for e in worn} - {None})
    lines = []
    for e in worn:
        line = f"{_SLOTS.get(e['slot']) or _spaced(e['slot'])}: {items.get(e['id'], 'an item ArenaNet does not name')}"
        rarity, stat = _made_of(e, gear)
        made = ", ".join(filter(None, (rarity, stats.get(stat))))
        if made:
            line += f" ({made})"
        named = [items[u] for u in _upgrades(e) if u in items]
        if named:
            line += " with " + ", ".join(named)
        infusions = len(e["infusions"]) if isinstance(e.get("infusions"), list) else 0
        if infusions:
            line += f", {infusions} infusion{'s' if infusions != 1 else ''}"
        lines.append(line)
    return lines


def _equipment(key: str, character: str, taken, shared: bool = False,
               wanted: tuple[str, tuple[str, ...]] | None = None, beneath: list[str] | None = None,
               most: int = EVERY_CHARACTER_MAX_CHARS, to_show: list[str] | None = None) -> str:
    """What one character wears, and what its other equipment templates
    hold, or `wanted` (_slots_asked) of what it wears. With no character,
    that on every character, or else every equipment template of each
    (`beneath`, `most`: _every_character_s_templates). `to_show`: see
    account()."""
    slots, group = wanted or (None, None)
    if not _tidy(character, 40):
        if group is None:
            return _every_character_s_templates(key, taken, beneath, most)
        return _every_character_wears(key, slots, group, taken)
    name, said = _which_character(key, _tidy(character, 40), taken)
    if name is None:
        if shared:
            raise PrivateAnswer(said)
        return said
    worn = _worn(key, name, group)
    shown = _tidy(name, 40)
    # Shared, what it wears is all that was asked to be shown.
    others = _other_templates(key, name) if group is None and not shared else []
    if worn:
        lines = [f"What {shown} wears now" + (f", of its {slots}:" if group else ":"), *_wearing(worn)]
    else:
        lines = [f"{shown} wears nothing ArenaNet lists" + (
            f" in its {slots} slot{'s' if len(group) > 1 else ''}." if group else ".")]
    if to_show is not None:
        to_show.append("\n".join(lines))
    return "\n".join([*lines, *others])


# ── Equipment templates ──────────────────────────────────────────────────────
# A player asked for "a complete list of all equipment templates for all
# characters", with each piece's tier and stats. gw2_account answered "Which
# character? Yours are…", and Fritz, asked for them all, wrote "[Data
# unavailable]" by the first and said the tool gave him null (22 December).
# So with no character it is every template of every one: by kind, how many
# pieces of which rarity and stats, as eighteen characters' pieces by name
# are more than a reply, or a model, can carry.

# Said to the model before that list, where the person is shown it whole
# beneath his reply (turn_flags.gw2_beneath), as BENEATH is of a plan.
TEMPLATES_BENEATH = ("The person is shown this whole list beneath your reply, every line as it is written, so "
                     "don't write it out again, nor say that any of it is missing. Say in a sentence or two what "
                     "it shows, or answer what they asked from these lines. For one character's pieces by name, "
                     "call this again with that character.")
# The most of it shown beneath a reply: about six of Discord's messages.
TEMPLATES_MAX_CHARS = 12_000
_LEFT_BENEATH = "…and {n} more character{s}, in the list they are shown."


def _tabs_of(tabs) -> list[tuple[int, str, bool, list[dict]]]:
    """A character's equipment templates: each one's number, the name it was
    given, whether it is the one worn, and its pieces."""
    found = []
    for tab in tabs if isinstance(tabs, list) else ():
        if isinstance(tab, dict) and _whole(tab.get("tab")) is not None:
            pieces = tab.get("equipment")
            found.append((tab["tab"], _tidy(tab.get("name"), 40), tab.get("is_active") is True,
                          [e for e in pieces if isinstance(e, dict) and isinstance(e.get("slot"), str)
                           and _whole(e.get("id")) is not None] if isinstance(pieces, list) else []))
    return sorted(found, key=lambda t: t[0])


def _template_lines(templates: list[list[tuple[int, str, bool, list[dict]]]]) -> list[list[str]]:
    """Each character's `templates`, a line each, by the public names (asked
    once, for them all): 'weapons 3 Ascended Viper's; armor …', the relic by
    its name, and the empty ones together."""
    pieces = [e for tabs in templates for *_, worn in tabs for e in worn]
    gear = _gear({e["id"] for e in pieces})
    stats = _names_of("/v2/itemstats", {_made_of(e, gear)[1] for e in pieces} - {None})

    def made(e) -> str:
        rarity, stat = _made_of(e, gear)
        return " ".join(filter(None, (rarity, stats.get(stat)))) or "ArenaNet does not name"

    def line(number: int, name: str, active: bool, worn: list[dict]) -> str:
        parts = []
        for kind, slots in (*SLOT_GROUPS.items(), ("other", None)):
            of = [e for e in worn if (e["slot"] in slots if slots else e["slot"] not in _SLOTS)]
            if kind == "relic":
                parts += [f"{gear[e['id']][0]} ({made(e)})" if e["id"] in gear else f"a relic {made(e)}" for e in of]
            elif of:
                counts = collections.Counter(made(e) for e in of)
                parts.append(f"{kind} " + ", ".join(f"{n} {what}" for what, n in counts.most_common()))
        return (f"  {number}" + (f" “{name}”" if name else "") + (" (worn now)" if active else "")
                + ": " + "; ".join(parts))

    lines = []
    for tabs in templates:
        empty = [str(number) for number, _, _, worn in tabs if not worn]
        lines.append([line(*tab) for tab in tabs if tab[3]]
                     + ([f"  empty: {_and(empty)}"] if empty else []))
    return lines


def _other_templates(key: str, name: str) -> list[str]:
    """What the equipment templates `name` isn't wearing hold, with a line
    before them; none, where it has none with anything in it."""
    try:
        data = gw2_client.get(f"/v2/characters/{gw2_client.quote_segment(name)}/equipmenttabs", key=key,
                              params={"tabs": "all"}).data
    except gw2_client.KeyNotAccepted:
        raise
    except (gw2_client.NotFound, gw2_client.Disabled, gw2_client.Refused):
        return []
    except (gw2_client.GW2Error, httpx.HTTPError):       # what it wears stands
        return ["ArenaNet doesn't show its other equipment templates just now."]
    others = [tab for tab in _tabs_of(data) if tab[3] and not tab[2]]
    # Whose they are, and that they aren't worn, said here: one of these was
    # taken for what another character wore (22 December).
    return ([f"{_tidy(name, 40)}'s other equipment templates, not worn now, by number:", *_template_lines([others])[0]]
            if others else [])


def _every_character_s_templates(key: str, taken, beneath: list[str] | None = None,
                                 most: int = EVERY_CHARACTER_MAX_CHARS) -> str:
    """Every equipment template of each character, most played first, in one
    keyed request: only whole characters that fit in `most` characters,
    how many are left out said. `beneath`, if
    given, gets the list the person is shown (TEMPLATES_MAX_CHARS), and the
    model is told so (TEMPLATES_BENEATH)."""
    data = gw2_client.get("/v2/characters", key=key, params={"ids": "all"}).data
    taken()
    found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
    if not found:
        return "You have no characters."
    found.sort(key=lambda c: -(_whole(c.get("age")) or 0))
    shown = found[:CHARACTERS_SHOWN]
    each = _template_lines([_tabs_of(c.get("equipment_tabs")) for c in shown])
    blocks = ["\n".join([f"- {_tidy(c['name'], 40)}", *(lines or ["  ArenaNet lists no equipment templates"])])
              for c, lines in zip(shown, each)]
    head = (f"Each of your {len(found)} characters' equipment templates, by number, most played first:"
            if len(found) > 1 else "Your one character's equipment templates, by number:")

    def left(said):
        return lambda n: said.format(n=n, s="" if n == 1 else "s")

    if beneath is None:
        return _as_fit(head, blocks, left(_LEFT_OUT), most, of=len(found))
    whole = _as_fit(head, blocks, left(_LEFT_OUT), TEMPLATES_MAX_CHARS, of=len(found))
    beneath.append(whole)
    room = most - len(TEMPLATES_BENEATH) - 1
    return f"{TEMPLATES_BENEATH}\n" + (
        whole if len(whole) <= room else _as_fit(head, blocks, left(_LEFT_BENEATH), room, of=len(found)))


def _every_character_wears(key: str, slots: str, group: tuple[str, ...], taken) -> str:
    """`group`'s slots on each character, most played first, a line each:
    one request for "which gathering tools has each?", not one a
    character. At most CHARACTERS_SHOWN, and only whole lines that fit in
    EVERY_CHARACTER_MAX_CHARS; how many are left out is said."""
    data = gw2_client.get("/v2/characters", key=key, params={"ids": "all"}).data
    taken()
    found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
    if not found:
        return "You have no characters."
    found.sort(key=lambda c: -(_whole(c.get("age")) or 0))
    worn = [(_tidy(c["name"], 40), _worn_of(c.get("equipment"), group)) for c in found[:CHARACTERS_SHOWN]]
    said = iter(_wearing([e for _, entries in worn for e in entries]))
    lines = [f"What each character wears now, of their {slots}, most played first:"]
    room = EVERY_CHARACTER_MAX_CHARS - len("\n" + _LEFT_OUT.format(n=len(found), s="s"))
    for name, entries in worn:
        parts = [next(said) for _ in entries]
        line = f"- {name}: " + ("; ".join(parts) if parts else "nothing there")
        if len("\n".join(lines)) + 1 + len(line) > room:
            break
        lines.append(line)
    left = len(found) - (len(lines) - 1)
    if left:
        lines.append(_LEFT_OUT.format(n=left, s="" if left == 1 else "s"))
    return "\n".join(lines)


_LEFT_OUT = "…and {n} more character{s}, not shown: name one to see it."


def _as_fit(head: str, lines: list[str], left_out, most: int, of: int | None = None) -> str:
    """`head`, then as many whole `lines` as fit in `most` characters with
    `left_out(n)` after them, saying how many of `of` (all of `lines`) were
    not shown."""
    of = len(lines) if of is None else of
    if of == len(lines) and len(head) + sum(1 + len(line) for line in lines) <= most:
        return "\n".join([head, *lines])                     # whole, with no room kept for a note
    room = most - len("\n" + left_out(of))
    shown, size = [head], len(head)
    for line in lines:
        if size + 1 + len(line) > room:
            break
        shown.append(line)
        size += 1 + len(line)
    left = of - (len(shown) - 1)
    if left:
        shown.append(left_out(left))
    return "\n".join(shown)


# ── Bags ─────────────────────────────────────────────────────────────────────

BAG_KINDS_EACH = 8          # kinds of item named a character, for every character's bags
UNNAMED = "an item ArenaNet does not name"
_KINDS_LEFT = "…and {n} more kind{s} of item, not shown: ask where one is by name."


def _called(ids, names: dict[int, str]) -> dict[int, str]:
    """What to call each of `ids`: its public name, with "(item <id>)"
    where ArenaNet gives that name to more than one of them (gear with
    stats to choose), or none, so different items never read as one."""
    said = collections.Counter(names.get(i) for i in ids)
    return {i: f"{names.get(i) or UNNAMED} (item {i})" if not names.get(i) or said[names[i]] > 1 else names[i]
            for i in ids}


def _carried(character: dict) -> tuple[dict[int, int], int, int, int]:
    """What `character` (of characters?ids=all) carries in its bags, as
    {item id: count}, and its bags, slots used and slots. Its bags are not
    counted as carried: they are its bags."""
    held: dict[int, int] = {}
    listed = character.get("bags")
    bags = [b for b in listed if isinstance(b, dict)] if isinstance(listed, list) else []
    used = size = 0
    for bag in bags:
        size += max(0, _whole(bag.get("size")) or 0)
        for slot in bag.get("inventory") if isinstance(bag.get("inventory"), list) else ():
            if not isinstance(slot, dict) or _whole(slot.get("id")) is None:
                continue
            used += 1
            count = _whole(slot.get("count", 1))
            if count is not None and count > 0:
                held[slot["id"]] = held.get(slot["id"], 0) + count
    return held, len(bags), used, size


def _bags(key: str, character: str, taken, shared: bool = False) -> str:
    """What one character carries in its bags, the most of each first; with
    no `character`, the most of BAG_KINDS_EACH kinds on every character.
    One keyed request (characters?ids=all holds the bags), then the public
    names. "Check every character's bags" had no tool, and Fritz sent the
    person to "a third-party API"."""
    data = gw2_client.get("/v2/characters", key=key, params={"ids": "all"}).data
    taken()
    found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
    if not found:
        return "You have no characters."
    found.sort(key=lambda c: -(_whole(c.get("age")) or 0))
    if not _tidy(character, 40):
        return _every_character_carries(found)
    name, said = _pick([c["name"] for c in found], _tidy(character, 40))
    if name is None:
        if shared:
            raise PrivateAnswer(said)
        return said
    held, bags, used, size = _carried(next(c for c in found if c["name"] == name))
    shown = _tidy(name, 40)
    if not bags:
        return f"{shown} has no bags."
    if not held:
        return f"{shown}'s bags are empty ({_count(bags, 'bag')}, {_count(size, 'slot')})."
    names = _index_names(held)
    kinds = sorted(held, key=lambda i: (-held[i], names.get(i, UNNAMED).casefold(), i))
    called = _called(kinds, names)
    return _as_fit(f"In {shown}'s bags ({_count(bags, 'bag')}, {used:,} of {size:,} slots used), the most of "
                   f"each first:", [f"- {called[i]} ×{held[i]:,}" for i in kinds],
                   lambda n: _KINDS_LEFT.format(n=n, s="" if n == 1 else "s"), BAGS_MAX_CHARS)


def _index_names(ids) -> dict[int, str]:
    """The items' names, those the index holds asked of nobody
    (gw2_items.names)."""
    return {i: _tidy(name) for i, name in gw2_items.names(ids).items()}


def _every_character_carries(found: list[dict]) -> str:
    """A line a character, most played first (`found`, at most
    CHARACTERS_SHOWN): its slots, and the most of BAG_KINDS_EACH kinds,
    chosen by count (a tie by id: only the names of those shown are asked
    for), then shown by count and name."""
    carried = [(_tidy(c["name"], 40), *_carried(c)) for c in found[:CHARACTERS_SHOWN]]
    top = [sorted(held, key=lambda i, held=held: (-held[i], i))[:BAG_KINDS_EACH] for _, held, *_ in carried]
    names = _index_names({i for kinds in top for i in kinds})
    lines = []
    for (name, held, bags, used, size), chosen in zip(carried, top):
        kinds = sorted(chosen, key=lambda i, held=held: (-held[i], names.get(i, UNNAMED).casefold(), i))
        if not bags:
            lines.append(f"- {name}: no bags")
            continue
        called = _called(kinds, names)
        parts = [f"{called[i]} ×{held[i]:,}" for i in kinds]
        more = len(held) - len(kinds)
        if more:
            parts.append(f"and {more:,} more kind{'' if more == 1 else 's'}")
        lines.append(f"- {name} ({used:,} of {size:,} slots used): " + ("; ".join(parts) or "empty"))
    return _as_fit("What each character carries in their bags, most played first, the most of each first "
                   "(name one for all of it):", lines,
                   lambda n: _LEFT_OUT.format(n=n, s="" if n == 1 else "s"), BAGS_MAX_CHARS, of=len(found))


# A character's bags may hold a hundred kinds of item.
BAGS_MAX_CHARS = EVERY_CHARACTER_MAX_CHARS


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


def _not_since(now: datetime, saved: datetime | None) -> tuple[bool, bool]:
    """Whether the game last `saved` the account before today's reset, and
    before this week's: until they log in, ArenaNet's lists of the day, or of
    the week, are those of the last one played."""
    if saved is None:
        return False, False
    return (saved < now.replace(hour=0, minute=0, second=0, microsecond=0),
            saved < _next_weekly(now) - timedelta(days=7))


def _old_news(what: str, now: datetime, saved: datetime) -> str:
    """That nothing is shown for `what`, and why (_not_since)."""
    here = saved.astimezone(_zone())
    day = f"{here:%A}" if now - saved < timedelta(days=6) else f"{here.day} {here:%B}"
    return (f"Nothing is shown for {what}: the game last saved your account on {day} at {_time_of(here)}, before "
            "the reset, so its lists are from before it. They catch up once you log in.")


def _vault(key: str, taken, ledger: Ledger | None = None) -> str:
    now = _utc_now()
    saved = _last_save(key, taken)
    old_day, old_week = _not_since(now, saved)
    lines = ["The Wizard's Vault, as of your last login (up to an hour old):"]
    if old_day or old_week:
        what = "today's objectives or this week's" if old_day and old_week else \
            "today's objectives" if old_day else "this week's objectives"
        lines = ["The Wizard's Vault:", _old_news(what, now, saved)]
    if ledger is not None:
        ledger.seal, ledger.notes, ledger.resets = "laurel", lines[1:], _reset_times(now)
        ledger.foot = "As of your last login: up to an hour old."
    for period in ("daily", "weekly", "special"):
        if old_day and period == "daily" or old_week and period == "weekly":
            continue
        data = gw2_client.get(f"/v2/account/wizardsvault/{period}", key=key).data
        taken()
        part = data if isinstance(data, dict) else {}
        objectives = [o for o in part.get("objectives") or () if isinstance(o, dict) and _tidy(o.get("title"))] \
            if isinstance(part.get("objectives"), list) else []
        finished = sum(1 for o in objectives if _done(o))
        if period == "special":
            claimed = sum(1 for o in objectives if o.get("claimed") is True)
            lines.append(f"Special: {finished} of {len(objectives)} done, {claimed} claimed.")
            if ledger is not None:
                ledger.parts.append(Part("Special", f"{finished} of {len(objectives)} done, {claimed} claimed"))
            continue
        counted, needed = _whole(part.get("meta_progress_current")), _whole(part.get("meta_progress_complete"))
        head = f"{period.capitalize()}: {finished} of {len(objectives)} done"
        if counted is not None and needed is not None:
            # Read live as "reward slots" when it said "N of M toward its
            # reward": the reward is one, and M objectives earn it. "Counted",
            # not "done": whether ArenaNet counts an objective when it is done
            # or when it is claimed is unknown, and the two counts may differ.
            reward = "claimed" if part.get("meta_reward_claimed") is True else "not claimed yet"
            head += f". The {period} reward needs {needed} objectives, {min(counted, needed)} counted so far: {reward}"
        lines.append(head + ".")
        if ledger is not None:
            ledger.parts.append(_vault_part(period.capitalize(), objectives, part, counted, needed))
        for o in objectives[:VAULT_LISTED]:
            track = _word(o.get("track"))
            state = "claimed" if o.get("claimed") is True else "done" if _done(o) else \
                f"{_whole(o.get('progress_current')) or 0:,} of {_whole(o.get('progress_complete')) or 0:,}"
            lines.append(f"- {_tidy(o['title'], 80)}" + (f" ({track})" if track else "") + f": {state}")
    dailies = _public_dailies()
    if ledger is not None:
        head, *listed = dailies.split("\n")
        ledger.parts.append(Part("For everybody", "" if listed else head, None,
                                 tuple(tuple(one.split(": ", 1)) for one in listed)))
        ledger.title = "The Wizard's Vault"
    return "\n".join([*lines, dailies])


def _vault_part(title: str, objectives: list[dict], part: dict, counted: int | None, needed: int | None) -> Part:
    """A day's or a week's objectives: what is left of them, and to claim."""
    left = [o for o in objectives if not _done(o) and o.get("claimed") is not True]
    waiting = [_tidy(o["title"], 80) for o in objectives if _done(o) and o.get("claimed") is not True]
    rows = [(f"{_whole(o.get('progress_current')) or 0:,} of {_whole(o.get('progress_complete')) or 0:,}",
             _tidy(o["title"], 80) + (f" ({_word(o.get('track'))})" if _word(o.get("track")) else ""))
            for o in left[:VAULT_LISTED]]
    if waiting:
        rows.append(("To claim", "; ".join(waiting)))
    rewarded = part.get("meta_reward_claimed") is True
    if counted is not None and needed is not None:
        rows.append(("The reward", "claimed" if rewarded else
                     f"{min(counted, needed)} of {needed} objectives counted, not claimed yet"))
    return Part(title, f"{len(objectives) - len(left)} of {len(objectives)} done", not left, tuple(rows))


# ── today: what is done today and this week (plans/21, A3) ──────────────────

# Public lists of what there is, by path: (asked at, the list), asked at
# most once a day.
_PUBLIC_LISTS: dict[str, tuple[float, list]] = {}
_PUBLIC_LISTS_LOCK = threading.Lock()
WEEKLY_RESET = (0, 7, 30)       # Monday at 07:30 UTC, when the raids reset
LEFT_LISTED = 30                # world bosses, chests or crafts still to do, named
SHOP_LISTED = 12                # Wizard's Vault listings bought from, named
# Left small in a name made of an id, but for its first word.
_SMALL_WORDS = frozenset({"a", "an", "and", "at", "in", "of", "on", "the", "to"})
# (what is kept, what it is called when ArenaNet can't show it, its path)
_TODAY_READS = (("worldbosses", "the world bosses", "/v2/account/worldbosses"),
                ("mapchests", "the hero's choice chests", "/v2/account/mapchests"),
                ("dailycrafting", "the time-gated crafts", "/v2/account/dailycrafting"),
                ("dungeons", "the dungeon paths", "/v2/account/dungeons"),
                ("raids", "the raids", "/v2/account/raids"),
                ("listings", "the Wizard's Vault shop", "/v2/account/wizardsvault/listings"))
SHOP_DOUBT = ("as ArenaNet shows it, which has been known to show nothing bought when something was")


def _public_list(path: str, whole: bool = False) -> list | None:
    """A public list of what there is (/v2/worldbosses; `whole`, with every
    one's parts, as /v2/raids?ids=all), asked at most once a day; None when
    ArenaNet can't give it, since it only tells what is left."""
    with _PUBLIC_LISTS_LOCK:
        hit = _PUBLIC_LISTS.get(path)
        if hit is not None and time.monotonic() - hit[0] < _NAMES_TTL_S:
            return hit[1]
    try:
        data = gw2_client.get(path, params={"ids": "all"} if whole else None).data
    except (gw2_client.GW2Error, httpx.HTTPError):
        return None
    if not isinstance(data, list) or not data:
        return None
    with _PUBLIC_LISTS_LOCK:
        _PUBLIC_LISTS[path] = (time.monotonic(), data)
    return data


def _ids_in(data) -> list[str]:
    """The ids, in words, of a list ArenaNet gave: each a string, or an
    object with one; once each, in its order."""
    found = [d.get("id") if isinstance(d, dict) else d for d in data] if isinstance(data, list) else []
    return list(dict.fromkeys(i for i in found if isinstance(i, str) and i.strip()))


def _id_name(an_id: str, drop: str = "") -> str:
    """A name made of an id ArenaNet gives in words, less the ending `drop`:
    "tequatl_the_sunless" is "Tequatl the Sunless"."""
    words = [w for w in an_id.removesuffix(drop).split("_") if w]
    name = " ".join(w if n and w in _SMALL_WORDS else w.capitalize() for n, w in enumerate(words))
    return _tidy(name or an_id, 60)


def _zone():
    """The time zone times are said in (SCHEDULE_TIMEZONE), or UTC when
    this machine doesn't know it."""
    try:
        return ZoneInfo(fritz_utils.SCHEDULE_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError):
        return timezone.utc


def _time_of(when: datetime) -> str:
    return f"{when.strftime('%I:%M %p').lstrip('0')} {when.tzname() or ''}".rstrip()


def _next_weekly(now: datetime) -> datetime:
    """The next weekly reset (WEEKLY_RESET) after `now`, in UTC."""
    day, hour, minute = WEEKLY_RESET
    weekly = (now + timedelta(days=(day - now.weekday()) % 7)).replace(hour=hour, minute=minute, second=0,
                                                                         microsecond=0)
    return weekly + timedelta(days=7) if weekly <= now else weekly


def _resets(now: datetime) -> str:
    """When the next daily reset (00:00 UTC) and weekly one (WEEKLY_RESET)
    come, in local time."""
    zone = _zone()
    daily = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    here, week = daily.astimezone(zone), _next_weekly(now).astimezone(zone)
    when = "today" if here.date() == now.astimezone(zone).date() else "tomorrow"
    return (f"The daily reset is next at {_time_of(here)} {when}, the weekly one (raids) on "
            f"{week:%A} {week.day} {week:%B} at {_time_of(week)}.")


def _reset_times(now: datetime) -> list[tuple[str, datetime]]:
    """The same, for a card, which shows them in each reader's own time."""
    daily = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return [("The day resets", daily), ("the week", _next_weekly(now))]


def _daily_lines(title: str, verb: str, done, every, drop: str = "", ledger: Ledger | None = None) -> list[str]:
    """One list of the day's (world bosses, chests or crafts): those done,
    named, and of the public list `every`, those still to do; without it,
    those done alone."""
    done_ids = _ids_in(done)
    names = "; ".join(_id_name(i, drop) for i in done_ids)
    if every is None:
        if ledger is not None:
            ledger.parts.append(Part(title.removesuffix(" today"), f"{len(done_ids)} {verb}", None,
                                     (("", names),) if names else ()))
        return [f"{title}: {len(done_ids)} {verb}" + (f": {names}." if names else ".")]
    listed = _ids_in(every)
    left = [i for i in listed if i not in set(done_ids)]
    total = len(set(listed) | set(done_ids))
    lines = [f"{title}: {len(done_ids)} of {total} {verb}" + (f": {names}." if names else ".")]
    if left:
        shown = [_id_name(i, drop) for i in left[:LEFT_LISTED]]
        more = len(left) - len(shown)
        lines.append("Still to do: " + "; ".join(shown) + (f"; and {more} more" if more else "") + ".")
    if ledger is not None:
        ledger.parts.append(Part(title.removesuffix(" today"), f"{len(done_ids)} of {total} {verb}", not left,
                                 (("Left", "; ".join(shown) + (f"; and {more} more" if more else "")),) if left else ()))
    return lines


def _dungeon_lines(done, every, ledger: Ledger | None = None) -> list[str]:
    """The dungeon paths done today, by dungeon, of every path there is."""
    done_ids = set(_ids_in(done))
    dungeons = [d for d in every or () if isinstance(d, dict) and isinstance(d.get("id"), str)]
    parts, known = [], set()
    for d in dungeons:
        paths = _ids_in(d.get("paths"))
        known.update(paths)
        mine = [p for p in paths if p in done_ids]
        if mine:
            parts.append(f"{_id_name(d['id'])} ({', '.join(_id_name(p) for p in mine)})")
    parts += [_id_name(p) for p in sorted(done_ids - known)]
    of = f" of {len(known | done_ids)}" if known else ""
    if ledger is not None:
        ledger.parts.append(Part("Dungeon paths", f"{len(done_ids)}{of} done", None, (("", "; ".join(parts)),) if parts else ()))
    return [f"Dungeon paths today: {len(done_ids)}{of}" + (": " + "; ".join(parts) + "." if parts else ".")]


def _raid_lines(done, every, ledger: Ledger | None = None) -> list[str]:
    """This week's raid encounters (bosses and the checkpoints with loot of
    their own), wing by wing: all done, none done, or those left. Without
    the public list, those cleared, named."""
    done_ids = set(_ids_in(done))
    wings = []
    for raid in every or ():
        for wing in (raid.get("wings") if isinstance(raid, dict) and isinstance(raid.get("wings"), list) else ()):
            if not isinstance(wing, dict) or not isinstance(wing.get("id"), str):
                continue
            events = wing.get("events") if isinstance(wing.get("events"), list) else []
            bosses = _ids_in(events)
            if bosses:
                wings.append((wing["id"], bosses))
    if not wings:
        names = "; ".join(_id_name(i) for i in sorted(done_ids))
        if ledger is not None:
            ledger.parts.append(Part("Raid encounters", f"{len(done_ids)} cleared", None, (("", names),) if names else ()))
        return [f"Raid encounters this week: {len(done_ids)} cleared" + (f": {names}." if names else ".")]
    killed = sum(1 for _, bosses in wings for b in bosses if b in done_ids)
    lines = [f"Raid encounters this week: {killed} of {sum(len(bosses) for _, bosses in wings)} cleared."]
    rows = []
    for wing, bosses in wings:
        left = [b for b in bosses if b not in done_ids]
        state = "all done" if not left else "none done" if len(left) == len(bosses) else \
            "left: " + ", ".join(_id_name(b) for b in left)
        lines.append(f"- {_id_name(wing)}: {state}")
        if left:
            rows.append((_id_name(wing), state))
    if ledger is not None:
        every_one = sum(len(bosses) for _, bosses in wings)
        ledger.parts.append(Part("Raid encounters", f"{killed} of {every_one} cleared", not rows,
                                 tuple(rows) if killed else ()))
    return lines


def _shop_lines(listings) -> list[str]:
    """What was bought from the Wizard's Vault shop this season, and how
    many listings with a limit have some left."""
    rows = [r for r in listings if isinstance(r, dict) and _whole(r.get("item_id")) is not None] \
        if isinstance(listings, list) else []
    bought = [r for r in rows if _positive(r.get("purchased"))]
    limited = [r for r in rows if _positive(r.get("purchase_limit"))]
    left = sum(1 for r in limited if (_positive(r.get("purchased")) or 0) < r["purchase_limit"])
    still = f"{left} of the {len(limited)} listings with a limit {'has' if left == 1 else 'have'} some left"
    if not rows:
        return ["The Wizard's Vault shop lists nothing just now."]
    if not bought:
        return [f"The Wizard's Vault shop this season: nothing bought, {SHOP_DOUBT}; {still}."]
    try:
        names = gw2_items.names(r["item_id"] for r in bought[:SHOP_LISTED])
    except (gw2_client.GW2Error, httpx.HTTPError, sqlite3.Error):
        names = {}      # an extra: each is said without its name
    lines = [f"The Wizard's Vault shop this season: bought from {len(bought)} of {len(rows)} listings; {still}."]
    for r in bought[:SHOP_LISTED]:
        count, limit = _positive(r.get("item_count")) or 1, _positive(r.get("purchase_limit"))
        name = names.get(r["item_id"]) or "an item ArenaNet doesn't name"
        lines.append(f"- {name}" + (f" ×{count:,}" if count > 1 else "") + f": bought {r['purchased']:,}"
                     + (f" of {limit:,}" if limit else ""))
    if len(bought) > SHOP_LISTED:
        lines.append(f"- …and {len(bought) - SHOP_LISTED:,} more")
    return lines


def _last_save(key: str, taken, background: bool = False) -> datetime | None:
    """When the game last saved the account (/v2/account's last_modified),
    or None when ArenaNet can't say."""
    try:
        data = gw2_client.get("/v2/account", key=key, background=background).data
    except (gw2_client.Unavailable, gw2_client.Disabled, gw2_client.NotFound, gw2_client.Refused,
            gw2_client.ScopeMissing, httpx.HTTPError):
        return None
    taken()
    text = data.get("last_modified") if isinstance(data, dict) else None
    try:
        when = datetime.fromisoformat(text) if isinstance(text, str) else None     # "Z" read since 3.11
    except ValueError:
        return None
    return when if when is not None and when.tzinfo is not None else None


# The parts the daily reset empties; "raids" the weekly one.
_DAILY_PARTS = frozenset({"worldbosses", "mapchests", "dailycrafting", "dungeons"})


def _today(key: str, taken, granted: frozenset, ledger: Ledger | None = None) -> str:
    """What the account has done today and this week, each place read apart
    (_Reads): one ArenaNet can't show is said, and the rest stands. Only
    when it can show none is its first error raised. The lists update when
    the game saves the account, so when it last did so before a reset,
    what that reset empties is not asked for, and that is said."""
    reads, got = _Reads(key, granted, taken), {}
    now = _utc_now()
    saved = _last_save(key, taken)
    old_day, old_week = _not_since(now, saved)

    def keep(name: str):
        def read(data) -> bool:
            got[name] = data
            return isinstance(data, list)
        return read

    for name, called, path in _TODAY_READS:
        if not (old_day and name in _DAILY_PARTS or old_week and name == "raids"):
            reads.look(called, (), path, keep(name))
    if not reads.answered and reads.errors and not (old_day or old_week):
        raise reads.errors[0]
    lines = [f"Today and this week, as of the game's last save (it can be up to an hour old). {_resets(now)}"]
    if old_day or old_week:
        what = "today or this week's raids" if old_day and old_week else "today" if old_day else "this week's raids"
        lines.append(_old_news(what, now, saved))
    if ledger is not None:
        ledger.seal, ledger.notes, ledger.resets = "diary", lines[1:], _reset_times(now)
        ledger.foot = "As of the game's last save: up to an hour old."
    if isinstance(got.get("worldbosses"), list):
        lines += _daily_lines("World bosses today", "killed", got["worldbosses"], _public_list("/v2/worldbosses"),
                              ledger=ledger)
    if isinstance(got.get("mapchests"), list):
        lines += _daily_lines("Hero's choice chests today", "opened", got["mapchests"],
                              _public_list("/v2/mapchests"), drop="_heros_choice_chest", ledger=ledger)
    if isinstance(got.get("dailycrafting"), list):
        lines += _daily_lines("Time-gated crafts today", "made", got["dailycrafting"],
                              _public_list("/v2/dailycrafting"), ledger=ledger)
    if isinstance(got.get("dungeons"), list):
        lines += _dungeon_lines(got["dungeons"], _public_list("/v2/dungeons", whole=True), ledger)
    if isinstance(got.get("raids"), list):
        lines += _raid_lines(got["raids"], _public_list("/v2/raids", whole=True), ledger)
    if isinstance(got.get("listings"), list):
        shop = _shop_lines(got["listings"])
        lines += shop
        if ledger is not None:
            ledger.parts.append(Part("The Wizard's Vault shop this season", "", None,
                                     (("", shop[0].removeprefix("The Wizard's Vault shop this season: ")),)))
    unread = len(lines)
    if reads.lacking:
        lines.append("Not shown: " + "; ".join(reads.lacking) + ".")
    if reads.failed:
        lines.append(f"ArenaNet couldn't show {_and(reads.failed)} just now.")
    if ledger is not None:
        ledger.notes += lines[unread:]
        ledger.title = "Today and this week"
    return "\n".join(lines)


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
    "mounts": ("/v2/account/mounts/skins", "/v2/mounts/skins", (), "Mount skins"),
    "jadebots": ("/v2/account/jadebots", "/v2/jadebots", (), "Jade bot skins"),
    "skiffs": ("/v2/account/skiffs", "/v2/skiffs", (), "Skiff skins"),
    "novelties": ("/v2/account/novelties", "/v2/novelties", (), "Novelties"),
    "emotes": ("/v2/account/emotes", "/v2/emotes", (), "Emotes"),
    "decorations": ("/v2/account/homestead/decorations", "/v2/homestead/decorations", (), "Homestead decorations"),
    "glyphs": ("/v2/account/homestead/glyphs", "/v2/homestead/glyphs", (), "Homestead glyphs"),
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


def _held(key: str, path: str):
    """The account's list at `path`; None when ArenaNet has none there (a
    newer endpoint, one turned off, or one it refuses for a reason that is
    neither the key nor a permission, such as an expansion the account
    lacks): said, and the rest stands."""
    try:
        return gw2_client.get(path, key=key).data
    except (gw2_client.NotFound, gw2_client.Astray, gw2_client.Disabled, gw2_client.Refused):
        return None


def _unlocks(key: str, kind: str | None, granted: frozenset, taken) -> str:
    kinds = [kind] if kind in UNLOCKS else list(UNLOCKS)
    lines, lacking = [], []
    for k in kinds:
        mine, everyone, besides, called = UNLOCKS[k]
        if any(scope not in granted for scope in besides):
            lacking.append(called.lower())
            continue
        if k == "mounts":
            types = _held(key, "/v2/account/mounts/types")
            if types is None:
                lines.append("ArenaNet doesn't show your mounts just now.")
            else:
                taken()
                names = [_id_name(t) for t in _ids_in(types) if _id_name(t)]
                every = _total("/v2/mounts/types")
                lines.append(f"Mounts: {len(names):,}" + (f" of {every:,}" if every else "")
                             + (": " + ", ".join(names) if names else ""))
        held = _held(key, mine)
        if held is None:
            lines.append(f"ArenaNet doesn't show your {called.lower()} just now.")
            continue
        taken()
        # Finishers include ones with charges left (permanent: false): not unlocked.
        rows = [h for h in held if not (isinstance(h, dict) and h.get("permanent") is False)
                ] if isinstance(held, list) else []
        total = _total(everyone)
        line = f"{called}: {len(rows):,}" + (f" of {total:,}" if total else "")
        if k == "decorations":
            # Each kind held many times over.
            line += f" kinds, {sum(max(0, _whole(r.get('count')) or 0) for r in rows if isinstance(r, dict)):,} in all"
        lines.append(line)
    if lacking:
        lines.append(f"{' and '.join(lacking).capitalize()} need the progression permission, which your key lacks.")
    return "\n".join(lines)


_SECTIONS = {  # what: the permissions it needs
    "summary": ("account",),
    "characters": ("characters",),
    "equipment": ("builds", "characters", "inventories"),
    "vault": ("progression",),
    "today": ("progression",),
    "progress": ("progression",),
    "unlocks": ("unlocks",),
    "bags": ("characters", "inventories"),
}
# Other words for a part, a model's ("inventory", "masteries"), by their
# letters alone: "Wizard's Vault" is "wizardsvault".
_PART_ALSO = {"account": "summary", "overview": "summary", "character": "characters", "gear": "equipment",
              "equip": "equipment", "equipped": "equipment", "worn": "equipment", "wizardsvault": "vault",
              "dailies": "vault", "daily": "vault", "masteries": "progress", "mastery": "progress",
              "progression": "progress", "unlock": "unlocks", "bag": "bags", "inventory": "bags",
              "inventories": "bags", "carried": "bags", "worldboss": "today", "worldbosses": "today",
              "boss": "today", "bosses": "today", "mapchest": "today", "chest": "today", "heroschoice": "today",
              "dailycrafting": "today", "timegated": "today", "raid": "today",
              "dungeon": "today", "thisweek": "today", "shop": "today", "vaultshop": "today",
              "wizardsvaultshop": "today"}
# Not "collections": in Guild Wars 2 those are mostly achievements (gw2_legendary's).


def _loose_part(said):
    """The part of gw2_account a model asked for, by any case, spacing,
    number or other word (_PART_ALSO); anything else as given, to be
    refused with the parts named."""
    if not isinstance(said, str):
        return said
    letters = re.sub(r"[^a-z]+", "", said.casefold())
    for word in (letters, letters.removesuffix("s"), letters + "s"):
        if word in _SECTIONS or word in _PART_ALSO:
            return word if word in _SECTIONS else _PART_ALSO[word]
    return said


_Part = Annotated[Literal["summary", "characters", "equipment", "vault", "today", "progress", "unlocks", "bags"],
                  BeforeValidator(_loose_part)]


def _kind_asked(kind) -> str | None:
    """The collection (UNLOCKS) a model asked gw2_account to count, by any
    case, either number, with or without spaces or "home"; None for none
    (every one). One it can't read is a ValueError, for the model."""
    folded = re.sub(r"[\s_\-']+", "", str(kind or "")).casefold()
    if not folded:
        return None
    said = folded.removeprefix("homestead").removeprefix("home") or folded  # "home" alone is no one collection
    for form in (said, said.removesuffix("skins"), said.removesuffix("skin")):
        for name in UNLOCKS:
            if form and form in (name, name.removesuffix("s"), name + "s", name.removesuffix("ies") + "y"):
                return name
    raise ValueError(f"kind: {_said_back(kind)!r} is no collection I can count. Give one of "
                     f"{', '.join(UNLOCKS)}, or leave it out to count every one.")


def _slots_in(kind):
    """`kind`, the collections' argument, given to gw2_account for
    equipment: the slots it names, as `slots` takes them, or None. With
    thinking off, Gemma 4 asked for the gathering tools with
    kind="gathering" three times in five, was told "Which character?", and
    read each character in turn."""
    try:
        return kind if _slots_asked(kind) else None
    except ValueError:
        return None


class PrivateAnswer(Exception):
    """An answer for the person alone, whoever else was to see it: /gw2
    equip shared, when the name it was given matches not one character, says
    which characters there are."""


def account(user_id: str, config, what: str, character: str = "", kind: str | None = None, *,
            called: str = "gw2_account", shared: bool = False, slots: str | list[str] | None = None,
            to_show: list[str] | None = None, ledger: Ledger | None = None) -> str:
    """One part of the account (_SECTIONS), for gw2_account and /gw2's
    commands. `shared`: for others to see too, so equipment and bags raise
    PrivateAnswer rather than list the characters. `slots`: for equipment,
    which slots (_slots_asked), and with no `character`, them on every
    character; with neither, every character's equipment templates.
    `to_show`: for characters and equipment not `shared`, gets the answer
    as it would be if they were; left empty where there would be none.
    `ledger`: for vault and today, gets what their card shows."""
    needs = _SECTIONS[what]
    wanted = _slots_asked(slots) if what == "equipment" else None
    every = what in ("equipment", "bags") and not _tidy(character, 40)
    if every and shared:
        # Every character's name, for others to see: refused before the key
        # is sent, or a try is spent on it (gw2_store.take_try).
        raise PrivateAnswer("Which character? Name one to show it here.")
    most = (BAGS_MAX_CHARS if what == "bags" else EVERY_CHARACTER_MAX_CHARS if every or what == "characters"
            else None)
    if what == "equipment" and wanted is None:
        # Of one, its other templates come after what it wears. Of them all,
        # the command shows the person the list itself.
        most = TEMPLATES_MAX_CHARS if every and called != "gw2_account" else EVERY_CHARACTER_MAX_CHARS
    if what == "unlocks" and kind in UNLOCKS:
        needs = needs + UNLOCKS[kind][2]

    def work(key, taken, granted):
        if what == "summary":
            return _summary(key, taken, granted)
        if what == "characters":
            return _characters(key, taken, granted, character, shared, to_show)
        if what == "equipment":
            # Where his reply is read, the list goes beneath it. The command
            # shows it itself.
            kept = getattr(_flags(config), "gw2_beneath", None) if called == "gw2_account" else None
            return _equipment(key, character, taken, shared, wanted, kept if isinstance(kept, list) else None,
                              most or EVERY_CHARACTER_MAX_CHARS, to_show)
        if what == "vault":
            return _vault(key, taken, ledger)
        if what == "today":
            return _today(key, taken, granted, ledger)
        if what == "progress":
            return _progress(key, taken)
        if what == "bags":
            return _bags(key, character, taken, shared)
        return _unlocks(key, kind, granted, taken)

    said = _answer(user_id, config, called, needs, work, public=_public_dailies if what == "vault" else None,
                   most=most)
    if to_show:
        to_show[:] = [_capped(text, most) for text in to_show]
    return said


def _make_account(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_account(config: RunnableConfig,
                    what: _Part,
                    character: str = "", kind: str | None = None, slots: str | list[str] | None = None) -> str:
        """The person's own Guild Wars 2 account, one part at a time.

        Args:
            config: The RunnableConfig.
            what: "summary" (expansions, hours, fractal level, WvW, daily achievement points, luck), "characters" (each one's level, crafting and hero points spent; with a character, that one, and its Super Adventure Box progress), "equipment" (what one character wears, each piece with its rarity and stats, and its other equipment templates; with no character, every equipment template of every character, with rarity and stats, in one call; with slots, one kind of it), "vault" (the Wizard's Vault, and today's and tomorrow's daily fractals, End of Dragons dailies and raid bounties, from ArenaNet itself: ask this, not the web, for them), "today" (what is done today and this week: world bosses, hero's choice chests, time-gated crafts, dungeon paths, raid bosses, and the Wizard's Vault shop), "progress" (masteries), "unlocks" (how much of a collection) or "bags" (what one character carries in its bags; with no character, the most of each on every character, in one call; where one item is, wherever it is: gw2_find_item).
            character: For "equipment", "bags" or "characters": the character's name. Leave it out for every character.
            kind: For "unlocks": the collection asked about, such as "skins" for skins (dyes, skins, minis, gliders, mailcarriers, finishers, outfits, recipes, titles, mounts, jadebots, skiffs, novelties, emotes, decorations, glyphs, nodes or cats); leave it out only to count every collection.
            slots: For "equipment": which slots, by kind or by name: "gathering" (the harvesting sickle, logging axe and mining pick), "weapons", "armor", "trinkets", "relic", "aquatic", "fishing" or "jade bot", or one slot, such as "mining pick". With no character, them on every character, in one call: ask so, not character by character.
        """
        if what == "equipment" and not slots and kind:
            slots = _slots_in(kind)
        return account(user_id, config, what, character, _kind_asked(kind) if what == "unlocks" else None,
                       slots=slots)

    return gw2_account


ACCOUNT_LINE = ("The person's own Guild Wars 2 account: a summary (with luck), characters (crafting, hero points, "
                "Super Adventure Box), what one wears, every character's equipment templates with rarity and "
                "stats, or one kind of equipment on them all (gathering tools, say), what is in their bags, the "
                "Wizard's Vault and the daily fractals, End of Dragons dailies and raid bounties, what is done "
                "today and this week (world bosses, chests, crafts, dungeons, raids, the vault shop), masteries, "
                "and unlocked collections.")


# ── Items, by name (gw2_items' index) ────────────────────────────────────────

# Said of a name an index never yet completed lacks.
INDEX_BUILDING = ("I am still putting together Guild Wars 2's list of item names, which takes a few minutes "
                  "the first time: ask again shortly.")
# Said beside what such an index found.
INDEX_PARTIAL = "My list of item names is not complete yet, so other items may match as well."


def _items(name, *, say_more: bool = False) -> tuple[list[gw2_items.Item], list[str]]:
    """The items `name` names, best first (gw2_items.search), at most
    gw2_items.FOUND_MAX, and what to say beside them; with none, what to say
    instead; with `say_more`, that more match when they do. Starts the
    index's job when it is due (gw2_items.kick), so the first call builds an
    index the brain's start did not, and a running brain finds a game update
    within the hour."""
    asked = _tidy(name, gw2_items.NAME_MAX)
    if not asked:
        return [], ["Which item? Give its name."]
    try:
        gw2_items.kick()
    except Exception as e:  # noqa: BLE001 - the job not starting costs this answer nothing
        logger.warning("gw2: the item index's job did not start (%s)", type(e).__name__)
    found = gw2_items.search(asked, gw2_items.FOUND_MAX + 1)
    more = len(found) > gw2_items.FOUND_MAX
    found = found[:gw2_items.FOUND_MAX]
    # Items ArenaNet gives one name, told apart: an answer about each would
    # otherwise say "held" and "held nowhere" of the same name.
    named = collections.Counter(i.name for i in found)
    found = [dataclasses.replace(i, name=f"{i.name} (item {i.id})") if named[i.name] > 1 else i for i in found]
    notes = [f"Other items match too, and only these {len(found)} were searched: ask by the whole name "
             "for another."] if say_more and more else []
    if gw2_items.ready():
        return found, notes if found else [f"I know of no Guild Wars 2 item called {asked!r}."]
    return found, notes + [INDEX_PARTIAL] if found else [INDEX_BUILDING]


def _count(n: int, thing: str) -> str:
    return f"{n:,} {thing}{'' if n == 1 else 's'}"


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


# ── gw2_prices ───────────────────────────────────────────────────────────────

PRICES_TTL_S = 120      # the Cache-Control ArenaNet sends with prices
PRICES_SHOWN = 5        # items a call gives prices for
# Gold, or gems, one call may exchange: the copper fits ArenaNet's numbers.
EXCHANGE_MAX = 100_000
COPPER_PER_GOLD = 10_000
# (when fetched (monotonic), the entry, or None for an item not listed)
_PRICES: dict[int, tuple[float, dict | None]] = {}
_PRICES_LOCK = threading.Lock()


def _prices(ids: list[int]) -> dict[int, dict]:
    """The Trading Post's prices of `ids`, by id; an item it does not list
    is left out. Public, and each, listed or not, kept PRICES_TTL_S."""
    now = time.monotonic()
    with _PRICES_LOCK:
        for old in [i for i, (at, _) in _PRICES.items() if now - at >= PRICES_TTL_S]:
            del _PRICES[old]
        kept = {i: _PRICES[i][1] for i in ids if i in _PRICES}
    wanted = [i for i in ids if i not in kept]
    if wanted:
        got = {e["id"]: e for e in gw2_client.get_many("/v2/commerce/prices", wanted)
               if isinstance(e, dict) and _whole(e.get("id")) in wanted}
        at = time.monotonic()
        with _PRICES_LOCK:
            for i in wanted:
                _PRICES[i] = (at, got.get(i))
                kept[i] = got.get(i)
    return {i: entry for i, entry in kept.items() if entry is not None}


def _positive(value) -> int | None:
    value = _whole(value)
    return value if value is not None and value > 0 else None


def _side(entry: dict, which: str) -> tuple[int, int] | None:
    """(a unit's price, how many) on one side of an item's prices: "sells",
    its lowest listing, or "buys", its highest buy order; None for none."""
    part = entry.get(which) if isinstance(entry.get(which), dict) else {}
    price, many = _positive(part.get("unit_price")), _positive(part.get("quantity"))
    return (price, many) if price and many else None


def _price_line(name: str, entry: dict) -> str:
    """An item's lowest listing and highest buy order, each a unit's, and
    how many."""
    sells, buys = _side(entry, "sells"), _side(entry, "buys")
    selling = f"sells from {coins(sells[0])} each ({sells[1]:,} listed)" if sells else "nobody is selling it"
    buying = f"buy orders up to {coins(buys[0])} each ({buys[1]:,} wanted)" if buys else "no buy orders"
    return f"{name}: {selling}; {buying}."


def _rate(path: str, quantity: int) -> tuple[int, int] | None:
    """(what `quantity` exchanges for, at what a gem) at the gem exchange
    now; None when ArenaNet says it is too few."""
    try:
        data = gw2_client.get(path, params={"quantity": quantity}).data
    except gw2_client.TooFew:
        return None
    data = data if isinstance(data, dict) else {}
    got, per = _whole(data.get("quantity")), _positive(data.get("coins_per_gem"))
    if got is None or per is None:
        raise gw2_client.Unavailable()
    return (got, per) if got > 0 else None


def _gems_for(gold: int) -> str:
    # ArenaNet's quantity is copper: the 2019 bot divided gems by 10,000.
    rate = _rate("/v2/commerce/exchange/coins", gold * COPPER_PER_GOLD)
    if rate is None:
        return f"ArenaNet will not exchange as little as {gold:,} gold."
    return f"Buying gems with {gold:,} gold gets {_count(rate[0], 'gem')} now, at {coins(rate[1])} a gem."


def _gold_for(gems: int) -> str:
    rate = _rate("/v2/commerce/exchange/gems", gems)
    if rate is None:
        return f"ArenaNet will not exchange as few as {_count(gems, 'gem')}."
    return f"Selling {_count(gems, 'gem')} gets {coins(rate[0])} now, at {coins(rate[1])} a gem."


def _priced(item, gold_to_gems, gems_to_gold) -> str:
    lines: list[str] = []
    asked = _tidy(item, gw2_items.NAME_MAX)
    if asked:
        found, notes = _items(asked)
        shown = found[:PRICES_SHOWN]
        prices = _prices([i.id for i in shown]) if shown else {}
        lines += [_price_line(i.name, prices[i.id]) if i.id in prices
                  else f"{i.name}: ArenaNet gives no price for it just now." if i.tradeable
                  else f"{i.name}: not on the Trading Post." for i in shown]
        if len(found) > PRICES_SHOWN:
            # Not how many: the search stops at gw2_items.FOUND_MAX.
            lines.append("Other items match too: ask by the whole name for one of them.")
        lines += notes
    for amount, unit, answer in ((gold_to_gems, "gold", _gems_for), (gems_to_gold, "gems", _gold_for)):
        if amount == 0:
            continue
        # Refused before ArenaNet is asked anything.
        if _whole(amount) is None or not 0 < amount <= EXCHANGE_MAX:
            lines.append(f"An amount to exchange is a whole number of {unit}, from 1 to {EXCHANGE_MAX:,}.")
            continue
        lines.append(answer(amount))
    return "\n".join(lines) or "Name an item, or an amount of gold or gems to exchange."


def prices(user_id: str, config, item: str = "", gold_to_gems: int = 0, gems_to_gold: int = 0, *,
           called: str = "gw2_prices") -> str:
    """Prices and the gem exchange, for gw2_prices and /gw2 price and exchange."""
    return _public(user_id, config, called, lambda: _priced(item, gold_to_gems, gems_to_gold))


def _make_prices(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_prices(config: RunnableConfig, item: str = "", gold_to_gems: int = 0, gems_to_gold: int = 0) -> str:
        """Guild Wars 2's Trading Post prices for an item, and what gold and gems exchange for now.

        Args:
            config: The RunnableConfig.
            item: The item's name, such as "Mystic Coin"; leave it empty to ask only about the gem exchange.
            gold_to_gems: Gold to change into gems, in whole gold, such as 100; 0 for none.
            gems_to_gold: Gems to change into gold, such as 400; 0 for none.
        """
        return prices(user_id, config, item, gold_to_gems, gems_to_gold)

    return gw2_prices


PRICES_LINE = "Guild Wars 2 Trading Post prices of items, and the gem exchange: gold to gems and gems to gold."


# ── gw2_find_item ────────────────────────────────────────────────────────────

PLACES_SHOWN = 8    # places listed for one item
# After a place: a rune, sigil or infusion slotted into an item there.
SLOTTED = ", slotted into gear"
# Gear a character holds itself, worn or in another equipment tab: a piece
# from the legendary armory is counted there.
_OWN_GEAR = frozenset({"Equipped", "Armory"})
# Gear from the legendary armory: what is slotted into it is named, not
# counted, as the armory may share it between characters and tabs. So is a
# legendary rune, sigil or infusion slotted anywhere: the armory holds one,
# however much gear it fills.
_ARMORY_GEAR = frozenset({"EquippedFromLegendaryArmory", "LegendaryArmory"})
_SHARED = "slotted into gear, not counted (the legendary armory may share it between characters and gear): "
# The place /v2/account/legendaryarmory's items are counted at.
ARMORY_PLACE = "Legendary armory"
# (when fetched (monotonic), every item the legendary armory can hold: how
# many of it)
_ARMORY_ITEMS: tuple[float, dict[int, int]] | None = None
_ARMORY_ITEMS_LOCK = threading.Lock()


def _armory() -> dict[int, int]:
    """Every item the legendary armory can hold, and how many of it (two of
    a ring or a one-handed weapon): /v2/legendaryarmory, public, and asked
    for at most once a day. An extra: when ArenaNet cannot say, none, and it
    is asked again next time."""
    global _ARMORY_ITEMS
    with _ARMORY_ITEMS_LOCK:
        if _ARMORY_ITEMS is not None and time.monotonic() - _ARMORY_ITEMS[0] < _NAMES_TTL_S:
            return _ARMORY_ITEMS[1]
    try:
        data = gw2_client.get("/v2/legendaryarmory", params={"ids": "all"}).data
    except (gw2_client.GW2Error, httpx.HTTPError):
        return {}
    most = {e["id"]: _positive(e.get("max_count")) or 1 for e in data if isinstance(e, dict)
            and _whole(e.get("id")) is not None} if isinstance(data, list) else {}
    if most:
        with _ARMORY_ITEMS_LOCK:
            _ARMORY_ITEMS = (time.monotonic(), most)
    return most


def _armory_items() -> frozenset[int]:
    return frozenset(_armory())


def _needs(called: str, scopes) -> str:
    if not scopes:
        return f"{called} (needs a permission your key lacks)"
    return f"{called} (needs the {' and '.join(scopes)} permission{'s' if len(scopes) > 1 else ''})"


def _add(held: dict[int, dict[str, int]], item_id: int, place: str, count: int) -> None:
    places = held[item_id]
    places[place] = places.get(place, 0) + count


def _tally(slots, place: str, held: dict[int, dict[str, int]]) -> None:
    """What `slots` (ArenaNet's: {id, count, upgrades, infusions}, or null)
    hold of the items in `held`, counted into held[id][place]. An upgrade
    or infusion slotted into one is counted apart, at place + SLOTTED."""
    for slot in slots if isinstance(slots, list) else ():
        if not isinstance(slot, dict):
            continue
        count = _whole(slot.get("count", 1))
        if _whole(slot.get("id")) in held and count is not None and count > 0:
            _add(held, slot["id"], place, count)
        for kind in ("upgrades", "infusions"):
            for inner in slot.get(kind) if isinstance(slot.get(kind), list) else ():
                if _whole(inner) in held:
                    _add(held, inner, f"{place}{SLOTTED}", 1)


def _on_characters(data, wearing: bool, held: dict[int, dict[str, int]], shared: dict[int, list[str]]) -> None:
    """Bags, and with `wearing` gear, of every character, into `held`; whose
    gear from the legendary armory has an item slotted into it, into
    `shared`."""
    for c in data if isinstance(data, list) else ():
        name = _tidy(c.get("name"), 40) if isinstance(c, dict) else ""
        if not name:
            continue
        bags = [b for b in c.get("bags") or () if isinstance(b, dict)] if isinstance(c.get("bags"), list) else []
        _tally(bags, f"{name}'s bags", held)        # a bag itself
        for bag in bags:
            _tally(bag.get("inventory"), f"{name}'s bags", held)
        if wearing and isinstance(c.get("equipment"), list):
            _tally([e for e in c["equipment"] if isinstance(e, dict) and e.get("location") in _OWN_GEAR],
                   f"{name}'s equipment", held)
            for e in c["equipment"]:
                if not isinstance(e, dict) or e.get("location") not in _ARMORY_GEAR:
                    continue
                for kind in ("upgrades", "infusions"):
                    for inner in e.get(kind) if isinstance(e.get(kind), list) else ():
                        where = f"{name}'s gear from the legendary armory"
                        if _whole(inner) in held and where not in shared.setdefault(inner, []):
                            shared[inner].append(where)


class _Reads:
    """What one call reads of an account, and what it could not: a place a
    permission is missing for (`lacking`), or one ArenaNet failed to show
    (`failed`, with its error)."""

    def __init__(self, key: str, granted: frozenset, taken):
        self.key, self.granted, self.taken = key, granted, taken
        self.lacking: list[str] = []
        self.failed: list[str] = []
        self.errors: list[Exception] = []
        self.answered = False

    def look(self, called: str, needs: tuple[str, ...], path: str, read, params=None) -> bool:
        """ArenaNet's answer at `path`, given to `read`, asked only with the
        permissions `needs`; when it can't be, or `read` returns False (an
        answer it can make nothing of), `called` is named instead. Whether
        it was read."""
        missing = [scope for scope in needs if scope not in self.granted]
        if missing:
            self.lacking.append(_needs(called, missing))
            return False
        try:
            data = gw2_client.get(path, key=self.key, params=params).data
        except gw2_client.ScopeMissing as e:
            self.lacking.append(_needs(called, e.scopes))
            return False
        except (gw2_client.Unavailable, gw2_client.Disabled, gw2_client.NotFound, gw2_client.Refused,
                httpx.HTTPError) as e:
            self.failed.append(called)
            self.errors.append(e)
            return False
        self.taken()
        self.answered = True
        if read(data) is False:      # an answer `read` can make nothing of
            self.failed.append(called)
            return False
        return True

    def unread(self) -> list[str]:
        """What was not searched, and why."""
        said = []
        if self.lacking:
            said.append("Not searched: " + "; ".join(self.lacking) + ".")
        if self.failed:
            said.append(f"ArenaNet could not show {_and(self.failed)} just now, so "
                        f"{'it was' if len(self.failed) == 1 else 'they were'} not searched.")
        return said


def _holdings(reads: _Reads, ids) -> tuple[dict[int, dict[str, int]], dict[int, list[str]]]:
    """Where `ids` are held, place by place, and what of them is slotted
    into gear the legendary armory may share: each place asked for only with
    the permissions it needs (_Reads.look). When ArenaNet can show none,
    its first error is raised."""
    held: dict[int, dict[str, int]] = {i: {} for i in ids}
    shared: dict[int, list[str]] = {}
    reads.look("your bank", (), "/v2/account/bank", lambda d: _tally(d, "Bank", held))
    reads.look("your material storage", (), "/v2/account/materials", lambda d: _tally(d, "Material storage", held))
    reads.look("your shared inventory slots", (), "/v2/account/inventory",
               lambda d: _tally(d, "Shared inventory slots", held))
    gear_lacks = [scope for scope in ("builds", "characters") if scope not in reads.granted]
    reads.look("your characters' bags" if gear_lacks else "your characters' bags and gear", ("characters",),
               "/v2/characters", lambda d: _on_characters(d, not gear_lacks, held, shared), params={"ids": "all"})
    if gear_lacks:
        reads.lacking.append(_needs("what your characters wear", gear_lacks))
    reads.look("your legendary armory", ("unlocks",), "/v2/account/legendaryarmory",
               lambda d: _tally(d, ARMORY_PLACE, held))
    if not reads.answered and reads.errors:
        raise reads.errors[0]
    slotted = {i for i, places in held.items() if any(place.endswith(SLOTTED) for place in places)}
    for i in (slotted & _armory_items()) if slotted else ():
        for place in [place for place in held[i] if place.endswith(SLOTTED)]:
            del held[i][place]
            shared.setdefault(i, []).append(place[:-len(SLOTTED)])   # each place is held's once
    return held, shared


def _find(key: str, found: list, notes: list[str], granted: frozenset, taken) -> str:
    """Where `found` are held (_holdings), and what was not searched."""
    reads = _Reads(key, granted, taken)
    held, shared = _holdings(reads, [i.id for i in found])
    lines: list[str] = []
    for item in found:
        places = list(held[item.id].items())
        if places:
            lines.append(f"{item.name}: {sum(count for _, count in places):,} in all")
            lines += [f"- {place}: {count:,}" for place, count in places[:PLACES_SHOWN]]
            if len(places) > PLACES_SHOWN:
                lines.append(f"- …and {len(places) - PLACES_SHOWN} more places")
        if shared.get(item.id):
            lines.append(f"{'- Also ' if places else f'{item.name}: '}{_SHARED}{', '.join(shared[item.id])}")
    after: list[str] = []
    nowhere = [item.name for item in found if not held[item.id] and not shared.get(item.id)]
    if nowhere:
        after.append(("Held nowhere searched: " if lines else "None of these is held anywhere searched: ")
                     + ", ".join(nowhere) + ".")
    after += notes
    after += reads.unread()
    return _fitted(lines, after)


def _fitted(lines: list[str], after: list[str], most: int | None = None) -> str:
    """`lines`, then `after`, in `most` characters (MAX_CHARS). When too
    long, `lines` lose their last whole lines, never part of one, which could
    show a count cut short; `after`, which says what went unread, is kept
    whole."""
    most = MAX_CHARS if most is None else most
    said, tail = "\n".join(lines), "\n".join(after)
    keep = most - (len(tail) + 1 if tail else 0)
    if said and len(said) > keep:
        at = said.rfind("\n", 0, max(0, keep - len(_CUT) + 1))
        said = said[:at].rstrip() + _CUT if at > 0 else _CUT.lstrip()
    return "\n".join(part for part in (said, tail) if part)


MAKE_HEADING = "Still to make, first to last:"


def _between(left_out: int) -> str:
    return f"- …{_count(left_out, 'more step')} between these, left out to fit"


def _plan_fitted(lines: list[str], after: list[str], most: int | None = None, last: int = 1) -> str:
    """A plan in `most` characters (LEGENDARY_MAX_CHARS). Too long, it
    leaves out steps from the middle of what is still to make, the fewest
    that fit, and says how many: the first step (the next to do) stays, and
    the `last` steps (each piece's own Mystic Forge, last in the tree's
    order), with as many before them as after the first, or one more. Only
    when leaving out all the others is not enough is it cut from its end
    (_fitted)."""
    most = LEGENDARY_MAX_CHARS if most is None else most
    tail = "\n".join(after)
    room = most - (len(tail) + 1 if tail else 0)          # as _fitted counts it
    if len("\n".join(lines)) <= room or MAKE_HEADING not in lines:
        return _fitted(lines, after, most)
    at = lines.index(MAKE_HEADING) + 1
    head, steps = lines[:at], lines[at:]
    last = max(1, min(last, len(steps) - 1))
    for left_out in range(1, len(steps) - last):
        kept = len(steps) - left_out
        back = max(last, kept - kept // 2)
        tried = head + steps[:kept - back] + [_between(left_out)] + steps[len(steps) - back:]
        if len("\n".join(tried)) <= room:
            return _fitted(tried, after, most)
    return _fitted(lines, after, most)


def find_item(user_id: str, config, name: str, *, called: str = "gw2_find_item") -> str:
    """Where an item is, for gw2_find_item and /gw2 find."""
    looked: list = []

    def first():
        # The index, before the key is claimed: a name it lacks sends nothing.
        found, notes = _items(name, say_more=True)
        looked.append((found, notes))
        return None if found else "\n".join(notes)

    return _answer(user_id, config, called, ("inventories",),
                   lambda key, taken, granted: _find(key, *looked[0], granted, taken), first=first)


def _make_find(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_find_item(config: RunnableConfig, name: str) -> str:
        """Where the person's own Guild Wars 2 items are, and how many: the bank, material storage, shared inventory slots, characters' bags and gear, and the legendary armory.

        Args:
            config: The RunnableConfig.
            name: The item's name, such as "Mystic Coin" or "ectoplasm".
        """
        return find_item(user_id, config, name)

    return gw2_find_item


FIND_LINE = ("Where the person's own Guild Wars 2 items are: the bank, material storage, bags, gear and the "
             "legendary armory.")


# ── gw2_stats: which gear has a stat combination ────────────────────────────
# Asked "do I have any piece with this stat distribution?" (Giver's),
# Fritz read the list of every template, which had none, and named the
# Marauder trinkets in it (22 December; gw2_stats).

# What can have stats and be worn: a jewel or a rune has them too, and isn't.
_HAS_STATS = frozenset({"Armor", "Weapon", "Trinket", "Back"})
STATS_ITEMS_SHOWN = 8       # pieces named, in a bag or the bank


def _stat_combination(asked: str) -> tuple[str, tuple[str, ...]] | str:
    """The combination `asked` names and what it gives, else what to say: a
    name not kept here is looked for among ArenaNet's own, as a new one."""
    name = gw2_stats.named(asked, gw2_stats.COMBINATIONS)
    if name is not None:
        return name, gw2_stats.COMBINATIONS[name]
    several = gw2_stats.names_in(asked)
    if len(several) > 1:
        return f"One combination at a time: ask for {several[0]}, then for {_and(several[1:])}."
    listed = _public_list("/v2/itemstats", whole=True)
    theirs = gw2_stats.sets_of(listed)
    name = gw2_stats.named(asked, theirs)
    if name is not None:
        return _tidy(name, 40), theirs[name]
    known = {**gw2_stats.COMBINATIONS, **theirs}
    near = gw2_stats.nearest(asked, known)
    return ((f"Guild Wars 2 has no stats called {_tidy(asked, 40)!r}." if listed is not None else
             f"I know no stats called {_tidy(asked, 40)!r}, and ArenaNet couldn't show its list of them just now.")
            + (f" The nearest: {' or '.join(near)}." if near else "") + f" There are: {', '.join(sorted(known))}.")


def _stats_line(name: str, sets: tuple[str, ...]) -> str:
    return f"{name} gives {gw2_stats.gives(sets)}."


def _pieces(slots) -> list[dict]:
    """What of `slots` (ArenaNet's, or null) may be gear: gear never
    stacks, so nothing of which there are more."""
    return [e for e in slots if isinstance(e, dict) and _whole(e.get("id")) is not None
            and e.get("count", 1) == 1] if isinstance(slots, list) else []


def _with_stats(reads: _Reads, name: str, line: str) -> str:
    """`line`, what `name` gives, then each piece of the account's gear that
    has it: by character and equipment template, and in their bags, the
    bank and the shared inventory slots; or that none has, and what was not
    searched."""
    worn: list[tuple[str, list[dict]]] = []        # (whose template, its pieces)
    kept: list[tuple[str, list[dict]]] = []        # (where, what may be gear)
    people: list[str] = []

    def characters(data) -> None:
        found = [c for c in data if isinstance(c, dict) and _tidy(c.get("name"))] if isinstance(data, list) else []
        for c in sorted(found, key=lambda c: -(_whole(c.get("age")) or 0)):
            who = _tidy(c["name"], 40)
            people.append(who)
            tabs = _tabs_of(c.get("equipment_tabs"))
            if not tabs and "builds" in reads.granted:      # what it wears, at least
                worn.append((f"{who} (worn now)", _worn_of(c.get("equipment"), None)))
            for number, called, active, pieces in tabs:
                worn.append((f"{who}, equipment template {number}" + (f" “{called}”" if called else "")
                             + (" (worn now)" if active else ""), pieces))
            bags = c.get("bags") if isinstance(c.get("bags"), list) else []
            kept.append((f"{who}'s bags", [e for bag in bags if isinstance(bag, dict)
                                           for e in _pieces(bag.get("inventory"))]))

    searched = []
    if "builds" not in reads.granted:
        reads.lacking.append(_needs("what your characters wear", ("builds",)))
    if reads.look("your characters' equipment templates and bags", ("characters",), "/v2/characters", characters,
                  params={"ids": "all"}):
        whose = "your one character's" if len(people) == 1 else f"your {len(people)} characters'"
        searched.append(f"{whose} equipment templates and bags" if "builds" in reads.granted else f"{whose} bags")
    for called, path in (("your bank", "/v2/account/bank"), ("your shared inventory slots", "/v2/account/inventory")):
        place = called.removeprefix("your ").capitalize()
        if reads.look(called, (), path, lambda d, place=place: kept.append((place, _pieces(d)))):
            searched.append(called)
    if not reads.answered and reads.errors:
        raise reads.errors[0]

    kinds: dict[int, str] = {}
    gear = _gear({e["id"] for _, pieces in (*worn, *kept) for e in pieces}, kinds)
    # In a bag, what is no gear goes; an item ArenaNet doesn't name is some
    # when stats were chosen for it.
    kept = [(where, [e for e in pieces if (kinds[e["id"]] in _HAS_STATS if e["id"] in kinds else _stat(e) is not None)])
            for where, pieces in kept]
    every = [e for _, pieces in (*worn, *kept) for e in pieces]
    # Every one ArenaNet lists, the blank names too: the gear a character
    # starts in has stats of none, which are not these.
    ids = {_made_of(e, gear)[1] for e in every} - {None}
    called = {entry["id"]: _tidy(entry.get("name"))
              for entry in (gw2_client.get_many("/v2/itemstats", sorted(ids)) if ids else ())
              if isinstance(entry, dict) and _whole(entry.get("id")) is not None}
    want = gw2_stats.key_of(name)
    having = {i for i, stat in called.items() if gw2_stats.key_of(stat) == want}
    # Those that may have it, for all ArenaNet says.
    unsure = sum(1 for e in every if (_made_of(e, gear)[1] not in called if _made_of(e, gear)[1] is not None
                                      else e["id"] not in gear))

    def has(e) -> bool:
        return _made_of(e, gear)[1] in having

    lines = []
    for where, pieces in worn:
        parts = []
        total = sum(1 for e in pieces if has(e))
        for kind, slots in (*SLOT_GROUPS.items(), ("other", None)):
            of = [e for e in pieces if has(e) and (e["slot"] in slots if slots else e["slot"] not in _SLOTS)]
            if of:
                counts = collections.Counter(_made_of(e, gear)[0] or "of no rarity named" for e in of)
                parts.append(f"{kind} " + ", ".join(f"{n} {rarity}" for rarity, n in counts.most_common()))
        if parts:
            lines.append(f"- {where}, {_count(total, 'piece')}: " + "; ".join(parts))
    for where, pieces in kept:
        of = [f"{gear[e['id']][0]} ({_made_of(e, gear)[0]})" if e["id"] in gear else UNNAMED for e in pieces if has(e)]
        if of:
            more = len(of) - STATS_ITEMS_SHOWN
            lines.append(f"- {where}, {_count(len(of), 'piece')}: " + ", ".join(of[:STATS_ITEMS_SHOWN]) + (f", and {more} more" if more > 0 else ""))
    after = []
    if not lines and searched:
        after.append(f"No gear searched has {name} stats: not in {_and(searched)}. Gear with other stats is not {name}.")
    if unsure:
        after.append(f"ArenaNet doesn't name the stats of {_count(unsure, 'other piece')}, so I can't tell whether "
                     f"{'it has' if unsure == 1 else 'they have'} them.")
    after += reads.unread()
    head = [f"Your gear with {name} stats (a piece in several templates is in each):"] if lines else []
    return _fitted([line, *head, *lines], after, EVERY_CHARACTER_MAX_CHARS)


def stats(user_id: str, config, name: str, *, called: str = "gw2_stats") -> str:
    """What a stat combination gives, and the person's gear that has it."""
    looked: list = []

    def first():
        found = _stat_combination(name)       # before the key is claimed
        if isinstance(found, str):
            return found
        looked.append(found)
        return None

    return _answer(user_id, config, called, ("inventories",),
                   lambda key, taken, granted: _with_stats(_Reads(key, granted, taken), looked[0][0],
                                                           _stats_line(*looked[0])),
                   first=first, most=EVERY_CHARACTER_MAX_CHARS)


def _make_stats(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_stats(config: RunnableConfig, name: str) -> str:
        """Which of the person's own Guild Wars 2 gear has a stat combination, such as Viper's or Marauder's, and what it gives: on every character's equipment templates, in their bags, the bank and the shared inventory slots, in one call.

        Args:
            config: The RunnableConfig.
            name: The combination's name, one at a time, such as "Viper's", "Giver's" or "Celestial".
        """
        return stats(user_id, config, name)

    return gw2_stats


STATS_LINE = ("Which of the person's own Guild Wars 2 gear has a stat combination by name (Viper's, Marauder's, "
              "Giver's), worn or in bags and the bank, and what that combination gives.")


# ── gw2_legendary and gw2_goal (plans/16, L2 to L5) ─────────────────────────

LEGENDARY_CHOICES = 8   # names listed when a name matches several legendaries
# Said when gw2_data/forge.json is missing or breaks a rule (gw2_forge).
FORGE_BROKEN = ("My recipe data for legendaries can't be read just now, so I can't plan one; my host's log "
                "says why.")
# How each step still to make is done: where, or what to do, never a word
# that reads as done ("bought" was taken for the person's own purchase, and
# said back so). Short, as a long answer loses its last steps (_fitted).
_HOW = {"forge": "Mystic Forge", "vendor": "buy", "container": "open its container"}
# How a loop's cut item is got the other way, whatever its count: "or buy
# with …".
_ALSO = {"craft": "craft from", "forge": "forge from", "vendor": "buy with", "container": "open"}
UNUSED_SHOWN = 5    # copies named that can't go into a recipe
ROUGH_NOTE = "\"About\": a Mystic Forge result that is random, counted at its average."
# The achievement categories that hold the legendary collections (plans/16,
# § What was verified): weapons, backpacks, armor, trinkets, Aurene's facets,
# the Janthir spear and the Orrax backpack.
LEGENDARY_CATEGORIES = (114, 118, 125, 173, 316, 441, 453)
STEPS_SHOWN = 2             # steps still to do named, for a part's first open collection
STEP_MAX = 100              # past this, a step is cut, at a word
STEP_KEEP = 400             # a step's words kept, before they are cut to say
COLLECTIONS_RETRY_S = 300   # before an index that lacks some is asked for again
# Where a step with no words of its own is named.
_STEP_NAMES = {"Item": "/v2/items", "Skin": "/v2/skins", "Minipet": "/v2/minis"}
COLLECTIONS_NONE = ("ArenaNet could not list the legendary collections just now, so I couldn't check for any "
                    "on the way.")
COLLECTIONS_SOME = "ArenaNet could not list every legendary collection just now, so one on the way may be missing."
# (kept until (monotonic), the achievements, whether that is all of them)
_COLLECTIONS: tuple[float, tuple[gw2_legendary.Achievement, ...], bool] | None = None
_COLLECTIONS_LOCK = threading.Lock()
UNSOLD_SHOWN = 5    # items named that the trading post doesn't sell
COST_UNREAD = "The trading post's prices couldn't be read just now, so there's no estimate of what the rest costs."
ARMOR_UNREAD = ("ArenaNet couldn't give me the legendary armor's weights just now, so I couldn't look for an "
                "armor set by that name.")
# (kept until (monotonic), the legendary armor's pieces)
_ARMOR: tuple[float, tuple[gw2_legendary.Piece, ...]] | None = None
_ARMOR_LOCK = threading.Lock()


def _clipped(text) -> str:
    """A step as said, on one line, cut at the last whole word that fits
    STEP_MAX, with an ellipsis."""
    text = " ".join(text.split()) if isinstance(text, str) else ""
    if len(text) <= STEP_MAX:
        return text
    return text[:STEP_MAX].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _achievement(entry) -> gw2_legendary.Achievement | None:
    """One of /v2/achievements' answers, or None when it can't be used. A
    bit it can't read stays in its place, as an unnamed step: the account
    counts bits by their index."""
    if not isinstance(entry, dict) or _whole(entry.get("id")) is None or not _tidy(entry.get("name")):
        return None
    tiers = entry.get("tiers")
    most = max((_positive(i.get("count")) or 0 for i in tiers if isinstance(i, dict)), default=0) \
        if isinstance(tiers, list) else 0
    if not most:
        return None
    rewards = entry.get("rewards")
    items = frozenset(r["id"] for r in rewards if isinstance(r, dict) and r.get("type") == "Item"
                      and _whole(r.get("id")) is not None) if isinstance(rewards, list) else frozenset()
    bits = entry.get("bits")
    steps = tuple(gw2_legendary.Step(b["type"] if isinstance(b.get("type"), str) else "", _whole(b.get("id")),
                                     _tidy(b.get("text"), STEP_KEEP))
                  if isinstance(b, dict) else gw2_legendary.Step("", None, "")
                  for b in bits) if isinstance(bits, list) else ()
    flags = entry.get("flags")
    repeatable = isinstance(flags, list) and "Repeatable" in flags
    return gw2_legendary.Achievement(entry["id"], _tidy(entry["name"]), most, items, steps, repeatable)


def _collections() -> tuple[tuple[gw2_legendary.Achievement, ...], bool]:
    """The achievements of LEGENDARY_CATEGORIES (public), and whether that
    is all of them. From the achievement index once it is complete
    (gw2_achievements, plan 21's A1), whose job this starts when it is due.
    When the index is not complete, or not whole, ArenaNet is asked as well
    (_collections_asked), and whichever is whole, or has more, is used."""
    try:
        gw2_achievements.kick()
    except Exception as e:  # noqa: BLE001 - the job not starting costs this answer nothing
        logger.warning("gw2: the achievement index's job did not start (%s)", type(e).__name__)
    try:
        held = gw2_achievements.in_categories(LEGENDARY_CATEGORIES)
    except sqlite3.Error as e:
        logger.warning("gw2: the achievement index could not be read (%s)", type(e).__name__)
        held = None
    if held is None:
        return _collections_asked()
    entries, whole = held
    found = tuple(a for a in map(_achievement, entries) if a is not None)
    if whole:
        return found, True
    return max((found, False), _collections_asked(), key=lambda got: (got[1], len(got[0])))


def _collections_asked() -> tuple[tuple[gw2_legendary.Achievement, ...], bool]:
    """The achievements of LEGENDARY_CATEGORIES, asked of ArenaNet, and
    whether that is all of them: kept a day when it is, and a few minutes
    when it isn't. When ArenaNet can't say, none, and it is asked again next
    time."""
    global _COLLECTIONS
    with _COLLECTIONS_LOCK:
        if _COLLECTIONS is not None and time.monotonic() < _COLLECTIONS[0]:
            return _COLLECTIONS[1], _COLLECTIONS[2]
    try:
        data = gw2_client.get("/v2/achievements/categories",
                              params={"ids": ",".join(map(str, LEGENDARY_CATEGORIES))}).data
        categories = [c for c in data if isinstance(c, dict) and _whole(c.get("id")) in LEGENDARY_CATEGORIES] \
            if isinstance(data, list) else []
        listed = list(dict.fromkeys(
            i for c in categories if isinstance(c.get("achievements"), list) for a in c["achievements"]
            if (i := _whole(a.get("id") if isinstance(a, dict) else a)) is not None))
        answered = gw2_client.get_many("/v2/achievements", listed)
    except (gw2_client.GW2Error, httpx.HTTPError):
        return (), False
    found = tuple(a for a in map(_achievement, answered) if a is not None)
    named = {e["id"] for e in answered if isinstance(e, dict) and _whole(e.get("id")) is not None}
    whole = {c["id"] for c in categories} == set(LEGENDARY_CATEGORIES) and named >= set(listed)
    with _COLLECTIONS_LOCK:
        _COLLECTIONS = (time.monotonic() + (_NAMES_TTL_S if whole else COLLECTIONS_RETRY_S), found, whole)
    return found, whole


def _collection_lines(forge, tree, shown: dict, progress: dict | None) -> list[str]:
    """The collections `shown` lead to their parts, in links' order, the
    parts first to last; with what `progress` (the account's, by
    achievement, or None when unread) says of each. A part's first
    collection still open names its next steps: an item, skin or mini by
    its name, then the step's own words. A repeatable one is never done."""
    place = {k: n for n, k in enumerate(tree.order)}
    rows = []   # (part, achievement, the account's entry, the steps left, or None)
    for k in sorted(shown, key=place.__getitem__, reverse=True):
        first = True
        for a in shown[k]:
            entry = progress.get(a.id, {}) if progress is not None else None
            left = None
            if entry is not None and (a.repeatable or entry.get("done") is not True) and first:
                first = False
                bits = entry.get("bits")
                done = {b for b in bits if _whole(b) is not None} if isinstance(bits, list) else set()
                left = [s for n, s in enumerate(a.steps) if n not in done]
            rows.append((k, a, entry, left))
    wanted: dict[str, set[int]] = {}
    for _, _, _, left in rows:
        for s in (left or [])[:STEPS_SHOWN]:
            if s.kind in _STEP_NAMES and s.id is not None:
                wanted.setdefault(s.kind, set()).add(s.id)
    names: dict[tuple[str, int], str] = {}
    for kind, ids in wanted.items():
        try:
            names.update(((kind, i), n) for i, n in _names_of(_STEP_NAMES[kind], ids).items())
        except (gw2_client.GW2Error, httpx.HTTPError):
            pass    # an extra: the step is said by its words alone

    def said_of(step) -> str:
        name, words = names.get((step.kind, step.id)), step.text.rstrip(".")
        return _clipped(f"{name}: {words}" if name and words else name or words)

    lines = ["Collections on the way:" if progress is not None
             else "Collections on the way (your progress was not read):"]
    for k, a, entry, left in rows:
        part = _part(forge, k)
        line = f"- {a.name} (for {part})"
        if entry is None:
            lines.append(line)
            continue
        if entry.get("done") is True and not a.repeatable:
            # Two ledgers: done is not held.
            lines.append(line + (f": done, but {part} isn't held (it may have gone into an earlier craft)."
                                 if k[1] in a.rewards else ": done."))
            continue
        most = _positive(entry.get("max")) or a.most
        line += f": {min(_positive(entry.get('current')) or 0, most):,} of {most:,} done"
        if a.repeatable:
            again = _positive(entry.get("repeated"))
            line += "; it repeats" + (f", finished {_count(again, 'time')} so far" if again else "")
        if left:
            said = [words for s in left if (words := said_of(s))][:STEPS_SHOWN]
            if said:
                more = len(left) - len(said)
                line += ". Next: " + "; ".join(said) + (f"; and {more} more" if more else "")
        lines.append(line + ".")
    return lines


def _day(when) -> str:
    return f"{when.day} {when:%B %Y}"


def _no_legendary(forge: gw2_forge.Forge, asked: str) -> str:
    """Said of a name the recipe data has no legendary for: newer than the
    data, when the item index and the legendary armory say so."""
    found, _ = _items(asked)
    newer = [i.name for i in found if i.id in _armory_items() - forge.targets]
    if newer:
        return (f"{newer[0]} is in the legendary armory, but newer than my recipe data "
                f"({_day(forge.retrieved)}): scripts/build_gw2_forge.py on my host brings that up to date.")
    return f"My recipe data ({_day(forge.retrieved)}) has no legendary called {asked!r}."


def _armor(forge: gw2_forge.Forge) -> tuple[gw2_legendary.Piece, ...] | None:
    """The recipe data's legendary armor, each piece with its weight and
    slot, from ArenaNet's item details: public, and kept a day. None when
    it could not give every target's details just now (nothing is kept)."""
    global _ARMOR
    with _ARMOR_LOCK:
        if _ARMOR is not None and time.monotonic() < _ARMOR[0]:
            return _ARMOR[1]
    targets = sorted(forge.targets)
    try:
        answered = gw2_client.get_many("/v2/items", targets)
    except (gw2_client.GW2Error, httpx.HTTPError):
        return None
    named: set[int] = set()
    pieces = []
    for entry in answered:
        i = _whole(entry.get("id")) if isinstance(entry, dict) else None
        if i is None:
            continue
        named.add(i)
        details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
        slot = details.get("type")
        if entry.get("type") == "Armor" and details.get("weight_class") in gw2_legendary.WEIGHTS:
            pieces.append(gw2_legendary.Piece(i, details["weight_class"], slot if isinstance(slot, str) else ""))
    if not named >= set(targets):
        return None
    found = tuple(pieces)
    with _ARMOR_LOCK:
        _ARMOR = (time.monotonic() + _NAMES_TTL_S, found)
    return found


# Words that only say a name is an armor set: "the legendary … armor set".
_SET_FILLER = {"the", "legendary", "armor", "armour", "set"}


def _sets_named(forge: gw2_forge.Forge, asked: str) -> str:
    """Said after a name that says it is an armor set, or gives a weight,
    when the recipe data has nothing by it: the sets it has, by ArenaNet's
    item details. Asked for "the legendary PvP set", Fritz offered sets
    of his own making; the set's name was there to give."""
    words = set(gw2_legendary.fold(asked).split())
    if not words & (_SET_SAID | {gw2_legendary.fold(w) for w in gw2_legendary.WEIGHTS}):
        return ""
    pieces = _armor(forge)
    if pieces is None:
        return f" {ARMOR_UNREAD}"
    found = sorted(gw2_legendary.sets(forge, pieces))
    return f" The legendary armor sets I can plan: {_and(found)}." if found else ""


_SET_SAID = {"armor", "armour", "set"}


def _set_words(asked: str) -> tuple[str, str | None]:
    """`asked` less the words that only say it is an armor set, or its
    weight; and the weight it names, if any."""
    kept, weight = [], None
    for word in asked.split():
        folded = gw2_legendary.fold(word)
        named = next((w for w in gw2_legendary.WEIGHTS if gw2_legendary.fold(w) == folded), None)
        if named is not None:
            weight = weight or named
        elif folded not in _SET_FILLER:
            kept.append(word)
    return " ".join(kept), weight


class _Target(NamedTuple):
    """What _legendary_target found: the recipe data, the tree, a set's
    title, and what it is saved as (gw2_store.set_goal): its whole name,
    and a set's weight."""

    forge: gw2_forge.Forge
    tree: gw2_legendary.Tree
    title: str | None
    goal: tuple[str, str | None]


def _legendary_set(forge: gw2_forge.Forge, pieces, asked: str, weight,
                   matched: list[int]) -> tuple[str | None, _Target | None]:
    """As _legendary_target, for the armor set `asked` names among
    `pieces`: by its whole name, else by every word, when every target
    the name `matched` is in the sets it names (so "Mist" still lists a
    weapon it matches). (None, None) when it names none. A weight not
    given is asked for, never assumed."""
    found = gw2_legendary.sets(forge, pieces)
    words = " ".join(gw2_legendary.fold(asked).split())
    chosen = [n for n in sorted(found) if gw2_legendary.fold(n) == words]
    if not chosen:
        chosen = [n for n in sorted(found) if all(w in gw2_legendary.fold(n) for w in words.split())]
        within = {i for n in chosen for ids in found[n].values() for i in ids}
        if not set(matched) <= within:  # none chosen holds nothing, and so stops here too
            return None, None
    if len(chosen) > 1:
        shown = chosen[:LEGENDARY_CHOICES]
        rest = f", and {len(chosen) - len(shown)} more" if len(chosen) > len(shown) else ""
        return f"Several armor sets match: {', '.join(shown)}{rest}. Ask by the whole name.", None
    name = chosen[0]
    weights = [w for w in gw2_legendary.WEIGHTS if w in found[name]]
    picked = next((w for w in weights if w.casefold() == _tidy(weight).casefold()), None) if weight else None
    if picked is None:
        return f"{name} armor comes in {_and([w.lower() for w in weights])}: ask again with its weight.", None
    ids = found[name][picked]
    stuck = [_part(forge, ("Item", i)) for i in ids if i in forge.unreached]
    if stuck:
        return (f"I can't plan the {picked.lower()} {name} set: my recipe data, from {_day(forge.retrieved)}, has no "
                f"recipe, vendor or container for {_and(stuck)}."), None
    return None, _Target(forge, gw2_legendary.tree(forge, *ids), f"the {picked.lower()} {name} set",
                         (name, picked.lower()))


def _legendary_target(name, weight=None) -> tuple[str | None, _Target | None]:
    """(None, the _Target) for the one legendary, or armor set with
    `weight`, that `name` names, which it can plan; else (what to say,
    None). A weight in the name ("Obsidian
    Heavy") serves when `weight` is not given. Nobody is sent a key, and
    the account is not read: for a set, ArenaNet's public item details
    are."""
    asked = _tidy(name, gw2_items.NAME_MAX)
    if not asked:
        return "Which legendary? Give its name.", None
    try:
        forge = gw2_forge.load()
    except gw2_forge.ForgeDataError as e:
        logger.warning("gw2: the legendary recipe data can't be used: %s", e)
        return FORGE_BROKEN, None
    ids = gw2_legendary.match(forge, asked)
    names = list(dict.fromkeys(forge.name(i) or f"item {i}" for i in ids))
    note = ""
    if len(names) != 1:
        # A set's name is in each of its pieces' names: six at least.
        bare, named = _set_words(asked)
        matched = gw2_legendary.match(forge, bare)
        if len(matched) >= len(gw2_legendary.SLOTS):
            pieces = _armor(forge)
            if pieces is None:
                note = f" {ARMOR_UNREAD}"
            else:
                said, found = _legendary_set(forge, pieces, bare, weight or named, matched)
                if said is not None or found is not None:
                    return said, found
    if not names:
        return _no_legendary(forge, asked) + (note or _sets_named(forge, asked)), None
    if len(names) > 1:
        shown = names[:LEGENDARY_CHOICES]
        rest = f", and {len(names) - len(shown)} more" if len(names) > len(shown) else ""
        return f"Several legendaries match: {', '.join(shown)}{rest}. Ask by the whole name.{note}", None
    placed = [i for i in ids if i not in forge.unreached]
    if not placed:
        return (f"I can't plan {names[0]}: my recipe data, from {_day(forge.retrieved)}, has no recipe, vendor "
                "or container for it."), None
    if len(placed) > 1:
        return f"{len(placed)} legendaries are called {names[0]}, and I can't tell them apart yet.", None
    return None, _Target(forge, gw2_legendary.tree(forge, placed[0]), None, (names[0], None))


def _part(forge: gw2_forge.Forge, key) -> str:
    kind, i = key
    return (forge.items if kind == "Item" else forge.currencies).get(i) or f"{kind.lower()} {i}"


def _many(key, count) -> str:
    """A count of `key`: coins in gold, silver and copper."""
    return coins(gw2_legendary.whole(count)) if key == ("Currency", COIN) else f"{gw2_legendary.whole(count):,}"


def _amount(forge: gw2_forge.Forge, key, count, rough: bool) -> str:
    many = _many(key, count)
    return f"{'about ' if rough else ''}{many if key == ('Currency', COIN) else f'{many} {_part(forge, key)}'}"


def _learnable(recipe) -> bool:
    """A crafting recipe the account has to learn before it can be made:
    ArenaNet's, whose id /v2/account/recipes lists once it is learned."""
    return "LearnedFromItem" in recipe.flags and recipe.recipe_id is not None


def _how(recipe) -> str:
    if recipe.source == "craft":
        return f"{'/'.join(recipe.disciplines)} {recipe.rating}" if recipe.disciplines and recipe.rating else "craft"
    return _HOW[recipe.source]


def _plan_lines(forge, tree, plan, *, wallet: bool, learned, unused: list[str], armory=None,
                collections: list[str] = (), costs: list[str] = (),
                title: str | None = None) -> tuple[list[str], list[str]]:
    """What `plan` leaves to do, as lines, then what comes after them. The
    lines: what is held toward it; currencies (`wallet`: whether it was
    read), then items, still to get, and their `costs`; the `collections`
    on the way (lines of their own); and what is still to make, first to
    last, each recipe still to learn marked (`learned`, when read). The
    short lists come first, so a long answer is cut in what is to make.
    `title`: what it is called, when not its root's name (a set).
    After: copies `unused` because they can't go into a recipe, the
    "about" note, and the data's date. `armory`: (held there, most it
    holds), when one is held there already."""
    name = _part(forge, tree.root)
    lines = [f"Your legendary armory holds {armory[0]} of {armory[1]} {name}. What another takes, beyond what "
             "you hold:" if armory else f"What {title or name} takes, beyond what you hold:"]
    parts = [k for k in tree.order if k in tree.recipes and plan.took.get(k, 0) > 0]
    if parts:
        lines.append("Held toward it: " + ", ".join(_amount(forge, k, plan.took[k], False) for k in parts) + ".")
    for kind, heading in (("Currency", "Currencies still to get:" if wallet
                           else "Currencies it takes (your wallet was not read):"),
                          ("Item", "Still to get:")):
        short = sorted((k for k in tree.order if k[0] == kind and k not in tree.recipes and plan.left(k) > 0),
                       key=lambda k: _part(forge, k))
        if short:
            lines.append(heading)
        for k in short:
            line = f"- {_amount(forge, k, plan.left(k), k in plan.rough)}"
            if plan.took.get(k, 0) > 0:
                # "; ", not ", ": coin in words has commas of its own.
                line += f" ({_many(k, plan.wanted[k])} needed; {_many(k, plan.took[k])} held)"
            route = forge.route(k[1]) if kind == "Item" else None
            if k in tree.cut and route is not None:
                # A loop's other half: the item it trades for is not walked.
                line += f", or {_ALSO[route.source]} {_and([_part(forge, (i.kind, i.id)) for i in route.ingredients])}"
            elif kind == "Item" and route is None and k[1] not in forge.stored:
                line += ", no recipe I know of"
            lines.append(line)
    lines.extend(costs)
    lines.extend(collections)
    made = [k for k in reversed(tree.order) if k in plan.goes]
    if made:
        lines.append(MAKE_HEADING)
    for k in made:
        recipe = plan.by.get(k) or tree.recipes[k]
        line = f"- {_amount(forge, k, plan.left(k), k in plan.rough)}: {_how(recipe)}"
        if recipe.count != 1:
            loose = k in plan.rough or not recipe.guaranteed
            line += f", {'about ' if loose else ''}{_count(plan.goes[k], 'time')}"
        if learned is not None and _learnable(recipe) and recipe.recipe_id not in learned:
            line += ", recipe not learned yet"
        lines.append(line)
    after = []
    if unused:
        shown = unused[:UNUSED_SHOWN]
        more = f", and {len(unused) - len(shown)} more" if len(unused) > len(shown) else ""
        after.append(f"Not counted, as they can't go into a recipe: {', '.join(shown)}{more}.")
    # Whatever is rough is so because a random recipe above it is made.
    if any(not tree.recipes[k].guaranteed for k in made):
        after.append(ROUGH_NOTE)
    after.append(f"From my recipe data of {_day(forge.retrieved)}: the Guild Wars 2 Wiki's contributors "
                 "(GFDL 1.3) and ArenaNet.")
    return lines, after


def _cost_lines(forge, tree, plan) -> list[str]:
    """What the items still to get come to at the trading post's lowest
    listings now: an estimate, leaving out by name what it doesn't sell
    (account bound, or nobody selling), and saying the currencies are not
    in it. Nothing, when it sells none of them."""
    short = sorted((k for k in tree.order if k[0] == "Item" and k not in tree.recipes and plan.left(k) > 0),
                   key=lambda k: _part(forge, k))
    if not short:
        return []
    try:
        prices = _prices([i for _, i in short])
    except (gw2_client.GW2Error, httpx.HTTPError):
        return [COST_UNREAD]
    total, unsold = 0, []
    for k in short:
        sells = _side(prices[k[1]], "sells") if k[1] in prices else None
        if sells is None:
            unsold.append(_part(forge, k))
        else:
            total += gw2_legendary.whole(plan.left(k)) * sells[0]
    if not total:
        return []
    out = []
    if unsold:
        shown = unsold[:UNSOLD_SHOWN]
        more = f", and {len(unsold) - len(shown)} more" if len(unsold) > len(shown) else ""
        out.append(f"what it doesn't sell ({', '.join(shown)}{more})")
    if any(k[0] == "Currency" and plan.left(k) > 0 for k in tree.order):
        out.append("the currencies above")
    line = f"At the trading post's lowest listings now, the items still to get come to about {coins(total)}."
    return [line + (f" That leaves out {' and '.join(out)}." if out else "")]


def _into(pool: dict, key, count) -> None:
    pool[key] = pool.get(key, 0) + count


def _legendary(reads: _Reads, forge: gw2_forge.Forge, tree, title: str | None = None, before: str = "",
               told: str = "", beneath: list[str] | None = None, ledger: Ledger | None = None) -> str:
    """How far the account is from `tree`'s target: what it holds of every
    item in the tree, outside the legendary armory and gear slots (an
    armory copy is never an ingredient), and in its wallet, netted
    (gw2_legendary.net). The armory says only whether the target is owned,
    and how many more it may hold (a second ring, say). Recipes known are
    read only when one still to make has to be learned, and achievement
    progress only when a collection leads to a part still short.
    A set (`title`): a piece held, or in the armory, is done, and the rest
    are planned together. `before`, a line said first (JUST_RUN); `told`,
    one said before a plan alone (BENEATH). `beneath`, if given, gets the
    plan as the person is to see it: without those two. `ledger`, if given,
    gets what the plan's card shows."""
    first = [before] if before else []
    keys = set(tree.order)
    ids = {i for kind, i in keys if kind == "Item"}
    if ("Currency", gw2_legendary.INSIGHT) in keys:
        ids.update(gw2_legendary.INSIGHT_ITEMS)
    held, _ = _holdings(reads, ids)
    pool: dict = {}
    for i, places in held.items():
        count = sum(n for place, n in places.items() if place != ARMORY_PLACE and not place.endswith(SLOTTED))
        if count:
            _into(pool, gw2_legendary.key_of("Item", i), count)
    done: list[str] = []
    if tree.others:
        left = []
        for root in tree.roots:
            if held[root[1]].get(ARMORY_PLACE):
                done.append(f"{_part(forge, root)} (your legendary armory)")
            elif pool.get(root):
                done.append(f"{_part(forge, root)} (held)")
            else:
                left.append(root[1])
        if not left:
            return _fitted([*first, f"{title[:1].upper()}{title[1:]} is yours already: {', '.join(done)}."],
                           reads.unread(),
                           LEGENDARY_MAX_CHARS)
        tree = gw2_legendary.tree(forge, *left)
    name = _part(forge, tree.root)
    owned = held[tree.target].get(ARMORY_PLACE, 0)
    most = _armory().get(tree.target, 1) if owned else 1
    if owned >= most:
        return _fitted([*first, f"{name} is yours already: it is in your legendary armory."
                        + (f" It holds {owned} of {most}, as many as it can." if most > 1 else "")], reads.unread(),
                           LEGENDARY_MAX_CHARS)
    if pool.get(tree.root):
        return _fitted([*first, f"You hold {name} already."
                        + (f" Your legendary armory holds {owned} of {most}." if owned else "")], reads.unread(),
                           LEGENDARY_MAX_CHARS)

    def wallet(data) -> bool:
        if not isinstance(data, list):
            return False
        for entry in data:
            if isinstance(entry, dict) and _whole(entry.get("id")) is not None and _positive(entry.get("value")):
                _into(pool, ("Currency", entry["id"]), entry["value"])
        return True

    read = (not any(kind == "Currency" for kind, _ in keys)
            or reads.look("your wallet", ("wallet",), "/v2/account/wallet", wallet))
    plan = gw2_legendary.net(tree, pool)
    learned = None
    if any(_learnable(tree.recipes[k]) for k in plan.goes):
        known: set[int] = set()

        def recipes(data) -> bool:
            if not isinstance(data, list):
                return False
            known.update(i for i in data if _whole(i) is not None)
            return True

        if reads.look("which recipes you know", ("unlocks",), "/v2/account/recipes", recipes):
            learned = frozenset(known)
    unused = []
    for k in tree.order:
        if k[0] != "Item" or k in tree.roots or plan.left(k) <= 0:
            continue
        places = held.get(k[1], {})
        if places.get(ARMORY_PLACE):
            unused.append(f"{_part(forge, k)} (your legendary armory)")
        if any(place.endswith(SLOTTED) for place in places):
            unused.append(f"{_part(forge, k)} (slotted into gear)")
    costs = _cost_lines(forge, tree, plan)
    achievements, whole = _collections()
    shown = {k: a for k, a in gw2_legendary.links(forge, tree, achievements).items() if plan.left(k) > 0}
    collections: list[str] = []
    if shown:
        progress: dict[int, dict] = {}

        def account(data) -> bool:
            if not isinstance(data, list):
                return False
            progress.update((e["id"], e) for e in data if isinstance(e, dict) and _whole(e.get("id")) is not None)
            return True

        # The whole list, not ?ids=: ArenaNet answers 404 both for ids with
        # no progress yet and at random (its issue 141).
        read_progress = reads.look("your achievement progress", ("progression",), "/v2/account/achievements",
                                   account)
        collections = _collection_lines(forge, tree, shown, progress if read_progress else None)
    lines, after = _plan_lines(forge, tree, plan, wallet=read, learned=learned, unused=unused,
                               armory=(owned, most) if owned else None, collections=collections, costs=costs,
                               title=title)
    if done:
        lines.insert(1, f"Already yours: {', '.join(done)}.")
    head = [*first, told] if told else first
    lines[:0] = head
    if not whole:
        after.insert(-1, COLLECTIONS_SOME if achievements else COLLECTIONS_NONE)
    said = _plan_fitted(lines, after + reads.unread(), last=len(tree.roots))
    if beneath is not None:
        # A plan cut to fit keeps its first lines, those said before it too.
        beneath.append(said.removeprefix("".join(f"{line}\n" for line in head)))
    if ledger is not None:
        _plan_ledger(ledger, forge, tree, plan, done, title or name, notes=reads.unread(), costs=costs, foot=after[-1])
        if owned:
            ledger.notes.insert(0, f"Your legendary armory holds {owned} of {most} already.")
    return said


NEAREST = 5             # of what is still to get, on a legendary's card


def _plan_ledger(ledger: Ledger, forge, tree, plan, done: list[str], title: str, *, notes: list[str],
                 costs: list[str], foot: str) -> None:
    """What a legendary's card shows of its plan: what it is made of and which
    of that is in hand, a set's pieces for a set; and, of all that is still to
    get, what is nearest."""
    def begun(key, seen: set) -> bool:
        if key in seen:
            return False
        seen.add(key)
        return plan.took.get(key, 0) > 0 or any(begun(part, seen) for part, _ in tree.needs.get(key, ()))

    def step(key, count) -> Step:
        name = _part(forge, key)
        return Step(name if count == 1 else f"{_many(key, count)} {name}", plan.left(key) <= 0, begun(key, set()))
    if done or tree.others:
        ledger.called = "pieces"
        ledger.steps = [Step(name.rsplit(" (", 1)[0], True, True) for name in done] + [step(k, 1) for k in tree.roots]
    else:
        ledger.steps = [step(k, count) for k, count in tree.needs.get(tree.root, ())]
    short = sorted((k for k in tree.order if k not in tree.recipes and plan.left(k) > 0),
                   key=lambda k: (-plan.took.get(k, 0) / plan.wanted[k], _part(forge, k)))
    more = len(short) - NEAREST
    if short:
        ledger.parts.append(Part("Nearest to done" if more > 0 else "Still to get", f"and {more} more after these" if more > 0 else "",
                                 None, tuple((f"{_many(k, plan.took.get(k, 0))} of {'about ' if k in plan.rough else ''}"
                                              f"{_many(k, plan.wanted[k])}", _part(forge, k)) for k in short[:NEAREST])))
    ledger.parts += [Part("", lines=(("", cost),)) for cost in costs]
    ledger.seal, ledger.notes, ledger.foot = "laurel", notes, foot
    ledger.title = title[:1].upper() + title[1:]


# Said by gw2_goal and /gw2 goal.
NO_GOAL_SAVED = "You have no Guild Wars 2 goal saved."
GOAL_CLEARED = "I have deleted the Guild Wars 2 goal you saved."
# Said by /gw2 legendary given no name, and no goal saved.
NO_GOAL = ("Which legendary? Give its name, or save one as your goal (/gw2 goal set on Discord) and I'll "
           "answer for it when you name none.")
# Said to the model when gw2_legendary is given no name, none was just run
# with /gw2 legendary, and no goal is saved. Told "Which legendary?", two
# models asked the person (plan 18, M9's second round), though they had
# named Wages of Stars in that very message, and one made a set of it up.
NAME_IT = ("Your call named no legendary, and no goal is saved. If the person named a legendary or an armor "
           "set, call gw2_legendary again with that name. If not, ask them which they mean.")
# Said first when gw2_legendary, given no name, answers for the one the
# person just ran /gw2 legendary for, and another is their saved goal: "how
# far am I from my goal?" is asked with no name too.
JUST_RUN = ("For {shown}, which they just ran /gw2 legendary for. Their saved goal is {goal}: for that, call "
            "gw2_legendary with its name.")
# Said to the model before a plan that the person is shown beneath his
# reply (turn_flags.gw2_beneath, which ask_stuff shows). Gemma 4, its
# thinking off, gave the Incinerator's 55 lines in four sentences (M9's
# live trial), where gpt-oss had given them all; told to give every line,
# it still cut the plan on Discord four times in five. What it never writes
# it can't cut. Not where the reply isn't read whole (the desk's bubble,
# /voice on Discord, a reminder: mister_fritz.BENEATH_SURFACES), nor for
# /gw2 legendary, which shows the person the plan itself.
BENEATH = ("The person is shown this whole plan beneath your reply, every line as it is written here, so "
           "don't write it out again. Say in a sentence or two how far they are, or answer what they asked "
           "from these lines.")


def _goal_shown(kept: gw2_store.Goal) -> str:
    return f"the {kept.weight} {kept.name} set" if kept.weight else kept.name


def _noted_legendary(config) -> tuple[str, str | None] | None:
    """The legendary, and the weight, the person ran /gw2 legendary for just
    before this turn (take_asked put it in turn_flags.gw2_asked); None when
    they ran none, another command, or it for their goal."""
    noted = getattr(_flags(config), "gw2_asked", None)
    if not (isinstance(noted, tuple) and len(noted) == 3):
        return None
    command, named, worn = noted
    return (named, worn) if command == "/gw2 legendary" and named else None


def legendary(user_id: str, config, name: str | None, weight: str | None = None, *,
              called: str = "gw2_legendary", ledger: Ledger | None = None) -> str:
    """How far one is from a legendary, or an armor set of `weight`, for
    gw2_legendary and /gw2 legendary: with no name, the one the person just
    ran /gw2 legendary for (_noted_legendary), else the goal saved
    (gw2_store.goal)."""
    chosen: list = []
    before: list[str] = []

    def first():
        # The recipe data, before the key is claimed: a name it can't plan
        # sends no key.
        asked, of, goal = name, weight, None
        if not _tidy(name):
            # "This legendary", just after /gw2 legendary: that one, the
            # system prompt says. With thinking off, Gemma 4 called this with
            # no name for it five times in five, and asked the person which.
            # A weight given now is newer than the command's.
            noted = _noted_legendary(config)
            kept = gw2_store.goal(user_id)
            if noted:
                asked, of, goal = noted[0], weight or noted[1], kept
            elif kept is not None:
                asked, of = kept.name, kept.weight
            else:
                return NAME_IT if called == "gw2_legendary" else NO_GOAL
        said, found = _legendary_target(asked, of)
        chosen.append(found)
        if goal is not None:
            if said is None and found.goal != (goal.name, goal.weight):
                before.append(JUST_RUN.format(shown=found.title or found.goal[0], goal=_goal_shown(goal)))
            elif said is not None and asked.casefold() != goal.name.casefold():
                shown = f"“{asked}”"
                said = f"{JUST_RUN.format(shown=shown, goal=_goal_shown(goal))}\n{said}"
        return said

    def work(key, taken, granted):
        found = chosen[0]
        # Where his reply is read, the plan goes beneath it, and the model is
        # told so (BENEATH). The command shows it itself.
        shown = getattr(_flags(config), "gw2_beneath", None) if called == "gw2_legendary" else None
        kept = shown if isinstance(shown, list) else None
        return _legendary(_Reads(key, granted, taken), found.forge, found.tree, found.title,
                          before[0] if before else "", BENEATH if kept is not None else "", kept, ledger)

    return _answer(user_id, config, called, ("inventories",), work, first=first, most=LEGENDARY_MAX_CHARS)


def goal(user_id: str, config, name: str | None = None, weight: str | None = None, *, clear: bool = False,
         called: str = "gw2_goal") -> str:
    """The person's saved goal, for gw2_goal and /gw2 goal set: with
    `name`, the legendary, or armor set of `weight`, it names saved by its
    whole name, once it can be planned; with `clear`, deleted; with
    neither, said. Only for somebody gw2_legendary serves (_answer: a
    usable key with inventories), and no key is sent."""
    def first():
        if clear:
            if not gw2_store.clear_goal_of(user_id):
                return NO_GOAL_SAVED
            fritz_utils.did(config, "cleared your Guild Wars 2 goal")
            return GOAL_CLEARED
        if not _tidy(name):
            kept = gw2_store.goal(user_id)
            return f"Your Guild Wars 2 goal is {_goal_shown(kept)}." if kept is not None else NO_GOAL_SAVED
        said, found = _legendary_target(name, weight)
        if said is not None:
            return said
        kept = gw2_store.set_goal(user_id, *found.goal)
        if kept is None:
            return NO_KEY
        fritz_utils.did(config, "set your Guild Wars 2 goal")
        return (f"I shall keep {_goal_shown(kept)} in mind as your goal. Ask how far you are from your goal, "
                "or use /gw2 legendary without a name, and I'll answer for it.")

    # first() always answers, so the key is never claimed.
    return _answer(user_id, config, called, ("inventories",), lambda key, taken, granted: NO_KEY, first=first)


def legendary_names(typed: str) -> list[str]:
    """For /gw2 legendary's autocomplete: the legendaries the recipe data can
    plan, and the armor sets once their pieces are kept (_armor), whose
    names hold every word of `typed`, by name. Nobody is asked anything."""
    try:
        forge = gw2_forge.load()
    except gw2_forge.ForgeDataError:
        return []
    words = gw2_legendary.fold(typed or "").split()
    names = {forge.name(i) for i in forge.targets if i not in forge.unreached}
    with _ARMOR_LOCK:
        armor = _ARMOR[1] if _ARMOR is not None and time.monotonic() < _ARMOR[0] else None
    if armor is not None:
        names.update(gw2_legendary.sets(forge, armor))
    return sorted(n for n in names if n and all(word in gw2_legendary.fold(n) for word in words))


def _loose_weight(said) -> str | None:
    """An armor weight the model gave, as "light", "medium" or "heavy" (any
    case, or a word of a phrase: "Heavy armor", "(heavy)"), else None: no
    weight, never a refused call. "not applicable" was refused once, and
    the model made up its answer rather than call again. Two weights, or a
    "not", are none."""
    if not isinstance(said, str):
        return None
    words = set(re.findall(r"[a-z]+", said.casefold()))
    found = words & set(_WEIGHT_NAMES)
    return found.pop() if len(found) == 1 and not words & _NOT else None


_WEIGHT_NAMES = ("light", "medium", "heavy")
_NOT = frozenset({"not", "no", "non", "never"})
# Offered as the three, taken loosely (_loose_weight).
_Weight = Annotated[Literal["light", "medium", "heavy"] | None, BeforeValidator(_loose_weight)]


def _make_legendary(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_legendary(config: RunnableConfig, name: str | None = None, weight: _Weight = None) -> str:
        """How far the person is from a Guild Wars 2 legendary, or a legendary armor set: what they hold toward it, what is still to make, in order, the materials and currencies still to get and roughly what they cost on the trading post, and the collections still open on the way.

        Args:
            config: The RunnableConfig.
            name: The legendary's name, such as "Twilight", "Aurene's Insight" or "Perfected Envoy Helmet", or an armor set's, such as "Perfected Envoy". Leave it out when they ask about their goal, or how far they are, without naming one: the one they just ran /gw2 legendary for is used, or else their saved goal.
            weight: An armor set's weight class. Ask the person for it, never guess.
        """
        return legendary(user_id, config, name, weight)

    return gw2_legendary


def _make_goal(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_goal(config: RunnableConfig, name: str | None = None, weight: _Weight = None,
                 clear: bool = False) -> str:
        """The person's saved Guild Wars 2 goal: a legendary, or legendary armor set, that gw2_legendary answers for when they ask how far they are without naming one. With a name, saves it in place of any other; with clear, deletes it; with neither, says what it is. Save one only when they ask you to keep it in mind or make it their goal.

        Args:
            config: The RunnableConfig.
            name: The legendary's or armor set's name, as gw2_legendary takes it.
            weight: An armor set's weight class. Ask the person for it, never guess.
            clear: Delete their goal.
        """
        return goal(user_id, config, name, weight, clear=clear)

    return gw2_goal


LEGENDARY_LINE = ("How far the person is from a Guild Wars 2 legendary (a weapon, an armor piece or set, or "
                  "another), or from their saved goal: what they hold toward it, what is still to make, what is "
                  "still to get and roughly its cost, and the collections on the way.")
GOAL_LINE = ("The person's saved Guild Wars 2 goal, a legendary or armor set: save it, say it, or delete it. "
             "gw2_legendary answers for it when they name none.")
# Said once in the system prompt to anyone offered these tools: asked how
# close he was to Wages of Stars, a player was told it was a sword that
# took "200 Wages of Stars", then given a plan of "PvP duels" and "PvP
# Helm Parts", after a call the model never tried again. Calling again is
# only for a call that was wrong: ArenaNet down, or the index building,
# is said to the person, never called through (each is retried already),
# and a weight or a fuller name is the person's to give.
# ── gw2_achievements (plans/21, A2) ─────────────────────────────────────────

ACHIEVEMENTS_BUILDING = ("I am still putting together Guild Wars 2's list of achievements, which takes a minute or "
                         "two the first time: ask again shortly.")
ACHIEVEMENTS_UNREAD = "My list of Guild Wars 2 achievements couldn't be read just now: ask again shortly."
# Said whenever the points in all are given (plan 21, risk 2).
POINTS_WARNING = ("as the API counts them, which leaves out some old festival achievements, so the game's panel "
                  "shows more")
NEAREST_SHOWN = 10          # the nearest to done, of all
NEAREST_IN_PLACE = 5        # the nearest to done, in a category or group
STEPS_LISTED = 10           # a collection's steps still to do, named
WORDS_MAX = 200             # an achievement's own words, said
PARTS_LISTED = 25           # a group's categories, each on a line
# Left out of "nearest": they come round again, so are never nearly done,
# or the game leaves them out of its own list of the nearly complete.
_NEVER_NEAR = frozenset({"Daily", "Weekly", "Monthly", "Repeatable", "IgnoreNearlyComplete"})
EXACT_SHOWN = 3             # achievements, categories or groups of one whole name, each answered
# Their points are counted in /v2/account's daily_ap and monthly_ap.
_OWN_FIGURES = frozenset({"Daily", "Weekly", "Monthly"})
# ArenaNet's colour markup in an achievement's words: <c=@flavor>…</c>.
_MARKUP = re.compile(r"</?c(?:=[^>]*)?>", re.IGNORECASE)


def _words(text) -> str:
    """An achievement's own words, on one line, without markup, cut at a word."""
    if not isinstance(text, str):
        return ""
    text = " ".join(_MARKUP.sub("", text).split())
    if len(text) <= WORDS_MAX:
        return text
    return text[:WORDS_MAX].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _tiers(data: dict) -> list[tuple[int, int]]:
    """An achievement's tiers: (count, points), each count above nought."""
    tiers = data.get("tiers")
    found = []
    for t in tiers if isinstance(tiers, list) else ():
        count = _positive(t.get("count")) if isinstance(t, dict) else None
        points = _whole(t.get("points")) if isinstance(t, dict) else None
        if count is not None:
            found.append((count, max(0, points or 0)))
    return sorted(found)


def _flags_of(data: dict) -> frozenset:
    flags = data.get("flags")
    return frozenset(f for f in flags if isinstance(f, str)) if isinstance(flags, list) else frozenset()


def _points(data: dict, entry: dict | None) -> tuple[int, int]:
    """(earned, most) of an achievement's points, as the sites count them:
    each tier reached (all, once done); for a repeatable one, all its tiers
    for each time it was finished (`repeated` counts them all, the first
    too), and the tiers reached in this round; never past its point_cap.
    `most` is the cap, or its tiers' points; one that repeats with no cap
    may pass it."""
    tiers = _tiers(data)
    total = sum(points for _, points in tiers)
    cap = _positive(data.get("point_cap"))
    most = cap if cap is not None else total
    if not entry:
        return 0, most
    current = max(0, _whole(entry.get("current")) or 0)
    repeats = _positive(entry.get("repeated"))
    if repeats:
        # A round whose last tier is reached is one of `repeats` already.
        last = tiers[-1][0] if tiers else 0
        earned = repeats * total + sum(points for count, points in tiers if current >= count and current < last)
    else:
        done = entry.get("done") is True
        earned = sum(points for count, points in tiers if done or current >= count)
    if cap is not None:
        earned = min(earned, cap)
    return earned, most


def _goal(data: dict, entry: dict | None) -> int:
    """How much an achievement asks: the account's max, or its last tier's count."""
    tiers = _tiers(data)
    return _positive((entry or {}).get("max")) or (tiers[-1][0] if tiers else 0)


def _is_done(entry: dict | None) -> bool:
    return bool(entry) and entry.get("done") is True


def _open(data: dict, entry: dict | None) -> tuple[int, int] | None:
    """(current, goal) of one started and not done, that doesn't come round
    again and has a count: None for any other."""
    if not entry or _is_done(entry) or _flags_of(data) & _NEVER_NEAR:
        return None
    goal = _goal(data, entry)
    current = _whole(entry.get("current")) or 0
    if not goal or current <= 0 or current >= goal:
        return None
    return current, goal


def _nearest_lines(data: dict[int, dict], progress: dict[int, dict], shown: int, categories=None) -> list[str]:
    """The achievements of `data` nearest to done (_open), closest first by
    current / goal, then by fewest to go: at most `shown`, each with its
    category when `categories` names them."""
    rows = []
    for i, d in data.items():
        got = _open(d, progress.get(i))
        if got is not None:
            current, goal = got
            rows.append((-current / goal, goal - current, _tidy(d.get("name")), i, current, goal))
    rows.sort()
    lines = []
    for _, _, name, i, current, goal in rows[:shown]:
        where = f" ({categories[i]})" if categories and categories.get(i) else ""
        lines.append(f"- {name}{where}: {current:,} of {goal:,}")
    return lines


def _account_achievements(key: str, taken) -> dict[int, dict]:
    """The account's progress, by achievement: the whole list, as the
    legendary planner asks it (an id with none is simply not in it)."""
    data = gw2_client.get("/v2/account/achievements", key=key).data
    taken()
    if not isinstance(data, list):
        raise gw2_client.Unavailable()
    return {e["id"]: e for e in data if isinstance(e, dict) and _whole(e.get("id")) is not None}


def _step_words(steps) -> list[str]:
    """Each of `steps` as said: an item, skin or mini by its name (the item
    index first), then the step's own words; "" for one with neither."""
    wanted: dict[str, set[int]] = {}
    for s in steps:
        if s.kind in _STEP_NAMES and s.id is not None:
            wanted.setdefault(s.kind, set()).add(s.id)
    names: dict[tuple[str, int], str] = {}
    for kind, ids in wanted.items():
        try:
            got = gw2_items.names(ids) if kind == "Item" else _names_of(_STEP_NAMES[kind], ids)
        except (gw2_client.GW2Error, httpx.HTTPError, sqlite3.Error):
            continue    # an extra: the step is said by its words alone
        names.update(((kind, i), name) for i, name in got.items())
    said = []
    for s in steps:
        name, words = names.get((s.kind, s.id)), s.text.rstrip(".")
        said.append(_clipped(f"{name}: {words}" if name and words else name or words))
    return said


def _one_lines(found: gw2_achievements.Found, data: dict, entry: dict | None) -> list[str]:
    """One achievement: what it asks, the account's progress and points,
    and for a collection, its steps still to do."""
    lines = [found.name + (f" ({found.category})" if found.category else "")]
    words = _words(data.get("requirement")) or _words(data.get("description"))
    if words:
        lines.append(f"It asks: {words}")
    tiers = _tiers(data)
    earned, most = _points(data, entry)
    goal = _goal(data, entry)
    repeats = "Repeatable" in _flags_of(data)
    if entry is None:
        lines.append(f"Not started: 0 of {goal:,}, {_count(most, 'point')}." if goal else "Not started.")
    elif _is_done(entry) and not repeats:
        lines.append(f"Done: all {_count(most, 'point')}.")
    else:
        current = min(max(0, _whole(entry.get("current")) or 0), goal) if goal else 0
        reached = sum(1 for count, _ in tiers if current >= count)
        lines.append(f"Progress: {current:,} of {goal:,}; tier {reached} of {len(tiers)} reached, "
                     f"{earned:,} of {_count(most, 'point')}." if goal
                     else f"Started: {earned:,} of {_count(most, 'point')}.")
    if repeats:
        again = _positive((entry or {}).get("repeated"))
        lines.append("It repeats" + (f": finished {_count(again, 'time')} so far" if again else "") + ".")
    parsed = _achievement({**data, "id": found.id})
    steps = parsed.steps if parsed is not None else ()
    if steps and not (_is_done(entry) and not repeats):
        bits = (entry or {}).get("bits")
        done = {b for b in bits if _whole(b) is not None} if isinstance(bits, list) else set()
        left = [s for n, s in enumerate(steps) if n not in done]
        lines.append(f"Steps done: {len(steps) - len(left):,} of {len(steps):,}.")
        if left:
            said = [words for words in _step_words(left[:STEPS_LISTED]) if words]
            more = len(left) - len(said)
            lines.append("Still to do: " + "; ".join(said) + (f"; and {more:,} more" if more else "") + "." if said
                         else f"Still to do: {_count(len(left), 'step')}, which ArenaNet doesn't name just now.")
    return lines


def _counted(data: dict[int, dict], progress: dict[int, dict]) -> tuple[int, int, int, int]:
    """(done, started and not done, points earned, points in all) of `data`."""
    done = started = earned = most = 0
    for i, d in data.items():
        entry = progress.get(i)
        got, cap = _points(d, entry)
        earned, most = earned + got, most + max(cap, got)
        if _is_done(entry):
            done += 1
        elif entry and (_whole(entry.get("current")) or 0) > 0:
            started += 1
    return done, started, earned, most


def _place_lines(place: gw2_achievements.Place, progress: dict[int, dict]) -> list[str]:
    """A category or group: done, started and points, a group's categories
    each on a line, then the nearest to done in it."""
    data = gw2_achievements.entries(place.achievements)
    done, started, earned, most = _counted(data, progress)
    title = place.name + (f" ({place.group})" if place.group else "")
    lines = [f"{title}: {done:,} of {_count(len(data), 'achievement')} done, {started:,} more started; "
             f"{earned:,} of {_count(most, 'point')}."]
    if place.kind == "group":
        for name, ids in place.parts[:PARTS_LISTED]:
            part = {i: data[i] for i in ids if i in data}
            got = _counted(part, progress)
            lines.append(f"- {name}: {got[0]:,} of {len(part):,} done")
        if len(place.parts) > PARTS_LISTED:
            more = len(place.parts) - PARTS_LISTED
            lines.append(f"- …and {more:,} more categor{'y' if more == 1 else 'ies'}")
    # A group's: the first of its own categories that lists each.
    categories = {i: name for name, ids in reversed(place.parts) for i in ids} if place.kind == "group" else None
    near = _nearest_lines(data, progress, NEAREST_IN_PLACE, categories)
    if near:
        lines += ["Nearest to done in it:", *near]
    unnamed = len(set(place.achievements) - set(data))
    if unnamed:
        lines.append(f"{_count(unnamed, 'achievement')} it lists {'is' if unnamed == 1 else 'are'} not in "
                     "ArenaNet's data, so not counted.")
    return lines


def _unnamed(n: int, what: str) -> str:
    return (f"{_count(n, 'achievement')} on your account {'is' if n == 1 else 'are'} not in ArenaNet's data (the "
            f"API doesn't name {'it' if n == 1 else 'them'}), so {what}.")


def _nearest_of_all(progress: dict[int, dict]) -> list[str]:
    data = gw2_achievements.entries(progress)
    near = _nearest_lines(data, progress, NEAREST_SHOWN, gw2_achievements.categories_of(data))
    lines = (["Nearest to done (started and not done; dailies, weeklies and repeatables left out):", *near] if near
             else ["You have no achievement started and not yet done, leaving out dailies, weeklies and "
                   "repeatables."])
    unnamed = sum(1 for i, entry in progress.items() if i not in data and not _is_done(entry))
    if unnamed:
        lines.append(_unnamed(unnamed, "not listed here"))
    return lines


def _total_lines(key: str, progress: dict[int, dict]) -> list[str]:
    """The points in all, as the sites count them (_points), with the
    daily and monthly points /v2/account gives: never what the game says."""
    data = gw2_achievements.entries(progress)
    earned = sum(_points(d, progress[i])[0] for i, d in data.items() if not _flags_of(d) & _OWN_FIGURES)
    done = sum(1 for entry in progress.values() if _is_done(entry))
    started = sum(1 for entry in progress.values() if not _is_done(entry) and (_whole(entry.get("current")) or 0) > 0)
    daily = None
    try:
        account = gw2_client.get("/v2/account", key=key).data
        if isinstance(account, dict) and _whole(account.get("daily_ap")) is not None:
            daily = max(0, account["daily_ap"]) + max(0, _whole(account.get("monthly_ap")) or 0)
    except (gw2_client.Unavailable, gw2_client.Disabled, gw2_client.NotFound, gw2_client.Refused,
            httpx.HTTPError):
        pass
    lines = [f"Achievement points: {earned + (daily or 0):,}, {POINTS_WARNING}.", f"- From achievements: {earned:,}"]
    if daily is not None:
        lines.append(f"- From dailies and monthlies: {daily:,}")
    lines.append(f"Achievements done: {done:,}; started and not yet done: {started:,}.")
    after = []
    if daily is None:
        after.append("ArenaNet couldn't show the points from dailies and monthlies just now, so they aren't counted.")
    unnamed = len(set(progress) - set(data))
    if unnamed:
        after.append(_unnamed(unnamed, "their points aren't counted"))
    return lines + after


def _choice(asked: str, found: list, what: str, within: str = "") -> tuple[list, bool] | str:
    """Those of `found` (search() or places()) that `asked` names, and
    whether more are named so, or what to say instead. Named in whole,
    each so named, at most EXACT_SHOWN, since no more words could tell two
    of one name apart; matched only in part, the one, or else the closest
    few to choose from; or none by that name."""
    where = f" in {within}" if within else ""
    if not found:
        return f"I know of no Guild Wars 2 {what} called {asked!r}{where}."
    exact = [f for f in found if f.exact]
    if exact:
        return exact[:EXACT_SHOWN], len(exact) > EXACT_SHOWN
    if len(found) == 1:
        return found, False
    listed = found[:gw2_achievements.FOUND_MAX]
    more = len(found) > gw2_achievements.FOUND_MAX

    def said(f) -> str:
        if isinstance(f, gw2_achievements.Found):
            return f"{f.name} ({f.category})" if f.category else f.name
        return f"{f.name} (a group)" if f.kind == "group" else (f"{f.name} ({f.group})" if f.group else f.name)

    names = "; ".join(said(f) for f in listed) + ("; and more" if more else "")
    return f"No Guild Wars 2 {what} is called {asked!r}{where}. The closest: {names}. Ask which they mean."


def achievements(user_id: str, config, name: str = "", category: str = "", nearest: bool = False, *,
                 called: str = "gw2_achievements") -> str:
    """The account's achievements, for gw2_achievements and /gw2
    achievements: one by `name` (within `category`, if given), a category
    or group, the nearest to done, or with none of them, the points in all.
    The names are found in the index before the key is claimed."""
    asked_name = _tidy(name, gw2_achievements.NAME_MAX)
    asked_place = _tidy(category, gw2_achievements.NAME_MAX)
    chosen: dict = {"places": [], "more": ""}

    def first():
        try:
            gw2_achievements.kick()
        except Exception as e:  # noqa: BLE001 - the job not starting costs this answer nothing
            logger.warning("gw2: the achievement index's job did not start (%s)", type(e).__name__)
        try:
            if not gw2_achievements.ready():
                return ACHIEVEMENTS_BUILDING
            places = []
            if asked_place:
                got = _choice(asked_place, gw2_achievements.places(asked_place, gw2_achievements.FOUND_MAX + 1),
                              "achievement category or group")
                if isinstance(got, str):
                    return got
                places, more = got
                chosen["places"] = places
                chosen["more"] = asked_place if more else ""
            if asked_name:
                within = tuple(dict.fromkeys(i for p in places for i in p.achievements)) if places else None
                got = _choice(asked_name, gw2_achievements.search(asked_name, within=within,
                                                                  limit=gw2_achievements.FOUND_MAX + 1),
                              "achievement", places[0].name if places else "")
                if isinstance(got, str):
                    return got
                ones, more = got
                data = gw2_achievements.entries([f.id for f in ones])
                if any(f.id not in data for f in ones):
                    return ACHIEVEMENTS_UNREAD
                chosen["ones"] = [(_placed(f, places), data[f.id]) for f in ones]
                chosen["more"] = asked_name if more else ""
        except sqlite3.Error as e:
            logger.warning("gw2: the achievement index could not be read (%s)", type(e).__name__)
            return ACHIEVEMENTS_UNREAD
        return None

    def work(key, taken, _):
        progress = _account_achievements(key, taken)
        try:
            if "ones" in chosen:
                blocks = [_one_lines(f, data, progress.get(f.id)) for f, data in chosen["ones"]]
            elif chosen["places"]:
                blocks = [_place_lines(p, progress) for p in chosen["places"]]
            else:
                blocks = [_nearest_of_all(progress) if nearest else _total_lines(key, progress)]
        except sqlite3.Error as e:
            logger.warning("gw2: the achievement index could not be read (%s)", type(e).__name__)
            return ACHIEVEMENTS_UNREAD
        lines = [line for n, block in enumerate(blocks) for line in ([""] if n else []) + block]
        after = [f"More are called {chosen['more']!r} as well."] if chosen["more"] else []
        return _fitted(lines, after)

    return _answer(user_id, config, called, ("progression",), work, first=first)


def _placed(found: gw2_achievements.Found, places: list) -> gw2_achievements.Found:
    """`found` with the category it was found in among `places`: the
    category asked for, or a group's first own category that lists it."""
    for place in places:
        if place.kind == "category" and found.id in place.achievements:
            return dataclasses.replace(found, category=place.name)
        for name, ids in place.parts:
            if found.id in ids:
                return dataclasses.replace(found, category=name)
    return found


def _make_achievements(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_achievements(config: RunnableConfig, name: str = "", category: str = "", nearest: bool = False) -> str:
        """The person's own Guild Wars 2 achievements: one by name (its progress, and a collection's steps still to do), a category or group of the achievement panel (how many are done, the points, the nearest to done in it), the nearest to done of all, or with nothing given, their achievement points in all.

        Args:
            config: The RunnableConfig.
            name: An achievement's name, such as "Sunblade I: The Experimental Daysword"; leave it empty otherwise.
            category: A category or group of the achievement panel, such as "Slayer" or "Heart of Thorns"; with a name, where to look for it.
            nearest: True for the achievements nearest to done, dailies, weeklies and repeatables left out.
        """
        return achievements(user_id, config, name, category, nearest)

    return gw2_achievements


ACHIEVEMENTS_LINE = ("The person's own Guild Wars 2 achievements: one by name and a collection's steps, a category "
                     "or group, the nearest to done, or their achievement points.")


# ── gw2_trading_post: orders, sales and purchases, the delivery box (plans/21, A5)

# what: ArenaNet's list of it, read page by page, newest first.
_TRADES = {
    "buying": "/v2/commerce/transactions/current/buys",
    "selling": "/v2/commerce/transactions/current/sells",
    "bought": "/v2/commerce/transactions/history/buys",
    "sold": "/v2/commerce/transactions/history/sells",
}
TRADES_PAGE = gw2_client.MAX_IDS    # ArenaNet's most on a page: 200
TRADES_PAGES_MAX = 5         # pages one answer reads: the newest 1,000, said when there are more
TRADES_LISTED = 20           # orders, or items, named
TRADES_DAYS = 90             # how far back ArenaNet keeps what was bought and sold
# The trading post's cut of a sale: a 5% listing fee, paid when listed, and a
# 10% exchange fee when it sells (wiki: Trading Post).
EXCHANGE_FEE_PCT = 10
SELLER_KEEPS_PCT = 85
_TradePart = Literal["buying", "selling", "bought", "sold", "delivery"]
# Other words for a part, a model's, by their letters alone.
_TRADE_ALSO = {"buy": "buying", "buys": "buying", "buyorders": "buying", "orders": "buying", "bids": "buying",
               "sell": "selling", "sells": "selling", "sellorders": "selling", "listings": "selling",
               "listed": "selling", "forsale": "selling", "purchases": "bought", "purchased": "bought",
               "boughtitems": "bought", "history": "sold", "sales": "sold", "sellhistory": "sold",
               "deliverybox": "delivery", "pickup": "delivery", "collect": "delivery", "waiting": "delivery"}
# /gw2 tradingpost's answer with share ticked: spending is never shown to a channel.
SHOWN_ALONE = "Your trading post is yours alone, so I have shown it only to you."


def _loose_trade(said):
    """The part of gw2_trading_post a model asked for, by any case,
    spacing or other word (_TRADE_ALSO); anything else as given, to be
    refused with the parts named."""
    if not isinstance(said, str):
        return said
    letters = re.sub(r"[^a-z]+", "", said.casefold())
    if letters in _TRADES or letters == "delivery":
        return letters
    return _TRADE_ALSO.get(letters, said)


def _when(text) -> datetime | None:
    """ArenaNet's time (2026-12-01T10:00:00+00:00), or None."""
    try:
        when = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        return None
    return when if when is not None and when.tzinfo is not None else None


def _trade(row) -> bool:
    """Whether `row` is an order or a sale as ArenaNet gives one."""
    return (isinstance(row, dict) and (_whole(row.get("item_id")) or 0) > 0
            and (_whole(row.get("price")) or 0) > 0 and (_whole(row.get("quantity")) or 0) > 0)


def _trade_rows(key: str, path: str, taken, since: datetime | None) -> tuple[list[dict], int | None, bool]:
    """The orders or sales at `path`, newest first, page by page: those
    since `since` if given, and at most TRADES_PAGES_MAX pages. Them, how
    many ArenaNet says there are, and whether it stopped with more left.
    With `since`, an older row is passed over, and a page that ends with
    one is the last read. A row seen twice by its id (a sale between two
    pages moves every row down one) counts once."""
    rows: list[dict] = []
    seen: set[int] = set()
    total = None
    for page in range(TRADES_PAGES_MAX):
        try:
            answer = gw2_client.page(path, page, TRADES_PAGE, key=key)
        except gw2_client.PageOutOfRange:
            # Past the end: an empty list's page 0, or one that shrank
            # between pages.
            return rows, total, False
        taken()
        data = answer.data if isinstance(answer.data, list) else []
        total = answer.total if total is None else total
        ended_older = False
        for row in data:
            if not _trade(row):
                continue
            ident = _whole(row.get("id"))
            if ident is not None:
                if ident in seen:
                    continue
                seen.add(ident)
            when = _when(row.get("purchased") or row.get("created"))
            ended_older = since is not None and when is not None and when < since
            if not ended_older:
                rows.append(row)
        if ended_older or len(data) < TRADES_PAGE or (total is not None and (page + 1) * TRADES_PAGE >= total):
            return rows, total, False
    return rows, total, True


def _item_names(ids) -> dict[int, str]:
    """The items' names (gw2_items.names); none when they can't be had."""
    try:
        return gw2_items.names(ids)
    except (gw2_client.GW2Error, httpx.HTTPError, sqlite3.Error):
        return {}


def _trade_day(row, field: str) -> str:
    """The day of it, where they are: ArenaNet's times are UTC's."""
    when = _when(row.get(field))
    return f"{when.astimezone(_zone()):%Y-%m-%d}" if when is not None else ""


def _open_orders(what: str, rows: list[dict]) -> list[str]:
    buying = what == "buying"
    if not rows:
        return ["You have no buy orders open." if buying else "You have nothing listed for sale."]
    worth = sum(r["price"] * r["quantity"] for r in rows)
    count = len(rows)
    lines = [f"Your {count:,} buy order{'s' if count != 1 else ''}, newest first, {coins(worth)} in all:" if buying
             else f"Your {count:,} sell listing{'s' if count != 1 else ''}, newest first, {coins(worth)} in all at "
                  f"their prices, of which the trading post takes {EXCHANGE_FEE_PCT}% as each sells:"]
    names = _item_names({r["item_id"] for r in rows[:TRADES_LISTED]})
    for r in rows[:TRADES_LISTED]:
        since = _trade_day(r, "created")
        lines.append(f"- {names.get(r['item_id'], 'an item ArenaNet does not name')}: {r['quantity']:,} at "
                     f"{coins(r['price'])} each" + (f", since {since}" if since else ""))
    if count > TRADES_LISTED:
        lines.append(f"…and {count - TRADES_LISTED:,} more.")
    return lines


def _past_trades(what: str, rows: list[dict], days: int | None) -> list[str]:
    sold = what == "sold"
    span = f"the last {days} day{'s' if days != 1 else ''}" if days else f"the last {TRADES_DAYS} days"
    if not rows:
        return [f"Nothing {'sold' if sold else 'bought'} on the trading post in {span}."]
    by_item: dict[int, list] = {}
    for r in rows:
        held = by_item.setdefault(r["item_id"], [0, 0, ""])
        held[0] += r["quantity"]
        held[1] += r["price"] * r["quantity"]
        held[2] = held[2] or _trade_day(r, "purchased")         # newest first: the first is the latest
    spent = sum(h[1] for h in by_item.values())
    count, items = len(rows), sum(h[0] for h in by_item.values())
    head = (f"{'Sold' if sold else 'Bought'} on the trading post in {span}: {count:,} "
            f"{'sale' if sold else 'purchase'}{'s' if count != 1 else ''}, {items:,} item{'s' if items != 1 else ''}, "
            f"for {coins(spent)}")
    head += (f"; after the trading post's {100 - SELLER_KEEPS_PCT}% in fees you keep about "
             f"{coins(spent * SELLER_KEEPS_PCT // 100)}." if sold else ".")
    lines = [head, "Most coin first:"]
    order = sorted(by_item, key=lambda i: (-by_item[i][1], i))
    names = _item_names(order[:TRADES_LISTED])
    for item_id in order[:TRADES_LISTED]:
        qty, total, last = by_item[item_id]
        lines.append(f"- {names.get(item_id, 'an item ArenaNet does not name')}: {qty:,} for {coins(total)}"
                     + (f", last on {last}" if last else ""))
    if len(order) > TRADES_LISTED:
        more = len(order) - TRADES_LISTED
        lines.append(f"…and {more:,} more item{'s' if more != 1 else ''}.")
    return lines


def _delivery(key: str, taken) -> str:
    data = gw2_client.get("/v2/commerce/delivery", key=key).data
    taken()
    data = data if isinstance(data, dict) else {}
    copper = max(0, _whole(data.get("coins")) or 0)
    items: dict[int, int] = {}
    for e in data.get("items") if isinstance(data.get("items"), list) else ():
        if isinstance(e, dict) and (_whole(e.get("id")) or 0) > 0 and (_whole(e.get("count")) or 0) > 0:
            items[e["id"]] = items.get(e["id"], 0) + e["count"]
    if not copper and not items:
        return "Nothing waits in your trading post's delivery box."
    count = sum(items.values())
    head = "Waiting in your trading post's delivery box: " + " and ".join(
        bit for bit in (coins(copper) if copper else "", f"{count:,} item{'s' if count != 1 else ''}" if items else "")
        if bit)
    if not items:
        return head + "."
    order = sorted(items, key=lambda i: (-items[i], i))
    names = _item_names(order[:TRADES_LISTED])
    shown = [f"{names.get(i, 'an item ArenaNet does not name')}" + (f" ×{items[i]:,}" if items[i] > 1 else "")
             for i in order[:TRADES_LISTED]]
    more = f"; and {len(order) - TRADES_LISTED:,} more" if len(order) > TRADES_LISTED else ""
    return f"{head}: {'; '.join(shown)}{more}."


def trading_post(user_id: str, config, what: str, days: int | None = None, *,
                 called: str = "gw2_trading_post") -> str:
    """One part of the trading post (_TRADES, or the delivery box), for
    gw2_trading_post and /gw2 tradingpost. `days`, for what was bought or
    sold: only that many back."""
    what = _loose_trade(what)
    if what not in _TRADES and what != "delivery":
        raise ValueError(f"what: {_said_back(what)!r} is no part of the trading post I can read. Give one of "
                         f"{', '.join([*_TRADES, 'delivery'])}.")
    if days is not None:
        days = max(1, min(TRADES_DAYS, int(days))) if what in ("bought", "sold") else None

    def work(key, taken, granted):
        if what == "delivery":
            return _delivery(key, taken)
        since = _utc_now() - timedelta(days=days) if days else None
        rows, total, stopped = _trade_rows(key, _TRADES[what], taken, since)
        lines = _open_orders(what, rows) if what in ("buying", "selling") else _past_trades(what, rows, days)
        if stopped:
            lines.append(f"(These are the newest {len(rows):,}" + (f" of {total:,}" if total else "")
                         + ": I read no further.)")
        return "\n".join(lines)

    return _answer(user_id, config, called, ("tradingpost",), work)


def _make_trading_post(user_id: str) -> BaseTool:
    @tool(parse_docstring=True)
    def gw2_trading_post(config: RunnableConfig,
                         what: Annotated[_TradePart, BeforeValidator(_loose_trade)],
                         days: int | None = None) -> str:
        """The person's own Guild Wars 2 trading post: open orders, what they bought or sold, and the delivery box.

        Args:
            config: The RunnableConfig.
            what: "buying" (open buy orders), "selling" (what is listed for sale), "bought" or "sold" (in the last 90 days, ArenaNet's limit, by item, most coin first), or "delivery" (coin and items waiting to be picked up). For prices, use gw2_prices.
            days: For "bought" or "sold": only the last this many days, such as 7 for this week; leave it out for all 90.
        """
        return trading_post(user_id, config, what, days)

    return gw2_trading_post


TRADING_POST_LINE = ("The person's own Guild Wars 2 trading post: open buy orders and sell listings, what they "
                     "bought or sold in the last 90 days, and the delivery box.")


GAME_RULE = ("Guild Wars 2: what you say of the game comes from these gw2 tools, or from a page you read with "
             "search_web or scrape_web, never from memory. Never make up an item, a recipe, a requirement, where "
             "something comes from, or a game mode such as PvP. If a gw2 tool says your call was wrong, call it "
             "again with that put right; if it asks for a weight or a fuller name, ask the person; if it says "
             "ArenaNet or its data can't answer now, tell the person so. Not sure which one they mean, call the "
             "tool with their own words and offer only names it gives. Asked how to get something none of them "
             "say, say that you don't know, and that the Guild Wars 2 Wiki will.")


# ── What they just asked with /gw2, for their next chat turn ────────────────
# A player ran /gw2 legendary for Wages of Stars, then asked in chat for a
# plan for "this legendary". The answer had never been shown to Fritz (slash
# commands don't enter the conversation), so the one legendary he had was a
# PvP armor set in their profile, from another chat, and he planned that.
# So a /gw2 data command (bot_commands._data) is kept, in this process, for
# the person's next chat turn in the next ASKED_KEPT_S whose Guild Wars 2
# gate is open, not a reminder's (mister_fritz's executor): it is told
# what they ran, and the note is gone. Only what they typed of the game is kept
# (a legendary's, an item's name), never what their key would tell; it is
# never stored with the conversation; and /forget conversation, /gw2 forget
# and /gw2 goal clear drop it.

ASKED_KEPT_S = 600
# user_id: (when (monotonic), the command, how it is said, what it was about,
# the weight)
_LAST_ASKED: dict[str, tuple[float, str, str, str | None, str | None]] = {}
_LAST_ASKED_LOCK = threading.Lock()


def note_asked(user_id: str, command: str, about: str | None = None, weight: str | None = None, *,
               goal: bool = False) -> None:
    """`user_id` ran `command` ("/gw2 legendary"): about a legendary or item
    they named (`about`, on one line, cut at NAME_MAX), or their saved
    `goal`, and an armor set's `weight`. Kept in place of what they ran
    before."""
    named = " ".join((about or "").split())[:gw2_items.NAME_MAX]
    said = f" for “{named}”" if named else " for their saved goal" if goal else ""
    worn = " ".join((weight or "").split())[:gw2_items.NAME_MAX]
    said += f" ({worn})" if worn else ""
    with _LAST_ASKED_LOCK:
        _LAST_ASKED[user_id] = (time.monotonic(), command, said, named or None, worn or None)


def take_asked(user_id: str, flags=None) -> str | None:
    """What `user_id` ran with /gw2 in the last ASKED_KEPT_S, for the notes
    of their turn now, and no other: once taken, it is gone. None
    when they ran none. Anyone's older is dropped. With the turn's `flags`,
    also the command, what it was about and the weight, in
    flags.gw2_asked, for gw2_legendary given no name (_noted_legendary)."""
    now = time.monotonic()
    with _LAST_ASKED_LOCK:
        for who in [who for who, kept in _LAST_ASKED.items() if now - kept[0] >= ASKED_KEPT_S]:
            del _LAST_ASKED[who]
        kept = _LAST_ASKED.pop(user_id, None)
    if kept is None:
        return None
    when, command, said, named, worn = kept
    if flags is not None:
        flags.gw2_asked = (command, named, worn)
    minutes = int((now - when) // 60)
    ago = f"{minutes} minute{'' if minutes == 1 else 's'} ago" if minutes else "less than a minute ago"
    return (f"Guild Wars 2: {ago}, just before this, they ran {command}{said}. You weren't shown its "
            "answer. If they now speak of something without naming it (\"this legendary\", \"it\"), they "
            "mean that: ask your gw2 tools rather than guess.")


def forget_asked(user_id: str) -> None:
    """Drops what `user_id` last ran, if it is kept."""
    with _LAST_ASKED_LOCK:
        _LAST_ASKED.pop(user_id, None)


# ── What a turn asks of the account ──────────────────────────────────────────

# The parts of a person's own account their words may ask about, each with
# the tool that reads it and what it is called (plans/21, A5's first live
# try: Gemma 4 answered "what are my open items to sell?" and "what is in
# my delivery box?" with listings and coin it made up, calling no tool).
# Three kinds of words name a part:
#   - the game's own, which nothing else has: whatever came before;
#   - the game's, which other things have too (a hedge of laurels, a sell
#     order at a bank, a paladin's legendary weapon): whatever came before as
#     well, but said cold they are surely of their account only beside "my",
#     "have I" or "do I have" (surely): a reply to one that isn't is neither
#     held back, asked for again, nor kept out of what he remembers;
#   - weak ones, everyday words: only in a question, and only where Guild
#     Wars 2 is the talk already: an answer of a gw2 tool in view or given
#     within the hour, a /gw2 command just run, or the game named.
_NONE = r"(?!)"
# What the wallet holds, right after "how much": not an item to be found.
_OF_THE_PURSE = (r"(?!(?:more )?(?:gold|silver|copper|karma|coins?|gems?|money|laurels?|badges?|volatile|unbound|"
                 r"spirit)\b)")
_TOPICS = (
    ("gw2_trading_post", "Trading Post orders, sales or delivery box",
     _NONE,
     r"trading ?post|delivery box|buy orders?|sell orders?|sell listings?",
     r"sell|selling|sold|bought|buying|listed|listings?|for sale|tp|my (?:\w+ )?orders?|spen[dt]"),
    ("gw2_wallet", "wallet",
     r"volatile magic|unbound magic|spirit shards?",
     r"laurels?|badges? of honou?r",
     r"wallet|karma|currenc(?:y|ies)|gold|coins?|gems?|money"),
    ("gw2_achievements", "achievements", _NONE, r"achievement points", r"achievements?|collections?|ap"),
    ("gw2_legendary", "progress toward a legendary",
     _NONE,
     r"legendary (?:weapons?|armou?r|trinkets?|back ?pieces?|rings?|amulets?|accessor(?:y|ies))",
     r"legendar(?:y|ies)"),
    ("gw2_goal", "saved goal", _NONE, _NONE, r"my (?:legendary )?goals?"),
    ("gw2_find_item", "items", _NONE, r"material storage",
     r"shared inventory|bank tabs?|my (?:bank|bags?|inventory|storage)|where (?:is|are) my|"
     rf"how (?:many|much) {_OF_THE_PURSE}\w+(?: \w+){{0,4}} (?:have i|do i have)|"
     # Begun so, not the end of "how much gold do I have".
     r"(?:^|[.!?;:,]\s*|(?:and|so|but|or|ok|okay|yes|hey|also) )do i (?:still )?(?:have|own)\b"
     r"(?! (?:to|(?:any |enough |the )?time|an? (?:minute|moment|choice|point|chance))\b)"),
    ("gw2_account", "account",
     r"wizard'?s vault|super adventure box|jade bots?|fractal level|wvw|world vs\.? world",
     r"world boss(?:es)?|hero'?s choice|raid (?:encounters?|wings?)|dungeon paths?|mount skins?|mastery points|"
     r"equipment templates?",
     r"my characters?|all (?:the |of (?:the|them) )?characters|equipment|equipped|fractals?|dailies|masteries|my luck|unlocks?|skins|skiffs?|dyes|minis|gliders|"
     r"finishers|outfits|novelties|emotes|homestead|gear|(?<!should i )(?<!to )wear(?:s|ing)?|(?:her|his|their|its|['’]s) bags?|mounts?|"
     r"my titles?|titles? (?:do|have|did) i|raids?|strikes|strike missions?|dungeons?|(?:the|my) vault|magic find|"
     r"expansions?|professions?|(?:what|which) level (?:is|are|am) (?!the\b|this\b|that\b|it\b)"),
)


def _theirs(words: str) -> str:
    """`words` said of their own: beside "my" ("my open sell orders", but not
    "my neighbour's laurels"), "have I", "do I have", "did I" or "am I"."""
    asked = r"(?:have i|do i (?:still )?have|did i|am i)"
    return (rf"\bmy (?:(?!\w+['’]s )[\w-]+ )?(?:{words})\b|\b{asked}(?: [\w-]+){{0,3}} (?:{words})\b"
            rf"|\b(?:{words})(?: \w+){{0,2}} {asked}\b")


# (tool, what it is called, the words that name it, those of them that are
# surely of their account, the weak ones, and those of them said of their own)
_TOPIC_WORDS = tuple((name, what, *(re.compile(words, re.IGNORECASE) for words in (
    rf"\b(?:{own}|{shared})\b", rf"\b(?:{own})\b|{_theirs(shared)}", rf"\b(?:{weak})\b", _theirs(weak))))
    for name, what, own, shared, weak in _TOPICS)
# With a legendary's own name beside one of these, a question is of theirs:
# "How far am I from Aurora?", "Do I own Twilight?", not "When is sunrise?".
_OF_THEIR_LEGENDARY = re.compile(r"\b(?:how (?:far|close|near)|progress|own|have i|do i have|i (?:still )?need|left|missing|"
                                 r"done|finish(?:ed)?|craft(?:ed|ing)?|mak(?:e|ing)|towards?)\b", re.IGNORECASE)
_THE_GAME = re.compile(r"\b(?:gw2|guild ?wars)\b", re.IGNORECASE)
_A_QUESTION = re.compile(r"\?|^\W*(?:what|what's|whats|how|can|could|would|will|do|does|did|is|are|am|have|has|"
                         r"which|who|where|when|show|tell|list|give|check|look|see|find|count|"
                         r"yes,? (?:please|all|every|each|do))\b", re.IGNORECASE)
TOPICS_NAMED = 2     # parts named in one note


# ── Where something in the game comes from ──────────────────────────────────
# Asked how to get Stabilized Dark Energy, a legendary's plan in view, Gemma 4
# called no tool and named fractals' final bosses, achievement rewards and
# drops in high-level content (the owner's checks, 20 December). No gw2 tool
# says where an item comes from, beyond what a plan says to make or buy, and
# the web is refused with an answer of one in view (agent_tools.GW2_NO_WEB);
# without, he is told to look it up there.
_WHERE_FROM = re.compile(
    r"\b(?:how (?:do|can|could|would|should|might) (?:i|you|we|one|someone|people) (?:go about )?"
    r"(?:get|getting|obtain|acquire|farm|earn|find|unlock|collect|source)"
    r"|how (?:to|does one|do people) (?:get|obtain|acquire|farm|earn|find|unlock|collect|source)"
    r"|where (?:do|can|could|would|should|might) (?:i|you|we|one|people) (?:get|find|buy|farm|obtain|source)"
    r"|where (?:does|do|is|are)\b.{1,80}?\b(?:comes? from|drops?|dropped|sold|found|farmed)"
    r"|what (?:drops|sells|gives)\b)", re.IGNORECASE)
# What a reply names as where something comes from (a mode, a place, a boss,
# a drop, a seller, a reward), each kind by its words.
_SOURCE_WORDS = (
    r"fractals?", r"dungeons?", r"raids?", r"strikes?(?: missions?)?", r"convergences?", r"boss(?:es)?",
    r"drops?|dropped|dropping", r"vendors?|merchants?", r"achievements?", r"chests?", r"(?:meta[- ]?)?events?|metas?",
    r"reward tracks?", r"pvp|player versus player", r"wvw|world (?:vs\.?|versus) world", r"map completion",
    r"salvag(?:e|es|ed|ing)", r"farm(?:s|ed|ing)?", r"wizard'?s vault", r"bount(?:y|ies)", r"jumping puzzles?",
)
_SOURCES = tuple(re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for words in _SOURCE_WORDS)


def asks_where_from(text, in_talk: bool) -> bool:
    """Whether `text` asks where something in Guild Wars 2 comes from, or
    how to get it: `in_talk`, or with the game named."""
    return (isinstance(text, str) and (in_talk or bool(_THE_GAME.search(text)))
            and bool(_WHERE_FROM.search(text)))


def unsourced_sources(said: str, sources) -> list[str]:
    """What `said` names as where something comes from (_SOURCE_WORDS)
    that none of `sources` names, each kind once, as `said` first writes
    it, in the order said."""
    named = []
    for words in _SOURCES:
        found = words.search(said or "")
        if found and not any(words.search(source or "") for source in sources):
            named.append((found.start(), found.group(0)))
    return [written for _, written in sorted(named)]


# ── What he says went wrong, or is on its way ────────────────────────────────
# Told "Which character?", he wrote "[Data unavailable]"; asked why, that the
# tool gave him null and that he'd ask it again; asked if he was still
# working, that he was waiting for an answer (22 December). He had called no
# tool for either, and nothing goes on once a reply is given.
_STUCK = re.compile(
    r"\bwhy\b.*\b(?:unavailable|missing|null|empty|blank|not (?:available|working|showing|there)|"
    r"(?:is|are|does|did|ca|wo|could)n['’]t)\b"
    r"|\bstill (?:working|there|looking|trying|waiting|at it|going|unavailable|nothing|null)\b"
    r"|\b(?:any|no) (?:progress|update|news|answer|results?|data)\b"
    r"|\b(?:try|look|check|ask) (?:it |that |them |for it )?(?:again|once more)\b"
    r"|\bdid (?:it|that|you) (?:work|fail|finish|find|get)\b|\bwhat (?:happened|went wrong)\b"
    r"|\b(?:unavailable|null)\b|\b(?:is|are) (?:it|you) (?:done|finished|ready|stuck)\b", re.IGNORECASE)
_STUCK_READ = 2000      # characters of a message looked through for it: a long one of whys took a minute
# Of a tool's data, not of a thing: "not available on the Trading Post" and
# "you are still working toward Aurora" are answers.
_WENT_WRONG = re.compile(
    r"\b(?:data|information|details?|results?|records?|entr(?:y|ies)|tools?|systems?|quer(?:y|ies)|requests?|"
    r"responses?|servers?|api|interface)\b[^.!?\n]{0,60}?\b(?:unavailable|inaccessible|uncooperative|unresponsive|"
    r"(?:not|(?:is|are|was|were)n['’]t) (?:\w+ )?available|return(?:s|ed|ing)? (?:nothing|no results?|an? (?:error|empty)))\b"
    r"(?! (?:on|at|from) )"
    r"|(?<=[\[(:])[\s*_]*(?:\w+ )?(?:unavailable|not available)\b(?! (?:on|at|from) )"
    r"|\bnull\b|\bno data\b|\bmalfunction\w*"
    r"|\btechnical (?:limitation|difficult|issue|problem|fault|hitch)\w*", re.IGNORECASE)
_ON_ITS_WAY = re.compile(
    r"\bI(?:['’]m| am)\b(?: \w+){0,3} awaiting\b"
    r"|\bI(?:['’]m| am)\b(?: \w+){0,2} (?:still|currently|presently)(?: \w+){0,2} (?:waiting|working|retrieving|"
    r"fetching|processing|gathering|querying|compiling|searching|looking|trying)\b"
    r"|\b(?:one|a) moment,? (?:if you )?(?:please|sir|madam|ma['’]am)\b|\bre-?quer(?:y|ying)\b|\bbear with me\b"
    r"|\bI(?:['’]m| am) (?:\w+ )?working on it\b"
    r"|\bI(?: shall| will|['’]ll) (?:\w+ )?(?:get|be|come) back to you\b"
    r"|\b(?:shall|will|['’]ll) (?:persevere|keep trying|report back|let you know|inform you|try (?:it )?again)\b"
    r"|\b(?:shall|will|['’]ll) (?:attempt|try) to (?:retrieve|fetch|query|access|coax|obtain|read)\b",
    re.IGNORECASE)
# The commoner ways to say it, looked for only once a gw2 tool ran on the
# turn, as nothing else can be meant then: ArenaNet down, a request timed out,
# an error, what could not be reached (or can't be just now), their key
# refused. Not what he can't do ("I cannot read your mail, sir"), nor prices
# that are down, nor a World vs. World server that is ("down 2,000 points").
_IS = r"(?:(?:is|are|was|were|may be|might be|must be|has been|have been)|(?:seems?|appears?)(?: to be)?)"
_IT_FAILED = re.compile(
    rf"\b(?:ArenaNet|servers?|API|connection)(?: (?:itself|currently|presently|still|just))? (?:{_IS}(?: \w+)? "
    r"(?:down(?! (?:by|to|from|in|on)\b)(?![^.!?\n]{0,40}?(?:\d|\bpoints?\b|\bthousand\b))|offline|unreachable|not (?:responding|answering|reachable|cooperating)|"
    r"having (?:\w+ )?(?:trouble|difficult(?:y|ies)|problems?|issues?))\b"
    r"|(?:is|are|was|were)n['’]t (?:\w+ )?(?:responding|answering|reachable|cooperating)\b"
    r"|did(?: not|n['’]t) (?:respond|answer)\b|(?:does|do|would)(?: not|n['’]t) respond\b)"
    r"|\btimed[- ]out\b"
    r"|\ban? (?:\w+ )?error (?:has )?(?:occurred|came back)\b"
    r"|\b(?:ran|run|running) into (?:an? |some )?(?:\w+ )?(?:errors?|trouble|difficult(?:y|ies)|problems?|snag)\b"
    r"|\b(?:encountered|met with) (?:an? |some )?(?:\w+ )?(?:errors?|difficult(?:y|ies)|problems?|snag)\b"
    r"|\bI (?:could not|couldn['’]t|was (?:unable|not able) to|wasn['’]t able to|(?:have )?failed to|have been unable to) "
    r"(?:\w+ )?(?:retrieve|reach|load|fetch|access|read|obtain|connect)\b"
    r"(?![^.!?\n]{0,80}?\b(?:guilds?|e-?mails?|mail|no tool|tools? of mine)\b)"
    r"|\bI (?:am unable to|cannot|can['’]t) (?:\w+ )?(?:retrieve|reach|load|fetch|access|read|obtain)\b"
    r"(?![^.!?\n]{0,80}?\b(?:guilds?|e-?mails?|mail|no tool|tools? of mine)\b)"
    r"[^.!?\n]{0,60}?\b(?:just now|right now|at (?:the moment|present|this time)|currently|presently)\b"
    r"|\byour (?:\w+ ){0,2}key\b[^.!?\n]{0,40}?\b(?:invalid|expired|rejected|revoked|refused|not (?:valid|accepted|working)|"
    r"(?:is|was)n['’]t (?:valid|accepted|working)|no longer (?:valid|works?)|lacks|does(?: not|n['’]t) (?:allow|permit))\b"
    r"|\b(?:tools?|quer(?:y|ies)|requests?|calls?) (?:\w+ )?(?:came back empty|failed)\b", re.IGNORECASE)
# How a tool says that ArenaNet, its data or their key can't answer: every
# one's words (tests/test_gw2_templates.py), and none of an answer's, "no
# team just now", nor an item "ArenaNet does not name".
_A_TOOL_FAILED = re.compile(
    r"\bArenaNet(?:'s API)? (?:isn't|doesn't|couldn't|could not|is failing|has refused)\b|\bpublic dailies just now\b"
    r"|\b(?:your|usable Guild Wars 2) key\b|\b(?:can't|couldn't) be read\b|\bI can't (?:plan|tell)\b"
    r"|\bNothing is shown for\b|\bgives no price\b"
    r"|\bstill putting together\b|\bnot complete yet\b|\bfailed\b|\berrors?\b|\btimed out\b", re.IGNORECASE)


def says_it_failed(said: str) -> bool:
    """Whether a tool's answer says that something went wrong."""
    return bool(_A_TOOL_FAILED.search(said or ""))


def asks_if_stuck(text, in_talk: bool) -> bool:
    """Whether `text` asks what went wrong, or whether he is done, where
    Guild Wars 2 is the talk (or is named)."""
    return (isinstance(text, str) and (in_talk or bool(_THE_GAME.search(text)))
            and bool(_STUCK.search(text[:_STUCK_READ])))


def unsaid_excuses(said: str, sources, ran: bool = False) -> list[str]:
    """What `said` says went wrong with a tool, or is on its way, as it
    writes it, each kind once: none where one of `sources`, the tools'
    answers of the turn, says that something did. `ran`: a gw2 tool ran on
    the turn, so its commoner words count too (_IT_FAILED)."""
    if any(says_it_failed(source) for source in sources):
        return []
    hits = [words.search(said or "") for words in (_WENT_WRONG, _ON_ITS_WAY)]
    if ran and not hits[0]:
        hits[0] = _IT_FAILED.search(said or "")
    return [hit.group(0).strip(" *_\n") for hit in hits if hit]


# Legendaries called by a word of every day: named only where it is written
# as a name, inside a sentence ("is Vision done?"), or right after a word
# such as "from" ("how far am i from twilight?").
_EVERYDAY = frozenset({"ascension", "bolt", "conflux", "dreamer", "eternity", "frenzy", "hope", "howler", "minstrel",
                       "moot", "nevermore", "predator", "quip", "sunrise", "transcendence", "twilight", "vision"})


def _names_a_legendary(text: str) -> bool:
    """Whether `text` names one of the recipe data's legendaries, whole."""
    def plain(said: str) -> str:
        return f" {' '.join(re.findall(r'[^\W_]+', gw2_items.loose(said)))} "

    try:
        forge = gw2_forge.load()
    except gw2_forge.ForgeDataError:
        return False
    said = plain(text)
    for name in {(forge.name(i) or "").removeprefix("The ") for i in forge.targets} - {""}:
        if plain(name) in said and (name.casefold() not in _EVERYDAY or re.search(
                rf"(?<![.!?] )(?<!^)\b(?:{name.capitalize()}|{name.upper()})\b"
                rf"|\b(?i:(?:from|to|my|towards?|own|craft(?:ed|ing)?|mak(?:e|ing)|made|finish(?:ed|ing)?) (?:the )?{name})\b",
                text.strip())):
            return True
    return False


def surely(text, found, in_talk: bool, lately: bool = False) -> bool:
    """Whether what topics() `found` in `text` is surely their account:
    `in_talk`, with the game named, by a word nothing else has, or by one of
    the others beside "my" or "do I have" (_theirs). With the game the talk
    `lately` alone, other things said since, by a weak word beside those as
    well ("how much karma do I have?"), but not by any ("is there a train
    strike on Friday?")."""
    if not found or not isinstance(text, str):
        return False
    if in_talk or _THE_GAME.search(text):
        return True
    names = {name for name, _ in found}
    # gw2_stats' own words are in no other (gw2_stats.asks_of_their_gear).
    return "gw2_stats" in names or any(
        name in names and (sure.search(text) or (lately and theirs.search(text)))
        for name, _, _, sure, _, theirs in _TOPIC_WORDS)


def names_the_game(text) -> bool:
    return isinstance(text, str) and bool(_THE_GAME.search(text))


def topics(text, offered, in_talk: bool, *, weak: bool = True) -> list[tuple[str, str]]:
    """The parts of their own account `text` asks about, as (tool, what it
    is called), for the tools `offered` this turn alone, at most
    TOPICS_NAMED, those strong words name first. Weak words count
    `in_talk` (or with the game named), and in a question; never with
    `weak` False (the parts asked about by name)."""
    if not isinstance(text, str):
        return []
    weak_too = weak and (in_talk or bool(_THE_GAME.search(text))) and bool(_A_QUESTION.search(text))
    offered_words = [topic for topic in _TOPIC_WORDS if topic[0] in offered]
    strong = [(name, what) for name, what, words, *_ in offered_words if words.search(text)]
    weak = [(name, what) for name, what, words, _, other, _ in offered_words
            if weak_too and not words.search(text)
            and (other.search(text) or (name == "gw2_legendary" and _OF_THEIR_LEGENDARY.search(text)
                                        and _names_a_legendary(text)))]
    # Which gear has a combination of stats is asked by its name, or as
    # "this stat distribution": that tool's alone, whatever says "equipped".
    if "gw2_stats" in offered and gw2_stats.asks_of_their_gear(text, in_talk or bool(_THE_GAME.search(text))):
        return [("gw2_stats", "gear with a stat combination"), *strong][:TOPICS_NAMED]
    return (strong + weak)[:TOPICS_NAMED]


# ── Character names, for /gw2 equip's autocomplete ──────────────────────────

CHARACTERS_KEPT_S = 600     # how long names are kept (plans/15: ten minutes)
CHARACTERS_RETRY_S = 60     # between asks for one person's names
# user_id: (when (monotonic), the rev of the key they came with, the names)
_KNOWN: dict[str, tuple[float, int, tuple[str, ...]]] = {}
# user_id: when their names were last asked for (monotonic)
_ASKED: dict[str, float] = {}
_KNOWN_LOCK = threading.Lock()


def known_characters(user_id: str, rev: int | None) -> tuple[str, ...] | None:
    """The names of `user_id`'s characters kept for their key at `rev`,
    asking nobody: None when none are. With rev None (no usable key), or
    another rev, what is kept is dropped. So is anyone's that is old."""
    now = time.monotonic()
    with _KNOWN_LOCK:
        for who in [who for who, kept in _KNOWN.items() if now - kept[0] >= CHARACTERS_KEPT_S]:
            del _KNOWN[who]
        kept = _KNOWN.get(user_id)
        if kept is not None and kept[1] != rev:      # no rev is None
            del _KNOWN[user_id]
            return None
        return kept[2] if kept is not None else None


def forget_characters(user_id: str) -> None:
    with _KNOWN_LOCK:
        _KNOWN.pop(user_id, None)
        _ASKED.pop(user_id, None)


def learn_characters(user_id: str) -> None:
    """On a pool thread: `user_id`'s character names asked of ArenaNet, as
    any call is (_answer: the permission, the key's tries), and kept for
    known_characters. At most once a CHARACTERS_RETRY_S for one person,
    whatever came of it, so typing a name sends no request a keystroke."""
    now = time.monotonic()
    with _KNOWN_LOCK:
        for who in [who for who, when in _ASKED.items() if now - when >= CHARACTERS_RETRY_S]:
            del _ASKED[who]
        if user_id in _ASKED:
            return
        _ASKED[user_id] = now
    row = gw2_store.status(user_id)
    # Only a key with no refusals counting: one ArenaNet is refusing is left
    # to a command, whose refusal can end the run and say so once to the
    # person (REJECTED_NOW); this ask's would say it to nobody (the review).
    # _answer checks the rest.
    if row is None or row.fail_count:
        return

    def work(key, taken, _):
        data = gw2_client.get("/v2/characters", key=key).data
        taken()
        tidied = (_tidy(name, 40) for name in data) if isinstance(data, list) else ()
        names = tuple(dict.fromkeys(name for name in tidied if name))
        with _KNOWN_LOCK:
            _KNOWN[user_id] = (time.monotonic(), row.rev, names)
        return ""

    try:
        _answer(user_id, None, "gw2 character names", ("characters",), work)
    except Exception as e:  # noqa: BLE001 - autocomplete does without
        logger.info("gw2: could not list characters for autocomplete (%s)", type(e).__name__)


def make_gw2_tools(user_id: str, *, private: bool = False) -> dict[str, tuple[BaseTool, str]]:
    """The tools a person with a usable key is offered, whatever their key
    allows: asked for what it doesn't, each names the permission it lacks,
    and sends nothing (_answer). One left out would be asked about all the
    same, and nothing would stand between them and a figure he made up.
    `user_id` is resolved, as the executor's is. `private`: the turn's
    answer reaches the person alone; without it (a guild channel under
    GW2_IN_PUBLIC) the trading post is not offered."""
    tools: dict[str, tuple[BaseTool, str]] = {
        "gw2_account": (_make_account(user_id), ACCOUNT_LINE),
        "gw2_wallet": (_make_wallet(user_id), WALLET_LINE),
        # Public, but offered only to a person with a key (plans/15, open
        # question 3): it keeps everyone else's prompt free of Guild Wars 2.
        "gw2_prices": (_make_prices(user_id), PRICES_LINE),
        "gw2_find_item": (_make_find(user_id), FIND_LINE),
        "gw2_stats": (_make_stats(user_id), STATS_LINE),
        "gw2_legendary": (_make_legendary(user_id), LEGENDARY_LINE),
        "gw2_goal": (_make_goal(user_id), GOAL_LINE),
        "gw2_achievements": (_make_achievements(user_id), ACHIEVEMENTS_LINE)}
    # Spending is never shown to others (plans/21, A5, question 7), so only
    # on a private turn.
    if private is True:
        tools["gw2_trading_post"] = (_make_trading_post(user_id), TRADING_POST_LINE)
    return tools
