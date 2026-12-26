"""
Build gw2_data/forge.json: how the items in Guild Wars 2's legendary armory
are made, beyond what ArenaNet's API can say (plan 16, L1).

ArenaNet's API has crafting recipes, but no Mystic Forge recipes, vendor
costs or containers, and most legendaries are made in the Mystic Forge.
This walks from every item in the legendary armory down its tree:

  - crafting recipes from ArenaNet's API, which is their authority;
  - Mystic Forge recipes, vendor costs and containers from the Guild Wars 2
    Wiki's article pages, read one at a time, a few seconds apart.

It reads only article pages (/wiki/<title>), which the wiki's cache serves:
its robots.txt disallows api.php, index.php and Special: pages, and allows
these. Fritz never runs this, and never reads the wiki: he reads the file.

    # Add what is new (a new legendary), and try again what the file
    # couldn't place: only what it lacks is read.
    python scripts/build_gw2_forge.py

    # Read every page again, for recipes that changed: a whole new file.
    python scripts/build_gw2_forge.py --refresh

    # These armory items' trees read again, merged into the file.
    python scripts/build_gw2_forge.py --refresh --only 30704,76158

    # A trial: these armory items alone, written elsewhere.
    python scripts/build_gw2_forge.py --only 30704,76158 --out trial.json

Pages read are kept for a week in a folder outside the repo (--cache), so
an interrupted run picks up where it stopped.

A stored material (one with a slot in material storage) is a leaf, never
walked, unless it is one of EXPAND: account-bound materials made in steps of
their own (clovers, the time-gated ascended materials). So are LEAVES, which
have no such slot and are had by the hundred all the same. An item the walk
can't place is listed, never guessed. Every id is checked at ArenaNet before
the file is written; a run that fails a check writes nothing.

The file is the wiki contributors' work under the GFDL 1.3, kept apart from
Fritz's code: gw2_data/LICENSE.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "gw2_data" / "forge.json"

WIKI = "https://wiki.guildwars2.com/wiki/"
API = "https://api.guildwars2.com/v2/"
# The schema Fritz pins (gw2_client.SCHEMA): typed recipe ingredients.
SCHEMA = "2025-08-29T01:00:00.000Z"
USER_AGENT = "gw2-forge-builder/1.0 (personal, non-commercial; one page every few seconds)"
WIKI_GAP = 4.0  # seconds between two wiki pages
API_GAP = 1.0  # seconds between two ArenaNet requests
MAX_IDS = 200
MAX_PAGES = 3000
TRIES = 4
CACHE = Path(tempfile.gettempdir()) / "gw2_forge_pages"
CACHE_DAYS = 7

# Stored materials that are walked all the same: account bound, and made in
# steps of their own that a plan has to show.
EXPAND = {
    19675: "Mystic Clover",
    46738: "Deldrimor Steel Ingot",
    46736: "Spiritwood Plank",
    46739: "Elonian Leather Square",
    46741: "Bolt of Damask",
}
# Items with no slot in material storage that are leaves too, listed with the
# stored: a legendary takes 100 or more of each, which people buy from one
# another or have from playing. What the wiki's vendors ask for one (5
# laurels for a dye) is not how, and a plan that said so asked for hundreds
# of laurels, guild commendations or festival tokens.
LEAVES = {
    20323: "Unidentified Dye",
    42004: "Catapult Blueprint",
    43766: "Tome of Knowledge",
}
# Forge results that come in a random number: the wiki's own box of the
# average, whose output qty. is what one combine gives on average.
RANDOM_AVERAGE = {19675: "Mystic Clover Average"}

DISCIPLINES = {"Armorsmith", "Artificer", "Chef", "Huntsman", "Jeweler", "Leatherworker", "Scribe",
               "Tailor", "Weaponsmith"}
COINS = {"Gold coin": 10000, "Gold": 10000, "Silver coin": 100, "Silver": 100, "Copper coin": 1, "Copper": 1,
         "Coin": 1}
COIN_ID = 1
# What the wiki writes for a currency, where it differs from ArenaNet's name.
CURRENCY_ALIASES = {"Tale of Dungeon Delving": "Tales of Dungeon Delving",
                    "Ascended Shard of Glory": "Ascended Shards of Glory"}
# Source order, for the route: ArenaNet's own recipe first.
SOURCES = ("craft", "forge", "vendor", "container")

LICENCE = "GFDL-1.3-only"
CREDIT = ("Guild Wars 2 Wiki contributors (wiki.guildwars2.com), under the GNU Free Documentation "
          "License 1.3; crafting recipes and ids from ArenaNet's API.")
NOTICE = ("Guild Wars Games © ArenaNet LLC. All rights reserved. NCSOFT, ArenaNet, Guild Wars, "
          "Guild Wars 2 and all associated logos and designs are trademarks or registered trademarks "
          "of NCSOFT Corporation.")


class BuildError(Exception):
    """A run that must write nothing."""


# --- Reading the wiki's article pages -------------------------------------


@dataclass
class Box:
    """One recipe box on a page."""

    heading: str
    source: str  # "Mystic Forge", a discipline, or what the page says
    count: float
    ranged: bool  # its output qty. is a range
    # (quantity, the linked page's title, or "#item2" for a row of this page)
    ingredients: list[tuple[float, str]]


@dataclass
class Offer:
    """One way a vendor sells it: what it costs, by name."""

    costs: tuple[tuple[str, int], ...]
    count: int = 1  # how many one purchase gives
    rarity: str | None = None  # on a page of variants, the one this row sells


@dataclass
class Page:
    title: str
    id: int | None
    boxes: list[Box] = field(default_factory=list)
    offers: list[Offer] = field(default_factory=list)
    containers: list[str] = field(default_factory=list)  # guaranteed and current
    # A page an item's variants share (exotic, ascended, legendary armor):
    variants: dict[int, str] = field(default_factory=dict)  # item id -> rarity, lower case
    anchors: dict[str, int] = field(default_factory=dict)  # a row's anchor ("item2") -> its item


def title_of(href: str) -> str | None:
    """The page an article link points at, as a title, or None."""
    if not href.startswith("/wiki/"):
        return None
    title = urllib.parse.unquote(href[len("/wiki/"):]).split("#", 1)[0].replace("_", " ").strip()
    if not title or (":" in title and title.split(":", 1)[0] in ("Special", "File", "Category")):
        return None
    return title


def _ref(href: str) -> str | None:
    """An ingredient's link: a page's title, or "#item2" for a row of the
    page it is on."""
    return href if re.fullmatch(r"#item\d+", href) else title_of(href)


def norm(name: str) -> str:
    """A name or title, compared: spaces folded, case kept (the wiki's
    titles are case-sensitive past the first letter)."""
    name = " ".join(name.replace("_", " ").split())
    return name[:1].upper() + name[1:]


def _box_key(text: str) -> str:
    """A recipe box's heading, compared: "Legguards(legendary)" is
    "Legguards (legendary)"."""
    return norm(re.sub(r"\s*\(", " (", text))


def _number(text: str) -> float | None:
    m = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    return float(m.group(0).replace(",", "")) if m else None


def _rarity(cell: Tag) -> str | None:
    """A rarity cell ("F Exotic", its icon's letter first), as "exotic"."""
    words = cell.get_text(" ", strip=True).split()
    return words[-1].lower() if words else None


def _item_id(el: Tag) -> int | None:
    """The item an infobox entry or a variants row names, by its chat link
    or its API link. A skill's, a skin's or anything else's is not one."""
    tagged = el.select_one('.gamelink[data-type="item"][data-id]')
    if tagged is not None and tagged["data-id"].isdigit():
        return int(tagged["data-id"])
    for a in el.select("a[href]"):
        m = re.search(r"/v2/items\?ids=(\d+)(?:&|$)", a["href"])
        if m:
            return int(m.group(1))
    return None


def _page_id(body: Tag) -> int | None:
    box = body.select_one(".infobox")
    if box is None:
        return None
    for dt in box.select("dt"):
        dd = dt.find_next_sibling("dd")
        if dd is not None and dt.get_text(" ", strip=True) in ("API", "Game link"):
            found = _item_id(dd)
            if found is not None:
                return found
    return None


def _variants(body: Tag) -> tuple[dict[int, str], dict[str, int]]:
    """A page of variants' table: each row's item, its rarity, and its
    anchor, which a recipe box on the page links to."""
    variants, anchors = {}, {}
    for table in body.select("table.craftvariants"):
        rows = table.select("tr")
        head = [c.get_text(" ", strip=True) for c in rows[0].select("th, td")] if rows else []
        if "Rarity" not in head:
            continue
        at = head.index("Rarity")
        for row in rows[1:]:
            cells = row.select("td")
            item = _item_id(row)
            rarity = _rarity(cells[at]) if len(cells) > at else None
            if item is None or rarity is None:
                continue
            variants[item] = rarity
            if row.get("id"):
                anchors[row["id"]] = item
    return variants, anchors


def _boxes(body: Tag) -> list[Box]:
    found = []
    for box in body.select(".recipe-box"):
        heading = box.select_one(".heading")
        meta = {}
        for dt in box.select(".wrapper dt"):
            dd = dt.find_next_sibling("dd")
            if dd is not None:
                meta[dt.get_text(" ", strip=True)] = dd.get_text(" ", strip=True)
        ingredients = []
        for dt in box.select(".ingredients dt"):
            dd = dt.find_next_sibling("dd")
            qty = _number(dt.get_text(" ", strip=True))
            links = [_ref(a.get("href", "")) for a in dd.select("a[href]")] if dd is not None else []
            links = [t for t in links if t]
            if qty is None or not links:
                ingredients = None
                break
            ingredients.append((qty, links[-1]))
        if heading is None or not ingredients:
            continue
        out = meta.get("Output qty.", "1")
        found.append(Box(
            heading=heading.get_text(" ", strip=True),
            source=meta.get("Source") or meta.get("Discipline") or "",
            count=_number(out) or 1.0,
            ranged=bool(re.search(r"\d\s*[-–]\s*\d", out)),
            ingredients=ingredients,
        ))
    return found


def _section(body: Tag, title: str, level: int) -> list[Tag]:
    """The elements under a heading, to the next heading of its level or
    higher."""
    for h in body.select(f"h{level}"):
        if h.get_text(" ", strip=True) != title:
            continue
        start = h.parent if "mw-heading" in " ".join(h.parent.get("class", [])) else h
        out = []
        for sib in start.find_next_siblings():
            inner = sib.find(re.compile(r"^h[1-6]$")) if "mw-heading" in " ".join(sib.get("class", [])) else sib
            if inner is not None and inner.name and re.fullmatch(r"h[1-6]", inner.name) and int(inner.name[1]) <= level:
                break
            out.append(sib)
        return out
    return []


def _costs(cell: Tag) -> tuple[tuple[tuple[str, int], ...], int] | None:
    """A cost cell, as (name, amount) pairs, and how many one purchase
    gives ("10 for 1 Spirit Shard"); None when it can't be read."""
    pending: float | None = None
    pairs: list[tuple[str, int]] = []
    coins = 0
    count = 1
    first = True
    for node in cell.descendants:
        if isinstance(node, NavigableString):
            text = str(node).replace("\xa0", " ")
            if first and text.strip():
                first = False
                m = re.match(r"\s*(\d[\d,]*)\s+for\b", text)
                if m:
                    count = int(m.group(1).replace(",", ""))
                    text = text[m.end():]
            for num in re.findall(r"\d[\d,]*", text):
                if pending is not None:
                    return None
                pending = float(num.replace(",", ""))
            continue
        if not isinstance(node, Tag):
            continue
        name = None
        if node.name == "img":
            name = node.get("alt", "").strip() or None
        elif node.name == "a" and node.find("img") is None:
            name = title_of(node.get("href", "")) or None
        if name is None:
            continue
        if pending is None:
            continue  # an icon whose link carries the same name: counted once
        if name in COINS:
            coins += int(pending * COINS[name])
        else:
            pairs.append((name, int(pending)))
        pending = None
    if pending is not None:
        return None
    if coins:
        pairs.append(("Coin", coins))
    return (tuple(pairs), count) if pairs and count > 0 else None


def _offers(acquisition: list[Tag]) -> list[Offer]:
    tables = []
    for el in acquisition:
        if el.name == "table" and "npc" in el.get("class", []):
            tables.append(el)
        tables += [t for t in el.select("table.npc")] if isinstance(el, Tag) else []
    seen: list[Offer] = []
    for table in tables:
        rows = table.select("tr")
        if not rows:
            continue
        head = [c.get_text(" ", strip=True) for c in rows[0].select("th, td")]
        if "Cost" not in head:
            continue
        at = head.index("Cost")
        qty_at = next((head.index(h) for h in ("Quantity", "Qty.", "Qty") if h in head), None)
        rarity_at = head.index("Rarity") if "Rarity" in head else None
        for row in rows[1:]:
            cells = row.select("td")
            if len(cells) != len(head):
                continue
            if "gray" in row.get("class", []) or "currently unavailable" in row.get_text(" ", strip=True).lower():
                continue  # a vendor that no longer sells it
            read = _costs(cells[at])
            if read is None:
                continue
            costs, count = read
            if qty_at is not None:
                n = _number(cells[qty_at].get_text(" ", strip=True))
                if n is not None and (n < 1 or not n.is_integer()):
                    continue
                count = int(n) if n else count
            offer = Offer(costs, count, _rarity(cells[rarity_at]) if rarity_at is not None else None)
            if offer not in seen:
                seen.append(offer)
    return seen


def _heading(el: Tag) -> Tag | None:
    """The h3 or h4 an element is, or the one its heading wrapper holds."""
    if el.name in ("h3", "h4"):
        return el
    if "mw-heading" in " ".join(el.get("class", [])):
        return el.find(re.compile(r"^h[34]$"))
    return None


def _containers(acquisition: list[Tag]) -> list[str]:
    """The containers that always give it and still exist: under "Contained
    in", or listed straight under Acquisition when they are its only source."""
    found = []
    under = None  # the sub-heading an element is under; None at the top
    for el in acquisition:
        heading = _heading(el)
        if heading is not None:
            under = heading.get_text(" ", strip=True)
            continue
        if under == "Contained in":
            entries = el.select("li")
        elif under is None:
            lists = [el] if "smw-ul-columns" in el.get("class", []) else el.select(".smw-ul-columns")
            entries = [li for ul in lists for li in ul.select("li")]
        else:
            continue
        for li in entries:
            link = next((title_of(a.get("href", "")) for a in li.select("a[href]")
                         if title_of(a.get("href", ""))), None)
            note = li.get_text(" ", strip=True).lower()
            if link and "guaranteed" in note and "discontinued" not in note and link not in found:
                found.append(link)
    return found


def parse_page(html: str) -> Page:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.select_one("h1#firstHeading") or soup.select_one("h1")
    # The article's own block: a page indicator may come first, with one of
    # its own.
    body = next((b for b in soup.select(".mw-parser-output") if b.find_parent(class_="mw-indicator") is None), None)
    title = norm(h1.get_text(" ", strip=True)) if h1 is not None else ""
    if body is None:
        return Page(title, None)
    acquisition = _section(body, "Acquisition", 2)
    variants, anchors = _variants(body)
    return Page(
        title=title,
        id=_page_id(body),
        boxes=_boxes(body),
        offers=_offers(acquisition),
        containers=_containers(acquisition),
        variants=variants,
        anchors=anchors,
    )


# --- Fetching, slowly ----------------------------------------------------


class Pacer:
    """At most one request each `gap` seconds."""

    def __init__(self, gap: float, *, clock=time.monotonic, sleep=time.sleep):
        self.gap, self.clock, self.sleep = gap, clock, sleep
        self.last: float | None = None

    def wait(self) -> None:
        if self.last is not None:
            left = self.gap - (self.clock() - self.last)
            if left > 0:
                self.sleep(left)
        self.last = self.clock()


def fetch(url: str, pacer: Pacer, *, opener=urllib.request.urlopen, sleep=time.sleep) -> bytes | None:
    """The body at `url`, or None for a 404. Waits as asked (Retry-After)
    or longer each time on 429 and 5xx; gives up after TRIES. Never sends
    a key: everything it reads is public. ArenaNet's 404 for a list of ids
    none of which exist is an empty list, not a missing page."""
    for attempt in range(TRIES):
        pacer.wait()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
        try:
            with opener(req, timeout=60) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                try:
                    said = e.read() or b""
                except OSError:
                    said = b""
                return b"[]" if b"all ids provided are invalid" in said else None
            if e.code != 429 and e.code < 500:
                raise BuildError(f"{url} answered {e.code}") from None
            after = e.headers.get("Retry-After", "") if e.headers else ""
            wait = int(after) if after.isdigit() else 30 * 2 ** attempt
            sleep(min(wait, 300))
        except (urllib.error.URLError, TimeoutError):
            sleep(30 * 2 ** attempt)
    raise BuildError(f"{url} failed {TRIES} times")


class Wiki:
    """Article pages, through a cache when one is given: a page read in the
    last CACHE_DAYS is not read again, so an interrupted run picks up where
    it stopped, and an update a month later reads what is current."""

    def __init__(self, pacer: Pacer, cache: Path | None = None, refresh: bool = False, fetcher=fetch,
                 now=time.time):
        self.pacer, self.cache, self.refresh, self.fetcher, self.now = pacer, cache, refresh, fetcher, now
        self.read = 0

    def page(self, title: str) -> Page | None:
        name = norm(title).replace(" ", "_")
        spot = self.cache / (re.sub(r"[^A-Za-z0-9._-]", lambda m: f"%{ord(m.group(0)):X}", name) + ".html") \
            if self.cache else None
        if spot is not None and spot.exists() and not self.refresh \
                and self.now() - spot.stat().st_mtime < CACHE_DAYS * 86400:
            html = spot.read_text(encoding="utf-8")
        else:
            body = self.fetcher(WIKI + urllib.parse.quote(name, safe="()',!:-."), self.pacer)
            self.read += 1
            if body is None:
                return None
            html = body.decode("utf-8", "replace")
            if spot is not None:
                spot.write_text(html, encoding="utf-8")
        return parse_page(html)


class Api:
    """ArenaNet's public endpoints, keyless. Its API answers 404 now and
    then for no reason: a 404 is asked again, and stops the run if it lasts,
    since taking it as "nothing" would leave a recipe out unsaid."""

    def __init__(self, pacer: Pacer, fetcher=fetch, sleep=time.sleep):
        self.pacer, self.fetcher, self.sleep = pacer, fetcher, sleep

    def get(self, path: str, **params):
        params["v"] = SCHEMA
        url = API + path + "?" + urllib.parse.urlencode(params)
        for attempt in range(TRIES):
            body = self.fetcher(url, self.pacer)
            if body is not None:
                return json.loads(body)
            if attempt < TRIES - 1:
                self.sleep(10 * 2 ** attempt)
        raise BuildError(f"{path} answered 404 {TRIES} times: try again later")

    def many(self, path: str, ids) -> list:
        ids = sorted(set(ids))
        out = []
        for i in range(0, len(ids), MAX_IDS):
            out += self.get(path, ids=",".join(map(str, ids[i:i + MAX_IDS])))
        return out


# --- Walking the trees ---------------------------------------------------


@dataclass
class Found:
    """What a walk found, before the ids are checked."""

    items: dict[int, str] = field(default_factory=dict)  # id -> name
    stored: set[int] = field(default_factory=set)
    recipes: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _recipe(output, source, count, ingredients, **more) -> dict:
    r = {"output": output, "source": source, "count": count, "ingredients": ingredients}
    r.update(more)
    return r


def _whole(n: float):
    return int(n) if float(n).is_integer() else n


def walk(api: Api, wiki: Wiki, targets: list[int], *, known: dict | None = None,
         max_pages: int = MAX_PAGES, say=print) -> Found:
    """Every item below `targets`, with its recipes.

    Only each item's route is walked: ArenaNet's crafting recipe if it has
    one, else its first Mystic Forge recipe, else its first vendor cost,
    else, for an armory item, a container that always gives it. Its other
    recipes are kept, for "or …", but their ingredients are only named
    (their ids looked up), not walked.

    An item an earlier file (`known`) has recipes for is not read again,
    nor anything below it: finish() merges that file whole. One it only
    named is walked like any other."""
    found = Found()
    known_items = {int(k): v for k, v in (known or {}).get("items", {}).items()}
    known_done = {r["output"] for r in (known or {}).get("recipes", [])}
    target_set = set(targets)

    materials = {i for c in api.get("materials", ids="all") for i in c["items"]}
    stored_names: dict[str, int] = {}
    shared: set[str] = set()
    for it in api.many("items", materials):
        key = norm(it["name"])
        if key in stored_names:
            shared.add(key)
        stored_names[key] = it["id"]
    for key in shared:
        stored_names.pop(key)
    currency_names = {norm(c["name"]): c["id"] for c in api.get("currencies", ids="all")}

    title_ids: dict[str, int] = {}  # a title (and any that led to it) -> its item, or 0 for none
    read_pages: dict[str, Page | None] = {}  # each title, read once
    pages: dict[int, Page] = {}  # an item's page, when a title led to it
    names: dict[int, str] = {}
    unnamed: set[int] = set()
    queue: deque[tuple[str, object, bool]] = deque()
    named: set[int] = set()
    walked: set[int] = set()

    def queue_id(item: int, deep: bool) -> None:
        queue.append(("id", item, deep))
        if item not in names:
            unnamed.add(item)

    def name_of(item: int) -> str | None:
        """ArenaNet's name for it, asked for with up to 199 others queued."""
        if item not in names:
            ask = [item] + [i for i in unnamed if i != item and i not in names][:MAX_IDS - 1]
            for it in api.many("items", ask):
                names[it["id"]] = it["name"]
            unnamed.difference_update(ask)
        return names.get(item)

    def currency(name: str) -> int | None:
        name = norm(CURRENCY_ALIASES.get(name, name))
        return COIN_ID if name in COINS else currency_names.get(name)

    def ref(title: str, deep: bool) -> tuple[str, object]:
        """An ingredient named by a page title: a stored material's id, a
        known title's id, or the title, queued to be looked up."""
        key = norm(title)
        if key in stored_names:
            queue_id(stored_names[key], deep)
            return ("id", stored_names[key])
        if title_ids.get(key):
            queue_id(title_ids[key], deep)
            return ("id", title_ids[key])
        queue.append(("title", key, deep))
        return ("title", key)

    def read(title: str) -> Page | None:
        key = norm(title)
        if key not in read_pages:
            if wiki.read >= max_pages:
                raise BuildError(f"more than {max_pages} pages: stopped")
            read_pages[key] = wiki.page(title)
        return read_pages[key]

    def name(item: int) -> str | None:
        if item not in named:
            named.add(item)
            if item in known_items:
                return known_items[item]
            got = name_of(item)
            if got is None:
                found.problems.append(f"item {item} is unknown to ArenaNet")
                return None
            found.items[item] = got
            if item in materials or item in LEAVES:
                found.stored.add(item)
        return found.items.get(item) or known_items.get(item)

    def forge(item: int, label: str, page: Page, variant: str | None) -> list[dict]:
        """The page's Mystic Forge recipes for this item, or this variant."""
        if variant is not None:
            wanted = {_box_key(f"{n} ({variant})") for n in (label, page.title)}
        elif item in RANDOM_AVERAGE:
            wanted = {_box_key(RANDOM_AVERAGE[item])}
        else:
            wanted = {_box_key(label), _box_key(page.title)}
        out = []
        for box in page.boxes:
            if box.source != "Mystic Forge" or _box_key(box.heading) not in wanted:
                continue  # a crafting recipe (ArenaNet's), or another item's
            ings = []
            for q, t in box.ingredients:
                if not t.startswith("#"):
                    ings.append({"type": "Item", "title": t, "count": _whole(q)})
                elif t[1:] in page.anchors:  # a row of this page: another variant
                    ings.append({"type": "Item", "id": page.anchors[t[1:]], "count": _whole(q)})
                else:
                    found.problems.append(f"{label}: a forge recipe names {t}, a row its page lacks: left out")
                    break
            else:
                random = item in RANDOM_AVERAGE or box.ranged or not float(box.count).is_integer()
                out.append(_recipe(item, "forge", _whole(box.count), ings,
                                   **({"guaranteed": False} if random else {})))
        return out

    def walk_item(item: int, title: str | None) -> None:
        if item in walked:
            return
        walked.add(item)
        label = name(item)
        if label is None or item in known_done or item in LEAVES or (item in materials and item not in EXPAND):
            return
        recipes: list[dict] = []
        # ArenaNet's crafting recipes: their authority.
        for r in api.many("recipes", api.get("recipes/search", output=item) or []):
            ings = [{"type": i["type"], "id": i["id"], "count": i["count"]} for i in r["ingredients"]
                    if i["type"] in ("Item", "Currency")]
            if len(ings) != len(r["ingredients"]):
                found.problems.append(f"recipe {r['id']} for {label} takes a guild upgrade: left out")
                continue
            recipes.append(_recipe(item, "craft", r["output_item_count"], ings, recipe_id=r["id"],
                                   disciplines=sorted(r["disciplines"]), rating=r["min_rating"],
                                   flags=sorted(r.get("flags", []))))
        page = pages.get(item) or read(title or label)
        # A page names its item, or the items it is a page of variants of
        # (armor that is exotic, ascended and legendary shares one page).
        variant = page.variants.get(item) if page is not None and page.id != item else None
        if page is None or (page.id != item and variant is None):
            why = ("there is no page" if page is None else "its page names no id" if page.id is None
                   else f"its page is item {page.id}")
            found.problems.append(f"{label} ({item}): {why}")
        else:
            if variant is None:  # a variant's title is its siblings' too
                title_ids[norm(page.title)] = item
                if title:
                    title_ids[norm(title)] = item
            say(f"  {label} ({item}): {len(page.boxes)} box(es), {len(page.offers)} offer(s), "
                f"{len(page.containers)} container(s)  [{wiki.read} pages read]")
            recipes += forge(item, label, page, variant)
            for offer in page.offers:
                if variant is not None and offer.rarity != variant:
                    continue  # what a vendor sells another variant for
                ings = []
                for cost, amount in offer.costs:
                    cid = currency(cost)
                    ings.append({"type": "Currency", "id": cid, "count": amount} if cid is not None
                                else {"type": "Item", "title": cost, "count": amount})
                recipes.append(_recipe(item, "vendor", offer.count, ings))
            # A container, only for an armory item (Ancora, Selachimorpha):
            # below one, a container is loot, named rather than followed.
            if not recipes and page.containers and item in target_set and variant is None:
                recipes.append(_recipe(item, "container", 1,
                                       [{"type": "Item", "title": page.containers[0], "count": 1}]))
        # The route is walked; the rest only named.
        order = {s: n for n, s in enumerate(SOURCES)}
        recipes.sort(key=lambda r: order[r["source"]])
        for n, r in enumerate(recipes):
            deep = n == 0
            for ing in r["ingredients"]:
                if "title" in ing:
                    ing["ref"] = ref(ing.pop("title"), deep)
                elif ing["type"] == "Item":
                    queue_id(ing["id"], deep)
            found.recipes.append(r)

    for t in targets:
        queue_id(t, True)
    while queue:
        kind, what, deep = queue.popleft()
        if kind == "id":
            item = int(what)
        else:
            title = str(what)
            if title not in title_ids:
                page = read(title)
                if page is None or page.id is None:
                    found.problems.append(f"no item page for {title!r}")
                    title_ids[title] = 0
                else:
                    title_ids[title] = page.id
                    title_ids.setdefault(norm(page.title), page.id)
                    pages.setdefault(page.id, page)
                    unnamed.add(page.id)
            item = title_ids[title]
            if not item:
                continue
        if deep:
            walk_item(item, what if kind == "title" else None)
        else:
            name(item)

    # Every title an ingredient named is an id now, or its recipe goes.
    kept = []
    for r in found.recipes:
        ok = True
        for ing in r["ingredients"]:
            if "ref" not in ing:
                continue
            kind, what = ing.pop("ref")
            item = what if kind == "id" else title_ids.get(what, 0)
            if not item or (item not in found.items and item not in known_items):
                why = "has no item page" if not item else f"is item {item}, which ArenaNet doesn't know"
                found.problems.append(f"{found.items.get(r['output'], r['output'])}: {what!r} {why}, "
                                      f"so its {r['source']} recipe is left out")
                ok = False
                break
            ing["id"] = int(item)
        if ok:
            kept.append(r)
    found.recipes = kept
    return found


def merge_ingredients(ings: list[dict]) -> list[dict]:
    """One entry per (type, id), counts summed: a recipe may take one item
    in two slots."""
    out: dict[tuple[str, int], dict] = {}
    for i in ings:
        key = (i["type"], i["id"])
        if key in out:
            out[key]["count"] += i["count"]
        else:
            out[key] = dict(i)
    return list(out.values())


def finish(api: Api, found: Found, armory: list[int], targets: list[int], *, retrieved: str,
           known: dict | None = None) -> dict:
    """The file: an earlier one merged in, every id checked at ArenaNet,
    one route marked for each item, and every armory item it covers but
    could not place listed."""
    items = dict(found.items)
    stored = found.stored | set(LEAVES)
    recipes_in = list(found.recipes)
    if known:
        fresh = {r["output"] for r in found.recipes}
        items.update({int(k): v for k, v in known.get("items", {}).items() if int(k) not in items})
        stored |= set(known.get("stored", []))
        recipes_in += [{k: v for k, v in r.items() if k != "route"} for r in known.get("recipes", [])
                       if r["output"] not in fresh]
    ids = set(items) | {r["output"] for r in recipes_in} \
        | {i["id"] for r in recipes_in for i in r["ingredients"] if i["type"] == "Item"}
    real = {it["id"]: it["name"] for it in api.many("items", ids)}
    missing = sorted(ids - set(real))
    if missing:
        raise BuildError(f"ids ArenaNet doesn't know: {missing[:20]}")
    currencies = {i["id"] for r in recipes_in for i in r["ingredients"] if i["type"] == "Currency"}
    currency_names = {c["id"]: c["name"] for c in api.many("currencies", currencies)} if currencies else {}
    lost = sorted(currencies - set(currency_names))
    if lost:
        raise BuildError(f"currencies ArenaNet doesn't know: {lost}")

    recipes, seen = [], set()
    for r in recipes_in:
        r = dict(r, ingredients=merge_ingredients(r["ingredients"]))
        name = real[r["output"]]
        if any(i["type"] == "Item" and i["id"] == r["output"] for i in r["ingredients"]):
            found.problems.append(f"a {r['source']} recipe for {name} makes itself: left out")
            continue
        if r["source"] == "forge" and len(r["ingredients"]) > 4:
            found.problems.append(f"a forge recipe for {name} takes more than four ingredients: left out")
            continue
        key = json.dumps(r, sort_keys=True)
        if key not in seen:
            seen.add(key)
            recipes.append(r)
    order = {s: n for n, s in enumerate(SOURCES)}
    recipes.sort(key=lambda r: (r["output"], order[r["source"]]))
    routed: set[int] = set()
    for r in recipes:
        r["route"] = r["output"] not in routed
        routed.add(r["output"])

    covered = sorted((set((known or {}).get("targets", [])) | set(targets)) & set(armory))
    unreached = {str(t): "no recipe, vendor or container the walk could read" for t in covered if t not in routed}
    return {
        "about": {
            "what": "How the items in Guild Wars 2's legendary armory are made, beyond ArenaNet's API: "
                    "Mystic Forge recipes, vendor costs and containers, with ArenaNet's crafting recipes.",
            "source": "https://wiki.guildwars2.com (article pages) and https://api.guildwars2.com",
            "licence": LICENCE,
            "licence_file": "gw2_data/LICENSE",
            "credit": CREDIT,
            "notice": NOTICE,
            "retrieved": retrieved,
            "script": "scripts/build_gw2_forge.py",
        },
        "expand": sorted(EXPAND),
        "targets": covered,
        "unreached": unreached,
        "items": {str(i): real[i] for i in sorted(ids)},
        "stored": sorted(stored & ids),
        "currencies": {str(c): currency_names[c] for c in sorted(currency_names)},
        "recipes": recipes,
    }


def dump(data: dict) -> str:
    """JSON with one recipe to a line, so a change reads as a small diff."""
    head = {k: v for k, v in data.items() if k != "recipes"}
    text = json.dumps(head, indent=1, ensure_ascii=False)
    lines = ",\n".join("  " + json.dumps(r, ensure_ascii=False, sort_keys=True) for r in data["recipes"])
    return text[:-2] + ',\n "recipes": [\n' + lines + "\n ]\n}\n"


def check(data: dict) -> None:
    """The file through gw2_forge.py's own checks, before it is written:
    a file Fritz would refuse is never written."""
    spec = importlib.util.spec_from_file_location("gw2_forge_check", ROOT / "gw2_forge.py")
    forge = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = forge  # its dataclasses look their module up
    spec.loader.exec_module(forge)
    try:
        forge.parse(json.loads(dump(data)))
    except forge.ForgeDataError as e:
        raise BuildError(f"gw2_forge.py would refuse it: {e}") from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", help="armory item ids, comma separated (a trial)")
    ap.add_argument("--refresh", action="store_true",
                    help="read every page again (with --only, those items' trees, merged into the file)")
    ap.add_argument("--cache", type=Path, default=CACHE,
                    help=f"keep the pages read here for {CACHE_DAYS} days (default: {CACHE})")
    ap.add_argument("--max-pages", type=int, default=MAX_PAGES)
    args = ap.parse_args(argv)

    wiki = Wiki(Pacer(WIKI_GAP), cache=args.cache, refresh=args.refresh)
    api = Api(Pacer(API_GAP))
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    known = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else None
    if args.refresh and not args.only:
        known = None  # a whole new file
    armory = sorted(a["id"] for a in api.get("legendaryarmory", ids="all"))
    if args.only:
        targets = [int(x) for x in args.only.split(",") if x.strip()]
        stray = sorted(set(targets) - set(armory))
        if stray:
            print(f"Not in the legendary armory: {stray}", file=sys.stderr)
            return 2
    else:
        targets = armory
    if known and not args.refresh:
        # What the file lacks, and what it couldn't place last time.
        have = set(known.get("targets", [])) - {int(t) for t in known.get("unreached", {})}
        targets = [t for t in targets if t not in have]
        print(f"{len(targets)} armory item(s) the file lacks or couldn't place.")
    try:
        found = walk(api, wiki, targets, known=None if args.refresh else known, max_pages=args.max_pages)
        retrieved = datetime.date.today().isoformat() if wiki.read or not known else known["about"]["retrieved"]
        data = finish(api, found, armory, targets, known=known, retrieved=retrieved)
        check(data)
    except BuildError as e:
        print(f"Stopped: {e}. Nothing was written.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(data), encoding="utf-8")
    print(f"Wrote {args.out}: {len(data['recipes'])} recipes, {len(data['items'])} items, "
          f"{len(data['targets'])} armory items, {len(data['unreached'])} not reached; "
          f"{wiki.read} pages read.")
    for p in found.problems:
        print("  note:", p)
    for t, why in data["unreached"].items():
        print(f"  not reached: {data['items'].get(t, t)} ({t}): {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
