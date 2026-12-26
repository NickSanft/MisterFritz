"""
How Guild Wars 2's legendaries are made, beyond ArenaNet's API (plan 16).

gw2_data/forge.json holds how each item in the legendary armory is made,
and each item below it: ArenaNet's crafting recipes, and the Mystic Forge
recipes, vendor costs and containers its API has none of. It is built by
scripts/build_gw2_forge.py, which a person runs; Fritz only reads it, and
never contacts the wiki it comes from. Its licence is the wiki's (GFDL 1.3),
kept apart from this code: gw2_data/LICENSE. (Not data/, which is the
running bot's own folder, mounted over in both deployments.)

load() reads and checks it. A file that breaks any rule is refused as a
whole (ForgeDataError), never used in part:
  - every id is a positive whole number, and every item and currency a
    recipe names is in the file's own lists;
  - a recipe makes something, from at least one ingredient and never from
    itself; a Mystic Forge recipe takes at most four;
  - a crafting recipe carries ArenaNet's recipe id;
  - every count is positive, and a recipe's own count has a fraction only
    when its result is random (guaranteed false);
  - each item with recipes has exactly one marked as the route to follow.

The same ingredient named twice in one recipe is summed: a Mystic Forge
recipe may take one item in two slots.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

PATH = Path(__file__).resolve().parent / "gw2_data" / "forge.json"
SOURCES = ("craft", "forge", "vendor", "container")
KINDS = ("Item", "Currency")
FORGE_MAX = 4

_RECIPE_KEYS = {"output", "source", "count", "ingredients", "route", "guaranteed", "recipe_id", "disciplines",
                "rating", "flags"}
_TOP_KEYS = {"about", "expand", "targets", "unreached", "items", "stored", "currencies", "recipes"}


class ForgeDataError(Exception):
    """The data file is missing or breaks a rule: none of it is used."""


@dataclass(frozen=True)
class Ingredient:
    kind: str  # "Item" or "Currency"
    id: int
    count: int | float


@dataclass(frozen=True)
class Recipe:
    output: int
    source: str  # one of SOURCES
    count: int | float  # how many one go makes (on average, when not guaranteed)
    ingredients: tuple[Ingredient, ...]
    route: bool  # the one to follow, of the item's recipes
    guaranteed: bool = True
    recipe_id: int | None = None  # ArenaNet's, for a crafting recipe
    disciplines: tuple[str, ...] = ()
    rating: int | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Forge:
    retrieved: datetime.date
    items: Mapping[int, str]
    currencies: Mapping[int, str]
    recipes: Mapping[int, tuple[Recipe, ...]]  # by what they make
    stored: frozenset[int]  # items with a place in material storage, and the few bought or found like them
    expand: frozenset[int]  # stored items walked all the same
    targets: frozenset[int]  # the armory items the file covers
    unreached: Mapping[int, str]  # armory items it covers but couldn't place, and why

    def route(self, item: int) -> Recipe | None:
        """The recipe to follow for `item`, or None: a leaf."""
        return next((r for r in self.recipes.get(item, ()) if r.route), None)

    def others(self, item: int) -> tuple[Recipe, ...]:
        """Its other recipes, for "or …"."""
        return tuple(r for r in self.recipes.get(item, ()) if not r.route)

    def offers(self, item: int) -> tuple[Recipe, ...]:
        """Its route, and where that is a vendor's price in one thing, the
        vendors' others in the same: one Box o' Fun for 80 gems, or five
        for 320."""
        route = self.route(item)
        if route is None or route.source != "vendor" or len(route.ingredients) != 1:
            return () if route is None else (route,)
        paid = (route.ingredients[0].kind, route.ingredients[0].id)
        return (route, *(r for r in self.others(item) if r.source == "vendor" and r.guaranteed
                         and [(i.kind, i.id) for i in r.ingredients] == [paid]))

    def leaf(self, item: int) -> bool:
        """Counted, never expanded: a stored material not in `expand`, or an
        item with no recipe."""
        return (item in self.stored and item not in self.expand) or self.route(item) is None

    def name(self, item: int) -> str | None:
        return self.items.get(item)


def _id(value, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise ForgeDataError(f"{where}: {value!r} is not an id")
    return value


def _key_id(key, where: str) -> int:
    if not isinstance(key, str) or not re.fullmatch(r"[1-9]\d*", key):
        raise ForgeDataError(f"{where}: {key!r} is not an id")
    return int(key)


def _count(value, where: str) -> int | float:
    if type(value) not in (int, float) or not 0 < value < float("inf"):  # NaN fails both
        raise ForgeDataError(f"{where}: {value!r} is not a positive count")
    return value


def _names(value, where: str) -> dict[int, str]:
    if not isinstance(value, dict):
        raise ForgeDataError(f"{where} is not a table")
    out = {}
    for k, v in value.items():
        if not isinstance(v, str) or not v.strip():
            raise ForgeDataError(f"{where}[{k!r}] has no name")
        out[_key_id(k, where)] = v
    return out


def _ids(value, where: str) -> frozenset[int]:
    if not isinstance(value, list):
        raise ForgeDataError(f"{where} is not a list")
    return frozenset(_id(v, where) for v in value)


def _recipe(raw, n: int, items: Mapping[int, str], currencies: Mapping[int, str]) -> Recipe:
    where = f"recipe {n}"
    if not isinstance(raw, dict):
        raise ForgeDataError(f"{where} is not a table")
    stray = set(raw) - _RECIPE_KEYS
    if stray:
        raise ForgeDataError(f"{where} has unknown keys: {sorted(stray)}")
    output = _id(raw.get("output"), f"{where}'s output")
    if output not in items:
        raise ForgeDataError(f"{where} makes item {output}, which the file doesn't list")
    source = raw.get("source")
    if source not in SOURCES:
        raise ForgeDataError(f"{where}: {source!r} is not a source")
    guaranteed = raw.get("guaranteed", True)
    if type(guaranteed) is not bool:
        raise ForgeDataError(f"{where}: guaranteed is not true or false")
    count = _count(raw.get("count"), f"{where}'s count")
    if guaranteed and not float(count).is_integer():
        raise ForgeDataError(f"{where}: a guaranteed result of {count} is not whole")
    if type(raw.get("route")) is not bool:
        raise ForgeDataError(f"{where}: route is not true or false")
    raw_ings = raw.get("ingredients")
    if not isinstance(raw_ings, list) or not raw_ings:
        raise ForgeDataError(f"{where} has no ingredients")
    summed: dict[tuple[str, int], int | float] = {}
    for i, ing in enumerate(raw_ings):
        at = f"{where}'s ingredient {i}"
        if not isinstance(ing, dict) or set(ing) != {"type", "id", "count"}:
            raise ForgeDataError(f"{at} is not {{type, id, count}}")
        kind = ing["type"]
        if kind not in KINDS:
            raise ForgeDataError(f"{at}: {kind!r} is not Item or Currency")
        iid = _id(ing["id"], at)
        if kind == "Item" and iid not in items:
            raise ForgeDataError(f"{at}: item {iid} isn't in the file's items")
        if kind == "Currency" and iid not in currencies:
            raise ForgeDataError(f"{at}: currency {iid} isn't in the file's currencies")
        if kind == "Item" and iid == output:
            raise ForgeDataError(f"{where} makes item {output} from itself")
        summed[(kind, iid)] = summed.get((kind, iid), 0) + _count(ing["count"], at)
    if source == "forge" and len(summed) > FORGE_MAX:
        raise ForgeDataError(f"{where}: a Mystic Forge recipe takes at most {FORGE_MAX} ingredients")
    recipe_id = raw.get("recipe_id")
    rating = raw.get("rating")
    disciplines = raw.get("disciplines", [])
    flags = raw.get("flags", [])
    if source == "craft":
        _id(recipe_id, f"{where}'s recipe_id")
        if type(rating) is not int or rating < 0:
            raise ForgeDataError(f"{where}: {rating!r} is not a rating")
        if not isinstance(disciplines, list) or not disciplines or not all(isinstance(d, str) for d in disciplines):
            raise ForgeDataError(f"{where} names no discipline")
    elif recipe_id is not None or rating is not None or disciplines:
        raise ForgeDataError(f"{where}: only a crafting recipe has a recipe id, a rating or disciplines")
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        raise ForgeDataError(f"{where}: flags are not a list of names")
    return Recipe(
        output=output,
        source=source,
        count=count,
        ingredients=tuple(Ingredient(k, i, c) for (k, i), c in summed.items()),
        route=raw["route"],
        guaranteed=guaranteed,
        recipe_id=recipe_id,
        disciplines=tuple(disciplines),
        rating=rating,
        flags=tuple(flags),
    )


def parse(data) -> Forge:
    """The file's contents, checked; ForgeDataError at the first rule broken."""
    if not isinstance(data, dict):
        raise ForgeDataError("the file is not a table")
    missing = _TOP_KEYS - set(data)
    if missing:
        raise ForgeDataError(f"the file lacks {sorted(missing)}")
    about = data["about"]
    if not isinstance(about, dict) or not isinstance(about.get("retrieved"), str):
        raise ForgeDataError("the file doesn't say when it was retrieved")
    try:
        retrieved = datetime.date.fromisoformat(about["retrieved"])
    except ValueError:
        raise ForgeDataError(f"{about['retrieved']!r} is not a date") from None
    items = _names(data["items"], "items")
    currencies = _names(data["currencies"], "currencies")
    targets = _ids(data["targets"], "targets")
    if not isinstance(data["unreached"], dict):
        raise ForgeDataError("unreached is not a table")
    unreached = {}
    for k, why in data["unreached"].items():
        t = _key_id(k, "unreached")
        if t not in targets:
            raise ForgeDataError(f"unreached item {t} is not one of the targets")
        if not isinstance(why, str):
            raise ForgeDataError(f"unreached item {t} gives no reason")
        unreached[t] = why
    if not isinstance(data["recipes"], list):
        raise ForgeDataError("recipes is not a list")
    by_output: dict[int, list[Recipe]] = {}
    for n, raw in enumerate(data["recipes"]):
        r = _recipe(raw, n, items, currencies)
        by_output.setdefault(r.output, []).append(r)
    for output, rs in by_output.items():
        routes = sum(r.route for r in rs)
        if routes != 1:
            raise ForgeDataError(f"item {output} has {routes} recipes marked as the route, not one")
    return Forge(
        retrieved=retrieved,
        items=MappingProxyType(items),
        currencies=MappingProxyType(currencies),
        recipes=MappingProxyType({k: tuple(v) for k, v in by_output.items()}),
        stored=_ids(data["stored"], "stored"),
        expand=_ids(data["expand"], "expand"),
        targets=targets,
        unreached=MappingProxyType(unreached),
    )


_lock = threading.Lock()
_cache: dict[Path, tuple[int, Forge]] = {}


def load(path: Path | str = PATH) -> Forge:
    """The data file, checked; read again only when it changes on disk."""
    path = Path(path)
    try:
        stamp = os.stat(path).st_mtime_ns
    except FileNotFoundError:
        raise ForgeDataError(f"there is no {path.name}") from None
    with _lock:
        held = _cache.get(path)
        if held is not None and held[0] == stamp:
            return held[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ForgeDataError(f"{path.name} can't be read: {type(e).__name__}") from None
    forge = parse(data)
    with _lock:
        _cache[path] = (stamp, forge)
    return forge
