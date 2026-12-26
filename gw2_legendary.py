"""
How far a person is from a Guild Wars 2 legendary (plans/16, L2): the tree
of what makes it, from gw2_data/forge.json (gw2_forge), and what is still to
make and to get once what they hold is taken off. Nothing here asks anyone
anything: gw2_tools reads the account, calls this, and says the answer.

- **A target** is an item the file covers (its `targets`, the legendary
  armory when the file was built), found by name: the whole name, else every
  word typed inside one, ignoring case, accents and apostrophes. Never by
  name alone among all items: names are not unique.
- **The tree** follows each item's route (gw2_forge.Forge.route) down to its
  leaves: a stored material not on the expand list, an item with no recipe,
  and every currency. Where the routes loop (two vendors that trade one
  emblem for the other, say), the item the loop comes back to is a leaf:
  the one first needed is the one to get. Past DEPTH_MAX, an item is a leaf
  too.
- **A set** (plans/16, L4) is one tree with a root for each piece: a
  material two pieces need is counted once, from one pool.
- **Netting, by level**: each item is taken after everything that needs it.
  Its demand is what they ask for, summed; it takes what is held, up to
  that; what is left, divided by its recipe's output and rounded up once,
  is how many goes of the recipe, whose ingredients are added to the demand
  below. So a material two branches need is rounded once, and a held part
  cuts its branch. A random result (the clover's average) makes every count
  below it rough.
- **Legendary Insight** is one pool: wallet currency 70 and its two old
  items (plans/16, § Counting what is held).
- **Collections** (plans/16, L3) lead to a part of the tree (links): one
  whose reward is in the tree, to that part; a sub-collection, whose reward
  is a step of another, wherever that one goes; else one in the target's
  own series, "Twilight II: The Perfected Nightsword", to the part a title
  in the series names (Dusk, the precursor), or to the target when none
  does. Progress is never a holding: a collection that is done leaves its
  part short until the part itself is held.
"""
from __future__ import annotations

import collections
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import gw2_forge

# Past this many steps down, an item is a leaf (the file's deepest is 7).
DEPTH_MAX = 10
# A count off by less than this from a whole number is that number: 31
# clovers at 0.31 a go is 100 goes, not the 101 float division gives.
EPSILON = 1e-9
INSIGHT = 70
INSIGHT_ITEMS = (77302, 98327)

Key = tuple[str, int]  # ("Item", id) or ("Currency", id)

# "Twilight II: The Perfected Nightsword": the series, its number, the title.
SERIES = re.compile(r"(.+?)(?: (?:I|II|III|IV|V|VI|VII|VIII|IX|X))?: (.+)")


def key_of(kind: str, id: int) -> Key:
    """An ingredient's place in a tree: Legendary Insight's old items count
    as its currency."""
    if kind == "Item" and id in INSIGHT_ITEMS:
        return ("Currency", INSIGHT)
    return (kind, id)


def fold(text: str) -> str:
    """`text` as names are matched: lower case, no accents, no apostrophes,
    other marks as spaces ("Aurene's" is "aurenes", "Mists-Grasper" two
    words)."""
    bare = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    bare = re.sub(r"['\u2019]", "", bare.casefold())
    return " ".join(re.sub(r"[^\w]+", " ", bare).split())


def match(forge: gw2_forge.Forge, asked: str) -> list[int]:
    """The targets `asked` names, by name then id: those whose whole name it
    is, else those holding every word of it."""
    words = fold(asked).split()
    if not words:
        return []
    named = sorted((forge.name(i) or "", i) for i in forge.targets)
    exact = [i for name, i in named if fold(name) == " ".join(words)]
    return exact or [i for name, i in named if all(word in fold(name) for word in words)]


@dataclass(frozen=True)
class Tree:
    target: int
    order: tuple[Key, ...]  # each before everything it needs
    recipes: Mapping[Key, gw2_forge.Recipe]  # the items made, by their route
    needs: Mapping[Key, tuple[tuple[Key, int | float], ...]]  # each made item's ingredients, summed
    cut: frozenset[Key]  # items a loop came back to, made leaves
    others: tuple[int, ...] = ()  # a set's other pieces, after target
    # the made items a vendor sells one or several at a time (Forge.offers)
    offers: Mapping[Key, tuple[gw2_forge.Recipe, ...]] = field(default_factory=dict)

    @property
    def root(self) -> Key:
        return ("Item", self.target)

    @property
    def roots(self) -> tuple[Key, ...]:
        return tuple(("Item", i) for i in (self.target, *self.others))


def tree(forge: gw2_forge.Forge, target: int, *others: int) -> Tree:
    """`target`'s tree, its loops cut and its depth limited; with `others`,
    a set's: one tree with a root for each piece."""
    roots: list[Key] = [("Item", i) for i in dict.fromkeys((target, *others))]
    needs: dict[Key, dict[Key, int | float]] = {}
    recipes: dict[Key, gw2_forge.Recipe] = {}
    state: dict[Key, bool] = {}  # True while under way, False once done
    cut: set[Key] = set()

    def visit(key: Key, depth: int) -> None:
        state[key] = True
        recipe = (forge.route(key[1]) if key[0] == "Item" and depth < DEPTH_MAX and not forge.leaf(key[1])
                  else None)
        if recipe is not None:
            recipes[key] = recipe
            parts = needs[key] = {}
            for part in recipe.ingredients:
                child = key_of(part.kind, part.id)
                parts[child] = parts.get(child, 0) + part.count
                if state.get(child) is True:
                    cut.add(child)
                elif child not in state:
                    visit(child, depth + 1)
        state[key] = False

    for root in roots:
        if root not in state:
            visit(root, 0)

    def under(key: Key) -> dict[Key, int | float]:
        return {} if key in cut else needs.get(key, {})

    # Kahn's order over what is still reached once the loops are cut: every
    # cycle holds an edge back to an item under way, and that item's own
    # edges are gone.
    reached, stack = set(roots), list(roots)
    while stack:
        for child in under(stack.pop()):
            if child not in reached:
                reached.add(child)
                stack.append(child)
    waiting = collections.Counter(child for key in reached for child in under(key))
    order: list[Key] = []
    ready = collections.deque(root for root in roots if not waiting[root])
    while ready:
        key = ready.popleft()
        order.append(key)
        for child in under(key):
            waiting[child] -= 1
            if waiting[child] == 0:
                ready.append(child)
    made = {key: recipe for key, recipe in recipes.items() if key in reached and key not in cut}
    return Tree(target=target, order=tuple(order), recipes=made,
                needs={key: tuple(needs[key].items()) for key in made}, cut=frozenset(cut),
                others=tuple(i for _, i in roots[1:]),
                offers={key: offers for key in made if len(offers := forge.offers(key[1])) > 1})


@dataclass(frozen=True)
class Plan:
    wanted: Mapping[Key, int | float]  # what everything above asks for
    took: Mapping[Key, int | float]  # of that, what is held
    goes: Mapping[Key, int]  # how many goes of its recipe are still to make
    rough: frozenset[Key]  # counts that rest on a random result
    by: Mapping[Key, gw2_forge.Recipe] = field(default_factory=dict)  # the offer taken, where not the route

    def left(self, key: Key) -> int | float:
        """What is still wanted beyond what is held."""
        return self.wanted.get(key, 0) - self.took.get(key, 0)


def whole(count: int | float) -> int:
    """`count` rounded up to a whole one, a hair's float error forgiven."""
    return math.ceil(count - EPSILON)


def net(tree: Tree, held: Mapping[Key, int | float]) -> Plan:
    """What it takes to make one of each of `tree`'s roots, `held` taken
    off by level (the module's docstring)."""
    wanted: dict[Key, int | float] = dict.fromkeys(tree.roots, 1)
    took: dict[Key, int | float] = {}
    goes: dict[Key, int] = {}
    rough: set[Key] = set()
    by: dict[Key, gw2_forge.Recipe] = {}
    for key in tree.order:
        want = wanted.get(key, 0)
        if want <= 0:
            continue
        took[key] = min(held.get(key, 0), want)
        recipe = tree.recipes.get(key)
        if recipe is None or want - took[key] <= 0:
            continue
        short, needs = want - took[key], tree.needs[key]
        if key in tree.offers:
            # The cheapest for as many as are left, the most of two as cheap.
            offer = min(tree.offers[key], key=lambda r, short=short: (
                whole(short / r.count) * r.ingredients[0].count, -r.count))
            if offer is not recipe:
                by[key] = recipe = offer
                needs = ((needs[0][0], offer.ingredients[0].count),)
        goes[key] = whole(short / recipe.count)
        loose = key in rough or not recipe.guaranteed
        for child, count in needs:
            wanted[child] = wanted.get(child, 0) + goes[key] * count
            if loose:
                rough.add(child)
    return Plan(wanted=wanted, took=took, goes=goes, rough=frozenset(rough), by=by)


@dataclass(frozen=True)
class Step:
    """One of an achievement's bits: a thing to do, collect or unlock."""
    kind: str  # "Text", "Item", "Skin" or "Minipet"
    id: int | None
    text: str  # "" when ArenaNet gives none


@dataclass(frozen=True)
class Achievement:
    id: int
    name: str
    most: int  # what finishing it takes: its last tier's count
    rewards: frozenset[int]  # the items it gives
    steps: tuple[Step, ...]
    repeatable: bool = False


def links(forge: gw2_forge.Forge, tree: Tree, achievements) -> dict[Key, list[Achievement]]:
    """Which of `achievements` lead to which part of `tree`, each to one,
    by the first rule that places it:
      1. the part it rewards (the first in the tree's order, when several);
      2. as a sub-collection, whose reward is a step of another collection,
         wherever that one goes;
      3. in the target's series, the part a title in the series names (the
         first in the tree's order), else the target. A set has no series.
    Each part's in name order, each followed by its own sub-collections."""
    achievements = list(achievements)
    place = {k: n for n, k in enumerate(tree.order)}
    titled = {fold(forge.name(i)): ("Item", i) for kind, i in tree.order if kind == "Item"}
    target = None if tree.others else fold(forge.name(tree.target))
    rewarded: dict[int, Key] = {}
    series: set[int] = set()
    named: list[Key] = []
    holder: dict[int, Achievement] = {}  # by item: the collection it is a step of (of two, the lower id)
    for a in achievements:
        parts = [("Item", i) for i in a.rewards if ("Item", i) in place]
        if parts:
            rewarded[a.id] = min(parts, key=place.__getitem__)
        found = SERIES.fullmatch(a.name)
        if found and fold(found.group(1)) == target:
            series.add(a.id)
            if fold(found.group(2)) in titled:
                named.append(titled[fold(found.group(2))])
    for a in sorted(achievements, key=lambda a: a.id):
        for s in a.steps:
            if s.kind == "Item" and s.id is not None:
                holder.setdefault(s.id, a)
    lead = min(named, key=place.__getitem__) if named else tree.root
    parent = {a.id: p for a in achievements
              if (p := next((holder[i] for i in sorted(a.rewards) if i in holder and holder[i].id != a.id), None))}

    def where(a: Achievement, seen: frozenset[int]) -> Key | None:
        if a.id in rewarded:
            return rewarded[a.id]
        up = parent.get(a.id)
        if up is not None and up.id not in seen:
            found = where(up, seen | {a.id})
            if found is not None:
                return found
        return lead if a.id in series else None

    part = {a.id: k for a in achievements if (k := where(a, frozenset())) is not None}
    under: dict[int, list[Achievement]] = {}
    for a in achievements:
        up = parent.get(a.id)
        if a.id in part and up is not None and part.get(up.id) == part[a.id]:
            under.setdefault(up.id, []).append(a)
    linked: dict[Key, list[Achievement]] = {}
    put: set[int] = set()

    def place_with_its_own(a: Achievement) -> None:
        put.add(a.id)
        linked.setdefault(part[a.id], []).append(a)
        for child in sorted(under.get(a.id, ()), key=_by_name):
            if child.id not in put:
                place_with_its_own(child)

    within = {child.id for children in under.values() for child in children}
    for a in sorted((a for a in achievements if a.id in part and a.id not in within), key=_by_name):
        place_with_its_own(a)
    # Sub-collections of each other, none on top: still said, at the end.
    for a in sorted((a for a in achievements if a.id in part), key=_by_name):
        if a.id not in put:
            place_with_its_own(a)
    return linked


def _by_name(a: Achievement) -> tuple[str, int]:
    return a.name, a.id


SLOTS = ("Helm", "Shoulders", "Coat", "Gloves", "Leggings", "Boots")  # ArenaNet's, in a set's order
WEIGHTS = ("Light", "Medium", "Heavy")


@dataclass(frozen=True)
class Piece:
    """A legendary armor piece, by ArenaNet's item details."""
    id: int
    weight: str  # one of WEIGHTS
    slot: str  # one of SLOTS, or another (an aquatic helm), in no set


def sets(forge: gw2_forge.Forge, pieces: Iterable[Piece]) -> dict[str, dict[str, tuple[int, ...]]]:
    """The armor sets among `pieces`: by name, then weight, each set's
    pieces in SLOTS' order. A piece's set is named by the words of its name
    that the names in every slot of its weight hold, less the weight's own
    word: "Obsidian Heavy Helmet" is in Obsidian's heavy set, and "Sublime
    Mistforged Triumphant Hero's Breastplate" in Mistforged Triumphant
    Hero's. Pieces short of a slot, or with two in one, make no set."""
    pieces = list(pieces)
    found: dict[str, dict[str, tuple[int, ...]]] = {}
    names: dict[str, str] = {}  # folded: as said
    for weight in WEIGHTS:
        mine = [p for p in pieces if p.weight == weight and p.slot in SLOTS and forge.name(p.id)]
        held = [{fold(w) for p in mine if p.slot == slot for w in forge.name(p.id).split()} for slot in SLOTS]
        common = set.intersection(*held)
        groups: dict[str, list[Piece]] = {}
        for p in mine:
            words = [w for w in forge.name(p.id).split() if fold(w) in common and fold(w) not in _WEIGHT_WORDS]
            if words:
                said = names.setdefault(fold(" ".join(words)), " ".join(words))
                groups.setdefault(said, []).append(p)
        for said, group in groups.items():
            if sorted(p.slot for p in group) == sorted(SLOTS):
                found.setdefault(said, {})[weight] = tuple(p.id for p in sorted(group, key=lambda p: SLOTS.index(p.slot)))
    return found


_WEIGHT_WORDS = {fold(w) for w in WEIGHTS}
