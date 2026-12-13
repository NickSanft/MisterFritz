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
- **Netting, by level**: each item is taken after everything that needs it.
  Its demand is what they ask for, summed; it takes what is held, up to
  that; what is left, divided by its recipe's output and rounded up once,
  is how many goes of the recipe, whose ingredients are added to the demand
  below. So a material two branches need is rounded once, and a held part
  cuts its branch. A random result (the clover's average) makes every count
  below it rough.
- **Legendary Insight** is one pool: wallet currency 70 and its two old
  items (plans/16, § Counting what is held).
"""
from __future__ import annotations

import collections
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping

import gw2_forge

# Past this many steps down, an item is a leaf (the file's deepest is 7).
DEPTH_MAX = 10
# A count off by less than this from a whole number is that number: 31
# clovers at 0.31 a go is 100 goes, not the 101 float division gives.
EPSILON = 1e-9
INSIGHT = 70
INSIGHT_ITEMS = (77302, 98327)

Key = tuple[str, int]  # ("Item", id) or ("Currency", id)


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

    @property
    def root(self) -> Key:
        return ("Item", self.target)


def tree(forge: gw2_forge.Forge, target: int) -> Tree:
    """`target`'s tree, its loops cut and its depth limited."""
    root: Key = ("Item", target)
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

    visit(root, 0)

    def under(key: Key) -> dict[Key, int | float]:
        return {} if key in cut else needs.get(key, {})

    # Kahn's order over what is still reached once the loops are cut: every
    # cycle holds an edge back to an item under way, and that item's own
    # edges are gone.
    reached, stack = {root}, [root]
    while stack:
        for child in under(stack.pop()):
            if child not in reached:
                reached.add(child)
                stack.append(child)
    waiting = collections.Counter(child for key in reached for child in under(key))
    order: list[Key] = []
    ready = collections.deque([root])
    while ready:
        key = ready.popleft()
        order.append(key)
        for child in under(key):
            waiting[child] -= 1
            if waiting[child] == 0:
                ready.append(child)
    made = {key: recipe for key, recipe in recipes.items() if key in reached and key not in cut}
    return Tree(target=target, order=tuple(order), recipes=made,
                needs={key: tuple(needs[key].items()) for key in made}, cut=frozenset(cut))


@dataclass(frozen=True)
class Plan:
    wanted: Mapping[Key, int | float]  # what everything above asks for
    took: Mapping[Key, int | float]  # of that, what is held
    goes: Mapping[Key, int]  # how many goes of its recipe are still to make
    rough: frozenset[Key]  # counts that rest on a random result

    def left(self, key: Key) -> int | float:
        """What is still wanted beyond what is held."""
        return self.wanted.get(key, 0) - self.took.get(key, 0)


def whole(count: int | float) -> int:
    """`count` rounded up to a whole one, a hair's float error forgiven."""
    return math.ceil(count - EPSILON)


def net(tree: Tree, held: Mapping[Key, int | float]) -> Plan:
    """What it takes to make one of `tree`'s target, `held` taken off by
    level (the module's docstring)."""
    wanted: dict[Key, int | float] = {tree.root: 1}
    took: dict[Key, int | float] = {}
    goes: dict[Key, int] = {}
    rough: set[Key] = set()
    for key in tree.order:
        want = wanted.get(key, 0)
        if want <= 0:
            continue
        took[key] = min(held.get(key, 0), want)
        recipe = tree.recipes.get(key)
        if recipe is None or want - took[key] <= 0:
            continue
        goes[key] = whole((want - took[key]) / recipe.count)
        loose = key in rough or not recipe.guaranteed
        for child, count in tree.needs[key]:
            wanted[child] = wanted.get(child, 0) + goes[key] * count
            if loose:
                rough.add(child)
    return Plan(wanted=wanted, took=took, goes=goes, rough=frozenset(rough))
