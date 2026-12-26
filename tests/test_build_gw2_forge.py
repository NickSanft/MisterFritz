"""scripts/build_gw2_forge.py: reading the wiki's article pages, walking a
legendary's tree, and writing the file gw2_forge reads (plan 16, L1).

The pages here are written by hand in the shape of the wiki's own (recipe
boxes, infoboxes, vendor tables, "Contained in" lists); nothing is fetched.
"""

import importlib.util
import io
import json
import sys
import tempfile
import time
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import gw2_forge

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_gw2_forge", ROOT / "scripts" / "build_gw2_forge.py")
build = importlib.util.module_from_spec(_spec)
sys.modules["build_gw2_forge"] = build  # its dataclasses look their module up
_spec.loader.exec_module(build)


# --- Pages in the wiki's shape -------------------------------------------


def h(level, text):
    return f'<div class="mw-heading mw-heading{level}"><h{level} id="{text}">{text}</h{level}>' \
           f'<span class="mw-editsection">[ edit ]</span></div>'


def link(title, text=None):
    return f'<a href="/wiki/{title.replace(" ", "_")}" title="{title}">{text or title}</a>'


def box(heading, source, ingredients, out="1"):
    rows = "".join(f'<dt>{q}</dt><dd><a href="{t}">The ascended one</a></dd>' if t.startswith("#") else
                   f'<dt>{q}</dt><dd><span class="item-icon"><a href="/wiki/{t.replace(" ", "_")}">'
                   f'<img alt="{t}.png"/></a></span> {link(t)}</dd>' for q, t in ingredients)
    src = link(source) if source == "Mystic Forge" else source
    label = "Source" if source == "Mystic Forge" else "Discipline"
    return (f'<div class="recipe-box"><div class="heading">{heading}</div><div class="wrapper"><dl>'
            f'<dt>{label}</dt><dd>{src}</dd><dt>Output qty.</dt><dd>{out}</dd></dl></div>'
            f'<div class="subheading">Ingredients</div><div class="ingredients"><dl>{rows}</dl></div></div>')


def cost(*parts):
    """A cost cell: (amount, name) pairs, as an icon and its link."""
    return "".join(f'{n} <span><a href="/wiki/{c.replace(" ", "_")}" title="{c}"><img alt="{c}"/></a></span> '
                   for n, c in parts)


def npc(*costs, qty=None, rarities=None, gray=()):
    """A vendor table: one row a cost. `rarities` adds the Rarity column
    a page of variants has; rows in `gray` are greyed out."""
    head = ("<tr><th>Vendor</th><th>Area</th><th>Zone</th>" + ("<th>Rarity</th>" if rarities else "")
            + ("<th>Quantity</th>" if qty else "") + "<th>Cost</th></tr>")
    rows = "".join(f'<tr class="{"gray" if n in gray else ""}"><td>Miyani</td><td>Trader\'s Forum</td><td>Lion\'s Arch</td>'
                   + (f"<td>X {rarities[n]}</td>" if rarities else "") + (f"<td>{qty}</td>" if qty else "")
                   + f'<td style="text-align:right">{c}</td></tr>' for n, c in enumerate(costs))
    return f'<table class="npc sortable table">{head}{rows}</table>'


def variants(*rows):
    """A page of variants' table: (item id, rarity) rows, anchored item1…."""
    body = "".join(f'<tr id="item{n}"><td>X <span class="gamelink" data-id="{i}" data-type="item"></span></td>'
                   f"<td>80</td><td>{r[0]} {r}</td><td>Defense</td><td>-</td></tr>" for n, (i, r) in enumerate(rows, 1))
    return ('<table class="equip craftvariants sortable table"><tr><th>Name</th><th>Level</th><th>Rarity</th>'
            f"<th>Stats</th><th>Cost</th></tr>{body}</table>")


def page(title, *, api_id=None, game_link=None, boxes="", acquisition="", contained=(), used_in="", top=(),
         extra=""):
    rows = ""
    if api_id is not None:
        rows += f'<dt>API</dt><dd><a href="https://api.guildwars2.com/v2/items?ids={api_id}">{api_id}</a></dd>'
    if game_link is not None:
        rows += f'<dt>Game link</dt><dd><span class="gamelink" data-id="{game_link}" data-type="item"></span></dd>'
    infobox = f'<div class="infobox"><dl><dt>Rarity</dt><dd>Legendary</dd>{rows}</dl></div>' if rows else ""
    acq = ""
    if acquisition or contained or top:
        items = "".join(f"<li>{link(t)} ({note})</li>" for t, note in contained)
        acq = h(2, "Acquisition")
        if top:  # a list straight under Acquisition: its only source
            acq += '<div class="smw-ul-columns"><ul>' + "".join(f"<li>{link(t)} ({n})</li>" for t, n in top) + "</ul></div>"
        acq += acquisition
        if contained:
            acq += h(3, "Contained in") + f'<div class="smw-ul-columns"><ul>{items}</ul></div>' + h(3, "Other") + "<p>-</p>"
    used = h(2, "Used in") + used_in if used_in else ""
    return (f'<html><body><h1 id="firstHeading">{title}</h1><div class="mw-parser-output">{infobox}'
            f"<p>A thing.</p>{boxes}{acq}{extra}{used}{h(2, 'Trivia')}<p>None.</p></div></body></html>")


class TestReadingAPage(unittest.TestCase):
    def test_a_forge_recipe_and_the_items_id(self):
        p = build.parse_page(page("Gift of Fortune", api_id=19626, boxes=box(
            "Gift of Fortune", "Mystic Forge", [(77, "Mystic Clover"), (250, "Glob of Ectoplasm"), (1, "Gift of Magic")])))
        self.assertEqual((p.title, p.id), ("Gift of Fortune", 19626))
        self.assertEqual(len(p.boxes), 1)
        b = p.boxes[0]
        self.assertEqual((b.heading, b.source, b.count, b.ranged), ("Gift of Fortune", "Mystic Forge", 1.0, False))
        self.assertEqual(b.ingredients, [(77, "Mystic Clover"), (250, "Glob of Ectoplasm"), (1, "Gift of Magic")])

    def test_a_page_indicators_block_is_not_the_article(self):
        html = page("Gift of Fortune", api_id=19626).replace(
            '<div class="mw-parser-output">',
            '<div class="mw-indicator"><div class="mw-parser-output"></div></div><div class="mw-parser-output">', 1)
        self.assertEqual(build.parse_page(html).id, 19626)

    def test_the_id_from_the_game_link_and_none_without_an_infobox(self):
        self.assertEqual(build.parse_page(page("Bloodstone Shard", game_link=20797)).id, 20797)
        self.assertIsNone(build.parse_page(page("Ancora Pax")).id)
        self.assertIsNone(build.parse_page("<html><body><h1>Empty</h1></body></html>").id)

    def test_a_crafting_box_and_a_range(self):
        p = build.parse_page(page("X", api_id=1, boxes=box("X", "Weaponsmith", [(5, "Ore")])
                                  + box("X", "Mystic Forge", [(1, "Ore")], out="1–10")))
        self.assertEqual([(b.source, b.ranged) for b in p.boxes], [("Weaponsmith", False), ("Mystic Forge", True)])

    def test_a_box_with_an_unreadable_ingredient_is_dropped(self):
        bad = box("X", "Mystic Forge", [(1, "Ore"), (2, "Gem")]).replace("<dt>2</dt>", "<dt>some</dt>")
        self.assertEqual(build.parse_page(page("X", api_id=1, boxes=bad)).boxes, [])

    def test_what_a_vendor_sells_it_for_under_acquisition_only(self):
        p = build.parse_page(page(
            "Bloodstone Shard", game_link=20797,
            acquisition=npc(cost((200, "Spirit Shard")), cost((200, "Spirit Shard")),
                            cost((5, "Gold coin"), (20, "Silver coin"), (1, "Mystic Coin"))),
            used_in=npc(cost((1, "Bloodstone Shard")))))
        self.assertEqual([(o.costs, o.count) for o in p.offers], [
            ((("Spirit Shard", 200),), 1),
            ((("Mystic Coin", 1), ("Coin", 52000)), 1),
        ], "the same cost once, coins in copper, and nothing from Used in")

    def test_a_vendor_quantity(self):
        p = build.parse_page(page("Clover", api_id=11, acquisition=npc(cost((3, "Spirit Shard")), qty="10")))
        self.assertEqual(p.offers[0].count, 10)
        p = build.parse_page(page("Clover", api_id=11, acquisition=npc(cost((3, "Spirit Shard")), qty="0.5")))
        self.assertEqual(p.offers, [], "half of one is not a purchase")

    def test_a_vendor_that_no_longer_sells_it(self):
        table = npc(cost((500, "Badge of Honor")), cost((2, "Spirit Shard")), cost((3, "Spirit Shard")), gray=(0,))
        table = table.replace("<td>Miyani</td>", "<td>Battle Master (vendor currently unavailable)</td>", 2)
        table = table.replace("<td>Battle Master (vendor currently unavailable)</td>", "<td>Miyani</td>", 1)
        p = build.parse_page(page("Gift of Battle", api_id=19678, acquisition=table))
        self.assertEqual([o.costs for o in p.offers], [(("Spirit Shard", 3),)], "a grey row and an unavailable one")

    def test_a_page_of_variants(self):
        p = build.parse_page(page(
            "Hero's Helm", boxes=box("Hero's Helm (legendary)", "Mystic Forge", [(1, "#item2"), (1, "Gift of War")]),
            acquisition=npc(cost((175, "Spirit Shard")), cost((3, "Spirit Shard")), rarities=["Exotic", "Ascended"]),
            extra=variants((6617, "Exotic"), (81330, "Ascended"), (84176, "Legendary"))))
        self.assertIsNone(p.id)
        self.assertEqual(p.variants, {6617: "exotic", 81330: "ascended", 84176: "legendary"})
        self.assertEqual(p.anchors, {"item1": 6617, "item2": 81330, "item3": 84176})
        self.assertEqual(p.boxes[0].ingredients, [(1.0, "#item2"), (1.0, "Gift of War")])
        self.assertEqual([o.rarity for o in p.offers], ["exotic", "ascended"])

    def test_a_skills_id_is_not_an_items(self):
        html = page("Mirror").replace(
            '<p>A thing.</p>',
            '<div class="infobox"><dl><dt>Game link</dt><dd><span class="gamelink" data-id="10177" data-type="skill">'
            '</span></dd><dt>API</dt><dd><a href="https://api.guildwars2.com/v2/skills?ids=10177&amp;lang=en">10177'
            '</a></dd></dl></div><p>A thing.</p>', 1)
        self.assertIsNone(build.parse_page(html).id)

    def test_the_containers_that_always_give_it(self):
        p = build.parse_page(page("Ancora Pax", api_id=4, contained=[
            ("Aetheric Anchor", "guaranteed"), ("Legendary Choice Box", "choice"),
            ("Old Reliquary", "guaranteed, discontinued")]))
        self.assertEqual(p.containers, ["Aetheric Anchor"])

    def test_a_container_listed_straight_under_acquisition(self):
        p = build.parse_page(page("Ancora Pax", api_id=4, top=[("Aetheric Anchor", "guaranteed"), ("Chest", "choice")]))
        self.assertEqual(p.containers, ["Aetheric Anchor"])

    def test_a_cost_that_cant_be_read(self):
        from bs4 import BeautifulSoup
        cell = lambda html: BeautifulSoup(f"<td>{html}</td>", "html.parser").td  # noqa: E731
        self.assertIsNone(build._costs(cell("200")))
        self.assertIsNone(build._costs(cell("1 2 " + cost((3, "Spirit Shard")))))
        self.assertIsNone(build._costs(cell(cost((3, "Spirit Shard")) + " 5")), "a number with nothing after it")
        self.assertIsNone(build._costs(cell("")))
        self.assertEqual(build._costs(cell(cost((1, "Gold coin")))), ((("Coin", 10000),), 1))
        bulk = '10&nbsp;for&nbsp;1&nbsp;<span><a href="/wiki/Spirit_Shard" title="Spirit Shard"><img alt="Spirit Shard"/></a></span>'
        self.assertEqual(build._costs(cell(bulk)), ((("Spirit Shard", 1),), 10), "ten for one shard")

    def test_titles(self):
        self.assertEqual(build.title_of("/wiki/Gift_of_Fortune"), "Gift of Fortune")
        self.assertEqual(build.title_of("/wiki/Philosopher%27s_Stone#Acquisition"), "Philosopher's Stone")
        for href in ("/wiki/Special:Search", "/wiki/File:Clover.png", "/wiki/Category:Gifts", "https://x/y", "/wiki/"):
            self.assertIsNone(build.title_of(href), href)
        self.assertEqual(build.norm("gift_of  fortune"), "Gift of fortune")


# --- Fetching ------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


class TestFetching(unittest.TestCase):
    def test_the_pacer_keeps_its_gap(self):
        c = Clock()
        p = build.Pacer(4.0, clock=c, sleep=c.sleep)
        p.wait()
        c.now += 1.5
        p.wait()
        p.wait()
        self.assertEqual(c.slept, [2.5, 4.0])

    def _opener(self, *answers):
        seen = []

        def opener(req, timeout):
            seen.append(req)
            a = answers[len(seen) - 1]
            if isinstance(a, Exception):
                raise a
            return mock.MagicMock(__enter__=lambda s: mock.MagicMock(read=lambda: a), __exit__=lambda *x: None)
        return opener, seen

    def err(self, code, after=None):
        hdrs = {"Retry-After": after} if after else {}
        return urllib.error.HTTPError("u", code, "x", hdrs, None)

    def test_a_page_and_never_a_key(self):
        opener, seen = self._opener(b"body")
        c = Clock()
        self.assertEqual(build.fetch("https://w/x", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener), b"body")
        headers = {k.lower(): v for k, v in seen[0].header_items()}
        self.assertEqual(headers["user-agent"], build.USER_AGENT)
        self.assertNotIn("authorization", headers)

    def test_a_missing_page_is_none(self):
        opener, _ = self._opener(self.err(404))
        c = Clock()
        self.assertIsNone(build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep))

    def test_arenanets_404_for_ids_that_dont_exist_is_an_empty_list(self):
        none = urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b'{"text": "all ids provided are invalid"}'))
        opener, _ = self._opener(none)
        c = Clock()
        self.assertEqual(build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener), b"[]")

    def test_arenanets_stray_404s_are_asked_again_then_stop_the_run(self):
        answers = [None, None, b"[1]"]
        c = Clock()
        api = build.Api(build.Pacer(0), fetcher=lambda url, pacer: answers.pop(0), sleep=c.sleep)
        self.assertEqual(api.get("recipes/search", output=2), [1])
        self.assertEqual(c.slept, [10, 20])
        c = Clock()
        api = build.Api(build.Pacer(0), fetcher=lambda url, pacer: None, sleep=c.sleep)
        with self.assertRaises(build.BuildError):
            api.get("recipes/search", output=2)
        self.assertEqual(len(c.slept), build.TRIES - 1)

    def test_it_waits_as_asked_and_longer_each_time(self):
        opener, _ = self._opener(self.err(429, "7"), self.err(503), self.err(502), b"ok")
        c = Clock()
        self.assertEqual(build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep), b"ok")
        self.assertEqual(c.slept, [7, 60, 120])

    def test_it_never_waits_longer_than_five_minutes(self):
        opener, _ = self._opener(self.err(429, "86400"), b"ok")
        c = Clock()
        build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep)
        self.assertEqual(c.slept, [300])

    def test_it_gives_up(self):
        opener, _ = self._opener(*[self.err(500)] * build.TRIES)
        c = Clock()
        with self.assertRaises(build.BuildError):
            build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep)
        opener, _ = self._opener(urllib.error.URLError("down"), *[TimeoutError()] * (build.TRIES - 1))
        with self.assertRaises(build.BuildError):
            build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep)

    def test_a_refusal_stops_at_once(self):
        opener, seen = self._opener(self.err(403), b"never")
        c = Clock()
        with self.assertRaises(build.BuildError):
            build.fetch("https://w/u", build.Pacer(0, clock=c, sleep=c.sleep), opener=opener, sleep=c.sleep)
        self.assertEqual(len(seen), 1)

    def test_arenanet_in_batches_of_200_with_the_schema_and_a_404_stops_it(self):
        urls = []

        def fetcher(url, pacer):
            urls.append(url)
            ids = url.split("ids=")[1].split("&")[0].split("%2C")
            return json.dumps([{"id": int(i)} for i in ids]).encode()
        api = build.Api(build.Pacer(0), fetcher=fetcher)
        self.assertEqual(len(api.many("items", range(1, 451))), 450)
        self.assertEqual(len(urls), 3)
        self.assertTrue(all("v=2025-08-29T01%3A00%3A00.000Z" in u for u in urls), urls[0])
        with self.assertRaises(build.BuildError):
            build.Api(build.Pacer(0), fetcher=lambda url, pacer: None, sleep=lambda s: None).many("items", [1])

    def test_the_wiki_keeps_what_it_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fetcher(url, pacer):
                calls.append(url)
                return page("Gift of Fortune", api_id=19626).encode() if "Fortune" in url else None
            w = build.Wiki(build.Pacer(0), cache=Path(tmp), fetcher=fetcher)
            self.assertEqual(w.page("Gift of Fortune").id, 19626)
            self.assertEqual(w.page("Gift_of_Fortune").id, 19626)
            self.assertIsNone(w.page("Nowhere"))
            self.assertEqual(len(calls), 2, "the second read came from the cache")
            self.assertEqual(calls[0], build.WIKI + "Gift_of_Fortune")
            fresh = build.Wiki(build.Pacer(0), cache=Path(tmp), refresh=True, fetcher=fetcher)
            fresh.page("Gift of Fortune")
            self.assertEqual(len(calls), 3, "--refresh reads it again")
            week = build.CACHE_DAYS * 86400
            later = build.Wiki(build.Pacer(0), cache=Path(tmp), fetcher=fetcher, now=lambda: time.time() + week - 60)
            later.page("Gift of Fortune")
            self.assertEqual(len(calls), 3, "inside the week, kept")
            later = build.Wiki(build.Pacer(0), cache=Path(tmp), fetcher=fetcher, now=lambda: time.time() + week + 60)
            later.page("Gift of Fortune")
            self.assertEqual(len(calls), 4, "after it, read again")


# --- Walking a tree ------------------------------------------------------

# Legendary 1: forge from Precursor (2, crafted), Gift of Test (3, from a
# vendor) and 250 Ore (10, stored). The gift costs Spirit Shards and a
# Mystic Clover (11, stored but walked), whose forge result is random and
# takes Philosopher's Stones (14, from a vendor). Ancora (4) comes out of a
# container (15). Mystery (5) has no page. A recipe naming a page that
# names no item is left out.
ITEMS = {1: "Legendary", 2: "Precursor", 3: "Gift of Test", 4: "Ancora", 5: "Mystery", 6: "Second Legendary",
         10: "Ore", 11: "Mystic Clover", 13: "Inscription", 14: "Philosopher's Stone", 15: "Anchor",
         16: "Lonely Gift", 17: "Bloodstone", 18: "Rare Rock", 7: "Hero's Helm", 8: "Hero's Helm", 9: "Gift of War"}
PAGES = {
    "Legendary": page("Legendary", api_id=1, boxes=box(
        "Legendary", "Mystic Forge", [(1, "Precursor"), (1, "Gift of Test"), (125, "Ore"), (125, "Ore")])
        + box("Second Legendary", "Mystic Forge", [(1, "Legendary")])),
    "Precursor": page("Precursor", api_id=2, boxes=box("Precursor", "Weaponsmith", [(5, "Ore")])
                      + box("Precursor", "Mystic Forge", [(1, "Bloodstone")])),
    "Bloodstone": page("Bloodstone", api_id=17, acquisition=npc(cost((1, "Rare Rock")))),
    "Rare Rock": page("Rare Rock", api_id=18),
    "Gift of Test": page("Gift of Test", game_link=3,
                         acquisition=npc(cost((200, "Spirit Shard"), (1, "Mystic Clover")))),
    "Mystic Clover": page("Mystic Clover", api_id=11, boxes=box(
        "1 Mystic Clover or other materials (random)", "Mystic Forge", [(1, "Ore"), (6, "Philosopher's Stone")])
        + box("Mystic Clover Average", "Mystic Forge", [(1, "Ore"), (6, "Philosopher's Stone")], out="0.31")),
    "Philosopher's Stone": page("Philosopher's Stone", api_id=14, acquisition=npc(cost((1, "Spirit Shard")))),
    "Ancora": page("Ancora", api_id=4, contained=[("Anchor", "guaranteed")]),
    "Anchor": page("Anchor", api_id=15, boxes=box("Anchor", "Mystic Forge", [(1, "Gift of Test")])),
    "Inscription": page("Inscription", api_id=13, contained=[("Anchor", "guaranteed")]),
    "Second Legendary": page("Second Legendary", api_id=6, boxes=box(
        "Second Legendary", "Mystic Forge", [(1, "Gift of Test"), (1, "Lonely Gift"), (1, "Nowhere")])),
    "Lonely Gift": page("Lonely Gift", api_id=16),
    "Nowhere": page("Nowhere"),
    # Armor in two variants on one page: the legendary (7) from the ascended
    # (8) in the forge; the ascended from a vendor, whose exotic row is no
    # one's here.
    "Hero's Helm": page("Hero's Helm", boxes=box("Hero's Helm (legendary)", "Mystic Forge",
                                                 [(1, "#item1"), (1, "Gift of War")]),
                        acquisition=npc(cost((175, "Spirit Shard")), cost((3, "Spirit Shard")),
                                        rarities=["Exotic", "Ascended"]),
                        extra=variants((8, "Ascended"), (7, "Legendary"))),
    "Gift of War": page("Gift of War", api_id=9, acquisition=npc(cost((1, "Spirit Shard")))),
}
RECIPES = {9002: {"id": 9002, "output_item_id": 2, "output_item_count": 1, "disciplines": ["Scribe"],
                  "min_rating": 400, "flags": [],
                  "ingredients": [{"type": "GuildUpgrade", "id": 77, "count": 1}]},
           9001: {"id": 9001, "output_item_id": 2, "output_item_count": 1, "disciplines": ["Weaponsmith"],
                  "min_rating": 500, "flags": ["LearnedFromItem"],
                  "ingredients": [{"type": "Item", "id": 10, "count": 5}, {"type": "Item", "id": 13, "count": 1}]}}


class FakeApi:
    def __init__(self, armory=(1, 4, 5, 6), items=None, materials=(10, 11)):
        self.armory, self.items, self.materials = list(armory), dict(items or ITEMS), list(materials)
        self.calls = []

    def get(self, path, **params):
        self.calls.append((path, params))
        if path == "materials":
            return [{"id": 5, "items": self.materials}]
        if path == "currencies":
            return [{"id": 23, "name": "Spirit Shard"}, {"id": 1, "name": "Coin"},
                    {"id": 33, "name": "Ascended Shards of Glory"}]
        if path == "recipes/search":
            return [9001, 9002] if params["output"] == 2 else []
        if path == "legendaryarmory":
            return [{"id": a, "max_count": 1} for a in self.armory]
        raise AssertionError(path)

    def many(self, path, ids):
        ids = sorted(set(ids))
        self.calls.append((path, {"ids": ids}))
        if path == "items":
            return [{"id": i, "name": self.items[i]} for i in ids if i in self.items]
        if path == "recipes":
            return [RECIPES[i] for i in ids]
        if path == "currencies":
            return [c for c in self.get("currencies") if c["id"] in ids]
        raise AssertionError(path)


class FakeWiki:
    def __init__(self, pages=None):
        self.pages = dict(pages or PAGES)
        self.read = 0
        self.asked = []

    def page(self, title):
        self.read += 1
        self.asked.append(build.norm(title))
        html = self.pages.get(build.norm(title))
        return build.parse_page(html) if html is not None else None


def run(targets=(1, 4, 5), known=None, wiki=None, api=None):
    api, wiki = api or FakeApi(), wiki or FakeWiki()
    with mock.patch.dict(build.EXPAND, {11: "Mystic Clover"}), \
            mock.patch.dict(build.RANDOM_AVERAGE, {11: "Mystic Clover Average"}):
        found = build.walk(api, wiki, list(targets), known=known, say=lambda *a: None)
        data = build.finish(api, found, api.armory, list(targets), retrieved="2026-12-12", known=known)
    return data, found, api, wiki


def route(data, item):
    return next(r for r in data["recipes"] if r["output"] == item and r["route"])


class TestWalking(unittest.TestCase):
    def setUp(self):
        self.data, self.found, self.api, self.wiki = run()

    def test_the_tree_and_its_sources(self):
        d = self.data
        self.assertEqual(route(d, 1)["source"], "forge")
        self.assertEqual(route(d, 1)["ingredients"], [{"type": "Item", "id": 2, "count": 1},
                                                      {"type": "Item", "id": 3, "count": 1},
                                                      {"type": "Item", "id": 10, "count": 250}])
        self.assertEqual(route(d, 2)["source"], "craft")
        self.assertEqual(route(d, 2)["recipe_id"], 9001)
        self.assertEqual(route(d, 3)["ingredients"], [{"type": "Currency", "id": 23, "count": 200},
                                                      {"type": "Item", "id": 11, "count": 1}])
        self.assertEqual((route(d, 11)["count"], route(d, 11)["guaranteed"]), (0.31, False))
        self.assertEqual(sum(r["output"] == 11 for r in d["recipes"]), 1, "only the average box")
        self.assertEqual(route(d, 14)["source"], "vendor")
        self.assertEqual(route(d, 4)["ingredients"], [{"type": "Item", "id": 15, "count": 1}])
        self.assertEqual(route(d, 15)["source"], "forge")

    def test_another_recipe_is_named_but_not_walked(self):
        self.assertEqual([r["source"] for r in self.data["recipes"] if r["output"] == 2], ["craft", "forge"])
        self.assertEqual(self.data["items"]["17"], "Bloodstone")
        self.assertFalse(any(r["output"] == 17 for r in self.data["recipes"]))
        self.assertNotIn("Rare Rock", self.wiki.asked)

    def test_a_recipe_for_a_guild_is_left_out(self):
        self.assertFalse(any(r.get("recipe_id") == 9002 for r in self.data["recipes"]))
        self.assertTrue(any("recipe 9002" in p for p in self.found.problems))

    def test_two_stored_materials_of_one_name_are_told_apart_by_page(self):
        items = {**ITEMS, 19: "Ore"}
        data, found, _, wiki = run(targets=(1,), api=FakeApi(items=items, materials=(10, 11, 19)))
        self.assertIn("Ore", wiki.asked, "the name alone can't say which")
        self.assertTrue(any("no item page for 'Ore'" in p for p in found.problems), found.problems)

    def test_a_stored_material_is_a_leaf_and_never_read(self):
        self.assertNotIn("Ore", self.wiki.asked)
        self.assertFalse(any(r["output"] == 10 for r in self.data["recipes"]))
        self.assertEqual(self.data["stored"], [10, 11])
        self.assertIn("Mystic Clover", self.wiki.asked, "walked all the same: it is in EXPAND")

    def test_what_people_buy_from_one_another_is_a_leaf_too(self):
        with mock.patch.dict(build.LEAVES, {17: "Bloodstone", 99: "Not Here"}):
            data, _, _, wiki = run(targets=(17,))
        self.assertEqual(wiki.asked, [])
        self.assertFalse(any(r["output"] == 17 for r in data["recipes"]))
        self.assertIn(17, data["stored"])
        self.assertNotIn(99, data["stored"])
        self.assertTrue(gw2_forge.parse(json.loads(build.dump(data))).leaf(17))

    def test_a_container_is_followed_for_an_armory_item_only(self):
        self.assertEqual(route(self.data, 4)["source"], "container")
        self.assertFalse(any(r["output"] == 13 for r in self.data["recipes"]), "below a target, loot is a leaf")

    def test_another_items_box_on_the_page_is_not_this_ones(self):
        self.assertFalse(any(r["output"] == 6 for r in self.data["recipes"]))
        self.assertEqual(sum(r["output"] == 1 for r in self.data["recipes"]), 1)

    def test_an_item_it_cannot_place_is_listed_not_guessed(self):
        self.assertEqual(self.data["targets"], [1, 4, 5])
        self.assertEqual(list(self.data["unreached"]), ["5"])
        self.assertTrue(any("Mystery" in p for p in self.found.problems))

    def test_each_page_is_read_once(self):
        self.assertEqual(len(self.wiki.asked), len(set(self.wiki.asked)), self.wiki.asked)

    def test_names_are_asked_for_in_batches(self):
        self.assertLessEqual(sum(1 for p, _ in self.api.calls if p == "items"), 8, self.api.calls)

    def test_the_file_is_what_gw2_forge_reads(self):
        f = gw2_forge.parse(json.loads(build.dump(self.data)))
        self.assertEqual(f.route(1).source, "forge")
        self.assertEqual(f.retrieved.isoformat(), "2026-12-12")
        self.assertEqual(f.currencies[23], "Spirit Shard")
        self.assertEqual(self.data["about"]["licence"], "GFDL-1.3-only")

    def test_a_page_naming_no_item_leaves_its_recipe_out(self):
        data, found, _, _ = run(targets=(6,))
        self.assertFalse(any(r["output"] == 6 for r in data["recipes"]))
        self.assertEqual(list(data["unreached"]), ["6"])
        self.assertTrue(any("'Nowhere' has no item page" in p for p in found.problems), found.problems)

    def test_a_page_for_another_item_is_not_used(self):
        # Inscription (13) is reached by its id, from ArenaNet's recipe; the
        # page its name finds is another item's.
        pages = dict(PAGES, Inscription=page("Inscription", api_id=98, boxes=box(
            "Inscription", "Mystic Forge", [(1, "Ore")])))
        data, found, _, _ = run(targets=(1,), wiki=FakeWiki(pages))
        self.assertFalse(any(r["output"] in (13, 98) for r in data["recipes"]))
        self.assertIn("13", data["items"])
        self.assertTrue(any("Inscription (13): its page is item 98" in p for p in found.problems), found.problems)

    def test_a_page_naming_an_id_arenanet_doesnt_know_leaves_its_recipe_out(self):
        pages = dict(PAGES, Precursor=page("Precursor", api_id=99))
        data, found, _, _ = run(targets=(1,), wiki=FakeWiki(pages))
        self.assertEqual(list(data["unreached"]), ["1"], "its only recipe named the unknown item")
        self.assertTrue(any("'Precursor' is item 99, which ArenaNet doesn't know" in p for p in found.problems),
                        found.problems)

    def test_a_page_of_variants_gives_each_variant_its_own(self):
        data, found, _, wiki = run(targets=(7,), api=FakeApi(armory=(1, 7)))
        self.assertEqual(route(data, 7)["source"], "forge")
        self.assertEqual(route(data, 7)["ingredients"], [{"type": "Item", "id": 8, "count": 1},
                                                         {"type": "Item", "id": 9, "count": 1}])
        self.assertEqual([r["source"] for r in data["recipes"] if r["output"] == 7], ["forge"], "no other row's cost")
        self.assertEqual(route(data, 8)["ingredients"], [{"type": "Currency", "id": 23, "count": 3}])
        self.assertEqual(data["unreached"], {})
        self.assertEqual(wiki.asked.count("Hero's helm") + wiki.asked.count("Hero's Helm"), 1, wiki.asked)

    def test_a_box_heading_without_its_space_and_a_currency_the_wiki_names_its_own_way(self):
        pages = dict(PAGES, **{
            "Hero's Helm": PAGES["Hero's Helm"].replace("Hero's Helm (legendary)", "Hero's Helm(legendary)"),
            "Gift of War": page("Gift of War", api_id=9, acquisition=npc(cost((5, "Ascended Shard of Glory"))))})
        self.assertIn("Hero's Helm(legendary)", pages["Hero's Helm"])
        data, _, _, _ = run(targets=(7,), api=FakeApi(armory=(1, 7)), wiki=FakeWiki(pages))
        self.assertEqual(route(data, 7)["source"], "forge")
        self.assertEqual(route(data, 9)["ingredients"], [{"type": "Currency", "id": 33, "count": 5}])

    def test_a_variant_pages_title_names_no_one_item(self):
        # Something sold for "Hero's Helm" by title alone: which variant?
        pages = dict(PAGES, **{"Gift of War": page("Gift of War", api_id=9, acquisition=npc(cost((1, "Hero's Helm"))))})
        data, found, _, _ = run(targets=(7,), api=FakeApi(armory=(1, 7)), wiki=FakeWiki(pages))
        self.assertFalse(any(r["output"] == 9 for r in data["recipes"]))
        self.assertTrue(any("no item page for \"Hero's Helm\"" in p for p in found.problems), found.problems)

    def test_the_average_is_never_guaranteed_even_when_whole(self):
        pages = dict(PAGES, **{"Mystic Clover": page("Mystic Clover", api_id=11, boxes=box(
            "Mystic Clover Average", "Mystic Forge", [(1, "Ore")], out="1"))})
        data, _, _, _ = run(targets=(1,), wiki=FakeWiki(pages))
        self.assertEqual((route(data, 11)["count"], route(data, 11)["guaranteed"]), (1, False))

    def test_a_title_is_read_once_whatever_it_named(self):
        pages = dict(PAGES, **{"Lonely Gift": page("Lonely Gift", api_id=16, acquisition=npc(cost((1, "Mystery"))))})
        _, _, _, wiki = run(targets=(5, 6), wiki=FakeWiki(pages))
        self.assertEqual(wiki.asked.count("Mystery"), 1, wiki.asked)

    def test_a_fractional_result_is_not_guaranteed(self):
        pages = dict(PAGES, Anchor=page("Anchor", api_id=15, boxes=box("Anchor", "Mystic Forge", [(1, "Gift of Test")],
                                                                        out="2.5")))
        data, _, _, _ = run(targets=(4,), wiki=FakeWiki(pages))
        self.assertEqual((route(data, 15)["count"], route(data, 15)["guaranteed"]), (2.5, False))

    def test_too_many_pages_stop_it(self):
        with self.assertRaises(build.BuildError):
            with mock.patch.dict(build.EXPAND, {11: "Mystic Clover"}):
                build.walk(FakeApi(), FakeWiki(), [1], max_pages=2, say=lambda *a: None)


class TestUpdating(unittest.TestCase):
    def test_a_new_legendary_reads_only_what_the_file_lacks(self):
        first, _, _, _ = run(targets=(1, 4, 5))
        known = json.loads(build.dump(first))
        pages = dict(PAGES, **{"Second Legendary": page("Second Legendary", api_id=6, boxes=box(
            "Second Legendary", "Mystic Forge", [(1, "Gift of Test"), (1, "Lonely Gift")]))})
        data, _, _, wiki = run(targets=(6,), known=known, wiki=FakeWiki(pages))
        # Gift of Test's page is read for its id (titles can share a name),
        # but nothing below it, which the file has.
        self.assertEqual(wiki.asked, ["Second Legendary", "Gift of Test", "Lonely Gift"])
        self.assertEqual(data["targets"], [1, 4, 5, 6])
        self.assertEqual(route(data, 6)["ingredients"], [{"type": "Item", "id": 3, "count": 1},
                                                         {"type": "Item", "id": 16, "count": 1}])
        for item in (1, 2, 3, 4, 11, 14, 15):
            self.assertEqual(route(data, item), route(first, item), item)
        self.assertEqual(list(data["unreached"]), ["5"])

    def test_an_item_the_file_only_named_is_walked_when_a_new_tree_needs_it(self):
        first, _, _, _ = run(targets=(1,))
        known = json.loads(build.dump(first))
        self.assertIn("17", known["items"], "named, as an ingredient of Precursor's other recipe")
        pages = dict(PAGES, **{"Second Legendary": page("Second Legendary", api_id=6, boxes=box(
            "Second Legendary", "Mystic Forge", [(1, "Bloodstone")]))})
        data, _, _, wiki = run(targets=(6,), known=known, wiki=FakeWiki(pages))
        self.assertEqual(route(data, 17)["source"], "vendor")
        self.assertIn("Rare Rock", wiki.asked)


class TestFinishing(unittest.TestCase):
    def found(self, recipes, items=(1, 2, 3)):
        f = build.Found()
        f.items = {i: ITEMS[i] for i in items}
        f.recipes = recipes
        return f

    def test_crafting_is_the_route_before_the_forge_and_duplicates_go(self):
        f = self.found([
            {"output": 2, "source": "forge", "count": 1, "ingredients": [{"type": "Item", "id": 3, "count": 1}]},
            {"output": 2, "source": "craft", "count": 1, "ingredients": [{"type": "Item", "id": 3, "count": 1}],
             "recipe_id": 9001, "disciplines": ["Weaponsmith"], "rating": 500, "flags": []},
            {"output": 2, "source": "forge", "count": 1, "ingredients": [{"type": "Item", "id": 3, "count": 1}]},
        ])
        data = build.finish(FakeApi(), f, [1], [], retrieved="2026-12-12")
        self.assertEqual([(r["source"], r["route"]) for r in data["recipes"]], [("craft", True), ("forge", False)])

    def test_a_recipe_that_makes_itself_or_takes_five_in_the_forge_goes(self):
        f = self.found([
            {"output": 2, "source": "forge", "count": 1, "ingredients": [{"type": "Item", "id": 2, "count": 1}]},
            {"output": 3, "source": "forge", "count": 1, "ingredients": [
                {"type": "Item", "id": i, "count": 1} for i in (1, 2, 10, 11, 13)]},
        ], items=(1, 2, 3, 10, 11, 13))
        data = build.finish(FakeApi(), f, [1], [], retrieved="2026-12-12")
        self.assertEqual(data["recipes"], [])
        self.assertEqual(len(f.problems), 2)

    def test_an_id_arenanet_doesnt_know_writes_nothing(self):
        f = self.found([{"output": 2, "source": "forge", "count": 1,
                         "ingredients": [{"type": "Item", "id": 777, "count": 1}]}])
        with self.assertRaises(build.BuildError):
            build.finish(FakeApi(), f, [1], [], retrieved="2026-12-12")
        f = self.found([{"output": 2, "source": "vendor", "count": 1,
                         "ingredients": [{"type": "Currency", "id": 999, "count": 1}]}])
        with self.assertRaises(build.BuildError):
            build.finish(FakeApi(), f, [1], [], retrieved="2026-12-12")

    def test_arenanets_names_win(self):
        f = self.found([])
        f.items = {1: "an old name"}
        data = build.finish(FakeApi(), f, [1], [1], retrieved="2026-12-12")
        self.assertEqual(data["items"], {"1": "Legendary"})

    def test_the_dump_is_one_recipe_to_a_line(self):
        data, _, _, _ = run()
        text = build.dump(data)
        self.assertEqual(json.loads(text), data)
        lines = [ln for ln in text.splitlines() if ln.startswith('  {"count"')]
        self.assertEqual(len(lines), len(data["recipes"]))


class TestTheCommand(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def main(self, *argv, api=None, wiki=None):
        api, wiki = api or FakeApi(), wiki or FakeWiki()
        argv = (*argv, "--cache", str(self.tmp / "pages"))
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(build, "Api", lambda *a, **k: api), \
                mock.patch.object(build, "Wiki", lambda *a, **k: wiki), \
                mock.patch.dict(build.EXPAND, {11: "Mystic Clover"}), redirect_stdout(out), redirect_stderr(err):
            code = build.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_it_writes_the_file_and_says_what_it_could_not_place(self):
        target = self.tmp / "gw2_data" / "forge.json"
        code, out, _ = self.main("--only", "1,5", "--out", str(target))
        self.assertEqual(code, 0)
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(data["targets"], [1, 5])
        self.assertIn("not reached: Mystery (5)", out)
        # Run again: only what it couldn't place is tried again.
        wiki = FakeWiki()
        code, out, _ = self.main("--only", "1,5", "--out", str(target), wiki=wiki)
        self.assertEqual((code, wiki.asked), (0, ["Mystery"]))
        self.assertIn("1 armory item(s) the file lacks or couldn't place", out)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["targets"], [1, 5])

    def test_a_run_that_reads_nothing_keeps_the_files_date(self):
        target = self.tmp / "gw2_forge.json"
        self.main("--only", "1", "--out", str(target))
        data = json.loads(target.read_text(encoding="utf-8"))
        data["about"]["retrieved"] = "2020-01-02"
        target.write_text(json.dumps(data), encoding="utf-8")
        wiki = FakeWiki()
        self.assertEqual(self.main("--only", "1", "--out", str(target), wiki=wiki)[0], 0)
        self.assertEqual(wiki.asked, [])
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["about"]["retrieved"], "2020-01-02")

    def test_refresh_with_only_merges_into_the_file(self):
        target = self.tmp / "gw2_forge.json"
        self.main("--only", "1,4", "--out", str(target))
        wiki = FakeWiki()
        code, _, _ = self.main("--refresh", "--only", "1", "--out", str(target), wiki=wiki)
        self.assertEqual(code, 0)
        self.assertIn("Legendary", wiki.asked, "read again")
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(data["targets"], [1, 4])
        self.assertEqual(route(data, 4)["source"], "container", "Ancora's tree kept")

    def test_a_file_the_loader_would_refuse_is_not_written(self):
        data, _, _, _ = run()
        build.check(data)
        data["recipes"][0]["route"] = False
        with self.assertRaises(build.BuildError):
            build.check(data)
        target = self.tmp / "gw2_forge.json"
        with mock.patch.object(build, "check", side_effect=build.BuildError("gw2_forge.py would refuse it")):
            code, _, err = self.main("--only", "1", "--out", str(target))
        self.assertEqual(code, 1)
        self.assertIn("Nothing was written", err)
        self.assertFalse(target.exists())

    def test_an_item_outside_the_armory_is_refused(self):
        code, _, err = self.main("--only", "2", "--out", "unused.json")
        self.assertEqual(code, 2)
        self.assertIn("Not in the legendary armory: [2]", err)

    def test_a_failed_run_writes_nothing(self):
        target = self.tmp / "gw2_forge.json"
        code, _, err = self.main("--only", "1", "--out", str(target), "--max-pages", "1")
        self.assertEqual(code, 1)
        self.assertIn("Nothing was written", err)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
