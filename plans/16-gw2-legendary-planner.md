# 16. Guild Wars 2: how far you are from a legendary

[← back to index](README.md) · [decisions](DECISIONS.md) · builds on [15. Guild Wars 2](15-guild-wars-2.md)

_Planned 12 December 2026. L1–L5 were built on the 12th and 13th, and question 1 was settled: the script reads the wiki's article pages, which its robots.txt allows. What follows is as it was planned._

**How it was made.** One session, kept lean at the owner's request: the GW2 code on master (`28e2fb0`) read by hand, ArenaNet's public API probed without a key, and the GW2 Wiki's own API asked one question. **A second pass the same day**, at the owner's request: four researchers looked at where Mystic Forge recipes can come from and on what terms, how each legendary is made today, the API's account shapes, and the trackers that exist; the findings that change the design were checked against the public API by hand (§ Second pass). Nothing here has run with a key, and the second pass found that none is needed before building (§ L0).

> **Read this first.**
> 1. **ArenaNet's API has no Mystic Forge recipes.** Most legendaries, the gifts and the clovers are made there, so a planner built on `/v2/recipes` alone would stop at the first gift. The whole plan turns on where those recipes come from (question 1).
> 2. **Most of the work exists already.** `/gw2 find` counts an item across the bank, material storage, shared slots, characters and the legendary armory (`gw2_tools.py:1120-1163`); the item index turns names into ids; the gate, the scopes and the answer budget are plan 15's. The planner is a recipe tree on top of that count.
> 3. **No key, no planner**, as with every GW2 tool: it is gated, private and opt-in exactly like plan 15's.
> 4. **The second pass changed the design** (§ Second pass). The wiki's robots.txt disallows its API to every client, so question 1 is back with the owner. Clovers and the time-gated ascended materials have material-storage slots, so the leaf rule gets a list of exceptions. Demand is summed before it is rounded, armory copies are never ingredients, a failed batch is named rather than undercounted, and sets are listed by id.

## Goal

Ask Fritz "how far am I from Astralaria?" or "what's left for heavy Perfected Envoy armor?" and get, for that person's account:
- what they already have (the legendary itself, its precursor, gifts and parts made);
- what is still to make, and from what;
- the materials and currencies still short, after what they hold;
- the collections and achievements still open on the way, with the steps left;
- roughly what the tradeable shortfall would cost on the trading post.

## What was verified (12 December 2026, public API, no key)

**The legendary armory.** `/v2/legendaryarmory?ids=all` lists 206 items as `{id, max_count}`. It is the authoritative list of what counts as legendary gear, and Fritz already fetches it once a day (`gw2_tools.py:1049-1065`).

**Names are not unique.** The item index finds several ids for one name, and only one is the legendary:
- Triumphant Hero's Warhelm: 6617, 81330, 84176.
- Ardent Glorious Plate Helm: 67145, 83921.
- Astralaria: 76158, 95101. Twilight: 30704, 95129. Legendary Insight: 77302, 98327.

So a target is resolved by name **and** membership of the legendary armory, never by name alone. (The second pass found two names that cover three armory pieces each, one per weight class: Selachimorpha and Eikasia, Mists-Grasper. For those, the weight class decides.)

**Which parts have an API recipe.** `/v2/recipes/search?output=<id>`:
- *Has one:* Obsidian Heavy Helmet (recipe 14079, Armorsmith 500: Arcanum of Astral Thought, Gift of Expertise, Gift of Stormy Skies, Gift of Magical Prosperity). The Mechanism, a Gen 2 precursor stage (recipe 10155, Weaponsmith 500: Essence of Time and Space, Spirit of The Apparatus, Balanced Counterweight, Engraver's Tools).
- *Has none:* Perfected Envoy Helmet, Triumphant Hero's Warhelm, Ardent Glorious Plate Helm, Astralaria, Twilight, Aurora, Gift of Mastery, Gift of Fortune, Mystic Clover, Gift of Prowess, Gift of Battle. These come from the Mystic Forge, a vendor or a reward track.

**Achievements.** 366 categories. The legendary ones:

| Category | Name | Achievements |
|---|---|---|
| 114 | Legendary Weapons | 113 |
| 118 | Legendary Backpacks | 9 |
| 125 | Legendary Armor | 23 |
| 173 | Legendary Trinkets | 35 |
| 316 | The Legendary Facets of Aurene | 20 |
| 441 | Legendary Spear: Klobjarne Geirr | 5 |
| 453 | Legendary Backpack: Orrax Manifested | 5 |

An achievement names its reward items and its steps. For example, 2180 "Rodgort I: The Experimental Torch": `tiers [{count 11}]`, `rewards [{type Item, id 72201}]`, and 11 `bits` of `{type Item, id, text}`, where the text says where each item comes from. So "which collection leads to this part" is a lookup from reward item to achievement, and "what is left in it" is the bits the account has not done.

**The wiki.** The GW2 Wiki refused a fetch tool's page requests (HTTP 403), as plan 15 also saw. Its own API (`api.php`) did answer a scripted request that sent a user agent (HTTP 200, JSON):
- Items carry `Has_game_id`, ArenaNet's item id.
- Recipes are semantic subobjects with `Requires_discipline` and `Requires_rating`.
- The ingredient property names, and the wiki's content licence, are not yet confirmed (§ L0).

**The item index** holds `id, name, folded, tradeable` (`gw2_items.py:88-105`): no rarity, type or weight class. The planner asks `/v2/items` for those, only for the items in a tree.

## Second pass (12 December 2026)

### Where Mystic Forge recipes can come from

| Source | Terms | May the repo keep a copy? | State |
|---|---|---|---|
| GW2 Wiki (Semantic MediaWiki) | Contributors' text GFDL 1.3; content from the game stays ArenaNet's | Yes, as a GFDL file kept apart from the code, with the licence text and credit | Complete (about 2,570 forge recipes) and current; its robots.txt disallows `/api.php` |
| gw2efficiency's recipe data (`custom-recipes`) | GPL-3.0 | Not without making the file GPL | Its libraries were unpublished from npm in September 2026; the repositories are gone |
| gw2profits.com's forge JSON | None found | No | The domain no longer resolves |
| gw2treasures.com's API | Copies for private, non-commercial use; distribution needs written consent | Only with consent | Needs a registered key; behind a Cloudflare challenge |
| Blish HUD's *Mystic Crafting* | Closed source, no licence | No | — |
| gw2-visualizer (GitHub) | Its data is GFDL 1.3, built from the wiki, with the licence committed | A precedent, not a separate source | Refreshed weekly by its CI |

**The wiki's terms.** Its Copyrights page licenses contributors' content under GFDL 1.3, and says content taken from the game stays ArenaNet's and is not under the GFDL. It has no policy page for reading its API (`GW2W:Bots` covers editing bots), and its robots.txt says `Disallow: /api.php` (and `/index.php`) for every user agent. Large queries time out (a 500-row query got a 503 after 15 seconds); a query for a handful of outputs answers in about 2. The research for this pass itself queried `api.php` at about one request a second, before the robots.txt line came to light.

**ArenaNet's Content Terms of Use** (updated 28 October 2025) allow non-commercial fan tools to use game content and the API, require ArenaNet's copyright and trademark notice, and forbid providing the APIs themselves to others. Committing recipe facts is not that, on a plain reading (not a legal opinion).

**The wiki's data model**, confirmed. Each recipe is a subobject (`Page#recipeN`, `Has context=Recipe`) with:
- `Has recipe source`: `Mystic forge`, `Recipe sheet`, `Automatic`, `Discovery` or `Guild upgrade`;
- `Has output game id` and `Has output quantity`;
- `Has ingredient with id`, a record of `Has ingredient index`, `Has ingredient quantity`, `Has ingredient name` and `Has ingredient id`.

Pages carry `Has game id`. One query by output ids, OR-batched (`[[Has context::Recipe]][[Has output game id::19626||30704||…]]`), returned Gift of Fortune (77 Mystic Clover 19675, 250 Glob of Ectoplasm 19721, Gift of Magic 19673, Gift of Might 19672) and Twilight (Dusk 29185, Gift of Twilight 19648, Gift of Mastery 19674, Gift of Fortune 19626), each id checked at `/v2/items`. In a sample, about one ingredient in six had no id (subobjects made by other templates), so a name is resolved through `Has game id` and checked. Vendor sales are stored apart (`Sells item`, `Has item cost` with `Has item currency` and `Has item value`), as are container contents (`Contains item`).

### How the legendaries are made

The armory lists 189 weapons and armor pieces. 18 (Obsidian) have an API recipe, 163 a Mystic Forge recipe on the wiki, and 8 neither: the two Ancora weapons and the three Selachimorpha and three Eikasia pieces, which come out of containers, vendors or achievements.

| Family | The last step | Gifts | Precursor |
|---|---|---|---|
| Gen 1 (19, with the Gen 1 spear) | Forge: precursor, weapon gift, Gift of Mastery, Gift of Fortune | Mastery: Bloodstone Shard, 250 Obsidian Shards, Gift of Exploration, Gift of Battle. Fortune: 77 clovers, 250 ectoplasm, Gift of Magic, Gift of Might | Tradeable, or three collections and Weaponsmith crafts linked by salvage |
| Gen 2 (16) | Forge: precursor, weapon gift, Gift of Maguuma Mastery, Mystic Tribute | 12 of the 16 also take Gift of Desert Mastery for Maguuma | Collections and a 500 craft (the first four); tiers from a vendor (the rest) |
| Gen 3, Aurene's (16) | Forge: precursor, weapon gift, Gift of Jade Mastery, Draconic Tribute (38 clovers) | Gift of Research takes 250 Hydrocatalytic Reagent in **two** slots | Artificer 500, its recipe from a vendor |
| Janthir Wilds' spear | Forge: precursor and three gifts | | Forge, four alternative recipes |
| Visions of Eternity | Ancora: the forge makes a **container** (Aetheric Anchor) that gives Pax and Bellum. Wages of Stars: forge, its gifts vendor bundles | | |
| Perfected Envoy (raids, 18) | Forge: the Refined piece (API, 500) and Prosperity, Prowess, Dedication | Prowess is bought, with 25 Legendary Insight (wallet currency 70) among its costs | The Envoy collections |
| Triumphant Hero's (WvW, 36) and the PvP sets (54) | Forge: the ascended piece of the same name and three gifts | Skirmish Claim Tickets, Badges of Honor, League Tickets, Shards of Glory | Ascended |
| Obsidian (open world, 18) | API recipe, 500, `LearnedFromItem` | The Arcanum is bought, behind an achievement | none |

**Tree sizes**, in distinct items, with stored materials as leaves: Twilight 45, Astralaria 84, Aurene's Insight 91, Klobjarne Geirr 101, a Perfected Envoy helm 61, an Obsidian helm 47. Depth 3 to 6. Vendor bundles add 3 to 10 nodes, mostly currencies.

**Random results.** A clover combine succeeds about 31% of the time, and the wiki keeps a hidden "Mystic Clover Average" recipe at 0.31 a combine. Fixed-cost clovers are sold too (Miyani and the Mystic Forge Attendant, ten a week; the Wizard's Vault, by season).

### The account, without a key

The shapes are documented (the wiki's API pages and ArenaNet's own spec, `arenanet/api-cdi`), so **L0 needs no keyed run**:
- `/v2/account/achievements` lists only achievements with progress: `{id, done, current?, max?, bits?, repeated?, unlocked?}`. `bits` are indices into the achievement's own `bits`, and a done one drops them. `?ids=` asks for the legendary ones alone; since May 2025 the full list includes daily, weekly and monthly ones too.
- `/v2/account/legendaryarmory` is `[{id, count}]`, the armory's unlocks only. A bound legendary moves into the armory and **can't be used as an ingredient any more**; an unbound one stays in the bags or the bank.
- The legendary categories (114, 118, 125, 173, 316, 441, 453) hold 210 achievements. 88 name no reward, and a collection's reward is often a chest or a recipe box, so "which collection gives this part" can't be a reward lookup alone.
- `/v2/recipes`, at the pinned schema, has typed ingredients (`Item`, `Currency`, `GuildUpgrade`). Most recipes in these trees are `LearnedFromItem`: crafting one needs it learned (`/v2/account/recipes`, the `unlocks` scope).

### Faults to design around

- **Random 404s.** Since September 2025, valid requests sometimes answer 404 (ArenaNet's API issue 141, open). `gw2_client.get_many` skips a whole batch that answers 404 (`gw2_client.py:299`), so a planner built on it would undercount without a word.
- **`/v2/build` stalled** for months, until April 2025, so a cache keyed on the build alone can go stale. The item index already lists again after a day as well.
- **The per-IP bucket** is 300 requests, refilled at 5 a second; Fritz keeps to 250 and 4.
- **The API can't see** map completion (Gift of Exploration and the map gifts), reward-track progress or the guild bank.

### What the existing trackers teach

gw2efficiency's crafting libraries (MIT, now unpublished) keep one recipe per item, net held items from one shared pool walked depth first, round up to a recipe's output at each node, and let a held intermediate cut its branch. Their bug tracker shows where that goes wrong: legendary armory copies counted as ingredients, a second Gen 2 craft counted from a reward already used, and a bulk material over-counted because each node rounds on its own. The other trackers (CraftyLegend, two 2026 GitHub planners, gw2-visualizer) take their forge recipes from the wiki, and one notes that the wiki blocks GitHub's servers.

## Design

### Where the recipes come from

Two places, for each item in a tree:

1. **ArenaNet's crafting recipes** (`/v2/recipes/search`, `/v2/recipes`). *As built (L1):* the build script asks for them as it walks and stores them in the data file, with their recipe ids, so a tree needs no recipe requests at runtime. L2 may still ask ArenaNet for a recipe the file lacks.
2. **A data file in the repo, `gw2_data/forge.json`**, built by a script a person runs (`scripts/build_gw2_forge.py`). It holds, for the items reachable from the armory:
   - the **Mystic Forge recipes**;
   - the **vendor bundles** (an item bought for items and currencies);
   - the **container edges** (a forge result or a reward that is a container, and what it gives);
   - the **other ways to get an item**, as named leaves: an achievement, a reward track, map completion, salvage;
   - the **sets** (each set's pieces by id and weight class) and the **achievement links** (§ Collections);
   - the stored materials to **expand** (§ Where a tree stops).

   Each recipe has typed ingredients (`Item` or `Currency`; one that appears in two slots is summed, never keyed over), an output count, and its source. A random result has `guaranteed: false` and its expected count. Where an item has more than one recipe, the file marks the one the planner follows (the wiki's first, unless set by hand) and keeps the others, so an answer can say "or Gift of Desert Mastery". The script checks every id at ArenaNet's `/v2/items`, lists any armory item it could not reach, and records the source, its licence and the date. *As built (L1):* the data comes from the wiki's article pages, which its robots.txt allows (question 1, settled). The sets, the achievement links and the named leaves (achievements, reward tracks) are not in L1's file; L3 and L4 add them.

**Fritz never contacts the wiki.** That keeps plan 15's "no wiki scraper" rule: the script is a developer's tool, like `merge_identity.py`, not something Fritz runs. Anything neither place covers is a leaf the answer names as "get it some other way". It is never guessed.

**The file's licence.** Built from the wiki, it is GFDL 1.3, kept apart from the code: `gw2_data/forge.json` beside `gw2_data/LICENSE` (the GFDL's text), crediting the Guild Wars 2 Wiki's contributors with the source and the date, and carrying ArenaNet's notice.

**Where a tree stops.** An item with a place in material storage (`/v2/materials`, public, cached daily) is a leaf: Fritz counts it and never expands it, **unless the data file lists it to expand**: Mystic Clover, and the time-gated ascended materials (Deldrimor Steel Ingot, Spiritwood Plank, Elonian Leather Square, Bolt of Damask). The rule still keeps out the promotion recipes, which use a higher tier to make more of it, and the runestones' vendor loop. A salvage edge, or a container a collection gives, is not followed: that item is a leaf the answer names with where it comes from (a Gen 1 precursor's collections, for one). A target that comes out of a container (Ancora, Selachimorpha) starts from the container. A recipe that leads back into its own branch is cut there, and a depth limit (10) stops anything else.

**Random results.** The data file carries the expected count (0.31 clovers a combine). The answer says "about", and names the fixed-cost clovers.

### Counting what is held

`_find`'s tally (`gw2_tools.py:1120-1163`) is split into a shared holdings reader that returns item → count and the wallet, and lists **what went unread**: a missing permission, or a batch the API failed. A batch that answers 404 is reported, not skipped: `get_many` gets a variant that says which ids it could not read. `/gw2 find` and the planner both use it.

**Netting, by level, not depth first.** With its cycles cut, a tree is a graph in which each item can be taken after everything that needs it. For each item in that order:
- its demand is the sum of what everything that needs it asks for;
- it takes what the pool holds, up to that demand;
- what is left, divided by its recipe's output and rounded up once, is how many to make;
- that many crafts' ingredients are added to the demand of the items below.

So a material wanted in two branches is rounded once, not twice; a held gift or precursor cuts its branch; and an armor set's six trees share one pool with no extra work.

**The legendary armory** says only whether the target itself is held ("owned", or "1 of 2" for a ring). Its copies are never ingredients: Eternity is made from a Sunrise and a Twilight in the bags, not in the armory.

**Currencies** are netted from `/v2/account/wallet`. Legendary Insight is counted as wallet currency 70 plus its two old items.

**Recipes still to learn.** Where the key has `unlocks`, an API recipe on the route that the account has not learned is a step left.

The answer then lists:
- what is held;
- what is still to make, and in what order;
- each material and currency still short;
- what was not searched because a permission is missing, or because a batch failed;
- what the API can't see (map completion, reward tracks, the guild bank), named where the tree needs it.

It uses the answer budget and cut rules plan 15's answers use (`_fitted`).

### Collections and achievements

A small public index of the achievements in the legendary categories (210), refreshed per game build. Which achievements belong to which item in a tree comes from the data file, where the build script links them three ways: an achievement's reward item; the contents of a reward that is a chest or a recipe box; and a list kept by hand for those that name no reward (the owner achievements, Aurene's facets).

**Two ledgers.** Items come only from holdings, and steps only from achievement progress. A collection that is done says so, but its reward counts as held only if it is held: it may have gone into an earlier craft.

Progress comes from `/v2/account/achievements?ids=`, for the achievements in the tree alone: steps done out of `max`, and the step texts left, capped.

### Armor sets

"Heavy Perfected Envoy" means six pieces. Matching names is not enough: WvW and PvP have two or three skins for each slot, ascended and legendary pieces share names, Obsidian puts the weight in the name, and two names cover a piece of each weight. So the data file lists each set's pieces by id and weight class, and a set is resolved from that list. Six trees share one pool, so a material counts once across the set. The answer leads with the set's total and then each piece's state. A missing weight class is asked for, never assumed, and so is the weight of a single piece whose name covers more than one.

### Cost

For the tradeable shortfall, the trading post's buy prices (the existing prices code, `gw2_tools.py:910-950`), summed, and labelled as an estimate that leaves out account-bound items.

### Surfaces and the gate

- One agent tool, `gw2_legendary`, with strict arguments: `name`, and `weight` (light, medium or heavy) for armor, and for a piece whose name covers more than one weight.
- A `/gw2 legendary` Discord subcommand, private by default like the other data commands.
- The desk and the web chat get the tool where plan 15's gate already gives them GW2 tools. Nothing new is exposed.

**Permissions.** It works with `inventories` alone, as `/gw2 find` does. It reads `wallet`, `progression` and `unlocks` when the key has them, and names what it could not read when it lacks one. No new scope is asked for at registration.

## The PR sequence

Each slice gets tests, mutants and a lean review, then a commit and a stop for review (the plan 15 workflow).

### L0: one decision, no code.

The experiments are done (§ Second pass):
1. *The wiki's property names, a query, its licence:* answered. What remains is question 1, where the forge data may come from now that robots.txt disallows the wiki's API.
2. *A keyed run:* not needed; the shapes are documented. Four details only a key shows are handled in code and checked once in L3's live session: whether `bits` is empty or missing when nothing is done; how `?ids=` answers for achievements with no progress; whether a repeatable's bits reset; and the step order ArenaNet's API issue 137 questions.
3. *Tree sizes:* 45 to 101 items, depth 3 to 6. A question with nothing cached costs about 20 to 30 requests (item details in one or two batches, a recipe search for each crafted item not yet cached, prices, achievements, and `/gw2 find`'s reads), well inside the bucket.

### L1: the forge data (M). No visible change.

- `scripts/build_gw2_forge.py`: a person runs it, from the source question 1 settles. From the wiki, it walks the trees a level at a time: one query per level, by output ids in OR batches of 20 to 50, two seconds apart, with `maxlag`, backing off on a 503 or a Retry-After. It keeps only what is reachable from the armory, resolves names without ids through `Has game id`, checks every id at ArenaNet, lists any armory item it could not reach, and writes the data with its source, licence and date.
- `gw2_data/forge.json` and `gw2_data/LICENSE`, committed. (Not `data/`: that is the running bot's own folder, gitignored and mounted over by docker-compose and Kubernetes.)
- `gw2_forge.py`, the loader: typed ingredients summed by id, at most four in a forge recipe, whole ids, no recipe that makes itself, one marked route per item; a broken file refused as a whole.
- Tests on a small fixture.

If question 1 waits on the wiki's administrators, L2 is built first, against a hand-written fixture, and goes live with L1.

**As built (12 December 2026).** Question 1 was settled the other way (§ Open questions): the script reads only the wiki's article pages (`/wiki/<Title>`), which robots.txt allows, never `api.php` or `index.php`.
- `scripts/build_gw2_forge.py` is a standalone developer's tool: the standard library and Beautiful Soup, no project imports, and never a key. It reads one page every 4 seconds and one ArenaNet request a second, with a generic user agent. It backs off on a 429 or a 5xx (Retry-After, else 30 seconds doubling, never more than 5 minutes), gives up after four tries, and stops on any other refusal. ArenaNet's stray 404s are asked again, then stop the run, rather than being taken as "no recipe". It stops past 3,000 pages. It keeps each page it read for a week, in a folder outside the repo, so an interrupted run picks up where it stopped and a later update reads what is current.
- **The walk.** From each armory item, it walks only each item's route: ArenaNet's crafting recipe, else the page's first Mystic Forge box for that item, else the first vendor cost, else a container that always gives it. The other recipes are kept and their ingredients named, but not walked. A stored material is a leaf without a page read, unless it is on the expand list. Each page has to name the item it was read for (the infobox's item id or chat link, never a skill's), or nothing on it is used: titles can share a name. WvW and PvP armor shares one page across its exotic, ascended and legendary variants. Their ids come from the page's variants table, the legendary's forge box is the one headed "(legendary)", and only the vendor rows of that variant count. A greyed-out vendor ("currently unavailable") is no route, so Gift of Battle is a leaf. "10 for 1 Spirit Shard" is a bundle of ten. Clovers use the wiki's own average box (0.31 a combine), marked not guaranteed.
- **The file.** Every id is checked at ArenaNet, which also names the items. A recipe that makes itself, a forge recipe of more than four ingredients, or an ingredient with no item page is dropped and named. Crafting comes first as the route, then the forge, a vendor, a container. The file lists each armory item it covers, and those it could not place with why. One recipe to a line, so an update reads as a diff.
- **Updating it.** Run again when a legendary lands. Only the armory items the file lacks, or couldn't place, are walked. An item the file only named is walked when a new tree needs it, and what the file has recipes for is kept as it is. `--refresh` reads everything again into a new file; with `--only`, those trees are read again and merged in. Every file goes through the loader's own checks before it is written.
- `gw2_forge.py` checks the file and refuses it whole, as planned. It is not yet imported at boot, so it joins `scripts/check_imports.py`'s list in L2.
- Not in L1's file: sets, achievement links and named leaves (L3, L4).

### L2: trees and holdings (M). The tool and `/gw2 legendary` go live, for weapons and single armor pieces.

- Target resolution: the index, intersected with the legendary armory, and the weight class where a name covers more than one.
- The `gw2_recipes` cache, the leaf rule and its exceptions, container targets, the tree with its cycle cut and depth limit, and the netting by level.
- `_find`'s tally split into the shared holdings reader, with `get_many`'s variant that reports a failed batch.
- The armory as ownership only; the wallet; recipes still to learn.
- The answer's layout and budget.

**As built (13 December 2026).**
- `gw2_legendary.py` is the planner, with no requests of its own: the name, the tree and the netting. `gw2_tools` reads the account and says the answer.
- **The name** is matched against the data file's own targets, not the item index: the whole name first, else every word typed inside one, ignoring case, accents and apostrophes. A name several legendaries share is listed back. One the file couldn't place (Selachimorpha, Eikasia) is said so. A name the file lacks is checked against the index and the live legendary armory, so a legendary newer than the data is named as such, with the script that brings it up to date. All of this happens before the key is claimed, so a name it can't plan sends nothing.
- **No `weight` argument yet.** The only names that cover several pieces are Selachimorpha and Eikasia, and neither is in the data's trees, so the weight waits for L4's sets.
- **No recipe requests, no `gw2_recipes` cache.** L1's file holds ArenaNet's crafting recipes with their ids and flags, so the tree is built from the file alone.
- **The tree** follows each item's route. Where routes loop (the WvW emblems, the Grandmaster Mark boxes and shards), the item the loop comes back to is a leaf, so the one first needed is the one to get, and the answer names the other half of the trade ("or buy with Box of Grandmaster Marks"). The data's deepest tree is 7 levels and the largest 168 items.
- **Netting** is by level, as designed. A count is rounded up once, forgiving float error (31 clovers at 0.31 is 100 goes, not 101). Everything below a random result is marked "about".
- **Holdings.** `_find`'s reads became `_Reads` and `_holdings`, which `/gw2 find` and the planner share. A legendary armory copy, or anything slotted into gear, is never an ingredient, and the answer names any it left out. Legendary Insight's two old items count as its wallet currency. The wallet is read only when the tree costs a currency, and known recipes only when one still to make has to be learned. An answer ArenaNet gives that isn't a list is named as not read, never taken as "none".
- **The armory** says whether the target is owned, and how many it holds (`/v2/legendaryarmory`'s `max_count`, public, cached a day beside the list `/gw2 find` already kept): one ring of two plans the second.
- **`get_many`'s variant isn't needed yet.** Every read here is a single request, each named when it fails. L4's prices are where a batch could fail part way.
- **The answer:** held parts; currencies still to get (headed differently when the wallet wasn't read); items still to get (marked when no recipe is known); what is still to make, first to last, each recipe not yet learned marked on its line; then copies not counted, what was not searched, and the data's date and credit. It has a budget of its own, 8,000 characters (the rest of plan 15's tools keep 3,000), sent to Discord in several messages: the short lists come first, and a longer answer leaves out steps from the middle of the list to make, saying how many, so the next step and the Mystic Forge of each piece still to make stay; never a shortfall or a note. (Planned from nothing, 35 of the 198 legendaries ran past 3,000, the longest to about 5,300; with every recipe unlearned and the longest price line, about 6,000, and a six-piece set up to about 4,400.) (The review found a separate "recipes to learn" line could run to 850 characters and push whole sections out.)
- **`/gw2 legendary`** takes an item name, with autocomplete from the file's placed targets. It is private by default like the other data commands.

### L3: collections and achievements (S–M).

- The legendary achievements index (public), linked to items through the data file.
- Progress from the account, attached to the tree, with the steps left; the two ledgers.

**As built (13 December 2026).** One keyless probe of the seven categories (210 achievements, with the owner's OK) changed the linking:
- **No links in the data file.** Only 16 of the 112 items the collections reward are in it, and only 10 of 198 trees reach one: a precursor collection rewards a stage the tree never names (Twilight I gives The Experimental Nightsword, salvaged into Essence of Gloom). So the links are made at answer time, with no list kept by hand. A collection goes to the part the first of three rules gives:
  1. its reward is in the tree: that part (Astralaria IV to Gift of the Cosmos, the Bearkin memories to Klobjarne Geirr's gifts, Aurora's and Vision's and Coalescence's gifts);
  2. a sub-collection, whose reward is a step of another collection, goes wherever that one goes (Chuka and Champawat IV's Baby Book, Secluded Tour and Tiger Training Guide to Gift of Family; Aurora's map masteries to Gift of Valor);
  3. one named in the target's series, "Twilight II: The Perfected Nightsword", goes to the part a title in the series names (Twilight III: Dusk, so Dusk), else to the target (Klobjarne Geirr: Journey of the Claw). Each of the 25 series that names a part names the precursor this way (24 weapons and the Ad Infinitum backpack).
  - Together they reach 30 of the 198 trees: the Gen 1 and Gen 2 weapons, Klobjarne Geirr, three trinkets and Orrax Manifested. Not yet: Aurene's facets (named after no legendary), the Envoy and Obsidian armor collections (rewards are chests and recipe sheets), collections that reward nothing and match no series ("Legendary Weapon: Klobjarne Geirr Gifts", Orrax's "Unknown Nightmares" gifts, Vision's "Visions of…"), and the eight unplaced achievement rewards. Those want the data-file links planned above, from a script run.
- **The index** is the seven categories' achievements, public, kept a day (not per build: `/v2/build` stalled once). When ArenaNet left out a category or an achievement (its random 404s drop a whole batch), the answer says one on the way may be missing, and the index is asked for again after five minutes.
- **Progress** is the whole `/v2/account/achievements`, never `?ids=`: ArenaNet answers 404 both for ids with no progress yet and at random. It is read only when a collection leads to a part still short, and only with the `progression` permission. Without it, or when the read fails, the collections are listed with no progress, and what was not read is named.
- **The answer** lists the collections after the items still to get: the parts first to last, each part's collections in name order, each followed by its own sub-collections. A part's first collection still open names its next two steps: an item, skin or mini by its name, then the step's own words (ArenaNet's often say only "this"), cut at a word. Done is never held: a collection done whose reward is still short says the reward may have gone into an earlier craft. A repeatable one (the Bearkin memories) is never "done": it shows its current round, and how many times it was finished.

### L4: armor sets and cost (S–M).

- Six-piece sets from the data file's lists, one pool, set totals.
- The trading-post estimate for the tradeable shortfall, with the account-bound shortfall named rather than priced.

**As built (13 December 2026).**
- **Sets are found at answer time, not listed in the data file.** A set needs each piece's weight and slot. ArenaNet's item details give both; the data file has neither, and adding them means a new builder run. So when a name matches six pieces or more, and none by its whole name, the targets' details are asked for: public, two requests, kept a day, and not kept when ArenaNet leaves one out. Then the answer is what it would be with no sets (several legendaries match, say), with a note that it couldn't look for a set. A piece's set is named by the words of its name that the names in every slot of its weight hold, less the weight's own word: Obsidian Heavy Helmet is in Obsidian's heavy set, and Sublime Mistforged Triumphant Hero's Breastplate in Mistforged Triumphant Hero's. Pieces short of a slot, or with two in one, make no set; an aquatic helm is in none. A set is chosen by its whole name ("Triumphant Hero's", not Mistforged's), else by every word, but only when every legendary the name matches is in those sets: "Mist" still lists Eikasia. The words that only say it is a set ("the legendary … armor set") are dropped, and a weight in the name serves when none is given ("Obsidian Heavy"). Otherwise the weight is asked for, never assumed: "ask again with its weight", which fits /gw2 legendary's option and Fritz alike. A single piece needs none, and a weight given with one is not checked against it.
- **One tree with a root for each piece**, so a material two pieces need counts once, from one pool. A piece held, or in the legendary armory, is named as already yours and left out; the rest are planned together. All six yours: the set is.
- **The cost** is what the items still to get come to at the trading post's lowest listings now (an "about": a big order runs past them), leaving out by name what it doesn't sell, account bound or with nobody selling, and saying so of the currencies still to get. The lowest listing, not the highest buy order: it is what buying now costs. Nothing is said when it sells none of them, since ArenaNet drops a whole batch of prices at random, which would read as none sold. Currencies, coin included, are not priced; the line says it leaves them out, so its gold isn't read as the whole price.
- **The weight** is the tool's `weight` argument (light, medium or heavy) and a `weight` choice on `/gw2 legendary`. Autocomplete offers the sets once their pieces are kept.
- Not yet checked against ArenaNet's real details: the owner's live run is the first.

### L5: saved goals, only if chosen (S).

- A `gw2_goals` table: one goal per person, set by `/gw2 goal set` or by asking Fritz.
- "How far am I?" with no name then answers for that goal.
- Covered by `/forget gw2` and `/export`, and kept under the same identity rules as the key.

**As built (13 December 2026).**
- **The goal is a name, not ids:** the legendary's whole name, or an armor set's and its weight, saved only once the planner can plan it, so asking again by that name finds it first. A set chosen by fragments ("heavy dawn guard armor") is kept as "Dawn Guard", heavy. Data that can no longer plan it says so when asked, as it would of the name typed.
- **The same rules as the key, by riding on it.** A goal is set only beside a key of the person's own, and is filed under that key's resolved id and the id it was typed with. So the turn reads it as it reads the key (only while the link that filed it holds), `/gw2 forget`, `/forget all` and `/export` reach it as they reach the key, and `merge_identity` moves it with the key: when both ids hold one, the goal of the key that stays, or else the other's. It is not a secret, but a dropped or replaced one is rebuilt out of the table as a key is, and forgetting truncates the WAL. A key registered again keeps the goal, filed again with the id it was registered from, so a later link change can't part them; a goal left beside a key that registering again drops (the person's, from before a link) comes along, unless they have one there already. Setting a goal over another person's, left by a link since gone, replaces it and logs that, as registering does of a key. The table is made by the first goal, so a database from before L5 has none, and every reader does without.
- **Asking Fritz** is a `gw2_goal` tool (save, say, or delete), offered with `gw2_legendary` (the inventories permission); it answers before any key is claimed, so it sends none, and clears by the turn's id, already resolved. `gw2_legendary` with no name answers for the goal, with the goal's own weight.
- **Discord:** `/gw2 goal set` (a name with autocomplete, and a weight) and `/gw2 goal clear`, which, like `/gw2 forget`, works without a usable key. `/gw2 legendary`'s name is now optional. The desk's Guild Wars 2 form has no legendary command, so the desk sets and asks through Fritz.
- `/forget all` names Guild Wars 2 only when a key went, as before: a goal with no key under it is deleted without a line. That can happen only after a link changed.

## What not to build

- **No runtime wiki access**, and no fallback to `search_web` for recipes: an unknown part is named, not guessed.
- **No crafting optimiser** (cheapest route, buy versus craft for every node). One route, the standard one, and the cost of what is short.
- **No promotion maths** for materials: counted, never expanded.
- **No salvage routes or precursor gambling:** those are named, not planned.
- **No data whose licence forbids a copy** (gw2efficiency's GPL file, gw2treasures without consent, closed modules).
- **No new scopes** at registration.
- **No progress pushed** to anyone: it answers when asked.

## Risks, ranked

1. **The wiki's robots.txt disallows its API.** *Settled:* the script reads only article pages, which it allows, one every 4 seconds, and only when a person runs it.
2. **The forge data goes stale or is wrong.** A new legendary or a changed recipe. Answers name the data's date, the build script is re-run when a legendary lands and lists any armory item it can't reach, and the loader refuses a broken file.
3. **A failed batch undercounts.** ArenaNet's random 404s would make the planner say something is missing that is held. The holdings reader names any batch it could not read.
4. **The GFDL is copyleft.** The data file stays GFDL, with its licence text and credit, apart from the code.
5. **Long answers for a 20B model.** One tool, two arguments, a compact layout, and the answer budget.
6. **Random forge results** make "short by" an estimate for clovers. Said as "about".
7. **Tree size and the per-IP bucket.** Measured: 20 to 30 requests for a question with nothing cached, in batches of up to 200 ids.

## Open questions for the owner

Each has a recommended default; this plan is written to the defaults.

1. **Where do Mystic Forge recipes come from?** *Reopened by the second pass:* the wiki's licence allows a committed copy (GFDL 1.3), but its robots.txt disallows `api.php` to every client, and no other source both allows a copy and is complete. Fritz never contacts the wiki, whichever is chosen.
   - **Default: ask the wiki's administrators first**, on their noticeboard or Discord: a message the owner sends (Claude drafts it) about a developer's script, run by hand after game releases, a few dozen batched queries two seconds apart. With their yes, the script as planned; meanwhile L2 is built against a hand-written fixture.
   - *Settled 2026-12-12:* the owner asked instead for a slow first read of the article pages robots.txt allows, cached in the repo and updated when asked. That is what L1 built. The message to the administrators stays optional.
   - A hand-written file for the legendary trees alone, checked id by id at the API, with no wiki requests: no outside dependency, but a few hundred recipes to write and keep current.
   - Starting from gw2-visualizer's GFDL file: quick, but it depends on a third party whose weekly job queries the same API.
2. **What does the first version cover?** **Default: legendary weapons (every generation) and legendary armor (every set),** as asked. Trinkets, backpacks, runes, sigils and relics later.
3. **Saved goals?** **Default: later (L5);** the first version answers "how far from X?" each time.
4. **When is it built?** **Default: after G8 (the desk's Guild Wars 2 form),** as first planned, then the PR 17 follow-ups.
5. **A cost estimate for what is short?** **Default: yes,** from trading-post buy prices, labelled as an estimate.
6. **The data file's licence.** Built from the wiki, it has to be GFDL 1.3. **Default: yes, kept apart from the code** in `gw2_data/`, with the licence text and credit (the repo has no licence file of its own).

*Answered 2026-12-12.* The owner chose the defaults for 1–4: a script-built forge file, weapons and armor first, saved goals later, and built after G8. Question 5 was not asked; its default stands. If L0 finds that the wiki's licence does not allow a committed copy, question 1 goes back to the owner before L1. *Second pass, the same day:* the licence allows it but the wiki's robots.txt does not, so question 1 is back with the owner, with question 6 beside it.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 39)

- **40.** Mystic Forge recipes come from a committed data file built by a developer's script, from a source question 1 settles; Fritz never reads the wiki at runtime. Built from the wiki, the file is GFDL 1.3, kept apart from the code.
- **41.** A legendary target is resolved by name and membership of `/v2/legendaryarmory`, and by weight class where a name covers more than one; a set, by the data file's list of its pieces. Never by name alone.
- **42.** Materials with a place in material storage are leaves of a recipe tree, counted and never expanded, except those the data file lists (clovers and the time-gated ascended materials).
- **43.** The planner asks for no scope beyond those a key already has, and names what it could not read, a failed batch included.
- **44.** Demand is netted by level, summed before it is rounded, from one pool; the legendary armory says what is owned and is never an ingredient.

## Appendix: index entry for `plans/README.md`

> [16. Guild Wars 2: legendary planner](16-gw2-legendary-planner.md) — how far an account is from a legendary weapon or armor set: a recipe tree from ArenaNet's crafting recipes plus a committed Mystic Forge data file (the API has none), netted against what the account holds (reusing `/gw2 find`'s count), with the collections and achievements left and an estimate of the tradeable shortfall. One gated tool and a `/gw2 legendary` subcommand; five slices (L1–L5) after one decision (where the forge data comes from). Decisions 40–44 proposed.
