# 16. Guild Wars 2: how far you are from a legendary

[← back to index](README.md) · [decisions](DECISIONS.md) · builds on [15. Guild Wars 2](15-guild-wars-2.md)

_Planned 12 December 2026._

**How it was made.** One session, kept lean at the owner's request: the GW2 code on master (`28e2fb0`) read by hand, ArenaNet's public API probed without a key, and the GW2 Wiki's own API asked one question. Nothing here has run with a key yet; § L0 lists what must.

> **Read this first.**
> 1. **ArenaNet's API has no Mystic Forge recipes.** Most legendaries, the gifts and the clovers are made there, so a planner built on `/v2/recipes` alone would stop at the first gift. The whole plan turns on where those recipes come from (question 1).
> 2. **Most of the work exists already.** `/gw2 find` counts an item across the bank, material storage, shared slots, characters and the legendary armory (`gw2_tools.py:1120-1163`); the item index turns names into ids; the gate, the scopes and the answer budget are plan 15's. The planner is a recipe tree on top of that count.
> 3. **No key, no planner**, as with every GW2 tool: it is gated, private and opt-in exactly like plan 15's.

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

So a target is resolved by name **and** membership of the legendary armory, never by name alone.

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

## Design

### Where the recipes come from

Three sources, tried in this order for each item in a tree:

1. **ArenaNet's crafting recipes** (`/v2/recipes/search`, `/v2/recipes`). Asked for on demand, only for items in a tree, and cached in a `gw2_recipes` table beside the item index. The cache is dropped when the game build changes, as the index's diff is.
2. **Mystic Forge recipes** from a data file in the repo, `data/gw2_forge.json`. The default for question 1 is a file built by a script a person runs (`scripts/build_gw2_forge.py`), which asks the wiki's API politely, keeps only the recipes reachable from a legendary, checks every id against ArenaNet's `/v2/items`, and records the source, its licence and the date. **Fritz never contacts the wiki.** That keeps plan 15's "no wiki scraper" rule: the script is a developer's tool, like `merge_identity.py`, not something Fritz runs.
3. **Other ways to get it**, in the same file: a vendor (with its currency cost), a reward track, or an achievement reward. Anything none of these covers is a leaf the answer names as "get it some other way". It is never guessed.

**Where a tree stops.** An item with a place in material storage (`/v2/materials`, public, cached daily) is a leaf: Fritz counts it and never expands it. That avoids the promotion recipes, which use a higher tier to make more of it, and would otherwise loop. A recipe that leads back to an item already in its own branch is cut there, and a depth limit (8) stops anything else.

**Random results.** Some forge recipes give a random number of items (clovers). The data file carries the expected count, and the answer says "about".

### Counting what is held

`_find`'s tally (`gw2_tools.py:1120-1163`) is split into a shared holdings reader that returns item → count and lists what went unread. `/gw2 find` and the planner both use it.

The planner walks the tree from the target down, with one pool of holdings:
- At each item it takes what the pool has, up to what is needed, and expands only the rest.
- A held precursor stops its whole branch.
- Currencies come from `/v2/account/wallet` the same way.
- The same material wanted in two branches is counted once, from the same pool.

The answer then lists:
- what is held;
- what is still to make, and in what order;
- each material and currency still short;
- what was not searched because a permission is missing.

It uses the answer budget and cut rules plan 15's answers use (`_fitted`).

### Collections and achievements

A small public index of the achievements in the legendary categories (about 210), refreshed per game build. Each achievement is mapped from its reward items. An item in the tree that is an achievement's reward gets that achievement attached.

Progress comes from `/v2/account/achievements`: steps done out of steps needed, and the step texts left, capped. A collection that is done says so and its reward counts as held.

### Armor sets

"Heavy Perfected Envoy" means six pieces. A set is resolved as the legendary-armory items whose names share the set's name and whose `/v2/items` details have that weight class. Six trees share one pool, so a material counts once across the set. The answer leads with the set's total and then each piece's state. A missing weight class is asked for, never assumed.

### Cost

For the tradeable shortfall, the trading post's buy prices (the existing prices code, `gw2_tools.py:910-950`), summed, and labelled as an estimate that leaves out account-bound items.

### Surfaces and the gate

- One agent tool, `gw2_legendary`, with strict arguments: `name`, and `weight` (light, medium or heavy) for armor.
- A `/gw2 legendary` Discord subcommand, private by default like the other data commands.
- The desk and the web chat get the tool where plan 15's gate already gives them GW2 tools. Nothing new is exposed.

**Permissions.** It works with `inventories` alone, as `/gw2 find` does. It reads `wallet`, `progression` and `unlocks` when the key has them, and names what it could not read when it lacks one. No new scope is asked for at registration.

## The PR sequence

Each slice gets tests, mutants and a lean review, then a commit and a stop for review (the plan 15 workflow).

### L0: experiments, no code.

1. The wiki's ingredient property names, one query for one legendary's tree, and the wiki's content licence. These decide whether question 1's default holds.
2. One run with the owner's test key, said before it is made, that prints only the field names and types of `/v2/account/achievements` (the shape of `bits`) and `/v2/account/legendaryarmory`.
3. The size of three trees (Twilight, Astralaria, heavy Perfected Envoy), to set the request budget.

### L1: the forge data (M). No visible change.

- `scripts/build_gw2_forge.py`: a person runs it. It asks slowly and with a user agent, keeps only recipes reachable from the legendary armory's items, checks every id at ArenaNet, and writes the data with its source, licence and date.
- `data/gw2_forge.json`, committed.
- `gw2_forge.py`, the loader: at most four ingredients, whole ids, no recipe that makes itself; a broken file refused as a whole.
- Tests on a small fixture.

### L2: trees and holdings (M). The tool and `/gw2 legendary` go live, for weapons and single armor pieces.

- Target resolution: the index, intersected with the legendary armory.
- The `gw2_recipes` cache, the material leaf rule, the tree with its cycle cut and depth limit, and the netting.
- `_find`'s tally split into the shared holdings reader.
- The answer's layout and budget.

### L3: collections and achievements (S–M).

- The legendary achievements index (public).
- Progress from the account, attached to the tree, with the steps left.

### L4: armor sets and cost (S–M).

- Six-piece sets by weight class, one pool, set totals.
- The trading-post estimate for the tradeable shortfall.

### L5: saved goals, only if chosen (S).

- A `gw2_goals` table: one goal per person, set by `/gw2 goal set` or by asking Fritz.
- "How far am I?" with no name then answers for that goal.
- Covered by `/forget gw2` and `/export`, and kept under the same identity rules as the key.

## What not to build

- **No runtime wiki access**, and no fallback to `search_web` for recipes: an unknown part is named, not guessed.
- **No crafting optimiser** (cheapest route, buy versus craft for every node). One route, the standard one, and the cost of what is short.
- **No promotion maths** for materials: counted, never expanded.
- **No new scopes** at registration.
- **No progress pushed** to anyone: it answers when asked.

## Risks, ranked

1. **The forge data goes stale or is wrong.** A new legendary or a changed recipe. Answers name the data's date, the build script is re-run when a legendary lands, and the loader refuses a broken file.
2. **The wiki's licence or terms do not allow a committed copy.** Then question 1's fallback is a hand-written file for the legendary trees only (smaller, and slower to keep current).
3. **Tree size and the per-IP request bucket.** Recipes, item details and achievements are fetched on demand and cached, in batches of up to 200 ids. L0 measures it.
4. **Long answers for a 20B model.** One tool, two arguments, a compact layout, and the answer budget.
5. **Account shapes not yet seen with a key:** achievement `bits`, legendary armory counts (L0, 2).
6. **Random forge results** make "short by" an estimate for clovers and similar items. Said as "about".

## Open questions for the owner

Each has a recommended default; this plan is written to the defaults.

1. **Where do Mystic Forge recipes come from?** **Default: a data file built by a script from the wiki's API and committed;** Fritz never contacts the wiki. Alternatives: Fritz asks the wiki each time (always current, but an outside service gets a request per answer and the wiki blocks some clients), or a hand-written file (no outside source, more upkeep).
2. **What does the first version cover?** **Default: legendary weapons (every generation) and legendary armor (every set),** as asked. Trinkets, backpacks, runes, sigils and relics later.
3. **Saved goals?** **Default: later (L5);** the first version answers "how far from X?" each time.
4. **When is it built?** **Default: after G8 (the desk's Guild Wars 2 form),** as first planned, then the PR 17 follow-ups.
5. **A cost estimate for what is short?** **Default: yes,** from trading-post buy prices, labelled as an estimate.

*Answered 2026-12-12.* The owner chose the defaults for 1–4: a script-built forge file, weapons and armor first, saved goals later, and built after G8. Question 5 was not asked; its default stands. If L0 finds that the wiki's licence does not allow a committed copy, question 1 goes back to the owner before L1.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 39)

- **40.** Mystic Forge recipes come from a committed data file built by a developer's script; Fritz never reads the wiki at runtime.
- **41.** A legendary target is resolved by name and membership of `/v2/legendaryarmory`, never by name alone.
- **42.** Materials with a place in material storage are leaves of a recipe tree: counted, never expanded.
- **43.** The planner asks for no scope beyond those a key already has, and names what it could not read.

## Appendix: index entry for `plans/README.md`

> [16. Guild Wars 2: legendary planner](16-gw2-legendary-planner.md) — how far an account is from a legendary weapon or armor set: a recipe tree from ArenaNet's crafting recipes plus a committed Mystic Forge data file (the API has none), netted against what the account holds (reusing `/gw2 find`'s count), with the collections and achievements left and an estimate of the tradeable shortfall. One gated tool and a `/gw2 legendary` subcommand; five slices (L1–L5) after one round of experiments. Decisions 40–43 proposed.
