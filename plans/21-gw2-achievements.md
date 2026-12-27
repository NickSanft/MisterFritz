# 21. Achievements, and the rest of what GW2 Efficiency shows

[← back to index](README.md) · [plan 15 — Guild Wars 2](15-guild-wars-2.md) · [plan 16 — the legendary planner](16-gw2-legendary-planner.md) · [decisions](DECISIONS.md)

_Written 18 December 2026, from the tree at `2489f29`. The owner asked how GW2 Efficiency can show achievements and other parts of an account that Fritz can't yet, and asked for a plan for a future phase. The answer comes first; the slices are A1–A6 (A for account). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol._

_Started 19 December 2026: the owner said to go on with the next work, leaving the seven questions unanswered, so every default was taken, as their standing preference asks (below). A1–A5 were built that day. A6 still waits on their say._

---

## Goal

Someone with a key registered asks Fritz, in a DM or at the desk:

- "How close am I to *Dungeon Master*?" or "What's left of that collection I started?"
- "Which achievements am I nearest to finishing?"
- "How many achievement points do I have?"
- "Which world bosses have I done today? Did I open the map chests? Which raid bosses are left this week?"
- "What mount skins, jade bots or skiffs have I got?"
- "What have I got on the trading post, and what sold this week?"

Fritz answers from ArenaNet's own API, as he does today, without making any of it up.

## The short answer: there is no secret

GW2 Efficiency reads the same public, read-only API that Fritz reads (api.guildwars2.com, version 2), with an API key the player gives it. It is an official ArenaNet partner, and its FAQ says the API "only allows read-only access". There is no back door and no game client involved. What it has that Fritz lacks comes down to five things:

1. **It calls more of the API.** Achievements in general, world bosses and map chests done today, raids and dungeons done this week, mount skins, jade bots, skiffs, novelties, trading post transactions and more. Fritz calls about 50 of ArenaNet's endpoints. The wiki's list has about 140. This is most of the gap, and it is the cheap part.
2. **It keeps the key and reads it on a schedule.** The site offers supporters "more frequent crawling, a longer history". Its FAQ talks of being "crawled". Its "time machine" compares the account over the last 3 days, or longer for supporters. The API only ever answers "now", so every graph over time on the site comes from its own past readings.
3. **It keeps its own copy of the public data.** Items, achievements, skins, recipes and prices sit in its own database and its own API (`api.gw2efficiency.com`). So it can turn an account's bare ids into names and details at once, and keep a history of prices that ArenaNet doesn't keep.
4. **It adds data the API lacks.** Some of this is open source:
   - recipes the API doesn't list (`gw2efficiency/custom-recipes`, GPL-3.0);
   - a value for things that can't be sold (`account-value`, `item-value`, MIT);
   - the cheapest way to craft something (`recipe-nesting`, `recipe-calculation`, MIT).
5. **It counts across all its users.** "Compare your account … with other players and see where you rank" is built from every key it holds. A forum post says its study of player wealth was made from them too. Fritz serves one person and their friends, so he can't do this, and shouldn't try.

**Its limits are the API's limits.** Its FAQ says:

- The achievement points it shows don't match the game, because "the API is missing some achievements, especially old festivals such as SAB" (ArenaNet's api-cdi issue 600).
- Account-wide bonuses such as magic find aren't in the API at all (issue 228), so it estimates them by counting items.
- A change in game shows on the site 5 to 30 minutes later: the API caches for 5 minutes, and the game saves the account only now and then, "most notably" on a map change or logout.

Fritz will have the same limits, and should say so when they matter.

### How achievements work in the API (read 18 December 2026)

- **`/v2/account/achievements`** (the key needs *account* and *progression*) returns, in one answer, "every achievement that the account has progress on". An achievement that isn't listed hasn't been started. Each entry has:
  - `id`;
  - `current` and `max`;
  - `done`;
  - `bits`: which steps of a collection are done, hidden once it is done;
  - `repeated`, for repeatable ones;
  - `unlocked`, which counts as true when it is missing.
- **`/v2/achievements`** (public) names each one. It gives the description and requirement, `tiers` (count and points each), `bits` (each step as text, an item, a skin or a miniature), rewards, prerequisites, flags (Daily, Repeatable, Hidden …) and `point_cap`. **`/v2/achievements/groups`** and **`/categories`** place them, as the game's achievement panel does.
- **The total of achievement points is not a field anywhere.** A site adds up the tiers reached, and the repeats up to `point_cap`. That is why the total falls short of the game's by the achievements the API leaves out. `/v2/account` gives only `daily_ap` and `monthly_ap`, which Fritz already shows.
- **Not every id resolves.** A developer reported that some ids `/v2/account/achievements` returns are not in `/v2/achievements`, and that a few are in no category (API talk pages, and the developers' forum backup).

## What Fritz has now (read from `2489f29`)

**His tools** (`gw2_tools.py`) are `gw2_wallet`, `gw2_account`, `gw2_prices`, `gw2_find_item`, `gw2_legendary` and `gw2_goal`. Discord's `/gw2` commands and the desk's Guild Wars 2 form (G8) use the same code. `gw2_account` has seven parts:

- `summary`: expansions, hours, fractal level, WvW and daily achievement points;
- `characters`;
- `equipment`;
- `vault`: the Wizard's Vault, and today's and tomorrow's daily fractals and bounties;
- `progress`: masteries;
- `unlocks`: how much of each of 11 collections (`UNLOCKS`): dyes, skins, minis, gliders, mail carriers, finishers, outfits, recipes, titles, home nodes and cats;
- `bags`.

**Achievements** he reads in only three places: the daily points in `summary`, the names of the daily fractals in `vault`, and the legendary collections (`_collections`, `_achievement`; plan 16, L3). The parser in `_achievement` already reads tiers, bits, rewards and the Repeatable flag. Only the categories in `LEGENDARY_CATEGORIES` go through it.

**What he keeps:** the key, sealed, and a saved goal (`gw2_store.py`). He keeps no account data at rest. GW2 replies are kept out of memories and summaries, and out of any public channel (plan 15, G5).

**What leaves the machine:** nothing the model chose. A character name must be one of the account's own (the 10-minute cache), and an item name goes through the local item index (`gw2_items.py`, G6). That index is public data, read in the background on the client's slower lane. He never uses a key in the background.

## The gap, part by part

| GW2 Efficiency shows | From the API | Fritz now | Slice |
|---|---|---|---|
| Progress on any achievement, collections step by step, by category | `account/achievements` with `achievements`, `groups`, `categories` | Legendary collections only | A1, A2 |
| The achievements nearest to done | the same | None | A2 |
| Total achievement points | added up from the same | Daily points only | A2 |
| World bosses and map chests done today, the daily crafting | `account/worldbosses`, `account/mapchests`, `account/dailycrafting` (with the public lists) | None | A3 |
| Raid bosses and dungeon paths done this week | `account/raids`, `account/dungeons` (with `raids`, `dungeons`) | None | A3 |
| The Wizard's Vault shop: what is bought, what is left | `account/wizardsvault/listings` | Objectives only | A3 |
| Mount skins and types, jade bots, skiffs, novelties, emotes, homestead decorations and glyphs | `account/mounts/skins`, `…/types`, `account/jadebots`, `account/skiffs`, `account/novelties`, `account/emotes`, `account/homestead/decorations`, `…/glyphs` | None of these | A4 |
| Luck, and the account-wide progression values | `account/luck`, `account/progression` | None | A4 |
| Each character's hero points, crafting levels and Super Adventure Box | `characters/:id/heropoints`, `…/crafting`, `…/sab` | Equipment and bags only | A4 |
| Trading post orders, sales and purchases (90 days), the delivery box | `commerce/transactions`, `commerce/delivery` (the key needs *tradingpost*) | Prices only | A5 |
| The wallet and achievement points over time | its own readings, on a schedule | None | A6, only if chosen |
| Account value | prices, plus its own values for what can't be sold | None | Not planned |
| Ranks against other players, how rare an unlock is | all its users' keys | Can't | Never |
| A guild's stash, treasury and log | `guild/:id/…` (a guild leader's key) | None | Not planned unless asked |

## Design

### A local achievement index (A1)

Like items, achievements are named by the person and must become ids without any model-chosen text reaching ArenaNet. So the brain keeps a list, `gw2_achievements(id, name, folded, category, group, flags, tiers, bits, fetched_at)` in `fritz.db`. It is all public, and filled the way `gw2_items.py` fills items:

- one thread at the brain's start, and `kick()` from the tools;
- `/v2/build` decides whether the list is current;
- ids in batches of `MAX_IDS`;
- a failed batch is halved;
- the slower lane leaves everyone's own calls a reserve.

`achievements/groups` and `achievements/categories` are small and kept beside it. There are thousands of achievements rather than 75,000 items, so the first run is a fraction of the item index's. The legendary planner's `_collections` then reads its achievements from the index instead of asking each time.

A name is matched the way `gw2_find_item` matches an item: exact, then folded, then the closest few to choose from. An id the account returns that the index doesn't know is counted as "an achievement the API doesn't name", never guessed at.

### Asking about achievements (A2)

**A tool, `gw2_achievements`**, with one of these:

- **`name`:** that achievement's progress (`current` of `max`, the tier reached and its points), and for a collection, the steps still to do. The steps are named through the item index, the skin and miniature names, or the bit's own text. When the API hides the bits of a finished collection, he says it is done.
- **`category`** (or a group, like *Heart of Thorns*): how many are done and started in it, and the points, with the few nearest to done.
- **`nearest`:** the achievements started and not done, closest first by `current / max`. Dailies, weeklies, repeatables and those with no `max` are left out unless asked for.
- **Nothing:** the total of points. It is worked out as the sites do, and said to be "as the API counts it, which leaves out some old festival achievements".

`/gw2 achievements` does the same on Discord. Answers are private, under plan 15's gate: `gw2_ran` is set, the reply is flagged out of memory and summaries, and nothing is shown in a public channel without `share:`, or the person's pressing *Show everyone* (plan 23, R31).

### Today and this week (A3)

`gw2_account` gets a part, `today`. It sits beside `vault` rather than inside it, which keeps the vault's answer as it is. It shows:

- the world bosses killed today, and those left;
- the map chests opened;
- the time-gated crafts made (`dailycrafting`);
- this week's raid encounters and dungeon paths;
- what has been bought from the Wizard's Vault shop this season.

The daily reset is 00:00 UTC and the weekly one is Monday 07:30 UTC. He says each as a local time. Each answer is "as of the game's last save", and says so: these reset and are cached like the vault's (plan 15 found 60 minutes for the vault).

### More unlocks and the character's own (A4)

The cheapest slice. The new collections are rows in `UNLOCKS`:

- `mounts` (skins), `jadebots`, `skiffs`, `novelties`, `emotes`;
- `decorations` (with counts, since a decoration is held many times over) and `glyphs`.

`summary` gains luck, as the magic find it gives. `characters` gains each character's hero points spent, crafting disciplines and levels, and, for one who asks, Super Adventure Box progress. `account/progression` is read and described here only once its wiki page and a real answer have been looked at. That look is a real request, made on the owner's say.

### The trading post (A5)

`gw2_trading_post(what)`, where `what` is one of:

- `buying` and `selling`: open orders;
- `bought` and `sold`: the last 90 days, ArenaNet's limit;
- `delivery`: coins and items waiting to be picked up.

Items are named through the index. Pages are read until the answer is long enough (`X-Page-Total`), with a cap, and he says when he stopped. The key needs *tradingpost*. Registering keeps the key's permissions from `tokeninfo` (`gw2_store.py`), so he knows before asking. If the key lacks it, he names the permission and how to add it, as he does for the others. Spending is private, so it is under the same gate, and `share:` is refused for it.

### History, only if chosen (A6)

Fritz's brain is always on, so it could do what GW2 Efficiency's crawler does, for those who turn it on. It would read a few figures once a day and keep them, so he could answer "how much gold did I make this week?" or "how many points did I earn this month?":

- the wallet's gold and a few chosen currencies;
- the achievement points total;
- later, perhaps, the value of the bank.

This is a real change from plan 15, where he keeps no account data at rest and never uses a key in the background. So it is its own slice, off by default, and built only on the owner's say. If built:

- `/gw2 history on` turns it on, for one person;
- the readings sit beside the key, under its rules: filed under its user id, removed by `/gw2 forget` and `/forget all`, included in `/export`;
- each reading uses the client's background lane;
- a reading that fails is skipped, never retried in a loop.

### What it never does

- Sends anything of a person's (key, account name, ids) to GW2 Efficiency or any other site. He reads ArenaNet alone. `api.gw2efficiency.com` is that site's own backend and not offered to others, so Fritz doesn't lean on it.
- Copies GW2 Efficiency's data. `custom-recipes` is GPL-3.0, and Fritz's forge data already comes from the wiki (plan 16). The MIT libraries are JavaScript and serve as a method to read, not code to take.
- Ranks a person against others, or works out how rare an unlock is.
- Answers about an achievement, a boss or a sale without the tool's answer in front of him (the `GAME_RULE` that stopped his invented PvP plan).

## Slices

| Slice | What | Size |
|---|---|---|
| A1 | The achievement index, and `_collections` reading from it. No visible change. | M |
| A2 | `gw2_achievements` and `/gw2 achievements`: one, a category, the nearest, the total | M |
| A3 | `gw2_account`'s `today` part: world bosses, map chests, daily crafting, raids, dungeons, the vault shop | S–M |
| A4 | Seven more unlocks, luck, and the characters' hero points, crafting and SAB | S |
| A5 | `gw2_trading_post`: orders, 90 days of sales and purchases, the delivery box | S–M |
| A6 | History, only if chosen | M |

**Order:** A1 then A2. After them A3, A4 and A5 are independent, in that order (question 3). A6 comes last and only if chosen (question 2). Plans 18 and 20 are built, so it starts now (question 1).

**Tests** follow the GW2 suite's habit. They use recorded answers, never a real request: tables for matching names, the `nearest` order and the total of points (with repeats and `point_cap`), with bits hidden once done, ids the index doesn't know, and a key missing *progression* or *tradingpost*. The gate tests cover each new tool: private only, flagged, not in memory. Mutants on the counting.

**The owner's live checks** (each run on the owner's say, since each is a real request with their key):

- ask for an achievement they know, a category, the nearest, and the total, and compare them with the game's panel;
- ask what is done today after killing a world boss, and again after the daily reset;
- ask about the trading post with an order open.

## What this plan doesn't do

- Account value, price history, leaderboards, and guild tools (above).
- Achievements the API doesn't have. No one can read them: GW2 Efficiency can't either.
- The desk's Guild Wars 2 form. It shows achievements only if the owner asks (question 6).

## Risks, ranked

1. **He names an achievement wrong, or makes one up.** Names that differ only by a numeral, or that repeat across expansions, make this the likeliest fault. Matching goes through the index with choices offered, and the `GAME_RULE` holds.
2. **The total of points won't match the game.** It can't. He says so whenever he gives it.
3. **Bits differ from one achievement to the next.** Only text, item, skin and miniature bits can be named. Others are counted as steps.
4. **The key lacks a permission.** *progression* is needed for achievements and today's progress, and *tradingpost* for A5. He names what's missing. A key registered before A5 may need replacing.
5. **Today's answer is stale.** The game saves only now and then, so a boss killed a minute ago may not show. He says "as of the game's last save".
6. **History (A6) changes what Fritz keeps.** It is the one slice that keeps account data at rest. Hence off by default, only on the owner's say, and under the key's rules.

## The questions, and the defaults taken (19 December 2026)

The owner said to go on with the next work without answering these, so each default was taken. Any of them can still be changed.

1. **When:** after plan 18, with plan 20's tour before or after? **Default taken: plan 20 first, then this plan.** Both are built; this plan starts now.
2. **History (A6):** build it? **Default taken: not now; asked again once A5 is done.**
3. **Which first after A2:** today's progress (A3), more unlocks (A4) or the trading post (A5)? **Default taken: A3, A4, A5.**
4. **"Nearest to done":** leave out dailies, weeklies and repeatables? **Default taken: yes, unless asked for by name.**
5. **The total of points:** show it with the warning, or not at all? **Default taken: show it, with the warning.**
6. **The desk:** add achievements to the desk's Guild Wars 2 form? **Default taken: not in this plan; chat and Discord first.**
7. **Trading post figures:** never shareable, even with `share:`? **Default taken: never shareable.**

## Decisions to record (proposed for `DECISIONS.md`, continuing from 61)

- **62.** Achievement names become ids through a local index, as item names do. No model-chosen text reaches ArenaNet.
- **63.** Fritz keeps no Guild Wars 2 account data at rest, except where a person turns history on (A6). Even then he keeps only the figures named, under the key's rules: `/gw2 forget`, `/forget all` and `/export` cover them.
- **64.** Fritz reads ArenaNet alone. Nothing of a person's goes to GW2 Efficiency or any other site, and he doesn't use their data or backends.

## Sources (read 18 December 2026)

- GW2 Efficiency's home page and its FAQ (`gw2efficiency.com`, `/frequently-asked-questions`): what it offers, supporters' "more frequent crawling, a longer history", the time machine, partner status, the missing festival achievements and account-wide bonuses, and the 5–30 minute delay. Its account pages need a key, so they were not looked into. No key was given to it.
- The wiki: `API:Main`, for the list of version 2 endpoints, and `API:2/account/achievements`, for what it returns.
- GitHub and npm: `gw2efficiency/account-value` (MIT), `@gw2efficiency/recipe-calculation`, and `gw2efficiency/custom-recipes` (GPL-3.0, as listed by ecosyste.ms).
- Search results only, not opened: ArenaNet's api-cdi issues 600 and 228 (as the FAQ cites them); the developers' forum backup and wiki talk pages on ids missing from `/v2/achievements`; a forum post on the site's study of wealth.
- No request was made to ArenaNet's API for this plan.

## Appendix: index entry for `plans/README.md`

[21. Achievements, and the rest of what GW2 Efficiency shows](21-gw2-achievements.md) — how GW2 Efficiency shows more of an account. It uses the same public, read-only API, calls more of it, reads stored keys on a schedule for history, keeps its own copy of the public data, and counts across its users. The plan brings Fritz achievements (one, a category, the nearest to done, the total of points), today's and this week's progress, seven more unlocks, and the trading post, all through local indexes and under plan 15's gate. History is only if chosen. Slices A1–A6, after plan 18. Decisions 62–64 proposed. Started 19 December 2026 with every default taken.
