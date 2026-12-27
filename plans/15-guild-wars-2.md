# 15. Guild Wars 2: opt-in, behind the user's own API key

[← back to index](README.md) · [decisions](DECISIONS.md)

_Planned 29 November 2026. G1–G7 were built from 8 to 11 December 2026, and G8's desk form on the 12th; it has run with the owner's own key since. What follows is as it was planned._

**How it was made.**
- **Feasibility.** A 9-agent workflow:
  - Five readers: the owner's 2019 bot (`NickSanft/GW2DiscordBot` at `master`, 1bf4227), the live GW2 API v2, and Fritz's tools, surfaces, and storage and privacy.
  - One synthesizer.
  - Three adversarial checkers: codebase accuracy, GW2 API accuracy and key security. Their 40 findings were folded into a first draft of this plan.
- **Plan review.** Four more checkers read that draft: citations, API facts and sources, an attempt to break the gate, and completeness against the 40 earlier findings. Their 71 findings are folded in here. The largest were re-verified by hand.

**Verified against.** File:line references were checked against `fb77712` (2026-11-29) and re-cited against `67c4496` (2026-12-08; § Re-checked against master). GW2 API behaviour was probed live, without a real key, on 2026-11-29. Nothing has been run with a real key; § Experiments lists what that must settle.

> **Read this first.** Four things shape everything below.
> 1. **The owner's own setup has no Discord.** The brain runs as `main_local.py` (web chat and desk), which never runs beside `main_discord.py` (`main_local.py:11-15`). A Discord-only registration would leave GW2 dead on the owner's own machine, so v1 also has a host-side way in (§ Key handling).
> 2. **A GW2 key leaks today the moment anyone types one.** It is checkpointed, logged at DEBUG, mined for memories, shown on the desk card, and carried by the relay, `/tell`, `/schedule add` and `/voice`. The guard against that (G1) ships first and is worth having without GW2. One more leak is only latent: discord.py would log raw gateway payloads at DEBUG if its logger followed `LOG_LEVEL`, and its own log handler sits outside any filter Fritz installs.
> 3. **One thread per identity.** With `THREADS_PER_CHANNEL` off (the default), a GW2 answer given in a DM is replayed to the model on the user's next guild @mention. Withholding the tools is not enough; the gate must also withhold that history (§ The gate).
> 4. **One per-user tool helper.** PR 13's desk_note and plan 14's Google tools (PR 15) landed first and made it: `_per_user_tools` (`mister_fritz.py:865-892`), whose names are already in the agent cache key (`:947`). GW2 joins it (§ Re-checked against master).

---

## Re-checked against master (2026-12-08)

Every file:line was re-cited against `67c4496`. 91 references had moved; each correction was checked against the line it names. Since `fb77712`, PR 13's last two commits, plan 14's PRs 15–17 and the `.env.bak*` ignore have landed. What changed beyond line numbers, and what each slice does about it, superseding the text below where they differ:

- **The per-user tool helper exists, so P0 and P1 are done.** It is `_per_user_tools(user_id)` (`mister_fritz.py:865-892`), made for desk_note and extended with Google's tools; no `owner_only_tools` exists. It returns `(tools, decided)`, and `decided`, the tool names, is already the cache key's fifth element (`:947`). **G5** widens it to `_per_user_tools(user_id, *, surface=None, private=False)` and puts the GW2 part in its own `try` after Google's, so a GW2 fault never drops desk_note or Google. The outcome folds into `decided` as the GW2 tool names plus `("gw2", rev)`, with `tools.update(...)` the `try`'s last statement. A closed gate adds nothing, so the key is exactly today's. This replaces the sketch in § The gate, and the helper's docstring ("the settings are all it goes by") changes with it.
- **The helper is surface-blind today.** desk_note and Google's tools reach every owner turn: a guild @mention, `/voice`, a scheduled post to a guild channel, a Telegram group and the web chat. G5's `surface`/`private` plumbing is all new, and GW2 is the first gate to use it. It does not change Google's gating.
- **Tools can set per-turn flags.** Google's tools set `turn_flags.untrusted` and `read_the_web` from inside cached tools, through `config["metadata"]["turn_flags"]` (`google_mcp.py:591-624`, `:835-844`). **G5:** each GW2 tool takes `config` and sets `turn_flags.gw2_ran` before it calls ArenaNet, instead of the executor scanning ToolMessages (§ Memory, step 1). The reply is marked `gw2` in both the whole and the interrupted branch (`mister_fritz.py:1183-1189`).
- **desk_note is a way around the history filter.** On every owner turn with desks served, the note goes into the system prompt (`mister_fritz.py:1055-1058`), outside the history. A private GW2 turn could leave GW2 data in it for a guild turn to read. **G5:** desk_note refuses on a turn where `gw2_ran` is set, the way `schedule_message` refuses after a Google read. The DM-then-guild test covers the note.
- **`time_tool` would tell anyone that GW2 is used.** `/health`, open to every Discord user, lists every `tool.*` latency and the last error's name (`bot_commands.py:883-906`). Google logs its call times instead (`google_mcp.py:629-631`) and counts its errors as `tool.error.google` (`mister_fritz.py:1485`). **G5/G6:** no `time_tool("gw2_…")`. Durations are logged at INFO, the fixed `gw2.*` counters stay (`/health` does not list them), errors count as `tool.error.gw2`, and a test checks that `/health` shows no `gw2` text.
- **The "a URL is a way out" rule.** After a Google read the repo refuses every tool that sends model-chosen text off the machine (`google_mcp.NOT_AFTER_READING`). GW2's `character=` goes into a URL path. **G5** sends only a character name found in the account's own character list (the 10-minute cache), so nothing model-chosen leaves. Item names never leave, since they go through the local index.
- **Leak #10 has a mechanism to reuse.** `_words_tool` (`mister_fritz.py:1445-1452`) logs a failed tool by name and length only. **G2** makes GW2's fixed-text errors `ValueError` subclasses, so the model gets the sentence (`:1526-1527`). They are raised `from None`, with no path-like `/x/` text (`_MENTIONS_A_PATH`, `:1436`). **G5** adds the GW2 tools to `_words_tool`; its pin at `tests/test_mister_fritz.py:1204` changes.
- **All three entry points start background jobs.** Google's loader starts from `main_discord.py:643-645`, `main_telegram.py:130-132` and `main_local.py:213-216`. **G6** starts the item index the same way from all three, modelled on `google_mcp.start`.
- **Settings.** `GOOGLE_MCP_ENABLED` is live now, so § Current state's example of a "does nothing yet" setting is `COMPANION_BIND` (`fritz_utils.py:357`, warning at `:1413-1420`). **G2** also pins the four GW2 settings in `tests/conftest.py`'s loop (`:98-106`), so a developer's `.env` cannot change test outcomes. New modules go into `py-modules` in alphabetical order (`pyproject.toml:188-226`).
- **The secret's folder.** Google's tokens live in `%APPDATA%\com.divora.fritz\google` (`fritz_utils.py:380-383`). The GW2 secret goes beside the app's other files, in Local rather than Roaming: `%LOCALAPPDATA%\com.divora.fritz\gw2-secret.bin`. `validate_config`'s `.env` warning also covers `.env.bak*`, the copies `setup.py --google` leaves beside `.env` (`scripts/setup.py:317-320`). The threat model names workspace-mcp as another process running as the bot's own user.
- **Dependencies.** `cryptography` now also arrives through `mcp` (`pyjwt[crypto]`). G2 still declares it directly. `pywin32` arrives through `mcp` on Windows, but DPAPI stays on `ctypes`.

---

## Goal

Bring the useful half of the 2019 GW2 Discord bot into Fritz under one rule from the owner: **it is opt-in, and Fritz shows the GW2 commands and runs GW2 tools only for a user who has given Fritz their GW2 API key.**

For everyone else Fritz behaves exactly as now:
- no GW2 tools and no GW2 text in the prompt;
- no GW2 line in `/help` or in the `/forget all` copy;
- `/gw2` data commands that do nothing but say how to opt in. Discord cannot hide them; see § Discord.

There is one deliberate exception for everyone: **a GW2 API key or subtoken pasted into any chat path is refused** (G1).

## Verdict

**Feasible. Size L: seven small PRs (G1–G7), five new top-level modules, plus G8 if asked.**

The gate is the cheap part. The executor already builds per-user closure tools and caches agents on exactly what they capture (`mister_fritz.py:914-947`). Callers with no extra tools stay on the shared agent and `CACHED_SYSTEM_PROMPT` (`:969-970`, `:1395-1399`). So "only after the key" comes down to:
- a store read per turn;
- one more element in the cache key;
- a history filter;
- a new `surface` and `private` pair on `ask_stuff`, so the gate knows where a turn came from.

`MessageSource` cannot provide that pair: the web chat sends `DISCORD_TEXT_AND_IMAGE` whenever images are attached (`admin_panel.py:1036`), and the scheduler sends `LOCAL` (`scheduler.py:259`).

The expensive part is keeping the key out of Fritz's text pipeline, logs and error paths. That costs about as much as the GW2 features themselves.

Two limits to be honest about:
- **Discord cannot hide slash commands per user.** The closest acceptable UX is a visible `/gw2` group whose data commands answer "register first" (§ Discord).
- **The item-name index.** GW2 has no search by item name, so Fritz needs a local index of 74,527 items.

---

## Current state (verified)

### The 2019 bot

- **Size and style.** 43 commands (`GWBotMain.py`: 42 `@bot.group`, 1 `@bot.command`). The README lists 42; `achievements` exists only in code. It is discord.py 1.x prefix-command code (`!gw2 …`).
- **Nothing to keep but the command ideas.**
  - Keys are stored in plaintext sqlite (`DataBaseUtils.py:27-28`).
  - The key is sent in the URL on every call (`WebUtils.py:76-79`).
  - Keys are registered in whatever channel the user typed in, and the message is never deleted (`GWBotMain.py:355-366`).
  - tokeninfo is printed to stdout (`WebUtils.py:515`, `:669`), and its `id` field is the first half of the key.
  - Scopes are never checked.
  - The item-name DB build loses its last chunk and matches names to ids by position (`GWBotSetup.py:22-31`).
  - The coins→gems branch divides a gem count by 10000 (`WebUtils.py:657-664`). 100,000 copper buys about 20 gems at current rates (21 on 2026-11-29), not "0.002".
- **No LICENSE, all commits are the owner's.** Reuse is moot.

### The GW2 API today (sources in Appendix B)

- **Auth.** `Authorization: Bearer <key>` or `?access_token=`; both work [A2][A3]. Fritz uses the header only.
- **Key shape.** 72 characters: 64 hex digits in the pattern 8-4-4-4-20-4-4-4-12 (two GUIDs joined). Case-insensitive: a lowercase key of that shape is treated as well-formed. tokeninfo `id` is the first 36 characters [A6][A12]. Subtokens are three-part JWTs (`eyJ….eyJ….…`) whose payload carries a `permissions` list [A5].
- **Scopes.** `account` (always), `builds`, `characters`, `guilds`, `inventories`, `progression`, `pvp`, `tradingpost`, `unlocks`, `wallet`, `wvw`. They are fixed when the key is created, and everything is read-only. Deleting the key at account.arena.net/applications revokes it at once [A3].
- **Status codes.** The 400 and 401 rows were probed live on 2026-11-29; the 403 row is from arenanet/api-cdi#654 (2019) and needs the real-key probe.

  | Request | Status | Body |
  |---|---|---|
  | Well-formed but unknown or deleted key | **400** | `invalid key` |
  | Malformed or missing key | **401** | `Invalid access token`; `Unauthorized` on newer endpoints such as the Wizard's Vault and the legendary armory |
  | Valid key without the scope | **403** | `requires scope <x>` [A12] |
  | Some accounts, on every key | 400 | `ErrBadData` [A11] |
  | Too-small gem or coin exchange amounts | 400 | `too few gems` / `too few coins` |
  | Zero or negative exchange amounts | 400 | `ErrBadParam` |

  Valid keys sometimes get "invalid key" at random, and ArenaNet's advice is to "keep retrying the key at a later time or in intervals instead of just marking it as invalid" [A4].
- **tokeninfo** returns `id` (**the first half of the key**), `name` (unescaped, may hold HTML or JS), `permissions` and `type` (`APIKey` or `Subtoken`) [A6]. Only `permissions` and `type` may be kept.
- **The account** has a persistent GUID `id`; the wiki says not to key on `name` [A7]. `world` is now only the legacy home world [A3]. Schema 2024-07-20 moved `wvw_rank` to `wvw.rank` and added `wvw.team_id` [A10]. A team id is not in `/v2/worlds` (404); it resolves only through `/v2/wvw/matches/overview?world=<team_id>` [A2].
- **Dailies.**
  - `/v2/achievements/daily` returns 503 "API not active" and is `active:false` in the route index [A1][A2].
  - The generic dailies became the Wizard's Vault: `/v2/account/wizardsvault/{daily,weekly,special}`, which need **account + progression** [A8]. Those endpoints refresh only after the player logs in and are cached for 60 minutes [A11], so they are "as of your last login".
  - Some category dailies are still public with a `tomorrow` list, via `/v2/achievements/categories` [A2][A13]: 88 Daily Fractals, 321 Daily End of Dragons, 475 Daily Raid Bounties (and the Living World ones, 238, 243, 330).
  - **Festival daily categories come back all year**, with today and tomorrow lists and no "active" marker. Halloween (79) and Wintersday (98) both answered on 2026-11-29. So do weekly and bonus lists (262–282, 365, 367, 423, 464). Only an explicit allowlist is safe.
  - Daily AP still exists (Daily Completionist [A13]), as `daily_ap` and `monthly_ap` on `/v2/account` (progression) [A7].
- **Hero points are not available.** `/v2/characters/:id/heropoints` has returned `[]` for every character since End of Dragons, according to the wiki's API-bug note and gw2-api#56 [A9][A11].
- **Scopes by endpoint** [A9]:

  | Endpoint | Scopes needed |
  |---|---|
  | Equipment | builds + characters + inventories |
  | Legendary armory | unlocks + inventories |
  | Shared inventory slots | inventories |
  | Character bags | characters + inventories (`/v2/characters?ids=all` includes them) |
  | Home cats and nodes | progression + unlocks |

- **No item-name search.** `/v2/items?search=` and `?name=` are ignored [A2].
  - **Index size:** 74,527 ids in 373 pages at `page_size=200`. About 6 MB over the wire (gzip, which httpx asks for by default) and about 67 MB of JSON uncompressed, handled one 200-item page at a time.
  - **Tradeable items:** the `/v2/commerce/prices` id list (28,009 items, one request).
  - **Collection totals:** read `X-Result-Total` from `?page=0&page_size=1`.
- **Rate limit: per IP, burst 300, refill 5/s** [A4][A15], despite the `X-Rate-Limit-Limit: 600` header. Every user and the index job share one bucket.
- **Schema.** Pin `?v=2025-08-29T01:00:00.000Z`, the latest in `/v2.json`, as a query parameter. The `X-Schema-Version` header has an open CDN caching bug [A11]. Enums can grow without a schema bump [A4].
- **No library to adopt.** PyPI `gw2api` is 1.1.4 from 2017; `therealbill/gw2-mcp` is Go and AGPL-3.0 [A16]. A small `httpx` client is the right call; Fritz has httpx 0.28.1.

### Where Fritz would take it

- **Tools.**
  - The default set is 10 tools at about 1,900 schema tokens (`fritz_utils.py:135-137`).
  - Per-user closures (the schedule factories, `agent_tools.py:512-596`) are added only when `channel_id` and `schedule_manager` are both present (`mister_fritz.py:914-927`). Today that means only Discord messages.
  - The cache key is `(include_file_tools, channel_id, user_id, id(schedule_manager))` (`:947`), in a FIFO of 64 (`:1562-1563`) that is never cleared on `/forget`.
  - `skills/` is merged after `extra_tools`, so a skill would replace a closure of the same name (`agent_tools.py:658-660`).
- **History.**
  - `THREADS_PER_CHANNEL` defaults to off (`fritz_utils.py:692`), and `thread_id_for` then returns the bare identity (`:1024-1025`). One LangGraph thread therefore holds a user's DMs, guild @mentions, `/voice`, scheduled jobs and any linked web chat.
  - The executor replays the history window to the model on every turn (`mister_fritz.py:1062-1071`).
- **Identity.**
  - `ask_stuff` resolves `IDENTITY_LINKS` once (`mister_fritz.py:1269`) and puts the resolved id in `metadata` (`:1297`), which reaches `agent_config` and every callback (`:1094`).
  - `resolve_identity` is one hop (`fritz_utils.py:845-848`).
  - Two surfaces already arrive resolved and so take a second hop under a chain: the web chat (`admin_panel.py:683`, then `:1269`) and reminders booked in conversation. `validate_config` already warns about both (`fritz_utils.py:965-1000`).
  - `forget_all` deliberately does **not** resolve: each operation resolves at its own entry (`privacy.py:398-401`, `forget_alias` at `:425-431`), and `export_user_data` likewise (`:443-446`).
- **Surfaces.**

  | Surface | `ask_stuff` call | Private? | Identity proven by |
  |---|---|---|---|
  | Discord message | `main_discord.py:568-577`; DMs at `:460` | DM yes, guild no | Discord |
  | Discord `/voice` | `bot_commands.py:984-988` | no (plays in a guild voice channel, or posts the audio to the channel) | Discord |
  | Telegram | `main_telegram.py:75-78`, `:105-108` | private chat yes | Telegram |
  | Web chat | `admin_panel.py:1063-1074` | per session | **a shared password and a typed name** (`admin_panel.py:655-660`) |
  | Desk | `companion_api.py:814` | yes | `COMPANION_TOKEN` |
  | Scheduler | `scheduler.py:258-267`, as the schedule's creator | depends on where it posts | the creator's earlier turn |

- **Slash commands.**
  - `tree.sync()` runs globally on every `on_ready` (`main_discord.py:331-341`). A sync failure is only printed (`:340-341`).
  - Groups set `contexts` and `installs` on the Group, because subcommands drop them (`bot_commands.py:1198-1211`, `:1460-1465`).
  - `/help` is static and ephemeral (`:908-939`).
  - The ephemeral guard to copy is `_require_admin` (`:349-364`).
  - Discord caps descriptions at 100 characters, and discord.py does not check explicit ones. `/forget all`'s description is already 85 (`:784`).
  - The docs test finds groups by AST (`tests/test_docs_match_the_code.py:134-160`), and the README slash table must list each group (`:178-187`).
- **Logging.**
  - `init_logging` puts one handler on root (`observability.py:82-90`).
  - `client.run(DISCORD_BOT_TOKEN)` passes no `log_handler` (`main_discord.py:647`). discord.py then gives the `discord` logger its own handler at INFO (venv `discord/client.py:920-926`, `discord/utils.py:1380-1392`). That keeps `gateway.py:509`'s DEBUG payload dump off today, but writes every `discord.*` record through a handler no root filter sees.
  - uvicorn keeps its own logging config (`admin_panel.py:1638-1647`).
  - `_JsonFormatter` formats `exc_info` itself (`observability.py:64-65`).
- **Storage.**
  - `fritz.db` runs in WAL mode (`workspace_store.py:33`), and a lazy `_init_db` is the house style (`:27-42`).
  - `cryptography` 46.0.3 is pinned (`requirements.txt:124`) but arrives only transitively, through `msoffcrypto-tool` (`pyproject.toml:64`) and unstructured → unstructured-client (`requirements.txt:383-384`). `keyring` is not installed.
  - Every new top-level module must be in `py-modules` (`pyproject.toml:188`, `tests/test_packaging.py:223-233`).
  - `brain_lock` locks only the Chroma store (`brain_lock.py:78-105`), because embedded Chroma is unsafe from two processes.
- **Settings.**
  - The house pattern is `RELAY_ENABLED` (`fritz_utils.py:281`) and `COMPANION_ENABLED` (`:345`), checked in `validate_config` (`:1222`).
  - Settings are declared in one batch ahead of the code, each with a "does nothing yet" warning until it is live. See `GOOGLE_MCP_ENABLED`, defined at `fritz_utils.py:366`, with the rationale at `:331-344` and the warning at `:1408-1413`.
  - Every setting needs a README row and a `.env.example` line (`tests/test_docs_match_the_code.py:96-114`). The scan treats any SCREAMING_CASE first argument or `os.environ` subscript in a top-level module as a setting (`:27`, `:46-62`), except the `NOT_SETTINGS` list (`:29-36`).
  - `load_dotenv()` reads the repo-root `.env` (`fritz_utils.py:14`), which compose also uses (`docker-compose.yml:18`).
  - `tests/test_deployment_state.py` lists mounted state in `STATE_PATHS` (`:38-47`) and unmounted state as comments, with reasons (`:60-65`).
- **Tests that pin interfaces G-slices touch.**
  - `tests/test_companion_api.py:242-249` holds `FakeAskStuff` to `ask_stuff`'s exact signature.
  - Three tests pin `forget_all`'s result keys: `tests/test_privacy.py:406-420`, `tests/test_relay_privacy.py:866-897`, and `tests/test_bot_commands.py:940-942` (through `_forget_all_report`, which reads `result[key]`, `bot_commands.py:300-320`).
  - `tests/test_discord_commands.py:390`, `:481` assert one `add_cog`.
- **CI.** It runs the Python suite on ubuntu only (`.github/workflows/ci.yml:31`); the Windows job builds the desktop app (`:105-112`). `tests/conftest.py:72-84` sandboxes only env-configured paths.
- **Privacy.**
  - `forget_all` operations: `privacy.py:402-413`.
  - `export_user_data` sections: `:456-463`.
  - `/forget all` copy: `bot_commands.py:281-291`, `:792-803`; description `:784`.
  - The admin page's delete-all confirmation lists the data kinds too (`admin_templates/user_detail.html:142`).
  - `/export` sends the whole dict as JSON (`bot_commands.py:814-817`).

### How a GW2 key would leak today

Each row names the slice that closes it.

| # | Path | Evidence | Closed by |
|---|---|---|---|
| 1 | A key pasted into a turn is checkpointed as a HumanMessage | `mister_fritz.py:1318-1321` | G1 |
| 2 | …logged at DEBUG as the prompt, and pretty-printed | `:1290`, `:1344-1347` | G1 |
| 3 | …sent to memory extraction (cut at 600 characters, so a 72-character key survives), and `save_memory` is a default tool | `:1382-1383`, `agent_tools.py:144-163`, `:653` | G1 |
| 4 | …recorded on the desk card | `companion_api.py:677` | G1 |
| 5 | A relayed DM reply (typed, or through the [Reply] form) and a `/tell` body are stored and handed to another person without reaching `ask_stuff` | both relay paths go through `relay_router._answer_relay` (`relay_router.py:152`, `:157`, `:803`); `relay_store.py:183`; `/tell` `bot_commands.py:1213-1221`, `:1252` | G1 |
| 6 | A `/schedule add` prompt and description are stored, echoed, and listed back. The prompt is also shown to the model by `list_my_schedules` and replayed into `ask_stuff` on every fire | `bot_commands.py:610-642`, `:663-668`; `agent_tools.py:529`; `scheduler.py:258-259` | G1 |
| 7 | `/voice` posts the user's text into the channel ("Playing voice for: '…'") after a public defer | `bot_commands.py:970`, `:1013` | G1 |
| 8 | `discord.*` records go through discord.py's own handler, uvicorn's through its own, and JSON logs format exceptions themselves. A root filter sees none of them. And if anyone lowers the `discord` logger, `gateway.py:509` dumps every raw payload, the modal submit included | `main_discord.py:647`; venv `discord/client.py:920-926`; `admin_panel.py:1638-1647`; `observability.py:64-65` | G1 |
| 9 | A key in a URL is logged by httpx at INFO and copied into `raise_for_status` text | venv `httpx/_client.py:1025`, `httpx/_models.py:809-816` | G2 |
| 10 | Exception text lands in the admin overview, the model, the logs, Discord replies, the audit log and channel posts | `observability.py:124-128`, `:146-147`; `mister_fritz.py:1491`, `:1525-1527`; `bot_adapters.py:161-162`; `companion_api.py:820-822`; `admin_panel.py:1094-1095`; `scheduler.py:273` | G2 |
| 11 | The audit log writes every field verbatim; `tool.*` names become Prometheus labels | `observability.py:350-356`, `:111-112` | G2 |
| 12 | The obvious places for an encryption secret, next to `fritz.db` or in `.env`, are both the repo root, inside the OneDrive-synced Documents folder | `fritz_utils.py:14`, `:73`, `:470`; `.gitignore:9`, `:164` | G2 |
| 13 | The web chat's name is self-asserted, so a web name linked to a registered identity would hand that key to anyone with the chat password | `admin_panel.py:655-683` | G5 |
| 14 | A registered user's GW2 data could be posted publicly: through tools in a guild channel, `/voice` or a scheduled channel post, **or through replayed history** on the shared thread | `mister_fritz.py:903-912`, `:1062-1071`; `fritz_utils.py:1024-1025`; `scheduler.py:231-283` | G5 |

---

## Design

### What carries over

43 commands become **four tools and about 12 `/gw2` subcommands**. Per command, see Appendix A. The model is gpt-oss-20b, and the repo already notes it "gets arguments wrong far more often than tools break" (`mister_fritz.py:1473-1475`). A small set with strict enums is the point.

| Group | Old commands | New home | Scopes |
|---|---|---|---|
| Account | accountinfo, name, fractals, wvw, world, dailyap | `gw2_account("summary")`, `/gw2 account` | account; progression for fractal level, `wvw.rank` and daily AP |
| Characters | characters, equip | `gw2_account("characters" \| "equipment", character=)`, `/gw2 characters`, `/gw2 equip` | characters; equipment needs builds + characters + inventories |
| Find an item | findall, bank, materials, inventory, item | `gw2_find_item(name)`, `/gw2 find` | each location on its own scopes (§ Tools) |
| Wallet | wallet, currencies | `gw2_wallet(currency)`, `/gw2 wallet` | wallet |
| Prices | price, coins, gems | `gw2_prices(...)`, `/gw2 price`, `/gw2 exchange` | public, but still gated |
| Collections | dyes, skins, minis, gliders, mailcarriers, finishers, outfits, recipes, titles, nodes, cats | `gw2_account("unlocks", kind=)`, `/gw2 unlocks` | unlocks (+progression for nodes and cats) |
| Progress | mastery | `gw2_account("progress")` | progression |
| Dailies | dailies | `gw2_account("vault")`, `/gw2 vault` | account + progression; the allowlisted category dailies are public |
| Key | register, permissions | `/gw2 register`, `/gw2 status`, `/gw2 forget`; never tools | — |
| Dropped | achievements, hp, continents, races, professions, dungeons, raids, cathint, quaggans, wiki | — | a bare count; hero points return `[]`; static trivia; novelty; `search_web` covers the wiki |

### The gate

**One helper, three gates.** GW2 tools join the per-user tool assembly that desk_note (PR 13 commit 3) and `owner_only_tools` (plan 14 PR 15, `14-desktop-companion-build.md:467`) also use. Whichever lands first creates the helper. GW2 tools are offered on a turn only when **all** of these hold:

1. `GW2_ENABLED` is on, and the user's `gw2_keys` row is `active` with a `secret_id` that matches the loaded secret. Fail closed: a missing or rotated secret means no tools.
2. **The surface allows it.** Discord, Telegram, the desk and the scheduler do. The web chat does only with `GW2_WEB_ENABLED`, because its identity is not proven (leak #13). An unknown surface never does.
3. **The context is private, or `GW2_IN_PUBLIC` is on.**
   - Private: a Discord DM, a Telegram private chat, the desk, the web chat.
   - Not private: a guild channel, `/voice` (it posts into the channel), a scheduled job unless every sink ready for it is a DM or a desk.

`ask_stuff` gains keyword arguments `surface: str | None = None` and `private: bool = False`. Each adapter sets them, and they are copied into `metadata`. The defaults fail closed. `MessageSource` is left alone (see the Verdict).

```python
# inside the shared per-user helper, called from the executor
gw2 = None
try:
    if fritz_utils.GW2_ENABLED and user_id:
        row = gw2_store.status(user_id)                    # resolved id; no decrypt
        if row and row.usable(secret_box.current_id()) and gw2_tools.gate(surface, private):
            added = gw2_tools.make_gw2_tools(user_id, row.permissions)
            tools.update(added)
            gw2 = (row.rev, frozenset(added))
except Exception:
    METRICS.increment("gw2.gate_failed")                   # no tools, never a failed turn
    gw2 = None
cache_key = (include_file_tools, channel_id, user_id, id(schedule_manager), gw2)
```

**The cache key holds every gate's outcome.** The repo's rule is that the key holds exactly what the closures capture (`mister_fritz.py:939-946`).
- The factory captures `permissions`, which `rev` stands for. The tool names are in the key too, so the helper's contribution is a tuple of what it decided.
- A denied gate gives `None`, which is exactly the no-GW2 key. That keeps a private agent from serving a public turn on surfaces with no `channel_id` (the desk, the scheduler, Telegram, `/voice`).
- **Invariant for every future gate in the helper:** a decision that changes the tool set must change the key.

**`rev` is monotonic and lives in the database.** It comes from a one-row `gw2_meta(next_rev)` counter, bumped in the same transaction as every `set`, `forget` and `mark_rejected`. A per-row counter would restart after forget-then-register and hit the stale cached agent. The host command is another process, so the counter cannot live in memory. Tool bodies also re-read `status()` when called, so a forget is honoured inside a cached agent.

**History follows the gate.** On every turn where the GW2 gate is closed (not registered, surface not allowed, or not private), the executor drops two kinds of message from the history window before it builds the model's input:
- every AIMessage marked `additional_kwargs["gw2"] = True`;
- the HumanMessage just before each one.

That keeps a DM wallet answer out of the next guild @mention on the same thread (leak #14). The marked messages stay in the checkpoint, and `/forget conversation` clears them.

**No public-context hint.** An earlier draft added a turn note for registered users in public channels ("offer to answer in a DM"). It is dropped: Fritz saying that in a guild would tell the channel who has linked a GW2 account.

**Never deliver GW2 through `skills/`.** The loader is process-global and merged into every tool set (`agent_tools.py:475-507`). G5 also guards `get_conversation_tools_description` so that a skill can never replace a same-named extra tool.

### Discord

Discord does not let a bot hide a slash command from one user. Per-command permission overwrites need a Bearer token from a user, not a bot token [D1]. So:

- **One group, `/gw2`**, declared like `relay`: `contexts` and `installs` on the Group, description "Guild Wars 2 — opt in with /gw2 register". About 12 subcommands, under the 25 cap. The group description is how unregistered users discover the feature.
- **`/gw2 register`, `status` and `forget` always work.** Every data subcommand starts with `if not await _require_gw2(interaction): return`, modelled on `_require_admin`. Without a key it replies ephemerally: "Register your key first with /gw2 register." Avoid the `CheckFailure` route, whose generic copy says "not available to you. One does have standards." (`bot_commands.py:110-113`).
- **`/help` is per-user, but only once registered.** A user with a row sees a "Guild Wars 2" field. A user without one sees `/help` exactly as today.
- **Replies are ephemeral by default**, with a `share:` option. Character names get autocomplete from a 10-minute per-user cache, because autocomplete has 3 s and cannot defer (`bot_commands.py:1490-1495`).
- **Conditional cog.** It is added with the same `get_cog` reconnect guard as `main_discord.py:315-317`, only when `GW2_ENABLED` is on.
- **Strict hide, not for v1.** A role-restricted `/gw2` with Fritz granting the role would make opt-in public: roles are visible to the whole guild. It also needs Manage Roles and works in guilds only.

### Other surfaces

- **Telegram.** No command layer today (`main_telegram.py:135-136`). Tools gate through the executor once the Telegram id is linked to a registered identity, in private chats only. Per-chat command menus (`setMyCommands` with `BotCommandScopeChat` [T1]) are G8. **No Telegram registration:** it would mean a key typed into a chat.
- **Web chat.** No registration, ever, on a self-asserted identity. A linked key is used only with `GW2_WEB_ENABLED`, and `validate_config` warns when it is on, naming `CHAT_PASSWORD` as the only proof of who is typing. Real per-user web auth is DECISIONS #2's invite tokens.
- **Desk.** Tools come through its link (the desk passes its own unresolved id, `companion_api.py:814`). It is the owner's main surface. v1 registers through the host command; a token-gated Settings form is G8.
- **Scheduler.** It runs as the schedule's creator (`scheduler.py:231-238`, `:256-267`), subject to the private-context rule.

### Key handling

**Two ways in, both of which prove who is registering:**

1. **Discord: `/gw2 register` opens a Modal.**
   - `send_modal` must be the first response, with no defer before it.
   - One `TextInput` with `min_length=72`, `max_length=100` (`discord/ui/text_input.py:125-126`). Exactly 72 would cut a paste that has a leading space.
   - On submit: strip whitespace, apply the strict case-insensitive key regex, `defer(ephemeral=True, thinking=True)`, validate, store, then reply ephemerally with the account name, the scopes granted and the scopes missing. **Never echo the key.** API keys only in v1; subtokens are not accepted.
2. **Host: `python gw2_store.py register <identity>`** (and `status`, `forget`, and `probe`; see § Experiments).
   - It reads the key with `getpass`, so it is never echoed or put in shell history.
   - Shell access to the host is the strongest proof of identity Fritz has. It is how a `main_local` deployment registers.
   - **Safe beside a running brain:**
     - It `chdir`s to its own directory before importing `fritz_utils` (`DB_NAME` is CWD-relative, `fritz_utils.py:73`).
     - It opens the database with `mode=rw`, never creating one, and prints the absolute path it used.
     - It imports only `fritz_utils`, `secret_box`, `gw2_client` and `gw2_store`: never Chroma, `storage` or `document_engine`. An import test pins that.
     - `forget` calls `gw2_store.forget` only, not `privacy.forget_all`.
   - The running brain sees the new `rev` on its next turn.

**Validation**, the same for both:
1. The regex, with no network call.
2. `GET /v2/tokeninfo?v=…` with the Bearer header. Accept only `type == "APIKey"` with `account` in `permissions`. On 400 `invalid key`, retry once after 2 s before refusing [A4].
3. `GET /v2/account`: keep `id` (the GUID) and `name`.
4. Scopes:
   - Required: `account`.
   - Recommended: `characters`, `inventories`, `progression`, `unlocks`, `wallet`, and `builds` for equipment. Name any that are missing.
   - Warn about granted scopes Fritz never uses (`tradingpost`, `pvp`, `guilds`, `wvw`), and suggest a dedicated "Mister Fritz" key with only what it needs.
   - Scopes are fixed when a key is made, so adding one later means a new key and a fresh registration.
5. **Never keep tokeninfo `id`** (half the key) or `name` (unescaped). Keep `permissions` and `type` only.

**Storage: `gw2_store.py`, table `gw2_keys` in `fritz.db`,** plus `gw2_meta(next_rev)`. Lazy `_init_db` on the first write only; nothing creates the tables while `GW2_ENABLED` is off.

| Column | Holds |
|---|---|
| `user_id` (PK) | The resolved identity |
| `typed_id` | The id as typed, matched like relay's `_mine` rule (`relay_store.py:809-821`) |
| `ciphertext` | Fernet token of `{"owner": user_id, "key": raw}`. Decrypting checks `owner` |
| `secret_id` | Which secret encrypted it (first 8 hex of the secret's sha256) |
| `key_hint` | Last 4 characters |
| `account_guid`, `account_name` | From `/v2/account` |
| `permissions` | JSON list |
| `status` | `active` or `rejected` |
| `rev` | From `gw2_meta`; part of the agent cache key |
| `fail_count`, `first_fail_at` | For the re-check policy below |
| `created_at`, `updated_at`, `checked_at` | Timestamps |

**Who resolves:**
- `register`, `status`, `_require_gw2` and `/help` resolve once at their entry.
- `forget_gw2` and `export_gw2` are privacy entry points: like `forget_alias`, they take the unresolved id and resolve once themselves. They match `user_id = resolved OR typed_id = typed`. `/gw2 forget`, the host `forget` and `forget_all` all pass the unresolved id.
- `status()` and `key_for()` take an id that is already resolved (the executor's).
- Tests cover a chained link (A→B, B→C) on every one of these.

**The secret (`secret_box.py`, Fernet):**
- **Precedence.** `GW2_KEY_SECRET` from the environment when set and non-empty (containers). Otherwise, on Windows, the DPAPI file. Otherwise none, and GW2 stays off with `validate_config` saying why.
- **Containers.** Set `GW2_KEY_SECRET` through the k8s Secret (`infra/k8s/secret.yaml`) or the host environment, not in compose's `environment:` block (compose already reads `.env` through `env_file`).
  - `.env.example` comments it "containers only; never in a `.env` beside `DB_NAME` or under a synced folder".
  - `validate_config` warns when it is set in the repo's `.env`.
  - Any string works: the Fernet key is derived as urlsafe-base64(sha256(secret)), and `validate_config` warns under 32 characters.
  - `execute_command` children never see it (their env is an allowlist, `file_tools.py:399-418`).
- **Windows, locally.** A random secret, stored **DPAPI-protected** (`CryptProtectData` through `ctypes`, bound to the Windows user, no new dependency) at `%LOCALAPPDATA%\MisterFritz\gw2-secret.bin`. That is outside the synced repo and every workspace.
  - **Path:** a module attribute, not a setting. `LOCALAPPDATA` joins `NOT_SETTINGS` (`tests/test_docs_match_the_code.py:29-35`) with the reason "the OS per-user folder, not a knob". `tests/conftest.py` points the attribute into its sandbox, and a test asserts the suite never resolves the real path.
  - **Classification:** the file is listed in `tests/test_deployment_state.py`'s not-mounted comments (`:60-65`): Windows only, while containers use `GW2_KEY_SECRET`. Not in `STATE_PATHS`, whose entries must be mounted and importable from `fritz_utils`.
  - **Created once:** with `O_CREAT|O_EXCL`, re-read on `EEXIST`, so the brain and the host command can never mint two.
  - **Never cached as missing:** `secret_box` caches only a successful load and re-reads the file while it holds none. So a secret made by the host command is seen by the running brain on its next turn.
- **A lost secret** (a new Windows profile, a reinstall) leaves rows nobody can decrypt. When no row decrypts with the loadable secret, a registration may mint a new one. It does so in the same transaction that marks those rows `rejected` and bumps their `rev`, with an audit line. Never otherwise.
- **Threat model, written down.** This protects copies of the database: backups, a synced folder, `read_file` on `fritz.db`. It does not protect against code running as the bot's own Windows user. Any admin with a workspace can run `python` through `execute_command`, which is not confined to the workspace (`fritz_utils.py:552-556`) and inherits `LOCALAPPDATA` (`:564-568`). That is enough to read both files and call DPAPI. GW2 keys are read-only, so a stolen key exposes account data but cannot move items or gold [A3].

**Rotation and removal:**
- Every `gw2_store` connection sets `PRAGMA secure_delete=ON`.
- **Registering again** validates, replaces the row, bumps `rev`, and then checkpoints as below, so the old key's ciphertext does not linger in freed pages.
- **`/gw2 forget`** and the host `forget`:
  1. `DELETE`.
  2. `PRAGMA wal_checkpoint(TRUNCATE)`. Read its `busy` column (as `scheduler.py:551-553` does) and retry briefly. If another connection keeps it busy, record `gw2.forget.wal_busy` and do not claim the WAL is clean.
  3. The reply says that deleting the key at account.arena.net/applications is the only real revocation, because a backup plus the secret can recover it.
- **A data call that gets 400 `invalid key`** keeps the row `active` and records the failure. While failing, tools answer "ArenaNet isn't accepting your key just now".
  - Tokeninfo is re-checked with backoff on later turns: 1 min, 10 min, 1 h, 6 h.
  - Only failures spanning at least 24 h set `rejected`, bump `rev` and tell the user once.
  - The ciphertext is kept, so a later success restores `active` without re-registering [A4].
- **A 403 `requires scope X`** comes back as a sentence naming X.
- **400 `ErrBadData`** gets "ArenaNet's API is failing for this account; try a new key later", and never counts as a failure.

**`/forget` and `/export`:**
- **`forget_all`** always returns a `gw2_key_dropped` entry, `True` only if a row was deleted. `forget_gw2` touches nothing when the table does not exist.
- **`_forget_all_report`** renders the GW2 line through `.get` and only when the value is `True`. The `/forget all` warning names GW2 only for a user with a row. The three fixtures that pin the result keys are updated (§ Current state).
- **The `/forget all` description** is global, fixed at sync. It names GW2 only when `GW2_ENABLED` is on, stays at 100 characters or fewer (for example "…workspace, relays, GW2 key (blocks kept)"), and a test asserts the length.
- **The admin delete-all confirmation** (`admin_templates/user_detail.html:142`) follows the same row rule.
- **`export_user_data` gains a `gw2` section:** registered, key hint, permissions, status, account name, account GUID, dates. It never holds the key, the ciphertext or tokeninfo `id`. An export that quietly omits held data misleads its reader (`privacy.py:473-475`). Masking happens **in the store**, because `/export` sends the whole dict as JSON.

### Leak paths: the mitigations

The numbers refer to the table in § Current state.

- **#1–#7, pasted keys (G1).** `fritz_utils.secret_shaped(text)` recognises two shapes:
  - **a GW2 key,** case-insensitive, with whitespace allowed only next to the hyphens, never inside a hex run. So two ordinary UUIDs separated by a space do not match.
  - **a GW2 subtoken:** a three-part JWT whose middle segment decodes to JSON with a `permissions` list of GW2 scope names. Other JWTs, which are routine in coding help, pass.

  **Where it runs:**
  - at the top of `ask_stuff`, before the DEBUG line;
  - in the companion before `record_exchange`;
  - in `relay_router._answer_relay`, which covers both the typed reply and the [Reply] form;
  - in `/tell`;
  - in `/schedule add`, on the prompt and the description;
  - in `/voice`, before its defer, with an ephemeral refusal.

  **What it does:** returns a fixed reply without running the model, checkpointing or extracting: *"That looks like a Guild Wars 2 API key, sir. I have not kept it. Please delete it at account.arena.net/applications and make a new one."* The `/gw2 register` pointer is added in G4, once the command exists.

  **In a guild channel:** try `message.delete()` when Fritz has Manage Messages, only on a strict, whitespace-free match, and say whether it worked.

  **Never auto-register a pasted key.** Screenshots are not covered.
- **#8, logging (G1).**
  - **Redact at record creation:** a `logging.setLogRecordFactory` wrapper masks the key pattern and any `eyJ….….…` token in the formatted message (`msg` set, `args` cleared) and stores a masked `exc_text`. Every handler then sees masked records: root's, uvicorn's and any library's. `_JsonFormatter` uses `exc_text` when present. False positives here cost nothing, so all JWTs are masked.
  - **Make discord log only through root:** `client.run(DISCORD_BOT_TOKEN, log_handler=None)`.
  - **Pin `discord.gateway`, `discord.http` and `httpx` at INFO or above** in `init_logging`, whatever `LOG_LEVEL` says. Those pins become load-bearing once discord inherits root's level.
- **#9, keys in URLs (G2).** Bearer header only, set per request and never as a client default. Never call `raise_for_status`.
- **#10, exception text (G2).** Map responses by status plus body (§ HTTP) to Fritz's own fixed-text exceptions, raised `from None`. Never raise `ValueError` carrying request detail. Let timeouts and transport errors propagate, so `ToolRetryMiddleware` retries them (`mister_fritz.py:1428-1429`).
- **#11, audit and metrics (G2).** GW2 audit lines carry only event, user, scope count and result. Metric names are fixed (`gw2.*`); never an account, user or URL in a label.
- **#12, the secret's location (G2).** As in § Key handling.
- **#13, web identity (G5).** `GW2_WEB_ENABLED`, off by default.
- **#14, public contexts and history (G5).** The private-context gate and the history filter.
- **Tool arguments.** No `key`, `token` or `user_id` parameter on any tool. `key_for(user_id)` is called inside the body, never at build time, because cached agents outlive `/forget`. The key never goes into `metadata` or the cache key.
- **Checkpoints.** Inner tool messages are not checkpointed; the executor returns only the final AIMessage (`mister_fritz.py:1186-1189`). G5 pins that with a sentinel test.

### Memory

Extraction is one of three ways into Chroma:
- extraction itself;
- the summariser, which feeds the checkpointed transcript, GW2 answers included, to `add_memory` and the profile (`mister_fritz.py:306-332`, `:464-500`);
- `save_memory`, which the model can call in the same turn.

The proposed default (owner question 7):
1. The executor sets `_TurnFlags.gw2_ran` from its own ToolMessage scan (`:1175-1181`), the way `interrupted` is set (`:1155-1157`). A cached closure cannot set per-turn flags.
2. Extraction is skipped on those turns.
3. The returned AIMessage carries `additional_kwargs["gw2"] = True`. `summarize_conversation` filters flagged AIMessages out of its snapshot (`mister_fritz.py:477`) before `_summarize_and_profile` sees them. The same flag drives the history filter (§ The gate).
4. `save_memory` stays: "remember my main is a necromancer" is the user's choice. *Changed after the G5 live re-run: it refuses on GW2 turns (G5, commit 4).*
5. `/gw2 forget` says plainly what it does not touch.

### Tools

`make_gw2_tools(user_id, permissions)` and `gate(surface, private)` live in `gw2_tools.py`, with `user_id` first like the schedule factories. Each tool:
- uses `@tool(parse_docstring=True)` with `Literal` enums;
- is wrapped in `time_tool("gw2_…")`;
- gets a `TOOL_NOTICES` entry (`mister_fritz.py:519-538`).

| Tool | Signature | Offered when | Notes |
|---|---|---|---|
| `gw2_account` | `(what: Literal["summary","characters","equipment","vault","progress","unlocks"], character: str = "", kind: Literal["dyes","skins","minis","gliders","mailcarriers","finishers","outfits","recipes","titles","nodes","cats"] \| None = None)` | always (once registered) | See the section list below |
| `gw2_find_item` | `(name: str)` | `inventories` | Index lookup (up to 10 ids), then one flat set of calls, each location on its own scopes (below). Locations it skipped are named |
| `gw2_wallet` | `(currency: str = "")` | `wallet` | Non-zero balances, the top 10 plus any named currency; copper shown as `12g 34s 56c` |
| `gw2_prices` | `(item: str = "", gold_to_gems: int = 0, gems_to_gold: int = 0)` | always (once registered) | Batched `commerce/prices?ids=` plus `commerce/exchange/*`. Amounts ≤ 0 are refused before any call; "too few" answers say so; the coins maths is fixed |

**`gw2_account` sections.** Each checks its own scopes **at call time** and names any that are missing instead of failing.
- **`summary`:** daily AP left, and the WvW matchup colour from `wvw/matches/overview?world=<team_id>`, never the raw team id.
- **`vault`:** the Wizard's Vault (account + progression), labelled "as of your last login; up to an hour old". Plus today's and tomorrow's dailies from an **allowlist** of categories (88, 321, 475; Living World optional), pinned by a test. Festival categories are left out until there is a signal that a festival is running.
- **`progress`:** mastery points (progression).
- **`unlocks`:** "1,234 of 10,689 skins" from `X-Result-Total`.
- Character names are URL-encoded.

**`gw2_find_item` locations and their scopes:**
- bank, materials and shared slots: inventories;
- bags: characters + inventories, via `characters?ids=all`;
- equipped gear: builds + characters + inventories;
- legendary armory: unlocks + inventories.

**Cost.** About 0.8–1k schema tokens, for registered users only. One tool per old command would cost 8–9.5k.

**Output.** Summarised in Python:
- ids resolved to names, counts aggregated;
- "…and N more" when trimming;
- a hard cap of 3,000 characters as a module constant, not a setting. The middleware truncates nothing today (`mister_fritz.py:1553-1557`).

### HTTP client, rate limit, caches

- **`gw2_client.py`.** A synchronous `httpx.Client` shaped like `_HTTP_CLIENT` (`agent_tools.py:42-46`). Tools run on pool threads; slash commands go through `run_blocking`.
  - `?v=2025-08-29T01:00:00.000Z` on every call.
  - `ids=` in batches of at most 200; `page_size` from 1 to 200.
  - **Status mapping:**

    | Response | Means |
    |---|---|
    | 400 `invalid key` | key not recognised (re-check policy) |
    | **any 401** | key not recognised, whatever the body |
    | 400 `ErrBadData` | ArenaNet failing for this account |
    | 403 `requires scope X` | X missing, parsed from the text |
    | 400 `too few gems` / `too few coins` | amount too small to exchange |
    | 400 `ErrBadParam` on `commerce/exchange` | invalid amount |
    | any other 400 | a client bug, logged with fixed text |
    | 206 | a partial result |
    | 404 | all ids invalid |
    | 429, 502, 504, and any 503 other than `API not active` | retry once, with backoff |
    | 503 `API not active` | the endpoint is disabled; do not retry |

- **Rate limit.** One process-wide, thread-safe token bucket at 250 burst and 4/s, under ArenaNet's 300 and 5/s. The index job takes at most 2/s and yields to interactive calls.
- **Item index (`gw2_items.py`).** Table `gw2_items(id, name, tradeable)` in `fritz.db`, about 2–3 MB.
  - **The brain owns the job.** It starts or resumes at brain startup when `GW2_ENABLED` is on and any usable row exists, and lazily on the first `gw2_find_item` or `gw2_prices` call while the index is incomplete. Never from registration, which may happen in the short-lived host command.
  - **Size:** 373 pages, about 6 MB over the wire, about 3 minutes at 2/s.
  - **Refresh:** when the `/v2/build` id changes, diff the `/v2/items` id list and fetch only new ids in batches of 200.
  - **Tradeable:** membership in the `/v2/commerce/prices` id list.
  - **Ranking:** exact, then prefix, then substring; tradeable first.
  - Misses are filled through `items?ids=`.
- **Process caches.** `currencies?ids=all` (79) and collection totals for 24 h; prices for 120 s (their `Cache-Control`).
- **Per-user cache.** Only the character-name list, for autocomplete, for 10 minutes; dropped on register and forget.

---

## Prerequisites

### P0: PR 13 is complete. (no code) *Done.*

PR 13 landed, and every line in this plan was re-cited on 2026-12-08. Only `mister_fritz.py`'s block moved (now `:914-947`); `privacy.py` and `bot_commands.py` are unchanged since `fb77712`.

### P1: one per-user tool helper. *Done.*

PR 13 commit 3 made it for desk_note, and plan 14 PR 15 added Google's tools: `_per_user_tools` (`mister_fritz.py:865-892`). Its cache-key contribution, `decided`, is today the tool names; G5 adds the GW2 outcome to it (§ Re-checked against master).

## The PR sequence

Each slice is one commit, or a few, to master, reviewed before push.

### G1: keys never reach the chat or the logs (S–M). Useful on its own.

- **Files:**
  - `fritz_utils.py`: `secret_shaped`.
  - `mister_fritz.py`: the `ask_stuff` short-circuit, before `:1290`.
  - `companion_api.py`: skip `record_exchange`.
  - `relay_router.py`: `_answer_relay`.
  - `bot_commands.py`: `/tell`, `/schedule add` (prompt and description), and `/voice` before its defer.
  - `main_discord.py`: delete the guild message when permitted; `client.run(…, log_handler=None)`.
  - `observability.py`: the record factory, the logger pins, `_JsonFormatter` using `exc_text`.
- **Copy:** generic, with no `/gw2` yet.
- **Tests:**
  - `tests/test_mister_fritz.py`: a sentinel writes no HumanMessage, calls no extraction, leaves no DEBUG line.
  - `tests/test_companion_api.py`: no desk card.
  - `tests/test_relay_router.py` (typed reply), `tests/test_relay_buttons.py` ([Reply] form), `tests/test_tell_command.py`: refused, nothing reserved, no DM sent.
  - `tests/test_bot_commands.py`: `/schedule add` and `/voice` refused, with no non-ephemeral send.
  - `tests/test_discord_commands.py`: a key-shaped guild mention is deleted when permitted, and the reply says whether.
  - `tests/test_observability.py`:
    - under `LOG_LEVEL=DEBUG` and `LOG_FORMAT=json`, a sentinel in a `discord.*` record, a uvicorn record and an exception's text comes out masked;
    - a `discord.gateway` DEBUG record is dropped;
    - the run call passes `log_handler=None`.
  - Matching: lowercase, spaced-at-hyphens and fenced keys are caught; two space-separated UUIDs and a non-GW2 JWT pass.

*As built (G1).*
- `fritz_utils.secret_shaped(text, *, whole=False)` and `PASTED_KEY_REPLY`. `whole=True` counts only a key with no white space in it (and a subtoken): what a guild message must hold before Fritz deletes it. A subtoken is a JWT whose payload has a non-empty `permissions` list made only of GW2 scope names. The key pattern has no edges: a key with more hex run into it (pasted twice, or beside a word that starts a-f) still counts.
- `fritz_utils.mask_secrets` is the log mask: every key, spaced or not, and every JWT, ArenaNet's or not, become `[redacted]`. observability imports it inside `init_logging`, not at module scope, because fritz_utils reads `.env` on import.
- `ask_stuff` refuses first, before it resolves the identity or records the display name, and returns the usual dict (`interrupted` False).
- The relay checks the key before every other answer a reply can get (lapsed, gone, the sender's own copy, relaying off), so whoever pasted one is always told to replace it; `relay_router.PASTED_KEY` adds "Nothing was sent." `/tell` checks it straight after its ephemeral defer. `/schedule add` refuses ephemerally and makes no schedule. `/voice` refuses before its public defer.
- `main_discord.on_message` answers after the mention or DM gate and before the attachments, so no image or clip is saved and no turn runs. It names the delete failure by type only. A DM gets the refusal alone: Discord lets no bot delete a user's DM.
- The level pins are floors, wider than #8 asked: the whole `discord` tree at INFO (discord.py's own setup held it there, and `discord.webhook` logs each interaction token at DEBUG), `httpcore` at INFO, and `httpx` at WARNING, since it logs every URL at INFO (a Telegram bot token among them).
- `init_logging` installs the record factory and the level pins even when logging was set up before (pytest, or a host app), and only then returns early. The factory changes a record only when masking changes something; a record it cannot format is left as it was made.
- `/gen` and `/lore` are not refused: neither keeps nor echoes its text, and their INFO log lines are masked.
- Pasted-key refusals count as `pasted_key_refused`, a counter `/health` does not list.

### G2: the client, the secret box and the settings (M). No visible change.

- **Files:**
  - New `gw2_client.py` and `secret_box.py`.
  - `fritz_utils.py`: **all four settings in one batch**: `GW2_ENABLED`, `GW2_KEY_SECRET`, `GW2_IN_PUBLIC`, `GW2_WEB_ENABLED`. Each gets a "does nothing yet" warning until its slice; `GW2_KEY_SECRET` also gets the length and `.env` warnings, and an empty value counts as unset.
  - `pyproject.toml`: `cryptography>=46` declared directly; both modules in `py-modules`.
  - README settings rows and `.env.example` lines for all four.
  - `infra/k8s/secret.yaml`.
  - `tests/test_docs_match_the_code.py`: `LOCALAPPDATA` in `NOT_SETTINGS`.
  - `tests/test_deployment_state.py`: the not-mounted comment.
  - `tests/conftest.py`: the sandboxed secret path.
- **Tests** (`tests/test_gw2_client.py`, with `httpx.MockTransport` and the real status/body pairs):
  - the Bearer header is present; no `access_token` in any URL; `v=` is pinned;
  - batching; every row of the status mapping, including a 503 with another body;
  - the token bucket;
  - the sentinel is absent from caplog at DEBUG and from `last_error`.
- **Tests** (`tests/test_secret_box.py`):
  - a round trip; a wrong secret gives `None`;
  - a box that started empty sees a file another process wrote;
  - `O_EXCL` creation;
  - a lost secret with rows present mints a new one only together with marking those rows rejected;
  - the real path is never touched;
  - a Windows-only DPAPI round trip against the sandbox path (skipped on CI's ubuntu, run locally).

*As built (G2).*
- **`secret_box`.**
  - The file is `%LOCALAPPDATA%\com.divora.fritz\gw2-secret.bin` (§ Re-checked). Its DPAPI protection carries entropy of Fritz's own, so another program of the same user's cannot open it without that.
  - The Fernet key and the `secret_id` come from the secret through two labelled hashes, not one sha256. The plan's version would have put 32 bits of the key itself in every row.
  - `mint(before)` is the lost-secret rule. It makes a secret only when none loads. `before(new_id)` (the store's marking, G3/G4) runs first, so a failure makes nothing. A secret that loads is returned without calling it.
  - Another process's secret made since the look is refused (`FileExistsError`), never re-read, so the caller's transaction rolls back. A file that does not open is moved aside to `gw2-secret.bin.unreadable`, never overwritten. The new file is written whole and fsynced before `mint` returns, so a crash never leaves committed rows relying on a secret the disk lost; a short write leaves no file.
- **`gw2_client`.**
  - The errors are `NotAKey`, `KeyNotAccepted(status)`, `AccountFailing`, `ScopeMissing(scopes)`, `TooFew`, `BadAmount`, `NotFound`, `Disabled`, `Unavailable` and `Refused`, all `GW2Error(ValueError)` with fixed words and no slash.
  - `ScopeMissing` repeats only words that are GW2 scope names. Any other 400 or 403 is `Refused`, logged by status and the path's first two segments (`/v2/characters`, never a name).
  - A key with anything but `[A-Za-z0-9._-]` is refused before a request.
  - Redirects are not followed. A 5xx other than the busy ones, and an answer that is not JSON, are `Unavailable`, unretried.
  - The process caches (currencies, totals, prices) wait for the tools that use them (G5, G6), and so does the index job's slower lane (G6).
- **The settings.** `GW2_KEY_SECRET`'s `.env` warning reads the `.env` beside `fritz_utils` and its `.env.bak*` copies (never `.env.example`) and names the files, never the value. conftest moves `secret_box.SECRET_PATH` into the sandbox with a session fixture, after collection, so it imports nothing early.
- **Live (2026-12-09, the owner's test key, two runs).**
  - tokeninfo holds `id`, `name`, `permissions` and `type`. The test key is an `APIKey` with all eleven scopes.
  - `/v2/account` at the pinned schema has `wvw` (an object; no `wvw_rank`), `daily_ap`, `monthly_ap` and `fractal_level`.
  - A five-minute subtoken with only `account` got a 403 on `/v2/account/wallet` that maps to `ScopeMissing(("wallet",))`, which settles the 403 row's body.
  - `/v2/skins` reports 10,809 through `X-Result-Total`.

### G3: the store and privacy (S–M).

- **Files:**
  - New `gw2_store.py` (with its host `__main__` stubbed for G4), with `gw2_meta`.
  - `privacy.py`: `forget_gw2`, `export_gw2`, as entry points that resolve.
  - `bot_commands.py`: `_forget_all_report`, the warning, the description.
  - `admin_templates/user_detail.html:142`.
  - `pyproject.toml`: `py-modules`.
- **Tests:**
  - `tests/test_gw2_store.py`: `rev` is monotonic across forget and re-register; `secure_delete` is on every connection; no tables while the flag is off; chained links.
  - `tests/test_privacy.py`:
    - a named refusal; a masked export that includes the account name and GUID;
    - after forget, the sentinel ciphertext is gone from both `fritz.db` and `fritz.db-wal`;
    - a reader held open during forget reports the busy path;
    - `/forget all` from alias A, where A→B and the row was registered as B, deletes the row.
  - The three `forget_all` fixtures updated (§ Current state).
  - A description-length test.
  - No GW2 copy for a user with no row.

*As built (G3).*
- **`gw2_store`'s functions:**
  - `save(typed_id, key, *, account_guid, account_name, permissions)`, which G4's registration calls;
  - `status(user_id)` and `key_for(user_id)`, on resolved ids;
  - `held`, `forget` and `export`, on the id as presented.

  `save` resolves the typed id once itself, so no caller can resolve it twice. `mark_rejected` and the failure columns' upkeep wait for G5's re-check policy; the columns exist now, so no `ALTER` comes later.
- **Nothing creates the tables but `save`.** It refuses while `GW2_ENABLED` is off and creates them inside its first write's transaction. Every reader checks that the file and the table exist first, so `/forget all` and `/export` never create either.
- **What `save` does in one `BEGIN IMMEDIATE`:**
  - It runs `secret_box.mint` when no secret loads. Its `before` marks every active row under another secret `rejected` with a new `rev`.
  - It deletes this person's row under an id they no longer resolve to (`typed_id` matches, `user_id` does not).
  - It writes the row.

  The `gw2_secret_replaced` audit line follows the commit, so it never records a marking that was rolled back. `save` also checks the key's shape (`GW2_KEY_WHOLE`) and that the permissions are scope names, and refuses anything else with words that hold neither.
- **Every connection sets `secure_delete`, and that is not enough.** It zeroes a deleted cell and every freed page, but not the unused space inside a page still in use, where a B-tree rebalance leaves old copies of cells. Review reproduced a forgotten key's ciphertext surviving in `fritz.db` once about 40 keys spanned several pages. So `forget`, and a `save` that replaces a key, rebuild the table in the same transaction: the live rows go into a new table and the old one is dropped, which frees and zeroes every page that ever held them. Two 40-person churn tests, one of forgets and one of replaced keys, scan both files for every dead ciphertext after each step. Their seeds were found by turning the rebuild off, so neither path's rebuild can stand in for the other's. Then they run `wal_checkpoint(TRUNCATE)` with a 200 ms busy timeout, three tries. A busy one gives `Forgot(dropped, wal_clean=False)`, counts `gw2.forget.wal_busy` (or `gw2.save.wal_busy`), and logs a warning that names nobody.
- **`rev` comes from `gw2_meta`.** A `forget` that deleted something takes one too.
- **`Row` never holds the ciphertext,** and its repr leaves out the account name and GUID (the full review's fix), which must not reach a log either. `usable(secret_id)` fails closed on `None`.
- **What `/export` shows:** `gw2: {registered, keys: [...]}`, one entry per matching row (a link added after registering can make two). Each entry holds `key_ends_in`, `permissions`, `status`, `account_name`, `account_guid`, `registered_at`, `updated_at`, `checked_at`, `failures` and `failing_since`.
- **`/forget all`:**
  - **The warning** asks `gw2_store.held` off the event loop, waiting at most 1.5 s, since it comes before the interaction's first response and the shared pool can be full of model turns. When that cannot be read in time, it names the key as a maybe ("if I hold one").
  - **The report** names the key when `gw2_key_dropped is True`, or as a maybe when `forget_gw2` refused.
  - **Both** say that only account.arena.net/applications revokes it.
  - **The description** is `_forget_all_description(GW2_ENABLED)`, 94 characters when on.
- **The admin page's confirmation** adds "Guild Wars 2 key" when `data.gw2.registered`.
- **`GW2_ENABLED` is read from G3 on,** by the store and the description. Its startup warning now says what it does until G4, instead of "does nothing yet".
- **`gw2_store` and `secret_box` joined `scripts/check_imports.py`'s core list.** A boot reaches both through `bot_commands`.
- **`gw2_keys` is deliberately not in `migrate_identity`'s targets.** Its rows postdate canonical ids. Rewriting `user_id` would also break the seal's owner check, so the key would stop opening.
- **The busy-reader test** lives in `tests/test_gw2_store.py`, at the store's level, and `tests/test_privacy.py` covers the rest of the plan's list.
- **The file tests hold an idle connection open,** as the brain's checkpointer does. When the last connection closes, SQLite checkpoints and deletes the WAL by itself, which would hide a missing checkpoint.

### G4: registration (M). `GW2_ENABLED` and `GW2_KEY_SECRET` go live here.

- **Files:**
  - `bot_commands.py`: a GW2 cog with `/gw2 register|status|forget`, the modal, `_require_gw2`, and `/help`'s field for registered users.
  - `main_discord.py`: a conditional `add_cog` near `:315-317`.
  - `gw2_store.py`: the host `register|status|forget|probe` (cwd, `mode=rw`, import allowlist).
  - README slash table and a short "Guild Wars 2" section.
  - G1's copy gains the `/gw2 register` pointer.
- **Tests:**
  - `tests/test_bot_commands.py`: the modal is the first response; whitespace is stripped; a bad key stores no row; 400 is retried once; missing scopes are named; the key appears in no sent text; `/gw2 forget` passes the unresolved id; `_require_gw2` and `/help` work through a linked identity; an unregistered `/help` is unchanged.
  - `tests/test_discord_commands.py`: `:390` and `:481` stay as the flag-off case. New flag-on variants, with the GW2 cog patched like `FritzCommands`, assert each cog is awaited once across reconnects.
  - Host command, with `getpass` patched: registers while the brain's `secret_box` is already imported and empty, and the next `status()` and `usable()` succeed; refuses to create a database; imports no Chroma.

*As built (G4).*
- **Registration is one function, `gw2_store.register(typed_id, key)`,** for Discord's form and the host command alike.
  - **Order:** the flag; whether a key could be kept at all (`secret_box.can_keep()`, so off Windows without `GW2_KEY_SECRET` nothing is sent to ArenaNet); the shape, with white space dropped anywhere; `tokeninfo`, asked again once after 2 s on a 400 "invalid key" but never on a 401; `account`; then `save`.
  - **What is accepted:** only `type == "APIKey"` with `account` in its permissions. Scope names Fritz does not know are left out, not refused.
  - **What is kept of `tokeninfo`:** only `permissions` (not `id` or `name`), and a test scans both database files for them.
  - **The account's answer is checked:** a GUID, and a name of 1–64 characters with no control characters. A timeout becomes `Unavailable`, raised `from None`.
  - **Audit and metrics:** `gw2_registered` (user, scope count, result), `gw2_register_refused` (user, the error's class name) and `gw2_key_forgotten`, plus `gw2.register.ok` and `gw2.register.refused`.
  - **The reply copy is the store's** (`describe`, `describe_row`, `describe_forget`), so Discord and the host say the same thing. Only the command for registering again differs, and Discord escapes the account name's markdown.
- **`/gw2` is its own cog, `GW2Commands`.** `main_discord` adds it only while `GW2_ENABLED` is on, with the same `get_cog` guard as `FritzCommands`, inside a `try` so a failure costs only `/gw2`.
  - `register` sends the form as its first response.
  - The form drops white space and checks the shape before deferring, so a bad paste is answered at once and nothing is asked.
  - `status` and `forget` defer first, and both pass the id as presented. `status` reads `gw2_store.status_of`, which prefers the caller's resolved row. It also finds a key kept under the id as typed, which `forget` and `/export` reach too. That happens when a key was registered before a link changed. Such a key is shown as one Fritz can no longer use, since `status` and `key_for` (what a turn uses) look only at the resolved id.
  - `discord.ui.Modal.on_error` is overridden, so a failure logs a type name, not a traceback.
  - **The form times out after 15 minutes.** discord.py's default is never, so a form closed unsent would stay in its store for good. `on_error` also calls `stop()`, as a submit that returns does, so a failed submit does not keep the typed key waiting there.
  - A form sent after its timeout, or after the bot restarts, gets Discord's own "Something went wrong", and nothing is kept. The relay's persistent-form handling was not copied for this.
- **`_require_gw2(interaction)`** returns the caller's row only while its key is usable, and otherwise answers at whichever stage the interaction is in. G7's data commands will call it after their defer.
- **`/help`'s Guild Wars 2 field** appears only while the flag is on and `gw2_store.held` finds a key of the caller's: on the resolved id, or kept under the id as typed. It waits at most 1.5 s, the same bound as `/forget all`'s warning, because `/help` is the first response.
- **The pasted-key pointer** is `fritz_utils.with_gw2_pointer()`, used only on Discord's paths: a guild or DM message (after the deletion note), `/voice`, `/schedule add`, `/tell` and the relay. Telegram, the web chat and the desk keep G1's copy, since `/gw2` is Discord's.
- **`validate_config`:**
  - `GW2_ENABLED`'s "until G4" warning is gone. In its place, a warning when it is on off Windows without `GW2_KEY_SECRET`, where every registration is refused.
  - `GW2_KEY_SECRET` left the "does nothing yet" loop.
- **The host command** (`python gw2_store.py register|status|forget|probe <identity>`):
  - **Run as a script, it changes to its own folder before importing `fritz_utils`,** as the plan asks. That import reads `config.json` and may write `.chat_cookie_secret` in the working directory. Review caught a first version that changed folder only in `_main`, which left a new secret wherever the command was typed. `_main` changes folder again for in-process callers. A subprocess test watches the import and checks which folder it happens in.
  - It sets `_MUST_EXIST`, so every connection opens `mode=rw`, and refuses before asking for a key when `fritz.db` is missing.
  - **It refuses an identity no surface presents,** as `register()` itself does. A key kept under one would be reached by nobody, `/forget all` included. The check is `fritz_utils.identity_problem`: links' stricter check plus `local-`. It catches `Discord-1`, `desktop-NICK-PC`, a Discord username and `local-1`.
  - It names a link it follows.
  - A subprocess test pins what `python gw2_store.py` imports: none of Chroma, LangChain, the brain, `discord` or `torch`.
- **`tests/test_docs_match_the_code.py`** read a command name only up to its first digit, so `/gw2` was taken for `/gw`. The pattern now allows digits.
- **The probe,** run twice on 2026-12-09 with the owner's test key (the second time after its printer learned to merge list elements):
  - **Bags:** `characters?ids=all` carries them, each `{id, size, inventory: [item | null]}`.
  - **Equipment:** `equipment` entries carry `slot`, `location`, `tabs`, `stats {id, attributes}`, `upgrades`, `infusions`, `skin` and `dyes`. Each `equipment_tabs` entry holds its own `equipment`, an `equipment_pvp`, `is_active`, `name` and `tab`. `build_tabs` holds each build's skills, specializations and legends.
  - **Wizard's Vault:** `account/wizardsvault/daily` and `weekly` give `meta_progress_*`, `meta_reward_*` and `objectives[{id, title, track, acclaim, progress_current, progress_complete, claimed}]`; `special` gives `objectives` only.
  - **Collection totals:** `X-Result-Total` equalled the id list's length for all eleven: skins 10,809, colors 643, minis 995, gliders 148, mailcarriers 16, finishers 70, outfits 137, recipes 13,431, titles 510, home/nodes 57, home/cats 35.
  - **The 403 text:** not seen, because the test key has every permission. A narrower key would not show it either. The probe prints how G2's client reads a 403 (the permissions it names, or the error's class), never ArenaNet's own words. G2's subtoken run already saw one read as missing `wallet`.
  - **Also seen:** `account` carries `wvw.team_id`, which `summary` needs.

### G5: the gate, the history filter and the account-side tools (M). `GW2_IN_PUBLIC` and `GW2_WEB_ENABLED` go live here.

- **Files:**
  - `mister_fritz.py`:
    - `ask_stuff(surface=, private=)`;
    - the helper's GW2 part, under one `try`;
    - the gate outcome in the cache key;
    - the history filter;
    - `TOOL_NOTICES`;
    - `_TurnFlags.gw2_ran`;
    - the summary snapshot filter.
  - Each adapter sets `surface` and `private`: `main_discord.py`, `bot_commands.py` (`/voice`), `main_telegram.py`, `admin_panel.py`, `companion_api.py`, and `scheduler.py` (private only when every ready sink is a DM or a desk).
  - `fritz_utils.validate_config`: the `GW2_WEB_ENABLED` warning naming `CHAT_PASSWORD`; the "does nothing yet" warnings removed.
  - New `gw2_tools.py`: `gate`, the summarisers, `gw2_account`, `gw2_wallet`.
  - `agent_tools.py`: the collision guard.
  - `pyproject.toml`: `py-modules`.
  - `tests/test_companion_api.py`: `FakeAskStuff` gains `surface=None, private=False`.
- **Tests,** in the style of `TestAgentCache`:
  - no `gw2_` text in `CACHED_SYSTEM_PROMPT` or `conversation_tools`;
  - register shows the tools on the next turn and forget hides them;
  - re-register with more scopes, and register → forget → register with different scopes: the new tool set works on the next turn;
  - two users in one channel never share tools;
  - the same identity with `channel_id=None` alternating a desk turn and a scheduler turn to a guild channel gets different tool sets;
  - a guild channel, `/voice`, a web caller with the flag off and an unknown surface get no tools;
  - **a DM GW2 turn followed by a guild turn on the same identity: the guild turn's model input holds none of the GW2 output**;
  - a fault anywhere in the GW2 part gives no tools and no failed turn;
  - no schema field named key, token or user_id;
  - output stays under the cap; a 403 gives the scope sentence;
  - a GW2 turn calls no `extract_memories_background`, and flagged replies stay out of the summary;
  - the desk route passes `surface="desk", private=True`;
  - an AST pin on the helper's call site;
  - **the sentinel block:** with a fake key behind 400, 401, 403, 429, 5xx and a timeout, neither it nor its first 36 characters appears in caplog, `last_error`, `audit.log`, the scheduler's channel text (`scheduler.py:271-273`), the checkpoint, Chroma or the desk card.

*As built (G5, commit 1: the gate, the history filter and `gw2_wallet`).* `gw2_account` follows in commit 2.
- **The gate has two halves.**
  - `gw2_tools.gate(surface, private)` goes by where the turn came from. Discord, Telegram, the desk and the scheduler count. The web chat counts only with `GW2_WEB_ENABLED`, and never through `GW2_IN_PUBLIC` alone. Any other surface, or none, never counts. Then the turn must be private (`private is True` itself, not merely truthy), unless `GW2_IN_PUBLIC` is on.
  - `mister_fritz._per_user_tools` adds the key's half: `GW2_ENABLED`, then a row `gw2_store.usable` accepts. It runs in a `try` of its own. A fault there is counted as `gw2.gate_failed`, warned of by its type name, and the turn goes on without Guild Wars 2; `desk_note` is kept.
- **The cache key.** With the gate closed, the decided tuple is what it was before G5, so nobody without GW2 has an agent rebuilt. With it open, it gains the tools' names and `("gw2", rev)`. Every change to a key takes a new rev, so a forget, a replacement, a rejection or a taking-back each builds a new agent.
- **Each call looks again.** `_answer` marks `turn_flags.gw2_ran` first, then re-reads the row, checks the permissions, claims its try (`take_try`) and calls `key_for`. A cached agent therefore never sends a forgotten, replaced or rejected key.
- **Where the answers go.**
  - On a turn the gate is closed to, the history window drops every marked reply and the question just before it (`_without_gw2`).
  - **A second mark, not in the plan: `gw2_seen`.** It goes on a reply whose turn was shown a `gw2` reply in its window (the gate open), since that reply may repeat it. It is filtered like `gw2`.
  - **An answer is shown for `GW2_FOLLOW_UPS` (2) turns after it, and no more.** Then it, the replies that saw it and their questions are hidden, and the next turn is an ordinary one: unmarked, summarised and remembered. Follow-ups still work, since the model can call a tool again, which starts a new trail.
    - Review caught two first versions. One showed a `gw2_seen` reply alone, once its answer was out of the window or trimmed away by a summary: that turn went unmarked, so a figure it repeated reached memory, the desk note and the next guild turn. The other kept an answer in view until the 30-message trim: every turn in between lost its memory and summary, refused reminders and desk notes, and after the trim the model was shown nothing at all.
    - Counting `gw2_seen` as in view would have marked a DM conversation for good, since each marked reply marks the next.
    - What it costs: the turn after the trail is not shown its last two exchanges, nor is a turn right after a trim that came within the trail. *Since 15 December 2026 that turn, and the two after it, are told what the person asked in them (`_just_asked`), in its own framing: their words, never the replies, and no figure among them, since the turn is an ordinary one and what it says is kept. A name they typed themselves, of a character or an item, is told, and so may be repeated, as anything else they type may be.* The owner had asked about the day's fractals three times, then said "I do not believe that is correct, sir. Can you please check?" All he was shown before it was a question of the day before, about sickles, so he looked for sickles.
    - *And an answer is shown for an hour at most (`GW2_SHOWN_S`), even beside a fresher one.* The sickles' answer, 19 hours old, was still in view when the fractals were asked about, and the web is closed to a turn that sees one.
  - A `gw2_seen` reply is still shown only beside a `gw2` one, should the token window part them.
  - A turn cut short is marked too.
  - The summary's snapshot is always filtered.
  - No memory is extracted from a turn with `gw2_ran` or `gw2_in_view`.
  - `desk_note` refuses on such a turn (`gw2_tools.in_this_turn`), since the note is shown on every one of the owner's turns.
  - So does `schedule_message` (`GW2_NO_REMINDER`). The reminder's words run later as a turn of their own, unmarked, so what they repeat would be kept, remembered and shown to a guild turn. Review caught this.
  - `save_memory` stays, as decided (open question 7): what the person asks Fritz to remember is theirs to choose. Review found that its description tells the model to save facts on its own, so on such a turn it may save a GW2 figure unasked, and memory reaches every context. The README now says so, and the owner is asked whether it should refuse there too. *The owner chose that it should, after the live re-run (G5, commit 4).*
  - **The web chat's page** shows none of a linked thread's GW2 answers unless `GW2_WEB_ENABLED`, since its turns are shown none. Review caught that the page still showed them.
  - The checkpoint holds only the reply, never the tool's output, because the executor returns the reply alone. Chroma holds only extracted memories, and those are skipped.
- **Skills.** A skill tool may no longer take the place of a tool made for the caller (`desk_note`), nor bring a `gw2_*` name. Each refused name is warned of once.
- **Errors and timing.** GW2 tools are words tools: a failure is logged by name and counted as `tool.error.gw2`. A call's duration goes to the log at INFO, not to METRICS, so `/health`'s latencies hold no `gw2`.
- **When ArenaNet refuses a key** (this differs from the plan, which retried `tokeninfo`):
  - The next data call is itself the retry. It waits 1 min, 10 min, 1 h, then 6 h after the last try; between tries the key is not sent at all.
  - **Calls made together** (a model may call two tools at once) send a due try once: `take_try` claims it by moving `checked_at` on, under the `fail_count` and `checked_at` the call read. `refused` counts a refusal only while `fail_count` is as the call read it, and a success forgets every refusal of its rev. Review caught both.
  - **A run of refusals rejects the key:** at least five (`REJECT_AFTER_TRIES`, once through the backoff and one more), spanning a day. A day without a try starts a new run, so two refusals days apart, which may be ArenaNet's random ones, never reject a key. Review caught a first version that rejected on the second refusal of any two a day apart. The row becomes REJECTED with a new rev, the audit line is `gw2_key_rejected`, and the call that ends the run says so once (`REJECTED_NOW`). The ciphertext stays.
  - `/gw2 status` and the host `status` put a rejected key to `tokeninfo` once more (`ask_again`). Only a key under the secret that loads qualifies. If ArenaNet takes it, it is ACTIVE again with a new rev, the audit line is `gw2_key_taken_back`, and the reply begins with `TAKEN_BACK`.
  - A success forgets the refusals, but only for the rev the call read. It counts as soon as ArenaNet answers the keyed request (`taken`), so the public names failing after it do not leave them standing (found by review).
  - `describe_row` says since when ArenaNet has refused the key.
- **`gw2_wallet`.**
  - Currency names come from the public `/v2/currencies?ids=all`, kept for a day and cut to 60 characters.
  - Coin is shown as gold, silver and copper.
  - A currency asked for by name is matched on the whole name first. Otherwise the tool lists up to three whose names hold the words, in the game's order. One held at zero is still named.
  - Unasked, it lists the ten held first in ArenaNet's `order`, then "…and N more".
  - The reply is capped at `MAX_CHARS`. A 403 becomes the scope sentence. Any other refusal is raised in gw2_client's fixed words, and a timeout is left to `ToolRetryMiddleware`.
- **Where a turn came from.**
  - The scheduler's turn is private only when every sink that is ready, or may deliver late, is private: a DM channel, or the desk.
  - `/voice` is never private.
  - Telegram's turns are private in a private chat only.
  - The desk and the web chat are private.
  - An AST test pins every `ask_stuff` call's `surface` and `private`.

*As built (G5, commit 2: `gw2_account`).*
- **One tool, offered with every usable key** (every key has `account`). Each part checks its own permissions when called and names any the key lacks, sending nothing:
  - `summary` needs `account`; `characters` needs `characters`; `equipment` needs `builds`, `characters` and `inventories`; `vault` and `progress` need `progression`; `unlocks` needs `unlocks`, and nodes and cats also `progression`.
  - `vault` without `progression` gives the public dailies after the scope sentence (`_answer`'s `public=`), and the key is not claimed.
  - Asked for every collection, `unlocks` leaves out nodes and cats when the key lacks `progression`, and says so.
  - `work` now gets the key's permissions as well (`work(key, taken, granted)`), and every part calls `taken()` right after its first keyed answer.
  - **A part may send the key many times** (up to eleven for every collection). Review found two holes this opened in the refusal policy, both fixed in `_answer`. A refusal after the call's own success is counted from the state that success left (`fail_count` 0), not from the row first read. And a successful call forgets refusals again at its end, so one another call counted meanwhile is forgotten too.
  - **Public lookups are extras**, as the WvW matchup was from the start. If ArenaNet cannot list the dailies, the vault answer (or the missing-permission sentence) ends "ArenaNet could not list the public dailies just now." If it cannot count a collection, that count is shown without "of N". Nothing failed is kept. Review found the first version lost the whole answer instead, and a timeout made `ToolRetryMiddleware` send the key nine times.
- **`summary`:** the account's name, when it was made and hours played, its expansions (unknown ones spelled out from ArenaNet's token, letters and digits only), the commander tag, a count of guilds (never their ids), and, with `progression`, fractal level, WvW rank and daily achievement points out of `AP_CAP` (15,000, daily and the retired monthly together).
  - Without `progression` ArenaNet leaves those fields out, and the summary names the permission.
  - **The matchup** is asked for by `wvw.team_id` with no key: the colour whose `worlds` or `all_worlds` holds the team, and the region and tier from the match id. A 404 says the team is not in a match; team 0 says there is no team; any other failure leaves the line out. Live on 2026-12-09 the owner's account had team 0, and `?world=0` answers 404.
- **`characters`:** `characters?ids=all`, most played first, the first `CHARACTERS_SHOWN` (20). Live, 14 characters took about 5 s, since ArenaNet sends whole characters.
- **`equipment`:** the name is matched against `/v2/characters`: the whole name first, ignoring case, then the only one that holds the words; several are offered back, none lists the account's characters. The name is URL-encoded as one segment, and gw2_client logs only `/v2/characters`.
  - Worn now means `location` `Equipped` or `EquippedFromLegendaryArmory` (`Armory` waits in another tab).
  - Names come from public `/v2/items` and `/v2/itemstats`, batched, in the game's slot order, with upgrades named and infusions counted. Live, about 8 s.
- **`vault`:** daily, weekly and special, "as of your last login (up to an hour old)": each objective's progress or claimed, at most `VAULT_LISTED` (12) a part; special as counts. Then today's and tomorrow's dailies of `DAILY_CATEGORIES` (88, 321, 475) only. Live, about 2,600 characters.
  - An answer is kept for the whole UTC day only when it lists something, names every daily it lists, and comes at least `DAILIES_SETTLE_S` (10 minutes) after 00:00 UTC, which covers a clock running a little ahead or an answer lagging the reset. Any other answer is kept `DAILIES_RETRY_S` (5 minutes). Review found the first version kept an empty or partial answer all day.
- **`progress`:** mastery points by region, and tracks complete, under way and not started. `/v2/account/masteries`' `level` is the last level trained, counted from 0: checked live against the points spent. Track names and level counts are public, kept a day.
- **`unlocks`:** the account's list against the game's `X-Result-Total` (page size 1, no key, kept a day; no total is not kept).

*The G5 live session (2026-12-09, the owner's go-ahead).* The setup:
- It used the real `ask_stuff`, agent and system prompt over gpt-oss, with the owner's test key registered in a sandbox store.
- The surface was Discord with `private` set.
- The other tools were stubbed as unavailable, except time, dice and the calculator.

Twelve questions were asked in one thread, since `THREADS_PER_CHANNEL` is off. The answers took 1–19 s each; the first one included loading the model.
- **Tool choice: every answer came from the right tool and part**, with two lapses on the way, listed below (a web search first, and no `kind`).
  - Each part was chosen for its question: summary, characters, equipment, vault, progress and unlocks, plus the wallet twice.
  - The character's name was given in lower case and matched.
  - The follow-up "And minis?" became `kind="minis"`.
  - "What time is it?" called no GW2 tool.
  - "What's my character wearing?" right after the equipment answer was answered from that answer, which was still in view (`GW2_FOLLOW_UPS`).
- **Faithful.** Every figure and every item, daily and track name in the replies was in the tool's output.
- **The gate and the history filter held.** In a guild channel (`private=False`), two turns after a wallet answer, no GW2 tool was offered and no figure appeared. Fritz said he had no way to see the wallet, and offered to look it up from an account name, which he cannot do: nothing GW2 reaches the model there, by design.
- **What it found to fix:**
  - **"Gold" is not a currency.** `gw2_wallet(currency="gold")` answered "Guild Wars 2 has no currency called 'gold'", and Fritz told the owner the game has no gold before giving the coin.
  - **The dailies went to the web first.** For "today's daily fractals" the model called `search_web` twice before `gw2_account(what="vault")`. The tool's description does not say that it lists the daily fractals, End of Dragons dailies and raid bounties.
  - **Unlocks without `kind`.** "How many skins?" asked for every collection instead of `kind="skins"`: 11 keyed requests on every such ask, and the first time 11 public totals as well, which are then kept a day.
  - **The vault's reward wording was misread.** "4 of 4 toward its reward, claimed" became "4 of 4 reward slots claimed".
  - **An invented pronoun.** The characters answer said "her"; the line gives no gender.

*As built (G5, commit 3: what the live session found).*
- **Currencies by the names people use.**
  - The name as asked comes first: an exact currency name, then `COIN_WORDS`, which name Coin (gold, silver, copper, money, gold coin, silver coin, copper coin, gold piece).
  - Then the same two checks in the singular: first the whole name without its final s ("laurels", "trader's keys"), then every word without its own ("badges of honor", "gold coins"). No word of three letters or fewer loses its s.
  - Only after all of those, a few names that hold any of these forms.
  - Review found "gold coin", "golds" and "silver coins" still told there was no such currency, because the coin words were checked only as asked.
  - Checked against ArenaNet's 79 real currencies: each resolves to itself as written, in lower case and with an s added. The one exception is the two currencies both named "Gaeting Crystal", which are both listed.
- **The tool's words.**
  - `what`'s "vault" and `ACCOUNT_LINE` now name the daily fractals, End of Dragons dailies and raid bounties. The "vault" description also says to ask the tool for them, not the web.
  - `kind` says to name the collection asked about.
- **The vault's reward.** It now reads "The daily reward needs 4 objectives, 4 counted so far: claimed."
  - It says "counted", not "done". Whether ArenaNet counts an objective toward the reward when it is done or when it is claimed is unknown, and the live data fits both.
  - Review found that a first wording, "takes 4 done: 2 so far", would contradict the objectives listed as done if ArenaNet counts claims.
- **Characters.** Each gives its gender when ArenaNet says Male or Female; any other value is left out.
- **Hours.** One hour is "1 hour".

*The G5 live re-run (2026-12-09, the owner's go-ahead).* The same setup asked the five questions commit 3 changed.
- **Fixed:**
  - "Today's daily fractals" called `gw2_account(what="vault")` first, with no web search.
  - "How many skins?" became `kind="skins"`.
  - "How much gold?" became `gw2_wallet(currency="Gold")`, which answered with the coin.
  - The vault and characters answers were faithful. No pronoun was used, so the gender line was not put to the test.
- **The gold turn failed** after its tool call: gpt-oss wrote a second call Ollama could not read ("error parsing tool call"). `ollama_recovery` already keeps the call's text out of the error. This is the model, not GW2.
- **What it found to fix:**
  - **"How many laurels and badges of honor do I have?"** The model called the wallet once, with "gold", and said the owner had no badges of honor. The wallet lists only its first `WALLET_SHOWN` currencies and "…and 35 more", and the model took one missing from the list for none. `currency` took one name only.
  - **`save_memory` unasked.** The characters reply ended with a `save_memory` call written into the text: the character names and hours. Nothing was saved, since it was only text, but it showed the risk question 7 left open.

*As built (G5, commit 4: what the live re-run found).*
- **Several currencies in one call.**
  - `currency` takes names separated by commas, semicolons, "&" or "and" ("laurels, badges of honor"), at most `WALLET_ASKED` (6). The tool says when it dropped the rest.
  - A whole name is tried first, so a currency whose name holds "and" is still that currency.
  - Each part is resolved as before and named once. A part that names nothing gets its own sentence.
- **The list says it is partial.** Past the first `WALLET_SHOWN` it says "…and N more, not shown: one missing here may still be held, so ask for it by name".
- **`save_memory` refuses on a GW2 turn** (`gw2_tools.in_this_turn`, as `desk_note` and `schedule_message` do) with `GW2_NO_MEMORY`. The owner chose this after the re-run, which changes question 7's default. A "remember …" said on a GW2 turn, or in the two messages after one, is not saved.
- **When to ask again.** All three refusals now say "ask me again once two messages have passed without Guild Wars 2". Review found that "a couple of messages from now" was one short when said on the GW2 turn itself, because the answer stays in view for `GW2_FOLLOW_UPS` (2) turns after it.

### G6: items and prices (M).

- **Files:**
  - New `gw2_items.py`: the index and its job.
  - The job's start hook: brain startup in `main_discord.py` and `main_local.py`, and lazily from the tools.
  - `gw2_tools.py`: `gw2_find_item`, `gw2_prices`.
  - `pyproject.toml`.
- **Tests:**
  - the job under 206, 429 and partial pages; resuming; the build-change diff; started by the brain, not by registration;
  - ranking;
  - per-location scope gating, with skipped locations named;
  - the old coins→gems maths;
  - amounts ≤ 0 refused; "too few" mapped.

*As built (G6, commit 1: the item index and its job).* G6 is two commits. This first one is the index; the tools that use it come in the second.
- **`gw2_items.py`** holds two tables in `fritz.db`:
  - `gw2_items(id, name, folded, tradeable, fetched_at)`. `folded` is the name in lower case, on one line and without accents, for searching. Names are cut at `NAME_MAX` (100).
  - `gw2_items_meta`, one row: the build the index was last completed for, and when.
  - `gw2_items_skipped`: the items ArenaNet lists but would not give, even alone.
- **One run (`refresh`):**
  - It asks `/v2/build`. When the index is current, that is all. Otherwise it asks ArenaNet's id list and drops the ids no longer listed. It fetches the ids the index lacks, and those it fetched `NAMES_AFTER_S` (a week) ago or more, `MAX_IDS` at a time. Last, it sets `tradeable` from the `/v2/commerce/prices` id list.
  - The first build is the same diff, against an empty index: about 375 requests. The plan said pages; the id list makes building, resuming and refreshing one path.
  - Names a week old. The plan fetched only new ids, so an item ArenaNet renamed kept its old name for good. Its new name could not be found, and `names()` gave the old one. The weekly renewal costs about 375 requests a week, on the slower lane.
  - A run that stops part way keeps every batch it wrote, so the next run asks only for the rest.
  - An id ArenaNet lists but cannot give (a 206, or a 404 for a whole batch) is left out, and asked for again on the next listing.
  - A batch ArenaNet does not give is halved, down to the one item behind it. "Does not give" means a 5xx, even after the client's one retry, or an answer that is not JSON. At the end of the run, each such item is asked for alone once more, and an item a passing outage caught is kept then. When one still fails, up to `WITNESSES` (3) items held and not in doubt are asked for, one at a time. If ArenaNet gives one, the endpoint is up: the item is skipped (`skipped`, and a warning in the log), remembered in `gw2_items_skipped`, kept out of the batches after that, and asked for alone at each listing until ArenaNet gives it. If it gives none, or nothing is held to ask, ArenaNet is down and the run stops. So does a run past `FAILED_MAX` (24) failed batches. A run that stops remembers the items it got down to first, so the next run gets further. A held item whose renewal fails keeps its last name meanwhile. One such item costs about 18 more requests the first time in a full batch of 200 (about ten in a small update's), and two at each listing after; more when ArenaNet answers busy, since the client asks each again once.
  - Review rounds shaped this. Without the halving, one item ArenaNet always failed stopped every later id from being indexed, and the index never completed. The first halving skipped items a short outage caught and still completed the run. With eleven or more failing items it never completed, since each was halved down to again on every run. And an outage of the items endpoint alone, through the lone asks of a small update, recorded the run complete without its new items. The last lone ask, the remembered table and the witnesses close all three.
  - An empty id list is an answer gone wrong: the run fails, and never completes an index of nothing. An empty trading-post list leaves the flags as they were.
- **When a run lists again:**
  - when `/v2/build`'s id differs from the one recorded;
  - or when the last completion is `REFRESH_AFTER_S` (a day) old. The plan had only the build. Nobody had checked that ArenaNet still updates `/v2/build`, and a listing with nothing new costs two requests.
  - Without a usable build id, every run lists.
- **The slower lane** (`gw2_client`). A job request takes from `_JOB_BUCKET` (`JOB_RATE`, 2/s), then from the shared bucket only while it holds more than `JOB_RESERVE` (100 of 250). Everyone else's calls take from the shared bucket alone. So the job never takes the last 100 of the allowance.
- **Starting it:**
  - `start()` runs at the brain's start, after `google_mcp.start()` in `main_discord.py`, `main_telegram.py` and `main_local.py`. It runs only while `GW2_ENABLED` is on, and its thread checks `gw2_store.any_usable()` first (an active key under the secret that loads).
  - `kick()` is for the tools (commit 2). It starts a run when `/v2/build` was last asked `BUILD_CHECK_S` (an hour) ago or more, or never in this process; or when the index is incomplete or a day old. Not while a run is going, nor within `RETRY_AFTER_S` (10 minutes) of a failed one. A running brain thus finds a game update within the hour of somebody asking, at one request an hour. Without it, the build was only asked at the brain's start and once a day (review).
  - One run at a time. A failure is logged by its type alone.
  - Registering a key never starts it, since `gw2_store` does not import the module.
- **`search(name)`:**
  - The order is the exact name, then the start of a name, then anywhere in one. Each tier tries the name as asked, then in the singular: the whole name, then every word of four letters or more. Within a tier, a match as asked comes first, then tradeable items, then the shortest names. At most `FOUND_MAX` (10).
  - The singular is tried in every tier, not only when nothing matches as asked. Otherwise "mystic coins" found only the Pile of Mystic Coins, never the Mystic Coin (review).
  - It ignores case and accents. `%`, `_` and `\` are matched as letters.
- **`names(ids)`** answers from the index. It asks ArenaNet for any id it lacks (on the interactive lane, with no key), and does not keep it. Only a listing knows whether an item trades: an item kept by `names()` was shown as not tradeable until the next one (review).

*As built (G6, commit 2: `gw2_prices` and `gw2_find_item`).*
- **Who is offered them.** `gw2_prices` goes to every usable key: it is public, but gated (open question 3). `gw2_find_item` needs `inventories`.
- **Both find items through the index** (`gw2_items.search`), best first, and call `kick()` first, so a question builds an index the brain's start did not, and a running brain finds a game update within the hour.
  - An index never completed: a name it lacks gets "still putting together the list"; what it found comes with a note that other items may match.
  - A complete one: "I know of no Guild Wars 2 item called …". It does not say the game has none, since an item new since the last listing is not in it yet.
  - A `kick()` that raises is logged by its type, and the answer goes on.
- **`gw2_prices` sends no key** (`_public`). The turn is marked and the row read again, as for any GW2 tool, but no try is claimed. So prices work while ArenaNet refuses the key, and they never count or forgive a refusal.
  - Up to `PRICES_SHOWN` (5) matches, in the search's order, from one `commerce/prices?ids=` request: the lowest listing and the highest buy order, each a unit's price, with how many. Any item not listed is "not on the Trading Post". The answer decides this, not the index's `tradeable` flag, which can be a day old. When more match, the model is told so, and to ask by the whole name. It is not told how many, since the search stops at `FOUND_MAX` (10): review caught a first version that said "…and 5 more" of a name dozens of items hold.
  - Prices are kept for `PRICES_TTL_S` (120 s, ArenaNet's own `Cache-Control`), and so is "not listed". Old entries are dropped at each call.
  - **The exchange.** `gold_to_gems` is in whole gold, sent to `exchange/coins` as copper (× 10,000). The quantity that comes back is gems. `gems_to_gold` goes to `exchange/gems`, and comes back in copper. The 2019 bot divided the gems by 10,000 instead.
  - **Amounts.** 0 is the default and means "not asked". The plan said "≤ 0 refused", but 0 has to mean none, so below 0, or above `EXCHANGE_MAX` (100,000, whose copper fits ArenaNet's numbers), is refused before any request.
  - **What ArenaNet answers.** "Too few", or a quantity of 0, is a sentence. `ErrBadParam` is raised in `BadAmount`'s fixed words, and an answer with no rate as `Unavailable`.
- **`gw2_find_item`.** `_answer` gains `first`, which runs after the permission check and before the key is claimed. Here it is the index lookup, so a name the index lacks sends nothing and claims no try.
  - At most five keyed requests, one per place: bank, materials, shared inventory, `characters?ids=all` (bags and gear together), legendary armory.
  - **Permissions.** Each place is asked for only with the permissions it needs. The others are named as "Not searched: … (needs the X permission)", and so is a place ArenaNet answers 403.
  - **What counts.** A bag counts as being in its character's bags. Gear counts when `Equipped` or `Armory` (another equipment tab). A legendary from the armory is counted once, in the armory, worn or not.
  - **Slotted items.** A rune, sigil or infusion in a slot's `upgrades` or `infusions` is counted where that item is, as "…, slotted into gear". Review found the first version counted none, so someone asking where their infusions were was told they held none.
  - **Slotted into gear from the legendary armory**, an item is named with the character's gear, "not counted", and is not "held nowhere". Whether the armory keeps one infusion per piece or one per character and equipment tab is not known here, so a count could be wrong either way. The fix round's review found the first fix left this out without a word, and endgame players keep their infusions there.
  - **A legendary rune, sigil or infusion** is counted once, in the armory, and only named where it is slotted: the armory lends it to every piece it fills, so counting each slot told someone with one sigil in six pieces they had seven (the second fix round's review). Which items those are comes from the public `/v2/legendaryarmory` list, asked for only when something asked about is slotted somewhere, and kept a day. It needs no `unlocks`. If ArenaNet cannot give the list, slotted items are counted where they are, as before, and it is asked again next time.
  - **Long answers** are cut in their item lines, never in the lines that say a place went unread, was not searched, or holds nothing (`_fitted`). Before, the cap cut the end of the answer, and with it those. The cut falls between whole lines: the third fix round's review found a cut part way through a line could show "Ana's bags: 12" for 12,345, and that an answer of exactly `MAX_CHARS` was cut though it fit.
  - **A place ArenaNet cannot show** is named, and the rest are answered. This covers a 5xx, an answer that is not JSON, a part turned off, a 404, any other refusal, a timeout or a dropped connection.
  - **When ArenaNet can show no place,** the first error is raised. A call ArenaNet never answered then forgives no refusal of the key, and a timeout still reaches `ToolRetryMiddleware`. A refused key, and `ErrBadData`, are raised as for any call.
  - Up to `PLACES_SHOWN` (8) places for each item. Items held nowhere searched are named together.
  - **Not in the plan, and not searched:** the Trading Post's delivery box and listings, guild storage and the wardrobe. The README says so.

### G7: the `/gw2` data subcommands (M).

- **What:** `account`, `characters`, `equip`, `find`, `wallet`, `price`, `exchange`, `vault`, `unlocks` (`kind` as a choice), reusing the G5/G6 summarisers. Ephemeral by default with `share:`; character autocomplete.
- **Files:** `bot_commands.py`, `README.md`.
- **Tests:** without a key, the ephemeral "register first"; a missing scope is named; nothing goes over Discord's limits (embed fields 1,024; chunking through `split_into_chunks`).

*As built (G7).*
- **Ten data commands** under `/gw2`, beside `register`, `status` and `forget`, 13 in all: `account` (the summary), `characters`, `equip`, `masteries`, `vault`, `unlocks`, `wallet`, `find`, `price` and `exchange`. `masteries` is not in the list above, which left `gw2_account("progress")` without a command; Appendix A's `mastery` maps to it.
- **They run what the tools run.** `gw2_tools.account`, `wallet`, `prices` and `find_item` are the tools' bodies, now module functions that the tools and the commands both call, with `config` None and `called` naming the command in the log. So `account`, `characters`, `equip`, `masteries`, `vault`, `unlocks`, `wallet` and `find` go through `_answer` like a tool: the permission check, the key's tries, refusals counted, a missing permission named in the same words. `price` and `exchange` go through `_public`, as `gw2_prices` does: ArenaNet's prices are public, so they need a usable key (the gate) but no permission, and take no try.
- **The gate.** `_require_gw2` after the defer, as G4 left it: without a usable key, only "Register your key first". A refusal `_answer` raises is said in its fixed words; a timeout or a dropped connection as "ArenaNet did not answer just now"; anything else as G4's fixed failure, logged by its type alone.
- **`share`.** Every data command takes `share` (default false). The defer is ephemeral unless it is set, so with it everything after, a refusal included, goes to the channel: the person asked for it there. Fritz reads no channel history, so a shared answer never reaches the model.
- **Sent as it is, made safe.** The answer is the tool's text, markdown escaped (it can echo what was typed, and shared, a typed `[link](...)` would be Fritz's). Every `[` is escaped too: `escape_markdown` escapes one link a line, by its first `[`, which left a second or nested link live (the review). Control and format characters go (relay's `plain`), no mentions are allowed and a typed address gets no preview (`suppress_embeds`). It goes in `split_into_chunks` pieces of at most 2,000 characters. No embeds, so the 1,024-character field limit is only /help's: its Guild Wars 2 field now names the data commands.
- **Options.** `item` is 1 to 100 characters (`gw2_items.NAME_MAX`), `character` 1 to 40, `currency` up to 200. `exchange` takes `gold` and `gems`, each 1 to `EXCHANGE_MAX`, checked by Discord; with neither, it asks for an amount and nothing is sent. `unlocks`' `kind` is a choice of `UNLOCKS`, by the names the tool uses ("Mail carriers").
- **Character autocomplete.** Names kept in memory for `CHARACTERS_KEPT_S` (ten minutes) per resolved id and key `rev`, read on the event loop with the row (relay's autocomplete does the same). With none kept, an ask starts on the pool, through `_answer`, so it needs `characters` and respects the key's tries, and the look waits for it up to `_GW2_NAMES_WAIT_S` (two seconds, inside Discord's three). Discord asks once as the option is reached, and the owner's check found the list empty the first time when it did not wait. A slower ask is left running for a later keystroke, and a keystroke meanwhile waits on the same ask. One person's names are asked for at most once a `CHARACTERS_RETRY_S` (a minute), whatever came of it, and only while no refusals are counting: a refusal could end the run, and its one notice (`REJECTED_NOW`) would reach nobody, so a key ArenaNet is refusing is left to a command (the review). A replaced, rejected or forgotten key's names are dropped when next looked at, and `/gw2 forget` drops them at once.
- **Not done:** item autocomplete for `find` and `price` (the plan asks only for characters), and embeds.

### G8: later, only if asked.

- A desk **Settings › Guild Wars 2** form: a token-gated companion frame, generated to TS.
- Telegram per-chat command menus (`setMyCommands` [T1]).
- Subtoken mode.

*As built (G8, December 2026).* The owner asked for the desk form alone; Telegram's menus and subtoken mode stay for later. Two commits, the brain's then the desk's.
- **The frames** (`8edb9e5`). A client `gw2` {`ask_id`, `action` register, status or forget, `key` with register alone, `GW2_KEY_MAX` 100} and a server `gw2_said` {`ask_id`, `text`, `enabled`, `held`}. `companion_api` answers on the pool, one at a time per desk, for the desk's own id as typed, as `/gw2 register`, `status` and `forget` hand the store theirs: a desk linked by `IDENTITY_LINKS` finds its primary's key. It is no turn: nothing reaches the model, the history or a desk's card. A failure is said in Discord's fixed words, logged by its type alone. A malformed `gw2` is refused under its `ask_id`.
- **No new capability in the welcome.** An older desk checks `server_caps` against the values it knows and would drop a welcome naming `gw2`. The form asks for status instead: `enabled` says whether Guild Wars 2 is on there, and an older brain's refusal naming no frame (or no answer) says it has no form.
- **A key only over a private link.** The desk sends one only to a brain on this PC or over `wss://` (`privateUrl`), and the brain takes one only over TLS or from the loopback, as a backstop: a port forwarder makes every peer look local to it, and by the time it refuses, the key has crossed the network, so its refusal says to replace it.
- **The desk.** Settings › Guild Wars 2 asks the shell (`gw2_ask`, from the control window alone), which hands it to his page (`companion:gw2`), which holds the session; the page answers once (`companion_gw2_answer`) with the brain's words, or why there are none: not sent (offline, not private), refused, a brain without the form, the link dropped, or no answer in 70 seconds. The shell waits 75. The field is a password field, cleared as soon as a key is sent; Register waits for a key's shape; Forget has no confirmation, as `/gw2 forget` has none; what he holds is asked each time he connects.

## What not to build

- **No tool per old command,** and no GW2 through `skills/`.
- **No registration on a surface that cannot prove identity:** the web chat, or a key typed into any chat (Telegram included).
- **No auto-registration of a pasted key,** even a valid one.
- **No role-based "hiding"** on Discord, and no public-context hint: both make opt-in public.
- **No hero points:** the endpoint returns `[]`.
- **No festival dailies** without a signal that the festival is running.
- **No wiki scraper.** `search_web` and `scrape_web` exist, and the wiki returned 503 and 403 to scripts for a whole day.
- **No import of keys from the 2019 bot's `guildwars.db`.** Opting in means asking again.
- **No subtoken mode in v1.** A subtoken lasts at most a year, and deleting the parent kills it. Whether one can mint a longer-lived child is undocumented [A5]. Storing one buys little over a dedicated narrow key and adds an expiry to manage.

## Risks, ranked

1. **The key leaking through a text path nobody listed.** G1's guard, the record factory and the fixed-text errors are load-bearing. A key typed into Discord or Telegram has already reached their servers, and in a guild it is public until deleted.
2. **Secret management.** A lost DPAPI file orphans every key; users register again. The lost-secret rule keeps that possible.
3. **Tool choice by the 20B model.** A wrong `what=` or invented arguments. Four tools with strict enums; the G5 live session asks real questions.
4. **Shapes not yet seen with a real key:** equipment at the pinned schema, the Wizard's Vault account endpoints (also stale until login, [A11]), the 403 body text, bags in `characters?ids=all`.
5. **Index cost.** 373 requests from the shared per-IP bucket on first start, then a diff per game build.
6. **Schema drift.** Pinned `v=`; enums can still grow.
7. **Random "invalid key" answers** [A4]. Mitigated by the 24-hour re-check policy, which never deletes the ciphertext.
8. **Discord friction.** Everyone sees `/gw2`.
9. **ArenaNet terms.** API use is governed by ArenaNet's Content and Website Terms of Use [A14]. No rule found on how third parties store keys. Low risk for a self-hosted bot.

## Open questions for the owner

Each has a recommended default; the defaults are what this plan is written to.

1. **How does your own setup register a key?** `main_local` has no Discord. **Default: the host command (G4) now, a desk Settings form later (G8).**
2. **May GW2 tools answer in public guild channels** (an @mention, `/voice`, a scheduled post to a channel)? **Default: no.** DMs, private Telegram chats, the desk; `GW2_IN_PUBLIC` to change it.
3. **Gate the public lookups (prices, gem exchange, category dailies) behind registration too?** **Default: yes.** It is the literal request, and it keeps everyone else's prompt GW2-free.
4. **May the web chat use a linked key?** **Default: no** (`GW2_WEB_ENABLED` off), because a web name is typed, not proven.
5. **Where does the encryption secret live?** **Default: Fernet; `GW2_KEY_SECRET` in containers; a DPAPI-protected file in `%LOCALAPPDATA%` on Windows.** Nothing beside `fritz.db` or in `.env`.
6. **Item index: mirror the full list, or search only what the user owns?** **Default: mirror**, started by the brain (about 3 minutes, about 6 MB), then diffed per build.
7. **GW2 facts in memory:** skip extraction on GW2 turns and keep GW2 answers out of summaries? **Default: yes to both.** `save_memory` stays. *Changed by the owner after the G5 live re-run: `save_memory` refuses on GW2 turns too (G5, commit 4).*
8. **What happens to a pasted key?** **Default: short-circuit for everyone,** with the "delete it at ArenaNet" copy, and delete the message in a guild when Fritz has Manage Messages.
9. **Two live runs with your own dedicated key?** One `python gw2_store.py probe` after G4, which prints only field names and types, never values. One session of real questions after G5. You enter the key yourself; Claude never handles it. **Default: yes, those two.**
10. **Import keys from the 2019 bot?** **Default: no.**

*Answered 2026-12-08.* The owner asked for the plan to be built, and the defaults stand for 1–8 and 10. For 9, the owner gave a dedicated key for testing in their user environment (`GW_API_KEY`). Probes read it from there, send it only in the `Authorization` header, and never print it or its first half.

### Experiments, not questions

The G4 probe settles four things:
- the equipment and Wizard's Vault shapes at the pinned schema;
- the 403 body text for a missing scope;
- that `characters?ids=all` carries bags;
- the collection endpoints' totals against `X-Result-Total`.

The G5 session checks the model's tool choice on a handful of real questions.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 34)

**35. Guild Wars 2 is opt-in per identity, gated on that identity's validated API key.** Without one, nothing GW2 reaches the model, `/help` or the `/forget` copy, and the `/gw2` data commands only say how to opt in. `GW2_ENABLED` defaults to false. The one exception that applies to everyone: a pasted GW2 key or subtoken is refused. *(owner request, 2026-11-29)*

**36. A GW2 key is entered only where identity is proven**: Discord's modal or the host command (later, the desk's token-gated form). It is never accepted from chat. A GW2-key-shaped string in any chat path is refused and never stored. *(proposed)*

**37. GW2 tools, and GW2 answers in history, reach the model only in private contexts by default.** Private means DMs, private Telegram chats, the desk, and scheduled jobs whose every sink is a DM or a desk. Never the web chat unless `GW2_WEB_ENABLED`. *(proposed)*

**38. Keys are stored encrypted with Fernet, the secret outside the data directory and `.env`**: env in containers, DPAPI on Windows. Fritz never holds tokeninfo `id`. *(proposed)*

**39. Four coarse GW2 tools, not one per old command**, each checking its own scopes when called. *(proposed)*

---

## Appendix A: the 43 old commands

| Command | Endpoint(s) | Key | Disposition |
|---|---|---|---|
| accountinfo, name | account | yes | `gw2_account("summary")`. Drop guild GUIDs; never dump raw |
| fractals, wvw | account (progression) | yes | summary: `fractal_level`, `wvw.rank` |
| world | account (+ `wvw/matches/overview?world=<team_id>`) | yes | summary: the matchup colour. Not `/v2/worlds`, which 404s a team id |
| dailyap | account (progression) | yes | summary: daily AP left from `daily_ap` and `monthly_ap` |
| achievements | account/achievements | yes | drop (a bare count) |
| characters | characters | yes | `gw2_account("characters")` |
| equip | characters/:id/equipment | yes | `gw2_account("equipment")`. Names via batched `items?ids=`, not the stale DB that crashed on misses |
| findall, bank, materials, inventory | bank, materials, characters, per-character inventory | yes | `gw2_find_item`. Adds shared slots, equipped gear, legendary armory |
| item | local DB only | no | the shared index (`gw2_items`) |
| wallet | account/wallet | yes | `gw2_wallet`. The old `all` (79 rows, over 2,000 characters) never sent |
| currencies | local DB | no | the wallet's cached name lookup |
| price | commerce/prices ×30 | no | `gw2_prices`, one batched call |
| coins, gems | commerce/exchange/* | no | `gw2_prices`. The coins maths fixed; small amounts mapped |
| dyes, skins, minis, gliders, mailcarriers, finishers, outfits, recipes, titles | account/* + totals | yes | `gw2_account("unlocks", kind=)`. Totals from `X-Result-Total` |
| nodes, cats | account/home/* | yes | unlocks (+progression) |
| mastery | account/mastery/points, account/masteries | yes | `gw2_account("progress")`. Summarised (the old reply went over 2,000 characters) |
| hp | per-character heropoints | yes | drop: the endpoint has returned `[]` since End of Dragons [A9][A11] |
| dailies | achievements/daily (dead) | no | `gw2_account("vault")` plus allowlisted category dailies |
| permissions | tokeninfo | yes | `/gw2 status` |
| register | tokeninfo | — | `/gw2 register` (modal) or the host command |
| continents, races, professions, dungeons, raids | static | no | drop |
| cathint, quaggans | static | no | drop (quaggans also lost its last chunk) |
| wiki | HTML scrape | no | drop (`search_web`) |

## Appendix B: sources

Checked 2026-11-29 unless noted.

- **[A1]** https://api.guildwars2.com/v2.json?v=latest: the route index (184 routes, 77 of them `auth:true`; `achievements/daily` `active:false`).
- **[A2]** Live probes of https://api.guildwars2.com/v2/… with no key or a fake one:
  - tokeninfo 400/401 as tabled, and the exchange 400s;
  - `achievements/daily` 503 `API not active`;
  - `achievements/categories` lists festival dailies with `tomorrow` in November;
  - `wizardsvault` 200;
  - `exchange/coins?quantity=100000` gives `quantity` 21 (moves with the market);
  - `items` `X-Result-Total: 74527`, 373 pages;
  - `X-Rate-Limit-Limit: 600`;
  - `?search=` and `?name=` ignored;
  - `worlds?ids=<team id>` 404.
- **[A3]** https://wiki.guildwars2.com/wiki/API:API_key (scopes, read-only, revocation, `world` as the legacy home world)
- **[A4]** https://web.archive.org/web/20260309033204/https://wiki.guildwars2.com/wiki/API:Best_practices
- **[A5]** https://web.archive.org/web/20251116051149/https://wiki.guildwars2.com/wiki/API:2/createsubtoken
- **[A6]** https://web.archive.org/web/20251114203442/https://wiki.guildwars2.com/wiki/API:2/tokeninfo
- **[A7]** https://web.archive.org/web/20251115075604/https://wiki.guildwars2.com/wiki/API:2/account
- **[A8]** Wizard's Vault scopes:
  - https://web.archive.org/web/20260310010258/https://wiki.guildwars2.com/wiki/API:2/account/wizardsvault/daily
  - https://web.archive.org/web/20260311121220/https://wiki.guildwars2.com/wiki/API:2/account/wizardsvault/weekly
  - https://web.archive.org/web/20251012053120/https://wiki.guildwars2.com/wiki/API:2/account/wizardsvault/special
- **[A9]** Scopes per endpoint:
  - https://web.archive.org/web/20260226210021/https://wiki.guildwars2.com/wiki/API:2/characters/:id/equipment
  - https://web.archive.org/web/20260216173910/https://wiki.guildwars2.com/wiki/API:2/account/legendaryarmory
  - https://web.archive.org/web/20260227111219/https://wiki.guildwars2.com/wiki/API:2/characters
  - https://wiki.guildwars2.com/wiki/API:2/characters/:id/inventory
  - https://wiki.guildwars2.com/wiki/API:2/account/inventory
  - https://wiki.guildwars2.com/wiki/API:2/account/home/cats
  - https://web.archive.org/web/20251114230603/https://wiki.guildwars2.com/wiki/API:2/characters/:id/heropoints (its API-bug note: always `[]`)
- **[A10]** https://web.archive.org/web/20260701013654/https://wiki.guildwars2.com/wiki/API:Changelog (schema 2024-07-20)
- **[A11]** Issues in gw2-api/issues:
  - https://github.com/gw2-api/issues/issues/106: `X-Schema-Version` CDN bug.
  - https://github.com/gw2-api/issues/issues/85: `ErrBadData`; keys "start working again randomly".
  - https://github.com/gw2-api/issues/issues/122: `wizardsvault` missing from the index.
  - https://github.com/gw2-api/issues/issues/126 and https://github.com/gw2-api/issues/issues/129: Wizard's Vault account data stale until login, cached 60 min.
  - https://github.com/gw2-api/issues/issues/56: heropoints empty.
- **[A12]** https://github.com/arenanet/api-cdi/issues/654: the status matrix (400 deleted or unknown key, 401 malformed, 403 `requires scope`)
- **[A13]** https://www.guildwars2.com/en-gb/news/discover-the-wonders-within-the-wizards-vault-in-guild-wars-2-secrets-of-the-obscure/
- **[A14]** https://web.archive.org/web/20251115175317/https://wiki.guildwars2.com/wiki/API:Terms_of_Use
- **[A15]** https://blishhud.com/docs/modules/guides/gw2api/
- **[A16]** https://pypi.org/project/gw2api/ (1.1.4, 2017-07-09); https://github.com/therealbill/gw2-mcp (Go, AGPL-3.0)
- **[D1]** https://github.com/discord/discord-api-docs/blob/main/developers/interactions/application-commands.mdx: permission overwrites need a Bearer token; subcommands are listed at the top level; guild commands are not in DMs.
- **[T1]** https://core.telegram.org/bots/api#setmycommands

## Appendix C: index entry for `plans/README.md`

> [15. Guild Wars 2](15-guild-wars-2.md) — the owner's 2019 GW2 Discord bot, brought in as an opt-in feature gated on each user's own API key: four coarse tools and a `/gw2` group (Discord cannot hide commands per user, so the data commands only say how to opt in), registration only through Discord's modal or a host command, Fernet-encrypted keys with the secret outside the data directory, and GW2 tools and GW2 history only in private contexts. Feasible, size L, seven slices plus an optional eighth; G1 (pasted keys never reach the chat or the logs) is worth shipping on its own. PR 13 has landed, and the plan was re-cited against master on 2026-12-08. Decisions 35–39 proposed.
