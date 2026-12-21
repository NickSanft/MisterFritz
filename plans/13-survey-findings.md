# 13. What is left — the survey findings, batched

[← back to index](README.md) · [decisions](DECISIONS.md)

_October 2026. Produced by a 117-agent survey workflow run against the tree at `7440e52`. Eight independent lenses swept it — the roadmap in `plans/`, hot-path correctness, persistence and migrations, security and privacy, test coverage, dependencies and unadopted upstream capability, ops/CI/observability, and UX/documentation drift. Every candidate was then reality-checked against the code by a separate agent that had not seen the lens's reasoning, and each significant survivor faced two adversarial refuters: one attacking the mechanism ("can this sequence actually happen here?"), one attacking the value ("even if real, is it worth it for this app?")._

**40 candidates in, 23 out.** Two lenses independently reported the same `"scheduled"` defect, so there are **22 distinct items**. The 17 that were dropped are recorded at the bottom with the reason, so they are not re-proposed next time.

Every file:line below was verified at plan time. The six items in batch A were additionally re-read by hand, because a batch that claims something is broken today has to be right about that.

> Background task chips: the **A2** and **A3** chips are both superseded — that work is done. The `file_tools` symlink hardening under batch C is done too (2026-12-20): containment follows links.

## Grouping rules

Carried over from [plan 11](11-minor-findings.md), which these batches follow:

- **one concern per commit**, so a reviewer holds one idea at a time;
- **independently revertible** — nothing in batch N is a prerequisite for batch N+1;
- **docs, tests and behaviour are never mixed.** A commit that changes behaviour and rewrites the docs describing it hides the behaviour change in the diff.

Batch A is ordered by blast radius, not by effort. Every batch ends with `pytest tests/ -q && ruff check .` before pushing, and every behavioural fix carries a test verified to fail against the old code.

---

## Batch A — the six that break something today

### A1. A failed TTS load silently removes every slash command

**Where:** `main_discord.py:196-204`, `tts.py:50-54`

`on_ready` wraps the TTS bootstrap in `except ImportError` only. But `tts.py:52-54` logs and then **re-raises** whatever `TTS(self.model_name).to(self.device)` threw — a failed download of the ~2 GB XTTS weights, a CUDA OOM, a corrupt model cache, an unsupported device string. None of those is an `ImportError`, so the exception escapes `on_ready` and **every line from `main_discord.py:205` onward never runs**: the scheduler is never built, `relay_housekeeping` never reconciles the reservations a previous process left open or purges expired messages, the admin panel never binds, models are never pre-warmed, `client.add_cog(FritzCommands(...))` at :216 never registers, `client.tree.on_error` at :220 is never installed, and `tree.sync()` at :223 never runs.

The bot logs in and sits there with no commands and no diagnostic. It also makes `README.md:157` ("Without an extra its feature reports itself unavailable rather than crashing") false — true for an absent extra, false for a present but broken one.

**Fix:** broaden the handler to `except Exception`, with an error-level log for the present-but-broken case and the existing warning wording kept for `ImportError` so the README claim stays true for that path. `sayer` stays `None`, so `FritzCommands` still registers and `/voice` reports itself unavailable.

**Risk:** none — it strictly widens a handler. **Verify:** a test that makes the loader raise a non-`ImportError` and asserts the cog still registers.

> **Closed in `15ef73f`.** Also added the harness that executes `on_ready` at all — nothing had, so A2's test has somewhere to live now.

### A2. `on_ready` is not idempotent — a reconnect doubles every schedule

**Where:** `main_discord.py:205-216`, `scheduler.py:279-315`, `scheduler.py:332`

discord.py re-dispatches `on_ready` on every full reconnect, not just the first. Lines 205-206 unconditionally do `schedule_manager = ScheduleManager(client)` then `.start()`, and `start()` reads every row out of `schedules` and `add_job`s it onto a brand-new `AsyncIOScheduler`. The previous manager is never stopped — `ScheduleManager.stop()` is called from nowhere in production code. Both schedulers then run on the same loop with the same job ids, so after one reconnect every persisted schedule fires twice; after N reconnects, N+1 times. Each firing is a full `ask_stuff` turn plus a channel post, and two of them land concurrently on the same LangGraph thread. `client.add_cog` at :216 also raises on the second pass without `override=True`, which is what currently stops `tree.sync()` from running on a reconnect.

**Fix:** guard the process-wide singletons the way `sayer` already is — build the scheduler once (or stop the previous one via the already-defined `stop()`), and pass `override=True` to `add_cog` so the rest of `on_ready` still completes on a reconnect.

**Risk:** low. **Verify:** dispatch `on_ready` twice against a fake client and assert one scheduler, one cog, jobs registered once.

> **Closed in `f165683`**, wider than scoped. Two more things on that path own something process-wide and were re-entered every reconnect: `start_admin_panel` built a second `uvicorn.Server` on the same port (the guard now sits beside the port, keyed on the thread still being alive so a crashed panel can return), and the models were re-warmed. `relay_housekeeping` and `tree.sync` are left deliberately unguarded, with comments saying why — the second is the only thing that repairs a sync which failed on boot. One interaction A1 created is also closed: TTS is retried while it has not succeeded, so an engine arriving late is now attached to the already-registered cog, which the retry otherwise could never reach.

### A3. `migrate_db` bricks a fresh deployment

**Where:** `migrate_db.py:121-133` (the column), `migrate_db.py:58`, `migrate_db.py:63-65`, `migrate_db.py:214-216`

`_ensure_target_schema` pre-creates LangGraph's `writes` table with `blob BLOB NOT NULL`. The pinned checkpointer names that column `value` and declares it nullable (`langgraph/checkpoint/sqlite/__init__.py:160`). Because `CREATE TABLE IF NOT EXISTS` no-ops on an existing table, `SqliteSaver.setup()` cannot repair the drift: once `migrate_db.py` has run against a fresh `fritz.db`, every `put_writes` fails with `OperationalError: table writes has no column named value`. So the documented upgrade path leaves the bot unable to finish a single agent turn, with a cryptic SQLite error and nothing pointing at the migration.

Two companions in the same file: `_migrate_table` copies with `INSERT OR IGNORE INTO {table} SELECT * FROM {alias}.{table}` — positional mapping, so any column-set difference misfiles data or raises; and that raise is swallowed at :63-65, after which main() can still print "0 row(s) copied — Done" and advise removing the old files.

**Fix:** delete the LangGraph table pre-creation entirely and let the checkpointer own its schema — `_migrate_table`'s existing missing-target skip already handles the consequence. Make a swallowed `OperationalError` reach main()'s exit code and suppress the "remove the old files" advice when any table warned.

**Risk:** low, and it only affects a path that is currently broken. **Verify:** a new `tests/test_migrate_db.py` that runs the migration against a temp DB, then has a real `SqliteSaver` complete a `put_writes` against the result.

> **Closed in `79421a4`**, with one addition the plan did not anticipate. Writing the tests showed `INSERT OR IGNORE` does not raise on a rejected row, it *skips* it: a source predating a NOT NULL column lost every row with no exception and a count of zero — indistinguishable from "already migrated", then "Done" and the advice to delete. OR IGNORE has to stay so a re-run is safe, so the copy now verifies arrival by primary key instead.

### A4. The agent books every reminder under one shared pseudo-identity

**Where:** `agent_tools.py:537-552` (`"scheduled"` at :546), `scheduler.py:113-120`, `mister_fritz.py:851`, `mister_fritz.py:944`

`make_schedule_message_tool` takes no identity, so it passes the literal string `"scheduled"` as `user_id` to `schedule_once` — and it is the only caller. `ask_stuff`'s own docstring at `mister_fritz.py:850-851` states the contract this breaks: the value "must be a CANONICAL identity … used verbatim as the memory namespace and, with `channel_key`, the LangGraph thread." Four consequences, each traced through the code:

1. **One memory namespace for everyone.** `extract_memories_background("scheduled", …)` writes into Chroma namespace `("scheduled",)`, which `search_memories_internal` then reads back for any later reminder. A cross-user read, not a theoretical one.
2. **One LangGraph thread for everyone.** `THREADS_PER_CHANNEL` defaults to false, so `thread_id_for("scheduled", channel_key)` returns the bare `"scheduled"` — a single thread shared by every user's reminders in every channel and guild. One person's reminder conversation is replayed into another person's reminder turn.
3. **Invisible to the privacy commands.** `/forget` and `/export` resolve the caller's canonical id, so nothing stored under `"scheduled"` is reachable by either.
4. **`cancel_reminder` cannot cancel it.** That tool keys on the real identity, so Fritz confirms a reminder and then denies it exists.

The tool is not admin-gated: any guild member saying "remind me in ten minutes" reaches it. The `/schedule add` path is unaffected — it stores the real identity.

**Fix:** give `make_schedule_message_tool` a `user_id` parameter like its two siblings at `agent_tools.py:493` and `:515`, and pass it instead of the literal. The call site already has it in scope at `mister_fritz.py:594`. Keep a guarded fallback for the empty/legacy id rather than writing to an empty namespace. No migration — one-shot jobs are not persisted, so nothing in `schedules` carries the bad value.

**Risk:** low. Note the agent cache key comment at `mister_fritz.py:623-625` — the key is meant to be exactly what the closures capture, and `user_id` is already in it. **Verify:** assert `schedule_once` receives the caller's canonical id, and that a reminder's memories land in that namespace.

> **Split and closed.** `e169057` threads the identity (A4a). Consequence 4 needed its own commit, because `remove_schedule` reads the schedules table and a one-shot never enters it — so no identity fix alone could make one cancellable. `00e58d0` makes `remove_schedule` and `remove_all_for_user` consult the job store, keyed on the owner the job now carries (A4b), which also closes the `/forget` gap.

### A5. Neither deployment persists the database

**Where:** `docker-compose.yml:28`, `fritz_utils.py:71-73`, `infra/k8s/configmap.yaml:16`, `infra/k8s/deployment.yaml:58`

`DB_NAME` is `fritz.db`, and both `CHAT_DB_NAME` and `SCHEDULE_DB` default to it, so one file holds the LangGraph checkpoints, the relay messages and block table, the identity aliases and the schedules. Compose mounts `./chat_history.db:/app/chat_history.db` — a path nothing in the codebase opens, as `.env.example:214` itself documents. So `/app/fritz.db` lives on the container's writable layer and is destroyed by `docker compose down`, a rebuild, or any image update. The k8s manifests mount nothing either.

This lands squarely on a recorded decision. [DECISIONS.md](DECISIONS.md) #22 keeps placed blocks out of `/forget all` on the grounds that a privacy command must not become a safety regression — and a container restart does exactly what that decision forbade, silently, with no command run and no audit line. Second trap: because `./chat_history.db` does not exist in the repo, Docker creates a *directory* at that host path on first `up`.

**Fix:** mount what the code actually opens. Prefer a `./data` directory plus `DB_NAME=/app/data/fritz.db` over a bare file bind, which avoids the missing-source-becomes-a-directory trap entirely; add `./workspaces` and the audit log. For k8s, either drop `CHAT_DB_NAME` from the configmap so the three stay unified, or give the deployment a volume.

**Risk:** medium — it changes where data lives. **Verify:** `docker compose up`, send a message, `docker compose down && up`, confirm the conversation and a placed block survive.

> **Closed in `21eafcf`**, and the premise needed one correction: k8s does have a PVC, with subPath mounts for input, output and chroma_store. The hole there was that `CHAT_DB_NAME` named a path on none of them while `DB_NAME` kept its working-directory default — the same loss, less visibly.
>
> Nothing moves: input, output and chroma_store keep their paths, and only the state that was never persisted is new. Three things turned up alongside: `.gitignore` covered `fritz.db*` but not `./data`, `./workspaces` (somebody else's files) or `audit.log` (which names the people `/forget` was run for); and `.chat_cookie_secret` cannot sensibly be mounted, so the docs now say to set `CHAT_COOKIE_SECRET` for any container rather than have every chat session signed out on restart.
>
> The tests read the manifests against what the code resolves, in a subprocess, because `conftest.py` sandboxes every one of these paths and an inherited environment would have made them pass whatever the manifest said. Verified against `docker compose config` too; no container was started, since that would connect to Discord as the live bot.

### A6. Two overlapping turns silently lose an exchange

**Where:** `mister_fritz.py:926` (`app.stream`), `mister_fritz.py:962`, `main_discord.py:417-427`, `fritz_utils.py:550`

Nothing serialises `ask_stuff` per thread. `thread_id_for` returns the bare identity by default, so one person's DMs and every channel they mention Fritz in share a single LangGraph thread. The blocking pool allows 8 concurrent calls and `on_message` offloads every message onto it with no per-user gate. Two turns that overlap — a follow-up sent while the first reply is still streaming, a DM plus a channel mention, or the duplicated firings from A2 — both stream against the one `SqliteSaver`. The saver's internal lock makes each individual DB operation safe, which is the only property plan 08 ever claimed; it does not make a read-modify-write turn atomic. The later writer wins and one question with its answer disappears from history. No error, no metric, no log line: it presents as the agent randomly forgetting things, indistinguishable from the model being bad.

**Fix:** a per-thread-id gate around the `app.stream` loop inside `ask_stuff`, modelled on the existing `_summarize_inflight` / `_summarize_lock` pattern at `mister_fritz.py:323-324` — a dict of thread id to lock behind one module lock, entry removed when the last waiter releases so it does not grow per channel. Inside `ask_stuff` rather than in `on_message`, so the Telegram adapter and the scheduler get it too.

**Risk:** medium — it introduces waiting where there was none, so a long turn now delays a follow-up instead of corrupting history. That is the intended trade. **Verify:** two concurrent `ask_stuff` calls on one thread; assert both exchanges survive in the checkpoint.

> **Closed in `09cc25f`.** The hazard was measured rather than argued: an interleaved read-append-write against a real `SqliteSaver` keeps only the first exchange, and that stands as a canary for the day the checkpointer starts serialising turns itself. One turn runs per thread with at most one more waiting — the cap is small because a waiter holds a pool thread, so an unbounded queue would let one person stall the bot for everyone.
>
> Implementing it surfaced something the plan missed: `_run_task` posts the returned text straight into the channel, so a refused scheduled turn would have delivered the refusal *as* the reminder and lost the real one. `ask_stuff` therefore takes `may_wait`, and the scheduler is its one caller. `_run_task` also got its first test, which is part of what batch **E2** is about.

---

## Batch B — the privacy and feedback commands tell the truth

| # | Where | What |
|---|---|---|
| B1 | `bot_commands.py:674`, `:684`, `:695`, `:233` | Four destructive handlers do their blocking store work **before** responding, so they can blow Discord's 3-second deadline after the data is already gone — the user is told it failed. Insert `defer(ephemeral=True, thinking=True)` and switch to `followup`, copying the shape already at `:471-492`. |
| B2 | `privacy.py:57`, `:79`, `:152`, `:180`, `:198`, `:235`, `:277` | Every operation behind `/forget` and `/export` catches `Exception` and returns a neutral `0` / `False` / `[]`, so a total store failure renders as success. `count_conversation_checkpoints` has a bare `except` with no log line at all. Give the command layer a way to tell the two apart. |
| B3 | `main_discord.py:110-118`, `:128` | `_perform_update` retries a failing `message.edit` with no attempt limit and never clears `pending_text`. `NotFound` and `Forbidden` are both `HTTPException` subclasses, so a deleted placeholder is an infinite 404-every-2-seconds loop for the life of the process. Treat those two as terminal; bound the rest. |
| B4 | `stt.py:103-108`, `main_discord.py:392-394` | `transcribe` returns `None` both for an exception and for an empty transcription (`return text or None` — silence, a very short clip). For a voice-note-only message that `None` becomes the prompt. Tell the user it could not be transcribed. |

**Risk:** low throughout. **Verify:** B1 and B3 each need a test that fails against the old code; B4 is observable by sending a silent clip.

> **Closed.** Four commits, one per item. Three things worth carrying forward:
>
> - **B2 reached further than the table suggests.** Making the operations raise meant every caller had to decide what a refusal means, so it touched `privacy.py`, the three slash commands (now one shared body, because they differed only in wording and that is exactly where "a failure reads as a success" would return), `/forget all`'s report, `/export`, and the admin panel. The panel is handled deliberately more lightly: it is an operator's view, not a promise to the person whose data it is, so a refusal there is a `"?"` in a listing cell and an `error` field in the audit line. Four existing tests encoded the old silence, one of them named `test_a_store_failure_is_reported_as_nothing_removed` — which was the bug in a sentence.
> - **B3 removed code rather than adding it, twice.** A reset-on-success for the retry counter turned out to be unreachable (a clean edit clears `pending_text`, so the loop ends), and the test written for it could not pass against correct code — which is how that came to light. B3 also goes slightly beyond the table: `final_update` now sends the reply to the channel when the placeholder is gone, because the point of the item is that a deleted placeholder must not cost the answer.
> - **Two of my own tooling slips were caught by exit codes, not by me.** Piping `pytest` into `tail` masked its status and let B1's commit land with a failing test (amended), and an unbounded `str.replace` in a patch script rewrote two assertions it had no business touching. Both are why the suite is now run without a pipe before each commit.

---

## Batch C — exposure and workflow hygiene

| # | Where | What |
|---|---|---|
| C1 | `observability.py:224-225`, `main_discord.py:467` | `start_metrics_server` hard-codes `0.0.0.0` with no bind knob, serving the full counter set and `/health` unauthenticated on every interface. Add `METRICS_HOST`, default `127.0.0.1`, and a README row. |
| C2 | `admin_panel.py:86`, `:125`, `:1231`, `admin_templates/*.html` | The five destructive POST routes have no CSRF defence of any kind, and because the panel authenticates with **Basic** rather than a cookie there is no `SameSite` protecting it. A `Sec-Fetch-Site` check inside `_BasicAuthMiddleware`, falling back to an Origin-vs-host compare and allowing the header-less non-browser case. |
| C3 | `.github/workflows/ci.yml:15`, `release.yml:58`, `:81` | No `permissions:` block on `ci.yml` (which runs PR-head code through `pip install -e` and `conftest.py`) or on `test-image` / `canary-deploy` (which holds cluster credentials). Every third-party action is on a moving tag. Add least-privilege blocks and pin by SHA; `release.yml:17-19`'s `packages: write` is load-bearing — leave it. |

Also here, for sequencing only: the queued **`file_tools` symlink hardening** — `os.path.normpath` collapses `..` textually without following links, so a symlink inside a workspace that points outside it passes containment at `file_tools.py:108-110`, `:506`, `:524`. It has its own chip. *Done 2026-12-20:* every check follows links (`_real`, `_within`: `os.path.realpath`, symlinks and Windows junctions alike), in `_resolve_safe_path`, `list_directory` and `search_files` (a link leading out is named, never followed), and `execute_command`'s arguments, a `--name=value`'s value too.

> **Closed.** Three commits. Two notes:
>
> - **C1 is not simply "bind localhost".** A container has to bind every interface, and for good reasons that are now asserted rather than assumed: Prometheus scrapes `misterfritz:8000` across the compose network, and the kubelet's liveness and readiness probes reach `/health` on the pod IP. So the default is `127.0.0.1` and the image sets `0.0.0.0`, with the reasoning beside the line that does it — otherwise it reads as an override for nothing and gets "fixed". Two tests fail if the scrape target becomes loopback or the probes stop using the metrics port, either of which would make the override unnecessary.
> - **C3's `permissions: {}` only fits one of the two jobs.** The smoke test checks out code, so it gets `contents: read` rather than `{}` — `{}` would break it the day this repository is private. `canary-deploy` genuinely needs nothing from the repository: no checkout, no action, and it talks to the cluster with `KUBECONFIG_B64`. The job holding credentials is the one that can now do least. Pinning actions to commits also costs something, said out loud in each file: they no longer update themselves.
---

## Batch D — dependency moves with real advisory content

| # | Where | What |
|---|---|---|
| D1 | `requirements.txt:279` | `pypdf` 6.4.2 → **6.19.0**. 45 in-range CVEs, every one fixed, highest required release 6.19.0. No release exists in the 6.4.x line after 6.4.2, so this is a minor move, not a patch bump. The cluster reads like a fuzzing campaign against malformed PDFs — infinite loops and unbounded allocation on crafted files, which `document_engine` feeds from the watched folder. Worth capping that ingestion path at the same time. |
| D2 | `requirements.txt:239` | `nltk` 3.9.2 → **3.10.3**. 44 in-range CVEs, the most of any pin. 3.10.3 clears all but CVE-2026-33236 (Downloader path traversal), which has no fixed release — so also stop ingestion reaching for corpora at import (`document_engine.py:27`, `:33`, `Dockerfile:51`). |
| D3 | `requirements.txt:277`, `pyproject.toml:31` | discord.py 2.6.4's own metadata declares `PyNaCl<1.6,>=1.5.0` for its voice extra; this repo pins `PyNaCl==1.6.1` and declares `PyNaCl>=1.5` as a core dependency, above that ceiling. pip never evaluates the extra's constraint because PyNaCl is declared directly. Record the ceiling rather than discovering it through a voice bug. |

> OSV's version filter is unreliable for these packages — it returns every advisory for a package regardless of version. The counts above come from walking the `introduced`/`fixed` events in the full records. Re-verify the same way rather than trusting a filtered query.

> **Closed, and re-verifying produced two corrections to this plan.**
>
> - **D2's premise was wrong.** CVE-2026-33236, the nltk Downloader path traversal, is not unfixed: its GHSA record says `last_affected=3.9.2` and lists no fix, while the PYSEC record for the **same CVE** says `fixed=3.9.4`. This plan read the GHSA one. nltk 3.10.3 clears all forty-three CVEs that applied to 3.9.2, not "all but a handful". The bump also brings `defusedxml`, which is new in the lock and not incidental — the Downloader parses a remote XML index, and parsing it defensively is part of how that traversal was closed.
> - **D3 was bigger than a note.** PyNaCl 1.6.1 carries CVE-2025-69277 (libsodium accepting some ed25519 points outside the main group), which this plan did not mention. It is `introduced=0, fixed=1.6.2`, so dropping **under** discord.py's declared `PyNaCl<1.6` ceiling would not have avoided it either. The pin went to 1.6.2, still above that ceiling, deliberately; a test now fails if discord.py ever relaxes it, so the explanation gets removed rather than going stale.
>
> Counts after deduplicating by CVE: forty-five for pypdf 6.4.2 and forty-three for nltk 3.9.2, which matches this plan — the first pass, before dedup, read 89 and 85, because OSV lists the same CVE under both GHSA and PYSEC ids.
>
> The ingestion cap (`DOC_MAX_FILE_MB`) bounds the input, which covers the allocation class. It does **not** stop a small crafted file from sending a parser into a loop, and the thing that would — a timeout on the ingestion pool — does not exist: `future.result()` at `document_engine.py:465` has none, so one hung child blocks start-up indexing the way a dead placeholder used to block a turn. Raised as its own task rather than bolted onto a dependency bump.
>
> Two test-design notes worth carrying: the cap's tests had to stub every loader, because under the mutation that removes the cap the real parsers were handed 1.5MB of junk and the run hung — a test for a guard must not depend on what the guard prevents. And the venv was resynced for four packages only; three pre-existing lock/venv differences (`opencv-python-headless` behind, `setuptools` ahead, `python-telegram-bot` an uninstalled opt-in floor) were left alone rather than swept into a security bump.

---

## Batch E — the code that has never run in a test

| # | Where | What |
|---|---|---|
| E1 | `storage.py:134-211` | `ChromaStore` is the only store production code constructs, and **not one of its data methods is ever executed** — `get`, `mget`, `put`, `mset`, `delete`, `mdelete`, `yield_keys`, `search` all have zero executed body lines. `/forget` and `/export` of memories are proven only against `MagicMock`s. A real-store class modelled on `tests/test_store_trust.py:270-295` with `FakeEmbeddings` needs no Ollama and runs in seconds. |
| E2 | `scheduler.py:90-130`, `:215`, `:258` | `tests/test_scheduler.py` has 20 tests, all about rows and trigger parsing. The callback the jobs are registered with never runs: `_run_task` has zero executed body lines, including the `fetch_channel` recovery and its `NotFound` / `Forbidden` skips. `schedule_once` and `remove_all_for_user` never execute either — which is why A4 survived this long. |
| E3 | `observability.py:185-230` | The documented operational surface is entirely unexecuted: `start_metrics_server`, its thread body, the uptime updater, and `_MetricsHandler.do_GET` with its `/metrics`, `/health`, 503-without-prometheus and 404 branches. README documents the port and both endpoints; Prometheus scrapes them. Stand it up on port 0 and assert the four branches. |

**Note:** E1 and E2 are not coverage theatre — each covers a path a user's data actually travels. Do them after batch A so they test the fixed behaviour, not the broken behaviour.

> **Closed.** `storage.py` 69% → 100%, `scheduler.py` 87% → 100%, `observability.py` 80% → 99%. Three things worth keeping:
>
> - **E1 caught the failure mode it exists to prevent, in its own first draft.** The round-trip test patched only `storage.get_default_chroma_store`, and `agent_tools` binds that name at module scope — so the test passed while both halves quietly used the real singleton. Both bindings are redirected now, and each production-path test asserts the write landed in the temp store before going on. The invariant that needed real storage is the one a mock agrees with unconditionally: `put` writes the `namespace` field that `search`, `delete_namespace` and `export_namespace` all filter on, and those two sides agreeing is exactly what failed once before (see privacy.py's module docstring).
> - **Two tests were too weak until a mutation said so.** The WAL checkpoint test asserted a log line that a PRAGMA truncating nothing also produces; it now holds a writer connection open and asserts the write-ahead log goes from ~927KB to zero. Measured before asserting.
> - **One branch is deliberately left off the report.** `observability.py`'s `except ImportError` for a missing prometheus_client cannot run in-process, and reloading the module to force it would hand every other module a different `METRICS` object than the one it imported. It is asserted in a subprocess instead.
>
> `pytest-cov` was installed into the venv for this batch. It is a declared dev dependency (`pyproject`'s `[dev]` extra) that the local venv was missing, and CI already gates on `--cov-fail-under=60`.

---

## Batch F — CI never builds or boots the image

**Where:** `.github/workflows/ci.yml` (no docker step at all), `release.yml:75-86` (the smoke test), `:108-109` (the canary's reference), `Dockerfile:90` (the entrypoint)

*The citations above were wrong when this was written and are corrected here: `ci.yml:33` is a checkout pin, `release.yml:45` a metadata action, `:71-72` a permissions key, and `Dockerfile:63` a comment. A reviewer following them landed on none of the things described.*

`Dockerfile`'s `ENTRYPOINT ["python", "main_discord.py"]` is never executed anywhere in CI. `ci.yml` has no docker step, so the image is first built on a `v*` tag. Four gaps compound: the dependency set the image uses is never installed in CI (`ci.yml` installs `-e ".[dev]"` from pyproject's floors, the Dockerfile installs pinned `requirements.txt`, and `test_packaging.py` only parses that file as text); the release smoke test runs a different program from the entrypoint; and it pulls a tag that may never have been pushed.

**Fix:** build the image in `ci.yml` and boot it with a fail-fast command that exercises the real entrypoint's imports. **Verify:** break a pinned version deliberately and confirm CI goes red.

> **Closed.** `d970b0c` (the floors/pins split), `3c2bfbe` (the unstructured bound), `9129658` (buildx), `81a2848` + `219eb38` (preflight), `1fc9e7f` (the smoke test), `c00da3f` (the canary), `2cd9cd6` (the image build in CI), `6be15cd` (action pins), `4ec1b49` (the README).
>
> Batch F was larger and worse than this entry says, and verifying it before
> changing anything is what found the difference. Ten agents, six on
> independent questions with adversarial skeptics on the three that would have
> cost the most if wrong.
>
> - **The release workflow has NEVER completed a run.** Four tags, four
>   failures, and this entry did not know it. Cause, settled rather than
>   guessed: `cache-to: type=gha` with no `docker/setup-buildx-action` step, so
>   buildx ran on its default `docker` driver, which reports `CacheExport=false`
>   without the containerd image store, and aborted in `toSolveOpt` before
>   reading the Dockerfile. The logs are expired, so it was pinned down from
>   what survives — the jobs API gives step durations of 1-3s, and the
>   annotation's docs URL is passed by exactly one of five `notSupported()` call
>   sites in the whole buildx tree, vendor included.
>
> - **CI was already red, and had been since batch D closed.** Four tests in
>   `test_packaging.py`, passing here and failing there, and the reason is this
>   entry's own first gap: CI resolved pyproject's floors, `unstructured>=0.18`
>   resolved to 0.27.25, and unstructured 0.21.0 replaced nltk with spaCy eight
>   months ago. The tests were right; the environment was never the one they
>   were written about. I shipped two commits on top of that red while
>   reporting the suite green from this machine.
>
> - **Three more faults in the smoke test, none of them in this entry.** The
>   image reference was built by hand from `github.repository`, so it asked for
>   `ghcr.io/NickSanft/MisterFritz` — not a tag that was missing, but not a
>   parseable reference at all, since an OCI repository name is lowercase-only.
>   The tag was the full 40-character sha where `type=sha` publishes seven. And
>   the program it asked for was appended to an exec-form `ENTRYPOINT` rather
>   than replacing it, so `docker run <image> python local-sim/mock_fritz.py`
>   ran `python main_discord.py python local-sim/mock_fritz.py` and
>   `main_discord` read no arguments at all. The canary job had the same
>   reference defect, and that is the job holding cluster credentials.
>
> - **What the entry framed as one fix became nine commits**, because "boot the
>   image" needs something to boot: `preflight.py`, reached as
>   `python main_discord.py --preflight`, running what a boot runs minus
>   Discord. The check worth most is the one only an in-image run can make: the
>   Dockerfile bakes two nltk corpora and separately sets
>   `AUTO_DOWNLOAD_NLTK=false`, two build steps that nothing checked agree, and
>   tokenising one sentence proves they do.
>
> **Not done, deliberately, and measured rather than assumed.** The Dockerfile
> has no CPU index, so `pip install -r requirements.txt` pulls the CUDA torch
> wheels and fifteen `nvidia-*` packages: ~4.5 GiB downloaded, ~8.5 GiB
> installed, ~57% of the closure, for libraries an image with no GPU anywhere
> in `infra/` cannot use. Adding `--extra-index-url https://download.pytorch.org/whl/cpu`
> (which `ci.yml`'s full-deps job already passes, with a comment warning about
> exactly this) takes it to ~0.85 GiB down and ~2.7 GiB installed and the pip
> layer from ~7 minutes to ~1.5. It is left alone because xformers
> 0.0.33.post2's wheel is CUDA-built and wants `torch==2.9.1`, and whether
> `import xformers.ops` survives against `2.9.1+cpu` needs one real run nobody
> here can do. **This is the first thing to pick up after batch F**, and it
> makes the nightly build cheap enough to reconsider per-push.
>
> **Still true after all nine commits: none of the release path is verified.**
> There is no green build in this repository's history, and the local-sim
> canary that advertises itself as a full pipeline simulation builds a
> thirteen-line mock. The next `v*` tag is the first real test of it. Three
> things to know before pushing one: `infra/k8s/*` still carries literal
> `OWNER` placeholders so the canary cannot reach a cluster; those manifests'
> probes work only because the Dockerfile bakes `METRICS_HOST=0.0.0.0`, which
> no manifest records; and `ubuntu-latest` migrates to Ubuntu 26 from
> 2026-10-19, which will confound a first run attempted around then.
>
> Smaller things found and left for their own commits: `.dockerignore`'s
> patterns are root-anchored, so a developer's local `docker build` ships
> `.claude/` — 2.3 MB including a second copy of `tests/` — straight past
> the `tests/` exclusion, and `__pycache__` should be `**/__pycache__`. CI
> checkouts only take tracked files, so this is not a defect in the build this
> batch added. `*.exe` in `.dockerignore` is now dead. The image has no
> `EXPOSE` and no `HEALTHCHECK`, while `Dockerfile.mock` has the former. And
> three more tests in `test_packaging.py` make assertions about the installed
> environment that pass today by luck rather than design — the constrained
> install is what makes them meaningful, and it is now in place.
>
> **The image has now been built and booted, and two estimates in these
> commits are wrong.** Run 38290801171, dispatched manually against master
> after the batch landed, is the first time any automation has built this
> Dockerfile. All three jobs passed. What the entrypoint reported from inside
> the image:
>
> ```
> preflight: 5 checks
>   ok    modules a boot never loads: imported migrate_db, migrate_identity
>   ok    configuration: validate_config passed, version 0.1.0
>   ok    command surface: 19 commands: Block this sender, about, ...
>   ok    document corpora: punkt_tab split 2, tagger tagged 9
>   ok    metrics server: 127.0.0.1:8000 /health ok, /metrics 2735 bytes, 404 works
> preflight passed
> ```
>
> The corpora line is the one that could not be checked anywhere else: the
> Dockerfile's `nltk.download` bake and its `AUTO_DOWNLOAD_NLTK=false` are two
> independent build steps, and that line is them agreeing. The
> no-configuration run behaved as designed too — with neither variable set,
> `configuration` failed with "Missing required configuration" and the other
> four checks still ran, so `.dockerignore` really did keep config.json out.
>
> **Correction 1, the one that matters: the build takes 6m22s, not 15-30
> minutes.** Boot adds 10s; the whole job is 6m51s, with no layer cache at
> all. `2cd9cd6` justified keeping this off the push path with the larger
> figure, which was arithmetic on measured wheel sizes and download rates
> rather than an observation, and it was pessimistic by a factor of two to
> five. At seven minutes, per-push is defensible, and per-push filtered to
> commits touching `Dockerfile` or `requirements.txt` plainly is. Left as-is
> because changing the trigger on the strength of one run is the same mistake
> in the other direction — but the number in that commit message should not
> be trusted.
>
> **Correction 2:** the CPU-index item above is still worth doing, but for
> image size (~8.5 GiB installed, ~5 GB pushed) rather than for build time.
>
> Still unverified, and unchanged by this: the RELEASE path. No `v*` tag has
> been pushed since the fixes, so buildx-with-a-driver, the digest reference,
> the GHCR login and the canary's reference have all been reasoned about and
> none has run.
>
> 72 mutations RED across the nine commits, counted from the specs rather
> than added up from the commit messages, two of which overstate their own
> run by one. Four guards were blind until a
> mutation said so. Two asserted over every CI run-script joined together, so
> the real boot could be changed to anything while a later step kept the word
> `--preflight` in the file. One asserted an advisory was NAMED but not that
> the release fixing it was, so the sentence the floor rests on could be
> deleted. And one checked the README against a hardcoded list of CI triggers
> rather than against the triggers the file declares, so a new one slipped
> past. One mutation stayed GREEN and is recorded as not a degradation:
> removing a sentence of prose about `--preflight` while both the flag and a
> runnable command for it remain.

---

## Batch G — documentation that is missing rather than stale

| # | Where | What |
|---|---|---|
| G1 | `README.md:7-22`, `:26-44`, `:221-245` | The relay shipped in six PRs and is **invisible** in every document a user or operator would read: zero occurrences of "relay" or "/tell" in the README — not in Features, not in the slash-command table (which does list `/forget` and `/export`), and not one row for any of the seven `RELAY_*` knobs, including `RELAY_ENABLED`, which defaults to false. The Tunables table is 41 rows short overall. |
| G2 | `fritz_utils.py:242`, `:797-801`, `.env.example:111-112` | `RELAY_AGENT_TOOL_ENABLED` gates nothing: plan 12's PRs 8-9 are unbuilt, and the knob's only consumer warns solely when it is true *and* `RELAY_ENABLED` is false. So `true`+`true` is accepted silently and does nothing, while `.env.example` advertises it as a working feature. Either build phase 2 or make the knob say it is inert — the ten-line version is the warning plus a comment clause. |

> **Closed.** `abbab8c` (G1), `5b6cf37` (G2).
>
> - **G1's count was wrong, and re-deriving it mattered.** The survey said the
>   configuration table was 41 rows short; it was 49 of 77. `.env.example`,
>   which I had previously measured as complete, was missing four — `LOG_LEVEL`,
>   `LOG_FORMAT`, `METRICS_PORT` and `CHROMA_PATH`. My first audit could not see
>   them because it scanned for the helper names the audit itself knew about. The
>   rule in `tests/test_docs_match_the_code.py` is blunter on purpose: any
>   SCREAMING_CASE string in a call's first argument position, four false
>   positives listed with reasons.
>
> - **Three of G1's relay assertions passed with the section deleted.**
>   `index("## Direct-message relay")` also matched inside the
>   `### Direct-message relay` sub-heading of the configuration table, so the
>   slice began at the table and ran 10,477 characters through Identity. The
>   tests slice on line-exact headings now and the sub-table is renamed
>   `### Relay settings`. Found by mutating the section away and watching the
>   tests hold — which is the whole argument for doing that before committing.
>
> - **G2 chose "say it is inert" over building phase 2.** The item offered
>   either. Building an agent-facing DM tool is a capability decision, not a
>   documentation fix, and it does not belong in a batch about documents. What
>   shipped is the warning firing whenever the knob is set — it previously
>   needed `RELAY_ENABLED` to be false as well, so `true`+`true`, the one
>   configuration that reads as working, was accepted in silence. The knob's
>   name is kept so the switch exists before the capability does.
>
> - **The warning's central claim is now a test.** It says no code reads the
>   setting, so `test_nothing_in_the_tree_reads_the_knob_except_this_check` greps
>   every top-level module. The day phase 2 lands, that test fails and asks for
>   the warning to go — rather than the warning quietly becoming the lie.
>
> 21 mutations RED across the two commits.

---

## Needs a decision before it can be planned

The completeness critic asked what the eight lenses structurally could not see. Four answers, each verified against the code, and each raising a question that belongs in [DECISIONS.md](DECISIONS.md) rather than being settled by whoever writes the patch.

**1. Nothing in the system says what "9am" means.** `ScheduleManager` builds bare `CronTrigger(minute=…, hour=…)` triggers (`scheduler.py:79-82`), and APScheduler resolves an unspecified timezone to the host's local zone. The `schedules` table has no timezone column — only `created_at`, which is UTC. So `/schedule list` echoes `0 9 * * *` back with no zone, and the hour is defined by an implicit property of the machine, never recorded, and silently changes meaning across a DST boundary or a host move. **Question:** per-user timezone, one configured bot timezone, or UTC-with-display-conversion? *Answered (plan 14, PR 14, the owner's call on 2026-11-26): one configured zone, `SCHEDULE_TIMEZONE` (the host's by default), kept with each schedule, which fires in it; one made before keeps the host's.*

**2. There is no stop path.** No signal handling anywhere in the repo, and discord.py installs none — `client.run` catches only `KeyboardInterrupt`. Under `SIGTERM`, which is how `docker compose stop`, a k8s rolling update and the Argo canary all stop a process, Python's default handler kills the interpreter outright: `atexit` never fires, so the document ingestion worker and the watchdog observer are abandoned, in-flight turns vanish, and pending reminders are silently voided. The relay already accepted the principle that a promise the user watched the bot make must not vanish without a word. **Question:** how much of a turn is worth draining on shutdown, and what should the next boot say about what the stop interrupted?

**3. The `skills/` extension point has no contract.** It is the one documented way a user extends this bot, and the one surface with neither validation nor a single test. The loader checks only that `register()` returned a dict (`agent_tools.py:478-483`), not that each value is the `(tool, description)` tuple its consumers require — so the easy mistake survives the loader's `try/except` and detonates later at import. A skill may also silently shadow a core tool, including the relay and schedule closures whose guardrails live in their factories. **Question:** reject-and-log a malformed skill, or refuse to boot? And is shadowing a core tool ever legitimate?

**4. Nothing bounds a turn or a user's share of the pool.** `BLOCKING_POOL_SIZE` defaults to 8 and every Discord message holds one of those threads for the whole turn. `OLLAMA_TIMEOUT` caps a single request, not a turn: with `AGENT_RECURSION_LIMIT` at 40 and `ToolRetryMiddleware(max_retries=2)`, one turn can legitimately hold a thread far longer than the comment at `fritz_utils.py:85` implies. Bounding the pool was right, but it turned a slow path into a shared one — one pathological turn now degrades the whole bot, and the symptom is a placeholder that never resolves. **Question:** a turn deadline, per-user admission, or both?

---

## Dropped — considered and rejected

Recorded so they are not re-proposed. Each was killed because the mechanism was real but the trigger cannot occur here, or because something already in the code blocks the consequence. One was simply not real.

| Lens | Candidate | Why dropped |
|---|---|---|
| roadmap | Relay docs including `/help` and an `/about` data-storage disclosure | Refuted as framed; the narrower README gap survived as **G1** |
| roadmap | Mirror `relay.*` / `discord_commands.*` counters into Prometheus | Factual core right, mechanism does not survive reading the code |
| roadmap | Move the last `run_in_executor(None, …)` sites onto the bounded pool | Line numbers accurate, but the sequence cannot produce the claimed consequence |
| data | A retention policy for `checkpoints` / `writes` | "One unbounded store" premise is false |
| data | Key extracted memories by derived key rather than a fresh `uuid4` | Trigger essentially does not occur here |
| data | Make `migrate_identity --apply` survive a primary-key collision | Mechanism real and reproduced; headline framing and trigger refuted |
| data | Make `migrate_identity` follow `CHAT_DB_NAME` | Mechanism real; consequence, reachability and the proposed fix all refuted |
| security | Keep `.chat_cookie_secret` and the audit log out of the image and git | Facts right, mechanism for the claimed consequence does not exist here |
| security | Enforce `CHAT_ALLOWED_USERS` on the request path; rotation revokes sessions | Refuted — the gap is narrower than claimed |
| tests | The document engine's query graph and loaders are mocked away (37.5%) | Coverage arithmetic right; every consequence is blocked by something already present |
| tests | No `@tool` entry point is ever invoked; memory/profile readers untested | **Not real** — headline and principal consequence both wrong |
| deps | A second patch-bump pass across ten pins | Refuted on mechanism; D1/D2 are the two that actually matter |
| deps | Adopt langchain 1.4 `ContextEditingMiddleware` for the 4096-token budget | Individual facts accurate, the sequence they imply is not |
| ops | Make `/health` able to fail on gateway disconnect | Refuted as framed — the literal-response observation is true, the framing is not |
| ops | `infra/k8s` as committed runs two bots and resets the token to `REPLACE_ME` | Each sub-claim's consequence is blocked by a distinct mechanism in the files |
| ops | The canary analysis gate cannot detect a bad canary of this workload | Central mechanism wrong, both examples wrong, trigger cannot occur |
| ux | `/gen` should report the missing `[image]` extra; stop advertising `generate_image` | Central code reading accurate; the mechanism that would make it matter is not |

---

## Status

| Batch | Items | State |
|---|---|---|
| A | 7 (A4 split in two) | **CLOSED** — `15ef73f` (A1), `f165683` (A2), `79421a4` (A3), `e169057` + `00e58d0` (A4a/b), `21eafcf` (A5), `09cc25f` (A6) |
| B | 4 | **CLOSED** — `07d5e51` (B1), `deb89ed` (B2), `c18128b` (B3), `f944a5c` (B4) |
| C | 3 (+ queued symlink chip) | **CLOSED** — `9b528c0` (C1), `48ade51` (C2), `aa8492d` (C3). The symlink chip closed 2026-12-20 |
| D | 3 | **CLOSED** — `c076d0f` (versions), `39d1fa7` (ingestion cap), `5eac578` (corpora) |
| E | 3 | **CLOSED** — `eac8f13` (E1), `4073378` (E2), `36d8a91` (E3) |
| F | 1, which became 9 | **CLOSED** — see the note under batch F. The item understated it: the release workflow had never once succeeded, CI was red, and three faults in the smoke test were not in the entry at all |
| G | 2 | **CLOSED** — `abbab8c` (G1), `5b6cf37` (G2) |
| Decisions | 4 | awaiting answers in [DECISIONS.md](DECISIONS.md) |
