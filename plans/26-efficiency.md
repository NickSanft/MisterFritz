# 26. Lighter: what Fritz costs this PC

[← back to index](README.md) · [plan 08 — the latency tax](08-latency-tax.md) · [plan 14 — the desktop companion](14-desktop-companion.md) · [plan 18 — Fritz's own body](18-fritz-model.md) · [decisions](DECISIONS.md)

_Written 22 December 2026, from the tree at `afc2206`. The owner asked for research into the brain's and the app's efficiency: memory leaks, and whether Fritz's CPU, GPU and memory use can come down, with a new phase for the high and medium items. Brought up to the tree at `726c0f0` on 24 December, 53 commits later. Of the slices, E0–E7, all are built: E4's second half on 23 December, and on the 24th E0, E1, E2, E3, E5, E6, E7 and E4's first half. E3, E5 and E6 were measured in the app that evening. What it turned up, the closed Settings page piling up time formatters, is fixed (*Found along the way*). Plan 14's build conventions hold (build plan § 0): one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol._

_How it was checked: Ollama's own logs from 18 to 22 December, the brain's real code run against a stand-in for Ollama, the desk's built pages in a headless Edge on this PC's Intel GPU, three audits of the code, whose 20 high and medium findings another reader then tried to refute (none fell, 12 were corrected), and one of the web, which nobody tried to refute. **Neither the brain nor the desk was run live**, so the desk's figures are for its pages one at a time, not for the app. The desk was, for E0, on 24 December._

_What 24 December changed: everything here still stands but the pictures, which Gemma 4 now looks at itself (E4). The brain has a voice of its own since, for Discord, and keeps it (E5). More now goes with a message, so E2 has a tighter fit. Ollama's RAM was read as Windows counts it, with the brain running and nobody using it. No growing store was found in what was added._

---

## The short answer

- **No growing leak was found**, in the brain, the shell or the pages. 2,600 turns left the brain's objects, handles and threads level.
- **The biggest cost isn't in Fritz's code.** Ollama's model server keeps copies of past prompts in system RAM. The logs show it holding **17.6 GiB of this PC's 31 at one moment**, and 9 to 10 GiB in ordinary use. Two settings cap it at about 6.5, and have since 24 December.
- **Each new message makes the model read its whole prompt again**: about 11,000 tokens and 3.8 s before the first word. Text that changes every turn sits at the front of the prompt. Moved to the end, that wait should be about half a second.
- **The study scene redraws the whole screen ten times a second**, for a light nobody can see move, even under a maximised window. It took 8.5% of the Intel GPU in the test, and 11 to 15% in the app itself (E0). Drawn another way it takes about 1.3% in the test, and nothing while it is hidden.
- **Several things are loaded once and never let go**: his voice (in the desk and in the brain), his hearing, a second Fritz in Settings, and the models themselves after he stops.

| | Now | After | How sure |
|---|---|---|---|
| System RAM the model server may hold | 17.6 GiB at worst, 9 to 10 in use | 6.5 GiB at most | now: its logs; after: set on 24 December, 4.5 at most in ten messages |
| Wait for the prompt to be read, each new message | 3.8 s | about 0.5 s | now: logs; after: estimate |
| Models still loaded once he has stopped | 10.1 GiB of VRAM and 7.7 of RAM, until Ollama quits | five minutes | now: measured; after: built, and tried on the real Ollama |
| Study scene, Intel GPU | 11 to 15% in the app, 8.5% on a test page | about 1.3% on a test page; 0 when hidden | now: measured in the app; after: test pages |
| His voice, after one long sentence | about 630 MB, for good | about 150, and gone after ten quiet minutes | measured apart from the desk |
| The brain's own voice, after the first `/voice` | about 150 MB, for good | gone after ten quiet minutes | measured apart from the brain |
| The second Fritz, once Settings › Model is seen | about 170 MB, for good | gone soon after Settings closes | measured |
| His hearing, after the first clip | about 260 MB, for good | gone after ten quiet minutes | measured apart from the brain |

## What there is now

### The model server's RAM

Ollama 0.40 runs llama.cpp's `llama-server`. It keeps two stores in system RAM, and neither is in Fritz's code:

- **Checkpoints.** Gemma 4 remembers only a sliding window of text, so the server saves copies of that window to be able to go back. Each is about 320 MiB and up to 32 are kept, about 10 GiB. 31 is the most the logs show.
- **The prompt cache.** When a prompt is unlike the last one, the old one is saved whole, checkpoints and all, up to 8 GiB. On 21 December it went from 0.9 to 7.9 GiB in about eight messages, and stayed.

| Most held at one moment | Checkpoints | Prompt cache | Together |
|---|---|---|---|
| 19–21 December, the worst run | 9.7 GiB | 8.0 GiB | **17.6 GiB** |
| the next worst | 6.6 | 6.9 | 13.5 |
| the others that filled | 1.9–2.5 | 7.6–8.0 | 9.6–10.2 |
| 21 December, ordinary use | 1.9 | 7.9 | 9.8 |
| 23 December, ordinary use | 1.3 | 7.9 | 9.1 |

These are the server's own figures. **As Windows counts it**, on 24 December at 09:34, with nobody using him and the cache at 4.7 GiB: Gemma's process had 7.2 GiB of RAM to itself, and 9.3 GiB on the graphics card. Windows counts both as committed, 17.3 GiB for that one process, of the 48.5 this PC can commit. 8.7 were left, with the desk not running.

Keeping an old prompt takes time as well as RAM, and the person waits for it: 26 s over 166 prompts from 22 to 24 December, and more than a second for each of the slowest.

Some runs were benches and probes, so the worst isn't typical. The owner's `OLLAMA_KEEP_ALIVE=-1` keeps the model loaded for good, so nothing gives this back.

**Nothing releases the models when Fritz stops**, either. The only code that unloads a model is `ollama_recovery.make_room`, after a crash. With `-1`, about 10 GiB of VRAM and all of the above stay until Ollama itself quits, with no Fritz running.

### The prompt, read again every message

`mister_fritz.executor` adds to the **system message**, for each message: what he remembers that bears on it (up to 4,000 characters), the person's profile, his desk note, and the Guild Wars 2 notes. Since 22 December those hold what every stat combination gives, 2,665 characters, on any turn that speaks of stats. Gemma's template writes the system message, then the tools, then the conversation, so everything after the first changed word has to be read again.

- 61 first calls of a turn in the logs: median 11,172 tokens, **every one of them read again**, 3.82 s. 59 were logged as a full re-read.
- They are 232 s of the 531 s the model spent reading prompts.
- They also fill the prompt cache: each time, the old prompt is saved first.
- From 22 to 24 December, the same: 73 of 78 long ones were read from the start. Fifteen of the 78 fell in slow spells of the graphics card, at a ninth of its speed, and those took 530 of the 697 s. A re-read of 4 s is 40 s then, so E2 matters most on the worst days.
- Plan 01 saw this and put it off "measured, not bundled here". Plan 18 says the cache "already spares him the long prompt" (M9, *The live trial*). It doesn't.

**One rule decides whether the fix works.** The server can go back only to a checkpoint made *before* the first change, and the useful one sits 1,028 tokens from the prompt's end. So all that changes, the person's own message included, must fit in that. Memories alone can take about 1,000 tokens today: 30 are fetched, with no cut for relevance, and the profile can be among them as well as in its own block.

**Three things that came since are at the end already, in the person's own message, and use up that room:** where he is speaking; the message theirs is a reply to, or one sent along; and what he saw in up to four pictures, 1,500 characters each. A small text file can be 24,000. A turn with one of the large ones reads back past the useful checkpoint whatever E2 does, and that is right: it is new text.

**The tools can change within a conversation too.** They come before it in the prompt, and `channel_poll` is offered only while the channel has a poll of his, so a poll put up or closed costs one re-read.

### Pictures

On 22 December every start loaded `llava`, threw it out and loaded Gemma, and every picture threw Gemma out. Since `f346f21` Gemma 4 looks at them itself: one model is loaded at a start, and a picture throws nothing out. Its look is a short prompt of its own, so the conversation's goes into the prompt cache. It comes back only where nothing before the last message has changed: it did in the trial, but after each of the three pictures looked at since, the whole prompt was read again. That is E2's, not the picture's.

What was left was for whoever thinks with `gpt-oss` or `llama3.2`: `llava` was still in the warm-up there, with 32,768 tokens of context, which takes 4 GiB of VRAM beyond its 3.8 GiB of weights. It is out of it since E4's first half.

### The study scene

`Repaint.next` answers "all of it" on every frame unless a summoning ring flares. So ten times a second the page fills 3840×2400 pixels three times (colour, light, grain), then the whole screen is put together again. The light moves so slowly that a pixel changes by one shade in 8 to 14 seconds.

Copies of the scene's drawing, in Edge on the Intel GPU at 3772×2206:

| Way of drawing it, 10 frames a second | Intel GPU | Graphics process's memory |
|---|---|---|
| The real page, today | 8.5% (6.6% without grain) | about 300–318 MB, against 110–120 for a blank page |
| A copy, all of it each frame, as today | 6.9 / 7.6 / 9.4% | 248 MB |
| Only the circle's patch of one canvas | 3.2% | 244 MB |
| **Two canvases**: the backdrop every 10 s, the circle on a small one of its own | **1.3 / 1.3 / 1.2%** | 214 MB |
| The same, the backdrop at half size | 1.0% | 196 MB |
| An empty page | 0.03% | 191 MB |

The page stops only for a fullscreen window, the lock screen or the display off. The [desk's README](../desktop/README.md) says so: "A maximised window doesn't stop it." The recorded reason for passing over maximised windows is about not sending *Fritz* away, not about the scene. Commit `2489f29`'s own measurement puts the scene nearer 5.4% live than 8.5%. In the app itself, on 24 December, it was 11 to 15% (E0).

### What is loaded and never let go

- **His voice** (Kokoro, in the desk). 92 MB of weights, and a working store that grows to fit the longest sentence and stays there: 799 MB of private memory before loading, 939 loaded, 1,437 after one long sentence, 808 once dropped. Loading again took 0.56 s, and the desk already warms it as push-to-talk is pressed. (Measured in Python's onnxruntime 1.23.2, not the desk's 1.26.)
- **The brain's own voice** (Kokoro again, for `/voice`, voice notes and voice channels since 23 December): about 150 MB from the first line on. It is loaded at the first line he speaks there. It gives its working store back after each line, which costs no time, so it doesn't grow as the desk's does.
- **His hearing** (Whisper, in the brain): about 260 MB from the first clip on. Loading again took 0.7 s.
- **The second Fritz** in Settings › Model: 46 MB in the pages and 124 MB in the graphics process, from the first time that section is seen until the desk quits, since closing Settings only hides it. It isn't drawn after 20 s, so it costs no GPU.

### Smaller things, still worth the few lines

- **numpy sets aside 780 MB** of commit as the brain starts, one buffer for each of 24 threads he never uses. It isn't RAM in use, but it counts against Windows' limit. With one thread: 47 MB.
- **On battery nothing changes** (written before E6). The desk already has the window Windows would tell, and doesn't ask it. It also knows after a minute that nobody is there, and keeps both loops at full pace.

## Design

### E0. Know the number (S) ✔

- **`scripts/ollama_costs.py`** ✔ reads Ollama's logs and prints, for each model: the loads, the prompts, what of them was still held and what was read, how many were read again from the start, the time spent on that and on the prompt cache, and the most RAM each store held beside the most it may. `--since` counts only what came after a moment, and `--loads` lists each load. Read-only, and it shows no line of the log. Given the logs of 19 to 22 December, it finds what this plan says of them: 61 long prompts, 59 read from the start, 232 s, 17.6 GiB.
  - What it calls slow (under a third of the model's usual speed in all of its logs) is left out of its medians, so a slow spell of the graphics card can't pass for a change of Fritz's.
- **`desktop/scripts/memory.ps1`** ✔ the RAM, committed memory and graphics memory of the desk and of each of its WebView2 processes, named by what it is for, and **of the brain and Ollama's processes too**, which the first draft of this plan left out: E1 and E7 can't be judged without them. WebView2 doesn't say which page a process draws, so the pages are told apart by size.
- **The live baseline, the model's half** ✔ 24 December: ten ordinary messages on the real models, once with Ollama as it was and once with E1's two settings.

  | Ten messages | As it was | With E1's settings |
  |---|---|---|
  | Gemma's process, RAM at most | 9.2 GiB | 5.6 GiB |
  | The same, after the last message | 8.6 GiB | 5.0 GiB |
  | Its two stores at most, by its own count | 8.5 GiB | 4.5 GiB |
  | His first word (median) | 1.9 s | 2.0 s |
  | His whole reply (median) | 3.5 s | 3.7 s |
  | Long prompts read again from the start | 10 of 10, 18 s | 10 of 10, 18 s |
  | Spent on the prompt cache | 1.7 s | 2.0 s |

  - It was a copy of the brain, with memories made up for it and a store of its own, asked as in a direct message. Its prompts were 4,600 to 6,700 tokens, about half of the owner's, so the waits here are shorter than theirs.
  - The old Ollama had run for days and the new one for a minute, but the new one's prompt cache came within 150 MiB of its 4 GiB, so that limit was at work. No more than four checkpoints were held, so the limit of eight was not.
- **The live baseline, the desk's half** ✔ 24 December: a release build of the app beside the owner's own Fritz, with a copy of their settings, a brain of its own and no models. On mains power, at 3840×2400, with nobody at the PC.

  | How busy the Intel GPU was | He is idle | He is parked |
  |---|---|---|
  | Study scene off | 5.0% | 0.0% |
  | Study scene on | 14.6 and 11.2% | 14.5 and 14.7% |
  | Study scene on, under a maximised window | 13.5% | 14.2% |
  | The app not running | | 0.0% |

  - **The scene is most of what the desk costs**, and a window over all of it saves nothing. E3 is worth more than the test pages said.
  - Each figure is one run of 15 or 20 seconds, from the counters `spike0-gpu.ps1` reads. They don't add up: he and the scene took no more than the scene alone. The GPU likely runs slower when it has less to do, so read them as the size of a thing and not to the point.
  - The processor: 1 to 10% of one core in all.

  | The desk and its WebView2 processes | RAM | Committed |
  |---|---|---|
  | 40 seconds after its start | 594 MB | 708 MB |
  | A few minutes on | 630 MB | 746 MB |
  | After one spoken line of four seconds | 839 MB | 1,000 MB |
  | Settings open | 920 MB | 1,081 MB |
  | Settings › Model seen | 944 MB | 1,106 MB |
  | Settings closed again, 15 seconds on | 963 MB | 1,126 MB |

  - His voice took 208 MB of RAM for one short line, and none of it came back. A long one takes more (*What is loaded and never let go*). The second Fritz took 86 MB of the graphics process, and that stayed too. Both are E5's.
  - Not measured: a `/voice`, which is the brain's and needs Discord, and a long spoken reply.

### E1. Cap the model server, and let go when he stops (M; three commits, and a setting on the owner's PC)

1. **Two settings for Ollama** (set on the owner's PC on 24 December) ✔: `LLAMA_ARG_CTX_CHECKPOINTS=8` and `LLAMA_ARG_CACHE_RAM=4096`. At most 8 × 320 MiB and 4 GiB: 6.5 GiB, not 17.6.
   - They go in Windows' own user variables, then Ollama is quit and started again. The brain's `.env` can't carry them, as Ollama is a program of its own.
   - Ollama hands its whole environment to `llama-server`, which reads both. That is in the source of the versions here (0.40.25 and its llama.cpp), and Ollama's maintainers advise the second one in their issues. The server's log has said *of 8* and *4096 MiB* since they were set. Ollama's docs list neither, so an update could change it: `ollama_costs.py` says what the server reports.
   - **Not lower.** One saved prompt with eight checkpoints is about 3 GiB (Gemma's largest with eight, in the logs, is 3,082 MiB), and one larger than the cache is never saved. Fewer than eight checkpoints could lose the one E2 needs during a turn with several tool calls.
   - In the logs, eight and 4 GiB would have kept about 95% and 89% of the times an old prompt was picked up again. The rest cost one re-read each, about 1.2 s.
   - They cover everything Ollama runs, not only Fritz. So Fritz sets them only where the person ticks it (point 2). For a brain run from the repository, the README says what they do and how, and `scripts/setup.py` prints the two lines.
2. **A tick for them in the setup** ✔ (`ollama_memory.rs`; asked for by the owner on 24 December): *Keep Ollama's memory use down*, under the models in the first run, and the same row in Settings › Brain, under *Change his models*, afterwards. Unticked, as it changes something other programs use too, and the row says so.
   - **In the setup, not on the installer's own pages.** Tauri's installer has no page of its own to add to without taking over its whole template; it runs again at every update; and Ollama is often not there yet. The setup's second step is where Ollama is found and his models are chosen.
   - **Ticked**, the desk writes the two to the person's own variables (`HKCU\Environment`) and tells Windows, so that no sign-out is needed. No administrator, no new crate. It works once Ollama is quit and started again, so the row says that and Fritz doesn't quit it himself.
   - **A value that is there already is left as it is**, and the row shows it: the owner's own two, say.
   - **Unticked or uninstalled**, only what Fritz wrote is taken away, and only where it still has the value he gave it. An update runs the uninstaller too, so there it stays: the installer runs it where it lies, as `uninstall.exe`, and an uninstall from a copy in the temporary folder with another name. Tried with a real NSIS uninstaller on made-up keys. The one uninstall it can't tell from an update is that chosen on the installer's own page.
   - Not offered where Ollama runs on another PC, which this one's variables don't reach.
3. **Let go when he stops** ✔ (`prewarm.let_go`). As the brain's process ends, it tells Ollama, for each of its own models that is loaded *and* pinned, to keep it five minutes more (a request with no prompt). All three entry points do it: `main_discord`, `main_local` and `main_telegram`, which warms no model but pins the one it uses. A restart finds them warm; otherwise the VRAM and the RAM come back.
   - `/api/ps` is asked first, since such a request for a model that isn't loaded would load it. About two seconds for each and seven for all, inside the ten the desk gives him to stop. One that fails, as one still loading does, doesn't keep the others.
   - As the process ends, not as it is asked to: a turn still under way then has finished, and would otherwise pin the model again.
   - Tried on the real Ollama: 17 ms, and the model stayed as it was loaded.
   - Another brain using the same model pins it again with its next message.
   - `docker compose stop`, systemd and `kill` send SIGTERM, which `main_discord` didn't heed: Docker killed him after ten seconds, his models pinned. It now stops him as Ctrl+C does.
   - Only a brain that has started does it: one that finds its port taken has pinned nothing, and what is pinned is another's.
   - A brain that is killed says nothing, and the model stays as it does today.

E1's settings go in **before E2**. Today each turn's re-read throws the old checkpoints away. Once E2 stops the re-reads they would pile up towards 32.

### E2. The changing words last (M; two or three commits)

_Built on 24 December, in five commits, and checked on the real model that day, on the owner's say (the measure, below)._

1. **The system message is his character and tools alone** ✔, the same for every message in a conversation. Memories, profile, desk note, the `/gw2` command just run and the Guild Wars 2 notes (which gear, where from, what went wrong, stats) move into the framing of the person's last message (`_framed_for_model`), marked as what Fritz knows and not as what they said (`KNOWN_NOTE`). What an answer must *keep to* (which Guild Wars 2 tool to call, where from, what went wrong) comes after their words, not before (`format_turn`'s `rules`).
2. **They fit** ✔. Eight memories at most, about 1,500 characters (`MEMORY_INJECT_MAX_CHARS`, 4,000 before), and none that is too far from what was said. The profile goes in once. The `search_memories` tool keeps its thirty.
   - How far is too far was set from the distances in the owner's store, on a copy, without reading what is in it: of 53 memories, the one nearest to each thing they had said lay 0.78 from it (the median; 95% within 1.04), and the one nearest to questions of no concern to them 1.0. So 1.0 is the bound, for `mxbai-embed-large`; another embedder has none.
   - A long memory, a conversation's summary of 1,700 characters say, is cut to 600, or one alone would take the room of all. His own search still finds the whole.
   - The last message with everything in it, at 4.3 characters a token: 730 tokens at the desk and 570 on Discord, 960 with two stat combinations named, 1,500 with the whole list of them. Only that last goes over.
   - The stat combinations are 2,665 characters, most of the room there is. A turn that names some gets those alone; the whole list is given only where none is named, and no tool is to be called.
   - `channel_poll` is offered wherever `create_poll` is, so the tools stay the same: it says itself when there is no poll. So is the relay tool on a voice note or a picture alone, where it refuses, as nobody typed a name.
   - **One case is left as it is:** a turn that shows him somebody else's words (a forward, or a reply to another's message) has no relay tool and no files, by the owner's rule in plan 23. It and the message after it are read whole.
   - One that asks for *other* combinations than the one it names ("like Viper's, but with toughness") still gets the whole list: `gw2_stats` finds them by name alone.
   - The profile's long lists are cut to the newest 300 characters of each, and his own search finds the whole.
3. **The conversation is cut in steps** ✔. Once past 4,096 tokens, `_history_window` dropped the oldest messages one turn at a time, so the front changed every turn. Now it drops to about 3,000 instead, then stays put for several turns.
4. **The warm-up reads his real prompt** ✔ (`mister_fritz.read_his_prompt`). It read filler that no message could use and that then held 916 MiB in the cache. Now the start does the first message's reading instead, for the place he is asked in most: the tools differ between the desk, a direct message and a server's channel. The filler stays as the way back when his prompt can't be read.
   - Where that is, the last 400 checkpoints in `fritz.db` say: each has whose turn it was and where, beside what was said, which isn't read. A brain nobody has asked anything reads it as for his owner.
   - It comes after the embedder and, for the owner, waits for Google's tools, which are in the prompt: five seconds as a rule, and twenty at most.
   - A turn and the warm-up choose the tools in one function (`_offered_to`), and a test has both ask a stand-in for Ollama and compares what each sent, for each of four places.
5. Plan 18's sentence is corrected ✔.

**What must not change is what he says**, so this slice is judged on that first:

- `scripts/probe_tools.py` before and after, on the real model, on the owner's say. The rules a note carries ("nothing known but what a tool says") may weigh differently in the person's message than in the system message.
- `_unsourced_sources` reads the person's messages as things he was shown. What moves there must stay out of it, or a source named in a note would pass as one a tool gave. So must what the newer checks read: the made-up excuses, the unread stats, and figures read off a picture.
- Tests that read the system message change with it: `test_mister_fritz.py` (memories, profile) and `test_gw2_untooled.py`.

**The measure:** ten ordinary messages. Before: about 11,000 tokens and 3.8 s for each first call. Goal: under 2,000 tokens and under 0.7 s, with almost no full re-reads.

**What it came to** (24 December, Gemma 4, a direct message with Google's and Guild Wars 2's tools; medians):

| Ten messages | Before | After |
|---|---|---|
| Read for the first call | 11,954 tokens, 3.85 s | 620 tokens, 0.40 s |
| The most read for one | 12,343 tokens | 1,037 tokens |
| His first word | 3.99 s | 0.58 s |

None was read from the start, the first one included. Run again after the fix below, the first word came after 0.57 s.

**What he says:** the probe's 18 questions, before and after by turns.

- **The first three rounds were worse**, 49 of 54 against 53. "A complete list of all equipment templates… as well as the stat distribution" was answered with no tool, three times of three. The list of all 42 stat combinations now stood beside the question, and he took "a complete list" for that one.
- **So that list stays out where a tool is to be called**, and the rules come after the person's words. Either alone was not enough: with the rules last and the list still there, 0 of 5; with the list gone and the rules above, "Any with givers in the list?" had its tool called 7 times of 13. Giving the one combination that was named made him skip the tool more often too (19 of 25 right against 28 of 30).
- **Four more rounds: 68 of 72, against 69 before.** What fails is what failed before: "Any with givers in the list?", which he at times answers from the list above it, and "Why is the data unavailable?". The templates question passed all four.
- He never spoke of his notes, in any of the 72.

### E3. The study scene draws what changes (M; two commits)

1. **Two canvases.** The backdrop and grain on one, drawn again every 5 s and whenever something real changes (size, colours, the display back). The circle, his nodes and the summoning ring on a small clear one over it, at today's rate.
   - In 5 s the light changes a pixel by about half a shade, so no step should show. The owner looks at it before it is pushed.
   - The grain is laid *over* the circle today, by blending. On its own canvas the circle is over the grain. It is faint enough that this may not show; if it does, the small canvas gets its own patch of grain.
   - Losing the graphics context, and `__fritzScene`, cover both canvases. `repaint.test.ts` and `portal.test.ts` hold today's way and change.
   - The bans stay: no `requestAnimationFrame`, no CSS animation.
   - _As built: the ring has a canvas of its own, so that the circle needn't be drawn at the ring's 30 frames a second. The loop still runs at the scene's rate, so the light goes by the scene's own time and no clock is needed. Measured in all six looks: in 5 s no pixel changes by more than one shade of 255, in 10 s some by two, so 5 s is about the most there is. Against the old page, pixel by pixel: the same outside the circle; within it 0.03% of the pixels (0.2% in the light looks) are more than three shades off, and at most 13, all grain on its lines. In Edge on the Intel GPU 11.9% became 3.3%, and 0.3% on a monitor he isn't on._
2. **Hidden means still.** A test of the scene's own: another app's window that covers the monitor's whole work area, isn't see-through, minimised or cloaked, stops the scene as a fullscreen one does. Two looks (1.2 s) to stop, one to start.
   - Fritz's own rule doesn't change: a maximised window never sends him away.
   - Two half-screen windows side by side don't count, to begin with.
   - While it is hidden, dragging him no longer draws the scene (today each move draws all of it).
   - The scene can be seen through a see-through taskbar: it holds still there, and doesn't vanish.
   - _As built: the walk over windows that his hop to a card uses (`visit::work_hidden`), at the shell's 600 ms ticks alone; 0.02 ms a monitor on the owner's PC. Overlays, tools' windows and anything Windows calls see-through are passed over. An invisible maximised window made for the test had just the work area for its frame. Under a cover his circle is put in place once he has stood still for 0.3 s. And a canvas cleared under a cover (a new screen size, a graphics reset) is now drawn again there, or the study would have been blank for a moment as the window went._
- _In the app, 24 December, on the owner's PC, with the owner's say that the study looks right:_

  | The study scene on, he is idle | The Intel GPU busy | Its power |
  |---|---|---|
  | In view (56 readings of 5 s) | 8.2% (6.0 to 10.0) | 0.10 W |
  | In view, just after the PC was unlocked | 12.9 to 14.0% | 0.15 W |
  | Under a maximised window | 4.4 and 4.9% | 0.03 W |

  - _Under a maximised window it now saves about half, and two thirds of the power, where it saved nothing before. He wasn't sent away by it. What is left there is he himself and Windows' own drawing._
  - _In view the saving is less sure: 8 to 14% against 11 to 15% before. The chip slows its clock when it has little to do, so a percentage says less there; no power was noted before E3 to compare with._

### E4. One model for words and pictures (S; done)

1. **llava leaves the warm-up**, for whoever thinks with a model that can't see. The start loads what every message needs, and the first picture waits for llava, as it does today in truth. A few lines in `prewarm.configured_models`, and it touches nobody on the defaults. ✔
   - _As built: his models are told apart as those a message needs and those `as_needed`, which are only looked for (`/api/show`, which loads nothing), so a `llava` that was never made is still said at the start. What he lets go of as he stops goes by both, or one that a picture had loaded would have stayed pinned._
   - _In Ollama's logs of 19 to 23 December `llava` was loaded 39 times, in 3.8 s (median; 29.1 s at the slowest). So that is what a start is spared, and what the first picture waits where `llava` and the other models fit on the card together; where they don't, it waited already._
2. **Gemma's eyes** ✔ `f346f21`, after the trial below.

_The trial, 23 December 2026, on the owner's say: nine pictures made for it, 26 questions with known answers, each picture sent as he sends it. Gemma 4 had 26 right, `llava` 5. A look took 5.8 s with Gemma 4 and 4.2 s with `llava` (medians), but a whole turn about a picture, in a conversation of 12,500 tokens, 8 to 12 s against 69 to 71 s: nothing is thrown out, and the prompt needn't be read again. So `VISION_MODEL` follows what he thinks with where that is a Gemma 4 (`setup_steps.eyes_for`), and setup fetches `llava` for the others alone._

### E5. Give back what isn't used (M; three commits, each on its own)

1. **His voice in the desk gives its working store back after each line**, as the brain's does: one option of ONNX Runtime's on each run (`memory.enable_memory_arena_shrinkage`), which `ort` can set. In the brain it cost no time and took 575 MB down to 210. That is most of the 630 MB, for a line or two, so it goes first. ✔
   - _As built: `RunOptions` with that entry, made as the engine is loaded. With the real voice, one line of 13.4 s added 10 MB where it had added 465, in the same 7.0 s (a debug build)._
2. **His voice, there and in the brain, and his hearing** are dropped after ten quiet minutes. None waits on a sentence being spoken or heard, and push-to-talk warms the desk's as now. This changes plan 14's "then kept" and the tests that count the loads.
   - A reminder after a quiet spell is spoken about half a second later.
   - `stt.py` has no lock around it today, and Discord and the desk both use it from a pool of threads, so it gets one: it holds from the load until the last word is read. That also stops two first clips loading it twice. `kokoro_voice.py` has its own already. ✔
   - _As built: `quiet_spell.py` in the brain, `let_go_when_quiet` in the desk. With the real files, let go and loaded again round after round: the desk's voice 168 MB to 31, back in 0.53 s; the brain's 947 to 807 of private memory, most of what stays being OpenBLAS's; his hearing 1,208 to 962, back in 0.8 s. Nothing more stays behind at each round._
   - _Whisper's weights are unloaded (`unload_model`), and the model is not dropped, as first thought: a new `WhisperModel` left some 26 MB behind at each round, and asks Hugging Face for its files each time._
   - _The lock is held to load Whisper and to let it go, not while a clip is heard, as first planned. Held to the last word, a short clip beside an 86 s recording took 60 s; CTranslate2 takes turns between them, and it is 6, as it was. Clips being heard are counted, and it isn't let go while there is one._
   - _PyAV doesn't leak here: 1 MB over 200 clips of 7 s. Whisper is still handed a file._
3. **The second Fritz** goes a minute after Settings is closed, and comes back when the section is next seen.
   - His canvas must be a new one each time: closing him ends its graphics context for good, so reusing the old one would show "He can't be shown here".
   - The pose and the turn he was left at are kept. ✔
   - _As built: the shell says when Settings is shown (`control:shown`), as it says when it is put away: a tour shows it again without giving it the keyboard, so focus alone wouldn't tell. In Edge, let go and brought back seven times: the graphics process 276 MB to some 190 to 220 each time, the page's own back once Chromium cleans up (6.4 MB of its heap after the fourth and the seventh), and he is there again in 0.24 s._
- _In the app, 24 December: one line of 3.7 s took the app's own process from 16 MB to 170, his voice loaded, with 269 for a second while he made it. Ten minutes later it was let go, and the process was at 32 MB. The second Fritz was let go a minute after Settings closed (the graphics process's shared memory 547 MB to 479), and stood as he was left, seen from the side, when it was opened again._
- _His hearing, in the app the same evening: his first line since the brain's start took it from 221 MB set aside to 632, Whisper loaded in 1.4 s. It was let go ten minutes after that line was heard, to the second, and the brain was at 381. The 160 MB that stay are likely the libraries it runs on, as they were when it was tried apart. A line said after that was heard as it should be, with Whisper back in 0.8 s. His voice in the desk, let go in the same spell, was back in 0.5._

### E6. Quieter on battery, and when nobody is there (S)

- **Energy saver on:** the scene holds still, and Fritz draws at half his calm rate unless he is speaking or doing something. `power.rs` asks Windows for the two notices it doesn't ask for today. ✔
- **On battery without energy saver:** nothing changes unless the owner wants it to (question 4).
- **Nobody there for five minutes:** the same quiet. Five and not the one that reminders use, as someone watching a film touches nothing. `cover.rs` tells his window alone that the owner is away, by choice, so telling the scene's own page too is written down as a change. ✔
- _As built: one word for both, `power:easy` (`easy.rs`), to his page and the study's alone, and without the reason: `avatar:away`, at one minute, is still for his window alone. Windows has an older notice (battery saver) and one that took its place in Windows 11 24H2 (energy saver). A Windows before that has the older alone, so either counts. Both answered at once on the owner's PC, with "off"._
- _The study isn't left halfway: while his circle is on its way after him, or a ring flares, it runs, and then it rests again. Otherwise the tour, and a card he has put something on, would have had no ring on energy saver._
- _At 7.5 frames a second one takes 133 ms, and the loop told him of 100 at the most: he would have breathed and swayed a quarter slower. It is now one and a half frames, where that is more: at the study's ten a second too, where a frame a little late was cut short._
- _In Edge on the Intel GPU: the study 3.6% to 0.0, and he 2.6% to 1.4, at 8.5 frames a second with his blinks. In all 6.2 points became 1.4, more than the 1 to 2 expected below._
- _In the app, 24 December: energy saver took the Intel GPU from 8.2% to 3.2% and from 0.10 W to 0.02, and he said so in his log as it went on and off. Nobody at the PC did the same, 3.3% and 0.02 W, within five seconds of the five minutes. The app's processor time went from 12% of one core to 7% and 4%. The owner saw nothing odd in the look of him on energy saver._

After E3 this saves 1 to 2 points of the Intel GPU, so it comes after it. What the owner reads of it must not say *quiet*: Quiet mode is a setting of its own since plan 22 (R16), and means reminders that wait.

### E7. Small caps in the brain ✔ (S; one commit)

- `OPENBLAS_NUM_THREADS=1`, unless it is set already, as the first line of each entry point: 780 MB of commit less, and as much again for each document reader. ✔
  - _As built, on the owner's PC: 961 MB set aside at his start became 186, with 8 threads for 31. Making 30 s of speech ready for Whisper and sorting a memory search take as long as they did._
- **At most four document readers at once**, not one for each of 24 threads. Today's folder is empty, so it costs nothing now; it would on the day someone fills it. ✔
  - _As built: twelve notes, 0.6 GB set aside by four readers in 4.6 s, where eight as they were had 7.4 GB and took 5.8 s._
- **A time limit** on the call that picks memories out of a turn: it has none. ✔ _And at most 1,024 tokens._
- **The embedder** is asked for with the owner's keep-alive. If a picture throws it out, it comes back for five minutes only. ✔ _langchain-ollama takes a number of seconds alone there, not "5m", so the brain has a class of its own (`ollama_recovery.embedder`)._
- **A bound on one answer's length.** Nothing stops the model but the call's 120 s. On 24 December one answer of some 1,600 ran on to 13,150 tokens, in a trial of E2's: whoever asked would have waited two minutes, for nothing. `num_predict` ends it; how many is to be set from the longest true answers in the logs. ✔
  - _The 120 s isn't a limit on an answer: it is the longest silence, and each piece of a streamed answer starts it anew. That one ended there because it was a tool call, which Ollama holds back until it is whole. In words, his model would have gone on until its context was full: 16,000 to 28,000 tokens, two and a half to four minutes. (Ollama has a model that can make room there go on for up to ten times the context. Its log says that his can't.)_
  - _In the owner's logs, four answers of some 2,600 of Gemma 4's ran on, all inside a tool call. The longest true one with its thinking off was a page of code of some 1,300 tokens. So the limit is 4,096 (`ANSWER_MAX_TOKENS`), some 35 s of Gemma 4._
  - _**A plain limit would have written half a file over a whole one.** Where a Gemma 4's call is cut, Ollama closes the string and the brace it left open, and hands it on as a whole call (`gemma4.go`). So a call that came with an answer cut at its limit is never run: he is told so, and asked once more. An answer cut among its words is kept, and he says that he ran on. Tried on Gemma that day with a limit of 250: Ollama did hand half a file on as a whole call, the file that was there stayed as it was, and cut a second time he says so, where the turn had ended in an error. The price: a file of over some 12,000 characters can't be written in one go any more, unless the limit is raised._

## Slices

Each commit has the owner's review, and each slice ends with `ollama_costs.py`, `memory.ps1` or `spike0-gpu.ps1` run again against E0.

| | What | Priority | Size | Needs |
|---|---|---|---|---|
| **E0** ✔ | The two scripts, and the baseline of the models and the desk | — | S | — |
| **E1** ✔ | The model server capped (the README, the setup script, and a tick in the setup and Settings); the models let go when he stops | high | M | — |
| **E2** ✔ | The changing words last; a real warm-up | high | M | E1's settings; the owner's say for the model probe |
| **E3** ✔ | The scene in small canvases over a slow one; still under a maximised window. To be measured in the app | high | M | the owner's eye |
| **E4** ✔ | Gemma's eyes; llava out of the start, for other models | low now | S | — |
| **E5** ✔ | Voice, hearing and the second Fritz let go | medium | M | — |
| **E6** ✔ | Energy saver, and nobody there | medium | S | E3 |
| **E7** ✔ | Small caps in the brain | medium | S | — |

The desk slices (E3, E5, E6) touch `lib.rs` and pages that plan 24 would change too (plan 22 is built), so each starts from a tree with none of that half done.

## What this plan doesn't do

Looked at and left, with why:

- **Settings, the prompt, the tour and What he said, made at every start.** The audits guessed 90 to 280 MB. Measured, each page takes 17 to 20 MB, and an empty one takes 17. Making them on demand is real work in the shell for perhaps 50 MB.
- **Smaller numbers for the model's own memory** (`OLLAMA_KV_CACHE_TYPE=q8_0`). It would save about 540 MiB of VRAM, but a published comparison finds Gemma 4 unusually hurt by it.
- **Half the context for Gemma.** It saves 256 MiB, and prompts already reach 12,700 tokens.
- **Fewer calls to pick out memories.** They follow about 40% of messages and take about 0.55 s. A queue would need clearing on `/forget` and writing out on a stop. Worth another look after E2, when these calls become the main reason old prompts are saved.
- **Trimming `fritz.db`.** 13 MB, about 27 KB more a turn.
- **The Google cards' process, about 41 starts an hour**; closing database connections by hand; the cover watch's and the mouse hook's few wakes a second. All small, all level.
- **Python's audio decoder.** PyAV 17 is reported to leak about 2.7 MB a clip. Tried in E5 with 200 clips: it doesn't show with this one, so nothing is done.

## Risks, ranked

1. **He answers worse for it (E2).** The one slice that changes what the model reads. The probe runs before and after, and a worse score means it isn't merged. Each block can go back to the system message on its own.
2. **An Ollama update drops or renames the two settings.** Nothing breaks: the RAM grows as it does today. `ollama_costs.py` shows it.
3. **The changing part outgrows 1,028 tokens.** A long message, or a desk note and Guild Wars 2 together, costs that turn a full re-read, as every turn does today.
4. **The backdrop's step shows,** on a wide smooth light. Every 2 s is the way back, for a few tenths of a point more.
5. **A see-through window is taken for a solid one**, and the scene stands still behind it. It is a still picture, not a hole.
6. **Something is dropped while in use** (E5). Each has a lock or a "try, else later", and a test that unloads mid-sentence, mid-clip and mid-load.
7. **The test pages aren't the desk.** Edge's figures may not carry over to WebView2 with four windows and the desktop. They didn't: the scene took 11 to 15% in the app and 8.5% in Edge. So E3 is judged by E0's figures.

## Questions only you can answer, with the defaults I'd take

1. **May I run the desk for the rest of E0**, about 15 minutes? Yes, and done on 24 December.
2. **The two Ollama settings:** set by the owner on 24 December, after the model's half of the baseline. They apply to anything else that uses Ollama.
3. **May the scene stop under a maximised window?** It widens what you settled for plan 14's PR 12 (fullscreen only). **Default: yes.** Nobody can see it there.
4. **On battery without energy saver**, should he draw less? **Default: no.** Energy saver is Windows asking for less; the battery alone isn't.
5. **After Fritz stops, how long should the models stay?** **Default: five minutes**, so a restart is quick. The other way is at once.

## Found along the way

- The README said llava is "only loaded when an image is analysed". The warm-up loaded it at every start. The sentence went with E4's second half, and since its first half it is true.
- With a context of the same size, two models in Ollama's log can't be told apart by it. `llava` and Gemma were loaded together for a while on 19 and 20 December, so they can share the card when enough of it is free. `ollama_costs.py` goes by what each still held.
- `relay_store.py`'s comment calls an unclosed database connection "harmless on CPython". In Python 3.12 they wait for the garbage collector: 400 in a row went from 142 handles to 304, and all came back. No growth, so only the comment is wrong.
- Chroma 1.5.9's search now and then doesn't find what was written after a new store's first search, until the brain is started again, though it is stored: 7 times in some 470. In a store opened again, as at every start but the first, it didn't happen in 235. Not Fritz's, and not chased further.
  - It can miss what was written last before that first search too. A test of his memory failed so on GitHub on 24 December, and in 7 of 33 runs here with others beside it. With the store opened again before it searches, it passed all 55.
- Two clips arriving first, together, could load Whisper twice. E5's lock ends that.
- **A refusal he can't get past is asked for again and again** (seen in the brain's log on 24 December, and fixed that evening). One question had him call the web and the owner's calendar in the same step. The web came first, so the calendar was refused for the rest of the turn, as it should be (`NOT_AFTER_THE_WEB`). He called the calendar's tools 15 times in 11 s, was refused each time, and only then answered: 12.5 s from his hearing the question to the first of his answer, most of it for nothing.
  - The refusal ended "Ask me again in a message of its own". It is written as Fritz to the person, but the model is who reads it, and to it "me" is the tool. Seventeen other refusals said much the same.
  - Now each says not to call again and to have them ask for it in a message of its own (`UNTIL_THEIR_NEXT`), or that they may ask again once two messages have passed.
  - A tool that has refused so in two of a turn's steps is taken away for the rest of it, and all of Google's together (`mister_fritz._refused_again`). Not at the first: the tools stand at the front of the prompt, so without them it is all read again, some 4 s. A call he writes for one that is gone is dropped, and he is asked once more for an answer.
  - _Tried with Gemma the same evening, by voice: again the web and the owner's day in one step, and the day refused. He didn't call it again, and his answer began 4.1 s after he had heard the question. No tool had to be taken away, so that half has only its tests._
- **The closed Settings page piled up time formatters** (seen in the app on 24 December, and fixed that evening). It went from 137 MB to 409 in 17 minutes, some 18 MB a minute at the end, and then back to 97 by itself. So it wasn't a leak, but up to 300 MB were taken for nothing, again and again.
  - Settings › Layout draws the study's cards on its small copy whether Settings is open or not. Each word of a card's news asks for a time formatter some 650 times (counted with all five cards), and `text.ts` made a new one for each. One holds about 31 KB outside the script's own heap, so each word of news took some 20 MB, and Chromium didn't see a reason to clean up.
  - Now `text.ts` keeps them, sixteen at the most, and uses them again. One in the PC's own time zone is still made anew, as that zone can change while the page is open. In Edge, a hidden Settings page given sixty words of news: 89 MB to 636 before, and 89 to 82 with this. In the app, on a locked PC with Settings not opened since the start: 41 MB, level for nine minutes. The build before it had 49 MB at its start and 433 an hour and a half later.
  - The copy is still drawn while Settings is closed. With nothing piling up it costs next to nothing, so it was left. The study's own page, which uses the same code, had held level at some 50 MB.
  - So the figures above with Settings in them, E0's too, can be a few hundred MB out either way.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 73)

- **74.** What changes from message to message goes last in the prompt, in the person's own turn, and within about 1,000 tokens. The system message is the same for a whole conversation.
- **75.** Fritz lets go of the models when he stops, however they are pinned. Pinned means "while he runs".
- **76.** Fritz sets an option of Ollama's for the whole PC only where the person ticks it. He says what it does and what else it touches, never writes over a value that is there, and takes away only his own.
- **77.** What nobody can see isn't drawn: the study scene is still under a fullscreen window, a maximised one, a lock or a dark display. Fritz himself steps aside only for fullscreen and the lock.
- **78.** A model or engine loaded for one job (voice, hearing, the second Fritz) is let go after a quiet spell. Only what every message needs stays.

## Sources (read 22 December 2026)

- **This PC:** Ollama's `server*.log` (18–22 December); the brain at `afc2206` against a stand-in for Ollama, 400 and 2,600 turns; the desk's built pages in Edge, headless, on the Intel GPU.
- **llama.cpp at the build Ollama pins** (`b13494`): `common/arg.cpp`, `tools/server/server-context.cpp` and `server-slot-sched.{h,cpp}`, `src/llama-kv-cache-iswa.cpp`, and the server's README for the defaults.
- **Ollama 0.40.25:** `llm/llama_server.go` (the environment it passes on), `server/sched.go` (keep-alive), `app/server/server.go`, `docs/faq.mdx`, `model/renderers/gemma4.go`; issues 17351, 18264, 18558 and 18099 on RAM growth; pull request 18265, a setting of its own, still open.
- **WebView2 and Tauri:** Microsoft's `ICoreWebView2_3` and `_19` pages; tauri issue 16618; wry 0.55.1 and tauri-runtime-wry 2.11.3.
- **onnxruntime 1.26:** `onnxruntime_run_options_config_keys.h`. **CTranslate2:** `python/cpp/whisper.cc` (`unload_model`, `load_model`). **faster-whisper:** issue 1762 on PyAV.
- **Gemma 4 and q8_0:** localbench.substack.com, *KV cache quantization benchmark*.
