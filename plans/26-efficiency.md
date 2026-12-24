# 26. Lighter: what Fritz costs this PC

[← back to index](README.md) · [plan 08 — the latency tax](08-latency-tax.md) · [plan 14 — the desktop companion](14-desktop-companion.md) · [plan 18 — Fritz's own body](18-fritz-model.md) · [decisions](DECISIONS.md)

_Written 22 December 2026, from the tree at `afc2206`. The owner asked for research into the brain's and the app's efficiency: memory leaks, and whether Fritz's CPU, GPU and memory use can come down, with a new phase for the high and medium items. Of the slices, E0–E7, only E4 is begun: its second half was built on 23 December 2026. Plan 14's build conventions hold (build plan § 0): one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol._

_How it was checked: Ollama's own logs from 18 to 22 December, the brain's real code run against a stand-in for Ollama, the desk's built pages in a headless Edge on this PC's Intel GPU, three audits of the code, whose 20 high and medium findings another reader then tried to refute (none fell, 12 were corrected), and one of the web, which nobody tried to refute. **Neither the brain nor the desk was run live**, so the desk's figures are for its pages one at a time, not for the app. E0 measures the whole._

---

## The short answer

- **No growing leak was found**, in the brain, the shell or the pages. 2,600 turns left the brain's objects, handles and threads level.
- **The biggest cost isn't in Fritz's code.** Ollama's model server keeps copies of past prompts in system RAM. The logs show it holding **17.6 GiB of this PC's 31 at one moment**, and about 10 GiB in ordinary use. Two settings cap it at about 6.5.
- **Each new message makes the model read its whole prompt again**: about 11,000 tokens and 3.8 s before the first word. Text that changes every turn sits at the front of the prompt. Moved to the end, that wait should be about half a second.
- **The study scene redraws the whole screen ten times a second**, for a light nobody can see move, even under a maximised window. It took 8.5% of the Intel GPU in the test. Drawn another way it takes about 1.3%, and nothing while it is hidden.
- **Several things are loaded once and never let go**: his voice, his hearing, a second Fritz in Settings, and the models themselves after he stops.

| | Now | After | How sure |
|---|---|---|---|
| System RAM the model server may hold | 17.6 GiB at worst, about 10 in use | 6.5 GiB at most | now: its logs; after: its source, not yet tried |
| Wait for the prompt to be read, each new message | 3.8 s | about 0.5 s | now: logs; after: estimate |
| Models still loaded once he has stopped | 8.5 GB of VRAM, until Ollama quits | five minutes | read in code |
| Study scene, Intel GPU | 8.5% | about 1.3%; 0 when hidden | measured on test pages |
| His voice, after one long sentence | about 630 MB, for good | gone after ten quiet minutes | measured apart from the desk |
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

These are the server's own figures, not the process's memory as Windows counts it. Some runs were benches and probes, so the worst isn't typical. The owner's `OLLAMA_KEEP_ALIVE=-1` keeps the model loaded for good, so nothing gives this back.

**Nothing releases the models when Fritz stops**, either. The only code that unloads a model is `ollama_recovery.make_room`, after a crash. With `-1`, about 8.5 GB of VRAM and all of the above stay until Ollama itself quits, with no Fritz running.

### The prompt, read again every message

`mister_fritz.executor` adds to the **system message**, for each message: what he remembers that bears on it (up to 4,000 characters), the person's profile, his desk note, and the Guild Wars 2 notes. Gemma's template writes the system message, then the tools, then the conversation, so everything after the first changed word has to be read again.

- 61 first calls of a turn in the logs: median 11,172 tokens, **every one of them read again**, 3.82 s. 59 were logged as a full re-read.
- They are 232 s of the 531 s the model spent reading prompts.
- They also fill the prompt cache: each time, the old prompt is saved first.
- Plan 01 saw this and put it off "measured, not bundled here". Plan 18 says the cache "already spares him the long prompt" (M9, *The live trial*). It doesn't.

**One rule decides whether the fix works.** The server can go back only to a checkpoint made *before* the first change, and the useful one sits 1,028 tokens from the prompt's end. So all that changes, the person's own message included, must fit in that. Memories alone can take about 1,000 tokens today: 30 are fetched, with no cut for relevance, and the profile can be among them as well as in its own block.

### Pictures

`llava` is loaded with 32,768 tokens of context, which takes 4 GiB of VRAM beyond its 3.8 GiB of weights. It can't sit beside Gemma on a 16 GB card. So:

- every start loads llava, throws it out, then loads Gemma: 5 to 43 s lost before Gemma can begin;
- every picture throws Gemma out, and the reply waits for it to load again.

Gemma 4 can see pictures itself. Nobody had compared its answers with llava's when this was written: E4 has what came of it.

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

The page stops only for a fullscreen window, the lock screen or the display off. The [desk's README](../desktop/README.md) says so: "A maximised window doesn't stop it." The recorded reason for passing over maximised windows is about not sending *Fritz* away, not about the scene. Commit `2489f29`'s own measurement puts the scene nearer 5.4% live than 8.5%. E0 settles it.

### What is loaded and never let go

- **His voice** (Kokoro, in the desk). 92 MB of weights, and a working store that grows to fit the longest sentence and stays there: 799 MB of private memory before loading, 939 loaded, 1,437 after one long sentence, 808 once dropped. Loading again took 0.56 s, and the desk already warms it as push-to-talk is pressed. (Measured in Python's onnxruntime 1.23.2, not the desk's 1.26.)
- **His hearing** (Whisper, in the brain): about 260 MB from the first clip on. Loading again took 0.7 s.
- **The second Fritz** in Settings › Model: 46 MB in the pages and 124 MB in the graphics process, from the first time that section is seen until the desk quits, since closing Settings only hides it. It isn't drawn after 20 s, so it costs no GPU.

### Smaller things, still worth the few lines

- **numpy sets aside 780 MB** of commit as the brain starts, one buffer for each of 24 threads he never uses. It isn't RAM in use, but it counts against Windows' limit. With one thread: 47 MB.
- **On battery nothing changes.** The desk already has the window Windows would tell, and doesn't ask it. It also knows after a minute that nobody is there, and keeps both loops at full pace.

## Design

### E0. Know the number (S)

- **`scripts/ollama_costs.py`**: reads Ollama's logs and prints, for each time the model was loaded: messages, tokens read and spared, full re-reads, seconds reading, the most RAM each store held, and the loads. Read-only, no text of any prompt (the logs hold none). It turns this plan's scratch work into something each slice can be judged by.
- **`desktop/scripts/memory.ps1`**: the private memory of the desk and of each of its WebView2 processes, named by what it is for.
- **A live baseline, on the owner's say**, about 20 minutes with the desk and the brain running: `spike0-gpu.ps1` with the scene on, off, and on under a maximised window; `memory.ps1` at start, after a spoken reply, and after Settings › Model; ten ordinary messages, then `ollama_costs.py`. The figures go in this plan and the desk's *What he costs*.

### E1. Cap the model server, and let go when he stops (S; two commits, and a setting on the owner's PC)

1. **Two settings for Ollama**: `LLAMA_ARG_CTX_CHECKPOINTS=8` and `LLAMA_ARG_CACHE_RAM=4096`. At most 8 × 320 MiB and 4 GiB: 6.5 GiB, not 17.6.
   - They go in Windows' own user variables, then Ollama is quit and started again. The brain's `.env` can't carry them, as Ollama is a program of its own.
   - Ollama hands its whole environment to `llama-server`, which reads both. That is in the source of the versions here (0.40.25 and its llama.cpp), and Ollama's maintainers advise the second one in their issues. Its docs list neither, so an update could change it: `ollama_costs.py` says what the server reports.
   - **Not lower.** One saved prompt with eight checkpoints is about 2.9 GiB, and one larger than the cache is never saved. Fewer than eight checkpoints could lose the one E2 needs during a turn with several tool calls.
   - In the logs, eight and 4 GiB would have kept about 95% and 89% of the times an old prompt was picked up again. The rest cost one re-read each, about 1.2 s.
   - They cover everything Ollama runs, not only Fritz. So Fritz doesn't set them himself: the README says what they do and how, and `scripts/setup.py` prints the two lines for a brain whose models are pinned.
2. **Let go when he stops.** As the brain is asked to stop, it tells Ollama, for each of its own models that is loaded *and* pinned, to keep it five minutes more (a request with no prompt). A restart finds them warm; otherwise the VRAM and the RAM come back.
   - `/api/ps` is asked first, since such a request for a model that isn't loaded would load it. Two seconds for each at most, inside the ten the desk gives him to stop.
   - Another brain using the same model pins it again with its next message.
   - A brain that is killed says nothing, and the model stays as it does today.

E1's settings go in **before E2**. Today each turn's re-read throws the old checkpoints away. Once E2 stops the re-reads they would pile up towards 32.

### E2. The changing words last (M; two or three commits)

1. **The system message is his character and tools alone**, the same for every message in a conversation. Memories, profile, desk note, the `/gw2` command just run and the Guild Wars 2 notes move into the framing of the person's last message (`_framed_for_model`), marked as what Fritz knows and not as what they said.
2. **They fit.** Eight memories at most, about 1,500 characters, and none that is too far from what was said; the cut-off is set from the distances in the owner's store, without reading what is in it. The profile goes in once. The `search_memories` tool keeps its thirty.
3. **The conversation is cut in steps.** Once past 4,096 tokens, `_history_window` drops the oldest messages one turn at a time, so the front changes every turn. It drops to about 3,000 instead, then stays put for several turns.
4. **The warm-up reads his real prompt.** Today it reads filler that no message can use and that then holds 916 MiB in the cache. The start does the first message's reading instead. The filler stays as the way back when his prompt can't be built.
5. Plan 18's sentence is corrected.

**What must not change is what he says**, so this slice is judged on that first:

- `scripts/probe_tools.py` before and after, on the real model, on the owner's say. The rules a note carries ("nothing known but what a tool says") may weigh differently in the person's message than in the system message.
- `_unsourced_sources` reads the person's messages as things he was shown. What moves there must stay out of it, or a source named in a note would pass as one a tool gave.
- Tests that read the system message change with it: `test_mister_fritz.py` (memories, profile) and `test_gw2_untooled.py`.

**The measure:** ten ordinary messages. Before: about 11,000 tokens and 3.8 s for each first call. Goal: under 2,000 tokens and under 0.7 s, with almost no full re-reads.

### E3. The study scene draws what changes (M; two commits)

1. **Two canvases.** The backdrop and grain on one, drawn again every 5 s and whenever something real changes (size, colours, the display back). The circle, his nodes and the summoning ring on a small clear one over it, at today's rate.
   - In 5 s the light changes a pixel by about half a shade, so no step should show. The owner looks at it before it is pushed.
   - The grain is laid *over* the circle today, by blending. On its own canvas the circle is over the grain. It is faint enough that this may not show; if it does, the small canvas gets its own patch of grain.
   - `PacedLoop` counts at most 0.1 s a frame, so a timer of 5 s would nearly stop the drift: the backdrop's time comes from the clock.
   - Losing the graphics context, and `__fritzScene`, cover both canvases. `repaint.test.ts` and `portal.test.ts` hold today's way and change.
   - The bans stay: no `requestAnimationFrame`, no CSS animation.
2. **Hidden means still.** A test of the scene's own: another app's window that covers the monitor's whole work area, isn't see-through, minimised or cloaked, stops the scene as a fullscreen one does. Two looks (1.2 s) to stop, one to start.
   - Fritz's own rule doesn't change: a maximised window never sends him away.
   - Two half-screen windows side by side don't count, to begin with.
   - While it is hidden, dragging him no longer draws the scene (today each move draws all of it).
   - The scene can be seen through a see-through taskbar: it holds still there, and doesn't vanish.

### E4. One model for words and pictures (S, and a trial)

1. **llava leaves the warm-up.** The start loads what every message needs. The first picture then waits for llava, as it does today in truth.
2. **A trial of Gemma's eyes**, on the owner's say: about a dozen pictures of the owner's choosing or free ones, llava's answers beside Gemma's.
   - **If Gemma does as well,** `VISION_MODEL` follows the thinking model wherever that model can see. No swap for a picture, one download of 4.7 GB fewer, and `llava` is no longer ticked in the setup when Gemma is.
   - **If not,** llava gets 8,192 tokens of context: 1 GiB in place of 4. All three models would then need about 14.3 GB of the 16, so whether they stay loaded together has to be tried. Several pictures in one message may not fit in 8,192, so they would be looked at one at a time.

_The trial, 23 December 2026, on the owner's say: nine pictures made for it, 26 questions with known answers, each picture sent as he sends it. Gemma 4 had 26 right, `llava` 5. A look took 5.8 s with Gemma 4 and 4.2 s with `llava` (medians), but a whole turn about a picture, in a conversation of 12,500 tokens, 8 to 12 s against 69 to 71 s: nothing is thrown out, and the prompt needn't be read again. So `VISION_MODEL` follows what he thinks with where that is a Gemma 4 (`setup_steps.eyes_for`), and setup fetches `llava` for the others alone. Left: with those, `llava` is still in the warm-up (point 1)._

### E5. Give back what isn't used (M; three commits, each on its own)

1. **His voice** is dropped after ten quiet minutes. It never waits on a sentence being spoken, and push-to-talk warms it as now. This changes plan 14's "then kept" and the tests that count the loads.
   - A reminder after a quiet spell is spoken about half a second later.
2. **His hearing** the same, in `stt.py`. There is no lock around it today, and Discord and the desk both use it from a pool of threads, so it gets one: it holds from the load until the last word is read. That also stops two first clips loading it twice.
3. **The second Fritz** goes a minute after Settings is closed, and comes back when the section is next seen.
   - His canvas must be a new one each time: closing him ends its graphics context for good, so reusing the old one would show "He can't be shown here".
   - The pose and the turn he was left at are kept.

### E6. Quieter on battery, and when nobody is there (S)

- **Energy saver on:** the scene holds still, and Fritz draws at half his calm rate unless he is speaking or doing something. `power.rs` asks Windows for the two notices it doesn't ask for today.
- **On battery without energy saver:** nothing changes unless the owner wants it to (question 4).
- **Nobody there for five minutes:** the same quiet. Five and not the one that reminders use, as someone watching a film touches nothing. `cover.rs` tells his window alone that the owner is away, by choice, so telling the scene's own page too is written down as a change.

After E3 this saves 1 to 2 points of the Intel GPU, so it comes after it.

### E7. Small caps in the brain (S; one commit)

- `OPENBLAS_NUM_THREADS=1`, unless it is set already, as the first line of each entry point: 780 MB of commit less, and as much again for each document reader.
- **At most four document readers at once**, not one for each of 24 threads. Today's folder is empty, so it costs nothing now; it would on the day someone fills it.
- **A time limit** on the call that picks memories out of a turn: it has none.
- **The embedder** is asked for with the owner's keep-alive. If a picture throws it out, it comes back for five minutes only.

## Slices

Each commit has the owner's review, and each slice ends with `ollama_costs.py`, `memory.ps1` or `spike0-gpu.ps1` run again against E0.

| | What | Priority | Size | Needs |
|---|---|---|---|---|
| **E0** | The two scripts, and the live baseline | — | S | the owner's say for the live part |
| **E1** | The model server capped; the models let go when he stops | high | S | the owner sets two variables and restarts Ollama |
| **E2** | The changing words last; a real warm-up | high | M | E1's settings; the owner's say for the model probe |
| **E3** | The scene in two canvases; still under a maximised window | high | M | the owner's eye |
| **E4** | llava out of the start; Gemma's eyes tried (done for Gemma 4) | medium | S | the owner's say for the trial |
| **E5** | Voice, hearing and the second Fritz let go | medium | M | — |
| **E6** | Energy saver, and nobody there | medium | S | E3 |
| **E7** | Small caps in the brain | medium | S | — |

E0's scripts, E5 and E7 depend on nothing, so they can fill any gap. The desk slices (E3, E5, E6) touch `lib.rs` and the pages that plans 22 and 24 are changing, so each starts from a tree with none of that half done.

## What this plan doesn't do

Looked at and left, with why:

- **Settings, the prompt, the tour and What he said, made at every start.** The audits guessed 90 to 280 MB. Measured, each page takes 17 to 20 MB, and an empty one takes 17. Making them on demand is real work in the shell for perhaps 50 MB.
- **Smaller numbers for the model's own memory** (`OLLAMA_KV_CACHE_TYPE=q8_0`). It would save about 540 MiB of VRAM, but a published comparison finds Gemma 4 unusually hurt by it.
- **Half the context for Gemma.** It saves 256 MiB, and prompts already reach 12,700 tokens.
- **Fewer calls to pick out memories.** They follow about 40% of messages and take about 0.55 s. A queue would need clearing on `/forget` and writing out on a stop. Worth another look after E2, when these calls become the main reason old prompts are saved.
- **Trimming `fritz.db`.** 13 MB, about 27 KB more a turn.
- **The Google cards' process, about 41 starts an hour**; closing database connections by hand; the cover watch's and the mouse hook's few wakes a second. All small, all level.
- **Python's audio decoder.** PyAV 17 is reported to leak about 2.7 MB a clip. It wasn't tried here. E5's hearing commit runs 200 clips, and if it shows, hands Whisper the sound itself in place of a file.

## Risks, ranked

1. **He answers worse for it (E2).** The one slice that changes what the model reads. The probe runs before and after, and a worse score means it isn't merged. Each block can go back to the system message on its own.
2. **An Ollama update drops or renames the two settings.** Nothing breaks: the RAM grows as it does today. `ollama_costs.py` shows it.
3. **The changing part outgrows 1,028 tokens.** A long message, or a desk note and Guild Wars 2 together, costs that turn a full re-read, as every turn does today.
4. **The backdrop's step shows,** on a wide smooth light. Every 2 s is the way back, for a few tenths of a point more.
5. **A see-through window is taken for a solid one**, and the scene stands still behind it. It is a still picture, not a hole.
6. **Something is dropped while in use** (E5). Each has a lock or a "try, else later", and a test that unloads mid-sentence, mid-clip and mid-load.
7. **The test pages aren't the desk.** Edge's figures may not carry over to WebView2 with four windows and the desktop. That is what E0 is for, and why E3 is judged by it.

## Questions only you can answer, with the defaults I'd take

1. **May I run the desk and the brain for E0**, about 20 minutes, with ten test messages to your real model? **Default: asked again when the scripts are ready.** The scripts themselves need no say.
2. **The two Ollama settings:** will you set them, and quit and start Ollama? **Default: yes, right after the baseline.** They apply to anything else you use Ollama for.
3. **May the scene stop under a maximised window?** It widens what you settled for plan 14's PR 12 (fullscreen only). **Default: yes.** Nobody can see it there.
4. **On battery without energy saver**, should he draw less? **Default: no.** Energy saver is Windows asking for less; the battery alone isn't.
5. **After Fritz stops, how long should the models stay?** **Default: five minutes**, so a restart is quick. The other way is at once.

## Found along the way

- The README said llava is "only loaded when an image is analysed". The warm-up loads it at every start. The sentence went with E4's second half; with `gpt-oss` or `llama3.2` the warm-up still loads it.
- `relay_store.py`'s comment calls an unclosed database connection "harmless on CPython". In Python 3.12 they wait for the garbage collector: 400 in a row went from 142 handles to 304, and all came back. No growth, so only the comment is wrong.
- Two clips arriving first, together, could load Whisper twice. E5's lock ends that.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 73)

- **74.** What changes from message to message goes last in the prompt, in the person's own turn, and within about 1,000 tokens. The system message is the same for a whole conversation.
- **75.** Fritz lets go of the models when he stops, however they are pinned. Pinned means "while he runs".
- **76.** Fritz never sets an option of Ollama's for the whole PC. He says which help, and what they do.
- **77.** What nobody can see isn't drawn: the study scene is still under a fullscreen window, a maximised one, a lock or a dark display. Fritz himself steps aside only for fullscreen and the lock.
- **78.** A model or engine loaded for one job (voice, hearing, the second Fritz) is let go after a quiet spell. Only what every message needs stays.

## Sources (read 22 December 2026)

- **This PC:** Ollama's `server*.log` (18–22 December); the brain at `afc2206` against a stand-in for Ollama, 400 and 2,600 turns; the desk's built pages in Edge, headless, on the Intel GPU.
- **llama.cpp at the build Ollama pins** (`b13494`): `common/arg.cpp`, `tools/server/server-context.cpp` and `server-slot-sched.{h,cpp}`, `src/llama-kv-cache-iswa.cpp`, and the server's README for the defaults.
- **Ollama 0.40.25:** `llm/llama_server.go` (the environment it passes on), `server/sched.go` (keep-alive), `app/server/server.go`, `docs/faq.mdx`, `model/renderers/gemma4.go`; issues 17351, 18264, 18558 and 18099 on RAM growth; pull request 18265, a setting of its own, still open.
- **WebView2 and Tauri:** Microsoft's `ICoreWebView2_3` and `_19` pages; tauri issue 16618; wry 0.55.1 and tauri-runtime-wry 2.11.3.
- **onnxruntime 1.26:** `onnxruntime_run_options_config_keys.h`. **CTranslate2:** `python/cpp/whisper.cc` (`unload_model`, `load_model`). **faster-whisper:** issue 1762 on PyAV.
- **Gemma 4 and q8_0:** localbench.substack.com, *KV cache quantization benchmark*.
