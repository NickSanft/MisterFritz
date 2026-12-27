# 20. A tour of Fritz

[← back to index](README.md) · [plan 14 — the build plan](14-desktop-companion-build.md) · [plan 18 — his body](18-fritz-model.md) · [plan 19 — one installer](19-one-installer.md) · [decisions](DECISIONS.md)

_Written 18 December 2026, from the tree at `caf8b30`. The owner asked for a button in Settings that gives someone a tour of what Mister Fritz does, with animations, showing off how his 3D model moves. They then asked for the tour to be offered as part of the install. Its slices are T1–T5 (T for tour). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol._

_Answered 19 December 2026: the owner's answers to the seven questions are below, and the plan now follows them. Two differ from the defaults: there is no tray entry, and the first run asks whether he speaks his lines. T1–T5 were built the same day._

---

## Goal

Someone who has just installed Fritz, or is being shown him, presses one button. Over about two and a half minutes he greets them, shows his face and his moods, takes out his tome, his quill, his watch and his spectral hands, points out the cards on the wallpaper, hops to his desk card and back, and says what he does elsewhere (Discord, the web chat, Guild Wars 2, Google). A small panel beside him carries a caption for each step, with Back, Pause, Next and Stop. At the end he bows and goes back to exactly how he was.

The tour is scripted and runs on the desk alone. It works before his brain is set up, sends nothing anywhere, and changes nothing of his.

## What is there already (read 18 December 2026)

**What he can do on the desktop** (plan 18, M3–M7):
- **His acts:** `bow`, `listen`, `read` (the tome), `write` (the quill), `watch`, `conjure` (spectral hands) and `snap`; the moods `pleased`, `alarmed` and `weary`; and his habits `cuff`, `cravat` and `glyphs` (`src/avatar/acts.ts`, `ActName`).
- **The director** plays an act from what it is handed each frame (`Standing`): `work` is what a tool or a reminder has him do, `turn` the turn it is for, and `mood` his face for it. Once-a-turn gestures are keyed on `turn`.
- **Fake turns already work.** M8's `Rehearsal` (`src/avatar/render.ts`) hands the director turns named `rehearsal-N` with no brain, so a gesture plays again on each. The tour does the same with `tour-N`.
- **The vanish** (`dissolve.ts`), the wisps, his tails' drift, and his glyph face's smile and pulsing bow tie as he talks.
- **The hop:** a visit to a card is the shell's (`overlay_machine.rs`, `visit.rs`). The shell refuses one when a window covers the card. On 18 December the Claude app's window lay over his desk card, and every one of the M8 GPU run's hops was refused until it was moved.
- **The summoning ring** (`src/wallpaper/portal.ts`) flares at a card while he hops there, and only while the scene runs its loop.

**What he can say aloud.** His voice is Kokoro on the CPU in the desk (`kokoro_tts.rs`), George unless Settings › Voice names another. The avatar page alone may ask for a sentence (`tts_synthesize` checks `from_the_avatar`), and nothing logs what he says. The model (92 MB) loads with the first sentence, and `warm_in_background` loads it ahead.

**The cards:** `clock`, `weather`, `desk`, `agenda` and `inbox` (`src/wallpaper/widgets/layout.ts`, `WIDGETS`).

**Settings** (`src/control/App.tsx`) is one page of sections: his brain, *Where he is* (Show/Hide, Arrange, his eyes, clicks, start with Windows), Hotkeys, Voice, Appearance, Layout, Model, Guild Wars 2, Diagnostics and About. About has *Replay the first run*.
- **Settings › Model** shows his figure, which can be turned by hand, in C4's poses and doing each of his animations (`src/figure/poses.ts`: `DOES`, `HIS_OWN`; `figure.ts`, `turntable.ts`; in `src/control/` until T4).

**Motion:** `theme.motion` gives three levels: `functional` (none), `ambient` (below 0.8, the default 0.6) and `rich` (`src/divora/theme.ts`, `motionLevel`). Windows' *reduce motion* holds him at functional unless `motionUser` is on.

**The first run** (`src/control/firstRun.ts`) ends on the step `ready`, *Summon him*, after seven steps when Fritz runs his brain (eight for one who plays Guild Wars 2) and four when the owner does. It is the setup that follows the installer (plan 19, I4 and I5).

**The tray** has *Ask Fritz…*, Show or Hide, Arrange, *Mute push-to-talk*, Update, Appearance, Settings, Logs and Quit (`tray.rs`).

**His bubble** is at most 300 px wide (`BUBBLE_MAX_WIDTH`).

## Design

### What the tour shows

Thirteen steps. His lines are a first draft, written for the owner to rewrite in T1. `{summon}` and `{talk}` become the person's own keys, or "your prompt key" and "your push-to-talk key" when none is bound (as built in T1: "a key you choose in Settings" ran his talking line to four lines of his bubble).

| # | Step | What he does | What he says | The panel's caption |
|---|---|---|---|---|
| 1 | Hello | He comes into view where he stands (the vanish run backwards if he was hidden), then bows. | "Good evening. I'm Fritz, your butler. Allow me to show you around." (Morning, afternoon or evening, by the clock.) | Mister Fritz lives on your desktop, and in a few other places. |
| 2 | His face | `pleased`: his glyphs make a slight smile, and his bow tie pulses as he speaks. | "No face to speak of, I'm afraid. I manage with punctuation." | His face is made of symbols. They smile, start and tire with his mood. |
| 3 | Talking to him | `listen`: his listening pose. | "Press {summon} to write to me, or hold {talk} and simply speak." | The keys are yours to change in Settings › Hotkeys. Nothing is listening now. |
| 4 | Reading | `read`: the tome. | "Put a document in my folder and I'll read it for you." | His folder is in Settings › Documents & data, if Fritz runs his brain. He reads with his tome out. |
| 5 | Writing | `write`: the quill. | "I keep notes, and I remember what matters to you." | He writes when he makes a note or remembers something. |
| 6 | Conjuring | `conjure`: his spectral hands. | "Some tasks call for more hands than I was given." | When he searches or works something out, more hands appear. |
| 7 | The time | `watch`, with an example reminder in his bubble. | "Shall I remind you of something? I'm never late." | For example: *Stretch your legs, 3:00 PM.* Reminders show in his bubble like this. |
| 8 | The study | Each card on show gets the ring in turn. | (Nothing: the captions carry it.) | One line per card: the clock, the weather, his desk's note, today's agenda, the inbox. |
| 9 | The hop | He goes to his desk card and back, with the ring. | "When I leave a note on my desk, I take it there myself." | He visits a card when he puts something on it. |
| 10 | Elsewhere | `cuff`. | "I'm not only here. I keep a few other houses." | Discord, the web chat, Guild Wars 2 and Google, each marked *on* or *in Settings*. |
| 11 | Moods | `alarmed`, then `weary`, then `pleased`. | "I have moods. Mostly composed." | — |
| 12 | Up close | On the desktop he stands still. In the panel his figure turns slowly, doing his animations one after another, and can be turned by hand. | — | His own body, built for him. Drag to turn him. |
| 13 | Goodbye | `bow`, then he goes back as he was: hidden again if he was hidden. | "That concludes the tour. Ring whenever you need me." | Show it again any time: Settings › Fritz › *Give a tour*. |

Played through it takes about two and a half minutes: each step lasts as long as his act and his words, and two seconds more.

**Where a step can't be shown, it says so and goes on:**
- **The study**, with the scene off: one line points to Settings › Appearance. A card that isn't shown is left out.
- **The hop**, when his desk card is covered, on another monitor, or off: he snaps his fingers, and the caption says he goes to a card when he can see it.
- **Elsewhere** names only what is switched on or can be. It never names a server, a person or an id.

### How it runs

Three parts, as for the hop: the shell decides, his page performs, and the panel shows.

**The shell owns the tour** (`tour.rs`), as it owns a visit. A pure `TourCore` holds `Idle`, `Starting`, `Step(n)` and `Ending`, and returns effects for the shell to carry out:
- show him, if he was hidden;
- hide Settings, which is large and would lie over his cards, and bring it back afterwards where it was;
- open the panel and close it;
- hand his page a step, the ring a card, or the visit his desk card.

The person's own business ends the tour at once, and puts everything back:
- a turn for the desk, a reminder, push-to-talk, or the summon key;
- the park key, Hide, or Arrange;
- a fullscreen app (the wallpaper's own check);
- the panel's Stop, Esc, or the panel closed;
- Fritz quitting.

His real work always wins, and he is never left halfway through a script. Every stop reason has a test.

**The steps live in one data file** (`desktop/src/shared/tour.json`), which both sides read, as `wire.fixture.json` is read now. Each step has its id, title, caption, line, act or acts, mood, card, and whether it hops, vanishes or shows him up close. Tests on both sides check that:
- every act is an `ActName`, and every card is a widget;
- every line fits his bubble in three lines;
- the whole runs between two and three minutes at rich motion.

**His page performs a step** (`src/avatar/tour.ts`, a `Tour` class beside `Rehearsal`):
- **The act:** it hands the director the step's act and mood under the turn `tour-N`.
- **The words:** it puts the line in his bubble. It speaks the line through `tts_synthesize` when his voice is installed and the panel's sound is on, and asks for the voice to warm as the tour starts. A step never waits for his voice, so a slow first sentence doesn't stall it.
- **The hop:** it asks for the visit as a placing tool does, so the shell makes the same checks, and he places nothing.
- **Done:** it tells the shell when the act and the words are both done (`avatar_tour_step_done`), once a step.

**The ring marks each card** (`wallpaper:spotlight`), drawn by `portal.ts`'s ring at the card's middle. As now, it shows only while the scene runs its loop.

### The panel

The panel is a small window of its own (`src/tour/`, capability `tour.json`), in the Divora chrome:
- the step's title and caption, with the caption read out by screen readers (`aria-live`);
- a dot for each step;
- Back, Pause, Next, Stop, and a sound toggle;
- keys: → or Enter for next, ← for back, Space to pause, Esc to stop.

**Where it goes.** It opens on his monitor, clear of him and of every card. A pure `panel_spot` beside `spot_beside` in `visit.rs` finds the place, and is tested with the same kind of table. Today's hop showed why: one window over a card refuses every visit. The tour moves only Fritz's own windows, and never anyone else's.

**Up close.** For step 12 the panel grows to hold his figure, using Settings › Model's own `Figure`, turning slowly through `DOES` and `HIS_OWN`.

**Focus.** The panel takes the keyboard, because the person clicked to start the tour, and gives it back to Settings at the end. His own window still never takes it (Spike 0's rule).

### Asked at the end of setup

At the owner's request, the setup that follows the installer offers the tour.
- **The question.** The first run's last step, *Summon him*, ends with: "Would you like a short tour of what he can do?" It has *Show me* and *Not now*.
  - *Show me* closes the first run as summoning him does, and starts the tour once he is on screen.
  - *Not now* says where the tour lives.
  - Beneath it is a tickbox, *He speaks his lines*, ticked (the owner's answer to question 3). It is kept with the answer (`tour.spoken` in `settings.json`), and the panel's sound toggle starts from it. Without his voice, his bubble carries the words alone either way.
- **Both ways through ask it:** the longer one when Fritz runs his brain, and the four steps when the owner does.
- **It needs no brain.** It still runs if his models are still downloading, since everything in it is local.
- **Asked once.** The answer is kept (`tour.offered` in `settings.json`), so a normal start never asks again. A replay of the first run asks again, as a replay keeps nothing.
- **An update never asks** (plan 19, I8).
- **The installer's own pages don't change.** Their last one comes before he is set up, when there is nothing yet to show. Question 2 has the other way.

**Settings › Fritz** (*Where he is*) gets a row, *Give a tour*, with a Start button. It is greyed out while he is arranged or closing.

### What it never does

- **Sends nothing** to his brain, Discord, Google, ArenaNet or Open-Meteo. The tour makes no network request of any kind.
- **Writes nothing** of his memory, schedules, notes or cards. The example reminder lives only in his bubble.
- **Opens no microphone,** reads no clipboard and takes no screenshot.
- **Moves no other app's window.**
- **Logs none of his lines,** as his voice already doesn't: only that a step began or ended, and why the tour stopped.
- **Shows nobody's name or id,** only the person's own keys and which of his features are on.

### Motion and sound

- **Motion.**
  - At *rich*: everything.
  - At *ambient*: the same acts, as they play at ambient already.
  - At *functional*: he doesn't move. There is no hop, no vanish and no ring. Each step shows its caption, his bubble and his face, and Up close shows a still figure that can be turned by hand.
- **Sound.** He speaks in his voice when it is installed and `tour.spoken` lets him: the first run's answer, or on when the tour is started before the first run has asked. The panel's sound toggle mutes or unmutes him, and keeps what it is set to in `tour.spoken`. Without his voice, his bubble carries the words alone.

## Slices

Each is one commit or two, with the owner's review.

- **T1. The script and the shell's tour (M).** `tour.json` with his draft lines, `tour.rs` (`TourCore`, its effects and stop reasons), and both sides' script tests. Nothing shows yet. *The owner reads and rewrites the lines here.*
  - (As built: `src/shared/tour.json` holds the 13 steps with the drafted lines and captions as the owner took them; moods has no caption, the study's cards and the places carry their own lines (`cardCaptions`, `placeNames`, marked *on* or *in Settings* by `placeMarks`). An act named for a mood is shown as that mood. A step lasts as long as its acts one after another, its words at 2.5 words a second, its cards rung 3 s each, or its own length (the hop 10 s, up close 24 s), whichever is longest, and 2 s more: 2 min 9 s in all. `src/shared/tour.ts` reads it: `fill` puts in the time of day and the keys (keys so long his line would run past three lines named as if unbound), `stepSeconds` times a step, `bubbleLines` counts his bubble's lines as it breaks them (34 characters a line: 300 px less its padding, over a 14 px character; a newline breaks, and a word longer than a line runs on). `tour.rs` reads it too (`include_str!`), its acts checked against the act names pinned in `wire.fixture.json`, and holds `TourCore`: Start (with whether he is hidden and Settings open), Shown, StepDone (by its turn), Next, Back, Pause, Resume, Stop and Hidden in; OpenPanel, HideSettings, ShowHim (a show never saved, so the person's Hide survives a quit), Perform (a step under a new turn, `tour-N`, held if the tour is paused), Pause, Resume, Halt, ClosePanel, RestoreSettings and HideHim (always answered with Hidden) out. A stop puts back what the tour changed; he is hidden again only when the tour ends itself, by the panel, or for a fullscreen app, never for his real business or the person's own Hide or park, and quitting changes nothing. A step done while paused goes on once played; a done for an older turn, a step played again included, is not the one in hand. While he is hidden again, any stop ends the tour there, with nothing left to put back. Phase and stop names are pinned in `wire.fixture.json`. Not carried out until T2.)
- **T2. He performs it (M).** `tour.ts`: his acts, moods, bubble, voice, the vanish, the hop through the visit, and step done. Started from a Settings row that a debug build alone shows, until T3.
  - (As built, in two commits: 1 his page's `Tour`, pure; 2 the shell carrying the tour out, and his page wired to it. Commit 1: `src/avatar/tour.ts` takes a step as the shell hands it (`parseStep`: step, turn, held or not, spoken or not) and gives his turn (`tour-N`), his bubble's text (the line filled, the example under it, none for a step with no line) and what he says aloud (the line, only if spoken, never the example). His acts follow one another, each for as long as its clip runs on his model, the last held to the step's end; an act named for a mood is his face's mood too; the hop step's card is kept while it is on. Its time stands still while paused; it tells the step done once, when `stepSeconds` is up and he is home from any hop, and begins again for a turn handed out anew. In `state.ts` a step is a turn of the page's own, over as it begins, never over a turn still on. Commit 2: `src-tauri/src/tour_host.rs` carries `TourCore` out, one tour for the whole app. It starts (`tour_start`, from a row in Settings › Fritz that a debug build alone shows, and that the shell refuses in any other) only while his window is up, locked, not at a card and not stood aside for a fullscreen app. Each step goes to his page as `tour:step`, with the person's keys for his line, and the page says when it is done (`avatar_tour_step_done`). Shown from the person's Hide, his page is told first (`tour:appear`) and he comes into view through his vanish run backwards; the state file keeps him hidden meanwhile, so a crash or a quit mid-tour leaves him as the person had him. Hidden again the same way: `tour:leave`, he vanishes and says so (`avatar_tour_gone`), and is parked as he was; 3 s later he is parked anyway, and a page that sees him parked already says so at once. Each stop is caught where it happens: a press of his keys, Hide and Arrange from the tray or Settings, the cover watch, his window closed under the tour (a new stop, `window`, which hides him again as the person had him), quitting (before the state is saved), and, from his page, a question asked at the desk or a reminder come due (`avatar_tour_stop`, for those two alone). While he vanishes at the end, his real business has him whole again (`StayShown`, `tour:stay`); a stop that would hide him again anyway, such as a fullscreen app, leaves him going, so the person's Hide is kept; and parked already when he is hidden, his page is told to be whole for when he is next shown. His page performs each step as a turn of its own: its acts for the director (the moods among them, so no second mood gesture), its line in his bubble and in his voice where that is installed, and its hop as a visit that only shows his desk card, where he snaps his fingers with nothing placed (`hop.ts`'s `show`). Event and command names are pinned in `wire.fixture.json`. The log says only that a step began, by its id, and why the tour stopped. The panel, and Settings put out of the way and back, are T3's.)
- **T3. The panel (M).** The `tour` window and its capability, `panel_spot`, its keys and buttons, Settings hidden and brought back, and the sound toggle, which starts from `tour.spoken`.
  - (As built, in two commits: 1 the pure parts; 2 the window, its page and the shell's side. Commit 1: `panel_spot` in `visit.rs` places the panel, given its size, his window, the cards and his monitor's work area: beside him on the side facing the middle, its foot level with his, then his other side, above him, the work area's corners and the middles of its top and bottom, each 12 px off him and in from the edges where there is room; the first clear of him and every card, else the one overlapping least. `tour.spoken` joins `settings.json`, on by default, and the shell alone reads it until the first run asks (T5). `src/tour/view.ts` says what the panel shows: a step's caption (its own, else its places by name), "Step 3 of 13", Next as Finish on the last step, Pause as Go on while paused, a dot a step; and what its keys do (→ or Enter next, ← back, Space pause or go on, Esc stop; none with Ctrl, Alt or the Windows key, none held down, and Enter or Space on its own buttons left to them). The study's captions card by card, and which of his places are on, come with T4. Commit 2: the `tour` window, declared hidden in `tauri.conf.json` (360 by 220, on top, out of the taskbar, `tour.html`, capability `tour.json` with events alone), and `tour_panel.rs`, which carries out the tour's panel effects on the main thread in the order the tour stepped: the panel placed by `panel_spot` beside where he stands (on his monitor; the study's cards on the primary only) and shown, taking the keyboard with `try_foreground` after saving who had it; Settings hidden after, if it was open and not minimised. At the end, Settings is shown and given the keyboard before the panel hides, but only if the panel still had it; without Settings, the keyboard goes back to whoever had it (`keyboard::hand_back`). Alt+F4 on the panel stops the tour. The panel's page (`src/tour/`) hears `tour:status` (phase, step, paused, `spoken`, and a count so the newest wins), asks `tour_status` as it loads and when it gets the keyboard, and calls `tour_press` (next, back, pause, resume, stop) and `tour_sound`, which keeps `tour.spoken`; each step's `spoken` is that setting now, and muting mid-step tells his page (`tour:sound`), which stops the line he is saying. The panel joins the paced and no-CSS-animation page gates. From the review: the sound is read under the tour's lock wherever a status is numbered, so the newest status always has the newest sound (two quick toggles end as the second left them); a tour begun puts the keyboard on the panel itself, never on a button or the toggle the last tour left focused; and Settings brought back while the panel hasn't the keyboard comes back quietly (unfocusable while shown), since tao shows a maximised window by maximising it again, which would take the keyboard from his prompt opened by the key that stopped the tour.)
- **T4. The study and up close (M).** `wallpaper:spotlight` on each card, with the panel's caption for each card as it is rung, the Up close figure in the panel, which of his places are on (Elsewhere's marks), and every step's functional-motion version.
  - (As built, in four commits: 1 the study; 2 the hop's fallback and Elsewhere's marks; 3 Up close; 4 functional motion. Commit 1: each step is handed, with its turn, the cards it rings that are on show on the primary monitor's scene, in the script's order (`StepPayload.cards`): there, and with no window in front of them but his, by the hop's own test (`card_cover`); none with the scene off. A card covered by the time it is rung keeps its caption but isn't rung, and the study's fallback caption now says its cards are covered or off. His page rings them `ringS` seconds each, its time standing still while paused, and the step lasts as long as the cards on show take; with none it falls back, lasting as long as its fallback caption takes to read. What a step shows (the card rung, none before, between or after, and whether it falls back) his page tells the shell once each time it changes (`avatar_tour_shows`), before the step is done. `TourCore` keeps it for the step in hand alone (another turn's, or a card not the step's, is nothing; a new step or the end clears it), tells the panel whenever it changes, and rings each card once as it comes (`Spotlight`): the shell finds the card where it is now and sends the primary's scene `wallpaper:spotlight`, the hop's ring at the card's middle, sized so that at its smallest all of it, its fainter inner line too, clears the card's corners by 8 px at 100%. Like the hop's, it shows only while the scene runs its loop; and as a ring round a card is big, the scene now counts where the ring's patch now and as it was overlap once (`repaint.ts`), so it still draws only that patch between whole frames, not the whole page 30 times a second. The panel's caption is the step's fallback caption when it falls back, the card's own line while one is rung, else as before. Commit 2: when the shell refuses the tour's hop (his desk card covered, on another monitor, or off), he snaps where he stands as before, and the step falls back too, told the shell as the study's is, so the panel shows why; it lasts at least as long as that caption takes to read. No motion and no hop is commit 4's. Elsewhere's places are each marked *on* or *in Settings* ("Discord: on · The web chat: in Settings · …") where Fritz runs his brain (`brain.hosted`): read once as a tour starts from that brain's own settings, Discord on with a token for his bot, the web chat with a password for it, Guild Wars 2 and Google by their switches (`1`, `true` or `yes`, as his brain reads them), and nothing of their values goes further. A brain the person runs is theirs: its places are named without marks. The panel hears them in its status (`placesOn`), and every caption it can show fits three lines of it. Commit 3: Settings › Model's figure, its turntable and its poses move to `src/figure/`, out of the control window's folder, so the panel can load them; it loads the figure, three.js and all, only for Up close, and lets it go with the step. As Up close begins the panel grows to 360 × 600 (never past the work area) and is placed again beside him; it goes back to its own size as the step is left, or after it closes. His figure goes through `DOES` then `HIS_OWN`, one after another, each once round (a vanish for a round of it), turning once round over the step's 24 seconds, and on from the first again while the tour is paused. A drag turns him and rests the turning 3 seconds; the arrow keys stay the tour's, so his stage takes no keyboard, and a reader hears the caption, not the picture. He moves whoever has the keyboard: it is the tour's own show. The panel reads his model by Settings' own command (`model_bytes`), which now lets the tour's panel too. Where he can't be drawn, the panel says so and the tour goes on. Up close's still figure at *functional* is commit 4's. Commit 4: at *functional* he comes on screen for the tour and goes again at once, with no fade (`Dissolve.follow`: patches at rich, a fade below it, at once with none, for his hop as well). His acts aren't played there (`acts.ts` already does none with no motion), so they take no time in a step's length, but for the moods', which his face still shows each for as long as it would be; a step lasts as long as its words, its cards and its own length. There is no hop and no snap, and the step shows its own caption, as before; the study's ring is the scene's, which rings only while it runs its loop, never when still. Up close's figure stands still at *functional*, to be turned by hand, and goes through his animations again if the theme moves again. Where his model can't vanish he snaps where he stands, as before, and the hop's step now falls back too, its fallback caption saying so: "He goes to a card when he can. Just now his desk card is covered, away or off, or he can't vanish in this model.")
- **T5. Ways in (S).** The *Give a tour* row for everyone, the first run's question and its *He speaks his lines* tickbox, a line in the README, and the owner checks (below). No tray entry (question 1).
  - (As built, in one commit: the row is everyone's, and the shell gives a tour in any build; it is greyed out while his window is closed or closing, or he is being arranged, and the shell says why for the rest. The first run's last step ends with the question, after its other rows, asked on a replay always and otherwise until it has been answered (`tour.offered` in `settings.json`, read as the first run opens). *Show me* summons him as *Summon Fritz* does and gives the tour once he is on screen (open, locked, shown and not at a card), waiting 15 s at most, as his window may have had to open again; refused, or not on screen in time, Settings comes back to say why. While he is being summoned, by *Show me* or *Summon Fritz*, nothing else on the step acts: *Skip setup*, *Back* and *Not now* would be undone as the summon puts the first run away. *Not now* says where the tour lives ("Whenever you like: Settings › Fritz › Give a tour.") and hands the focus to *Summon Fritz*. Summoning him past the question keeps it answered too. *He speaks his lines* is kept as `tour.spoken` as it is ticked, waiting for the shell's word as the step's switches do. The README's *His body* has *A tour of him*. Decisions 59–61 stay proposed, as `DECISIONS.md` records none past 27.)

**Order:** after the current work (question 6). Plan 18 is done; the plan beneath his Guild Wars 2 replies comes first, then T1.

**Tests** follow each side's habit:
- **Rust:** `TourCore`'s table and every stop reason; back as he was (hidden, shown, Settings where it was); `panel_spot`'s table; `tour.json` read and matched to the act list.
- **vitest:**
  - the script's checks;
  - `Tour` on a fake clock: turn ids, what the director is handed, the line in his bubble, his voice asked for only when installed and on, done reported once;
  - the panel (jsdom): keys, buttons, dots and `aria-live`;
  - the first run's question on both ways through: kept once answered, *He speaks his lines* with it, and asked again on a replay.
- **The rules:** the page rule scripts (paced, no CSS animation, no input) for his page and the scene; mutants under the watchdog; one lean review per slice.

**The owner's live checks** (each on the owner's say):
- the whole tour at rich, ambient and functional, with his voice and without;
- started with him hidden, and ending hidden again;
- his desk card covered, so the hop falls back;
- a reminder, and then push-to-talk, mid-tour, each ending it;
- the first run's question, seen through *Replay the first run*;
- a GPU run over the tour, for its busiest second (M8's script).

## What this plan doesn't do

- **No new animations.** The tour uses the acts he has. New ones, such as a wave, belong to plan 18's *Later* list.
- **No recording of the tour.** A short clip for the README could come later.
- **No tour on Discord or the web chat.**
- **No sample conversation with his real model.** A live answer could be wrong, slow, or need a brain that isn't set up yet.
- **English only,** like the rest of the desk.

## Risks, ranked

1. **Something covers a card,** as on 18 December. The tour moves Settings out of the way and places its panel clear of every card. For anyone else's window, the step falls back and says so.
2. **His real business mid-tour** (a reminder, a desk message, push-to-talk). The tour ends at once, and each case is tested.
3. **Two pictures of him at once** in Up close, his window and the panel's figure, on an integrated GPU. It lasts seconds, and T5's GPU run measures it. If it costs too much, his desktop loop pauses while the figure shows, as it does when he is parked.
4. **Focus.** The panel takes the keyboard because the person asked for the tour. His own window never takes it, and the foreground log (Spike 0) runs over one tour to show it.
5. **The script drifting from his acts** as plan 18 changes them. The tests tie every name to `ActName` and to the shell's list, so a rename fails the build.
6. **An example taken for the real thing.** Each is marked *For example*, and none uses a real name.
7. **His voice's first sentence is slow,** as the model loads. It is warmed as the tour starts, and no step waits for it.

## The owner's answers (19 December 2026)

Each question had a recommended default, and the plan was written to the defaults. Where an answer differs, the plan above now follows the answer.

1. **Where can it be started?** **Answer: in Settings and after the install.** That is Settings › Fritz (*Give a tour*) and the end of the first run (asked). The default also had the tray (*Give a tour…*), which is left out.
2. **Where in the install is it offered?** **Answer: on the first run's last step** (the default), after he is set up and on screen, not on the installer's last page.
3. **Does he speak his lines?** **Answer: yes, but asked during the install.** The first run's question carries a tickbox, *He speaks his lines*, ticked and kept as `tour.spoken`. The panel's sound toggle starts from it.
4. **Does it play by itself?** **Answer: yes** (the default): about two and a half minutes, with Pause, Back, Next and Stop always there.
5. **Its own small panel, or inside Settings?** **Answer: its own** (the default), because Settings would cover his cards.
6. **When?** **Answer: after the current work.** Plan 18 is done; the plan beneath his Guild Wars 2 replies comes first, then T1.
7. **His lines.** **Answer: they look good** as drafted. T1 takes them as they are.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 58)

- **59.** The tour is scripted and local. It sends nothing to his brain or the internet, writes nothing of his memory, schedules, notes or cards, opens no microphone, and works with no brain at all.
- **60.** The shell owns the tour as a pure state, as it owns a visit. The person's real business ends it at once, and it puts him back as he was. It moves only Fritz's own windows.
- **61.** The tour's steps live in one data file that both sides read and test against his acts. Examples are marked as examples. The first run offers the tour once, on its last step, and asks there whether he speaks his lines.

## Sources (read 18 December 2026)

All local, from the tree at `caf8b30`:
- `desktop/src/avatar/`: `acts.ts`, `render.ts` (`Rehearsal`), `hop.ts`, `bubble.ts`;
- `desktop/src/wallpaper/`: `portal.ts`, `widgets/layout.ts`;
- `desktop/src/control/`: `App.tsx`, `firstRun.ts`, `poses.ts`, `figure.ts`, `turntable.ts`, `sections/Model.tsx`;
- `desktop/src/divora/theme.ts`;
- `desktop/src-tauri/src/`: `kokoro_tts.rs`, `lib.rs` (`tts_synthesize`), `tray.rs`, `overlay_machine.rs`, `visit.rs`;
- the desk's log from the M8 GPU runs of 18 December, for the covered card.

## Appendix: index entry for `plans/README.md`

> [20. A tour of Fritz](20-demo-tour.md) — a *Give a tour* button in Settings, and the same offer at the end of the setup that follows the installer. In about two and a half minutes he greets the person, shows his face and moods, his tome, quill, watch and spectral hands, rings each wallpaper card, hops to his desk card and back, says what he does elsewhere, and turns up close in a small panel that carries the captions and Back, Pause, Next and Stop. It is scripted and local: nothing is sent or changed, the person's own business ends it, and he goes back as he was. Slices T1–T5, after the current work, as the owner answered on 19 December 2026. Decisions 59–61 proposed.
