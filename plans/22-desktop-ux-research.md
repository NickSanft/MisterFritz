# 22. The desktop app's UI and UX: research and recommendations

_2026-12-20, at 1a83079 (desktop 0.8.0). Slices U1 to U7 were built from
21 to 23 December 2026, all but R12's switch for each card and its privacy
choices, which came with plan 28's F9 on 27 December. Nothing in it overrides [DECISIONS.md](DECISIONS.md) or the plans.
Where a recommendation would revisit an owner decision, it says which one._

## How this was made

- **Four code audits**, one per surface: Settings and the first run; Fritz
  on the desktop (his bubble, the prompt, the menu, hotkeys, push-to-talk);
  the study scene, Layout, the hop, the tour and updates; and the Divora design
  system with accessibility. Each audit cited `path:line` for every claim. They
  found 92 issues in all.
- **Three outside research briefs**, with 49 findings, each backed by sources
  the agent actually opened. They covered desktop companions and ambient
  assistants (Microsoft Agent and Clippy's lessons, Horvitz's mixed-initiative
  work, calm technology, interruption research, Desktop Mate, VPet, Copilot,
  Raycast, Recall). They covered Windows 11 desktop practice (Fluent and
  Windows settings guidance, notification-area guidance, Focus and Do Not
  Disturb, contrast themes, UI Automation with WebView2, WCAG 2.2, PowerToys,
  1Password, Rainmeter, Wallpaper Engine and Lively). And they covered
  conversational UI (Microsoft's HAX guidelines, Google PAIR, Google
  conversation design, Apple's generative-AI guidance, NN/g, voice-UI
  research).
- **One synthesis** merged the audits and research into 35 recommendations,
  ranked by their effect on a newcomer who installs from GitHub first, then
  on you day to day.
- **One adversarial check** re-opened every cited line, searched for
  behaviour that already exists, read the plans for decisions the synthesis
  missed, and opened the sources that carry the most weight. It confirmed
  27 recommendations and part-confirmed 8, refuting none. The corrections are
  folded in below.
- **A look at the real app** on 2026-12-20, on your 4K screen at 200%: the
  study scene, the tray and his menu, and every section of Settings (opened
  from the tray, scrolled through, then closed again). I changed nothing.
- **My own checks** of the claims that matter most (the desk framing, the
  tray tooltip, the card defaults, the bubble's hold, the undefined `--accent`,
  the tour's inbox caption, schedules without Discord). All held.

## The short version

The engineering under the desktop app is unusually careful. Focus goes back to
the app you came from, refusals are worded with care, motion honours Windows'
setting, secrets never reach a page, and contrast is tested. The weak points
are structural, and they fall hardest on a newcomer:

1. **Everything he says lives only in his bubble.** The bubble is click-through
   and about 300 px wide. It drops the *oldest* lines of a long answer (where an
   answer-first reply keeps its answer), and fades after 6 to 30 seconds.
   Nothing can be read again, copied, or heard by a screen reader. Typed desk
   turns aren't even asked to keep it short.
2. **The first launch surprises people and leaves them stuck.** Their wallpaper
   is replaced without a word. Cards sit under their desktop icons. The tray
   icon starts hidden in Windows 11's overflow. A single click on him does
   nothing, and nothing on the desktop says double-click or Ctrl+Alt+F.
3. **His state is invisible.** He looks the same whether his brain is up,
   starting or unreachable. The tray tooltip never changes, refused hotkeys
   only reach the log, and stale cards just dim.
4. **Settings is one nine-screen scroll** with no navigation. The plain section
   names are in the faintest text on the page. Some controls stop his brain or
   forget a key on a single click, and developer rows (Spike 0, hook timings,
   env-var names, rigging poses) are shown to everyone.

Most fixes fit the recorded decisions as they stand. The avatar stays
never-focused, his menu stays mouse-only, motion stays JS-paced and the
wallpaper takes no input. A handful are flagged as revisits.

### The ten that matter most

| # | Change | Size | Rec |
|---|---|---|---|
| 1 | Ask the brain for bubble-sized answers on typed desk turns | S | R2 |
| 2 | A "What he said" window: his recent replies, notices and reminders, selectable and copyable | L | R3 |
| 3 | Show his brain's state in the tray tooltip, over him, in his menu and in the prompt | M | R4 |
| 4 | Say in the first run that the study replaces the wallpaper, and offer to keep theirs | S | R1 |
| 5 | Teach the ways in on the desktop itself, once each, tied to the person's own actions | M | R7 |
| 6 | Move the default cards off the icon column | M | R6 |
| 7 | A navigation rail and plain-name headings in Settings | M | R10 |
| 8 | Confirm the switches that stop his brain or forget a key | S | R8 |
| 9 | Reminders that survive an empty chair | M | R13 |
| 10 | Focus rings that show, contrast-theme support, and readable small text | S | R19, R24 |

## What it looks like today (seen 2026-12-20)

- **The study scene.** The clock and weather cards sit in the top-left column,
  and the desktop icons are drawn over their left edge. The empty states ("Nothing
  asked at a desk yet.", "Nothing unread.", "Nothing more today.") are dim grey
  on near-black. "Nothing asked at a desk yet" means nothing to a newcomer.
- **The tray.** Fritz's icon (the bow tie) is in the hidden-icons overflow
  behind the ^ by the clock, among a dozen others. That is where Windows 11 puts
  every new tray icon. Left-click opens his menu: *Ask Fritz… / Hide Fritz /
  Arrange Fritz… / Mute push-to-talk / Appearance ▸ / Settings… / Open
  Fritz's logs / Quit Mister Fritz*. No item shows its key.
- **Settings.** One long page with no rail, no search and no jump links. The
  scrollbar thumb is a sliver. Opened from the tray, it came up halfway down
  (Appearance), with nothing to say where it was. Headings are butler phrases
  ("Where his mind is", "How the house looks", "If something goes wrong"). The
  plain name (BRAIN, APPEARANCE) is a tiny eyebrow above each. Settings ›
  Model shows the rigging poses (Standing, Arms out, Arms up, Bent over,
  Stride, Fists) next to his animations, plus a raw AppData path and the
  `avatar.vrmPath` setting name. Diagnostics shows "Spike 0's check". The
  *Default* buttons beside the hotkeys are barely visible. The dark theme is
  polished and consistent throughout: rounded panels, segmented controls,
  clear purple accent.
- **The Layout editor** is a schematic: labelled rectangles in a box, with no
  wallpaper, icons, Fritz or card text in it. Sliders read "77.8% across",
  "3.3% down".

## What to keep

These are strengths, and the outside research backs each one. None of the
changes below should lose them.

- **The prompt's keyboard hand-back.** Focus goes back to the app you came
  from, Enter and Esc act on key-up so nothing leaks, the draft survives Esc,
  ↑ recalls the last question, and the prompt refuses to open over
  fullscreen. This beats Raycast and ChatGPT's companion window.
- **The never-focused, click-through avatar with a mouse-only menu**
  (decision 29, PR 5). It keeps the keyboard with your work, as Microsoft's
  Lumiere and LookOut helpers were designed to. New features belong in
  separate focusable windows, never in him.
- **Good manners.** He parks under fullscreen and on the lock screen,
  reminders wait while he is hidden, a late reminder says when it came, habits
  stop while you're engaged, and the watch never undoes your Hide. This matches
  Microsoft Agent's etiquette guidance.
- **Reactive by design.** No unprompted speech, typed answers never spoken,
  reminders never voiced. This keeps him clear of the Clippy and Lumiere
  failure and in line with interruption research.
- **Gestures that carry meaning.** The tome while he looks something up, the
  quill while he writes, the watch for reminders, conjuring a picture, the
  listening lean. This is the "persona effect" used well: charm that tells
  you something. Mood weights stay subtle.
- **Push-to-talk feedback while he's visible:** a listening pose, a real level
  meter, an echoed transcript, barge-in, and refusals in his voice.
- **Specific, actionable connection copy** (`desktop/src/shared/link.ts:62-114`),
  generated by pure, tested view functions.
- **Motion discipline.** One `effectiveMotion()`, the Windows override,
  functional motion that never hops, and the lints that keep CSS animation
  off the always-visible pages.
- **Contrast tests** for the bubble, prompt, tour panel and parts of
  Settings. Extend them (R20), don't replace them.
- **Secret handling, and a wizard built from Settings' own rows,** so the
  two can't drift apart.
- **An accessible Layout editor** (real buttons, aria-pressed, arrow keys,
  sliders with value text, forced-colours styles).
- **The hop's engineering** (cover detection, including the Start menu;
  cloaking; GPU cost cut from 12% to 4.4%), **safe updates** (nothing
  fetched unasked; hash and free space checked) and **the tour** (local,
  captioned, keyboard-driven, puts him back as he was).

## Recommendations

Each has a size (S under a day, M a few days, L a week or more), the evidence
in the code, the change, its outside support, and any decision it touches.
✔ means the checker confirmed it. ◐ means part-confirmed, and the wording
below is the corrected one.

### A. Nothing he says is lost

**R2 ✔ Ask the brain for bubble-sized answers on typed desk turns** (S, high).
`mister_fritz.py:169-171` gives `DESKTOP_TEXT` no length cue, while
`DESKTOP_VOICE` (172-174) asks for 30 words. The bubble is 300 px wide
(`desktop/src/avatar/bubble.ts:17`) and clips its *oldest* lines
(`BubbleView.ts:7-9`, `bubble.css:59-73`). Add one line to the desk-text
framing, along the lines of "your reply appears in a small bubble; lead with the
answer in two or three sentences and offer more if asked". Once a finished turn
overflows, anchor it at its top. The framing is per turn and never kept, so it
can't leak into later turns. *Support:* Google conversation design (a display
prompt is a condensed version, with details elsewhere); NN/g (answer first).

**R3 ✔ A "What he said" window** (L, high). Once the bubble fades, his words
are gone. The bubble has `pointer-events` and `user-select` set to none
(`bubble.css:36-37`), `plainText` drops link URLs (`bubble.ts:232`), and asking
again resets the view (`state.ts:161-162`). No history exists anywhere in
`desktop/src`. The study's desk card keeps only the last exchange, and only
while the scene shows. Build a small, still Solid window in Divora tokens,
built like the prompt. It takes focus because you asked for it. It lists
this session's last ~20 exchanges, tool notices and reminders with times,
held in memory only. Text is selectable, links open through the shell, and
each entry has a Copy button. A `role="log"` region announces only finished
replies. Open it from a *What he said…* item in his menu and the tray, an
*Earlier ›* button on the prompt's meta line, and perhaps a hotkey. Meanwhile,
have `plainText` keep links as "text (example.com)". *Support:* WCAG 2.2.1
(timed content needs another way to reach it); HAX G12 (remember recent
interactions); Microsoft Agent (no feature should require the character, and
speech must not be the only output); Raycast and ChatGPT's companion both hand
off to a full history. *Decisions:* none. The avatar stays never-focused. The
alternative, keeping the prompt open to stream the reply, would revisit PR 4's
"Enter sends and hides" (see the questions).

**R14 ◐ Let people keep his words up as long as they need** (M, medium). A
finished reply holds for max(6 s, 50 ms per character), capped at 30 s, with no
setting (`desktop/src/shared/motion.ts:26-28`). Add *His words stay: Briefly /
Longer / Until I clear them* in Appearance, with at least a tenfold range. Today's
timing stays the *Briefly* default. *Corrected:* the hover hold working only with
eyes-follow on is a deliberate privacy choice (`desktop/README.md:680-693`), and
measuring the window rather than the bubble was chosen on purpose
(`plans/14-desktop-companion-build.md:730`). Changing either is your call. A
keyboard hold (the prompt key while a bubble stands) avoids both. *Support:*
WCAG 2.2.1 (turn off, or adjust tenfold); reading speeds range from about 100
to 400 wpm.

**R13 ◐ Reminders that survive an empty chair** (M, high). A reminder shows for
30 s, silently, then goes (`desktop/src/avatar/reminders.ts:24-29`). Nothing reads
idle time (there is no `GetLastInputInfo`). Pause a reminder's hold while you're
idle (60 s or more with no input, read in the cover watch's 1 s loop). After it
fades, leave a still watch sigil over him until the cursor passes or the prompt
opens. Gather reminders that waited into one "While you were away" bubble. List
them in R3's window. An optional, silent Windows notification, off by default,
could cover the times he can't be seen. *Corrected:* Discord already gets a copy
of every reminder (`scheduler.py:234-237`), so it's the desk that keeps no trace.
*See also* "Found along the way": with Discord skipped there are no reminders at
all. *Support:* Horvitz (time services to attention, keep a working memory);
Windows pairs short banners with Notification Center.

**R33 ✔ Keep the pictures he conjures** (M, medium). You watch him conjure, and
the bubble says it can't show the picture (`BubbleView.ts:59-60`). The image is
counted and thrown away (`state.ts:219`). Have the shell save `done.images` to a
*Mister Fritz* folder under Pictures. His note says where, and his menu offers
*Open his last picture*. Show thumbnails in R3 later.

**R15 ✔ Cheap ways to stop him** (S, medium). Only a new question or a
push-to-talk press stops a turn or his voice. There's no Stop item
(`tray.rs:240-271`), and the bubble can't be dismissed. While he's busy or a
bubble stands, add *Never mind* to his menu and the tray (cancel, stop speech,
fade the bubble). Esc in an empty prompt does the same. Rename *Mute push-to-talk*
to *Microphone off*: the current label is accurate, but people often misread what
"mute" silences. *Support:* HAX G8 (efficient dismissal); Horvitz (efficient
termination); smart-speaker research on what "mute" means to people.

### B. A first launch with no surprises or dead ends

**R1 ✔ Say the study replaces the wallpaper, and offer to keep theirs** (S,
high). The scene paints an opaque backdrop over every monitor
(`desktop/src/wallpaper/backdrop.ts:70-81`, `main.ts:57`). The wizard never
mentions it, and the only switch is in Appearance (`Appearance.tsx:121-131`).
Add one row to the wizard's look or ready step: "His study now sits behind your
icons, in place of your wallpaper." with *[Keep his study]* and *[Keep my
wallpaper]*. Say it in the release notes too. Later, perhaps a "cards over my own
wallpaper" mode. *Decision:* PR 12 has the scene on by default. Announcing it
keeps that default.

**R6 ✔ Place the default cards clear of the desktop icons** (M, high). Clock,
weather and desk default to x = 3%, the icon column
(`desktop/src/wallpaper/widgets/layout.ts:45-51`). Icons draw above the scene
(`widgets.css:1-4`). Seen on your screen: icon labels over the clock and weather
cards. Offset the defaults by the icon spacing
(`SPI_ICONHORIZONTALSPACING` × about 1.5), re-run the "clear of Fritz and his
circle" tests, and draw a faint "icons usually here" band in the Layout copy.
Later, read the icon rectangles once and offer *Move cards clear of my icons*.

**R7 ◐ Teach the ways in on the desktop itself, once each** (M, high). A lone
click on him is swallowed (`hook.rs:565-584`). His menu shows no keys
(`tray.rs:240-271`). The ready step names only the prompt key
(`firstRun.ts:96-102`). The prompt never shows Shift+Enter or ↑
(`prompt/keys.ts:8-11`). Show the bound key beside each menu item. Add silent,
one-time note bubbles, each tied to something the person does: on the first
lone click, "Double-click me, or press Ctrl+Alt+F, to ask me something;
right-click for my menu"; on the first Hide, how to bring him back. List all
three ways in on the ready step. With the field empty, put "Enter asks ·
Shift+Enter new line · ↑ last question" on the prompt's meta line. Echo a typed
question as spoken ones already are. *Corrected:* no note may fire on its own
(for example when a reply fades), to keep to "no unprompted speech".
*Decisions:* PR 5's "a single click does nothing" stays (the hint is once
only). *Support:* NN/g (teach in context, not up front); Apple's
generative-AI guidance (example prompts).

**R26 ✔ Check the Ctrl+Alt defaults against the keyboard layout** (M, medium).
Ctrl+Alt+A/F/H/V are AltGr chords on many layouts. Once Fritz holds them, Polish
ą or Czech @ can't be typed in any app, and nothing says why
(`hotkeys.rs:24-30`, defaults in its tests). In the keys step and Settings ›
Hotkeys, test each chord against the active layout (`ToUnicodeEx`). If it types a
character, say so on its row and offer Win+Alt, Ctrl+Alt+Shift or F13-F24
instead. This fits the recorded rule that such a chord is the owner's call
(`plans/14-desktop-companion-build.md:709`): detect it, don't refuse it.
*Support:* Raymond Chen on why Ctrl+Alt shouldn't be a shortcut modifier;
PowerToys' conflict detection; 1Password's Ctrl+Shift+Space default.

**R18 ✔ Double-click opens the box under the pointer** (S, medium). After a
double-click Windows keeps the keyboard, so the box asks for a click. But it
opens centred above his window, so the mouse has to travel up to it. When a
double-click opens it, put the field under the pointer (clamped to the work
area), and make the waiting line "Click once to type, or press Ctrl+Alt+F.
Anywhere else closes it." *Decision:* PR 5's waiting prompt is kept; only its
place and wording change.

**R11 ✔ A first-run "His look" step with something to choose** (M, medium).
*Choose his look* shows only a status line, *Open* and *Load*
(`Wizard.tsx:299-303`). Put Theme, Mood and Accent there (they apply at once),
with a small turntable preview, R1's study choice, and *Use a VRM of yours…*
through a file dialog (bring.rs already has the Windows dialog). *Decision:* the
build plan's "no file picker" departure (`plans/14-desktop-companion-build.md:718`)
was made for lack of a dialog, and that reason is gone.

**R22 ✔ A first run you can leave, come back to and move around in** (M,
medium). *Skip setup* is unconfirmed and forgets the resume point
(`App.tsx:203-216`). The rail can't be clicked, and the ready step says
"step 2 does that" with no way there except Back, Back, Back. Rename Skip to
*Finish later* (keeping the place), show *Continue setup* at the top of Settings
until setup is done, and confirm a true skip once. Make reached steps clickable,
add ", done" for screen readers, and turn the "step N" lines into links.
*Decision:* revisits plan 19 I5's "a skipped first run is forgotten"
(`plans/19-one-installer.md:175`).

### C. He shows his state, and says why

**R4 ✔ Show his brain's state wherever he's reached** (M, high). The tray
tooltip is fixed at "Mister Fritz", and nothing calls `set_tooltip` or
`set_icon` (`tray.rs:280`). He looks the same offline. The prompt shows red
"Can't reach his brain" even while the desk's own brain is only starting
(`prompt/view.ts:61-72`), though Settings already knows "starting"
(`control/view.ts:246-267`). The "LOCAL · NO ACCOUNT" mark shows even with the
brain on another PC (`App.tsx:493-498`). Make the tooltip "Mister Fritz: " plus
the connection title (and "microphone off" or "update ready"), with an overlay
icon for "can't reach". After about 10 s offline, put a still "away" sigil over
him. While offline, start his menu with a disabled status line, then
*Reconnect* and *Settings › Brain…*. Give the prompt the host state, so it says
"His brain is starting…" in amber. Show the LOCAL mark only when it's true.
*Support:* Windows notification-area guidance ("Program name - status" tooltips,
overlay icons for error and offline); PAIR (say what failed, give one next step).
*Decision:* the LOCAL pillar (`plans/14-desktop-companion.md:173`) was justified
as "a true claim", so showing it only when true keeps that reasoning.

**R17 ◐ Refusals and waits say something** (S, medium). A refused hotkey or
menu action (while arranging, while hidden, page not ready) only reaches the
log (`prompt.rs:1-17`), though `overlay_machine.rs:66-73` already has the words.
Thinking is a still "…" until the first token (`BubbleView.ts:45`). Show refusals
as a note in his voice ("I'm being arranged. Esc sets me down."), except over
fullscreen and the lock screen. After 2-3 s with no token, let the thinking line
count ("Considering… 7 s", updated at most once a second by the paced loop).
*Corrected:* the prompt already warns that a hidden Fritz's answer waits
(`prompt/view.ts:22-23`); build on that with *Show him for this answer*.
*Support:* NN/g's 1 s and 10 s limits; Apple (specific progress over
"Processing…").

**R25 ✔ Study cards explain themselves: stale, missing, failed** (M, medium).
When the link drops, every card dims to 55%, the clock included, though it still
keeps time (`feed.ts:75-79`, `widgets.css:31-33`). Nothing says how old a card is
or why. Never dim the clock. Give a stale card an "as of 10:20" line. When the
brain is away, say so once, on one card. Show staleness with words, not opacity.
Raise small card text to `--text-mid` at 12 px. In Layout, list each card's state
("Agenda, Inbox: need Google"). Reword the desk's empty state: "Nothing asked of
him here yet. Press Ctrl+Alt+F." *Decision:* PR 13's quiet cards stay still;
this adds only still words. *Support:* NN/g on empty states.

**R5 ◐ The weather card names its town** (S, high). The card head says just
"Weather" (`Widgets.tsx:88-110`). *Corrected:* installer users already get no
weather until they choose a town (plan 19 I5, `brain_host.rs:323`). Only a
terminal install still falls back to Murfreesboro (`fritz_utils.py:570-575`).
Send the place name (`WEATHER_PLACE` exists) and show "Weather · <town>" with "as
of hh:mm". Treat the old default as "no town" for own-brain installs too. Fix
the tour's "the weather where you are" caption to name the town.

**R28 ✔ Make his note-laying visit land on the card** (M, medium). The ring
flares where Fritz lands, not on the card (`wallpaper/portal.ts`). The new note
is the smallest text on the desk card. When a window covers the card (most of
the time), he snaps in place and says nothing. Ring the card itself after he lays
the note (the tour's spotlight already does this; keep it on `repaint.ts`'s patch
path, within M8's GPU bound). Label the note "New note · 10:20" and put it first,
at body size. When he can't go, add "I've left it on my desk card, behind your
windows."
*As built (2026-12-22):* the ring opens round the card as his hand comes down
on it, 1.35 s into the clip, by the same path as the tour's; the one where he
lands stays. The note is first, 14 px over the card's 12.5, *New note* for its
first hour; the exchange under it loses a line of the question and one of the
answer, so the card is no taller (229 px at most, not 236). When he doesn't
go, whatever the reason but *Quiet*, his page asks the shell once the note has
shown for 0.3 s: the card is ringed where it is (not in a still scene, with no
motion), or, if a window is over it, his bubble's note says so. It reads "I've
left a note on my desk card, behind your windows": his answer above it may be
about something else, so "it" wouldn't say what.

**R30 ✔ The tour says why it stopped, and offers to carry on** (M, medium).
Any interruption ends the tour, and only the avatar hears why
(`tour_host.rs:452-455`). When Settings comes back after a stop, offer "The tour
stopped for a reminder. Carry on from The study?". Pass the real reason to the
panel when a step can't run ("Your windows cover his cards: Win+D, then Back").
Add a still-able progress line, a "Paused" tag, key hints on the buttons, and
clickable dots. Give Moods a caption. Shorten Up close (24 s of silence).
*Decision:* plan 20's "the person's business ends the tour at once" holds: the
offer comes after.
*As built, first half (2026-12-22):* the offer. The shell keeps the step the tour
was on and why it stopped, and tells Settings before it is brought back; *Give a
tour*'s row says both, its button becomes *Carry on* (the same button, so the
focus it comes back with is on it, and the reason is read out with it), and
*Start again* is beside it. It goes when a tour is next given, and isn't kept
once he quits. There is none after the last step, nor from the first, which only
says why. Settings isn't opened for it, nor scrolled to it. A tour can now begin
in the middle, so the study looks which cards are on show only once Settings is
out of the way, the hop waits until he has come into view, and one given while he
is being hidden after the last has him back for it.
*As built, second half (2026-12-22):* the panel. The shell gives a reason with
each refusal (a window in front, the study off, no card sent by his brain yet, he
off the main screen, no room beside the card, anything else; his page adds a model
that can't vanish), and `tour.json` has a caption for each. A button plays the step again, *Try again*,
rather than the panel sending you to Back: only where a window is in the way or it
is soon over, as the rest take Settings or Arrange, and the step then waits 6
seconds longer. The panel stays up under Win+D, as topmost windows do (by
Microsoft's account of it; not yet tried). The progress line runs along the
panel's top edge, on a timer of the panel's own from the length his page gives the
step: held while paused, not drawn with no motion. *Paused* is beside the count and
told to screen readers, each button has its key on it, and each dot is a 24 px
button that goes to its step, left out of Tab's way as the arrows go step by step.
Up close is 15 seconds, not 24: any less and the tour would be under the two
minutes it is said to take.

**R31 ✔ Updates: notes in the app, a real progress bar, "when I quit"** (M,
medium). *What's new* opens the browser, progress is a sentence with no Cancel,
and once the download is fetched he quits as soon as he stops speaking, which can
cut off a Discord answer on a hosted brain (`updates.rs:9-12`). Add a short
`notes` field to `update.json` and show it under *Update*. Show "Now 0.9.0: …"
once after an update. Add a real progress bar with Cancel, *Restart now / When I
quit*, and plain failure lines. Flag a found update in the tooltip (R4), never in
a window that steals focus. *Support:* Sparkle's gentle reminders for background
apps; HAX G18 (tell users about changes).

*As built (23 December 2026):* the news is one file, `desktop/src/shared/whats-new.json`:
the version and one to five short lines. His pages have it in them, and the
installer's workflow puts it in `update.json` as `new`. Copies already out there
refuse an `update.json` of more than 4,096 bytes and ignore what they don't know,
so a test holds the file to three quarters of that, and to the version being built.
About shows the newer version's news under its row, open, or this one's, closed.
Fetching and putting in are two steps now: *Update to …* fetches and checks it
with a progress bar and *Cancel*, and he carries on. Then *Restart now*, or as he is
quit from his menu, whose last item says *Quit, and update to …*; that is a switch in
About, *Put it in when you quit*, on by default, instead of a choice to make each
time. He stays closed after that one. Never as Windows shuts down, which would
end the installer half way. A stopped download is dropped whole; a finished one is
kept with its `update.json` beside it, and known again when he is next started,
without asking GitHub. A stalled connection takes up to a minute to notice
*Cancel*, and the row says *Stopping…*. Failures come in plain words, with the
technical ones in his log. "Now X" is one line in his bubble half a minute after
the new version's first start, by R7's way of telling a thing once: it waits while he is
busy, hidden or quiet, and somebody who has only just installed him isn't told. The
tooltip already said there is one (R4). Left out: going on with a stopped download
from where it was, and *skip this version*.

### D. Settings you can find your way through, and that can't bite

**R10 ◐ A navigation rail, plain-name headings and deep links** (M, high).
About ten sections and 60-70 rows run 8-9 window-heights in one scroller
(`App.tsx:533-664`). The plain names are 9.5 px eyebrows, the readable headings
are butler phrases, and there's no h1. Discord, time zone, Start with Windows and
Updates have no anchor (`lib.rs:1346-1347`). Opening a section scrolls without
moving focus (`App.tsx:318-321`). Add a left rail listing sections by plain name
in groups (Him / His brain / The desk / Connections / The app). It follows the
scroll (aria-current), and a click scrolls to the section and focuses its
heading. Keep the single page. Make the plain name the h2 and the butler line
its subtitle. Add sub-anchors (`brain-discord`, `brain-you`, `fritz-autostart`,
`about-updates`). Turn "Settings › X" mentions into links. Move Updates up,
and fold the credits into a *Credits and licences* disclosure. Ctrl+F over row
titles is optional. *Corrected:* the 680 px column is centred, so the spare
width is about 110 px a side (80 px at the minimum width). Left-align the column
or widen the window to about 1000 px, and collapse the rail to icons below about
900 px. *Support:* Microsoft NavigationView (a left pane for 5-10 categories,
compact between 641 and 1007 px); Windows settings guidance (one column, top to
bottom); PowerToys' settings home and Ctrl+F search. *Decision:* the
single-page, 680 px Settings (`plans/14-desktop-companion-build.md:814`) keeps its
shape, with a rail added. Moving the butler phrases from heading to subtitle is
your call (see the questions).

**R8 ✔ Confirm the switches that take him offline or forget a key** (S,
high). *Where his brain runs* is a radio group, so an arrow key applies it. It
stops the hosted brain (and his Discord bot) and pauses model downloads
(`Brain.tsx:65-71`, `App.tsx:399-419`). *Forget it* (Discord) and *Forget* (GW2)
act on one click (`Discord.tsx:340-368`, `Gw2.tsx:190-197`). A forgotten bot
needs its token reset in Discord's portal. Make the brain-host choice a selection
that shows an inline confirm ("His brain here stops and his downloads pause. What
he knows stays. [Keep it] [Switch]"). Reuse Discord's own inline "Are you…?"
pattern (`Discord.tsx:259-281`) for both Forgets, and move them away from *Use
another*.

**R9 ◐ Stop restarting his brain on every change in "What he knows of you"**
(S, high). Each time-zone or units change queues a brain restart
(`You.tsx:116-122`, `setupStore.ts:180-189`), which drops his Discord bot too.
Arrowing through a closed select fires a change for each zone passed.
*Corrected:* restarts asked while he is stopping are already folded into one
(`brain_host.rs:147-185`), but one landing while he is starting still restarts
again. Commit the zone on blur, Enter or after 1.5 s idle, keep only the newest
queued choice per setting, and show "Restarting his brain… / He's back" beside
these rows, as the wizard already does.

**R21 ✔ An Advanced fold for developer rows, in plain words above it** (M,
medium). Installer users meet "Spike 0" (`App.tsx:633-644`), hook timings in ms,
`COMPANION_TOKEN` (`Brain.tsx:242`), `GW2_ENABLED`, `avatar.vrmPath`,
"espeak-ng and ONNX Runtime", "the names in the README", and the rigging poses.
The wizard's brain intro names `COMPANION_TOKEN` and `.env` (`Wizard.tsx:43-52`),
against plan 19's "users never see a .env" (`plans/19-one-installer.md:11`). Give
each section a remembered *Advanced* disclosure, collapsed by default, holding
the foreground log, hook stats, rigging poses, settings file and env-var names.
Rewrite the main lines in plain words ("his brain's access code", "his voice
files"). His animations and the turntable stay in view. *Support:* Windows
settings guidance (fold less-used settings into one level of expander); NN/g
on progressive disclosure. *Decision:* the turntable and poses were your idea
(plan 18), so folding only the poses needs your say.

**R29 ✔ Split the hosted Brain section; one place for Guild Wars 2** (M,
medium). With the hosted brain, Brain holds models, Discord, personal settings,
documents, panel, `.env` and Bring over, all above *Where he is*
(`HisSetup.tsx:57-119`). GW2 is split between a toggle in You and a key in its own
section, each pointing at the other. Make Brain, Discord, About you (with GW2
folded in once it's on) and Documents & data their own sections. Put *Where he
is* first, and hide the GW2 key section from non-players. *Decision:* revisits
plan 19's "Settings › Brain holds the hosted brain's rows" and G8's own GW2
section.

**R23 ✔ Errors on the row that failed; disabled controls say why** (M,
medium). Failures land in a bottom banner as "Couldn't change that: …", far from
the control, and the next click clears them (`App.tsx:232-241, 668-672`). The
informational "tour late" message shows in danger red. Disabled buttons (GW2
*Register*, *Arrange…*, *His panel*) give no reason, and `.btn:disabled` sets
`pointer-events: none` (`components.css:127-130`), so they can't even be
hovered. Send each failure to its Row (Row already has an `alert` prop) and name
the action. Keep the banner for window-level problems, with a dismiss button and
an info tone. Use `aria-disabled` with the reason in the row text. Tie each
control to its row title, so Narrator reads "Open, Fritz's logs". *Support:*
Windows settings guidance (say why a control is disabled); WCAG 4.1.3.

**R32 ◐ A full Voice section, and gentler push-to-talk** (M, medium). Voice has
only download rows (`Voice.tsx:62-75`), though settings hold the input device,
voice and mute. Push-to-talk stops silently at 30 s and can't be cancelled. Build
the rows the build plan already planned (§4.8, `plans/14-desktop-companion-build.md:814`):
Microphone and Voice selects with *Hear him*, a *Microphone off* toggle that
mirrors the tray, and a level meter. From 25 s, show the seconds left. When a
clip is full, say so ("That's as much as I can take in at once."). Warn when the
input is too quiet, and let Esc while holding throw the clip away.
*Corrected:* the input device and voice are already wired in the shell, so those
are UI only. A Speaker select needs new output plumbing. A *Read typed answers
aloud* toggle, off by default, keeps PR 9's default.

*As built (2026-12-23), the first half:* the Voice section. *How he sounds*
(his seven voices, *Hear him* and *Stop*) and *Read typed answers aloud* are
there once his voice is; *Your microphone* (Windows' own choice, then each
one connected, and the one saved though it isn't) and *Microphone off*
always. *Try it* is a microphone opening of its own, apart from
push-to-talk's: ten seconds at most, no brain needed, nothing kept, and over
as soon as push-to-talk is pressed or muted, Settings goes (closed, or for a
tour) or he quits. It says how well he heard by the loudest 50 ms: well from
-40 dBFS, hardly from -66, and nothing under that. Reading typed answers
aloud is asked of the brain on each `say` (`speak`), so the brain needs
updating with the desk; quiet leaves it out, and his bow tie doesn't beat
for an answer he is to say. No Speaker select: it needs output plumbing, and
Windows' volume mixer sends one app elsewhere already. The second half is
push-to-talk itself: the seconds left, a full clip said, too quiet a one
warned of, and Esc.

*As built (2026-12-23), the second half:* gentler push-to-talk. His page
counts and warns by the levels it already gets (`hearing.ts`), by the same
limits as *Try it*: too quiet is said after three seconds, and again after
the clip only if the brain heard nothing in it either, as that may still
hear what the meter says is faint (its `stt_failed` now says `silent`, so
that a transcriber that failed isn't laid to the microphone). Esc is a
hotkey of Windows' from the press until he stops listening and it is up
again, or a finger left on it would repeat it into the app in front. It has
push-to-talk's own modifiers, since those are down and Windows gives a chord
only on exactly its modifiers; so with Ctrl or Alt let go of but V still
down, Esc is the front app's, as are the repeats of one held on after them.
It is worked out anew, one at a time, as he
begins to listen, stops, and as Esc comes up, by how things are then, so no
order of quick presses leaves Esc taken. The bubble says *Esc throws this
away* from five seconds on, not at once, as most questions are over by then;
that he hardly hears comes first. None of it is told to a screen reader until he has stopped
listening.

### E. A courteous, private guest

**R12 ✔ Per-card show and hide, privacy options, and a true inbox caption**
(M, high). The cards are all or nothing (`Appearance.tsx:122`). The inbox shows
the three newest unread subjects and the desk card your last exchange, both
visible to anyone glancing at the desktop or watching a screen share. The tour
says the inbox card shows "never the mail itself" (`desktop/src/shared/tour.json:72`),
which is untrue (`Widgets.tsx:212`). **Fix the caption now.** Then add a
show/hide checkbox per card in Layout, *Subjects / Count only* for the inbox,
*Titles / Times only* for the agenda, and *Show his last exchange* for the desk.
Draw chips for cards that won't show dashed, with the reason ("needs Google").
*Support:* calm technology (show the minimum needed); Recall's redesign (visible
control over what is shown); Rainmeter's per-widget settings.
_The caption was built with the rest; the switches and the choices on 27
December 2026 (plan 28, F9)._

**R16 ✔ A Quiet mode that also honours Windows' busy signals and screen
shares** (M, medium). The busy check counts only Direct3D fullscreen and
presentation mode (`windows_ext.rs:475-484`). Add *Quiet for an hour* and *Quiet
until I say* to the tray and his menu. While quiet, reminders wait, habits and
hops pause, and a still "zZ" sigil and the tooltip say why; answers you ask for
still show. Treat `QUNS_BUSY`, `QUNS_QUIET_TIME` and an active Focus session as
busy. Note that `SHQueryUserNotificationState` doesn't report Windows 11's Do Not
Disturb, so use `FocusSessionManager` (when `IsSupported`) for Focus. An optional
*Keep him out of screen shares and recordings* (`WDA_EXCLUDEFROMCAPTURE`), off by
default so OBS still sees him. *Support:* interruption research (Adamczyk &
Bailey); HAX G17 (global controls); WCAG 2.2.2.

### F. AA in every configuration, not just dark, brand and a mouse

**R19 ✔ Focus rings that show, including in Windows contrast themes** (S,
medium). Buttons swap the outline for a violet glow at 1.4-1.65:1
(`components.css:63-94`). In a contrast theme, forced colours strip box-shadows
and gradients, so button focus, the Toggle's on state and the Segmented
selection all vanish. The wizard's checkbox ring points at `var(--accent)`,
which is defined nowhere (`control.css:720`). In a Fritz-owned override
stylesheet, give every control `outline: 2px solid var(--text-hi)` with an
offset (outlines survive forced colours), add an `@media (forced-colors: active)`
block for the toggle and segment states, and add a lint for undefined `var(--x)`.
The lifted Divora files stay unchanged. *Support:* CSS Color Adjust (forced
colours drop shadows and gradients); Windows contrast-theme guidance; WCAG 2.4.7.

**R24 ✔ Readable small text and visible control edges** (S, medium). The words
that orient you are the hardest to read: eyebrows at 9.5 px `--text-lo`
(3.4-3.8:1), the titlebar's LOCAL mark at 10.5 px `--text-dim` (2.0-3.0:1).
Descriptions run about 95-100 characters a line. The parchment grain sits above
all text (z-index 100). Fields, off toggles and the selected segment stand out
at only 1.2-1.4:1. Keep `--text-lo` and `--text-dim` for decoration, enforced by
a test. Set eyebrows at 11 px `--text-mid`, cap descriptions at about 65
characters, draw the grain beneath panels, and give controls edges of at least
3:1. *Support:* Windows typography (12 px Regular minimum); WCAG non-text
contrast. *Decision:* plan 14 already says "nothing under ~11 px"
(`plans/14-desktop-companion.md:170`), and the build plan put the LOCAL mark at
11 px `--text-mid`.

**R20 ✔ Contrast that holds in every accent and on the light theme** (M,
medium). White on the Ember gradient is 2.0-3.4:1 and on Abyssal 1.75-4.0:1, which
hits every primary button, including Continue and Summon. The accent drops to
1.6-1.9:1 on light surfaces. The light theme keeps the dark semantic colours, so
the error banner is 2.2-2.4:1 and the listening meter 1.3:1. The tests have no
accent axis (`testContrast.ts:42-51`). Add a Fritz-owned token layer
(`--on-accent` per accent, a theme-aware `--accent-ink`, light-theme semantic
inks), and add the accent axis to the tests. This restores decision 34's "AA
binds every configuration".
*As built (2026-12-22):* `src/shared/inks.css`, on every page after the lifted
tokens. White on the house accent fell short too (4.45:1, 4.1:1 under the
pointer), so its fill has a deeper middle and a filled button is no longer
brightened. The raw accent stays where it only decorates (his rim light, the
study's circle, the prompt's rule).

**R34 ✔ Screen readers hear his replies; text can be made larger** (L,
medium). A Narrator user who types a question hears nothing back: the avatar
page has no accessible text, and typed answers are never spoken. Type is fixed px
down to 9.5 px, zoom keys are off, and the prompt (640×120) and tour panel are
fixed-size. Announce finished replies and reminders once, never per token:
through R3's log when it's open, otherwise with a UIA Notification event raised
from Rust on his window (no focus needed). Don't use a hidden live region in the
never-focused page, since Microsoft warns that the stale text stays findable.
Add *Text size* (100/115/130%) across every window, size the prompt and tour from
their content, and test at Windows' 225% text size. *Support:* Microsoft's UIA
Notification event guidance; WCAG 4.1.3; WebView2 text scaling.
*As built (2026-12-22), the first half, screen readers:* not with a UIA
Notification event. NVDA drops those from an app that isn't in front, and his
never is. It does take a live region changing on a window that stays on top, so
his window is given the words as its accessible name, marked a polite live
region, and says it changed (announce.rs), as Microsoft shows for Win32; ten
seconds later they are taken off it, so nothing stale is left to find. The words
have to be set by the thread his window is of, which another program fetches
them from. What he says aloud isn't told as well. Not yet heard with Narrator or
NVDA themselves.
*As built (2026-12-22), the second half, Text size:* `theme.textSize`, in
Settings › Appearance. The four flat windows are zoomed (text_size.rs), which in
WebView2 is one window's own and lasts through a reload; his bubble and the
study's cards scale their own text, since their pages draw to the window's size.
The prompt and the tour are sized by the text's scale rather than measured, so
what fits at 100% fits at any size. Windows' own Text size is in every page's
pixels already: the shell now counts it, for those two windows and for the
cards' places, which it refused at anything but 100%. At 225% Settings and the
first run had rows running off the side, now wrapped, and his bubble showed the
last 50 letters of an answer, now over twice that. Seen as pages at the sizes
225% leaves them, not with Windows' own setting changed.

### G. Finish and polish

**R27 ◐ Layout editor: see the real result, undo, snap** (M, medium). You edit
a schematic while Settings covers the real scene. There's no undo, and *Put
back* resets one card. Add *Peek* (hide Settings while held, reusing the tour's
hide and restore). Draw his window, his circle and each card's real text in the
copy. Add Ctrl+Z, *Put all back* and *Back to how they were*, snapping to edges
(Alt bypasses), outlined overlaps, and *Move his cards…* in the tray.
*Corrected:* drag and sliders already move in 0.1% steps; only the arrow keys
step 1%, so add Alt+arrow for fine steps.
*As built (2026-12-22), the first half, the editor's own:* *Undo* (and Ctrl+Z
with the focus in Layout), *Back to how they were* and *Put all back*, each
undone as one; a dragged card put on the screen's edges, the icons' band and
the other cards' edges, or a gap beside one, with the line shown and Alt to
pass it; overlapping cards with a broken edge and named under the copy, but for
one the brain doesn't feed; Alt with the arrow keys for a tenth of a percent,
on the chips and the sliders. There is no redo.
*As built (2026-12-22), the second half:* the copy draws the cards by the
study's own code, with their words, while the scene is on, and is up to 400 px
high for it, not 300; a card whose title would be under 5.5 px there keeps its
named chip. His window and his circle's ring are drawn where they are, and aren't counted as
overlaps, as he stands in front of the cards and hops to them. *Peek* cloaks
Settings rather than hiding it as the tour does, so the keyboard, the taskbar
and the order of the windows stay as they were; it lasts while the mouse
button, Space or Enter is held, two seconds at least and thirty at most (two once a
finger or a pen lifts, which Windows doesn't say is held), and ends if Settings is asked for. *Move his cards…* is on the tray's menu and his,
after *Arrange*. To draw them, Settings may ask the shell for the cards' words
(`widgets_now`), which only the study scene could.

**R35 ✔ Polish** (S, low). Model choice *Both* reads as Gemma plus gpt-oss but
means gpt-oss plus llama3.2 (`setupView.ts:28-33`). Secret fields can't be
checked, and the brain token saves on blur. The theme has no *Use system
setting*. No `color-scheme` is set, so native controls render light in dark
windows. The bubble mixes his first person with app voice and hard-codes "sir"
(`BubbleView.ts:52`, `state.ts:124-125`). Arrange mode gives no hint. The hotkey
capture pulses its own instructions down to 30% opacity. Label the models
plainly. Add a show/hide eye for unsaved secrets, and save on Connect or Enter.
Add *Use system setting*, declare `color-scheme` and `accent-color`, and keep
everything in his bubble first person. Show a still hint card in Arrange mode
("Drag to move · corner to resize · Esc to set him down"). In the hotkey capture,
pulse only the border.

*As built (2026-12-23):* the model labels, Settings' and the tour's
`color-scheme` came with U1, the hotkey capture's still words with R20. The
rest: *Same as Windows* (`theme.theme` is `system`) in Settings, the first run
and the tray, not the default. Each page asks `prefers-color-scheme`, which
the shell's window library hands WebView2 from Windows and keeps up to date,
so nothing of the shell's tells them; the shell asks Windows itself only for
the colour it paints behind the study before its page is there. The secrets'
eye is one field (`Secret.tsx`) in the four places; the access code is saved
by Connect or Enter, and by leaving the first run's step, since its field goes
with it. The prompt's and *What he said*'s scrollbars follow the theme, on
their panels and not the page, which is transparent. In his bubble the lines
that spoke of him are his; a release's note, which is the changelog's, is
quoted. "Sir" stays: it is his manner, and the brain says it as well, so a way
to be called something else would be the brain's to learn. Arrange's card is
still, in the page, and never in the pointer's way. Not tried: Windows
switched between light and dark for real, and the card on him.

## Found along the way

Not in the 35, but worth knowing:

- **Desk-only Fritz has no reminders at all.** With Discord skipped, the brain
  runs `main_local.py`, where the scheduler is built but never started
  (`main_local.py:22-26, 233-235`, plan 14 Q8). The schedule tools are only offered
  with a Discord channel (`mister_fritz.py:1383`). Plan 19 says so
  (`plans/19-one-installer.md:105`), but the person skipping Discord isn't told,
  and the tour promises "Shall I remind you of something? I'm never late."
  (`tour.json:59-60`). Either say it at the Discord step and in the tour, or let
  the desk-only brain run the scheduler with the desk as its only sink.
  *As built (2026-12-22):* the second, and reminders are set at the desk itself,
  on any brain: words he writes as he sets them, kept until a desk says
  it has shown them (one may hold them for hours, and be closed with them).
- **The tray icon starts hidden.** Windows 11 puts every new tray icon behind
  the ^ overflow (seen on your machine: the bow tie among a dozen others). Once
  the first run closes, the only doors to Settings are that hidden icon and a
  right-click on him. The ready step could say where the icon is and how to pin
  it (Settings › Personalisation › Taskbar › Other system tray icons).
- **No single-instance guard.** I found none in `src-tauri` (no
  single-instance plugin, no named mutex). Launching Mister Fritz again from the
  Start menu likely starts a second copy (a second body, hotkeys refused)
  rather than opening Settings, which is what people expect of a tray app
  (Discord, Steam, PowerToys). Worth checking, then making a second launch open
  Settings.
- **Opening a section from the tray moves the scroll, not the focus**
  (`App.tsx:318-321`). Keyboard and Narrator users land far from what they
  asked for. R10 should cover deep links as well as rail clicks.
- **Push-to-talk opens the microphone while he is parked under a fullscreen
  app**, with nothing on screen but Windows' own mic indicator
  (`lib.rs:403-410`).

## Questions only you can answer

Each has a default I'd take if you'd rather not decide now.

1. **Study scene for new installs:** keep it on and announce it (R1), ask in the
   wizard, or default it off? *Default: on, announced, with "Keep my wallpaper"
   one click away.*
2. **Where his recent words live:** a separate "What he said" window (R3), or a
   mode where the prompt stays open and streams the reply (revisits PR 4's "Enter
   sends and hides")? Session-only, or kept across restarts? *Default: the
   window, session-only.*
3. **Settings headings:** plain names as the h2 with the butler phrase as
   subtitle, or keep the butler h2s and only make the eyebrows readable?
   *Default: plain names, butler subtitle.*
4. **Hotkey defaults for a public release:** keep Ctrl+Alt and warn on AltGr
   layouts (R26), or move to Win+Alt or Ctrl+Shift? *Default: keep, and warn.*
5. **Moving him:** should press-and-hold drag on his body move him without Arrange
   mode, as every comparable desktop pet does (revisits PR 5)? *Default: no
   change for now.*
6. **The hover hold:** read the cursor over his bubble even with eyes-follow off
   (reverses a privacy choice), or add a keyboard hold instead (R14)?
   *Default: the keyboard hold.*
7. **Reminders when he can't be seen:** an opt-in, silent Windows notification
   (R13)? *Default: offer it, off.*
8. **Hosted-brain rows** out of Settings › Brain into their own sections, and the
   GW2 section hidden for non-players (R29)? *Default: yes to both.*
9. **Rigging poses** behind an Advanced fold, keeping the turntable and
   animations in view (R21)? *Default: yes.*
10. **Inbox card default:** count plus three subjects, or count only (R12)?
    *Default: keep subjects, add the option, fix the caption.*
11. **"Finish later"** keeping the wizard's place, instead of plan 19's
    forgotten skip (R22)? *Default: yes.*
12. **Should Hide also silence his voice** (PR 10 has him speak on while
    parked)? *Default: no change; add Never mind (R15).*

## A suggested order

Small slices, each its own commit or two, in the order I'd ship them:

1. **U1 Quick wins** (about a day, mostly copy and CSS): R2, R1, the tour
   inbox caption (R12) and weather label (R5), R8, R9, R15, R18, R19, R24,
   the model labels and `color-scheme` from R35, and the refusal notes from R17.
2. **U2 His words stay:** R3, then R14's hold setting, R13 and R33.
3. **U3 His state shows:** R4, R25, R16.
4. **U4 Settings you can navigate:** R10 with the "Found along the way" focus
   fix, then R29, R21, R23, R22, R11.
5. **U5 First launch:** R6, R7, R26, the tray-overflow hint and the
   single-instance check, and the desk-only reminders question.
6. **U6 Accessibility:** R20, R34.
7. **U7 Polish:** R27, R28, R30, R31, R32 and the rest of R35. Done
   2026-12-23, and with it all seven.

## Key sources

- Microsoft, *Guidelines for Human-AI Interaction* (HAX):
  https://www.microsoft.com/en-us/research/blog/guidelines-for-human-ai-interaction-design/
- Horvitz, *Principles of Mixed-Initiative User Interfaces* (CHI '99):
  https://www.erichorvitz.com/chi99horvitz.pdf
- Microsoft Agent design guidance (feedback, being non-exclusive, speech output):
  https://learn.microsoft.com/en-us/windows/win32/lwef/provide-appropriate-feedback,
  https://learn.microsoft.com/en-us/windows/win32/lwef/be-non-exclusive
- Calm technology: https://www.johnseelybrown.com/calmtech
- Adamczyk & Bailey, interruption timing (CHI 2004):
  https://hci.rwth-aachen.de/materials/conferences/CHI2004/1p271.pdf
- Windows app settings guidelines:
  https://learn.microsoft.com/en-us/windows/apps/design/app-settings/guidelines-for-app-settings
- NavigationView: https://learn.microsoft.com/en-us/windows/apps/design/controls/navigationview
- Notification area (tooltips, overlay icons):
  https://learn.microsoft.com/en-us/windows/win32/uxguide/winenv-notification
- `QUERY_USER_NOTIFICATION_STATE` and `FocusSessionManager`:
  https://learn.microsoft.com/en-us/windows/win32/api/shellapi/ne-shellapi-query_user_notification_state,
  https://learn.microsoft.com/en-us/uwp/api/windows.ui.shell.focussessionmanager
- Contrast themes and forced colours:
  https://learn.microsoft.com/en-us/windows/apps/design/accessibility/high-contrast-themes,
  https://www.w3.org/TR/css-color-adjust-1/#forced-colors-properties
- UIA Notification event:
  https://learn.microsoft.com/en-us/windows/win32/api/uiautomationcoreapi/nf-uiautomationcoreapi-uiaraisenotificationevent
- WCAG 2.2 Understanding: timing adjustable, pause/stop/hide, status messages,
  focus appearance, reflow: https://www.w3.org/WAI/WCAG22/Understanding/
- Windows typography: https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/typography
- Raymond Chen, Ctrl+Alt as a shortcut modifier:
  https://devblogs.microsoft.com/oldnewthing/20040329-00/?p=40003
- Google conversation design: https://developers.google.com/assistant/conversation-design/scale-your-design
- Google PAIR, errors and failing: https://pair.withgoogle.com/chapter/errors-failing/
- NN/g: wizards, onboarding tutorials, empty states, progressive disclosure,
  response times: https://www.nngroup.com/articles/wizards/,
  https://www.nngroup.com/articles/onboarding-tutorials/,
  https://www.nngroup.com/articles/empty-state-interface-design/,
  https://www.nngroup.com/articles/progressive-disclosure/,
  https://www.nngroup.com/articles/response-times-3-important-limits/
- PowerToys settings search and conflict detection:
  https://devblogs.microsoft.com/commandline/powertoys-0-94-is-here-settings-search-shortcut-conflict-detection-and-more/
- Rainmeter's Manage window: https://docs.rainmeter.net/manual/user-interface/manage/
- Sparkle's gentle update reminders: https://sparkle-project.org/documentation/gentle-reminders/
- Raycast Quick AI: https://manual.raycast.com/ai/quick-ai
