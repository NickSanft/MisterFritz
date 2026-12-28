# 24. The desktop app's visual style: research and recommendations

_2026-12-21, at 0ac2838 (desktop 0.9.0); plan 22's U1.5 and U1.6 came after
it (see [The Fritz layer](#recommendations)). Research only: nothing here is
built yet, and nothing in it overrides [DECISIONS.md](DECISIONS.md),
[plan 22](22-desktop-ux-research.md) or the other plans. Where a
recommendation would revisit an owner decision, it says which one. Paths are
under `desktop/` unless they start with `plans/`._

On 2026-12-21 you asked for deep research on the best way to improve the
desktop app's style once the UI and UX work is in, with DivoraVoice's design
research as the example. This plan is the style layer on top of plan 22. Where
a plan 22 recommendation (R1 to R35) already covers something, it says "builds
on R19" rather than proposing it again. It covers how every window looks: the
control window (Settings, the first run, Layout), the prompt, his bubble, the
tour panel, the study scene and its cards, the tray, and his mark.

## How this was made

- **Three research reports**, written for this plan:
  - **A code audit** of how every window looks today, at 0ac2838, with a
    `path:line` for every claim and contrast figures from the token values.
  - **DivoraVoice's design language**: its design handoff, prototype and
    shipped stylesheet, six screenshots and its git history; what Fritz has
    taken of it, what it should take next, and DivoraVoice's own flaws to
    avoid.
  - **Web research** on Windows 11 style, companion and overlay apps, small
    type in WebView2, colour, motion and power, and icons. Each claim carries
    its source. It marks what it could not confirm **[U]** and its own
    inferences **[I]**, and I kept both markers.
- **My own checks.** I re-opened every cited line at 0ac2838. I recomputed
  every contrast ratio quoted here from `src/divora/tokens.css` with my own
  WCAG 2.x script (rgba colours composited over their surface), for each of
  the six mood and theme pairs and each accent concerned. I sampled the app
  icon's pixels. I checked each Windows, WebView2 and Tauri claim against the
  web report's sources. I read plans 14, 18 and 22 and DECISIONS.md for
  recorded decisions.
- **The result.** 22 recommendations: 15 confirmed as the reports had them
  (✔), 7 corrected (◐, with what changed). I dropped 12 of the reports'
  proposals; they are under
  [Considered and not taken](#considered-and-not-taken) with the reason.
- **Nothing was run.** No app was started and nothing was seen live. Three
  things need one look before they're built: the tour panel's window edge
  (S8), whether the bubble's shadow is cut by its window (S4), and how
  forced colours draw a transparent border (S22).

### Where the reports disagreed

- **Type.** The web report says use Segoe UI Variable for all functional text.
  The DivoraVoice report, and decision 34, keep Space Grotesk. *Kept:* decision
  34 adopted DivoraVoice's three faces so the two apps read as one family, and
  whether the plain family name works in WebView2 is unconfirmed **[U]**.
  Windows' sizes and line heights are taken instead (S16).
- **The title bar.** The web report says prefer Windows' own frame, tinted. The
  DivoraVoice report says finish DivoraVoice's custom bar. *Kept the custom bar
  by default:* it is built, and it carries his mark and his state. It's your
  call (question 2).
- **Corners.** The web report says Windows' 4 px for controls and 8 px for
  floating surfaces. DivoraVoice uses 7, 11 and 16 px. *Kept DivoraVoice's,*
  but one radius per control height in a row (S13). The tour panel takes 8 px
  only because its window's own corner is 8 px (S8).
- **Close's hover.** The DivoraVoice report advised against a red hover, since
  Close only hides the window. *Taken anyway* (S9): DivoraVoice's own Close
  hovers red, and to the person Close does close the window **[I]**.
- **Icons.** The web report says use familiar silhouettes for commands, perhaps
  Fluent System Icons. DivoraVoice and plan 14 say one custom sigil set, no
  stock icons. *Both, in one way:* the sigil set only, with the familiar shapes
  drawn in its hand (S19).
- **The wizard's motion.** The DivoraVoice report has the emblem breathe at
  ambient and rich. *Corrected to rich only* (S15): ambient is the default, and
  motion at the edge of sight pulls the eye while you read (NN/g).

## The short version

The style rests on good foundations. DivoraVoice's tokens are lifted verbatim
and pinned. One sigil hand is shared by the pages and the study circle's
canvas. The bubble is opaque and tested for AA in every mood. Lints keep CSS
motion off every page that never sleeps. The weak points are finish and
identity:

1. **What floats over your desktop doesn't stand off it.** The prompt has no
   shadow, and its edge is 1.05-1.29:1 against a dark app. The bubble's shadow
   is likely cut by its own window. The study cards are 1.00-1.08:1 against
   the scene.
2. **He has no mark, and the accent stops halfway.** The app icon is a red bow
   tie that his model doesn't wear. Under Abyssal and Ember, halos, hover
   borders and tints stay DivoraVoice violet.
3. **The small windows look like another app.** The tour re-makes Settings'
   buttons smaller, without hover, and with an outlined Next, because the
   shared sheet carries transitions those pages may not load.
4. **Rows and headings don't line up.** Fields are 30 px with 7 px corners
   beside 36 px buttons with 11 px corners. There are seven heading styles and
   no line height in Settings.

Most fixes are CSS in the Fritz-owned sheet that plan 22's U1.6 started
(`src/control/fritz.css`, for R19 and R24).
None needs CSS motion on the overlay pages, none focuses him, and
`tokens.css` stays verbatim. Two are your call: a new mark, which replaces the
app icon, and PR 13's faint cards made one step stronger.

### The ten that matter most

| # | Change | Size | Rec |
|---|---|---|---|
| 1 | The accent reaches the halos, hover borders, tints and the circle's threads | S | S2 |
| 2 | One two-tone edge, and a shadow that fits, for the prompt, bubble and muted sign | S | S4 |
| 3 | Study cards that stand off the scene | S | S6 |
| 4 | One static skin for every window, so the tour looks like Settings | M | S12 |
| 5 | Fields and buttons in a row share height and corners; fields show a text cursor | S | S13 |
| 6 | Fritz's own mark, from his face, in the bar, the first run, About, the taskbar and the tray | M | S1 |
| 7 | A finished title bar that says his state in words | S | S9, S10 |
| 8 | Confirm, busy, disabled and notice states you can see | S | S14 |
| 9 | One heading ramp, line heights set, no fake italics | S | S16 |
| 10 | The bubble wears the gradient while he answers, as the prompt does | S | S5 |

## What it looks like today (read from the code)

- **Settings and the first run.** A 900×640 undecorated window
  (`src-tauri/tauri.conf.json:19-23`). Its 44 px bar holds "Mister Fritz" in
  Bricolage, a 9.5 px "SETTINGS" eyebrow (still there during the first run),
  the LOCAL claim, and a typed "–" and "×" for the window buttons
  (`src/control/App.tsx:492-506`). One centred 680 px column on `--bg`. The
  panels, in `--surface-1`, are 1.05-1.12:1 against the page, so a 10-12%
  hairline carries their edge. Fields are 30 px beside 36 px buttons. No line
  height is set. The sliders and the tick box are the browser's own. A confirm
  row, a busy button and a disabled field each look like the plain one. The
  first run has a still 220 px rail with the butler sigil and the name again
  (`src/control/Wizard.tsx:238-240`). Two steps put a whole Settings section,
  heading and all, under the step's own heading.
- **The prompt.** A 640×120 transparent window, always on top, with the window
  shadow off (`tauri.conf.json:29-47`). The panel is the whole window:
  `--surface-1`, a `--line-strong` edge, 16 px corners, no shadow
  (`src/prompt/prompt.css:19-28`). Against a dark app (#1e1e1e) its fill is
  1.11-1.16:1 and its edge 1.05-1.29:1. A 2 px gradient rule shows while he can
  be asked.
- **The bubble.** Opaque `--surface-2`, a `--line-strong` edge, `--shadow-2`
  (0 6px 22px), at most 300 px wide, kept 8 px from his window's edge
  (`src/avatar/bubble.css:17-39`, `src/avatar/bubble.ts:17-19`). Nothing marks
  it as his but a 6 px orb for a tool at work. Thinking is "…"
  (`src/avatar/BubbleView.ts:45`). The heard line is a synthetic italic.
- **The tour panel.** 360×220 and opaque, with Windows' own edge and corners,
  and a square CSS border inside them (`src/tour/panel.css:28`). Its buttons
  are its own: about 28 px tall, weight 400, no hover, Next only outlined in
  the accent, Stop like Back (`panel.css:100-125`). The title is Space Grotesk
  in the browser's h1 bold.
- **The study scene.** The mood's `--bg` with one soft light drifting over 260
  and 370 s, a faint ring with sigil nodes, and grain baked once from a seed.
  The cards are 70% `--surface-1` (`src/wallpaper/widgets/widgets.css:21-24`):
  1.00-1.08:1 against the scene, a 10% hairline, no shadow. The clock card has
  no head.
- **The tray and the icon.** The tray shows the app icon
  (`src-tauri/src/tray.rs:317-318`): a white mask over a red (#96162c) bow tie
  on a #1d1d26 plate, which is 1.03:1 against a dark taskbar (#202020,
  approximate). His menu and the tray menu are Windows' own.
- **Everywhere.** The defaults are dark, ink, Brand accent, ambient motion and
  grain on (`src-tauri/src/settings.rs:220-231`). Under any accent but Brand,
  the halos, hover borders, focus glows and tints stay violet.

## What to keep

None of the changes below should lose these.

- **The token system as lifted**, pinned and checked against DivoraVoice
  (`scripts/sync-divora-tokens.mjs`). Changes go in a Fritz layer over it, as
  R19 and R20 already plan.
- **One sigil hand**, shared by the pages and the study circle, whose canvas
  nodes are drawn in the set's hand (`src/wallpaper/circle.ts:345-380`).
- **One `Row` and `Section`** for Settings and the first run
  (`src/control/layout.tsx`), so the two can't drift.
- **The opaque bubble**, tested for AA in every mood and theme, its paced
  materialise, and its rest with no transform or filter
  (`BubbleView.ts:248-249`), which keeps its text as sharp as a transparent
  window allows.
- **The prompt's restraint**: one field, one status line, and the gradient rule
  as "he can be asked".
- **The forced-colours blocks** the prompt, the tour and the Layout chips
  already have, and the monochrome download bar (`src/control/control.css:489-507`).
- **The scene's discipline**: token colours, 10 fps or one still frame, and
  grain made once from a fixed seed (`src/wallpaper/grain.ts`), which is what
  the web research recommends for texture.
- **Decision 34's three faces**, self-hosted.
- **Calm, text-only loading lines** ("Looking…").
- **Windows' own menus** for the tray and his menu: text first, as Fluent's
  "native for most, signature for some" asks.
- **The motion rules**: one `effectiveMotion()` that honours Windows, and the
  lints.

## Recommendations

Each has a size (S under a day, M a few days, L a week or more) and a risk,
the evidence in the code, the change, its outside support, and any decision it
touches. ✔ means confirmed as the reports had it. ◐ means corrected, and says
what changed. "The Fritz layer" is the Fritz-owned stylesheet plan 22's
U1.6 started for R19 and R24, after this plan was written:
`src/control/fritz.css`, loaded after the lifted `components.css` in the
control window only (its focus rings, contrast-theme states, control edges,
11 px eyebrows and grain). What here reaches the other pages (S2's halos,
S4's edges, S12's skin) first moves it to a sheet every page loads, after
`tokens.css` (V1). Since the avatar, prompt, tour and wallpaper pages will
load it too, it may then hold no animation or transition (the lints read
it), and nothing in it may set `color-scheme` on a page's root: the avatar,
prompt and wallpaper windows are see-through, so U1.6 sets it on the
control window's root and on the tour's panel only.

### A. Identity and mark

**S1 ◐ Fritz's own mark: his face's core, on the brand gradient** (M, medium).
There is no mark anywhere in the chrome. The title bar is text
(`App.tsx:493`), and the first run uses the butler sigil
(`Wizard.tsx:238-240`). The app and tray icon (`src-tauri/icons/`, used by
`tray.rs:317-318`) is a white mask over a red bow tie on a dark plate. His
model has no bow tie: a purple cravat was "chosen over the suggested wing
collar and bow tie" (`plans/18-fritz-model.md:43-44`). So the icon matches
neither him nor any colour in the app. Plan 14 asked for "the Sigil set and
`DMark` pattern (new mark for Fritz)" (`plans/14-desktop-companion.md:420`),
and it was never made. Plan 18 already has the mark: his face's core is "his
bow tie in a ring", and "it is what shows of his face at desk size"
(`plans/18-fritz-model.md:242`).

- Make an `FMark` SVG component (`src/shared/FMark.tsx`). Its glyph is the
  face's `bow` mark from `model/design/face.json`: a ring of radius 10 in a
  24-unit cell, and a filled tie from (6, 8) and (6, 16) to the centre and on
  to (18, 8) and (18, 16). Drawn from one source, the mark and his face can't
  drift. That data is all rights reserved (`model/design/NOTICE`), so the
  component's header should say the same.
- **Two forms.** The *tile*: the glyph in white on a rounded square (corner 20%
  of its size) filled with the fixed brand gradient, #4F46E5 → #7C5CF6 →
  #DB2777. White on those stops is 6.29, 4.45 and 4.60:1. Like DivoraVoice's
  DMark, it never follows the accent: an identity mark stays fixed. The *disc*:
  the glyph in `--indigo` on `--core-ink`, as on his face, for the first run's
  emblem (S15) and About.
- Use the tile in the title bar at 20 px, in About, and in the tour panel's
  head at 16 px.
- Make the app icons (`src-tauri/icons/`, `tauri.conf.json:78-83`) from the
  tile. Draw the 16 and 20 px versions by hand, ring and tie only, as Windows'
  icon guidance advises for small sizes. Give the tray its own image rather
  than the window icon. The tile's mid-tone gradient stands off both taskbars:
  #4F46E5 is 2.59:1 and #7C5CF6 3.66:1 against #202020, and 5.67 and 4.01:1
  against #f3f3f3, where today's plate is 1.03:1 against #202020 (taskbar
  colours approximate; Windows tints them).
- Draw R4's tray overlays (can't reach his brain, microphone off) on the same
  image, as a small dot in a light ring, made by a small deterministic script.
  DivoraVoice does this for its replay state (report 2's reading).

*Corrected:* report 1 put the icon's red at about #c0283a; its pixels are
#96162c on a #1d1d26 plate. Report 1 also called the red bow tie "Fritz's own
mark"; his plan-18 model is violet. *Support:* DivoraVoice's handoff (one
mark in the title bar, rail, first run and About, and the same mark as the app
icon); Windows icon sizes (16, 20, 24, 32 and up). *Decision:* the icon change
is question 1. Decision 34's "vector-only chrome" holds: the mark is SVG in
the pages, and only Windows' icons are raster, as today.

> **Built 2026-12-27**, with plan 28's F15, which says how. Question 1 was
> answered yes.

### B. Tokens and the Fritz layer

**S2 ✔ The accent reaches everything it should** (S, medium). An accent block
swaps only `--indigo`, `--indigo-deep`, `--pink`, `--pink-deep` and `--grad`
(`tokens.css:139-153`). These stay violet under Abyssal and Ember:
`--line-glow` (`:22`, light `:176`), `--accent-bg` (`:48`, light `:194`),
`--glow-accent` (`:72`) and `--grad-soft` (`:36`). So do the primary button's
glows, written as `rgba(124, 92, 246, …)` (`src/divora/components.css:66, 70`).
Under Ember you get orange buttons with violet halos, violet hover borders
(`components.css:87, 152, 340`), a violet wizard step and Layout chips
(`control.css:410, 641`). The study circle lights its threads with
`--line-glow` but its core with `--indigo` (`circle.ts:37-38, 241, 286`), so its
threads are violet around an amber core. Only the hotkey capture's ring was
fixed (`components.css:347-349`, with `color-mix`).

- In the Fritz layer, for `:root[data-accent="abyssal"]` and
  `:root[data-accent="ember"]` only, so Brand stays exactly as it is:
  - `--line-glow: color-mix(in srgb, var(--indigo) 40%, transparent)` (45%
    under the light theme);
  - `--accent-bg: color-mix(in srgb, var(--indigo) 14%, transparent)` (15%
    light);
  - `--glow-accent` and `--grad-soft` the same way, from `--indigo`,
    `--indigo-deep` and `--pink-deep` at DivoraVoice's alphas.
- The light theme's own block sets `--line-glow` and `--accent-bg` at equal
  specificity, so the light values go in
  `:root[data-theme="light"][data-accent="…"]`, after it.
- Add `--fritz-btn-glow` (35%) and `--fritz-btn-glow-hover` (50%), from
  `--indigo` the same way, and override `.btn-primary` and its hover with them
  in the layer. The lifted focus glows at `components.css:76, 93`, which
  U1.6 left beneath its outlines, go.
- `circle.ts` reads `--line-glow` as a string and hands it to the canvas. Check
  that the canvas takes a `color-mix()` value. If not, register the token with
  `@property` as a `<color>` so the computed style comes back as `rgb()`.
- Add a test that no `124, 92, 246` literal is left outside `tokens.css`.

*Support:* DivoraVoice's own partial accent axis (report 2, flaw 4);
Windows' colour guidance (the accent, used sparingly, conveys state).
*Decision:* `tokens.css` and `components.css` stay as lifted.

**S3 ✔ Ink and Midnight get a quiet colour of their own** (S, low). Ink and
Midnight re-tint the surfaces, lines, `--text-mid` and `--text-lo`
(`tokens.css:111-136`), but `--text-dim` stays violet #4b4368 (`:28`). It
colours the default status dot (`control.css:169`), the LOCAL mark
(`components.css:291`, which R24 moves to `--text-mid`) and the study circle's
unlit nodes (`circle.ts:39, 311`). In ink, the default, they are a cold violet
grey on warm brown-black.

- In the Fritz layer, the same contrast in each mood's own hue:
  - dark ink `--text-dim: #514737` (2.02:1 on ink's `--surface-1`, as today's
    violet is);
  - dark midnight `#44475b` (2.12:1, as today);
  - light ink `#938669` (3.13:1, today 3.11);
  - light midnight `#82889d` (3.12:1, today 3.15).
- It stays decoration only, under R24's test. `--text-hi` stays lilac for now
  (question 4).

*Support:* report 2, flaw 5 (the moods are partial).

### C. Surfaces over the desktop

**S4 ✔ One edge for everything that floats over your desktop** (S, high).
The prompt and the bubble sit over whatever you have open, but their edges are
made for a page of their own colour:

| | Dark theme, over #1e1e1e | Light theme, over #ffffff |
|---|---|---|
| Prompt fill | 1.11-1.16:1 | 1.13-1.15:1 |
| Prompt edge (`--line-strong`) | 1.05-1.29:1 | 1.55-1.61:1 |
| Bubble edge (`--line-strong`) | 1.12-1.39:1 | 1.68-1.73:1 |

The prompt has no shadow at all (`prompt.css:19-28`). The bubble has
`--shadow-2`, 0 6px 22px (`tokens.css:70`). But it keeps only `EDGE = 8` px
from its window's edge (`bubble.ts:19`), in a transparent window with the
window shadow off (`src-tauri/src/overlay_windows.rs:272-276`). So near the
top and sides its shadow is likely cut off in a straight line. The muted sign
has the same shadow (`bubble.css:150`). The tail carries none
(`bubble.css:42-54`).

- In the Fritz layer:
  - `--fritz-float-edge: rgba(0, 0, 0, 0.45)`, the border, which reads on
    light desktops;
  - `--fritz-float-rim: color-mix(in srgb, var(--text-hi) 20%, transparent)`,
    an inset 1 px ring, which reads on dark ones;
  - `--fritz-float-shadow: 0 4px 8px rgba(0, 0, 0, 0.28)`, or
    `rgba(60, 45, 110, 0.18)` on the light theme. Its 8 px blur fits inside
    the bubble's 8 px EDGE.
- Give `.prompt`, `.bubble`, `.bubble-muted` and `.muted-sign`
  `border: 1px solid var(--fritz-float-edge)` and
  `box-shadow: inset 0 0 0 1px var(--fritz-float-rim), var(--fritz-float-shadow)`.
  The tail's two borders take the edge colour.
- With it, the dark theme's rim is 1.45-1.57:1 (prompt) and 1.56-1.71:1
  (bubble) against #1e1e1e, and the light theme's edge is 3.72-3.76:1 and
  3.92-4.05:1 against white. The fills stay opaque, so the AA tests don't move.
- **Later (M):** give the prompt a real floating shadow. Inset the panel 12 px
  inside a window grown by 24 px each way. The shell's two placements (by
  him, and `prompt_under` from U1.4) subtract the inset, the size test moves
  (`src-tauri/src/lib.rs:2833`), and a click on the clear margin closes it as
  "anywhere else" does. A cheaper first try: `shadow: true` on the prompt
  window with an 8 px CSS corner, to match Windows 11's own rounding. What
  colour DWM gives that border is unconfirmed **[U]**.

*Support:* Xbox Accessibility Guideline 102 (measure contrast against the
worst part of the background; borders around elements; For Honor's dark
outline wrapped in a light one); Fluent 2 ("strokes replace key shadows" on
Windows; dark-theme shadows need stronger opacity, 28% on the low ramp).
*Decision:* none. Static CSS; the paced materialise is unchanged. Forced
colours drop the rim and shadow but keep the border.

**S5 ✔ The bubble wears the gradient while he answers, as the prompt does**
(S, medium). Nothing in the bubble is his. The accent shows only as the 6 px
orb before a tool line (`bubble.css:106-114`). The prompt shows a 2 px
`--grad` rule while he can be asked (`prompt.css:103-107`,
`src/prompt/view.ts:17-18, 74-76`). The `listening` and `thinking` sigils are
drawn for him (`src/divora/sigils/Sigil.tsx:451-468`) and shown nowhere.

- `.bubble::before` is free (the tail is `::after`). Make it a 2 px `--grad`
  rule along the top edge, inset by the corner radius so it needs no clipping.
  It shows only while a class is on, which `BubbleView` sets while a turn is
  live (listening, thinking, streaming) and takes off when it's done.
- While he listens, the inset rim (S4) is `--line-glow`, which follows the
  accent after S2.
- Put the `listening` sigil before "Listening…" and the `thinking` sigil
  before R17's counting line (U1.5), at 16 px, built as DOM the way
  `mutedSigil` is (`BubbleView.ts:93`).
- Forced colours drop the gradient; nothing depends on it.

*Support:* DivoraVoice (the gradient means "alive"; the state's sigil at the
core; report 2, 1.9 and 3.2). *Decision:* static CSS, a class set by the paced
code, no CSS motion.

> **S6 built 2026-12-27** with plan 28's F8, which goes further: an engraved
> plate at 92%. Question 5 is answered by it.

**S6 ◐ Study cards that stand off the scene** (S, medium). A card's fill is
`color-mix(in srgb, var(--surface-1) 70%, transparent)` (`widgets.css:24`)
over a scene painted from `--bg` through `--surface-1` to `--surface-2` at its
centre (`--surface-0` on light; `src/wallpaper/backdrop.ts:23-29, 70-81`).
That is 1.00-1.08:1 against every part of the scene. The edge is a 10%
`--line` (`widgets.css:22`), 1.07-1.28:1, and there is no shadow.

- In the wallpaper page's sheet: `--fritz-card: var(--surface-3)` on dark and
  `var(--surface-0)` on light (lighter is more important in both, per
  Windows' colour guidance), at 88%:
  `background: color-mix(in srgb, var(--fritz-card) 88%, transparent)`.
- `border: 1px solid var(--line-strong)`, and `box-shadow: var(--shadow-1)`.
- The fill can't differ from every point of a gradient, so it is 1.00-1.24:1.
  The edge carries it: 1.35-1.61:1 against the scene's centre, 1.22-1.81:1
  against its rim. Text stays at 13.04:1 or more (`--text-hi`) and 6.66:1 or
  more (`--text-mid`).
- At 100% under `@media (prefers-reduced-transparency: reduce)` (Chromium 118
  and up, which maps to Windows' transparency setting **[I]** for WebView2).
- No `backdrop-filter`: it blurs only this page's own canvas, and again on
  every frame.

*Corrected:* report 1 had 1.00-1.06:1; the light theme reaches 1.08:1.
*Support:* Windows widget design (margins and gaps on a 4 px grid, default text
colours); Windows colour guidance; Chrome's notes on blur cost. *Decision:*
**a small revisit** of PR 13's "quiet cards (a faint panel in the mood's
surface …)" (`plans/14-desktop-companion-build.md:806`): still a still panel
in the mood's own surface, one step up its ramp, with a firmer edge (question
5). R25 owns stale and empty words, R6 where cards sit, R12 which show.

**S7 ✔ The Arrange frame reads on any wallpaper** (S, low), builds on R35.
The frame and grip are hard-coded `rgba(200, 200, 210, 0.7)` and `0.9`, with a
6 px corner (`avatar.html:30-46`). They ignore the theme, and the frame is
1.41:1 on a white wallpaper.

- Draw it in two tones: `border: 1px dashed rgba(255, 255, 255, 0.9)` with
  `outline: 1px solid rgba(0, 0, 0, 0.6)`. The dark line is 5.74:1 on white and
  the light one 16.75:1 on black. Corner `--r-md`. The grip takes the same
  pair.
- R35's hint card beside it takes S4's edge.

*Support:* XAG 102 (For Honor's double outline).

**S8 ◐ The tour panel: one edge, rounded as its window is** (S, low). The tour
window is opaque, undecorated and keeps the default shadow
(`tauri.conf.json:48-64`). Tauri's config reference says that gives an
undecorated window "a 1px white border" and, on Windows 11, rounded corners.
Inside, `.tour` draws its own square `--line-strong` border (`panel.css:28`).

- Give `.tour` `border-radius: 8px` so its line follows the window's corner.
  If the window's own border reads well alone, drop the CSS border instead and
  keep it only in the forced-colours block (`panel.css:175-178`).

*Corrected:* the doubled edge is inferred from the config, not seen. Windows
11's 8 px corner for top-level windows comes from the web report's geometry
reading, whose exact wording is unconfirmed **[U]**, and so is the colour
DWM gives the border. Look once before building. *Support:* Tauri's config
reference (`shadow`); Windows' rounded-corner guidance.

### D. The control window's shell

**S9 ◐ A finished title bar** (S, medium). The bar (`App.tsx:492-506`,
`control.css:37-68`) has these faults:

- the window buttons are a typed "–" and "×" (`App.tsx:500-505`). The set has
  an `x` (`Sigil.tsx:306`) but no minus;
- Close hovers like Minimise, with a rule copied word for word from the lifted
  sheet (`control.css:65-68`, `components.css:144-147`);
- "SETTINGS" (`App.tsx:494`) shows during the first run, which repeats
  "Mister Fritz" 44 px lower (`Wizard.tsx:238-240`);
- there is no mark.

The fix:

- Put things in DivoraVoice's order: the mark (S1) at 20 px, "Mister Fritz" in
  Bricolage 16/700, a 1×16 px `--line-strong` divider, the status pill (S10), a
  spacer, R4's place mark, then the buttons.
- The buttons show sigils at 16 px: `x`, and a new `minus` (`M5 12 H19`,
  stroked 1.7 as `plus` is).
- Close hovers `--danger` with a white glyph (3.29:1, over the 3:1 a glyph
  needs), as DivoraVoice's Close does.
- The eyebrow says "First run" while the wizard shows, and the wizard's rail
  drops its own name line (its emblem is S15).
- Remove the duplicate hover rule. Keep the 44 px height.

*Corrected:* report 2 advised against the red hover; taken, as above.
*Support:* DivoraVoice's title bar (report 2, 1.5). *Decision:* the custom bar
stays (question 2).

**S10 ✔ His state in the title bar, in words first** (S, medium), builds on
R4. The bar has only the LOCAL claim (`App.tsx:496-498`), shown even with his
brain elsewhere. The window already knows the brain's state (`link()`,
`App.tsx:257`; `connectionLines` and `hostLines`, `src/control/view.ts:242-268`).

- A pill after the divider: an 8 px dot (S14's) and the words in `--text-mid`
  at 12 px (7.44:1 or more on `--surface-0`), such as "Connected · on this PC",
  "His brain is starting…" or "Reconnecting…".
- "Can't reach his brain" goes loud and stays still: a `--danger-bg` fill, a
  1 px `--danger` border at 45%, and the words in `--text-hi` (12.45-14.81:1).
  DivoraVoice writes its loud pill in `--danger`, which falls to 2.58-2.60:1 on
  the light theme.
- Nothing in it pulses.

*Support:* DivoraVoice made its states that matter "loud and static" (v1.56;
report 2, 1.5); Windows notification-area guidance, "Program name - status"
(R4's source).

**S11 ✔ The rail's look** (S, with R10), builds on R10.

- About 200 px on `--surface-1`, with a right `--line`.
- Items at 14 px in `--text-mid` with a 16 px sigil. Hover `--surface-2`.
- The active item: `--surface-3`, `--text-hi` at 600, the sigil in `--indigo`,
  and a 3×22 px `--grad` bar pinned to the left edge, DivoraVoice's active
  mark.
- Group names as R24's 11 px `--text-mid` eyebrows.
- Below about 900 px it collapses to icons, as R10 says, with the names as
  tooltips and accessible names.
- The bar is decoration: `aria-current` carries the state, and in forced
  colours the active item gets a `Highlight` border.

*Support:* DivoraVoice's sidebar (handoff: "a 3px gradient bar pinned to the
left edge"); NavigationView (R10's source).

### E. Components and states

**S12 ✔ One static skin for every window** (M, high). `components.css` mixes
the skins with `transition: all` (`:35, 140, 162, 175, 218, 336`) and the
shimmer's keyframes (`:350, 359`). The lint bans those on the avatar, prompt,
tour and wallpaper pages (`scripts/check-no-css-animation.mjs:22-29`), so the
tour loads only the tokens and fonts (`src/tour/main.tsx:11-13`) and re-makes
what it needs:

- its buttons (`panel.css:100-125`): about 28 px against Settings' 36, weight
  400 against 600, no hover, Next only outlined in `--indigo` (`:112-114`),
  Stop like Back;
- the status dot, made three ways: `.dot` 9 px (`control.css:164-182`),
  `.prompt-dot` 8 px (`prompt.css:62-79`), `.orb` 6 px (`bubble.css:106-118`);
- the turntable's stage, twice (`control.css:275-293`, `panel.css:147-161`).

R3's "What he said" window will need the same parts. The fix:

- Split the sheet in two. `skins.css` is static: the `.btn` family,
  `.icon-btn`, `.field`, `.toggle`, `.seg`, `.kbd`, `.dot`, `.badge` and the
  stage, with no transition and no keyframes. Every page that needs them loads
  it, and the lint keeps reading it.
- `skins-motion.css` is the control window's only. Its transitions name their
  properties (`background-color, border-color, color, box-shadow, opacity`,
  never `all`, which also animates layout). Their durations scale with the
  motion factor, `calc(140ms * var(--motion))`, so they are 0 at functional.
  The toggle's spring and the capture's pulse go here too.
- The lifted rules keep their credits (the sheet's header names their source
  lines).
- The tour's buttons become `.btn .btn-sm`: Next `.btn-primary`, Back and
  Pause `.btn-secondary`, Stop `.btn-ghost`, with an instant hover.

*Support:* report 2, flaw 13 (`transition: all`); report 1, 7.2.
*Decision:* the overlay pages stay free of CSS motion; the lint is the guard.

**S13 ✔ Controls in a row line up, and fields act like fields** (S, medium).

- **Heights and corners.** `.field` is 30 px with 7 px corners
  (`components.css:296-298`) beside `.btn` at 36 px with 11 px corners
  (`:31-33`) in every field-and-button row: Brain's address and Ask
  (`src/control/sections/Brain.tsx:254, 309, 333, 354`), Discord's token
  (`Discord.tsx:197, 211`), the GW2 key (`Gw2.tsx:174, 190`), the town
  (`You.tsx:250, 269`). Hotkeys puts a 38 px capture (`components.css:330`)
  beside a 30 px *Default* (`Hotkeys.tsx:114`).
- **Widths** are literals: 280, 220, 200, 200 and 250 px
  (`control.css:215-222, 528-543`).
- **Cursors.** The reset gives every input a pointing hand
  (`control.css:22-29`).
- **Disabled.** A disabled `.field` looks like an enabled one: there is no
  `:disabled` rule (`components.css:295-303`; for example `Brain.tsx:259`).
- **Native parts.** The sliders and the first run's tick box are the
  browser's own (`control.css:709-722`). The tour's tick box has no
  `accent-color` (`src/tour/Panel.tsx:133`). There is no `::placeholder` rule in
  Settings; the prompt has one (`prompt.css:46-49`).

The fix, in the Fritz layer:

- `.field { height: 36px; border-radius: var(--r-md); padding: 0 var(--s3) }`,
  `.hotkey-capture { height: 36px }`, and Hotkeys' *Default* becomes a `.btn`.
- `--fritz-field-w: 280px` and `--fritz-field-w-sm: 200px` replace the five
  widths.
- `cursor: text` on text inputs, password inputs, textareas and `.field`.
- `.field:disabled`: `--surface-2`, a dashed border, `--text-mid` words,
  `cursor: not-allowed`.
- `::placeholder { color: var(--text-mid); opacity: 1 }`.
- Skin the range, keeping the native element and its keys: a 4 px
  `--surface-4` track (`::-webkit-slider-runnable-track`) and a 14 px
  `--text-hi` thumb with a 1 px `--bg` ring (`::-webkit-slider-thumb`). A fill
  needs a `--fill` set from the value, as the download bar uses `--share`
  (`control.css:497`).
- Skin the tick box with `appearance: none`: 18 px, a 1.5 px `--text-mid`
  border, a `--text-hi` fill and a check when ticked.
- Both get forced-colours fallbacks (`ButtonText`, `Highlight`). R24 owns the
  3:1 edges.

*Support:* DivoraVoice pairs its 30 px field with its 30 px `.btn-sm`
(report 1, 1.3); the text cursor in a text field is the platform's norm.

**S14 ✔ States you can see** (S, medium), builds on R8 and R23.

- **Confirm.** `Confirm` renders `class="row confirm"` (`layout.tsx:70`), with
  no rule, so "this stops his brain" looks like any row. Make it
  `background: var(--warning-bg)` with `box-shadow: inset 3px 0 0 var(--warning)`.
  The words stay `--text-hi`, 12.26-13.64:1 on the tint.
- **Busy.** `aria-busy` is set in 14 places in Settings' sections (for example
  `Discord.tsx:235`, `Brain.tsx:314`), with no CSS anywhere. Give it
  `cursor: progress`, and let the label say it ("Saving…"), as the calm loading
  lines do. No spinner.
- **Notices.** The `-bg` tints are defined and unused (`tokens.css:44-47`), so
  the only notice is the red banner, its red hard-coded (`control.css:249-256`).
  Errors are amber on rows (`:151-162`) and red in the banner. Add
  `.callout.tone-info|ok|warn|bad`: the tone's tint, a 1 px border in the tone
  at 35%, a 16 px sigil, and the words in `--text-hi` (11.78:1 or more on
  every tint over `--surface-1`). R23's info-toned banner and its row notes use
  it; the banner becomes `.callout.tone-bad`.
- **Status dots.** They sit at the far right, after any buttons
  (`Brain.tsx:110`, `Model.tsx:22`, `Models.tsx:117`, `Wizard.tsx:312`).
  `.dot.tone-quiet` has no rule (`Models.tsx:117`). Move each dot before the
  words it qualifies. Use one size (8 px) and one class family
  (`.dot.tone-ok|warn|bad|quiet`), shared with the prompt (S12).
- **Badges.** A `.badge` for "On this PC", "Default" or "New": 11 px mono in
  `--text-hi` on the tone's tint with a tone border. It replaces `.place`'s
  10.5 px (`control.css:238-247`).
- **Numbered steps.** The steps on "do this on their page" lists
  (`.to-do`, `control.css:510-526`) become 20 px discs on `--accent-bg` with a
  `--line-glow` border and mono numerals in `--text-hi` (11.54:1 or more).
- **A gap.** The first run's *Show me* and *Not now* sit with no gap
  (`Wizard.tsx:325-331`). Wrap them in `.row-line`.

*Support:* DivoraVoice's Badge and status vocabulary (report 2, 1.5-1.6);
WCAG 1.4.1 (not by colour alone: the words carry each state).

**S15 ◐ A first run with a face** (M, medium), builds on R11, R22 and R1. The
rail is 220 px of `--surface-1` with the butler sigil and the name
(`control.css:346-365`, `Wizard.tsx:238-240`); "Nothing in it moves"
(`control.css:339`). The brain and keys steps put a whole `Section` (sigil,
eyebrow, h2, line) under the step's own count, h2 and intro
(`Wizard.tsx:279-281, 304`). `.wizard-content .section` resets only a margin
(`control.css:437-439`).

- Widen the rail to about 260 px (that leaves 500 px at the 760 px minimum
  width).
- Wash it with the accent: `radial-gradient(120% 90% at 30% 10%,
  color-mix(in srgb, var(--indigo-deep) 28%, transparent), transparent 60%),
  radial-gradient(110% 80% at 90% 100%, color-mix(in srgb, var(--pink-deep)
  22%, transparent), transparent 55%), var(--surface-1)`.
- In its middle, his face as an emblem, drawn as SVG: a 92 px `--core-ink`
  disc with a 1.5 px `--line-glow` border, and S1's disc form at its core. The
  core changes to each step's sigil: `link`, `butler`, `keyboard`, `speaking`,
  `shield`, then `check` for Summon him. Two thin rings go round it in his
  face's grammar: a band of ticks, and a dotted ring with four cardinal ticks.
- It is still at functional and at ambient, the default. Only at rich, where
  you chose motion, do the rings turn, once in 120 s, in CSS.
- Inside the wizard, hide a nested section's head
  (`.wizard-content .section-head, .wizard-content .section-desc { display: none }`),
  so one heading leads.
- On the first step (Connect his brain) or on Summon him, two or three
  promise cards: a 19 px sigil, a 14 px title and a 12.5 px `--text-mid` line.
  Only true ones, worded by you: "His mind runs on your PC" (only when it
  does), "Never takes your keyboard", "Quiet when you're busy".

*Corrected:* report 2 had the emblem breathe at ambient too, and a 300 px rail.
*Support:* DivoraVoice's first-run panel (handoff: "gradient wash + a slowly
rotating sigil ring + … a breathing core glyph (changes per step)"); NN/g on
peripheral motion. *Decision:* the control window may animate
(`check-no-css-animation.mjs` leaves `control.html` out on purpose). "Nothing in
it moves" stays true at the default motion level.

### F. Typography

**S16 ✔ One heading ramp, line heights set, no fake italics** (S, medium).

- **Seven heading styles.** The first run's title is Bricolage 24/700, a
  section's h2 Bricolage 19/700, the brand Bricolage 16/700. `.part` is Space
  Grotesk 16/600 (`control.css:574-578`). A card's title is Bricolage with no
  weight, so 400 (`widgets.css:48-52`). The tour's title is Space Grotesk in
  the browser's h1 bold (`panel.css:55-60`). A row title is Space Grotesk
  14/600.
- **Leading.** Settings sets no line height except on `.printed`
  (`control.css:11-20, 195`), so its text runs at the font's own. The bubble
  uses 1.45 (`bubble.css:33`), the prompt and cards 1.35 (`prompt.css:41`,
  `widgets.css:28`).
- **Fake italics.** The heard line (`bubble.css:88`) and the desk card's
  question (`widgets.css:122`) are italic. No italic face is shipped
  (`src/divora/fonts.css:12-50`), so the browser slants the upright one.
- **Credits.** About sets five licence sentences as bold row titles
  (`App.tsx:650-658`).
- **Dead CSS.** `-webkit-font-smoothing: antialiased` (`control.css:19`)
  works only on macOS.

The fix:

- **Ramp.** Headings in Bricolage 700: 24 (the first run's title), 19 (a
  section), 16 (`.part`, the tour's title, the brand). Rows in Space Grotesk
  14/600, body 14/400, small 12.5/400, mono captions 11 (R24). The study
  cards keep a lighter 400 title, now set on purpose: the quiet cards were
  your call (PR 13).
- **Leading.** `line-height: 1.45` on the control window's body (Windows'
  body is 14/20), 1.2 for headings, 1.4 for `.row-desc`.
- **Italics.** Drop them. Put the heard line and the desk's question in curly
  quotes, in `--text-mid` as now.
- **Credits** become one paragraph in `--text-mid` at 12.5 px, inside R10's
  *Credits and licences* fold.
- **Numbers.** `font-variant-numeric: tabular-nums` on the Layout readout
  ("77.8% across", `control.css:740-747`). Whether Space Grotesk has tabular
  figures is unconfirmed **[U]**. If it hasn't, set the number in Space Mono,
  as the cards do.
- Remove the font-smoothing line.

*Support:* Windows typography (caption 12/16, body 14/20; italic is not in the
ramp); MDN on `font-smooth` ("only works on macOS"). *Decision:* decision 34's
type roles stay; PR 13's card titles stay quiet.

**S17 ✔ Letters beyond basic Latin, in his own faces** (S, low). All three
faces ship only the latin subset, from U+0000 to U+00FF plus a few
(`fonts.css:18-19, 28-29, 38-39, 48-49`). A town, an agenda title, an inbox
subject or a reply with Ł, ő or ş falls back to the system font for that one
letter, mid-word. Since U1.2 the weather card names its town.

- Add the latin-ext woff2 for each face from the same pinned Fontsource
  packages (`fonts.css:4-5`), with their latin-ext `unicode-range`, checked
  as the latin files are. Arrows are in neither subset; leave them to fall
  back.

*Support:* report 1, 7.5; Fontsource's subsets.

**S18 ◐ Text over the desktop, tuned for grey smoothing** (S, low). The
avatar and prompt pages are transparent windows
(`overlay_windows.rs:272`, `tauri.conf.json:36`). Chromium uses LCD (sub-pixel)
text only on opaque layers without transforms, so their text is most likely
grey-smoothed **[I]**.

- Try `font-weight: 450` (Space Grotesk is variable, 300-700) on the bubble's
  body and the prompt's field. Compare screenshots at 100% and 150% on a dark
  and a white wallpaper, and keep it only if it reads better.
- Test both at Windows' Text size 150% and 225% for R34. Whether Tauri's
  webview passes that setting to WebView2 is unconfirmed **[U]**.

*Corrected:* an experiment, not a finding: the smoothing is inferred from
Chromium's list of reasons it refuses LCD text, not seen. *Support:* that list
(`lcd_text_disallowed_reason.h`), and Igalia's note that a layer without an
opaque background gets grey smoothing.

### G. Icons and sigils

**S19 ✔ Sigils at sharp sizes, and the missing ones drawn** (S, low).

- **Sizes.** Sigils are drawn at 12, 13, 14, 16, 19 and 22 px (the `size`
  props, and `BubbleView.ts:159-161`). The set's 1.5 stroke in a 24-unit box
  comes out at 0.75 px at 12 px and 0.81 px at 13.
- **The clock.** The clock card has no head (`src/wallpaper/widgets/Widgets.tsx:76-81`),
  though the ring draws a clock node (`circle.ts:346-349`) and the set has no
  `clock`.
- **Text for icons.** Zoom is a typed "–" and "+"
  (`src/control/sections/HisFigure.tsx:250-268`).
- **One glyph, two meanings.** `shield` marks both the GW2 section
  (`Gw2.tsx:44`) and "On-device" (`Brain.tsx:249`).

The fix:

- Use three sizes: 16 (inline, buttons, cards), 20 (section heads, the rail)
  and 24 (emblems). At 16 the stroke is exactly 1 px.
- Add `clock` (the circle's own paths, so the two stay one) and `minus` to
  Fritz's own sigils. The clock card gets the clock at 16 px beside its date
  line. Zoom uses `minus` and `plus`.
- `shield` stays "on this PC", DivoraVoice's meaning. GW2 gets a sigil of its
  own in the same hand (crossed swords, say; no game artwork, as plan 14 says).
- Commands keep plain shapes (x, minus, plus, folder, external, copy,
  refresh), always with a visible label in Settings.

*Support:* Windows iconography (16, 20, 24 … px; other sizes "could lead to
less crisp or blurry outcomes"); Lucide's pixel-grid rule; NN/g (labels beside
icons; newly invented icons are seldom learned); Fluent (literal metaphors).
*Decision:* decision 34's Sigil set, with no stock icons, holds.

### H. Motion and texture

**S20 ✔ Grain that steps aside** (S, low), builds on R24. Settings' grain is
an SVG noise `url()` on `body::after`, above all text at z-index 100
(`components.css:251-260`), on by default (`settings.rs:220-231`). R24 draws it
under the panels, and U1.6 did: it now lies beneath the shell, never over
words. Forced colours keep `url()` backgrounds (MDN), so in a contrast theme
the grain still shows behind the words.

- Turn it off under `@media (forced-colors: active)` and
  `(prefers-reduced-transparency: reduce)`.
- The study scene's grain (`grain.ts`) skips the same media queries. It reads
  them with `matchMedia`, which is not an input handler, so the no-input lint
  is unaffected.
- No new motion anywhere: the study circle's echo of his state is not taken
  (see below).

*Support:* MDN `forced-colors` (`background-image` becomes `none` unless it
uses `url()`); MDN and Chrome on `prefers-reduced-transparency`.

### I. Themes, contrast themes and accessibility

**S21 ✔ What the light theme was never drawn for** (S, low), builds on R20.

- **The spotlight inverts.** The turntable's stage is "lighter in the middle"
  with `--surface-4` at its centre (`control.css:270, 280`, `panel.css:153`).
  On light, `--surface-4` is darker than `--surface-2` (0.76-0.79 of its
  luminance), so the light becomes a grey smudge. Use `--surface-0` at the
  centre on light, as the study backdrop already does (`backdrop.ts:27`).
- **The keycap's shadow** is black at 1.5 px (`components.css:320`). Use
  `--line-strong` on light.
- **Scrollbars.** The thumb is `--surface-4` on `--bg`, 1.18-1.49:1
  (`control.css:74-75, 433-434`), and the `.printed` log's scroller is unstyled
  (`:186-198`). Use `--text-lo` for the thumb: 3.36-4.15:1 on `--bg`, and
  3.04-4.27:1 on `.printed`'s `--surface-2`. Give `.printed` the same
  `scrollbar-color`.

R20 owns the light theme's semantic inks and `--on-accent`.

**S22 ◐ Contrast themes: what R19 leaves** (S, medium), builds on R19. R19
covers focus outlines, the toggle's on state and the selected segment. Not
covered:

- `.btn-primary`'s only fill is the gradient (`components.css:63-67`), which
  forced colours drop;
- the status dots, the bubble's orb and the meter's level are fills only
  (`control.css:164-182`, `prompt.css:62-79`, `bubble.css:106-118, 170-177`);
- the bubble has no forced-colours block at all, though the prompt and the
  tour do (`prompt.css:109-117`, `panel.css:175-195`).

The fix: one `@media (forced-colors: active)` block in the Fritz layer.

- Every `.btn` gets `border-color: ButtonText`.
- `.btn-primary` gets `forced-color-adjust: none` with `Highlight` and
  `HighlightText`.
- Dots and the orb get `forced-color-adjust: none` with `CanvasText`; the words
  carry the state.
- The meter's level gets `Highlight`.
- `.bubble` gets `border: 2px solid CanvasText`.

*Corrected:* how Chromium draws a transparent `border-color` under forced
colours isn't settled by the sources, so every border is set explicitly.
Check once with a contrast theme on (Left Alt + Left Shift + Print Screen).
*Support:* MDN `forced-colors` (shadows and non-`url()` gradients removed);
Windows contrast themes (system colour pairs; "2px borders for transitory
surfaces").

## Considered and not taken

Proposals from the three reports that this plan drops, and why:

1. **Segoe UI Variable for all functional text** (report 3). It would revisit
   decision 34's type roles and the family look with DivoraVoice. Its CSS name
   in WebView2 is unconfirmed **[U]**. Windows' sizes and line heights are
   taken instead (S16).
2. **Mica on the control window** (report 3). It tints with the wallpaper,
   turns solid whenever the window is inactive, and needs a transparent
   window. The brand surfaces already do the job.
3. **Acrylic behind the prompt** (report 3). Energy Saver, Battery Saver and
   the transparency setting all turn it off, so the solid panel must be
   designed anyway, and it costs GPU on a window opened many times a day. S4
   gets the edge for less.
4. **Rebuilding the tokens in OKLCH** (report 3). `tokens.css` is DivoraVoice's,
   pinned and checked. The Fritz layer derives what it needs with
   `color-mix()`, as the capture's ring already does.
5. **Windows' 4 and 8 px corners across the chrome** (report 3). The family
   look keeps 7, 11 and 16 px. S13 makes a row agree; S8 takes 8 px only for
   the tour's window.
6. **Bubble text at 15-16 px** (report 3). At 300 px wide it would shorten
   lines that are already short. R34's Text size lets people choose.
7. **Fluent System Icons for commands** (report 3). Plan 14 and decision 34
   keep one sigil set with no stock icons. S19 draws the familiar shapes in
   its hand.
8. **An icon on every action button** (report 1). The label already says
   what each does, and more icons add noise. Linear cut its icon count in its
   2026 refresh.
9. **The study circle echoing his state** with a pulse ring (report 2). New
   ambient motion on a page that runs all day, and his state would have to
   reach the wallpaper.
10. **More character in the study scene, or a vignette** (reports 1 and 2).
    Its quiet is your call (the circle "faint, like a watermark"; PR 13's quiet
    cards). A vignette on a transparent window reads as dirt (plan 14).
11. **The page on `--surface-0` and the title bar on `--surface-1`, as
    DivoraVoice has it** (report 2). Panels would drop from 1.05-1.12:1 to
    1.03-1.07:1 against the page.
12. **EmptyState and Toast components in Settings** (report 2). Rows already
    say "none yet" where it matters, and R23 puts outcomes on the row that
    acted.

## Found along the way

Outside style, but worth knowing:

- **Plan 14 is stale on the prompt.** Its rules still say "The control and
  prompt windows are normal windows and may use DivoraVoice's CSS motion
  as-is" (`plans/14-desktop-companion.md:191`). The lint has forbidden CSS
  motion on the prompt since (`check-no-css-animation.mjs:22`). The code is
  right; the plan's sentence isn't.
- **Classes with no rule:** `.tour-brand` and `.tour-count`
  (`src/tour/Panel.tsx:97-98`), `.dot.tone-quiet` (`Models.tsx:117`), and
  `.confirm` (`layout.tsx:70`) until S14.
- **A rule twice:** `.icon-btn:hover` is in `control.css:65-68` and, word for
  word, in `components.css:144-147`.
- **Arrows half in his face:** the fonts' range has ↑ and ↓ (U+2191, U+2193)
  but not ← or → (U+2190, U+2192) (`fonts.css:18-19`). R7's "↑ last question"
  will be in Space Grotesk; a → in his reply won't.
- **The prompt's size is pinned by a test** (`src-tauri/src/lib.rs:2833`).
  S4's later step and R34's content-sized prompt both move it.
- **The icon's colours**, sampled: plate #1d1d26, mask #cdcdd6, tie #96162c
  (shaded #780e22). Report 1's "about #c0283a" was off.

## Questions only you can answer

Each has the default I'd take if you'd rather not decide now.

1. **A new app icon and mark** (S1): the bow tie in a ring from his face,
   white on the brand gradient, in place of the mask-and-red-tie icon in the
   taskbar, tray, Start menu and installer? His model wears a violet cravat
   and no bow tie on his body. *Default: yes.*
2. **The control window's frame** (S9): keep the custom title bar, finished,
   or use Windows' own frame tinted dark through DWM? Windows' frame brings
   Snap Layouts, the system menu and Windows' window buttons for free; his
   mark and state would move into the page under it. A frameless Tauri window
   only gets Snap Layouts through a native overlay plugin. *Default: keep the
   custom bar.*
3. **A bubble opacity setting** (S4): captions and overlays let people set it
   (Xbox captions, Discord, Steam, Game Bar). *Default: no setting.* The
   bubble stays opaque, which is what keeps every reply AA on any wallpaper.
   R14 (how long it stays) and R34 (text size) cover the rest.
4. **Ink's brightest text** (S3): keep the lilac `--text-hi` (#ECE7F8) on ink's
   warm ground, or move it to a parchment white? *Default: keep it, warm only
   `--text-dim`, then look.*
5. **Study cards one step stronger** (S6), which revisits PR 13's "faint
   panel"? *Default: yes: the mood's own surface, one step up, with a firmer
   edge.*

## A suggested order

Small slices, each a commit or two, fitted to plan 22's remaining slices:

1. **V1 The Fritz layer, finished** (after U1.6, which started the sheet in
   the control window; CSS only, about half a day): move it to a sheet every
   page loads, then S2, S3, S16, S20, S21, and the test against stray violet.
2. **V2 One skin** (before U2, so R3's "What he said" window is built on it):
   S12, then S13.
3. **V3 Over the desktop** (with U2, which works on the bubble): S4's edge,
   S5, S6, S7, and S8 after one look at the tour panel.
4. **V4 His mark and his bar** (with U3, whose R4 does the tray tooltip,
   overlay icons and the truthful LOCAL mark): S1 once question 1 is answered,
   S19's new sigils and sizes, S9, S10.
5. **V5 Settings' frame and states** (with U4: R10, R23, R22, R11): S11, S14,
   S15.
6. **V6 Accessibility** (with U6: R20, R34): S22, S17, S18.
7. **V7 The prompt's shadow** (with R34's content-sized prompt): S4's later
   step.

## Key sources

- DivoraVoice's design handoff, `docs/mockups/README.md`, and its shipped
  `src/styles.css`: https://github.com/NickSanft/DivoraVoiceMod
- Plans 14, 18 and 22, and DECISIONS.md (decision 34), in this repository.
- Fluent 2 design principles and elevation:
  https://fluent2.microsoft.design/design-principles,
  https://fluent2.microsoft.design/elevation
- Windows colour, typography, layering, iconography and rounded corners:
  https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/color,
  https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/typography,
  https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/layering,
  https://learn.microsoft.com/en-us/windows/apps/design/iconography/,
  https://learn.microsoft.com/en-us/windows/apps/design/style/rounded-corner
- Windows title bar: https://learn.microsoft.com/en-us/windows/apps/design/basics/titlebar-design
- Mica, Acrylic and Energy Saver:
  https://learn.microsoft.com/en-us/windows/apps/design/style/mica,
  https://learn.microsoft.com/en-us/windows/apps/design/style/acrylic,
  https://learn.microsoft.com/en-us/windows-hardware/design/component-guidelines/energy-saver
- Windows widget design: https://learn.microsoft.com/en-us/windows/apps/design/widgets/widgets-design-fundamentals
- Contrast themes: https://learn.microsoft.com/en-us/windows/apps/design/accessibility/high-contrast-themes
- Xbox Accessibility Guidelines 102 (contrast) and 104 (captions):
  https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/102,
  https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/104
- Tauri config reference (`shadow`, window effects) and window customisation:
  https://v2.tauri.app/reference/config/, https://v2.tauri.app/learn/window-customization/
- Snap Layouts in a frameless Tauri window:
  https://dev.to/zbrooklyn/windows-11-snap-layouts-in-a-frameless-tauri-app-the-part-every-guide-gets-wrong-2fjh
- DWM window attributes (frame colours):
  https://learn.microsoft.com/en-us/windows/win32/api/dwmapi/ne-dwmapi-dwmwindowattribute
- Chromium's reasons for refusing LCD text:
  https://chromium.googlesource.com/chromium/src/+/main/cc/raster/lcd_text_disallowed_reason.h
- MDN: `forced-colors`, `prefers-reduced-transparency`, `font-smooth`,
  `font-variant-numeric`: https://developer.mozilla.org/en-US/docs/Web/CSS/@media/forced-colors,
  https://developer.mozilla.org/en-US/docs/Web/CSS/@media/prefers-reduced-transparency,
  https://developer.mozilla.org/en-US/docs/Web/CSS/font-smooth
- CSS Color Adjustment: https://www.w3.org/TR/css-color-adjust-1/
- WCAG 2.2: https://www.w3.org/TR/WCAG22/
- Chrome on animated blur: https://developer.chrome.com/blog/animated-blur/
- NN/g: icon usability, classifying icons, animation:
  https://www.nngroup.com/articles/icon-usability/,
  https://www.nngroup.com/articles/classifying-icons/,
  https://www.nngroup.com/articles/animation-usability/
- Lucide icon design guide: https://lucide.dev/guide/design/icon-design-guide
- Linear's 2026 design refresh: https://linear.app/now/behind-the-latest-design-refresh
