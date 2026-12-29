# 28. A bolder desk, and a livelier Fritz on Discord: research and recommendations

_2026-12-26, at a57d23f (desktop 0.11.0). Research and mockups, and nothing was
built with it; what has been since says so in its place (H1, 2026-12-27).
Nothing in it overrides [DECISIONS.md](DECISIONS.md) or the
other plans. Where a recommendation would revisit a decision, it says which.
Paths starting `src/` or `src-tauri/` are under `desktop/`._

On 2026-12-26 you asked for deep research into improving the desktop app's look,
and into flairs and additions for the Discord side, with efficiency kept in
view. You then answered eight questions, and this plan holds to the answers:

| Asked | You chose |
|---|---|
| How far the desktop may go | Bolder, same identity |
| Where | The study scene and its cards; Settings and the first run |
| What it may cost | A little ambient motion, measured, and it can be turned off |
| Discord | A stronger identity; better-looking answers; games and fun |
| The scene | Two or three mockups to pick from |
| Artwork | Drawn by code, or rendered from his 3D model |
| Speaking up on Discord | Only where a server manager switches it on for a channel |
| Games | Tabletop, readings, quick table games, Guild Wars 2 |

It builds on [plan 22](22-desktop-ux-research.md) (R1 to R35), [plan
23](23-discord-api-research.md) and [plan 24](24-desktop-style-research.md) (S1
to S22). Plan 24 is mostly unbuilt, and it is the base for the desktop half
here: "builds on S6" means S6 first or in the same commit.

**The mockups run in a private gallery** (Claude gave you its link that day).
All three scenes are live there, with an hour slider and weather buttons.

## How this was made

- **Ten research reports**, four on the desk (today's code, the craft and cost
  of living scenes, cards, Settings and first run), one on small delights, four
  on Discord (today's code, layout, games, identity) and one on drawing it all
  by code. They made 89 proposals between them, with a file and line or a web
  source for each claim.
- **Three checkers** then tried to break every proposal against the code, the
  documents and, where they could, a real run. **14 held as written (✔), 73
  needed correcting (◐), 2 were refuted.** What follows is the corrected
  version, with overlapping proposals merged.
- **A last reviewer** then looked for what everybody had missed, measured some
  of it again, and settled where the reports disagreed. Its points are worked in
  below.
- **Mockups** by code: three running scenes, new cards, Settings, the first run
  and three Discord sheets. Each was photographed and redrawn until it held up.
- **Measurements** of the scenes on this PC (below).
- **What wasn't done.** Nothing ran inside the app, and nothing was sent to
  Discord. Only one of the 18 looks was drawn: dark, ink, with the brand accent.
  How cards look on phones, how an event's cover is cropped, and what the scenes
  cost in watts are still to be seen.

### What was measured

Each scene ran alone in Edge at 3772×2206, ten seconds a run, two runs or more.
The figures are the share of this PC's Intel graphics chip.

| Scene | As first drawn, 10 changes a second | One small change at a time, about 5 to 10 a second |
|---|---|---|
| Today's scene, with him | 3.2-3.7% | - |
| The study, dry night | 2.0% | **0.8%** |
| The study, rain | 3.4-3.5% | **1.7%** |
| The orrery | 1.6-1.7% | **0.9%** |
| The light, by moon | 2.8-2.9% | **1.3-1.5%** |
| The light, by candle | 3.7-3.8% | **1.7-1.9%** |

A whole room costs less than half of what today's circle does, because the room
is a still picture and only small pieces change. The still version costs nothing
(0.0%). Plan 26 found the app's own figures higher than the test page's (8.2%
for the scene and him together), so compare the rows with each other and check
watts once it is built.

**Measured again once H3 was built** (2026-12-27, the same way, twenty seconds a
run, two runs): today's scene with him was 3.6 and 3.8% before it and 1.2% both
times after, and 0.0% held still. It is the page in Edge alone; the app's own
figure, in watts, is still to be taken.

The last reviewer measured the trap underneath all this. One small patch, ten
times a second, costs 0.6%. Two patches in opposite corners taking turns cost
the same 0.6%. Both in the same tick cost 3.5%. Waking up ten times a second
costs about 0.5% before anything is drawn, so sleeping longer saves as much as
drawing less.

### Where the reports disagreed

- **His Discord picture on holidays.** One report wanted a new avatar on six
  days a year; another said a face people look for shouldn't change. *Kept the
  face still.* The banner, status and seals carry the season.
- **What the lamp means.** Lit by your first question of the day, or by his link
  to his brain? *The link.* An unlit room until you speak would look like
  neglect.
- **Colours per server.** *Refused:* four liveries work against one identity,
  and each would hide the moon on his banner.
- **A status that follows the hours.** "The lamps are lit" each evening would
  tell every server your time zone. *Refused:* the moon and the solstices are
  the same for everybody.
- **One deck or two.** One report named 22 cards of his own, another drew the
  traditional 22. *You chose the traditional 22* (F35).
- **Three art kits** were proposed. *One* (F38).
- **How to draw the room.** Two reports would render it in Blender. *The mockup
  settled it:* canvas drawing alone gets there, stays sharp at any size, and its
  still parts would ship as about 200 KB.

### How to read the recommendations

✔ held up when checked, and ◐ was corrected first; one made from several
proposals gets ◐ if any of them needed correcting. **S** is one commit, **M**
two or three, and **L** a slice of its own that needs your eye along the way.
*Still* is what you see with motion turned off. *Touches* names an earlier
decision or plan it would change.

## The short version

1. **The study can become a real room and cost less than it does now.** This is
   the largest change you can make, and the measurements say it is safe.
2. **The desk already receives facts that it never draws:** weather code, day or
   night, how long events last. Small drawings of them do more than decoration.
3. **On Discord his colour can't be seen.** The brown stripe is 1.3 to 1.8:1
   against Discord's dark grounds. One violet, one gold and his own small seals
   fix most of his identity cheaply.
4. **Messages that must reach a phone stay plain text.** Discord's new card
   messages send an empty notification today, and Discord says a fix is coming
   without a date. So reminders and relays get buttons, and only answers you
   asked for get cards.
5. **Games run on code.** The model never rolls, deals or keeps score. There are
   no chips, coins or streaks.

### The ten to do first

| # | Change | Size | Rec |
|---|---|---|---|
| 1 | The study: a room with the real hour, moon and weather | L | F1-F4 |
| 2 | Reminders you can answer: Done, 10 minutes, an hour, tomorrow at 9 | S-M | F27 |
| 3 | One violet, one gold, and his six-mark face as avatar | S | F22, F23 |
| 4 | His own seals in place of stock emoji | M | F24 |
| 5 | Cards that draw what they know: weather, day, evening | M | F8-F12 |
| 6 | One card kit for Discord, with a plain twin | S-M | F26 |
| 7 | `/roll` with real dice notation, and `/draw` mended | M | F31, F32 |
| 8 | The first run draws his circle | M | F19 |
| 9 | Scenes and moods chosen from pictures | M | F17 |
| 10 | `/oracle`, the 22 old cards in his own hand | L | F35 |

### Faults found on the way

These are worth fixing whatever you decide about looks:

- **`/draw` can say "No failures, phew."** after three or four Jokers, when the
  deck refills midway (`cards.py:83-88`).
- **A restart gives everybody a new deck.** Decks live in memory only
  (`cards.py:28`).
- **The tray icon is a stretched 16 px picture** on a high-density screen. Tauri
  takes the first size in `icon.ico`, and 16 px comes first.
- **A test that isn't there.** `relay_format.py:36` says a test holds the
  relay's colour equal to his. None does.
- **"Ask Fritz about this" can't read his own card messages**
  (`discord_reading._written`, `discord_reading.py:299`). It must learn before
  he sends more of them.

## Recommendations

Sizes: **S** is one commit, **M** two or three, **L** a slice of its own with
your eye on it along the way. ✔ means the checkers confirmed it as written. ◐
means they corrected it, and the text here is the corrected version. "Still"
says what someone sees with motion reduced, on energy saver, or with nobody at
the desk.

### A. The study scene

**F1 ◐ The scene's budget comes first: layers that say when they're due** (M).
Today the page wakes ten times a second and redraws the circle each time. A
bolder scene mustn't mean more of that.

- Each layer says when it next needs drawing, and the timer sleeps until the
  soonest (`src/wallpaper/scene.ts`, `src/wallpaper/main.ts`,
  `src/wallpaper/repaint.ts`). The large picture is drawn when the minute, the
  weather or the look changes. Only small patches move between.
- One small patch changes per tick. Chromium joins everything that changed in a
  frame into one box, so a flame on the left and an ember on the right redraw
  everything between them. This alone more than halved the study's cost when I
  tried it.
- Each moving part has a small canvas of its own. Plan 26 measured the same
  patch at 3.2% on a large canvas and 1.3% on a small one.
- A test counts the layers' ticks and their changed pixels per second, and fails
  above the budget. The budget is **half of what today's scene costs**, which
  all three mockups come close to or beat (see [What was
  measured](#what-was-measured)).
- Then the same check as plan 26's in the real app, by watts and on this PC's
  Intel chip.
- **On battery the scene holds still.** You allowed a little motion when plugged
  in, and today battery alone changes nothing (`src-tauri/src/easy.rs:4`): only
  Windows' energy saver does. The shell's power watch
  (`src-tauri/src/power.rs:50`) must ask for the mains notice too. This goes in
  before any new motion.

*Still:* one finished frame, drawn again every ten minutes so that its hour
stays true. *Touches:* decision 77 (nothing is drawn under fullscreen) stands.

> **Built 2026-12-27** (`src/wallpaper/due.ts`). Four layers: the light, the
> circle, its spark and the summoning ring. The light goes by the clock and is
> drawn as the minute turns; its way across is twelve times slower for that, so
> it still changes by one shade at a time. The circle is drawn when its ticks
> have gone a pixel, and one spark at a time runs along the threads in place of
> one on each. `page.test.tsx` runs the page itself and counts: 3.6 frames and
> 2.5 megapixels a second at Rich, 2.2 and 1.6 at Ambient, where it was 10 and
> 13.2 or 12.6. The budget is half of those. In Edge on this PC's Intel chip it
> went from 3.6 and 3.8% to 1.2%, and to nothing held still. The check in the
> app by watts waits for a build. On battery the shell tells the study alone
> (`easy.rs`).

**F2 ✔ The real sky** (S). First, since F3, F6, F10 and F11 all need it. A scene
stays interesting when it is true and a little different tomorrow.

- `src/shared/sky.ts` works out the sun, the moon with its lit part and tilt,
  and the planets. The research script does it in 1.6 microseconds and was
  checked against NASA's Horizons tables: the sun to 0.01°, the moon's lit part
  to 0.2 points. The usual shortcut of counting 29.5-day months is up to 10
  points out.
- The page doesn't know where it is. The brain already sends the weather, so it
  adds the place's coordinates rounded to a degree, plus sunrise, sunset and
  cloud, to the same Open-Meteo call (`widgets.py:134`,
  `companion_protocol.py:328`). Tried with a public city, the answer grows from
  677 to 1,623 bytes, with no new request. With no town set, the moon's
  phase is still right and the day runs from six to six by the PC's clock.
- Weather code and day or night reach the page now and are drawn nowhere
  (`src/shared/protocol.ts:312`).

> **Built 2026-12-27.** `src/shared/sky.ts` gives the sun's and the moon's
> height and bearing over a place, the moon's lit part and which way it points
> there, and the planets. `sky.test.ts` holds it to a small table of Horizons'
> values. The weather carries `latitude` and `longitude` in whole degrees,
> and `cloud`; an older brain leaves them out. Sunrise and sunset are not sent
> after all: to the minute, a few days of them place a town within a mile or two,
> degree or no degree, and `sky.ts` has the sun's height without them. F3 draws
> it.

**F3 ◐ The scene itself: the study, with today's kept as "Quiet"** (L; the
others would be M each). All three mockups run live in the gallery, with an hour
slider and weather buttons. Each is drawn by code, with no picture files.

- **The study.** A dark room with bookcases, a writing desk, a tall clock and a
  gothic window. His seal is the rose window, and its light falls on the floor
  where he stands. The window has the real sun, moon and weather.
- **The orrery.** He stands where the Sun would. The ring around him is the
  24-hour day, with the real sun, moon and planets on it, and threads run to his
  cards. It is the closest to today's circle and the cheapest to run.
- **The light on the wall.** You see only what an unseen window throws: its
  tracery by sun or moon, or his shadow by candlelight, which does things he
  isn't doing.

**You chose the study.** It becomes the default. The orrery could follow as a
second choice, since most of it is the sky code and the circle that already
exist. The third's best idea, the shadow, can come into the study as a rare
moment (F6).

> **The orrery followed, 2026-12-28,** as a third choice under *Which scene*.
> He is the Sun of it, so its planets are on their wheels as they stand round
> the Sun, the earth's among them, and the sun of the day's dial is an hour's
> hand and not a planet. Two things were added to the mockup. The outermost
> wheel is the year, with the earth's hand at today; and the wheels are turned
> so that the earth and today are on the screen and clear of the cards. It isn't
> inverted on the light theme: like the study it is dark on either, since a
> night sky on parchment would lose its lights. He leaves the Sun itself in his
> place where he isn't. Its picture is painted every four minutes, and a bead, a
> spark on a thread and his light are all that moves: 0.17% of the Intel chip,
> measured as in the table above, where the built study takes 0.65% and Quiet
> 1.1%. His light while he speaks (F5) adds nothing that can be measured.

What the mockups don't settle:

- *He moves, and he starts smaller.* He first stands about 460 px tall in the
  bottom right corner (`src-tauri/src/lib.rs:107`), and you can put him anywhere
  at any size. The mockups place him by hand and draw him about one and a half
  times that. The room must look right with him small, elsewhere, or hidden.
- *Icons.* The left strip stays dark, so white icon names keep at least 7:1. A
  test measures that strip at every hour and in every weather.
- *He looks a little pasted on.* The mockup lights his edges with a filter. The
  app would light his 3D model from the scene's own window and candles.
- *A covered window.* The page keeps its last picture under a covering window,
  and the shell notices the uncovering up to 0.6 seconds late. Any "arrival"
  must prepare that kept picture first, or it blinks.
- *Light theme.* The study stays a dim room in both themes and only its cards
  follow the theme. The orrery could invert to ink on parchment. *(It doesn't:
  above.)*
- *The other 17 looks.* Draw the study once under Abyssal and once under Ember,
  and the cards on the light theme, before building.
- *Screen shares.* Windows can't keep the scene out of a shared screen
  (`src-tauri/src/sharing.rs:15`). So it never shows a personal fact as words,
  and a mark that stands for one obeys its card's switch.
- *People who have the app already.* An update shouldn't change somebody's
  desktop by itself. They stay on "Quiet", and he offers the new room once, with
  pictures.
- *Rain.* It is the dearest part. Give it its own turn, apart from the flames.
- *Several monitors.* Each one draws its own picture and holds its own memory,
  37 MB at 3840×2400.

*Touches:* your 28 November wish for a circle "faint, like a watermark", and
plan 24's "considered and not taken" nos. 9 and 10. Your answers today replace
them.

> **Built 2026-12-27** (`desktop/src/wallpaper/study/`). `wallpaper.scene` is
> `study` or `quiet`: a new installation starts with the study, settings that
> name no scene are from before and keep Quiet, and Settings offers the other,
> at its top, with a picture of each, until either is chosen. *Which scene* in
> Appearance has both.
>
> - It is one still picture, painted in 60 ms (175 at 3772×2206) every two to
>   five minutes and as something in it changes, with a small canvas each for
>   the flames, their glow, the dust, the hearth, the pendulum, the hands, what
>   falls, and his shadow.
> - The rose's light falls round his feet once he has stood on the boards for
>   two seconds, at any size of him; on the left two fifths of the floor it comes
>   as near as the window can throw it, and off the floor it stays. With
>   him hidden there is no shadow, and the room stands by itself.
> - The left strip keeps 7:1 for white words over his palest book at every hour
>   of four days of the year and in all seven weathers (`hour.test.ts`).
> - On this PC's Intel chip, in Edge at 3772×2206 and full motion: 0.7
>   to 0.8% in fair weather, 1.5 to 1.9% in heavy rain, against 1.1 to 1.3% for
>   Quiet, and nothing held still. It has up to some 60 MB more in memory than
>   Quiet. Not measured in the app yet.
> - Not done: light on his 3D model from the window and the candles. He stands in
>   the light on the floor and casts a shadow, but his own edges are lit as
>   before.

**F4 ◐ The candles are his link to his brain** (S, with F3). Lit when he can
think, out when he can't, by day as well as by night, so that dark candles
always mean the same thing. (The mockup only lights them after dark.) Today
every thread flips at once and nobody would know why
(`src/wallpaper/main.ts:94`). The first time in a day they kindle over a second;
after that they are simply lit, or it would tire you. The existing ten-second
rule keeps a flapping link from flickering. The desk card still says it in
words. *Still:* lit or out, at once.

> **Built 2026-12-27.** They go out with the desk card's word, after its ten
> seconds, and come alight as soon as he is back. Every change fades over most of
> a second, as the room's other changes do, so there is no first time of the day.
> A desk that hasn't had him since it started has them out.

**F5 ✔ The room notices what he does** (M). While he listens, thinks or speaks,
the light near him changes slowly: the core warms, or the flames lean. The scene
knows where he stands and not what he is doing. His state would follow the route
the avatar's `avatar_stoppable` already takes to the shell
(`src/avatar/main.ts:349`). Changes take at least a third of a second and stay
soft, because a long answer mustn't pull your eye for minutes. Do this last in
the scene, and only if the still room feels empty. *Touches:* plan 24's "not
taken" no. 9.

> **Built after H11, 2026-12-28**, on the owner's word. The study's light at his
> feet takes a colour: moonlight while he listens, his accent while he thinks,
> candlelight while he speaks, and the candles' flames lean his way meanwhile. In
> Quiet it is at his core. It takes 0.9 seconds to change and draws nothing in
> between, however long he talks. There is none with motion at functional or on
> battery, and it has no switch of its own. His page tells the shell one of four
> words (`avatar_doing`), and the shell the scenes (`wallpaper:doing`): never what
> was asked.

**F6 ◐ The house almanac: rare moments** (M). One table of moments, shared by
the desk and Discord, with one switch: *All*, *Still only*, *None*.

- **On the desk:** the first snow of the winter; one shooting star on the three
  best meteor nights, if the sky is clear; the solstices and equinoxes, when the
  tree outside changes with the season.
- **The visitor**, on its own tick: one night in ten or so, something very large
  passes the window, or his shadow does something he isn't doing. You said yes
  to it. It is the only moment without a real cause, and the last reviewer
  thought it would look like a fault after three times. Tying it to the moonless
  nights, about a dozen a year, would cure that. Decide when it is built.
- **When a legendary is finished** in Guild Wars 2, its mark could stay on a
  shelf in gold. Low value for the work: the brain must learn the result and
  send it, and few people would see it. Leave it for last.
- **The rules that keep it good.** At most one moving moment a day and none for
  two days after. Seconds long. Never a sound, never a badge. Silent in Quiet
  mode and under fullscreen. He never mentions how long you were away. No named
  holidays.
- Meteor nights move each year and a full moon hides them (December 2027 is
  one), so they come from a small yearly table, and a missing year says nothing.

*Cost:* seconds of motion on a few days a year, on small patches, and no
requests. *Still:* the tree changes and nothing moves.

> **Built 2026-12-28**, on the desk
> ([`moments.ts`](../desktop/src/wallpaper/study/moments.ts)); Discord's share is
> F25's status. Where it differs from the text: the nights are worked out from
> the sun's place and not kept in a table, so no year is missing. The first
> snow is a fox that crosses the hill, once a winter. The visitor comes on the
> night of the new moon, about a dozen a year, less those next to a shooting
> star or another moment, and has its own switch, on. One comes some seconds
> after the scene is uncovered, on the main screen, as that is when it is
> looked at. *None* leaves the elm bare all year, as it was.
>
> **A legendary's gold mark**, last of all and on your word, the same day
> ([`gold.ts`](../desktop/src/wallpaper/study/gold.ts), `gw2_card.py`). What has
> one is what the account's legendary armory holds, asked once an hour while the
> Tyria card is on, if the key has `inventories` and `unlocks`: so none yet for
> one finished and not bound, and one for two of the same item. The desk is told
> what kind each is and never which; each stands among the books of the study's
> far shelves, as many as the cards leave room for (13 with the first five and
> Tyria on 1920x1080), on the main screen alone. It is no rare moment:
> it goes by the Tyria card's switch, is part of the still picture and never
> moves. ArenaNet gives no date for one, so nothing says when it was finished.

**F7 ◐ The accent reaches the scene** (S; this is S2). Under Abyssal or Ember
the threads, glows and card edges stay violet today. Do this before the mood
pictures of F17, or they will show the fault. Write the values as plain `rgba()`
and not `color-mix()`: the contrast tests can't read the latter
(`src/shared/testContrast.ts:54`). *Touches:* `src/shared/inks.css:6` says on
purpose that the circle keeps the lifted violet, so its comment changes too.

> **Built 2026-12-27** (`src/shared/inks.css`). The glows, tints and button
> halos are set for each of the two accents, in plain `rgba()`, at less strength
> than the violet, since they are paler; on the light theme in their deeper ink.
> A card's edge on the scene has a token of its own (`--card-edge`), the mood's
> line with the house accent. `inks.test.ts` holds each to about the violet's
> strength in all eighteen looks, and finds a violet written out anywhere else.

### B. The cards

**F8 ✔ One engraved plate, in two sizes** (M; builds on S6, S16, S19). Scooped
corners, a double hairline, his gold (`#D9B46A`, and `#855A08` on light, at 60%
strength or more, since the 32% first proposed is a muddy 2:1), and 92% opaque
fill so the words hold over a richer scene. Main figures go up to 40-44 px. A
*small* size drops the drawings first and keeps the facts, for short screens. It
is static CSS with `corner-shape: scoop`, which this PC's WebView2 has; older
ones show round corners. Gold needs a token of its own for each mood and theme,
since today it is only the ink mood's line colour. The corners look right at 125
and 150% scaling. *Touches:* PR 13's quiet cards and plan 24's question 5.

> **Built 2026-12-27** (`widgets.css`, `measure.ts`'s `largeOnes`,
> `--gold` and `--gold-line` in `inks.css`). Which size is worked out card by
> card, from where it is and what is round it, so no card is drawn over another
> for being large. A screen 709 px tall or more and wide enough for two columns
> of large cards has first places with room for all five, unless a card was
> placed before there were large ones: then the rest stay where they were round
> it (`cards.spread`). The gold on light is `#7C5306`, a shade darker than proposed,
> which holds 4.5:1 with a black scene behind the plate. A sixth switch in
> Layout, *Drawings on the cards*, keeps them all small. S6's fill and edge are
> done with it, S16's heads on the cards, and a clock among S19's sigils.

**F9 ✔ Show or hide each card first** (M; this is R12, planned and not built).
New cards and larger ones aren't fair until any of them can be turned off, and
until the agenda and inbox can show times and counts only.

> **Built 2026-12-27** (`settings.cards`, `sections/Layout.tsx`). A switch for
> each of the five, all on. *His note only* on his desk, *Times only* on the
> agenda (each until when), *Count only* on the inbox. A hidden card isn't asked
> of the brain, so nothing of Google is read for it; the clock always is, since
> the others go by its zone, and the weather while the study's window shows it.
> Each row says how its card stands, in place of the one line for all five. The
> tour says when the cards it would ring are hidden.

**F10 ✔ Weather: one useful sentence and the next twelve hours** (M). "Rain from
about nine", or "No rain likely", since a forecast can't promise dry. Under it
is a temperature curve, with rain bars only when there is rain. The sentence is
written by code, not by the model. The chance of rain that Open-Meteo gives is
for the hour *before* its time, so the sentence takes one hour off. One set of
eight to ten weather sigils serves this card and the scene, with a plain one for
a code it doesn't know.

> **Built 2026-12-27** (`widgets.py`'s `parse_hours`, `forecast.ts`,
> `shared/weather.ts`). The brain sends fourteen hours; the page says and draws
> twelve, by the clock's time, so both hold between its quarter hours. "Rain
> from about nine" from 50%, "Perhaps rain about nine" from 25% or where
> the forecast's own code has some, "Rain until about four" while it falls.
> Snow, thunder and freezing rain are said as such, and what falls turning to
> another of them: "Rain, then snow about ten". On a large card the town
> has the head to itself, or a long name was cut. Needs a brain with this in it;
> with an older one the card has no sentence and no drawing.

**F11 ◐ Clock and agenda as small drawings** (S). The clock gets the day's
length, where the sun is in it, and the true moon. The agenda gets a ruler from
now to midnight with each event at its real length, and "in 40 min" in large
type. Event ends already reach the page and are used only to drop finished
events (`src/wallpaper/widgets/text.ts:298`). When the clock's zone and the
weather's town differ, the day's drawing is left out.

> **Built 2026-12-27** (`day.ts`, over F2's `sky.ts`). The arc is the sun's own
> height through the day, taller in summer; a rise and a set are said to five
> minutes, since the place is known to the nearest degree. "In 40 min" is by the
> clock face's minutes, to five from an hour and to the hour from three; "until
> 4:30 PM" when only the last is under way, "more later" where the brain has
> more events than the five it sends and none of those is to come. With the weather's card hidden in
> the Quiet scene no weather is asked for, so the clock has no day on it.

**F12 ✔ A wax seal and a calling card** (S). The unread count is pressed into
wax, and with nothing unread there is no seal. His note comes first on his desk,
as a calling card: a dark plate with a gold edge, and parchment only on the
light theme. The gallery shows parchment, but on a dark desktop pale paper would
be the brightest thing there all day. The words always stay beside the ornament.

> **Built 2026-12-27** (`Seal` in `Widgets.tsx`, `--wax` and `--note-paper` in
> `inks.css`). On large cards; a small one has the words alone. No seal once the
> count isn't fresh, either. Parchment is a shade darker than the light card it
> lies on, so it isn't the brightest thing there.

**F13 ◐ Ink that dries** (S). A new fact has a mark beside it in the accent
colour, which fades in two steps over six seconds. Nothing slides. It says "this
changed" without a loop. The accent must stay off the small words themselves:
the brand violet is only 3.3 to 3.9:1 on dark cards.

> **Built 2026-12-27** (`ink.ts`; `mount.tsx` keeps the time). A small lozenge
> in the card's margin, whole for three seconds, an outline for three more, by
> two timers. By the fact: an event, a mail, his note, an exchange, the weather
> when it is another. Nothing by a card's first word, by a new day's agenda, or
> for what only comes into view because the one above it has gone. Past the
> brain's count of 25 the two can't be told apart, so then only a mail on top of
> one that was there is marked. While
> nothing is new, no timer runs.

**F14 ◐ New cards, all off until you want them** (M each).
1. **Bells:** what he will remind you of next, and the last one if you missed
   it. The most useful of the three. Needs F9, since reminder words would be on
   the desktop.
2. **The day's omen:** today's card from the deck (F35). It is the same one he
   draws for you on Discord if you have linked the two.
3. **Tyria:** the vault's daily as pips and the time to reset. It would look at
   your Guild Wars 2 account by itself every so often, which nothing does today,
   so its switch must say that.

> **Built 2026-12-28** (`bells.py`, `gw2_card.py`, `widgets.py`, and on the desk
> `widgets/`). Off, each says in Settings what it is, and Tyria's that he then
> looks at the account by himself every fifteen minutes; no more that day once
> the reward is claimed, and none while no desk has the card on. *Bells* keeps
> the last reminder in memory only: it goes when one of its buttons is pressed on
> Discord, and after half a day. Its words can be left out, as the agenda's can.
> A large *Omen* has the card's picture, 14 to 20 KB sent once a day; `/oracle`
> now goes by whom the asker is linked to, so the two agree. None has a node on
> his circle, whose ring has five. They sit under the inbox, and all eight stand
> apart on a screen from 1280x720 up.
>
> **Since, at the owner's asking (2026-12-28):** *Tyria* opens, at a click on it
> or in Settings, with the day's objectives and the week's. The page takes no
> input, so the click is the mouse hook's to see (`hook.rs`); it never keeps it
> from Explorer, and asks Explorer first whether an icon was picked. He looks
> until nothing of the week is left to claim either, not the day's reward alone.
> The same day, at their asking again, the first five cards open too, each with
> what it leaves out shut (`desktop/README.md`, *The study scene*); the bells
> and the omen have nothing more to say.

### C. His mark, Settings and the first run

**F15 ◐ One mark everywhere** (M; this is S1, corrected). White on the brand
gradient: the bow tie alone at 16 and 20 px, the tie in its ring from 24 px, and
his six marks round it from 48 px. Tried at real size, the ring turned to mush
at 16. The tray icon says more: no tie when he is hidden, a stroke when the
microphone is off, today's amber dot when his brain is away
(`src-tauri/src/tray.rs:218`). While models or an update download, the taskbar
button fills; the shell can set that itself. Pillow always sorts an icon file by
size, so the script writes the file by hand to put 32 px first, and the tray
picks a size for the screen's scale. That also cures the stretched tray icon.
*Touches:* plan 24's question 1, still open.

> **Built 2026-12-27** (`art/build.py`, `tray.rs`, `taskbar.rs`, `FMark.tsx`),
> which answers plan 24's question 1. Where it differs from the text: the six
> marks go round the ring from 64 px, as at 48 they were mush. While
> hidden, 16 and 20 px show a plain ring, having none of their own to take the
> tie out of. The microphone's stroke is white and cut out of the tile, with no
> dark border. In the pages the tile is in Settings' title bar and the tour's
> panel, and the disc, which follows the accent, in About and at the head of the
> first run. The taskbar's button fills for his voice, his hearing and his
> Google parts too, and with two at once shows the one further behind.

**F16 ◐ One place for all motion in Settings** (S). Before the pretty parts, the
rule and its test: nothing moves at rest, except key capture and loading, by
name; changes take at most 300 ms; three ceremonies (opening, changing colours,
summoning) at most 900 ms; and nothing animates for a keyboard press. One trap
found: the *Functional* setting doesn't reach view transitions
(`src/divora/components.css:272`), so that rule must name them.

> **Built 2026-12-27** (`src/control/motion.css`, `moving.ts`,
> `tests/motion.test.ts`). All that moves in the window is in that sheet and that
> module, and the test reads every other sheet and module the page loads. Of what
> goes on by itself only key capture is there: nothing that loads moves. The
> lifted `components.css` is left without its transitions, so other pages may
> have it (plan 24's S12). Whether it was a key is told by an attribute on the
> page, set as one is pressed and gone once the pointer moves. The gate for the
> pages over the desktop refuses a view transition too now.

**F17 ◐ Pictures where today there are words** (M). Scene, mood and accent are
chosen from small pictures of the real thing, drawn by the same code as the
scene. Picking one spreads the new light from that picture across the window in
450 ms. The same row serves the first run's look step. The controls stay
ordinary radio buttons underneath. The looks you aren't wearing must be read
from the stylesheet, not copied, so that the pictures can't drift.

> **Built 2026-12-27** (`looks.ts`, `Pictured.tsx`, `moving.ts`'s `spread`). A
> picture has its look's tokens on itself, so what is in it (a card's plate, his
> mark, a switch) is drawn by the page's own CSS. A mood's shows the quiet scene
> with a card on it, an accent's his circle seen closer, and *Which scene* the
> room at dusk or the quiet one. They are drawn once each, as they come near what
> shows: 51 ms for all eight on this PC. 450 ms is at *Rich*; *Ambient* takes 270.
> Light and dark spread too, though that row stays in words. In the first run
> *Keep his study or your wallpaper* stays in words as well: there is no picture
> of a wallpaper of yours.

**F18 ✔ His name bar shows how he stands** (M; builds on S1, S9, S10, R4). His
face as a drawn disc, one line ("On duty, on this PC"), and one button that fits
the moment. Ring whole and tie lit: connected. Ring dotted: starting. Ring
broken: can't reach his brain. The same states as the tray, so you learn them
once.

> **Built 2026-12-27** (`bearing.ts`, `NameBar.tsx`, `FMark`'s `stands`, and one
> small command of the shell's, `ask_him`). The button is *Ask him…* while all is
> well, *Show him* while he is hidden, *Try now* or *Start it now* while his brain
> is out of reach, and *Enter it* or *See why*, which go to Settings › Brain, when
> it refuses him. The tray's other two signs are on his face as well: no tie while
> he is hidden, a stroke while the microphone is off. In the first run the bar
> says nothing of trouble, as each step has its own word on what is missing: his
> ring is dotted until he is on duty. The window's buttons have sigils, and Close
> goes red under the pointer (S9).

**F19 ◐ The first run draws his circle** (M; builds on S15). Each step is a mark
on the ring. Finishing one lights it, with a thread to him. At *Summon Fritz*
the ring closes, the window goes, and he appears on the desktop and bows, which
he already does the first time he is seen. Any key skips it. The named list of
steps stays as the real control. There are four steps or up to eight, so the
marks are worked out, not placed by hand. On a narrow window the rail is 56 px
and the ring is left out. If someone kept their own wallpaper, the last line is
one that is true for them too.

> **Built 2026-12-27** (`StepRing.tsx`, the wizard's rail, `moving.ts`'s
> `played`). The marks are the sections' own sigils from Settings. The ring draws
> itself as the first run opens (700 ms) and closes in 800 at *Rich*; at
> *Functional*, or for a key, there is nothing to wait for. The rail is 260 px
> from a 900 px window up, 220 under it. A section's own heading is no longer
> said again under its step's (S15). The last line needed no change: *Summon him,
> and he appears on your desktop* is true whichever wallpaper there is.

**F20 ◐ What he promises, on one page** (M). The first run's last step becomes a
single document: what is ready, three true promises, and *What leaves this PC*.
That list must be complete or not there at all: Discord, web searches and pages
read, weather and the town search, Google and Guild Wars 2 if linked, update
checks, and downloads of models and voices. A test ties it to the tools, so a
new one can't be forgotten. A small card in About says how long he has been in
your service, where the first day is known.

> **Built 2026-12-27** (`WhatLeaves.tsx`, `leaves.json`, `firstRun.ts`'s
> `promises`, the shell's `first_day`). The list has twelve entries: besides those
> above, his models where they are elsewhere, commands he runs for you, what a brain of your own is set to, and the
> pages your browser opens. It is a fold, but its one line names all twelve before
> it is opened, and About has it for good. `tests/test_what_leaves_this_pc.py`
> asks for every tool, address and library that can reach outside. What a library
> does by itself it can't see: `unstructured` reported to its makers each time a
> Word or Excel file was read, which the review found, and is off now. The first
> promise is made only where it is known to be true; else it says that you run
> his mind. The first day is when his folder in `%APPDATA%` was made. Settings ›
> Google said that nothing goes anywhere but Google, which wasn't so for what he
> answers on Discord, nor for models on another PC: it says so now.

**F21 ◐ Small finish** (M). Settings' five groups get a hairline and their sigil
in the margin. Notes about something wrong look like his notes and say the plain
sentence first. The tour's panel gets the card's frame (S12 first).

> **Built 2026-12-27.** The sentence is found, not written anew: a note is cut
> at its first colon where what stands before it says something went wrong
> ("Couldn't open his log:"), or after its first sentence, and no word of it
> changes (`control/notes.ts`). S12 needed no split: since F16 the lifted sheet
> holds nothing that moves, so the panel loads it as it is. The cards' second
> edge and its marks are now in one sheet both load (`shared/plate.css`), and
> his layer over the lifted controls moved to `shared/fritz.css`. The groups'
> marks show from a window of 980 px, where there is a margin; the hairline
> always. *Him* has his own mark, not a sigil.

### D. Discord: his identity

**F22 ✔ Violet you can see, and gold that means something** (S). The stripe on
his cards is `#5B3F30`, which is 1.3:1 and 1.8:1 against two of Discord's dark
grounds. Use `#8B6EF8` for ordinary cards, and gold `#E9B14C` for something
finished or won. Never a third: errors stay plain text, and red lives only
inside the seal for a refusal. Gold is 1.9:1 on white, so it stays inside a dark
seal or on a card's edge. One small module holds them for `bot_commands.py:69`
and `relay_format.py:37`, with the test that was thought to exist. Relays are
recognised by their footer, so their colour is free to change. The web admin
page keeps its brown until you say otherwise, so the comment that ties them
changes too.

> **Built 2026-12-27** (`discord_colours.py`), the violet alone. *The gold waits*
> for a card that says something is finished: there is none yet, and a colour
> nothing uses would be a colour nobody has checked. The card for a server event
> had no colour at all, and has the violet now.

**F23 ✓ His face as his picture, and a banner with tonight's moon** (S, then S).
The avatar is his ringed bow tie with his six marks round it. At 32 px the ring
and tie still read and the marks become a glow. You upload it once in Discord's
portal, and the bot never touches it. One thing changed while I checked it: the
spire's faint crossbar vanishes at that size and leaves a bare up arrow, which
is close to the Tyr rune, on the ADL's list of hate symbols. In a public picture
its crossbar is drawn at full strength, and the moon sits on top. The same goes
for the rose window and the banner. The banner shows him in gold line before a
circle with the real moon. Eight ready-made pictures, about 1 MB in all, are
swapped every 3.7 days. Everybody's bot is their own, so this is a button in
Settings with a preview. It keeps the old banner to put back, never replaces one
you put there yourself, and changes nothing at start.

> **The avatar built 2026-12-27** (`discord_art/avatar.png`, 1,024 px, 210 KB),
> with the crossbar at full strength and the moon on top, which a test holds it
> to. The README says where it is put up.
>
> **The banner built 2026-12-27** (`discord_banner.py`, `art/banner.py`), eight
> pictures of 1360 × 480 px, 1.23 MB in all. He is drawn from his own model
> (`art/him.py`, which F39's figure cards can use as it is), one hand held flat
> beneath the moon, like a tray. The phase is worked out here (`almanac.moon`),
> right to within an hour against the US Naval Observatory. *His banner* is in
> Settings › Discord, whoever runs his brain. *See it* shows tonight's, and it
> goes up only once you say so twice. Before each change he looks whether the
> one that is up is still his: if you have put up another since, he leaves it be
> and stops. What was there before is in `fritz.db`, and *Take it down* puts it
> back. Discord says nowhere how often a banner may be changed, so after a no he
> waits a day.

**F24 ◐ His own seals in place of stock emoji** (M). A dark disc with a violet
rim and one of his sigils: a tome while he consults the library, a bell on
reminders, a tick or cross on results. Discord lets a bot keep 2,000 of its own,
and no server has to allow them. The dark disc matters, because bare violet
marks wash out on Discord's light theme.

- About twenty first. The coins, dice and cards come with the features that use
  them. A dozen sigils must be drawn; the rest exist.
- They keep in step by themselves. At start he fetches the list once, compares
  it with a small table, and adds what is missing. A redrawn one gets a new name
  and the old one stays for a while, since old messages point at it. A failure
  never delays his start.
- Two traps. A half-finished answer is recognised after a restart by its status
  line (`discord_turns.py:153`), so that check must know both forms. And
  anything he reads back must turn `<:name:id>` into its name before the model
  sees it.

> **Built 2026-12-27** (`discord_seals.py`, `discord_art/`), 24 of them. Where it
> differs from the text: the reminder itself has no bell, as a phone's
> notification would begin with ":bell:"; the line it leaves behind has one when
> it is put off, and a tick when it is done. In a direct message a phone may say
> ":fritz: Mister Fritz is thinking" of a question just asked there, which is
> left at that. The old drawing of a redrawn one stays for good: 2,000 is far
> off, and old messages point at it. A third trap turned up. A seal that was
> deleted in Discord's portal while he runs stands by its name in a text, but on
> a button it has Discord refuse the whole message: that would have been every
> answer of his. So such a message is sent once more, with stock emoji.

**F25 ◐ A status that knows the moon** (S). "At your service", and on their
nights a line for the full moon, the solstices and the equinoxes. Nothing that
follows your hours or your sunset, which would tell every server roughly where
you live. *Waking up*, *Attending to somebody* and *Indisposed* never change.
His cards keep one colour all year, because gold already means "finished". Built
with F6's table.

> **Built 2026-12-27** (`almanac.py`, `discord_status.ON_ITS_DAY`), before F6 and
> without its table: he works the days out himself, within 5 minutes of the US
> Naval Observatory's full moons and 14 of its seasons. Each lasts from twelve
> hours before its moment to twelve after, for everybody at once, so it is a day
> and not a night, and says nothing of where he runs. F6 can use the same module.

### E. Discord: answers

**F26 ✔ One card kit, each card with a plain twin** (S-M). A heading with a
seal, the body, one row of buttons at most, one small line. The same strings
also make a plain message, sent when Discord refuses the card or it would be too
large (38 parts, 3,800 characters or 9,000 bytes). Three things come first or
with it:

- `discord_answers.say` must clear the old text when it edits an answer into a
  card. Tried offline with discord.py 2.7.1: without that, his "Queued" line
  stays and Discord refuses the edit.
- `discord_reading._written` must read cards.
- Never mix a button that survives a restart with an ordinary one in one
  message. When such a message times out, the first kind stops working
  everywhere (discord.py issue 10560, reproduced). That would silently break the
  relay's buttons.

What must reach somebody's phone stays a plain message, because card messages
send an empty notification today (Discord's issue 7854). Refusals and errors
stay plain too. *Touches:* plan 23's "not taken" on Components V2, for answers
somebody asked for. Streamed answers and relays stay as they are.

> **Built 2026-12-27** (`discord_cards.py`). The view that changes a card on a
> press, puts it up in words where it is refused, and takes the buttons away when
> their time is up is in the kit too, as every card needs it.

**F27 ◐ Reminders you can answer** (S-M). Under the words: *Done*, *In 10
minutes*, *In an hour*, *Tomorrow at 9*. A press turns the message into one
quiet line. The best value in this half. One-off reminders are already posted
word for word with no model turn, so a snooze reads the words back, less the
mention and any "this was for" note, and calls `schedule_once`
(`scheduler.py:920`). Only the person it was for may press. A reminder too long
for one message has no snooze. The same reminder also rings on every connected
desk, so either copy closes both, and a snooze rings once in each place.

> **Built 2026-12-27** (`discord_reminders.py`). Where it differs from the text:
> - *Neither copy closes the other yet.* Nothing the brain can say to a desk takes
>   a reminder away, so that needs a new word between the two and a new version
>   of the desktop app. A snooze does ring once in each place.
> - *One too long has no buttons at all,* not even *Done*.
> - *Tomorrow at 9* before five in the morning is the morning to come.

**F28 ◐ Guild Wars 2 answers as ledgers** (M, then M). First `/gw2 vault`,
`today` and `wallet`: a heading with when it resets, sections parted by thin
rules, seals for done and open, and what is left to do instead of every line.
Then `/gw2 legendary` with a drawn plate: his circle with one arc for each part,
and the five nearest things to get beneath it.

- The makers return rows beside their text. The model reads that text, so it
  must not change by a letter.
- The middle of the plate says "1 of 4 parts in hand". An overall percentage
  would count one precursor like a stack of ore.
- When its time is up, `_GW2Under` must send the card again without its buttons.
  Clearing the view, as now, would leave an empty message.
- Pictures use the fonts in `admin_static/fonts`, which ship with him. About 60
  ms of CPU and 40 KB each, with nothing extra asked of ArenaNet.

> **Built 2026-12-27** (`gw2_ledgers.py`, `discord_ledgers.py`,
> `discord_pictures.py`). Where it differs from the text: `admin_static/fonts` is
> empty in the repository, so his headline font has a copy in
> `discord_art/fonts`. The five nearest are those with the largest share in hand.
> *The whole plan* stands under a legendary's card and shows every line as
> before, to whoever presses. Three seals are new: open, dice and cards. A plate
> takes 26 ms and 59 KB.

**F29 ◐ Library answers that name their source** (S). `/lore` ends with "From
Boiler manual.pdf, page 14" and a button that shows you the passage. The lookup
already returns both. The prompt's own rule to cite inline goes when the footer
comes, or he would say it twice. The question must be escaped before it becomes
a public heading, or a typed link would read as his.

> **Built 2026-12-27** (`library.py`, `front_desk.Lore`). His model has the
> sources too, as a last line he didn't write, and what it cites in the text all
> the same is taken out. An answer that begins with "I don't know" names none.
> Asked of the real model that day, of two small made-up files: the right
> answer, file and row each time, and no source where they say nothing.

**F30 ◐ A front desk: `/help`, `/health`, `/about`** (M). `/help` opens with
three things people really ask and a menu of topics. `/health` says "I am quite
well" and then lists his mind, voice, pictures and reminders in plain words,
each from a check that exists, with the figures behind a button. `/about` has
his picture and ArenaNet's notice, which is in no command today. *Touches:* plan
23's "embeds do the job". With it, small lines get his voice: nobody should read
"Here is your file!" from a butler.

> **Built 2026-12-27** (`front_desk.py`). `/help`'s topics are made from the
> commands he has, so a new one is told of by itself. ArenaNet's notice stands in
> `/about` while his Guild Wars 2 commands are on.

### F. Discord: something to play

Every game follows the same rules: code rolls, deals and scores with the
system's own randomness; no stake, currency or streak; every picture's words are
also in the text; and whatever is kept for a person is covered by `/forget all`,
`/export` and `merge_identity.py`. No remark from the model on a roll either. A
short prompt of another kind pushes his long one out of memory, and the next
person to speak waits about four seconds. A bank of written lines does the job,
about one time in five and never the same one twice running. A weekly table
would know them by heart otherwise.

**F31 ◐ `/roll`** (M). `1d20+7 adv; 1d8+4 slashing` shows every die, the dropped
ones struck through, and the total in bold. *Again* adds a line and never
overwrites, so no roll can be hidden. His own small parser speaks the notation
people know from Avrae: keep, drop, reroll, explode, Fate dice, success counts.
It also replaces the model's `roll_dice` tool (`agent_tools.py:421`), so the two
can't disagree. A drawn die appears for a natural 20 or a small roll, at 8 to 28
ms each. Saved rolls and a chart of your luck come after.

> **Built 2026-12-27** (`dice.py`, `discord_games.Rolls`): the parser throws as
> it reads, and what it can't read it says, rolling nothing. A card holds ten
> throws, and the next is on a new one. His tool takes the notation as one
> string and gets the sums done: asked in sixteen ways that day, the real model
> threw the right dice each time, once it was told of the exploding ones. A
> bare `>8` is refused, as the books differ on whether an 8 counts. Saved rolls
> and the chart aren't built.

**F32 ◐ `/draw`, mended and dealt as a hand** (S for the mending, M with faces).
First the fault with three Jokers, and decks kept in his database, with an
expiry, so that a restart doesn't end a session. Then the hand as one picture,
with the tally in words and *Draw one more* and *Reshuffle* under it. Your house
rules stay exactly as they are. Only the deck's owner may press.

> **The mending built 2026-12-27** (`cards.py`): any number of Jokers counts, and
> a deck is kept for forty days after its last draw.
>
> **The hand built 2026-12-27** (`discord_games.Hand`). Nothing is ever taken out
> of a hand: where the deck ran out or was shuffled anew, the line of names says
> "a new deck", and the next card comes after it.

**F33 ◐ The daily lock** (S-M). One small puzzle a day for everybody: find four
sigils of seven, in order, in seven tries. Each try answers "2 in place, 1
elsewhere". It is Bulls and Cows, an old folk game, with none of what the New
York Times claims for Wordle. In 1,500 simulated games a careful player needed
4.5 tries on average and never failed; one who forgets a third of the clues
still opened it 92% of the time. *Show the room* adds one line with no spoilers.

> **Built 2026-12-27** (`daily_lock.py`, `discord_games.Lock`). No sigil comes
> twice, so there are 840 locks. The day's is drawn by chance when it is first
> asked for and kept, as anybody could work out one made from the date in code
> that is public. A try somebody made before costs nothing.

**F34 ◐ One post, where a server manager asks for it** (M). `/almanac here`
switches on one silent post in one channel, daily or weekly. There is only ever
one: he replaces the last. After eight weeks it asks to go on, and lapses if
nobody answers. Every post has *Stop*. What it can hold:

- *The week:* the moon, a solstice, and the server's own events. He gets no word
  of event changes, so he asks Discord as he posts, and leaves out events from
  channels that not everybody there can see.
- *The Tyria board:* today's fractals, bounties and dailies, tonight's world
  bosses in each reader's own time, and *Count me in*. The game's day ends at
  00:00 UTC, which is early evening in the US, so the board turns over just
  after that and shows the new day as "tonight".

*Touches:* plan 15 keeps Guild Wars 2 away from people without a key. You
allowed this one exception.

> **Built 2026-12-28** (`discord_almanac.py`, `tyria_board.py`), as planned.
> What the plan left open:
>
> - The week comes on Mondays, the board daily, both daily, at 00:12 UTC:
>   ArenaNet's list lags its day by some minutes. If it isn't to be had then, he
>   looks again until 00:27 and goes without.
> - One in a server, wherever it is; asked for elsewhere, it moves.
> - The bosses' times are the wiki's, written into the code: the game's API has
>   none. The three that need many hands have all their times, the ten others
>   their first and how often they come.
> - It is a table of F36's, whose time is up when the next is due. So it survives
>   a restart, and comes once, however long he was away.
> - *Go on* is for anybody there, *Stop* for those who manage the server and
>   whoever asked for it.

**F35 ◐ `/oracle`: the 22 old cards in his own hand** (L with its art). You
chose the traditional 22, from The Fool to The World, which people already know
how to read. A card a day, the same all day; three for a question; or five laid
as a table, with a covered dish whose lid you lift. The written meanings show
without the model. *Have him read it* is a button, and if you sit in a voice
channel he says it aloud.

- The faces are drawn by code in gold line on violet. About ten are sky or
  objects and come easily. About nine are a figure, and that figure is him,
  posed from his own model. The rest are recast as what code draws well: the
  lion and the Moon's dogs as constellations, the Lovers as two pairs of gloves,
  the Devil as his empty coat on a stand. The gallery shows two and the back.
- Every picture is ours. The names are centuries old and free, but nothing is
  traced from the Rider-Waite pictures, and that name isn't used.
- Five first, then stop for your eye. The deck comes to about 0.9 MB.
- The card of the day is dealt without putting cards back: your own order of the
  22, shuffled anew every 22 days. Drawn by pure chance, it would more likely
  than not repeat by the sixth day. The order comes from the date, the person
  and a small secret in `fritz.db`, which doesn't exist yet. Neither the card
  nor the question is kept.
- The moon may tilt how often a card comes reversed, and the small print says
  so. That never touches `/draw`.
- Card names are always in the text. On a phone, three cards in one picture
  leave their printed titles about 5 px tall.
- Readings stay light: nothing that sounds like advice on health or money.

> **Built 2026-12-27** (`oracle.py`, `discord_games.Oracle`), to the plan but
> for this:
>
> - The question is typed in a form that opens after the command, and not in the
>   command: whether others can see what somebody typed in one that was answered
>   to everybody, no page of Discord's would say.
> - A question that is none for cards gets none. Asked in one go to sort the
>   question and to read the cards, the real model read somebody who wondered
>   whether anybody would notice they were gone a cheerful fortune. So he is
>   asked what kind of question it is by itself, before a card is dealt, and
>   until he has said so nothing is there for the channel to see. Of 68 that day
>   he found all 28 that were somebody in danger, in three languages, and none of
>   the 32 harmless ones, raids and dying phones among them, was taken for one.
>   They alone are told of a helpline; health, money and the law are sent to
>   somebody who knows. The plainest words are answered in code. Where he is away,
>   whatever may be one is taken for one.
> - The meanings go to anybody, so none may wound somebody who grieves or
>   despairs: the review found seven that could, and they are written anew.
> - His reading is one call after the prompt he has already read
>   (`mister_fritz.aside`), so nobody waits longer for it afterwards. It takes one
>   to two seconds. It is in no conversation, and nothing of it is kept.
> - Three cards are the least with a question, and one the least without.

**F36 ◐ Games for the table** (M each, in this order). They share one table: a
row in the database, buttons that survive a restart, and an end by itself.

1. **Which of you is Fritz?** He puts a question, everybody writes an answer in
   private, and his own is hidden among them. The only game that needs him: one
   short call, told the question and never what people wrote.
2. **Where in Tyria?** A painted piece of the map and four names. ArenaNet's map
   does cover Cantha, Janthir and the newest zones, whatever the wiki says.
3. **`/initiative`**, one message that keeps the turn order.
4. **The Butler's Cups**, liar's dice, and **The Ritual**, a word guessed
   together against a filling circle. Any bot has these, so build them only if
   your servers ask.

> **Built 2026-12-28, the first three** (`tables.py`, `discord_table.py`,
> `discord_parlour.py`, `tyria_map.py`). What the plan left open:
>
> - *Which of you is Fritz?* is `/whoisfritz`. He is told the question and one of
>   several ways to write (offhand, in three to six words, with dry understatement),
>   as his own voice would give him away at once; an answer that names a butler or
>   runs long is asked for again, twice. All answers are shown in small letters with
>   no full stop, so that nobody's typing tells. Who wrote what is told at the end.
>   With one answer beside his there is no game.
> - *Where in Tyria?* is `/whereintyria`, for anybody, key or none. Its 71 zones and
>   their places are a file built once from the game's API
>   (`scripts/build_gw2_zones.py`); the pieces of the map are asked for as they are
>   needed, and one that shows only sea or is bare is drawn again. The other names
>   are of zones near it. The newest three, which the painting leaves bare, are out.
> - `/initiative` takes `+3`, `17` or any roll. *Next turn* says in its id which
>   turn it follows, so two who press at once move it on once.
> - One game of a kind in a channel, and none where he can't see the channel: he
>   couldn't end it.
> - What people wrote is in `fritz.db` until the game ends, in `/forget` and in the
>   export.

**F37 ◐ Covers for the events he makes** (S, after F23). His circle with that
night's moon and the hour marked. Shown on the proposal too, since he promises
that what you see is what is made. If the picture fails, the event is made
without it.

> **Built 2026-12-28** (`art/cover.py`, `discord_events._cover`). A curtain is
> held back from the circle. No hour is marked: each reader's is another, and
> Discord writes theirs beneath. The hour on the picture would be his owner's.

**F40 `/watch`, a YouTube video together** (S). _Built 2026-12-28 with plan 29's
C5, with the plain link._ You asked for this after the
rest, so the checkers haven't seen it. He can't play the video himself (see "not
taken", 13), but Discord's own *Watch Together* can, and it plays in step for
everybody who is in it. `/watch <link>` answers with the video's link, ready to
copy, and a button that opens Watch Together. Somebody then pastes the link
there.

- The button is a plain link,
  `https://discord.com/activities/880218394199220334`. He needs no permission for
  it, it never runs out, and it lets nobody into the server. Whoever presses it
  needs *Use Activities*, which everybody has unless a server takes it away.
- **Tried on 26 December 2026.** He sent you that link and a server invite made
  for the same app (`target_type` 2), and both opened it. The link is the
  simpler, so the invite is only the second choice: it needs *Create Invite*,
  lets people in, and would have to run out.
- Still to see, with two people in a voice channel: whether the link starts it
  in that channel, for both. The invite names its channel. If the link doesn't
  bring them together, use the invite, and only for somebody who may make
  invites themselves.
- Discord lets such a link carry a word to the app (`?custom_id=`). Nothing says
  that Watch Together takes a video that way. It is worth one try, as it would
  save the pasting.
- Discord's limits: three hours at a time in a group, half an hour alone, then
  a ten-minute break. Nobody can sign in to YouTube there, so Premium doesn't
  count. No server boost is needed.
- It pairs well with the events he already makes: "film night, Friday at 8",
  with `/watch` when the time comes.

What it saves is small: pressing the rocket in a voice channel does the same.
Build it only if you would use it.

### G. Drawing it all

**F38 ✔ One art kit in the repository** (M). `art/build.py` draws every seal,
card, icon and banner from data with numpy and Pillow, which he already needs.
The sigils are read from `src/divora/sigils/Sigil.tsx`, so that stays their one
source (all 72 were read in a trial). A test redraws and compares, as
`tests/test_model_clips.py` does for his movements. The budget is 2 MB in the
repository.

*What everybody forgets:* the installed app ships only the modules named in
`pyproject.toml` and four folders (`scripts/build_brain_pack.py:104`). A new
picture folder must be added there, new modules must be flat files, the fonts
and their licences go with them, and the licence notice for his face goes beside
anything drawn from it. All of this belongs in the first art commit, with a
test, or it works here and not from the installer.

> **Built 2026-12-27** (`art/`, `tests/test_art.py`). It draws all of it in about
> four seconds, half a megabyte in the repository. 71 of the 72 sigils can be
> read: `eq` has knobs in the page's own colour. The marks no sigil had, fifteen,
> are in `art/design/marks.json`. The folder his code reads is `discord_art/`,
> and it goes with the installer.

**F39 ◐ Him, drawn from his own model** (M). A script poses `fritz.vrm` and
draws him as gold line on black in about a second, with no Blender. It suits
cards, the banner and `/about`. In the app he can stand there himself.
*Touches:* plan 18 and `desktop/model/README.md:291` keep pictures of him out of
the repository. You lifted that for finished pictures on 26 December, with the
all-rights-reserved notice beside them. Drafts and review pictures still stay
out.

> **Built 2026-12-27** (`art/him.py`, `art/deck.py`, `art/arcana.py`): the 22
> cards, their back and one under its lid, 0.86 MB together. He is on eight of
> them, posed in `art/design/poses.json`. Drawing the whole kit takes 25 seconds,
> and `python art/build.py --check` tells whether a picture is still what the
> code draws. In the app he doesn't stand there yet.

## Considered and not taken

1. **Colours chosen per server** ("livery"). Refuted: see the disagreements
   above.
2. **A framed `/gen`** with *Once more*. Refuted: `/gen` can't run in the
   desktop app or in your own set-up today, so nobody here would see it.
3. **A holiday avatar.** People look for his face. Changing it for six days a
   year isn't worth that.
4. **A moving avatar.** Discord freezes animated WebP, a GIF is 1 MB, and it
   says little more than the still.
5. **Chips, coins, balances or streaks.** Discord added a *Gambling* age label
   on 10 December 2026. Games without stakes stay well clear, and are kinder.
6. **Cards for reminders and relayed messages.** Their phone notification would
   be empty.
7. **Folding sections** (new in Discord this month). discord.py can't make them
   yet, and folded text counts against the same 4,000 characters. Wait for its
   release.
8. **A light that wanders for its own sake, parallax with the mouse, video
   loops, a 3D room, or a room that reacts to sound.** Each redraws the whole
   screen, needs input the page may not take, or listens all day.
9. **A random "eldritch script" on the scene.** Enlarged, it came close to real
   runes, some of which are used as hate symbols. His own six marks do the job,
   with the care F23 takes over the spire.
10. **The room waiting in the dark for your first question.** It reads as
    neglect.
11. **Soundboard, birthdays, welcome notes, recaps.** You ruled these out.
12. **A seal of the day as a fourth scene.** Lovely, costs nothing, and is new
    each morning, but three to choose from is enough. It could become a card
    back.

13. **Playing YouTube himself.** Looked into on 26 December 2026, at your
    asking.
    - *With the picture:* Discord gives bots sound and no video. The programs
      that manage it sign in as a person, which Discord forbids and closes
      accounts for.
    - *In an app of his own inside Discord:* those can't load YouTube's player.
      A developer wrote in November that Discord's support makes no exceptions,
      and that what Watch Together is allowed isn't open to others.
    - *Sound alone:* it would work, and his voice code could carry it. But it
      means taking the sound out of YouTube, which its terms don't allow.
      Groovy and Rythm were closed for that in 2021, and the tools for it break
      whenever YouTube changes something.

    F40 was built with plan 29's C5.

## What would tire you by the tenth day

The last reviewer read every idea with that question in mind. These rules are
now in the recommendations above:

- Sparks running along threads every few seconds. *Move only when something
  happened.*
- The room lighting up at every sign-in and reconnect. *Once a day.*
- Sigils that redraw themselves on each click in Settings. *They don't.*
- A quip on every roll. *One in five.*
- A changing status, seasonal seals and a turning banner all at once. *The moon,
  and little else.*

The engraved plate, the weather sentence, the agenda's ruler, his seals and the
reminder buttons aren't decoration. They tell you something every day.

## Your answers

On 26 December 2026, with the gallery to look at, you chose:

1. **Scene:** the study first.
2. **Pictures of him in the repository:** yes, with the notice.
3. **The deck:** the traditional 22, not his own household.
4. **His face as icon and avatar:** yes.
5. **The visitor:** yes, with its own switch.
6. **He may pretend to be a person** in "Which of you is Fritz?", and only
   there: yes.
7. **The Tyria board** where some have no Guild Wars 2 key: yes, once a server
   manager switches it on.

Smaller things I'd simply do, unless you say otherwise: decks survive a restart;
`/cards_remaining` and `/reload_deck` become buttons once the hand has them;
snoozes of 10 minutes, an hour and tomorrow at 9; no Guild Wars 2 item icons for
now; the web admin page keeps its brown.

## A suggested order

Slices of a few commits, each ending in something you can see. **If you want one
first step and no more, take H1 and the start of H3:** about eight commits, felt
on both sides, with no art to judge. The two halves don't depend on each other
and can be swapped freely, as long as H2 comes before anything drawn on Discord.

1. **H1 Quick wins on Discord:** the `/draw` fault and lasting decks, the
   colours and their test (F22), the status (F25), reminders you can answer
   (F27).
2. **H2 The art kit** (F38), the mark and tray (F15), the avatar (F23) and the
   first twenty seals (F24).
3. **H3 The ground for the scene:** the sky (F2), layers with a due list and
   stillness on battery (F1), the accent (F7). Then measure today's scene again,
   which should already cost less.
4. **H4 The study** (F3, F4), with the choice between it and "Quiet".
5. **H5 The cards:** show and hide (F9), the plate (F8), then weather, clock,
   agenda, seal, ink (F10-F13).
6. **H6 Cards on Discord:** the kit and its three fixes (F26), ledgers (F28),
   `/lore` (F29), front desk (F30).
7. **H7 Dice:** `/roll` (F31), the hand (F32), the daily lock (F33).
8. **H8 Settings and first run:** the motion rule (F16), pictures (F17), name
   bar (F18), first run (F19, F20), finish (F21).
9. **H9 The 22 old cards** (F39, F35): five cards, your eye, then the rest.
10. **H10 The board and the table** (F34, F36), and covers (F37).
11. **H11 The almanac and the rest** (F6, F5, F14), and perhaps the orrery as a
    second scene. *Built, F5 and the orrery last.*

Never needed, however pleasant: F5, F21, F37, F40, and the last two games of
F36. F40 stands alone and fits in anywhere.

A new desktop version is needed for H2's icon, H3 to H5, H8 and H11. The Discord
slices need only a restart of his brain.

## Decisions this would add

For [DECISIONS.md](DECISIONS.md), once you agree. The last number in use is 78.

- **79.** The study scene may be bold. This replaces "faint, like a watermark".
- **80.** The scene has a budget: half of what the scene of 26 December 2026
  cost, one small change at a time, one still frame that is complete without
  motion.
- **81.** He speaks unasked on Discord only in a channel where a server manager
  switched it on, silently, and it lapses.
- **82.** Games have no stake, currency or streak, and the model never decides
  one.
- **83.** What must reach a phone is plain text.
- **84.** Nothing on Discord follows your sunset, weather or time of day.
- **85.** Finished pictures of him may be in the repository, with the
  all-rights-reserved notice. Drafts stay out.
- **86.** On battery the scene holds still.

## Key sources

- **Scenes:** ambient displays, Skog, Ljungblad and Holmquist, InfoVis 2003
  (redirect.cs.umbc.edu, *2AmbientVis.pdf*); Mankoff's heuristics, CHI 2003
  (cs4760.csl.mtu.edu, *HE2.pdf*); Mark Ferrari's palettes through a day,
  http://www.effectgames.com/effect/article-Q_A_with_Mark_J_Ferrari.html; how
  Chromium joins damage,
  https://raw.githubusercontent.com/chromium/chromium/main/cc/trees/damage_tracker.h
- **Sky and weather:** https://aa.usno.navy.mil/faq/sun_approx,
  https://stjarnhimlen.se/comp/ppcomp.html,
  https://ssd.jpl.nasa.gov/planets/approx_pos.html,
  https://open-meteo.com/en/docs,
  https://www.imo.net/files/meteor-shower/cal2027.pdf
- **Cards and icon:**
  https://developer.apple.com/design/human-interface-guidelines/widgets,
  https://learn.microsoft.com/en-us/windows/apps/design/widgets/widgets-design-fundamentals,
  https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/corner-shape,
  https://learn.microsoft.com/en-us/windows/apps/design/style/iconography/app-icon-construction
- **Discord:** https://docs.discord.com/developers/components/reference,
  https://docs.discord.com/developers/resources/emoji,
  https://docs.discord.com/developers/resources/user,
  https://github.com/discord/discord-api-docs/issues/7854 (empty notifications),
  https://github.com/Rapptz/discord.py/issues/10560 (mixed buttons)
- **YouTube on Discord:**
  https://docs.discord.com/developers/activities/development-guides/growth-and-referrals
  (links that open an app),
  https://docs.discord.com/developers/resources/channel (the invite),
  https://github.com/discord/discord-api-docs/issues/1995 (no video for bots),
  https://github.com/discord/discord-api-docs/discussions/8725 (no YouTube
  player in other apps),
  https://support.discord.com/hc/en-us/articles/115002192352-Automated-User-Accounts-Self-Bots,
  https://support-apps.discord.com/hc/en-us/articles/26502500234519-Watch-Together-FAQ,
  https://www.youtube.com/t/terms,
  https://developers.google.com/youtube/terms/developer-policies
- **Marks:** https://www.adl.org/resources/hate-symbol/tyr-rune
- **Games:** https://github.com/avrae/d20 (dice notation),
  https://en.wikipedia.org/wiki/Bulls_and_cows,
  https://en.wikipedia.org/wiki/Liar%27s_dice,
  https://wiki.guildwars2.com/wiki/API:Tile_service,
  https://wiki.guildwars2.com/wiki/Event_timers
- **Delight:** https://www.nngroup.com/articles/peak-end-rule/,
  https://visualstudiomagazine.com/Articles/2019/12/20/santagate.aspx
- Plans 12, 14, 15, 18, 22, 23, 24 and 26, and [DECISIONS.md](DECISIONS.md), in
  this repository.
