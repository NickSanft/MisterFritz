# Mister Fritz — the desktop body

Fritz's body on the Windows desktop: a Tauri 2 app that talks to the brain
over the `/companion` WebSocket ([plan 14](../plans/14-desktop-companion.md),
[build plan](../plans/14-desktop-companion-build.md)). Windows only.

Today it is one persistent, transparent, never-focused avatar window with a
WebGL VRM in it, a control window (tray > Settings…), a tray, four hotkeys,
the prompt (*Ask Fritz*: Ctrl+Alt+F, a double-click on him, or his menu),
and a mouse hook that makes his body his to click, and opens a card. He hears you
while you hold push-to-talk (*His ears*) and answers aloud (*His voice*), and
his study is drawn behind your desktop's icons, with the brain's widgets on it
(*The study scene*). Installed, he can run his own brain (*The
brain he runs himself*) and fetch newer versions of himself (*Installing*).
Spike 0 proved the window ([docs/SPIKE0.md](docs/SPIKE0.md)).

## What it keeps, and where

Everything is in `%APPDATA%\com.divora.fritz\` (the tray's *Open Fritz's logs*
opens it):

| File | What |
|---|---|
| `settings.json` | The settings ([`settings.rs`](src-tauri/src/settings.rs)), saved as they change. A file that doesn't parse is moved to `settings.corrupt-<time>.json` and the defaults used; one that can't be read, though he tries for a second or so, is left alone and not saved over that run, and Settings says so. A change that can't be saved is tried again every few seconds, and Settings says so until it is |
| `companion.token` | The brain's `COMPANION_TOKEN`, saved by Settings › Brain ([`companion.rs`](src-tauri/src/companion.rs)). Never in the settings or a log, and given only to his own window |
| `startup.log`, `crash.log` | A line per start, stop and resume, and every panic. Kept across runs (the previous one as `.old` past 64 KiB): read these after a start that died |
| `logs\fritz.log` | This run's detailed log, started afresh each run |
| `diagnostics\foreground.log` | Spike 0's foreground logger, **off** unless `diagnostics.foregroundLog` is `true` (read at start): it writes other apps' window titles |
| `avatar\fritz.vrm` | The owner's model, if there is one and none was chosen in Settings (`avatar.vrmPath`) |
| `tts\` | His voice (Kokoro, espeak-ng, ONNX Runtime), about 137 MB (122 MB fetched), once Settings › Voice or [`scripts/fetch_voice.py`](scripts/fetch_voice.py) has put it there (*His voice*) |

A brain he runs himself keeps its things apart, in
`%LOCALAPPDATA%\com.divora.fritz\brain\` (*The brain he runs himself*).
The pictures he conjures go to a *Mister Fritz* folder in your Pictures
(*His speech bubble*).

A window of his that hasn't started within 10 seconds is closed: he opens it
once more by himself, and Settings › Fritz and `logs\fritz.log` say so. One
that Windows has no WebGL for (the 3D graphics he is drawn with) is closed at
once, and they say that; another would do no better, so he waits for *Show
him*.

He tells of the ways to reach him twice, once each, and only for something
you did (`tips.rs`, plan 22, R7). A lone click on him, which does nothing
else, has his bubble say that a double-click or the prompt's key asks him
something and a right-click brings his menu. The first *Hide Fritz* from his
menu has him say which key brings him back, and he goes 6 seconds later; a
second *Hide Fritz*, or the key, hides him at once, and Arrange or a tour
has him stay. Neither shows over a reply, on the tour or while he is quiet:
it waits for the next time. One you have shown you know (a double-click on
him, the key that hides him) is never told. `tips.click` and `tips.hide` in
`settings.json` say which are done.

While he is arranged, a card at the foot of his window says what can be done:
*Drag to move · corner to resize · Esc to set him down*. It keeps still, he is
dragged by it as by himself, and it follows *Text size*; at 200 px wide or less it
says only the last. A screen reader is told the same as Arrange begins
(plan 22, R35).

The hotkeys are `hotkeys.arrange` (Ctrl+Alt+A), `hotkeys.park`
(Ctrl+Alt+H), `hotkeys.prompt` (Ctrl+Alt+F) and push-to-talk's
`hotkeys.ptt` (Ctrl+Alt+V), registered at start and set in Settings ›
Hotkeys: click a key's field and press the new chord (Esc cancels). The number pad's keys are keys of their own (*Num5*), and a letter or a
figure is its key whatever your keyboard types with it; a mark that is on
another key there than on a US keyboard is refused
([`pressed.ts`](src/control/pressed.ts)). It is
bound the moment it is saved: checked (Ctrl and Alt together, or Win, or
F13 to F24 alone; no other action's key), taken from Windows, saved, and
only then is the old key let go, so a key another app holds is refused on
its row with the old one still working. A chord Fritz or another app
already holds does its job instead of reaching the field. Each row says
when the key set isn't the one working (it fell back to its default at
start, or Windows wouldn't give it), and *Default* puts the default back.
AltGr, on the keyboards that have it, is Ctrl and Alt together to Windows,
so Ctrl+Alt+A takes the ą of a Polish keyboard from every app. A key that
would type something on one of your keyboards says what on its row, and
*Use Win+Alt+A* beside it is one that types nothing (*Ctrl+Win+Alt+A* where
Windows or an app has the first); such a key is told of, never refused ([`altgr.rs`](src-tauri/src/altgr.rs), plan 22, R26). Adding Shift
is seldom a way out: AltGr+Shift+A is Ą.
Push-to-talk moved to a new key lets go of the microphone if it was open,
since the old key's release no longer reaches Fritz. A key edited into
`settings.json` by hand takes effect at the next start. Push-to-talk's was
Ctrl+Alt+Space until another app turned out to hold that: a
`settings.json` from before (its `version` 1) still saying Ctrl+Alt+Space
is moved to Ctrl+Alt+V once, at the first start; any other key is kept. His eyes follow the cursor while
`avatar.lookatCursor` is `true` (the default): on a VRoid export the eyes
turn, and on any model his head turns part of the way, which is what shows
on his own body.

His page also tells the shell where his body is on his window: a few boxes
round him, measured from the model itself, so a click on him can be told
from one beside him or in the room over his head. It is the shape only,
never anything about the pointer.

While he is on screen, or one of his cards that opens is, a mouse hook
(`src-tauri/src/hook.rs`) watches the mouse buttons across the desktop to
tell a press on his body, or on such a card, from one beside it. His body is his to the left and right buttons: a click there
never reaches the window behind him, while one beside him or in the room
over his head goes through as before.

Double-click him to ask him something: the prompt opens under the pointer,
its field where you clicked. Windows usually keeps the keyboard where it
was after a click on him, so the box asks you to click once in it ("Click
here to type…"), and its line names the prompt's key as it is bound
("…or press Ctrl+Alt+F"), which gives it the keyboard at once. A click
anywhere but in the box or on him, a double-click on him again (beside the
box, which covers where you clicked) or 20 s with no click closes it, and
the keyboard stays where you left it. On his menu, what you choose
decides: *Ask Fritz…* gives the box the keyboard, and anything else closes
it.

Right-click him for his menu, the tray's: it works by mouse, so the app
you were in keeps the keyboard, and a click elsewhere (or 20 s) closes it.
While he isn't connected to his brain, it starts with how his brain stands,
greyed out ("Can't reach his brain", "His brain is starting…"), then
*Reconnect* (greyed out with his window closed, no token, or the brain
Fritz runs on its way; *Restart his brain* once that brain has stopped or
failed) and *Settings › Brain…*. Otherwise its first item, *Ask Fritz…*, opens the box with the
keyboard in it (or gives a waiting box the keyboard). Its key stands
beside it, as those of *Hide Fritz* (or *Show Fritz*) and *Arrange Fritz…* beside theirs,
as they are bound now. Under *Ask Fritz…*, *Never mind* has him leave
off: the question he is answering is cancelled, his voice stops and his
bubble goes (the pointer over him doesn't bring it back). If he had done
something by then, such as set a reminder, that stands, and his bubble comes
back to say what it was. If you ask something else instead, he goes by it,
and it is in *What he said*. It is greyed out
while there is nothing to stop, and leaves a held push-to-talk and the tour
(which has its own *Stop*) alone. Esc in the box with nothing typed does
the same.
A click on a card that has more to say, where nothing but the desktop is
over it, opens it, and another shuts it (*The study scene*). Where two lie
over one another, it is the upper one's. The desktop has that click as well,
so one on an icon that lies over the card is the icon's alone.
The hook is in only while he or such a card can be clicked: never under a
fullscreen app or presentation mode, on the lock screen or with the display
asleep, nor, with no such card, while he is hidden or arranged or away at a
card. It keeps no record of where you
click (the log names gestures, never a point), ignores clicks a script or a
remote tool injects, and lets the middle button, the wheel and moves pass
untouched. Settings › Fritz › *Clicks on him* (`avatar.clicks`, on by
default) turns it off, and says so when it doesn't work; *The mouse hook*, in
Settings › Diagnostics under *Advanced*, says whether it is in, why not, and
the slowest answer it gave.

Both windows wear `settings.theme`: the mood (`ink`, `dusk`, `midnight`),
the accent (`brand`, `abyssal`, `ember`), dark or light, and the motion
(0 to 1: functional, ambient, rich), set in Settings › Appearance or the
tray's *Appearance* menu, and changed in both windows at once. *Same as
Windows* (`theme.theme` is `system`) is dark or light as Windows has its
apps, and changes when that does. It isn't the default: he is dark until you
choose. He takes a
tint from it, his outlines leaning toward the mood, and a rim light and his
glyphs' glow in the accent. With no motion, or while Windows asks for less (its *Animation
effects* switch) and *Keep his motion when Windows asks for less*
(`theme.motionUser`) is off, he moves only to blink and breathe, to speak
and to show his mood: no sway, no glance or tilt, his rings of glyphs don't turn, and his eyes stay ahead.
He is drawn 30 times a second while he answers, looks round, blinks or is
arranged, and 15 while he only stands there, a finished answer over his
head or not (`src/avatar/pace.ts`). That is halved again while Windows'
energy saver is on, or once nobody has touched the PC for five minutes
([`easy.rs`](src-tauri/src/easy.rs)); on battery alone he changes nothing,
and only his study holds still. He
bows as he first appears and as
you open his prompt, and leans in with a hand to his ear while you hold
push-to-talk (`src/avatar/acts.ts`). While he looks something up
he reads from a tome, and while he writes something down, a line of glyphs in
the air with a quill, until his next words. For your diary and your
reminders he takes his watch out of his vest's pocket, once, and puts it back.
While he makes a picture he conjures: a second pair of his gloves, see-through
and on no arms, traces a sigil in front of him, over and over. He snaps his
fingers to send them off and back when he leaves a note on a card (below).
His mood for an answer (*His face*, below) he shows with the rest of him too,
once an answer, as soon as he has put his work down: pleased, he bows a
little with a hand on his breast; alarmed, he starts back with both hands up;
weary, his shoulders drop. One that a tool cuts short he shows again after it,
and one you ask something else over he leaves. With no motion he does none of it, nor in a window
arranged too narrow for it.

Left alone, he has habits: he tugs a cuff straight, settles his cravat, has
his two rings of glyphs change places, or looks at his watch. One comes every
40 to 120 seconds, and never the same twice running, unless his window is
arranged too narrow for any other. He has them only with
*Motion* at *rich*, and leaves off as soon as you want him: while he has a
question of yours, or a bubble up, or is being arranged, he has none.

At *rich* too, faint wisps of smoke in the theme's accent rise beside his
cuffs and the ends of his coat's tails, curl, and fade
([`src/avatar/wisps.ts`](src/avatar/wisps.ts)); and the pull on his tails
wanders a few degrees over half a minute or so, so that they seem to breathe.
The wisps are drawn beside him, not on him, so his window, his hit shape and
his bubble take no notice of them. No edge of one moves faster than 15 of
your screen's pixels a second, wherever it is, so he is still drawn 15 times
a second while he only stands there (at half that, as energy saver has it, a
wisp goes two pixels at a time); and together they cover at most 15% of
his window, in *Settings › Model* too. A burst of them as he vanishes (below)
covers at most the rest, for half a second. A model
of yours has neither: they need his tails.

When, answering you at the desk, he leaves himself a note on his desk
(`desk_note`, in the main README's *Widgets*), he takes it there himself. A
ring flares on the study scene beside his desk card; he dissolves, a burst of
wisps rising from him and his glyphs drawing in to the middle of his face,
comes back beside the card the same way and looks down at it, and once the note
shows on it he lays it there: held up before him, laid down out toward the card
and pressed flat, his face's symbols flaring as it lands, and a ring opens
round the card itself (the tour's: [`study.rs`](src-tauri/src/study.rs)); then
he dissolves again and comes back home. If the note doesn't show within 3
seconds, he comes home without laying it, and the card is rung if it shows one
after all. His circle waits at home, faded, until he is back. Below *rich*
motion he fades out and in instead of dissolving, and with no motion he neither
goes nor gestures. While none of him is drawn, a click where he stood is the
desktop's. Ask him something, or hold push-to-talk, while he is away and he
heads home at once; so do Hide, Arrange, a change of scale, or anything else
the shell is unsure of ([`hop.ts`](src/avatar/hop.ts),
[`visit.rs`](src-tauri/src/visit.rs),
[`overlay_machine.rs`](src-tauri/src/overlay_machine.rs)).

He goes only where he can be seen to go: with the study scene on and the card
drawn on your primary monitor; with him on that monitor, at its scale and in
his place (not being arranged or hidden); the display on, no fullscreen app
over it, and room beside the card; and no window over the card, not even
Settings or his prompt. Otherwise he snaps his fingers where he stands, and the
desk's log says why, naming a window in the way by its class and process id,
never its title. The note is on the card all the same: it is rung where it is,
or, with a window over it, a line under his answer says *I've left a note on my
desk card, behind your windows*. That line is said with no motion too, when he
doesn't go and the study draws no ring. While he is quiet, with the study off,
or with the card not drawn, there is neither the ring nor the line. While his
window moves to the card and back it is cloaked (Windows still composes it, but
never shows it), so nothing of him flashes at the card before he is there.

Ask him to remind you of something and it shows in his bubble when the time
comes, with Discord or without; one that falls due while the PC sleeps or he is
closed comes when he is back, and says when it was for (the root README's
[Reminders at the desk](../README.md#reminders-at-the-desk)). A reminder made on
Discord shows here too, as well as in its channel, while the desk is connected.
Each comes with a look at his watch. He never says it
aloud, so it stays up for half a minute (a minute and a half at *His words
stay: Longer*, until you clear it at *Until I clear them*). It waits for the
answer he is giving, and for that to have been up long enough to read, but
no more than 100 seconds for a bubble held up (`src/avatar/reminders.ts`); and while he is hidden, under a fullscreen app or
behind the lock screen, it waits until he is back, and then says when it came.
One you talk over in its first three seconds comes back after. Of one that
repeats, only the newest waits. Those still waiting when the desk is closed are
gone.

While you are away from the keyboard (no key or mouse for a minute), a
reminder up stays up, and doesn't count as read; those that fire meanwhile
wait. When you are back they come together in one bubble headed *While you
were away*, oldest first, each with when it came, and with the one that was
up unless you had read it before you went. One that stayed up alone says
again when it came, if that was two minutes or more before. Those that
waited for a bubble while you were away, or fired while he wasn't drawn
(hidden, the lock screen, the display off), are gathered too. When his bubble
hasn't room for all of them the oldest come first, its note says how many are
to come, and those follow once it is gone. One too long for it by itself shows
its beginning, and says that the rest is in *What he said*. If Windows
won't give the last-input time, you count as there. The desktop app
reads only whether a key or the mouse has been used, from Windows' last-input
time, once a second, and tells only his window; after five minutes the
study's pages hear that they are to hold still, and not why. Nothing of it is
kept or logged (`src-tauri/src/cover.rs`, plan 22, R13).

**His quiet.** The tray's *Quiet for an hour* and *Quiet until I say* (in
his menu too) have him keep out of your way: his reminders wait, his habits
stop, he goes to no card, and a small "zZ" shows over his head, still, for
as long as it lasts (not while the tour plays). He still answers what you
ask him, aloud if you asked aloud. The one that is on is ticked, and
choosing it again ends it. When it is over, the reminders that waited come
together in one bubble headed *While I kept quiet*, each with when it came;
one alone says when it came if that was two minutes or more before. A
reminder already up as it begins goes in its own time. An hour goes by the
PC's clock, whether he is running or not (put back to well before it began,
the clock ends it); both are kept in `quiet` in `settings.json`, and only
the tray and his menu set them. The reminders that wait are not: he writes
none of them to disk. One you asked for here is his brain's to keep until his
bubble has shown it, so if he is quit, updated or the PC is shut down with it
still waiting, it comes when he is back. One made on Discord is gone from the
desk then, though it also came to the channel it was set in.

He keeps quiet by himself while Windows says you are busy: the app in front
is fullscreen, on any monitor, you are presenting, a Windows 11 focus session
is on, or Windows holds notifications back itself (its first hour on a new
account). It begins, and ends, about two seconds after, so a moment out of a
game doesn't end it; and while the PC is locked it stays as it was, so a
reminder that comes then is one from while you were away. Settings › Fritz › *Quiet when you're busy* (`quiet.withWindows`,
on by default) turns that off. Windows 11's *Do not disturb* alone doesn't
count, as Windows tells apps nothing of it. The tray icon's tooltip says
which it is: "quiet until 4:05 PM", "quiet until you say", "quiet while an
app is fullscreen", "quiet while you present", "quiet while you focus". The
*Ask Fritz* box still doesn't open over a fullscreen app or a presentation,
as ever; push-to-talk works. The
desktop app asks Windows for its notification state, whether the window in
front is fullscreen, and (only while that setting is on) whether a focus
session is, once a second. His window is told only whether he is quiet, and
the log only why (`src-tauri/src/quiet.rs`, plan 22, R16).

**Out of screen shares.** Settings › Fritz › *Keep him out of screen shares
and recordings* (`avatar.hiddenFromCapture`, off by default, so a recorder
like OBS sees him) has Windows leave his windows out of whatever captures
the screen: a call you share it in, a recording, your own screenshots, and
remote control apps, which then don't show him to you either. You still see
him; what captures the screen gets what is behind him. It takes himself
with his bubble, the *Ask Fritz* box, *What he said* and the tour's panel.
It can't take the study scene, which lives in the desktop's own layer, so
its cards (what is in your inbox and his desk's last exchange among them)
still show where no window covers them, unless you turn the scene off
(Settings › Appearance); nor his menu, which is Windows' own; nor his
voice, which a recording of the PC's sound still hears; and Settings is left
to show, with the cards drawn small in Settings › Layout while the scene is
on. If Windows refuses as you change it, Settings says so and the
switch stays as it was; if it refuses later (as he starts, or as his window
is made again), the row says so. Like every setting it goes back to its
default, off, in a run whose `settings.json` can't be read
(`src-tauri/src/sharing.rs`, plan 22, R16).

**A screen reader is told what he says** (`src-tauri/src/announce.rs`,
`src/avatar/announce.ts`, plan 22, R34), whatever app is in front. Each answer
is told once, as it ends and never word by word; so are his apologies, his
notes, his lines on the tour and each reminder as his bubble shows it. What he
says aloud isn't, unless his voice fails him, nor an answer you sent away with
*Never mind*. A very long one is cut, and says the rest is in *What he said*,
which, in front, is read as it fills instead. There is nothing to turn on. The
words are his window's name for ten seconds, where any program on the PC can
read them, marked as a live region, and then gone from it. It is built the way
Microsoft shows for Narrator and NVDA's own code takes, and tested with programs
that listen as those two do; neither has been heard reading it yet. To hear one
without him, start it and run, in `src-tauri`,
`cargo test --lib -- --ignored a_screen_reader_to_try_it_with`.

**Text size** (Settings › Appearance, `theme.textSize`: 100, 115 or 130%,
plan 22, R34) makes his words larger in every window, on top of Windows' own
Text size, which WebView2 already gives every page
(`src-tauri/src/text_size.rs`). Settings, the prompt, the tour's panel and
*What he said* are zoomed, as a browser zooms a page; the prompt and the panel
are as many times larger, and Settings and *What he said* open larger when Fritz
next starts, as far as the screen has room. With less room than its words want,
Settings puts each row's button under the row, and the first run shows its steps
as numbers. His own window and the study aren't zoomed: his bubble's text and
the study's cards grow by themselves. Less of a long answer then fits over his
head at once; all of it is in *What he said*. A card you have placed
at the screen's right or bottom is drawn in as far as keeps it on the screen,
and goes back once text is smaller. On a screen under 1,500 pixels wide (as
Windows counts them, after its own scaling and its Text size), or with cards
placed side by side, cards may touch at 130%: Settings › Layout moves them.

The parchment grain (`theme.grain`) is on the control
window, beneath its panels and never over its words, and on the study scene
(below), never on him.

Whatever the look, its words and marks can be read (`src/shared/inks.css`,
his own layer right after the lifted tokens on every page; plan 22, R20).
On a filled button and a switch that is on, the words and the knob are white
on the house accent and dark on Abyssal and Ember, 4.5:1 or more all along
the gradient. What the accent marks (a section's sigil, the box's caret, the
tour's step, the orb by a tool's name) is 3:1 or more on what it is on: on
the light theme Abyssal and Ember are deeper there, and so are the green,
amber and red of the status dots, the listening meter, a row's warning and
*Forget*. Where the accent only decorates (his rim light, the line under the
box) it is as DivoraVoice has it. DivoraVoice's halos, tints and edges under
the pointer are violet whatever the accent; here they are the accent's, and so
are the study's lit threads and nodes and, on Abyssal and Ember, its cards'
edges, each about as strong as the violet was. `inks.test.ts` measures
all eighteen looks, and refuses the raw accent in any other style. The
hotkey box no longer fades as it waits for a key: only the ring round it
moves.

At the top is his name bar (`NameBar.tsx`, `bearing.ts`, plan 28's F18): his
face, his name, how he stands and the one thing worth doing about it (*Ask him…*,
*Show him*, *Try now*, *Start it now*, *Enter it*, *See why*, and *See to it*
while the brain he runs has no models). His face says it as
the tray's icon does: the ring whole and the tie lit while he has his brain,
dotted while it is on its way, broken with an amber dot while it can't be reached,
no tie while he is hidden, a stroke through it while the microphone is off.
*Ask him…* opens the prompt through the shell's `ask_him`, as his menu's *Ask
Fritz…* does.

The first run is his circle being drawn (`StepRing.tsx`, plan 28's F19): each step
is a mark on the ring, lit once it is done with a thread to him, and as he is
summoned the ring closes, in under a second, before the window goes; a key or a
press cuts it short. It is to look at only: the list of steps under it is the
control. It is left out where the window is under 600 px high or 721 px wide.

Its last step is one page (F20): what is ready, what he promises, and *What
leaves this PC*, which About has too. That his mind runs on this PC is
promised only where it is known: a brain Fritz runs, with one of the models
offered here, and an Ollama on this PC. The list of what leaves
([`leaves.json`](src/control/leaves.json)) is all of it, which
[a test](../tests/test_what_leaves_this_pc.py) holds to his tools and to every
address and library in his code. About also says since when he has been in
your service: the day his folder in `%APPDATA%` was made (`first_day`), and
nothing where Windows can't tell.

Colour mood, Accent and *Which scene* are chosen from small pictures, in the
first run too (`src/control/Pictured.tsx`, plan 28's F17). Each wears the look it
stands for: its tokens are read off the page's own stylesheets as the browser
would pick them (`looks.ts`), and what is behind it is drawn by the scenes' own
code, so it can't drift from what choosing it brings. Beneath are the same radio
buttons as ever. Picking one by the pointer spreads the new colours over the
window from its picture (`moving.ts`), at once with the keys or at *Functional*.

The control window's look is DivoraVoice's lifted components
(`src/divora/components.css`, left as lifted but for what moved) with Fritz's
own layer over them (`src/shared/fritz.css`, plan 22's U1.6), and the tour's
panel wears the same buttons, on a plate as his cards' (`src/shared/plate.css`).
What went wrong is said in a note of his (`.note`): the plain sentence first and
in bold, then why (`notes.ts`, which cuts the words in two and changes none).
All that moves in
it is in one sheet, `src/control/motion.css`, and one module, `moving.ts` (plan
28, F16): nothing moves by itself but the ring of the hotkey box while it
listens for a key; a change takes at most 300 ms, and a ceremony 900; none
is left at *Functional*, and none is made for a key pressed.
`tests/motion.test.ts` holds every sheet and module of the window to that. Every control shows a focus
ring in the text's own colour, an outline, which Windows' contrast themes
keep; in a contrast theme a switch that is on, the chosen segment and the
section being read are drawn in the theme's own colours. Fields, switches, the chosen segment and
the hotkey box have edges of 3:1 or more; the small words that say where
you are (the title bar's *Settings* and its *LOCAL* mark, the names of the
list's groups) are 11 px in the mid text colour; that mark, and the *Ask
Fritz* box's, says *LOCAL · NO ACCOUNT* only while his brain is on this PC (the
one Fritz runs, or an address that is this machine: localhost, a
`.localhost` name or a loopback address) and *NO ACCOUNT* otherwise; and a line saying more stops at
about 65 characters. Native parts (the list of zones, the sliders, the
tick box, the tour's tick box) are drawn for the theme.

The tray's *Settings…* opens the control window: one page of sections,
with their list down its left side in five groups, each begun on the page by a
gold hairline and, where there is a margin, its mark. *Him* has Fritz (show,
hide or arrange him, his tour, what he does by himself, starting him with
Windows), Hotkeys, Voice and Model; *His brain* has Brain (where it is, its
access code, whether he is connected, a question to ask him), About you (your
town and time zone, your Guild Wars 2 key, a new conversation) and Documents &
data; *The desk*
has Appearance and Layout; *Connections* has Discord, Google and Plex; *The app* has
Diagnostics (his logs) and About (newer versions, the first run again, what
leaves this PC, credits and licences). Documents & data is there only for [the brain he runs
himself](#the-brain-he-runs-himself). What is for whoever looks after him
is under *Advanced* in Model, Brain, Documents & data and Diagnostics: closed
at first, and then left as you leave it (plan 22, R21). A click in the list,
or on a *Settings › …* that a row or the window's foot names, goes there and
puts the keyboard on the heading, or the row, it goes to; the list marks the
section being read as you scroll. Under 900 px wide the list is its sigils
alone, each named by its tooltip. The names, the order and the places a link
can land on are in [`places.ts`](src/control/places.ts) (plan 22, R10). In the
first run such a line is words only: a link would end it halfway.

What goes wrong is said on the row it was pressed on, under its line
("Couldn't open the logs: …"), until it is tried again or the window is
closed with its ×; a key's refusal goes, too, once Windows is asked again
which keys he holds, as the window comes forward. What has no row there (the
first run's last step, asking Fritz how he is) is said at the window's foot,
with a × to put it away ([`failures.ts`](src/control/failures.ts)). A button
that can't be pressed yet keeps the keyboard's focus, and its row says what it
waits for; a screen reader reads it, and the row's title, with the button
("Open, Fritz's logs"; plan 22, R23).

A secret you paste (his brain's access code, his bot's token, your Guild Wars
2 key, the Google client's secret) shows as dots, with an eye at the field's
end that shows it, to check before you give it. One already saved is never
shown: this window isn't told it. The field is dots again once it is emptied,
and when Settings is closed. The access code and the Guild Wars 2 key are
cleared whatever the answer; his bot's token and the Google client's secret
stay, to be mended, until they are kept
([`Secret.tsx`](src/control/Secret.tsx), plan 22, R35).

Closing the window only hides it. `brain.clientId` and `brain.clientName`
have no row in it: they are set by editing `settings.json` with Fritz quit.

## Starting with Windows

Settings › Fritz › *Start with Windows* (offered too on the first run's
last step, where it starts off) puts a shortcut, `Mister Fritz.lnk`, in
your Startup folder (`shell:startup`), pointing at the exe you turned it on
from ([`autostart.rs`](src-tauri/src/autostart.rs)). When you sign in, he
starts as any other start does: as he was left, shown or hidden. Fritz
never uses the registry's Run key, which failed without a word for
Lorraine.

The shortcut is the switch: deleting it turns it off, and the row says
which exe it starts. Task Manager's *Startup apps* can turn it off without
deleting it; Settings then says so and leaves the switch to Task Manager,
where it is turned back on. Uninstalling deletes the shortcut (the
installer's hook, [`windows/hooks.nsh`](src-tauri/windows/hooks.nsh)),
when it starts that install's exe. Installing a new version uninstalls the
old one first (the installer's default), which deletes it too, so Fritz
remembers your choice and the version that last started (`autostart` in
`settings.json`, which he keeps himself) and makes the shortcut again
once, at the new version's first start; gone at any other start, it stays
off. Reinstalling the same version keeps it unless you choose *Uninstall*
there, which loses it: turn it back on. A shortcut whose exe has gone (an
install moved) is pointed at the exe starting; one pointing at another exe
that is still there, such as a build run from another folder, is left
alone.

## Installing

The installer is on the repository's
[Releases](https://github.com/NickSanft/MisterFritz/releases) page, as
`Mister-Fritz_<version>_x64-setup.exe` (*Build* makes one). It installs
Fritz, and the brain he can run himself (*The brain he runs himself*), for
you alone, with no administrator: into
`%LOCALAPPDATA%\Mister Fritz`, with a Start menu shortcut and an entry in
Settings › Apps › Installed apps. WebView2, which he is drawn in, comes
with Windows 11. First it shows [his terms](../LICENSE.txt); its last page
offers a desktop shortcut and to start him, both ticked. His brain is 32,000
small files, 670 MB of them, so putting it in takes a minute or three.

There is one Fritz at a time. Start him again while he runs, from the Start
menu say, and the one that runs opens Settings. Start him while he is still
quitting (the brain he runs takes a few seconds to go), and he comes once that
is done. If the one that runs has hung, nothing more happens, and
`startup.log` says so after half a minute: end it in Task Manager. One you
started as an administrator can't be asked, so a plain start beside it does
bring a second. [`single.rs`](src-tauri/src/single.rs) does it.

His windows are web pages, each drawn by a process of WebView2's, and one of
those can crash, or be ended as the PC runs out of memory. The page is then
loaded again two seconds later, and he himself is closed and opened again
where he stood, up to three times an hour for each window. After that a page
is left as it is, and he stays closed until you show him; `startup.log` says
so. The one process they all depend on can go too:
he then quits and starts again by himself, unless he did that less than ten
minutes ago. [`lost_page.rs`](src-tauri/src/lost_page.rs) does it.

Quit Fritz first: the installer and the uninstaller each find
a running Fritz and ask to close him, and OK ends him at once, and the brain
he runs with him. Either then waits for that brain to let go of its files,
and if something still has them after ten seconds, it says so and changes
nothing.

**Updating**: a minute after he starts, and once a day, he asks GitHub
whether there is a newer version (Settings › About › *Look for one once a
day* turns that off; *Look now*, or *Look again* after an update that failed,
asks at once). If there is, About and the tray's menu offer *Update to …*, and
About lists what is new in it. Pressed in About, he fetches the new installer
into `%LOCALAPPDATA%\com.divora.fritz\update\` and checks it against the size and
SHA-256 the release gives. A bar shows how far he is, *Cancel* stops it, and he
carries on meanwhile. Then it waits for you, even if he or the PC is started
again first:

- ***Restart now*** puts it in once he has finished what he is saying here
  (*Cancel* works until then). He quits, and the installer starts him again.
- **As you quit him**, from his menu or the tray's, which then says *Quit, and
  update to …*. He stays closed after. *Put it in when you quit*, in About,
  turns that off. Shutting Windows down doesn't count: it would end the
  installer half way.

Either way the installer shows how far it is and asks nothing, and an answer
on Discord is cut short, as whenever you quit him. It needs about 1 GB free
where he is installed and on the drive of your temporary folder. Your
shortcuts, *Start with Windows* and everything he keeps stay as they are.
Nothing is fetched unasked. If Windows won't start the installer, he stays,
and About says why (as he quits, only his log does, and it is there to put in
when he is started again); if something has his brain's files open, the installer says
so and changes nothing, and he is in the Start menu as he was. A little after
the new version's first start he says once, in his bubble, which he is and
what is first among its news. [`updates.rs`](src-tauri/src/updates.rs) does it.

What vouches for an update is what vouches for the first download: that it is
on this repository's releases. He isn't signed, and Windows shows no warning
for a file he fetched himself. Only a copy the installer put there updates
itself: one built from the repository never looks.

**Upgrading by hand**, as 0.6.0 must be, which can't update itself: run the
new version's installer over the old one. For a
newer version it offers to uninstall the old one first, and does by
default: the old version's uninstaller opens. Leave *Delete the
application data* unticked there and click *Uninstall* (ticked, it deletes
what he keeps, as below). What he keeps (*What it keeps, and where*) then
stays. Let the installer start him at the end, or start him once yourself:
*Start with Windows* comes back at the new version's first start, not
before.

**Uninstalling** (Installed apps, or `uninstall.exe` in his folder)
removes the program, his brain's with it, its shortcuts, the Startup
folder's shortcut if it starts this install, and what he set for Ollama
(*Keep Ollama's memory use down*). Uninstalled from the installer's own page,
and not from there, he leaves that last one: turn it off first. Everything in
`%APPDATA%\com.divora.fritz` stays
(settings, the token, his voice, his logs, your model in `avatar\`), and
everything in `%LOCALAPPDATA%\com.divora.fritz` (all that a brain he runs
remembers, its settings and its Discord token, and his windows' WebView2
data), unless you tick *Delete the application data* on the uninstaller's
first page (it starts unticked). Ticked, it deletes both folders whole: copy
your model out first, and `brain\` if you may want him to remember you.

**Smart App Control** (Windows 11: Windows Security › App & browser
control) blocks unsigned programs it doesn't know, with no exception to
add, so on a PC where it is on the installer and Fritz's exe are likely
blocked. He isn't signed
([plan 17](../plans/17-desktop-phase-5.md), question 4), so the choices are building him from
the repo on that PC (*Build*), or turning Smart App Control off: a
security setting that is yours to decide on, so read Microsoft's current
word on turning it back on first. Microsoft Defender may also take an
unsigned build for malware (*Build* says what to do).

## His brain

He connects to the brain's `/companion` WebSocket at `brain.url`
(`ws://127.0.0.1:8001/companion`, the admin panel's port), with the brain's
`COMPANION_TOKEN`: start the brain with `COMPANION_ENABLED=true` and a
`COMPANION_TOKEN` of 32 characters or more in its `.env`, then paste that into
Settings › Brain as *His brain's access code* and press *Connect*, or Enter.
Leaving the field doesn't save it: it waits there, in Settings and in the first
run alike. Moving on from the first run's step does; one that is refused keeps
you there, with why. For a brain
on another PC (over Tailscale), see the repository README's [Another PC, step
by step](../README.md#another-pc-step-by-step). Until there is a token,
Settings shows at every start with the first run in place of its sections:
four steps (connect his brain, choose his look, learn his keys, summon him;
three or four more for [the brain he runs
himself](#the-brain-he-runs-himself)), with *Summon Fritz* at the last, which
brings him onto the desktop and puts Settings away. The steps it has been to
are buttons in its list, ticked unless something is wrong with them (no models
were fetched), and what the last one says isn't ready has a button to the step
that sees to it. Left in the middle, its window closed or Fritz quit,
it opens again at the next start, at the step it was left at (`firstRun.at` in
`settings.json`), until its last step is reached; with his brain run by Fritz,
that also takes having the models he thinks with (not `llava`, which only
looks at pictures). Summoned while they are still coming, he
comes, and Settings goes on saying that setup isn't finished until they are
here. *Finish later*, at every step until then,
leaves it for Settings, where *Setup isn't finished* comes before everything
else with *Continue setup*, from that step, and *Skip the rest*, asked about
once; it doesn't open by itself then (`firstRun.later`), but for a Fritz with
no token yet (plan 22, R22). The first run waits to show while the lock screen,
a fullscreen app or a presentation is in front, and never opens over them.
About › *Replay the first run* shows it again, from its first step.

His own window holds the connection (the control window only hears of it):
it says hello, is online once the brain welcomes it, and answers the brain's
pings. A wrong token, a protocol version the brain doesn't speak, or a hello
it can't read is a refusal, which he never retries by himself (*Reconnect*,
or a new token, tries again). Anything else (the brain down, full or quiet)
he retries after 1, 2, 4, 8, 16, then every 30 seconds, and Settings says
why and when. While the brain Fritz runs isn't running, every window says
how it stands instead, in Settings › Brain's words: *His brain is
starting…*, *is stopping…* (a restart), *stopped* (it is started again in
a moment) or *isn't running* (it waits for *Restart*). The *Ask Fritz* box
says it in amber, or red once it has failed, and keeps it on its line
rather than asking for a click. The tray icon's tooltip says how his brain
stands too: "Mister Fritz: Connected", with why he is quiet, "· microphone
off" and "· update ready" after when they are.

Ten seconds without his brain show without a hover. Over his head (in the
bubble's corner while one shows) is a small struck-through chain, still,
until he is connected again: whatever the reason, his brain only starting
or no token yet among them, but not while the tour plays, which needs no
brain. And the tray icon, his bow tie, carries an amber dot in its corner
while his brain is out of reach: nothing answers, it refused him, or the brain Fritz runs
stopped or failed. A brain on its way doesn't start that count, and trying
again neither stops it nor takes the dot off. A link that drops and mends
sooner shows neither. If Windows doesn't take the icon, or a change to it
(Explorer is busy as you sign in, or starting again), it is added again after
10 seconds, then twice as long each time, up to about five minutes.

The icon says two more things: the tie is off, and only its ring is left,
while he is hidden, and a stroke goes through it while the microphone is off.
It is drawn once for each size Windows may ask for, 16 to 48 pixels, so it is
never stretched, whatever your screen's scale (plan 28, F15). While a newer
version, his models, his voice, his hearing or his Google parts download,
Settings' button on the taskbar fills.

The protocol's TypeScript (`src/shared/protocol.ts` and its fixtures) is
generated from the brain's `companion_protocol.py` by
`python scripts/gen_protocol_ts.py` at the repository's root; the brain's
pytest fails while they differ.

### The brain he runs himself

An installed Fritz has a brain beside his exe. (One built without it, as
*Build* says, shows nothing of this.) Settings › Brain then asks *Where his
brain runs*: *Here, run by Fritz*, or *One I run myself*, which is the default and
everything above. The address and token of one you run are kept while the
other is chosen, and the two brains have nothing of each other's: neither
his memory nor his settings.

Run by Fritz ([`brain_host.rs`](src-tauri/src/brain_host.rs)), it starts
with him, hidden, and stops as he quits. There is nothing to paste: each
run of his makes a token and a panel password of its own, which are in no
file, and each start picks two free ports. The brain is given an environment
made for it, not this PC's. If it dies he starts it again, after 2, 5, 15 and
30 seconds, and leaves it at the fifth failure in ten minutes; the row says
why, with the last it printed, and *Restart* starts it afresh. Asked to stop,
it has ten seconds; then a Windows job ends it, with all it started, as it
does if Fritz himself dies. Quit waits for that with his windows, his icon
and his hotkeys already gone. When you sign out, or shut the PC down, it is
asked to stop as well, and has four seconds: Windows ends an app that
keeps it waiting for five.

| In `%LOCALAPPDATA%\com.divora.fritz\brain\` | What |
|---|---|
| `.env` | Its settings, by the names in the repository README's table, read as it starts. Made with `ROOT_USER`, no place for his weather and Windows' units, and yours from then on: setup changes only the lines it sets |
| `secrets.bin` | His bot's Discord token, if he has one, sealed by Windows for your account on this PC. Another program you run could still have Windows open it |
| `fritz.db`, `chroma_store\`, `workspaces\`, … | What it keeps, as any brain does |
| `backups\` | `fritz.db` as it was before each change of version, the last five, and none older than 30 days, looked at each time he starts: what somebody has had him forget since is still in them. Each is named by the version that ran until then (`fritz-0.11.0.db`), and with a number if there is one of that name: go back to an old version and on again, and the copy from before the new one ever ran is still there. (0.11.0 and older, gone back to, keep the last three.) A new version isn't started while another program has `fritz.db` open. And what he knew before another's was brought over (*Bringing over what he knows*), as `before-bringing-1`, which nothing deletes: do, once you know you won't go back |
| `hearing\` | What it hears with, once you have had it fetched (*His ears*), about 620 MB |
| `google\` | What it reads Google with (workspace-mcp), once that has been fetched for it, about 196 MB |
| `google-tokens\` | What Google gave it at sign-in (Settings › Google), its client's secret among it, and workspace-mcp's logs, which name your address. Keep it yours |
| `logs\brain.log` | What it prints (*Open his log*), the part before as `.old` past 2 MiB |
| `converter\` | ffmpeg, with which the cinema cuts a film, once you have had it fetched (Settings › Plex, while the cinema is on), about 111 MB |
| `door\` | What the cinema's door needs (Settings › Plex): the web server, once you have had it fetched, about 52 MB, and in `kept\` its certificate and the key to that |
| `door-key.bin` | The key to the door's name at Duck DNS, if it has one from there, sealed as his bot's token is |
| `logs\cinema.log`, `logs\caddy.log` | What the cinema prints, if you have it on, and what the web server at its door does: kept the same way |

**The cinema** (plan 29, C18 to C24) is a second program beside his brain,
which shows a film to the friends you name, at a link: he opens an evening on
Discord ([how](../README.md#the-cinema)). It cuts the film into what a browser
is sent, lets in only whom Discord says to be somebody on the evening's list,
and has the page to watch it on ([`src/cinema`](src/cinema)), which keeps them
all at the same moment of the film. It is off until you switch it on, in
Settings › Plex. From then on the desktop app runs it
([`cinema_host.rs`](src-tauri/src/cinema_host.rs)), in a box of the kind
Windows makes for Store apps ([`cinema_box.rs`](src-tauri/src/cinema_box.rs)).
In there it can read its own folder, Python's and its converter's, and nothing
else of yours; whatever it starts is in the box with it, and there is only so
much of that at once; and it has no network but the doors Fritz opens and hands
in: two at this PC's own address, and one that its web server alone can come
to. A film he opens himself, for reading, and hands in the same way.

He runs the cinema he carries, whoever runs the brain. The brain hears from his
window how it stands and by which word the two know each other
([`cinemaLink.ts`](src/avatar/cinemaLink.ts)), over the line they have already:
only a brain on this PC, that is to say, and only from its owner's desk
(`ROOT_USER`). No brain can name him a program to run. A copy you build yourself
has a cinema if there is a folder `cinema` beside its program, or his brain in
`brain`: `python scripts/build_brain_pack.py --cinema OUT`, at the repository's
root, makes the first, about 50 MB.

While it is on, Settings › Plex ([`Cinema.tsx`](src/control/sections/Cinema.tsx))
has what goes on there, from his brain: the evening that is on, the films that
are cut, and how many came the last time. An evening can be ended there and a
film deleted. Two numbers only you can say: what your line sends, by which he
tells for how many the film goes out as it is, and how much of the disk the
films may take.

What cuts a film is ffmpeg, a program of its own that isn't in his installer.
While the cinema is on, Settings › Plex has a row for it
([`converter.rs`](src-tauri/src/converter.rs)): *Fetch it* gets one version,
about 119 MB from the page on GitHub where its Windows builds are published,
checks it against the size and SHA-256 pinned there, and keeps `ffmpeg.exe`
alone; *Remove* deletes it. A film that is cut lies in the box's own folder,
and goes when its evening ends, after three days in which nobody has watched
it, or with the cinema. What a power cut left goes at the next start. The original is sent as it is, so for as long as the
film is there it takes its own size on the disk, and what is made of it
besides. He begins none that would leave less than 10 GB free.

**The cinema's door** ([`cinema_door.rs`](src-tauri/src/cinema_door.rs)) is
what friends come in by: port 443 of your home, which your router forwards to
this PC. It is there only while an evening is on, or for the five minutes you
try it for. Five things are yours to do first, each a row in Settings › Plex
while the cinema is on, and he does none of them by himself:

1. *Fetch it*: Caddy, a web server of other people's making, about 18 MB from
   the page on GitHub where its makers publish it
   ([`web_server.rs`](src-tauri/src/web_server.rs)). It is checked against the
   size and SHA-256 they give, and never older than the version he was built
   with. When they have a newer one, the row says so.
2. A name for its links ([`door_name.rs`](src-tauri/src/door_name.rs)). One from
   [Duck DNS](https://www.duckdns.org) is free: with its key he has the name
   lead to your home whenever the door is open. One of your own you have lead
   here yourself.
3. Windows' firewall ([`door_rule.rs`](src-tauri/src/door_rule.rs)): one rule,
   for his desktop app and TCP port 443. Windows asks you, and *Keep them out*
   takes it away.
4. Your router: forward port 443, TCP, to this PC. The row has the address.
5. Discord, which says who comes: on his application's page in its Developer
   Portal, under OAuth2, switch *Public Client* on and add the address the row
   shows (`https://<the name>/back`) to the *Redirects*. The row says once
   Discord knows it.

Then *Try it from outside* opens the door for five minutes. On a phone with its
Wi-Fi off, `https://<the name>/hello` says that it is open, and the name alone
gives nothing. The first time, Caddy asks Let's Encrypt for a certificate, by
that office's own terms, and the name is public from then on: certificates are
published. Neither the key nor the word of an evening is in any log, and of
those turned away he keeps only how many.

Whatever comes reaches Caddy, which reads it in a box of its own, with no network
but the callers it was handed: it reaches nothing of yours, nor any program or
device in your home, nor the internet. The certificate it only reads. That is
fetched before
([`door_certificate.rs`](src-tauri/src/door_certificate.rs)), by a Caddy in
another box, which can call out, and has no way to the cinema and answers
nobody: for some seconds before the first evening, and again about every other
month. Only a request that carries the long random word in an evening's
link is passed on to the cinema, which then asks Discord who it is. On anything
else the line is closed, unanswered. Two things Caddy can't be kept from saying
to a stranger: that the port speaks HTTPS, to whoever tries it without, and that
a request was no request, to whoever knows the name.

The first run sets it up, and Settings has the same rows from then on (plan
22, R29): where he runs and his models in Brain, and the rest in *About
you*, *Discord* and *Documents & data*. The last shows only while Fritz
runs his brain, as one you run has that in its `.env` and its own folder;
*About you* then has your Guild Wars 2 key and *Start a new conversation*
alone, and *Discord* his banner. The shell's part is
[`setup.rs`](src-tauri/src/setup.rs), which runs the brain's own
`setup_steps.py`, as the terminal wizard does:

- **Where his brain runs.** Here, run by Fritz, unless this desk has a token
  already or a brain answers on port 8001: then *One I run myself*, until you
  say otherwise. Fritz starts it as you press *Continue*. In Settings,
  leaving it to you asks first, in place of the choice (*Keep it* or
  *Switch*, Esc keeping it), since it stops his brain, his bot and any
  download (plan 22, R8).
- **Fetch his models.** It looks for Ollama, again every few seconds for two
  minutes and whenever you come back to the window, and at your graphics
  card's memory. It advises Gemma 4 (`gemma4-fritz`, its thinking off)
  from 12 GB, and `llama3.2` below that. `gpt-oss` is yours to choose
  instead, alone from 16 GB or with `llama3.2` beside it from 24 GB (the
  choice called *gpt-oss + llama3.2*); it was
  slower, and less sure of his tools, when the two were compared. Gemma 4
  looks at the pictures you send him too. The others can't, so with them
  `llava`, to do that for him, is yours to add. In Settings › Brain the same
  choice changes what he thinks with afterwards. The
  download starts on a click, goes on whichever step shows, and can be
  stopped; leaving his brain to you stops it too. `THINKING_OLLAMA_MODEL` and `FAST_OLLAMA_MODEL` are written once
  what he thinks with is there, and he is started again to read them: he can
  answer while `llava` is still coming.

  Beneath them, *Keep Ollama's memory use down* is off until you turn it on
  (plan 26, E1). It gives Ollama two settings of its own, so that it holds less
  of the PC's RAM for old prompts: what they do is in
  [the repository README](../README.md#system-requirements). They are for every
  program that uses Ollama, so they go in your own Windows variables
  ([`ollama_memory.rs`](src-tauri/src/ollama_memory.rs)), and Ollama reads them
  as it starts: quit it and start it again. A value that is there already is
  shown and left alone. Turning it off, or uninstalling Fritz, takes away what
  he wrote (he notes it down in `HKCU\Software\com.divora.fritz`), unless it has
  been changed since; upgrading him leaves it. For an Ollama on another PC there
  is no such row.
- **Put him on Discord**, or continue without it. The token you paste is
  checked with Discord before it is kept, and is only given to the brain, in
  its environment. Discord says whose the
  bot is, so the step asks *Is that you?*, and for your account's number only
  if it isn't. While the bot's *Public Bot* setting is on, Settings › Discord
  says that anyone can add him to a server. With a bot, the brain runs
  `main_discord.py` and not `main_local.py`. Your Discord account becomes its
  `ROOT_USER`, and this desk is linked to it in `IDENTITY_LINKS`. What it had
  kept for the desk before is moved to you the next time it starts, after a
  copy beside its folder (`before-link-1`, yours to delete), by `merge_identity.py`. If that
  fails, it starts all the same, and it is tried again at the next two
  starts. *Forget it*, on a row of its own, asks first, as leaving his
  brain does.
- **Tell him about you.** Each of these is kept in his `.env` as you choose
  it, and he is started again to read it; in Settings a row under them
  says so, then for ten seconds that he is back, or why not (plan 22, R9).
  A time zone reached with the keys that move the closed list is kept on
  Enter, on leaving the list, or 1.5 seconds after the last key (Esc
  before then puts his own back), so
  he isn't started again for each zone passed; and of two changes of one
  setting waiting their turn, only the newer is made:
  - *Time zone*, this PC's unless you pick another (`SCHEDULE_TIMEZONE`).
  - *His weather*: the town it is for, which he finds by asking
    [Open-Meteo](https://open-meteo.com/), whom he has the weather from, only
    when you press *Find* (`Paris, Texas` and a postcode will do too). You say
    which of the towns it is, and it is kept to about a kilometre (`WEATHER_LATITUDE`, `WEATHER_LONGITUDE`). He shows
    none until then. `WEATHER_PLACE` is the same numbers with the town's
    name, for these pages to show and the brain to send with the weather,
    for its card to name; the name is dropped if the numbers are changed by
    hand.
  - *Units*, °F with mph or °C with km/h, at first as Windows has it
    (`WEATHER_UNIT`).
  - *You play Guild Wars 2* (`GW2_ENABLED`), off unless you turn it on.
- **Let him see Guild Wars 2**, for those who play. It opens ArenaNet's page
  for API keys in your browser, says which permissions he uses (all of them
  only read), and takes the key as Settings › About you does.

Settings › Documents & data has four buttons more. *His documents* opens
the folder he indexes (`DOC_FOLDER`, `input\` beside his `.env`): Word, PDF,
Excel, CSV, `.txt` and `.md`; whether he has read each is on his panel's
*Documents*. He looks in
them for you alone, by whichever account you are linked to him with, until
*Others may ask about them* is on (`DOCUMENTS_SHARED`): then whoever can talk
to him may be told what is in them, on Discord too. *His
settings file*, under *Advanced*, opens his `.env` in Notepad, for the rest of
what the repository README's table names; *Restart* in Settings › Brain has
him read it. *His panel*, while he runs, opens his admin panel in your browser
and copies its password, which is new at each start. It is copied as a
password manager does, so it stays out of Windows' clipboard history and off
your other devices. *The web chat* turns on
[his chat in the browser](../README.md#chat-ui), off until then: Fritz makes a
password for it (`CHAT_PASSWORD`, or keeps one you gave it), he starts again,
and *Open* copies it and opens the page. Off again, the password is forgotten,
and whoever was signed in is out.

### Bringing over what he knows

Who ran him from this repository first has a brain with years in it, and an
installed Fritz whose own is empty. Settings › Documents & data's *Choose
the folder* asks for the one he was run from, the folder his `.env` and
`fritz.db` are in, and says what is there: how many conversations and
documents, how much it is, when it was last used, and what would be
otherwise here. *Bring him over* then copies it
([`bring.rs`](src-tauri/src/bring.rs), with the brain's own
`bring_over.py`), and he starts again with it.

- **It takes the place of what he knows here**; the two aren't made one.
  What was here is set aside whole, in `backups\before-bringing-1` in his
  folder. To have it back, quit Fritz, take everything out of his folder but
  `backups`, `google`, `hearing`, `logs`, `output`, `version.txt` and
  `.chat_cookie_secret`, and put in what is in there. Nothing of the other's may stay: a `fritz.db-wal`
  beside a database it isn't from would spoil it.
- **Nothing is changed in the other folder.** He mustn't be running from
  there while it is copied, and can't be started meanwhile. Afterwards, don't
  run both: on Discord both would answer, and both would send your reminders.
- **What comes:** his database, his memories, his workspaces, his documents
  if they are in his folder (those elsewhere are read where they are), his
  audit log, his Discord bot's token, sealed here as *Put him on Discord*
  seals it, and his settings by name. His `.env` is made anew from those, so
  a note of yours in the old one stays there. Wherever `DB_NAME` and the
  others put his things, they are found.
- **What doesn't:** what Fritz sets for his brain himself (`COMPANION_*`,
  `ADMIN_PANEL_*` and `METRICS_*`), where his things are, which he has his own
  places for, skills of your own (`skills\`), pictures sent to him in his web
  chat (`temp_images\`), `output\`, and what an installed brain hasn't:
  Telegram, and Whisper on the graphics card or with another model than
  `small`. Those last are said before you press, and so are his settings in
  Windows itself, by name: an installed brain isn't told those. What he hears
  with is fetched as ever (*His ears*). A `VISION_MODEL=llava` stays behind too,
  as setup once wrote that for everybody: with Gemma 4 he looks at pictures
  with that. To have `llava` look, name it again in his settings file, and
  restart him. A brain run in Docker can't be brought
  over, as it keeps its things elsewhere.
- **This desk** is linked to whoever his owner was there, if it was nobody
  yet.
- **The copy is made beside his own**, while he goes on running, and takes its
  place as he starts. Cut short at any point, by quitting or a power cut, it
  goes on from there at his next start, or is thrown away if it wasn't whole.
  Until it is in its place, Settings changes nothing of his, as that would be
  set aside with the rest; and if something has one of his files open then,
  Settings › Brain says which.
- **An older folder is brought up to date** by his first start with it, as an
  update does. One newer than the installed Fritz may have kept things in a
  way he can't read: update him first.

### Who he is to the brain

His hello names the desk with `brain.clientId` and `brain.clientName`, and
the brain calls the desk `desktop-<brain.clientId>`. Both are made from the
PC's name (`%COMPUTERNAME%`) when `settings.json` is first written, and
kept: the id in lower case, only a-z and the digits kept, each run of
anything else one dash, none at either end (`desk` if nothing is left), so
`NICK_PC` is `desktop-nick-pc`; the name as Windows has it (`this PC` if it
has none). Renaming the PC later changes neither, as long as `settings.json`
keeps them. The default, though, is made from the PC's name as it is at
each start: an id edited into `settings.json` that isn't one (lower-case
letters, digits and dashes, starting with a letter or digit, at most 32) is
put back to it at the next start and saved, and the log says so, and a
`settings.json` deleted or set aside starts from it too. On a renamed PC,
either gives the desk the id of its new name: a new desk to the brain.

While he is connected, *Who he is to it*, in Settings › Brain under
*Advanced*, says who he is to the brain, whom he is talking with, and in which
thread, for example `desktop-nick-pc, talking with NICK_PC, in the thread
desktop-nick-pc#desktop.` Unlinked, the desk is a person of its own to him,
called by the PC's name. To be yourself at the desk, copy the identity from
that row into the brain's `IDENTITY_LINKS` (`desktop-nick-pc=discord-<your
id>`) and restart the brain: the row then names your identity. The root
README's [Desktop companion](../README.md#desktop-companion) section says what
a link carries and what it doesn't (his memories of you do, and the reminders
you make on Discord come to the desk; the conversation and files don't), and what an unlinked desk leaves behind, so link the desk before you
talk to him there.

Settings › About you gives the brain your Guild Wars 2 API key, shows the
one it holds (only its last four characters), or deletes it (asked first, as
Discord's *Forget it* is), for the desk's identity: for you, once the desk
is linked to you, so a key you registered on Discord shows there too. It
asks through his window, as Ask does, and is no turn: nothing of it reaches
his bubble, his memory or his desk. For the brain Fritz runs, its rows are
there once *You play Guild Wars 2*, over them, is on; he is started again
with it first. A key goes only to a brain on this PC or over `wss://`; the
field is cleared as soon as it is sent. With `GW2_ENABLED` off on a brain
you run, the section says so and asks for no key. The root README's [Guild
Wars 2 accounts](../README.md#guild-wars-2-accounts) says what is kept and
where Fritz uses it.

*Start a new conversation*, at that section's foot, is asked first too, and
goes the same way to the brain, whoever runs it. What was said at the desk is
deleted there, as `/forget conversation` on Discord does it, with the last
answer his card on the desk shows and his note; what he is writing and saying
is stopped first.
What he remembers of you, your reminders and his documents stay. *What he
said* holds this app's own copy of his last replies, which goes as Fritz
closes. A brain older than this one doesn't know the question, and the row
says so.

*His banner*, in Settings › Discord, goes the same way to the brain, whoever
runs it (plan 28, F23): him, holding up the moon as it is that night, for his
profile there. Nothing is asked of the brain until *See it* is pressed, which
shows the picture. *Put it up* is asked about first, since whoever opens his
profile sees it; *Take it down* puts back the one that was there before. The
brain has the pictures and changes them with the moon ([`discord_banner.py`](../discord_banner.py)).
It does so for its owner's desk alone, and says so to any other.

Settings › Plex (plan 29, C3) asks the brain the same way, whoever runs it
([`plex_desk.py`](../plex_desk.py)), and shows what it answers: how the Plex
server by it stands, whether he is let in, your libraries, and who may ask him
for a film in each of his servers on Discord. It is asked as he connects and as
the window comes forward; by itself only every three seconds while a sign-in or
a library is on its way and a few times after, and for up to a minute when he
couldn't say all of it, as while he is still logging in to Discord. *Sign him in* opens the page of
Plex's that the brain gives, and nothing that isn't on `app.plex.tv`. *Add a
folder* opens Windows' own window to choose one, and is there only where the
desk, the brain and the server are on one PC. A library is counted, and its
unmatched files named, by Plex itself. The brain answers its owner's desk alone,
and its log names the action and never a folder or a person. *He looks at Plex*
is `PLEX_ENABLED` in the `.env` of the brain he runs; one of your own has it in
its own.

The server itself is the app's to see to, where the desk, the brain and the
server are on one PC ([`plex_server.rs`](src-tauri/src/plex_server.rs)).
*Install it…* asks Plex which version it has, and says what comes with it before
anything is fetched. The file has to be the one Plex lists and signed by *Plex,
Inc.*, and nobody can change it between that check and its run. Remote access
and Plex's relay are switched off first, for a server that is new here. It is
fetched to the app's data folder and gone from there after. The row then waits
for the server to answer, and for you to claim it on the page it opens; *Open
the page again* starts it anew, and only while it has no owner. *Update Plex…*
is there when the brain says Plex has a newer version, and goes the same way.

Settings › Google gives the brain he runs what it reads your Gmail, Drive
and Google Calendar with, a row at a time, each greyed until the one before
is done (plan 25). *His Google parts* fetches workspace-mcp and all it needs
([`google_parts.rs`](src-tauri/src/google_parts.rs)): about 45 MB from
PyPI, once, each wheel checked against the size and SHA-256 pinned in
[`google-assets.json`](google-assets.json), and about 196 MB unpacked in
`google\`. *Stop* ends a fetch at its next piece (on a connection that has
stalled, once Windows gives up on it, within a minute), keeping the wheels
it has whole, and *Fetch them* goes on from there. *Remove* deletes them,
asked first, and he can't read Google until they are fetched again; it is
offered for what a stopped or failed fetch left too, and for older packages
after an update. If it says
they couldn't be moved aside, his brain is reading Google with them at that
moment: try again a moment later. *Your Google client* then walks through
making one in Google Cloud in Personal mode, a button for each page, with
the External way folded away for an account that can't make a personal app.
It takes the `client_secret_….json` Google offers (only its ID and secret
are read from it), or the two pasted, and your Google address, and puts them
in his `.env` as `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET` and
`GOOGLE_USER_EMAIL` ([`google.rs`](src-tauri/src/google.rs)). The secret is
shown only by its last four characters, as Google shows it.

*Sign in* runs the brain's own `google_mcp.py sign-in`, as the brain is run
([`google_account.rs`](src-tauri/src/google_account.rs)), and opens Google's
page in your browser itself, so the page stays open whatever becomes of the
step; *Open it again* opens it again, and *Stop* ends it. It waits five
minutes. Google's page has a box each for Gmail, Drive and Calendar: what
you don't tick he can't read, and the row says which those are. Google says
some refusals only on its own page, so the row names
the two likeliest (`client_user_mismatch`: an account other than the one
that made a personal client; `invalid_client`: a client gone, as Google
deletes one unused for six months), and says that *Cancel* there leaves it
waiting. Signing in turns on *Let him read it* (`GOOGLE_MCP_ENABLED`). He
reads all of this as he starts, so that row has *Restart his brain*, and
nothing here restarts him by itself, as that could cut short an answer on
Discord. *Signed in* has *Sign in again* beside it: Google can end a sign-in
(a changed password, six months unused) without a word to this app, and only
his next look then finds out. It is also how you allow him more, and the
sign-in there stays until the new one is whole. *Forget*, asked first, has
Google take back his access, deletes
his tokens (and if Google doesn't answer, says where to take the access
back by hand), and turns the switch off; *Forget the client too* empties
the three settings as well. It is there too when he isn't signed in but an
earlier address's or client's tokens, or a stopped sign-in's, are still
here. His tokens are his own: in `google-tokens` in
his folder (`FRITZ_GOOGLE_TOKENS`), unless his `.env` names a folder
(`GOOGLE_MCP_CREDENTIALS_DIR`). A brain you run yourself keeps its own in
`%APPDATA%\com.divora.fritz\google`, which this section shows and forgets
only for a brain brought over from it (*Bring him over* names that folder,
with its client, so its sign-in comes along). Saving a client other than
the one there (a first one too), or *Forget the client too*, empties a
folder his `.env` names, as its sign-in was another client's. *Forget* asks Google to take back the client's
access to your account, which may end it for a brain of yours signed in
with the same client too. Whether he is signed in, with the client and the
address there are now, is the brain's `status` step's word, asked again once
his settings change, or after half a minute, as each asking starts Python.
If *Fetch again* after an update says the
old parts couldn't be moved aside, workspace-mcp was running from them at
that moment (a desk's inbox starts it every two minutes): try again a
moment later. The first run leaves all of this to Settings, and says so on
*Summon him*. For a brain you run yourself the section points to the
README's `python scripts/setup.py --google`, on the computer that runs it.

A new `brain.clientId` is a new desk to the brain, and an unlinked one.
What an unlinked desk learned stays under its old id. What a linked one
learned is under your identity: put the new id on the desk's side of its
`IDENTITY_LINKS` link and restart the brain, and the new desk has it all
again, the desk thread too. Until then he is talking with a stranger, and
the brain's log says so as the desk connects (`desktop-<new id> connected
as itself: IDENTITY_LINKS links desktop-<old id>, not this desk`). Or quit
Fritz and write the old id back into `brain.clientId`.

## His ears

Push-to-talk (`hotkeys.ptt`, Ctrl+Alt+V) is held while you speak:
[`audio_in.rs`](src-tauri/src/audio_in.rs) opens the microphone when it is
pressed and closes it when it is let go, after 30 seconds however long it is
held, as Esc throws the clip away, or when the microphone fails, so for
push-to-talk Windows shows it in use only then. It listens through WASAPI in shared mode on a thread of its
own, and Windows itself converts the sound to 16 kHz mono PCM16, what the
brain's speech to text reads; nothing in the app resamples, and no audio
crate is used beyond `windows`. `audio.inputDevice` names a microphone as
Windows shows it (*Your microphone*, in Settings › Voice); unset, or not
connected, it is the default one. If Windows' privacy settings keep desktop
apps from the microphone, the log says where to let them, whenever the
microphone is opened.

Push-to-talk opens the microphone only for a brain that can hear: his window
open, the link online, and the brain's welcome offering `audio-in` (his
hello offers to send it), which it does once faster-whisper is installed in
the brain's environment (the root README's *Talking to him*), or fetched for
the one he runs (below). Otherwise it stays closed and the bubble says why:
"My brain can't hear yet: type to me instead.", where Settings › Voice has
what he needs, or that he isn't connected; over a reply still running, as
that reply's notice, the reply kept. While it is open the bubble says
*Listening…* over DivoraVoice's level meter, which shows how loud the
microphone hears you (the shell sends its level 20 times a second,
`ptt:level`; the meter reads it in decibels, and its cap holds the loudest
of the last second), and a reply still running is cancelled, as asking anew
cancels one. Let go, a clip of at least 0.3 s waits in the shell for his
page, which takes it (`ptt_take`, the raw bytes), sends it to the brain as
one binary frame and its `audio_end`, and shows the brain's turn as a typed
one is shown; a shorter one, or a microphone that failed, is said in the
bubble instead. Hidden, he has no bubble to say it in: he says aloud why
nothing came of it, if his voice is here (a screen reader is told if not),
and doesn't show it once he is back, but under a reply that was cut short ([`unseen.ts`](src/avatar/unseen.ts)). The
key's letter is his until it comes up, so that letting go of Ctrl and Alt
first doesn't type it into the app in front (`hold_letter`,
[`hotkeys.rs`](src-tauri/src/hotkeys.rs)); Win+V stays Windows' own. In a
program that runs as administrator Windows tells other apps of no key, so it
looks let go of at once: he says so. A clip his page hasn't taken within 10 seconds is dropped,
and one it has taken is gone from the shell.

The one exception to that is a debug build given `FRITZ_SAVE_CLIPS` (under
*Test*), which opens the microphone whatever the brain says and keeps each
clip in that folder as a WAV until you delete it (but for one thrown away),
sending nothing; outside that switch, a clip is never kept.

While the microphone is open the bubble also says what can still be helped
([`hearing.ts`](src/avatar/hearing.ts); not to a screen reader, which would
speak into the microphone). From 25 seconds on it counts what is left:
*Listening… 5 s left*. A clip cut off at 30 has "That's as much as I can take
in at once" under its answer. If the loudest he has heard after three
seconds is too quiet to be a voice, it says "I can hardly hear you", or, for
no sound at all, asks whether the microphone is on, until he does hear one.
The clip is sent all the same, and only if the brain hears nothing in it
either (its `stt_failed` says `silent`) does the bubble point to your
microphone, in Settings › Voice.

Esc, with the key still held, throws the clip away: the microphone closes,
nothing is sent, and he says "Forgotten, sir." Nothing more is heard until
the key is let go of and pressed again. To hear Esc whatever app is in front,
he takes it from Windows with push-to-talk's own modifiers (Ctrl+Alt+Esc, as
the key comes), which are down already, from the press until he stops
listening and that Esc has come up (`hold_esc`,
[`hotkeys.rs`](src-tauri/src/hotkeys.rs)): that app never gets that one, nor
its repeats while those modifiers are down, and has every other Esc as ever. If another of his keys or
another app has that chord, he does without. Once it is his the bubble says
so, from five seconds on, *Esc throws this away*, unless it is saying that he
hardly hears you.

One other thing opens the microphone: *Try it*, in Settings › Voice, which
keeps nothing. For ten seconds at most the row shows how loud he hears you
(`mic:level`, on the bubble's own meter), then says whether he heard you
well, hardly, or not at all, by the loudest 50 ms of it (`audio_in::Heard`).
It needs no brain. It is over sooner with *Stop* or *Hear him*, once
push-to-talk is pressed or muted, as another microphone is chosen, or as
Settings goes (closed, or for a tour) or he is quit; and the log says it was
Settings that opened it. The list beside it is Windows' own of what is
connected now, read as Settings is opened or comes to the front, and naming
them opens none.

*Microphone off*, in the tray, his menu and Settings › Voice, mutes it: the
microphone closes if it was open, its key is let go of, so other apps get
the chord, and a small muted sign, DivoraVoice's struck-through circle,
shows over his head the whole time (in the bubble's corner while one shows;
beside the struck-through chain while he hasn't his brain, and the "zZ" of
his quiet). It is kept in `audio.muted` across restarts, which `set_setting`
can't change: each of the three goes by the shell's one way to it. Settings
› Hotkeys says so on push-to-talk's row, where a new key is refused until it
is unmuted. Unmuted, its key is taken from Windows again: the setting's, or
its default when that one can't be used, as at start.

**The brain he runs himself** can't hear until you say so: what it needs
isn't in the installer, as FFmpeg's libraries among it are partly under the
GPL, and it is four times the installer's size. Settings › Voice, and the
first run's last page, offer *Let him hear you*
([`hearing.rs`](src-tauri/src/hearing.rs)). It fetches about 535 MB, once:
faster-whisper, CTranslate2 and PyAV from PyPI, and the Whisper model
`small` from Hugging Face, each checked against the size and SHA-256 pinned
in [`hearing-assets.json`](hearing-assets.json) before it is kept. A fetch
that stops, as it does if you quit or update him, goes on from the last
whole file when you press it again. Then, once he has finished what he is
saying at your desk (he waits five minutes at most, and an answer on Discord
is cut short), his brain starts again, and hears push-to-talk, and voice
messages on Discord without ffmpeg. All of it, about 620 MB, is in `hearing\`
in its folder, and goes with that folder. The button is back if a file of it
goes missing, and after an update that brings other packages, which are about
49 MB. If it then says it couldn't move the old data aside, restart his brain
(Settings › Brain) and press it again. Set `WHISPER_MODEL` in his `.env` to a
model other than `small`, and he fetches that one himself at the first clip.

faster-whisper, CTranslate2 and the Whisper model are under the MIT licence,
and PyAV is BSD-3-Clause; the FFmpeg in PyAV's package has x264 and x265 with
it, which are GPL. They go from PyPI and Hugging Face to your PC: no release
of Fritz has them in it.

## His voice

He speaks with Kokoro, on the CPU, in the shell
([`kokoro_tts.rs`](src-tauri/src/kokoro_tts.rs), with
[`tts_phonemize.rs`](src-tauri/src/tts_phonemize.rs) and
[`tts_tokens.rs`](src-tauri/src/tts_tokens.rs), lifted from DivoraVoice):
espeak-ng reads the text as phonemes, a clause at a time, as it leaves out the
commas and the stops, which are put back for his pauses
(`tts_phonemize.rs`'s `clauses`); Kokoro's model says them in the voice
`audio.ttsVoice` names (George, `bm_george`, by default and in place of any
voice he doesn't have), and his page is handed 24 kHz mono samples
(`tts_synthesize`). A sentence is said whole (one Kokoro can't take whole,
past its 510 phonemes, is halved at a word), and Kokoro is loaded by the
first, which takes a second or so more than the rest, and kept for the ones
after it until he has been quiet for ten minutes. Then it is let go, some
140 MB, and the next line loads it again, in about half a second. The memory
he works in is given back after each line: kept, it would be some 465 MB
more after one long one. One sentence is spoken at a time, on
four threads, so a reply never takes the whole CPU from a game. Nothing he says is logged, only how long it was and how long it
took.

His page plays it ([`speech.ts`](src/avatar/speech.ts)): his hello offers to
voice what he says (`speak-local`) once his voice is there (looked at when
he starts, and again after a fetch in Settings, a token saved or Reconnect),
so the brain sends a spoken question's answer a sentence at a time, and each
is spoken by the shell in turn and played as it comes, after the one before,
while the rest is still being written. Push-to-talk pressed, a question
typed, or the link lost stops him at once, mid-sentence. The bubble stays up
while he speaks, with what the brain heard you say in quotes over his reply,
and he goes on speaking while he is parked. His mouth moves as he speaks
([`lipSync.ts`](src/avatar/lipSync.ts)): everything he says plays through
one analyser, whose level each frame opens his model's `aa` (shut under a
floor, wide at Kokoro's loudest), quick to open and a little slower to
close, at any motion setting. A push-to-talk press to a brain that will
answer aloud loads Kokoro while you talk, so his first sentence isn't kept
waiting for it. The audio plays on Windows' default output, and is opened
only when he first speaks and let go a few seconds after he stops. A typed
question's answer is in the bubble alone, unless Settings › Voice › *Read
typed answers aloud* is on (`audio.readTyped`, off at first): then the `say`
asks for it (`speak`), and the brain sends the answer to be spoken as it
does a clip's. A brain from before that lets the field be, and answers in
writing. While he is to be quiet he isn't asked to. *How he sounds*, there
too, is `audio.ttsVoice`, one of the seven, from the next sentence he makes;
*Hear him* says a line in it (`hear_voice`), which Settings plays itself,
whatever he is doing.

His window is never clicked, and Chromium lets a page's audio start only
after a click unless told otherwise, so every window's WebView2 arguments
(`BROWSER_ARGS`, kept the same in tauri.conf.json) end with
`--autoplay-policy=no-user-gesture-required`, the flag wry adds itself only
when an app passes no arguments of its own. Should his audio still not play
(a device gone, say), a sentence not ended two seconds after it should have
drops the rest of the turn and says so once in his page's console, rather
than holding the bubble up for a voice nobody hears.

His voice isn't in the repo or the installer. Fetch it once, about 122 MB:
Settings › Voice shows whether it is there and offers *Fetch his voice*
while it isn't. A fetch shows which file it is on and how far it has got,
and if it stops, it names the file and why, and offers *Fetch again*; once
it ends well he speaks from the next answer, without a restart. From the
repo, the same files can be fetched with the Python of the brain's
environment instead (or any Python 3.10 or later; it uses the standard
library only):

```powershell
python desktop\scripts\fetch_voice.py
```

Either puts everything in `%APPDATA%\com.divora.fritz\tts\`: Kokoro's
model, its config and DivoraVoice's pack of seven voices, and espeak-ng
1.52.0 (its program, library and data), from DivoraVoice's
`voice-assets-v2` release on GitHub, and ONNX Runtime's CPU build,
`onnxruntime.dll`, out of PyPI's onnxruntime 1.26.0 wheel. Each file is
checked against the size and SHA-256 pinned in
[`voice-assets.json`](voice-assets.json), which both read, before it is
kept: it is written as a `.part` and renamed only once right, espeak-ng's
data is unpacked beside the old (every path checked to stay inside its
folder) and swapped in whole, and a file already there and right isn't
fetched again. Nothing fetched is run by the fetch; the shell later runs
espeak-ng and loads ONNX Runtime from these files, which is why each is
pinned. The brain speaks on Discord with the same files (`kokoro_voice.py`),
but for ONNX Runtime, which it has as a package; `src-tauri/voice-cases.json`
holds the two to the same answers. The app's fetch ([`voice_fetch.rs`](src-tauri/src/voice_fetch.rs))
uses Windows' own WinHTTP, so the system's proxy settings apply, and
follows a redirect only to another https address; the script's `--check`
says whether they are all there and right, without the network. Until it is
all there, the log's `voice: not installed` line names what is missing.

ONNX Runtime and espeak-ng need Microsoft's Visual C++ runtime, which most
PCs have but Windows doesn't come with. On one without it the app copies the
four files they ask for out of its own brain's Python (the installer has them
there) to beside his voice; the brain has espeak-ng find them where they are.
With no brain installed, Settings says to install Microsoft's
redistributable. espeak-ng is started in its folder rather than told its
name, which it can't read with an accent in it. ONNX Runtime is opened
only from that folder, by its full path (Windows keeps an older one of its
own in System32 that the app can't use), and only once the app has loaded
it itself and found it a 1.24 or later: `ort` hangs for good on one it
can't load, so a broken or wrong DLL is refused instead, and the log says
why.

Kokoro-82M (the model, its config and voices) is Apache-2.0; espeak-ng and
its data are GPL-3.0, run as a program of its own and never linked (source:
[github.com/espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng));
ONNX Runtime is MIT. The app's crates for it are `ort` 2.0.0-rc.12 with
`load-dynamic` (nothing downloaded at build time), which also brings in
`ndarray`; the fetch adds `sha2` and `miniz_oxide`, which tauri already
brought in.

## His face

The brain asks his answers at the desk to begin with a mood (dry, pleased,
alarmed or weary), takes it off the words and tells his page
([`face.ts`](src/avatar/face.ts)), and his face shows it while the reply's
bubble is up: dry is his resting face; pleased is his model's `happy` at
0.4 (a VRoid 0.x export's Joy), alarmed `surprised` at 0.5 (or an
expression of its own called `Surprised`, as VRoid exports have), weary
`sad` at 0.4 (Sorrow). An expression eases in over a third of a second and out over a
second; a later part of the reply with another mood eases the first out as
it comes in. It goes as the bubble starts to fade (and comes back while the
cursor brings the bubble back), or as soon as he has to apologise, at any motion setting, and his mouth moves
under it. A model without one of these expressions shows nothing for that
mood, and so does one made to be all or nothing (a binary expression,
which only a weight over a half turns on); and a VRM 1.0 model can make an
expression hold the mouth or the blink still while it shows, which wins
(the owner's VRoid 0.x export, and the placeholder, do neither). Like the
bubble, it waits while he is parked.

Those weights suit a human face. His own body's is made of glyphs, and shows
a mood whole: pleased, the outer ring comes down to hang under his bow tie as
a slight smile; weary, it hangs as a frown, his bow tie half shut; alarmed,
it stretches to a tall oval. Its symbols go on turning along each. For a
mouth he has his bow tie, which pulses with his voice. An answer with no
voice (one typed for, unless he is to read those aloud) has a soft beat
instead while its words come in, unless there is to be no motion
([`lipSync.ts`](src/avatar/lipSync.ts)). It changes size and never
brightness, since it is fast.

## His speech bubble

His replies show in a bubble over his head, on its own panel in the mood's
`--surface-2` (it floats over whatever is on the desktop, so it never
trusts the desktop behind it). The prompt (Ctrl+Alt+F, below) or Settings
› Brain's *Ask him something* asks him: he glances up while
he thinks (the bubble's "…" counts the seconds, "Considering… 7 s", once
three have passed with nothing of the reply), the reply streams in, a
tool's notice shows as a smaller line,
and the brain's last word on the reply replaces what streamed. It holds 6
seconds, or longer for a long reply (50 ms a character, at most 30
seconds), and longer while the cursor is over his window (only while his
eyes follow the cursor: otherwise the app hears nothing of it), then
fades. Settings › Appearance › *His words stay* (`theme.wordsStay`) sets
that hold: *Briefly* is the one just described, *Longer* three times it
(18 seconds to a minute and a half), and *Until I clear them* keeps the
finished bubble up until you ask him again or choose *Never mind* (his
menu, or Esc in an empty box), or a reminder takes its place. A change
counts at once, for a bubble already up too, but the tour's lines keep
their own pace. While words are kept up he keeps to them, as while the
cursor is over him: his habits wait (plan 22, R14), as they do while he is quiet. A turn that fails shows his apology; asking again while he answers
stops the first reply. The bubble doesn't show pictures. Each one he
conjures is kept in a *Mister Fritz* folder in your Pictures (wherever
Windows keeps Pictures, OneDrive's included), named by when it came ("Fritz
2026-12-22 15.04.05.png"), never over a file there, and the bubble's note
says so: "1 picture, kept in Pictures › Mister Fritz". His menu's *Open his
last picture*, under *What he said…*, opens the newest picture in that
folder in your picture viewer. It is greyed out until there is one (it
looks as the app starts, and turns on as he keeps one); if you empty the
folder, choosing it finds nothing and greys it again.
Only a PNG, JPEG, GIF or WebP the brain sent, of 8 MiB or less and whose
bytes are that kind, is kept, eight to a reply at most
(`src-tauri/src/pictures.rs`, plan 22, R33). With no motion, the bubble only fades in and out, and he
doesn't glance or tilt. While he is hidden (the tray, the hotkey, or a
fullscreen app on his monitor) the bubble waits, so a reply that came
meanwhile is there to read when he is back. A menu or a dialog of that app's
is part of it, and he comes back once it has been gone for a second
([`cover.rs`](src-tauri/src/cover.rs)).

His window is 340×640 the first time (shorter on a screen that hasn't the
room), the top 28% kept clear for the bubble (he stands as tall as he did in
300×460). A window you arranged before keeps its size, so he looks smaller
in it until you arrange him taller. Its place is kept with the scale of the
monitor it was on (`avatar.rect.dpi`): on one of another scale, as when a
laptop leaves its dock, he is sized for that one and stands at the same part
of it.

## The prompt

*Ask Fritz* is a small window, hidden until Ctrl+Alt+F (`hotkeys.prompt`),
*Ask Fritz…* in his menu (the tray icon's, or a right-click on him) or a
double-click on him opens it, just above Fritz on his monitor (below
him if there's no room above; where he would stand while he is hidden);
a double-click's opens under the pointer instead, centred on it, the
field's first line where you clicked, kept inside that monitor's work area.
The key and the menu open it with the keyboard in it; after a double-click Windows
usually keeps the keyboard where it was, and the box waits for you to click
in it (see *Clicks on him* above). The key again closes it, or, while it
waits, gives it the keyboard; a double-click on him again, beside the box,
closes it. It doesn't open over the lock screen, another
app's fullscreen window (a game, a video, a presentation), or while you are
arranging him: the key then does nothing, and takes nothing. Where you
would wonder why (he is being arranged, the box isn't ready yet, or Windows
kept the keyboard where it was), his bubble says so in his words, while he
is on the desk; over the lock screen or a fullscreen app, nothing shows.
Enter asks him. The prompt closes
once his window has sent the question on to the brain; a refusal (he isn't
connected, his window is closed) leaves your words in it with the reason.
Under the empty field a line names its keys: *Enter asks · Shift+Enter new
line · ↑ last question* (the last once there is one). It goes as you type,
and gives way to anything his line has to say. His bubble shows a typed
question, cut to 80 characters, in quotes over his reply, as it does one
you spoke.
Shift+Enter is a new line, ↑ in an empty field brings back the last
question, and Esc closes it and keeps what you'd typed; with nothing
typed, Esc is *Never mind* too. Closed by Enter, Esc
or Alt+F4, it gives the keyboard back to the window you were in; clicking
away leaves it where you clicked. Its line says whether he can be asked now,
in Settings' words, and ends in *Earlier ›*, which opens *What he said*
(his last replies, as his menu's *What he said…* does) in the box's place,
with the keyboard, keeping what you'd typed; closing it gives the keyboard
back to the window you were in before the box. Nothing in it moves, and it uses only the text colours
that read well on its panel in every mood.

## What he said

*What he said…* in his menu (or the tray's), and *Earlier ›* in the *Ask
Fritz* box, open a window with the last twenty things he said to you here,
the oldest first ([`said.rs`](src-tauri/src/said.rs),
[`src/said/`](src/said)): his answers, with what you asked, his apologies,
his notes and his reminders, each with its time and a *Copy* button. A web
address in one is a link, shown whole, which opens in your browser. They are
kept in memory only, never written to a file or the log, and are gone once
Fritz quits. Drag the window by its top; *Close* or Esc puts it away and
gives the keyboard back.

## The study scene

Behind your desktop's icons, on every monitor (up to four), Fritz draws his
study in place of your wallpaper
([`wallpaper.html`](wallpaper.html), [`src/wallpaper/`](src/wallpaper)). It is
on by default (`wallpaper.on`), and the first run's *Choose his look* says
so ("His study sits behind your icons, in place of your wallpaper"), with
*Keep his study* and *Keep my wallpaper* (plan 22, R1). Keep my wallpaper,
or Settings › Appearance › *Study scene behind the icons*, turns it off, and
your own wallpaper is back at once, as it is when Fritz quits.

There are three of it (`wallpaper.scene`), and *Which scene*, under that
switch, has them all (plan 28, F3):

- *His study* (`study`, [`src/wallpaper/study/`](src/wallpaper/study)): a
  dark library with a writing desk, a tall clock and a gothic window, drawn by
  code with no picture files. The rose of the window is his seal, in your
  accent. It has the sun or the moon as they are over the town the weather is
  for ([`sky.ts`](src/shared/sky.ts), by the brain's place for it to a whole
  degree; with none, by your PC's clock), and that weather: clouds, fog, rain,
  snow. South of the equator it looks north, as one does there to see them. The
  light through the rose falls on the boards round his feet, two seconds after
  he has come to stand on them; towards the left it comes as near as the window
  can throw it, which is some two fifths across. The clock's hands tell
  your PC's time. Its **candles are his link to his brain** (F4): lit while he
  has it, by day too, and out ten seconds after it goes, as his desk card
  says so. It is a dim room on the light theme as well, where only the cards
  are light, and dark enough at the left at any hour for the white names of
  your icons (7:1 or more against its palest book). It shows no word of yours
  but the cards. A new installation has this one.

  While the *Tyria* card is on, each item in your Guild Wars 2 legendary armory
  stands **in gold on the far shelves** (F6;
  [`gold.ts`](src/wallpaper/study/gold.ts)): a greatsword, a helm, a ring, by
  what it is and never which, and one for two of the same item. As many stand as
  there is room for clear of your cards, 36 at the most and one of each kind
  before a second of any: beside the first five cards and *Tyria* where they
  start, that is 13 on a 1920x1080 screen, 4 on a 1366x768 one and none on a
  1280x720 one, and a card moved off the shelves leaves room for more. The first
  stand nearest the candles, and each stays where it is as others come, until
  the app next starts. They are part of the still picture, on your main screen
  alone, and go with the card. Settings › Layout says so beside its switch.

  Outside, the elm turns with the seasons, at the equinoxes and solstices
  (F6): bare in winter, then buds, leaves, and copper. And on a few days of the
  year something passes the window
  ([`moments.ts`](src/wallpaper/study/moments.ts)), in fifteen seconds at the
  most: a shooting star on the three best nights for them, when it is clear and
  no bright moon is up; a fox, once a winter when it snows; and the
  *visitor*, on the night of a new moon. The days are worked out from the sun
  and the moon, so no list of them runs out. One passes in a day at most and
  none for two days after, some seconds after the scene has come out from
  under your windows, on your main screen, and only while the scene moves: not
  on battery, at Functional, or while he is quiet. Nothing says that one did.
  The page keeps the day of the last and the winter of the fox, two numbers, in
  its own storage. *Rare moments*, in Appearance, has *All*, *Still only* (the
  elm alone) and *None* (a bare elm all year), and the visitor has a switch of
  its own (`wallpaper.moments`, `wallpaper.visitor`).
- *Quiet* (`quiet`): your colour mood's `--bg` and surfaces as one soft light
  that drifts too slowly to see it move, with a circle round him (below). It
  is what there was until version 1.0. A settings file that names no scene is
  from then, and keeps it; Settings offers the study at its top, with a picture
  of each (*He has a room now*), until you choose either, there or in
  Appearance (`wallpaper.offer`).
- *Orrery* (`orrery`, [`src/wallpaper/orrery/`](src/wallpaper/orrery)): he
  stands where the Sun would, on your colour mood's near-black, dark on the
  light theme too. The dial round him is the **day**, all twenty-four hours of
  it: noon over his head, midnight at his feet, brass while the sun is up over
  the town the weather is for (with none, from six to six) and your accent
  while it isn't, with the sun at the hour it is and the moon as far behind it
  as in the sky, lit as it is that night. Beyond it are the six **planets** you
  can see without a glass, each on its wheel where it stands round the Sun
  today, seen from over its north ([`sky.ts`](src/shared/sky.ts)), the earth's
  with its own moon. The outermost wheel is the **year**, and the earth's hand
  points at today on it. The wheels are turned so that the earth and today are
  on the screen and clear of your cards, where there is room. A bead goes round
  him with the seconds, and threads run from him to a mark for each of the first
  five cards, as on Quiet's circle below. Where he isn't, on your other monitors or while he is hidden,
  the Sun itself is at the middle. It comes round him two seconds after he has
  come to stand somewhere, and is one still picture otherwise, painted anew
  every four minutes: it asks the least of the three. The left is all but
  black, for your icons' names, unless he stands towards it himself: then the
  wheels, or the dial, are under them, whose ground is dark enough to read on
  (7:1), but not their lines, their figures, the sun, the moon and the planets.

Whichever it is, there is a little more light near him while he listens,
thinks or speaks ([`doing.ts`](src/wallpaper/doing.ts), F5): at his feet in
the study, round him in the others.

The study is one still picture ([`bake.ts`](src/wallpaper/study/bake.ts)),
painted anew every five minutes, every two while the sun is low, and when its
weather, its candles, its gold, his place or your colours change; the one before fades
out over it in most of a second while the scene moves. The flames, the dust in
the light, the pendulum, the rain or the snow go over it, two to four steps a
second each like a drawing brought to life by hand
([`life.ts`](src/wallpaper/study/life.ts),
[`room.ts`](src/wallpaper/study/room.ts)). Quiet's light
stands where the hour has it and is drawn again as the minute turns, in which
no pixel changes by more than one shade of 255. In all three, each thing that moves
is on a small canvas of its own over the rest
([`overlay.ts`](src/wallpaper/overlay.ts)) and says when it is next to be
drawn; the page sleeps until the soonest, and draws one of them at a time
where two would redraw all that is between them
([`due.ts`](src/wallpaper/due.ts)). What moves goes at your motion
level (slower at Ambient than Rich, one still frame at Functional), and
nothing is drawn while the display is off, while the PC is locked, or on a
monitor where nobody could see it: under another app's fullscreen window (a
game, a video), or behind one window that covers all of the screen but the
taskbar, as a maximised one does. There it stops without hiding anything, so
nothing flashes when it comes back; behind it, one frame every ten minutes
keeps what is seen first true to the hour. A window has to have been there for a
second or so; once it goes, the scene moves again within 0.6 s. Two windows
side by side don't stop it, nor does one Windows says can be seen through.
Fritz himself doesn't mind a maximised window: he steps aside for a
fullscreen one and the lock screen alone. The scene holds still as well while
the PC is on battery or Windows' energy saver is on, and once nobody has
touched the PC for five minutes, until the next key or move of the mouse. His
circle still follows him then, and a ring still flares. Held still, or at
Functional, it is drawn again every ten minutes, to be true to the hour, the
study's clock every minute and the orrery every four. The scene takes no clicks or keys:
the icons above it get them all, and `scripts/check-no-input.mjs` keeps input
handlers out of its page.

With *Quiet*, on the monitor Fritz stands on, his circle is drawn around him
([`circle.ts`](src/wallpaper/circle.ts)), faint, like a watermark: a thin
ring with small ticks that turns once in fifteen minutes, a pixel at a time
(at Rich; slower at Ambient, still at Functional), his place as its core, and the brain's
widgets (clock, weather, his desk, and your agenda and inbox once the
brain has sent them) as small sigils on the ring, each on a thread from
the core. A thread is lit while its widget's news is fresh (the clock for
two minutes, the weather for its half hour, his desk until the next
exchange, the agenda for ten minutes and the inbox for four) and the brain
is connected, and dotted while it isn't;
a spark runs out along each lit one in its turn, one at a time
([`spark.ts`](src/wallpaper/spark.ts)). The nodes sit on the part of the ring that
is on the screen, and clear of the widgets' cards when that has room for
them (below). The circle follows him when you move him (a quarter of a
second behind, the loop running faster while it catches up, the shell
looking again no oftener than every 33 ms while he is dragged), fades while
he is hidden, and goes with him to another monitor; the others show the
light alone. Settings › Appearance › *Parchment grain* (on by default)
gives the scene a grain of its own too, in the mood's blend and a third
of the control window's strength, still, which also hides the faint
banding a big dark gradient can show.

The widgets come from the brain over the one connection his window holds
([`widgetLink.ts`](src/avatar/widgetLink.ts)): on each welcome from a brain
that offers them, it asks while the study scene is on for those whose cards
you have there, the first five until you say otherwise (Settings › Layout; the clock always, as the
others go by its time and zone, and the weather while the study's window or the
orrery's sun goes by it), and for none while it is off (Settings › Appearance; turned on again, or a
card shown again, it asks again, and they come at once), and hands each that comes to the
shell, which passes it on to the scene and keeps the newest of each for a
page that starts later. The brain answers each ask with the widgets it
feeds this desk, and the shell lets go of any other it kept, its card and
its node on the circle with it. Asking for the weather has the brain fetch it from
Open-Meteo about every quarter hour while the desk is connected with its
scene on (one fetch, whoever asks). The agenda and the inbox come to your own desks alone, with
Google on (the brain's README, *Google, read-only, yours alone*); asking
for them has the brain read your calendar at most every five minutes and
your inbox every two while one of your desks is connected with its scene
on, a fullscreen window over it or not (one read, whoever asks, and his own
*what's on today* reads the same). Asking for Tyria has it look at your Guild
Wars 2 account every fifteen minutes, which nothing else does by itself, so
nothing asks for it until you turn its card on, whose switch says so. A card's
words are all here already when it is opened: that asks for nothing more.

On the primary monitor, the widgets themselves sit on the scene
([`src/wallpaper/widgets/`](src/wallpaper/widgets)): the clock (the brain's
time in its zone, hours and minutes, kept between its once-a-minute word,
written as Windows' Region settings write it: its regional format, its
12- or 24-hour clock and the hour's leading zero (in the digits 0-9; a
format with its own digits keeps them as it writes them), read as the
scene starts), the weather (its town, by the first part of its name, and
when Open-Meteo read it, by the clock; now, what it feels like, today's
high and low, the wind; and where it is large, with its town alone in its
head, the next twelve hours in a sentence and a drawing, below) and his desk (the last
question and answer at a desk of yours, and when, by the clock; over it,
in larger words than theirs, the note he left himself there with his
`desk_note` tool, on three lines at most, and when: a *New note* for its
first hour. With a note there the question has one line, not two, and the
answer three, not four), and on your own desk with Google on, your agenda
(what is left of today on your calendar, by the brain's clock: an event
under way as *now*, a day's as *all day*, the rest at their start in the
brain's zone, written as the clock is; five at most, then *and more
today*; from midnight until the new day's comes, *Today's isn't in yet.*)
and your inbox (how many are unread, *25+* at twenty-five or more, and
the newest three subjects, each on its line). They go from a desk when
the brain no longer sends them (Google turned off, or the desk linked to
someone else, and the brain started again): it says so as the desk
connects.

Each is an engraved plate (plan 28, F8;
[`widgets.css`](src/wallpaper/widgets/widgets.css)): your mood's surface, 92%
opaque so that its words hold over whatever of the scene is behind (wholly so
with Windows' transparency effects off), a double hairline in his gold with its
corners scooped out (round ones in a WebView2 without `corner-shape`), a gold
lozenge in each, its title in the theme's display face and times and figures in
its monospace. The outer edge is in your accent where that isn't the house's. A
card is drawn in one of two sizes
([`measure.ts`](src/wallpaper/widgets/measure.ts)'s `largeOnes`): **large**, 300
pixels wide with its main figures at 40 to 44, where it would then be wholly on
the screen and over no other card, else **small**, as it was before plan 28,
with the same facts. So a card you put close to another isn't drawn over it.
*Drawings on the cards* in Settings › Layout keeps them all small.

A large weather card has the next twelve hours (plan 28, F10;
[`forecast.ts`](src/wallpaper/widgets/forecast.ts)), by the clock card's time.
One sentence, made by rule and by no model: *Rain from about nine* from a chance
of 50%, *Perhaps rain about nine* from 25%, *Rain until about four* while it
falls (or what it turns to, *Rain, then snow about ten*: a worse kind at once, a
lesser once the last of the worse is over; to or from freezing rain, without the
*then*, or it is wider than the card), else *No rain likely*, never that there will be none; snow, thunder and
freezing rain by their names. Open-Meteo's chance is of the hour before its
time, so rain by its figure for ten o'clock is rain from nine. Under it, how
warm it will be in gold, the warmest and the coldest said, and a bar in your
accent for each hour's chance of rain, where any is 25% or more. An older brain
sends no hours, and one that has been away leaves too few after six; then there
is neither. The weather has ten marks of its own
([`weather.ts`](src/shared/weather.ts)), one for whatever it is and a plain one
for a code none of them knows, on the card's head and on his circle's node.

A large clock card has the day under its date (plan 28, F11;
[`day.ts`](src/wallpaper/widgets/day.ts)): the sun's way over the horizon,
higher the higher it stands at noon, where it is on it now (on the horizon,
hollow, while it is down), when it rises and sets, and the moon with as much of
her lit as there is. They are worked out here
([`sky.ts`](src/shared/sky.ts)) for the place the weather came for; that is told
to the nearest degree, so a rise and a set are said to five minutes. With no
weather heard, from an older brain, or where the clock's zone isn't the weather's
town's, there is no day on it. A large agenda has a ruler from this hour to
midnight with each event at its length and a gold mark at now, *in 40 min* (or,
while the last of them is under way, *until 4:30 PM*, *until Wed* for one that
ends on another day, and *more later* where the brain has more than it told of),
and how many are left at a time of day; an event of the whole day is on its line alone.

On a large inbox, how many are unread is pressed into wax over its edge too
(plan 28, F12), or under it where the card is at the top of the screen; none with
nothing unread, nor once the count isn't fresh. On a
large desk his note is a calling card: a darker plate with a gold edge, and
parchment on the light theme.

What is new on a card has a small lozenge in the margin beside it, whole for
three seconds, then an outline for three, then nothing (plan 28, F13;
[`ink.ts`](src/wallpaper/widgets/ink.ts)): a new event or one moved, a new mail,
his note, an exchange, the weather when it is another. A card's first word has
none, nor what only comes into view because the one above it has gone: with
twenty-five or more unread, where nobody knows which of the two it is, only a
mail on top of one that was there has a mark. An old mail marked unread again
has none, nor have those it stands among.

A card shows once its widget has said something, and explains
itself in words, never by fading (plan 22, R25): the agenda and the inbox
say *as of 10:20 PM*, when his brain read them, while they aren't fresh;
the weather and his desk always say when theirs is from; and the clock
keeps time by itself, so it says nothing of the kind. A time a day old or
more is said by its day (*as of Dec 21*). Ten seconds without his brain
([`adrift.ts`](src/avatar/adrift.ts), as his own page counts them), one
card, his desk's, says *Without his brain since 10:20 PM*, the time of the
last word from it, and the agenda and the inbox say when they were read
whatever their time left. With his desk hidden another card says it, in place of
its drawing if it has one; a link that drops and mends sooner changes no
card (the threads go dark at once). Until something is asked at a desk of
yours after his brain starts (it keeps the last exchange in memory only),
his desk says how: *Nothing asked of him here yet. Press Ctrl+Alt+F.*, by
the key the shell holds for it. They sit in two columns at
the left of the screen until you move them, on a work area 709 pixels tall or
more, by the size of a card's own text, and wide enough for the two, with room for
each to be large; if you had placed one before there were large ones, the rest
stay where they sat then, until you put yours back and he next starts (the clock, the weather and his
desk down the first, your agenda and inbox down the second, apart and
clear of him and his circle at his first spot on a landscape main screen
1280 CSS pixels wide or more; on a narrower one, such as 1920x1080 at 175%
or 1366x768 at 125%, or one on its side, move them where you want them).
Your desktop's icons draw over the study, so the first column starts past
them, and the second makes way as far as leaves him his room: past one
column of icons on such a screen of 16:10 or wider with the taskbar at its
foot, and past three on one from 1440 across; with more, or on a squarer
one, the cards go as far as there is room and the rest of the icons are
over them. How many columns there are is worked out from how many icons
Windows has and how far apart
([`desktop_icons.rs`](src-tauri/src/desktop_icons.rs), which asks Explorer
for those two numbers and whether they are shown, every half a minute), as
they fill the screen from the left; where each one is isn't asked, so if
yours are elsewhere, move the cards. A card moves off a new column of
icons, and not back as they are deleted until he is started again. One you
have placed stays where you put it;
wherever the cards are, his circle keeps its nodes clear of them: where
they would be with no cards while that is clear, else on a stretch of the
ring clear of the cards, as long as one has room for them all apart (else
where they would be, some under a card's glass);
where each sits is kept in
`widgetLayout`, as a share of the screen less the taskbar, and they grow
with a tall monitor. Nothing on them moves, and the page takes no click: one
on a card is the mouse hook's to see.

A card that has more to say than it does has a small arrow by its corner, and
a click on it, on your bare desktop, opens it (*Clicks on him* on); another
shuts it. Open, it has:

- *the clock*: the month, when the sun rises and sets and how long it is up,
  as its drawing has them, and the moon by name with when she is next full,
  or new;
- *the weather*: seven days, each with its sky, its chance of rain from 25%
  up and its lowest and highest, drawn on the week's; on a small card its next
  hours too;
- *his desk*: your last question, to two hundred characters, and the whole of
  his answer, to a thousand or twenty-four lines, and the three before it, cut
  short;
- *your agenda*: all that is left of today, with how long each is, then each
  of the next six days that has something on, up to sixteen lines;
- *your inbox*: who the newest ten are from, about what, and when;
- *Tyria*: each of the day's objectives and the week's, how far each is,
  those with a reward to claim first and those claimed last, and how long the
  week has.

It lies over the cards beside it, wider if its lines are long, and is drawn in
from an edge of the screen it would reach past. Several may be open, the last
opened over the others, and each stays as you left it, through a restart too
(`cards.open`, in the order they were opened). *Cards that are open*, in
Settings › Layout, turns each without a click on it. A card is placed and
sized as it is shut, and the copy there has it so. One that is to say less
says no more opened: his desk with *His note only* and the inbox with *Count
only* don't open, and the agenda with *Times only* has its days by their times
alone. The bells and the omen have said all they know. By a brain from before
this only the clock opens, and his desk where its last exchange is cut short.

You move them in Settings › Layout
([`sections/Layout.tsx`](src/control/sections/Layout.tsx), plumbing from
Lorraine): a small copy of your main screen less its taskbar, with a chip
for each card at its card's size (the scene measures its cards and says,
[`measure.ts`](src/wallpaper/widgets/measure.ts) and
[`widget_layout.rs`](src-tauri/src/widget_layout.rs); a card not drawn yet
is shown at its usual size on that screen; it says where each card is
too, in the monitor's own pixels, for Fritz's hop to one, plan 18's M7).
While the scene is on, the copy draws the cards themselves by the scene's
own code, words and all
([`LayoutScene.tsx`](src/control/sections/LayoutScene.tsx)), with the chip
as the edge round one; a card whose title would be too small to read there
(in a narrow window, on a very wide screen, or one you made small), or for
which nothing has been heard, has a chip with its name instead. Fritz's window is outlined where he
stands, over the cards as on the desktop, with his circle's ring while the
scene draws one. *Peek* puts
Settings out of sight while you hold it with the mouse, Space or Enter, so
you see the scene behind it: two seconds at least, thirty at most, and two
once a finger or a pen lifts from it ([`peek.rs`](src-tauri/src/peek.rs)); other apps' windows stay
where they are. *Move his cards…*, on the tray's menu and his, opens Settings
here.
Each card has a switch there (`settings.cards`; plan 28, F9). Three are off
until you turn them on, and have no node on his circle (plan 28, F14): *Bells*,
the next thing he will remind you of, by its day if that isn't today, and the
last reminder that came, for half a day; *Omen*, your card of the day out of
his old deck, on a large card with its picture, upside down when it lies so;
and *Tyria*, the day's vault in Guild Wars 2 as a pip an objective, and how
long until the day resets there (in his study, your legendaries in gold as
well). They sit under your inbox at first, small on
a screen with no room for more, and on a short one the omen goes under his
desk. One you hide is
nowhere on the desktop, its node goes from his circle, and he isn't asked for
it (but for the clock, which the others go by, and the weather while the room's
window shows it or the orrery's sun goes by it). Four can say less: his desk *His note only*, the agenda *Times only*
(each until when, and how many are all day), the inbox *Count only*, his bells *Times
only*. The chip
of a card that isn't on the desktop has a broken edge and says why, *hidden* or
*needs Google*.
Press a chip to choose it (or
Space or Enter on it) and drag it, or move it with the arrow keys (Shift
for five steps, Alt for a tenth of one). A dragged card is put on the line
its edge comes near: the screen's edges, the icons' band, another card's
edges, or a small gap beside one; hold Alt to put it anywhere. Cards that
lie over one another have a broken edge in the warning's colour and are named
under the copy, but for one that isn't on the desktop. The *Across* and *Down* sliders put the chosen card
without a drag, and the size slider draws it from half to two and a half
times its size, on top of the screen's own scale; *Put back* returns it
to where it sat at first, and *Put all back* every card. *Undo*, or Ctrl+Z
while the focus is in Layout, takes back the last change (a whole drag, or
a run of keys, is one; the last 100 are kept until Settings is loaded
anew), and *Back to how they were* all of them. A change shows at once and is saved a moment
after the last (at once when you let go of a drag or a slider, or put a
card back), one save at a time, and the scene moves the card when it
hears the settings. A card moved or sized there is kept on the screen at
the larger of its size then and its usual one (his desk's at its
tallest, note and all, with its line for when he is without his brain, so
it stays there whatever he says; a desk put low down before either came,
so that it now runs past the bottom, needs moving once; the agenda's and the inbox's at their fullest, five
events and a line saying there are more, three subjects; the clock's and the
weather's at their widest usual words, though longer ones can still
widen them), and is never sized past the screen; a place saved by hand
need only have its corner from 0 to 99% across and down. The places are set
only through Settings › Layout's own commands (`place_widget`,
`unplace_widget`), which check them; `set_setting` refuses
`widgetLayout`. With the study scene off, the cards aren't drawn, and
where you put them is kept for when it is on. While it is on, each card's row
says how it stands ([`cardStates.ts`](src/control/cardStates.ts)): that it is
up to date, or what it wants, as in *Needs Google, on your own desk* or *Needs
a town*, or how long ago one that isn't fresh was heard; with Google on but
nobody signed in to it, in a brain Fritz runs, that it waits for you to. While
he is without his brain, one row says so for them all. The shell tells Settings alone which the brain
feeds this desk and when each was last heard (`widget_states`,
`widget:states`), and not in that what one says. Their words it gives to the
study scene and, for the copy, to Settings when it asks (`widgets_now`); no
other window.

How it gets there ([`wallpaper.rs`](src-tauri/src/wallpaper.rs), plumbing from
Lorraine): each monitor's page lives in a hidden window of its own. The
shell asks Explorer for the desktop's wallpaper layer, a `WorkerW` window
below the icons ([`workerw.rs`](src-tauri/src/workerw.rs)), makes a plain host
window there for each monitor ([`host.rs`](src-tauri/src/host.rs)) and moves
the page's WebView2 controller into it. A watch looks every 600 ms, and
builds a monitor's window anew (its page reloads) when Explorer restarts,
when the monitor moves, changes size or scale, or is plugged in, and when
the PC wakes from sleep; an unplugged monitor's goes, and a host the
desktop's new layout has moved off its monitor is put back. After an Explorer
restart the scene is back within a few seconds. Another live-wallpaper app
in the same layer (Wallpaper Engine, Lively) hasn't been tried with it.

## Build

Node 22.12+, 24 or 26+ (what the locked vitest runs on), pnpm (the version
in `package.json`'s `packageManager`), Rust stable (MSRV 1.89, MSVC toolchain) and the Visual
Studio C++ Build Tools. From `desktop/`:

```powershell
pnpm install
pnpm build                                     # checks, type-checks and bundles the pages into dist/
cargo build --release --locked --features custom-protocol --manifest-path src-tauri/Cargo.toml
```

The app is `src-tauri/target/release/mister-fritz-desktop.exe`. For the
installer (*Installing*, above), one command does both and bundles it:

```powershell
pnpm build:cinema                              # the page a film is watched on, which his brain carries
$env:FRITZ_BRAIN_PACK = "C:\fritz-brain"
python ..\scripts\build_brain_pack.py $env:FRITZ_BRAIN_PACK   # his brain, for the installer to carry
pnpm tauri build                               # the same build, then the installer
```

It is `src-tauri/target/release/bundle/nsis/Mister Fritz_1.1.0_x64-setup.exe`
(the version is `tauri.conf.json`'s, kept the same in `package.json` and
`Cargo.toml`). The first time, the CLI's bundler downloads NSIS 3.11 and
its `nsis_tauri_utils` plugin (0.5.3) from Tauri's own GitHub releases,
checks each against the hash pinned in the CLI, and keeps them in
`%LOCALAPPDATA%\tauri` for every build after.

The brain's half is a folder, the brain pack: Python, the packages
[`brain/lock.txt`](brain/lock.txt) pins, his code as last committed, and
their licences. The installer carries the one `FRITZ_BRAIN_PACK` names
([`windows/hooks.nsh`](src-tauri/windows/hooks.nsh)), and the desk alone,
with a warning as it is built, when that isn't set. Keep the folder's own
path short: NSIS can't open a file whose whole path is past 260 characters,
and the longest in the pack is 150. Compressing it takes a few minutes. The
desk's own licences are gathered as the installer is built
([`scripts/licences.mjs`](scripts/licences.mjs)), and a package under one
nobody has looked at stops it. CI does that part on every push.

The ones people download are built on GitHub by
[`installer.yml`](../.github/workflows/installer.yml), never here. Run by
hand (Actions › *Installer* › *Run workflow*) it builds one, installs it
there, runs him, upgrades him while he runs, updates him as he does it
himself, uninstalls him, and then does the upgrades again from the newest
published version, to see that his settings and a reminder come through
([`try_installer.py`](../scripts/try_installer.py)), starts Google's parts in
his brain as the desk fetches them, to list his Google tools without signing
in ([`try_google_parts.py`](../scripts/try_google_parts.py)), and keeps the
installer as that run's artifact for two weeks. On a tag, `desktop-v` and the version
in `tauri.conf.json`, it then drafts a release with the installer, its
SHA-256, GitHub's attestation of what built it, and `update.json`, which
tells the copies people have about it, and what is new in it. That comes from
[`whats-new.json`](src/shared/whats-new.json), which Settings and his bubble
show too: write one to five short lines there with each new version (a test
holds it to the version, and to what older copies will read). Nobody sees the draft until you press
*Publish*. Leave *Set as the latest release* ticked there: the latest is the
one they ask about.

- **Always pass `--features custom-protocol`** to any `cargo build` or
  `cargo test` you run yourself. Without it the exe is rebuilt as a dev build
  that loads `http://localhost:1431`, and the window stays empty. To
  type-check only, `cargo check --manifest-path src-tauri/Cargo.toml` is safe.
- **`--locked`, and the exact Tauri pins in `Cargo.toml`, matter**: tauri
  2.11's own version ranges also accept the 2.12 runtime crates, and that mix
  does not compile. Move tauri, tauri-build, tauri-runtime, tauri-runtime-wry
  and tauri-utils together, never one at a time.
- **The pages are embedded in the exe at compile time**: after any change to
  a page (`avatar.html`, `control.html`, `prompt.html`, `said.html`, `tour.html`, `wallpaper.html`) or under `src/` or `public/`, run
  `pnpm build` *and* the cargo build again.
- **Quit Fritz before you build.** Windows won't let cargo replace an exe
  that is running, so a build while he is up ends with `error: failed to
  remove file` naming `mister-fritz-desktop.exe`, then `Access is denied.
  (os error 5)`. Quit him from the tray (*Quit Mister Fritz*) and build
  again.
- **Smart App Control** (Windows 11) blocks the Tauri CLI's unsigned native
  module on some machines, so `pnpm tauri build` fails with "An Application
  Control policy has blocked this file". The two commands above are what it
  runs, minus the installer, and need no CLI. For the installer, the same
  CLI can be built from source, so no prebuilt module of its own runs:
  `cargo install tauri-cli --version 2.11.5 --locked` (its crates are a
  download of their own), then `cargo tauri build` from `desktop/`. Its
  bundler still runs the NSIS it downloads (`makensis.exe`), which Smart
  App Control may block the same way, and the installer it makes loads
  the downloaded `nsis_tauri_utils.dll`; this route is untried.
- **Microsoft Defender may take a fresh build for malware.** The exe and
  the installer are unsigned, and Defender's machine-learning detection (a name ending in
  `!ml`) can quarantine one. If a build vanishes, or won't start, look in
  Windows Security › Virus & threat protection › *Protection history*.
  *Restore* puts the exe back, but Defender may find it again; *Allow on
  device*, on the detection it then raises, is what keeps it. It can also
  be submitted to Microsoft as a false positive, through Microsoft's file
  submission page (microsoft.com/wdsi/filesubmission). A submission
  Microsoft clears covers that one file, by its SHA-256 (`Get-FileHash`
  shows it), so every rebuild is a new file to Defender and may be flagged
  again. Signing might help, though it doesn't stop these detections (a
  signed app has been flagged too); he isn't signed
  ([plan 17](../plans/17-desktop-phase-5.md), question 4).

`pnpm build` refuses an avatar, prompt, *What he said*, tour panel or study-scene page
that could animate outside its paced loop. `scripts/check-paced.mjs` reads our own
modules each page reaches (`scripts/reach.mjs` follows the imports;
packages are listed, not read) for requestAnimationFrame, setAnimationLoop,
the Web Animations API and motion set from code.
`scripts/check-no-css-animation.mjs` reads every stylesheet the page
reaches for @keyframes, animation, transition and smooth scrolling, then,
after `vite build`, the built page's stylesheets, packages' included; a
built page it refuses is removed, so the cargo build that follows stops
rather than embed it. `scripts/check-no-input.mjs` refuses a study-scene
page that takes a click, a key, a touch or the wheel.
`scripts/check-css-vars.mjs` refuses a stylesheet's `var(--name)` that
names a custom property nothing sets (no stylesheet declares it, and no
page's code writes it), unless it gives a fallback: an unset one is
silently nothing, as the first run's tick box's focus ring once was. `pnpm sync:divora` compares
`src/divora/tokens.css` with DivoraVoice's tokens at the commit its header
pins (it reads GitHub, so it isn't part of the build; `--sha <sha> --write`
takes another commit's tokens and pins it).

## Test

```powershell
pnpm test:run                                                        # the pages ("node" and "dom" projects)
cargo test --locked --features custom-protocol --lib --manifest-path src-tauri/Cargo.toml   # the shell
```

CI's `desktop` job (`.github/workflows/ci.yml`, on `windows-latest`) runs
both on every push to `master`, every pull request and nightly, with `pnpm install --frozen-lockfile`,
`pnpm build` and `cargo check` besides, under Rust 1.89, the MSRV. Nothing
in CI runs the overlay, the hook or WorkerW: [docs/SPIKE0.md](docs/SPIKE0.md)
is the overlay's and the hook's checklist, and the build plan's Phase 3 gate
(§ 6) the study scene's. The shell's tests make a host window under a plain
parent, never in the real wallpaper layer.

`FRITZ_SHOW_SETTINGS` set to anything shows the control window at start, for
a run nobody clicks; set to a section (`brain`, `hotkeys`, `appearance`,
`model`, …), or to a place in one (`about-updates`; `CONTROL_ANCHORS` in
`lib.rs` has them all), it opens there, and set to `wizard`, at the first
run. The two that only the brain Fritz runs has (`data`, `discord`) come
once the window has heard of it, so for those it may open at Brain. Without
a token it opens at the first run, unless a section or a place is named. In a debug build,
`FRITZ_PRETEND_AVATAR_NO_READY` has his window never say it has started, and
`FRITZ_PRETEND_SAY` asks the brain its text once he first connects, as Ask
would, and `FRITZ_SAVE_CLIPS` set to a folder opens the microphone while
push-to-talk is held and saves each clip there as a WAV, for a live check of
his ears (a release build reads none of them).

A debug build has no brain beside it: `FRITZ_BRAIN_PACK` names one to run, a
folder made by `python scripts/build_brain_pack.py OUT` at the repository's
root (a release build never reads it). The pack carries the cinema's page,
which `pnpm build` or `pnpm build:cinema` has to have built. With `--cinema` it
is the cinema alone. It uses the same
data folder as an installed Fritz, so quit that one first: started beside it,
the build only opens the other's Settings. `the_real_brain` starts and stops such a pack
with a folder of its own: `-- --ignored --nocapture the_real_brain`.

His voice's real tests (espeak-ng's and Kokoro's) need the fetched files, so
they are `#[ignore]`d: run them with `FRITZ_TTS_TEST_DIR` set to the folder
(`%APPDATA%\com.divora.fritz\tts`, read, never written) and
`-- --ignored tts`.

## Which model he wears

The first of these that loads:

1. A model of yours: the one you chose in Settings › Model or the first run
   (`avatar.vrmPath`), else `%APPDATA%\com.divora.fritz\avatar\fritz.vrm`.
   The app only reads it, and it is never committed.
2. His own body, `public/fritz.vrm`, which ships with the app (the next
   section).
3. The placeholder, `public/placeholder.vrm`, if even that won't load. It is
   generated and CC0: `python scripts/make_placeholder_vrm.py` rewrites it,
   byte for byte. The tests use it too.

So to see his own body, press *Take it off* in Settings › Model for one you
chose, and move the one in his folder out of it and load him again. Settings ›
Model says which he wears, and why when it isn't the one you meant.

It also has him to turn round: drag him, or use *Front*, *Side* and *Back*;
**+** comes closer, and then a drag up or down moves over him. It is he who
turns, so his coat's tails swing. The *Hard poses* under *Advanced* bend what
is hard to make (his shoulders, elbows and hands) and are only for looking at:
he never takes one on the desktop, and *Standing* ends one. *Bow*, *Listen*,
*Read*, *Write*, *Check the time*, *Conjure*, *Snap his fingers* and *Lay a
note* to either side are his own animations, the ones he does on the desktop
(above); and so are the row after them, his three moods, each with the face it
has, and his habits. He does each over and over until you choose something
else, and whatever the motion is set to. *Vanish* is how he goes and comes
back when he goes to a card (above): a patch at a time, each patch's edge lit
in the theme's accent, or, with *Motion* below *rich*, a plain fade
([`src/avatar/dissolve.ts`](src/avatar/dissolve.ts)). In patches his glyphs
aren't cut: they draw in to the middle of his face (and what he holds that
glows, to where he puts it away), and come out from it as he comes back; and a
dozen wisps burst from across him as he begins to go and as he begins to come
back, gone in half a second, before he is
([`src/avatar/burst.ts`](src/avatar/burst.ts)). Each material of his has a
twin for it, made and compiled when he is put on, before he is drawn, and worn
only while any of him is gone. He holds still only once he is all there again.
He is drawn with the desk's own lights, tint, motion and wisps
([`src/avatar/stage.ts`](src/avatar/stage.ts)) by
[`src/figure/figure.ts`](src/figure/figure.ts), which is loaded, three.js and
all, only once that section is in view. He holds still, and nothing is drawn,
20 seconds after you last touched him, or once another window is in use and
the pointer isn't over him (an animation goes to the end of its round first),
and as soon as the section is out of view. A minute after Settings is closed,
which only hides its window, he is let go of altogether; open there again, he
is back in about a quarter of a second, turned and posed as you left him.

## His body

[Plan 18](../plans/18-fritz-model.md) gave Fritz a body of his own, the
eldritch butler, and the app wears it unless you give him a model of yours
(*Which model he wears*, above). He is 1.9 m and eight and a half heads
tall, in a tailcoat whose tails swing, a vest, a cravat, trousers, shoes and
gloves, each in a flat colour of his own with an outline. Where a face would
be there is a hollow, and in it his glyphs: two rings that turn opposite
ways, and his bow tie in the middle, glowing in the theme's accent (*His
face*, above). What he does is at the top of this page: he bows and
listens, reads a tome, writes with a quill, looks at his watch, conjures
with a second pair of hands and snaps his fingers, shows his moods, has
habits of his own, trails wisps, and goes to a card.

All of him ships with the app, so nobody needs Blender to run it:

- `public/fritz.vrm`, his body: a VRM 1.0 file of about 1.4 MB;
- `public/anims/*.vrma`, his fifteen clips: `bow`, `listen`, `read`,
  `write`, `watch`, `conjure`, `snap`, and `lay_left` and `lay_right`,
  each the other's mirror; his moods `pleased`, `alarmed` and `weary`; and
  his habits `cuff`, `cravat` and `glyphs`.

How the desk plays them ([`acts.ts`](src/avatar/acts.ts),
[`clips.ts`](src/avatar/clips.ts)), dissolves him
([`dissolve.ts`](src/avatar/dissolve.ts)) and takes him to a card
([`hop.ts`](src/avatar/hop.ts)) is the desk's own code, not the file's.

### A tour of him

Settings › Fritz › *Give a tour* has him show what he does in about two
minutes ([plan 20](../plans/20-demo-tour.md)): he bows, shows his face and
moods, reads, writes, conjures and looks at his watch, rings each card of
the study, goes to his desk card and back, names where else he is, and
turns round up close. A small panel beside him carries each step's caption
and Back, Pause, Next and Stop, each with its key on it (←, Space, →, Esc;
Enter is Next too). A line along its top edge says how far the step has got,
and holds while the tour is paused; a click on a dot goes to its step. It is
scripted and local: nothing goes to his brain or anywhere else, nothing of
his memory, schedules or cards is touched, and it needs no brain at all.

A step that can't be shown says why: your windows are in front of his cards,
his study is off, his brain hasn't sent his cards yet, you have hidden them, he
isn't on your main screen, there is no room for him beside the card, or the model he wears can't
vanish. Where that is a window (Win+D clears them all; the panel stays) or
something soon over, *Try again* plays the step again, and the step waits a
little longer for it.

Your own business ends the tour at once (his keys, a double-click on him, *Ask
Fritz…*, a question, a reminder, Hide, Arrange, a fullscreen app), and he goes back as he was, hidden again if
he was hidden. The row then says why it stopped and offers to carry on from
that step (*Carry on*), or to *Start again*; it does until a tour is next
given, or Fritz quits. One stopped on its last step has nothing left to carry
on, and one stopped on its first is given from its start. At *functional*
motion he doesn't move: each step shows its caption, his bubble and his face,
and the panel draws no line. He says his lines aloud where his voice is
installed, unless *He speaks his lines* is unticked (`tour.spoken` in
`settings.json`, also the panel's sound toggle). The first run's last step
offers it (*Show me*, *Not now*) until it has been answered
(`tour.offered`), and again on every replay.

### Where his scripts are

He is built by scripts, not modelled by hand, all in [`model/`](model/README.md):

- `build_fritz.py` and the other `fritz_*.py` files beside it build his
  body, rig, springs, glyphs and props, headless in Blender, and export the
  VRM;
- `fritz_clips.py` writes his clips, in plain Python with no Blender;
- `review.py` renders him and checks his numbers;
- `run.py` runs a build script in the pinned Blender;
- `model/design/` holds what makes him Fritz, as data the scripts read: his
  proportions, garments, rig, face, palette, springs, props and clips, and
  the file's meta.

The model sheet, `scripts/model_sheet.py`, draws his proportion table from
the front, the side and the back.

### Rebuilding him

Only after a change to the scripts or to `model/design/` that shows on him.
The build needs Blender 5.2.5 and the VRM add-on 4.10.5, unpacked under
`%LOCALAPPDATA%\Programs` and checked against the hashes in
[`model/README.md`](model/README.md#the-tools-pinned). It refuses any other
version. From the repo's root, with any Python 3.11 or later:

```powershell
python desktop\model\run.py --out desktop\public\fritz.vrm
python desktop\model\fritz_clips.py
```

Commit what they write with the change. `--check desktop\public\fritz.vrm`
in place of `--out`, and `--check` alone for the clips, writes nothing, and
exits 1 if a committed file isn't what the scripts build. To look at him
first:

```powershell
python desktop\model\run.py --script review.py --out-dir $env:TEMP\fritz-review
```

Pictures of him stay out of the repo: the review and the model sheet write
only outside it. CI never runs Blender. `tests/test_model_*.py` check what
the scripts decide, the committed body's shape, weights, colours and props,
and his clips. [`fritzModel.test.ts`](src/avatar/fritzModel.test.ts) checks
the file against plan 18's budgets: VRM 1.0, 1.85 to 1.95 m tall, and at
most 30,000 triangles, 12 materials, textures 1024 a side and 6 MB.
[`acts.test.ts`](src/avatar/acts.test.ts) plays every clip on him, at every
frame, and keeps him inside his window. [`model/README.md`](model/README.md)
has the rest, and what to do if a headless export ever fails.

### A model of yours instead

A VRM of yours always wins. *Choose…*, beside *A model of yours* in the first
run's *Choose his look* and in Settings › Model, has you pick a `.vrm` file in
Windows' own window ([`choose.rs`](src-tauri/src/choose.rs)), and he puts it
on at once (plan 22, R11). It can be up to 256 MiB. A file with no VRM in it, or
a larger one, is refused, and what he wears stays; one he then can't load
leaves him in his own body, and the row says why. He wears it from where it is
(`avatar.vrmPath`): the app only reads it, and never moves it, changes it or
commits it, so leave it there. *Take it off* gives him his own body back, or
the model in his folder if there is one.

Or put it in his folder as `%APPDATA%\com.divora.fritz\avatar\fritz.vrm` and
press *Load*: he wears that one while none is chosen. To have his own body back
from it, move your file out of that folder, then load him again.

A model of yours keeps its own face, which shows his moods as a person's
expressions (*His face*). It mimes his work with its arms, with no tome or
quill to bring out, and one whose bones have no humanoid names only idles.
It has no glyphs, props or wisps: those are his.

### What he costs

Measured on 18 December 2026 on the owner's laptop, where Windows draws him
on the Intel integrated GPU and the discrete one stays asleep. Each row is
three runs of a minute by the GPU step in [docs/SPIKE0.md](docs/SPIKE0.md),
with the study scene on. The figure is how much more of that GPU's 3D engine
is busy while he does it than while he is parked: the mean, then the lowest
and highest run.

| He is | Motion | More than parked |
|---|---|---|
| idle | ambient | 1.4% (−1.1 to 4.5) |
| idle | rich | 6.3% (5.2 to 6.9); likely too high, as the parked figure was low that time |
| reading, over and over | rich | 2.6% (0.2 to 4.1) |
| conjuring, over and over | rich | 3.1% (1.6 to 4.6) |
| speaking | rich | 3.9% (3.7 to 4.4) |
| going to his desk card and back, every 7 s or so | rich | 4.4% (3.9 to 4.8) |

Plan 18's limit for these is 8.4%, one and a half times what Spike 0
measured. It also hoped to keep the trip's busiest second under 15%: it is
32%, about as high as conjuring's. The
trip to a card cost 12.1% until the study scene stopped redrawing the whole
screen 30 times a second for it. In all of these it still drew the whole of
it 10 times a second. Most of what that GPU does is
the study scene and the rest of the desktop, 10 to 15% of it with him
parked. On 24 December, in a build of 0.10.0's code, it was 11 to 15% with
the scene on, whether he was idle or parked and even with a maximised window
over all of it. With the scene off it was 5% with him idle, and nothing with
him parked. Since then the scene draws the whole screen only every five seconds
([plan 26](../plans/26-efficiency.md), E3): its page by itself, in Edge on
the same GPU, went from 11.9% to 3.3%, and to 0.3% on a monitor he isn't on.
It also stops behind a maximised window. In the app, on the evening of
24 December and with him idle, that GPU was 8.2% busy with the scene in view (6.0 to 10.0; 12.9 to 14.0
just after the PC was unlocked), 4.4 and 4.9% under a maximised window, and
about 3% with energy saver on or nobody at the PC. Since plan 28's F1 each part
of the scene is drawn only when it is due, and the whole screen once a minute:
its page by itself, measured the same way on 27 December, went from 3.6 and 3.8%
to 1.2%, and to nothing that counts while it holds still. In the app that hasn't
been measured yet. That is *Quiet*. *His study*, the same way, takes 0.7 to 0.8% in
fair weather and 1.5 to 1.9% in heavy rain (Quiet, the same day, 1.1 to 1.3%), and
holds up to some 60 MB more memory than Quiet on each monitor.

What he holds of the PC's memory, `scripts/memory.ps1` says: the desktop app
and each of its WebView2 processes, the brain, and Ollama, at the moment you
run it. The desktop app held 594 MB of RAM soon after its start, 839 once he
had spoken, and 963 once Settings › Model had been seen, in that build, which
kept it all until he quit. Since then he lets go of his voice after ten quiet
minutes, and of the Fritz in Settings › Model a minute after Settings is closed
([plan 26](../plans/26-efficiency.md), E5): one line took the app's own process
from 16 MB to 170, and ten minutes later it was at 32.

For measuring, a dev build can be made to do any of these over and over,
at a frame rate and pixel ratio of your choosing: `diagnostics.render`, in
[docs/SPIKE0.md](docs/SPIKE0.md).

### Licences

The scripts in `model/` are GPL-3.0-or-later
([`model/COPYING`](model/COPYING)), and say so on their first line. His design data ([its NOTICE](model/design/NOTICE)),
his body and his clips are all rights reserved: the file's own meta says
only his author may use him, and nobody may pass him on or change him.
[LICENSES/fritz-model.txt](LICENSES/fritz-model.txt) names the three parts.
The two pictures of his scenes that Settings shows have him in them, and are
all rights reserved too ([their NOTICE](src/control/scenes/NOTICE)).

## Where things come from

[docs/LIFTED.md](docs/LIFTED.md) lists every file lifted from DivoraVoiceMod
(MIT, see [LICENSES/DivoraVoiceMod.txt](LICENSES/DivoraVoiceMod.txt)) or
LorraineAtelier, with its source and commit; each lifted file says so at the
top.
