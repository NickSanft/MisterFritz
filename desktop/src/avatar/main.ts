/**
 * The avatar window's page: a transparent three.js scene with Fritz
 * in it, drawn by the paced loop, answering the shell's handshake.
 *
 * The rules the spike exists to test, kept here so they stay true:
 * - no requestAnimationFrame and no CSS animation, in anything this page
 *   loads (scripts/check-paced.mjs, scripts/check-no-css-animation.mjs);
 * - a transparent canvas, cleared to alpha 0, with premultiplied alpha;
 * - nothing on this page asks for focus. Input is only handled in Arrange,
 *   when the shell has made the window take clicks.
 *
 * At every fit the page tells the shell where his body is on it
 * (hitShape.ts), and again every few seconds from the same tick while it
 * draws, so the shell can tell a click on him from one beside him.
 *
 * The speech bubble over his head (BubbleView.ts) is drawn from the same
 * tick: the turn it shows is state.ts's, moved on by the brain's frames and
 * by `companion:say` (the shell's bridge, from Settings › Brain's Ask and
 * the prompt), each answered with whether it went on to the brain.
 *
 * His voice (speech.ts, PR 10): the brain's sentences for the shown turn
 * are spoken by the shell and played as they come; push-to-talk, a typed
 * question, Never mind or the link lost stops him at once, and the bubble
 * stays up while he speaks.
 *
 * A refused prompt (he is being arranged, it isn't ready, Windows kept the
 * keyboard) is a note in his voice (refused.ts, plan 22, R17); and the
 * thinking "…" counts the seconds once it has waited three.
 *
 * Never mind (plan 22, R15), from his menu or Esc in an empty prompt,
 * cancels the brain's turn shown, stops his voice and sends his bubble
 * away; nothing more of that turn is shown or spoken. The page tells the
 * shell whether there is anything for it to stop, so his menu's item is on
 * only then. A listening turn is its press's, and the tour has its own
 * Stop: Never mind leaves both alone. His mouth follows his voice's level (lipSync.ts), set
 * each frame before he is posed.
 *
 * What he does (acts.ts, plan 18 M4): he bows as he first appears and as his
 * prompt opens (`avatar:greet`), and leans in to listen while push-to-talk
 * is held. The same tick asks the director, which plays his clips.
 *
 * Reminders (reminders.ts, plan 18 M5): one that has fired shows in his
 * bubble, never spoken, once nothing else does, and he looks at his watch.
 * While the owner is away (away.ts, R13) a reminder's bubble holds, and
 * those that come meanwhile are gathered into one.
 *
 * His quiet (quiet.ts, plan 22 R16), as the owner or Windows asks for it:
 * reminders wait until it is over, he has no habits and goes to no card, and
 * a sign over his head says so. He answers what he is asked, and gives a tour
 * he is asked for as ever.
 *
 * His face (face.ts, PR 11): the shown turn's mood, from the brain's `mood`
 * frame, eases in on his model while the bubble stands and out as it goes.
 *
 * His hop (hop.ts, plan 18 M7): when a tool places something on a card, he
 * dissolves (dissolve.ts), the shell moves his window beside the card, and
 * he comes back there, lays it down, and goes home the same way; the shell
 * rings the card, or he says it is behind a window. His wisps go with the last of him, and come back with him; a burst
 * of them rises as he begins to go, and as he begins to come back, and his
 * glyphs draw in to the middle of his face (burst.ts, dissolve.ts).
 *
 * The tour (tour.ts, plan 20): the shell hands out its steps (tourLink.ts),
 * and he performs each as a turn of the page's own, its acts for the
 * director, its line in his bubble and his voice, its hop a visit that only
 * shows the card; then says it is done. A turn of the brain's, or a
 * reminder, stops it. Shown for it from his Hide, he comes into view
 * through his vanish run backwards, and leaves by it at the end.
 *
 * How he is drawn may be set for measuring him (render.ts, a dev build's
 * `diagnostics.render`): read once, before the renderer is made. The page
 * logs its renderer once a load, through the shell.
 */
import "../divora/tokens.css";
import "../shared/inks.css";
import "../divora/fonts.css";
import "./bubble.css";
import * as THREE from "three";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { PacedLoop } from "./PacedLoop";
import { ACTS, ACT_NAMES, Director, FIRST_BOW_S, GREET_EVENT, type ActName } from "./acts";
import { clipsFor } from "./clipFiles";
import { Burst } from "./burst";
import { Dissolve } from "./dissolve";
import { Hop } from "./hop";
import { MAGENTA, RENDER_GLOBAL, Rehearsal, loopedWork, parseRender, rendererLine, speakingMouth } from "./render";
import { ACCENT, tintFor } from "./tint";
import { Wisps } from "./wisps";
import { doingOf } from "../shared/doing";
import type { MoodName } from "../shared/protocol";
import { VrmActor, isGlyph } from "./VrmActor";
import { watchTheme } from "../divora/theme";
import { textScale, type WornTheme } from "../shared/settings";
import { FPS, Pace, blinkNear } from "./pace";
import { FOV, MAX_PIXEL_RATIO, dress as dressAs, lights, pixelRatio } from "./stage";
import { HEADROOM, MARGIN, frameSpan, roomBeside } from "./framing";
import { keyAction } from "./keys";
import { POWER_EVENT, afterAsking, fetchDisplayOn, isUp, parseDisplay, shouldDraw } from "./run";
import { AHEAD, CURSOR_EVENT, fetchCursor, gaze, parseCursor, type CursorFrame, type Gaze } from "./look";
import { CompanionClient } from "../shared/companion";
import { browserClock } from "../shared/clock";
import { Speech } from "./speech";
import { LipSync, Murmur } from "./lipSync";
import { Face } from "./face";
import { WHY_TURN, whyNot } from "./unseen";
import { speakSentence, voiceReady } from "./voiceLink";
import { daypart } from "../shared/tour";
import { TOUR_PREFIX, Tour, parseStep } from "./tour";
import {
  TOUR_APPEAR_EVENT,
  TOUR_HALT_EVENT,
  TOUR_LEAVE_EVENT,
  TOUR_PAUSE_EVENT,
  TOUR_RESUME_EVENT,
  TOUR_SOUND_EVENT,
  TOUR_STAY_EVENT,
  TOUR_STEP_EVENT,
  parseHalt,
  parseSound,
  sendShows,
  sendStepDone,
  sendTourGone,
  sendTourStop,
  type PageStop,
} from "./tourLink";
import {
  BRAIN_CANT_HEAR,
  NOT_CONNECTED,
  PTT_CLIP_EVENT,
  PTT_ESC_EVENT,
  PTT_LEVEL_EVENT,
  PTT_LISTENING_EVENT,
  PTT_NOTHING_EVENT,
  PTT_REFUSED_EVENT,
  SAY_EVENT,
  answerClip,
  answerSay,
  onClip,
  onSay,
  parseLevel,
  parseListening,
  parseNothing,
  parseWhy,
  Answering,
  NEVER_MIND_EVENT,
  Stoppable,
  SUPERSEDED,
  TellDoing,
  startCompanion,
  takeClip,
  takeSay,
  type Clip,
} from "./companionLink";
import { AFRESH_EVENT, BANNER_EVENT, GW2_EVENT, linkGw2, PLEX_EVENT } from "./gw2Link";
import { CINEMA_HERE_EVENT, linkCinema } from "./cinemaLink";
import { REFUSED_EVENT, refusalWords } from "./refused";
import { TIP_EVENT, mayTip, parseTip, sendTipped, tipWords } from "./tips";
import { linkWidgets } from "./widgetLink";
import { BubbleClock, anchorAbove, charCount, plainText } from "./bubble";
import { createBubble } from "./BubbleView";
import { mutedOf, readTypedOf, watchSetting } from "./watchSetting";
import { Adrift } from "./adrift";
import { Hearing } from "./hearing";
import { LevelMeter } from "./meter";
import { REMINDER_HOLD_MS, Reminders } from "./reminders";
import { announce, ARRANGE_TOLD, Teller } from "./announce";
import { AWAY_EVENT, fetchAway, parseAway } from "./away";
import { ByThen } from "./byThen";
import { EASY_EVENT, fetchEasy, parseEasy } from "./easy";
import { QUIET_EVENT, fetchQuiet, parseQuiet } from "./quiet";
import { keepPictures } from "./pictures";
import { SaidSender, noteReport, reminderReport, reportsFor } from "./said";
import { INITIAL, cancelFirst, isReminder, pressOf, reduce, type TurnEvent, type TurnView } from "./state";
import { loadAs, shipped, wear } from "./wear";
import { HitPublisher, shapeNow, stamped } from "./hitShape";
import { fetchPage, hitArgs, sendHitRects } from "./hitWire";
import {
  NO_READY_GLOBAL,
  RELOAD_EVENT,
  STATUS_EVENT,
  askVisit,
  drawnWith,
  fetchOwnersModel,
  reportLoaded,
  pageInstance,
  parseStatus,
  requestLock,
  sendBeat,
  sendHandshake,
  sendPresence,
  sendRenderer,
  sendPlaced,
  sendVisitHome,
  type AvatarStatus,
} from "./status";

/** How often the page beats while arranging; the lease misses three. */
const BEAT_MS = 1000;

const instance = pageInstance(location.search);
const canvas = document.getElementById("stage") as HTMLCanvasElement;

// A dev build's diagnostics.render, if any: before the renderer, whose
// antialiasing can't change once it is made.
const told = parseRender((window as unknown as Record<string, unknown>)[RENDER_GLOBAL]);
const render = told.render;
if (told.wrong.length > 0) console.warn(`avatar: diagnostics.render: ${told.wrong.join(", ")} couldn't be used, so they are as ever`);
const ratioCap = render.pixelRatio ?? MAX_PIXEL_RATIO;
const work = loopedWork(render);
const rehearsal = render.loop === "hop" ? new Rehearsal() : null;
/** The looped hop's turn, for the hop and the director alike. */
let rehearsed: string | null = null;

const renderer = drawnWith(instance, () => new THREE.WebGLRenderer({
  canvas,
  alpha: true,
  antialias: render.antialias,
  premultipliedAlpha: true,
  // An always-on companion should sit on the integrated GPU where it can.
  powerPreference: "low-power",
}));
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 20);
scene.add(...lights());
// Beside him, not on him: his box would grow with them.
const wisps = new Wisps();
const burst = new Burst();
if (render.wisps) scene.add(wisps.group, burst.group);
/** The window's size in physical pixels (not the canvas's, which stops at
 * 200%): how far and how big his wisps may go. */
let widthPx = 1;
let heightPx = 1;

let actor: VrmActor | null = null;
/** His clips, on the model he wears; null while he has none, or when they
 * couldn't be read: then he only idles. */
let clips: Record<ActName, THREE.AnimationClip> | null = null;
const director = new Director();
/** How he goes and comes back, for the model he wears; null where it can't
 * be made, when he never hops. */
let dissolve: Dissolve | null = null;
/** His hop to a card, as the shell lets him. */
const hop = new Hop({
  visit: (card) => askVisit(instance, card),
  presence: (gen, shown) => void sendPresence(instance, gen, shown),
  home: (gen) => void sendVisitHome(instance, gen),
  // Rung on the study; or, behind a window, his bubble says so while it stands.
  placed: (card, turnId) => void sendPlaced(instance, card).then((hidden) => {
    if (hidden && card === "desk" && bubbleClock.standing) apply({ kind: "behind", turnId });
  }),
});
/** The tour's step on, as the shell hands them out: his acts for as long as
 * their clips run on the model he wears, as the theme's motion allows. */
const tour = new Tour({
  actSeconds: (a) => clips?.[a]?.duration ?? 0,
  motion: () => motionFactor,
  daypart: () => daypart(new Date().getHours()),
});
/** The shell is hiding him again at the tour's end: he vanishes, and says
 * so once. */
let tourLeaving = false;
let tourGoneTold = false;
/** Whether he has been seen since the page started: he bows the first time. */
let seen = false;
let status: AvatarStatus | null = null;
let displayOn = true;
/** Display events heard, so a late reply to the start-up question can't
 * undo a newer event. */
let displayEvents = 0;
/** The owner is away (no key or mouse for a minute, the shell says; R13),
 * and how many times it has said so. */
let away = false;
let awayEvents = 0;
/** He is to be quiet (the shell says; R16), and how many times it has said
 * so. */
let quiet = false;
let quietEvents = 0;
/** He is to go easy on the PC (the shell says; plan 26, E6), and how many
 * times it has said so. */
let easy = false;
let easyEvents = 0;
/** The last cursor the shell sent (or answered with), and how many it has
 * sent: the gaze is worked out from it every frame, so it holds before the
 * model has loaded, and follows his head when Arrange resizes him. */
let cursorFrame: CursorFrame | null = null;
let cursorEvents = 0;
let paintIn = -1; // frames until the painted handshake; -1 = not due
let lastBeat = 0;
/** The owner's theme, once heard, and the motion it allows: kept, so a model
 * loaded later is tinted and paced the same. */
let theme: WornTheme | null = null;
let motionFactor = 1;
/** The device's one session with the brain (the control window has none:
 * it hears the link through the shell). */
const companion = new CompanionClient();
/** The turn the bubble shows, the bubble, and its clock (moved only by the
 * tick, so it waits while he is parked). */
let turn: TurnView = INITIAL;
/** Push-to-talk muted (`audio.muted`): the sign over his head. */
let muted = false;
/** What is typed to him is answered aloud too (`audio.readTyped`), unless
 * he is to be quiet. */
let readTyped = false;
/** The last turn that was typed and asked to be answered aloud. */
let spokenTurn: string | null = null;
/** Whether he has been without his brain a while: the other sign. */
const adrift = new Adrift(performance.now());
/** The microphone's levels while he listens (`ptt:level`), and what he can
 * say of them. */
const meter = new LevelMeter();
const hearing = new Hearing();
const bubble = createBubble(document);
// Its font now, and not with the first words in it, which were measured in
// another then, and cut.
void document.fonts.load(getComputedStyle(bubble.element).font);
const bubbleClock = new BubbleClock();
const reminders = new Reminders(Date.now, (given) => bubble.fits(reduce(INITIAL, { kind: "reminder", ...given }), ...overHead()));
/** A screen reader told what he says (R34). */
const teller = new Teller(announce);
/** His voice: the brain's sentences, spoken by the shell, played here. */
const speech = new Speech({ audio: () => new AudioContext(), speak: (text) => speakSentence(text), clock: browserClock, unsaid: (id) => teller.unsaid(id) });
/** His mouth, from what his voice plays. */
const lips = new LipSync();
const words = new Murmur();
/** His face, from the shown turn's mood. */
const face = new Face();
/** How often he is drawn. */
const pace = new Pace();
// For a live check's eyes: what his voice has done, in counts, never words.
(window as unknown as Record<string, unknown>).__fritzSpeech = () => ({
  busy: speech.busy,
  audio: speech.audioState,
  mouth: lips.value,
  ...speech.counts,
});
// And of his face: the mood shown, and his expressions' weights on the model.
(window as unknown as Record<string, unknown>).__fritzFace = () => ({
  mood: face.mood,
  standing: bubbleClock.standing,
  values: Object.fromEntries(["happy", "surprised", "Surprised", "sad"].map((n) => [n, actor?.expressionValue(n) ?? 0])),
});
// And how often he is drawn now, a second.
(window as unknown as Record<string, unknown>).__fritzRate = () => loop.rate;
/** Whether he is in the middle of something, told to the shell: an update
 * waits for him. By a timer of its own, so parked he tells it too. */
const answering = new Answering();
window.setInterval(() => answering.now(!turn.ended || speech.busy || tour.active), 250);
/** Whether there is anything for Never mind to stop, told to the shell the
 * same way: the brain's turn shown, his voice, or his bubble standing. */
const canStop = (): boolean => !listening() && !tour.active && (cancelFirst(turn) !== null || speech.busy || bubbleClock.standing);
const stoppable = new Stoppable();
window.setInterval(() => stoppable.now(canStop()), 250);
/** What he is doing, told to the shell the same way: the study scenes' light
 * goes by it (plan 28, F5). */
const doing = new TellDoing();
window.setInterval(() => doing.now(doingOf(turn, speech.busy)), 250);
/** What he said's entries, sent to the shell in order (R3). */
const said = new SaidSender();
/** What stopped turns had done, to be told. */
const byThen = new ByThen();
/** The brain's turn Never mind cancelled: what it still sends is let go. */
let hushed: string | null = null;
/** A frame of the turn Never mind cancelled. */
const ofHushed = (frame: { turn_id?: string | null }): boolean => hushed !== null && frame.turn_id === hushed;
let wasOnline = false;
/** His shape on the page, sent to the shell as it changes; and whether the
 * WebGL context is lost (a GPU reset), when nothing of him is drawn. */
const hits = new HitPublisher(
  stamped(fetchPage, (page, s) => sendHitRects(hitArgs(instance, page, s))),
  () => performance.now(),
);
let contextLost = false;
/** None of him was drawn at the last frame (his hop): his shape is then
 * empty, so a click where he stood is the desktop's. */
let goneNow = false;

/** When the shown turn began to wait for its reply (performance.now()): as
 * it was asked, or as push-to-talk let go; the thinking line counts from it. */
let waitingSince: number | null = null;

/** Move the turn on, and the bubble with it: up for a new turn, held once
 * it ends. */
function apply(e: TurnEvent): void {
  const was = turn;
  turn = reduce(turn, e);
  if (turn === was) return;
  // What he said: each turn as it ends, kept by the shell (R3).
  const reports = reportsFor(was, turn, e);
  for (const r of reports) void said.send(r);
  // And told to a screen reader, unless he says it aloud (R34).
  const why = status?.parked === true ? whyNot(was, turn, e) : null;
  // A reply cut short is told as any, and waits for him with its apology.
  const begun = turn.reply !== "";
  if (why === null || begun) teller.moved(was, turn, e, { aloud: speech.says(turn.turnId), reported: reports.length > 0 });
  if (turn.turnId !== was.turnId || (was.phase === "listening" && turn.phase !== "listening")) waitingSince = performance.now();
  // What the card shows now, before what the tool places on it comes.
  if (turn.place !== was.place) hop.placing(turn.turnId, turn.place);
  if (turn.turnId !== was.turnId) bubbleClock.show();
  // Once more for the line that his note is behind a window, come after it.
  if (turn.ended && (!was.ended || turn.turnId !== was.turnId || turn.behind !== was.behind)) {
    const chars = charCount(plainText(turn.reply)) + charCount(turn.apology ?? "");
    bubbleClock.end(chars, isReminder(turn.turnId) ? REMINDER_HOLD_MS : 0);
  }
  if (why === null) return;
  sayWhy(why, begun);
  // It is about a press nobody will remember by the time he is shown.
  if (e.kind === "unheard") putAway();
}

/** His bubble gone at once, painted so: nothing draws while he is hidden. */
function putAway(): void {
  bubbleClock.reset();
  paintBubble(0);
}

/** Hidden, he says aloud why talking to him came to nothing, where his voice
 * is; without one a screen reader is told, as of a note. Of a reply that had
 * `begun` it has been. */
function sayWhy(why: string, begun: boolean): void {
  const id = turn.turnId;
  const as = `${id}${WHY_TURN}`;
  void voiceReady().then((ready) => {
    // A press or a question since has his voice now, and the owner's ear.
    if (turn.turnId !== id) return;
    if (!begun) teller.line(as, why, ready);
    if (!ready) return;
    speech.hear({ type: "speak", turn_id: as, seq: 0, text: why, final: true });
    // Said, it isn't shown as well when he is back.
    if (!begun && status?.parked === true) putAway();
  });
}

/** A turn of the page's own shown: the tour's. */
const touring = (id: string | null): boolean => id !== null && id.startsWith(TOUR_PREFIX);

/** The tour is over here: nothing more of it is done, and his line is cut
 * off unless it ended by itself. */
function leaveOff(cut: boolean): void {
  tour.halt();
  if (cut && touring(turn.turnId)) speech.stop();
}

/** A turn or a reminder of his own begins: the tour gives way, here at once
 * and in the shell. */
function stopTour(why: PageStop): void {
  // Vanishing at its end, the shell has him back whole for it.
  if (tour.active || tourLeaving) leaveOff(true);
  // Told even so: a tour may have been given whose first step has yet to
  // come (a reminder that waited while he was hidden is due as he is shown
  // for it). With none on, it is nothing to the shell.
  void sendTourStop(instance, why);
}

/** A step the shell hands over, performed: never over a turn of the brain's
 * still on, which the tour gives way to. */
function perform(payload: unknown): void {
  const m = parseStep(payload);
  if (m === null) return;
  if (!turn.ended && !touring(turn.turnId)) {
    void sendTourStop(instance, "turn");
    return;
  }
  speech.stop();
  const begun = tour.perform(m);
  if (begun.bubble !== null) apply({ kind: "tour", turnId: begun.turnId, text: begun.bubble });
  // No line: the last step's goes the sooner.
  else if (touring(turn.turnId)) bubbleClock.end(0);
  const say = begun.say;
  const line = (aloud: boolean): void => {
    if (begun.bubble !== null && tour.turn === begun.turnId) teller.line(begun.turnId, begun.bubble, aloud);
  };
  if (say === null) return line(false);
  void voiceReady().then((ready) => {
    line(ready);
    if (ready && tour.turn === begun.turnId) speech.hear({ type: "speak", turn_id: begun.turnId, seq: 0, text: say, final: true });
  });
}

/** Ask the brain: a turn still running is cancelled first (barge-in; the
 * brain starts the new one once the old has stopped). Whether it went on. */
function ask(text: string): boolean {
  speech.stop();
  stopTour("turn");
  const old = cancelFirst(turn);
  if (old !== null) companion.cancel(old);
  const speak = readTyped && !quiet && companion.speaks();
  const id = companion.say(text, speak);
  if (id === null) {
    console.warn("avatar: couldn't ask the brain (not online, or nothing to ask)");
    return false;
  }
  if (speak) spokenTurn = id;
  apply({ kind: "asked", turnId: id, text });
  return true;
}

for (const type of ["state", "token", "progress", "done", "error", "stt", "mood"] as const) {
  companion.on(type, (frame) => {
    if (!ofHushed(frame)) apply({ kind: "frame", frame });
  });
}
// His pictures, kept in Pictures › Mister Fritz (R33), whichever turn they
// came with; his note says so once the shell has, for the turn shown.
companion.on("done", (frame) => {
  if (ofHushed(frame) || frame.images.length === 0) return;
  void keepPictures(frame.images).then((kept) => apply({ kind: "kept", turnId: frame.turn_id, kept }));
});
// What a turn that was stopped had done, where its reply isn't shown.
companion.on("done", (frame) => {
  if (ofHushed(frame) || frame.turn_id !== turn.turnId) byThen.hear(frame.by_then, performance.now());
});
/** By a timer of its own, so parked it is kept too. In his quiet as well: it
 * answers what the owner just did. */
window.setInterval(() => {
  const then = byThen.next(performance.now(), {
    asking: cancelFirst(turn) !== null,
    free: mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet: false, hidden: status?.parked === true }),
  });
  for (const text of then.keep) void said.send(noteReport(text));
  if (then.show !== null) apply({ kind: "tip", text: then.show });
}, 250);
companion.on("reminder", (frame) => {
  // One his brain sends again, not having heard that it was shown.
  if (!reminders.hear(frame.schedule_id, frame.text, quiet, frame.once)) return;
  // Kept as it came, shown or not (R3).
  void said.send(reminderReport(frame.text));
});
// What each card shows, so he knows when what he went to place is there.
companion.on("widget", (frame) => hop.heard(frame.name, frame.payload, turn.ended ? null : turn.turnId, quiet));
// His sentences, for the turn shown only: a cancelled turn's last ones
// still come after a barge-in.
companion.on("speak", (frame) => {
  if (frame.turn_id === turn.turnId && !ofHushed(frame)) speech.hear(frame);
});

/** Never mind: the brain's turn shown is cancelled, his voice stopped, and
 * his bubble sent away. Not while push-to-talk is held, nor on the tour. */
function neverMind(): void {
  if (!canStop()) return;
  speech.stop();
  const old = cancelFirst(turn);
  if (old !== null) {
    companion.cancel(old);
    hushed = old;
  }
  apply({ kind: "dismissed" });
  bubbleClock.dismiss();
}
void listen<unknown>(NEVER_MIND_EVENT, () => neverMind());

/** A refused prompt, as a note in his voice (plan 22, R17). */
void listen<unknown>(REFUSED_EVENT, (e) => {
  const why = refusalWords(e.payload);
  if (why !== null) apply({ kind: "unheard", why });
});

/** The turn his goodbye is, until he has gone. */
let goodbye: string | null = null;
/** A way to reach him, told once, for what the owner did (plan 22, R7). */
void listen<unknown>(TIP_EVENT, (e) => {
  const tip = parseTip(e.payload);
  if (tip === null) return;
  const may = mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet, hidden: status?.parked === true });
  if (may) {
    apply({ kind: "tip", text: tipWords(tip) });
    if (tip.tip === "hide") goodbye = turn.turnId;
  }
  sendTipped(tip.tip, may).catch((err) => console.warn("avatar: couldn't say whether a tip showed", err));
});
// The link lost mid-turn: the brain sends nothing more for it, and he
// stops.
companion.onLink((s) => {
  // An answer that is whole, which he was still saying.
  const saying = turn.ended && speech.busy;
  if (wasOnline && s.link !== "online") {
    speech.stop();
    apply({ kind: "lost" });
    if (saying) teller.unsaid(turn.turnId);
  }
  wasOnline = s.link === "online";
  adrift.heard(wasOnline, performance.now());
});

/** Send a press's clip: the turn's id, or why not. A newer press listening
 * now has barged in on it: it isn't sent. */
function sendClip(pcm: ArrayBuffer, { press, full, heard }: Clip): { turnId: string } | { why: string } {
  const listening = pressOf(turn.turnId);
  if (!turn.ended && listening !== null && listening !== press) return { why: SUPERSEDED };
  // A barge-in, as asking is: a turn asked while he listened is cancelled.
  const old = cancelFirst(turn);
  if (old !== null && companion.hears()) companion.cancel(old);
  const id = companion.sendAudio(pcm);
  if (id !== null) {
    apply({ kind: "asked", turnId: id, clip: { full, heard } });
    return { turnId: id };
  }
  return { why: companion.status.link === "online" ? BRAIN_CANT_HEAR : NOT_CONNECTED };
}

// Push-to-talk (PR 8). Listening is a barge-in, as asking is: a reply still
// running is cancelled first.
void listen<unknown>(PTT_LISTENING_EVENT, (e) => {
  const press = parseListening(e.payload);
  if (press === null) return;
  speech.stop();
  const old = cancelFirst(turn);
  if (old !== null) companion.cancel(old);
  apply({ kind: "listening", press });
});
void listen<unknown>(PTT_REFUSED_EVENT, (e) => {
  const why = parseWhy(e.payload);
  if (why !== null) apply({ kind: "unheard", why });
});
void listen<unknown>(PTT_NOTHING_EVENT, (e) => {
  const n = parseNothing(e.payload);
  if (n !== null) apply({ kind: "unheard", ...n });
});
void listen<unknown>(PTT_CLIP_EVENT, (e) => {
  void onClip(e.payload, (id) => takeClip(id), sendClip, (id, sent, why) => answerClip(id, sent, why)).then((r) => {
    if (r.kind === "unsent") apply({ kind: "unheard", why: r.why, press: r.press });
  });
});
// The microphone's level while he listens, for the meter in his bubble and
// what he says of it.
void listen<unknown>(PTT_LEVEL_EVENT, (e) => {
  const l = parseLevel(e.payload);
  if (l === null) return;
  const at = performance.now();
  meter.hear(l.press, l.level, at);
  hearing.hear(l.press, l.level, at);
});
void listen<unknown>(PTT_ESC_EVENT, (e) => {
  const press = parseListening(e.payload);
  if (press !== null) hearing.esc(press);
});

/** The theme's accent (none heard yet: his own). */
const accent = (): string => (theme ? tintFor(theme).accent : ACCENT.brand);

/** Tint `a` and set its motion from the theme, and his wisps' colour and
 * his dissolve's edges. */
const dress = (a: VrmActor): void => {
  dressAs(a, theme, motionFactor);
  wisps.wear(theme);
  burst.wear(theme);
  dissolve?.glow(accent());
};

function fit(): void {
  if (renderer.getPixelRatio() !== pixelRatio(ratioCap)) renderer.setPixelRatio(pixelRatio(ratioCap));
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  [widthPx, heightPx] = [w * (window.devicePixelRatio || 1), h * (window.devicePixelRatio || 1)];
  if (actor) {
    const { bottom, top } = actor.bounds();
    const f = frameSpan(bottom, top, FOV, MARGIN, HEADROOM);
    camera.position.set(0, f.centerY, f.distance);
    camera.lookAt(0, f.centerY, 0);
  }
  camera.updateProjectionMatrix();
  // setSize clears the drawing buffer: draw once now, or a resize in Arrange
  // shows a blank window until the next paced tick. One event-driven frame,
  // not a loop, so the paced-loop rule holds; never while he is parked.
  if (loop.running) renderer.render(scene, camera);
  offerShape();
}

/** Tell the shell where his body is on the page now: after every fit (a
 * model loaded, a resize, a new scale), parked or not, so the shape is
 * there when he is shown. None while there is no model, or nothing of him
 * can be drawn. */
function offerShape(): void {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  const a = actor;
  hits.offer(shapeNow(a !== null && !contextLost && !goneNow, () => a!.hitRects(camera, w, h)), { width: w, height: h });
}

/** Moving onto a monitor with another scale changes devicePixelRatio without
 * always firing `resize`; the media query re-arms itself on each change. */
function watchPixelRatio(): void {
  window
    .matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
    .addEventListener("change", () => {
      fit();
      watchPixelRatio();
    }, { once: true });
}

/** Where the cursor says to look, from his eyes' place on the page now,
 * measured in the part of the window he stands in. */
function lookFor(c: CursorFrame, a: VrmActor): Gaze {
  if (!c.active) return AHEAD;
  const view = { width: window.innerWidth, height: window.innerHeight };
  return gaze(c, view, a.headScreen(camera, view.width, view.height), view.height * (1 - HEADROOM));
}

/** Where the bubble points, and the window's size (CSS pixels). */
function overHead(): [{ x: number; y: number }, { width: number; height: number }] {
  const view = { width: window.innerWidth, height: window.innerHeight };
  return [actor ? actor.headScreen(camera, view.width, view.height, anchorAbove(actor.crownAboveHead)) : { x: view.width / 2, y: view.height * HEADROOM }, view];
}

/** The bubble this frame: its clock moved on by the frame's time (held
 * while the cursor is over his window, while he speaks, or, for a reminder,
 * while the owner is away), drawn over his head. */
function paintBubble(dt: number): void {
  const hovered = cursorFrame !== null && cursorFrame.active && cursorFrame.over;
  // The tour's lines keep their own pace, whatever his words' setting.
  const stay = touring(turn.turnId) ? "briefly" : theme?.wordsStay;
  const held = hovered || speech.busy || tour.holding || (away && isReminder(turn.turnId));
  const env = bubbleClock.tick(dt * 1000, held, motionFactor, stay);
  const [anchor, view] = overHead();
  const press = listening() ? pressOf(turn.turnId) : null;
  const now = performance.now();
  // The tour needs no brain: it doesn't show that he hasn't his, nor as he
  // goes at its end; and it isn't quiet.
  const onTour = tour.active || tourLeaving;
  const signs = { muted, adrift: !onTour && adrift.at(now), quiet: !onTour && quiet };
  bubble.paint(turn, env, anchor, view, signs, press === null ? null : { ...meter.view(press, now), ...hearing.view(press, now) }, waitingSince === null ? null : now - waitingSince);
}

/** Whether push-to-talk is held. */
const listening = (): boolean => turn.phase === "listening" && !turn.ended;

/** The shown turn's mood while its bubble stands; none once he has had to
 * apologise in it. */
const mood = (): MoodName | null => (bubbleClock.standing && turn.apology === null ? turn.mood : null);

/** Begin what he is to do now, or leave off. */
function direct(dt: number, a: VrmActor): void {
  if (!clips) return;
  if (!seen && isUp(status)) {
    seen = true;
    director.greet(FIRST_BOW_S);
  }
  const busy = !turn.ended || speech.busy || tour.active;
  const act = director.tick(dt, {
    listening: listening(),
    // His hop's gesture first, then a looped work (render.ts), then the
    // tour's. A reminder's turn is over as it begins, so its bubble says
    // for how long.
    work: hop.gesture ?? work ?? (tour.active ? tour.act : bubbleClock.standing ? turn.act : null),
    turn: rehearsal ? rehearsed : (tour.turn ?? turn.turnId),
    // The tour's moods are among its acts.
    mood: tour.active ? null : mood(),
    busy,
    alone: !busy && !quiet && !bubbleClock.standing && !arranging(),
    motion: motionFactor,
    room: roomBeside(window.innerWidth, window.innerHeight),
    playing: a.playing,
  });
  if (act !== undefined) a.play(act && { clip: clips[act], ...ACTS[act] });
}

/** Going, or coming back, as his hop or the tour's end has it, as the
 * theme's motion allows (at once with none); whole at once when the shell
 * has ended a hop while he was away. */
function vanish(dt: number): void {
  const d = dissolve;
  if (!d) return;
  if (hop.takeSnap()) d.jump(false);
  d.follow(hop.gone || tourLeaving, motionFactor);
  d.tick(dt);
}

const loop = new PacedLoop((dt) => {
  const mouth = render.loop === "speak" ? speakingMouth(performance.now() / 1000) : lips.sample(dt * 1000, speech.analyser, speech.busy);
  // An answer with no voice, as its words come in: he answers aloud what he
  // was asked aloud, or typed and asked to, where he has a voice. (A brain
  // too old to read typed ones aloud doesn't say so: no beat then either.)
  const asked = turn.heard !== null || (spokenTurn !== null && turn.turnId === spokenTurn);
  const aloud = asked && companion.speaks();
  const silent = !turn.ended && !aloud && turn.phase !== "speaking" && !speech.busy;
  const murmur = words.sample(dt * 1000, silent ? turn.reply.length : null);
  // A reminder doesn't wait for the tour's lines: it ends the tour.
  const due = reminders.tick(dt, { turnId: turn.turnId, ended: turn.ended, speaking: speech.busy && !tour.active, standing: bubbleClock.standing, away, quiet });
  if (due) {
    stopTour("reminder");
    apply({ kind: "reminder", ...due });
  }
  for (const id of reminders.read()) companion.shown(id);
  // His resting face when there is none.
  face.set(tour.mood ?? mood());
  face.tick(dt * 1000);
  if (actor) {
    actor.setPhase(turn.phase);
    actor.setMouth(mouth);
    actor.setMurmur(murmur);
    actor.setFace(face.faces());
    // At a card his eyes are on it.
    const look = hop.look ?? (cursorFrame && lookFor(cursorFrame, actor));
    if (look) actor.setLook(look);
    direct(dt, actor);
  }
  actor?.update(dt);
  vanish(dt);
  if (dissolve?.takeBurst()) burst.rise(actor?.burstFrom() ?? []);
  burst.tick(dt, { camera, widthPx, heightPx });
  wisps.tick(dt, { from: actor?.wispsFrom() ?? [], motion: motionFactor, camera, widthPx, heightPx });
  // Nothing of him, wisps and all, while he is gone.
  const vanished = dissolve?.vanished ?? false;
  wisps.group.visible = burst.group.visible = !vanished;
  if (vanished !== goneNow) {
    goneNow = vanished;
    offerShape();
  }
  // The frames a move to a card might carry, magenta (render.ts).
  if (render.magenta) {
    const pink = vanished && (render.cloak ? hop.leaving : hop.firstGone);
    renderer.setClearColor(pink ? MAGENTA : 0x000000, pink ? 1 : 0);
  }
  renderer.render(scene, camera);
  hits.keep();
  // Gone at the tour's end: the shell hides him.
  if (tourLeaving && !tourGoneTold && (dissolve === null || vanished)) {
    tourGoneTold = true;
    void sendTourGone(instance);
  }
  // Looped hops have turns of their own.
  rehearsed = rehearsal?.tick(dt, hop.busy) ?? null;
  hop.tick({
    dt,
    turn: rehearsal ? rehearsed : (tour.turn ?? turn.turnId),
    live: rehearsal ? true : tour.active || !turn.ended,
    // Quiet, he goes to no card: one he is at already, he comes home from.
    place: rehearsal ? "desk" : tour.active ? tour.place : quiet ? null : turn.place,
    show: tour.active,
    motion: motionFactor,
    canVanish: dissolve !== null,
    vanished,
    whole: dissolve?.whole ?? true,
    doing: director.current,
  });
  // The tour's hop was done where he stands: the step falls back.
  const stayed = tour.active ? hop.stayedFor(tour.turn) : null;
  if (stayed !== null) tour.fallBack(stayed);
  // What the step shows, for the panel and the study's ring, as it changes;
  // said before the step is done, which would make it an older turn's.
  const shows = tour.showsNow();
  if (shows !== null) void sendShows(instance, shows);
  // The step done, once he is home from any hop.
  const done = tour.tick(dt, hop.busy);
  if (done !== null) void sendStepDone(instance, done);
  paintBubble(dt);
  if (paintIn > 0 && --paintIn === 0) {
    paintIn = -1;
    void sendHandshake(instance, "painted");
  }
  if (status?.mode === "arrange" && performance.now() - lastBeat >= BEAT_MS) {
    lastBeat = performance.now();
    void sendBeat(instance, status.arrangeGen);
  }
  // A fixed rate, if diagnostics.render sets one, once a frame is drawn.
  loop.setFps(render.fps ?? pace.tick(dt, {
    turn: !turn.ended || tour.active,
    bubble: bubbleClock.moving,
    mouth: speech.busy || mouth > 0 || murmur > 0,
    mood: face.easing,
    blink: actor?.blinksWithin(blinkNear(easy)) ?? false,
    body: actor?.stirring ?? false,
    arranging: status?.mode === "arrange",
    arriving: paintIn > 0,
    hop: hop.busy || !(dissolve?.whole ?? true),
  }, easy));
}, FPS);
// Which GPU draws him, and with what: once a load, for the desk's log.
void sendRenderer(rendererLine(renderer.getContext(), pixelRatio(ratioCap), render, told.wrong));

function onStatus(next: AvatarStatus | null): void {
  if (!next || next.instance !== instance) return;
  const was = status;
  status = next;
  document.body.classList.toggle("arranging", next.mode === "arrange");
  if (next.phase === "shown" && was?.phase !== "shown") paintIn = 2; // two frames drawn since shown
  if (next.mode === "arrange" && was?.mode !== "arrange") {
    lastBeat = 0; // beat at once
    void announce({ words: ARRANGE_TOLD, logged: false });
  }
  hop.status(next.visit);
  // His goodbye goes with him: he doesn't come back saying it. Painted now,
  // as nothing draws while he is hidden.
  if (next.parked && goodbye !== null) {
    if (turn.turnId === goodbye) putAway();
    goodbye = null;
  }
  // Hidden again after the tour: whole for when he is next shown.
  if (next.parked && tourLeaving) {
    tourLeaving = false;
    dissolve?.jump(false);
  }
  draw();
}

/** Start or stop the loop as `shouldDraw` says: parked off-screen, or with
 * the display off, it draws nothing, so the compositor has nothing to
 * present. Only a change starts or stops it. */
function draw(): void {
  const on = shouldDraw(status, displayOn);
  if (on && !loop.running) {
    // The shell may have counted his shape as gone while nothing drew.
    hits.resume();
    loop.start();
  } else if (!on && loop.running) loop.stop();
}

/** The owner's model, else his own body, else the placeholder (wear.ts);
 * and the shell is told which, with why when one was passed over. */
async function loadActor(): Promise<void> {
  const { model: next, wearing, error } = await wear({
    owners: fetchOwnersModel,
    shipped,
    load: loadAs,
  });
  // The old model goes only once the new one is ready, so he is never
  // missing for longer than a frame.
  const old = actor;
  if (old) {
    // His own materials back on the old model before it goes.
    dissolve?.dispose();
    dissolve = null;
    scene.remove(old.vrm.scene);
    old.dispose();
  }
  actor = next;
  // He doesn't wait for his clips to be seen.
  clips = null;
  void clipsFor(next.vrm, ACT_NAMES).then(
    (its) => void (actor === next && (clips = its)),
    (e: unknown) => console.warn("avatar: couldn't play his clips, so he only idles", e),
  );
  // Tinted first: a twin of a material not MToon's is a copy as it was.
  dress(next);
  scene.add(next.vrm.scene);
  // Ready before he is drawn, and gone already if his hop has him gone.
  dissolve = dissolveFor(next);
  if (hop.gone || tourLeaving) dissolve?.jump(true);
  fit();
  await reportLoaded(wearing, error);
}

/** His dissolve, its twins compiled now, before he is first drawn; null for
 * a model with a material the twins can't be made for, who never hops. */
function dissolveFor(a: VrmActor): Dissolve | null {
  let d: Dissolve | null = null;
  try {
    d = new Dissolve(a.vrm.scene, isGlyph);
    d.glow(accent());
    d.compile(renderer, scene, camera);
    return d;
  } catch (e) {
    d?.dispose();
    console.warn("avatar: he can't vanish in this model, so he does what a card needs where he stands", e);
    return null;
  }
}

/** Loads one at a time, in the order asked for: two quick reloads can't
 * leave two models in the scene. */
let loading: Promise<void> = Promise.resolve();
function load(): Promise<void> {
  loading = loading.then(loadActor, loadActor);
  return loading;
}

// Arrange only: the shell has lifted click-through and given the window the
// keyboard. Drag to move, the corner grip to resize, Esc to lock.
function arranging(): boolean {
  return status?.mode === "arrange";
}
document.addEventListener("mousedown", (e) => {
  if (!arranging() || e.button !== 0) return;
  const grip = (e.target as Element | null)?.closest("#grip");
  void (grip ? getCurrentWindow().startResizeDragging("SouthEast") : getCurrentWindow().startDragging());
});
document.addEventListener("keydown", (e) => {
  const action = keyAction(e, arranging());
  if (action === "ignore") return;
  e.preventDefault();
  if (action === "lock") void requestLock();
});
// WebView2's own menu (Back, Reload, Print, Save as) is never offered.
document.addEventListener("contextmenu", (e) => e.preventDefault());
window.addEventListener("resize", fit);
watchPixelRatio();
// A GPU reset: nothing of him is drawn until the context is back, so a
// click on where he was is no longer his.
canvas.addEventListener("webglcontextlost", () => {
  contextLost = true;
  offerShape();
});
canvas.addEventListener("webglcontextrestored", () => {
  contextLost = false;
  fit();
});

async function main(): Promise<void> {
  fit();
  await listen<unknown>(STATUS_EVENT, (e) => onStatus(parseStatus(e.payload)));
  await listen<unknown>(POWER_EVENT, (e) => {
    const on = parseDisplay(e.payload);
    if (on === null) return;
    displayEvents += 1;
    displayOn = on;
    draw();
  });
  // The owner away or back (R13): a reminder holds up meanwhile, and those
  // that come wait to be gathered with it.
  await listen<unknown>(AWAY_EVENT, (e) => {
    const a = parseAway(e.payload);
    if (a === null) return;
    awayEvents += 1;
    away = a;
  });
  // His quiet, as the owner or Windows asks for it, or no longer (R16).
  await listen<unknown>(QUIET_EVENT, (e) => {
    const q = parseQuiet(e.payload);
    if (q === null) return;
    quietEvents += 1;
    quiet = q;
  });
  // He is to go easy on the PC, or needn't any more (plan 26, E6): from his
  // next frame. This window's own word: a plain listen would hear the study's
  // too, which goes easy on battery, as he doesn't (easy.rs).
  await getCurrentWindow().listen<unknown>(EASY_EVENT, (e) => {
    const on = parseEasy(e.payload);
    if (on === null) return;
    easyEvents += 1;
    easy = on;
  });
  // His eyes follow the cursor (the shell sends it only on a move, while he
  // is seen and the owner wants it; `active: false` when that stops). Kept,
  // and looked at from the next frame on.
  await listen<unknown>(CURSOR_EVENT, (e) => {
    const c = parseCursor(e.payload);
    if (!c) return;
    cursorEvents += 1;
    cursorFrame = c;
  });
  // His prompt opened: he bows, if he is drawn now.
  await listen(GREET_EVENT, () => {
    if (loop.running) director.greet();
  });
  // The theme: the page's tokens (for what it draws in HTML) and his tint
  // and motion. Listening is awaited; the answer to the question isn't, so
  // nothing new stands between the page and its ready handshake.
  await watchTheme(document.documentElement, (t, motion) => {
    theme = t;
    motionFactor = motion.factor;
    bubble.setText(textScale(t));
    document.getElementById("hint")!.style.setProperty("--text-scale", String(textScale(t)));
    if (actor) dress(actor);
  });
  // Push-to-talk muted (Microphone off): the sign over his head, from the
  // next tick.
  await watchSetting(mutedOf, (m) => {
    muted = m;
  });
  // What is typed to him answered aloud too, from the next question.
  await watchSetting(readTypedOf, (on) => {
    readTyped = on;
  });
  // Where it is now: a cursor that hasn't moved since he opened sends
  // nothing, and an event before this page listened was lost.
  const cursorHeard = cursorEvents;
  const asked = await fetchCursor();
  if (asked) cursorFrame = afterAsking<CursorFrame | null>(asked, cursorHeard, cursorEvents, cursorFrame);
  // The state now, in case the display went off before the page listened.
  const heard = displayEvents;
  displayOn = afterAsking(await fetchDisplayOn(), heard, displayEvents, displayOn);
  // Whether the owner is away now: not awaited, as nothing waits on it.
  const awayHeard = awayEvents;
  void fetchAway().then((a) => {
    away = afterAsking(a, awayHeard, awayEvents, away);
  });
  // And whether he is to be quiet.
  const quietHeard = quietEvents;
  void fetchQuiet().then((q) => {
    quiet = afterAsking(q, quietHeard, quietEvents, quiet);
  });
  // And whether he is to go easy.
  const easyHeard = easyEvents;
  void fetchEasy().then((on) => {
    easy = afterAsking(on, easyHeard, easyEvents, easy);
  });
  draw();
  // Listening: tell the shell, which shows the window. The model may still be
  // loading; the window is transparent until it is.
  if ((window as unknown as Record<string, unknown>)[NO_READY_GLOBAL] !== true) {
    await sendHandshake(instance, "ready");
  }
  // The brain, once the shell has the page: nothing it waits for stands
  // between the page and its handshake. Asked through the shell's bridge,
  // listened for first, so no ask is lost to a connection made before it.
  await listen<unknown>(SAY_EVENT, (e) => {
    void onSay(e.payload, takeSay, ask, answerSay).then((done) => {
      if (done === "late") console.warn("avatar: the shell had stopped waiting for a turn, so it wasn't asked");
    });
  });
  // Settings › About you's Guild Wars 2 (G8), by the same bridge: the shell waits for
  // the page's answer, and the key is never kept here.
  const gw2 = linkGw2(companion);
  await listen<unknown>(GW2_EVENT, (e) => gw2.ask(e.payload));
  // And its new conversation (plan 27). The brain stops what it is writing;
  // what he is saying of the old one aloud is stopped here.
  await listen<unknown>(AFRESH_EVENT, (e) => {
    neverMind();
    gw2.afresh(e.payload);
  });
  // And his banner on Discord (plan 28).
  await listen<unknown>(BANNER_EVENT, (e) => gw2.banner(e.payload));
  // And the owner's films (plan 29).
  await listen<unknown>(PLEX_EVENT, (e) => gw2.plex(e.payload));
  // And the cinema on this PC, for a brain that is on it too.
  const cinema = linkCinema(companion);
  await listen(CINEMA_HERE_EVENT, () => void cinema.told());
  // The tour, as the shell carries it out.
  await listen<unknown>(TOUR_STEP_EVENT, (e) => perform(e.payload));
  await listen(TOUR_PAUSE_EVENT, () => tour.pause());
  await listen(TOUR_RESUME_EVENT, () => tour.resume());
  await listen<unknown>(TOUR_HALT_EVENT, (e) => {
    const why = parseHalt(e.payload);
    if (why !== null) leaveOff(why !== "finished");
  });
  // Shown for it: gone first, so he comes into view as he does from a hop.
  await listen(TOUR_APPEAR_EVENT, () => {
    tourLeaving = false;
    dissolve?.jump(true);
  });
  // Parked already (a fullscreen app), there is nothing to vanish: gone now.
  await listen(TOUR_LEAVE_EVENT, () => {
    if (status?.parked === true) {
      void sendTourGone(instance);
      return;
    }
    tourLeaving = true;
    tourGoneTold = false;
  });
  // Whole again: back on screen for his business or another tour, or,
  // parked, for when he is next shown.
  await listen(TOUR_STAY_EVENT, () => {
    tourLeaving = false;
    if (status?.parked === true) dissolve?.jump(false);
  });
  // Muted on the panel: the line he is saying stops (the next step's is
  // never begun); its bubble stays.
  await listen<unknown>(TOUR_SOUND_EVENT, (e) => {
    if (parseSound(e.payload) === false && tour.active) speech.stop();
  });
  void startCompanion(companion);
  linkWidgets(companion);
  await listen(RELOAD_EVENT, () => void load());
  await load();
}

void main();
