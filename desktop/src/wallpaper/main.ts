/**
 * The study scene (plan 14, PR 12): one of these pages per monitor, drawn
 * behind the desktop's icons (the shell's wallpaper.rs puts it there). The
 * owner has one of three (settings.wallpaper.scene):
 *
 * - "study", his room (plan 28, F3): a library at the hour it is, its candles
 *   lit while he has his brain (study/room.ts);
 * - "quiet": the owner's mood as a slow radial light, and over that, on the
 *   monitor Fritz stands on, the study circle around him (circle.ts), its
 *   threads lit while the brain's widgets are fresh (feed.ts);
 * - "orrery": the day's hours and the planets round him, as they stand, and
 *   the same threads (orrery/orrery.ts).
 *
 * Each has the parchment grain while the owner's switch has it (grain.ts),
 * his widgets' cards (widgets/), and, where he is going to a card, a
 * summoning ring (portal.ts). Each part is a layer that says when
 * it is next to be drawn, on a canvas of its own (due.ts, overlay.ts), and
 * the page sleeps until the soonest: never requestAnimationFrame or CSS
 * animation (scripts/check-paced.mjs). It takes no input
 * (scripts/check-no-input.mjs): the icons above it get every click.
 *
 * It stops while the display is off and while the shell says its monitor
 * is covered (a fullscreen app, a window over all of its work area, the
 * lock screen), and rests as one still frame at motion's functional level.
 * It rests as well while it is to go easy on the PC (avatar/easy.ts: on
 * battery, energy saver on, or nobody there), but for a ring and the
 * circle's way after him. A frame that rests is drawn again every ten
 * minutes, so it stays true to the hour; the study's every minute while it
 * can be seen, as it has a clock in it, and the orrery's every four.
 */
import "../divora/tokens.css";
import "../shared/inks.css";
import "../divora/fonts.css";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { Adrift } from "../avatar/adrift";
import { EASY_EVENT, fetchEasy, parseEasy } from "../avatar/easy";
import { QUIET_EVENT, fetchQuiet, parseQuiet } from "../avatar/quiet";
import { POWER_EVENT, afterAsking, fetchDisplayOn, parseDisplay } from "../avatar/run";
import { watchTheme } from "../divora/theme";
import { HOTKEYS_BOUND_CMD, HOTKEYS_BOUND_EVENT, promptKeyOf } from "../shared/keys";
import { COMPANION_STATUS_EVENT, parseCompanionStatus } from "../shared/link";
import { isWidgetPayload, type TyriaPayload, type WeatherPayload } from "../shared/protocol";
import { DOING_CMD, DOING_EVENT, parseDoing } from "../shared/doing";
import {
  CARDS_AT_FIRST, GET_SETTINGS_CMD, SETTINGS_EVENT, cardsOf, momentsOf, sceneOf, textScale, type Accent, type Cards, type Scene,
} from "../shared/settings";
import { skyOf, type SkySigil } from "../shared/weather";
import { glowAt, paint, rampOf, untilLight, type Ramp } from "./backdrop";
import {
  NODES, SPIN_S, circleReach, drawCircle, inkOf, makeGlyphs, nodeAngles, nodeArc, nodesShown, radiusFor, spinWait, threadLong, type Spread,
  threadOf, type CircleFrame, type Ink,
} from "./circle";
import { Aura, atCore, inRoom, tintOf } from "./doing";
import { DueList, DueLoop, steady, type Box, type Layer } from "./due";
import { Freshness, GONE_EVENT, NOW_CMD, SEEN_EVENT, STATUS_CMD, delayOf, parseGone, parseSeen } from "./feed";
import { FRITZ_CMD, FRITZ_EVENT, Follow, parsePlace } from "./follow";
import { Ghost } from "./ghost";
import { TILE, grainOf, noiseTile, type Grain } from "./grain";
import { MARKS, inPlace, marksFor } from "./orrery/dial";
import { Orrery, PLATE_MS } from "./orrery/orrery";
import { DYES, FACE, SUN_REACH, drawSun } from "./orrery/plate";
import { drawThreads, threadsReach } from "./orrery/threads";
import { Overlay } from "./overlay";
import { PORTAL_EVENT, Portal, RING_REACH, SPOTLIGHT_EVENT, drawPortal, parsePortal } from "./portal";
import { COVERED_CMD, COVERED_EVENT, SceneRun } from "./scene";
import { SCREEN_CMD, SCREEN_EVENT, parseScreen } from "./screen";
import { SPARK_REACH, Spark, drawSpark, sparkAt } from "./spark";
import { css } from "./study/pen";
import { DARKS, Room, type Told as RoomTold } from "./study/room";
import { WIDGETS, savedLayout, type WidgetName } from "./widgets/layout";
import { SIZES_CMD, sizesArgs } from "./widgets/measure";
import { mountWidgets } from "./widgets/mount";
import { CLOCK_FORMAT_CMD, parseClockFormat, untilNextMinute } from "./widgets/text";

/** Between two frames of the circle while it is on its way after him, and of
 * the ring while it flares; and of the circle while it only fades, which is
 * slow and faint (ms). */
const MOVING_MS = 1000 / 30;
const FADING_MS = 100;
/** The most of its way the circle goes in one frame, in seconds: it sets out
 * at whatever time has passed since the last. */
const MOVE_S = 0.1;
/** Between two frames of a scene that rests (ms). */
const STILL_MS = 10 * 60 * 1000;
/** How much sooner than the minute the light may be drawn, with another
 * layer (ms). */
const LIGHT_EARLY_MS = 1000;
/** The least time between two frames drawn out of turn in a still scene
 * (his place, as he is dragged, comes as often as the mouse moves). */
const SOON_MS = 33;
/** How long he must have stayed put before a covered page puts its circle
 * round him: he can be dragged about on a maximised window, and nobody
 * sees the scene behind it. */
const SETTLED_MS = 300;
/** And before the study's light comes round to him: it is a new picture. */
const AIM_MS = 2000;
const MINUTE_MS = 60_000;

const canvas = document.getElementById("backdrop") as HTMLCanvasElement;
const ctx = canvas.getContext("2d", { alpha: false });
/** The light's round him, the circle's, its spark's and the ring's own small
 * canvases, over the backdrop's; and the last picture's, as large as that. */
const auraCanvas = document.getElementById("aura") as HTMLCanvasElement;
const ghostCanvas = document.getElementById("ghost") as HTMLCanvasElement;
const circleCanvas = document.getElementById("circle") as HTMLCanvasElement;
const beadCanvas = document.getElementById("bead") as HTMLCanvasElement;
const sparkCanvas = document.getElementById("spark") as HTMLCanvasElement;
const ringCanvas = document.getElementById("ring") as HTMLCanvasElement;
const lit = new Overlay(auraCanvas, auraCanvas.getContext("2d"));
const circle = new Overlay(circleCanvas, circleCanvas.getContext("2d"));
const bead = new Overlay(beadCanvas, beadCanvas.getContext("2d"));
const streak = new Overlay(sparkCanvas, sparkCanvas.getContext("2d"));
const flare = new Overlay(ringCanvas, ringCanvas.getContext("2d"));

/** Which scene it is; null until the owner's settings have said. */
let scene: Scene | null = null;
/** Which cards the owner has: the circle has a node for each. */
let cards: Cards = CARDS_AT_FIRST;
/** Everything the page asks as it starts has been answered: the study and the
 * orrery are drawn then, and not twice. */
let briefed = false;
let ramp: Ramp | null = null;
let ink: Ink | null = null;
/** The owner's accent, and whether the page is a light one. */
let wears: { accent: Accent; light: boolean } = { accent: "brand", light: false };
let grain: Grain | null = null;
let grainOn = false;
let pattern: CanvasPattern | null = null;
let size = { width: 0, height: 0 };
let dpr = 1;
/** Frames, and how often each layer was drawn, for the live checks. */
let frames = 0;
const drawn = { light: 0, circle: 0, spark: 0, ring: 0, life: 0, shadow: 0 };
let shown = false;
/** A GPU reset has the backdrop's context: nothing drawn shows until it is
 * restored. */
let lost = false;
let covered = false;
let displayOn = true;
/** The scene is to go easy on the PC. */
let easy = false;
/** Which rare moments the owner has the study have (study/moments.ts); that he
 * is to be quiet, when none passes; and whether this is the main screen, the
 * only one they pass on, and the one with the cards. */
let rare = momentsOf(null);
let hushed = false;
let main = false;
let online = false;
/** Ten seconds without his brain: the cards say so then, not at once, so a
 * link that drops and mends in a moment changes none of them (the threads
 * go dark at once). */
const adrift = new Adrift(performance.now());
/** He has had it since this page started. */
let met = false;
/** The scene was covered, uncovered, or out of sight (the display off):
 * its next frame puts the circle where it now is, rather than fading from
 * what it was, so a cover's coming or going never blinks it. */
let snapNext = false;
const glyphs = makeGlyphs();
/** The weather's node's mark, as it last was, and by a word of when. */
let sky: SkySigil = "weather";
let skyAt = Number.NEGATIVE_INFINITY;
/** What the owner's legendaries are, by the Tyria card's last word, and when
 * that was. */
let legends: readonly string[] = [];
let legendsAt = Number.NEGATIVE_INFINITY;
const follow = new Follow();
const portal = new Portal();
const spark = new Spark();
const fresh = new Freshness();
// On the primary monitor, the cards' sizes go to Settings › Layout, and
// the circle's nodes keep clear of the cards as they come and move.
const widgets = mountWidgets(document.getElementById("widgets") as HTMLElement, (sizes, rects, on) =>
  invoke(SIZES_CMD, sizesArgs(sizes, rects, on)), () => {
    both({ study: (r) => r.shelve(), orrery: (o) => o.turn() });
    redrawSoon();
  });

/** When the light is next to be drawn, and when the circle and the ring last
 * were, by the page's clock (ms). */
let lightDue = Number.NEGATIVE_INFINITY;
let circleAt = Number.NEGATIVE_INFINITY;
let flareAt = Number.NEGATIVE_INFINITY;
/** The circle isn't as things are now: a thread, a node or a card changed. */
let circleOld = false;
/** The circle as last drawn: what a spark's thread is on. */
let circled: CircleFrame | null = null;
/** When the scene's clock last moved, by the page's: what comes by the one
 * comes so much later by the other. */
let ticked = 0;

/** All of the page. */
const whole = (): Box => ({ left: 0, top: 0, right: size.width, bottom: size.height });

/** The light over all of the page, as the minute turns. */
const light: Layer = {
  due: () => lightDue,
  early: LIGHT_EARLY_MS,
  keeps: true,
  box: whole,
  draw: () => {
    if (!ctx || !ramp) return;
    drawBackdrop(ctx, ramp);
    lightDue = performance.now() + untilLight(Date.now(), LIGHT_EARLY_MS);
  },
};

/** The circle: at every step of its ticks, and faster while it moves. */
const circling: Layer = {
  due: () => circleAt + circleWait(),
  get early() {
    return Math.min(FADING_MS, circleWait() / 4);
  },
  box: () => circle.over(follow.x, follow.y, circleReach(radiusFor(follow.size))),
  draw: () => {
    circleAt = steady(circleAt, circleWait(), performance.now());
    circleOld = false;
    drawn.circle += 1;
    if (ink && follow.presence > 0) {
      drawStudyCircle(ink, run.time);
    } else {
      circled = null;
      circle.clear();
    }
    // It may have moved from under its spark.
    drawStreak();
  },
};

/** How long a circle just drawn holds (ms). */
function circleWait(): number {
  if (follow.travelling) return MOVING_MS;
  if (circleOld) return SOON_MS;
  // Gone, it is taken off.
  if (follow.moving || (follow.presence === 0 && circle.side > 0)) return FADING_MS;
  return follow.presence > 0 && run.pace > 0 ? (1000 * spinWait(radiusFor(follow.size))) / run.pace : Number.POSITIVE_INFINITY;
}

/** The orrery's threads, or the Sun, as far as he isn't in its place: again as
 * one of them changes, and as he comes and goes. */
let strung = Number.NaN;
const there = (): number => (orrery ? follow.presence * inPlace(orrery.dial, follow) : 0);
const strings: Layer = {
  // While he is still on his way, though none of it shows yet: nothing else
  // may have the scene go on.
  due: () => circleAt + (circleOld ? SOON_MS : follow.moving || there() !== strung ? FADING_MS : Number.POSITIVE_INFINITY),
  box: () => {
    const { x, y, r } = orrery!.dial;
    return circle.over(x, y, there() > 0 ? threadsReach(r * MARKS) : r * SUN_REACH);
  },
  draw: () => {
    if (!orrery) return;
    circleAt = steady(circleAt, circleOld ? SOON_MS : FADING_MS, performance.now());
    circleOld = false;
    strung = there();
    drawn.circle += 1;
    const { dial } = orrery;
    if (strung > 0) {
      const { x, y, r } = dial;
      const cardsNow = widgets.boxes();
      const nodes = nodesNow();
      const spread: Spread = (n, on) => marksFor(dial, n, on, cardsNow);
      const arc = nodeArc(x, y, r * MARKS, size.width, size.height, cardsNow, nodes.length, spread) ?? [-Math.PI, Math.PI];
      const angles = spread(nodes.length, arc);
      const frame: CircleFrame = { x, y, r: r * MARKS, presence: strung, spin: 0, nodes: nodes.map((n, i) => ({ ...n, angle: angles[i]! })) };
      circled = frame;
      circle.draw(x, y, threadsReach(frame.r), dpr, (c) => {
        drawSun(c, dial, 1 - strung);
        drawThreads(c, frame, wears.accent, glyphs);
      });
    } else {
      circled = null;
      circle.draw(dial.x, dial.y, dial.r * SUN_REACH, dpr, (c) => drawSun(c, dial, 1));
    }
    drawStreak();
  },
};

/** The spark, step by step along its thread, and as the next sets out. */
const sparks: Layer = {
  due: () => {
    if (!sparking() || !circled) return streak.side > 0 ? ticked : Number.POSITIVE_INFINITY;
    return ticked + (1000 * (spark.next(threadLong(circled.r)) - run.time)) / run.pace;
  },
  box: () => circle.over(circled?.x ?? follow.x, circled?.y ?? follow.y, 0),
  draw: drawStreak,
};

/** Whether a spark may run: none while the loop runs for a ring alone (they
 * would come and go with it), nor with no thread lit. */
const sparking = (): boolean => run.now === "loop" && !easy && run.pace > 0 && circled !== null && circled.nodes.some((n) => n.lit);

/** Where he is going: only while the loop runs, never in a kept frame. */
const ringNow = (): ReturnType<Portal["ring"]> => (run.now === "loop" ? portal.ring(performance.now()) : null);

/** The summoning ring, while it flares. */
const summons: Layer = {
  due: () => (ringNow() ? flareAt + MOVING_MS : flare.side > 0 ? ticked : Number.POSITIVE_INFINITY),
  box: () => {
    const ring = ringNow();
    return ring ? flare.over(ring.x, ring.y, ring.open + RING_REACH) : flare.over(0, 0, 0);
  },
  draw: () => {
    flareAt = steady(flareAt, MOVING_MS, performance.now());
    const ring = ringNow();
    if (ink && ring) {
      const k = ink;
      drawn.ring += 1;
      flare.draw(ring.x, ring.y, ring.open + RING_REACH, dpr, (c) => drawPortal(c, ring, k));
    } else {
      flare.clear();
    }
  },
};

/** The scene moves by itself now: not held still, nor woken for a ring or
 * his way alone. */
const lively = (): boolean => run.now === "loop" && !easy && run.pace > 0;
/** The scene's last picture, while it goes. */
const ghost = new Ghost(ghostCanvas, canvas, lively, whole);
/** The light near him, by what he is doing: in the study, a dim room by day
 * and on the light theme too, a lamp's. */
const aura = new Aura({
  overlay: lit,
  him: follow,
  dpr: () => dpr,
  lively,
  tint: (doing) => tintOf(doing, wears.accent, wears.light && scene === "quiet"),
  shape: () => (scene === "study" ? inRoom(follow, room?.stood ?? 0) : atCore(follow, radiusFor(follow.size) * 0.86)),
});
/** The study itself, while that is the scene. */
const room: Room | null = ctx && new Room({
  ctx,
  ghost,
  host: document.getElementById("study") as HTMLElement,
  him: follow,
  cards: () => widgets.boxes(),
  time: () => run.time,
  pace: () => run.pace,
  lively,
  busy: () => aura.level(performance.now()),
  may: (name) => main && !hushed && rare.moments === "all" && (name !== "visitor" || rare.visitor),
  over: grainOver,
  again: () => redrawSoon(),
  count: (name) => (drawn[name] += 1),
});

/** The orrery, while that is. */
const orrery: Orrery | null = ctx && new Orrery({
  ctx,
  ghost,
  bead,
  him: follow,
  darks: DARKS,
  cards: () => widgets.boxes(),
  lively,
  over: grainOver,
  count: (name) => (drawn[name] += 1),
});

const quiet = new DueList([light, aura.layer, circling, sparks, summons]);
const study = new DueList([...(room?.layers ?? []), aura.layer, summons]);
const heavens = new DueList([...(orrery?.layers ?? []), aura.layer, strings, sparks, summons]);
const layers = (): DueList => (scene === "study" ? study : scene === "orrery" ? heavens : quiet);
/** What the study and the orrery are each told, whichever is on: whether that
 * changes the one that is. */
const both = (tell: { study?: (r: Room) => boolean; orrery?: (o: Orrery) => boolean }): boolean => {
  const news = { study: !!room && !!tell.study?.(room), orrery: !!orrery && !!tell.orrery?.(orrery), quiet: false };
  return scene !== null && news[scene];
};

/** Whether there is anything to draw with, and on, and what. */
const ready = (): boolean => ctx !== null && ramp !== null && size.width > 0 && !lost && (scene === "quiet" || (scene !== null && briefed));
/** What isn't left halfway when the scene is to rest. */
const stirring = (): boolean => follow.moving || portal.ring(performance.now()) !== null;
const loop = new DueLoop((dt) => run.tick(dt), () => (ready() ? layers().wait(performance.now()) : Number.POSITIVE_INFINITY));
const run = new SceneRun((_t, dt) => {
  if (!ready()) return;
  const now = performance.now();
  const looping = run.now === "loop";
  follow.step(Math.min(dt, MOVE_S), !looping || snapNext);
  snapNext = false;
  ticked = now;
  if (dt > 0) layers().tick(now);
  else layers().all(now);
  // Hidden until it has a frame in the owner's mood (wallpaper.html), and
  // again while a GPU reset has left it blank.
  if (!shown) {
    canvas.style.visibility = "visible";
    shown = true;
  }
  frames += 1;
  if (!looping) {
    restedAt = now;
    watchStale();
  } else if (dt === 0) loop.wake();
}, loop, stirring);

/** The light over the whole page as the hour has it, and the grain over it. */
function drawBackdrop(c: CanvasRenderingContext2D, colours: Ramp): void {
  drawn.light += 1;
  paint(c, size.width, size.height, colours, glowAt(Date.now() / 1000));
  grainOver(c);
}

function grainOver(c: CanvasRenderingContext2D): void {
  c.save();
  if (grainOn && grain && pattern) {
    c.globalCompositeOperation = grain.blend;
    c.globalAlpha = grain.opacity;
    c.fillStyle = pattern;
    c.fillRect(0, 0, size.width, size.height);
  }
  c.restore();
}

/** The circle's nodes as things are now, none for a card the owner has
 * hidden, and which are lit. */
const nodesNow = (): Omit<CircleFrame["nodes"][number], "angle">[] =>
  nodesShown((n) => fresh.known(n)).filter((n) => cards[n])
    .map((name) => ({ name, lit: fresh.lit(name, performance.now(), online), sigil: name === "weather" ? sky : name }));

/** Whether the circle drawn isn't as things are now: a node come or gone, a
 * thread lit or dark, the weather another. Never so with none drawn. */
function nodesChanged(): boolean {
  const told = (nodes: ReturnType<typeof nodesNow>): string => nodes.map((n) => `${n.name} ${n.lit} ${n.sigil}`).join();
  return circled !== null && told(circled.nodes) !== told(nodesNow());
}

/** The circle where it is round Fritz, at scene time `t`, on its canvas. */
function drawStudyCircle(k: Ink, t: number): void {
  const { x, y, presence } = follow;
  const r = radiusFor(follow.size);
  const nodes = nodesNow();
  const arc = nodeArc(x, y, r, size.width, size.height, widgets.boxes(), nodes.length)
    ?? [-Math.PI, Math.PI];
  const angles = nodeAngles(nodes.length, arc);
  const frame: CircleFrame = {
    x,
    y,
    r,
    presence,
    spin: (t / SPIN_S) * Math.PI * 2,
    nodes: nodes.map((n, i) => ({ ...n, angle: angles[i]! })),
  };
  circled = frame;
  circle.draw(x, y, circleReach(r), dpr, (c) => drawCircle(c, frame, k, glyphs));
}

/** The spark where it is on its thread now, on its canvas; none, taken off. */
function drawStreak(): void {
  const c = circled;
  const at = c && sparking() ? spark.at(run.time, c.nodes.filter((n) => n.lit).map((n) => n.name)) : null;
  const node = c?.nodes.find((n) => n.name === at?.name);
  if (!c || !ink || !at || !node) {
    streak.clear();
    return;
  }
  const thread = threadOf(c, node.angle);
  const { x, y } = sparkAt(thread, at.along);
  // On the orrery it is of the plate's own colours, and as bright as its
  // threads.
  const [colour, strength] = scene === "orrery" ? [css(DYES[wears.accent].pale), 0.9] : [ink.accent, undefined];
  drawn.spark += 1;
  streak.draw(x, y, SPARK_REACH, dpr, (p) => drawSpark(p, thread, at.along, c.presence, colour, strength));
}

/** The owner's scene, from the settings: the other's is taken off. */
function setScene(next: Scene): void {
  if (next === scene) return;
  scene = next;
  // The cards are less clear over a room than over a plain light
  // (widgets.css).
  document.documentElement.dataset.scene = next;
  follow.close = next !== "quiet";
  circled = null;
  circle.clear();
  streak.clear();
  strung = Number.NaN;
  if (next !== "study") room?.clear();
  if (next !== "orrery") orrery?.clear();
  lightDue = Number.NEGATIVE_INFINITY;
  drawAgain();
}

/** Once he has stood still for a while, the study's light falls where he
 * does, and the orrery is round him. */
let aiming: ReturnType<typeof setTimeout> | null = null;
function aimSoon(): void {
  if (aiming !== null) clearTimeout(aiming);
  aiming = setTimeout(() => {
    aiming = null;
    if (both({ study: (r) => r.aim(), orrery: (o) => o.aim() })) redrawSoon();
  }, AIM_MS);
}

/** Draw the circle again soon, as a thread, a node or a card changed, or the
 * study, as something in it did: at most once per SOON_MS however often it is asked. A covered page draws the
 * frame it keeps, or it would be seen as it was, for a moment, when the
 * cover goes. */
let soon: ReturnType<typeof setTimeout> | null = null;
function redrawSoon(): void {
  if (covered) {
    keepSoon();
    return;
  }
  if (run.now === "loop") {
    circleOld = true;
    loop.wake();
    return;
  }
  if (soon !== null) return;
  soon = setTimeout(() => {
    soon = null;
    run.redraw();
  }, SOON_MS);
}

/** Word came of a widget, or of the link: the circle again if it changes
 * that. Most of it doesn't (the clock comes every minute, to a covered page
 * and a resting one too), and only puts off when a thread is to go dark. */
function redrawChanged(): void {
  if (nodesChanged()) redrawSoon();
  else if (run.now !== "loop") watchStale();
}

/** Drawn again now, under a cover too: what was on a canvas is gone (a
 * resize, a GPU reset), or what is there was only now asked for, as the
 * page starts. Else that would be seen from the moment the cover goes until
 * the shell has seen that it has. */
function drawAgain(): void {
  if (run.placed() !== "covered") run.redraw();
}

/** Under a cover: draw the frame this page keeps, and shows the moment the
 * cover goes, as things are now (SceneRun.placed), once nothing has changed
 * for SETTLED_MS. Uncovered before that, its first frame does it. */
let settling: ReturnType<typeof setTimeout> | null = null;
function keepSoon(): void {
  if (settling !== null) clearTimeout(settling);
  settling = setTimeout(() => {
    settling = null;
    if (!covered) return;
    snapNext = true;
    run.placed();
  }, SETTLED_MS);
}

/** A still scene draws again when a lit thread's widget goes stale, which
 * no event says, and every STILL_MS while it can be seen, for its hour; the
 * study as each minute turns, for its clock. */
let staleTimer: ReturnType<typeof setTimeout> | null = null;
/** Whether it shows one frame for as long as it lasts: held still, or under a
 * cover, where the frame kept is the first seen as the cover goes. */
const resting = (): boolean => run.now === "still" || covered;
/** When its last still frame was drawn, by the page's clock (ms). */
let restedAt = 0;
/** How long that one is still true, from `now`. */
function trueFor(now: number): number {
  if (scene === "study" && !covered) return Math.min(MINUTE_MS - (Date.now() % MINUTE_MS), restedAt + MINUTE_MS - now);
  // By its picture, which a frame for something else doesn't paint anew.
  if (scene === "orrery" && !covered) return Math.min(orrery?.until ?? 0, restedAt + PLATE_MS) - now;
  return restedAt + STILL_MS - now;
}
function watchStale(): void {
  if (staleTimer !== null) clearTimeout(staleTimer);
  staleTimer = null;
  const now = performance.now();
  const left = (fresh.untilStale(now) ?? Number.POSITIVE_INFINITY) + 50;
  const again = resting() ? Math.max(0, trueFor(now)) : Number.POSITIVE_INFINITY;
  const wait = Math.min(left, again);
  if (wait === Number.POSITIVE_INFINITY) return;
  staleTimer = setTimeout(() => {
    staleTimer = null;
    if (run.now === "loop") return;
    if (nodesChanged() || (resting() && performance.now() - now >= again)) redrawSoon();
    else watchStale();
  }, delayOf(wait));
}

// For the live checks, as the avatar's page has its own: what the scene is
// doing. Read-only.
(window as unknown as Record<string, unknown>).__fritzScene = () => ({
  scene,
  drawing: run.now,
  running: loop.running,
  sleeps: loop.running && ready() ? layers().wait(performance.now()) : null,
  time: run.time,
  frames,
  drawn: { ...drawn },
  covered,
  displayOn,
  easy,
  online,
  away: adrift.at(performance.now()),
  width: canvas.width,
  height: canvas.height,
  small: { aura: lit.side, circle: circle.side, bead: bead.side, spark: streak.side, ring: flare.side },
  circle: { x: follow.x, y: follow.y, size: follow.size, presence: follow.presence },
  room: scene === "study" ? room?.state : null,
  orrery: scene === "orrery" ? orrery?.state : null,
  portal: portal.ring(performance.now()),
  lit: NODES.filter((n) => fresh.lit(n, performance.now(), online)),
  grain: grainOn && grain !== null,
  cards: [...document.querySelectorAll<HTMLElement>(".widget")].map((e) => {
    const r = e.getBoundingClientRect();
    return { name: e.dataset.widget, stale: !holds(e.dataset.widget ?? "", performance.now()), text: e.textContent,
             x: r.left, y: r.top, width: r.width, height: r.height };
  }),
});

const isWidget = (name: string): name is WidgetName => (WIDGETS as readonly string[]).includes(name);

/** Whether what widget `name`'s card says still holds at `now`: heard
 * within its time, and he isn't without his brain. */
const holds = (name: string, now: number): boolean => fresh.lit(name, now, !adrift.at(now));

/** Each card's freshness now, and whether he is without his brain; again
 * when the soonest fresh one goes stale, or he comes to be without it
 * (a timer: no event says either). */
let litTimer: ReturnType<typeof setTimeout> | null = null;
function refreshLit(): void {
  if (litTimer !== null) clearTimeout(litTimer);
  litTimer = null;
  const now = performance.now();
  widgets.setLit(Object.fromEntries(WIDGETS.map((n) => [n, holds(n, now)])));
  widgets.setAway(adrift.at(now));
  // The study's candles are his link, and go out as late as he says it.
  const changed = both({ study: (r) => r.tell({ lit: online || (met && !adrift.at(now)) }) });
  // The orrery's threads stand still, so one that goes dark is to be told.
  if (changed || nodesChanged()) redrawSoon();
  const left = Math.min(fresh.untilStale(now) ?? Number.POSITIVE_INFINITY, adrift.untilAdrift(now) ?? Number.POSITIVE_INFINITY);
  if (left < Number.POSITIVE_INFINITY) litTimer = setTimeout(refreshLit, delayOf(left + 50));
}

/** The clock card's time, brought up to date now and again as each minute
 * turns (by the brain's time, kept since its last word); the agenda's
 * events go as they end by the same minute. */
let clockTimer: ReturnType<typeof setTimeout> | null = null;
function tickClock(): void {
  if (clockTimer !== null) clearTimeout(clockTimer);
  clockTimer = null;
  const at = widgets.clockAt();
  const payload = widgets.clockPayload() as { now?: unknown; zone?: unknown } | undefined;
  const now = performance.now();
  widgets.setTick(now);
  if (at === null || typeof payload?.now !== "string" || typeof payload.zone !== "string") return;
  clockTimer = setTimeout(tickClock, untilNextMinute({ now: payload.now, zone: payload.zone }, now - at));
}

/** The owner's legendaries stand on the study's shelves where their card is
 * shown: on the main screen, while it is on. */
const shelve = (): void => {
  if (both({ study: (r) => r.shelve(main && cards.tyria ? legends : []) })) redrawSoon();
};

/** A widget heard `ageMs` ago, at the page's `now`. */
function heard(name: string, payload: unknown, ageMs: number, now: number): void {
  if (!isWidget(name)) return;
  widgets.hear(name, payload, now - ageMs);
  if (name === "clock") tickClock();
  if (name === "tyria" && isWidgetPayload(name, payload) && now - ageMs >= legendsAt) {
    [legends, legendsAt] = [(payload as TyriaPayload).gold ?? [], now - ageMs];
    shelve();
  }
  if (name !== "weather") return;
  // The newer kept, as the card keeps it.
  if (isWidgetPayload(name, payload) && now - ageMs >= skyAt) [sky, skyAt] = [skyOf(payload), now - ageMs];
  const of = payload as WeatherPayload;
  if (both({ study: (r) => r.hear(of, now - ageMs), orrery: (o) => o.hear(of) })) redrawSoon();
}

/** The grain's noise as a pattern, one noise pixel to a device pixel. */
function makePattern(c: CanvasRenderingContext2D, scale: number): CanvasPattern | null {
  const tile = document.createElement("canvas");
  tile.width = TILE;
  tile.height = TILE;
  const t = tile.getContext("2d");
  if (!t) return null;
  t.putImageData(new ImageData(noiseTile(), TILE, TILE), 0, 0);
  const p = c.createPattern(tile, "repeat");
  p?.setTransform(new DOMMatrix().scale(1 / scale));
  return p;
}

/** Size the canvas to the page, in device pixels (capped at 2 per CSS
 * pixel). The window is built at its monitor's size and given its real
 * one when it is moved behind the icons; a size under a pixel (not there
 * yet) keeps the last. */
function fit(): void {
  const width = window.innerWidth;
  const height = window.innerHeight;
  if (width < 1 || height < 1 || !ctx) return;
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  size = { width, height };
  // The shell's pixels are the monitor's own: devicePixelRatio, uncapped.
  follow.setScale(window.devicePixelRatio || 1);
  portal.setScale(window.devicePixelRatio || 1);
  widgets.setView(window.devicePixelRatio || 1, height);
  pattern = makePattern(ctx, dpr);
  // A canvas given a size is cleared: drawn again now, or when anything is
  // next drawn at all.
  lightDue = Number.NEGATIVE_INFINITY;
  room?.fit(width, height, dpr);
  orrery?.fit(width, height, dpr);
  drawAgain();
}

/** A move to a monitor with another scale changes devicePixelRatio without
 * always firing `resize`; the query re-arms itself on each change. */
function watchPixelRatio(): void {
  window
    .matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
    .addEventListener("change", () => {
      fit();
      watchPixelRatio();
    }, { once: true });
}

/** Ask the shell for something once listening, keeping a newer event's
 * word over the answer. */
async function asked<T>(cmd: string, heard: () => number, parse: (v: unknown) => T | undefined): Promise<T | undefined> {
  const before = heard();
  try {
    const v = parse(await invoke<unknown>(cmd));
    return heard() === before ? v : undefined;
  } catch {
    // Not asked as a study scene (a plain browser).
    return undefined;
  }
}

async function boot(): Promise<void> {
  fit();
  window.addEventListener("resize", fit);
  watchPixelRatio();
  // A GPU reset (a driver update, a TDR) blanks the canvas: it is hidden,
  // so the webview's own mood-coloured background shows, and nothing is
  // drawn into it until the context is back. A restored context has lost
  // its scale too, so it is fitted again, which draws it (a still scene
  // would otherwise wait for its next change).
  canvas.addEventListener("contextlost", () => {
    lost = true;
    shown = false;
    canvas.style.visibility = "hidden";
  });
  canvas.addEventListener("contextrestored", () => {
    lost = false;
    fit();
  });
  // The small ones, each by itself: drawn again once it has its own back.
  for (const [small, on] of [[auraCanvas, lit], [circleCanvas, circle], [beadCanvas, bead], [sparkCanvas, streak], [ringCanvas, flare]] as const) {
    small.addEventListener("contextlost", () => on.setLost(true));
    small.addEventListener("contextrestored", () => {
      on.setLost(false);
      drawAgain();
    });
  }

  // Which scene, before the first colours come: neither is seen for the other.
  let settingsEvents = 0;
  const setLayout = (settings: unknown): void => {
    cards = cardsOf(settings);
    widgets.setCards(cards);
    widgets.setSaved(savedLayout(settings));
    shelve();
    rare = momentsOf(settings);
    if (both({ study: (r) => r.tell({ seasons: rare.moments !== "none" }) })) redrawSoon();
  };
  await listen<unknown>(SETTINGS_EVENT, (e) => {
    settingsEvents += 1;
    setScene(sceneOf(e.payload));
    // Before the theme hears of it, which has the scene drawn again.
    setLayout(e.payload);
  });
  const settings = await asked(GET_SETTINGS_CMD, () => settingsEvents, (v) => (v === undefined ? undefined : v));
  if (settings !== undefined) setLayout(settings);
  if (scene === null) setScene(sceneOf(settings));

  await watchTheme(document.documentElement, (t, motion) => {
    const style = getComputedStyle(document.documentElement);
    ramp = rampOf(style, t.theme === "light");
    ink = inkOf(style);
    wears = { accent: t.accent, light: t.theme === "light" };
    grain = grainOf(style);
    grainOn = t.grain;
    lightDue = Number.NEGATIVE_INFINITY;
    // Any setting is told here, his colours or not.
    const worn: Pick<RoomTold, "mood" | "accent" | "grain"> = { mood: t.mood, accent: t.accent, grain: `${grainOn} ${JSON.stringify(grain)}` };
    room?.tell(worn);
    orrery?.tell(worn);
    widgets.setText(textScale(t));
    run.setTheme(motion.factor);
  });

  let displayEvents = 0;
  await listen<unknown>(POWER_EVENT, (e) => {
    const on = parseDisplay(e.payload);
    if (on === null) return;
    displayEvents += 1;
    if (on && !displayOn) {
      snapNext = true;
      // The page's clock may have stood while the PC slept.
      lightDue = Number.NEGATIVE_INFINITY;
      room?.stale();
      orrery?.stale();
    }
    displayOn = on;
    run.setDisplay(on);
  });
  const heardDisplay = displayEvents;
  displayOn = afterAsking(await fetchDisplayOn(), heardDisplay, displayEvents, displayOn);
  run.setDisplay(displayOn);

  // This window's own word: a plain listen would hear every study scene's,
  // and his page's.
  const me = getCurrentWebviewWindow();
  // Whether the scene is to go easy on the PC.
  let easyEvents = 0;
  const goEasy = (on: boolean): void => {
    easy = on;
    run.setEasy(on);
  };
  await me.listen<unknown>(EASY_EVENT, (e) => {
    const on = parseEasy(e.payload);
    if (on === null) return;
    easyEvents += 1;
    goEasy(on);
  });
  const heardEasy = easyEvents;
  goEasy(afterAsking(await fetchEasy(), heardEasy, easyEvents, easy));

  // Whether he is to be quiet.
  let quietEvents = 0;
  await me.listen<unknown>(QUIET_EVENT, (e) => {
    const on = parseQuiet(e.payload);
    if (on === null) return;
    quietEvents += 1;
    hushed = on;
    if (run.now === "loop") loop.wake();
  });
  const heardQuiet = quietEvents;
  hushed = afterAsking(await fetchQuiet(), heardQuiet, quietEvents, hushed);

  let coveredEvents = 0;
  await me.listen<unknown>(COVERED_EVENT, (e) => {
    if (typeof e.payload !== "boolean") return;
    coveredEvents += 1;
    // Covered or uncovered, the next frame puts the circle where it now
    // is: the frame kept under a cover, and the first after it.
    if (covered !== e.payload) snapNext = true;
    covered = e.payload;
    run.setCovered(covered);
  });
  const wasCovered = await asked(COVERED_CMD, () => coveredEvents, (v) => v === true);
  if (wasCovered !== undefined) {
    covered = wasCovered;
    run.setCovered(covered);
  }

  // Where Fritz is on this monitor.
  let placeEvents = 0;
  await me.listen<unknown>(FRITZ_EVENT, (e) => {
    const place = parsePlace(e.payload);
    if (place === undefined) return;
    placeEvents += 1;
    follow.set(place);
    aimSoon();
    if (covered) {
      keepSoon();
      return;
    }
    const now = run.placed();
    // The circle sets out after him, or a still scene is drawn again soon.
    if (now === "loop") loop.wake();
    else if (now === "still") redrawSoon();
  });
  const place = await asked(FRITZ_CMD, () => placeEvents, parsePlace);
  if (place !== undefined) {
    follow.set(place);
    room?.aim();
    orrery?.aim();
    drawAgain();
  }
  // What he is doing: the light near him goes by it.
  let doingEvents = 0;
  await me.listen<unknown>(DOING_EVENT, (e) => {
    const doing = parseDoing(e.payload);
    if (doing === undefined) return;
    doingEvents += 1;
    if (aura.set(doing)) loop.wake();
  });
  const doing = await asked(DOING_CMD, () => doingEvents, parseDoing);
  if (doing !== undefined && aura.set(doing)) loop.wake();
  // Where he is going, to a card this page draws.
  await me.listen<unknown>(PORTAL_EVENT, (e) => {
    const at = parsePortal(e.payload);
    if (at === undefined || !run.lively) return;
    portal.flare(at, performance.now());
    run.stir();
    loop.wake();
  });
  // A card rung, by the tour (plan 20, T4) or as he has put something on it
  // (plan 22, R28): the same ring, round it.
  await me.listen<unknown>(SPOTLIGHT_EVENT, (e) => {
    const at = parsePortal(e.payload);
    if (at === undefined || !run.lively) return;
    portal.flare(at, performance.now());
    run.stir();
    loop.wake();
  });

  // The brain's link, and its widgets as they come.
  let linkEvents = 0;
  await listen<unknown>(COMPANION_STATUS_EVENT, (e) => {
    const s = parseCompanionStatus(e.payload);
    if (!s) return;
    linkEvents += 1;
    online = s.link === "online";
    met ||= online;
    adrift.heard(online, performance.now());
    refreshLit();
    redrawChanged();
  });
  const link = await asked(STATUS_CMD, () => linkEvents, (v) => parseCompanionStatus(v) ?? undefined);
  if (link) {
    online = link.link === "online";
    met ||= online;
    adrift.heard(online, performance.now());
  }
  // One the brain no longer feeds this desk: its card and node go.
  await me.listen<unknown>(GONE_EVENT, (e) => {
    const names = parseGone(e.payload);
    if (!names) return;
    const now = performance.now();
    for (const name of names) {
      fresh.forget(name, now);
      if (isWidget(name)) widgets.forget(name, now);
      if (name === "weather" && both({ study: (r) => r.hear(null, now), orrery: (o) => o.hear(null) })) redrawSoon();
      if (name === "tyria") {
        [legends, legendsAt] = [[], now];
        shelve();
      }
    }
    refreshLit();
    redrawChanged();
  });
  await me.listen<unknown>(SEEN_EVENT, (e) => {
    const s = parseSeen(e.payload);
    if (!s) return;
    const now = performance.now();
    fresh.hear(s, now);
    heard(s.name, s.payload, s.ageMs, now);
    refreshLit();
    redrawChanged();
  });
  try {
    const all = await invoke<unknown>(NOW_CMD);
    const at = performance.now();
    if (Array.isArray(all)) for (const item of all) {
      const s = parseSeen(item);
      // Each kept unless an event since was newer (Freshness.hear and the
      // cards both keep the newer).
      if (s) {
        fresh.hear(s, at);
        heard(s.name, s.payload, s.ageMs, at);
      }
    }
  } catch {
    // A plain browser: none.
  }
  refreshLit();

  // The key that opens Ask Fritz, for his desk's card before anything is
  // asked at it; again whenever Settings changes one.
  let keyEvents = 0;
  await me.listen<unknown>(HOTKEYS_BOUND_EVENT, (e) => {
    keyEvents += 1;
    widgets.setAskKey(promptKeyOf(e.payload));
  });
  const key = await asked(HOTKEYS_BOUND_CMD, () => keyEvents, promptKeyOf);
  if (key !== undefined) widgets.setAskKey(key);

  // How the owner writes the time (Windows' Regional format), asked once
  // as the scene starts; and this monitor: the cards are drawn on the primary
  // one only.
  const format = await asked(CLOCK_FORMAT_CMD, () => 0, parseClockFormat);
  if (format !== undefined) {
    widgets.setFormat(format);
    const twelves = format.hour12 ?? new Intl.DateTimeFormat(format.locale, { hour: "numeric" }).resolvedOptions().hour12 ?? true;
    if (both({ orrery: (o) => o.tell({ twelves }) })) redrawSoon();
  }
  let screenEvents = 0;
  await me.listen<unknown>(SCREEN_EVENT, (e) => {
    const s = parseScreen(e.payload);
    if (s === undefined) return;
    screenEvents += 1;
    main = s?.primary === true;
    widgets.setScreen(s);
    shelve();
  });
  const screen = await asked(SCREEN_CMD, () => screenEvents, parseScreen);
  if (screen !== undefined) {
    main = screen?.primary === true;
    widgets.setScreen(screen);
    shelve();
  }
}

// What the orrery is written in, which a canvas doesn't wait for. Without it,
// it is written in the PC's own.
void document.fonts?.load(FACE).then(() => {
  if (both({ orrery: (o) => o.tell({ face: true }) }) && briefed) redrawSoon();
}, () => undefined);

void boot().finally(() => {
  briefed = true;
  drawAgain();
});
