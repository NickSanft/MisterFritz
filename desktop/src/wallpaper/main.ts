/**
 * The study scene (plan 14, PR 12): one of these pages per monitor, drawn
 * behind the desktop's icons (the shell's wallpaper.rs puts it there). It
 * paints the owner's mood as a slow radial light, with the parchment grain
 * while the owner's switch has it (grain.ts), and over that, on the monitor
 * Fritz stands on, the study circle around him (circle.ts), its threads lit
 * while the brain's widgets are fresh (feed.ts); and where he is going to a
 * card, a summoning ring (portal.ts). All of it inside the paced loop, never
 * with requestAnimationFrame or CSS animation (scripts/check-paced.mjs), and
 * it takes no input (scripts/check-no-input.mjs): the icons above it get
 * every click.
 *
 * It stops while the display is off and while the shell says its monitor
 * is covered (a fullscreen app, a window over all of its work area, the
 * lock screen), and rests as one still frame at motion's functional level.
 * It rests as well while he is to go easy on the PC (avatar/easy.ts: energy
 * saver on, or nobody there), but for a ring and the circle's way after him.
 * While the circle eases after Fritz, or the summoning ring flares, the loop
 * runs faster, and slows again once it has; the circle's fades keep the
 * scene's own rate. Drawing the whole monitor is what costs, so the light is
 * drawn again only every few seconds (repaint.ts), and the circle and the
 * ring each on a small canvas of its own over it (overlay.ts).
 */
import "../divora/tokens.css";
import "../shared/inks.css";
import "../divora/fonts.css";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { Adrift } from "../avatar/adrift";
import { EASY_EVENT, fetchEasy, parseEasy } from "../avatar/easy";
import { PacedLoop } from "../avatar/PacedLoop";
import { POWER_EVENT, afterAsking, fetchDisplayOn, parseDisplay } from "../avatar/run";
import { watchTheme } from "../divora/theme";
import { HOTKEYS_BOUND_CMD, HOTKEYS_BOUND_EVENT, promptKeyOf } from "../shared/keys";
import { COMPANION_STATUS_EVENT, parseCompanionStatus } from "../shared/link";
import { GET_SETTINGS_CMD, SETTINGS_EVENT, textScale } from "../shared/settings";
import { glowAt, paint, rampOf, type Ramp } from "./backdrop";
import { NODES, circleReach, drawCircle, inkOf, makeGlyphs, nodeAngles, nodeArc, nodesShown, radiusFor, type Ink } from "./circle";
import { Freshness, GONE_EVENT, NOW_CMD, SEEN_EVENT, STATUS_CMD, delayOf, parseGone, parseSeen } from "./feed";
import { FRITZ_CMD, FRITZ_EVENT, Follow, parsePlace } from "./follow";
import { TILE, grainOf, noiseTile, type Grain } from "./grain";
import { Overlay } from "./overlay";
import { PORTAL_EVENT, Portal, RING_REACH, SPOTLIGHT_EVENT, drawPortal, parsePortal } from "./portal";
import { Repaint } from "./repaint";
import { COVERED_CMD, COVERED_EVENT, SCENE_FPS, SceneRun } from "./scene";
import { SCREEN_CMD, SCREEN_EVENT, parseScreen } from "./screen";
import { WIDGETS, savedLayout, type WidgetName } from "./widgets/layout";
import { SIZES_CMD, sizesArgs } from "./widgets/measure";
import { mountWidgets } from "./widgets/mount";
import { CLOCK_FORMAT_CMD, parseClockFormat, untilNextMinute } from "./widgets/text";

/** Frames a second while the circle is on its way after him, or the ring
 * flares. */
const MOVING_FPS = 30;
/** Seconds of scene time for one turn of the ring, and for a spark to run
 * its thread. */
const SPIN_S = 900;
const SPARK_S = 7;
/** The least time between two frames drawn out of turn in a still scene
 * (his place, as he is dragged, comes as often as the mouse moves). */
const SOON_MS = 33;
/** How long he must have stayed put before a covered page puts its circle
 * round him: he can be dragged about on a maximised window, and nobody
 * sees the scene behind it. */
const SETTLED_MS = 300;

const canvas = document.getElementById("backdrop") as HTMLCanvasElement;
const ctx = canvas.getContext("2d", { alpha: false });
/** The circle's and the ring's own small canvases, over the backdrop's. */
const circleCanvas = document.getElementById("circle") as HTMLCanvasElement;
const ringCanvas = document.getElementById("ring") as HTMLCanvasElement;
const circle = new Overlay(circleCanvas, circleCanvas.getContext("2d"));
const flare = new Overlay(ringCanvas, ringCanvas.getContext("2d"));

let ramp: Ramp | null = null;
let ink: Ink | null = null;
let grain: Grain | null = null;
let grainOn = false;
let pattern: CanvasPattern | null = null;
let size = { width: 0, height: 0 };
let dpr = 1;
/** Frames, and how many of them drew the backdrop, for the live checks. */
let frames = 0;
let backdrops = 0;
let shown = false;
/** A GPU reset has the backdrop's context: nothing drawn shows until it is
 * restored. */
let lost = false;
let covered = false;
let displayOn = true;
/** He is to go easy on the PC. */
let easy = false;
let online = false;
/** Ten seconds without his brain: the cards say so then, not at once, so a
 * link that drops and mends in a moment changes none of them (the threads
 * go dark at once). */
const adrift = new Adrift(performance.now());
/** The scene was covered, uncovered, or out of sight (the display off):
 * its next frame puts the circle where it now is, rather than fading from
 * what it was, so a cover's coming or going never blinks it. */
let snapNext = false;
const glyphs = makeGlyphs();
const follow = new Follow();
const portal = new Portal();
const repaint = new Repaint();
const fresh = new Freshness();
// On the primary monitor, the cards' sizes go to Settings › Layout, and
// the circle's nodes keep clear of the cards as they come and move.
const widgets = mountWidgets(document.getElementById("widgets") as HTMLElement, (sizes, rects, on) =>
  invoke(SIZES_CMD, sizesArgs(sizes, rects, on)), () => redrawSoon());

/** What isn't left halfway when the scene is to rest. */
const stirring = (): boolean => follow.moving || portal.ring(performance.now()) !== null;
const loop = new PacedLoop((dt) => run.tick(dt), SCENE_FPS);
const run = new SceneRun((t, dt) => {
  if (!ctx || !ramp || size.width <= 0 || lost) return;
  const looping = run.now === "loop";
  follow.step(dt, !looping || snapNext);
  snapNext = false;
  // Where he is going: only while the loop runs, never in a kept frame.
  const ring = looping ? portal.ring(performance.now()) : null;
  const again = repaint.next(t, dt, follow.travelling);
  if (again.backdrop) drawBackdrop(ctx, ramp, t);
  if (again.circle) {
    if (ink && follow.presence > 0) drawStudyCircle(ink, t, looping);
    else circle.clear();
  }
  if (ink && ring) {
    const k = ink;
    flare.draw(ring.x, ring.y, ring.open + RING_REACH, dpr, (c) => drawPortal(c, ring, k));
  } else {
    flare.clear();
  }
  loop.setFps(follow.travelling || ring ? MOVING_FPS : SCENE_FPS);
  // Hidden until it has a frame in the owner's mood (wallpaper.html), and
  // again while a GPU reset has left it blank.
  if (!shown) {
    canvas.style.visibility = "visible";
    shown = true;
  }
  frames += 1;
  if (!looping) watchStale();
}, loop, stirring);

/** The light over the whole page as it is at scene time `t`, and the grain
 * over it. */
function drawBackdrop(c: CanvasRenderingContext2D, colours: Ramp, t: number): void {
  backdrops += 1;
  c.save();
  paint(c, size.width, size.height, colours, glowAt(t));
  if (grainOn && grain && pattern) {
    c.globalCompositeOperation = grain.blend;
    c.globalAlpha = grain.opacity;
    c.fillStyle = pattern;
    c.fillRect(0, 0, size.width, size.height);
  }
  c.restore();
}

/** The circle where it is round Fritz, at scene time `t`, on its canvas. */
function drawStudyCircle(k: Ink, t: number, looping: boolean): void {
  const { x, y, presence } = follow;
  const r = radiusFor(follow.size);
  const shown = nodesShown((n) => fresh.known(n));
  const arc = nodeArc(x, y, r, size.width, size.height, widgets.boxes(), shown.length)
    ?? [-Math.PI, Math.PI];
  const angles = nodeAngles(shown.length, arc);
  const now = performance.now();
  circle.draw(x, y, circleReach(r), dpr, (c) => drawCircle(c, {
    x,
    y,
    r,
    presence,
    spin: (t / SPIN_S) * Math.PI * 2,
    // None while it runs for a ring alone: they would come and go with it.
    spark: looping && !easy ? t / SPARK_S : null,
    nodes: shown.map((name, i) => ({ name, angle: angles[i]!, lit: fresh.lit(name, now, online) })),
  }, k, glyphs));
}

/** Draw a still scene again soon: at most once per SOON_MS however often
 * it is asked. A running loop draws it at its next frame anyway, and a
 * covered page the frame it keeps, or a thread or a card would be seen as
 * it was, for a moment, when the cover goes. */
let soon: ReturnType<typeof setTimeout> | null = null;
function redrawSoon(): void {
  if (covered) {
    keepSoon();
    return;
  }
  if (run.now === "loop" || soon !== null) return;
  soon = setTimeout(() => {
    soon = null;
    run.redraw();
  }, SOON_MS);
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
 * no event says. */
let staleTimer: ReturnType<typeof setTimeout> | null = null;
function watchStale(): void {
  if (staleTimer !== null) clearTimeout(staleTimer);
  staleTimer = null;
  const left = fresh.untilStale(performance.now());
  if (left !== null) staleTimer = setTimeout(redrawSoon, delayOf(left + 50));
}

// For the live checks, as the avatar's page has its own: what the scene is
// doing. Read-only.
(window as unknown as Record<string, unknown>).__fritzScene = () => ({
  drawing: run.now,
  running: loop.running,
  rate: loop.rate,
  time: run.time,
  frames,
  backdrops,
  covered,
  displayOn,
  easy,
  online,
  away: adrift.at(performance.now()),
  width: canvas.width,
  height: canvas.height,
  small: { circle: circle.side, ring: flare.side },
  circle: { x: follow.x, y: follow.y, size: follow.size, presence: follow.presence },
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

/** A widget heard `ageMs` ago, at the page's `now`. */
function heard(name: string, payload: unknown, ageMs: number, now: number): void {
  if (!isWidget(name)) return;
  widgets.hear(name, payload, now - ageMs);
  if (name === "clock") tickClock();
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
  repaint.reset();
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
  for (const [small, on] of [[circleCanvas, circle], [ringCanvas, flare]] as const) {
    small.addEventListener("contextlost", () => on.setLost(true));
    small.addEventListener("contextrestored", () => {
      on.setLost(false);
      drawAgain();
    });
  }

  await watchTheme(document.documentElement, (t, motion) => {
    const style = getComputedStyle(document.documentElement);
    ramp = rampOf(style, t.theme === "light");
    ink = inkOf(style);
    grain = grainOf(style);
    grainOn = t.grain;
    repaint.reset();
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
      repaint.reset();
    }
    displayOn = on;
    run.setDisplay(on);
  });
  const heardDisplay = displayEvents;
  displayOn = afterAsking(await fetchDisplayOn(), heardDisplay, displayEvents, displayOn);
  run.setDisplay(displayOn);

  // Whether he is to go easy on the PC.
  let easyEvents = 0;
  const goEasy = (on: boolean): void => {
    easy = on;
    run.setEasy(on);
  };
  await listen<unknown>(EASY_EVENT, (e) => {
    const on = parseEasy(e.payload);
    if (on === null) return;
    easyEvents += 1;
    goEasy(on);
  });
  const heardEasy = easyEvents;
  goEasy(afterAsking(await fetchEasy(), heardEasy, easyEvents, easy));

  // This window's own word: a plain listen would hear every study scene's.
  const me = getCurrentWebviewWindow();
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
    if (covered) {
      keepSoon();
      return;
    }
    const now = run.placed();
    // The loop takes it from its next frame, faster while it catches
    // up, or a still scene is drawn again soon.
    if (now === "loop") loop.setFps(MOVING_FPS);
    else if (now === "still") redrawSoon();
  });
  const place = await asked(FRITZ_CMD, () => placeEvents, parsePlace);
  if (place !== undefined) {
    follow.set(place);
    drawAgain();
  }
  // Where he is going, to a card this page draws.
  await me.listen<unknown>(PORTAL_EVENT, (e) => {
    const at = parsePortal(e.payload);
    if (at === undefined || !run.lively) return;
    portal.flare(at, performance.now());
    run.stir();
    loop.setFps(MOVING_FPS);
  });
  // A card rung, by the tour (plan 20, T4) or as he has put something on it
  // (plan 22, R28): the same ring, round it.
  await me.listen<unknown>(SPOTLIGHT_EVENT, (e) => {
    const at = parsePortal(e.payload);
    if (at === undefined || !run.lively) return;
    portal.flare(at, performance.now());
    run.stir();
    loop.setFps(MOVING_FPS);
  });

  // The brain's link, and its widgets as they come.
  let linkEvents = 0;
  await listen<unknown>(COMPANION_STATUS_EVENT, (e) => {
    const s = parseCompanionStatus(e.payload);
    if (!s) return;
    linkEvents += 1;
    online = s.link === "online";
    adrift.heard(online, performance.now());
    refreshLit();
    redrawSoon();
  });
  const link = await asked(STATUS_CMD, () => linkEvents, (v) => parseCompanionStatus(v) ?? undefined);
  if (link) {
    online = link.link === "online";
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
    }
    refreshLit();
    redrawSoon();
  });
  await me.listen<unknown>(SEEN_EVENT, (e) => {
    const s = parseSeen(e.payload);
    if (!s) return;
    const now = performance.now();
    fresh.hear(s, now);
    heard(s.name, s.payload, s.ageMs, now);
    refreshLit();
    redrawSoon();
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
  // as the scene starts; the widgets' places (settings.widgetLayout); and
  // this monitor: they are drawn on the primary one only.
  const format = await asked(CLOCK_FORMAT_CMD, () => 0, parseClockFormat);
  if (format !== undefined) widgets.setFormat(format);
  let settingsEvents = 0;
  await listen<unknown>(SETTINGS_EVENT, (e) => {
    settingsEvents += 1;
    widgets.setSaved(savedLayout(e.payload));
  });
  const settings = await asked(GET_SETTINGS_CMD, () => settingsEvents, (v) => (v === undefined ? undefined : v));
  if (settings !== undefined) widgets.setSaved(savedLayout(settings));
  let screenEvents = 0;
  await me.listen<unknown>(SCREEN_EVENT, (e) => {
    const s = parseScreen(e.payload);
    if (s === undefined) return;
    screenEvents += 1;
    widgets.setScreen(s);
  });
  const screen = await asked(SCREEN_CMD, () => screenEvents, parseScreen);
  if (screen !== undefined) widgets.setScreen(screen);
  drawAgain();
}

void boot();
