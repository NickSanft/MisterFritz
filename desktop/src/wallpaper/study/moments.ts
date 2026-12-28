/**
 * What is outside the study's window on a few days of the year (plan 28, F6):
 * the elm's leaves, which turn with the seasons, and three things that pass,
 * each in some seconds and seen by whoever happens to look. A shooting star on
 * the three best nights for them, a fox over the hill once a winter when it
 * snows, and, on a night with no moon, something very large.
 *
 * All of it goes by the sky (sky.ts), so there is no table of dates to run
 * out, and no holiday by name. At most one passes in a day, and none for two
 * days after. Nothing says that one did or will: no sound, no mark, no word
 * of his.
 */
import { days, moon, sun, type Sky } from "../../shared/sky";
import type { Hour, Weather } from "./hour";
import type { Part } from "./life";
import { TAU, clamp, css, disc, mix, numbers, smooth, type Pen, type Point, type Rgb } from "./pen";
import { throughLights } from "./tracery";
import { hill } from "./view";

const DAY_MS = 864e5;
const R = Math.PI / 180;

export type Season = "spring" | "summer" | "autumn" | "winter";
const SEASONS: readonly Season[] = ["spring", "summer", "autumn", "winter"];

/** From one solstice or equinox to the next, by the sun; on the south half of
 * the earth, the other half of the year. */
export const seasonAt = (ms: number, south: boolean): Season => SEASONS[(Math.floor(sun(days(ms)) / 90) + (south ? 2 : 0)) % 4]!;

export const MOMENTS = ["star", "fox", "visitor"] as const;
export type Moment = (typeof MOMENTS)[number];

/** How long each takes, and between two steps of it (s, ms). */
export const LASTS: Record<Moment, number> = { star: 0.9, fox: 13, visitor: 15 };
export const STEP: Record<Moment, number> = { star: 33, fox: 90, visitor: 50 };

export const PASSES: Record<Moment, Part> = {
  star: { x: 1200, y: 418, width: 316, height: 190 },
  fox: { x: 1044, y: 690, width: 470, height: 90 },
  visitor: { x: 982, y: 412, width: 536, height: 422 },
};

/** Where the sun is, along the ecliptic as it lay in 2000, at the height of
 * the year's three great showers (the International Meteor Organization's):
 * January's Quadrantids, August's Perseids, December's Geminids. The first
 * two are the north's. */
const SHOWERS: readonly { at: number; south: boolean }[] = [{ at: 283.15, south: false }, { at: 140.05, south: false }, { at: 262.2, south: true }];
/** The equinox's own way since then, in degrees a day. */
const DRIFT = 1.397 / 36525;

/** Between two places on a circle of `whole`, the short way. */
const apart = (a: number, b: number, whole: number): number => Math.abs(((((a - b) % whole) + whole * 1.5) % whole) - whole / 2);

/** The night of one of them: within half a day of its height, or as near. */
export function showers(ms: number, south: boolean): boolean {
  const d = days(ms);
  const at = sun(d) - DRIFT * d;
  return SHOWERS.some((s) => (s.south || !south) && apart(at, s.at, 360) < 0.5);
}

/** The night of a new moon: within half a day of it. */
export function moonless(ms: number): boolean {
  const d = days(ms);
  // She gains twelve degrees a day on the sun.
  return apart(moon(d).lon, sun(d), 360) < 6.1;
}

/** What the page remembers of them: the day one last passed, counted by the
 * PC's own clock, and the winter in which the fox came. */
export interface Kept {
  day: number | null;
  winter: number | null;
}
export const NONE_YET: Kept = { day: null, winter: null };

const dayOf = (ms: number): number => Math.floor((ms - new Date(ms).getTimezoneOffset() * 60_000) / DAY_MS);
/** Which winter it is or was last, by the year it began in. */
const winterOf = (ms: number, south: boolean): number => new Date(ms - (south ? 0 : 182) * DAY_MS).getFullYear();

/** How many days none passes, after one has. */
const AFTER = 2;

export interface Outside {
  ms: number;
  sky: Sky;
  weather: Weather;
  south: boolean;
}

/** What may pass now, by the sky and what has. */
export function passing({ ms, sky, weather, south }: Outside, kept: Kept, may: (name: Moment) => boolean): Moment | null {
  const since = kept.day === null ? null : dayOf(ms) - kept.day;
  // A day still to come is a clock that was wrong.
  if (since !== null && since >= 0 && since <= AFTER) return null;
  const dark = sky.sun.altitude < -12;
  if (may("star") && dark && weather === "fair" && showers(ms, south) && (sky.moon.altitude < 0 || sky.moon.lit < 0.4)) return "star";
  if (may("fox") && weather === "snow" && kept.winter !== winterOf(ms, south)) return "fox";
  // Nor does he keep a shooting star from being seen, that night or while
  // none passes after him. A shower's height is some 23.6 hours long at the
  // shortest: by half days, it can't fall between two of them.
  const soon = [0, 0.5, 1, 1.5, 2, 2.5, 3].some((n) => showers(ms + n * DAY_MS, south));
  return may("visitor") && dark && moonless(ms) && !soon ? "visitor" : null;
}

/** It has begun to pass: it did, whatever comes in its way. */
export const passed = (name: Moment, { ms, south }: Pick<Outside, "ms" | "south">, kept: Kept): Kept => ({
  day: dayOf(ms),
  winter: name === "fox" ? winterOf(ms, south) : kept.winter,
});

const KEPT = "fritz.moments";
const whole = (v: unknown): number | null => (Number.isInteger(v) ? (v as number) : null);

/** Kept by the page itself, on this PC: two numbers. */
export function recall(): Kept {
  try {
    const v = JSON.parse(localStorage.getItem(KEPT) ?? "{}") as Partial<Kept> | null;
    return { day: whole(v?.day), winter: whole(v?.winter) };
  } catch {
    return NONE_YET;
  }
}
export function remember(kept: Kept): void {
  try {
    localStorage.setItem(KEPT, JSON.stringify(kept));
  } catch {
    // Another may come the sooner.
  }
}

/** Draw one of them, `t` seconds after it began, in the sheet's units, on a
 * clear pen. `seed`: the same all night. */
export function drawMoment(name: Moment, pen: Pen, h: Hour, t: number, seed: number): void {
  pen.save();
  throughLights(pen);
  if (name === "star") star(pen, h, t, seed);
  else if (name === "fox") fox(pen, h, t);
  else visitor(pen, h, t);
  pen.restore();
}

/** A stroke of light, down to the left. */
function star(pen: Pen, h: Hour, t: number, seed: number): void {
  const next = numbers(1 + (seed % 9973));
  next();
  const from: Point = [1400 + next() * 90, 432 + next() * 40];
  const turn = (150 + next() * 12) * R;
  const [ux, uy] = [Math.cos(turn), Math.sin(turn)];
  const k = clamp(t / LASTS.star);
  const long = 70 * smooth(0, 0.35, k) * (1 - 0.6 * smooth(0.6, 1, k));
  const [x, y] = [from[0] + ux * 190 * k, from[1] + uy * 190 * k];
  const bright = h.night * smooth(0, 0.12, k) * (1 - smooth(0.7, 1, k));
  const tail = pen.createLinearGradient(x - ux * long, y - uy * long, x, y);
  tail.addColorStop(0, css([214, 206, 255], 0));
  tail.addColorStop(1, css([255, 250, 240], 0.95 * bright));
  pen.beginPath();
  pen.moveTo(x - ux * long, y - uy * long);
  pen.lineTo(x, y);
  pen.lineCap = "round";
  pen.lineWidth = 1.7;
  pen.strokeStyle = tail;
  pen.stroke();
  disc(pen, x, y, 1.5, css([255, 252, 244], bright));
}

/** It comes from the right, stops to look at the window, and goes on. */
const TROT = { from: 1540, stop: 1326, to: 1010, at: 4.2, looks: 2.6 } as const;
function fox(pen: Pen, h: Hour, t: number): void {
  const { from, stop, to, at, looks } = TROT;
  const left = LASTS.fox - at - looks;
  const goes = t < at ? from + (stop - from) * stopping(t / at) : t < at + looks ? stop : to + (stop - to) * stopping(clamp((LASTS.fox - t) / left));
  const still = t >= at && t < at + looks;
  const colour = mix([52, 34, 44], [168, 96, 58], h.day);
  const dark = mix([26, 18, 30], [70, 44, 40], h.day);
  const white = mix([120, 112, 156], [244, 238, 240], h.day);
  // Its prints, behind it, until the snow has them.
  pen.fillStyle = css(mix([44, 38, 74], [140, 132, 172], h.day), 0.75);
  for (let x: number = from; x > goes + 8; x -= 9) pen.fillRect(x, hill(x) + 3 + (Math.round(x / 9) % 2) * 2, 2.6, 1.3);
  const step = still ? 0 : goes * 0.32;
  const y = hill(goes) - (still ? 0 : Math.abs(Math.sin(step)) * 0.9);
  pen.save();
  pen.translate(goes, y);
  pen.lineCap = "round";
  pen.lineJoin = "round";
  // Legs, by twos.
  pen.strokeStyle = css(dark);
  pen.lineWidth = 1.9;
  pen.beginPath();
  for (const [x, phase] of [[-6.5, 0], [-5, Math.PI], [7, Math.PI], [8.5, 0]] as const) {
    const swing = still ? 0 : Math.sin(step + phase) * 3.4;
    pen.moveTo(x, -7);
    pen.lineTo(x + swing, 2);
  }
  pen.stroke();
  // Brush, body, neck and head.
  pen.fillStyle = css(colour);
  pen.beginPath();
  pen.moveTo(8, -11);
  pen.bezierCurveTo(14, -14, 20, -11, 27, -5);
  pen.bezierCurveTo(20, -4, 13, -5, 8, -7);
  pen.closePath();
  pen.fill();
  pen.beginPath();
  pen.ellipse(1, -9, 10.5, 4, 0, 0, TAU);
  pen.fill();
  disc(pen, 26, -5.4, 1.7, css(white));
  const [hx, hy] = still ? [-10, -17] : [-13, -13.5];
  pen.fillStyle = css(colour);
  pen.beginPath();
  pen.moveTo(-3, -12);
  pen.lineTo(hx, hy - 1);
  pen.lineTo(hx + 1, hy + 4);
  pen.lineTo(-6, -6);
  pen.closePath();
  pen.fill();
  pen.beginPath();
  if (still) {
    // Its face, to the window.
    pen.moveTo(hx - 4.4, hy - 6.5);
    pen.lineTo(hx - 1.4, hy - 3.2);
    pen.lineTo(hx + 1.4, hy - 3.2);
    pen.lineTo(hx + 4.4, hy - 6.5);
    pen.lineTo(hx + 4, hy);
    pen.lineTo(hx, hy + 4.6);
    pen.lineTo(hx - 4, hy);
  } else {
    pen.moveTo(hx + 3.4, hy - 3.4);
    pen.lineTo(hx + 2, hy - 7);
    pen.lineTo(hx, hy - 3.4);
    pen.lineTo(hx - 7.5, hy + 1.6);
    pen.lineTo(hx + 1, hy + 3.4);
    pen.lineTo(hx + 4, hy + 1);
  }
  pen.closePath();
  pen.fill();
  if (still && t > at + 0.5 && t < at + looks - 0.4) {
    const eyes = css([255, 226, 150], 0.5 + 0.5 * h.night);
    disc(pen, hx - 1.7, hy - 0.4, 0.8, eyes);
    disc(pen, hx + 1.7, hy - 0.4, 0.8, eyes);
  }
  pen.restore();
}
/** How far along a way it stops at the end of. */
const stopping = (k: number): number => (k - k ** 5 / 5) / 0.8;

/** Longer than the window is wide, and it doesn't hurry. */
const LONG = 1240;
/** Up from 0 at once, as a circle's edge goes, to 1. */
const round = (k: number): number => Math.sqrt(1 - (1 - clamp(k)) ** 2);
function visitor(pen: Pen, h: Hour, t: number): void {
  const { x, width } = PASSES.visitor;
  // Its front, from beyond one side until its end is beyond the other.
  const front = x - 30 + (width + LONG + 60) * clamp(t / LASTS.visitor);
  const dark = mix([8, 6, 16], h.colours.up, 0.16);
  // How far along it is, 0 at the front: its back, and beneath.
  const sway = (k: number): number => 618 + 30 * k + Math.sin(k * 7 + t * 0.55) * 13;
  const back = (k: number): number => sway(k) - round(k / 0.34) * (1 - smooth(0.4, 1, k)) * (158 + 5 * Math.sin(k * 31)) - 3;
  const under = (k: number): number => sway(k) + round(k / 0.2) * (1 - smooth(0.34, 0.96, k)) * 96 + 3;
  const STEPS = 90;
  // Closest together at its front, which is round.
  const edge = (of: (k: number) => number, from: number, to: number): void => {
    for (let i = 0; i <= STEPS; i++) {
      const k = (from + ((to - from) * i) / STEPS) ** 2;
      pen.lineTo(front - k * LONG, of(k));
    }
  };
  pen.fillStyle = css(dark, 0.97);
  // What it trails, each from thick to nothing.
  for (let i = 0; i < 11; i++) {
    const k = 0.1 + i * 0.058;
    const long = 128 + 52 * Math.sin(i * 2.3);
    const drag = 64 + 30 * Math.sin(i * 1.7);
    const curl = Math.sin(t * 0.8 + i * 1.3) * 26;
    const [ax, ay] = [front - k * LONG, under(k) - 16];
    const at = (s: number): Point => [ax - drag * s * s + curl * Math.sin(s * 2.6), ay + long * s * (1 - 0.16 * s)];
    const sides: Point[] = [];
    for (let j = 0; j <= 12; j++) {
      const [px, py] = at(j / 12);
      const half = 11 * (1 - j / 12) ** 1.3 + 0.5;
      sides.splice(j, 0, [px - half, py], [px + half, py]);
    }
    pen.beginPath();
    for (const [px, py] of sides) pen.lineTo(px, py);
    pen.closePath();
    pen.fill();
  }
  pen.beginPath();
  edge(back, 0, 1);
  edge(under, 1, 0);
  pen.closePath();
  pen.fill();
  // The sky along its back.
  pen.beginPath();
  edge(back, 0, 0.97);
  pen.lineWidth = 1.4;
  pen.strokeStyle = css(h.colours.shine, 0.34);
  pen.stroke();
  // And it looks in, once, as the eye goes by.
  const open = smooth(3.4, 4.8, t) * (1 - smooth(6.4, 7.4, t));
  if (open <= 0.02) return;
  const [ex, ey] = [front - 0.13 * LONG, sway(0.13) - 22];
  const glow = pen.createRadialGradient(ex, ey, 0, ex, ey, 70);
  glow.addColorStop(0, css([150, 120, 255], 0.3 * open));
  glow.addColorStop(1, css([150, 120, 255], 0));
  pen.fillStyle = glow;
  pen.fillRect(ex - 70, ey - 70, 140, 140);
  pen.beginPath();
  pen.moveTo(ex - 25, ey);
  pen.quadraticCurveTo(ex, ey - 19 * open, ex + 25, ey);
  pen.quadraticCurveTo(ex, ey + 19 * open, ex - 25, ey);
  pen.fillStyle = css([190, 170, 255], 0.88);
  pen.fill();
  pen.beginPath();
  pen.ellipse(ex + 4, ey, 2.8, Math.max(0.1, 8.6 * open), 0, 0, TAU);
  pen.fillStyle = css(dark);
  pen.fill();
}
