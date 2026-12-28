/**
 * The orrery's still picture (plan 28, F3): the dark, and the stars in it by
 * night; the year's wheel, the planets on theirs, the day's band of
 * twenty-four hours with the sun and the moon on it, and the plate he stands
 * before. Brass and the owner's accent on their mood's near-black, whatever
 * the theme: it is a night sky by day as well, and only its light is the
 * hour's.
 *
 * It says nothing of the owner: the time, the date and the sky are anyone's.
 */
import type { Accent } from "../../shared/settings";
import { days, phase, type Place } from "../../shared/sky";
import { mark } from "../study/marks";
import { TAU, clamp, css, disc, dither, line, lit, mix, moonFace, numbers, smooth, type Pen, type Rgb } from "../study/pen";
import {
  DAY, MARKS, SECONDS, SIGNS, SUN_AT, UP, WHEELS, WHEEL_NAMES, YEAR, crossings, earthOn, heightNow, heights, hourAt, hourNow, moonAt, on, roundSun, signAt, wheelsNow,
  type Dial, type Wheel,
} from "./dial";

export interface Plate {
  width: number;
  height: number;
  dpr: number;
  dial: Dial;
  /** Which way the earth is from the middle (`earthWay`). */
  way: number;
  /** `Date.now()`'s kind of time, and the place the weather is for. */
  ms: number;
  place: Place | null;
  accent: Accent;
  /** The mood's own near-black. */
  dark: Rgb;
  /** The owner writes the time with two twelves. */
  twelves: boolean;
}

export const BRASS: Rgb = [233, 193, 120];
const EMBER: Rgb = [232, 118, 62];

/** What of it is in the accent: its own light, and what is written or drawn
 * in it. */
export const DYES: Record<Accent, { deep: Rgb; pale: Rgb }> = {
  brand: { deep: [124, 92, 246], pale: [212, 202, 248] },
  abyssal: { deep: [52, 150, 194], pale: [196, 228, 240] },
  ember: { deep: [214, 112, 60], pale: [246, 220, 196] },
};

const BODIES: Record<Wheel, { colour: Rgb; r: number }> = {
  mercury: { colour: [196, 188, 204], r: 3 },
  venus: { colour: [250, 236, 206], r: 4.8 },
  earth: { colour: [112, 164, 226], r: 5.4 },
  mars: { colour: [234, 122, 84], r: 4.2 },
  jupiter: { colour: [232, 200, 154], r: 9 },
  saturn: { colour: [222, 196, 142], r: 7.4 },
};

/** Fixed: a sky whose stars changed places would not be a sky. */
const STARS = (() => {
  const next = numbers(20261);
  return Array.from({ length: 520 }, () => {
    const size = next();
    return { x: next(), y: next(), r: 0.35 + size ** 4 * 1.5, alpha: 0.14 + next() * 0.56, warm: next() < 0.16, bright: size > 0.975 };
  });
})();

/** Everything on the plate is drawn as on one of this size, and lines no
 * finer than a hair where it is smaller. */
const DRAWN_AT = 285;
const lineOf = (d: Dial): number => Math.max(0.62, d.r / DRAWN_AT);

const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"] as const;

const MONO = '"Space Mono", monospace';
/** What is written on it is written in this: to be there before it is drawn. */
export const FACE = `10px "Space Mono"`;

/** How the day is at a height of the sun: night, the two twilights, day. */
const dayness = (altitude: number): number => smooth(-4, 8, altitude);
const twilight = (altitude: number): number => Math.exp(-((altitude + 1) ** 2) / 34);
export const nightness = (altitude: number): number => 1 - smooth(-14, -3, altitude);

/** The light the plate lies in, from its middle out: where along its reach,
 * its colour, and how much of that. */
export function groundOf(accent: Accent, dark: Rgb, altitude: number): { reach: number; stops: readonly (readonly [number, Rgb])[] } {
  const glow = mix(DYES[accent].deep, mix(BRASS, [255, 236, 214], 0.3), 0.34 * dayness(altitude));
  return { reach: 2.9, stops: [[0, mix(dark, glow, 0.34)], [0.18, mix(dark, glow, 0.25)], [0.42, mix(dark, glow, 0.13)], [0.72, mix(dark, glow, 0.05)], [1, dark]] };
}
/** The day's band at an hour the sun is this high at. */
export const bandOf = (accent: Accent, dark: Rgb, altitude: number): Rgb =>
  mix(dark, mix(mix(DYES[accent].deep, BRASS, dayness(altitude)), EMBER, 0.75 * twilight(altitude)), 0.27 + 0.05 * twilight(altitude));
/** The sun's own, along the plate's edge where it stands: how much of it. */
export const sunGlow = (altitude: number): { colour: Rgb; alpha: number } => ({
  colour: mix(EMBER, BRASS, dayness(altitude)),
  alpha: 0.05 + 0.08 * dayness(altitude) + 0.22 * twilight(altitude),
});

/** Paint it on `pen`, over all of the page. */
export function bake(pen: CanvasRenderingContext2D, p: Plate): void {
  const { width, height, dpr, dial: d, dark, ms } = p;
  const day = heights(ms, p.place, 96);
  const hour = hourNow(ms);
  const altitude = heightNow(ms, p.place);
  const { deep, pale } = DYES[p.accent];
  const k = lineOf(d);
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen.globalAlpha = 1;
  pen.globalCompositeOperation = "source-over";
  pen.fillStyle = css(dark);
  pen.fillRect(0, 0, width, height);
  const { reach, stops } = groundOf(p.accent, dark, altitude);
  const ground = pen.createRadialGradient(d.x, d.y, 0, d.x, d.y, d.r * reach);
  for (const [at, colour] of stops) ground.addColorStop(at, css(colour));
  pen.fillStyle = ground;
  pen.fillRect(0, 0, width, height);
  const sunAngle = hourAt(hour);
  const warm = sunGlow(altitude);
  glow(pen, ...on(d, 1.25, sunAngle), d.r * 1.7, warm.colour, warm.alpha);

  stars(pen, p, nightness(altitude), pale);
  year(pen, p, k);
  wheels(pen, p, k, pale);
  band(pen, p, k, day, deep, pale);
  face(pen, d, k, deep);
  hand(pen, d, k, hour, day, altitude);
  moon(pen, d, k, ms, hour, altitude);
  dither(pen, width * dpr, height * dpr);
}

/** A round light, soft to its edge. */
function glow(pen: Pen, x: number, y: number, r: number, colour: Rgb, alpha: number): void {
  const g = pen.createRadialGradient(x, y, 0, x, y, r);
  for (const [at, share] of [[0, 1], [0.3, 0.5], [0.62, 0.14], [1, 0]] as const) g.addColorStop(at, css(colour, alpha * share));
  pen.fillStyle = g;
  pen.fillRect(x - r, y - r, 2 * r, 2 * r);
}

function ring(pen: Pen, d: Dial, r: number, style: string | CanvasGradient, wide: number): void {
  pen.beginPath();
  pen.arc(d.x, d.y, d.r * r, 0, TAU);
  pen.strokeStyle = style;
  pen.lineWidth = wide;
  pen.stroke();
}

/** `n` strokes all round, from `r0` to `r1`, but every `skip`th. */
function ticks(pen: Pen, d: Dial, r0: number, r1: number, n: number, style: string | CanvasGradient, wide: number, skip = 0): void {
  pen.beginPath();
  for (let i = 0; i < n; i++) {
    if (skip && i % skip === 0) continue;
    const a = (i / n) * TAU - Math.PI / 2;
    pen.moveTo(...on(d, r0, a));
    pen.lineTo(...on(d, r1, a));
  }
  pen.strokeStyle = style;
  pen.lineWidth = wide;
  pen.stroke();
}

/** Brass, as it shines from two sides. */
function brass(pen: Pen, d: Dial, alpha: number): CanvasGradient {
  const g = pen.createConicGradient(-Math.PI * 0.8, d.x, d.y);
  for (const [at, bright] of [[0, 1], [0.14, 0.42], [0.36, 0.3], [0.5, 0.82], [0.64, 0.34], [0.86, 0.42], [1, 1]] as const) {
    g.addColorStop(at, css(mix(lit(BRASS, 0.8), [255, 240, 206], bright * 0.7), alpha * (0.45 + 0.55 * bright)));
  }
  return g;
}

/** Written round the plate, the right way up wherever it is. */
function written(pen: Pen, d: Dial, words: string, r: number, angle: number, size: number, style: string): void {
  const [x, y] = on(d, r, angle);
  let turn = angle + Math.PI / 2;
  if (Math.cos(turn) < -0.01) turn += Math.PI;
  pen.save();
  pen.translate(x, y);
  pen.rotate(turn);
  pen.font = `${size.toFixed(1)}px ${MONO}`;
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillStyle = style;
  pen.fillText(words, 0, 0);
  pen.restore();
}

function stars(pen: Pen, p: Plate, night: number, pale: Rgb): void {
  if (night <= 0.01) return;
  const { dial: d, width, height } = p;
  // As many as a page has room for: a small picture of it has a few.
  for (const s of STARS.slice(0, Math.round((width * height) / 4000))) {
    const [x, y] = [s.x * width, s.y * height];
    if (Math.hypot(x - d.x, y - d.y) < d.r * 1.2) continue;
    const colour = s.warm ? BRASS : pale;
    disc(pen, x, y, s.r, css(colour, s.alpha * night));
    if (!s.bright) continue;
    glow(pen, x, y, 7, colour, 0.22 * night);
    line(pen, [x - 5, y], [x + 5, y], css(colour, 0.34 * night), 0.6);
    line(pen, [x, y - 5], [x, y + 5], css(colour, 0.34 * night), 0.6);
  }
}

/** The year on the outermost wheel: a stroke a day, the months' names, the
 * solstices and the equinoxes, and the earth's hand at today. */
function year(pen: Pen, p: Plate, k: number): void {
  const { dial: d, ms, way } = p;
  const now = new Date(ms);
  const y = now.getFullYear();
  const earth = wheelsNow(ms).earth;
  const at = (lon: number): number => roundSun(lon, earth, way);
  const { inner, outer } = YEAR;
  const high = outer - inner;
  ring(pen, d, inner, brass(pen, d, 0.34), k);
  ring(pen, d, outer, brass(pen, d, 0.24), k);
  ring(pen, d, outer + 0.022, css(BRASS, 0.08), k);
  const strokes: Record<"day" | "week" | "month", [number, number][]> = { day: [], week: [], month: [] };
  for (let month = 0; month < 12; month++) {
    const long = new Date(y, month + 1, 0).getDate();
    for (let day = 1; day <= long; day++) strokes[day === 1 ? "month" : day % 5 === 0 && day < 30 ? "week" : "day"].push([at(earthOn(y, month, day)), day]);
    written(pen, d, MONTHS[month]!, inner + high * 0.62, at(earthOn(y, month, 16)), 10.5 * k, css(BRASS, 0.44));
  }
  for (const [kind, share, alpha] of [["day", 0.16, 0.2], ["week", 0.3, 0.26], ["month", 1, 0.3]] as const) {
    pen.beginPath();
    for (const [a] of strokes[kind]) {
      pen.moveTo(...on(d, inner, a));
      pen.lineTo(...on(d, inner + high * share, a));
    }
    pen.strokeStyle = css(BRASS, alpha);
    pen.lineWidth = k;
    pen.stroke();
  }
  for (const [lon, name] of [[180, "EQUINOX"], [270, "SOLSTICE"], [0, "EQUINOX"], [90, "SOLSTICE"]] as const) {
    const a = at(lon);
    // Beyond today's number, where that is at it.
    const today = Math.cos(a - way) > 0.985;
    if (!today) disc(pen, ...on(d, outer + 0.05, a), 1.8 * k, css(BRASS, 0.6));
    written(pen, d, name, outer + (today ? 0.15 : 0.105), a, 8.5 * k, css(BRASS, today ? 0.6 : 0.4));
  }
  // The earth's hand, and today's number at its end.
  const [from, to] = [on(d, WHEELS.earth + 0.05, way), on(d, inner - 0.035, way)];
  const along = pen.createLinearGradient(...from, ...to);
  along.addColorStop(0, css(BRASS, 0));
  along.addColorStop(1, css(BRASS, 0.7));
  pen.beginPath();
  pen.moveTo(...from);
  pen.lineTo(...to);
  pen.strokeStyle = along;
  pen.lineWidth = 1.2 * k;
  pen.stroke();
  const [px, py] = on(d, inner, way);
  pen.save();
  pen.translate(px, py);
  pen.rotate(way + Math.PI / 2);
  pen.beginPath();
  pen.moveTo(0, -3 * k);
  pen.lineTo(4.6 * k, 10 * k);
  pen.lineTo(-4.6 * k, 10 * k);
  pen.closePath();
  pen.fillStyle = css(BRASS, 0.92);
  pen.fill();
  pen.restore();
  written(pen, d, String(now.getDate()), outer + 0.075, way, 15 * k, css(mix(BRASS, [255, 246, 224], 0.4), 0.9));
}

/** The planets on their wheels, each lit from the middle, with its way behind
 * it; the moon by the earth, and Saturn's rings. */
function wheels(pen: Pen, p: Plate, k: number, pale: Rgb): void {
  const { dial: d, ms, way } = p;
  const lon = wheelsNow(ms);
  for (const name of WHEEL_NAMES) {
    ring(pen, d, WHEELS[name], css(pale, 0.075), 0.9);
    ticks(pen, d, WHEELS[name] - 0.008, WHEELS[name] + 0.008, Math.round(48 * WHEELS[name]), css(pale, 0.1), 0.8);
  }
  for (const name of WHEEL_NAMES) {
    const a = roundSun(lon[name], lon.earth, way);
    const at = d.r * WHEELS[name];
    const { colour, r } = BODIES[name];
    const [x, y] = on(d, WHEELS[name], a);
    // Its way behind it: they go round against the clock.
    const trail = pen.createConicGradient(a, d.x, d.y);
    for (const [turn, alpha] of [[0, 0.62], [0.05, 0.26], [0.13, 0], [1, 0]] as const) trail.addColorStop(turn, css(colour, alpha));
    pen.beginPath();
    pen.arc(d.x, d.y, at, a, a + 0.13 * TAU);
    pen.strokeStyle = trail;
    pen.lineWidth = 1.5 * k;
    pen.stroke();
    glow(pen, x, y, r * k * 5.5, colour, 0.3);
    if (name === "saturn") rings(pen, x, y, r * k, colour, Math.PI);
    ball(pen, x, y, r * k, colour, a + Math.PI);
    if (name === "saturn") rings(pen, x, y, r * k, colour, 0);
    if (name === "jupiter") belts(pen, x, y, r * k);
    if (name !== "earth") continue;
    // Its moon, as far round it as it is in the sky; its orbit a hair.
    const turn = way + Math.PI - phase(days(ms)).at * TAU;
    const out = r * k * 2.7;
    pen.beginPath();
    pen.arc(x, y, out, 0, TAU);
    pen.strokeStyle = css(pale, 0.24);
    pen.lineWidth = 0.7;
    pen.stroke();
    disc(pen, x + out * Math.cos(turn), y + out * Math.sin(turn), 1.7 * k, "#efe9fb");
  }
}

/** A ball lit from `from`, an angle. */
function ball(pen: Pen, x: number, y: number, r: number, colour: Rgb, from: number): void {
  const [lx, ly] = [x + Math.cos(from) * r * 0.55, y + Math.sin(from) * r * 0.55];
  const g = pen.createRadialGradient(lx, ly, 0, lx, ly, r * 1.55);
  g.addColorStop(0, css(mix(colour, [255, 255, 255], 0.35)));
  g.addColorStop(0.45, css(colour));
  g.addColorStop(1, css(lit(colour, 0.2)));
  pen.beginPath();
  pen.arc(x, y, r, 0, TAU);
  pen.fillStyle = g;
  pen.fill();
}

/** Half of Saturn's rings, the far one or the near. */
function rings(pen: Pen, x: number, y: number, r: number, colour: Rgb, from: number): void {
  for (const [size, wide, alpha] of [[2.15, 0.34, 0.75], [1.65, 0.24, 0.55]] as const) {
    pen.beginPath();
    pen.ellipse(x, y, r * size, r * size * 0.32, -0.42, from, from + Math.PI);
    pen.strokeStyle = css(colour, alpha);
    pen.lineWidth = r * wide * 0.5;
    pen.stroke();
  }
}

function belts(pen: Pen, x: number, y: number, r: number): void {
  pen.save();
  pen.beginPath();
  pen.arc(x, y, r, 0, TAU);
  pen.clip();
  for (const [at, wide, alpha] of [[-0.32, 0.2, 0.34], [0.2, 0.26, 0.4], [0.6, 0.12, 0.24]] as const) {
    pen.beginPath();
    pen.ellipse(x, y + at * r, r * 1.1, r * wide * 0.6, 0, 0, TAU);
    pen.fillStyle = css([150, 92, 58], alpha);
    pen.fill();
  }
  pen.restore();
}

/** The day: brass while the sun is up there, the accent while it isn't, and
 * its two twilights between. */
function band(pen: Pen, p: Plate, k: number, day: readonly number[], deep: Rgb, pale: Rgb): void {
  const { dial: d, dark } = p;
  const { inner, outer } = DAY;
  const round = (r0: number, r1: number): void => {
    pen.beginPath();
    pen.arc(d.x, d.y, d.r * r1, 0, TAU);
    pen.arc(d.x, d.y, d.r * r0, 0, TAU, true);
  };
  const shade = pen.createConicGradient(hourAt(0), d.x, d.y);
  for (let i = 0; i <= day.length; i++) {
    shade.addColorStop(i / day.length, css(bandOf(p.accent, dark, day[i % day.length]!)));
  }
  round(inner, outer);
  pen.fillStyle = shade;
  pen.fill();
  // Hollowed towards the middle, as a plate that was turned is.
  const depth = pen.createRadialGradient(d.x, d.y, d.r * inner, d.x, d.y, d.r * outer);
  depth.addColorStop(0, "rgba(0,0,0,0.34)");
  depth.addColorStop(0.24, "rgba(0,0,0,0)");
  depth.addColorStop(0.8, "rgba(255,255,255,0.035)");
  depth.addColorStop(1, "rgba(255,255,255,0.09)");
  round(inner, outer);
  pen.fillStyle = depth;
  pen.fill();

  ring(pen, d, outer, brass(pen, d, 0.85), 1.6 * k);
  ring(pen, d, outer + 0.02, brass(pen, d, 0.28), k);
  ring(pen, d, inner, brass(pen, d, 0.6), 1.2 * k);
  ring(pen, d, inner - 0.022, css(deep, 0.3), k);
  ticks(pen, d, outer - 0.026, outer, 96, css(BRASS, 0.36), k, 4);
  ticks(pen, d, outer - 0.044, outer, 24, css(BRASS, 0.7), 1.2 * k);
  ticks(pen, d, inner, inner + 0.018, 144, css(pale, 0.2), 0.8 * k);
  // Where the sun comes up and goes down.
  for (const h of crossings(day)) {
    const a = hourAt(h);
    line(pen, on(d, inner, a), on(d, outer + 0.045, a), css(EMBER, 0.85), 1.4 * k);
    disc(pen, ...on(d, outer + 0.045, a), 2.2 * k, css(mix(EMBER, BRASS, 0.4)));
  }
  // His face's marks at the four corners of the day, and its hours.
  const middle = (inner + outer) / 2 - 0.004;
  for (let h = 0; h < 24; h++) {
    const a = hourAt(h);
    const up = day[h * 4]! > UP;
    if (h % 6 === 0) {
      const [x, y] = on(d, middle, a);
      mark(pen, [1, 3, 0, 2][h / 6]!, x, y, d.r * 0.072, a + Math.PI / 2, css(mix(up ? BRASS : pale, [255, 255, 255], 0.2), 0.95));
    } else {
      const words = String(p.twelves ? h % 12 : h);
      const large = h % 3 === 0;
      written(pen, d, words, middle, a, Math.max(8, d.r * (large ? 0.043 : 0.034)), css(up ? BRASS : pale, large ? 0.86 : 0.56));
    }
  }
}

/** The plate he stands on: the ring of his face's marks, and the star
 * engraved in it. */
function face(pen: Pen, d: Dial, k: number, deep: Rgb): void {
  ring(pen, d, MARKS + 0.05, css(deep, 0.2), k);
  ring(pen, d, MARKS - 0.05, css(deep, 0.2), k);
  for (let i = 0; i < SIGNS; i++) {
    const a = signAt(i);
    mark(pen, i, ...on(d, MARKS, a), d.r * 0.046, a + Math.PI / 2, css(deep, 0.42));
  }
  ring(pen, d, SECONDS, brass(pen, d, 0.34), k);
  ring(pen, d, SECONDS - 0.025, css(BRASS, 0.09), k);
  ticks(pen, d, SECONDS - 0.025, SECONDS, 60, css(BRASS, 0.24), k, 5);
  ticks(pen, d, SECONDS - 0.045, SECONDS, 12, css(BRASS, 0.42), 1.2 * k);
  pen.beginPath();
  for (const turn of [0, TAU / 24, TAU / 12]) {
    for (let i = 0; i <= 8; i++) {
      const to = on(d, SECONDS - 0.05, turn + (i * 3 * TAU) / 8);
      if (i) pen.lineTo(...to);
      else pen.moveTo(...to);
    }
  }
  pen.strokeStyle = css(deep, 0.2);
  pen.lineWidth = 0.9 * k;
  pen.stroke();
  glow(pen, d.x, d.y, d.r * 0.5, deep, 0.2);
}

/** How far from the middle anything of the Sun there goes. */
export const SUN_REACH = 0.24;

/** The Sun itself, where nobody stands in its place: `alpha` of it. */
export function drawSun(pen: Pen, d: Dial, alpha: number): void {
  if (!(alpha > 0.005)) return;
  const k = lineOf(d);
  pen.save();
  pen.globalAlpha = Math.min(1, alpha);
  glow(pen, d.x, d.y, d.r * SUN_REACH, BRASS, 0.5);
  pen.beginPath();
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * TAU;
    pen.moveTo(...on(d, 0.062, a));
    pen.lineTo(...on(d, i % 2 ? 0.082 : 0.104, a));
  }
  pen.strokeStyle = css(BRASS, 0.75);
  pen.lineWidth = 1.2 * k;
  pen.stroke();
  ball(pen, d.x, d.y, d.r * 0.05, BRASS, -Math.PI * 0.7);
  pen.restore();
}

/** The hour's hand, and the sun at its end: dark, with a bright edge, while
 * it is down. */
function hand(pen: Pen, d: Dial, k: number, hour: number, day: readonly number[], altitude: number): void {
  const a = hourAt(hour);
  const [from, to] = [on(d, SECONDS, a), on(d, DAY.outer + 0.03, a)];
  const g = pen.createLinearGradient(...from, ...to);
  g.addColorStop(0, css(BRASS, 0));
  g.addColorStop(0.5, css(BRASS, 0.8));
  g.addColorStop(1, css(mix(BRASS, [255, 246, 224], 0.5)));
  pen.beginPath();
  pen.moveTo(...from);
  pen.lineTo(...to);
  pen.strokeStyle = g;
  pen.lineWidth = 2 * k;
  pen.stroke();
  const up = day.length > 0 && altitude > UP;
  const [x, y] = on(d, SUN_AT, a);
  const r = 9.4 * k;
  glow(pen, x, y, r * (up ? 7.5 : 4), up ? mix(BRASS, EMBER, twilight(altitude) * 0.6) : EMBER, up ? 0.55 : 0.2);
  pen.beginPath();
  for (let i = 0; i < 16; i++) {
    const t = (i / 16) * TAU + a;
    const long = i % 2 ? 1.5 : 1.82;
    pen.moveTo(x + Math.cos(t) * r * 1.28, y + Math.sin(t) * r * 1.28);
    pen.lineTo(x + Math.cos(t) * r * long, y + Math.sin(t) * r * long);
  }
  pen.strokeStyle = css(BRASS, up ? 0.95 : 0.5);
  pen.lineWidth = 1.3 * k;
  pen.stroke();
  if (up) ball(pen, x, y, r, [255, 214, 138], -Math.PI * 0.7);
  else disc(pen, x, y, r, css(lit(BRASS, 0.09)));
  pen.beginPath();
  pen.arc(x, y, r, 0, TAU);
  pen.strokeStyle = css(mix(BRASS, [255, 246, 224], up ? 0.5 : 0), up ? 1 : 0.8);
  pen.lineWidth = 1.3 * k;
  pen.stroke();
}

/** The moon, as lit as it is; further out where it stands by the sun, which
 * it would be over. */
function moon(pen: Pen, d: Dial, k: number, ms: number, hour: number, altitude: number): void {
  const { at, lit: share } = phase(days(ms));
  const { angle, lit: turn } = moonAt(hour, at);
  const apart = Math.min(at, 1 - at) * 360;
  const r = 15 * k;
  const [x, y] = on(d, SUN_AT + 0.02 + 0.14 * (1 - smooth(6, 16, apart)), angle);
  glow(pen, x, y, r * 4.4, [226, 218, 250], 0.4 * share * (0.45 + 0.55 * nightness(altitude)));
  moonFace(pen, x, y, r, share, turn, "#1a1626");
  pen.beginPath();
  pen.arc(x, y, r + 3 * k, 0, TAU);
  pen.strokeStyle = css([214, 204, 246], clamp(0.32));
  pen.lineWidth = 0.9 * k;
  pen.stroke();
}
