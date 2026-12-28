/**
 * How the orrery (plan 28, F3) is laid out. He stands where the Sun would, and
 * two things are round him, each as it is now:
 *
 * - the day, as a dial of twenty-four hours: noon over his head, midnight at
 *   his feet, the hours going round as a clock's do, with the sun at the hour
 *   it is and the moon as far behind it as it is in the sky;
 * - the planets on their wheels, as they stand round the Sun now, seen from
 *   over its north, so that all go round against the clock; and the year on
 *   the outermost, where the earth's hand points at today.
 *
 * Angles are the canvas's: from the right, clockwise, in radians. Everything
 * here is pure.
 */
import { days, orbit, sun, type Place, type Planet, skyAt } from "../../shared/sky";
import { radiusFor } from "../circle";
import type { Box } from "../due";
import { TAU, clamp, smooth, type Point } from "../study/pen";

export interface Dial {
  /** Its middle on the page, and how large it is: the day's band is round its
   * edge. In CSS pixels. */
  x: number;
  y: number;
  r: number;
}

/** Round him, `him` being his core and his window's height; and where nobody
 * stands, towards the right, as the cards are at the left. */
export function dialOn(width: number, height: number, him: { x: number; y: number; size: number } | null): Dial {
  if (him) return { x: him.x, y: him.y, r: radiusFor(him.size) };
  const wide = width > height;
  return { x: width * (wide ? 0.7 : 0.5), y: height * 0.54, r: Math.min(height * 0.33, width * (wide ? 0.21 : 0.36)) };
}

/** Where something `r` of the dial's size from its middle is, at an angle. */
export const on = (d: Dial, r: number, angle: number): Point => [d.x + d.r * r * Math.cos(angle), d.y + d.r * r * Math.sin(angle)];

/** The dial's own circles, as shares of its size. */
export const DAY = { inner: 0.9, outer: 1.05 } as const;
/** His face's marks, and his cards'. */
export const MARKS = 0.72;
/** The second's bead goes round it. */
export const SECONDS = 0.56;
/** What stands on the day's hours. */
export const SUN_AT = 1.13;
/** The year. */
export const YEAR = { inner: 2.42, outer: 2.54 } as const;

/** The wheels, the earth's among them. */
export const WHEELS = { mercury: 1.36, venus: 1.5, earth: 1.66, mars: 1.82, jupiter: 2, saturn: 2.18 } as const;
export type Wheel = keyof typeof WHEELS;
export const WHEEL_NAMES = Object.keys(WHEELS) as (Wheel & Planet)[];

/** Where an hour of the day, 0 to 24, is on the dial. */
export const hourAt = (hour: number): number => ((hour - 12) / 24) * TAU - Math.PI / 2;

/** The hour it is by the PC's clock, with its minutes. */
export function hourNow(ms: number): number {
  const at = new Date(ms);
  return at.getHours() + at.getMinutes() / 60 + at.getSeconds() / 3600;
}

/** How high the sun is now. */
export const heightNow = (ms: number, place: Place | null): number => skyAt(ms, place).sun.altitude;

/** How high the sun is at each of `steps` hours of the dial, the day round
 * now. */
export function heights(ms: number, place: Place | null, steps: number): number[] {
  const now = hourNow(ms);
  return Array.from({ length: steps }, (_, i) => skyAt(ms + ((i / steps) * 24 - now) * 3600e3, place).sun.altitude);
}

/** The sun as it rises and sets: half of it, with what the air bends. */
export const UP = -0.83;

/** The hours, 0 to 24, at which it comes up or goes down, from `heights`. */
export function crossings(high: readonly number[]): number[] {
  const each = 24 / high.length;
  return high.flatMap((h, i) => {
    const next = high[(i + 1) % high.length]!;
    return h > UP === next > UP ? [] : [((i + (UP - h) / (next - h)) * each) % 24];
  });
}

/** Where the moon is on the dial: as far behind the sun as in the sky; and
 * which way its lit side is, towards the sun. `at` is its phase's. */
export function moonAt(hour: number, at: number): { angle: number; lit: number } {
  const angle = hourAt(hour) - at * TAU;
  return { angle, lit: angle + (at < 0.5 ? 1 : -1) * (Math.PI / 2) };
}

/** How far he is in the Sun's place, 0 to 1: less as he is moved off it, till
 * the dial comes after him. */
export const inPlace = (d: Dial, him: { x: number; y: number }): number => 1 - smooth(0.08, 0.35, Math.hypot(him.x - d.x, him.y - d.y) / d.r);

/** Which way the earth is from the Sun, and with it today on the year's
 * wheel: towards the page's middle, or as little aside from that as has both
 * on the page and clear of the cards; at least the earth, where the year is
 * off the page. As it `was` while that will do: the sky doesn't turn for a
 * card that comes, but where it would be behind it. */
export function earthWay(d: Dial, width: number, height: number, cards: readonly Box[], was: number | null = null): number {
  const [dx, dy] = [width / 2 - d.x, height / 2 - d.y];
  const base = Math.hypot(dx, dy) > d.r * 0.4 ? Math.atan2(dy, dx) : -Math.PI * 0.86;
  const room = d.r * 0.08;
  const clear = (r: number, way: number): boolean => {
    const [x, y] = on(d, r, way);
    if (x < room || y < room || x > width - room || y > height - room) return false;
    return !cards.some((b) => x > b.left - room && x < b.right + room && y > b.top - room && y < b.bottom + room);
  };
  for (const circles of [[WHEELS.earth, YEAR.inner, YEAR.outer + 0.08], [WHEELS.earth]]) {
    const will = (way: number): boolean => circles.every((r) => clear(r, way));
    if (was !== null && will(was)) return was;
    for (let i = 0; i <= 30; i++) for (const side of [1, -1]) if (will(base + side * i * 0.05)) return base + side * i * 0.05;
  }
  return base;
}

/** Where a longitude round the Sun is, the earth's being at `way`. */
export const roundSun = (lon: number, earth: number, way: number): number => way - ((lon - earth) / 360) * TAU;

/** Each planet's longitude round the Sun. */
export function wheelsNow(ms: number): Record<Wheel, number> {
  const d = days(ms);
  return Object.fromEntries(WHEEL_NAMES.map((name) => [name, orbit(name, d).lon])) as Record<Wheel, number>;
}

/** The earth's longitude round the Sun at the noon of a day of `year`, by the
 * PC's clock, as that is what turns the day. */
export const earthOn = (year: number, month: number, day: number): number => (sun(days(new Date(year, month, day, 12).getTime())) + 180) % 360;

/** Of the ring's signs, how many there are, and where one of them is. */
export const SIGNS = 24;
export const signAt = (i: number): number => ((i + 0.5) / SIGNS) * TAU;

/** Where his cards' marks are: `n` of them on the ring at `MARKS`, from the
 * top down, on the side of him the cards are, a little towards them; along
 * `arc`, where not all of the ring is to be had. Each in the place of one of
 * the ring's signs, every other one where there is room. */
export function marksFor(d: Dial, n: number, arc: readonly [number, number], cards: readonly Box[]): number[] {
  if (n <= 0) return [];
  const [from, to] = arc;
  const whole = to - from >= TAU - 1e-9;
  let mid = (from + to) / 2;
  if (whole) {
    const at = (side: (b: Box) => number, or: number): number => (cards.length ? cards.reduce((sum, b) => sum + side(b), 0) / cards.length : or);
    const [x, y] = [at((b) => (b.left + b.right) / 2, 0), at((b) => (b.top + b.bottom) / 2, d.y)];
    // Never over his head or under his feet.
    const down = clamp(Math.atan2(y - d.y, Math.abs(x - d.x)), -0.5, 0.5);
    mid = x <= d.x ? Math.PI - down : down;
  }
  // On the page's right of him, down is clockwise.
  const inOrder = (all: number[]): number[] => (Math.cos(mid) < 0 ? all.reverse() : all);
  const sign = TAU / SIGNS;
  for (const step of [2, 1]) {
    const span = step * (n - 1);
    if (!whole && Math.floor(to / sign - 0.5) - Math.ceil(from / sign - 0.5) < span) continue;
    // About the middle of what there is, so within it.
    const first = Math.round(mid / sign - 0.5 - span / 2);
    return inOrder(Array.from({ length: n }, (_, i) => signAt(first + i * step)));
  }
  const each = n > 1 ? (to - from) / (n - 1) : 0;
  return inOrder(Array.from({ length: n }, (_, i) => mid + each * (i - (n - 1) / 2)));
}
