/**
 * The day, drawn (plan 28, F11): on a large clock card, how long the sun is
 * up, where it is now, and the moon as it is; on a large agenda, what is left
 * of today with each event at its length. The sun and the moon are worked out
 * here (shared/sky.ts), asking nobody, for the place the weather came for,
 * which is told to the nearest degree and no nearer: so a rise and a set are
 * said to five minutes. And on the clock opened, the same in words, and the
 * month. Pure: the caller passes the clock.
 */
import type { AgendaPayload, ClockPayload, WeatherPayload } from "../../shared/protocol";
import { days, phase, placeOf, standing, sun, type Place } from "../../shared/sky";
import { HOUR_MS, type Label } from "./forecast";
import { dayIn, formatter, hourIn, hoursAndMinutes, inText, timeParts, untilText, type ClockFormat } from "./text";

const MIN_MS = 60_000;
const tenth = (v: number): number => Math.round(v * 10) / 10;

/** When `now`'s own hour began in `zone`, and which it is, 0 to 23; null for
 * a zone that can't be read. */
function hourOf(now: number, zone: string): { from: number; hour: number } | null {
  const at = hourIn(now, zone);
  if (!at) return null;
  const minute = Math.floor(now / MIN_MS) * MIN_MS;
  return { from: minute - at[1] * MIN_MS, hour: at[0] };
}

/** How far ahead of UTC an ISO time says it is ("-06:00", "Z"). */
const offsetOf = (at: string): string | undefined => /(Z|[+-]\d{2}:\d{2})$/.exec(at)?.[1];

export interface Arc {
  /** The sun's way while it is up, as SVG path data; empty where it stays
   * down all day. */
  path: string;
  /** Where it is now, on that, or on the horizon while it is down. */
  sun: { x: number; y: number; up: boolean };
  /** Where it rises and sets, and when; none where it doesn't today. */
  marks: number[];
  times: Label[];
  /** The lit part of the moon's face, as SVG path data about its middle, and
   * whether it is seen from the south, where it hangs the other way up. */
  moon: { path: string; south: boolean };
}

/** The drawing's size, its horizon, how high the sun stands over it at most
 * and at least at its highest, and the moon. */
export const ARC = { width: 262, height: 46, horizon: 33, moon: { x: 250, y: 11, r: 9 } } as const;
const HIGH = { least: 14, most: 28 } as const;
/** The sun's middle as its edge is on the horizon, the air bending it up. */
const RISEN = -0.833;
/** How often the day is looked at. */
const STEP_MS = 10 * MIN_MS;
/** A time's width there, and the room it takes. */
const TIME_WIDE = 32;
const TIME_ROOM = TIME_WIDE + 4;

/** Where the times of `marks` go, in their order: each under its mark, but
 * two too close to be read stand apart, and none past an edge. */
function apart(marks: readonly number[]): number[] {
  const out = [...marks];
  for (let i = 1; i < out.length; i++) {
    const over = TIME_ROOM - (out[i]! - out[i - 1]!);
    if (over > 0) [out[i - 1], out[i]] = [out[i - 1]! - over / 2, out[i]! + over / 2];
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i]!, TIME_WIDE / 2 + i * TIME_ROOM, i > 0 ? out[i - 1]! + TIME_ROOM : 0);
  for (let i = out.length - 1; i >= 0; i--) {
    const left = out.length - 1 - i;
    out[i] = Math.min(out[i]!, ARC.width - TIME_WIDE / 2 - left * TIME_ROOM, left > 0 ? out[i + 1]! - TIME_ROOM : ARC.width);
  }
  return out;
}

/** The lit part of a moon with `lit` of its face lit, its lit side to the
 * right as it waxes. */
export function moonPath(lit: number, waxing: boolean, r: number): string {
  const side = waxing ? 1 : 0;
  // The edge of the light: half an ellipse, bulging the lit side's way in a
  // crescent and the other's past the half.
  const across = tenth(r * Math.abs(1 - 2 * lit));
  return `M0 ${-r}A${r} ${r} 0 0 ${side} 0 ${r}A${across} ${r} 0 0 ${lit < 0.5 ? 1 - side : side} 0 ${-r}Z`;
}

/** The sun over a day: how high at each look, from the day's beginning, and
 * when it comes up or goes down. */
interface Sun {
  place: Place;
  from: number;
  at: number[];
  heights: number[];
  /** By the look before which it crosses the horizon. */
  crossings: { i: number; at: number; up: boolean }[];
}

/** The sun at the clock card's day, by the place the weather came for. Null
 * without one, or where the clock's zone isn't that place's: it would draw a
 * morning there against an afternoon here. */
function sunOf(clock: ClockPayload, weather: WeatherPayload | null, now: number): Sun | null {
  const place = placeOf(weather);
  const here = hourOf(now, clock.zone);
  if (!weather || !place || !here || offsetOf(clock.now) !== offsetOf(weather.observed_at)) return null;
  const from = here.from - here.hour * HOUR_MS;
  const at = Array.from({ length: (24 * HOUR_MS) / STEP_MS + 1 }, (_, i) => from + i * STEP_MS);
  const heights = at.map((t) => heightOf(t, place));
  const crossings = heights.flatMap((h, i) => {
    const up = h > RISEN;
    if (i === 0 || up === heights[i - 1]! > RISEN) return [];
    return [{ i, at: at[i - 1]! + (STEP_MS * (RISEN - heights[i - 1]!)) / (h - heights[i - 1]!), up }];
  });
  return { place, from, at, heights, crossings };
}

/** The day at the clock card's time, drawn; null where its sun isn't known. */
export function arcOf(clock: ClockPayload, weather: WeatherPayload | null, now: number, fmt: ClockFormat = {}): Arc | null {
  const day = sunOf(clock, weather, now);
  if (!day) return null;
  const { place, from, at, heights } = day;
  const high = (t: number): number => heightOf(t, place);
  const xOf = (t: number): number => ((t - from) / (24 * HOUR_MS)) * ARC.width;
  const top = Math.max(...heights);
  // As high over the horizon as the season has it, and never flat.
  const tall = HIGH.least + (HIGH.most - HIGH.least) * Math.max(0, Math.min(1, top / 90));
  const yOf = (h: number): number => ARC.horizon - Math.max(0, ((h - RISEN) / (top - RISEN)) * tall);

  let path = "";
  const crossed = day.crossings.map((c) => c.at);
  heights.forEach((h, i) => {
    const up = h > RISEN;
    const edge = day.crossings.find((c) => c.i === i);
    if (edge) path += `${up ? "M" : "L"}${tenth(xOf(edge.at))} ${ARC.horizon}`;
    // Every half an hour is as smooth as it is drawn.
    if (up && (i % 3 === 0 || i === at.length - 1)) path += `${path === "" ? "M" : "L"}${tenth(xOf(at[i]!))} ${tenth(yOf(h))}`;
  });

  const up = high(now) > RISEN;
  const x = tenth(xOf(now));
  const at5 = apart(crossed.map(xOf));
  const times = crossed.map((t, i): Label => ({ x: tenth(at5[i]!), y: ARC.height - 1, anchor: "middle", text: fiveText(t, fmt, clock.zone) }));
  const { lit, waxing } = phase(days(now));
  return {
    path,
    sun: { x, y: up ? tenth(yOf(high(now))) : ARC.horizon, up },
    marks: crossed.map((t) => tenth(xOf(t))),
    times,
    moon: { path: moonPath(lit, waxing, ARC.moon.r), south: place.latitude < 0 },
  };
}

function heightOf(at: number, place: Place): number {
  const d = days(at);
  return standing(d, place, sun(d)).altitude;
}

/** A time to the nearest five minutes, without its "AM" or "PM", which its
 * place in the day says. */
function fiveText(at: number, fmt: ClockFormat, zone: string): string {
  const when = new Date(Math.round(at / (5 * MIN_MS)) * 5 * MIN_MS);
  return (timeParts(when, fmt, zone) ?? []).filter((p) => p.type !== "dayPeriod").map((p) => p.value).join("").trim();
}

/** The month the clock's day is in, for its card opened. */
export interface Month {
  /** "December 2026". */
  title: string;
  /** The days of the week, a letter or so each, in the owner's order. */
  week: string[];
  /** The days, each under its own; none before the first of them. */
  days: (number | null)[];
  today: number;
}

/** The day the owner's week begins on, 0 for Sunday, as their language has
 * it; Monday where this browser can't say. */
function weekBegins(locale: string | undefined): number {
  type Weeks = { getWeekInfo?: () => { firstDay: number }; weekInfo?: { firstDay: number } };
  try {
    const of = new Intl.Locale(locale ?? new Intl.DateTimeFormat().resolvedOptions().locale) as unknown as Weeks;
    return (of.getWeekInfo?.() ?? of.weekInfo)!.firstDay % 7;
  } catch {
    return 1;
  }
}

/** The month at `now` in `zone`; null for a zone that can't be read. */
export function monthOf(now: number, zone: string, fmt: ClockFormat = {}): Month | null {
  const day = dayIn(now, zone);
  if (!day) return null;
  const [y, m, today] = day.split("-").map(Number) as [number, number, number];
  const first = new Date(Date.UTC(y, m - 1, 1));
  const begins = weekBegins(fmt.locale);
  const letter = formatter(fmt.locale, { weekday: "narrow", timeZone: "UTC" });
  // 1 January 2023 was a Sunday.
  const week = Array.from({ length: 7 }, (_, i) => letter.format(new Date(Date.UTC(2023, 0, 1 + ((begins + i) % 7)))));
  const before = Array.from({ length: (first.getUTCDay() - begins + 7) % 7 }, () => null);
  const days = Array.from({ length: new Date(Date.UTC(y, m, 0)).getUTCDate() }, (_, i) => i + 1);
  return { title: formatter(fmt.locale, { month: "long", year: "numeric", timeZone: "UTC" }).format(first), week, days: [...before, ...days], today };
}

/** Something of the sky today, in words. */
export interface SkyLine {
  what: string;
  says: string;
}

/** How near a quarter the moon is said to be at it: half a day of its
 * month. */
const AT_IT = 0.5 / 29.53;

/** What the moon is called at `at` of its phases (sky.ts's `phase`). */
function moonName(at: number): string {
  const near = (to: number): boolean => Math.abs(at - to) <= AT_IT;
  if (near(0) || near(1)) return "New";
  if (near(0.25)) return "First quarter";
  if (near(0.5)) return "Full";
  if (near(0.75)) return "Last quarter";
  return `${at < 0.5 ? "Waxing" : "Waning"} ${at < 0.25 || at > 0.75 ? "crescent" : "gibbous"}`;
}

/** When the moon next comes to `to` of its phases after `now`, to within a
 * few minutes. */
function moonAt(to: number, now: number): number {
  // How far on it is by then, of a month: from under one to over it.
  const left = (at: number): number => (phase(days(at)).at - to + 1) % 1;
  const day = 24 * HOUR_MS;
  let from = now;
  while (left(from + day) > left(from)) from += day;
  let [a, b] = [from, from + day];
  while (b - a > 5 * MIN_MS) {
    const mid = (a + b) / 2;
    if (left(mid) < left(a)) b = mid;
    else a = mid;
  }
  return b;
}

/** The sun today, as the clock's drawing has it, how long it is up, and the
 * moon and when it is next full, or new. The sun left out where it isn't
 * known, or where it neither rises nor sets. */
export function skyLines(clock: ClockPayload, weather: WeatherPayload | null, now: number, fmt: ClockFormat = {}): SkyLine[] {
  const zone = clock.zone;
  const out: SkyLine[] = [];
  const sun = sunOf(clock, weather, now);
  const [rise, set] = [true, false].map((up) => sun?.crossings.find((c) => c.up === up)?.at);
  if (rise !== undefined && set !== undefined && rise < set) {
    const fives = (at: number): number => Math.round(at / (5 * MIN_MS)) * 5 * MIN_MS;
    const said = (at: number): string => hoursAndMinutes(new Date(fives(at)), fmt, zone) ?? "";
    const long = (fives(set) - fives(rise)) / MIN_MS;
    out.push({ what: "Sun", says: `${said(rise)} to ${said(set)}` });
    out.push({ what: "Daylight", says: `${Math.floor(long / 60)} h${long % 60 > 0 ? ` ${long % 60} min` : ""}` });
  }
  const { at } = phase(days(now));
  const name = moonName(at);
  // The next of the two it has a name for, and not the one it is at.
  const next = name === "New" ? "full" : name === "Full" ? "new" : at < 0.5 ? "full" : "new";
  const on = formatter(fmt.locale, { month: "short", day: "numeric", timeZone: zone }).format(new Date(moonAt(next === "full" ? 0.5 : 0, now)));
  out.push({ what: "Moon", says: `${name}, ${next} on ${on}` });
  return out;
}

export interface Ruler {
  /** What is next, large: "in 40 min", or while the last of them is under
   * way, "until 4:30 PM"; "more later" where the brain has more than it told
   * of, and none of those told is to come. */
  soon: string;
  /** "2 left today". */
  left: string;
  /** Its hours, now, and each event's length. */
  hours: number[];
  now: number;
  events: { x: number; width: number }[];
}

export const RULER = { width: 262, height: 18, event: { y: 4.5, height: 9, least: 3 } } as const;

/** Midnight in `zone`, `at` being when it is on a day of twenty-four hours:
 * an hour from there on the night the clocks change; and `at` itself where
 * they skip midnight, as in Santiago, the next day beginning at one. */
function midnightAfter(at: number, zone: string): number {
  const [h, m] = hourIn(at, zone) ?? [0, 0];
  const past = h * 60 + m;
  if (past > 12 * 60) return at + (24 * 60 - past) * MIN_MS;
  const back = at - past * MIN_MS;
  return hourIn(back, zone)?.[0] === 0 ? back : at;
}

/** What is left of the agenda's day, from this hour to midnight: null while
 * the clock hasn't spoken, for another day's, and with no event at a time of
 * day left in it. */
export function rulerOf(p: AgendaPayload, now: number | null, fmt: ClockFormat = {}, zone?: string): Ruler | null {
  if (now === null || zone === undefined) return null;
  const here = hourOf(now, zone);
  if (!here) return null;
  const { from, hour } = here;
  const midnight = midnightAfter(from + (24 - hour) * HOUR_MS, zone);
  const events = p.events
    .filter((e) => !e.all_day)
    .map((e) => ({ start: Date.parse(e.start), end: Date.parse(e.end) }))
    .filter((e) => e.end > now && e.start < midnight && e.start <= e.end);
  if (events.length === 0) return null;
  const next = Math.min(...events.filter((e) => e.start > now).map((e) => e.start));
  // The last of today's to end; one that goes on past it only alone.
  const ends = events.map((e) => e.end);
  const todays = ends.filter((e) => e <= midnight);
  const until = Math.max(...(todays.length > 0 ? todays : ends));
  const xOf = (at: number): number => ((at - from) / (midnight - from)) * RULER.width;
  return {
    soon: Number.isFinite(next) ? inText(next, now) : p.more ? "more later" : untilText(until, dayIn(now, zone), fmt, zone),
    left: `${events.length}${p.more ? "+" : ""} left today`,
    hours: Array.from({ length: Math.floor((midnight - from) / HOUR_MS) + 1 }, (_, i) => tenth(xOf(from + i * HOUR_MS))),
    now: tenth(xOf(now)),
    events: events.map((e) => {
      const [l, r] = [xOf(Math.max(from, e.start)), xOf(Math.min(midnight, e.end))];
      const width = Math.max(RULER.event.least, r - l);
      return { x: tenth(Math.min(l, RULER.width - width)), width: tenth(width) };
    }),
  };
}
