/**
 * The weather card's next twelve hours (plan 28, F10): one sentence of what
 * will fall, and the drawing under it, from the forecast's hours, which the
 * brain sends with the weather. Written here, by rule, so it is never made
 * up; and at the time of day the clock card says, so it holds between the
 * weather's quarter hours.
 *
 * Open-Meteo's chance of rain, and its code, are of the hour BEFORE their
 * time: rain by its figure for ten o'clock is rain from nine.
 *
 * Pure: the caller passes the clock.
 */
import type { WeatherPayload } from "../../shared/protocol";
import { fallingBy, skyOf, type SkySigil } from "../../shared/weather";
import { formatter, hourIn, hoursAndMinutes, timeParts, type ClockFormat } from "./text";

export const HOUR_MS = 60 * 60_000;
/** How many hours are said and drawn. */
export const AHEAD = 12;
/** How many there must be left: a sentence of what is to come from an old
 * forecast's last few would promise too much. */
export const AHEAD_LEAST = 6;
/** The chance, in percent, from which rain is said to come, and from which
 * it is said it may. */
export const LIKELY = 50;
export const POSSIBLE = 25;

interface Hour {
  at: number;
  temperature: number;
  chance: number | null;
  code: number;
}

/** The forecast's hours that can be read, in order, each once. */
function hoursOf(p: WeatherPayload): Hour[] {
  const out = (p.hours ?? []).map((h) => ({ ...h, at: Date.parse(h.at) })).filter((h) => Number.isFinite(h.at));
  return out.sort((a, b) => a.at - b.at).filter((h, i) => i === 0 || h.at !== out[i - 1]!.at);
}

/** Those to come at `now`, the one under way first: each is said by the time
 * it ends at. Null for too few. */
function comingAt(hours: readonly Hour[], now: number): Hour[] | null {
  const out = hours.filter((h) => h.at > now && h.at <= now + AHEAD * HOUR_MS);
  return out.length < AHEAD_LEAST ? null : out;
}

/** The time by the page's clock: the brain's, else when it was read. */
const nowOf = (p: WeatherPayload, now: number | null): number => now ?? Date.parse(p.observed_at);

const WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"];

/** A time within twelve hours, as it is said: "nine", "noon", "midnight" to
 * an owner whose clock has twelve hours, and as that clock writes it to one
 * whose has twenty-four, or where it isn't on the hour. */
function said(at: number, fmt: ClockFormat, zone?: string): string {
  const when = new Date(at);
  const [hour, minute] = hourIn(at, zone) ?? [0, -1];
  const twelve = timeParts(when, fmt, zone)?.some((p) => p.type === "dayPeriod") ?? false;
  if (twelve && minute === 0) return hour === 0 ? "midnight" : hour === 12 ? "noon" : WORDS[hour % 12]!;
  return hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt) ?? "";
}

/** What falls in an hour, by its code; by how cold it is, where the code has
 * nothing falling and the chance has. */
const kindOf = (h: Pick<Hour, "code" | "temperature">, unit: "F" | "C") => fallingBy(h.code) ?? (freezing(h.temperature, unit) ? "snow" : "rain");
const freezing = (t: number, unit: "F" | "C"): boolean => t <= (unit === "F" ? 32 : 0);
const first = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** What falls, the worse later: a change to a worse one is said at once, one
 * to a lesser once the last of the worse is over. */
const KINDS = ["rain", "snow", "freezing rain", "thunder"] as const;

/** What falls now: by the reading while it is one of this hour, else by the
 * forecast's hour under way. */
const fallingNow = (p: WeatherPayload, at: number, ahead: readonly Hour[]): (typeof KINDS)[number] | null =>
  fallingBy(Math.abs(at - Date.parse(p.observed_at)) < HOUR_MS ? p.code : ahead[0]!.code);

/** One sentence of the next twelve hours: "Rain from about nine", "Rain until
 * about four", "Rain, then snow about ten", "Perhaps snow about noon", "No rain likely" (never that
 * there will be none: a forecast can't promise it). Null with no hours to go
 * by, as from an older brain. */
export function outlookText(p: WeatherPayload, now: number | null, fmt: ClockFormat = {}, zone?: string): string | null {
  const at = nowOf(p, now);
  const ahead = comingAt(hoursOf(p), at);
  if (!ahead) return null;
  const from = (h: Hour, i: number, about: string): string => (i === 0 ? "within the hour" : `${about} ${said(h.at - HOUR_MS, fmt, zone)}`);
  const falling = fallingNow(p, at, ahead);
  if (falling) {
    const dry = ahead.findIndex((h, i) => i > 0 && !fallingBy(h.code) && (h.chance ?? 0) < LIKELY);
    // An hour likely wet that doesn't say with what has more of the one before.
    let same = falling;
    const spell = (dry < 0 ? ahead : ahead.slice(0, dry)).map((h) => (same = fallingBy(h.code) ?? same));
    const worse = spell.findIndex((k) => KINDS.indexOf(k) > KINDS.indexOf(falling));
    const turn = worse >= 0 ? worse : spell.lastIndexOf(falling) + 1;
    // "Freezing rain, then thunder about midnight" is wider than the card.
    const then = falling === "freezing rain" || spell[turn] === "freezing rain" ? "," : ", then";
    if (turn < spell.length) return `${first(falling)}${then} ${spell[turn]!} ${from(ahead[turn]!, turn, "about")}`;
    return dry < 0 ? `${first(falling)} for hours yet` : `${first(falling)} until about ${said(ahead[dry - 1]!.at, fmt, zone)}`;
  }
  const likely = ahead.findIndex((h) => (h.chance === null ? fallingBy(h.code) !== null : h.chance >= LIKELY));
  if (likely >= 0) return `${first(kindOf(ahead[likely]!, p.unit))} ${from(ahead[likely]!, likely, "from about")}`;
  const maybe = ahead.findIndex((h) => fallingBy(h.code) !== null || (h.chance ?? 0) >= POSSIBLE);
  if (maybe >= 0) return `Perhaps ${kindOf(ahead[maybe]!, p.unit)} ${from(ahead[maybe]!, maybe, "about")}`;
  return ahead.every((h) => freezing(h.temperature, p.unit)) ? "No snow likely" : "No rain likely";
}

/** Words on a drawing, at a point of it. */
export interface Label {
  x: number;
  y: number;
  anchor: "start" | "middle" | "end";
  text: string;
}

export interface Curve {
  /** How warm it is, as SVG path data, from now on. */
  path: string;
  /** Now, on it. */
  now: { x: number; y: number };
  /** The warmest and the coldest of it, over the line. */
  marks: Label[];
  /** The chance of rain in each hour, where there is any to speak of. */
  bars: { x: number; y: number; width: number; height: number }[];
  /** The hours along its foot. */
  hours: Label[];
}

/** The drawing's size, and where its parts are down it. */
export const CURVE = { width: 262, height: 60 } as const;
const INSET = 4;
const LINE = { top: 15, bottom: 38 } as const;
const BARS = { foot: 47, tall: 20, width: 8 } as const;
/** The least the line spans, top to bottom: under it, a flat day is drawn
 * nearly flat. */
const SPAN = { F: 10, C: 6 } as const;
/** How wide "-12°" is there. */
const MARK_WIDE = 27;

const tenth = (v: number): number => Math.round(v * 10) / 10;

/** A smooth line through `points`, left to right, never past one of them on
 * its way to the next (Fritsch and Carlson's): what it shows between two
 * hours was in neither's forecast. */
export function smooth(points: readonly { x: number; y: number }[]): string {
  const n = points.length;
  if (n === 0) return "";
  const slope = points.slice(1).map((p, i) => (p.y - points[i]!.y) / (p.x - points[i]!.x));
  const lean = points.map((_, i) => {
    const [a, b] = [slope[i - 1], slope[i]];
    if (a === undefined || b === undefined) return a ?? b ?? 0;
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  });
  let d = `M${tenth(points[0]!.x)} ${tenth(points[0]!.y)}`;
  for (let i = 1; i < n; i++) {
    const [p, q] = [points[i - 1]!, points[i]!];
    const third = (q.x - p.x) / 3;
    d += `C${tenth(p.x + third)} ${tenth(p.y + lean[i - 1]! * third)} ${tenth(q.x - third)} ${tenth(q.y - lean[i]! * third)} ${tenth(q.x)} ${tenth(q.y)}`;
  }
  return d;
}

/** The next twelve hours drawn: how warm, with the warmest and the coldest
 * said, and the chance of rain where there is some. Null where there is no
 * sentence of them either. */
export function curveOf(p: WeatherPayload, now: number | null, fmt: ClockFormat = {}, zone?: string): Curve | null {
  const from = nowOf(p, now);
  const hours = hoursOf(p);
  const ahead = comingAt(hours, from);
  if (!ahead) return null;
  const end = from + AHEAD * HOUR_MS;
  const xOf = (at: number): number => INSET + ((at - from) / (end - from)) * (CURVE.width - 2 * INSET);
  const between = (at: number): number | null => {
    const i = hours.findIndex((h) => h.at >= at);
    const [a, b] = [hours[i - 1], hours[i]];
    return a && b ? a.temperature + ((b.temperature - a.temperature) * (at - a.at)) / (b.at - a.at) : null;
  };
  // From the reading itself, while it is of this hour, to the edge.
  const fresh = Math.abs(from - Date.parse(p.observed_at)) < HOUR_MS;
  const start = fresh ? p.temperature : (between(from) ?? ahead[0]!.temperature);
  const last = ahead[ahead.length - 1]!.at < end ? between(end) : null;
  const warm = [{ at: from, t: start }, ...ahead.map((h) => ({ at: h.at, t: h.temperature })), ...(last === null ? [] : [{ at: end, t: last }])];
  const [low, high] = [Math.min(...warm.map((w) => w.t)), Math.max(...warm.map((w) => w.t))];
  const span = Math.max(high - low, SPAN[p.unit]);
  const middle = (low + high) / 2;
  const yOf = (t: number): number => (LINE.top + LINE.bottom) / 2 - ((t - middle) / span) * (LINE.bottom - LINE.top);
  const points = warm.map((w) => ({ x: xOf(w.at), y: yOf(w.t) }));

  const markOf = (t: number): Label => {
    const { x, y } = points[warm.findIndex((w) => w.t === t)]!;
    const anchor = x < MARK_WIDE / 2 ? "start" : x > CURVE.width - MARK_WIDE / 2 ? "end" : "middle";
    return { x: tenth(anchor === "start" ? 0 : anchor === "end" ? CURVE.width : x), y: tenth(y - 6), anchor, text: `${Math.round(t)}°` };
  };
  const marks = [markOf(high)];
  const cold = markOf(low);
  if (cold.text !== marks[0]!.text && (Math.abs(cold.x - marks[0]!.x) > MARK_WIDE || Math.abs(cold.y - marks[0]!.y) > 12)) marks.push(cold);

  // Where the sentence has any.
  const some = fallingNow(p, from, ahead) !== null || ahead.some((h) => fallingBy(h.code) !== null || (h.chance ?? 0) >= POSSIBLE);
  const bars = !some ? [] : ahead.flatMap((h) => {
    const [l, r] = [xOf(Math.max(from, h.at - HOUR_MS)), xOf(h.at)];
    const height = ((h.chance ?? 0) / 100) * BARS.tall;
    const width = Math.min(BARS.width, r - l);
    return height < 1 || width < 2 ? [] : [{ x: tenth((l + r - width) / 2), y: tenth(BARS.foot - height), width: tenth(width), height: tenth(height) }];
  });

  const foot = CURVE.height - 1;
  const along: Label[] = [{ x: 0, y: foot, anchor: "start", text: "now" }];
  for (const i of [3, 7, 11]) {
    const h = ahead[i];
    if (!h) continue;
    const x = xOf(h.at);
    const right = x > CURVE.width - 20;
    along.push({ x: tenth(right ? CURVE.width : x), y: foot, anchor: right ? "end" : "middle", text: hourText(h.at, fmt, zone) });
  }
  return { path: smooth(points), now: { x: tenth(points[0]!.x), y: tenth(points[0]!.y) }, marks, bars, hours: along };
}

/** An hour on a drawing's scale, as the owner's clock has it: "1 AM", "13:00"
 * (and "1:30 AM" where the zone's hours aren't the clock's). */
export function hourText(at: number, fmt: ClockFormat = {}, zone?: string): string {
  const when = new Date(at);
  const parts = timeParts(when, fmt, zone) ?? timeParts(when, fmt) ?? [];
  const whole = parts.some((p) => p.type === "dayPeriod") && parts.some((p) => p.type === "minute" && p.value === "00");
  if (!whole) return parts.map((p) => p.value).join("");
  return parts.filter((p) => p.type === "hour" || p.type === "dayPeriod").map((p) => p.value).join(" ");
}

/** A day of the week to come, on the card opened. */
export interface DayAhead {
  /** "Today", then "Wed". */
  day: string;
  sky: SkySigil;
  /** The chance of rain or snow ("60%"), where it is worth saying. */
  chance: string | null;
  low: string;
  high: string;
  /** Where its warmth starts in the week's, and how much of that it is, in
   * percent. */
  from: number;
  wide: number;
}

/** How far ahead of UTC, in milliseconds, an ISO time says it is. */
function ahead(at: string): number {
  const m = /([+-])(\d{2}):(\d{2})$/.exec(at);
  return m ? (m[1] === "-" ? -1 : 1) * (Number(m[2]) * 60 + Number(m[3])) * 60_000 : 0;
}

/** The days the brain told of that aren't over at `now`, by the date where
 * the weather is for; null for fewer than two, which say no more than the
 * card does shut. A code of rain with little chance of it is a cloud: a
 * day's is the worst of its hours. */
export function weekOf(p: WeatherPayload, now: number | null, fmt: ClockFormat = {}): DayAhead[] | null {
  const today = new Date(nowOf(p, now) + ahead(p.observed_at));
  if (!Number.isFinite(today.getTime())) return null;
  const date = today.toISOString().slice(0, 10);
  const days = (p.days ?? []).filter((d) => d.day >= date && Number.isFinite(Date.parse(d.day)) && d.low <= d.high);
  if (days.length < 2) return null;
  const least = Math.min(...days.map((d) => d.low));
  const span = Math.max(...days.map((d) => d.high)) - least || 1;
  const share = (v: number): number => Math.round((v / span) * 1000) / 10;
  const weekday = formatter(fmt.locale, { weekday: "short", timeZone: "UTC" });
  return days.map((d) => {
    const dry = d.chance !== null && d.chance < POSSIBLE;
    return {
      day: d.day === date ? "Today" : weekday.format(new Date(Date.parse(d.day))),
      sky: skyOf({ code: dry && fallingBy(d.code) !== null ? 3 : d.code, is_day: true }),
      chance: d.chance === null || dry ? null : `${d.chance}%`,
      low: `${Math.round(d.low)}°`,
      high: `${Math.round(d.high)}°`,
      from: share(d.low - least),
      wide: share(d.high - d.low),
    };
  });
}
