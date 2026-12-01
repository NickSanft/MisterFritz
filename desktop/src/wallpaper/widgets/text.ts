/**
 * What each widget says, from the brain's payloads (protocol.ts), as plain
 * text for the cards. The clock keeps the brain's time between its
 * payloads (one a minute) by adding the time since it came, and shows it
 * in the brain's zone, hours and minutes (the owner's call), as the
 * owner writes them: Windows' Regional format, its 12- or 24-hour clock
 * and its hour's digits, which the shell reads (`wallpaper_clock`), since
 * WebView2 knows
 * only its own language. His desk's time is in the clock's zone, so the
 * two cards agree. Pure: the caller passes the clock.
 */
import type { ClockPayload, DeskPayload, WeatherPayload } from "../../shared/protocol";

/** The shell's word on how the owner writes the time. */
export const CLOCK_FORMAT_CMD = "wallpaper_clock";

/** A locale this browser knows, a 12- or 24-hour clock, and the hour in
 * one digit or two ("3:41", "03:41"); each the page's own when absent. */
export interface ClockFormat {
  locale?: string;
  hour12?: boolean;
  hourDigits?: 1 | 2;
}

/** The shell's answer, keeping only what this browser can use. */
export function parseClockFormat(v: unknown): ClockFormat {
  const o = v !== null && typeof v === "object" ? (v as Record<string, unknown>) : {};
  const out: ClockFormat = {};
  if (typeof o.locale === "string") {
    try {
      if (Intl.DateTimeFormat.supportedLocalesOf([o.locale]).length === 1) out.locale = o.locale;
    } catch {
      // Not a locale's name.
    }
  }
  if (typeof o.hour12 === "boolean") out.hour12 = o.hour12;
  if (o.hourDigits === 1 || o.hourDigits === 2) out.hourDigits = o.hourDigits;
  return out;
}

/** An hour's digits as `digits` asks: a leading zero added or taken off;
 * left as they are when they aren't one or two ASCII digits. */
function hourAs(v: string, digits?: 1 | 2): string {
  if (digits === 2 && /^\d$/.test(v)) return `0${v}`;
  if (digits === 1 && /^0\d$/.test(v)) return v.slice(1);
  return v;
}

/** Hours and minutes at `when` in `fmt`, in `zone` (the page's own when
 * absent); null when the zone can't be read, or `when` is no time. The
 * clock's hours as an hourCycle, not hour12, which Chromium has written
 * midnight with as "24:05"; the hour's digits set by hand, since ICU
 * chooses them by locale ("3:41" in en-GB, "03:41" in en-US on 24 hours). */
function hoursAndMinutes(when: Date, fmt: ClockFormat, zone?: string): string | null {
  try {
    return new Intl.DateTimeFormat(fmt.locale, {
      hour: "numeric",
      minute: "2-digit",
      ...(zone === undefined ? {} : { timeZone: zone }),
      ...(fmt.hour12 === undefined ? {} : { hourCycle: fmt.hour12 ? "h12" : "h23" }),
    })
      .formatToParts(when)
      .map((p) => (p.type === "hour" ? hourAs(p.value, fmt.hourDigits) : p.value))
      .join("");
  } catch {
    return null;
  }
}

export interface ClockText {
  time: string;
  date: string;
}

/** The brain's time `elapsedMs` after `p` came, in its zone, as `fmt`
 * writes it. Null when its time or zone can't be read. */
export function clockText(p: ClockPayload, elapsedMs: number, fmt: ClockFormat = {}): ClockText | null {
  const at = Date.parse(p.now);
  if (!Number.isFinite(at)) return null;
  const when = new Date(at + (Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : 0));
  const time = hoursAndMinutes(when, fmt, p.zone);
  if (time === null) return null;
  try {
    const date = new Intl.DateTimeFormat(fmt.locale, { weekday: "short", month: "short", day: "numeric", timeZone: p.zone }).format(when);
    return { time, date };
  } catch {
    // A zone this browser doesn't know.
    return null;
  }
}

/** How long until the clock's minute turns, in milliseconds, `elapsedMs`
 * after `p` came, by the brain's time; a little after, so it has turned.
 * Pure. */
export function untilNextMinute(p: ClockPayload, elapsedMs: number): number {
  const at = Date.parse(p.now);
  if (!Number.isFinite(at)) return 60_000;
  const now = at + Math.max(0, Number.isFinite(elapsedMs) ? elapsedMs : 0);
  return 60_000 - (now % 60_000) + 50;
}

export interface WeatherText {
  now: string;
  summary: string;
  feels: string;
  range: string;
  wind: string;
}

const deg = (n: number): string => `${Math.round(n)}°`;

/** The weather, as the card says it. */
export function weatherText(p: WeatherPayload): WeatherText {
  return {
    now: `${deg(p.temperature)}${p.unit}`,
    summary: p.summary,
    feels: `feels ${deg(p.feels_like)}`,
    range: `${deg(p.high)} / ${deg(p.low)}`,
    wind: `${Math.round(p.wind)} ${p.wind_unit}`,
  };
}

export interface DeskText {
  asked: string;
  answered: string;
  /** When it ended, as the owner writes it; null when it can't be read. */
  at: string | null;
}

/** His desk's last exchange, as the card says it, its time in `zone` (the
 * clock's, so the two cards agree; the page's own without one, or for
 * one this browser doesn't know); null when there is none yet. */
export function deskText(p: DeskPayload, fmt: ClockFormat = {}, zone?: string): DeskText | null {
  const last = p.last;
  if (!last) return null;
  const when = new Date(Date.parse(last.at));
  const at = hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt);
  return { asked: last.asked, answered: last.answered, at };
}

export interface DeskNoteText {
  /** What the card says before the note: "Note", and when he left it as
   * the owner writes the time, if that can be read. */
  label: string;
  text: string;
}

/** The note he left himself on his desk (the brain's desk_note tool), as
 * the card says it, its time in `zone` as deskText's; null when there is
 * none. */
export function deskNoteText(p: DeskPayload, fmt: ClockFormat = {}, zone?: string): DeskNoteText | null {
  const note = p.note;
  if (!note) return null;
  const when = new Date(Date.parse(note.at));
  const at = hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt);
  return { label: at ? `Note, ${at}` : "Note", text: note.text };
}
