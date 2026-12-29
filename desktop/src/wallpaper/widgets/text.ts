/**
 * What each widget says, from the brain's payloads (protocol.ts), as plain
 * text for the cards. The clock keeps the brain's time between its
 * payloads (one a minute) by adding the time since it came, and shows it
 * in the brain's zone, hours and minutes (the owner's call), as the
 * owner writes them: Windows' Regional format, its 12- or 24-hour clock
 * and its hour's digits, which the shell reads (`wallpaper_clock`), since
 * WebView2 knows
 * only its own language. His desk's times and the owner's agenda are in the
 * clock's zone, so the cards agree, and the agenda keeps to the clock's
 * time between its looks, an event left off once it has ended. A card says
 * when what it says is from: by the time while that is under a day ago, and
 * by the day after that (`whenText`). Pure: the caller passes the clock.
 */
import { winNamed } from "../../shared/keys";
import type {
  AgendaEvent, AgendaPayload, BellPayload, BellsPayload, ClockPayload, DeskPayload, InboxPayload, OmenPayload, TyriaObjective, TyriaPayload,
  WeatherPayload,
} from "../../shared/protocol";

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

/** The most formatters kept: the cards write in some twelve ways between
 * them, opened, so this is a couple of zones' or languages' worth. */
const KEPT_MOST = 32;
const kept = new Map<string, Intl.DateTimeFormat>();

/** The formatter for `locale` and `how`, made once and used again. Each
 * holds some 30 KB outside the script's own heap, where Chromium doesn't
 * count it, and Settings' copy of the cards asks for hundreds as each word
 * of their news comes: new ones each time were up to 300 MB in a page
 * nobody saw (plan 26). One with no zone is in the PC's own, which can
 * change while the page is open, so it is made anew. Throws, as a new one
 * does, on a zone this browser doesn't know. */
export function formatter(locale: string | undefined, how: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  if (how.timeZone === undefined) return new Intl.DateTimeFormat(locale, how);
  const key = JSON.stringify([locale, how]);
  const have = kept.get(key);
  if (have) return have;
  const made = new Intl.DateTimeFormat(locale, how);
  if (kept.size >= KEPT_MOST) kept.clear();
  kept.set(key, made);
  return made;
}

/** An hour's digits as `digits` asks: a leading zero added or taken off;
 * left as they are when they aren't one or two ASCII digits. */
function hourAs(v: string, digits?: 1 | 2): string {
  if (digits === 2 && /^\d$/.test(v)) return `0${v}`;
  if (digits === 1 && /^0\d$/.test(v)) return v.slice(1);
  return v;
}

/** The parts of hours and minutes at `when` in `fmt`, in `zone` (the page's
 * own when absent); null when the zone can't be read, or `when` is no time. The
 * clock's hours as an hourCycle, not hour12, which Chromium has written
 * midnight with as "24:05"; the hour's digits set by hand, since ICU
 * chooses them by locale ("3:41" in en-GB, "03:41" in en-US on 24 hours). */
export function timeParts(when: Date, fmt: ClockFormat, zone?: string): Intl.DateTimeFormatPart[] | null {
  try {
    return formatter(fmt.locale, {
      hour: "numeric",
      minute: "2-digit",
      ...(zone === undefined ? {} : { timeZone: zone }),
      ...(fmt.hour12 === undefined ? {} : { hourCycle: fmt.hour12 ? "h12" : "h23" }),
    })
      .formatToParts(when)
      .map((p) => (p.type === "hour" ? { ...p, value: hourAs(p.value, fmt.hourDigits) } : p));
  } catch {
    return null;
  }
}

/** The hour, 0 to 23, and the minute it is at `at` in `zone` (the page's own
 * when absent); null when the zone can't be read, or `at` is no time. */
export function hourIn(at: number, zone?: string): [number, number] | null {
  try {
    const parts = formatter("en-US", {
      hour: "2-digit", minute: "2-digit", hourCycle: "h23", ...(zone === undefined ? {} : { timeZone: zone }),
    }).formatToParts(new Date(at));
    const part = (type: string): number => Number(parts.find((p) => p.type === type)?.value ?? NaN);
    const [h, m] = [part("hour"), part("minute")];
    return Number.isInteger(h) && Number.isInteger(m) ? [h, m] : null;
  } catch {
    return null;
  }
}

/** The same as one word: "3:41 PM". */
export const hoursAndMinutes = (when: Date, fmt: ClockFormat, zone?: string): string | null =>
  timeParts(when, fmt, zone)?.map((p) => p.value).join("") ?? null;

const DAY_MS = 24 * 60 * 60_000;

/** When `at` was (milliseconds), as a card says it at `now`: the time, in
 * `zone` as `fmt` writes it (the page's own zone for one this browser
 * doesn't know), while it is under a day ago, when no other could be meant
 * ("10:20 PM"); after that the day ("Dec 21"). `now` null, before the clock
 * has spoken: the time. Null when `at` is no time. */
export function whenText(at: number, now: number | null, fmt: ClockFormat = {}, zone?: string): string | null {
  if (!Number.isFinite(at)) return null;
  const when = new Date(at);
  if (now === null || now - at < DAY_MS) return hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt);
  const day = (timeZone?: string): string =>
    formatter(fmt.locale, { month: "short", day: "numeric", timeZone }).format(when);
  try {
    return day(zone);
  } catch {
    return day();
  }
}

/** "as of 10:20 PM", for a card that isn't fresh; null when `at` can't be
 * read. */
export function asOfText(at: number, now: number | null, fmt: ClockFormat = {}, zone?: string): string | null {
  const when = whenText(at, now, fmt, zone);
  return when && `as of ${when}`;
}

/** What the one card that says so says while he is without his brain:
 * since when, by the last word of it (`last`, null when that isn't known). */
export function awayText(last: number | null, now: number | null, fmt: ClockFormat = {}, zone?: string): string {
  const since = last === null ? null : whenText(last, now, fmt, zone);
  return since ? `Without his brain since ${since}` : "Without his brain";
}

/** His desk before anything is asked at it: how to ask, by the key the
 * shell holds for it (null for none). */
export function deskEmptyText(askKey: string | null): string {
  return askKey ? `Nothing asked of him here yet. Press ${winNamed(askKey)}.` : "Nothing asked of him here yet.";
}

export interface ClockText {
  time: string;
  /** The same for a clock's face, in the order it is written: the hours and
   * minutes, and "AM" or "PM" apart, where the owner writes one. */
  face: { text: string; small: boolean }[];
  date: string;
}

/** The brain's time `elapsedMs` after `p` came, in its zone, as `fmt`
 * writes it, its days and months whole where there is room (`large`). Null
 * when its time or zone can't be read. */
export function clockText(p: ClockPayload, elapsedMs: number, fmt: ClockFormat = {}, large = false): ClockText | null {
  const at = Date.parse(p.now);
  if (!Number.isFinite(at)) return null;
  const when = new Date(at + (Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : 0));
  const parts = timeParts(when, fmt, p.zone);
  if (parts === null) return null;
  const face: ClockText["face"] = [];
  for (const { type, value } of parts) {
    const small = type === "dayPeriod";
    const last = face[face.length - 1];
    if (last && last.small === small) last.text += value;
    else face.push({ text: value, small });
  }
  // Without the space between the two, which the card gives them itself.
  const trimmed = face.map((f) => ({ ...f, text: f.text.trim() })).filter((f) => f.text !== "");
  try {
    const long = large ? "long" : "short";
    const date = formatter(fmt.locale, { weekday: long, month: long, day: "numeric", timeZone: p.zone }).format(when);
    return { time: parts.map((x) => x.value).join(""), face: trimmed, date };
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
  /** The town it is for, its name's first part ("Paris" of "Paris,
   * Île-de-France, France"); null when the brain names none. */
  town: string | null;
  /** When Open-Meteo read it, "as of 3:15", as the owner writes the time
   * (a day or more ago, its day: `whenText`), and the time alone; null when
   * that can't be read. */
  asOf: string | null;
  at: string | null;
  now: string;
  /** The same without its unit, and the unit. */
  degrees: string;
  unit: string;
  summary: string;
  feels: string;
  range: string;
  wind: string;
}

const deg = (n: number): string => `${Math.round(n)}°`;

/** The weather, as the card says it at `now`, its time in `zone` as
 * deskText's (plan 22, R5: the card says where and when). */
export function weatherText(p: WeatherPayload, fmt: ClockFormat = {}, zone?: string, now: number | null = null): WeatherText {
  const read = Date.parse(p.observed_at);
  return {
    town: p.place?.split(",")[0]?.trim() || null,
    asOf: asOfText(read, now, fmt, zone),
    at: whenText(read, now, fmt, zone),
    now: `${deg(p.temperature)}${p.unit}`,
    degrees: deg(p.temperature),
    unit: p.unit,
    summary: p.summary,
    feels: `feels ${deg(p.feels_like)}`,
    range: `${deg(p.high)} / ${deg(p.low)}`,
    wind: `${Math.round(p.wind)} ${p.wind_unit}`,
  };
}

export interface DeskText {
  asked: string;
  answered: string;
  /** When it ended, as the owner writes it (`whenText`); null when it
   * can't be read. */
  at: string | null;
}

/** His desk's last exchange, as the card says it at `now`, its time in
 * `zone` (the clock's, so the two cards agree; the page's own without one,
 * or for one this browser doesn't know); null when there is none yet. */
export function deskText(p: DeskPayload, fmt: ClockFormat = {}, zone?: string, now: number | null = null): DeskText | null {
  const last = p.last;
  if (!last) return null;
  return { asked: last.asked, answered: last.answered, at: whenText(Date.parse(last.at), now, fmt, zone) };
}

/** How long his note is a new one, to someone who had a window over it. */
export const NEW_MS = 60 * 60_000;

export interface DeskNoteText {
  /** What the card says over the note: "Note", or "New note" for its first
   * hour, and when he left it as the owner writes the time, if that can be
   * read. */
  label: string;
  text: string;
}

/** The note he left himself on his desk (the brain's desk_note tool), as
 * the card says it at `now`, its time in `zone` as deskText's; null when
 * there is none. */
export function deskNoteText(p: DeskPayload, fmt: ClockFormat = {}, zone?: string, now: number | null = null): DeskNoteText | null {
  const note = p.note;
  if (!note) return null;
  const left = Date.parse(note.at);
  const at = whenText(left, now, fmt, zone);
  const what = now !== null && now - left < NEW_MS ? "New note" : "Note";
  return { label: at ? `${what} · ${at}` : what, text: note.text };
}

/** The day `when` is in `zone` (the page's own when absent), as
 * YYYY-MM-DD; null when the zone can't be read, or `when` is no time. */
export function dayIn(when: number, zone?: string): string | null {
  try {
    const parts = formatter("en-US", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      ...(zone === undefined ? {} : { timeZone: zone }),
    }).formatToParts(new Date(when));
    const part = (type: string): string | undefined => parts.find((p) => p.type === type)?.value;
    const [y, m, d] = [part("year"), part("month"), part("day")];
    return y && m && d ? `${y}-${m}-${d}` : null;
  } catch {
    return null;
  }
}

const DAY = /^\d{4}-\d{2}-\d{2}$/;

/** Until when an event is on, as its day `today` ("2026-12-07") says it:
 * "until 4:30 PM"; of one that ends on another day, that day ("until Wed",
 * or "until Dec 30" where the weekday could be this week's). */
export function untilText(end: number, today: string | null, fmt: ClockFormat = {}, zone?: string): string {
  // One that ends at midnight is of the day before it.
  const last = dayIn(end - 1, zone);
  const days = today && last ? (Date.parse(last) - Date.parse(today)) / DAY_MS : 0;
  const when = new Date(days >= 1 ? end - 1 : end);
  if (!(days >= 1)) return `until ${hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt) ?? ""}`;
  return `until ${formatter(fmt.locale, { ...(days < 7 ? { weekday: "short" } : { month: "short", day: "numeric" }), timeZone: zone }).format(when)}`;
}

/** An exchange before the last, on the card opened. */
export interface DeskMoreText {
  /** The last answer, line by line. */
  answered: string;
  earlier: { asked: string; answered: string; at: string | null }[];
}

/** What of a question and of an answer the shut card is sure to show whole,
 * his note on it. */
const DESK_FITS = { asked: 34, answered: 100 } as const;

/** What his desk has once it is opened, which draws the last question whole
 * too; null where the shut card says it all. */
export function deskMoreText(p: DeskPayload, fmt: ClockFormat = {}, zone?: string, now: number | null = null): DeskMoreText | null {
  const { last, whole, earlier } = p;
  if (!last) return null;
  if (!whole && !earlier?.length && last.asked.length <= DESK_FITS.asked && last.answered.length <= DESK_FITS.answered) return null;
  return {
    answered: whole ?? last.answered,
    earlier: (earlier ?? []).map((e) => ({ asked: e.asked, answered: e.answered, at: whenText(Date.parse(e.at), now, fmt, zone) })),
  };
}

export interface AgendaRow {
  /** "all day", "now" for one under way, or when it starts. */
  when: string;
  /** Its name; or, where those aren't said, when it ends, or how many are
   * all day. */
  title: string;
  /** The event it is, as ink.ts knows it; none for several together. */
  event?: AgendaEvent;
  /** How long it is, or until when; none for one of a whole day, nor where
   * that is its title. */
  long?: string;
}

export interface AgendaText {
  rows: AgendaRow[];
  /** Whether there are more than these (a line saying so under them). */
  more: boolean;
  /** What the card says when there are no rows; null when there are. */
  empty: string | null;
  /** It is another day's, so nothing of it is said, nor when it was read. */
  another: boolean;
}

/** The owner's agenda as the card says it at `now` (the brain's time, in
 * milliseconds; null before the clock has spoken, when every event is
 * said as it came): the events not yet ended, in the brain's order, each
 * at its start in `zone` as `fmt` writes the time ("now" once it has
 * begun, "all day" for one of the whole day); nothing of another day's
 * agenda. Never throws on what it can't read: an event it can't is left
 * out. Without their `titles`, the times alone: each until when, and those
 * of the whole day together. */
export function agendaText(p: AgendaPayload, now: number | null, fmt: ClockFormat = {}, zone?: string, titles = true): AgendaText {
  const today = now === null ? null : dayIn(now, zone);
  if (today !== null && p.day !== today) return { rows: [], more: false, empty: "Today's isn't in yet.", another: true };
  const rows = rowsOf(p.events, now, today ?? p.day, fmt, zone, titles);
  if (rows.length > 0) return { rows, more: p.more, empty: null, another: false };
  return { rows, more: p.more, empty: p.more ? "More later today." : "Nothing more today.", another: false };
}

/** How long something of `ms` is: "45 min", "1 h", "2 h 30 min". */
function longText(ms: number): string {
  const minutes = Math.round(ms / 60_000);
  const [h, m] = [Math.floor(minutes / 60), minutes % 60];
  return [h > 0 ? `${h} h` : "", m > 0 || h === 0 ? `${m} min` : ""].filter((s) => s !== "").join(" ");
}

/** Until when an all-day event is on, `end` being the day after its last,
 * where `day` isn't that. */
function lastDayText(end: string, day: string, fmt: ClockFormat): string | undefined {
  const over = Date.parse(end);
  return over - DAY_MS > Date.parse(day) ? untilText(over, day, fmt, "UTC") : undefined;
}

/** A line for each of `events` not over at `now`, as the card says them on
 * `day` (agendaText's rules). */
function rowsOf(events: readonly AgendaEvent[], now: number | null, day: string, fmt: ClockFormat, zone: string | undefined, titles: boolean): AgendaRow[] {
  const rows: AgendaRow[] = [];
  const timeOf = (at: number): string | null => hoursAndMinutes(new Date(at), fmt, zone) ?? hoursAndMinutes(new Date(at), fmt);
  let whole = 0;
  for (const e of events) {
    if (e.all_day) {
      if (!DAY.test(e.start) || !DAY.test(e.end)) continue;
      // Google's end is the day after the last.
      if (now !== null && e.end <= day) continue;
      whole += 1;
      if (titles) rows.push({ when: "all day", title: e.title, event: e, long: lastDayText(e.end, day, fmt) });
      continue;
    }
    const start = Date.parse(e.start);
    const end = Date.parse(e.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    if (now !== null && end <= now) continue;
    const on = now !== null && start <= now;
    const at = on ? "now" : timeOf(start);
    if (at === null) continue;
    const until = untilText(end, day, fmt, zone);
    const long = on || end - start >= DAY_MS || end <= start ? until : longText(end - start);
    rows.push(titles ? { when: at, title: e.title, event: e, long } : { when: at, title: until, event: e });
  }
  if (whole > 0 && !titles) rows.unshift({ when: "all day", title: whole === 1 ? "1 event" : `${whole} events` });
  return rows;
}

/** The agenda opened: all of today's that he was told of, and the days after
 * it that have something on. */
export interface AgendaMoreText {
  today: AgendaRow[];
  days: { day: string; rows: AgendaRow[] }[];
  /** What there is besides these; null for nothing. */
  rest: string | null;
}

/** The most lines an open agenda has under its days. */
export const AGENDA_LINES = 16;

/** What the agenda has once it is opened: null by an older brain, which
 * tells of today alone, and for another day's. */
export function agendaMoreText(p: AgendaPayload, now: number | null, fmt: ClockFormat = {}, zone?: string, titles = true): AgendaMoreText | null {
  const today = now === null ? null : dayIn(now, zone);
  if (!p.coming || (today !== null && p.day !== today)) return null;
  const by = new Map<string, AgendaEvent[]>([[p.day, []]]);
  for (const e of [...p.events, ...p.coming]) {
    const on = e.all_day ? e.start : dayIn(Date.parse(e.start), zone);
    if (on === null) continue;
    // One that began before today is on today.
    const day = on < p.day ? p.day : on;
    by.set(day, [...(by.get(day) ?? []), e]);
  }
  let room = AGENDA_LINES;
  let over = 0;
  const days = [...by.keys()].sort().map((day) => {
    const all = rowsOf(by.get(day)!, now, day, fmt, zone, titles);
    const rows = all.slice(0, room);
    room -= rows.length;
    over += all.length - rows.length;
    return { day, rows };
  });
  return {
    today: days[0]!.rows,
    days: days.slice(1).filter((d) => d.rows.length > 0).map((d) => ({ ...d, day: dayText(d.day, p.day, fmt) })),
    rest: p.coming_more ? "and more this week" : over > 0 ? `and ${over} more this week` : null,
  };
}

/** A day to come, by its date: "Tomorrow", or "Thu, Dec 31". */
function dayText(day: string, today: string, fmt: ClockFormat): string {
  const at = Date.parse(day);
  if (!Number.isFinite(at)) return day;
  if (at - Date.parse(today) === DAY_MS) return "Tomorrow";
  return formatter(fmt.locale, { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" }).format(new Date(at));
}

export interface InboxText {
  /** How many are unread ("3 unread", "25+ unread"); null for none. */
  count: string | null;
  /** The figure alone, for the seal ("3", "25+"). */
  figure: string | null;
  /** The newest few's subjects, newest first; none where they aren't said. */
  subjects: string[];
  /** What the card says when nothing is unread; null otherwise. */
  empty: string | null;
}

/** The owner's unread post as the card says it: how many (the brain counts
 * to 25, and says when there are as many or more), and the newest three
 * `subjects`, unless those aren't to be said. */
export function inboxText(p: InboxPayload, subjects = true): InboxText {
  if (!(p.unread > 0)) return { count: null, figure: null, subjects: [], empty: "Nothing unread." };
  const figure = `${p.unread}${p.more ? "+" : ""}`;
  return { count: `${figure} unread`, figure, subjects: subjects ? p.subjects.slice(0, 3) : [], empty: null };
}

/** The inbox opened: who each of the newest is from, about what, and when. */
export interface InboxMoreText {
  mail: { sender: string; subject: string; at: string | null }[];
  /** How many there are besides these; null for none. */
  rest: string | null;
}

/** What the inbox has once it is opened: null with nothing unread, by an
 * older brain, which tells of three subjects alone, and where the `subjects`
 * aren't to be said, as who it is from says as much. */
export function inboxMoreText(p: InboxPayload, now: number | null, fmt: ClockFormat = {}, zone?: string, subjects = true): InboxMoreText | null {
  if (!subjects || !(p.unread > 0) || !p.mail?.length) return null;
  const rest = p.unread - p.mail.length;
  return {
    mail: p.mail.map((m) => ({ sender: m.sender || "Unknown sender", subject: m.subject, at: m.at === null ? null : whenText(Date.parse(m.at), now, fmt, zone) })),
    rest: rest > 0 ? `and ${p.more ? "at least " : ""}${rest} more unread` : null,
  };
}

/** How long the last reminder that came stays on the card, for somebody who
 * was away from the PC then. */
export const RANG_MS = 12 * 60 * 60_000;

export interface BellRow {
  /** When it is for, or that it came and when. */
  when: string;
  words: string;
}

export interface BellsText {
  next: BellRow | null;
  /** The last that came, while that is worth saying. */
  last: BellRow | null;
  /** What the card says where the next would be; null when there is one. */
  empty: string | null;
}

/** When something to come is, as the card says it at `now`: its time, with
 * the weekday on another day ("Wed 9:00 AM"), or its day alone from a week
 * on ("Jan 4"). Null when `at` is no time. */
export function whenNext(at: number, now: number | null, fmt: ClockFormat = {}, zone?: string): string | null {
  if (!Number.isFinite(at)) return null;
  const when = new Date(at);
  const time = hoursAndMinutes(when, fmt, zone) ?? hoursAndMinutes(when, fmt);
  const [today, day] = [now === null ? null : dayIn(now, zone), dayIn(at, zone)];
  const days = today && day ? (Date.parse(day) - Date.parse(today)) / DAY_MS : 0;
  if (time === null || days < 1) return time;
  if (days >= 7) return formatter(fmt.locale, { month: "short", day: "numeric", timeZone: zone }).format(when);
  return `${formatter(fmt.locale, { weekday: "short", timeZone: zone }).format(when)} ${time}`;
}

/** His reminders as the card says them at `now`, the brain's time: the next,
 * and the last that came, for `RANG_MS`. Without their `words`, when they are
 * and no more. One whose time has gone by with nothing come of it (he is
 * without his brain, or it is late) is still the next, and was due then. */
export function bellsText(p: BellsPayload, now: number | null, fmt: ClockFormat = {}, zone?: string, words = true): BellsText {
  const said = (b: BellPayload): string => (words ? b.words : b.again ? "One that comes again" : "A reminder");
  const row = (b: BellPayload, when: string | null): BellRow | null => (when === null ? null : { when, words: said(b) });
  const { next, last } = p;
  const at = next ? Date.parse(next.at) : Number.NaN;
  const late = now !== null && now - at >= 60_000;
  const due = next && row(next, late ? whenText(at, now, fmt, zone) : whenNext(at, now, fmt, zone));
  const came = last ? Date.parse(last.at) : Number.NaN;
  const rang = last && !(now !== null && now - came >= RANG_MS) ? row(last, whenText(came, now, fmt, zone)) : null;
  return {
    next: due && (late ? { ...due, when: `due ${due.when}` } : due),
    last: rang && { ...rang, when: `came ${rang.when}` },
    empty: due ? null : rang ? "Nothing more to come." : "Nothing to remind you of.",
  };
}

export interface OmenText {
  name: string;
  /** It lies the wrong way up. */
  reversed: boolean;
  /** The whole of what it says as it lies, and the first of it. */
  says: string;
  short: string;
}

/** The day's card at `now`; null once it is another day's, with no new one
 * in. */
export function omenText(p: OmenPayload, now: number | null, zone?: string): OmenText | null {
  const today = now === null ? null : dayIn(now, zone);
  if (today !== null && p.day !== today) return null;
  return { name: p.name, reversed: p.reversed, says: p.says, short: /^[^.]*\./.exec(p.says)?.[0] ?? p.says };
}

/** How long until `at`, by the minutes the clock's face shows (a begun one
 * whole): to the minute for an hour, to five for three, then to the hour,
 * and from two days on to the day. */
export function inText(at: number, now: number): string {
  const minutes = Math.ceil((at - now) / 60_000);
  if (minutes < 60) return `in ${minutes} min`;
  if (minutes >= 48 * 60) return `in ${Math.round(minutes / (24 * 60))} days`;
  if (minutes >= 180) return `in ${Math.round(minutes / 60)} hours`;
  const fives = Math.round(minutes / 5) * 5;
  const [h, m] = [Math.floor(fives / 60), fives % 60];
  return m === 0 ? `in ${h} h` : `in ${h} h ${m} min`;
}

/** An objective there: its reward taken, waiting to be, or not earned
 * yet. */
export interface TaskText {
  title: string;
  state: "claimed" | "ready" | "open";
  /** How far it is, or what is to be done about it; null where the game
   * gives no number. */
  count: string | null;
  /** Where it is done, when that is against other players. */
  track: string | null;
}

/** How far the game's day or its week is. */
export interface VaultText {
  /** How many of its objectives are done, of how many; null where he can't
   * say, or doesn't yet. */
  pips: { done: number; of: number } | null;
  says: string;
  /** How long until it resets there; null when it has. */
  resets: string | null;
}

export interface TyriaText extends VaultText {
  /** What the card has on it once it is opened: the day's objectives and
   * the week's, or why there are none. Null where he knows no more than the
   * closed card says. */
  more: {
    tasks: TaskText[];
    none: string | null;
    week: VaultText & { tasks: TaskText[]; none: string | null };
  } | null;
}

/** What he says where he can't look at the account. */
const NO_LOOK: Readonly<Record<NonNullable<TyriaPayload["why"]>, string>> = {
  key: "Needs your key: Settings › About you.",
  permission: "Your key lacks “progression”.",
  refused: "ArenaNet refused your key lately.",
};

/** How far a vault is at `now`, and how long is left of its `span`. */
function vaultText(v: Pick<TyriaPayload, "done" | "of" | "claimed" | "resets_at">, now: number | null, span: "day" | "week"): VaultText {
  const reset = Date.parse(v.resets_at);
  const left = now === null ? Number.NaN : reset - now;
  if (left <= 0) return { pips: null, says: `A new ${span} there. He hasn't looked yet.`, resets: null };
  const pips = { done: Math.min(v.done, v.of), of: v.of };
  const says = v.claimed ? "The vault is claimed." : v.of > 0 && v.done >= v.of ? "Done, not claimed yet." : `${pips.done} of ${v.of} done`;
  return { pips, says, resets: Number.isFinite(left) ? `resets ${inText(reset, now!)}` : null };
}

/** What is to be claimed first, then what is to be done, then the rest. */
const TASKS_IN: readonly TaskText["state"][] = ["ready", "open", "claimed"];
/** The game's other tracks say no more than their objectives do. */
const AGAINST: readonly string[] = ["PvP", "WvW"];

/** The objectives in that order, and in the game's own among those alike. */
function tasksText(all: readonly TyriaObjective[]): TaskText[] {
  const tasks = all.map((o): TaskText => {
    const state = o.claimed ? "claimed" : o.of > 0 && o.now >= o.of ? "ready" : "open";
    const count = state === "claimed" ? "done" : state === "ready" ? "claim it" : o.of > 0 ? `${o.now}/${o.of}` : null;
    return { title: o.title, state, count, track: o.track !== null && AGAINST.includes(o.track) ? o.track : null };
  });
  return TASKS_IN.flatMap((state) => tasks.filter((t) => t.state === state));
}

/** Why there are no objectives of the `span` to show: he hasn't looked at a
 * new one, which its line says; else they haven't logged in since it began. */
const noTasks = (v: VaultText, tasks: readonly TaskText[], span: "day" | "week"): string | null =>
  v.pips === null || tasks.length > 0 ? null : `Log in there to see ${span === "day" ? "today" : "this week"}'s.`;

/** The game's day at `now`, how far its vault is and how long is left of it;
 * and, for the card once opened, its objectives and the week's. */
export function tyriaText(p: TyriaPayload, now: number | null): TyriaText {
  const day = vaultText(p, now, "day");
  if (p.why && day.pips) return { pips: null, says: NO_LOOK[p.why], resets: day.resets, more: null };
  // An older brain tells of the day alone, and only how far it is.
  if (p.why || !p.daily) return { ...day, more: null };
  const tasks = day.pips ? tasksText(p.daily) : [];
  const week: VaultText = p.week ? vaultText(p.week, now, "week") : { pips: null, says: "The week couldn't be read just now.", resets: null };
  const weeks = p.week && week.pips ? tasksText(p.week.objectives) : [];
  return { ...day, more: { tasks, none: noTasks(day, tasks, "day"), week: { ...week, tasks: weeks, none: noTasks(week, weeks, "week") } } };
}
