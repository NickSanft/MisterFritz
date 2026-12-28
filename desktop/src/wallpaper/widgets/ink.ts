/**
 * Ink that dries (plan 28, F13): what is new on the cards since they were
 * last told, so each has a mark beside it for a few seconds. By the fact, not
 * the card: a new event, a new subject, his note, the last exchange, the
 * weather when it is another, a reminder that has come. Figures that move of themselves aren't news,
 * nor what only comes into view: an event the brain left out before, or a
 * mail under one that has been read.
 *
 * Pure: mount.tsx keeps the time.
 */
import { isWidgetPayload, type AgendaPayload, type BellsPayload, type DeskPayload, type InboxPayload } from "../../shared/protocol";
import type { WidgetName } from "./layout";

/** How long a mark is whole, and how long it is an outline after that,
 * before it goes. */
export const WET_MS = 3000;
export const DRYING_MS = 3000;

/** How dry each new fact's mark is, by the fact. */
export type Ink = ReadonlyMap<string, "wet" | "drying">;

/** The facts, by name. An event is itself by what and when it is; a mail by
 * its subject, and how many under it on the card have the same. */
export const WEATHER = "weather";
export const NOTE = "note";
export const EXCHANGE = "exchange";
export const RANG = "rang";
export const eventKey = (e: { title: string; start: string; end: string }): string => `event ${e.start} ${e.end} ${e.title}`;
export const mailKeys = (subjects: readonly string[]): string[] =>
  subjects.map((s, i) => `mail ${subjects.slice(i + 1).filter((o) => o === s).length} ${s}`);

const deskNews = (was: DeskPayload, is: DeskPayload): string[] => [
  ...(is.note && (is.note.at !== was.note?.at || is.note.text !== was.note.text) ? [NOTE] : []),
  ...(is.last && is.last.at !== was.last?.at ? [EXCHANGE] : []),
];

const bellsNews = (was: BellsPayload, is: BellsPayload): string[] => (is.last && is.last.at !== was.last?.at ? [RANG] : []);

function agendaNews(was: AgendaPayload, is: AgendaPayload): string[] {
  // Another day's are all new, which says nothing.
  if (was.day !== is.day) return [];
  const known = new Set(was.events.map(eventKey));
  // From the last it was told of on, one may have been there all along.
  const last = was.more ? Math.max(...was.events.map((e) => Date.parse(e.start))) : Number.POSITIVE_INFINITY;
  return is.events.filter((e) => !known.has(eventKey(e)) && !(Date.parse(e.start) >= last)).map(eventKey);
}

/** Whether `is`, but for its first `fresh`, can be what is left of `was`
 * with none come: the mails there were, in their order, less some read, and
 * after them ones too old to have been told of before. */
function leftOf(was: InboxPayload, is: InboxPayload, fresh: number): boolean {
  let at = 0;
  let gone = 0;
  for (const s of is.subjects.slice(fresh)) {
    const i = was.subjects.indexOf(s, at);
    const next = i < 0 ? was.subjects.length : i;
    gone += next - at;
    at = i < 0 ? next : next + 1;
  }
  // An older one stands under all that there were: so none of those is
  // under it, and it was told of only once they were gone.
  const old = is.subjects.slice(fresh).findIndex((s) => !was.subjects.includes(s));
  if (old >= 0 && is.subjects.slice(fresh + old).some((s) => was.subjects.includes(s))) return false;
  // Past the brain's count, nobody knows how many went.
  return was.more || is.unread - was.unread <= fresh - gone;
}

function inboxNews(was: InboxPayload, is: InboxPayload): string[] {
  // The newest first: the fewest of them that must have come since.
  let fresh = 0;
  while (fresh < is.subjects.length && !leftOf(was, is, fresh)) fresh += 1;
  // Not one that was there, though, nor any under it: an older mail that is
  // unread again is among them, and nobody told where.
  const had = mailKeys(was.subjects);
  const news = mailKeys(is.subjects).slice(0, fresh);
  const there = news.findIndex((k) => had.includes(k));
  return there < 0 ? news : news.slice(0, there);
}

/** What `is` has that `was`, the same widget's last word, had not; nothing by
 * a first word, or one that can't be read. */
export function newsIn(name: WidgetName, was: unknown, is: unknown): string[] {
  switch (name) {
    case "weather":
      return isWidgetPayload(name, was) && isWidgetPayload(name, is) && was.code !== is.code ? [WEATHER] : [];
    case "desk":
      return isWidgetPayload(name, was) && isWidgetPayload(name, is) ? deskNews(was, is) : [];
    case "agenda":
      return isWidgetPayload(name, was) && isWidgetPayload(name, is) ? agendaNews(was, is) : [];
    case "inbox":
      return isWidgetPayload(name, was) && isWidgetPayload(name, is) ? inboxNews(was, is) : [];
    case "bells":
      return isWidgetPayload(name, was) && isWidgetPayload(name, is) ? bellsNews(was, is) : [];
    default:
      return [];
  }
}
