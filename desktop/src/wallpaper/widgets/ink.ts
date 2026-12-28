/**
 * Ink that dries (plan 28, F13): what is new on the cards since they were
 * last told, so each has a mark beside it for a few seconds. By the fact, not
 * the card: a new event, a new subject, his note, the last exchange, the
 * weather when it is another. Figures that move of themselves aren't news,
 * nor what only comes into view: an event the brain left out before, or a
 * mail under one that has been read.
 *
 * Pure: mount.tsx keeps the time.
 */
import { isWidgetPayload, type AgendaPayload, type DeskPayload, type InboxPayload } from "../../shared/protocol";
import type { WidgetName } from "./layout";

/** How long a mark is whole, and how long it is an outline after that,
 * before it goes. */
export const WET_MS = 3000;
export const DRYING_MS = 3000;

/** How dry each new fact's mark is, by the fact. */
export type Ink = ReadonlyMap<string, "wet" | "drying">;

/** The facts, by name. An event is itself by what and when it is, and a mail
 * by its subject. */
export const WEATHER = "weather";
export const NOTE = "note";
export const EXCHANGE = "exchange";
export const eventKey = (e: { title: string; start: string; end: string }): string => `event ${e.start} ${e.end} ${e.title}`;
export const mailKey = (subject: string): string => `mail ${subject}`;

const deskNews = (was: DeskPayload, is: DeskPayload): string[] => [
  ...(is.note && (is.note.at !== was.note?.at || is.note.text !== was.note.text) ? [NOTE] : []),
  ...(is.last && is.last.at !== was.last?.at ? [EXCHANGE] : []),
];

function agendaNews(was: AgendaPayload, is: AgendaPayload): string[] {
  // Another day's are all new, which says nothing.
  if (was.day !== is.day) return [];
  const known = new Set(was.events.map(eventKey));
  // Past the last it was told of, one may have been there all along.
  const last = was.more ? Math.max(...was.events.map((e) => Date.parse(e.start))) : Number.POSITIVE_INFINITY;
  return is.events.filter((e) => !known.has(eventKey(e)) && !(Date.parse(e.start) > last)).map(eventKey);
}

function inboxNews(was: InboxPayload, is: InboxPayload): string[] {
  // The newest first: as many of them as there are more unread than before,
  // down to the first that was there. Past the brain's count, by that alone.
  const more = is.more ? Number.POSITIVE_INFINITY : is.unread - was.unread;
  const old = is.subjects.findIndex((s) => was.subjects.includes(s));
  return is.subjects.slice(0, Math.max(0, Math.min(more, old < 0 ? is.subjects.length : old))).map(mailKey);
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
    default:
      return [];
  }
}
