/**
 * What he said's words (R3): each entry as it is shown and as it is
 * copied. Pure.
 */
import { plainText } from "../avatar/bubble";
import type { Entry } from "./api";

export const TITLE = "What he said";
export const EMPTY = "Nothing yet. What he says to you here is kept, the last twenty, until he quits.";
export const CUT = "Cut off";
export const COPY = "Copy";
export const COPIED = "Copied";

/** The time it was kept, as the clock reads: "3:05 PM". */
export function timeOf(at: number, locale?: string, timeZone?: string): string {
  return new Date(at).toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit", ...(timeZone === undefined ? {} : { timeZone }) });
}

/** Who spoke first, if anyone: the person, or his reminder. */
export function kindOf(e: Entry): string | null {
  if (e.kind === "reminder") return "Reminder";
  if (e.kind === "note") return "A note";
  return null;
}

/** His words as the bubble showed them, Markdown's marks taken out, but
 * each link's whole address after its words, to open or copy. */
export const replyOf = (e: Entry): string => plainText(e.reply, "address").trim();

/** A run of text, or a web link in it. */
export type Piece = string | { url: string };

/** An http or https address, to a space, a quote, angle brackets or a
 * backslash (a "/" to a browser, so what follows isn't the host). */
const URL_RUN = /https?:\/\/[^\s<>"\\]+/gi;
/** What ends a sentence, not an address. */
const TRAILING = new Set([".", ",", ";", ":", "!", "?", "'"]);

const count = (s: string, c: string): number => s.split(c).length - 1;

/** `url` without what a sentence put after it: a full stop, a comma, a
 * bracket it didn't open ("(see https://a.example/x)."). */
function trimmed(url: string): string {
  let u = url;
  for (;;) {
    const last = u.at(-1) ?? "";
    if (TRAILING.has(last) || (last === ")" && count(u, ")") > count(u, "(")) || (last === "]" && count(u, "]") > count(u, "["))) u = u.slice(0, -1);
    else return u;
  }
}

/** `text` as runs of text and the web links in it, in order. Pure. */
export function piecesOf(text: string): Piece[] {
  const out: Piece[] = [];
  let at = 0;
  for (const m of text.matchAll(URL_RUN)) {
    const url = trimmed(m[0]);
    if (!/^https?:\/\/[^/?#]/i.test(url)) continue;
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push({ url });
    at = m.index + url.length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

/** What his tools said they were doing, and the pictures he showed. */
export function asideOf(e: Entry): string | null {
  const parts = [...e.notices];
  if (e.pictures > 0) parts.push(e.pictures === 1 ? "1 picture" : `${e.pictures} pictures`);
  return parts.length === 0 ? null : parts.join(" · ");
}

/** The entry as text, for the clipboard. */
export function copyOf(e: Entry): string {
  const lines: string[] = [];
  if (e.asked) lines.push(`You: ${e.asked}`);
  const said = [replyOf(e), e.apology ?? ""].filter((s) => s.trim() !== "").join("\n\n");
  if (said !== "") lines.push(e.kind === "reminder" ? `Reminder: ${said}` : `Fritz: ${said}${e.cut ? ` (${CUT.toLowerCase()})` : ""}`);
  return lines.join("\n");
}
