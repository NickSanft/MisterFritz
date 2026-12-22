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

/** His words as the bubble showed them, Markdown's marks taken out. */
export const replyOf = (e: Entry): string => plainText(e.reply).trim();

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
