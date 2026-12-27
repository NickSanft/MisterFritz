/**
 * What he said (plans/22-desktop-ux-research.md, R3), his page's half:
 * each turn as it ends, each note in his voice, and each reminder as it
 * comes, reported to the shell, which keeps the last twenty in memory for
 * the What he said window. The page can be made again; the shell's list
 * outlives it.
 *
 * Reported: a turn of the brain's as it ends (answered, failed, Never
 * mind'd, or the link lost), or as a new one takes its place before it
 * ended (cut off); a note (a refused box, the shell's words, a tip). Not: the
 * tour's lines, a press that heard nothing (no clip sent, or one the brain
 * heard nothing in), nor a reminder shown (reported as it came, so one
 * missed while he was put away is there too).
 */
import { invoke } from "@tauri-apps/api/core";
import { isLocal, NOTE_PREFIX, type TurnEvent, type TurnView } from "./state";

/** The shell's command, and its argument's key (wire.fixture.json). */
export const SAID_CMD = "avatar_said";
export const saidArgs = (said: Report) => ({ said });

export type Kind = "turn" | "note" | "reminder";

/** One entry, as the shell reads it (`said::Report`). */
export interface Report {
  kind: Kind;
  asked: string | null;
  reply: string;
  apology: string | null;
  notices: string[];
  cut: boolean;
  pictures: number;
}

const report = (kind: Kind, more: Partial<Report>): Report => ({
  kind,
  asked: null,
  reply: "",
  apology: null,
  notices: [],
  cut: false,
  pictures: 0,
  ...more,
});

/** A turn of the brain's: one the shell numbers, not the page's own (a
 * press, a note, a reminder shown, the tour). */
const brains = (turnId: string | null): boolean => turnId !== null && !isLocal(turnId);

/** Turn `v` as an entry, `cut` when it didn't end by itself. */
const turnOf = (v: TurnView, cut: boolean): Report =>
  report("turn", {
    asked: v.asked ?? v.heard,
    reply: v.reply,
    apology: v.apology,
    notices: [...v.notices],
    cut: cut || v.interrupted,
    pictures: v.pictures,
  });

/** Whether `v` has anything to read: something asked or heard, or his
 * reply. An apology alone isn't (a press the brain heard nothing in, or
 * the link lost before it heard anything). */
const readable = (v: TurnView): boolean => v.reply.trim() !== "" || (v.asked ?? v.heard ?? "").trim() !== "";

/** What to report as the turn moved from `was` to `now` on `e`: nothing,
 * mostly. Pure. */
export function reportsFor(was: TurnView, now: TurnView, e: TurnEvent): Report[] {
  if (now === was) return [];
  const out: Report[] = [];
  // Put aside before it ended, by a new question, a press, or Never mind's
  // note: what it had said so far is kept.
  if (now.turnId !== was.turnId && !was.ended && brains(was.turnId) && readable(was)) out.push(turnOf(was, true));
  const ended = now.ended && (!was.ended || now.turnId !== was.turnId);
  if (!ended || now.turnId === null) return out;
  if (brains(now.turnId)) {
    if (readable(now)) out.push(turnOf(now, e.kind === "dismissed" || e.kind === "lost"));
  } else if (now.turnId.startsWith(NOTE_PREFIX) && (now.apology !== null || now.reply !== "")) {
    out.push(report("note", { reply: now.reply, apology: now.apology }));
  }
  return out;
}

/** A note his bubble doesn't show. */
export const noteReport = (text: string): Report => report("note", { reply: text });

/** A reminder, as it came. */
export const reminderReport = (text: string): Report => report("reminder", { reply: text });

type Call = (cmd: string, args: Record<string, unknown>) => Promise<unknown>;

/** Sends what the page reports, one at a time, in order: one the shell
 * refused, or that didn't arrive, is let go (his words are never kept on
 * the page). */
export class SaidSender {
  private last: Promise<unknown> = Promise.resolve();

  constructor(private readonly call: Call = invoke) {}

  send(r: Report): Promise<unknown> {
    this.last = this.last.then(() => this.call(SAID_CMD, saidArgs(r))).catch(() => undefined);
    return this.last;
  }
}
