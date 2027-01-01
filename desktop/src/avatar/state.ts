/**
 * The turn the speech bubble shows, as a pure reducer: the page's one view
 * of a conversation with the brain, moved on by what the owner asks and
 * what the brain sends (companion_api.py's rules, plan 14 build § 2.2).
 *
 * - Asking switches the view to the new turn at once. Anything later for
 *   another turn is ignored: after a barge-in, the cancelled turn's last
 *   tokens and its done still arrive, and must not show.
 * - A token adds to the reply, or replaces it when it restarts (the model
 *   began its answer again after a tool).
 * - Progress (a tool's notice) shows the latest only, until the turn ends.
 *   What he does meanwhile (its `act`) is kept for his body until his next
 *   words, or the turn's end. A notice that gives him nothing to do leaves
 *   him at it: several tools may have been called at once, and their
 *   notices all come before the first is run. The bubble doesn't show it:
 *   no new revision.
 * - Done ends the turn with the whole reply, which supersedes the tokens.
 *   An interrupted reply carries the brain's " [interrupted]" mark: it is
 *   taken off and shown as a note instead. Pictures are counted, never kept
 *   (each can be megabytes of data: URL).
 * - An error for the shown turn ends it with Fritz's apology, the reply so
 *   far kept. An error for no turn is not shown.
 * - The link lost mid-turn ends it with an apology of the page's own: the
 *   brain sends nothing more for a turn once its socket is gone. A
 *   listening turn is left to its clip, whose outcome ends it.
 * - What the brain heard (`stt`, a spoken turn's) is kept to show over
 *   the reply, until the next turn (PR 10).
 * - His mood (`mood`, PR 11) is kept for his face, the newest standing,
 *   until the next turn. The bubble doesn't show it: no new revision.
 * - A tool that places something on a card (the act `place`, plan 18 M7)
 *   has the card kept for his hop (hop.ts) until the next turn. Not shown
 *   either. That the note is on his desk's card behind a window (`behind`,
 *   plan 22 R28) is: the shell has looked, once the card has it.
 * - Push-to-talk (PR 8): listening is a turn of its own, under a local id
 *   (its press's number) no brain frame carries, until the clip is sent and
 *   the brain's turn (`asked`) takes its place, with what he has to say of
 *   the clip (`clip`: that it was as much as he can take in, or too quiet;
 *   plan 22, R32). Unheard (the clip came to
 *   nothing, or the brain couldn't hear) ends its own press's listening
 *   turn with why, never another press's (a refusal, which is always a
 *   newer press's, is the listening turn's notice); over a reply the brain
 *   is still giving it is that reply's notice, the reply kept; with
 *   nothing running it shows on its own. Thrown away by the owner, it ends
 *   its own listening turn with a word of his, no apology, and is nothing
 *   to any other.
 * - A reminder that has fired (reminders.ts, which says when it may show) is
 *   a turn of the page's own too, over as it begins: what he says is its
 *   reply, and he looks at his watch. Never over a turn that is still on.
 * - A step of the tour (tour.ts, plans/20-demo-tour.md) is one as well, over
 *   as it begins: his line is its reply; what he does the tour says. Never
 *   over a turn that is still on either.
 * - A tip (tips.ts), how to reach him, is a note of the page's own, over
 *   as it begins, and never over a turn that is still on.
 * - Never mind (plan 22, R15) ends the brain's turn shown where it stands,
 *   the reply so far kept for the bubble's going; the page cancels it with
 *   the brain. A listening turn is its press's to end, and is left as it is.
 *
 * `revision` changes whenever what the bubble shows changes, and only then,
 * so the page writes and measures text only when it must.
 */
import type { MoodName, ServerFrame, TurnState } from "../shared/protocol";
import { workOf, type ActName } from "./acts";
import type { Heard } from "./hearing";
import { REMINDER_PREFIX, type Given } from "./reminders";
import { TOUR_PREFIX } from "./tour";

export type Phase = TurnState;

/** What the clip a turn was asked with was like. */
export interface ClipView {
  /** It was cut off at the longest he can take in at once. */
  full: boolean;
  heard: Heard;
}

export interface TurnView {
  /** The turn shown; null before the first. */
  turnId: string | null;
  phase: Phase;
  reply: string;
  progress: string | null;
  apology: string | null;
  pictures: number;
  /** How many of them the shell kept in Pictures › Mister Fritz (plan 22,
   * R33), once it has said; null until then. */
  kept: number | null;
  interrupted: boolean;
  /** What the brain heard the owner say, for a spoken turn (its `stt`). */
  heard: string | null;
  /** What was typed, for a turn asked so (What he said, R3). */
  asked: string | null;
  /** The clip it was asked with, for a turn asked aloud. */
  clip: ClipView | null;
  /** The brain heard nothing in that clip. */
  silent: boolean;
  /** What his tools said they were doing, each once, the first eight. */
  notices: readonly string[];
  /** His mood for the reply, the newest the brain told (its `mood`). */
  mood: MoodName | null;
  /** What he does while a tool runs, or for a reminder. */
  act: ActName | null;
  /** The card a tool of this turn places something on, the newest. */
  place: string | null;
  /** When a reminder came, if that was a while ago. */
  late: string | null;
  /** How many reminders it gathers: more than one, while you were away
   * (plan 22, R13), or while he kept quiet (R16); and how many of those
   * come after it, as there was no room for them. */
  gathered: number;
  more: number;
  /** Those waited for his quiet to end. */
  quieted: boolean;
  /** The note this turn left is on his desk's card, behind a window. */
  behind: boolean;
  /** Over: done, failed or lost. */
  ended: boolean;
  revision: number;
}

export type TurnEvent =
  | { kind: "asked"; turnId: string; text?: string; clip?: ClipView }
  | { kind: "frame"; frame: ServerFrame }
  | { kind: "lost" }
  | { kind: "listening"; press: number }
  | { kind: "unheard"; why: string; press?: number; thrown?: boolean }
  | ({ kind: "reminder" } & Given)
  | { kind: "tour"; turnId: string; text: string }
  | { kind: "tip"; text: string }
  | { kind: "dismissed" }
  | { kind: "kept"; turnId: string; kept: number }
  | { kind: "behind"; turnId: string };

/** A turn the page made itself, not the brain's: no frame's id is ever
 * one, since the brain's are UUIDs. A press's listening turn, a notice of
 * why something went unheard or a tip, a reminder, or a step of the tour. */
export const PRESS_PREFIX = "ptt-";
export const NOTE_PREFIX = "note-";
export const isLocal = (turnId: string | null): boolean =>
  turnId !== null && [PRESS_PREFIX, NOTE_PREFIX, REMINDER_PREFIX, TOUR_PREFIX].some((p) => turnId.startsWith(p));
export const isReminder = (turnId: string | null): boolean => turnId !== null && turnId.startsWith(REMINDER_PREFIX);
/** The press a listening turn is for, or null. */
export function pressOf(turnId: string | null): number | null {
  if (turnId === null || !turnId.startsWith(PRESS_PREFIX)) return null;
  const n = Number(turnId.slice(PRESS_PREFIX.length));
  return Number.isSafeInteger(n) && n > 0 ? n : null;
}

export const INITIAL: TurnView = Object.freeze({
  turnId: null,
  phase: "idle",
  reply: "",
  progress: null,
  apology: null,
  pictures: 0,
  kept: null,
  interrupted: false,
  heard: null,
  asked: null,
  clip: null,
  silent: false,
  notices: Object.freeze([]) as readonly string[],
  mood: null,
  act: null,
  place: null,
  late: null,
  gathered: 0,
  more: 0,
  quieted: false,
  behind: false,
  ended: true,
  revision: 0,
});

/** What he says when the link drops mid-reply (the brain's own register). */
export const LOST_APOLOGY =
  "Forgive me, sir: I lost my connection to the house mid-reply. I'll be with you again directly.";

/** The brain's mark on a reply cut short (mister_fritz.INTERRUPTED_MARK). */
export const INTERRUPTED_MARK = " [interrupted]";

/** The fields the bubble shows: a change to any of them is a new revision. */
const SHOWN = ["turnId", "reply", "progress", "apology", "pictures", "kept", "interrupted", "heard", "behind", "ended"] as const;

function next(v: TurnView, change: Partial<TurnView>): TurnView {
  const out = { ...v, ...change };
  const shown = SHOWN.some((k) => out[k] !== v[k]);
  if (!shown && out.phase === v.phase && out.mood === v.mood && out.act === v.act && out.place === v.place) return v;
  return shown ? { ...out, revision: v.revision + 1 } : out;
}

/** `text` without the interrupted mark (a reply cut before a word is the
 * mark alone, trimmed). */
function unmarked(text: string): string {
  if (text.endsWith(INTERRUPTED_MARK)) return text.slice(0, -INTERRUPTED_MARK.length);
  return text === INTERRUPTED_MARK.trim() ? "" : text;
}

/** An apology fit for the bubble: fritz_error writes Markdown's backticks
 * round its ref ("(ref `abcd1234`)"), which the bubble doesn't render. */
export function apologyText(s: string): string {
  return s.replace(/`/g, "");
}

/** The turn to cancel before asking anew (a barge-in): the one shown, if it
 * hasn't ended and is the brain's (a listening turn is the page's own). */
export function cancelFirst(v: TurnView): string | null {
  return v.turnId !== null && !v.ended && !isLocal(v.turnId) ? v.turnId : null;
}

export function reduce(v: TurnView, e: TurnEvent): TurnView {
  switch (e.kind) {
    case "asked":
      return { ...INITIAL, turnId: e.turnId, asked: e.text ?? null, clip: e.clip ?? null, phase: "thinking", ended: false, revision: v.revision + 1 };
    case "lost":
      if (v.turnId === null || v.ended || isLocal(v.turnId)) return v;
      return next(v, { apology: LOST_APOLOGY, progress: null, act: null, phase: "idle", ended: true });
    case "listening":
      return { ...INITIAL, turnId: `${PRESS_PREFIX}${e.press}`, phase: "listening", ended: false, revision: v.revision + 1 };
    case "unheard":
      if (e.thrown) {
        const its = !v.ended && e.press !== undefined && pressOf(v.turnId) === e.press;
        return its ? next(v, { reply: e.why, progress: null, phase: "idle", ended: true }) : v;
      }
      // A reply the brain is still giving is kept: why is its notice.
      if (!v.ended && !isLocal(v.turnId)) return next(v, { progress: e.why });
      if (!v.ended) {
        // Only its own press's outcome ends a listening turn. A refusal
        // carries no press: it is always a newer press's, shown as a notice
        // while this one listens; another press's outcome isn't shown at all.
        const listening = pressOf(v.turnId);
        if (listening !== null && e.press === undefined) return next(v, { progress: e.why });
        if (listening !== null && listening !== e.press) return v;
        return next(v, { apology: e.why, progress: null, phase: "idle", ended: true });
      }
      return {
        ...INITIAL,
        turnId: `${NOTE_PREFIX}${v.revision + 1}`,
        apology: e.why,
        revision: v.revision + 1,
      };
    case "reminder":
      if (!v.ended) return v;
      return { ...INITIAL, turnId: `${REMINDER_PREFIX}${e.id}`, reply: e.text, late: e.late, gathered: e.count, more: e.more, quieted: e.quiet, act: "watch", revision: v.revision + 1 };
    case "tour":
      if (!v.ended) return v;
      return { ...INITIAL, turnId: e.turnId, reply: e.text, revision: v.revision + 1 };
    case "tip":
      if (!v.ended) return v;
      return { ...INITIAL, turnId: `${NOTE_PREFIX}${v.revision + 1}`, reply: e.text, revision: v.revision + 1 };
    case "dismissed":
      if (v.ended || pressOf(v.turnId) !== null) return v;
      return next(v, { progress: null, act: null, phase: "idle", ended: true });
    case "kept":
      // Its own turn's, once it has pictures; another's is no matter.
      if (e.turnId !== v.turnId || v.pictures === 0) return v;
      return next(v, { kept: Math.max(0, Math.min(v.pictures, e.kept)) });
    case "behind":
      return e.turnId === v.turnId ? next(v, { behind: true }) : v;
    case "frame":
      return frame(v, e.frame);
  }
}

/** The most tool notices a turn keeps, for What he said. */
export const NOTICES_KEPT = 8;

/** `notices` with `text` after them, unless it is there already, blank,
 * or there are enough. How far he is ("(part 2 of 5)") is no notice of its
 * own. */
function noted(notices: readonly string[], text: string): readonly string[] {
  const t = text.trim().replace(/ \(part \d+ of \d+\)$/, "");
  return t === "" || notices.includes(t) || notices.length >= NOTICES_KEPT ? notices : [...notices, t];
}

/** The card a tool's notice says it places something on, if it does. */
function placeOf(f: { act?: string | null; card?: string | null }): string | null {
  return f.act === "place" && typeof f.card === "string" && f.card !== "" ? f.card : null;
}

function frame(v: TurnView, f: ServerFrame): TurnView {
  if (!("turn_id" in f) || f.turn_id === null || f.turn_id !== v.turnId) return v;
  if (f.type === "state") return next(v, { phase: f.state });
  if (v.ended) return v;
  switch (f.type) {
    case "token":
      return next(v, { reply: f.restart ? f.delta : v.reply + f.delta, act: null });
    case "progress":
      return next(v, { progress: f.text, notices: noted(v.notices, f.text), act: workOf(f.act) ?? v.act, place: placeOf(f) ?? v.place });
    case "stt":
      return next(v, { heard: f.text });
    case "mood":
      return next(v, { mood: f.mood });
    case "done":
      return next(v, {
        reply: f.interrupted ? unmarked(f.text) : f.text,
        interrupted: f.interrupted,
        pictures: f.images.length,
        progress: null,
        act: null,
        phase: "idle",
        ended: true,
      });
    case "error":
      return next(v, { apology: apologyText(f.text), silent: f.silent === true, progress: null, act: null, phase: "idle", ended: true });
    default:
      return v;
  }
}
