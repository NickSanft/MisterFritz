/**
 * His words for a screen reader (plans/22-desktop-ux-research.md, R34), his
 * page's half: what his bubble says as a turn ends, once and never as it
 * comes in, handed to the shell, which has Windows tell whoever reads the
 * screen (announce.rs). Nothing on this page can: its window is never in
 * front, and a screen reader passes over a page's own live region then.
 *
 * Told: an answer, his apology, a note or a tip, why he won't hear one
 * more thing while he answers, his line at each step of the tour (its panel
 * reads its own words, not his), and a reminder as it is shown (not as it
 * comes: kept for the owner's return, or for his quiet to end, it is told
 * with the bubble; nor again when its bubble, still up, says when it came).
 * And, as Arrange begins, that he is being arranged, and the way out of it.
 * That the note he left is behind a window goes with the answer, or by
 * itself when that has gone before it.
 *
 * Not told: what he says aloud himself, two voices at once being no use to
 * anyone, unless his voice then fails him; a turn Never mind ended; and why
 * a second press is refused while he listens, into the microphone.
 */
import { invoke } from "@tauri-apps/api/core";
import { BEHIND, bubbleText } from "./BubbleView";
import { plainText } from "./bubble";
import { isLocal, isReminder, type TurnEvent, type TurnView } from "./state";

/** The shell's command, and its arguments' keys (wire.fixture.json). */
export const ANNOUNCE_CMD = "avatar_announce";
export const announceArgs = (words: string, logged: boolean) => ({ words, logged });

/** The most of an answer told, in characters: some two minutes of it. */
export const TOLD_MAX = 2_000;
export const THE_REST = "The rest is in What he said.";

/** Told as Arrange begins, as its card (avatar.html) says it: he has the
 * keyboard then, and Esc gives it back. */
export const ARRANGE_TOLD = "Arranging Fritz: drag to move, corner to resize, Esc to set him down.";

export interface Announcement {
  words: string;
  /** *What he said* has it as this is told: in front, it reads it itself. */
  logged: boolean;
}

export interface Told {
  /** He says the answer aloud. */
  aloud: boolean;
  /** The turn went to *What he said* as it ended. */
  reported: boolean;
}

/** `text`, cut after a word, and where the rest is, if there is too much. */
function short(text: string): string {
  const all = [...text];
  if (all.length <= TOLD_MAX) return text;
  const cut = all.slice(0, TOLD_MAX).join("");
  const word = Math.max(cut.lastIndexOf(" "), cut.lastIndexOf("\n"));
  return `${cut.slice(0, word >= cut.length / 2 ? word : undefined).trimEnd()}… ${THE_REST}`;
}

/** What to tell as the turn moved from `was` to `now` on `e`: nothing,
 * mostly. Pure. */
export function announcementFor(was: TurnView, now: TurnView, e: TurnEvent, { aloud, reported }: Told): Announcement | null {
  // A refusal over a reply he is still giving: it shows there as a notice.
  if (e.kind === "unheard" && !now.ended) return isLocal(now.turnId) ? null : { words: `Fritz: ${e.why}`, logged: false };
  if (e.kind === "behind" && now.ended) return { words: `Fritz: ${BEHIND}.`, logged: false };
  if (!now.ended || (was.ended && was.turnId === now.turnId)) return null;
  // The tour's lines are told as they are said, or not (`line`).
  if (e.kind === "dismissed" || e.kind === "tour" || (e.kind === "reminder" && e.again)) return null;
  const b = bubbleText(now);
  const said = [aloud ? "" : short(b.body.trim()), b.apology ?? ""];
  const words = [b.note === null ? "" : `${b.note}.`, ...said].filter((s) => s !== "").join(" ");
  if (words === "") return null;
  const reminder = isReminder(now.turnId);
  const who = reminder && b.note === null ? "A reminder from Fritz" : "Fritz";
  // One given late, or with others, came to What he said a while ago.
  return { words: `${who}: ${words}`, logged: reminder ? b.note === null : reported };
}

/** Tells each, and keeps what he says aloud, for if his voice fails him. */
export class Teller {
  private owed: { turnId: string; all: Announcement } | null = null;

  constructor(private readonly tell: (a: Announcement) => unknown) {}

  /** The turn moved from `was` to `now` on `e`. */
  moved(was: TurnView, now: TurnView, e: TurnEvent, told: Told): void {
    if (now.turnId !== was.turnId) this.owed = null;
    const a = announcementFor(was, now, e, told);
    if (a !== null) this.tell(a);
    // Never in place of an answer he is still saying.
    const all = told.aloud && e.kind !== "behind" ? announcementFor(was, now, e, { ...told, aloud: false }) : null;
    if (all !== null && now.turnId !== null) this.owed = { turnId: now.turnId, all };
  }

  /** His line for a step of the tour, `aloud` or not. */
  line(turnId: string, text: string, aloud: boolean): void {
    const all = { words: `Fritz: ${plainText(text)}`, logged: false };
    this.owed = aloud ? { turnId, all } : null;
    if (!aloud) this.tell(all);
  }

  /** What he was saying aloud wasn't all heard, though nobody stopped him:
   * all of it is told, once. */
  unsaid(turnId: string | null): void {
    if (this.owed === null || this.owed.turnId !== turnId) return;
    const { all } = this.owed;
    this.owed = null;
    this.tell(all);
  }
}

/** Told by the shell. One it couldn't is let go: his bubble has it, and
 * What he said. */
export async function announce(a: Announcement, call: typeof invoke = invoke): Promise<void> {
  try {
    await call(ANNOUNCE_CMD, announceArgs(a.words, a.logged));
  } catch (e) {
    console.warn("avatar: a screen reader couldn't be told what he said", e);
  }
}
