/**
 * The tour's panel (plans/20-demo-tour.md, T3): what it shows for a step,
 * and what its keys do. Pure; the panel's page draws it.
 *
 * - **The caption** is the step's own. Where it has none, its places stand
 *   in, by name, each marked on or in Settings where Fritz knows (he runs
 *   the brain). The
 *   study's is each card's own as it is rung, and none between. One that
 *   can't be shown says why instead (plan 22, R30), and is tried again by
 *   *Try again* where that may mend it.
 * - **The dots**: one a step, those done, the one on, and those to come;
 *   a click goes to it.
 * - **The keys:** → or Enter for next, ← for back, Space to pause or go on,
 *   Esc to stop. Not with Ctrl, Alt or the Windows key, nor a key held down
 *   (one press, one step), and Enter or Space on one of its buttons or its
 *   toggle is that control's own.
 */
import { TOUR, fallbackCaption, type TourStep, type Why } from "../shared/tour";

/** What the panel asks the shell to do; `go` names the step to go to. */
export const PRESSES = ["next", "back", "pause", "resume", "stop", "go"] as const;
export type Press = (typeof PRESSES)[number];

/** The key each button has, as it is drawn on it, and as a reader is told
 * it (`aria-keyshortcuts`). */
export const KEYS = {
  back: { drawn: "←", told: "ArrowLeft" },
  pause: { drawn: "Space", told: "Space" },
  next: { drawn: "→", told: "ArrowRight" },
  stop: { drawn: "Esc", told: "Escape" },
} as const;

/** Between the names of the places he is elsewhere. */
export const PLACE_JOIN = " · ";

/** Between a place's name and its mark. */
export const MARK_JOIN = ": ";

/** What a step shows now, as the shell has it. */
export interface Showing {
  card: string | null;
  /** Why it can't be shown, if it can't. */
  fallback: Why | null;
  /** Which of his places are on; none known, they go unmarked. */
  placesOn?: readonly string[] | null;
}

const NOTHING: Showing = Object.freeze({ card: null, fallback: null });

/** The step's caption: why it can't be shown if it can't, the card's own
 * while one is rung, else its own, else its places' names; none for a step
 * with none of them. */
export function captionOf(step: TourStep, showing: Showing = NOTHING): string | null {
  const fell = showing.fallback === null ? null : fallbackCaption(step, showing.fallback);
  if (fell !== null) return fell;
  const card = showing.card === null ? undefined : step.cardCaptions?.[showing.card];
  if (card) return card;
  if (step.caption !== null) return step.caption;
  const on = showing.placesOn ?? null;
  const marks = step.placeMarks;
  const names = (step.places ?? []).flatMap((p) => {
    const name = step.placeNames?.[p];
    if (typeof name !== "string" || name === "") return [];
    return [on === null || !marks ? name : `${name}${MARK_JOIN}${on.includes(p) ? marks.on : marks.off}`];
  });
  return names.length > 0 ? names.join(PLACE_JOIN) : null;
}

/** "Step 3 of 13", for step index `n`. */
export const stepLabel = (n: number, steps: number = TOUR.steps.length): string => `Step ${n + 1} of ${steps}`;

/** Next's label: Finish on the last step. */
export const nextLabel = (n: number, steps: number = TOUR.steps.length): string => (n >= steps - 1 ? "Finish" : "Next");

/** Pause's: Go on while it is paused. */
export const pauseLabel = (paused: boolean): string => (paused ? "Go on" : "Pause");

/** A dot: a step done, the one on, or one still to come. */
export type Dot = "done" | "now" | "ahead";

/** The dots for step `at` (none on yet: all to come). */
export function dots(at: number | null, steps: number = TOUR.steps.length): Dot[] {
  return Array.from({ length: Math.max(0, steps) }, (_, i) => (at === null || i > at ? "ahead" : i === at ? "now" : "done"));
}

/** A key as the panel's page hears it: `onControl` when it went to one of
 * the panel's buttons or its toggle. */
export interface PanelKey {
  key: string;
  ctrlKey: boolean;
  altKey: boolean;
  metaKey: boolean;
  repeat: boolean;
  onControl: boolean;
}

/** What `e` asks for, the tour paused or not; none for any other key. */
export function keyPress(e: PanelKey, paused: boolean): Press | null {
  if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) return null;
  switch (e.key) {
    case "ArrowRight":
      return "next";
    case "ArrowLeft":
      return "back";
    case "Escape":
      return "stop";
    case "Enter":
      return e.onControl ? null : "next";
    case " ":
    case "Spacebar":
      return e.onControl ? null : paused ? "resume" : "pause";
    default:
      return null;
  }
}
