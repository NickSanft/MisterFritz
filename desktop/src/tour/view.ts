/**
 * The tour's panel (plans/20-demo-tour.md, T3): what it shows for a step,
 * and what its keys do. Pure; the panel's page draws it.
 *
 * - **The caption** is the step's own. Where it has none, its places stand
 *   in, by name (which of them are on comes with T4's second part). The
 *   study's is each card's own as it is rung, and none between. A step that
 *   falls back shows its fallback caption instead. Moods has none: its
 *   title alone.
 * - **The dots**: one a step, those done, the one on, and those to come.
 * - **The keys:** → or Enter for next, ← for back, Space to pause or go on,
 *   Esc to stop. Not with Ctrl, Alt or the Windows key, nor a key held down
 *   (one press, one step), and Enter or Space on one of its buttons or its
 *   toggle is that control's own.
 */
import { TOUR, type TourStep } from "../shared/tour";

/** What the panel asks the shell to do. */
export const PRESSES = ["next", "back", "pause", "resume", "stop"] as const;
export type Press = (typeof PRESSES)[number];

/** Between the names of the places he is elsewhere. */
export const PLACE_JOIN = " · ";

/** What a step shows now, as the shell has it. */
export interface Showing {
  card: string | null;
  fallback: boolean;
}

const NOTHING: Showing = Object.freeze({ card: null, fallback: false });

/** The step's caption: its fallback caption if it falls back, the card's
 * own while one is rung, else its own, else its places' names; none for a
 * step with none of them. */
export function captionOf(step: TourStep, showing: Showing = NOTHING): string | null {
  if (showing.fallback && step.fallbackCaption) return step.fallbackCaption;
  const card = showing.card === null ? undefined : step.cardCaptions?.[showing.card];
  if (card) return card;
  if (step.caption !== null) return step.caption;
  const names = (step.places ?? []).map((p) => step.placeNames?.[p]).filter((n): n is string => typeof n === "string" && n !== "");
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
