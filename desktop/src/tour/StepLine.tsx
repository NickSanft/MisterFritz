/**
 * How far the tour's step has got, as a line along the panel's top edge
 * (plan 22, R30). His page times the step, and says how long it lasts; the
 * line counts from where its turn began, on a timer (never a frame loop or a
 * CSS animation: scripts/check-paced.mjs), and stands still while the tour
 * is held. A step that turns out longer goes on from where it had got to. It
 * is at its end while he is still coming home from his hop. Not drawn with
 * no motion, and not told a reader, who has the step's count.
 */
import { Show, createEffect, createMemo, createSignal, on, onCleanup } from "solid-js";

/** Milliseconds between two moves of the line: about 3 px each, at a step's
 * usual length. */
export const TICK_MS = 100;
/** The most one move counts: a PC that slept, or a page held up, hasn't
 * played the step meanwhile. */
export const MOST_MS = 1000;

export interface StepLineProps {
  /** The step's turn: another is another step, or the same begun again. */
  turn: number;
  /** 0 until it is known. */
  lastsMs: number;
  /** Paused, or no step on. */
  held: boolean;
  /** No motion: it isn't drawn. */
  still: boolean;
}

export function StepLine(props: StepLineProps) {
  const [spent, setSpent] = createSignal(0);
  // Only as the turn changes: the status brings the same one with every word
  // of the step.
  const turn = createMemo(() => props.turn);
  createEffect(on(turn, () => setSpent(0)));
  const running = createMemo(() => !props.held && props.lastsMs > 0);
  createEffect(() => {
    if (!running()) return;
    let was = performance.now();
    const timer = setInterval(() => {
      const now = performance.now();
      setSpent((s) => s + Math.min(MOST_MS, now - was));
      was = now;
    }, TICK_MS);
    onCleanup(() => clearInterval(timer));
  });
  const share = () => (props.lastsMs > 0 ? Math.min(1, spent() / props.lastsMs) : 0);
  return (
    <Show when={!props.still && props.turn > 0}>
      <div class="tour-line" aria-hidden="true">
        <div class="tour-line-done" style={{ width: `${(share() * 100).toFixed(1)}%` }} />
      </div>
    </Show>
  );
}
